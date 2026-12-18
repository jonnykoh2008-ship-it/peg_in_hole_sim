"""Phase-aware BC and ACT for the sensorless search insertion.

Observation per 25 Hz tick (all available on the real cell):
  RGB colour moments of the first and latest policy frame (5 Hz), joint
  state, measured pinch pose, motor-effort wrench estimate, an 8-tick
  history of wrench and pinch displacement. Past actions are deliberately
  left out: with them BC learned to repeat its last increment (copycat)
  and drifted 13 mm off the pin in free space.
Action: pinch-pose increment over the measured pose (dp m, drotvec rad)
  plus gripper command. Values span 20 mm/tick in transport and 0.3 mm/tick
  in contact, so both are trained in a symmetric-log scale.
Auxiliary targets: expert phase (13 classes) and events (contact, hole,
  jam). They make the conditional switches explicit in the loss and give
  an interpretable readout during rollouts.

No time index, demo length or pin state enters the network.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pih.expert.expert_search import PHASES

HIST = 8
PREV = 0
CHUNK = 5
SCALE = np.array([2e-4] * 3 + [2e-3] * 3)  # symlog knee: 0.2 mm, 0.11 deg
CONTACT = [PHASES.index(p) for p in ("S1", "S2", "S3", "S4")]
# Free-space phases are commanded as absolute pinch targets: a target point
# read from the image does not integrate error, whereas a stream of small
# increments drifted (teacher-forced 70-tick sum: 1.8-3 mm mean, 11 mm max)
# and barely used the image. Contact phases keep increments for 0.3 mm
# resolution.
ABSOLUTE = [PHASES.index(p) for p in ("align", "approach", "grasp", "lift", "turn",
                                       "transfer", "S0", "retreat")]
ABS_CENTRE = np.array([0.60, 0.0, 0.10])
ABS_SCALE = 0.10
OUT = 7 + 10  # increment (6 symlog + grip) | absolute (pos 3, rot6 6, grip)


def from_rot6(r6):
    a, b = np.asarray(r6[:3], float), np.asarray(r6[3:6], float)
    c1 = a / np.linalg.norm(a)
    b = b - (c1 @ b) * c1
    c2 = b / np.linalg.norm(b)
    return np.stack([c1, c2, np.cross(c1, c2)], 1)


def absolute_target(pinch, action):
    """Absolute pinch target (normalised pos, rot6, grip/255) from a record."""
    from scipy.spatial.transform import Rotation

    p = pinch[:3] + action[:3]
    R = Rotation.from_rotvec(action[3:6]).as_matrix() @ from_rot6(pinch[3:])
    return np.r_[(p - ABS_CENTRE) / ABS_SCALE, R[:, :2].T.ravel(), action[6] / 255.0]


def decode_absolute(y):
    return y[:3] * ABS_SCALE + ABS_CENTRE, from_rot6(y[3:9]), float(np.clip(y[9], 0, 1) * 255)


def symlog(a):
    x = np.asarray(a, float)
    out = x.copy()
    out[..., :6] = np.sign(x[..., :6]) * np.log1p(np.abs(x[..., :6]) / SCALE)
    out[..., 6] = x[..., 6] / 255.0
    return out


def symexp(y):
    y = np.asarray(y, float)
    out = y.copy()
    out[..., :6] = np.sign(y[..., :6]) * np.expm1(np.abs(y[..., :6])) * SCALE
    out[..., 6] = np.clip(y[..., 6], 0, 1) * 255.0
    return out


def proprio(qpos, pinch, wrench, actions_sym, t, clock=0):
    """Non-image features at tick t from per-tick arrays (history clamps at 0).

    `clock` counts ticks since the policy's own current phase began; it is
    internal policy state (from the gated phase tracker at test time).
    """
    idx = np.clip(np.arange(t - HIST + 1, t + 1), 0, None)
    hw = wrench[idx]
    hp = (pinch[idx, :3] - pinch[t, :3]) * 1000.0
    pa = np.zeros((PREV, 7))
    for k in range(PREV):
        j = t - 1 - k
        if j >= 0:
            pa[k] = actions_sym[j]
    return np.concatenate([qpos[t], pinch[t, :3] * 10, pinch[t, 3:], wrench[t] / 5.0,
                           hw.ravel() / 5.0, hp.ravel(), pa.ravel(), [min(clock, 60) / 20.0]])


PROPRIO_DIM = 7 + 3 + 6 + 6 + HIST * 6 + HIST * 3 + PREV * 7 + 1


class ImageEncoder(nn.Module):
    """Learned colour mixture over fixed contrast moments (as in policy.py)."""

    def __init__(self):
        super().__init__()
        self.color = nn.Parameter(torch.zeros(3))
        self.mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 32))

    def forward(self, pooled):  # (..., 3, 6)
        m = self.color.softmax(0) @ pooled
        _, x, y, xx, yy, xy = (m / m[..., :1].clamp_min(1)).unbind(-1)
        f = torch.stack([(m[..., 0] - 1300) / 400, x, y, xx - x * x, yy - y * y, xy - x * y], -1)
        return torch.cat([f, self.mlp(f)], -1)  # 38


IMG_DIM = 38


CONTACT_FEATURES = slice(16, PROPRIO_DIM - 1)  # wrench, histories (not the clock)


def blind_contact(p):
    """Zero (= training mean) the force and motion-history inputs.

    In free space they carry estimator noise and inertial transients, which
    BC used as a clock: one wrench sample moved the approach target 14 mm in
    closed loop. Absolute (free-space) targets are predicted without them.
    """
    p = p.clone()
    p[:, CONTACT_FEATURES] = 0
    return p


def predict(net, img0, imgt, prop, target=None):
    """Merged prediction: absolute-phase heads from the blind pass, increment
    heads from the full pass, phase and events from a clock-free pass.

    The phase clock resets on the first tick of a phase, so a classifier that
    saw it would only ever learn "large clock = old phase" and never switch.
    """
    full, _, _, kl = net(img0, imgt, prop, target)
    blind, _, _, kl2 = net(img0, imgt, prop, target, blind=True)
    noclock = prop.clone()
    noclock[:, -1] = 0
    _, plog, elog, _ = net(img0, imgt, noclock, target)
    absmask = torch.zeros(len(PHASES), dtype=torch.bool)
    absmask[ABSOLUTE] = True
    pred = torch.where(absmask[None, None, :, None], blind, full)
    return pred, plog, elog, 0.5 * (kl + kl2)


class Normalizer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, x):
        self.mean.copy_(torch.as_tensor(x.mean(0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(x.std(0), 1e-3), dtype=torch.float32))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-8, 8)


class PhaseBC(nn.Module):
    kind = "bc"

    def __init__(self, hidden=256):
        super().__init__()
        self.img = ImageEncoder()
        self.norm = Normalizer(PROPRIO_DIM)
        d = 2 * IMG_DIM + PROPRIO_DIM
        self.trunk = nn.Sequential(
            nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU())
        self.action = nn.Linear(hidden, len(PHASES) * OUT)
        self.phase = nn.Linear(hidden, len(PHASES))
        self.event = nn.Linear(hidden, 3)

    def forward(self, img0, imgt, prop, target=None, blind=False):
        p = self.norm(prop)
        if blind:
            p = blind_contact(p)
        h = self.trunk(torch.cat([self.img(img0), self.img(imgt), p], -1))
        return self.action(h).unflatten(-1, (len(PHASES), OUT))[:, None], self.phase(h), self.event(h), h.new_zeros(())


class PhaseACT(nn.Module):
    """ACT-style CVAE: encoder tokens -> transformer -> CHUNK action queries."""

    kind = "act"

    def __init__(self, d=64, latent=16):
        super().__init__()
        self.img = ImageEncoder()
        self.norm = Normalizer(PROPRIO_DIM)
        self.latent_dim = latent
        self.tok_img0 = nn.Linear(IMG_DIM, d)
        self.tok_imgt = nn.Linear(IMG_DIM, d)
        self.tok_state = nn.Linear(7 + 3 + 6 + 1, d)
        self.tok_force = nn.Linear(6 + HIST * 6, d)
        self.tok_motion = nn.Linear(HIST * 3 + PREV * 7, d)
        self.tok_z = nn.Linear(latent, d)
        self.pos = nn.Parameter(torch.randn(7, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, 2)
        dec = nn.TransformerDecoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, 2)
        self.queries = nn.Parameter(torch.randn(CHUNK, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        # Posterior over the demonstrated chunk (training only).
        self.post_act = nn.Linear(OUT, d)
        self.post_state = nn.Linear(PROPRIO_DIM, d)
        post = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.posterior = nn.TransformerEncoder(post, 1)
        self.post_pos = nn.Parameter(torch.randn(CHUNK + 2, d) * 0.02)
        self.stats = nn.Linear(d, 2 * latent)
        self.action = nn.Linear(d, len(PHASES) * OUT)
        self.phase = nn.Linear(d, len(PHASES))
        self.event = nn.Linear(d, 3)

    def forward(self, img0, imgt, prop, target=None, blind=False):
        b = prop.shape[0]
        p = self.norm(prop)
        if blind:
            p = blind_contact(p)
        s = torch.cat([p[:, :16], p[:, -1:]], 1)
        force = p[:, 16:16 + 6 + HIST * 6]
        motion = p[:, 16 + 6 + HIST * 6:-1]
        kl = prop.new_zeros(())
        if target is not None:
            toks = torch.cat([self.cls.expand(b, 1, -1), self.post_state(p)[:, None],
                              self.post_act(target)], 1) + self.post_pos
            mu, logvar = self.stats(self.posterior(toks)[:, 0]).chunk(2, -1)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            z = prop.new_zeros(b, self.latent_dim)
        tokens = torch.stack([
            self.tok_img0(self.img(img0)), self.tok_imgt(self.img(imgt)), self.tok_state(s),
            self.tok_force(force), self.tok_motion(motion), self.tok_z(z),
            self.cls.expand(b, -1)], 1) + self.pos
        memory = self.encoder(tokens)
        out = self.decoder(self.queries.expand(b, -1, -1), memory)
        head = memory[:, -1]
        return self.action(out).unflatten(-1, (len(PHASES), OUT)), self.phase(head), self.event(head), kl


def loss_fn(net, batch, contact_weight=3.0, kl_weight=0.1):
    img0, imgt, prop, act, mask, phase, event, cphase = batch
    c = net_chunk(net)
    target, m, cph = act[:, :c], mask[:, :c], cphase[:, :c]
    if net.training:
        # Sensor-noise augmentation on force (/5 scale, ~1.5 N) and motion (mm).
        prop = prop.clone()
        prop[:, 16:16 + 6 + HIST * 6] += 0.3 * torch.randn_like(prop[:, 16:16 + 6 + HIST * 6])
        prop[:, 16 + 6 + HIST * 6:-1] += 0.3 * torch.randn_like(prop[:, 16 + 6 + HIST * 6:-1])
    pred, plog, elog, kl = predict(net, img0, imgt, prop, target if net.training and net.kind == "act" else None)
    # Phase-specific heads, supervised with the demonstrated phase of each step.
    pred = pred.gather(2, cph[..., None, None].expand(-1, -1, 1, OUT)).squeeze(2)
    absolute = torch.isin(cph, torch.as_tensor(ABSOLUTE))
    w = torch.ones_like(cph, dtype=torch.float32)
    w[torch.isin(cph, torch.as_tensor(CONTACT))] = contact_weight
    inc = F.smooth_l1_loss(pred[..., :7], target[..., :7], reduction="none", beta=0.1).mean(-1)
    ab = F.smooth_l1_loss(pred[..., 7:], target[..., 7:], reduction="none", beta=0.01).mean(-1) * 10
    per = torch.where(absolute, ab, inc) * w * m
    act_loss = per.sum() / m.sum().clamp_min(1)
    ph = F.cross_entropy(plog, phase)
    ev = F.binary_cross_entropy_with_logits(elog, event)
    total = act_loss + 0.2 * ph + 0.2 * ev + kl_weight * kl
    return total, {"act": act_loss.item(), "phase": ph.item(), "event": ev.item(), "kl": float(kl)}


def net_chunk(net):
    return 1 if net.kind == "bc" else CHUNK


def build(kind):
    return PhaseBC() if kind == "bc" else PhaseACT()
