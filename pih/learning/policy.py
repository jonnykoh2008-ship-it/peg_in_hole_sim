"""Small, time-indexed visual behavior cloning policy with 5-command chunks."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from pih.learning.dataset import CHUNK, SHAPE

# Fixed spatial pooling basis for the small training set. No simulator masks.
_y, _x = np.indices(SHAPE, dtype=np.float32)
_x = (_x - SHAPE[1] / 2) / 32
_y = (_y - SHAPE[0] / 2) / 32
BASIS = np.stack([np.ones_like(_x), _x, _y, _x**2, _y**2, _x * _y]).reshape(6, -1)


def pool(image):
    """Unnormalized RGB contrast moments. Summation commutes with color mixing."""
    if image.shape != (*SHAPE, 3) or image.dtype != np.uint8:
        raise ValueError("Expected one uint8 policy RGB image")
    r, g, b = image.astype(np.float32).reshape(-1, 3).T / 255
    channels = np.stack([r - b, r - g, 2 * r - g - b])
    return np.clip((channels - 0.10) * 6, 0, 1) @ BASIS.T


class Encoder(nn.Module):
    """Learn a color mixture and a nonlinear embedding from action supervision."""

    def __init__(self):
        super().__init__()
        self.color = nn.Parameter(torch.zeros(3))
        self.embedding = nn.Sequential(
            nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh()
        )

    def forward(self, image):
        m = self.color.softmax(0) @ image
        _, x, y, xx, yy, xy = (m / m[..., :1].clamp_min(1)).unbind(-1)
        features = torch.stack(
            [(m[..., 0] - 1300) / 400, x, y, xx - x * x, yy - y * y, xy - x * y], dim=-1
        )
        return torch.cat([features, self.embedding(features)], -1)


class BC(nn.Module):
    """A learned first-frame gate selects one demo horizon, held until reset."""

    def __init__(self, lengths):
        super().__init__()
        self.lengths = lengths
        self.encoder = Encoder()
        self.gate = nn.Linear(18, len(lengths))
        self.blocks = max((n + CHUNK - 1) // CHUNK for n in lengths)
        shape = (len(lengths), self.blocks)
        self.register_buffer("offset", torch.zeros(*shape, CHUNK, 7))
        self.register_buffer("scale", torch.ones_like(self.offset))
        self.register_buffer("joint_mean", torch.zeros(*shape, 7))
        self.weights = nn.Parameter(torch.zeros(*shape, 44, CHUNK * 7))

    def forward(self, images, q, route, block):
        # [blocks, episodes, ...]. First view remains useful during occlusion.
        z = self.encoder(images)
        first = z[:1].expand_as(z)
        dq = (q - self.joint_mean[route, block, None, :]).clamp(-1, 1)
        x = torch.cat([first, z, dq, torch.ones_like(dq[..., :1])], -1)
        delta = torch.bmm(x, self.weights[route, block]).unflatten(-1, (CHUNK, 7))
        return self.offset[route, block, None] + delta * self.scale[route, block, None]


class Controller:
    """Only raw RGB, encoder readings and the internal chunk counter at deployment."""

    def __init__(self, net):
        self.net = net
        self.route = None
        self.index = 0

    @torch.inference_mode()
    def predict(self, image, q):
        live = torch.from_numpy(pool(image))
        if self.route is None:
            self.initial = live
            self.route = int(self.net.gate(self.net.encoder(live)).argmax())
        n = self.net.lengths[self.route]
        start = self.index * CHUNK
        if start >= n:
            raise StopIteration
        obs = torch.stack([self.initial, live])[:, None]
        commands = self.net(
            obs,
            torch.as_tensor(q, dtype=torch.float32).expand(2, 1, 7),
            self.route,
            [0, self.index],
        )[-1, 0]
        self.index += 1
        return commands[: n - start].numpy().astype(float)


def load(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("model", "bc") == "act":
        from pih.learning.act import ACT

        net = ACT(ckpt["lengths"])
    else:
        net = BC(ckpt["lengths"])
    net.load_state_dict(ckpt["state"])
    return net.eval(), ckpt["train_seeds"]
