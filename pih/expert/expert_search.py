"""Sensorless search-based insertion expert (S0-S4) for the A0912 without F/T.

Pickup reuses the joint-space IK plan from `expert.py`, but the planner sees
the pin through simulated perception noise. From S0 on, the expert never
reads the pin state: it combines the measured joint angles, a nominal in-hand
pin model calibrated offline (E0) and the motor-effort wrench estimate.

S0 approach  tilt the pin 10 deg toward the closing direction above the hole
S1 descend   lower until the estimated normal force rises (contact)
S2 search    keep ~4 N with an admittance loop and trace a spiral until the
             lowest rim point drops into the bore
S3 realign   slide to the bore wall, then right the pin about that rim point;
             a jam (large moment or stalled descent) backs off and halves tilt
S4 insert    descend with lateral/moment admittance, relax, release, retreat

Commands are pinch-site targets at 25 Hz. Each tick stores the target as an
increment over the measured pinch pose; that increment is the policy action.
"""

import argparse
import csv
import math
from dataclasses import asdict, dataclass, field

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pih.expert.expert import IKError, actions, plan
from pih.sim.peg_task import (
    CONTROL_HZ,
    HEIGHT,
    HOLE_XY,
    RADIUS,
    Score,
    build_task,
    measure,
    pin_geometry,
    reset,
    step,
)
from pih.sim.sensing import WrenchEstimator, true_pin_force

DT = 1.0 / CONTROL_HZ
TICKS = 40
PHASES = (
    "align", "approach", "grasp", "lift", "turn", "transfer",
    "S0", "S1", "S2", "S3", "S4", "release", "retreat",
)
PHASE_ID = {p: i for i, p in enumerate(PHASES)}
# Events (multi-label): contact, hole found, jam/back-off.
EVENTS = ("contact", "hole", "jam")
LEAD = 0.0008
# Repeatable upright pin shift (mm, along d / across d) when the pads open.
RELEASE_BIAS = {"upright": (0.22, 0.0)}
LEAD_ROT = math.radians(0.6)

# Nominal in-hand pin model from E0 (pinch frame, metres). No per-episode truth.
NOMINAL = {
    "upright": (np.array([0.0, 0.0, 0.04648]), np.array([0.0, 0.0, -1.0])),
    "lying": (np.array([-0.04262, 0.0, 0.00579]), np.array([0.9998, 0.0, -0.0208])),
}
# Faster pickup than expert.py to leave search time within the 12 s limit.
SPEED = {
    "upright": {"align": 12, "approach": 20, "grasp": 16, "lift": 18, "transfer": 26},
    "lying": {"align": 22, "approach": 24, "grasp": 16, "lift": 22, "turn": 42,
              "transfer": 20},
}


@dataclass
class Config:
    tilt_deg: float = 10.0
    offset_mm: float = 2.0           # bottom centre toward +d (away from L)
    press_n: float = 4.0             # normal force during search
    contact_n: float = 2.5
    drop_mm: float = 1.2             # rim point below contact height => hole
    free_drop_mm: float = 3.0        # below the rim with no force => hole
    s2_ref: str = "contact"          # S2 hole test reference: "contact" (S1 contact height) or "rim" (as S1)
    pitch_mm: float = 1.5
    spiral_speed: float = 0.010      # m/s along the path
    spiral_max_mm: float = 6.0
    wall_n: float = 3.0
    jam_nm: float = 3.0
    perception_mm: float = 1.5       # uniform +- on pin XY seen by the planner
    perception_deg: float = 2.0      # uniform +- on lying azimuth
    force_noise: float = 1.0         # N, white noise on the estimate
    use_tilt: bool = True
    use_realign: bool = True
    use_spiral: bool = True
    centre: bool = True
    chord: bool = True
    inject_mm: tuple = (0.0, 0.0)    # extra pinch-frame grasp offset (test only)
    belief_err_mm: tuple = (0.0, 0.0)  # measurement only: world (d, across-d) error the
                                     # controller does not know about (A-2 capture map)


def clamp(v, m):
    n = np.linalg.norm(v)
    return v if n <= m else v * (m / n)


def rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()


class Arm:
    """Pinch-site Cartesian commander over the position-servoed joints."""

    def __init__(self, model, data, score, est, observe=None):
        self.model, self.data, self.score, self.est = model, data, score, est
        self.observe = observe
        self.scratch = mj.MjData(model)
        self.site = model.site("pinch").id
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))
        self.lo, self.hi = model.jnt_range[:6].T
        self.phase = "align"
        self.events = np.zeros(len(EVENTS))
        self.done = False
        self.max_force = 0.0

    # Forward kinematics of a joint vector (measured or commanded).
    def fk(self, q):
        s = self.scratch
        s.qpos[:6] = q
        mj.mj_fwdPosition(self.model, s)
        return s.site_xpos[self.site].copy(), s.site_xmat[self.site].reshape(3, 3).copy()

    def measured(self):
        return self.fk(self.data.qpos[:6])

    def ik(self, p, R, q0):
        q = np.array(q0, float)
        s = self.scratch
        for _ in range(20):
            s.qpos[:6] = q
            mj.mj_fwdPosition(self.model, s)
            ep = p - s.site_xpos[self.site]
            er = rotvec(R @ s.site_xmat[self.site].reshape(3, 3).T)
            if np.linalg.norm(ep) < 1e-7 and np.linalg.norm(er) < 1e-6:
                break
            mj.mj_jacSite(self.model, s, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, :6], self.jr[:, :6]])
            e = np.r_[ep, er]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e)
            q = np.clip(q + dq, self.lo, self.hi)
        if np.linalg.norm(ep) > 1e-4 or np.linalg.norm(er) > 1e-3:
            raise IKError(f"IK residual {np.linalg.norm(ep):.2e} m")
        return q

    def joints(self, q, grip):
        """Execute a joint target; record it as a Cartesian increment."""
        p, R = self.fk(q)
        return self._execute(q, grip, p, R)

    def pose(self, p, R, grip):
        q = self.ik(p, R, self.data.ctrl[:6])
        return self._execute(q, grip, p, R)

    def _execute(self, q, grip, p, R):
        pm, Rm = self.measured()
        action = np.r_[p - pm, rotvec(R @ Rm.T), grip]
        if self.observe is not None:
            self.observe(self, action)
        self.events[:] = 0
        start = self.data.ctrl.copy()
        end = np.r_[q, grip]
        for i in range(1, TICKS + 1):
            self.data.ctrl[:] = start + (end - start) * (i / TICKS)
            m = step(self.model, self.data, self.score)
            self.est.update(self.data, self.model.opt.timestep)
            self.max_force = max(self.max_force, np.linalg.norm(true_pin_force(self.model, self.data)))
            if self.score.outcome == "timeout":
                self.done = True
                break
        self.last = m
        return m

    @property
    def wrench(self):
        return self.est.value


@dataclass
class Result:
    seed: int
    pose: str
    outcome: str
    failure: str
    seconds: float
    error_mm: float
    depth_mm: float
    tilt_deg: float
    contact_drop_mm: float = float("nan")
    spiral_ticks: int = 0
    backoffs: int = 0
    perceive_dx_mm: float = 0.0
    perceive_dy_mm: float = 0.0
    max_force_n: float = 0.0
    err_d_mm: float = float("nan")
    err_perp_mm: float = float("nan")
    phase_ticks: dict = field(default_factory=dict)


def perceived(model, data, rng, cfg, lying):
    """Copy of the initial state with the pin pose as a noisy detector sees it."""
    seen = mj.MjData(model)
    seen.qpos[:] = data.qpos
    off = rng.uniform(-cfg.perception_mm, cfg.perception_mm, 2) / 1000
    pin = seen.joint("pin_joint").qpos
    pin[:2] += off
    if lying:
        twist = Rotation.from_euler("z", rng.uniform(-1, 1) * math.radians(cfg.perception_deg))
        pin[3:] = (twist * Rotation.from_quat(pin[3:], scalar_first=True)).as_quat(scalar_first=True)
    mj.mj_forward(model, seen)
    return seen, off * 1000


def closing_dir(data):
    c = data.body("left_pad").xpos - data.body("right_pad").xpos
    c[2] = 0
    return c / np.linalg.norm(c)


def run(model, seed, observe=None, *, mode, cfg=Config(), hook=None):
    data = reset(model, seed, mode=mode)
    lying = mode == "lying"
    pose = "lying" if lying else "upright"
    rng = np.random.default_rng(10_000_019 + (seed or 0) * 2 + lying)
    score = Score()
    est = WrenchEstimator(model, noise=cfg.force_noise, rng=rng)
    arm = Arm(model, data, score, est, observe)
    res = Result(seed, pose, "failed", "", 0, 0, 0, 0)
    counts = {}

    def note(name, **kw):
        """Measurement hook: never alters control (A-1..A-3 logging)."""
        if hook is not None:
            hook(name, arm, **kw)

    def mark(phase):
        arm.phase = phase
        counts[phase] = counts.get(phase, 0) + 1

    tip_local, axis_local = NOMINAL[pose]
    dvec = None
    tip_local = tip_local + np.r_[np.array(cfg.inject_mm) / 1000, 0]

    def pin_estimate(p, R):
        """Bottom centre, up-axis and lowest rim point from the nominal model."""
        tip = p + R @ tip_local
        axis = R @ axis_local
        axis = axis / np.linalg.norm(axis)
        down = np.array([0, 0, -1.0]) + axis[2] * axis
        n = np.linalg.norm(down)
        low = tip + (0.015 * down / n if n > 1e-9 else 0)
        return tip, axis, low

    def fail(name):
        res.failure = name
        return finish()

    def finish():
        m = measure(data)
        res.outcome = score.outcome if score.outcome != "running" else ("failed" if res.failure else "running")
        if res.failure and score.outcome == "running":
            res.outcome = "failed"
        res.seconds = data.time
        res.error_mm = m.error * 1000
        res.depth_mm = m.depth * 1000
        res.tilt_deg = m.tilt
        res.max_force_n = arm.max_force
        res.phase_ticks = counts
        if dvec is not None:
            # Logging only: decompose the final error along the tilt direction.
            _, tip_true = pin_geometry(data)
            e = (tip_true[:2] - HOLE_XY) * 1000
            res.err_d_mm = float(e @ dvec[:2])
            res.err_perp_mm = float(e @ np.array([-dvec[1], dvec[0]]))
        return res

    # ---- Pickup and transfer: joint-space plan from a noisy pin estimate.
    seen, off = perceived(model, data, rng, cfg, lying)
    res.perceive_dx_mm, res.perceive_dy_mm = off
    try:
        stages = plan(model, seen)
    except IKError as exc:
        return fail(f"plan:{exc}")
    for st in stages:
        ticks = SPEED[pose].get(st.name, st.ticks)
        st = type(st)(st.name, st.xyz, st.joints, st.grip, ticks)
        for a in actions(data.ctrl.copy(), st):
            mark(st.name)
            arm.joints(a[:6], a[6])
            if arm.done:
                return fail(st.name + ":timeout")
        if st.name in ("grasp", "lift", "turn", "transfer") and not arm.last.grasped:
            # Pad contact is the gripper's own signal (finger stall), allowed.
            return fail(st.name + ":lost_grip")

    grip = 200
    p, R = arm.measured()
    tip, axis, low = pin_estimate(p, R)
    d = closing_dir(data)
    dvec = d
    hole = np.r_[HOLE_XY, HEIGHT]
    if any(cfg.belief_err_mm):
        # Bias the belief so the real pin lands e = (e_d d + e_p u) away from
        # where the controller thinks it is; the controller never sees e.
        u3 = np.array([-d[1], d[0], 0.0])
        e = (cfg.belief_err_mm[0] * d + cfg.belief_err_mm[1] * u3) / 1000
        tip_local = tip_local - R.T @ e
    note("transfer_end", d=d)

    def target_for(tip_goal, axis_goal, p, R):
        """Pinch pose that puts the estimated pin at (tip_goal, axis_goal)."""
        _, axis_now, _ = pin_estimate(p, R)
        rot, _ = Rotation.align_vectors([axis_goal], [axis_now])
        R2 = rot.as_matrix() @ R
        return tip_goal - R2 @ tip_local, R2

    def move_to(pg, Rg, n, phase):
        p0, R0 = arm.measured()
        key = Rotation.from_matrix([R0, Rg])
        for i in range(1, n + 1):
            u = min(1.0, i / (0.8 * n))
            s = u * u * (3 - 2 * u)
            Ri = (key[0] * Rotation.from_rotvec(s * (key[1] * key[0].inv()).as_rotvec())).as_matrix()
            mark(phase)
            arm.pose(p0 + (pg - p0) * s, Ri, grip)
            if arm.done:
                return False
        return True

    # ---- S0: tilted pose above the hole. Lean the axis toward -d so the
    # lowest rim point L sits on the -d side of the bottom face.
    th = math.radians(cfg.tilt_deg if cfg.use_tilt else 0.0)
    axis_goal = math.cos(th) * np.array([0, 0, 1.0]) - math.sin(th) * d
    off_d = cfg.offset_mm / 1000 if cfg.use_tilt else 0.0
    tip_goal = hole + off_d * d
    # Bottom centre height so that L is 4 mm above the rim.
    tip_goal[2] = HEIGHT + 0.0015 + 0.015 * math.sin(th)
    pg, Rg = target_for(tip_goal, axis_goal, p, R)
    if not move_to(pg, Rg, 20 if lying else 14, "S0"):
        return fail("S0:timeout")
    # Hold until the servo has caught up: estimates are quasi-static only.
    for _ in range(25):
        mark("S0")
        arm.pose(pg, Rg, grip)
        if np.linalg.norm(arm.measured()[0] - pg) < 0.0002 and np.linalg.norm(arm.data.qvel[:6]) < 0.01:
            break

    # ---- Contact phases. The target pose integrates the desired motion
    # (velocity, spiral, rotation about a pivot, force admittance) and is
    # clamped to a bounded lead over the measured pose (anti-windup): free
    # motion follows the commanded speed, a blocked arm saturates the lead
    # instead of piling up force. The policy action is target - measured.
    est.value[:] = 0
    tare = est.raw(data).copy()
    tgt = {"p": arm.measured()[0], "R": arm.measured()[1]}

    def F():
        return arm.wrench - tare

    def command(dp=np.zeros(3), drot=np.zeros(3), pivot=None, phase="S1",
                g=None, lead=LEAD, lead_rot=LEAD_ROT):
        rot = Rotation.from_rotvec(drot)
        p = tgt["p"]
        if pivot is not None:
            p = pivot + rot.apply(p - pivot)
        p = p + dp
        R = rot.as_matrix() @ tgt["R"]
        pm, Rm = arm.measured()
        p = pm + clamp(p - pm, lead)
        R = Rotation.from_rotvec(clamp(rotvec(R @ Rm.T), lead_rot)).as_matrix() @ Rm
        tgt["p"], tgt["R"] = p, R
        mark(phase)
        arm.pose(p, R, grip if g is None else g)
        return not arm.done

    def lead_vec():
        return tgt["p"] - arm.measured()[0]

    def est_now():
        return pin_estimate(*arm.measured())

    def tilt_correction(target_axis, gain=0.3):
        _, axis, _ = est_now()
        rot, _ = Rotation.align_vectors([target_axis], [axis])
        return gain * rot.as_rotvec()

    def press(target_n, gain=0.00004):
        """Admittance on the target depth: integral force regulation."""
        return float(np.clip(gain * (F()[2] - target_n), -0.0003, 0.0003))

    # S1: descend until the estimated normal force rises, or the rim point
    # drops below the rim without resistance (position cue).
    contact_z = None
    for _ in range(40):
        if not command(np.array([0, 0, -0.0005]), tilt_correction(axis_goal), phase="S1"):
            return fail("S1:timeout")
        low_z = est_now()[2][2]
        if F()[2] > cfg.contact_n or low_z < HEIGHT - cfg.free_drop_mm / 1000:
            arm.events[0] = 1
            contact_z = low_z
            note("s1_end", cue="force" if F()[2] > cfg.contact_n else "position", low_z=low_z)
            break
    if contact_z is None:
        note("s1_end", cue="none", low_z=est_now()[2][2])
        return fail("S1:no_contact")
    # Stop the descent momentum at the contact.
    tgt["p"] = arm.measured()[0] + np.array([0, 0, -0.0002])
    res.contact_drop_mm = (HEIGHT - contact_z) * 1000
    in_hole = contact_z < HEIGHT - cfg.drop_mm / 1000
    if in_hole:
        arm.events[1] = 1

    def search(contact_z):
        """S2: partial spiral around the current point at ~press_n."""
        centre = arm.measured()[0][:2].copy()
        theta = 0.0
        b = cfg.pitch_mm / 1000 / (2 * math.pi)
        while True:
            if not cfg.use_spiral:
                return "S2:not_found"
            theta += cfg.spiral_speed * DT / max(b * theta, 0.0008)
            r = b * theta
            if r * 1000 > cfg.spiral_max_mm:
                return "S2:not_found"
            goal = centre + r * np.array([math.cos(theta), math.sin(theta)])
            dp = np.r_[goal - tgt["p"][:2], press(cfg.press_n)]
            res.spiral_ticks += 1
            if not command(dp, tilt_correction(axis_goal), phase="S2"):
                return "S2:timeout"
            ref = contact_z if cfg.s2_ref == "contact" else HEIGHT
            if est_now()[2][2] < ref - cfg.drop_mm / 1000:
                arm.events[1] = 1
                note("s2_found")
                return "ok"

    # S3: conditional realignment.
    # S3a slides the lowest rim point L to the -d bore wall at 15 mm/s
    # (friction 1.0 on the rim rules out passive self-centering from a
    # 10 deg face). The wall shows up as a saturated lateral lead.
    # S3b rights the pin about L while holding ~2 N against the wall.
    # A jam (moment or lateral force) backs off 1.5 mm and slows the
    # rotation. S4 comes back here when it stalls above the bottom.
    d2 = d[:2]

    def perp_comply(f):
        lat = f[:2] @ d2
        return clamp(0.00003 * (f[:2] - lat * d2), 0.0002)

    def realign():
        rate = math.radians(0.8)
        sat = 0
        start = arm.measured()[0].copy()
        if not lying and cfg.chord:
            # Rigid upright grasp keeps the planner's error across d (pads
            # centre it along d). With friction 1.0 nothing corrects it
            # passively, and along the wall it changes depth by only
            # p^2/(2R) (0.07 mm at 1.5 mm). Measure it as a chord: with L
            # 14 mm from the axis, touch both walls across d and centre.
            u = np.array([-d2[1], d2[0]])
            _, _, low = est_now()
            to_go = 0.014 - (low[:2] - HOLE_XY) @ (-d2)
            for _ in range(int(max(0.0, to_go) / 0.0006)):
                if not command(np.r_[-0.0006 * d2, press(1.0)], phase="S3", lead=0.0012):
                    return "timeout"
            ends = []
            for sign in (1, -1):
                sat = 0
                for k in range(14):
                    if not command(np.r_[sign * 0.001 * u, press(1.0)], phase="S3", lead=0.0012):
                        return "timeout"
                    sat = sat + 1 if sign * (lead_vec()[:2] @ u) > 0.0009 and k > 1 else 0
                    if sat >= 2:
                        break
                ends.append(arm.measured()[0][:2] @ u)
                tgt["p"] = arm.measured()[0].copy()
            mid = 0.5 * (ends[0] + ends[1])
            for _ in range(10):
                gap = mid - arm.measured()[0][:2] @ u
                if abs(gap) < 0.0002:
                    break
                if not command(np.r_[clamp(np.array([gap]), 0.001)[0] * u, press(1.0)], phase="S3", lead=0.0012):
                    return "timeout"
        for k in range(12):
            f = F()
            dp = np.r_[-0.0006 * d2 + perp_comply(f), press(1.0)]
            if not command(dp, phase="S3", lead=0.0012):
                return "timeout"
            sat = sat + 1 if (-lead_vec()[:2] @ d2) > 0.0009 and k > 1 else 0
            if sat >= 2:
                break
        else:
            # No wall within 7 mm: the drop was not the bore. Go back and search.
            tgt["p"] = arm.measured()[0].copy()
            for _ in range(8):
                back = start - tgt["p"]
                if not command(np.r_[back[:2], 0.0005], phase="S3", lead=0.0012):
                    return "timeout"
            return "nowall"
        # Remove the saturated lead so the pivot phase starts unloaded.
        tgt["p"] = arm.measured()[0] - 0.0003 * np.r_[d2, 0]
        tries = 0
        for k in range(60):
            tip, axis, low = est_now()
            cur = math.acos(min(1.0, axis[2]))
            if cur < math.radians(0.3):
                return "ok"
            f = F()
            jam = np.linalg.norm(f[3:5]) > cfg.jam_nm or np.linalg.norm(f[:2]) > 15.0
            if jam and k >= 3 and tries < 3:
                tries += 1
                res.backoffs += 1
                arm.events[2] = 1
                for _ in range(3):
                    if not command(np.array([0, 0, 0.0005]), phase="S3"):
                        return "timeout"
                rate *= 0.7
                continue
            horiz = np.cross(axis, [0, 0, 1.0])
            horiz /= max(np.linalg.norm(horiz), 1e-9)
            lat = f[:2] @ d2
            dp = np.r_[clamp(-0.00004 * (2.0 - lat) * d2, 0.0002) + perp_comply(f), press(2.0)]
            if not command(dp, min(rate, cur) * horiz, pivot=low, phase="S3",
                           lead_rot=math.radians(1.5)):
                return "timeout"
        return "slow"

    found = in_hole
    for attempt in range(3):
        if not found:
            r = search(contact_z if attempt == 0 else est_now()[2][2])
            if r != "ok":
                return fail(r)
        if not (cfg.use_tilt and cfg.use_realign):
            break
        r = realign()
        if r == "timeout":
            return fail("S3:timeout")
        if r != "nowall":
            break
        res.backoffs += 1
        arm.events[2] = 1
        found = False
        # Re-establish contact with the rim before searching again.
        for _ in range(15):
            if not command(np.array([0, 0, -0.0005]), tilt_correction(axis_goal), phase="S1"):
                return fail("S1:timeout")
            if F()[2] > cfg.contact_n:
                break
    else:
        return fail("S3:no_wall")
    if cfg.use_tilt and not cfg.use_realign:
        # Ablation: right the pin about its estimated bottom centre directly.
        for _ in range(15):
            tip, axis, low = est_now()
            if math.acos(min(1.0, axis[2])) < math.radians(0.3):
                break
            if not command(drot=tilt_correction([0, 0, 1.0], 1.0), pivot=tip, phase="S3",
                           lead_rot=math.radians(1.5)):
                return fail("S3:timeout")

    # S4: descend at 25 mm/s, comply in XY and tilt. A stall near the bottom
    # ends the insertion; a stall higher up is a jam and re-runs S3.
    if cfg.use_tilt and cfg.use_realign:
        # Wall contact leaves the axis one radial gap (0.5 mm) toward -d.
        if not command(np.r_[0.0005 * d2, 0.0], phase="S4"):
            return fail("S4:timeout")
    stall = 0
    prev = None
    rejam = 0
    for _ in range(60):
        f = F()
        dxy = clamp(0.000012 * f[:2], 0.0001)
        drot = tilt_correction([0, 0, 1.0], 0.5) + clamp(np.r_[0.0012 * f[3:5], 0], math.radians(0.1))
        dz = (-0.001 if lying else -0.0015) if f[2] < 6.0 else 0.00003 * (f[2] - 6.0)
        if not command(np.r_[dxy, dz], drot, phase="S4", lead=0.0012 if lying else 0.0018):
            return fail("S4:timeout")
        z = est_now()[0][2]
        stall = stall + 1 if prev is not None and abs(prev - z) < 0.0001 and F()[2] > 3.0 else 0
        prev = z
        if stall >= 2:
            if z < 0.003:
                break
            if rejam >= 2 or not (cfg.use_tilt and cfg.use_realign):
                return fail("S4:jam")
            rejam += 1
            res.backoffs += 1
            arm.events[2] = 1
            for _ in range(3):
                if not command(np.array([0, 0, 0.0008]), phase="S4"):
                    return fail("S4:timeout")
            stall = 0
            prev = None
    else:
        return fail("S4:depth")
    # Finish. The two grasps behave differently at the bottom (E1, 80 runs
    # each), so each keeps the variant that measured best:
    # upright  rigid in the hand, accurate nominal height. Clear the soft
    #          floor contact (6 N sinks ~1 mm), touch the +d wall (saturated
    #          lead), step back one radial gap (0.5 mm, wall to axis), offset
    #          the repeatable pad-drag shift and open gradually.
    # lying    compliant side grasp with ~1-2 mm height uncertainty: never
    #          lift; a light +d push and one-gap step back, then open at once
    #          (gradual opening lets the hidden in-hand tilt swing the base).
    note("before_probe")
    if cfg.centre and not lying:
        for _ in range(3):
            rise = 0.0008 - est_now()[0][2]
            if rise <= 0.0001:
                break
            if not command(np.array([0, 0, rise]), phase="S4"):
                return fail("S4:timeout")
    if cfg.centre:
        sat = 0
        for k in range(7):
            dz = press(1.0) if lying else 0.0
            if not command(np.r_[0.0003 * d2, dz], phase="S4", lead=0.0006):
                return fail("S4:timeout")
            sat = sat + 1 if (lead_vec()[:2] @ d2) > 0.0004 and k > 0 else 0
            if sat >= 2:
                break
        tgt["p"] = arm.measured()[0] - 0.0005 * np.r_[d2, 0]
        for _ in range(1 if lying else 3):
            if not command(phase="S4"):
                return fail("S4:timeout")
    note("before_open")
    if lying:
        tgt["p"] = arm.measured()[0] + np.array([0, 0, 0.0003])
        for i in range(10):
            if not command(phase="release", g=grip if i < 1 else 0):
                return fail("release:timeout")
    else:
        tgt["p"] = np.r_[tgt["p"][:2], arm.measured()[0][2] + 0.0003]
        if cfg.centre:
            bd, bp = RELEASE_BIAS[pose]
            tgt["p"][:2] -= (bd * d2 + bp * np.array([-d2[1], d2[0]])) / 1000
            for _ in range(2):
                if not command(phase="release"):
                    return fail("release:timeout")
        for i in range(10):
            g = grip * max(0.0, 1 - i / 6)
            if not command(phase="release", g=g):
                return fail("release:timeout")
    for _ in range(25):
        if score.outcome == "success":
            break
        if not command(np.array([0, 0, 0.003]), phase="retreat", g=0, lead=0.004):
            return fail("retreat:timeout")
    while score.outcome == "running" and not arm.done:
        command(phase="retreat", g=0)
    return finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 10))
    ap.add_argument("--mode", choices=("upright", "lying", "both"), default="both")
    ap.add_argument("--out", default="build/search_expert.csv")
    ap.add_argument("--no-tilt", action="store_true")
    ap.add_argument("--no-realign", action="store_true")
    ap.add_argument("--no-spiral", action="store_true")
    ap.add_argument("--perception", type=float, default=1.5)
    ap.add_argument("--inject", type=float, nargs=2, default=(0, 0))
    a = ap.parse_args()
    cfg = Config(use_tilt=not a.no_tilt, use_realign=not a.no_realign,
                 use_spiral=not a.no_spiral, perception_mm=a.perception,
                 inject_mm=tuple(a.inject))
    model = build_task()
    modes = ("upright", "lying") if a.mode == "both" else (a.mode,)
    rows = []
    for seed in range(*a.seeds):
        for mode in modes:
            r = run(model, seed, mode=mode, cfg=cfg)
            rows.append(r)
            print(f"{seed:5d} {mode:7s} {r.outcome:8s} {r.failure:16s} t={r.seconds:5.2f} "
                  f"err={r.error_mm:.3f} depth={r.depth_mm:5.2f} tilt={r.tilt_deg:5.2f} "
                  f"drop={r.contact_drop_mm:5.2f} spiral={r.spiral_ticks} back={r.backoffs} "
                  f"Fmax={r.max_force_n:5.1f} ed={r.err_d_mm:5.2f} ep={r.err_perp_mm:5.2f} " + " ".join(f"{k}:{v}" for k, v in r.phase_ticks.items() if k[0] in "SrT"), flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in Result.__annotations__ if k != "phase_ticks"])
        w.writeheader()
        for r in rows:
            d = asdict(r)
            d.pop("phase_ticks")
            w.writerow(d)
    for mode in modes:
        ok = [r.outcome == "success" for r in rows if r.pose == mode]
        print(f"{mode}: {sum(ok)}/{len(ok)}")


if __name__ == "__main__":
    main()
