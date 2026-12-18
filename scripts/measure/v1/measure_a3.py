"""A-3: contact stiffness, effective servo stiffness and in-hand slip limits.

Each pose runs the expert to just before the centring probe (pin in the bore
near the floor, i.e. the real in-hand state including any slip so far), then
static sweeps hold a fixed target lead over the measured pinch pose for
0.4 s per level and record the settled values:

  T1 floor   vertical lead 0-2 mm: floor force, penetration, axial slip
  T2 wall    at ~10 mm depth, lateral lead 0-2 mm along d and across d:
             wall force, penetration, estimated lateral force, slip
  T3 moment  at ~10 mm depth, rotational lead 0-3 deg about the horizontal
             axis across d and along d: estimated moment, slip rotation
  REF        known force at the pin tip via xfrc_applied: is the estimated
             moment taken about the pinch site or the flange?

Ground truth (contacts, pin pose) is logging only. The estimator runs with
zero noise here so curves are not blurred; its noise is reported separately.

    python -m scripts.measure.v1.measure_a3 --out build/review/a3
"""

import argparse
import copy
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pih.expert import expert_search as es
from pih.sim.peg_task import HEIGHT, HOLE_XY, Score, build_task, pin_geometry
from pih.sim.sensing import WrenchEstimator


class Captured(Exception):
    pass


def capture(model, seed, mode):
    """Run the expert to the centring probe and return (data, d)."""
    st = {}

    def hook(name, arm, **kw):
        if name == "transfer_end":
            st["d"] = kw["d"]
        if name == "before_probe":
            st["data"] = copy.copy(arm.data)
            raise Captured

    try:
        es.run(model, seed, mode=mode, hook=hook)
    except Captured:
        pass
    data = st["data"]
    data.time = 0.0
    return data, st["d"]


def contact_sum(model, data):
    pin = model.geom("pin").id
    f6 = np.zeros(6)
    out = {"floor_f": 0.0, "floor_pen": 0.0, "wall_f": 0.0, "wall_pen": 0.0, "wall_vec": np.zeros(3)}
    for i, c in enumerate(data.contact):
        if pin not in c.geom:
            continue
        other = c.geom[1] if c.geom[0] == pin else c.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        mj.mj_contactForce(model, data, i, f6)
        pen = max(0.0, -c.dist) * 1000
        fw = c.frame.reshape(3, 3).T @ f6[:3]
        fw = fw if c.geom[1] == pin else -fw
        if body == "world":
            out["floor_f"] += f6[0]
            out["floor_pen"] = max(out["floor_pen"], pen)
        elif body == "socket":
            out["wall_f"] += f6[0]
            out["wall_pen"] = max(out["wall_pen"], pen)
            out["wall_vec"] += fw
    return out


def in_hand(data):
    """Pin lower-face centre and axis in the pinch frame (slip reference)."""
    axis, tip = pin_geometry(data)
    R = data.site("pinch").xmat.reshape(3, 3)
    p = data.site("pinch").xpos
    return R.T @ (tip - p), R.T @ axis


class Rig:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.est = WrenchEstimator(model, noise=0.0)
        self.score = Score()
        self.arm = es.Arm(model, data, self.score, self.est)
        self.grip = 200

    def hold(self, dp=np.zeros(3), drot=np.zeros(3), ticks=10):
        """Keep target = measured (+) fixed lead for `ticks` commands."""
        for _ in range(ticks):
            pm, Rm = self.arm.measured()
            self.arm.pose(pm + dp, Rotation.from_rotvec(drot).as_matrix() @ Rm, self.grip)
        return self.est.value.copy()

    def move_to_tip_z(self, z_target, ticks=150, tol=0.0015):
        for _ in range(ticks):
            _, tip = pin_geometry(self.data)
            if abs(z_target - tip[2]) < 0.0001:
                break
            dz = float(np.clip(z_target - tip[2], -0.001, 0.001))
            self.hold(np.array([0, 0, dz]), ticks=1)
        self.hold(ticks=8)
        _, tip = pin_geometry(self.data)
        assert abs(z_target - tip[2]) < tol, f"tip z {tip[2]:.4f} != {z_target:.4f}"

    def centre(self, ticks=20):
        """Logging-only helper to start the wall sweeps from the bore axis."""
        for _ in range(ticks):
            _, tip = pin_geometry(self.data)
            e = np.r_[HOLE_XY - tip[:2], 0.0]
            self.hold(np.clip(e, -0.0005, 0.0005), ticks=1)
        self.hold(ticks=8)


def sweep(model, data0, d, mode, kind):
    data = copy.copy(data0)
    rig = Rig(model, data)
    tip0, axis0 = in_hand(data)
    u = np.array([-d[1], d[0], 0.0])
    rows = []
    if kind == "floor":
        rig.move_to_tip_z(0.0015)  # 1.5 mm above the floor
        tip0, axis0 = in_hand(data)
        levels = np.r_[np.arange(0, 1.0, 0.1), np.arange(1.0, 2.01, 0.25)]
        for lead in levels:
            w = rig.hold(np.array([0, 0, -lead / 1000]))
            c = contact_sum(model, data)
            tip, axis = in_hand(data)
            rows.append(dict(test="floor", pose=mode, lead_mm=lead, est_fz=w[2], floor_f=c["floor_f"],
                             floor_pen=c["floor_pen"], wall_f=c["wall_f"],
                             slip_axial_mm=float(np.linalg.norm(tip - tip0) * 1000),
                             slip_rot_deg=math.degrees(math.acos(min(1, axis @ axis0)))))
    elif kind in ("wall_d", "wall_p"):
        rig.move_to_tip_z(HEIGHT - 0.010)  # 10 mm inside the bore
        rig.centre()
        tip0, axis0 = in_hand(data)
        v = d if kind == "wall_d" else u
        for lead in np.r_[np.arange(0, 1.0, 0.1), np.arange(1.0, 2.01, 0.25)]:
            w = rig.hold(lead / 1000 * v)
            c = contact_sum(model, data)
            tip, axis = in_hand(data)
            rows.append(dict(test=kind, pose=mode, lead_mm=lead, est_lat=float(w[:3] @ (-v)),
                             tip_z_mm=float(pin_geometry(data)[1][2] * 1000),
                             wall_f=c["wall_f"], wall_lat=float(c["wall_vec"] @ (-v)),
                             wall_pen=c["wall_pen"], est_m=float(np.linalg.norm(w[3:5])),
                             slip_axial_mm=float(np.linalg.norm(tip - tip0) * 1000),
                             slip_rot_deg=math.degrees(math.acos(min(1, axis @ axis0)))))
    else:  # moment_p (tilt toward d, axis across d) / moment_d
        rig.move_to_tip_z(HEIGHT - 0.010)
        rig.centre()
        tip0, axis0 = in_hand(data)
        k = u if kind == "moment_p" else d
        for lead in np.arange(0, 3.01, 0.25):
            try:
                w = rig.hold(drot=math.radians(lead) * k)
            except es.IKError:
                rows.append(dict(test=kind, pose=mode, lead_deg=lead, note="ik_limit"))
                break
            c = contact_sum(model, data)
            tip, axis = in_hand(data)
            rows.append(dict(test=kind, pose=mode, lead_deg=lead, est_m=float(w[3:6] @ k),
                             est_m_norm=float(np.linalg.norm(w[3:5])), wall_f=c["wall_f"],
                             wall_pen=c["wall_pen"],
                             slip_axial_mm=float(np.linalg.norm(tip - tip0) * 1000),
                             slip_rot_deg=math.degrees(math.acos(min(1, axis @ axis0)))))
    return rows


def reference_point(model, data0):
    """Apply 5 N at the pin's lower-face centre; compare the estimated moment
    with r x F about the pinch site and about the flange (link_6)."""
    data = copy.copy(data0)
    rig = Rig(model, data)
    rig.move_to_tip_z(HEIGHT + 0.015, tol=0.003)  # out of the bore, free
    base = rig.hold(ticks=10)
    _, tip = pin_geometry(data)
    F = np.array([5.0, 0.0, 0.0])
    pin = model.body("pin").id
    com = data.xipos[pin].copy()
    data.xfrc_applied[pin, :3] = F
    data.xfrc_applied[pin, 3:] = np.cross(tip - com, F)
    w = rig.hold(ticks=15) - base
    data.xfrc_applied[pin] = 0
    assert contact_sum(model, data)["wall_f"] == 0
    p_pinch = data.site("pinch").xpos
    p_flange = data.body("link_6").xpos
    return dict(est_force=w[:3].tolist(), est_moment=w[3:].tolist(),
                rxF_pinch=np.cross(tip - p_pinch, F).tolist(),
                rxF_flange=np.cross(tip - p_flange, F).tolist(),
                lever_pinch_mm=float(np.linalg.norm(tip - p_pinch) * 1000))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default="build/review/a3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_task()
    allrows, refs = [], {}
    for mode in ("upright", "lying"):
        data0, d = capture(model, a.seed, mode)
        refs[mode] = reference_point(model, data0)
        for kind in ("floor", "wall_d", "wall_p", "moment_p", "moment_d"):
            rows = sweep(model, data0, d, mode, kind)
            allrows += rows
            print(mode, kind, "done", flush=True)
    keys = sorted({k for r in allrows for k in r})
    with (out / "sweeps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    (out / "reference.json").write_text(json.dumps(refs, indent=1))
    print(json.dumps(refs, indent=1))


if __name__ == "__main__":
    main()
