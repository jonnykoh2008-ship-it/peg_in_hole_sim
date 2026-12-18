"""v2 stage 2: reduced matrix (pads P0/P2 x solvers C0/C3; C2b == C0).

Per combination and pose (seed 12), ground truth for logging only:
  creep      12 s static hold, unloaded (T0) and with 4 N pushing the pin end
             into the hand (TL), metric of work order 2-1
  grip       pad normal force, per-contact load, effective contact count and
             spacing along the pin axis; theory (2-2): axial mu_i N_i sum,
             torsion about the pad normal mu N l/4 (uniform line) and mu N l/2
             (upper bound) per pad with l the pad/pin overlap, condim-4 local
             torsion (0.005 N per N) reported separately
  measured   smallest step load whose 0.5 s response exceeds 0.1 mm (force
             along the pin axis) or 0.133 deg (torque about the pad normal /
             about the third axis), each level from the same captured state
  release    full expert episode: pin motion from opening to last pad contact,
             residual pad contact 0.5 s after opening, outcome
  time       wall time of the 12 s hold and of the episode
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from pih.expert import expert_search as es
from scripts.measure.v2 import measure_v2_creep as mc
from pih.sim import world_v2
from pih.sim.peg_task import HALF_HEIGHT, pin_geometry

FORCES = (2, 5, 10, 20, 30, 45, 60, 80)
TORQUES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)


def contacts(model, data):
    pin = model.geom("pin").id
    f6 = np.zeros(6)
    out = []
    for i, c in enumerate(data.contact):
        if pin not in c.geom:
            continue
        other = c.geom[1] if c.geom[0] == pin else c.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        if body not in ("left_pad", "right_pad"):
            continue
        mj.mj_contactForce(model, data, i, f6)
        out.append(dict(body=body, geom=model.geom(other).name, pos=c.pos.copy(), N=float(f6[0]),
                        mu=float(c.friction[0]), mu_t=float(c.friction[2]) if c.dim >= 4 else 0.0,
                        normal=c.frame[:3].copy()))
    return out


def overlap_len(model, data, body):
    """Length of pin axis covered by the finger's pad boxes (geometric)."""
    axis = data.body("pin").xmat.reshape(3, 3)[:, 2]
    c = data.body("pin").xpos
    lo, hi = np.inf, -np.inf
    for g in range(model.ngeom):
        if model.body(model.geom_bodyid[g]).name != body or model.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
            continue
        R = data.geom_xmat[g].reshape(3, 3)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    p = data.geom_xpos[g] + R @ (model.geom_size[g] * [sx, sy, sz])
                    s = (p - c) @ axis
                    lo, hi = min(lo, s), max(hi, s)
    return max(0.0, min(hi, HALF_HEIGHT) - max(lo, -HALF_HEIGHT))


def grip_state(model, data):
    cs = contacts(model, data)
    axis = data.body("pin").xmat.reshape(3, 3)[:, 2]
    c = data.body("pin").xpos
    res = {"axial_limit_N": float(sum(x["mu"] * x["N"] for x in cs))}
    for side in ("left_pad", "right_pad"):
        s = [x for x in cs if x["body"] == side]
        N = sum(x["N"] for x in s)
        mu = (sum(x["mu"] * x["N"] for x in s) / N) if N else 0.0
        l = overlap_len(model, data, side)
        along = sorted(float((x["pos"] - c) @ axis * 1000) for x in s)
        res[side] = dict(n=len(s), N=float(N), per_contact=[round(x["N"], 2) for x in s],
                         geoms=[x["geom"] for x in s], along_axis_mm=[round(v, 2) for v in along],
                         spacing_mm=float(along[-1] - along[0]) if len(along) > 1 else 0.0,
                         overlap_mm=l * 1000, torsion_uniform_Nm=mu * N * l / 4,
                         torsion_upper_Nm=mu * N * l / 2,
                         torsion_local_condim4_Nm=float(sum(x["mu_t"] * x["N"] for x in s)))
    return res


def respond(model, data0, wrench_world, seconds=0.5):
    """Displacement (mm) and rotation (deg) of the pin in the pinch frame."""
    data = copy.copy(data0)
    pin = model.body("pin").id
    pp, Rp = mc.pin_frame(data)
    sp, Rs = mc.pinch_frame(data)
    end = np.array([0, 0, -HALF_HEIGHT if Rp[2, 2] > 0 else HALF_HEIGHT])
    r0 = Rs.T @ (pp + Rp @ end - sp)
    R0 = Rs.T @ Rp
    for _ in range(int(seconds / model.opt.timestep)):
        data.xfrc_applied[pin] = wrench_world
        mj.mj_step(model, data)
    pp, Rp = mc.pin_frame(data)
    sp, Rs = mc.pinch_frame(data)
    d = float(np.linalg.norm(Rs.T @ (pp + Rp @ end - sp) - r0) * 1000)
    ang = math.degrees(np.linalg.norm(
        __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(R0.T @ (Rs.T @ Rp)).as_rotvec()))
    return d, ang


def resistance(model, data0):
    axis = data0.body("pin").xmat.reshape(3, 3)[:, 2]
    n = data0.body("left_pad").xpos - data0.body("right_pad").xpos
    n -= (n @ axis) * axis
    n /= np.linalg.norm(n)
    third = np.cross(axis, n)
    out = {}
    base_d, base_a = respond(model, data0, np.zeros(6))
    out["unloaded_0.5s"] = dict(mm=base_d, deg=base_a)
    for name, vec, levels, kind in (("axial_force_N", axis, FORCES, "f"),
                                    ("torque_pad_normal_Nm", n, TORQUES, "t"),
                                    ("torque_third_axis_Nm", third, TORQUES, "t")):
        hit = None
        trace = []
        for L in levels:
            w = np.r_[L * vec, np.zeros(3)] if kind == "f" else np.r_[np.zeros(3), L * vec]
            d, a = respond(model, data0, w)
            trace.append((L, round(d, 4), round(a, 4)))
            if hit is None and (d > 0.1 if kind == "f" else a > 0.133):
                hit = L
                break
        out[name] = dict(first_level_exceeding=hit, trace=trace)
    return out


def release_episode(model, seed, mode):
    st = {"open": None, "rows": []}

    def hook(name, arm, **kw):
        if name == "before_open":
            st["open"] = arm.data.time
            st["tip0"] = pin_geometry(arm.data)[1].copy()

    def observe(arm, action):
        if st["open"] is not None:
            cs = contacts(arm.model, arm.data)
            st["rows"].append((arm.data.time, len(cs), pin_geometry(arm.data)[1].copy()))

    t0 = time.perf_counter()
    res = es.run(model, seed, observe, mode=mode, hook=hook)
    wall = time.perf_counter() - t0
    rows = st["rows"]
    last = max((i for i, r in enumerate(rows) if r[1] > 0), default=None)
    move = float(np.linalg.norm(rows[last][2][:2] - st["tip0"][:2]) * 1000) if last is not None else float("nan")
    resid = [r[1] for r in rows if st["open"] is not None and r[0] - st["open"] >= 0.5]
    return dict(outcome=res.outcome, failure=res.failure, final_err_mm=res.error_mm,
                seconds=res.seconds, xy_move_open_to_last_contact_mm=move,
                residual_pad_contacts_after_0p5s=int(resid[0]) if resid else 0, wall_s=wall)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", required=True)
    ap.add_argument("--solver", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--load", type=float, default=4.0)
    ap.add_argument("--out", default="docs/results/review/v2/matrix.jsonl")
    a = ap.parse_args()
    model = world_v2.build(a.pad, a.solver)
    rec = dict(pad=a.pad, solver=a.solver, mode=a.mode, seed=a.seed)
    data0 = mc.capture(model, a.seed, a.mode, "T0")
    rec["grip"] = grip_state(model, data0)
    rec["creep_T0"] = mc.hold(model, copy.copy(data0))
    rec["creep_TL"] = mc.hold(model, copy.copy(data0), load=a.load)
    rec["resistance"] = resistance(model, data0)
    rec["release"] = release_episode(model, a.seed, a.mode)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
    g = rec["grip"]
    print(f"{a.pad} {a.solver} {a.mode}: creep T0 {rec['creep_T0']['peak_tip_err_mm']:.3f} TL{a.load:g}N "
          f"{rec['creep_TL']['peak_tip_err_mm']:.3f} mm | contacts L{g['left_pad']['n']} R{g['right_pad']['n']} "
          f"N {g['left_pad']['N']:.1f}/{g['right_pad']['N']:.1f} spacing {g['left_pad']['spacing_mm']:.1f}/{g['right_pad']['spacing_mm']:.1f} mm "
          f"axial limit {g['axial_limit_N']:.1f} N | measured axial {rec['resistance']['axial_force_N']['first_level_exceeding']} N "
          f"twist {rec['resistance']['torque_pad_normal_Nm']['first_level_exceeding']} third {rec['resistance']['torque_third_axis_Nm']['first_level_exceeding']} N·m "
          f"| release {rec['release']['outcome']} move {rec['release']['xy_move_open_to_last_contact_mm']:.3f} mm "
          f"| hold {rec['creep_T0']['wall_s']:.2f}s episode {rec['release']['wall_s']:.2f}s")


if __name__ == "__main__":
    main()
