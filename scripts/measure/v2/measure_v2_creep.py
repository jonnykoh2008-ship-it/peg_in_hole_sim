"""v2 creep metric (work order 2-1): 12 s static hold, pin pose relative to pinch.

    python -m scripts.measure.v2.measure_v2_creep --pad P0 --solver C0 --test T0 --mode lying

Tests
  T0  expert pickup + transfer, then the arm holds still (ctrl frozen) 12 s
  T1  expert pickup to the end of the grasp (pin still on the floor), hold 12 s
  TL  T0 plus a constant external force on the tracked pin end (--load N,
      world -z, i.e. pushing the pin into the hand as a floor would)

Metrics (relative to the pose at the start of the hold, pinch frame):
  tip error   |p_end(t) - p_end(0)| of a body-fixed pin end (the lower one
              at hold start), max over 12 s and at 0.4 / 2.4 / 4.8 / 12 s
  split       relative translation of the pin COM, relative rotation angle
              (axis tilt only, spin about the pin axis excluded), world XY of
              the lower-face centre, height of the lowest rim point L
Ground truth only; nothing here feeds a controller.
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
from pih.sim import world_v2
from pih.sim.peg_task import HALF_HEIGHT, PIN_RADIUS

MARKS = (0.4, 2.4, 4.8, 12.0)


class Stop(Exception):
    pass


def capture(model, seed, mode, test):
    st = {}

    def hook(name, arm, **kw):
        if name == "transfer_end" and test in ("T0", "TL"):
            st["data"] = copy.copy(arm.data)
            raise Stop

    def observe(arm, action):
        st.setdefault("prev", arm.phase)
        if test == "T1" and st["prev"] == "grasp" and arm.phase != "grasp":
            st["data"] = copy.copy(arm.data)
            raise Stop
        st["prev"] = arm.phase

    try:
        es.run(model, seed, observe, mode=mode, hook=hook)
    except Stop:
        pass
    return st["data"]


def pin_frame(data):
    b = data.body("pin")
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def pinch_frame(data):
    s = data.site("pinch")
    return s.xpos.copy(), s.xmat.reshape(3, 3).copy()


def hold(model, data, seconds=12.0, load=0.0):
    pin = model.body("pin").id
    pp, Rp = pin_frame(data)
    sp, Rs = pinch_frame(data)
    # Body-fixed end that is lower at the start of the hold.
    sign = -1.0 if (Rp[:, 2] @ [0, 0, 1]) > 0 else 1.0
    end_local = np.array([0, 0, sign * HALF_HEIGHT])
    rel0_p = Rs.T @ (pp + Rp @ end_local - sp)
    rel0_c = Rs.T @ (pp - sp)
    rel0_ax = Rs.T @ Rp[:, 2]
    tip0_xy = (pp + Rp @ end_local)[:2].copy()

    def lowest(p, R):
        ax = R[:, 2] * (-sign)  # from the tracked end toward the other end
        down = np.array([0, 0, -1.0]) + ax[2] * ax
        n = np.linalg.norm(down)
        return (p + R @ end_local + (PIN_RADIUS * down / n if n > 1e-9 else 0))[2]

    L0 = lowest(pp, Rp)
    series, peak, trace = {}, 0.0, []
    steps = int(round(seconds / model.opt.timestep))
    t0 = time.perf_counter()
    for k in range(1, steps + 1):
        if load:
            p_end = data.xpos[pin] + data.xmat[pin].reshape(3, 3) @ end_local
            F = np.array([0, 0, -load]) * (-1)  # +z pushes the end up into the hand
            data.xfrc_applied[pin, :3] = F
            data.xfrc_applied[pin, 3:] = np.cross(p_end - data.xipos[pin], F)
        mj.mj_step(model, data)
        pp, Rp = pin_frame(data)
        sp, Rs = pinch_frame(data)
        rel_p = Rs.T @ (pp + Rp @ end_local - sp)
        err = float(np.linalg.norm(rel_p - rel0_p) * 1000)
        peak = max(peak, err)
        t = k * model.opt.timestep
        if k % 50 == 0:
            trace.append((round(t, 3), round(err, 4)))
        for m in MARKS:
            if abs(t - m) < model.opt.timestep / 2:
                rel_c = Rs.T @ (pp - sp)
                ax = Rs.T @ Rp[:, 2]
                series[m] = dict(
                    tip_err_mm=err,
                    com_shift_mm=float(np.linalg.norm(rel_c - rel0_c) * 1000),
                    axis_rot_deg=math.degrees(math.acos(min(1.0, abs(ax @ rel0_ax)))),
                    lower_face_xy_mm=float(np.linalg.norm((pp + Rp @ end_local)[:2] - tip0_xy) * 1000),
                    L_height_mm=float((lowest(pp, Rp) - L0) * 1000))
    data.xfrc_applied[pin] = 0
    return dict(peak_tip_err_mm=peak, at=series, trace=trace, wall_s=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", default="P0")
    ap.add_argument("--solver", default="C0")
    ap.add_argument("--test", choices=("T0", "T1", "TL"), default="T0")
    ap.add_argument("--mode", choices=("upright", "lying"), default="lying")
    ap.add_argument("--load", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    model = world_v2.build(a.pad, a.solver)
    data = capture(model, a.seed, a.mode, a.test)
    r = hold(model, data, load=a.load if a.test == "TL" else 0.0)
    r.update(pad=a.pad, solver=a.solver, test=a.test, mode=a.mode, load=a.load, seed=a.seed)
    line = " ".join(f"{m}s:{v['tip_err_mm']:.3f}" for m, v in r["at"].items())
    print(f"{a.pad} {a.solver} {a.test} {a.mode} load={a.load} peak={r['peak_tip_err_mm']:.3f} mm | {line} | "
          f"12s com {r['at'][12.0]['com_shift_mm']:.3f} mm rot {r['at'][12.0]['axis_rot_deg']:.3f} deg "
          f"L {r['at'][12.0]['L_height_mm']:+.3f} mm xy {r['at'][12.0]['lower_face_xy_mm']:.3f} | {r['wall_s']:.1f}s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(r, default=float) + "\n")


if __name__ == "__main__":
    main()
