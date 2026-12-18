"""v2 stage 2 extras.

release   expert-independent: grasp the pin on the floor (T1 capture), open
          the gripper (ctrl 200 -> 0 in one command), simulate 1 s. Lower-face
          centre XY shift, tilt change, residual pad contacts at +0.5 s.
linear    creep vs load (0, 1, 2, 4, 6, 8 N pushing the pin end into the hand)
          for chosen combinations; increments over 0-0.4, 0.4-2.4, 2.4-12 s.
"""

import argparse
import copy
import json
import math

import mujoco as mj
import numpy as np

from scripts.measure.v2 import measure_v2_creep as mc
from scripts.measure.v2 import measure_v2_matrix as mm
from pih.sim import world_v2
from pih.sim.peg_task import HALF_HEIGHT


def release(pad, solver, mode, seed=12):
    m = world_v2.build(pad, solver)
    d = mc.capture(m, seed, mode, "T1")
    # Body-fixed end: pin_geometry's "lower end" flips for a horizontal pin.
    R0 = d.body("pin").xmat.reshape(3, 3).copy()
    end = np.array([0, 0, -HALF_HEIGHT])
    p_end = lambda: d.body("pin").xpos + d.body("pin").xmat.reshape(3, 3) @ end
    x0 = p_end()[:2].copy()
    d.ctrl[6] = 0
    out = dict(pad=pad, solver=solver, mode=mode)
    for k in range(1, 1001):
        mj.mj_step(m, d)
        if k == 500:
            out["residual_pad_contacts_0p5s"] = len(mm.contacts(m, d))
            out["xy_shift_0p5s_mm"] = float(np.linalg.norm(p_end()[:2] - x0) * 1000)
    out["xy_shift_1s_mm"] = float(np.linalg.norm(p_end()[:2] - x0) * 1000)
    out["speed_1s_mm_s"] = float(np.linalg.norm(d.joint("pin_joint").qvel[:3]) * 1000)
    out["tilt_change_deg"] = math.degrees(math.acos(min(1.0, abs(d.body("pin").xmat.reshape(3, 3)[:, 2] @ R0[:, 2]))))
    return out


def linear(pad, solver, mode, loads=(0, 1, 2, 4, 6, 8), seed=12):
    m = world_v2.build(pad, solver)
    d0 = mc.capture(m, seed, mode, "T0")
    out = []
    for L in loads:
        r = mc.hold(m, copy.copy(d0), load=float(L))
        tr = dict(r["trace"])
        e = lambda t: tr[min(tr, key=lambda x: abs(x - t))]
        out.append(dict(pad=pad, solver=solver, mode=mode, load=L, peak=r["peak_tip_err_mm"],
                        d_0_0p4=e(0.4), d_0p4_2p4=e(2.4) - e(0.4), d_2p4_12=e(12.0) - e(2.4)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/results/review/v2")
    ap.add_argument("--release-only", action="store_true")
    a = ap.parse_args()
    rel = [release(p, s, mo) for p in ("P0", "P2") for s in ("C0", "C3") for mo in ("upright", "lying")]
    for r in rel:
        print("release", r)
    import sys
    if "--release-only" in sys.argv:
        with open(f"{a.out}/release.json", "w") as f:
            json.dump(rel, f, indent=1)
        return
    lin = linear("P2", "C3", "upright") + linear("P2", "C3", "lying")
    for r in lin:
        print("linear", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with open(f"{a.out}/release.json", "w") as f:
        json.dump(rel, f, indent=1)
    with open(f"{a.out}/linearity.json", "w") as f:
        json.dump(lin, f, indent=1)


if __name__ == "__main__":
    main()
