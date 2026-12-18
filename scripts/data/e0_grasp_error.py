"""E0: in-hand pin pose after transfer, before any ground-truth correction.

Runs the existing pickup and transfer stages, then reports where the lower
pin end sits relative to the pinch frame. This is the offset a sensorless
insertion must absorb.
"""

import argparse
import csv

import mujoco as mj
import numpy as np

from pih.expert.expert import actions, plan
from pih.sim.peg_task import HOLE_XY, Score, apply_action, build_task, measure, pin_geometry, reset


def transfer_state(model, seed, mode):
    data = reset(model, seed, mode=mode)
    score = Score()
    for stage in plan(model, data):
        for a in actions(data.ctrl.copy(), stage):
            m = apply_action(model, data, score, a)
    axis, tip = pin_geometry(data)
    R = data.site("pinch").xmat.reshape(3, 3)
    local_tip = R.T @ (tip - data.site("pinch").xpos)
    local_axis = R.T @ axis
    return dict(
        seed=seed,
        pose=mode,
        grasped=m.grasped,
        tip_x_mm=local_tip[0] * 1000,
        tip_y_mm=local_tip[1] * 1000,
        tip_z_mm=local_tip[2] * 1000,
        ax=local_axis[0],
        ay=local_axis[1],
        az=local_axis[2],
        world_err_mm=np.linalg.norm(tip[:2] - HOLE_XY) * 1000,
        tilt_deg=m.tilt,
        t=data.time,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=60)
    p.add_argument("--out", default="build/e0_grasp.csv")
    a = p.parse_args()
    model = build_task()
    rows = [transfer_state(model, s, m) for s in range(a.seeds) for m in ("upright", "lying")]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for pose in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == pose]
        tip = np.array([[x["tip_x_mm"], x["tip_y_mm"], x["tip_z_mm"]] for x in r])
        err = np.array([x["world_err_mm"] for x in r])
        tilt = np.array([x["tilt_deg"] for x in r])
        print(f"{pose}: n={len(r)} grasped={sum(x['grasped'] for x in r)}")
        print("  local tip mean", tip.mean(0).round(2), "std", tip.std(0).round(2))
        print(f"  world XY err  mean {err.mean():.2f} p95 {np.percentile(err,95):.2f} max {err.max():.2f} mm")
        print(f"  tilt          mean {tilt.mean():.2f} p95 {np.percentile(tilt,95):.2f} max {tilt.max():.2f} deg")
        print(f"  time after transfer {r[0]['t']:.2f} s")


if __name__ == "__main__":
    main()
