"""A-1: trace the 0.503-0.507 mm boundary failures through the release.

Ground truth (pin pose, contacts) is read for logging only. Per physics step
from the centring probe onwards: lower-face centre XY error (total, along d,
across d), tilt, height, XY speed of that point, pad contacts, pin-wall and
pin-floor contact force and penetration.

    python -m scripts.measure.v1.measure_a1 --seeds 50 64 79 --mode lying --out build/review/a1
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from pih.expert import expert_search as es
from pih.sim.peg_task import HOLE_XY, measure, pin_geometry

FIELDS = ("t", "phase", "err", "err_d", "err_p", "tilt", "tip_z", "speed_xy",
          "pad_l", "pad_r", "wall_n", "wall_force", "wall_pen", "floor_force", "floor_pen")


def contacts(model, data):
    pin = model.geom("pin").id
    f6 = np.zeros(6)
    out = {"pad_l": 0, "pad_r": 0, "wall_n": 0, "wall_force": 0.0, "wall_pen": 0.0,
           "floor_force": 0.0, "floor_pen": 0.0}
    for i, c in enumerate(data.contact):
        if pin not in c.geom:
            continue
        other = c.geom[1] if c.geom[0] == pin else c.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        mj.mj_contactForce(model, data, i, f6)
        pen = max(0.0, -c.dist) * 1000
        if body == "socket":
            out["wall_n"] += 1
            out["wall_force"] += f6[0]
            out["wall_pen"] = max(out["wall_pen"], pen)
        elif body == "world":
            out["floor_force"] += f6[0]
            out["floor_pen"] = max(out["floor_pen"], pen)
        elif body == "left_pad":
            out["pad_l"] = 1
        elif body == "right_pad":
            out["pad_r"] = 1
    return out


def trace(model, seed, mode):
    rows, state = [], {"on": False, "phase": "", "d": None, "marks": {}}
    vel = np.zeros(6)
    orig_step = es.step

    def logged_step(m, d, score):
        meas = orig_step(m, d, score)
        if state["on"]:
            axis, tip = pin_geometry(d)
            e = (tip[:2] - HOLE_XY) * 1000
            dv = state["d"][:2]
            u = np.array([-dv[1], dv[0]])
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body("pin").id, vel, 0)
            v_tip = vel[3:] + np.cross(vel[:3], tip - d.body("pin").xpos)
            row = dict(t=d.time, phase=state["phase"], err=float(np.linalg.norm(e)),
                       err_d=float(e @ dv), err_p=float(e @ u), tilt=meas.tilt,
                       tip_z=tip[2] * 1000, speed_xy=float(np.linalg.norm(v_tip[:2]) * 1000))
            row.update(contacts(m, d))
            rows.append(row)
        return meas

    def hook(name, arm, **kw):
        if name == "transfer_end":
            state["d"] = kw["d"]
        if name == "before_probe":
            state["on"] = True
        state["marks"][name] = arm.data.time

    def observe(arm, action):
        state["phase"] = arm.phase

    es.step = logged_step
    try:
        res = es.run(model, seed, observe, mode=mode, hook=hook)
    finally:
        es.step = orig_step
    return res, rows, state["marks"]


def snapshot(rows, t):
    i = min(range(len(rows)), key=lambda k: abs(rows[k]["t"] - t))
    return rows[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[50, 64, 79])
    ap.add_argument("--mode", default="lying")
    ap.add_argument("--out", default="build/review/a1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = es.build_task()
    summary = []
    for seed in a.seeds:
        res, rows, marks = trace(model, seed, a.mode)
        with (out / f"{a.mode}_{seed}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        pad = [r["pad_l"] or r["pad_r"] for r in rows]
        last_pad = max(i for i, p in enumerate(pad) if p)
        t_last = rows[last_pad]["t"]
        points = {
            "before_probe": marks["before_probe"],
            "before_open": marks["before_open"],
            "last_pad_contact": t_last,
            "release+0.5s": min(t_last + 0.5, rows[-1]["t"]),
        }
        snaps = {k: snapshot(rows, t) for k, t in points.items()}
        wall_rows = [r for r in rows if r["wall_n"]]
        first_wall = wall_rows[0]["t"] if wall_rows else None
        s = dict(seed=seed, pose=a.mode, outcome=res.outcome, final_err=res.error_mm,
                 points={k: {f: snaps[k][f] for f in FIELDS} for k in points},
                 first_wall_contact_t=first_wall,
                 wall_contact_at={k: snaps[k]["wall_n"] > 0 for k in points},
                 max_wall_force=max((r["wall_force"] for r in rows), default=0),
                 final_wall_pen=rows[-1]["wall_pen"], final_wall_force=rows[-1]["wall_force"])
        summary.append(s)
        print(f"seed {seed} {res.outcome} final err {res.error_mm:.4f} mm, wall contact from "
              f"{first_wall}, final pen {rows[-1]['wall_pen']:.4f} mm")
        for k, r in snaps.items():
            print(f"  {k:16s} t={r['t']:.3f} err={r['err']:.4f} (d {r['err_d']:+.3f}, p {r['err_p']:+.3f}) "
                  f"tilt={r['tilt']:.2f} z={r['tip_z']:.2f} v={r['speed_xy']:.2f} mm/s "
                  f"pads={r['pad_l']}{r['pad_r']} wall n={r['wall_n']} F={r['wall_force']:.2f} pen={r['wall_pen']:.4f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
