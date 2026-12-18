"""A-2: 2-D capture region of S1/S2 around the S0 target.

Perception noise is zero. A known world-frame error e = (e_d, e_p) is put
into the controller's belief only (Config.belief_err_mm), so the real pin
lands e away from where the controller thinks it is. Ground truth is logged
per tick for three maps:
  geometric   the true lowest rim point L lies over the bore at S1 start
  dynamic     L actually goes 1 mm below the rim during S1/S2
  controller  the episode succeeds
plus the S1 cue (position / force / none), L depth below the rim at the
first pin-socket contact, S2 use, duration and success.

    python -m scripts.measure.v1.measure_a2 --mode upright --out build/review/a2
"""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es
from pih.sim.peg_task import HEIGHT, HOLE_XY, PIN_RADIUS, RADIUS, build_task, pin_geometry

_model = None


def _init():
    global _model
    _model = build_task()


def lowest_point(data):
    axis, tip = pin_geometry(data)
    down = np.array([0, 0, -1.0]) + axis[2] * axis
    n = np.linalg.norm(down)
    return tip + (PIN_RADIUS * down / n if n > 1e-9 else 0)


def touching_socket(model, data):
    pin = model.geom("pin").id
    for c in data.contact:
        if pin in c.geom:
            other = c.geom[1] if c.geom[0] == pin else c.geom[0]
            if model.body(model.geom_bodyid[other]).name == "socket":
                return True
    return False


def job(args):
    seed, mode, ed, ep = args[:4]
    extra = args[4] if len(args) > 4 else {}
    cfg = es.Config(perception_mm=0.0, perception_deg=0.0, belief_err_mm=(ed, ep), **extra)
    info = dict(seed=seed, pose=mode, e_d=ed, e_p=ep, cue="", L_r_start=np.nan,
                L_depth_first_contact=np.nan, min_L_depth_s12=np.nan, s2_found=False,
                s2_ticks=0, t_s1_start=np.nan, t_s3_start=np.nan)
    st = {"in": False, "contact": False, "min": -np.inf}

    def observe(arm, action):
        ph = arm.phase
        if ph in ("S1", "S2"):
            L = lowest_point(arm.data)
            depth = (HEIGHT - L[2]) * 1000
            if not st["in"]:
                st["in"] = True
                info["t_s1_start"] = arm.data.time
                info["L_r_start"] = float(np.linalg.norm(L[:2] - HOLE_XY) * 1000)
            st["min"] = max(st["min"], depth)
            if not st["contact"] and touching_socket(arm.model, arm.data):
                st["contact"] = True
                info["L_depth_first_contact"] = depth
        if ph == "S3" and np.isnan(info["t_s3_start"]):
            info["t_s3_start"] = arm.data.time

    def hook(name, arm, **kw):
        if name == "s1_end":
            info["cue"] = kw["cue"]
        if name == "s2_found":
            info["s2_found"] = True

    res = es.run(_model, seed, observe, mode=mode, cfg=cfg, hook=hook)
    info.update(min_L_depth_s12=st["min"], s2_ticks=res.spiral_ticks, outcome=res.outcome,
                failure=res.failure, seconds=res.seconds, final_err=res.error_mm,
                backoffs=res.backoffs)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("upright", "lying"), required=True)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--out", default="build/review/a2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eds = np.round(np.arange(-4.0, 2.0 + 1e-9, a.step), 3)
    eps = np.round(np.arange(-6.0, 6.0 + 1e-9, a.step), 3)
    jobs = [(a.seed, a.mode, float(d), float(p)) for d in eds for p in eps]
    rows = []
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init) as pool:
        for i, r in enumerate(pool.map(job, jobs, chunksize=4)):
            rows.append(r)
            if i % 25 == 0:
                print(i, len(jobs), r["e_d"], r["e_p"], r["cue"], r["outcome"], flush=True)
    with (out / f"{a.mode}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["outcome"] == "success" for r in rows)
    print(f"{a.mode}: success {ok}/{len(rows)}")


if __name__ == "__main__":
    main()
