"""v2 stage 4: re-measurement on the confirmed world (P2 + C3).

  e0        in-hand pin pose after transfer (seeds 0-59, exact plan as in
            e0_grasp_error.py), tilt distribution
  s0        in-hand change of the pin across the S0 tilt (transfer end ->
            first S1 command), expert with default perception noise
  bias      upright release drag: expert with the release offset set to zero
            for this measurement only, error along / across d (seeds 10-49)
  a1        A-1 seeds 50 64 79 (lying) with the v1 expert parameters, and as
            a labelled variant with only the nominal in-hand model replaced
            by the v2 E0 values
  a2        lying capture map subset on the +e_p side, both parameter sets;
            the v1 grid cases that used S2 are re-run (overall success and
            success conditional on S2 being entered in v2)
Ground truth for logging only. The expert source file is never modified;
variants are applied in memory and labelled in every record.
"""

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.data import e0_grasp_error as e0
from pih.expert import expert_search as es
from pih.sim import world_v2

OUT = Path("docs/results/review/v2")
import os
V2 = tuple(os.environ.get("WORLD", "P2,C3").split(","))
_model = None
_nominal = None


def nominal_v2(path=OUT / "e0_v2.csv"):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for pose in ("upright", "lying"):
        a = np.array([[float(x[k]) for k in ("tip_x_mm", "tip_y_mm", "tip_z_mm", "ax", "ay", "az")]
                      for x in rows if x["pose"] == pose])
        m = a.mean(0)
        ax = m[3:] / np.linalg.norm(m[3:])
        out[pose] = (m[:3] / 1000, ax)
    return out


def _init(params):
    global _model, _nominal
    _model = world_v2.build(*V2)
    if params == "v2nominal":
        for pose, val in nominal_v2().items():
            es.NOMINAL[pose] = val
    _nominal = params


def run_e0(seeds=60):
    model = world_v2.build(*V2)
    rows = [e0.transfer_state(model, s, m) for s in range(seeds) for m in ("upright", "lying")]
    with (OUT / "e0_v2.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for pose in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == pose]
        tip = np.array([[x["tip_x_mm"], x["tip_y_mm"], x["tip_z_mm"]] for x in r])
        ax = np.array([[x["ax"], x["ay"], x["az"]] for x in r])
        tilt = np.array([x["tilt_deg"] for x in r])
        print(f"E0 v2 {pose}: grasped {sum(x['grasped'] for x in r)}/{len(r)} tip mean {tip.mean(0).round(2)} "
              f"std {tip.std(0).round(2)} axis mean {ax.mean(0).round(4)} | tilt mean {tilt.mean():.2f} "
              f"p95 {np.percentile(tilt, 95):.2f} max {tilt.max():.2f} deg")


def s0_change(seed_mode):
    seed, mode = seed_mode
    st = {}

    def hook(name, arm, **kw):
        if name == "transfer_end":
            st["a"] = e0_local(arm.data)

    def observe(arm, action):
        if arm.phase == "S1" and "b" not in st:
            st["b"] = e0_local(arm.data)

    es.run(_model, seed, observe, mode=mode, hook=hook)
    if "a" not in st or "b" not in st:
        return dict(seed=seed, pose=mode, ok=False)
    dt = np.linalg.norm(st["b"][0] - st["a"][0])
    da = np.degrees(np.arccos(min(1.0, abs(st["b"][1] @ st["a"][1]))))
    return dict(seed=seed, pose=mode, ok=True, tip_shift_mm=float(dt), axis_change_deg=float(da))


def e0_local(data):
    from pih.sim.peg_task import pin_geometry

    axis, tip = pin_geometry(data)
    R = data.site("pinch").xmat.reshape(3, 3)
    p = data.site("pinch").xpos
    return R.T @ (tip - p) * 1000, R.T @ axis


def bias_job(seed):
    es.RELEASE_BIAS["upright"] = (0.0, 0.0)  # measurement only, in this worker
    r = es.run(_model, seed, mode="upright")
    return dict(seed=seed, outcome=r.outcome, err=r.error_mm, ed=r.err_d_mm, ep=r.err_perp_mm)


def a1_job(seed):
    r = es.run(_model, seed, mode="lying")
    return dict(params=_nominal, seed=seed, outcome=r.outcome, failure=r.failure, err=r.error_mm,
                seconds=r.seconds, backoffs=r.backoffs)


def a2_job(args):
    from scripts.measure.v1 import measure_a2 as ma2

    ma2._model = _model
    out = ma2.job(args)
    out["params"] = _nominal
    return out


def pool(params, fn, jobs):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(params,)) as ex:
        return list(ex.map(fn, jobs, chunksize=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("e0", "s0", "bias", "a1", "a2"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "e0":
        run_e0()
    elif a.part == "s0":
        rows = pool("v1", s0_change, [(s, m) for s in range(10, 30) for m in ("upright", "lying")])
        json.dump(rows, open(OUT / f"s0_change_{V2[0]}{V2[1]}.json", "w"), indent=1)
        for m in ("upright", "lying"):
            r = [x for x in rows if x["pose"] == m and x["ok"]]
            print(f"S0 change {m}: n={len(r)} tip shift mean {np.mean([x['tip_shift_mm'] for x in r]):.3f} "
                  f"max {np.max([x['tip_shift_mm'] for x in r]):.3f} mm, axis change mean "
                  f"{np.mean([x['axis_change_deg'] for x in r]):.3f} max {np.max([x['axis_change_deg'] for x in r]):.3f} deg")
    elif a.part == "bias":
        rows = pool("v1", bias_job, list(range(10, 50)))
        json.dump(rows, open(OUT / "release_bias_v2.json", "w"), indent=1)
        ok = [x for x in rows if x["outcome"] == "success"]
        ed = np.array([x["ed"] for x in rows]); ep = np.array([x["ep"] for x in rows])
        print(f"upright release drag (bias 0): success {len(ok)}/{len(rows)} along d {ed.mean():+.3f} ± {ed.std():.3f} "
              f"across {ep.mean():+.3f} ± {ep.std():.3f} mm, |err| mean {np.mean([x['err'] for x in rows]):.3f}")
    elif a.part == "a1":
        rows = pool("v1", a1_job, [50, 64, 79]) + pool("v2nominal", a1_job, [50, 64, 79])
        json.dump(rows, open(OUT / "a1_v2.json", "w"), indent=1)
        for x in rows:
            print(f"A-1 v2 [{x['params']}] seed {x['seed']}: {x['outcome']} {x['failure']} err {x['err']:.4f} t {x['seconds']:.2f}")
    elif a.part == "a2":
        v1 = list(csv.DictReader(open("docs/results/review/a2_lying.csv")))
        subset = [(12, "lying", float(d), float(p)) for d in (-2.0, -1.0, 0.0, 1.0, 2.0) for p in (1.0, 2.0, 3.0, 4.0)]
        s2cases = [(12, "lying", float(x["e_d"]), float(x["e_p"])) for x in v1 if int(x["s2_ticks"]) > 0]
        res = {}
        for params in ("v1", "v2nominal"):
            res[params] = dict(subset=pool(params, a2_job, subset), s2=pool(params, a2_job, s2cases))
        json.dump(res, open(OUT / "a2_v2.json", "w"), indent=1, default=float)
        v1map = {(float(x["e_d"]), float(x["e_p"])): x for x in v1}
        for params, r in res.items():
            sub = r["subset"]
            ok = sum(x["outcome"] == "success" for x in sub)
            ok1 = sum(v1map[(x["e_d"], x["e_p"])]["outcome"] == "success" for x in sub)
            dyn = sum(x["min_L_depth_s12"] >= 1.0 for x in sub)
            dyn1 = sum(float(v1map[(x["e_d"], x["e_p"])]["min_L_depth_s12"]) >= 1.0 for x in sub)
            s2 = r["s2"]
            entered = [x for x in s2 if x["s2_ticks"] > 0]
            print(f"A-2 v2 [{params}] +e_p subset: success {ok}/{len(sub)} (v1 {ok1}), entered bore {dyn}/{len(sub)} (v1 {dyn1}) | "
                  f"v1-S2 cases re-run: success {sum(x['outcome'] == 'success' for x in s2)}/{len(s2)}, "
                  f"S2 entered in v2 {len(entered)}, conditional success {sum(x['outcome'] == 'success' for x in entered)}/{len(entered)}")


if __name__ == "__main__":
    main()
