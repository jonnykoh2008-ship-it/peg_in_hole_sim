"""v2 nominal recalibration on calibration-only seeds, then evaluation.

    python -m scripts.measure.v2.calibrate_v2 e0      # in-hand pin pose after transfer
    python -m scripts.measure.v2.calibrate_v2 bias    # upright release drag, bias 0
    python -m scripts.measure.v2.calibrate_v2 write   # pih/expert/params_v2.json
    python -m scripts.measure.v2.calibrate_v2 eval    # val positions + S0 in-hand change

Seeds
  calibration  train split, list positions 100-159 (60 seeds). Disjoint from
               the val/test splits and from the diagnostic seeds 10-12, 50,
               64, 79 used elsewhere.
  evaluation   val split (50 positions), both poses. The test split is untouched.

The pin end is fixed to the pin body (no "currently lower end" choice), so a
horizontal pin cannot switch ends between samples. Ground truth is used for
logging and calibration only; the expert source is not modified.
"""

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pih.expert import expert_search as es
from pih.expert import params as P
from pih.expert.expert import actions, plan
from pih.sim import world_v2
from pih.sim.peg_task import HALF_HEIGHT, Score, apply_action, reset

OUT = Path("docs/results/review/v2/calib")
WORLD = ("P2", "C3")
SPLIT = list(csv.DictReader(open("docs/results/double_split.csv")))
CALIB = [int(r["seed"]) for r in SPLIT if r["split"] == "train"][100:160]
VAL = [int(r["seed"]) for r in SPLIT if r["split"] == "val"]
_model = None


def pin_ends(data):
    """Both body-fixed pin ends (world), +z end first, and the body +z axis."""
    pin = data.body("pin")
    z = pin.xmat.reshape(3, 3)[:, 2]
    return pin.xpos + HALF_HEIGHT * z, pin.xpos - HALF_HEIGHT * z, z


def in_hand(data, pose, sign=None):
    """Insertion end and axis (pointing from that end into the pin) in the pinch frame.

    sign selects the body end (+1: +z end). If None it is chosen once by the
    convention of the nominal model: upright -> world-lower end, lying -> end
    with negative pinch-frame x. Returns (tip_m, axis, sign, R_pin_in_pinch).
    """
    R = data.site("pinch").xmat.reshape(3, 3)
    p = data.site("pinch").xpos
    top, bot, z = pin_ends(data)
    if sign is None:
        if pose == "upright":
            sign = 1 if top[2] < bot[2] else -1
        else:
            sign = 1 if (R.T @ (top - p))[0] < (R.T @ (bot - p))[0] else -1
    end = top if sign > 0 else bot
    axis = -sign * z  # from the insertion end into the pin
    Rpin = R.T @ data.body("pin").xmat.reshape(3, 3)
    return R.T @ (end - p), R.T @ axis, sign, Rpin


def _init(params=None):
    global _model
    _model = world_v2.build(*WORLD)
    if params:
        P.apply(P.load(params))


def _init_world(pad, solver):
    global _model
    _model = world_v2.build(pad, solver)


def pool(fn, jobs, params=None):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(params,)) as ex:
        return list(ex.map(fn, jobs, chunksize=2))


def e0_job(args):
    seed, pose = args
    data = reset(_model, seed, mode=pose)
    score = Score()
    for stage in plan(_model, data):
        for a in actions(data.ctrl.copy(), stage):
            m = apply_action(_model, data, score, a)
    tip, axis, sign, _ = in_hand(data, pose)
    return dict(seed=seed, pose=pose, grasped=bool(m.grasped), sign=sign,
                tip_mm=(tip * 1000).tolist(), axis=axis.tolist())


def bias_job(seed):
    es.RELEASE_BIAS["upright"] = (0.0, 0.0)  # measurement only, in this worker
    r = es.run(_model, seed, mode="upright")
    return dict(seed=seed, outcome=r.outcome, err=r.error_mm, ed=r.err_d_mm, ep=r.err_perp_mm)


def eval_job(args):
    seed, pose = args
    st = {}

    def hook(name, arm, **kw):
        if name == "transfer_end":
            st["a"] = in_hand(arm.data, pose)

    def observe(arm, action):
        if arm.phase == "S1" and "b" not in st and "a" in st:
            st["b"] = in_hand(arm.data, pose, st["a"][2])
            top, bot, _ = pin_ends(arm.data)
            st["same_end"] = bool((top[2] < bot[2]) == (st["a"][2] > 0))

    r = es.run(_model, seed, observe, mode=pose, hook=hook)
    out = dict(seed=seed, pose=pose, outcome=r.outcome, failure=r.failure, err=r.error_mm,
               seconds=r.seconds, err_d=r.err_d_mm, err_p=r.err_perp_mm, s0=None)
    if "a" in st and "b" in st:
        (ta, aa, _, Ra), (tb, ab, _, Rb) = st["a"], st["b"]
        rv = Rotation.from_matrix(Rb @ Ra.T).as_rotvec()
        out["s0"] = dict(
            tip_shift_mm=((tb - ta) * 1000).tolist(),
            axis_change_deg=float(np.degrees(np.arccos(np.clip(aa @ ab, -1, 1)))),
            rotvec_deg=np.degrees(rv).tolist(),
            lever_mm=float(np.linalg.norm(ta) * 1000),
            same_end=st["same_end"],
        )
    return out


def summarise_e0(rows):
    out = {}
    for pose in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == pose]
        tip = np.array([x["tip_mm"] for x in r]); ax = np.array([x["axis"] for x in r])
        m = ax.mean(0)
        out[pose] = dict(n=len(r), grasped=sum(x["grasped"] for x in r),
                         signs=sorted({x["sign"] for x in r}), tip_mean_mm=tip.mean(0).tolist(),
                         tip_std_mm=tip.std(0).tolist(), axis_mean=(m / np.linalg.norm(m)).tolist())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("e0", "bias", "write", "eval"))
    ap.add_argument("--params", default=str(P.V2))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "e0":
        rows = pool(e0_job, [(s, m) for s in CALIB for m in ("upright", "lying")])
        s = summarise_e0(rows)
        json.dump(dict(seeds=CALIB, rows=rows, summary=s), open(OUT / "e0.json", "w"), indent=1)
        for pose, v in s.items():
            print(pose, json.dumps(v))
    elif a.part == "bias":
        # Release drag is measured with the recalibrated nominal model (bias set to 0).
        tmp = OUT / "params_nominal_only.json"
        e0 = json.load(open(OUT / "e0.json"))["summary"]
        tmp.write_text(json.dumps(_params(e0, (0.0, 0.0)), indent=1))
        rows = pool(bias_job, CALIB, str(tmp))
        json.dump(rows, open(OUT / "bias.json", "w"), indent=1)
        ed = np.array([x["ed"] for x in rows]); ep = np.array([x["ep"] for x in rows])
        print(f"upright release drag: success {sum(x['outcome'] == 'success' for x in rows)}/{len(rows)} "
              f"d {ed.mean():+.3f} ± {ed.std():.3f}  perp {ep.mean():+.3f} ± {ep.std():.3f} mm")
    elif a.part == "write":
        e0 = json.load(open(OUT / "e0.json"))["summary"]
        b = json.load(open(OUT / "bias.json"))
        bias = (float(np.mean([x["ed"] for x in b])), float(np.mean([x["ep"] for x in b])))
        P.V2.write_text(json.dumps(_params(e0, bias), indent=1) + "\n")
        print(P.V2.read_text())
    elif a.part == "eval":
        rows = pool(eval_job, [(s, m) for s in VAL for m in ("upright", "lying")], a.params)
        json.dump(dict(params=a.params, rows=rows), open(OUT / f"eval_{Path(a.params).stem}.json", "w"), indent=1)
        for pose in ("upright", "lying"):
            r = [x for x in rows if x["pose"] == pose]
            ok = [x for x in r if x["outcome"] == "success"]
            fails = {}
            for x in r:
                if x["outcome"] != "success":
                    k = x["failure"] or "seat>0.5mm"
                    fails[k] = fails.get(k, 0) + 1
            print(f"{pose}: {len(ok)}/{len(r)} fails {fails} err mean {np.mean([x['err'] for x in ok]):.3f} mm")


def _params(e0, bias):
    return dict(
        world="P2 C3", source="scripts/measure/v2/calibrate_v2.py",
        calibration_seeds="train split list positions 100-159",
        nominal={p: dict(tip_m=(np.array(e0[p]["tip_mean_mm"]) / 1000).tolist(), axis=e0[p]["axis_mean"])
                 for p in ("upright", "lying")},
        release_bias_mm=dict(upright=list(bias)),
    )


if __name__ == "__main__":
    main()
