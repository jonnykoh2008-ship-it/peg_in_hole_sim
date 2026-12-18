"""B-1: S2 hole test reference, S1 contact height ("contact", current) vs the
rim height used by S1 itself ("rim"). World P2 C3, recalibrated parameters.

    python -m scripts.measure.v2.measure_v2_b1 a2     # lying capture subset + v1 S2 cases
    python -m scripts.measure.v2.measure_v2_b1 val    # val split, both poses

a2 uses the stage 4 job (perception noise 0, injected belief error), so the
cases are the same as in a2_v2.json. val uses the default perception noise.
"""

import argparse
import collections
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es
from pih.expert import params as P
from pih.sim import world_v2
from scripts.measure.v1 import measure_a2 as ma2
from scripts.measure.v2 import calibrate_v2 as C

OUT = Path("docs/results/review/v2/b1")
_model = None


def _init():
    global _model
    _model = world_v2.build("P2", "C3")
    ma2._model = _model
    P.apply(P.load())


def a2_job(args):
    out = ma2.job(args)
    out["s2_ref"] = args[4]["s2_ref"]
    return out


def val_job(args):
    seed, pose, ref = args
    r = es.run(_model, seed, mode=pose, cfg=es.Config(s2_ref=ref))
    return dict(seed=seed, pose=pose, s2_ref=ref, outcome=r.outcome, failure=r.failure, err=r.error_mm,
                seconds=r.seconds, spiral_ticks=r.spiral_ticks)


def pool(fn, jobs):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        return list(ex.map(fn, jobs, chunksize=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("a2", "val"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == "a2":
        v1 = list(csv.DictReader(open("docs/results/review/a2_lying.csv")))
        subset = [(12, "lying", float(d), float(p)) for d in (-2.0, -1.0, 0.0, 1.0, 2.0) for p in (1.0, 2.0, 3.0, 4.0)]
        s2 = [(12, "lying", float(x["e_d"]), float(x["e_p"])) for x in v1 if int(x["s2_ticks"]) > 0]
        res = {}
        for ref in ("contact", "rim"):
            ex = {"s2_ref": ref}
            res[ref] = dict(subset=pool(a2_job, [j + (ex,) for j in subset]), s2=pool(a2_job, [j + (ex,) for j in s2]))
            for name, rows in res[ref].items():
                ent = [x for x in rows if x["s2_ticks"] > 0]
                fails = collections.Counter(x["failure"] for x in rows if x["outcome"] != "success")
                print(f"{ref:7s} {name:6s}: success {sum(x['outcome'] == 'success' for x in rows)}/{len(rows)}, "
                      f"entered S2 {len(ent)}, found {sum(x['s2_found'] for x in ent)}, "
                      f"success | S2 {sum(x['outcome'] == 'success' for x in ent)}/{len(ent)}, fails {dict(fails.most_common(5))}")
        json.dump(res, open(OUT / "a2.json", "w"), indent=1, default=float)
    else:
        # "contact" on the val split is calibrate_v2 eval (same config); only "rim" is run here.
        rows = pool(val_job, [(s, m, "rim") for s in C.VAL for m in ("upright", "lying")])
        json.dump(rows, open(OUT / "val.json", "w"), indent=1)
        for ref in ("rim",):
            for pose in ("upright", "lying"):
                r = [x for x in rows if x["s2_ref"] == ref and x["pose"] == pose]
                print(f"{ref:7s} {pose:7s}: {sum(x['outcome'] == 'success' for x in r)}/{len(r)}, "
                      f"S2 used {sum(x['spiral_ticks'] > 0 for x in r)}, err mean {np.mean([x['err'] for x in r]):.3f} mm")


if __name__ == "__main__":
    main()
