"""v2 stage 5: the existing expert (v1 parameters, frozen) on the validation
positions of docs/results/double_split.csv, on v1 (P0 C0) and v2 (P2 C3).
The existing ACT weights are not in this workspace (build/ is not versioned)."""
import csv, json, multiprocessing as mp, os, sys
from concurrent.futures import ProcessPoolExecutor
from pih.expert import expert_search as es
from pih.sim import world_v2
_m = None
def _init(pad, solver):
    global _m
    _m = world_v2.build(pad, solver)
def job(a):
    seed, mode = a
    r = es.run(_m, seed, mode=mode)
    return dict(seed=seed, pose=mode, outcome=r.outcome, failure=r.failure, err=r.error_mm, seconds=r.seconds)
if __name__ == "__main__":
    seeds = [int(r["seed"]) for r in csv.DictReader(open("docs/results/double_split.csv")) if r["split"] == "val"]
    jobs = [(s, m) for s in seeds for m in ("upright", "lying")]
    out = {}
    for pad, solver in (("P0", "C0"), ("P2", "C3")):
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(pad, solver)) as ex:
            rows = list(ex.map(job, jobs, chunksize=4))
        out[f"{pad}{solver}"] = rows
        for m in ("upright", "lying"):
            r = [x for x in rows if x["pose"] == m]
            fails = {}
            for x in r:
                if x["outcome"] != "success":
                    fails[x["failure"] or "seat>0.5mm"] = fails.get(x["failure"] or "seat>0.5mm", 0) + 1
            print(f"{pad} {solver} {m}: {sum(x['outcome'] == 'success' for x in r)}/{len(r)} fails {fails}")
    json.dump(out, open("docs/results/review/v2/stage5_expert_val.json", "w"), indent=1)
