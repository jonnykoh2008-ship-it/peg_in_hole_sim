"""Fill failed (seed, pose) demonstrations up to the target count per pose.

Replacement positions follow the existing split rules (double_dataset.py):
train candidates stay >= 5 mm from every validation position and >= 3 mm
from test positions; validation candidates stay >= 5 mm from every training
position. Every attempt, including failures, is appended to attempts.csv.

    MUJOCO_GL=egl python -m scripts.data.topup_search --split train --out build/search/train --target 200
"""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.data.collect_search import MODES, SPLIT, _init, episode
from pih.expert.expert_search import Config
from pih.sim.peg_task import build_task, reset


def xy(model, seed):
    return reset(model, seed).body("pin").xpos[:2].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "val"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, required=True)
    a = ap.parse_args()
    out = Path(a.out)
    with SPLIT.open() as f:
        rows = list(csv.DictReader(f))
    by = {s: [int(r["seed"]) for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    model = build_task()
    far = by["val"] if a.split == "train" else by["train"]
    far_xy = np.array([xy(model, s) for s in far])
    test_xy = np.array([xy(model, s) for s in by["test"]])
    used = set(by["train"] + by["val"] + by["test"])
    start = 400000 if a.split == "train" else 500000
    have = {m: len(list(out.glob(f"{m}_*.h5"))) for m in MODES}
    print("have", have, flush=True)
    log = out / "attempts_topup.csv"
    fields = None
    seed = start
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init) as pool:
        while any(have[m] < a.target for m in MODES):
            cands = []
            while len(cands) < 4:
                seed += 1
                if seed in used:
                    continue
                p = xy(model, seed)
                if np.linalg.norm(far_xy - p, axis=1).min() < 0.005:
                    continue
                if np.linalg.norm(test_xy - p, axis=1).min() < 0.003:
                    continue
                cands.append(seed)
            jobs = [(s, m, str(out), Config()) for s in cands for m in MODES if have[m] < a.target]
            for row in pool.map(episode, jobs):
                with log.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    w.writerow(row)
                if row["outcome"] == "success":
                    have[row["pose"]] += 1
                    if have[row["pose"]] > a.target:
                        (out / f"{row['pose']}_{row['seed']}.h5").unlink()
                        have[row["pose"]] -= 1
                print(row["seed"], row["pose"], row["outcome"], have, flush=True)
    print("final", have)


if __name__ == "__main__":
    main()
