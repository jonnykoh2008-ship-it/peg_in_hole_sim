"""Collect complete expert pairs and hold out spatially separated validation positions."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np

from pih.sim.build_robot import OUT
from pih.learning.dataset import MODES, collect_batch
from pih.sim.peg_task import build_task, reset

FULL = Path("build/full")
GAP = 0.005
TEST = range(1000, 1050)


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validation_candidates(model, train):
    def xy(seed):
        return reset(model, seed).body("pin").xpos[:2].copy()

    blocked = [xy(s) for s in train]
    held = [xy(s) for s in TEST]
    for seed in range(204, 10000):
        if seed in TEST:
            continue
        point = xy(seed)
        if np.linalg.norm(blocked - point, axis=1).min() < GAP:
            continue
        if np.linalg.norm(held - point, axis=1).min() < 0.003:
            continue
        held.append(point)
        yield seed


def collect_pairs(pool, folder, seeds):
    # Keep both orientations of each position on the same worker.
    batches = [
        (OUT / "task.xml", folder, [(s, m) for s in seeds[i::2] for m in MODES])
        for i in range(min(len(seeds), 2))
    ]
    return [row for batch in pool.map(collect_batch, batches) for row in batch]


def complete_pairs(pool, root, split, candidates, target, sources=()):
    folder = root / split
    folder.mkdir(parents=True)
    raw = root / ("attempts_" + split)
    raw.mkdir()
    selected, attempts = [], []
    candidates = iter(candidates)
    while len(selected) < target:
        seeds = [next(candidates) for _ in range(target - len(selected))]
        pending = set(seeds)
        records = {}
        for source in sources:
            with (source / "attempts.csv").open() as f:
                for row in csv.DictReader(f):
                    seed = int(row["seed"])
                    if seed in seeds:
                        records[seed, row["pose"]] = (row, source)
                        pending.discard(seed)
        if pending:
            for row in collect_pairs(pool, raw, sorted(pending)):
                records[row["seed"], row["pose"]] = (row, raw)
        for seed in seeds:
            pair = [records[seed, m] for m in MODES]
            keep = all(row["outcome"] == "success" for row, _ in pair)
            for row, source in pair:
                attempts.append(dict(row, selected=int(keep)))
                if keep:
                    name = f"{row['pose']}_{seed}.h5"
                    copyfile(source / name, folder / name)
            if keep:
                selected.append(seed)
        write_rows(root / f"{split}_attempts.csv", attempts)
    write_rows(folder / "attempts.csv", [r for r in attempts if r["selected"]])
    print(split, len(selected), "pairs from", len(attempts), "episodes", flush=True)
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=FULL)
    p.add_argument("--reuse", type=Path, nargs="*", default=[])
    args = p.parse_args()
    model = build_task()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        train = complete_pairs(
            pool, args.root, "train", [*range(100), *range(106, 200)], 100, args.reuse
        )
        complete_pairs(pool, args.root, "val", validation_candidates(model, train), 25)
