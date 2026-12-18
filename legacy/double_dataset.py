"""Grow the original 250 demonstrations without reassigning existing positions."""

import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np

from legacy.expand_dataset import FULL, GAP, TEST, complete_pairs
from pih.sim.peg_task import build_task, reset

DOUBLE = Path("build/double")


def positions(model, seeds):
    return np.array([reset(model, s).body("pin").xpos[:2].copy() for s in seeds])


def candidates(model, start, blocked, gap, held=()):
    occupied = list(positions(model, held))
    exclude = positions(model, blocked)
    for seed in range(start, start + 100000):
        xy = reset(model, seed).body("pin").xpos[:2].copy()
        if np.linalg.norm(exclude - xy, axis=1).min() < gap:
            continue
        if occupied and np.linalg.norm(occupied - xy, axis=1).min() < 0.003:
            continue
        if held:
            occupied.append(xy)
        yield seed


def test_positions(model, val):
    from itertools import islice

    return [*TEST, *islice(candidates(model, 300000, val, 0.003), 50)]


if __name__ == "__main__":
    from legacy.check_split import verify

    verify(FULL, True)
    model = build_task()
    with (FULL / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    train = [int(r["seed"]) for r in rows if r["split"] == "train"]
    val = [int(r["seed"]) for r in rows if r["split"] == "val"]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        extra = candidates(model, 10000, train, GAP, [*val, *TEST])
        val = complete_pairs(pool, DOUBLE, "val", chain(val, extra), 50, [FULL / "val"])
        extra = candidates(model, 150000, val, GAP)
        complete_pairs(
            pool, DOUBLE, "train", chain(train, extra), 200, [FULL / "train"]
        )
    verify(DOUBLE, True)
