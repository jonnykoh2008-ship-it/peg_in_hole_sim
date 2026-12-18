"""Verify paired demonstration data and reserve unseen BC/ACT test positions."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from pih.learning.dataset import CHUNK, MODES, ROOT, SHAPE
from legacy.expand_dataset import GAP, TEST
from pih.sim.peg_task import build_task, reset


def verify(root, full):
    groups = []
    if full:
        with (root / "train" / "attempts.csv").open() as f:
            size = sum(1 for _ in csv.DictReader(f))
        if size not in (200, 400):
            raise ValueError("Expected 200 or 400 paired training episodes")
        for split, count in (("train", size // 2), ("val", size // 8)):
            with (root / split / "attempts.csv").open() as f:
                attempts = list(csv.DictReader(f))
            seeds = sorted({int(r["seed"]) for r in attempts})
            if len(seeds) != count or any(r["outcome"] != "success" for r in attempts):
                raise ValueError(f"Incomplete paired dataset in {split}")
            groups.append((split, seeds))
    else:
        groups = [("train", range(24)), ("val", range(200, 204))]
    model = build_task()
    test = TEST
    if full and size == 400:
        from legacy.double_dataset import test_positions

        test = test_positions(model, groups[1][1])
    groups.append(("test", test))
    positions = set()
    rows = []
    for split, seeds in groups:
        if split != "test":
            expected = {f"{mode}_{seed}.h5" for seed in seeds for mode in MODES}
            with (root / split / "attempts.csv").open() as f:
                attempts = list(csv.DictReader(f))
            attempted = {f"{r['pose']}_{r['seed']}.h5" for r in attempts}
            if attempted != expected or len(attempts) != len(expected):
                raise ValueError(f"Missing or duplicate attempts in {split}")
            expected = {
                f"{r['pose']}_{r['seed']}.h5"
                for r in attempts
                if r["outcome"] == "success"
            }
            if {p.name for p in (root / split).glob("*.h5")} != expected:
                raise ValueError(f"Incomplete or unexpected files in {split}")
        for seed in seeds:
            xy = tuple(reset(model, seed).body("pin").xpos[:2])
            if xy in positions:
                raise ValueError(f"Repeated XY at seed {seed}")
            positions.add(xy)
            rows.append((split, seed, *xy))
            for mode in MODES:
                initial = reset(model, seed, mode=mode).joint("pin_joint").qpos
                np.testing.assert_array_equal(initial[:2], xy)
                if split == "test" or f"{mode}_{seed}.h5" not in expected:
                    continue
                with h5py.File(root / split / f"{mode}_{seed}.h5") as f:
                    if f.attrs["seed"] != seed or f.attrs["mode"] != mode:
                        raise ValueError(f"Wrong episode metadata in {f.filename}")
                    np.testing.assert_array_equal(f["diagnostics/pin"][0], initial)
                    n = len(f["action"])
                    ticks = np.arange(0, n, CHUNK)
                    np.testing.assert_array_equal(f["rgb_tick"][:], ticks)
                    if (
                        not n
                        or f["rgb"].shape != (len(ticks), *SHAPE, 3)
                        or any(f[k].shape != (n, 7) for k in ("qpos", "action"))
                    ):
                        raise ValueError(f"Invalid shapes in {f.filename}")
        print(split, len(seeds), "paired positions")
    if full:
        train = np.array([r[2:] for r in rows if r[0] == "train"])
        val = np.array([r[2:] for r in rows if r[0] == "val"])
        nearest = np.linalg.norm(val[:, None] - train, axis=2).min(axis=1)
        if nearest.min() < GAP:
            raise ValueError("Validation XY too close to training XY")
        print(f"Minimum train-validation distance {nearest.min() * 1000:.4f} mm")
    with (root / "split.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["split", "seed", "x_m", "y_m"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="Expanded train/val root")
    args = parser.parse_args()
    verify(args.full or ROOT, args.full is not None)
