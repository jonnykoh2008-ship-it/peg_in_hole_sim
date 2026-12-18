"""Compare autonomous pre-grasp TCP targets against paired expert commands."""

import csv

import h5py
import numpy as np
import torch

from pih.learning.dataset import MODES
from legacy.double_dataset import DOUBLE
from legacy.expand_dataset import FULL
from pih.sim.peg_task import build_task
from legacy.tcp import GRASP, PinchFK


def measurements(root, fk):
    folder = root / "bc_val"
    with (folder / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "split.csv").open() as f:
        expected = {
            (r["seed"], pose)
            for r in csv.DictReader(f)
            if r["split"] == "val"
            for pose in MODES
        }
    result = {}
    for row in rows:
        key = (row["seed"], row["pose"])
        with (
            h5py.File(root / "val" / (row["trace"][:-4] + ".h5")) as f,
            np.load(folder / row["trace"]) as trace,
        ):
            tick = GRASP[len(f["action"])].start
            target = f["action"][tick, :6]
            prediction = trace["action"][tick, :6]
            assert np.isfinite(trace["action"]).all()
            assert len(trace["rgb"]) == (len(trace["action"]) + 4) // 5
        xyz = (
            fk(torch.as_tensor(np.stack([target, prediction]), dtype=torch.float64))
            * 1000
        )
        result[key] = (
            torch.linalg.vector_norm((xyz[1] - xyz[0])[:2]).item(),
            row["outcome"] == "success",
        )
    if len(rows) != len(expected) or set(result) != expected:
        raise ValueError("Incomplete validation")
    return result


def main():
    fk = PinchFK(build_task())
    baseline = measurements(FULL, fk)
    current = measurements(DOUBLE, fk)
    for label, subset in (
        ("original", baseline),
        ("new_shared", {k: current[k] for k in baseline}),
        ("new_all", current),
    ):
        for mode in MODES:
            data = [v for k, v in subset.items() if k[1] == mode]
            print(
                label,
                mode,
                len(data),
                "mean XY mm",
                np.mean([v[0] for v in data]),
                "success",
                sum(v[1] for v in data),
            )
    print("upright 235", baseline["235", "upright"], current["235", "upright"])


if __name__ == "__main__":
    main()
