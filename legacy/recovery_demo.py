"""Create separate recovery demonstrations by perturbing expert TCP targets."""

import argparse
import csv
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from pih.learning.dataset import MODES, SHAPE, collect
from pih.expert.expert import solve
from pih.sim.peg_task import build_task
from legacy.recovery import WINDOWS, run


def disturb(model, commands, offset_mm):
    """Ramp in the XY bias across the five centering ticks, without moving the pin."""
    start, stop = WINDOWS[len(commands)]
    scratch = mj.MjData(model)
    shifted = commands.copy()
    for i in range(start - 5, stop):
        original = commands[i, :6]
        scratch.qpos[:6] = original
        mj.mj_fwdPosition(model, scratch)
        orientation = scratch.body("link_6").xmat.copy()
        xyz = scratch.site("pinch").xpos.copy()
        xyz[:2] += np.asarray(offset_mm) * 0.001 * min(1, (i - start + 6) / 5)
        shifted[i, :6] = solve(model, scratch, xyz, original, orientation)
    return shifted


def demo(model, folder, seed, pose, offset, renderer=None):
    name = f"{pose}_{seed}"
    with h5py.File(f"build/double/train/{name}.h5") as f:
        commands = disturb(model, f["action"][:], offset)
        labels = f["diagnostics/stage"][:]

    def generate(store):
        i = 0

        def observe(data, label, action):
            nonlocal i
            if store is not None:
                store(
                    data, labels[i].decode() if label == "original" else label, action
                )
            i += 1

        row, actions, stages = run(
            model, seed, pose, commands, WINDOWS[len(commands)], observe
        )
        row.update(offset_x_mm=offset[0], offset_y_mm=offset[1])
        np.savez_compressed(folder / row["trace"], action=actions, stage=stages)
        return row

    if renderer is None:
        return generate(None)
    return collect(model, renderer, folder, seed, pose, runner=generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--offset", type=float, nargs=2, default=[2.0, 0.0], metavar=("DX_MM", "DY_MM")
    )
    p.add_argument("--out", type=Path, default=Path("build/recovery_demo"))
    args = p.parse_args()
    if not 0 < np.linalg.norm(args.offset) <= 4:
        p.error("Use a nonzero XY displacement of at most 4 mm")
    model = build_task()
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        mj.Renderer(model, *SHAPE) as renderer,
        (args.out / "results.csv").open("w", newline="") as file,
    ):
        for i, mode in enumerate(MODES):
            row = demo(model, args.out, args.seed, mode, args.offset, renderer)
            if not i:
                writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            print(row, flush=True)
