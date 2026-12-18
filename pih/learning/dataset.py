"""Collect successful expert rollouts. One RGB observation per action chunk."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from pih.sim.peg_task import CONTROL_HZ, RADIUS, build_task, gap_mm

CHUNK = 5
SHAPE = (192, 288)
ROOT = Path("build/il")
MODES = ("upright", "lying")


def rgb(renderer, data):
    renderer.update_scene(data, camera="policy")
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return renderer.render()


def joints(data):
    return data.qpos[:7].copy()  # 6 arm angles + right driver


def collect(model, renderer, path, seed, mode, runner=None):
    from pih.expert.expert import run_expert

    frames, states, velocities, commands, stages, pin, gaps = [], [], [], [], [], [], []

    def store(data, stage, action):
        if len(commands) % CHUNK == 0:
            frames.append(rgb(renderer, data))
        states.append(joints(data))
        velocities.append(data.qvel[:7].copy())
        commands.append(action.copy())
        stages.append(stage.encode())
        pin.append(data.joint("pin_joint").qpos.copy())
        gaps.append(gap_mm(data))

    if runner is None:
        row = asdict(run_expert(model, seed, store, mode=mode))
    else:
        row = runner(store)
    if row["outcome"] == "success":
        target = path / f"{mode}_{seed}.h5"
        tmp = target.with_suffix(".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs.update(
                seed=seed,
                mode=mode,
                hz=CONTROL_HZ,
                chunk=CHUNK,
                radius=RADIUS,
                camera="policy",
            )
            f.create_dataset(
                "rgb", data=frames, compression="lzf", chunks=(1, *SHAPE, 3)
            )
            f["rgb_tick"] = np.arange(0, len(commands), CHUNK)
            f["time"] = np.arange(len(commands)) / CONTROL_HZ
            f["qpos"] = states
            f["qvel"] = velocities
            f["action"] = commands
            f["diagnostics/stage"] = stages
            f["diagnostics/pin"] = pin
            f["diagnostics/gap_mm"] = gaps
        tmp.replace(target)
    return row


def collect_batch(args):
    xml, path, batch = args
    model = mj.MjModel.from_xml_path(str(xml))
    with mj.Renderer(model, *SHAPE) as renderer:
        rows = []
        for seed, mode in batch:
            row = collect(model, renderer, path, seed, mode)
            print(seed, mode, row["outcome"], row["first_failure"], flush=True)
            rows.append(row)
        return rows


def main():
    from pih.sim.build_robot import OUT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "train")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.start < 0 or min(args.pairs, args.workers) < 1:
        p.error("Use a nonnegative start and positive pairs/workers")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Choose an empty --out directory to avoid mixing datasets")
    args.out.mkdir(parents=True, exist_ok=True)
    build_task()
    jobs = [
        (seed, mode)
        for seed in range(args.start, args.start + args.pairs)
        for mode in MODES
    ]
    n = min(len(jobs), args.workers)
    batches = [(OUT / "task.xml", args.out, jobs[i::n]) for i in range(n)]
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
        rows = [row for batch in pool.map(collect_batch, batches) for row in batch]
    with (args.out / "attempts.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["seed"], r["pose"])))
    print(
        "Saved", sum(r["outcome"] == "success" for r in rows), "/", len(rows), args.out
    )


if __name__ == "__main__":
    main()
