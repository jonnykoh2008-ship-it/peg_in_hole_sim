"""Autonomous policy rollouts. Simulator pin state is for scoring only."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from pih.learning.dataset import MODES, ROOT, SHAPE, joints, rgb
from legacy.expand_dataset import GAP
from pih.sim.peg_task import Score, apply_action, build_task, measure, reset
from pih.learning.policy import Controller, load


def rollout(model, renderer, net, seed, mode, *, limit_step=False):
    data = reset(model, seed, mode=mode)
    x, y = data.body("pin").xpos[:2] * 1000
    policy = Controller(net)
    score = Score()
    m = measure(data)
    lifted = grasped = False
    failure = ""
    lo, hi = model.actuator_ctrlrange.T
    max_step = 0.0
    limited_ticks = 0
    frames = []
    commands = []
    while score.outcome == "running":
        frame = rgb(renderer, data)
        try:
            chunk = policy.predict(frame, joints(data))
        except StopIteration:
            break
        frames.append(frame)
        for action in chunk:
            if not np.isfinite(action).all():
                failure = "nonfinite"
                break
            cmd = np.clip(action, lo, hi)
            # A separate, optional joint target slew limiter. No new observations.
            prev = data.ctrl[:6]
            if limit_step and np.any(np.abs(cmd[:6] - prev) > 0.10):
                cmd[:6] = np.clip(cmd[:6], prev - 0.10, prev + 0.10)
                limited_ticks += 1
            max_step = max(max_step, float(np.max(np.abs(cmd[:6] - prev))))
            commands.append(cmd)
            m = apply_action(model, data, score, cmd)
            lifted |= score.lifted
            grasped |= m.grasped
            if any(w.number for w in data.warning):
                failure = "physics"
            if failure or score.outcome != "running":
                break
        if failure:
            break
    if not failure and score.outcome != "success":
        if not grasped:
            failure = "grasp"
        elif not lifted:
            failure = "lift"
        elif not score.inserted:
            failure = "transfer_or_entry"
        else:
            failure = "release_or_seating"
    row = {
        "seed": seed,
        "pose": mode,
        "x_mm": x,
        "y_mm": y,
        "outcome": "failed" if failure else "success",
        "first_failure": failure,
        "termination": "horizon"
        if score.outcome == "running" and failure not in ("nonfinite", "physics")
        else score.outcome,
        "seconds": data.time,
        "error_mm": 1000 * m.error,
        "depth_mm": 1000 * m.depth,
        "tilt_deg": m.tilt,
        "predicted_ticks": net.lengths[policy.route],
        "grasped": grasped,
        "lifted": lifted,
        "inserted": score.inserted,
        "max_step_rad": max_step,
        "limited_ticks": limited_ticks,
    }
    return row, frames, commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "bc.pt")
    p.add_argument("--out", type=Path, default=None)
    split = p.add_mutually_exclusive_group()
    split.add_argument(
        "--test", type=Path, help="Use reserved test positions from split.csv"
    )
    split.add_argument(
        "--validation",
        type=Path,
        help="Use validation positions from verified split.csv",
    )
    p.add_argument("--start", type=int, default=100)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument(
        "--limit-step",
        action="store_true",
        help="Limit arm target changes to 0.10 rad per command",
    )
    args = p.parse_args()
    manifest = args.validation or args.test
    group = "val" if args.validation else "test"
    if manifest and args.out is None:
        p.error("Use a dedicated --out for split evaluation")
    if args.out is None:
        args.out = ROOT / ("limited" if args.limit_step else "eval")
    if args.start < 0 or args.pairs < 1:
        p.error("Invalid seed range")
    torch.set_num_threads(1)
    net, seen = load(args.checkpoint)
    seeds = range(args.start, args.start + args.pairs)
    if manifest:
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        seeds = [int(row["seed"]) for row in rows if row["split"] == group]
        if {int(r["seed"]) for r in rows if r["split"] == "train"} != set(seen):
            p.error("Checkpoint training seeds differ from split")
        if set(seeds).intersection(
            int(r["seed"]) for r in rows if r["split"] not in (group, "train")
        ):
            p.error("Validation and test overlap")
        if not seeds or len(set(seeds)) != len(seeds):
            p.error("Invalid evaluation split")
    if set(seeds).intersection(seen):
        p.error("Test seeds overlap training seeds")
    model = build_task()
    train_xy = {tuple(reset(model, s).body("pin").xpos[:2]) for s in seen}
    if any(tuple(reset(model, s).body("pin").xpos[:2]) in train_xy for s in seeds):
        p.error("Test positions overlap training positions")
    if manifest:
        for row in rows:
            if row["split"] == group:
                xy = reset(model, int(row["seed"])).body("pin").xpos[:2]
                np.testing.assert_array_equal(
                    xy, [float(row["x_m"]), float(row["y_m"])]
                )
                if (
                    args.validation
                    and np.linalg.norm(np.asarray(list(train_xy)) - xy, axis=1).min()
                    < GAP
                ):
                    p.error("Validation position too close to training data")
    args.out.mkdir(parents=True, exist_ok=True)
    counts = {mode: 0 for mode in MODES}
    with (
        mj.Renderer(model, *SHAPE) as renderer,
        (args.out / "results.csv").open("w", newline="") as file,
    ):
        writer = None
        for seed in seeds:
            for mode in MODES:
                row, frames, commands = rollout(
                    model, renderer, net, seed, mode, limit_step=args.limit_step
                )
                row["trace"] = f"{mode}_{seed}.npz"
                np.savez_compressed(
                    args.out / row["trace"], rgb=frames, action=commands
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                counts[mode] += row["outcome"] == "success"
                print(mode, seed, row["outcome"], row["first_failure"], flush=True)
    for mode, n in counts.items():
        print(f"{mode}: {n}/{len(seeds)}")
    print(f"All: {sum(counts.values())}/{len(seeds) * len(MODES)}")


if __name__ == "__main__":
    main()
