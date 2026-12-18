"""Inspect BC or ACT validation traces or live inference in MuJoCo Viewer."""

import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path
from queue import SimpleQueue

import mujoco as mj
import mujoco.viewer
import numpy as np

from pih.learning.dataset import MODES, SHAPE, joints, rgb
from pih.sim.peg_task import CONTROL_HZ, Score, apply_action, build_task, reset

ROOT = Path("build/full")


def episode(model, row, folder, net, renderer):
    data = reset(model, int(row["seed"]), mode=row["pose"])
    score = Score()
    stages = None
    if net is None:
        with np.load(folder / row["trace"]) as f:
            commands = f["action"]
            if "stage" in f:
                stages = f["stage"]
                if len(stages) != len(commands):
                    raise ValueError("Stage and action counts differ")
    else:
        from pih.learning.policy import Controller

        policy = Controller(net)
        lo, hi = model.actuator_ctrlrange.T

        def predict():
            while True:
                try:
                    chunk = policy.predict(rgb(renderer, data), joints(data))
                except StopIteration:
                    return
                yield from np.clip(chunk, lo, hi)

        commands = predict()
    yield data, "ready"
    for i, cmd in enumerate(commands):
        if not np.isfinite(cmd).all():
            raise ValueError("Non-finite action")
        m = apply_action(model, data, score, cmd)
        label = f"{stages[i]}  " if stages is not None else ""
        yield data, f"{label}XY {1000 * m.error:.3f} mm   depth {1000 * m.depth:.2f} mm"
        if score.outcome != "running":
            break
    result = "success" if score.outcome == "success" else "failed"
    if net is None and result != row["outcome"]:
        result += " (differs from log)"
    print(row["pose"], row["seed"], result, flush=True)
    yield data, result


def show(model, rows, args, net, renderer):
    # UI perturbations and camera controls must not feed back into the policy.
    display = mj.MjData(model)
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(
        model, display, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as window:
        with window.lock():
            window.cam.lookat[:] = [0.60, 0, 0.102]
            window.cam.distance, window.cam.azimuth, window.cam.elevation = (
                0.58,
                17,
                -29,
            )
            for flag in (
                mj.mjtVisFlag.mjVIS_CONTACTPOINT,
                mj.mjtVisFlag.mjVIS_CONTACTFORCE,
            ):
                window.opt.flags[flag] = args.contacts
        index = 0
        speed = args.speed
        paused = args.paused
        frames = None
        deadline = 0
        while window.is_running():
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                    deadline = 0
                elif key in (ord("R"), ord("N")):
                    index = (index + int(key == ord("N"))) % len(rows)
                    frames = None
                    paused = False
                elif key in (ord("-"), ord("=")):
                    speed = min(4, max(0.125, speed * (2 if key == 61 else 0.5)))
            if frames is None:
                row = rows[index]
                frames = episode(model, row, args.folder, net, renderer)
                data, status = next(frames)
                finished = False
                deadline = time.monotonic() + 0.3
            elif not paused and not finished and time.monotonic() >= deadline:
                deadline = time.monotonic() + 1 / (CONTROL_HZ * speed)
                data, status = next(frames)
                finished = status.startswith(("success", "failed"))
            with window.lock():
                display.time = data.time
                display.qpos[:] = data.qpos
                display.qvel[:] = data.qvel
                display.ctrl[:] = data.ctrl
                mj.mj_forward(model, display)
            label = f"{args.mode}  {row['pose']} {row['seed']}  {data.time:.2f}s  {speed:g}x"
            window.set_texts(
                (
                    mj.mjtFont.mjFONT_NORMAL,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    f"{label} {'PAUSED' if paused else ''}\n{status}\nSpace pause   -/= speed   R restart   N next",
                    "",
                )
            )
            window.sync()
            time.sleep(0.005)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["replay", "policy"])
    p.add_argument("--folder", type=Path, default=ROOT / "bc_val")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "bc.pt")
    p.add_argument("--seed", type=int)
    p.add_argument("--pose", choices=MODES)
    p.add_argument(
        "--outcome", choices=["success", "failed"], help="Filter by recorded result"
    )
    p.add_argument(
        "--speed", type=float, choices=[0.125, 0.25, 0.5, 1, 2, 4], default=1
    )
    p.add_argument("--paused", action="store_true")
    p.add_argument("--contacts", action="store_true")
    args = p.parse_args()
    log = args.folder / "results.csv"
    if not log.is_file():
        p.error(f"Missing {log}. Extract the run archive and specify --folder.")
    with log.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (args.seed is None or int(r["seed"]) == args.seed)
            and (not args.pose or r["pose"] == args.pose)
            and (not args.outcome or r["outcome"] == args.outcome)
        ]
    if not rows:
        p.error("No matching episodes")
    net = None
    if args.mode == "policy":
        import torch

        from pih.learning.policy import load

        torch.set_num_threads(1)
        net, _ = load(args.checkpoint)
    model = build_task()
    with mj.Renderer(model, *SHAPE) if net is not None else nullcontext() as renderer:
        show(model, rows, args, net, renderer)


if __name__ == "__main__":
    main()
