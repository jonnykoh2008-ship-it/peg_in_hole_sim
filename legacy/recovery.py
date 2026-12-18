"""Offline expert recovery after a joint-only stall alarm, separate from policy scoring."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pih.expert.expert import IKError, Stage, actions, solve
from pih.sim.peg_task import (
    HEIGHT,
    HOLE_XY,
    Score,
    apply_action,
    build_task,
    measure,
    pin_geometry,
    reset,
)

# End of center and start of release in the two learned schedules.
WINDOWS = {218: (145, 174), 289: (211, 240)}


class Stall:
    """All inputs are commanded or measured arm angles during insertion."""

    def __init__(self, model):
        self.model = model
        self.scratch = mj.MjData(model)
        self.samples = []

    def height(self, q):
        self.scratch.qpos[:6] = q[:6]
        mj.mj_fwdPosition(self.model, self.scratch)
        return self.scratch.site("pinch").xpos[2] * 1000

    def update(self, target, q):
        return self.observe(self.height(target), self.height(q))

    def observe(self, goal, z):
        self.samples.append((goal, z))
        if len(self.samples) < 3:
            return None
        prev_goal, prev_z = self.samples[-3]
        if (
            prev_z - prev_goal >= 2.5
            and z - goal >= 5.0
            and prev_goal - goal >= 1.5
            and abs(prev_z - z) <= 0.65
        ):
            return "rim" if self.samples[0][1] - z < 9 else "inside"
        return None


class Stop(Exception):
    pass


def recover(model, d, kind, send):
    """One privileged IK retry. Keep grip until verified insertion."""
    scratch = mj.MjData(model)

    def tcp():
        return d.site("pinch").xpos.copy()

    def orientation():
        return d.body("link_6").xmat.reshape(3, 3).copy()

    def move(name, point, ticks, rot=None, grip=200):
        if rot is None:
            rot = orientation()
        q = solve(model, scratch, point, d.qpos[:6], rot.ravel())
        for cmd in actions(d.ctrl.copy(), Stage(name, tuple(point), q, grip, ticks)):
            send(name, cmd)
            if grip and not measure(d).grasped:
                raise Stop("lost_grip")

    m = measure(d)
    if not m.grasped or m.tilt > 10:
        raise Stop("unsafe_retry")
    rise = HEIGHT + 0.004 - m.clearance
    if not 0 < rise < 0.025:
        raise Stop("outside_recovery_range")
    axis, _ = pin_geometry(d)
    delta = rise * axis / axis[2] if kind == "inside" else np.array([0, 0, rise])
    move("withdraw", tcp() + delta, 8)
    if measure(d).clearance <= HEIGHT:
        raise Stop("not_clear")
    axis, tip = pin_geometry(d)
    corr, _ = Rotation.align_vectors([0.0, 0.0, 1.0], axis)
    move("level", tip + corr.apply(tcp() - tip), 6, corr.as_matrix() @ orientation())
    if kind == "rim":
        # Bounded spiral above the rim. Stop on measured tip proximity.
        origin = tcp()
        for i in range(1, 8):
            if measure(d).error <= 0.0005:
                break
            theta = i * 2 * np.pi / 7
            move(
                "spiral",
                origin + 0.00015 * i * np.array([np.cos(theta), np.sin(theta), 0]),
                1,
            )
            if measure(d).clearance <= HEIGHT:
                raise Stop("rim_contact")
    _, tip = pin_geometry(d)
    target = np.r_[HOLE_XY, HEIGHT + 0.004]
    move("center", tcp() + target - tip, 6)
    m = measure(d)
    if m.error > 0.0005 or m.tilt > 1 or m.clearance <= HEIGHT:
        raise Stop("misaligned")
    move("retry", tcp() + np.r_[HOLE_XY, HEIGHT - 0.003] - pin_geometry(d)[1], 9)
    m = measure(d)
    if m.depth < 0.001 or m.error > 0.0005:
        raise Stop("blocked_again")
    move("insert", tcp() + np.array([0, 0, 0.004 - m.tip_z]), 12)
    m = measure(d)
    if m.depth < 0.005 or m.error > 0.0005 or not m.grasped:
        raise Stop("insertion_unconfirmed")
    move("release", tcp(), 12, grip=0)
    move("retreat", tcp() + np.array([0, 0, 0.035]), 14, grip=0)


def run(model, seed, pose, commands, window, observe=None):
    d = reset(model, seed, mode=pose)
    score = Score()
    detector = Stall(model)
    log = []
    stages = []
    reason = ""
    kind = None
    trigger = 0
    alarm_metrics = {}

    def send(stage, cmd):
        if observe is not None:
            observe(d, stage, cmd)
        log.append(cmd.copy())
        stages.append(stage)
        apply_action(model, d, score, cmd)
        if any(w.number for w in d.warning):
            raise Stop("physics")
        if score.outcome != "running":
            raise Stop(score.outcome)

    try:
        for i, cmd in enumerate(commands, 1):
            send("original", cmd)
            if window[0] <= i <= window[1]:
                kind = detector.update(cmd, d.qpos)
                if kind:
                    trigger = i
                    m = measure(d)
                    alarm_metrics = {
                        "alarm_depth_mm": m.depth * 1000,
                        "alarm_error_mm": m.error * 1000,
                    }
                    recover(model, d, kind, send)
                    break
    except (Stop, IKError) as exc:
        reason = str(exc)
    m = measure(d)
    result = {
        "seed": seed,
        "pose": pose,
        "alarm": kind or "",
        "tick": trigger,
        "outcome": "success" if score.outcome == "success" else "failed",
        "termination": reason or "horizon",
        "seconds": d.time,
        "error_mm": 1000 * m.error,
        "depth_mm": 1000 * m.depth,
        "tilt_deg": m.tilt,
        "trace": f"{pose}_{seed}.npz",
    }
    result.update({"alarm_depth_mm": "", "alarm_error_mm": ""})
    result.update(alarm_metrics)
    return result, np.array(log), stages


def evaluate(model, folder, out, seed=None):
    with (folder / "results.csv").open() as f:
        records = list(csv.DictReader(f))
    if seed is not None:
        records = [r for r in records if int(r["seed"]) == seed]
    if not records:
        raise ValueError("No source episodes")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "results.csv").open("w", newline="") as f:
        for index, source in enumerate(records):
            with np.load(folder / source["trace"]) as saved:
                commands = saved["action"]
            window = WINDOWS[int(source["predicted_ticks"])]
            row, cmd, stages = run(
                model, int(source["seed"]), source["pose"], commands, window
            )
            row.update(
                original=source["outcome"], original_failure=source["first_failure"]
            )
            if not row["alarm"] and row["outcome"] != source["outcome"]:
                raise RuntimeError(f"Original replay drift: {source['trace']}")
            np.savez_compressed(out / row["trace"], action=cmd, stage=stages)
            if index == 0:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                index + 1,
                row["trace"],
                row["alarm"],
                row["original"],
                row["outcome"],
                row["termination"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("build/double/act_val"))
    p.add_argument("--out", type=Path, default=Path("build/recovery"))
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    evaluate(build_task(), args.folder, args.out, args.seed)
