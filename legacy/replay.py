"""Replay an evaluation trace without IK or policy inference, and record an MP4."""

import argparse
import csv
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np

from pih.sim.peg_task import CONTROL_HZ, Score, apply_action, build_task, reset


def record_trace(model, trace):
    with (trace.parent / "results.csv").open() as f:
        row = next(row for row in csv.DictReader(f) if row["trace"] == trace.name)
    data = reset(model, int(row["seed"]), mode=row["pose"])
    with np.load(trace) as f:
        commands = f["action"]
    score = Score()
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.60, 0, 0.102]
    cam.distance, cam.azimuth, cam.elevation = 0.58, 17, -29
    model.vis.quality.shadowsize = 1024
    model.vis.map.shadowclip = 0.38
    out = trace.with_suffix(".mp4")
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "768x432",
        "-r",
        str(CONTROL_HZ),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with (
        mj.Renderer(model, 432, 768) as renderer,
        subprocess.Popen(args, stdin=subprocess.PIPE) as proc,
    ):
        for action in commands:
            m = apply_action(model, data, score, action)
            renderer.update_scene(data, camera=cam)
            proc.stdin.write(renderer.render().tobytes())
    if proc.returncode:
        raise RuntimeError("FFmpeg failed")
    np.testing.assert_allclose(
        [data.time, m.error * 1000, m.depth * 1000, m.tilt],
        [float(row[k]) for k in ("seconds", "error_mm", "depth_mm", "tilt_deg")],
        atol=1e-7,
    )
    if (score.outcome == "success") != (row["outcome"] == "success"):
        raise RuntimeError("Replay outcome differs from evaluation")
    print(out, row["outcome"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    args = p.parse_args()
    model = build_task()
    for trace in args.traces:
        record_trace(model, trace)
