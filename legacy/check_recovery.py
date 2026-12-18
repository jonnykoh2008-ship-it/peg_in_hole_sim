"""Check stall decisions, replay consistency and isolation of recovery demonstrations."""

import csv
from pathlib import Path

import h5py
import numpy as np

from legacy.check_il import replay
from pih.sim.peg_task import Score, apply_action, build_task, measure, reset
from legacy.recovery import Stall, Stop, recover
from legacy.view_bc import episode


def check_detector(model):
    for expected, samples in [
        (None, [(50, 50), (47, 48), (45, 46)]),
        (None, [(50, 50), (46, 50), (45, 50)]),
        ("rim", [(50, 50), (46, 49), (45, 49), (43, 48.8)]),
        ("inside", [(60, 60), (46, 49), (45, 49), (43, 48.8)]),
    ]:
        detector = Stall(model)
        alarms = [detector.observe(*sample) for sample in samples]
        assert alarms[:-1] == [None] * (len(samples) - 1) and alarms[-1] == expected


def probe_withdrawal(model, pose, tick):
    """Exercise the branch during normal insertion. This is not a jam detection test."""
    data = reset(model, 211, mode=pose)
    score = Score()

    def send(stage, cmd):
        apply_action(model, data, score, cmd)
        if score.outcome != "running":
            raise Stop(score.outcome)

    with np.load(f"build/double/act_val/{pose}_211.npz") as trace:
        for cmd in trace["action"][:tick]:
            send("original", cmd)
    start = measure(data)
    assert start.grasped and start.depth >= 0.005
    try:
        recover(model, data, "inside", send)
        result = "horizon"
    except Stop as exc:
        result = str(exc)
    end = measure(data)
    print(
        "forced withdrawal",
        pose,
        1000 * start.depth,
        "mm",
        result,
        "final XY mm",
        end.error * 1000,
    )
    assert end.released and end.depth > 0.0192 and end.tilt < 1


def check(folder, model):
    with (folder / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    validation = "original" in rows[0]
    if validation:
        with Path("build/double/act_val/results.csv").open() as f:
            ref = {r["trace"]: r for r in csv.DictReader(f)}
        assert len(rows) == len(ref) == 100 and {r["trace"] for r in rows} == set(ref)
    for row in rows:
        with np.load(folder / row["trace"]) as trace:
            commands = trace["action"]
            stages = trace["stage"]
        tick = int(row["tick"])
        assert len(commands) == len(stages) and np.isfinite(commands).all()
        assert float(row["seconds"]) <= 12 + 1e-8
        if validation:
            assert row["original"] == ref[row["trace"]]["outcome"]
            with np.load(Path("build/double/act_val") / row["trace"]) as f:
                end = tick or len(commands)
                np.testing.assert_array_equal(commands[:end], f["action"][:end])
            if not tick:
                assert row["original"] == row["outcome"]
                continue
        else:
            path = (folder / row["trace"]).with_suffix(".h5")
            assert path.exists() == (row["outcome"] == "success")
            if path.exists():
                with h5py.File(path) as f:
                    np.testing.assert_array_equal(f["action"][:], commands)
                    assert len(f["rgb"]) == (len(commands) + 4) // 5
                replay(model, path)
        if tick and row["outcome"] == "success":
            assert stages[tick] == "withdraw"
            assert "retry" in stages and "release" in stages
        for data, status in episode(model, row, folder, None, None):
            pass
        assert status == row["outcome"]
        np.testing.assert_allclose(data.time, float(row["seconds"]), atol=1e-9)
    print(folder, len(rows), "rows OK")


if __name__ == "__main__":
    import sys

    m = build_task()
    check_detector(m)
    probe_withdrawal(m, "upright", 165)
    probe_withdrawal(m, "lying", 231)
    for folder in sys.argv[1:] or ["build/recovery"]:
        check(Path(folder), m)
