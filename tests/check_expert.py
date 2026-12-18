"""Regression checks for FR-03 planning and pre-action demonstration replay."""

from itertools import product

import mujoco as mj
import numpy as np

from pih.expert.expert import DOWN, IKError, plan, run_expert, solve
from pih.sim.peg_task import (
    CONTROL_HZ,
    HIGH,
    PIN_XY,
    SPREAD,
    Score,
    apply_action,
    build_task,
    reset,
)


def check_workspace(model):
    scratch = mj.MjData(model)
    for offset in product((-SPREAD, SPREAD), repeat=2):
        data = reset(model, None)
        data.joint("pin_joint").qpos[:2] = PIN_XY + offset
        mj.mj_forward(model, data)
        before = data.qpos.copy()
        stages = plan(model, data)
        np.testing.assert_array_equal(data.qpos, before)
        np.testing.assert_allclose(stages[1].xyz[:2], PIN_XY + offset)
        for stage in stages:
            scratch.qpos[:6] = stage.joints
            mj.mj_forward(model, scratch)
            np.testing.assert_allclose(scratch.site("pinch").xpos, stage.xyz, atol=1e-6)
            np.testing.assert_allclose(scratch.body("link_6").xmat, DOWN, atol=5e-6)
    with np.testing.assert_raises(IKError):
        solve(model, scratch, (5.0, 0.0, 0.0), HIGH)
    print("Four corners, unchanged live state and unreachable IK target OK")


def check_replay(model, mode, seed=4):
    samples = []
    stages = []

    def collect(data, stage, action):
        stages.append(stage)
        samples.append((data.time, data.qpos.copy(), action.copy()))

    result = run_expert(model, seed, collect, mode=mode)
    assert (
        result.outcome == "success"
        and len(samples) == {"upright": 218, "lying": 289}[mode]
    )
    assert list(dict.fromkeys(stages))[-7:] == [
        "hover",
        "level",
        "center",
        "enter",
        "insert",
        "release",
        "retreat",
    ]
    data = reset(model, seed, mode=mode)
    score = Score()
    lo, hi = model.actuator_ctrlrange.T
    for i, (time, pose, action) in enumerate(samples):
        assert abs(time - i / CONTROL_HZ) < 1e-9
        np.testing.assert_allclose(data.qpos, pose, atol=1e-9, rtol=0)
        assert np.all((lo <= action) & (action <= hi))
        m = apply_action(model, data, score, action)
    assert score.outcome == "success" and m.seated and m.released
    np.testing.assert_allclose(m.error * 1000, result.error_mm, atol=1e-9)
    print(
        f"Seed {seed} ({mode}): replayed {len(samples)} actions without IK, state trace matches"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions")
    model = build_task()
    check_workspace(model)
    check_replay(model, "upright")
    check_replay(model, "lying")
