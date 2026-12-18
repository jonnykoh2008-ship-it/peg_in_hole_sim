"""FR-02 regression tests. Checks geometry, scoring, and a nominal insertion."""

import argparse
from dataclasses import replace

import mujoco as mj
import numpy as np

from pih.sim.build_robot import OUT
from pih.sim.peg_task import (
    DWELL,
    HALF_HEIGHT,
    HEIGHT,
    HOLE_XY,
    PIN_RADIUS,
    PIN_XY,
    RADIAL_GAP,
    SPREAD,
    TIME_LIMIT,
    Score,
    build_task,
    measure,
    reset,
    step,
)
from pih.sim.record import record


def nominal(model, render=None):
    from pih.expert.expert import run_expert

    def observe(data, stage, action):
        if render:
            render(data)

    result = run_expert(model, None, observe, mode="upright")
    assert result.outcome == "success", result
    print("Nominal insertion OK", result)


def check_starts(model):
    positions, angles, mixed_modes = set(), set(), set()
    for seed in range(20):
        mixed = reset(model, seed)
        reference = mixed.joint("pin_joint").qpos.copy()
        np.testing.assert_array_equal(
            reference, reset(model, seed).joint("pin_joint").qpos
        )
        mixed_modes.add(reference[2])
        xy = reference[:2]
        assert np.max(np.abs(xy - PIN_XY)) <= SPREAD
        positions.add(tuple(xy))
        for mode in ("upright", "lying"):
            data = reset(model, seed, mode=mode)
            initial = data.body("pin").xpos.copy()
            axis = data.body("pin").xmat.reshape(3, 3)[:, 2].copy()
            np.testing.assert_array_equal(initial[:2], xy)
            np.testing.assert_array_equal(data.qvel, 0)
            if mode == "lying":
                assert initial[2] == PIN_RADIUS and abs(axis[2]) < 1e-10
                angles.add(np.arctan2(axis[1], axis[0]) % np.pi)
            else:
                assert initial[2] == HALF_HEIGHT and axis[2] == 1
            assert abs(measure(data).clearance) < 1e-10
            mj.mj_step(model, data, nstep=500)
            mj.mj_forward(model, data)
            np.testing.assert_allclose(
                data.body("socket").xpos, [*HOLE_XY, 0], atol=1e-10
            )
            np.testing.assert_allclose(data.body("pin").xpos, initial, atol=0.0005)
            np.testing.assert_allclose(
                data.body("pin").xmat.reshape(3, 3)[:, 2], axis, atol=0.001
            )
            assert not measure(data).seated
    assert len(positions) == len(angles) == 20 and len(mixed_modes) == 2
    print(
        "20 paired upright/lying floor starts, fixed socket and seeded mixed reset OK"
    )


def check_camera(model):
    """Use renderer IDs only for visibility diagnostics, never as policy input."""
    counts = []
    with mj.Renderer(model, height=160, width=240) as renderer:
        renderer.enable_segmentation_rendering()
        for seed in range(20):
            for mode in ("upright", "lying"):
                renderer.update_scene(reset(model, seed, mode=mode), camera="work")
                ids, types = renderer.render().transpose(2, 0, 1)
                bodies = model.geom_bodyid[ids[types == mj.mjtObj.mjOBJ_GEOM]]
                counts.append(
                    [
                        np.count_nonzero(bodies == model.body(name).id)
                        for name in ("pin", "socket")
                    ]
                )
    assert np.min(counts) > 0
    print("Minimum visible pixels (pin, socket):", np.min(counts, axis=0))


def check_placement(model):
    # Diagnostic initial conditions only. No pose writes after simulation starts.
    for offset, label in [(0, "aligned"), (0.018, "rim"), (0.040, "top")]:
        data = reset(model, None)
        data.joint("pin_joint").qpos[:3] = [
            HOLE_XY[0] + offset,
            HOLE_XY[1],
            HALF_HEIGHT + HEIGHT + 0.001,
        ]
        score = Score()
        for _ in range(650):
            m = step(model, data, score)
        assert score.outcome == "running" and not score.lifted
        if offset == 0:
            assert m.seated and m.released
            aligned = m
        else:
            assert not m.seated and m.depth < 0.001
            assert any(
                model.geom(g).name.startswith("wall_")
                for g in data.contact.geom.flatten()
            )
        print(f"{label}: geometric fit={m.seated}, task success=False")
    reversed_pin = reset(model, None)
    reversed_pin.joint("pin_joint").qpos[:] = [*HOLE_XY, HALF_HEIGHT, 0, 1, 0, 0]
    mj.mj_forward(model, reversed_pin)
    assert measure(reversed_pin).seated
    return aligned


def check_scoring(aligned):
    dt = 0.001
    # Both circular ends have identical geometry.
    assert aligned.seated and aligned.tilt < 0.01
    # Clearance is measured from the lowest point even for a horizontal pin.
    held = replace(aligned, grasped=True, released=False)
    score = Score()
    score.update(replace(held, clearance=0.02999, tilt=90, tip_z=0.045), dt, dt)
    assert not score.lifted
    score.update(replace(held, clearance=0.030, tilt=90, tip_z=0.045), 2 * dt, dt)
    assert score.lifted and not score.inserted
    score.update(replace(held, error=RADIAL_GAP + 1e-6), 3 * dt, dt)
    assert not score.inserted
    score.update(replace(held, error=RADIAL_GAP, tip_z=0.015), 4 * dt, dt)
    assert score.inserted and score.outcome == "running"
    assert replace(aligned, tilt=1, error=RADIAL_GAP, tip_z=0.00079).seated
    assert not replace(aligned, tip_z=0.0008).seated
    # Dropping the pin and touching it again in the bore must not score.
    dropped = Score(lifted=True)
    dropped.update(aligned, dt, dt)
    dropped.update(replace(aligned, grasped=True, released=False), 2 * dt, dt)
    assert not dropped.inserted
    # Isolate the final release condition and verify the continuous dwell window.
    ticks = round(DWELL / dt)
    for failure in (
        replace(aligned, released=False),
        replace(aligned, tilt=1.01),
        replace(aligned, tip_z=0.00081),
        replace(aligned, error=RADIAL_GAP + 1e-6),
    ):
        score = Score(lifted=True, inserted=True)
        for i in range(1, ticks):
            score.update(aligned, i * dt, dt)
        assert score.outcome == "running"
        score.update(failure, DWELL, dt)
        assert score.stable_steps == 0
        for i in range(ticks + 1, 2 * ticks + 1):
            score.update(aligned, i * dt, dt)
        assert score.outcome == "success"
    score = Score()
    score.update(aligned, TIME_LIMIT, dt)
    assert score.outcome == "timeout"
    print("Grip, tilt, depth, offset, continuous dwell and timeout checks OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable checks")
    if not (OUT / "robot.xml").is_file():
        parser.error("Run python -m pih.sim.build_robot first")
    model = build_task()
    check_starts(model)
    check_scoring(check_placement(model))
    if args.camera:
        check_camera(model)
    if args.video:
        record(
            model, nominal, OUT / "insertion.mp4", ([0.60, 0, 0.095], 0.71, 166, -38)
        )
    else:
        nominal(model)
    print("Peg-in-hole task checks OK")
