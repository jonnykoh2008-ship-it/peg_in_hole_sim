"""FR-03: scripted IK demonstrator for the seeded peg task."""

import argparse
import csv
from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pih.sim.build_robot import OUT
from pih.sim.peg_task import (
    HEIGHT,
    HIGH,
    HOLE_XY,
    Score,
    apply_action,
    build_task,
    measure,
    pin_geometry,
    reset,
)
from pih.sim.record import record

DOWN = np.diag([1.0, -1.0, -1.0]).ravel()


class IKError(RuntimeError):
    """No joint-limited solution within the requested pose tolerance."""


def solve(model, scratch, xyz, initial, orientation=DOWN):
    """Solve for pinch position and requested flange orientation on scratch data."""

    def residual(q):
        scratch.qpos[:6] = q
        # Site poses require the full position pass.
        mj.mj_fwdPosition(model, scratch)
        dx = scratch.site("pinch").xpos - xyz
        dr = scratch.body("link_6").xmat - orientation
        return np.r_[dx, 0.2 * dr]

    result = least_squares(
        residual, initial, bounds=model.jnt_range[:6].T, max_nfev=60, gtol=1e-10
    )
    if not result.success or np.linalg.norm(result.fun) > 1e-6:
        raise IKError(f"Unreachable target {xyz}")
    return result.x


@dataclass(frozen=True)
class Stage:
    name: str
    xyz: tuple
    joints: np.ndarray
    grip: int
    ticks: int


def plan(model, data):
    """Use the initial physical pose only. Both ends of the pin are equivalent."""
    scratch = mj.MjData(model)
    pin = data.body("pin")
    x, y = pin.xpos[:2]
    hx, hy = data.body("socket").xpos[:2]
    axis = pin.xmat.reshape(3, 3)[:, 2]
    if abs(axis[2]) < 0.5:
        return plan_lying(model, scratch, pin.xpos, axis, hx, hy)
    above_pick = (x, y, 0.140)
    pick = (x, y, 0.046)
    above_hole = (hx, hy, 0.140)
    q_above = solve(model, scratch, above_pick, HIGH)
    q_pick = solve(model, scratch, pick, q_above)
    q_hole = solve(model, scratch, above_hole, q_above)
    return [
        Stage("align", above_pick, q_above, 0, 15),
        Stage("approach", pick, q_pick, 0, 25),
        Stage("grasp", pick, q_pick, 200, 19),
        Stage("lift", above_pick, q_above, 200, 25),
        Stage("transfer", above_hole, q_hole, 200, 33),
    ]


def plan_lying(model, scratch, center, axis, hx, hy):
    # The closing direction is local X. Align local -Y with the pin, then
    # rotate -Y to vertical and point the flange horizontally toward -X.
    angle = np.arctan2(axis[1], axis[0]) % np.pi
    down = Rotation.from_euler("z", angle - np.pi / 2).as_matrix() @ DOWN.reshape(3, 3)
    side = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    # Grip off-centre to leave room for the rim. The 5 mm X correction
    # accounts for the pin sitting below the pinch site during pickup.
    xy = center[:2] - 0.014 * down[:2, 1]
    above = (*xy, 0.155)
    pick = (*xy, 0.021)
    turn = (hx + 0.005, hy, 0.19)
    approach = (hx + 0.005, hy, 0.082)
    q_above = solve(model, scratch, above, HIGH, down.ravel())
    q_pick = solve(model, scratch, pick, q_above, down.ravel())
    q_turn = solve(model, scratch, turn, HIGH, side.ravel())
    q_approach = solve(model, scratch, approach, q_turn, side.ravel())
    return [
        Stage("align", above, q_above, 0, 28),
        Stage("approach", pick, q_pick, 0, 30),
        Stage("grasp", pick, q_pick, 200, 19),
        Stage("lift", above, q_above, 200, 30),
        Stage("turn", turn, q_turn, 200, 54),
        Stage("transfer", approach, q_approach, 200, 28),
    ]


def insertion(model, data, transfer, lying):
    """Recompute tip alignment from live state between motions (expert only)."""
    scratch = mj.MjData(model)
    scratch.qpos[:6] = transfer.joints
    mj.mj_fwdPosition(model, scratch)
    ori = scratch.body("link_6").xmat.reshape(3, 3).copy()
    xyz = np.array(transfer.xyz)

    def move(name, ticks, grip=200):
        q = solve(model, scratch, xyz, data.ctrl[:6], ori.ravel())
        return Stage(name, tuple(xyz), q, grip, ticks)

    # Settle above the rim before correcting tilt about the lower end.
    xyz[2] -= measure(data).tip_z - HEIGHT - 0.004
    yield move("hover", 10 if lying else 16)
    axis, tip = pin_geometry(data)
    corr, _ = Rotation.align_vectors([0.0, 0.0, 1.0], axis)
    xyz = np.r_[HOLE_XY, HEIGHT + 0.004] + corr.apply(xyz - tip)
    ori = corr.as_matrix() @ ori
    yield move("level", 7)
    _, tip = pin_geometry(data)
    xyz[:2] += HOLE_XY - tip[:2]
    yield move("center", 5)
    xyz[2] -= 0.007
    yield move("enter", 13)
    xyz[2] -= measure(data).tip_z - (0.004 if lying else 0.003)
    yield move("insert", 16)
    yield move("release", 19, 0)
    xyz[2] = 0.19 if lying else 0.14
    yield move("retreat", 30 if lying else 25, 0)


def actions(start, stage):
    end = np.r_[stage.joints, stage.grip]
    for i in range(1, stage.ticks + 1):
        u = min(1.0, i / (0.8 * stage.ticks))
        yield start + (end - start) * u * u * (3 - 2 * u)


@dataclass(frozen=True)
class Result:
    seed: int
    x_mm: float
    y_mm: float
    pose: str
    z_mm: float
    azimuth_deg: float | None
    pregrasp_z_mm: float
    pregrasp_tilt_deg: float
    outcome: str
    first_failure: str
    seconds: float
    error_mm: float
    depth_mm: float
    tilt_deg: float
    pinch_error_mm: float
    grasped: bool


def run_expert(model, seed, observe=None, *, mode="mixed"):
    """Call observe(data, stage_name, action) immediately BEFORE each action."""
    data = reset(model, seed, mode=mode)
    axis = data.body("pin").xmat.reshape(3, 3)[:, 2].copy()
    lying = abs(axis[2]) < 0.5
    z = data.body("pin").xpos[2] * 1000
    pre_z = pre_tilt = float("nan")
    x, y = data.body("pin").xpos[:2] * 1000
    score = Score()
    failure = ""
    m = measure(data)
    pinch_error = float("nan")

    def execute(stage):
        nonlocal pre_z, pre_tilt, pinch_error, m
        if stage.name == "grasp":
            pre_z = data.body("pin").xpos[2] * 1000
            pre_tilt = m.tilt
        for action in actions(data.ctrl.copy(), stage):
            if observe is not None:
                observe(data, stage.name, action)
            m = apply_action(model, data, score, action)
            if score.outcome == "timeout" or any(w.number for w in data.warning):
                return stage.name + (
                    ":timeout" if score.outcome == "timeout" else ":physics"
                )
            if (
                stage.name in ("hover", "level", "center", "enter", "insert")
                and not m.grasped
            ):
                return stage.name + ":lost_grip"
        pinch_error = np.linalg.norm(data.site("pinch").xpos - stage.xyz) * 1000
        passed = {
            "align": pinch_error < 1,
            "approach": pinch_error < 1,
            "grasp": m.grasped,
            "lift": score.lifted and m.grasped,
            "turn": score.lifted and m.grasped,
            "transfer": score.lifted and m.grasped and m.error <= 0.005,
            "hover": m.clearance > HEIGHT,
            "level": m.clearance > HEIGHT,
            "center": m.clearance > HEIGHT and m.error < 0.0005 and m.tilt < 1,
            "enter": m.depth >= 0.001,
            "insert": score.inserted and m.grasped,
            "release": m.released and m.seated,
            "retreat": score.outcome == "success" and m.released and m.seated,
        }
        return "" if passed[stage.name] else stage.name

    try:
        stages = plan(model, data)
        for stage in stages:
            failure = execute(stage)
            if failure:
                break
        if not failure:
            for stage in insertion(model, data, stages[-1], lying):
                failure = execute(stage)
                if failure:
                    break
    except IKError as exc:
        failure = str(exc)
    return Result(
        seed,
        x,
        y,
        "lying" if lying else "upright",
        z,
        np.degrees(np.arctan2(axis[1], axis[0])) % 180 if lying else None,
        pre_z,
        pre_tilt,
        "failed" if failure else score.outcome,
        failure,
        data.time,
        m.error * 1000,
        m.depth * 1000,
        m.tilt,
        pinch_error,
        m.grasped,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--video", action="store_true", help="Record the first seed")
    parser.add_argument(
        "--mode", choices=("mixed", "upright", "lying"), default="mixed"
    )
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1:
        parser.error("Expected seed >= 0 and episodes >= 1")
    if not (OUT / "robot.xml").exists():
        parser.error("Run python -m pih.sim.build_robot first")
    model = build_task()
    prefix = f"expert_{args.mode}"
    path = OUT / f"{prefix}_{args.seed}_{args.episodes}.csv"
    wins = 0
    counts = {"upright": [], "lying": []}

    def movie(model, frame):
        return run_expert(
            model, args.seed, lambda data, stage, action: frame(data), mode=args.mode
        )

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=Result.__annotations__)
        writer.writeheader()
        for seed in range(args.seed, args.seed + args.episodes):
            if args.video and seed == args.seed:
                result = record(
                    model,
                    movie,
                    OUT / f"{prefix}_{seed}.mp4",
                    ([0.60, 0, 0.105], 0.78, 35, -32),
                )
            else:
                result = run_expert(model, seed, mode=args.mode)
            writer.writerow(asdict(result))
            file.flush()
            counts[result.pose].append(result.outcome == "success")
            wins += result.outcome == "success"
            print(
                f"seed={seed} {result.pose} {result.outcome} {result.first_failure} "
                f"error={result.error_mm:.3f} mm depth={result.depth_mm:.2f} mm",
                flush=True,
            )
    for pose, outcomes in counts.items():
        if outcomes:
            print(f"{pose}: {sum(outcomes)}/{len(outcomes)}")
    print(
        f"Expert success: {wins}/{args.episodes} ({wins / args.episodes:.1%}) | {path}"
    )
    if wins < args.episodes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
