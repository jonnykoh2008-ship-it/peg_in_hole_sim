"""Record search-expert demonstrations on the fixed split positions.

Each successful episode becomes one HDF5 file. Policy inputs are what the
real cell provides: policy-camera RGB (5 Hz), joint state, measured pinch
pose (forward kinematics), the motor-effort wrench estimate (filtered and
noisy, not tared) and the previous action. Phase/event labels are training
targets only. Pin state is stored under diagnostics/ for analysis.

    MUJOCO_GL=egl python -m scripts.data.collect_search --split train --out build/search/train
"""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from pih.learning.dataset import CHUNK, SHAPE
from pih.expert.expert_search import EVENTS, PHASE_ID, PHASES, Config, run
from pih.sim.peg_task import CONTROL_HZ, build_task

SPLIT = Path("docs/results/double_split.csv")
MODES = ("upright", "lying")

_model = _renderer = None


def rot6(R):
    """Continuous 6D rotation: first two columns of the matrix."""
    return R[:, :2].T.ravel()


def _init():
    global _model, _renderer
    _model = build_task()
    _renderer = mj.Renderer(_model, *SHAPE)


def render(data):
    _renderer.update_scene(data, camera="policy")
    _renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return _renderer.render()


def episode(job):
    seed, mode, out, cfg = job
    buf = {k: [] for k in ("rgb", "rgb_tick", "qpos", "qvel", "pinch", "wrench",
                           "action", "ctrl", "phase", "events", "pin", "time")}

    def observe(arm, action):
        # arm.events holds what was detected since the previous command,
        # i.e. the cue this command responds to.
        t = len(buf["action"])
        if t % CHUNK == 0:
            buf["rgb"].append(render(arm.data))
            buf["rgb_tick"].append(t)
        p, R = arm.measured()
        buf["qpos"].append(arm.data.qpos[:7].copy())
        buf["qvel"].append(arm.data.qvel[:7].copy())
        buf["pinch"].append(np.r_[p, rot6(R)])
        buf["wrench"].append(arm.wrench.copy())
        buf["action"].append(action.copy())
        buf["phase"].append(PHASE_ID[arm.phase])
        buf["events"].append(arm.events.copy())
        buf["pin"].append(arm.data.joint("pin_joint").qpos.copy())
        buf["time"].append(arm.data.time)
        buf["ctrl"].append(arm.data.ctrl.copy())

    res = run(_model, seed, observe, mode=mode, cfg=cfg)
    row = asdict(res)
    row.pop("phase_ticks")
    row["ticks"] = len(buf["action"])
    if res.outcome == "success" and out is not None:
        path = Path(out) / f"{mode}_{seed}.h5"
        tmp = path.with_suffix(".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs.update(seed=seed, mode=mode, hz=CONTROL_HZ, chunk=CHUNK,
                           phases=",".join(PHASES), events=",".join(EVENTS),
                           action="dp_world_m(3),drotvec_world_rad(3),grip(0-255)")
            f.create_dataset("rgb", data=np.array(buf["rgb"]), compression="gzip", compression_opts=4)
            for k in ("rgb_tick", "qpos", "qvel", "pinch", "wrench", "action", "ctrl", "phase", "events", "time"):
                f.create_dataset(k, data=np.array(buf[k]))
            f.create_dataset("diagnostics/pin", data=np.array(buf["pin"]))
        tmp.rename(path)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    a = ap.parse_args()
    with SPLIT.open() as f:
        seeds = [int(r["seed"]) for r in csv.DictReader(f) if r["split"] == a.split]
    if a.limit:
        seeds = seeds[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m, None if a.no_save else str(out), Config()) for s in seeds for m in a.modes]
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init) as pool:
        for row in pool.map(episode, jobs, chunksize=2):
            rows.append(row)
            print(f"{row['seed']:6d} {row['pose']:7s} {row['outcome']:8s} {row['failure']:14s} "
                  f"t={row['seconds']:5.2f} err={row['error_mm']:.3f}", flush=True)
    with (out / f"attempts_{'_'.join(a.modes)}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in a.modes:
        ok = [r["outcome"] == "success" for r in rows if r["pose"] == m]
        print(f"{m}: {sum(ok)}/{len(ok)}")


if __name__ == "__main__":
    main()
