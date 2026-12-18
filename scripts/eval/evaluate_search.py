"""Closed-loop evaluation of PhaseBC / PhaseACT from fixed split positions.

    MUJOCO_GL=egl python -m scripts.eval.evaluate_search --checkpoint build/search/act.pt \
        --split val --out build/search/act_val

The policy sees only RGB, joint state, measured pinch pose (FK), the
motor-effort wrench estimate and its own past actions. Pin state is read
only by the scorer and for logging. ACT executes with temporal ensembling.
"""

import argparse
import csv
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from scripts.data.collect_search import SPLIT, rot6
from pih.learning.dataset import CHUNK as FRAME_EVERY
from pih.learning.dataset import SHAPE
from pih.expert.expert import IKError
from pih.expert.expert_search import PHASES, Arm
from pih.sim.peg_task import TIME_LIMIT, Score, build_task, measure, reset
from pih.learning.policy import pool
from pih.learning.search_policy import ABSOLUTE, CHUNK, build, decode_absolute, predict, proprio, symexp
from pih.sim.sensing import WrenchEstimator

_model = _renderer = _net = None

# Task graph over expert phases: a learned classifier picks the phase, but only
# among the current one and its successors (S2 may be skipped; S3 may fall back
# to S1/S2 when no wall is found, as the expert does).
ORDER = ["align", "approach", "grasp", "lift", "turn", "transfer", "S0", "S1", "S2",
         "S3", "S4", "release", "retreat"]
NEXT = {p: {p} for p in ORDER}
for a, b in zip(ORDER, ORDER[1:]):
    NEXT[a].add(b)
NEXT["lift"].add("transfer")  # upright has no turn
NEXT["S1"].add("S3")
NEXT["S3"].update({"S1", "S2"})
ALLOWED = {PHASES.index(a): [PHASES.index(b) for b in bs] for a, bs in NEXT.items()}


def _init(checkpoint):
    global _model, _renderer, _net
    torch.set_num_threads(1)
    _model = build_task()
    _renderer = mj.Renderer(_model, *SHAPE)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    _net = build(ck["kind"])
    _net.load_state_dict(ck["state"])
    _net.eval()


def render(data):
    _renderer.update_scene(data, camera="policy")
    _renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    return _renderer.render()


def rollout(job):
    seed, mode, frames_out, force_noise, ensemble_m, gate = job
    current = PHASES.index("align")
    clock = 0
    model, net = _model, _net
    data = reset(model, seed, mode=mode)
    score = Score()
    rng = np.random.default_rng(77_000_003 + seed * 2 + (mode == "lying"))
    est = WrenchEstimator(model, noise=force_noise, rng=rng)
    arm = Arm(model, data, score, est)
    qpos, pinch, wrench, acts = [], [], [], []
    frames, img0, imgt = [], None, None
    pending = {}  # tick -> list of (age, symlog action)
    phases = []
    failure = ""
    t = 0
    while score.outcome == "running" and data.time < TIME_LIMIT - 1e-9:
        if t % FRAME_EVERY == 0:
            rgb = render(data)
            if frames_out:
                frames.append(rgb)
            f = torch.as_tensor(pool(rgb), dtype=torch.float32)[None]
            imgt = f
            if img0 is None:
                img0 = f
        p, R = arm.measured()
        qpos.append(data.qpos[:7].copy())
        pinch.append(np.r_[p, rot6(R)])
        wrench.append(arm.wrench.copy())
        arrays = (np.array(qpos), np.array(pinch), np.array(wrench), np.zeros((0, 7)))

        def infer(clk):
            x = torch.as_tensor(proprio(*arrays, t, clk), dtype=torch.float32)[None]
            with torch.no_grad():
                out = predict(net, img0, imgt, x)
            return out[0][0].numpy(), out[1][0].numpy()

        pred, logits = infer(clock)
        if gate:
            allowed = ALLOWED[current]
            ph = allowed[int(np.argmax(logits[allowed]))]
        else:
            ph = int(logits.argmax())
        if ph != current:
            # Training resets the phase clock on the first tick of a phase.
            current, clock = ph, 0
            pred, _ = infer(0)
        phases.append(PHASES[ph])
        if net.kind == "act":
            for k in range(CHUNK):
                pending.setdefault(t + k, []).append(pred[k])
            # Each stored entry keeps all phase heads; pick the current one.
            cands = np.array(pending.pop(t))[:, ph]
            w = np.exp(-ensemble_m * np.arange(len(cands)))  # oldest first
            y = (w[:, None] * cands).sum(0) / w.sum()
        else:
            y = pred[0, ph]
        if ph in ABSOLUTE:
            target_p, target_R, grip = decode_absolute(y[7:])
        else:
            a = symexp(y[:7])
            target_p = p + a[:3]
            target_R = Rotation.from_rotvec(a[3:6]).as_matrix() @ R
            grip = float(a[6])
        try:
            arm.pose(target_p, target_R, grip)
        except IKError:
            failure = "ik"
            break
        t += 1
        clock += 1
    m = measure(data)
    if score.outcome == "success":
        stage = ""
    elif failure:
        stage = failure
    elif not score.lifted and not score.inserted:
        stage = "pickup"
    elif not score.inserted:
        stage = "transfer/insert"
    else:
        stage = "release/seat"
    row = dict(seed=seed, pose=mode, outcome=score.outcome if score.outcome != "running" else "timeout",
               first_failure=stage, seconds=round(data.time, 3), error_mm=m.error * 1000,
               depth_mm=m.depth * 1000, tilt_deg=m.tilt, lifted=score.lifted, inserted=score.inserted,
               max_force_n=arm.max_force, ticks=t,
               phases=" ".join(f"{k}:{v}" for k, v in Counter(phases).items()))
    if frames_out:
        np.save(Path(frames_out) / f"{mode}_{seed}.npy", np.array(frames))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force-noise", type=float, default=1.0)
    ap.add_argument("--ensemble", type=float, default=0.1)
    ap.add_argument("--frames", action="store_true", help="save policy RGB per rollout")
    ap.add_argument("--no-gate", action="store_true", help="free phase argmax (ablation)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with SPLIT.open() as f:
        seeds = [int(r["seed"]) for r in csv.DictReader(f) if r["split"] == a.split]
    if a.limit:
        seeds = seeds[: a.limit]
    jobs = [(s, m, str(out) if a.frames else "", a.force_noise, a.ensemble, not a.no_gate)
            for s in seeds for m in ("upright", "lying")]
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"),
                             initializer=_init, initargs=(a.checkpoint,)) as pool_:
        for row in pool_.map(rollout, jobs, chunksize=2):
            rows.append(row)
            print(f"{row['seed']:6d} {row['pose']:7s} {row['outcome']:8s} {row['first_failure']:16s} "
                  f"t={row['seconds']:5.2f} err={row['error_mm']:.3f} depth={row['depth_mm']:5.2f} "
                  f"tilt={row['tilt_deg']:5.2f}", flush=True)
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in ("upright", "lying"):
        ok = [r["outcome"] == "success" for r in rows if r["pose"] == m]
        print(f"{m}: {sum(ok)}/{len(ok)}")
    print(f"total: {sum(r['outcome'] == 'success' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
