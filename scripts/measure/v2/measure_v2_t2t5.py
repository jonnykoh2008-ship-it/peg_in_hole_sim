"""T2 residual shear and T5 pad split P0 / P2 / P3 (all with solver C3).

    python -m scripts.measure.v2.measure_v2_t2t5 --pad P3

Per pad variant:
  1. E0 on calibration seeds 0-29 of the calibration list (calibrate_v2.CALIB)
     gives that variant's own nominal in-hand model, so no variant is run with
     another variant's nominal (that caused the S0 socket contact with v1
     parameters).
  2. 20 episodes per pose on calibration seeds 30-49 with that nominal.
     Checkpoints: grasp closed (first lift command), transfer end, first S1
     command, before_open. At each: per pad normal force, tangential force,
     its component along the pin axis, the largest T/(mu N) over contacts
     (friction use; 1 = sliding), and the pin-centre moment of the pad forces.
     S0 in-hand change (body-fixed end, calibrate_v2.eval_job convention).
Ground truth is logged only. Static creep / grip resistance for P3 use
measure_v2_matrix (seed 12, same as stage 2).
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from pih.expert import expert_search as es
from pih.sim import world_v2
from scripts.measure.v2 import calibrate_v2 as C

OUT = Path("docs/results/review/v2/t2t5")
_model = None


def pad_forces(model, data):
    pin = model.geom("pin").id
    axis = data.body("pin").xmat.reshape(3, 3)[:, 2]
    c = data.body("pin").xpos
    f6 = np.zeros(6)
    side = {s: dict(n=0, N=0.0, muN=0.0, T=np.zeros(3), use=0.0, M=np.zeros(3)) for s in ("left_pad", "right_pad")}
    for i, con in enumerate(data.contact):
        if pin not in con.geom:
            continue
        other = con.geom[1] if con.geom[0] == pin else con.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        if body not in side:
            continue
        mj.mj_contactForce(model, data, i, f6)
        fw = con.frame.reshape(3, 3).T @ f6[:3]  # force on geom[1] in world
        if con.geom[0] == pin:
            fw = -fw  # force on the pin
        n = con.frame[:3] if con.geom[1] == pin else -con.frame[:3]
        N = float(fw @ n)
        T = fw - N * n
        s = side[body]
        s["n"] += 1
        s["N"] += N
        s["muN"] += con.friction[0] * N
        s["T"] += T
        s["use"] = max(s["use"], float(np.linalg.norm(T) / (con.friction[0] * N)) if N > 1e-9 else 0.0)
        s["M"] += np.cross(con.pos - c, fw)
    out = {}
    for k, s in side.items():
        out[k] = dict(n=s["n"], N=s["N"], T=float(np.linalg.norm(s["T"])), T_axial=float(s["T"] @ axis),
                      use_max=s["use"], use_pad=float(np.linalg.norm(s["T"]) / s["muN"]) if s["muN"] > 0 else 0.0)
    M = side["left_pad"]["M"] + side["right_pad"]["M"]
    out["moment_Nm"] = float(np.linalg.norm(M))
    return out


def _init(pad, nominal):
    global _model
    _model = world_v2.build(pad, "C3")
    for pose, (tip, ax) in nominal.items():
        es.NOMINAL[pose] = (np.array(tip), np.array(ax))


def episode(args):
    seed, pose = args
    st, shear = {}, {}

    def hook(name, arm, **kw):
        if name == "transfer_end":
            st["a"] = C.in_hand(arm.data, pose)
            shear["transfer_end"] = pad_forces(arm.model, arm.data)
        if name == "before_open":
            shear["before_open"] = pad_forces(arm.model, arm.data)

    def observe(arm, action):
        if arm.phase == "lift" and "grasp_closed" not in shear:
            shear["grasp_closed"] = pad_forces(arm.model, arm.data)
        if arm.phase == "S1" and "b" not in st and "a" in st:
            st["b"] = C.in_hand(arm.data, pose, st["a"][2])
            shear["S1_start"] = pad_forces(arm.model, arm.data)

    r = es.run(_model, seed, observe, mode=pose, hook=hook)
    out = dict(seed=seed, pose=pose, outcome=r.outcome, failure=r.failure, err=r.error_mm, shear=shear, s0=None)
    if "b" in st:
        (ta, aa, _, Ra), (tb, ab, _, Rb) = st["a"], st["b"]
        out["s0"] = dict(tip_shift_mm=((tb - ta) * 1000).tolist(),
                         axis_change_deg=float(np.degrees(np.arccos(np.clip(aa @ ab, -1, 1)))),
                         rotvec_deg=np.degrees(Rotation.from_matrix(Rb @ Ra.T).as_rotvec()).tolist())
    return out


def e0_nominal(pad):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=C._init_world,
                             initargs=(pad, "C3")) as ex:
        rows = list(ex.map(C.e0_job, [(s, m) for s in C.CALIB[:30] for m in ("upright", "lying")], chunksize=2))
    s = C.summarise_e0(rows)
    return {p: ((np.array(s[p]["tip_mean_mm"]) / 1000).tolist(), s[p]["axis_mean"]) for p in s}, s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", required=True, choices=("P0", "P2", "P3"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    nominal, e0 = e0_nominal(a.pad)
    jobs = [(s, m) for s in C.CALIB[30:50] for m in ("upright", "lying")]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), initializer=_init,
                             initargs=(a.pad, nominal)) as ex:
        rows = list(ex.map(episode, jobs, chunksize=2))
    json.dump(dict(pad=a.pad, solver="C3", e0=e0, nominal=nominal, rows=rows),
              open(OUT / f"{a.pad}C3.json", "w"), indent=1, default=float)
    for pose in ("upright", "lying"):
        r = [x for x in rows if x["pose"] == pose]
        ts = np.array([x["s0"]["tip_shift_mm"] for x in r if x["s0"]])
        dev = np.linalg.norm(ts - ts.mean(0), axis=1) if len(ts) else np.array([np.nan])
        print(f"{a.pad}C3 {pose}: success {sum(x['outcome'] == 'success' for x in r)}/{len(r)} "
              f"S0 tip shift rms dev {np.sqrt((dev ** 2).mean()):.3f} mm")
        for cp in ("grasp_closed", "transfer_end", "S1_start", "before_open"):
            v = [x["shear"][cp] for x in r if cp in x["shear"]]
            if not v:
                continue
            ta = np.mean([abs(x[s]["T_axial"]) for x in v for s in ("left_pad", "right_pad")])
            use = np.max([x[s]["use_max"] for x in v for s in ("left_pad", "right_pad")])
            up = [x[s]["use_pad"] for x in v for s in ("left_pad", "right_pad")]
            mo = np.mean([x["moment_Nm"] for x in v])
            print(f"   {cp:13s} |T_axial| per pad {ta:5.1f} N, contact max T/muN {use:.2f}, "
                  f"pad |T|/sum(muN) mean {np.mean(up):.2f} max {np.max(up):.2f}, pad moment {mo:.3f} N·m")


if __name__ == "__main__":
    main()
