"""v2 stage 1-2: is the ~30 N per-pad shear in the side grasp physical?

For the pin during grasp/lift/transfer (ground truth, logging only):
  * every pin contact: world position, contact frame, force on the pin in
    world coordinates (frame^T f, sign checked by the balance below)
  * per pad: normal / tangential split, tangential split into the pin-axis
    (axial) and circumferential directions, contact point offset L-R
  * balance about the pin centre of mass: sum of contact forces + gravity
    vs m*a, sum of moments vs d(I w)/dt (quasi-static check)
  * pad motion in the hand (pinch) frame while the fingers close

    python -m scripts.measure.v2.measure_v2_shear --out docs/results/review/v2
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from pih.expert import expert_search as es
from pih.sim.peg_task import build_task, pin_geometry


def pin_contacts(model, data):
    pin = model.geom("pin").id
    f6 = np.zeros(6)
    out = []
    for i, c in enumerate(data.contact):
        if pin not in c.geom:
            continue
        other = c.geom[1] if c.geom[0] == pin else c.geom[0]
        body = model.body(model.geom_bodyid[other]).name
        mj.mj_contactForce(model, data, i, f6)
        frame = c.frame.reshape(3, 3)
        f_world = frame.T @ f6[:3]
        # mj_contactForce: force that geom[0] exerts on geom[1] along +normal
        # (normal points from geom[0] to geom[1]); flip when the pin is geom[0].
        on_pin = f_world if c.geom[1] == pin else -f_world
        t_world = frame.T @ f6[3:]
        tq_pin = t_world if c.geom[1] == pin else -t_world
        out.append(dict(body=body, pos=c.pos.copy(), normal=frame[0].copy(),
                        f=on_pin, torsion=tq_pin, fn=float(f6[0]), dist=float(c.dist),
                        geom=model.geom(other).name))
    return out


def balance(model, data, contacts):
    pin = model.body("pin").id
    m = model.body_mass[pin]
    com = data.xipos[pin]
    F = sum((c["f"] for c in contacts), np.zeros(3)) + m * model.opt.gravity
    M = sum((np.cross(c["pos"] - com, c["f"]) + c["torsion"] for c in contacts), np.zeros(3))
    acc = np.zeros(6)
    # cacc is only filled by mj_rnePostConstraint (logging copy, state unchanged).
    scratch = mj.MjData(model)
    scratch.qpos[:], scratch.qvel[:], scratch.qacc[:] = data.qpos, data.qvel, data.qacc
    scratch.ctrl[:], scratch.act[:] = data.ctrl, data.act
    mj.mj_forward(model, scratch)
    scratch.qacc[:] = data.qacc
    mj.mj_rnePostConstraint(model, scratch)
    mj.mj_objectAcceleration(model, scratch, mj.mjtObj.mjOBJ_BODY, pin, acc, 0)
    # Rotational balance: d(Iw)/dt about the COM in world axes.
    R = data.xmat[pin].reshape(3, 3)
    I = R @ np.diag(model.body_inertia[pin]) @ R.T
    w = np.zeros(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, pin, w, 0)
    Iw_dot = I @ acc[:3] + np.cross(w[:3], I @ w[:3])
    return F, M, m * (acc[3:] - np.cross(w[:3], w[3:])), Iw_dot


def pad_summary(data, contacts):
    axis, _ = pin_geometry(data)
    pin_c = data.body("pin").xpos
    res = {}
    for side in ("left_pad", "right_pad"):
        cs = [c for c in contacts if c["body"] == side]
        if not cs:
            res[side] = None
            continue
        f = sum((c["f"] for c in cs), np.zeros(3))
        n = cs[0]["normal"] if cs[0]["f"] @ cs[0]["normal"] >= 0 else -cs[0]["normal"]
        fn = f @ n
        ft = f - fn * n
        p = np.mean([c["pos"] for c in cs], 0)
        radial = p - pin_c - ((p - pin_c) @ axis) * axis
        circ = np.cross(axis, radial / max(np.linalg.norm(radial), 1e-9))
        res[side] = dict(n_contacts=len(cs), geoms=[c["geom"] for c in cs], force=f.tolist(),
                         normal_N=float(abs(fn)), tangential_N=float(np.linalg.norm(ft)),
                         axial_N=float(ft @ axis), circumferential_N=float(ft @ circ),
                         contact_pos_mm=(p * 1000).tolist(),
                         pos_along_axis_mm=float((p - pin_c) @ axis * 1000),
                         torsion_Nm=float(sum(c["torsion"] @ n for c in cs)))
    return res


def run(model, seed, mode):
    snaps, pads = {}, []
    st = {"phase": ""}

    def observe(arm, action):
        d = arm.data
        ph = arm.phase
        R = d.site("pinch").xmat.reshape(3, 3)
        p = d.site("pinch").xpos
        if ph == "grasp":
            pads.append(dict(t=d.time,
                             left=(R.T @ (d.body("left_pad").xpos - p) * 1000).tolist(),
                             right=(R.T @ (d.body("right_pad").xpos - p) * 1000).tolist(),
                             pin=(R.T @ (d.body("pin").xpos - p) * 1000).tolist(),
                             ctrl=float(d.ctrl[6])))
        if ph in ("grasp", "lift", "transfer", "turn", "S0") and ph != st["phase"] or (ph == "lift" and "lift_mid" not in snaps and len(snaps) >= 2):
            key = ph if ph != st["phase"] else "lift_mid"
            cs = pin_contacts(model, d)
            F, M, ma, iw = balance(model, d, cs)
            snaps[key] = dict(t=d.time, pads=pad_summary(d, cs),
                              others=[dict(body=c["body"], fn=c["fn"]) for c in cs if c["body"] not in ("left_pad", "right_pad")],
                              net_force=F.tolist(), m_a=ma.tolist(), net_moment_about_com=M.tolist(), Iw_dot=iw.tolist(),
                              pad_couple_Nm=None)
            lp, rp = snaps[key]["pads"].get("left_pad"), snaps[key]["pads"].get("right_pad")
            if lp and rp:
                fl, fr = np.array(lp["force"]), np.array(rp["force"])
                arm_ = (np.array(lp["contact_pos_mm"]) - np.array(rp["contact_pos_mm"])) / 1000
                snaps[key]["pad_couple_Nm"] = np.cross(arm_, (fl - fr) / 2).tolist()
                snaps[key]["LR_offset_mm"] = (arm_ * 1000).tolist()
        st["phase"] = ph

    es.run(model, seed, observe, mode=mode)
    return snaps, pads


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default="docs/results/review/v2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_task()
    result = {}
    for mode in ("upright", "lying"):
        snaps, pads = run(model, a.seed, mode)
        result[mode] = dict(snapshots=snaps, pad_motion_during_grasp=pads[::2])
        print(f"== {mode}")
        for k, s in snaps.items():
            print(f"  [{k} t={s['t']:.2f}] net F {np.round(s['net_force'],2)} vs m*a {np.round(s['m_a'],2)} | "
                  f"net M {np.round(s['net_moment_about_com'],3)} vs d(Iw)/dt {np.round(s['Iw_dot'],3)} | pad couple {np.round(s['pad_couple_Nm'],3) if s['pad_couple_Nm'] else None}")
            for side, p in s["pads"].items():
                if p:
                    print(f"     {side}: n={p['n_contacts']} {p['geoms']} N={p['normal_N']:.1f} T={p['tangential_N']:.1f} "
                          f"(axial {p['axial_N']:+.1f}, circ {p['circumferential_N']:+.1f}) at axis {p['pos_along_axis_mm']:+.1f} mm, torsion {p['torsion_Nm']:+.4f} N·m")
            if s.get("LR_offset_mm"):
                print(f"     L-R contact offset (mm) {np.round(s['LR_offset_mm'],2)}; others {s['others']}")
        pm = pads
        if pm:
            first, last = pm[0], pm[-1]
            print("  pad motion during grasp (pinch frame, mm): left", np.round(first["left"], 2), "->", np.round(last["left"], 2),
                  " right", np.round(first["right"], 2), "->", np.round(last["right"], 2), " pin", np.round(first["pin"], 2), "->", np.round(last["pin"], 2))
    (out / "shear.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
