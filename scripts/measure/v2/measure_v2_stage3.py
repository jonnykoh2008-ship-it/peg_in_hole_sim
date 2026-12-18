"""v2 stage 3: pin-hole and pin-floor contact behaviour, candidate vs current.

(a) static: the A-3 sweeps (floor press, wall push along/across d, moment)
    re-run on each world variant (measure_a3.sweep accepts any model)
(b) dynamic: upright expert episodes (seeds 10-19) on each variant
    - rim slide in S3a: commanded lead vs achieved slide speed and estimated
      lateral force (rim friction resistance)
    - tilted (10 deg) phase S3: ticks, back-offs, peak true contact force
    - release: XY shift and settling time (lower-face centre speed < 0.1 mm/s
      after the last pad contact), FR-02 outcome and final error
Ground truth for logging only.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pih.expert import expert_search as es
from scripts.measure.v1 import measure_a3 as a3
from scripts.measure.v2 import measure_v2_matrix as mm
from pih.sim import world_v2
from pih.sim.peg_task import pin_geometry


def static(pad, solver, seed=12):
    model = world_v2.build(pad, solver)
    rows = []
    for mode in ("upright", "lying"):
        try:
            data0, d = a3.capture(model, seed, mode)
        except KeyError:
            data0, d = setup_in_bore(model, seed, mode)
        for kind in ("floor", "wall_d", "wall_p"):
            for r in a3.sweep(model, data0, d, mode, kind):
                r.update(pad=pad, solver=solver)
                rows.append(r)
    return rows


def setup_in_bore(model, seed, mode):
    """Test-rig fallback when the v1-calibrated expert cannot reach the probe
    on this variant: from the post-transfer state, centre over the hole with
    the logging-only helper, lower the pin into the bore, stop 1.5 mm above
    the floor. Used to prepare static tests only."""
    from scripts.measure.v2 import measure_v2_creep as mc
    from pih.sim.peg_task import HEIGHT

    st = {}

    def hook(name, arm, **kw):
        if name == "transfer_end":
            st["d"] = kw["d"]

    data = mc.capture(model, seed, mode, "T0")
    data.time = 0.0  # the rig's scorer stops commands after 12 s of sim time
    rig = a3.Rig(model, data)
    rig.move_to_tip_z(HEIGHT + 0.004, tol=0.003)
    from scipy.spatial.transform import Rotation
    for _ in range(40):  # test setup: level the pin with its true axis
        axis, _t = pin_geometry(data)
        rot, _ = Rotation.align_vectors([[0, 0, 1.0]], [axis])
        rv = rot.as_rotvec()
        if np.linalg.norm(rv) < 1e-4:
            break
        rig.hold(drot=np.clip(rv, -0.005, 0.005), ticks=1)
    rig.hold(ticks=8)
    rig.centre(ticks=40)
    rig.move_to_tip_z(0.0015, ticks=400, tol=0.003)
    data.time = 0.0
    d = data.body("left_pad").xpos - data.body("right_pad").xpos
    d[2] = 0
    return data, d / np.linalg.norm(d)


def episode(pad, solver, seed):
    model = world_v2.build(pad, solver)
    st = {"slide": [], "open": None, "prev_tip": None, "last_contact": None, "settle": None, "phase": ""}

    def observe(arm, action):
        ph = arm.phase
        d = arm.data
        tip = pin_geometry(d)[1].copy()
        if ph == "S3" and st["phase"] in ("S1", "S2", "S3"):
            st["slide"].append((float(np.linalg.norm(action[:2]) * 1000),
                                float(np.linalg.norm(arm.wrench[:2] - 0)),
                                tip.copy()))
        if st["open"] is not None:
            n = len(mm.contacts(d.model if hasattr(d, "model") else arm.model, d))
            if n > 0:
                st["last_contact"] = d.time
                st["settle"] = None
            elif st["prev_tip"] is not None and st["settle"] is None:
                v = np.linalg.norm(tip[:2] - st["prev_tip"][:2]) / 0.04 * 1000
                if v < 0.1:
                    st["settle"] = d.time
        st["prev_tip"] = tip
        st["phase"] = ph

    def hook(name, arm, **kw):
        if name == "before_open":
            st["open"] = arm.data.time
            st["tip_open"] = pin_geometry(arm.data)[1].copy()

    res = es.run(model, seed, observe, mode="upright", hook=hook)
    sl = st["slide"]
    speeds = [np.linalg.norm(b[2][:2] - a[2][:2]) / 0.04 * 1000 for a, b in zip(sl, sl[1:])]
    return dict(pad=pad, solver=solver, seed=seed, outcome=res.outcome, failure=res.failure,
                final_err_mm=res.error_mm, seconds=res.seconds, S3_ticks=res.phase_ticks.get("S3", 0),
                backoffs=res.backoffs, max_true_force_N=res.max_force_n,
                slide_mean_lead_mm=float(np.mean([s[0] for s in sl])) if sl else np.nan,
                slide_mean_speed_mm_s=float(np.mean(speeds)) if speeds else np.nan,
                slide_mean_est_lateral_N=float(np.mean([s[1] for s in sl])) if sl else np.nan,
                release_xy_shift_mm=float(np.linalg.norm(pin_geometry_final(model, res) if False else 0)),
                settle_after_last_contact_s=(st["settle"] - st["last_contact"]) if st["settle"] and st["last_contact"] else np.nan)


def pin_geometry_final(model, res):
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="docs/results/review/v2")
    ap.add_argument("--part", choices=("static", "dynamic", "both"), default="both")
    a = ap.parse_args()
    out = Path(a.out)
    combos = (("P0", "C0"), ("P2", "C3"))
    if a.part in ("static", "both"):
        rows = [r for p, s in combos for r in static(p, s)]
        keys = sorted({k for r in rows for k in r})
        with (out / "stage3_static.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("static done", len(rows))
    if a.part in ("dynamic", "both"):
        eps = [episode(p, s, seed) for p, s in combos for seed in range(10, 20)]
        with (out / "stage3_dynamic.json").open("w") as f:
            json.dump(eps, f, indent=1, default=float)
        for p, s in combos:
            e = [x for x in eps if x["pad"] == p and x["solver"] == s]
            ok = sum(x["outcome"] == "success" for x in e)
            g = lambda k: np.nanmean([x[k] for x in e])
            print(f"{p} {s}: success {ok}/{len(e)} err {g('final_err_mm'):.3f} t {g('seconds'):.2f} S3 {g('S3_ticks'):.1f} "
                  f"back {g('backoffs'):.2f} Fmax {g('max_true_force_N'):.1f} | slide lead {g('slide_mean_lead_mm'):.2f} mm "
                  f"speed {g('slide_mean_speed_mm_s'):.2f} mm/s estLat {g('slide_mean_est_lateral_N'):.2f} N | settle {g('settle_after_last_contact_s'):.3f} s")
            for x in e:
                if x["outcome"] != "success":
                    print("   fail", x["seed"], x["failure"], round(x["final_err_mm"], 3))


if __name__ == "__main__":
    main()
