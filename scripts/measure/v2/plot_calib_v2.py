"""Recalibration figure: S0 in-hand rotation and final XY error on the val split.

    python -m scripts.measure.v2.plot_calib_v2
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("docs/results/review/v2")
V1P, CAL = "#f47230", "#257de0"  # v1 parameters / recalibrated
cal = json.load(open(D / "calib/eval_params_v2.json"))["rows"]
s0_v1 = json.load(open(D / "s0_change_P2C3.json"))
st5 = json.load(open(D / "stage5_expert_val.json"))["P2C3_v2nominal"]

fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.3))
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e6e6e6", lw=0.8)
    a.set_axisbelow(True)

# (a) S0 in-hand axis change per pose
a = ax[0]
rng = np.random.default_rng(0)
for i, pose in enumerate(("upright", "lying")):
    v1 = [x["axis_change_deg"] for x in s0_v1 if x["pose"] == pose and x["ok"]]
    c = [x["s0"]["axis_change_deg"] for x in cal if x["pose"] == pose and x["s0"]]
    for k, (vals, col, lab) in enumerate(((v1, V1P, "v1 parameters (stage 4, n=20)"), (c, CAL, "recalibrated (val, n=50)"))):
        x = i + (k - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(vals))
        a.scatter(x, vals, s=14, color=col, edgecolor="white", lw=0.6, label=lab if i == 0 else None, zorder=3)
        a.text(i + (k - 0.5) * 0.36, max(vals) + 0.12, f"{np.mean(vals):.2f}±{np.std(vals, ddof=1):.2f}°",
               ha="center", fontsize=7.5, color="#1f1f1f")
a.set_xticks([0, 1], ["upright", "lying"])
a.set_xlim(-0.6, 1.6)
a.set_ylabel("in-hand axis change across S0 (deg)")
a.set_title("S0 in-hand rotation (P2 C3)", fontsize=10, loc="left")
a.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

# (b) final XY error, val split
a = ax[1]
for i, pose in enumerate(("upright", "lying")):
    o = [x["err"] for x in st5 if x["pose"] == pose]
    c = [x["err"] for x in cal if x["pose"] == pose]
    for k, (vals, col, lab) in enumerate(((o, V1P, "stage 5 v2nominal (no release recalibration)"),
                                          (c, CAL, "recalibrated"))):
        x = i + (k - 0.5) * 0.36 + rng.uniform(-0.07, 0.07, len(vals))
        a.scatter(x, vals, s=14, color=col, edgecolor="white", lw=0.6, label=lab if i == 0 else None, zorder=3)
        ok = sum(v <= 0.5 for v in vals)
        a.text(i + (k - 0.5) * 0.36, 0.64, f"{ok}/50", ha="center", fontsize=7.5, color="#1f1f1f")
a.axhline(0.5, color="#8a8a8a", ls="--", lw=1)
a.text(1.58, 0.51, "FR-02 0.5 mm", fontsize=7, color="#8a8a8a", ha="right", va="bottom")
a.set_xticks([0, 1], ["upright", "lying"])
a.set_xlim(-0.6, 1.6)
a.set_ylim(0, 0.7)
a.set_ylabel("final XY error (mm)")
a.set_title("Val split, 50 positions per pose", fontsize=10, loc="left")
a.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

fig.tight_layout()
fig.savefig(D / "calib/calib_v2.png", dpi=130)
print(D / "calib/calib_v2.png")
