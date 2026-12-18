"""T2 / T5 figure: pad friction use through the episode and S0 in-hand spread.

    python -m scripts.measure.v2.plot_v2_t2t5
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("docs/results/review/v2/t2t5")
PADS = {"P0": "#8a8a8a", "P2": "#257de0", "P3": "#f47230"}
CPS = ("grasp_closed", "transfer_end", "S1_start", "before_open")
LBL = ("grasp\nclosed", "transfer\nend", "S1\nstart", "before\nopen")
data = {p: json.load(open(D / f"{p}C3.json"))["rows"] for p in PADS}

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 0.7]))
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e6e6e6", lw=0.8)
    a.set_axisbelow(True)
for a, pose in zip(ax[:2], ("lying", "upright")):
    x = np.arange(len(CPS))
    for k, (pad, col) in enumerate(PADS.items()):
        r = [y for y in data[pad] if y["pose"] == pose]
        mean, mx = [], []
        for cp in CPS:
            v = [y["shear"][cp][s]["use_pad"] for y in r if cp in y["shear"] for s in ("left_pad", "right_pad")]
            mean.append(np.mean(v)); mx.append(np.max(v))
        xs = x + (k - 1) * 0.26
        a.bar(xs, mean, 0.24, color=col, label=f"{pad} (bar mean, tick max)")
        a.scatter(xs, mx, marker="_", s=120, color="#1f1f1f", lw=1.6, zorder=3)
    a.axhline(1.0, color="#8a8a8a", ls="--", lw=1)
    a.text(3.45, 1.01, "pad slides", fontsize=7, color="#8a8a8a", ha="right", va="bottom")
    a.set_xticks(x, LBL, fontsize=8)
    a.set_ylim(0, 1.12)
    a.set_ylabel("pad friction use |ΣT| / Σ(μN)")
    a.set_title(f"T2 residual shear, {pose} (C3, 20 runs)", fontsize=10, loc="left")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)

a = ax[2]
x = np.arange(2)
for k, (pad, col) in enumerate(PADS.items()):
    vals = []
    for pose in ("upright", "lying"):
        ts = np.array([y["s0"]["tip_shift_mm"] for y in data[pad] if y["pose"] == pose and y["s0"]])
        vals.append(float(np.sqrt((np.linalg.norm(ts - ts.mean(0), axis=1) ** 2).mean())))
    b = a.bar(x + (k - 1) * 0.26, vals, 0.24, color=col)
    for bb, v in zip(b, vals):
        a.text(bb.get_x() + bb.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7, color="#1f1f1f", rotation=90 if v < 0.15 else 0, va="bottom")
a.axhline(0.1, color="#8a8a8a", ls="--", lw=1)
a.text(1.45, 0.11, "criterion 0.1 mm", fontsize=7, color="#8a8a8a", ha="right", va="bottom")
a.set_xticks(x, ["upright", "lying"])
a.set_ylabel("S0 in-hand tip spread, rms (mm)")
a.set_title("T5 S0 spread", fontsize=10, loc="left")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(D / "t2t5.png", dpi=130)
print(D / "t2t5.png")
