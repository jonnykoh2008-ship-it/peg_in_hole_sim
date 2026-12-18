"""Heatmaps for A-2: geometric / dynamic / controller capture and the S1 cue."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

YES, NO, C2, NONE, INK, MUTED = "#257de0", "#e9ecef", "#f47230", "#9aa0a6", "#1f1f1f", "#8a8a8a"
root = Path(sys.argv[1] if len(sys.argv) > 1 else "build/review/a2")
poses = [p for p in ("upright", "lying") if (root / f"{p}.csv").exists()]
fig, axes = plt.subplots(len(poses), 4, figsize=(15, 3.9 * len(poses)), squeeze=False)
for i, pose in enumerate(poses):
    rows = list(csv.DictReader(open(root / f"{pose}.csv")))
    ed = sorted({float(r["e_d"]) for r in rows})
    ep = sorted({float(r["e_p"]) for r in rows})
    grid = lambda f: np.array([[f(next(r for r in rows if float(r["e_d"]) == d and float(r["e_p"]) == p))
                                for d in ed] for p in ep], float)
    geo = grid(lambda r: float(r["L_r_start"]) < 15.5)
    dyn = grid(lambda r: float(r["min_L_depth_s12"]) >= 1.0)
    ctl = grid(lambda r: r["outcome"] == "success")
    cue = grid(lambda r: {"position": 0, "force": 1, "none": 2}.get(r["cue"], 2))
    L0 = float(next(r for r in rows if float(r["e_d"]) == 0 and float(r["e_p"]) == 0)["L_r_start"])
    ext = [ed[0] - 0.25, ed[-1] + 0.25, ep[0] - 0.25, ep[-1] + 0.25]
    D, P = np.meshgrid(np.linspace(ext[0], ext[1], 200), np.linspace(ext[2], ext[3], 200))
    # Rigid: L sits L0 from the axis on the -d side; e_d > 0 moves it inward.
    rigid = np.hypot(L0 - D, P)
    titles = ("geometric: L over the bore at S1 start", "dynamic: L ≥ 1 mm below the rim (S1/S2)",
              "controller: episode success", "S1 cue")
    for j, (m, title) in enumerate(zip((geo, dyn, ctl, cue), titles)):
        ax = axes[i, j]
        if j < 3:
            ax.imshow(m, origin="lower", extent=ext, cmap=ListedColormap([NO, YES]), vmin=0, vmax=1,
                      aspect="auto", interpolation="nearest")
            ax.set_title(f"{pose} — {title}\n{int(m.sum())}/{m.size} points", fontsize=9, color=INK)
        else:
            ax.imshow(m, origin="lower", extent=ext, cmap=ListedColormap([YES, C2, NONE]), vmin=0, vmax=2,
                      aspect="auto", interpolation="nearest")
            ax.set_title(f"{pose} — {title}", fontsize=9, color=INK)
        ax.contour(D, P, rigid, levels=[15.5], colors=INK, linewidths=1, linestyles="--")
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlabel("pin error along d, e_d (mm)  [+ moves L toward the axis]", fontsize=8)
        if j == 0:
            ax.set_ylabel("pin error across d, e_p (mm)", fontsize=8)
        ax.tick_params(labelsize=8)
handles = [Patch(color=YES, label="yes / position cue"), Patch(color=C2, label="force cue"),
           Patch(color=NONE, label="no cue (S1 missed)"), Patch(color=NO, label="no"),
           plt.Line2D([], [], color=INK, ls="--", label="rigid: L inside 15.5 mm")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(root / "a2_capture.png", dpi=120)
print(root / "a2_capture.png")
