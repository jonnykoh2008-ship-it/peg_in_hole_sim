"""Creep traces (tip error vs time) from measure_v2_creep.py JSONL files."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"upright T0": "#257de0", "upright T1": "#00b894", "lying T0": "#f47230", "lying T1": "#f2a600"}
src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in open(src)]
groups = sorted({(r["pad"], r["solver"]) for r in rows})
fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.8), squeeze=False, sharey=True)
for ax, (pad, sol) in zip(axes[0], groups):
    for r in rows:
        if (r["pad"], r["solver"]) != (pad, sol):
            continue
        key = f"{r['mode']} {r['test']}" + (f" {r['load']:g} N" if r["test"] == "TL" else "")
        t, e = zip(*r["trace"])
        ax.plot(t, e, lw=2, color=COL.get(key, None), label=f"{key}  (peak {r['peak_tip_err_mm']:.2f} mm)")
    ax.axhline(0.1, color="#8a8a8a", ls="--", lw=1)
    ax.text(0.2, 0.115, "target 0.1 mm", fontsize=7, color="#8a8a8a")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 30)
    ax.set_title(f"{pad} · {sol}: in-hand tip error, 12 s static hold", fontsize=10)
    ax.set_xlabel("hold time (s)"); ax.grid(color="#e6e6e6", lw=0.6, which="both")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=7, frameon=False, loc="lower right")
axes[0, 0].set_ylabel("pin end displacement in pinch frame (mm, log)")
fig.tight_layout(); fig.savefig(out, dpi=125); print(out)
