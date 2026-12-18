"""Stage 2 summary: creep peak per combination (T0 unloaded, TL 4 N) and load linearity."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
root = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/results/review/v2")
rows = [json.loads(l) for l in open(root / "matrix.jsonl")]
lin = json.load(open(root / "linearity.json"))
combos = ["P0 C0", "P0 C3", "P2 C0", "P2 C3"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
for j, mode in enumerate(("upright", "lying")):
    a = ax[j]
    x = np.arange(len(combos))
    for k, (key, col, lab) in enumerate((("creep_T0", "#257de0", "unloaded (T0)"), ("creep_TL", "#f47230", "4 N into the hand (TL)"))):
        vals = [next(r for r in rows if f"{r['pad']} {r['solver']}" == c and r["mode"] == mode)[key]["peak_tip_err_mm"] for c in combos]
        bars = a.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=lab)
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.3g}", ha="center", fontsize=7, color="#1f1f1f")
    a.axhline(0.1, color="#8a8a8a", ls="--", lw=1); a.text(-0.45, 0.115, "target 0.1 mm", fontsize=7, color="#8a8a8a")
    a.set_yscale("log"); a.set_ylim(0.01, 100); a.set_xticks(x, combos)
    a.set_title(f"{mode}: peak in-hand tip error over 12 s", fontsize=10)
    a.set_ylabel("mm (log)"); a.legend(fontsize=8, frameon=False, loc="upper right")
a = ax[2]
for mode, col in (("upright", "#257de0"), ("lying", "#f47230")):
    L = [r for r in lin if r["mode"] == mode]
    a.plot([r["load"] for r in L], [r["peak"] for r in L], "o-", color=col, lw=2, label=f"{mode} peak")
    a.plot([r["load"] for r in L], [r["d_2p4_12"] for r in L], "o--", color=col, lw=1.2, ms=3, label=f"{mode} 2.4-12 s increment")
a.axhline(0.1, color="#8a8a8a", ls="--", lw=1)
a.set_ylim(0, 0.12); a.set_xlabel("external load pushing the pin end into the hand (N)"); a.set_ylabel("mm")
a.set_title("P2 C3: creep vs load", fontsize=10); a.legend(fontsize=8, frameon=False)
for a in ax:
    a.grid(color="#e6e6e6", lw=0.6, axis="y"); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(root / "matrix.png", dpi=125); print(root / "matrix.png")
