"""Figure for A-1: lower-face centre error, height and contacts through the release."""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2, C3, INK, MUTED = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#8a8a8a"
root = Path(sys.argv[1] if len(sys.argv) > 1 else "build/review/a1")
summ = json.loads((root / "summary.json").read_text())
fig, axes = plt.subplots(3, len(summ), figsize=(4.2 * len(summ), 7.6), sharex="col", sharey="row")
for j, s in enumerate(summ):
    rows = list(csv.DictReader(open(root / f"{s['pose']}_{s['seed']}.csv")))
    t = [float(r["t"]) for r in rows]
    g = lambda k: [float(r[k]) for r in rows]
    a = axes[0, j]
    a.plot(t, g("err"), color=C1, lw=2, label="|XY error|")
    a.plot(t, g("err_d"), color=C2, lw=1.5, label="along d")
    a.plot(t, g("err_p"), color=C3, lw=1.5, label="across d")
    a.axhline(0.5, color=MUTED, lw=1, ls="--"); a.axhline(-0.5, color=MUTED, lw=1, ls="--")
    a.set_title(f"lying seed {s['seed']}  final {s['final_err']:.4f} mm", fontsize=10, color=INK)
    axes[1, j].plot(t, g("tip_z"), color=C1, lw=2)
    axes[1, j].axhline(0, color=MUTED, lw=1, ls="--")
    b = axes[2, j]
    b.plot(t, g("wall_force"), color=C1, lw=1.5, label="pin-wall normal force")
    b2 = b.twinx() if False else None
    pads = [int(r["pad_l"]) + int(r["pad_r"]) for r in rows]
    b.step(t, pads, color=C2, lw=1.5, where="post", label="pads in contact (0-2)")
    for k, ls in (("before_open", ":"), ("last_pad_contact", "-.")):
        for ax in axes[:, j]:
            ax.axvline(s["points"][k]["t"], color=INK, lw=0.8, ls=ls)
    axes[2, j].set_xlabel("time (s)")
for ax in axes.ravel():
    ax.grid(color="#e6e6e6", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("lower-face centre error (mm)")
axes[1, 0].set_ylabel("lower-face height (mm)")
axes[2, 0].set_ylabel("force (N) / pad count")
axes[0, -1].legend(fontsize=8, frameon=True, framealpha=0.9, edgecolor="none", loc="center right")
axes[2, 0].legend(fontsize=8, frameon=False, loc="upper right")
fig.text(0.5, 0.005, "dotted: gripper opening starts   dash-dot: last pad contact   dashed: ±0.5 mm limit / floor",
         ha="center", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(root / "a1_release.png", dpi=130)
print(root / "a1_release.png")
