"""Figures for A-3: penetration-force, lead-force (effective stiffness), slip onset."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2, C3, INK, MUTED = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#8a8a8a"
root = Path(sys.argv[1] if len(sys.argv) > 1 else "build/review/a3")
rows = list(csv.DictReader(open(root / "sweeps.csv")))
num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")
sel = lambda pose, test: [r for r in rows if r["pose"] == pose and r["test"] == test and not r.get("note")]
fig, ax = plt.subplots(2, 4, figsize=(16, 7.2))
for i, pose in enumerate(("upright", "lying")):
    fl = sel(pose, "floor")
    a = ax[i, 0]
    a.plot([num(r, "floor_pen") for r in fl], [num(r, "floor_f") for r in fl], "o-", color=C1, ms=4, lw=2, label="floor")
    for test, c in (("wall_d", C2), ("wall_p", C3)):
        w = sel(pose, test)
        a.plot([num(r, "wall_pen") for r in w], [num(r, "wall_f") for r in w], "o-", color=c, ms=4, lw=2,
               label="wall (push along d)" if test == "wall_d" else "wall (push across d)")
    a.set_xlabel("penetration (mm)"); a.set_ylabel("contact normal force (N)"); a.set_ylim(0, 22)
    a.set_title(f"{pose}: contact penetration vs force", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    a = ax[i, 1]
    a.plot([num(r, "lead_mm") for r in fl], [num(r, "est_fz") for r in fl], "o-", color=C1, ms=4, lw=2, label="vertical: estimated Fz")
    a.plot([num(r, "lead_mm") for r in fl], [num(r, "floor_f") for r in fl], "o--", color=C1, ms=3, lw=1.2, label="vertical: true floor force")
    for test, c, lab in (("wall_d", C2, "along d"), ("wall_p", C3, "across d")):
        w = sel(pose, test)
        a.plot([num(r, "lead_mm") for r in w], [num(r, "est_lat") for r in w], "o-", color=c, ms=4, lw=2, label=f"lateral {lab}: estimated")
    a.axvline(0.9, color=MUTED, ls=":", lw=1); a.text(0.92, 1, "S3a 0.9 mm", fontsize=7, color=MUTED)
    a.set_xlabel("target lead over measured pose (mm)"); a.set_ylabel("force (N)"); a.set_ylim(0, 22)
    a.set_title(f"{pose}: lead vs force (effective stiffness)", fontsize=10); a.legend(fontsize=7, frameon=False)
    a = ax[i, 2]
    a.plot([num(r, "lead_mm") for r in fl], [num(r, "slip_axial_mm") for r in fl], "o-", color=C1, ms=4, lw=2, label="vertical push")
    for test, c, lab in (("wall_d", C2, "lateral along d"), ("wall_p", C3, "lateral across d")):
        w = sel(pose, test)
        a.plot([num(r, "lead_mm") for r in w], [num(r, "slip_axial_mm") for r in w], "o-", color=c, ms=4, lw=2, label=lab)
    a.set_xlabel("target lead (mm)"); a.set_ylabel("in-hand displacement of pin tip (mm)"); a.set_ylim(0, 6)
    a.set_title(f"{pose}: in-hand slip", fontsize=10); a.legend(fontsize=8, frameon=False)
    a = ax[i, 3]
    for test, c, lab in (("moment_p", C1, "tilt toward d (S3b axis)"), ("moment_d", C2, "twist about d")):
        m = sel(pose, test)
        a.plot([num(r, "lead_deg") for r in m], [abs(num(r, "est_m")) for r in m], "o-", color=c, ms=4, lw=2, label=f"|est. moment|, {lab}")
        a.plot([num(r, "lead_deg") for r in m], [num(r, "slip_rot_deg") / 10 for r in m], "o--", color=c, ms=3, lw=1.2, label=f"in-hand rotation /10 (deg), {lab}")
    a.axhline(3.0, color=MUTED, ls=":", lw=1); a.text(0.05, 3.05, "S3b jam 3 N·m", fontsize=7, color=MUTED)
    a.set_xlabel("rotational lead (deg)"); a.set_ylabel("N·m  /  deg÷10"); a.set_ylim(0, 6)
    a.set_title(f"{pose}: moment about pinch vs slip", fontsize=10); a.legend(fontsize=7, frameon=False)
for a in ax.ravel():
    a.grid(color="#e6e6e6", lw=0.6); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(root / "a3_contact.png", dpi=115)
print(root / "a3_contact.png")
