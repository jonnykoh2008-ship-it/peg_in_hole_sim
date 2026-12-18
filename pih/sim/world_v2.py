"""World v2 contact-model variants. Geometry, friction, FR-02 and the 12 s limit
are unchanged; only the solver settings and the pad collision boxes vary.

Pads
  P0  as built: per finger two boxes along the finger length (pad1 mu 0.7,
      pad2 mu 0.6), each 22 mm wide across the finger (local x).
  P2  every box split in two across its width (local x, the pin axis in the
      side grasp): same outer size, surface height, zero mass, friction and
      contact parameters; no overlap, no gap. The halves keep the original
      names on the side that keeps both fingers' named boxes facing each
      other (gap_mm relies on left_pad1/right_pad1).
  P3  as P2 but in three (only if needed).
Solvers (model.opt)
  C0  as built: elliptic cone, impratio 10, noslip 0   (== C2b)
  C2a elliptic, impratio 1
  C2b elliptic, impratio 10
  C3  C2b + noslip_iterations 20
  C1  C0 + noslip_iterations 20 with impratio 1
"""

import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj

from pih.sim.build_robot import OUT
from pih.sim.peg_task import build_task

SOLVERS = {
    "C0": dict(cone=mj.mjtCone.mjCONE_ELLIPTIC, impratio=10.0, noslip=0),
    "C2a": dict(cone=mj.mjtCone.mjCONE_ELLIPTIC, impratio=1.0, noslip=0),
    "C2b": dict(cone=mj.mjtCone.mjCONE_ELLIPTIC, impratio=10.0, noslip=0),
    "C3": dict(cone=mj.mjtCone.mjCONE_ELLIPTIC, impratio=10.0, noslip=20),
    "C1": dict(cone=mj.mjtCone.mjCONE_ELLIPTIC, impratio=1.0, noslip=20),
}
PAD_DEFAULTS = {"pad_box1": ("0 -0.0026 0.028125", 0.011), "pad_box2": ("0 -0.0026 0.009375", 0.011)}


def _split(pieces):
    base = build_task()  # writes task.xml
    if pieces == 1:
        return base
    tree = ET.parse(OUT / "task.xml")
    root = tree.getroot()
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            cls = g.get("class")
            if cls not in PAD_DEFAULTS:
                continue
            pos, half = PAD_DEFAULTS[cls]
            x0, y, z = (float(v) for v in pos.split())
            w = half / pieces
            centres = [x0 - half + w * (2 * k + 1) for k in range(pieces)]
            # Left and right fingers are mounted 180 deg apart about the
            # approach axis; keep the named piece on mirrored local x.
            if body.get("name") == "right_pad":
                centres = centres[::-1]
            idx = list(body).index(g)
            body.remove(g)
            name = g.get("name")
            for k, cx in enumerate(centres):
                ng = ET.Element("geom", {"class": cls, "name": name if k == 0 else f"{name}_{k}",
                                         "pos": f"{cx:.6g} {y:.6g} {z:.6g}", "size": f"{w:.6g} 0.004 0.009375"})
                for key in ("condim",):
                    if g.get(key):
                        ng.set(key, g.get(key))
                body.insert(idx + k, ng)
    path = OUT / f"task_P{pieces}.xml"
    tree.write(path, encoding="utf-8")
    return mj.MjModel.from_xml_path(str(path))


@lru_cache(maxsize=None)
def _cached(pad):
    # build_task() and the split both write files under build/robot; parallel
    # workers must not read a file another worker is still writing.
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ".world_v2.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return _split({"P0": 1, "P2": 2, "P3": 3}[pad])
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def build(pad="P0", solver="C0"):
    """A fresh MjModel for the variant (copied, so option edits do not leak)."""
    model = copy_model(_cached(pad))
    s = SOLVERS[solver]
    model.opt.cone = s["cone"]
    model.opt.impratio = s["impratio"]
    model.opt.noslip_iterations = s["noslip"]
    return model


def copy_model(m):
    import copy

    return copy.deepcopy(m)
