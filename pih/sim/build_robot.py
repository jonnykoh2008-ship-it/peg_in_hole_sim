"""Build a self-contained MJCF directory from pinned upstream sources."""

import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj

OUT = Path(__file__).resolve().parents[2] / "build" / "robot"
ARM = (
    "https://raw.githubusercontent.com/DoosanRobotics/doosan-robot2/"
    "8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2"
)
HAND = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/"
    "c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85"
)


def fetch(url, dest):
    if dest.is_file() and dest.stat().st_size:
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            if not data or data.startswith(b"version https://git-lfs"):
                raise ValueError(f"Missing asset at {url}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return dest
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not fetch {url}") from exc
            time.sleep(1 + attempt)


def convert_arm(urdf):
    # The official STL counterparts use the same link frames and mm units.
    # Keep the URDF collision elements (also rendered) and inertial tensors.
    compiler = ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler")
    compiler.set("meshdir", "assets")
    for mesh in urdf.findall(".//mesh"):
        mesh.set("filename", Path(mesh.get("filename")).with_suffix(".stl").name)
    source = OUT / "converted.urdf"
    ET.ElementTree(urdf).write(source, encoding="utf-8")
    arm_model = mj.MjModel.from_xml_path(str(source))
    dest = OUT / "arm.xml"
    mj.mj_saveLastXML(str(dest), arm_model)
    return ET.parse(dest).getroot()


def assemble(arm, hand):
    arm.set("model", "a0912_2f85")
    arm.find("compiler").set("meshdir", "assets")
    arm.find("compiler").set("autolimits", "true")
    arm.find("asset").extend(hand.find("asset"))
    for section in ("option", "default", "contact", "tendon", "equality"):
        arm.append(hand.find(section))
    arm.find("option").attrib.update(timestep="0.001", integrator="implicitfast")
    for geom in arm.findall(".//worldbody//geom"):
        name = geom.get("mesh")
        geom.set("name", name)
        accent = name.endswith(("_1", "_2"))
        geom.set("rgba", "0.10 0.36 0.58 1" if accent else "0.84 0.88 0.91 1")

    flange = arm.find(".//body[@name='link_6']")
    flange.append(hand.find("worldbody/body[@name='base_mount']"))
    for body in arm.findall(".//body"):
        body.set("gravcomp", "1")

    actuators = ET.SubElement(arm, "actuator")
    # Simulation gains; joint force limits are imported from the URDF.
    gains = [(5000, 280), (5000, 290), (3500, 170), (500, 16), (400, 13), (120, 3)]
    for i, (kp, kv) in enumerate(gains, 1):
        name = f"joint_{i}"
        joint = arm.find(f".//joint[@name='{name}']")
        ET.SubElement(
            actuators,
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=str(kv),
            ctrlrange=joint.get("range"),
        )
    actuators.extend(hand.find("actuator"))
    return arm


def main():
    urdf = ET.parse(fetch(f"{ARM}/urdf/a0912.urdf", OUT / "a0912.urdf")).getroot()
    hand = ET.parse(fetch(f"{HAND}/2f85.xml", OUT / "2f85.xml")).getroot()
    meshes = {
        Path(m.get("filename")).with_suffix(".stl").name
        for m in urdf.findall(".//mesh")
    }
    urls = {name: f"{ARM}/mujoco_models/a0912/assets/{name}" for name in meshes}
    for m in hand.findall("asset/mesh"):
        name = m.get("file")
        urls[name] = f"{HAND}/assets/{name}"
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, urls.values(), [OUT / "assets" / n for n in urls]))

    root = assemble(convert_arm(urdf), hand)
    ET.indent(root)
    path = OUT / "robot.xml"
    ET.ElementTree(root).write(path, encoding="utf-8")
    model = mj.MjModel.from_xml_path(str(path))
    print(f"{path} ({model.nmesh} meshes, {model.nu} actuators)")


if __name__ == "__main__":
    main()
