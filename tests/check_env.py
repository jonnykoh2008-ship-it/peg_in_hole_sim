"""Run with python -m tests.check_env or MUJOCO_GL=egl python -m tests.check_env."""
import tempfile

import h5py
import mujoco
import numpy as np
import scipy

print(f"MuJoCo {mujoco.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__}, h5py {h5py.__version__}")
model = mujoco.MjModel.from_xml_string("""
<mujoco>
  <worldbody>
    <light pos="0 0 1"/>
    <camera name="top" pos="0 0 0.5"/>
    <geom type="plane" size="1 1 .01" rgba=".2 .2 .2 1"/>
    <body pos="0 0 .10">
      <freejoint/>
      <geom type="cylinder" size=".015 .04" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
""")
data = mujoco.MjData(model)
mujoco.mj_step(model, data, nstep=500)
assert abs(data.qpos[2] - .04) < .001, data.qpos
print("Physics OK", flush=True)
with mujoco.Renderer(model, height=128, width=128) as renderer:
    renderer.update_scene(data, camera="top")
    rgb = renderer.render()
assert rgb[64, 64, 0] > rgb[64, 64, 1], "Cylinder not visible"
with tempfile.TemporaryFile() as file:
    with h5py.File(file, "w") as dataset:
        dataset["rgb"] = rgb
    with h5py.File(file, "r") as dataset:
        np.testing.assert_array_equal(dataset["rgb"][:], rgb)
print("RGB + HDF5 OK")
