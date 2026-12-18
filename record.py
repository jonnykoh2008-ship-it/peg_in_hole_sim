"""Side-by-side overview and closeup of a MuJoCo test trajectory."""

import subprocess

import mujoco as mj


def record(model, run, path, closeup):
    overview, detail = mj.MjvCamera(), mj.MjvCamera()
    for cam, target, distance, azimuth, elevation in [
        (overview, [0.59, 0.14, 0.34], 1.42, 109, -24),
        (detail, *closeup),
    ]:
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = target
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        mj.Renderer(model, 720, 1280) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc,
    ):

        def frame(data):
            renderer.update_scene(data, camera=overview)
            pixels = renderer.render()
            renderer.update_scene(data, camera=detail)
            pixels[26:694, 838:1262] = (158, 179, 192)
            pixels[28:692, 840:1260] = renderer.render()[28:692, 430:850]
            proc.stdin.write(pixels.tobytes())

        result = run(model, frame)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    print(path)
    return result
