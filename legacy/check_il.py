"""Verify the saved dataset, behavior cloning checkpoint and held-out traces."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch

from pih.learning.dataset import CHUNK, MODES, ROOT, joints
from pih.sim.peg_task import Score, apply_action, build_task, reset
from pih.learning.policy import Controller, load
from legacy.train import read


def replay(model, path):
    with h5py.File(path, "r") as f:
        data = reset(model, int(f.attrs["seed"]), mode=f.attrs["mode"])
        score = Score()
        for i, cmd in enumerate(f["action"]):
            np.testing.assert_allclose(joints(data), f["qpos"][i], atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                data.joint("pin_joint").qpos, f["diagnostics/pin"][i], atol=1e-9, rtol=0
            )
            m = apply_action(model, data, score, cmd)
        assert score.outcome == "success" and m.seated and m.released
        print(path, "state replay OK")


def check_predictions(net, path):
    _, images, q, actions = read(path)
    route = net.lengths.index(len(actions))
    with torch.inference_mode(), h5py.File(path, "r") as file:
        # Offline batched outputs must match streaming predictions on the same observations.
        batch = net(
            torch.tensor(images[:, None]),
            torch.tensor(q[:, None], dtype=torch.float32),
            route,
            slice(0, len(q)),
        )
        controller = Controller(net)
        stream = np.concatenate(
            [
                controller.predict(im, state)
                for im, state in zip(file["rgb"], q, strict=True)
            ]
        )
        assert controller.route == route
        np.testing.assert_allclose(
            batch.reshape(-1, 7)[: len(actions)], stream, atol=2e-6
        )
        assert stream.shape == actions.shape
        assert len(images) == (len(actions) + CHUNK - 1) // CHUNK
        print(path, "checkpoint, route and last chunk OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if not __debug__:
        p.error("Run without -O")
    torch.set_num_threads(1)
    net, seeds = load(args.root / "bc.pt")
    model = build_task()
    train = args.root / "train"
    for mode in MODES:
        path = min(train.glob(mode + "_*.h5"))
        check_predictions(net, path)
        replay(model, path)
    with (args.root / "eval" / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert rows and not set(seeds).intersection(int(r["seed"]) for r in rows)
    assert len({(r["seed"], r["pose"]) for r in rows}) == len(rows)
    for seed in {r["seed"] for r in rows}:
        pair = [r for r in rows if r["seed"] == seed]
        assert {r["pose"] for r in pair} == set(MODES)
        assert len({(r["x_mm"], r["y_mm"]) for r in pair}) == 1
    for r in rows:
        with np.load(args.root / "eval" / r["trace"]) as f:
            assert np.isfinite(f["action"]).all()
            assert len(f["rgb"]) == (len(f["action"]) + CHUNK - 1) // CHUNK
    print("Held-out paired seeds and traces OK", len(rows))
