"""Fit visual behavior cloning from successful HDF5 episodes on CPU or CUDA."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from pih.learning.augmentation import augment_rgb
from pih.learning.dataset import CHUNK, ROOT
from pih.sim.peg_task import CONTROL_HZ, RADIUS
from pih.learning.policy import BC, pool


def read(path, rng=None):
    with h5py.File(path, "r") as f:
        if (f.attrs["chunk"], f.attrs["hz"], f.attrs["radius"], f.attrs["camera"]) != (
            CHUNK,
            CONTROL_HZ,
            RADIUS,
            "policy",
        ):
            raise ValueError(f"Incompatible experiment: {path}")
        actions = f["action"][:]
        ticks = np.arange(0, len(actions), CHUNK)
        np.testing.assert_array_equal(f["rgb_tick"][:], ticks)
        np.testing.assert_allclose(f["time"][:], np.arange(len(actions)) / CONTROL_HZ)
        rgb = f["rgb"][:]
        if rng is None:
            images = np.stack([pool(frame) for frame in rgb])
        else:
            # Cache compact pooled features, never the full augmented dataset.
            images = np.stack(
                [
                    np.stack([pool(frame) for frame in augment_rgb(rgb, rng)])
                    for _ in range(4)
                ],
                axis=1,
            )
        q = f["qpos"][:][ticks]
        if (
            len(images) != len(ticks)
            or not np.isfinite(q).all()
            or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid episode: {path}")
        return int(f.attrs["seed"]), images, q, actions


def episodes(paths, rng, parallel):
    if not parallel:
        for path in paths:
            yield read(path, rng)
        return
    # Keep draws deterministic regardless of worker scheduling.
    with ThreadPoolExecutor(max_workers=2) as pool:
        yield from pool.map(read, paths, rng.spawn(len(paths)))


def load_demos(paths, rng=None, parallel=False):
    demos = {}
    seeds = set()
    for index, (seed, image, q, a) in enumerate(
        episodes(sorted(paths), rng, parallel), 1
    ):
        if index % 50 == 0:
            print("Reading episode", index, flush=True)
        seeds.add(seed)
        demos.setdefault(len(a), []).append((image, q, a))
    if not demos or min(map(len, demos.values())) < 2:
        raise ValueError("Collect at least two successes per trajectory length")
    return demos, seeds


def make_batches(demos, lengths, device, net=None):
    if sorted(demos) != lengths:
        raise ValueError("Validation trajectory lengths must match training")
    batches = []
    for r, n in enumerate(lengths):
        imgs, q, y = [
            torch.tensor(np.stack(v), device=device, dtype=torch.float32).transpose(
                0, 1
            )
            for v in zip(*demos[n])
        ]
        b = len(imgs)
        # Pad only the last block. The loss below ignores padded ticks.
        y = (
            F.pad(y, (0, 0, 0, 0, 0, b * CHUNK - n))
            .reshape(b, CHUNK, len(demos[n]), 7)
            .transpose(1, 2)
        )
        if net is not None:
            net.joint_mean[r, :b] = q.mean(1)
            net.offset[r, :b] = y.mean(1)
            net.scale[r, :b] = y.std(1).clamp_min(0.0001)
        batches.append((imgs, q, y))
        print(f"{len(demos[n])} episodes x {n} ticks", flush=True)
    return batches


def objective(
    net, batches, lengths, device, fk=None, tcp_weight=0.0, rotation_weight=0.0
):
    loss = 0
    for r, (imgs, q, y) in enumerate(batches):
        if net.training:
            _, count, variants = imgs.shape[:3]
            choice = torch.randint(variants, (count,), device=device)
            imgs = imgs[:, torch.arange(count, device=device), choice]
        sl = slice(0, len(imgs))
        pred = net(imgs, q, r, sl)
        if fk is not None:
            tcp = fk.grasp_mm(pred, lengths[r])
            target = fk.grasp_mm(y, lengths[r])
            loss = loss + tcp_weight * F.smooth_l1_loss(tcp, target, beta=0.5)
            if rotation_weight:
                loss = (
                    loss + rotation_weight * fk.grasp_angle(pred, y, lengths[r]).mean()
                )
        errors = (pred - y) / net.scale[r, sl, None]
        valid = errors.transpose(1, 2).flatten(0, 1)[: lengths[r]]
        logits = net.gate(net.encoder(imgs[0]))
        labels = torch.full((len(logits),), r, device=device, dtype=torch.long)
        loss = loss + valid.square().mean() + F.cross_entropy(logits, labels)
    return loss


def fit(paths, epochs, device, validation=None, tcp_weight=0.0, rotation_weight=0.0):
    paths = sorted(paths)
    fk = None
    if tcp_weight or rotation_weight:
        from pih.sim.peg_task import build_task
        from legacy.tcp import PinchFK

        fk = PinchFK(build_task()).to(device=device, dtype=torch.float32)
    demos, seeds = load_demos(
        paths, np.random.default_rng(42), parallel=len(paths) >= 400
    )
    lengths = sorted(demos)
    net = BC(lengths).to(device)
    batches = make_batches(demos, lengths, device, net)
    history = []
    best = float("inf")
    if validation is not None:
        val, val_seeds = load_demos(validation)
        if seeds & val_seeds:
            raise ValueError("Training and validation seeds overlap")
        held = make_batches(val, lengths, device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = objective(net, batches, lengths, device, fk, tcp_weight, rotation_weight)
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        if validation is not None:
            net.eval()
            with torch.no_grad():
                score = objective(
                    net, held, lengths, device, fk, tcp_weight, rotation_weight
                ).item()
            if not np.isfinite(score):
                raise RuntimeError("Non-finite validation loss")
            history.append((epoch, loss.item(), score))
            if score < best:
                best = score
                best_epoch = epoch
                state = deepcopy(net.state_dict())
        if epoch % 100 == 0 or epoch in (1, epochs):
            print(
                f"{epoch=} train={loss.item():.6f} best_val={best if history else None}",
                flush=True,
            )
    return {
        "state": state if history else net.state_dict(),
        "epoch": best_epoch if history else epochs,
        "tcp_weight": tcp_weight,
        "rotation_weight": rotation_weight,
        "history": history,
        "lengths": lengths,
        "train_seeds": sorted(seeds),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "train")
    p.add_argument(
        "--validation", type=Path, help="Expanded validation directory alongside train"
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument(
        "--tcp-weight",
        type=float,
        default=0.0,
        help="Grasp TCP Smooth L1 weight per mm",
    )
    p.add_argument(
        "--rotation-weight",
        type=float,
        default=0.0,
        help="Mean grasp orientation error weight per radian",
    )
    a = p.parse_args()
    if not np.isfinite(a.rotation_weight) or a.rotation_weight < 0:
        p.error("Invalid rotation weight")
    if a.tcp_weight < 0 or not np.isfinite(a.tcp_weight):
        p.error("Invalid TCP weight")
    if a.out is None:
        a.out = ROOT / ("bc_pose.pt" if a.rotation_weight else "bc.pt")
    if a.epochs < 1:
        p.error("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    validation = None
    if a.validation:
        from legacy.check_split import verify

        root = a.data.resolve().parent
        if a.data.resolve() != root / "train" or a.validation.resolve() != root / "val":
            p.error("Use sibling train and val directories")
        verify(root, True)
        validation = a.validation.glob("*.h5")
    model = fit(
        a.data.glob("*.h5"),
        a.epochs,
        a.device,
        validation,
        a.tcp_weight,
        a.rotation_weight,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    history = model.pop("history")
    if history:
        with a.out.with_suffix(".loss.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["epoch", "train_loss", "validation_loss"])
            writer.writerows(history)
        print("Selected epoch", model["epoch"])
    torch.save(model, a.out)
    print(a.out)
