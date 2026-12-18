"""Train compact ACT on the verified paired dataset, with no test rollouts."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pih.learning.act import ACT
from legacy.check_split import verify
from pih.learning.dataset import CHUNK
from legacy.double_dataset import DOUBLE
from pih.sim.peg_task import build_task
from legacy.tcp import PinchFK
from legacy.train import load_demos, make_batches


def objective(
    net, batches, batch_size=None, *, fk=None, tcp_weight=0.0, rotation_weight=0.0
):
    loss = 0
    for r, (imgs, q, y) in enumerate(batches):
        t, b = q.shape[:2]
        if net.training:
            ids = torch.randperm(b, device=q.device)[:batch_size]
            variant = torch.randint(imgs.size(2), (len(ids),), device=q.device)
            imgs, q, y = imgs[:, ids, variant], q[:, ids], y[:, ids]
            b = len(ids)
        block = slice(0, t)
        ticks = torch.arange(t * CHUNK, device=q.device).reshape(t, 1, CHUNK)
        valid = (ticks < net.lengths[r]).expand(-1, b, -1)
        target = (y - net.offset[r, block, None]) / net.scale[r, block, None]
        pred, kl = net.decode(
            imgs, q, r, block, target if net.training else None, valid
        )
        if tcp_weight or rotation_weight:
            # Decode normalized residuals to absolute joint targets before FK.
            commands = net.offset[r, block, None] + pred * net.scale[r, block, None]
            loss = loss + tcp_weight * F.smooth_l1_loss(
                fk.grasp_mm(commands, net.lengths[r]),
                fk.grasp_mm(y, net.lengths[r]),
                beta=0.5,
            )
            if rotation_weight:
                loss = (
                    loss
                    + rotation_weight
                    * fk.grasp_angle(commands, y, net.lengths[r]).mean()
                )
        logits = net.gate(net.encoder(imgs[0]))
        labels = torch.full((b,), r, device=q.device, dtype=torch.long)
        loss = (
            loss
            + (pred - target).abs()[valid].mean()
            + 0.1 * kl
            + F.cross_entropy(logits, labels)
        )
    return loss


def fit(
    train, val, steps, batch_size, device, out, tcp_weight=0.0, rotation_weight=0.0
):
    fk = (
        PinchFK(build_task()).to(device=device, dtype=torch.float32)
        if tcp_weight or rotation_weight
        else None
    )
    demos, seeds = train
    held, held_seeds = val
    if seeds & held_seeds:
        raise ValueError("Overlapping train and validation seeds")
    lengths = sorted(demos)
    net = ACT(lengths).to(device)
    batches = make_batches(demos, lengths, device, net)
    validation = make_batches(held, lengths, device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    best = float("inf")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".loss.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["step", "train_loss", "validation_loss"])
        for step in range(1, steps + 1):
            net.train()
            opt.zero_grad()
            loss = objective(
                net,
                batches,
                batch_size,
                fk=fk,
                tcp_weight=tcp_weight,
                rotation_weight=rotation_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            if step in (1, steps) or step % 25 == 0:
                net.eval()
                with torch.inference_mode():
                    score = objective(
                        net,
                        validation,
                        fk=fk,
                        tcp_weight=tcp_weight,
                        rotation_weight=rotation_weight,
                    ).item()
                if not np.isfinite(score):
                    raise ValueError("Non-finite validation loss")
                writer.writerow([step, loss.item(), score])
                f.flush()
                if score < best:
                    best = score
                    checkpoint = {
                        "model": "act",
                        "state": deepcopy(net.state_dict()),
                        "lengths": lengths,
                        "train_seeds": sorted(seeds),
                        "step": step,
                        "tcp_weight": tcp_weight,
                        "rotation_weight": rotation_weight,
                    }
                    torch.save(checkpoint, out)
                print(
                    step,
                    loss.item(),
                    score,
                    "best step",
                    checkpoint["step"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DOUBLE)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument(
        "--batch", type=int, default=16, help="Episodes per trajectory length"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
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
    args = p.parse_args()
    if not np.isfinite(args.rotation_weight) or args.rotation_weight < 0:
        p.error("Invalid rotation weight")
    if not np.isfinite(args.tcp_weight) or args.tcp_weight < 0:
        p.error("Invalid TCP weight")
    if args.out is None:
        args.out = args.root / (
            "act_pose.pt"
            if args.rotation_weight
            else "act_tcp.pt"
            if args.tcp_weight
            else "act.pt"
        )
    if min(args.steps, args.batch) < 1:
        p.error("Positive steps and batch size required")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    verify(args.root, True)
    train = load_demos(
        (args.root / "train").glob("*.h5"), np.random.default_rng(42), parallel=True
    )
    val = load_demos((args.root / "val").glob("*.h5"))
    fit(
        train,
        val,
        args.steps,
        args.batch,
        args.device,
        args.out,
        args.tcp_weight,
        args.rotation_weight,
    )
