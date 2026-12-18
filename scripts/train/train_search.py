"""Train PhaseBC or PhaseACT on search-expert demonstrations.

    python -m scripts.train.train_search --kind bc  --out build/search/bc.pt
    python -m scripts.train.train_search --kind act --out build/search/act.pt

The checkpoint with the lowest offline validation loss (100 held-out
demonstrations) is kept; closed-loop validation happens in evaluate_search.py.
"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from pih.learning.augmentation import augment_rgb
from pih.learning.policy import pool
from pih.learning.search_policy import CHUNK, OUT, absolute_target, build, loss_fn, proprio, symlog

AUG = 2  # augmented RGB variants per episode in addition to the original


def load_episode(path, seed):
    rng = np.random.default_rng(seed)
    with h5py.File(path) as f:
        rgb = f["rgb"][:]
        tick = f["rgb_tick"][:]
        qpos, pinch, wrench = f["qpos"][:], f["pinch"][:], f["wrench"][:]
        act = f["action"][:]
        phase, events = f["phase"][:], f["events"][:]
    variants = [rgb] + ([augment_rgb(rgb, rng) for _ in range(AUG)] if seed is not None else [])
    feats = np.stack([[pool(fr) for fr in v] for v in variants])  # (V, K, 3, 6)
    T = len(act)
    a_sym = symlog(act)
    full = np.concatenate([a_sym, np.stack([absolute_target(pinch[t], act[t]) for t in range(len(act))])], 1)
    frame = np.searchsorted(tick, np.arange(T), side="right") - 1
    clock = np.zeros(T, int)
    for t in range(1, T):
        clock[t] = clock[t - 1] + 1 if phase[t] == phase[t - 1] else 0
    prop = np.stack([proprio(qpos, pinch, wrench, a_sym, t, clock[t]) for t in range(T)])
    chunk = np.zeros((T, CHUNK, OUT))
    mask = np.zeros((T, CHUNK))
    cphase = np.zeros((T, CHUNK), np.int64)
    for t in range(T):
        n = min(CHUNK, T - t)
        chunk[t, :n] = full[t:t + n]
        chunk[t, n:] = full[-1]
        cphase[t, :n] = phase[t:t + n]
        cphase[t, n:] = phase[-1]
        mask[t, :n] = 1
    return dict(feats=feats.astype(np.float32), frame=frame, prop=prop.astype(np.float32),
                act=chunk.astype(np.float32), mask=mask.astype(np.float32), cphase=cphase,
                phase=phase.astype(np.int64), event=events.astype(np.float32))


def load(folder, augment):
    paths = sorted(Path(folder).glob("*.h5"))
    seeds = [i if augment else None for i in range(len(paths))]
    with ThreadPoolExecutor(2) as ex:
        eps = list(ex.map(load_episode, paths, seeds))
    return eps, paths


def stack(eps):
    """Flatten episodes to per-tick tensors; images indexed lazily."""
    out = {k: [] for k in ("prop", "act", "mask", "phase", "event", "ep", "frame", "cphase")}
    for i, e in enumerate(eps):
        T = len(e["phase"])
        for k in ("prop", "act", "mask", "phase", "event", "frame", "cphase"):
            out[k].append(e[k])
        out["ep"].append(np.full(T, i))
    out = {k: torch.as_tensor(np.concatenate(v)) for k, v in out.items()}
    V = eps[0]["feats"].shape[0]
    K = max(e["feats"].shape[1] for e in eps)
    feats = np.zeros((len(eps), V, K, 3, 6), np.float32)
    for i, e in enumerate(eps):
        feats[i, :, : e["feats"].shape[1]] = e["feats"]
    out["feats"] = torch.as_tensor(feats)
    return out


def batch(d, idx, train):
    ep, fr = d["ep"][idx], d["frame"][idx]
    v = torch.randint(d["feats"].shape[1], (len(idx),)) if train else torch.zeros(len(idx), dtype=torch.long)
    img0 = d["feats"][ep, v, 0]
    imgt = d["feats"][ep, v, fr]
    return (img0, imgt, d["prop"][idx], d["act"][idx], d["mask"][idx], d["phase"][idx],
            d["event"][idx], d["cphase"][idx])


def evaluate(net, d, bs=4096):
    net.eval()
    tot, n = 0.0, 0
    parts = {}
    with torch.no_grad():
        for s in range(0, len(d["phase"]), bs):
            idx = torch.arange(s, min(s + bs, len(d["phase"])))
            l, p = loss_fn(net, batch(d, idx, False))
            tot += l.item() * len(idx)
            n += len(idx)
            for k, v in p.items():
                parts[k] = parts.get(k, 0) + v * len(idx)
    net.train()
    return tot / n, {k: v / n for k, v in parts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("bc", "act"), required=True)
    ap.add_argument("--train", default="build/search/train")
    ap.add_argument("--val", default="build/search/val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--contact-weight", type=float, default=3.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    t0 = time.time()
    tr_eps, tr_paths = load(a.train, True)
    va_eps, va_paths = load(a.val, False)
    tr, va = stack(tr_eps), stack(va_eps)
    print(f"loaded {len(tr_paths)} train / {len(va_paths)} val episodes, "
          f"{len(tr['phase'])} / {len(va['phase'])} ticks in {time.time() - t0:.0f}s", flush=True)
    net = build(a.kind)
    net.norm.fit(tr["prop"].numpy())
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr["phase"]) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    best, log = float("inf"), []
    import functools
    lf = functools.partial(loss_fn, contact_weight=a.contact_weight)
    for epoch in range(1, a.epochs + 1):
        perm = torch.randperm(len(tr["phase"]))
        run = 0.0
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            idx = perm[s:s + a.batch]
            loss, _ = lf(net, batch(tr, idx, True))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        vl, parts = evaluate(net, va)
        n = len(perm) // a.batch
        log.append(dict(epoch=epoch, train=run / n, val=vl, **{f"val_{k}": v for k, v in parts.items()}))
        flag = ""
        if vl < best:
            best = vl
            torch.save({"kind": a.kind, "state": net.state_dict(), "epoch": epoch, "val": vl,
                        "train_files": [p.name for p in tr_paths], "seed": a.seed,
                        "contact_weight": a.contact_weight}, a.out)
            flag = " *"
        print(f"epoch {epoch:3d} train {run / n:.4f} val {vl:.4f} "
              + " ".join(f"{k}={v:.4f}" for k, v in parts.items())
              + f" ({time.time() - t0:.0f}s){flag}", flush=True)
    with open(Path(a.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log[0])
        w.writeheader()
        w.writerows(log)
    print(f"best val {best:.4f} -> {a.out}")


if __name__ == "__main__":
    main()
