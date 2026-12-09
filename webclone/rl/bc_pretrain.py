#!/usr/bin/env python3
"""Behavior-clone the 91.904 s expert into a 7-head Held+Pulse actor.

Input is the npz produced by bc_collect.py:
  obs     [N,152] float32
  states  [N,7]   uint8, each 0..3 in held_pulse.KEYS order

Output checkpoint can be evaluated with bc_race.py.  It is not loadable by
train.py's 5-head/13-logit PPO policy; a Held+Pulse PPO mode is a separate step.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import held_pulse

HEADS = [held_pulse.STATES] * len(held_pulse.KEYS)
N_LOGITS = sum(HEADS)


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 152, hidden: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, N_LOGITS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).view(-1, len(HEADS), held_pulse.STATES)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frame-stack", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--race-weight-scale", type=float, default=0.0,
                    help="exp(-scale*(race_s-min_race_s)) sample weight; 0 = equal weight")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load(args.data)
    obs = data["obs"].astype(np.float32)
    states = data["states"].astype(np.int64)
    if obs.shape[1] != 152 or states.shape[1] != len(held_pulse.KEYS):
        raise SystemExit(f"unexpected dataset shapes: obs={obs.shape} states={states.shape}")

    mean = obs.mean(axis=0)
    var = obs.var(axis=0)
    var = np.maximum(var, 1e-6)
    normalized = np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)
    n = len(obs)
    traj_id = data["traj_id"].astype(np.int64) if "traj_id" in data else None
    if args.frame_stack > 1:
        frames = np.zeros((n, args.frame_stack, 152), dtype=np.float32)
        groups = ([np.arange(n)] if traj_id is None
                  else [np.nonzero(traj_id == tid)[0] for tid in np.unique(traj_id)])
        for index in groups:
            local = normalized[index]
            count = len(index)
            for k in range(args.frame_stack):
                shift = min(args.frame_stack - 1 - k, count - 1)
                frames[index, k] = (np.concatenate([np.repeat(local[:1], shift, axis=0),
                                                    local[:count - shift]], axis=0)
                                    if shift else local)
        normalized = frames.reshape(n, args.frame_stack * 152)
    sample_w = np.ones(n, dtype=np.float32)
    if args.race_weight_scale > 0 and traj_id is not None and "traj_race_s" in data:
        races = data["traj_race_s"].astype(np.float32)
        min_race = float(races.min())
        sample_w = np.exp(-args.race_weight_scale * (races[traj_id] - min_race)).astype(np.float32)
        print(f"race weights min/mean/max {sample_w.min():.3f}/{sample_w.mean():.3f}/{sample_w.max():.3f}",
              flush=True)
    order = np.random.permutation(n)
    val_n = max(1, int(n * args.val_fraction))
    val_idx, train_idx = order[:val_n], order[val_n:]
    train_x = torch.from_numpy(normalized[train_idx])
    train_y = torch.from_numpy(states[train_idx])
    train_w = torch.from_numpy(sample_w[train_idx])
    val_x = torch.from_numpy(normalized[val_idx])
    val_y = torch.from_numpy(states[val_idx])

    model = BCPolicy(args.frame_stack * 152, args.hidden)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    best = float("inf")
    best_state = None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_x))
        total, count = 0.0, 0
        for start in range(0, len(permutation), args.batch):
            index = permutation[start:start + args.batch]
            x, y = train_x[index], train_y[index]
            logits = model(x)
            ce = sum(F.cross_entropy(logits[:, h, :], y[:, h], reduction="none")
                     for h in range(len(HEADS))) / len(HEADS)
            weight = train_w[index]
            loss = (ce * weight).sum() / weight.sum().clamp(min=1e-6)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += float(loss) * len(index)
            count += len(index)
        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(val_x)
                val_loss = sum(float(loss_fn(val_logits[:, h, :], val_y[:, h])) for h in range(len(HEADS))) / len(HEADS)
                acc = [(val_logits[:, h, :].argmax(1) == val_y[:, h]).float().mean().item() for h in range(len(HEADS))]
                train_acc = [(model(train_x)[:, h, :].argmax(1) == train_y[:, h]).float().mean().item() for h in range(len(HEADS))]
            print(f"epoch {epoch:3d} train_loss={total / max(1, count):.4f} val_loss={val_loss:.4f} "
                  f"val_acc={[round(a, 4) for a in acc]} train_acc={[round(a, 4) for a in train_acc]}", flush=True)
            if val_loss < best:
                best = val_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "policy": {
            "obs_mean": torch.tensor(mean, dtype=torch.float32),
            "obs_var": torch.tensor(var, dtype=torch.float32),
            "obs_count": torch.tensor(float(n), dtype=torch.float32),
            "actor.0.weight": model.actor[0].weight.detach().cpu(),
            "actor.0.bias": model.actor[0].bias.detach().cpu(),
            "actor.2.weight": model.actor[2].weight.detach().cpu(),
            "actor.2.bias": model.actor[2].bias.detach().cpu(),
            "actor.4.weight": model.actor[4].weight.detach().cpu(),
            "actor.4.bias": model.actor[4].bias.detach().cpu(),
        },
        "heads": HEADS,
        "frameStack": args.frame_stack,
        "hidden": args.hidden,
        "raceWeightScale": args.race_weight_scale,
        "heldPulse": True,
        "actionKeys": list(held_pulse.KEYS),
        "state": {"steps": int(n), "rounds": args.epochs, "best": None,
                  "ret_mean": 0.0, "ret_var": 1.0, "ret_count": 1e-4},
        "data": str(args.data),
    }, args.out)
    print(f"RESULT bc checkpoint {args.out} samples={n} val_loss={best:.4f} seconds={time.time() - started:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
