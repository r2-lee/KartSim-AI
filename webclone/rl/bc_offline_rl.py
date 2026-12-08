#!/usr/bin/env python3
"""Minimal IQL offline RL on the expert Held+Pulse dataset.

Data: bc_collect npz (obs, states, progress, done).  Reward is the progress
delta (metres / 10) plus a terminal bonus; the expert episode is successful.
The trained policy is saved in the same checkpoint format as bc_pretrain.py,
so bc_race.py can evaluate it closed-loop.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import held_pulse
from bc_pretrain import BCPolicy, HEADS


class QNet(nn.Module):
    def __init__(self, obs_dim: int = 152, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + 28, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(actions, held_pulse.STATES).float().flatten(1)
        return self.net(torch.cat([obs, onehot], dim=1)).squeeze(1)


class VNet(nn.Module):
    def __init__(self, obs_dim: int = 152, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(1)


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1 - tau)
    return (weight * diff.pow(2)).mean()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load(args.data)
    obs = data["obs"].astype(np.float32)
    states = data["states"].astype(np.int64)
    progress = data["progress"].astype(np.float64)
    done = data["done"].astype(np.float32)
    n = len(obs)
    if n < 2:
        raise SystemExit("need at least two transitions")

    mean = obs.mean(axis=0)
    var = np.maximum(obs.var(axis=0), 1e-6)
    norm = np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)
    next_norm = np.concatenate([norm[1:], norm[-1:]], axis=0)

    delta = np.empty(n, dtype=np.float32)
    delta[:-1] = progress[1:] - progress[:-1]
    delta[-1] = 0.0
    delta[done > 0.5] = 0.0  # never charge the jump between concatenated episodes
    reward = np.maximum(delta / 10.0, -1.0).astype(np.float32)
    reward[done > 0.5] += 10.0
    done_t = done.copy()

    obs_t = torch.from_numpy(norm)
    next_t = torch.from_numpy(next_norm)
    act_t = torch.from_numpy(states)
    rew_t = torch.from_numpy(reward)
    done_t = torch.from_numpy(done_t)

    policy = BCPolicy()
    q = QNet()
    v = VNet()
    q_target = copy.deepcopy(q)
    v_target = copy.deepcopy(v)
    for target in (q_target, v_target):
        for parameter in target.parameters():
            parameter.requires_grad_(False)
    optim_policy = torch.optim.Adam(policy.parameters(), lr=args.lr)
    optim_q = torch.optim.Adam(q.parameters(), lr=args.lr)
    optim_v = torch.optim.Adam(v.parameters(), lr=args.lr)

    for step in range(1, args.updates + 1):
        index = torch.randint(0, n, (args.batch,))
        b_obs, b_next, b_act = obs_t[index], next_t[index], act_t[index]
        b_rew, b_done = rew_t[index], done_t[index]

        with torch.no_grad():
            q_data = q_target(b_obs, b_act)
            v_next = v_target(b_next)
            q_backup = b_rew + args.gamma * (1 - b_done) * v_next

        v_pred = v(b_obs)
        v_loss = expectile_loss(v_pred - q_data, args.tau)
        q_pred = q(b_obs, b_act)
        q_loss = F.mse_loss(q_pred, q_backup)

        logits = policy(b_obs)
        advantage = (q_data - v_pred.detach()).clamp(-20, 20)
        weight = torch.exp(args.beta * advantage).clamp(max=100.0)
        ce = sum(F.cross_entropy(logits[:, h, :], b_act[:, h]) for h in range(len(HEADS))) / len(HEADS)
        policy_loss = (weight * ce).mean() / weight.mean()

        optim_v.zero_grad(); v_loss.backward(); optim_v.step()
        optim_q.zero_grad(); q_loss.backward(); optim_q.step()
        optim_policy.zero_grad(); policy_loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optim_policy.step()

        with torch.no_grad():
            for target, source in ((q_target, q), (v_target, v)):
                for tp, sp in zip(target.parameters(), source.parameters()):
                    tp.mul_(0.995).add_(sp, alpha=0.005)

        if step % 250 == 0:
            print(f"step {step:4d} q_loss={float(q_loss):.4f} v_loss={float(v_loss):.4f} "
                  f"policy_loss={float(policy_loss):.4f} adv_mean={float(advantage.mean()):.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "policy": {
            "obs_mean": torch.tensor(mean, dtype=torch.float32),
            "obs_var": torch.tensor(var, dtype=torch.float32),
            "obs_count": torch.tensor(float(n), dtype=torch.float32),
            "actor.0.weight": policy.actor[0].weight.detach().cpu(),
            "actor.0.bias": policy.actor[0].bias.detach().cpu(),
            "actor.2.weight": policy.actor[2].weight.detach().cpu(),
            "actor.2.bias": policy.actor[2].bias.detach().cpu(),
            "actor.4.weight": policy.actor[4].weight.detach().cpu(),
            "actor.4.bias": policy.actor[4].bias.detach().cpu(),
        },
        "heads": HEADS, "heldPulse": True, "actionKeys": list(held_pulse.KEYS),
        "state": {"steps": int(n), "rounds": args.updates, "best": None},
        "data": str(args.data), "algorithm": "iql",
    }, args.out)
    print(f"RESULT iql checkpoint {args.out} samples={n} updates={args.updates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
