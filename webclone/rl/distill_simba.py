#!/usr/bin/env python3
"""Distill the 99.680 s MLP teacher into a 512-wide SimBa student.

Teacher logits and values are matched on the teacher's own deterministic
trace; the multi-trajectory demos add a CE anchor.  The output is a normal
train.py checkpoint that can be loaded with --arch simba --hidden 512.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train


def trace_stacks(obs: np.ndarray, k: int) -> np.ndarray:
    n = len(obs)
    frames = np.zeros((n, k, obs.shape[1]), dtype=np.float32)
    for j in range(k):
        shift = min(k - 1 - j, n - 1)
        frames[:, j] = (np.concatenate([np.repeat(obs[:1], shift, axis=0), obs[:n - shift]], axis=0)
                        if shift else obs)
    return frames.reshape(n, k * obs.shape[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--demos", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hard-ce-weight", type=float, default=1.0)
    ap.add_argument("--kl-weight", type=float, default=2.0)
    ap.add_argument("--student", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train.NORM_CLAMP = 10.0

    teacher_ckpt = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = train.Policy(608, hidden=256, heads=[4] * 7)
    teacher.load_state_dict(teacher_ckpt["policy"])
    teacher.eval()

    trace = np.load(args.trace)
    trace_obs = trace_stacks(trace["obs"].astype(np.float32), 4)
    trace_states = []
    held = {key: False for key in train.held_pulse.KEYS}
    for action in trace["actions"]:
        _, held, state = train.held_pulse.decode(int(action), held)
        trace_states.append(state)
    trace_states = torch.from_numpy(np.asarray(trace_states, dtype=np.int64))

    demo_obs = demo_states = None
    if args.demos is not None:
        demo = np.load(args.demos)
        demo_obs = torch.from_numpy(train.demo_frame_stack(
            demo["obs"].astype(np.float32), demo["traj_id"].astype(np.int64), 4))
        demo_states = torch.from_numpy(demo["states"].astype(np.int64))
        print(f"demos {len(demo_obs)}", flush=True)

    trace_x = torch.from_numpy(trace_obs)
    with torch.no_grad():
        trace_xn = teacher.norm(trace_x)
        teacher_logits = teacher.actor(trace_xn).view(-1, 7, 4)
        teacher_value = teacher.critic(trace_xn).squeeze(-1)
    print(f"teacher trace {len(trace_x)}, logits {tuple(teacher_logits.shape)}", flush=True)

    student = train.Policy(608, hidden=args.hidden, heads=[4] * 7, arch="simba", simba_blocks=args.blocks)
    if args.student is not None:
        student.load_state_dict(torch.load(args.student, map_location="cpu", weights_only=False)["policy"])
    with torch.no_grad():
        student.obs_mean.copy_(teacher.obs_mean)
        student.obs_var.copy_(teacher.obs_var)
        student.obs_count.copy_(teacher.obs_count)
    optim = torch.optim.Adam(student.parameters(), lr=args.lr)
    best = float("inf")
    best_state = None
    started = time.time()

    n_trace = len(trace_x)
    trace_order = np.random.permutation(n_trace)
    demo_order = np.random.permutation(len(demo_obs)) if demo_obs is not None else np.zeros(0, dtype=np.int64)
    for epoch in range(1, args.epochs + 1):
        student.train()
        trace_order = np.random.permutation(n_trace)
        total, count = 0.0, 0
        for start in range(0, n_trace, args.batch):
            index = trace_order[start:start + args.batch]
            x = student.norm(trace_x[index])
            logits = student.actor(x).view(-1, 7, 4)
            target = teacher_logits[index]
            kl = sum(F.kl_div(F.log_softmax(logits[:, h, :], -1),
                              F.softmax(target[:, h, :], -1), reduction="batchmean")
                     for h in range(7)) / 7
            hard = sum(F.cross_entropy(logits[:, h, :], target[:, h, :].argmax(-1))
                       for h in range(7)) / 7
            value = student.critic(x).squeeze(-1)
            loss = (args.kl_weight * kl + args.hard_ce_weight * hard
                    + 0.5 * F.mse_loss(value, teacher_value[index]))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optim.step()
            total += float(loss) * len(index)
            count += len(index)
        if demo_obs is not None:
            demo_order = np.random.permutation(len(demo_obs))
            for start in range(0, len(demo_obs), args.batch):
                index = demo_order[start:start + args.batch]
                x = student.norm(demo_obs[index])
                logits = student.actor(x).view(-1, 7, 4)
                y = demo_states[index]
                ce = sum(F.cross_entropy(logits[:, h, :], y[:, h]) for h in range(7)) / 7
                optim.zero_grad()
                ce.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optim.step()
                total += float(ce) * len(index)
                count += len(index)
        if epoch % 5 == 0 or epoch == args.epochs:
            student.eval()
            with torch.no_grad():
                x = student.norm(trace_x)
                logits = student.actor(x).view(-1, 7, 4)
                kl = sum(float(F.kl_div(F.log_softmax(logits[:, h, :], -1),
                                        F.softmax(teacher_logits[:, h, :], -1), reduction="batchmean"))
                         for h in range(7)) / 7
                value = student.critic(x).squeeze(-1)
                vm = float(F.mse_loss(value, teacher_value))
                hard = sum(float(F.cross_entropy(logits[:, h, :], teacher_logits[:, h, :].argmax(-1)))
                           for h in range(7)) / 7
                mismatch = int((logits.argmax(-1) != teacher_logits.argmax(-1)).any(-1).sum())
                acc = [float((logits[:, h, :].argmax(1) == teacher_logits[:, h, :].argmax(1)).float().mean())
                       for h in range(7)]
            print(f"epoch {epoch:3d} loss={total / max(1, count):.4f} trace_kl={kl:.4f} hard_ce={hard:.4f} "
                  f"mismatch={mismatch} value_mse={vm:.3f} argmax={[round(a, 3) for a in acc]}", flush=True)
            score = mismatch + 0.01 * kl + 0.001 * vm
            if score < best:
                best = score
                best_state = copy.deepcopy(student.state_dict())

    if best_state is not None:
        student.load_state_dict(best_state)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "policy": student.state_dict(),
        "state": {"steps": int(trace["raceMs"].shape[0]),
                  "rounds": 0, "best": 99.680, "ret_mean": 0.0,
                  "ret_var": float(teacher_ckpt.get("state", {}).get("ret_var", 1.0)),
                  "ret_count": 1e-4},
        "args": {"arch": "simba", "hidden": args.hidden, "simba_blocks": args.blocks,
                 "frame_stack": 4, "map": "village_R01", "kart": 1636, "repeat": 1},
        "heads": [4] * 7,
    }, args.out)
    print(f"RESULT distill {args.out} hidden={args.hidden} blocks={args.blocks} "
          f"score={best:.4f} seconds={time.time() - started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
