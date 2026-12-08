#!/usr/bin/env python3
"""DAgger-lite: roll the BC policy, label every visited state with the expert action
at the nearest route progress, and append the samples to the expert dataset.

The expert is time-indexed, so its action at a different speed cannot be read
directly; progress is the common axis (RlEnv.progress, the chord axis).  The
result is a combined npz for bc_pretrain.py.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

import bc_collect
import held_pulse
from bc_pretrain import BCPolicy, HEADS


def nearest_expert(progress: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(progress - value)))


def nearest_expert_state(obs: np.ndarray, progress: float, expert_obs: np.ndarray, expert_progress: np.ndarray,
                         mean: np.ndarray, var: np.ndarray, window: float = 60.0) -> int:
    """Nearest expert state within a progress window, so the label is state-conditioned."""
    candidates = np.nonzero(np.abs(expert_progress - progress) <= window)[0]
    if len(candidates) == 0:
        return nearest_expert(expert_progress, progress)
    x = np.clip((obs - mean) / np.sqrt(var), -10, 10)
    e = np.clip((expert_obs[candidates] - mean) / np.sqrt(var), -10, 10)
    distance = ((e - x) ** 2).sum(axis=1)
    return int(candidates[int(np.argmin(distance))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--expert-data", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=7000)
    args = ap.parse_args()

    expert = np.load(args.expert_data)
    expert_progress = expert["progress"].astype(np.float64)
    expert_states = expert["states"].astype(np.uint8)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not checkpoint.get("heldPulse") or list(checkpoint.get("heads") or []) != HEADS:
        raise SystemExit("not a Held+Pulse BC checkpoint")
    policy = BCPolicy()
    policy.load_state_dict({k: v for k, v in checkpoint["policy"].items() if k.startswith("actor.")}, strict=False)
    policy.eval()
    mean = checkpoint["policy"]["obs_mean"].numpy()
    var = np.maximum(checkpoint["policy"]["obs_var"].numpy(), 1e-6)

    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found")
    env = {**os.environ, "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
           "KART_LINE_OBS": "1", "KART_PACE_MODE": "pos",
           "KART_FINISH_BONUS": "500", "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
    process = subprocess.Popen([node, "env-server.mjs", *bc_collect.env_server_argv(args.reference, args.max_steps)],
                               cwd=bc_collect.CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    observations, labels, progresses = [], [], []
    outcome = None
    try:
        header = process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start")
        n, obs_dim, _, _ = struct.unpack("<iiif", header[4:])
        if n != 1 or obs_dim != 152:
            raise SystemExit(f"unexpected header n={n} obs={obs_dim}")
        process.stdin.write(b"\x52")
        process.stdin.flush()
        obs = np.frombuffer(process.stdout.read(n * obs_dim * 4), dtype=np.float32).copy()
        progress_before = 0.0
        outcome = None
        for _ in range(args.max_steps):
            label = expert_states[nearest_expert_state(obs, progress_before, expert["obs"],
                                                       expert_progress, mean, var)]
            observations.append(obs.copy())
            labels.append(label.copy())
            progresses.append(progress_before)
            normalized = np.clip((obs - mean) / np.sqrt(var), -10, 10)
            with torch.no_grad():
                logits = policy(torch.from_numpy(normalized).float().unsqueeze(0))
                states = logits[0].argmax(dim=1).tolist()
            process.stdin.write(b"\x54" + struct.pack("<H", held_pulse.encode(states)))
            process.stdin.flush()
            obs, reward, done, outcome, progress, steps, race_ms = bc_collect.read_step(process.stdout)
            progress_before = progress
            if done:
                break
    finally:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")[-400:]
        if stderr.strip():
            print(stderr, flush=True)

    if not observations:
        raise SystemExit("no DAgger samples")
    combined = {
        "obs": np.concatenate([expert["obs"], np.stack(observations).astype(np.float32)], axis=0),
        "states": np.concatenate([expert_states, np.stack(labels).astype(np.uint8)], axis=0),
        "progress": np.concatenate([expert_progress, np.asarray(progresses, dtype=np.float32)]),
        "actions": np.concatenate([expert["actions"], [held_pulse.encode(s) for s in labels]]).astype(np.uint16),
        "timeMs": np.concatenate([expert["timeMs"], np.zeros(len(labels), dtype=np.float64)]),
        "reward": np.concatenate([expert["reward"], np.zeros(len(labels), dtype=np.float32)]),
        "done": np.concatenate([expert["done"], np.zeros(len(labels), dtype=np.float32)]),
        "outcome": np.concatenate([expert["outcome"], np.zeros(len(labels), dtype=np.float32)]),
        "raceMs": np.concatenate([expert["raceMs"], np.zeros(len(labels), dtype=np.float32)]),
    }
    np.savez_compressed(args.out, **combined)
    print(f"RESULT dagger={args.out} new={len(labels)} total={len(combined['obs'])} "
          f"last_progress={progresses[-1]:.1f} outcome={outcome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
