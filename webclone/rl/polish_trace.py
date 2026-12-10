#!/usr/bin/env python3
"""Dump one deterministic PPO race as a 16 ms trace for pb_polish.

Outputs an npz with the raw 152-dim observation, Held+Pulse action, progress
and race clock for every tick, plus a .u16 action file that env-server can use
as an RSI prefix.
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
import train


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=9000)
    args = ap.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    policy = train.Policy(608, heads=[4] * 7)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    train.FRAME_STACK = 4
    train.NORM_CLAMP = 10.0

    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found (add Node 22+ to PATH)")
    env = {**os.environ,
           "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
           "KART_LINE_OBS": "0", "KART_GEOM_OBS": "1",
           "KART_PACE_MODE": "pos", "KART_FINISH_BONUS": "500",
           "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
    env.pop("KART_RSI_ACTIONS", None)
    process = subprocess.Popen([node, "env-server.mjs", *bc_collect.env_server_argv(None, args.max_steps)],
                               cwd=bc_collect.CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    try:
        header = process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start")
        n, obs_dim, _, _ = struct.unpack("<iiif", header[4:])
        if n != 1 or obs_dim != 152:
            raise SystemExit(f"unexpected env-server header: n={n} obs={obs_dim}")
        process.stdin.write(b"\x52")
        process.stdin.flush()
        obs = np.frombuffer(process.stdout.read(152 * 4), dtype=np.float32).copy()
        frame = train.FrameStack(1, 4, 152)
        stack = frame.reset(obs[None, :])
        observations, actions, progress, race_ms = [], [], [], []
        done = 0.0
        outcome = 0.0
        while len(actions) < args.max_steps:
            with torch.no_grad():
                states = policy.act(torch.from_numpy(stack).float(), deterministic=True)[0][0].numpy()
            action = held_pulse.encode(states)
            observations.append(obs.copy())
            actions.append(action)
            process.stdin.write(b"\x54" + struct.pack("<H", action))
            process.stdin.flush()
            obs, reward, done, outcome, prog, steps, ms = bc_collect.read_step(process.stdout)
            progress.append(prog)
            race_ms.append(ms)
            stack = frame.push(obs[None, :], np.array([done]))
            if done:
                break
        if done == 0:
            raise SystemExit("trace did not finish")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out,
            obs=np.stack(observations).astype(np.float32),
            actions=np.asarray(actions, dtype=np.uint16),
            progress=np.asarray(progress, dtype=np.float32),
            raceMs=np.asarray(race_ms, dtype=np.float32),
            outcome=np.asarray([outcome], dtype=np.float32),
        )
        np.asarray(actions, dtype="<u2").tofile(args.out.with_suffix(".u16"))
        print(f"RESULT polish_trace ticks={len(actions)} outcome={outcome:.0f} "
              f"race={race_ms[-1] / 1000:.3f} s progress={progress[-1]:.1f} m -> {args.out}", flush=True)
        return 0
    finally:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")[-600:]
        if stderr.strip():
            print(stderr, file=os.sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
