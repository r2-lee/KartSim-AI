#!/usr/bin/env python3
"""State-conditioned expert controller used to collect DAgger samples.

Base drift/boost/exceed/accel come from the expert Held+Pulse states (time- or
progress-indexed); steering is pure-pursuit feedback from the first expert-line
point in the observation (o[88..91] is 10 m ahead, o[89] is the right offset).
The sign is inverted relative to the raw right offset because the line point is
expressed in the car frame in the opposite convention.

The rollout is saved as an npz compatible with bc_pretrain.py (obs, states,
progress, done, outcome, raceMs), so it can be concatenated with the expert
dataset for DAgger training.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess

import numpy as np

import bc_collect
import held_pulse


def nearest(progress: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(progress - value)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="expert npz with progress/states")
    ap.add_argument("--reference", type=str, required=True)
    ap.add_argument("--out", type=str, default="", help="save rollout npz here")
    ap.add_argument("--mode", choices=("time", "progress"), default="time")
    ap.add_argument("--pure", action="store_true", help="pure-pursuit steering")
    ap.add_argument("--held", action="store_true", help="drop pulse states from the base")
    ap.add_argument("--look", type=int, default=0, help="line point index (10 m each)")
    ap.add_argument("--steer", type=float, default=0.008)
    ap.add_argument("--speed", type=float, default=1000.0)
    ap.add_argument("--max-steps", type=int, default=7000)
    args = ap.parse_args()

    expert = np.load(args.data)
    expert_progress = expert["progress"].astype(float)
    expert_states = expert["states"].astype(np.uint8)
    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found")
    env = {**os.environ, "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
           "KART_LINE_OBS": "1", "KART_PACE_MODE": "pos",
           "KART_FINISH_BONUS": "500", "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
    process = subprocess.Popen([node, "env-server.mjs", *bc_collect.env_server_argv(args.reference, args.max_steps)],
                               cwd=bc_collect.CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    observations, states_list, progresses = [], [], []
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
        progress = 0.0
        outcome, race_ms, done = 0.0, 0.0, 0.0
        for step in range(args.max_steps):
            base = expert_states[nearest(expert_progress, progress)] if args.mode == "progress" \
                else expert_states[min(step, len(expert_states) - 1)]
            st = list(int(x) for x in base)
            if args.held:
                st = [1 if x == 2 else 0 if x == 3 else x for x in st]
            right = float(obs[89 + 4 * args.look])
            target = float(obs[90 + 4 * args.look]) * 60
            current = float(obs[0]) * 60
            if args.pure:
                st[0], st[1] = (1, 0) if right > 0 else (0, 1)
                st[2], st[3] = 1, 0
            else:
                if right > args.steer:
                    st[0], st[1] = 1, 0
                elif right < -args.steer:
                    st[0], st[1] = 0, 1
                if current > target + args.speed:
                    st[2], st[3] = 0, 0
                elif current < target - args.speed:
                    st[2], st[3] = 1, 0
            observations.append(obs.copy())
            states_list.append(st)
            progresses.append(progress)
            process.stdin.write(b"\x54" + struct.pack("<H", held_pulse.encode(st)))
            process.stdin.flush()
            obs, reward, done, outcome, progress, steps, race_ms = bc_collect.read_step(process.stdout)
            if done:
                break
    finally:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")[-300:]
        if stderr.strip():
            print(stderr, flush=True)

    print(f"RESULT controller steps={len(states_list)} outcome={int(outcome)} progress={progress:.1f} "
          f"raceMs={race_ms:.0f}")
    if args.out and observations:
        np.savez_compressed(args.out,
                            obs=np.stack(observations).astype(np.float32),
                            states=np.stack(states_list).astype(np.uint8),
                            progress=np.asarray(progresses, dtype=np.float32),
                            done=np.asarray([0.0] * (len(states_list) - 1) + [done], dtype=np.float32),
                            outcome=np.asarray([0.0] * (len(states_list) - 1) + [outcome], dtype=np.float32),
                            raceMs=np.asarray([0.0] * len(states_list), dtype=np.float32))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
