#!/usr/bin/env python3
"""Race a Held+Pulse BC checkpoint in env-server (command 0x54) and print the time.

Example:
  python bc_race.py --checkpoint selfdrive/bc-dataset/bc-expert.pt \
      --reference /home/<user>/kartsim-refs/ksv-ref-checkpoints.rebuilt-20261207.json
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import bc_collect
import held_pulse
from bc_pretrain import BCPolicy, HEADS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=7000)
    ap.add_argument("--name", default="bc")
    ap.add_argument("--geom-obs", action="store_true")
    ap.add_argument("--q-checkpoint", type=Path, default=None,
                    help="off-policy checkpoint whose twin Q re-ranks the BC actions")
    ap.add_argument("--q-lambda", type=float, default=0.0)
    args = ap.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not checkpoint.get("heldPulse") or list(checkpoint.get("heads") or []) != HEADS:
        raise SystemExit("not a Held+Pulse BC checkpoint")
    frame_stack = int(checkpoint.get("frameStack", 1))
    hidden = int(checkpoint.get("hidden", 256))
    policy = BCPolicy(frame_stack * 152, hidden)
    policy.load_state_dict({key: value for key, value in checkpoint["policy"].items()
                            if key.startswith("actor.")}, strict=False)
    policy.eval()
    mean = checkpoint["policy"]["obs_mean"].numpy()
    var = np.maximum(checkpoint["policy"]["obs_var"].numpy(), 1e-6)
    qnets = None
    if args.q_checkpoint is not None:
        from train_offpolicy import QNet
        qckpt = torch.load(args.q_checkpoint, map_location="cpu", weights_only=False)
        qargs = qckpt["args"]
        if int(qargs["frame_stack"]) != frame_stack:
            raise SystemExit("Q checkpoint frame stack does not match the BC checkpoint")
        if bool(qargs.get("geom_obs")) != bool(args.geom_obs):
            raise SystemExit("Q checkpoint observation mode does not match --geom-obs")
        q1 = QNet(frame_stack * 152, int(qargs["hidden"]))
        q2 = QNet(frame_stack * 152, int(qargs["hidden"]))
        q1.load_state_dict(qckpt["q1"]); q1.eval()
        q2.load_state_dict(qckpt["q2"]); q2.eval()
        qnets = (q1, q2)
        print(f"Q re-rank: {args.q_checkpoint} lambda={args.q_lambda}", flush=True)

    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found (add Node 22+ to PATH)")
    env = {**os.environ,
           "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
           "KART_LINE_OBS": "0" if args.geom_obs else "1",
           "KART_GEOM_OBS": "1" if args.geom_obs else "0",
           "KART_PACE_MODE": "pos",
           "KART_FINISH_BONUS": "500", "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
    process = subprocess.Popen([node, "env-server.mjs", *bc_collect.env_server_argv(args.reference, args.max_steps)],
                               cwd=bc_collect.CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    try:
        header = process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start; run scripts/setup_env.py first")
        n, obs_dim, _, _ = struct.unpack("<iiif", header[4:])
        if n != 1 or obs_dim != 152:
            raise SystemExit(f"unexpected env-server header: n={n} obs={obs_dim}")
        process.stdin.write(b"\x52")
        process.stdin.flush()
        obs = np.frombuffer(process.stdout.read(n * obs_dim * 4), dtype=np.float32).copy()
        # Match training: every initial history slot is the normalized first
        # observation, not the raw one (raw values leak unnormalized inputs
        # into the first few decisions).
        normalized = np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)
        frames = np.zeros((1, frame_stack, 152), dtype=np.float32)
        frames[:] = normalized[None, None, :]
        steps = 0
        while steps < args.max_steps:
            normalized = np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)
            frames[:, :-1] = frames[:, 1:].copy()
            frames[:, -1] = normalized
            stack = frames.reshape(1, -1)
            with torch.no_grad():
                x = torch.from_numpy(stack).float()
                logits = policy(x)
                if qnets is not None:
                    q = torch.min(qnets[0](x), qnets[1](x))
                    scores = torch.log_softmax(logits, dim=-1) + args.q_lambda * q
                    states = scores[0].argmax(dim=1).tolist()
                else:
                    states = logits[0].argmax(dim=1).tolist()
            action = held_pulse.encode(states)
            process.stdin.write(b"\x54" + struct.pack("<H", action))
            process.stdin.flush()
            obs, reward, done, outcome, progress, env_steps, race_ms = bc_collect.read_step(process.stdout)
            steps += 1
            if done:
                print(f"RESULT bc={args.name} outcome={int(outcome)} finished={int(outcome) == 1} "
                      f"time={race_ms / 1000:.3f} s progress={progress:.1f} m steps={steps}")
                return 0
        print(f"RESULT bc={args.name} outcome=unfinished time=unknown progress={progress:.1f} m steps={steps}")
        return 1
    finally:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")[-600:]
        if stderr.strip():
            print(stderr, file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
