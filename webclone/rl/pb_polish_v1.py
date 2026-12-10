#!/usr/bin/env python3
"""pb_polish v1: local perturbation + closed-loop policy suffix.

v0 replayed the original suffix after a perturbed sector, so a local lead
shifted every later input out of phase.  v1 lets the recorded policy take over
from the live 4-frame observation after the sector and finish the race.  Drift
shifts also move left/right so the steering phase follows the drift.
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

KEYS = ("drift", "boost", "exceed")
KEY_INDEX = {key: i for i, key in enumerate(held_pulse.KEYS)}
PROGRESS_TAIL = 120


class TraceEnv:
    def __init__(self, max_steps: int):
        node = shutil.which("node")
        if not node:
            raise SystemExit("node not found")
        env = {**os.environ,
               "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
               "KART_LINE_OBS": "0", "KART_GEOM_OBS": "1",
               "KART_PACE_MODE": "pos", "KART_FINISH_BONUS": "500",
               "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
        env.pop("KART_RSI_ACTIONS", None)
        self.process = subprocess.Popen(
            [node, "env-server.mjs", *bc_collect.env_server_argv(None, max_steps)],
            cwd=bc_collect.CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env)
        header = self.process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start")
        n, obs_dim, _, _ = struct.unpack("<iiif", header[4:])
        if n != 1 or obs_dim != 152:
            raise SystemExit(f"unexpected header {n} {obs_dim}")
        self.frame = train.FrameStack(1, 4, 152)

    def reset(self):
        self.process.stdin.write(b"\x52")
        self.process.stdin.flush()
        obs = np.frombuffer(self.process.stdout.read(152 * 4), dtype=np.float32).copy()
        self.frame.reset(obs[None, :])
        return obs

    def step(self, action: int):
        self.process.stdin.write(b"\x54" + struct.pack("<H", action))
        self.process.stdin.flush()
        obs, reward, done, outcome, prog, steps, race = bc_collect.read_step(self.process.stdout)
        self.frame.push(obs[None, :], np.asarray([done], dtype=np.float32))
        return obs, float(done), float(outcome), float(prog), float(race)

    def close(self):
        self.process.kill()


class PolicyRunner:
    def __init__(self, checkpoint: Path):
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.policy = train.Policy(608, heads=[4] * 7)
        self.policy.load_state_dict(data["policy"])
        self.policy.eval()
        train.NORM_CLAMP = 10.0

    def action(self, frame: train.FrameStack) -> int:
        with torch.no_grad():
            states = self.policy.act(torch.from_numpy(frame.obs()).float(), deterministic=True)[0][0].numpy()
        return held_pulse.encode(states)


def decode_states(actions):
    held = {key: False for key in held_pulse.KEYS}
    states = []
    for action in actions:
        _, held, state = held_pulse.decode(int(action), held)
        states.append(state)
    return np.asarray(states, dtype=np.uint8)


def encode_states(states):
    return np.asarray([held_pulse.encode(row) for row in states], dtype=np.uint16)


def shift_block(states, start, end, index, delta):
    block = states[start:end, index].copy()
    out = np.zeros_like(block)
    if delta > 0:
        out[delta:] = block[:-delta]
    else:
        out[:delta] = block[-delta:]
    return out


def candidate_actions(states, start, end, key, delta):
    updated = states.copy()
    index = KEY_INDEX[key]
    updated[start:end, index] = shift_block(states, start, end, index, delta)
    if key == "drift":
        for steer in ("left", "right"):
            sindex = KEY_INDEX[steer]
            updated[start:end, sindex] = shift_block(states, start, end, sindex, delta)
    return encode_states(updated[start:end])


def closed_loop(env, runner, actions, start, cand):
    env.reset()
    for i in range(start):
        env.step(int(actions[i]))
    new_actions = list(actions[:start])
    for action in cand:
        _, done, outcome, _, race = env.step(int(action))
        new_actions.append(int(action))
        if done:
            return done, outcome, race, np.asarray(new_actions, dtype=np.uint16)
    while True:
        action = runner.action(env.frame)
        new_actions.append(action)
        _, done, outcome, _, race = env.step(action)
        if done:
            break
    return done, outcome, race, np.asarray(new_actions, dtype=np.uint16)


def local_tail(env, actions, start, cand, tail=PROGRESS_TAIL):
    env.reset()
    for i in range(start):
        env.step(int(actions[i]))
    for action in cand:
        _, done, _, _, _ = env.step(int(action))
        if done:
            break
    prog = 0.0
    done = 0.0
    for i in range(start + len(cand), min(len(actions), start + len(cand) + tail)):
        _, done, _, prog, _ = env.step(int(actions[i]))
        if done:
            break
    return float(prog), float(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--sector", type=int, default=150)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--tail", type=int, default=120)
    ap.add_argument("--max-sectors", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--top", type=int, default=2, help="closed-loop validate this many local candidates per sector")
    ap.add_argument("--sector-list", default="", help="comma-separated sector starts to test only those")
    ap.add_argument("--out-actions", type=Path, default=None)
    args = ap.parse_args()

    data = np.load(args.trace)
    actions = data["actions"].astype(np.uint16)
    states = decode_states(actions)
    runner = PolicyRunner(args.policy)
    env = TraceEnv(len(actions) + 2000)
    try:
        base_done, base_out, base_race, _ = closed_loop(env, runner, actions, 0, [])
        print(f"baseline closed-loop done={base_done:.0f} outcome={base_out:.0f} "
              f"race={base_race / 1000:.3f}s", flush=True)
        if not (base_done and base_out == 1):
            raise SystemExit("baseline policy did not finish; check the checkpoint/trace")

        if args.sector_list:
            starts = [int(x) for x in args.sector_list.split(",") if x.strip()]
        else:
            starts = list(range(0, max(1, len(actions) - args.sector), max(1, args.sector - args.overlap)))
            starts = starts[::max(1, args.stride)][:args.max_sectors]

        verified = []
        for start in starts:
            end = min(len(actions), start + args.sector)
            candidates = []
            for key in KEYS:
                for delta in (-4, -3, -2, -1, 1, 2, 3, 4):
                    cand = candidate_actions(states, start, end, key, delta)
                    prog, done = local_tail(env, actions, start, cand, args.tail)
                    candidates.append((prog, done, key, delta, cand))
            candidates.sort(reverse=True, key=lambda row: row[0])
            print(f"sector {start:4d}-{end:4d} local best "
                  f"{candidates[0][2]} {candidates[0][3]:+d} progress={candidates[0][0]:.1f}", flush=True)
            for prog, done, key, delta, cand in candidates[:args.top]:
                done, outcome, race, new_actions = closed_loop(env, runner, actions, start, cand)
                if done and outcome == 1 and race < base_race:
                    verified.append((base_race - race, start, end, key, delta, race, new_actions))
                    print(f"  CLOSED sector {start:4d} {key:5s} {delta:+d} race={race / 1000:.3f}s "
                          f"gain={base_race - race:.0f}ms", flush=True)
                else:
                    print(f"  closed sector {start:4d} {key:5s} {delta:+d} race={race / 1000:.3f}s "
                          f"done={done:.0f} outcome={outcome:.0f}", flush=True)
        verified.sort(reverse=True, key=lambda row: row[0])
        if verified and args.out_actions is not None:
            best = verified[0]
            args.out_actions.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.out_actions, actions=best[-1],
                                raceMs=np.asarray([best[5]], dtype=np.float32))
            best[-1].astype("<u2").tofile(args.out_actions.with_suffix(".u16"))
            print(f"RESULT pb_polish_v1 best sector={best[1]} {best[3]} {best[4]:+d} "
                  f"race={best[5] / 1000:.3f}s gain={best[0]:.0f}ms -> {args.out_actions}", flush=True)
        elif verified:
            best = verified[0]
            print(f"RESULT pb_polish_v1 best sector={best[1]} {best[3]} {best[4]:+d} "
                  f"race={best[5] / 1000:.3f}s gain={best[0]:.0f}ms", flush=True)
        else:
            print("RESULT pb_polish_v1 no closed-loop candidate improved the race", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
