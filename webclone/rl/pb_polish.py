#!/usr/bin/env python3
"""Sector-local search over a finished Held+Pulse race trace.

For each sector, shift one key's state sequence (drift / boost / exceed) by a
few ticks, replay the unchanged prefix and a short tail, and keep candidates
that cover more progress (or finish sooner) without ending the race badly.

This is the v0 "pb_polish" pass: it does not change the network, only the
actions of a recorded 99.8 s run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np

import bc_collect
import held_pulse

KEYS = ("drift", "boost", "exceed")
KEY_INDEX = {key: i for i, key in enumerate(held_pulse.KEYS)}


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

    def reset(self):
        self.process.stdin.write(b"\x52")
        self.process.stdin.flush()
        return np.frombuffer(self.process.stdout.read(152 * 4), dtype=np.float32).copy()

    def step(self, action: int):
        self.process.stdin.write(b"\x54" + struct.pack("<H", action))
        self.process.stdin.flush()
        return bc_collect.read_step(self.process.stdout)

    def close(self):
        self.process.kill()


def decode_states(actions):
    held = {key: False for key in held_pulse.KEYS}
    states = []
    for action in actions:
        _, held, state = held_pulse.decode(int(action), held)
        states.append(state)
    return np.asarray(states, dtype=np.uint8)


def encode_states(states):
    return np.asarray([held_pulse.encode(row) for row in states], dtype=np.uint16)


def rollout(env, actions, prefix_end, candidate, tail):
    env.reset()
    for i in range(prefix_end):
        env.step(int(actions[i]))
    prog = 0.0
    done = 0.0
    outcome = 0.0
    race = 0.0
    for action in candidate:
        _, _, done, outcome, prog, _, race = env.step(int(action))
        if done:
            break
    if not done:
        for i in range(prefix_end + len(candidate), min(len(actions), prefix_end + len(candidate) + tail)):
            _, _, done, outcome, prog, _, race = env.step(int(actions[i]))
            if done:
                break
    return float(prog), float(done), float(outcome), float(race)


def full_race(env, actions):
    env.reset()
    done = outcome = race = 0.0
    for action in actions:
        _, _, done, outcome, _, _, race = env.step(int(action))
        if done:
            break
    return float(done), float(outcome), float(race)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--sector", type=int, default=150)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--tail", type=int, default=180)
    ap.add_argument("--max-sectors", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--validate", action="store_true", help="run the full race for each sector's best candidate")
    ap.add_argument("--out-actions", type=Path, default=None)
    args = ap.parse_args()

    data = np.load(args.trace)
    actions = data["actions"].astype(np.uint16)
    states = decode_states(actions)
    n = len(actions)
    print(f"trace {n} ticks, actions {len(np.unique(actions))} unique", flush=True)

    env = TraceEnv(n + args.tail + 100)
    baseline_by_sector = {}
    best_by_sector = {}
    candidates = []
    try:
        starts = list(range(0, max(1, n - args.sector), max(1, args.sector - args.overlap)))
        starts = starts[::max(1, args.stride)][:args.max_sectors]
        for s, start in enumerate(starts):
            end = min(n, start + args.sector)
            base_prog, base_done, base_out, base_race = rollout(env, actions, start, actions[start:end], args.tail)
            baseline_by_sector[start] = (base_prog, base_done, base_out, base_race)
            print(f"sector {start:4d}-{end:4d} baseline progress={base_prog:.1f} done={base_done:.0f} race={base_race:.0f}",
                  flush=True)
            for key in KEYS:
                index = KEY_INDEX[key]
                for shift in (-4, -3, -2, -1, 1, 2, 3, 4):
                    cand_states = states.copy()
                    cand_states[start:end, index] = np.roll(states[start:end, index], shift)
                    cand_actions = encode_states(cand_states[start:end])
                    prog, done, outcome, race = rollout(env, actions, start, cand_actions, args.tail)
                    better = (done > 0 and outcome == 1 and (base_done == 0 or race < base_race)) or (
                        done == 0 and prog > base_prog + 1.0 and base_done == 0)
                    if better:
                        gain = (prog - base_prog) if done == 0 else (base_race - race)
                        candidates.append((gain, start, end, key, shift, prog, done, outcome, race))
            sector_best = sorted([c for c in candidates if c[1] == start], reverse=True)
            if sector_best:
                best_by_sector[start] = sector_best[0]
            for item in sector_best[:3]:
                gain, _, _, key, shift, prog, done, outcome, race = item
                print(f"  sector {start:4d} best {key:5s} shift={shift:+d} gain={gain:6.1f} "
                      f"progress={prog:.1f} done={done:.0f} race={race:.0f}", flush=True)

        if args.validate:
            base_done, base_out, base_race = full_race(env, actions)
            print(f"FULL baseline done={base_done:.0f} outcome={base_out:.0f} race={base_race / 1000:.3f}s",
                  flush=True)
            verified = []
            for start, item in best_by_sector.items():
                gain, end, _, key, shift, prog, done, outcome, race = item
                candidate_states = states.copy()
                index = KEY_INDEX[key]
                candidate_states[start:end, index] = np.roll(states[start:end, index], shift)
                candidate_actions = encode_states(candidate_states[start:end])
                full_actions = actions.copy()
                full_actions[start:end] = candidate_actions
                done, outcome, race = full_race(env, full_actions)
                if done and outcome == 1 and (base_done == 0 or race < base_race):
                    verified.append((base_race - race, start, end, key, shift, race, full_actions))
                    print(f"  FULL sector {start:4d} {key:5s} {shift:+d} race={race / 1000:.3f}s "
                          f"gain={base_race - race:.0f}ms", flush=True)
            verified.sort(reverse=True, key=lambda row: row[0])
            if verified and args.out_actions is not None:
                best = verified[0]
                out_actions = best[-1]
                args.out_actions.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.out_actions, actions=out_actions,
                                    raceMs=np.asarray([best[5]], dtype=np.float32))
                out_actions.astype("<u2").tofile(args.out_actions.with_suffix(".u16"))
                print(f"RESULT pb_polish best sector={best[1]} {best[3]} {best[4]:+d} "
                      f"race={best[5] / 1000:.3f}s gain={best[0]:.0f}ms -> {args.out_actions}", flush=True)
            else:
                print("RESULT pb_polish no candidate improved the full race", flush=True)
    finally:
        env.close()

    candidates.sort(reverse=True)
    print("RESULT pb_polish candidates:", flush=True)
    for gain, start, end, key, shift, prog, done, outcome, race in candidates[:10]:
        print(f"  start={start} end={end} {key} {shift:+d} gain={gain:.1f} progress={prog:.1f} "
              f"done={done:.0f} outcome={outcome:.0f} race={race:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
