#!/usr/bin/env python3
"""Collect (obs_152, Held+Pulse action) pairs by replaying an expert fingering.

Drives env-server command 0x54 with KART_DUAL_BOOST=assist and
KART_EXPERT_START=1, so the open-loop expert replay is exact
(91.904 s on village_R01 with the 91.904 fingering).

Usage:
  python bc_collect.py --fingering /path/expert_fingering.json \
      --reference /path/ksv-ref-checkpoints.rebuilt-20261207.json \
      --out results/bc-dataset/expert-91904.npz
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

import held_pulse

ROOT = Path(__file__).resolve().parents[2]
CLIENT = ROOT / "webclone" / "KartSim-src" / "client"
OBS_DIM = 152


def env_server_argv(reference: Path | None, max_steps: int) -> list[str]:
    return [
        "village_R01-track.1s", "practiceV1-param.xml", "1", "1", "train", "1", str(max_steps), "1.0", "2",
        "0", "0", "0.4", "-1", "1636", "0", "-1", "-1", "0", "0", "1", "0", "0", "0", "0", "0", "0", "0", "0",
        "0", "7", "国服", "" if reference is None else str(reference), "0", "0", "", "", "0", "0", "0", "0", "0",
    ]


def read_step(stream) -> tuple[np.ndarray, float, float, float, float, float, float]:
    raw = stream.read(1 * (2 * OBS_DIM + 6) * 4)
    if len(raw) != (2 * OBS_DIM + 6) * 4:
        raise RuntimeError("env-server closed mid-step")
    values = np.frombuffer(raw, dtype=np.float32)
    obs = values[:OBS_DIM].copy()
    reward, done, outcome, progress, steps, race_ms = values[2 * OBS_DIM:2 * OBS_DIM + 6]
    return obs, float(reward), float(done), float(outcome), float(progress), float(steps), float(race_ms)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fingering", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "bc-dataset" / "expert.npz")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many ticks (0 = all)")
    ap.add_argument("--geom-obs", action="store_true", help="collect KART_GEOM_OBS=1 instead of line obs")
    ap.add_argument("--dual-boost", choices=["assist", "auto"], default="assist")
    ap.add_argument("--expert-start", type=int, choices=[0, 1], default=1)
    args = ap.parse_args()

    data = json.loads(args.fingering.read_text(encoding="utf-8"))
    ticks = data["ticks"]
    if args.limit:
        ticks = ticks[:args.limit]
    max_steps = len(ticks) + 100

    node = shutil.which("node")
    if not node:
        raise SystemExit("node not found (add Node 22+ to PATH)")
    env = {**os.environ,
           "KART_DUAL_BOOST": args.dual_boost,
           "KART_EXPERT_START": str(args.expert_start),
           "KART_LINE_OBS": "0" if args.geom_obs else "1",
           "KART_GEOM_OBS": "1" if args.geom_obs else "0",
           "KART_PACE_MODE": "pos",
           "KART_FINISH_BONUS": "500",
           "KART_TIME_PENALTY": "0",
           "KART_SPLIT_WEIGHT": "0"}
    process = subprocess.Popen([node, "env-server.mjs", *env_server_argv(args.reference, max_steps)],
                               cwd=CLIENT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    try:
        header = process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start; run scripts/setup_env.py first")
        n, obs_dim, n_actions, lap_length = struct.unpack("<iiif", header[4:])
        if n != 1 or obs_dim != OBS_DIM:
            raise SystemExit(f"unexpected env-server header: n={n} obs={obs_dim} actions={n_actions}")
        process.stdin.write(b"\x52")
        process.stdin.flush()
        obs = np.frombuffer(process.stdout.read(n * OBS_DIM * 4), dtype=np.float32).copy()

        observations: list[np.ndarray] = []
        actions: list[int] = []
        states_list: list[list[int]] = []
        times: list[float] = []
        rewards: list[float] = []
        dones: list[float] = []
        outcomes: list[float] = []
        progress: list[float] = []
        race_ms: list[float] = []
        held = {key: False for key in held_pulse.KEYS}

        for tick in ticks:
            states, held = held_pulse.states_from_edges(tick.get("edges") or [], held)
            action = held_pulse.encode(states)
            observations.append(obs.copy())
            actions.append(action)
            states_list.append(states)
            times.append(float(tick.get("timeMs", 0)))
            process.stdin.write(b"\x54" + struct.pack("<H", action))
            process.stdin.flush()
            obs, reward, done, outcome, prog, steps, ms = read_step(process.stdout)
            rewards.append(reward)
            dones.append(done)
            outcomes.append(outcome)
            progress.append(prog)
            race_ms.append(ms)
            if done:
                break
    finally:
        process.kill()
        stderr = process.stderr.read().decode("utf-8", "replace")[-800:]
        if stderr.strip():
            print(stderr, file=sys.stderr)

    if not observations:
        raise SystemExit("no samples collected")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=np.stack(observations).astype(np.float32),
        actions=np.asarray(actions, dtype=np.uint16),
        states=np.asarray(states_list, dtype=np.uint8),
        timeMs=np.asarray(times, dtype=np.float64),
        reward=np.asarray(rewards, dtype=np.float32),
        done=np.asarray(dones, dtype=np.float32),
        outcome=np.asarray(outcomes, dtype=np.float32),
        progress=np.asarray(progress, dtype=np.float32),
        raceMs=np.asarray(race_ms, dtype=np.float32),
    )
    meta = {
        "fingering": str(args.fingering),
        "reference": "" if args.reference is None else str(args.reference),
        "track": data.get("race", {}).get("trackId"),
        "kart": data.get("race", {}).get("kart", {}).get("itemId"),
        "ticks": len(observations),
        "obsDim": int(observations[0].shape[0]),
        "actionDim": len(held_pulse.KEYS),
        "geomObs": bool(args.geom_obs),
        "dualBoost": args.dual_boost,
        "expertStart": args.expert_start,
        "lineObsFlagMean": float(np.mean([o[87] for o in observations])),
        "finished": bool(dones and dones[-1] and outcomes[-1] == 1),
        "raceMs": float(race_ms[-1]) if race_ms else None,
    }
    (args.out.with_suffix(".json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RESULT", json.dumps(meta, ensure_ascii=False))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1048576:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
