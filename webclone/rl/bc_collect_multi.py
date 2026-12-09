#!/usr/bin/env python3
"""Replay many fingertip trajectories, keep the exact finishes, merge one npz.

Each source is replayed through bc_collect.py with KART_GEOM_OBS=1.  A
trajectory is kept only when the replay finishes (outcome == 1) and its race
time matches the source within --tolerance-ms.  The merged file carries
traj_id / traj_start / traj_len / traj_race_s so frame stacking can be built
per trajectory without crossing boundaries.

8 ms sources are folded to the env's 16 ms tick: two consecutive ticks are
merged when the Held+Pulse codec can represent both, otherwise the even tick
is used.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

import held_pulse

HERE = Path(__file__).resolve().parent


def tick_ms(data: dict, ticks: list[dict]) -> int:
    value = (data.get("timing") or {}).get("tickMs")
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    times = [float(t.get("timeMs", 0)) for t in ticks]
    deltas = [b - a for a, b in zip(times, times[1:]) if b > a]
    return int(round(statistics.median(deltas))) if deltas else 16


def expected_ms(data: dict, ticks: list[dict], tms: int) -> float:
    race = data.get("race") or {}
    for value in (race.get("raceMs"), data.get("finishTimeMs"),
                  (data.get("summary") or {}).get("finishMs"),
                  (data.get("timing") or {}).get("durationMs")):
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    times = [float(t.get("timeMs", 0)) for t in ticks]
    return (max(times) if times else 0.0) + tms


def adapt_ticks(data: dict) -> tuple[list[dict], int]:
    """Return ticks at the env's 16 ms resolution."""
    ticks = data["ticks"]
    tms = tick_ms(data, ticks)
    if tms >= 16:
        return ticks, tms
    held = {key: False for key in held_pulse.KEYS}
    out: list[dict] = []
    for i in range(0, len(ticks), 2):
        even = ticks[i]
        odd = ticks[i + 1] if i + 1 < len(ticks) else None
        options = []
        if odd is not None:
            options.append(list(even.get("edges") or []) + list(odd.get("edges") or []))
        options.append(list(even.get("edges") or []))
        chosen = None
        new_held = None
        for edges in options:
            try:
                _, new_held = held_pulse.states_from_edges(edges, dict(held))
                chosen = edges
                break
            except ValueError:
                continue
        if chosen is None:
            chosen = []
            _, new_held = held_pulse.states_from_edges([], dict(held))
        held = new_held
        out.append({"timeMs": float((odd or even).get("timeMs", even.get("timeMs", 0))),
                    "edges": chosen})
    return out, 16


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fingering", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=None)
    ap.add_argument("--geom-obs", action="store_true")
    ap.add_argument("--tolerance-ms", type=float, default=200.0)
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    workdir = args.workdir or (args.out.parent / (args.out.stem + "-work"))
    workdir.mkdir(parents=True, exist_ok=True)
    report: list[dict] = []
    kept: list[dict] = []

    for index, source in enumerate(args.fingering):
        data = json.loads(source.read_text(encoding="utf-8"))
        ticks, tms = adapt_ticks(data)
        expected = expected_ms(data, data["ticks"], tick_ms(data, data["ticks"]))
        tmp_json = workdir / f"{index:02d}.json"
        tmp_npz = workdir / f"{index:02d}.npz"
        tmp_json.write_text(json.dumps({
            "format": data.get("format"),
            "race": data.get("race", {}),
            "timing": {**(data.get("timing") or {}), "tickMs": 16},
            "ticks": ticks,
        }), encoding="utf-8")
        cmd = [sys.executable, str(HERE / "bc_collect.py"),
               "--fingering", str(tmp_json), "--out", str(tmp_npz)]
        if args.geom_obs:
            cmd.append("--geom-obs")
        if args.reference is not None:
            cmd += ["--reference", str(args.reference)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        entry = {"file": str(source), "name": source.name, "tickMs": tms,
                 "actions": len(ticks), "expectedMs": expected}
        if proc.returncode != 0:
            entry.update({"pass": False, "reason": (proc.stderr or proc.stdout)[-400:]})
            report.append(entry)
            print(f"FAIL {source.name}: {entry['reason'].strip()[-160:]}", flush=True)
            continue
        z = np.load(tmp_npz)
        done = z["done"].astype(np.float32)
        outcome = z["outcome"].astype(np.float32)
        race_ms = z["raceMs"].astype(np.float32)
        replay = float(race_ms[-1]) if len(race_ms) else float("nan")
        finished = bool(len(done) and done[-1] > 0 and outcome[-1] == 1)
        delta = abs(replay - expected)
        ok = finished and delta <= args.tolerance_ms
        entry.update({"samples": int(len(z["obs"])), "outcome": float(outcome[-1]),
                      "replayMs": replay, "deltaMs": delta, "pass": ok,
                      "reason": "" if ok else ("not finished" if not finished else "time mismatch")})
        report.append(entry)
        status = "KEEP" if ok else "DROP"
        print(f"{status} {source.name} tick={tms}ms actions={len(ticks)} samples={len(z['obs'])} "
              f"outcome={entry['outcome']:.0f} replay={replay / 1000:.3f}s "
              f"expected={expected / 1000:.3f}s delta={delta:.0f}ms", flush=True)
        if ok:
            kept.append({"source": source, "npz": tmp_npz, "replayMs": replay,
                         "expectedMs": expected, "samples": int(len(z["obs"]))})

    if not kept:
        print("no trajectory passed the finish/time filter", flush=True)
        return 1

    arrays: dict[str, list[np.ndarray]] = {key: [] for key in
                                           ("obs", "actions", "states", "timeMs", "reward", "done",
                                            "outcome", "progress", "raceMs")}
    traj_id: list[np.ndarray] = []
    starts: list[int] = []
    lengths: list[int] = []
    races: list[float] = []
    names: list[str] = []
    offset = 0
    for traj, item in enumerate(kept):
        z = np.load(item["npz"])
        n = len(z["obs"])
        starts.append(offset)
        lengths.append(n)
        races.append(item["expectedMs"] / 1000.0)
        names.append(item["source"].name)
        traj_id.append(np.full(n, traj, dtype=np.int32))
        for key in arrays:
            arrays[key].append(z[key])
        offset += n

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        **{key: np.concatenate(value) for key, value in arrays.items()},
        traj_id=np.concatenate(traj_id),
        traj_start=np.asarray(starts, dtype=np.int64),
        traj_len=np.asarray(lengths, dtype=np.int32),
        traj_race_s=np.asarray(races, dtype=np.float32),
        traj_name=np.asarray(names),
    )
    summary = {"out": str(args.out), "kept": len(kept), "total": len(args.fingering),
               "samples": int(sum(lengths)), "trajectories": report}
    report_path = args.report or args.out.with_suffix(".json")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"MERGED kept={len(kept)}/{len(args.fingering)} samples={sum(lengths)} -> {args.out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
