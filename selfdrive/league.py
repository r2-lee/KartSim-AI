#!/usr/bin/env python3
"""Self-play ghost pool: train against past best KSVs, promote the policy's own best.

The observation stays line-free (KART_LINE_OBS=0); a ghost only changes the
reward reference, so switching ghosts cannot shift the policy's input.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "webclone" / "rl"
# Python that runs train.py; defaults to the interpreter running this script.
PY = Path(os.environ.get("KART_PYTHON") or sys.executable)
# Optional folder that holds the `node` binary (it was /home/<user>/node/bin on 202).
NODE = os.environ.get("KART_NODE_DIR", "")
GHOSTS = ROOT / "selfdrive" / "ghosts"
NAME = os.environ.get("KART_LEAGUE_NAME", "league2")
RUN = PACK / "runs" / NAME
# Starting checkpoint for the first segment. Override it with KART_LEAGUE_INIT.
INIT = Path(os.environ.get("KART_LEAGUE_INIT") or (ROOT / "selfdrive" / "backups" / "league2-init.pt"))
LOG = ROOT / "selfdrive" / "league.log"
STATE = ROOT / "selfdrive" / "league.json"
STOP = ROOT / "selfdrive" / "league.STOP"
MAX_SEGMENT_HOURS = 0.4
TOTAL_HOURS = 2.0
MARGIN = 0.3
DELTA = 0.3
EVAL_EVERY = 40
EVAL_RACES = 5
MIN_EVALS = 2
SPREAD_LIMIT = 2.0
REACH_TOL = 0.2
ADVANCE_MARGIN = 0.15
# Pick the fastest sample inside this window below the recent median; chasing a
# single 3 s outlier made the median policy chase noise.
CREDIBLE_FAST_MIN = 0.2
CREDIBLE_FAST_MAX = 1.2

# Stable 106.05 recipe (league1, 2026-12-07).  The 2026-12-08 fix-round
# presets (official 0.35 + flying-start, lr 1e-4, position pace) were tried in
# stage A and did not improve: A1 109.66 / A2 112.35 / A3 108.34-110.56 det at
# round 40-80, while the original checkpoint still races 106.05.  Keep this
# default for reproduction; see docs/fixes-20261208.md for the experiments.
COMMON = [
    "--map", "village_R01", "--laps", "2", "--rules", "5",
    "--workers", "20", "--envs", "8", "--pipeline", "2", "--repeat", "2",
    "--episode-steps", "4000", "--official", "1.0", "--finish-aware",
    "--kart", "1636", "--mode", "个人", "--speed-version", "国服", "--speed-tier", "标准",
    "--lr", "0.00003", "--gamma", "0.997", "--lam", "0.95", "--clip", "0.2",
    "--entropy", "0.003", "--epochs", "4", "--minibatch", "4096",
    "--eval-every", str(EVAL_EVERY), "--eval-races", str(EVAL_RACES),
    "--max-kl", "0.03", "--rollback-patience", "3", "--rollback-regression", "0.03",
    "--torch-threads", "12", "--inference-threads", "2", "--device", "cpu",
    "--hours", str(MAX_SEGMENT_HOURS), "--checkpoint-reward",
    "--ksv-time-reward", "100", "--ksv-route-reward", "0",
    "--low-speed-exceed-reward", "10", "--exceed-waste-penalty", "20",
    "--name", NAME,
]
ENV = {
    **os.environ,
    "KART_LINE_OBS": "0",
    "KART_FINISH_BONUS": "500",
    "KART_TIME_PENALTY": "0",
    "KART_SPLIT_WEIGHT": "0",
    "KART_PACE_MODE": "time",
}
if NODE:
    ENV["PATH"] = NODE + os.pathsep + ENV.get("PATH", "")


def log(message: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + message
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def progress_rows() -> list[dict]:
    path = RUN / "progress.csv"
    rows: list[dict] = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    row["round"] = int(row.get("round", ""))
                except (TypeError, ValueError):
                    continue
                rows.append(row)
    except OSError:
        pass
    return rows


def best_eval(rows: list[dict]):
    best = None
    for row in rows:
        if row.get("race_outcome") != "finished":
            continue
        try:
            seconds = float(row.get("best_s") or "")
        except (TypeError, ValueError):
            continue
        if best is None or seconds < best[0]:
            best = (seconds, row)
    return best


def record_for(round_no: int):
    folder = RUN / "records"
    exact = sorted(folder.glob(f"{round_no:05d}-*.ksv"))
    return exact[0] if exact else None


def fastest_record():
    """Fastest finished eval KSV in this run, including sampled-race records."""
    best = None
    folder = RUN / "records"
    for sidecar in folder.glob("*.json"):
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            seconds = float(data["seconds"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        ksv = sidecar.with_suffix(".ksv")
        if ksv.is_file() and (best is None or seconds < best[0]):
            best = (seconds, ksv)
    return best


def sampled_races(evals=10):
    """All sampled-race times of the last `evals` evaluations."""
    folder = RUN / "records"
    by_round = {}
    for sidecar in folder.glob("*.json"):
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if not data.get("sample"):
                continue
            seconds = float(data["seconds"])
            round_no = int(data.get("round") or 0)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        ksv = sidecar.with_suffix(".ksv")
        if ksv.is_file():
            by_round.setdefault(round_no, []).append((seconds, ksv))
    recent = sorted(by_round)[-evals:]
    return [item for round_no in recent for item in by_round[round_no]]


def typical_generation():
    """Fastest credible sample: the fastest sample 0.2-1.2 s below the recent median.

    A single outlier several seconds faster than the median is mostly luck and
    makes the policy chase noise; a target at the median itself gives no
    pressure.  Fall back to the fastest sample when the window is empty.
    """
    samples = sampled_races(10)
    if len(samples) < 3:
        return None
    times = [seconds for seconds, _ in samples]
    typical = statistics.median(times)
    credible = [item for item in samples
                if typical - CREDIBLE_FAST_MAX <= item[0] <= typical - CREDIBLE_FAST_MIN]
    best_time, best_path = min(credible or samples, key=lambda item: item[0])
    return {"typical": typical, "best": best_time, "spread": typical - best_time,
            "path": best_path, "best_path": best_path, "target": best_time}


def ghost_path(gen):
    return gen["best_path"]


def generation_ready(ghost_seconds):
    gen = typical_generation()
    if gen is None:
        return False
    return gen["typical"] <= ghost_seconds + REACH_TOL or gen["typical"] < ghost_seconds - ADVANCE_MARGIN


def eval_count():
    return sum(1 for row in progress_rows() if (row.get("race_outcome") or "").strip())


def ghost_time(path: Path) -> float:
    try:
        return float(json.loads(path.read_text(encoding="utf-8"))["timeMs"]) / 1000.0
    except (OSError, ValueError, KeyError, TypeError):
        return float("inf")


def build_ghost(ksv: Path):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = GHOSTS / f"ghost-{stamp}.json"
    done = subprocess.run(
        [str(PY), str(ROOT / "selfdrive" / "build_reference.py"), str(ksv.resolve()), str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if done.returncode != 0 or not out.is_file():
        log(f"ghost build failed for {ksv}: {(done.stdout + done.stderr).strip()[-300:]}")
        return None
    log(f"ghost built {out.name} time={ghost_time(out):.3f}s")
    return out


def build_target(base: Path, target_seconds: float):
    """A virtual pace target: compress the reference's time axis to target_seconds.

    The recorded KSV is the deterministic race, which can be slower than the
    policy's sampled median.  Scaling time (progress and line unchanged) gives
    the league a target that is always slightly ahead of the policy.
    """
    try:
        data = json.loads(base.read_text(encoding="utf-8"))
        base_ms = float(data["timeMs"])
        factor = target_seconds * 1000.0 / base_ms
        if factor <= 0:
            return None
        data["samples"] = [[round(float(t) * factor, 3), p] for t, p in data["samples"]]
        data["timeMs"] = int(round(target_seconds * 1000))
        data["finishSpeed"] = round(float(data.get("finishSpeed") or 0) / factor, 3)
        data["source"] = f"virtual target {target_seconds:.3f}s from {base.name}"
    except (OSError, ValueError, KeyError, TypeError):
        return None
    out = GHOSTS / f"target-{target_seconds:.3f}.json"
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"target built {out.name} time={ghost_time(out):.3f}s from {base.name}")
    return out


def pool():
    entries = []
    for path in GHOSTS.glob("*.json"):
        entries.append((ghost_time(path), path))
    return sorted(entries, key=lambda item: item[0])


def write_state(index, current, policy_best, gen, round_no=None, det=None):
    state = {
        "target": current.name, "targetTime": ghost_time(current),
        "policyBest": policy_best, "round": round_no, "det": det,
        "segment": index,
        "typical": gen["typical"] if gen else None,
        "spread": gen["spread"] if gen else None,
        "pool": [{"name": path.name, "seconds": seconds} for seconds, path in pool()],
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as error:
        log(f"league state write failed: {error}")


def start_segment(index: int, ghost: Path):
    command = [str(PY), "-u", "train.py", *COMMON, "--ksv-reference", str(ghost)]
    if index > 0 and (RUN / "last.pt").is_file():
        # Continue the segment's actual last state.  A bare --resume loads best.pt,
        # which drops every round since the last record and restarts Adam from the
        # old best.  train.py's own rollback still protects a genuinely regressed
        # policy.
        command.extend(["--resume", "--resume-last"])
    elif (RUN / "best.pt").is_file() and index > 0:
        command.append("--resume")
    else:
        command.extend(["--init", str(INIT)])
    segment_log = ROOT / "selfdrive" / f"league-seg{index:02d}.log"
    log(f"segment {index}: {ghost.name} ({ghost_time(ghost):.3f}s) -> {segment_log.name}")
    output = segment_log.open("ab")
    evals_before = eval_count()
    process = subprocess.Popen(command, cwd=str(PACK), env=ENV, stdout=output, stderr=subprocess.STDOUT)
    log(f"segment {index}: pid {process.pid}")
    launched = time.time()
    while process.poll() is None:
        time.sleep(10)
        if (time.time() - launched) / 3600.0 >= MAX_SEGMENT_HOURS:
            log(f"segment {index}: max length {MAX_SEGMENT_HOURS:g}h reached")
            break
        if eval_count() - evals_before >= MIN_EVALS and generation_ready(ghost_time(ghost)):
            log(f"segment {index}: typical generation reached; stopping for the next ghost")
            (RUN / "STOP").write_text("", encoding="utf-8")
            break
    process.wait()
    (RUN / "STOP").unlink(missing_ok=True)
    output.close()
    return process.returncode


def main() -> int:
    GHOSTS.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    if not INIT.is_file():
        log(f"missing init checkpoint {INIT}")
        return 1
    current = pool()[0][1] if pool() else None
    if current is None:
        log("no ghost references")
        return 1
    # The fastest recent sampled race is the target; the median stays diagnostic.
    # (The 2026-12-07 run used this "fastest" policy for league1/league2.)
    existing = best_eval(progress_rows())
    gen = typical_generation()
    selected = None
    if gen is not None:
        selected = build_ghost(ghost_path(gen))
        if selected is not None:
            log(f"new target {selected.name} ({ghost_time(selected):.3f}s; "
                f"typical {gen['typical']:.3f}, spread {gen['spread']:.3f})")
    if selected is not None:
        current = selected
    elif existing is not None and existing[0] - DELTA < ghost_time(current) - 1e-6:
        target = build_target(current, existing[0] - DELTA)
        if target is not None:
            current = target
    write_state(1, current, existing[0] if existing is not None else None, gen)
    started = time.time()
    index = 0
    while True:
        if STOP.exists():
            log("stop sentinel")
            break
        index += 1
        start_segment(index, current)
        rows = progress_rows()
        best = best_eval(rows)
        if best is None:
            log("segment had no finished eval; keeping the target")
            continue
        policy_best, row = best
        log(f"segment {index} done: best median {policy_best:.3f}s "
            f"(det {row.get('race_s')}, round {row.get('round')})")
        gen = typical_generation()
        selected = None
        if gen is not None:
            selected = build_ghost(ghost_path(gen))
            if selected is not None:
                log(f"new target {selected.name} ({ghost_time(selected):.3f}s; "
                    f"typical {gen['typical']:.3f}, spread {gen['spread']:.3f})")
        if selected is not None:
            current = selected
        else:
            desired = policy_best - DELTA
            if desired < ghost_time(current) - 1e-6:
                target = build_target(current, desired)
                if target is not None:
                    current = target
        log(f"target {current.name} ({ghost_time(current):.3f}s); gap {policy_best - ghost_time(current):+.3f}s")
        write_state(index, current, policy_best, gen, row.get("round"), row.get("race_s"))
        if (time.time() - started) / 3600.0 >= TOTAL_HOURS:
            log("league time budget reached")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
