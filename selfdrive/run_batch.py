#!/usr/bin/env python3
"""Self-referenced batch loop.

Bootstrap: from scratch, checkpoint gate reward + finish bonus, no KSV reference
(the 65 line inputs stay zero).  Once a complete 2-lap eval exists, build a
self reference from that single fastest run, reset the line-feature
normalization in best.pt, and resume with the self reference.  Afterwards,
update the self reference only when a faster complete run appears and at least
UPDATE_MIN_ROUNDS have passed since the last update.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "webclone" / "rl"
RUN = PACK / "runs" / "selfdrive"
DRIVER_LOG = ROOT / "selfdrive" / "batch.log"
TRAIN_LOG = ROOT / "selfdrive" / "train.log"
PY = Path(os.environ.get("KART_PYTHON") or sys.executable)
NODE_DIR = os.environ.get("KART_NODE_DIR", "")
NAME = "selfdrive"
BOOTSTRAP_MIN_ROUNDS = 100
BOOTSTRAP_MAX_ROUNDS = 200
UPDATE_MIN_ROUNDS = 100
POLL_SECONDS = 20

COMMON = [
    "--map", "village_R01", "--laps", "2", "--rules", "5",
    "--workers", "24", "--envs", "8", "--pipeline", "2",
    "--repeat", "2", "--episode-steps", "4000", "--official", "0.5",
    "--finish-aware", "--kart", "1636", "--mode", "个人",
    "--speed-version", "国服", "--speed-tier", "标准",
    "--lr", "0.0003", "--gamma", "0.997", "--lam", "0.95",
    "--clip", "0.2", "--entropy", "0.01", "--epochs", "4",
    "--minibatch", "4096", "--eval-every", "20", "--max-kl", "0.03",
    "--rollback-patience", "3", "--rollback-regression", "0.03",
    "--seed", "20261208", "--torch-threads", "16", "--inference-threads", "2",
    "--device", "cpu", "--hours", "48", "--checkpoint-reward",
    "--ksv-time-reward", "0", "--ksv-route-reward", "0",
    "--name", NAME,
]


def log(*parts: object) -> None:
    line = " ".join(str(part) for part in parts)
    print(time.strftime("%Y-%m-%d %H:%M:%S"), line, flush=True)
    DRIVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with DRIVER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")


def read_progress() -> list[dict]:
    path = RUN / "progress.csv"
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                row["round"] = int(row.get("round", ""))
            except (TypeError, ValueError):
                continue
            rows.append(row)
    return rows


def best_eval(rows: list[dict]) -> tuple[float, dict] | None:
    best: tuple[float, dict] | None = None
    for row in rows:
        if row.get("race_outcome") != "finished":
            continue
        try:
            seconds = float(row.get("race_s", ""))
        except (TypeError, ValueError):
            continue
        if best is None or seconds < best[0]:
            best = (seconds, row)
    return best


def record_time(path: Path) -> float:
    match = re.search(r"-([0-9.]+)s\.ksv$", path.name)
    return float(match.group(1)) if match else 1e9


def record_for(round_no: int, race_s: float) -> Path | None:
    folder = RUN / "records"
    candidates = sorted(folder.glob("*.ksv"))
    if not candidates:
        return None
    exact = [path for path in candidates if path.name.startswith(f"{round_no:05d}-")]
    if exact:
        return min(exact, key=record_time)
    return min(candidates, key=lambda path: abs(record_time(path) - race_s))


def start(resume: bool, reference: str | None) -> subprocess.Popen:
    command = [str(PY), "-u", "train.py", *COMMON]
    if resume:
        command.append("--resume")
    if reference:
        command += ["--ksv-reference", reference]
    log("START", "resume" if resume else "bootstrap", "reference", reference)
    environment = dict(os.environ)
    if NODE_DIR:
        environment["PATH"] = NODE_DIR + os.pathsep + environment.get("PATH", "")
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    output = TRAIN_LOG.open("ab")
    process = subprocess.Popen(
        command, cwd=str(PACK), env=environment, stdout=output, stderr=subprocess.STDOUT
    )
    log("trainer pid", process.pid)
    return process


def stop(process: subprocess.Popen) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    stop_file = RUN / "STOP"
    stop_file.write_text("", encoding="utf-8")
    log("STOP sentinel written; waiting for trainer")
    deadline = time.time() + 900
    while time.time() < deadline:
        if process.poll() is not None:
            log("trainer exited", process.returncode)
            break
        time.sleep(5)
    else:
        log("trainer did not exit within 900s; killing")
        process.kill()
    stop_file.unlink(missing_ok=True)
    log("trainer stopped")


def build_and_resume(rows: list[dict], best: tuple[float, dict]) -> str | None:
    race_s, row = best
    round_no = int(row["round"])
    ksv = record_for(round_no, race_s)
    if ksv is None:
        log("no record KSV for the best eval; abort")
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    reference = ROOT / "selfdrive" / f"ksv-ref-self-{stamp}.json"
    log("building self reference from", ksv, "race_s", race_s)
    subprocess.run(
        [str(PY), str(ROOT / "selfdrive" / "build_reference.py"), str(ksv), str(reference)],
        check=True,
    )
    shutil.copyfile(reference, PACK / reference.name)
    backup = ROOT / "selfdrive" / "backups" / f"best-{stamp}.pt"
    subprocess.run(
        [str(PY), str(ROOT / "selfdrive" / "reset_line_norm.py"), str(RUN / "best.pt"), str(backup)],
        check=True,
    )
    log("self reference ready:", reference.name)
    return reference.name


def main() -> int:
    RUN.mkdir(parents=True, exist_ok=True)
    log("batch driver started")
    process = start(False, None)

    best = None
    round_no = 0
    while True:
        time.sleep(POLL_SECONDS)
        rows = read_progress()
        if rows:
            round_no = int(rows[-1]["round"])
            best = best_eval(rows)
        if process.poll() is not None:
            log("trainer exited during bootstrap", process.returncode)
            return 1
        if best is not None and round_no >= BOOTSTRAP_MIN_ROUNDS:
            log("bootstrap ready at round", round_no, "best", best[0])
            break
        if round_no >= BOOTSTRAP_MAX_ROUNDS:
            log("bootstrap max rounds reached", round_no, "best", best[0] if best else None)
            break

    stop(process)
    if best is None:
        log("no complete 2-lap run during bootstrap; stopping")
        return 2

    reference = build_and_resume(rows, best)
    if reference is None:
        return 3
    last_update_round = round_no
    reference_time = best[0]
    process = start(True, reference)

    while True:
        time.sleep(POLL_SECONDS)
        rows = read_progress()
        if not rows:
            if process.poll() is not None:
                log("trainer exited", process.returncode)
                return 1
            continue
        round_no = int(rows[-1]["round"])
        best = best_eval(rows)
        if process.poll() is not None:
            log("trainer exited", process.returncode)
            return 1
        if (
            best is not None
            and best[0] < reference_time - 0.001
            and round_no - last_update_round >= UPDATE_MIN_ROUNDS
        ):
            log("new self best", best[0], "at round", round_no)
            stop(process)
            reference = build_and_resume(rows, best)
            if reference is None:
                return 3
            last_update_round = round_no
            reference_time = best[0]
            process = start(True, reference)


if __name__ == "__main__":
    raise SystemExit(main())
