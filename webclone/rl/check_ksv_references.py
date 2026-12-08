#!/usr/bin/env python3
"""Preflight check for packaged KSV references.

The 2026-12-07 incident: farm/pack and every worker slot held a 2-sample
"straight line" copy of 67a747ad5c82.json produced by the old ksv-route
t-vs-time bug. Training silently used it as the 152-dim line observation.
The checkpoint reference had the same class of problem: 123 gate-only points
made gapSpans cover the whole route, disabling the route reward.

Run before submitting any job that uses --ksv-reference:

    python3 rl/check_ksv_references.py

Exit code 0 = all active references pass; 1 = at least one hard failure.
The known-deprecated e5f1b1646f44 reference is reported as WARN and must not
be used; newmap.py/train.py reject any job that actually selects it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FARM = ROOT / "farm"
SELFDRIVE = ROOT.parent / "selfdrive"
GOOD_SAMPLES = 100
GOOD_67A_SAMPLES = 900
GOOD_CHECKPOINT_SAMPLES = 900
GOOD_CHECKPOINT_LINE = 1000
KNOWN_BAD_IDS = {"e5f1b1646f44"}


def check(path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        data = json.loads(path.read_text("utf-8"))
    except Exception as exc:
        return [f"{path}: cannot read: {exc}"], warnings
    if not isinstance(data, dict):
        return [f"{path}: not a JSON object"], warnings
    samples = data.get("samples")
    count = len(samples) if isinstance(samples, list) else 0
    first_move = data.get("firstMoveMs")
    line = data.get("line")
    line_count = len(line) if isinstance(line, list) else 0

    if count <= 2:
        message = (
            f"{path}: degenerate reference (samples={count}, firstMoveMs={first_move}); "
            f"expected >= {GOOD_SAMPLES} samples. This matches the ksv-route t-vs-time bug."
        )
        if any(bad in path.name for bad in KNOWN_BAD_IDS):
            warnings.append("known-deprecated, do not use: " + message)
        else:
            errors.append(message)
    if "67a747ad5c82" in path.name and (count < GOOD_67A_SAMPLES or not first_move):
        errors.append(
            f"{path}: stale 67a copy (samples={count}, firstMoveMs={first_move}); "
            f"expected >= {GOOD_67A_SAMPLES} samples and firstMoveMs > 0."
        )
    if "checkpoints" in path.name and (count < GOOD_CHECKPOINT_SAMPLES or line_count < GOOD_CHECKPOINT_LINE):
        errors.append(
            f"{path}: checkpoint reference is sparse (samples={count}, line={line_count}); "
            f"expected >= {GOOD_CHECKPOINT_SAMPLES} samples and >= {GOOD_CHECKPOINT_LINE} line points. "
            f"Rebuild it from the 91.904 dense trace."
        )
    if line_count < GOOD_SAMPLES:
        errors.append(f"{path}: line has only {line_count} points; expected >= {GOOD_SAMPLES}.")
    return errors, warnings


def main() -> int:
    paths = sorted({
        *FARM.glob("state/ksv-references/*.json"),
        *FARM.glob("pack/ksv-ref-*.json"),
        *FARM.glob("local-worker/pack/ksv-ref-*.json"),
        *FARM.glob("local-worker/*/pack/ksv-ref-*.json"),
        *SELFDRIVE.glob("ghosts/*.json"),
        *SELFDRIVE.glob("pack/ksv-ref-*.json"),
        *SELFDRIVE.glob("pack/runs/*/ksv-ref-*.json"),
    })
    if not paths:
        print("no KSV references found")
        return 0
    failures: list[str] = []
    warnings: list[str] = []
    for path in paths:
        errors, warns = check(path)
        status = "FAIL" if errors else ("WARN" if warns else "OK  ")
        print(status, path)
        for warning in warns:
            print("     ", warning)
        failures.extend(errors)
        warnings.extend(warns)
    if failures:
        print("\nPreflight failures:")
        for problem in failures:
            print(" -", problem)
        print("\nDo not submit a job until every FAIL above is fixed.")
        return 1
    if warnings:
        print("\nKnown-deprecated references (do not use):")
        for warning in warnings:
            print(" -", warning)
    print("\nAll active KSV references passed preflight.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
