#!/usr/bin/env python3
"""Build a kart-ksv-reference-v1 from an eval KSV using ksv-info + ksv_reference."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "webclone"
CLIENT = WEB / "KartSim-src" / "client"
SECTIONS = ROOT / "selfdrive" / "village_R01-sections.json"
NODE = os.environ.get("KART_NODE", "node")


def build(ksv: Path, out: Path) -> dict:
    ksv_info = CLIENT / "ksv-info.mjs"
    if not ksv_info.is_file():
        raise SystemExit(f"missing {ksv_info}; run scripts/setup_env.py first")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        stamps = Path(tmp.name)
    try:
        proc = subprocess.run(
            [NODE, str(CLIENT / "ksv-info.mjs"), str(ksv), "village_R01", str(stamps)],
            cwd=str(CLIENT), capture_output=True, text=True, check=True,
        )
        match = re.search(r"time=([0-9.]+)", proc.stdout)
        if not match:
            raise RuntimeError("ksv-info did not report a time:\n" + proc.stdout[:2000])
        best_ms = int(round(float(match.group(1)) * 1000))
        stamp_list = json.loads(stamps.read_text("utf-8"))
        sections = json.loads(SECTIONS.read_text("utf-8"))["sections"]
        sys.path.insert(0, str(WEB / "rl"))
        import ksv_reference
        ref = ksv_reference.build("village_R01", ksv.name, best_ms, stamp_list, sections)
        out.write_text(json.dumps(ref, ensure_ascii=False, separators=(",", ":")), "utf-8")
        print(
            f"RESULT reference {out} samples={len(ref['samples'])} line={len(ref['line'])} "
            f"timeMs={ref['timeMs']} firstMoveMs={ref['firstMoveMs']} finishProgress={ref['finishProgress']}"
        )
        return ref
    finally:
        stamps.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: build_reference.py <run.ksv> <out.json>")
    build(Path(sys.argv[1]), Path(sys.argv[2]))
