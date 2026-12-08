#!/usr/bin/env python3
"""Reset the 65 reference-line feature normalization in a training checkpoint."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch


def main(checkpoint: Path, backup: Path) -> None:
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, backup)
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = data["policy"]
    mean, var = policy["obs_mean"], policy["obs_var"]
    if tuple(mean.shape) != (152,) or tuple(var.shape) != (152,):
        raise SystemExit(f"unexpected obs shapes: {tuple(mean.shape)} {tuple(var.shape)}")
    mean[87:152] = 0.0
    var[87:152] = 1.0
    torch.save(data, checkpoint)
    print(f"RESULT reset line normalization {checkpoint} (backup {backup})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: reset_line_norm.py <best.pt> <backup.pt>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
