#!/usr/bin/env python3
"""Prepare a no-line checkpoint for expert-line fine-tuning, writing a new file.

A policy trained with KART_LINE_OBS=0 never sees the 65 line inputs, so their
running mean/variance collapse to 0 / ~0 and their first-layer weights stay at
initialization.  Turning line observation on with that checkpoint either
divides by ~1e-6 (exploding features) or injects random line weights.

This tool writes a copy with:
  * obs_mean[87:152] = 0, obs_var[87:152] = 1
  * actor.0/critic.0 weights for inputs 87..151 = 0

Zeroing the line columns makes the policy's output exactly equal to the
no-line policy at step 0 (line contribution is zero), so fine-tuning starts
from the known lap time instead of a random perturbation.  The weights learn
from the first gradients.

Usage:
  python prepare_line_init.py <no-line.pt> <line-init.pt>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

LINE_START = 87
LINE_END = 152


def main(source: Path, output: Path) -> None:
    if source.resolve() == output.resolve():
        raise SystemExit("output must differ from input: do not overwrite the checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, output)

    data = torch.load(output, map_location="cpu", weights_only=False)
    policy = data["policy"]
    mean, var = policy["obs_mean"], policy["obs_var"]
    if tuple(mean.shape) != (LINE_END,) or tuple(var.shape) != (LINE_END,):
        raise SystemExit(f"unexpected obs shapes: {tuple(mean.shape)} {tuple(var.shape)}")

    mean[LINE_START:LINE_END] = 0.0
    var[LINE_START:LINE_END] = 1.0
    zeroed = []
    for key, value in policy.items():
        if value.ndim == 2 and value.shape[1] == LINE_END:
            value[:, LINE_START:LINE_END] = 0.0
            zeroed.append(f"{key}{tuple(value.shape)}")
    if not zeroed:
        raise SystemExit("no 152-input first-layer weights found")

    torch.save(data, output)
    print(f"RESULT line init {output}")
    print(f"  obs_mean/var[{LINE_START}:{LINE_END}] = 0 / 1")
    print(f"  zeroed line columns: {', '.join(zeroed)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: prepare_line_init.py <no-line.pt> <line-init.pt>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
