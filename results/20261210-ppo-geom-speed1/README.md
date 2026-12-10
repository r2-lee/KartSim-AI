# ppo-geom-speed1: self-play speed phase, 100.256 s (2026-12-10)

Geometry-only, 4-frame PPO chasing its own 142.576 s ghost. This phase took the
`ppo-geom-4` best from **142.576 s to 100.256 s** in 6 hours, with **0 collisions**
on the best run, and beat both prior references:

- `league1`: 106.05 s
- `m1b` (line-observation PPO): 108.42 s
- expert human fingering: 91.904 s (gap 8.35 s)

## Configuration

- initialisation: `runs/ppo-geom-4/best.pt` (142.576 s)
- self-play reference: the policy's own `00300-142.576s.ksv` converted to
  `ghost-142576.json` (142.576 s); `--ksv-time-reward 100`, no human line in the
  observation (geometry observation only)
- 4 frames (608 inputs), Held+Pulse, 16 ms decisions, geometry observation
- 160 envs, `--official 0.8`, RSI 0.2 / 1200 ticks, finish bonus 500
- `--lr 5e-5`, `--bc-weight 0.15` decayed over 3 h, `--bc-kl 0`, `--ema-tau 0.05`
- 6 h budget

## Results

| round | deterministic |
|---:|---:|
| 20 | 141.10 s |
| 40 | 136.38 s |
| 100 | 122.02 s |
| 140 | 118.62 s |
| 200 | 119.18 s |
| 400 | 112.74 s |
| 600 | 104.45 s |
| 800 | 103.74 s |
| 1000 | 101.25 s |
| 1080 | **100.26 s (best)** |
| 1200 | 101.02 s |
| 1400 | 100.90 s |
| 1480 | 100.51 s |

The best run (round 1080) had **0 collisions**, 27 boosters, 50% drifting and a
6.56 s final 500 m. The last 400 rounds are a stable 100.5-101.5 s band; every
logged evaluation finished two laps. EMA was consistently slower (about
100.6-101.0 s in the same band) and is only a smooth reference.

## Next

`ppo-geom-speed2` starts from this 100.256 s best with a new 100.256 s ghost,
`--bc-weight 0` and `--lr 3e-5` to push toward the 91.904 s expert.

## Files

- `ppo-geom-speed1.log`: full run stdout
- `progress.csv`: training progress
- `config.json`: run configuration

Checkpoints are excluded from the repository. The 100.256 s checkpoint is
`runs/ppo-geom-speed1/best.pt` on the training host.
