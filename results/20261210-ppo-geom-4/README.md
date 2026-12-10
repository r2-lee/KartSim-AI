# ppo-geom-4: geometry-only PPO, first finishes (2026-12-10)

This run is the first geometry-only KartSim policy that completes two laps **without the
human reference line**. It uses the 4-frame 608-input geometry BC checkpoint as the actor
initialisation, a demo BC cross-entropy anchor, and PPO with RSI. `bc_kl` is disabled so
PPO is free to leave the BC line; the demo CE only keeps the core controls.

## Headline

| item | result |
|---|---|
| first finish | round 180, **183.39 s** |
| best deterministic | round 300, **142.576 s** (2 laps, 7421 m) |
| fastest observed but unfinished | round 320, 115.46 s at 5662 m (noProgress, not a valid time) |
| training state at stop | 186.7 km/h, stalled 0, continuous finishes |
| reference | league1 106.05 s; m1b 108.42 s (both with the human line) |

The remaining gap to 106 s is mostly stability/consistency, not raw pace: round 320 shows
the policy can run at a 106 s pace but did not complete the second lap.

## Validation run (1.8 h, 160 envs)

- geometry observation (`KART_GEOM_OBS=1`, `KART_LINE_OBS=0`), 4 frames (608 inputs)
- BC init `bc-multi-geom-w018-256.pt` (1028.6 m closed loop)
- demo BC CE 0.4, decayed over 4 h; `--bc-kl 0`; `--ema-tau 0.05`
- RSI 0.5 / 1200 ticks, official 0.25, freeze actor 40 rounds, lr 3e-5, entropy 0.0005
- finish bonus 500, wall/rescue penalties from the native reward

| round | deterministic |
|---:|---:|
| 20 / 40 | 1029 m (BC held during freeze) |
| 60 | 978 m |
| 80 | 363 m |
| 100 | 565 m |
| 120 | **3006 m** |
| 140 | 3100 m |
| 160 | **6837 m** |
| 180 | **183.39 s (first finish)** |
| 200 | 169.42 s |
| 220 | 154.66 s |
| 240 | 160.67 s |
| 260 | 150.40 s |
| 280 | noProgress 145.92 s (6711 m) |
| 300 | **142.58 s (best)** |
| 320 | noProgress 115.46 s (5662 m) |
| 340 | 149.38 s |
| 360 | 149.09 s |
| 380 | 145.71 s |
| 400 | 147.17 s |

EMA evaluation was printed alongside but stayed slower than the main actor (for example
167.01 s at round 260, 161.65 s at round 240); it is only a smooth reference and is not
used for checkpoint selection.

## 6 h speed phase (stopped after 0.25 h)

Resumed from `best.pt` (142.576 s) with RSI 0.2 and official 0.8 (about 64% full starts,
16% RSI, 20% practice), freeze 0, same BC CE 0.4/4 h.

- round 320: 154.93 s (EMA 154.18 s)
- round 340: noProgress 153.15 s (6855 m)
- round 360: 151.41 s (EMA 168.85 s)

The phase was stopped at round 360 on request because it affected other experiments;
best remained **142.576 s**.

## Files

- `ppo-geom-4.log`: validation run stdout (rounds 1-400)
- `ppo-geom-4b.log`: 6 h resume stdout (rounds 301-372)
- `progress-validation.csv`: validation training progress
- `progress-resume.csv`: resume training progress
- `config.json`: configuration of the resume process

Checkpoints are not committed (the repository excludes `*.pt`). The 142.576 s checkpoint is
`runs/ppo-geom-4/best.pt` on the training host and can be published as a release asset if
needed.

## Reproduce

```bash
KART_DUAL_BOOST=assist KART_EXPERT_START=1 \
KART_RSI_ACTIONS=/home/<user>/KartSim/kart-train/selfdrive/bc-dataset/expert-93008-actions.u16 \
KART_RSI_PROBABILITY=0.2 KART_RSI_EPISODE_STEPS=1200 \
python -u train.py --map village_R01 --laps 2 --kart 1636 --held-pulse --repeat 1 \
  --frame-stack 4 --norm-clamp 10 --geom-obs --resume \
  --bc-data selfdrive/bc-dataset/multi-13-geom.npz --bc-weight 0.4 --bc-decay-hours 4 \
  --bc-kl 0 --ema-tau 0.05 --freeze-actor-rounds 0 --official 0.8 \
  --lr 3e-5 --entropy 0.0005 --finish-bonus 500 --workers 5 --envs 32 --hours 6 \
  --eval-every 20 --device cpu --name ppo-geom-4
```
