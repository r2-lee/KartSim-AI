# 2026-12-08 阶段 A 实测结果

四组从 `league1/best.pt` 出发的 202 训练结果，用来验证“混合重置 + 奖励修复 + position pace”能否打破 106 s 平台。

## 结论

- 混合重置把 `episode_m=0` 的 round 从 control 的 **77.3%**（原 league1 为 29.1%）降到 **0–2.3%**，说明全环境同步发车的相位锁死确实存在并被打破。
- 但没有任何一组把圈速练回来：A1/A2 退化到 109–112 s，A3 的 median 稳定在 108.4 s，连完全复刻 league1 的 control 也只有 107.1 det / ~109 median。
- 用当前代码重新 `--race` 原始 `league1/best.pt`，仍是精确 **106.05 s**（见 `control-race-no-line.log`）。106.05 是真实的 deterministic 成绩，但也是多次 eval 的最小值；policy 的典型 det 本来就在 107–109。
- no-line self-play 从 106 继续练已到顶，瓶颈不是采样相位，而是信息（没有专家线）和物理上限。

## 运行列表

| 目录 | 配置 | 轮数 | `episode_m=0` | KL 中位 | eval |
|---|---|---:|---:|---:|---|
| `A1-aggressive` | official 0.35 + flying，lr 1e-4，entropy 0.001，pos pace，`--reset-ret-norm`（硬重置 1.0），EX 1/2 | 82 | 0.0% | 0.0029 | round 40: det 109.66 / median 109.55 / 9 col；round 80: det 112.05 / median 109.41 / 11 col |
| `A2-ret-var-prior` | A1 + `--ret-var-init 777567` | 49 | 0.0% | 0.0030 | round 40: det 112.35 / median 111.62 / 15 col |
| `A3-conservative` | official 0.75（无 flying），lr 3e-5，entropy 0.003，time pace，不 reset，EX 1/2 | 88 | 2.3% | 0.0011 | round 40: det 108.34 / median 108.40 / 8 col；round 80: det 110.56 / median 108.37 / 14 col |
| `control-stable` | league1 稳定配方：official 1.0，lr 3e-5，entropy 0.003，time pace，EX 10/20 | 88 | 77.3% | 0.0015 | round 40: det 107.25 / median 109.34 / 5 col；round 80: det 107.15 / median 未完赛 / 5 col |

> **重要修正（2026-12-08 追加）**：A1/A2 的 `KART_PACE_MODE=pos` 受 [ksv-reference.ts 线速度 1000× 单位 Bug](../../docs/106s-plateau-20261208.md) 影响，`refDelta≈0`，实际退化成纯距离奖励。它们不能作为 position pace 的有效实验，`ret_var=777567` 也不能作为该配方的先验。A3/control 使用 `time` pace，结论仍然有效。

`det` 是 deterministic 一场；`median` 是同一轮 5 场（1 det + 4 sampled）的中位数。

## 文件

每个运行目录：

- `config.json`：train.py 的完整参数（包含 init / ksv reference 的 202 绝对路径）；
- `progress.csv`：逐轮训练曲线和 eval 行；
- `train.log`：训练日志（含每轮 fps/KL/entropy 和 RACE 行）。

根目录：

- `control-race-no-line.log`：原始 `league1/best.pt`，`KART_LINE_OBS=0`，`--race` 精确 106.05 s；
- `control-race-line-init.log`：`league1-line-init.pt`，`KART_LINE_OBS=1`，同样 106.05 s。

## 复现

完整命令和代码改动见 [docs/106s-plateau-20261208.md](../../docs/106s-plateau-20261208.md) 与 [docs/fixes-20261208.md](../../docs/fixes-20261208.md)。

注意：这些结果来自 202（2× Xeon Silver 4214R，CPU only，20 workers × 8 envs，32 ms/决策）。不同 CPU/线程数会改变 fps，但不应改变同一 checkpoint 的 deterministic 圈速。
