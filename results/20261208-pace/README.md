# 2026-12-08 Pace 对照实验

两组从 `league1/best.pt`（`--race` 106.05 s）出发、`KART_LINE_OBS=0` 的控制实验，用来判断修复 1000× 单位 Bug 后的 `pos` pace 和 102.5 s 专家目标是否能推动圈速。

## 结果

| run | 配置 | round 40 det / median | round 80 det / median |
|---|---|---:|---:|
| `control-stable`（见 [20261208-stageA](../20261208-stageA/control-stable/)） | time pace，ghost 105.456 s，official 1.0，lr 3e-5，EX 10/20 | 107.25 / 109.34 | 107.15 / 未完赛 |
| `pos-test` | **pos pace（单位已修）**，同一个 105.456 s ghost，其余同 control | 110.29 / 108.90 | 110.11 / 108.32 |
| `target102` | time pace，专家参考时间轴压缩到 102.5 s，其余同 control | 107.76 / 108.19 | 108.96 / 109.10 |

## 结论

- 修复后的 `pos` pace 没有优于 `time`：median 略好（108.3 vs 109.3），但 det 更差（110.1 vs 107.2）。它不能从 106.05 继续推进。
- 把专家目标从 91.888 s 拉到 102.5 s 也没有改善：det 107.76→108.96，median 108.19→109.10。
- 结合阶段 A 的 A3/control 和阶段 B，结论一致：**从 106.05 s 的 no-line checkpoint 继续做任何 PPO 微调，det 都停在 107–110，无法跨过 14 s 的跑法差距。**
- 下一步应是 91.904 fingering 的 **BC 预训练 + PPO**，而不是继续调 pace/lr。计划见 [docs/bc-pretrain-plan.md](../../docs/bc-pretrain-plan.md)。

## 文件

`pos-test/`、`target102/`：`config.json`、`progress.csv`、`train.log`。`target102` 的参考文件在 202 的 `selfdrive/ghosts/target-102.500.json`（由 `league.build_target` 生成，不随仓库分发）。
