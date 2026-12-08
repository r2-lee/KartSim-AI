# 2026-12-08 阶段 B 实测结果

两组从 `league1-line-init.pt` 出发的专家线实验。`league1-line-init.pt` 由 `prepare_line_init.py` 生成：线归一化 0/1、actor/critic 线输入列清零；已验证 `KART_LINE_OBS=1` 时 `--race` 仍精确 106.05 s。

## 结论

- **只开线观测就会退化**：`obsonly`（`ksv-time-reward=0`、`ksv-route-reward=0`）round 40 det 115.07 / median 110.56，round 80 116.75 / 116.75，碰撞 20→58。
- **低 lr 也救不回来**：`warmup` 把 lr 降到 1e-5、参考奖励全关，round 40/80/120/160 的 det 仍是 116.14 / 112.77 / 114.61 / 120.64，碰撞升到 71。
- 加专家 pace（`lineonly`，`ksv-time-reward=100`、route 0）round 40 det 113.66 / median 110.06，碰撞 29。
- 线权重从 0 开始虽然保证了起点 106.05，但 PPO 在只有 checkpoint/pace 奖励时无法稳定学出有用的线特征；65 个新输入变成噪声，策略被推坏。当前配置不能继续，需要冻结线权重、监督式预训练或更小的输入/课程，而不是继续调 lr。

## 运行列表

| 目录 | 配置 | 轮数 | eval |
|---|---|---:|---|
| `lineonly` | `KART_LINE_OBS=1`，`KART_PACE_MODE=pos`（单位已修），`--ksv-time-reward 100 --ksv-route-reward 0`，official 1.0，lr 3e-5 | 61 | round 40: det 113.66 / median 110.06 / 29 collisions |
| `obsonly` | 同上，但 `--ksv-time-reward 0 --ksv-route-reward 0`（只开线观测） | 85 | round 40: det 115.07 / median 110.56 / 20 collisions；round 80: 116.75 / 116.75 / 58 collisions |
| `warmup` | 同 `obsonly`，lr 1e-5 | 199 | round 40: 116.14 / 111.50 / 40；80: 112.77 / 111.22 / 31；120: 114.61 / 112.40 / 42；160: 120.64 / 115.94 / 71 |

## 进度轴说明（重要）

AI 日志里的 `episode_m=7422` 是 **RlEnv 的 chord 轴**（`base += chord`），而 `routeProgress`、KSV 参考和线观测用 **section-length 轴**：

- `village_R01-sections.json` 61 段长度总和 = **3454.97 m/lap**，两圈 **6909.9 m**；
- `league1/best.pt` 的 `--race` 报告 7422 m 是 chord 轴，不是参考轴；
- 专家/ghost 参考的 `finishProgress≈6909.5` 与 section-length 轴一致。

所以 7422 vs 6909.5 **不是捷径、不是投影错误、也没有最后 512 m 无引导**；两个数字不能直接相减。

## 文件

每个目录：`config.json`、`progress.csv`、`train.log`。完整报告见 [docs/106s-plateau-20261208.md](../../docs/106s-plateau-20261208.md) 和 [docs/fixes-20261208.md](../../docs/fixes-20261208.md)。
