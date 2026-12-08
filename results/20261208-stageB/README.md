# 2026-12-08 阶段 B 实测结果

两组从 `league1-line-init.pt` 出发的专家线实验。`league1-line-init.pt` 由 `prepare_line_init.py` 生成：线归一化 0/1、actor/critic 线输入列清零；已验证 `KART_LINE_OBS=1` 时 `--race` 仍精确 106.05 s。

## 结论（2026-12-08 修正）

- **`obsonly` / `warmup` 不是纯线观测实验**：它们的 config 里 `ksv_time_reward=0`，在 `checkpoint_reward=true` 下只剩过门 +5、冲线奖励和 wall/EX shaping，**没有 dense pace**。它们掉到 115–120 s 主要是失去速度激励，不能证明“65 维线观测本身有毒”。
- `lineonly` 保留了 `ksv_time_reward=100`，但目标从 105.456 s 换成 91.888 s（差 14.2 s），修复后的 `pos` pace 几乎每步都是大额 `aiDelta - refDelta < 0`；round 3 `value_loss=0.0453`，是 `obsonly`（0.0086）的 5.3 倍，说明旧 Critic 被目标跨度冲坏。它是“线观测 + 14 s 跨度 + 零权重 Adam”三重混杂，也不是纯线观测实验。
- `prepare_line_init.py` 的零权重初始化保住了 step 0 的 106.05；但 Adam 对零权重列会按 `g/sqrt(v)≈±lr` 迈步，微小梯度也能让 65×256 个线权重第一步走满 lr，这一点需要在后续 warmup 中显式处理（冻结或更小 lr 不够，最好监督预训练）。
- 目前能确定的只有：**从 no-line 106 s 策略直接接 91.9 s 专家 pace + 线观测会退化**。线观测本身是否可用，必须用 `KART_LINE_OBS=0` 的同目标对照和 102–103 s 的渐进目标来隔离。
- 下一步推荐：① 同 105.456 ghost，`KART_LINE_OBS=0`，`pos` vs `time`；② 把专家时间轴缩到 102–103 s 做 `pos` A/B；③ 用 91.904 fingering 做 BC 预训练 + PPO，而不是继续在 1.15 亿步 no-line checkpoint 上硬调。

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
