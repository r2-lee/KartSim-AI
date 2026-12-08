# 结果与分析

数据来源：202 上 `selfdrive/pack/runs/*/progress.csv`、`records/*.ksv`、`config.json`，以及 2026-12-07 的实际训练日志。本目录只保留了 `league1` / `league2` 的 CSV/日志/配置；checkpoint 在 `best.pt`（约 2.1 MB，未入 git）。`results/*/config.json` 里的 `ksv_reference` 等绝对路径是 202 训练机上的原始记录，在别的机器上不能直接复用。

## 1. 总表

| run | 配置 | 最好 det | 最好中位 | 最好单场 | 备注 |
|---|---|---:|---:|---:|---|
| `league1` | no-line self-play，eval 3 场，EX 10/20 | **106.05 s** | 106.46 s | 105.456 s | 当前 deterministic 最好；state best 106.464，round 2800 |
| `league2` | no-line self-play，eval 5 场 + det 判据 + 时机奖励 | 106.256 s | 106.56 s | **105.248 s** | 单场略好，det/中位比 league1 慢 |
| `long-w100` | 带 134.304 自参考线，dense pace 100，lr 3e-5，2 h | 110.21 s（页面 min det；best.pt 那轮 113.36） | **109.104 s** | — | 旧的 line 路线基线 |
| `long-w50` | 同上，pace 50 | 128.05 s | 114.768 s | — | |
| `nl-pace` | no-line，official 1.0，pace 100，0.4 h | 126.10 s | 126.192 s | — | league 的 init；no-line 转身 |
| `nl-time` | 直接时间目标（-0.5/决策 + 冲线 5000），gamma 0.9999 | 137.36 s | 142.256 s | — | 失败：常数时间惩罚 + 冷启动 critic 崩 |
| 历史 `line` job | 专家线时代的 98.416 | — | **98.416 s** | — | 旧任务；退化 2-sample 参考，不是纯 self-play |
| 专家 | 91.904 fingering / KSV | — | **91.904 s** | — | 5744 ticks × 16 ms；参考上界 |

与 league1 det 的差距：

| 对照 | 时间 | 差距 |
|---|---:|---:|
| league1 det | 106.05 | — |
| league2 det | 106.256 | +0.206 s |
| 旧 long-w100 中位 | 109.104 | +3.054 s |
| bootstrap | 134.304 | +28.254 s |
| AI 历史最好 | 98.416 | −7.634 s |
| 专家线 | 91.904 | −14.146 s |

## 2. 时间线

1. **bootstrap（`selfdrive`）**：从零、无参考线，每门 +5 / 冲线 +500。eval 20/40/80：**161.14 → 149.30 → 134.304**；碰撞 76 → 51 → 18。变快主要来自“学会完赛 + 少撞”，不是显式速度奖励。
2. **阶段 2 v4（`selfdrive2`）**：从 134.304 `--init`，round 40 到 **133.248**；round 43 换自参考线 + 原地 reset 65 维归一化后崩：135.89 → 144.77 → 164.05 → noProgress，三次 rollback。`selfdrive3` 用被 reset 覆盖的 best.pt 初始化（归一化错配），134.08 → 136 → 142 → 147，rollback。
3. **修复 + `long-w100`（line）**：用 `backups/best2-*.pt` 恢复真正的 133.248 权重 + 真实归一化；修复 official split 锚点 -480 ms；累计 split 换成 dense pace；lr 1.5e-4 → 3e-5；eval 5 场中位数。`long-w50` / `long-w100` 从 133.248 出发：
   - `long-w50` best 中位 **114.768**。
   - `long-w100` best 中位 **109.104**（round 2840，det 113.36；页面 min det 110.21）；round 200 后出现 noProgress，平台。
4. **`nl-pace`（no-line 对照）**：从 `backups/best-134.304-retreset.pt` 出发，`KART_LINE_OBS=0`，official 1.0，pace 100，0.4 h。best 中位 **126.192**；证明线观测不是必需。
5. **`nl-time`（纯时间目标）**：从 134.304 出发，-0.5/决策 + 冲线 5000，gamma 0.9999，重置 ret_var。137.36/142.26 → 143.81/152.02 → noProgress 105.95，68 碰撞；**失败**。
6. **自博弈 league（突破）**：从 `nl-pace/best.pt`（127.904）出发，ghost 池、no-line、dense pace 100、EX 10/20、lr 3e-5、official 1.0。
   - `league1`：127.904 → 124.416 → 120.88 → 116.0 → 110.56 → 108.2 → **106.46 中位 / 106.05 det / 105.456 单场**；2 h 预算结束。
   - `league2`：从 league1 106.464 `--init`，5 场 eval + det 判据 + 时机奖励；best **106.256 det / 106.56 中位 / 105.248 单场**；det/中位没超过 league1。

## 3. league1 逐代（从 127.904 起）

| 阶段 | ghost | 结果 |
|---|---:|---|
| init / 第 1 代 | 127.616 | best 中位 124.416（−3.5 s） |
| 第 2 代 | 118.768（最快 sample） | 116.0–120.9；出现 113.04 离群 |
| 中段 | 113.04 / 110.8 | 108.2–110.6 |
| 后段 | 105.456 | 106.46 中位 / **106.05 det** / 105.456 单场 |
| 结束 | — | 2 h 预算到；best.pt state 106.464（det 106.05） |

`league2`（从 106.464 起，5 场 + 时机奖励）：

| 阶段 | 结果 |
|---|---:|
| segment 1 | det 106.94 / 中位 106.77 |
| segment 2 | det 106.384 / 中位 106.56 |
| segment 3–4 | det **106.256** / 中位 106.56 / 单场 **105.248** |
| 结论 | 单场略好，**det/中位仍比 league1 慢**；时机奖励没有转化为 det |

## 4. det / 中位 / 单场

- **det**：deterministic argmax 的一场比赛，部署/榜单真正使用的成绩。当前最好 **106.05**（league1）。
- **中位**：一次 eval 的 5 场（1 det + 4 sampled）中位数；反映策略典型表现。当前最好 **106.46**（league1）。
- **单场**：sampled race 的最快一场；反映尾部能力。当前最好 **105.248**（league2）。
- 当前差距：det 106.05 ↔ 单场 105.248 约 0.80 s；中位 106.46 ↔ 单场 105.248 约 1.21 s。
- sampled 中位和 det 可以差 1–6 秒（league2 det 106.94 时中位 106.77；league1 det 106.05 时中位 106.46）。**不要拿 sampled 中位当作 det 成绩。**

## 5. EX / drift / boost 统计

最新 driver（league2）：

```text
space_presses=900+   space_held=1700+   exceeds=20
boosters=26–27       mini_boosts=9–11    drifting=33–35%   collisions=5–8
```

- 策略**一直按住空格**（1700 决策保持、900 次按下），但 EX 实际只触发 **20 次**——EX 是触发限制在决定何时生效，不是学会了时机。
- 时机奖励加入后，`drifting` 从 17% 升到 33–35%，booster 27、小喷 9–11；但 det/中位没有改善（league2 det 106.256 略慢于 league1 106.05）。
- 结论：**drift retention 2 可能过度鼓励漂移**；EX/gauge/mini/start 的奖励没有转化成圈速。下一轮应回退/降权 drift retention 和 gauge-full drift penalty，只保留 EX useful/waste 的小权重，或把时机奖励改成“速度增益”型。

## 6. 平台原因

纯 self-play 在 106 附近平台；fps 稳定 13–15k，训练没有坏，是目标/信息/物理的上限。

1. ghost 是“最快单场”，是分布尾部/运气；policy 中位追不上尾部，梯度变成方差。
2. best 是很多次 eval 的最小值，有选择偏差；最近中位在 107–108，best 106.05–106.26。
3. no-line 87 维没有专家线的走线/速度/曲率信息；最后几秒需要这些。
4. PPO/gamma 0.997 的视野约 10.7 s，最后 15 秒的精细操作梯度弱；EX/boost/drift 的跨期信用分配也难。
5. 物理上限：当前约 245 km/h 平均，专家约 290 km/h。

**结论：继续同样的 self-play + 时机奖励，大概率停在 100–102；要 98.4/91.9，必须用 expert-line fine-tune。**

## 7. 下一步

1. **Expert-line fine-tune（最优先）**：从 league1/best（106.05）或 league2/best（106.256）出发；用 91.904 的 920 点专家线作为观测线 + 奖励参考；保留 checkpoint + dense pace + EX；lr 3e-5；official 1.0；eval 5/det；目标 98–100。先做短 A/B：line obs on/off；reward reference 91.904 vs 106 自参考。
2. **时机奖励回退/降权**：关闭 drift retention / gauge-full drift penalty；保留 EX 小权重；或改成速度增益型。
3. **eval 保持 5 场 + det 判据**。
4. **ghost 目标**：用“最快可信（典型 −2 s 内的最快）”或“best 中位 −0.3”，不要用 105.4/105.2 的离群最快。
5. **201 暂不接入**；先测 202 update/sim 占比。
6. **导出/榜单**：确认 `.pt` → `kart-ai-live-trajectory-v1` 的完整链路（`fingering.py` / `fingering_sim.py`、16 ms、8 MiB/37500 tick 限制）；no-line 87 维前缀导出已可工作。
