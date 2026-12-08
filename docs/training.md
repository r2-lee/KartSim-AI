# 训练方法

本文是 2026-12-07 轮次的训练配方与实现细节，数据来自 202（`ndsc@192.168.218.202`）上的实际代码、日志和 checkpoint。完整背景见根目录 [HANDOVER_AI_TRAINING.md](../HANDOVER_AI_TRAINING.md)。

## 1. 运行链路

```text
train.py（Python PPO learner）
  -> 多个 node env-server.mjs（TypeScript/JS 物理，KRL1 二进制协议）
  -> runs/<name>/progress.csv、log.txt、best/last/eval/farthest.pt、records/*.ksv
```

- 环境侧：`webclone/bench/kartenv.ts`（物理封装）、`kartrl.ts`（RL 环境与奖励）、`env-server.ts`（协议服务）。
- 学习侧：`webclone/rl/train.py`（PPO、eval、race、driver）。
- 自博弈：`selfdrive/league.py` 调 `train.py`，每代用 eval KSV 生成新 ghost。

## 2. 观测：152 维（本轮用 no-line 变体）

| 区间 | 维度 | 内容 |
|---|---:|---|
| 0..32 | 33 | 车辆状态：速度/横速/角速度/yaw、漂移、gauge、nitro、boost、phase、wall、instantGauge/active/usable、charger、倒计时窗口、上一动作 5 维、airborne |
| 33..57 | 25 | 5 个前方 gate × 5 维：前向/右向偏移、Δy、gate 法向·前/右 |
| 58..79 | 22 | 11 条射线 × 2 维（-90..90°，命中距离/落差） |
| 80..81 | 2 | 最后一圈标志、到终点距离 / 1000 |
| 82..86 | 5 | gap：起步窗口、小喷窗口、EX 可用、N2O 溢出、漂移线质量 |
| 87 | 1 | 参考线存在标志（1/0） |
| 88..151 | 64 | 16 个未来参考点 × 4 维（前向偏移/100、右向偏移/100、速度/60（0..6，覆盖 0–360 km/h）、曲率×10，步长 10 m） |

**本轮的关键是 `KART_LINE_OBS=0`**：87..151 恒 0。原因：

- 134.304 的旧线对 106 的策略已经太慢，65 维线输入是过时/噪声提示；
- 换线会改变输入分布，`selfdrive2` 的崩溃已证明风险；
- no-line 的 87 维基础观测与面板 live driver 对齐；训练后可以把第一层截成 87 列导出，线列输入恒 0，数学等价。

## 3. 动作：96 组合 / 13 logits

```text
HEADS = [4, 3, 2, 2, 2]
steer:  none / left / right / both
accel:  none / forward / reverse
drift, boost, exceed(EX)

actor 输出 13 个 logits（各头独立 softmax）
steer != 3: id = steer + 3*accel + 9*drift + 18*boost + 36*exceed   # 0..71
steer == 3: id = 72 + accel + 3*drift + 6*boost + 12*exceed         # 72..95
```

动作 ID 是模型/物理契约，**只能追加，不能重排**。

## 4. 物理与决策

- 物理子步 **2 ms**；16 ms 是 AI tick；`--repeat 2` = **32 ms/决策**。
- `repeat` 会缩放 `gamma=0.997**scale`、`lam=0.95**scale`、`episode_steps/rollout`。
- 2 圈；61 个主循环 section/gate；kart 1636；模式 个人 / 国服 / 标准。
- `finishAware=true` 写死在 env-server；不要传 `--no-finish-aware`。

## 5. 奖励（本轮实际配方）

`--checkpoint-reward` 会**整体替换**基础 progress/wall 奖励，最终为：

```text
每个门（61 门/圈，有序、只向前、每圈一次）: +5
完整冲线（official、有 reference）: +500
冲线时间: +1.0 × (ref.timeMs - raceMs) / 1000
dense pace（每个决策）: +0.05 × ksv_time_reward × (aiDelta - refDelta)
  aiDelta  = 本决策车辆前进的 route 米数
  refDelta = 同一 32 ms 参考/ghost 前进的米数（progressAt）
  cap      = repeat × 0.016 × 120 ≈ 3.84 m/决策，防捷径跳变
  ksv_time_reward = 100
EX / 时机 shaping：
  exceed useful gain 10 × 0.4 s 内 km/h 增益；exceed waste penalty 20
  gauge 10；mini-boost 50；start boost 50；drift retention 2；gauge-full drift penalty 10
fall -5 / stall -3 / rescue -0.125；wall 0.4；无碰撞惩罚
累计 split weight = 0；ksv_route_reward = 0
```

**实现细节（必须知道）：**

- checkpoint 模式 `reward = checkpointReward` **整体替换**，所以 gauge/mini/start/drift/EX 的 shaping 必须加到 `checkpointReward` 里；`kartrl.ts` 里用 `shaping` 变量合并后加入。
- official split 锚点不能用 reset 时的 `lastRaceMs`（倒计时 -480 ms）；改用 `split - raceMs`。
- 累计 split 奖励不是 lap time 的单调函数（132.93 s 比 133.25 s 快，但累计 split 更低），所以用 dense pace，不用累计 split。
- 冲线 500 在 100+ 秒处被 `gamma=0.997/32ms` 折扣到几乎 0（视野约 10.7 s），真正推动速度的是 dense pace，不是终局奖励。

## 6. PPO

| 项目 | 值 |
|---|---|
| actor | 152 → 256 → 256 → 13，约 213k 参数 |
| critic | 152 → 256 → 256 → 1 |
| rollout | 256 decisions/env |
| envs | 20 workers × 8 envs = 160 |
| threads | 12 torch / 2 inference，`--pipeline 2` |
| lr | 3e-5 |
| gamma / lam | 0.997 / 0.95 |
| clip / epochs / minibatch | 0.2 / 4 / 4096 |
| max_kl / entropy / eps | 0.03 / 0.003 / 1e-5 |

- 奖励按 running discounted-return std 缩放（`scaled = reward / sqrt(ret_var)`）；全局梯度范数裁剪 0.5。
- `--init`：只加载权重 + `obs_mean/var`，保留 `ret_var/ret_count`，计数器清零。
- `--resume`：恢复 policy + optimizer + state，强制 repeat/heads/观测布局。
- `--resume` 不能切 `--repeat`；要改只能 `--init`。

## 7. Episode 与 eval

- `officialProb=0.25` 默认；本轮 `--official 1.0`（全部从起点正式发车）。
- official reset：30 ticks（480 ms）倒计时，`startAt = now + 480ms`，race clock 从 GO 起算。
- practice（本轮基本不用）：随机 section、横向 ±2.5 m、朝向 ±0.15 rad、60 s 偏移时钟。
- eval 每 40 轮；1 场 deterministic + 4 场 sampled（`--eval-races 5`）。
- **`best.pt` / rollback 只看 deterministic 那场**；中位数只做诊断。
- 每次 eval 录 4 场 sampled 的 KSV（`records/<round>-<time>s-s<i>.ksv` + sidecar）；det 的 KSV 是 `records/<round>-<det>s.ksv`。
- 每 20/40 轮先写 `last.pt`、复制 `eval.pt`，再跑 eval；`best.pt` 只在新 det 更好时写；连续 3 次实质回退 rollback 到 best.pt 并 lr 减半。

成绩口径：

- **det**：deterministic argmax 的一场比赛，部署/榜单使用；
- **中位**：一次 eval 的 5 场中位数，反映典型表现；
- **单场**：sampled race 最快一场，反映尾部能力。

sampled 中位和 det 可以差 1–6 秒，**不要拿 sampled 中位当 det 成绩**。

## 8. 参考线 / ghost

参考 JSON（`kart-ksv-reference-v1`）来自一次完整 KSV：

```json
{
  "samples": [[race_time_ms, progress_m], ...],   // 每 100 ms
  "line":    [[progress, x, z], ...],             // 每约 2 m
  "firstTimeAt": "...", "progressAt": "...", "pointAt": "...",
  "speedAt": "...", "curvatureAt": "..."
}
```

用途：

- 65 维线观测（no-line 时恒 0）；
- 奖励时钟：`firstTimeAt`（split，本轮关闭）、`progressAt`（dense pace，本轮主用）。

原则：

- 用一次完整的 2 圈做参考，不要逐门拼最快；
- 观测线必须固定，不要中途换线/重置归一化；
- 参考必须通过 `webclone/rl/check_ksv_references.py` 的 preflight（samples ≥ 900、firstMoveMs > 0、line ≥ 1000）。

## 9. 自博弈 league

脚本：[`selfdrive/league.py`](../selfdrive/league.py)。

```text
ghost 池：selfdrive/ghosts/*.json（来自 eval 的 det/sampled KSV；也可有虚拟 target）
每代：
  train.py --resume（或 --init），--ksv-reference <ghost>，--hours 0.4，eval 5 场
  监控 progress/records；达到上限或 generation_ready 后 STOP
  读最近 10 次 eval 的 sampled KSV
  选最快样本当下一只 ghost
  build_reference.py <ksv> ghost.json
  write_state -> selfdrive/league.json
```

目标选择的演化（重要教训）：

1. 最快样本（`fastest`）：推动 127→108，但会出现 110.8/113.0 的单场离群点，policy 中位追不上。
2. 中位数/典型（`typical`）：目标经常落在 policy 后面（116.8 对 116.6），**没有压力，平台**。
3. 可信最快（典型 −2.0 s 窗口内的最快）：目标 115.984，median 116.592→116.016，有效。
4. 最终用户要求回到**最快样本**：league1 106.05 det / 106.46 中位，league2 106.256 det / 106.56 中位 / 105.248 单场。
5. 结论：**最快样本只在“只比当前快 0.5–1 s”时好；离群 3 s 以上会拖慢中位**。下一轮建议“最快可信”或“best 中位 −0.3”，不要用全局最快。

`league.py` 的 `NAME / INIT / EVAL_RACES / MAX_SEGMENT_HOURS / TOTAL_HOURS` 在顶部；这些在本仓库里可用环境变量覆盖（见 README）。`--resume` **不会**恢复 KSV/reward 参数，每代必须重新传 `--ksv-reference` 和奖励参数。

## 10. 最终配方

league1（当前 det 最好；这是 202 上 league 每代的命令，`--resume` 要求该 run 已有 `last.pt`；第一次从 `--init` 起步）：

```bash
cd webclone/rl
PATH=/path/to/node/bin:$PATH \
KART_LINE_OBS=0 KART_FINISH_BONUS=500 KART_TIME_PENALTY=0 KART_SPLIT_WEIGHT=0 \
python -u train.py \
  --map village_R01 --laps 2 --rules 5 \
  --workers 20 --envs 8 --pipeline 2 --repeat 2 \
  --episode-steps 4000 --official 1.0 --finish-aware \
  --kart 1636 --mode 个人 --speed-version 国服 --speed-tier 标准 \
  --lr 0.00003 --gamma 0.997 --lam 0.95 --clip 0.2 --entropy 0.003 \
  --epochs 4 --minibatch 4096 --eval-every 40 --eval-races 3 \
  --max-kl 0.03 --rollback-patience 3 --rollback-regression 0.03 \
  --torch-threads 12 --inference-threads 2 --device cpu --hours 0.4 \
  --checkpoint-reward --ksv-time-reward 100 --ksv-route-reward 0 \
  --low-speed-exceed-reward 10 --exceed-waste-penalty 20 \
  --name league1 --resume --ksv-reference /abs/path/ghosts/<ghost>.json
```

league2 与 league1 的差异：

```text
--eval-races 5
--gauge-reward 10 --mini-boost-reward 50 --start-boost-reward 50
--drift-retention-reward 2 --gauge-full-drift-penalty 10
--init /abs/path/league1/best.pt
```

模型：`runs/<name>/best.pt`；配置：同目录 `config.json`。

## 11. 训练速度 / 资源

- 20 workers × 8 envs / 12 torch threads：**13–15k fps**（round 口径），sim 20–25%、update 44–50%，其余约 30% 是 action 推理/通信。
- 12 workers × 8 envs / 8 threads：约 10–11k fps。
- 24 workers × 8 envs / 16 threads：14.4–15.9k fps。
- 202 还有其他任务；load 25 时训练仍能跑，但 wall-clock/eval 变慢。
- **201 GPU 不加速物理**：201 只有 GPU 空闲，双机 32-env 实测 sim 92–93%、update 1–2%、GPU 1–2%；双机整体比 202 CPU 慢 30%。除非 update 成为明确瓶颈，否则不要用 201。

## 12. 失败/无效路线（不要重复）

- **`nl-time` 纯时间目标**（-0.5/决策 + 冲线 5000，gamma 0.9999）：137.36/142.26 → 崩塌。常数时间惩罚没有动作级信用分配，critic 冷启动，策略学会“结束 episode 省时间成本”。
- **累计 split 奖励**：不是 lap time 的单调函数，会学偏；改用 dense pace。
- **最快离群 ghost**：目标比 policy 快 3 s 以上时，中位追不上，梯度变成方差。
- **drift retention 过高**：把 drifting 从 17% 推到 33–35%，但 det/中位没有改善；下一轮建议关闭或降权。
- **lr 1.5e-4**：会打散 133.25 的尖峰策略；3e-5、entropy 0.003 才稳。
- **换观测线 + 重置归一化**：`selfdrive2` round 43 换线后 60/80/100/120 连崩；观测线必须固定。
- **`reset_line_norm.py` 原地覆盖 best.pt**：会抹掉真实的 65 维归一化；只写副本，`--init` 用带真实归一化的备份。

## 13. 下一步（按优先级）

1. **Expert-line fine-tune（最优先）**：从 league1/league2 best 出发，用 91.904 的 920 点专家线做观测/奖励参考；先做短 A/B（line obs on/off；reward reference 91.904 vs 106 自参考）；目标 98–100，不要一上来追 91.9。
2. **时机奖励回退/降权**：先关 `--drift-retention-reward` 和 `--gauge-full-drift-penalty`；保留 EX useful/waste 小权重；或改成“速度增益”型。
3. **eval 保持 5 场 + det 判据**。
4. **ghost 目标**：用“最快可信（典型 −2 s 内的最快）”或“best 中位 −0.3”，不要用离群最快。
5. **201 暂不接入**；先测 202 update/sim 占比。
6. **导出/榜单**：确认 `.pt` → `kart-ai-live-trajectory-v1` 的完整链路（16 ms、8 MiB/37500 tick 限制）；no-line 87 维前缀导出已可工作。

## 14. 2026-12-08 修复轮次

`league.py` 的默认配方保持 league1 稳定版（official 1.0、lr 3e-5、entropy 0.003、time pace、EX 10/20），只保留已修复的 bug 和续训/ghost 选择改进。2026-12-08 阶段 A 实测：混合重置（official 0.35/0.75）把 `episode_m=0` 从 29–77% 降到 0–2%，但 det 反而在 108–112；原始 `league1/best.pt` 用当前代码 `--race` 仍精确 106.05。结论是 no-line 路线到顶，下一步是专家线微调。

`kartrl.ts` 修复了线观测进度口径和 checkpoint 惩罚被覆盖的问题；`train.py` 修复了 `ret_var` 方差合并，并新增 `--reset-ret-norm` / `--ret-var-init`。线初始化工具 `selfdrive/prepare_line_init.py` 会把 65 维线归一化重置为 0/1 并清零线输入权重，保证开线观测时策略起点仍精确 106.05。

完整诊断、逐项代码改动、阶段 A 实测、阶段 B 命令见 [fixes-20261208.md](fixes-20261208.md)。
