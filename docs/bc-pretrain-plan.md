# BC 预训练 + PPO 计划（2026-12-08）

## 为什么

从 106.05 s 的 no-line checkpoint 继续 PPO，已经试过：

- 混合重置 / `pos` / `time` / 专家 pace 102.5–91.9 s；
- 线观测从零权重打开（含 lr 1e-5、参考奖励全关）；
- 所有组 det 都停在 107–110，没有一组接近 106.05 以下。

14.2 s 的差距（245 km/h → 290 km/h）是入弯点、漂移节奏和资源循环的整体差异，不是局部调参能跨过的。手上有 91.904 s 的完整专家指法，最直接的破局点是 **行为克隆（BC）**：先用专家数据把网络训到能读专家线、会专家动作，再让 PPO 修正分布偏移和完赛稳定性。

## Step 0 验证结果（2026-12-08）

已用专家指法做回放验证，结论是 **现有 5 头 held 动作空间不能直接做 BC**：

- `KartEnv` + `driveByEdges`（逐拍 dispatch edge、`dualBoost="assist"`、无 preStart 按键）精确复现 **91.904 s / 5744 ticks / progress 6910**。
- 把每拍压成“最终 held 状态”再映射到 5 头动作，5744 拍后 **没有完赛，progress −96 m**。
- 原因：指法在同一 16 ms 内经常有多次 down/up（EX/双喷/点按转向的边沿触发）；5 头动作只能表示最终按住，丢失 re-press。

另外确认了两个训练/回放模式差异，并已在 env-server 加开关：

- `KART_DUAL_BOOST=assist`：专家文件是 `dualBoostAuto=false`，训练环境默认 `auto`；
- `KART_EXPERT_START=1`：官方起步不要 preStart 按住 up，才能和专家的无按键 reset 对齐。

**BC 开始前必须先决定边沿动作表示**（见文末“动作表示选项”）。在现有 5 头动作上继续 BC 会直接失败。

## Step 1 原型结果（Held + Pulse）

已实现 Held + Pulse（7 键 × 4 态，uint16）并接进 env-server `0x54`：

- 专家指法通过 `0x54` 回放 **精确 91.904 s / 5744 ticks**；
- 原 `0x53` 96 动作协议不变，`league1/best.pt` 回归仍 **106.05 s**；
- 采集 5744 条 `(obs_152, state_7)`，`line obs flag=1.0`；
- BC（152→256→256→28，逐头 CE）best val loss 0.163，逐头 val acc 0.88–1.0；
- 闭环评估：pure BC **460/518 m 卡住**；progress-label DAgger **22 m**；
  state-conditioned DAgger 最好 **1101 m**，继续迭代反而 615/443 m。

结论：动作表示和专家回放链路正确，但 **一条专家轨迹上的 BC/DAgger-lite 无法闭环完赛**。
下一步不是继续最近邻 DAgger，而是：
1. 用专家 KSV/指法 + 横纵向扰动做真正的 `state -> action` 专家控制器，再 DAgger；
2. 离线 RL（IQL/CQL/AWAC）在专家数据 + 环境奖励上训练；
3. 更多 91.9–100 s 的专家轨迹；
4. 或 BC 只做 actor/线权重初始化，再在 Held+Pulse 动作空间接 PPO（需要新的 28 logits 头）。

完整数据见 [results/bc-prototype-20261208/](../results/bc-prototype-20261208/)。

## 输入

| 文件 | 用途 |
|---|---|
| `/home/<user>/kartsim-refs/village_R01_k1636_v56-ZeroHit_91.904_fingering.json` | 专家按键/指法（16 ms 粒度） |
| `/home/<user>/kartsim-refs/ref-1636-91904.ksv` | 同一场的 KSV，用来核对回放位置/时间 |
| `/home/<user>/kartsim-refs/ksv-ref-checkpoints.rebuilt-20261207.json` | `kart-ksv-reference-v1`，920 samples / 3456 line / 91.888 s，作为 `LINE_OBS=1` 的固定线 |
| `webclone/rl/fingering.py` / `fingering_sim.py` | 指法解析与回放验证 |
| `webclone/bench/kartrl.ts` | `LINE_OBS=1` 的观测与 `routeProgressOf` |

## 流程

### 1. 从指法生成动作序列

- 解析 fingering JSON 的按键事件，按 16 ms（`--repeat 1`）或 32 ms（`--repeat 2`）采样五个头：
  `steer(none/left/right/both)`、`accel(none/forward/reverse)`、`drift`、`boost`、`exceed`。
- 用 `webclone/rl/action_space.py` 的编码规则生成 action id（0..95）。
- 必须先用 `fingering_sim.py` / 专家 KSV 验证：回放的动作在 `KartEnv` 中应能接近 91.904 s，且位置/漂移/EX 统计与 KSV 一致。动作映射错一位，BC 数据就全废。

### 2. 采集 (obs_152, action) 数据集

- 用 env-server（`LINE_OBS=1`、`KART_PACE_MODE` 任意、官方起跑）回放专家动作，记录每一步的 152 维观测和 13 个 logits 的 one-hot 目标。
- 建议加扰动增广，避免 BC 只会背一条轨迹：横向 ±0.2–0.5 m、朝向 ±0.02–0.05 rad、速度/氮气小幅扰动；每个扰动都从专家动作的对应时刻开始。
- 数据量：一局 91.9 s ≈ 5744 个 16 ms 步；增广到 50–200 条轨迹即可，远小于 PPO 的 1.15 亿步。

### 3. BC 训练

- 新网络与 `train.py` 的 Policy 完全同构：152→256→256→13，5 个头独立 softmax。
- 损失：5 个头各自 cross-entropy 求和；可加一个小的 value/return 辅助头，或先只训 actor。
- 统计 `obs_mean/obs_var`（用采集到的 152 维数据真实计算），保存成 `--init` 能读的格式：`{"policy": ..., "state": {...}, "heads": [4,3,2,3? ...]}`。注意 `heads=[4,3,2,2,2]`。
- 训练目标：BC-only 的 deterministic `--race` 先达到 **95–100 s** 量级；如果只能 105+，说明动作/观测对齐有问题，不要急着接 PPO。

### 4. PPO 微调

- 用 `train.py --init bc.pt` 接 PPO，建议：
  - 先冻结 actor，只热身 critic 20–40 轮（需要给 `train.py` 加 `--freeze-actor` 或在 BC 脚本里先跑 value-only）；
  - 再 `lr 1e-5–3e-5` 全参微调，`official 1.0`，`LINE_OBS=1`，`--ksv-route-reward 0` 起步；
  - 判据：round 40/80 det 不退化，再逐步加 `--ksv-route-reward 2..5` 或 `--ksv-time-reward 10`。
- BC 的分布偏移用 PPO 修正；如果 PPO 一上来就把 BC 策略推坏，回到 DAgger：用 BC 策略跑、由专家线/指法给出修正动作，扩充数据再训。

## 需要新增/修改的代码

1. `webclone/rl/bc_pretrain.py`：解析指法、调 env-server 采集、计算 obs 统计、训练 5 头 CE、保存 checkpoint。
2. `webclone/rl/collect_expert.py`（或合并进 bc_pretrain）：动作映射 + 回放验证 + 扰动增广。
3. `train.py`：可选 `--freeze-actor` / `--freeze-line-weights`，用于 critic warmup 和线输入课程。
4. 测试：
   - 动作映射回放时间 ≈ 91.9 s；
   - BC checkpoint 能被 `train.py --race --init` 加载，obs 152 / heads [4,3,2,2,2]；
   - BC-only deterministic 时间 ≤100 s（目标）。

## 动作表示选项

现有 5 头 held 动作（96 组合）无法表示专家指法的同 tick re-press。可选：

1. **边沿动作空间（推荐先做小原型）**
   - 每 16 ms 输出 7 个键的 down/up 事件，共 14 个二值头（或每个键三态：none/down/up）。
   - env-server 新增 action mode：按事件 dispatch 到 `KartEnv.acc.dispatch`，与 `driveByEdges` 一致。
   - BC 直接学指法 edges；PPO 从零训练或先 BC。与现有 96 动作 checkpoint 不兼容。
2. **8 ms 决策**
   - 把 re-press 拆成连续两个 held 动作；物理仍 16 ms，env 需要半 tick 应用。
   - 动作空间仍是 5 头，但决策频率翻倍，PPO 成本/时序都要改。
3. **不做指法 BC**
   - 继续用 KSV 状态/专家线奖励 + PPO，或换一个记录时就带 5 头动作的数据源。
   - 本日已证明仅靠 no-line/专家线 PPO 微调停在 107–110。

在选项 1/2 中选一个之前，不要投入 BC 训练。

## 风险

- **动作映射**：fingering 是 16 ms 按键事件，RL 动作是 32 ms 五头组合；双喷/断位的时序压缩可能丢细节。先做 16 ms（`--repeat 1`）版本，确认无误后再试 32 ms。
- **观测/线对齐**：`KART_LINE_OBS=1` 的进度 Bug 和 `speedAt` 单位已修；BC 数据必须用修复后的 env-server。
- **分布偏移**：BC 在专家线附近有效，偏离后可能不会恢复；扰动增广和 DAgger 是必要的。
- **不要再用 106.05 checkpoint 做 PPO 微调**：本日所有 A/B 已证明它只会漂到 107–110。

## 验收

1. 专家动作回放：`--race` 或 `fingering_sim` 接近 91.9 s。
2. BC-only：deterministic 95–100 s，能完整跑完 2 圈。
3. PPO 微调：round 40/80 不退化，最终 det < 98.4 s（历史最好），目标 91.9 s。
