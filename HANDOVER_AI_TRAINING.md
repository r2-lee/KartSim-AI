# KartSim AI 训练交接文档（2026-12-11 更新）

> 本文件是 2026-12-07 完整版的增补版：**先读下面的 A 节（2026-12-11 最新状态）**，§0–§10 保留为 2026-12-07 的历史记录。
> 2026-12-07 旧版保留为 `docs/legacy-handover-20261207.md`。
> 基准：**202 `202 训练机` 上的 `/home/<user>/KartSim/kart-train`（webclone / selfdrive / farm）实际代码、配置、日志、checkpoint 与参考数据**；代码镜像在 `github.com/r2-lee/KartSim-AI`。
> 状态（2026-12-11 09:35）：**`ppo-simba-pure1b` 正在 202 上运行**（round 122 / 2.08 h），SimBa 纯时间训练 best **125.30 s**；
> 当前总体最好仍是几何 PPO 的 **99.680 s**（pb_polish v1 全圈，`close1/best.pt` 99.808 s 为精确热启动），
> 已超过 league1 106.05 s 与 m1b 108.42 s，距专家 91.904 s 还差 7.78 s。除此之外无其他训练进程。

---

## A. 2026-12-09 最新状态（优先阅读）

### A.1 一句话

- **106.05 s 是真实的 deterministic 成绩**：用 2026-12-09 的代码、当前 client、`KART_LINE_OBS=0` 重新 `--race`，仍是 106.05 s（7422 m chord 进度、7 碰撞、19 EX）。
- **no-line PPO 微调已耗尽**：阶段 A（A1/A2/A3/control）和阶段 B（lineonly/obsonly/warmup）都没有低于 106.05；det 停在 107–110。106.05 是多次 eval 的最小值，典型 det 本来就在 107–109。
- **已修复的代码 Bug 保留**：线速度 1000× 单位、线观测累计进度、checkpoint 模式吞惩罚、`ret_var` 合并、league 续训/ghost 选择。
- **Held+Pulse 动作空间已实现并验证**：专家指法通过 env-server `0x54` 精确回放 91.904 s；但 BC、state-DAgger、离线 IQL、state-conditioned 控制器都没有产出能闭环完赛的 policy（最好学习策略 1101 m，控制器 1389 m）。
- **里程碑 2（off-policy）2a 已实现并试跑但暂停**：帧堆叠 + Demo/Online replay + factorized Discrete SAC + RSI；
  修掉了 `done=2` 截断被当成 terminal 的 Q bug，但 SAC actor 仍会把 BC 初始化冲掉（2a-c eval 6016 = 139 m）。
  已按用户要求停止，见 A.10。
- **里程碑 2b（几何观测）已实现但未通过**：`KART_GEOM_OBS=1` + 4 帧几何 BC 完成，专家回放仍精确 91.904 s；
  几何 BC 闭环 **773.5 m**（修复 `bc_race` 初始帧 bug 后）。2b off-policy 20k updates 的 EMA full-start
  最高 728 m、末点 241 m，始终没超过 BC 基准；critic 把随机动作排得比专家动作高。详见 A.11。
- **2b 续（2026-12-09）**：定位并修复 critic 的**逐头 min→求和负向螺旋**（各头偏置相反时，逐头 min 再求和会把
  target 拉到 −20~−30）。改为先求和再取 min、QNet 加 dueling V(s)+零均值 advantage、CQL 0.05。
  Step 1（冻结 actor 5k）通过：Q(expert) **+1.51**、Q(random) **−11.36**、排序正确率 **100%**、Q-MC corr **0.825**。
  Step 2 解冻后 2k 到 **1326 m**（首次超过 BC 773.5），但 3k–7k 又掉到 222–236 m；此时 critic 仍健康
  （Q(expert) +2.35 vs Q(random) −14.93，corr 0.971）。**问题在 actor 更新，不在 critic；2b 仍未通过。** 详见 A.12。
- **多轨迹数据（2026-12-09）**：`figure/` 的 13 条轨迹批量回放，只有 **4 条精确完赛**
  （93.008 / 94.496 / 97.984 / 99.952 s），9 条在 6–92 s 处脱轨；已合并
  `multi-13-geom.npz`（24,090 帧、4 条、带 `traj_id` 边界）。见 A.14。
- **多轨迹 4 帧几何 BC（2026-12-09）**：512 等权 **272.3 m**、512 加权 **498.6 m**；
  256 等权 **366.5 m**、256 加权 **1028.6 m**。只有 256 加权超过单轨迹 BC 773.5 m，
  但远未达到 3000 m/完赛；多轨迹动作多模态冲突是主因。救数据扫描（dualBoost auto / expertStart 0）
  未能救回 9 条脱轨轨迹。见 A.15。
- **第 3 步 PPO（几何 + 4 帧 + BC-KL，2026-12-09，未通过）**：Round 0/20/40 精确复现 **1029 m**。
  修掉 norm clamp、freeze 首轮泄漏、RSI 相对路径三个坑后，`ppo-geom-2` 在 round 60/80 到
  **963 / 1812 m**，但 round 100–140 又掉回 254–262 m，round 160 回升 979 m；没有稳定 2000–3000 m，
  median 仍 inf。6 h run 在 round 160 停止。见 A.16。
- **ppo-geom-4 突破（2026-12-10）**：`--bc-kl 0` + 多轨迹 demo BC CE 0.4 + EMA eval。
  round 60 978 m → 120 **3006 m** → 160 **6837 m** → 180 **首次完赛 183.39 s** →
  260 150.40 s → 300 **142.58 s（best）**；训练 stalled 0，速度 186.7 km/h。
  1.8 h 验证窗口在 round 400 自动停止（best 142.576 s）；6 h 速度阶段（RSI 0.2、official 0.8）
  按用户要求于 round 360 停止（影响其他实验），best 仍 **142.576 s**；仍慢于 league1 106.05 s。见 A.16。
- **ppo-geom-speed1 自博弈提速（2026-12-10，完成）**：从 142.576 s best 启动，追自身
  **142.576 s ghost**（`--ksv-time-reward 100`，几何 obs 不读人类线），lr 5e-5、BC CE 0.15/3 h、
  RSI 0.2、official 0.8。6 h 后 best **100.256 s**（round 1080，**0 碰撞**），末段稳定
  100.5–101.5 s；已超过 league1 106.05 s 和 m1b 108.42 s，距专家 91.904 s 还差 8.35 s。
  第二段 `ppo-geom-speed2` 已从 100.256 s best 启动（新 100.256 s ghost、bc_weight 0、lr 3e-5）。见 A.16。
- **ppo-geom-speed2 / target97（2026-12-10）**：speed2 追 100.256 ghost，2 h / 500 轮停在
  **100.3–102.4 s 平台**，best **99.888 s**（round 420，首次 sub-100）；entropy 0.87–1.01 不降，
  ghost 只比策略快 0.37 s，pace 梯度饱和。改用 **97.000 s 虚拟目标**从 99.888 s best 启动
  `ppo-geom-target97`，2.23 h / 560 轮仍只在 **99.824–102.0 s**，best **99.824 s**（round 400），
  entropy 反而升到 1.10；**97 s 目标没有转化为提速**，已停止。判断：策略在 ~100 s 附近有行为/局部上限，
  不只是 ghost 梯度问题；下一步试 entropy 0.0002 + 时间惩罚 / wall-speed / 当前最快轨迹 RSI。见 A.16。
- **close1 / pb_polish v0（2026-12-10）**：close1（entropy 0.0001、time penalty 0.03、wall-speed 0.3、
  lr 1.5e-5、official 1.0）best **99.808 s**。导出 6238 tick 确定性轨迹，pb_polish v0 扫 50 个扇区 ×
  24 个单键 state 平移候选；局部最大 sector 2400 drift −4 拍 **+13.8 m**、sector 480 drift +3 **+4.9 m**，
  但**全圈验证 0 个候选**超过 99.808 s。单键 state 平移扰动太窄；下一步做边沿级 ±1..5 拍 +
  双喷/EX 窗口，或转 SimBa。脚本 `polish_trace.py`、`pb_polish.py`、`pb_polish_v1.py`。见 A.16。
  v1 已改成**闭环后缀接管**（扇区后由 close1 best.pt 根据实时 obs 跑到终点）+ drift 联动 left/right +
  无回绕平移；base 99.808 s 精确复现，短名单 0 提升；完整 50 扇区只有 3 个候选全圈更快，
  最好 sector 5640 `drift -1` = **99.680 s（−128 ms）**，其余 99.776/99.792，收益仅 0.1 s 量级。
- **SimBa 落地（2026-12-11）**：`train.py` 新增 `--arch simba`（512 宽 × 3 个 Pre-LN/SiLU 残差块）、
  `--entropy-penalty`、SIL elite CE；`distill_simba.py` 把 99.808 s MLP 教师蒸馏成 SimBa。
  v4 在教师 trace 上 **0 mismatch**，Round 0 **99.81 s / 0 碰撞**。纯时间 SimBa 训练
  `ppo-simba-pure1b` 正在跑（无 KSV，time penalty 0.02、wall-speed 0.3、finish 500、
  RSI 教师轨迹 0.15、entropy penalty）；当前 round 122 / 2.08 h，eval 20/40/60/80/100/120 =
  660 m / 1075 m / 143.44 s / stuck 1338 m / 125.71 s / **125.30 s（best）**；
  训练 220.7 km/h、entropy 0.74、fps 1.4k、update 77%。见 A.17。
- **2b 续二（2026-12-09）**：又修了 CQL 全 batch（改为只算 demo）和 AWAC 减均值（改为严格 advantage>0），
  并加 Q-filtered BC 体检。结果：Q-filtered BC 最好只到 775.3 m（λ=0.05），λ=0.2/0.5 反而掉到 287/227 m；
  用干净 critic（demo-only CQL，Q(expert)+1.42 / Q(random)−14.93）解冻 actor，仍在 1k 内从 773.5 掉到 285 m。
  **两条修复 + 干净 critic 都没有解决 actor 退化；按计划切 DAgger/多轨迹恢复数据，2c 仍未启动。** 详见 A.13。

### A.2 代码与仓库

- 仓库：`https://github.com/r2-lee/KartSim-AI`（MIT，`LICENSE`）。
- 远端：`ssh://git@ssh.github.com:443/r2-lee/KartSim-AI.git`（本机 22 端口被网络断开，改走 443；deploy key `本机 deploy key（路径不公开）`）。
- 关键提交（历史顺序）：
  - `371d0ad`：线观测/checkpoint 惩罚/position pace/league 续训；
  - `7599d3e`：`ret_var` 冷启动修复；
  - `97273c6`：阶段 A 记录、`prepare_line_init.py`、league 默认回退；
  - `fca42af`：线速度 1000× 修复；
  - `93404de`、`7a3d117`：阶段 B line obs / warmup 结果；
  - `7e93317`：阶段 B 混杂变量修正、pos/target102、BC 计划；
  - `ff7c26f`：BC step 0（edge dispatch vs held）；
  - `168b9d9`：Held+Pulse 动作模式 + `0x54` + 91.904 回放；
  - `e42d742`：BC/DAgger 原型结果；
  - `04f95d1`：state-conditioned 控制器 + IQL 结果。
- 202 上的原文件备份：`selfdrive/backups/code-20261208/`（kartrl/train/league/env-server/action-space/kartenv 等）。
- 202 上的 BC 数据/checkpoint：`selfdrive/bc-dataset/`（未入 git，可重新生成）。

### A.3 2026-12-08 修复（已验证）

| 文件 | 修复 |
|---|---|
| `webclone/bench/ksv-reference.ts` | `lineSpeed` 的 `(m)/(ms)*3.6` → `*3600`；250 km/h 之前被算成 0.25 km/h。专家线速度现在 70–350 km/h。 |
| `webclone/bench/kartrl.ts` | `routeProgressOf()` 统一线观测/pace/aiDelta 的 section-length 进度；`checkpointReward` 保留 wall/rescue/wallSpeed 惩罚和 shortcutBonus；线速度观测 cap 4→6；新增 `KART_PACE_MODE=pos/time`；`expertStart` 选项。 |
| `webclone/rl/train.py` | `ret_var` 改 Welford 合并；`--reset-ret-norm` / `--ret-var-init`；rollback 恢复 `ret_mean`。 |
| `selfdrive/league.py` | 切段 `--resume --resume-last`；ghost 改可信最快（中位 −0.2..−1.2 s）；默认配方退回 league1 稳定版。 |
| `selfdrive/prepare_line_init.py` | 新增：复制 checkpoint、线归一化 0/1、actor/critic 线输入列清零；`KART_LINE_OBS=1` 时仍精确 106.05。 |
| `webclone/bench/action-space.ts` / `kartenv.ts` / `kartrl.ts` / `env-server.ts` | Held+Pulse（7 键 × 4 态，uint16，`0x54`）；`KART_DUAL_BOOST=assist`、`KART_EXPERT_START=1`；原 `0x53` 96 动作不变。 |

关键坑（新增）：

- **A1/A2 的 pos 实验无效**：`ksv-reference.ts` 单位 Bug 让 pos 的 `refDelta≈0`，dense pace 退化成纯距离奖励；`ret_var=777567` 是坏奖励的虚高值，不能再用。
- **`episode_m=7422` 和参考 `finishProgress=6909.5` 是两个进度轴**：前者是 RlEnv 的 chord 轴，后者是 section-length 轴（`village_R01-sections.json` 61 段总和 3454.97 m/lap，两圈 6909.9 m）。不是缺 512 m、不是捷径/投影错误，不能直接相减。
- **`--reset-ret-norm` 不能硬重置成 1.0**：旧 checkpoint `ret_var=27,283`；硬重置会让前 40 轮梯度放大上百倍（A1 det 109.66）。用 `--ret-var-init`（需用修复后的新配方短跑实测）或保留旧方差先验，不要沿用历史坏 pos 的 777567。
- **专家回放需要 `dualBoost=assist` + 无 preStart 按键**：训练环境默认 `dualBoost=auto`，且官方 reset 在倒计时按住 up；专家指法是 `dualBoostAuto=false`、无按键 reset，直接用训练默认会早退。

### A.4 阶段 A：混合重置与奖励修复（结果）

四组从 `league1/best.pt` 出发（2026-12-08，202 CPU，160 envs，32 ms）：

| run | 配置 | round 40 det/median | round 80 det/median | `episode_m=0` |
|---|---|---:|---:|---:|
| A1 | official 0.35+flying，lr 1e-4，pos（坏），reset=1.0 | 109.66 / 109.55 | 112.05 / 109.41 | 0.0% |
| A2 | A1 + `--ret-var-init 777567`（历史实验；该值来自坏 pos，勿复用） | 112.35 / 111.62 | — | 0.0% |
| A3 | official 0.75，lr 3e-5，time，不 reset | 108.34 / 108.40 | 110.56 / 108.37 | 2.3% |
| control | league1 稳定配方（official 1.0，lr 3e-5，time） | 107.25 / 109.34 | 107.15 / 未完赛 | 77.3% |

结论：混合重置把 `episode_m=0` 从 77.3%/29.1% 降到 0–2.3%，但圈速没有提升；A1/A2 的 pos 受单位 Bug 影响无效；A3/control 的 time pace 证明 no-line 继续训练只到 107–110。原始 checkpoint 复跑 106.05 精确不变。

### A.5 阶段 B：线观测与专家 pace（结果）

| run | 配置 | 结果 |
|---|---|---|
| `fix-stageB-lineonly` | 线观测+91.9 专家 pace 100 | round 40 det 113.66 / median 110.06 / 29 碰撞；value_loss 0.0453 |
| `fix-stageB-obsonly` | 线观测但 `ksv_time_reward=0`（无 dense pace） | 40: 115.07 / 110.56；80: 116.75 / 116.75 / 58 碰撞 |
| `fix-stageB-warmup` | 同 obsonly，lr 1e-5 | 40/80/120/160: 116.14 / 112.77 / 114.61 / 120.64；碰撞 40→71 |
| `fix-pos-test` | 修复后 pos，105.456 ghost | 40: 110.29 / 108.90；80: 110.11 / 108.32 |
| `fix-target102` | time pace，专家时间轴压到 102.5 s | 40: 107.76 / 108.19；80: 108.96 / 109.10 |

结论：

- `obsonly`/`warmup` 关掉了 `ksv_time_reward`，不是纯线观测实验；`lineonly` 的 91.9 目标比 105.456 快 14.2 s，旧 Critic 被大额负奖励冲坏。三组都没有隔离“线观测本身”。
- 修复后的 pos 没有优于 time；102.5 s 渐进目标也没有改善。
- 从 106.05 继续任何 PPO 微调，det 都停在 107–110；需要换信息源/监督信号，而不是继续调 lr/奖励。

### A.6 Held+Pulse、BC、DAgger、IQL（2026-12-08/09）

- **Held+Pulse**：`off/hold/re-press/tap` 四态，2 bit/键，uint16；`0x54` 每 env 读 2 字节。专家指法通过 `0x54` **精确 91.904 s / 5744 ticks**；原 `0x53` 与 106.05 不变。
- **数据集**：`expert-91904.npz`，5744 samples，obs 152（line obs flag=1.0），states 7×4；`selfdrive/bc-dataset/`。
- **BC**：152→256→256→28，逐头 CE；best val loss 0.163，逐头 val acc 0.88–1.0；闭环 460–518 m noProgress。
- **BC 的结构性限制**：单帧 MLP + 62.5 Hz；`left/right` val acc 88–90% 意味着平均每 ~0.16 s 就可能错一次转向；Held+Pulse 的 `re-press/tap` 是强时序动作，单帧很难区分“继续 hold”还是“本拍 re-press”。若保留 BC 路线，应加 **4–8 帧历史堆叠或小 GRU**，并对稀有脉冲做**加权 cross-entropy**。
- **DAgger**：progress 最近邻标签 22.3 m；state-conditioned（同 progress ±60 m 内最近 obs）最好 **1101.2 m / 2598 steps**；继续迭代 615.9 / 443.7 m，退化。
- **离线 IQL**：专家 5744 transitions → 512.0 m / 2400；专家+state-DAgger 8144 → 601.9 m / 1105。
- **state-conditioned 控制器**：专家前馈 + 线偏移反馈，最好 1358.8 m；pure-pursuit 1389.4 m / 2028 steps；控制器数据 BC 736.2 m。
- 结论：动作表示/回放链路正确，但**一条 91.904 s 专家轨迹上的 BC/DAgger/IQL 都无法闭环完赛**；最好学习策略 1101 m，最好控制器 1389 m。

### A.7 当前下一步（按优先级）

1. **Held+Pulse 在线 PPO + BC 初始化/正则（最高优先级）——已实现并启动，见 A.9**
   - `train.py` 已接 `--held-pulse`（`heads=[4]*7`，28 logits）、`0x54`、BC CE、RSI；
   - 用 `bc-expert-best.pt` 初始化 Actor，BC CE 权重 0.5、4h 线性衰减；
   - 损失 `PPO + λ·BC_CE`，BC 数据用专家 5744 条；
   - 配合 **RSI**（专家动作每 50 ticks 的起点，70% 回合跑 1200 ticks，30% 跑整局）；
   - 这是把已打通的 `0x54` + `LINE_OBS=1` 转成成绩的最短路径。
2. **更多专家/半专家轨迹**：5–10 条 91.9–100 s 指法/不同起点，降低 BC 过拟合，与 1 互补。
3. **若仍走 BC**：4–8 帧堆叠或小 GRU + 稀有脉冲加权 CE，而不是单帧 MLP。
4. **降级/放弃**：手写 MPC/纯跟踪控制器（实测 1.389 km 卡住）和单轨迹离线 IQL（512–602 m）——它们没有“偏离→救车”的数据，换算法不解决分布偏移。
5. 如果以上都不收敛，接受 no-line 106.05 平台，或把目标改为“稳定性/碰撞/泛化”而不是绝对圈速。

### A.9 里程碑 1 运行（2026-12-09）

**第一个 run `heldpulse-m1`（01:22:52 → 02:03，已停止）**：

- 配置：`--held-pulse --repeat 1`，160 envs，BC 权重 0.5/4h 衰减，RSI 0.7/1200 ticks，`--ret-var-init 27283`。
- eval round 40：**noProgress 28.80 s / 269 m，median inf**；round 80：**noProgress 19.20 s / 276 m，median inf**。
  训练 `episode_m` ~1.4–1.8 km、stalled 0.2–0.5；BC 先验被 PPO 快速冲掉，full-start eval 没有改善。
- 结论：不冻 Actor + BC 0.5/entropy 0.003 不足以保住 BC，停止。

**第二个 run `heldpulse-m1b`（02:06:56 启动，预计 08:27 结束）**：

- 配置：同 m1，但 `--freeze-actor-rounds 40`（先只训 Critic）、`--bc-weight 2.0 --bc-decay-hours 6`、
  `--entropy 0.0005`、`--lr 3e-5`、RSI 概率 0.6、`KART_RSI_EPISODE_STEPS=1200`、`--hours 6.35`。
- 前 10 轮：KL=0（Actor 冻结）、entropy 1.5–1.7、episode_m 0.6–0.7 km、stalled 0.3–1.0；
  fps 8–11k（RSI fast-forward 让 sim 占 40–55%）。
- 待看：round 40（冻结期结束）和 80/160 的 full-start det/median。若冻结后 BC 仍是 518 m 且 PPO 不改善，
  里程碑 1 的“单帧 BC + RSI”路线就需要升级为帧堆叠/GRU 或更多专家轨迹。
- **eval 40（Actor 冻结期，BC argmax）**：noProgress **76.80 s / 660 m**，median inf；比 m1 的 269 m 好，
  说明冻结保住了 BC 先验，但 BC 本身仍不能完赛。
- **eval 80（PPO 更新 40 轮后）**：noProgress **19.20 s / 263 m**，median inf；PPO 又把 full-start 性能推坏。
  训练 `episode_m` ~1.4 km、stalled 0.5、fps 6–8.5k；RSI 60%，仍有 40% full-start。
- **eval 120/160/200/240/280/320**：280 m → 772 m → 1339 m → 502 m → **3116 m** → **3091 m**，median 始终 inf。
  训练 `episode_m` 1.8–2.0 km、entropy 降到 **0.99**、stalled 0.3–0.5；策略能跑得更远（约 3.1/7.4 km），
  但仍未完赛，det 也还没有一次 finished。
- **eval 440/480/520/560/600/640**：3097 / 3089 / **6814** / 3098 / 3109 / 3107 m，median 仍 inf；
  其中 round 520 有一次 **6814 m / 122.18 s** 的近完赛（noProgress），但随后回到 ~3.1 km 平台。
  训练 `episode_m` 2.0–2.5 km、entropy **0.69**、stalled 0.4–0.6、fps 6–7k。
- **eval 1000/1040/1080/1120/1160/1200/1240/1280**（06:42，round 1306，4.57h）：
  det **113.52 s (finished)** → noProgress → noProgress → **108.42 s (finished, best)** → noProgress → noProgress →
  109.36 s → 117.34 s；sample median 仍 inf（多数 sampled 未完赛）。
  训练 `episode_m` 2.4–3.9 km、entropy **0.46**、stalled 0.15–0.37、fps ~7k。策略已能偶尔完整跑完 2 圈，
  但 det 仍慢于 106.05、远未到 98。
- **最终状态（06:47，用户要求停止）**：m1b 运行 4.65 h、round 1330；best det **108.416 s**（round 1120），
  det 只在 round 1000/1120/1240/1280 完赛（113.52 / 108.42 / 109.36 / 117.34 s），sample median **始终 inf**；
  训练末期 `episode_m` 3.0–3.6 km、entropy 0.45、stalled 0.15–0.5、fps 6–8k。
- 里程碑 1 结论：**未达成**（目标 <98；实际 best 108.416，仍慢于 no-line 106.05）。单帧 BC + BC CE + RSI
  能学到“偶尔完赛”，但不能稳定完赛、也没有逼近 106；下一步转 **里程碑 2（off-policy + demo buffer + 帧堆叠 +
  赛道几何观测）**，而不是继续同一配置。

### A.10 里程碑 2 开发与问题（2026-12-09，已停止）

**设计**：`docs/milestone2-offpolicy.md`。2a = 帧堆叠 + Demo/Online replay + off-policy（Twin-Q + AWAC）+
RSI + `0x54`；2b = 赛道几何观测；2c = 201 GPU learner。当前 2a 的代码和 smoke 完成，2b/2c 未实现。

**已完成**

- `webclone/rl/train_offpolicy.py`：
  - 4 帧堆叠（608 维）、Demo/Online replay 50/50、Twin-Q + AWAC（7 头 × 4 态）；
  - 复用 `0x54` Held+Pulse 与 RSI（`KART_RSI_ACTIONS`）；
  - `--bc-init` 把 BC actor 复制到**当前（最新）帧列**，其余帧列为 0；
  - `--actor-warmup-updates` 先只训 Q；`--bc-weight` 对 demo 动作加**无权重** CE；
  - `--actor-lr` / `--q-lr` 分离，best.pt 按 eval 成绩保存；
  - deterministic eval（完整 2 圈）与 checkpoint。

**关键实现 bug（2026-12-09 复查发现并修复，之前 2a 结果作废）**

1. **块主序解析错误（最致命）**：env-server `writeStep` 写的是
   `[next_obs 全 N][final_obs 全 N][tail 全 N]`，`train_offpolicy.py` 原来按
   `(N, 2*152+6)` 行主序解析。`n=1` 时恰好重合（所以 eval 一直 518 m 正常），
   `n>1` 时除 env 0 外全部错位：`tail` 读到的是其他 env 的观测浮点数，`done` 被
   `astype(uint8)` 溢出成 255/254 等。**之前 `offpolicy-2a/2a-b/2a-c` 的 online 数据基本都是乱码，
   其 eval 结论不能用来否定 SAC/off-policy 路线。**
   修复：按块切片 `next_obs = buf[:n*152]`、`final_obs = buf[n*152:2*n*152]`、`tail = buf[2*n*152:]`。
   同时 `FrameStack.advance()` 在 `done` 时用 **final_obs** 作为 replay 的 `next_stack` 最后一帧
   （`done=2` 截断需要 bootstrap），再用 **next_obs** 重置交互 frames。
2. **BC 反频率权重极端**：`w = 1/(counts+1)` 会把 5700/40/3/1 的计数权重放大到
   `[0.0009, 0.13, 1.3, 2.6]`，稀有 tap/re-press 被放大 2000+ 倍；BC checkpoint 本身是无权重 CE 训的。
   修复：BC CE 改回**无权重**。
3. **Demo/Online 奖励尺度不一致**：demo 原来用 `delta/10 + 10`，online 用 env 原生 reward + 10，
   量级差近一个数量级。修复：demo 直接读 `data["reward"]`（与 bc_collect 同源），online 用 env 原生 reward；
   两边都只在 `done==1` 时加 `+50` 完赛奖，不再额外加 10。
4. **`done=2` 截断被当 terminal**：env-server done 0 running / 1 正常结束 / 2 时间上限截断；
   Q 目标用原始 done 算 `1-done`，截断样本变成 `-1`，target 反向爆炸（loss 1134）。
   修复：`terminal = (done == 1)`，`done==2` 继续 bootstrap；target 再 clamp `[-100,100]`。
5. **SAC actor 对 Q 外推动作求梯度**：换成 **Twin-Q + AWAC**（只对 buffer 里的真实动作做
   advantage-weighted CE），actor lr 降到 5e-5（smoke2 用 1e-5），Q lr 3e-4，beta 1.0。

**修复后的 smoke（8 envs，line obs + reference，BC 初始化）**

| run | 配置 | eval |
|---|---|---|
| `offpolicy-fix-smoke` | actor lr 5e-5，BC 2.0，warmup 100 | 104: **296 m**；200: **641 m**；304: **418 m**；q≈0.08 |
| `offpolicy-fix-smoke2` | actor lr 1e-5，BC 10，warmup 200 | 104/200: **518 m**；304: **516 m**；400: **299 m**；504: **324 m**；q≈0.04–0.09 |

结论：

- 块主序/奖励/Q/截断修复正确：**q_loss 不再爆炸**（从 1134 降到 0.04–0.09），
  BC 初始化在 warmup 期完整保持 518 m。
- AWAC 解冻后**短时间能守住 518 m（smoke2 到 304 updates 还有 516 m）**，但之后仍会掉；
  目前没有稳定提升，也没有完赛。
- 旧的三轮 2a 结果（291/−3、227/171、139 m）**受块解析和权重 bug 污染，不能作为算法结论**。

**n-step 与 2a-d（2026-12-09 10:27 起）**

- `train_offpolicy.py` 已实现 n-step（demo 和 online，默认 `--n-step 10`）：online 用每 env 的 pending
  queue，done 时 flush；demo 用滑动窗 n-step return。
- 8 envs n-step smoke：warmup 200/400 = 518 m；解冻后 600=287、800=611、1000=231、1200=502、1400=501；
  q≈0.1–0.6 稳定，但仍不稳。
- 10:27 启动 `offpolicy-2a-d`：160 envs，n-step 10，BC 权重 20，actor lr 5e-6，warmup 5000，2 h。
- **2a-d 最终（11:33 停止，1.1 h / 11.4k updates）**：eval **2016/4000 = 518 m**（warmup），
  **6016 = 499 m、8000 = 505 m、10016 = 374 m**；q_loss 6–30、pi≈3。
  n-step/BC 让平台从 139 m 抬到 ~500 m，但 actor 仍缓慢掉，**2a 硬验收（≥518 且 1500 m+）未通过**。

**2a-e（2026-12-09，n-step 折扣/奖励/BC-KL/正优势/采样温度修复）**

- 已修：Replay 保存每条样本的 n-step 步数，Q target 用 `gamma**steps`；Demo/Online reward 统一 `/10`；
  冻结 `bc_ref` 对 demo+online 整个 batch 做 KL（`kl_weight=1.0`）；AWAC 只在 `adv_norm>0` 时给权重；
  在线采样温度 0.3/0.7 交替。
- 8 envs、3000 updates smoke：eval **1200=189、1400=737、1600=271、1800=754、2000=274、
  2200=585、2400=286、2600=473、2800=521、3000=197 m**；q 0.18–1.36、pi≈0.5。
  没有稳定守住 518，也没有上升趋势；**2a 验收仍未通过，2b 未启动**。
- 当前判断：修复是正确的（q 不再爆、target 不顶 clamp），但 actor 在 RSI 60%/full-start 40% 的混合
  下仍会震荡；下一步应提高 full-start 比例（如 50–70%）、冻结 actor 更久/降低 actor lr，或先把
  actor 限制在 demo 动作，再逐步放开。

**2a-f（2026-12-09，EMA + 降频 Actor + 多点 RSI eval）**

- 修复：RSI 0.4（60% full-start）、`--actor-every 3`、actor lr 1e-5、KL 2.0、EMA actor tau 0.01；
  eval 改用 EMA，并加 5 个固定 RSI 起点（600/1800/3000/4200/5400，各 600 步）输出 `rsi_mean`。
- 8 envs、3000 updates 短 A/B：full-start 474/272/623/273/**750**，`rsi_mean` 436/364/458/458/**494**。
- **2a-f-long（10k updates，12:35–12:43）**：full-start
  474/623/750/554/330/736/752/499/743/**866**；`rsi_mean`
  436/458/494/473/517/421/465/529/516/478。best full **866 m**、rsi_mean 峰值 **529**；
  没有再掉到 139/190，但 full-start 仍 330–866 震荡，rsi_mean 不单调。
- 结论：**2a 没有严格通过“稳定 500–750 + rsi_mean 单调上升”**，但学习器已能稳定超过 BC 518（best 866）、
  没有崩回 139；可以视为“条件通过”，进入 2b 时必须继续监控 full-start/EMA。

**未完成/下一步（按优先级）**

1. **2a 未通过验收**：2a-f 末点改善但 full-start 仍 272–750 震荡，rsi_mean 436→494。
2. **2b 赛道几何观测（已实现，未通过）**：几何观测/4 帧 BC 已完成；pure BC 773.5 m。
   critic 负向螺旋已修好（A.12），CQL/AWAC 两处喂坏动作的 bug 也已修（A.13），但解冻 actor 仍在 1k 内
   从 773.5 掉到 285 m；Q-filtered BC 也推不过 773.5。**问题在 AWAC actor 更新/单轨迹数据。**
   切 DAgger/多轨迹恢复数据；2c 仍未启动。
3. **2c 201 GPU learner**：202 CPU 的 off-policy fps 只有 1–2.5k；只有 update 成为瓶颈时再启用。
4. **单帧/MLP 时序问题**：即使帧堆叠，MLP 仍无时序记忆；需要 GRU 或更多专家轨迹。

**代码/提交**

- `webclone/rl/train_offpolicy.py`、`docs/milestone2-offpolicy.md`
- 提交：`f42093c`、`cb6a795`、`fee1ac8`、`08560ca`、`d1f8136`、`b637da2`；本次 2a-fix 提交见最新 commit。
- 202 日志：`selfdrive/offpolicy-2a*.log`、`selfdrive/offpolicy-fix-smoke*.log`；
  checkpoint 在 `selfdrive/offpolicy-2a*/`、`offpolicy-fix-smoke*/`；所有训练进程已停止。

### A.11 里程碑 2b：赛道几何观测与 4 帧几何 BC（2026-12-09，未通过）

**实现**

- `kartrl.ts` 新增 `KART_GEOM_OBS=1`：预采样一圈中心线表（每 10 m，位置、切线、左右墙宽、带符号曲率）。
  观测槽 87..151 改为 **12 个前视点 × 5 维**（dx/100、dz/100、dy/30、leftW/20、rightW/20）+
  **5 个 local**（横向偏移、左右余量、30 m/80 m 内最大曲率）；关闭时保持原 line obs 不变。
- 宽度射线用 `surface.queryBest(..., true)`（包含墙），上限 30 m；起点左右各约 15 m。
- `bc_collect.py --geom-obs` 重采专家：`expert-91904-geom.npz`，5744 条；专家回放仍 **精确 91.904 s**。
- `bc_pretrain.py --frame-stack 4`（608 维输入）训练几何 BC：**val loss 0.1549**（单帧线 BC 0.163），
  逐头 val acc 0.88–1.0。
- `train_offpolicy.py --geom-obs` + 608 维 `--bc-init`；`bc_race.py` 支持 `frameStack`/geometry。

**修掉的两个推理 bug**

1. **608 维 BC 初始化静默加载 0 个参数**：BC checkpoint 的键是 `actor.0.weight`，`Actor` 模块的键是
   `net.0.weight`；`load_state_dict(..., strict=False)` 不做名称映射，导致 eval 用随机策略（80 m）。
   修复：`actor.` → `net.` 前缀映射，并检查 missing/unexpected keys；修复后 eval 773 m。
2. **`bc_race.py` 初始 4 帧用了未归一化的 raw obs**；改为归一化后，几何 BC 闭环从 **400.9 m → 773.5 m**，
   与 `train_offpolicy` 的 BC 初始化评估（773 m）一致。之前的 400.9 m 是推理 bug，不是几何观测的问题。

**2b off-policy 短跑（2026-12-09，已停止）**

- 配置：8 envs、4 帧几何 obs、BC init、RSI 0.4/1200 ticks、KL 2.0、BC CE 2.0、actor lr 1e-5、
  actor-every 3、EMA tau 0.01、20k updates（0.23 h）。
- BC 基准：full-start **773.5 m**，`rsi_mean` **393**。
- EMA full-start（1k→20k）：
  191 / 257 / 709 / 221 / 709 / 400 / 710 / 241 / 402 / 402 / 708 / 225 / 240 / 400 / 728 / 237 / 241 /
  401 / 241 / 241 m；**从未超过 773.5 m**，末点 241 m。
- `rsi_mean`：400 / 394 / 357 / 315 / 378 / 330 / 397 / 383 / 380 / 395 / 310 / 369 / 356 / 368 / 345 /
  341 / 354 / 317 / 330 / 323；低于 BC 的 393。
- 结论：**2b 门槛未通过**（EMA 没有稳步高于 4 帧几何 BC 基准）。

**关键诊断：critic 排序反了**

在专家 5744 个状态上（BC argmax 与专家动作一致率 95.5%），用 `offpolicy-2b/best.pt`（15k updates）：

| 动作 | Q mean | Q median |
|---|---:|---:|
| 专家动作 | **−22.4** | −25.9 |
| BC argmax | **−22.4** | −25.9 |
| 随机动作 | **−17.0** | −19.4 |

- `frac Q(expert) > Q(BC) = 0.118`；Q 在专家起点约 **−31**，而专家轨迹折扣回报约 **+1.8**（不含终点 +50）；
  Q 只在终点附近升到 +40（+50 完赛奖励）。
- 因此 AWAC 的正优势权重更偏向随机/在线动作，actor 被推离 BC；这是 200–730 m 震荡、始终低于 BC 的直接原因。
- 可能根因（尚未验证）：online 的 stall/撞墙惩罚让 Q 在失败状态学到较大负值，50% demo 监督不足以把专家状态
  拉回正；target 自举形成负值固定点。**不要再用这个 critic 直接解冻 actor，也不要先进 2c。**

**下一步（按优先级）**

1. 先修 critic：用 demo-only 或 CQL/BCQ 约束 Q，验收条件是 **Q(expert) > Q(random)** 且专家状态 Q 与
   Monte-Carlo 回报同号；再解冻 actor。
2. 若单条专家轨迹仍不够，改用 DAgger 恢复数据或多条专家轨迹，再谈 off-policy。
3. 2c（201 GPU learner）必须等 critic 排序正确后再上，否则只会放大同一问题。

### A.12 2b 续：critic 负向螺旋修复与 Step 1/2（2026-12-09）

**根因（用户诊断，已复现）**

- `train_offpolicy.py` 的 target 原来写的是
  `torch.min(q1_target(nxt), q2_target(nxt))` 再 `sum(dim=(1,2))`，即**先逐头 min，再求和**。
- Q loss 只约束 7 个头的**和**，不约束单头偏置；q1/q2 可以在单头上漂出相反常数而 sum 不变。
  此时 `sum_h min(q1_h, q2_h) << min(sum_h q1_h, sum_h q2_h)`，每次 Bellman 自举都往 target 注入
  一大块负偏置，把 Q 拖到 −20~−30。
- 这解释了为什么 `Q(expert)=-22.4`、`Q(random)=-17.0`：只有数据里执行过的专家/BC 动作被负向 TD 螺旋
  往下拽；随机动作没有被 `q_loss` 监督，停在 0 附近。

**代码修复**

1. target 改为先分别算两个 critic 的标量软价值，再取 min：
   `v2_1=(p2*q1_target(nxt)).sum(...)`、`v2_2=(p2*q2_target(nxt)).sum(...)`、
   `v2=min(v2_1,v2_2)+alpha*ent2`。
2. AWAC 的 `v` 和 `q_data` 同样改为**先按 7 头求和，再对标量取 min**。
3. `QNet` 改为 dueling：`V(s)/H + A_h(s,a) - A_h.mean(-1)`，从结构上锁死各头常数漂移。
4. 加 CQL 保守项：每头 `logsumexp(q) - q_taken`，`--cql-weight` 默认 0.05。
5. `--eval-every 0` 可关闭 eval（Step 1 不需要评估）。

**Step 1：冻结 actor，只训 critic（5k updates，0.04 h）**

配置：8 envs、4 帧几何 obs、BC init、`--actor-warmup-updates 5000`、CQL 0.05、`--eval-every 0`。
在专家 5744 个状态上（BC argmax 与专家一致率 95.2%）：

| 动作 | Q mean | Q median |
|---|---:|---:|
| 专家动作 | **+1.513** | +0.489 |
| BC argmax | +1.559 | +0.528 |
| 随机动作 | **−11.361** | −11.344 |

- `frac Q(expert) > Q(random) = 1.000`；Q-MC 相关系数 **0.825**。
- 抽样：起点 Q −1.63 / MC +1.82；1800 Q +1.42 / MC +2.19；5400 Q +0.45 / MC +19.21；
  5700 Q +43.41 / MC +44.20。中后段正号且量级贴近 MC；起点仍偏负，但排序和相关性已通过。
- **Step 1 通过**：critic 不再把随机动作排在专家动作之上。

**Step 2：解冻 actor（从 Step 1 checkpoint resume，20k 上限，7k 时停止）**

eval（1k→6k）：715 / **1326** / 236 / 235 / 222 / 222 m；`rsi_mean`：416 / 390 / 363 / 335 / 319 / 358。
2k 时 **1326 m** 是首次超过几何 BC 的 773.5 m，但随后又掉到 222–236 m。

- 在 Step 2 的 6984 updates checkpoint 上重跑 critic 体检：
  Q(expert) **+2.353** / median +0.275，Q(random) **−14.927**，排序正确率 **100%**，Q-MC corr **0.971**。
- **critic 仍然健康，掉下去的是 actor**。因此问题不在 Q 的负向螺旋，而在 actor 更新目标/数据：
  AWAC 的正优势权重仍会吸收 online 的坏动作，KL/BC 锚定不足以阻止确定性 eval 崩掉。
- **2b 仍未通过**；不要进 2c。

**下一步（按优先级，不要无休止调参）**

1. actor 只在 **demo 数据**上更新（或 online 权重降到 0.1），先验证能否稳定守住 773.5 m 并缓慢爬升。
2. 若仍掉，改用 **Q-filtered BC**（不更新 actor，eval 时用 Q 在 BC 的 top-k 动作里重排），
   或加 DAgger 恢复数据；这两条都比继续调 KL/lr 更有信息量。
3. critic/actor 都稳定后再进 2c（201 GPU learner）。

### A.13 2b 续二：CQL/AWAC 修复、Q-filtered BC 与干净 critic（2026-12-09）

**代码修复**

1. **CQL 只在 demo 半 batch 计算**：原来 CQL 作用于整批，包括 online；在 online 状态上它会抬高
   “已执行的撞墙动作”相对其他动作的 Q，制造虚假正优势。现在 `q1_all[:n_demo]` / `q2_all[:n_demo]`，
   online 只受 TD 监督。
2. **AWAC 严格按原始 advantage 过滤**：原来 `(adv - adv.mean()) / adv.std()` 在均值为负时，会把
   `adv=-1.5` 的坏动作洗成正权重；现在 `advantage > 0`、`scale=std.clamp(min=0.5)`、`exp(adv/scale*beta)`。
3. `bc_race.py` 新增 `--q-checkpoint / --q-lambda`：用 twin-Q 对 BC log-prob 逐头重排动作。

**Q-filtered BC（冻结 4 帧几何 BC，零训练）**

| critic | λ=0 | 0.02 | 0.05 | 0.2 | 0.5 |
|---|---:|---:|---:|---:|---:|
| Step 1（旧全 batch CQL） | 773.5 | — | **775.3** | 287.2 | 227.0 |
| Step 2（6.9k） | — | 742.6 | 745.3 | 703.4 | 400.1 |

结论：critic 在专家状态上排序正确（100%、corr 0.97），但其**逐状态动作偏好**不足以改进 BC；
λ 增大反而放大 Q 误差，不能靠重排动作过关。

**干净 critic（demo-only CQL，actor 冻结 5k）**

- Q(expert) **+1.424** / median +0.363，Q(random) **−14.934**，排序正确率 **100%**，Q-MC corr **0.825**。
- 说明 demo-only CQL 没有破坏专家状态排序，可以用于后续 actor 训练。

**解冻 actor 的两次重跑**

| run | critic 来源 | eval（1k→） | rsi_mean |
|---|---|---|---|
| `offpolicy-2b-fixed2` | 旧全 batch CQL critic | 285 / 204 / 204 / 236 / 745 / 236 m | 369 / 348 / 326 / 324 / 367 / 326 |
| `offpolicy-2b-fixed3` | 干净 critic2 | 285 / 239 / 715 / 257 / 400 m | 355 / 344 / 376 / 392 / 371 |

- 两次都在 1k 内从 BC 773.5 掉到 285 m 左右；CQL/AWAC 修复没有解决 actor 退化。
- fixed2 用的是旧全 batch CQL 的 critic，online 动作 Q 已被污染；fixed3 用干净 critic 仍然退化，
  因此**不是旧 Q 残留的问题**。

**结论**

- critic 健康（排序 100%、corr 0.97–0.825），Q-filtered BC 推不过 773.5；干净 critic + 两处修复后
  AWAC actor 仍在 1k 内退化。**问题在 actor 更新目标/单条专家轨迹数据，不在 Q。**
- 按计划切 **DAgger / 多轨迹恢复数据**，不再调 KL/lr；2c（201 GPU）仍未启动。

### A.14 多轨迹回放与数据集（2026-12-09，4/13 通过）

**来源**：`figure/` 下 13 个 `kart-ai-live-trajectory-v1` JSON（全部 village_R01 / kart 1636 / 2 圈；
其中 3 个是 8 ms 采样，其余 16 ms）。

**做法**

- 新增 `webclone/rl/bc_collect_multi.py`：逐条调用 `bc_collect.py --geom-obs` 回放；
  8 ms 轨迹按 16 ms 合并（两个 8 ms tick 的 edges 合并，Held+Pulse 编码失败则退化为取偶数 tick）；
  只保留 `outcome==1` 且回放时间与源成绩误差 ≤200 ms 的轨迹。
- `bc_collect.py` 的 `--reference` 改为可选（默认空），几何观测回放不再依赖旧 KSV 参考线。

**回放结果（13 条）**

| 源文件 | 采样 | 结果 | 回放 / 源时间 |
|---|---:|---|---|
| `highway_...93.008s...` | 16 ms | **KEEP** | 93.008 / 92.992 s |
| `stage2_step775102464_94.496s` | 16 ms | **KEEP** | 94.496 / 94.480 s |
| `stage2_step147824640_97.984s` | 16 ms | **KEEP** | 97.984 / 97.968 s |
| `stage2_step157544448_7421m` | 16 ms | **KEEP** | 99.952 / 99.936 s |
| `01m42.336-兩圈零碰牆` | 16 ms | DROP outcome=3 | 5783 ticks（约 92.5 s 处 stuck） |
| `best_clean_s2_01m36s09` | 16 ms | DROP outcome=4 | 4220 ticks（约 67.5 s） |
| `best_clean_s2_01m37s39` | 16 ms | DROP outcome=4 | 2832 ticks（约 45.3 s） |
| `village_R01_...01m31s82` | 16 ms | DROP outcome=4 | 3600 ticks（约 57.6 s） |
| `village_R01_k1636_DriftNeuron_98.896` | 16 ms | DROP outcome=4 | 1023 ticks（约 16.4 s） |
| `WhiteKnightXUN_Stock_103200` | 16 ms | DROP outcome=4 | 526 ticks（约 8.4 s） |
| `k1636_v170_93008` | 8 ms | DROP outcome=4 | 819 ticks（约 13.1 s） |
| `snapshot_1m31s408` | 8 ms | DROP outcome=4 | 391 ticks（约 6.3 s） |
| `village_R01_...ms8...01m35s08` | 8 ms | DROP outcome=4 | 412 ticks（约 6.6 s） |

- 结论：**4/13 精确完赛**，都是 16 ms 轨迹（93.0/94.5/98.0/99.9 s，速度覆盖仍不错）；
  9 条 open-loop 回放脱轨，早期/中后期都有。8 ms 的 3 条即使合并到 16 ms 也全部早期脱轨。
- 脱轨原因尚未最终定位：可能是录制 build/physics 帧率、起步计时偏移或双喷处理不同；
  不是 geometry 观测问题（4 条 geometry 回放与源时间误差均 16 ms）。

**数据集**

- `selfdrive/bc-dataset/multi-13-geom.npz`：**24,090 帧 / 4 条轨迹**，每条都已完赛。
- 字段：`obs[24090,152]`、`states[24090,7]`、`actions[24090]`、`reward/done/outcome/progress/raceMs/timeMs`，
  以及 `traj_id[24090]`、`traj_start[4]`、`traj_len[4]`、`traj_race_s[4]`、`traj_name[4]`。
- 边界校验：`traj_start=[0,5813,11937,18184]`、`traj_len=[5813,6124,6247,5906]`；
  4 条 `done/outcome=(1,1)`；geometry 段有限、std 0.454。
- **切 4 帧堆叠时必须按 `traj_id` 分段**，每条轨迹前 3 帧重复自己的第 0 帧，禁止跨轨迹拼接。

**下一步（待确认）**

- 用这 4 条（24k 帧）训 4 帧几何 BC：per-trajectory 堆叠、hidden 512、等权 vs 成绩加权
  （`w=exp(-0.2*(race_s-91.0))`），然后用 `bc_race.py` 测闭环。
- 由于只有 4/13，先确认是直接用这 4 条，还是先补做脱轨轨迹的录制设置排查（8 ms / 起步偏移 / 双喷）。
  多轨迹 BC 尚未开始。

### A.15 多轨迹 4 帧几何 BC 与救援扫描（2026-12-09）

**训练设置**

- 数据：`multi-13-geom.npz`，24,090 帧 / 4 条；按 `traj_id` 分段构造 4 帧堆叠，
  每条轨迹前 3 帧重复自己的第 0 帧，禁止跨轨迹。
- `bc_pretrain.py` 新增 `--hidden`、`--race-weight-scale`；加权 `w=exp(-scale*(race_s-min_race_s))`，
  scale 0.18 → 93.008 s 权 1.0、99.952 s 权约 0.28。
- `bc_race.py` 从 checkpoint 读取 `hidden`，`--reference` 改为可选。

**闭环结果**

| hidden | 权重 | best val | BC 闭环 |
|---:|---|---:|---:|
| 512 | 等权 | 0.1757 | 272.3 m |
| 512 | 加权 0.18 | 0.1848 | 498.6 m |
| 256 | 等权 | 0.1740 | 366.5 m |
| 256 | 加权 0.18 | 0.1825 | **1028.6 m** |

- 单轨迹 4 帧几何 BC = **773.5 m**；多轨迹只有 256 加权超过它（+33%），但离 3000 m/完赛仍很远。
- 训练 loss 降到 0.005–0.015，val loss 在 epoch 10 后持续上升；保存的是 epoch 10 的 best-val 模型，
  过拟合明显。512 比 256 更差，说明不是容量不足。
- **主因判断：多轨迹动作多模态冲突**。同一视觉状态附近，4 条轨迹的走线、刹车点、漂移/双喷时机不同，
  确定性 MLP 会把多种动作平均，闭环偏离；增加 hidden 只会加剧。

**救援扫描（6 条 16 ms 脱轨轨迹）**

| 变体 | 结果 |
|---|---|
| `KART_DUAL_BOOST=auto`，expertStart=1 | 与 assist 的 tick 数完全相同，仍未完赛 |
| `KART_DUAL_BOOST=assist`，expertStart=0 | 更早脱轨（654 / 1700 / 1205 / 594 / 1200 / 479 ticks） |
| `KART_DUAL_BOOST=auto`，expertStart=0 | 同上 |

- 结论：脱轨**不是**双喷 auto/assist 或 preStart 开关；更像录制 build/physics 版本差异。
  当前可用数据就是 4 条 / 24,090 帧。

**下一步（按优先级）**

1. 不要继续加大 hidden 或成绩权重；多模态是结构问题。
   若继续多轨迹 BC：加 progress/phase 条件、mixture 或 GRU；或只保留 93.0 s 轨迹做快线 specialization。
2. 更实际：用 256 加权 **1028.6 m** 作为 BC init/参考，进入第 3 步 PPO
   （geom obs + 4 帧 + BC-KL + RSI），让 PPO 探索跳出 4 条轨迹的模仿上限。
3. 2c（201 GPU）仍未启动。

### A.16 第 3 步 PPO：几何 + 4 帧 + BC-KL（2026-12-09，未通过）

**train.py 接入**

- `--geom-obs`：设置 `KART_GEOM_OBS=1`、`KART_LINE_OBS=0`，彻底关掉人类线。
- `--frame-stack 4`：新增按 env 维护的 `FrameStack`（oldest→newest，4×152=608）；
  rollout、`drive_race`、warmup 都走同一套栈。
- `--norm-clamp 10`：BC 训练用的是 clamp 10；`train.py` 默认 clamp 8 会截断 34+ 个归一化特征，
  Round 0 从 1029 m 掉到 236 m。BC 初始化必须显式传 10。
- `frame_stack_weights`：BC 的 152 维 `obs_mean/obs_var` tile 到 608；actor 已按 608 输入训练，直接加载；
  BC checkpoint 没有 `critic.*`，critic 由 40 轮冻结期预热。
- `--bc-kl 0.5 --bc-kl-decay-hours 6`：冻结 `bc_ref`，在每个 rollout state 上加
  `KL(bc_ref || pi)`，6 h 线性退火；`bc_kl>0` 时冻结 obs 归一化并跳过随机 warmup。
- `--finish-bonus 500`：完赛奖励；其余为原生前进米数 + 撞墙/救援惩罚，无 KSV/人类线 pace。
- **freeze 时序修复**：原来 `bc_schedule["freeze_actor"]` 在 `learn` 之后才置位，Round 1 会先更新一次 actor；
  现在初始化即 `bool(--freeze-actor-rounds)`，Round 1 起就是 BC。

**三个关键坑**

1. **norm clamp 8 vs 10**：同一 BC checkpoint，`--race` 用 clamp 10 复现 1029 m，训练 eval 用默认 8 只有 236 m。
2. **freeze 首轮泄漏**：Round 1 偷跑一次 actor 更新，eval 从 1029 掉到 289；修正后 Round 1–40 稳定 1029。
3. **RSI 相对路径静默失效**：env-server 的 cwd 是 `webclone/KartSim-src/client`；`KART_RSI_ACTIONS` 传相对路径
   （`selfdrive/...`）时 `existsSync` 失败，RSI 被静默关闭。必须传绝对路径
   `/home/ndsc/KartSim/kart-train/selfdrive/bc-dataset/expert-93008-actions.u16`。

**运行结果**

- `ppo-geom-1`（RSI 相对路径，实际关闭）：round 60/80/100 det = **242 / 245 / 246 m**，解冻后立即崩；
  0.39 h 停止。
- `ppo-geom-2`（RSI 绝对路径，160 envs，BC-KL 0.5，freeze 40，6 h 预算）：

| round | det |
|---:|---:|
| 0 / 20 / 40 | **1029 m**（BC 精确复现） |
| 60 | 963 m |
| 80 | **1812 m** |
| 100 | 257 m |
| 120 | 262 m |
| 140 | 254 m |
| 160 | 979 m |

- `median=inf`、`best=None`；round 80 的 1812 m 是几何观测下的最好 deterministic，但随后又崩回 ~260。
- 0.82 h / round 160 停止（6 h 预算未用完）。

**结论**

- BC 初始化、608 帧堆叠、geometry obs、RSI、BC-KL 链路都已打通；RSI 是解冻后不立刻崩的关键
  （关闭时 242–246 m，开启后 963–1812 m）。
- 但 **BC-KL 0.5 不能阻止确定性策略在解冻后崩**：80 轮 1812 m 后仍掉回 254–262 m，160 轮 979 m；
  没有达到“稳定 2000–3000 m”的门槛。不是 critic 排序问题（A.12/A.13 已修）。
- 下一步（待定）：KL 提到 1.0–2.0 或加 demo BC CE；降低 actor lr/增加 actor-every；eval 改用 EMA；
  或从 round 80 的 1812 m checkpoint 继续。2c 未启动。

**后续：ppo-geom-3（2026-12-09，KL 1.2，跑到 600 轮停止）**

- 复核后认为 `ppo-geom-2` 的 100–140 轮低谷（257/262/254 m）与 m1b 的 80–120 轮低谷同型，
  160 轮已弹回 979 m，不应提前停止；同轮次下 ppo-geom-2 明显领先 m1b（40: 1029 vs 660；
  80: 1812 vs 263；160: 979 vs 772）。
- 已从头重启 `ppo-geom-3`：唯一改动 `--bc-kl 1.2`（原 0.5），其余与 ppo-geom-2 完全一致
  （160 envs、RSI 0.5/1200、freeze 40、lr 3e-5、entropy 0.0005、6 h）。
- **结果（round 20→600）**：20/40 = 1029 m；60/80 = 274/272 m；100/120/140/160 =
  253/487/231/974 m；180/200/.../280 = 271…398 m；300 = **1009 m**；320–380 = 264–467 m；
  400/420 = 955/967 m；440–480 = 256–247–256 m；500/520/540/560/580 =
  991/259/**1024**/251/402 m；**600 = 871 m**。
- 本 run 最好 det 是 round 540 的 **1024 m**；`median=inf`、`best=None`。**从未超过 2000 m。**
- 3.24 h / 600 轮 / 约 49M decisions 停止（6 h 预算未用完）；checkpoint 在
  `webclone/rl/runs/ppo-geom-3/`，日志 `selfdrive/ppo-geom-3.log`。
- **KL 1.2 比 KL 0.5 更差**：同轮 60/80，KL 0.5 是 963/1812 m，KL 1.2 只有 274/272 m；
  后期也没有新高峰。按决策数对齐，m1b 在约 36–39M decisions 已到 3097 m，本 run 同量级仍在 250–1000 m。
- 结论：KL 1.2 这条“加大锚定”的路线失败，不是“再跑久一点就会好”。下一步应改
  eval（EMA actor）/ 加 demo BC CE / 改 actor 更新节奏，而不是继续拉长训练。2c 未启动。

**ppo-geom-4：`--bc-kl 0` + 多轨迹 demo BC CE 0.4 + EMA eval（2026-12-09，验证中）**

- 代码：
  - `--bc-data` 支持 `traj_id` 分段的 4 帧 608 栈（`demo_frame_stack`），BC CE 改为**无权重**；
  - `--bc-kl 0` 时不再冻结全状态 KL；`--bc-data` 模式也冻结 `obs_mean/obs_var`
    （`if args.bc_kl <= 0 and not args.bc_data: policy.update_norm(...)`）；
  - 新增只读 `--ema-tau 0.05`：每轮更新 `ema_policy`，eval 同步打印 `EMA RACE ... det`，不影响训练/best。
- 8-env smoke：freeze 2 轮，解冻后 round 4 det **1852 m**。
- 160-env 正式验证（`--hours 1.8`，实际跑到 round 275+）：
  - round 20/40（freeze 期）= **1029 m**；60 = 978 m；80 = 363 m；100 = 565 m；
  - round 120 = **3006 m**（突破 3000）；140 = 3100 m；160 = **6837 m**；
  - round 180 = **首次完赛 183.39 s**；200 = 169.42 s；220 = 154.66 s；
    240 = 160.67 s；260 = **150.40 s（best）**；
  - EMA det：180 = 177.09 s（完赛）、220 = 170.48 s、240 = 161.65 s、260 = 167.01 s；
    主 det 反而更好，EMA 只作为平滑参考。
  - 训练 round 274：速度 **186.7 km/h**、episode 2084 m、stalled **0.00**、entropy 1.42。
- 1.8 h 窗口最终（round 300–400）：300 = **142.58 s（best）**；320 = noProgress 115.46 s（5662 m）；
  340 = 149.38 s；360 = 149.09 s；380 = 145.71 s；400 = 147.17 s；best **142.576 s**，随后自动停止。
- 2026-12-10 从 best.pt `--resume` 启动 6 h 速度阶段：`KART_RSI_PROBABILITY=0.2`、
  `--official 0.8`（约 64% full-start + 16% RSI + 20% practice）、`--freeze-actor-rounds 0`、
  BC CE 0.4/4 h、`--bc-kl 0`；日志 `selfdrive/ppo-geom-4b.log`。
- **按用户要求停止**（影响其他实验）：round 360 / 0.25 h。期间 round 340 = noProgress 153.15 s（6855 m）、
  round 360 = finished 151.41 s；best 仍是验证阶段的 **142.576 s**，6 h 阶段没有超过它。
  所有 `train.py` / `env-server` 已退出（202 上无本轮训练进程）。
- 修了 608 checkpoint 的 resume 检查：layout check 现在接受 `EXPECTED_OBS_DIM * frame_stack`
  （之前把 608 当成“retired observation layout”拒绝续训）。
- 结论：**demo BC CE 0.4 + `bc_kl 0` 路线有效**，从 1029 m 围栏突破到稳定完赛，best **142.576 s**；
  但仍慢于 league1 的 106.05 s，6 h 速度阶段继续冲 <106 s；EMA 不作为选择依据。

**ppo-geom-speed1：自博弈提速（2026-12-10，完成，best 100.256 s）**

- Ghost：从 `webclone/rl/runs/ppo-geom-4/records/00300-142.576s.ksv` 用 `selfdrive/build_reference.py`
  构建 `selfdrive/ghosts/ghost-142576.json`（1426 samples、3455 line points、timeMs=142576、
  finishProgress=6906.6）。注意 `build_reference.py` 的 KSV 参数必须是**绝对路径**（它 cwd 到 client）。
- 配置：从 `runs/ppo-geom-4/best.pt`（142.576 s）`--init`；`--ksv-reference ghost-142576.json
  --ksv-time-reward 100 --ksv-route-reward 0`；`--geom-obs --frame-stack 4 --norm-clamp 10
  --held-pulse --repeat 1`；`--official 0.8`、RSI 0.2、`--bc-weight 0.15 --bc-decay-hours 3`、
  `--bc-kl 0`、`--ema-tau 0.05`、`--freeze-actor-rounds 0`、`--lr 5e-5`、entropy 0.0005、
  finish bonus 500、160 envs、6 h。
- 关键结果：round 20 141.10 s；40 136.38 s；100 122.02 s；200 119.18 s；400 112.74 s；
  600 **104.45 s**；800 103.74 s；1000 101.25 s；**round 1080 = 100.26 s（best，0 碰撞，
  27 boosters，50% drifting，final 500 m 6.56 s）**；1200 101.02 s；1480 100.51 s。
- 末段 400 轮稳定在 **100.5–101.5 s**，每次 eval 都完赛；EMA 约 100.6–101.0 s，只作参考。
- **已超过 league1 106.05 s 和 m1b 108.42 s**；距专家 91.904 s 还差 8.35 s。
- 第二段 `ppo-geom-speed2` 已启动：从 100.256 s best `--init`，新 ghost
  `selfdrive/ghosts/ghost-100256.json`（100.256 s），`--ksv-time-reward 100`、
  `--bc-weight 0`（仅用于冻结 obs 归一化）、`--lr 3e-5`、official 0.8、RSI 0.2、6 h。
  日志 `selfdrive/ppo-geom-speed2.log`。

**ppo-geom-speed2 / target97（2026-12-10）**

- speed2：从 100.256 s best `--init`，追 `ghost-100256.json`（100.256 s），`bc_weight 0`、
  `lr 3e-5`、official 0.8、RSI 0.2、160 envs、6 h。
- 曲线（round: det）：20 101.30；60 101.55；100 101.41；140 102.38；180 100.74；220 100.42；
  300 100.77；360 100.45；400 100.82；**420 99.888（best，0 碰撞）**；440 100.64；460 100.30；
  500 101.26。
- 2 h / 500 轮形成 **100.3–102.4 s 平台**，没有出现预期的 97–98 s 第一波；entropy 在 0.87–1.01
  徘徊、没有下降到 0.5–0.7；训练 260+ km/h、stalled 0。
- 原因：ghost 只比策略快 0.37 s，dense pace 梯度已经饱和。已停止 speed2。
- 新目标：用 `league.build_target(ghost-100256, 97.0)` 压出 `selfdrive/ghosts/target-97.000.json`
  （progress/line 不变，时间轴压到 97 s），从 `runs/ppo-geom-speed2/best.pt`（99.888 s）启动
  `ppo-geom-target97`：`--ksv-time-reward 100`、`bc_weight 0`、`lr 3e-5`、official 0.8、
  RSI 0.2、6 h；日志 `selfdrive/ppo-geom-target97.log`。
- target97 结果：2.23 h / 560 轮，best **99.824 s**（round 400），560 轮 100.11 s；
  大部分 eval 100.1–102.0 s；entropy 从 0.86 升到 **1.10**，stalled 0、训练 260+ km/h。
- **97 s 目标没有转化为提速**（只快 0.064 s），已停止。判断：策略在 ~100 s 附近存在行为/局部上限，
  不是 ghost 梯度问题。下一步候选：`--entropy 0.0002` + 极小时间惩罚、`--wall-speed-penalty 0.3`、
  RSI 换成当前最快轨迹；或接受 99.824 s 作为当前里程碑。

**close1 / pb_polish v0（2026-12-10）**

- close1 从 99.824 s best 启动：entropy 0.0001、`KART_TIME_PENALTY=0.03`、wall-speed 0.3、
  lr 1.5e-5、official 1.0、99.824 ghost + ksv-time 40。round 20/40/60/80/100/120 =
  100.05/100.16/100.53/99.89/100.32/**99.81 s（best 99.808）**；0.44 h 停止。
- `polish_trace.py` 从 close1 best.pt 导出确定性轨迹：**6238 ticks、99.808 s、7422 m**；
  文件 `selfdrive/polish/close1-99808.npz` + `.u16`。
- `pb_polish.py` v0：150 tick 扇区、30 overlap、尾 120；对 drift/boost/exceed 的单键 state 序列
  做 ±1..4 拍平移；50 个扇区 × 24 候选，局部收益：
  - sector 2400 `drift -4`：**+13.8 m** 出口进度；
  - sector 480 `drift +3`：+4.9 m；sector 360 `drift -2`：+3.7 m；
  - sector 3240 `drift -4`：+3.2 m；其余 ≤1.7 m。
- **全圈验证**：baseline 99.808 s（精确复现），所有局部最优候选跑完整 2 圈后
  **0 个超过 99.808 s**（`RESULT pb_polish no candidate improved the full race`）。
- 结论：单键 state 平移的 v0 扰动空间太窄，局部出口收益会在后续赛段被抵消。
  下一步 v1：边沿级 ±1..5 拍 + 双喷/EX 触发窗口 + 扇区衔接验证；若仍无全圈收益，再转 SimBa。

**pb_polish v1：闭环后缀 + 转向联动（2026-12-10）**

- v0 全圈失败的原因：候选扇区结束后仍**开环回放原后缀**，局部领先 13.8 m 后整个后段输入相位错位。
- v1 改动（`webclone/rl/pb_polish_v1.py`）：
  - 扇区结束后由 `runs/ppo-geom-close1/best.pt` 根据实时 4 帧 obs **闭环接管到终点**，并记录新动作序列；
  - drift 平移时同步平移 left/right；
  - 去掉 `np.roll` 回绕，改为边界补 off。
- 验证（`--sector-list 360,480,2400,3240 --top 2`）：
  - baseline 闭环 **99.808 s 精确复现**；
  - sector 360 drift −1 = 100.544 s；sector 3240 drift −3 = 99.856 s；
  - 其余候选多为 **no-op，仍精确 99.808 s**（boost/exceed 的块平移在多数扇区不改变实际按键）；
  - **0 个候选超过 baseline**。
- 结论：闭环后缀修正了 v0 的相位错误，但“单键整段平移”的扰动空间仍然太窄/大量 no-op；
  下一步应做**边沿级 ±1..5 拍 + 双喷/EX 触发窗口**，若仍无全圈收益再转 SimBa。

### A.17 SimBa 网络与纯时间训练（2026-12-11）

**实现**

- `train.py`：
  - 新增 `SimBaBlock`（Pre-LN → Linear(2h) → SiLU → Linear(h) + residual）和 `SimBaMLP`；
  - `--arch simba --hidden 512 --simba-blocks 3`；Actor/Critic 各自独立 SimBa 主干；
  - `--entropy-penalty`：正向系数加到 loss 上，主动把 entropy 往下压（原来的 `--entropy` 只是调小探索奖励）；
  - `--elite-data / --elite-weight / --elite-decay-hours`：SIL 精英 CE 接口（608 obs + states）；
  - `frame_stack_weights` 支持 SimBa 的 `actor.inp.weight`。
- `distill_simba.py`：教师 `close1/best.pt`（99.808 s MLP）+ trace `close1-99808.npz`；
  KL + hard CE 对齐教师 argmax + value MSE；按 trace mismatch 数保存。

**蒸馏迭代**

| 版本 | 关键设置 | trace 逐头 argmax / mismatch | Round 0 |
|---|---|---|---|
| v1 | KL + demo CE, 30 epochs | 0.87–0.998 | 628 m，111 碰撞 |
| v2 | hard CE + KL, trace-only, 100 epochs | 0.996–1.0，48 ticks | 838 m |
| v3 | hard CE 5 + KL 0.1, 300 epochs | 接近 1.0，**2 ticks**（61/69） | 577 m |
| **v4** | 从 v3 微调，hard CE 20 / KL 0 | **0 mismatch** | **99.81 s，0 碰撞** |

- 关键：逐头 argmax 0.996 仍然在 tick 61/69 分叉；必须把 mismatch 压到 0，Round 0 才精确复现。
- 采样动作仍然脆弱（sample 808–2772 m），需要 PPO 继续训练。

**纯时间 SimBa 训练（ppo-simba-pure1b）**

- 从 v4 `--init`，`--arch simba --hidden 512 --simba-blocks 3`；
- 无 KSV/ghost：`KART_TIME_PENALTY=0.02`、`--wall-speed-penalty 0.3`、`--finish-bonus 500`；
- `--official 0.85`、RSI 0.15（教师 99.808 轨迹 `close1-99808.u16`）、BC CE 0.1/2 h；
- `--entropy 0.00005`、`--entropy-penalty 0.0005`、`--lr 3e-5`、EMA 0.05；
- 160 envs、6 h、eval 20。
- CPU 测量：4 线程只有 688 fps（update 88%）；`--torch-threads 12 --inference-threads 4` 后
  1.3–2.9k fps（update 57–78%），仍然 update-bound。前几轮 entropy 0.08–0.32、速度 188 km/h。
- **状态（2026-12-11 09:35，round 122 / 2.08 h）**：eval 20/40/60/80/100/120 =
  660 m / 1075 m / 143.44 s / stuck 1338 m / 125.71 s / **125.30 s（best）**；
  训练 220.7 km/h、episode 5340 m、stalled 0、entropy 0.74、fps 1.4k、update 77%。RUNNING。
- 如果 6 h 内 update 仍是瓶颈，按计划把 learner 放到 201 GPU（202 只跑 env-server）。

### A.8 快速命令

```bash
# 202 上复核当前最好 deterministic
cd /home/<user>/KartSim/kart-train/webclone/rl
KART_LINE_OBS=0 KART_PACE_MODE=time ... \
python -u train.py ... --race --init selfdrive/pack/runs/league1/best.pt

# 专家 Held+Pulse 回放（应 91.904 s）
KART_DUAL_BOOST=assist KART_EXPERT_START=1 KART_LINE_OBS=1 \
python bc_collect.py --fingering /home/<user>/kartsim-refs/village_R01_k1636_v56-ZeroHit_91.904_fingering.json \
  --reference /home/<user>/kartsim-refs/ksv-ref-checkpoints.rebuilt-20261207.json \
  --out selfdrive/bc-dataset/expert-91904.npz
```

更详细的实验记录：

- `docs/106s-plateau-20261208.md`：问题报告、根因、阶段 A/B 与双进度轴；
- `docs/fixes-20261208.md`：逐项代码改动、命令、避坑；
- `docs/bc-pretrain-plan.md`：BC/DAgger/动作空间计划与结果；
- `results/20261208-stageA/`、`results/20261208-stageB/`、`results/20261208-pace/`、`results/bc-replay-20261208/`、`results/bc-prototype-20261208/`：原始 config/progress/log 与汇总。

---

> **以下 §0–§10 是 2026-12-07 的历史记录，保留用于追溯；当前状态以 A 节为准。**



## 0. 一句话现状

- 从 bootstrap 的 134.304s 一路降到 **106.05s deterministic / 106.46s 5 场中位 / 105.248s 单场**；比旧的 `long-w100`（109.104s）快约 3 秒。
- 本轮阶段 2 的真正突破是 **no-line 观测 + 自博弈 ghost 池 + dense pace reward + 3e-5 低学习率 + 5 场 eval/det 判据**，不是 checkpoint 过门奖励本身。
- 距离 AI 历史最好 **98.416s** 还差 **7.63s**；距离专家线 **91.904s** 还差 **14.15s**。
- 纯 self-play 已经在 106 附近平台；**最后 5–8 秒需要 expert-line fine-tune**（用 91.904 的 920 点专家线做观测/奖励参考），不要把时间继续砸在纯 self-play 上。
- 201 只有 GPU 空闲，CPU 被其他任务占用；本轮没有用 201 训练。201 只适合将来做纯 GPU learner，且双机实测更慢，优先用 202 CPU。

---

## 1. 结果（重点）

### 1.1 当前结果总表

| run | 配置 | 最好 det | 最好中位 | 最好单场 | 备注 |
|---|---|---:|---:|---:|---|
| `league1` | no-line self-play，eval 3 场，EX 10/20 | **106.05s** | 106.46s | 105.456s | 当前 deterministic 最好；`best.pt` state best 106.464，round 2800 |
| `league2` | no-line self-play，eval 5 场 + det 判据 + gauge/mini/start/drift 时机奖励 | 106.256s | 106.56s | **105.248s** | 5 场/det 方案；单场略好，det/中位比 league1 慢 |
| `long-w100` | 带 134.304 自参考线，dense pace 100，lr 3e-5，2h | 110.21s（页面 min det；best.pt 那轮 det 113.36） | **109.104s** | —（旧 run 没有 sample 记录） | 旧的 line 路线基线 |
| `long-w50` | 同上，pace 50 | 128.05s | 114.768s | — | |
| `nl-pace` | no-line，official 1.0，pace 100，0.4h | 126.10s | 126.192s | — | league 的 init；bootstrap 的 no-line 转身 |
| `nl-time` | 直接时间目标（-0.5/决策 + 冲线 5000），gamma 0.9999 | 137.36s | 142.256s | — | 失败：常数时间惩罚 + 冷启动 critic 崩 |
| 历史 `line` job | 专家线时代的 98.416 | — | **98.416s** | — | 旧任务；用的是退化 2-sample 参考，不是纯 self-play |
| 专家 | 91.904s fingering / KSV | — | **91.904s** | — | 5744 ticks × 16ms；参考上界 |

**当前推荐使用的 checkpoint：**

```text
/home/<user>/KartSim/kart-train/selfdrive/pack/runs/league1/best.pt
  state best 106.464（旧的中位选择），deterministic 实测 106.05s
  metadata: 见 runs/league1/config.json；round 2800；steps 约 137M
```

`league2/best.pt`（det 106.256）可作为 5 场 eval 版本的对照；不要让它的 106.256 覆盖 league1 的 106.05。

### 1.2 与历史/专家对比

| 对照 | 时间 | 与 league1 det 106.05 的差距 |
|---|---:|---:|
| 本轮 league1 det | **106.05** | — |
| 本轮 league2 det | 106.256 | +0.206s |
| 旧 `long-w100` 中位 | 109.104 | +3.054s |
| 阶段 2 v4 的 133.248 | 133.248 | +27.198s |
| bootstrap 134.304 | 134.304 | +28.254s |
| AI 历史最好（line 任务） | 98.416 | **−7.634s** |
| 专家线 | 91.904 | **−14.146s** |

### 1.3 时间线（本轮实际发生）

1. **bootstrap（`selfdrive`）**：从零、无参考线，每门 +5 / 冲线 +500。
   - eval 20/40/80：**161.14 → 149.30 → 134.304**；碰撞 76 → 51 → 18。
   - 变快主要来自“学会完赛 + 少撞”，不是显式速度奖励。

2. **阶段 2 v4（`selfdrive2`，旧）**：
   - 从 134.304 `--init`，round 40 到 **133.248**，round 43 换自参考线 + 原地 reset 65 维归一化后崩：135.89 → 144.77 → 164.05 → noProgress，三次 rollback。
   - `selfdrive3` 用被 reset 覆盖的 best.pt 初始化（归一化错配），134.08 → 136 → 142 → 147，rollback。

3. **本轮修复 + `long-w100`（line）**：
   - 用 `backups/best2-*.pt` 恢复真正的 133.248 权重 + 真实归一化；修复 official split 锚点 -480ms；把累计 split 换成 dense pace；lr 1.5e-4 → **3e-5**；eval 5 场中位数。
   - `long-w50` / `long-w100` 从 133.248 出发，pace 50/100，2h：
     - `long-w50` best 中位 **114.768**。
     - `long-w100` best 中位 **109.104**（round 2840，det 113.36；页面 min det 110.21）；round 200 后出现 noProgress，平台。

4. **`nl-pace`（no-line 对照）**：
   - 从 `backups/best-134.304-retreset.pt` 出发，no-line 观测（`KART_LINE_OBS=0`），official 1.0，pace 100，0.4h。
   - best 中位 **126.192**；0.4h 内稳定，证明线观测不是必需。

5. **`nl-time`（纯时间目标）**：
   - 从 134.304 出发，-0.5/决策 + 冲线 5000，gamma 0.9999，重置 ret_var。
   - 137.36/142.26 → 143.81/152.02 → noProgress 105.95，68 碰撞；**失败**。
   - 原因：常数时间惩罚没有动作级信用分配，critic 冷启动，策略学会“结束 episode 省时间成本”。

6. **自博弈 league（本轮的突破）**：
   - 从 `nl-pace/best.pt`（127.904）出发，ghost 池、no-line、dense pace 100、EX 10/20、lr 3e-5、official 1.0。
   - 每代 0.3–0.4h，ghost 从 127.616 → 118.768 → 113.04 → 110.8 → 105.456/105.248。
   - `league1`：127.904 → 124.416 → 120.88 → 116.0 → 110.56 → 108.2 → **106.46 中位 / 106.05 det / 105.456 单场**；2h 预算结束。
   - `league2`：从 league1 106.464 `--init`，5 场 eval + det 判据 + gauge/mini/start/drift 时机奖励；best **106.256 det / 106.56 中位 / 105.248 单场**；det/中位没超过 league1 的 106.05/106.46。

---

## 2. 训练方法（重点）

### 2.1 系统与两套栈

- **202**：`202 训练机`，2× Xeon Silver 4214R（24C/48T），62 GiB，**无 GPU**；训练 venv `/home/<user>/KartSim/kart-train/.venv`，Python 3.12.3，torch CPU。
- 两条栈：
  - 本地 `kart-ai-lab`：Node 22 + TF.js，28 维 / 12 动作 / 64ms / JSON checkpoint。**不要和 202 混用**。
  - 202 `kart-train`：TypeScript `env-server`（JS 物理）+ Python PPO（torch CPU）；152 维 / 96 动作 / 32ms / `.pt`。本文全部指 202。
- 运行链路：

```text
panel / CLI / selfdrive.league.py
  -> train.py（PPO learner）
  -> 多个 node env-server.mjs（JS 物理，KRL1 二进制协议）
  -> runs/<name>/progress.csv、log.txt、best/last/eval/farthest.pt、records/*.ksv
```

### 2.2 观测：152 维（本轮用 no-line 变体）

```text
0..32    33 维车辆状态（速度/横速/角速度/yaw、漂移、gauge、nitro、boost、phase、wall、
         instantGauge/active/usable、charger、倒计时窗口、上一动作 5 维、airborne）
33..57   5 个前方 gate × 5 维（前向/右向偏移、Δy、gate 法向·前/右）
58..79   11 条射线 × 2 维（-90..90°，命中距离/落差）
80..81   最后一圈标志、到终点距离/1000
82..86   gap：起步窗口、小喷窗口、EX 可用、N2O 溢出、漂移线质量
87       参考线存在标志（1/0）
88..151  16 个未来参考点 × 4 维（前向偏移/100、右向偏移/100、速度/60、曲率×10，步长 10m）
```

**本轮的关键：`KART_LINE_OBS=0`**，87..151 恒 0。原因是：

- 134.304 的旧线对 106 的策略已经太慢，65 维线输入是过时/噪声提示；
- 换线会改变输入分布，selfdrive2 的崩溃已证明风险；
- no-line 的 87 维基础观测与面板 live driver 对齐；训练后可以把第一层截成 87 列导出（线列输入恒 0，数学等价），live/keys 不再失败。

### 2.3 动作：96 组合 / 13 logits

```text
HEADS = [4, 3, 2, 2, 2]
steer: none/left/right/both, accel: none/forward/reverse, drift, boost, exceed(EX)
actor 输出 13 个 logits（各头独立 softmax）
steer != 3: id = steer + 3*accel + 9*drift + 18*boost + 36*exceed   # 0..71
steer == 3: id = 72 + accel + 3*drift + 6*boost + 12*exceed           # 72..95
```

动作 ID 是模型/物理契约，只能追加，不能重排。

### 2.4 物理与决策

- 物理子步 **2 ms**；16 ms 是 AI tick；`--repeat 2` = **32 ms/决策**。
- `repeat` 会缩放 `gamma=0.997**scale`、`lam=0.95**scale`、`episode_steps/rollout`。
- 2 圈；61 个主循环 section/gate；kart 1636；模式 个人 / 国服 / 标准。

### 2.5 奖励（本轮实际配方）

**checkpoint 模式**（`--checkpoint-reward`）替换基础 progress/wall 奖励，最终为：

```text
每个门（61 门/圈，有序、只向前、每圈一次）: +5
完整冲线（official、有 reference）: +500
冲线时间: +1.0 × (ref.timeMs - raceMs)/1000
dense pace（每个决策）: +0.05 × ksv_time_reward × (aiDelta - refDelta)
  aiDelta  = 本决策车辆前进的 route 米数
  refDelta = 同一 32ms 参考/ghost 前进的米数（progressAt）
  cap      = repeat×0.016×120 ≈ 3.84m/决策，防捷径跳变
  ksv_time_reward = 100（本轮）
EX / 时机 shaping（本轮加入）:
  exceed useful gain 10 × 0.4s 内 km/h 增益；exceed waste penalty 20
  gauge 10；mini-boost 50；start boost 50；drift retention 2；gauge-full drift penalty 10
fall -5 / stall -3 / rescue -0.125；wall 0.4；无碰撞惩罚
累计 split weight = 0；ksv_route_reward = 0
```

**关键实现细节（必须知道）：**

- checkpoint 模式会 `reward = checkpointReward` **整体替换**，所以 gauge/mini/start/drift/EX 的 shaping 必须加到 `checkpointReward` 里；本轮的 `kartrl.ts` 已用 `shaping` 变量修复。
- official split 锚点不能用 reset 时的 `lastRaceMs`（倒计时 -480ms）；本轮改成 `split - raceMs`。
- 累计 split 奖励不是 lap time 的单调函数（132.93 比 133.25 快但 split 更低），所以最终用 dense pace，不用累计 split。
- 冲线 500 在 100+ 秒处被 `gamma=0.997/32ms` 折扣到几乎 0（视野约 10.7s），所以真正推动速度的是 dense pace 和折扣，不是终局奖励。

### 2.6 PPO

- Actor：152→256→256→13；critic：152→256→256→1；约 213k 参数。
- rollout 256 decisions/env；20 workers × 8 envs = 160 envs；12 torch threads；`pipeline 2`。
- `lr=3e-5`、`gamma=0.997`、`lam=0.95`、`clip=0.2`、`epochs=4`、`minibatch=4096`、`max_kl=0.03`、`entropy=0.003`、`eps=1e-5`。
- 奖励按 running discounted-return std 缩放（`scaled = reward / sqrt(ret_var)`）；全局梯度范数裁剪 0.5。
- `--init`：只加载权重 + `obs_mean/var`，保留 `ret_var/ret_count`，计数器清零；`--resume`：恢复 policy+optimizer+state，强制 repeat/heads/观测布局。

### 2.7 Episode 与 eval

- `officialProb=0.25` 默认；本轮 `--official 1.0`（全部从起点正式发车）。
- official reset：30 ticks（480ms）倒计时，`startAt = now + 480ms`，race clock 从 GO 起算。
- practice（本轮基本不用）：随机 section、横向 ±2.5m、朝向 ±0.15rad、60s 偏移时钟。
- eval：
  - 每 40 轮；1 场 deterministic + 4 场 sampled（`--eval-races 5`）。
  - **best.pt / rollback 只看 deterministic 那场**（本轮改动），中位数只做诊断。
  - 每次 eval 会把 4 场 sampled 的 KSV 都录下来（`records/<round>-<time>s-s<i>.ksv` + sidecar），det 的 KSV 仍是 `records/<round>-<det>s.ksv`。
  - 每 20/40 轮先写 `last.pt`、复制 `eval.pt`，再跑 eval；`best.pt` 只在新 det 更好时写；连续 3 次实质回退 rollback 到 best.pt 并 lr 减半。

### 2.8 参考线 / ghost

- 参考 JSON（`kart-ksv-reference-v1`）来自一次完整 KSV：
  - `samples`: 每 100ms 的 `[race_time_ms, progress_m]`；
  - `line`: 每约 2m 的 `[progress, x, z]`；
  - `firstTimeAt(progress)` / `progressAt(ms)` / `pointAt` / `speedAt` / `curvatureAt`。
- 参考的用途：
  - 作为 65 维线观测（本轮 no-line 时恒 0）；
  - 作为奖励时钟：`firstTimeAt`（split，本轮关闭）、`progressAt`（dense pace，本轮主用）。
- 当前 pool（`selfdrive/ghosts/`）里既有真实 KSV，也有虚拟 target（时间轴压缩）；**最终实际使用的是真实 sampled KSV**，虚拟 target 在 106 阶段没有证明有效。
- self-reference 的原则：用一次完整的 2 圈，不要逐门拼最快；观测线必须固定，不要中途换线/重置归一化。

### 2.9 自博弈 league（本轮核心方法）

脚本：`/home/<user>/KartSim/kart-train/selfdrive/league.py`。

```text
ghost 池：selfdrive/ghosts/*.json（来自 eval 的 det/sampled KSV；也可有虚拟 target）
每代：
  start_segment（train.py --resume 或 --init，--ksv-reference <ghost>，--hours 0.4，eval 5 场）
  监控 progress/records；达到上限或 generation_ready 后 STOP
  读最近 10 次 eval 的 sampled KSV
  选最快样本（或典型/可信样本）当下一只 ghost
  build_reference.py <ksv> ghost.json
  write_state -> selfdrive/league.json
```

**目标选择的演化（重要教训）：**

1. 最早：最快样本（`fastest`）——推动了 127→108，但会出现 110.8/113.0 这种单场离群点，policy 中位追不上。
2. 中位数/典型（`typical`）——目标经常落在 policy 后面（116.8 对 116.6），**没有压力，平台**。
3. 可信最快（典型 −2.0s 窗口内的最快）——目标 115.984，median 从 116.592→116.016，有效。
4. 最后用户要求回到**最快样本**：110.8/105.2；league1 最终 106.05 det/106.46 中位，league2 106.256 det/106.56 中位/105.248 单场。
5. 结论：**最快样本只在“只比当前快 0.5–1s”时好；离群 3s 以上会拖慢中位**。下一轮建议用“最快可信”或“best 中位 −0.3”而不是全局最快。

### 2.10 最终配方（league1 / league2）

league1（当前 det 最好）：

```bash
cd /home/<user>/KartSim/kart-train/selfdrive/pack
PATH=/home/<user>/node/bin:$PATH \
KART_LINE_OBS=0 KART_FINISH_BONUS=500 KART_TIME_PENALTY=0 KART_SPLIT_WEIGHT=0 \
/home/<user>/KartSim/kart-train/.venv/bin/python -u train.py \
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
  --name league1 --resume --ksv-reference ghosts/<ghost>.json
```

league2 与 league1 的差异：

```text
--eval-races 5
--gauge-reward 10 --mini-boost-reward 50 --start-boost-reward 50
--drift-retention-reward 2 --gauge-full-drift-penalty 10
--init backups/league2-init.pt（league1 best 106.464 的副本）
```

模型：`selfdrive/pack/runs/<name>/best.pt`；配置：同目录 `config.json`。

### 2.11 训练速度 / 资源

- 20 workers × 8 envs / 12 torch threads：**13–15k fps**（round 口径），sim 20–25%、update 44–50%，其余 ~30% 是 action 推理/通信。
- 12 workers × 8 envs / 8 threads：~10–11k fps。
- 24 workers × 8 envs / 16 threads：14.4–15.9k fps（单跑 `long-w100`）。
- 202 还有用户的其他任务（测试进程等）；load 25 时训练仍能跑，但 wall-clock/eval 会变慢。
- **201 GPU 不加速物理**：201 只有 GPU 空闲，双机 32-env 实测 sim 92–93%、update 1–2%、GPU 1–2%；双机整体比 202 CPU 慢 30%。除非将来 update 成明确瓶颈，否则不要用 201。

---

## 3. 效果分析（重点）

### 3.1 自博弈每一代（league1，从 127.904 起）

| 阶段 | ghost | 结果 |
|---|---:|---|
| init / 第 1 代 | 127.616 | best 中位 124.416（−3.5s） |
| 第 2 代 | 118.768（最快 sample） | 116.0–120.9；出现 113.04 离群 |
| 中段 | 113.04 / 110.8 | 108.2–110.6 |
| 后段 | 105.456 | 106.46 中位 / **106.05 det** / 105.456 单场 |
| league1 结束 | — | 2h 预算到；best.pt state 106.464（det 106.05） |

`league2`（从 106.464 起，5 场 + 时机奖励）：

| 阶段 | 结果 |
|---|---:|
| segment 1 | det 106.94 / 中位 106.77 |
| segment 2 | det 106.384 / 中位 106.56 |
| segment 3–4 | det **106.256** / 中位 106.56 / 单场 **105.248** |
| 结论 | 单场略好，**det/中位仍比 league1 慢**；时机奖励没有转化为 det |

### 3.2 det / 中位 / 单场的含义

- **det**：deterministic argmax 的一场比赛，部署/榜单真正使用的成绩。当前最好 **106.05**（league1）。
- **中位**：一次 eval 的 5 场（1 det + 4 sampled）中位数；反映策略的典型表现。当前最好 **106.46**（league1）。
- **单场**：sampled race 的最快一场；反映尾部能力。当前最好 **105.248**（league2）。
- 当前差距：det 106.05 ↔ 单场 105.248 约 0.80s；中位 106.46 ↔ 单场 105.248 约 1.21s。
- 注意：sampled 中位和 det 可以差 1–6 秒（league2 det 106.94 时中位 106.77；league1 det 106.05 时它的中位 106.46）。**不要拿 sampled 中位当作 det 成绩。**

### 3.3 EX / drift / boost 的统计

最新 driver（league2）：

```text
space_presses=900+   space_held=1700+   exceeds=20
boosters=26–27       mini_boosts=9–11    drifting=33–35%   collisions=5–8
```

- 策略**一直按住空格**（1700 决策保持、900 次按下），但 EX 实际只触发 **20 次**——EX 是触发限制在决定何时生效，不是学会了时机。
- 时机奖励加入后，`drifting` 从 17% 升到 33–35%，booster 27、小喷 9–11；但 det/中位没有改善（league2 det 106.256 略慢于 league1 106.05）。
- 结论：**drift retention 2 可能过度鼓励漂移**；EX/gauge/mini/start 的奖励没有转化成圈速。下一轮应回退/降权 drift retention 和 gauge-full drift penalty，只保留 EX useful/waste 的小权重，或把时机奖励改成“速度增益”型（类似 `ExceedRewardTracker`）。

### 3.4 平台与原因

- 纯 self-play 在 106 附近平台；fps 稳定 13–15k，训练没有坏，是目标/信息/物理的上限。
- 原因：
  1. ghost 是“最快单场”，是分布尾部/运气；policy 中位追不上尾部，梯度变成方差。
  2. best 是很多次 eval 的最小值，有选择偏差；最近中位在 107–108，best 106.05–106.26。
  3. no-line 87 维没有专家线的走线/速度/曲率信息；最后几秒需要这些。
  4. PPO/gamma 0.997 的视野 ~10.7s，最后 15 秒的精细操作梯度弱；EX/boost/drift 的跨期信用分配也难。
  5. 物理上限：当前 ~245 km/h 平均，专家 ~290 km/h。
- **结论：继续同样的 self-play + 时机奖励，大概率停在 100–102；要 98.4/91.9，必须用 expert-line fine-tune。**

---

## 4. 关键问题与修复（本轮）

1. **`reset_line_norm.py` 原地覆盖 best.pt**
   - 它把 `mean[87:152]=0, var=1` 写回 checkpoint，抹掉了 133.248 策略真实的 65 维归一化；`selfdrive3` 用被覆盖的 best.pt 初始化，起点就错了。
   - 备份 `backups/best2-20261207-102900.pt` 才是真正的 133.248（mean -0.64~0.34，var 0.67~3.90）。
   - **今后不要原地改 best.pt；需要改归一化时只写副本，`--init` 用带真实归一化的备份。**

2. **official split 锚点 -480ms**
   - `reset()` 时 `lastRaceMs = now - startAt` 是倒计时 -480ms，split 每个门都被多算 0.48s；133.248 对自己参考的 split 应该是 0，却成了 -26.94。
   - 修复：official 用 `split - raceMs`；practice 保留相对锚点。

3. **累计 split 不是 lap time 的单调函数**
   - 132.93 比 133.25 快，但累计 split reward 更低（+37.7 vs +45.3）；会学偏。
   - 修复：改用逐决策 dense pace（`ksv_time_reward`），整场求和 = 终点时间差；`KART_SPLIT_WEIGHT=0`。

4. **checkpoint 模式丢弃所有 shaping**
   - `reward = checkpointReward` 会丢掉 gauge/mini/start/drift/EX/shortcut；直接传 `--low-speed-exceed-reward` 无效。
   - 修复：`kartrl.ts` 里把 gauge/mini/start/drift/gauge-full/EX 合并成 `shaping`，加到 `checkpointReward`；本轮 league2 已验证生效（drifting 17%→33%）。

5. **lr 1.5e-4 打散尖峰策略**
   - 133.25 的策略在 1.5e-4 下会退化；3e-5、entropy 0.003 才稳。
   - `selfdrive3` 的 134.08→142 是 lr + 归一化错配共同造成的。

6. **单场 eval 太脆**
   - 邻近策略的 det 在 110–122 跳；best 是噪声的最小值。
   - 修复：5 场 eval、det 判据、sampled KSV 全录、页面显示 det/中位/单场。

7. **换观测线 + 重置归一化 = 崩溃**
   - selfdrive2 round 43 换 133.248 线并 reset 后 60/80/100/120 连崩。
   - 教训：**观测线必须固定**；要更新奖励参考，最好拆成 `lineReference` 与 `rewardReference`（尚未实现），或保持固定线。

8. **最快/典型/可信 ghost 的选择**
   - 最快单场离群（113.04 vs 典型 116.8）会使中位追不上；典型目标容易落在 policy 后面（无压力）；可信最快（典型 −2s 内的最快）在 115.984 上有效。
   - 最终用户选择最快；league1 106.05、league2 106.256。下一轮建议“最快可信”或“best 中位 −0.3”。

9. **det 与 sampled 的差距**
   - league2 det 106.256 时中位 106.56；但在更早的随机性下 det 106.94 对中位 106.77；单场 105.248。
   - 部署/榜单看 det，不要用 sampled 中位。

10. **201 GPU 不是瓶颈**
    - 物理在 CPU，update 只占 1–2%（32 env 双机）；双机慢 30%。201 CPU 有其他任务，不参与。

11. **旧参考的坑**
    - 67a 的 2-sample 直线版；checkpoint 的 123 点版；e5f1 的 2-sample。都已替换/拦截；仍要每次检查 `samples/firstMoveMs`。

---

## 5. 文件 / 路径 / checkpoint（202）

### 5.1 训练代码

```text
/home/<user>/KartSim/kart-train/webclone/
  bench/kartrl.ts              # RlEnv：152 观测、奖励、official/practice、shaping
  bench/kartenv.ts             # 物理、倒计时/preStart
  bench/env-server.ts          # KRL1 二进制 env server
  bench/ksv-reference.ts       # KsvReference
  rl/train.py                  # PPO、eval 5 场、det 判据、sample KSV、driver
  rl/action_space.py           # HEADS、encode/decode、87→152
  rl/ksv_reference.py          # 参考构建
  rl/check_ksv_references.py   # 参考 preflight
  rl/panel.py                  # 面板 + /simple 路由 + external jobs
  rl/simple_panel.py           # 简易页 API（progress.csv 取数）
  rl/panel-simple.html         # 简易页
  farm/farm.py                 # hub
  farm/worker.py               # worker
  farm/state/runs/<name>       # external 任务的 symlink
```

### 5.2 本轮代码改动（重要）

- `bench/kartrl.ts` + `KartSim-src/client/kartrl.ts`：
  - official split 用 `split - raceMs`；
  - `KART_SPLIT_WEIGHT`、`KART_FINISH_BONUS`、`KART_TIME_PENALTY`、`KART_LINE_OBS`；
  - split 负侧 -0.5s / 正侧 +3s；
  - gauge/mini/start/drift/gauge-full/EX 合并为 `shaping`，加入 checkpoint reward；
  - 构建：`KartSim-src/client` 下 `node ../../bench/esbuild-bench.mjs env-server.ts <out>`。
- `selfdrive/pack/train.py` + `webclone/rl/train.py`：
  - `--eval-races`；
  - 每场 sampled race 单独录 KSV + sidecar；
  - driver 增加 `space_presses/space_held`；
  - best/rollback 只看 det，中位保留为诊断；
  - `race_median` 列；`best_s` 为 det best。
- `selfdrive/league.py`：自博弈 ghost 池、评估、代际、eval 5、时机奖励、league2。
- `webclone/rl/panel.py`：`external-jobs.json` 合并、`/api/simple-runs`、`/api/simple-job`、`/simple`、external model path 放行。
- `webclone/rl/simple_panel.py` / `panel-simple.html`：简易页。
- `selfdrive/make_panel_log.py` / `make_external_job.py`：面板 log 与外部 job 描述。
- `selfdrive/reset_line_norm.py`：**原地覆盖 best.pt，危险；只在明确知道时用，并保留备份。**

### 5.3 checkpoint

```text
selfdrive/pack/runs/league1/best.pt     # det 106.05, state best 106.464, round 2800
selfdrive/pack/runs/league1/last.pt
selfdrive/pack/runs/league2/best.pt     # det 106.256, round 400
selfdrive/backups/league2-init.pt       # league1 best 的副本
selfdrive/pack/runs/long-w100/best.pt   # 109.104（中位），det 110.21/113.36
selfdrive/pack/runs/long-w50/best.pt    # 114.768
selfdrive/pack/runs/nl-pace/best.pt     # 126.192
selfdrive/pack/runs/nl-time/best.pt     # 142.256（失败）
selfdrive/backups/best-134.304-retreset.pt       # no-line 起点
selfdrive/backups/best-det-w100-126.98-*.pt      # 旧 det 快照
selfdrive/backups/best-det-w100-126.05-*.pt
```

### 5.4 参考 / 数据

```text
selfdrive/ghosts/                           # ghost 池（真实 KSV + 虚拟 target）
selfdrive/league.json                       # 当前代际/目标/policyBest
selfdrive/league.log / league-seg*.log      # 每代日志
selfdrive/pack/runs/<name>/records/         # 每次 eval 的 det/sample KSV + json
selfdrive/pack/runs/<name>/progress.csv     # 轮次、det、中位、best、碰撞
selfdrive/pack/runs/<name>/log.txt          # 面板合成 log（由 progress.csv 生成）
/home/<user>/kartsim-refs/                    # 91.904 fingering、line-91904.json、checkpoints
```

参考检查：

```bash
python3 rl/check_ksv_references.py
# 67a 必须 OK：samples>=900、firstMoveMs>0
# e5f1 只应 WARN（2 samples，弃用）
# checkpoint 参考：samples>=900、line>=1000
```

### 5.5 本地 `ref/`

```text
ref/village_R01-k1587-best-96.400.pt     # 82 维旧 checkpoint（kart 1587，13 logits），
                                         # model_import.py 只接受 152，不能直接用
ref/village_R01_k1636_v56-ZeroHit_91.904_fingering.json  # 专家指法 5744 ticks
ref/KartRL_guide.html / 新手启动提示词范式.md
```

---

## 6. 运行 / 运维

### 6.1 面板与简易页

```bash
# SSH 隧道
ssh -N -L 8890:127.0.0.1:8890 202 训练机
# 完整面板
http://127.0.0.1:8890/
# 简易成绩页（只看成绩曲线/成绩/最佳/最近/分析）
http://127.0.0.1:8890/simple
```

- 简易页数据直接来自 `progress.csv`；显示：最佳 det / 最佳中位 / 最佳单场 / 最新 / 最近中位；图：蓝=5 场中位、灰=det、绿点=本轮最佳单场、绿线=历史最佳单场、紫线=最佳中位、黄线=最佳 det、红点=未完赛（按高于完赛的失败时间画，不连蓝线）。
- external run 注册：`farm/state/runs/<name>` symlink + `make_panel_log.py` + `make_external_job.py`（`external-jobs.json`）；`panel.py` 已加 external 合并和 `/simple` 路由。

### 6.2 自博弈 league

```bash
cd /home/<user>/KartSim/kart-train/selfdrive
nohup /home/<user>/KartSim/kart-train/.venv/bin/python league.py > league.out 2>&1 &
# 停止
touch /home/<user>/KartSim/kart-train/selfdrive/league.STOP
touch /home/<user>/KartSim/kart-train/selfdrive/pack/runs/<name>/STOP
# 监控
tail -f league.log
cat league.json
```

- `league.py` 的 `NAME/INIT/EVAL_RACES/MAX_SEGMENT_HOURS/TOTAL_HOURS` 在顶部。
- ghost 目标选择、segment 上限、eval 5、时机奖励都在 `COMMON`。
- `--resume` 不会恢复 KSV/reward 参数；每代必须重新传 `--ksv-reference` 和奖励参数。

### 6.3 单跑 train.py

见 §2.10。关键环境变量：

```text
KART_LINE_OBS=0        # no-line；65 维线输入恒 0
KART_FINISH_BONUS=500  # 默认
KART_TIME_PENALTY=0    # 直接时间目标用 0.5，但该路线已证明失败
KART_SPLIT_WEIGHT=0    # 关闭累计 split
```

### 6.4 停止 / 检查

```bash
# 训练进程
pgrep -af "train.py|env-server|league.py"
# 所有 job 状态
python3 -c 'import json;h=json.load(open("farm/state/hub.json"));print({k:v.get("status") for k,v in h["jobs"].items()})'
# 参考
python3 rl/check_ksv_references.py
# 权威 best
ls -l selfdrive/pack/runs/league1/best.pt
```

### 6.5 eval / race 复现

```bash
cd selfdrive/pack
python -u train.py ... --race --init runs/league1/best.pt --name race-check
# 会输出 deterministic + sampled 的时间；deterministic 应与 106.05 一致
```

---

## 7. 避坑清单

- **不要原地 reset 归一化/覆盖 best.pt**；`reset_line_norm.py` 只写副本。
- **观测线必须固定**；换线 + reset 归一化会崩（selfdrive2）。
- **checkpoint 模式会丢弃 shaping**；EX/gauge/mini/start/drift 必须并入 `checkpointReward`。
- **official split 锚点不要用倒计时 -480ms**；用 `split - raceMs`。
- **累计 split 不是 lap time 的单调函数**；用 dense pace。
- **lr 不要回到 1.5e-4**；3e-5、entropy 0.003。
- **eval 至少 5 场，best/rollback 只看 det**；单场 det 噪声大。
- **ghost 不要用离群最快**；优先“最快可信”或“best 中位 −0.3”。
- **`--resume`/`--race` 不恢复 ksv_reference/奖励参数**；重启必须重传。
- **`--resume` 不能切 `--repeat`**；只能 `--init`。
- **不要用 2-sample 67a / 123 点 checkpoint / e5f1**；preflight 会拦。
- **不要用 `farm/pack/line-best.pt`（98.816）当 98.416**；权威是 `runs/village_R01-x-k1636-line/best.pt`。
- **不要用 sampled 中位当 det 成绩**；部署看 det。
- **201 只有 GPU 空闲**；不要用 201 CPU 跑 env/整机训练；双机实测更慢。
- **不要用相对路径的 `--init`/`--ksv-reference`**（slot/远程）；用绝对路径或 pack 内文件。
- **不要用 `--no-finish-aware`**；env-server 写死 `finishAware=true`。
- **不要把本地 kart-ai-lab（28 维/12 动作/64ms）与 202（152/96/32ms）混用**。
- **不要拿旧 A/B 的 98.05/98.416 直接对比**：旧 line 任务是退化 2-sample 参考；本轮 no-line self-play 是不同基线。

---

## 8. （历史，已废弃）2026-12-07 的下一步

> 2026-12-08/09 已证明“直接 expert-line fine-tune / 调时机奖励”单独做无效；当前下一步以 **A.7** 为准。
> 以下内容仅保留为 2026-12-07 历史记录，不要照做。

1. **Expert-line fine-tune（最优先）**
   - 从 `league1/best.pt`（det 106.05）或 `league2/best.pt`（106.256）出发；
   - 用 91.904 的 **920 点专家线**（`line-91904.json` / `ref-1636-91904.ksv`）作为观测线 + 奖励参考；
   - 保留 checkpoint + dense pace + EX；lr 3e-5；official 1.0；eval 5/det；
   - 目标 **98–100**（AI 历史最好 98.416）。不要一上来就追 91.9。
   - 先做短 A/B：line obs on/off；reward reference 91.904 vs 106 自参考。

2. **时机奖励回退/降权**
   - 先关掉 `--drift-retention-reward` 和 `--gauge-full-drift-penalty`（它们把 drifting 从 17% 推到 33–35%，没有变快）；
   - 保留 EX useful/waste 的小权重；mini/start 可以保留小值；
   - 或者把时机奖励改成“速度增益”型（类似 `ExceedRewardTracker`），避免和 pace 重复计分。

3. **eval 保持 5 场 + det 判据**；页面继续显示 det/中位/单场。

4. **ghost 目标**：下一轮从 106 继续时，用“最快可信（典型 −2s 内的最快）”或“best 中位 −0.3”，不要直接用 105.4/105.2 的离群最快。

5. **201 暂不接入**；先测 202 update/sim 占比，只有在 update 成为明确瓶颈时才考虑 201 GPU learner。

6. **导出/榜单**：确认 `.pt` → `kart-ai-live-trajectory-v1` 的完整链路（`rl/fingering.py`/`fingering_sim.py`、16ms、8 MiB/37500 tick 限制）；no-line 87 维前缀导出已可工作（面板“导出指法”）。

7. **batch league（可选）**：当前 farm 只是独立 job 队列；选优/接续/自动 `--init` 仍需自己写调度。

---

## 9. （历史）2026-12-07 待决问题

> 这些待决问题已被 2026-12-08/09 的实验部分回答；当前问题与优先级见 **A.7**。

1. **目标优先级**：追 98.416（AI 历史最好）还是 91.904（专家）？两者差 6.5s，后者需要专家级走线/boost。
2. **expert-line fine-tune 的参考**：用 91.904 线做观测是否稳定（换线风险）；是否拆 `lineReference` vs `rewardReference`（尚未实现）。
3. **时机奖励**：drift retention/gauge-full 是否关闭；EX 的 useful gain 是否足够。
4. **det vs sampled**：部署/榜单只看 det；是否需要为 det 单独 fine-tune（deterministic policy）。
5. **201 GPU**：是否值得做 update 瓶颈测量；双机 1GbE 的 30% 更慢是否会复现。
6. **repeat 1（16ms）**：91.9 指法是 16ms，当前训练 32ms；是否开一轮 `--init` 的 repeat=1 对照。
7. **参考再生成流程**：谁负责从新 best KSV 生成 line/checkpoint 参考并同步所有 slot。

---

## 10. 快速回顾

1. 当前 deterministic 最好 **106.05**（`league1/best.pt`）；5 场中位 106.46（league1）；单场 105.248（league2）；旧 `long-w100` 109.104；AI 历史最好 98.416；专家 91.904。
2. 本轮有效的方法：no-line 观测 + self-play ghost + dense pace 100 + lr 3e-5 + official 1.0 + 5 场 eval/det + 0.4h 代际。
3. 本轮无效/失败的：nl-time 纯时间目标；累计 split；最快离群 ghost；drift retention 过高；5 场/det 只改选优不改速度。
4. 平台 106 的原因：尾部 ghost、no-line 信息上限、PPO 视野、物理上限；最后 5–8 秒需要 expert line。
5. 关键坑：reset_line_norm 覆盖 best.pt；checkpoint 丢弃 shaping；split 锚点 -480ms；换线+reset 崩溃；单场 eval 噪声；`--resume` 不恢复奖励参数。
6. 下一步：expert-line fine-tune 到 98–100；时机奖励回退；det 为准；201 暂不接入。

---

*历史部分结束。当前状态、修复、阶段 A/B、Held+Pulse/BC/IQL 结果见顶部 A 节；旧的 2026-12-07 详细 handover 见 `docs/legacy-handover-20261207.md`。*
