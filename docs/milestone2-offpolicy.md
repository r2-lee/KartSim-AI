# 里程碑 2：Off-policy + Demo Buffer + 帧堆叠 + 赛道几何观测

目标不是“从 106 磨到 100”，而是建立一条能长期超过人类 91.904 s 的训练栈。里程碑 1 已证明：on-policy PPO + 单帧 MLP + 单条专家轨迹无法稳定完赛（best det 108.416，median inf）。本方案把学习器换成 off-policy，并把观测从“人类参考线”换成“赛道几何”。

## 总体架构

```text
202 CPU workers (env-server 0x54, Held+Pulse, 16 ms, RSI)
  -> online transitions (obs stack, action, reward, next obs, done)
  -> Replay Buffer <-> Demo Buffer (expert 91.904 transitions)
  -> Learner (Discrete SAC / factorized Q, frame-stacked obs)
  -> actor checkpoint -> env workers / eval
```

- **动作**：Held+Pulse 7 键 × 4 态（uint16，`0x54`）；复用已精确回放 91.904 s 的链路。
- **观测**：不再依赖人类 KSV 线；用赛道几何（未来 16–20 个 route 点的 `dx,dz,dy`、左右路宽、曲率）+ 车辆状态 + 射线/ gap；最近 4–8 帧堆叠。
- **奖励**：极简，不做漂移/EX/集气 shaping：
  - 每步前进的 route 米数；
  - 完赛大奖；
  - 撞墙按速度损失、掉落/卡死/停滞惩罚；
  - 其余清零，让 Q 自己组合漂移/双喷/EX。
- **采样**：202 CPU 继续跑 13–15k fps 的无头仿真；Demo/Online 混合 replay。
- **学习器**：先 202 CPU 单机跑通，再把 learner 移到 201 GPU（异步，replay 通过 TCP/文件同步）。

## 阶段 2a（先跑通）：Off-policy 核心

1. **帧堆叠**：每个 env 维护最近 4 帧 152 维观测（line 维先置 0），输入 608 维。
2. **Replay**：
   - Demo Buffer：91.904 专家 5744 条 transitions，永久保留；
   - Online Buffer：策略自己跑出的 transitions；
   - 采样 50% Demo + 50% Online，前期不退火；n-step 先 1，后续 10–20。
3. **Discrete SAC（factorized）**：
   - Actor：608→512→512→28（7 头 × 4 态，独立 softmax）；
   - Q：608→512→512→28，`Q(s,a)=Σ_h Q_h(s,a_h)`；
   - 目标：`r + γ(1-d) Σ_h Σ_a π_h(a|s')(Q_h(s',a)-α log π_h)`；
   - 策略损失：`Σ_h Σ_a π_h(a|s)(α log π_h - Q_h(s,a))`；
   - α 先用 0.01，稳定后再自动熵调节；
   - target Q 软更新 τ=0.005。
4. **RSI**：继续用专家动作文件，70% 回合从随机 expert tick 起步（1200 ticks），30% 完整起点。
5. **评估**：每 N 次更新用 deterministic policy 跑完整 2 圈；记录 det/median/单场。

## 阶段 2b：赛道几何观测

把 152 维里的 `87..151`（65 维人类线）替换为：

- 未来 16–20 个 route 采样点（每 10 m）：车体系 `dx, dz, dy`、该点左/右路宽、曲率；
- 路宽从 track/surface 的 section/frame 数据或离线预计算的 width 表读取；
- 不使用 KSV / 人类线；专家 demo 只用它的动作，不把它的线输入网络。

## 阶段 2c：201 GPU learner

- 202 只负责 env-server 采样，把 transitions 写到共享 replay（TCP/文件）；
- 201 GPU 跑 Q/Actor 更新，定期把 actor 权重推回 202；
- 先测 202 update/sim 占比；只有 update 成为瓶颈才启用，避免重复 2026-12-07 双机 PPO 的 30% 变慢。

## 文件

- `webclone/rl/train_offpolicy.py`：2a 的 trainer（帧堆叠、demo/online replay、factorized SAC、eval）。
- `webclone/bench/kartrl.ts` / `env-server.ts`：`0x54`、RSI（已就绪）；2b 加 geometry obs。
- `webclone/rl/bc_collect.py` / `expert-91904.npz`：demo 数据。
- `docs/milestone2-offpolicy.md`（本文）。

## 验收

1. 2a smoke：8–64 envs、1e4 updates，无 NaN，eval 能跑完整圈；
2. 2a 训练：det 先回到 ≤106.05（不再依赖人类线）；
3. 2b geometry：det <100，且不再使用 `LINE_OBS=1`；
4. 2c/长期：det <91.904，median 稳定完赛。

## 2a 实现状态（2026-12-09）

- `webclone/rl/train_offpolicy.py` 已实现并 smoke：
  - 帧堆叠 4、Demo/Online replay 50/50、factorized Discrete SAC（28 个 Q）、RSI、0x54；
  - `--bc-init bc-expert-best.pt` 把 BC actor 复制到**当前帧**（其余帧列清零），`--actor-warmup-updates`
    期间只训 Q；
  - 带 `--line-obs --reference ksv-ref-checkpoints...json` 时，eval 从 BC 的 **518 m** 开始，
    40 updates 后到 **803 m**（8 envs smoke）。
- 注意：2a 暂时保留线观测，因为 BC 初始化依赖它；2b 的赛道几何观测会替换 87..151，再关闭 `--line-obs`。

## 2a 实测与问题（2026-12-09，已停止）

| run | 配置 | eval |
|---|---|---|
| `offpolicy-2a` | 无 BC 正则，warmup 2000 | 2016: 291 m；4000: −3 m |
| `offpolicy-2a-b` | BC CE 2.0，warmup 5000 | 2016/4000: 518 m；6016: 227 m；8000: 171 m（q 爆） |
| `offpolicy-2a-c` | + `done=2` 修复 | 2016/4000: 518 m；6016: **139 m**（q~1，actor 仍坏） |

关键问题：

1. **`done=2` 截断 bug**：env-server 的 done=0 running / 1 正常结束 / 2 时间上限截断；Q 目标用原始
   `done` 算 `1-done`，截断样本变成 `-1`，target 变成 `r - γV`，Q 反向爆炸（loss 到 1134）。修复：
   `terminal=(done==1)`，`done==2` bootstrap，target clamp `[-50,50]`。修复后 q_loss 稳定在 ~1。
2. **SAC actor 仍会冲掉 BC**：q 稳定后，actor 在 6016 从 518 m 掉到 139 m；factorized SAC 的策略梯度
   对 Q 外推动作做优化，BC CE 2.0 拉不住。下一步用 AWAC（只对数据动作做 advantage-weighted BC）、
   twin-Q/CQL、actor lr 1e-5、warmup 10000。
3. **no-line 不能直接用 BC 初始化**：BC 依赖线观测；2b 的赛道几何观测补上之前，2a 只能暂留 `--line-obs`。
4. **CPU SAC 慢**：160 envs fps 1.0–2.5k env steps/s；2c 201 GPU learner 未实现。

所有 2a 训练已停止；代码留在 `train_offpolicy.py`，未继续跑。

## 2a-fix（2026-12-09）：三个实现 bug 与修复

之前的 2a 结果**作废**，因为：

1. **块主序解析**：env-server 写 `[next_obs 全 N][final_obs 全 N][tail 全 N]`，trainer 按
   `(N, 310)` 行主序读；`n=1` 恰好重合，`n>1` 时 online 数据错位，`done` 溢出。
   修复并按 `final_obs` 构造 done 的 replay `next_stack`。
2. **BC 反频率权重**：`1/(counts+1)` 把稀有 tap/re-press 放大 2000+ 倍；改为无权重 CE。
3. **Demo/Online 奖励不一致**：demo 用 `delta/10+10`，online 用 env 原生 reward+10；改为两边都用
   `data["reward"]` / env 原生 reward，只加 `done==1` 的 +50 完赛奖。
4. **done=2 截断**：Q 目标 `1-done` 变 `-1`，改为 `terminal=(done==1)` + clamp `[-100,100]`。
5. **SAC → Twin-Q + AWAC**：actor 只对 buffer 真实动作做 advantage-weighted CE；actor lr 5e-5（或 1e-5），
   Q lr 3e-4。

修复后 smoke：

- actor lr 5e-5 / BC 2 / warmup 100：eval 104=296 m，200=641 m，304=418 m；q≈0.08。
- actor lr 1e-5 / BC 10 / warmup 200：eval 104/200=518 m，304=516 m，400=299 m，504=324 m；q≈0.04–0.09。

Q 不再爆炸，BC 能在 warmup 和短时间解冻后守住 518 m，但还没有稳定提升/完赛。下一步：n-step 10–16、
更强 BC/更长 warmup、2b 几何观测+4 帧几何 BC、2c 201 GPU。

## 2a-d（n-step 正式 run，2026-12-09 10:27–11:33）

160 envs、n-step 10、BC 20、actor lr 5e-6、warmup 5000。eval：2016/4000=518 m（warmup），
6016=499、8000=505、10016=374；q_loss 6–30、pi≈3。

结论：n-step + AWAC + BC 把解冻后的平台从 139 m 抬到 ~500 m，但仍不能守住 518 m/提升到 1500 m，
2a 硬验收未通过，未进入 2b。下一步优先 BC-KL 锚定或 actor 只在 demo/高优势样本更新。

## 2a-e（n-step 折扣/奖励/BC-KL/正优势/温度）

- 修复：每条 transition 存 n-step 步数，target 用 `gamma**steps`；reward 统一 `/10`；
  冻结 `bc_ref` 做全 batch KL；AWAC 只保留 `adv_norm>0`；采样温度 0.3/0.7。
- 8 envs、3000 updates：eval 189/737/271/754/274/585/286/473/521/197 m；q 0.18–1.36。
- 没有稳定 518/上升趋势，2a 门未过，2b 未启动。

## 2a-f（EMA + 降频 Actor + 多点 RSI eval）

- RSI 0.4、actor-every 3、actor lr 1e-5、KL 2.0、EMA tau 0.01；eval 用 EMA + 5 个固定 RSI 起点。
- 8 envs 3000 updates：full 474/272/623/273/750；rsi_mean 436/364/458/458/494。
- 末点改善但 full 仍震荡；跑 10k updates 确认后再决定 2a 放行。

## 2a-f-long（10k updates）

full-start 474/623/750/554/330/736/752/499/743/866；rsi_mean 436/458/494/473/517/421/465/529/516/478。
best full 866、rsi_mean 峰值 529；没有崩回 139/190，但 full-start 仍 330–866 震荡、rsi_mean 不单调。
2a 严格验收未过；可作为“条件通过”进入 2b，并继续监控 EMA/full-start。

## 2b（赛道几何观测 + 4 帧几何 BC，2026-12-09，未通过）

- `KART_GEOM_OBS=1`：10 m 中心线表，12 前视点 × (dx,dz,dy,leftW,rightW) + 5 local；专家回放仍 91.904 s。
- `expert-91904-geom.npz` 5744 条；4 帧几何 BC val loss 0.1549（单帧线 BC 0.163）。
- 修掉两个推理 bug：608 维 BC 初始化的 `actor.*`→`net.*` 键名（之前静默加载 0 参数，eval 80 m）；
  `bc_race.py` 初始帧未归一化（几何 BC 400.9 m → 773.5 m，与 off-policy 的 BC 初始化 773 m 一致）。
- 2b off-policy（8 envs，20k updates）：EMA full-start 191–728 m，从未超过 BC 773.5 m；rsi_mean 310–400，
  低于 BC 393。**2b 门槛未通过。**
- 诊断：专家状态上 Q(expert) ≈ −22.4、Q(BC) ≈ −22.4、Q(random) ≈ −17.0，critic 把随机动作排得更高；
  AWAC 正优势权重因此把 actor 推离 BC。先修 critic（demo-only/CQL/BCQ，验收 Q(expert)>Q(random)），
  再解冻 actor；critic 未修好前不要进 2c。

## 2b 续：critic 负向螺旋修复（2026-12-09）

- 根因：target 原来逐头 `min(q1,q2)` 再求和；各头偏置相反时 `sum min << min sum`，把 Q 拖到 −20~−30。
- 修复：先按头求和再取标量 min；QNet 改 dueling `V(s)/H + A - mean A`；CQL 0.05；支持 `--eval-every 0`。
- Step 1（冻结 actor 5k）：Q(expert) +1.51、Q(random) −11.36、排序正确率 100%、Q-MC corr 0.825，通过。
- Step 2（解冻 actor）：2k = 1326 m（首次超过 BC 773.5），3k–7k 掉回 222–236 m；
  6984 updates 时 critic 仍健康（Q(expert) +2.35 vs Q(random) −14.93，corr 0.971）。
- 结论：critic 已修好，**问题在 actor 更新**；2b 未通过，先不要进 2c。下一步优先 demo-only actor 更新、
  Q-filtered BC 或 DAgger。

## 2b 续二：CQL/AWAC 修复与 Q-filtered BC（2026-12-09）

- 修复：CQL 只对 demo 半 batch 计算（不再抬高 online 撞墙动作的 Q）；AWAC 严格 `advantage>0`，
  `scale=std.clamp(min=0.5)`，不再减 batch mean。
- `bc_race.py --q-checkpoint/--q-lambda`：twin-Q 逐头重排 BC 动作。
- Q-filtered BC（冻结几何 BC）：Step1 critic λ=0.05 仅 775.3 m，λ=0.2/0.5 为 287/227 m；
  Step2 critic 最好 745.3 m。健康 critic 的逐状态动作排序不足以改进 BC。
- 干净 critic（demo-only CQL，actor 冻结 5k）：Q(expert)+1.424 / Q(random)−14.934，排序 100%，corr 0.825。
- 解冻 actor：fixed2（旧 critic）285/204/204/236/745/236 m；fixed3（干净 critic）285/239/715/257/400 m；
  两次都在 1k 内从 773.5 掉到 285 左右。
- 结论：问题在 AWAC actor 更新/单条专家轨迹，不在 Q；切 DAgger/多轨迹恢复数据，2c 未启动。

## 多轨迹回放与数据集（2026-12-09）

- `figure/` 的 13 条轨迹（village_R01 / kart 1636 / 2 圈）经 `bc_collect_multi.py --geom-obs` 批量回放：
  **4 条精确完赛**（93.008 / 94.496 / 97.984 / 99.952 s），9 条在 6–92 s 处脱轨；3 条 8 ms 轨迹
  合并到 16 ms 后仍早期脱轨。
- `bc_collect.py --reference` 改为可选；`bc_collect_multi.py` 只保留 outcome=1 且时间误差 ≤200 ms 的轨迹。
- 数据集 `multi-13-geom.npz`：24,090 帧 / 4 条，带 `traj_id/traj_start/traj_len/traj_race_s`；
  4 帧堆叠必须按 `traj_id` 分段，不能跨轨迹。
- 多轨迹 4 帧几何 BC（hidden 512、等权 vs 成绩加权）待确认后开始。

## 多轨迹 4 帧几何 BC（2026-12-09）

- 数据 `multi-13-geom.npz` 24,090 帧/4 条；per-traj 4 帧堆叠，禁止跨轨迹。
- `bc_pretrain.py` 支持 `--hidden` 和 `--race-weight-scale`；`bc_race.py` 读取 hidden、reference 可选；
  `bc_collect.py` 支持 `--dual-boost/--expert-start`。
- 闭环：512 等权 272.3 m、512 加权 498.6 m、256 等权 366.5 m、**256 加权 1028.6 m**（单轨迹 773.5 m）。
  训练 loss 0.005–0.015、val 在 epoch 10 后上升；512 更差，不是容量不足。
- 判断：多轨迹同状态动作多模态冲突，确定性 MLP 平均后闭环掉线。救援扫描（dualBoost auto / expertStart 0）
  未能救回 9 条脱轨轨迹；4 条是当前可用集合。
- 下一步：用 256 加权 1028.6 m 作 BC init 进 PPO；多轨迹 BC 需条件化/mixture/GRU，不再加大 hidden/权重。

## 第 3 步 PPO：几何 + 4 帧 + BC-KL（2026-12-09）

- `train.py` 新增 `--geom-obs`、`--frame-stack`（per-env 4×152=608）、`--norm-clamp`、`--bc-kl`、
  `--bc-kl-decay-hours`、`--finish-bonus`；608 维 BC 初始化 tile 归一化并加载 actor，critic 由冻结期预热。
- 坑：BC 用 clamp 10，train.py 默认 8 会把 Round 0 从 1029 打到 236；freeze 调度必须在 learn 前置位，
  否则 Round 1 会偷跑一次 actor 更新；`KART_RSI_ACTIONS` 必须绝对路径（env-server cwd 是 client）。
- `ppo-geom-2`（160 envs，RSI 0.5/1200，BC-KL 0.5，freeze 40）：Round 0/20/40 = 1029 m；
  60/80 = 963/1812 m；100–140 掉回 254–262 m；160 = 979 m；median inf。
- 结论：链路打通、RSI 有效，但 BC-KL 0.5 挡不住解冻后的确定性崩溃；未达 2000–3000 m 稳定门槛。
  下一步考虑 KL 1.0–2.0、demo BC CE、降 actor lr/actor-every 或 EMA eval；2c 未启动。

### 后续：ppo-geom-3（2026-12-09，KL 1.2，600 轮停止）

- 复核认为 ppo-geom-2 的 100–140 轮低谷与 m1b 80–120 轮同型，160 轮已弹回 979 m，停止过早。
- 从头重启 `ppo-geom-3`，唯一改动 `--bc-kl 1.2`，其余与 ppo-geom-2 一致。
- 结果：Round 20/40 = 1029 m；60/80 = 274/272 m；300 = 1009 m；540 = 1024 m（本 run 最好）；
  600 = 871 m；全程在 231–1024 m 震荡，**从未超过 2000 m**，median 仍 inf。
- KL 1.2 比 KL 0.5 更差（同轮 60/80：274/272 vs 963/1812），按决策数对齐也远落后 m1b。
- 3.24 h / 600 轮停止，6 h 预算未用完。结论：加大 KL 锚定这条路线失败；下一步改
  EMA eval、demo BC CE 或 actor 更新节奏。日志 `selfdrive/ppo-geom-3.log`。

### ppo-geom-4：bc_kl 0 + demo BC CE 0.4 + EMA eval（2026-12-09，验证中）

- `--bc-data` 支持 traj_id 分段的 608 四帧栈，BC CE 无权重；`--bc-data` 模式冻结 obs 归一化。
- 新增只读 `--ema-tau 0.05`，eval 同步打印 `EMA RACE ... det`。
- 8-env smoke 解冻后 round 4 = 1852 m；160-env 正式验证 round 20/40 = 1029 m，round 60 = 978 m（EMA 232 m）。
- `--hours 1.8` 验证窗口，目标 200–300 轮看到 2500–3500 m 再决定跑满 6 h；当前运行中。

### ppo-geom-4 突破（2026-12-10）

- `bc_kl 0` + demo BC CE 0.4 + EMA 0.05，160 envs：round 60 978 m → 120 **3006 m** →
  160 6837 m → 180 **首次完赛 183.39 s** → 220 154.66 s → 260 **150.40 s（best）**。
- 训练 round 274：速度 186.7 km/h、episode 2084 m、stalled 0、entropy 1.42；EMA 反而更慢（167.01 s）。
- 路线有效，但仍慢于 league1 106.05 s；1.8 h 验证窗口结束后用 best.pt resume 跑满 6 h 冲 <106 s。

### ppo-geom-4 验证最终与 6 h 速度阶段（2026-12-10）

- 1.8 h 窗口 round 300–400：300 **142.58 s（best）**；320 noProgress 115.46 s（5662 m）；
  340 149.38；360 149.09；380 145.71；400 147.17；best **142.576 s**，自动停止。
- 从 best.pt `--resume` 启动 6 h：RSI 0.2、official 0.8（约 64% full-start + 16% RSI + 20% practice）、
  freeze 0、BC CE 0.4/4 h、KL 0；日志 `selfdrive/ppo-geom-4b.log`。
- 修复 608 checkpoint 的 resume 检查（接受 `152 * frame_stack`）。

### 6 h 速度阶段停止（2026-12-10）

- 按用户要求停止（影响其他实验）：round 360 / 0.25 h。
- 期间 round 340 = noProgress 153.15 s（6855 m）、round 360 = finished 151.41 s；
  best 仍是验证阶段的 **142.576 s**，6 h 阶段没有超过它。
- 202 上本轮 train.py / env-server 已全部退出。

### 自博弈提速 ppo-geom-speed1（2026-12-10，进行中）

- 从 `runs/ppo-geom-4/best.pt`（142.576 s）`--init`；用 `build_reference.py` 把自身
  `00300-142.576s.ksv` 转成 `ghost-142576.json`（142.576 s），`--ksv-time-reward 100`，
  几何 obs 不读人类线。
- lr 5e-5、BC CE 0.15/3 h、RSI 0.2、official 0.8、freeze 0、160 envs、6 h。
- 早期：round 20 141.10 s、40 136.38 s；训练 217 km/h、stalled 0.09、entropy 1.21、kl 0.0035。

### 自博弈提速 ppo-geom-speed1 完成（2026-12-10）

- 从 142.576 s best 追自身 142.576 s ghost，6 h、lr 5e-5、BC CE 0.15/3 h、RSI 0.2、official 0.8。
- 结果：20 轮 141.10 s → 100 轮 122.02 s → 400 轮 112.74 s → 600 轮 104.45 s →
  1080 轮 **100.256 s（best，0 碰撞）** → 1480 轮 100.51 s；末段稳定 100.5–101.5 s。
- 已超过 league1 106.05 s 和 m1b 108.42 s，距专家 91.904 s 还差 8.35 s。
- 第二段 ppo-geom-speed2 已从 100.256 s best 启动（新 ghost、bc_weight 0、lr 3e-5）。

### ppo-geom-speed2 / target97（2026-12-10）

- speed2 追 100.256 s ghost：2 h / 500 轮停在 **100.3–102.4 s 平台**，best **99.888 s**
  （round 420，0 碰撞）；entropy 0.87–1.01 不降，训练 260+ km/h、stalled 0。
- 原因：ghost 只比策略快 0.37 s，pace 梯度饱和。已停。
- 用 `league.build_target` 把 100.256 ghost 压成 **97.000 s 虚拟目标**，从 99.888 s best 启动
  `ppo-geom-target97`（bc_weight 0、lr 3e-5、official 0.8、RSI 0.2、6 h）。

### target97（2026-12-10，停止）

- 从 99.888 s best 追 97 s 虚拟目标（100.256 ghost 时间轴压缩），2.23 h / 560 轮。
- best **99.824 s**（round 400），560 轮 100.11 s；大部分 eval 100.1–102.0 s；entropy 0.86 → 1.10。
- 97 s 目标没有转化为提速（只快 0.064 s），已停止。判断为 ~100 s 行为/局部上限，不是 ghost 梯度问题。
- 下一步候选：entropy 0.0002 + 时间惩罚、wall-speed penalty、当前最快轨迹 RSI，或接受 99.824 s 里程碑。

### close1 / pb_polish v0（2026-12-10）

- close1（entropy 0.0001、time penalty 0.03、wall-speed 0.3、lr 1.5e-5、official 1.0）best **99.808 s**。
- `polish_trace.py` 导出 6238 ticks / 99.808 s 确定性轨迹；`pb_polish.py` v0 扫 50 扇区 ×
  24 个单键 state 平移候选，局部最大 sector 2400 drift −4 +13.8 m、sector 480 drift +3 +4.9 m。
- 全圈验证 baseline 99.808 s，**0 个候选全圈更快**；单键 state 扰动太窄。
- 下一步 v1：边沿级 ±1..5 拍 + 双喷/EX 窗口，或转 SimBa。

### pb_polish v1：闭环后缀 + 转向联动（2026-12-10）

- v0 全圈失败是开环拼接：候选扇区后仍回放原后缀，局部领先导致后段相位错位。
- v1：扇区后由 close1 best.pt 闭环接管到终点；drift 同步平移 left/right；去掉 np.roll 回绕。
- baseline 闭环 99.808 s 精确复现；4 个高收益扇区 × top2 候选 **0 提升**：
  drift −1 100.544 s、drift −3 99.856 s，其余多为 no-op 99.808 s。
- 结论：闭环接管正确，但单键整段平移扰动太窄/大量 no-op；下一步边沿级 ±1..5 拍 + 双喷/EX 窗口，
  仍无全圈收益再转 SimBa。

## SimBa 网络与纯时间训练（2026-12-11）

- `train.py` 新增 SimBa 残差 Actor/Critic（`--arch simba --hidden 512 --simba-blocks 3`）、
  `--entropy-penalty`、SIL elite CE 接口；`distill_simba.py` 蒸馏 99.808 s MLP 教师。
- 蒸馏 v1/v2/v3 的 Round 0 分别为 628/838/577 m；逐头 argmax 0.996 仍会在 tick 61/69 分叉。
  v4 用 hard CE 20 + KL 0 从 v3 微调，trace **0 mismatch**，Round 0 **99.81 s / 0 碰撞**。
- 纯时间 SimBa `ppo-simba-pure1b`：无 KSV，time penalty 0.02、wall-speed 0.3、finish 500、
  RSI 教师轨迹 0.15、entropy penalty 0.0005；12 线程 1.3–2.9k fps，仍 update-bound。

### SimBa 纯时间训练当前状态（2026-12-11 09:35）

- `ppo-simba-pure1b` round 122 / 2.08 h；eval 20/40/60/80/100/120 =
  660 m / 1075 m / 143.44 s / stuck 1338 m / 125.71 s / **125.30 s（best）**。
- 训练 220.7 km/h、episode 5340 m、stalled 0、entropy 0.74、fps 1.4k、update 77%，仍在跑。
- 已从 143 s 降到 125.3 s，但仍慢于蒸馏热启动的 99.8 s；entropy 未压到 0.4–0.6。
