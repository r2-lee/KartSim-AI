# KartSim AI 训练交接文档（2026-12-07 重写版）

基准：**202 `202 训练机` 上的 `/home/<user>/KartSim/kart-train/webclone` 实际代码、配置、日志、checkpoint 与参考数据**。本文档取代本地旧版 handover；旧版中的成绩表、参考数据结论和 201 计划已按 202 的实测结果修正。

> 验证边界：本文基于 2026-12-07 的只读核对（SSH 读代码/日志/JSON/`.pt` 元数据），没有启动任何训练或 race。标「已验证」的条目来自代码或落盘文件；标「推断」的条目来自代码语义或日志趋势，未做运行时复现。
>
> **2026-12-07 晚间更新**：新增自参考批循环与 `selfdrive` 直接训练（见 §12）。绝对最好仍是 98.416s（line 任务）；从零自参考线目前 133.248s（`selfdrive2`）。**观测线必须固定**；切换自参考线 + 重置 65 维归一化会导致策略崩。201 GPU 已验证可用，但 sim 占 92%、update 1%，当前不用于训练。

---

## 0. 一句话现状

- **所有训练已停，没有 active job**。202 farm 的 16 个 job 全部 terminal：12 stopped、2 done、2 failed；没有 `train.py` / `env-server.mjs` 进程。
- **当前权威最好成绩是 `village_R01-x-k1636-line` 的 98.416 s**（round 1320，`best.pt`），不是旧文档的 98.48 s。98.48 是同一任务 round 780 的中间记录。自参考从零路线（§12）目前最好 **133.248s**（`selfdrive2`，133.248 权重 + 固定 134.304 线；`selfdrive3` 已启动）。这是不同基线，不能与 98.416 直接比较。
- **最大问题不是算力，而是数据正确性**：2026-12-07 之前，训练实际加载的 `ksv-ref-67a747ad5c82.json` 是 **2 samples 的直线退化版**；920 samples 的正确版只存在于 `farm/state/ksv-references/`，从未重新打包进 `farm/pack` 或 worker slot。line / mix6 / allstart / ksv 等历史任务用的都是退化参考。**2026-12-07 已把 920 点版本复制到 `farm/pack`、`local-worker/pack`、`slot-2`、`slot-3`，并加了提交/启动 preflight；同日 checkpoint 参考也已重建为 920 samples / 3456 line 的 91.904 稠密轨迹，旧 123 点版本已备份。但历史成绩仍然是在退化参考下得到的，不能直接当作“真实线”结论。**
- **201 只有 GPU 空闲**（CPU 被其他重要任务占用）。201 只能作为 learner 的 GPU 更新端，**不要把 env、物理或整机训练放到 201 的 CPU 上**。

---

## 1. 项目与两套训练栈（先避免混淆）

KartSim 本体是网页卡丁车游戏的重建：`client/` 是 TypeScript 客户端与车辆物理，`server-go/` 是账号/联机/成绩服务，`mirror/` 是 p3553 资源。

AI 训练有两条完全不同的栈：

| | 本地 `kart-ai-lab` | 202 `kart-train/webclone`（本文主角） |
|---|---|---|
| 运行时 | Node 22 + TensorFlow.js | TypeScript env-server + Python PPO（torch） |
| 观测 | 28 维 | **152 维** |
| 动作 | 12 个固定 action ID | **96 个组合动作**（5 个因子头） |
| 决策周期 | 64 ms（4×16 ms） | **默认 32 ms（repeat=2）** |
| checkpoint | JSON（`kart-ai-checkpoint-v1`） | `.pt`（`{policy, optim, state, args, heads}`） |
| 编排 | 单进程/最多 2 worker 线程 | farm hub + worker slots + 多 env 进程 |
| 定位 | 较旧的独立训练台 | handover 描述的系统，当前唯一在产线 |

**不要把本地 `kart-ai-lab` 的 28 维/12 动作/64ms 结论套到 202**。两套的观测、动作、奖励和 checkpoint 都不兼容。

训练产物 `.pt` 也不是游戏可直接消费的格式。游戏 AI 榜消费的是 `kart-ai-live-trajectory-v1` 的 16 ms 指法 JSON；202 仓库里有 `rl/fingering.py`、`rl/fingering_sim.py`，但本次未核对从 `.pt` 到可上榜单的完整导出链路，这是当前文档的一个已知缺口。

---

## 2. 202 系统架构与运行方式

### 2.1 主机

- `202 训练机`，Linux 6.8.1-realtime，2× Xeon Silver 4214R（24C/48T），62 GiB RAM。
- **无 GPU**。训练 venv：`/home/<user>/KartSim/kart-train/.venv`，Python 3.12.3，torch 2.15.0+cpu，`cuda_available=false`。
- farm worker 版本 7，自动并行设置 4 个 slot（`max(1,min(4,48//4,64005//6000))`）。

### 2.2 常驻服务（核对时）

| 服务 | 地址 | 说明 |
|---|---|---|
| `panel.py` | `127.0.0.1:8890` | 训练面板/任务提交 |
| `farm.py serve`（hub） | `127.0.0.1:8865` | **LOCAL_ONLY**，仅本机 worker |
| `worker.py` | 本机 | 轮询 hub，最多 4 个 slot |
| `worker_dashboard.py` | `0.0.0.0:8892` | worker 状态 |
| `live.py` / `serve-live.py` | `127.0.0.1:8895` | 网页驾驶页 |
| `serve-ai.py` | 8787 | 未运行；只是回放/ghost 服务，不是训练服务 |

没有 systemd unit；panel/hub/worker 都是 PPID 1 的脱管进程。改代码或重启任务前先确认没有 active job。

### 2.3 任务链路

```text
panel / CLI
  -> newmap.py（组 train.py 参数、farm.pack、提交 hub）
  -> farm hub 127.0.0.1:8865（队列、状态、打包、上传）
  -> worker.py（每 ~5s /poll，取 queued job）
  -> <slot>/pack 下运行 python -u train.py <args> --name <job>
  -> env-server.mjs（KRL1 二进制协议，JS 物理）
```

- hub 的 job 名只允许 `^[A-Za-z0-9_.-]{1,64}$`；worker 用 `[python, '-u', 'train.py', *args, '--name', job]` 启动，cwd 是 `<slot>/pack`，stdout/stderr 进 `runs/<job>/log.txt`。
- slot 布局：index 0→`farm/local-worker/pack`，1→`farm/local-worker/slot-2/pack`，2→`slot-3/pack`，3→`slot-4/pack`；当前只有 slot-1/2/3。每个 slot 有独立 pack 副本和独立 `runs/<job>`；权威结果由 worker 上传到 `farm/state/runs/<job>/`。
- **`farm/pack` 才是 hub 打包给 worker 的包**；`farm/local-worker/pack` 是 slot-1 加手工文件。旧文档把 `local-worker/pack` 叫“master pack”是错的。
- 绝对路径 `/home/<user>/KartSim/kart-train/webclone/farm/local-worker/pack/...` 只在 202 本地 worker 成立，不能用于 201 或远程 slot。可移植做法是 `farm.py keep JOB` 把结果复制成 `farm/pack/JOB.pt`，再 `--init JOB.pt`。

### 2.4 默认训练规模

- `--workers 6 --envs 32` → 192 个环境；`--pipeline 2`；`--auto-load` 会按 192 总 env 校准 workers/envs。
- line 任务实际是 `workers=16, envs=12`（也是 192）。
- 每轮 `rollout=256` 决策/env → 49,152 decisions/round（12 个 minibatch × 4096）。
- 202 CPU learner 稳态约 22.5k decisions/s；物理和训练更新争同一批 CPU 核。

---

## 3. 训练机制（已核对）

### 3.1 观测：152 维

```text
0..32    33 维车辆状态（速度/横速/角速度/yaw、漂移、gauge、nitro、boost、phase、wall、
         instantGauge、charger、start window、上一动作 5 维、airborne 等）
33..57   5 个前方 gate × 5 维（前向偏移、右向偏移、Δy、gate 法向·前、gate 法向·右）
58..79   11 条射线 × 2 维（角度 -90..90°，命中距离、落差）
80..81   终点特征：最后一圈标志、到终点距离/1000
82..86   gap 特征：起步窗口、小喷窗口、EX 可用、N2O 溢出、漂移线质量
87       参考线存在标志（1=有 reference；0=无）
88..151  16 个未来参考点 × 4 维（前向偏移/100、右向偏移/100、参考速度/60、曲率×10）
         步长 LINE_STEP_M=10 m，LINE_POINTS=16
```

- `bench/finish-context.ts`: `FINISH_OBS_DIM = 152`；`bench/kartrl.ts`: `LINE_POINTS=16`、`LINE_STEP_M=10`。
- `rl/train.py`: `EXPECTED_OBS_DIM = 152`；`rl/model_import.py` 只接受 `obs_mean.shape == (152,)`。
- 没有名为 `line_valid` 的符号；有效性就是 `o[87]`。
- `env-server.ts` 把 `finishAware=true` 和 `obsDim=FINISH_OBS_DIM` 写死；`--no-finish-aware` 的 argv 槽位被解构但未使用，**实际不生效**。
- `observe()` 的参考 progress 不加 `sectionDistance`，而 `step()` 的 practice `routeProgress` 加；后期 section 的练习起步会在 65 维 line block 和 KSV 奖励里得到不同 progress。属于已知不一致，未做运行时验证。

### 3.2 动作：96 个组合，13 个 logits

```text
HEADS        = [4, 3, 2, 2, 2]   # steer: none/left/right/both, accel: none/forward/reverse, drift, boost, exceed
N_ACTIONS    = 96
actor 输出    = 13 个 logits（各头独立 softmax）
编码          steer != 3: steer + 3*accel + 9*drift + 18*boost + 36*exceed   # 0..71
             steer == 3: 72 + accel + 3*drift + 6*boost + 12*exceed           # 72..95
```

- `action=32` 解码为：steer=2（右）+ accel=1（前进）+ drift=1 + boost=1，即“右+前进+漂移+加速”。旧文档的 action=32 与此一致。
- `LEGACY_HEADS=[3,3,2,2,2]`（72 动作）用于旧 checkpoint；`--init` 可在 3→4 转向头上扩展（新增 both-steer 行，bias 减 `log(100)`，初始约 1%）。
- 动作 ID 是模型/物理契约，只能追加，不能重排。

### 3.3 决策步长与物理

- 物理子步是 **2 ms**（`client/src/driving/frame-pipeline.ts` 的 `MAX_SUBSTEP_SECONDS≈0.002`）；16 ms 是 AI 输入/动作 tick（`AI_TICK_MS=16`）。
- 训练 `--repeat` 表示一个决策覆盖多少个 16 ms tick。**默认 `repeat=2` → 32 ms/决策**。
- `repeat` 会按 `scale=repeat/2` 缩放：`gamma=0.997**scale`、`lam=0.95**scale`、`episode_steps=round(1000/scale)`、`rollout=round(256/scale)`；未显式传的 CLI 才填默认。
- `--repeat 1` 是 16 ms 决策（对齐 91.9 指法），`--repeat 4` 是 64 ms。
- `--resume` 强制 repeat 与 checkpoint 一致，不能用 `--resume` 切 repeat；要切只能用 `--init` 重开。
- 旧文档的 `maxSteps=9375`、debug `step=3, now-startAt=96ms` 都是 32 ms/步的证据；`9375×32ms=300s`。

### 3.4 Episode 与起步

- 训练 `officialProb=0.25`：25% official，75% practice；评估/eval 强制 100% official。
- official reset：`preStartTicks = round(464/16)+1 = 30` ticks（480 ms），倒计时期间 `up:true`，`startAt = now + 30*16`；race clock 从 GO 起算。
- practice reset：从 `info.starts` 随机 section，横向 ±2.5 m、朝向 ±0.15 rad；可选 `--flying-start`、`--start-section`、`--shortcut-practice`；无倒计时。practice 的 `startAt = now - 60_000`，所以 `raceMs` 在第一个 practice step 约为 60 s。
- episode 上限：
  - practice：`--episode-steps`，默认 1000 decisions = 32 s（repeat=2）。
  - official finish-aware：`max(episode_steps, trunc(300/(repeat*0.016)))`；repeat=2 时是 9375 decisions = 300 s。
  - farm 里 `episode_steps=4000` 是 128 s（repeat=2），不是 32 s；旧文档把“32 秒局”和“4000 步”混在一张表里。
- done：0 running、1 terminated、2 truncated；truncated 用 final obs 的 value 做 bootstrap。

### 3.5 网络与 PPO

- actor：152→256→256→13；critic：152→256→256→1；hidden 两层 Linear+Tanh；actor 头 `out_gain=0.01`，critic `1.0`；共 **213,518 参数**（约 0.85 MB fp32）。
- 归一化：`((obs-mean)/(sqrt(var)+1e-6)).clamp(-8,8)`；`obs_mean/obs_var/obs_count` 是 buffer。
- 初始化时如果 `state.steps==0`，先跑 150 个随机 warm-up 决策（强制 accel=forward），再 `update_norm` 并 reset。
- 默认：`rollout=256`、`epochs=4`、`minibatch=4096`、`lr=3e-4`、`eps=1e-5`、`clip=0.2`、`entropy=0.01`、`max_kl=0.03`、`eval_every=20`、`rollback_patience=3`、`rollback_regression=0.03`、`races=3`。
- PPO loss：`pi_loss + 0.5*v_loss - entropy*entropy.mean()`（v_loss 已含 0.5，实际 MSE 系数 0.25）；全局梯度范数裁剪 0.5；近似 KL 超 `max_kl` 时停止剩余 minibatch/epoch。
- 奖励会除以 running return std：`scaled = reward / (sqrt(ret_var)+1e-8)`。98.416 的 best.pt 里 `ret_var=162.554`。

### 3.6 奖励

基础（`bench/kartrl.ts`）：

| 项 | 值/行为 |
|---|---|
| 进度 | `0.05 × Δpotential`（每米 0.05，按 gate chord 的 potential） |
| 撞墙 | `0.05 × (0.4 + localWallPenalty) × repeat/2` 每决策；可选 wall-speed penalty |
| 坠落 | -5，episode end |
| 卡死/noProgress | -3，episode end |
| 救援 | -0.125/次；第 3 次按坠落结束 |
| 可选 | gauge、mini-boost、start-boost、drift retention、gauge-full drift penalty、EX、shortcut、KSV time/route；默认大多为 0 |

checkpoint 模式（`--checkpoint-reward`）：

```text
每个决策:
  checkpointReward = ksvReward + checkpointRewardDelta
  checkpointRewardDelta = 0
  if (done == 'finished' && ksvReference)
      checkpointReward += FINISH_BONUS + FINISH_TIME_WEIGHT * (ref.timeMs - raceMs)/1000
  reward = checkpointReward          # 基础进度/墙/救援/gauge/mini/start/drift/EX/shortcut 全部被替换
  reward += FALL_PENALTY 或 STALL_PENALTY（仍照常追加）
```

- 常量：`CHECKPOINT_BONUS=1`、`FINISH_BONUS=10`、`FINISH_TIME_WEIGHT=1`、`REWARD_PER_M=0.05`、`WALL_PENALTY_M=0.4`、`FALL_PENALTY=5`、`STALL_PENALTY=3`。
- 检查点 delta：`follow()` 中只要 `sectionDistance[s]` 有限且发生 section 切换就 `+1`。**没有方向检查，反向穿越也会加；off-loop 分支也算；不是 61 个参考 checkpoint；`checkpointCount` 只自增、从未被读。**
- **没有逐检查点 split-time 对比**。help 文本承诺“split/final time vs reference”，实现里只有“每门 +1 + 冲线时间项”。
- 冲线时间项没有限定 official 起步；practice 的 60 s 偏移时钟可能把错误的时间喂进 `(ref.timeMs-raceMs)/1000`。
- `ksvReward` 在 `ksv_time_reward/ksv_route_reward` 非 0 时仍然生效，所以 checkpoint 模式并非“完全稀疏”。
- 旧文档计划的“完成优先”版本（`FINISH_BONUS=1000`、`CHECKPOINT_BONUS=1`、`FINISH_TIME_WEIGHT=0.1`）**尚未实现**。实现前必须处理：
  - `+1000` 会进入上面的 running-std 归一化；98.416 的 `ret_var=162.554`，首次冲线可能打爆方差/advantage，需要 clip 或单独尺度。
  - practice 会把随机局 lap 设为 1..laps；75% 的练习局若随机到最后一圈终点前，可能几秒拿到 +1000。完成奖励必须限定 official/完整圈，或校验起点 progress。
  - 检查点 +1 要改成有序的 61 个 race gates，并加方向/顺序检查。

### 3.7 评估、checkpoint 与记录

- 每 20 轮：先写 `last.pt` 并复制为 `eval.pt`，再跑一局 deterministic official race（1 env，seed 999，official=1，max_steps=9375），30 s × `max(1,2/repeat)` 的 wall-clock watchdog。
- `best.pt`：只在 outcome=`finished` 且 `det[1] < state['best']` 时写；`farthest.pt`：最大 progress；`last.pt`：每轮。
- 连续 3 次实质回退（unfinished 在已有 best 后也算一次；回退 = 时间 > best + max(2s, 3%)）会恢复 `best.pt`、重建 Adam（lr 减半）、恢复 `ret_var/ret_count`。
- `--evolution`（默认 true）每轮写 `records/.pending-<round>.ksv`；有改进才重命名为 `records/<round:05d>-<seconds:.3f>s.ksv` 并写同名 `.json`。
- checkpoint 结构：`{'policy','optim','state','args','heads'}`；state 含 steps/rounds/best/farthest_m/ret_var/ret_count/regression_evals。
- `--init`：加载权重，只保留 `ret_var/ret_count`，计数清零；87 维可扩到 152（`observation_weights` 复制旧列、新列置零；`obs_count` 不变）。
- `--resume`：恢复 policy+optimizer+完整 state，并强制 repeat、mode/speed/kart build、heads、观测布局一致。
- **`--resume`/`--race` 不会恢复 `ksv_reference`、`ksv_time_reward`、`ksv_route_reward`、`checkpoint_reward`**——它们只是普通 CLI 参数。重启时不重新传，`o[87]` 会变 0、奖励项被静默关闭。

---

## 4. 任务结果（2026-12-07 核对，修正旧表）

| 任务 | 配置 | 实际最好 | 旧文档 | 说明 |
|---|---|---|---|---|
| `village_R01-x-k1636-line` | 2.0h，official 0.25，ep 1000，init `xfer-best` 100.080，ref 67a（退化），KSV reward 0 | **98.416 s @ round 1320** | 98.48 | 98.48 是 round 780 的中间记录；1452 轮、72 次 eval、2.001h；best.pt steps 64,880,640 |
| `village_R01-x-k1636-mix6` | 6.0h（实际 4.035h），official 0.25，ep 4000，init `line-best` 98.816 | **99.520 s @ round 640** | 100.86 | 3004 轮、150 次 eval；后 ~2360 轮平台 + 6 次 ROLLBACK（lr 7.5e-5→2.34e-6）；从未超过初始 98.816 |
| `village_R01-x-k1636-ex` | 2.0h（实际 0.731h），official 0.25，ep 1000，init xfer 100.080 | **99.664 s @ round 280** | 100.50 | 100.50 是 round 20 的早期记录；37 次 eval |
| `village_R01-x-k1636-xfer` | 2.0h（实际 0.407h），init s2 102.960 | **100.080 s @ round 360** | 100.08 | 389 轮、19 次 eval |
| `village_R01-x-k1636-allstart6` | 6.0h（实际 0.053h），official 1.0，ep 4000，init line-best 98.816 | **102.352 s @ round 20** | 102.35 | 仅 29 轮、1 次 eval；official-only 比 98.816 初始化慢 3.536 s，不能与 25% official 结果直接比 |
| `village_R01-pure-cp6b` | 6.0h（实际 3.733h），official 0.25，ep 4000，`checkpoint_reward=true`，`ksv_time_reward=1.0`，ref `ksv-ref-checkpoints.json`（旧 123 点） | **无完整圈** | 无完整圈 | 2732 轮、136 次 eval、0 finished；最远 2917 m（赛道 7422 m）；无 best.pt、0 records |
| s1 / s2 / s3 | rl/runs，CPU | 114.832 / 102.960 / 103.040 | s2/s3 一致 | s2 两段 resume 共 ~4.95h/5h；s3 1.132h/4h |
| official-smoke / official-debug | official=1.0 | 无 eval | — | 分别 16/11 轮，未到 eval_every=20；只有 last.pt |

- **所有 job 状态**：line=done（自然结束）、official-debug=done；mix6、pure-cp6b、allstart6、ex、xfer、official-smoke=stopped；allstart（相对路径 `line-best.pt` 找不到）和 pure-cp6（slot-3 找不到 `ksv-ref-checkpoints.json`）failed。
- **同时停止**：mix6 与 pure-cp6b 的 STOP 时间戳完全相同（2026-12-07 06:42:31.373362468），是一次同时停止请求；发起者和原因没有记录。
- **官方“speed 0”是误读**：`round ... speed 0.0 episode 0 m` 是已完成回合的聚合值；official 的起步/时钟/位置/速度在 debug 日志里正常。不过，**没有一次完整跑通的 official 训练局**：official-debug 只有 11 个 debug step，official-smoke 16 轮无 eval，allstart6 在 0.053h 被停。official 训练是否“有效”仍未被验证。
- **成绩谱系**：`xfer-best.pt` = xfer round 360（100.080）；`line-best.pt` = line round 480（98.816），不是 line 最终 98.416。mix6/allstart6/official-* 都从 98.816 起步，所以 mix6 从未超过自己的初始。**权威 best 是 `farm/state/runs/village_R01-x-k1636-line/best.pt`（98.416）**，不是 `farm/pack/line-best.pt`。

---

## 5. 关键数据与奖励问题（优先级最高）

### 5.1 训练实际使用的 67a 参考是退化的 2-sample 直线（必须修）

- `farm/state/ksv-references/67a747ad5c82.json`：**920 samples / 3456 line**，`timeMs=91888`，`firstMoveMs=7100`，2026-12-07 01:40 生成；这是正确版。
- `farm/pack/ksv-ref-67a747ad5c82.json`、`farm/local-worker/pack/`、`slot-2/pack/`、`slot-3/pack/` 的同名文件：**2 samples**（`[[0,0],[91888,6909.5]]`），`firstMoveMs=0`，line 是起点→终点的直线弦（与 state 真实线最大 xz 偏差约 940 m）；2026-12-06 23:14 的旧副本，01:40 修复后从未重新打包。
- 这个 2-sample 签名是 `ksv-route.mjs` 的 `t` vs `time` bug 造成的：解码字段是 `time`（0.1 s 单位），输出 map 成 `{t: s.time}`；`ksv_reference.py` 读 `stamp.get('time',0)`，所有时间变 0，samples 只剩起点/终点，line 退化成直线。
- **影响**：line / mix6 / allstart / ksv 等任务的 65 维“线观测”全部来自这条直线；line 从 100.080 到 98.416 是真实实验现象，但不能归因于“91.9 参考线有效”——**真正的 920 点线从未参与训练**。旧文档 §2.2/§10 的“训练/评估是真实线感知”不成立。
- **修法（2026-12-07 已执行）**：
  - 已把 state 的 920 点版本复制进 `farm/pack`、`farm/local-worker/pack`、`slot-2/pack`、`slot-3/pack`，并用 sha256 校验一致；旧 2-sample 副本备份在 `/home/<user>/kartsim-refs/backups/20261207-degenerate-refs/`。
  - 已新增 `rl/check_ksv_references.py`：扫描 state/pack/slots；67a 要求 `samples>=900`、`firstMoveMs>0`；`e5f1b1646f44` 标记为已知弃用 WARN。
  - 已在 `rl/newmap.py` 的 `cmd_custom` 和 `rl/train.py` 的 `--ksv-reference` 加载处加硬拦截：`samples<=2` 直接拒绝；67a 还要求 `samples>=900` 且 `firstMoveMs>0`。
  - 开训前仍应运行 `python3 rl/check_ksv_references.py`，并抽查 line 中段点到弦的距离。

### 5.2 checkpoint 参考（2026-12-07 已重建）

- **旧版问题（已修复）**：`farm/local-worker/pack/ksv-ref-checkpoints.json` 曾是 123 samples / 123 line，`firstMoveMs=0`；组成是 `1 起点 + 61 lap1 门 + 60 lap2 门 + 1 终点`，lap1 时间直接抄 `splitMs`（含 +700ms `startOffsetMs`），lap2 有 ~70.9m 平均误差和 836.6 m/s 末段；line 只有 123 个门点，`gapSpans` 合并成覆盖全路线的单一 span，`distanceNear` 恒为 Infinity，**route reward 永远失效**。
- **重建结果**：已用 91.904 的稠密轨迹重建；`farm/pack`、`local-worker/pack`、`slot-2`、`slot-3` 的 `ksv-ref-checkpoints.json` 现在都是 **920 samples / 3456 line**，`timeMs=91888`、`firstMoveMs=7100`、`finishProgress=6909.5`；line 只在 8 个 shortcut join 处有局部 gap（覆盖 176m/6909m），route reward 可正常工作。旧 123 点文件备份在 `.../backups/20261207-degenerate-refs/`。
- **注意**：这不是“best-splits 拼接”，而是 91.904 单一跑法的真实时间→progress 曲线；`village_R01-checkpoints.json` 里的 splitMs 仍是诊断数据。把 `firstTimeAt(gate progress)` 与 `splitMs-700` 对比，多数门残差 2–10ms；S27/S28、S34/S35 等共享 progress 的门会有 0.5–1.2s 的 `firstTimeAt` 歧义，不影响 `progressAt` 时间奖励。
- **preflight**：`rl/check_ksv_references.py` 现在要求 checkpoint 参考 `samples>=900`、`line>=1000`；`train.py` 加载时也会拒绝稀疏 checkpoint 参考。
- pure-cp6b 的 route reward 是 0，旧 bug 没直接触发；但 `ksv_time_reward=1.0` 用的是旧时间轴。**不能把 pure-cp6b 的失败只归因于“3.7h 不够”**。

### 5.3 checkpoint 奖励实现的问题

> 2026-12-07 晚间已改为 v4：CHECKPOINT_BONUS=5、FINISH_BONUS=500、FINISH_TIME_WEIGHT=1.0、split clamp -5..+5s，61 门有序；详见 §12。

- 任意 section 切换 +1，含反向穿越和 off-loop 分支；可以在边界来回振荡刷分；`checkpointCount` 未使用。
- 没有逐检查点 split-time；冲线时间项没有限定 official；practice 60 s 偏移时钟可能污染时间项。
- `env-server` 把 `finishAware=true` 写死，`--no-finish-aware` 无效。
- `--resume` 不恢复 KSV/checkpoint 奖励参数（见 §3.7）。
- 旧文档的“完成优先”设计（+1000/+1/0.1）未实现，且与现有 `ret_var` 归一化、practice 末圈起步有冲突（见 §3.6）。

### 5.4 live / 网页端

- `live/live-observe.ts` 只写 0..86，87..151 保持 0；只有训练时 `--ksv-reference` 为空，live 才与训练一致。
- 98.416 的 line 任务有 reference（虽然是退化直线），所以 live/race-probe 会在训练看到非零线特征的位置喂 0。
- `live/live-ref.ts` 比较全部 152 维，但它构造的 Race A 不带 `ksvReference`，两边都是 0，**exactness gate 检测不到这个问题**。
- 当前部署的 `live/dist-ai/index.html` 仍是 87 维构建，`KartSim-src/client/live-ref.mjs` 的 `FINISH_OBS_DIM=87`；`live.py` 会在源码摘要变化时重建，但直接 `serve-live.py`/`node live-ref.mjs` 会拒绝 152 维 driver。
- 8 车 `race-probe` 是同步实验，独立于生产 trainer；`rl/spectate.py` 最多合并 8 条 KSV，仅供 `/race/` 观看。

### 5.5 201：只有 GPU 可用

- 201：`201 训练机`，Arch Linux，i9-13900KF（24C/32T），31 GiB，RTX 3070 8 GB，Python 3.14.10，Node 26.13.1，**没有 torch、没有 `/home/<user>/KartSim`、没有 nvcc**；`/home` 54 GB 可用；202-201 是 1 GbE。
- **用户约束：201 的 CPU 还有别的重要任务，只有 GPU 空闲。** 因此：
  - 不要把 env/物理/整机训练放到 201；不要在 201 上跑 `--sim-for` 的 env helper。
  - 唯一可考虑的是 **201 作为 learner**：`train.py --device cuda --remote-workers N` 在 201 上只做网络更新；202 作为 env helper：`train.py --sim-for 201:8793 --sim-workers N`，物理仍在 202 CPU。
- 但这条路径的性能没有优势保证：
  - 仓库自带双机实测（5700X + E5）是 **30% 更慢**（17.3k vs 24.5k decisions/s）。
  - 202 CPU learner 已约 22.5k decisions/s；1 GbE 在 1240 B/decision 下理论上限约 90k env-decisions/s，实际更低。
  - 网络很小（213,518 参数，0.85 MB），RTX 3070 8 GB 远远够用，但 GPU 只加速 update，物理仍是瓶颈。
- 结论：**先用满 202 CPU；只有在测得 update 是瓶颈、且 202 env 还有余量时，才把 201 当纯 GPU learner 接入**。接入前要装 torch（cp314 可用 2.15.0）、复制项目/pack、确认 8793 端口和防火墙；201 没有项目，需要从 202 复制或重新部署。

### 5.6 batch league

- 旧文档 §7 的“同批 2–3 个策略、自动按完成率/时间选最优、下一批自动 `--init`、自动更新 best line/checkpoint”**目前没有对应代码或运行记录**。
- 现有 farm 只是独立 job 队列；选优、接续、pack 更新仍是手工。要做 batch league，需要先写调度/选优脚本，并解决 §5.1 的参考打包问题。

---

## 6. 文件与路径

### 训练代码（202）

```text
/home/<user>/KartSim/kart-train/webclone/
  bench/kartrl.ts              # RlEnv：152 观测、奖励、official/practice reset
  bench/kartenv.ts             # KartEnv：物理、倒计时/preStart、step/obs
  bench/env-server.ts          # KRL1 二进制 env server（obsDim=152 写死）
  bench/finish-context.ts      # FINISH_OBS_DIM=152
  bench/ksv-reference.ts       # KsvReference：time/line/gapSpans
  bench/action-space.ts        # 96 动作 encode/decode
  bench/exceed-reward.ts       # EX 窗口
  bench/reverse-guard.ts       # 反向/卡死守卫
  rl/train.py                  # PPO learner、eval/best/rollback、--init/--resume
  rl/action_space.py           # HEADS、87→152、3→4 扩层
  rl/model_import.py           # 只接受 152 输入
  rl/ksv_reference.py          # 参考构建器（读 stamp['time']）
  rl/check_ksv_references.py   # 参考 preflight（67a >=900、firstMoveMs>0；e5f1 WARN）
  rl/fingering.py              # 指法导出（本次未核对完整链路）
  farm/farm.py                 # hub
  farm/worker.py               # worker
  farm/load_balance.py         # auto-load
  farm/README.md               # 运维/双机说明
  live/live-observe.ts         # 只写 0..86
  live/live-ref.ts             # exactness gate（Race A 无 reference）
```

### 运行数据

```text
/home/<user>/KartSim/kart-train/webclone/farm/state/hub.json          # 16 个 job 的权威状态
/home/<user>/KartSim/kart-train/webclone/farm/state/runs/<job>/       # log/config/best/last/eval/farthest/records
/home/<user>/KartSim/kart-train/webclone/farm/state/ksv-references/   # 67a 920 点正确版、e5f1 旧版
/home/<user>/KartSim/kart-train/webclone/farm/pack/                   # hub 打包给 worker 的包
/home/<user>/KartSim/kart-train/webclone/farm/local-worker/pack/      # slot-1 + 手工文件（line-best.pt 98.816、ksv-ref-checkpoints.json）
/home/<user>/KartSim/kart-train/webclone/farm/local-worker/slot-2/pack/
/home/<user>/KartSim/kart-train/webclone/farm/local-worker/slot-3/pack/
/home/<user>/kartsim-refs/                                            # ref-1636-91904.ksv、village_R01-checkpoints.json、line-91904.json、91.904 fingering
```

### 参考/检查点

- 正确参考（state，920/3456）：`farm/state/ksv-references/67a747ad5c82.json`
- 退化参考（pack/slots，2/3456）：**不要用** `farm/pack/ksv-ref-67a747ad5c82.json`、`local-worker/pack/...`、`slot-2/...`、`slot-3/...`
- 旧版 s3 参考（2 samples）：`farm/state/ksv-references/e5f1b1646f44.json`，**不要用**
- 检查点参考（123/123，时间轴待修）：`farm/local-worker/pack/ksv-ref-checkpoints.json`
- 诊断表（61 gate）：`/home/<user>/kartsim-refs/village_R01-checkpoints.json`
- 91.904 指法：`/home/<user>/kartsim-refs/village_R01_k1636_v56-ZeroHit_91.904_fingering.json`（5744 ticks × 16 ms；`finishedMs=91904`）
- 91.904 KSV：`/home/<user>/kartsim-refs/ref-1636-91904.ksv`（header `bestTimeMs=91888`；与轨迹差一个 16 ms tick）
- 权威 best：`farm/state/runs/village_R01-x-k1636-line/best.pt`（98.416，round 1320）
- **不要用** `farm/pack/line-best.pt` 当 98.416；它是 line round 480 的 98.816 快照

### 面板/隧道

- 202 面板：`http://127.0.0.1:8890/`（SSH 隧道）
- 隧道：`ssh -N -L 8890:127.0.0.1:8890 202 训练机`
- 离线驾驶页：`http://127.0.0.1:8895/`（需要 `-L 8895:127.0.0.1:8895`）
- worker dashboard：`http://<202>:8892/`

---

## 7. 运维与复现

### 7.1 开训前检查

```bash
# 1) 没有 active job
ssh <user>@202 'pgrep -af "train.py|env-server" || true'
ssh <user>@202 'python3 - <<PY
import json
h=json.load(open("/home/<user>/KartSim/kart-train/webclone/farm/state/hub.json"))
print({k:v.get("status") for k,v in h.get("jobs",{}).items()})
PY'

# 2) 参考文件检查（每个 pack/slot 都要跑）
ssh <user>@202 'python3 - <<PY'
import json,glob
for p in glob.glob("/home/<user>/KartSim/kart-train/webclone/farm/**/ksv-ref-*.json", recursive=True):
    d=json.load(open(p))
    print(p, "samples=",len(d.get("samples",[])), "firstMoveMs=",d.get("firstMoveMs"))
PY'
# 期望：samples >= 900，firstMoveMs > 0；2 samples 的副本全部替换

# 2.5) 运行 preflight（推荐；e5f1 会显示 WARN，67a 必须 OK）
ssh <user>@202 'cd /home/<user>/KartSim/kart-train/webclone && python3 rl/check_ksv_references.py'

# 3) 权威 best 确认
ssh <user>@202 'ls -l /home/<user>/KartSim/kart-train/webclone/farm/state/runs/village_R01-x-k1636-line/best.pt'
```

### 7.2 提交/停止（farm）

```bash
# 提交（示例；实际参数按 newmap.py 生成的为准）
ssh <user>@202 'cd /home/<user>/KartSim/kart-train/webclone/farm && python3 farm.py submit 202 训练机 JOB -- <train.py args>'

# 保留某个 job 的 best 到 farm/pack（可移植的 --init 源）
ssh <user>@202 'cd /home/<user>/KartSim/kart-train/webclone/farm && python3 farm.py keep JOB'
```

- 停止：panel 的停止操作或 hub 的 stop 命令；STOP sentinel 在 `<slot>/pack/runs/<job>/STOP`。
- 重启训练前先确认 hub `LOCAL_ONLY` 状态；当前是 `127.0.0.1:8865`、只批准本地 worker。要让 201 加入 farm，需要 `KART_FARM_LOCAL_ONLY=0` 并重启 hub；但按 §5.5，201 只应做 GPU learner，不建议加入 farm 当 env worker。

### 7.3 resume / init 的关键区别

- `--init`：加载权重，计数清零；允许 87→152 扩层；适合“从旧模型继续新实验”。
- `--resume`：恢复 policy+optimizer+完整 state；强制 repeat/heads/观测布局一致；适合“同一实验中断续跑”。
- **两者都不会恢复 `ksv_reference` / `ksv_time_reward` / `ksv_route_reward` / `checkpoint_reward`**；续 98.416 时必须重新传相同的 CLI 参数，否则 65 维线输入会变 0、奖励项关闭。
- `--repeat 1` 不能用 `--resume` 切换；只能用 `--init` 重开。

---

## 8. 下一步（按优先级）

> 2026-12-07 晚间：§8.4 的 A/B 已停止；自参考批循环与固定观测线见 §12。

1. **修参考打包（2026-12-07 已完成）**
   - 已把 `farm/state/ksv-references/67a747ad5c82.json`（920 samples）复制到 `farm/pack`、`local-worker/pack`、`slot-2/pack`、`slot-3/pack`，并用 sha256 校验一致；
   - 已新增 `rl/check_ksv_references.py`，并在 `newmap.py`/`train.py` 加硬拦截；旧 2-sample 副本已备份；
   - 重跑 line/KSV 任务前仍先运行 preflight，确认实际加载的是 920 点版本。
2. **修 checkpoint 参考（2026-12-07 已完成）**
   - 已用 91.904 稠密轨迹重建为 920 samples / 3456 line；line 只在 8 个 shortcut join 处有局部 gap；
   - 已同步到 `farm/pack`、`local-worker/pack`、`slot-2`、`slot-3`，旧 123 点文件已备份；
   - `rl/check_ksv_references.py` 和 `train.py` 现在会拒绝 `samples<900` 或 `line<1000` 的 checkpoint 参考；
   - 注意：这是 91.904 单一跑法，不是 best-splits 拼接；如果以后要 best-splits，必须用每段真实 KSV 轨迹重建。
3. **修 checkpoint 奖励语义**
   - 检查点绑定有序的 61 个 race gates，加方向/顺序检查；
   - 加逐检查点 split-time（如需要），冲线时间项只对 official/完整圈；
   - 处理 practice 60 s 偏移时钟；
   - “完成优先”常量（+1000/+1/0.1）配合 clip 或单独尺度，防止 `ret_var` 归一化被打爆。
4. **受控 A/B（验证“线”到底有没有用）**
   - 从 98.416 的 `best.pt` 出发，同 init/seed/steps/奖励；
   - A：正确 920 点参考；B：`--ksv-reference` 为空（65 维全 0）；
   - 只改参考，不同时改观测维度/训练时长，才能归因。
5. **live 与榜单**
   - 修 `live-observe.ts` 写 87..151，或为 live 单独训练一个无 reference 模型；
   - 修 `live-ref.ts` 的 Race A（带 reference）和 `dist-ai` 重建；
   - 确认 `.pt` → `kart-ai-live-trajectory-v1` 的导出链路（`rl/fingering.py`/`fingering_sim.py`），包括双喷补点、16 ms tick、8 MiB/37500 tick 限制。
6. **201 GPU（最后再做）**
   - 先用 202 CPU 跑满；测 update/sim 占比；
   - 只有在 update 是瓶颈时，才在 201 装 torch/项目，跑 `--device cuda --remote-workers` learner，202 跑 `--sim-for 201:8793` env；
   - 不要在 201 CPU 上跑 env；不要指望 GPU 解决物理瓶颈。
7. **batch league（可选）**
   - 先写选优/接续脚本；现有 farm 不会自动做 §7 的事；
   - 依赖 §8.1 的正确参考。

---

## 9. 避坑清单

- **观测线必须固定**：自参考更新可以更新奖励 split/finish，但不要同时换 152 维观测线或重置 65 维线归一化。`selfdrive2` 在 round 43 换到 133.248 自参考线后 60/80/100/120 连续崩，三次 rollback。
- **第一次自参考更新也要 ≥100 轮**：round 43 的第一次更新太早；固定 134.304 线 + 133.248 权重是当前稳定配置。
- **201 GPU 当前不用于训练**：32-env 两机 benchmark 的 sim 占 92–93%、update 1%、GPU 1–2%；物理在 CPU。
- **开训前先跑** `python3 rl/check_ksv_references.py`；67a 必须 OK，`e5f1` 只应显示 WARN，不能用于训练。
- **不要用** 残留的 2-sample 67a 副本；2026-12-07 已统一替换为 920 点版本，但新 pack/slot/远程复制仍可能带回旧文件，先检查 `samples` 和 `firstMoveMs`。
- **不要用** `farm/pack/line-best.pt`（98.816）当最好；权威是 `farm/state/runs/village_R01-x-k1636-line/best.pt`（98.416）。
- **不要用** `farm/state/ksv-references/e5f1b1646f44.json`（2 samples）。
- **不要**用旧的 123 点 `ksv-ref-checkpoints.json`；2026-12-07 已替换为 920/3456 的 91.904 稠密版，preflight 会拒绝稀疏版本。
- **不要**用 round 日志的 `speed 0/episode 0` 判断车是否在动；那是已完成回合聚合。
- **不要**在 slot 里用相对 `--init`/`--ksv-reference`；相对路径只在当前 slot 的 pack 下解析。202 本地可用绝对路径，远程 slot/201 必须把文件放进每个 pack。
- **不要** resume 98.416 时不传 `--ksv-reference`/奖励参数；否则线输入变 0、奖励被关。
- **不要**用 `--resume` 切 `--repeat`；只能 `--init`。
- **不要**在 201 CPU 上跑 env/整机训练；201 只有 GPU 空闲。
- **不要**把旧文档的 98.48/100.86/100.50 当最终成绩；它们是早期记录。
- **不要**把 `--no-finish-aware` 当有效开关；env-server 写死 `finishAware=true`。
- **不要**把本地 `kart-ai-lab`（28 维/12 动作/64ms/JSON）与 202（152 维/96 动作/32ms/.pt）混用。
- 本地 `ref/village_R01-k1587-best-96.400.pt` 是 82 维旧 checkpoint（kart 1587，13 logits），`model_import.py` 只接受 152；没有 82→87/152 的自动路径。

---

## 10. 待决问题

1. **目标优先级**：先“跑进 91.888”，还是先“产出能上游戏 AI 榜的 16 ms 指法/KSV”？两者的验收和最后一步不同。
2. **201 GPU 是否现在接入**：按 §5.5，建议先测 202 的 update/sim 占比；只有 update 是瓶颈才接。接入拓扑固定为“201 learner + 202 env”，201 CPU 不参与。
3. **`--repeat 1` 实验**：91.9 指法是 16 ms，当前训练是 32 ms；是否单独开一轮 `--init` 的 repeat=1 对照（注意它会改 gamma/lambda/episode/rollout）。
4. **参考再生成的责任人/流程**：谁负责从新 best KSV 生成正确 line/checkpoint 参考并同步所有 slot；没有这个流程，batch league 和后续实验都会再次踩 §5.1。
5. **batch league 是否要做**：当前只有独立 job 队列；要做需要先写调度/选优脚本。

---

## 11. 快速回顾（给下一位接手者）

1. 先读 §0、§5.1、§9。
2. 开训前跑 §7.1 的参考检查（`rl/check_ksv_references.py`）；67a 已修复为 920 点，checkpoint 参考已重建为 920/3456 的 91.904 稠密轨迹，但每次新 pack/slot 都要重新确认。
3. 权威基线是 98.416，不是 98.48/98.816；resume 时带齐参考和奖励参数。
4. 201 只借 GPU；202 的 CPU 物理才是主战场。
5. 任何“line 有效/无效”“checkpoint 奖励不行”“official 训练正常”的结论，先确认参考数据、奖励语义和是否真的跑完过一局。
6. 2026-12-07 晚间：自参考批循环、133.248、固定观测线、201 GPU 见 §12。

---

## 12. 2026-12-07 晚间更新：自参考批循环、133.248、201 GPU

> 本节记录 2026-12-07 白天到晚间的新工作；与 §5.3 的旧 checkpoint 奖励、§8.4 的 A/B 有冲突时，以本节为准。

### 12.1 一句话

- 新增 **从零自参考批循环**：bootstrap 只给 gate +5 / finish +500，先学会完赛；出现完整 2 圈后，用**最快的一次完整 2 圈**（不是逐门最快拼接）建立自参考，再用 split/finish 奖励继续。
- `selfdrive2` 在固定 134.304 自参考下跑出 **133.248s**（round 40，19 次碰撞），是目前从零自参考路线的最好。
- round 43 驱动把观测线换成 133.248 自参考并重置 65 维线归一化，随后 60/80/100/120 连续崩，三次 rollback；**观测线固定**是稳定性的关键。
- 当前 `selfdrive3`：从 133.248 best `--init`，固定 134.304 自参考线，`lr=1.5e-4` / `entropy=0.006`；round 20 eval **134.08s**（15 次碰撞），当前 rounds 73–76 speed 154–160 km/h；best 134.08（新 run），133.248 仍是 from-scratch 最好。
- 201 GPU 已验证：torch 2.11.0+cu128、RTX 3070、numpy 2.5.5；learner/helper 32 envs 的 sim 占 92–93%、update 1%、GPU 1–2%，**当前不用于训练**。

### 12.2 自参考批循环设计（已实现）

**Bootstrap**
- 从零、无 `--init`、无 `--ksv-reference`；65 维线观测全 0。
- 奖励：每门 `+5`，冲线 `+500`；无 split、无 KSV time/route、无碰撞惩罚（用户决定：速度优先）。
- 目标：先学会向前、按顺序过门、完成 2 圈；最多 200 轮，出现完整 2 圈后可在 ≥100 轮停止。

**自参考**
- 在完整完赛的 eval 里选**最快的一局**，用该局 KSV 生成 `kart-ksv-reference-v1`：
  - `node ksv-info.mjs <ksv> village_R01 <stamps.json>`；
  - `village_R01-sections.json`（61 段，由 `sections-dump.ts` 从 track 生成）；
  - `rl/ksv_reference.build`，100ms samples、2m line、61 门 split 由 `firstTimeAt` 得到。
- 已验证：91.904 KSV 重建成 920 samples / 3456 line、`timeMs=91888`、`firstMoveMs=7100`、`finishProgress=6909.442`（与 67a 的 6909.5 差 0.058m）。
- 自参考更新只在“更快完整圈 + ≥100 轮”时；**观测线固定**，不要每次更新 reference 都换线/重置归一化。

**Phase 2 奖励（v4）**
- `CHECKPOINT_BONUS=5`；
- `SPLIT_TIME_WEIGHT=0.5`，`splitSeconds=clamp(splitDelta/1000, -5, +5)`；
- `FINISH_BONUS=500`，`FINISH_TIME_WEIGHT=1.0`；
- 无碰撞惩罚（用户：撞墙不是重点，速度优先）；
- `ksv_time_reward=0`、`ksv_route_reward=0`；
- 61 门有序、每圈一次、只向前；practice 用相对锚点，冲线时间项只对 official。

**脚本**
- `selfdrive/build_reference.py`：KSV → 自参考。
- `selfdrive/reset_line_norm.py`：`obs_mean[87:152]=0`、`obs_var[87:152]=1`（换线时用；固定线时不需要再重置）。
- `selfdrive/run_batch.py`：bootstrap + 第一次自参考 + `--resume` 循环（旧版）。
- `selfdrive/run_phase2.py`：从旧 best `--init` + 自参考；`--init` 重置优化器；100 轮最小更新。
- `selfdrive/village_R01-sections.json`：61 段 sections。
- `selfdrive/pack`：直接训练 pack（v4 env-server hash `da9376…`）。

### 12.3 结果

**Bootstrap（`selfdrive`）**
- 104 轮结束；最快完整圈 **134.304s**（round 80；19 次碰撞）；用该局建了 `ksv-ref-self-20261207-101008.json`（134.304）。
- Phase 2（旧 v3 高 LR）在 174 km/h 后掉到 115–142，多次 rollback；该版本的 best 仍是 134.304。

**Phase 2 v4（`selfdrive2`，从 134.304 `--init`，固定 134.304 线）**
- eval：20 135.22s；40 **133.248s**（19 碰撞，新 best）；60 135.89s；80 144.77s；100 164.05s（38 碰撞，3 连退化 → rollback，LR 7.5e-05）；120 noProgress 37.28s/842m/148 碰撞（再次 rollback）；140 142.26s；160 143.44s（再次 rollback，LR 3.75e-05）；180 141.92s。
- best 仍是 **133.248s**；自参考在 round 43 被换成 133.248 线并重置归一化，随后崩；133.248 是在 **134.304 线**下跑出来的。
- 当前 `selfdrive3`：从 133.248 best `--init`，固定 134.304 线，`lr=1.5e-4` / `entropy=0.006`；round 20 eval **134.08s**（15 碰撞）；当前 rounds 73–76 speed 154–160 km/h，episode 3.6–5.7km；best 134.08（新 run），133.248 仍是 from-scratch 最好。

**历史对照**
- `village_R01-x-k1636-line` 的 **98.416s** 仍是绝对最好（91.9 专家线 + fine-tune）；自参考从零的 133.248 是不同基线，不能直接比较。
- 早期 A/B：line 98.416 vs noline 98.05（0.43h，已停），init 的 65 维归一化来自退化线，结论被混淆。

### 12.4 201 GPU 测试

- 201：RTX 3070 8GB；venv `/home/<user>/kartsim-gpu-test/venv`；torch **2.11.0+cu128**、CUDA 12.8、numpy **2.5.5**；`cuda.is_available()=True`；4096² matmul 42.75ms；小训练步正常。
- 两机：201 `train.py --device cuda --remote-workers 1`，202 `--sim-for` 起 1 个 32-env env-server；连接正常；fps 2.3–3.9k；**sim 92–93%、update 1%、GPU 利用率 1–2%**。
- 结论：GPU 可用，但当前任务被 CPU 物理/网络主导；201 CPU 有其他重要任务，当前不用于训练。201 的项目/pack 已复制，venv 保留。

### 12.5 关键教训

- **观测线必须固定**：换自参考线 + 重置 65 维归一化是 `selfdrive2` 崩溃的直接触发；固定 134.304 线 + 133.248 权重是当前稳定配置。
- **第一次自参考更新也要 ≥100 轮**；round 43 的第一次更新太早。
- **自参考用最快的一次完整 2 圈**，不要逐门取不同局的最快值（会合成不可达目标）。
- **finish time 权重/负 split**：旧版 0.1 / -0.5s 允许 AI 变慢；v4 的 1.0 / -5s 让 133.248 在早期出现，但也需要固定线/低 LR 才稳。
- **无碰撞惩罚**是用户的选择；速度优先；133.248 那局 19 次碰撞，不追求干净线。
- **201 GPU 不是瓶颈**；不要用 201 CPU 跑 env。

### 12.6 监控/操作

```bash
ROOT=/home/<user>/KartSim/kart-train
tail -f $ROOT/selfdrive/phase3-train.log
tail -f $ROOT/selfdrive/pack/runs/selfdrive3/progress.csv
pgrep -af "train.py.*selfdrive3"
# 停止（训练器在回合末保存并退出）
touch $ROOT/selfdrive/pack/runs/selfdrive3/STOP
```

当前固定线命令（`selfdrive3`）：

```bash
cd /home/<user>/KartSim/kart-train/selfdrive/pack
PATH=/home/<user>/node/bin:$PATH /home/<user>/KartSim/kart-train/.venv/bin/python -u train.py \
  --map village_R01 --laps 2 --rules 5 --workers 24 --envs 8 --pipeline 2 \
  --repeat 2 --episode-steps 4000 --official 0.5 --finish-aware --kart 1636 \
  --mode 个人 --speed-version 国服 --speed-tier 标准 \
  --lr 0.00015 --gamma 0.997 --lam 0.95 --clip 0.2 --entropy 0.006 \
  --epochs 4 --minibatch 4096 --eval-every 20 --max-kl 0.03 \
  --rollback-patience 3 --rollback-regression 0.03 --seed 20261210 \
  --torch-threads 16 --inference-threads 2 --device cpu --hours 48 \
  --checkpoint-reward --ksv-time-reward 0 --ksv-route-reward 0 \
  --name selfdrive3 --init runs/selfdrive2/best.pt \
  --ksv-reference ksv-ref-self-20261207-101008.json
```

### 12.7 下一步

1. 等 `selfdrive3` 的 round 40/60 eval；固定 134.304 线，若稳定并超过 133.248，继续；不要换观测线。
2. 如果需要在奖励上更新自基线（133.248/更快），**只更新 split/finish，不换观测线**；当前代码用一个 `ksvReference` 同时提供线和 split，若要做到这点需要拆成 `lineReference` 与 `rewardReference`（尚未实现），或暂时保持 134.304 固定。
3. 如果固定 134.304 线仍不能稳定超过 133.248，考虑把 91.9 的干净线作为固定观测提示、自参考只做奖励；这是下一步的备选。
4. 201 GPU 暂不接入；等 202 CPU 的 update 成为明确瓶颈再说。
5. 绝对目标 91.9 仍由原来的 98.416 线任务保持领先；自参考从零路线的当前 133.248 需要先稳定/追上，再谈与 98.416 的比较。
