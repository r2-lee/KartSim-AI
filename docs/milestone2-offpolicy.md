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
