# 专家指法回放验证（2026-12-08）

BC 计划的第一步：确认 `village_R01_k1636_v56-ZeroHit_91.904_fingering.json` 能否在本地环境复现 91.904 s，以及能否映射到现有 5 头动作空间。

## 输入

- 指法：`/home/<user>/kartsim-refs/village_R01_k1636_v56-ZeroHit_91.904_fingering.json`
  - `kart-ai-live-trajectory-v1`，16 ms/拍，5744 ticks，`dualBoostAuto=false`，`kart=1636`，2 圈
  - 按键事件只含 left/right/up/drift/boost/exceed

## 结果

### 1. 游戏物理直接回放：精确 91.904 s

用 `KartEnv` + `driveByEdges`（逐拍 dispatch 原始 edge 事件，`dualBoost="assist"`，`env.reset()` 不带 preStart 按键）：

```json
{"done":"finished","raceMs":91904,"ticks":5744,"progress":6910.001}
```

`progress=6910` 是 section-length 轴，与参考的 `finishProgress≈6909.5` 一致。**指法文件本身有效。**

### 2. 压成 5 头 held 状态：跑不完

把每个 tick 的 edge 序列只保留“最终按住状态”，再映射到 5 头动作（`steer/accel/drift/boost/exceed`），在同一个 `KartEnv` 里回放：

```json
{"done":"","raceMs":0,"ticks":5744,"progress":-96.39}
```

5744 拍后没有完赛，progress 为负。原因：专家指法在同一个 16 ms tick 内经常有多次 down/up（例如 `exceed down false` 后立刻 `down true`，以及 left/right 的快速点按），这是 **边沿触发**（EX/双喷/点按转向）；5 头动作只能表示“这个 16 ms 内最终按住什么”，无法表达 re-press。

### 3. Held+Pulse 通过 env-server 0x54：同样精确 91.904 s

```json
{"done":"finished","raceMs":91904.0,"ticks":5744,"progress":7421.2}
```

Held + Pulse 编解码已接进 env-server：`0x54` 命令每 env 读一个 uint16（7 键 × 2 bit），`KART_DUAL_BOOST=assist`、`KART_EXPERT_START=1`、`KART_LINE_OBS=1`。原 `0x53` 96 动作协议不变，`league1/best.pt` 回归仍精确 106.05 s。

## 结论

- 专家指法可以在游戏物理里精确复现，但**不能用现有 5 头 held 动作空间做 BC**；直接映射会丢失边沿事件，open-loop 回放已经失败。
- 训练/回放还需要两处模式修正：
  - `dualBoost`：训练环境默认 `"auto"`（自动双喷），专家文件是 `dualBoostAuto=false`；回放/BC 必须用 `"assist"`。
  - preStart：训练官方起步在倒计时按住 up，专家文件是从无按键 reset 开始的；回放/BC 必须用 `KART_EXPERT_START=1`（已加入 env-server）。
- BC 要落地，需要先决定**边沿动作表示**：
  1. 新动作空间：每个 16 ms 输出 7 个键的 down/up 事件（14 个二值头，或 7 个三态头），env 端 dispatch edges；与现有 96 动作/checkpoint 不兼容，需要从零训练。
  2. 8 ms 决策：把 re-press 拆成两个连续 held 动作；env 需要半 tick 应用，物理仍是 16 ms。
  3. 放弃指法 BC，改用 KSV 状态/轨迹做参考，或继续 PPO + 专家线奖励（本日已证明效果有限）。
- 在动作表示确定前，不要开始 BC 训练。
