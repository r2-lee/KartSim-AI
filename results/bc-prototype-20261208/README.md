# 2026-12-08 BC / Held+Pulse 原型结果

## 已完成

1. **Held + Pulse 动作模式**（7 键 × 4 态，2 bit/键，uint16）已接进 env-server `0x54`；
   `KART_DUAL_BOOST=assist` + `KART_EXPERT_START=1` 下专家指法 **精确回放 91.904 s（5744 ticks）**。
   原 `0x53` 96 动作协议不变，`league1/best.pt` 回归仍 **106.05 s**。
2. **BC 数据集**：`expert-91904.npz`，5744 samples，obs 152（line obs flag=1.0），states 7×4。
   元数据：[dataset-meta.json](dataset-meta.json)。
3. **BC 训练**：152→256→256→28（7×4），5-head 式逐头 cross-entropy；best val loss 0.163，
   各头 val accuracy：left 0.90、right 0.88、up 0.99、down 1.0、drift 0.94、boost 0.93、exceed 0.97。
4. **闭环评估**（`bc_race.py`，env-server 0x54）：
   - 纯 BC 最终 epoch：noProgress，**460 m / 1111 steps**；
   - 纯 BC best-val：noProgress，**518 m / 2400 steps**；
   - DAgger（progress 最近邻标签）：combined 8144，**22.3 m / 1035 steps**（更差）；
   - DAgger（同 progress ±60 m 内最近 obs 标签）：state-1 **1101.2 m / 2598 steps**；
     state-2（8342 samples）**615.9 m**；state-3（9187 samples）**443.7 m**。
5. 结论：Held+Pulse 表示和专家回放链路完全正确，但 **BC/DAgger-lite 仍无法闭环完赛**。
   最优是 state-conditioned DAgger 的 1101 m，离 7422 m 还很远；继续最近邻 DAgger 会退化。

## 为什么

- 只有一条 91.904 s 专家轨迹；BC 的逐头 accuracy 88–99%，但闭环每几拍就会有一次错误，
  观测分布很快离开专家轨迹，误差累积。
- progress 最近邻标签不区分横向/速度/朝向；state-conditioned 略有改善但仍是最近邻，
  在专家轨迹稀疏处给出的动作不一定是该状态的最优纠正。
- 继续用最近邻 DAgger 迭代会引入不一致标签（state-2/3 退化）。

## 任务 1：state-conditioned 控制器 + DAgger

- 纯专家 Held+Pulse 状态、无反馈：精确 91.904 s（基线）。
- 线偏移反馈：最好 1358.8 m / 2267 steps；不同 lookahead（10–60 m）1320–1389 m。
- progress-indexed 基态 ±pulse 归一化：1300–1301 m。
- pure-pursuit 转向 + 专家 drift/boost/EX：最好 **1389.4 m / 2028 steps**，仍 noProgress。
- 用该控制器自己的 1389 m 轨迹做 DAgger 数据，与专家合并（7772 samples）训练 BC：**736.2 m / 3600 steps**，不如 state-DAgger 的 1101 m。

结论：简单线跟踪 + 专家前馈只能覆盖到 ~1.4 km，无法通过后段；控制器数据也没有改善 BC。

## 任务 2：离线 RL（IQL）

- 专家数据 5744 transitions，reward=progress delta + 终点 +10，IQL 3000 updates：
  闭环 **512.0 m / 2400 steps**。
- 专家 + state-DAgger-1 数据（8144 transitions）：**601.9 m / 1105 steps**。
- Q/V loss 收敛到 ~0.002/0.0003，但策略仍无法闭环完赛；一条成功轨迹的离线 RL 不足以纠正分布偏移。

## 下一步选项

1. **状态条件更强的专家**：用专家 KSV/指法 + 横向/朝向扰动，构造 `state -> expert action`
   的局部控制器（而不是最近邻），再跑 DAgger；
2. **离线 RL**（IQL / CQL / AWAC）在专家数据 + 环境奖励上训练，绕开纯模仿的分布偏移；
3. **更多专家数据**：其他赛道/多次 91.9 级指法，或 95–100 s 的中间策略；
4. **混合目标**：BC 只初始化 actor/线权重，随后 PPO 在 Held+Pulse 动作空间微调（需要新 PPO 头，
   现有 train.py 是 5 头/13 logits，不兼容）；
5. 如果这条路线继续不收敛，回到“专家线奖励 + 现有 5 头 PPO”并接受 107–110 的平台，或换问题设定。

## 代码

- `webclone/bench/action-space.ts` / `kartenv.ts` / `kartrl.ts` / `env-server.ts`：Held+Pulse 与 `0x54`。
- `webclone/rl/held_pulse.py`：Python 编解码。
- `webclone/rl/bc_collect.py`：数据集采集。
- `webclone/rl/bc_pretrain.py`：BC 训练（保存 best-val）。
- `webclone/rl/bc_race.py`：闭环评估。
- `webclone/rl/bc_dagger.py`：DAgger-lite（progress/state 两种标签）。
- 数据集/checkpoint 在 202 的 `selfdrive/bc-dataset/`，未入 git（可重新生成）。
