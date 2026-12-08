# KartSim AI Training

卡丁车网页版 **KartSim** 的 AI 训练栈：Python PPO learner + TypeScript/Node 的无头物理环境 + 自博弈 ghost 池。这里只放训练相关代码，不含游戏前端、面板、训练数据、checkpoint 和 4.5 GB 游戏资源。

本仓库是 2026-12-07 训练轮次的代码快照。该轮从 bootstrap 的 **134.304 s** 降到 **106.05 s**（deterministic，`village_R01`，2 圈，kart 1636），详细记录见 [HANDOVER_AI_TRAINING.md](HANDOVER_AI_TRAINING.md)。

## 结果

| run | 配置 | 最好 det | 最好 5 场中位 | 最好单场 |
|---|---|---:|---:|---:|
| `league1` | no-line self-play，eval 3 场，EX 10/20 | **106.05 s** | 106.46 s | 105.456 s |
| `league2` | no-line self-play，eval 5 场，det 判据 + 时机奖励 | 106.256 s | 106.56 s | **105.248 s** |
| 专家线（参考上界） | 91.904 fingering / KSV | — | 91.904 s | — |
| AI 历史最好（旧 line 任务） | 退化 2-sample 参考 | — | 98.416 s | — |

- **det** = deterministic argmax 的一场比赛，部署/榜单使用这个成绩。
- **中位** = 一次 eval 的 5 场（1 det + 4 sampled）中位数，只作诊断。
- **单场** = sampled race 的最快一场，反映尾部能力；不要拿它当 det 成绩。

`results/` 保留了 `league1` / `league2` 的 `progress.csv`、`log.txt` 和 `config.json`。checkpoint（每个约 2.1 MB）没有放进 git；需要时从训练机导出，或作为 GitHub Release 附件发布。

## 方法

这一轮的突破不是某个奖励项，而是整套组合：

- **no-line 观测**：`KART_LINE_OBS=0`，152 维观测中 87..151 的 65 维参考线输入恒 0。旧线（134.304）对 106 的策略太慢，是过时提示；固定观测分布也避免了换线崩溃。
- **自博弈 ghost 池**：每代用当前 policy 的 eval KSV 构建 `kart-ksv-reference-v1`，作为下一代的 dense pace 奖励参考；ghost 只改变奖励，不改变观测。
- **dense pace 奖励**：每个决策 `0.05 × 100 × (aiDelta − refDelta)` 米，整场求和等于终点时间差；不再用非单调的累计 split。
- **PPO**：lr `3e-5`、gamma `0.997`、entropy `0.003`，20 workers × 8 envs，`--repeat 2`（32 ms/决策）。
- **official 1.0 + 5 场 eval/det 判据**：全部从起点正式发车；`best.pt` 和 rollback 只看 deterministic 那场，中位数只做诊断。

完整配方、观测/动作/奖励定义和失败路线见 [docs/training.md](docs/training.md) 与 [HANDOVER_AI_TRAINING.md](HANDOVER_AI_TRAINING.md)。

> **2026-12-08 修复轮次**：修复了 `kartrl.ts` 的线观测进度 Bug、`checkpointReward` 吞掉撞墙/救援/捷径惩罚、`kartrl.ts`/`ksv-reference.ts` 的线速度 1000× 单位 Bug、`ret_var` 方差合并偏差；`league.py` 保留稳定 106.05 配方，并改进了切段续训（`--resume-last`）和可信最快 ghost。阶段 A 的混合重置实验（official 0.35/0.75）把 `episode_m=0` 从 29–77% 降到 0–2%，但圈速没有提升；其中 A1/A2 的 `pos` 实验受单位 Bug 影响无效，A3/control 的 `time` pace 结论仍成立。原始 checkpoint 仍精确 106.05，no-line 路线到顶。阶段 B 的线初始化工具和专家线命令见 [docs/106s-plateau-20261208.md](docs/106s-plateau-20261208.md)。

## 目录

```text
webclone/bench/                TypeScript 无头环境
  kartenv.ts                   游戏物理封装（2 ms 子步）
  kartrl.ts                    RL 环境：152 维观测、96 动作、奖励、official/practice
  env-server.ts                KRL1 二进制协议 env server（stdin/stdout）
  ksv-reference.ts             ghost/参考线读取与 pace 计算
  ksv.ts / ksv-info.ts         KSV 录制与元数据
  action-space.ts              动作编解码
  exceed-reward.ts             EX 时机奖励
  ...                          其余 bench 工具与测试
webclone/rl/                    Python 侧
  train.py                     PPO learner、eval、race 复现、driver
  action_space.py              13 logits / 96 动作、checkpoint 兼容
  ksv_reference.py             从 KSV 构建参考 JSON
  check_ksv_references.py      参考文件 preflight
  kart_build.py                车库/车型参数
  model_import.py              旧 checkpoint 导入
  fingering.py / fingering_sim.py   导出游戏指法
  report.py                    progress.csv 汇总
selfdrive/
  league.py                    自博弈 ghost 池主循环
  build_reference.py           eval KSV -> ghost JSON
  run_batch.py                 bootstrap -> 自参考的批处理循环
  run_phase2.py                阶段 2 历史驱动（失败路线，见 docs/training.md）
  reset_line_norm.py           重置 65 维线归一化（危险，先备份）
  village_R01-sections.json    61 段/门定义，build_reference 使用
scripts/setup_env.py           一次性环境准备
results/                       league1/league2 的训练曲线与配置
docs/                          安装、训练方法、结果分析
```

## 快速开始

需要 **Python 3.10+**、**Node.js 22+**、npm，磁盘约 **5 GB**（游戏资源 4.5 GB）。CPU 即可训练；游戏物理跑在 Node 里，GPU 只影响 PPO update，不是瓶颈。

```bash
git clone <this-repo> kartsim-ai
cd kartsim-ai
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 下载固定 commit 的游戏 client 源码、npm 包、4.5 GB 资源，并打包 env-server
python scripts/setup_env.py
```

`setup_env.py` 不会重新分发游戏资源：client 源码从 [kbl13350/KartSim](https://github.com/kbl13350/KartSim) 的固定 commit 下载并校验，资源从游戏 CDN / GitHub LFS 下载。中断后重跑会续传。只想复用另一份 checkout 的 `webclone/site/` 时加 `--skip-resources`。

### 单次训练

```bash
cd webclone/rl
python -u train.py \
  --map village_R01 --laps 2 --rules 5 \
  --workers 20 --envs 8 --pipeline 2 --repeat 2 \
  --episode-steps 4000 --official 1.0 --finish-aware \
  --kart 1636 --mode 个人 --speed-version 国服 --speed-tier 标准 \
  --lr 0.00003 --gamma 0.997 --lam 0.95 --clip 0.2 --entropy 0.003 \
  --epochs 4 --minibatch 4096 --eval-every 40 --eval-races 5 \
  --max-kl 0.03 --rollback-patience 3 --rollback-regression 0.03 \
  --torch-threads 12 --inference-threads 2 --device cpu --hours 2 \
  --checkpoint-reward --ksv-time-reward 100 --ksv-route-reward 0 \
  --low-speed-exceed-reward 10 --exceed-waste-penalty 20 \
  --name my-run
```

从零开始时先用 bootstrap 配方（见 [selfdrive/run_batch.py](selfdrive/run_batch.py)）：`--checkpoint-reward --ksv-time-reward 0 --ksv-route-reward 0`，学到完整 2 圈后再切到自参考/dense pace。

### 自博弈 league

`league.py` 需要两样初始状态：一份初始 checkpoint（本轮是 `nl-pace/best.pt`，127.904 s）和至少一只 ghost（ghost 池不能为空）。可以先用任意一次完整 2 圈的 KSV 建一只种子 ghost：

```bash
mkdir -p selfdrive/backups selfdrive/ghosts
cp /path/to/bootstrap/best.pt selfdrive/backups/league2-init.pt
# 或 export KART_LEAGUE_INIT=/abs/path/best.pt

python selfdrive/build_reference.py /abs/path/seed.ksv selfdrive/ghosts/seed.json
python selfdrive/league.py
# 停止：touch selfdrive/league.STOP 或在运行目录放 STOP 文件
# 状态：cat selfdrive/league.json
```

可调环境变量：`KART_LEAGUE_NAME`、`KART_LEAGUE_INIT`、`KART_PYTHON`、`KART_NODE_DIR`。ghost JSON 和 league 日志在 `selfdrive/`；训练曲线、eval KSV 和 checkpoint 在 `webclone/rl/runs/<name>/`（均被 `.gitignore` 忽略）。

### 复现一场成绩

```bash
cd webclone/rl
python -u train.py ... --race --init /abs/path/league1/best.pt --name race-check
```

会输出 deterministic 与 sampled 的时间；deterministic 应与训练曲线里的 det 一致。

## 训练速度参考

2026-12-07 的训练机（202）：2× Xeon Silver 4214R（24C/48T）、62 GiB、无 GPU。20 workers × 8 envs + 12 torch threads 约 **13–15k fps**（round 口径），sim 20–25%，update 44–50%，其余是动作推理/通信。12 workers / 8 threads 约 10–11k fps。GPU 不加速物理，双机实测比单机 CPU 慢约 30%。

## 已知边界

纯 self-play 已在 106 s 附近平台。handover 的结论：最后 5–8 秒需要 **expert-line fine-tune**（用 91.904 s 的专家线做观测/奖励参考），不要把时间继续砸在同样的 self-play + 时机奖励上。完整避坑清单见 [HANDOVER_AI_TRAINING.md §7](HANDOVER_AI_TRAINING.md)。

## 文档

- [docs/106s-plateau-20261208.md](docs/106s-plateau-20261208.md) — 106 s 平台问题报告：诊断、代码修复、阶段 A 实测与阶段 B 方案
- [results/20261208-stageA/](results/20261208-stageA/) — A1/A2/A3/control 的 config、progress.csv、训练日志和 106.05 s 对照 race
- [results/20261208-stageB/](results/20261208-stageB/) — 专家线 line-only / 只开线观测 / lr 1e-5 warmup 的实测（含混杂变量说明）
- [results/20261208-pace/](results/20261208-pace/) — 修复后 pos vs time、102.5 s 专家目标的对照
- [docs/bc-pretrain-plan.md](docs/bc-pretrain-plan.md) — 91.904 fingering 的 BC 预训练 + PPO 计划（含动作空间阻塞）
- [results/bc-replay-20261208/](results/bc-replay-20261208/) — 专家指法 91.904 s 回放验证：edge dispatch 成功、5 头 held 状态失败
- [results/bc-prototype-20261208/](results/bc-prototype-20261208/) — Held+Pulse + BC/DAgger 原型结果（回放 91.904 s，BC 闭环未完成）
- [docs/setup.md](docs/setup.md) — 安装、资源、常见错误
- [docs/training.md](docs/training.md) — 观测/动作/奖励/PPO/eval/league 细节
- [docs/results.md](docs/results.md) — 本轮结果、逐代曲线、平台原因
- [docs/fixes-20261208.md](docs/fixes-20261208.md) — 106 s 平台/抖动问题的代码修复与阶段 A/B 方案
- [HANDOVER_AI_TRAINING.md](HANDOVER_AI_TRAINING.md) — 2026-12-07 完整交接文档（权威）
- [docs/legacy-handover-20261207.md](docs/legacy-handover-20261207.md) — 旧版 handover

## 版权与许可

游戏 client 源码和资源包不随本仓库分发，由 `scripts/setup_env.py` 从上游下载；其版权归原权利人，只供研究和离线训练使用，不要公开传播资源包。训练代码是 KartSim 项目的一部分。

除下列例外，本仓库自有的代码以 [MIT License](LICENSE) 授权，Copyright (c) 2026 r2-lee。

- `webclone/upstream/*.patch` — 对上游 client 源码（[kbl13350/KartSim](https://github.com/kbl13350/KartSim)）的修改补丁，属上游代码的衍生作品。上游仓库没有附带 license，因此这些补丁不随本仓库重新授权，使用前请自行确认上游的授权条件。
- `webclone/evidence/result_r01.ksv` — 训练产物，不是代码，仅作结果佐证。
- 游戏 client 源码、资源包及其任何衍生内容（不随本仓库分发）。
