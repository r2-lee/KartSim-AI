# 环境安装（standalone）

本仓库只包含训练代码。运行训练还需要两样不随仓库分发的东西：

1. **游戏 client 源码**：从 [kbl13350/KartSim](https://github.com/kbl13350/KartSim) 的固定 commit `6e76edd579ae7004d7cdaef8eb918183f0e1cb53` 下载（约 250 MB 压缩包，只取 `client/`），逐个文件校验后放进 `webclone/KartSim-src/client`。
2. **游戏资源镜像**：约 4.5 GB，放在 `webclone/site/`。来源是游戏官网 CDN（`kartweb.app`）和 GitHub LFS，哪个快用哪个，每个包校验 sha256。

`scripts/setup_env.py` 把这些步骤串起来，并且可以反复运行：已完成的步骤跳过，中断的下载续传。

## 前置条件

| 项目 | 要求 |
|---|---|
| Python | 3.10+（202 上用 3.12.3） |
| Python 包 | `numpy>=1.26`、`torch>=2.2`（CPU wheel 即可） |
| Node.js | 22+（202 上用 24） |
| npm | 随 Node.js 安装 |
| 磁盘 | 约 5 GB（client + node_modules + 4.5 GB 资源 + checkpoint） |
| 内存 | 16 GB 以上；202 是 62 GiB |
| CPU | 越多越好。20 workers × 8 envs 在 24C/48T 上约 13–15k fps |
| GPU | 可选。物理在 Node 里跑，GPU 只加速 PPO update |

## 步骤

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/setup_env.py
```

`setup_env.py` 依次做：

1. 检查 Python / Node / npm / numpy / torch。
2. 下载并校验 client 源码；如果本仓库就放在一份 KartSim checkout 的 `kart-train-ai/` 之类的位置，会直接复制相邻的 `client/`。
3. 应用 `webclone/upstream/*.patch`（训练需要的物理/时序改动）。
4. 在 `webclone/KartSim-src/client` 里 `npm ci`（有 lock）或 `npm install`。
5. 把 `esbuild-bench.mjs`、`practiceV1-param.xml`、`result_r01.ksv` 复制到 client 目录。
6. 用 `webclone/mirror.py` 抓网页资源和二进制，用 `webclone/fetch_packs.py` 抓资源包。
7. 用 `train.prepare("village_R01")` 打包 `env-server.mjs`、`ksv-info.mjs` 等 bundle，并解出赛道的 `.1s` 文件。

只检查、不下载：

```bash
python scripts/setup_env.py --check
```

### 复用已有的资源 / client

如果这台机器或另一份 checkout 已经有 `webclone/site/` 和 `webclone/KartSim-src/`：

```bash
# 直接软链/复制过来（Windows 用 mklink /J）
ln -s /path/to/kart-train/webclone/site webclone/site
ln -s /path/to/kart-train/webclone/KartSim-src webclone/KartSim-src

# 跳过 4.5 GB 下载，仍然执行卡包构建
python scripts/setup_env.py --skip-resources
```

`--skip-resources` 只跳过资源包下载；client、npm 和 env-server 构建仍会检查。

## 安装后验证

```bash
# env-server bundle 应该存在
ls -lh webclone/KartSim-src/client/env-server.mjs

# 训练代码能 import、观测维度正确
cd webclone/rl
python train.py --help
```

第一次训练会自动用 `train.prepare()` 解出 `village_R01-track.1s` 和 `village_R01-track.json`（如果 setup 已经做过就跳过）。看到 `KRL1` 握手和 152 维观测说明环境正常。

## 常见问题

| 现象 | 处理 |
|---|---|
| `Node.js too old` | 装 Node 22+ LTS，重新开终端 |
| `npm: command not found` | npm 随 Node 安装；Windows 装完要重开终端 |
| client 下载失败 | 脚本会依次试 GitHub 和 `gh-proxy.com` / `ghproxy.net` / `ghfast.top`；网络恢复后重跑会续传 |
| 资源包下载失败 | 重跑 `python scripts/setup_env.py`；已下好的包会跳过。也可以单独 `python webclone/fetch_packs.py` |
| `env-server.mjs` 构建失败 | 进 `webclone/KartSim-src/client`，手动 `node esbuild-bench.mjs env-server.ts env-server.mjs` 看完整报错；多数是 npm 包没装全或 client 源码版本不对 |
| `observation version differs` | `env-server.mjs` 是旧 bundle；删掉它和 `webclone/KartSim-src/client/*.mjs` 后重跑 setup |
| `cannot find KSV reference` | `--ksv-reference` 用**绝对路径**；相对路径只会去 `farm/` 找，这个精简仓库没有 farm |
| 训练启动后马上退出 | 看 `runs/<name>/` 或终端里的 env-server 报错；常见是资源不全、赛道未解包、kart 参数没有导出 |
| Windows 路径很长 | 把仓库放在较短路径（如 `C:\kartsim-ai`） |

## 这个精简版没有的东西

- 训练面板（`webclone/rl/panel.py`）、外部 worker 农场（`webclone/farm/`）、离线游戏页面、AI 司机。
- 预训练 checkpoint、ghost 池、KSV 参考文件。`selfdrive/league.py` 需要你提供初始 checkpoint（`KART_LEAGUE_INIT`），ghost 会由训练过程自己生成。
- 游戏前端 `KartSim-src` 和 `site/` 资源。它们按上面的流程下载，不进入 git。
