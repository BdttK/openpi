# pi05_piper 双臂 Piper 真机推理操作指南

用微调后的 `pi05_piper`（π₀.₅）策略做 CobotMagic 双臂 Piper 的真机推理。远程推理架构：
**GPU 服务器跑模型，Piper 主机只负责「采相机 + 读状态 + 发动作」**，两者靠 WebSocket 通信。

```
台式机 = Piper 主机（部署侧）                服务器 = GPU 推理机（模型侧）
─────────────────────────────            ─────────────────────────────
3×RealSense + 2×Piper 双臂                 openpi fork（BdttK/openpi）
  │ 观测（3 相机 + 32 维 state）           ──► serve_policy.py :8000
  │ ─────────── WebSocket ────────────────► 推理
  │ 动作（14 维：左6关节+左夹爪+右6关节+右夹爪） ◄──
  ▼ rollout_openpi.py 抽关节+夹爪 → 驱动 Piper
```

**分工一句话**：台式机**不需要**模型权重；服务器**不需要**相机和机器人硬件。

> **π₀.₅ 与 FastWAM 是两套独立服务**，只是共用同一台 Piper 主机和同一套观测/动作约定：
> - `:8000` = openpi / `pi05_piper`（14 维动作，本文第一~四节）
> - `:8001` = FastWAM 原生 serve（32 维动作，见「二·五」节）
>
> 两端权重、conda/uv 环境、依赖互不相干：openpi 用 `openpi/.venv`（Python 3.11），
> FastWAM 用独立 conda env `fastwam`（Python 3.10）。**不要把两者装进同一个环境。**

---

## 一、π₀.₅ 服务器要下载的东西（就 2 样）

> 本节只针对 π₀.₅ / openpi。FastWAM 的权重、底座和环境见「二·五」节，两者互不依赖。

### ① π₀.₅ 微调权重（step400，唯一的大文件，约 12.4 GB）

> 仓库：`Bdttk/cobotmagic-items-handover-pi05-20261120`（私有），revision 固定为：
> `aa5620a7cbb8c42d1163057ff57dc716aab2e826`
> 内容 = `params/`（完整 3.35B 参数，bf16）+ `assets/RoboSynChallenge/cobotmagic_Real_items_handover_train/norm_stats.json`

**方式 A —— 新服务器能挂共享 EFS（最快）**，直接拷训练机上的：

```bash
mkdir -p <openpi_repo>/checkpoints/pi05_cobotmagic
cp -r <共享EFS>/checkpoints/openpi/pi05_piper/cobotmagic-20261120/400 \
      <openpi_repo>/checkpoints/pi05_cobotmagic/400
```

**方式 B —— 挂不了 EFS，从私有 HF 下载**（需要 HF token）：

```bash
export HF_TOKEN=<你的token>
hf download Bdttk/cobotmagic-items-handover-pi05-20261120 \
  --revision aa5620a7cbb8c42d1163057ff57dc716aab2e826 \
  --local-dir <openpi_repo>/checkpoints/pi05_cobotmagic/400 \
  --token "$HF_TOKEN"
# 旧版 huggingface_hub 的等价命令是 `huggingface-cli download ...`
```

下载完的目录结构必须是这样（推理时 openpi 会去读 `assets/.../norm_stats.json`）：

```text
<openpi_repo>/checkpoints/pi05_cobotmagic/400/
├── params/          # 权重
└── assets/RoboSynChallenge/cobotmagic_Real_items_handover_train/norm_stats.json
```

### ② PaliGemma 分词器（小文件，自动下载）

第一次 serve 时会从 `gs://big_vision/paligemma_tokenizer.model` **匿名自动下载**（几 MB，缓存到 `~/.cache/openpi/`）。所以**服务器要有外网 + 能访问 GCS**。如果服务器访问不了 GCS，把该文件先拷进缓存目录即可。

### ❌ 明确不需要的

| 不要 | 原因 |
|---|---|
| `pi05_base`（`gs://openpi-assets/checkpoints/pi05_base/params`） | 只用于训练初始化，step400 已含全部参数 |
| 数据集 `RoboSynChallenge/cobotmagic_Real_items_handover*` | 只用于训练/验证，推理只要 norm_stats |
| `train_state/` 优化器状态 | 部署包本来就不含 |

---

## 二、π₀.₅ 服务器要跑的命令

```bash
cd <openpi_repo>

# 1) 装环境（首次；fork 自带 uv.lock）
uv sync

# 2) 启动 π₀.₅ 策略服务器（端口 8000）
uv run --no-dev scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_piper \
  --policy.dir=<openpi_repo>/checkpoints/pi05_cobotmagic/400
```

- `policy:checkpoint` 这个前缀别漏（tyro 联合类型分派用）。
- `--port` 等顶层参数必须写在 `policy:checkpoint` **前面**（tyro 按位置分派）；写成
  `serve_policy.py policy:checkpoint ... --port 8000` 会报 `Unrecognized options`。
- `--policy.config=pi05_piper` 必须用本 fork 的配置（官方 Physical-Intelligence/openpi 没有）。
- 看到 `Loading model...` / `Connection from ... opened` 说明起来了；健康检查 `curl http://<服务器IP>:8000/healthz` 应返回 `OK`。
- **显存**：π₀.₅ 推理 >8GB，一张 RTX 4090/24GB 足够；模型自动 bf16。
- **防火墙**：确保 Piper 主机能连到服务器 `8000` 端口。

---

## 二·五、FastWAM 服务器（独立服务，端口 8001）

FastWAM 与 π₀.₅ 是**两个模型、两个仓库、两个环境**，只是共用同一台 Piper 主机。
FastWAM 侧跑原生（native）`.pt` checkpoint，走 `fastwam_serve.py`，动作是**32 维**。

> 模型侧必须用 **`BdttK/FastWAM`** fork（含 `scripts/fastwam_serve.py` 和 `configs/task/cobotmagic.yaml`）。
> FastWAM-RL 仓库里自带的 `FastWAM/` 是旧副本，**没有** `fastwam_serve.py`，不要拿来起服务。

### ① 部署权重（私有 HF，约 11.2 GB）

> 仓库：`Bdttk/cobotmagic-items-handover-fastwam-20261120`（私有），revision 固定为：
> `902cfce9a72a56c24f7086912c6defb458f4ca8c`
> 内容：`model.pt`（step400 最佳验证权重）、`dataset_stats.json`（训练集归一化统计）、
> `config.yaml`、`validation_history.jsonl`

```bash
export HF_TOKEN=<你的token>
hf download Bdttk/cobotmagic-items-handover-fastwam-20261120 \
  --revision 902cfce9a72a56c24f7086912c6defb458f4ca8c \
  --local-dir <FastWAM_repo>/checkpoints/fastwam_cobotmagic_20261120
# 旧版 huggingface_hub 的等价命令是 `huggingface-cli download ...`
```

下载后应包含（SHA256 见 `FastWAM-RL/new-server-result/5/fastwam_upload_manifest.json`）：

```text
<FastWAM_repo>/checkpoints/fastwam_cobotmagic_20261120/
├── model.pt                 # 12,042,034,673 bytes
├── dataset_stats.json
├── config.yaml
└── validation_history.jsonl
```

> ⚠️ **不要**把公开仓库 `yuanty/fastwam` 的三个 release 权重（LIBERO / RoboTwin benchmark，
> 共 ~33.6 GB）当成 CobotMagic 部署权重。那三个只用于 benchmark 评测；CobotMagic 真机推理
> 用的是上面这个私有微调包。`robotwin_uncond_3cam_384.pt` 仅是该次微调的**起点**。

### ② 底座 Wan2.2 + ActionDiT backbone（约 32 GB）

`fastwam_serve.py` 初始化模型时需要 Wan2.2-TI2V-5B 的 text encoder / VAE，以及预生成的
ActionDiT backbone：

```bash
cd <FastWAM_repo>
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"   # 默认 ./checkpoints

# 默认从 ModelScope 下载 Wan2.2-TI2V-5B；访问 HF 更顺时可加：
# export DIFFSYNTH_DOWNLOAD_SOURCE=huggingface
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

### ③ 独立环境（不要和 openpi 共用）

```bash
# conda >= 26 的 defaults channel 需要接受 Anaconda ToS；用 conda-forge 可绕开
conda create -n fastwam -c conda-forge python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e <FastWAM_repo>
pip install msgpack-numpy "websockets==16.1.1"   # serve 端依赖，pyproject 未声明
python -c "import torch, fastwam; print(torch.__version__, torch.cuda.is_available())"
```

隔离关系：

| 服务 | 环境 | Python | 关键栈 |
|---|---|---|---|
| openpi / π₀.₅ | `<openpi_repo>/.venv`（uv 管理） | 3.11 | JAX CUDA12 |
| FastWAM | conda env `fastwam` | 3.10 | PyTorch 2.7.1+cu128 |

### ④ 启动 FastWAM 服务

```bash
cd <FastWAM_repo>
conda activate fastwam
python scripts/fastwam_serve.py \
  --ckpt  checkpoints/fastwam_cobotmagic_20261120/model.pt \
  --stats checkpoints/fastwam_cobotmagic_20261120/dataset_stats.json \
  --task cobotmagic \
  --port 8001
```

- `--stats` 必须是**这次 CobotMagic 微调**的 `dataset_stats.json`，不是 robotwin 那份。
- 3 路相机在 serve 内拼成 `[384,320]` 网格（上 `cam_high`，下左右腕），客户端仍按三路发。
- 该服务是 msgpack WebSocket，没有 `/healthz`；用台式机 `rollout_fastwam.py --dry-run` 验证。
- 显存：5B 模型 bf16，单张 A800/A100/4090 均可；与 π₀.₅ 服务建议分卡。

---

## 三、台式机（Piper 主机）要准备的东西

台式机不需要权重，但需要 `deployment/` 这套硬件客户端。它位于 **FastWAM-RL 仓库**（不在本 openpi 仓库）：

```text
FastWAM-RL/deployment/
├── rollout_openpi.py      # π₀.₅ 客户端（连 :8000，14 维动作，主命令）
├── rollout_fastwam.py     # FastWAM 客户端（连 :8001，32 维动作）
├── action_space.py        # 14/32 维动作·状态布局
├── robots/cobotmagic_piper.py   # Piper 双臂 driver（piper_sdk V3）
├── cameras/camera_group.py      # 3 路相机采集（mock/opencv/realsense）
├── configs/cobotmagic_real.yaml # 工位配置（改这里的值）
├── DEPLOYMENT.md          # openpi vs FastWAM 协议/维度对照
└── third_party/           # vendored piper_sdk 等
```

台式机依赖按用哪个服务装：

```bash
# ① π₀.₅ 客户端：openpi-client（轻量，只含 websocket + 图片处理）
pip install -e <openpi_repo>/packages/openpi-client
# 若台式机没有 openpi 仓库，把 packages/openpi-client 整个目录拷过去再装

# ①' FastWAM 客户端：msgpack 协议（不需要 openpi-client）
pip install msgpack msgpack-numpy "websockets==16.1.1"

# ② Piper SDK + CAN（两种客户端共用）
pip install piper_sdk
pip install python-can

# ③ 相机（按 backend 二选一）
pip install pyrealsense2     # realsense 后端
# 或
pip install opencv-python    # opencv 后端
```

改配置 `configs/cobotmagic_real.yaml`（都是「值」不是「代码」）：

- `robot.left/right.can_port`、`can_id` → 两臂 CAN 口
- `robot.gripper_open_mm`、`gripper_invert` → 夹爪行程/方向
- `robot.move_spd_rate_ctrl` → **首跑设 20 慢速**
- `cameras.backend`（mock → realsense/opencv）、`device_ids`（相机序列号）
- `cameras.keys` 顺序保持 `["cam_high","cam_left_wrist","cam_right_wrist"]` 别动（要和训练一致）

CAN 先激活：

```bash
piper-can find
piper-can activate can0 1000000
```

---

## 四、台式机要跑的命令

**① 先无真机冒烟（不碰机器人/相机，输入输出都是 zeros）**

```bash
cd <FastWAM-RL_repo>
python deployment/rollout_openpi.py --host <服务器IP> --dry-run
```

看到打印 `dry-run action: lj=... rg=...` 说明链路通（台式机 → 服务器推理 → 回动作）。

**② 真机**（先把 config 改好、急停装好、`move_spd_rate_ctrl` 调到 20）

```bash
python deployment/rollout_openpi.py \
  --host <服务器IP> \
  --config deployment/configs/cobotmagic_real.yaml \
  --episodes 1 --steps 300 --control-hz 10 --exec-horizon 8
```

关键参数默认值（`rollout_openpi.py` 里已定）：

- 动作维度 = **14**（`[左6关节, 左夹爪, 右6关节, 右夹爪]`）
- 状态 = 32 维，但 ee 位姿维度**送零**（策略会丢弃）
- 控制 10Hz（对齐数据集），每次推理执行 8 步再重新问

### FastWAM 客户端（连 :8001）

**① 无真机冒烟**

```bash
cd <FastWAM-RL_repo>
python deployment/rollout_fastwam.py --host <服务器IP> --dry-run
```

**② 真机**

```bash
python deployment/rollout_fastwam.py \
  --host <服务器IP> \
  --config deployment/configs/cobotmagic_real.yaml
```

- 动作 = **32 维**（完整数据集维度，客户端 `action_space.extract_joint_command()` 抽 6 关节+夹爪）
- 状态 = 32 维，且 **ee 位姿必须是真实 FK**（与 π₀.₅ 的“送零”不同）
- FastWAM 策略内部自己做 chunking：客户端每控制步调一次 `select_action`，每 episode 先 `reset`

---

## 五、上真机前必查

1. **关节绝对 vs 增量**：先发一帧固定观测，打印动作和当前关节对比。
2. 夹爪 0..1（mm/100）、关节弧度，与数据集一致。
3. 控制频率对齐数据集 10Hz（`--control-hz 10`）。
4. 相机顺序、分辨率保持一致：
   - π₀.₅：`rollout_openpi.py` 自动 resize 到 224；
   - FastWAM：客户端发原图，`fastwam_serve.py` 内部缩放并拼成 `[384,320]` 网格（上高视角 + 下左右腕）。
5. **FastWAM 的 ee `rot6d` 约定**必须和数据集转换脚本 `convert_piper_hdf5_to_lerobot.py` 一致
   （`deployment/robots/cobotmagic_piper.py` 里仍标着 TODO）。
6. FastWAM 的 `--stats` 必须用**本次 CobotMagic 训练 run** 的 `dataset_stats.json`，不能用 robotwin 的。
7. 两个服务建议分卡运行（π₀.₅ 与 FastWAM 各占一张 GPU），不要同时挤一张卡。

---

## 附：已验证的 π₀.₅ 服务命令（对话记录）

me:

一、服务器（这台，10.30.40.5）

  启动 π₀.₅ 服务（前台，推荐先这样看日志）
  cd /root/gk/openpi
  CUDA_VISIBLE_DEVICES=6 uv run --no-dev scripts/serve_policy.py \
    --port 8001 \
    policy:checkpoint \
    --policy.config=pi05_piper \
    --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/20000

  ▎ --port 必须在 policy:checkpoint 前面，否则 tyro 报 Unrecognized
  ▎ options。

  后台启动（关终端也不停）

  cd /root/gk/openpi
  CUDA_VISIBLE_DEVICES=2 nohup uv run --no-dev scripts/serve_policy.py
  \
    --port 8000 \
    policy:checkpoint \
    --policy.config=pi05_piper \
    --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/400 \
    > /root/gk/ops/serve_pi05.log 2>&1 &

  或者用封装脚本：

  CUDA_VISIBLE_DEVICES=2 PORT=8000 bash /root/gk/ops/serve_pi05.sh

  检查 / 停止

  # 健康检查（本机）
  curl http://127.0.0.1:8000/healthz
  # 健康检查（台式机访问）
  curl http://10.30.40.5:8000/healthz

  # 看日志
  tail -f /root/gk/ops/serve_pi05.log

  # 停止
  pkill -f "serve_policy.py --port 8000"

  本机推理自测（服务起来后）：

  cd /root/gk/openpi && uv run --no-dev python
  /root/gk/ops/smoke_client.py

  ---

  二、Piper 台式机（部署侧）

  先在台式机装好客户端依赖（只需一次）：

  pip install -e <openpi_repo>/packages/openpi-client
  pip install piper_sdk python-can
  pip install pyrealsense2        # 或 opencv-python

  CAN 激活 + 配置检查（move_spd_rate_ctrl 首跑设 20、急停装好）：

  piper-can find
  piper-can activate can0 1000000
  # 改 deployment/configs/cobotmagic_real.yaml：CAN 
  口、can_id、夹爪行程、相机序列号

  ① dry-run（不碰机器人/相机）

  cd <FastWAM-RL_repo>
  python deployment/rollout_openpi.py --host 10.30.40.5 --dry-run

  看到 dry-run action: lj=... rg=... 说明台式机 → 服务器推理 →
  回动作链路通。

  ② 真机

  python deployment/rollout_openpi.py \
    --host 127.0.0.1 \
    --config deployment/configs/cobotmagic_real.yaml \
    --wait-enter --episodes 1 --steps 0


ssh -p 10500 -N -L 8000:127.0.0.1:8000 -o ServerAliveInterval=15 root@js4.blockelite.cn 
  ---
---

## 我常用的启动命令（复制即用）

现有 π₀.₅ ckpt 共 4 个（`checkpoints/` 下；两个 exp8 是指向 `/data/gk_ckpts/openpi/` 的软链）：

| ckpt 目录 | 任务 | 步数 | 备注 |
|---|---|---|---|
| `checkpoints/pi05_cobotmagic/400` | **单任务** items_handover（exp5） | **400** | val 0.01454，目前部署在用的那个 |
| `checkpoints/pi05_cobotmagic/20000` | **单任务** items_handover（exp6） | **20k** | EMA，val 0.03477（不是 best；exp6 best 是 step500） |
| `checkpoints/cobotmagic-multitask-pi05-exp8-step10000` | **多任务**（11 个任务，exp8） | **10k** | EMA，val 0.01959（49,065 帧口径） |
| `checkpoints/cobotmagic-multitask-pi05-exp8-step20000` | **多任务**（11 个任务，exp8） | **20k** | EMA，val 0.03089 |

> 每个 ckpt 的 `assets/.../norm_stats.json` 必须与权重配对使用：单任务是 items_handover 的 stats，
> exp8 是 11 任务合并的 stats，不能互换。

### ① 单任务 400（exp5，当前在用）

```bash
cd /root/gk/openpi
CUDA_VISIBLE_DEVICES=2 uv run --no-dev scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config=pi05_piper \
  --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/400
```

### ② 单任务 exp6 20000

```bash
cd /root/gk/openpi
CUDA_VISIBLE_DEVICES=6 uv run --no-dev scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config=pi05_piper \
  --policy.dir=/root/gk/openpi/checkpoints/pi05_cobotmagic/20000
```

### ③ 多任务 exp8 10k（11 个任务）

⚠️ exp8 的 norm_stats 目录叫 `cobotmagic_Real_multitask_train`，而 `pi05_piper` 配置按 `repo_id`
（`cobotmagic_Real_items_handover_train`）去查。先补软链再启动（幂等；**重新下载权重后必须重跑**）：

```bash
ln -sfn cobotmagic_Real_multitask_train \
  /root/gk/openpi/checkpoints/cobotmagic-multitask-pi05-exp8-step10000/assets/RoboSynChallenge/cobotmagic_Real_items_handover_train
```

```bash
cd /root/gk/openpi
CUDA_VISIBLE_DEVICES=2 uv run --no-dev scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config=pi05_piper \
  --policy.dir=/root/gk/openpi/checkpoints/cobotmagic-multitask-pi05-exp8-step10000
```

### ④ 多任务 exp8 20k（11 个任务）

```bash
ln -sfn cobotmagic_Real_multitask_train \
  /root/gk/openpi/checkpoints/cobotmagic-multitask-pi05-exp8-step20000/assets/RoboSynChallenge/cobotmagic_Real_items_handover_train
```

```bash
cd /root/gk/openpi
CUDA_VISIBLE_DEVICES=2 uv run --no-dev scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config=pi05_piper \
  --policy.dir=/root/gk/openpi/checkpoints/cobotmagic-multitask-pi05-exp8-step20000
```

> 两个软链已在 2026-12-02 建好并验证过（`load_norm_stats` 能正常读到 `state/actions`）。
> 如果启动时报 `FileNotFoundError: Norm stats file not found at: .../cobotmagic_Real_items_handover_train/norm_stats.json`，
> 就是这条软链没建，按上面命令补上即可。软链指向的是 11 任务合并 stats，**不要**改成单任务那份。


### 通用检查 / 停止

```bash
# 健康检查
curl http://127.0.0.1:8000/healthz          # 本机
curl http://10.30.40.5:8000/healthz         # 台式机侧
# 看日志（nohup 后台启动时）
tail -f /root/gk/ops/serve_pi05.log
# 停止
pkill -f "serve_policy.py --port 8000"
```

### 台式机（π₀.₅ 客户端，连 :8000）

```bash
cd /home/agilex/gk/FastWAM-RL
python deployment/rollout_openpi.py --host 127.0.0.1 \
  --config deployment/configs/cobotmagic_real.yaml \
  --prompt "Pick up the pen, hand it over to the other arm and then place it in to the pen holder" \
  --wait-enter --episodes 1 --steps 0
```

- 单任务（400 / exp6）：`--prompt` 用上面这句（和训练一致）。
- 多任务（exp8）：换成当前任务对应的 instruction，11 条原文见 `split_manifest.json`
  或 FastWAM 文档里的同一张表（items_handover 也是这一句）。
- 不传 `--prompt` 时默认取 `config.py` 里 `pi05_piper` 的 `default_prompt`（items_handover）。
