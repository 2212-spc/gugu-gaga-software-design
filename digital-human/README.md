# 栖光 · 海獭数字人本地部署

一个目录运行海獭前端、FastAPI 会话服务、Qwen3-8B、Qwen3-TTS 和 SenseVoice。前端已构建，日常部署无需 Node.js。默认使用本机两张 NVIDIA 显卡，运行时只开放本机回环入口。仓库包含海獭图集、A 声线合成参考音频和校验向量，模型权重需另外准备。

## 1. 准备环境

在 Linux x86_64 服务器操作。验证环境为 Ubuntu 22.04、Python 3.12、RTX 4090 24 GB 和 NVIDIA 驱动 595.71.05。依赖按 Linux x86_64 和 Python 3.12 锁定。建议预留两张空闲显卡和至少 65 GB 可用空间，下载及合并时会同时保留权重和分片。已有本地权重可直接复用。

- 需要 Bash、Git、Python 3.12（带 venv 和 pip）、curl、sha256sum、nvidia-smi，建议安装 sox、libsndfile 和系统时区数据。
- 默认隔离模式还需要 util-linux 的 unshare、iproute2 的 ip 以及创建用户和网络命名空间的权限。先在目标服务器检查 GPU、磁盘和权限。
- 安装依赖和下载模型需要在赛前完成。正式运行只访问本地资源。浏览器远程访问仍依赖到服务器的 SSH 连接。

```bash
nvidia-smi
df -h .
python3.12 --version
unshare --user --map-root-user --net ip link set lo up
git clone --branch lengyue --single-branch https://github.com/2212-spc/gugu-gaga-software-design.git
cd gugu-gaga-software-design/digital-human
cp -n .env.example .env
```

已有仓库且工作区干净时，可在仓库根目录执行 `git fetch origin lengyue`、`git switch lengyue`、`git pull --ff-only origin lengyue`，然后进入 `digital-human/`。以下服务器命令都在这个目录执行。

## 2. 选一种接入方式

`.env` 是本地 Bash 配置文件，路径可用绝对路径或相对本目录的路径，含空格时加引号。只加载自己信任的配置。修改配置前先用旧配置停止服务。若 Python 由 Conda 提供，将 `PYTHON_BIN` 改成对应 3.12 解释器的绝对路径。

### A. 一键管理全部服务（默认）

使用 `.env.example` 的默认值。脚本会启动自己的 vLLM，加载合并后的完整 Qwen3-8B 目录。GPU 0 跑对话，GPU 1 跑语音，ASR 使用 CPU。若已有权重，直接在 `.env` 修改下列路径，然后跳过下载。

```bash
LLM_MODE=managed
ISOLATE=1
LLM_DIR=models/qwen3-v1
TTS_DIR=models/qwen-base
ASR_DIR=models/asr-sensevoice
LLM_GPU=0
TTS_GPU=1
```

| 目录 | 所需内容 |
| --- | --- |
| `LLM_DIR` | 完整合并权重、config.json、tokenizer.json、tokenizer_config.json，以及单个 model.safetensors 或索引及全部分片。单独的 LoRA adapter 无法直接启动 |
| `TTS_DIR` | [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)，包括 speech_tokenizer 子目录，文件清单见 [tts.sha256](manifests/tts.sha256) |
| `ASR_DIR` | [SenseVoice 2024-07-17](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) 的 model.int8.onnx 和 tokens.txt |

### B. 复用队友已经启动的本机模型

模型服务和本应用需要处于同一个可访问回环地址的网络环境。请先运行 `curl -fsS http://127.0.0.1:8001/v1/models`，将对应的模型 ID 写入 `LLM_NAME`。已有服务需兼容 vLLM 的流式 `POST /v1/chat/completions` 和 Qwen3 的关闭思考参数，支持无需密钥的本机调用。普通批量推理脚本无法直接接入。

```bash
LLM_MODE=existing
ISOLATE=0
LLM_PORT=8001
LLM_NAME=qiguang
TTS_GPU=1
```

该模式只管理 API 和语音服务，不会启动或停止队友的模型。应用使用固定的 127.0.0.1 地址，不接受云端模型 URL。独立命名空间看不到宿主机已有服务，所以此模式需要显式关闭应用自建的网络命名空间。比赛使用时请在已隔离的同一主机或容器内运行所有服务，核对已有模型也完全在本地推理。只剩一张显卡时可把 `TTS_GPU` 改为实际序号，注意预留显存。

## 3. 首次安装和模型准备

```bash
bash install.sh
```

安装器在项目内安装 uv，创建独立的 `.venv-api`、`.venv-voice` 和 `.venv-model`，复用模式跳过模型环境。三个环境分别锁定依赖，避免 vLLM 的 Transformers 4 与语音的 Transformers 5 冲突。已有匹配环境可在 `.env` 中分别指定 `API_PYTHON`、`VOICE_PYTHON`、`LLM_PYTHON` 的可执行路径并跳过安装。安装阶段若需要镜像，分别设置 `PIP_INDEX_URL` 和 `UV_DEFAULT_INDEX`。已安装 uv 时可指定 `UV_BIN`。

**已经配置好三套本地模型时，跳过这一段下载命令。** 没有权重时，使用默认空目录，在联网准备阶段执行下面一条命令。

```bash
bash download-models.sh
```

- 默认下载语音和识别模型。在 managed 模式中，还会从团队 [model-v1 Release](https://github.com/2212-spc/gugu-gaga-software-design/releases/tag/model-v1) 下载 9 个分片，使用仓库自带的 `../participant/model/` 元数据，在 `LLM_DIR` 合并出 5 个权重文件。只读取元数据，不执行原推理程序。
- 只缺语音和识别模型时执行 `bash download-models.sh voice`。只缺团队 v1 时执行 `bash download-models.sh llm`。自行训练的模型不要使用团队 v1 的下载目录。
- 脚本校验 SHA-256，已通过的文件会跳过。中断可重跑，现有正式文件校验失败会停止。若源不支持续传或临时文件损坏，确认路径后移走对应 `.part` 再试。合并并校验完毕后可另行归档 `LLM_DIR/parts/` 节省空间。
- 可用 `HF_ENDPOINT` 指定可访问的 Hugging Face 镜像根地址。也可用 `TTS_SOURCE`、`ASR_SOURCE`、`V1_SOURCE` 指定直接包含相应文件的 HTTPS 目录。保留校验清单。部署时只拷贝模型目录，不要跨机器搬运 Python 虚拟环境。

## 4. 启动、访问与停止

```bash
bash start.sh check
bash start.sh
bash start.sh verify
```

启动命令自动预检、后台运行并等待健康检查，默认最多等 300 秒。重复执行不会重复加载本目录已有的模型。正常状态下 `llm`、`tts`、`asr`、`expressive` 均为 true。默认隔离模式还需 `isolated=true`。同机打开 [栖光](http://127.0.0.1:18644/)。在个人电脑访问远程服务器时，另开一个终端建立转发并保持连接，将最后的主机名替换为自己的 SSH 别名。

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:18644:127.0.0.1:18644 YOUR_SSH_ALIAS
```

| 命令 | 行为 |
| --- | --- |
| `bash start.sh status` | 查看进程、GPU、隔离和四项服务状态 |
| `bash start.sh probe` | 临时验证 API 和 ASR 加载，不启动模型与语音权重，结束后自行退出 |
| `bash start.sh test` | 在已启动的实例上跑合成测试会话，覆盖安全、记忆、日程、情绪、真实语音合成、识别回传、打断与静音。会占用推理资源 |
| `bash start.sh stop` | 停止当前目录的监护进程及其子服务，保留模型和用户数据 |
| `bash start.sh stop && bash start.sh` | 重启服务，当前会话会断开 |

端口默认值为网页 18644、模型 8001、语音 18645。端口冲突时修改 `WEB_PORT`、`LLM_PORT`、`VOICE_PORT`，保持三者不同。更改远端网页端口后，同步调整转发命令右侧的远端端口。请不要把服务直接暴露到公网。

## 5. 验收与排错

1. 打开网页，观察眨眼、呼吸和视线跟随。点击星星灯，确认海獭动作和灯光正常。
2. 依次发送“今天有点不开心。”和“小海獭，你好贴心啊。”，检查朗读音色、句尾和口型。点击顶部通话按钮，授权麦克风，实际说话并在回复中打断。自动测试使用合成音频，真实设备的回声和麦克风授权需单独确认。
3. 使用临时浏览器配置测试记忆。开启生活记忆，先后输入“我后天考离散数学”和“大后天考操作系统”，刷新查看日程，再用记忆簿删除测试数据。四层架构会显示个人信息和召回摘录，演示时避免使用真实用户的会话。
4. 断开对外网络后保留本机回环和必要的 SSH 通道，重启并执行 `bash start.sh verify`、`bash start.sh test`，确认无需联网加载资源。

| 现象 | 检查方法 |
| --- | --- |
| 启动失败或超时 | 先执行 `bash start.sh status`，查看 `logs/watch.log`、`logs/api.log`、`logs/model.log`、`logs/voice.log`。排错前可先停止服务，防止监护进程持续重试 |
| unshare 报 Operation not permitted | 使用允许用户和网络命名空间的环境。若已由宿主机提供网络隔离，可显式设置 `ISOLATE=0`，自行确认外网已隔离 |
| 显存不足 | 用 `nvidia-smi` 检查空闲显存和 GPU 序号。优先复用本机已有模型，或调节 `GPU_UTIL`（默认 0.83）。`CPU_OFFLOAD_GB` 默认 0，非零会增加延迟，可能导致限时测试失败 |
| 页面一直重连 | 检查 SSH 转发、`WEB_PORT`、浏览器地址与 `/health`。只运行静态文件服务无法聊天 |
| 只有文字没有声音 | 看 `tts` 和 `expressive`，检查 Base 模型目录、speech_tokenizer、语音显卡、浏览器朗读开关和音量。语音校验失败会保留文字 |
| 识别异常 | 检查 `ASR_DIR`、麦克风权限和输入设备。浏览器请使用 127.0.0.1、localhost 或可信的 HTTPS 来源 |

## 6. 项目结构与隐私

- `companion/api.py` 提供同源 `/ws`、`/health`、`/api/diagnostics` 和静态文件。模型以流式文本返回，浏览器按音频播放时间驱动口型。文字和语音分别处理。
- `companion/voice.py` 使用 A 声线参考音频 `otter-context.wav` 和 `calibration.npz`，按短句验证声线，发送 PCM 前允许重试。`asr.py` 负责本地识别。
- `emotion.py`、`insight.py`、`presence.py` 和 `care.py` 负责表情、策略、安全与情绪延续。安全识别是独立的本地规则，有误判和漏判可能。它不提供诊断或代为联系救援。
- `memory.py` 和 `keepsakes.py` 管理经用户开启的记忆和日程。数据库位于 `companion/private/profiles.sqlite3`，浏览器本地标识用于恢复记忆。不要发布数据库、日志、密钥、录音或 `.env`。
- [前端开发与静态预览](FRONTEND.md) 说明角色重建、前端测试和通信事件。
