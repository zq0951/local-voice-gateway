# Local Voice Gateway (本地优先语音交互网关)

**Local Voice Gateway** 是一个专为 AI Agent（DeepSeek Harness、Claude、Cursor、OpenClaw 等）打造的**本地优先（Local-First）、低延迟物理语音交互网关**。

它负责接管本地操作系统的麦克风与音响，完成从「环境拾音 → 自适应 VAD → 关键词唤醒 / 声纹辨识 → 极速音效反馈 → 本地离线 STT → 云端/本地插件化 TTS」的全链路调度，并通过标准 REST API 与 WebSocket 事件流将语音感知与发声能力暴露给外部 Agent。

> 💡 **架构定位：本地感知 + 推荐云端 TTS（可配纯本地）**
> - **感知与识别全程本地离线**：拾音、自适应 VAD、唤醒词（OpenWakeWord）、CAM++ 声纹识别、FunASR/SenseVoice STT 均在本机离线完成，原始麦克风音频默认不出本机；
> - **发声（TTS）默认推荐云端**：轻量本地 CPU 合成模型在自然度、情感表现与延迟上仍明显弱于云端大模型 TTS，日常交互**推荐优先配置合适的云端 TTS**（如 `doubao3` 豆包 3.0、`deepseek` 流式 PCM，或免 Key 的 `edge` / `mimo`）以获得最佳听感；
> - **支持 100% 纯本地离线**：若处于无网环境或有严格隐私隔离要求，只需在 `.env` 中设置 `TTS_PROVIDER=moss`（并下载本地 `MOSS-TTS-Nano` 模型），即可切换为纯本地离线模式（绝不主动发起外网 TTS 请求）。

---

## 🌟 核心特性

1. **双模智能感知 (Dual-Mode Trigger)**：
   - **关键词唤醒模式 (`wake_word`)**：集成轻量级 OpenWakeWord 引擎。适合开麦打游戏、看电影、多人聚会等嘈杂环境，彻底消灭误触发。
   - **声纹被动常开模式 (`voiceprint_passive`)**：自适应 VAD 检测人声，只对已录入的主人声纹做出响应，享受无感自然的直觉对话。
   - **混合模式 (`hybrid`)**：双通道并发监听（二选一触发）：既支持说唤醒词（如“Hey Jarvis”）激活，也支持主人直接说话免唤醒直触发，兼顾全场景极速响应。
2. **CAM++ 毫秒级声纹识别**：
   - 基于达摩院 CAM++ ONNX 模型与 Kaldi Fbank 特征提取，支持多用户声纹特征聚类与动态门限。
   - 识别结果自动附带 `[说话人:xxx]` 标签，可直接作为 Prompt 注入给大模型。
3. **极速感官反馈机制 (`ding.pcm`)**：
   - 在人声截断且身份确认的瞬间，内存直写双声道平滑包络线提示音到声卡缓冲区，大幅消灭大模型首字生成前的“等待焦虑感”。
4. **本地离线感知 + 插件化云端/本地 TTS (免 Docker 原生跨平台)**：
   - 语音识别原生支持本地 SenseVoiceSmall (FunASR) 进程内直接推理，彻底摆脱 Docker 依赖与网络端口开销，Windows / macOS / Linux 均可通过 Python 一键拉起；
   - 同时向下兼容 WebSocket 远程识别（支持将 ASR 跑在独立 Docker 或远端 GPU 算力机上）；
   - **6 后端插件化语音合成 (`core/tts_providers/`)**：**推荐在 `.env` 中使用 `TTS_PROVIDER=auto`（或指定云端后端）启用 `doubao3` / `deepseek` / `mimo` / `doubao` / 免 Key `edge`** 以获得最佳效果与流式低延迟，云端为主时本地 MOSS 自动**懒加载**不占内存；同时也支持设为 `TTS_PROVIDER=moss` 锁定纯本地离线 `MOSS-TTS-Nano`（零费用/绝不外连）或作为断网兜底；
   - **原子磁盘 WAV 缓存 (`models/tts_cache/`)**：按 `sha1(text + provider + flavor)` 落盘（Key 绝不进键），`.part` 临时文件 + RIFF 头完整性校验 + Windows 占用重试原子换名，默认上限 `50MB / 300 条` LRU 淘汰；
   - **Markdown 清洗 + 按句滴灌 + 流式无缝续播**：代码块自动替换为「代码略」、剔除图片/链接 URL/块级公式，算术运算符仅在数字算式上下文口语化（避免英文连字符与路径被念成「减/除」），长回复按句末标点与 80 字上限切句入队；支持 `doubao3` / `deepseek` 原生 24 kHz PCM 真·流式边收边播。
   - **跨平台输入锁定与前端预处理**：Windows 支持通过 `CAPTURE_DEVICE_KEYWORD` 按 Host API 稳定性优先级（`MME > DirectSound > WASAPI`）锁定指定麦克风并自动回退默认，配合 ~85Hz 高通滤波与软限幅 AGC（`MIC_AGC_*`）及 Silero VAD 减少底噪误触与近场削波。
5. **标准接口与 Agent / MCP 原生兼容**：
   - 提供 `/v1/audio/speak` 主动播报接口、`/v1/system/mode` 动态切模接口，以及 `/v1/events` 实时事件流，可秒级包装为 MCP Server 或 DSH 插件。

---

## 🎯 适用场景与已知边界说明 (Known Scope)

- **推荐场景**：个人书房、开发者工位、独立 NAS / 迷你主机 24 小时常驻。
- **打游戏连麦 / Discord 开黑场景**：
  - 如果您将本网关运行在日常打游戏的游戏 PC 上，**请务必将 `TRIGGER_MODE` 设置为 `wake_word`（关键词唤醒模式）**；
  - 在唤醒词模式下，后台唤醒引擎仅占用 ~1% CPU 极轻量监听唤醒词。无论您在游戏中与开黑队友如何高频交流，只要未喊出唤醒词，系统 100% 保持绝对静默，绝不打扰游戏；
  - 只有在独处、不连麦的沉浸交互场景下，才建议切换至 `voiceprint_passive`（声纹被动无感常开）。
- **多人同时说话场景**：当多人在同一空间内重叠说话时，混合声学波形会导致声纹向量衰减。系统默认策略为**置信度不足时静默丢弃**，以防在混杂声音中误执行敏感操作。

---

## 🛠️ 快速开始

### 1. 一键安装与环境初始化

- **Linux / macOS**：
  ```bash
  ./install.sh
  ```
- **Windows (CMD / PowerShell / 直接双击)**：
  ```cmd
  install.bat
  ```

脚本将自动完成：
- 基础系统音频依赖（Linux 自动检测 `alsa-utils`，Windows 自动配置 `PyAudio` 跨平台音频通道）；
- 虚拟环境初始化（自动创建并隔离 `.venv`）；
- **模型自动下载向导**：若本地缺失模型，会自动引导从阿里 ModelScope 镜像源极速下载 FunASR 与 MOSS-TTS 预训练权重（无需翻墙与账号）。

> 💡 你也可以随时通过专属工具按需管理与拉取模型：
> - **`FunASR`（约 1.2GB）** 为本地离线语音识别核心，建议下载；
> - **`MOSS-TTS`（约 2.5GB）** 为**可选项**：使用云端 TTS 可直接跳过，仅在需要纯本地离线发声或断网兜底时按需下载。
> ```bash
> python utils/download_models.py --funasr   # 仅下载 FunASR 离线识别模型 (约 1.2GB，推荐)
> python utils/download_models.py --moss     # 可选：下载 MOSS-TTS 纯本地离线合成模型 (约 2.5GB)
> python utils/download_models.py --all      # 一键拉取全部模型
> ```

### 2. 配置 `.env` 选择 TTS 模式（推荐云端 / 可选纯本地）
先复制配置模板（**严禁提交 `.env` 至 Git**）：
```bash
cp .env.example .env      # Windows CMD: copy .env.example .env
```
- **模式 A（推荐 · 效果最佳）**：保留 `.env.example` 中的 `TTS_PROVIDER=auto`，按需填入 `DOUBAO_API_KEY`（豆包 3.0，首包 ~0.5s 流式）、`DEEPSEEK_API_KEY`（DeepSeek 流式）或 `MIMO_API_KEY`；不填任何 Key 也会自动走免 Key 的 `edge` 在线音色。
- **模式 B（纯本地离线）**：将 `.env` 设为 `TTS_PROVIDER=moss`，并执行 `python utils/download_models.py --moss` 下载本地模型（注：未创建 `.env` 时代码底层默认保守回落为 `moss`，防止未经配置主动联网）。

### 3. 准备声纹采样 (可选)
- 启动网关后，可在前端 WebUI 面板一键引导录入 3 句短语完成采样；
- 也可在 `models/voice_profiles/<你的名字>/` 目录下直接放入 3~5 段个人纯净朗读的 `.wav` 音频（16kHz 单声道）。

### 4. 一键启动

- **Linux / macOS**：
  ```bash
  ./start.sh
  ```
- **Windows (CMD / PowerShell / 直接双击)**：
  ```cmd
  start.bat
  ```

网关默认监听 `http://127.0.0.1:8765`（仅本机访问；LAN/远程或 Docker 场景请设 `GATEWAY_HOST=0.0.0.0`），并在控制台实时输出人声活动与事件。系统将自动根据当前操作系统（Linux ALSA vs Windows PyAudio）加载最佳声卡通道与设备防独占机制。

---

## 🐳 Docker 容器化部署

针对 Linux / NAS / 迷你主机服务器常驻场景，项目提供了一套低延迟、声卡透传的容器化方案。

### 1. 前置准备 (拉取基础模型)

由于遵循开源合规性原则，模型权重不随代码打包进 Git，容器启动时将直接挂载宿主机模型。**在首次启动容器前，请务必在宿主机拉取基础模型**：

```bash
# 至少拉取 CAM++ 声纹与唤醒词模型 (约 30MB，避免宿主机因缺失文件被 Docker 误创建为空目录)
python utils/download_models.py --campplus --wakeword

# 拉取本地离线语音识别模型（推荐）；仅在需要纯本地离线 TTS 或断网兜底时再追加 --moss
# python utils/download_models.py --funasr
# python utils/download_models.py --funasr --moss
```

### 2. 构建镜像

在项目根目录下构建针对 CPU 深度优化的语音网关镜像（已预配置国内清华镜像源与 CPU 专用轻量 PyTorch）：

```bash
docker compose build
# 或者单命令原生构建：
# docker build -t local-voice-gateway:latest .
```

### 3. 启动容器

直接在项目根目录下启动网关单容器（内置本地离线唤醒词、声纹与 STT，并支持接入云端 TTS 或纯本地 MOSS-TTS）：

```bash
docker compose up
# 或后台守护运行：
# docker compose up -d
```

### 4. 容器状态检查与日志查看

```bash
# 查看网关实时运行日志与声学事件流
docker compose logs -f voice-gateway

# 停止容器
docker compose down
```

### 5. 容器化核心配置与持久化说明

- **模型与持久化挂载 (`volumes`)**：
  - `./models/campplus.onnx` & `./models/wakeword`：宿主机模型文件直接透传进入容器，保障混合双模（Hybrid）开箱即用；
  - `./models/config`：挂载运行时配置目录，容器内通过 REST API 修改的触发模式、自动朗读及非敏感 TTS 设置在容器重启/重建后仍完整持久化；
  - `./models/tts_cache`：挂载本地 TTS 原子 WAV 缓存目录（默认上限 `50MB / 300 条` LRU），避免容器重建后重复消耗云端字符额度；
  - `./models/voice_profiles`：挂载用户生物声纹特征库，录入与采样数据在宿主机持久存储；
  - 移除了旧版全目录 `- .:/app` 挂载，彻底消除宿主机工作区对 Docker 镜像构建产物的覆盖遮蔽。
- **硬件声卡透传 (`devices: ["/dev/snd:/dev/snd"]` + `privileged: true`)**：
  使容器具备直接操作宿主机麦克风阵列与音箱声卡的物理权限，零损耗无二次重采样。
- **共享 ALSA 声卡配置 (`/etc/asound.conf:/etc/asound.conf:ro`)**：
  自动复用宿主机校准好的录音增益与播音通道（例如 USB 麦克风音响一体机），容器内无需额外调优。
- **网络直通模式 (`network_mode: "host"`)**：
  消除 Docker Bridge 虚拟网桥 NAT 开销与端口映射延迟，使前端 WebUI、宿主机 STT 与外部 Agent 能以毫秒级直连 `http://127.0.0.1:8765`。

---

## 🔊 多后端语音合成 (TTS) 配置与回退排序

由于本地轻量 CPU 模型与云端大模型在自然度、情感和延迟上存在明显差距，**日常默认推荐搭配云端 TTS 使用**（复制 `.env.example` 为 `.env`，保持 `TTS_PROVIDER=auto` 或指定云端后端，BYOK 填入对应 Key 或使用免 Key 的 `edge`；**严禁提交 `.env` 至 Git**）。

如需 **100% 纯本地离线运行**（无网环境或严格隐私隔离），只需在 `.env` 中设置 `TTS_PROVIDER=moss`（并提前下载本地 `MOSS-TTS-Nano` 模型），网关将强制仅使用本地推理，绝不主动访问外网。若未创建 `.env`，代码底层也会保守默认回落为 `moss` 避免未经配置主动外连。

| 后端 ID | 服务 / 协议 | 流式能力 | 默认音色 | 关键环境变量 | 说明 |
|---|---|---|---|---|---|
| `doubao3` | 火山豆包语音 3.0 (`voice.cn-beijing.volces.com` HTTP JSONL) | 是 (PCM) | `multi_female_tuanzi_v3_uranus_bigtts` | `DOUBAO_API_KEY`, `TTS_DOUBAO3_VOICE`, `TTS_DOUBAO3_SPEED`, `TTS_DOUBAO3_PITCH`, `TTS_DOUBAO3_FAST` | 实测首包约 `0.5s`，仅支持 3.0 音色（如 `multi_*_v3_uranus_bigtts`）；`TTS_DOUBAO3_FAST=true` 时设 `fidelity_boost=false` 优先低延迟 |
| `deepseek` | DeepSeek 官方 `/v1/tools/tts` | 是 (PCM) | `stella` | `DEEPSEEK_API_KEY`, `DEEPSEEK_TTS_BASE_URL`, `TTS_DEEPSEEK_VOICE` | 实测首包约 `1.1s`，支持 `stella`（女声）/ `tide`（男声） |
| `mimo` | 小米 `mimo-v2.5-tts` (`/v1/chat/completions`) | 否 (WAV) | `冰糖` | `MIMO_API_KEY`, `TTS_MIMO_MODEL`, `TTS_MIMO_VOICE`, `TTS_MIMO_STYLE` | 内置 8 款音色，也支持 `mimo-v2.5-tts-voicedesign` 自然语言描述造音色 |
| `doubao` | 火山豆包 2.0 (`openspeech.bytedance.com` SSE) | 否 (MP3→WAV) | `zh_female_peiqi_uranus_bigtts` | `DOUBAO_API_KEY`, `TTS_DOUBAO_RESOURCE_ID`, `TTS_DOUBAO_SPEAKER`, `TTS_DOUBAO_PITCH` | 2.0 专用；支持可选 `ffmpeg` 保时长本地变调（默认 `0` 关闭） |
| `edge` | 微软 Edge TTS (`edge-tts>=7.3.1,<8`) | 否 (MP3→WAV) | `zh-CN-XiaoyiNeural` | `TTS_EDGE_VOICE`, `TTS_RATE`, `TTS_PITCH` | 免 Key、自动读系统代理并带退避重试 |
| `moss` | 本地 CPU `MOSS-TTS-Nano` | 否 (离线) | `default` | `MOSS_MODEL_DIR`, `TTS_PRELOAD_MOSS` | 零费用、绝对隐私的最终离线兜底；主后端非 `moss` 时默认懒加载 |

- **选型建议**：
  - **最佳自然度与最低首包延迟**：优先 `doubao3`（实测首包 ~0.5s 流式）或 `deepseek`（实测首包 ~1.1s 流式）；
  - **零成本免配置体验**：`edge`（免 Key，开箱可用）或 `mimo`（限时免费，支持风格描述）；
  - **纯本地离线 / 绝对隐私**：设 `TTS_PROVIDER=moss`（零费用、不联网，需提前下载 `MOSS-TTS-Nano`）。
- **默认回退链 (`TTS_FALLBACK_ORDER`)**：`doubao3,deepseek,mimo,doubao,edge,moss`（按流式首包延迟与可用性排序：`doubao3` 最快流式 → `deepseek` 次之流式 → `mimo` 免费/风格化 → `doubao` 2.0 特色音色 → `edge` 免 Key 兜底 → `moss` 离线保底）。
- **密钥隔离原则**：所有 API Key 仅读取自环境变量或本地 `.env`；`POST /v1/tts/config` 与 `models/config/runtime_config.json` **仅保存后端名、音色、语速、升调、分句与缓存开关等非敏感字段**，绝不落盘或回显任何密钥。
- **缓存与分句**：默认开启 `TTS_CACHE_ENABLED=true`（`models/tts_cache/`，上限 `50MB / 300 条` LRU）与 `TTS_SENTENCE_SPLIT=true`（单句上限 `TTS_MAX_SENTENCE_CHARS=80`）；同一句重复播报直接命中缓存免计费秒播。

> 注意：火山豆包 `DOUBAO_API_KEY` 需在「豆包语音控制台 → API Key 管理」申请专用语音 Key（纯 UUID 格式），**不可**填火山方舟大模型的 `ark-` Key。

---

## 📡 对外接口契约 (API & Event Contract)

Local Voice Gateway 遵循开箱即用的 REST + WebSocket 标准契约。外部 Agent、前端插件（如 DeepSeek Harness UI）或第三方系统均可基于此协议进行双向集成。

### 1. 系统配置与控制 REST API

| 端点 (Endpoint) | 方法 | 请求体 (Payload) | 返回示例 (Response) | 说明 |
|---|---|---|---|---|
| `/v1/system/status` | `GET` | 无 | `{"status":"running","trigger_mode":"hybrid","audio_duplex_mode":"half","auto_speak":true,"tts_ready":true,"tts_provider":"auto","tts_voice":"","tts_available_providers":["doubao3","deepseek","mimo","doubao","edge","moss"],"tts_cache_enabled":true,"registered_speakers":["peter"],"input_device":{"index":1,"name":"...","host_api":"MME","keyword":"M1A"},"mic_config":{...}}` | 获取网关运行状态、模式、双工配置、TTS 就绪态、已注册声纹、当前锁定输入设备 (`input_device`) 与增益/AGC 配置 (`mic_config`) |
| `/v1/system/audio_devices` | `GET` | 无 | `{"status":"ok","active_input":{...},"capture_devices":[...]}` | 查询当前锁定的输入设备及系统可用录音设备列表 |
| `/v1/system/mode` | `POST` | `{"mode": "hybrid"}` | `{"status":"ok","current_mode":"hybrid"}` | 动态切换触发模式 (`wake_word` / `voiceprint_passive` / `hybrid`) |
| `/v1/system/autospeak` | `POST` | `{"enabled": true}` | `{"status":"ok","auto_speak":true}` | 动态切换回复自动朗读开关 (闭嘴开关联动) |
| `/v1/system/wakeword` | `GET` | 无 | `{"current_model":"hey_jarvis","threshold":0.5,"available_models":["hey_jarvis","alexa"]}` | 查询当前唤醒词模型及可用模型列表 |
| `/v1/system/wakeword` | `POST` | `{"model": "hey_jarvis", "threshold": 0.5}` | `{"status":"ok","current_model":"hey_jarvis"}` | 热切换唤醒词模型与置信度门限 |

### 2. 物理音频播报与反馈 REST API

| 端点 (Endpoint) | 方法 | 请求体 (Payload) | 返回示例 (Response) | 说明 |
|---|---|---|---|---|
| `/v1/audio/speak` | `POST` | `{"text": "你好，我是 Jarvis", "interrupt": true}` | `{"status":"queued","task_id":1,"interrupt":true}` | 放入 TTS 队列朗读（`interrupt=true` 抢占打断，`false` 顺序无损衔接；开启 `TTS_SENTENCE_SPLIT` 时自动按句滴灌秒响） |
| `/v1/audio/stop` | `POST` | 无 | `{"status":"ok"}` | 立即中断当前正在朗读的音频并清空队列 (闭嘴) |
| `/v1/audio/ding` | `POST` | 无 | `{"status":"ok"}` | 内存直写触发一次低延迟 `ding.pcm` 提示音 |
| `/v1/audio/transcriptions` / `/v1/audio/stt` | `POST` (`multipart/form-data`) | `file` 或 `audio` 音频文件（可选 `language`, `use_itn`, `response_format`） | `{"text":"你好","language":"zh","emotion":"NEUTRAL","event":"Speech","is_speech":true}` | 离线 SenseVoice STT 转写（兼容 OpenAI `/v1/audio/transcriptions` 与 `audio` 字段） |
| `/v1/audio/speech` / `/v1/audio/tts` | `POST` (`application/json`) | `{"input": "整段待合成文本", "voice": "可选音色", "provider": "可选后端"}`（兼容 `text` 字段） | `audio/wav` 二进制音频流 | 多后端整段单次 TTS 合成接口（复用回退链与磁盘缓存，返回标准 16-bit PCM WAV） |

### 2.5 TTS 引擎与缓存管理 REST API

| 端点 (Endpoint) | 方法 | 请求体 (Payload) | 返回示例 (Response) | 说明 |
|---|---|---|---|---|
| `/v1/tts/providers` | `GET` | 无 | `{"status":"ok","current_provider":"auto","current_voice":"","cache":{"files":1,"bytes":36524},"providers":[...]}` | 列出全部 6 个已注册 TTS 后端、可用状态、音色目录与缓存统计 |
| `/v1/tts/config` | `POST` | `{"provider":"auto","voice":"","rate":0,"pitch":0,"doubao_pitch":0,"mimo_model":"mimo-v2.5-tts","mimo_style":"","sentence_split":true,"cache_enabled":true}` | `{"status":"ok","tts_provider":"auto",...}` | 热切换 TTS 后端与非敏感参数并持久化（**严禁传入或落盘 API Key**） |
| `/v1/tts/cache/clear` | `POST` | 无 | `{"status":"ok","removed":12}` | 清空 `models/tts_cache/` 下的本地音频缓存 |

### 3. 声纹识别与向导式录入 REST API

| 端点 (Endpoint) | 方法 | 请求体 (Payload) | 返回示例 (Response) | 说明 |
|---|---|---|---|---|
| `/v1/voiceprint/profiles` | `GET` | 无 | `{"status":"ok","profiles":[{"name":"peter","sample_count":5}]}` | 列出声纹库中已录入的所有说话人信息 |
| `/v1/voiceprint/{name}` | `DELETE` | 无 | `{"status":"ok","deleted":"peter"}` | 删除指定说话人并热重载声纹特征库 |
| `/v1/voiceprint/enroll/start` | `POST` | `{"name": "peter", "steps": 5}` | `{"status":"ok","session":{"session_id":"s1","total_steps":5,...}}` | 开启多步短语引导录入会话（内置 8 句日常口语/指令引导词，默认取前 5 句），通知后台挂起麦克风占用 |
| `/v1/voiceprint/enroll/record_step` | `POST` | `{"session_id": "s1"}` | `{"status":"ok","success":true,"current_step":1,"duration_sec":5.4,...}` | 执行单步短语麦克风录制（含 `< 1.0s` 最短时长守卫与削波告警 `quality_warning`），提取特征并推进步骤 |
| `/v1/voiceprint/enroll/finish` | `POST` | `{"session_id": "s1"}` | `{"status":"ok","saved_samples":5,"backup_dir":"_backup_peter_20261227_174048"}` | 完成向导，执行离群特征剔除，重录前自动备份旧样本至 `_backup_<speaker>_<timestamp>`，持久化并热重载声纹库 |
| `/v1/voiceprint/enroll/abort` | `POST` | `{"session_id": "s1"}` | `{"status":"ok"}` | 放弃本次录入并安全释放声卡资源 |

### 4. 实时双向 WebSocket 事件流 (`/v1/events`)

客户端连接 `ws://<host>:8765/v1/events` 即可实时接收网关声学事件广播（支持多客户端并发监听）：

| 事件名称 (`event`) | 附带数据 (`data`) | 触发时机与业务含义 |
|---|---|---|
| `speech_recognized` | `{"speaker": "peter", "text": "打开客厅大灯", "emotion": "NEUTRAL"}` | 用户语音识别完成，附带说话人身份与情感标签 |
| `wake_word_detected` | `{"model": "hey_jarvis", "score": 0.85}` | 关键词唤醒命中 |
| `playback_started` / `tts_playing` | 无 | 本地音箱开始播放回复音频 |
| `playback_idle` / `playback_stopped` / `tts_idle` | 无 | 本地音箱播报结束，恢复待机或聆听态 |
| `tts_generating` | `{"text": "...", "task_id": 1}` | TTS 正在执行语音合成 |
| `tts_stopped` | 无 | 主动调用 `/v1/audio/stop` 打断并清空播报队列 |
| `tts_config_changed` | `{"provider": "auto", "voice": ""}` | TTS 后端或默认音色已热切换 |
| `mode_changed` | `{"new_mode": "wake_word"}` | 网关触发模式被修改 |
| `autospeak_changed` | `{"enabled": true}` | 自动朗读回复开关状态变更 |
| `enroll_started` / `enroll_step_recorded` / `enroll_finished` / `enroll_aborted` | 会话详细进度数据 | 声纹录入向导各阶段状态广播 |

---

## 🔌 与 DeepSeek Harness (DSH) 插件对接

网关提供了专为 DeepSeek Harness Web 客户端打造的原生扩展插件 [**`@xp1024/dsh-voice-gateway`**](https://github.com/zq0951/dsh-voice-gateway)（已发布至 [npm](https://www.npmjs.com/package/@xp1024/dsh-voice-gateway)），两者之间采用纯解耦的分布式架构：

```text
┌─────────────────────────────────────────────────────────────┐
│ 🖥️ 本地语音网关 (Python Daemon, :8765)                        │
│ 拥有声卡物理控制权: 麦克风 / 音箱 / VAD / 唤醒词 / 声纹 / STT / TTS   │
└───────────────┬───────────────────────────────▲─────────────┘
                │ REST API (模式切换/朗读/向导)      │ 
                │ WebSocket /v1/events (事件广播) │ 
                ▼                               │
┌───────────────────────────────────────────────┴─────────────┐
│ 🌐 DSH Web Client (插件: @xp1024/dsh-voice-gateway)         │
│  - 状态指示: 6 态状态机实时反馈 (idle/listening/thinking...) │
│  - 监听 speech_recognized → 注入当前活动会话 Prompt             │
│  - 监听 assistant/message → 调用 /v1/audio/speak 物理播报   │
│  - 状态权威源 (SSOT): 模式与自动朗读状态始终以网关为准              │
└─────────────────────────────────────────────────────────────┘
```

### 1. 快速安装 DSH 客户端插件

在已配置好的 DSH Profile（如 `web`）中直接通过 DSH 插件管理器从 npm 安装：

```bash
# 1. 在 DSH 工程目录执行安装
dsh plugin --profile web add @xp1024/dsh-voice-gateway

# 2. 启动 DSH Web 客户端
dsh web --no-open --port 3080
```
启动后在 DSH 对话输入栏右侧即可直接看到麦克风控制按钮与声纹录入弹窗。

### 2. 插件寻址逻辑与网络要求
- **自动寻址**：DSH 浏览器插件默认使用当前访问地址的 `window.location.hostname + ':8765'` 连接网关（如打开 `http://127.0.0.1:3080` 时自动寻找 `http://127.0.0.1:8765`）；
- **自定义配置覆盖**：
  - 用户可在插件下拉菜单直接点击「修改」网关地址并保存；
  - 也可通过浏览器控制台设置 `localStorage.setItem('dsh.voice.gateway_url', 'http://<IP>:8765')`；
- **跨机 / 远程连接**：如果 DSH 运行在云端或远端服务器，浏览器与本地网关所在设备必须能够建立网络直连（如在同局域网内，或通过 FRP / Tailscale 等反向代理暴露网关端口，同时网关配置 `GATEWAY_HOST=0.0.0.0`）。

### 3. MCP (Model Context Protocol) 扩展通道 (`mcp_server.py`)
除 REST / WS 外，网关还内置了基于 FastMCP 的标准 stdio MCP Server，可作为 DSH 工具或独立接入 Claude Desktop、Cursor 等宿主：

```bash
# 启动 MCP Server
python mcp_server.py
```

暴露的 5 个原生工具：
- `speak(text)`: 排队播报文本给用户听；
- `stop_speaking()`: 立即打断当前播报 (闭嘴)；
- `play_ding()`: 在扬声器上播放提示音；
- `set_mode(mode)`: 动态切换触发模式 (`wake_word` / `voiceprint_passive` / `hybrid`)；
- `get_status()`: 获取当前网关硬件与运行状态。

---

## 📄 开源许可证与模型版权声明 (License & Model Disclaimer)

### 1. 代码许可证 (Software License)
本项目工程代码（包括调度逻辑、网关服务、前后端契约、工具脚本等）基于 **[MIT License](LICENSE)** 开源，与 DeepSeek Harness (DSH) 插件生态保持一致。

### 2. 模型权重与二进制资产分离原则 (Model Weight Separation)
**特别说明：模型权重 ≠ 本项目代码。**
- 本 Git 仓库**严格遵守开源合规性原则，仅分发源代码、接口契约与下载管理脚本，不包含任何第三方预训练模型权重（`.onnx` / `.pt` / `.bin`）及二进制音频**；
- 运行时所需的声音模型统一通过项目提供的 `utils/download_models.py` 脚本或 `install.sh` 引导程序由用户在本地按需下载；
- 提示音 `ding.pcm` 由算法在本地按当前声卡硬件物理规格自适应合成，不作为静态二进制预先打包。

### 3. 第三方模型版权归属与许可清单 (Third-Party Models)
网关集成的各底层 AI 模型均属于其原始研发机构与作者所有。用户在下载与使用相关模型时，须严格遵守其各自的开源协议与使用规范：

| 模块类别 | 模型名称 | 研发机构 / 贡献者 | 原始开源许可证 | 官方来源 / 规范 |
|---|---|---|---|---|
| **声纹识别** | CAM++ (ONNX) | 阿里巴巴达摩院 (Alibaba DAMO) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | [ModelScope 官方模型库](https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) |
| **关键词唤醒** | OpenWakeWord Models | David Scripka | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | [openWakeWord GitHub](https://github.com/dscripka/openWakeWord) |
| **语音识别 & VAD** | SenseVoiceSmall & FSMN-VAD | 阿里巴巴达摩院 / FunASR | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | [FunASR ModelScope](https://modelscope.cn/models/iic/SenseVoiceSmall) |
| **语音合成** | MOSS-TTS-Nano | 复旦大学自然语言处理实验室 (OpenMOSS) | [MOSS-TTS 社区开源许可 / Apache 2.0](https://github.com/OpenMOSS/MOSS-TTS-Nano) | [OpenMOSS GitHub](https://github.com/OpenMOSS/MOSS-TTS-Nano) |

使用者需保证遵守上述模型各自的许可限制。使用云端 TTS 后端（火山豆包 / DeepSeek / 小米 MiMo / 微软 Edge）均遵循 BYOK（自备 Key）原则，调用费用、隐私与合规须遵守对应平台的服务协议。因超出许可范围使用或二次商用模型所产生的法律风险，由使用者自行承担。

