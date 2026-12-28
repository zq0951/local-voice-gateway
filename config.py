import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 自动加载本地 .env 文件 (无需外部第三方库)
env_file = os.path.join(BASE_DIR, ".env")
if os.path.exists(env_file):
    try:
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k not in os.environ:
                        os.environ[k] = v
    except Exception:
        pass

# ==============================================================================
# 🎯 触发模式控制 (Trigger Modes)
# ==============================================================================
# 可选值:
# - "wake_word": 仅关键词唤醒模式 (适合打游戏连麦、看电影、多人嘈杂环境)
# - "voiceprint_passive": 纯声纹被动监听模式 (常开麦，仅认主人声纹，张嘴即触发)
# - "hybrid": 混合模式 (听到唤醒词后激活，同时识别声纹身份)
TRIGGER_MODE = os.getenv("TRIGGER_MODE", "voiceprint_passive")

# 自动朗读回复 (Auto-Speak) 开关 (可通过 API 或前端闭嘴开关动态控制)
AUTO_SPEAK = os.getenv("AUTO_SPEAK", "true").lower() in ("true", "1", "yes")

# 唤醒词配置 (OpenWakeWord)
WAKE_WORD_MODEL = os.getenv("WAKE_WORD_MODEL", "hey_jarvis")
WAKE_WORD_THRESHOLD = float(os.getenv("WAKE_WORD_THRESHOLD", "0.5"))
WAKE_WORD_ACTIVE_WINDOW = int(os.getenv("WAKE_WORD_ACTIVE_WINDOW", "25")) # 唤醒后免唤醒持续对话窗口(秒)

# 声纹识别配置 (CAM++)
SPEAKER_MODEL_PATH = os.path.join(BASE_DIR, "models/campplus.onnx")
VOICE_PROFILES_DIR = os.path.join(BASE_DIR, "models/voice_profiles")
VOICEPRINT_THRESHOLD = float(os.getenv("VOICEPRINT_THRESHOLD", "0.50"))
ENROLL_STEP_TIMEOUT = float(os.getenv("ENROLL_STEP_TIMEOUT", "20"))

# ==============================================================================
# 🎙️ 音频采集与播放配置
# ==============================================================================
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
CHUNK_DURATION_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)

# 双工模式: "full" (全双工，支持打断) 或 "half" (半双工，播报时麦克风静音)
AUDIO_DUPLEX_MODE = os.getenv("AUDIO_DUPLEX_MODE", "half")

# 指定录音/播放硬件匹配关键词 (留空则跟随系统默认；Windows 下按 Host API 优先级锁定)
CAPTURE_DEVICE_KEYWORD = os.getenv(
    "CAPTURE_DEVICE_KEYWORD",
    os.getenv("AUDIO_DEVICE_KEYWORD", ""),
).strip()
PLAYBACK_DEVICE_KEYWORD = os.getenv("PLAYBACK_DEVICE_KEYWORD", "").strip()

# 软件麦克风增益倍率 (启用 AGC 时作为初始/基准增益，禁用时作为纯线性增益，范围 0.5~8.0)
MIC_INPUT_GAIN = max(0.5, min(8.0, float(os.getenv("MIC_INPUT_GAIN", "1.0"))))

# 麦克风高通滤波 + 软限幅 AGC (远场小声自动抬升、近场大声平滑压缩不削波)
MIC_AGC_ENABLED = os.getenv("MIC_AGC_ENABLED", "true").lower() in ("true", "1", "yes")
MIC_AGC_TARGET_RMS = float(os.getenv("MIC_AGC_TARGET_RMS", "2800.0"))
MIC_AGC_MIN_GAIN = float(os.getenv("MIC_AGC_MIN_GAIN", "1.0"))
MIC_AGC_MAX_GAIN = float(os.getenv("MIC_AGC_MAX_GAIN", "8.0"))
MIC_AGC_NOISE_GATE_RMS = float(os.getenv("MIC_AGC_NOISE_GATE_RMS", "60.0"))

# 硬件播报采样率与声道 (默认 44100Hz 对齐 EMEET M1A 等绝大多数 USB 音箱物理 DAC，通过 torchaudio 高保真重采样)
HW_SAMPLE_RATE = int(os.getenv("HW_SAMPLE_RATE", "44100"))
PLAYBACK_CHANNELS = int(os.getenv("PLAYBACK_CHANNELS", "2"))

# 极速提示音路径
DING_PCM_PATH = os.path.join(BASE_DIR, "assets/ding.pcm")

# TTS 本地模型与代码路径 (完全收敛在项目内部 models/moss_tts，支持外部通过环境变量覆盖)
MOSS_MODEL_DIR = os.getenv("MOSS_MODEL_DIR", os.path.join(BASE_DIR, "models/moss_tts"))
MOSS_CACHE_DIR = os.getenv("MOSS_CACHE_DIR", os.path.join(MOSS_MODEL_DIR, "hf_cache"))

# ==============================================================================
# 🔊 多后端语音合成 (TTS) 与缓存 / 滴灌策略配置
# ==============================================================================
# 主合成后端:
# - "moss": 本地离线 CPU MOSS-TTS-Nano (默认，零网费/绝对隐私)
# - "auto": 按 TTS_FALLBACK_ORDER 自动选用第一个可用后端
# - "deepseek": DeepSeek 官方 /v1/tools/tts (支持真·流式 PCM 下发)
# - "mimo": 小米 MiMo TTS (限时免费，8款音色 + 自然语言音色设计)
# - "doubao3": 火山豆包语音 3.0 (HTTP 流式 PCM，首包约 0.5s，仅支持 3.0 音色)
# - "doubao": 火山豆包 2.0 SSE (支持佩奇猪等音色，可选 ffmpeg 保时长变调，默认关闭)
# - "edge": 微软 Edge 在线语音 (免 Key，多音色)
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "moss").strip().lower() or "moss"
TTS_FALLBACK_ORDER = [
    item.strip().lower()
    for item in os.getenv("TTS_FALLBACK_ORDER", "doubao3,deepseek,mimo,doubao,edge,moss").split(",")
    if item.strip()
]

# 通用语音参数与缓存/分句开关
TTS_VOICE = os.getenv("TTS_VOICE", "").strip()
TTS_RATE = int(os.getenv("TTS_RATE", "0"))
TTS_PITCH = int(os.getenv("TTS_PITCH", "0"))
TTS_CACHE_ENABLED = os.getenv("TTS_CACHE_ENABLED", "true").lower() in ("true", "1", "yes")
TTS_CACHE_DIR = os.getenv("TTS_CACHE_DIR", os.path.join(BASE_DIR, "models/tts_cache"))
TTS_CACHE_MAX_MB = int(os.getenv("TTS_CACHE_MAX_MB", "50"))
TTS_CACHE_MAX_FILES = int(os.getenv("TTS_CACHE_MAX_FILES", "300"))
TTS_SENTENCE_SPLIT = os.getenv("TTS_SENTENCE_SPLIT", "true").lower() in ("true", "1", "yes")
TTS_MAX_SENTENCE_CHARS = int(os.getenv("TTS_MAX_SENTENCE_CHARS", "80"))
TTS_PRELOAD_MOSS = os.getenv("TTS_PRELOAD_MOSS", "false").lower() in ("true", "1", "yes")

# 各云端 TTS 后端独立凭据与音色配置 (仅放 .env，严禁提交 Git)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_TTS_BASE_URL = os.getenv("DEEPSEEK_TTS_BASE_URL", "https://api.deepseek.com").strip()
TTS_DEEPSEEK_VOICE = os.getenv("TTS_DEEPSEEK_VOICE", "stella").strip()

MIMO_API_KEY = os.getenv("MIMO_API_KEY", "").strip()
TTS_MIMO_MODEL = os.getenv("TTS_MIMO_MODEL", "mimo-v2.5-tts").strip()
TTS_MIMO_VOICE = os.getenv("TTS_MIMO_VOICE", "冰糖").strip()
TTS_MIMO_STYLE = os.getenv("TTS_MIMO_STYLE", "").strip()

DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "").strip()
TTS_DOUBAO_RESOURCE_ID = os.getenv("TTS_DOUBAO_RESOURCE_ID", "seed-tts-2.0").strip()
TTS_DOUBAO_SPEAKER = os.getenv("TTS_DOUBAO_SPEAKER", "zh_female_peiqi_uranus_bigtts").strip()
TTS_DOUBAO_PITCH = int(os.getenv("TTS_DOUBAO_PITCH", "0"))

# 豆包语音 3.0 (HTTP 流式, 仅支持 3.0 音色 multi_*_v3_uranus_bigtts)
TTS_DOUBAO3_VOICE = os.getenv("TTS_DOUBAO3_VOICE", "multi_female_tuanzi_v3_uranus_bigtts").strip()
TTS_DOUBAO3_SPEED = float(os.getenv("TTS_DOUBAO3_SPEED", "1.0"))
TTS_DOUBAO3_PITCH = int(os.getenv("TTS_DOUBAO3_PITCH", "0"))
# true: fidelity_boost=false，优先缩短首包等待；false: 优先音质
TTS_DOUBAO3_FAST = os.getenv("TTS_DOUBAO3_FAST", "true").lower() in ("true", "1", "yes")

TTS_EDGE_VOICE = os.getenv("TTS_EDGE_VOICE", "zh-CN-XiaoyiNeural").strip()

# ==============================================================================
# 🎛️ VAD (人声活动检测) 动态阈值与 Silero 神经 VAD 配置
# ==============================================================================
ENERGY_THRESHOLD = int(os.getenv("ENERGY_THRESHOLD", "600"))
MIN_ENERGY_THRESHOLD = int(os.getenv("MIN_ENERGY_THRESHOLD", "450"))
VAD_MULTIPLIER = float(os.getenv("VAD_MULTIPLIER", "1.5"))
SILENCE_TIMEOUT = float(os.getenv("SILENCE_TIMEOUT", "1.5"))
MAX_RECORD_SECONDS = int(os.getenv("MAX_RECORD_SECONDS", "30"))
PRE_SPEECH_BUFFER = int(os.getenv("PRE_SPEECH_BUFFER", "10"))
SILERO_VAD_ENABLED = os.getenv("SILERO_VAD_ENABLED", "true").lower() in ("true", "1", "yes")
SILERO_VAD_THRESHOLD = float(os.getenv("SILERO_VAD_THRESHOLD", "0.45"))
SILERO_VAD_MODEL_PATH = os.getenv(
    "SILERO_VAD_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "wakeword", "silero_vad.onnx"),
)

# ==============================================================================
# 🌐 服务与后端连接端点
# ==============================================================================
# 本地网关监听地址与端口 (默认 127.0.0.1 安全收敛，若 Docker/远程调试可设 GATEWAY_HOST=0.0.0.0)
GATEWAY_HOST = os.getenv("GATEWAY_HOST", "127.0.0.1")
GATEWAY_PORT = int(os.getenv("GATEWAY_PORT", "8765"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*")

# 本地 FunASR / SenseVoice 离线模型路径 (纯本地进程内推理，零网络开销与端口占用)
FUNASR_MODEL_DIR = os.getenv("FUNASR_MODEL_DIR", os.path.join(BASE_DIR, "models/funasr"))
# STT 设备选择: "auto" (显存充裕时用 CUDA，否则自动回落 CPU)、"cpu"、"cuda:0"
STT_DEVICE = os.getenv("STT_DEVICE", "auto")
# HTTP STT 接口单次上传音频大小上限 (MB)
STT_MAX_AUDIO_MB = int(os.getenv("STT_MAX_AUDIO_MB", "25"))

# 后端 Agent 接口 (留空或设为 "echo" 时，网关进入纯本地回环复述模式，零配置开箱即测)
AGENT_API_URL = os.getenv("AGENT_API_URL", "echo")
AGENT_TOKEN = os.getenv("AGENT_TOKEN", "")
