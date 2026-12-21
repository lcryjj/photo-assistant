"""全局配置。

三种运行方式：
1. DeepSeek API（默认）：设置环境变量 DEEPSEEK_API_KEY
2. Ollama 本地模型（免费离线）：设置 LLM_PROVIDER=ollama，需先安装 Ollama 并下载模型
3. 纯检索模式（免费离线，零模型）：直接运行 python search.py，无需任何 API

在 PowerShell 中设置：
    $env:DEEPSEEK_API_KEY = "sk-你的密钥"   # 方式 1
    $env:LLM_PROVIDER = "ollama"            # 方式 2
"""
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 后端选择 ----
PROVIDER = os.environ.get("LLM_PROVIDER", "deepseek")  # deepseek / ollama

if PROVIDER == "ollama":
    API_KEY = "ollama"  # Ollama 无需真实 key，占位即可
    BASE_URL = "http://localhost:11434/v1"
    CHAT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
    REASON_MODEL = CHAT_MODEL
    ROUTE_MODE = "prompt"  # 本地小模型用提示词路由更稳
else:
    API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    BASE_URL = "https://api.deepseek.com"
    CHAT_MODEL = "deepseek-flash"       # 路由 + 一般问答
    REASON_MODEL = "deepseek-flash"     # 复杂方案策划（可选）
    ROUTE_MODE = "function_calling"

# ---- Embedding 与向量库 ----
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
EMBED_MODEL_DIR = os.path.join(ROOT_DIR, "models", "bge-small-zh-v1.5")
EMBED_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
EMBED_MAX_LENGTH = 512
EMBED_BATCH_SIZE = 16
# 新索引与旧 ONNX 索引隔离，避免同维度但不同模型的向量混用。
KB_PATH = os.path.join(ROOT_DIR, "kb_store", "bge-small-zh-v1.5-v1")
TOP_K = 4                                      # 每次检索返回的知识块数
MAX_DISTANCE = 1.1  # 归一化向量的 L2 平方距离；超过此值视为资料不相关
