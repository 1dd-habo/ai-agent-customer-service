"""导入 app 前隔离本机 .env，普通测试不使用开发者的密钥或付费模型。"""

import os

os.environ.update(
    LLM_MODE="mock",
    RAG_ENABLED="false",
    LLM_API_KEY="",
    LLM_BASE_URL="",
    LLM_MODEL="",
    LLM_TIMEOUT_SECONDS="60",
    LANGSMITH_TRACING="false",
    LANGCHAIN_TRACING_V2="false",
)
