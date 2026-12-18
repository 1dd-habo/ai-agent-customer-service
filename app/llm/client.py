"""应用生命周期内复用一套 LangChain 客户端与 HTTP 连接池。"""

from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx2

from app.core.config import Settings
from app.llm.service import ModelService


@asynccontextmanager
async def open_model(settings: Settings):
    if settings.llm_mode == "mock":
        yield None
        return

    key = settings.llm_api_key
    if not key or not key.get_secret_value().strip() or not settings.llm_model:
        raise RuntimeError("real 模式需设置 LLM_API_KEY 和 LLM_MODEL")
    url = urlsplit(settings.llm_base_url)
    local = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not url.hostname
        or (url.scheme != "https" and not local)
        or url.username
        or url.query
        or url.fragment
    ):
        raise RuntimeError("请配置有效的 LLM_BASE_URL，非本机地址需使用 HTTPS")

    from langchain_openai import ChatOpenAI

    # 显式拥有连接池，不关闭其他 app 实例可能正在使用的全局缓存。
    with httpx2.Client() as sync_http:
        async with httpx2.AsyncClient() as async_http:
            client = ChatOpenAI(
                api_key=key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
                max_retries=0,
                use_responses_api=False,
                require_finish_signal=True,
                stream_usage=False,
                http_client=sync_http,
                http_async_client=async_http,
                http_socket_options=(),
                extra_body={"thinking": {"type": "disabled"}}
                if url.hostname == "api.deepseek.com"
                else None,
            )
            yield ModelService(client, settings.llm_timeout_seconds)
