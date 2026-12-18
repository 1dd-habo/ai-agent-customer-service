"""显式运行的真实接口冒烟测试。需要本地 BGE、已导入的演示库和付费模型。"""

import asyncio
import json

import httpx

from app.core.config import Settings
from app.main import app
from app.rag.product_store import ProductStore
from app.schemas.chat import ChatResponse, Source

CASES = [
    ("蓝牙版本是多少？", "5.3"),
    ("一只耳机能存多少毫安时的电？", "45 mAh"),
    ("星桥 X1 的单价是多少？", None),
    ("星桥 X1 的质保期限是几年？", None),
    ("星桥 X2 的蓝牙版本是多少？", None),
    ("产品支持哪些认证？", "DEMO-AUDIO"),
    ("蓝牙耳机 MOQ 是多少？", "100 件"),
]


async def main():
    settings = Settings()
    if not settings.rag_enabled or settings.llm_mode != "real":
        raise RuntimeError("请先开启 real 和 RAG_ENABLED")
    with ProductStore() as store:
        sources = [Source.model_validate(r) for r in store.rows("demo")]
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        for question, expected in CASES:
            stream = "MOQ" in question
            response = await client.post(
                "/api/v1/chat" + ("/stream" if stream else ""),
                json={"session_id": "check-sales", "message": question},
            )
            response.raise_for_status()
            if stream:
                events = [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert "event: done" in response.text
                result = ChatResponse.model_validate(events[-1])
                tokens = [e["content"] for e in events if "content" in e]
                assert "".join(tokens) == result.answer
                print("SSE", len(tokens), "个正文增量")
            else:
                result = ChatResponse.model_validate_json(response.content)
            print(question, result.answer, [s.chunk_id[:8] for s in result.sources], flush=True)
            assert result.agent == "sales" and all(s in sources for s in result.sources)
            if expected:
                assert expected in result.answer and result.sources
            else:
                assert "资料不足" in result.answer and not result.sources


if __name__ == "__main__":
    asyncio.run(main())
