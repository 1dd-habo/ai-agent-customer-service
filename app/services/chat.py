"""普通请求与 SSE 共享同一张图，SSE 订阅节点更新及模型自定义增量。"""

import asyncio
import json
import logging
from contextlib import aclosing, suppress

from anyio import CancelScope

from app.graph.state import ChatState
from app.graph.workflow import workflow
from app.llm.service import ModelError
from app.schemas.chat import AgentResult, ChatRequest, ChatResponse

logger = logging.getLogger("app.chat")


def inputs(payload: ChatRequest, streaming: bool) -> ChatState:
    return {
        "session_id": payload.session_id,
        "message": payload.message,
        "listing": payload.listing,
        "streaming": streaming,
    }


def response(payload: ChatRequest, result: AgentResult) -> ChatResponse:
    return ChatResponse(session_id=payload.session_id, status="completed", **result.model_dump())


async def run_chat(payload: ChatRequest, graph=workflow) -> ChatResponse:
    state = await graph.ainvoke(inputs(payload, False))
    return response(payload, state["result"])


def event(name: str, **data) -> dict:
    return {"event": name, "data": json.dumps(data, ensure_ascii=False)}


async def stream_chat(payload: ChatRequest, graph, mode: str):
    """隔离 SSE 的反复取消信号，让图任务收到一次取消并有机会关闭上游连接。"""
    queue = asyncio.Queue(maxsize=8)

    async def produce():
        async with aclosing(graph_events(payload, graph, mode)) as events:
            async for item in events:
                await queue.put(item)
        await queue.put(None)

    producer = asyncio.create_task(produce())
    try:
        while (item := await queue.get()) is not None:
            yield item
    finally:
        producer.cancel()
        with CancelScope(shield=True), suppress(asyncio.CancelledError):
            await producer


async def graph_events(payload: ChatRequest, graph, mode: str):
    agent = None
    result = None
    completed = False
    yield event("status", status="routing", mode=mode)
    try:
        stream = graph.astream(inputs(payload, True), stream_mode=["updates", "custom"])
        async with aclosing(stream):
            async for kind, update in stream:
                if kind == "custom":
                    yield event("status" if "status" in update else "token", **update)
                elif "identify_intent" in update:
                    agent = update["identify_intent"]["intent"]
                    yield event("route", agent=agent, status="routed")
                    yield event("status", agent=agent, status="processing")
                elif "finalize" in update:
                    completed = update["finalize"]["status"] == "completed"
                elif agent and f"{agent}_agent" in update:
                    result = update[f"{agent}_agent"]["result"]
        if not completed or result is None:
            raise RuntimeError("图未正常结束")
        yield event("done", **response(payload, result).model_dump())
    except ModelError as exc:
        logger.warning("stream_error agent=%s code=%s", agent, exc.code)
        yield event("error", agent=agent, status="failed", code=exc.code, message=str(exc))
    except Exception:
        logger.error("stream_error agent=%s code=workflow_error", agent)
        yield event(
            "error", agent=agent, status="failed", code="workflow_error", message="工作流执行失败"
        )
