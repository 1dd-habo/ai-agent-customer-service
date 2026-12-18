"""聊天接口与 Swagger 示例。路由决策由 LangGraph 内部完成。"""

from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Request
from sse_starlette import EventSourceResponse

from app.llm.service import ModelError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat import run_chat, stream_chat

router = APIRouter(tags=["Chat"])

EXAMPLES = {
    "sales": {
        "summary": "售前起订量",
        "value": {"session_id": "demo-01", "message": "你们的产品 MOQ 是多少？"},
    },
    "inquiry": {
        "summary": "检查询盘",
        "value": {"session_id": "demo-02", "message": "我想采购 500 件商品，请帮我检查询盘信息。"},
    },
    "after_sales": {
        "summary": "售后超时",
        "value": {"session_id": "demo-03", "message": "我的订单已经超时，还没有收到货。"},
    },
    "compliance": {
        "summary": "商品上架预检（本地模拟）",
        "value": {
            "session_id": "demo-04",
            "message": "请检查商品上架合规性。",
            "listing": {
                "title": "星桥蓝牙耳机",
                "category": "耳机",
                "brand": "星桥",
                "model": "X1",
                "specifications": "蓝牙 5.3",
                "description": "含充电盒",
                "certifications": ["DEMO-AUDIO"],
            },
        },
    },
}


ChatBody = Annotated[ChatRequest, Body(openapi_examples=EXAMPLES)]


@router.post("/chat")
async def chat(payload: ChatBody, request: Request) -> ChatResponse:
    try:
        return await run_chat(payload, request.app.state.graph)
    except ModelError as exc:
        raise HTTPException(
            status_code=504 if exc.code == "timeout" else 502,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc


@router.post(
    "/chat/stream",
    response_class=EventSourceResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def chat_stream(payload: ChatBody, request: Request) -> EventSourceResponse:
    """按事件读取。done 为最终响应，error 终止本次流。Mock 不产生 token。"""
    state = request.app.state
    return EventSourceResponse(
        stream_chat(payload, state.graph, state.mode),
        ping=15,
        send_timeout=30,
        headers={"Cache-Control": "no-cache, no-transform"},
    )
