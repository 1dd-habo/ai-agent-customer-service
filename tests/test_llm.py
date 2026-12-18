"""在 HTTP 传输层模拟 OpenAI 兼容服务，实际经过 LangChain、LangGraph 和 FastAPI。"""

import asyncio
import json
import secrets

import httpx2
import pytest
from httpx import ASGITransport, AsyncClient

from app.api.routes.chat import EXAMPLES
from app.llm.prompts import SYSTEM_PROMPTS
from app.main import create_app

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.replace("\r\n", "\n").strip().split("\n\n")
    return [(item.splitlines()[0][7:], json.loads(item.splitlines()[1][6:])) for item in frames]


def completion(text):
    return httpx2.Response(
        200,
        json={
            "id": "demo",
            "model": "test-model",
            "created": 1,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def delta(text, reason=None):
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": reason}
    return (
        "data: "
        + json.dumps(
            {
                "id": "demo",
                "created": 1,
                "model": "test-model",
                "object": "chat.completion.chunk",
                "choices": [choice],
            }
        )
        + "\n\n"
    ).encode()


class Upstream(httpx2.AsyncByteStream):
    """第二块被闸门阻塞，只有下游收到第一块时才放行。"""

    def __init__(self):
        self.release = asyncio.Event()
        self.closed = asyncio.Event()
        self.fail = False

    async def __aiter__(self):
        yield delta("第一段\n")
        await self.release.wait()
        if self.fail:
            raise httpx2.ReadError("private error")
        yield delta("第二段")
        yield delta("", "stop")
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed.set()


@pytest.fixture
def provider(monkeypatch):
    key = secrets.token_hex()
    monkeypatch.setenv("LLM_MODE", "real")
    monkeypatch.setenv("LLM_API_KEY", key)
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    calls = []
    replies = []

    async def handle(self, request):
        assert str(request.url) == "https://provider.invalid/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {key}"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        calls.append(body)
        return replies.pop(0)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", handle)
    return calls, replies


@pytest.fixture
async def real_app(provider):
    app = create_app()
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(real_app):
    async with AsyncClient(transport=ASGITransport(app=real_app), base_url="http://local") as http:
        yield http


async def test_mock_stream_without_key():
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://local") as http,
    ):
        for agent, example in EXAMPLES.items():
            flow = events(await http.post("/api/v1/chat/stream", json=example["value"]))
            assert [name for name, _ in flow] == ["status", "route", "status", "done"]
            assert flow[0][1]["mode"] == "mock"
            assert flow[1][1]["agent"] == agent
            assert flow[-1][1] == (await http.post("/api/v1/chat", json=example["value"])).json()
        invalid = await http.post("/api/v1/chat/stream", json={"session_id": "s", "message": " "})
        assert invalid.status_code == 422


async def test_real_requires_key(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "real")
    app = create_app()
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        async with app.router.lifespan_context(app):
            pytest.fail("没有密钥不能进入 real 模式")


@pytest.mark.parametrize("agent", list(EXAMPLES))
async def test_real_agent_prompts_and_details(agent, provider, client):
    calls, replies = provider
    payload = EXAMPLES[agent]["value"].copy()
    if agent == "inquiry":
        payload["message"] = "请报价 500件，使用顺丰"
        replies.append(
            completion(
                json.dumps(
                    {"quantity": "22", "price": "100美元", "delivery": "3天", "logistics": "顺丰"}
                )
            )
        )
    if agent == "compliance":
        payload["listing"] = {"title": "高仿耳机"}
    replies.append(completion("请核实资料。"))
    response = await client.post("/api/v1/chat", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["answer"] == "请核实资料。"
    assert data["agent"] == agent
    prompt = calls[-1]["messages"]
    assert prompt[0]["role"] == "system" and prompt[0]["content"].startswith(SYSTEM_PROMPTS[agent])
    assert prompt[1]["role"] == "user" and payload["message"] in prompt[1]["content"]
    assert payload["session_id"] not in str(calls)
    if agent == "inquiry":
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert data["details"]["quantity"] == 500
        assert data["details"]["logistics"] == "顺丰"
        assert data["details"]["missing_fields"] == ["price", "delivery"]
    if agent == "compliance":
        assert data["details"]["compliance_status"] == "rejected"
        assert data["details"]["issues"]


@pytest.mark.parametrize(("agent", "reply"), [("inquiry", "not-json"), ("sales", "  ")])
async def test_invalid_output(agent, reply, client, provider):
    provider[1].append(completion(reply))
    response = await client.post("/api/v1/chat", json=EXAMPLES[agent]["value"])
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "invalid_output"


async def test_provider_error(client, provider):
    for path in ["/api/v1/chat", "/api/v1/chat/stream"]:
        provider[1].append(
            httpx2.Response(401, json={"error": {"message": "private upstream detail"}})
        )
        response = await client.post(path, json=EXAMPLES["sales"]["value"])
        assert "private upstream detail" not in response.text
        if path.endswith("stream"):
            flow = events(response)
            assert flow[-1][0] == "error" and flow[-1][1]["code"] == "upstream_error"
            assert "done" not in dict(flow)
        else:
            assert response.status_code == 502


def queue_stream(provider):
    stream = Upstream()
    provider[1].append(
        httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, stream=stream)
    )
    return stream


async def test_partial_failure(client, provider):
    stream = queue_stream(provider)
    stream.fail = True
    stream.release.set()
    flow = events(await client.post("/api/v1/chat/stream", json=EXAMPLES["sales"]["value"]))
    assert [name for name, _ in flow][-2:] == ["token", "error"]
    assert "done" not in dict(flow)
    assert stream.closed.is_set()


async def test_inquiry_stream_keeps_extraction_private(client, provider):
    calls, replies = provider
    replies.append(
        completion(
            json.dumps({"price": None, "quantity": "500", "delivery": None, "logistics": None})
        )
    )
    queue_stream(provider).release.set()
    flow = events(await client.post("/api/v1/chat/stream", json=EXAMPLES["inquiry"]["value"]))
    assert not calls[0].get("stream") and calls[1]["stream"]
    assert [data["content"] for name, data in flow if name == "token"] == ["第一段\n", "第二段"]
    assert flow[-1][1]["details"]["missing_fields"] == ["price", "delivery", "logistics"]


async def test_cannot_quote_unverified_price(client, provider):
    provider[1].append(completion("商家现在报价为 99 元，明日到达。"))
    response = await client.post(
        "/api/v1/chat",
        json={"session_id": "quote", "message": "询价：500件，预算10美元，15天，海运"},
    )
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "invalid_output"
    assert "99" not in response.text


async def test_stream_timeout_releases_upstream(provider, monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0.5")
    stream = queue_stream(provider)
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://local") as http,
    ):
        flow = events(await http.post("/api/v1/chat/stream", json=EXAMPLES["sales"]["value"]))
        assert flow[-1][0] == "error" and flow[-1][1]["code"] == "timeout"
        assert stream.closed.is_set()


@pytest.mark.parametrize("disconnect", [False, True])
async def test_incremental_stream_and_cleanup(disconnect, real_app, provider):
    # HTTPX ASGITransport 会缓存响应体，直接观察 ASGI send 才能验证首块时序。
    stream = queue_stream(provider)
    body = json.dumps(EXAMPLES["sales"]["value"]).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": "/api/v1/chat/stream",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
        "http_version": "1.1",
    }
    received = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": body})
    sent = []

    async def send(event):
        chunk = event.get("body", b"").decode()
        sent.append(chunk)
        if "第一段" in chunk and not stream.release.is_set():
            if disconnect:
                received.put_nowait({"type": "http.disconnect"})
            else:
                stream.release.set()

    async with asyncio.timeout(5):
        await real_app(scope, received.get, send)
        await stream.closed.wait()
    assert provider[0][-1]["stream"] is True
    frames = "".join(sent)
    assert "event: token" in frames and "第一段" in frames
    if disconnect:
        assert "第二段" not in frames and "event: done" not in frames
    else:
        assert frames.count("event: token") == 2
        assert frames.index("第一段") < frames.index("第二段") < frames.index("event: done")
        assert "第一段\\n第二段" in frames
