"""在进程内测试真实路由，不依赖网络、模型或 API Key。"""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app, create_app


@pytest.fixture
def anyio_backend():
    return "asyncio"


pytestmark = pytest.mark.anyio


def api_client(application):
    return AsyncClient(transport=ASGITransport(app=application), base_url="http://test")


@pytest.fixture
async def client():
    async with api_client(app) as http:
        yield http


async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": app.title, "version": "0.3.0"}


async def test_config_override(monkeypatch):
    monkeypatch.setenv("APP_NAME", "test-shop")
    async with api_client(create_app()) as http:
        assert (await http.get("/health")).json()["service"] == "test-shop"


@pytest.mark.parametrize("message", ["耳机续航多久？", "Ship to Spain?", "a" * 2000])
async def test_chat(client, message):
    data = {"session_id": "demo-01", "message": f" {message} "}
    response = await client.post("/api/v1/chat", json=data)
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "demo-01"
    assert body["agent"] == "sales"
    assert body["status"] == "completed"
    assert body["answer"].strip()
    assert body["details"]["topic"] == "product"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"session_id": "a"},
        {"message": "hello"},
        {"session_id": "a", "message": "   "},
        {"session_id": "a", "message": "x" * 2001},
        {"session_id": "a", "message": 123},
        {"session_id": "bad/id", "message": "hello"},
        {"session_id": "a" * 65, "message": "hello"},
        {"session_id": "a", "message": "hello", "unexpected": True},
    ],
)
async def test_invalid_chat(client, data):
    response = await client.post("/api/v1/chat", json=data)
    assert response.status_code == 422
    assert response.json()["detail"]


async def test_access_log(monkeypatch, capsys):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    async with api_client(create_app()) as http:
        response = await http.post(
            "/api/v1/chat?q=private_query",
            json={"session_id": "private_session", "message": "private_message"},
        )
        log = capsys.readouterr().err
        assert response.headers["X-Request-ID"] in log
        assert "status=200" in log
        assert "private_" not in log


@pytest.mark.parametrize(
    ("message", "agent", "expected"),
    [
        ("你们的产品 MOQ 是多少？", "sales", {"minimum_order_quantity": 100, "topic": "moq"}),
        (
            "我想采购 500 件商品，请帮我检查询盘信息。",
            "inquiry",
            {
                "quantity": 500,
                "missing_fields": ["price", "delivery", "logistics"],
                "is_complete": False,
            },
        ),
        (
            "我的订单已经超时，还没有收到货。",
            "after_sales",
            {"issue_type": "delivery_delay", "risk": "high"},
        ),
        ("商品上架检查：标题：星桥耳机", "compliance", {"compliance_status": "needs_review"}),
        ("商品上架检查，标题：高仿耳机", "compliance", {"compliance_status": "rejected"}),
        (
            "请报价：500件，$12.5，交期 10 天，海运",
            "inquiry",
            {
                "quantity": 500,
                "price": "$12.5",
                "delivery": "10 天",
                "logistics": "海运",
                "missing_fields": [],
                "is_complete": True,
            },
        ),
    ],
)
async def test_business_routes(client, message, agent, expected):
    response = await client.post("/api/v1/chat", json={"session_id": "demo", "message": message})
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "demo"
    assert body["agent"] == agent
    assert body["answer"].strip()
    assert body["status"] == "completed"
    assert expected.items() <= body["details"].items()
    if agent == "after_sales":
        assert body["details"]["recommendation"]


LISTING = {
    "title": "星桥蓝牙耳机",
    "category": "耳机",
    "brand": "星桥",
    "model": "X1",
    "specifications": "蓝牙5.3",
    "description": "附充电盒",
    "certifications": ["DEMO-AUDIO"],
}


@pytest.mark.parametrize(
    ("changes", "status", "problem"),
    [
        ({}, "passed", None),
        ({"title": "充电器"}, "needs_review", "不匹配"),
        ({"category": "其他"}, "needs_review", "不在演示规则库"),
        ({"brand": "  "}, "needs_review", "缺少品牌"),
        ({"model": ""}, "needs_review", "缺少型号"),
        ({"specifications": ""}, "needs_review", "缺少规格"),
        ({"description": "全网第一"}, "needs_review", "夸大宣传"),
        ({"certifications": []}, "needs_review", "DEMO-AUDIO"),
        ({"title": "高 仿耳机"}, "rejected", "禁用词"),
        ({"title": "假冒耳机", "brand": "", "certifications": []}, "rejected", "禁用词"),
    ],
)
async def test_listing_rules(client, changes, status, problem):
    response = await client.post(
        "/api/v1/chat",
        json={"session_id": "local", "message": "请检查", "listing": LISTING | changes},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["agent"] == "compliance"
    assert body["status"] == "completed"
    details = body["details"]
    assert details["compliance_status"] == status
    assert len(details["issues"]) == len(details["suggestions"])
    if problem:
        assert any(problem in issue for issue in details["issues"])
        assert 0 <= details["score"] < 100
    else:
        assert details["score"] == 100
        assert details["issues"] == []


async def test_local_title_configuration(client, monkeypatch):
    from app.agents import compliance_rules

    monkeypatch.setattr(compliance_rules, "BANNED_TITLE_TERMS", ("星桥",))
    response = await client.post(
        "/api/v1/chat", json={"session_id": "rule", "message": "上架", "listing": LISTING}
    )
    assert response.json()["details"]["compliance_status"] == "rejected"


async def test_missing_vs_invalid_listing(client):
    payload = {"session_id": "fields", "message": "请检查", "listing": {}}
    response = await client.post("/api/v1/chat", json=payload)
    assert response.json()["details"]["compliance_status"] == "needs_review"
    payload["listing"] = {"certifications": "invalid"}
    assert (await client.post("/api/v1/chat", json=payload)).status_code == 422


async def test_swagger_examples(client):
    schema = (await client.get("/openapi.json")).json()
    content = schema["paths"]["/api/v1/chat"]["post"]["requestBody"]["content"]
    examples = content["application/json"]["examples"]
    assert set(examples) == {"sales", "inquiry", "after_sales", "compliance"}
    for intent, example in examples.items():
        response = await client.post("/api/v1/chat", json=example["value"])
        assert response.status_code == 200
        assert response.json()["agent"] == intent
