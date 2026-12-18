"""使用项目自建文档验证来源，离线替换 GPU 召回和模型网络。"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from app.graph.workflow import build_workflow
from app.llm.service import ModelService
from app.main import create_app
from app.rag import sales_tool
from app.schemas.chat import Source
from scripts.index_products import documents


@pytest.fixture(scope="module")
def catalog():
    rows = []
    for doc in documents():
        parents = {p.chunk_id: p.content for p in doc.parents}
        for c in doc.children:
            rows.append(dict(**c.model_dump(), parent_content=parents[c.parent_id]))
    return [SimpleNamespace(**r) for r in rows], rows


@pytest.mark.parametrize(
    "question,value,file,page",
    [
        ("蓝牙耳机 MOQ 是多少？", "100 件", "x1-policy.txt", None),
        ("定制版 MOQ", "500 件", "x1-policy.txt", None),
        ("蓝牙版本是多少？", "5.3", "x1-spec.docx", None),
        ("一只耳机能存多少毫安时的电？", "45 mAh", "x1-spec.docx", None),
        ("产品支持哪些认证？", "DEMO-AUDIO", "x1-spec.docx", None),
        ("续航多久", "32 小时", "x1-manual.pdf", 2),
        ("交货周期需要多久", "不含国际运输", "x1-policy.txt", None),
    ],
)
def test_document_evidence(catalog, question, value, file, page):
    pack = sales_tool.collect(question, *catalog)
    assert value in pack.facts[0]
    (source,) = pack.sources
    assert (source.source, source.page) == (file, page)
    row = next(r for r in catalog[1] if r["chunk_id"] == source.chunk_id)
    assert Source.model_validate(row) == source
    assert pack.parents[source.parent_id] == row["parent_content"]


@pytest.mark.parametrize(
    "question",
    [
        "质保几年",
        "单价多少",
        "MOQ 和保修期",
        "X2 蓝牙版本",
        "X1 和 X2 的电池容量",
        "定制版电池容量",
        "支持 FCC 认证吗",
        "防水等级",
    ],
)
def test_refuse_even_with_all_chunks(catalog, question):
    assert sales_tool.collect(question, *catalog) is None


def test_parent_dedup_and_stale_source(catalog):
    pack = sales_tool.collect("蓝牙版本和认证", *catalog)
    assert len(pack.parents) == 1 and len(pack.sources) == 2
    assert sales_tool.collect("MOQ", [], catalog[1]) is None
    assert sales_tool.collect("MOQ", catalog[0], [dict(r, page=99) for r in catalog[1]]) is None
    assert (
        sales_tool.collect("MOQ", catalog[0], [dict(r, parent_content="") for r in catalog[1]])
        is None
    )


class StreamClient:
    async def astream(self, prompt):
        answer = json.loads(prompt[1][1])["候选答复"][0]
        yield AIMessageChunk(content=answer[:3])
        yield AIMessageChunk(content=answer[3:])


def api(monkeypatch, search, model):
    monkeypatch.setattr(sales_tool, "search_products", search)
    app = create_app()
    app.state.graph = build_workflow(ModelService(model, 5), rag_enabled=True)
    return TestClient(app)


def test_stream_sources(monkeypatch, catalog):
    client = api(monkeypatch, lambda q: sales_tool.collect(q, *catalog), StreamClient())
    body = client.post("/api/v1/chat/stream", json=dict(session_id="a", message="MOQ")).text
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert "retrieving" in [e.get("status") for e in events]
    assert "".join(e.get("content", "") for e in events) == events[-1]["answer"]
    assert events[-1]["details"]["minimum_order_quantity"] == 100
    assert events[-1]["sources"][0]["source"] == "x1-policy.txt"


def test_no_model_for_greeting_or_missing_evidence(monkeypatch):
    calls = []
    client = api(monkeypatch, calls.append, None)
    for q in ["你好", "今天天气怎么样", "质保几年"]:
        result = client.post("/api/v1/chat", json=dict(session_id="a", message=q)).json()
        assert result["sources"] == [] and result["details"]["minimum_order_quantity"] is None
    assert calls == ["质保几年"] and "资料不足" in result["answer"]


def test_stream_blocks_unsupported_values(monkeypatch, catalog):
    class Bad:
        async def astream(self, prompt):
            yield AIMessageChunk(content="999 件")

    client = api(monkeypatch, lambda q: sales_tool.collect(q, *catalog), Bad())
    body = client.post("/api/v1/chat/stream", json=dict(session_id="a", message="MOQ")).text
    assert "invalid_output" in body and "999" not in body and "event: done" not in body


def test_stream_retrieval_error(monkeypatch):
    def fail(q):
        raise RuntimeError("private")

    client = api(monkeypatch, fail, None)
    body = client.post("/api/v1/chat/stream", json=dict(session_id="a", message="MOQ")).text
    assert "retrieval_error" in body and "private" not in body and "event: done" not in body


def test_model_abstains_without_leaking_moq(monkeypatch, catalog):
    class Abstain:
        async def ainvoke(self, prompt):
            return AIMessageChunk(content="资料不足")

    client = api(monkeypatch, lambda q: sales_tool.collect(q, *catalog), Abstain())
    data = client.post("/api/v1/chat", json=dict(session_id="a", message="MOQ")).json()
    assert data["answer"] == "资料不足" and data["sources"] == []
    assert data["details"]["minimum_order_quantity"] is None


@pytest.mark.parametrize(
    "query,agent",
    [
        ("帮我检查询盘信息", "inquiry"),
        ("订单超时还没有收到货", "after_sales"),
        ("检查商品上架合规", "compliance"),
    ],
)
def test_other_routes_do_not_search(monkeypatch, query, agent):
    class Reply:
        async def ainvoke(self, prompt, **kwargs):
            if "response_format" in kwargs:
                return AIMessageChunk(
                    content='{"price":null,"quantity":null,"delivery":null,"logistics":null}'
                )
            return AIMessageChunk(content="请补充资料。")

    calls = []
    client = api(monkeypatch, calls.append, Reply())
    data = client.post("/api/v1/chat", json=dict(session_id="a", message=query)).json()
    assert not calls and data["agent"] == agent and not data["sources"]
