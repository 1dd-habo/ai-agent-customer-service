"""用自建语料验证提取内容、物理页、位置、版本及接口边界。"""

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from pypdf import PdfReader, PdfWriter

from app.main import app
from app.rag.ingest import prepare_document
from app.rag.loader import DocumentError, load_pages
from app.rag.models import ChunkSettings
from app.rag.splitter import spans

DATA = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def test_physical_pages():
    pages = load_pages((DATA / "x1-manual.pdf").read_bytes(), ".PDF")
    assert [p.page for p in pages] == [1, 2]
    assert "XQ-X1" in pages[0].content
    assert "32 小时" not in pages[0].content
    assert "32 小时" in pages[1].content


def test_table_position_and_units():
    (page,) = load_pages((DATA / "x1-spec.docx").read_bytes(), ".docx")
    assert page.page is None
    assert "无线连接 | 蓝牙 5.3" in page.content
    assert (
        page.content.index("功能与参数")
        < page.content.index("45 mAh")
        < page.content.index("认证资料范围")
    )


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_clean_text(encoding):
    source = "   X1\t  5.3\u200b\r\n\r\n\r\n 45\xa0mAh\0  "
    (page,) = load_pages(source.encode(encoding), ".txt")
    assert page.content == "X1 5.3\n\n45 mAh"


@pytest.mark.parametrize(
    ("raw", "suffix"),
    [(b"\n ", ".txt"), (b"\xff", ".txt"), (b"bad", ".docx"), (b"bad", ".pdf"), (b"bad", ".doc")],
)
def test_invalid_documents(raw, suffix):
    with pytest.raises(DocumentError):
        load_pages(raw, suffix)


def test_missing_text_and_ocr_adapter(tmp_path):
    source = tmp_path / "mixed.pdf"
    writer = PdfWriter()
    writer.add_page(PdfReader(DATA / "x1-manual.pdf").pages[0])
    writer.add_blank_page(width=200, height=200)
    writer.write(source)
    missing = prepare_document(source, tenant_id="demo")
    assert missing.pending_ocr == [2]
    assert {p.page for p in missing.parents} == {1}
    calls = []

    def ocr(raw, page):
        assert raw.startswith(b"%PDF")
        calls.append(page)
        return "  OCR 测试替身  "

    result = prepare_document(source, tenant_id="demo", ocr=ocr)
    assert calls == [2] and not result.pending_ocr
    assert result.parents[-1].content == "OCR 测试替身"
    assert result.children[-1].method == "ocr"
    assert result.children[-1].page == 2


@pytest.mark.parametrize("file", ["x1-policy.txt", "x1-manual.pdf", "x1-spec.docx"])
def test_nested_offsets_and_coverage(file):
    source = DATA / file
    sizes = ChunkSettings(parent_size=130, child_size=37)
    doc = prepare_document(source, root=DATA, tenant_id="demo", sizes=sizes)
    pages = load_pages(source.read_bytes(), source.suffix)
    chunks = doc.parents + doc.children
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for page in pages:
        children = [c for c in doc.children if c.page == page.page]
        # 允许切片边缘丢弃分隔空白，其余字符应按原次序完整覆盖一次。
        assert "".join("".join(c.content.split()) for c in children) == "".join(
            page.content.split()
        )
    for p in doc.parents:
        assert p.parent_id is None and 0 < len(p.content) <= 130
        assert p.level == "parent"
        assert any(c.parent_id == p.chunk_id for c in doc.children)
    for c in doc.children:
        parent = next(p for p in doc.parents if p.chunk_id == c.parent_id)
        assert c.tenant_id == parent.tenant_id == "demo"
        assert c.document_id == parent.document_id == doc.document_id
        assert c.source == parent.source == file
        assert c.page == parent.page
        assert parent.start <= c.start < c.end <= parent.end
        assert c.content == parent.content[c.start - parent.start : c.end - parent.start]
        assert 0 < len(c.content) <= 37 and c.level == "child"


def test_document_identity_and_tenant_scope(tmp_path):
    path = tmp_path / "spec.txt"
    path.write_text("X1", encoding="utf-8")
    a = prepare_document(path, tenant_id="A")
    b = prepare_document(path, tenant_id="B")
    assert a == prepare_document(path, tenant_id="A")
    assert a.document_id != b.document_id and a.children[0].chunk_id != b.children[0].chunk_id
    path.write_text("X2", encoding="utf-8")
    newer = prepare_document(path, tenant_id="A")
    assert newer.document_id == a.document_id and newer.revision != a.revision
    assert newer.children[0].chunk_id != a.children[0].chunk_id
    with pytest.raises(ValueError):
        prepare_document(path, tenant_id=" ")
    with pytest.raises(ValueError):
        prepare_document(path, tenant_id="A", root=tmp_path / "other")


def test_settings_and_hard_cut(monkeypatch):
    monkeypatch.setenv("RAG_PARENT_SIZE", "64")
    monkeypatch.setenv("RAG_CHILD_SIZE", "16")
    settings = ChunkSettings()
    assert (settings.parent_size, settings.child_size) == (64, 16)
    assert list(spans("字" * 33, settings.child_size)) == [(0, 16), (16, 32), (32, 33)]
    assert list(spans("型号 X1。下一句话", 7))[0] == (0, 6)
    with pytest.raises(ValidationError):
        ChunkSettings(child_size=65)
    with pytest.raises(ValidationError):
        ChunkSettings(child_size=0)


@pytest.mark.anyio
async def test_preview_is_demo_only():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for name in ["x1-manual.pdf", "x1-policy.txt", "x1-spec.docx"]:
            response = await client.get("/api/v1/knowledge/preview/" + name)
            assert response.status_code == 200
            data = response.json()
            assert data["tenant_id"] == "demo" and data["source"] == name
            assert data["children"][0]["parent_id"] == data["parents"][0]["chunk_id"]
        assert (await client.get("/api/v1/knowledge/preview/private.txt")).status_code == 422
