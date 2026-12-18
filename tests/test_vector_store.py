"""真实 Milvus Lite 临时库，测试数据来自 4.1 的切片与可手算余弦值。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.rag.milvus_store import MilvusLiteStore
from app.rag.vector_store import MetadataFilter
from scripts.check_vector_store import samples


@pytest.fixture
def store(tmp_path):
    with MilvusLiteStore(path=tmp_path / "test.db", dimension=4, collection="test_chunks") as db:
        yield db


def test_insert_lookup_duplicate_and_delete(store):
    record = samples()[0]
    key = ("demo", record.chunk.chunk_id)
    assert store.get(*key) is None
    store.insert(record)
    assert store.get(*key) == record
    with pytest.raises(ValueError, match="已存在"):
        store.insert(record)
    assert store.delete(*key)
    assert store.get(*key) is None
    assert store.search("demo", record.vector) == []
    assert not store.delete(*key)
    with pytest.raises(KeyError):
        store.update(record)


def test_update_changes_results_and_survives_reopen(store):
    a, b, _ = samples()
    store.insert(a)
    store.insert(b)
    changed = a.model_copy(update={"vector": [0.0, 0.0, 1.0, 0.0], "revision": "reencoded"})
    store.update(changed)
    assert store.get("demo", a.chunk.chunk_id) == changed
    hits = store.search("demo", a.vector)
    assert [h.record.chunk.chunk_id for h in hits] == [b.chunk.chunk_id, a.chunk.chunk_id]
    assert [h.score for h in hits] == pytest.approx([0.6, 0])
    store.delete("demo", b.chunk.chunk_id)
    store.close()
    with MilvusLiteStore(path=store.path, dimension=4, collection=store.collection) as reopened:
        assert reopened.get("demo", a.chunk.chunk_id) == changed
        assert reopened.get("demo", b.chunk.chunk_id) is None


def test_cosine_order_top_k_and_filter_before_limit(store):
    a, b, c = samples()
    for item in [c, b, a]:
        store.insert(item)
    hits = store.search("demo", [2, 0, 0, 0], top_k=2)
    assert [h.score for h in hits] == pytest.approx([1, 0.6])
    only = store.search(
        "demo",
        a.vector,
        top_k=1,
        filters=MetadataFilter(
            document_id=c.chunk.document_id,
            source=c.chunk.source,
            revision=c.revision,
            parent_id=c.chunk.parent_id,
        ),
    )
    assert len(only) == 1 and only[0].record == c
    pdf = store.search("demo", a.vector, filters=MetadataFilter(page=1))
    assert [hit.record for hit in pdf] == [a]
    assert store.search("demo", a.vector, filters=MetadataFilter(page=2)) == []


def test_tenant_isolation_even_for_identical_chunk_ids(store):
    a = samples()[0]
    b = a.model_copy(update={"chunk": a.chunk.model_copy(update={"tenant_id": "partner"})})
    store.insert(a)
    store.insert(b)
    assert store.get("partner", a.chunk.chunk_id) == b
    assert [hit.record for hit in store.search("demo", a.vector)] == [a]
    assert not store.delete("other", a.chunk.chunk_id)
    store.delete("demo", a.chunk.chunk_id)
    assert not store.search("demo", a.vector)
    assert store.get("partner", a.chunk.chunk_id) == b


def test_validation_and_collection_dimension(store):
    for vec in ([1, 0], [0] * 4, [float("nan"), 0, 0, 0]):
        with pytest.raises(ValueError):
            store.search("demo", vec)
    with pytest.raises(ValueError):
        store.search(" ", [1, 0, 0, 0])
    with pytest.raises(ValueError):
        store.search("demo", [1, 0, 0, 0], top_k=0)
    store.close()
    with pytest.raises(ValueError, match="维度"):
        MilvusLiteStore(path=store.path, collection=store.collection, dimension=8)


def test_persist_across_python_processes(tmp_path):
    path = tmp_path / "persist.db"
    env = {**os.environ, "MILVUS_DB_PATH": str(path), "PYTHONUTF8": "1"}
    for action in ("write", "verify"):
        result = subprocess.run(
            [sys.executable, "-W", "error", "-m", "scripts.check_vector_store", action],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            timeout=45,
            capture_output=True,
            encoding="utf-8",
        )
        assert result.returncode == 0, result.stderr
        assert path.exists()
        assert "x1-spec.docx page=None cosine=0.6000" in result.stdout
