"""用可预测的数值验证原生双向量存储。真实 GPU 编码另由导入脚本验证。"""

from pathlib import Path

import pytest
from pymilvus import DataType, MilvusClient

from app.rag.embedding import Embedding
from app.rag.ingest import prepare_document
from app.rag.models import ChunkSettings
from app.rag.product_store import COLLECTION, ProductStore
from scripts.index_products import documents, verify


def vectors(doc):
    return [
        Embedding(dense=[1.0] + [0.0] * 1023, sparse={7: 0.5, 200000 + i: 0.25}, tokens=4)
        for i in range(len(doc.children))
    ]


def test_round_trip_duplicate_and_reimport(tmp_path):
    path = tmp_path / "products.db"
    docs = documents()
    expected = {
        c.chunk_id: v for doc in docs for c, v in zip(doc.children, vectors(doc), strict=True)
    }
    with ProductStore(path) as db:
        for _ in range(2):
            for doc in docs:
                db.replace_document(doc, vectors(doc))
        verify(db, docs, expected)
        rows = db.rows("demo")
        assert len(rows) == len(expected)
        assert {r["parent_id"] for r in rows} == {p.chunk_id for d in docs for p in d.parents}
        chosen = docs[1]
        assert db.delete_document("other", chosen.document_id) == 0
        assert db.delete_document("demo", chosen.document_id) == len(chosen.children)
        assert not db.rows("demo", chosen.document_id)
        verify(db, [docs[0], docs[2]], expected)
        db.replace_document(chosen, vectors(chosen))
    with ProductStore(path) as db:
        verify(db, docs, expected)
        fields = {f["name"]: f for f in db.client.describe_collection(COLLECTION)["fields"]}
        assert fields["dense"]["params"]["dim"] == 1024
        assert fields["sparse"]["type"] == DataType.SPARSE_FLOAT_VECTOR


def test_replacement_removes_stale_ids_only_for_target(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("长文本" * 100, encoding="utf8")
    settings = ChunkSettings(parent_size=128, child_size=64)
    old = prepare_document(path, tenant_id="a", sizes=settings)
    other = prepare_document(path, tenant_id="b", sizes=settings)
    path.write_text("短文本", encoding="utf8")
    new = prepare_document(path, tenant_id="a", sizes=settings)
    with ProductStore(tmp_path / "products.db") as db:
        for doc in (old, other, new):
            db.replace_document(doc, vectors(doc))
        verify(db, [new, other])
        with pytest.raises(ValueError):
            db.replace_document(new, [])
        assert len(db.rows("a")) == 1
        assert db.delete_document("a", new.document_id) == 1
        verify(db, [other])


def test_reject_wrong_schema(tmp_path: Path):
    path = tmp_path / "bad.db"
    client = MilvusClient(str(path))
    client.create_collection(COLLECTION, dimension=4)
    client.close()
    with pytest.raises(ValueError, match="1024"):
        ProductStore(path)
