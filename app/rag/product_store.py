"""商品子块双向量存储。按单写入者、小规模知识库设计。"""

import json
from contextlib import AbstractContextManager
from pathlib import Path

from pymilvus import DataType, MilvusClient

from app.rag.embedding import ROOT, Embedding
from app.rag.milvus_store import StorageSettings, _key
from app.rag.models import DocumentPreview

COLLECTION = "product_bge_m3_v1"
DIM = 1024


def _create(client: MilvusClient):
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
    for field in ("document_id", "chunk_id", "parent_id", "revision"):
        schema.add_field(field, DataType.VARCHAR, max_length=64)
    for name, length in (
        ("tenant_id", 256),
        ("source", 2048),
        ("content", 65535),
        ("parent_content", 65535),
    ):
        schema.add_field(name, DataType.VARCHAR, max_length=length)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    indexes = client.prepare_index_params()
    indexes.add_index("dense", index_type="FLAT", metric_type="COSINE")
    indexes.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
    client.create_collection(COLLECTION, schema=schema, index_params=indexes)


def _where(tenant_id: str, document_id: str | None):
    if not tenant_id.strip():
        raise ValueError("租户不能为空")
    expr = f"tenant_id == {json.dumps(tenant_id, ensure_ascii=False)}"
    if document_id is not None:
        expr += f" and document_id == {json.dumps(document_id)}"
    return expr


class ProductStore(AbstractContextManager):
    """沿用 Lite 路径与主键策略，独立于四维演示集合。"""

    def __init__(self, path: Path | None = None):
        db = (ROOT / (path or StorageSettings().milvus_db_path)).resolve()
        if db.suffix != ".db":
            raise ValueError("请选择 .db 本地路径")
        db.parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(str(db))
        try:
            if not self.client.has_collection(COLLECTION):
                _create(self.client)
            fields = {f["name"]: f for f in self.client.describe_collection(COLLECTION)["fields"]}
            dense = fields.get("dense", {})
            if (
                dense.get("type") != DataType.FLOAT_VECTOR
                or int(dense.get("params", {}).get("dim", 0)) != DIM
                or fields.get("sparse", {}).get("type") != DataType.SPARSE_FLOAT_VECTOR
            ):
                raise ValueError("集合需要 1024 维 FLOAT_VECTOR 和原生 SPARSE_FLOAT_VECTOR")
            self.client.load_collection(COLLECTION)
        except Exception:
            self.client.close()
            raise

    def rows(self, tenant_id: str, document_id: str | None = None) -> list[dict]:
        return list(
            self.client.query(
                COLLECTION, filter=_where(tenant_id, document_id), output_fields=["*"]
            )
        )

    def delete_document(self, tenant_id: str, document_id: str) -> int:
        if not document_id:
            raise ValueError("请指定 document_id")
        ids = [row["id"] for row in self.rows(tenant_id, document_id)]
        if ids:
            self.client.delete(COLLECTION, ids=ids)
        return len(ids)

    def replace_document(self, doc: DocumentPreview, vectors: list[Embedding]) -> None:
        """先按稳定主键 upsert，再移除同一租户、文档的旧切片。非事务写入。"""
        if doc.pending_ocr or not doc.children or len(doc.children) != len(vectors):
            raise ValueError("文档不完整或向量数量不符")
        parents = {p.chunk_id: p for p in doc.parents}
        records = []
        for chunk, v in zip(doc.children, vectors, strict=True):
            parent = parents[chunk.parent_id]
            if (
                chunk.tenant_id != doc.tenant_id
                or chunk.document_id != doc.document_id
                or parent.document_id != doc.document_id
                or parent.tenant_id != doc.tenant_id
                or chunk.page != parent.page
                or chunk.source != parent.source
                or not parent.start <= chunk.start < chunk.end <= parent.end
                or parent.content[chunk.start - parent.start : chunk.end - parent.start]
                != chunk.content
            ):
                raise ValueError("父子块来源或位置不匹配")
            records.append(
                dict(
                    id=_key(doc.tenant_id, chunk.chunk_id),
                    **chunk.model_dump(),
                    revision=doc.revision,
                    parent_content=parent.content,
                    parent_start=parent.start,
                    dense=v.dense,
                    sparse=v.sparse,
                    tokens=v.tokens,
                )
            )
        ids = {r["id"] for r in records}
        if len(ids) != len(records):
            raise ValueError("重复的子块 ID")
        old = {r["id"] for r in self.rows(doc.tenant_id, doc.document_id)}
        self.client.upsert(COLLECTION, data=records)
        if old - ids:
            self.client.delete(COLLECTION, ids=list(old - ids))

    def __exit__(self, *args):
        self.client.close()
