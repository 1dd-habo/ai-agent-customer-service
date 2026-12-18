"""Milvus Lite 的单写入者实现。只存 Dense 向量，使用余弦相似度。"""

import json
import math
from contextlib import AbstractContextManager
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from pymilvus import MilvusClient

from app.core.config import Settings
from app.rag.models import Chunk
from app.rag.splitter import identifier
from app.rag.vector_store import MetadataFilter, SearchHit, VectorRecord

ROOT = Path(__file__).resolve().parents[2]


class StorageSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Settings.model_config["env_file"],
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
    )
    milvus_db_path: Path = Path("data/milvus/customer.db")


def _key(tenant_id: str, chunk_id: str) -> str:
    if not tenant_id.strip() or not chunk_id.strip():
        raise ValueError("tenant_id 和 chunk_id 不能为空")
    return identifier(tenant_id, chunk_id)


def _decode(row: dict) -> VectorRecord:
    return VectorRecord(
        chunk=Chunk.model_validate(row), revision=row["revision"], vector=row["vector"]
    )


class MilvusLiteStore(AbstractContextManager):
    """每个集合只接受一种维度。动态字段保留原始 Chunk，含空页码与字符区间。"""

    def __init__(self, *, dimension: int, collection: str, path: Path | None = None):
        if dimension < 2:
            raise ValueError("向量维度至少为 2")
        self.dimension = dimension
        self.collection = collection
        self.path = (ROOT / (path or StorageSettings().milvus_db_path)).resolve()
        if self.path.suffix.lower() != ".db":
            raise ValueError("Milvus Lite 路径必须以 .db 结尾")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(uri=str(self.path))
        try:
            if not self.client.has_collection(collection):
                self.client.create_collection(
                    collection,
                    dimension=dimension,
                    id_type="string",
                    max_length=64,
                    metric_type="COSINE",
                    enable_dynamic_field=True,
                )
            else:
                fields = self.client.describe_collection(collection)["fields"]
                if not any(
                    f["name"] == "vector" and int(f["params"]["dim"]) == dimension for f in fields
                ):
                    raise ValueError("已有集合的向量维度不匹配，请使用独立集合")
                # 跨进程重开时 Lite 的集合默认可能处于 released 状态。
                self.client.load_collection(collection)
        except Exception:
            self.client.close()
            raise

    def _validate(self, vector: list[float]) -> None:
        if (
            len(vector) != self.dimension
            or not all(math.isfinite(x) for x in vector)
            or not any(vector)
        ):
            raise ValueError("余弦检索需要维度匹配、有限且非零的向量")

    def _row(self, record: VectorRecord) -> dict:
        self._validate(record.vector)
        chunk = record.chunk
        return dict(
            id=_key(chunk.tenant_id, chunk.chunk_id),
            **chunk.model_dump(),
            revision=record.revision,
            vector=record.vector,
        )

    def get(self, tenant_id: str, chunk_id: str) -> VectorRecord | None:
        rows = self.client.get(
            self.collection, ids=[_key(tenant_id, chunk_id)], output_fields=["*"]
        )
        return _decode(rows[0]) if rows else None

    def insert(self, record: VectorRecord) -> None:
        row = self._row(record)
        if self.get(record.chunk.tenant_id, record.chunk.chunk_id) is not None:
            raise ValueError("切片已存在，请使用 update")
        self.client.insert(self.collection, data=row)

    def update(self, record: VectorRecord) -> None:
        row = self._row(record)
        if self.get(record.chunk.tenant_id, record.chunk.chunk_id) is None:
            raise KeyError("切片不存在")
        self.client.upsert(self.collection, data=row)

    def delete(self, tenant_id: str, chunk_id: str) -> bool:
        if self.get(tenant_id, chunk_id) is None:
            return False
        self.client.delete(self.collection, ids=[_key(tenant_id, chunk_id)])
        return True

    def search(
        self,
        tenant_id: str,
        vector: list[float],
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[SearchHit]:
        self._validate(vector)
        if not tenant_id.strip() or top_k < 1:
            raise ValueError("必须指定租户和正数 top_k")
        # 固定字段名，按 JSON 字面量转义，调用方不能提交原始过滤表达式。
        conditions = {"tenant_id": tenant_id}
        if filters:
            conditions.update(filters.model_dump(exclude_none=True))
        expression = " and ".join(
            f"{name} == {json.dumps(value, ensure_ascii=False)}"
            for name, value in conditions.items()
        )
        rows = self.client.search(
            self.collection,
            data=[vector],
            limit=top_k,
            filter=expression,
            output_fields=["*"],
            search_params={"metric_type": "COSINE"},
        )
        return [SearchHit(record=_decode(hit["entity"]), score=hit["distance"]) for hit in rows[0]]

    def close(self) -> None:
        self.client.close()

    def __exit__(self, *args):
        self.close()
