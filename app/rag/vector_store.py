"""独立于向量库 SDK 的同步接口；上层只传文档切片和向量。"""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.rag.models import Chunk


class VectorRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    chunk: Chunk
    revision: str = Field(min_length=1)
    vector: list[float] = Field(min_length=1)


class MetadataFilter(BaseModel):
    """仅允许指定字段精确匹配；租户条件由接口单独强制提供。"""

    model_config = ConfigDict(extra="forbid")
    document_id: str | None = None
    source: str | None = None
    page: int | None = Field(default=None, ge=1)
    parent_id: str | None = None
    revision: str | None = None


class SearchHit(BaseModel):
    record: VectorRecord
    score: float


class VectorStore(Protocol):
    """新增拒绝重复 ID，更新要求已存在，删除返回是否命中。"""

    def insert(self, record: VectorRecord) -> None: ...
    def get(self, tenant_id: str, chunk_id: str) -> VectorRecord | None: ...
    def update(self, record: VectorRecord) -> None: ...
    def delete(self, tenant_id: str, chunk_id: str) -> bool: ...
    def search(
        self,
        tenant_id: str,
        vector: list[float],
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[SearchHit]: ...
    def close(self) -> None: ...
