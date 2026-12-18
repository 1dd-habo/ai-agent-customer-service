"""同一租户、来源和版本下的文本定位与父子关系。"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.config import Settings


class ChunkSettings(BaseSettings):
    """独立配置，仅在处理文档时使用。"""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=Settings.model_config["env_file"],
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
    )
    parent_size: int = Field(default=1024, ge=1)
    child_size: int = Field(default=256, ge=1)

    @model_validator(mode="after")
    def check_sizes(self) -> Self:
        if self.child_size > self.parent_size:
            raise ValueError("子块长度不能大于父块长度")
        return self


class DocumentPage(BaseModel):
    page: int | None = Field(ge=1)
    content: str
    method: Literal["text", "ocr", "needs_ocr"] = "text"


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    document_id: str
    chunk_id: str
    parent_id: str | None
    source: str
    page: int | None
    tenant_id: str
    content: str = Field(min_length=1)
    level: Literal["parent", "child"]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    method: Literal["text", "ocr"]


class DocumentPreview(BaseModel):
    document_id: str
    source: str
    tenant_id: str
    revision: str
    sizes: ChunkSettings
    page_count: int | None
    pending_ocr: list[int]
    parents: list[Chunk]
    children: list[Chunk]
