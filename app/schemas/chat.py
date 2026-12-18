"""保留聊天接口的四个公共响应字段，通过 details 返回业务数据。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal["sales", "inquiry", "after_sales", "compliance"]


class Listing(BaseModel):
    """缺项由业务规则反馈，字段类型错误则在 HTTP 层拦截。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_max_length=2000)

    title: str = ""
    category: str = ""
    brand: str = ""
    model: str = ""
    specifications: str = ""
    description: str = ""
    certifications: list[str] = Field(default_factory=list, max_length=30)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    message: str = Field(min_length=1, max_length=2000)
    listing: Listing | None = Field(default=None, description="提供商品资料即进入本地合规检查")


class SalesDetails(BaseModel):
    topic: Literal["moq", "product"]
    minimum_order_quantity: int | None


class InquiryDetails(BaseModel):
    price: str | None
    quantity: int | None
    delivery: str | None
    logistics: str | None
    missing_fields: list[str]
    is_complete: bool


class AfterSalesDetails(BaseModel):
    issue_type: str
    risk: Literal["medium", "high"]
    recommendation: str


class ComplianceDetails(BaseModel):
    compliance_status: Literal["passed", "needs_review", "rejected"]
    score: int = Field(ge=0, le=100)
    issues: list[str]
    suggestions: list[str]


class Source(BaseModel):
    document_id: str
    chunk_id: str
    parent_id: str
    source: str
    page: int | None


class AgentResult(BaseModel):
    sources: list[Source] = Field(default_factory=list)
    agent: Intent
    answer: str = Field(min_length=1)
    details: SalesDetails | InquiryDetails | AfterSalesDetails | ComplianceDetails


class ChatResponse(AgentResult):
    session_id: str
    status: Literal["completed"]
