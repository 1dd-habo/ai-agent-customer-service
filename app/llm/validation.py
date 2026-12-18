"""校验模型返回格式，询盘增补必须能追溯到客户原文。"""

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from app.agents.inquiry import LABELS, build_details
from app.schemas.chat import InquiryDetails


class ModelAnswer(BaseModel):
    text: str = Field(min_length=1, max_length=12000, pattern=r"\S")


Excerpt = Annotated[str, Field(min_length=1, max_length=80)]


class InquiryEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    price: Excerpt | None
    quantity: Excerpt | None
    delivery: Excerpt | None
    logistics: Excerpt | None

    def supplement(self, message: str, local: InquiryDetails) -> InquiryDetails:
        fields = local.model_dump(include=set(LABELS))
        for name in local.missing_fields:
            value = getattr(self, name)
            if not value or not value.strip() or value not in message:
                continue
            if name == "quantity":
                if re.fullmatch(r"[1-9][0-9]{0,8}", value) and re.search(
                    rf"(?<![\d.]){value}(?![\d.])", message
                ):
                    fields[name] = int(value)
            elif name == "price":
                if re.search(r"\d", value) and re.search(
                    r"[$€£¥￥元]|USD|EUR|GBP|CNY|RMB", value, re.I
                ):
                    fields[name] = value
            elif name == "delivery":
                if re.search(r"天|周|月|日|day|week|month", value, re.I):
                    fields[name] = value
            else:
                fields[name] = value
        return build_details(fields)
