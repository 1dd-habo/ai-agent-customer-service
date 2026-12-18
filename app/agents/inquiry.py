"""按明确格式抽取询盘数据，只检测是否提供，不推算报价。"""

import re

from app.graph.state import ChatState
from app.schemas.chat import AgentResult, InquiryDetails

LABELS = {"price": "价格", "quantity": "数量", "delivery": "交期", "logistics": "物流方式"}
NUMBER = r"(?:[1-9]\d{0,8}(?:\.\d{1,4})?|0\.\d{0,3}[1-9])"
PRICE = re.compile(
    rf"(?:(?:USD|CNY|RMB|[$¥￥])\s*{NUMBER}(?![\d.])|"
    rf"(?<![\d.]){NUMBER}\s*(?:美元|元|USD|CNY|RMB)|"
    rf"(?:价格|单价|预算)\s*[:：为]?\s*{NUMBER}(?=\s|[,，。;；]|$))",
    re.I,
)
QUANTITY = re.compile(
    r"(?<![\d.\-])([1-9]\d{0,8})\s*(?:件|台|套|个|双|pcs|units)|"
    r"(?:数量|qty)\s*[:：为]?\s*([1-9]\d{0,8})(?![\d.])",
    re.I,
)
DELIVERY = re.compile(
    r"(?<![\d.\-])[1-9]\d{0,2}\s*(?:天|周|工作日|days?|weeks?)|"
    r"(?:\d{4}年)?\d{1,2}月\d{1,2}日|\d{4}-\d\d-\d\d",
    re.I,
)
LOGISTICS = re.compile(r"空运|海运|陆运|铁路|快递|DHL|FedEx|UPS\b|air freight|sea freight", re.I)


def inquiry_agent(state: ChatState) -> dict:
    message = state["message"]
    quantity = QUANTITY.search(message)
    fields = {
        "quantity": int(quantity.group(1) or quantity.group(2)) if quantity else None,
    }
    for name, pattern in (("price", PRICE), ("delivery", DELIVERY), ("logistics", LOGISTICS)):
        match = pattern.search(message)
        fields[name] = match.group() if match else None

    details = build_details(fields)
    missing = details.missing_fields
    if missing:
        answer = "询盘还需补充：" + "、".join(LABELS[name] for name in missing) + "。"
    else:
        answer = "询盘四项信息已识别，可交人工核价。尚未生成正式报价。"
    return {"result": AgentResult(agent="inquiry", answer=answer, details=details)}


def build_details(fields: dict) -> InquiryDetails:
    """完整性始终由业务代码计算，不接受模型给出的完成标记。"""
    missing = [name for name in LABELS if fields[name] is None]
    return InquiryDetails(**fields, missing_fields=missing, is_complete=not missing)
