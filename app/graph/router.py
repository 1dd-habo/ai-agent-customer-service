"""确定性规则按优先级匹配。无法分类时转售前澄清，不调用模型。"""

import re

from app.graph.state import ChatState
from app.schemas.chat import Intent

RULES: tuple[tuple[Intent, re.Pattern[str]], ...] = (
    (
        "compliance",
        re.compile(r"上架|合规|禁用词|违禁词|违规宣传|商品审核|listing review|compliance", re.I),
    ),
    (
        "after_sales",
        re.compile(
            r"售后|工单|退款|退货|换货|退换|损坏|破损|故障|漏发|少发|错发|丢件|"
            r"未收到|没(?:有)?收到|未送达|超时|逾期|延误|延迟|催单|物流异常|订单查询|"
            r"refund|return my|damaged|not (?:yet )?(?:received|delivered)|overdue",
            re.I,
        ),
    ),
    ("sales", re.compile(r"MOQ|最低采购数量|最低起订量|最小起订量|minimum order", re.I)),
    (
        "inquiry",
        re.compile(
            r"询盘|询价|报价|采购|订购|批量购买|求购|下单\s*\d|买\s*\d|"
            r"\d+\s*(?:件|台|套|个|双|pcs|units)|\b(?:quote|quotation|buy|purchase|rfq)\b",
            re.I,
        ),
    ),
)


def classify(state: ChatState) -> Intent:
    if state.get("listing") is not None:
        return "compliance"
    for intent, pattern in RULES:
        if pattern.search(state["message"]):
            return intent
    return "sales"


def identify_intent(state: ChatState) -> dict:
    return {"intent": classify(state), "status": "routed"}


def choose_agent(state: ChatState) -> Intent:
    return state["intent"]
