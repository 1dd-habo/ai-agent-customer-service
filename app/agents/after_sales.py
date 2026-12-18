"""根据客户描述初筛工单。所有建议都需要人工核验。"""

import re

from app.graph.state import ChatState
from app.schemas.chat import AfterSalesDetails, AgentResult

# 高风险规则优先，避免多个问题同时出现时遗漏损坏或超时。
RULES = (
    (r"损坏|破损|故障|damaged", "damaged", "high", "收集商品及包装照片，转人工核验。"),
    (
        r"超时|逾期|延误|延迟|丢件|overdue",
        "delivery_delay",
        "high",
        "核对订单号和承诺送达日期，联系承运商查件并转人工跟进。",
    ),
    (
        r"退款|退货|换货|退换|refund|return my",
        "return_request",
        "medium",
        "收集订单号和退换原因，人工核对退换条件。",
    ),
    (
        r"未收到|没(?:有)?收到|未送达|not (?:yet )?(?:received|delivered)",
        "not_received",
        "medium",
        "核对物流轨迹与签收记录。",
    ),
)


def after_sales_agent(state: ChatState) -> dict:
    issue, risk, advice = "other", "medium", "请提供订单号和问题详情，转人工核验。"
    for pattern, kind, level, suggestion in RULES:
        if re.search(pattern, state["message"], re.I):
            issue, risk, advice = kind, level, suggestion
            break
    details = AfterSalesDetails(issue_type=issue, risk=risk, recommendation=advice)
    label = "高" if risk == "high" else "中"
    return {
        "result": AgentResult(
            agent="after_sales", answer=f"模拟工单初筛：{label}风险。建议{advice}", details=details
        )
    }
