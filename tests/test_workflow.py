"""从真实 LangGraph 更新事件验证路径，避免只检查接口标签。"""

import pytest

from app.graph.workflow import workflow


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("你们的产品 MOQ 是多少？", "sales"),
        ("MOQ 是 100 件吗？", "sales"),
        ("我想采购 500 件商品，请帮我检查询盘信息。", "inquiry"),
        ("Please quote 300 units", "inquiry"),
        ("我的订单已经超时，还没有收到货。", "after_sales"),
        ("采购的 500 件货有破损，申请退款", "after_sales"),
        ("商品上架审核，标题：高仿耳机，描述：可退货", "compliance"),
        ("你好", "sales"),
    ],
)
def test_single_agent_path(message, intent):
    steps = list(workflow.stream({"session_id": "path", "message": message}, stream_mode="updates"))
    node = f"{intent}_agent"
    assert [list(step) for step in steps] == [["identify_intent"], [node], ["finalize"]]
    assert steps[0]["identify_intent"] == {"intent": intent, "status": "routed"}
    result = steps[1][node]["result"]
    assert result.agent == intent
    assert result.answer
    assert steps[2]["finalize"]["status"] == "completed"


def test_inquiry_does_not_reuse_previous_values():
    complete = workflow.invoke(
        {"session_id": "same", "message": "询价 500件，单价10美元，15天，空运"}
    )
    assert complete["result"].details.is_complete
    incomplete = workflow.invoke(
        {"session_id": "same", "message": "询价，价格、数量、交期和物流待定"}
    )
    assert incomplete["result"].details.missing_fields == [
        "price",
        "quantity",
        "delivery",
        "logistics",
    ]
