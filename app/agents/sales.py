"""离线售前演示与可选的商品证据问答节点。"""

import asyncio
import re
import unicodedata

from langgraph.config import get_stream_writer

from app.graph.state import ChatState
from app.llm.service import ModelError
from app.schemas.chat import AgentResult, SalesDetails


def sales_agent(state: ChatState) -> dict:
    if re.search(r"MOQ|起订|起批|最小订单量|minimum order", state["message"], re.I):
        details = SalesDetails(topic="moq", minimum_order_quantity=100)
        answer = "演示商品的最低起订量为 100 件（模拟值），实际起订量需按型号确认。"
    else:
        details = SalesDetails(topic="product", minimum_order_quantity=None)
        answer = "请提供商品型号和想了解的参数。目前仅支持演示商品的起订量查询。"
    return {"result": AgentResult(agent="sales", answer=answer, details=details)}


def grounded_sales(model):
    """在模型超时窗口之外执行阻塞检索，拒答和闲聊不会触发生成。"""
    from app.rag.sales_tool import is_product_query, search_products

    async def prepare(state):
        query = " ".join(unicodedata.normalize("NFKC", state["message"]).split())
        details = SalesDetails(topic="product", minimum_order_quantity=None)
        result = AgentResult(
            agent="sales", answer="资料不足，请确认商品型号或联系人工核实。", details=details
        )
        if not is_product_query(query):
            result.answer = "您好，我是售前助手。您想了解哪款商品？"
            return result, None, None
        write = get_stream_writer()
        write({"agent": "sales", "status": "retrieving"})
        try:
            evidence = await asyncio.to_thread(search_products, query)
        except Exception as exc:
            raise ModelError("retrieval_error", "商品知识检索失败，请检查本地模型和知识库") from exc
        if not evidence:
            write({"agent": "sales", "status": "insufficient"})
            return result, None, None
        result.sources = evidence.sources
        if evidence.moq is not None:
            result.details = SalesDetails(topic="moq", minimum_order_quantity=evidence.moq)
        write({"agent": "sales", "status": "generating"})
        return result, *evidence.generation(query)

    return model.wrap(sales_agent, prepare=prepare)
