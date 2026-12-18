"""一次编译、每次调用传入新状态；条件边每次只选择一个业务节点。"""

from langgraph.graph import END, START, StateGraph

from app.agents.after_sales import after_sales_agent
from app.agents.compliance import compliance_agent
from app.agents.inquiry import inquiry_agent
from app.agents.sales import sales_agent
from app.graph.router import choose_agent, identify_intent
from app.graph.state import ChatState
from app.llm.service import ModelService

AGENTS = {
    "sales": sales_agent,
    "inquiry": inquiry_agent,
    "after_sales": after_sales_agent,
    "compliance": compliance_agent,
}


def finalize(state: ChatState) -> dict:
    """防止路由与实际执行节点错配。业务拒绝仍代表流程已完成。"""
    if state["result"].agent != state["intent"]:
        raise ValueError("Agent 结果与路由意图不一致")
    return {"status": "completed"}


def build_workflow(model: ModelService | None = None, *, rag_enabled: bool = False):
    graph = StateGraph(ChatState)
    graph.add_node("identify_intent", identify_intent)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "identify_intent")
    paths = {}
    for intent, handler in AGENTS.items():
        name = f"{intent}_agent"
        if model and rag_enabled and intent == "sales":
            from app.agents.sales import grounded_sales

            graph.add_node(name, grounded_sales(model))
        else:
            graph.add_node(name, model.wrap(handler) if model else handler)
        paths[intent] = name
        graph.add_edge(name, "finalize")
    graph.add_conditional_edges("identify_intent", choose_agent, paths)
    graph.add_edge("finalize", END)
    return graph.compile()


workflow = build_workflow()
