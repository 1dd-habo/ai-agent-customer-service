"""本地商品资料预检。拒绝优先于复核，评分仅用于解释扣分。"""

import re
from unicodedata import normalize

from app.agents import compliance_rules as rules
from app.graph.state import ChatState
from app.schemas.chat import AgentResult, ComplianceDetails, Listing


def parse_listing(message: str) -> Listing:
    """兼容仅传 message 的请求，例如“上架检查，标题：蓝牙耳机；类目：耳机”。"""
    fields = {}
    for key, label in rules.REQUIRED_FIELDS.items():
        match = re.search(rf"(?:商品)?{label}\s*[:：]\s*([^，,；;\n]+)", message)
        if match:
            fields[key] = match.group(1)
    certs = re.search(r"认证(?:资料)?\s*[:：]\s*([^，,；;\n]+)", message)
    if certs:
        fields["certifications"] = re.split(r"[、/\s]+", certs.group(1).strip())[:30]
    return Listing(**fields)


def compact(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def compliance_agent(state: ChatState) -> dict:
    listing = state.get("listing") or parse_listing(state["message"])
    issues, suggestions = [], []

    def flag(issue: str, suggestion: str) -> None:
        issues.append(issue)
        suggestions.append(suggestion)

    for field, label in rules.REQUIRED_FIELDS.items():
        if getattr(listing, field) in ("", "无", "未知", "待定", "未提供"):
            flag(f"缺少{label}", f"补充商品{label}。")

    title = compact(listing.title)
    category_rule = rules.CATEGORY_RULES.get(listing.category)
    if category_rule:
        keywords, required = category_rule
        if title and not any(word in title for word in keywords):
            flag("标题与类目不匹配", "核对商品用途，调整类目或标题。")
        provided = {cert.upper() for cert in listing.certifications}
        for cert in required:
            if cert not in provided:
                flag(f"缺少模拟认证 {cert}", f"补充 {cert} 演示资料。")
    elif listing.category:
        flag("类目不在演示规则库", "请人工确认类目及所需认证。")

    description = compact(listing.description)
    for claim in rules.EXAGGERATED_CLAIMS:
        if compact(claim) in description:
            flag(f"描述疑似夸大宣传：{claim}", f"将“{claim}”改为可核实的参数。")

    banned = [word for word in rules.BANNED_TITLE_TERMS if compact(word) in title]
    for word in banned:
        flag(f"标题含禁用词：{word}", "停止上架，人工核实商品及标题。")

    if banned:
        status, label = "rejected", "拒绝上架"
    elif issues:
        status, label = "needs_review", "需要人工复核"
    else:
        status, label = "passed", "通过"
    score = max(0, 100 - 10 * len(issues) - 50 * len(banned))
    details = ComplianceDetails(
        compliance_status=status, score=score, issues=issues, suggestions=suggestions
    )
    answer = f"本地模拟预检：{label}，{score} 分。"
    if issues:
        answer += "；".join(issues) + "。"
    return {"result": AgentResult(agent="compliance", answer=answer, details=details)}
