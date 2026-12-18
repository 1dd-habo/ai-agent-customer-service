"""每次调用创建独立状态。节点只返回自己负责更新的字段。"""

from typing import Literal, NotRequired, TypedDict

from app.schemas.chat import AgentResult, Intent, Listing


class ChatState(TypedDict):
    session_id: str
    message: str
    streaming: NotRequired[bool]
    listing: NotRequired[Listing | None]
    intent: NotRequired[Intent]
    result: NotRequired[AgentResult]
    status: NotRequired[Literal["routed", "completed"]]
