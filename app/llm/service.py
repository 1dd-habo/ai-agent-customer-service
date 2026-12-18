"""用同一客户端增强四个图节点。模型只负责辅助提取与组织回复。"""

import asyncio
import re
from contextlib import aclosing

from langchain_core.language_models import BaseChatModel
from langgraph.config import get_stream_writer
from openai import APITimeoutError
from pydantic import ValidationError

from app.graph.state import ChatState
from app.llm.prompts import messages
from app.llm.validation import InquiryEvidence, ModelAnswer
from app.schemas.chat import AgentResult, InquiryDetails


class ModelError(Exception):
    """外部只返回固定错误信息，避免泄漏上游请求及密钥。"""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def content(chunk, *, inquiry_answer: bool = False) -> str:
    reason = chunk.response_metadata.get("finish_reason")
    if reason not in (None, "stop") or not isinstance(chunk.content, str) or chunk.tool_calls:
        raise ModelError("invalid_output", "模型输出格式异常或已截断")
    # 数值由 details 提供，拒绝在询盘正文中生成数字报价和日期。
    if inquiry_answer and re.search(r"[\d$€£¥￥]", chunk.content):
        raise ModelError("invalid_output", "询盘回复包含未经核实的数值，请人工核价")
    return chunk.content


class ModelService:
    def __init__(self, client: BaseChatModel, timeout: float):
        self.client = client
        self.timeout = timeout

    def wrap(self, local_agent, *, prepare=None):
        """图构建时为节点绑定模型，保留原规则与节点名。"""

        async def enhanced(state: ChatState) -> dict:
            prompt = allowed = None
            if prepare:
                result, prompt, allowed = await prepare(state)
                if not prompt:
                    return {"result": result}
            else:
                result = local_agent(state)["result"]
            try:
                async with asyncio.timeout(self.timeout):
                    if (
                        isinstance(result.details, InquiryDetails)
                        and not result.details.is_complete
                    ):
                        extracted = await self.client.ainvoke(
                            messages(state, result, extract=True),
                            response_format={"type": "json_object"},
                        )
                        evidence = InquiryEvidence.model_validate_json(content(extracted))
                        result.details = evidence.supplement(state["message"], result.details)

                    answer = await self._answer(state, result, prompt, allowed)
                    if allowed and answer not in allowed:
                        raise ModelError("invalid_output", "模型回复未通过证据校验")
                    if allowed and answer == "资料不足":
                        result.sources = []
                        result.details.minimum_order_quantity = None
                    result.answer = ModelAnswer(text=answer).text
                    return {"result": result}
            except ModelError:
                raise
            except (TimeoutError, APITimeoutError) as exc:
                raise ModelError("timeout", "模型调用超时，请稍后重试") from exc
            except ValidationError as exc:
                raise ModelError("invalid_output", "模型输出未通过格式校验") from exc
            except Exception as exc:
                raise ModelError(
                    "upstream_error", "模型服务调用失败，请检查配置或稍后重试"
                ) from exc

        return enhanced

    async def _answer(
        self, state: ChatState, result: AgentResult, prompt=None, allowed=None
    ) -> str:
        prompt = prompt or messages(state, result)
        inquiry = result.agent == "inquiry"
        if not state.get("streaming"):
            return content(await self.client.ainvoke(prompt), inquiry_answer=inquiry)

        write = get_stream_writer()
        parts = []
        size = 0
        # 只转发供应商实际发回的正文增量，跳过空块和推理元数据。
        async with aclosing(self.client.astream(prompt)) as stream:
            async for chunk in stream:
                text = content(chunk, inquiry_answer=inquiry)
                if text:
                    size += len(text)
                    if size > 12000:
                        raise ModelError("invalid_output", "模型回复过长")
                    parts.append(text)
                    if allowed and not any(a.startswith("".join(parts)) for a in allowed):
                        raise ModelError("invalid_output", "模型回复偏离检索证据")
                    write({"agent": result.agent, "content": text})
        return "".join(parts)
