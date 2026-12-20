import contextvars
import json
from typing import Any

from agent_framework import AgentMiddleware, ChatMiddleware
from pydantic import BaseModel, Field

from packages.core.logger import logger


class SubAgentAnswer(BaseModel):
    """Structured output every sub-agent returns instead of free-form text."""

    answer: str = Field(description="The prose answer to the delegated question.")
    cite_ids: list[str] = Field(
        default_factory=list,
        description=(
            "The cite_id values (from tool results you used) that back claims "
            "in answer. Only include ids that actually appeared in a tool "
            "result's cite_id field this turn."
        ),
    )


class LLMLoggingMiddleware(ChatMiddleware):
    """Logs every LLM request and response made by the agent, including which
    agent is running and any tool calls it made."""

    def __init__(self, agent_name: str) -> None:
        super().__init__()
        self.agent_name = agent_name

    async def process(self, context, call_next) -> None:
        self._log_request(context.messages)
        if context.stream:
            # context.result is a not-yet-consumed ResponseStream here —
            # consuming it ourselves would race whoever actually drives the
            # stream (the agent's function-calling loop). Hook into the
            # finalized response instead, so we log once it's resolved
            # regardless of who iterates it.
            context.stream_result_hooks.append(self._log_response)
            await call_next()
            return
        await call_next()
        self._log_response(context.result)

    def _log_request(self, messages: Any) -> None:
        logger.info(json.dumps({
            "event": "LLM request",
            "agent": self.agent_name,
            "messages": json.loads(_dump_messages(messages)),
        }, default=str))

    def _log_response(self, result: Any) -> None:
        messages = getattr(result, "messages", None)
        if messages is None:
            return
        response_tool_calls = [tc for message in messages for tc in _tool_calls(message)]
        has_text = any(_has_text(message) for message in messages)
        if has_text or not response_tool_calls:
            logger.info(json.dumps({
                "event": "LLM response",
                "agent": self.agent_name,
                "response_type": "final",
                "messages": json.loads(_dump_messages(messages)),
            }, default=str))
        for tc in response_tool_calls:
            logger.info(json.dumps({
                "event": "LLM response tool call",
                "agent": self.agent_name,
                "name": tc["name"],
                "args": tc["args"],
            }, default=str))


_iteration_var: contextvars.ContextVar[int] = contextvars.ContextVar("supervisor_iteration", default=0)


class RunIterationScope(AgentMiddleware):
    """Resets the per-run iteration counter at the start of every agent run.

    MaxIterationsMiddleware is chat-level (it needs to see/modify each model
    request), but the same instance is reused across runs and across
    concurrent runs. Each agent run executes in its own asyncio task, and
    contextvars are task-local, so scoping the counter here keeps concurrent
    runs from stepping on each other's iteration count.
    """

    async def process(self, context, call_next) -> None:
        token = _iteration_var.set(0)
        try:
            await call_next()
        finally:
            _iteration_var.reset(token)


class MaxIterationsMiddleware(ChatMiddleware):
    """Caps the agent's reasoning loop at max_iterations model calls per run.

    On the last allowed iteration, tools are stripped from the chat request so
    the model can't call another tool and is forced to answer with whatever it
    has gathered so far, instead of being cut off mid-task. Must be combined
    with RunIterationScope (an AgentMiddleware) so the iteration counter
    resets per run.
    """

    def __init__(self, max_iterations: int) -> None:
        super().__init__()
        self.max_iterations = max_iterations

    async def process(self, context, call_next) -> None:
        iteration = _iteration_var.get()
        if iteration >= self.max_iterations - 1:
            context.options = {**(context.options or {}), "tools": [], "tool_choice": "none"}
        await call_next()
        _iteration_var.set(iteration + 1)


def _tool_calls(message: Any) -> list[dict]:
    return [
        {"name": content.name, "args": content.arguments}
        for content in getattr(message, "contents", None) or []
        if getattr(content, "type", None) == "function_call"
    ]


def _tool_results(message: Any) -> list[dict]:
    return [
        {"call_id": content.call_id, "result": content.result}
        for content in getattr(message, "contents", None) or []
        if getattr(content, "type", None) == "function_result"
    ]


def _has_text(message: Any) -> bool:
    return bool(getattr(message, "text", None))


def _dump_messages(messages: Any) -> str:
    dumped = []
    for message in messages:
        entry = {
            "role": getattr(message, "role", None),
            "text": getattr(message, "text", None),
            "tool_calls": _tool_calls(message),
            "tool_results": _tool_results(message),
        }
        dumped.append({k: v for k, v in entry.items() if v})
    return json.dumps(dumped, indent=2, default=str)
