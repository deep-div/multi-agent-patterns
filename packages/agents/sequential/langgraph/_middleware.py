import json
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from packages.core.logger import logger

_MESSAGE_FIELDS = ("type", "name", "content", "tool_calls")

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


class LLMLoggingMiddleware(AgentMiddleware):
    """Logs every LLM request and response made by the agent, including which
    agent is running and any tool calls it made."""

    def __init__(self, agent_name: str) -> None:
        super().__init__()
        self.agent_name = agent_name

    def wrap_model_call(self, request, handler):
        self._log_request(request)
        response = handler(request)
        self._log_response(response)
        return response

    async def awrap_model_call(self, request, handler):
        self._log_request(request)
        response = await handler(request)
        self._log_response(response)
        return response

    def _log_request(self, request) -> None:
        logger.info(json.dumps({
            "event": "LLM request",
            "messages": json.loads(_dump_messages(request.messages)),
        }, default=str))

    def _log_response(self, response) -> None:
        response_tool_calls = [
            {"name": tc["name"], "args": tc["args"]}
            for message in response.result
            for tc in getattr(message, "tool_calls", None) or []
        ]
        has_text = any(_has_text(getattr(message, "content", None)) for message in response.result)
        if has_text or not response_tool_calls:
            logger.info(json.dumps({
                "event": "LLM response",
                "agent": self.agent_name,
                "response_type": "final",
                "messages": json.loads(_dump_messages(response.result)),
            }, default=str))
        for tc in response_tool_calls:
            logger.info(json.dumps({
                "event": "LLM response tool call",
                "agent": self.agent_name,
                "name": tc["name"],
                "args": tc["args"],
            }, default=str))


class _IterationState(AgentState):
    run_iteration_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


class MaxIterationsMiddleware(AgentMiddleware):
    """Caps the agent's reasoning loop at max_iterations model calls per run.

    On the last allowed iteration, tools are stripped from the model request so
    the model can't call another tool and is forced to answer with whatever it
    has gathered so far, instead of being cut off mid-task.
    """

    state_schema = _IterationState

    def __init__(self, max_iterations: int) -> None:
        super().__init__()
        self.max_iterations = max_iterations

    def wrap_model_call(self, request, handler):
        request = self._maybe_strip_tools(request)
        return handler(request)

    async def awrap_model_call(self, request, handler):
        request = self._maybe_strip_tools(request)
        return await handler(request)

    def _maybe_strip_tools(self, request):
        iteration = request.state.get("run_iteration_count", 0)
        if iteration >= self.max_iterations - 1:
            return request.override(tools=[], tool_choice=None)
        return request

    def after_model(self, state: _IterationState, runtime: Runtime) -> dict[str, Any] | None:
        return {"run_iteration_count": state.get("run_iteration_count", 0) + 1}



class DisableParallelToolCallsMiddleware(AgentMiddleware):
    """Forces parallel_tool_calls=False whenever a handoff tool (transfer_to_*)
    is in the active toolset.

    A handoff tool returns a Command(graph=Command.PARENT, ...) that jumps
    straight to the peer agent's node, carrying only its own update. If the
    model calls a handoff tool in parallel with a normal tool in the same
    turn, the normal tool's ToolMessage is computed concurrently and never
    makes it into the handoff's update (the handoff tool has no visibility
    into sibling results) — it gets silently dropped, leaving that tool_call
    permanently unanswered and the next model call rejected by the API with
    'No tool output found for function call ...'. This is a structural
    limitation of Command(graph=Command.PARENT), not something fixable in the
    handoff tool itself, so parallel calls must never be offered to the model
    when a handoff tool is available.
    """

    def wrap_model_call(self, request, handler):
        return handler(self._maybe_disable_parallel(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._maybe_disable_parallel(request))

    def _maybe_disable_parallel(self, request):
        if any(getattr(t, "name", "").startswith("transfer_to_") for t in request.tools):
            return request.override(
                model_settings={**request.model_settings, "parallel_tool_calls": False}
            )
        return request


def _has_text(content: Any) -> bool:
    """True if content carries actual answer text, not just reasoning or
    function_call blocks. Plain chat-completions content is a str; Responses
    API content (output_version='responses/v1') is a list of typed blocks."""
    if isinstance(content, str):
        return bool(content)
    for block in content or []:
        if block.get("type") == "text" and block.get("text"):
            return True
    return False


def _dump_messages(messages) -> str:
    dumped = [
        {k: v for k, v in m.model_dump().items() if k in _MESSAGE_FIELDS and v}
        for m in messages
    ]
    return json.dumps(dumped, indent=2, default=str)
