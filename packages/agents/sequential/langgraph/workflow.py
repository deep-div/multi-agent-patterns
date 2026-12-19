import atexit
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, NotRequired

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from packages.integrations.shared.citations import get_citation_record, reset_citations

from .content_agent import content_agent
from .news_agent import news_agent
from .travel_agent import travel_agent

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so the same
# raw conversation_id used against two different frameworks must not collide
# in the checkpointer's thread_id namespace.
_THREAD_PREFIX = "langgraph:sequential:"

# Progress labels shown while each fixed pipeline stage is running. Unlike
# the supervisor pattern, there's no router model deciding what to call —
# the stages below always run in this order, so labels key off node names
# rather than tool names.
NODE_LABELS = {
    "news_agent": "Checking the news",
    "content_agent": "Researching books & papers",
    "travel_agent": "Checking flights & restaurants",
}


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


class SequentialState(MessagesState):
    """Each pipeline stage writes only its own key, so the parallel
    news_agent/content_agent fan-out never races on the same field —
    travel_agent then reads both as context for its own answer."""

    news_result: NotRequired[dict]
    content_result: NotRequired[dict]
    travel_result: NotRequired[dict]


def _latest_user_text(messages: list) -> str:
    for message in reversed(messages):
        role = message.get("role") if isinstance(message, dict) else getattr(message, "type", None)
        if role in ("user", "human"):
            content = message.get("content") if isinstance(message, dict) else message.content
            return content
    return ""


async def _invoke(agent, query: str) -> dict:
    # Must always return rather than raise: news_agent and content_agent run
    # as parallel graph branches that both feed travel_agent — one raising
    # would abort its branch and leave travel_agent without that context.
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": query}]},
            config={"tags": ["sub_agent_internal"]},
        )
        structured = result["structured_response"]
        return {"answer": structured.answer, "cite_ids": structured.cite_ids}
    except Exception as exc:
        return {"answer": f"This agent failed to produce an answer: {exc}", "cite_ids": []}


def _compose_final_text(*results: dict) -> str:
    """travel_result's prose is the answer; cite_ids from every stage (not
    just travel_agent's own) are resolved into a trailing source list, since
    travel_agent only sees news/content's prose, not their raw cite_ids."""
    answer = results[0].get("answer", "")
    cite_ids, seen = [], set()
    for result in results:
        for cite_id in result.get("cite_ids") or []:
            if cite_id not in seen:
                seen.add(cite_id)
                cite_ids.append(cite_id)

    links = []
    for index, cite_id in enumerate(cite_ids, start=1):
        record = get_citation_record(cite_id)
        if record and record.get("url"):
            links.append(f"[[{index}]]({record['url']})")
    if links:
        answer = f"{answer}\n\nSources: {' '.join(links)}"
    return answer


async def _call_news_agent(state: SequentialState, config: RunnableConfig) -> dict:
    query = _latest_user_text(state["messages"])
    return {"news_result": await _invoke(news_agent, query)}


async def _call_content_agent(state: SequentialState, config: RunnableConfig) -> dict:
    query = _latest_user_text(state["messages"])
    return {"content_result": await _invoke(content_agent, query)}


async def _call_travel_agent(state: SequentialState, config: RunnableConfig) -> dict:
    query = _latest_user_text(state["messages"])
    news_result = state.get("news_result") or {}
    content_result = state.get("content_result") or {}
    composite_query = (
        f"{query}\n\n"
        f"--- Context already gathered by the news agent ---\n"
        f"{news_result.get('answer', '(no relevant news found)')}\n\n"
        f"--- Context already gathered by the content agent (books/papers/reports) ---\n"
        f"{content_result.get('answer', '(nothing relevant found)')}"
    )
    travel_result = await _invoke(travel_agent, composite_query)
    final_text = _compose_final_text(travel_result, news_result, content_result)
    return {
        "travel_result": travel_result,
        "messages": [{"role": "assistant", "content": final_text}],
    }


graph_builder = StateGraph(SequentialState)
graph_builder.add_node("news_agent", _call_news_agent)
graph_builder.add_node("content_agent", _call_content_agent)
graph_builder.add_node("travel_agent", _call_travel_agent)
# Fan-out: news_agent and content_agent both start from START and run
# concurrently. Fan-in: travel_agent only runs once both have finished.
graph_builder.add_edge(START, "news_agent")
graph_builder.add_edge(START, "content_agent")
graph_builder.add_edge("news_agent", "travel_agent")
graph_builder.add_edge("content_agent", "travel_agent")
graph_builder.add_edge("travel_agent", END)

_conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5)
atexit.register(_conn.close)
checkpointer = SqliteSaver(_conn)

workflow = graph_builder.compile(checkpointer=checkpointer)

_async_conn: aiosqlite.Connection | None = None
_async_workflow = None


async def _get_async_workflow():
    global _async_conn, _async_workflow
    if _async_workflow is None:
        _async_conn = await aiosqlite.connect(DB_PATH)
        async_checkpointer = AsyncSqliteSaver(_async_conn)
        _async_workflow = graph_builder.compile(checkpointer=async_checkpointer)
    return _async_workflow


def run(query: str, conversation_id: str) -> str:
    reset_citations()
    config = {"configurable": {"thread_id": _thread_id(conversation_id)}}
    result = workflow.invoke({"messages": [{"role": "user", "content": query}]}, config)
    return result["messages"][-1].content


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream progress labels as each fixed pipeline stage starts, then the
    final composed answer once travel_agent (the fan-in stage) completes.

    Every stage is forced into structured JSON output (response_format=
    SubAgentAnswer), so there's no free-form prose to token-stream the way
    the supervisor pattern streams its router model's own text — the best
    available signal here is node-level progress, not token deltas.
    """
    reset_citations()
    config = {"configurable": {"thread_id": _thread_id(conversation_id)}}
    async_workflow = await _get_async_workflow()
    seen_nodes: set[str] = set()

    async for event in async_workflow.astream_events(
        {"messages": [{"role": "user", "content": query}]}, config, version="v2"
    ):
        if event["event"] != "on_chain_start":
            continue
        node_name = event.get("metadata", {}).get("langgraph_node")
        if node_name in NODE_LABELS and node_name not in seen_nodes:
            seen_nodes.add(node_name)
            yield {"type": "tool_call", "value": NODE_LABELS[node_name]}

    final_state = await async_workflow.aget_state(config)
    answer = final_state.values["messages"][-1].content
    yield {"type": "text", "value": answer}
    yield {"type": "final", "value": {"answer": answer}}
