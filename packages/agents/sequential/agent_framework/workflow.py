import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
from agent_framework import Message

from packages.integrations.shared.citations import get_citation_record, reset_citations

from .content_agent import content_agent
from .news_agent import news_agent
from .travel_agent import travel_agent

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so this
# module keeps its own table (other frameworks store a different shape of
# history) and prefixes the key so the same raw conversation_id used against
# another framework can't collide here.
_THREAD_PREFIX = "agent_framework:sequential:"

_INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS agent_framework_sequential_conversations ("
    "conversation_id TEXT PRIMARY KEY, messages TEXT NOT NULL)"
)

# Progress labels shown while each fixed pipeline stage runs. Unlike the
# supervisor pattern, there's no router model deciding what to call — the
# stages below always run in this order (news/content in parallel, then
# travel), so labels are emitted as each stage is kicked off rather than
# derived from which tool a router chose to call.
NODE_LABELS = {
    "news_agent": "Checking the news",
    "content_agent": "Researching books & papers",
    "travel_agent": "Checking flights & restaurants",
}


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


async def _load_messages(conversation_id: str) -> list[Message]:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        cursor = await db.execute(
            "SELECT messages FROM agent_framework_sequential_conversations WHERE conversation_id = ?",
            (_thread_id(conversation_id),),
        )
        row = await cursor.fetchone()
    if row is None:
        return []
    return [Message.from_dict(entry) for entry in json.loads(row[0])]


async def _save_messages(conversation_id: str, messages: list[Message]) -> None:
    payload = json.dumps([m.to_dict() for m in messages])
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        await db.execute(
            "INSERT INTO agent_framework_sequential_conversations (conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        await db.commit()


async def _invoke(agent, query: str) -> dict:
    # Must always return rather than raise: news_agent and content_agent run
    # concurrently via asyncio.gather — one raising would otherwise cancel
    # the other and leave travel_agent without that stage's context.
    try:
        result = await agent.run(query)
        structured = result.value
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


def _composite_travel_query(query: str, news_result: dict, content_result: dict) -> str:
    return (
        f"{query}\n\n"
        f"--- Context already gathered by the news agent ---\n"
        f"{news_result.get('answer', '(no relevant news found)')}\n\n"
        f"--- Context already gathered by the content agent (books/papers/reports) ---\n"
        f"{content_result.get('answer', '(nothing relevant found)')}"
    )


async def run(query: str, conversation_id: str) -> str:
    reset_citations()
    history = await _load_messages(conversation_id)

    news_result, content_result = await asyncio.gather(
        _invoke(news_agent, query), _invoke(content_agent, query)
    )
    travel_result = await _invoke(
        travel_agent, _composite_travel_query(query, news_result, content_result)
    )
    final_text = _compose_final_text(travel_result, news_result, content_result)

    history.append(Message("user", [query]))
    history.append(Message("assistant", [final_text]))
    await _save_messages(conversation_id, history)
    return final_text


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream progress labels as each fixed pipeline stage starts, then the
    final composed answer once travel_agent (the fan-in stage) completes.

    Every stage is forced into structured JSON output (response_format=
    SubAgentAnswer), so there's no free-form prose to token-stream the way
    the supervisor pattern streams its router model's own text — the best
    available signal here is stage-start progress, not token deltas.
    """
    reset_citations()
    history = await _load_messages(conversation_id)

    yield {"type": "tool_call", "value": NODE_LABELS["news_agent"]}
    yield {"type": "tool_call", "value": NODE_LABELS["content_agent"]}
    news_result, content_result = await asyncio.gather(
        _invoke(news_agent, query), _invoke(content_agent, query)
    )

    yield {"type": "tool_call", "value": NODE_LABELS["travel_agent"]}
    travel_result = await _invoke(
        travel_agent, _composite_travel_query(query, news_result, content_result)
    )

    final_text = _compose_final_text(travel_result, news_result, content_result)

    history.append(Message("user", [query]))
    history.append(Message("assistant", [final_text]))
    await _save_messages(conversation_id, history)

    yield {"type": "text", "value": final_text}
    yield {"type": "final", "value": {"answer": final_text}}
