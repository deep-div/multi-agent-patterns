import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import aiosqlite
from agent_framework import Message

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so this
# module keeps its own table (other frameworks store a different shape of
# history) and prefixes the key so the same raw conversation_id used against
# another framework can't collide here.
_THREAD_PREFIX = "agent_framework:supervisor:"

_INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS agent_framework_supervisor_conversations ("
    "conversation_id TEXT PRIMARY KEY, messages TEXT NOT NULL)"
)


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


async def _load_messages(conversation_id: str) -> list[Message]:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        cursor = await db.execute(
            "SELECT messages FROM agent_framework_supervisor_conversations WHERE conversation_id = ?",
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
            "INSERT INTO agent_framework_supervisor_conversations (conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        await db.commit()


async def run(query: str, conversation_id: str) -> str:
    history = await _load_messages(conversation_id)
    history.append(Message("user", [query]))
    response = await supervisor.run(history)
    await _save_messages(conversation_id, [*history, *response.messages])
    return response.text


def _iter_text_and_reasoning(update: Any) -> Iterator[tuple[str, str]]:
    """Normalize a streamed update's contents into ('text'|'reasoning', delta)
    pairs. Agent Framework streams a flat list of Content items per update;
    text deltas carry type 'text', model reasoning carries type
    'text_reasoning'. Each segment ends with a '.done' event that re-emits
    the FULL accumulated text as one merge_mode='replace' content — skip
    those, since every piece was already streamed via the preceding
    merge_mode='append' deltas; otherwise the whole segment gets yielded a
    second time as one big chunk right after being streamed incrementally."""
    for content in getattr(update, "contents", None) or []:
        if getattr(content, "merge_mode", None) == "replace":
            continue
        content_type = getattr(content, "type", None)
        text = getattr(content, "text", None)
        if not text:
            continue
        if content_type == "text":
            yield ("text", text)
        elif content_type == "text_reasoning":
            yield ("reasoning", text)


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the supervisor's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    history = await _load_messages(conversation_id)
    history.append(Message("user", [query]))
    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []

    response_stream = supervisor.run(history, stream=True)
    async for update in response_stream:
        for kind, delta in _iter_text_and_reasoning(update):
            if kind == "reasoning":
                yield {"type": "reasoning", "value": delta}
                continue
            text = buffer.feed(delta)
            if text:
                answer_parts.append(text)
                yield {"type": "text", "value": text}

    text = buffer.flush()
    if text:
        answer_parts.append(text)
        yield {"type": "text", "value": text}

    final = await response_stream.get_final_response()
    await _save_messages(conversation_id, [*history, *final.messages])

    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
