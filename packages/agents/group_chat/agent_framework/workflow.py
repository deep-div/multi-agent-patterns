import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
from agent_framework import AgentResponse, AgentResponseUpdate, Message
from agent_framework_orchestrations import GroupChatBuilder

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .moderator_agent import moderator
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent
from .web_agent import web_agent

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so this
# module keeps its own table (other frameworks store a different shape of
# history) and prefixes the key so the same raw conversation_id used against
# another framework can't collide here.
_THREAD_PREFIX = "agent_framework:group_chat:"

_INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS agent_framework_group_chat_conversations ("
    "conversation_id TEXT PRIMARY KEY, messages TEXT NOT NULL)"
)

_PARTICIPANTS = [web_agent, flight_agent, content_agent, news_agent, restaurant_agent, commerce_agent]
_MAX_ROUNDS = 6


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


async def _load_messages(conversation_id: str) -> list[Message]:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        cursor = await db.execute(
            "SELECT messages FROM agent_framework_group_chat_conversations WHERE conversation_id = ?",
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
            "INSERT INTO agent_framework_group_chat_conversations (conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        await db.commit()


def _build_group_chat():
    """Build a fresh workflow per call. The orchestrator and participant
    executors carry per-run state (round index, accumulated conversation),
    and a Workflow instance refuses a second concurrent run, so a
    module-level singleton would leak state across conversations/turns."""
    return GroupChatBuilder(
        participants=_PARTICIPANTS,
        orchestrator_agent=moderator,
        max_rounds=_MAX_ROUNDS,
    ).build()


def _final_message(outputs: list[Any]) -> Message:
    """The moderator is the only designated output of the group chat (specialist
    turns stay internal), and it yields exactly one completion when it
    terminates — this is the moderator's own final_message, already
    synthesized from whatever the specialists said this run.

    The orchestrator's _yield_completion picks the shape based on whether the
    *workflow* run is streaming, not whether the moderator's own call was:
    AgentResponse for workflow.run(..., stream=False), AgentResponseUpdate
    (one full chunk, not token deltas) for workflow.run(..., stream=True) —
    so both must be handled or every streaming call raises here."""
    for output in reversed(outputs):
        if isinstance(output, AgentResponse) and output.messages:
            return output.messages[-1]
        if isinstance(output, AgentResponseUpdate) and output.contents:
            return Message(
                role=output.role or "assistant",
                contents=list(output.contents),
                author_name=output.author_name,
            )
    raise RuntimeError("Group chat completed without the moderator yielding a final message.")


async def run(query: str, conversation_id: str) -> str:
    history = await _load_messages(conversation_id)
    history.append(Message("user", [query]))
    workflow = _build_group_chat()
    result = await workflow.run(history)
    final = _final_message(result.get_outputs())
    await _save_messages(conversation_id, [*history, final])
    return final.text


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the moderator's final answer text, citation markers already
    resolved to real links, then a final event with the fully collected
    answer. Specialist turns are never surfaced to the caller — they stay
    internal to the group chat and only shape what the moderator writes.

    Note: unlike the old single-agent supervisor, this doesn't stream the
    moderator's own tokens incrementally — the orchestrator resolves the
    moderator's structured {terminate, next_speaker, final_message} output
    in one non-streaming call, so final_message arrives as a single chunk
    rather than token-by-token."""
    reset_citations()
    history = await _load_messages(conversation_id)
    history.append(Message("user", [query]))
    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []

    workflow = _build_group_chat()
    response_stream = workflow.run(history, stream=True)
    async for event in response_stream:
        if event.type != "output" or not isinstance(event.data, AgentResponseUpdate):
            continue
        delta = event.data.text
        if not delta:
            continue
        text = buffer.feed(delta)
        if text:
            answer_parts.append(text)
            yield {"type": "text", "value": text}

    text = buffer.flush()
    if text:
        answer_parts.append(text)
        yield {"type": "text", "value": text}

    final_result = await response_stream.get_final_response()
    final = _final_message(final_result.get_outputs())
    await _save_messages(conversation_id, [*history, final])

    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
