import asyncio
from typing import Literal

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import StreamingResponse

from packages.core.logger import logger
from packages.agents.group_chat.agent_framework.workflow import stream as agent_framework_group_chat_stream
from packages.agents.hierarchical.agent_framework.workflow import stream as agent_framework_hierarchical_stream
from packages.agents.hierarchical.langgraph.workflow import stream as langgraph_hierarchical_stream
from packages.agents.sequential.agent_framework.workflow import stream as agent_framework_sequential_stream
from packages.agents.sequential.langgraph.workflow import stream as langgraph_sequential_stream
from packages.agents.supervisor.agent_framework.workflow import stream as agent_framework_supervisor_stream
from packages.agents.supervisor.autogen.workflow import stream as autogen_supervisor_stream
from packages.agents.supervisor.crewai.workflow import stream as crewai_supervisor_stream
from packages.agents.supervisor.google_adk.workflow import stream as google_adk_supervisor_stream
from packages.agents.supervisor.langgraph.workflow import stream as langgraph_supervisor_stream
from packages.agents.swarm.agent_framework.workflow import stream as agent_framework_swarm_stream
from packages.agents.swarm.autogen.workflow import stream as autogen_swarm_stream
from packages.agents.swarm.langgraph.workflow import stream as langgraph_swarm_stream

from .schema import StreamEvent

router = APIRouter(prefix="/chat", tags=["chat"])

# Nested by framework so adding a new framework is just a new top-level key,
# without touching the patterns already registered under existing ones.
STREAMERS = {
    "langgraph": {
        "supervisor": langgraph_supervisor_stream,
        "swarm": langgraph_swarm_stream,
        "hierarchical": langgraph_hierarchical_stream,
        "sequential": langgraph_sequential_stream,
    },
    "autogen": {
        "supervisor": autogen_supervisor_stream,
        "swarm": autogen_swarm_stream,
    },
    "crewai": {
        "supervisor": crewai_supervisor_stream,
    },
    "agent_framework": {
        "supervisor": agent_framework_supervisor_stream,
        "swarm": agent_framework_swarm_stream,
        "hierarchical": agent_framework_hierarchical_stream,
        "sequential": agent_framework_sequential_stream,
        "group_chat": agent_framework_group_chat_stream,
    },
    "google_adk": {
        "supervisor": google_adk_supervisor_stream,
    },
}


@router.post("/stream")
async def stream_chat(
    query: str = Form(...),
    conversation_id: str = Form(...),
    framework: Literal["langgraph", "autogen", "crewai", "agent_framework", "google_adk"] = Form("langgraph"),
    pattern: Literal["supervisor", "swarm", "hierarchical", "sequential", "group_chat"] = Form("supervisor"),
):
    """Stream the selected framework/pattern's reply as Server-Sent Events."""
    patterns = STREAMERS.get(framework)
    agent_stream = patterns.get(pattern) if patterns else None
    if agent_stream is None:
        logger.error(
            "Chat stream configuration failed: framework=%s pattern=%s conversation_id=%s",
            framework,
            pattern,
            conversation_id,
        )
        raise HTTPException(
            status_code=400,
            detail=f"No '{pattern}' pattern registered for framework '{framework}'.",
        )

    async def event_source():
        queue: asyncio.Queue = asyncio.Queue()
        _SENTINEL = object()

        async def produce():
            try:
                async for event in agent_stream(query, conversation_id):
                    await queue.put(event)
            except Exception:
                logger.error(
                    "Chat stream failed: framework=%s pattern=%s conversation_id=%s query=%s",
                    framework,
                    pattern,
                    conversation_id,
                    query,
                    exc_info=True,
                )
                await queue.put(_SENTINEL)
                raise
            else:
                await queue.put(_SENTINEL)

        task = asyncio.ensure_future(produce())
        task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

        try:
            while True:
                item = await asyncio.shield(queue.get())
                if item is _SENTINEL:
                    break
                yield f"data: {StreamEvent.from_raw(item).model_dump_json()}\n\n"
        except Exception:
            logger.error(
                "Chat stream consumer failed: framework=%s pattern=%s conversation_id=%s query=%s",
                framework,
                pattern,
                conversation_id,
                query,
                exc_info=True,
            )
            raise
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
