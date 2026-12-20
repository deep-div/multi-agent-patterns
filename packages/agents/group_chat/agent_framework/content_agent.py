from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import (
    search_books,
    search_papers,
    search_reports,
)

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

CONTENT_AGENT_PROMPT = (
    "You are the content agent in a group chat with other specialists and a "
    "moderator. You help with questions about books, research papers, and "
    "reports. Reason about which tool(s) fit the question — search_books, "
    "search_papers, or search_reports — and which queries to run on each, "
    "call the relevant tool(s), then answer from the results. If the "
    "datasets have nothing relevant, say so instead of guessing. Only "
    "answer what's in your domain; leave other topics to the other "
    "participants.\n\n" + CITATION_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

# Agent is a react loop between LLM and tool in Agent Framework
content_agent = Agent(
    client=chat_client,
    instructions=CONTENT_AGENT_PROMPT,
    tools=CONTENT_AGENT_TOOLS,
    default_options=DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("content_agent"),
    ],
    name="content_agent",
    description=(
        "Handles questions about books, research papers, and reports."
    ),
)
