from langchain.agents import create_agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import (
    search_books,
    search_papers,
    search_reports,
)

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, SubAgentAnswer

CONTENT_AGENT_PROMPT = (
    "You are the content agent. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit "
    "the question — search_books, search_papers, or "
    "search_reports — and which queries to run on each, call the relevant "
    "tool(s), then answer from the results. If the datasets have nothing "
    "relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

# Create agent is a react loop between LLM and tool in langgraph
content_agent = create_agent(
    model=llm,
    tools=CONTENT_AGENT_TOOLS,
    system_prompt=CONTENT_AGENT_PROMPT,
    response_format=SubAgentAnswer,
    middleware=[
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("content_agent"),
    ],
    name="content_agent",
)
