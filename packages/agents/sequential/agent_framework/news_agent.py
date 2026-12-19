from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_news, web_search

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

NEWS_AGENT_PROMPT = (
    "You are the news agent. You help with questions about news stories — "
    "headlines, topics, sources, and recency. Use the search_news tool to "
    "look up news before answering; if the news dataset has nothing "
    "relevant or the question needs current real-world information outside "
    "it, fall back to web_search. Reason about which queries to run, call "
    "the tool(s), then answer from the results. If neither source has "
    "anything relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news, web_search]

# Agent is a react loop between LLM and tool in Agent Framework
news_agent = Agent(
    client=chat_client,
    instructions=NEWS_AGENT_PROMPT,
    tools=NEWS_AGENT_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("news_agent"),
    ],
    name="news_agent",
)
