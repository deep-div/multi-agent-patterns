from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_news

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

NEWS_AGENT_PROMPT = (
    "You are the news agent in a group chat with other specialists and a "
    "moderator. You help with questions about news stories — headlines, "
    "topics, sources, and recency. Use the search_news tool to look up news "
    "before answering; reason about which queries to run, call the tool, "
    "then answer from the results. If the dataset has nothing relevant, say "
    "so instead of guessing. Only answer what's in your domain; leave "
    "other topics to the other participants.\n\n" + CITATION_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news]

# Agent is a react loop between LLM and tool in Agent Framework
news_agent = Agent(
    client=chat_client,
    instructions=NEWS_AGENT_PROMPT,
    tools=NEWS_AGENT_TOOLS,
    default_options=DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("news_agent"),
    ],
    name="news_agent",
    description="Handles news questions: headlines, topics, sources, and recency.",
)
