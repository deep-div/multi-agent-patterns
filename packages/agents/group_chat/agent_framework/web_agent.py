from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_INSTRUCTION
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import weather, web_search

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

WEB_AGENT_PROMPT = (
    "You are the web agent in a group chat with other specialists and a "
    "moderator. You handle general web questions and weather questions "
    "using the web_search and weather tools. Reason about which tool fits "
    "the question, call it, then answer from the results. Only describe or "
    "attribute results to a tool you actually called this turn; never claim "
    "you checked the web or weather unless you called the matching tool and "
    "got a result back. Only answer what's in your domain; leave other "
    "topics to the other participants.\n\n" + CITATION_INSTRUCTION
)

WEB_AGENT_TOOLS = [web_search, weather]

# Agent is a react loop between LLM and tool in Agent Framework
web_agent = Agent(
    client=chat_client,
    instructions=WEB_AGENT_PROMPT,
    tools=WEB_AGENT_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("web_agent"),
    ],
    name="web_agent",
    description="Handles general web search and weather questions.",
)
