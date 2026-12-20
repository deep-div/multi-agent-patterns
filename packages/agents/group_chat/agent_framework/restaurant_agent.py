from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_restaurants

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

RESTAURANT_AGENT_PROMPT = (
    "You are the restaurant agent. You help with questions about "
    "restaurants — cuisines, dishes, vegetarian options, and locations. "
    "Use the search_restaurants tool to look up restaurants before "
    "answering; reason about which queries to run, call the tool, then "
    "answer from the results. If the dataset has nothing relevant, say so "
    "instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

RESTAURANT_AGENT_TOOLS = [search_restaurants]

# Agent is a react loop between LLM and tool in Agent Framework
restaurant_agent = Agent(
    client=chat_client,
    instructions=RESTAURANT_AGENT_PROMPT,
    tools=RESTAURANT_AGENT_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("restaurant_agent"),
    ],
    name="restaurant_agent",
)
