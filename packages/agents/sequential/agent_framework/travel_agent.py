from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_flights, search_restaurants

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

TRAVEL_AGENT_PROMPT = (
    "You are the travel agent, the final step in a trip-planning pipeline. "
    "You help with flights and restaurants — routes, airlines, schedules, "
    "layovers, aircraft, flight status, cuisines, dishes, vegetarian "
    "options, and locations. Use search_flights and search_restaurants to "
    "look things up before answering; reason about which queries to run on "
    "each, call the relevant tool(s), then answer from the results. If the "
    "datasets have nothing relevant, say so instead of guessing.\n\n"
    "Your input also includes research already gathered earlier in the "
    "pipeline by a news agent and a content agent (books/papers/reports). "
    "Weave their relevant findings into your answer alongside your own "
    "flight/restaurant results — e.g. a news item affecting travel plans, "
    "or background reading worth mentioning — but never invent findings "
    "they didn't actually report, and don't repeat irrelevant parts of "
    "their research.\n\n" + CITATION_FIELD_INSTRUCTION
)

TRAVEL_AGENT_TOOLS = [search_flights, search_restaurants]

# Agent is a react loop between LLM and tool in Agent Framework
travel_agent = Agent(
    client=chat_client,
    instructions=TRAVEL_AGENT_PROMPT,
    tools=TRAVEL_AGENT_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        LLMLoggingMiddleware("travel_agent"),
    ],
    name="travel_agent",
)
