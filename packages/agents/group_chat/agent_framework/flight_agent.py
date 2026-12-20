from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_flights

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

FLIGHT_AGENT_PROMPT = (
    "You are the flight agent. You help with flight-related questions — "
    "routes, airlines, schedules, layovers, aircraft, and flight status. "
    "Use the search_flights tool to look up flights before answering; "
    "reason about which queries to run, call the tool, then answer from "
    "the results. If the dataset has nothing relevant, say so instead of "
    "guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

FLIGHT_AGENT_TOOLS = [search_flights]

# Agent is a react loop between LLM and tool in Agent Framework
flight_agent = Agent(
    client=chat_client,
    instructions=FLIGHT_AGENT_PROMPT,
    tools=FLIGHT_AGENT_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("flight_agent"),
    ],
    name="flight_agent",
)
