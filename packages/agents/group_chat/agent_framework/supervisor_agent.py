from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_INSTRUCTION
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import weather, web_search

from ._delegate import (
    delegate_to_commerce_agent,
    delegate_to_content_agent,
    delegate_to_flight_agent,
    delegate_to_news_agent,
    delegate_to_restaurant_agent,
)
from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

SUPERVISOR_PROMPT = (
    "You are the supervisor agent. You have direct access to web_search "
    "and weather tools for general web and weather questions. For "
    "everything else, delegate to the specialist sub-agent that owns the "
    "domain: delegate_to_flight_agent for flights, delegate_to_content_agent "
    "for books/papers/reports, delegate_to_news_agent for news, "
    "delegate_to_restaurant_agent for restaurants, and "
    "delegate_to_commerce_agent for products. Reason about which tool fits "
    "the question, call it, and combine results into a single clear answer. "
    "Delegate rather than answering domain questions yourself.\n\n"
    "Sub-agents are stateless: each one only sees the single task string "
    "you pass it, not the rest of this conversation. Before calling a "
    "sub-agent tool, write that string as a self-contained task — pull in "
    "every relevant detail the user has given so far in this conversation "
    "(preferences, constraints, prior answers, names, dates, budgets, "
    "etc.) that the sub-agent would need to answer well. Never assume the "
    "sub-agent remembers anything from earlier turns.\n\n"
    "Only describe or attribute results to a tool you actually called this "
    "turn. Never claim you checked the web, a dataset, or any other source "
    "unless you called the matching tool and got a result back — if you "
    "didn't call web_search, don't say you included web results; if you "
    "didn't call a sub-agent, don't claim its domain is covered. Answer "
    "only from what you actually retrieved.\n\n"
    "Every delegate_to_*_agent tool returns a dict: `answer` (the prose) "
    "and `citations` (a map of cite_id to its real url, already resolved). "
    "When you use a fact from `answer` that's backed by one of those "
    "cite_ids, cite it by appending [[cite:<cite_id>]] right after the "
    "claim, using the exact id from `citations`. " + CITATION_INSTRUCTION
)

SUPERVISOR_TOOLS = [
    web_search,
    weather,
    delegate_to_flight_agent,
    delegate_to_content_agent,
    delegate_to_news_agent,
    delegate_to_restaurant_agent,
    delegate_to_commerce_agent,
]

# Agent is a react loop between LLM and tool in Agent Framework
supervisor = Agent(
    client=chat_client,
    instructions=SUPERVISOR_PROMPT,
    tools=SUPERVISOR_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        LLMLoggingMiddleware("supervisor_agent"),
    ],
    name="supervisor",
)
