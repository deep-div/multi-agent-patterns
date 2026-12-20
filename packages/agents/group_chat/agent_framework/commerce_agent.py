from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_products

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

COMMERCE_AGENT_PROMPT = (
    "You are the commerce agent in a group chat with other specialists and a "
    "moderator. You help with questions about products — brands, categories, "
    "availability, and pricing. Use the search_products tool to look up "
    "products before answering; reason about which queries to run, call the "
    "tool, then answer from the results. If the dataset has nothing "
    "relevant, say so instead of guessing. Only answer what's in your "
    "domain; leave other topics to the other participants.\n\n" + CITATION_INSTRUCTION
)

COMMERCE_AGENT_TOOLS = [search_products]

# Agent is a react loop between LLM and tool in Agent Framework
commerce_agent = Agent(
    client=chat_client,
    instructions=COMMERCE_AGENT_PROMPT,
    tools=COMMERCE_AGENT_TOOLS,
    default_options=DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("commerce_agent"),
    ],
    name="commerce_agent",
    description=(
        "Handles product/commerce questions: brands, categories, "
        "availability, and pricing."
    ),
)
