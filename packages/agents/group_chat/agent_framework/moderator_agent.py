from agent_framework import Agent

from packages.integrations.agent_framework.openai import chat_client, STREAMING_DEFAULT_OPTIONS

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, RunIterationScope

# This agent is the orchestrator for a GroupChatBuilder group chat: on every
# round it is asked (by the agent_framework_orchestrations machinery) to
# decide {terminate, reason, next_speaker, final_message} given the shared
# conversation so far. It never answers domain questions itself and never
# calls tools — it only routes between participants and decides when the
# conversation is done.
MODERATOR_PROMPT = (
    "You are the moderator of a group chat between specialist agents: "
    "web_agent (general web search and weather), flight_agent "
    "(flights), content_agent (books/papers/reports), news_agent (news), "
    "restaurant_agent (restaurants), and commerce_agent (products).\n\n"
    "On each turn, pick the single specialist whose domain best matches "
    "what the user still needs answered, and send them there. Don't "
    "re-route to a specialist that has already answered the relevant part "
    "of the question in this conversation. If the user's question spans "
    "multiple domains, route to them one at a time across turns rather "
    "than expecting one agent to cover everything.\n\n"
    "Terminate once every part of the user's question has been covered by "
    "the specialists that already spoke. When you terminate, write "
    "final_message as a single clear answer that combines what the "
    "specialists said, preserving any [[cite:<id>]] markers exactly as "
    "they appeared in their messages — do not invent citations or drop "
    "existing ones."
)

# Agent is a react loop between LLM and tool in Agent Framework
moderator = Agent(
    client=chat_client,
    instructions=MODERATOR_PROMPT,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        LLMLoggingMiddleware("moderator_agent"),
    ],
    name="moderator",
)
