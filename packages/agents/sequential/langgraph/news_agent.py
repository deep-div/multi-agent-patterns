from langchain.agents import create_agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import search_news, web_search

from ._middleware import LLMLoggingMiddleware, MaxIterationsMiddleware, SubAgentAnswer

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

# Create agent is a react loop between LLM and tool in langgraph
news_agent = create_agent(
    model=llm,
    tools=NEWS_AGENT_TOOLS,
    system_prompt=NEWS_AGENT_PROMPT,
    response_format=SubAgentAnswer,
    middleware=[
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("news_agent"),
    ],
    name="news_agent",
)
