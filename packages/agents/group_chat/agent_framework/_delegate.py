from agent_framework import tool

from packages.integrations.shared.citations import get_citation_record

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent


async def _delegate(agent, query: str) -> dict:
    """Must always return rather than raise: this runs as a tool call
    alongside other parallel tool calls in the supervisor's turn. Agent
    Framework executes a batch of tool calls concurrently — one tool raising
    can abort the batch before the *other* calls' results are ever recorded,
    leaving their tool_call_ids permanently unanswered and the next model
    call rejected by the API."""
    try:
        result = await agent.run(query)
        structured = result.value
        return {
            "answer": structured.answer,
            "citations": {
                cite_id: record
                for cite_id in structured.cite_ids
                if (record := get_citation_record(cite_id)) is not None
            },
        }
    except Exception as exc:
        return {"answer": f"This sub-agent failed to produce an answer: {exc}", "citations": {}}


@tool
async def delegate_to_flight_agent(query: str) -> dict:
    """Delegate a flight-related question to the flight agent."""
    return await _delegate(flight_agent, query)


@tool
async def delegate_to_content_agent(query: str) -> dict:
    """Delegate a question about books, papers, or reports to the content agent."""
    return await _delegate(content_agent, query)


@tool
async def delegate_to_news_agent(query: str) -> dict:
    """Delegate a news-related question to the news agent."""
    return await _delegate(news_agent, query)


@tool
async def delegate_to_restaurant_agent(query: str) -> dict:
    """Delegate a restaurant-related question to the restaurant agent."""
    return await _delegate(restaurant_agent, query)


@tool
async def delegate_to_commerce_agent(query: str) -> dict:
    """Delegate a product/commerce-related question to the commerce agent."""
    return await _delegate(commerce_agent, query)
