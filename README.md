# Agentic Design Patterns
An interactive multi-agent chat application for exploring common agent orchestration patterns across modern AI frameworks. The project exposes a streaming FastAPI backend and a React chat interface where you can compare how the same task is handled by different patterns and frameworks.

## Key Features
- **Multiple orchestration patterns:** Supervisor, swarm, hierarchical, and sequential workflows.
- **Framework comparisons:** Implementations for LangGraph, AutoGen, CrewAI, Microsoft Agent Framework, and Google ADK.
- **Streaming responses:** Chat replies, reasoning events, tool activity, and final answers are streamed to the UI with Server-Sent Events.
- **Specialized agents:** Travel, flights, restaurants, commerce, news, web search, and content agents.
- **Conversation state:** Conversation IDs are used to preserve workflow state across messages.
- **Retrieval and ingestion:** Local datasets for flights, books, news, restaurants, reports, products, and papers can be indexed for search.
- **Observability middleware:** Agent calls, responses, iteration limits, and tool-call behavior are logged consistently.
- **Responsive chat UI:** React/Vite frontend with conversation history, Markdown rendering, thinking blocks, and light/dark themes.

**Demo**


**New Chat**

![New chat](assets/image-1.png)

**Streaming Response**

![Streaming response](assets/image-2.png)
