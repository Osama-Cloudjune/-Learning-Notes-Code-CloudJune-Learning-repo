# 4. Memory

## The problem
Model API calls are typically stateless. After "Who is Narendra Modi?", the question "How old is he?" makes sense only if the earlier messages are sent again.

Memory means **storing history and supplying the relevant part to the next call**.

## Classic memory types (concepts)
| Type | Keeps | Trade-off |
|---|---|---|
| ConversationBufferMemory | Everything | Simple, grows without limit |
| ConversationBufferWindowMemory | Last *k* turns | Cheap, forgets old facts |
| ConversationSummaryMemory | A summary | Compact, can lose detail |
| Summary buffer | Summary + recent messages | Balanced |

These classes are deprecated and live in `langchain-classic`.

## Current short-term memory: checkpointer
```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
agent = create_agent("openai:gpt-4.1-mini", tools=[], checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "user-1"}}

agent.invoke({"messages": [{"role": "user", "content": "My name is Asha."}]}, config)
out = agent.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
print(out["messages"][-1].content)
```
Each `thread_id` is a separate conversation. `InMemorySaver` is lost on restart, so use a database-backed checkpointer in production.

## Keeping history small
```python
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    "openai:gpt-4.1-mini",
    tools=[],
    checkpointer=InMemorySaver(),
    middleware=[SummarizationMiddleware(
        model="openai:gpt-4.1-mini",
        trigger=("tokens", 4000),
        keep=("messages", 10),
    )],
)
```

## Short-term vs long-term
- **Short-term:** messages within one thread (checkpointer).
- **Long-term:** facts kept across threads, such as preferences (LangGraph **Store**).

## Good practice
- Keep each user's threads separate and authorised.
- Do not store secrets unnecessarily; allow deletion.
- Long history raises cost and latency.

## Interview questions
1. **Does the model remember by itself?** A plain call does not; the application or service supplies history.
2. **Buffer vs window vs summary?** All messages, recent messages, or condensed messages.
