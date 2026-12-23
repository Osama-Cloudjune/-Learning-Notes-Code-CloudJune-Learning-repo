# 10. LangGraph Chatbot (Memory ke saath)

## Theory
Basic chatbot: State mein `messages`, ek `chat_node`. `add_messages` reducer naye message ko jodta hai, replace nahi karta.

**Problem:** har `invoke()` fresh state se shuru hota hai. "Mera naam Nitesh hai" ke baad "Mera naam kya hai?" ka jawab nahi milega.

**Solution:** **checkpointer** + **thread_id**. Har thread ek alag conversation hai.

## Workflow
```mermaid
sequenceDiagram
  participant U as User
  participant G as Graph
  participant C as Checkpointer
  U->>G: message + thread_id
  G->>C: purani history load
  G->>G: chat_node (LLM)
  G->>C: nayi state save
  G-->>U: reply
```

## Short code (`backend.py`)
```python
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(s: ChatState):
    return {"messages": [llm.invoke(s["messages"])]}

g = StateGraph(ChatState)
g.add_node("chat_node", chat_node)
g.add_edge(START, "chat_node")
g.add_edge("chat_node", END)
chatbot = g.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "user_123"}}
    while (q := input("You: ")) != "exit":
        out = chatbot.invoke({"messages": [HumanMessage(content=q)]}, config=cfg)
        print("Bot:", out["messages"][-1].content)
```
