# 4. LangChain vs LangGraph

## Theory
**LangChain** components deta hai: models, prompts, retrievers, document loaders, tools, chains. Linear flow ke liye badhiya.

**LangGraph** orchestration framework hai: workflow ko **graph** banata hai jisme branching, loops, state aur pause/resume hota hai. Ye LangChain ko replace nahi karta, uske saath use hota hai.

## 6 challenges jo LangGraph solve karta hai
| Challenge | LangChain chains mein | LangGraph mein |
|---|---|---|
| Control flow | branching/loop ke liye glue code | native edges |
| State | khud dictionary sambhalo | built-in shared state |
| Event-driven | pause/resume mushkil | checkpoint se pause/resume |
| Fault tolerance | shuru se restart | last checkpoint se resume |
| Human-in-loop | basic | dinon tak wait possible |
| Observability | glue code LangSmith mein dikhta nahi | nodes trace hote hain |

**Workflow vs Agent:** workflow mein rasta developer pehle se tay karta hai; agent mein LLM khud tay karta hai.

## Diagram
```mermaid
flowchart LR
  subgraph Chain
    a[Prompt] --> b[LLM] --> c[Parser]
  end
  subgraph Graph
    d[Generate] --> e{Approved?}
    e -- No --> d
    e -- Yes --> f[Publish]
  end
```

## Short code (jo simple chain mein natural nahi: loop)
```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class S(TypedDict):
    tries: int

g = StateGraph(S)
g.add_node("work", lambda s: {"tries": s["tries"] + 1})
g.add_edge(START, "work")
g.add_conditional_edges("work", lambda s: "work" if s["tries"] < 3 else END)
print(g.compile().invoke({"tries": 0}))   # {'tries': 3}
```
**Kab kya:** seedha, predictable flow → LangChain. Loop, approval, lamba chalne wala kaam → LangGraph.
