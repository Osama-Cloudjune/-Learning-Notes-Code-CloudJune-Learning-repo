# 11. Persistence

## Theory
Persistence = workflow ki state save karna aur baad mein wapas laana.

- **Checkpointer** har **super-step** par state ka snapshot (**checkpoint**) save karta hai.
- **thread_id** se alag runs alag rehte hain.
- Parallel nodes ek hi super-step mein gine jaate hain.

**4 fayde:** short-term memory, fault tolerance (crash ke baad resume), human-in-the-loop, time travel (purane checkpoint se replay ya fork).

| Checkpointer | Storage | Use |
|---|---|---|
| InMemorySaver | RAM | demo |
| SqliteSaver | file | prototype |
| PostgresSaver / Redis | server | production |

## Diagram
```mermaid
flowchart LR
  S((START)) --> C0[(cp0)] --> A[joke] --> C1[(cp1)] --> B[explain] --> C2[(cp2)]
  C1 -. time travel .-> B
```

## Short code
```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

class J(TypedDict):
    topic: str; joke: str; explain: str

g = StateGraph(J)
g.add_node("make_joke", lambda s: {"joke": f"Joke on {s['topic']}"})
g.add_node("explain_joke", lambda s: {"explain": f"Because: {s['joke']}"})
g.add_edge(START, "make_joke")
g.add_edge("make_joke", "explain_joke")
g.add_edge("explain_joke", END)
app = g.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "1"}}
app.invoke({"topic": "pizza"}, cfg)
print(app.get_state(cfg).values)                  # latest
history = list(app.get_state_history(cfg))        # naya pehle

old = next(h for h in history if h.next == ("explain_joke",))
print(app.invoke(None, old.config))               # time travel: replay
new_cfg = app.update_state(old.config, {"joke": "Naya joke"})
print(app.invoke(None, new_cfg))                  # fork
```
**Crash resume:** same `thread_id` ke saath `app.invoke(None, cfg)`.
