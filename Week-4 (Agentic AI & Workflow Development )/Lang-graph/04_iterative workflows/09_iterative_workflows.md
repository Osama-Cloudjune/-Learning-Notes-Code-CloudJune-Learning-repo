# 9. Iterative (Looping) Workflows

## Theory
Pehla LLM output aksar average hota hai. Isliye: **Generate → Evaluate → Optimize → dobara Evaluate**, jab tak approve na ho ya limit na aa jaaye.

- Generator, Evaluator, Optimizer alag-alag LLM ho sakte hain.
- Evaluator se structured output (`approved` / `needs_improvement` + feedback) lo.
- `max_iteration` hamesha rakho, warna infinite loop.
- History rakhni ho to `Annotated[list, operator.add]`.

Loop = baad wale node se pehle wale node par edge.

## Diagram
```mermaid
flowchart LR
  S((START)) --> G[generate] --> V[evaluate]
  V -- approved ya max iteration --> E((END))
  V -- needs improvement --> O[optimize] --> V
```

## Short code (bina API key, loop samajhne ke liye)
```python
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END

class T(TypedDict):
    tweet: str
    iteration: int
    max_iteration: int
    history: Annotated[list, operator.add]

def generate(s): return {"tweet": "Rail", "history": ["Rail"]}
def optimize(s):
    new = s["tweet"] + "!"
    return {"tweet": new, "history": [new], "iteration": s["iteration"] + 1}
def route(s):   # evaluator (asli project mein LLM)
    ok = len(s["tweet"]) >= 7 or s["iteration"] >= s["max_iteration"]
    return END if ok else "optimize"

g = StateGraph(T)
g.add_node("generate", generate)
g.add_node("optimize", optimize)
g.add_edge(START, "generate")
g.add_conditional_edges("generate", route)
g.add_conditional_edges("optimize", route)
print(g.compile().invoke({"iteration": 0, "max_iteration": 5}))
```
