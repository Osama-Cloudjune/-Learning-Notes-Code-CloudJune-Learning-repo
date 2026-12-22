# 8. Conditional Workflows

## Theory
Graph ka if-else. **Routing function** state dekhkar agle node ka naam return karta hai.

- Parallel: saari branches chalti hain.
- Conditional: routing ke hisaab se chuni hui branch chalti hai, baaki skip.

Routing do tarah ki: **rule-based** (discriminant > 0) aur **LLM-based** (sentiment classify).

API: `add_conditional_edges(source, path, path_map)`. Function seedha node ka naam lautaye to `path_map` zaroori nahi.

## Diagram (review handling)
```mermaid
flowchart TD
  S((START)) --> F[find_sentiment]
  F -- positive --> P[thank_user] --> E((END))
  F -- negative --> D[diagnose: issue, tone, urgency] --> R[empathetic_reply] --> E
```

## Short code (quadratic solver)
```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

class Q(TypedDict):
    a: float; b: float; c: float; d: float; result: str

def disc(s): return {"d": s["b"]**2 - 4*s["a"]*s["c"]}
def two(s):
    r = s["d"] ** 0.5
    return {"result": f"{(-s['b']+r)/(2*s['a'])}, {(-s['b']-r)/(2*s['a'])}"}
def one(s):  return {"result": str(-s["b"]/(2*s["a"]))}
def none(s): return {"result": "No real roots"}

def route(s) -> Literal["two", "one", "none"]:
    return "two" if s["d"] > 0 else "one" if s["d"] == 0 else "none"

g = StateGraph(Q)
for n, f in [("disc", disc), ("two", two), ("one", one), ("none", none)]:
    g.add_node(n, f)
g.add_edge(START, "disc")
g.add_conditional_edges("disc", route)
for n in ["two", "one", "none"]:
    g.add_edge(n, END)
print(g.compile().invoke({"a": 1, "b": -5, "c": 6})["result"])   # 3.0, 2.0
```
**Galti se bacho:** returned string aur node ka naam bilkul same hona chahiye.
