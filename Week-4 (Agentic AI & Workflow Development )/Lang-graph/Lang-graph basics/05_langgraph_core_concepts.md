# 5. LangGraph Core Concepts

## Theory
- **Node:** ek Python function = ek task. (*Kya* karna hai.)
- **Edge:** nodes ka connection. (*Kab* karna hai.) Types: sequential, parallel, conditional, loop.
- **State:** shared data jo poore graph mein chalta hai, aam taur par `TypedDict`.
- **Reducer:** batata hai update kaise lage. Default **replace**; `operator.add` se list **append**; `add_messages` chat messages jodta hai.

## 5 common LLM workflow patterns
| Pattern | Idea | Example |
|---|---|---|
| Prompt chaining | ek LLM ka output agle ka input | outline → blog |
| Routing | router sahi handler chunta hai | customer support |
| Parallelization | subtasks ek saath, phir merge | essay ke alag criteria |
| Orchestrator-workers | subtasks runtime par tay hote hain | research assistant |
| Evaluator-optimizer | generate, check, sudhaar loop | creative writing |

## Execution model (Google Pregel se inspired)
Define → `compile()` (structure check) → `invoke()` → **super-steps** mein execution. Ek super-step mein parallel nodes saath chalte hain. Jab koi active node ya message na bache, graph ruk jaata hai.

```mermaid
flowchart LR
  S((START)) --> A[generate_topic] -- state --> B[write_essay] -- state --> C[evaluate] --> E((END))
```

## Short code (reducer)
```python
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, START, END

class S(TypedDict):
    logs: Annotated[list, add]   # append
    last: str                    # replace

g = StateGraph(S)
g.add_node("a", lambda s: {"logs": ["a"], "last": "a"})
g.add_node("b", lambda s: {"logs": ["b"], "last": "b"})
g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", END)
print(g.compile().invoke({"logs": []}))   # {'logs': ['a','b'], 'last': 'b'}
```
