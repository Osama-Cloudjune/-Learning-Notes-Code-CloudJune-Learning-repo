# 7. Parallel Workflows

## Theory
Independent tasks ek hi super-step mein saath chalte hain (**fan-out**), phir ek node par milte hain (**fan-in**). LLM calls mein time bachta hai.

**Sabse important rule:** node sirf wahi keys return kare jo usne badli hain (**partial update**). Poora `state` return karoge to kai nodes same key likhenge aur `InvalidUpdateError` aayega.

Agar kai nodes *jaan-boojhkar* same key mein likhte hain (scores), to **reducer** lagao. LLM se fixed format chahiye to Pydantic + `with_structured_output()`.

## Diagram (UPSC essay evaluator)
```mermaid
flowchart TD
  S((START)) --> L[language] & A[analysis] & C[clarity]
  L & A & C --> F[final_summary] --> E((END))
```

## Short code
```python
import operator
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

class Eval(BaseModel):
    feedback: str
    score: int = Field(ge=0, le=10)

llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(Eval)

class S(TypedDict):
    essay: str
    scores: Annotated[list[int], operator.add]
    avg: float

def make(aspect):
    def node(s):
        r = llm.invoke(f"Evaluate {aspect} of essay:\n{s['essay']}")
        return {"scores": [r.score]}
    return node

g = StateGraph(S)
g.add_node("final", lambda s: {"avg": sum(s["scores"]) / len(s["scores"])})
for name in ["language", "analysis", "clarity"]:
    g.add_node(name, make(name))
    g.add_edge(START, name)
g.add_edge(["language", "analysis", "clarity"], "final")   # sabka wait
g.add_edge("final", END)
print(g.compile().invoke({"essay": "India and AI ..."})["avg"])
```
