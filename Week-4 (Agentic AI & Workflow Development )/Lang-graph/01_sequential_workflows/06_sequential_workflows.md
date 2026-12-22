# 6. Sequential Workflows

## Theory
Tasks ek seedhi line mein: Task1 → Task2 → Task3. Na branching, na parallel. Flow predictable aur debug karna aasan.

**Recipe:** State define karo → `StateGraph` banao → nodes → edges → `compile()` → `invoke()`.

Course ke 3 examples: BMI calculator (bina LLM), LLM Q&A, aur prompt chaining (title → outline → blog). Chaining mein beech ka output (outline) state mein bacha rehta hai, isliye baad mein use ho sakta hai, jaise blog ko outline ke against score karna.

## Diagram
```mermaid
flowchart LR
  S((START)) --> A[calculate_bmi] --> B[label_bmi] --> E((END))
```

## Short code
```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class BMI(TypedDict):
    weight_kg: float
    height_m: float
    bmi: float
    category: str

def calculate_bmi(s: BMI):
    return {"bmi": round(s["weight_kg"] / s["height_m"] ** 2, 2)}

def label_bmi(s: BMI):
    b = s["bmi"]
    c = "Underweight" if b < 18.5 else "Normal" if b < 25 else "Overweight" if b < 30 else "Obese"
    return {"category": c}

g = StateGraph(BMI)
g.add_node("calculate_bmi", calculate_bmi)
g.add_node("label_bmi", label_bmi)
g.add_edge(START, "calculate_bmi")
g.add_edge("calculate_bmi", "label_bmi")
g.add_edge("label_bmi", END)
print(g.compile().invoke({"weight_kg": 80, "height_m": 1.73}))
```
### LLM chaining version
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")   # .env se OPENAI_API_KEY chahiye

def outline(s): return {"outline": llm.invoke(f"Outline for {s['title']}").content}
def blog(s):    return {"content": llm.invoke(f"Write blog from:\n{s['outline']}").content}
```
State mein `title, outline, content` rakho aur upar jaisa jodo.
