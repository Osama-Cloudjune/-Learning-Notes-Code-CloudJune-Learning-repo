# 3. Agentic AI: Characteristics aur Components

## Theory: 6 characteristics
1. **Autonomy:** khud decision aur action. Control ke liye scope limit, guardrails, human override.
2. **Goal-oriented:** goal compass ki tarah kaam karta hai, usme constraints ho sakte hain aur beech mein badal bhi sakta hai.
3. **Planning:** kai plans banao → cost, speed, risk, tool availability par evaluate karo → best chuno.
4. **Reasoning:** information se nateeja nikalna (kaunsa tool, error ka kya karein).
5. **Adaptability:** tool fail, kharab feedback ya goal change hone par plan badalna.
6. **Context awareness:** goal, progress, tool results, preferences yaad rakhna.

## 5 components
| Component | Kaam |
|---|---|
| Brain (LLM) | samajhna, plan, tool chunna |
| Orchestrator (jaise LangGraph) | sequencing, routing, retry, loop |
| Tools | APIs, database, search |
| Memory | short-term (session) + long-term (preferences, history) |
| Supervisor | human approval, guardrails, escalation |

## Diagram
```mermaid
flowchart TD
  U[User goal] --> B[Brain LLM]
  B --> O[Orchestrator]
  O --> T[Tools] --> O
  O <--> M[(Memory)]
  O --> H[Human supervisor] --> O
  O --> R[Result]
```

## Short code (Plan → Execute → Adapt)
```python
plans = [{"name": "Job portals", "cost": 3, "risk": 2},
         {"name": "Agency", "cost": 8, "risk": 1}]
memory = []

best = min(plans, key=lambda p: p["cost"] + p["risk"])   # evaluate + select
result = "low_applications"                              # execute (simulated)
memory.append((best["name"], result))
if result == "low_applications":                         # adapt
    memory.append(("Broaden JD", "retry"))
print(memory)
```
