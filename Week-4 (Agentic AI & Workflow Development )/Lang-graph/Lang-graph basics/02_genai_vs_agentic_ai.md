# 2. Generative AI vs Agentic AI

## Theory
- **Generative AI:** naya content banata hai (text, image, audio, code). Ye **reactive** hai: aap prompt doge tabhi kaam karega.
- **Agentic AI:** aap ek **goal** dete ho; system khud plan karta hai, action leta hai, problem pakadta hai, adapt karta hai. Ye **proactive** hai.

Yaad rakhne wali line: GenAI ek *capability* hai, Agentic AI ek *behaviour* hai jo kai capabilities ko jodkar banta hai.

## Evolution ke 4 stages (HR hiring example)
| Stage | Kya karta hai | Kami |
|---|---|---|
| 1. Simple LLM | JD draft, generic advice | company ka pata nahi, memory nahi |
| 2. RAG chatbot | company docs, salary band | action nahi le sakta |
| 3. Tool-augmented | LinkedIn, calendar, email APIs | khud adapt nahi karta |
| 4. Agentic AI | plan, execute, monitor, adapt | human sirf approve/monitor |

## Workflow
```mermaid
flowchart TD
  G[Goal: Backend Engineer hire karo] --> P[Plan] --> J[JD draft + post] --> M{Applications kaafi?}
  M -- Nahi --> A[JD broaden / ads boost] --> M
  M -- Haan --> S[Screen + interview] --> H{Human approval} --> O[Offer + onboarding]
```

## Short code (farak samjhane ke liye, bina LLM)
```python
def genai(prompt):                 # ek input, ek output
    return f"Draft for: {prompt}"

def agent(goal, target=20):        # goal milne tak loop
    apps = 2
    while apps < target:
        print("Kam applications, strategy badal raha hoon")
        apps += 10
    return f"{goal}: {apps} applications mil gayi"

print(genai("JD likho"))
print(agent("Hiring"))
```
