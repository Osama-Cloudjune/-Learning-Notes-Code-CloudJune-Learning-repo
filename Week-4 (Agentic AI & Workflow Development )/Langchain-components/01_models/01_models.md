# 1. Models

## What is it?
The Models component is a standard interface to AI models. Each provider has its own SDK and response format; LangChain wraps them so your code looks much the same.

## Types
| Type | Input → Output | Use |
|---|---|---|
| Chat model | messages → `AIMessage` | Almost all new applications |
| LLM (text completion) | string → string | Older completion models |
| Embedding model | text → list of numbers | Search and similarity |

### Message roles
- `SystemMessage`: behaviour and rules
- `HumanMessage`: user input
- `AIMessage`: model reply
- `ToolMessage`: result returned by a tool

## Chat model
```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

reply = model.invoke([
    SystemMessage("You are a concise teacher."),
    HumanMessage("What is an embedding?"),
])
print(reply.content)
```

## Provider-independent setup
```python
from langchain.chat_models import init_chat_model
model = init_chat_model("openai:gpt-4.1-mini", temperature=0)
```

## Embeddings
```python
from langchain_openai import OpenAIEmbeddings
emb = OpenAIEmbeddings(model="text-embedding-3-small")
q = emb.embed_query("best laptop for coding")
docs = emb.embed_documents(["Laptops for developers", "Cricket news"])
```
Texts with similar meaning have vectors that point in similar directions.

## Parameters
- `temperature`: randomness. Low for facts and code, higher for creative writing. A value of 0 does not guarantee identical output.
- `max_tokens`: upper limit on reply length. A very low value cuts answers off.
- `timeout`, `max_retries`: reliability.

Some reasoning models restrict or ignore `temperature`.

## Standard methods
```python
model.invoke("Hi")                 # one input
model.batch(["Hi", "Bye"])         # many inputs
for chunk in model.stream("Tell a story"):
    print(chunk.content, end="")
```
Async versions: `ainvoke`, `abatch`, `astream`.

## Open vs closed models
| | Closed (GPT, Claude, Gemini) | Open-weight (Llama, Mistral) |
|---|---|---|
| Access | Provider API | Download and host, or use a host |
| Cost | Per token | Hardware or hosting |
| Privacy | Data goes to the provider | Can stay on your servers |
| Effort | Low | Higher |

Open-weight does not always mean unrestricted: check each model's licence.

## Interview questions
1. **Chat model vs LLM?** Chat models work with role-based messages; LLMs take a plain string.
2. **What is an embedding?** A numeric vector representing meaning.
3. **Why use LangChain's interface?** Easier switching and composition.
