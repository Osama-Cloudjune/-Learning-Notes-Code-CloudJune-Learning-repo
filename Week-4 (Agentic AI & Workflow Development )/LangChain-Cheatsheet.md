# LangChain End-to-End Revision Cheatsheet
Basic → Advanced. Written for LangChain 1.x, following the topics of your course PDF.

## Contents
0. Setup · 1. Big Picture · 2. Models · 3. Prompts · 4. Structured Output · 5. Output Parsers · 6. Chains · 7. Runnables and LCEL · 8. Document Loaders · 9. Text Splitters · 10. Embeddings · 11. Vector Stores · 12. Retrievers · 13. RAG · 14. Memory · 15. Tools · 16. Tool Calling · 17. Agents · 18. Production · 19. Old → New · 20. Interview Q&A · 21. Five-Minute Recap

**How to read the code:** run the setup block first. Later blocks in a section may reuse `model`, `parser`, `docs` or `chunks` from earlier blocks.

---
## 0. Setup
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -U langchain langchain-openai langchain-community langchain-classic \
  langchain-text-splitters langchain-experimental langchain-chroma langgraph \
  faiss-cpu pypdf python-dotenv beautifulsoup4 youtube-transcript-api wikipedia
```
`.env` (never commit it):
```
OPENAI_API_KEY=your_key
```
```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)   # use any model you have
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
parser = StrOutputParser()
```
| Package | Contains |
|---|---|
| `langchain-core` | Base interfaces: messages, prompts, Runnables |
| `langchain` | Agents, middleware, model init |
| `langchain-openai` etc. | Provider integrations |
| `langchain-community` | Community loaders, stores, tools |
| `langchain-classic` | Legacy chains, memory, several retrievers |
| `langgraph` | Stateful workflows and agent runtime |

---
## 1. Big Picture
**LangChain** is an open-source framework for building LLM applications.

**Two sides of GenAI:** the *builder* side creates models (architecture, pre-training, fine-tuning). The *user* side builds applications on existing models (APIs, prompts, RAG, agents). LangChain is on the user side.

**Six classic components:** Models, Prompts, Chains, Memory, Indexes, Agents.

**Use cases:** chatbots, document Q&A, summarisation, extraction, workflow automation, agents.

| Framework | Strongest at |
|---|---|
| LangChain | General apps and agents, many integrations |
| LlamaIndex | Indexing and querying your data |
| Haystack | Search and QA pipelines |

The boundaries overlap: each can do RAG.

---
## 2. Models
### Basics
| Type | In → Out |
|---|---|
| LLM | string → string (older completion models) |
| Chat model | messages → `AIMessage` |
| Embedding model | text → vector |

```python
from langchain_core.messages import SystemMessage, HumanMessage
r = model.invoke([SystemMessage("Be brief."), HumanMessage("What is an LLM?")])
print(r.content, r.usage_metadata)     # answer and token counts
```
### Parameters
| Parameter | Meaning |
|---|---|
| `temperature` | Randomness; low for facts and code |
| `max_tokens` | Cap on reply length; too low cuts answers off |
| `timeout`, `max_retries` | Reliability |

Some reasoning models restrict `temperature`.

### Intermediate: one interface, many providers
```python
from langchain.chat_models import init_chat_model
m = init_chat_model("openai:gpt-4.1-mini")
m.invoke("Hi")
m.batch(["Hi", "Bye"])
for chunk in m.stream("Tell a short story"):
    print(chunk.content, end="")
```
Async: `ainvoke`, `abatch`, `astream`.

### Advanced: local and open-weight models
```python
# pip install langchain-huggingface sentence-transformers
from langchain_huggingface import HuggingFaceEmbeddings
local_emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
```
| | Closed (GPT, Claude, Gemini) | Open-weight (Llama, Mistral) |
|---|---|---|
| Cost | Per token | Hardware or hosting |
| Privacy | Sent to provider | Can stay on your machines |
| Setup | Easy | More work |

Open-weight licences differ: check before commercial use.

### Multimodal input
```python
msg = HumanMessage(content=[
    {"type": "text", "text": "Describe this image"},
    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
])
# model.invoke([msg])   # needs a vision-capable model and a real image URL
```

---
## 3. Prompts
A good prompt has: **instruction, context, input, output format**.

**Static** = fixed string. **Dynamic** = template filled at run time (reusable, variables are checked).

### PromptTemplate and ChatPromptTemplate
```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
p = PromptTemplate.from_template("Write {n} lines about {topic}.")
p.invoke({"n": 3, "topic": "cricket"})

chat = ChatPromptTemplate.from_messages([
    ("system", "You are a {domain} expert."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
chat.invoke({"domain": "cricket", "history": [], "question": "What is LBW?"})
```
### Few-shot
```python
from langchain_core.prompts import FewShotPromptTemplate
few = FewShotPromptTemplate(
    examples=[{"q": "2+2", "a": "4"}, {"q": "3+5", "a": "8"}],
    example_prompt=PromptTemplate.from_template("Q: {q}\nA: {a}"),
    prefix="Answer with the number only.",
    suffix="Q: {input}\nA:",
    input_variables=["input"],
)
print(few.invoke({"input": "7+6"}).to_string())
```
### Advanced
```python
base = ChatPromptTemplate.from_template("Today is {date}. {question}")
dated = base.partial(date="21 December 2026")     # pre-fill one variable
```
| Technique | Use |
|---|---|
| Zero-shot | Simple tasks |
| Few-shot | A specific pattern or style |
| Role prompting | Set tone and expertise |
| Step-by-step | Multi-step reasoning |
| Delimiters | Separate instructions from data |

**Pitfalls:** vague tasks; literal braces must be doubled `{{ }}`; user text and documents may contain **prompt injection**.

---
## 4. Structured Output
Free text is hard for code to use. Ask for a **schema** instead.

| Schema | Type hints | Runtime validation | Result |
|---|---|---|---|
| TypedDict | Yes | No | dict |
| Pydantic | Yes | Yes | object |
| JSON Schema | Language-neutral | Not by LangChain | dict |

### TypedDict
```python
from typing import TypedDict, Annotated, Optional, Literal

class Review(TypedDict):
    summary: Annotated[str, "One-line summary"]
    sentiment: Literal["pos", "neg", "neutral"]
    pros: Annotated[Optional[list[str]], "Good points, if any"]

out = model.with_structured_output(Review).invoke("Great camera, poor battery.")
print(out["sentiment"])
```
### Pydantic (basic → nested → validators)
```python
from pydantic import BaseModel, Field, field_validator

class Feature(BaseModel):
    name: str
    score: int = Field(ge=1, le=10, description="Score out of 10")

class Analysis(BaseModel):
    product: str
    features: list[Feature]
    email: Optional[str] = None

    @field_validator("product")
    @classmethod
    def clean(cls, v: str) -> str:
        return v.strip().title()

res = model.with_structured_output(Analysis).invoke("The pixel phone: camera 9/10, battery 5/10.")
print(res.model_dump())
```
### JSON Schema
```python
schema = {
    "title": "Person", "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
model.with_structured_output(schema).invoke("Ravi is 30.")
```
### Advanced
```python
r = model.with_structured_output(Analysis, include_raw=True).invoke("Phone: camera 8/10")
r["parsed"], r["raw"], r["parsing_error"]
```
- `method=` options depend on the provider (for OpenAI: `"json_schema"`, `"function_calling"`, `"json_mode"`).
- Valid structure does **not** mean correct facts.
- Make fields `Optional` when data may be missing, so the model is not forced to invent it.

---
## 5. Output Parsers
Use them to transform model text, especially with models lacking native structured output.

| Parser | Returns | Schema check |
|---|---|---|
| `StrOutputParser` | string | None |
| `JsonOutputParser` | dict/list | JSON syntax only |
| `StructuredOutputParser` (legacy) | dict | Field names only |
| `PydanticOutputParser` | object | Full validation |

```python
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser

class Person(BaseModel):
    name: str
    age: int = Field(gt=0)

pp = PydanticOutputParser(pydantic_object=Person)
prompt = PromptTemplate(
    template="Invent a person from {place}.\n{fmt}",
    input_variables=["place"],
    partial_variables={"fmt": pp.get_format_instructions()},
)
person = (prompt | model | pp).invoke({"place": "India"})

jp = JsonOutputParser()
(PromptTemplate.from_template("Return JSON with keys city, country for {x}.\n") | model | jp).invoke({"x": "Agra"})
```
**Advanced:** on bad output, retry the chain: `(prompt | model | pp).with_retry(stop_after_attempt=3)`.

---
## 6. Chains
A chain connects steps: `prompt | model | parser`.

### Simple and sequential
```python
simple = PromptTemplate.from_template("5 facts about {topic}") | model | parser
report = PromptTemplate.from_template("Detailed report on {topic}") | model | parser
summary = PromptTemplate.from_template("5-point summary:\n{text}") | model | parser
sequential = report | (lambda t: {"text": t}) | summary
sequential.invoke({"topic": "unemployment in India"})
```
### Parallel
```python
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda, RunnablePassthrough

notes = PromptTemplate.from_template("Short notes:\n{text}") | model | parser
quiz = PromptTemplate.from_template("5 quiz questions:\n{text}") | model | parser
merge = PromptTemplate.from_template("Combine:\n{notes}\n{quiz}") | model | parser
study = RunnableParallel(notes=notes, quiz=quiz) | merge
```
### Conditional
```python
class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"]

classify = (PromptTemplate.from_template("Classify the sentiment: {fb}")
            | model.with_structured_output(Feedback))
good = PromptTemplate.from_template("Thank the customer for: {fb}") | model | parser
bad = PromptTemplate.from_template("Apologise and help with: {fb}") | model | parser

router = (
    RunnablePassthrough.assign(result=classify)
    | RunnableBranch((lambda x: x["result"].sentiment == "positive", good), bad)
)
router.invoke({"fb": "The phone stopped working."})
```
Debug: `router.get_graph().print_ascii()` (needs `pip install grandalf`).

---
## 7. Runnables and LCEL
### Why
Older components had different methods (`format`, `predict`, `run`), so many special chain classes were needed. A **Runnable** gives one interface: `invoke`, `batch`, `stream`. Composing Runnables gives another Runnable.

### Build the idea yourself
```python
from abc import ABC, abstractmethod

class Run(ABC):
    @abstractmethod
    def invoke(self, x): ...
    def __or__(self, other):
        return Seq(self, other)

class Seq(Run):
    def __init__(self, a, b): self.a, self.b = a, b
    def invoke(self, x): return self.b.invoke(self.a.invoke(x))

class Fn(Run):
    def __init__(self, f): self.f = f
    def invoke(self, x): return self.f(x)

print((Fn(lambda x: x + 1) | Fn(lambda x: x * 2)).invoke(3))   # 8
```
### Two kinds
- **Task-specific:** model, prompt, parser, retriever.
- **Primitives:** connect other Runnables.

| Primitive | Does |
|---|---|
| `RunnableSequence` (`\|`) | One after another |
| `RunnableParallel` (dict) | Same input to many |
| `RunnablePassthrough` | Returns input unchanged |
| `RunnablePassthrough.assign` | Adds keys, keeps old ones |
| `RunnableLambda` | Wraps a function |
| `RunnableBranch` | if / elif / else |

```python
joke = PromptTemplate.from_template("Joke about {topic}") | model | parser
both = joke | RunnableParallel(joke=RunnablePassthrough(),
                               words=RunnableLambda(lambda t: len(t.split())))
both.invoke({"topic": "AI"})
```
### Advanced methods
```python
joke.with_retry(stop_after_attempt=3)
joke.with_fallbacks([RunnableLambda(lambda _: "Service busy, try later.")])
joke.batch([{"topic": "a"}, {"topic": "b"}], config={"max_concurrency": 2})
joke.with_config(tags=["demo"], run_name="joke-chain")
```

---
## 8. Document Loaders
Output: `Document(page_content="...", metadata={...})`.

| Loader | Source |
|---|---|
| `TextLoader` | .txt, .md |
| `PyPDFLoader` | Text PDFs, one Document per page |
| `DirectoryLoader` | Many files in a folder |
| `WebBaseLoader` | Static web pages |
| `CSVLoader` | One Document per row |

```python
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, DirectoryLoader, WebBaseLoader, CSVLoader)

TextLoader("notes.txt", encoding="utf-8")
PyPDFLoader("book.pdf")
DirectoryLoader("data", glob="**/*.pdf", loader_cls=PyPDFLoader)
WebBaseLoader("https://example.com")
CSVLoader("data.csv")
```
- `.load()` reads everything into memory; `.lazy_load()` yields one at a time.
- Scanned PDFs need OCR; `PyPDFLoader` gives little or no text for them.
- `WebBaseLoader` does not run JavaScript.

### Custom loader
```python
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

class LineLoader(BaseLoader):
    def __init__(self, path): self.path = path
    def lazy_load(self):
        with open(self.path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield Document(page_content=line, metadata={"line": i})
```

---
## 9. Text Splitters
**Why:** context limits, sharper embeddings, more precise retrieval.

| Splitter | Splits by |
|---|---|
| Character | One separator |
| RecursiveCharacter (default choice) | Paragraph → line → space → character |
| Markdown / HTML header | Document structure |
| Language-aware | Classes and functions |
| Token | Token count |
| SemanticChunker (experimental) | Change in meaning |

```python
from langchain_text_splitters import (
    CharacterTextSplitter, RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter, TokenTextSplitter, Language)

text = "LangChain builds LLM apps.\n\nIt has many parts. " * 40
rc = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
pieces = rc.split_text(text)              # use split_documents(docs) for Documents

code_split = RecursiveCharacterTextSplitter.from_language(Language.PYTHON, chunk_size=300, chunk_overlap=0)
md = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")])
md.split_text("# A\ntext\n## B\nmore")
```
```python
from langchain_experimental.text_splitter import SemanticChunker
sem = SemanticChunker(embeddings, breakpoint_threshold_type="standard_deviation")
```
**Tuning:** start near `chunk_size` 500–1000 characters with 10–20% overlap, then test on real questions.

---
## 10. Embeddings and Semantic Search
Keyword search matches words. Semantic search matches **meaning**.

| Metric | Meaning | Better |
|---|---|---|
| Cosine similarity | Angle | Higher |
| Euclidean (L2) | Distance | Lower |
| Dot product | Angle and length | Higher |

cos(θ) = (A · B) / (‖A‖ ‖B‖)

Worked example: A = [0.1, 0.2, 0.9], B = [0.1, 0.3, 0.8]. Dot = 0.79, ‖A‖ = 0.927, ‖B‖ = 0.860, cosine ≈ **0.99**.

```python
import numpy as np
texts = ["Virat Kohli is a batter", "Bumrah is a fast bowler", "Pasta recipe"]
dv = np.array(embeddings.embed_documents(texts))
q = np.array(embeddings.embed_query("Who takes wickets?"))
scores = dv @ q / (np.linalg.norm(dv, axis=1) * np.linalg.norm(q))
print(texts[int(scores.argmax())])
```
**Rule:** use the same embedding model for documents and queries. If you change it, re-index.

---
## 11. Vector Stores
They store vectors, text and metadata, and search by similarity. A vector **database** adds features such as scaling, access control and backups.

| Option | Use |
|---|---|
| FAISS | Fast local library |
| Chroma | Simple persistent store |
| Pinecone | Managed service |
| Qdrant, Milvus, Weaviate | Production and large scale |

### CRUD with Chroma
```python
from langchain_chroma import Chroma
docs = [Document(page_content="Kohli is a great batter", metadata={"team": "RCB"}),
        Document(page_content="Bumrah bowls yorkers", metadata={"team": "MI"})]
vs = Chroma(collection_name="ipl", embedding_function=embeddings, persist_directory="db")
vs.add_documents(docs, ids=["1", "2"])
vs.similarity_search("who bowls?", k=1)
vs.similarity_search_with_score("batting", k=2)     # Chroma: lower distance is closer
vs.similarity_search("player", filter={"team": "MI"})
vs.update_document("1", Document(page_content="Kohli, top-order batter", metadata={"team": "RCB"}))
vs.delete(ids=["2"])
```
### FAISS
```python
from langchain_community.vectorstores import FAISS
store = FAISS.from_documents(docs, embeddings)
store.save_local("faiss_index")
store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
```
Only use that flag for index files you created or trust: loading uses pickle.

**Indexing methods:** flat (exact, slower at scale), IVF (clusters), HNSW (graph). The last two are approximate: faster, with some recall loss.

---
## 12. Retrievers
Query in → Documents out. Retrievers are Runnables.

| Retriever | Idea | Solves |
|---|---|---|
| Vector store | Similarity | Baseline |
| MMR | Relevant and diverse | Duplicate chunks |
| Multi-query | LLM rewrites the question | Ambiguous queries |
| Contextual compression | Keeps relevant parts | Noisy chunks |
| Wikipedia / Arxiv | External source | No local index |
| Ensemble | Combines retrievers | Keyword + semantic |
| Parent document | Search small, return large | Lost context |
| Multi-vector | Several vectors per document | Better matching |

```python
base = store.as_retriever(search_kwargs={"k": 3})
mmr = store.as_retriever(search_type="mmr",
                         search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5})
```
`lambda_mult`: 1 = relevance only, 0 = maximum diversity.

```python
from langchain_community.retrievers import WikipediaRetriever, BM25Retriever
from langchain_classic.retrievers import (
    MultiQueryRetriever, ContextualCompressionRetriever, EnsembleRetriever)
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

wiki = WikipediaRetriever(top_k_results=2)
multi = MultiQueryRetriever.from_llm(retriever=base, llm=model)
compressed = ContextualCompressionRetriever(
    base_retriever=base, base_compressor=LLMChainExtractor.from_llm(model))
bm25 = BM25Retriever.from_documents(docs)        # pip install rank_bm25
hybrid = EnsembleRetriever(retrievers=[bm25, base], weights=[0.4, 0.6])
```

---
## 13. RAG (Retrieval-Augmented Generation)
**Problems with a bare LLM:** no private data, knowledge cutoff, hallucination.

| | Fine-tuning | RAG |
|---|---|---|
| Changes | Model weights | The prompt's context |
| Updating knowledge | Retrain | Update the index |
| Cost | Higher | Usually lower |
| Best for | Behaviour, format, style | Facts, private and fresh data |

Fine-tuning types: supervised, continued pre-training, RLHF. **In-context learning:** the model learns the task from the prompt, without weight changes. RAG supplies context this way.

**Pipeline:** Indexing (load → split → embed → store) → Retrieval → Augmentation → Generation.

### Project: chat with a YouTube video
```python
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled

video_id = "Gfr50f6ZBvo"          # the ID only, not the full URL
try:
    fetched = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    transcript = " ".join(s.text for s in fetched)
except TranscriptsDisabled:
    raise SystemExit("This video has no captions.")

chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).create_documents([transcript])
retriever = FAISS.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    "Answer only from the context. If it is missing, say you don't know.\n"
    "Context:\n{context}\n\nQuestion: {question}")

def join(ds):
    return "\n\n".join(d.page_content for d in ds)

rag = (RunnableParallel(context=retriever | join, question=RunnablePassthrough())
       | prompt | model | parser)
print(rag.invoke("Summarise the video"))
```
A summary of a *whole* video needs all chunks (map-reduce), not just the top 4.

### Return sources too
```python
with_src = RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(
    answer=(lambda x: {"context": join(x["docs"]), "question": x["question"]}) | prompt | model | parser)
```
### Advanced RAG
| Stage | Improvement |
|---|---|
| Before retrieval | Query rewriting, multi-query, routing |
| Retrieval | Hybrid search, MMR, metadata filters |
| After retrieval | Re-ranking, compression |
| Generation | Citations, grounding rules |
| Evaluation | Context precision/recall, faithfulness, answer relevance (e.g. Ragas, LangSmith) |

**Debugging:** wrong answer → print the retrieved chunks first. Missing chunk = retrieval problem. Right chunk, wrong answer = prompt or model problem.

---
## 14. Memory
A plain model API call is stateless: you must send the history again.

### Manual chatbot (basic)
```python
from langchain_core.messages import AIMessage
history = [SystemMessage("You are helpful.")]

def chat_turn(text):
    history.append(HumanMessage(text))
    reply = model.invoke(history)
    history.append(reply)
    return reply.content
```
### Classic types (concepts, now legacy)
| Type | Keeps |
|---|---|
| Buffer | Everything |
| Window | Last k turns |
| Summary | A running summary |
| Summary buffer | Summary plus recent messages |

### Current approach
```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

bot = create_agent(
    model, tools=[], checkpointer=InMemorySaver(),
    middleware=[SummarizationMiddleware(model=model, trigger=("tokens", 4000), keep=("messages", 10))])
cfg = {"configurable": {"thread_id": "u1"}}
bot.invoke({"messages": [{"role": "user", "content": "I am Asha"}]}, cfg)
bot.invoke({"messages": [{"role": "user", "content": "Who am I?"}]}, cfg)
```
- Short-term memory = one thread (checkpointer). Long-term = across threads (Store).
- `InMemorySaver` is lost on restart; use a database checkpointer in production.

---
## 15. Tools
An LLM can reason and write, but cannot by itself fetch live data or act. A **tool** is a function with a name, description and input schema.

### Built-in
| Tool | Use |
|---|---|
| `DuckDuckGoSearchRun` | Web search (`pip install ddgs`) |
| `WikipediaQueryRun` | Wikipedia |
| `ShellTool` | Shell commands (dangerous) |
| `PythonREPLTool` | Runs Python (dangerous) |

```python
from langchain_community.tools import DuckDuckGoSearchRun
# DuckDuckGoSearchRun().invoke("LangChain latest release")
```
### Three ways to make a tool
```python
from langchain_core.tools import tool, StructuredTool, BaseTool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

class Nums(BaseModel):
    a: int = Field(description="First number")
    b: int = Field(description="Second number")

def add_fn(a: int, b: int) -> int:
    return a + b

add = StructuredTool.from_function(func=add_fn, name="add", description="Add two integers", args_schema=Nums)

class SubTool(BaseTool):
    name: str = "subtract"
    description: str = "Subtract b from a"
    args_schema: type[BaseModel] = Nums
    def _run(self, a: int, b: int) -> int:
        return a - b

print(multiply.name, multiply.description, multiply.args)
```
| Way | Choose when |
|---|---|
| `@tool` | Most cases |
| `StructuredTool` | Explicit schema, sync and async functions |
| `BaseTool` | Full control |

**Toolkit:** a group of related tools.
```python
class MathToolkit:
    def get_tools(self):
        return [multiply, add, SubTool()]
```

---
## 16. Tool Calling
1. **Bind** tools to the model.
2. Model returns a **tool call** (it does not run anything).
3. Your code **executes** it.
4. Send back a `ToolMessage`.
5. Model writes the final answer.

```python
tools = {t.name: t for t in MathToolkit().get_tools()}
llm_t = model.bind_tools(list(tools.values()))

msgs = [HumanMessage("What is 23 times 7?")]
ai = llm_t.invoke(msgs)
msgs.append(ai)
for call in ai.tool_calls:
    msgs.append(tools[call["name"]].invoke(call))   # returns a ToolMessage
print(llm_t.invoke(msgs).content)
```
### Advanced: InjectedToolArg
Use it for values the model must **not** make up, such as a rate from an earlier step or a user ID.
```python
from typing import Annotated
from langchain_core.tools import InjectedToolArg

@tool
def get_rate(base: str, target: str) -> float:
    """Get the conversion rate from base to target."""
    return 85.0          # demo value, not a live rate

@tool
def convert(amount: float, rate: Annotated[float, InjectedToolArg]) -> float:
    """Convert an amount using the rate."""
    return amount * rate

cur = model.bind_tools([get_rate, convert])
q = [HumanMessage("Convert 10 USD to INR")]
ai = cur.invoke(q)
rate = None
for c in sorted(ai.tool_calls, key=lambda c: c["name"] != "get_rate"):
    if c["name"] == "get_rate":
        rate = get_rate.invoke(c["args"])
    elif c["name"] == "convert" and rate is not None:
        print(convert.invoke({**c["args"], "rate": rate}))
```

---
## 17. Agents
An agent is a model that chooses actions in a loop until the goal is met.

**Chain:** you fix the steps. **Agent:** the model picks them.

### ReAct
`Thought → Action → Observation → repeat → Final Answer`. The record of earlier steps is the *scratchpad*.

### Current API
```python
agent = create_agent(model, tools=[multiply, add],
                     system_prompt="Use tools for maths.")
out = agent.invoke({"messages": [{"role": "user", "content": "(4*5)+6?"}]},
                   {"recursion_limit": 10})
for m in out["messages"]:
    m.pretty_print()
```
### Stream the steps
```python
for step in agent.stream({"messages": [{"role": "user", "content": "3*9?"}]}, stream_mode="updates"):
    print(step)
```
### Structured final answer
```python
class Ans(BaseModel):
    value: int

a2 = create_agent(model, tools=[multiply], response_format=Ans)
# a2.invoke(...)["structured_response"]
```
### Human approval
```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
safe = create_agent(model, tools=[multiply], checkpointer=InMemorySaver(),
                    middleware=[HumanInTheLoopMiddleware(interrupt_on={"multiply": True})])
```
### Old style (seen in your PDF)
`create_react_agent(llm, tools, prompt)` + `AgentExecutor(...)` now live in `langchain_classic.agents`. The prompt needs `{tools}`, `{tool_names}`, `{input}`, `{agent_scratchpad}`.

| Pattern | Idea |
|---|---|
| Tool-calling loop | One step at a time |
| Plan-and-execute | Plan first |
| Multi-agent | Specialists cooperate |
| LangGraph | Explicit graph with state, loops, branches |

---
## 18. Production Checklist
- **Observability:** LangSmith tracing (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`).
- **Evaluation:** keep a fixed set of test questions and compare changes.
- **Reliability:** timeouts, retries, fallbacks, step limits.
- **Cost:** smaller models for easy steps, fewer chunks, caching.
- **Security:** secrets in environment variables; least privilege for tools; treat retrieved text as untrusted; approval for risky actions.
- **Privacy:** separate users' data and apply access filters in retrieval.

---
## 19. Old → New
| Old (PDF / tutorials) | Use now |
|---|---|
| `langchain.llms`, `langchain.chat_models.ChatOpenAI` | `langchain_openai` |
| `langchain.prompts` | `langchain_core.prompts` |
| `langchain.schema` | `langchain_core.messages` etc. |
| `LLMChain`, `SequentialChain` | LCEL `\|` |
| `ConversationChain`, `*Memory` | checkpointer |
| `initialize_agent`, `AgentExecutor` | `create_agent` |
| `get_relevant_documents()` | `invoke()` |
| `chain.run()`, `llm("...")` | `invoke()` |
| `langchain.text_splitter` | `langchain_text_splitters` |

---
## 20. Interview Q&A
1. **LLM vs chat model?** String in/out vs role-based messages.
2. **What is LCEL?** A declarative way to compose Runnables.
3. **TypedDict vs Pydantic?** Hints only vs runtime validation.
4. **Parser vs structured output?** Parses text after generation vs uses the model's schema support.
5. **Why chunk overlap?** Keeps context at boundaries.
6. **Vector store vs retriever?** Storage and search vs a query-to-documents interface.
7. **What does MMR do?** Balances relevance and diversity.
8. **RAG vs fine-tuning?** Adds knowledge at query time vs changes weights.
9. **Does RAG stop hallucination?** No, it reduces it.
10. **Who runs a tool?** The application, not the model.
11. **Why InjectedToolArg?** To hide a parameter from the model and fill it in code.
12. **How to stop agent loops?** Step limits, timeouts, clear errors.

---
## 21. Five-Minute Recap
- **Model** answers. **Prompt** instructs. **Parser / schema** shapes output.
- **Runnable** = one interface. **Chain** = fixed steps. **Branch / Parallel** = control flow.
- **Loader → Splitter → Embeddings → Vector store → Retriever** = indexing and search.
- **RAG** = Retrieve + Augment + Generate.
- **Memory** = saved history sent back to the model.
- **Tool** = function with a schema. **Tool calling** = model requests, code runs.
- **Agent** = model + tools + loop + stopping rule.
