# LangChain Theory

LangChain is an open-source framework for building applications powered by Large Language Models (LLMs).

## Component files
| # | Component | One-line idea | File |
|---|---|---|---|
| 1 | Models | A common interface to AI models | [01_models.md](01_models.md) |
| 2 | Prompts | Reusable, structured model input | [02_prompts.md](02_prompts.md) |
| 3 | Chains | Connect steps into a pipeline | [03_chains.md](03_chains.md) |
| 4 | Memory | Carry context across turns | [04_memory.md](04_memory.md) |
| 5 | Indexes | Connect the model to your documents | [05_indexes.md](05_indexes.md) |
| 6 | Agents | Let the model choose actions | [06_agents.md](06_agents.md) |

## Why LangChain?
An LLM API alone only turns input into output. A real application also needs prompt management, conversation history, your own data, external tools and multi-step logic. LangChain provides building blocks for these.

- **Model-agnostic:** change providers with few code changes.
- **Composable:** small parts join into larger workflows.
- **Integrations:** many model, database and document connectors.

## How the pieces fit
```
User question
  -> Memory (earlier messages)
  -> Indexes (relevant document chunks)
  -> Prompt (instructions + history + context + question)
  -> Model
  -> Output parser
  -> Answer
```
A **chain** fixes this order in code. An **agent** lets the model decide the steps at run time.

## A note on versions
The course PDF teaches the "six components" using 0.x-style code. LangChain 1.x moved legacy chains and memory classes to `langchain-classic`, and `create_agent` is now the standard way to build agents. The six ideas are still useful for learning; these notes use current imports and mention the old names.

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -U langchain langchain-core langchain-openai langchain-community langchain-text-splitters langgraph faiss-cpu pypdf python-dotenv
```
Create a `.env` file (and add it to `.gitignore`):
```
OPENAI_API_KEY=your_key_here
```
Examples use OpenAI model names; replace them with any model your account offers.

## Study order
Models → Prompts → Chains → Memory → Indexes → Agents
