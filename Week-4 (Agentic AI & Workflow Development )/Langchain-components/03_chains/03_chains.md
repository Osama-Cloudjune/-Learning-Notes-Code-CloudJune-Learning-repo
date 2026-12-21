# 3. Chains

## What is it?
A chain connects steps so the output of one becomes the input of the next.

## LCEL and Runnables
Prompts, models, parsers and retrievers are **Runnables**: they share `invoke`, `batch` and `stream`. LCEL (LangChain Expression Language) joins them with `|`.

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
model = ChatOpenAI(model="gpt-4.1-mini")
parser = StrOutputParser()

chain = ChatPromptTemplate.from_template("Tell a joke about {topic}") | model | parser
print(chain.invoke({"topic": "cats"}))
```

## Sequential
```python
summarise = ChatPromptTemplate.from_template("Summarise: {article}") | model | parser
ask = ChatPromptTemplate.from_template("Ask one follow-up question on: {summary}") | model | parser
pipeline = {"summary": summarise} | ask
pipeline.invoke({"article": "Deep learning uses multi-layer neural networks."})
```

## Parallel
```python
from langchain_core.runnables import RunnableParallel
both = RunnableParallel(summary=summarise, question=ask)
both.invoke({"article": "...", "summary": "neural networks"})
```
Independent branches run concurrently, which reduces waiting time.

## Conditional
```python
from langchain_core.runnables import RunnableBranch, RunnableLambda
code = RunnableLambda(lambda x: "code path")
general = RunnableLambda(lambda x: "general path")
router = RunnableBranch((lambda x: "python" in x.lower(), code), general)
print(router.invoke("Help with Python"))
```

## Useful Runnables
| Runnable | Purpose |
|---|---|
| `RunnableSequence` | Steps in order |
| `RunnableParallel` | Several steps on the same input |
| `RunnablePassthrough` | Forward input unchanged |
| `RunnableLambda` | Wrap a Python function |
| `RunnableBranch` | if/else routing |

## Reliability
```python
safe = chain.with_retry(stop_after_attempt=3)
chain.get_graph().print_ascii()   # needs: pip install grandalf
```

## Legacy chains
`LLMChain`, `SequentialChain` and `ConversationChain` appear in the PDF and older tutorials. They now live in `langchain-classic`. Use LCEL for new pipelines, and LangGraph when you need loops or saved state.

## Interview questions
1. **What is a Runnable?** A component with a standard execution interface.
2. **Chain vs agent?** A chain follows a path you define; an agent chooses its next step.
