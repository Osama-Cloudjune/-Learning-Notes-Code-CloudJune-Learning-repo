# 6. Agents

## What is it?
An agent is a model that can use tools in a loop: decide, act, observe, repeat, then answer.

```
Question -> Model -> tool call? --yes--> run tool -> result back to Model
                          |
                          no -> final answer
```

## Parts
- **Model:** decides the next step.
- **Tools:** functions it may call.
- **System prompt:** rules and goals.
- **State:** messages and tool results.

## Tools
The name, type hints and docstring tell the model when and how to call a tool.
```python
from langchain.tools import tool

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b
```

## Tool calling
The model does not run the function. It returns a **request** (tool name and arguments); your program runs it and sends back the result.

## Building an agent
```python
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()
agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[multiply],
    system_prompt="Use tools for calculations.",
)
out = agent.invoke(
    {"messages": [{"role": "user", "content": "What is 24.5 times 18?"}]},
    {"recursion_limit": 10},
)
print(out["messages"][-1].content)
```

## ReAct
ReAct means **Reason + Act**: the agent alternates between choosing an action and reading its observation.

## Older APIs
`initialize_agent`, `AgentType` and `AgentExecutor` belong to older versions. Use `create_agent` for new code. It runs on LangGraph.

## Agent patterns
- **Tool-calling loop:** decides one step at a time.
- **Plan-and-execute:** plans first, then carries out steps.
- **Multi-agent:** specialised agents cooperate.

## Safety
- Give the fewest tools and permissions needed.
- Validate tool inputs; never `eval` model text.
- Require human approval for payments, deletion or sending messages.
- Limit steps and log tool calls.
- Treat tool results and web pages as untrusted.

## When not to use an agent
If the steps are always the same, a chain is cheaper and more predictable.

## Interview questions
1. **Chain vs agent?** Fixed path vs model-chosen path.
2. **Who executes a tool?** The application.
3. **How to stop endless loops?** Step limits, timeouts and clear tool errors.
