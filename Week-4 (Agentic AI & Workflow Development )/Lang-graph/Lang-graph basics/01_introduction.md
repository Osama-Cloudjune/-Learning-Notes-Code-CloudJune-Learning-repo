# 1. Playlist Introduction aur Roadmap

## Theory
Ye course **Agentic AI** ko **LangGraph** ke through sikhata hai. Maqsad sirf code copy karna nahi, balki ye samajhna hai ki agent *kyun* aur *kaise* banta hai. AI ecosystem tezi se badalta hai, isliye concepts yaad rakho, syntax docs se check karte raho.

**Prerequisites:** Python, LLM basics, LangChain basics.

## Seekhne ka workflow
```mermaid
flowchart LR
  A[GenAI vs Agentic AI] --> B[LangGraph basics] --> C[4 Workflows] --> D[Chatbot + Memory] --> E[Tools, MCP, RAG] --> F[HITL + Subgraphs]
```
Har stage pichli stage par bana hai: bina State samjhe Persistence samajh nahi aayegi, aur bina Persistence ke HITL nahi banega.

## Setup code
```bash
python -m venv myenv
source myenv/bin/activate        # Windows: myenv\Scripts\activate
pip install langgraph langchain langchain-openai python-dotenv
```
`.env` file:
```
OPENAI_API_KEY=your_key
```
