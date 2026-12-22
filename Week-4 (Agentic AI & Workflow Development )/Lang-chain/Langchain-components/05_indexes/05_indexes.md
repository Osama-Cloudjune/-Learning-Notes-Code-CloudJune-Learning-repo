# 5. Indexes (and RAG)

## What is it?
Indexes connect a model to external data such as PDFs, websites and databases. This is the basis of **Retrieval-Augmented Generation (RAG)**.

## Why RAG?
It helps with private data, information newer than training, and grounding answers in sources. It reduces hallucination but does not remove it.

## Two phases
```
Indexing: Load -> Split -> Embed -> Store
Querying: Question -> Retrieve -> Add to prompt -> Generate
```

## 1. Document loaders
They return `Document(page_content, metadata)`.
```python
from langchain_community.document_loaders import PyPDFLoader
docs = PyPDFLoader("notes.pdf").load()     # one Document per page
```
Scanned pages have no text layer and need OCR. Check for empty pages.

## 2. Text splitters
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)
```
`chunk_size` counts characters here. Small chunks are precise but lose context; large ones add noise. Overlap protects ideas cut at boundaries. These numbers are starting points to test.

## 3. Embeddings
Each chunk becomes a vector. Cosine similarity compares direction:

cos(θ) = (A · B) / (‖A‖ ‖B‖)

The range is -1 to 1; higher means more similar.

## 4. Vector stores
| Store | Typical use |
|---|---|
| FAISS | Local similarity search library |
| Chroma | Easy development with persistence |
| Pinecone | Managed service |
| Milvus / Weaviate | Larger deployments |

## 5. Retrievers
A retriever takes a query and returns documents.
- **Similarity:** closest chunks.
- **MMR:** relevant and less repetitive.
- **Multi-query:** several phrasings of the question.
- **Hybrid:** keyword plus semantic search.

## Complete RAG example
```python
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
docs = PyPDFLoader("notes.pdf").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)
store = FAISS.from_documents(chunks, OpenAIEmbeddings())
retriever = store.as_retriever(search_type="mmr", search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    "Answer only from the context. If it is not there, say you don't know.\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def join(found):
    return "\n\n".join(d.page_content for d in found)

rag = (
    {"context": retriever | join, "question": RunnablePassthrough()}
    | prompt | ChatOpenAI(model="gpt-4.1-mini") | StrOutputParser()
)
print(rag.invoke("What is LangChain?"))
```

## Evaluating RAG
Check separately: did retrieval find the right chunk, and is the answer supported by it?

## Interview questions
1. **RAG vs fine-tuning?** RAG supplies knowledge at query time; fine-tuning changes model weights, often to shape behaviour.
2. **Why overlap?** To keep context across chunk boundaries.
3. **Vector store vs retriever?** A store holds and searches vectors; a retriever is the general query-to-documents interface.
