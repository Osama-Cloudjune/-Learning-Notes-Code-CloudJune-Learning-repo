# Retrievers: Implementation

```bash
pip install langchain-classic langchain-community langchain-openai langchain-text-splitters rank_bm25
```
`OPENAI_API_KEY` environment variable set hona chahiye.

## Setup (sabse pehle)
```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

docs = [
    Document(page_content="LangChain LLM apps banane ka framework hai."),
    Document(page_content="RAG retrieval aur generation ko jodta hai."),
    Document(page_content="FAISS vector similarity search ki library hai."),
    Document(page_content="BM25 keyword based ranking algorithm hai."),
]

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
store = InMemoryVectorStore.from_documents(docs, embeddings)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
query = "RAG kya hai?"
```

## 1. Similarity
```python
retriever = store.as_retriever(search_kwargs={"k": 2})
for d in retriever.invoke(query):
    print(d.page_content)
```

## 2. MMR
```python
mmr = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 2, "fetch_k": 4, "lambda_mult": 0.5},
)
print(mmr.invoke(query))
```

## 3. BM25
```python
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(docs)
bm25.k = 2
print(bm25.invoke("BM25 ranking"))
```

## 4. Ensemble (Hybrid)
```python
from langchain_classic.retrievers.ensemble import EnsembleRetriever

hybrid = EnsembleRetriever(
    retrievers=[bm25, retriever],
    weights=[0.4, 0.6],
)
print(hybrid.invoke(query))
```

## 5. MultiQuery
```python
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

multi = MultiQueryRetriever.from_llm(retriever=retriever, llm=llm)
print(multi.invoke(query))
```

## 6. Contextual Compression
```python
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

compression = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=LLMChainExtractor.from_llm(llm),
)
print(compression.invoke(query))
```

## 7. Parent Document
```python
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.stores import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent = ParentDocumentRetriever(
    vectorstore=InMemoryVectorStore(embeddings),
    docstore=InMemoryStore(),
    child_splitter=RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20),
    parent_splitter=RecursiveCharacterTextSplitter(chunk_size=1000),
)
parent.add_documents(docs)
print(parent.invoke(query))
```

## 8. RAG chain
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(found):
    return "\n\n".join(d.page_content for d in found)

prompt = ChatPromptTemplate.from_template(
    "Sirf is context se jawab do:\n{context}\n\nSawaal: {question}"
)

chain = (
    {"context": hybrid | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print(chain.invoke(query))
```
