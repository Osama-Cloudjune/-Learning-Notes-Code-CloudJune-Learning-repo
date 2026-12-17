# Retrieval Techniques: Code Implementation (Short)

Saare blocks ko isi order mein ek file `retrieval.py` mein paste karo.

```bash
pip install numpy rank-bm25 sentence-transformers
```

## Setup

```python
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

docs = [
    "Error code E404 means the page was not found.",
    "Fix a missing web page by checking the URL and redirects.",
    "Error code E500 is an internal server error.",
    "Service your car engine every few thousand kilometres.",
    "Paneer recipe with tomato gravy.",
]
embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
doc_vecs = embedder.encode(docs, normalize_embeddings=True)

def tokenize(text):
    return re.findall(r"\w+", text.lower())

bm25 = BM25Okapi([tokenize(d) for d in docs])
```

## 1. Semantic search

```python
def semantic(query, k=4):
    q = embedder.encode(query, normalize_embeddings=True)
    return (-(doc_vecs @ q)).argsort()[:k].tolist()
```

## 2. BM25

```python
def keyword(query, k=4):
    scores = bm25.get_scores(tokenize(query))
    return [i for i in (-scores).argsort()[:k].tolist() if scores[i] > 0]
```

## 3. Hybrid search (RRF)

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

def hybrid(query, k=4):
    return rrf([semantic(query), keyword(query)])[:k]
```

## 4. Reranking

```python
def rerank(query, ids, top=2):
    if not ids:
        return []
    scores = reranker.predict([(query, docs[i]) for i in ids])
    ranked = sorted(zip(scores, ids), reverse=True)
    return [i for _, i in ranked[:top]]
```

## 5. Query transformation (multi-query)

```python
def llm_queries(query):
    """Yahan apna LLM call lagao. Abhi fixed variations hain (demo)."""
    return [f"how to solve {query}", f"{query} meaning"]

def multi_query(query, k=4):
    queries = [query] + llm_queries(query)
    return rrf([hybrid(q) for q in queries])[:k]
```

## Poori pipeline

```python
def retrieve(query, top=2):
    return [docs[i] for i in rerank(query, multi_query(query), top)]

for text in retrieve("E404 page not found"):
    print("-", text)
```