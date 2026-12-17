# Retrieval Techniques: Theory + Short Code

RAG mein LLM utna hi achha jawab deta hai jitne achhe chunks use milte hain.

```mermaid
flowchart LR
    Q[User query] --> QT[5. Query transformation]
    QT --> S[1. Semantic search]
    QT --> B[2. BM25]
    S --> H[3. Hybrid fusion]
    B --> H
    H --> R[4. Reranking] --> C[Top chunks] --> L[LLM]
```

**Contents:** [Semantic](#1-semantic-search) · [BM25](#2-bm25) · [Hybrid](#3-hybrid-search) · [Reranking](#4-reranking) · [Query transformation](#5-query-transformation) · [Evaluation](#6-evaluation)

## 1. Semantic Search

Keyword nahi, **meaning** match hota hai. "car repair" se "automobile servicing" bhi mil sakta hai.

**Flow:** documents → embeddings → index. Query → usi model se embedding → nearest vectors.

| Similarity | Kab use karein |
|---|---|
| Cosine | Text embeddings ke liye common choice |
| Dot product | Jab model isi ke liye train hua ho |
| Euclidean | Normalized vectors par ranking cosine jaisi hi aati hai |

**Bi-encoder:** query aur document alag-alag encode hote hain, isliye document vectors pehle se bana sakte hain. Fast hai.

- **Symmetric:** query aur document ek jaise (similar questions dhoondhna).
- **Asymmetric:** chhoti query, lamba passage (RAG). Iske liye bane model lo.

```python
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
docs = ["How to service an automobile", "Recipe for paneer", "Bike engine care"]
d = model.encode(docs, normalize_embeddings=True)
q = model.encode("car repair", normalize_embeddings=True)
print(util.semantic_search(q, d, top_k=2))
```

**Strength:** synonyms, paraphrase, multilingual (multilingual model ke saath).
**Weakness:** exact IDs, error codes, naam aur rare words miss ho sakte hain.

## 2. BM25

Keyword-based ranking (sparse retrieval). TF-IDF ka behtar roop.

$$BM25(q,d)=\sum_{t \in q} IDF(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{|d|}{avgdl}\right)}$$

| Part | Matlab |
|---|---|
| `f(t,d)` | term document mein kitni baar aaya |
| IDF | rare term ka weight zyada |
| `k1` (aam taur par 1.2–2.0) | term repeat hone ka asar kitni jaldi saturate ho |
| `b` (aam taur par 0.75) | lambe documents par penalty |

Scratch se:

```python
import math
from collections import Counter

docs = ["error code E404 page not found",
        "how to fix a missing web page",
        "paneer recipe with tomato"]
tok = [d.lower().split() for d in docs]
avgdl = sum(map(len, tok)) / len(tok)
df = Counter(t for d in tok for t in set(d))

def bm25(query, k1=1.5, b=0.75):
    scores = []
    for d in tok:
        tf, s = Counter(d), 0.0
        for t in query.lower().split():
            idf = math.log(1 + (len(tok) - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores

print("BM25:", [round(s, 2) for s in bm25("E404 page")])
```

Library se:

```python
from rank_bm25 import BM25Okapi      # pip install rank-bm25
index = BM25Okapi(tok)
print("rank_bm25:", index.get_scores("e404 page".split()))
```

IDF formula ke variants hote hain, isliye dono ke scores alag aa sakte hain.

**Variants:** BM25+ (lambe documents ke saath fairness), BM25F (title, body jaise fields ke alag weight).
**Weakness:** synonym nahi samajhta. Lowercasing, stemming aur tokenization ka bada asar hota hai.

## 3. Hybrid Search

Keyword ki precision + semantic ki samajh.

```mermaid
flowchart LR
    Q[Query] --> A[BM25 ranking]
    Q --> B[Vector ranking]
    A --> F[Fusion]
    B --> F
    F --> T[Final top-k]
```

### Method A: Reciprocal Rank Fusion (RRF)

Sirf rank dekhta hai, isliye alag score scales ki dikkat nahi.

$$RRF(d)=\sum_{r}\frac{1}{k + rank_r(d)}, \quad k \approx 60$$

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

print("RRF:", rrf([["d1", "d2", "d3"], ["d3", "d1", "d4"]]))
```

### Method B: Weighted score fusion

BM25 aur cosine ke scale alag hain, isliye pehle normalize karo.

```python
def minmax(x):
    lo, hi = min(x), max(x)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in x]

def weighted(sparse, dense, alpha=0.5):     # alpha=1 matlab sirf semantic
    return [alpha * d + (1 - alpha) * s
            for s, d in zip(minmax(sparse), minmax(dense))]

print("Weighted:", weighted([2.1, 0.4, 0.0], [0.6, 0.8, 0.1]))
```

**Kaunsa lein?** Shuruaat RRF se. Labeled test data ho to `alpha` tune karke weighted try karo.

**Learned sparse (SPLADE):** model khud related terms jodkar sparse vector banata hai. BM25 aur dense ke beech ka raasta.

## 4. Reranking

Do stage: pehle **fast** retrieval (jaise top 50–100), phir **accurate** model se top 5.

| Type | Kaise kaam karta hai | Speed | Quality |
|---|---|---|---|
| Bi-encoder | alag-alag encode | Fast | Good |
| Cross-encoder | query + document ek saath padhta hai | Slow | Aam taur par behtar |
| Late interaction (ColBERT) | token-level vectors compare | Medium | High |
| LLM reranker | LLM se rank karwana | Slowest, mehenga | Task par depend |

```python
from sentence_transformers import CrossEncoder

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
query = "how to fix page not found"
cands = ["error code E404 page not found", "paneer recipe with tomato",
         "how to fix a missing web page"]
scores = ce.predict([(query, c) for c in cands])
print(sorted(zip(scores, cands), reverse=True)[:2])
```

### MMR (diversity)

Top results agar ek jaise hon to MMR relevance aur naye-pan ka balance banata hai.

$$MMR = \arg\max_{d}\left[\lambda\,sim(d,q) - (1-\lambda)\max_{s \in S} sim(d,s)\right]$$

```python
import numpy as np

def mmr(q, D, k=2, lam=0.5):        # vectors normalized hone chahiye
    chosen, rest = [], list(range(len(D)))
    while rest and len(chosen) < k:
        best = max(rest, key=lambda i: lam * D[i] @ q
                   - (1 - lam) * max((D[i] @ D[j] for j in chosen), default=0))
        chosen.append(best)
        rest.remove(best)
    return chosen

D = np.array([[1, 0], [0.99, 0.14], [0.6, 0.8]])
print("MMR:", mmr(np.array([1.0, 0.0]), D, lam=0.3))   # [0, 2]: duplicate chhoot gaya
```

## 5. Query Transformation

User ki query aksar chhoti ya unclear hoti hai. Search se pehle use behtar banao.

| Technique | Kya karta hai | Kab |
|---|---|---|
| Rewriting | saaf, poora sawaal | typo, vague query |
| History condensing | chat history se standalone query | "iska price?" |
| Multi-query | kai variations, phir fusion | recall badhana |
| RAG-Fusion | multi-query + RRF | wahi, ranking ke saath |
| Decomposition | bade sawaal ke sub-questions | compare, multi-step |
| Step-back | pehle general sawaal | background chahiye |
| HyDE | kalpit jawab banao, uski embedding se search | query aur docs ki bhasha alag |
| Query expansion | synonyms / related terms jodo | BM25 ki madad |
| Routing | sahi index ya tool chuno | kai data sources |
| Self-query | sawaal se metadata filter nikalo | "2025 ke PDFs mein..." |

`llm` koi bhi function hai jo prompt le aur text de; `search` query le aur doc IDs ki ranked list de.

```python
def rewrite(llm, q):
    return llm(f"Rewrite as one clear search query. Return only the query:\n{q}")

def condense(llm, history, q):
    return llm(f"History:\n{history}\nMake this question standalone:\n{q}")

def multi_query(llm, search, q, n=3):
    text = llm(f"Write {n} different search queries, one per line, for: {q}")
    queries = [q] + [x.strip() for x in text.splitlines() if x.strip()]
    return rrf([search(x) for x in queries])          # RAG-Fusion

def decompose(llm, q):
    return llm(f"Split into simple sub-questions, one per line:\n{q}").splitlines()

def step_back(llm, q):
    return llm(f"Write a more general question behind this one:\n{q}")

def hyde(llm, search, q):
    return search(llm(f"Write a short passage that answers: {q}"))

# Demo: asli LLM ki jagah nakli functions
fake_llm = lambda p: "fix 404 error\nmissing web page"
fake_search = lambda q: ["d1", "d2"] if "404" in q else ["d2", "d3"]
print("Multi-query:", multi_query(fake_llm, fake_search, "page not found"))
```

⚠️ Har transformation latency aur cost badhata hai. HyDE ka kalpit jawab galat ho to search bhatak sakti hai. Original query ko saath rakhna safe rehta hai.

## 6. Evaluation

| Metric | Sawaal |
|---|---|
| Recall@k | sahi documents mein se kitne top-k mein aaye? |
| Precision@k | top-k mein se kitne sahi? |
| MRR | pehla sahi result kis rank par? |
| nDCG@k | graded relevance ke saath ranking kitni achhi? |

```python
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)

def mrr(ranked, relevant):
    return next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)

print("Recall@2:", recall_at_k(["d2", "d1", "d3"], {"d1", "d3"}, 2),
      "MRR:", mrr(["d2", "d1", "d3"], {"d1", "d3"}))
```

(Ek query ka ye reciprocal rank hai; MRR saari queries ka average hota hai.)

## Kya kab use karein

```mermaid
flowchart TD
    A[Semantic search baseline] --> B{Exact terms / IDs miss?}
    B -->|haan| C[Hybrid: BM25 + vector]
    B -->|nahi| D{Sahi chunk neeche rank par?}
    C --> D
    D -->|haan| E[Reranker lagao]
    D -->|nahi| F{Query vague ya multi-part?}
    E --> F
    F -->|haan| G[Query transformation]
    F -->|nahi| H[Evaluate aur ship]
    G --> H
```

Har naya step jodne se pehle aur baad mein **apne test questions par measure** karo.