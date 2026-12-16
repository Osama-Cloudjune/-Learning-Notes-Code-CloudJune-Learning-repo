# Retrievers: Theory

## 1. Retriever kya hai?
Retriever ek component hai jo **query (string)** leta hai aur **relevant `Document` ki list** deta hai.

`Load → Split → Embed → Store → **Retrieve** → Generate`

Ye `Runnable` hai, isliye `invoke()` se chalta hai aur chain mein jud jata hai.

## 2. Vector Store vs Retriever
| Vector Store | Retriever |
|---|---|
| Data store aur search karta hai | Sirf relevant documents laata hai |
| Embeddings par based | Kisi bhi source par ho sakta hai (BM25, Wikipedia, API) |
| `as_retriever()` se retriever banta hai | Standard interface |

## 3. Types

**Similarity search:** query ke embedding ke sabse paas wale `k` chunks. Simple aur fast, par results milte-julte (duplicate jaise) ho sakte hain.

**MMR (Maximal Marginal Relevance):** relevance ke saath diversity bhi. `lambda_mult` 1 ke paas matlab zyada relevance, 0 ke paas zyada diversity.

**Score threshold:** sirf ek minimum score se upar wale results.

**BM25:** keyword based. Exact words, names, codes ke liye achha.

**Ensemble (Hybrid):** BM25 + vector search, dono ki ranking Reciprocal Rank Fusion se milti hai.

**MultiQuery:** LLM ek sawaal ke kai versions banata hai, sabke results ka union. Vague queries ke liye.

**Contextual Compression:** retrieve ke baad har document se sirf kaam ka hissa rakhta hai.

**Parent Document:** chhote chunks par search, par return bada parent chunk.

## 4. Kaunsa kab?
| Problem | Retriever |
|---|---|
| Basic RAG | Similarity |
| Results repeat ho rahe | MMR |
| Exact keyword miss ho raha | Ensemble |
| Sawaal unclear | MultiQuery |
| Chunks mein faltu text | Compression |
| Context adhoora | Parent Document |

**Trade-off:** MultiQuery aur LLM compression extra LLM calls karte hain, yani zyada cost aur latency.

## 5. Interview revision
- **`k` kya hai?** Kitne documents chahiye.
- **`fetch_k` kya hai?** MMR pehle itne candidates laata hai, phir unmein se `k` chunta hai.
- **Hybrid search kyun?** Meaning aur exact keyword dono cover hote hain.
