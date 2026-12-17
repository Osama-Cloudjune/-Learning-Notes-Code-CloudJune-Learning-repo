# Vector Database: Complete Theory

## 1. Vector Database kyun chahiye?

SQL/NoSQL mainly **exact match** dhoondhte hain (`name = 'onion'`). Vector database **meaning ke hisaab se similar** items dhoondhta hai.

Har item ko ek **embedding** (numbers ki list) mein badla jaata hai. Similar cheezon ke vectors paas-paas hote hain.

| Item | Vector (illustrative) |
|---|---|
| onion | [0.9, 0.1, 0.0, 0.9, 0.1] |
| tomato | [0.8, 0.2, 0.0, 0.8, 0.2] |
| dhaniya | [0.7, 0.1, 0.0, 0.9, 0.0] |
| nimbu | [0.1, 0.8, 0.1, 0.7, 0.3] |
| banana | [0.1, 0.9, 0.1, 0.1, 0.9] |
| protein | [0.0, 0.1, 0.9, 0.1, 0.7] |
| creatine | [0.0, 0.0, 0.95, 0.0, 0.1] |
| bcaa | [0.0, 0.0, 0.92, 0.0, 0.1] |

```mermaid
flowchart LR
    A[Data: text, image, audio] --> B[Embedding model]
    B --> C[Vector + ID + metadata]
    C --> D[(Vector DB index)]
    Q[User query] --> E[Same embedding model]
    E --> F[Query vector]
    F --> D
    D --> G[Top-K similar results]
```

### Actually store kya hota hai?

```python
my_id = "product_456"
my_vector = [0.98, 0.23, -0.11]   # asal mein sainkdon ya hazaaron dimensions
my_metadata = {"product_name": "Red Running Shoes", "price": 89.99}
```

## 2. Similarity kaise naapte hain?

**Euclidean distance** (kam = zyada similar):

$$d(a,b) = \sqrt{\sum_i (a_i - b_i)^2}$$

Example: onion [2,3], tomato [3,4] → √((2−3)² + (3−4)²) = √2 ≈ 1.41

**Cosine similarity** (zyada = zyada similar, sirf direction dekhta hai):

$$\cos(a,b) = \frac{a \cdot b}{\|a\| \, \|b\|}$$

## 3. Brute Force (Exact Nearest Neighbor)

Query ko **har ek vector** se compare karo, phir sabse kam distance wale Top-K le lo.

```mermaid
flowchart LR
    Q[Query] --> C[1 billion vectors, sabse compare]
    C --> S[Distance se sort]
    S --> R[Top 10]
```

- ✅ 100% accurate
- ❌ Bahut slow, kyunki kaam data ke saath seedha badhta hai: O(N × D)

### ANN (Approximate Nearest Neighbor)

Thodi accuracy chhodo, bahut zyada speed pao. Jaise asli Top 10 mein se 9 mil jaayein aur ek 11th wala aa jaaye.

## 4. IVF (Inverted File Index): Clustering

Library ke sections jaisa: pehle sahi section chuno, phir sirf usi mein dhoondho.

**Indexing (one time):** k-means se centroids banao (maan lo 100), phir har vector ko uske nazdeeki centroid ki list mein daalo.

```mermaid
flowchart TD
    Q[Query: light blue summer shirt] --> C{100 centroids se compare}
    C -->|sabse paas| S42[Cluster 42: casual shirts]
    C -.skip.-> S1[Cluster 1]
    C -.skip.-> S2[Cluster 2]
    S42 --> R[Sirf ~10,000 vectors scan] --> T[Top-K]
```

10 lakh vectors aur 100 clusters ho (barabar bante hue), to lagbhag 100 + 10,000 comparisons, 10 lakh ke bajaye.

**Edge problem:** asli neighbor paas wale doosre cluster mein ho sakta hai. Isliye kai clusters scan karte hain (`nprobe`). `nprobe` badhao to accuracy badhti hai, speed ghatti hai.

## 5. KD-Tree (Binary Space Partitioning)

Space ko aadha-aadha kaato, baari-baari x aur y par, **median point** se.

| Point | [X,Y] | Point | [X,Y] | Point | [X,Y] |
|---|---|---|---|---|---|
| A | [2,7] | F | [9,4] | K | [14,15] |
| B | [3,16] | G | [10,19] | L | [15,3] |
| C | [4,4] | H | [11,3] | M | [17,11] |
| D | [5,11] | I | [12,13] | N | [18,5] |
| E | [7,14] | J | [19,10] | O | [19,9] |

```mermaid
flowchart TD
    H["H (11,3) cut x=11"] --> D["D (5,11) cut y=11"]
    H --> J["J (19,10) cut y=10"]
    D --> C["C (4,4) cut x=4"]
    D --> E["E (7,14) cut x=7"]
    J --> N["N (18,5) cut x=18"]
    J --> K["K (14,15) cut x=14"]
    C --> A["A (2,7)"]
    C --> F["F (9,4)"]
    E --> B["B (3,16)"]
    E --> G["G (10,19)"]
    N --> L["L (15,3)"]
    N --> O["O (19,9)"]
    K --> I["I (12,13)"]
    K --> M["M (17,11)"]
```

### Search: Q = [13, 8], 3 nearest

1. Tree mein neeche utro: x=13 > 11 → right. y=8 < 10 → N wali side.
2. Wapas upar aate hue (**backtracking**) check karo ki cut line ke doosri taraf koi paas wala point ho sakta hai ya nahi.
3. Agar line ki doori, ab tak ke 3rd best distance se zyada hai, to wo branch skip (**pruning**).

| Point | Distance |
|---|---|
| M | 5.00 |
| I | 5.10 |
| H | 5.39 |
| L | 5.39 |

M aur I pakke hain. 3rd jagah par H aur L ka tie hai.

⚠️ High dimensions mein pruning lagbhag kaam nahi karti (**curse of dimensionality**), aur KD-tree brute force jaisa ho jaata hai.

## 6. HNSW (Hierarchical Navigable Small World)

Multi-layer graph. Upar kam nodes aur lambi chhalang (highway), neeche saare nodes (galiyan).

```mermaid
flowchart TD
    subgraph L2["Layer 2: bahut kam nodes"]
        a2((10)) --- b2((42))
    end
    subgraph L1["Layer 1: aur nodes"]
        a1((10)) --- c1((23)) --- b1((42))
    end
    subgraph L0["Layer 0: saare nodes"]
        a0((10)) --- d0((15)) --- c0((23)) --- e0((31)) --- b0((42)) --- f0((50))
    end
    a2 -.neeche.-> a1
    b2 -.neeche.-> b1
    a1 -.neeche.-> a0
    c1 -.neeche.-> c0
    b1 -.neeche.-> b0
```

**Search:** top layer se shuru karo → query ke sabse paas wale neighbor par jump karte raho → aur paas na ja sako to ek layer neeche → layer 0 par Top-K.

| Parameter | Matlab | Badhane par |
|---|---|---|
| `M` | har node ke links | accuracy ↑, memory ↑ |
| `efConstruction` | build ke waqt candidates | quality ↑, build slow |
| `efSearch` | search ke waqt candidates | accuracy ↑, search slow |

## 7. Product Quantization (PQ): Compression

**Problem:** 1536 dimensions × 4 bytes = 6,144 bytes per vector. 1 billion vectors ≈ **6.1 TB RAM**.

**Idea:** vector ko chunks mein todo, aur har chunk ki jagah sirf uske nazdeeki centroid ka **ID (1 byte, 0–255)** rakho.

```mermaid
flowchart LR
    V["16-dim vector = 64 bytes"] --> S1[chunk1: dim 1-4]
    V --> S2[chunk2: dim 5-8]
    V --> S3[chunk3: dim 9-12]
    V --> S4[chunk4: dim 13-16]
    S1 --> K1[Codebook 1] --> P["Code: 4 IDs = 4 bytes"]
    S2 --> K2[Codebook 2] --> P
    S3 --> K3[Codebook 3] --> P
    S4 --> K4[Codebook 4] --> P
```

```text
V = [1.1,2.3,0.9,3.4 | 8.8,7.6,9.1,6.5 | 4.2,5.5,3.9,5.1 | 9.9,8.1,7.7,9.3]

Codebook 1 (256 centroids, k-means se):
0   : [1.2, 3.6, 4.7, 2.1]
1   : [1.1, 3.2, 4.5, 2.8]
2   : [2.2, 3.6, 5.7, 1.1]
3   : [1.1, 2.4, 1.0, 3.3]   <- chunk1 ke sabse paas, ID = 3
...
255 : [4.2, 3.6, 1.7, 2.1]
```

64 bytes → 4 bytes, yaani **16x compression** (codebooks ki memory alag, jo ek hi baar lagti hai).

### Search: distance lookup tables

1. Query Q ko bhi 4 chunks mein todo.
2. Har chunk ka apne codebook ke 256 centroids se squared distance nikaalo: 4 × 256 = **1024 calculations**.
3. Har stored vector ke liye bas 4 table lookups aur jod:

```text
dist² ≈ T1[id1] + T2[id2] + T3[id3] + T4[id4]
```

Ye approximate hai. Accuracy ke liye top candidates ko original vectors se **re-rank** karte hain.

## 8. IVF-PQ (Hybrid)

```mermaid
flowchart LR
    Q[Query] --> I[IVF: paas ke clusters chuno]
    I --> P[PQ: compressed codes se fast distance]
    P --> R[Re-rank: original vectors]
    R --> T[Top-K]
```

IVF **kitna scan karna hai** ghatata hai, PQ **har vector ka size** ghatata hai.

## 9. Comparison

Ye general trend hai. Asli numbers data aur tuning par depend karte hain.

| Method | Speed | Accuracy (Recall) | Memory |
|---|---|---|---|
| Brute force | Slowest | 100% | Full vectors |
| HNSW | Highest | Highest (ANN mein) | Highest |
| IVF | Medium | Medium | Full vectors, chhota index overhead |
| IVF-PQ | High | Re-ranking ke saath High | Sabse kam |
| KD-Tree | High dimensions mein kam | Exact search possible | Medium |

## 10. Popular Databases

Features badalte rehte hain, choose karne se pehle official docs dekh lena.

| Name | Type | Khaasiyat | Indexing |
|---|---|---|---|
| Milvus | Native | Open-source, highly scalable | HNSW, IVF-Flat, IVF-PQ etc. |
| Pinecone | Native | Managed SaaS, easy | Proprietary |
| Weaviate | Native | Open-source, GraphQL API | HNSW etc. |
| Qdrant | Native | Rust, strong filtering | HNSW + quantization |
| pgvector | PostgreSQL extension | SQL data + vectors saath | IVFFlat, HNSW |
| Elasticsearch | Integrated | Keyword + semantic search | HNSW |
| Redis | Integrated | In-memory speed | Flat, HNSW |
| Faiss (Meta) | Library, DB nahi | C++/Python toolkit | HNSW, IVF-PQ etc. |

## 11. Quick Revision

```mermaid
flowchart TD
    A{Data kitna bada?} -->|chhota| B[Brute force]
    A -->|bada| C{RAM kaafi hai?}
    C -->|haan| D[HNSW]
    C -->|nahi| E[IVF-PQ]
```

- **Embedding:** meaning ko numbers mein badalna
- **ENN:** exact par slow
- **ANN:** fast par approximate
- **IVF:** cluster karke search
- **HNSW:** layered graph
- **PQ:** vector compression