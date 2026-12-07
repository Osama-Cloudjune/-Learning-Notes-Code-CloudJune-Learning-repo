# Text Embeddings: A Complete Guide (Theory + Code)

> An **embedding** converts text into a **dense vector of numbers** so that a machine can work with its **meaning**, not just its spelling.

---

## Table of Contents

1. [What Is an Embedding?](#1-what-is-an-embedding)
2. [Why Do We Need Embeddings?](#2-why-do-we-need-embeddings)
3. [From Sparse to Dense Representations](#3-from-sparse-to-dense-representations)
4. [Measuring Similarity](#4-measuring-similarity)
5. [Overview of Text Embedding Techniques](#5-overview-of-text-embedding-techniques)
6. [Word Embeddings: Word2Vec, GloVe, fastText](#6-word-embeddings)
7. [Pre-Trained Contextual Embeddings: ELMo, BERT](#7-pre-trained-contextual-embeddings)
8. [Document Embedding: Doc2Vec](#8-document-embedding-doc2vec)
9. [Advanced Embeddings: RoBERTa, DistilBERT](#9-advanced-embeddings)
10. [Sentence Embeddings (SBERT) and Modern Models](#10-sentence-embeddings-sbert-and-modern-models)
11. [Comparison and Selection Guide](#11-comparison-and-selection-guide)
12. [Evaluating Embeddings](#12-evaluating-embeddings)
13. [Applications](#13-applications)
14. [Best Practices and Common Pitfalls](#14-best-practices-and-common-pitfalls)
15. [Summary](#15-summary)

---

## 1. What Is an Embedding?

**Definition.**
An embedding is a **dense, low-dimensional, real-valued vector** that represents an object (a word, sentence, document, image, user, product, and so on) so that **objects with similar meaning lie close together** in the vector space.

```
"king"   -> [ 0.21, -0.45,  0.88, ...,  0.12]    (e.g. 300 numbers)
"queen"  -> [ 0.19, -0.41,  0.85, ...,  0.15]    (close to "king")
"banana" -> [-0.70,  0.33, -0.10, ...,  0.64]    (far from both)
```

### Key Properties

| Property | Meaning |
|---|---|
| **Dense** | Almost every value is non-zero (typically 100 to 3072 dimensions). |
| **Learned** | Trained from data rather than hand-crafted. |
| **Semantic** | Captures meaning, not just surface form. |
| **Geometric** | Distance or angle between vectors reflects similarity. |
| **Reusable** | Train once, use for many downstream tasks (transfer learning). |

### The Famous Analogy

```
vector("king") - vector("man") + vector("woman")  ~=  vector("queen")
```

Relationships such as gender, tense, and country-to-capital are encoded as **directions** in the embedding space.

### The Distributional Hypothesis

Most embedding methods rest on one idea from linguistics:

> *"You shall know a word by the company it keeps."* (J. R. Firth, 1957)

Words that appear in similar contexts tend to have similar meanings. Models learn embeddings by predicting or reconstructing context.

---

## 2. Why Do We Need Embeddings?

Machine learning models operate on numbers, so text must be converted to a numeric form. Early approaches had serious limitations:

| Problem | Explanation |
|---|---|
| **High dimensionality** | A 50,000-word vocabulary produces 50,000-dimensional vectors. |
| **Sparsity** | Nearly every entry is zero, which wastes memory and computation. |
| **No semantics** | "good" and "great" look as different as "good" and "table". |
| **No context or order** | "dog bites man" and "man bites dog" can look identical. |

Embeddings solve these problems with compact vectors that encode meaning.

---

## 3. From Sparse to Dense Representations

### 3.1 One-Hot Encoding (sparse)

```python
vocab = ["cat", "dog", "apple"]

# cat   = [1, 0, 0]
# dog   = [0, 1, 0]
# apple = [0, 0, 1]
```

Every pair of words is equally distant, so `cat` is no closer to `dog` than to `apple`.

### 3.2 Bag of Words / TF-IDF (sparse)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "I love machine learning",
    "I love deep learning",
    "I eat apple",
]

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(docs)

print(tfidf.get_feature_names_out())
print(X.toarray())
```

TF-IDF weights words by importance, but "car" and "automobile" are still treated as unrelated.

### 3.3 Dense Embeddings

```python
embeddings = {
    "cat":   [0.8, 0.1, 0.6, 0.2],
    "dog":   [0.7, 0.2, 0.5, 0.3],
    "apple": [-0.5, 0.9, -0.2, 0.7],
}
```

`cat` and `dog` are now close together, so semantic similarity is captured.

| Representation | Dimensions | Sparse? | Semantic? | Context-aware? |
|---|---|---|---|---|
| One-Hot | Vocabulary size | Yes | No | No |
| BoW / TF-IDF | Vocabulary size | Yes | No | No |
| Static embeddings | 50 to 300 | No | Yes | No |
| Contextual embeddings | 384 to 1024+ | No | Yes | Yes |

---

## 4. Measuring Similarity

### 4.1 Cosine Similarity (most popular)

$$
\text{cosine}(A, B) = \frac{A \cdot B}{\|A\| \, \|B\|}
$$

- `1`: same direction (very similar)
- `0`: unrelated (orthogonal)
- `-1`: opposite direction

```python
import numpy as np

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

cat   = [0.8, 0.1, 0.6, 0.2]
dog   = [0.7, 0.2, 0.5, 0.3]
apple = [-0.5, 0.9, -0.2, 0.7]

print("cat vs dog   :", cosine_similarity(cat, dog))     # high
print("cat vs apple :", cosine_similarity(cat, apple))   # low
```

### 4.2 Other Metrics

| Metric | Formula / Idea | Typical Use |
|---|---|---|
| **Euclidean (L2)** | `‖A − B‖` | Clustering |
| **Dot product** | `A · B` | Fast retrieval (equals cosine when vectors are normalized) |
| **Manhattan (L1)** | `Σ abs(Aᵢ − Bᵢ)` | Rare in NLP |

---

## 5. Overview of Text Embedding Techniques

```
Text Embedding Techniques
|
|-- Word Embedding (static: one word = one vector)
|     |-- Word2Vec   (CBOW, Skip-gram)
|     |-- GloVe      (global co-occurrence statistics)
|     +-- fastText   (subword character n-grams)
|
|-- Pre-Trained Embedding (contextual: vector depends on the sentence)
|     |-- ELMo       (BiLSTM)
|     +-- BERT       (Transformer encoder)
|
|-- Document Embedding
|     +-- Doc2Vec    (paragraph / document vectors)
|
+-- Advanced Embeddings
      |-- RoBERTa    (robustly optimized BERT)
      +-- DistilBERT (smaller, faster BERT)
```

### Static vs Contextual Embeddings

| | Static (Word2Vec, GloVe, fastText) | Contextual (ELMo, BERT, ...) |
|---|---|---|
| Vector for "bank" | Always the same | Changes with the sentence |
| "river **bank**" vs "money **bank**" | Identical vectors | Different vectors |
| Speed | Very fast | Slower (large models) |
| Model size | Small | Large |
| Hardware | CPU is fine | GPU recommended |

---

## 6. Word Embeddings

### 6.1 Word2Vec

**Authors:** Mikolov et al., Google, 2013.

**Idea:** Train a shallow neural network on a prediction task; the learned weights become the word vectors.

| Architecture | Task | Best For |
|---|---|---|
| **CBOW** (Continuous Bag of Words) | Predict the center word from its context words | Small datasets, frequent words, fast training |
| **Skip-gram** | Predict the context words from the center word | Larger datasets, rare words |

```
Sentence : "the quick brown fox jumps"
Window=2 , center word = "brown"

CBOW      : [the, quick, fox, jumps]  ->  brown
Skip-gram :  brown  ->  [the, quick, fox, jumps]
```

**Training optimizations:**

- **Negative sampling**: instead of a full softmax over the vocabulary, learn to distinguish true context pairs from a few random "noise" pairs.
- **Hierarchical softmax**: uses a Huffman tree to reduce the cost of the softmax.
- **Subsampling**: randomly drops very frequent words such as "the" and "a".

**Code (Gensim):**

```python
# pip install gensim
from gensim.models import Word2Vec

sentences = [
    ["i", "love", "machine", "learning"],
    ["deep", "learning", "is", "part", "of", "machine", "learning"],
    ["king", "and", "queen", "rule", "the", "kingdom"],
    ["man", "and", "woman", "live", "in", "the", "kingdom"],
]

model = Word2Vec(
    sentences=sentences,
    vector_size=100,   # embedding dimension
    window=5,          # context window size
    min_count=1,       # ignore words rarer than this
    sg=1,              # 1 = Skip-gram, 0 = CBOW
    negative=5,        # negative samples
    epochs=50,
    workers=4,
)

vec = model.wv["machine"]
print(vec.shape)                                  # (100,)
print(model.wv.most_similar("machine", topn=3))
print(model.wv.similarity("king", "queen"))

model.save("w2v.model")
model = Word2Vec.load("w2v.model")
```

**Using pre-trained Word2Vec (Google News, 300 dimensions):**

```python
import gensim.downloader as api

w2v = api.load("word2vec-google-news-300")        # about 1.6 GB download

print(w2v.most_similar("king", topn=3))
print(w2v.most_similar(positive=["king", "woman"], negative=["man"], topn=1))
# [('queen', 0.71)]
```

| Pros | Cons |
|---|---|
| Fast and lightweight | Context-independent (cannot separate word senses) |
| Captures semantics and analogies | No vector for out-of-vocabulary (OOV) words |
| Easy to train on your own data | Only looks at a local window |

---

### 6.2 GloVe (Global Vectors)

**Authors:** Pennington et al., Stanford, 2014.

**Idea:** Word2Vec only sees a local window at a time. GloVe builds a **global word co-occurrence matrix** over the whole corpus and learns vectors whose dot products approximate the log of co-occurrence counts.

$$
J = \sum_{i,j=1}^{V} f(X_{ij}) \left( w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2
$$

- `X_ij`: how often word `j` appears in the context of word `i`
- `f(X_ij)`: a weighting function that limits the influence of very frequent pairs

**Intuition: ratios of co-occurrence probabilities carry meaning.**

| | solid | gas | water |
|---|---|---|---|
| **ice** | high | low | high |
| **steam** | low | high | high |

**Code (pre-trained via Gensim):**

```python
import gensim.downloader as api

# Options: glove-wiki-gigaword-50/100/200/300, glove-twitter-25/50/100/200
glove = api.load("glove-wiki-gigaword-100")

print(glove["computer"][:5])
print(glove.most_similar("python", topn=5))
print(glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1))
```

**Code (loading the raw file manually):**

```python
import numpy as np

def load_glove(path):
    emb = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.split()
            emb[parts[0]] = np.asarray(parts[1:], dtype="float32")
    return emb

glove = load_glove("glove.6B.100d.txt")   # from nlp.stanford.edu/projects/glove
print(glove["hello"].shape)               # (100,)
```

| Pros | Cons |
|---|---|
| Uses global and local statistics | Static, no context |
| Pre-trained vectors widely available | OOV problem |
| Strong on analogy tasks | Co-occurrence matrix is memory-heavy |

---

### 6.3 fastText

**Authors:** Bojanowski et al., Facebook AI Research, 2016.

**Idea:** Represent each word as a bag of **character n-grams**. The word vector is the sum of its n-gram vectors, so unseen words can still get a vector.

```
word = "where", n = 3
n-grams: <wh, whe, her, ere, re>   plus the whole word <where>
```

**Strengths:**

- Handles **OOV words** by composing them from known subwords.
- Excellent for **morphologically rich languages** (Turkish, Finnish, German, Hindi).
- Robust to **typos** and spelling variants.

**Code (Gensim):**

```python
from gensim.models import FastText

sentences = [
    ["machine", "learning", "is", "amazing"],
    ["deep", "learning", "is", "powerful"],
    ["natural", "language", "processing", "uses", "learning"],
]

model = FastText(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=1,
    min_n=3,          # minimum character n-gram length
    max_n=6,          # maximum character n-gram length
    sg=1,
    epochs=50,
)

print(model.wv["learning"].shape)
print(model.wv["learnings"][:5])          # unseen word still gets a vector
print(model.wv.most_similar("learnin"))   # even a typo works
```

**Pre-trained fastText from Facebook:**

```python
import fasttext
import fasttext.util

fasttext.util.download_model("en", if_exists="ignore")   # cc.en.300.bin
ft = fasttext.load_model("cc.en.300.bin")

print(ft.get_word_vector("hello").shape)                 # (300,)
print(ft.get_nearest_neighbors("king"))
```

| Pros | Cons |
|---|---|
| Handles OOV words and typos | Larger models (n-gram tables) |
| 150+ pre-trained languages | Still context-independent |
| Strong for morphologically rich languages | Slightly slower than Word2Vec |

---

## 7. Pre-Trained Contextual Embeddings

Static embeddings give "bank" a single vector. **Contextual embeddings** compute each word's vector from the **entire sentence**.

```
"I deposited money in the bank."   -> bank = [0.2,  0.9, ...]   (financial)
"We sat on the river bank."        -> bank = [0.8, -0.1, ...]   (riverside)
```

### 7.1 ELMo (Embeddings from Language Models)

**Authors:** Peters et al., Allen Institute for AI, 2018.

**Architecture:**

- Character-level CNN for the input representation
- **Two-layer bidirectional LSTM** language model
- A forward LM (left to right) and a backward LM (right to left)
- Final embedding is a **task-specific weighted sum of all layers**

```
ELMo_k = gamma * ( s0*h0 + s1*h1 + s2*h2 )
                  (char-CNN) (BiLSTM L1) (BiLSTM L2)
```

| Layer | What It Captures |
|---|---|
| Lower layers | Syntax (part-of-speech, morphology) |
| Higher layers | Semantics (word sense, meaning) |

**Code (TensorFlow Hub):**

```python
# pip install tensorflow tensorflow-hub
import tensorflow as tf
import tensorflow_hub as hub

elmo = hub.load("https://tfhub.dev/google/elmo/3")

sentences = tf.constant([
    "I deposited money in the bank",
    "We sat on the river bank",
])

out = elmo.signatures["default"](sentences)
token_embeddings = out["elmo"]        # (batch, max_tokens, 1024)
sentence_vector  = out["default"]     # (batch, 1024), mean-pooled

print(token_embeddings.shape)
```

**Code (Flair, simpler API):**

```python
# pip install flair
from flair.embeddings import ELMoEmbeddings
from flair.data import Sentence

elmo = ELMoEmbeddings("small")
sent = Sentence("I sat on the river bank")
elmo.embed(sent)

for token in sent:
    print(token.text, token.embedding.shape)
```

| Pros | Cons |
|---|---|
| Context-aware | BiLSTMs are slow and hard to parallelize |
| Handles polysemy | Outperformed by Transformers |
| Character CNN handles OOV words | Largely historical today |

---

### 7.2 BERT (Bidirectional Encoder Representations from Transformers)

**Authors:** Devlin et al., Google, 2018.

**Architecture:** A stack of Transformer **encoder** layers using self-attention. Every token attends to every other token in both directions.

| Model | Layers | Hidden Size | Attention Heads | Parameters |
|---|---|---|---|---|
| BERT-Base | 12 | 768 | 12 | 110M |
| BERT-Large | 24 | 1024 | 16 | 340M |

**Pre-training tasks:**

1. **Masked Language Modeling (MLM):** mask 15% of tokens and predict them.
   ```
   "The [MASK] sat on the mat"  ->  "cat"
   ```
2. **Next Sentence Prediction (NSP):** decide whether sentence B follows sentence A.

**Input format:**

```
[CLS] sentence A [SEP] sentence B [SEP]
Input = Token Embedding + Segment Embedding + Position Embedding
```

- The output at `[CLS]` is a sentence-level representation.
- The output at each token position is a contextual word embedding.
- BERT uses **WordPiece** tokenization, so rare words split into subwords (for example `embeddings` becomes `em`, `##bed`, `##ding`, `##s`).

**Code (Hugging Face Transformers):**

```python
# pip install transformers torch
import torch
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")
model.eval()

sentences = [
    "I deposited money in the bank",
    "We sat on the river bank",
]

inputs = tokenizer(sentences, padding=True, truncation=True,
                   return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# 1) Token-level embeddings: (batch, seq_len, 768)
token_embeddings = outputs.last_hidden_state

# 2) [CLS] embedding: (batch, 768)
cls_embedding = token_embeddings[:, 0, :]

# 3) Mean pooling over real tokens (usually better for similarity)
mask = inputs["attention_mask"].unsqueeze(-1).float()
mean_embedding = (token_embeddings * mask).sum(1) / mask.sum(1)

print(token_embeddings.shape, cls_embedding.shape, mean_embedding.shape)
```

**Demonstrating that "bank" gets different vectors:**

```python
import torch.nn.functional as F

def get_word_vec(sentence, word):
    inputs = tokenizer(sentence, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[0]
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return hidden[tokens.index(word)]

v1 = get_word_vec("I deposited money in the bank", "bank")
v2 = get_word_vec("We sat on the river bank", "bank")
v3 = get_word_vec("She works at the bank downtown", "bank")

print("money-bank vs river-bank :", F.cosine_similarity(v1, v2, dim=0).item())
print("money-bank vs work-bank  :", F.cosine_similarity(v1, v3, dim=0).item())
# The second score is higher: the model is context-aware.
```

| Pros | Cons |
|---|---|
| Deep bidirectional context | Heavy (110M+ parameters) |
| State-of-the-art after fine-tuning | Maximum input of 512 tokens |
| Resolves polysemy | Raw BERT is mediocre for sentence similarity (SBERT is better) |

---

## 8. Document Embedding: Doc2Vec

**Authors:** Le and Mikolov, 2014 ("Paragraph Vector").

**Problem:** Word2Vec embeds words. How do we get one fixed-size vector for a whole paragraph or document? Averaging word vectors discards word order and much of the meaning.

**Idea:** Extend Word2Vec with an additional **paragraph ID vector** that is trained together with the word vectors and acts as a memory of the document.

| Variant | Word2Vec Analogue | Task |
|---|---|---|
| **PV-DM** (Distributed Memory) | CBOW | Predict the next word from context words plus the document vector |
| **PV-DBOW** (Distributed Bag of Words) | Skip-gram | Predict random words in the document from the document vector |

**Code (Gensim):**

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from nltk.tokenize import word_tokenize
# import nltk; nltk.download("punkt")

docs = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with many layers",
    "I love cooking Italian pasta and pizza",
    "Football is a popular sport around the world",
]

tagged = [
    TaggedDocument(words=word_tokenize(d.lower()), tags=[str(i)])
    for i, d in enumerate(docs)
]

model = Doc2Vec(
    documents=tagged,
    vector_size=50,
    window=3,
    min_count=1,
    dm=1,          # 1 = PV-DM, 0 = PV-DBOW
    epochs=100,
    workers=4,
)

# Vector of a training document
print(model.dv["0"].shape)               # (50,)

# Infer a vector for a new, unseen document
new_doc = word_tokenize("neural networks are used in AI".lower())
new_vec = model.infer_vector(new_doc)

# Most similar training documents
print(model.dv.most_similar([new_vec], topn=2))
```

| Pros | Cons |
|---|---|
| Variable-length text becomes a fixed vector | Inference is stochastic (results vary slightly) |
| Good for document similarity and clustering | Weaker than Transformer-based models |
| Lightweight | Needs a reasonably large corpus for good quality |

---

## 9. Advanced Embeddings

### 9.1 RoBERTa (Robustly Optimized BERT Approach)

**Authors:** Liu et al., Facebook AI, 2019.

**What changed relative to BERT:**

| Change | Detail |
|---|---|
| NSP removed | Next Sentence Prediction was found to add little value. |
| **Dynamic masking** | Masked positions change every epoch (BERT masks once, statically). |
| **More data** | About 160 GB of text instead of 16 GB. |
| **Larger batches** | Batch sizes up to 8K with longer training. |
| **Byte-level BPE** | A 50K-token byte-level BPE vocabulary. |
| **Full-length sequences** | Trained on sequences up to 512 tokens. |

**Code:**

```python
import torch
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("roberta-base")
model = AutoModel.from_pretrained("roberta-base")

inputs = tokenizer("Embeddings are awesome!", return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)

embeddings = out.last_hidden_state        # (1, seq_len, 768)
sentence_vec = embeddings.mean(dim=1)     # mean pooling
print(sentence_vec.shape)                 # (1, 768)
```

> Note: RoBERTa uses `<s>` and `</s>` in place of `[CLS]` and `[SEP]`.

---

### 9.2 DistilBERT

**Authors:** Sanh et al., Hugging Face, 2019.

**Technique:** **Knowledge distillation.** A small "student" model is trained to mimic a large "teacher" (BERT).

| Metric | BERT-Base | DistilBERT |
|---|---|---|
| Layers | 12 | **6** |
| Parameters | 110M | **66M** (about 40% smaller) |
| Inference speed | 1x | **about 60% faster** |
| Performance retained | 100% | **about 97%** |

**Training loss = distillation loss + MLM loss + cosine embedding loss.**

**Code:**

```python
import torch
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")

inputs = tokenizer(
    ["DistilBERT is fast and light", "BERT is bigger"],
    padding=True, truncation=True, return_tensors="pt",
)

with torch.no_grad():
    out = model(**inputs)

token_emb = out.last_hidden_state                     # (2, seq_len, 768)

mask = inputs["attention_mask"].unsqueeze(-1).float()
sent_emb = (token_emb * mask).sum(1) / mask.sum(1)
print(sent_emb.shape)                                 # (2, 768)
```

> DistilBERT has no token-type (segment) embeddings and no NSP head.

---

## 10. Sentence Embeddings (SBERT) and Modern Models

Raw BERT outputs are not optimized for comparing sentences with cosine similarity. **Sentence-BERT (SBERT)** fine-tunes BERT-style models with a siamese or triplet setup so that similar sentences land close together. It is the standard choice for **semantic search** and **Retrieval-Augmented Generation (RAG)**.

```python
# pip install sentence-transformers
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")      # 384 dimensions, fast

sentences = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What is the capital of France?",
]

emb = model.encode(sentences, convert_to_tensor=True, normalize_embeddings=True)

print(util.cos_sim(emb[0], emb[1]))   # high
print(util.cos_sim(emb[0], emb[2]))   # low
```

### Semantic Search Example

```python
corpus = [
    "Python is a programming language",
    "The cat sat on the mat",
    "Machine learning needs data",
    "I like to eat pizza",
]
corpus_emb = model.encode(corpus, convert_to_tensor=True)

query = "coding in python"
query_emb = model.encode(query, convert_to_tensor=True)

hits = util.semantic_search(query_emb, corpus_emb, top_k=2)[0]
for h in hits:
    print(corpus[h["corpus_id"]], "->", round(h["score"], 3))
```

### Modern Embedding Models

Production systems commonly use hosted APIs (OpenAI `text-embedding-3`, Cohere Embed, Voyage AI, Google Gemini embeddings) or strong open-source models (BGE, E5, GTE, Nomic Embed). These typically offer 384 to 3072 dimensions, multilingual coverage, long input windows, and sometimes adjustable output dimensions (Matryoshka embeddings).

---

## 11. Comparison and Selection Guide

| Technique | Type | Level | Context-aware | Handles OOV | Architecture | Size | Speed |
|---|---|---|---|---|---|---|---|
| **Word2Vec** | Static | Word | No | No | Shallow NN | Small | Very fast |
| **GloVe** | Static | Word | No | No | Matrix factorization | Small | Very fast |
| **fastText** | Static | Subword / word | No | Yes | Shallow NN + n-grams | Medium | Very fast |
| **ELMo** | Contextual | Word | Yes | Yes (characters) | BiLSTM | Medium | Slow |
| **BERT** | Contextual | Token / sentence | Yes | Yes (WordPiece) | Transformer | Large | Slow |
| **Doc2Vec** | Static-style | Document | No | Partly (via inference) | Shallow NN | Small | Fast |
| **RoBERTa** | Contextual | Token / sentence | Yes | Yes (BPE) | Transformer | Large | Slow |
| **DistilBERT** | Contextual | Token / sentence | Yes | Yes | Distilled Transformer | Medium | Moderate |
| **SBERT** | Contextual | Sentence | Yes | Yes | Siamese Transformer | Medium | Moderate |

### When to Use What

| Situation | Recommendation |
|---|---|
| Quick baseline, CPU only | Word2Vec, GloVe, or fastText |
| Typos, rare words, morphologically rich languages | **fastText** |
| Lightweight document clustering | Doc2Vec |
| Classification with fine-tuning | BERT or RoBERTa |
| Low latency or limited resources | **DistilBERT** |
| Semantic search, RAG, similarity | **SBERT** or a modern embedding API |

---

## 12. Evaluating Embeddings

| Type | Method | Examples |
|---|---|---|
| **Intrinsic** | Test the vectors directly | Word similarity (WordSim-353, SimLex-999), analogy tasks |
| **Extrinsic** | Measure performance on a downstream task | Classification accuracy, retrieval recall, clustering quality |
| **Benchmark suites** | Standardized multi-task comparison | **MTEB** (Massive Text Embedding Benchmark) |

For retrieval systems, common metrics include **Recall@k**, **MRR**, and **nDCG**.

---

## 13. Applications

| Application | Role of Embeddings |
|---|---|
| **Semantic search** | Embed the query and documents, then find nearest neighbors. |
| **RAG** | Retrieve relevant chunks to ground an LLM's answer. |
| **Recommendation** | Find similar items or users. |
| **Classification and sentiment** | Use embeddings as input features. |
| **Clustering and topic discovery** | Run KMeans or HDBSCAN on embeddings. |
| **Duplicate and plagiarism detection** | Flag pairs with very high cosine similarity. |
| **Machine translation** | Cross-lingual embeddings align languages. |
| **Chatbots and QA** | Match user intent to known questions. |
| **NER and POS tagging** | Token embeddings serve as features. |

### Example: Clustering

```python
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

texts = [
    "I love playing football", "Cricket is my favorite sport",
    "Python is great for ML", "I write code in JavaScript",
    "The pasta was delicious", "I cooked biryani yesterday",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(texts)

labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)
for t, l in zip(texts, labels):
    print(l, "->", t)
```

### Example: Visualization

```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

coords = PCA(n_components=2).fit_transform(X)

plt.figure(figsize=(8, 6))
plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="viridis")
for i, t in enumerate(texts):
    plt.annotate(t[:20], coords[i])
plt.title("Text Embeddings (PCA, 2D)")
plt.show()
```

### Example: Vector Search with FAISS

```python
# pip install faiss-cpu
import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
docs = ["AI is the future", "I love pizza", "Neural networks learn patterns"]

emb = model.encode(docs, normalize_embeddings=True).astype("float32")

index = faiss.IndexFlatIP(emb.shape[1])   # inner product = cosine (normalized)
index.add(emb)

q = model.encode(["deep learning"], normalize_embeddings=True).astype("float32")
scores, ids = index.search(q, k=2)

for s, i in zip(scores[0], ids[0]):
    print(docs[i], "->", round(float(s), 3))
```

---

## 14. Best Practices and Common Pitfalls

### Best Practices

1. **Normalize vectors** (L2) when using cosine similarity or dot product.
2. **Prefer mean pooling** over `[CLS]` for raw BERT-style models when you need sentence vectors.
3. **Use the same model** for queries and documents.
4. **Chunk long documents** (roughly 200 to 500 tokens) and respect the model's maximum input length.
5. **Preprocess to match the model**: lowercase and tokenize for Word2Vec and GloVe; give raw text to Transformers, because their tokenizers handle it.
6. **Use domain-specific models** for specialized text (BioBERT, LegalBERT, CodeBERT, SciBERT).
7. **Balance dimension and cost**: more dimensions usually improve quality but increase storage and latency.
8. **Use a vector database** at scale: FAISS, Chroma, Pinecone, Weaviate, Qdrant, or pgvector.
9. **Evaluate on your own data**, not only on public benchmarks.

### Common Pitfalls

| Pitfall | Why It Hurts |
|---|---|
| Mixing embeddings from different models | Vector spaces are not comparable across models. |
| Skipping normalization | Cosine and dot-product results become inconsistent. |
| Truncating long inputs silently | Important content past the token limit is ignored. |
| Using static embeddings for ambiguous words | "bank", "apple", and similar words lose meaning. |
| Ignoring bias | Embeddings reflect biases present in their training data. |
| Re-embedding without versioning | Model upgrades require re-indexing the whole corpus. |

---

## 15. Summary

```
One-Hot / BoW / TF-IDF        Sparse, no meaning
          |
          v
Word2Vec / GloVe / fastText   Dense, semantic, STATIC
          |
          v
Doc2Vec                       Document-level vectors
          |
          v
ELMo                          Contextual (BiLSTM)
          |
          v
BERT                          Contextual (Transformer)
          |
          v
RoBERTa / DistilBERT          Better / faster BERT
          |
          v
SBERT and modern APIs         Best for semantic search and RAG
```

 