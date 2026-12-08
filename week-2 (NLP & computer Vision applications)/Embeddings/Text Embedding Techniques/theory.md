# Text Embedding Techniques

Text embeddings convert text into **dense numeric vectors** so that texts with similar meaning lie close together in vector space (measured by cosine similarity).

```
pip install gensim transformers torch sentence-transformers
```

---

## 1. Word Embeddings (static)

Each word gets **one fixed vector**, regardless of context ("bank" in *river bank* and *bank loan* has the same vector).

### Word2Vec
Learns vectors by predicting words from their neighbours.
- **CBOW**: predict the target word from context.
- **Skip-gram**: predict context words from the target (better for rare words).

```python
from gensim.models import Word2Vec

sentences = [["i", "love", "machine", "learning"],
             ["deep", "learning", "is", "fun"],
             ["i", "love", "deep", "learning"]]

model = Word2Vec(sentences, vector_size=50, window=3, min_count=1, sg=1)  # sg=1 -> skip-gram
print(model.wv["learning"][:5])
print(model.wv.most_similar("learning", topn=2))
```

### GloVe
Uses **global word co-occurrence statistics** of the whole corpus (matrix factorisation idea) instead of local windows only.

```python
import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-50")
print(glove.most_similar("king", topn=3))
print(glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1))  # ~ queen
```

### fastText
Represents a word as a **bag of character n-grams**, so it can build vectors for **out-of-vocabulary / misspelled words**.

```python
from gensim.models import FastText

ft = FastText(sentences, vector_size=50, window=3, min_count=1)
print(ft.wv["learnin"][:5])   # misspelled / unseen word still gets a vector
```

---

## 2. Pre-Trained (contextual) Embeddings

Vector of a word **depends on its sentence**, so "bank" gets different vectors in different contexts.

### ELMo
Uses a **bi-directional LSTM** language model; embedding = weighted combination of its layers. Largely replaced by Transformers.

```python
# ELMo is available via AllenNLP / TF-Hub (older stack), shown for reference:
# import tensorflow_hub as hub
# elmo = hub.load("https://tfhub.dev/google/elmo/3")
# vectors = elmo.signatures["default"](tf.constant(["I went to the bank"]))["elmo"]
```

### BERT
**Transformer encoder**, trained bidirectionally with **Masked Language Modeling** + Next Sentence Prediction. Outputs a contextual vector per token (`[CLS]` often used for the whole sentence).

```python
from transformers import AutoTokenizer, AutoModel
import torch

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased")

inputs = tok("I deposited money in the bank", return_tensors="pt")
with torch.no_grad():
    out = bert(**inputs)

token_vecs = out.last_hidden_state          # (1, seq_len, 768)
sentence_vec = token_vecs.mean(dim=1)       # mean pooling -> (1, 768)
print(sentence_vec.shape)
```

---

## 3. Document Embedding

### Doc2Vec
Extends Word2Vec by adding a **paragraph/document ID vector**, giving one fixed vector per document.

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

docs = ["I love machine learning", "Deep learning is fun", "Cats are cute animals"]
tagged = [TaggedDocument(d.lower().split(), [i]) for i, d in enumerate(docs)]

d2v = Doc2Vec(tagged, vector_size=50, window=3, min_count=1, epochs=40)
new_vec = d2v.infer_vector("i enjoy deep learning".split())
print(d2v.dv.most_similar([new_vec], topn=2))
```

---

## 4. Advanced Embeddings

### RoBERTa
**Optimised BERT**: more data, longer training, larger batches, dynamic masking, **no Next Sentence Prediction**. Generally better accuracy than BERT.

### DistilBERT
**Distilled BERT** via knowledge distillation: ~40% smaller, ~60% faster, keeps ~97% of BERT's performance. Good for production/low latency.

```python
from transformers import AutoTokenizer, AutoModel
import torch

def embed(model_name, text):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name)
    inputs = tok(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        out = mdl(**inputs)
    return out.last_hidden_state.mean(dim=1)

print(embed("roberta-base", "Embeddings capture meaning").shape)            # (1, 768)
print(embed("distilbert-base-uncased", "Embeddings capture meaning").shape) # (1, 768)
```

### Bonus: Sentence-level embeddings (best for semantic search)

```python
from sentence_transformers import SentenceTransformer, util

m = SentenceTransformer("all-MiniLM-L6-v2")
emb = m.encode(["How do I reset my password?", "Steps to change account password", "Best pizza in town"])
print(util.cos_sim(emb[0], emb[1:]))   # high for #2, low for #3
```

---

## Quick Comparison

| Technique | Type | Context-aware | Handles OOV | Output | Key idea |
|---|---|---|---|---|---|
| Word2Vec | Static word | No | No | Word vector | Predict from local context |
| GloVe | Static word | No | No | Word vector | Global co-occurrence |
| fastText | Static word | No | Yes | Word vector | Character n-grams |
| ELMo | Contextual | Yes | Partly | Token vector | Bi-LSTM LM |
| BERT | Contextual | Yes | Yes (subword) | Token vector | Masked LM, Transformer |
| Doc2Vec | Document | No | No | Doc vector | Paragraph ID vector |
| RoBERTa | Contextual | Yes | Yes (subword) | Token vector | Better-trained BERT |
| DistilBERT | Contextual | Yes | Yes (subword) | Token vector | Smaller, faster BERT |