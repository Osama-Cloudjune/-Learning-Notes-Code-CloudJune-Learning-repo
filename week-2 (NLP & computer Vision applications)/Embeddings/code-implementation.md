# Embeddings — Code Implementation (Short)

```bash
pip install gensim transformers torch sentence-transformers fasttext
```

---

## 1. Word2Vec

```python
from gensim.models import Word2Vec

sentences = [["i", "love", "machine", "learning"],
             ["deep", "learning", "is", "fun"]]

model = Word2Vec(sentences, vector_size=100, window=5,
                 min_count=1, sg=1)   # sg=1 Skip-gram, 0 CBOW

print(model.wv["learning"].shape)
print(model.wv.most_similar("machine", topn=2))
```

## 2. GloVe (pre-trained)

```python
import gensim.downloader as api

glove = api.load("glove-wiki-gigaword-100")
print(glove.most_similar("king", topn=3))
```

## 3. fastText

```python
from gensim.models import FastText

model = FastText(sentences, vector_size=100, window=5,
                 min_count=1, min_n=3, max_n=6)

print(model.wv["learnings"].shape)   # OOV word bhi chalega
```

## 4. ELMo

```python
# pip install flair
from flair.embeddings import ELMoEmbeddings
from flair.data import Sentence

elmo = ELMoEmbeddings("small")
s = Sentence("We sat on the river bank")
elmo.embed(s)
print(s[5].embedding.shape)
```

## 5. BERT

```python
import torch
from transformers import AutoTokenizer, AutoModel

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

inputs = tok("Embeddings are awesome", return_tensors="pt")
with torch.no_grad():
    out = model(**inputs).last_hidden_state   # (1, seq_len, 768)

cls_vec = out[:, 0, :]        # [CLS] embedding
mean_vec = out.mean(dim=1)    # mean pooling
```

## 6. Doc2Vec

```python
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

docs = ["machine learning is ai", "i love pizza and pasta"]
tagged = [TaggedDocument(d.split(), [str(i)]) for i, d in enumerate(docs)]

model = Doc2Vec(tagged, vector_size=50, min_count=1, epochs=50)

print(model.dv["0"].shape)
print(model.infer_vector("deep learning".split()).shape)
```

## 7. RoBERTa

```python
tok = AutoTokenizer.from_pretrained("roberta-base")
model = AutoModel.from_pretrained("roberta-base")

inputs = tok("Embeddings are awesome", return_tensors="pt")
with torch.no_grad():
    vec = model(**inputs).last_hidden_state.mean(dim=1)   # (1, 768)
```

## 8. DistilBERT

```python
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")

inputs = tok("Embeddings are awesome", return_tensors="pt")
with torch.no_grad():
    vec = model(**inputs).last_hidden_state.mean(dim=1)   # (1, 768)
```

## 9. Sentence-BERT (Bonus)

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(["How to reset password?",
                    "I forgot my login",
                    "Capital of France?"], normalize_embeddings=True)

print(util.cos_sim(emb[0], emb[1]))   # high
print(util.cos_sim(emb[0], emb[2]))   # low
```

---

## Cosine Similarity (manual)

```python
import numpy as np

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

---

## Quick Cheat Sheet

| Model | Library | Output dim |
|---|---|---|
| Word2Vec | gensim | custom (100–300) |
| GloVe | gensim downloader | 50–300 |
| fastText | gensim / fasttext | 100–300 |
| ELMo | flair / tf-hub | 1024 |
| BERT / RoBERTa / DistilBERT | transformers | 768 |
| Doc2Vec | gensim | custom |
| SBERT (MiniLM) | sentence-transformers | 384 |