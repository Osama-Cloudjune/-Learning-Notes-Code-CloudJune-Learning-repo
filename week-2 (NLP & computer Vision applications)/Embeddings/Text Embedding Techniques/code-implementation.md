import numpy as np
import torch
from gensim.models import Word2Vec, FastText
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# --- Data ---
texts = [
    "I love machine learning",
    "I enjoy deep learning",
    "Cats are cute animals",
]
tokens = [t.lower().split() for t in texts]

def show(name, vecs):
    sims = cosine_similarity(vecs)
    print(f"{name:12s} | ML vs DL: {sims[0,1]:.2f} | ML vs Cats: {sims[0,2]:.2f}")

def avg(model, toks):
    return np.mean([model.wv[w] for w in toks if w in model.wv], axis=0)

# 1. Word2Vec (average of word vectors)
w2v = Word2Vec(tokens, vector_size=50, min_count=1, epochs=100, sg=1)
show("Word2Vec", [avg(w2v, t) for t in tokens])

# 2. fastText
ft = FastText(tokens, vector_size=50, min_count=1, epochs=100)
show("fastText", [avg(ft, t) for t in tokens])

# 3. Doc2Vec
d2v = Doc2Vec([TaggedDocument(t, [i]) for i, t in enumerate(tokens)],
              vector_size=50, min_count=1, epochs=100)
show("Doc2Vec", [d2v.infer_vector(t) for t in tokens])

# 4. Transformer models (BERT / RoBERTa / DistilBERT) with mean pooling
def hf_embed(name):
    tok, mdl = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name)
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.no_grad():
        out = mdl(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1)
    return ((out * mask).sum(1) / mask.sum(1)).numpy()   # masked mean pooling

for name in ["bert-base-uncased", "roberta-base", "distilbert-base-uncased"]:
    show(name.split("-")[0], hf_embed(name))

# 5. Sentence-Transformers (best for semantic similarity)
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
show("SBERT", st.encode(texts))