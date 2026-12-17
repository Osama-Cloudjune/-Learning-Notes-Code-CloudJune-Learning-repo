# Embedding Models: Code Implementation

## Setup
Python 3 and an internet connection for model downloads are needed.

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```text
numpy
scikit-learn
gensim
torch
torchvision
transformers
sentence-transformers
datasets
accelerate
librosa
soundfile
resampy
pillow
```

**Google Colab:** upload `embedding_code.zip`, then run:

```python
!unzip -o embedding_code.zip
%cd embedding_code
!pip install -q -r requirements.txt
!python 01_working_pipeline.py
```

> Note: the code has been syntax-checked only. It has not been run end to end.

## 1. Working pipeline
**File:** `01_working_pipeline.py`

Builds TF-IDF features, reduces them with PCA and runs a similarity search.

```python
"""Embedding model kaise kaam karta hai: Input -> Preprocess -> Features -> PCA -> Embedding"""
import re
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# STEP 1: Raw input data
docs = [
    "The cat sat on the mat!", "A kitten is sleeping on the rug.",
    "Stock markets fell sharply today.", "Investors sold shares as the market dropped.",
    "The dog played in the garden.", "A puppy is running in the park.",
]

# Preprocessing: lowercase, punctuation hatao
def preprocess(text):
    return re.sub(r"[^a-z\s]", "", text.lower()).strip()

clean = [preprocess(d) for d in docs]

# STEP 2: Feature extraction (high dimensional TF-IDF)
vectorizer = TfidfVectorizer(stop_words="english")
features = vectorizer.fit_transform(clean).toarray()
print("High-dimensional shape:", features.shape)

# STEP 3: Dimensionality reduction
pca = PCA(n_components=4, random_state=42)
reduced = pca.fit_transform(features)
print("Reduced shape:", reduced.shape)
print("Information retained:", round(pca.explained_variance_ratio_.sum(), 3))

# STEP 4: Output embedding, phir downstream task (similarity search)
embeddings = normalize(reduced)
query = "market shares dropped"
q = normalize(pca.transform(vectorizer.transform([preprocess(query)]).toarray()))
scores = cosine_similarity(q, embeddings)[0]
for i in scores.argsort()[::-1][:3]:
    print(f"{scores[i]:.3f}  {docs[i]}")
# Note: TF-IDF sirf words match karta hai. Real semantic meaning ke liye file 02/03 dekho.
```

**Output to expect:** Shapes before and after PCA, then the three closest documents.

## 2. Word embeddings
**File:** `02_word_embeddings.py`

Trains Word2Vec (CBOW and Skip-gram), queries GloVe and compares BERT vectors of the word "bank".

```python
"""Word embeddings: Word2Vec (CBOW, Skip-gram), GloVe, BERT"""
import torch
import gensim.downloader as api
from gensim.models import Word2Vec
from transformers import AutoModel, AutoTokenizer

sentences = [s.split() for s in [
    "king rules the kingdom", "queen rules the kingdom",
    "man works in the city", "woman works in the city",
    "dog chases the cat", "cat drinks milk", "dog drinks water",
]]

# Word2Vec: sg=0 CBOW (context se word), sg=1 Skip-gram (word se context)
for sg, name in [(0, "CBOW"), (1, "Skip-gram")]:
    model = Word2Vec(sentences, vector_size=50, window=2, min_count=1,
                     sg=sg, epochs=200, seed=42, workers=1)
    print(name, "shape:", model.wv["king"].shape)
    print(name, "similar to king:", model.wv.most_similar("king", topn=3))
# Data bahut chhota hai, isliye results sirf demo ke liye hain.

# GloVe: co-occurrence statistics par trained (pehli baar download hoga)
glove = api.load("glove-wiki-gigaword-50")
print("king - man + woman =", glove.most_similar(["king", "woman"], ["man"], topn=3))
print("odd one out:", glove.doesnt_match(["apple", "banana", "mango", "car"]))

# BERT: contextual, same word ka vector sentence ke hisaab se badalta hai
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = AutoModel.from_pretrained("bert-base-uncased").eval()

def word_vector(sentence, word):
    enc = tok(sentence, return_tensors="pt")
    with torch.no_grad():
        hidden = bert(**enc).last_hidden_state[0]
    idx = enc.input_ids[0].tolist().index(tok.convert_tokens_to_ids(word))
    return hidden[idx]

a = word_vector("he sat on the bank of the river", "bank")
b = word_vector("she deposited money in the bank", "bank")
c = word_vector("the bank approved my loan", "bank")
cos = torch.nn.functional.cosine_similarity
print("river bank vs money bank:", cos(a, b, dim=0).item())
print("money bank vs loan bank :", cos(b, c, dim=0).item())
```

**Output to expect:** Similar words, an analogy result and contextual similarity scores.

## 3. Sentence and document embeddings
**File:** `03_sentence_document.py`

Trains Doc2Vec, shows an untrained InferSent-style encoder and searches with Sentence-BERT.

```python
"""Sentence/Document embeddings: Doc2Vec, InferSent architecture, modern SBERT"""
import torch
import torch.nn as nn
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sentence_transformers import SentenceTransformer, util

docs = [
    "machine learning finds patterns in data",
    "deep learning uses neural networks",
    "cricket is a popular sport in india",
    "the team won the match by five wickets",
]

# 1. Doc2Vec
tagged = [TaggedDocument(d.split(), [i]) for i, d in enumerate(docs)]
d2v = Doc2Vec(tagged, vector_size=50, window=3, min_count=1, epochs=100, seed=42, workers=1)
vec = d2v.infer_vector("neural networks learn from data".split())
print("Doc2Vec similar docs:", d2v.dv.most_similar([vec], topn=2))

# 2. InferSent ka architecture: BiLSTM + max pooling
# Yeh UNTRAINED hai. Original InferSent NLI data par trained tha.
class InferSentEncoder(nn.Module):
    def __init__(self, vocab_size, emb=100, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)

    def forward(self, ids):
        out, _ = self.lstm(self.embedding(ids))
        out = out.masked_fill((ids == 0).unsqueeze(-1), float("-inf"))
        return out.max(dim=1).values

vocab = {w: i + 1 for i, w in enumerate(sorted({w for d in docs for w in d.split()}))}
ids = nn.utils.rnn.pad_sequence(
    [torch.tensor([vocab[w] for w in d.split()]) for d in docs], batch_first=True)
print("InferSent-style shape:", InferSentEncoder(len(vocab) + 1)(ids).shape)

# 3. Sentence-BERT (aaj kal ka practical choice)
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(docs, normalize_embeddings=True)
query = model.encode("who won the game?", normalize_embeddings=True)
for hit in util.semantic_search(query, emb, top_k=2)[0]:
    print(round(hit["score"], 3), docs[hit["corpus_id"]])
```

**Output to expect:** Similar documents, the encoder output shape and search results.

## 4. Audio embeddings
**File:** `04_audio.py`

Extracts VGGish and Wav2Vec2 embeddings and transcribes speech. Add `speech.wav` for a meaningful transcript; otherwise a test tone is used.

```python
"""Audio embeddings: VGGish aur Wav2Vec2"""
import os
import numpy as np
import torch
import librosa
from transformers import Wav2Vec2Model, Wav2Vec2ForCTC, Wav2Vec2Processor

SR = 16000
if os.path.exists("speech.wav"):          # apni file yahan rakho
    audio, _ = librosa.load("speech.wav", sr=SR, mono=True)
else:                                     # warna 3 second ki test tone
    t = np.linspace(0, 3, 3 * SR, endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

# 1. VGGish: har ~1 second ke liye 128-d embedding
vggish = torch.hub.load("harritaylor/torchvggish", "vggish", trust_repo=True).eval()
with torch.no_grad():
    v = vggish.forward(audio, SR)
print("VGGish shape:", v.shape)

# 2. Wav2Vec2: raw waveform se embedding
name = "facebook/wav2vec2-base-960h"
processor = Wav2Vec2Processor.from_pretrained(name)
encoder = Wav2Vec2Model.from_pretrained(name).eval()
inputs = processor(audio, sampling_rate=SR, return_tensors="pt")
with torch.no_grad():
    frames = encoder(inputs.input_values).last_hidden_state
print("Wav2Vec2 clip embedding:", frames.mean(dim=1).shape)

# 3. Speech-to-text (real speech file ke saath hi meaningful)
asr = Wav2Vec2ForCTC.from_pretrained(name).eval()
with torch.no_grad():
    logits = asr(inputs.input_values).logits
print("Text:", processor.batch_decode(logits.argmax(dim=-1))[0])
```

**Output to expect:** Embedding shapes and transcribed text.

## 5. Image embeddings
**File:** `05_image.py`

Extracts ResNet50 and VGG16 features and matches text to images with CLIP, using generated shapes.

```python
"""Image embeddings: ResNet, VGG, CLIP"""
import torch
from PIL import Image, ImageDraw
from torchvision import models
from sentence_transformers import SentenceTransformer, util

def make(shape, color):
    img = Image.new("RGB", (224, 224), "white")
    getattr(ImageDraw.Draw(img), shape)([50, 50, 170, 170], fill=color)
    return img

names = ["red circle", "red square", "blue circle"]
images = [make("ellipse", "red"), make("rectangle", "red"), make("ellipse", "blue")]

# 1. ResNet-50: last classification layer hatao -> 2048-d embedding
rw = models.ResNet50_Weights.DEFAULT
resnet = models.resnet50(weights=rw)
resnet.fc = torch.nn.Identity()
resnet.eval()

# 2. VGG16: aakhri layer hatao -> 4096-d embedding
vw = models.VGG16_Weights.DEFAULT
vgg = models.vgg16(weights=vw)
vgg.classifier = vgg.classifier[:-1]
vgg.eval()

for label, model, weights in [("ResNet50", resnet, rw), ("VGG16", vgg, vw)]:
    prep = weights.transforms()
    batch = torch.stack([prep(i) for i in images])
    with torch.no_grad():
        emb = model(batch)
    print(label, emb.shape, "\n", util.cos_sim(emb, emb))

# 3. CLIP: image aur text same vector space mein
clip = SentenceTransformer("clip-ViT-B-32")
img_emb = clip.encode(images)
for query in ["a red circle", "a blue round shape", "a square"]:
    scores = util.cos_sim(clip.encode(query), img_emb)[0]
    print(f"{query!r} -> {names[int(scores.argmax())]}")
```

**Output to expect:** Similarity matrices and the best image for each query.

## 6. Choosing and fine-tuning a model
**File:** `06_choosing_model.py`

Compares two sentence models on speed and accuracy, then fine-tunes one. The data is tiny and only demonstrates the method.

```python
"""Sahi model kaise chunein: data type, task, speed vs accuracy, dataset size"""
import time
from datasets import Dataset
from sklearn.linear_model import LogisticRegression
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments, losses)

# 1 & 2. Data type aur task ke hisaab se suggestion
def choose_model(data_type, task="general"):
    if task == "recommendation":
        return "Collaborative filtering / recommendation embeddings"
    return {"text": "Sentence-BERT / BERT", "image": "ResNet / CLIP",
            "audio": "Wav2Vec2 / VGGish"}.get(data_type, "Domain-specific model")

print(choose_model("text", "sentiment"))
print(choose_model("image"))

# 3. Speed vs accuracy benchmark
train_x = ["great product", "loved it", "amazing quality", "very happy",
           "worst purchase", "hated it", "poor quality", "very disappointed"]
train_y = [1, 1, 1, 1, 0, 0, 0, 0]
test_x = ["excellent item", "really good", "terrible thing", "not worth the money"]
test_y = [1, 1, 0, 0]

def evaluate(model, label):
    start = time.time()
    a, b = model.encode(train_x), model.encode(test_x)
    taken = time.time() - start
    acc = LogisticRegression().fit(a, train_y).score(b, test_y)
    print(f"{label}: dim={a.shape[1]} time={taken:.2f}s accuracy={acc:.2f}")

for name in ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]:
    evaluate(SentenceTransformer(name), name)

# 4. Chhota dataset: pretrained model ko apne domain par fine-tune karo
model = SentenceTransformer("all-MiniLM-L6-v2")
pairs = Dataset.from_dict({
    "anchor": ["how to reset password", "where is my order", "refund status", "cancel subscription"],
    "positive": ["I forgot my login credentials", "track my delivery",
                 "when will I get my money back", "stop my monthly plan"],
})
args = SentenceTransformerTrainingArguments(
    output_dir="finetuned", num_train_epochs=2, per_device_train_batch_size=2,
    report_to="none", save_strategy="no")
SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs,
                           loss=losses.MultipleNegativesRankingLoss(model)).train()
evaluate(model, "fine-tuned MiniLM")
# 4 test examples se accuracy ka pakka andaza nahi lagta; apna bada test set use karo.
```

**Output to expect:** Dimension, time and accuracy per model.

## 7. Applications
**File:** `07_applications.py`

Implements document search, product recommendation and time series clustering.

```python
"""Applications: document search, recommendation, time series
(Image search: 05_image.py, speech recognition: 04_audio.py)"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

# 1. Document search engine
docs = ["Python is used for data science", "The Taj Mahal is in Agra",
        "Neural networks power modern AI", "Biryani is a famous rice dish"]
index = model.encode(docs, normalize_embeddings=True)

def search(query, k=2):
    scores = index @ model.encode(query, normalize_embeddings=True)
    return [(docs[i], round(float(scores[i]), 3)) for i in scores.argsort()[::-1][:k]]

print(search("monuments in India"))

# 2. Product recommendation: purchase history ka average = user vector
products = ["running shoes", "sports socks", "yoga mat", "laptop", "wireless mouse", "fitness band"]
p = model.encode(products, normalize_embeddings=True)
history = [0, 2]
user = p[history].mean(axis=0)
scores = util.cos_sim(user, p)[0]
recs = [products[i] for i in scores.argsort(descending=True).tolist() if i not in history]
print("Recommended:", recs[:3])

# 3. Time series embeddings: windows -> PCA -> patterns dhundo
rng = np.random.default_rng(42)
x = np.linspace(0, 10, 50)
series = np.array([np.sin(x + rng.random()) + rng.normal(0, .1, 50) for _ in range(30)] +
                  [x / 5 + rng.normal(0, .1, 50) for _ in range(30)])
emb = PCA(n_components=3).fit_transform(StandardScaler().fit_transform(series))
labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(emb)
print("Sine group:", labels[:30])
print("Trend group:", labels[30:])

# 4. Music discovery: har song ka VGGish vector (04_audio.py) nikaal kar
# mean lo, phir upar wale search() jaisa cosine similarity lagao.
```

**Output to expect:** Search hits, recommended products and cluster labels.
