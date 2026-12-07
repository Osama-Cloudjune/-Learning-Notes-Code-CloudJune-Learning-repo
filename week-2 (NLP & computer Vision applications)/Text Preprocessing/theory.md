# NLP: Text Preprocessing & Text Representation (Theory + Short Code)

Raw text (tweets, reviews, news articles) is messy: mixed capitalization, punctuation, emojis, and filler words. Machines cannot work with text directly, so we first **clean it (preprocessing)** and then **convert it into numbers (vectors)**.

```
Raw Text → Preprocessing → Text Representation → ML / DL Model
```

**One-time setup:**
```python
import nltk
for p in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(p)
```

---

# PART 1: Preprocessing Techniques

## 1. Tokenization

**Theory:** Splitting text into smaller units called **tokens**. A token can be a word, a sentence, or a character. This is usually the first step, because every later step operates on tokens.

- **Word tokenization:** sentence → words
- **Sentence tokenization:** paragraph → sentences

```python
from nltk.tokenize import word_tokenize, sent_tokenize

text = "NLP is fun. I love learning it!"
print(sent_tokenize(text))   # ['NLP is fun.', 'I love learning it!']
print(word_tokenize(text))   # ['NLP','is','fun','.','I','love','learning','it','!']
```

---

## 2. Stopword Removal

**Theory:** Stopwords are very common words that carry little meaning on their own: *is, the, a, an, in, on, and*. Removing them shrinks the data and lets the model focus on informative words.

**Caution:** In tasks like sentiment analysis, words such as *not* matter. Removing them can flip the meaning ("not good" → "good").

```python
from nltk.corpus import stopwords

stop = set(stopwords.words("english"))
words = word_tokenize("this is a very simple example of stopword removal")
print([w for w in words if w not in stop])
# ['simple', 'example', 'stopword', 'removal']
```

---

## 3. Punctuation Removal

**Theory:** Punctuation (`. , ! ? ; :`) often adds little value to analysis, so it is removed. This keeps the vocabulary smaller and cleaner.

```python
import string

text = "Hello!!! How's it going? #NLP"
clean = text.translate(str.maketrans("", "", string.punctuation))
print(clean)   # Hello Hows it going NLP
```

---

## 4. Stemming

**Theory:** Reducing a word to its **root/stem** by chopping off suffixes using fixed rules. It is fast, but the result may not be a real word.

| Word | Stem |
|------|------|
| running | run |
| studies | studi (not a real word) |
| happily | happili |

**Popular stemmers:** Porter, Snowball, Lancaster (Lancaster is the most aggressive).

```python
from nltk.stem import PorterStemmer

ps = PorterStemmer()
for w in ["running", "flies", "studies", "better"]:
    print(w, "->", ps.stem(w))
# running -> run | flies -> fli | studies -> studi | better -> better
```

---

## 5. Lemmatization

**Theory:** Converting a word to its **dictionary form (lemma)**, using vocabulary and grammar. It is slower than stemming but **more accurate**, and the output is always a valid word. Supplying the POS tag improves the result.

| Word | POS | Lemma |
|------|-----|-------|
| better | adjective | good |
| running | verb | run |
| mice | noun | mouse |

```python
from nltk.stem import WordNetLemmatizer

wl = WordNetLemmatizer()
print(wl.lemmatize("better", pos="a"))   # good
print(wl.lemmatize("running", pos="v"))  # run
print(wl.lemmatize("mice"))              # mouse
```

> **Stemming vs Lemmatization:** Need speed → stemming. Need accuracy and meaningful words → lemmatization.

---

## 6. Text Normalization

**Theory:** Converting text into one **standard, consistent form** so that "Hello", "hello", and "HELLO" are treated as the same word. It typically includes:

- Lowercasing
- Removing URLs, HTML tags, numbers, and emojis
- Removing extra whitespace
- Expanding contractions and slang (don't → do not, u → you)
- Spelling correction

```python
import re

text = "  Check THIS out!!! https://abc.com   It's 100% GREAT 😀 "
text = text.lower()                          # lowercase
text = re.sub(r"http\S+", "", text)          # remove URLs
text = re.sub(r"[^a-z\s]", "", text)         # keep letters only
text = re.sub(r"\s+", " ", text).strip()     # collapse spaces
print(text)   # check this out its great
```

---

## 7. POS (Parts of Speech) Tagging

**Theory:** Assigning each word its grammatical role: noun, verb, adjective, adverb, and so on. It helps with understanding sentence structure, lemmatization, named entity recognition, and information extraction.

| Tag | Meaning |
|-----|---------|
| NN | Noun |
| VB / VBZ / VBG | Verb forms |
| JJ | Adjective |
| RB | Adverb |
| DT | Determiner (the, a) |

```python
from nltk import pos_tag

tokens = word_tokenize("The quick fox jumps over the lazy dog")
print(pos_tag(tokens))
# [('The','DT'), ('quick','JJ'), ('fox','NN'), ('jumps','VBZ'), ...]
```

---

## 8. Parsing

**Theory:** Extracting the **grammatical structure (syntax)** of a sentence, i.e., how words relate to each other. (The GFG link points to compiler parsing; in NLP this means *syntactic parsing*.)

**Two main types:**
1. **Constituency parsing:** breaks a sentence into nested phrases (NP, VP) as a tree.
2. **Dependency parsing:** shows head–dependent relations between words (subject, object).

```python
# pip install spacy && python -m spacy download en_core_web_sm
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The cat chased the mouse")
for t in doc:
    print(f"{t.text:8} {t.dep_:8} head={t.head.text}")
# cat  nsubj  head=chased   |   mouse  dobj  head=chased
```

---

## Full Preprocessing Pipeline

```python
import re, string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop, lem = set(stopwords.words("english")), WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    return [lem.lemmatize(w) for w in tokens if w not in stop]

print(preprocess("The 3 cats are running quickly towards https://x.com!"))
# ['cat', 'running', 'quickly', 'towards']
```

---

# PART 2: Text Representation Techniques

**Idea:** ML models only understand numbers, so text is converted into numerical vectors.

**Common sample corpus (used in all examples below):**
```python
docs = ["I love NLP", "I love machine learning", "NLP is fun"]
```

## 1. One-Hot Encoding

**Theory:** Each word in the vocabulary gets a vector with **a single 1** at its own position and 0 everywhere else. It is simple, but:
- Vectors grow with vocabulary size (**sparse**, very high-dimensional)
- It does **not capture meaning or similarity** between words
- It ignores word order and frequency

Example, vocab = [I, love, NLP]: `love` → `[0, 1, 0]`

```python
from sklearn.preprocessing import OneHotEncoder
import numpy as np

vocab = np.array(["I", "love", "NLP"]).reshape(-1, 1)
enc = OneHotEncoder(sparse_output=False).fit(vocab)
print(enc.transform([["love"]]))   # [[0. 1. 0.]]
```

---

## 2. Bag of Words (BoW)

**Theory:** Represents a whole document as a vector of **word counts**. Word order is ignored, as if all words were tossed into a "bag". Each column is a word and each row is a document.

**Pros:** Simple and fast.
**Cons:** Loses order and context, over-weights common words, high dimensionality.

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer()
X = cv.fit_transform(docs)
print(cv.get_feature_names_out())  # ['fun' 'is' 'learning' 'love' 'machine' 'nlp']
print(X.toarray())
# [[0 0 0 1 0 1]
#  [0 0 1 1 1 0]
#  [1 1 0 0 0 1]]
```

---

## 3. TF-IDF (Term Frequency–Inverse Document Frequency)

**Theory:** Fixes BoW's weakness by giving more weight to words that are **frequent in one document but rare across the corpus**. Words that appear in nearly every document (like "the") get a low weight.

```
TF(t, d)  = (count of t in d) / (total words in d)
IDF(t)    = log( N / df(t) )       # N = total docs, df = docs containing t
TF-IDF    = TF × IDF
```

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tf = TfidfVectorizer()
X = tf.fit_transform(docs)
print(tf.get_feature_names_out())
print(X.toarray().round(2))
```

> "love" and "nlp" each appear in two documents, so they get a lower weight than "fun" or "machine", which appear in only one.

---

## 4. N-Gram Language Modeling

**Theory:** An **N-gram** is a sequence of N consecutive words.
- Unigram (N=1): `I`, `love`
- Bigram (N=2): `I love`, `love NLP`
- Trigram (N=3): `I love NLP`

A **language model** predicts the next word's probability from the previous (N−1) words (the Markov assumption):

```
Bigram:  P(w_n | w_{n-1}) = Count(w_{n-1}, w_n) / Count(w_{n-1})
```

**Uses:** autocomplete, spell checking, speech recognition.
**Limits:** data becomes sparse for large N, and long-range context is not captured.

```python
from nltk import ngrams, ConditionalFreqDist

tokens = "i love nlp i love python".split()
print(list(ngrams(tokens, 2)))   # [('i','love'), ('love','nlp'), ...]

# P(nlp | love)
cfd = ConditionalFreqDist(ngrams(tokens, 2))
print(cfd["love"].freq("nlp"))   # 0.5
```

N-grams can also be used inside BoW/TF-IDF: `CountVectorizer(ngram_range=(1, 2))`

---

## 5. Latent Semantic Analysis (LSA)

**Theory:** Applies **SVD (Singular Value Decomposition)** to the BoW/TF-IDF matrix to reduce dimensions and uncover **hidden (latent) semantic concepts** in words and documents. Synonyms (e.g., "car" and "automobile") end up close together, and noise is reduced.

```
A (docs × terms)  ≈  U · Σ · Vᵀ   (keep only the top-k singular values)
```

**Pros:** Dimensionality reduction, handles synonymy.
**Cons:** Linear method, topics are hard to interpret, produces negative values.

```python
from sklearn.decomposition import TruncatedSVD

X = TfidfVectorizer().fit_transform(docs)
lsa = TruncatedSVD(n_components=2, random_state=0)
doc_topics = lsa.fit_transform(X)     # each doc is now a 2-D vector
print(doc_topics.round(2))
```

---

## 6. Latent Dirichlet Allocation (LDA)

**Theory:** A **probabilistic topic model** that assumes:
- Every document is a **mixture of topics** (e.g., 70% sports + 30% politics)
- Every topic is a **distribution over words**

The model learns both distributions from the data, without labels (unsupervised). Its input is **BoW counts**, not TF-IDF.

**Key parameters:** `α` (document-topic sparsity) and `β` (topic-word sparsity).

**LSA vs LDA:** LSA uses linear algebra (SVD); LDA is probabilistic and gives more interpretable topics.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

cv = CountVectorizer(stop_words="english")
X = cv.fit_transform(docs)

lda = LatentDirichletAllocation(n_components=2, random_state=0).fit(X)
words = cv.get_feature_names_out()
for i, topic in enumerate(lda.components_):
    top = [words[j] for j in topic.argsort()[-3:]]
    print(f"Topic {i}: {top}")
```

---

# Quick Comparison Table

| Technique | What it does | Order/Context | Semantic meaning | Dimensionality |
|-----------|--------------|---------------|------------------|----------------|
| One-Hot | Word → 0/1 vector | No | No | Very high |
| BoW | Word counts | No | No | High |
| TF-IDF | Weighted counts | No | No | High |
| N-Gram | Word sequences | Partial (local) | No | Very high |
| LSA | Hidden concepts via SVD | No | Yes (some) | Low |
| LDA | Probabilistic topics | No | Yes (topics) | Low |

