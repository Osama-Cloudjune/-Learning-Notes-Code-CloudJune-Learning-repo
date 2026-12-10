# Hugging Face: Complete Theory and Practical Notes

> Compiled from the **Hugging Face Crash Course** notebook, handwritten and typed class notes (screenshots), and the author's own Hub profile.
> Order: Basics → Hub → Datasets → Tokenizers → Models → Pipelines → Evaluation → Extras.

**Author's Hub profile:** [huggingface.co/osamashabih](https://huggingface.co/osamashabih)

---

## Table of Contents

1. [What is Hugging Face?](#1-what-is-hugging-face)
2. [Course Roadmap](#2-course-roadmap)
3. [Ecosystem of Libraries](#3-ecosystem-of-libraries)
4. [The Hub: Models, Datasets, Spaces](#4-the-hub-models-datasets-spaces)
5. [Logging in to Hugging Face](#5-logging-in-to-hugging-face)
6. [Creating and Managing Repositories](#6-creating-and-managing-repositories)
7. [The Datasets Library](#7-the-datasets-library)
8. [Data Preprocessing and Visualization](#8-data-preprocessing-and-visualization)
9. [Creating and Uploading a Custom Dataset](#9-creating-and-uploading-a-custom-dataset)
10. [Tokenizers](#10-tokenizers)
11. [Training a Custom BPE Tokenizer](#11-training-a-custom-bpe-tokenizer)
12. [Loading Models and Understanding Embeddings](#12-loading-models-and-understanding-embeddings)
13. [Sentence Transformers](#13-sentence-transformers)
14. [AutoModel, AutoTokenizer, AutoConfig](#14-automodel-autotokenizer-autoconfig)
15. [AutoModel with Different Heads](#15-automodel-with-different-heads)
16. [Downloading Models Locally](#16-downloading-models-locally)
17. [Pipelines](#17-pipelines)
18. [Model Evaluation: Accuracy, BLEU, ROUGE, Perplexity](#18-model-evaluation-accuracy-bleu-rouge-perplexity)
19. [Visualizing Attention with BertViz](#19-visualizing-attention-with-bertviz)
20. [Hub REST API and huggingface_hub SDK](#20-hub-rest-api-and-huggingface_hub-sdk)
21. [Hugging Face with LangChain](#21-hugging-face-with-langchain)
22. [Common Mistakes and Best Practices](#22-common-mistakes-and-best-practices)
23. [Quick Revision Cheat Sheet](#23-quick-revision-cheat-sheet)
24. [Practice Portfolio (Author's Hub Repos)](#24-practice-portfolio-authors-hub-repos)

---

## 1. What is Hugging Face?

**Hugging Face is a platform to build, share, and use AI models and datasets easily.**

It is a place where:

- You get access to **thousands of models** for NLP, computer vision, and GenAI.
- You can **create and host apps for free** using Spaces.
- It provides **open-source tools** such as `transformers`, `datasets`, `accelerate`, `PEFT`, `TRL`, and `bitsandbytes` to make AI development easier.

### Why Hugging Face?

Hugging Face makes AI **accessible, open, and easy for everyone**.

- Earlier, only big tech companies had access to powerful ML models.
- Hugging Face made everything **open-source and beginner-friendly**.
- Now anyone can use powerful models like BERT or Stable Diffusion with just **2 lines of Python code**.

---

## 2. Course Roadmap

The crash course covers these topics, in order:

| # | Topic | What you learn |
|---|-------|----------------|
| 1 | Introduction to Hugging Face | Why it became the backbone of open-source AI |
| 2 | Exploring the ecosystem | Overview of key libraries |
| 3 | Login using Python | `huggingface-cli` or in-notebook login |
| 4 | Creating a repository | Via website, CLI, or Python |
| 5 | Datasets library | Load and explore public datasets |
| 6 | Data preprocessing and visualization | `datasets.map()`, pandas, plotting |
| 7 | Creating and uploading a custom dataset | Push to the Hub (public or private) |
| 8 | Understanding tokenizers | Pretrained tokenizers and BPE |
| 9 | Efficient tokenizer loading | Fast tokenizers for speed |
| 10 | Training a custom tokenizer with BPE | `tokenizers` library |
| 11 | Sentence embeddings | `sentence-transformers` |
| 12 | AutoModel, AutoTokenizer, AutoConfig | Load models with minimal code |
| 13 | AutoModel with different heads | `ForSequenceClassification`, `ForTokenClassification`, etc. |
| 14 | Downloading models locally | Clone or download for offline use |
| 15 | Pre-built pipelines | `pipeline()` for sentiment, summarization, etc. |
| 16 | Visualizing attention with BertViz | See what the model attends to |
| 17 | Model evaluation | BLEU, ROUGE, Perplexity with `evaluate` |
| 18 | Hub REST API and Python SDK | `huggingface_hub` |
| 19 | Integration with LangChain | HF models and embeddings inside LangChain apps |

---

## 3. Ecosystem of Libraries

| Library | Purpose |
|---------|---------|
| `transformers` | Pretrained models, tokenizers, pipelines, Trainer |
| `datasets` | Load, process, and share datasets efficiently |
| `tokenizers` | Fast (Rust) tokenizer building and training |
| `evaluate` | Metrics such as accuracy, BLEU, ROUGE, perplexity |
| `huggingface_hub` | Python SDK and CLI to talk to the Hub |
| `sentence-transformers` | Sentence and document embeddings |
| `accelerate` | Run training and inference across CPU, GPU, multi-GPU |
| `PEFT` | Parameter-efficient fine-tuning (LoRA, etc.) |
| `TRL` | Training LLMs with RLHF, SFT, DPO |
| `bitsandbytes` | 8-bit and 4-bit quantization |

---

## 4. The Hub: Models, Datasets, Spaces

> **Important note:** When you create a model, dataset, or space on the Hub, Hugging Face actually creates a **Git repository** under your username or organization. It is just managed through the Hugging Face web interface.

That means you get **version control, branches, commits, and `git clone`** for free.

### Options in the Hub dashboard

| Option | Meaning / Use case |
|--------|--------------------|
| **+ New Model** | Upload your own trained model (e.g., fine-tuned BERT, LLaMA) |
| **+ New Dataset** | Upload a custom dataset (for training, sharing, or demos) |
| **+ New Space** | Deploy an ML app or demo (supports Streamlit, Gradio, FastAPI, etc.) |
| **+ New Collection** | Group related models, datasets, or spaces (like a playlist or folder) |
| **Create Organization** | Shared workspace for teams (multiple members manage assets together) |
| **Private Storage** | Amount of private storage used (default free limit shown in the dashboard: 100 GB) |
| **ZeroGPU** | Free daily GPU runtime (works only in spaces tagged "ZeroGPU") |
| **Inference Usage** | Shows paid inference/API usage (model calls, tokens used) |
| **Get Hugging Face PRO** | Upgrade for more compute time, private repos, and higher limits |
| **Settings** | Manage account: username, email, visibility, preferences, tokens |

> Free-tier limits (storage, ZeroGPU minutes) change over time. Check the pricing page for current numbers.

---

## 5. Logging in to Hugging Face

You need to authenticate to **upload** (push) models or datasets, or to download **gated/private** ones.

### 5.1 Token types

| Token type | Can do | Use when |
|------------|--------|----------|
| **Read** | Download public, private, and gated models/datasets | Only loading things |
| **Write** | Everything Read can do, plus create repos and push files | Uploading or creating repos |

Create tokens at **Settings → Access Tokens**.

> **Security rule:** Never paste a token directly into code you will share or commit. In Colab, use **Secrets** (`userdata.get`). Elsewhere, use environment variables.

### 5.2 Four ways to log in

| # | Method | Code / Command | Used in |
|---|--------|----------------|---------|
| 1 | CLI | `huggingface-cli login` | Terminal, Colab/Jupyter shell cell |
| 2 | `HfApi` object | `api = HfApi(token="YOUR_WRITE_TOKEN")` | Python scripts, automation, CI/CD. Token is used only for that object and is not stored globally |
| 3 | `login()` | `from huggingface_hub import login` then `login("YOUR_TOKEN")` | Python scripts. Stores the token in the local HF config, like the CLI |
| 4 | `notebook_login()` | `from huggingface_hub import notebook_login` | Jupyter/Colab. Interactive login box, beginner-friendly |

### 5.3 Code

```python
!pip install --upgrade huggingface_hub
```

Load tokens from Colab Secrets:

```python
from google.colab import userdata
READ_TOKEN = userdata.get("HF_TOKEN_READ")
WRITE_TOKEN = userdata.get("HF_TOKEN_WRITE")
```

**Method 1: CLI**

```python
!huggingface-cli login
!huggingface-cli whoami
```

> Newer versions of `huggingface_hub` replace this command with `hf auth login` and `hf auth whoami`. If `huggingface-cli` shows a deprecation warning, use the `hf` form.

**Method 2: HfApi with a token**

```python
from huggingface_hub import HfApi
api = HfApi(token=WRITE_TOKEN)
```

**Method 3: login()**

```python
from huggingface_hub import login
login(READ_TOKEN)      # or login(WRITE_TOKEN) to push
```

**Method 4: notebook_login()**

```python
from huggingface_hub import notebook_login
notebook_login()
```

**Verify who you are**

```python
from huggingface_hub import whoami
print(whoami())
```

### 5.4 About `git credential store`

Inside the notebook there is a note about the Git command that saves credentials permanently in a plain-text file so you do not have to enter them again when pushing or pulling. It is convenient but **stores the token unencrypted on disk**, so avoid it on shared machines.

---

## 6. Creating and Managing Repositories

A repository can be created in **two ways**: through the website (**+ New Model**) or through Python/CLI.

### 6.1 Create a repo with the API (needs a Write token)

```python
api.create_repo(
    repo_id="osamashabih/my-testing-model",
    repo_type="model",      # "model", "dataset", or "space"
    private=False,
    exist_ok=True           # no error if it already exists
)
```

Confirm it was created:

```python
repo_url = api.model_info("osamashabih/my-testing-model").id
print("Repository created:", repo_url)
```

### 6.2 Upload a file

```python
api.upload_file(
    path_or_fileobj="/content/testfile/config.json",
    path_in_repo="config.json",
    repo_id="osamashabih/my-testing-model",
    repo_type="model"
)
```

### 6.3 Key parameters

| Parameter | Meaning |
|-----------|---------|
| `repo_id` | `username/repo-name` |
| `repo_type` | `model`, `dataset`, or `space` |
| `private` | `True` hides the repo from the public |
| `exist_ok` | Avoids an error if the repo already exists |
| `path_or_fileobj` | Local file path (or file object) to upload |
| `path_in_repo` | Where the file will live inside the repo |

---

## 7. The Datasets Library

The `datasets` library loads, processes, and shares datasets efficiently. It is built on **Apache Arrow**, so data is memory-mapped from disk instead of fully loaded into RAM.

```python
!pip install -U datasets fsspec
from datasets import load_dataset
dataset = load_dataset("stanfordnlp/imdb")   # IMDB movie reviews
print(dataset)
```

### 7.1 IMDB splits

| Split | Description |
|-------|-------------|
| `train` | 25,000 examples. For training a sentiment classifier |
| `test` | 25,000 examples. For evaluating your model |
| `unsupervised` | 50,000 examples. No clean label (pretraining, self-supervised tasks) |

### 7.2 Exploring a dataset

```python
dataset["train"]                           # Dataset object
dataset["train"][0]                        # first row (dict)
dataset["train"].features                  # column types
dataset["train"].column_names
dataset["train"].features["label"].names   # ['neg', 'pos']
dataset["train"].num_rows
dataset["train"].num_columns
dataset["train"].shape
```

### 7.3 Shuffle, select, and sample

```python
shuffled = dataset["train"].shuffle(seed=42)     # seed makes it reproducible
shuffled.select(range(100))                      # first 100 of the shuffled data
subset_train = dataset["train"].shuffle(seed=42).select(range(5000))   # random 5,000 samples
```

### 7.4 Streaming huge datasets

Normally the whole dataset is downloaded to disk first. With `streaming=True`:

- The dataset is **not downloaded in full**.
- Data is **streamed sample by sample**, on the fly.
- Useful for huge datasets that cannot fit in memory (`c4`, `the_pile`, `openwebtext`).
- You get a **generator-style iterable**, not an in-memory list.

```python
big_data = load_dataset("Skylion007/openwebtext", streaming=True)

for item in big_data["train"].take(5):
    print(item)
```

| Part of the output | Meaning |
|--------------------|---------|
| `IterableDatasetDict` | Dictionary-like object with splits |
| `train` | The only split in openwebtext |
| `features: ['text']` | Each example is `{"text": "...large block..."}` |
| `num_shards: 21` | Internally chunked into 21 streamable parts |

**OpenWebText:** about 8.13 million documents, 40+ billion tokens, roughly 38 GB on disk. It is a raw text corpus scraped from web pages, similar to what GPT-2 was trained on.

**C4 (Colossal Clean Crawled Corpus):** introduced in the **T5 paper** by Google and used as T5's main pretraining dataset.

```python
web_crawled_data = load_dataset("allenai/c4", "en", split="train", streaming=True)

for i, item in enumerate(web_crawled_data):
    print(item)
    if i > 4:
        break
```

Here `"c4"` is the dataset ID and `"en"` is the **subset config** (English-only version).

### 7.5 Datasets with multiple configs: TweetEval

```python
dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
```

| Part | Meaning |
|------|---------|
| `tweet_eval` | Dataset collection for Twitter NLP tasks |
| `"sentiment"` | Subset (config): sentiment classification |
| Labels | 0 = Negative, 1 = Neutral, 2 = Positive |
| Use case | Train and test sentiment classifiers on tweets |

---

## 8. Data Preprocessing and Visualization

### 8.1 `filter()`: keep only rows that match a condition

```python
short_reviews = dataset["train"].filter(lambda x: len(x["text"]) < 100)
short_positive = dataset["train"].filter(lambda x: x["label"] == 1 and len(x["text"]) < 200)
```

`short_reviews` is a **new Dataset object** that holds only reviews under 100 characters.

### 8.2 `map()`: add or transform columns

```python
def add_word_count(example):
    example["word_count"] = len(example["text"].split())
    return example

dataset = dataset.map(add_word_count)
print(dataset["train"][0]["word_count"])
```

### 8.3 `train_test_split()`

```python
split_dataset = dataset["train"].train_test_split(test_size=0.2)
```

### 8.4 Quick reference

| Method | Purpose |
|--------|---------|
| `filter(fn)` | Keep rows where `fn` returns True |
| `map(fn, batched=True)` | Transform rows (batched is much faster) |
| `shuffle(seed=)` | Randomize order |
| `select(indices)` | Pick specific rows |
| `train_test_split(test_size=)` | Create train/test split |
| `class_encode_column("label")` | Convert a column to `ClassLabel` |
| `set_format("torch", columns=[...])` | Return PyTorch tensors |

### 8.5 Visualizing a dataset

**Label distribution (histogram)**

```python
import matplotlib.pyplot as plt
labels = [ex["label"] for ex in dataset["train"]]
plt.hist(labels, bins=3, edgecolor="black")
plt.xticks([0, 1, 2], ["Negative", "Neutral", "Positive"])
plt.title("Tweet Sentiment Distribution")
plt.show()
```

**Proportions (pie chart)**

```python
from collections import Counter
label_counts = Counter(ex["label"] for ex in dataset["train"])
labels = ["Negative", "Neutral", "Positive"]
counts = [label_counts[i] for i in range(3)]
plt.pie(counts, labels=labels, autopct="%1.1f%%", startangle=140)
plt.axis("equal")
plt.show()
```

**Most frequent words (bar chart)**

```python
import re
all_words = []
for i in range(1000):
    all_words.extend(re.findall(r"\w+", dataset["train"][i]["text"].lower()))
words, counts = zip(*Counter(all_words).most_common(20))
plt.figure(figsize=(10, 5))
plt.bar(words, counts, color="orange")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### 8.6 Word Cloud

A **word cloud** (text cloud or tag cloud) shows frequent words in a **larger size** and rare words in a smaller size. It works like a frequency heatmap, but in word form.

| Purpose | Benefit |
|---------|---------|
| See most frequent words | Understand what is commonly discussed in the dataset |
| Spot noise or junk tokens | Unnecessary punctuation, stopwords |
| Compare two groups | Separate clouds for positive vs negative reviews |
| Preprocessing validation | Check whether text cleaning worked |
| Topic discovery | Rough sense of the themes present |

```python
from wordcloud import WordCloud
all_text = " ".join(dataset["train"][i]["text"] for i in range(1000))
wc = WordCloud(width=800, height=400).generate(all_text)
plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.show()
```

**One cloud per sentiment class**

```python
for label_id, label_name in enumerate(["Negative", "Neutral", "Positive"]):
    text = " ".join(ex["text"] for ex in dataset["train"] if ex["label"] == label_id)
    wc = WordCloud(width=800, height=400).generate(text)
    plt.figure(figsize=(10, 4))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Word Cloud - {label_name} Tweets")
    plt.show()
```

---

## 9. Creating and Uploading a Custom Dataset

**Flow:** Python dict → pandas DataFrame → `Dataset` → `push_to_hub()`.

```python
from datasets import Dataset
import pandas as pd

data = {
    "text": [
        "I love this product! Works great",
        "Terrible experience, I want a refund.",
        "Fast delivery and excellent packaging.",
        "Worst app I've ever used. Crashed in 1 minute.",
        "Super helpful support team, thanks a lot!",
        "Nothing worked. Waste of time."
    ],
    "label": [1, 0, 1, 0, 1, 0]      # 1 = Positive, 0 = Negative
}

df = pd.DataFrame(data)
dataset = Dataset.from_pandas(df)
dataset = dataset.class_encode_column("label")    # optional: make label a ClassLabel
```

**Push to the Hub** (needs a Write token and login):

```python
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN_WRITE")

from huggingface_hub import notebook_login
notebook_login()

dataset.push_to_hub("osamashabih/mycustomdata")
```

> Add `private=True` inside `push_to_hub(...)` to keep the dataset private.
> Result: [huggingface.co/datasets/osamashabih/mycustomdata](https://huggingface.co/datasets/osamashabih/mycustomdata)

Other ways to create a `Dataset`:

| Source | Method |
|--------|--------|
| pandas | `Dataset.from_pandas(df)` |
| dict | `Dataset.from_dict(d)` |
| CSV | `load_dataset("csv", data_files="file.csv")` |
| JSON | `load_dataset("json", data_files="file.json")` |
| Text files | `load_dataset("text", data_files="file.txt")` |

---

## 10. Tokenizers

Models cannot read raw text. A **tokenizer** converts text into numbers (**token IDs**) that the model understands.

```
Text → Tokens → Token IDs → Model → Output
```

### 10.1 Loading and using a tokenizer

```python
!pip install transformers
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

tokens = tokenizer.tokenize("Hello, how are you?")      # list of subword tokens
inputs = tokenizer("Hello, how are you?", return_tensors="pt")
print(inputs)
```

### 10.2 What the tokenizer returns

For `"Hello, how are you?"` the tokenizer produces:

```
[CLS] Hello , how are you ? [SEP]   →   [101, 7592, 1010, 2129, 2024, 2017, 1029, 102]
```

| Key | Meaning |
|-----|---------|
| `input_ids` | IDs of the tokens in the model's vocabulary. `[CLS]` (101) starts, `[SEP]` (102) ends |
| `token_type_ids` | Used in tasks like Next Sentence Prediction. `0` = first sentence, `1` = second sentence. Single sentence → all zeros |
| `attention_mask` | `1` = real token, `0` = padding. Tells the model what to ignore |

**What does `return_tensors="pt"` do?** It returns PyTorch tensors. Use `"tf"` for TensorFlow, `"np"` for NumPy.

### 10.3 Tokenizing a whole dataset

```python
def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length")

encoded_dataset = dataset.map(tokenize, batched=True)
encoded_dataset["input_ids"][0]
encoded_dataset["token_type_ids"][0]
```

| Argument | Meaning |
|----------|---------|
| `truncation=True` | Cut text longer than the model's max length |
| `padding="max_length"` | Pad every sample to the max length |
| `batched=True` | Process many rows at once (much faster) |

> **Tip:** `padding="max_length"` is simple but wasteful. For real training, prefer dynamic padding with `DataCollatorWithPadding`, which pads only to the longest sample in each batch.

### 10.4 Tokenizers for other languages (e.g., Hindi)

```python
hindi_tokenizer = AutoTokenizer.from_pretrained("kornesh/indic-bert")
hindi_tokenizer.tokenize("मुझे एआई पसंद है।")
```

A tokenizer trained mostly on English will split Hindi text into many small pieces, which wastes tokens and hurts quality. Use a multilingual or language-specific tokenizer when possible.

### 10.5 Fast vs Slow tokenizers

```python
tok_fast = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=True)
tok_slow = AutoTokenizer.from_pretrained("bert-base-cased", use_fast=False)
```

| Feature | Fast (`use_fast=True`) | Slow (`use_fast=False`) |
|---------|------------------------|-------------------------|
| Backend | Built in **Rust** | Built in **Python** |
| Class | `BertTokenizerFast` | `BertTokenizer` |
| Speed | Very fast | Much slower |
| Library | `tokenizers` | `transformers` (pure Python) |
| Memory | Slightly higher | Lower |

Use fast tokenizers (the default) for large datasets.

---

## 11. Training a Custom BPE Tokenizer

### 11.1 What is BPE?

**Byte Pair Encoding (BPE)** is a **subword tokenization** algorithm. It breaks words into smaller pieces, which makes it very good at handling **rare words and unknown words**.

**How it works (simplified):**

1. Start with individual characters as the vocabulary.
2. Count the most frequent adjacent pair of symbols.
3. Merge that pair into a new symbol and add it to the vocabulary.
4. Repeat until the vocabulary reaches the desired size.

Example: `l o w e r` → frequent pair `e r` merges into `er` → later `low` + `er` → `lower`.

### 11.2 Training from scratch

The notebook trains a BPE tokenizer with whitespace splitting and a 100-token vocabulary on a tiny corpus.

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

corpus = ["I love transformers!", "Tokenizers are amazing.", "Build your own.\n"]

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.BpeTrainer(vocab_size=100)
tokenizer.train_from_iterator(corpus, trainer)

tokenizer.save("custom-tokenizer.json")
```

### 11.3 Wrap it for use with `transformers`

```python
from transformers import PreTrainedTokenizerFast

hf_tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="custom-tokenizer.json",
    unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
    sep_token="[SEP]", mask_token="[MASK]"
)
hf_tokenizer.save_pretrained("my_tokenizer_hf")
```

> **Improvement:** To make the special tokens actually exist in the vocabulary, pass them while training:
> `trainers.BpeTrainer(vocab_size=100, special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])` and create the model with `models.BPE(unk_token="[UNK]")`.

### 11.4 Common tokenizer algorithms

| Algorithm | Used by |
|-----------|---------|
| **BPE** | GPT-2, RoBERTa, LLaMA-style models |
| **WordPiece** | BERT, DistilBERT |
| **Unigram / SentencePiece** | T5, ALBERT, XLNet |

---

## 12. Loading Models and Understanding Embeddings

### 12.1 Load a tokenizer and base model

```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

inputs = tokenizer("Hello, how are you?", return_tensors="pt")

with torch.no_grad():                 # inference only: no gradients, saves memory
    outputs = model(**inputs)
```

> **Rule:** The tokenizer and the model must come from the **same checkpoint**. In the original notebook the tokenizer is `bert-base-cased` while the model is `bert-base-uncased`. That mismatch works without an error but gives wrong token IDs for the model. Always load both from the same name.

### 12.2 Understanding the output

```python
print(outputs.last_hidden_state.shape)      # torch.Size([1, 8, 768])
```

| Dimension | Meaning |
|-----------|---------|
| `1` | Batch size (one sentence) |
| `8` | Number of tokens (including `[CLS]` and `[SEP]`) |
| `768` | Hidden size: each token becomes a 768-dimensional vector |

```python
outputs.last_hidden_state[0, 0]            # [CLS] token vector
outputs.last_hidden_state[0].mean(dim=0)   # mean pooling → one 768-d sentence vector
```

**Two ways to get a sentence vector:**

| Method | Idea |
|--------|------|
| **[CLS] pooling** | Use the first token's vector as the sentence summary |
| **Mean pooling** | Average all token vectors (usually better for similarity) |

### 12.3 Inside a Transformer block

```
[Multi-Head Attention] → [Add + Norm] → [Feed Forward] → [Add + Norm]
```

BERT stacks 12 of these blocks (base model).

### 12.4 Practical: sentence similarity with raw BERT

```python
from torch.nn.functional import cosine_similarity

s1 = "Hello, how are you?"
s2 = "Hi, how do you do?"

with torch.no_grad():
    v1 = model(**tokenizer(s1, return_tensors="pt")).last_hidden_state[0].mean(dim=0)
    v2 = model(**tokenizer(s2, return_tensors="pt")).last_hidden_state[0].mean(dim=0)

print(f"Similarity: {cosine_similarity(v1, v2, dim=0).item():.4f}")
```

**Cosine similarity** measures the angle between two vectors: `1` = same direction (very similar), `0` = unrelated, `-1` = opposite.

A raw BERT model is **not trained for sentence similarity**, so its scores tend to be high for almost any pair of sentences. That is why dedicated sentence embedding models exist.

---

## 13. Sentence Transformers

`sentence-transformers` provides models **trained specifically to produce good sentence embeddings** for similarity, search, and clustering.

```python
!pip install -U sentence-transformers
from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

e1 = model.encode("Hello, how are you?", convert_to_tensor=True)
e2 = model.encode("Hi, how do you do?", convert_to_tensor=True)

print(len(e1))                                            # 384 dimensions
print(cosine_similarity(e1, e2, dim=0).item())
```

| Raw BERT + mean pooling | Sentence Transformer |
|-------------------------|----------------------|
| Not trained for similarity | Trained with a similarity objective |
| 768-dim vectors | 384-dim vectors (MiniLM-L6) |
| You write the pooling code | `model.encode()` does everything |
| Scores are less meaningful | Scores are meaningful and comparable |

**Use cases:** semantic search, RAG retrieval, duplicate detection, clustering, recommendation.

---

## 14. AutoModel, AutoTokenizer, AutoConfig

The `Auto*` classes **read the checkpoint's config and pick the right architecture automatically**. You do not need to know whether the model is BERT, RoBERTa, or GPT-2.

```python
from transformers import AutoTokenizer, AutoModel, AutoConfig
```

### 14.1 AutoConfig

A config holds the model's **blueprint**: size, layers, heads, vocab size, etc. It has no weights.

```python
config = AutoConfig.from_pretrained("bert-base-uncased")

print(config.hidden_size)            # 768
print(config.num_attention_heads)    # 12
print(config.vocab_size)             # 30522
print(config.hidden_act)             # activation function (gelu)
print(config.num_labels)             # default 2

config.num_labels = 5                # edit for 5-class classification
model = AutoModel.from_config(config)    # architecture only, RANDOM weights
```

### 14.2 `from_pretrained` vs `from_config`

| Feature | `AutoModel.from_pretrained(...)` | `AutoModel.from_config(config)` |
|---------|-----------------------------------|----------------------------------|
| Loads pretrained weights | ✅ Yes | ❌ No (random init) |
| Returns a model | ✅ | ✅ |
| Use for | Inference, fine-tuning | Training **from scratch**, custom sizes |
| Editable architecture | Limited | ✅ Fully |

---

## 15. AutoModel with Different Heads

The **body** of the model (the transformer) is shared. The **head** is the small final layer that turns hidden states into task-specific outputs.

| Task | Class | Description |
|------|-------|-------------|
| Base model | `AutoModel` | Hidden states only (no head). Feature extraction |
| Masked LM | `AutoModelForMaskedLM` | BERT-style `[MASK]` prediction |
| Sequence classification | `AutoModelForSequenceClassification` | Sentence-level tasks: sentiment, spam |
| Token classification | `AutoModelForTokenClassification` | NER, POS tagging (label per token) |
| Multiple choice | `AutoModelForMultipleChoice` | MCQ tasks (e.g., SWAG) |
| Next sentence prediction | `AutoModelForNextSentencePrediction` | NSP (BERT pretraining) |
| Causal LM | `AutoModelForCausalLM` | GPT-style left-to-right text generation |
| Seq2Seq LM | `AutoModelForSeq2SeqLM` | Translation, summarization (T5, BART) |
| Question answering | `AutoModelForQuestionAnswering` | Extractive QA (SQuAD-style) |
| Image classification | `AutoModelForImageClassification` | Vision (ViT, etc.) |
| Audio classification | `AutoModelForAudioClassification` | Wav2Vec, Whisper-family, etc. |

### 15.1 Sequence classification (sentiment)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
clf = AutoModelForSequenceClassification.from_pretrained(name)

inputs = tok("I am doing very happy", return_tensors="pt")

with torch.no_grad():
    logits = clf(**inputs).logits

pred = torch.argmax(logits, dim=1)
print(pred.item(), clf.config.id2label[pred.item()])    # 1 = POSITIVE, 0 = NEGATIVE
```

> DistilBERT does not use `token_type_ids`. In the notebook they are removed with `inputs.pop("token_type_ids")`. With the matching tokenizer, they are not produced at all.

**Flow:** text → tokens → `logits` (raw scores) → `softmax` (probabilities) → `argmax` (class).

### 15.2 Causal LM (text generation)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

gpt_tok = AutoTokenizer.from_pretrained("gpt2")
gpt_model = AutoModelForCausalLM.from_pretrained("gpt2")

inputs = gpt_tok("Transformers are beast", return_tensors="pt")

with torch.no_grad():
    out = gpt_model.generate(
        inputs["input_ids"],
        max_length=inputs["input_ids"].shape[1] + 5,    # predict the next 5 tokens
        do_sample=False                                  # greedy, deterministic
    )

print(gpt_tok.decode(out[0], skip_special_tokens=True))
```

| Generation setting | Effect |
|--------------------|--------|
| `do_sample=False` | Greedy decoding: always the most likely token, same result every time |
| `do_sample=True` | Random sampling: more creative, varies per run |
| `temperature` | Higher = more random, lower = more focused |
| `top_k`, `top_p` | Limit the pool of candidate tokens |
| `num_beams` | Beam search: explores several candidate sequences |

---

## 16. Downloading Models Locally

Use this when you want **offline use**, faster repeated loads, or full control of the files.

**Option A: `git clone`**

```python
!rm -rf /content/test
!git clone https://huggingface.co/bert-base-uncased /content/test
```

> Some large repos need **Git LFS**. If files look tiny (a few bytes), run `git lfs install` first.

**Option B: `snapshot_download` (Python, no Git needed)**

```python
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id="bert-base-uncased", local_dir="/content/test")
```

**Load from the local folder**

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("/content/test")
model = AutoModel.from_pretrained("/content/test")
```

**Cache:** if you do not download manually, models are cached automatically in `~/.cache/huggingface`. Change the location with the `HF_HOME` environment variable.

---

## 17. Pipelines

A **pipeline** is the highest-level API: **tokenizer + model + postprocessing** in one call.

### 17.1 Pipeline parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `task` | `str` | `"text-classification"`, `"text-generation"`, `"summarization"`, etc. |
| `model` | `str` or model object | Model name or a loaded model |
| `tokenizer` | `str` or object | Optional. Auto-loaded from the model if not given |
| `config` | `str` or config | Optional custom configuration |
| `framework` | `"pt"` or `"tf"` | Force PyTorch or TensorFlow (auto-detected otherwise) |
| `device` | `int` or `str` | `0` = first GPU, `-1` = CPU, or `"cuda"` / `"cpu"` |
| `revision` | `str` | Git branch, tag, or commit on the Hub |
| `use_fast` | `bool` | Use the fast tokenizer (default `True`) |
| `token` | `str` or `bool` | HF token for private/gated models |
| `device_map` | any | Multi-GPU / model parallelism (e.g., `"auto"`) |
| `torch_dtype` | dtype | Force precision, e.g., `torch.float16` |
| `trust_remote_code` | `bool` | Allow custom model code from the repo (only for repos you trust) |
| `model_kwargs` | `dict` | Extra arguments passed to the model loader |
| `image_processor` | processor | For image tasks (ViT, etc.) |
| `feature_extractor` | extractor | For audio tasks |
| `processor` | processor | For multimodal models |
| `pipeline_class` | class | Custom pipeline class |

> Generation settings such as `temperature`, `top_p`, and `max_length` are normally given **when you call the pipeline** (or via `generate_kwargs`), not inside `model_kwargs`.

### 17.2 Sentiment analysis

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
print(classifier("i will learn AI throughout my entire life it is like a passion"))
```

> The default model is **English-only**. A Hinglish sentence such as `"mera dost don hai"` is not understood properly, so the result is unreliable. For other languages, choose a multilingual model.

### 17.3 Zero-shot classification

Classify text into labels the model **was never trained on**.

```python
zs = pipeline("zero-shot-classification")
res = zs("This is a course about Python list comprehension",
         candidate_labels=["education", "politics", "business"])
print(res)
```

### 17.4 Text generation

```python
generation = pipeline("text-generation")
generation("python is a simple language what is your thought?")
```

### 17.5 Doing it manually: summarization with T5

When you need more control than the pipeline gives.

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

def summarize_text(text, max_length=50, min_length=10):
    inputs = tok("summarize: " + text, return_tensors="pt", truncation=True)   # T5 task prefix
    outputs = model.generate(
        inputs["input_ids"],
        max_length=max_length, min_length=min_length,
        length_penalty=2.0, num_beams=4, early_stopping=True
    )
    return tok.decode(outputs[0], skip_special_tokens=True)
```

> **T5 is text-to-text.** You tell it the task with a **prefix**: `"summarize: "`, `"translate English to German: "`, etc.

| Generation argument | Meaning |
|---------------------|---------|
| `num_beams=4` | Beam search with 4 candidate sequences |
| `length_penalty=2.0` | Favors longer outputs when above 1 |
| `early_stopping=True` | Stop when all beams reach the end token |
| `min_length`, `max_length` | Bounds on the summary length |

### 17.6 Long documents: Long-T5

| Property | Value |
|----------|-------|
| Model | `google/long-t5-tglobal-base` |
| Architecture | Long-T5 (T5 designed for long documents), encoder-decoder |
| Token limit | Up to **16,384 tokens** (normal T5 handles about 512) |
| Attention | **Transient Global attention**, better for long contexts |
| Built by | Google Research |
| Main use | Summarization and long-text generation |
| Variants | `base`, `large`, `xl` |

The helper is the same as `summarize_text` with `model_name = "google/long-t5-tglobal-base"`, wrapped in `torch.no_grad()` and returning `[{"summary_text": decoded}]` so it matches the pipeline output format.

### 17.7 Doing it manually: Question Answering

Extractive QA finds the **answer span inside the context**. The model predicts a **start** and an **end** position.

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch

name = "distilbert-base-cased-distilled-squad"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForQuestionAnswering.from_pretrained(name)

def answer_question(question, context):
    inputs = tok(question, context, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    start = torch.argmax(outputs.start_logits)
    end = torch.argmax(outputs.end_logits) + 1

    answer = tok.convert_tokens_to_string(
        tok.convert_ids_to_tokens(inputs["input_ids"][0][start:end])
    )
    return {"answer": answer,
            "score": torch.max(torch.softmax(outputs.start_logits, dim=-1)).item()}

print(answer_question("Where do I work?", "I work at Hugging Face."))
```

```
[CLS] question [SEP] context [SEP]
                      ↑ start_logits / end_logits pick the answer span here
```

### 17.8 BERT vs DistilBERT (speed comparison)

```python
import time
texts = ["I absolutely love transformers!"] * 100

start = time.time()
bert = pipeline("sentiment-analysis", model="bert-base-uncased")
bert(texts)
print("BERT Time:", time.time() - start)

start = time.time()
distil = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
distil(texts)
print("DistilBERT Time:", time.time() - start)
```

| Model | Idea |
|-------|------|
| **BERT-base** | 12 layers, about 110M parameters |
| **DistilBERT** | Distilled (compressed) BERT: about 40% smaller, about 60% faster, keeps about 97% of the performance |

> **Caution:** `bert-base-uncased` is **not fine-tuned for sentiment**, so its classification head is random and its predictions are meaningless. The comparison is valid for **speed only**, not for accuracy. The measured time also includes model download and loading, so time only the inference call for a fair benchmark.

---

## 18. Model Evaluation: Accuracy, BLEU, ROUGE, Perplexity

The `evaluate` library gives one interface for many metrics.

```python
!pip install evaluate rouge_score
import evaluate
```

### 18.1 Which metric for which task?

| Task | Metric |
|------|--------|
| Classification | Accuracy, Precision, Recall, F1 |
| Machine translation | BLEU |
| Summarization | ROUGE |
| Language modeling | Perplexity |
| Question answering | Exact Match, F1 |

### 18.2 Accuracy

```python
accuracy = evaluate.load("accuracy")
print(accuracy.compute(predictions=[0, 1, 1, 0], references=[0, 1, 0, 0]))   # {'accuracy': 0.75}
```

### 18.3 Evaluating a model with `Trainer`

```python
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return accuracy.compute(predictions=predictions, references=labels)

test_dataset = load_dataset("stanfordnlp/imdb", split="test[:100]")     # first 100 test rows

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length")

test_encoded = test_dataset.map(tokenize, batched=True)
test_encoded.set_format("torch", columns=["input_ids", "attention_mask", "label"])

args = TrainingArguments(output_dir="eval-check", per_device_eval_batch_size=32, report_to="none")
trainer = Trainer(model=model, args=args, compute_metrics=compute_metrics)

print(trainer.evaluate(eval_dataset=test_encoded))
```

> Here the model is **not fine-tuned**, so accuracy will be close to 50% (random guessing for 2 classes). This example only demonstrates the **evaluation workflow**.

### 18.4 BLEU (Bilingual Evaluation Understudy)

```python
from evaluate import load
bleu = load("bleu")

predictions = ["The cat is sitting on the mat"]        # model output
references = [["The cat sat on the mat"]]              # human reference(s)

print(bleu.compute(predictions=predictions, references=references))
```

**How to read the result for this example**

| Field | Value | Meaning |
|-------|-------|---------|
| `precisions[0]` | 0.714 | 5/7 unigrams matched |
| `precisions[1]` | 0.5 | 3/6 bigrams matched |
| `precisions[2]` | 0.2 | 1/5 trigrams matched |
| `precisions[3]` | 0.0 | No 4-gram matched, so BLEU collapses |
| `brevity_penalty` | 1.0 | No penalty (prediction is not too short) |
| `bleu` | 0.0 | Killed by the zero 4-gram match |

> BLEU multiplies the n-gram precisions (geometric mean). **One zero makes the whole score 0**, which is why BLEU is unreliable on very short sentences.

Second example from the notebook (headline generation):

```python
predictions = ["Government unveils new climate action plan"]
references = [["Government announces new plan to fight climate change"]]
```

### 18.5 ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

```python
rouge = load("rouge")

predicted_summary = ["Hugging Face develops powerful AI tools."]
reference_summary = ["Hugging Face is a company that builds AI models."]

print(rouge.compute(predictions=predicted_summary, references=reference_summary))
```

| Metric | Meaning | Score | Why |
|--------|---------|-------|-----|
| `rouge1` | Unigram overlap | 0.4 | 3 of 9 reference words matched |
| `rouge2` | Bigram overlap | 0.15 | Only "Hugging Face" matched |
| `rougeL` | Longest Common Subsequence | 0.4 | "Hugging Face AI" is the LCS |
| `rougeLsum` | Sentence-level LCS | 0.4 | Same as above (single sentence) |

### 18.6 BLEU vs ROUGE

| Feature | BLEU | ROUGE |
|---------|------|-------|
| Primary focus | **Precision** (how much of the prediction is correct) | **Recall** (how much of the reference is captured) |
| N-gram type | 1 to 4-gram precision | 1 to 4-gram recall + LCS (ROUGE-L) |
| Formula idea | `BP × exp(avg log precision)` | `overlap / reference length` |
| Brevity penalty | Yes, penalizes too-short output | No, does not punish short outputs |
| Best for | Machine translation, factual generation | Summarization, content preservation |
| Fails when | Synonyms or multiple valid outputs | Extra irrelevant content is present |
| Overlap type | Exact n-gram match | Longest sequence, more flexible |
| Multiple references | Supported | Supported |
| Interpretation | Higher = more precise, fluent | Higher = more informative, complete |
| Typical use | Translation, chatbot QA | Summaries, headlines |
| Value range | 0 to 1 (or 0 to 100) | 0 to 1 (or 0 to 100) |

### 18.7 Perplexity

**Perplexity measures how "surprised" a language model is by a text.** It is the exponential of the average negative log-likelihood per token.

- **Lower perplexity = better** (the model predicts the text more confidently).
- Used for **language models** (GPT-style), not for classification or translation.
- Only comparable between models that use the **same tokenizer and dataset**.

```python
perplexity = evaluate.load("perplexity", module_type="metric")
results = perplexity.compute(model_id="gpt2", predictions=["Hugging Face builds open-source AI tools."])
print(results["mean_perplexity"])
```

> This perplexity example is an addition for revision. It is not in the original notebook.

### 18.8 Limitations of automatic metrics

BLEU and ROUGE only check **word overlap**, not meaning. A correct answer written in different words scores low. For modern LLMs, combine them with embedding-based metrics (e.g., BERTScore), task-specific tests, and human or LLM-as-judge evaluation.

---

## 19. Visualizing Attention with BertViz

**BertViz** is an interactive tool that shows **which tokens each attention head looks at**. It helps you understand and debug transformer models.

```python
!pip install bertviz
from transformers import AutoTokenizer, AutoModel
from bertviz import head_view

name = "bert-base-uncased"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name, output_attentions=True)    # must return attentions

inputs = tok("The cat sat on the mat", return_tensors="pt")
outputs = model(**inputs)

tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])
head_view(outputs.attentions, tokens)
```

| View | Shows |
|------|-------|
| `head_view` | Attention lines for each head in each layer |
| `model_view` | Bird's-eye view of all layers and heads |
| `neuron_view` | How individual query/key neurons produce attention |

> **Self-attention in one line:** each token creates a **Query**, **Key**, and **Value**. Attention weights = softmax(Q·Kᵀ / √d). The output is a weighted sum of the Values.

---

## 20. Hub REST API and huggingface_hub SDK

You can talk to the Hub in two ways: plain **HTTP (REST API)** or the Python **SDK** (`huggingface_hub`).

### 20.1 REST API (plain HTTP)

```python
import requests
r = requests.get("https://huggingface.co/api/models", params={"author": "osamashabih"})
print([m["id"] for m in r.json()])
```

For private data, add the header `Authorization: Bearer <TOKEN>`.

### 20.2 Python SDK

```python
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

api = HfApi(token=WRITE_TOKEN)
```

| Task | Code |
|------|------|
| Who am I | `api.whoami()` |
| List models | `api.list_models(author="osamashabih")` |
| List datasets | `api.list_datasets(author="osamashabih")` |
| Model info | `api.model_info("bert-base-uncased")` |
| Create repo | `api.create_repo("user/name", repo_type="model", exist_ok=True)` |
| Upload file | `api.upload_file(path_or_fileobj=..., path_in_repo=..., repo_id=...)` |
| Upload folder | `api.upload_folder(folder_path="./out", repo_id="user/name")` |
| Download one file | `hf_hub_download(repo_id="bert-base-uncased", filename="config.json")` |
| Download whole repo | `snapshot_download(repo_id="bert-base-uncased")` |
| Delete repo | `api.delete_repo("user/name")` |

**Hosted inference through the SDK**

```python
from huggingface_hub import InferenceClient
client = InferenceClient(token=READ_TOKEN)
```

Use `InferenceClient` for calling hosted models without loading them locally. Available models and provider limits change over time, so check the current docs.

---

## 21. Hugging Face with LangChain

LangChain can use Hugging Face **embeddings** and **LLMs** to build LLM applications (RAG, chatbots, agents).

```python
!pip install langchain-huggingface
```

**Embeddings (for vector search / RAG)**

```python
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector = emb.embed_query("What is Hugging Face?")
print(len(vector))                       # 384
```

**Local pipeline as an LLM**

```python
from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="gpt2",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 50},
)
print(llm.invoke("Hugging Face is"))
```

**Typical RAG flow**

```
Documents → Split into chunks → Embeddings (HF) → Vector store → Retrieve top-k → LLM answer
```

---

## 22. Common Mistakes and Best Practices

| # | Mistake | Fix |
|---|---------|-----|
| 1 | Using a tokenizer and model from **different checkpoints** | Always load both from the same name |
| 2 | Hardcoding tokens in notebooks or GitHub | Use Colab Secrets or environment variables |
| 3 | Using a Read token to push | Push needs a **Write** token |
| 4 | Forgetting `torch.no_grad()` in inference | Wrap inference to save memory and time |
| 5 | Using `padding="max_length"` for everything | Use dynamic padding (`DataCollatorWithPadding`) |
| 6 | Downloading a huge dataset fully | Use `streaming=True` |
| 7 | Not setting `seed` when shuffling | `shuffle(seed=42)` for reproducibility |
| 8 | Judging a model by BLEU/ROUGE alone | Combine with other metrics and human review |
| 9 | Using `bert-base-uncased` in a sentiment pipeline | Use a checkpoint **fine-tuned** for the task |
| 10 | `trust_remote_code=True` on unknown repos | Only enable for repos you trust, since it runs code from the repo |
| 11 | Using an English model on Hindi/Hinglish text | Choose a multilingual model |
| 12 | Using raw BERT for sentence similarity | Use `sentence-transformers` |

**Good habits**

- Pin model names (and `revision` when needed) for reproducible results.
- Read the **model card** before using a model: license, languages, limitations.
- Keep `private=True` for work-in-progress repos.
- Add a README (model card / dataset card) to every repo you publish.

---

## 23. Quick Revision Cheat Sheet

| Goal | Code |
|------|------|
| Log in (notebook) | `notebook_login()` |
| Create repo | `api.create_repo("user/name", exist_ok=True)` |
| Load dataset | `load_dataset("stanfordnlp/imdb")` |
| Stream dataset | `load_dataset(name, streaming=True)` |
| Filter rows | `ds.filter(lambda x: ...)` |
| Add column | `ds.map(fn)` |
| Split data | `ds.train_test_split(test_size=0.2)` |
| Push dataset | `ds.push_to_hub("user/name")` |
| Tokenize text | `tokenizer(text, return_tensors="pt")` |
| Train BPE | `Tokenizer(models.BPE())` + `BpeTrainer` |
| Base model | `AutoModel.from_pretrained(name)` |
| Classifier | `AutoModelForSequenceClassification.from_pretrained(name)` |
| Generator | `AutoModelForCausalLM.from_pretrained(name)` |
| Config only | `AutoConfig.from_pretrained(name)` |
| Sentence embedding | `SentenceTransformer("all-MiniLM-L6-v2").encode(text)` |
| Download repo | `snapshot_download(repo_id=name)` |
| Quick inference | `pipeline("task")(input)` |
| Accuracy | `evaluate.load("accuracy")` |
| Translation score | `evaluate.load("bleu")` |
| Summary score | `evaluate.load("rouge")` |

### Concept flow in one picture

```
Raw text ─► Tokenizer ─► input_ids + attention_mask ─► Model (body + head) ─► logits / hidden states ─► Postprocess ─► Result
                                                                                                          ▲
                                                                          pipeline() does all of this in one call
```

### Quick self-test questions

1. What is the difference between a Read token and a Write token?
2. Why does `streaming=True` matter for datasets like C4?
3. What do `input_ids`, `token_type_ids`, and `attention_mask` mean?
4. Why are fast tokenizers faster than slow ones?
5. What is the difference between `AutoModel` and `AutoModelForSequenceClassification`?
6. `from_pretrained` vs `from_config`: when would you use each?
7. Why is raw BERT worse than a Sentence Transformer for similarity?
8. Why can BLEU be 0 even when two sentences look similar?
9. When do you prefer ROUGE over BLEU?
10. What does a lower perplexity tell you?

---

## 24. Practice Portfolio (Author's Hub Repos)

Everything practiced in this course was published on the Hub:

| Type | Name | Link |
|------|------|------|
| Profile | osamashabih | [huggingface.co/osamashabih](https://huggingface.co/osamashabih) |
| Model | my-testing-model | [osamashabih/my-testing-model](https://huggingface.co/osamashabih/my-testing-model) |
| Model | sunnyrepo | [osamashabih/sunnyrepo](https://huggingface.co/osamashabih/sunnyrepo) |
| Model | fatima-model-evaluation | [osamashabih/fatima-model-evaluation](https://huggingface.co/osamashabih/fatima-model-evaluation) |
| Dataset | mycustomdata | [osamashabih/mycustomdata](https://huggingface.co/datasets/osamashabih/mycustomdata) |
| Space | Wasalt Chatbot | [spaces/osamashabih/wasalt-chatbot](https://huggingface.co/spaces/osamashabih/wasalt-chatbot) |
| Space | Recommendation System | [spaces/osamashabih/Recommendation_system](https://huggingface.co/spaces/osamashabih/Recommendation_system) |

**Suggested next steps**

1. Add a proper **README / model card** to each repo (purpose, usage, limitations).
2. Fine-tune `distilbert-base-uncased` on your custom dataset (or a larger one) and push the result to your model repo.
3. Use `PEFT` (LoRA) to fine-tune a small LLM and push the adapter.
4. Build a small RAG app with `sentence-transformers` + LangChain and host it as a Space.