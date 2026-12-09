# BERT: Theory Notes

## 1. What is BERT?

**BERT** (Bidirectional Encoder Representations from Transformers) is a language model by Google, built from Transformer **encoder** layers. It reads context from both the **left and right** of a token, so it understands word meaning in context better than one-directional models.

---

## 2. How BERT Works

### 2.1 Input Processing
- Text is split into subword tokens using **WordPiece** tokenization.
- Special tokens are added:
  - `[CLS]` at the start (its final output is used for classification)
  - `[SEP]` at the end of a sentence, or between two sentences

```
Single sentence:  [CLS] The cat is sleeping. [SEP]
Sentence pair:    [CLS] The cat is sleeping. [SEP] It is on the mat. [SEP]
```

### 2.2 Masked Language Modeling (MLM)
- Some tokens are selected as targets and BERT predicts the original token from the words on **both sides**.
- Most selected tokens become `[MASK]`; some are replaced with a random token or left unchanged.

```
Input:   The cat is [MASK] on the mat.
Target:  The cat is sleeping on the mat.
```

### 2.3 Next Sentence Prediction (NSP)
- BERT gets two sentences and predicts whether B follows A in the training text.
- **Positive pair:** consecutive sentences, label `IsNext`
- **Negative pair:** B taken from elsewhere, label `NotNext`

```
A: The student went to the library.
B: She borrowed a book.      -> IsNext
```

### 2.4 Combined Pre-training
BERT is pretrained with **MLM + NSP** together, learning general language representations before being adapted to any specific task.

### 2.5 Fine-tuning
- Add a task-specific output layer on top of pretrained BERT and train on labeled data.
- Downstream tasks: text classification, NER, question answering.
- Example: sentiment analysis (positive / negative).
- One pretrained model can be reused for many tasks, with no need to train a language model from scratch.

---

## 3. Architecture

### 3.1 Transformer Encoder Layer
Each layer contains:

| Component | Purpose |
|---|---|
| Multi-Head Self-Attention | Each token attends to other tokens to capture context |
| Feed-Forward Network | Further transforms the attention output |
| Residual Connections | Add the sub-layer input to its output, helping information flow |
| Layer Normalization | Stabilizes training |

Multiple layers are stacked to build increasingly contextual representations.

### 3.2 Input Representation
Three embeddings are **summed** for every token:
1. **Token embeddings**: the token itself
2. **Segment embeddings**: which sentence (A or B) the token belongs to
3. **Position embeddings**: the token's position in the sequence

### 3.3 BERT-Base vs BERT-Large

| Model | Encoder Layers | Attention Heads | Hidden Size | Parameters |
|---|---|---|---|---|
| BERT-Base | 12 | 12 | 768 | ~110M |
| BERT-Large | 24 | 16 | 1024 | ~340M |

Both support sequences of up to **512 tokens**.

### 3.4 Output Representations
- BERT outputs a **contextual vector for every token**. Unlike static embeddings, the same word gets different vectors in different contexts:
  - "I deposited money in the **bank**."
  - "We sat near the river **bank**."
- `[CLS]` output: sequence-level tasks (classification)
- Token outputs: token-level tasks (NER)

---

## 4. WordPiece Tokenization

Unknown or rare words are split into smaller subword units. `##` marks a continuation piece.

```python
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
tokens = tokenizer.tokenize("BERT understands language context.")
print(tokens)
# ['B', '##ER', '##T', 'understands', 'language', 'context', '.']
```

---

## 5. Implementation (Hugging Face)

```python
# pip install transformers torch
from transformers import BertTokenizer, BertModel
import torch

tokenizer = BertTokenizer.from_pretrained("bert-base-cased")
model = BertModel.from_pretrained("bert-base-cased")

text = "BERT understands language context."
inputs = tokenizer(text, return_tensors="pt")   # adds [CLS] and [SEP]

with torch.no_grad():
    outputs = model(**inputs)

embeddings = outputs.last_hidden_state
print("Embedding Shape:", embeddings.shape)
# torch.Size([1, 9, 768])
```

**Shape = `[batch, number_of_tokens, hidden_size]`**
- `1`: number of input sequences
- `9`: tokens (7 word pieces + `[CLS]` + `[SEP]`); this changes with the sentence
- `768`: hidden size of BERT-Base

Each token is a 768-dimensional contextual vector.

---

## 6. Variants

| Model | Key idea |
|---|---|
| **RoBERTa** | Improved pre-training; removes NSP |
| **DistilBERT** | Smaller and faster via knowledge distillation |
| **ALBERT** | Fewer parameters via parameter sharing and factorized embeddings |
| **DeBERTa** | Improved attention and position representations |

---

## 7. Applications

- **Text Classification:** sentiment, spam, topic, intent
- **Named Entity Recognition (NER):** people, organizations, locations, dates
- **Question Answering:** predicts start and end of the answer span in a passage
- **Semantic Similarity:** sentence matching, duplicate detection
- **Information Retrieval:** understands queries and documents contextually

---

## 8. Limitations

- **Limited sequence length:** max 512 tokens; longer text must be truncated or split
- **High compute cost:** large variants need lots of memory and compute
- **Not for text generation:** encoder-only, built for understanding
- **Needs fine-tuning:** requires labeled data for each downstream task
- **Training data bias:** can inherit biases from pretraining data

---

## 9. BERT vs GPT

| Feature | BERT | GPT |
|---|---|---|
| Architecture | Transformer encoder | Transformer decoder |
| Context | Bidirectional | Autoregressive (left to right) |
| Pre-training | MLM + NSP | Next-token prediction |
| Main purpose | Language understanding | Text generation |
| Common tasks | Classification, NER, QA | Generation, dialogue, summarization |
| Output | Contextual representations | Generated text, one token at a time |

---

## Quick Revision

- BERT = Transformer **encoder**, **bidirectional**
- Pre-training: **MLM + NSP**, then **fine-tune** per task
- Input = token + segment + position embeddings
- Base: 12 layers / 768 hidden / 110M. Large: 24 layers / 1024 hidden / 340M
- Max length **512**; good for understanding, not generation