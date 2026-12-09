# BERT Cheatsheet

## One-line definition
BERT = **B**idirectional **E**ncoder **R**epresentations from **T**ransformers. A Transformer-**encoder** model by Google (2018), pre-trained on unlabeled text, then fine-tuned for a task.

## Must-remember numbers
| | Base | Large |
|---|---|---|
| Layers | 12 | 24 |
| Hidden size | 768 | 1024 |
| Attention heads | 12 | 16 |
| Parameters | ~110M | ~340M |

Max input length: **512 tokens**. Vocabulary: ~30K WordPiece tokens.

## Pre-training (2 tasks)
- **MLM:** select 15% of tokens. Of those: 80% become `[MASK]`, 10% random token, 10% unchanged. Predict the original token.
- **NSP:** is sentence B the next sentence after A? `IsNext` / `NotNext` (50/50). Newer models drop it.
- Loss = MLM loss + NSP loss.

## Input = 3 embeddings added
**Token + Segment + Position**

Special tokens: `[CLS]` (start, used for classification), `[SEP]` (separator/end), `[MASK]`, `[PAD]`, `[UNK]`.

## Inside one encoder layer
Multi-head self-attention → Add & LayerNorm → Feed-forward (GELU) → Add & LayerNorm

Attention: `softmax(QKᵀ / √d_k) · V`

## Outputs
- `last_hidden_state` → `[batch, tokens, 768]` (one vector per token: NER, QA)
- `pooler_output` → `[batch, 768]` (from `[CLS]`: classification)

## Fine-tuning tasks
| Task | Uses |
|---|---|
| Text classification | `[CLS]` vector |
| NER / tagging | every token vector |
| Question answering | start and end logits over passage tokens |
| Sentence pair (entailment, similarity) | `[CLS] A [SEP] B [SEP]` |

Typical settings: learning rate 2e-5 to 5e-5, batch size 16 or 32, 2 to 4 epochs.

## Variants in one line each
- **RoBERTa:** better training, no NSP
- **DistilBERT:** 40% smaller, 60% faster, ~97% performance
- **ALBERT:** shared parameters, far fewer params
- **DeBERTa:** disentangled attention
- **ELECTRA:** detects replaced tokens
- **SBERT:** sentence embeddings for similarity/search
- **mBERT / XLM-R:** multilingual
- **BioBERT, SciBERT, FinBERT:** domain-specific

## Key code (Hugging Face)
```python
from transformers import BertTokenizer, BertModel
import torch

tok = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

inputs = tok("BERT understands context.", return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)

out.last_hidden_state.shape   # [1, tokens, 768]
```

Quick pipelines: `pipeline("fill-mask")`, `pipeline("sentiment-analysis")`, `pipeline("ner")`, `pipeline("question-answering")`.

## BERT vs GPT
| | BERT | GPT |
|---|---|---|
| Architecture | Encoder | Decoder |
| Direction | Bidirectional | Left to right |
| Goal | Understanding | Generation |

## Limitations
512-token limit, heavy compute, cannot generate text, needs fine-tuning, inherits data bias.

## Memory tricks
- **B-E-R-T** = Bidirectional, Encoder, Representations, Transformers
- **15 → 80/10/10**: 15% chosen; 80 mask, 10 random, 10 same
- **12-768-12 / 24-1024-16**: Base / Large (layers, hidden, heads)
- **CLS = Classify, SEP = Separate**
