# Pretrained Model Usage: Complete Theory Notes

A compact, practical guide from "what is a pretrained model" to production deployment. Each section has theory plus one small code example.

---

## 1. Pretrained Models: Core Ideas

### What are pretrained models?
A pretrained model is a neural network that has already been trained on a large dataset (text corpora, ImageNet, image-text pairs, etc.) and whose learned weights are saved and shared. Instead of training from scratch, you download these weights and reuse them.

Examples: BERT, GPT-2, LLaMA, ResNet, ViT, CLIP, Whisper.

### What is transfer learning?
Transfer learning means reusing knowledge learned on one (large, general) task for another (smaller, specific) task. The early layers learn general patterns (grammar, edges, shapes); only the later layers need to adapt to your task.

### Why use pretrained models?
- Far less data needed (hundreds or thousands of examples instead of millions)
- Much less compute and time
- Better accuracy, especially on small datasets
- Faster prototyping

### Advantages and limitations

| Advantages | Limitations |
|---|---|
| Saves compute, time and cost | Large size (GBs), heavy memory use |
| Strong baseline performance | Inherits bias from pretraining data |
| Works with small datasets | Domain mismatch (e.g. medical text on a general model) |
| Huge community support (Hugging Face) | License restrictions on some models |
| State-of-the-art quality | Slow inference without optimization |

```python
from transformers import pipeline

clf = pipeline("sentiment-analysis")          # downloads a pretrained model
print(clf("Pretrained models save so much time!"))
```

---

## 2. Pretraining vs Fine-tuning vs Inference

| Stage | What happens | Cost | Who does it |
|---|---|---|---|
| **Pretraining** | Train from scratch on huge general data (self-supervised) | Extremely high (weeks, thousands of GPUs) | Big labs (Google, Meta, OpenAI) |
| **Fine-tuning** | Continue training on your task-specific data | Low to medium | You |
| **Inference** | Use the trained model to make predictions (no weight updates) | Low per request | You / production |

### Feature extraction
Use the pretrained model as a fixed feature generator. Pass data through it, take the output embeddings, and train a small classifier (e.g. logistic regression) on top. Weights of the big model are never changed.

### Frozen vs trainable layers
- **Frozen**: `requires_grad = False`; weights do not update. Saves memory and prevents forgetting.
- **Trainable**: weights update during training.
- Typical strategy: freeze the backbone, train the new head, then optionally unfreeze the top layers with a small learning rate.

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-uncased")
for p in model.parameters():          # freeze the whole backbone
    p.requires_grad = False
print(sum(p.requires_grad for p in model.parameters()))  # 0 trainable params
```

---

## 3. Types of Pretrained Models

| Domain | Typical models | Tasks |
|---|---|---|
| **NLP** | BERT, RoBERTa, T5, GPT-2, LLaMA, Mistral | Classification, NER, QA, summarization, generation |
| **Computer Vision** | ResNet, ViT, ConvNeXt, YOLO, DETR | Image classification, detection, segmentation |
| **Audio / Speech** | Whisper, Wav2Vec2 | Speech recognition, audio classification |
| **Multimodal** | CLIP, BLIP, LLaVA | Image captioning, image-text search, VQA |
| **Embedding models** | sentence-transformers, BGE, E5 | Semantic search, RAG, clustering |

### Hugging Face ecosystem
- **Hub**: repository of models, datasets and Spaces
- **transformers**: model architectures and pipelines
- **datasets**: loading and processing data efficiently
- **tokenizers**: fast tokenization
- **peft**: parameter-efficient fine-tuning (LoRA etc.)
- **accelerate**: multi-GPU and mixed precision made simple
- **evaluate**: metrics

```python
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
vec = embedder.encode("Hugging Face is great")
print(vec.shape)   # (384,)
```

---

## 4. Practical Model Loading and Inference

### Key concepts
- **Loading**: `from_pretrained()` downloads weights and config from the Hub and caches them locally.
- **Tokenization**: converts text to token IDs the model understands (subword units like WordPiece/BPE).
- **Input preprocessing**: padding, truncation, converting to tensors.
- **Attention mask**: 1 for real tokens, 0 for padding, so the model ignores padding.
- **Predictions**: the model outputs logits; apply softmax/argmax to get a class.
- **Decoding**: for generative models, convert generated token IDs back to text (`tokenizer.decode`).
- **Batch inference**: process many inputs at once for better throughput.
- **GPU vs CPU**: GPU is much faster for large models (parallel matrix ops); CPU is fine for small models or low traffic.
- **Evaluation**: measure accuracy, F1, precision, recall (classification), BLEU/ROUGE (generation), perplexity (language models).

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

texts = ["I loved this movie", "This was terrible"]          # batch inference
batch = tok(texts, padding=True, truncation=True, return_tensors="pt").to(device)
# batch contains input_ids and attention_mask

with torch.no_grad():
    logits = model(**batch).logits
preds = logits.argmax(dim=-1)
print([model.config.id2label[i.item()] for i in preds])
```

Text generation decoding example:

```python
from transformers import AutoModelForCausalLM
lm = AutoModelForCausalLM.from_pretrained("gpt2")
ids = AutoTokenizer.from_pretrained("gpt2")("Once upon a time", return_tensors="pt")
out = lm.generate(**ids, max_new_tokens=20)
print(AutoTokenizer.from_pretrained("gpt2").decode(out[0], skip_special_tokens=True))
```

---

## 5. Transfer Learning and Fine-Tuning

### Concepts
- **Feature extraction vs fine-tuning**: feature extraction keeps the backbone frozen; fine-tuning updates some or all weights.
- **Layer freezing/unfreezing**: start frozen, then gradually unfreeze top layers (gradual unfreezing) to avoid destroying pretrained knowledge.
- **Custom datasets**: load with `datasets`, tokenize with `.map()`, split into train/validation/test.
- **Training loop**: forward pass, compute loss, backward pass, optimizer step, zero gradients. `Trainer` API automates this.
- **Optimizers and learning rates**: AdamW is standard. Use small learning rates (1e-5 to 5e-5) for fine-tuning, with warmup and decay schedulers.
- **Overfitting and regularization**: use weight decay, dropout, early stopping, data augmentation, fewer epochs.
- **Checkpointing**: save model and optimizer state periodically; keep the best checkpoint by validation metric.
- **Evaluation after fine-tuning**: always evaluate on a held-out test set and compare against the pretrained baseline.

```python
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
import numpy as np, evaluate

ds = load_dataset("imdb")
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
ds = ds.map(lambda x: tok(x["text"], truncation=True, padding="max_length", max_length=128),
            batched=True)

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
acc = evaluate.load("accuracy")

args = TrainingArguments(
    output_dir="ckpt", learning_rate=2e-5, num_train_epochs=2,
    per_device_train_batch_size=16, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True)

trainer = Trainer(
    model=model, args=args,
    train_dataset=ds["train"].select(range(2000)),
    eval_dataset=ds["test"].select(range(500)),
    compute_metrics=lambda p: acc.compute(predictions=np.argmax(p.predictions, -1),
                                          references=p.label_ids))
trainer.train()
trainer.save_model("my-finetuned-model")     # reload with from_pretrained("my-finetuned-model")
```

---

## 6. Advanced Model Optimization

| Technique | Idea | Benefit |
|---|---|---|
| **Quantization (8-bit, 4-bit)** | Store weights in lower precision (int8/int4 instead of fp16/fp32) | 2x to 8x less memory, faster inference, small accuracy loss |
| **Pruning** | Remove unimportant weights, neurons or heads | Smaller, faster model |
| **Knowledge distillation** | Train a small "student" to mimic a large "teacher" | Compact model with near-teacher quality (e.g. DistilBERT) |
| **LoRA** | Freeze the base model; train small low-rank matrices added to weights | Trains under 1% of parameters |
| **QLoRA** | LoRA on top of a 4-bit quantized base model | Fine-tune large LLMs on a single consumer GPU |
| **PEFT** | Umbrella term: LoRA, prefix tuning, adapters, prompt tuning | Cheap fine-tuning, small checkpoints |
| **Mixed precision** | Use fp16/bf16 for most operations, fp32 where needed | Faster training, about half the memory |
| **Flash Attention** | IO-aware exact attention algorithm | Faster, much less memory for long sequences |
| **Batch processing** | Group requests together | Higher GPU utilization |
| **Memory optimization** | Gradient checkpointing, gradient accumulation, smaller batch, `torch.no_grad()` | Fit bigger models on limited GPUs |

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)          # 4-bit quantization
base = AutoModelForCausalLM.from_pretrained("facebook/opt-350m",
                                            quantization_config=bnb, device_map="auto")

lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                  lora_dropout=0.05, task_type="CAUSAL_LM")
model = get_peft_model(base, lora)                                        # QLoRA setup
model.print_trainable_parameters()                                        # tiny % trainable
```

Requires a GPU with `bitsandbytes` installed. For Flash Attention, pass `attn_implementation="flash_attention_2"` to `from_pretrained` on supported GPUs.

---

## 7. Production and Deployment

### Key concepts
- **Model serving with FastAPI**: wrap the model in a REST API; load the model once at startup, not per request.
- **Streamlit integration**: quick interactive demo UI for stakeholders.
- **Docker deployment**: package code, dependencies and model for reproducible deployment anywhere.
- **GPU memory management**: use fp16/quantization, `torch.no_grad()`, `torch.cuda.empty_cache()`, limit batch size and sequence length.
- **Model caching**: cache downloaded weights (`HF_HOME`), keep the model in memory, cache frequent responses.
- **Inference latency**: time for one request (target: low milliseconds to seconds). Reduce with smaller or quantized models, ONNX/TensorRT, batching.
- **Throughput**: requests per second. Increase with dynamic batching, multiple workers, better GPUs.
- **Model monitoring**: track latency, throughput, error rate, GPU usage, and data/prediction drift (Prometheus, Grafana, MLflow).
- **Version management**: version models and data (Hugging Face Hub revisions, MLflow registry, DVC, Git tags) so you can roll back.

```python
# app.py  ->  run with: uvicorn app:app --host 0.0.0.0 --port 8000
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()
clf = pipeline("sentiment-analysis")      # loaded once at startup (cached in memory)

class Req(BaseModel):
    text: str

@app.post("/predict")
def predict(req: Req):
    return clf(req.text)[0]
```

Minimal Dockerfile:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Suggested Learning Order

1. Run pipelines and understand tokenization, attention masks and logits
2. Practice batch inference on CPU and GPU
3. Fine-tune a small model (DistilBERT) with `Trainer`
4. Learn PEFT: LoRA, then QLoRA
5. Serve the model with FastAPI, then containerize with Docker
6. Add monitoring and versioning
