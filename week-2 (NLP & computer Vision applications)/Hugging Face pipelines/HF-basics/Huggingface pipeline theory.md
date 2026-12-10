# Hugging Face Pipelines: Basic to Advanced

A complete guide to the `pipeline()` API in the 🤗 Transformers library, from your first one-liner to production-grade usage. Every code example is a single line.

---

## Level 1: Basics

### 1.1 What is a pipeline?

A **pipeline** is a high-level wrapper that hides all the complexity of running a pretrained model. You give it raw input (text, image, audio) and it returns a human-readable output.

Internally, every pipeline performs **three steps**:

| Step | What happens | Example (sentiment) |
|------|--------------|---------------------|
| 1. **Preprocessing** | Raw input is converted into model-ready tensors (tokenization, resizing, feature extraction) | `"I love it"` → `[101, 1045, 2293, 2009, 102]` |
| 2. **Model forward pass** | The neural network produces raw outputs (logits) | `[-4.1, 4.3]` |
| 3. **Postprocessing** | Logits are converted into readable results | `{'label': 'POSITIVE', 'score': 0.99}` |

### 1.2 Installation

```bash
pip install transformers torch
```

### 1.3 Your first pipeline

```python
from transformers import pipeline
```

```python
classifier = pipeline("sentiment-analysis")
```

```python
print(classifier("Hugging Face makes NLP easy!"))
```

> If you do not pass a model, Hugging Face downloads a **default model** for that task. This is fine for learning, but in real projects you should always pick a model explicitly.

### 1.4 Specifying a model

```python
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
```

### 1.5 Passing multiple inputs

```python
print(classifier(["I love this!", "This is terrible.", "It is okay."]))
```

---

## Level 2: Common Tasks

Each task has a **task name** that you pass as the first argument.

### 2.1 Text tasks

| Task | Task string | What it does |
|------|-------------|--------------|
| Sentiment analysis | `sentiment-analysis` | Positive / negative classification |
| Zero-shot classification | `zero-shot-classification` | Classify into labels the model was never trained on |
| Text generation | `text-generation` | Continue or generate text (LLMs) |
| Summarization | `summarization` | Shorten long text |
| Translation | `translation_xx_to_yy` | Translate between languages |
| Question answering | `question-answering` | Extract an answer from a context |
| Named entity recognition | `ner` | Find people, places, organizations |
| Fill mask | `fill-mask` | Predict a masked word |
| Feature extraction | `feature-extraction` | Get embeddings |

```python
pipeline("zero-shot-classification")("I need a refund for my order", candidate_labels=["billing", "sports", "cooking"])
```

```python
pipeline("text-generation", model="gpt2")("Once upon a time", max_new_tokens=30)
```

```python
pipeline("summarization", model="facebook/bart-large-cnn")(long_text, max_length=60, min_length=20)
```

```python
pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")("How are you?")
```

```python
pipeline("question-answering")(question="Who created Python?", context="Python was created by Guido van Rossum.")
```

```python
pipeline("ner", aggregation_strategy="simple")("Elon Musk founded SpaceX in California.")
```

```python
pipeline("fill-mask", model="bert-base-uncased")("Paris is the [MASK] of France.")
```

```python
pipeline("feature-extraction", model="sentence-transformers/all-MiniLM-L6-v2")("Embed this sentence")
```

### 2.2 Vision tasks

```python
pipeline("image-classification")("cat.jpg")
```

```python
pipeline("object-detection")("street.jpg")
```

```python
pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")("photo.jpg")
```

### 2.3 Audio tasks

```python
pipeline("automatic-speech-recognition", model="openai/whisper-small")("speech.mp3")
```

```python
pipeline("audio-classification")("sound.wav")
```

### 2.4 Multimodal tasks

```python
pipeline("visual-question-answering")(image="photo.jpg", question="What color is the car?")
```

```python
pipeline("document-question-answering")(image="invoice.png", question="What is the total amount?")
```

---

## Level 3: Intermediate Controls

### 3.1 Choosing the device (CPU / GPU)

```python
pipe = pipeline("sentiment-analysis", device=0)  # 0 = first GPU, -1 = CPU
```

```python
pipe = pipeline("sentiment-analysis", device="cuda")
```

```python
pipe = pipeline("sentiment-analysis", device="mps")  # Apple Silicon
```

### 3.2 Task-specific parameters

Extra keyword arguments are passed at call time and change the output.

```python
pipeline("sentiment-analysis")("Great product", top_k=2)
```

```python
pipeline("text-classification")("Some very long text ...", truncation=True, max_length=128)
```

```python
pipeline("text-generation", model="gpt2")("The future of AI", max_new_tokens=40, do_sample=True, temperature=0.7, top_p=0.9)
```

```python
pipeline("text-generation", model="gpt2")("Hello", max_new_tokens=20, num_return_sequences=3, do_sample=True)
```

### 3.3 Batching

Batching processes many inputs together and can speed things up on a GPU. It does not always help on CPU, so measure before you rely on it.

```python
results = pipe(list_of_texts, batch_size=16)
```

### 3.4 Loading a specific model revision

```python
pipe = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", revision="main")
```

### 3.5 Inspecting what is inside a pipeline

```python
print(pipe.model.config)
```

```python
print(pipe.tokenizer("Hello world"))
```

```python
print(pipe.task, pipe.device, pipe.model.name_or_path)
```

---

## Level 4: Under the Hood (Manual Pipeline)

A pipeline is just **Tokenizer + Model + Postprocessing**. Knowing this lets you customize any step.

### 4.1 The same pipeline, built manually

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
```

```python
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
```

```python
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
```

```python
inputs = tok("I love this!", return_tensors="pt")
```

```python
logits = model(**inputs).logits
```

```python
probs = logits.softmax(dim=-1)
```

```python
label = model.config.id2label[probs.argmax().item()]
```

### 4.2 Passing pre-loaded objects into a pipeline

This avoids reloading and gives you full control.

```python
pipe = pipeline("sentiment-analysis", model=model, tokenizer=tok)
```

### 4.3 Auto classes cheat sheet

| Class | Use for |
|-------|---------|
| `AutoTokenizer` | Text → token IDs |
| `AutoModel` | Base model, hidden states only |
| `AutoModelForSequenceClassification` | Text classification |
| `AutoModelForTokenClassification` | NER, POS tagging |
| `AutoModelForQuestionAnswering` | Extractive QA |
| `AutoModelForCausalLM` | Text generation (GPT-style) |
| `AutoModelForSeq2SeqLM` | Translation, summarization (T5, BART) |
| `AutoImageProcessor` | Image preprocessing |
| `AutoFeatureExtractor` | Audio preprocessing |

---

## Level 5: Advanced Usage

### 5.1 Efficient loading for large models

**Half precision** cuts memory use roughly in half.

```python
import torch
```

```python
pipe = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16, device=0)
```

**Automatic dtype and device placement** (requires `accelerate`: `pip install accelerate`).

```python
pipe = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", torch_dtype="auto", device_map="auto")
```

**4-bit quantization** (requires `bitsandbytes` and a CUDA GPU).

```python
from transformers import BitsAndBytesConfig
```

```python
pipe = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", model_kwargs={"quantization_config": BitsAndBytesConfig(load_in_4bit=True)})
```

### 5.2 Chat-style pipelines (LLMs)

Instruction-tuned models accept a list of messages. The chat template is applied automatically.

```python
messages = [{"role": "user", "content": "Explain pipelines in one sentence."}]
```

```python
print(pipe(messages, max_new_tokens=60)[0]["generated_text"][-1]["content"])
```

### 5.3 Streaming tokens as they are generated

```python
from transformers import TextStreamer
```

```python
pipe("Tell me a joke", max_new_tokens=50, streamer=TextStreamer(pipe.tokenizer))
```

### 5.4 Running a pipeline over a whole dataset

Using a dataset with a pipeline avoids loading everything into memory and streams results lazily.

```python
from transformers.pipelines.pt_utils import KeyDataset
```

```python
for out in pipe(KeyDataset(dataset, "text"), batch_size=8): print(out)
```

### 5.5 Generators for streaming data

```python
results = list(pipe(text for text in open("big_file.txt")))
```

### 5.6 Using a fine-tuned or local model

```python
pipe = pipeline("text-classification", model="./my_finetuned_model")
```

```python
pipe = pipeline("text-classification", model="your-username/your-model")
```

### 5.7 Saving a pipeline

```python
pipe.save_pretrained("./saved_pipeline")
```

### 5.8 Pushing your model to the Hub

```python
model.push_to_hub("your-username/my-model")
```

```python
tok.push_to_hub("your-username/my-model")
```

### 5.9 Authentication for private or gated models

```python
from huggingface_hub import login; login(token="hf_xxx")
```

```python
pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-1B-Instruct", token="hf_xxx")
```

### 5.10 Writing a custom pipeline class

When no built-in task fits, subclass `Pipeline` and implement four methods.

```python
from transformers import Pipeline
```

```python
class MyPipe(Pipeline):
    def _sanitize_parameters(self, **kw): return {}, {}, {}
    def preprocess(self, text): return self.tokenizer(text, return_tensors="pt")
    def _forward(self, inputs): return self.model(**inputs)
    def postprocess(self, outputs): return outputs.logits.softmax(-1).tolist()
```

```python
pipe = MyPipe(model=model, tokenizer=tok)
```

| Method | Purpose |
|--------|---------|
| `_sanitize_parameters` | Splits kwargs into preprocess / forward / postprocess params |
| `preprocess` | Raw input → tensors |
| `_forward` | Runs the model |
| `postprocess` | Tensors → final readable output |

### 5.11 Quick demo UI with Gradio

```python
import gradio as gr
```

```python
gr.Interface.from_pipeline(pipe).launch()
```

### 5.12 Serving in production

For real traffic, a raw `pipeline()` inside a web app is only a starting point. Common production options:

| Option | When to use |
|--------|-------------|
| **FastAPI + pipeline** | Simple services, small models |
| **Text Generation Inference (TGI)** | High-throughput LLM serving |
| **vLLM** | Fast LLM inference with continuous batching |
| **Optimum + ONNX Runtime** | Faster CPU inference for smaller models |
| **Inference Endpoints** | Managed hosting by Hugging Face |

```python
from fastapi import FastAPI; app = FastAPI(); pipe = pipeline("sentiment-analysis")
```

```python
@app.post("/predict")
def predict(text: str): return pipe(text)
```

> Load the pipeline **once at startup**, never inside the request handler.

---

## Level 6: Best Practices and Common Pitfalls

1. **Always pin the model name.** Default models can change between library versions.
2. **Load once, reuse many times.** Creating a pipeline is expensive; calling it is cheap.
3. **Use `truncation=True`** for long inputs, otherwise you can hit the model's max length error.
4. **Match the model to the task.** A model fine-tuned for sentiment will not do NER.
5. **Use `torch_dtype="auto"` or `float16`** on GPU to save memory.
6. **Set `max_new_tokens`, not `max_length`,** for generation so the prompt length does not eat your output budget.
7. **Batch on GPU, test on CPU.** Batching can slow down CPU runs with very different input lengths.
8. **Check the model card.** It tells you the expected input format, license, languages, and limitations.
9. **Cache awareness.** Models download to `~/.cache/huggingface`; set `HF_HOME` to change it.
10. **Watch your licenses.** Not every model on the Hub is free for commercial use.

---

## Quick Reference: Learning Path

| Level | Topic | Key idea |
|-------|-------|----------|
| 1 | Basics | `pipeline("task")(input)` |
| 2 | Common tasks | Text, vision, audio, multimodal |
| 3 | Intermediate controls | Device, batching, parameters |
| 4 | Under the hood | Tokenizer + Model + Postprocess |
| 5 | Advanced | Quantization, streaming, custom pipelines, serving |
| 6 | Best practices | Pin models, load once, truncate, batch wisely |