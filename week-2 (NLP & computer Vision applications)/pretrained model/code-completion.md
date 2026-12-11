# Code Completion with Pretrained Models (Short Notes)

## What is it?
Code completion means a model predicts the next tokens of code given the code written so far (a prefix). It is the same idea as text generation, but the model is trained on large amounts of source code.

## How it works
- Most code models are **causal language models** (decoder-only): they predict the next token from left to right.
- **Fill-in-the-Middle (FIM)**: some models also support completing code in the middle, using both the text before the cursor (prefix) and after it (suffix). This is what IDE autocomplete needs.
- Code is tokenized into subword tokens, and generation continues until a stop token or a max length is reached.

## Popular open models (Hugging Face)
| Model | Notes |
|---|---|
| StarCoder2 | Trained on The Stack v2, supports FIM |
| Code Llama | Code-tuned Llama, supports infilling |
| Qwen2.5-Coder | Strong small and mid-size options |
| DeepSeek-Coder | Good quality, FIM support |

Check each model card for exact sizes, license and FIM tokens before use.

## Basic completion (prefix only)

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

name = "bigcode/starcoder2-3b"   # any code model works; smaller ones run on CPU
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto")

prompt = "def fibonacci(n):\n    "
inputs = tok(prompt, return_tensors="pt").to(model.device)

out = model.generate(**inputs, max_new_tokens=64, do_sample=False)  # greedy = deterministic
print(tok.decode(out[0], skip_special_tokens=True))
```

## Fill-in-the-Middle (FIM)
FIM uses special tokens to mark prefix, suffix and the middle to generate. The tokens differ per model (StarCoder style shown below).

```python
prefix = "def add(a, b):\n    "
suffix = "\n    return result"
prompt = f"<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>"

inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Useful generation settings
- `max_new_tokens`: limits completion length.
- `temperature` / `top_p` (with `do_sample=True`): more variety; keep low for code (0.1 to 0.3).
- `do_sample=False`: greedy, most predictable output.
- Stop sequences (e.g. `\n\n`, `\ndef `): stop at a sensible point.

## Tips
- Give good context: imports, function signature, docstring and comments improve results.
- Always review and test generated code; models can produce bugs or insecure code.
- For speed and memory, use fp16/bf16 or 4-bit quantization.
- Evaluate with benchmarks like HumanEval (pass@k): the generated code is run against unit tests.
