# NLP Pretrained Models: Short Theory

## 1. Basics

- **Pretrained model**: a model already trained on huge text data, with its weights shared publicly (e.g. BERT, GPT-2, T5).
- **Transfer learning**: reuse that general language knowledge for your own task instead of training from scratch.
- **Pretraining**: train on raw text with self-supervised objectives (no manual labels). Very expensive, done by big labs.
- **Fine-tuning**: continue training on your small labeled dataset. Cheap.
- **Inference**: use the trained model for predictions (no weight updates).
- **Why use them**: less data, less compute, better accuracy, fast prototyping.
- **Limitations**: large size, bias from training data, domain mismatch, input length limits.

## 2. Core Building Blocks

- **Tokenizer**: converts text into subword tokens and IDs (WordPiece for BERT, BPE for GPT, SentencePiece for T5). Always use the tokenizer that matches the model.
- **Attention mask**: 1 for real tokens, 0 for padding.
- **Self-attention**: every token looks at other tokens to build a context-aware vector.
- **Logits**: raw output scores; softmax turns them into probabilities.

## 3. Three Model Families

| Family | Examples | Attention | Pretraining task | Best for |
|---|---|---|---|---|
| Encoder-only | BERT, RoBERTa, DistilBERT | Bidirectional | Masked word prediction (MLM) | Classification, NER, QA, embeddings |
| Decoder-only | GPT-2, LLaMA, Mistral | Causal (left only) | Next-token prediction | Text generation, chat, code |
| Encoder-decoder | T5, BART | Both | Span corruption / denoising | Summarization, translation |

## 4. BERT

- Encoder-only Transformer that reads the whole sentence at once (bidirectional).
- Pretrained with **MLM** (hide about 15% of tokens and predict them) and NSP (next sentence prediction, later dropped in RoBERTa).
- Input embedding = token + position + segment embeddings.
- `[CLS]` vector represents the whole sentence for classification.
- bert-base: 12 layers, 768 hidden size, 12 heads, about 110M parameters.
- Variants: DistilBERT (smaller, faster), RoBERTa (better training), ALBERT (fewer parameters), DeBERTa (often most accurate), XLM-R (multilingual).
- Limits: 512 token max, not built for text generation.

## 5. GPT

- Decoder-only Transformer with a **causal mask**: each token sees only previous tokens.
- Pretrained with **next-token prediction**; generation repeats this in a loop (autoregressive).
- **Decoding methods**: greedy, beam search, temperature, top-k, top-p.
- **KV cache** speeds up generation by reusing past keys and values.
- A base GPT only continues text. Chat models add **SFT** (instruction tuning) and **RLHF/DPO** (preference tuning).
- Limits: hallucination, bias, high memory cost for large models.

## 6. Transformer-XL

- Solves the **fixed context** problem: normal Transformers cut text into separate chunks and lose context between them.
- **Segment-level recurrence**: cache hidden states of the previous segment and reuse them as extra context (no gradient through the cache).
- **Relative positional encoding**: positions are based on distance between tokens, so cached and current tokens do not conflict.
- Result: longer dependencies and much faster evaluation. Its ideas influenced XLNet.

## 7. T5 (Text-to-Text Transfer Transformer)

- Treats **every NLP task as text in, text out** using a task prefix (e.g. `translate English to German:`, `summarize:`).
- Encoder-decoder architecture; the decoder uses **cross-attention** over encoder outputs.
- Pretrained on C4 with **span corruption**: spans replaced by sentinel tokens (`<extra_id_0>`), and the model outputs the missing spans.
- Uses **relative position bias**, RMS-style LayerNorm and pre-LayerNorm.
- Variants: T5 v1.1, **Flan-T5** (instruction-tuned, good default), mT5 (multilingual), LongT5.
- Tip: avoid fp16 (unstable); use bf16 or fp32.

## 8. Transfer Learning and Fine-Tuning Strategies

| Strategy | What is trained | Cost |
|---|---|---|
| Feature extraction | Only a new classifier on frozen model outputs | Lowest |
| Partial / gradual unfreezing | Top layers plus head, then more layers step by step | Medium |
| Full fine-tuning | All weights | High |
| PEFT (LoRA / QLoRA) | Small adapter matrices only (under 1% of parameters) | Low |

**Typical workflow**
1. Split data into train, validation and test (keep test untouched until the end).
2. Tokenize with the model's own tokenizer, use dynamic padding.
3. Build a cheap baseline (frozen features plus logistic regression).
4. Add a task head and fine-tune with a small learning rate.
5. Monitor validation loss/F1, use early stopping, keep the best checkpoint.
6. Evaluate on the test set, inspect wrong predictions, then save model and tokenizer.

**Common hyperparameters (encoder models)**: learning rate 2e-5 to 5e-5, batch size 16 or 32, 2 to 4 epochs, warmup 6 to 10%, weight decay 0.01.

**Common problems**
- Overfitting: use early stopping, weight decay, dropout, fewer epochs, more data.
- Catastrophic forgetting: use a smaller learning rate, layer-wise LR decay, gradual unfreezing or LoRA.
- Results vary by random seed: report mean over several seeds.

## 9. Choosing a Model

- Classification, NER, QA, search: small encoder (DistilBERT, RoBERTa).
- Generation and chat: decoder-only (GPT-2 for learning, LLaMA/Mistral/Qwen for quality).
- Summarization and translation: encoder-decoder (BART, T5, Flan-T5).
- Semantic search and RAG: sentence-embedding models.
- Non-English text: multilingual models (XLM-R, mT5).
- Start small, measure, scale up only if needed.

## 10. Quick Comparison

| | BERT | GPT | T5 | Transformer-XL |
|---|---|---|---|---|
| Type | Encoder | Decoder | Encoder-decoder | Decoder with memory |
| Objective | MLM | Next token | Span corruption | Next token |
| Position | Absolute | Absolute | Relative bias | Relative encoding |
| Main strength | Understanding | Generation | Text-to-text tasks | Long context |
