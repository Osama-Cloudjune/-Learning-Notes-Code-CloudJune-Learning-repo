# CloudJune Learning: Notes & Code

Teen hafton ka step-wise safar: **ML foundations → NLP & Computer Vision → RAG & LLM development**.

## Contents
- [Setup](#setup)
- [Week 1](#week-1-ml-aur-deep-learning-foundations)
- [Week 2](#week-2-nlp-aur-computer-vision)
- [Week 3](#week-3-rag-aur-llm-development)
- [Architecture](#architecture)

## Setup

```bash
git clone https://github.com/Osama-Cloudjune/-Learning-Notes-Code-CloudJune-Learning-repo.git cloudjune
cd cloudjune
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install jupyter
```

Har week ke packages:

```bash
# Week 1
pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision
# Week 2
pip install nltk spacy gensim transformers datasets diffusers tensorflow opencv-python ultralytics
# Week 3
pip install sentence-transformers langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-chroma faiss-cpu pypdf librosa
```

Kisi notebook mein `ModuleNotFoundError` aaye to wo package alag se install karo. Phir `jupyter notebook` chalao.

## Week 1: ML aur Deep Learning foundations

| Step | Topic | Kya seekhna / karna hai | Open |
|---|---|---|---|
| 1 | PyTorch basics | Tensors, autograd, nn, DataLoader, training loop | [open](week-1/pytorch) |
| 2 | Feature engineering | Imputation, encoding, scaling, transforms, pipelines | [open](week-1/feature-engineering) |
| 3 | Ensemble methods | Random Forest, AdaBoost, Gradient Boosting, Stacking | [open](week-1/Ensemble%20methods) |
| 4 | Evaluation metrics | Classification, regression, DL metrics | [open](week-1/Model-Evaluation%20metrics) |
| 5 | Model selection | Models compare karna | [open](week-1/model%20selections) |
| 6 | Hyperparameter tuning | Model ko tune karna | [open](week-1/Hyperparameter-tunning) |
| 7 | Neural networks | Training aur optimization | [open](week-1/Neural%20Network) |
| 8 | Transfer learning | Pretrained model reuse | [open](week-1/Transfer-learning) |

**Checkpoint:** ek dataset par pipeline banao, do models compare karo, tune karo aur sahi metric se evaluate karo.

## Week 2: NLP aur Computer Vision

| Step | Topic | Kya seekhna / karna hai | Open |
|---|---|---|---|
| 1 | Text preprocessing | Normalization, stopwords, stemming, lemmatization, POS | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Text%20Preprocessing) |
| 2 | Tokenization | Text ko tokens mein todna | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Tokenization) |
| 3 | Text representation | One-hot, BoW, N-gram, TF-IDF, LDA/LSA | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Text%20Representation%20Techniques) |
| 4 | Embeddings | Word2Vec, GloVe, fastText | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Embeddings) |
| 5 | BERT | Contextual representation, tokenizer | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/BERT%20Model%20-%20NLP) |
| 6 | Pretrained models | NLP pretrained models ka use | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/pretrained%20model) |
| 7 | Hugging Face | Pipelines, transformers, datasets, diffusers | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Hugging%20Face%20pipelines) |
| 8 | OpenCV | Image handling aur processing | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/open-cv) |
| 9 | CNN | CNN aur classic architectures | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/CNN) |
| 10 | YOLO | Object detection | [open](week-2%20%28NLP%20%26%20computer%20Vision%20applications%29/Object-detection%20using%20yolo) |

**Checkpoint:** ek text classifier (TF-IDF vs BERT) aur ek image task (CNN ya YOLO) khud chalao.

## Week 3: RAG aur LLM development

| Step | Topic | Kya seekhna / karna hai | Open |
|---|---|---|---|
| 1 | Embedding models | Sentence, image, audio embeddings; model choose karna | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/Embedding-models) |
| 2 | Document loaders | PDF, CSV, web, text load karna | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/Component%20of%20Rag%20system/Documents%20Loader) |
| 3 | Text splitters | Documents ko chunks mein todna | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/Component%20of%20Rag%20system/Text-splitters) |
| 4 | Vector database | Brute force, IVF, KD-Tree, HNSW, PQ | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/vector-Database) |
| 5 | Vector stores | LangChain ke saath FAISS / Chroma | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/Component%20of%20Rag%20system/vector-stores) |
| 6 | Retrievers | Similarity, MMR aur baaki types | [open](week-3%20%28Intermediate%20RAG%20%26%20LLM%20Development%20%29/Component%20of%20Rag%20system/Retrievers) |

**Checkpoint:** apne PDF par retrieval pipeline banao: load → split → embed → store → retrieve.

## Architecture

Teeno weeks ka poora flow ek diagram mein. Week 3 ka LLM answer wala hissa agla step hai, abhi repo ke topics mein nahi hai.

```mermaid
flowchart TB
    SRC[("Raw data: tables, text, images, audio, PDF, web")]

    subgraph W1["WEEK 1: ML and Deep Learning Foundations"]
        direction LR
        FE["Feature engineering"] --> ML["Models and Ensembles"] --> EV["Evaluation"] --> TU["Selection and Tuning"]
        PT["PyTorch"] --> NN["Neural Networks"] --> TL["Transfer Learning"]
    end

    subgraph W2["WEEK 2: NLP and Computer Vision"]
        direction LR
        subgraph NLP["NLP pipeline"]
            direction TB
            PP["Preprocessing"] --> TK["Tokenization"] --> TR["BoW / TF-IDF"] --> EMB["Word embeddings"] --> BERT["BERT and pretrained models"] --> HF["Hugging Face"]
        end
        subgraph CV["Vision pipeline"]
            direction TB
            OC["OpenCV"] --> CNN["CNN"] --> YOLO["YOLO detection"]
        end
    end

    subgraph W3["WEEK 3: RAG and LLM Development"]
        direction TB
        subgraph ING["Ingestion (offline)"]
            direction LR
            DL["Document Loaders"] --> TS["Text Splitters"] --> EM["Embedding Models"] --> VS[("Vector Store / Vector DB")]
        end
        subgraph QRY["Query (online)"]
            direction LR
            Q["User query"] --> QE["Query embedding"] --> RT["Retriever"] --> CTX["Relevant chunks"] -.-> LLM["LLM answer (next step)"]
        end
        VS --> RT
    end

    SRC --> W1
    W1 --> W2
    W2 --> W3
```