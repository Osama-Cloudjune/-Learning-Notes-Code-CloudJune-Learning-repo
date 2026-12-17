# Embedding Models: Theory

## 1. Introduction
An **embedding model** is a machine learning model that maps data (text, images, audio, products, time series) to a vector of numbers called an **embedding**. Items with similar meaning or behaviour are placed close together in this vector space.

Computers cannot compare raw meaning. "Car" and "automobile" share almost no letters, but a good embedding model gives them nearby vectors.

### Sparse and dense representations
| Property | One-hot / TF-IDF | Learned embedding |
|---|---|---|
| Size | As large as the vocabulary | Typically tens to thousands of dimensions |
| Values | Mostly zeros | Mostly non-zero |
| Captures meaning | No or very little | Yes |

### Measuring similarity
- **Cosine similarity:** `a·b / (|a| |b|)`. Compares direction and ranges from -1 to 1.
- **Dot product:** `a·b`. Affected by both direction and length.
- **Euclidean distance:** `|a - b|`. Smaller means more similar.

For vectors normalised to length 1, all three give the same ranking.

## 2. How embedding models work
1. **Input data:** raw text, images or audio.
2. **Preprocessing:** tokenisation for text, resizing and normalisation for images, resampling for audio. Heavy cleaning such as removing stop words is useful for TF-IDF but usually harmful for transformer models.
3. **Feature extraction:** a neural network learns patterns in the data.
4. **Dimensionality reduction (optional):** methods such as PCA compress the vectors. Many neural models already output compact vectors, so this step is often unnecessary.
5. **Output embedding:** used for search, classification, clustering and recommendation.

### How embeddings are learned
- **Predicting context:** Word2Vec and BERT learn by predicting missing or neighbouring words.
- **Co-occurrence statistics:** GloVe learns from how often words appear together.
- **Contrastive learning:** matching pairs are pulled together and non-matching pairs pushed apart (CLIP, Sentence-BERT fine-tuning).
- **Supervised learning:** the layer before the classifier is reused as the embedding (ResNet, VGG).

## 3. Word embedding models
### Word2Vec
A shallow neural network with two variants:
- **CBOW:** predicts the target word from its context. It is faster.
- **Skip-gram:** predicts context words from the target word. It tends to do better on rare words.

**Negative sampling** makes training efficient by updating only a few incorrect words instead of the whole vocabulary.

### GloVe
Builds a word co-occurrence matrix over a corpus and learns vectors whose dot products approximate the logarithm of the co-occurrence counts.

### BERT
A transformer encoder that reads the whole sentence in both directions. Its embeddings are **contextual**: "bank" in "river bank" differs from "bank" in "bank loan". Word2Vec and GloVe give one fixed vector per word.

## 4. Sentence and document embedding models
- **Doc2Vec:** extends Word2Vec by learning a vector for each document. New documents need an inference step.
- **InferSent:** a BiLSTM with max pooling, trained on natural language inference data.
- **Sentence-BERT:** fine-tunes BERT-style models so that sentence vectors can be compared directly with cosine similarity.

**Pooling** turns token vectors into one sentence vector, commonly by taking their mean or using the `[CLS]` token.

## 5. Audio embedding models
- **VGGish:** a VGG-like CNN that reads log-mel spectrograms and outputs a 128-dimensional vector for about every second of audio.
- **Wav2Vec 2.0:** learns from raw waveforms with self-supervision, then can be fine-tuned for speech recognition.

## 6. Image embedding models
- **CNNs (VGG, ResNet):** early layers detect edges, later layers detect objects. ResNet uses skip connections to train very deep networks.
- **CLIP:** trains an image encoder and a text encoder together, so images and captions share one vector space. This enables text-to-image search and zero-shot classification.

## 7. Choosing the right model
| Factor | Guidance |
|---|---|
| Data type | Text: Sentence-BERT. Image: ResNet or CLIP. Audio: Wav2Vec 2.0 or VGGish |
| Task | Search needs sentence embeddings; recommendation may need interaction-based embeddings |
| Speed and accuracy | Larger models cost more and are often, not always, more accurate |
| Dataset size | With little data, start from a pretrained model and fine-tune if needed |
| Language | Use a multilingual model for Hindi or mixed-language text |

Always compare candidates on your own data.

## 8. Applications
- **Semantic search:** retrieve documents by meaning.
- **Retrieval-augmented generation (RAG):** fetch relevant passages and give them to a language model.
- **Recommendation:** find items close to a user's history.
- **Image search and generation:** text encoders can retrieve images or condition a generative model.
- **Speech and music:** recognition and discovery of similar tracks.
- **Time series:** find patterns and anomalies.

## 9. Challenges
- Models can learn **bias** from training data.
- Performance may drop on a domain unlike the training data.
- Vectors from different models cannot be compared with each other.
- Changing the model means re-embedding the stored data.
- Large collections need approximate nearest neighbour indexes (FAISS, HNSW) or a vector database.

## 10. Summary
Embedding models turn data into vectors where distance reflects similarity. Choose one based on data type, task, cost and measured performance.
