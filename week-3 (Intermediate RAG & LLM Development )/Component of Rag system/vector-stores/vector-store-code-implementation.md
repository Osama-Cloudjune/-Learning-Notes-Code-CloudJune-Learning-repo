# Vector Stores in LangChain --- Code Implementation (Basic to Advanced)

> Notebook-ready practical guide. The same AI knowledge-base dataset is
> reused for embeddings, FAISS, Chroma, retrieval, filtering,
> persistence, and MMR.

## 0. What we will build

1.  Prepare one AI knowledge-base dataset.
2.  Convert it into LangChain `Document` objects.
3.  Split documents into chunks.
4.  Load a local Hugging Face embedding model.
5.  Create and query FAISS.
6.  Save and reload FAISS.
7.  Create and query persistent Chroma.
8.  Add, update, and delete records.
9.  Use metadata filters and retrievers.
10. Try MMR and build a retrieval pipeline.

Run cells in order. The first model download may take time. This guide
uses local embeddings and does not require an OpenAI API key.

## 1. Install packages

In Jupyter Notebook:

``` python
%pip install -U langchain langchain-core langchain-community langchain-text-splitters
%pip install -U langchain-huggingface sentence-transformers
%pip install -U faiss-cpu langchain-chroma chromadb
```

In PowerShell or a terminal:

``` bash
python -m pip install -U langchain langchain-core langchain-community langchain-text-splitters
python -m pip install -U langchain-huggingface sentence-transformers
python -m pip install -U faiss-cpu langchain-chroma chromadb
```

Restart the notebook kernel after installation if imports fail.

## 2. Import libraries

``` python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma

from pathlib import Path
```

## 3. Create one common dataset

We will use one topic throughout: Artificial Intelligence and related
fields.

``` python
texts = [
    """
    Artificial Intelligence (AI) is a branch of computer science.
    It focuses on building systems that can perform tasks
    associated with human intelligence, such as reasoning,
    learning, planning and language understanding.
    """,

    """
    Machine Learning (ML) is a subset of Artificial Intelligence.
    It enables computers to learn patterns from data and improve
    their performance without being explicitly programmed
    for every individual task.
    """,

    """
    Deep Learning is a subset of Machine Learning.
    It uses artificial neural networks with multiple layers
    to learn complex patterns from large amounts of data.
    Common applications include image recognition and speech processing.
    """,

    """
    Natural Language Processing (NLP) is a field of AI that
    helps computers process, understand and generate human language.
    Applications include text classification, translation,
    sentiment analysis and chatbots.
    """,

    """
    Computer Vision enables machines to interpret images and videos.
    It uses image processing and machine learning techniques
    for tasks such as object detection, image classification
    and face recognition.
    """,

    """
    Generative AI uses models trained on data to generate new content.
    It can create text, images, audio, video and computer code.
    Large Language Models are an important category of generative models.
    """,

    """
    Retrieval Augmented Generation (RAG) combines information retrieval
    with a generative language model. It retrieves relevant external
    information and supplies that context to the model before it answers.
    """,

    """
    A vector database stores vector embeddings and supports
    similarity search. It can retrieve records whose vector
    representations are close to a query vector.
    """,

    """
    MLOps combines machine learning, software engineering
    and operational practices. It supports reproducible training,
    deployment, monitoring and maintenance of machine learning models.
    """,

    """
    Data preprocessing prepares raw data for machine learning.
    Common tasks include handling missing values, removing duplicates,
    encoding categories, scaling numerical features and splitting data.
    """
]

print("Total source documents:", len(texts))
```

## 4. Convert text into LangChain Documents

A LangChain `Document` contains `page_content` and `metadata`.

``` python
documents = []

for i, text in enumerate(texts):
    doc = Document(
        page_content=text.strip(),
        metadata={
            "doc_id": f"ai-{i+1}",
            "category": "AI",
            "source": "AI_Knowledge_Base",
            "topic_number": i + 1
        }
    )
    documents.append(doc)

print("Total LangChain Documents:", len(documents))
print(documents[0])
```

Inspect the dataset:

``` python
for doc in documents:
    print("ID:", doc.metadata["doc_id"])
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("-" * 60)
```

## 5. Split documents into chunks

A vector store normally indexes chunks rather than entire long
documents.

``` python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=40,
    length_function=len,
    add_start_index=True
)

chunks = splitter.split_documents(documents)

print("Original documents:", len(documents))
print("Total chunks:", len(chunks))
```

Inspect the first few chunks:

``` python
for i, chunk in enumerate(chunks[:5]):
    print(f"\\nCHUNK {i+1}")
    print("Text:", chunk.page_content)
    print("Metadata:", chunk.metadata)
    print("Character count:", len(chunk.page_content))
```

`chunk_size` and `chunk_overlap` above are measured in characters
because `length_function=len`; they are not token counts.

## 6. Load the embedding model

We will use Sentence Transformers model `all-MiniLM-L6-v2`.

``` python
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("Embedding model loaded!")
```

The model downloads the first time it is used. If your machine has a
supported GPU and compatible PyTorch setup, you can change the device to
`"cuda"`.

## 7. Generate an embedding for a query

`embed_query()` converts a query string into a vector.

``` python
sample_query = "How do computers learn from data?"

query_vector = embedding_model.embed_query(sample_query)

print("Vector dimensions:", len(query_vector))
print("First 10 values:", query_vector[:10])
```

For this model, the expected embedding dimension is 384.

Generate one document embedding:

``` python
document_vector = embedding_model.embed_documents(
    [chunks[0].page_content]
)[0]

print("Document vector dimensions:", len(document_vector))
```

Document and query vectors must belong to a compatible embedding space.

## 8. Create a FAISS vector store

FAISS is useful for local similarity-search experiments.

``` python
faiss_db = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

print("FAISS vector store created!")
```

## 9. FAISS similarity search

``` python
query = "What is machine learning?"

results = faiss_db.similarity_search(
    query,
    k=3
)

for rank, doc in enumerate(results, start=1):
    print(f"\\nRESULT {rank}")
    print(doc.page_content)
    print("Metadata:", doc.metadata)
```

`k=3` requests up to three results. It does not guarantee every result
is relevant.

## 10. FAISS search with scores

``` python
scored_results = faiss_db.similarity_search_with_score(
    "How do neural networks work?",
    k=3
)

for doc, score in scored_results:
    print("\\nContent:", doc.page_content)
    print("L2 distance:", score)
```

With the usual LangChain FAISS default L2 index, a lower distance
indicates a closer vector. This is not a percentage or a 0-to-1
relevance score.

## 11. FAISS metadata filtering

``` python
filtered_results = faiss_db.similarity_search(
    "Explain machine learning",
    k=3,
    filter={"category": "AI"}
)

for doc in filtered_results:
    print(doc.page_content)
    print(doc.metadata)
```

FAISS's LangChain metadata filter is applied to retrieved candidates. It
is not the same as a native metadata index in a database.

## 12. Save FAISS locally

``` python
faiss_path = "faiss_ai_knowledge"

faiss_db.save_local(faiss_path)

print("FAISS saved at:", faiss_path)
```

## 13. Load the saved FAISS index

``` python
loaded_faiss_db = FAISS.load_local(
    faiss_path,
    embedding_model,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded!")
```

**Security warning:** FAISS local persistence uses pickle-backed data.
Only load files you created or obtained from a trusted source. Loading
an untrusted pickle can execute malicious code.

Test the loaded index:

``` python
loaded_results = loaded_faiss_db.similarity_search(
    "What is natural language processing?",
    k=2
)

for doc in loaded_results:
    print(doc.page_content)
```

## 14. Add a new document to FAISS

``` python
new_doc = Document(
    page_content=(
        "Model evaluation measures how well a trained model "
        "performs on unseen data. Common classification metrics "
        "include accuracy, precision, recall and F1-score."
    ),
    metadata={
        "doc_id": "ai-extra-1",
        "category": "AI",
        "source": "Additional_Notes",
        "topic_number": 11
    }
)

new_ids = faiss_db.add_documents(
    documents=[new_doc]
)

print("Added IDs:", new_ids)
```

Search for it:

``` python
new_results = faiss_db.similarity_search(
    "How can classification models be evaluated?",
    k=2
)

for doc in new_results:
    print(doc.page_content)
```

## 15. Delete a document from FAISS

Use the actual ID returned when the document was inserted.

``` python
print("IDs returned during insertion:", new_ids)

faiss_db.delete(ids=new_ids)

print("Requested FAISS document deletion.")
```

Exact delete behaviour and return values can vary by integration
version. Verify the result with a follow-up search or the integration's
documented ID lookup method.

## 16. Create a Chroma vector store

Chroma stores documents, embeddings, and metadata in a collection.

``` python
chroma_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="ai_knowledge_demo"
)

print("Chroma vector store created!")
```

## 17. Chroma similarity search

``` python
chroma_results = chroma_db.similarity_search(
    "What is deep learning?",
    k=3
)

for rank, doc in enumerate(chroma_results, start=1):
    print(f"\\nRESULT {rank}")
    print(doc.page_content)
    print(doc.metadata)
```

## 18. Chroma search with distance scores

``` python
chroma_scored = chroma_db.similarity_search_with_score(
    "Explain NLP",
    k=3
)

for doc, distance in chroma_scored:
    print("\\nContent:", doc.page_content)
    print("Distance:", distance)
```

For the standard Chroma distance-returning method, lower distance
indicates a closer match. Score ranges and metric interpretation depend
on the configured distance space.

## 19. Chroma metadata filtering

``` python
chroma_filtered = chroma_db.similarity_search(
    "Explain artificial intelligence",
    k=3,
    filter={"category": "AI"}
)

for doc in chroma_filtered:
    print(doc.page_content)
    print(doc.metadata)
```

Chroma uses provider-specific filter syntax. More complex conditions can
use its documented operators.

## 20. Create a persistent Chroma database

``` python
chroma_path = "./chroma_ai_database"

persistent_chroma = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="ai_knowledge_persistent",
    persist_directory=chroma_path
)

print("Persistent Chroma database created!")
```

Chroma's persistence is managed by its local persistent client. In
current integrations, explicit `persist()` calls are generally
unnecessary.

## 21. Reload the persistent Chroma collection

Run this in a later session to reconnect to the existing collection:

``` python
loaded_chroma = Chroma(
    collection_name="ai_knowledge_persistent",
    embedding_function=embedding_model,
    persist_directory=chroma_path
)

print("Existing Chroma collection loaded!")
```

Test the collection:

``` python
loaded_chroma_results = loaded_chroma.similarity_search(
    "What is generative AI?",
    k=2
)

for doc in loaded_chroma_results:
    print(doc.page_content)
```

## 22. Add a document to Chroma

Use a stable ID so the record can be identified later.

``` python
chroma_new_doc = Document(
    page_content=(
        "Feature engineering creates or transforms input variables "
        "to help machine learning models learn useful patterns."
    ),
    metadata={
        "doc_id": "ai-extra-2",
        "category": "AI",
        "source": "Additional_Notes"
    }
)

chroma_db.add_documents(
    documents=[chroma_new_doc],
    ids=["ai-extra-2"]
)

print("Document added to Chroma!")
```

Test:

``` python
results = chroma_db.similarity_search(
    "What is feature engineering?",
    k=2
)

for doc in results:
    print(doc.page_content)
```

## 23. Update a Chroma document

Use the same ID to update the existing record.

``` python
updated_doc = Document(
    page_content=(
        "Feature engineering creates, selects, or transforms "
        "features to improve the usefulness of input data "
        "for a machine learning model."
    ),
    metadata={
        "doc_id": "ai-extra-2",
        "category": "AI",
        "source": "Updated_Notes"
    }
)

chroma_db.update_documents(
    ids=["ai-extra-2"],
    documents=[updated_doc]
)

print("Chroma document updated!")
```

## 24. Delete a Chroma document

``` python
chroma_db.delete(
    ids=["ai-extra-2"]
)

print("Delete request sent to Chroma!")
```

## 25. Convert a vector store into a retriever

A retriever provides a common interface for retrieving documents.

``` python
retriever = faiss_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

retrieved_docs = retriever.invoke(
    "How can AI understand human language?"
)

for doc in retrieved_docs:
    print(doc.page_content)
    print(doc.metadata)
    print("-" * 50)
```

Try a different top-K:

``` python
retriever_k5 = faiss_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

docs_k5 = retriever_k5.invoke(
    "Explain machine learning and deep learning"
)

print("Retrieved:", len(docs_k5))
```

## 26. Maximum Marginal Relevance (MMR)

MMR attempts to return relevant but less repetitive results.

``` python
mmr_retriever = faiss_db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 8,
        "lambda_mult": 0.5
    }
)

mmr_docs = mmr_retriever.invoke(
    "Explain AI and its applications"
)

for i, doc in enumerate(mmr_docs, start=1):
    print(f"\\nMMR RESULT {i}")
    print(doc.page_content)
```

-   `k`: final number of documents requested.
-   `fetch_k`: candidate pool fetched before MMR selection.
-   `lambda_mult`: relevance/diversity balance in this integration.
    Check the installed integration documentation for its supported
    range and exact semantics.

## 27. Compare similarity search and MMR

``` python
query = "Explain artificial intelligence applications"

similarity_docs = faiss_db.similarity_search(
    query,
    k=3
)

mmr_docs = faiss_db.max_marginal_relevance_search(
    query,
    k=3,
    fetch_k=8,
    lambda_mult=0.5
)

print("========== SIMILARITY SEARCH ==========")

for doc in similarity_docs:
    print(doc.page_content)
    print()

print("========== MMR SEARCH ==========")

for doc in mmr_docs:
    print(doc.page_content)
    print()
```

Compare whether MMR reduces repeated information for this dataset.

## 28. Build a reusable retrieval function

``` python
def retrieve_context(query, vector_store, k=3):
    results = vector_store.similarity_search(
        query,
        k=k
    )

    context = "\\n\\n".join(
        doc.page_content for doc in results
    )

    return results, context


query = "How do computers process human language?"

retrieved_docs, context = retrieve_context(
    query=query,
    vector_store=faiss_db,
    k=3
)

print("USER QUERY:", query)
print("\\nRETRIEVED CONTEXT:\\n")
print(context)
```

This function retrieves context only. It does not call an LLM or
generate an answer.

## 29. Complete mini RAG retrieval pipeline

This combines loading, splitting, embedding, indexing, and retrieval. It
is a retrieval pipeline, not yet a complete question-answering RAG
chain.

``` python
# STEP 1: Documents
docs = [
    Document(
        page_content=text.strip(),
        metadata={
            "doc_id": f"rag-{i+1}",
            "source": "AI_Knowledge_Base",
            "category": "AI"
        }
    )
    for i, text in enumerate(texts)
]

# STEP 2: Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=40,
    add_start_index=True
)

document_chunks = splitter.split_documents(docs)

# STEP 3: Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# STEP 4: Vector store
db = FAISS.from_documents(
    document_chunks,
    embeddings
)

# STEP 5: User question
question = "How can an AI system retrieve relevant information?"

# STEP 6: Retrieve documents
relevant_docs = db.similarity_search(
    question,
    k=3
)

# STEP 7: Build context
context = "\\n\\n".join(
    doc.page_content for doc in relevant_docs
)

print("QUESTION:")
print(question)

print("\\nRETRIEVED CONTEXT:")
print(context)
```

## 30. Inspect retrieval results

``` python
for rank, doc in enumerate(relevant_docs, start=1):
    print(f"\\nRank: {rank}")
    print("Source:", doc.metadata.get("source"))
    print("Document ID:", doc.metadata.get("doc_id"))
    print("Content:", doc.page_content)
```

Inspect retrieved chunks before connecting an LLM. If the context is
wrong, improve the source data, chunking, embeddings, filters, or
retrieval settings first.

## 31. Optional: clear local demo data

Only run this if you want to remove the local demo folders created by
this notebook.

``` python
# WARNING: This permanently deletes these local demo folders.
# Make sure they contain no data you want to keep.

# import shutil
# shutil.rmtree("faiss_ai_knowledge", ignore_errors=True)
# shutil.rmtree("./chroma_ai_database", ignore_errors=True)

print("Cleanup commands are commented out for safety.")
```

## 32. Common errors and fixes

### `ModuleNotFoundError`

Install the missing packages in the active notebook environment:

``` python
%pip install -U langchain-huggingface langchain-community langchain-chroma faiss-cpu
```

Restart the kernel if necessary.

### Hugging Face model download fails

-   Check your internet connection.
-   Retry after some time.
-   Confirm that the model name is correct.
-   Check whether the environment can access Hugging Face.

### CUDA is unavailable

Use CPU:

``` python
model_kwargs={"device": "cpu"}
```

The example model is small enough for CPU learning, though processing
may be slower.

### FAISS dimension mismatch

All vectors in one index must have compatible dimensions. Use the same
embedding model and configuration used when creating the index. Rebuild
the index if you change to an incompatible model.

### Chroma collection already exists

Connect to the existing collection using the same collection name and
persistence directory, or use a new collection name for a fresh
experiment. Do not delete a collection unless you intend to remove its
stored data.

### Results are not relevant

1.  Inspect the original document text.
2.  Check chunk size and overlap.
3.  Try a different embedding model.
4.  Inspect the top-K retrieved chunks.
5.  Apply suitable metadata filters.
6.  Try MMR or a reranker.
7.  Evaluate with representative test questions.

## 33. Practice exercises

1.  Change `chunk_size` from 250 to 100 and compare the number of
    chunks.
2.  Change `chunk_overlap` from 40 to 10 and inspect chunk boundaries.
3.  Search for five questions and inspect the results.
4.  Compare `k=2`, `k=3`, and `k=5`.
5.  Compare FAISS and Chroma using the same documents and embedding
    model.
6.  Save and reload FAISS, then verify that search works.
7.  Create a persistent Chroma collection and reconnect to it.
8.  Add a new document and retrieve it.
9.  Update and delete a Chroma record using its stable ID.
10. Compare similarity search with MMR.
11. Add metadata such as `topic`, `source`, and `department`, then
    filter results.
12. Create test questions with expected source documents and evaluate
    Recall@K.

## 34. Quick revision

  -----------------------------------------------------------------------
  Method                              Purpose
  ----------------------------------- -----------------------------------
  `embed_query()`                     Convert one query into a vector

  `embed_documents()`                 Convert multiple documents into
                                      vectors

  `FAISS.from_documents()`            Build a FAISS index from documents

  `Chroma.from_documents()`           Create a Chroma collection from
                                      documents

  `similarity_search()`               Retrieve nearest documents

  `similarity_search_with_score()`    Retrieve documents with
                                      provider-specific scores

  `save_local()`                      Save a FAISS index locally

  `load_local()`                      Load a saved FAISS index

  `add_documents()`                   Insert documents

  `update_documents()`                Update documents where supported

  `delete()`                          Delete records by ID

  `as_retriever()`                    Create a retriever interface

  `max_marginal_relevance_search()`   Retrieve relevant, diverse results
  -----------------------------------------------------------------------

**Final takeaway:** A vector store is the searchable storage layer for
embeddings. Learn FAISS first to understand local vector indexing, then
Chroma for persistent collections, and finally retrievers, MMR, hybrid
search, reranking, and retrieval evaluation.
