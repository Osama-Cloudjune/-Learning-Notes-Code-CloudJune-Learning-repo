# Text Splitting: Code Implementation

```bash
pip install langchain-text-splitters langchain-community pypdf tiktoken
```

## 1. CharacterTextSplitter
```python
from langchain_text_splitters import CharacterTextSplitter

text = "LangChain ek framework hai.\n\nRAG retrieval aur generation ko jodta hai."

splitter = CharacterTextSplitter(separator="\n\n", chunk_size=40, chunk_overlap=0)
print(splitter.split_text(text))
```
Sirf `separator` par todta hai.

## 2. RecursiveCharacterTextSplitter
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=10)
for chunk in splitter.split_text(text):
    print(len(chunk), "->", chunk)
```
Paragraph, line, word ke order mein todta hai.

## 3. PDF ke saath (RAG style)
```python
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader("document.pdf").load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

print(len(chunks))
print(chunks[0].metadata)   # source aur page bane rehte hain
```

## 4. Token based
```python
from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=100, chunk_overlap=20)
chunks = splitter.split_text(text)
```
`chunk_size` yahan tokens mein hai.

## 5. Markdown
```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

md = "# Guide\nIntro\n## Setup\nInstall karein"

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2")]
)
for doc in splitter.split_text(md):
    print(doc.metadata, doc.page_content)
```
Headings metadata mein aa jaati hain. Bade sections ko baad mein Recursive se todein.

## 6. Source code
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

code = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n"

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON, chunk_size=50, chunk_overlap=0
)
print(splitter.split_text(code))
```

## 7. Semantic (experimental)
```bash
pip install langchain-experimental langchain-openai
```
```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(OpenAIEmbeddings(), breakpoint_threshold_type="percentile")
docs = splitter.create_documents([open("notes.txt", encoding="utf-8").read()])
```
`OPENAI_API_KEY` chahiye. Ye experimental package hai, use karne se pehle current status check karein.
