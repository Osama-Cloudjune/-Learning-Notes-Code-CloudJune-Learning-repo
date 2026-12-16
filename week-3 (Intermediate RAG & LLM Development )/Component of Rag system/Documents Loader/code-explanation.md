# Document Loaders: Code Explanation

Install: `pip install langchain-community pypdf beautifulsoup4`

## 1. TextLoader
```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("file.txt", encoding="utf-8")
docs = loader.load()
```
- `import`: loader class laata hai.
- `TextLoader(...)`: sirf file path aur encoding set karta hai, file abhi padhi nahi jaati.
- `load()`: file padhkar `Document` ki list deta hai (yahan 1).

## 2. PyPDFLoader
```python
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader("document.pdf").load()
print(docs[0].page_content)
```
- Har page ka alag `Document` banta hai.
- `docs[0]` pehla page hai, `page_content` uska text.

## 3. WebBaseLoader
```python
from langchain_community.document_loaders import WebBaseLoader

docs = WebBaseLoader("https://example.com").load()
```
- URL ka HTML fetch karke text nikalta hai.

## 4. CSVLoader
```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="data.csv")
docs = loader.load()
print(docs[1])
```
- Har row ka ek `Document`.
- `docs[1]` doosri data row hai (index 0 se shuru).

## 5. DirectoryLoader
```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(path="books", glob="*.pdf", loader_cls=PyPDFLoader)

for doc in loader.lazy_load():
    print(doc.metadata)
```
- `path`: kaunsa folder.
- `glob`: kaunsi files (yahan sirf root ki PDFs).
- `loader_cls`: har file kis loader se padhni hai.
- `lazy_load()`: ek-ek `Document` deta hai, memory bachti hai.
- `metadata`: source file aur page number jaisi info.
