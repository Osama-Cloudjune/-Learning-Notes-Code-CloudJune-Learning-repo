# LangChain Document Loaders: Theory Notes

## Contents
1. RAG ka quick recap
2. Document Loader kya hai
3. Document object
4. TextLoader
5. PyPDFLoader
6. WebBaseLoader
7. CSVLoader
8. DirectoryLoader
9. `load()` vs `lazy_load()`
10. Custom Loader
11. Best practices aur common problems
12. Interview revision

---

## 1. RAG ka quick recap

**Retrieval-Augmented Generation (RAG)** mein model pehle knowledge base se relevant documents dhoondhta hai, phir unhe context banakar answer generate karta hai.

**Kyun chahiye?**
- **Up-to-date information:** model ko retrain kiye bina naya data mil jata hai.
- **Kam hallucination:** answer actual documents par based hota hai. Hallucination kam hoti hai, khatam nahi.
- **Privacy:** data aapke apne knowledge base mein reh sakta hai. Lekin agar LLM external API hai, to retrieved chunks us API ko bheje jaate hain.
- **Bade documents:** poora document dene ke bajay sirf relevant chunks bheje jaate hain, isliye context window ki limit handle ho jaati hai.

**Pipeline**

```
Load → Split → Embed → Store → Retrieve → Generate
```

Pehla step **Document Loader** ka hai.

---

## 2. Document Loader kya hai?

Document Loader alag-alag sources (text, PDF, web, CSV, database) se data padhta hai aur use ek **standard `Document` format** mein convert karta hai. Isse aage ka pipeline same rehta hai, source chahe jo ho.

**Kaam ke 3 steps**
1. **Source se connect:** file system, URL ya database (zarurat ho to authentication).
2. **Content extract:** format ke hisaab se parse karna.
3. **Transform:** `Document` objects banana aur metadata jodna.

Sabhi loaders `BaseLoader` interface follow karte hain.

---

## 3. Document object

```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain ek framework hai...",
    metadata={"source": "intro.txt"}
)
```

| Field | Matlab |
|---|---|
| `page_content` | Actual text |
| `metadata` | Text ke baare mein info (source, page, row, etc.) |

Metadata filtering aur citation (answer kahan se aaya) mein kaam aata hai.

### Setup

```bash
pip install langchain-community pypdf beautifulsoup4
```

> **Note (December 2026):** LangChain ke official docs ke mutabik `langchain-community` package ab **unmaintained / sunset** hai, aur naye projects ke liye partner packages prefer karne ko kaha gaya hai. Neeche ke examples concept samajhne aur course follow karne ke liye `langchain_community` use karte hain. Production se pehle current docs check karein: https://docs.langchain.com/oss/python/integrations/document_loaders
>
> Purana import `from langchain.document_loaders import ...` deprecated hai.

---

## 4. TextLoader

Plain text files (`.txt`, `.md`, `.py`, logs) ke liye. By default **ek file = ek Document**.

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("notes.txt", encoding="utf-8")
docs = loader.load()

print(len(docs))            # 1
print(docs[0].metadata)     # {'source': 'notes.txt'}
```

---

## 5. PyPDFLoader

PDF ke liye. By default **ek page = ek Document**.

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("paper.pdf")
docs = loader.load()

print(len(docs))                 # pages ki sankhya
print(docs[0].metadata["page"])  # 0 (counting 0 se)
```

**Limitation:** scanned (image wali) PDF se text nahi nikalta, uske liye OCR chahiye. Complex tables aur multi-column layout bhi bigad sakte hain.

| Zarurat | Option |
|---|---|
| Simple text PDF | PyPDFLoader |
| Tables | PDFPlumberLoader |
| Fast extraction, layout info | PyMuPDFLoader |
| Scanned PDF | OCR based loader (jaise Unstructured) |

---

## 6. WebBaseLoader

Web page ka HTML fetch karke text nikalta hai (BeautifulSoup use karta hai).

```python
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://example.com")
docs = loader.load()
```

- Static pages ke liye achha hai.
- JavaScript se render hone wale pages ke liye `SeleniumURLLoader` ya `PlaywrightURLLoader` dekhein.
- Menu, ads jaisa noise aa sakta hai, isliye cleaning karein.

---

## 7. CSVLoader

By default **ek row = ek Document**.

```python
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="Social_Network_Ads.csv", encoding="utf-8")
docs = loader.load()

print(len(docs))   # data rows ki sankhya
print(docs[1])     # doosri data row
```

Document aisa dikhta hai:

```python
Document(
    page_content="column1: value1\ncolumn2: value2",
    metadata={"source": "Social_Network_Ads.csv", "row": 1}
)
```

### Customization

```python
loader = CSVLoader(
    file_path="data.csv",
    csv_args={
        "delimiter": ";",
        "quotechar": '"',
    },
    source_column="id",            # is column ki value 'source' banegi
    metadata_columns=["category"]  # ye column metadata mein jayega
)
```

`csv_args` mein `fieldnames` tabhi dein jab file mein header row **na** ho, warna header bhi data row ban jayega.

**Kab dhyan rakhein:** total, average jaise sawaalon ke liye RAG achha nahi hai, kyunki retriever sirf kuch rows laata hai. Uske liye pandas ya SQL use karein.

---

## 8. DirectoryLoader

Ek folder ki multiple files ek saath load karta hai.

```python
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="books",
    glob="*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True      # tqdm install hona chahiye
)

for doc in loader.lazy_load():
    print(doc.metadata)
```

### Glob patterns

| Pattern | Kya load hoga |
|---|---|
| `*.pdf` | Sirf root folder ki PDFs |
| `**/*.txt` | Saare subfolders ki text files |
| `data/*.csv` | `data/` folder ki CSV files |
| `**/*` | Sab kuch |

`**` ka matlab hai subfolders mein recursive search.

- `loader_cls` na dein to default `UnstructuredFileLoader` use hota hai (`unstructured` package chahiye).
- Ek `DirectoryLoader` mein ek hi `loader_cls` hota hai. Mixed file types ke liye har type ka alag loader banayein.

---

## 9. `load()` vs `lazy_load()`

| Point | `load()` | `lazy_load()` |
|---|---|---|
| Strategy | Eager: sab ek saath | Lazy: ek-ek karke |
| Return | `list[Document]` | `Iterator[Document]` |
| Memory | Zyada | Kam |
| Pehla document | Sab load hone ke baad | Jaldi |
| Random access (`docs[5]`) | Haan | Nahi |
| Best for | Chhota data, prototyping | Bada data, streaming pipeline |

```python
# Eager
docs = loader.load()
print(len(docs))

# Lazy
for doc in loader.lazy_load():
    process(doc)    # aapka apna function
```

**Dhyan dein**
- `list(loader.lazy_load())` likhte hi lazy ka memory fayda khatam ho jata hai.
- Fayda tabhi hai jab loader sach mein data tukdon mein padhta ho. Ek akeli badi text file `TextLoader` se phir bhi poori memory mein aati hai.

---

## 10. Custom Loader

Jab data kisi special format mein ho, to `BaseLoader` inherit karke `lazy_load()` likhein. `load()` apne aap mil jata hai.

```python
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

class LineLoader(BaseLoader):
    def __init__(self, path: str):
        self.path = path

    def lazy_load(self):
        with open(self.path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield Document(
                    page_content=line.strip(),
                    metadata={"source": self.path, "line": i},
                )
```

---

## 11. Best practices aur common problems

**Best practices**
- Data type ke hisaab se loader chunein.
- Metadata preserve karein.
- Noisy data ko clean karein.
- Scale karne se pehle sample files par test karein.
- `DirectoryLoader` mein specific glob pattern use karein.

| Problem | Solution |
|---|---|
| `UnicodeDecodeError` | `encoding="utf-8"` dein, ya `autodetect_encoding=True` (TextLoader, CSVLoader) |
| PDF se khali text | Scanned PDF hai, OCR use karein |
| Memory full | `lazy_load()` use karein |
| Folder mein ek kharab file se crash | `DirectoryLoader(..., silent_errors=True)`, aur logs check karein |
| Web page khali aaya | JavaScript page hai, browser based loader use karein |

---

## 12. Interview revision

**Q. Document Loader kyun chahiye?**
Alag sources ke data ko ek common `Document` format mein laane ke liye.

**Q. Document object mein kya hota hai?**
`page_content` aur `metadata`.

**Q. PyPDFLoader kitne Documents banata hai?**
By default har page ka ek.

**Q. CSVLoader kitne Documents banata hai?**
By default har row ka ek.

**Q. `load()` aur `lazy_load()` mein farak?**
`load()` poori list deta hai, `lazy_load()` ek-ek Document deta hai.

**Q. Loader aur Text Splitter mein farak?**
Loader data **laata** hai, Splitter use **chhote chunks** mein todta hai.

---

## References
- Code: https://github.com/campusx-official/langchain-document-loaders
- Docs: https://docs.langchain.com/oss/python/integrations/document_loaders
