# Text Splitting: Theory

## 1. Text Splitting kya hai?
Bade documents ko chhote **chunks** mein todna. RAG pipeline mein ye Document Loading ke baad aata hai:

`Load → **Split** → Embed → Store → Retrieve → Generate`

## 2. Kyun zaroori hai?
- **Model limits:** embedding model aur LLM ek baar mein limited tokens hi lete hain.
- **Better embeddings:** bahut bade chunk mein kai topics mix ho jaate hain, to meaning dhundhla ho jata hai.
- **Precise retrieval:** query se sirf relevant hissa match hota hai.
- **Kam cost:** LLM ko kam faltu text jata hai.

## 3. Important terms
| Term | Matlab |
|---|---|
| `chunk_size` | Chunk ki target maximum length (default measure: characters) |
| `chunk_overlap` | Do padosi chunks ke beech common text, taaki context na toote |
| `length_function` | Length kaise napni hai (characters ya tokens) |

Starting point: `chunk_size=1000`, `chunk_overlap=100-200`. Ye rule nahi hai, apne data par test karein.

- Chunk **bahut chhota:** context adhoora.
- Chunk **bahut bada:** noise zyada, retrieval kamzor.
- Overlap **zyada:** duplicate data aur extra cost.

## 4. Splitting ke types

### a) Length based (`CharacterTextSplitter`, `TokenTextSplitter`)
Fixed size par todta hai. `CharacterTextSplitter` ek hi separator (default `"\n\n"`) par todta hai, isliye bada paragraph `chunk_size` se bada reh sakta hai.

### b) Recursive (`RecursiveCharacterTextSplitter`)
Separators ko order mein try karta hai: `"\n\n"` → `"\n"` → `" "` → `""`. Pehle paragraph bachata hai, phir line, phir word. General text ke liye **sabse common choice**.

### c) Document structure based
Markdown headings ya code ke class/function boundaries ka use karta hai.

### d) Semantic (`SemanticChunker`)
Sentences ke embeddings compare karta hai. Jahan meaning achanak badalta hai, wahan split. Mehenga aur slow hai, aur experimental package mein hai.

## 5. Kaunsa kab?
| Data | Splitter |
|---|---|
| Normal text, PDF | Recursive |
| Token limit strict ho | Token based |
| Markdown docs | Markdown header + Recursive |
| Source code | Language-aware Recursive |
| Topics bina structure ke mixed | Semantic |

## 6. Interview revision
- **`split_text` vs `split_documents`:** pehla string leta hai aur strings deta hai. Doosra `Document` leta hai aur metadata bachakar `Document` deta hai.
- **Overlap kyun?** Boundary par kata hua context bachane ke liye.
- **Recursive behtar kyun?** Natural boundaries todne se bachta hai.
