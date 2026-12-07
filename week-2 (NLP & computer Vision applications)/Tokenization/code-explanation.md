# Tokenization in NLP --- Code Explanation

This document explains the Python code examples used in `theory.md`. It
covers what each line does, how to install the required libraries,
expected outputs, and common issues.

------------------------------------------------------------------------

## 1. Basic Python Tokenization

Python strings provide simple built-in methods for tokenization. No
external NLP library is required for these examples.

### 1.1 Whitespace Tokenization with `split()`

**Code**

``` python
text = "Tokenization is important in NLP."

tokens = text.split()

print(tokens)
```

**Line-by-line explanation**

1.  `text = "Tokenization is important in NLP."`
    -   Creates a string variable named `text`.
    -   The variable stores the sentence that we want to tokenize.
2.  `tokens = text.split()`
    -   Calls Python's built-in string method `split()`.
    -   With no argument, `split()` separates the string wherever it
        finds one or more whitespace characters, such as spaces, tabs,
        or newlines.
    -   The resulting words are stored in a Python list.
    -   Punctuation is not automatically separated. Therefore, `NLP.`
        remains together as one token.
3.  `print(tokens)`
    -   Displays the list of tokens.

**Output**

``` text
['Tokenization', 'is', 'important', 'in', 'NLP.']
```

**Important:** `split()` is whitespace tokenization, not a complete
linguistic tokenizer. It does not apply language-aware rules for
punctuation, abbreviations, or contractions.

### 1.2 Character Tokenization with `list()`

**Code**

``` python
text = "cat"

tokens = list(text)

print(tokens)
```

**Explanation**

-   `text` stores the word `"cat"`.
-   `list(text)` converts the string into a list containing its
    individual characters.
-   `print(tokens)` displays the character list.

**Output**

``` text
['c', 'a', 't']
```

For a sentence, spaces and punctuation also appear as individual
elements:

``` python
text = "Hi!"
print(list(text))
```

Output:

``` text
['H', 'i', '!']
```

------------------------------------------------------------------------

## 2. Word Tokenization Using NLTK

### 2.1 What is NLTK?

**NLTK (Natural Language Toolkit)** is a Python library for working with
human language. It includes tokenizers and tools for other NLP tasks.

### 2.2 Installation

Run this command in your terminal:

``` bash
pip install nltk
```

### 2.3 Complete Code

``` python
import nltk
from nltk.tokenize import word_tokenize

# Download tokenizer data if it is not already available
nltk.download("punkt")
nltk.download("punkt_tab")

text = "Tokenization is important in NLP."

tokens = word_tokenize(text)

print(tokens)
```

### 2.4 Line-by-line Explanation

**Line 1**

``` python
import nltk
```

-   Imports the NLTK library.
-   It gives the program access to NLTK's language-processing tools and
    download utilities.

**Line 2**

``` python
from nltk.tokenize import word_tokenize
```

-   Imports the `word_tokenize()` function from NLTK's tokenization
    module.
-   This function divides text into word-level tokens and normally
    separates punctuation into its own token.

**Lines 3--4**

``` python
nltk.download("punkt")
nltk.download("punkt_tab")
```

-   Download tokenizer resources used by NLTK.
-   These resources are data files, not Python libraries.
-   Depending on the installed NLTK version and environment, one or both
    may be needed.
-   They usually need to be downloaded only once for a given Python
    environment.

**Line 5**

``` python
text = "Tokenization is important in NLP."
```

-   Stores the input sentence in a string variable.

**Line 6**

``` python
tokens = word_tokenize(text)
```

-   Passes the sentence to NLTK's word tokenizer.
-   The tokenizer identifies word boundaries and separates the final
    full stop.
-   The returned list is assigned to `tokens`.

**Line 7**

``` python
print(tokens)
```

-   Prints the token list.

**Expected Output**

``` text
['Tokenization', 'is', 'important', 'in', 'NLP', '.']
```

### 2.5 Why Does NLTK Separate the Full Stop?

The basic `split()` method separates only at whitespace, so it returns
`NLP.` as one item.

NLTK's word tokenizer uses tokenization rules and language data. It can
identify the full stop as a separate punctuation token:

``` text
split():        ['NLP.']
word_tokenize:  ['NLP', '.']
```

### 2.6 Common NLTK Error

You may see a `LookupError` if the required tokenizer data is missing.

Try:

``` python
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")
```

Then run the tokenizer code again. If the error continues, check that
the downloads are being installed for the same Python environment that
runs your script.

------------------------------------------------------------------------

## 3. Word Tokenization Using spaCy

### 3.1 What is spaCy?

**spaCy** is a modern Python NLP library designed for efficient language
processing. It provides tokenization and other NLP features such as
part-of-speech tagging, named entity recognition, and dependency
parsing.

### 3.2 Installation

Install spaCy:

``` bash
pip install spacy
```

Download its small English language model:

``` bash
python -m spacy download en_core_web_sm
```

The language model is separate from the spaCy Python package.

### 3.3 Complete Code

``` python
import spacy

# Load the English language model
nlp = spacy.load("en_core_web_sm")

text = "Tokenization is important in NLP."

# Process the input text
doc = nlp(text)

# Extract each token's text
tokens = [token.text for token in doc]

print(tokens)
```

### 3.4 Line-by-line Explanation

**Line 1**

``` python
import spacy
```

-   Imports the spaCy library.

**Line 2**

``` python
nlp = spacy.load("en_core_web_sm")
```

-   Loads the small English language model.
-   `en_core_web_sm` is a pretrained English pipeline.
-   The loaded pipeline is stored in the variable `nlp`.
-   The pipeline contains the tokenizer and other language-processing
    components.

**Line 3**

``` python
text = "Tokenization is important in NLP."
```

-   Stores the input sentence.

**Line 4**

``` python
doc = nlp(text)
```

-   Sends the sentence through the spaCy pipeline.
-   spaCy creates a `Doc` object containing the processed text and its
    tokens.
-   The result is stored in `doc`.

**Line 5**

``` python
tokens = [token.text for token in doc]
```

-   Uses a Python list comprehension to loop through the tokens in
    `doc`.
-   `token` represents one token at a time.
-   `token.text` retrieves the exact text of that token.
-   The extracted token strings are collected into a list.

**Line 6**

``` python
print(tokens)
```

-   Displays the resulting token list.

**Expected Output**

``` text
['Tokenization', 'is', 'important', 'in', 'NLP', '.']
```

### 3.5 Understanding the `Doc` and `Token` Objects

In spaCy:

-   **`Doc`** represents the processed document.
-   **`Token`** represents one individual token in that document.
-   **`token.text`** gives the token's original text.

For example:

``` python
for token in doc:
    print(token.text)
```

Output:

``` text
Tokenization
is
important
in
NLP
.
```

### 3.6 Common spaCy Error

If you see an error saying that `en_core_web_sm` cannot be found,
install the language model:

``` bash
python -m spacy download en_core_web_sm
```

Make sure you run this command in the same virtual environment used to
execute your Python file.

------------------------------------------------------------------------

## 4. Subword Tokenization Using a BERT Tokenizer

### 4.1 What is BERT?

**BERT (Bidirectional Encoder Representations from Transformers)** is a
pretrained transformer language model. The standard BERT tokenizer uses
the **WordPiece** subword tokenization method.

A WordPiece tokenizer can divide a word into smaller vocabulary units.
In the common uncased BERT vocabulary, continuation pieces are often
shown with the `##` prefix.

### 4.2 Installation

``` bash
pip install transformers
```

The tokenizer may also download its vocabulary and configuration files
the first time it loads a pretrained model. An internet connection may
be required for this first download unless the model files are already
available locally.

### 4.3 Complete Code

``` python
from transformers import AutoTokenizer

# Load the tokenizer associated with pretrained BERT
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Tokenization is important in NLP."

# Split the text into model vocabulary tokens
tokens = tokenizer.tokenize(text)

print(tokens)
```

### 4.4 Line-by-line Explanation

**Line 1**

``` python
from transformers import AutoTokenizer
```

-   Imports Hugging Face's `AutoTokenizer` class.
-   It automatically loads the appropriate tokenizer configuration for a
    selected pretrained model.

**Line 2**

``` python
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
```

-   Loads the tokenizer associated with the `bert-base-uncased` model.
-   `bert-base-uncased` is a BERT model whose text processing is
    case-insensitive.
-   The tokenizer uses the model's vocabulary and configuration.
-   The loaded tokenizer is stored in `tokenizer`.

**Line 3**

``` python
text = "Tokenization is important in NLP."
```

-   Stores the input sentence.

**Line 4**

``` python
tokens = tokenizer.tokenize(text)
```

-   Tokenizes the sentence using BERT's WordPiece tokenizer.
-   Common words may remain as complete tokens.
-   A word not represented as a single vocabulary item may be split into
    subword pieces.
-   The result is a list of token strings.

**Line 5**

``` python
print(tokens)
```

-   Displays the token strings.

**Important:** The exact output depends on the tokenizer vocabulary. Do
not assume that every word will be split into subwords.

### 4.5 Tokens vs. Token IDs

A language model does not normally receive readable token strings
directly. Each token is mapped to an integer ID from the model's
vocabulary.

``` python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Tokenization is important in NLP."

tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("Tokens:", tokens)
print("Token IDs:", token_ids)
```

-   `tokenizer.tokenize(text)` returns token strings.
-   `convert_tokens_to_ids(tokens)` maps those strings to vocabulary
    IDs.
-   These IDs are numerical representations used by the model.

For a more complete model-ready input, use:

``` python
encoded = tokenizer(text)

print(encoded)
```

This returns model input information such as `input_ids` and
`attention_mask` (and other fields depending on the tokenizer
configuration).

**Conceptual flow:**

``` text
Raw text
   |
   v
Tokenizer
   |
   v
Tokens
   |
   v
Token IDs
   |
   v
Transformer model
```

------------------------------------------------------------------------

## 5. Byte-Pair Encoding (BPE) --- Concept and Basic Workflow

BPE is a subword tokenization algorithm. It builds a vocabulary by
repeatedly merging frequently occurring adjacent units.

### 5.1 Simplified Example

Imagine a training corpus contains these words:

``` text
low
lower
lowest
```

A simplified BPE learning process begins with smaller units and
identifies frequent adjacent pairs. It then merges selected pairs to
create larger units.

For example, a sequence of characters may gradually become a larger unit
such as `low`.

This is only an illustration of the merging idea. A real BPE tokenizer
learns merge operations from a training corpus and applies its learned
vocabulary and merges when tokenizing text.

### 5.2 Important Points

-   BPE is a subword tokenization method.
-   It learns merge operations from text data.
-   Frequent sequences can become single vocabulary units.
-   Less common words can be represented using smaller units.
-   BPE is used by several modern NLP tokenizers.

### 5.3 BPE with Hugging Face Tokenizers

The `tokenizers` library provides a BPE implementation. A BPE tokenizer
generally needs to be trained or loaded with its vocabulary and merge
configuration before it can be used.

Install the library:

``` bash
pip install tokenizers
```

BPE is an algorithm, not a single universal pretrained tokenizer. The
learned vocabulary and merge rules determine its output.

------------------------------------------------------------------------

## 6. SentencePiece --- What It Does

SentencePiece is a text tokenizer and detokenizer that can train subword
models directly from raw sentences. It supports algorithms such as
Unigram and BPE.

Install it with:

``` bash
pip install sentencepiece
```

SentencePiece is commonly used in multilingual and neural
text-processing systems.

**Important:** Installing SentencePiece alone does not automatically
provide a trained tokenizer. You need a trained model file or a
pretrained model that uses SentencePiece.

------------------------------------------------------------------------

## 7. Understanding Python Concepts Used in the Examples

### 7.1 Variables

A variable stores a value so that it can be reused.

``` python
text = "Hello NLP"
```

Here, `text` stores a string.

### 7.2 Strings

A string is a sequence of characters enclosed in quotes.

``` python
text = "Tokenization"
```

### 7.3 Lists

A list stores multiple values in an ordered collection.

``` python
tokens = ["Tokenization", "is", "useful"]
```

### 7.4 Functions

A function performs a specific operation. In the examples, `print()`,
`word_tokenize()`, and `tokenizer.tokenize()` are functions or callable
methods.

``` python
print("Hello")
```

### 7.5 List Comprehension

A list comprehension creates a list by iterating over an iterable.

``` python
tokens = [token.text for token in doc]
```

This is a compact form of:

``` python
tokens = []

for token in doc:
    tokens.append(token.text)
```

Both versions collect each spaCy token's text into a list.

------------------------------------------------------------------------

## 8. Complete Comparison of the Code Examples

Input sentence:

``` text
Tokenization is important in NLP.
```

  ----------------------------------------------------------------------------
  Method                  Python expression            Main behaviour
  ----------------------- ---------------------------- -----------------------
  Whitespace              `text.split()`               Splits at whitespace;
                                                       punctuation can remain
                                                       attached

  Character               `list(text)`                 Produces one element
                                                       per character

  NLTK                    `word_tokenize(text)`        Uses NLTK
                                                       word-tokenization rules
                                                       and data

  spaCy                   `nlp(text)`                  Produces a `Doc`
                                                       containing tokens

  BERT                    `tokenizer.tokenize(text)`   Uses the selected
                                                       model's WordPiece
                                                       vocabulary
  ----------------------------------------------------------------------------

The outputs are not guaranteed to be identical because the methods use
different tokenization rules and vocabularies.

------------------------------------------------------------------------

## 9. Which Method Should You Use?

-   **For learning Python basics:** Start with `split()` and `list()`.
-   **For basic NLP experiments:** Use NLTK.
-   **For practical NLP pipelines:** Use spaCy.
-   **For pretrained transformer models:** Use the tokenizer provided by
    the exact model, such as BERT's tokenizer.
-   **For custom subword tokenization:** Explore BPE or SentencePiece.

Always use the tokenizer that matches a pretrained model when preparing
inputs for that model. A different tokenizer can produce incompatible
token IDs.

------------------------------------------------------------------------

## 10. Practice Tasks

Try these tasks yourself before checking the examples again.

1.  Split `"I am learning NLP"` into word tokens using `split()`.
2.  Convert `"NLP"` into character tokens using `list()`.
3.  Tokenize `"Machine learning is interesting."` using NLTK.
4.  Process `"Deep learning is powerful."` using spaCy.
5.  Load `bert-base-uncased` and print the tokens for
    `"I am learning tokenization."`.
6.  Print both token strings and token IDs for a sentence using BERT.
7.  Compare the output of `split()` and NLTK for `"Hello, world!"`.
8.  Explain why a subword tokenizer is useful for rare words.

## 11. Quick Revision

-   `split()` performs simple whitespace-based splitting.
-   `list()` converts a string into individual characters.
-   NLTK's `word_tokenize()` performs word-level tokenization using NLTK
    resources.
-   spaCy processes text into a `Doc` containing `Token` objects.
-   BERT's standard tokenizer uses WordPiece.
-   Token strings are mapped to token IDs before being passed to a
    transformer model.
-   BPE builds subword vocabularies by merging frequent adjacent units.
-   SentencePiece can train subword tokenizers directly from raw text.

**Remember:** Tokenization is the step that converts text into units a
model's processing pipeline can work with. The tokenizer must match the
model when using pretrained language models.
