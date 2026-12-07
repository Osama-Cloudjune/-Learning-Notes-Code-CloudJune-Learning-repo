# Tokenization in Natural Language Processing (NLP)

## 1. What Is Tokenization?

**Tokenization** is the process of breaking text into smaller units
called **tokens** so that a computer can process and analyze language
more effectively.

A token can be a: - Word - Character - Subword - Sentence - Fixed-size
sequence of words or characters (an n-gram)

Tokenization converts unstructured text into a sequence of manageable
units. It is a fundamental preprocessing step in many Natural Language
Processing (NLP) tasks.

### Why Is Tokenization Important?

-   It makes text easier for NLP systems and machine-learning models to
    process.
-   It converts raw text into a structured sequence of units.
-   It helps models identify and work with words, characters, and
    meaningful subword units.
-   It is used in tasks such as text classification, machine
    translation, information retrieval, and search.

## 2. A Simple Example

Consider this sentence:

> Chatbots are helpful.

### Word-level tokenization

``` python
["Chatbots", "are", "helpful"]
```

The sentence is divided into three word tokens.

### Character-level tokenization

``` python
["C", "h", "a", "t", "b", "o", "t", "s", " ", "a", "r", "e", " ", "h", "e", "l", "p", "f", "u", "l"]
```

Each character, including spaces, becomes a separate token.

The choice of tokenization method depends on the language, the task, and
the model being used.

## 3. Types of Tokenization in NLP

The following are five common types of tokenization.

### 3.1 Word Tokenization

**Word tokenization** divides a sentence or paragraph into individual
words. It is a common approach for languages such as English, where
spaces generally separate words.

Example:

``` text
Input:  Tokenization is important in NLP.
Output: ["Tokenization", "is", "important", "in", "NLP", "."]
```

Notice that punctuation may also be returned as a separate token.

**Where it is useful:** - Basic text processing - Text classification -
Keyword extraction - Information retrieval

### 3.2 Character Tokenization

**Character tokenization** splits text into individual characters.
Depending on the tokenizer, spaces and punctuation may also be treated
as tokens.

Example:

``` text
Input:  cat
Output: ["c", "a", "t"]
```

It can be useful for: - Spelling correction - Character-level language
modelling - Working with words that are unfamiliar or not present in a
vocabulary

A disadvantage is that a sentence can produce a very long sequence of
character tokens.

### 3.3 Subword Tokenization

**Subword tokenization** divides words into smaller meaningful or
frequently occurring units. These units are larger than individual
characters but may be smaller than complete words.

For example, a tokenizer might split an unfamiliar word into familiar
pieces:

``` text
unhappiness → un + happy + ness
```

This is an illustrative split; the exact pieces depend on the tokenizer
and its learned vocabulary.

**Why it is useful:** - It can represent rare and previously unseen
words using smaller units. - It reduces the need to store every complete
word in the vocabulary. - It is widely used by modern transformer-based
language models.

Common subword approaches include Byte-Pair Encoding (BPE), WordPiece,
and Unigram.

### 3.4 Sentence Tokenization

**Sentence tokenization** divides a paragraph or larger text into
separate sentences.

Example:

``` text
Input:
NLP is an important field. Tokenization is one of its basic steps.

Output:
[
    "NLP is an important field.",
    "Tokenization is one of its basic steps."
]
```

It is useful when an application needs to process or analyze one
sentence at a time.

### 3.5 N-gram Tokenization

An **n-gram** is a continuous sequence of `n` items. In common NLP
examples, the items are words.

For the sentence:

``` text
I love natural language processing
```

-   **Unigrams (n = 1):**
    `["I", "love", "natural", "language", "processing"]`
-   **Bigrams (n = 2):**
    `["I love", "love natural", "natural language", "language processing"]`
-   **Trigrams (n = 3):**
    `["I love natural", "love natural language", "natural language processing"]`

N-grams preserve some local word-order information and can be used in
text classification, language modelling, and text analysis.

## 4. Popular Approaches to Tokenization

The supplied overview highlights five approaches. These describe ways
tokenizers can be designed or implemented; they are related to, but not
exactly the same as, the five token types explained above.

### 4.1 Whitespace Tokenization

Whitespace tokenization splits text wherever whitespace occurs, such as
spaces, tabs, or newlines.

Example:

``` python
text = "Tokenization is important in NLP."
tokens = text.split()

print(tokens)
# ['Tokenization', 'is', 'important', 'in', 'NLP.']
```

**Key point:** Basic whitespace splitting usually keeps punctuation
attached to a word. For example, `NLP.` remains one token.

### 4.2 Rule-based Tokenization

Rule-based tokenization uses predefined rules and language-specific
patterns to identify token boundaries.

Rules can define how to handle: - Punctuation - Abbreviations -
Numbers - Dates - Email addresses - URLs - Contractions

For example, a tokenizer may be designed to treat `don't` as one token
or split it into `do` and `n't`, depending on its rules.

### 4.3 Statistical Tokenization

Statistical tokenization uses statistical patterns learned from text
data to determine likely token boundaries.

It can be useful for languages where word boundaries are not clearly
marked by spaces. The tokenizer relies on patterns in its training data
rather than only on manually written rules.

### 4.4 Byte-Pair Encoding (BPE)

**Byte-Pair Encoding (BPE)** is a subword tokenization method. In a
simplified description, it starts with small units and repeatedly merges
frequently occurring adjacent pairs to build a vocabulary of larger
units.

This allows common words or word parts to be represented efficiently
while rare words can be represented as combinations of smaller units.

BPE is widely used in modern NLP systems, including many
transformer-based language models.

### 4.5 Transformer-based Tokenization

Transformer-based language models use a tokenizer to convert input text
into token IDs that the model can process.

The tokenizer is associated with the model's vocabulary and tokenization
method. Depending on the model, it may use approaches such as WordPiece,
BPE, or another subword method.

**Important:** The transformer itself does not simply split text by
understanding its context. Tokenization normally happens before the
token IDs are passed into the model.

## 5. Tools and Libraries for Tokenization

### 5.1 NLTK (Natural Language Toolkit)

NLTK is a Python library that provides tools for working with human
language, including word and sentence tokenization. It is useful for
learning and for a range of linguistic tasks.

**Word-tokenization example:**

``` python
import nltk
from nltk.tokenize import word_tokenize

# Run once if the required tokenizer data is not already installed:
# nltk.download("punkt")
# In some newer NLTK versions, you may also need:
# nltk.download("punkt_tab")

text = "Tokenization is important in NLP."
tokens = word_tokenize(text)

print(tokens)
```

Expected output:

``` text
['Tokenization', 'is', 'important', 'in', 'NLP', '.']
```

### 5.2 spaCy

spaCy is a modern Python NLP library known for efficient processing and
support for multiple languages. It is often used in practical and
large-scale NLP applications.

**Example:**

``` python
import spacy

# Install the English model separately:
# python -m spacy download en_core_web_sm

nlp = spacy.load("en_core_web_sm")
doc = nlp("Tokenization is important in NLP.")

tokens = [token.text for token in doc]
print(tokens)
```

Expected output:

``` text
['Tokenization', 'is', 'important', 'in', 'NLP', '.']
```

### 5.3 BERT Tokenizer

BERT uses WordPiece subword tokenization. The Hugging Face Transformers
library provides a convenient way to load the tokenizer associated with
a pretrained BERT model.

**Example:**

``` python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Tokenization is important in NLP."
tokens = tokenizer.tokenize(text)

print(tokens)
```

The exact tokens are determined by the model's vocabulary and tokenizer
configuration.

### 5.4 Byte-Pair Encoding (BPE)

BPE builds a subword vocabulary by repeatedly merging frequent pairs. It
is used by a number of NLP tokenizers.

The `tokenizers` library from Hugging Face provides implementations of
tokenization algorithms, including BPE.

### 5.5 SentencePiece

SentencePiece is an unsupervised text tokenizer and detokenizer. It can
train subword tokenization models directly from raw sentences and is
useful for multilingual and neural text-generation systems.

It supports algorithms such as Unigram and BPE.

## 6. Implementation: Quick Comparison

The following examples show how the same sentence can be split in
different ways.

``` python
text = "Tokenization is important in NLP."

# Whitespace tokenization
print(text.split())

# Character tokenization
print(list(text))
```

For library-based word tokenization, use NLTK or spaCy as shown above.
For transformer models, use the tokenizer supplied with the relevant
pretrained model.

## 7. Use Cases of Tokenization

### 7.1 Information Retrieval

Tokenization helps convert documents into searchable units. Search
systems can use these units to build indexes and retrieve relevant
documents.

### 7.2 Search Engines

Search engines tokenize user queries and indexed content so that they
can compare terms and find potentially relevant results.

### 7.3 Machine Translation

Machine translation systems tokenize source text into units that can be
processed by a model. The model then generates output tokens in the
target language, which are converted back into text.

### 7.4 Speech Recognition

Speech-recognition systems convert audio into text. NLP components can
then tokenize that text to help interpret commands and process the
recognized language.

## 8. Challenges in Tokenization

### 8.1 Ambiguity

Human language can have multiple meanings. For example:

> I saw her duck.

This sentence can mean that someone saw a duck belonging to her, or that
someone saw her lower her head or body. Tokenization alone cannot
resolve this semantic ambiguity, but it prepares the text for later
language processing.

### 8.2 Languages Without Clear Word Boundaries

Languages such as Chinese and Japanese do not generally use spaces
between every word in the same way English does. Identifying word
boundaries can therefore require language-specific tokenization methods.

### 8.3 Special Characters

Email addresses, URLs, punctuation, and other special characters can be
split in different ways.

Example:

``` text
john.doe@email.com
```

A tokenizer may preserve the entire email address as one token or split
it into smaller parts, depending on its rules and purpose.

### 8.4 Out-of-Vocabulary (OOV) Words

An out-of-vocabulary word is a word that is not present in a tokenizer's
vocabulary. This can be a problem for word-level tokenizers.

Subword tokenization helps reduce this issue by representing unfamiliar
words as combinations of known subword units.

### 8.5 Compound Words

Compound words combine two or more words or word parts. A tokenizer may
split them incorrectly for a particular task, potentially affecting
meaning.

### 8.6 Multi-word Expressions

Some phrases have a meaning that is not fully captured by treating each
word independently.

Examples: - New York - Ice cream

A system may need to preserve or recognize these expressions as
meaningful units.

### 8.7 Domain-specific Terms

General-purpose tokenizers may not handle specialized terms from fields
such as medicine, law, finance, or engineering particularly well.
Domain-specific vocabulary and tokenizer choices may be needed.

## 9. Quick Revision: Types vs. Approaches

  Types of tokenization   Main idea
  ----------------------- ---------------------------------------
  Word                    Split text into words
  Character               Split text into individual characters
  Subword                 Split words into smaller units
  Sentence                Split text into sentences
  N-gram                  Create continuous groups of `n` items

  -----------------------------------------------------------------------
  Popular approaches                  Main idea
  ----------------------------------- -----------------------------------
  Whitespace                          Split at whitespace characters

  Rule-based                          Apply predefined tokenization rules

  Statistical                         Use learned statistical patterns

  Byte-Pair Encoding                  Merge frequent adjacent units to
                                      form subwords

  Transformer-based                   Use a model-associated tokenizer to
                                      produce model input tokens/IDs
  -----------------------------------------------------------------------

## 10. Key Takeaways

1.  Tokenization is a core preprocessing step in NLP.
2.  A token may be a word, character, subword, sentence, or n-gram.
3.  Word tokenization is simple and useful, but it can struggle with
    rare or unseen words.
4.  Character tokenization can represent any text at the character
    level, but often creates long sequences.
5.  Subword methods such as BPE help represent rare words using smaller
    units.
6.  NLTK and spaCy provide practical tokenization tools; Hugging Face
    tokenizers are commonly used with pretrained transformer models.
7.  The best tokenizer depends on the language, dataset, task, and
    model.

------------------------------------------------------------------------

## 11. Practice Questions

1.  What is tokenization, and why is it important in NLP?
2.  What is the difference between word tokenization and character
    tokenization?
3.  How does subword tokenization help with out-of-vocabulary words?
4.  What are unigrams, bigrams, and trigrams?
5.  How does whitespace tokenization differ from rule-based
    tokenization?
6.  What is Byte-Pair Encoding (BPE)?
7.  Name two Python libraries that can perform word tokenization.
8.  Why can tokenizing Chinese or Japanese be more complex than
    tokenizing English?
9.  What problems can occur when tokenizing email addresses or
    multi-word expressions?
10. Which tokenizer would you use with a pretrained BERT model?

## 12. Suggested Learning Order

1.  Understand the definition and purpose of tokenization.
2.  Practise word and character tokenization with simple Python code.
3.  Learn sentence tokenization and n-grams.
4.  Compare whitespace and rule-based approaches.
5.  Understand statistical tokenization and subword methods.
6.  Study BPE, WordPiece, and SentencePiece.
7.  Practise with NLTK, spaCy, and Hugging Face tokenizers.
8.  Explore how tokenizers prepare text for transformer models.
