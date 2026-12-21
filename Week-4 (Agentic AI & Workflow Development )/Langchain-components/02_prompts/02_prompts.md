# 2. Prompts

## What is it?
A prompt is the input that guides the model. A good one usually has an **instruction**, **context**, the **user input** and an **output format**.

## Static vs dynamic
A static prompt is fixed text. A dynamic prompt is a template filled at run time, which is reusable and validates that variables are provided.

## PromptTemplate
```python
from langchain_core.prompts import PromptTemplate
t = PromptTemplate.from_template("Explain {topic} to a {age}-year-old.")
print(t.invoke({"topic": "gravity", "age": 10}).to_string())
```

## ChatPromptTemplate
```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
chat = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
value = chat.invoke({"role": "tutor", "history": [], "question": "What is RAG?"})
```
`MessagesPlaceholder` reserves a place for a list of earlier messages.

## Few-shot prompting
Show examples so the model copies the pattern.
```python
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
examples = [
    {"text": "I loved it", "label": "positive"},
    {"text": "Waste of money", "label": "negative"},
]
few = FewShotPromptTemplate(
    examples=examples,
    example_prompt=PromptTemplate.from_template("Text: {text}\nLabel: {label}"),
    prefix="Classify the sentiment.",
    suffix="Text: {input}\nLabel:",
    input_variables=["input"],
)
print(few.invoke({"input": "Pretty good"}).to_string())
```

## Structured output
To get data your code can use, define a schema.
```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class Review(BaseModel):
    summary: str = Field(description="One-line summary")
    rating: int = Field(ge=1, le=5)

model = ChatOpenAI(model="gpt-4.1-mini")   # needs OPENAI_API_KEY
result = model.with_structured_output(Review).invoke("Great phone, weak battery.")
print(result.rating)
```

## Output parsers
`StrOutputParser` extracts plain text. `JsonOutputParser` and `PydanticOutputParser` add format instructions and parse the reply. Prefer `with_structured_output` when the model supports it.

## Good practice
- Be specific about task and format.
- Separate instructions from data, for example with tags.
- Say what to do when information is missing.
- Test on varied inputs and keep prompt versions.
- Treat user text and documents as untrusted: they may contain **prompt injection**.

## Interview questions
1. **Why templates instead of f-strings?** Reuse, variable checks and composition with chains.
2. **Zero-shot vs few-shot?** Without examples vs with examples.
