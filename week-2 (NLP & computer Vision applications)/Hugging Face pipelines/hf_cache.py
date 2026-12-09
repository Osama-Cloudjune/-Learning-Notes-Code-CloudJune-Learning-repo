from transformers import pipeline 

pipe = pipeline("text-generation", models="openai-community/gpt2")
