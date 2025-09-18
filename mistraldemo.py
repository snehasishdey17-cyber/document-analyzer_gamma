import os
from langchain_ollama import ChatOllama

llm = ChatOllama(model="mistral") 


question=input("enter your question")
response=llm.invoke(question)
print(response.content)


