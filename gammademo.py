import os
import streamlit as st
from langchain_ollama import ChatOllama

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

st.title("Ask Anything")

# Input box
question = st.text_input("Enter your question")

if question:
    st.write("⏳ Sending question to model...")
    try:
        response = llm.invoke(question)
        st.subheader("Response:")
        st.write(response.content)
    except Exception as e:
        st.error(f"Error: {e}")


