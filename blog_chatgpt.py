import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

# Outline template
outline_Template = PromptTemplate(
    input_variables=["topic"],
    template="""
    You are a professional blogger.
    Create an outline for a blog post on the following topic: {topic}
    The outline should include:
    - Introduction
    - 3 main points with subpoints
    - Conclusion
    """
)

# Paragraph template
paragraph_Template = PromptTemplate(
    input_variables=["outline"],
    template="""
    You are a professional blogger.
    Write an engaging introduction paragraph based on the following
    outline: {outline}
    The introduction should hook the reader and provide a brief
    overview of the topic.
    """
)

st.title("✍️ Interview Coach")

# Input box
topic = st.text_input("Enter your topic")

# Define chains
first_chain = outline_Template | llm | StrOutputParser()
second_chain = paragraph_Template | llm | StrOutputParser()

if topic:
    st.write("⏳ Sending question to model...")
    try:
        # Step 1: Generate outline
        outline = first_chain.invoke({"topic": topic})
        st.subheader("Generated Outline:")
        st.write(outline)

        # Step 2: Generate intro paragraph
        intro_paragraph = second_chain.invoke({"outline": outline})
        st.subheader("Introduction Paragraph:")
        st.write(intro_paragraph)

    except Exception as e:
        st.error(f"Error: {e}")
