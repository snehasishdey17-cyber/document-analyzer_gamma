
import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

outline_Template=PromptTemplate(input_variables=["topic"],

template=                   """ You are a professional blogger.
                                Create an outline for a blog post on the following topic: {topic}
                                The outline should include:
                                - Introduction
                                - 3 main points with subpoints
                                - Conclusion


"""
)

paragraph_Template=PromptTemplate(input_variables=["outline"],

template=                   """ You are a professional blogger.
Write an engaging introduction paragraph based on the following
outline:{outline}
The introduction should hook the reader and provide a brief
overview of the topic.

"""
)






st.title("interview coach")

# Input box
topic = st.text_input("Enter your topic")


first_chain=outline_Template | llm | StrOutputParser()| (lambda outline : (st.write(outline),outline)[1])
second_chain=paragraph_Template| llm
final_chain= first_chain | second_chain



if  topic:
    st.write("⏳ Sending question to model...")
    try:
        response = final_chain.invoke({"topic":topic,
        })
        st.subheader("Response:")
        st.write(response.content)
    except Exception as e:
        st.error(f"Error: {e}")