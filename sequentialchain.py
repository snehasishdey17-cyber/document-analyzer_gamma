import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

title_Template=PromptTemplate(input_variables=["topic"],

template=                   """ You are an experienced speech writer.
                                You need to craft an impactful title for a speech
                                on the following topic: {topic}
                                Answer exactly with one title. 

"""
)

speech_Template=PromptTemplate(input_variables=["title"],

template=                   """ You need to write a powerful speech of 350 words
for the following title: {title}
"""
)






st.title("interview coach")

# Input box
topic = st.text_input("Enter your topic")


first_chain=title_Template | llm | StrOutputParser()| (lambda title : (st.write(title),title)[1])
second_chain=speech_Template | llm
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