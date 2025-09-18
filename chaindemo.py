
import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

prompt_Template=PromptTemplate(
    input_variables=["position","company","strengths","weakness"],
    template="""
     You are a career coach. Provide tailored interview tips for the
position of {position} at {company}.
Highlight your strengths in {strengths} and prepare for questions
about your weaknesses such as {weakness}


"""
)


st.title("interview coach")

# Input box
position = st.text_input("Enter your position")
company = st.text_input("Enter your company")
strengths = st.text_area("Enter strengths")
weakness=st.text_area("enter  weakness")

chain=prompt_Template | llm

if  position and company and strengths and weakness:
    st.write("⏳ Sending question to model...")
    try:
        response = chain.invoke({"position":position,
                                 "company":company,
                                 "strengths":strengths,
                                 "weakness":weakness})
        st.subheader("Response:")
        st.write(response.content)
    except Exception as e:
        st.error(f"Error: {e}")




