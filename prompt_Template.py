import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

prompt_Template=PromptTemplate(
    input_variables=["Country","no_of_para","language"],
    template="""
              You are an expert in traditional cuisines.
You provide information about a specific dish from a specific country.
Avoid giving information about fictional places. If the country is fictional
or non-existent answer: I don't know.
Answer the question: What is the traditional cuisine of {country}?
Give answers in {No_of_para} shorts paragraph in {Language}.

"""
)


st.title("Cuisine")

# Input box
Country = st.text_input("Enter your country")
no_of_para=st.number_input("enter number of paras",min_value=1,max_value=6)
language = st.text_input("Enter your language")

if  Country:
    st.write("⏳ Sending question to model...")
    try:
        response = llm.invoke(prompt_Template.format(country=Country,No_of_para=no_of_para,Language=language))
        st.subheader("Response:")
        st.write(response.content)
    except Exception as e:
        st.error(f"Error: {e}")