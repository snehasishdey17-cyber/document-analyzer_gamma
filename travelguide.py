
import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate

# Initialize LLM
llm = ChatOllama(model="gemma:2b")

prompt_Template=PromptTemplate(
    input_variables=["city","month","language","budget"],
    template="""
     Welcome to the {city} travel guide!
If you're visiting in {month}, here's what you can do:
1. Must-visit attractions.
2. Local cuisine you must try.
3. Useful phrases in {language}.
4. Tips for traveling on a {budget} budget.
Enjoy your trip!


"""
)


st.title("Travel guide")

# Input box
city = st.text_input("Enter your city")
month = st.text_input("Enter your month")
language = st.text_input("Enter your language")
budget=st.selectbox("enter number of paras",["low","medium","High"])

if  city and month and language and budget:
    st.write("⏳ Sending question to model...")
    try:
        response = llm.invoke(prompt_Template.format(city=city,month=month,language=language,budget=budget))
        st.subheader("Response:")
        st.write(response.content)
    except Exception as e:
        st.error(f"Error: {e}")