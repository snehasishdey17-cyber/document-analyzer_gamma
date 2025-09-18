import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain.chains import LLMChain, RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_openai import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

llm = ChatOllama(model="gemma:2b")

# UI page setup
st.set_page_config(page_title="📘 Smart Document Analyzer", layout="wide")
st.title("📘 Document Analyzer with LangChain")

uploaded_files = st.file_uploader(
    "Upload one or more PDF/TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    docs_all = []

    for uploaded_file in uploaded_files:
        suffix = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_file_path = tmp_file.name

        st.write(f"📄 Uploaded file: {uploaded_file.name}")

        try:
            if uploaded_file.name.endswith(".pdf"):
                loader = PyPDFLoader(tmp_file_path)
            else:
                loader = TextLoader(tmp_file_path, encoding="utf-8")

            file_docs = loader.load()
            docs_all.extend(file_docs)
            st.write(f" Extracted {len(file_docs)} documents from: {uploaded_file.name}")
        except Exception as e:
            st.error(f"Failed to load {uploaded_file.name}: {e}")

    if not docs_all:
        st.warning("No content could be extracted from the uploaded files.")
        st.stop()

    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(docs_all)
    st.write(f"🧩 Total chunks after splitting: {len(docs)}")

    
    if docs:
        st.write("📄 Sample content:", docs[0].page_content[:500])
    else:
        st.warning("Documents could not be split. Please upload different files.")
        st.stop()

    
    llm = ChatOllama(model="gemma:2b")


    summary_chain = load_summarize_chain(llm, chain_type="map_reduce")

    
    keyword_prompt = PromptTemplate(
        input_variables=["text"],
        template="Extract the top 10 keywords from the following text:\n\n{text}\n\nKeywords:"
    )
    keyword_chain = LLMChain(llm=llm, prompt=keyword_prompt)

    
    outline_prompt = PromptTemplate(
        input_variables=["text"],
        template="Create a structured outline with headings and subpoints for this text:\n\n{text}\n\nOutline:"
    )
    outline_chain = LLMChain(llm=llm, prompt=outline_prompt)

    
    try:
        embeddings = OllamaEmbeddings(model="gemma:2b")
        vectorstore = FAISS.from_documents(docs, embeddings)
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            chain_type="stuff"
        )
    except Exception as e:
        st.error(f" Failed to create vectorstore: {e}")
        st.stop()

    # ---- UI Controls ----
    choice = st.radio(
        "Choose what you want to do:",
        ["Summarize", "Extract Keywords", "Generate Outline", "Ask Questions"]
    )

    if choice == "Summarize":
        if st.button("Generate Summary"):
            with st.spinner("Summarizing... ⏳"):
                summary = summary_chain.run(docs)
            st.subheader("📌 Summary")
            st.write(summary)

    elif choice == "Extract Keywords":
        if st.button("Extract Keywords"):
            with st.spinner("Extracting keywords... ⏳"):
                keywords = keyword_chain.run({"text": docs[0].page_content})
            st.subheader("🔑 Keywords")
            st.write(keywords)

    elif choice == "Generate Outline":
        if st.button("Generate Outline"):
            with st.spinner("Generating outline... ⏳"):
                outline = outline_chain.run({"text": docs[0].page_content})
            st.subheader("📑 Outline")
            st.write(outline)

    elif choice == "Ask Questions":
        question = st.text_input("Enter your question about the document:")
        if st.button("Get Answer") and question:
            with st.spinner("Thinking... ⏳"):
                answer = qa_chain.run(question)
            st.subheader("💬 Answer")
            st.write(answer)
