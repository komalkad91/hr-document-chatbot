import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
import time


API_KEY = "AIzaSyBPlCvVQ1xx05quEJecJjRGeyaLH_F9pnM"

def process_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def create_vectorstore(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_text(text)
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=API_KEY
    )
    
    # add delay to avoid rate limit
    time.sleep(15)
    
    vectorstore = Chroma.from_texts(texts=chunks, embedding=embeddings)
    return vectorstore


def ask(question, vectorstore):
    docs = vectorstore.similarity_search(question, k=2)
    context = "\n".join([doc.page_content for doc in docs])
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        google_api_key=API_KEY
    )
    prompt = f"""Answer based on context below.
Context: {context}
Question: {question}
Answer:"""
    response = llm.invoke(prompt)
    if isinstance(response.content, list):
        return response.content[0]['text']
    return response.content

# UI
st.title("📄 HR Document Chatbot")
st.write("Upload a PDF and ask questions!")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    with st.spinner("Processing PDF..."):
        text = process_pdf(uploaded_file)
        vectorstore = create_vectorstore(text)
    st.success("PDF processed! Ask your questions below.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("Ask a question:")
    if question:
        with st.spinner("Thinking..."):
            answer = ask(question, vectorstore)
            
        st.session_state.chat_history.append({"q": question, "a": answer})
    for chat in st.session_state.chat_history:
        st.write(f"**You:** {chat['q']}")
        st.write(f"**Bot:** {chat['a']}")
        st.write("---")
    
    