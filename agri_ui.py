import streamlit as st
import os
import sys
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# ⚙️ PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Climate Sense Agri-Bot",
    page_icon="🚜",
    layout="centered"
)

# ==========================================
# 🔑 API KEY & SETUP
# ==========================================
# PASTE YOUR KEY HERE
api_key = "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"

# Check API Key
if not api_key or "PASTE" in api_key:
    st.error("❌ API Key is missing! Please open the code and paste your Groq API Key.")
    st.stop()

# ==========================================
# 🧠 THE AI ENGINE (Cached for Speed)
# ==========================================
@st.cache_resource
def setup_rag_system():
    """
    This function runs ONLY ONCE. It loads the PDF and builds the database.
    We cache it so the app doesn't reload the book every time you type.
    """
    st.sidebar.info("📚 Loading Knowledge Base...")
    
    # 1. Check for PDF
    pdf_name = "farming_data.pdf"
    if not os.path.exists(pdf_name):
        st.error(f"❌ Could not find {pdf_name}. Please add it to the folder.")
        st.stop()

    # 2. Load & Split
    loader = PyPDFLoader(pdf_name)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)
    
    # 3. Embeddings & Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # We use a unique name for the UI session
    db = Chroma.from_documents(texts, embeddings, collection_name="agri_ui_db")
    retriever = db.as_retriever()
    
    # 4. LLM & Chain
    llm = ChatGroq(temperature=0, groq_api_key=api_key, model_name="llama-3.1-8b-instant")
    
    # 5. System Prompt (The Personality)
    system_prompt = (
        "You are an expert agricultural advisor for Climate Sense. "
        "Answer the farmer's question clearly and accurately based on the context. "
        "If the answer is not in the context, strictly say 'I cannot find that in the manual'. "
        "\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    st.sidebar.success("✅ System Ready!")
    return rag_chain

# Load the brain
try:
    rag_chain = setup_rag_system()
except Exception as e:
    st.error(f"Critical Error: {e}")
    st.stop()

# ==========================================
# 💬 THE CHAT INTERFACE (The "WhatsApp" View)
# ==========================================
st.title("🚜 Climate Sense Agri-Bot")
st.markdown("Ask questions about your crops, fertilizer, or soil health.")

# Initialize Chat History (Memory for the session)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User Input Box
if query := st.chat_input("Ask a question (e.g., Fertilizer for Tomato)..."):
    # 1. Show User Message
    with st.chat_message("user"):
        st.write(query)
    st.session_state.messages.append({"role": "user", "content": query})

    # 2. Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing manual..."):
            response = rag_chain.invoke({"input": query})
            answer = response['answer']
            st.write(answer)
    
    # 3. Save Assistant Message
    st.session_state.messages.append({"role": "assistant", "content": answer})