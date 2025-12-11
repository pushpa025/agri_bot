import os
import sys
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- NEW V2 IMPORTS (This fixes the "Missing Chain" error) ---
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 🔑 CONFIGURATION
# ==========================================
# PASTE YOUR API KEY HERE
api_key = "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"
# ==========================================

print("--------------------------------------------------")
print("🚜  INITIALIZING CLIMATE SENSE AGRI-BOT (V2)...")
print("--------------------------------------------------")

# 1. LOAD PDF
pdf_name = "farming_data.pdf"
if not os.path.exists(pdf_name):
    print(f"❌ ERROR: Could not find '{pdf_name}'.")
    sys.exit()

print(f"... Reading {pdf_name} ...")
try:
    loader = PyPDFLoader(pdf_name)
    documents = loader.load()
    print(f"✅ PDF Loaded! Scanned {len(documents)} pages.")
except Exception as e:
    print(f"❌ Error loading PDF: {e}")
    sys.exit()

# 2. SPLIT TEXT
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
texts = text_splitter.split_documents(documents)
print(f"✅ Data processed into {len(texts)} chunks.")

# 3. CREATE MEMORY
print("... Building AI Memory ...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 4. STORE IN DATABASE
# We use a new name to ensure a fresh start
db = Chroma.from_documents(texts, embeddings, collection_name="agri_knowledge_v2")
retriever = db.as_retriever()

# 5. SETUP BRAIN (Llama 3.1)
llm = ChatGroq(
    temperature=0,
    groq_api_key=api_key, 
    model_name="llama-3.1-8b-instant"
)

# 6. CREATE THE CHAIN (The "New Way")
system_prompt = (
    "You are an agricultural expert for Climate Sense. "
    "Use the following pieces of context to answer the farmer's question. "
    "If you don't know the answer, say you don't know. "
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

print("\n🟢 SYSTEM READY! Ask any question from your manual.")
print("--------------------------------------------------")

# 7. START CHATTING
while True:
    query = input("\n👨‍🌾 Farmer Question (or 'q' to quit): ")
    if query.lower() in ['q', 'exit']:
        break
    
    print("... Analyzing Manual ...")
    try:
        response = rag_chain.invoke({"input": query})
        print(f"🤖 Agri-Bot: {response['answer']}")
    except Exception as e:
        print(f"❌ Error: {e}")