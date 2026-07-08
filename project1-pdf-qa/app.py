# ============================================================
#  PROJECT 1 — PDF Question Answering Bot
#  RAG Pipeline: PDF → Chunks → Embeddings → ChromaDB → LLM
#
#  HOW IT WORKS:
#  1. User uploads a PDF
#  2. PDF is split into small chunks (500 chars each)
#  3. Each chunk is converted to a vector (embedding) — runs locally, free
#  4. Vectors are stored in ChromaDB (local vector database)
#  5. User asks a question
#  6. Question is converted to vector → find similar chunks
#  7. Similar chunks + question are sent to Groq's hosted LLM (free API)
#  8. LLM generates answer based on the PDF content
#
#  WHY GROQ INSTEAD OF OLLAMA:
#  Ollama needs a local server running (localhost:11434), which does NOT
#  exist on Streamlit Community Cloud. Groq is a hosted API with a free
#  tier — no local server needed, works from any deployed environment.
#
#  GET A FREE GROQ API KEY:
#  1. Go to https://console.groq.com
#  2. Sign up (no credit card required)
#  3. Create an API key
#  4. Add it as a Streamlit secret (see notes at bottom of file)
#
#  INSTALL:
#  pip install streamlit langchain langchain-community langchain-groq
#          langchain-chroma chromadb pypdf sentence-transformers
#
#  RUN LOCALLY:
#  streamlit run app.py
# ============================================================

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import tempfile
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A Bot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 PDF Question Answering Bot")
st.markdown("Upload any PDF and ask questions about it using AI!")

# ── Get Groq API key ─────────────────────────────────────────
# Priority: Streamlit secrets (Streamlit Cloud) → environment variable
# (Hugging Face Spaces, or any host that injects secrets as env vars) →
# sidebar input (local testing fallback).
# st.secrets raises an error (rather than returning None) if NO secrets
# file exists at all locally, so we guard against that case here.
try:
    groq_api_key = st.secrets.get("GROQ_API_KEY", None)
except Exception:
    groq_api_key = None

if not groq_api_key:
    groq_api_key = os.environ.get("GROQ_API_KEY", None)

if not groq_api_key:
    with st.sidebar:
        st.markdown("### 🔑 Groq API Key")
        st.markdown("Get a free key at [console.groq.com](https://console.groq.com)")
        groq_api_key = st.text_input("Enter your Groq API key", type="password")

if not groq_api_key:
    st.warning("👈 Please enter your Groq API key in the sidebar to continue.")
    st.stop()

# ── Session state ─────────────────────────────────────────────
# Keeps the QA chain alive between reruns
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── STEP 1: Upload PDF ────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"],
    help="Max 200MB. Works with textbooks, reports, manuals, research papers."
)

# ── STEP 2: Process PDF when uploaded ────────────────────────
if uploaded_file and st.session_state.qa_chain is None:
    with st.spinner("📖 Reading and indexing your PDF..."):

        # Save uploaded file to temp location (LangChain needs a file path)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        # LOAD: Read PDF into LangChain documents
        loader = PyPDFLoader(tmp_path)
        pages  = loader.load()
        st.info(f"✅ Loaded {len(pages)} pages from PDF")

        # CHUNK: Split into smaller pieces so LLM can process them
        # chunk_size=500 means each piece has ~500 characters
        # chunk_overlap=50 means consecutive chunks share 50 chars (avoids missing context)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", " "]
        )
        chunks = splitter.split_documents(pages)
        st.info(f"✅ Split into {len(chunks)} searchable chunks")

        # EMBED: Convert each chunk into a vector using sentence-transformers
        # This runs locally, in-process — no API key or server needed for this part
        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        # STORE: Save vectors in ChromaDB (local vector database)
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory="./chroma_pdf_db"
        )
        st.info("✅ Indexed in vector database")

        # RETRIEVER: Find top 3 most relevant chunks for any query
        retriever = vectordb.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        # PROMPT: Tell the LLM how to use the retrieved context
        prompt_template = """You are a helpful assistant. Use the following context
from the PDF to answer the question. If the answer is not in the context,
say "I couldn't find that in the PDF."

Context:
{context}

Question: {question}

Answer:"""

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        # LLM: Connect to Groq's hosted API (free tier, no local server needed)
        # Model options: "llama-3.1-8b-instant" (fast) or "llama-3.3-70b-versatile" (stronger)
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.1,
            groq_api_key=groq_api_key,
        )

        # CHAIN: Tie everything together — retriever + prompt + LLM
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",           # "stuff" = put all chunks in one prompt
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True  # Show which pages were used
        )

        os.unlink(tmp_path)  # Clean up temp file
        st.success("🎉 PDF ready! Ask your questions below.")

# ── STEP 3: Chat interface ────────────────────────────────────
if st.session_state.qa_chain:

    # Show chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Question input
    question = st.chat_input("Ask anything about your PDF...")

    if question:
        # Show user question
        with st.chat_message("user"):
            st.write(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Get answer from RAG chain
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching PDF and generating answer..."):
                result   = st.session_state.qa_chain.invoke({"query": question})
                answer   = result["result"]
                sources  = result["source_documents"]

                st.write(answer)

                # Show which pages the answer came from
                with st.expander("📚 Source pages used"):
                    for i, doc in enumerate(sources):
                        page_num = doc.metadata.get("page", "?") + 1
                        st.markdown(f"**Page {page_num}:** {doc.page_content[:200]}...")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# ── Reset button ──────────────────────────────────────────────
if st.session_state.qa_chain:
    if st.button("🔄 Upload New PDF"):
        st.session_state.qa_chain   = None
        st.session_state.chat_history = []
        st.rerun()

elif not uploaded_file:
    st.info("👆 Upload a PDF above to get started!")
    st.markdown("""
    **Try with:**
    - 📘 Your college textbook
    - 📋 A research paper
    - 📜 A legal document
    - 📊 A company report
    """)

# ============================================================
#  DEPLOYMENT NOTES (Streamlit Community Cloud)
# ============================================================
#  1. Push this file + requirements.txt to your GitHub repo.
#  2. On https://share.streamlit.io, create a new app from that repo.
#  3. In the app's settings → "Secrets", add:
#         GROQ_API_KEY = "your-groq-key-here"
#     This avoids putting your key in code or typing it every visit.
#  4. Deploy. The sidebar text input is a fallback for anyone running
#     the app without secrets configured (e.g. local testing).
# ============================================================