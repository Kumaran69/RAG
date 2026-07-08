# ============================================================
#  PROJECT 2 — Personal Knowledge Base Chatbot
#  Feed it your notes/docs → chat with your knowledge base
#
#  HOW IT WORKS:
#  1. Drop .txt, .pdf, .md files into the /docs folder
#  2. Script reads all files, chunks and embeds them
#  3. You chat — it retrieves relevant notes + generates answers
#  4. Has MEMORY — remembers previous messages in conversation
#
#  INSTALL:
#  pip install langchain langchain-community chromadb
#          sentence-transformers ollama pypdf gradio
#
#  RUN:
#  1. Create a folder called "docs" and put your files there
#  2. python app.py
#  3. Open http://localhost:7860
# ============================================================

import gradio as gr
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, DirectoryLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
import os

DOCS_DIR = "./docs"
DB_DIR   = "./chroma_kb_db"

# ── STEP 1: Load all documents from /docs folder ─────────────
def load_documents():
    docs = []

    # Load PDFs
    pdf_loader = DirectoryLoader(
        DOCS_DIR, glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    # Load text files
    txt_loader = DirectoryLoader(
        DOCS_DIR, glob="**/*.txt",
        loader_cls=TextLoader
    )
    # Load markdown files
    md_loader = DirectoryLoader(
        DOCS_DIR, glob="**/*.md",
        loader_cls=TextLoader
    )

    for loader in [pdf_loader, txt_loader, md_loader]:
        try:
            docs.extend(loader.load())
        except Exception as e:
            print(f"Loader error: {e}")

    return docs

# ── STEP 2: Build vector database ────────────────────────────
def build_vectordb():
    print("📚 Loading documents...")
    docs = load_documents()

    if not docs:
        print("⚠️  No documents found in /docs folder!")
        print("Create a 'docs' folder and add .pdf, .txt, or .md files")
        return None

    print(f"✅ Loaded {len(docs)} documents")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")

    # Create embeddings
    embeddings = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Build and persist vector DB
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print("✅ Vector database built!")
    return vectordb

# ── STEP 3: Build conversational chain WITH memory ───────────
def build_chain(vectordb):
    llm = Ollama(model="llama3", temperature=0.2)

    # Memory stores conversation history
    # This is what makes it feel like a real chat — it remembers context!
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    retriever = vectordb.as_retriever(
        search_kwargs={"k": 4}  # Retrieve top 4 relevant chunks
    )

    # ConversationalRetrievalChain = RAG + memory
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False
    )
    return chain

# ── Initialize ────────────────────────────────────────────────
os.makedirs(DOCS_DIR, exist_ok=True)
print("🚀 Building knowledge base...")
vectordb = build_vectordb()

if vectordb:
    chain = build_chain(vectordb)
    print("🎉 Knowledge base ready!")
else:
    chain = None

# ── STEP 4: Gradio chat interface ────────────────────────────
def chat(message, history):
    if not chain:
        return "⚠️ No documents found! Add files to the /docs folder and restart."

    result  = chain({"question": message})
    answer  = result["answer"]
    sources = result.get("source_documents", [])

    # Add source info to response
    if sources:
        source_names = list(set([
            os.path.basename(doc.metadata.get("source", "Unknown"))
            for doc in sources
        ]))
        answer += f"\n\n📚 *Sources: {', '.join(source_names)}*"

    return answer

# ── Launch ────────────────────────────────────────────────────
demo = gr.ChatInterface(
    fn=chat,
    title="🧠 Personal Knowledge Base",
    description=f"Chat with your documents in the `/docs` folder. Currently loaded: {DOCS_DIR}",
    examples=[
        "What are the main topics in my notes?",
        "Summarize what you know about machine learning",
        "What did I write about Python?"
    ]
)

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
