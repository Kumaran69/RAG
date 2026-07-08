# ============================================================
#  PROJECT 5 — GitHub Repo Chatbot
#  Point it at any GitHub repo → ask how the code works
#
#  HOW IT WORKS:
#  1. Enter a GitHub repo URL
#  2. Script clones the repo locally
#  3. Reads all .py, .js, .ts, .md files
#  4. Chunks code by function/class using smart splitter
#  5. Embeds into ChromaDB
#  6. You ask questions → RAG finds relevant code → LLM explains
#
#  INSTALL:
#  pip install streamlit langchain langchain-community
#          chromadb sentence-transformers ollama gitpython
#
#  RUN:
#  streamlit run app.py
# ============================================================

import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import Language, RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import git, os, shutil, tempfile

st.set_page_config(page_title="GitHub Repo Chat", page_icon="💻", layout="wide")
st.title("💻 GitHub Repo Chatbot")
st.markdown("Enter any public GitHub repo URL and ask questions about the code!")

# ── File types to index ───────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    ".py":   Language.PYTHON,
    ".js":   Language.JS,
    ".ts":   Language.JS,
    ".jsx":  Language.JS,
    ".tsx":  Language.JS,
    ".md":   None,
    ".txt":  None,
}

MAX_FILE_SIZE = 100_000  # Skip files larger than 100KB

# ── Session state ─────────────────────────────────────────────
if "chain"       not in st.session_state: st.session_state.chain       = None
if "repo_name"   not in st.session_state: st.session_state.repo_name   = None
if "file_count"  not in st.session_state: st.session_state.file_count  = 0
if "chat_history" not in st.session_state: st.session_state.chat_history = []

# ── Sidebar — repo input ──────────────────────────────────────
with st.sidebar:
    st.header("🔗 Repository")
    repo_url = st.text_input(
        "GitHub URL",
        placeholder="https://github.com/username/repo",
        help="Only public repositories supported"
    )

    # Suggested repos to try
    st.markdown("**Try these repos:**")
    suggestions = [
        "https://github.com/tiangolo/fastapi",
        "https://github.com/pallets/flask",
        "https://github.com/django/django",
    ]
    for s in suggestions:
        if st.button(s.split("/")[-1], key=s):
            repo_url = s
            st.session_state.chain = None

    if st.session_state.repo_name:
        st.success(f"✅ Loaded: **{st.session_state.repo_name}**")
        st.info(f"📁 {st.session_state.file_count} files indexed")

    if st.button("🔄 Load New Repo"):
        st.session_state.chain        = None
        st.session_state.repo_name    = None
        st.session_state.chat_history = []
        st.rerun()

# ── Clone and index repo ──────────────────────────────────────
if repo_url and not st.session_state.chain:
    with st.spinner(f"📥 Cloning {repo_url}..."):
        tmp_dir = tempfile.mkdtemp()

        try:
            # Clone repo
            git.Repo.clone_from(repo_url, tmp_dir, depth=1)
            repo_name = repo_url.rstrip("/").split("/")[-1]
            st.session_state.repo_name = repo_name

            # Walk all files and load supported ones
            documents = []
            skipped   = 0

            for root, dirs, files in os.walk(tmp_dir):
                # Skip hidden folders and node_modules
                dirs[:] = [d for d in dirs if not d.startswith(".")
                           and d not in ["node_modules", "__pycache__",
                                         ".git", "venv", "dist", "build"]]

                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext not in SUPPORTED_EXTENSIONS:
                        continue

                    filepath = os.path.join(root, file)
                    filesize = os.path.getsize(filepath)

                    if filesize > MAX_FILE_SIZE:
                        skipped += 1
                        continue

                    try:
                        loader = TextLoader(filepath, encoding="utf-8")
                        docs   = loader.load()

                        # Add relative path as metadata
                        rel_path = os.path.relpath(filepath, tmp_dir)
                        for doc in docs:
                            doc.metadata["source"] = rel_path
                            doc.metadata["language"] = ext

                        documents.extend(docs)
                    except Exception:
                        skipped += 1

            if not documents:
                st.error("No supported files found in this repository!")
                st.stop()

            st.info(f"✅ Found {len(documents)} files ({skipped} skipped)")

            # Smart code splitter — splits by function/class boundaries
            all_chunks = []
            for doc in documents:
                ext  = doc.metadata.get("language", "")
                lang = SUPPORTED_EXTENSIONS.get(ext)

                if lang:
                    # Language-aware splitting (splits at function/class level)
                    splitter = RecursiveCharacterTextSplitter.from_language(
                        language=lang,
                        chunk_size=800,
                        chunk_overlap=100
                    )
                else:
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=800,
                        chunk_overlap=100
                    )

                chunks = splitter.split_documents([doc])
                all_chunks.extend(chunks)

            st.info(f"✅ Created {len(all_chunks)} code chunks")

            # Build vector DB
            db_dir = f"./chroma_repo_{repo_name}"
            if os.path.exists(db_dir):
                shutil.rmtree(db_dir)

            embeddings = SentenceTransformerEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )
            vectordb = Chroma.from_documents(
                documents=all_chunks,
                embedding=embeddings,
                persist_directory=db_dir
            )

            # Code-specific prompt
            prompt_template = """You are an expert software engineer explaining code.
Use the code snippets below to answer the question.
Always mention which file the code is from.
If you can't find relevant code, say so clearly.

Code Context:
{context}

Question: {question}

Answer (be specific, mention file names and function names):"""

            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )

            llm   = Ollama(model="llama3", temperature=0.1)
            chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vectordb.as_retriever(search_kwargs={"k": 5}),
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True
            )

            st.session_state.chain      = chain
            st.session_state.file_count = len(documents)
            shutil.rmtree(tmp_dir)
            st.success(f"🎉 {repo_name} is ready! Ask your questions.")
            st.rerun()

        except git.exc.GitCommandError as e:
            st.error(f"Failed to clone repo: {str(e)}")
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as e:
            st.error(f"Error: {str(e)}")
            shutil.rmtree(tmp_dir, ignore_errors=True)

# ── Chat interface ────────────────────────────────────────────
if st.session_state.chain:
    st.markdown(f"### 💬 Chatting with `{st.session_state.repo_name}`")

    # Example questions
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📁 What files are in this repo?"):
            st.session_state.starter = "What are the main files and their purpose?"
    with col2:
        if st.button("🔧 How does the main function work?"):
            st.session_state.starter = "Explain how the main entry point works"
    with col3:
        if st.button("🔌 How is the API structured?"):
            st.session_state.starter = "How is the API or routing structured?"

    # Chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask about the code...")

    # Handle starter buttons
    if hasattr(st.session_state, "starter") and st.session_state.starter:
        question = st.session_state.starter
        st.session_state.starter = None

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching codebase..."):
                result  = st.session_state.chain({"query": question})
                answer  = result["result"]
                sources = result.get("source_documents", [])

                st.markdown(answer)

                # Show source files
                if sources:
                    with st.expander("📂 Relevant files"):
                        seen = set()
                        for doc in sources:
                            src = doc.metadata.get("source", "unknown")
                            if src not in seen:
                                seen.add(src)
                                st.code(doc.page_content[:400], language="python")
                                st.caption(f"📄 {src}")

        st.session_state.chat_history.append({"role": "assistant", "content": answer})

elif not repo_url:
    st.info("👈 Enter a GitHub URL in the sidebar to get started!")
    st.markdown("""
    **What you can ask:**
    - *"How does authentication work in this repo?"*
    - *"What does the main function do?"*
    - *"Explain the database models"*
    - *"How are routes organized?"*
    - *"What dependencies does this project use?"*
    """)
