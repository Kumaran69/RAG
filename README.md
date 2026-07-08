# 🧠 5 Beginner RAG Projects — Complete Guide
## By Kumaran M | Uses Ollama (llama3) — 100% Local, No API Keys!

---

## ⚡ One-time Setup (Do this FIRST for ALL projects)

```bash
# 1. Install Ollama from https://ollama.com/download
# 2. Pull llama3 model (4.7GB — do once)
ollama pull llama3

# 3. Install all Python dependencies
pip install streamlit gradio fastapi uvicorn
pip install langchain langchain-community langchain-core
pip install chromadb sentence-transformers
pip install pypdf gitpython ollama
pip install python-dotenv aiofiles httpx
```

---

## 📁 Project Structure

```
rag-projects/
├── project1-pdf-qa/          → streamlit run app.py
├── project2-knowledge-base/  → python app.py  (port 7860)
├── project3-resume-screener/ → streamlit run app.py
├── project4-college-faq/     → python app.py  (port 8001)
└── project5-github-chatbot/  → streamlit run app.py
```

---

## 🚀 Project 1 — PDF Question Answering Bot

**What it does:** Upload any PDF → ask questions → get answers

**How to run:**
```bash
cd project1-pdf-qa
streamlit run app.py
# Opens at http://localhost:8501
```

**How to use:**
1. Upload any PDF (textbook, research paper, manual)
2. Wait for "PDF ready!" message
3. Type your question in the chat box
4. See the answer + which pages were used

**RAG Flow:**
```
PDF → PyPDFLoader → chunks(500 chars) → SentenceTransformer embeddings
→ ChromaDB → similarity search → top 3 chunks → llama3 → answer
```

---

## 🚀 Project 2 — Personal Knowledge Base Chatbot

**What it does:** Add your notes/docs → chat with them with MEMORY

**How to run:**
```bash
cd project2-knowledge-base
mkdir docs
# Copy your .pdf, .txt, .md files into the docs folder
python app.py
# Opens at http://localhost:7860
```

**Add your own documents:**
```bash
# Example: add your college notes
cp "DSA Notes.pdf" docs/
cp "Python Notes.txt" docs/
cp "ML Concepts.md" docs/
```

**Key difference from Project 1:** Has CONVERSATION MEMORY
- Remembers previous messages
- Can answer follow-up questions like "tell me more about that"

---

## 🚀 Project 3 — AI Resume Screener

**What it does:** Upload job description + multiple resumes → ranked results

**How to run:**
```bash
cd project3-resume-screener
streamlit run app.py
# Opens at http://localhost:8501
```

**How to use:**
1. Paste job description in left panel
2. Upload multiple PDF resumes in right panel
3. Click "Screen Resumes"
4. See ranked candidates with AI evaluation

**Perfect for:** Adding to CV-Genix as a premium feature! 💡

---

## 🚀 Project 4 — College FAQ Chatbot

**What it does:** Students ask college questions → instant answers from docs

**How to run:**
```bash
cd project4-college-faq
python app.py
# Opens at http://localhost:8001
```

**Add your college documents:**
```bash
# Add any .txt files about your college to college_docs/
# Sample docs are auto-created on first run
echo "Your college rule here" >> college_docs/my_rules.txt
# Restart the app to re-index
```

**Pre-loaded topics (sample docs):**
- Academic rules (attendance, exams, CGPA)
- Placement cell information
- Hostel rules and fees

---

## 🚀 Project 5 — GitHub Repo Chatbot

**What it does:** Clone any GitHub repo → ask how the code works

**How to run:**
```bash
cd project5-github-chatbot
streamlit run app.py
# Opens at http://localhost:8501
```

**How to use:**
1. Paste any public GitHub URL (e.g., https://github.com/tiangolo/fastapi)
2. Wait for cloning + indexing (1-2 minutes)
3. Ask questions about the code:
   - "How does authentication work?"
   - "Explain the database models"
   - "What does the main function do?"

**Works great with:**
- Your own CV-Genix repo!
- https://github.com/tiangolo/fastapi
- https://github.com/pallets/flask

---

## 🧠 How RAG Works (Simple Explanation)

```
Traditional LLM:           RAG (Retrieval Augmented Generation):
                           
Question ──→ LLM ──→      Question ──→ Search DB ──→ Find relevant chunks
             Answer                                         │
                           Question + Chunks ──→ LLM ──→ Answer
```

**The 5 steps of RAG:**
1. **LOAD** — Read documents (PDF, TXT, code)
2. **CHUNK** — Split into small pieces (500-800 chars)
3. **EMBED** — Convert each chunk to a vector (numbers)
4. **STORE** — Save vectors in ChromaDB
5. **RETRIEVE** — For each query, find most similar chunks → LLM answers

---

## 🐛 Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `ollama not running` | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull llama3` |
| `chromadb error` | Delete the `chroma_*` folder and restart |
| `no module named X` | Run `pip install X` |
| `git clone failed` | Check repo URL is public and correct |
| `sentence_transformers slow` | First run downloads model — wait 2 minutes |

---

## 📊 Add to Resume

After completing all 5 projects, add this to your resume:

```
RAG & AI Projects | LangChain, ChromaDB, Ollama, Streamlit | 2026
• Built 5 local RAG applications using LangChain and ChromaDB with
  Ollama (llama3), achieving zero-cost AI inference without external APIs.
• Projects include PDF Q&A bot, personal knowledge base with conversation
  memory, AI resume screener with similarity ranking, college FAQ chatbot,
  and GitHub codebase chatbot with language-aware chunking.
```

**New skills to add to LinkedIn:**
`LangChain` · `RAG` · `ChromaDB` · `Vector Databases` · `Ollama` · `LLM Integration`

---

## 🔗 What to Learn Next

1. **LlamaIndex** — alternative to LangChain, simpler API
2. **Pinecone / Weaviate** — cloud vector databases
3. **OpenAI API** — replace Ollama with GPT-4
4. **LangSmith** — trace and debug LangChain apps
5. **HuggingFace** — use custom embedding models
