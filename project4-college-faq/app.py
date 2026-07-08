# ============================================================
#  PROJECT 4 — College FAQ Chatbot (KCET specific)
#  Feed it college docs → students ask questions → instant answers
#
#  HOW IT WORKS:
#  1. Add your college handbook, syllabus, rules as .txt files
#  2. RAG indexes all content into ChromaDB
#  3. Students chat — get answers from official documents
#  4. FastAPI backend + simple HTML frontend
#
#  INSTALL:
#  pip install fastapi uvicorn langchain langchain-community
#          chromadb sentence-transformers ollama pypdf aiofiles
#
#  RUN:
#  1. Add .txt or .pdf files to /college_docs folder
#  2. python app.py
#  3. Open http://localhost:8001
# ============================================================

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from datetime import datetime, timezone
import os

DOCS_DIR = "./college_docs"
DB_DIR   = "./chroma_college_db"
os.makedirs(DOCS_DIR, exist_ok=True)

# ── Create sample college docs if none exist ──────────────────
sample_docs = {
    "academics.txt": """
KAMARAJ COLLEGE OF ENGINEERING AND TECHNOLOGY — ACADEMIC RULES

ATTENDANCE:
- Minimum 75% attendance required in each subject
- Students below 65% are not permitted to write exams
- Medical leave must be submitted within 3 days

EXAMINATION:
- Internal Assessment: 20 marks (3 tests, best 2 counted)
- End Semester Exam: 80 marks
- Minimum passing marks: 50% aggregate (40 in external)
- Arrear exam conducted every semester

CGPA SYSTEM:
- O (Outstanding): 91-100 → 10 points
- A+ (Excellent): 81-90 → 9 points
- A (Very Good): 71-80 → 8 points
- B+ (Good): 61-70 → 7 points
- B (Above Average): 51-60 → 6 points
- RA (Reappearance): Below 50 → 0 points
""",
    "placements.txt": """
PLACEMENT CELL — KAMARAJ COLLEGE OF ENGINEERING

ELIGIBILITY:
- Minimum CGPA of 6.5 required for campus placements
- No active arrears at the time of placement
- Students can attempt maximum 3 placement drives

PLACEMENT PROCESS:
1. Registration with placement cell
2. Pre-placement talk by company
3. Aptitude test (Verbal, Quantitative, Logical)
4. Technical interview (DSA, core subjects)
5. HR interview
6. Offer letter

TOP RECRUITERS (Previous Years):
- TCS, Infosys, Wipro, HCL (Mass Recruiters — package 3-4 LPA)
- Zoho, Freshworks (Product Companies — package 6-10 LPA)
- Amazon, Google (Dream Companies — package 20+ LPA)

PREPARATION TIPS:
- Start DSA practice from 2nd year
- Complete at least 200 LeetCode problems
- Maintain CGPA above 7.5 for better shortlisting
""",
    "hostel.txt": """
HOSTEL RULES AND FACILITIES — KCET

FACILITIES:
- Wi-Fi available from 6 AM to 11 PM
- Mess serves breakfast, lunch, and dinner
- Laundry facility available on weekends
- Reading room open 24 hours

RULES:
- Entry/exit timings: 6 AM to 9 PM on weekdays
- Visitors allowed only on Sundays (10 AM - 5 PM)
- Mobile phones allowed but no usage in study halls
- Ragging strictly prohibited — immediate expulsion

FEES (Annual):
- Room rent: ₹25,000
- Mess fees: ₹40,000
- Caution deposit: ₹5,000 (refundable)

WARDEN CONTACT:
- Boys Hostel: +91 9876543210
- Girls Hostel: +91 9876543211
"""
}

# Create sample docs if docs folder is empty
if not os.listdir(DOCS_DIR):
    print("📝 Creating sample college documents...")
    for filename, content in sample_docs.items():
        with open(os.path.join(DOCS_DIR, filename), "w") as f:
            f.write(content)
    print("✅ Sample docs created in /college_docs")

# ── Build RAG ─────────────────────────────────────────────────
print("🏗️ Building college knowledge base...")

loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
docs   = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
chunks   = splitter.split_documents(docs)

embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectordb   = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR
)

# College-specific system prompt
prompt_template = """You are a helpful assistant for Kamaraj College of Engineering
and Technology (KCET). Answer student questions based on the college documents below.
Be friendly, accurate, and concise. If the answer is not in the documents,
say "Please contact the college office for this information."

College Documents:
{context}

Student Question: {question}

Answer:"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

llm = Ollama(model="llama3.2:1b", temperature=0.1)
chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectordb.as_retriever(search_kwargs={"k": 3}),
    chain_type_kwargs={"prompt": prompt}
)

print(f"✅ Indexed {len(chunks)} college document chunks")
print("🌐 College FAQ Bot ready at http://localhost:8001")

# ── FastAPI App ───────────────────────────────────────────────
app = FastAPI(title="KCET FAQ Bot")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class Question(BaseModel):
    text: str

chat_log = []

@app.post("/ask")
async def ask(q: Question):
    t0     = datetime.now(timezone.utc)
    result = chain.invoke({"query": q.text})
    ms     = int((datetime.now(timezone.utc) - t0).total_seconds() * 1000)
    answer = result["result"]
    chat_log.append({"q": q.text, "a": answer, "ms": ms})
    return {"answer": answer, "ms": ms}

@app.get("/history")
async def history():
    return chat_log[-20:]

@app.get("/", response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html>
<html>
<head>
<title>KCET FAQ Bot</title>
<meta charset="UTF-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: Arial, sans-serif; background: #f0f4f8; }
  .container { max-width: 700px; margin: 30px auto; padding: 20px; }
  h1 { color: #1a3a5c; text-align: center; margin-bottom: 6px; }
  p.sub { text-align: center; color: #666; margin-bottom: 24px; }
  .chat-box { background: white; border-radius: 12px; padding: 20px;
              height: 450px; overflow-y: auto; margin-bottom: 16px;
              box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
  .msg { margin-bottom: 14px; }
  .msg.user .bubble { background: #1a73e8; color: white;
                      margin-left: auto; border-radius: 18px 18px 4px 18px; }
  .msg.bot .bubble  { background: #f1f3f4; color: #222;
                      border-radius: 18px 18px 18px 4px; }
  .bubble { padding: 10px 16px; max-width: 80%; display: inline-block;
            line-height: 1.5; font-size: 14px; }
  .input-row { display: flex; gap: 10px; }
  input { flex: 1; padding: 12px 16px; border: 1px solid #ddd;
          border-radius: 24px; font-size: 14px; outline: none; }
  button { padding: 12px 24px; background: #1a73e8; color: white;
           border: none; border-radius: 24px; cursor: pointer; font-size: 14px; }
  button:hover { background: #1558b0; }
  .quick { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .quick button { background: #e8f0fe; color: #1a73e8; font-size: 12px;
                  padding: 6px 14px; border-radius: 99px; border: 1px solid #c5d4f5; }
  .quick button:hover { background: #d2e3fc; }
</style>
</head>
<body>
<div class="container">
  <h1>🎓 KCET FAQ Bot</h1>
  <p class="sub">Ask anything about academics, placements, hostel & more</p>

  <div class="quick">
    <button onclick="ask('What is the minimum attendance required?')">📊 Attendance rules</button>
    <button onclick="ask('What CGPA do I need for placements?')">💼 Placement eligibility</button>
    <button onclick="ask('What are hostel fees?')">🏠 Hostel fees</button>
    <button onclick="ask('How is CGPA calculated?')">📈 CGPA system</button>
  </div>

  <div class="chat-box" id="chat">
    <div class="msg bot">
      <div class="bubble">👋 Hi! I'm the KCET FAQ Bot. Ask me anything about
      academics, placements, hostel, or college rules!</div>
    </div>
  </div>

  <div class="input-row">
    <input id="inp" placeholder="Ask your question..." onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()">Send</button>
  </div>
</div>

<script>
async function send() {
  const inp = document.getElementById('inp');
  const q   = inp.value.trim();
  if (!q) return;
  inp.value = '';
  addMsg(q, 'user');
  addMsg('🤔 Thinking...', 'bot', 'typing');
  const res  = await fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({text: q})
  });
  const data = await res.json();
  document.getElementById('typing').remove();
  addMsg(data.answer + `<br><small style="color:#999">${data.ms}ms</small>`, 'bot');
}

function ask(q) {
  document.getElementById('inp').value = q;
  send();
}

function addMsg(text, role, id='') {
  const chat = document.getElementById('chat');
  const div  = document.createElement('div');
  div.className = `msg ${role}`;
  if (id) div.id = id;
  div.innerHTML = `<div class="bubble">${text}</div>`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}
</script>
</body>
</html>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
