# ============================================================
#  PROJECT 3 — Resume Screener with RAG
#  Upload job description + resumes → AI ranks candidates
#
#  HOW IT WORKS:
#  1. Paste a job description
#  2. Upload multiple resumes (PDF)
#  3. Each resume is embedded into ChromaDB
#  4. Job description is used as the query
#  5. Cosine similarity ranks resumes by relevance
#  6. LLM explains WHY each candidate is a good/bad fit
#
#  INSTALL:
#  pip install streamlit langchain langchain-community
#          chromadb pypdf sentence-transformers ollama
#
#  RUN:
#  streamlit run app.py
# ============================================================

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
import tempfile, os, shutil

st.set_page_config(page_title="Resume Screener", page_icon="🎯", layout="wide")
st.title("🎯 AI Resume Screener")
st.markdown("Upload a job description and multiple resumes — AI ranks the best candidates!")

# ── Layout ────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Job Description")
    job_description = st.text_area(
        "Paste the job description here",
        height=300,
        placeholder="""Example:
We are looking for a Full Stack Developer with:
- 2+ years experience in React.js and Node.js
- Knowledge of MongoDB and REST APIs
- Experience with AWS deployment
- Docker and CI/CD knowledge preferred
- Strong problem-solving skills"""
    )

with col2:
    st.subheader("📄 Upload Resumes")
    resume_files = st.file_uploader(
        "Upload multiple PDF resumes",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload as many resumes as you want"
    )

# ── Process button ────────────────────────────────────────────
if st.button("🔍 Screen Resumes", type="primary",
             disabled=not (job_description and resume_files)):

    if not job_description.strip():
        st.error("Please enter a job description")
        st.stop()

    if not resume_files:
        st.error("Please upload at least one resume")
        st.stop()

    # Clean old DB
    if os.path.exists("./chroma_resume_db"):
        shutil.rmtree("./chroma_resume_db")

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    llm        = Ollama(model="llama3", temperature=0.1)
    splitter   = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    results = []

    progress = st.progress(0, text="Processing resumes...")

    for i, resume_file in enumerate(resume_files):
        progress.progress((i + 1) / len(resume_files),
                          text=f"Analyzing {resume_file.name}...")

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(resume_file.read())
            tmp_path = tmp.name

        try:
            # Load and chunk resume
            loader = PyPDFLoader(tmp_path)
            pages  = loader.load()
            chunks = splitter.split_documents(pages)

            # Get full resume text for LLM analysis
            full_text = " ".join([p.page_content for p in pages])[:3000]

            # Create per-resume vector DB and get similarity score
            resume_db = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=f"./chroma_resume_db/{i}"
            )

            # Find how similar the resume is to the job description
            similar_docs = resume_db.similarity_search_with_score(
                job_description, k=3
            )

            # Lower score = more similar in ChromaDB (cosine distance)
            avg_score = sum([score for _, score in similar_docs]) / len(similar_docs)
            match_pct  = max(0, min(100, int((1 - avg_score) * 100)))

            # Ask LLM to evaluate the candidate
            eval_prompt = f"""You are an expert HR recruiter.

JOB DESCRIPTION:
{job_description[:1000]}

CANDIDATE RESUME:
{full_text}

Evaluate this candidate in exactly this format:
MATCH SCORE: {match_pct}%
STRENGTHS: (list 2-3 key matching skills)
GAPS: (list 1-2 missing requirements)
RECOMMENDATION: (Shortlist / Maybe / Reject) — one sentence reason"""

            evaluation = llm(eval_prompt)
            results.append({
                "name":       resume_file.name.replace(".pdf", ""),
                "score":      match_pct,
                "evaluation": evaluation
            })

        except Exception as e:
            results.append({
                "name":       resume_file.name,
                "score":      0,
                "evaluation": f"Error processing: {str(e)}"
            })
        finally:
            os.unlink(tmp_path)

    # Sort by score — highest first
    results.sort(key=lambda x: x["score"], reverse=True)
    progress.progress(1.0, text="✅ Done!")

    # ── Display results ────────────────────────────────────────
    st.markdown("---")
    st.subheader(f"📊 Results — {len(results)} candidates ranked")

    for rank, result in enumerate(results, 1):
        score = result["score"]

        # Color based on score
        if score >= 70:
            color = "🟢"
            badge = "Strong Match"
        elif score >= 50:
            color = "🟡"
            badge = "Potential Match"
        else:
            color = "🔴"
            badge = "Weak Match"

        with st.expander(
            f"{color} #{rank} — {result['name']} — {score}% match — {badge}",
            expanded=(rank <= 3)
        ):
            # Score bar
            st.progress(score / 100)
            st.markdown("**AI Evaluation:**")
            st.text(result["evaluation"])
