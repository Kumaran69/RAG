# ============================================================
#  Dockerfile — PDF Q&A Bot (Streamlit + LangChain + Groq)
# ============================================================

FROM python:3.11-slim

# Prevents Python from writing .pyc files and buffers stdout/stderr
# (buffering off = logs show up immediately, useful for debugging)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install requirements first (separate layer) so Docker can cache this
# step and skip reinstalling packages when only app.py changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the app
COPY . .

# Streamlit's default port. Most platforms (Render, Fly.io, etc.) will
# override this via $PORT at runtime — see the CMD below.
EXPOSE 8501

# Basic healthcheck so orchestrators (Docker, Render, etc.) can tell if
# the app is actually alive and responding
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Bind to 0.0.0.0 so the app is reachable from outside the container.
# Uses $PORT if the platform sets it (Render, Railway, etc.), otherwise
# falls back to 8501 for local `docker run`.
CMD streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0
