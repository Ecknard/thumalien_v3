FROM python:3.11-slim
LABEL description="Thumalien v2 — Fake News Detection"

RUN apt-get update && apt-get install -y build-essential libpq-dev curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download fr_core_news_sm && python -m spacy download en_core_web_sm
RUN python -c "import nltk; [nltk.download(r, quiet=True) for r in ['stopwords','punkt']]"

COPY . .
RUN mkdir -p data/raw data/processed data/models data/monitoring

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
