FROM python:3.12-slim

LABEL description="FastAPI prediction service — Visit Risk & Claim Outcome models"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source, trained artifacts, and SQLite database
COPY src/ ./src/
COPY models/ ./models/
COPY hospital.db ./hospital.db

RUN mkdir -p logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
