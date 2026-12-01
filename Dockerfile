# Web app image: FastAPI + the saved LSTM model + the web page + the question assistant.
FROM python:3.12-slim

# Links the image on GitHub's registry (GHCR) to this repo
LABEL org.opencontainers.image.source="https://github.com/Aartikkk/west-texas-weather-forecast"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install packages first so this layer is reused when only code changes
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# Only what the app reads at runtime
COPY app.py forecast_model.py timeline.py assistant.py rag.py ./
COPY artifacts/ artifacts/
COPY static/ static/

# Run as a normal user, not root
RUN useradd --create-home appuser
USER appuser

# Hosts like Render set PORT; 8000 when run locally
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
