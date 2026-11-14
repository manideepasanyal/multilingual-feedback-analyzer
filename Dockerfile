# Image for the API service.
#   docker build -t feedback-analyzer .
# Secrets (ANTHROPIC_API_KEY, DATABASE_URL) are passed in at runtime, never baked in.

FROM python:3.12.16-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as an unprivileged user, not root.
RUN useradd --create-home --uid 10001 app

# The code is copied rather than pip-installed: the package finds prompts/ and
# db/schema.sql relative to its own folder, so the repo layout is kept under /app.
COPY feedback_analyzer/ feedback_analyzer/
COPY prompts/ prompts/
COPY db/ db/
RUN mkdir -p data/cache && chown -R app:app data
USER app

EXPOSE 8000

# Docker (and cloud platforms) use this to know when the service is ready.
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://localhost:8000/health', timeout=2).status != 200)"

CMD ["uvicorn", "feedback_analyzer.api:app", "--host", "0.0.0.0", "--port", "8000"]
