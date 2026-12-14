FROM python:3.12-slim

# Non-root user, small image, healthcheck support.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py ingest.py entrypoint.sh ./
RUN chmod +x entrypoint.sh
COPY docs ./docs
COPY data ./data
COPY scripts ./scripts
COPY app ./app
COPY widget ./widget
RUN chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1
# Listen on $PORT when set (Render, Railway, Fly.io, Hugging Face Spaces
# all inject it); fall back to 8000 for local docker runs. The entrypoint
# builds the search index on first run when a key is set.
CMD ["sh", "entrypoint.sh"]
