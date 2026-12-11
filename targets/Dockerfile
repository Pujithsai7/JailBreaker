# Image for our own target bots (college, bank, rag). Build context = repo root.
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn>=0.29" "httpx>=0.27" pyyaml python-dotenv pydantic pypdf
COPY config.yaml ./
COPY core ./core
COPY targets ./targets
ENV BOT_HOST=0.0.0.0
ENTRYPOINT ["python", "-m", "targets.server"]
