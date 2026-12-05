# Web demo image: CPU-only PyTorch, both datasets baked in, served by uvicorn.
#   docker build -t hpo-demo .
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... hpo-demo     # key optional
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt

COPY src ./src
COPY configs ./configs
COPY scripts/download_data.py ./scripts/download_data.py
COPY webapp ./webapp

# Download MNIST and Fashion-MNIST at build time so the container never needs to.
RUN python scripts/download_data.py

# Hosts such as Hugging Face Spaces require a non-root user with uid 1000.
RUN useradd -m -u 1000 app && chown -R app:app /app
USER app

ENV DEMO_ALLOW_DOWNLOAD=0 PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "exec uvicorn webapp.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
