# The labeling UI / CLI (no GPU needed: SAM runs in Triton, the VLM in its own server).
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY autolabel autolabel
COPY configs configs
RUN pip install ".[ui]"
EXPOSE 8080
CMD ["autolabel", "serve", "--workspace", "/workspace", "--template", "/app/configs/docker.yaml", "--port", "8080"]
