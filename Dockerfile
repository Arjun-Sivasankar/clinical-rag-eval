# The API (`/search`, `/answer`) on the CPU. Qdrant, the index data and the model server are
# separate; see docker-compose.yml. The four packages with a version here match the ones
# behind the published results. Their dependencies and the rest aren't pinned.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

WORKDIR /app
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir \
    qdrant-client==1.20.0 sentence-transformers==6.3.0 fastembed==0.9.1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 1000 api \
    && install -d -o api /cache

USER api
EXPOSE 8088
# 0.0.0.0 is inside the container only, where port publishing needs it. docker-compose.yml
# publishes the port on the host's 127.0.0.1.
CMD ["uvicorn", "clinical_rag.api:app", "--host", "0.0.0.0", "--port", "8088"]
