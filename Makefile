# One-command targets. On Windows run them from Git Bash, or call the `crag` commands directly.
PY ?= .venv/Scripts/python.exe
ifeq ($(OS),)
PY = .venv/bin/python
endif

.PHONY: setup fetch-mlx serve-mlx langfuse-env langfuse langfuse-down qdrant prepare index eval-retrieval eval-rerank report site eval test lint

setup:            ## venv with CUDA 12.8 PyTorch (RTX 50xx) + project
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) torch --index-url https://download.pytorch.org/whl/cu128
	uv pip install --python $(PY) -e ".[dev]"

# Apple silicon only. MLX-LM has its own venv, so its dependencies stay separate.
# - One request at a time, and a small prompt cache, keep memory low on a 16 GB machine.
# - By default, MLX-LM lets any website read its replies, and loads (and downloads) whatever model
#   a request names. Here only its own origin may read replies, and it runs offline, so it can
#   only load models that are already in the cache.
MLX_VENV ?= $(HOME)/.venvs/mlx-lm
MLX_MODEL ?= mlx-community/Qwen3-1.7B-bf16
MLX_REVISION ?= 9cd6692855d3e06772228e9a962b2606359b2d24
fetch-mlx:        ## download the model; fails if its main branch is not the pinned revision
	$(MLX_VENV)/bin/python -c "from huggingface_hub import snapshot_download as d; \
		p = d('$(MLX_MODEL)'); assert p.endswith('$(MLX_REVISION)'), p"

serve-mlx: fetch-mlx  ## model server on 127.0.0.1:8081 (OpenAI-compatible API under /v1)
	HF_HUB_OFFLINE=1 $(MLX_VENV)/bin/mlx_lm.server --model $(MLX_MODEL) \
		--host 127.0.0.1 --port 8081 --allowed-origins http://127.0.0.1:8081 \
		--decode-concurrency 1 --prompt-concurrency 1 --prompt-cache-size 2

qdrant:           ## start Qdrant in Docker
	docker compose up -d qdrant

LANGFUSE = docker compose --env-file .env.langfuse -f docker-compose.langfuse.yml
langfuse-env:     ## write random secrets to .env.langfuse (keeps an existing file)
	$(PY) src/clinical_rag/langfuse_env.py .env.langfuse

langfuse: langfuse-env  ## start the local Langfuse on http://127.0.0.1:3000
	$(LANGFUSE) up -d
	curl -sf --retry 60 --retry-delay 3 --retry-all-errors -o /dev/null \
		http://127.0.0.1:3000/api/public/health && echo "Langfuse is ready"

langfuse-down:    ## stop Langfuse and remove its containers; the data stays in its volumes
	$(LANGFUSE) down

prepare:          ## download PubMedQA and chunk the corpus into data/
	$(PY) -m clinical_rag.cli prepare

index: qdrant     ## embed chunks (dense + BM25) and load Qdrant
	$(PY) -m clinical_rag.cli index

eval-retrieval:   ## M1 ablation -> results/m1_retrieval.{json,md}
	$(PY) -m clinical_rag.cli eval-retrieval

RERANK_SYSTEMS = --systems hybrid_dbsf,hybrid_dbsf+rerank,hybrid_dbsf+rerank_parent
eval-rerank:      ## M2: + cross-encoder rerank of chunks / parent abstracts -> results/m2_rerank_*
	$(PY) -m clinical_rag.cli eval-retrieval $(RERANK_SYSTEMS) \
		--reranker ncbi/MedCPT-Cross-Encoder --name m2_rerank_MedCPT-Cross-Encoder
	$(PY) -m clinical_rag.cli eval-retrieval $(RERANK_SYSTEMS) \
		--reranker cross-encoder/ms-marco-MiniLM-L6-v2 --name m2_rerank_ms-marco-MiniLM-L6-v2
	$(PY) -m clinical_rag.cli eval-retrieval $(RERANK_SYSTEMS) \
		--reranker BAAI/bge-reranker-base --name m2_rerank_bge-reranker-base

report:           ## results -> results/summary.md, and the README tables and figures
	$(PY) -m clinical_rag.report
	$(PY) -m clinical_rag.figures

site:             ## results page -> site/index.html (deployed to GitHub Pages by CI)
	$(PY) -m clinical_rag.site

eval: prepare index eval-retrieval eval-rerank report

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests
