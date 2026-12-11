# ModelRoute developer commands. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

PY      ?= python3.11
VENV    ?= .venv
BIN     := $(VENV)/bin
COMPOSE := docker compose -f deploy/docker-compose.yml --env-file deploy/.env
DEV     := $(COMPOSE) -f deploy/docker-compose.dev.yml

SERVICES := corebank gateway frontend

.PHONY: help setup lint fmt test test-corebank redteam quality-gate env dev up down logs ps \
        build models seed net-test smoke clean dev-lite

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- local python
REQS := requirements-dev.txt $(foreach s,$(SERVICES),$(s)/requirements.txt)

# Uses uv when available (fast, fetches Python 3.11 itself), else python3.11 + pip.
$(VENV)/.done: $(REQS)
	@if command -v uv >/dev/null; then \
	  uv venv -q -p 3.11 --allow-existing $(VENV) && \
	  uv pip install -q -p $(VENV) $(addprefix -r ,$(REQS)); \
	else \
	  $(PY) -m venv $(VENV) && $(BIN)/pip install -q --upgrade pip && \
	  $(BIN)/pip install -q $(addprefix -r ,$(REQS)); \
	fi
	touch $@

setup: $(VENV)/.done ## Create .venv, install deps and pre-commit hooks
	$(BIN)/pre-commit install

lint: $(VENV)/.done ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

fmt: $(VENV)/.done ## Auto-fix lint issues and format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

# Each service is its own Python project (each has an `app` package), so tests run
# per service directory.
TEST_DIRS := $(foreach d,corebank gateway router backends frontend,$(if $(wildcard $(d)/tests),$(d)))

test: $(VENV)/.done ## Unit + integration tests (cloud LLM mocked)
	@set -e; for d in $(TEST_DIRS); do echo "== $$d"; (cd $$d && ../$(BIN)/pytest); done
	@echo "== platform"; $(BIN)/pytest tests -m "not network and not redteam"

test-corebank: $(VENV)/.done ## Only the mock core-banking tests
	cd corebank && ../$(BIN)/pytest

redteam: $(VENV)/.done ## PII red-team suite (zero raw PII may leave)
	$(BIN)/pytest -m redteam tests/redteam

quality-gate: $(VENV)/.done ## Router quality gate (macro-F1 vs threshold/Production)
	$(BIN)/python scripts/quality_gate.py

# ---------------------------------------------------------------- docker
deploy/.env:
	cp deploy/.env.example deploy/.env
	@echo "Created deploy/.env from the example - edit secrets before deploying."

env: deploy/.env ## Create deploy/.env from the example

dev: deploy/.env ## Run the full stack locally (ports on localhost, no TLS)
	$(DEV) up -d --build
	@echo "Frontend http://localhost:8501  Gateway http://localhost:8000  Corebank http://localhost:8100/docs"

# No ollama / chromadb / mlflow: fits an 8 GB laptop. postgres, redis and egress-proxy
# start too, because the gateway depends on them. Run Streamlit from the venv (frontend/README.md).
dev-lite: deploy/.env ## Lighter local stack: corebank, gateway, prometheus, grafana
	$(DEV) up -d --build corebank gateway prometheus grafana
	@echo "Gateway http://localhost:8000  Corebank http://localhost:8100/docs  Grafana http://localhost:3000/grafana/"

up: deploy/.env ## Run the production stack (Caddy + HTTPS)
	$(COMPOSE) up -d

down: ## Stop the stack
	$(DEV) down

logs: ## Tail logs of all services
	$(DEV) logs -f --tail=100

ps: ## Show service status and health
	$(DEV) ps

build: deploy/.env ## Build all service images
	$(DEV) build

models: deploy/.env ## Download models in deploy/ollama-models.txt that are missing
	COMPOSE="$(DEV)" bash deploy/scripts/sync-models.sh

seed: ## Re-seed the mock bank with fresh synthetic data
	$(DEV) exec corebank python -m app.seed --reset

net-test: ## Prove internal containers cannot reach the internet
	bash tests/network/test_isolation.sh

# ---------------------------------------------------------------- backends (Ali Hamza)
.PHONY: rag-ingest eval-rag eval-vision bench
LOCAL_MODELS := OLLAMA_URL=http://localhost:11434 CHROMA_URL=http://localhost:8001

rag-ingest: $(VENV)/.done ## Load rag/docs into ChromaDB (after `make dev` and `make models`)
	$(LOCAL_MODELS) $(BIN)/python -m backends.rag_ingest --docs rag/docs --reset

eval-rag: $(VENV)/.done ## RAG eval: retrieval hit rate + answer accuracy on 30 pairs
	$(LOCAL_MODELS) $(BIN)/python backends/eval/eval_rag.py --answers --out backends/eval/report-rag.json

eval-vision: $(VENV)/.done ## Vision eval: field accuracy on 20 synthetic images
	$(LOCAL_MODELS) $(BIN)/python backends/eval/eval_vision.py

bench: $(VENV)/.done ## Ollama speed + quality on this machine
	$(LOCAL_MODELS) $(BIN)/python backends/eval/bench_ollama.py

# ---------------------------------------------------------------- load test (Ammara)
.PHONY: load
LOAD_HOST ?= http://localhost:8000
LOAD_USERS ?= 20
LOAD_TIME ?= 2m

load: $(VENV)/.done ## Load test /v1/chat, p95 per route (tests/load/README.md; ask before a VM run)
	$(BIN)/pip install -q -r tests/load/requirements.txt
	mkdir -p tests/load/results
	$(BIN)/locust -f tests/load/locustfile.py --headless --only-summary \
		-u $(LOAD_USERS) -r 5 -t $(LOAD_TIME) --host $(LOAD_HOST) \
		--csv tests/load/results/run --html tests/load/results/report.html

smoke: ## Smoke test a running stack (BASE_URL=https://... make smoke)
	bash scripts/smoke_test.sh $${BASE_URL:-http://localhost:8000}

clean: ## Remove venv and caches
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
