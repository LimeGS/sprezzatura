PY ?= .venv/bin/python
RUFF ?= $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)
STUDIO_ENGINE_BIN ?= $(abspath ../build/studio/sprezzatura)
export STUDIO_CONTRACT_PATH ?= $(CURDIR)/cli-contract.snapshot.json
WEB := apps/web
export STUDIO_DATA_ROOT ?= $(CURDIR)/studio-data
export STUDIO_DATABASE_URL ?= sqlite:///$(CURDIR)/studio-data/studio.db

.PHONY: help install dev-up dev-down test test-web e2e smoke backup restore-test \
        contract-check client-check env-docs-check lint verify

help:
	@echo "dev-up      start the stack (Compose when a daemon is running, otherwise host processes)"
	@echo "dev-down    stop the stack"
	@echo "test        backend test suite plus contract/client/frontend checks"
	@echo "e2e         Playwright browser tests against the local stack"
	@echo "smoke       MCP and browser smoke against the native worker"
	@echo "backup      verified database and payload archive"
	@echo "restore-test  restore the newest archive in isolation and verify it"

install:
	cmake -S .. -B ../build/studio -DWF_WORKFLOW=ON -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build ../build/studio --target sprezzatura sprezzatura-mesh sprezzatura_sdk wf_solver --parallel 3
	uv sync --frozen --extra test --extra dev
	cd $(WEB) && npm ci --no-audit --no-fund

dev-up:
	tools/dev_up.sh

dev-down:
	tools/dev_down.sh

test: export PYTHONPYCACHEPREFIX :=
test: export PYTHONDONTWRITEBYTECODE := 1
test: contract-check client-check env-docs-check test-web
	STUDIO_TEST_ENGINE="$(STUDIO_ENGINE_BIN)" PYTHONPATH= $(PY) -m pytest -q

test-web:
	cd $(WEB) && npm run typecheck && npm run test:unit

lint:
	$(RUFF) check .
	$(RUFF) format --check .
	cd $(WEB) && npm run format:check

.PHONY: runtime-check test-candidate-api
test-candidate-api contract-check:
	bash ../tools/ci/native_studio.sh "$(STUDIO_ENGINE_BIN)" --api-only

runtime-check: contract-check
	docker compose config --quiet

client-check:
	$(PY) tools/generate_client.py --check

env-docs-check:
	$(PY) tools/generate_env_reference.py --check

verify: lint test
	cd $(WEB) && npm run build

e2e:
	bash ../tools/ci/native_studio.sh "$(STUDIO_ENGINE_BIN)" --full

smoke:
	bash ../tools/ci/native_studio.sh "$(STUDIO_ENGINE_BIN)"

backup:
	$(PY) tools/backup.py

restore-test:
	$(PY) tools/restore_test.py
