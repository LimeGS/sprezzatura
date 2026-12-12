PY ?= .venv/bin/python
# The CLI contract is captured inside this pinned image, never on the host.
WINDING_FIELD_CLI_IMAGE ?= ghcr.io/limegs/winding-field-cli@sha256:33ccc352c238a7e64f750c4365b2c35bfcbd6888fffe6aa972457fa20a863110
WEB := apps/web
export STUDIO_DATA_ROOT ?= $(CURDIR)/studio-data
export STUDIO_DATABASE_URL ?= sqlite:///$(CURDIR)/studio-data/studio.db

.PHONY: help install dev-up dev-down test test-web e2e smoke backup restore-test \
        contract-check client-check lint verify

help:
	@echo "dev-up      start the stack (Compose when a daemon is running, otherwise host processes)"
	@echo "dev-down    stop the stack"
	@echo "test        backend test suite plus contract/client/frontend checks"
	@echo "e2e         Playwright browser tests against the local stack"
	@echo "smoke       live API smoke run through the real CLI worker"
	@echo "backup      verified database and payload archive"
	@echo "restore-test  restore the newest archive in isolation and verify it"

install:
	uv pip install --python $(PY) -e ".[dev]"
	cd $(WEB) && npm ci --no-audit --no-fund

dev-up:
	tools/dev_up.sh

dev-down:
	tools/dev_down.sh

test: contract-check client-check test-web
	$(PY) -m pytest -q

test-web:
	cd $(WEB) && npm run typecheck

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	cd $(WEB) && npm run format:check

contract-check:
	$(PY) -m studio_contracts.freeze --check --image $(WINDING_FIELD_CLI_IMAGE)

client-check:
	$(PY) tools/generate_client.py --check

verify: lint test
	cd $(WEB) && npm run build

e2e:
	tools/dev_up.sh
	cd $(WEB) && npx playwright test

smoke:
	$(PY) tools/smoke.py

backup:
	$(PY) tools/backup.py

restore-test:
	$(PY) tools/restore_test.py
