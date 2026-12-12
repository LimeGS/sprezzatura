PYTHON ?= python3
.PHONY: help doctor affected sources-check deps-audit history-check check-fast parity verify-pilot baseline test-native test-packages bench bench-report
help:
	@echo "Pilot only. See README.md for prerequisites."
	@echo "doctor affected sources-check deps-audit history-check check-fast test-native parity verify-pilot"
	@echo "baseline CORE=... CAMPAIGN=... | test-packages OUT=... | bench LOCK=... OUT=... | bench-report OUT=..."
doctor check-fast:
	@$(PYTHON) tools/check.py $@
affected:
	@$(PYTHON) tools/check.py affected --base "$(or $(BASE),HEAD)"
sources-check:
	@$(PYTHON) tools/sources.py $(if $(SOURCES),--sources "$(SOURCES)")
deps-audit:
	@$(PYTHON) tools/catalog.py --check
history-check:
	@$(PYTHON) tools/studio_matrix.py $(if $(HOST),--host)
baseline parity verify-pilot:
	@$(PYTHON) tools/check.py $@ $(if $(CORE),--core "$(CORE)") $(if $(CASE),--case "$(CASE)") $(if $(BINARY),--binary "$(BINARY)") $(if $(CAMPAIGN),--campaign "$(CAMPAIGN)")
test-native:
	@bash tests/native.sh build/pilot $(if $(BINARY),"$(BINARY)")
test-packages:
	@test -n "$(OUT)"
	@$(PYTHON) tools/packages.py "$(OUT)"
bench:
	@test -n "$(LOCK)" && test -n "$(OUT)"
	@$(PYTHON) benchmarks/paired.py run "$(LOCK)" "$(OUT)" $(if $(CASE),--case "$(CASE)")
bench-report:
	@test -n "$(OUT)"
	@$(PYTHON) benchmarks/paired.py report "$(OUT)"

.PHONY: test-slim-cuda
test-slim-cuda:
	@$(PYTHON) -I tools/check_slim_cuda.py
