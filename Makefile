PYTHON ?= python3
.PHONY: help doctor affected sources-check check-fast check-local install-hooks parity verify-pilot test-native test-packages bench bench-stages bench-report
help:
	@echo "spec-check spec-trace spec-selftest docs-audit docs-check docs-site docs-serve"
	@echo "docs-audit-test docs-portal-test docs-ui-test docs-browser-test docs-ste docs-examples docs-notebooks docs-real-ct [BUILD=build/cpp]"
	@echo "See README.md and docs/migration/qualification.md. PLAN=1 prints a campaign without running it."
	@echo "doctor affected sources-check check-fast check-local install-hooks test-native parity verify-pilot"
	@echo "test-packages OUT=... | bench LOCK=... OUT=... | bench-report OUT=..."
	@echo "bench-build [BUILD=build/cpp] | bench-check | bench-workflow-check | bench-stages OUT=... ARGS=..."
	@echo "test-profiles OUT=... | $(CAMPAIGNS) [OUT=...] [SCIENCE_PYTHON=...]"

SCIENCE_PYTHON ?= $(PYTHON)
export SCIENCE_PYTHON QUALIFICATION_EVIDENCE PACKAGES WINDING_FIELD_CLI_IMAGE
CAMPAIGNS := test-cpu test-ct test-cuda test-multigpu test-resume verify-lean runtime-check contract-check test-studio e2e verify qualify
.PHONY: $(CAMPAIGNS) test-profiles qualify-private-pilot
qualify-private-pilot:
	@PYTHON="$(PYTHON)" bash tools/qualification/private_pilot.sh "$(OUT)" "$(or $(BUILD),build/release)"
$(CAMPAIGNS):
	@PYTHON="$(PYTHON)" bash tools/qualification/qualification.sh $@ $(if $(OUT),--output "$(OUT)") $(if $(filter 1,$(PLAN)),--plan)
test-profiles:
	@test -n "$(OUT)"
	@$(PYTHON) python/sprezzatura/tests/sdk_profile.py --output "$(OUT)" $(if $(filter 1,$(BARE_RUNTIME)),--bare-runtime)

.PHONY: docs-audit docs-audit-test docs-check docs-site spec-check spec-trace spec-selftest
DOCS_OBJECTS := build/repo/docs_audit.o build/repo/json.o
DOCS_FLAGS := -std=c++20 -Wall -Wextra -Werror -Iengine/include -Itools/repo
build/repo/docs_audit.o: tools/repo/docs_audit.cpp Makefile
build/repo/json.o: engine/src/workflow/json.cpp Makefile
$(DOCS_OBJECTS):
	@mkdir -p $(@D)
	@pkg-config --print-errors --exists libxml-2.0
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DOCS_FLAGS) $$(pkg-config --cflags libxml-2.0) -MMD -c $< -o $@
-include $(DOCS_OBJECTS:.o=.d)
build/repo/docs-audit: tools/repo/docs_audit_main.cpp $(DOCS_OBJECTS)
build/repo/docs-site: tools/repo/docs_site.cpp $(DOCS_OBJECTS)
build/repo/docs-audit-test: tests/unit/docs_audit_test.cpp $(DOCS_OBJECTS)
build/repo/docs-audit build/repo/docs-site build/repo/docs-audit-test:
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(DOCS_FLAGS) $(LDFLAGS) $^ $$(pkg-config --libs libxml-2.0) -o $@
.PHONY: docs-examples docs-real-ct docs-notebooks docs-portal-test docs-serve docs-ste
STE_PDF ?= build/ste/issue9.pdf
docs-ste:
	@$(PYTHON) python/sprezzatura/docs_tools/ste_audit.py "$(STE_PDF)"
docs-serve:
	@test -f build/site/index.html || { echo "Run make docs-site first."; exit 1; }
	@$(PYTHON) -m http.server "$(or $(PORT),8735)" --bind 127.0.0.1 --directory build/site
docs-examples:
	@PYTHON="$(PYTHON)" bash tests/integration/docs_examples.sh "$(or $(BUILD),build/cpp)"
docs-real-ct:
	@test -n "$(OUT)" || { echo "Set OUT to a new private path outside Git."; exit 1; }
	@$(PYTHON) python/sprezzatura/docs_tools/real_ct_preview.py --out "$(OUT)" --build "$(or $(BUILD),build/release)" $(if $(CT_SITE),--site "$(CT_SITE)")
docs-notebooks: docs-portal-test
	@PYTHON="$(PYTHON)" bash tests/integration/docs_notebooks.sh "$(or $(BUILD),build/cpp)"
docs-portal-test:
	@$(PYTHON) python/sprezzatura/generate_commands.py --check
	@$(PYTHON) python/sprezzatura/docs_tools/generate_mcp_docs.py --check
	@$(PYTHON) python/sprezzatura/tests/portal_checks.py
	@$(PYTHON) python/sprezzatura/tests/ct_data_checks.py
	@$(PYTHON) python/sprezzatura/tests/ste_checks.py
docs-audit: build/repo/docs-audit
	@$<
docs-audit-test: build/repo/docs-audit-test build/repo/docs-site docs-portal-test
	@$<
	@bash tests/unit/docs_site_test.sh
# Build the engine API reference and fail on configured Doxygen warnings.
docs-check:
	@command -v doxygen >/dev/null || { echo "docs-check needs Doxygen 1.9 or later"; exit 1; }
	@mkdir -p build/docs
	@doxygen docs/Doxyfile
# Build the static Fumadocs portal and keep the generated C++ reference under reference/.
.PHONY: docs-ui-test docs-browser-test
docs-ui-test:
	@$(PYTHON) python/sprezzatura/tests/article_checks.py
	@node --test tools/docs-ui/tests/*.test.mjs
docs-browser-test:
	@cd tools/docs-ui && node node_modules/playwright/cli.js test
docs-site: docs-check docs-audit build/repo/docs-site docs-portal-test docs-ui-test
	@PYTHON="$(PYTHON)" bash tools/repo/docs_site.sh
include tools/repo/specs.mk

check-fast verify-pilot: spec-check spec-selftest
# Share the CI job limit across independent builds before running the pilot.
.PHONY: pilot-tools pilot-oracles pilot-certificate pilot-matrix pilot-qualification
pilot-tools: pilot-oracles pilot-certificate pilot-matrix pilot-qualification \
	build/sheet_exports_test build/compare_sheet_exports build/repo/docs-audit-test build/repo/docs-site
pilot-oracles:
	cmake -S tools/oracles -B build/oracles
	cmake --build build/oracles --target oracle_test schwarz_oracle --parallel 1
pilot-certificate:
	$(MAKE) -f tools/qualification/native_certificate.mk build/certificate/native_certificate_test
pilot-matrix:
	$(MAKE) -f tools/qualification/matrix.mk all build/matrix/matrix_test
pilot-qualification:
	$(MAKE) -f tools/qualification/qualification.mk all build/qualification/qualification_test
pilot-inventory:
	$(MAKE) -f tools/qualification/native_routes.mk all build/routes/native_inventory_test

.PHONY: test-sheet-replay
build/compare_sheet_exports: tools/qualification/compare_sheet_exports.cpp tools/qualification/sheet_replay.hpp
	@mkdir -p build
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -Wall -Wextra -Werror $< -lsqlite3 -lcrypto -o $@
build/sheet_exports_test: tests/unit/sheet_exports_test.cpp tools/qualification/sheet_replay.hpp
	@mkdir -p build
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -Wall -Wextra -Werror $< -lsqlite3 -lcrypto -o $@
test-sheet-replay: build/sheet_exports_test build/compare_sheet_exports
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	  build/sheet_exports_test "$$dir"; \
	  build/compare_sheet_exports --reference "$$dir/continuous" --candidate "$$dir/resumed" \
	    --reference-sha256 1d5a3cffcc3bd5ca93f988a71e8206fc52f1fcc0d30d3fdf183ae66f3bc214f5
doctor check-fast:
	@PYTHON="$(PYTHON)" bash tools/repo/check.sh $@
install-hooks:
	@command -v pre-commit >/dev/null || { echo "install-hooks needs pre-commit"; exit 1; }
	@pre-commit install --install-hooks
check-local:
	@ruff check --extend-exclude '**/vendor/**,**/surface_render.py' tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone
	@ruff format --check --extend-exclude '**/vendor/**,**/surface_render.py' tools tests benchmarks python/sprezzatura deploy/native studio/tools studio/tests/standalone
	@command -v shellcheck >/dev/null || { echo "check-local needs shellcheck" >&2; exit 1; }
	@git ls-files -z '*.sh' ':!**/vendor/**' ':!**/third_party/**' | xargs -0 shellcheck -S warning
	@$(MAKE) -C studio lint
	@$(MAKE) -C studio env-docs-check PY="$(if $(wildcard studio/.venv/bin/python),.venv/bin/python,$(PYTHON))"
	@if [ -x studio/.venv/bin/python ]; then $(MAKE) -C studio client-check; else echo "Skipping studio client-check (studio/.venv/bin/python not found; run 'cd studio && uv sync --frozen --extra test --extra dev')"; fi
	@cd studio/apps/web && npm run typecheck && npm run test:unit && npm run build
	@$(MAKE) docs-portal-test PYTHON="$(PYTHON)"
	@bash tests/integration/ci_workflows.sh
affected:
	@PYTHON="$(PYTHON)" bash tools/repo/check.sh affected --base "$(or $(BASE),HEAD)"
sources-check:
	@PYTHON="$(PYTHON)" bash tools/repo/sources.sh $(if $(SOURCES),--sources "$(SOURCES)")
parity verify-pilot:
	@PYTHON="$(PYTHON)" bash tools/repo/check.sh $@ $(if $(CASE),--case "$(CASE)") $(if $(BINARY),--binary "$(BINARY)") $(if $(CAMPAIGN),--campaign "$(CAMPAIGN)")
test-native:
	@bash tests/scripts/native.sh build/pilot $(if $(BINARY),"$(BINARY)")
test-packages:
	@test -n "$(OUT)"
	@PYTHON="$(PYTHON)" bash tools/packaging/packages.sh "$(OUT)"
bench:
	@test -n "$(LOCK)" && test -n "$(OUT)"
	@$(MAKE) -s -f benchmarks/Makefile build/benchmarks/paired
	@build/benchmarks/paired run "$(LOCK)" "$(OUT)" $(if $(CASE),--case "$(CASE)")
bench-stages:
	@test -n "$(OUT)"
	@$(MAKE) -s -f benchmarks/Makefile build/benchmarks/bench
	@build/benchmarks/bench --output "$(OUT)" $(ARGS)
bench-report:
	@test -n "$(OUT)"
	@$(MAKE) -s -f benchmarks/Makefile build/benchmarks/paired
	@build/benchmarks/paired report "$(OUT)"

.PHONY: bench-build bench-check bench-workflow-check
check-fast verify-pilot: bench-check
bench-check:
	@$(MAKE) -s -f benchmarks/Makefile check
bench-build:
	@$(MAKE) -f benchmarks/Makefile all
bench-workflow-check:
	@$(MAKE) -f benchmarks/Makefile check-workflow

.PHONY: coverage-native
coverage-native:
	@rm -rf build/coverage
	@cmake -S . -B build/coverage -DCMAKE_BUILD_TYPE=Debug -DWF_COVERAGE=ON -DWF_WERROR=ON -DWF_CT=ON
	@cmake --build build/coverage --parallel $(or $(JOBS),2)
	@ctest --test-dir build/coverage -R '^(grid-operators|field-solver|workflow-events|workflow-safe_io|workflow-sdk|nn)$$' --parallel $(or $(JOBS),2) --output-on-failure --no-tests=error
	@bash tools/ci/run_coverage.sh --build build/coverage --min-line-coverage $(or $(MIN_COV),10)
