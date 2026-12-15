# ADR 3 — Remove the unused development validator

At c1c5aa0 the only reference to openapi-spec-validator outside uv.lock in
Studio was the dev extra. The contract check freezes a CLI parser and the
client check invokes the live FastAPI application. Neither invokes this
validator. Keep both checks. Removing the declaration with uv 0.13.13 dropped
seven packages from the universal lock (73 to 66, counting the project).
The other third-party package records were identical. There is no measured
runtime size or latency benefit. No runtime requirement changed.

To reproduce in a temporary Studio export, run the following with the
matching control wheel and an empty Python 3.12 environment.

```sh
uv lock --check
uv sync --frozen --no-install-project --no-cache --extra test --extra dev
uv pip install --no-deps --python .venv/bin/python "$CONTROL_WHEEL"
uv pip check --python .venv/bin/python
export STUDIO_CONTRACT_PATH="$PWD/cli-contract.snapshot.json"
make client-check
.venv/bin/python -m pytest tests/contract -ra
```

The historical snapshot is a test input. These checks cannot recover a
missing image or qualify a new operation. Restore the development requirement
and its lock entries together if an integration calls the validator or an
independent OpenAPI validation job adopts it.
