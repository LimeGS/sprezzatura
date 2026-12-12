# P02 isolated product installs

Use Python 3.12 on Linux with the build tools from the migration workflow and a
clean checkout. Reuse the complete output directory of `make test-packages` if
already built for this revision. For a new build, choose an unused output path.

```sh
out="$(mktemp -d)/distributions"
make test-packages PYTHON=python OUT="$out"
python -I tools/isolated_products.py "$out"
```

The build exports each tracked product tree separately. The verifier checks each
wheel against its recorded tree, SHA-256, size and tracked file inventory. It
installs Core, CLI and Studio one at a time in separate temporary environments
outside the checkout. The installs use the build interpreter's pip with no
package index, dependencies or cache. The temporary environments are removed
even on failure.

Each isolated interpreter verifies the installed distribution and version,
module origins and bytes, packaged resources and console launchers. The parent
also checks the CLI's installed provenance files and credits. A successful run
prints one JSON receipt with all three results. Any missing product, stale
tree, installation failure or mismatch stops the command with a nonzero exit.

This check expects trusted local build artifacts. It does not execute console
scripts, resolve runtime dependencies or qualify the candidate demo, GPU or
release. Keep the [qualification campaign](qualification.md) separate.
