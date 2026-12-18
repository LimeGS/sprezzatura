#!/usr/bin/env bash
set -euo pipefail

# MkDocs resolves docs_dir relative to the configuration file.
stage=$(mktemp -d build/repo/docs-site.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
cp mkdocs.yml "$stage/"
revision=$(git rev-parse --verify HEAD)
build/repo/docs-site "$stage/docs" "$revision"
"${PYTHON:-python3}" -m mkdocs build --clean --config-file "$stage/mkdocs.yml" --site-dir "$PWD/build/site"
