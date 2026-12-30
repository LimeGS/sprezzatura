#!/usr/bin/env bash
set -euo pipefail

# Complete staging and validation before replacing the previous public build.
stage=$(mktemp -d build/repo/docs-site.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
cp tools/docs-ui/navigation.yml "$stage/"
revision=$(git rev-parse --verify HEAD)
build/repo/docs-site "$stage/docs" "$revision"
"${PYTHON:-python3}" python/sprezzatura/docs_tools/generate_reference.py "$stage" "$revision"
"${PYTHON:-python3}" python/sprezzatura/docs_tools/render_articles.py "$stage" "$stage/site"
node tools/docs-ui/build.mjs "$stage" "$stage/site"
cp -R build/docs/api "$stage/site/reference"
build/repo/docs-audit --site "$stage/site"
if [[ -e build/site ]]; then mv build/site "$stage/previous"; fi
mv "$stage/site" build/site
