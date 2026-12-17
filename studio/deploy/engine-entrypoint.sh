#!/bin/sh
set -eu
STUDIO_ENGINE_SHA256=$(cat /app/engine.sha256)
export STUDIO_ENGINE_SHA256
exec "$@"
