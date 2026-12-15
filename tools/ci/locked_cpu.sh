#!/usr/bin/env bash
# External dependencies only. The workflow builds the candidate after cache save.
set -euo pipefail

requirements=components/cli/docker/cli-cpu.txt
constraints=components/cli/docker/build-constraints.txt
export CC=gcc CXX=g++ CMAKE_ARGS=-DVC_READER_ENABLE_CUDA=OFF CMAKE_BUILD_PARALLEL_LEVEL=2

case "$1" in
    fingerprint)
        sha256sum "$0" "$requirements" "$constraints"
        python -I -c 'import sys, sysconfig; print(sys.version, sysconfig.get_config_var("SOABI"))'
        "$CC" --version
        "$CXX" --version
        "$CXX" -dumpmachine
        printf '%s\0' "${CPPFLAGS-}" "${CFLAGS-}" "${CXXFLAGS-}" "${LDFLAGS-}" "${CMAKE_GENERATOR-}"
        dpkg-query -W cmake ninja-build pkg-config gcc g++ libc6-dev libstdc++6 \
            libcurl4-openssl-dev libblosc-dev libzstd-dev liblz4-dev libsqlite3-dev \
            nlohmann-json3-dev zlib1g-dev libtiff-dev libpng-dev libjpeg-dev
        ;;
    sync)
        python -m pip install uv==0.9.17
        python -m venv "$RUNNER_TEMP/science"
        UV_CACHE_DIR="$RUNNER_TEMP/locked-uv" uv pip sync --python "$RUNNER_TEMP/science/bin/python" \
            --require-hashes --torch-backend cpu --build-constraints "$constraints" "$requirements"
        ;;
    *) exit 64 ;;
esac
