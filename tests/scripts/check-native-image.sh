#!/usr/bin/env bash
# Run against the assembled standalone source tree, before tar creation.
# These checks cover build inputs and notices. They do not run a container.
set -euo pipefail
cd -- "$1"
native=engine/src/kernels
notice=docs/guides/surfaces/native-spiral.md
for file in "$native"/{geometry.cpp,predicates.cpp,predicates.h,qual_spline.cpp} \
            engine/backends/cuda/slim/slim_cuda.cu apps/native/{catalogue.json,sdk.exports,sdk.map} engine/cmake/SprezzaturaConfig.cmake.in \
            engine/include/sprezzatura/{sprezzatura.h,sdk.hpp} "$notice"; do
    if [[ ! -s $file ]]; then
        echo "Missing standalone container input: $file" >&2
        exit 1
    fi
done

# Require the complete packaged native directory in the build stage.
# The packager has already selected the only files allowed in this directory.
build=$(sed -n '/^FROM runtime AS build$/,/^RUN cmake /p' Dockerfile)
cpu=$(sed -n '/^FROM runtime AS cpu$/,$p' Dockerfile)
for directory in engine apps/native; do
    grep -Fxq "COPY $directory ./$directory" <<< "$build" || {
        echo "Docker build stage must copy the packaged $directory directory" >&2
        exit 1
    }
done
grep -Fxq "COPY $notice /usr/share/doc/sprezzatura/" <<< "$cpu" || {
    echo 'Docker CPU stage must include the numerical notices' >&2
    exit 1
}
