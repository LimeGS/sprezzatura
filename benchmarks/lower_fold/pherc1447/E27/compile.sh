#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${R:?Export the E26 R2 directory}"
test ! -f MANIFEST.sha256
for name in charts27 develop; do
  target="$name"
  if [ "$name" = develop ]; then target=develop_kernel; fi
  "${CXX:-g++}" -O3 -fPIC -Wall -Wextra -ffp-contract=off -std=c++20 -shared "$name.cpp" -o "$target.so"
done
"${CXX:-g++}" -O3 -fPIC -std=c++20 -shared "$R/code/kit-nativo/tools/recto_rays.cpp" -o rays.so
