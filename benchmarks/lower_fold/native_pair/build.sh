#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${CXX:=g++}"
"$CXX" -O3 -fno-math-errno -ffp-contract=off -std=c++20 -shared -fPIC -pipe audit.cpp -o native.so
"$CXX" -O3 -ffp-contract=off -std=c++20 -shared -fPIC -pipe sweep.cpp -o boundary.so
python test_sweep.py
python test_runner.py
