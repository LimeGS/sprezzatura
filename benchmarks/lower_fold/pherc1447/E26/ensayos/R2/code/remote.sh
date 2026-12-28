#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
case "$1" in pilot|full) ;; *) exit 2;; esac
out=$(realpath -m "$2")
mkdir -p "$out"
exec 8>"execution.lock"
flock -n 8
sha256sum -c --quiet BUNDLE.sha256
export SPZ_FIELD_FOOTERS="$PWD/kit-nativo/footers" SPZ_FETCH_CUDSS=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SPZ_HTTP_JOBS=4
unset PYTHONPATH
[[ -x .venv/bin/python ]] || python3.12 -m venv .venv
source .venv/bin/activate
if [[ ! -f .venv/installed ]]; then
  python -m pip install -r kit-nativo/tools/requirements.txt
  python -m pip freeze > .venv/installed
fi
source kit-nativo/kit/activate.sh gpu
[[ $SPZ_ENGINE == cudss ]]
log="$out/$1-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$log"
python -m pip freeze >"$log/packages.txt"
nvidia-smi -q >"$log/gpu.txt"
(while :; do
    date -u; df -Pk "$out"; free -m
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv
    ps -eo pid,ppid,etime,rss,pcpu,comm --sort=-rss | head -15 || true
    sleep 15
done) 8>&- >"$log/resources.log" 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
sh kit-nativo/tools/build.sh
g++ -O3 -std=c++20 -shared -fPIC kit-nativo/tools/recto_rays.cpp -o rays.so
python -m unittest -v test_campaign
python -u campaign.py "$1" "$out" --workers "${SPZ_WORKERS:-2}"
if [[ $1 == pilot ]]; then
    python metrics.py "$out"
    python edge.py "$out"
    python summarize.py "$out"
    python report.py "$out"
    python -c 'import campaign as c,sys; print("Pilot review SHA256",c.evidence(c.Path(sys.argv[1])))' "$out"
fi
echo "Completed $1. Scientific approval remains pending."
