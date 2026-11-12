#!/usr/bin/env bash
# Dev helper: run python inside the same read-only compatibility sandbox the controller uses.
#   sbx.sh RUNTIME_DIR NATIVE_SHA256 SCRIPT [ARGS...]      (EXTRA_LD_LIBRARY_PATH optional)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$HERE/../.." && pwd)
COMPAT=/home/hatk8/projects/yugioh-ai
PY=${ARTMAGE_PYTHON:-$HOME/.local/opt/ygo-ai-univ/env310/bin/python}
RTD=$1; NSHA=$2; shift 2
mkdir -p "$HERE/tmp"
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --tmpfs /home --ro-bind /home/ubuntu /home/ubuntu \
  --ro-bind "$REPO" "$COMPAT" --bind "$HERE" "$HERE" --bind "$HERE" "$COMPAT/experiments/$(basename "$HERE")" \
  --bind "$HERE/tmp" /tmp --chdir "$HERE" -- \
  env JAX_PLATFORMS="${JAX_PLATFORMS-cpu}" XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
  PYTHONDONTWRITEBYTECODE=1 XLA_FLAGS="${XLA_FLAGS:-}" JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-}" JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="${JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS:-1}" ARTMAGE_REPO="$REPO" ARTMAGE_PRIVATE_RUNTIME="$RTD" ARTMAGE_NATIVE_SHA256="$NSHA" \
  ARTMAGE_CARDS_CDB_SHA256=103c8455d379a81d7ed35986434096fe8f9eb5cb3a1c3b9c6f1e9f0aa67d0c74 ARTMAGE_CODE="$HERE/code" \
  LD_LIBRARY_PATH="${EXTRA_LD_LIBRARY_PATH:-}" "$PY" -B "$@"
