#!/usr/bin/env bash
# Dev helper: run python inside the same rocm/jax container layout the GPU controller uses.
#   ctr.sh SCRIPT [ARGS...]     (EXTRA_ENV="-e K=V ..." optional)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$HERE/../.." && pwd)
COMPAT=/home/hatk8/projects/yugioh-ai
OPT=$HOME/.local/opt/ygo-ai-univ
IMAGE=${ARTMAGE_IMAGE:-rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1}
NSHA=$(sha256sum "$HERE/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so" | cut -d' ' -f1)
mkdir -p "$HERE/tmp"
exec docker run --rm --init --device=/dev/kfd --device=/dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  --group-add "$(getent group video | cut -d: -f3)" --security-opt seccomp=unconfined --user "$(id -u):$(id -g)" \
  -v "$REPO:$COMPAT:ro" -v "$REPO:$REPO:ro" -v "$HERE:$HERE" -v "$HERE:$COMPAT/experiments/$(basename "$HERE")" \
  -v "$OPT:$OPT:ro" -v "$HERE/tmp:/tmp" -w "$HERE" \
  -e HOME=/tmp -e PYTHONUSERBASE="$OPT/container-site/gpu-run/userbase" -e PYTHONPATH="$HERE/code/stubs" \
  -e PYTHONDONTWRITEBYTECODE=1 -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e ARTMAGE_PRIVATE_RUNTIME="$HERE/runtime" \
  -e ARTMAGE_NATIVE_SHA256="$NSHA" -e ARTMAGE_CARDS_CDB_SHA256=103c8455d379a81d7ed35986434096fe8f9eb5cb3a1c3b9c6f1e9f0aa67d0c74 \
  -e ARTMAGE_CODE="$HERE/code" -e ARTMAGE_REPO="$REPO" ${EXTRA_ENV:-} "$IMAGE" python3 -B "$@"
