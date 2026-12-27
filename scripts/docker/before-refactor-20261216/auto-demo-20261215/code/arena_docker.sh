#!/usr/bin/env bash
# 2026-12-14 copy of elfnotes-rl-20261114/code/arena_docker.sh with this folder as the writable OUT (held-out hand probes).
set -euo pipefail

SCRIPT_DIR="/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai/duel_arena"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE="${ARENA_DOCKER_IMAGE:-rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1}"
USERBASE="${ARENA_PYTHONUSERBASE:-/home/ubuntu/.local/opt/ygo-ai-univ/container-site/gpu-run/userbase}"
OUT="$REPO_ROOT/experiments/auto-demo-20261215"
NAME="ad1215-${NAME:-arena-$$}"
CPUS="${CPUS:-3}"
MEM="${MEM:-6G}"

mkdir -p "$OUT/tmp-arena"

EXTRA_MOUNTS=()
FIXED_SO="$REPO_ROOT/experiments/announce-race-native-20261211/arena/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
RUNTIME_SO="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
EXTRA_MOUNTS+=(-v "$FIXED_SO:$RUNTIME_SO:ro")
CARD_EXP="$REPO_ROOT/experiments/card-expansion-20261119"
RUNTIME_DIR="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime"
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/locale:$RUNTIME_DIR/agent/assets/locale:ro")
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/card-scripts:$RUNTIME_DIR/card-scripts:ro")
DECKS_DIR="$REPO_ROOT/experiments/meta-opponents-20261107/run-20261107-224631/decks"
DECKS_SRC="${ELF_DECKS_DIR:-$REPO_ROOT/assets/deck/engine-decks-20261208}"
EXTRA_MOUNTS+=(-v "$DECKS_SRC:$DECKS_DIR:ro")
if [ -d "/home/ubuntu/.local/opt/ygo-ai-univ" ]; then
  EXTRA_MOUNTS+=(-v "/home/ubuntu/.local/opt/ygo-ai-univ:/home/ubuntu/.local/opt/ygo-ai-univ:ro")
fi

exec docker run --rm -i \
  --user "$(id -u):$(id -g)" \
  --name "$NAME" --cpus "$CPUS" --memory "$MEM" \
  -e JAX_PLATFORMS=cpu \
  -e ELF_DECKS_DIR \
  -e HOME=/tmp \
  -e JAX_COMPILATION_CACHE_DIR=/tmp/jax-compilation-cache \
  -e XDG_CACHE_HOME=/tmp/cache \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=2 \
  -e PYTHONUSERBASE="$USERBASE" \
  -v "$REPO_ROOT:$REPO_ROOT:ro" \
  -v "$OUT:$OUT:rw" \
  -v "$OUT/tmp-arena:/tmp:rw" \
  "${EXTRA_MOUNTS[@]}" \
  -w "$REPO_ROOT" \
  "$IMAGE" \
  python3 "$@"
