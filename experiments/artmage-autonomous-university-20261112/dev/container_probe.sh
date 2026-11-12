#!/usr/bin/env bash
# GPU feasibility inside an AMD rocm/jax container (technical check only; the main run is not touched).
#   container_probe.sh IMAGE TAG_FOR_LOGS [PART...]      PART: probe_gpu_parts.py parts, or "bench" for bench_device.py
# The repository is mounted read-only at the old compat path; only preflight/ is writable. Runs as the calling user
# with the GPU device groups. Extra Python packages (flax/optax/chex/msgpack) go to a per-image directory outside the
# repository.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$HERE/../.." && pwd)
COMPAT=/home/hatk8/projects/yugioh-ai
AREA="$COMPAT/experiments/$(basename "$HERE")"
IMAGE=$1; TAG=$2; shift 2
EXTRA="$HOME/.local/opt/ygo-ai-univ/container-site/$TAG"
mkdir -p "$EXTRA" "$HERE/preflight/container-$TAG"
RENDER=$(getent group render | cut -d: -f3); VIDEO=$(getent group video | cut -d: -f3)
run() {
  docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$RENDER" --group-add "$VIDEO" \
    --security-opt seccomp=unconfined --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$REPO:$COMPAT:ro" -v "$HERE/preflight/container-$TAG:/out" -v "$EXTRA:/opt/extra" \
    -e PYTHONUSERBASE=/opt/extra/userbase -e ARTMAGE_REPO="$COMPAT" -e ARTMAGE_PRIVATE_RUNTIME="$AREA/runtime" \
    -e XLA_FLAGS="${XLA_FLAGS:-}" -e PYTHONDONTWRITEBYTECODE=1 -w /tmp "$IMAGE" bash -c "$1"
}
if [ ! -e "$EXTRA/.installed" ]; then
  run "JV=\$(python3 -c 'import jax; print(jax.__version__)') && python3 -m pip install --no-input -q --user --break-system-packages \
       flax optax chex msgpack \"jax==\$JV\" && touch /opt/extra/.installed"
fi
PY=python3
run "$PY -c 'import sys,jax,flax,optax; print(sys.version.split()[0], jax.__version__, flax.__version__, optax.__version__, jax.devices())'" \
  | tee "$HERE/preflight/container-$TAG/versions.txt"
for part in "$@"; do
  if [ "$part" = bench ]; then
    run "$PY -B $AREA/dev/bench_device.py /out/device" > "$HERE/preflight/container-$TAG/bench.log" 2>&1 && st=0 || st=$?
  else
    run "$PY -B $AREA/dev/probe_gpu_parts.py $part" > "$HERE/preflight/container-$TAG/probe-$part.log" 2>&1 && st=0 || st=$?
  fi
  echo "$part exit=$st $(grep -hE '^PART|^STAGE|^\{' "$HERE/preflight/container-$TAG/"*"$part"*.log 2>/dev/null | head -2 | cut -c1-400)"
done
