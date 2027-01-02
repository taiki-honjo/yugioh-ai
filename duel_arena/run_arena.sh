#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PORT="${PORT:-8765}"
HOST="${HOST:-127.0.0.1}"
IMAGE="${ARENA_DOCKER_IMAGE:-rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1}"
USERBASE="${ARENA_PYTHONUSERBASE:-/home/ubuntu/.local/opt/ygo-ai-univ/container-site/gpu-run/userbase}"

TMP_DIR="$SCRIPT_DIR/.tmp"
mkdir -p "$TMP_DIR/jax-compilation-cache" "$TMP_DIR/cache"

TTY_ARGS=()
if [ -t 0 ] && [ -t 1 ]; then
  TTY_ARGS=(-it)
else
  TTY_ARGS=(-i)
fi

EXTRA_MOUNTS=()
# 別の worktree には未追跡の資産（ネイティブ・カード拡張・カード画像・最新DB）がない。
# experiments/ や references/ 全体は重ねず、必要な未追跡資産だけを個別に読み取り専用で載せる。メイン作業ツリーでは何もしない。
ASSETS="$(realpath -m "${YGO_ASSET_ROOT:-/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai}")"
SRC="$REPO_ROOT"
NATIVE=experiments/arena-fixture-draw-native-20261227/arena/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so
RUNTIME=experiments/artmage-autonomous-university-gpu-20261112/runtime
OVERLAY=experiments/card-expansion-20261119/runtime-overlay
if [ "$ASSETS" != "$REPO_ROOT" ]; then
  for f in "$NATIVE" "$RUNTIME/agent/ygoenv/ygoenv/ygopro/${NATIVE##*/}" "$OVERLAY/locale/ja/cards.cdb"; do
    [ -e "$REPO_ROOT/$f" ] || SRC="$ASSETS"
  done
  if [ "$SRC" = "$ASSETS" ]; then
    for f in "$NATIVE" "$RUNTIME/agent" "$OVERLAY/locale/ja/cards.cdb" "$OVERLAY/card-scripts"; do
      [ -e "$ASSETS/$f" ] || { echo "共有資産がない: $ASSETS/$f（YGO_ASSET_ROOT を確認する）" >&2; exit 2; }
    done
    # コンテナ内エンジンが読む未追跡ランタイム本体だけをピンポイントで載せる（worktree 側の追跡済みコードは隠さない）
    [ ! -L "$REPO_ROOT/$RUNTIME" ] || { echo "マウント先がシンボリックリンクのため拒否: $REPO_ROOT/$RUNTIME" >&2; exit 2; }
    mkdir -p "$REPO_ROOT/$RUNTIME"
    EXTRA_MOUNTS+=(-v "$ASSETS/$RUNTIME:$REPO_ROOT/$RUNTIME:ro")
  fi
  # 画像と表示用の最新カード DB。マウント先がシンボリックリンクなら拒否し、ツリー外への作成を防ぐ。
  if [ -d "$ASSETS/duel_arena/card_images" ]; then
    [ ! -L "$SCRIPT_DIR/card_images" ] || { echo "マウント先がシンボリックリンクのため拒否: $SCRIPT_DIR/card_images" >&2; exit 2; }
    if [ -z "$(ls -A "$SCRIPT_DIR/card_images" 2>/dev/null)" ]; then
      mkdir -p "$SCRIPT_DIR/card_images"
      EXTRA_MOUNTS+=(-v "$ASSETS/duel_arena/card_images:$SCRIPT_DIR/card_images:ro")
    fi
  fi
  if [ -s "$ASSETS/duel_arena/card_data/ja-latest-cards.cdb" ]; then
    [ ! -L "$SCRIPT_DIR/card_data" ] && [ ! -L "$SCRIPT_DIR/card_data/ja-latest-cards.cdb" ] || {
      echo "マウント先がシンボリックリンクのため拒否: $SCRIPT_DIR/card_data/ja-latest-cards.cdb" >&2; exit 2; }
    if [ ! -s "$SCRIPT_DIR/card_data/ja-latest-cards.cdb" ]; then
      mkdir -p "$SCRIPT_DIR/card_data"
      : > "$SCRIPT_DIR/card_data/ja-latest-cards.cdb"
      EXTRA_MOUNTS+=(-v "$ASSETS/duel_arena/card_data/ja-latest-cards.cdb:$SCRIPT_DIR/card_data/ja-latest-cards.cdb:ro")
    fi
  fi
fi
# The engine must be the alias-fixed native (白き竜の落胤 fix), as in training. Loading it by path in engine.py is not
# enough: ygoenv.make() uses the runtime package's own .so, so the fixed one is mounted over it (2026-11-19).
# Since 2026-11-19 the arena build (same engine + chain targets for display, experiments/arena-target-native-20261119).
# 2026-11-27: + public event log (experiments/arena-events-native-20261127).
# 2026-12-03: + current ATK/DEF, negation, counters, Xyz materials (experiments/arena-cardstat-native-20261203).
# 2026-12-11: + race declaration (リプロドクス etc.) and current race / attribute on the board
# (experiments/announce-race-native-20261211; before: arena-cardstat-native-20261203, run_arena.sh.before-announce-race-20261211.snapshot).
# 2026-12-27: + optional draw_count on set_benchmark_fixture so chosen-hand games draw normally
# (experiments/arena-fixture-draw-native-20261227; before: announce-race-native-20261211).
FIXED_SO="$SRC/$NATIVE"
RUNTIME_SO="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
EXTRA_MOUNTS+=(-v "$FIXED_SO:$RUNTIME_SO:ro")
# Card expansion (2026-11-19): engine card DB (+120 new cards, journal_mode=DELETE so read-only works) and scripts.
CARD_EXP="$SRC/experiments/card-expansion-20261119"
RUNTIME_DIR="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime"
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/locale:$RUNTIME_DIR/agent/assets/locale:ro")
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/card-scripts:$RUNTIME_DIR/card-scripts:ro")
# 2026-12-01: the adopted Artmage / Dracotail AIs play the 2026-11-28 lists (engine loads decks by name from DECKS_DIR).
DECKS_DIR="$REPO_ROOT/experiments/meta-opponents-20261107/run-20261107-224631/decks"
# 2026-12-06: the whole folder is replaced by experiments/lddm-ai-20261205/engine-decks (same 5 files as before, Artmage /
# BrandedDracotail = the 2026-11-28 lists, plus LightDarkDarkMagician.ydk): a new file name cannot be added inside the read-only
# repo mount with a single-file mount. Before: one file mount per new list (run_arena.sh.before-lddm-clown-s0075-20261206.snapshot).
# 2026-12-11 (user 「s130採用で」, adopted Dracotail s0130 plays the Mixia list): the folder is assets/deck/engine-decks-20261208
# instead (same 6 files except BrandedDracotail.ydk = opponents-20261208, as code/docker-mixia.sh in training).
# Before: experiments/lddm-ai-20261205/engine-decks (run_arena.sh.before-dracotail-s0130-20261211.snapshot).
# 2027-01-02 (user 「3番も行って欲しい」, adopted Yummy Map40B R9b 3+1 s0050): the folder is assets/deck/engine-decks-20270102
# (same 6 files as engine-decks-20261208 plus Map40B.ydk).
EXTRA_MOUNTS+=(-v "$REPO_ROOT/assets/deck/engine-decks-20270102:$DECKS_DIR:ro")
if [ -d "/home/ubuntu/.local/opt/ygo-ai-univ" ]; then
  EXTRA_MOUNTS+=(-v "/home/ubuntu/.local/opt/ygo-ai-univ:/home/ubuntu/.local/opt/ygo-ai-univ:ro")
fi

echo "Starting Duel Arena (CPU mode) on http://${HOST}:${PORT} ..."
# 2026-12-03: run as the host user, not root, so the saved games in duel_arena/training-games stay yours (they were
# root-owned and could not be deleted / tidied without sudo). Everything the server writes is under HOME=/tmp
# (= duel_arena/.tmp) or duel_arena/training-games.
exec docker run --rm "${TTY_ARGS[@]}" \
  --user "$(id -u):$(id -g)" \
  --name "ygo-duel-arena-${PORT}" \
  -p "${HOST}:${PORT}:${PORT}" \
  -e JAX_PLATFORMS=cpu \
  -e HOME=/tmp \
  -e JAX_COMPILATION_CACHE_DIR=/tmp/jax-compilation-cache \
  -e XDG_CACHE_HOME=/tmp/cache \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MALLOC_ARENA_MAX=2 \
  -e YGO_SELF_NEGATE_GUARD \
  -e PYTHONUSERBASE="$USERBASE" \
  -v "$REPO_ROOT:$REPO_ROOT:ro" \
  -v "$SCRIPT_DIR:$SCRIPT_DIR:rw" \
  -v "$TMP_DIR:/tmp:rw" \
  "${EXTRA_MOUNTS[@]}" \
  -w "$REPO_ROOT" \
  "$IMAGE" \
  python3 -m duel_arena.server --host 0.0.0.0 --port "$PORT" --preload "$@"
