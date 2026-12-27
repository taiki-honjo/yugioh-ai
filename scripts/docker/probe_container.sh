#!/usr/bin/env bash
# 台本（probe）用コンテナ（共通版、2026-12-16 リファクタリング。ユーザー「1,2のリファクタリングを行なって欲しい」）。
#
# 初動の台本（elfnotes-rl-20261114/probes-*/probe.py・probe_ht.py など）を、アリーナと同じエンジン（種族宣言に対応した
# アリーナ用ネイティブ、カード拡張のスクリプトと文言）で動かすコンテナを起動する。中身は、それまで実験フォルダごとに
# 写していた arena_docker.sh（elfnotes-rl-20261114/code/arena_docker.sh の系統）と同じ。写しの違いは、書き込み先、
# コンテナ名、エンジンのデッキフォルダだけだったので、それを引数（環境変数）にした。
#
# 使い方:
#   WORK=<書き込み先フォルダ> [ENGINE_DECKS=<エンジンのデッキフォルダ>] [PREFIX=<コンテナ名の頭>] [NAME=<名前>]
#   [CPUS=3] [MEM=6G] [DRYRUN=1] scripts/docker/probe_container.sh <script.py> <引数...>
#
#   WORK          必須。リポジトリ内のフォルダ。コンテナ内で書き込めるのはここだけ（/tmp は WORK/tmp-arena）。
#                 作業ディレクトリはリポジトリの最上位（スクリプトは絶対パスで渡す）。
#   ENGINE_DECKS  エンジンが名前で読むデッキの .ydk を置いたフォルダ。既定は assets/deck/engine-decks-20261215。
#   PREFIX・NAME  コンテナ名は <PREFIX>-<NAME>（PREFIX が空なら <NAME>）。NAME の既定は arena-<プロセス番号>。
#   DRYRUN=1      起動せず、docker の引数を 1 行に 1 つずつ表示する。
#   PASS_ENV      呼び出し側の環境変数のうち、設定されていればコンテナへ渡すものの名前（空白区切り）。既定は ELF_DECKS_DIR。
#
# 一覧（どの写しがこれを呼ぶか）: scripts/docker/README.md
set -euo pipefail

REPO_ROOT=/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
IMAGE="${ARENA_DOCKER_IMAGE:-rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1}"
USERBASE="${ARENA_PYTHONUSERBASE:-/home/ubuntu/.local/opt/ygo-ai-univ/container-site/gpu-run/userbase}"
: "${WORK:?WORK=<writable folder inside the repo> is required}"
OUT=$(realpath -m "$WORK")
case "$OUT" in
  "$REPO_ROOT"/*) ;;
  *) echo "WORK must be inside $REPO_ROOT: $OUT" >&2; exit 2 ;;
esac
PREFIX="${PREFIX-elf}"
NAME="${PREFIX:+$PREFIX-}${NAME:-arena-$$}"
CPUS="${CPUS:-3}"
MEM="${MEM:-6G}"

PASS=()
for v in ${PASS_ENV-ELF_DECKS_DIR}; do PASS+=(-e "$v"); done

EXTRA_MOUNTS=()
FIXED_SO="$REPO_ROOT/experiments/arena-fixture-draw-native-20261227/arena/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
RUNTIME_SO="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
EXTRA_MOUNTS+=(-v "$FIXED_SO:$RUNTIME_SO:ro")
CARD_EXP="$REPO_ROOT/experiments/card-expansion-20261119"
RUNTIME_DIR="$REPO_ROOT/experiments/artmage-autonomous-university-gpu-20261112/runtime"
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/locale:$RUNTIME_DIR/agent/assets/locale:ro")
EXTRA_MOUNTS+=(-v "$CARD_EXP/runtime-overlay/card-scripts:$RUNTIME_DIR/card-scripts:ro")
DECKS_DIR="$REPO_ROOT/experiments/meta-opponents-20261107/run-20261107-224631/decks"
DECKS_SRC=$(realpath -m "${ENGINE_DECKS:-$REPO_ROOT/assets/deck/engine-decks-20261215}")
EXTRA_MOUNTS+=(-v "$DECKS_SRC:$DECKS_DIR:ro")
if [ -d "/home/ubuntu/.local/opt/ygo-ai-univ" ]; then
  EXTRA_MOUNTS+=(-v "/home/ubuntu/.local/opt/ygo-ai-univ:/home/ubuntu/.local/opt/ygo-ai-univ:ro")
fi

cmd=(docker run --rm -i
  --user "$(id -u):$(id -g)"
  --name "$NAME" --cpus "$CPUS" --memory "$MEM"
  -e JAX_PLATFORMS=cpu
  "${PASS[@]}"
  -e HOME=/tmp
  -e JAX_COMPILATION_CACHE_DIR=/tmp/jax-compilation-cache
  -e XDG_CACHE_HOME=/tmp/cache
  -e PYTHONDONTWRITEBYTECODE=1
  -e PYTHONUNBUFFERED=1
  -e OMP_NUM_THREADS=2
  -e PYTHONUSERBASE="$USERBASE"
  -v "$REPO_ROOT:$REPO_ROOT:ro"
  -v "$OUT:$OUT:rw"
  -v "$OUT/tmp-arena:/tmp:rw"
  "${EXTRA_MOUNTS[@]}"
  -w "$REPO_ROOT"
  "$IMAGE"
  python3 "$@")

if [ -n "${DRYRUN:-}" ]; then
  printf '%s\n' "${cmd[@]}"
  exit 0
fi
mkdir -p "$OUT/tmp-arena"
# 共通リソースガード（2026-12-24）。メモリ・CPU・GPU の合計上限を超えるなら、ここで終わる（終了コード 75、内訳は標準エラー）。
python3 -I "$REPO_ROOT/scripts/docker/resource_guard.py" check --name "$NAME" --mem "$MEM" --cpus "$CPUS" --gpu 0 --pid $$ --foreground </dev/null
exec "${cmd[@]}"
