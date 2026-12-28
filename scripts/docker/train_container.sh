#!/bin/bash
# 学習用コンテナ（共通版、2026-12-16 リファクタリング。ユーザー「1,2のリファクタリングを行なって欲しい」）。
#
# 学習・評価・手本の書き出しと検査に使う、学習エンジンのコンテナを起動する。中身は、それまで実験フォルダごとに
# 写していた docker.sh（four-deck-rl-20261129/code/docker-sb.sh の系統）と同じ。写しの違いは、書き込み先、
# コンテナ名の頭、エンジンのデッキフォルダだけだったので、それを引数（環境変数）にした。
#   含むもの: カード拡張（全カード語彙 CAP 20000）、種族宣言に対応した学習用ネイティブ（announce-race-native-20261211/train）、
#   新リストのアルトメギア・ドラゴンテイル、三幻魔を含むエンジンのデッキフォルダ。
#
# 使い方:
#   WORK=<書き込み先フォルダ> [ENGINE_DECKS=<エンジンのデッキフォルダ>] [PREFIX=<コンテナ名の頭>] [NAME=<名前>]
#   [GPU=1] [CPUS=4] [MEM=14G] [DETACH=1] [DRYRUN=1] scripts/docker/train_container.sh <script.py> <引数...>
#
#   WORK    必須。リポジトリ内のフォルダ。コンテナ内で書き込めるのはここだけ（/tmp は WORK/tmp）。作業ディレクトリもここ。
#   ENGINE_DECKS  エンジンが名前で読むデッキの .ydk を置いたフォルダ。既定は assets/deck/engine-decks-20261215
#           （エルフェンノーツ 2026-12-15 版。ほかのデッキは sacred-beasts-ai-20261212/engine-decks と同じ）。
#   PREFIX  コンテナ名は <PREFIX>-<NAME>。既定は elf。
#   GPU=1   GPU（rocm）を使う。既定は CPU。
#   DRYRUN=1  起動せず、docker の引数を 1 行に 1 つずつ表示する（写しとの一致確認用）。別の worktree での使い方: README.md
#   PASS_ENV  呼び出し側の環境変数のうち、設定されていればコンテナへ渡すものの名前（空白区切り）。
#           既定は「BENCH_WINDOWS BENCH_IMIT ELF_DECKS_DIR」。昔の写しの入口は、昔と同じ組を指定している。
#
# 一覧（どの写しがこれを呼ぶか）: scripts/docker/README.md
set -euo pipefail
REPO=/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
ASSETS=$(realpath -m "${YGO_ASSET_ROOT:-$REPO}"); REPO=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.." && pwd -P)  # 上の行 = 共有資産の既定（メイン作業ツリー）
COMPAT=/home/hatk8/projects/yugioh-ai
A=$REPO/experiments/artmage-autonomous-university-gpu-20261112
B=$REPO/experiments/newdecks-rl-20261116
EXP=$REPO/experiments/card-expansion-20261119
YDK=$REPO/assets/deck/opponents-20261128/BrandedDracotail.ydk
AYDK=$REPO/assets/deck/opponents-20261128/Artmage.ydk
DECKS_IN=experiments/meta-opponents-20261107/run-20261107-224631/decks  # the engine reads decks by name from here
FIXED_SO=$REPO/experiments/announce-race-native-20261211/train/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so
: "${WORK:?WORK=<writable folder inside the repo> is required}"
N=$(realpath -m "$WORK")
case "$N" in
  "$REPO"/*) ;;
  *) echo "WORK must be inside $REPO: $N" >&2; exit 2 ;;
esac
REL=${N#"$REPO"/}
# 未追跡の共有資産: 自分の作業ツリーになければ、共有資産ルートのものに切り替える（メイン作業ツリーでは何もしない）。
# elf_train.py などはメイン作業ツリーの絶対パスを使うので、切り替えたときは共有資産ルートも同じパスに読み取り専用で載せる。
SHARED=()
pick() {  # <変数名> <あるはずの未追跡ファイル（フォルダの資産だけ）>
  local -n asset=$1
  local other=$ASSETS${asset#"$REPO"}
  if [ "$ASSETS" = "$REPO" ] || [ -e "$asset${2:-}" ]; then return 0; fi
  [ -e "$other${2:-}" ] || { echo "共有資産がない: $asset${2:-} も $other${2:-} もない（YGO_ASSET_ROOT を確認する）" >&2; exit 2; }
  asset=$other
  SHARED=(-v "$ASSETS:$ASSETS:ro" -v "$DECKS_SRC:$ASSETS/$DECKS_IN:ro"
    -v "$EXP/vocab/code_list-all.txt:$ASSETS/experiments/meta-opponents-20261107/run-20261107-224631/code_list.txt:ro")
}
DECKS_SRC=$(realpath -m "${ENGINE_DECKS:-$REPO/assets/deck/engine-decks-20261215}")
DRACOTAIL=$REPO/experiments/dracotail-ai-20261128
SKYSTRIKER=$REPO/experiments/skystriker-ai-20261115
PINS=$REPO/experiments/artmage-ai-20261128/code/artmage_pins.py
pick EXP /runtime-overlay/locale/ja/cards.cdb  # SHARED が EXP を使うので最初
pick A /runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so
pick B /ADOPTED.dracotail.json
pick DRACOTAIL /ADOPTED.json
pick SKYSTRIKER /run-20261115b/checkpoints
pick PINS
pick FIXED_SO
PASS=()
for v in ${PASS_ENV-BENCH_WINDOWS BENCH_IMIT ELF_DECKS_DIR}; do PASS+=(-e "$v"); done

CPUS=${CPUS:-4}
GPU=${GPU:-0}
if [ "$GPU" = "1" ]; then
  DEV=(--device /dev/kfd --device /dev/dri --group-add 993 --group-add 44)
  PLAT=""
else
  DEV=()
  PLAT="cpu"
fi

cmd=(docker run ${DETACH:+-d} --rm --init --name "${PREFIX:-elf}-${NAME:-job}"
  --memory="${MEM:-14G}" --memory-swap="${MEM:-14G}" --cpus="$CPUS" --security-opt seccomp=unconfined
  --user "$(id -u):$(id -g)" "${DEV[@]}"
  -v "$REPO:$COMPAT:ro"
  -v "$REPO:$REPO:ro" "${SHARED[@]}"
  -v "$N:$N:rw" -v "$N:$COMPAT/$REL:rw" -v "$N/tmp:/tmp:rw"
  -v "$DECKS_SRC:$REPO/$DECKS_IN:ro" -v "$DECKS_SRC:$COMPAT/$DECKS_IN:ro"
  -v "$AYDK:$COMPAT/experiments/artmage-parallel-20261110/decks/Artmage.ydk:ro"
  -v "$EXP/runtime-overlay/card-scripts:$A/runtime/card-scripts:ro"
  -v "$EXP/runtime-overlay/locale:$A/runtime/agent/assets/locale:ro"
  -v "$EXP/vocab/code_list-all.txt:$REPO/experiments/meta-opponents-20261107/run-20261107-224631/code_list.txt:ro"
  -v "$PINS:$A/code/artmage_pins.py:ro"
  -v "$EXP/code/artmage_entry.py:$A/code/artmage_entry.py:ro"
  -v "$EXP/code/compat:$A/code/compat:ro"
  -v "$FIXED_SO:$A/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so:ro"
  -v "/home/ubuntu/.local/opt/ygo-ai-univ:/home/ubuntu/.local/opt/ygo-ai-univ:ro"
  "${PASS[@]}" -e JAX_PLATFORMS="$PLAT" -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MALLOC_ARENA_MAX=2
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/cache -e TF_CPP_MIN_LOG_LEVEL=2
  -e JAX_COMPILATION_CACHE_DIR=/tmp/jax-compilation-cache -e JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1
  -e ARTMAGE_PRIVATE_RUNTIME="$A/runtime" -e ARTMAGE_COMPAT_CODE="$A/code/compat" -e ELF_ROOT="$B"
  -e CARD_EXP_ROOT="$EXP" -e CARD_EXP_VOCAB="$EXP/vocab/code_list-all.txt"
  -e DRACOTAIL_ROOT="$DRACOTAIL" -e SKYSTRIKER_ROOT="$SKYSTRIKER"
  -e ARTMAGE_NATIVE_SHA256=4e71e350165f6d44b4491e849c9a0f18a52ef25bbb2cff108ed9e5f30f2e4180
  -e ARTMAGE_CARDS_CDB_SHA256=35dd93dddcf259dc02c4984104c9f3db1185ba7e0399a522287148a255acf048
  -e PYTHONUSERBASE=/home/ubuntu/.local/opt/ygo-ai-univ/container-site/gpu-run/userbase
  -e PYTHONPATH="$A/code/stubs"
  -w "$N"
  rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1
  python3 -B -u "$@")

if [ -n "${DRYRUN:-}" ]; then
  printf '%s\n' "${cmd[@]}"
  exit 0
fi
# 学習前ゲート（2026-12-25）。学習する設定なのに有効な検査証 verify.json がなければ、ここで終わる（終了コード 78。scripts/verify/README.md）。
python3 -I "$REPO/scripts/verify/gate.py" --work "$N" --gpu "$GPU" -- "$@" </dev/null
if [ "${#SHARED[@]}" -gt 0 ] && [ "$GPU" = "1" ]; then
  python3 -I - "$REPO/scripts/verify/gate.py" "$N" "$@" <<'PY'
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('ygo_verify_gate', sys.argv[1])
gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)
work = Path(sys.argv[2]).resolve()
for d in gate.find_runs(sys.argv[3:], work):
    if gate.is_training(gate.P.read_json(d / 'config.json')):
        print(f'[verify-gate] 共有資産ルートへフォールバック中の worktree からは学習を起動できない: {d}（終了コード 78）', file=sys.stderr)
        sys.exit(78)
PY
fi
mkdir -p "$N/tmp/jax-compilation-cache" "$N/tmp/cache"
# 共通リソースガード（2026-12-24）。メモリ・CPU・GPU の合計上限を超えるなら、ここで終わる（終了コード 75、内訳は標準エラー）。
GUARD=$REPO/scripts/docker/resource_guard.py
check=(python3 -I "$GUARD" check --name "${PREFIX:-elf}-${NAME:-job}" --mem "${MEM:-14G}" --cpus "$CPUS" --gpu "$GPU" --pid $$)
if [ -z "${DETACH:-}" ]; then
  "${check[@]}" --foreground </dev/null
  exec "${cmd[@]}"
fi
"${check[@]}" </dev/null
rc=0; "${cmd[@]}" || rc=$?
# docker run -d が戻れば起動の成否は決まっている（成功なら docker ps に出る）ので予約を外す。
# シグナルで切れたとき（128 超）は docker 側で起動が続いているかもしれないので、猶予に任せる。
[ "$rc" -gt 128 ] || python3 -I "$GUARD" release --name "${PREFIX:-elf}-${NAME:-job}" --pid $$ </dev/null || true
exit "$rc"
