#!/bin/bash
# 2026-12-16 copy for experiments/elfnotes-unified-sft-20261216 (user: 「まずAを行う」 = SFT + distill from s0240 on the unified 2026-12-15 demos):
#   writable root = this folder, container prefix us1216-, engine decks folder = assets/deck/engine-decks-20261215
#   (= sacred-beasts-ai-20261212/engine-decks except ElfnotesKewlTune.ydk: -1 キラーチューン・プレイリスト 40847034, +1 幽鬼うさぎ 59438930).
# 2026-12-14 copy for experiments/training-ab-20261214 (step 0 of docs/claude-training-ab-context-2026-12-14.md; user: 「ステップ0から始めて」): writable root = this folder, container prefix ab1214-.
# 2026-12-13 training-speedup checks (user: 「自分はよくわからないので確かめてみて」 on docs/claude-training-efficiency-proposals-2026-12-13.md):
# = four-deck-rl-20261129/code/docker-sb.sh with this experiment as the writable root.
# docker-sb.sh (2026-12-13, user: 「これから対戦する全てのデッキで入れる」 = 三幻魔 as an opponent of every learner from now on):
#   docker-mixia.sh with the engine decks folder = sacred-beasts-ai-20261212/engine-decks (engine-decks-20261208 + SacredBeasts.ydk)
#   and the race-declaration training native announce-race-native-20261211/train/native (sha 4e71e350…; same obs/choices for old decks).
# 2026-11-29 four-deck RL runner (Clown / Elfnotes learners vs Clown, Elfnotes, new Dracotail, new Artmage), copied from
# dracotail-ai-20261128/code/docker-newartmage.sh. Origin: 2026-11-28 Dracotail (December-4 list) runner = card-expansion-20261119/code/docker.sh (all-card vocab, CAP 20000) plus:
#   the new deck assets/deck/opponents-20261128/BrandedDracotail.ydk mounted as the engine deck, this root writable.
# docker-newartmage.sh (2026-11-29): also mounts the new Artmage list (assets/deck/opponents-20261128/Artmage.ydk) as the
#   engine/deck_copy Artmage deck plus artmage-ai-20261128/code/artmage_pins.py, so the Artmage opponent plays the new list.
# Usage: [GPU=1] [DETACH=1] [NAME=x] code/docker.sh <script> <args>
# Mounts runtime-overlay/{card-scripts,locale}, vocab/code_list-all.txt, and expanded model code read-only
# over the legacy runtime paths inside the container without modifying any original files on disk.
# docker-alldecks.sh (2026-12-06, user: 「全部のデッキと対戦して学習して欲しかった」): same, but the whole engine decks folder is
#   replaced by lddm-ai-20261205/engine-decks/ (identical new-list Artmage/BrandedDracotail + Clown/Elfnotes/SkyStriker +
#   LightDarkDarkMagician.ydk), so LDDM can be an opponent.
# docker-mixia.sh (2026-12-12, Elfnotes random-hand run): docker-alldecks.sh with the engine decks folder =
#   assets/deck/engine-decks-20261208 (BrandedDracotail = the Mixia list of adopted Dracotail s0130; other files identical).
set -euo pipefail
REPO=/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai
COMPAT=/home/hatk8/projects/yugioh-ai
A=$REPO/experiments/artmage-autonomous-university-gpu-20261112
B=$REPO/experiments/newdecks-rl-20261116
EXP=$REPO/experiments/card-expansion-20261119
N=$REPO/experiments/elfnotes-unified-sft-20261216
YDK=$REPO/assets/deck/opponents-20261128/BrandedDracotail.ydk
AYDK=$REPO/assets/deck/opponents-20261128/Artmage.ydk
DECKS=experiments/meta-opponents-20261107/run-20261107-224631/decks
FIXED_SO=$REPO/experiments/announce-race-native-20261211/train/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so
SBDECKS=$REPO/assets/deck/engine-decks-20261215

CPUS=${CPUS:-4}
GPU=${GPU:-0}
if [ "$GPU" = "1" ]; then
  DEV="--device /dev/kfd --device /dev/dri --group-add 993 --group-add 44"
  PLAT=""
else
  DEV=""
  PLAT="cpu"
fi

mkdir -p "$N/tmp/jax-compilation-cache" "$N/tmp/cache"

exec docker run ${DETACH:+-d} --rm --init --name "us1216-${NAME:-job}" \
  --memory=${MEM:-14G} --memory-swap=${MEM:-14G} --cpus="$CPUS" --security-opt seccomp=unconfined \
  --user "$(id -u):$(id -g)" $DEV \
  -v "$REPO:$COMPAT:ro" \
  -v "$REPO:$REPO:ro" \
  -v "$N:$N:rw" -v "$N:$COMPAT/experiments/elfnotes-unified-sft-20261216:rw" -v "$N/tmp:/tmp:rw" \
  -v "$SBDECKS:$REPO/$DECKS:ro" -v "$SBDECKS:$COMPAT/$DECKS:ro" \
  -v "$AYDK:$COMPAT/experiments/artmage-parallel-20261110/decks/Artmage.ydk:ro" \
  -v "$EXP/runtime-overlay/card-scripts:$A/runtime/card-scripts:ro" \
  -v "$EXP/runtime-overlay/locale:$A/runtime/agent/assets/locale:ro" \
  -v "$EXP/vocab/code_list-all.txt:$REPO/experiments/meta-opponents-20261107/run-20261107-224631/code_list.txt:ro" \
  -v "$REPO/experiments/artmage-ai-20261128/code/artmage_pins.py:$A/code/artmage_pins.py:ro" \
  -v "$EXP/code/artmage_entry.py:$A/code/artmage_entry.py:ro" \
  -v "$EXP/code/compat:$A/code/compat:ro" \
  -v "$FIXED_SO:$A/runtime/agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so:ro" \
  -v "/home/ubuntu/.local/opt/ygo-ai-univ:/home/ubuntu/.local/opt/ygo-ai-univ:ro" \
  -e BENCH_WINDOWS -e BENCH_IMIT -e JAX_PLATFORMS="$PLAT" -e XLA_PYTHON_CLIENT_PREALLOCATE=false -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MALLOC_ARENA_MAX=2 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/cache -e TF_CPP_MIN_LOG_LEVEL=2 \
  -e JAX_COMPILATION_CACHE_DIR=/tmp/jax-compilation-cache -e JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1 \
  -e ARTMAGE_PRIVATE_RUNTIME="$A/runtime" -e ARTMAGE_COMPAT_CODE="$A/code/compat" -e ELF_ROOT="$B" \
  -e CARD_EXP_ROOT="$EXP" -e CARD_EXP_VOCAB="$EXP/vocab/code_list-all.txt" \
  -e DRACOTAIL_ROOT="$REPO/experiments/dracotail-ai-20261128" -e SKYSTRIKER_ROOT="$REPO/experiments/skystriker-ai-20261115" \
  -e ARTMAGE_NATIVE_SHA256=4e71e350165f6d44b4491e849c9a0f18a52ef25bbb2cff108ed9e5f30f2e4180 \
  -e ARTMAGE_CARDS_CDB_SHA256=35dd93dddcf259dc02c4984104c9f3db1185ba7e0399a522287148a255acf048 \
  -e PYTHONUSERBASE=/home/ubuntu/.local/opt/ygo-ai-univ/container-site/gpu-run/userbase \
  -e PYTHONPATH="$A/code/stubs" \
  -w "$N" \
  rocm/jax:rocm10.1.0_ubuntu24.04_py3.12_jax_release_0.11.1 \
  python3 -B -u "$@"
