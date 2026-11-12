#!/usr/bin/env bash
# Build the native variants of the GPU run's private runtime (Linux x86_64, CPython 3.12 for the rocm/jax container,
# conda-forge GCC 11; same sources and libraries as the CPU run's runtime).
#
#   build_runtime.sh production   patched source, no test hooks -> runtime/agent/ygoenv/ygoenv/ygopro/ (used by the run)
#   build_runtime.sh testhooks    patched source + -DARTMAGE_TEST_HOOKS -> reference/natives/testhooks/ (tests only)
#   build_runtime.sh unpatched    original ygopro.h/.cpp of evaluation/opponent-article-basics-20261108 ->
#                                 reference/natives/unpatched/ (equivalence check of the rebuild only)
#   build_runtime.sh trees        loadable runtime trees for the reference natives under reference/runtimes/
#
# The environment (ARTMAGE_BUILD_ENV, default ~/.local/opt/ygo-ai-univ/env310) provides python 3.10, cmake, ninja,
# pybind11, lua 5.4, glog, gflags, sqlite, libunwind and gcc/g++ 11 (conda-forge). Nothing outside this directory
# and that environment is written.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
ENV=${ARTMAGE_BUILD_ENV:-$HOME/.local/opt/ygo-ai-univ/env312build}
export PATH="$ENV/bin:$PATH" CC="$ENV/bin/x86_64-conda-linux-gnu-gcc" CXX="$ENV/bin/x86_64-conda-linux-gnu-g++"
RT="$HERE/runtime"
SO=ygopro_ygoenv$("$ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH="$ENV"
        -DPython3_EXECUTABLE="$ENV/bin/python")

build() {  # source_dir build_dir out_dir [extra cmake args]
  local src=$1 bld=$2 out=$3; shift 3
  rm -rf "$bld"
  mkdir -p "$out"
  cmake -S "$src" -B "$bld" "${COMMON[@]}" -DARTMAGE_NATIVE_OUT="$out" "$@" >"$bld.cmake.log" 2>&1 || { tail -30 "$bld.cmake.log"; exit 1; }
  nice -n 10 cmake --build "$bld" -j "${JOBS:-6}" >"$bld.build.log" 2>&1 || { grep -m3 -A12 error "$bld.build.log"; exit 1; }
  sha256sum "$out/$SO"
}

tree() {  # name native_path
  local dst="$HERE/reference/runtimes/$1"
  rm -rf "$dst"
  mkdir -p "$dst"
  cp -a "$RT/agent" "$dst/agent"
  rm -f "$dst/agent/ygoenv/ygoenv/ygopro/$SO"
  cp "$2" "$dst/agent/ygoenv/ygoenv/ygopro/$SO"
  ln -s ../../../runtime/card-scripts "$dst/card-scripts"
  echo "$dst"
}

case "${1:-production}" in
  production) build "$RT" "$RT/build-production" "$RT/agent/ygoenv/ygoenv/ygopro" ;;
  testhooks) build "$RT" "$RT/build-testhooks" "$HERE/reference/natives/testhooks" -DCMAKE_CXX_FLAGS=-DARTMAGE_TEST_HOOKS ;;
  unpatched)
    SRC="$HERE/reference/src-unpatched"
    rm -rf "$SRC"
    mkdir -p "$SRC/agent"
    cp -a "$RT/CMakeLists.txt" "$RT/core" "$RT/fmt" "$RT/sqlitecpp" "$RT/unordered-dense" "$RT/include" "$RT/effect_checks.h" "$SRC/"
    cp -a "$RT/agent/ygoenv" "$SRC/agent/ygoenv"
    ORIG="$REPO/evaluation/opponent-article-basics-20261108/runtime/agent/ygoenv/ygoenv/ygopro"
    cp "$ORIG/ygopro.h" "$ORIG/ygopro.cpp" "$SRC/agent/ygoenv/ygoenv/ygopro/"
    rm -f "$SRC/agent/ygoenv/ygoenv/ygopro/$SO"
    build "$SRC" "$SRC/build" "$HERE/reference/natives/unpatched"
    ;;
  trees)
    tree old-home "$REPO/evaluation/opponent-article-basics-20261108/runtime/agent/ygoenv/ygoenv/ygopro/$SO"
    tree unpatched "$HERE/reference/natives/unpatched/$SO"
    tree testhooks "$HERE/reference/natives/testhooks/$SO"
    ;;
  *) sed -n 2,13p "$0"; exit 2 ;;
esac
