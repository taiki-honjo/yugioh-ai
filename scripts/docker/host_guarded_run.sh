#!/usr/bin/env bash
# ホスト上の重い処理を、共通リソースガードの確認後に、T3 と別の ygo-work.slice でメモリ・CPU 上限付きで動かす（2026-12-24）。
#
# 使い方:
#   [NAME=<名前>] [MEM=3500M] [CPUS=4] [GPU=1] [DETACH=1] [PASS_ENV="A B"] [DRYRUN=1] scripts/docker/host_guarded_run.sh <コマンド> <引数...>
#
#   既定      前面で動かす（scope）。環境変数・標準入出力・終了コードはそのまま。
#   DETACH=1  service として裏で動かす（長時間ジョブ用）。環境変数は PATH と PASS_ENV の分だけ渡る。
#             ログ: journalctl --user -u <ユニット名>  終了状態: systemctl --user status <ユニット名>
#   上限を超えると、このジョブだけが終了する（スワップは使わない）。
#   docker の起動には使わない（コンテナは system.slice に入り、ここの上限が効かない）。train_container.sh などを直接呼ぶ。
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: [NAME=] [MEM=] [CPUS=] [DETACH=1] $0 <command> [args...]" >&2; exit 2; }
if [ "$(basename -- "$1")" = docker ]; then
  echo "docker はこのラッパーの上限の外で動く。train_container.sh / probe_container.sh を使う" >&2; exit 2
fi
GUARD=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/resource_guard.py
MEM=${MEM:-3500M} CPUS=${CPUS:-4} GPU=${GPU:-0}
NAME=${NAME:-job}
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "NAME は英数字と _ . - だけ: $NAME" >&2; exit 2; }
KIND=scope; [ -z "${DETACH:-}" ] || KIND=service
PRE=ygowork-; [ "$GPU" != 1 ] || PRE=ygogpuwork-  # resource_guard.py はこの頭で GPU ジョブを見分ける
UNIT="$PRE$NAME-$$.$KIND"
LIMITS=$(python3 -I "$GUARD" systemd-limits "$MEM" "$CPUS" </dev/null)
read -r BYTES QUOTA <<<"$LIMITS"

cmd=(systemd-run --user --quiet --slice=ygo-work.slice --unit="$UNIT" --expand-environment=no
  -p MemoryMax="$BYTES" -p MemorySwapMax=0 -p CPUQuota="$QUOTA" -p OOMPolicy=kill)
if [ -n "${DETACH:-}" ]; then
  cmd+=(--same-dir --service-type=exec --setenv=PATH)
  for v in ${PASS_ENV:-}; do [ -z "${!v+x}" ] || cmd+=(--setenv="$v"); done
else
  cmd+=(--scope)
fi
cmd+=(-- "$@")
if [ -n "${DRYRUN:-}" ]; then
  printf '%s\n' "${cmd[@]}"
  exit 0
fi
check=(python3 -I "$GUARD" check --kind host --name "$UNIT" --mem "$MEM" --cpus "$CPUS" --gpu "$GPU" --pid $$)
if [ -z "${DETACH:-}" ]; then
  "${check[@]}" --foreground </dev/null
  exec "${cmd[@]}"
fi
"${check[@]}" </dev/null
echo "unit: $UNIT" >&2
rc=0; "${cmd[@]}" || rc=$?
# 起動の成否が決まったので予約を外す。シグナルで切れたとき（128 超）は起動が続いているかもしれないので、猶予に任せる。
[ "$rc" -gt 128 ] || python3 -I "$GUARD" release --name "$UNIT" --pid $$ </dev/null || true
exit "$rc"
