#!/usr/bin/env python3
"""コンテナ 1 個のメモリの推移を、ホストから JSONL に記録する（2026-12-25）。読むだけで、起動の可否や対象には関わらない。

コンテナは --rm で終わると cgroup の値も消えるので、実行中に読む。標準ライブラリだけを使う。

  python3 -I scripts/docker/mem_trace.py --container map40b-NAME --out run-x/mem_trace.jsonl --wait 600
  python3 -I scripts/docker/mem_trace.py --cgroup /sys/fs/cgroup/... --out x.jsonl     cgroup を直接指定

1 行 1 件。単位は MiB。読めなかった値は null。
  start    対象、上限（memory.max。上限なしは null）、間隔
  mem      5 秒ごと: unreclaimable = anon + shmem（回収できない分）、current、peak（memory.peak）、events（memory.events）、available（MemAvailable）
  procs    60 秒ごと: 役割別の数と RSS の合計、プロセスごとの RSS。RSS は共有ページを重複して数えるので、合計は使用量と一致しない
           役割: engine = rl_env_worker.py、eval = 評価ワーカー（環境変数 ELF_EVAL_WORKER がある）、main = ほかの python、other = それ以外
  summary  最後に 1 回: 終わった理由（gone = 対象が消えた、stopped = 止められた、duration）、最大・最小、最後に読めた events

最後に読んでから対象が消えるまで（最大で間隔 1 回分）の変化は残らない。OOM で終わったかどうかは、終了コード 137 も合わせて確かめる。
終了コード: 0 = 記録した、2 = 引数の誤り、または対象が見つからない。
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

MIB = 1024 * 1024


def read_text(path):
    try:
        return Path(path).read_text(errors='replace')
    except OSError:
        return ''


def mib(text):
    text = text.strip()
    return round(int(text) / MIB, 1) if text.isdigit() else None


def table(text):
    return {k: int(v) for k, v in re.findall(r'^(\w+) (\d+)$', text, re.M)}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')


def container_cgroup(name, root, proc, docker='docker'):
    """稼働中のコンテナの cgroup。ID で決まるので、同じ名前で作り直されても別のコンテナは追わない。なければ None。"""
    try:
        r = subprocess.run([docker, 'inspect', '--type', 'container', '--format', '{{.Id}} {{.State.Pid}}', name],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return None
    m = re.fullmatch(r'([0-9a-f]{64}) (\d+)', r.stdout.strip())
    if r.returncode or not m or m[2] == '0':
        return None
    path = root / f'system.slice/docker-{m[1]}.scope'
    if path.is_dir():
        return path
    rel = read_text(proc / m[2] / 'cgroup').strip().rpartition('::')[2].strip('/')
    return root / rel if m[1] in rel and (root / rel).is_dir() else None


def sample(cgroup, meminfo):
    """mem の 1 件。対象が消えていれば None。権限エラー等は上位へ送出する。"""
    try:
        current = mib((cgroup / 'memory.current').read_text(errors='replace'))
    except (FileNotFoundError, ProcessLookupError):
        return None
    if current is None:
        return None
    stat = table(read_text(cgroup / 'memory.stat'))
    anon, shmem = (stat[k] / MIB if k in stat else None for k in ('anon', 'shmem'))
    m = re.search(r'^MemAvailable:\s+(\d+) kB', read_text(meminfo), re.M)
    return dict(event='mem', time=now(), anon=anon and round(anon, 1), shmem=shmem and round(shmem, 1),
                unreclaimable=None if None in (anon, shmem) else round(anon + shmem, 1), current=current,
                peak=mib(read_text(cgroup / 'memory.peak')), events=table(read_text(cgroup / 'memory.events')) or None,
                available=round(int(m[1]) / 1024, 1) if m else None)


def role_of(argv, environ):
    if any(os.path.basename(a) == 'rl_env_worker.py' for a in argv):
        return 'engine'  # 評価ワーカーの下でも、エンジンはエンジンとして数える（環境変数は引き継がれるので先に見る）
    if any(e.startswith('ELF_EVAL_WORKER=') for e in environ):
        return 'eval'
    return 'main' if re.match(r'python', os.path.basename(argv[0])) else 'other'


def processes(cgroup, proc):
    """procs の 1 件。環境変数は役割を見分けるためだけに読み、記録しない。"""
    rows, roles = [], {}
    for pid in sorted({p for f in cgroup.rglob('cgroup.procs') for p in read_text(f).split()}, key=int):
        status = dict(re.findall(r'^(\w+):\s+(\d+)', read_text(proc / pid / 'status'), re.M))
        argv = read_text(proc / pid / 'cmdline').split('\0')
        if 'VmRSS' not in status or not argv[0]:
            continue  # 読む間に終わったプロセス
        role = role_of(argv, read_text(proc / pid / 'environ').split('\0'))
        rss = int(status['VmRSS']) / 1024
        rows.append(dict(pid=int(pid), ppid=int(status.get('PPid', 0)), role=role, rss=round(rss, 1),
                         rss_anon=round(int(status.get('RssAnon', 0)) / 1024, 1)))
        r = roles.setdefault(role, dict(n=0, rss=0.0))
        r['n'], r['rss'] = r['n'] + 1, round(r['rss'] + rss, 1)
    return dict(event='procs', time=now(), roles=roles, processes=rows)


def trace(cgroup, write, stop, interval=5.0, proc_interval=60.0, duration=None, meminfo='/proc/meminfo', proc=Path('/proc'), target=None):
    limit = mib(read_text(cgroup / 'memory.max'))
    write(dict(event='start', time=now(), unit='MiB', target=target, cgroup=str(cgroup), limit=limit, interval=interval, proc_interval=proc_interval))
    best = dict(max_unreclaimable=None, max_current=None, max_peak=None, min_available=None)
    events, roles, n, reason = None, {}, 0, None
    begin = time.monotonic()
    next_mem, next_procs = begin, begin
    while reason is None:
        row = sample(cgroup, meminfo)
        if row is None:
            reason = 'gone'
            break
        write(row)
        n, events = n + 1, row['events'] or events
        for key in best:
            how, _, field = key.partition('_')
            seen = [x for x in (best[key], row[field]) if x is not None]
            best[key] = (max if how == 'max' else min)(seen) if seen else None
        if time.monotonic() >= next_procs:
            p = processes(cgroup, proc)
            write(p)
            for role, r in p['roles'].items():
                roles[role] = max(roles.get(role, 0), r['rss'])
            next_procs = max(next_procs + proc_interval, time.monotonic())
        next_mem = max(next_mem + interval, time.monotonic())  # 遅れたら、取り戻そうとして続けて読まない
        if duration is not None and next_mem - begin > duration:
            reason = 'duration'
        elif stop.wait(max(0, next_mem - time.monotonic())):
            reason = 'stopped'
    pct = round(100 * best['max_unreclaimable'] / limit, 1) if limit and best['max_unreclaimable'] is not None else None
    out = dict(event='summary', time=now(), reason=reason, samples=n, limit=limit, **best, max_unreclaimable_pct=pct, events=events, max_role_rss=roles)
    write(out)
    return out


def positive(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('0 より大きい数')
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    t = p.add_mutually_exclusive_group(required=True)
    t.add_argument('--container', help='コンテナ名（<PREFIX>-<NAME>）')
    t.add_argument('--cgroup', type=Path)
    p.add_argument('--out', type=Path, required=True, help='JSONL（追記する）')
    p.add_argument('--interval', type=positive, default=5.0)
    p.add_argument('--proc-interval', type=positive, default=60.0)
    p.add_argument('--wait', type=positive, default=None, help='対象が現れるまで待つ秒数')
    p.add_argument('--duration', type=positive, default=None, help='この秒数で終える（既定: 対象が消えるまで）')
    p.add_argument('--cgroup-root', type=Path, default=Path('/sys/fs/cgroup'))
    p.add_argument('--proc', type=Path, default=Path('/proc'))
    a = p.parse_args(argv)
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    deadline = time.monotonic() + (a.wait or 0)
    while True:
        try:
            cgroup = a.cgroup if a.cgroup else container_cgroup(a.container, a.cgroup_root, a.proc)
        except OSError as e:
            print(f'[mem-trace] docker を呼べない: {e}', file=sys.stderr)
            return 2
        if cgroup and (cgroup / 'memory.current').is_file():
            break
        if time.monotonic() >= deadline or stop.wait(1):
            print(f'[mem-trace] 稼働中の対象が見つからない: {a.container or a.cgroup}', file=sys.stderr)
            return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'a') as f:
        def write(row):
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
        trace(cgroup, write, stop, a.interval, a.proc_interval, a.duration, a.proc / 'meminfo', a.proc, a.container)
    return 0


if __name__ == '__main__':
    sys.exit(main())
