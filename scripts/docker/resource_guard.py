#!/usr/bin/env python3
"""スレッド横断の共通リソースガード（2026-12-24）。

train_container.sh・probe_container.sh・host_guarded_run.sh が、重い処理を起動する直前に `check` を呼ぶ。
排他ロックの中で「現状確認 → 判定 → 予約 → 記録」を行い、許可なら 0、拒否なら 75 で終わる（確認できないときも拒否）。
標準出力は呼び出し元（docker の出力）のものなので、check は標準エラーにだけ書く。

  resource_guard.py status [--json] [--record]   いまの内訳（--record は観測ログにも 1 行残す）
  resource_guard.py history [-n 20]              観測ログの一覧（ジョブ側とエージェント側のどちらが増えたか）
  resource_guard.py check --name N --mem 3500M --cpus 4 [--gpu 1] [--kind container|host] --pid PID [--foreground]
  resource_guard.py release --name N --pid PID   起動の成否が分かった後に予約を外す

予約は、起動した実体（コンテナ・ユニット）が見えるか、release されるまで残る。起動元が生きている間は時間では消えない。
起動元が release せずに消えたとき:
  --foreground（起動元がそのまま docker run / systemd-run --scope になる）: 起動処理中（created）のコンテナもなければ、終わったとみなして外す
  それ以外（DETACH）: docker 側で起動が続いている可能性があるので、気づいてから TTL_SEC の間は残す

計算式（MiB）。「使用量」はファイルキャッシュを除いた cgroup の値で、MemAvailable から既に引かれている分に当たる。
  起動後の空き = MemAvailable − Σ max(0, 上限 − 使用量) − Σ 未起動の予約 − 新規要求   ≥ MIN_FREE
  予約の合計   = Σ max(上限, 使用量) + Σ 未起動の予約 + 新規要求
                 ≤ MemTotal − MIN_FREE − max(実測の常駐消費, RESIDENT_FLOOR)
  実測の常駐消費 = MemTotal − MemAvailable − Σ 使用量（アリーナ・rag-*・エージェント・OS）
常駐消費が RESIDENT_FLOOR 以上なら 2 つは同じ条件になる。後者は、エージェントがたまたま小さい時の取り過ぎを防ぐ。

設定（環境変数）: YGO_GUARD_MIN_FREE_MIB=4096  YGO_GUARD_RESIDENT_FLOOR_MIB=3072  YGO_GUARD_GPU_SIDE_MEM_MIB=3500
  YGO_GUARD_GPU_SIDE_CPUS=4  YGO_GUARD_TTL_SEC=60（起動元が消えた予約の猶予）  YGO_GUARD_UNLIMITED_ASSUME_MIB=14336（--memory のない作業コンテナの見込み）
  YGO_GUARD_LOCK_TIMEOUT_SEC=90  YGO_GUARD_LOG_MAX_BYTES=5242880
  既定より緩い値（最低空き・常駐の下限・猶予・見込みを小さく、GPU 並行の上限を大きく）は拒否する。認めるのはテストのときだけ。
テスト用: YGO_GUARD_STATE_DIR（専用の状態フォルダ。これがあるときだけ、下の 3 つの差し込みと緩い値を認める）  YGO_GUARD_LOG_DIR
  YGO_GUARD_MEMINFO  YGO_GUARD_CGROUP_ROOT  YGO_GUARD_DOCKER
"""
import argparse
import contextlib
import datetime
from decimal import Decimal
import fcntl
import json
import math
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
import time

MIB = 1024 * 1024
REFUSED = 75  # EX_TEMPFAIL
UID = os.getuid()
ARENA_NAME = r'ygo-duel-arena-\d+'  # duel_arena/run_arena.sh（末尾はポート番号）
SERVICE_PREFIXES = ('rag-langfuse-', 'rag_project-')  # 常駐の compose プロジェクト
GPU_UNIT_PREFIX = 'ygogpuwork-'  # host_guarded_run.sh GPU=1。GPU なしは ygowork-<NAME> なので、NAME では作れない
SAMPLE_TRIES, SAMPLE_DRIFT = 4, 256  # 測る間に MemAvailable がこれ（MiB）より動いたら測り直す


class GuardError(Exception):
    """状態を確認できない。起動は拒否する。"""


def testing():
    """テスト用の差し込みと緩い設定を認めるか。専用の状態フォルダがあるときだけ（本番の場所を指しても認めない）。"""
    override = os.environ.get('YGO_GUARD_STATE_DIR')
    return bool(override) and Path(override).resolve() != default_state_dir().resolve()


def setting(name, default, loose=None):
    """loose は保護が緩む向き（'<' = 既定より小さい値、'>' = 大きい値）。その向きの値はテストのときだけ受け付ける。"""
    raw = os.environ.get('YGO_GUARD_' + name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise GuardError(f'YGO_GUARD_{name} が不正: {raw!r}')
    if (loose == '<' and value < default or loose == '>' and value > default) and not testing():
        raise GuardError(f'YGO_GUARD_{name}={raw} は既定 {default} より緩いので認めない（厳しくする値だけ指定できる）')
    return value


def settings():
    fakes = [n for n in ('YGO_GUARD_MEMINFO', 'YGO_GUARD_CGROUP_ROOT', 'YGO_GUARD_DOCKER') if n in os.environ]
    if fakes and not testing():
        raise GuardError(f'{"、".join(fakes)} はテスト用（YGO_GUARD_STATE_DIR で専用の場所を指定したときだけ使える）')
    return dict(min_free=setting('MIN_FREE_MIB', 4096, '<'), resident_floor=setting('RESIDENT_FLOOR_MIB', 3072, '<'),
                side_mem=setting('GPU_SIDE_MEM_MIB', 3500, '>'), side_cpus=setting('GPU_SIDE_CPUS', 4, '>'),
                ttl=setting('TTL_SEC', 60, '<'), unlimited=setting('UNLIMITED_ASSUME_MIB', 14336, '<'))


def default_state_dir():
    # XDG_RUNTIME_DIR は見ない。設定の有無が起動元で違うと、別々のロックを取って排他にならないため。
    run = Path(f'/run/user/{UID}')
    return run / 'ygo-resource-guard' if run.is_dir() else Path(f'/tmp/ygo-resource-guard-{UID}')


def state_dir():
    override = os.environ.get('YGO_GUARD_STATE_DIR')
    return Path(override) if override else default_state_dir()


def log_path():
    base = os.environ.get('YGO_GUARD_LOG_DIR') or Path(pwd.getpwuid(UID).pw_dir) / '.local/state/ygo-resource-guard'
    return Path(base) / 'memory.jsonl'


def cgroup_root():
    return Path(os.environ.get('YGO_GUARD_CGROUP_ROOT', '/sys/fs/cgroup'))


def parse_mem(text):
    """docker の --memory と同じ書き方（3500M・26G・3.5g・バイト数）を MiB にする。"""
    m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*([bkmgt]?)(?:i?b)?', str(text).strip().lower())
    if not m:
        raise GuardError(f'メモリの指定を読めない: {text!r}')
    mib = float(m[1]) * {'': 1, 'b': 1, 'k': 1024, 'm': MIB, 'g': 1024 * MIB, 't': MIB * MIB}[m[2]] / MIB
    if mib <= 0:
        raise GuardError(f'メモリ上限なし（{text}）の起動は認めない')
    return mib


def parse_cpus(text):
    try:
        cpus = float(text)
    except ValueError:
        cpus = math.nan
    if not math.isfinite(cpus) or cpus <= 0:
        raise GuardError(f'CPU の指定が不正、または上限なし: {text!r}')
    return cpus


def quota_percent(text):
    """systemd の CPUQuota は整数 % なので切り上げる。判定にも同じ値を使う。Decimal なのは 1.1 * 100 が 110.00…01 になるため。"""
    parse_cpus(text)
    return math.ceil(Decimal(text.strip()) * 100)


# ---- 現状の読み取り -------------------------------------------------------------------------------------------------

def read_text(path):
    try:
        return Path(path).read_text()
    except (OSError, UnicodeDecodeError):
        return ''


def meminfo():
    rows = dict(re.findall(r'^(\w+):\s+(\d+) kB', read_text(os.environ.get('YGO_GUARD_MEMINFO', '/proc/meminfo')), re.M))
    try:
        return int(rows['MemTotal']) / 1024, int(rows['MemAvailable']) / 1024
    except KeyError as e:
        raise GuardError(f'meminfo に {e} がない')


def cgroup_used(path):
    """回収できるファイルキャッシュ（MemAvailable に含まれる）を除いた使用量。読めなければ 0（= 上限まで増えるとみなす）。"""
    current = read_text(path / 'memory.current').strip()
    if not current.isdigit():
        return 0.0
    stat = dict(re.findall(r'^(\w+) (\d+)$', read_text(path / 'memory.stat'), re.M))
    cache = sum(int(stat.get(k, 0)) for k in ('active_file', 'inactive_file', 'slab_reclaimable'))
    return max(0, int(current) - cache) / MIB


def docker(*args):
    cmd = [os.environ.get('YGO_GUARD_DOCKER', 'docker'), *args]
    try:
        return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GuardError(f'docker の状態を確認できない: {e}')


def docker_containers(cfg):
    """稼働中の全コンテナ。inspect が失敗・欠落・余剰・不正JSONなら ps からやり直し、そろわなければ拒否。"""
    last_err = ''
    for attempt in range(3):
        if attempt:
            time.sleep(0.2)
        ps = docker('ps', '-q', '--no-trunc')
        if ps.returncode:
            raise GuardError(f'docker ps が失敗: {ps.stderr.strip()}')
        ids = ps.stdout.split()
        if not ids:
            return []
        ins = docker('inspect', *ids)
        try:
            rows = json.loads(ins.stdout or '[]')
            if not isinstance(rows, list):
                raise TypeError('inspect output is not a list')
            got_ids = [r['Id'] for r in rows]
            id_set = set(ids)
            got_set = set(got_ids)
            missing = id_set - got_set
            extra = got_set - id_set
            if not ins.returncode and not missing and not extra and len(got_ids) == len(ids):
                return [container_row(r, cfg) for r in rows]
            last_err = (f'終了コード {ins.returncode}、稼働中 {len(ids)} 件に対し 欠落 {len(missing)} 件・余剰 {len(extra)} 件'
                        f' {ins.stderr.strip()[:200]}')
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            last_err = f'出力を読めない: {e!r}'
    raise GuardError(f'docker inspect が失敗: {last_err}')


def starting_containers():
    """作成済みで、まだ動いていないコンテナの名前（docker run の途中）。"""
    ps = docker('ps', '-a', '--no-trunc', '--filter', 'status=created', '--format', '{{.Names}}')
    if ps.returncode:
        raise GuardError(f'docker ps が失敗: {ps.stderr.strip()}')
    return set(ps.stdout.split())


def utc_seconds(text):
    """docker の時刻（UTC、小数秒付き）。マイクロ秒精度で返す。読めなければ None。"""
    m = re.match(r'^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})$', str(text).strip())
    if not m:
        return None
    base, frac, tz = m.groups()
    micro = (frac or '0').ljust(6, '0')[:6]
    tz = '+00:00' if tz == 'Z' else tz
    try:
        return datetime.datetime.fromisoformat(f'{base}.{micro}{tz}').timestamp()
    except ValueError:
        return None


def container_row(r, cfg):
    host, conf = r['HostConfig'], r['Config']
    name, labels = r['Name'].lstrip('/'), conf.get('Labels') or {}
    cmd = conf.get('Cmd') or []
    limit = (host.get('Memory') or 0) / MIB
    if host.get('NanoCpus'):
        cpus = host['NanoCpus'] / 1e9
    elif (host.get('CpuQuota') or 0) > 0:
        cpus = host['CpuQuota'] / (host.get('CpuPeriod') or 100000)
    else:
        cpus = None
    # Privileged は全デバイスが見えるので GPU ありとみなす。GPU 付きは絶対に常駐扱いにしない。
    gpu = bool(host.get('Privileged') or host.get('DeviceRequests')) or any(
        d.get('PathOnHost', '').startswith(('/dev/kfd', '/dev/dri', '/dev/nvidia')) for d in host.get('Devices') or [])
    # 常駐は確認済みの識別子かつ非 GPU のみ（使用量は MemAvailable に出ている）。知らないコンテナは作業ジョブとして数える。
    service = not gpu and name.startswith(SERVICE_PREFIXES) and 'com.docker.compose.project' in labels
    arena = not gpu and bool(re.fullmatch(ARENA_NAME, name)) and 'duel_arena.server' in cmd
    role = 'resident' if arena or service else 'job'
    path = cgroup_root() / f'system.slice/docker-{r["Id"]}.scope'
    if not path.is_dir():
        rel = read_text(f'/proc/{r["State"]["Pid"]}/cgroup').strip().rpartition('::')[2]
        path = cgroup_root() / rel.lstrip('/') if rel.strip('/') else path
    return dict(kind='container', name=name, role=role, gpu=gpu, limit=limit or cfg['unlimited'], unlimited=not limit,
                cpus=cpus, used=cgroup_used(path), launcher=False, path=path, created=utc_seconds(r.get('Created')))


def user_manager():
    return cgroup_root() / f'user.slice/user-{UID}.slice/user@{UID}.service'


def host_jobs(cfg, own_pid):
    """systemd --user のうち、メモリ上限のあるユニットと ygo-work.slice の中のユニット。T3 自身のユニットは除く。"""
    own = read_text(f'/proc/{own_pid}/cgroup').strip().rpartition('::')[2] if own_pid else ''
    rows = []
    for top, dirs, _ in os.walk(user_manager()):
        path = Path(top)
        if path == user_manager() or path.suffix not in ('.service', '.scope'):
            continue
        dirs.clear()  # ユニットの中の子 cgroup は二重に数えない
        raw = read_text(path / 'memory.max').strip()
        if path.name.startswith('t3code') or not (raw.isdigit() or path.parent.name == 'ygo-work.slice'):
            continue
        if 'populated 0' in read_text(path / 'cgroup.events'):
            continue
        quota = read_text(path / 'cpu.max').split()
        cpus = int(quota[0]) / int(quota[1]) if len(quota) == 2 and quota[0].isdigit() else None
        pids = [p for sub in path.rglob('cgroup.procs') for p in read_text(sub).split()]
        # docker を呼んで待つだけの薄いラッパーユニットのみ並行上限から外す（ygo-work.slice や他プロセス同居ユニットは常に計上）。
        comms = {read_text(f'/proc/{p}/comm').strip() for p in pids} - {''}
        launcher = own.endswith('/' + path.name) or (
            path.parent.name != 'ygo-work.slice' and 'docker' in comms and comms <= {'docker', 'sh', 'bash', 'dash', 'sleep'}
        )
        rows.append(dict(kind='host', name=path.name, role='job', gpu=path.name.startswith(GPU_UNIT_PREFIX),
                         limit=int(raw) / MIB if raw.isdigit() else cfg['unlimited'], unlimited=not raw.isdigit(),
                         cpus=cpus, used=cgroup_used(path), launcher=launcher, path=path))
    return rows


def agent_family(argv, comm):
    names = [os.path.basename(a) for a in argv[:2]] + [comm]
    if names[0] not in ('node', 'bun', 'python3', 'python'):
        names = [names[0], comm]
    for n in names:
        for family, pat in (('claude', r'claude'), ('codex', r'codex'), ('t3code', r't3(code)?'), ('antigravity', r'agy|antigravity')):
            if re.fullmatch(rf'({pat})([-.].*)?', n):
                return family
    return None


def agents():
    """エージェント本体の RSS（共有ページは重複して数える）と、配下も含む T3 の cgroup の使用量。"""
    rss = {}
    page = os.sysconf('SC_PAGE_SIZE')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            family = agent_family(argv, read_text(p / 'comm').strip()) if argv[0] else None
            if family:
                row = rss.setdefault(family, dict(processes=0, rss=0.0))
                row['processes'] += 1
                row['rss'] += int((p / 'statm').read_text().split()[1]) * page / MIB
        except (OSError, IndexError, ValueError):
            continue  # 読む間に終わったプロセス
    app = user_manager() / 'app.slice'
    return dict(rss=rss, cgroup_used={n: cgroup_used(app / n) for n in ('t3code.service', 'app-t3code.slice') if (app / n).is_dir()})


# ---- ロックと予約 ---------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def locked():
    d = state_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if d.stat().st_uid != UID:
        raise GuardError(f'{d} の所有者が違う')
    deadline = time.monotonic() + setting('LOCK_TIMEOUT_SEC', 90)
    with open(d / 'lock', 'a') as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise GuardError('ほかの起動チェックが終わらず、ロックを取れない')
                time.sleep(0.05)
        yield


def proc_start(pid):
    """プロセスの開始時刻。番号の使い回しを見分ける。終了済み（ゾンビを含む）なら None。"""
    tail = read_text(f'/proc/{pid}/stat').rpartition(')')[2].split()
    return tail[19] if len(tail) > 19 and tail[0] not in 'ZX' else None


def reservation_path(name, pid):
    return state_dir() / f'{re.sub(r"[^\w.-]", "_", name)}.{pid}.reservation.json'


def write_json(path, row):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    os.replace(tmp, path)


def load_reservations():
    """全予約。gone は起動元が終わったこと。壊れた予約は中身が分からないので拒否する（書き込みは置き換えなので普通は起きない）。"""
    rows = []
    for path in sorted(state_dir().glob('*.reservation.json')):
        try:
            row = json.loads(path.read_text())
            rows.append(dict(kind=row['kind'], name=row['name'], limit=float(row['limit']), cpus=float(row['cpus']), gpu=bool(row['gpu']),
                             pid=row['pid'], started_at=float(row['started_at']), foreground=bool(row['foreground']), lost=row.get('lost'),
                             gone=proc_start(row['pid']) != row['start'], path=path))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise GuardError(f'予約 {path} を読めない（該当ジョブがなければ手で消す）: {e!r}')
    return rows


def reserve(req, pid, foreground):
    start = proc_start(pid)
    if start is None:
        raise GuardError(f'起動元のプロセス {pid} がない')
    write_json(reservation_path(req['name'], pid), dict(req, pid=pid, start=start, started_at=time.time(), foreground=foreground))


def launched(r, rows):
    """予約した実体が見えているか。予約より前からある同名のコンテナや、上限の違うコンテナは別物。"""
    return any((x['kind'], x['name']) == (r['kind'], r['name']) and (
        r['kind'] == 'host' or (x['created'] is not None and x['created'] >= r['started_at'] and abs(x['limit'] - r['limit']) < 1))
        for x in rows)


def finished(r, starting, ttl):
    """起動元が消えた予約を外してよいか。created コンテナが存在する間は TTL を過ぎても保持する。"""
    if not r['gone']:
        return False
    if r['kind'] == 'container' and r['name'] in starting:
        return False
    if r['foreground']:
        return True
    return r['lost'] is not None and time.time() - r['lost'] >= ttl


# ---- 判定 -----------------------------------------------------------------------------------------------------------

def measure(cfg, own_pid):
    """(行, MemTotal, MemAvailable)。使用量と空きは同時には読めないので、前後で測って安全側を採る。

    空き（前・後）とジョブの使用量（2 回）のそれぞれ最小を使うので、間に解放や確保があっても「空き + 使用量」を大きく見積もらない。
    大きく動いたときは測り直し、落ち着かなければ最後の回の最小値で判定する。
    """
    for _ in range(SAMPLE_TRIES):
        total, before = meminfo()
        rows = docker_containers(cfg) + host_jobs(cfg, own_pid)
        middle = meminfo()[1]
        for r in rows:
            r['used'] = min(r['used'], cgroup_used(r['path']))
        free = (before, middle, meminfo()[1])
        if max(free) - min(free) <= SAMPLE_DRIFT:
            break
    return rows, total, min(free)


def snapshot(cfg, own_pid=None):
    # 順序に意味がある: 起動元の生死 → 起動処理中のコンテナ → 稼働中のコンテナ → 再度 created 確認。
    reservations = load_reservations()
    starting = starting_containers()
    rows, total, available = measure(cfg, own_pid)
    if any(r['gone'] and r['kind'] == 'container' and not launched(r, rows) and r['name'] not in starting for r in reservations):
        starting |= starting_containers()
    stale = [r for r in reservations if launched(r, rows) or finished(r, starting, cfg['ttl'])]
    return dict(total=total, available=available, jobs=[r for r in rows if r['role'] == 'job'],
                residents=[r for r in rows if r['role'] != 'job'], starting=starting,
                pending=[r for r in reservations if r not in stale],
                stale=[r['path'] for r in stale], agents=agents())


def budget(snap, cfg, request=0.0):
    used = sum(j['used'] for j in snap['jobs'])
    growth = sum(max(0, j['limit'] - j['used']) for j in snap['jobs'])
    pending = sum(r['limit'] for r in snap['pending'])
    resident = max(0, snap['total'] - snap['available'] - used)
    committed = used + growth + pending + request
    limit = snap['total'] - cfg['min_free'] - max(resident, cfg['resident_floor'])
    after = snap['available'] - growth - pending - request
    return dict(resident=resident, growth=growth, pending=pending, committed=committed, budget=limit, available_after=after,
                startable=max(0, min(after - cfg['min_free'], limit - committed) + request))


def decide(snap, req, cfg):
    b = budget(snap, cfg, req['limit'])
    reasons = []
    if b['available_after'] < cfg['min_free']:
        reasons.append(f'ホストの空きが足りない: 起動後の見込み {b["available_after"]:.0f} MiB < 最低 {cfg["min_free"]:.0f} MiB')
    if b['committed'] > b['budget']:
        reasons.append(f'総メモリ予算を超える: 予約の合計 {b["committed"]:.0f} MiB > 予算 {b["budget"]:.0f} MiB')
    if any((r['kind'], r['name']) == (req['kind'], req['name']) for r in snap['jobs'] + snap['residents'] + snap['pending']) or (
            req['kind'] == 'container' and req['name'] in snap.get('starting', set())):
        reasons.append(f'同じ名前の {req["name"]} [{req["kind"]}] が既に稼働中または起動中')
    active = snap['jobs'] + snap['pending']
    gpus = [j['name'] for j in active if j['gpu']]
    if req['gpu'] and gpus:
        reasons.append(f'GPU ジョブは 1 件まで: {", ".join(gpus)} が稼働中または起動中')
    elif req['gpu'] or gpus:
        side = [j for j in active if not j['gpu'] and not j.get('launcher')] + ([] if req['gpu'] else [req])
        mem = sum(math.inf if j.get('unlimited') else j['limit'] for j in side)
        cpus = sum(math.inf if j['cpus'] is None else j['cpus'] for j in side)
        if mem > cfg['side_mem'] or cpus > cfg['side_cpus'] + 1e-9:
            reasons.append(f'GPU 学習と並行する CPU ジョブの合計 MEM={mem:.0f} MiB CPUS={cpus:g} が、'
                           f'上限 MEM={cfg["side_mem"]:.0f} MiB CPUS={cfg["side_cpus"]:g} を超える（inf = 上限なしのジョブあり）')
    return reasons, b


# ---- 表示と記録 -----------------------------------------------------------------------------------------------------

def render(snap, cfg, b):
    out = [f'ホスト: MemTotal {snap["total"]:.0f} / MemAvailable {snap["available"]:.0f} MiB、常駐消費 {b["resident"]:.0f} MiB'
           '（アリーナ・rag-*・エージェント・OS）']

    def line(j, note=''):
        limit = f'上限なし（見込み {j["limit"]:.0f}）' if j.get('unlimited') else f'{j["limit"]:.0f}'
        cpus = '上限なし' if j['cpus'] is None else f'{j["cpus"]:g}'
        used = f' 使用 {j["used"]:.0f}' if 'used' in j else ''
        return f'  - {j["name"]} [{j["kind"]}] MEM {limit}{used} MiB CPUS {cpus} GPU {"あり" if j["gpu"] else "なし"}{note}'
    out.append(f'作業ジョブ {len(snap["jobs"])} 件（まだ増え得る分 {b["growth"]:.0f} MiB）:')
    out += [line(j, '（起動役）' if j['launcher'] else '') for j in snap['jobs']] or ['  なし']
    out.append(f'起動中の予約 {len(snap["pending"])} 件（{b["pending"]:.0f} MiB）:')
    out += [line(r, f'（起動元 {r["pid"]} が消えた。猶予 {cfg["ttl"]:.0f} 秒）' if r['gone'] else f'（起動元 {r["pid"]}）')
            for r in snap['pending']] or ['  なし']
    if snap['residents']:
        out.append('常駐コンテナの使用: ' + '、'.join(f'{r["name"]} {r["used"]:.0f}' for r in snap['residents']) + ' MiB')
    a = snap['agents']
    out.append(f'エージェント本体の RSS 合計 {sum(v["rss"] for v in a["rss"].values()):.0f} MiB: '
               + ('、'.join(f'{k} {v["rss"]:.0f}（{v["processes"]}）' for k, v in sorted(a['rss'].items())) or 'なし'))
    if a['cgroup_used']:
        out.append('T3 の cgroup（エージェントが直接起動した処理を含む、キャッシュ除く）: '
                   + '、'.join(f'{k} {v:.0f}' for k, v in a['cgroup_used'].items()) + ' MiB')
    return '\n'.join(out)


def rounded(x):
    if isinstance(x, float):
        return round(x, 1)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items() if k not in ('path', 'created')}
    return [rounded(v) for v in x] if isinstance(x, list) else x


def record_of(event, snap=None, b=None, req=None, reasons=(), cfg=None):
    rec = dict(time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'), event=event, unit='MiB')
    if req:
        rec['request'] = req
    if reasons:
        rec['reasons'] = list(reasons)
    if snap:
        rec.update(total=snap['total'], available=snap['available'], jobs=snap['jobs'], pending=snap['pending'],
                   residents={r['name']: r['used'] for r in snap['residents']}, agents=snap['agents'], budget=b, settings=cfg)
    return rounded(rec)


def append_log(rec):
    """ロックの中で呼ぶ。5 MiB ごとに回し、3 世代残す。記録の失敗では起動を止めない。"""
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size >= setting('LOG_MAX_BYTES', 5 * MIB):
            for i in (2, 1):
                old = Path(f'{path}.{i}')
                if old.exists():
                    old.replace(f'{path}.{i + 1}')
            path.replace(f'{path}.1')
        with open(path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    except OSError as e:
        print(f'[resource-guard] 観測ログに書けない: {e}', file=sys.stderr)


# ---- サブコマンド ---------------------------------------------------------------------------------------------------

def cmd_check(a):
    cpus = quota_percent(a.cpus) / 100 if a.kind == 'host' else parse_cpus(a.cpus)
    req = dict(kind=a.kind, name=a.name, limit=parse_mem(a.mem), cpus=cpus, gpu=a.gpu == '1')
    cfg = settings()
    with locked():
        try:
            snap = snapshot(cfg, a.pid)
            for path in snap['stale']:
                path.unlink(missing_ok=True)
            for r in snap['pending']:
                if r['gone'] and r['lost'] is None:  # 猶予は、消えたことに最初に気づいた時から数える
                    write_json(r['path'], dict(json.loads(r['path'].read_text()), lost=time.time()))
            reasons, b = decide(snap, req, cfg)
            if not reasons:
                reserve(req, a.pid, a.foreground)
        except (GuardError, OSError) as e:
            append_log(record_of('error', req=req, reasons=[str(e)]))
            raise
        append_log(record_of('refused' if reasons else 'allowed', snap, b, req, reasons, cfg))
    head = f'{req["name"]}（MEM {req["limit"]:.0f} MiB CPUS {req["cpus"]:g} GPU {"あり" if req["gpu"] else "なし"}）'
    if not reasons:
        print(f'[resource-guard] 許可: {head} 起動後の空き見込み {b["available_after"]:.0f} MiB', file=sys.stderr)
        return 0
    print(f'[resource-guard] 起動を拒否: {head}', *(f'  * {r}' for r in reasons), render(snap, cfg, b),
          f'メモリだけで見て、いま起動できる上限: {b["startable"]:.0f} MiB', f'記録: {log_path()}', sep='\n', file=sys.stderr)
    return REFUSED


def cmd_release(a):
    with locked():
        reservation_path(a.name, a.pid).unlink(missing_ok=True)
    return 0


def cmd_status(a):
    cfg = settings()
    snap = snapshot(cfg)  # 読むだけ。予約の掃除は check に任せる
    b = budget(snap, cfg)
    rec = record_of('status', snap, b, cfg=cfg)
    if a.record:
        with locked():
            append_log(rec)
    if a.json:
        print(json.dumps(rec, ensure_ascii=False, indent=1))
    else:
        print(render(snap, cfg, b), f'メモリだけで見て、いま起動できる上限: {b["startable"]:.0f} MiB'
              f'（最低 {cfg["min_free"]:.0f} MiB を残す）', f'記録: {log_path()}', sep='\n')
    return 0


def cmd_history(a):
    lines = []
    for path in (Path(f'{log_path()}.1'), log_path()):
        if path.exists():
            with open(path) as f:
                lines = (lines + f.readlines())[-a.n:]
    print('時刻\t結果\t空き\tジョブ使用\tジョブ上限\tエージェントRSS\tT3 cgroup\t要求')
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        req = r.get('request')
        want = f'{req["name"]} {req["limit"]:.0f}M/{req["cpus"]:g}{"/GPU" if req["gpu"] else ""}' if req else '-'
        if 'available' in r:
            ag = r['agents']
            nums = [r['available'], sum(j['used'] for j in r['jobs']), sum(j['limit'] for j in r['jobs']),
                    sum(v['rss'] for v in ag['rss'].values()), sum(ag['cgroup_used'].values())]
            cols = [f'{x:.0f}' for x in nums]
        else:
            cols = ['-'] * 5
        print(r['time'], r['event'], *cols, want, sep='\t')
    return 0


def main():
    p = argparse.ArgumentParser(description='共通リソースガード')
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--name', required=True)
    c.add_argument('--mem', required=True)
    c.add_argument('--cpus', required=True)
    c.add_argument('--gpu', default='0')
    c.add_argument('--kind', choices=('container', 'host'), default='container')
    c.add_argument('--pid', type=int, required=True, help='この後 docker run / systemd-run を起動するプロセス')
    c.add_argument('--foreground', action='store_true', help='PID がそのまま前面の docker run / systemd-run --scope になる')
    r = sub.add_parser('release')
    r.add_argument('--name', required=True)
    r.add_argument('--pid', type=int, required=True)
    s = sub.add_parser('status')
    s.add_argument('--json', action='store_true')
    s.add_argument('--record', action='store_true')
    h = sub.add_parser('history')
    h.add_argument('-n', type=int, default=20)
    u = sub.add_parser('systemd-limits', help='MEM・CPUS を MemoryMax（バイト）と CPUQuota（%%）にする')
    u.add_argument('mem')
    u.add_argument('cpus')
    a = p.parse_args()
    try:
        if a.cmd == 'systemd-limits':
            print(int(parse_mem(a.mem) * MIB), f'{quota_percent(a.cpus)}%')
            return 0
        return dict(check=cmd_check, release=cmd_release, status=cmd_status, history=cmd_history)[a.cmd](a)
    except (GuardError, OSError) as e:
        print(f'[resource-guard] 確認できないため中止: {e}', file=sys.stderr)
        return REFUSED


if __name__ == '__main__':
    sys.exit(main())
