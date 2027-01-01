#!/usr/bin/env python3
"""盤面シミュレーターの問題（手順なしの URL）を、サイトのエンジンを手元で隔離して動かして解き、手順入りの URL にする。

  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_search.py 'https://yazirusis.com/...?d=...' --offline
  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_search.py $W/questions.jsonl --out $W/search --stage core --offline
  # 途中で止まったら、同じ引数に --resume を付けて続ける（解き直しの途中なら、その残りも続ける）。時間切れだけを、時間を延ばして解き直すときは --resume --retry-timeouts --timeout 600

入力は URL（d= だけでもよい）か、board_sim_collect_failures.py questions の出力。見つけた手順は、URL にして読み直し、board_sim_decode.py の
再生で目標盤面に届いたものだけを found にする。サイトへの通信は、エンジンが手元に無いときの取得だけ（--offline で禁止）。
出力の形式と安全のための決まりは docs/board-sim-search.md。

終了コード: 0=全問に結果がある（URL 1 件なら手順が見つかった）、1=未処理の問題が残っている（URL 1 件なら見つからなかった）、
2=入力・設定の誤り、3=エンジン・Node.js・bwrap が無い、130=中断（--resume で続けられる）。
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator
import contextlib
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from typing import Any, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_collect_failures as F  # noqa: E402
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402
import board_sim_to_demo as T  # noqa: E402

SEARCH = Path(__file__).with_name('board_sim_search.mjs')
CODE = (SEARCH, D.REPLAY, Path(__file__).resolve(), Path(D.__file__).resolve())  # 結果に影響するコード
RUN_SCHEMA, ROW_SCHEMA, SUMMARY_SCHEMA, FOUND_SCHEMA = (f'board-sim-search-{x}/1' for x in ('run', 'row', 'summary', 'found'))
STATUSES = ('found', 'not_found', 'timeout', 'error', 'out_of_scope')
MAX_STDOUT = 1 << 20     # board_sim_search.mjs の MAX_OUTPUT と同じ
MAX_ROUTES = 8           # 同 MAX_ROUTES と同じ
MAX_TIMEOUT = 24 * 3600
GRACE = 60               # 探索の時間切れを自分で返すまで待つ秒数（起動と、途中で止められない筋書きの準備の分）
MAX_INTERRUPTS = 2       # 同じ問題がこれだけ続けて途中で落ちたら（メモリ不足など）、もう動かさない
DEFAULT_BUDGET = {'timeout': 60.0, 'max_nodes': 0, 'max_iterations': 0}
RETRYABLE = ('timeout', 'error')
SEARCH_KEYS = ('reason', 'proven', 'nodes', 'iterations', 'elapsed_ms', 'plan', 'passes')


class Question(NamedTuple):
    id: str
    info: dict                # 出力に引き継ぐ項目（hand_id・key・stage・reached_by_model）
    share: Optional[dict]     # 探索対象外なら None
    url: Optional[str]
    reasons: list[str]        # 探索対象外の理由


class Context(NamedTuple):
    folder: Path
    version: str
    cards: D.Cards
    budget: dict              # timeout・max_nodes・max_iterations


# --- 入力 ---

def parse_question(row: Any, where: str) -> Question:
    """questions.jsonl の 1 行。URL の中身が、行に書かれた初手・目標と同じことも確かめる。"""
    M.need(isinstance(row, dict) and row.get('schema') == F.QUESTION_SCHEMA, where, f'{F.QUESTION_SCHEMA} の行ではありません')
    M.need(isinstance(row.get('id'), str) and T.CASE_ID.fullmatch(row['id']), where, 'id が、英数字と _ . - の 100 字以内ではありません')
    M.need(isinstance(row.get('stage'), str) and row['stage'], where, 'stage がありません')
    info = {k: row.get(k) for k in ('hand_id', 'key', 'stage', 'reached_by_model')}
    reasons = row.get('out_of_scope_reasons')
    M.need(isinstance(reasons, list) and all(isinstance(r, str) for r in reasons), where, 'out_of_scope_reasons が文字列の配列ではありません')
    if row.get('status') != 'ready':
        M.need(isinstance(row.get('status'), str), where, 'status がありません')
        return Question(row['id'], info, None, None, reasons or [f'status が {row["status"][:80]}'])
    M.need(isinstance(row.get('url'), str), where, 'status が ready なのに url がありません')
    try:
        share = D.decode_share(row['url'])
    except D.ShareError as e:
        raise M.InputError(f'{where}: url を読めません: {e}') from e
    M.need(share['route'] is None, where, 'url に、既に手順が入っています')
    M.need(isinstance(row.get('hand'), list) and all(isinstance(c, dict) for c in row['hand'])
           and [c.get('code') for c in row['hand']] == share['hand'], where, 'hand が url の初手と違います')
    for key in ('goal', 'zones', 'engine_version'):
        M.need(row.get(key) == share[key], where, f'{key} が url の中身と違います')
    return Question(row['id'], info, share, row['url'], [])


def load_source(source: str) -> tuple[dict, list[Question]]:
    """URL 1 件か、questions.jsonl。"""
    if '?' in source or '://' in source or source.startswith('d=') or not os.path.lexists(source):
        M.need(not source.endswith(('.jsonl', '.json')), source[-200:], 'ファイルがありません')
        share = {**D.decode_share(source), 'route': None}  # 手順入りの URL なら、手順を捨てて探し直す
        return {'kind': 'url', 'sha256': F.sha(share)}, [Question('url', {}, share, None, [])]
    data = T.read_input(Path(source))
    questions, seen = [], set()
    for n, line in enumerate(data.splitlines(), 1):
        where = f'{source} の {n} 行目'
        try:
            row = json.loads(line)
        except (ValueError, RecursionError) as e:
            raise M.InputError(f'{where}: JSON として読めません: {e}') from e
        q = parse_question(row, where)
        M.need(q.id not in seen, where, f'id が重複しています: {q.id}')
        seen.add(q.id)
        questions.append(q)
    M.need(questions, source, '問題がありません')
    return {'kind': 'questions', 'name': Path(source).name, 'sha256': hashlib.sha256(data.encode()).hexdigest()}, questions


def choose_version(questions: list[Question], explicit: Optional[str]) -> str:
    """探索に使うエンジンの版。見つけた手順は、その版でしか再生できない。"""
    versions = {q.share['engine_version'] for q in questions if q.share}
    if explicit:
        return explicit
    M.need(len(versions) <= 1, 'エンジンの版', f'問題によって違います（{"、".join(sorted(versions))}）。--engine-version で 1 つに決めてください')
    return versions.pop() if versions else D.LATEST_ENGINE


# --- 探索 1 問 ---

def blocked(share: dict, cards: D.Cards) -> list[str]:
    """この版のサイトの台帳に無いカードが、初手か目標にあれば解けない（questions と同じ条件）。"""
    return [f'{label}に、サイトが未対応のカードがあります: ' + '、'.join(f'{cards.name(c)} [{c}]' for c in bad)
            for label, codes in (('初手', share['hand']), ('目標', [c for g in D.GROUPS for c in share['goal'][g]]))
            if (bad := sorted({c for c in codes if cards.canonical(c) not in cards.supported}))]


def search_input(share: dict, ctx: Context) -> dict:
    cards = ctx.cards
    goal = {g: [cards.canonical(c) for c in share['goal'][g]] for g in D.GROUPS}
    piles = {k: v for k, v in D.engine_input(share, cards).items() if k != 'route'}
    return {**piles, 'goal': goal, 'zones': share['zones'], 'monsters': sorted({c for c in goal['field'] if cards.types.get(c, 0) & D.TYPE_MONSTER}),
            'timeout_ms': max(1, round(ctx.budget['timeout'] * 1000)), 'max_nodes': ctx.budget['max_nodes'], 'max_iterations': ctx.budget['max_iterations']}


def parse_result(data: bytes) -> dict:
    """board_sim_search.mjs の出力を、使う前に型まで確かめる。"""
    try:
        out = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError) as e:
        raise D.RouteError(f'探索の出力を JSON として読めません: {e}') from e
    ok = (isinstance(out, dict) and out.get('status') in ('found', 'not_found', 'timeout', 'error') and set(SEARCH_KEYS) <= out.keys()
          and all(D.is_int(out[k]) and out[k] >= 0 for k in ('nodes', 'iterations', 'elapsed_ms'))
          and isinstance(out['proven'], bool) and (out['reason'] is None or isinstance(out['reason'], str)) and isinstance(out['plan'], str)
          and isinstance(out['passes'], list) and isinstance(out.get('routes'), list) and len(out['routes']) <= MAX_ROUTES
          and bool(out['routes']) == (out['status'] == 'found') and (not out['proven'] or out['status'] == 'not_found')
          and isinstance(out.get('error'), str) == (out['status'] == 'error'))
    if not ok:
        raise D.RouteError('探索の出力の構造が不正です')
    for route in out['routes']:
        try:
            D.check_route(route)
        except D.ShareError as e:
            raise D.RouteError(f'探索の出力の手順が不正です: {e}') from e
        if route is None or len(route) > D.MAX_RESPONSES:
            raise D.RouteError('探索の出力の手順が無いか、長すぎます')
    return out


def route_url(share: dict, route: list, ctx: Context) -> str:
    return D.share_url({**share, 'engine_version': ctx.version, 'route': route}, ctx.cards.canonical) + '#result'


def verify_route(share: dict, route: list, ctx: Context) -> tuple[str, dict]:
    """手順を URL にして読み直し、別の隔離プロセスで再生して、目標に届くことを確かめる。(URL, board_sim_decode.py --json と同じ内容)。"""
    url = route_url(share, route, ctx)
    got = D.decode_share(url)
    trace = D.run_engine(ctx.folder, D.engine_input(got, ctx.cards), version=ctx.version)
    result = D.describe_trace(got['route'], trace, ctx.cards)
    if result['status'] != 'complete':
        raise D.RouteError(f'最後まで再生できません: {result["error"]}')
    if not D.goal_reached(got, result['final_board'], ctx.cards):
        raise D.RouteError('最後まで再生しても、目標盤面を満たしません')
    return url, D.to_json(got, {**result, 'goal_reached': True}, ctx.cards, D.question_warnings(got, ctx.cards))


def solve(share: dict, ctx: Context) -> tuple[dict, Optional[dict]]:
    """1 問を探す。(記録する項目, 見つかれば手順の JSON)。この環境で動かせないときだけ例外（EngineUnavailable）。"""
    start = time.monotonic()
    row: dict[str, Any] = {'reason': None, 'proven': False, 'nodes': 0, 'iterations': 0, 'plan': 'not_started', 'passes': []}

    def done(status: str, **more: Any) -> dict:
        return {'status': status, **row, 'elapsed_ms': round((time.monotonic() - start) * 1000), **more}

    try:
        code, out, err = D.run_isolated(ctx.folder, ctx.version, SEARCH, search_input(share, ctx), timeout=ctx.budget['timeout'] + GRACE,
                                        limits=(MAX_STDOUT, D.MAX_STDERR))
        if code:
            raise D.RouteError(f'探索が失敗しました（終了コード {code}）: {err.decode("utf-8", "replace").strip()[-800:]}')
        found = parse_result(out)
    except D.EngineUnavailable:
        raise
    except subprocess.TimeoutExpired:
        return done('timeout', reason='hard_timeout'), None
    except D.RouteError as e:
        return done('error', error=str(e)), None
    row.update({k: found[k] for k in SEARCH_KEYS if k != 'elapsed_ms'}, search_ms=found['elapsed_ms'])
    if row['proven'] and any(ctx.cards.canonical(c) not in ctx.cards.supported for k in ('main', 'extra') for c in share[k]):
        row.update(proven=False, reason='exhausted_without_unknown')  # サイトが未対応のカードを使えば届くかもしれない
    if found['status'] != 'found':
        return done(found['status'], **({'error': found['error']} if 'error' in found else {})), None
    failures = []
    for route in found['routes']:
        try:
            url, detail = verify_route(share, route, ctx)
        except D.EngineUnavailable:
            raise
        except (D.RouteError, D.ShareError) as e:
            failures.append(str(e))
            continue
        return done('found', url=url, route=route), detail
    return done('error', error=f'エンジンが目標に着いたとした手順 {len(failures)} 本が、どれも検証に通りません: {failures[0]}'), None


# --- 記録 ---

@contextlib.contextmanager
def opened_folder(path: Path) -> Iterator[int]:
    """フォルダの FD。根から 1 段ずつ開き、途中にシンボリックリンクや .. があれば断る（出力が、書かれた場所の外に及ばないようにする）。"""
    parts = [p for p in path.parts[1:] if p != '.']
    M.need('..' not in parts, str(path), 'パスに .. は使えません')
    fd = os.open('/', (os.O_PATH if parts else os.O_RDONLY) | os.O_DIRECTORY)
    try:
        for n, part in enumerate(parts, 1):
            flags = os.O_RDONLY if n == len(parts) else os.O_PATH  # 途中のフォルダは、読む権限が無くても通れればよい
            try:
                child = os.open(part, flags | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as e:
                raise M.InputError(f'{Path("/", *parts[:n])}: フォルダとして開けません（シンボリックリンクは辿らないので、実体のパスを指定してください）: {e}') from e
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


@contextlib.contextmanager
def open_child(parent: int, name: str) -> Iterator[int]:
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


class Output:
    """出力フォルダと routes/ の FD。開いた後はパスを開き直さず、読み書きはすべてこの FD から行う。"""

    def __init__(self, path: Path, fd: int, routes: int):
        self.path, self.fd, self.routes = path, fd, routes

    def open(self, name: str, flags: int, folder: Optional[int] = None) -> int:
        """中の普通のファイルを開く。リンクは辿らず、FIFO などでも止まらない。"""
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666, dir_fd=self.fd if folder is None else folder)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError(errno.EINVAL, '普通のファイルではありません', name)
        return fd

    def read(self, name: str, folder: Optional[int] = None) -> bytes:
        try:
            with open(self.open(name, os.O_RDONLY, folder), 'rb') as f:
                return f.read()
        except OSError as e:
            raise M.InputError(f'{self.path} の {name}: 読めません: {e}') from e

    def write(self, name: str, data: bytes, folder: Optional[int] = None, replace: bool = False) -> None:
        """一時ファイルに書いて同期してから公開し、フォルダも同期する。replace でなければ、既にあるものを置き換えずに FileExistsError。"""
        at = self.fd if folder is None else folder
        tmp = f'.board-sim-{secrets.token_hex(6)}.tmp'
        created = False
        try:
            fd = self.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, at)
            created = True
            try:
                write_all(fd, data)
                os.fsync(fd)
            finally:
                os.close(fd)
            if replace:
                os.replace(tmp, name, src_dir_fd=at, dst_dir_fd=at)
            else:
                T.rename_noreplace(tmp, name, src_dir_fd=at, dst_dir_fd=at)
            os.fsync(at)
        finally:
            if created:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp, dir_fd=at)

    def remove(self, *names: str) -> None:
        for name in names:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name, dir_fd=self.fd)
        os.fsync(self.fd)

    def has_route(self, name: str) -> bool:
        try:
            os.stat(f'{name}.json', dir_fd=self.routes, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True


@contextlib.contextmanager
def locked(parent: int, name: str, path: Path) -> Iterator[Output]:
    """parent の中の出力フォルダを開き、ほかの探索が書かないようにする。"""
    fds: list[int] = []
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        try:
            fds.append(os.open(name, flags, dir_fd=parent))
            fcntl.flock(fds[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds.append(os.open('routes', flags, dir_fd=fds[0]))
        except BlockingIOError as e:
            raise M.InputError(f'{path}: 別の探索が書いています') from e
        except OSError as e:
            raise M.InputError(f'{path}: 前回の出力ではないか、シンボリックリンクです: {e}') from e
        yield Output(path, *fds)
    finally:
        for fd in fds:
            os.close(fd)


@contextlib.contextmanager
def opened_output(path: Path, run: Optional[dict] = None) -> Iterator[Output]:
    """前回の出力を開く。run があれば新しく作る（隣の一時フォルダに作ってから、上書きせずに改名する）。"""
    path = Path(os.path.abspath(path))
    with opened_folder(path.parent) as parent:
        if run is None:
            with locked(parent, path.name, path) as out:
                yield out
            return
        tmp, published = f'.board-sim-{secrets.token_hex(6)}.tmp', False
        os.mkdir(tmp, dir_fd=parent)
        try:
            with open_child(parent, tmp) as fd:
                os.mkdir('routes', dir_fd=fd)
            with locked(parent, tmp, path) as out:
                out.write('run.json', dump(run).encode())
                out.write('rows.jsonl', b'')
                try:
                    T.rename_noreplace(tmp, path.name, src_dir_fd=parent, dst_dir_fd=parent)
                except FileExistsError as e:
                    raise M.InputError(f'{path}: 出力先が途中で作られました') from e
                published = True
                os.fsync(parent)
                yield out
        finally:
            if not published:
                shutil.rmtree(tmp, ignore_errors=True, dir_fd=parent)


def is_budget(value: Any) -> bool:
    return (isinstance(value, dict) and value.keys() == DEFAULT_BUDGET.keys() and isinstance(value['timeout'], (int, float))
            and not isinstance(value['timeout'], bool) and 0 < value['timeout'] <= MAX_TIMEOUT and all(D.is_int(value[k]) and value[k] >= 0 for k in ('max_nodes', 'max_iterations')))


class Journal:
    """rows.jsonl。1 問ごとに start と result の 1 行ずつを追記し、ディスクに書き終えてから次へ進む。

    見つけた手順は、公開する前に route として結果の全体を書く（公開と result の間で止まっても、ファイルの中身と照合して引き継げる）。
    中断して閉じた問題は aborted、解き直しの回の始まりと終わりは retry・retried。回の途中で止まっても、次の --resume がその回の対象と上限を引き継ぐ。"""

    def __init__(self, out: Output):
        self.out, self.end, self.fd = out, 0, None
        self.results: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}         # route だけがあり、result がまだの問題
        self.interrupted: Counter = Counter()      # 最後の result の後の、閉じていない start の数
        self.round: Optional[dict] = None          # 終わっていない解き直しの回
        self.fresh: set[str] = set()               # その回が始まってから結果が出た問題
        for n, line in enumerate(out.read('rows.jsonl').splitlines(keepends=True), 1):
            if not line.endswith(b'\n'):
                break  # 書いている途中で止まった最後の行
            try:
                self.take(json.loads(line))
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
                raise M.InputError(f'{out.path}/rows.jsonl の {n} 行目が壊れています: {e!r}') from e
            self.end += len(line)

    def take(self, row: dict) -> None:
        kind = row['type']
        if kind == 'start':
            self.interrupted[row['id']] += 1
        elif kind == 'aborted':
            self.interrupted[row['id']] -= 1
        elif kind in ('result', 'route'):
            found = row['status'] == 'found'
            if (row['status'] not in STATUSES or any(found != isinstance(row.get(k), t) for k, t in (('url', str), ('route', list), ('route_sha256', str)))
                    or kind == 'route' and not found):
                raise ValueError('知らない結果')
            if kind == 'route':
                self.pending[row['id']] = row
                return
            self.results[row['id']] = row
            self.pending.pop(row['id'], None)
            self.interrupted[row['id']] = 0
            self.fresh.add(row['id'])
        elif kind == 'retry':
            if not row['statuses'] or not set(row['statuses']) <= set(RETRYABLE) or not is_budget(row['budget']):
                raise ValueError('知らない解き直し')
            self.round, self.fresh = {'statuses': row['statuses'], 'budget': row['budget']}, set()
        elif kind == 'retried':
            self.round = None
        else:
            raise ValueError('知らない行')

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        self.fd = self.out.open('rows.jsonl', os.O_WRONLY | os.O_APPEND)
        try:
            M.need(os.fstat(self.fd).st_nlink == 1, f'{self.out.path}/rows.jsonl', 'ほかの場所からもリンクされているので、書き足しません')
            os.ftruncate(self.fd, self.end)
            yield
        finally:
            os.close(self.fd)
            self.fd = None

    def append(self, row: dict) -> None:
        write_all(self.fd, (json.dumps(row, ensure_ascii=False) + '\n').encode())
        os.fsync(self.fd)
        self.take(row)


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1) + '\n'


def read_run(out: Output, run: dict) -> dict:
    """前回の run.json。入力・エンジン・カード DB・探索コードが同じことを確かめる（上限は choose_budget が見る）。"""
    where = f'{out.path}/run.json'
    try:
        old = json.loads(out.read('run.json'))
    except (ValueError, RecursionError) as e:
        raise M.InputError(f'{where}: JSON として読めません: {e}') from e
    M.need(isinstance(old, dict) and old.get('schema') == RUN_SCHEMA and is_budget(old.get('budget')), where, '探索の出力ではありません')
    different = [k for k in run if k not in ('created_at', 'budget', 'cdb_path') and old.get(k) != run[k]]
    M.need(not different, where, '前回と条件が違うので、続きにしません（違う項目: ' + '、'.join(different) + '）')
    return old


def choose_budget(base: dict, journal: Journal, given: dict, retry: list[str]) -> tuple[dict, list[str]]:
    """続きに使う上限と、解き直す状態。指定しなかった上限は前回から引き継ぐ。終わっていない解き直しの回があれば、それを先に終える。"""
    if now := journal.round:
        M.need((not retry or retry == now['statuses']) and all(now['budget'][k] == v for k, v in given.items()), '--resume',
               f'終わっていない解き直し（対象 {"・".join(now["statuses"])}、上限 {now["budget"]}）と条件が違うので、続きにしません。'
               '先に --resume だけを付けて残りを終えてから、新しい条件で解き直してください')
        return now['budget'], now['statuses']
    budget = {**base, **given}
    M.need(budget == base or 'timeout' in retry, '--resume', f'前回と条件が違うので、続きにしません（違う項目: budget。前回 {base}）。'
           '上限を変えて時間切れを解き直すときは --retry-timeouts を付けてください')
    return budget, retry


def check_found(out: Output, q: Question, row: dict, ctx: Context) -> None:
    """記録にある手順が、この問題のもので、routes/<id>.json が記録したときのままであることを確かめる。"""
    where = f'{out.path}/routes/{q.id}.json'
    data = out.read(f'{q.id}.json', out.routes)
    M.need(hashlib.sha256(data).hexdigest() == row['route_sha256'], where, '中身が rows.jsonl の記録（route_sha256）と違います。壊れたか書き換えられたので、集計しません')
    M.need(q.share is not None and row['url'] == route_url(q.share, row['route'], ctx), where, 'rows.jsonl の url が、問題と手順に合いません')
    try:
        raw = json.loads(data)['route']['raw']
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise M.InputError(f'{where}: 手順の JSON として読めません: {e!r}') from e
    M.need(raw == row['route'], where, '手順が rows.jsonl の記録と違います')


def write_summary(out: Output, run: dict, questions: list[Question], journal: Journal, ctx: Context) -> dict:
    """found.jsonl と summary.json。summary.json は全問に結果があるときだけ作り、最後に置く。"""
    rows = [journal.results[q.id] for q in questions]
    for q, r in zip(questions, rows):
        if r['status'] == 'found':
            check_found(out, q, r, ctx)
    found = [{'schema': FOUND_SCHEMA, 'id': r['id'], **q.info, 'url': r['url'], 'route_json': f'routes/{r["id"]}.json', 'route_sha256': r['route_sha256'],
              'responses': len(r['route']), 'nodes': r['nodes'], 'elapsed_ms': r['elapsed_ms']} for q, r in zip(questions, rows) if r['status'] == 'found']

    def count(picked: list[dict]) -> dict:
        statuses = Counter(r['status'] for r in picked)
        return {'questions': len(picked), **{s: statuses[s] for s in STATUSES}, 'proven_unreachable': sum(r.get('proven') is True for r in picked)}

    stages = list(dict.fromkeys(q.info.get('stage') for q in questions))
    summary = {'schema': SUMMARY_SCHEMA, 'run': run, 'total': count(rows),
               'by_stage': {s: count([r for q, r in zip(questions, rows) if q.info.get('stage') == s]) for s in stages if s is not None},
               'elapsed_ms': sum(r.get('elapsed_ms', 0) for r in rows), 'ids': {s: [r['id'] for r in rows if r['status'] == s] for s in STATUSES}}
    out.write('found.jsonl', F.dump_lines(found).encode(), replace=True)
    out.write('summary.json', dump(summary).encode(), replace=True)
    return summary


def search_all(out: Output, questions: list[Question], journal: Journal, ctx: Context, retry: list[str], limit: Optional[int],
               summary_files: tuple[str, ...] = ('summary.json', 'found.jsonl')) -> int:
    """まだ結果が無い問題（と、解き直す問題）を順に探す。残った問題の数を返す。summary_files は、呼んだコマンドが作る集計（探し始める前に消す）。"""
    for q in questions:
        if (row := journal.results.get(q.id)) and row['status'] == 'found':
            check_found(out, q, row, ctx)
        elif out.has_route(q.id):  # 手順を公開した直後に止まったなら、記録と照合して引き継ぐ
            M.need(q.id in journal.pending, f'{out.path}/routes/{q.id}.json', 'rows.jsonl に記録の無いファイルがあるので、続けません（上書きしません）')
            check_found(out, q, journal.pending[q.id], ctx)
            journal.append({**journal.pending[q.id], 'type': 'result'})

    has_retry = retry and not journal.round and any(q.id not in journal.results or journal.results[q.id]['status'] in retry for q in questions)
    if has_retry or any(q.id not in journal.results or (journal.results[q.id]['status'] in retry and q.id not in journal.fresh) for q in questions):
        out.remove(*summary_files)  # 途中で止まったときに、古い集計を完了と取り違えないようにする（retry を書く前に消す）
    if has_retry:
        journal.append({'type': 'retry', 'statuses': retry, 'budget': ctx.budget})
    todo = [q for q in questions if q.id not in journal.results or (journal.results[q.id]['status'] in retry and q.id not in journal.fresh)]
    searched = 0
    for n, q in enumerate(todo):
        base = {'type': 'result', 'schema': ROW_SCHEMA, 'id': q.id, **q.info, 'question_url': q.url, 'budget': ctx.budget}
        if reasons := (q.reasons if q.share is None else blocked(q.share, ctx.cards)):
            journal.append({**base, 'status': 'out_of_scope', 'reasons': reasons})
            continue
        if journal.interrupted[q.id] >= MAX_INTERRUPTS:
            journal.append({**base, 'status': 'error', 'reason': 'interrupted',
                            'error': f'結果を残さずに {MAX_INTERRUPTS} 回続けて落ちました（メモリ不足・強制終了など）。上限を見直して --retry-errors で解き直せます'})
            continue
        if limit is not None and searched >= limit:
            return len(todo) - n
        journal.append({'type': 'start', 'id': q.id})
        try:
            row, detail = solve(q.share, ctx)
            if detail is not None:
                data = dump(detail).encode()
                row['route_sha256'] = hashlib.sha256(data).hexdigest()
                journal.append({**base, **row, 'type': 'route'})
                try:
                    out.write(f'{q.id}.json', data, out.routes)
                except FileExistsError as e:
                    raise M.InputError(f'{out.path}/routes/{q.id}.json: 途中で作られたファイルがあるので、上書きせずに止めます') from e
        except BaseException:  # 中断や、この環境の問題は、問題の側の失敗に数えない
            journal.append({'type': 'aborted', 'id': q.id})
            raise
        journal.append({**base, **row})
        searched += 1
        print(f'[board-sim-search] {n + 1}/{len(todo)} {q.id}: {describe(row)}', file=sys.stderr, flush=True)
    if journal.round:
        journal.append({'type': 'retried'})
    return 0


def describe(row: dict) -> str:
    note = row.get('error') or row.get('reason') or ''
    return f'{row["status"]} {row["elapsed_ms"] / 1000:.1f} 秒・{row["nodes"]} ノード' + (f'（{note}）' if note else '')


# --- 入口 ---

def bounded(kind: Callable, low: float, high: float) -> Callable[[str], Any]:
    def parse(text: str) -> Any:
        value = kind(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f'{low}〜{high} の範囲で指定してください: {text}')
        return value
    return parse


def load_engine(version: str, args: argparse.Namespace) -> tuple[Path, dict[str, bytes]]:
    """SHA-256 を登録した版のエンジンだけを使う（探索には、未登録の版を許す指定を設けない）。(フォルダ, 照合したバイト列)。"""
    if version not in D.ENGINE_SHA256:
        raise D.RouteError(f'エンジン {version!r} は SHA-256 が登録されていない版なので、探索に使いません（登録済み: {"、".join(D.ENGINE_SHA256)}）')
    folder = D.ensure_engine(version, args.engine_dir or D.cache_root(), args.offline)
    return folder, D.verify_engine(folder, version)


def load_cards(cdb: Optional[Path], ledger: list) -> tuple[D.Cards, Optional[str]]:
    """カードの情報と、読んだ cards.cdb の SHA-256。"""
    before = F.sha(cdb) if cdb else None
    cards = D.Cards(cdb, ledger)
    M.need(not cdb or F.sha(cdb) == before, str(cdb), '読んでいる間に書き換えられました')
    return cards, before


def run_search(args: argparse.Namespace) -> int:
    source, questions = load_source(args.source)
    retry = [s for s, on in zip(RETRYABLE, (args.retry_timeouts, args.retry_errors)) if on]
    M.need(args.resume or not retry, '--retry-timeouts・--retry-errors', '--resume と一緒に使ってください')
    M.need(args.out or not args.resume, '--resume', '--out が要ります')
    if source['kind'] == 'questions':
        M.need(args.out, '--out', '複数の問題を解くときは要ります')
    if args.stage:
        have = {q.info.get('stage') for q in questions} - {None}
        M.need(set(args.stage) <= have, '--stage', f'その段階の問題がありません（あるもの: {"、".join(sorted(have)) or "なし"}）')
        questions = [q for q in questions if q.info['stage'] in args.stage]
    if args.out and not args.resume:
        T.output_path(args.out)  # 探し始める前に断る

    version = choose_version(questions, args.engine_version)
    folder, blobs = load_engine(version, args)
    node = shutil.which('node')
    if not node or D.find_sandbox(os.path.realpath(node), folder, SEARCH) is None:
        raise D.EngineUnavailable('Node.js か、通信を隔離する手段（bwrap）がこの環境で使えないので、探索しません（隔離なしでは動かせません）')
    given = {k: getattr(args, k) for k in DEFAULT_BUDGET if getattr(args, k) is not None}
    cdb = D.find_cdb(args.cdb)
    cards, cdb_sha256 = load_cards(cdb, D.parse_ledger(blobs['cards.json']))  # 照合したバイト列を使い、共有キャッシュから読み直さない
    if source['kind'] == 'url':
        questions = [questions[0]._replace(url=D.share_url(questions[0].share, cards.canonical))]
    ctx = Context(folder, version, cards, {**DEFAULT_BUDGET, **given})

    if args.out is None:
        reasons = blocked(questions[0].share, ctx.cards)
        row = {'status': 'out_of_scope', 'reasons': reasons} if reasons else solve(questions[0].share, ctx)[0]
        row.pop('route', None)  # url に入っている
        print(dump({'schema': ROW_SCHEMA, 'question_url': questions[0].url, 'budget': ctx.budget, **row}), end='')
        return 0 if row['status'] == 'found' else 1

    run = {'schema': RUN_SCHEMA, 'source': source, 'stages': sorted(set(args.stage)) or None, 'questions': len(questions), 'budget': ctx.budget,
           'engine_version': version, 'engine_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()},
           'code_sha256': {p.name: F.sha(p) for p in CODE}, 'cdb_sha256': cdb_sha256, 'cdb_path': cdb and str(cdb.resolve()),
           'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    with opened_output(args.out, None if args.resume else run) as out:
        old = read_run(out, run)
        journal = Journal(out)
        budget, retry = choose_budget(old['budget'], journal, given, retry)
        ctx = ctx._replace(budget=budget)
        with journal.writing():
            left = search_all(out, questions, journal, ctx, retry, args.max_questions)
        if left:
            print(f'未処理が {left} 問残っています（--resume で続ける）→ {args.out}')
            return 1
        total = write_summary(out, old, questions, journal, ctx)['total']
    print(f'{total["questions"]} 問: ' + '、'.join(f'{s} {total[s]}' for s in STATUSES) + f' → {args.out}')
    return 1 if source['kind'] == 'url' and not total['found'] else 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='問題の URL（d= だけでもよい）か、board_sim_collect_failures.py questions が書いた questions.jsonl')
    parser.add_argument('--out', type=Path, help='記録のフォルダ（新しく作る。--resume のときは前回のもの）。URL 1 件なら省け、結果を標準出力に出す')
    parser.add_argument('--resume', action='store_true', help='前回の続きから始める（終わっていない解き直しがあれば、その対象と上限を引き継ぐ）')
    parser.add_argument('--retry-timeouts', action='store_true', help='時間切れの問題も解き直す（--timeout などの上限を変えられる）')
    parser.add_argument('--retry-errors', action='store_true', help='エラーの問題も解き直す')
    parser.add_argument('--stage', action='append', default=[], help='この段階の問題だけを解く（core など。何度でも指定できる）')
    parser.add_argument('--timeout', type=bounded(float, 0.1, MAX_TIMEOUT), help='1 問あたりの探索の秒数（既定 60。--resume なら前回の値）')
    parser.add_argument('--max-nodes', type=bounded(int, 0, 10**15), help='1 問あたりの探索ノード数の上限（0.5 秒ごとに見る目安。既定 0 = なし）')
    parser.add_argument('--max-iterations', type=bounded(int, 0, 10**9), help='1 問あたりの、0.5 秒ごとの探索の反復回数の上限（既定 0 = なし）')
    parser.add_argument('--max-questions', type=bounded(int, 1, 10**9), help='今回探索する問題数の上限（残れば終了コード 1 で止まる）')
    parser.add_argument('--engine-version', help='探索に使うサイトのエンジンの版（既定は URL に書かれた版）')
    parser.add_argument('--engine-dir', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    parser.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    parser.add_argument('--cdb', metavar='PATH', help='カード名に使う cards.cdb（既定: 自動で探す）')
    args = parser.parse_args(argv)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)  # systemd の停止でも、中断として記録を閉じる
    try:
        return run_search(args)
    except KeyboardInterrupt:
        print('[board-sim-search] 中断しました' + ('（--resume で続けられます）' if args.out else ''), file=sys.stderr)
        return 130
    except (M.InputError, D.ShareError) as e:
        print(f'[board-sim-search] エラー: {e}', file=sys.stderr)
        return 2
    except (D.RouteError, M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-search] エラー: {e}', file=sys.stderr)
        return 3
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    raise SystemExit(main())
