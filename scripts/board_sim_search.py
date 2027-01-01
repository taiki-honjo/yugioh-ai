#!/usr/bin/env python3
"""盤面シミュレーターの問題（手順なしの URL）を、サイトのエンジンを手元で隔離して動かして解き、手順入りの URL にする。

  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_search.py 'https://yazirusis.com/...?d=...' --offline
  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_search.py $W/questions.jsonl --out $W/search --stage core --offline
  # 途中で止まったら、同じ引数に --resume を付けて続ける。時間切れだけを、時間を延ばして解き直すときは --resume --retry-timeouts --timeout 600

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
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import sqlite3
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
RUN_SCHEMA, ROW_SCHEMA, SUMMARY_SCHEMA, FOUND_SCHEMA = (f'board-sim-search-{x}/1' for x in ('run', 'row', 'summary', 'found'))
STATUSES = ('found', 'not_found', 'timeout', 'error', 'out_of_scope')
MAX_STDOUT = 1 << 20     # board_sim_search.mjs の MAX_OUTPUT と同じ
MAX_ROUTES = 8           # 同 MAX_ROUTES と同じ
MAX_TIMEOUT = 24 * 3600
GRACE = 60               # 探索の時間切れを自分で返すまで待つ秒数（起動と、途中で止められない筋書きの準備の分）
MAX_INTERRUPTS = 2       # 同じ問題がこれだけ続けて途中で落ちたら（メモリ不足など）、もう動かさない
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
        return {'kind': 'url', 'sha256': F.sha(share)}, [Question('url', {}, share, D.share_url(share), [])]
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


def verify_route(share: dict, route: list, ctx: Context) -> tuple[str, dict]:
    """手順を URL にして読み直し、別の隔離プロセスで再生して、目標に届くことを確かめる。(URL, board_sim_decode.py --json と同じ内容)。"""
    url = D.share_url({**share, 'engine_version': ctx.version, 'route': route}, ctx.cards.canonical) + '#result'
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

class Journal:
    """rows.jsonl。1 問ごとに start と result の 1 行ずつを追記し、ディスクに書き終えてから次へ進む。

    中断して閉じた問題は aborted、解き直しの回の始まりと終わりは retry・retried。回の途中で止まっても、解き直し済みの問題をもう一度解かない。"""

    def __init__(self, path: Path):
        self.path, self.end, self.fd = path, 0, None
        self.results: dict[str, dict] = {}
        self.interrupted: Counter = Counter()      # 最後の result の後の、閉じていない start の数
        self.round: Optional[dict] = None          # 終わっていない解き直しの回
        self.fresh: set[str] = set()               # その回が始まってから結果が出た問題
        try:
            data = path.read_bytes()
        except OSError as e:
            raise M.InputError(f'{path}: 読めません: {e}') from e
        for n, line in enumerate(data.splitlines(keepends=True), 1):
            if not line.endswith(b'\n'):
                break  # 書いている途中で止まった最後の行
            try:
                self.take(json.loads(line))
            except (ValueError, KeyError, TypeError, RecursionError) as e:
                raise M.InputError(f'{path} の {n} 行目が壊れています: {e!r}') from e
            self.end += len(line)

    def take(self, row: dict) -> None:
        kind = row['type']
        if kind == 'start':
            self.interrupted[row['id']] += 1
        elif kind == 'aborted':
            self.interrupted[row['id']] -= 1
        elif kind == 'result':
            if row['status'] not in STATUSES or (row['status'] == 'found') != isinstance(row.get('url'), str):
                raise ValueError('知らない結果')
            self.results[row['id']] = row
            self.interrupted[row['id']] = 0
            self.fresh.add(row['id'])
        elif kind == 'retry':
            self.round, self.fresh = {'statuses': row['statuses'], 'budget': row['budget']}, set()
        elif kind == 'retried':
            self.round = None
        else:
            raise ValueError('知らない行')

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            os.ftruncate(self.fd, self.end)
            yield
        finally:
            os.close(self.fd)
            self.fd = None

    def append(self, row: dict) -> None:
        data = memoryview((json.dumps(row, ensure_ascii=False) + '\n').encode())
        while data:
            data = data[os.write(self.fd, data):]
        os.fsync(self.fd)
        self.take(row)


@contextlib.contextmanager
def locked(folder: Path) -> Iterator[None]:
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as e:
        raise M.InputError(f'{folder}: 前回の出力がありません: {e}') from e
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise M.InputError(f'{folder}: 別の探索が書いています') from e
        yield
    finally:
        os.close(fd)


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f'.board-sim-{secrets.token_hex(6)}.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1) + '\n'


def check_run(out: Path, run: dict, may_change_budget: bool) -> None:
    """前回と、入力・エンジン・探索の条件が同じことを確かめる。時間などの上限だけは、時間切れを解き直すときに変えられる。"""
    path = out / 'run.json'
    old = F.read_json(path)
    M.need(isinstance(old, dict) and old.get('schema') == RUN_SCHEMA, str(path), '探索の出力ではありません')
    different = [k for k in run if k != 'created_at' and old.get(k) != run[k] and not (k == 'budget' and may_change_budget)]
    M.need(not different, str(path), '前回と条件が違うので、続きにしません（違う項目: ' + '、'.join(different) + '）'
           + ('。上限を変えて時間切れを解き直すときは --retry-timeouts を付けてください' if different == ['budget'] else ''))


def write_summary(out: Path, run: dict, questions: list[Question], journal: Journal) -> dict:
    """found.jsonl と summary.json。summary.json は全問に結果があるときだけ作り、最後に置く。"""
    rows = [journal.results[q.id] for q in questions]
    found = [{'schema': FOUND_SCHEMA, 'id': r['id'], **q.info, 'url': r['url'], 'route_json': f'routes/{r["id"]}.json', 'responses': len(r['route']),
              'nodes': r['nodes'], 'elapsed_ms': r['elapsed_ms']} for q, r in zip(questions, rows) if r['status'] == 'found']
    for f in found:
        M.need((out / f['route_json']).is_file(), str(out / f['route_json']), 'rows.jsonl にある手順のファイルがありません')

    def count(picked: list[dict]) -> dict:
        statuses = Counter(r['status'] for r in picked)
        return {'questions': len(picked), **{s: statuses[s] for s in STATUSES}, 'proven_unreachable': sum(r.get('proven') is True for r in picked)}

    stages = list(dict.fromkeys(q.info.get('stage') for q in questions))
    summary = {'schema': SUMMARY_SCHEMA, 'run': run, 'total': count(rows),
               'by_stage': {s: count([r for q, r in zip(questions, rows) if q.info.get('stage') == s]) for s in stages if s is not None},
               'elapsed_ms': sum(r.get('elapsed_ms', 0) for r in rows), 'ids': {s: [r['id'] for r in rows if r['status'] == s] for s in STATUSES}}
    write_atomic(out / 'found.jsonl', F.dump_lines(found))
    write_atomic(out / 'summary.json', dump(summary))
    return summary


def search_all(out: Path, questions: list[Question], journal: Journal, ctx: Context, retry: list[str], limit: Optional[int]) -> int:
    """まだ結果が無い問題（と、解き直す問題）を順に探す。残った問題の数を返す。"""
    if retry and journal.round != (this := {'statuses': retry, 'budget': ctx.budget}):
        if not any(r['status'] in retry for r in journal.results.values()):
            retry = []
        else:
            journal.append({'type': 'retry', **this})
    todo = [q for q in questions if q.id not in journal.results or (journal.results[q.id]['status'] in retry and q.id not in journal.fresh)]
    if todo:  # 途中で止まったときに、古い集計を完了と取り違えないようにする
        for name in ('summary.json', 'found.jsonl'):
            (out / name).unlink(missing_ok=True)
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
                write_atomic(out / 'routes' / f'{q.id}.json', dump(detail))
        except BaseException:  # 中断や、この環境の問題は、問題の側の失敗に数えない
            journal.append({'type': 'aborted', 'id': q.id})
            raise
        journal.append({**base, **row})
        searched += 1
        print(f'[board-sim-search] {n + 1}/{len(todo)} {q.id}: {describe(row)}', file=sys.stderr, flush=True)
    if retry:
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


def run_search(args: argparse.Namespace) -> int:
    source, questions = load_source(args.source)
    retry = [s for s, on in (('timeout', args.retry_timeouts), ('error', args.retry_errors)) if on]
    M.need(args.resume or not retry, '--retry-timeouts・--retry-errors', '--resume と一緒に使ってください')
    M.need(args.out or not args.resume, '--resume', '--out が要ります')
    if source['kind'] == 'questions':
        M.need(args.out, '--out', '複数の問題を解くときは要ります')
    if args.stage:
        have = {q.info.get('stage') for q in questions} - {None}
        M.need(set(args.stage) <= have, '--stage', f'その段階の問題がありません（あるもの: {"、".join(sorted(have)) or "なし"}）')
        questions = [q for q in questions if q.info['stage'] in args.stage]
    out = None if args.out is None else args.out if args.resume else T.output_path(args.out)

    version = choose_version(questions, args.engine_version)
    folder = D.ensure_engine(version, args.engine_dir or D.cache_root(), args.offline, allow_unverified=args.allow_unverified_engine)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in D.verify_engine(folder, version).items()}
    node = shutil.which('node')
    if not node or D.find_sandbox(os.path.realpath(node), folder, SEARCH) is None:
        raise D.EngineUnavailable('Node.js か、通信を隔離する手段（bwrap）がこの環境で使えないので、探索しません（隔離なしでは動かせません）')
    budget = {'timeout': args.timeout, 'max_nodes': args.max_nodes, 'max_iterations': args.max_iterations}
    ctx = Context(folder, version, D.Cards(D.find_cdb(args.cdb), D.load_ledger(folder)), budget)

    if out is None:
        reasons = blocked(questions[0].share, ctx.cards)
        row = {'status': 'out_of_scope', 'reasons': reasons} if reasons else solve(questions[0].share, ctx)[0]
        row.pop('route', None)  # url に入っている
        print(dump({'schema': ROW_SCHEMA, 'question_url': questions[0].url, 'budget': budget, **row}), end='')
        return 0 if row['status'] == 'found' else 1

    run = {'schema': RUN_SCHEMA, 'source': source, 'stages': sorted(set(args.stage)) or None, 'questions': len(questions), 'budget': budget,
           'engine_version': version, 'engine_sha256': digests, 'code_sha256': {p.name: F.sha(p) for p in (SEARCH, D.REPLAY)},
           'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if not args.resume:
        with T.staged(out) as tmp:
            (tmp / 'routes').mkdir()
            write_atomic(tmp / 'run.json', dump(run))
            (tmp / 'rows.jsonl').touch()
    with locked(out):
        check_run(out, run, args.retry_timeouts)
        journal = Journal(out / 'rows.jsonl')
        with journal.writing():
            left = search_all(out, questions, journal, ctx, retry, args.max_questions)
        if left:
            print(f'未処理が {left} 問残っています（--resume で続ける）→ {out}')
            return 1
        total = write_summary(out, F.read_json(out / 'run.json'), questions, journal)['total']
    print(f'{total["questions"]} 問: ' + '、'.join(f'{s} {total[s]}' for s in STATUSES) + f' → {out}')
    return 1 if source['kind'] == 'url' and not total['found'] else 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='問題の URL（d= だけでもよい）か、board_sim_collect_failures.py questions が書いた questions.jsonl')
    parser.add_argument('--out', type=Path, help='記録のフォルダ（新しく作る。--resume のときは前回のもの）。URL 1 件なら省け、結果を標準出力に出す')
    parser.add_argument('--resume', action='store_true', help='前回の続きから始める')
    parser.add_argument('--retry-timeouts', action='store_true', help='時間切れの問題も解き直す（--timeout などの上限を変えられる）')
    parser.add_argument('--retry-errors', action='store_true', help='エラーの問題も解き直す')
    parser.add_argument('--stage', action='append', default=[], help='この段階の問題だけを解く（core など。何度でも指定できる）')
    parser.add_argument('--timeout', type=bounded(float, 0.1, MAX_TIMEOUT), default=60.0, help='1 問あたりの探索の秒数（既定 60）')
    parser.add_argument('--max-nodes', type=bounded(int, 0, 10**15), default=0, help='1 問あたりの探索ノード数の上限（0.5 秒ごとに見る目安。既定 0 = なし）')
    parser.add_argument('--max-iterations', type=bounded(int, 0, 10**9), default=0, help='1 問あたりの、0.5 秒ごとの探索の反復回数の上限（既定 0 = なし）')
    parser.add_argument('--max-questions', type=bounded(int, 1, 10**9), help='今回探索する問題数の上限（残れば終了コード 1 で止まる）')
    parser.add_argument('--engine-version', help='探索に使うサイトのエンジンの版（既定は URL に書かれた版）')
    parser.add_argument('--engine-dir', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    parser.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    parser.add_argument('--allow-unverified-engine', action='store_true', help='SHA-256 が登録されていない版のエンジンも動かす（サイトのコードを無検証で信頼する）')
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
