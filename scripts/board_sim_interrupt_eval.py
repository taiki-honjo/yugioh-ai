#!/usr/bin/env python3
"""盤面シミュレーターの手順に、相手の手札誘発を 1 回だけ実際に撃ち、その局面から目標盤面へ立て直せるかを自動探索で調べる。

  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_interrupt_eval.py a.json b.json --offline \\
    [--traps default|all|ash,veiler,...] [--windows representative|all] [--max-windows 3] [--timeout 20] [--out report.json]

入力は board_sim_decode.py --json の出力か、board_sim_search.py の routes/<id>.json。発動も探索も、サイトのエンジンを手元で隔離して動かす。
見つけた立て直し手順は、別の隔離プロセスで再生し、目標盤面に届いたものだけを recovered にする。
仕組み・指標の意味・制約は docs/board-sim-interrupt-eval.md。

終了コード: 0=全部の窓に結果がある、1=調べられない手順か窓がある（--out には、その理由も書く）、2=入力・出力先の誤り、
3=エンジン・Node.js・bwrap が無い・カードが未収録、130=中断（--out は書かない）。
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_collect_decks as K  # noqa: E402
import board_sim_compare_routes as C  # noqa: E402
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402
import board_sim_search as S  # noqa: E402

SCAN = Path(__file__).with_name('board_sim_interrupt_scan.mjs')
CODE = (*S.CODE, SCAN, Path(__file__).resolve(), Path(C.__file__).resolve())  # 結果に影響するコード
SCHEMA = 'board-sim-interrupt-eval/1'
STATUSES = ('recovered', 'timeout', 'not_found', 'error')  # 後ろほど悪い。窓の結果は、相手の選択の組のうち最も悪いもの
METHODS = ('original', 'reused', 'search')  # 元の手順のまま、応答の番号は元と同じだが操作の中身が違う、探索で見つけた
DEFAULT_TIMEOUT = 20.0
DEFAULT_WINDOWS = 3     # --windows representative のときの、誘発ごとの上限
MAX_JOBS = 8
NAMES = {'recovered': '立て直し', 'not_found': '見つからず', 'timeout': '時間切れ', 'error': 'エラー', 'no_window': '窓なし'}


class Missed(D.RouteError):
    """処理が終わるまで再生できたが、目標盤面を満たさない。"""


class OpponentDependent(D.RouteError):
    """相手の選択によっては届かない手順。"""


class Route(NamedTuple):
    head: dict          # label・path・sha256
    share: dict         # D.decode_share と同じ形。goal と zones は、調べる目標
    steps: list[dict]   # 誘発なしの再生から作った手順
    owner: list[int]    # 応答の番号 → 手順の番号
    actions: list[Optional[dict]]   # 応答の番号 → 操作の中身（own_action）


class Rest(NamedTuple):
    """撃たれた後に残っている、元の手順。"""
    answers: list           # 応答
    actions: list[dict]     # 操作の中身（own_action。「発動しない」は除く）


class Settings(NamedTuple):
    ctx: S.Context
    windows: str
    max_windows: int    # 0 なら上限なし


# --- 入力 ---

def route_share(data: dict, where: str) -> dict:
    """手順の JSON（M.load_route 済み）→ 共有データと同じ形。"""
    goal, zones = data['goal'], [c['zone'] for c in data['goal']['field'] if 'zone' in c]
    share = {'engine_version': data.get('engine_version'), 'memo': '', 'main': [c['code'] for c in data['deck']['main']],
             'extra': [c['code'] for c in data['deck']['extra']], 'hand': [c['code'] for c in data['hand']],
             'goal': {g: [c['code'] for c in goal[g]] for g in D.GROUPS}, 'zones': zones or None, 'route': data['route'].get('raw')}
    M.need(isinstance(share['engine_version'], str), where, 'engine_version がありません')
    M.need(share['route'], where, 'route.raw がありません')
    try:
        D.check_route(share['route'])
    except D.ShareError as e:
        raise M.InputError(f'{where}: {e}') from e
    return share


def parse_goal(text: str) -> tuple[dict, Optional[list[int]]]:
    """--goal: {"field":[番号...],"hand":[...],"grave":[...],"removed":[...],"zones":[...]}。省いた場所は空。"""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as e:
        raise argparse.ArgumentTypeError(f'JSON として読めません: {e}') from e
    if not isinstance(data, dict) or not data.keys() <= {*D.GROUPS, 'zones'} or not all(D.is_codes(v) for v in data.values()):
        raise argparse.ArgumentTypeError('field・hand・grave・removed・zones に、番号の配列を書いてください')
    goal, zones = {g: data.get(g, []) for g in D.GROUPS}, data.get('zones')
    try:
        D.check_zones(zones, goal['field'])
    except D.ShareError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    if not any(goal.values()):
        raise argparse.ArgumentTypeError('目標盤面が空です')
    return goal, zones


def stage_goal(stage: str) -> tuple[dict, Optional[list[int]]]:
    """--stage: board_sim_collect_decks.py の段階（core など）か、設定名を付けた <設定>:<段階>。"""
    config, _, name = stage.rpartition(':')
    found = {(json.dumps(g.share()), g.zones): g for c in K.CONFIGS.values() if config in ('', c.name) for g in c.goals if g.id == name}
    known = '、'.join(dict.fromkeys(g.id for c in K.CONFIGS.values() for g in c.goals))
    M.need(found, '--stage', f'その段階はありません: {stage}（段階: {known}、設定: {"、".join(K.CONFIGS)}）')
    M.need(len(found) == 1, '--stage', f'設定によって目標が違います。<設定>:{name} の形で指定してください（設定: {"、".join(K.CONFIGS)}）')
    goal = next(iter(found.values()))
    return goal.share(), list(goal.zones) if goal.zones else None


def check_goal(share: dict, cards: D.Cards, where: str) -> None:
    """目標が、このデッキで作れる形で、エンジンも知っているカードか。"""
    try:
        D.encode_share({**share, 'route': None}, cards.canonical)
    except D.ShareError as e:
        raise M.InputError(f'{where}: {e}') from e
    M.need(not (reasons := S.blocked(share, cards)), where, '。'.join(reasons))


def opponent_cards(trap: C.Trap) -> dict[str, list[int]]:
    """相手のカード。誘発 1 枚と、その発動に要るカードだけ。残りは、エンジンが「不明なカード」で埋める。"""
    return {'deck': list(trap.deck), 'hand': [trap.code], 'extra': list(trap.extra)}


# --- エンジン ---

def scan(share: dict, ctx: S.Context, mode: str, cases: list[dict], **more: Any) -> list[dict]:
    """board_sim_interrupt_scan.mjs を隔離して 1 回動かす。→ cases と同じ順の結果。"""
    if not cases:
        return []
    piles = {k: v for k, v in D.engine_input(share, ctx.cards).items() if k != 'route'}
    try:
        code, out, err = D.run_isolated(ctx.folder, ctx.version, SCAN, {**piles, 'mode': mode, 'cases': cases, **more})
    except (OSError, subprocess.TimeoutExpired) as e:
        raise D.RouteError(f'エンジンを動かせません: {e}') from e
    if code:
        raise D.RouteError(f'エンジンの再生が失敗しました（終了コード {code}）: {err.decode("utf-8", "replace").strip()[-800:]}')
    return parse_scan(out, mode, len(cases))


def parse_scan(data: bytes, mode: str, count: int) -> list[dict]:
    """board_sim_interrupt_scan.mjs の出力を、使う前に型まで確かめる。"""
    def is_answers(value: Any) -> bool:
        try:
            D.check_route(value)
        except D.ShareError:
            return False
        return value is not None and len(value) <= D.MAX_RESPONSES

    def is_count(value: Any) -> bool:
        return D.is_int(value) and value >= 0

    def is_choice(c: Any) -> bool:
        return isinstance(c, dict) and is_count(c.get('of')) and (c.get('none') is True or is_count(c.get('option')) or all(is_count(c.get(k)) for k in ('code', 'controller', 'location', 'sequence')))

    def is_node(n: Any) -> bool:
        return (isinstance(n, dict) and is_answers(n.get('prefix')) and isinstance(n.get('ended'), bool)
                and isinstance(n.get('choices'), list) and all(map(is_choice, n['choices'])))

    def is_text(value: Any) -> bool:
        return value is None or isinstance(value, str)

    def is_result(r: Any) -> bool:
        if not isinstance(r, dict):
            return False
        if 'failed' in r:
            return isinstance(r['failed'], str)
        if mode == 'windows':
            return (is_text(r.get('error')) and isinstance(r.get('windows'), list)
                    and all(isinstance(w, dict) and is_count(w.get('at')) and is_count(w.get('description')) for w in r['windows']))
        if mode == 'fire':
            return (is_count(r.get('at')) and is_count(r.get('fired')) and isinstance(r.get('variants'), list) and bool(r['variants'])
                    and all(is_node(v) and isinstance(v.get('outcomes'), list) and all(map(is_node, v['outcomes'])) for v in r['variants']))
        return (isinstance(r.get('ok'), bool) and isinstance(r.get('dependent'), bool) and is_text(r.get('error')) and isinstance(r.get('routes'), list)
                and all(isinstance(x, dict) and is_answers(x.get('responses')) and is_answers(x.get('answers')) for x in r['routes'])
                and (bool(r['routes']) and not r['dependent'] if r['ok'] else bool(r['routes']) == r['dependent']))

    try:
        out = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError) as e:
        raise D.RouteError(f'再生の出力を JSON として読めません: {e}') from e
    results = out.get('results') if isinstance(out, dict) else None
    if not isinstance(results, list) or len(results) != count or not all(map(is_result, results)):
        raise D.RouteError('再生の出力の構造が不正です')
    return results


def replay(share: dict, ctx: S.Context, answers: list, opponent: Optional[dict] = None) -> dict:
    """探索とは別の隔離プロセスで全応答を再生し、目標に届くことを確かめる。→ D.describe_trace の結果。

    妨害あり（opponent）のときは、チェーンや効果の処理が全部終わった局面でだけ、目標を判定する。"""
    payload = {**D.engine_input(share, ctx.cards), 'route': answers, **({'opponent': opponent} if opponent else {})}
    trace = D.run_engine(ctx.folder, payload, version=ctx.version)
    result = D.describe_trace(answers, trace, ctx.cards)
    if result['status'] != 'complete':
        raise D.RouteError(f'最後まで再生できません: {result["error"]}')
    if opponent and not is_settled(trace.get('next_prompt')):
        raise D.RouteError('チェーンか効果の処理が残っているので、目標盤面を判定できません')
    if not D.goal_reached(share, result['final_board'], ctx.cards):
        raise Missed('最後まで再生しても、目標盤面を満たしません')
    return result


def is_settled(prompt: Any) -> bool:
    """再生の最後の問い合わせ（next_prompt）が、ターン終了（None）か、自分のメインフェイズの操作待ちか。"""
    if prompt is None:
        return True
    try:
        parsed = D.parse_prompt(bytes.fromhex(prompt))
    except (TypeError, ValueError) as e:
        raise D.RouteError(f'再生の最後の問い合わせを読めません: {e}') from e
    return parsed['kind'] == 'idle' and parsed['player'] == 0


# --- 立て直し ---

def own_action(response: dict, cards: D.Cards) -> Optional[dict]:
    """自分の操作の中身（発動したカードと効果、対象、場所など）を、比べられる形にする。相手の操作と「発動しない」は None。

    応答の番号や候補の並び順は含めない。カードの位置は、場にあるときだけ比べる（手札などの並びは、妨害で変わり得る）。"""
    action = response['action']
    if response['candidates']['player'] != 0 or action['type'] == 'pass' or (action['type'] == 'no' and 'card' in action):
        return None

    def plain(value: Any) -> Any:
        if isinstance(value, list):
            return [plain(v) for v in value]
        if not isinstance(value, dict):
            return value
        skip = {'index'} if 'code' not in value or value.get('location') in ('mzone', 'szone') else {'index', 'sequence'}
        return {k: cards.canonical(v) if k == 'code' else plain(v) for k, v in value.items() if k not in skip}
    return plain(action)


def response_effects(result: dict, cards: D.Cards) -> dict[int, list[tuple[int, int, int]]]:
    """応答番号 → その手順で記録された効果（(効果カード, 効果番号, 使用カード)）。"""
    return {s['responses'][0]: [(cards.canonical(e['code']), e['number'], cards.canonical(e['user'])) for e in s['effects']]
            for s in result.get('steps', []) if s.get('responses') and s.get('effects')}


def trace_actions(result: dict, start: int, cards: D.Cards) -> list[dict]:
    """応答 start 以降の自分の操作（記録された効果番号も含む）。"""
    effects = response_effects(result, cards)
    out = []
    for r in result['responses'][start:]:
        if (a := own_action(r, cards)) is not None:
            out.append({**a, 'effects': effects[r['index']]} if r['index'] in effects else a)
    return out


def verify(share: dict, ctx: S.Context, opponent: dict, node: dict, answers: list, fired: int, actions: Optional[list[dict]] = None) -> dict:
    """node の局面から answers を入れると、その後の相手の選択がどれでも目標に届くことを確かめる。→ 記録する項目。

    actions（元の手順の残りの操作）を渡すと、どの再生でも操作の中身・記録効果まで同じときだけ、method を original にする。"""
    done = scan(share, ctx, 'check', [{'opponent': opponent, 'prefix': node['prefix'], 'answers': answers}])[0]
    if failed := done.get('failed'):
        raise D.RouteError(failed)
    results: list[dict] = []
    missed: list[Missed] = []
    for route in done['routes']:
        try:
            results.append(replay(share, ctx, route['responses'], opponent))
        except Missed as e:
            missed.append(e)
    if not done['ok']:
        if results:
            raise OpponentDependent(done['error'] or '相手の選択によって手順が通りません')
        if missed:
            raise missed[0]
        raise D.RouteError(done['error'] or '手順が通りません')
    if missed:
        raise OpponentDependent(f'相手の選択 {len(done["routes"])} 通りのうち {len(missed)} 通りで、目標盤面に届きません') if results else missed[0]
    same = actions is not None and all(trace_actions(result, fired, ctx.cards) == actions for result in results)
    steps = [s for s in results[0]['steps'] if s['responses'][-1] >= fired]
    first = done['routes'][0]
    return {'method': 'search' if actions is None else 'original' if same else 'reused', 'answers': first['answers'], 'responses': first['responses'],
            'opponent_branches': len(results), 'steps': [s['title'] for s in steps], 'final_board': results[0]['final_board']}


def solve(share: dict, ctx: S.Context, opponent: dict, node: dict, fired: int, rest: Rest) -> dict:
    """1 つの局面から目標へ。まず元の手順の残りをそのまま続け、だめなら探索する。"""
    start = time.monotonic()

    def done(status: str, **more: Any) -> dict:
        return {'prefix': node['prefix'], 'status': status, 'method': None, 'reason': None, 'proven': False, 'nodes': 0, **more, 'elapsed_ms': round((time.monotonic() - start) * 1000)}

    # 自分にチェーンの機会が増えたときは、チェーンせずに続ける。ターンが終わっていれば、今の盤面がそのまま目標を満たすかだけを見る
    for answers in ([],) if node['ended'] else (rest.answers, [-1, *rest.answers]):
        try:
            return done('recovered', **verify(share, ctx, opponent, node, answers, fired, rest.actions))
        except D.EngineUnavailable:
            raise
        except D.RouteError as e:
            failure = e
    if node['ended']:
        return done('not_found', reason='turn_ended', proven=True) if isinstance(failure, Missed) else done('error', error=str(failure))
    payload = {**S.search_input(share, ctx), 'opponent': opponent, 'prefix': node['prefix']}
    try:
        code, out, err = D.run_isolated(ctx.folder, ctx.version, S.SEARCH, payload, timeout=ctx.budget['timeout'] + S.GRACE, limits=(S.MAX_STDOUT, D.MAX_STDERR))
        if code:
            raise D.RouteError(f'探索が失敗しました（終了コード {code}）: {err.decode("utf-8", "replace").strip()[-800:]}')
        found = S.parse_result(out)
    except D.EngineUnavailable:
        raise
    except subprocess.TimeoutExpired:
        return done('timeout', reason='hard_timeout')
    except (OSError, D.RouteError) as e:
        return done('error', error=str(e))
    row = {k: found[k] for k in ('reason', 'proven', 'nodes')}
    if row['proven'] and any(ctx.cards.canonical(c) not in ctx.cards.supported for k in ('main', 'extra') for c in share[k]):
        row.update(proven=False, reason='exhausted_without_unknown')
    if found['status'] != 'found':
        return done(found['status'], **row, **({'error': found['error']} if 'error' in found else {}))
    failures = []
    for answers in found['routes']:
        try:
            return done('recovered', **row, **verify(share, ctx, opponent, node, answers, fired))
        except D.EngineUnavailable:
            raise
        except D.RouteError as e:
            failures.append(e)
    if all(isinstance(e, OpponentDependent) for e in failures):  # 手順は正しく動くが、立て直しとは言えない。ほかに手順が無いとも言えない
        return done('not_found', **{**row, 'reason': 'opponent_dependent', 'proven': False})
    return done('error', **row, error=f'見つけた手順 {len(failures)} 本が、どれも検証に通りません: {failures[0]}')


def worst(rows: list[dict]) -> dict:
    """相手が選ぶときの結果: 最も悪いもの。同じ悪さなら、証明できたもの、先のものの順。"""
    return max(rows, key=lambda r: (STATUSES.index(r['status']), bool(r.get('proven'))))


def best(rows: list[dict]) -> dict:
    """自分が選ぶときの結果: 立て直せるものがあればそれ。無ければ、まだ分からないものを優先する。

    全部の選択肢で「届かない」と証明できたときだけ、proven の not_found になる。"""
    order = ('recovered', 'timeout', 'error', 'not_found')
    return min(rows, key=lambda r: (order.index(r['status']), bool(r.get('proven'))))


def solve_variant(share: dict, ctx: S.Context, opponent: dict, variant: dict, fired: int, rest: Rest) -> dict:
    """相手の選択の 1 組。自分にチェーンの機会があるときは、チェーンする・しないのどちらで立て直せてもよい。

    チェーンの機会からの探索は、どのカードをチェーンする手順も、しない手順も含む。ただし、誘発の処理中に相手の選択が分かれる（破壊する対象など）と
    きは、そのどれになっても立て直せることを、チェーンしない局面ごとに確かめる必要があるので、そちらを先に調べる。"""
    outcomes = variant['outcomes']
    if not outcomes:
        return solve(share, ctx, opponent, variant, fired, rest)

    def chained() -> dict:
        return solve(share, ctx, opponent, variant, fired, rest)

    def passed() -> dict:
        rows = [{**solve(share, ctx, opponent, o, fired, rest), 'choices': o['choices']} for o in outcomes]
        bad = {k: v for k, v in worst(rows).items() if k != 'choices'}
        if len(rows) == 1:
            return bad
        if bad['status'] == 'recovered':
            bad['method'] = max((r['method'] for r in rows), key=METHODS.index)  # 全部が元の手順のままのときだけ original
        return {**bad, 'outcomes': rows}

    rows = []
    for attempt in (passed, chained) if len(outcomes) > 1 else (chained, passed):
        rows.append(attempt())
        if rows[-1]['status'] == 'recovered':
            return rows[-1]
    return best(rows)


# --- 窓 ---

def pick_windows(windows: list[dict], mode: str, limit: int) -> list[int]:
    """調べる窓の番号。representative は手順ごとに最初の 1 つ。上限を超えたら、最初と最後を含めて均等に間引く。"""
    chosen = list(range(len(windows)))
    if mode == 'representative':
        chosen = [i for i in chosen if i == 0 or windows[i]['step'] != windows[i - 1]['step']]
    if limit and len(chosen) > limit:
        chosen = [chosen[round(k * (len(chosen) - 1) / max(1, limit - 1))] for k in range(limit)]
    return chosen


def choice_text(choices: list[dict], cards: D.Cards) -> str:
    def one(c: dict) -> str:
        if 'none' in c:
            return '選ばない'
        if 'option' in c:
            return f'選択肢{c["option"] + 1}'
        place = D.LOCATIONS.get(c['location'] & ~D.OVERLAY, '')
        where = D.ZONES[D.zone_index(place, c['sequence'])] if place in ('mzone', 'szone') else D.LOCATION_NAMES.get(place, '不明な場所')
        return f'{cards.name(c["code"])}（{where}）'
    return '、'.join(map(one, choices))


def evaluate_window(route: Route, ctx: S.Context, opponent: dict, window: dict, shot: dict) -> dict:
    """1 つの窓。相手の選択の組ごとに調べ、最も悪いものを窓の結果にする。"""
    base = {k: window[k] for k in ('index', 'at', 'step', 'title')}
    if 'failed' in shot:
        return {**base, 'status': 'error', 'error': shot['failed'], 'variants': []}
    rest = Rest(route.share['route'][shot['at']:], [a for a in route.actions[shot['at']:] if a])
    variants = [{'choices': choice_text(v['choices'], ctx.cards), 'chain_chance': bool(v['outcomes']),
                 **solve_variant(route.share, ctx, opponent, v, shot['fired'], rest)} for v in shot['variants']]
    for v in variants:
        for o in v.get('outcomes', []):
            o['choices'] = choice_text(o['choices'], ctx.cards)
    return {**base, 'status': worst(variants)['status'], 'variants': variants}


def summarize(key: str, total: int, rows: list[dict]) -> dict:
    """誘発 1 種の集計。率の分母は、調べた窓（時間切れとエラーも含む）。"""
    count = Counter(r['status'] for r in rows)
    bad = worst(rows) if rows else None
    return {'code': C.TRAPS[key].code, 'name': C.TRAPS[key].name, 'status': bad['status'] if bad else 'no_window', 'windows_total': total, 'windows_tested': len(rows),
            'counts': {s: count[s] for s in STATUSES}, 'error': None,
            'recovered_by_original': sum(r['status'] == 'recovered' and all(v['method'] == 'original' for v in r['variants']) for r in rows), 'not_found_proven': sum(r['status'] == 'not_found' and all(v['proven'] for v in r['variants'] if v['status'] == 'not_found') for r in rows),
            'recovery_rate': round(count['recovered'] / len(rows), 4) if rows else None,
            'worst_window': {k: bad[k] for k in ('index', 'step', 'title', 'status')} if bad and bad['status'] != 'recovered' else None, 'windows': rows}


def prepare(head: dict, data: dict, goal: Optional[tuple], ctx: S.Context) -> Route:
    """誘発なしで再生し、元の手順が元の目標に届くことを確かめてから、調べる目標に差し替える。"""
    share = route_share(data, head['path'])
    base = replay(share, ctx, share['route'])
    owner = [r['step'] for r in base['responses']]
    if goal:
        share = {**share, 'goal': goal[0], 'zones': goal[1]}
    effects = response_effects(base, ctx.cards)
    actions = [{**a, 'effects': effects[r['index']]} if a is not None and r['index'] in effects else a
               for r in base['responses'] for a in (own_action(r, ctx.cards),)]
    return Route(head, share, base['steps'], owner, actions)


def find_windows(route: Route, traps: list[str], settings: Settings) -> dict[str, tuple[int, list[dict], Optional[str]]]:
    """誘発 → (窓の総数, 調べる窓, 調べられない理由)。"""
    cases = [{'code': settings.ctx.cards.canonical(C.TRAPS[k].code), 'opponent': opponent_cards(C.TRAPS[k])} for k in traps]
    out: dict[str, tuple[int, list[dict], Optional[str]]] = {}
    for key, found in zip(traps, scan(route.share, settings.ctx, 'windows', cases, route=route.share['route'])):
        if reason := found.get('failed') or found.get('error'):
            out[key] = (0, [], reason)
            continue
        rows = []
        for i, w in enumerate(found['windows']):
            step = route.owner[w['at'] - 1] if w['at'] else 0  # 直前に入れた応答の手順。最初の応答より前は 0（board_sim_compare_routes.py と同じ）
            rows.append({'index': i + 1, 'at': w['at'], 'step': step, 'title': route.steps[step - 1]['title'] if step else '（最初の操作の前）'})
        out[key] = (len(rows), [rows[i] for i in pick_windows(rows, settings.windows, settings.max_windows)], None)
    return out


def evaluate(route: Route, traps: list[str], settings: Settings, pool: ThreadPoolExecutor) -> dict:
    """1 本の手順。窓ごとの探索は pool で並行に動かす。"""
    ctx, share = settings.ctx, route.share
    found = find_windows(route, traps, settings)
    todo = [(k, w) for k in traps for w in found[k][1]]
    shots = scan(share, ctx, 'fire', [{'code': ctx.cards.canonical(C.TRAPS[k].code), 'opponent': opponent_cards(C.TRAPS[k]), 'window': w['index'] - 1} for k, w in todo],
                 route=share['route'])
    jobs = [(k, w, pool.submit(evaluate_window, route, ctx, opponent_cards(C.TRAPS[k]), w, shot)) for (k, w), shot in zip(todo, shots)]
    rows: dict[str, list[dict]] = {k: [] for k in traps}
    for n, (key, window, job) in enumerate(jobs, 1):
        row = job.result()
        rows[key].append(row)
        print(f'[board-sim-interrupt] {route.head["label"]} {n}/{len(jobs)} {C.TRAPS[key].short} 窓{window["index"]}（手順 {window["step"]}）: {NAMES[row["status"]]}',
              file=sys.stderr, flush=True)
    reports = {k: summarize(k, found[k][0], rows[k]) for k in traps}
    for k in traps:
        if found[k][2]:
            reports[k].update(status='error', error=found[k][2])  # 窓なしと取り違えないようにする
    return {'status': 'evaluated', 'traps': reports}


# --- 出力 ---

def to_text(report: dict) -> str:
    lines = []
    for r in report['routes']:
        lines += ['', f'■ {r["label"]}（初手: {"、".join(r["hand"])}）']
        if r['status'] != 'evaluated':
            lines.append(f'  ★調べられませんでした: {r["reason"]}')
            continue
        goal = '、'.join(f'{D.GROUP_NAMES[g]}: {"・".join(names)}' for g, names in r['goal'].items() if names)
        lines.append(f'  目標: {goal}')
        rows: list[list[Any]] = [['結果', '誘発', '調べた窓/全部', '立て直し(元の手順のまま)', '見つからず(証明)', '時間切れ', 'エラー', '成功率', '最悪の窓']]
        for t in r['traps'].values():
            w, n = t['worst_window'], t['counts']
            rows.append([NAMES[t['status']], t['name'], f'{t["windows_tested"]}/{t["windows_total"]}', f'{n["recovered"]}({t["recovered_by_original"]})', f'{n["not_found"]}({t["not_found_proven"]})',
                         n['timeout'], n['error'], None if t['recovery_rate'] is None else f'{t["recovery_rate"]:.0%}',
                         w and f'手順{w["step"]} {w["title"]}'])
        lines += C.table(rows)
        for t in r['traps'].values():
            if t['error']:
                lines.append(f'  ★{t["name"]}: {t["error"]}')
            for window in t['windows']:
                if errors := [window['error']] if 'error' in window else [v['error'] for v in window['variants'] if 'error' in v]:
                    lines.append(f'  ★{t["name"]} 窓{window["index"]}: {errors[0]}')
    s = report['settings']
    lines += ['', f'窓の選び方: {s["windows"]}（誘発ごとの上限 {s["max_windows"] or "なし"}）、探索 {s["timeout"]:g} 秒/局面。時間切れは「立て直せない」ことを意味しない']
    return '\n'.join([*lines[1:], ''])


def has_error(route: dict) -> bool:
    return route['status'] != 'evaluated' or any(t['status'] == 'error' for t in route['traps'].values())


# --- 入口 ---

def run(args: argparse.Namespace) -> int:
    with C.output(args.out) as write:  # 書けない出力先は、探索を始める前に断る
        loaded = C.load_routes(args.routes)
        goal = args.goal or (stage_goal(args.stage) if args.stage else None)
        versions = {str(d.get('engine_version'))[:80] for _, d in loaded}
        M.need(len(versions) == 1, 'エンジンの版', f'手順によって違うので、分けて実行してください（{"、".join(sorted(versions))}）')
        version = versions.pop()
        folder, blobs = S.load_engine(version, args)
        node = shutil.which('node')
        if not node or D.find_sandbox(os.path.realpath(node), folder, SCAN) is None:
            raise D.EngineUnavailable('Node.js か、通信を隔離する手段（bwrap）がこの環境で使えないので、動かしません（隔離なしでは動かせません）')
        cards, cdb_sha256 = S.load_cards(D.find_cdb(args.cdb), D.parse_ledger(blobs['cards.json']))
        missing = [C.TRAPS[k].name for k in args.traps for c in (C.TRAPS[k].code, *C.TRAPS[k].deck, *C.TRAPS[k].extra) if cards.canonical(c) not in cards.supported]
        if missing:
            raise M.Unavailable(f'エンジン {version} に収録されていないカードが要る誘発です: {"、".join(dict.fromkeys(missing))}')
        ctx = S.Context(folder, version, cards, {**S.DEFAULT_BUDGET, 'timeout': args.timeout})
        limit = args.max_windows if args.max_windows is not None else DEFAULT_WINDOWS if args.windows == 'representative' else 0
        settings = Settings(ctx, args.windows, limit)
        for head, data in loaded:
            share = route_share(data, head['path'])
            check_goal({**share, **({'goal': goal[0], 'zones': goal[1]} if goal else {})}, cards, f'{head["path"]} の目標')

        routes = []
        pool = ThreadPoolExecutor(args.jobs)
        try:
            for head, data in loaded:
                row = {**head, 'hand': [cards.name(c['code']) for c in data['hand']]}
                try:
                    route = prepare(head, data, goal, ctx)
                    row['goal'] = {g: [cards.name(c) for c in route.share['goal'][g]] for g in D.GROUPS}
                    routes.append({**row, 'zones': route.share['zones'], **evaluate(route, args.traps, settings, pool)})
                except D.EngineUnavailable:
                    raise
                except D.RouteError as e:
                    routes.append({**row, 'status': 'failed', 'reason': str(e)})
        finally:
            pool.shutdown(cancel_futures=True)  # 動いている探索は、時間の上限で必ず終わる
        report = {'schema': SCHEMA, 'engine_version': version, 'code_sha256': {p.name: S.F.sha(p) for p in CODE}, 'cdb_sha256': cdb_sha256,
                  'settings': {'traps': args.traps, 'windows': args.windows, 'max_windows': limit, 'timeout': args.timeout, 'stage': args.stage, 'goal_overridden': goal is not None},
                  'routes': routes}
        sys.stdout.write(to_text(report))
        if args.out:
            write(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
            print(f'詳細: {args.out}')
    return int(any(map(has_error, routes)))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('routes', nargs='+', help='手順の JSON（board-sim-decode/1）')
    parser.add_argument('--traps', type=C.parse_traps, default='default',
                        help=f'撃つ誘発。default（{len(C.DEFAULT)} 種）、all（{len(C.TRAPS)} 種）、名前をカンマで並べたもの。名前: {", ".join(C.TRAPS)}')
    parser.add_argument('--windows', choices=('representative', 'all'), default='representative', help='representative: 手順ごとに最初の窓だけ（既定）。all: 全部の窓')
    parser.add_argument('--max-windows', type=S.bounded(int, 0, 10000),
                        help=f'誘発ごとに調べる窓の上限。超えたら均等に間引く。0 はなし（既定: representative は {DEFAULT_WINDOWS}、all はなし）')
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--goal', type=parse_goal, help='目標盤面を差し替える。{"field":[番号...],"hand":[...],"grave":[...],"removed":[...]} の JSON')
    target.add_argument('--stage', help='目標盤面を、board_sim_collect_decks.py の段階（core など。<設定>:<段階> も可）に差し替える')
    parser.add_argument('--timeout', type=S.bounded(float, 0.1, S.MAX_TIMEOUT), default=DEFAULT_TIMEOUT, help=f'1 局面あたりの探索の秒数（既定 {DEFAULT_TIMEOUT:g}）')
    parser.add_argument('--jobs', type=S.bounded(int, 1, MAX_JOBS), default=1, help='同時に調べる窓の数（既定 1。1 つ増やすごとに MEM を 1500M、CPUS を 1 増やす）')
    parser.add_argument('--out', type=Path, help='詳細な JSON の出力先（新しく作る）')
    parser.add_argument('--engine-dir', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    parser.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    parser.add_argument('--cdb', metavar='PATH', help='カード名に使う cards.cdb（既定: 自動で探す）')
    args = parser.parse_args(argv)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        return run(args)
    except KeyboardInterrupt:
        print('[board-sim-interrupt] 中断しました', file=sys.stderr)
        return 130
    except (M.InputError, D.ShareError) as e:
        print(f'[board-sim-interrupt] エラー: {e}', file=sys.stderr)
        return 2
    except (D.RouteError, M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-interrupt] エラー: {e}', file=sys.stderr)
        return 3
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    raise SystemExit(main())
