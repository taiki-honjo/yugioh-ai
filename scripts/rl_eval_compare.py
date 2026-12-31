#!/usr/bin/env python3
"""2 つのモデルの独立評価を、同じ配牌どうしの対で比べる（標準ライブラリだけ、読み取り専用）。

  python3 scripts/rl_eval_compare.py --a run-r6-s0060-eval-s2026* --b run-r7-s0059-eval-s2026* [--json] [--strict]

--a / --b には、評価ラン（evals/ に JSON が 1 つ）か evals/*.json を直接、シードごとに複数渡せる。差はすべて B − A。

比較の前に条件差とデータ異常を調べ、「警告」に出す。--strict では、警告があれば比較せず終了コード 1 で終わる。
  ・自陣無効化ガード（対局結果と、その評価を担当したワーカーごとの起動記録）。差・ワーカー間の混在・記録なしを警告する。
    ガードは有効なときだけ記録を残すので、無効だった評価は「確認できない」になる。
  ・相手の一覧（A/B どうしと、config の設定）とモデルハッシュ、評価したモデル、学習側デッキ、評価シード、組数、計算装置
  ・配牌キー（配牌シード・相手・ペア番号・先後）の欠落・重複・片側だけの存在、異常終了、集計値との不一致
self は相手が評価対象自身で条件が揃わないので、全体に入れず別枠に出す。

統計:
  ・勝率 = 勝ち / 局数（引分は勝ちに数えない）。得点率 = (勝ち + 引分の半分) / 局数。
  ・p 値は両側。局単位は同じ配牌の差の分散による z 検定（不一致が 25 局未満なら McNemar の正確検定）。
  ・同じ配牌シードを全相手・両先後で使うので、局どうしは独立でない。配牌シード単位でも、クラスタ標準誤差の z 検定をする。
    差が動いたシードが 25 個未満か、標準誤差が 0 のときは、シードごとの差の符号を入れ替える正確検定もする。
  ・判定用の p は、全体・各表とも、これらのうち最大の値。配牌シードが 1 個なら検定できないので判定不能とする。
    相手別・先後別などは、表ごとに Holm 法で多重比較を補正した p で判定する。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

POINTS = {'win': 1.0, 'draw': 0.5, 'loss': 0.0}
SEATS = {0: '先攻', 1: '後攻'}
GUARD_LINE = re.compile(r'^SELF_NEGATE_GUARD scope=(\S+)')
NO_GUARD, UNKNOWN_GUARD = '有効化の記録なし', '不明（ログなし）'
SMALL = 25  # 不一致がこれ未満なら正確検定
Key = tuple  # (配牌シード, 相手, ペア番号, 先後)


# ------------------------------------------------------------------ 読み込み
def eval_file(path: Path) -> Path:
    if path.is_file():
        return path
    found = sorted((path / 'evals').glob('*.json'))
    if len(found) != 1:
        raise ValueError(f'{path}: evals/*.json が {len(found)} 個ある。評価の JSON を直接指定する' if found
                         else f'{path}: evals/*.json がない')
    return found[0]


def scope_of(x) -> str:
    return f"scope={x.get('scope') if isinstance(x, dict) else x}"


def task_key(d: dict) -> tuple:
    return (d.get('task'), d.get('opp'))


def scan_guard_log(path: Path, label: str) -> tuple[bool, set[str], Counter]:
    """(この評価の対局を担当した記録があるか, そのときのガード, 対局タスクの件数)。担当の記録がなければ、ログ全体に出るガードを返す。

    ガードの行はプロセスの起動時に出る。追記されたログで前のプロセスの記録を引き継がないよう、起動の記録ごとに切り替える。"""
    pending = current = None
    used: set[str] = set()
    every: set[str] = set()
    tasks: Counter = Counter()
    with path.open(errors='replace') as f:
        for line in f:
            if m := GUARD_LINE.match(line):
                pending = current = f'scope={m[1]}'
                every.add(current)
                continue
            d = event_of(line)
            if d.get('event') in ('eval-worker-ready', 'start'):
                current, pending = pending, None
            elif is_battle_task(d, label):
                used.add(current or NO_GUARD)
                tasks[task_key(d)] += 1
            elif d.get('event') == 'eval' and d.get('label') == label:
                used.add(current or NO_GUARD)
    return bool(used), used or every or {NO_GUARD}, tasks


def event_of(line: str) -> dict:
    if '"event"' not in line:
        return {}
    try:
        d = json.loads(line.removeprefix('LOG '))
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


def is_battle_task(d: dict, label: str) -> bool:
    return d.get('event') == 'eval-task' and d.get('label') == label and d.get('kind') != 'opening'


def worker_guards(run: Path | None, config: dict, label: str) -> dict[str, set[str]]:
    """この評価の対局を担当したプロセスごとのガード。非同期評価なら eval-queue のワーカー、そうでなければ学習本体。"""
    if run is None:
        return {}
    queue = run / 'eval-queue'
    names = {p.stem for pat in ('worker*.out', 'worker*.jsonl') for p in queue.glob(pat)}
    names |= {f'worker{i}' for i in range(int((config.get('async_eval') or {}).get('workers') or 0))}
    if not names:
        log = run / 'stdout.log'
        return {'stdout.log': scan_guard_log(log, label)[1] if log.is_file() else {UNKNOWN_GUARD}}
    joined, guards, logged = set(), {}, False
    for n in sorted(names):
        out, rows = queue / f'{n}.out', queue / f'{n}.jsonl'
        seen, guards[n], out_tasks = scan_guard_log(out, label) if out.is_file() else (False, {UNKNOWN_GUARD}, Counter())
        if rows.is_file():
            row_tasks: Counter = Counter()
            with rows.open(errors='replace') as f:
                for line in f:
                    d = event_of(line)
                    if is_battle_task(d, label):
                        row_tasks[task_key(d)] += 1
            if row_tasks:
                missing_in_out = any(v > out_tasks[k] for k, v in row_tasks.items())
                if not seen:  # 担当したのに .out に残っていない（再起動で上書きされたなど）
                    seen, guards[n] = True, {UNKNOWN_GUARD}
                elif missing_in_out:  # .out に一部タスクしか残っていない（部分上書きなど）
                    guards[n] = guards[n] | {UNKNOWN_GUARD}
        if seen or not (out.is_file() or rows.is_file()):  # 記録が丸ごとないワーカーは、不参加と決められない
            joined.add(n)
            logged |= seen
    # 担当の記録がまったくなければ、全ワーカーが参加したとみなす
    return {n: guards[n] for n in sorted(joined if logged else names)}


def read_guard(run: Path | None, config: dict, games: dict, label: str) -> dict:
    """記録に残るガード。values = 見つかった設定（2 種類以上なら混在）、by = 出所ごとの設定。"""
    by = worker_guards(run, config, label)
    recorded = [(g.get('result') or {}).get('self_negate_guard') or g.get('self_negate_guard') for gs in games.values() for g in gs]
    if any(recorded):
        if all(recorded):  # 全局に記録があれば、起動記録がないワーカーがあっても確定できる
            by = {n: v - {NO_GUARD, UNKNOWN_GUARD} for n, v in by.items()}
        by['対局結果'] = {scope_of(x) if x else NO_GUARD for x in recorded}
    if config.get('self_negate_guard'):
        by['config'] = {scope_of(config['self_negate_guard'])}
    by = {n: sorted(v) for n, v in by.items() if v}
    return dict(values=sorted({x for v in by.values() for x in v}) or [UNKNOWN_GUARD], by=by)


def evaluated_model(run: Path | None, config: dict, label: str) -> str | None:
    """評価したモデルの base:head。学習ランの途中評価は log.jsonl の checkpoint から引く。"""
    if run and (run / 'log.jsonl').is_file():
        with (run / 'log.jsonl').open(errors='replace') as f:
            for line in f:
                if '"checkpoint"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get('event') == 'checkpoint' and d.get('id') == label and d.get('base_sha256'):
                    return f"{d['base_sha256']}:{d.get('head_sha256')}"
    start = config.get('start') or {}
    return f"{start['base_sha256']}:{start.get('head_sha256')}" if label == 'start' and start.get('base_sha256') else None


def load_source(path: Path) -> dict:
    file = eval_file(path)
    data = json.loads(file.read_text())
    if not isinstance(data, dict) or not isinstance(data.get('games'), dict):
        raise ValueError(f'{file}: 対局ごとの結果（games）がない')
    run = file.parent.parent if file.parent.name == 'evals' else None
    try:
        config = json.loads((run / 'config.json').read_text()) if run else None
    except (OSError, ValueError):
        config = None
    c = config or {}
    label = data.get('label') or file.stem
    guard = read_guard(run, c, data['games'], label)
    configured = set(c.get('opponents') or {})
    if config is not None and c.get('self_opponent', True):
        configured.add('self')
    return dict(name=run.name if run else file.name, file=str(file), label=label, has_config=config is not None,
                guard=' / '.join(guard['values']), guard_values=guard['values'], guard_by=guard['by'], configured=configured,
                model=evaluated_model(run, c, label), role=(c.get('start') or {}).get('role'),
                conditions={'評価シード': c.get('seed'), '学習側デッキ': (c.get('start') or {}).get('deck'),
                            '組数': (c.get('rl') or {}).get('eval_pairs'),
                            '計算装置': (c.get('async_eval') or {}).get('platform')},
                opponents={k: (v.get('deck'), v.get('base_sha256'), v.get('head_sha256')) for k, v in (c.get('opponents') or {}).items()},
                games=data['games'], battles=data.get('battles') or {}, excluded=data.get('excluded_pairs') or {})


def load_side(name: str, paths: list[Path], warnings: list[str]) -> dict:
    """1 つの評価対象。games = 有効な局、bad = 比較に使えないキー。"""
    sources = [load_source(p) for p in paths]
    games: dict[Key, str] = {}
    copies: Counter = Counter()
    bad: set[Key] = set()
    for s in sources:
        lacking = [o for o, gs in s['games'].items() if not gs]
        if lacking:
            warnings.append(f"{name} {s['name']}: 対局が 0 件の相手がある: {', '.join(lacking)}")
        invalid = 0
        for opp, gs in s['games'].items():
            tally: Counter = Counter()
            pairs: dict = defaultdict(set)
            broken = set()
            for g in gs:
                deal = (g.get('seed'), opp, g.get('pair'))
                key = (*deal, g.get('candidate_seat'))
                if None in key or key[3] not in SEATS:
                    warnings.append(f"{name} {s['name']}: 配牌キーが欠けた局がある: {opp} {g.get('name')}（除外）")
                    continue
                copies[key] += 1
                pairs[deal].add(key[3])
                r = g.get('result') or {}
                if g.get('error') or r.get('kind') != 'natural' or r.get('outcome') not in POINTS:
                    invalid += 1
                    broken.add(deal)
                    continue
                tally[r['outcome']] += 1
                games.setdefault(key, r['outcome'])
            half = [d for d, seats in pairs.items() if len(seats) < 2]
            if half:
                warnings.append(f"{name} {s['name']}: {opp} に先後の片方しかない配牌が {len(half)} 組ある")
            expected = s['conditions']['組数']
            if expected and len(pairs) != expected:
                warnings.append(f"{name} {s['name']}: {opp} の配牌が {len(pairs)} 組で、設定の {expected} 組と違う")
            # 公式集計と同じく、異常終了の局は先後の組ごと除く
            bad |= {(*d, seat) for d in broken for seat in SEATS}
            b = s['battles'].get(opp)
            if b and not broken and [tally[k] for k in ('win', 'loss', 'draw')] != [b.get(k) for k in ('wins', 'losses', 'draws')]:
                warnings.append(f"{name} {s['name']}: {opp} の勝敗が、保存された集計値（battles）と合わない")
        if invalid:
            warnings.append(f"{name} {s['name']}: 異常終了（エラー・時間切れ・手数上限など）が {invalid} 局ある（先後の組ごと除外）")
        if s['excluded']:
            warnings.append(f"{name} {s['name']}: 公式集計で除外された組がある: {s['excluded']}")
        if s['battles'] and set(s['battles']) != set(s['games']):
            warnings.append(f"{name} {s['name']}: battles と games の相手一覧が違う")
        if not s['has_config']:
            warnings.append(f"{name} {s['name']}: config.json がなく、相手のモデルハッシュなどの条件を確認できない")
    dup = {k for k, n in copies.items() if n > 1}
    if dup:
        warnings.append(f'{name}: 重複した配牌キーが {len(dup)} 件ある（どちらの結果か決められないので除外）')
    bad |= dup
    return dict(sources=sources, keys=set(copies), bad=bad, games={k: v for k, v in games.items() if k not in bad})


# ------------------------------------------------------------------ 条件の検査
def guard_detail(s: dict) -> str:
    return '、'.join(f"{n}: {' / '.join(v)}" for n, v in s['guard_by'].items()) or UNKNOWN_GUARD


def check_conditions(a: dict, b: dict, warnings: list[str], notes: list[str]) -> None:
    sides = (('A', a), ('B', b))

    def values(side, f):
        return sorted({f(s) for s in side['sources']}, key=str)

    guards = {n: sorted({v for s in x['sources'] for v in s['guard_values']}) for n, x in sides}
    if guards['A'] != guards['B']:
        warnings.append(f"自陣無効化ガードの設定が揃っていない: A={', '.join(guards['A'])}、B={', '.join(guards['B'])}")
    for n, x in sides:
        for s in x['sources']:
            if len(s['guard_values']) > 1:
                warnings.append(f"{n} {s['name']}: 自陣無効化ガードの設定が 1 つの評価の中で混在している: {guard_detail(s)}")
        if len({tuple(s['guard_values']) for s in x['sources']}) > 1:
            warnings.append(f"{n}: 自陣無効化ガードの設定が評価ごとに違う: "
                            + '、'.join(f"{s['name']}={s['guard']}" for s in x['sources']))
        unsure = [s for s in x['sources'] if {NO_GUARD, UNKNOWN_GUARD} & set(s['guard_values'])]
        if unsure:
            warnings.append(f"{n}: 自陣無効化ガードの有無を記録で確認できない評価が {len(unsure)} 件ある: "
                            + '、'.join(f"{s['name']}（{guard_detail(s)}）" for s in unsure))

    models = {n: values(s, lambda x: x['model']) for n, s in sides}
    for n, v in models.items():
        if None in v:
            warnings.append(f'{n}: 評価したモデルのハッシュが分からない評価がある')
        if len(set(v) - {None}) > 1:
            warnings.append(f'{n}: 評価ごとに違うモデルが混ざっている（{len(set(v) - {None})} 種類）')
    if models['A'] == models['B'] and None not in models['A']:
        warnings.append('A と B は同じモデル（base・head のハッシュが一致）')

    for item in ('評価シード', '学習側デッキ', '組数', '計算装置'):
        got = [Counter(str(s['conditions'][item]) for s in x['sources'] if s['has_config']) for _, x in sides]
        if item != '評価シード':
            got = [Counter(set(g)) for g in got]
        if all(got) and got[0] != got[1]:
            warnings.append(f"{item}が違う: A={', '.join(sorted(got[0].elements()))}、B={', '.join(sorted(got[1].elements()))}")

    listed = {n: {o for s in x['sources'] for o in s['games']} for n, x in sides}
    if listed['A'] != listed['B']:
        warnings.append(f"相手一覧が違う: A だけ={sorted(listed['A'] - listed['B'])}、B だけ={sorted(listed['B'] - listed['A'])}")
    for n, x in sides:
        for s in x['sources']:
            if set(s['games']) != listed[n]:
                warnings.append(f"{n} {s['name']}: 同じ側の他の評価にある相手がない: {sorted(listed[n] - set(s['games']))}")
            absent = s['configured'] - set(s['games'])
            if absent:
                warnings.append(f"{n} {s['name']}: 設定にある相手の結果がない: {sorted(absent)}")
    for opp in sorted((listed['A'] | listed['B']) - {'self'}):
        got = {n: {s['opponents'].get(opp) for s in x['sources'] if s['has_config'] and opp in s['games']} for n, x in sides}
        every = got['A'] | got['B']
        if None in every or any(h is None for v in every if v for h in v[1:]):
            warnings.append(f'相手 {opp}: config にモデルハッシュがない評価がある')
        known = {v for v in every if v}
        for i, what in enumerate(('デッキ', 'base_sha256', 'head_sha256')):
            if len({v[i] for v in known}) > 1:
                show = {n: ', '.join(sorted({str(v[i])[:12] for v in got[n] if v})) for n in got}
                warnings.append(f"相手 {opp} の {what} が違う: A={show['A']}、B={show['B']}")


def match(a: dict, b: dict, warnings: list[str]) -> dict[Key, tuple[str, str]]:
    for n, x, y in (('A', a, b), ('B', b, a)):
        only = x['keys'] - y['keys']
        if only:
            by = Counter(k[1] for k in only)
            warnings.append(f"{n} だけにある配牌キーが {len(only)} 件ある（{', '.join(f'{o} {c}' for o, c in sorted(by.items()))}。除外）")
    common = (set(a['games']) & set(b['games'])) - a['bad'] - b['bad']
    if not any(k[1] != 'self' for k in common):
        warnings.append('対外戦で共通する配牌が 1 件もない')
    return {k: (a['games'][k], b['games'][k]) for k in sorted(common)}


# ------------------------------------------------------------------ 統計
def two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def mcnemar_exact(up: int, down: int) -> float:
    n, k = up + down, min(up, down)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(diffs: list[float]) -> dict:
    n = len(diffs)
    d = sum(diffs) / n
    se = math.sqrt(max(sum(x * x for x in diffs) / n - d * d, 0.0) / n)
    z = d / se if se > 1e-12 else None
    return dict(diff_pt=100 * d, se_pt=100 * se, z=z, p=two_sided(z) if z is not None else 1.0 if d == 0 else None)


def clustered(diffs: list[float], clusters: list) -> dict | None:
    """配牌シードをひとかたまりとみなす標準誤差（小標本補正つき）。"""
    n, d, g = len(diffs), sum(diffs) / len(diffs), defaultdict(float)
    for x, c in zip(diffs, clusters):
        g[c] += x - d
    if len(g) < 2:
        return None
    se = math.sqrt(sum(v * v for v in g.values()) * len(g) / (len(g) - 1)) / n
    z = d / se if se > 1e-12 else None
    return dict(clusters=len(g), se_pt=100 * se, z=z, p=two_sided(z) if z is not None else 1.0 if abs(d) < 1e-12 else None)


def sign_flip_exact(diffs: list[float], clusters: list) -> tuple[int, float]:
    """(差が動いた配牌シードの数, 両側の正確な p)。シードごとの差の合計の符号を、独立に入れ替えて数える。
    1 シード 1 局なら McNemar の正確検定と同じ。"""
    g: Counter = Counter()
    for x, c in zip(diffs, clusters):
        g[c] += round(x)
    sizes = [abs(v) for v in g.values() if v]
    ways = {0: 1}
    for v in sizes:
        step: Counter = Counter()
        for total, k in ways.items():
            step[total + v] += k
            step[total - v] += k
        ways = step
    seen = abs(sum(g.values()))
    return len(sizes), sum(k for total, k in ways.items() if abs(total) >= seen) / 2 ** len(sizes)


def compare(games: dict[Key, tuple[str, str]]) -> dict | None:
    """同じ配牌の対の比較。勝率と得点率を分けて出す。"""
    if not games:
        return None
    pairs, n = list(games.values()), len(games)
    seeds = [k[0] for k in games]
    wins = [(x == 'win', y == 'win') for x, y in pairs]
    up, down = sum(y and not x for x, y in wins), sum(x and not y for x, y in wins)
    dw = [float(y) - float(x) for x, y in wins]
    ds = [POINTS[y] - POINTS[x] for x, y in pairs]
    win = dict(a=sum(x for x, _ in wins) / n, b=sum(y for _, y in wins) / n, **paired(dw),
               exact_p=mcnemar_exact(up, down), by_deal_seed=clustered(dw, seeds))
    c = win['by_deal_seed']
    ps = [win['exact_p'] if up + down < SMALL or win['p'] is None else win['p']]
    win['test'] = 'exact' if up + down < SMALL else 'z'
    if c:
        moved, exact = sign_flip_exact(dw, seeds)
        c.update(moved=moved, exact_p=exact)
        if moved < SMALL or c['p'] is None:
            win['test'] = 'exact'
            ps.append(exact)
        if c['p'] is not None:
            ps.append(c['p'])
    # 配牌シードが 1 個以下なら、シード内の相関を分けられず検定できない
    win['decision_p'] = max(ps) if c else None
    return dict(n=n, a=dict(Counter(x for x, _ in pairs)), b=dict(Counter(y for _, y in pairs)),
                a_win_b_loss=pairs.count(('win', 'loss')), a_loss_b_win=pairs.count(('loss', 'win')),
                discordant_with_draw=sum(x != y and 'draw' in (x, y) for x, y in pairs),
                win_rate=win,
                score_rate=dict(a=sum(POINTS[x] for x, _ in pairs) / n, b=sum(POINTS[y] for _, y in pairs) / n, **paired(ds),
                                by_deal_seed=clustered(ds, seeds)))


def verdict(p: float | None, diff: float, alpha: float) -> str:
    if p is None:
        return '判定不能（配牌シード不足）'
    if p >= alpha or diff == 0:
        return '判定不能（有意差なし）'
    return 'B が有意に高い' if diff > 0 else 'A が有意に高い'


def judge_one(r: dict | None, alpha: float) -> dict | None:
    if r:
        w = r['win_rate']
        w['verdict'] = verdict(w['decision_p'], w['diff_pt'], alpha)
    return r


def judge_family(rows: dict[str, dict], alpha: float) -> dict[str, dict]:
    """Holm 法で補正した p で判定する。検定できない行も比較の数には入れる。"""
    def p_of(k):
        p = rows[k]['win_rate']['decision_p']
        return 1.0 if p is None else p
    order = sorted(rows, key=p_of)
    top = 0.0
    for i, k in enumerate(order):
        w = rows[k]['win_rate']
        top = max(top, min(1.0, (len(order) - i) * p_of(k)))
        w['holm_p'] = None if w['decision_p'] is None else top
        w['verdict'] = verdict(w['holm_p'], w['diff_pt'], alpha)
    return rows


def compare_all(games: dict[Key, tuple[str, str]], alpha: float) -> dict:
    main = {k: v for k, v in games.items() if k[1] != 'self'}

    def split(label):
        groups: dict[str, dict] = {}
        for k, v in main.items():
            groups.setdefault(label(k), {})[k] = v
        return judge_family({g: compare(x) for g, x in sorted(groups.items())}, alpha)

    by_seat = split(lambda k: str(k[3]))
    return dict(overall=judge_one(compare(main), alpha), by_opponent=split(lambda k: k[1]),
                by_seat={SEATS[int(k)]: v for k, v in by_seat.items()},
                by_opponent_seat={f'{k[:-2]} {SEATS[int(k[-1])]}': v for k, v in split(lambda k: f'{k[1]} {k[3]}').items()},
                self_play=judge_one(compare({k: v for k, v in games.items() if k[1] == 'self'}), alpha))


# ------------------------------------------------------------------ 表示
def table(rows: list[list[str]]) -> str:
    def width(s):
        return sum(2 if unicodedata.east_asian_width(c) in 'WFA' else 1 for c in s)
    w = [max(width(r[i]) for r in rows) for i in range(len(rows[0]))]
    return '\n'.join('  ' + '  '.join(c + ' ' * (w[i] - width(c)) if i == 0 else ' ' * (w[i] - width(c)) + c
                                      for i, c in enumerate(r)) for r in rows)


def fmt(x, spec):
    return '-' if x is None else format(x, spec)


def stat_table(rows: dict[str, dict]) -> str:
    out = [['', '局', 'A 勝率', 'B 勝率', '差 pt', 'SE', '配牌数', 'シード SE', 'シード z', '判定 p', '補正 p', 'A勝B負', 'A負B勝', 'A 得点率', 'B 得点率', '得点差 pt', '判定（勝率）']]
    for name, r in rows.items():
        w, s = r['win_rate'], r['score_rate']
        c = w['by_deal_seed'] or {}
        out.append([name, str(r['n']), f"{100 * w['a']:.2f}%", f"{100 * w['b']:.2f}%", f"{w['diff_pt']:+.2f}", f"{w['se_pt']:.2f}",
                    str(c.get('clusters', 1)), fmt(c.get('se_pt'), '.2f'), fmt(c.get('z'), '+.2f'),
                    fmt(w['decision_p'], '.4f') + ('*' if w['test'] == 'exact' and c else ''), fmt(w.get('holm_p'), '.4f'),
                    str(r['a_win_b_loss']), str(r['a_loss_b_win']), f"{100 * s['a']:.2f}%", f"{100 * s['b']:.2f}%",
                    f"{s['diff_pt']:+.2f}", w['verdict']])
    return table(out)


def render(rep: dict) -> str:
    out = ['=== 評価対象（差は B − A）===']
    for n in 'AB':
        for s in rep[n.lower()]['sources']:
            guard = s['guard'] + (f"（{', '.join(s['guard_by'])}）" if s['guard_by'] else '')
            out.append(f"  {n}: {s['name']} [{s['label']}] モデル {(s['model'] or '不明')[:12]} 局 {s['games']} ガード: {guard}")
    out += ['', f"=== 条件とデータの検査: 警告 {len(rep['warnings'])} 件 ==="]
    out += [f'  [警告] {w}' for w in rep['warnings']] or ['  条件差・データ異常は見つからなかった']
    out += [f'  [参考] {n}' for n in rep['notes']]
    c = rep['comparison']
    if c is None:
        return '\n'.join(out + ['', '--strict のため、比較せずに停止した'])
    o = c['overall']
    out += ['', '=== 全体（self を除く）===']
    if o is None:
        return '\n'.join(out + ['  共通の配牌がなく、判定不能'])
    for name, k in (('勝率', 'win_rate'), ('得点率（引分 0.5）', 'score_rate')):
        x, g = o[k], o[k]['by_deal_seed']
        out.append(f"  {name}: A {100 * x['a']:.2f}% → B {100 * x['b']:.2f}%  差 {x['diff_pt']:+.2f}pt  SE {x['se_pt']:.2f}"
                   f"  z {fmt(x['z'], '+.2f')}  p {fmt(x['p'], '.4f')}"
                   + (f"  ［配牌シード単位 {g['clusters']} 個: SE {g['se_pt']:.2f}  p {fmt(g['p'], '.4f')}］" if g else '  ［配牌シードが 1 個だけで、シード単位の検定はできない］'))
    draws = [o[s].get('draw', 0) for s in 'ab']
    out += [f"  局 {o['n']}  A勝B負 {o['a_win_b_loss']} / A負B勝 {o['a_loss_b_win']}  引分 A {draws[0]}・B {draws[1]}"
            f"  McNemar 正確検定 p {o['win_rate']['exact_p']:.4f}",
            f"  判定（勝率、有意水準 {rep['alpha']}）: {o['win_rate']['verdict']}"
            f"  判定 p {fmt(o['win_rate']['decision_p'], '.4f')}"]
    for title, k in (('相手別', 'by_opponent'), ('先後別', 'by_seat'), ('相手×先後', 'by_opponent_seat')):
        out += ['', f'=== {title} ===', stat_table(c[k])]
    if c['self_play']:
        out += ['', '=== 参考: self（相手が各モデル自身。全体に含まない）===', stat_table({'self': c['self_play']})]
    out += ['', '  判定 p は局単位と配牌シード単位の p の大きいほう。* は数が少ないため正確検定を含む。補正 p は表ごとの Holm 法で、各表の判定はこの値による。',
            '  「判定不能」は、差がないことを示すものではない。']
    return '\n'.join(out)


def build(a_paths: list[Path], b_paths: list[Path], alpha: float = 0.05, strict: bool = False) -> dict:
    warnings: list[str] = []
    notes: list[str] = []
    a, b = load_side('A', a_paths, warnings), load_side('B', b_paths, warnings)
    check_conditions(a, b, warnings, notes)
    games = match(a, b, warnings)
    if any(k[1] == 'self' for k in a['keys'] | b['keys']):
        notes.append('self 戦が含まれる。全体・相手別・先後別から除き、別枠に出す')

    def describe(side):
        keep = ('name', 'file', 'label', 'role', 'model', 'guard', 'guard_by', 'conditions')
        return dict(sources=[dict({k: s[k] for k in keep}, games=sum(map(len, s['games'].values()))) for s in side['sources']],
                    excluded_keys=len(side['bad'] & side['keys']))
    return dict(a=describe(a), b=describe(b), alpha=alpha, strict=strict, warnings=warnings, notes=notes, matched_games=len(games),
                comparison=None if strict and warnings else compare_all(games, alpha))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--a', nargs='+', type=Path, required=True, metavar='EVAL', help='比較の基準（評価ランか evals/*.json）')
    p.add_argument('--b', nargs='+', type=Path, required=True, metavar='EVAL', help='比べる側')
    p.add_argument('--alpha', type=float, default=0.05, help='有意水準（既定 0.05）')
    p.add_argument('--strict', action='store_true', help='警告があれば比較せず、終了コード 1 で終わる')
    p.add_argument('--json', action='store_true', help='JSON で出力する')
    args = p.parse_args(argv)
    if not 0 < args.alpha < 1:
        p.error('--alpha は 0 と 1 の間')
    try:
        rep = build(args.a, args.b, args.alpha, args.strict)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(rep, ensure_ascii=False, indent=1) if args.json else render(rep))
    return 1 if args.strict and rep['warnings'] else 0


if __name__ == '__main__':
    sys.exit(main())
