#!/usr/bin/env python3
"""候補構築を、同じ条件で A/B 比較する。

  python3 scripts/board_sim_compare_decks.py exact --config sb-hydra-20270101 --config sb-zeroday-20270101 --garnet 8662794 [--out compare.json]
  MEM=3500M CPUS=2 scripts/docker/host_guarded_run.sh python3 scripts/board_sim_compare_decks.py sample \\
    --config sb-hydra-20270101 --deck 候補=new.ydk --rules sb-hydra-20270101 --count 100 --stage core --offline --out $W/compare   # 続きは --resume

exact は、全初手の初動率・事故率・手札誘発の枚数を厳密に数える（エンジン不要）。sample は、同じシードで引いた初手を board_sim_search.py と同じ
隔離探索で解き、目標盤面への到達率を比べる。指標の意味と制約は docs/board-sim-compare-decks.md。

終了コード: 0=比較できた（sample の時間切れ・エラーも結果に含む）、1=未処理の問題が残っている、2=入力・設定・出力先の誤り、
3=エンジン・Node.js・bwrap・cards.cdb が無い、130=中断（--resume で続けられる）。
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Set
import hashlib
from itertools import combinations
import json
from math import comb, sqrt
import os
from pathlib import Path
import random
import shutil
import signal
import sqlite3
import stat
import sys
import time
from typing import Any, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_collect_decks as K  # noqa: E402
import board_sim_collect_failures as F  # noqa: E402
import board_sim_compare_routes as R  # noqa: E402
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402
import board_sim_search as S  # noqa: E402
import board_sim_to_demo as T  # noqa: E402

EXACT_SCHEMA, RUN_SCHEMA, SUMMARY_SCHEMA = (f'board-sim-compare-decks-{x}/1' for x in ('exact', 'run', 'summary'))
CODE = tuple(dict.fromkeys((*S.CODE, *(Path(m.__file__).resolve() for m in (F, K, M, T)), Path(__file__).resolve())))  # 結果に影響するコード
HAND = F.HAND_SIZE
Z95 = 1.959963984540054
MAX_RELEVANT = 30        # 初動の判定が見る札の種類の上限（超えると、厳密に数えるためのメモリが増えすぎる）
MAX_COUNT = 100_000
MAX_REDRAWS = 20_000     # 1 手を引くのに、評価手札がこれだけ続けて出たら止める
RESILIENCE = {'nibiru': 'ニビル窓', 'droll': 'ドロール後', 'single': '単発窓', 'draws': '引かせる枚数', 'remaining': '残り誘発'}


class Starter(NamedTuple):
    """初動の判定。group に入っている札だけを見る。group が同じ札どうしは、入れ替えても結果が変わらない。"""
    holds: Callable[[frozenset[int]], bool]   # 引いた group の値の集合 → 初動があるか
    group: dict[int, int]
    definition: str


class Deck(NamedTuple):
    label: str
    source: str
    path: Path
    main: list[int]           # イラスト違いをそろえて昇順にした番号
    extra: list[int]
    file_sha256: str
    rules: Optional[K.DeckConfig]    # 初動の判定・目標盤面・評価手札の除外に使う設定


# --- デッキと初動の指定 ---

def need_range(codes: Any, limit: int, where: Any) -> None:
    M.need(len(codes) <= limit, str(where), f'初動の判定に関わる札が {len(codes)} 種類あり、上限の {limit} 種類を超えます')


class Probe(Set):
    """has_starter に渡す、尋ねられた札を記録する手札。全体を見る操作（反復・枚数・比較）なら everything を立てる。

    frozenset を継がない: 継ぐと set 側の演算（{...} & hand など）が、ここを通らずに中身を読み、記録が漏れる。"""

    def __init__(self, cards: Iterable[int]):
        self.cards, self.asked, self.everything = frozenset(cards), set(), False

    @classmethod
    def _from_iterable(cls, it: Iterable) -> frozenset:
        return frozenset(it)

    def __contains__(self, code: Any) -> bool:
        self.asked.add(code)
        return code in self.cards

    def __iter__(self) -> Any:
        self.everything = True
        return iter(self.cards)

    def __len__(self) -> int:
        self.everything = True
        return len(self.cards)


def relevant_cards(rule: Callable[[frozenset[int]], bool], codes: set[int], where: str) -> set[int]:
    """rule の結果に影響し得る札。

    R の中だけから作ったどの手札でも rule が R の札しか尋ねなくなるまで、尋ねられた札で R を広げる。記録役は本物の frozenset ではないので、
    型を調べる rule などでは見落とす。そこで最後に、あり得るすべての札の組で rule(手札) と rule(手札のうち R の部分) が同じことを確かめ、違えば
    全種類を区別する。rule に求めるのは、同じ手札に同じ答えを返すことだけ。"""
    found: set[int] = set()
    done: set[frozenset[int]] = set()
    while True:
        need_range(found, MAX_RELEVANT, where)
        new = set(found)
        for hand in (frozenset(x) for n in range(HAND + 1) for x in combinations(sorted(found), n)):
            if hand in done:
                continue
            done.add(hand)
            probe = Probe(hand)
            try:
                same = bool(rule(probe)) == bool(rule(hand))  # type: ignore[arg-type]
            except (TypeError, AttributeError, AssertionError):  # frozenset 固有の操作や型アサート。何を見たか分からない
                same = False
            if probe.everything or not same:
                need_range(codes, MAX_RELEVANT, where)
                return set(codes)
            new |= probe.asked & codes
        if new == found:
            break
        found = new
    answers: dict[frozenset[int], bool] = {}
    for hand in (frozenset(x) for n in range(HAND + 1) for x in combinations(sorted(codes), n)):
        part = hand & found
        if part not in answers:
            answers[part] = bool(rule(part))
        if bool(rule(hand)) != answers[part]:
            need_range(codes, MAX_RELEVANT, where)
            return set(codes)
    return found


def config_starter(config: K.DeckConfig, codes: set[int]) -> Starter:
    return Starter(config.has_starter, {c: c for c in relevant_cards(config.has_starter, codes, f'{config.name} の has_starter')}, f'{config.name} の has_starter')


def parse_codes(text: str) -> list[int]:
    words = [w.strip() for w in text.split(',')]
    if not all(T.CARD_NUMBER.fullmatch(w) and 0 < int(w) <= M.U32 for w in words):
        raise argparse.ArgumentTypeError(f'カード番号をカンマで並べてください: {text!r}')
    return [int(w) for w in words]


def parse_starter(text: str) -> list[frozenset[int]]:
    """「A,B,C+D」。A か B の 1 枚初動と、C と D の 2 枚初動。"""
    out = []
    for word in text.split(','):
        cards = parse_codes(word.replace('+', ','))
        if len(set(cards)) != len(cards) or len(cards) > HAND:
            raise argparse.ArgumentTypeError(f'組み合わせは、{HAND} 枚までの別々のカードで書いてください: {word!r}')
        out.append(frozenset(cards))
    return out


def listed_starter(clauses: list[frozenset[int]]) -> Starter:
    """--starter の判定。相方の組がまったく同じ札は、どれを引いても同じなのでまとめる。"""
    wanted = set(clauses)
    clauses = sorted((c for c in wanted if not any(o < c for o in wanted)), key=sorted)
    partners = {c: frozenset(x - {c} for x in clauses if c in x) for x in clauses for c in x}
    first: dict[frozenset, int] = {}
    for c in sorted(partners):
        first.setdefault(partners[c], c)
    group = {c: first[p] for c, p in partners.items()}
    need_range(set(group.values()), MAX_RELEVANT, '--starter')
    combos = {frozenset(group[c] for c in x) for x in clauses}
    return Starter(lambda hand: any(x <= hand for x in combos), group, '--starter ' + ','.join('+'.join(map(str, sorted(x))) for x in clauses))


def deck_option(text: str) -> tuple[str, str]:
    label, eq, path = text.partition('=')
    if not eq or not path or not label.strip() or label != label.strip() or len(label) > 60 or not label.isprintable():
        raise argparse.ArgumentTypeError(f'ラベル=ydk のパス で指定してください（ラベルは 60 字以内）: {text!r}')
    return label, path


def open_cards(cdb: Optional[str]) -> tuple[T.Cards, Any]:
    """カード名・種類と、イラスト違いのそろえ方（手札キーと同じ）。cards.cdb は、どちらも immutable=1 で開く。"""
    path = D.find_cdb(cdb)
    if path is None:
        raise M.Unavailable('cards.cdb がありません（--cdb で指定できます）')
    M.need(not any(ch in str(path) for ch in '?#%'), str(path), 'cards.cdb のパスに ?・#・% は使えません（immutable=1 の URI が壊れるため）')
    try:
        db = F.POLICY.CardDB(path)
    except F.POLICY.PolicyError as e:
        raise M.InputError(str(e)) from e
    cards = T.Cards(path)
    cards.canonical = db.norm
    return cards, db


def load_decks(args: argparse.Namespace, cards: T.Cards) -> list[Deck]:
    M.need(len(args.decks or []) >= 2, '--deck・--config', '比べる構築を 2 つ以上指定してください')
    rules = F.get_config(args.rules) if args.rules else None
    out: list[Deck] = []
    for label, text in args.decks:
        M.need(label not in [d.label for d in out], '--deck・--config', f'ラベルが重複しています: {label}')
        config = F.get_config(label) if text is None else None
        path = F.find_asset(config.ydk) if config else Path(text)
        M.need(path.is_file(), str(path), 'デッキがありません')
        before = path.read_bytes()
        main, extra = F.read_deck(path, cards)
        M.need(path.read_bytes() == before, str(path), '読んでいる間に書き換えられました')
        if config:
            F.check_recipe(config, main, extra, path, cards.canonical)
        out.append(Deck(label, 'config' if config else 'deck', path, *(sorted(map(cards.canonical, x)) for x in (main, extra)),
                        hashlib.sha256(before).hexdigest(), config or rules))
    return out


def difference(decks: list[Deck], cards: D.Cards) -> dict[str, list[dict]]:
    """枚数が構築によって違うカードだけの一覧。"""
    out = {}
    for part in ('main', 'extra'):
        counts = [Counter(getattr(d, part)) for d in decks]
        out[part] = [{'code': c, 'name': cards.name(c), 'counts': {d.label: n[c] for d, n in zip(decks, counts)}}
                     for c in sorted(set().union(*counts)) if len({n[c] for n in counts}) > 1]
    return out


# --- 全初手の厳密な確率 ---

def exact_hands(main: list[int], starter: Optional[Starter], traps: Set, garnets: Set) -> dict:
    """C(枚数, 5) 通りの初手を、整数のまま数える。

    メインデッキを（初動の判定で区別する札, 誘発か, NG 札か）が同じ組に分け、組ごとに引く枚数を決めながら、場合の数を掛けて足し合わせる。"""
    groups = Counter((starter.group.get(c) if starter else None, c in traps, c in garnets) for c in main)
    states: Counter = Counter({(0, frozenset(), 0, False): 1})  # (引いた枚数, 初動の判定に使う札, 誘発の枚数, NG 札があるか) → 通り
    for (card, trap, garnet), copies in groups.items():
        new: Counter = Counter()
        for (drawn, have, held, bad), ways in states.items():
            for k in range(min(copies, HAND - drawn) + 1):
                new[drawn + k, have | {card} if k and card is not None else have, held + k * trap, bad or k > 0 and garnet] += ways * comb(copies, k)
        states = new
    total, held_ways, tally, memo = comb(len(main), HAND), [0] * (HAND + 1), Counter(), {}
    for (drawn, have, held, bad), ways in states.items():
        if drawn != HAND:
            continue
        held_ways[held] += ways
        tally['garnet'] += ways * bad
        if starter:
            if have not in memo:
                memo[have] = bool(starter.holds(have))
            tally['starter'] += ways * memo[have]
            tally['both'] += ways * (memo[have] and bad)
    if sum(held_ways) != total:
        raise AssertionError('初手の総数が合いません')

    def share(ways: int, of: int = total) -> dict:
        return {'ways': ways, 'rate': ways / of if of else None}

    return {'hands': total,
            'starter': share(tally['starter']) if starter else None, 'no_starter': share(total - tally['starter']) if starter else None,
            'hand_traps': {'expected': sum(n * w for n, w in enumerate(held_ways)) / total, 'ways_by_count': held_ways,
                           'at_least_1': share(total - held_ways[0]), 'at_least_2': share(total - held_ways[0] - held_ways[1])},
            'garnet': {'drawn': share(tally['garnet']), 'with_starter': share(tally['both']) if starter else None,
                       'starter_rate_when_drawn': tally['both'] / tally['garnet'] if starter and tally['garnet'] else None} if garnets else None}


def analyse(decks: list[Deck], args: argparse.Namespace, cards: T.Cards) -> dict:
    """デッキの中身・差分・厳密な確率。exact の出力であり、sample の集計にも入れる。"""
    norm = cards.canonical
    traps = R.load_hand_traps(cards)
    pool = {c for d in decks for c in d.main}
    garnets = {norm(c) for codes in args.garnet for c in codes}
    clauses = []
    for x in (x for part in args.starter for x in part):
        clauses.append(frozenset(map(norm, x)))
        M.need(len(clauses[-1]) == len(x), '--starter', f'{"+".join(map(str, sorted(x)))} は、イラスト違いをそろえると同じカードが重なります（組み合わせは別々のカードで書いてください）')
    for option, codes in (('--garnet', garnets), ('--starter', {c for x in clauses for c in x})):
        M.need(codes <= pool, option, f'どの構築のメインデッキにも無いカードです: {"、".join(f"{cards.name(c)} [{c}]" for c in sorted(codes - pool))}')
    listed = listed_starter(clauses) if clauses else None
    rows = []
    for d in decks:
        starter = listed or (config_starter(d.rules, set(d.main)) if d.rules else None)
        mine = Counter(d.main)
        rows.append({'label': d.label, 'source': d.source, 'path': str(d.path), 'file_sha256': d.file_sha256, 'main_size': len(d.main), 'extra_size': len(d.extra),
                     'main_multiset_sha256': F.sha(d.main), 'extra_multiset_sha256': F.sha(d.extra),
                     'starter_definition': starter and starter.definition,
                     'hand_trap_cards': [{'code': c, 'name': traps[c], 'copies': mine[c]} for c in sorted(mine) if c in traps],
                     'garnet_cards': [{'code': c, 'name': cards.name(c), 'copies': mine[c]} for c in sorted(garnets) if mine[c]],
                     'exact': exact_hands(d.main, starter, traps.keys(), garnets)})
    return {'hand_size': HAND, 'decks': rows, 'diff': difference(decks, cards)}


# --- 表 ---

def percent(rate: Optional[float]) -> Optional[str]:
    return None if rate is None else f'{rate:.2%}'


def exact_text(report: dict) -> list[str]:
    decks = report['decks']
    lines = []
    for part, label in (('main', 'メイン'), ('extra', 'EX')):
        lines += [f'{label}の差分（枚数）', *(R.table([['番号', 'カード', *(d['label'] for d in decks)], *([r['code'], r['name'], *r['counts'].values()] for r in report['diff'][part])])
                                     if report['diff'][part] else ['  なし']), '']
    garnet = any(d['exact']['garnet'] for d in decks)
    rows = [['#', '構築', 'メイン/EX', '初動率', '事故率', '誘発の採用', '期待誘発', '誘発1枚以上', '誘発2枚以上', *(['NG札', 'NG札+初動'] if garnet else [])]]
    for n, d in enumerate(decks, 1):
        x = d['exact']
        rows.append([n, d['label'], f'{d["main_size"]}/{d["extra_size"]}', *(percent(x[k] and x[k]['rate']) for k in ('starter', 'no_starter')),
                     sum(c['copies'] for c in d['hand_trap_cards']), f'{x["hand_traps"]["expected"]:.3f}', *(percent(x['hand_traps'][k]['rate']) for k in ('at_least_1', 'at_least_2')),
                     *([percent(x['garnet']['drawn']['rate']), percent((x['garnet']['with_starter'] or {}).get('rate'))] if garnet else [])])
    lines += [f'全初手の厳密な確率（{HAND} 枚。- は初動の定義が無い）', *R.table(rows)]
    return [*lines, *(f'  {d["label"]}: 初動の定義 {d["starter_definition"] or "なし"}、全 {d["exact"]["hands"]:,} 通り' for d in decks)]


def run_exact(args: argparse.Namespace, policy_dir: Optional[Path]) -> int:
    with R.output(args.out) as write:  # 書けない出力先は、先に断る
        cards, _ = open_cards(args.cdb)
        report = {'schema': EXACT_SCHEMA, **analyse(load_decks(args, cards), args, cards)}
        print('\n'.join(exact_text(report)))
        write(S.dump(report))
    if args.out:
        print(f'詳細: {args.out}')
    return 0


# --- 同じシードの配札 ---

def wilson(hits: int, of: int) -> Optional[list[float]]:
    """割合の 95% Wilson 信頼区間。"""
    if not of:
        return None
    p, z = hits / of, Z95 * Z95 / of
    middle, half = (p + z / 2) / (1 + z), Z95 * sqrt(p * (1 - p) / of + z / (4 * of)) / (1 + z)
    return [0.0 if hits == 0 else max(0.0, middle - half), 1.0 if hits == of else min(1.0, middle + half)]


def aligned(decks: list[Deck]) -> list[list[int]]:
    """全構築に共通のカードを同じ位置に並べ、違うカードを後ろに置く。同じシードなら同じ位置を引くので、差し替えた枠を引いた手だけが変わる。"""
    shared = Counter(decks[0].main)
    for d in decks[1:]:
        shared &= Counter(d.main)
    return [[*sorted(shared.elements()), *sorted((Counter(d.main) - shared).elements())] for d in decks]


def deal(order: list[int], count: int, seed: int, key: Callable[[list[int]], str], excluded: set[str]) -> tuple[list[dict], int]:
    """自然配札で count 手。(手札, 評価手札なので引き直した回数)。

    同じ手が二度出ても、別の 1 手として残す（重複を省くと、出やすい手を少なく数えてしまう）。シードは手ごとに分け、引き直しの有無が後の手に響かない。"""
    hands, redrawn = [], 0
    for n in range(count):
        for attempt in range(MAX_REDRAWS):
            codes = sorted(random.Random(f'{seed}|{n}|{attempt}').sample(order, HAND))
            if (k := key(codes)) not in excluded:
                break
            redrawn += 1
        else:
            F.fail('--count', f'評価手札でない初手を引けません（{MAX_REDRAWS} 回続けて除外）')
        hands.append({'key': k, 'codes': codes})
    return hands, redrawn


# --- 探索 ---

def cache_key(deck: Deck, hand: dict, goal: K.Goal, version: str) -> dict:
    """探索結果を使い回せる条件。すべて同じときだけ、同じ 1 問になる（問題は、この中身だけから作る）。"""
    return {'main_multiset_sha256': F.sha(deck.main), 'extra_multiset_sha256': F.sha(deck.extra), 'hand_key': hand['key'], 'stage': goal.id,
            'goal_sha256': F.sha([goal.share(), goal.zones]), 'engine_version': version}


def make_question(deck: Deck, hand: dict, goal: K.Goal, version: str, cards: D.Cards) -> S.Question:
    key = cache_key(deck, hand, goal, version)
    info = {'stage': goal.id, 'cache_key': key}
    share = {'engine_version': version, 'memo': '', 'main': deck.main, 'extra': deck.extra, 'hand': hand['codes'], 'goal': goal.share(),
             'zones': list(goal.zones) if goal.zones else None, 'route': None}
    try:
        return S.Question(F.sha(key)[:32], info, share, D.share_url(share, cards.canonical), [])
    except D.ShareError as e:
        return S.Question(F.sha(key)[:32], info, None, None, [str(e)])


def choose_goals(decks: list[Deck], stages: list[str]) -> dict[str, list[K.Goal]]:
    """段階 → 構築ごとの目標。構築によって目標の中身が違う場合は、比較にならないので断る。"""
    for d in decks:
        M.need(d.rules, d.label, '目標盤面と評価手札が決まりません。--rules で DeckConfig を指定してください')
    out = {}
    for stage in stages or [decks[0].rules.goals[0].id]:
        goals = [next((g for g in d.rules.goals if g.id == stage), None) for d in decks]
        M.need(None not in goals, '--stage', f'{stage} の目標が無い構築があります（{decks[0].label} にあるもの: {"、".join(g.id for g in decks[0].rules.goals)}）')
        M.need(len({F.sha([g.share(), g.zones]) for g in goals}) == 1, '--stage', f'{stage} の目標盤面が構築によって違うので、比べられません')
        out[stage] = goals
    return out


def check_goal_cards(decks: list[Deck], goals: dict[str, list[K.Goal]], cards: D.Cards) -> None:
    """問題生成（encode_share）と同じ site_cards.canonical で、各候補が目標カードを満たすことを探索前に確かめる。"""
    for stage, targets in goals.items():
        wanted = Counter(cards.canonical(c) for codes in targets[0].share().values() for c in codes)
        for d in decks:
            short = wanted - Counter(map(cards.canonical, [*d.main, *d.extra]))
            M.need(not short, d.label, f'{stage} の目標に要るカードがデッキに足りないので、どの初手でも届きません: '
                   + '、'.join(f'{cards.name(c)} [{c}] があと {n} 枚' for c, n in sorted(short.items())))


def read_run(out: S.Output, run: dict) -> dict:
    """前回の run.json。構築・手札・エンジン・カード DB・コードが同じことを確かめる（上限は S.choose_budget が見る）。"""
    where = f'{out.path}/run.json'
    try:
        old = json.loads(out.read('run.json'))
    except (ValueError, RecursionError) as e:
        raise M.InputError(f'{where}: JSON として読めません: {e}') from e
    M.need(isinstance(old, dict) and old.get('schema') == RUN_SCHEMA and S.is_budget(old.get('budget')), where, 'sample の出力ではありません')
    different = [k for k in run if k not in ('created_at', 'budget', 'cdb_path') and old.get(k) != run[k]]
    M.need(not different, where, '前回と条件が違うので、続きにしません（違う項目: ' + '、'.join(different) + '）')
    return old


def tally(rows: list[dict]) -> dict:
    """1 構築 × 1 段階。rows は 1 手ごとの結果（同じ手が二度出れば 2 行）。到達率の分母は、エラーと対象外を除いた手数。"""
    count = Counter(r['status'] for r in rows)
    judged = len(rows) - count['error'] - count['out_of_scope']
    timed = [r['elapsed_ms'] for r in {r['id']: r for r in rows}.values() if 'elapsed_ms' in r]
    return {'hands': len(rows), **{s: count[s] for s in S.STATUSES}, 'proven_unreachable': sum(r.get('proven') is True for r in rows), 'judged': judged,
            'reach_rate': count['found'] / judged if judged else None, 'reach_wilson95': wilson(count['found'], judged),
            'distinct_questions': len({r['id'] for r in rows}), 'mean_elapsed_ms': sum(timed) / len(timed) if timed else None}


def used_budgets(rows: list[dict], where: str) -> list[dict]:
    """最終結果を出した探索の上限ごとの問題数（解き直した問題は、解き直したときの上限）。探索していない対象外・中断上限閉じは数えない。"""
    count: Counter = Counter()
    for r in rows:
        if r['status'] != 'out_of_scope' and not (r['status'] == 'error' and r.get('reason') == 'interrupted'):
            M.need(S.is_budget(r.get('budget')), where, f'{r["id"]} の上限（budget）が読めません')
            count[tuple(r['budget'][k] for k in S.DEFAULT_BUDGET)] += 1
    return [{'budget': dict(zip(S.DEFAULT_BUDGET, values)), 'questions': n} for values, n in sorted(count.items())]


def own_summary(out: S.Output) -> Optional[tuple[int, int]]:
    """summary.json がこのコマンドの書いた単独の通常ファイルなら (st_dev, st_ino)、無ければ None。それ以外（リンク・ハードリンク・別 schema）は断る。"""
    where = f'{out.path}/summary.json'
    try:
        st = os.stat('summary.json', dir_fd=out.fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    M.need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, where, '単独の通常ファイルではないので、置き換えません')
    try:
        old = json.loads(out.read('summary.json'))
    except (ValueError, RecursionError) as e:
        raise e if isinstance(e, M.InputError) else M.InputError(f'{where}: このコマンドの集計として読めないので、置き換えません: {e}') from e
    M.need(isinstance(old, dict) and old.get('schema') == SUMMARY_SCHEMA, where, 'このコマンドの集計ではないので、置き換えません')
    return (st.st_dev, st.st_ino)


# --- Phase 5a の取り込み ---

def measured_deck(route: dict, where: str, cards: D.Cards) -> list[Counter]:
    """手順を測ったデッキの [メイン, EX]。deck が無い古い JSON では、元の手順の JSON を、記録された SHA-256 と照合して読む。"""
    deck = route.get('deck')
    if deck is None:
        where = f'{where}: 手順 {route["label"]} を測ったデッキの記録が無く、元の手順の JSON（{route.get("path")}）でも確かめられません'
        try:
            text = T.read_input(Path(route['path']))
            M.need(hashlib.sha256(text.encode()).hexdigest() == route['sha256'], route['path'], '測ったときと中身が違います')
            deck = {k: [c['code'] for c in v] for k, v in M.load_route(text)['deck'].items() if k in ('main', 'extra')}
        except (M.InputError, KeyError, TypeError) as e:
            raise M.InputError(f'{where}（board_sim_compare_routes.py で測り直してください）: {e}') from e
    M.need(all(isinstance(deck[k], list) and all(map(D.is_int, deck[k])) for k in ('main', 'extra')), where, f'手順 {route["label"]} の deck が読めません')
    return [Counter(map(cards.canonical, deck[k])) for k in ('main', 'extra')]


def load_resilience(pairs: list[tuple[str, str]], decks: list[Deck], cards: D.Cards) -> dict[str, dict]:
    """board_sim_compare_routes.py --out の JSON → 構築ごとの、手順 1 本あたりの平均。測った条件が構築によって違えば断る。"""
    known, out, conditions = {d.label: d for d in decks}, {}, {}
    for label, text in pairs:
        M.need(label in known and label not in out, '--resilience', f'ラベルが候補に無いか、重複しています: {label}')
        raw = T.read_input(Path(text))
        try:
            data = json.loads(raw)
            M.need(isinstance(data, dict) and data.get('schema') == R.SCHEMA, text, f'{R.SCHEMA} の JSON ではありません')
            routes, conditions[label] = data['routes'], (data['seed'], sorted(data['traps']))
            M.need(isinstance(routes, list) and routes and all(r['status'] == 'measured' for r in routes), text, '測れた手順だけの比較ではありません')
            main = Counter(map(cards.name, known[label].main))
            for r in routes:
                M.need(measured_deck(r, text, cards) == [Counter(known[label].main), Counter(known[label].extra)], text,
                       f'手順 {r["label"]} は、{label} と違う構築（メインか EX）で測られています（ラベルの取り違え？）')
                M.need(not Counter(r['hand']) - main, text, f'手順 {r["label"]} の初手が、{label} のメインデッキから引けません')
                M.need(set(r['traps']) == set(data['traps']), text, '手順によって、測った誘発が違います')
            scores = [R.score(r) for r in routes]
            M.need(all(D.is_int(v) for s in scores for v in s.values()), text, '指標が整数ではありません')
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            raise e if isinstance(e, M.InputError) else M.InputError(f'{text}: 誘発耐性の比較として読めません: {e!r}') from e
        measured = {'nibiru': 'nibiru' in data['traps'], 'droll': 'droll' in data['traps'], 'single': bool({*R.SINGLE} & {*data['traps']}), 'draws': True, 'remaining': True}
        mean = {k: abs(sum(s[k] for s in scores)) / len(scores) if measured[k] else None for k in RESILIENCE}  # remaining は score では符号が逆
        out[label] = {'path': text, 'sha256': hashlib.sha256(raw.encode()).hexdigest(), 'seed': data['seed'], 'traps': data['traps'], 'routes': len(routes), 'mean': mean}
    M.need(len({json.dumps(c) for c in conditions.values()}) <= 1, '--resilience', f'測った条件（シード・誘発）が構築によって違うので、並べません: {conditions}')
    return out


# --- sample ---

def sample_text(summary: dict) -> list[str]:
    lines = []
    for stage, rows in summary['stages'].items():
        table = [['#', '構築', '手数', '到達', '到達率', '95% 信頼区間', '不可の証明', '未発見', '時間切れ', 'エラー', '対象外', '平均秒']]
        for n, (label, r) in enumerate(rows.items(), 1):
            ci = r['reach_wilson95']
            table.append([n, label, r['hands'], r['found'], percent(r['reach_rate']), ci and f'{ci[0]:.1%}〜{ci[1]:.1%}', r['proven_unreachable'],
                          r['not_found'] - r['proven_unreachable'], r['timeout'], r['error'], r['out_of_scope'], r['mean_elapsed_ms'] and f'{r["mean_elapsed_ms"] / 1000:.1f}'])
        lines += ['', f'探索: {stage}（未発見は、証明なしに見つからなかった手）', *R.table(table)]
        total = [['#', '構築', '展開率', '事故率', '期待誘発', *RESILIENCE.values()]]
        for n, d in enumerate(summary['decks'], 1):
            x, mean = d['exact'], (d['resilience'] or {}).get('mean', {})
            total.append([n, d['label'], percent(rows[d['label']]['reach_rate']), percent(x['no_starter'] and x['no_starter']['rate']), f'{x["hand_traps"]["expected"]:.3f}',
                          *(None if mean.get(k) is None else f'{mean[k]:.1f}' for k in RESILIENCE)])
        lines += ['', f'総合: {stage}（展開率は標本、事故率・期待誘発は全初手の厳密値、誘発耐性は手順 1 本あたりの平均。- は未測定）', *R.table(total)]
    q = summary['questions']
    limits = [f'{b["budget"]["timeout"]:g} 秒' + ''.join(f'・{name} {b["budget"][k]}' for k, name in (('max_nodes', 'ノード'), ('max_iterations', '反復')) if b['budget'][k])
              + f' が {b["questions"]} 問' for b in summary['budgets']]
    return [*lines, '', f'1 問あたりの上限: {"、".join(limits) or "探索した問題なし"}', f'問題 {q["distinct"]}（延べ {q["uses"]}、同じ問題の使い回し {q["reused"]}）']


def run_sample(args: argparse.Namespace, policy_dir: Optional[Path]) -> int:
    M.need('..' not in args.out.parts, str(args.out), '出力先に .. は使えません')
    retry = [s for s, on in zip(S.RETRYABLE, (args.retry_timeouts, args.retry_errors)) if on]
    M.need(args.resume or not retry, '--retry-timeouts・--retry-errors', '--resume と一緒に使ってください')
    cards, db = open_cards(args.cdb)
    decks = load_decks(args, cards)
    goals = choose_goals(decks, list(dict.fromkeys(args.stage)))
    report = analyse(decks, args, cards)
    resilience = load_resilience(args.resilience, decks, cards)

    more, excluded = [F.parse_source(x) for x in args.exclude], {}
    for config in {d.rules.name: d.rules for d in decks}.values():
        excluded[config.name] = F.excluded_hands(config, F.Rules(config, args.cdb, policy_dir), more)
    first: dict[str, K.DeckConfig] = {}
    for config in (d.rules for d in decks):
        other = first.setdefault(config.family, config)
        different = excluded[other.name][0] ^ excluded[config.name][0]
        M.need(not different, '--config・--rules', f'{other.name} と {config.name} は同じ系列（{config.family}）なのに、除外する評価手札が {len(different)} 手違います。'
               '片方の評価手札がもう片方で出るので、比べません（policy と substitutes をそろえてください）')
    dealt = []
    for d, order in zip(decks, aligned(decks)):
        hands, redrawn = deal(order, args.count, args.seed, lambda codes, d=d: F.hand_key(d.rules.family, codes, db.norm), excluded[d.rules.name][0])
        dealt.append({'label': d.label, 'rules': d.rules.name, 'main': d.main, 'extra': d.extra, 'redrawn_evaluation': redrawn, 'hands': hands})

    version = args.engine_version
    folder, blobs = S.load_engine(version, args)
    node = shutil.which('node')
    if not node or D.find_sandbox(os.path.realpath(node), folder, S.SEARCH) is None:
        raise D.EngineUnavailable('Node.js か、通信を隔離する手段（bwrap）がこの環境で使えないので、探索しません（隔離なしでは動かせません）')
    site_cards, cdb_sha256 = S.load_cards(cards.cdb, D.parse_ledger(blobs['cards.json']))  # 照合したバイト列を使う
    check_goal_cards(decks, goals, site_cards)
    asked = [(stage, d.label, [make_question(d, hand, goal, version, site_cards) for hand in x['hands']])
             for stage, targets in goals.items() for d, goal, x in zip(decks, targets, dealt)]
    # 手の番号の順に、全構築を交互に解く（途中で止めても、どの構築も同じくらい進んでいる）
    questions = list({q.id: q for row in zip(*(qs for _, _, qs in asked)) for q in row}.values())

    given = {k: getattr(args, k) for k in S.DEFAULT_BUDGET if getattr(args, k) is not None}
    run = {'schema': RUN_SCHEMA, 'seed': args.seed, 'count': args.count, 'stages': {s: {'goal': g[0].share(), 'zones': g[0].zones and list(g[0].zones)} for s, g in goals.items()},
           'decks': dealt, 'evaluation': {name: {'sha256': F.sha(sorted(keys)), 'distinct_hands': len(keys), 'sources': sources} for name, (keys, sources) in excluded.items()},
           'questions': len(questions), 'budget': {**S.DEFAULT_BUDGET, **given}, 'engine_version': version,
           'engine_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()}, 'code_sha256': {p.name: F.sha(p) for p in CODE},
           'cdb_sha256': cdb_sha256, 'cdb_path': str(cards.cdb.resolve()), 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    with S.opened_output(args.out, None if args.resume else run) as out:
        old = read_run(out, run)
        journal = S.Journal(out)
        before_summary = own_summary(out)  # 探し始める前に断り、既存 inode を記録する
        budget, retry = S.choose_budget(old['budget'], journal, given, retry)
        ctx = S.Context(folder, version, site_cards, budget)
        with journal.writing():
            left = S.search_all(out, questions, journal, ctx, retry, args.max_questions, summary_files=('summary.json',))
        if left:
            print(f'未処理が {left} 問残っています（--resume で続ける）→ {args.out}')
            return 1
        for q in questions:
            row = journal.results[q.id]
            M.need(row.get('cache_key') == q.info['cache_key'], f'{out.path}/rows.jsonl', f'{q.id} の条件（cache_key）が問題と違います')
            if row['status'] == 'found':
                S.check_found(out, q, row, ctx)
        stages: dict[str, dict] = {stage: {} for stage in goals}
        for stage, label, qs in asked:
            stages[stage][label] = tally([journal.results[q.id] for q in qs])
        uses = sum(len(qs) for _, _, qs in asked)
        summary = {'schema': SUMMARY_SCHEMA, 'seed': args.seed, 'count': args.count, 'engine_version': version,
                   'budgets': used_budgets([journal.results[q.id] for q in questions], f'{out.path}/rows.jsonl'), **report,
                   'stages': stages, 'questions': {'distinct': len(questions), 'uses': uses, 'reused': uses - len(questions)}}
        summary['decks'] = [{**d, 'redrawn_evaluation': x['redrawn_evaluation'], 'resilience': resilience.get(d['label'])} for d, x in zip(report['decks'], dealt)]
        now_summary = own_summary(out)
        can_replace = before_summary is not None and now_summary == before_summary
        M.need(now_summary is None or can_replace, f'{out.path}/summary.json', '途中で作られたファイルがあるので、置き換えません')
        try:
            out.write('summary.json', S.dump(summary).encode(), replace=can_replace)
        except FileExistsError as e:
            raise M.InputError(f'{out.path}/summary.json: 途中で作られたファイルがあるので、置き換えません') from e
    print('\n'.join([*exact_text(report), *sample_text(summary)]))
    print(f'詳細: {args.out}/summary.json')
    return 0


# --- 入口 ---

def main(argv: Optional[list[str]] = None, *, policy_dir: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    exact = sub.add_parser('exact', help='全初手の厳密な確率を比べる（エンジン不要）')
    exact.add_argument('--out', type=Path, help='詳細な JSON の出力先（新しく作る）')
    sample = sub.add_parser('sample', help='同じシードの初手を隔離探索で解いて比べる（host_guarded_run.sh から起動する）')
    for p in (exact, sample):
        p.add_argument('--deck', dest='decks', action='append', type=deck_option, metavar='ラベル=YDK', help='比べる構築。--config と合わせて 2 つ以上')
        p.add_argument('--config', dest='decks', action='append', type=lambda name: (name, None), metavar='NAME', help=f'登録済みの構築（{"、".join(K.CONFIGS)}）。ラベルは設定名')
        p.add_argument('--rules', metavar='NAME', help='--deck の構築に使う設定（初動の判定・目標盤面・評価手札の除外）')
        p.add_argument('--starter', action='append', default=[], type=parse_starter, metavar='A,B,C+D', help='初動の札。+ は組み合わせ。指定すると、全構築で設定の判定の代わりに使う')
        p.add_argument('--garnet', action='append', default=[], type=parse_codes, metavar='A,B', help='素引きしたくない札')
        p.add_argument('--cdb', metavar='PATH', help='cards.cdb（既定: 自動で探す）')
    sample.add_argument('--out', type=Path, required=True, help='記録のフォルダ（新しく作る。--resume のときは前回のもの）')
    sample.add_argument('--count', type=S.bounded(int, 1, MAX_COUNT), required=True, help='構築ごとの手数（同じ手が二度出ることもある）')
    sample.add_argument('--seed', type=M.seed_number, default=1, help='配札のシード（既定 1）')
    sample.add_argument('--stage', action='append', default=[], help='目標の段階（core など。何度でも指定できる。既定は最初の段階）')
    sample.add_argument('--exclude', action='append', default=[], metavar='PATH[#項目]', help='追加で除外する手札（board_sim_collect_failures.py draw と同じ）')
    sample.add_argument('--resilience', action='append', default=[], type=deck_option, metavar='ラベル=JSON', help='board_sim_compare_routes.py --out の JSON')
    sample.add_argument('--resume', action='store_true', help='前回の続きから始める')
    sample.add_argument('--retry-timeouts', action='store_true', help='時間切れを解き直す（--timeout などの上限を変えられる）')
    sample.add_argument('--retry-errors', action='store_true', help='エラーを解き直す')
    sample.add_argument('--timeout', type=S.bounded(float, 0.1, S.MAX_TIMEOUT), help='1 問あたりの探索の秒数（既定 60。--resume なら前回の値）')
    sample.add_argument('--max-nodes', type=S.bounded(int, 0, 10**15), help='1 問あたりのノード数の上限（既定 0 = なし）')
    sample.add_argument('--max-iterations', type=S.bounded(int, 0, 10**9), help='1 問あたりの反復回数の上限（既定 0 = なし）')
    sample.add_argument('--max-questions', type=S.bounded(int, 1, 10**9), help='今回探索する問題数の上限（残れば終了コード 1）')
    sample.add_argument('--engine-version', default=D.LATEST_ENGINE, help=f'サイトのエンジンの版（既定 {D.LATEST_ENGINE}）')
    sample.add_argument('--engine-dir', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    sample.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    args = parser.parse_args(argv)

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)  # systemd の停止でも、中断として記録を閉じる
    try:
        return {'exact': run_exact, 'sample': run_sample}[args.mode](args, policy_dir)
    except KeyboardInterrupt:
        print('[board-sim-decks] 中断しました' + ('（記録ができていれば --resume で続けられます）' if args.mode == 'sample' else ''), file=sys.stderr)
        return 130
    except (M.InputError, D.ShareError, UnicodeDecodeError) as e:
        print(f'[board-sim-decks] エラー: {e}', file=sys.stderr)
        return 2
    except (D.RouteError, M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-decks] エラー: {e}', file=sys.stderr)
        return 3
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    raise SystemExit(main())
