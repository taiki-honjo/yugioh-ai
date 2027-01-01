#!/usr/bin/env python3
"""盤面シミュレーターの手順を何本か、相手に手札誘発を持たせて再現し、誘発を撃たれ得る場面（被弾窓）の数を比べる。

  WORK=experiments/<フォルダ> PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh \\
    "$PWD/scripts/board_sim_compare_routes.py" a.json b.json [--traps default|all|default,impulse,...] [--out $WORK/compare.json]

入力は board_sim_decode.py --json の出力か、board_sim_search.py の routes/<id>.json。再現の規則は board_sim_reproduce.py と同じで、相手は
常にパスする。エンジンが相手に示した合法手から被弾窓を実測し、召喚・サーチ・ドローはエンジンの移動の記録から数える。撃たれた後に
立て直せるかは調べない。指標の意味と制約は docs/board-sim-compare-routes.md。

終了コード: 0=全部の手順を測れた、1=再現できない手順がある（--out は書かない）、2=入力・出力先の誤り、3=エンジンが無い・カードが未収録。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from typing import Any, Callable, Iterable, NamedTuple, Optional
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402
import board_sim_to_demo as T  # noqa: E402

SCHEMA = 'board-sim-compare-routes/1'
COMMON = D.REPO / 'scripts/verify/policy/common.json'
HAND_LIMIT = 5


class Trap(NamedTuple):
    code: int
    name: str
    short: str
    deck: tuple[int, ...] = ()   # 発動に要る、相手のメインデッキのカード
    extra: tuple[int, ...] = ()  # 同じく EX デッキ


DRIVER = 49036338  # ＰＳＹフレーム・ドライバー
# 汎用の S モンスター 5 種: ブラック・ローズ・ドラゴン、スターダスト・ドラゴン、フルール・ド・バロネス、氷結界の龍 トリシューラ、ヴァレルロード・Ｓ・ドラゴン
SYNCHROS = (73580471, 44508094, 84815190, 52687916, 27548199)
DEFAULT = {
    'ash': Trap(14558127, '灰流うらら', 'うらら'), 'ogre': Trap(59438930, '幽鬼うさぎ', 'うさぎ'),
    'veiler': Trap(97268402, 'エフェクト・ヴェーラー', 'ヴェーラー'), 'imperm': Trap(10045474, '無限泡影', '泡影'),
    'maxx_c': Trap(23434538, '増殖するＧ', '増Ｇ'), 'fuwalos': Trap(42141493, 'マルチャミー・フワロス', 'フワロス'),
    'droll': Trap(94145021, 'ドロール＆ロックバード', 'ドロール'), 'nibiru': Trap(27204311, '原始生命態ニビル', 'ニビル'),
    'harmonia': Trap(70088809, '調和ノ天救竜', '天救竜', extra=SYNCHROS)}
OPTIONAL = {
    'impulse': Trap(40366667, '霊王の波動', '波動'), 'purge': Trap(97045737, '聖王の粉砕', '粉砕'),
    'mourner': Trap(52038441, '朔夜しぐれ', 'しぐれ'), 'gamma': Trap(38814750, 'ＰＳＹフレームギア・γ', 'γ', deck=(DRIVER,)),
    'belle': Trap(73642296, '屋敷わらし', 'わらし'), 'bystial': Trap(33854624, '深淵の獣マグナムート', 'マグナムート')}
TRAPS = {**DEFAULT, **OPTIONAL}
SINGLE = ('ash', 'ogre', 'veiler', 'imperm', 'harmonia')  # 比較に使う、1 回の妨害で終わる誘発

# 自分の手札に残っても、自分の場にカード（γ はモンスター）があると手札から撃てないもの
IMPERM = TRAPS['imperm'].code
NEEDS_EMPTY_FIELD = {TRAPS['fuwalos'].code, 84192580, 87126721, IMPERM}  # フワロス・プルリア・ニャルス・無限泡影
NEEDS_NO_MONSTER = {TRAPS['gamma'].code}

PHASES = {1: 'ドロー', 2: 'スタンバイ', 4: 'メイン1', 0x100: 'メイン2', 0x200: 'エンド'}  # ほかはバトルフェイズの中
MOVE, DRAW = 1, 3                       # benchmark_events の種類（ほかはカードの公開）
REASON_SPSUMMON = 0x800
MZONE, FACEUP = 4, 5
NIBIRU_SUMMONS = 5

SORT_KEYS = {
    'nibiru': 'ニビルの窓が少ない（窓が無ければ 0 で最良）',
    'droll': 'ドロールの最初の窓より後のサーチ・ドローが少ない',
    'single': f'主要な単発誘発（{"・".join(TRAPS[k].short for k in SINGLE)}）の窓の合計が少ない',
    'draws': '増Ｇ（特殊召喚の回数）とフワロス（デッキ・EX からの特殊召喚の回数）に引かせる枚数の合計が少ない',
    'remaining': 'ターン終了時に、撃てる誘発が自分の手札に多く残る（手順の中で引いたカードは数えない）'}


# --- 誘発の指定と、相手のデッキ ---

def parse_traps(text: str) -> list[str]:
    """default・all・誘発の名前をカンマで並べたもの。→ 一覧の順、重複なし"""
    chosen: set[str] = set()
    for word in text.split(','):
        word = word.strip()
        group = {'default': DEFAULT, 'all': TRAPS}.get(word) or ({word} if word in TRAPS else None)
        if not group:
            raise argparse.ArgumentTypeError(f'知らない誘発です: {word!r}（default、all、{"、".join(TRAPS)}）')
        chosen |= set(group)
    return [k for k in TRAPS if k in chosen]


def parse_sort(text: str) -> list[str]:
    """先に比べる項目。残りは既定の順で後ろに付ける。"""
    keys = [x.strip() for x in text.split(',')]
    if len(set(keys)) != len(keys) or not set(keys) <= set(SORT_KEYS):
        raise argparse.ArgumentTypeError(f'並べ替えの項目が不正か、重複しています: {text!r}（{"、".join(SORT_KEYS)}）')
    return keys + [k for k in SORT_KEYS if k not in keys]


def batches(traps: list[str]) -> list[list[str]]:
    """相手の手札に収まる組。相手は何も使わないので、どの誘発も、同じ手札のほかの誘発の発動条件を妨げない。"""
    return [traps[i:i + HAND_LIMIT] for i in range(0, len(traps), HAND_LIMIT)]


def opponent_cards(traps: Iterable[str]) -> dict[int, list[int]]:
    """相手のカード（場所 → 番号）。誘発を 1 枚ずつ手札に置き、残りは board_sim_reproduce.py と同じ通常モンスターで埋める。"""
    rows = [TRAPS[k] for k in traps]
    hand = [t.code for t in rows]
    M.need(len(hand) <= HAND_LIMIT, '相手の手札', f'{HAND_LIMIT} 枚を超えます')
    deck = [c for t in rows for c in t.deck]
    return {M.HAND: hand + [M.OPPONENT_CARD] * (HAND_LIMIT - len(hand)),
            M.DECK: deck + [M.OPPONENT_CARD] * (M.OPPONENT_DECK - HAND_LIMIT - len(deck)), M.EXTRA: [c for t in rows for c in t.extra]}


def build_fixture(data: dict, opponent: dict[int, list[int]]) -> list[list[int]]:
    """自分側は board_sim_reproduce.py と同じ並び。相手側だけを差し替える。"""
    own = [r for r in M.build_fixture(data) if r[1] == 0]
    return own + [[code, 1, 1, place, i, M.FACEDOWN] for place, codes in opponent.items() for i, code in enumerate(codes)]


def check_start(s: dict, fixture: list[list[int]]) -> None:
    """エンジンが実際に配ったカードが、両方のプレイヤーの手札・デッキ・EX とも想定どおりか。"""
    for player in (0, 1):
        for place, name in ((M.HAND, '手札'), (M.DECK, 'デッキ'), (M.EXTRA, 'EXデッキ')):
            want = Counter(r[0] for r in fixture if (r[1], r[3]) == (player, place))
            have = Counter(s['deck_codes'][player] if place == M.DECK else
                           (c['code'] for c in s['cards'] if (c['controller'], c['location']) == (player, place)))
            if want != have:
                raise RuntimeError(f'開始時の{"相手" if player else "自分"}の{name}が想定と違います: 足りない {dict(want - have)}、余分 {dict(have - want)}')


# --- 再生しながらの記録 ---

class Tracker(M.Reproducer):
    """照合と手の選び方は Reproducer のまま、相手に示された誘発と、カードの移動を記録する。

    手順の番号は、その時点で最後に照合した応答の手順。最初の応答より前は 0。"""

    def __init__(self, data: dict, session: Any, cards: D.Cards, traps: Iterable[str] = (), emit: Callable[[dict], None] = lambda row: None):
        super().__init__(data, session, cards, emit)
        self.traps = {cards.canonical(TRAPS[k].code): k for k in traps}
        self.windows: dict[str, list[dict]] = {k: [] for k in traps}
        self.events: list[dict] = []
        self.step_now = 0
        self.seen = 0  # 読み終えた移動の記録の数

    def drain(self) -> None:
        new = self.session.events(self.seen)
        self.seen += len(new)
        # 同時の召喚・サーチをまとめるための印: 最後に行った、メインフェイズの操作か発動
        acts = [d['n'] for d in self.decisions if d['message'] in (*M.COMMAND_MESSAGES, 'select_chain') and d['sig'][0] != 'Cancel']
        for kind, code, source, to, reason, _, link, link_player in new:
            if kind in (MOVE, DRAW):
                self.events.append({'kind': kind, 'code': code, 'from': source >> 8 & 255, 'to': to >> 8 & 255, 'controller': to & 255, 'position': to >> 24,
                                    'reason': reason, 'step': self.step_now, 'group': (acts[-1] if acts else -1, link, link_player)})

    def record_windows(self, s: dict) -> None:
        if s['to_play'] != 1 or s['turn_count'] != 1:
            return
        offered: dict[str, set[int]] = {}
        for a in s['actions']:
            if a['act'] == 'Activate' and (card := M.option_card(s, a)) and (card['controller'], card['location']) == (1, 'hand'):
                if key := self.traps.get(self.cards.canonical(card['code'])):
                    offered.setdefault(key, set()).add(a['effect'])
        own = [d for d in self.decisions if d['to_play'] == 0 and d['sig'][0] != 'Cancel']
        chain = [{'code': c['code'], 'name': self.cards.name(c['code']), 'player': c['player']} for c in s['public_chain']]
        # 何も進んでいないのに、もう一度尋ねられたもの（パスの後の聞き直しなど）は、同じ窓に数える
        state = [s['phase'], [(c['code'], c['player'], c['description']) for c in s['public_chain']], len(own), len(self.events)]
        for key, effects in offered.items():
            last = self.windows[key][-1] if self.windows[key] else None
            if last and last['state'] == state:
                last['prompts'] += 1
                continue
            self.windows[key].append({
                'step': self.step_now, 'title': self.title(self.step_now), 'decision': len(self.decisions), 'phase': PHASES.get(s['phase'], 'バトル'),
                'chain': chain, 'previous': own[-1]['text'] if own else None, 'effects': sorted(effects), 'prompts': 1, 'state': state, 'events_before': len(self.events),
                'monsters': [self.cards.name(c['code']) for c in s['cards'] if c['controller'] == 0 and c['location'] == MZONE and c['position'] & FACEUP]})

    def title(self, step: int) -> str:
        return self.data['route']['steps'][step - 1]['title'] if step else '（最初の操作の前）'

    def choose(self, s: dict) -> tuple[dict, str, Optional[dict]]:
        self.drain()
        self.record_windows(s)
        chosen = super().choose(s)
        if chosen[2]:
            self.step_now = chosen[2]['step']
        return chosen

    def result(self, s: dict, failure: Optional[dict]) -> dict:
        self.drain()
        return {**super().result(s, failure), 'windows': self.windows, 'events': self.events}


def replay(data: dict, session: Any, cards: D.Cards, fixture: list[list[int]], traps: Iterable[str], emit: Callable[[dict], None] = lambda row: None) -> dict:
    """1 局。session（snapshot・step・events・lua_errors）を差し替えれば、エンジンなしでも動く。"""
    check_start(session.snapshot(), fixture)
    result = Tracker(data, session, cards, traps, emit).run()
    return {**result, 'lua_errors': session.lua_errors()}


class Session(T.PlaySession):
    def events(self, start: int) -> list:
        return self.native.benchmark_events(start)


def play(data: dict, fixture: list[list[int]], traps: list[str], seed: int, cards: D.Cards, root: Path) -> dict:
    """本物のエンジンで 1 局。エンジンは 1 プロセスで 1 局だけ使い、落ちても記録が残るよう子プロセスで動かす。"""
    with tempfile.TemporaryDirectory(prefix='board-sim-') as work:
        for player, name in enumerate((M.DECK_NAME, M.OPPONENT_NAME)):
            main, extra = ([str(r[0]) for r in fixture if r[1] == player and (r[3] == M.EXTRA) == x] for x in (False, True))
            (Path(work) / f'{name}.ydk').write_text('\n'.join(['#main', *main, '#extra', *extra, '!side', '']), encoding='utf-8')
        return M.collect(M.run_isolated(lambda send: replay(
            data, Session(fixture, M.make_config(seed), Path(work), root), cards, fixture, traps, send)))


# --- 指標 ---

def grouped(events: list[dict], wanted: Callable[[dict], bool]) -> list[list[dict]]:
    """wanted に合う移動を、同時に起きたものごとにまとめる: 間にほかの移動が無く、同じ操作・同じ効果の処理の中で続いたもの。"""
    groups: list[list[dict]] = []
    before = None
    for e in events:
        if wanted(e):
            if before is not None and before['group'] == e['group']:
                groups[-1].append(e)
            else:
                groups.append([e])
            before = e
        else:
            before = None
    return groups


def is_special(e: dict) -> bool:
    return e['kind'] == MOVE and e['to'] == MZONE and e['from'] != MZONE and bool(e['reason'] & REASON_SPSUMMON)


def is_normal(e: dict) -> bool:
    """通常召喚（効果による召喚も含む）。エンジンは、移動の時点ではまだ「召喚」の理由を付けないので、手札から表側で出たことで見る。"""
    return e['kind'] == MOVE and (e['from'], e['to']) == (M.HAND, MZONE) and bool(e['position'] & FACEUP) and not e['reason'] & REASON_SPSUMMON


def is_search(e: dict) -> bool:
    """自分がデッキからカードを手札に加えた（サーチかドロー）。"""
    return e['controller'] == 0 and (e['kind'] == DRAW or e['kind'] == MOVE and (e['from'], e['to']) == (M.DECK, M.HAND))


def structure(result: dict, hand_traps: dict[int, str], cards: D.Cards) -> dict:
    """誘発を使わない指標。召喚・サーチはカードの移動の記録から、残った誘発は最後の盤面から数える。"""
    events, board = result['events'], result['final_board']
    summoned = [e for e in events if is_normal(e) or is_special(e)]
    special, searches = grouped(events, is_special), grouped(events, is_search)
    from_deck = [g for g in special if any(e['from'] in (M.DECK, M.EXTRA) for e in g)]
    monsters = any(c['zone'] < 7 for c in board['field'])
    # サイトの最後の手札に名前が無いカードは、手順の中で引いた「不明なカード」。何を引くかは山札の並びしだいなので、確かな残りと分ける
    known, remaining = Counter(map(cards.canonical, result['site_final_board']['hand'])), []
    for c in map(cards.canonical, board['hand']):
        drawn = not known[c]
        known[c] -= not drawn
        if c in hand_traps:
            usable = not (c in NEEDS_EMPTY_FIELD and board['field'] or c in NEEDS_NO_MONSTER and monsters)
            remaining.append({'code': c, 'name': hand_traps[c], 'usable': usable, 'drawn': drawn})

    def rows(groups: list[list[dict]]) -> list[dict]:
        return [{'step': g[0]['step'], 'cards': [cards.name(e['code']) for e in g]} for g in groups]

    return {'summons': sum(map(is_normal, events)), 'special_summons': sum(map(is_special, events)), 'total_summons': len(summoned),
            'special_summon_times': len(special), 'deck_extra_ss': len(from_deck), 'deck_extra_ss_cards': sum(e['from'] in (M.DECK, M.EXTRA) for g in special for e in g),
            'fifth_summon_step': summoned[NIBIRU_SUMMONS - 1]['step'] if len(summoned) >= NIBIRU_SUMMONS else None, 'searches': len(searches),
            'remaining_hand_traps': {'count': len(remaining), 'usable': sum(r['usable'] and not r['drawn'] for r in remaining), 'drawn': sum(r['drawn'] for r in remaining),
                                     'cards': remaining},
            'special_summon_log': rows(special), 'search_log': rows(searches)}


def trap_report(key: str, result: dict) -> dict:
    windows = result['windows'][key]
    steps = Counter(w['step'] for w in windows)
    return {'code': TRAPS[key].code, 'name': TRAPS[key].name, 'windows': len(windows), 'first_step': windows[0]['step'] if windows else None, 'step_count': len(steps),
            'steps': [{'step': k, 'windows': n} for k, n in sorted(steps.items())],
            'details': [{k: v for k, v in w.items() if k not in ('state', 'events_before')} for w in windows]}


def droll_report(result: dict) -> dict:
    """最初のドロールの窓と、その後（ドロールが通れば止まる）サーチ・ドロー。"""
    windows = result['windows']['droll']
    after = grouped(result['events'][windows[0]['events_before']:], is_search) if windows else []
    return {'first_step': windows[0]['step'] if windows else None, 'searches_after': len(after), 'cards_after': sum(map(len, after))}


def problem(result: dict, base: Optional[dict] = None) -> Optional[str]:
    """この再生を測定に使えない理由。base は誘発なしの再生。"""
    if result['status'] != 'complete':
        f = result['failure']
        return f'{f["reason"]}{"（期待した操作: " + f["expected"] + "）" if f.get("expected") else ""}'
    if not result['goal_reached']:
        return '手順を再現したが、目標盤面に届かない'
    if result['lua_errors']:
        return f'カードスクリプトのエラーが {result["lua_errors"]} 件ある'
    if base:
        def own_side(r: dict) -> tuple:
            moves = [(e['code'], e['from'], e['to'], e['step']) for e in r['events'] if is_normal(e) or is_special(e) or is_search(e)]
            return [[d['index'], d['sig']] for d in r['decisions'] if d['to_play'] == 0], r['final_board'], moves
        if own_side(base) != own_side(result):
            return '相手に誘発を持たせた再生で、自分側の手順か盤面が、誘発なしの再生と変わった'
    return None


def measure(data: dict, traps: list[str], hand_traps: dict[int, str], cards: D.Cards, run: Callable[[list[list[int]], list[str]], dict]) -> dict:
    """1 本の手順: 誘発なしで 1 局、誘発の組ごとに 1 局。run(fixture, traps) が 1 局を再生する。"""
    base: Optional[dict] = None
    reports: dict[str, dict] = {}
    droll = None
    for batch in [[], *batches(traps)]:
        result = run(build_fixture(data, opponent_cards(batch)), batch)
        if reason := problem(result, base):
            return {'status': 'failed', 'reason': (f'{"・".join(TRAPS[k].name for k in batch)} を持たせた再生: ' if batch else '誘発なしの再生: ') + reason}
        base = base or result
        reports |= {k: trap_report(k, result) for k in batch}
        if 'droll' in batch:
            droll = droll_report(result)
    nibiru = {'first_step': reports['nibiru']['first_step'], 'windows': reports['nibiru']['windows']} if 'nibiru' in reports else None
    return {'status': 'measured', 'turn_ended': base['turn_ended'], 'site_board_match': base['final_board_match'] and base['step_boards_match'],
            'assumptions': base['assumptions'], 'metrics': {**structure(base, hand_traps, cards), 'droll': droll, 'nibiru': nibiru}, 'traps': reports}


# --- 比較 ---

def score(route: dict) -> dict[str, int]:
    """比べる値。どれも小さいほど良い。測っていない誘発は、どの手順でも 0 になる。"""
    m, traps = route['metrics'], route['traps']
    return {'nibiru': traps['nibiru']['windows'] if 'nibiru' in traps else 0, 'droll': m['droll']['searches_after'] if m['droll'] else 0,
            'single': sum(traps[k]['windows'] for k in SINGLE if k in traps), 'draws': m['special_summon_times'] + m['deck_extra_ss'],
            'remaining': -m['remaining_hand_traps']['usable']}


def rank(routes: list[dict], keys: list[str]) -> list[dict]:
    """辞書式に比べて並べる。値がすべて同じなら同じ順位。測れなかった手順は、順位なしで最後に置く。"""
    measured = [{**r, 'score': score(r)} for r in routes if r['status'] == 'measured']
    order = [tuple(r['score'][k] for k in keys) for r in measured]
    ranked = [{**r, 'rank': 1 + sum(x < mine for x in order)} for r, mine in zip(measured, order)]
    return sorted(ranked, key=lambda r: r['rank']) + [{**r, 'rank': None} for r in routes if r['status'] != 'measured']


# --- 出力 ---

def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in 'WFA' else 1 for c in text)


def table(rows: list[list[Any]]) -> list[str]:
    """2 列目（手順の名前）だけ左寄せの表。"""
    cells = [['-' if c is None else str(c) for c in row] for row in rows]
    sizes = [max(width(row[i]) for row in cells) for i in range(len(cells[0]))]
    return ['  '.join(c + ' ' * (n - width(c)) if i == 1 else ' ' * (n - width(c)) + c for i, (c, n) in enumerate(zip(row, sizes))).rstrip() for row in cells]


def trap_table(title: str, keys: list[str], routes: list[dict]) -> list[str]:
    if not keys:
        return []

    def cell(t: dict) -> str:
        return f'{t["windows"]}/{t["step_count"]}@{t["first_step"]}' if t['windows'] else '0'
    return ['', f'{title}（窓の数/手順の数@最初の手順。0 は撃たれる場面なし）',
            *table([['順位', '手順', *(TRAPS[k].short for k in keys)], *([r['rank'], r['label'], *(cell(r['traps'][k]) for k in keys)] for r in routes)])]


def to_text(report: dict) -> str:
    routes, traps = [r for r in report['routes'] if r['status'] == 'measured'], report['traps']
    lines = []
    if routes:
        head = ['順位', '手順', '通常召喚', '特殊召喚', 'デッキ・EXから', 'ニビル窓(初手順)', 'ドロール初手順', '後のサーチ', '単発窓の計', '残り誘発(撃てる)']
        rows = []
        for r in routes:
            m, left = r['metrics'], r['metrics']['remaining_hand_traps']
            nibiru, droll = m['nibiru'], m['droll']
            rows.append([r['rank'], r['label'], m['summons'], m['special_summons'], m['deck_extra_ss'],
                         nibiru and (f'{nibiru["windows"]}({nibiru["first_step"]})' if nibiru['windows'] else '0'), droll and droll['first_step'],
                         droll and droll['searches_after'], r['score']['single'], f'{left["count"]}({left["usable"]})'])
        lines += ['比較（- は測っていないか、窓が無い）', *table([head, *rows]), *trap_table('既定の誘発', [k for k in traps if k in DEFAULT], routes),
                  *trap_table('オプションの誘発', [k for k in traps if k in OPTIONAL], routes), '', f'並べ方: {" → ".join(report["sort"])}（辞書式。同じなら次の項目）']
    for r in routes:
        m = r['metrics']
        lines += ['', f'■ {r["label"]}（初手: {"、".join(r["hand"])}）']
        for k in traps:
            if (t := r['traps'][k])['windows']:
                where = []
                for s in t['steps']:
                    hit = dict.fromkeys(d['chain'][-1]['name'] for d in t['details'] if d['step'] == s['step'] and d['chain'])
                    where.append(f'{s["step"]}×{s["windows"]}' + (f'[{"・".join(hit)}]' if hit and k in (*SINGLE, *OPTIONAL) else ''))
                lines.append(f'  {t["name"]}: 手順 {"、".join(where)}')
        left = '、'.join(c['name'] + ('' if c['usable'] else '（場にカードがあり撃てない）') + ('（引いたカード。山札の並びしだい）' if c['drawn'] else '')
                        for c in m['remaining_hand_traps']['cards'])
        lines.append(f'  手札に残る誘発: {left or "なし"}')
        if not r['site_board_match']:
            lines.append('  注意: サイトの盤面と違うところがある（詳細は board_sim_reproduce.py）')
        if not r['turn_ended']:
            lines.append('  注意: 「ターンを終了」の前で終わる手順。残り誘発はその時点の手札')
        lines += [f'  仮定: 応答 {a["index"]}: {a["text"]}' for a in r['assumptions']]
    lines += [f'★測れませんでした: {r["label"]}: {r["reason"]}' for r in report['routes'] if r['status'] != 'measured']
    return '\n'.join([*lines, ''])


# --- 入口 ---

def load_hand_traps(cards: D.Cards, path: Path = COMMON) -> dict[int, str]:
    """自分の手札に残った誘発として数えるカード: common.json の hand_traps と無限泡影。"""
    try:
        rows = json.loads(path.read_text(encoding='utf-8'))['hand_traps']
        return {cards.canonical(r['code']): r['name'] for r in rows} | {IMPERM: TRAPS['imperm'].name}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise M.InputError(f'{path}: 手札誘発の一覧を読めません: {e!r}') from e


def load_routes(paths: list[str]) -> list[tuple[dict, dict]]:
    """→ (見出し, 手順の JSON)。1 本でも不正なら、何も動かさずに止める。"""
    stems = Counter(Path(p).stem for p in paths)
    out = []
    for p in paths:
        text = T.read_input(Path(p))
        try:
            data = M.load_route(text)
        except M.InputError as e:
            raise M.InputError(f'{p}: {e}') from e
        out.append(({'label': Path(p).stem if stems[Path(p).stem] == 1 else p, 'path': p, 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()}, data))
    return out


def compare(loaded: list[tuple[dict, dict]], traps: list[str], keys: list[str], seed: int, hand_traps: dict[int, str], cards: D.Cards,
            run: Callable[[dict, list[list[int]], list[str]], dict]) -> dict:
    routes = []
    for n, (head, data) in enumerate(loaded, 1):
        print(f'[board-sim-compare] {n}/{len(loaded)} {head["label"]}', file=sys.stderr, flush=True)
        names = {'hand': [cards.name(c['code']) for c in data['hand']], 'goal': {g: [cards.name(c['code']) for c in data['goal'][g]] for g in D.GROUPS}}
        routes.append({**head, **names, **measure(data, traps, hand_traps, cards, lambda fixture, batch, data=data: run(data, fixture, batch))})
    return {'schema': SCHEMA, 'seed': seed, 'traps': traps, 'batches': batches(traps), 'sort': keys, 'routes': rank(routes, keys)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('routes', nargs='+', help='手順の JSON（board-sim-decode/1）')
    parser.add_argument('--traps', type=parse_traps, default='default',
                        help=f'測る誘発。default（{len(DEFAULT)} 種）、all（{len(TRAPS)} 種）、名前をカンマで並べたもの。名前: {", ".join(TRAPS)}')
    parser.add_argument('--sort', type=parse_sort, default=','.join(SORT_KEYS), help='先に比べる項目（カンマ区切り）。' + '、'.join(f'{k}: {v}' for k, v in SORT_KEYS.items()))
    parser.add_argument('--out', type=Path, help='詳細な JSON の出力先（新しく作る。全部の手順を測れたときだけ書く）')
    parser.add_argument('--seed', type=M.seed_number, default=1, help='エンジンの乱数シード（既定 1）')
    args = parser.parse_args(argv)
    try:
        out = args.out and T.output_path(args.out)  # 再生を始める前に断る
        loaded = load_routes(args.routes)
        root = M.runtime_root()
        cards = D.Cards(D.find_cdb(None))
        hand_traps = load_hand_traps(cards)
        used = opponent_cards([])[M.DECK] + [c for k in args.traps for c in (TRAPS[k].code, *TRAPS[k].deck, *TRAPS[k].extra)]
        for main_deck, extra in [(d['deck']['main'], d['deck']['extra']) for _, d in loaded] + [([{'code': c} for c in used], [])]:
            M.check_cards({'deck': {'main': main_deck, 'extra': extra}}, root, cards)
        report = compare(loaded, args.traps, args.sort, args.seed, hand_traps, cards,
                         lambda data, fixture, batch: play(data, fixture, batch, args.seed, cards, root))
        failed = any(r['status'] != 'measured' for r in report['routes'])
        sys.stdout.write(to_text(report))
        if out and not failed:
            with T.staged(out, folder=False) as tmp:
                tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            print(f'詳細: {args.out}')
        elif out:
            print(f'[board-sim-compare] 測れない手順があるので、{args.out} は書きません', file=sys.stderr)
        return int(failed)
    except M.InputError as e:
        print(f'[board-sim-compare] エラー: {e}', file=sys.stderr)
        return 2
    except (M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-compare] エラー: {e}', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
