#!/usr/bin/env python3
"""盤面シミュレーターの手順（board_sim_decode.py --json の出力）を、このリポジトリの対戦エンジンで再現する。

  python3 scripts/board_sim_decode.py --json '<URL>' > route.json
  WORK=experiments/<フォルダ> PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh \\
    "$PWD/scripts/board_sim_reproduce.py" --json - < route.json > result.json

対戦エンジンは probe_container.sh のコンテナの中にだけある。サイトの応答番号（route.raw）は使わず、route.responses[].action の
意味（操作・カード・場所・説明番号・ゾーン・表示形式など）を、こちらのエンジンの合法手と照合する。合う手が無ければ、似た手に
読み替えずにそこで止め、何番目の何が合わなかったかを出す。形式と照合の規則は docs/board-sim-reproduce.md。

終了コード: 0=最後まで再現して目標盤面に到達、1=途中で止まった・目標に届かない、2=入力が不正、3=エンジンが無い・カードが未収録。
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, suppress
from itertools import combinations
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import tempfile
from typing import Any, Callable, Generator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_decode as D  # noqa: E402

SCHEMA = 'board-sim-reproduce/1'
DECK_NAME, OPPONENT_NAME = 'BoardSim', 'BoardSimOpponent'
OPPONENT_CARD, OPPONENT_DECK = 89631139, 40  # 相手は通常モンスター（青眼の白龍）だけで、何もしない
MAX_STEPS = 2000
STEP_TIMEOUT = 60
HAND, DECK, EXTRA, FACEDOWN = 2, 1, 64, 8
FIELD = ('mzone', 'szone')
MAX_SUM_CARDS = 12  # これより候補の多い「合計を合わせる選択」は、組み合わせが一つかを数えない（省略しない）
EFFECT_OFFSET, SYSTEM_LIMIT = 10010, 10000  # エンジンの effect = 説明番号の下位 4 ビット + 10010。1 万未満はシステム文字列

SPEC = re.compile(r'(o?)([hmsgrx]?)([0-9]+)([a-z]?)')
SPEC_LOCATIONS = {'': 'deck', 'h': 'hand', 'm': 'mzone', 's': 'szone', 'g': 'grave', 'r': 'removed', 'x': 'extra'}
IDLE_ACTS = {'summon': ('Summon',), 'special_summon': ('SpSummon',), 'change_position': ('Repo',), 'set_monster': ('MSet',),
             'set_spell_trap': ('Set',), 'activate': ('Activate',), 'attack': ('Attack', 'DirectAttack')}
PHASES = {'end_turn': 'End', 'to_battle_phase': 'Battle', 'to_main_phase_2': 'Main2'}
COMMAND_MESSAGES = ('select_idlecmd', 'select_battlecmd')
SELECT_MESSAGES = ('select_card', 'select_unselect_card', 'select_tribute', 'select_sum')
SELECT_PROMPTS = ('select_card', 'select_unselect', 'select_tribute', 'select_sum')

U32 = (1 << 32) - 1
MAX_MAIN, MAX_EXTRA, MAX_SEQUENCE, MAX_SEED = 60, 15, 255, 2**31 - 1
DECLARATIONS = ('announce_race', 'announce_attribute', 'announce_card', 'announce_number')
ACTION_TYPES = {  # 問い合わせごとの、board_sim_decode.py の interpret() が返す操作の種類
    'idle': (*D.COMMANDS, 'to_battle_phase', 'end_turn', 'shuffle_hand'), 'battle': (*D.BATTLE_COMMANDS, 'to_main_phase_2', 'end_turn'),
    'chain': ('pass', 'activate'), 'place': ('select_place',), 'disable_field': ('select_place',), 'position': ('select_position',),
    'yes_no': ('yes', 'no'), 'effect_yes_no': ('yes', 'no'), 'option': ('select_option',), 'sort': ('sort_default', 'sort_cards'),
    'counter': ('remove_counters',), **{k: (k,) for k in DECLARATIONS},
    **{k: ('select_cards', 'finish_selection', 'cancel_selection', *(('unselect_cards',) if k == 'select_unselect' else ())) for k in SELECT_PROMPTS}}
ACTION_FIELDS = {  # 操作の種類ごとに必須の項目。再現で読む項目のうち、ここに無いものが付いていれば断る
    **{k: ('card',) for k in (*D.COMMANDS, *D.BATTLE_COMMANDS)}, **{k: ('cards',) for k in ('select_cards', 'unselect_cards', 'sort_cards', 'remove_counters')},
    'select_place': ('places',), 'yes': ('description',), 'no': ('description',), 'select_option': ('value',), **{k: ('value',) for k in DECLARATIONS}}


class InputError(ValueError):
    """手順の JSON が壊れている、または再現できる手順を含んでいない。"""


class Unavailable(RuntimeError):
    """対戦エンジンが無い、またはカードが収録されていない。"""


class Mismatch(Exception):
    """期待する操作に合う合法手が無い。"""


# --- 入力 ---

def need(ok: Any, where: str, what: str) -> None:
    if not ok:
        raise InputError(f'{where}: {what}')


def get(obj: Any, key: str, where: str) -> Any:
    need(isinstance(obj, dict), where, 'オブジェクトではありません')
    need(key in obj, where, f'{key} がありません')
    return obj[key]


def get_int(obj: Any, key: str, where: str, low: int = 0, high: int = U32) -> int:
    value = get(obj, key, where)
    need(D.is_int(value) and low <= value <= high, where, f'{key} が {low}〜{high} の整数ではありません: {value!r:.80}')
    return value


def get_list(obj: Any, key: str, where: str) -> list:
    value = get(obj, key, where)
    need(isinstance(value, list), where, f'{key} が配列ではありません')
    return value


def get_ints(obj: Any, key: str, where: str) -> list[int]:
    values = get_list(obj, key, where)
    need(all(D.is_int(v) and 0 <= v <= U32 for v in values), where, f'{key} に、0〜{U32} の整数でない値があります')
    return values


def card_key(card: dict) -> tuple:
    """同じ応答の中で、カードを見分けるための組。"""
    return tuple(card.get(k) for k in ('code', 'controller', 'location', 'sequence', 'overlay', 'overlay_sequence', 'description'))


def check_place(place: Any, where: str) -> None:
    get_int(place, 'controller', where, 0, 1)
    location = get(place, 'location', where)
    need(isinstance(location, str) and location in D.LOCATIONS.values(), where, f'location が不正です: {location!r:.80}')
    get_int(place, 'sequence', where, 0, {'mzone': 6, 'szone': 5}.get(location, MAX_SEQUENCE))


def check_card(card: Any, where: str, *numbers: str) -> None:
    """盤上のカード。numbers は、このほかに必須の整数の項目。"""
    get_int(card, 'code', where)
    check_place(card, where)
    need(card.get('overlay', True) is True, where, 'overlay が true ではありません')
    if 'overlay' in card:
        get_int(card, 'overlay_sequence', where)
    for key in (*numbers, *(k for k in ('description', 'overlay_sequence') if k in card)):
        get_int(card, key, where)


def check_cards_in(obj: Any, key: str, where: str, *numbers: str) -> list[dict]:
    cards = get_list(obj, key, where)
    for i, card in enumerate(cards):
        check_card(card, f'{where} の {key}[{i}]', *numbers)
    return cards


def check_board(holder: Any, key: str, where: str) -> None:
    """自分側の盤面（self）。相手側は使わない。"""
    where = f'{where} の {key}.self'
    side = get(get(holder, key, where), 'self', where)
    zones = []
    for c in get_list(side, 'field', where):
        get_int(c, 'code', where)
        get_int(c, 'position', where, 1, 15)
        zones.append(get_int(c, 'zone', where, 0, 12))
        if 'materials' in c:
            get_ints(c, 'materials', where)
    need(len(set(zones)) == len(zones), where, '同じゾーンに 2 枚以上のカードがあります')
    for group in D.GROUPS[1:]:
        get_ints(side, group, where)
    get_int(side, 'deck_count', where)
    get_int(side, 'extra_count', where)


def check_response(r: dict, where: str) -> None:
    """問い合わせの候補（candidates）と、選んだ操作（action）。操作が候補の中にあることも確かめる。"""
    prompt, action, c = get(r, 'prompt', where), get(r, 'action', where), get(r, 'candidates', where)
    need(isinstance(prompt, str) and prompt in ACTION_TYPES, where, f'未知の問い合わせです: {prompt!r:.80}')
    kind = get(action, 'type', where)
    need(isinstance(kind, str) and kind in ACTION_TYPES[prompt], where, f'{prompt} の操作として不正な種類です: {kind!r:.80}')
    get_int(c, 'player', where, 0, 1)
    fields = {*ACTION_FIELDS.get(kind, ()), *(('card',) if prompt == 'effect_yes_no' else ())}
    need({'card', 'cards', 'places', 'description', 'value'} & action.keys() == fields, where, f'{kind} の項目が {sorted(fields)} と違います')

    def chosen(cards: list[dict], among: list[dict]) -> None:
        keys = [card_key(x) for x in cards]
        need(not Counter(keys) - Counter(map(card_key, among)), where, '選んだカードが候補にありません')

    if prompt in ('idle', 'battle'):
        rows = get_list(c, 'actions', where)
        for row in rows:
            command = get(row, 'command', where)
            need(command in (D.COMMANDS if prompt == 'idle' else D.BATTLE_COMMANDS), where, f'候補の command が不正です: {command!r:.80}')
            get_int(row, 'response', where)
            check_card(get(row, 'card', where), where, *(('description',) if command == 'activate' else ()))
        if kind in (*D.COMMANDS, *D.BATTLE_COMMANDS):
            check_card(get(action, 'card', where), where, *(('description',) if kind == 'activate' else ()))
            number = get_int(r, 'response', where)
            need(any((x['command'], x['response'], card_key(x['card'])) == (kind, number, card_key(action['card'])) for x in rows),
                 where, '選んだ操作が候補にありません')
    elif prompt == 'chain':
        cards = check_cards_in(c, 'cards', where, 'description')
        if kind == 'activate':
            check_card(get(action, 'card', where), where, 'description')
            chosen([action['card']], cards)
    elif prompt in SELECT_PROMPTS:
        extra = ('sum',) if prompt == 'select_sum' else ()
        cards = check_cards_in(c, 'cards', where, *extra)
        if extra:
            check_cards_in(c, 'mandatory', where, *extra)
            get_int(c, 'sum', where)
        selected = check_cards_in(c, 'selected', where) if prompt == 'select_unselect' else []
        if prompt == 'select_unselect':
            need(isinstance(get(c, 'finishable', where), bool), where, 'finishable が真偽値ではありません')
        if kind in ('select_cards', 'unselect_cards'):
            chosen(check_cards_in(action, 'cards', where), cards if kind == 'select_cards' else cards + selected)
    elif prompt in ('place', 'disable_field'):
        for holder in (c, action):
            for p in get_list(holder, 'places', where):
                check_place(p, where)
                need(p['location'] in ('mzone', 'szone'), where, '場所の選択が、フィールドのゾーンではありません')
                need(p.get('zone') == D.zone_index(p['location'], p['sequence']), where, 'zone が location・sequence と合いません')
        keys = [[(p['controller'], p['zone']) for p in holder['places']] for holder in (c, action)]
        need(keys[1] and len(set(keys[1])) == len(keys[1]) and set(keys[1]) <= set(keys[0]), where, '選んだ場所が候補にありません')
    elif prompt == 'position':
        get_int(action, 'code', where)
        need(get_int(action, 'position', where) in D.POSITIONS and action['position'] & get_int(c, 'choices', where, 1, 15), where, '選んだ表示形式が候補にありません')
    elif prompt in ('yes_no', 'effect_yes_no'):
        need(get_int(action, 'description', where) == get_int(c, 'description', where), where, '説明番号が候補と違います')
        if prompt == 'effect_yes_no':
            check_card(get(action, 'card', where), where)
            check_card(get(c, 'card', where), where)
            chosen([action['card']], [c['card']])
    elif prompt in ('option', 'announce_number'):
        values, index = get_ints(c, 'values', where), get_int(action, 'index', where)
        need(index < len(values) and get_int(action, 'value', where) == values[index], where, '選んだ値が候補にありません')
    elif prompt == 'sort':
        cards = check_cards_in(c, 'cards', where)
        if kind == 'sort_cards':
            chosen(check_cards_in(action, 'cards', where), cards)
        need(kind == 'sort_default' or sorted(get_ints(action, 'order', where)) == list(range(len(cards))), where, '並べ替えの順番が候補と合いません')
    elif prompt == 'counter':
        cards = check_cards_in(c, 'cards', where, 'counter')
        chosen(check_cards_in(action, 'cards', where), cards)
        counts = get_ints(action, 'counts', where)
        need(len(counts) == len(cards) and sum(counts) == get_int(c, 'count', where) and all(n <= x['counter'] for n, x in zip(counts, cards)),
             where, '取り除くカウンターの数が候補と合いません')
    elif prompt == 'announce_card':
        get_int(action, 'value', where, 1)
    else:  # 種族・属性
        value = get_int(action, 'value', where, 1)
        need(value & get_int(c, 'choices', where) == value, where, '宣言した値が候補にありません')
        get_int(c, 'count', where, 1)


def load_route(text: str) -> dict:
    """board-sim-decode/1 の JSON を読み、再現に使う項目の型・範囲・参照関係をすべて確かめる。"""
    try:
        data = json.loads(text)
        json.dumps(data, ensure_ascii=False).encode('utf-8')  # 片割れのサロゲートなど、後で表示できない文字列をここで断る
    except (ValueError, RecursionError) as e:
        raise InputError(f'JSON として読めません: {e}') from e
    if not isinstance(data, dict) or data.get('schema') != D.SCHEMA:
        raise InputError(f'{D.SCHEMA} の JSON ではありません（board_sim_decode.py --json の出力を渡してください）')
    route = data.get('route')
    status = route.get('status') if isinstance(route, dict) else None
    if status != 'complete':
        raise InputError(f'手順が最後まで復元されていません（route.status = {status!r:.80}）')

    deck, goal = get(data, 'deck', '手順の JSON'), get(data, 'goal', '手順の JSON')
    for holder, key, limit in ((deck, 'main', MAX_MAIN), (deck, 'extra', MAX_EXTRA), (data, 'hand', MAX_MAIN), *((goal, g, MAX_MAIN + MAX_EXTRA) for g in D.GROUPS)):
        cards = get_list(holder, key, 'デッキ・初手・目標盤面')
        need(len(cards) <= limit, key, f'カードが多すぎます（{len(cards)} 枚、上限 {limit}）')
        for c in cards:
            get_int(c, 'code', f'デッキ・初手・目標盤面の {key}', 1)
    need(deck['main'], 'deck.main', 'カードがありません')
    zones = [get_int(c, 'zone', '目標盤面の field', 0, 12) for c in goal['field'] if 'zone' in c]
    need(not zones or len(zones) == len(goal['field']) == len(set(zones)), '目標盤面の field', 'zone が、カードと 1 対 1 に対応していません')
    if Counter(c['code'] for c in data['hand']) - Counter(c['code'] for c in deck['main']):
        raise InputError('初手に、メインデッキに無いカードがあります')

    responses, steps = get_list(route, 'responses', 'route'), get_list(route, 'steps', 'route')
    need(responses and steps, 'route', '手順が空です')
    need(len(responses) <= D.MAX_RESPONSES, 'route', f'応答が多すぎます（{len(responses)} 個、上限 {D.MAX_RESPONSES}）')
    owner = []  # 応答の番号 → 手順の番号
    for i, step in enumerate(steps, 1):
        where = f'手順 {i}'
        get_int(step, 'index', where, i, i)
        need(isinstance(get(step, 'title', where), str), where, 'title が文字列ではありません')
        listed = get_ints(step, 'responses', where)
        need(listed and listed == list(range(len(owner), len(owner) + len(listed))), where, 'responses が、応答の続き番号ではありません')
        owner += [i] * len(listed)
        check_board(step, 'board', where)
    need(len(owner) == len(responses), 'route', f'手順が持つ応答の数（{len(owner)}）が、応答の数（{len(responses)}）と違います')
    for i, r in enumerate(responses):
        get_int(r, 'index', f'応答 {i}', i, i)
        get_int(r, 'step', f'応答 {i}', owner[i], owner[i])
        check_response(r, f'応答 {i}')
    check_board(route, 'initial_board', 'route')
    check_board(route, 'final_board', 'route')
    return data


def build_fixture(data: dict) -> list[list[int]]:
    """固定初手の並び [カード番号, 持ち主, コントローラー, 場所, 列, 表示形式]。

    サイトではドローしたカードが「不明なカード」になり、手順の残りには使われない。こちらでは実物を引くので、手順で使うカードを
    引いてしまわないよう、手順と目標盤面に出てこないカードを山札の上（先の行）に置く。"""
    used = {c['code'] for group in D.GROUPS for c in data['goal'][group]}
    for r in data['route']['responses']:
        action = r['action']
        used |= {c['code'] for c in (*action.get('cards', ()), *([action['card']] if 'card' in action else ()))}
    hand = [c['code'] for c in data['hand']]
    rest = [c['code'] for c in data['deck']['main']]
    for code in hand:
        rest.remove(code)
    rest.sort(key=lambda code: code in used)
    rows = [[code, 0, 0, HAND, i, FACEDOWN] for i, code in enumerate(hand)]
    rows += [[code, 0, 0, DECK, i, FACEDOWN] for i, code in enumerate(rest)]
    rows += [[c['code'], 0, 0, EXTRA, i, FACEDOWN] for i, c in enumerate(data['deck']['extra'])]
    rows += [[OPPONENT_CARD, 1, 1, HAND, i, FACEDOWN] for i in range(5)]
    return rows + [[OPPONENT_CARD, 1, 1, DECK, i, FACEDOWN] for i in range(OPPONENT_DECK - 5)]


# --- エンジン側の読み取り ---

def sig(a: dict) -> list:
    """手本の record.json の mine と同じ、選択肢の中身（scripts/verify/replay.py の sig）。"""
    return [a['act'], a['code'], a['phase'], a['spec'][:1], a['effect'], a['place'], a['finish'], a['position']]


def option_card(snapshot: dict, a: dict) -> Optional[dict]:
    """選択肢が指すカード。a['code'] は効果の文面を持つカードなので、場所が分かればそこにある実物の番号を使う。"""
    m = SPEC.fullmatch(a['spec'])
    if not m:
        return None
    opponent, zone, number, material = m.groups()
    card = {'code': a['code'], 'controller': snapshot['to_play'] ^ bool(opponent), 'location': SPEC_LOCATIONS[zone],
            'sequence': int(number) - 1}
    for c in snapshot['cards']:
        if (c['controller'], D.LOCATIONS.get(c['location']), c['sequence']) == (card['controller'], card['location'], card['sequence']):
            if material:
                overlay = ord(material) - ord('a')
                return {**card, 'overlay': True, 'overlay_sequence': overlay, 'code': (c['overlay'][overlay:] or [a['code']])[0]}
            return {**card, 'code': c['code']}
    return card


def read_board(snapshot: dict) -> dict:
    """board_sim_decode.py の final_board と同じ形の、自分側の盤面。"""
    out: dict[str, Any] = {'field': [], 'hand': [], 'grave': [], 'removed': []}
    own = sorted((c for c in snapshot['cards'] if c['controller'] == 0), key=lambda c: (c['location'], c['sequence']))
    for c in own:
        place = D.LOCATIONS.get(c['location'])
        if place in ('mzone', 'szone'):
            out['field'].append({'code': c['code'], 'zone': D.zone_index(place, c['sequence']), 'position': c['position'],
                                 **({'materials': list(c['overlay'])} if c['overlay'] else {})})
        elif place in out:
            out[place].append(c['code'])
    return {**out, 'deck_count': len(snapshot['deck_codes'][0]), 'extra_count': sum(c['location'] == EXTRA for c in own)}


def compare_boards(want: dict, have: dict, cards: D.Cards) -> list[str]:
    """サイトの盤面 want との違い。番号 0（不明なカード）は、どのカードとも合う。"""
    diffs = []

    def face(c: dict) -> int:
        return c['position'] if c['zone'] < 7 else 1 if c['position'] & 5 else 8  # 魔法罠は表か裏かだけを見る

    a, b = ({c['zone']: c for c in side['field']} for side in (want, have))
    for zone in sorted(a.keys() | b.keys()):
        x, y = a.get(zone), b.get(zone)
        same = x and y and x['code'] in (0, y['code'], *([x['code']] if cards.canonical(x['code']) == cards.canonical(y['code']) else []))
        if not same:
            diffs.append(f'{D.ZONES[zone]}: サイト {cards.name(x["code"]) if x else "なし"} / こちら {cards.name(y["code"]) if y else "なし"}')
        elif face(x) != face(y):
            diffs.append(f'{D.ZONES[zone]}の{cards.name(y["code"])}: 表示形式が サイト {x["position"]} / こちら {y["position"]}')
        elif sorted(map(cards.canonical, x.get('materials', []))) != sorted(map(cards.canonical, y.get('materials', []))):
            diffs.append(f'{D.ZONES[zone]}の{cards.name(y["code"])}: X素材が違う')
    for group in D.GROUPS[1:]:
        x, y = (Counter(map(cards.canonical, side[group])) for side in (want, have))
        unknown = x.pop(0, 0)
        lost, extra = x - y, y - x
        if lost or extra.total() != unknown:
            diffs.append(f'{D.GROUP_NAMES[group]}: サイトだけ {[cards.name(c) for c in lost.elements()]}'
                         f'{f"＋不明 {unknown} 枚" if unknown else ""} / こちらだけ {[cards.name(c) for c in extra.elements()]}')
    for key, label in (('deck_count', '残りデッキ'), ('extra_count', 'EXデッキ')):
        if want[key] != have[key]:
            diffs.append(f'{label}: サイト {want[key]} 枚 / こちら {have[key]} 枚')
    return diffs


# --- 照合 ---

class Reproducer:
    """session（snapshot()・step(番号) -> 終局か）を、サイトの手順どおりに進める。

    1 回の問い合わせにつき choose() が選択肢を一つ決める。サイトにあってこちらに無い問い合わせ（同じ結果になると分かるもの）は
    skip、こちらにだけある問い合わせは「チェーンしない」「選択を終える」で答えられるときだけ補う。

    選択した手・省略・盤面の比較は、そのつど emit へ送る。エンジンが落ちても、そこまでの記録と、実行中だった手が分かる。"""

    def __init__(self, data: dict, session: Any, cards: D.Cards, emit: Callable[[dict], None] = lambda row: None):
        self.data, self.session, self.cards, self.emit = data, session, cards, emit
        self.responses = data['route']['responses']
        self.pos = 0                                  # 次に照合する応答
        self.source: Optional[dict] = None            # カードを選んでいる途中の応答
        self.picks: list[dict] = []                   # そのうち、まだ選んでいないカード
        self.taken: list[dict] = []                   # もう選んだカード
        self.automatic = 0                            # そのうち、最初の問い合わせの前に自動で選ばれた枚数（合計を合わせる選択だけ）
        self.initial_sum_options: list[dict] = []     # select_sum の最初の問い合わせで提示された候補カード
        self.last: Optional[dict] = None              # 直前にカードを選んだ問い合わせ（続きかどうかの確認に使う）
        self.log: list[dict] = [{'index': r['index'], 'step': r['step'], 'prompt': r['prompt'], 'type': r['action']['type'],
                                 'result': 'pending', 'decisions': [], 'notes': []} for r in self.responses]
        self.decisions: list[dict] = []
        self.checks: list[dict] = []
        self.assumptions: list[dict] = []
        self.remarks: list[tuple[bool, str]] = []     # match() が付けた（仮定か、文）。その選択肢を採用したときだけ記録する
        self.why: dict[int, str] = {}                 # 応答の番号 → 合わなかった理由
        self.dirty = set(range(len(self.log)))        # まだ送っていない記録
        self.sent = {'step_boards': 0, 'assumptions': 0}

    # 記録 ------------------------------------------------------------------------

    def entry(self, e: dict) -> dict:
        self.dirty.add(e['index'])
        return self.log[e['index']]

    def note(self, e: dict, text: str) -> None:
        notes = self.entry(e)['notes']
        if text not in notes:
            notes.append(text)

    def record_remarks(self, e: dict, remarks: list[tuple[bool, str]]) -> None:
        for assumed, text in remarks:
            self.note(e, text)
            row = {'index': e['index'], 'text': text}
            if assumed and row not in self.assumptions:
                self.assumptions.append(row)

    def sync(self, **event: Any) -> None:
        """前に送ってから変わった記録を送る。"""
        new = {'step_boards': self.checks[self.sent['step_boards']:], 'assumptions': self.assumptions[self.sent['assumptions']:]}
        self.sent = {'step_boards': len(self.checks), 'assumptions': len(self.assumptions)}
        event |= {k: v for k, v in new.items() if v}
        if self.dirty:
            event['log'] = [self.log[i] for i in sorted(self.dirty)]
            self.dirty.clear()
        if event:
            self.emit(event)

    # 照合の部品 ------------------------------------------------------------------

    def same(self, a: int, b: int) -> bool:
        return self.cards.canonical(a) == self.cards.canonical(b)

    def same_place(self, a: dict, b: dict) -> bool:
        """持ち主・場所が同じか。フィールドは列も、X 素材は何番目の素材かも同じものだけ。"""
        return ((a['controller'], a['location'], bool(a.get('overlay'))) == (b['controller'], b['location'], bool(b.get('overlay')))
                and (a['location'] not in FIELD or a['sequence'] == b['sequence'])
                and (not a.get('overlay') or (a['sequence'], a.get('overlay_sequence')) == (b['sequence'], b.get('overlay_sequence'))))

    def places(self, s: dict, want: dict, options: list[dict]) -> list[tuple[dict, dict]]:
        """want と、場所・カード番号が同じ選択肢。"""
        out = [(a, card) for a in options if (card := option_card(s, a)) and self.same_place(card, want)
               and (want['code'] == 0 or self.same(card['code'], want['code']))]
        # 手札・墓地・山札の同名カードは列がずれ得るので、同じ列を優先するだけにする
        return sorted(out, key=lambda x: x[1]['sequence'] != want['sequence'])

    def find_card(self, s: dict, want: dict, options: list[dict], e: dict) -> Optional[dict]:
        found = self.places(s, want, options)
        if want['code'] or not found:
            return found[0][0] if found else None
        # 不明なカード: サイトの候補に名前が出ているカードを、場所と列が同じもの、列だけ違うものの順に先に対応させ、残りから選ぶ
        taken = Counter(map(card_key, self.taken if self.source is e else ()))
        known = []
        for c in e['candidates'].get('cards', ()):
            if taken[card_key(c)]:
                taken[card_key(c)] -= 1
            elif c['code'] and self.same_place({**c, 'sequence': want['sequence']} if c['location'] not in FIELD else c, want):
                known.append(c)
        for exact in (True, False):
            for c in list(known):
                hit = next((x for x in found if self.same(x[1]['code'], c['code']) and (not exact or x[1]['sequence'] == c['sequence'])), None)
                if hit:
                    found.remove(hit)
                    known.remove(c)
        if not found:
            return None
        self.remarks.append((True, f'サイトでは不明なカード（ドローしたカードなど）の代わりに {self.cards.name(found[0][1]["code"])} を使った'))
        return found[0][0]

    def find_effect(self, s: dict, want: dict, description: int, options: list[dict], listed: list[dict], e: dict) -> Optional[dict]:
        """want のカードの効果のうち、説明番号が同じもの。

        サイトの候補 listed でもこちらでも、そのカードの効果が一つだけなら、説明番号の違いは記録して許す。"""
        found = [a for a, _ in self.places(s, want, [a for a in options if a['act'] == 'Activate'])]
        exact = [a for a in found if self.same_effect(a, description)]
        if exact:
            return exact[0]
        if len(found) == 1 and sum(self.same_place(c, want) and self.same(c['code'], want['code']) for c in listed) == 1:
            self.remarks.append((True, f'説明番号がサイト（{description}）と違うが、このカードの効果の候補が一つなので採用した（こちら: {found[0]["effect"]}）'))
            return found[0]
        return self.deny(e, '同じカードの、同じ説明番号の効果がありません')

    def same_effect(self, a: dict, description: int) -> bool:
        if description < SYSTEM_LIMIT:
            return a['effect'] == description
        return a['effect'] == (description & 15) + EFFECT_OFFSET and self.same(a['code'], description >> 4)

    def deny(self, e: dict, reason: str) -> None:
        self.why[e['index']] = reason

    def match(self, s: dict, e: dict) -> Optional[dict]:
        """応答 e と同じ意味の選択肢。問い合わせの種類や答える側が違う、または合う手が無ければ None。"""
        self.remarks = []
        message, options, prompt, action, listed = s['message'], s['actions'], e['prompt'], e['action'], e['candidates']
        kind = action['type']
        if listed['player'] != s['to_play']:
            return self.deny(e, f'答える側が違います（サイトはプレイヤー {listed["player"]}、こちらは {s["to_play"]}）')
        cancel = next((a for a in options if a['act'] == 'Cancel'), None)
        if message in COMMAND_MESSAGES and prompt == {'select_idlecmd': 'idle', 'select_battlecmd': 'battle'}[message]:
            if kind in PHASES:
                return next((a for a in options if a['phase'] == PHASES[kind]), None)
            if kind not in IDLE_ACTS:
                return None
            options = [a for a in options if a['act'] in IDLE_ACTS[kind]]
            rows = [x for x in listed['actions'] if x['command'] == kind]
            if kind == 'activate':
                return self.find_effect(s, action['card'], action['card']['description'], options, [x['card'] for x in rows], e)
            return self.find_command(s, e, options, [x['response'] for x in rows if card_key(x['card']) == card_key(action['card'])])
        if message == 'select_chain' and prompt == 'chain':
            return cancel if kind == 'pass' else self.find_effect(s, action['card'], action['card']['description'], options, listed['cards'], e)
        if message == 'select_effectyn' and prompt == 'effect_yes_no':  # 「いいえ」でも、同じカードの同じ効果の確認かを見る
            yes = next((a for a, _ in self.places(s, action['card'], [a for a in options if a['act'] == 'Activate'])
                        if self.same_effect(a, action['description'])), None)
            return (yes if kind == 'yes' else cancel) if yes else self.deny(e, '確認している効果のカードか説明番号が違います')
        if message == 'select_yesno' and prompt == 'yes_no':
            yes = next((a for a in options if a['act'] == 'Activate' and self.same_effect(a, action['description'])), None)
            return (yes if kind == 'yes' else cancel) if yes else self.deny(e, '確認の説明番号が違います')
        if message in SELECT_MESSAGES and prompt in SELECT_PROMPTS:
            return self.match_selection(s, e)
        if message in ('select_place', 'select_disfield') and prompt == {'select_place': 'place', 'select_disfield': 'disable_field'}[message]:
            if len(action['places']) != 1:
                return self.deny(e, '2 か所以上の場所の選択は、こちらのエンジンが未対応です')
            p = action['places'][0]
            place = 1 + (p['location'] == 'szone') * 7 + (p['controller'] != s['to_play']) * 15 + p['sequence']
            return next((a for a in options if a['place'] == place), None)
        if message == 'select_position' and prompt == 'position':
            return next((a for a in options if a['position'] == action['position'] and self.same(a['code'], action['code'])), None)
        if message == 'select_option' and prompt == 'option':
            return next((a for a in options if self.same_effect(a, action['value'])), None)
        if message == 'announce_number' and prompt == 'announce_number':
            return next((a for a in options if a['number'] == action['value']), None)
        if message == 'announce_race' and prompt == 'announce_race':
            return next((a for a in options if a['race'] == action['value']), None)
        if message == 'announce_attrib' and prompt == 'announce_attribute':
            if not all(a.get('attribute') for a in options):
                return self.deny(e, 'こちらのエンジンの選択肢から、属性の値を読めません')
            return next((a for a in options if a['attribute'] == action['value']), None)
        if message == 'announce_card' and prompt == 'announce_card':
            return next((a for a in options if self.same(a['code'], action['value'])), None)
        return None

    def find_command(self, s: dict, e: dict, options: list[dict], responses: list[int]) -> Optional[dict]:
        """発動以外の、メイン・バトルフェイズの操作。responses は、サイトの候補のうち同じカード・同じ操作のもの。

        同じカードに特殊召喚の手順が複数あると、区別する情報が無い。候補の数が同じときだけ、順番どうしを対応させて仮定として残す。"""
        found = self.places(s, e['action']['card'], options)
        found = [a for a, card in found if card['sequence'] == found[0][1]['sequence']]
        if not found:
            return None
        if len(found) != len(responses):
            return self.deny(e, f'同じカードの同じ操作の候補が、サイトは {len(responses)} 通り、こちらは {len(found)} 通りで、対応が決まりません')
        order = responses.index(e['response'])
        if len(found) > 1:
            self.remarks.append((True, f'同じカードの特殊召喚の手順が {len(found)} 通りあるので、{order + 1} 番目どうしを対応させた'))
        return found[order]

    def match_selection(self, s: dict, e: dict) -> Optional[dict]:
        action, listed = e['action'], e['candidates']
        if action['type'] == 'unselect_cards':
            return self.deny(e, '選んだカードを外す操作は、こちらのエンジンでは再現できません')
        if s['message'] in ('select_card', 'select_tribute') and bool(chosen_count(s)) != bool(listed.get('selected')):
            return self.deny(e, '選択の途中かどうかが、サイトと違います')
        if action['type'] == 'finish_selection':
            return next((a for a in s['actions'] if a['finish']), None)
        if action['type'] == 'cancel_selection':
            return next((a for a in s['actions'] if a['act'] == 'Cancel' and not a['finish']), None)
        return next((a for c in action['cards'] if (a := self.find_card(s, c, s['actions'], e))), None)

    def skippable(self, e: dict) -> Optional[str]:
        """こちらのエンジンが尋ねなくても同じ結果になると分かる応答なら、その理由。"""
        action, c, prompt = e['action'], e['candidates'], e['prompt']
        kind = action['type']
        if kind == 'pass':
            return 'チェーンしない（こちらでは確認が無い）'
        if kind == 'shuffle_hand':
            return '手札のシャッフル（こちらのエンジンには無い）'
        if kind == 'finish_selection':  # 直前までに選んだカードだけで終える。こちらでも同じカードを選んで、選択が終わっている
            before = self.responses[e['index'] - 1] if e['index'] else None
            if (c.get('selected') and before and before['prompt'] == prompt
                    and before['candidates']['player'] == c['player'] and before['action']['type'] == 'select_cards'):
                return '選択の終了（こちらでは自動で終わった）'
        if prompt == 'sort':  # こちらのエンジンは常に既定の順。既定の順は 0, 1, 2, … と同じ
            if kind == 'sort_default' or action['order'] == sorted(action['order']):
                return '並べ替え（既定の順のまま）'
            return self.deny(e, 'こちらのエンジンは並べ替えを選べないので、既定と違う順は再現できません')
        if prompt == 'counter':  # こちらのエンジンは、どのカードから取り除くかを尋ねない
            if len(c['cards']) == 1 or sum(x['counter'] for x in c['cards']) == c['count']:
                return 'カウンターの取り除き方が一つなので自動で決まった'
            return self.deny(e, 'こちらのエンジンは、どのカードからカウンターを取り除くかを選べません')
        if kind == 'unselect_cards':
            return self.deny(e, '選んだカードを外す操作は、こちらのエンジンでは再現できません')
        if kind == 'select_cards':
            only = single_sum(c) if prompt == 'select_sum' else len(c['cards']) == 1 and not c.get('finishable')
            return '候補が一つなので自動で決まった' if only and action['cards'] else None
        count = {'place': lambda: len(c['places']), 'disable_field': lambda: len(c['places']), 'position': lambda: c['choices'].bit_count(),
                 'option': lambda: len(c['values']), 'announce_number': lambda: len(c['values']),
                 'announce_race': lambda: c['choices'].bit_count(), 'announce_attribute': lambda: c['choices'].bit_count()}.get(prompt)
        return '候補が一つなので自動で決まった' if count and count() == 1 else None

    # 問い合わせへの答え ------------------------------------------------------------

    def choose(self, s: dict) -> tuple[dict, str, Optional[dict]]:
        """→ (選択肢, 決め方, 対応する応答)"""
        options, self.why = s['actions'], {}
        if self.source:
            e, more = self.source, self.continued(s)
            if more and self.picks:
                return self.pick(s), 'matched', e
            self.close_selection()
            finish = next((a for a in options if a['finish']), None)
            if more and finish and not self.continues(s):
                return finish, 'finish', e
        if hit := self.look_ahead(s):
            e, a, remarks = hit
            self.skip_to(e['index'])
            self.pos += 1
            if e['action']['type'] == 'select_cards':
                self.source, self.picks, self.taken = e, list(e['action']['cards']), []
                self.automatic = chosen_count(s) if s['message'] == 'select_sum' else 0
                self.initial_sum_options = [c for a in s['actions'] if not a['finish'] and (c := option_card(s, a))] if s['message'] == 'select_sum' else []
                return self.pick(s), 'matched', e
            self.record_remarks(e, remarks)
            return a, 'matched', e
        if s['to_play'] == 1:
            return self.opponent(s), 'opponent', None
        cancel = next((a for a in options if a['act'] == 'Cancel'), None)
        if s['message'] == 'select_chain' and cancel:
            return cancel, 'auto_pass', None
        if self.pos >= len(self.responses):
            raise Mismatch(f'サイトの手順を使い切った後に、こちらのエンジンの問い合わせ（{s["message"]}）が未回答で残っています')
        reason = self.why.get(self.pos)
        raise Mismatch('期待する操作に合う合法手がありません' + (f'（{reason}）' if reason else ''))

    def pick(self, s: dict) -> dict:
        """選んでいる途中の応答 source から、次の 1 枚。"""
        found = []
        for i, card in enumerate(self.picks):
            self.remarks = []
            if a := self.find_card(s, card, s['actions'], self.source):
                found.append((a, i, self.remarks))
        if not found:
            raise Mismatch('複数枚の選択の途中で、次に選ぶカードが候補にありません')
        # 合計を合わせる選択では、こちらのエンジンは候補の順に選ばせる。後のカードを先に選ぶと、前のカードが選べなくなる
        a, i, remarks = min(found, key=lambda x: x[0]['index']) if s['message'] == 'select_sum' else found[0]
        self.taken.append(self.picks.pop(i))
        self.record_remarks(self.source, remarks)
        return a

    def continued(self, s: dict) -> bool:
        """直前に 1 枚選んだ問い合わせの続きか。

        こちらのエンジンは、選び始めた複数枚の選択を、残りの候補が一つでも最後まで 1 枚ずつ尋ねる。だから続きなら、答える側・種類・
        最小と最大の枚数が同じで、選んだ枚数がちょうど 1 増え、候補は直前の候補から選んだカードを除いたものになる。"""
        last, specs = self.last, [a['spec'] for a in s['actions'] if not a['finish']]
        if not last or (s['message'], s['to_play']) != (last['message'], last['to_play']) or last['spec'] in specs:
            return False
        if s['message'] == 'select_unselect_card':
            # 1 枚ごとに別の問い合わせで、選んだ枚数も出ない。同じ選択の続きと確かめられないので、残りのカードは持ち越さない
            return not self.picks
        progress = s.get('multi_select')
        if not progress or not last['multi_select'] or tuple(progress) != (last['multi_select'][0] + 1, *last['multi_select'][1:]):
            return False
        if s['message'] == 'select_sum':  # 合計に届く組み合わせの分だけが候補になる
            listed = self.source['candidates']['cards']
            return all(card and any(self.listed(card, c) for c in listed) for card in (option_card(s, a) for a in s['actions'] if not a['finish']))
        return sorted(specs) == sorted(last['rest'])

    def listed(self, card: dict, c: dict) -> bool:
        return self.same_place(card, c) and (not c['code'] or self.same(card['code'], c['code']))

    def close_selection(self) -> None:
        """選択が終わった。まだ選んでいないカードがあれば、次の問い合わせへ持ち越さずに止める。"""
        if self.picks:
            names = '、'.join(self.cards.name(c['code']) for c in self.picks)
            if len(self.picks) != self.automatic:
                raise Mismatch(f'こちらのエンジンの選択が終わったか、別の問い合わせに移ったのに、まだ選んでいないカードがあります: {names}')
            # 合計選択で問い合わせ前に自動で選ばれたカードは、最初の問い合わせの選択肢に含まれないはずのカードと一致する必要がある
            remaining = list(self.initial_sum_options)
            unoffered = []
            for c in self.source['candidates'].get('cards', ()):
                hit = next((i for i, opt in enumerate(remaining) if self.listed(opt, c)), None)
                if hit is not None:
                    remaining.pop(hit)
                else:
                    unoffered.append(c)
            unmatched = list(unoffered)
            for p in self.picks:
                hit = next((i for i, u in enumerate(unmatched) if self.listed(u, p) and (p['code'] == u['code'] or self.same(p['code'], u['code']))), None)
                if hit is None:
                    raise Mismatch(f'自動で選ばれたと確認できないカードが残っています: {names}')
                unmatched.pop(hit)
            self.note(self.source, f'どの組み合わせにも必要なので、問い合わせの前に自動で選ばれた: {names}')
            self.entry(self.source)['result'] = 'matched'
        self.source, self.picks, self.taken, self.automatic, self.initial_sum_options = None, [], [], 0, []

    def continues(self, s: dict) -> bool:
        """「選択を終える」を選べるとき、次の応答が同じ選択の続き（1 枚ずつ選ぶ形）か。"""
        e = self.responses[self.pos] if self.pos < len(self.responses) else None
        return bool(e and e['prompt'] == 'select_unselect' and e['candidates']['selected'] and self.match(s, e))

    def look_ahead(self, s: dict) -> Optional[tuple[dict, dict, list]]:
        """次の応答か、省いてよい応答を飛ばした先で、この問い合わせに合うもの。"""
        hits = []
        for e in self.responses[self.pos:]:
            if a := self.match(s, e):
                hits.append((e, a, self.remarks))
                if s['message'] not in ('select_chain', *SELECT_MESSAGES):
                    break
            if not self.skippable(e):
                break
        # チェーンとカードの選択は、省いた応答にも偶然合うことがある。候補の顔ぶれが同じ問い合わせを優先する
        have = self.faces(option_card(s, a) for a in s['actions'])
        return next((h for h in hits if self.faces(h[0]['candidates'].get('cards', ())) == have), hits[0] if hits else None)

    def faces(self, cards: Any) -> Counter:
        return Counter((self.cards.canonical(c['code']), c['controller'], c['location']) for c in cards if c)

    def skip_to(self, end: int) -> None:
        for e in self.responses[self.pos:end]:
            reason = self.skippable(e)
            if not reason:
                raise Mismatch('こちらのエンジンが、この操作を尋ねませんでした' + (f'（{self.why[e["index"]]}）' if e['index'] in self.why else ''))
            self.entry(e)['result'] = 'skipped'
            self.note(e, reason)
            self.pos += 1

    @staticmethod
    def opponent(s: dict) -> dict:
        """相手は何もしない（手本の passive と同じ選び方）。パスやフェイズ終了がない必須問い合わせは止める。"""
        for a in s['actions']:
            if a['act'] == 'Cancel' or a['finish']:
                return a
        for phase in ('End', 'Main2', 'Battle'):
            for a in s['actions']:
                if a['phase'] == phase:
                    return a
        raise Mismatch(f'相手側（to_play=1）にサイトにない必須問い合わせ（{s["message"]}）が発生しました')

    # 実行 ------------------------------------------------------------------------

    def route_done(self, s: dict) -> bool:
        """「ターンを終了」で終わらない手順を使い切り、自分のメイン・バトルフェイズの操作待ちに戻った状態か。

        それ以外の問い合わせ（はい・いいえ、カードの選択など）が残っていれば、まだ解決の途中なので終わりにしない。"""
        return (s['message'] in COMMAND_MESSAGES and s['to_play'] == 0 and not s['chain_size']
                and all(map(self.skippable, self.responses[self.pos:])))

    def check_step(self, s: dict) -> None:
        """メインフェイズの操作に入る前に、前の操作の後の盤面をサイトと比べる。"""
        if s['message'] != 'select_idlecmd' or s['to_play'] != 0 or self.pos >= len(self.responses):
            return
        upcoming = next((e for e in self.responses[self.pos:] if e['prompt'] == 'idle' or not self.skippable(e)), None)
        if not upcoming or upcoming['prompt'] != 'idle':
            return
        step, route = upcoming['step'] - 1, self.data['route']
        if self.checks and self.checks[-1]['after_step'] == step:
            return
        want = route['steps'][step - 1]['board'] if step else route['initial_board']
        diffs = compare_boards(want['self'], read_board(s), self.cards)
        self.checks.append({'after_step': step, 'match': not diffs, 'differences': diffs})

    def expected_text(self, e: dict) -> str:
        step = self.data['route']['steps'][e['step'] - 1]
        return f'手順 {e["step"]}「{step["title"]}」の応答 {e["index"]}（{e["prompt"]}）: {describe_action(e["action"], self.cards)}'

    def failure(self, s: dict, reason: str) -> dict:
        e = self.source if self.picks else self.responses[self.pos] if self.pos < len(self.responses) else None
        if e:
            self.entry(e)['result'] = 'failed'
        return {'reason': reason, 'response': e and e['index'], 'step': e and e['step'], 'expected': e and self.expected_text(e),
                'expected_action': e and e['action'], 'message': s['message'], 'to_play': s['to_play'], 'turn': s['turn_count'],
                'legal_actions': [describe_option(s, a, self.cards) for a in s['actions']]}

    def run(self) -> dict:
        """→ status: complete（手順を最後まで再現した） / diverged（合わない手で止まった）"""
        failure = None
        ends_turn = self.responses[-1]['action']['type'] == 'end_turn'
        for _ in range(MAX_STEPS):
            self.sync()
            s = self.session.snapshot()
            over = s['turn_count'] >= 2 and not s['chain_size']
            try:
                if over or not ends_turn and self.route_done(s):
                    self.why = {}
                    self.close_selection()
                    left = self.pos < len(self.responses)
                    self.skip_to(len(self.responses) - ends_turn)
                    if left and ends_turn:  # 合法手が「ターン終了」だけなら、エンジンが自動で終える
                        self.entry(self.responses[-1])['result'] = 'skipped'
                        self.note(self.responses[-1], 'ほかにできる行動が無く、自動でターンが終わった')
                        self.pos += 1
                    break
                self.check_step(s)
                a, how, e = self.choose(s)
            except Mismatch as exc:
                failure = self.failure(s, str(exc))
                break
            row = {'n': len(self.decisions), 'to_play': s['to_play'], 'turn': s['turn_count'], 'phase': s['phase'], 'message': s['message'],
                   'index': a['index'], 'options': len(s['actions']), 'how': how, 'response': e and e['index'],
                   'sig': sig(a), 'text': describe_option(s, a, self.cards), 'executed': False}
            self.decisions.append(row)
            if e:
                self.entry(e)['decisions'].append(row['n'])
                self.entry(e)['result'] = 'attempted'
            self.last = None
            if s['message'] in SELECT_MESSAGES and not a['finish']:
                self.last = {'message': s['message'], 'to_play': s['to_play'], 'multi_select': s.get('multi_select'), 'spec': a['spec'],
                             'rest': [x['spec'] for x in s['actions'] if not x['finish'] and x is not a]}
            self.sync(decision=row)  # ここで落ちても、何を選んで落ちたかが残る
            ended = self.session.step(a['index'])
            row['executed'] = True
            if e and not (self.source is e and self.picks):
                self.entry(e)['result'] = 'matched'
            self.sync(executed=row['n'])
            if ended:
                failure = {**self.failure(s, '対局が途中で終わりました'), 'legal_actions': []}
                break
        else:
            failure = self.failure(s, f'{MAX_STEPS} 手を超えても終わりません')
        return self.result(s, failure)

    def result(self, s: dict, failure: Optional[dict]) -> dict:
        complete = failure is None
        board = read_board(s)
        want = self.data['route']['final_board']['self']
        diffs = compare_boards(want, board, self.cards) if complete else None
        goal = self.data['goal']
        zones = [c['zone'] for c in goal['field']] if goal['field'] and all('zone' in c for c in goal['field']) else None
        share = {'goal': {g: [c['code'] for c in goal[g]] for g in D.GROUPS}, 'zones': zones}
        return {'status': 'complete' if complete else 'diverged',
                'goal_reached': complete and D.goal_reached(share, {'self': board}, self.cards),
                'final_board_match': complete and not diffs, 'final_board_differences': diffs,
                'final_board': board, 'site_final_board': want, 'failure': failure, 'step_boards': self.checks,
                'step_boards_match': all(c['match'] for c in self.checks),
                'assumptions': self.assumptions, 'responses': self.log, 'decisions': self.decisions,
                'turn_ended': s['turn_count'] >= 2, 'turn_count': s['turn_count'], 'chain_size': s['chain_size']}


def chosen_count(s: dict) -> int:
    """複数枚の選択を 1 枚ずつ答えている途中なら、もう選んだ枚数。"""
    return s.get('multi_select', (0,))[0]


def single_sum(c: dict) -> bool:
    """合計を合わせる選択で、合計に届く組み合わせが一つだけか（こちらのエンジンは、そのときだけ尋ねずに選ぶ）。"""
    target = c['sum'] - sum(x['sum'] & 255 for x in c['mandatory'])
    values = [{v for v in (x['sum'] & 255, x['sum'] >> 16) if v} for x in c['cards']]
    if len(values) > MAX_SUM_CARDS:
        return False

    def reaches(chosen: tuple) -> bool:
        totals = {0}
        for v in chosen:
            totals = {a + b for a in totals for b in v}
        return target in totals

    return sum(reaches(x) for n in range(1, len(values) + 1) for x in combinations(values, n)) == 1


def describe_card(card: dict, cards: D.Cards) -> str:
    return f'{cards.name(card["code"])}（{D.card_place(card)}{"" if card["location"] in ("mzone", "szone") else str(card["sequence"] + 1)}）'


def describe_action(action: dict, cards: D.Cards) -> str:
    """サイト側の操作。"""
    kind = action['type']
    parts = [describe_card(c, cards) for c in (*([action['card']] if 'card' in action else ()), *action.get('cards', ()))]
    parts += [('相手の' if p['controller'] else '') + D.ZONES[p['zone']] for p in action.get('places', ())]
    if kind == 'select_position':
        parts.append(f'{cards.name(action["code"])}を{D.POSITIONS[action["position"]]}')
    description = action.get('description', action.get('card', {}).get('description', action.get('value')))
    if description is not None:
        parts.append(f'番号 {description}')
    return ' '.join([kind, *parts])


def describe_option(s: dict, a: dict, cards: D.Cards) -> str:
    """こちらのエンジンの選択肢。"""
    if a['finish']:
        return '選択を終える'
    parts = [a['act']] if a['act'] != 'None' else []
    if a['phase'] != 'None':
        parts.append(f'phase={a["phase"]}')
    card = option_card(s, a)
    if card:
        parts.append(describe_card(card, cards))
    elif a['code']:
        parts.append(cards.name(a['code']))
    parts += [f'{k}={a[k]}' for k in ('place', 'position', 'number', 'race', 'attribute') if a.get(k)]
    if a['effect'] >= 0:
        parts.append(f'effect={a["effect"]}')
    return ' '.join(parts)


# --- 本物のエンジン（probe_container.sh のコンテナの中） ---

def runtime_root() -> Path:
    """未追跡のランタイムがある作業ツリー。別の worktree では、コンテナに載せてある共有資産ルートを使う。"""
    for root in (D.REPO, D.ASSETS):
        if (root / RUNTIME / 'ygoenv/ygoenv/ygopro').is_dir():
            return root
    raise Unavailable('対戦エンジンがありません。scripts/docker/probe_container.sh から起動してください')


RUNTIME = 'experiments/artmage-autonomous-university-gpu-20261112/runtime/agent'
VOCABULARY = 'experiments/card-expansion-20261119/vocab/code_list-all.txt'


def make_config(seed: int) -> dict:
    """手本の record.json の make と同じ項目。デッキ名は、手本にするときに学習用のデッキ名へ置き換える。"""
    return dict(num_envs=1, num_threads=1, deck1=DECK_NAME, deck2=OPPONENT_NAME, player=-1, play_mode='self', max_options=128,
                n_history_actions=32, oppo_info=False, async_reset=False, max_steps=2048, max_episode_steps=2048, timeout=10,
                seed=seed, env_type='gymnasium')


def check_cards(data: dict, root: Path, cards: D.Cards) -> None:
    known = {int(x.split()[0]) for x in (root / VOCABULARY).read_text().splitlines() if x.strip()}
    with sqlite3.connect(f'{(root / RUNTIME / "assets/locale/en/cards.cdb").as_uri()}?immutable=1', uri=True) as db:
        known &= {row[0] for row in db.execute('SELECT id FROM datas')}
    missing = sorted({c['code'] for c in (*data['deck']['main'], *data['deck']['extra'])} - known)
    if missing:
        raise Unavailable('対戦エンジンに未収録のカードがあります: ' + '、'.join(f'{cards.name(c)} [{c}]' for c in missing))


class EngineSession:
    """アリーナ（duel_arena/engine.py の DuelSession）と同じ、固定初手・ドローなしの 1 局。モデルは使わない。"""

    def __init__(self, data: dict, fixture: list[list[int]], make: dict, root: Path, work: Path):
        agent = root / RUNTIME
        decks = work / 'decks'
        decks.mkdir()
        main, extra = ([c['code'] for c in data['deck'][k]] for k in ('main', 'extra'))
        for name, deck in ((DECK_NAME, (main, extra)), (OPPONENT_NAME, ([OPPONENT_CARD] * OPPONENT_DECK, []))):
            (decks / f'{name}.ydk').write_text('\n'.join(['#main', *map(str, deck[0]), '#extra', *map(str, deck[1]), '!side', '']))
        os.chdir(agent / 'scripts')  # カードスクリプトを ./script/ から読む
        sys.path[:0] = [str(agent / 'ygoenv')]
        import numpy as np
        import ygoenv
        from ygoenv.ygopro import ygopro_ygoenv as native
        self.np, self.native = np, native
        native.init_module(f'{(agent / "assets/locale/en/cards.cdb").as_uri()}?immutable=1', str(root / VOCABULARY),
                           {p.stem: str(p) for p in sorted(decks.glob('*.ydk'))})
        self.lua_errors_before = native.get_lua_error_count()
        native.set_benchmark_fixture(fixture)
        self.env = ygoenv.make('YGOPro-v1', **make)
        signal.alarm(STEP_TIMEOUT)
        self.obs, _ = self.env.reset()
        signal.alarm(0)

    def snapshot(self) -> dict:
        s = self.native.benchmark_snapshot()
        if s['message'] == 'announce_attrib':  # 一覧に属性の値が無いので、同じ選択肢の観測（12 列目。地 1、水 2、炎 3、…）から読む
            for a in s['actions']:
                number = int(self.obs['actions_'][0][a['index']][11])
                a['attribute'] = 1 << (number - 1) if number else 0
        return s

    def step(self, index: int) -> bool:
        signal.alarm(STEP_TIMEOUT)  # エンジンが応答しなくなったら、このプロセスごと終わらせる（親が記録を残す）
        self.obs, _, terminated, truncated, _ = self.env.step(self.np.array([index], self.np.int32))
        signal.alarm(0)
        return bool(terminated[0] or truncated[0])

    def lua_errors(self) -> int:
        return self.native.get_lua_error_count() - self.lua_errors_before


def record_blockers(result: dict) -> list[str]:
    """手本の record.json の材料にできない理由。scripts/verify/replay.py の hist 形式で再生できる条件と、再現の成功。"""
    return [text for bad, text in (
        (result['status'] != 'complete', '手順を最後まで再現していない'),
        (not result['goal_reached'], '目標盤面に届いていない'),
        (result['lua_errors'], f'カードスクリプトのエラーが {result["lua_errors"]} 件ある'),
        (result['turn_count'] != 2 or result['chain_size'], f'1 ターン目が終わった直後で止まっていない（{result["turn_count"]} ターン目）'),
        (any(d['turn'] != 1 for d in result['decisions']), '2 ターン目以降の選択が含まれている'),
        (not own_moves(result), '1 ターン目の自分の手が無い')) if bad]


def own_moves(result: dict) -> list:
    return [[d['index'], d['sig']] for d in result['decisions'] if d['to_play'] == 0 and d['turn'] == 1]


def engine_record(data: dict, result: dict, fixture: list[list[int]], make: dict) -> dict:
    """手本の record.json（scripts/verify/replay.py の hist 形式）に要る項目。"""
    return {'fixture': fixture, 'make': make, 'seed': make['seed'], 'hand': [c['code'] for c in data['hand']],
            'hist': [d['index'] for d in result['decisions']],
            'mine': own_moves(result),
            'board': sorted(c['code'] for c in result['final_board']['field'])}


def reproduce(data: dict, session: Any, cards: D.Cards, fixture: list[list[int]], make: dict,
              emit: Callable[[dict], None] = lambda row: None) -> dict:
    """1 局を再現して、出力する JSON を作る。session を差し替えれば、エンジンなしでも動く。"""
    result = Reproducer(data, session, cards, emit).run()
    result['lua_errors'] = session.lua_errors()
    result['record_blockers'] = record_blockers(result)
    result['record'] = None if result['record_blockers'] else engine_record(data, result, fixture, make)
    return {'schema': SCHEMA, **result}


def run_isolated(work: Callable[[Callable[[dict], None]], dict]) -> Generator[dict, None, None]:
    """work を子プロセスで動かし、途中の記録と結果を順に返す。

    ネイティブのエンジンは未対応の問い合わせでプロセスごと落ちるので、落ちてもそこまでの記録を残すために分ける。
    エンジン自身の表示が結果に混ざらないよう、子の標準出力は標準エラーへ回す。"""
    read, write = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        status = 1
        try:
            os.close(read)
            os.dup2(2, 1)
            with os.fdopen(write, 'w', encoding='utf-8') as out:
                def send(row: dict) -> None:
                    out.write(json.dumps(row, ensure_ascii=False) + '\n')
                    out.flush()
                try:
                    send({'result': work(send)})
                    status = 0
                except Exception as e:  # noqa: BLE001 - 子の失敗はすべて親へ伝える
                    send({'error': f'{type(e).__name__}: {e}', 'unavailable': isinstance(e, (Unavailable, ImportError))})
        finally:
            os._exit(status)
    os.close(write)
    code = None
    try:
        with os.fdopen(read, encoding='utf-8') as rows:
            for line in rows:
                if line.endswith('\n'):
                    yield json.loads(line)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        yield {'exit': code}
    finally:
        if code is None:  # 読むのを途中でやめた。子を残さない
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with suppress(ChildProcessError):
                os.waitpid(pid, 0)


def collect(rows: Generator[dict, None, None]) -> dict:
    """run_isolated の出力から結果を取り出す。途中で落ちていれば、そこまでの記録で status: engine_error にする。

    結果を受け取っても、子の終了を待ってから返す。例外で抜けるときも、rows を閉じて子を回収する。"""
    result = error = None
    decisions: list[dict] = []
    log: dict[int, dict] = {}
    boards: list[dict] = []
    assumptions: list[dict] = []
    with closing(rows):
        for row in rows:
            if 'result' in row:
                result = row['result']
            elif 'error' in row:
                if row['unavailable']:
                    raise Unavailable(row['error'])
                error = row['error']
            elif 'exit' in row:
                error = error or f'エンジンのプロセスが落ちました（終了コード {row["exit"]}）'
            else:
                if 'decision' in row:
                    decisions.append(row['decision'])
                if 'executed' in row:
                    decisions[row['executed']]['executed'] = True
                log |= {r['index']: r for r in row.get('log', ())}
                boards += row.get('step_boards', ())
                assumptions += row.get('assumptions', ())
    if result is not None:
        return result
    last = decisions[-1] if decisions else None
    doing = 'なし' if not last else last['text'] + ('' if last['executed'] else '（実行中）')
    return {'schema': SCHEMA, 'status': 'engine_error', 'goal_reached': False, 'final_board_match': False, 'final_board_differences': None,
            'failure': {'reason': f'{error}。最後に選んだ手: {doing}', 'response': last and last['response']},
            'step_boards': boards, 'step_boards_match': all(c['match'] for c in boards), 'assumptions': assumptions,
            'responses': [log[i] for i in sorted(log)], 'decisions': decisions, 'lua_errors': None,
            'record': None, 'record_blockers': ['手順を最後まで再現していない']}


# --- 出力 ---

def passed(result: dict) -> bool:
    return result['status'] == 'complete' and result['goal_reached'] and not result['lua_errors']


def to_text(data: dict, result: dict, cards: D.Cards) -> str:
    log = {r['index']: r for r in result['responses']}
    checks = {c['after_step']: c for c in result.get('step_boards', ())}
    marks = {'matched': '○', 'skipped': '－', 'failed': '×', 'attempted': '？', 'pending': '　'}
    lines = []
    steps = data['route']['steps']
    for step in steps:
        rows = [log[i] for i in step['responses'] if i in log]
        states = Counter(r['result'] for r in rows)
        if states['pending'] == len(rows):
            lines.append(f'　（手順 {step["index"]}〜{len(steps)} は未実行）')
            break
        mark = next(marks[k] for k in ('failed', 'attempted', 'pending', 'matched', 'skipped') if states[k])
        check = checks.get(step['index'])
        board = '' if not check else '　盤面一致' if check['match'] else '　★盤面が違う'
        lines.append(f'{mark}{step["index"]:3}. {step["title"]}（応答 {len(step["responses"])}: 照合 {states["matched"]}、省略 {states["skipped"]}{"、実行中に停止 " + str(states["attempted"]) if states["attempted"] else ""}）{board}')
        lines += [f'        {d}' for d in (check or {}).get('differences', ())]
        lines += [f'        応答 {r["index"]}: {n}' for r in rows if r['result'] != 'skipped' for n in r['notes']]
    how = Counter(d['how'] for d in result['decisions'])
    lines += ['', f'こちらのエンジンでの選択 {len(result["decisions"])} 回: 照合 {how["matched"]}、選択の終了 {how["finish"]}、'
                  f'チェーンしないを補った {how["auto_pass"]}、相手のパス {how["opponent"]}']
    failure = result['failure']
    if failure:
        lines += ['', f'★ここで止まりました: {failure["reason"]}']
        if failure.get('expected'):
            lines.append(f'  期待した操作: {failure["expected"]}')
        if failure.get('legal_actions'):
            lines += [f'  合法手（{failure["message"]}、{failure["turn"]} ターン目、プレイヤー {failure["to_play"]}）:',
                      *(f'    {i}: {a}' for i, a in enumerate(failure['legal_actions']))]
    if result['status'] == 'complete':
        lines += ['', '最終盤面: サイトと' + ('一致' if result['final_board_match'] else '★違う'),
                  *(f'  {d}' for d in result['final_board_differences'])]
        if not result['step_boards_match']:
            lines.append('  ★途中の盤面がサイトと違う操作があります（上の ★盤面が違う）')
        if result['lua_errors']:
            lines.append(f'★カードスクリプトのエラーが {result["lua_errors"]} 件ありました')
    lines += [f'  仮定: 応答 {a["index"]}: {a["text"]}' for a in result['assumptions']]
    if result['status'] == 'complete' and result['record_blockers']:
        lines.append('record は出力しません: ' + '、'.join(result['record_blockers']))
    verdict = '再現成功（目標盤面に到達）' if passed(result) else '★目標盤面に未到達' if result['status'] == 'complete' else '★再現できませんでした'
    return '\n'.join([*lines, f'結果: {verdict}', ''])


def seed_number(text: str) -> int:
    value = int(text)
    if not 0 <= value <= MAX_SEED:
        raise argparse.ArgumentTypeError(f'0〜{MAX_SEED} の整数ではありません: {text}')
    return value


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('route', help='board_sim_decode.py --json の出力ファイル。- なら標準入力')
    parser.add_argument('--json', action='store_true', help='構造化 JSON を出力する')
    parser.add_argument('--seed', type=seed_number, default=1, help='エンジンの乱数シード（既定 1）')
    args = parser.parse_args(argv)
    try:
        text = sys.stdin.read() if args.route == '-' else Path(args.route).read_text(encoding='utf-8')
        data = load_route(text)
    except (InputError, OSError, UnicodeDecodeError) as e:
        print(f'[board-sim-reproduce] エラー: {e}', file=sys.stderr)
        return 2
    try:
        root = runtime_root()
        cards = D.Cards(D.find_cdb(None))
        check_cards(data, root, cards)
        fixture, make = build_fixture(data), make_config(args.seed)
        with tempfile.TemporaryDirectory(prefix='board-sim-') as work:
            result = collect(run_isolated(lambda send: reproduce(
                data, EngineSession(data, fixture, make, root, Path(work)), cards, fixture, make, send)))
    except (Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-reproduce] エラー: {e}', file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        sys.stdout.write(to_text(data, result, cards))
    return 0 if passed(result) else 1


if __name__ == '__main__':
    raise SystemExit(main())
