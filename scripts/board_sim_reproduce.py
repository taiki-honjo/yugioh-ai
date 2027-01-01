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
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import tempfile
from typing import Any, Callable, Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_decode as D  # noqa: E402

SCHEMA = 'board-sim-reproduce/1'
DECK_NAME, OPPONENT_NAME = 'BoardSim', 'BoardSimOpponent'
OPPONENT_CARD, OPPONENT_DECK = 89631139, 40  # 相手は通常モンスター（青眼の白龍）だけで、何もしない
MAX_STEPS = 2000
STEP_TIMEOUT = 60
HAND, DECK, EXTRA, FACEDOWN = 2, 1, 64, 8
EFFECT_OFFSET, SYSTEM_LIMIT = 10010, 10000  # エンジンの effect = 説明番号の下位 4 ビット + 10010。1 万未満はシステム文字列

SPEC = re.compile(r'(o?)([hmsgrx]?)([0-9]+)([a-z]?)')
SPEC_LOCATIONS = {'': 'deck', 'h': 'hand', 'm': 'mzone', 's': 'szone', 'g': 'grave', 'r': 'removed', 'x': 'extra'}
IDLE_ACTS = {'summon': ('Summon',), 'special_summon': ('SpSummon',), 'change_position': ('Repo',), 'set_monster': ('MSet',),
             'set_spell_trap': ('Set',), 'activate': ('Activate',), 'attack': ('Attack', 'DirectAttack')}
PHASES = {'end_turn': 'End', 'to_battle_phase': 'Battle', 'to_main_phase_2': 'Main2'}
COMMAND_MESSAGES = ('select_idlecmd', 'select_battlecmd')
SELECT_MESSAGES = ('select_card', 'select_unselect_card', 'select_tribute', 'select_sum')
SELECT_PROMPTS = ('select_card', 'select_unselect', 'select_tribute', 'select_sum')
EFFECT_MESSAGES = ('select_chain', 'select_effectyn')
EFFECT_PROMPTS = ('chain', 'effect_yes_no')


class InputError(ValueError):
    """手順の JSON が壊れている、または再現できる手順を含んでいない。"""


class Unavailable(RuntimeError):
    """対戦エンジンが無い、またはカードが収録されていない。"""


class Mismatch(Exception):
    """期待する操作に合う合法手が無い。"""


# --- 入力 ---

def load_route(text: str) -> dict:
    """board-sim-decode/1 の JSON を読み、再現に使う部分の形を確かめる。"""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as e:
        raise InputError(f'JSON として読めません: {e}') from e
    if not isinstance(data, dict) or data.get('schema') != D.SCHEMA:
        raise InputError(f'{D.SCHEMA} の JSON ではありません（board_sim_decode.py --json の出力を渡してください）')
    route = data.get('route')
    status = route.get('status') if isinstance(route, dict) else None
    if status != 'complete':
        raise InputError(f'手順が最後まで復元されていません（route.status = {status!r}）')
    try:
        for cards in (data['deck']['main'], data['deck']['extra'], data['hand'], *(data['goal'][g] for g in D.GROUPS)):
            if not all(D.is_int(c['code']) and c['code'] > 0 for c in cards):
                raise InputError('デッキ・初手・目標盤面に、カード番号でない値があります')
        for i, r in enumerate(route['responses']):
            if r['index'] != i or not isinstance(r['action']['type'], str) or not isinstance(r['candidates'], dict):
                raise InputError(f'手順の {i} 番目の形が不正です')
            route['steps'][r['step'] - 1]['board']['self']
        route['initial_board']['self'], route['final_board']['self']
    except (KeyError, IndexError, TypeError) as e:
        raise InputError(f'手順の JSON に必要な項目がありません: {e!r}') from e
    if Counter(c['code'] for c in data['hand']) - Counter(c['code'] for c in data['deck']['main']):
        raise InputError('初手に、メインデッキに無いカードがあります')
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

    1 回の問い合わせにつき choose() が選択肢を一つ決める。サイトにあってこちらに無い問い合わせ（候補が一つで自動的に進んだもの）は
    skip、こちらにだけある問い合わせは「チェーンしない」「選択を終える」で答えられるときだけ補う。"""

    def __init__(self, data: dict, session: Any, cards: D.Cards, emit: Callable[[dict], None] = lambda row: None):
        self.data, self.session, self.cards, self.emit = data, session, cards, emit
        self.responses = data['route']['responses']
        self.pos = 0                                  # 次に照合する応答
        self.picks: Optional[list[dict]] = None       # 選択の途中なら、まだ選んでいないカード
        self.source: Optional[dict] = None            # picks の元の応答
        self.log: list[dict] = [{'index': r['index'], 'step': r['step'], 'prompt': r['prompt'], 'type': r['action']['type'],
                                 'result': 'pending', 'decisions': [], 'notes': []} for r in self.responses]
        self.decisions: list[dict] = []
        self.checks: list[dict] = []
        self.assumptions: list[dict] = []

    # 照合の部品 ------------------------------------------------------------------

    def same(self, a: int, b: int) -> bool:
        return self.cards.canonical(a) == self.cards.canonical(b)

    def places(self, s: dict, want: dict, options: list[dict]) -> list[tuple[dict, dict]]:
        """want と、持ち主・場所・カード番号が同じ選択肢。フィールドと X 素材は列も同じものだけ。"""
        out = []
        for a in options:
            card = option_card(s, a)
            if (card and (card['controller'], card['location'], bool(card.get('overlay')))
                    == (want['controller'], want['location'], bool(want.get('overlay')))
                    and (want['code'] == 0 or self.same(card['code'], want['code']))
                    and (want['location'] not in ('mzone', 'szone') or card['sequence'] == want['sequence'])):
                out.append((a, card))
        # 手札・墓地・山札の同名カードは列がずれ得るので、同じ列を優先するだけにする
        return sorted(out, key=lambda x: (x[1]['sequence'] != want['sequence'],
                                          x[1].get('overlay_sequence') != want.get('overlay_sequence')))

    def find_card(self, s: dict, want: dict, options: list[dict], e: dict) -> Optional[dict]:
        found = self.places(s, want, options)
        if want['code'] == 0 and found:  # 不明なカード: サイトの候補に名前が出ているカードを除いた残りから選ぶ
            known = Counter(self.cards.canonical(c['code']) for c in e['candidates'].get('cards', ()) if c['code'])
            rest = []
            for a, card in found:
                code = self.cards.canonical(card['code'])
                if known[code]:
                    known[code] -= 1
                else:
                    rest.append((a, card))
            if not rest:
                return None
            self.assume(e, f'サイトでは不明なカード（ドローしたカードなど）の代わりに {self.cards.name(rest[0][1]["code"])} を使った')
            return rest[0][0]
        return found[0][0] if found else None

    def find_effect(self, s: dict, want: dict, description: Optional[int], options: list[dict], e: dict) -> Optional[dict]:
        """want のカードの効果のうち、説明番号が同じもの。カードの候補が一つだけなら、説明番号の違いは記録して許す。"""
        found = [a for a, _ in self.places(s, want, [a for a in options if a['act'] == 'Activate'])]
        exact = [a for a in found if description is not None and self.same_effect(a, description, want['code'])]
        if exact:
            return exact[0]
        if len(found) == 1:
            if description:
                self.note(e, f'説明番号がサイト（{description}）と違うが、このカードの効果の候補が一つなので採用した（こちら: {found[0]["effect"]}）')
            return found[0]
        return None

    def same_effect(self, a: dict, description: int, code: int = 0) -> bool:
        if description < SYSTEM_LIMIT:
            return a['effect'] == description
        return a['effect'] == (description & 15) + EFFECT_OFFSET and self.same(a['code'], description >> 4)

    def note(self, e: dict, text: str) -> None:
        notes = self.log[e['index']]['notes']
        if text not in notes:
            notes.append(text)

    def assume(self, e: dict, text: str) -> None:
        self.note(e, text)
        row = {'index': e['index'], 'text': text}
        if row not in self.assumptions:
            self.assumptions.append(row)

    def match(self, s: dict, e: dict) -> Optional[dict]:
        """応答 e と同じ意味の選択肢。問い合わせの種類が違う、または合う手が無ければ None。"""
        message, options, prompt, action = s['message'], s['actions'], e['prompt'], e['action']
        kind = action['type']
        cancel = next((a for a in options if a['act'] == 'Cancel'), None)
        finish = next((a for a in options if a['finish']), None)
        if message in COMMAND_MESSAGES and prompt in ('idle', 'battle'):
            if kind in PHASES:
                return next((a for a in options if a['phase'] == PHASES[kind]), None)
            if kind not in IDLE_ACTS:
                return None
            options = [a for a in options if a['act'] in IDLE_ACTS[kind]]
            if kind == 'activate':
                return self.find_effect(s, action['card'], action['card'].get('description'), options, e)
            found = self.places(s, action['card'], options)
            # 同じカードに特殊召喚の手順が複数あるときは区別する情報が無いので、サイトの候補の中での順番で対応させる
            twins = [x['response'] for x in e['candidates']['actions'] if x['command'] == kind and all(
                x['card'][k] == action['card'][k] for k in ('code', 'controller', 'location', 'sequence'))]
            order = twins.index(e['response']) if len(twins) > 1 and e['response'] in twins else 0
            if order:
                found = [x for x in found if x[1]['sequence'] == found[0][1]['sequence']]
                self.note(e, f'同じカードの特殊召喚の手順が {len(twins)} 通りあるので、{order + 1} 番目どうしを対応させた')
            return found[order][0] if order < len(found) else None
        if message in EFFECT_MESSAGES and prompt in EFFECT_PROMPTS:
            if kind in ('pass', 'no'):
                return cancel
            return self.find_effect(s, action['card'], action.get('description', action['card'].get('description')), options, e)
        if message == 'select_yesno' and prompt == 'yes_no':
            yes = next((a for a in options if a['act'] == 'Activate' and self.same_effect(a, action['description'])), None)
            return yes and (yes if kind == 'yes' else cancel)
        if message in SELECT_MESSAGES and prompt in SELECT_PROMPTS:
            if kind in ('finish_selection', 'cancel_selection') or not action.get('cards'):
                return finish
            if kind != 'select_cards':
                return None
            return next((a for c in action['cards'] if (a := self.find_card(s, c, options, e))), None)
        if message in ('select_place', 'select_disfield') and prompt in ('place', 'disable_field'):
            if len(action['places']) != 1:
                return None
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
            # 選択肢に属性の値が出ないので、選べる属性の集まりが同じときだけ、下位ビットからの順番で対応させる
            bits = [1 << i for i in range(7) if e['candidates']['choices'] >> i & 1]
            return options[bits.index(action['value'])] if len(bits) == len(options) and action['value'] in bits else None
        if message == 'announce_card' and prompt == 'announce_card':
            return next((a for a in options if self.same(a['code'], action['value'])), None)
        return None

    def skippable(self, e: dict) -> Optional[str]:
        """こちらのエンジンが尋ねなくてもよい応答なら、その理由。"""
        kind, c = e['action']['type'], e['candidates']
        if kind == 'pass':
            return 'チェーンしない（こちらでは確認が無い）'
        if kind in ('finish_selection', 'cancel_selection'):
            return '選択の終了（こちらでは自動で終わった）'
        if kind in ('sort_default', 'sort_cards'):
            return '並べ替え（こちらのエンジンは常に既定の順）'
        if kind == 'shuffle_hand':
            return '手札のシャッフル（こちらのエンジンには無い）'
        single = {'place': lambda: len(c['places']) == len(e['action']['places']), 'position': lambda: c['choices'].bit_count() == 1,
                  'option': lambda: len(c['values']) == 1, 'announce_number': lambda: len(c['values']) == 1,
                  'counter': lambda: len(c['cards']) == 1,
                  'announce_race': lambda: c['choices'].bit_count() == 1, 'announce_attribute': lambda: c['choices'].bit_count() == 1}
        single['disable_field'] = single['place']
        for prompt in SELECT_PROMPTS:
            single[prompt] = lambda: len(c['cards']) == len(e['action'].get('cards', ()))
        if e['prompt'] in single and single[e['prompt']]():
            return '候補が一つなので自動で決まった'
        return None

    # 問い合わせへの答え ------------------------------------------------------------

    def choose(self, s: dict) -> tuple[dict, str, Optional[dict]]:
        """→ (選択肢, 決め方, 対応する応答)"""
        options = s['actions']
        expected = self.responses[self.pos] if self.pos < len(self.responses) else None
        if s['to_play'] == 1 and not (expected and expected['candidates'].get('player') == 1 and self.match(s, expected)):
            return self.opponent(s), 'opponent', None
        finish = next((a for a in options if a['finish']), None)
        selecting = s['message'] in SELECT_MESSAGES
        ongoing = s.get('multi_select', (0,))[0] > 0  # 複数枚の選択を 1 枚ずつ答えている途中
        if self.picks is not None:
            e = self.source
            if selecting:
                for card in self.picks:
                    if a := self.find_card(s, card, options, e):
                        self.picks.remove(card)
                        return a, 'matched', e
                if ongoing and self.picks:
                    raise Mismatch('複数枚の選択の途中で、次に選ぶカードが候補にありません')
            if self.picks:
                # 残り一つになった候補は、こちらのエンジンが尋ねずに選ぶ。本当に選ばれたかは操作ごとの盤面の比較で分かる
                self.note(e, '自動で選ばれたとみなした: ' + '、'.join(self.cards.name(c['code']) for c in self.picks))
            self.picks = None
            if selecting and finish and not self.continues(s, expected):
                return finish, 'finish', e
        if hit := self.look_ahead(s):
            e, a = hit
            self.skip_to(e['index'])
            self.pos += 1
            self.log[e['index']]['result'] = 'matched'
            if e['prompt'] in SELECT_PROMPTS and e['action'].get('cards') and not a['finish']:
                self.picks, self.source = list(e['action']['cards']), e
                return self.choose(s)
            return a, 'matched', e
        cancel = next((a for a in options if a['act'] == 'Cancel'), None)
        if s['message'] == 'select_chain' and cancel:
            return cancel, 'auto_pass', None
        if not expected:
            raise Mismatch('サイトの手順を使い切った後に、こちらのエンジンが選択を求めています')
        raise Mismatch('期待する操作に合う合法手がありません')

    def continues(self, s: dict, e: Optional[dict]) -> bool:
        """「選択を終える」を選べるとき、次の応答 e が同じ選択の続き（1 枚ずつ選ぶ形）か。"""
        if s['message'] != 'select_unselect_card' or not e or e['prompt'] != 'select_unselect':
            return False
        return e['action']['type'] == 'select_cards' and bool(e['candidates']['selected']) and self.match(s, e) is not None

    def look_ahead(self, s: dict) -> Optional[tuple[dict, dict]]:
        """次の応答か、省いてよい応答を飛ばした先で、この問い合わせに合うもの。"""
        hits = []
        for e in self.responses[self.pos:]:
            if a := self.match(s, e):
                if s['message'] != 'select_chain':
                    return e, a
                hits.append((e, a))
            if not self.skippable(e):
                break
        # チェーンの確認は回数がずれやすいので、発動できるカードの顔ぶれが同じ確認を優先する
        have = self.chain_cards(option_card(s, a) for a in s['actions'])
        return next((h for h in hits if h[0]['prompt'] == 'chain' and self.chain_cards(h[0]['candidates']['cards']) == have),
                    hits[0] if hits else None)

    def chain_cards(self, cards: Any) -> Counter:
        return Counter((self.cards.canonical(c['code']), c['controller'], c['location']) for c in cards if c)

    def skip_to(self, end: int) -> None:
        for e in self.responses[self.pos:end]:
            reason = self.skippable(e)
            if not reason:
                raise Mismatch('こちらのエンジンが、この操作を尋ねませんでした')
            self.log[e['index']]['result'] = 'skipped'
            self.note(e, reason)
            self.pos += 1

    @staticmethod
    def opponent(s: dict) -> dict:
        """相手は何もしない（手本の passive と同じ選び方）。"""
        for a in s['actions']:
            if a['act'] == 'Cancel' or a['finish']:
                return a
        for phase in ('End', 'Main2', 'Battle'):
            for a in s['actions']:
                if a['phase'] == phase:
                    return a
        return s['actions'][0]

    # 実行 ------------------------------------------------------------------------

    def route_done(self, s: dict) -> bool:
        """「ターンを終了」で終わらない手順を、最後まで使い切って落ち着いた状態か。"""
        if s['chain_size'] or s['message'] == 'select_chain' or (self.picks is not None and s['message'] in SELECT_MESSAGES):
            return False
        rest = self.responses[self.pos:]
        return not rest or s['message'] == 'select_idlecmd' and all(map(self.skippable, rest))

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
            self.log[e['index']]['result'] = 'failed'
        return {'reason': reason, 'response': e and e['index'], 'step': e and e['step'], 'expected': e and self.expected_text(e),
                'expected_action': e and e['action'], 'message': s['message'], 'to_play': s['to_play'], 'turn': s['turn_count'],
                'legal_actions': [describe_option(s, a, self.cards) for a in s['actions']]}

    def run(self) -> dict:
        """→ status: complete（手順を最後まで再現した） / diverged（合わない手で止まった）"""
        failure = None
        ends_turn = bool(self.responses) and self.responses[-1]['action']['type'] == 'end_turn'
        for _ in range(MAX_STEPS):
            s = self.session.snapshot()
            over = s['turn_count'] >= 2 and not s['chain_size']
            done = not ends_turn and self.route_done(s)
            try:
                if over or done:
                    if self.picks:
                        self.note(self.source, '自動で選ばれたとみなした: ' + '、'.join(self.cards.name(c['code']) for c in self.picks))
                        self.picks = None
                    left = self.pos < len(self.responses)
                    self.skip_to(len(self.responses) - ends_turn)
                    if left and ends_turn:  # 合法手が「ターン終了」だけなら、エンジンが自動で終える
                        last = self.responses[-1]
                        self.log[last['index']]['result'] = 'skipped'
                        self.note(last, 'ほかにできる行動が無く、自動でターンが終わった')
                        self.pos += 1
                    break
                self.check_step(s)
                a, how, e = self.choose(s)
            except Mismatch as exc:
                failure = self.failure(s, str(exc))
                break
            row = {'n': len(self.decisions), 'to_play': s['to_play'], 'turn': s['turn_count'], 'phase': s['phase'], 'message': s['message'],
                   'index': a['index'], 'options': len(s['actions']), 'how': how, 'response': e and e['index'],
                   'sig': sig(a), 'text': describe_option(s, a, self.cards)}
            self.decisions.append(row)
            if e:
                self.log[e['index']]['decisions'].append(row['n'])
            self.emit({'decision': row, 'log': self.log[e['index']] if e else None})
            if self.session.step(a['index']):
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
                'turn_ended': s['turn_count'] >= 2}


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
    parts += [f'{k}={a[k]}' for k in ('place', 'position', 'number') if a[k]]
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
        self.env.reset()
        signal.alarm(0)

    def snapshot(self) -> dict:
        return self.native.benchmark_snapshot()

    def step(self, index: int) -> bool:
        signal.alarm(STEP_TIMEOUT)  # エンジンが応答しなくなったら、このプロセスごと終わらせる（親が記録を残す）
        _, _, terminated, truncated, _ = self.env.step(self.np.array([index], self.np.int32))
        signal.alarm(0)
        return bool(terminated[0] or truncated[0])

    def lua_errors(self) -> int:
        return self.native.get_lua_error_count() - self.lua_errors_before


def engine_record(data: dict, result: dict, fixture: list[list[int]], make: dict) -> dict:
    """手本の record.json（scripts/verify/replay.py の hist 形式）に要る項目。"""
    return {'fixture': fixture, 'make': make, 'seed': make['seed'], 'hand': [c['code'] for c in data['hand']],
            'hist': [d['index'] for d in result['decisions']],
            'mine': [[d['index'], d['sig']] for d in result['decisions'] if d['to_play'] == 0 and d['turn'] == 1],
            'board': sorted(c['code'] for c in result['final_board']['field'])}


def reproduce(data: dict, session: Any, cards: D.Cards, fixture: list[list[int]], make: dict,
              emit: Callable[[dict], None] = lambda row: None) -> dict:
    """1 局を再現して、出力する JSON を作る。session を差し替えれば、エンジンなしでも動く。"""
    result = Reproducer(data, session, cards, emit).run()
    result['lua_errors'] = session.lua_errors()
    result['record'] = engine_record(data, result, fixture, make) if result['status'] == 'complete' and result['turn_ended'] else None
    return {'schema': SCHEMA, **result}


def run_isolated(work: Callable[[Callable[[dict], None]], dict]) -> Iterator[dict]:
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
    with os.fdopen(read, encoding='utf-8') as rows:
        for line in rows:
            if line.endswith('\n'):
                yield json.loads(line)
    yield {'exit': os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])}


def collect(rows: Iterator[dict]) -> dict:
    """run_isolated の出力から結果を取り出す。途中で落ちていれば、そこまでの記録で status: engine_error にする。"""
    decisions: list[dict] = []
    log: dict[int, dict] = {}
    error = None
    for row in rows:
        if 'result' in row:
            return row['result']
        if 'decision' in row:
            decisions.append(row['decision'])
            if row['log']:
                log[row['log']['index']] = row['log']
        elif 'error' in row:
            if row['unavailable']:
                raise Unavailable(row['error'])
            error = row['error']
        else:
            error = error or f'エンジンのプロセスが落ちました（終了コード {row["exit"]}）'
    last = decisions[-1]['text'] if decisions else 'なし'
    return {'schema': SCHEMA, 'status': 'engine_error', 'goal_reached': False, 'final_board_match': False,
            'failure': {'reason': f'{error}。最後に選んだ手: {last}', 'response': max(log, default=None)},
            'responses': [log[i] for i in sorted(log)], 'decisions': decisions, 'record': None}


# --- 出力 ---

def passed(result: dict) -> bool:
    return result['status'] == 'complete' and result['goal_reached'] and not result['lua_errors']


def to_text(data: dict, result: dict, cards: D.Cards) -> str:
    log = {r['index']: r for r in result['responses']}
    checks = {c['after_step']: c for c in result.get('step_boards', ())}
    marks = {'matched': '○', 'skipped': '－', 'failed': '×', 'pending': '　'}
    lines = []
    steps = data['route']['steps']
    for step in steps:
        rows = [log[i] for i in step['responses'] if i in log]
        states = Counter(r['result'] for r in rows)
        if states['pending'] == len(rows):
            lines.append(f'　（手順 {step["index"]}〜{len(steps)} は未実行）')
            break
        mark = next(marks[k] for k in ('failed', 'pending', 'matched', 'skipped') if states[k])
        check = checks.get(step['index'])
        board = '' if not check else '　盤面一致' if check['match'] else '　★盤面が違う'
        lines.append(f'{mark}{step["index"]:3}. {step["title"]}（応答 {len(step["responses"])}: 照合 {states["matched"]}、省略 {states["skipped"]}）{board}')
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
        lines += [f'  仮定: 応答 {a["index"]}: {a["text"]}' for a in result['assumptions']]
        if result['lua_errors']:
            lines.append(f'★カードスクリプトのエラーが {result["lua_errors"]} 件ありました')
    verdict = '再現成功（目標盤面に到達）' if passed(result) else '★目標盤面に未到達' if result['status'] == 'complete' else '★再現できませんでした'
    return '\n'.join([*lines, f'結果: {verdict}', ''])


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('route', help='board_sim_decode.py --json の出力ファイル。- なら標準入力')
    parser.add_argument('--json', action='store_true', help='構造化 JSON を出力する')
    parser.add_argument('--seed', type=int, default=1, help='エンジンの乱数シード（既定 1）')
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
