#!/usr/bin/env python3
"""盤面シミュレーターの手順（board_sim_decode.py --json の出力）を、学習用デッキ・5 枚の初手・実戦の相手デッキで打ち直し、手本にする。

  W=experiments/<フォルダ>; python3 scripts/board_sim_decode.py --json '<URL>' > $W/route.json
  python3 scripts/board_sim_to_demo.py check $W/route.json --deck SacredBeasts           # デッキとの整合と初手だけ（ホストでよい）
  WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh \\
    "$PWD/scripts/board_sim_to_demo.py" play $W/route.json --deck SacredBeasts --out $W/line.json
  WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/train_container.sh \\
    "$PWD/scripts/board_sim_to_demo.py" export "$PWD/$W/line.json" --out "$PWD/$W/demos"

play はアリーナのエンジンで手順を照合しながら打ち、両席の選択番号を残す。export は学習用のエンジンで同じ番号を打ち直し、選択肢の中身と盤面が
同じことを確かめながら観測を記録して、scripts/verify/verify.py demos（項目 2〜4）に合格したときだけ --out に置く。分けるのは、学習用の
エンジンが照合に要る情報（X素材・山札・選択の途中経過）を出さず、verify は学習用のエンジンしか認めないため。規則は docs/board-sim-to-demo.md。

終了コード: 0=成功（export は verify に合格）、1=再現できない・手本の規則に合わない・verify に不合格、2=入力・デッキ・設定の誤り、3=エンジンや資産が無い。
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sqlite3
import struct
import sys
from typing import Any, Callable, NamedTuple, Optional
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402

SCHEMA, LINE_SCHEMA = 'board-sim-to-demo/1', 'board-sim-line/1'
HAND_SIZE = 5
DEFAULT_OPPONENT = 'Artmage'  # 既存の Map40B の手本と同じ
TOKEN = 0x4000
SZONES = (1, 2, 3, 0, 4)      # セットする列の優先順。両端はＰゾーンを兼ねるので後
OBS = ('cards_', 'global_', 'actions_', 'h_actions_')
ACTION_COLS, A_MSG, POSITION_MESSAGE = 12, 3, 5  # 表示形式を選ぶ手は学習しない（loss 0）。verify.py と同じ値
VERIFY_ITEMS = ('2', '3', '4')


class Rejected(Exception):
    """手本にできない（終了コード 1）。"""

    def __init__(self, reasons: list[str]):
        super().__init__('\n'.join(reasons))
        self.reasons = reasons


# --- scripts/verify の部品 ---

def verify_dir() -> Path:
    """使う scripts/verify。verify は自分のいる作業ツリーの未追跡資産しか見ないので、別の worktree では共有資産ルートのものを使う。

    そのときは、この作業ツリーの scripts/verify と中身が同じことを確かめる。"""
    own = D.REPO / 'scripts/verify'
    probe = 'experiments/card-expansion-20261119/runtime-overlay/locale/ja/cards.cdb'
    if (D.REPO / probe).is_file():
        return own
    other = D.ASSETS / 'scripts/verify'
    if not (D.ASSETS / probe).is_file() or not other.is_dir():
        raise M.Unavailable(f'verify に使う資産がありません: {probe}')

    def contents(root: Path) -> dict:
        return {str(p.relative_to(root)): p.read_bytes() for g in ('*.py', 'policy/*.json') for p in root.glob(g)}

    if contents(own) != contents(other):
        raise M.Unavailable(f'{other} が、この作業ツリーの scripts/verify と違います。どちらの規則で検査するかが決まりません')
    return other


@functools.lru_cache(maxsize=None)
def verify_module(name: str, root: Path) -> Any:
    """verify.py などと同じ名前で登録し、同じモジュールを共有する（`scripts/verify` は import パスに入れない）。"""
    key = f'ygo_verify_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, root / f'{name}.py')
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


class Cards(D.Cards):
    """イラスト違いは、番号が離れていても名前が同じなら同じカードとして扱う（サンプルと学習用デッキで絵が違うことがある）。"""

    def canonical(self, code: int) -> int:
        alias = self.alias.get(code, 0)
        same = alias and alias in self.rows and code in self.rows and self.rows[alias][0] == self.rows[code][0]
        return alias if same else super().canonical(code)


class Rules(NamedTuple):
    """手本の方針。verify の policy と同じ一覧を使う。"""
    hand_trap: Callable[[int], bool]
    must_set: Callable[[int], bool]  # ターン終了前に伏せる罠・速攻魔法（デッキ別の例外を除く）


def load_rules(deck: str, root: Path, policy_dir: Optional[Path]) -> Rules:
    P = verify_module('policy_loader', root)
    db = P.CardDB()
    try:
        policy = P.load_policy(deck, policy_dir or P.POLICY_DIR, db)
    except P.PolicyError as e:
        raise M.InputError(f'verify の設定を使えません: {e}') from e
    kept = {c for x in policy.rule_exceptions if x['check'] == P.UNSET for c in x['codes']}
    return Rules(lambda c: db.norm(c) in policy.hand_traps, lambda c: c in db.types and db.must_set(c) and db.norm(c) not in kept)


# --- デッキと初手 ---

def read_ydk(path: Path) -> tuple[list[int], list[int]]:
    parts: dict[str, list[int]] = {'#main': [], '#extra': [], '!side': []}
    now = None
    try:
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if line in parts:
                now = parts[line]
            elif line and not line.startswith(('#', '!')):
                if now is None:
                    raise ValueError('#main より前にカードがある')
                now.append(int(line))
    except (OSError, ValueError) as e:
        raise M.InputError(f'デッキを読めません: {path}: {e}') from e
    main, extra = parts['#main'], parts['#extra']
    M.need(40 <= len(main) <= M.MAX_MAIN and len(extra) <= M.MAX_EXTRA, str(path), f'デッキの枚数が不正です（メイン {len(main)}、EX {len(extra)}）')
    return main, extra


def load_deck(text: str, folder: Path) -> tuple[str, tuple[list[int], list[int]]]:
    """デッキ名か .ydk のパス。パスなら、エンジンが名前で読むデッキ（folder の同じ名前のファイル）と中身が同じことも確かめる。"""
    path = Path(text)
    name = path.stem if path.suffix == '.ydk' else text
    M.need(re.fullmatch(r'[\w.\-]+', name), text, 'デッキ名が不正です')
    engine = folder / f'{name}.ydk'
    M.need(engine.is_file(), text, f'エンジンのデッキフォルダに {name}.ydk がありません（ENGINE_DECKS で指定します）')
    deck = read_ydk(engine)
    if path.suffix == '.ydk':
        M.need(all(Counter(a) == Counter(b) for a, b in zip(read_ydk(path), deck)), text, f'ENGINE_DECKS の {name}.ydk と中身が違います')
    return name, deck


def boards(data: dict) -> list[dict]:
    route = data['route']
    return [b['self'] for b in (route['initial_board'], *(s['board'] for s in route['steps']), route['final_board'])]


def required_cards(data: dict, cards: D.Cards) -> Counter:
    """手順に要るカードと枚数（イラスト違いはそろえる）。途中の盤面に同時にある枚数の最大。選んだだけのカードも 1 枚と数える。"""
    need: Counter = Counter()

    def add(codes: Any) -> None:
        nonlocal need
        need |= Counter(cards.canonical(c) for c in codes if c and not cards.types.get(c, 0) & TOKEN)

    for side in boards(data):
        add([*(x for c in side['field'] for x in (c['code'], *c.get('materials', ()))), *(x for g in D.GROUPS[1:] for x in side[g])])
    add(c['code'] for c in data['hand'])
    for group in D.GROUPS:
        add(c['code'] for c in data['goal'][group])
    for r in data['route']['responses']:
        action = r['action']
        for c in (*action.get('cards', ()), *([action['card']] if 'card' in action else ())):
            if c['controller'] == 0:
                add([c['code']])
    return need


def check_deck(need: Counter, deck: tuple[list[int], list[int]], name: str, cards: D.Cards) -> None:
    have = Counter(cards.canonical(c) for part in deck for c in part)
    missing = [f'{cards.name(c)}（必要 {n} 枚、デッキに {have[c]} 枚）' for c, n in need.items() if have[c] < n]
    if missing:
        raise M.InputError(f'学習用デッキ {name} に、手順で使うカードが足りません: {"、".join(missing)}')


def fill_hand(hand: list[int], main: list[int], need: Counter, chosen: list[str], rules: Rules, cards: D.Cards, rng: random.Random) -> list[int]:
    """初手を 5 枚にする残りのカード。

    既定では、手順で使うカードと同名のものを除き、手札誘発・罠・速攻魔法を先に、同名が重ならないように引く（ほかの初動札が混ざると、
    その手順が最善ではなくなりやすい）。指定したカードは、手順に要る枚数を残せるときだけ使う。"""
    size = HAND_SIZE - len(hand)
    M.need(size >= 0, '初手', f'{HAND_SIZE} 枚を超えています（{len(hand)} 枚）')
    M.need(len(chosen) <= size, '--fill', f'補えるのは {size} 枚までです（指定 {len(chosen)} 枚）')
    spare = Counter(cards.canonical(c) for c in main) - need
    pool, out = list(main), []
    for text in chosen:
        code = next((c for c in pool if text == cards.name(c) or text.isdigit() and cards.canonical(int(text)) == cards.canonical(c)), None)
        M.need(code is not None, '--fill', f'学習用デッキのメインに {text} がありません')
        M.need(spare[cards.canonical(code)] > 0, '--fill', f'{text} は手順で使うので、補完に回せる枚数が残っていません')
        spare[cards.canonical(code)] -= 1
        pool.remove(code)
        out.append(code)
    rest = [c for c in pool if cards.canonical(c) not in need]
    rng.shuffle(rest)
    seen = Counter(map(cards.canonical, out))
    ranked = []
    for c in rest:
        ranked.append((seen[cards.canonical(c)], not (rules.hand_trap(c) or rules.must_set(c)), c))
        seen[cards.canonical(c)] += 1
    out += [c for *_, c in sorted(ranked, key=lambda x: x[:2])][:size - len(out)]
    M.need(len(out) == size, '初手', '手順で使わないカードが学習用デッキに足りず、5 枚にできません')
    return out


# --- 打ち直す条件 ---

class Plan(NamedTuple):
    data: dict                 # 学習用デッキ・5 枚の初手に直した手順
    fixture: list[list[int]]
    make: dict
    filler: list[int]
    assumptions: list[dict]


def adapt(data: dict, deck: tuple[list[int], list[int]], filler: list[int], cards: D.Cards) -> tuple[dict, list[dict]]:
    """サイトの手順を、学習用デッキと補った手札に合わせる。盤面は、補ったカードが手札に残り続けるものとして書き換える。"""
    out, assumptions = json.loads(json.dumps(data)), []  # 同じ盤面を指す参照があっても、別々に直せるようにする
    actual = {cards.canonical(c): c for part in deck for c in part}
    sizes = [len(data['deck'][k]) for k in ('main', 'extra')]
    out['deck'] = {k: [{'code': c} for c in part] for k, part in zip(('main', 'extra'), deck)}
    out['hand'] = [{'code': c} for c in (*(actual[cards.canonical(c['code'])] for c in data['hand']), *filler)]
    for side in boards(out):
        side['hand'] += filler
        side['deck_count'] += len(deck[0]) - sizes[0] - len(filler)
        side['extra_count'] += len(deck[1]) - sizes[1]
    route = out['route']
    if all(r['action']['type'] != 'end_turn' for r in route['responses']):
        n, step = len(route['responses']), len(route['steps']) + 1
        route['responses'].append({'index': n, 'step': step, 'response': 7, 'prompt': 'idle', 'action': {'type': 'end_turn'},
                                   'candidates': {'player': 0, 'actions': []}})
        route['steps'].append({'index': step, 'title': 'ターン終了（補った）', 'responses': [n], 'board': copy.deepcopy(route['final_board'])})
        assumptions.append({'index': n, 'text': 'サイトの手順がターン終了の前で終わるので、ターン終了を補った'})
    return out, assumptions


def build_fixture(hand: list[int], deck: tuple[list[int], list[int]], opponent: tuple[list[int], list[int]], need: Counter, cards: D.Cards,
                  rng: random.Random) -> list[list[int]]:
    """固定初手の並び。山札はシードで混ぜ、手順で使うカードだけを下に置く（先に引いてしまわないようにするため）。"""
    def rows(player: int, hand: list[int], library: list[int], extra: list[int]) -> list[list[int]]:
        return [[code, player, player, place, i, M.FACEDOWN] for place, codes in ((M.HAND, hand), (M.DECK, library), (M.EXTRA, extra))
                for i, code in enumerate(codes)]

    library = list(deck[0])
    for code in hand:
        library.remove(code)
    rng.shuffle(library)
    library.sort(key=lambda c: cards.canonical(c) in need)
    other = list(opponent[0])
    rng.shuffle(other)
    return rows(0, hand, library, deck[1]) + rows(1, other[:HAND_SIZE], other[HAND_SIZE:], opponent[1])


def make_plan(data: dict, name: str, deck: tuple, opponent_name: str, opponent: tuple, chosen: list[str], seed: int, rules: Rules, cards: D.Cards) -> Plan:
    need = required_cards(data, cards)
    check_deck(need, deck, name, cards)
    bad = {c['code'] for r in data['route']['responses'] if r['action']['type'] == 'set_monster' and rules.hand_trap((c := r['action']['card'])['code'])}
    if bad:
        raise Rejected([f'手札誘発をモンスターとしてセットする手順です: {"、".join(map(cards.name, sorted(bad)))}'])
    rng = random.Random(seed)
    filler = fill_hand([c['code'] for c in data['hand']], deck[0], need, chosen, rules, cards, rng)
    adapted, assumptions = adapt(data, deck, filler, cards)
    fixture = build_fixture([c['code'] for c in adapted['hand']], deck, opponent, need, cards, rng)
    return Plan(adapted, fixture, {**M.make_config(seed), 'deck1': name, 'deck2': opponent_name}, filler, assumptions)


# --- 打ち直し ---

def backrow(s: dict) -> set[int]:
    """自分の魔法罠ゾーン（フィールドゾーンを除く）のうち、埋まっている列。"""
    return {c['sequence'] for c in s['cards'] if c['controller'] == 0 and D.LOCATIONS.get(c['location']) == 'szone' and c['sequence'] < 5}


class DemoReproducer(M.Reproducer):
    """手順どおりに進め、ターン終了の直前に、手札に残った罠・速攻魔法を伏せる。

    伏せたカードは手札にあるものとして盤面を比べる（手順との食い違いと区別するため）。"""

    def __init__(self, data: dict, session: Any, cards: D.Cards, emit: Callable[[dict], None], filler: list[int], rules: Rules, auto_set: bool = True):
        super().__init__(data, session, cards, emit)
        self.rules, self.auto_set = rules, auto_set
        self.filler = Counter(map(cards.canonical, filler))
        chosen = {cards.canonical(c['code']) for r in self.responses for c in (*r['action'].get('cards', ()), *([r['action']['card']] if 'card' in r['action'] else ()))}
        self.idle_filler = self.filler.keys() - chosen  # 手順に出てこない補完カード
        self.placing = False                           # 伏せるゾーンをまだ答えていない
        self.auto_sets: list[int] = []                 # 伏せたカード
        self.occupied: set[int] = set()                # 伏せ始める前に埋まっていた魔法罠ゾーン
        self.auto_zones: set[int] = set()              # 伏せたゾーン
        self.unset: list[int] = []                     # ターン終了を選んだ時点で、まだ伏せられたカード

    def places(self, s: dict, want: dict, options: list[dict]) -> list[tuple[dict, dict]]:
        found = super().places(s, want, options)
        if want['code'] or (want['controller'], want['location']) != (0, 'hand'):
            return found
        # サイトの「不明なカード」は手順の途中で引いたカードなので、補完したカードは当てない。同名なら、先に手札にあった方を補完とみなす
        left, skip = Counter(self.filler), []
        for _, card in sorted(found, key=lambda x: x[1]['sequence']):
            code = self.cards.canonical(card['code'])
            if left[code]:
                left[code] -= 1
                skip.append(card['sequence'])
        return [x for x in found if x[1]['sequence'] not in skip]

    def faces(self, cards: Any) -> Counter:
        """候補の顔ぶれの比較では、サイトには無い補完カードを除く。"""
        return super().faces(c for c in cards if c and not (c['controller'] == 0 and c['location'] == 'hand' and self.cards.canonical(c['code']) in self.idle_filler))

    def match(self, s: dict, e: dict) -> Optional[dict]:
        """手札や伏せカードが増えると、同じ誘発効果の確認が「はい・いいえ」ではなくチェーンの選択で来る（その逆もある）。"""
        action, listed = e['action'], e['candidates']
        crossed = {'effect_yes_no': 'select_chain', 'chain': 'select_effectyn'}.get(e['prompt']) == s['message']
        if not crossed or action['type'] == 'pass' or listed['player'] != s['to_play']:
            return super().match(s, e)
        self.remarks = []
        description = action.get('description', action['card'].get('description'))
        hit = self.find_effect(s, action['card'], description, s['actions'], listed.get('cards') or [action['card']], e)
        if hit and action['type'] == 'no':
            return next((a for a in s['actions'] if a['act'] == 'Cancel'), None)
        return hit

    def look_ahead(self, s: dict) -> Optional[tuple[dict, dict, list]]:
        """次に発動する効果がもう候補にあり、飛ばす「チェーンしない」ではサイトの候補に無かったなら、いまがその発動の問い合わせ。"""
        if s['message'] == 'select_chain':
            passed: list[dict] = []
            for e in self.responses[self.pos:]:
                if e['action']['type'] in ('activate', 'yes', 'no') and e['prompt'] in ('chain', 'effect_yes_no') and (a := self.match(s, e)):
                    card = e['action']['card']
                    if not any(self.same_place(c, card) and self.same(c['code'], card['code']) for c in passed):
                        return e, a, self.remarks
                if not self.skippable(e):
                    break
                passed += e['candidates'].get('cards', ())
        return super().look_ahead(s)

    def skippable(self, e: dict) -> Optional[str]:
        if e['prompt'] == 'place' and [p['location'] for p in e['action']['places']] == ['szone'] and self.auto_zones:
            if set(range(5)) - self.occupied - self.auto_zones == {e['action']['places'][0]['sequence']}:
                return '伏せたカードで、空いている魔法罠ゾーンが一つになったので自動で決まった'
        return super().skippable(e)

    def choose(self, s: dict) -> tuple[dict, str, Optional[dict]]:
        if s['to_play'] == 0 and self.placing and s['message'] == 'select_place':
            self.placing = False
            at = {a['place']: a for a in s['actions']}
            later = {p['sequence'] for e in self.responses[self.pos:] for p in e['action'].get('places', ()) if p['location'] == 'szone'}  # 手順が後で使う列
            zone = next((z for z in sorted(SZONES, key=lambda z: z in later) if 8 + z in at), None)
            if zone is None:
                raise M.Mismatch('伏せるカードを置く魔法罠ゾーンが候補にありません')
            self.auto_zones.add(zone)
            return at[8 + zone], 'auto_set', None
        if s['to_play'] == 0 and s['message'] == 'select_idlecmd' and not self.picks:
            self.placing, self.why = False, {}
            self.close_selection()
            hit = self.look_ahead(s)
            if hit and hit[1]['phase'] == 'End':
                offered = [(a, card['code']) for a in s['actions'] if a['act'] == 'Set' and (card := M.option_card(s, a)) and self.rules.must_set(card['code'])]
                if offered and self.auto_set:
                    if not self.auto_sets:
                        self.occupied = backrow(s)
                    self.placing = True
                    self.auto_sets.append(offered[0][1])
                    return offered[0][0], 'auto_set', None
                self.unset += [c for _, c in offered]
        try:
            return super().choose(s)
        except M.Mismatch:
            cancel = next((a for a in s['actions'] if a['act'] == 'Cancel'), None)
            if s['to_play'] or s['message'] not in ('select_effectyn', 'select_yesno') or not cancel or self.pos >= len(self.responses):
                raise
            name = self.cards.name(next(a['code'] for a in s['actions'] if a['act'] == 'Activate'))
            self.assumptions.append({'index': self.pos, 'text': f'サイトに無い任意の効果の確認（{name}）に「いいえ」と答えた（手札やデッキの違いで使えるようになった効果）'})
            return cancel, 'auto_no', None

    def result(self, s: dict, failure: Optional[dict]) -> dict:
        left, moved, shown = Counter(self.auto_sets), [], []
        for c in s['cards']:
            if (c['controller'] == 0 and D.LOCATIONS.get(c['location']) == 'szone' and c['sequence'] < 5 and c['sequence'] not in self.occupied
                    and c['position'] & 10 and left[c['code']]):
                left[c['code']] -= 1
                moved.append({'code': c['code'], 'zone': D.zone_index('szone', c['sequence'])})
                c = {**c, 'location': M.HAND}
            shown.append(c)
        out = super().result({**s, 'cards': shown}, failure)
        hand = [c['code'] for c in s['cards'] if c['controller'] == 0 and c['location'] == M.HAND and self.rules.must_set(c['code'])]
        return {**out, 'final_board': M.read_board(s), 'auto_sets': moved, 'auto_sets_lost': list(left.elements()), 'unset': self.unset,
                'left_in_hand': {'cards': hand, 'free_zones': 5 - len(backrow(s))}}


class Recorder:
    """自分の 1 ターン目の選択ごとに、選ぶ直前の観測を残す。session は observe() も持つ。"""

    def __init__(self, session: Any, arr: type):
        self.session, self.Arr = session, arr
        self.now: dict = {}
        self.rows: list[dict] = []

    def snapshot(self) -> dict:
        self.now = self.session.snapshot()
        return self.now

    def step(self, index: int) -> bool:
        if self.now['to_play'] == 0 and self.now['turn_count'] == 1:
            row = self.session.observe()
            self.rows.append({**row, 'labels': index, 'message': row['actions_'].data[index * ACTION_COLS + A_MSG], 'turn': 1})
        return self.session.step(index)

    def arrays(self) -> dict:
        """observations.npz の配列（既存の手本と同じ名前・型）。"""
        n, first = len(self.rows), self.rows[0]
        out = {k: self.Arr(first[k].descr, (n, *first[k].shape), b''.join(r[k].data for r in self.rows)) for k in OBS}
        out['chain'] = self.Arr('<i4', (n, len(first['chain'])), b''.join(struct.pack(f'<{len(first["chain"])}i', *r['chain']) for r in self.rows))
        for k in ('labels', 'message', 'turn'):
            out[k] = self.Arr('<i4', (n,), struct.pack(f'<{n}i', *(r[k] for r in self.rows)))
        out['loss'] = self.Arr('<f4', (n,), struct.pack(f'<{n}f', *(r['message'] != POSITION_MESSAGE for r in self.rows)))
        return out


def save_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, a in arrays.items():
            header = repr({'descr': a.descr, 'fortran_order': False, 'shape': a.shape})
            header += ' ' * (-(len(header) + 11) % 64) + '\n'
            z.writestr(zipfile.ZipInfo(f'{name}.npy', (1980, 1, 1, 0, 0, 0)), b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header.encode('latin1') + a.data,
                       zipfile.ZIP_DEFLATED)


def rejections(result: dict, rules: Rules, cards: D.Cards) -> list[str]:
    """手本にできない理由。docs/board-sim-reproduce.md の受け入れ条件と、AGENTS.md の手本の方針。"""
    out = list(result['record_blockers'])
    if result['failure']:
        out.append(f'止まった理由: {result["failure"]["reason"]}')
    if result['status'] != 'complete':
        return out
    names = lambda codes: '、'.join(map(cards.name, codes))  # noqa: E731
    if not result['final_board_match']:
        out.append(f'最終盤面がサイトと違う: {" / ".join(result["final_board_differences"])}')
    out += [f'手順 {c["after_step"]} の後の盤面がサイトと違う: {" / ".join(c["differences"])}' for c in result['step_boards'] if not c['match']]
    if traps := [d['sig'][1] for d in result['decisions'] if d['to_play'] == 0 and d['sig'][0] == 'MSet' and rules.hand_trap(d['sig'][1])]:
        out.append(f'手札誘発をモンスターとしてセットした: {names(traps)}')
    if result['unset']:
        out.append(f'ターン終了の時点で、セットできる罠・速攻魔法が残っている: {names(result["unset"])}')
    if result['auto_sets_lost']:
        out.append(f'自動で伏せたカードが、伏せた場所に残っていない: {names(result["auto_sets_lost"])}')
    return out


def play(plan: Plan, session: Any, cards: D.Cards, rules: Rules, auto_set: bool = True, emit: Callable[[dict], None] = lambda row: None) -> dict:
    """1 局を打つ。手本にできるときだけ record が入る。session を差し替えれば、エンジンなしでも動く。"""
    result = DemoReproducer(plan.data, session, cards, emit, plan.filler, rules, auto_set).run()
    result['lua_errors'] = session.lua_errors()
    result['assumptions'] = plan.assumptions + result['assumptions']
    result['record_blockers'] = M.record_blockers(result)
    result['rejections'] = rejections(result, rules, cards)
    result['record'] = None if result['rejections'] else M.engine_record(plan.data, result, plan.fixture, plan.make)
    return {'schema': SCHEMA, **result}


def make_line(case: str, plan: Plan, result: dict, source: dict) -> dict:
    """play の出力（export の入力）。観測のほかに record.json に要るものすべて。"""
    acts = Counter(d['sig'][0] for d in result['decisions'] if d['to_play'] == 0)
    return {'schema': LINE_SCHEMA, 'case_id': case, **result['record'], 'field': result['final_board'], 'opponent': plan.make['deck2'], 'opponent_steps': [],
            'filler': plan.filler, 'auto_sets': result['auto_sets'], 'left_in_hand': result['left_in_hand'], 'assumptions': result['assumptions'],
            'summons': acts['Summon'], 'sets': acts['Set'] + acts['MSet'], 'note': 'summons・sets は記録のみで、合否に使わない', 'board_sim': source}


# --- 書き出し ---

def record_line(line: dict, session: Any, arr: type) -> dict:
    """play の選択番号を別の対局で打ち直し、観測を記録する。中身か盤面が少しでも違えば Rejected。→ observations.npz の配列"""
    recorder, mine = Recorder(session, arr), iter(line['mine'])
    where = lambda n: f'{line["case_id"]}: {n} 手目（0 始まり、両席の通し番号）'  # noqa: E731
    for n, index in enumerate(line['hist']):
        s = recorder.snapshot()
        if index >= len(s['actions']):
            raise Rejected([f'{where(n)}: 選択肢 {index} が学習用のエンジンに無い（{s["message"]}、{len(s["actions"])} 個）'])
        if s['to_play'] == 0 and s['turn_count'] == 1 and (want := next(mine, None)) != [index, M.sig(s['actions'][index])]:
            raise Rejected([f'{where(n)}: 選択肢の中身が、学習用のエンジンでは違う（{want} / {[index, M.sig(s["actions"][index])]}）'])
        if recorder.step(index):
            raise Rejected([f'{where(n)}: 対局が途中で終わった'])
    s = recorder.snapshot()
    if s['turn_count'] != 2 or s['chain_size'] or next(mine, None) is not None:
        raise Rejected([f'{line["case_id"]}: 学習用のエンジンでは、1 ターン目が同じところで終わらない（{s["turn_count"]} ターン目）'])

    def shape(b: dict) -> tuple:  # X素材と山札の枚数は、学習用のエンジンの一覧に出ない
        return sorted((c['code'], c['zone'], c['position']) for c in b['field']), *(sorted(b[g]) for g in D.GROUPS[1:])

    if shape(M.read_board({'cards': [{'overlay': [], **c} for c in s['cards']], 'deck_codes': [[], []]})) != shape(line['field']):
        raise Rejected([f'{line["case_id"]}: 最終盤面が、学習用のエンジンでは違う'])
    if n := session.lua_errors():
        raise Rejected([f'{line["case_id"]}: 学習用のエンジンで、カードスクリプトのエラーが {n} 件ある'])
    return recorder.arrays()


def write_demo(root: Path, line: dict, arrays: dict) -> dict:
    """手本 1 本（train/<case>/）。→ 索引の行"""
    message = arrays['message'].values()
    row = {'case_id': line['case_id'], 'ok': True, 'kind': 'board_sim', 'route': f'board-sim-{line["board_sim"]["route_sha256"][:8]}', 'eval_family': 'board_sim',
           'seed': line['make']['seed'], 'decisions': len(message), 'loss_steps': sum(m != POSITION_MESSAGE for m in message),
           'turn1_decisions': len(message), 'target_ok': True}
    folder = root / 'train' / line['case_id']
    folder.mkdir(parents=True)
    save_npz(folder / 'observations.npz', arrays)
    (folder / 'record.json').write_text(json.dumps({**row, **{k: v for k, v in line.items() if k != 'schema'}}, ensure_ascii=False) + '\n', encoding='utf-8')
    return row


def write_index(root: Path, rows: list[dict]) -> None:
    (root / 'train-index.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def verified(root: Path, deck: str, V: Any, policy_dir: Optional[Path] = None) -> dict:
    """verify.py demos の項目 2〜4。1 つでも合格でなければ Rejected。→ 検査結果の要約"""
    out = root / 'verify-demos.json'
    with contextlib.redirect_stdout(sys.stderr):
        code = V.main(['demos', str(root), '--deck', deck, '--out', str(out)], **({'policy_dir': policy_dir} if policy_dir else {}))
    checks = json.loads(out.read_text(encoding='utf-8'))['checks'] if out.is_file() else {}
    status = {k: checks.get(k, {}).get('status', 'not_run') for k in VERIFY_ITEMS}
    if code or set(status.values()) != {'pass'}:
        detail = [x.get('detail') or x.get('error') or x['kind'] for k in VERIFY_ITEMS for g in ('violations', 'uncheckable') for x in checks.get(k, {}).get(g, ())]
        raise Rejected([f'verify に不合格（終了コード {code}、項目 {status}）', *detail])
    return {'exit_code': code, 'items': status, 'counts': {k: checks[k]['counts'] for k in VERIFY_ITEMS}}


@contextlib.contextmanager
def staged(out: Path):
    """隣の一時フォルダに作り、最後まで成功したときだけ out へ移す。途中の手本を out に残さない。"""
    tmp = out.with_name(f'.{out.name}.tmp-{os.getpid()}')
    tmp.mkdir()
    try:
        yield tmp
        M.need(not out.exists(), str(out), '出力先が途中で作られました')
        os.rename(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- 本物のエンジン（コンテナの中） ---

class PlaySession(M.EngineSession):
    """アリーナのエンジン（probe_container.sh）。デッキは、手本に残すのと同じ名前で ENGINE_DECKS から読む。"""

    def __init__(self, fixture: list, make: dict, decks: Path, root: Path):
        agent = root / M.RUNTIME
        os.chdir(agent / 'scripts')  # カードスクリプトを ./script/ から読む
        sys.path[:0] = [str(agent / 'ygoenv')]
        import numpy as np
        import ygoenv
        from ygoenv.ygopro import ygopro_ygoenv as native
        self.np, self.native = np, native
        native.init_module(f'{(agent / "assets/locale/en/cards.cdb").as_uri()}?immutable=1', str(root / M.VOCABULARY),
                           {n: str(decks / f'{n}.ydk') for n in {make['deck1'], make['deck2']}})
        self.lua_errors_before = native.get_lua_error_count()
        native.set_benchmark_fixture(fixture)
        self.env = ygoenv.make('YGOPro-v1', **make)
        signal.alarm(M.STEP_TIMEOUT)
        self.obs, _ = self.env.reset()
        signal.alarm(0)


class TrainSession:
    """学習用のエンジン（train_container.sh）。verify の再生（scripts/verify/replay.py の Session）と同じ環境の 1 局。"""

    def __init__(self, engine: Any, arr: type, fixture: list, make: dict):
        self.Arr = arr
        signal.alarm(M.STEP_TIMEOUT)
        self.inner = engine.open(fixture, make)
        signal.alarm(0)
        self.snapshot, self.lua_errors, self.close = self.inner.snapshot, self.inner.lua_errors, self.inner.close

    def observe(self) -> dict:
        row = self.inner.row()
        arrays = {k: self.inner.np.asarray(self.inner.obs[k])[0] for k in OBS}
        return {**{k: self.Arr(a.dtype.str, a.shape, row[k]) for k, a in arrays.items()}, 'chain': row['chain']}

    def step(self, index: int) -> bool:
        signal.alarm(M.STEP_TIMEOUT)
        ended = self.inner.step(index)
        signal.alarm(0)
        return ended


# --- 入口 ---

def report(plan: Plan, result: Optional[dict], reasons: list[str], cards: D.Cards) -> dict:
    """check・play の要約。"""
    names = lambda codes: [cards.name(c) for c in codes]  # noqa: E731
    out: dict[str, Any] = {'schema': SCHEMA, 'status': 'rejected' if reasons else 'checked' if result is None else 'played', 'reasons': reasons,
                           'deck': plan.make['deck1'], 'opponent': plan.make['deck2'], 'seed': plan.make['seed'],
                           'hand': names(c['code'] for c in plan.data['hand']), 'filler': names(plan.filler), 'assumptions': plan.assumptions}
    if result:
        out |= {'assumptions': result['assumptions'], 'failure': result['failure'], 'decisions': len(result['decisions']),
                'how': dict(Counter(d['how'] for d in result['decisions'])),
                'auto_sets': [{'name': cards.name(c['code']), 'zone': D.ZONES[c['zone']]} for c in result.get('auto_sets', ())],
                'left_in_hand': (left := result.get('left_in_hand')) and {**left, 'cards': names(left['cards'])}}
    return out


def to_text(r: dict) -> str:
    lines = []
    if 'deck' in r:
        lines += [f'{r["deck"]}（相手 {r["opponent"]}、シード {r["seed"]}）', f'初手: {"、".join(r["hand"])}（補完: {"、".join(r["filler"]) or "なし"}）']
    if 'how' in r:
        lines.append(f'選択 {r["decisions"]} 回: {r["how"]}')
        lines.append('ターン終了前に伏せたカード: ' + ('、'.join(f'{c["name"]}（{c["zone"]}）' for c in r['auto_sets']) or 'なし'))
        if (left := r['left_in_hand']) and left['cards']:
            lines.append(f'注意: 手札に残った罠・速攻魔法: {"、".join(left["cards"])}（魔法罠ゾーンの空き {left["free_zones"]}）')
    lines += [f'仮定: 応答 {a["index"]}: {a["text"]}' for a in r.get('assumptions', ())]
    if (f := r.get('failure')) and f.get('expected'):
        lines.append(f'期待した操作: {f["expected"]}')
        lines += [f'  合法手: {a}' for a in f.get('legal_actions') or ()]
    if r.get('verify'):
        lines.append(f'verify: 合格 {r["verify"]["counts"]}')
    lines += [f'★{x}' for x in r['reasons']]
    return '\n'.join([*lines, {'checked': '条件を満たしています（エンジンでは未確認）', 'played': f'打ち直しに成功: {r.get("out")}（次は export）',
                               'written': f'手本を書き出しました: {r.get("out")}', 'rejected': '★手本にしませんでした'}[r['status']], ''])


def output_path(out: Path) -> Path:
    M.need(not out.exists() and out.resolve().parent.is_dir(), str(out), '既にあるか、親フォルダがありません')
    return out.resolve()


def run_play(args: argparse.Namespace, policy_dir: Optional[Path]) -> dict:
    """check と play。"""
    out = output_path(args.out) if args.mode == 'play' else None
    M.need(args.case_id is None or re.fullmatch(r'\w[\w.\-]*', args.case_id), '--case-id', '英数字と _ . - で書いてください')
    text = sys.stdin.read() if args.route == '-' else Path(args.route).read_text(encoding='utf-8')
    data = M.load_route(text)
    root = verify_dir()
    G = verify_module('gate', root)
    # ホストでは、コンテナが載せるデッキフォルダの場所に別の（古い）デッキがあるので、ENGINE_DECKS か、その既定を見る
    folder = G.MOUNTED_DECKS if out else Path(os.environ.get('ENGINE_DECKS') or G.ENGINE_DECKS)
    name, deck = load_deck(args.deck, folder)
    opponent_name, opponent = load_deck(args.opponent, folder)
    cards = Cards(D.find_cdb(None))
    rules = load_rules(name, root, policy_dir)
    plan = make_plan(data, name, deck, opponent_name, opponent, args.fill, args.seed, rules, cards)
    if not out:
        return report(plan, None, [], cards)
    runtime = M.runtime_root()
    result = M.collect(M.run_isolated(lambda send: play(plan, PlaySession(plan.fixture, plan.make, folder, runtime), cards, rules, not args.no_auto_set, send)))
    if result['status'] == 'engine_error':
        result['rejections'] = [result['failure']['reason']]
    if result['rejections']:
        return report(plan, result, result['rejections'], cards)
    sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
    source = {'route_sha256': sha, 'engine_version': data.get('engine_version'), 'goal': data['goal'], 'hand': data['hand'], 'tool': 'scripts/board_sim_to_demo.py'}
    line = make_line(args.case_id or f'board-sim-{sha[:8]}-{args.seed}', plan, result, source)
    with open(out, 'x', encoding='utf-8') as f:
        f.write(json.dumps(line, ensure_ascii=False) + '\n')
    return {**report(plan, result, [], cards), 'case_id': line['case_id'], 'out': str(args.out)}


def load_lines(paths: list[Path], folder: Path) -> list[dict]:
    """play の出力。デッキの中身が、いまの ENGINE_DECKS と同じことも確かめる。"""
    lines = []
    for path in paths:
        try:
            line = json.loads(path.read_text(encoding='utf-8'))
        except ValueError as e:
            raise M.InputError(f'{path}: JSON として読めません: {e}') from e
        M.need(isinstance(line, dict) and line.get('schema') == LINE_SCHEMA, str(path), 'play の出力ではありません')
        for player, key in enumerate(('deck1', 'deck2')):
            _, deck = load_deck(line['make'][key], folder)
            M.need(Counter(r[0] for r in line['fixture'] if r[1] == player) == Counter(c for part in deck for c in part), str(path),
                   f'ENGINE_DECKS の {line["make"][key]}.ydk が、play のときと違います')
        lines.append(line)
    M.need(len({x['make']['deck1'] for x in lines}) == 1, 'export', '学習用デッキが違う手順は、別の手本フォルダにしてください')
    M.need(len({x['case_id'] for x in lines}) == len(lines), 'export', '手本の名前（--case-id）が重複しています')
    return lines


def export(lines: list[dict], out: Path, root: Path, policy_dir: Optional[Path] = None) -> dict:
    """観測の記録 → 書き出し → verify。すべて通れば out に置く。"""
    V = verify_module('verify', root)
    with staged(out) as tmp:
        def work(send: Callable[[dict], None]) -> dict:  # エンジンは落ちることがあるので、子プロセスで動かす
            arr, rows = verify_module('npz', root).Arr, []
            try:
                engine = verify_module('replay', root).Engine(root.parents[1] / V.ELF_CODE)
            except (ImportError, KeyError, AssertionError, OSError, RuntimeError, SystemExit) as e:
                raise M.Unavailable(f'学習用のエンジンを読み込めません（train_container.sh で動かしてください）: {e!r}') from e
            for line in lines:
                session = TrainSession(engine, arr, line['fixture'], line['make'])
                try:
                    rows.append(write_demo(tmp, line, record_line(line, session, arr)))
                except Rejected as e:
                    return {'status': 'rejected', 'reasons': e.reasons}
                finally:
                    session.close()
            write_index(tmp, rows)
            return {'status': 'recorded'}

        result = M.collect(M.run_isolated(work))
        if result['status'] != 'recorded':
            raise Rejected(result['reasons'] if 'reasons' in result else [result['failure']['reason']])
        return verified(tmp, lines[0]['make']['deck1'], V, policy_dir)


def main(argv: Optional[list[str]] = None, *, policy_dir: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode, text in (('check', 'デッキとの整合と、補う初手だけを調べる（エンジン不要）'), ('play', '照合しながら打ち直す（probe_container.sh）')):
        p = sub.add_parser(mode, help=text)
        p.add_argument('route', help='board_sim_decode.py --json の出力ファイル。- なら標準入力')
        p.add_argument('--deck', required=True, help='学習用デッキの名前か .ydk（ENGINE_DECKS にある名前。verify の policy も同じ名前）')
        p.add_argument('--opponent', default=DEFAULT_OPPONENT, help=f'相手デッキの名前か .ydk（既定 {DEFAULT_OPPONENT}）。相手は何もしない')
        p.add_argument('--fill', action='append', default=[], metavar='カード', help='初手に補うカードの名前か番号。足りない分は自動で選ぶ（何度でも指定できる）')
        p.add_argument('--seed', type=M.seed_number, default=1, help='補完・山札・相手の手札・エンジンの乱数シード（既定 1）')
        p.add_argument('--case-id', help='手本の名前（既定 board-sim-<手順の sha256 の先頭>-<シード>）')
        if mode == 'play':
            p.add_argument('--out', type=Path, required=True, help='打ち直した手順の JSON（export の入力。新しく作る）')
            p.add_argument('--no-auto-set', action='store_true', help='ターン終了前に罠・速攻魔法を自動で伏せない（伏せ残しがあれば手本にしない）')
    p = sub.add_parser('export', help='観測を記録して手本フォルダを書き、verify にかける（train_container.sh）')
    p.add_argument('lines', nargs='+', type=Path, help='play の出力')
    p.add_argument('--out', type=Path, required=True, help='手本フォルダ（新しく作る）')
    for p in sub.choices.values():
        p.add_argument('--json', action='store_true', help='結果を JSON で出す')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'export':
            out, root = output_path(args.out), verify_dir()
            lines = load_lines(args.lines, verify_module('gate', root).MOUNTED_DECKS)
            row = {'schema': SCHEMA, 'status': 'written', 'reasons': [], 'cases': [x['case_id'] for x in lines],
                   'verify': export(lines, out, root, policy_dir), 'out': str(args.out)}
        else:
            row = run_play(args, policy_dir)
    except Rejected as e:
        row = {'schema': SCHEMA, 'status': 'rejected', 'reasons': e.reasons}
    except (M.InputError, UnicodeDecodeError) as e:
        print(f'[board-sim-to-demo] エラー: {e}', file=sys.stderr)
        return 2
    except (M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-to-demo] エラー: {e}', file=sys.stderr)
        return 3
    sys.stdout.write(json.dumps(row, ensure_ascii=False, indent=1) + '\n' if args.json else to_text(row))
    return 1 if row['status'] == 'rejected' else 0


if __name__ == '__main__':
    raise SystemExit(main())
