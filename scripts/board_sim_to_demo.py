#!/usr/bin/env python3
"""盤面シミュレーターの手順（board_sim_decode.py --json の出力）を、学習用デッキ・5 枚の初手・実戦の相手デッキで打ち直し、手本にする。

  W=experiments/<フォルダ>; python3 scripts/board_sim_decode.py --json '<URL>' > $W/route.json
  python3 scripts/board_sim_to_demo.py check $W/route.json --deck SacredBeasts           # デッキとの整合と初手だけ（ホストでよい）
  WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/probe_container.sh \\
    "$PWD/scripts/board_sim_to_demo.py" play $W/route.json --deck SacredBeasts --out $W/line.json
  WORK=$W PREFIX=bsim CPUS=2 MEM=3500M scripts/docker/train_container.sh \\
    "$PWD/scripts/board_sim_to_demo.py" export "$PWD/$W/line.json" --out "$PWD/$W/demos"

play はアリーナのエンジンで手順を照合しながら打ち、両席の選択番号を残す。export は学習用のエンジンで同じ番号を打ち直し、選択肢の中身と盤面が
同じことを両席とも確かめながら観測を記録して、scripts/verify/verify.py demos（項目 2〜4）に合格したときだけ --out に置く。分けるのは、学習用の
エンジンが照合に要る情報（X素材・山札・選択の途中経過）を出さず、verify は学習用のエンジンしか認めないため。規則は docs/board-sim-to-demo.md。

終了コード: 0=成功（export は verify に合格）、1=再現できない・手本の規則に合わない・verify に不合格、2=入力・デッキ・設定の誤り、3=エンジンや資産が無い。
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
import ctypes
import errno
import functools
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import signal
import sqlite3
import stat
import struct
import sys
from typing import Any, Callable, NamedTuple, Optional
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402

SCHEMA, LINE_SCHEMA = 'board-sim-to-demo/1', 'board-sim-line/2'
HAND_SIZE = 5
# 既定の相手（AGENTS.md の学習相手）: アリーナの全デッキから SkyStriker を除き、三幻魔を含める。1 局の相手はシードで順に選ぶ
OPPONENTS = ('Artmage', 'BrandedDracotail', 'ClownTroupe', 'ElfnotesKewlTune', 'LightDarkDarkMagician', 'Map40B', 'SacredBeasts')
EXCLUDED_OPPONENT = 'SkyStriker'
TOKEN = 0x4000
EXTRA_TYPES = 0x40 | 0x2000 | 0x800000 | 0x4000000  # 融合・シンクロ・エクシーズ・リンク
MAX_COPIES = 3
CARD_NUMBER = re.compile(r'[0-9]{1,10}')
CASE_ID = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.\-]{0,99}')  # フォルダ名にもなる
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

def read_ydk(path: Path, cards: D.Cards) -> tuple[list[int], list[int]]:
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
                if not CARD_NUMBER.fullmatch(line) or not 0 < int(line) <= M.U32:
                    raise ValueError(f'カード番号ではない行がある: {line!r:.80}')
                now.append(int(line))
    except (OSError, ValueError) as e:
        raise M.InputError(f'デッキを読めません: {path}: {e}') from e
    main, extra = parts['#main'], parts['#extra']
    M.need(40 <= len(main) <= M.MAX_MAIN and len(extra) <= M.MAX_EXTRA, str(path), f'デッキの枚数が不正です（メイン {len(main)}、EX {len(extra)}）')
    check_legal(main, extra, str(path), cards)
    return main, extra


def check_legal(main: list[int], extra: list[int], where: str, cards: D.Cards) -> None:
    """同名カードの枚数と、メイン・EX の所属（種類の分かるカードだけ）。"""
    for part, label, wrong in ((main, 'メインデッキ', lambda kind: kind & (EXTRA_TYPES | TOKEN)), (extra, 'EXデッキ', lambda kind: not kind & EXTRA_TYPES)):
        bad = sorted({c for c in part if c in cards.types and wrong(cards.types[c])})
        M.need(not bad, where, f'{label}に入れられないカードがあります: {"、".join(map(cards.name, bad))}')
    copies = Counter(cards.alias.get(c) or c for c in (*main, *extra))  # ルール上同じ名前のカードも合わせて数える
    many = [f'{cards.name(c)}（{n} 枚）' for c, n in copies.items() if n > MAX_COPIES]
    M.need(not many, where, f'同名カードが {MAX_COPIES} 枚を超えています: {"、".join(many)}')


def load_deck(text: str, folder: Path, cards: D.Cards) -> tuple[str, tuple[list[int], list[int]]]:
    """デッキ名か .ydk のパス。パスなら、エンジンが名前で読むデッキ（folder の同じ名前のファイル）と中身が同じことも確かめる。"""
    path = Path(text)
    name = path.stem if path.suffix == '.ydk' else text
    M.need(re.fullmatch(r'[\w.\-]+', name), text, 'デッキ名が不正です')
    engine = folder / f'{name}.ydk'
    M.need(engine.is_file(), text, f'エンジンのデッキフォルダに {name}.ydk がありません（ENGINE_DECKS で指定します）')
    deck = read_ydk(engine, cards)
    if path.suffix == '.ydk':
        M.need(all(Counter(a) == Counter(b) for a, b in zip(read_ydk(path, cards), deck)), text, f'ENGINE_DECKS の {name}.ydk と中身が違います')
    return name, deck


def check_opponent(name: str, where: str) -> None:
    M.need(name.casefold() != EXCLUDED_OPPONENT.casefold(), where, f'{EXCLUDED_OPPONENT} は学習相手から除いています（AGENTS.md）。既定の相手: {"、".join(OPPONENTS)}')


def boards(data: dict) -> list[dict]:
    route = data['route']
    return [b['self'] for b in (route['initial_board'], *(s['board'] for s in route['steps']), route['final_board'])]


def required_cards(data: dict, cards: D.Cards) -> Counter:
    """手順に要るカードと枚数（イラスト違いはそろえる）。同時にある枚数の最大を、次の 3 つから求める。

    途中と最後の盤面。1 回の選択で一緒に選んだカード。その操作の前の盤面に、デッキ・EXデッキから選んだカードを足したもの（同じ操作の中で
    先に選んだカードはデッキに戻ったかもしれないので引き、サイトのデッキの枚数を超えては数えない）。"""
    def real(codes: Any) -> Counter:
        return Counter(cards.canonical(c) for c in codes if c and not cards.types.get(c, 0) & TOKEN)

    def shown(side: dict) -> Counter:
        return real([*(x for c in side['field'] for x in (c['code'], *c.get('materials', ()))), *(x for g in D.GROUPS[1:] for x in side[g])])

    def hidden(c: dict) -> bool:
        return c['location'] in ('deck', 'extra') and not c.get('overlay')

    need = real(c['code'] for c in data['hand']) | real(c['code'] for g in D.GROUPS for c in data['goal'][g])
    sides = boards(data)
    for side in sides:
        need |= shown(side)
    stock = real(c['code'] for part in ('main', 'extra') for c in data['deck'][part])
    step, moved = 0, Counter()
    for r in data['route']['responses']:
        if r['step'] != step:
            step, moved = r['step'], Counter()
        action, listed = r['action'], r['candidates']
        picked = [] if action['type'] == 'unselect_cards' else [c for c in action.get('cards', ()) if c['controller'] == 0]
        held = [*picked, *(c for c in (*([action['card']] if 'card' in action else ()), *listed.get('selected', ()), *listed.get('mandatory', ())) if c['controller'] == 0)]
        need |= real(c['code'] for c in held)
        in_selected = real(c['code'] for c in listed.get('selected', ()) if c['controller'] == 0 and not hidden(c))
        need |= ((shown(sides[step - 1]) - moved) + in_selected + real(c['code'] for c in held if hidden(c))) & stock
        moved += real(c['code'] for c in picked if not hidden(c))
    return need


def check_deck(need: Counter, deck: tuple[list[int], list[int]], name: str, cards: D.Cards) -> None:
    have = Counter(cards.canonical(c) for part in deck for c in part)
    missing = [f'{cards.name(c)}（必要 {n} 枚、デッキに {have[c]} 枚）' for c, n in need.items() if have[c] < n]
    if missing:
        raise M.InputError(f'学習用デッキ {name} に、手順で使うカードが足りません: {"、".join(missing)}')


def deal(codes: list[int], main: list[int], cards: D.Cards) -> list[int]:
    """サイトの初手にあたる、学習用デッキのメインの実物（同じ番号を優先し、無ければイラスト違い）。"""
    pool, out = list(main), []
    for code in codes:
        same = [c for c in pool if cards.canonical(c) == cards.canonical(code)]
        M.need(same, '初手', f'{cards.name(code)} が学習用デッキのメインに足りません')
        out.append(code if code in same else same[0])
        pool.remove(out[-1])
    return out


def fill_hand(hand: list[int], main: list[int], need: Counter, chosen: list[str], rules: Rules, cards: D.Cards, rng: random.Random) -> list[int]:
    """初手を 5 枚にする残りのカード。

    既定では、手順で使うカードと同名のものを除き、手札誘発・罠・速攻魔法を先に、同名が重ならないように引く（ほかの初動札が混ざると、
    その手順が最善ではなくなりやすい）。指定したカードは、手順に要る枚数を残せるときだけ使う。"""
    size = HAND_SIZE - len(hand)
    M.need(size >= 0, '初手', f'{HAND_SIZE} 枚を超えています（{len(hand)} 枚）')
    M.need(len(chosen) <= size, '--fill', f'補えるのは {size} 枚までです（指定 {len(chosen)} 枚）')
    spare = Counter(cards.canonical(c) for c in main) - need
    pool, out = list(main), []
    for c in hand:
        pool.remove(c)
    for text in chosen:
        code = next((c for c in pool if text == cards.name(c) or CARD_NUMBER.fullmatch(text) and cards.canonical(int(text)) == cards.canonical(c)), None)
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
    sizes = [len(data['deck'][k]) for k in ('main', 'extra')]
    out['deck'] = {k: [{'code': c} for c in part] for k, part in zip(('main', 'extra'), deck)}
    out['hand'] = [{'code': c} for c in (*deal([c['code'] for c in data['hand']], deck[0], cards), *filler)]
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
    filler = fill_hand(deal([c['code'] for c in data['hand']], deck[0], cards), deck[0], need, chosen, rules, cards, rng)
    adapted, assumptions = adapt(data, deck, filler, cards)
    fixture = build_fixture([c['code'] for c in adapted['hand']], deck, opponent, need, cards, rng)
    return Plan(adapted, fixture, {**M.make_config(seed), 'deck1': name, 'deck2': opponent_name}, filler, assumptions)


# --- 打ち直し ---

def backrow(s: dict) -> dict[int, dict]:
    """自分の魔法罠ゾーン（フィールドゾーンを除く）にある、列ごとのカード。"""
    return {c['sequence']: c for c in s['cards'] if c['controller'] == 0 and D.LOCATIONS.get(c['location']) == 'szone' and c['sequence'] < 5}


SEAT = ('to_play', 'turn_player', 'turn_count', 'phase', 'message', 'chain_size')
PICK = {'act': str, 'code': int, 'phase': str, 'spec': str, 'effect': int, 'place': int, 'finish': bool, 'position': int, 'number': int,
        'race': int, 'attribute': int}


def decision(s: dict, index: int) -> dict:
    """1 回の選択の中身（どちらの席も）。2 つのエンジンがどちらも出す項目だけ。play が残し、export が同じことを確かめる。"""
    a = s['actions'][index]
    return {**{k: s.get(k, 0) if k == 'turn_player' else s[k] for k in SEAT}, 'options': len(s['actions']), 'index': index,
            'pick': {**{k: a.get(k, 0) if k in ('race', 'attribute') else a[k] for k in PICK}, 'response': a.get('response')}}


class Witness:
    """両席の選択の中身を残しながら session を進める。"""

    def __init__(self, session: Any):
        self.session, self.rows, self.now = session, [], {}

    def snapshot(self) -> dict:
        self.now = self.session.snapshot()
        return self.now

    def step(self, index: int) -> bool:
        self.rows.append(decision(self.now, index))
        return self.session.step(index)


class DemoReproducer(M.Reproducer):
    """手順どおりに進め、ターン終了の直前に、手札に残った罠・速攻魔法を伏せる。

    伏せたカードは手札にあるものとして盤面を比べる（手順との食い違いと区別するため）。"""

    def __init__(self, data: dict, session: Any, cards: D.Cards, emit: Callable[[dict], None], filler: list[int], rules: Rules, auto_set: bool = True):
        super().__init__(data, session, cards, emit)
        self.rules, self.auto_set = rules, auto_set
        self.filler = Counter(map(cards.canonical, filler))
        chosen = {cards.canonical(c['code']) for r in self.responses for c in (*r['action'].get('cards', ()), *([r['action']['card']] if 'card' in r['action'] else ()))}
        self.idle_filler = self.filler.keys() - chosen  # 手順に出てこない補完カード
        self.auto_sets: list[int] = []                 # 伏せることにしたカード
        self.pending: Optional[dict] = None            # そのうち、置かれたことをまだ確かめていないもの
        self.placed: dict[int, int] = {}               # 実際に置かれた列 → カード
        self.lost: list[int] = []                      # 選んだ列に置かれなかったカード
        self.occupied: set[int] = set()                # 伏せ始める前に埋まっていた魔法罠ゾーン
        self.auto_zones: set[int] = set()              # 伏せた（置くと答えた）ゾーン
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

    def settle(self, s: dict) -> None:
        """自動で伏せた直後の盤面から、実際に置かれたカードと列を決める。最終盤面で違いを許すのは、この組だけ。"""
        p, self.pending = self.pending, None
        if p:
            fresh = [(z, c) for z, c in backrow(s).items() if z not in p['before']]
            if len(fresh) == 1 and fresh[0][1]['code'] == p['code'] and fresh[0][1]['position'] & 10 and p['zone'] in (None, fresh[0][0]):
                self.placed[fresh[0][0]] = p['code']
                self.auto_zones.add(fresh[0][0])
            else:
                self.lost.append(p['code'])

    def choose(self, s: dict) -> tuple[dict, str, Optional[dict]]:
        placing = self.pending and self.pending['zone'] is None and (s['to_play'], s['message']) == (0, 'select_place')
        if not placing:
            self.settle(s)
        else:
            at = {a['place']: a for a in s['actions']}
            later = {p['sequence'] for e in self.responses[self.pos:] for p in e['action'].get('places', ()) if p['location'] == 'szone'}  # 手順が後で使う列
            zone = next((z for z in sorted(SZONES, key=lambda z: z in later) if 8 + z in at), None)
            if zone is None:
                raise M.Mismatch('伏せるカードを置く魔法罠ゾーンが候補にありません')
            self.auto_zones.add(zone)
            self.pending['zone'] = zone
            return at[8 + zone], 'auto_set', None
        if s['to_play'] == 0 and s['message'] == 'select_idlecmd' and not self.picks:
            self.why = {}
            self.close_selection()
            hit = self.look_ahead(s)
            if hit and hit[1]['phase'] == 'End':
                offered = [(a, card['code']) for a in s['actions'] if a['act'] == 'Set' and (card := M.option_card(s, a)) and self.rules.must_set(card['code'])]
                if offered and self.auto_set:
                    if not self.auto_sets:
                        self.occupied = set(backrow(s))
                    self.pending = {'code': offered[0][1], 'zone': None, 'before': set(backrow(s))}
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
        self.settle(s)
        left, moved, shown = dict(self.placed), [], []
        for c in s['cards']:
            if (c['controller'] == 0 and D.LOCATIONS.get(c['location']) == 'szone' and left.get(c['sequence']) == c['code'] and c['position'] & 10):
                del left[c['sequence']]
                moved.append({'code': c['code'], 'zone': D.zone_index('szone', c['sequence'])})
                c = {**c, 'location': M.HAND}
            shown.append(c)
        out = super().result({**s, 'cards': shown}, failure)
        hand = [c['code'] for c in s['cards'] if c['controller'] == 0 and c['location'] == M.HAND and self.rules.must_set(c['code'])]
        return {**out, 'final_board': M.read_board(s), 'auto_sets': moved, 'auto_sets_lost': [*self.lost, *left.values()], 'unset': self.unset,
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
    witness = Witness(session)
    result = DemoReproducer(plan.data, witness, cards, emit, plan.filler, rules, auto_set).run()
    result['choices'] = witness.rows
    result['lua_errors'] = session.lua_errors()
    result['assumptions'] = plan.assumptions + result['assumptions']
    result['record_blockers'] = M.record_blockers(result)
    result['rejections'] = rejections(result, rules, cards)
    result['record'] = None if result['rejections'] else M.engine_record(plan.data, result, plan.fixture, plan.make)
    return {'schema': SCHEMA, **result}


def make_line(case: str, plan: Plan, result: dict, source: dict) -> dict:
    """play の出力（export の入力）。観測のほかに record.json に要るものすべて。"""
    acts = Counter(d['sig'][0] for d in result['decisions'] if d['to_play'] == 0)
    return {'schema': LINE_SCHEMA, 'case_id': case, **result['record'], 'decisions': result['choices'], 'field': result['final_board'], 'opponent': plan.make['deck2'], 'opponent_steps': [],
            'filler': plan.filler, 'auto_sets': result['auto_sets'], 'left_in_hand': result['left_in_hand'], 'assumptions': result['assumptions'],
            'summons': acts['Summon'], 'sets': acts['Set'] + acts['MSet'], 'note': 'summons・sets は記録のみで、合否に使わない', 'board_sim': source}


# --- play の出力の検査（エンジンを起動する前） ---

LINE_KEYS = {'schema', 'case_id', 'fixture', 'make', 'seed', 'hand', 'hist', 'mine', 'board', 'decisions', 'field', 'opponent', 'opponent_steps', 'filler', 'auto_sets',
             'left_in_hand', 'assumptions', 'summons', 'sets', 'note', 'board_sim'}


def check_fixture(line: dict, where: str) -> None:
    rows = M.get_list(line, 'fixture', where)
    M.need(rows and all(isinstance(r, list) and len(r) == 6 and all(map(D.is_int, r)) for r in rows), where, 'fixture が、整数 6 個の行の配列ではありません')
    for player in (0, 1):
        for place in (M.HAND, M.DECK, M.EXTRA):
            part = [r for r in rows if r[1] == player and r[3] == place]
            M.need([r[4] for r in part] == list(range(len(part))) and (place != M.HAND or len(part) == HAND_SIZE), where, 'fixture の列の番号か、初手の枚数が不正です')
    M.need(all(0 < r[0] <= M.U32 and r[1] == r[2] in (0, 1) and r[3] in (M.HAND, M.DECK, M.EXTRA) and r[5] == M.FACEDOWN for r in rows), where, 'fixture に不正な行があります')
    M.need(line['hand'] == [r[0] for r in rows if r[1] == 0 and r[3] == M.HAND], where, 'hand が fixture の初手と違います')


def check_decisions(line: dict, where: str) -> None:
    hist, rows = M.get_ints(line, 'hist', where), M.get_list(line, 'decisions', where)
    M.need(hist and len(hist) == len(rows) <= M.MAX_STEPS, where, 'hist と decisions の数がそろいません')
    for n, (index, d) in enumerate(zip(hist, rows)):
        at = f'{where} の decisions[{n}]'
        M.need(isinstance(d, dict) and d.keys() == {*SEAT, 'options', 'index', 'pick'}, at, '項目が不正です')
        M.get_int(d, 'to_play', at, 0, 1)
        M.get_int(d, 'turn_player', at, 0, 1)
        M.get_int(d, 'turn_count', at, 1, 1)
        for key in ('phase', 'chain_size'):
            M.get_int(d, key, at)
        M.need(isinstance(d['message'], str), at, 'message が文字列ではありません')
        M.get_int(d, 'index', at, index, index)
        M.get_int(d, 'options', at, index + 1)
        pick = d['pick']
        M.need(isinstance(pick, dict) and pick.keys() == {*PICK, 'response'} and all(type(pick[k]) is kind for k, kind in PICK.items())
               and (pick['response'] is None or D.is_int(pick['response'])), at, 'pick の項目か型が不正です')
    mine = [[d['index'], M.sig(d['pick'])] for d in rows if d['to_play'] == 0]
    raw_mine = line['mine']
    M.need(isinstance(raw_mine, list) and bool(mine) and json.dumps(raw_mine) == json.dumps(mine), where, 'mine が decisions の自分の手と違います')


def check_line(line: Any, where: str) -> None:
    """play の出力が、エンジンにもファイル名にも安全に渡せる形か。"""
    M.need(isinstance(line, dict) and line.get('schema') == LINE_SCHEMA, where, f'play の出力（{LINE_SCHEMA}）ではありません')
    if line.keys() != LINE_KEYS:
        raise M.InputError(f'{where}: 項目が不正です（無い: {sorted(LINE_KEYS - line.keys())}、余分: {sorted(line.keys() - LINE_KEYS)}）')
    M.need(isinstance(line['case_id'], str) and CASE_ID.fullmatch(line['case_id']), where, 'case_id は、英数字と _ . - の 100 字以内で、. か - 以外で始めてください')
    make = line['make']
    M.need(isinstance(make, dict) and all(isinstance(make.get(k), str) for k in ('deck1', 'deck2')), where, 'make にデッキ名がありません')
    want = {**M.make_config(M.get_int(make, 'seed', where, 0, M.MAX_SEED)), 'deck1': make['deck1'], 'deck2': make['deck2']}
    M.need(json.dumps(make, sort_keys=True) == json.dumps(want, sort_keys=True), where, 'make が play の設定と違います')
    check_opponent(make['deck2'], where)
    M.get_int(line, 'seed', where, make['seed'], make['seed'])
    M.need((line['opponent'], line['opponent_steps']) == (make['deck2'], []), where, 'opponent・opponent_steps が不正です')
    for key in ('hand', 'board', 'filler'):
        M.get_ints(line, key, where)
    check_fixture(line, where)
    check_decisions(line, where)
    M.check_board({'field': {'self': line['field']}}, 'field', where)
    M.need(line['board'] == sorted(c['code'] for c in line['field']['field']), where, 'board が field のカードと違います')
    for key in ('summons', 'sets'):
        M.get_int(line, key, where)
    M.need(all(isinstance(line[k], kind) for k, kind in (('auto_sets', list), ('left_in_hand', dict), ('assumptions', list), ('note', str))), where, '記録用の項目の型が不正です')
    for i, item in enumerate(line['auto_sets']):
        at = f'{where} の auto_sets[{i}]'
        M.need(isinstance(item, dict) and item.keys() == {'code', 'zone'}, at, 'code と zone が必要です')
        M.get_int(item, 'code', at, 1, M.U32)
        M.get_int(item, 'zone', at, 7, 11)
    left = line['left_in_hand']
    if left:
        M.need(left.keys() == {'cards', 'free_zones'}, f'{where} の left_in_hand', 'cards と free_zones が必要です')
        M.get_ints(left, 'cards', f'{where} の left_in_hand')
        M.get_int(left, 'free_zones', f'{where} の left_in_hand', 0, 5)
    sha = M.get(line['board_sim'], 'route_sha256', f'{where} の board_sim')
    M.need(isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha), where, 'route_sha256 が不正です')


# --- 書き出し ---

def record_line(line: dict, session: Any, arr: type) -> dict:
    """play の選択番号を別の対局で打ち直し、観測を記録する。中身か盤面が少しでも違えば Rejected。→ observations.npz の配列"""
    recorder, mine = Recorder(session, arr), iter(line['mine'])
    where = lambda n: f'{line["case_id"]}: {n} 手目（0 始まり、両席の通し番号）'  # noqa: E731
    for n, (index, expected) in enumerate(zip(line['hist'], line['decisions'], strict=True)):
        s = recorder.snapshot()
        if s['turn_count'] != 1:
            raise Rejected([f'{where(n)}: 1 ターン目が終わった後の操作が残っている（{s["turn_count"]} ターン目）'])
        if index >= len(s['actions']):
            raise Rejected([f'{where(n)}: 選択肢 {index} が学習用のエンジンに無い（{s["message"]}、{len(s["actions"])} 個）'])
        if (got := decision(s, index)) != expected:
            a, b = ({**{k: v for k, v in x.items() if k != 'pick'}, **x['pick']} for x in (expected, got))
            raise Rejected([f'{where(n)}: {"自分" if s["to_play"] == 0 else "相手"}の選択が play の記録と違う（' + '、'.join(f'{k}: {a[k]!r} → {b[k]!r}' for k in a if a[k] != b[k]) + '）'])
        if s['to_play'] == 0 and (want := next(mine, None)) != [index, M.sig(s['actions'][index])]:
            raise Rejected([f'{where(n)}: 選択肢の中身が、学習用のエンジンでは違う（{want} / {[index, M.sig(s["actions"][index])]}）'])
        if recorder.step(index):
            raise Rejected([f'{where(n)}: 対局が途中で終わった'])
    s = recorder.snapshot()
    if s['turn_count'] != 2 or s['chain_size'] or next(mine, None) is not None:
        raise Rejected([f'{line["case_id"]}: 学習用のエンジンでは、1 ターン目が同じところで終わらない（{s["turn_count"]} ターン目）'])

    def shape(b: dict) -> tuple:  # X素材と山札の枚数は、学習用のエンジンの一覧に出ない
        return sorted((c['code'], c['zone'], c['position']) for c in b['field']), *(sorted(b[g]) for g in D.GROUPS[1:]), b['extra_count']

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
    (folder / 'record.json').write_text(json.dumps({**row, **{'decision_log' if k == 'decisions' else k: v for k, v in line.items() if k != 'schema'}}, ensure_ascii=False) + '\n', encoding='utf-8')
    return row


def write_index(root: Path, rows: list[dict]) -> None:
    (root / 'train-index.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def verified(root: Path, deck: str, V: Any, policy_dir: Optional[Path] = None) -> dict:
    """verify.py demos の項目 2〜4。1 つでも合格でなければ Rejected。→ 検査結果の要約"""
    out = root / 'verify-demos.json'
    with contextlib.redirect_stdout(sys.stderr):
        code = V.main(['demos', str(root), '--deck', deck, '--out', str(out)], **({'policy_dir': policy_dir} if policy_dir else {}))
    checks = json.loads(out.read_text(encoding='utf-8'))['checks'] if out.is_file() else {}
    if code == 2:
        raise M.InputError(f'verify の入力か設定の誤りです（{deck}。詳しい理由は上の表示）')
    status = {k: checks.get(k, {}).get('status', 'not_run') for k in VERIFY_ITEMS}
    if code or set(status.values()) != {'pass'}:
        detail = [x.get('detail') or x.get('error') or x['kind'] for k in VERIFY_ITEMS for g in ('violations', 'uncheckable') for x in checks.get(k, {}).get(g, ())]
        raise Rejected([f'verify に不合格（終了コード {code}、項目 {status}）', *detail])
    return {'exit_code': code, 'items': status, 'counts': {k: checks[k]['counts'] for k in VERIFY_ITEMS}}


def rename_noreplace(src: Any, dst: Any, *, src_dir_fd: Optional[int] = None, dst_dir_fd: Optional[int] = None) -> None:
    """src を dst へ、上書きせずに移す。dst があれば FileExistsError。dir_fd の意味は os.rename と同じ。

    os.rename は空のフォルダや既存のファイルを置き換えるので、確認と移動を 1 回で行う renameat2 を使う。使えない環境では、ファイルだけ link + unlink で移す。"""
    at_cwd, noreplace = -100, 1
    try:
        call = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError:
        code = errno.ENOSYS
    else:
        failed = call(at_cwd if src_dir_fd is None else src_dir_fd, os.fsencode(src), at_cwd if dst_dir_fd is None else dst_dir_fd, os.fsencode(dst), noreplace)
        code = ctypes.get_errno() if failed else 0
    if code in (errno.ENOSYS, errno.EINVAL) and stat.S_ISREG(os.stat(src, dir_fd=src_dir_fd, follow_symlinks=False).st_mode):
        os.link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=False)
        os.unlink(src, dir_fd=src_dir_fd)
    elif code:
        raise OSError(code, os.strerror(code), str(dst))


def publish(tmp: Path, out: Path) -> None:
    """tmp を out へ、上書きせずに移す。"""
    try:
        rename_noreplace(tmp, out)
    except FileExistsError as e:
        raise M.InputError(f'{out}: 出力先が途中で作られました') from e


@contextlib.contextmanager
def staged(out: Path, folder: bool = True):
    """隣の一時フォルダ（folder=False ならファイル）に作り、最後まで成功したときだけ out へ移す。途中のものを out に残さない。"""
    tmp = out.with_name(f'.board-sim-{secrets.token_hex(6)}.tmp')
    if folder:
        tmp.mkdir()
    try:
        yield tmp
        publish(tmp, out)
    finally:
        if folder:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.unlink(missing_ok=True)


# --- 本物のエンジン（コンテナの中） ---

class PlaySession(M.EngineSession):
    """アリーナのエンジン（probe_container.sh）。デッキは、手本に残すのと同じ名前で ENGINE_DECKS から読む。"""

    def __init__(self, fixture: list, make: dict, decks: Path, root: Path):
        agent = root / M.RUNTIME
        os.chdir(self.script_parent(agent, decks))  # カードスクリプトを ./script/ から読む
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

    def script_parent(self, agent: Path, work: Path) -> Path:
        """script/ があるフォルダ。"""
        return agent / 'scripts'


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


def open_cdb_immutable() -> None:
    """学習用のエンジンにも、cards.cdb を ?immutable=1 の URI で渡す。

    渡しているのは共有の ygoai/utils.py の init_ygopro（パスのまま）なので、読み込む前に、このプロセスの中の init_module だけを包む。"""
    sys.path.insert(0, os.path.join(os.environ['ARTMAGE_PRIVATE_RUNTIME'], 'agent/ygoenv'))
    module = importlib.import_module('ygoenv.ygopro')
    original = module.init_module
    module.init_module = lambda db, *rest: original(f'{Path(db).as_uri()}?immutable=1', *rest)


# --- 入口 ---

def report(plan: Plan, result: Optional[dict], reasons: list[str], cards: D.Cards) -> dict:
    """check・play の要約。"""
    names = lambda codes: [cards.name(c) for c in codes]  # noqa: E731
    out: dict[str, Any] = {'schema': SCHEMA, 'default_opponents': list(OPPONENTS), 'status': 'rejected' if reasons else 'checked' if result is None else 'played', 'reasons': reasons,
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
        lines += [f'{r["deck"]}（相手 {r["opponent"]}、シード {r["seed"]}）', f'既定の相手の一覧: {"、".join(r["default_opponents"])}', f'初手: {"、".join(r["hand"])}（補完: {"、".join(r["filler"]) or "なし"}）']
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
    M.need(out.name not in ('', '.', '..'), str(out), '出力先の名前が不正です')
    parent = out.parent.resolve()
    target = parent / out.name
    M.need(parent.is_dir() and not os.path.lexists(target), str(out), '既にあるか、親フォルダがありません')
    return target


def read_input(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as e:
        raise M.InputError(f'{path}: 読めません: {e}') from e


def run_play(args: argparse.Namespace, policy_dir: Optional[Path]) -> dict:
    """check と play。"""
    out = output_path(args.out) if args.mode == 'play' else None
    M.need(args.case_id is None or CASE_ID.fullmatch(args.case_id), '--case-id', '英数字と _ . - の 100 字以内で、. か - 以外で始めてください')
    text = sys.stdin.read() if args.route == '-' else read_input(Path(args.route))
    data = M.load_route(text)
    root = verify_dir()
    G = verify_module('gate', root)
    # ホストでは、コンテナが載せるデッキフォルダの場所に別の（古い）デッキがあるので、ENGINE_DECKS か、その既定を見る
    folder = G.MOUNTED_DECKS if out else Path(os.environ.get('ENGINE_DECKS') or G.ENGINE_DECKS)
    cards = Cards(D.find_cdb(None))
    name, deck = load_deck(args.deck, folder, cards)
    opponent_name, opponent = load_deck(args.opponent or OPPONENTS[(args.seed - 1) % len(OPPONENTS)], folder, cards)
    check_opponent(opponent_name, '--opponent')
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
    with staged(out, folder=False) as tmp:
        tmp.write_text(json.dumps(line, ensure_ascii=False) + '\n', encoding='utf-8')
    return {**report(plan, result, [], cards), 'case_id': line['case_id'], 'out': str(args.out)}


def load_lines(paths: list[Path], folder: Path, cards: D.Cards) -> list[dict]:
    """play の出力。項目と型をすべて調べ、デッキの中身が、いまの ENGINE_DECKS と同じことも確かめる。"""
    lines = []
    for path in paths:
        text = read_input(path)
        try:
            line = json.loads(text)
            json.dumps(line, ensure_ascii=False).encode('utf-8')
        except (ValueError, RecursionError) as e:
            raise M.InputError(f'{path}: JSON として読めません: {e}') from e
        check_line(line, str(path))
        for player, key in enumerate(('deck1', 'deck2')):
            _, deck = load_deck(line['make'][key], folder, cards)
            rows = [r for r in line['fixture'] if r[1] == player]
            M.need(all(Counter(r[0] for r in rows if (r[3] == M.EXTRA) == extra) == Counter(part) for extra, part in enumerate(deck)), str(path),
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
                open_cdb_immutable()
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
        p.add_argument('--opponent', help=f'相手デッキの名前か .ydk（既定は {"、".join(OPPONENTS)} からシードの順に 1 つ）。{EXCLUDED_OPPONENT} は使えない。相手は何もしない')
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
            lines = load_lines(args.lines, verify_module('gate', root).MOUNTED_DECKS, Cards(D.find_cdb(None)))
            load_rules(lines[0]['make']['deck1'], root, policy_dir)  # verify の設定の誤りを、エンジンを起動する前に見つける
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
