#!/usr/bin/env python3
"""「遊戯王盤面シミュレーター」の共有 URL（?d=...）から、デッキ・初手・目標盤面・操作手順を復元する。

  python3 scripts/board_sim_decode.py 'https://yazirusis.com/yugioh_board_sim/index.html?d=...#result'
  python3 scripts/board_sim_decode.py --json 'd=...'          # 対戦エンジンでの自動再現に渡す JSON
  python3 scripts/board_sim_decode.py --ydk '...' > deck.ydk   # デッキだけ

手順は「エンジンの問い合わせに何と答えたか」の数字の列で、数字の意味は問い合わせの種類で変わる（1 が「はい」にも「特殊召喚」にもなる）。
そのため、URL に書かれた版のエンジン（WASM）を Node.js で再生し、各時点の問い合わせと突き合わせて意味を決める。
エンジンはサイトから取得して ~/.cache に置く。Python 側は標準ライブラリだけで動く。形式の説明は docs/board-sim-share-format.md。

終了コード: 0=成功、2=入力が壊れている・未知の形式、3=デッキ等は読めたが手順を最後まで復元できなかった。
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable, Optional
import urllib.parse
import urllib.request
import zlib

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get('YGO_ASSET_ROOT') or '/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
CDB = 'duel_arena/card_data/ja-latest-cards.cdb'
ENGINE_URL = 'https://yazirusis.com/sim'
ENGINE_FILES = ('search_engine.mjs', 'search_engine.wasm', 'defs.bin', 'cards.json')
REPLAY = Path(__file__).with_name('board_sim_replay.mjs')

FORMAT_VERSION = 1
SCHEMA = 'board-sim-decode/1'
MAX_RAW = 1 << 20  # 展開後の上限（実物は 1 KB 以下）
MAX_ENGINE_FILE = 64 << 20
DUMMY_DECK = 20  # サイトがデッキの後ろへ足す「不明なカード」の枚数（board_sim_replay.mjs と同じ）
GROUPS = ('field', 'hand', 'grave', 'removed')
GROUP_NAMES = {'field': 'フィールド', 'hand': '手札', 'grave': '墓地', 'removed': '除外'}
ZONES = (*(f'メインモンスターゾーン{i}' for i in range(1, 6)), 'EXモンスターゾーン左', 'EXモンスターゾーン右',
         *(f'魔法＆罠ゾーン{i}' for i in range(1, 6)), 'フィールドゾーン')

LOCATIONS = {1: 'deck', 2: 'hand', 4: 'mzone', 8: 'szone', 16: 'grave', 32: 'removed', 64: 'extra'}
OVERLAY = 128
LOCATION_NAMES = {'deck': 'デッキ', 'hand': '手札', 'mzone': 'モンスターゾーン', 'szone': '魔法＆罠ゾーン', 'grave': '墓地',
                  'removed': '除外', 'extra': 'EXデッキ', 'overlay': 'X素材'}
POSITIONS = {1: '表側攻撃表示', 2: '裏側攻撃表示', 4: '表側守備表示', 8: '裏側守備表示'}
COMMANDS = ('summon', 'special_summon', 'change_position', 'set_monster', 'set_spell_trap', 'activate')
COMMAND_TITLES = {'summon': '{}を召喚', 'special_summon': '{}を特殊召喚', 'change_position': '{}の表示形式を変更',
                  'set_monster': '{}をセット', 'set_spell_trap': '{}をセット'}
TYPE_MONSTER, TYPE_SPELL, TYPE_TRAP, TYPE_PENDULUM = 1, 2, 4, 0x1000000
DESC_PENDULUM_SCALE = 1160  # 「Pゾーンに置く」を表すシステム文字列
SYSTEM_TEXTS = {0: '効果を発動するか', 200: '効果を発動するか', 221: '効果を発動するか'}  # カードの文面ではない説明番号（0 は文面なし）


class ShareError(ValueError):
    """入力が壊れている、または知らない形式。"""


class RouteError(RuntimeError):
    """デッキなどは読めたが、手順を復元できない。"""


# --- d= の外側: base64url → raw deflate → MessagePack ---

def unpack_msgpack(data: bytes) -> Any:
    """MessagePack の値を一つ読む。余りや途中切れ、未使用・拡張型は ShareError。"""
    pos = 0

    def take(size: int) -> bytes:
        nonlocal pos
        if pos + size > len(data):
            raise ShareError('MessagePack が途中で切れています')
        pos += size
        return data[pos - size:pos]

    def uint(size: int) -> int:
        return int.from_bytes(take(size), 'big')

    def text(size: int) -> str:
        try:
            return take(size).decode('utf-8')
        except UnicodeDecodeError as e:
            raise ShareError(f'MessagePack の文字列が UTF-8 ではありません: {e}') from e

    def array(size: int, depth: int) -> list:
        return [value(depth + 1) for _ in range(size)]

    def mapping(size: int, depth: int) -> dict:
        out = {}
        for _ in range(size):
            key = value(depth + 1)
            if not isinstance(key, (str, int)):
                raise ShareError('MessagePack の連想配列のキーが文字列でも整数でもありません')
            out[key] = value(depth + 1)
        return out

    def value(depth: int) -> Any:
        if depth > 16:
            raise ShareError('MessagePack の入れ子が深すぎます')
        tag = uint(1)
        if tag < 0x80:
            return tag
        if tag < 0x90:
            return mapping(tag & 15, depth)
        if tag < 0xa0:
            return array(tag & 15, depth)
        if tag < 0xc0:
            return text(tag & 31)
        if tag >= 0xe0:
            return tag - 256
        if tag == 0xc0:
            return None
        if tag in (0xc2, 0xc3):
            return tag == 0xc3
        if 0xc4 <= tag <= 0xc6:
            return take(uint(1 << (tag - 0xc4)))
        if tag == 0xca:
            return struct.unpack('>f', take(4))[0]
        if tag == 0xcb:
            return struct.unpack('>d', take(8))[0]
        if 0xcc <= tag <= 0xcf:
            return uint(1 << (tag - 0xcc))
        if 0xd0 <= tag <= 0xd3:
            return int.from_bytes(take(1 << (tag - 0xd0)), 'big', signed=True)
        if 0xd9 <= tag <= 0xdb:
            return text(uint(1 << (tag - 0xd9)))
        if tag in (0xdc, 0xdd):
            return array(uint(2 if tag == 0xdc else 4), depth)
        if tag in (0xde, 0xdf):
            return mapping(uint(2 if tag == 0xde else 4), depth)
        raise ShareError(f'対応していない MessagePack の型です: 0x{tag:02x}')

    result = value(0)
    if pos != len(data):
        raise ShareError(f'MessagePack の後ろに余分なデータが {len(data) - pos} バイトあります')
    return result


def extract_data(source: str) -> str:
    """URL 全体、「d=...」、中身だけ、のどれからでも d の値を取り出す。"""
    text = source.strip().split('#', 1)[0]
    if '?' in text:
        text = text.split('?', 1)[1]
    elif '://' in text:
        raise ShareError('URL に d= がありません')
    if '=' in text.rstrip('='):
        values = urllib.parse.parse_qs(text, keep_blank_values=True).get('d', [])
        if len(values) != 1:
            raise ShareError('URL に d= がありません' if not values else 'URL に d= が複数あります')
        text = values[0]
    if not text:
        raise ShareError('d= の中身が空です')
    return text


def unwrap(data: str) -> Any:
    body = data.rstrip('=')
    try:
        packed = base64.b64decode(body + '=' * (-len(body) % 4), altchars=b'-_', validate=True)
    except (binascii.Error, ValueError) as e:
        raise ShareError(f'base64url として読めません（URL が途中で切れていませんか）: {e}') from e
    inflater = zlib.decompressobj(-15)
    try:
        raw = inflater.decompress(packed, MAX_RAW)
    except zlib.error as e:
        raise ShareError(f'deflate を展開できません（URL が途中で切れていませんか）: {e}') from e
    if inflater.unconsumed_tail:
        raise ShareError(f'展開後のデータが大きすぎます（上限 {MAX_RAW} バイト）')
    if not inflater.eof:
        raise ShareError('deflate のデータが途中で切れています')
    if inflater.unused_data:
        raise ShareError('deflate の後ろに余分なデータがあります')
    return unpack_msgpack(raw)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_codes(value: Any) -> bool:
    return isinstance(value, list) and all(is_int(v) and v >= 0 for v in value)


def decode_share(source: str) -> dict:
    """共有データを検査して辞書にする。形式が少しでも違えば ShareError。"""
    data = unwrap(extract_data(source))
    if not isinstance(data, list) or not data:
        raise ShareError('共有データの最上位が配列ではありません')
    if not is_int(data[0]) or data[0] != FORMAT_VERSION:
        raise ShareError(f'未知のフォーマットバージョンです: {data[0]!r}（対応: {FORMAT_VERSION}）')
    if len(data) != 8:
        raise ShareError(f'要素の数が違います: {len(data)}（期待: 8）')
    _, engine, memo, main, extra, hand, goal, route = data
    if not isinstance(engine, str) or not isinstance(memo, str):
        raise ShareError('要素 1（エンジンの版）か要素 2（予備の文字列）が文字列ではありません')
    for label, codes in (('要素 3（メイン）', main), ('要素 4（EX）', extra), ('要素 5（初手）', hand)):
        if not is_codes(codes):
            raise ShareError(f'{label}がカード番号の配列ではありません')
    if not isinstance(goal, list) or len(goal) not in (4, 5) or not all(is_codes(g) for g in goal):
        raise ShareError('要素 6（目標盤面）が 4〜5 個の整数配列ではありません')
    zones = goal[4] if len(goal) == 5 else None
    if zones is not None and (len(zones) != len(goal[0]) or len(set(zones)) != len(zones) or any(z > 12 for z in zones)):
        raise ShareError('目標盤面のゾーン指定が、フィールドのカードと 1 対 1 に対応していません')
    if route is not None:
        if not isinstance(route, list):
            raise ShareError('要素 7（手順）が配列ではありません')
        for i, r in enumerate(route):
            if not (is_int(r) and -2**31 <= r < 2**31) and not (is_codes(r) and all(v < 256 for v in r)):
                raise ShareError(f'手順の {i} 番目が、整数でもバイト列でもありません: {r!r}')
    return {'engine_version': engine, 'memo': memo, 'main': main, 'extra': extra, 'hand': hand,
            'goal': dict(zip(GROUPS, goal)), 'zones': zones, 'route': route}


# --- カード名 ---

class Cards:
    """カード名・種類・同名扱い。名前は cards.cdb を優先し、無ければサイトの台帳、それも無ければ番号。"""

    def __init__(self, cdb: Optional[Path] = None, ledger: Optional[list] = None):
        self.cdb = cdb
        self.rows: dict[int, tuple] = {}
        self.alias: dict[int, int] = {}
        self.types: dict[int, int] = {}
        self.ledger_names: dict[int, str] = {}
        self.supported: set[int] = set()
        if cdb:
            # WAL の読み取りで書き込みを試みないよう、必ず immutable で開く
            con = sqlite3.connect(f'{cdb.resolve().as_uri()}?immutable=1', uri=True)
            try:
                for code, alias, kind in con.execute('SELECT id, alias, type FROM datas'):
                    self.alias[code], self.types[code] = alias, kind
                self.rows = {row[0]: row[1:] for row in con.execute('SELECT * FROM texts')}
            finally:
                con.close()
        for code, alias, kind, name, supported in ledger or []:
            self.alias[code], self.types[code], self.ledger_names[code] = alias, kind, name
            if supported == 1:
                self.supported.add(code)

    def known(self, code: int) -> bool:
        return code == 0 or code in self.rows or code in self.ledger_names

    def name(self, code: int) -> str:
        if code == 0:
            return '不明なカード'
        row = self.rows.get(code)
        return (row and row[0]) or self.ledger_names.get(code) or str(code)

    def canonical(self, code: int) -> int:
        """イラスト違いを元の番号にそろえる（サイトと同じく、番号の差が 20 未満のときだけ）。"""
        alias = self.alias.get(code, 0)
        return alias if alias and abs(alias - code) < 20 else code

    def description(self, value: int) -> Optional[str]:
        """効果の説明番号（カード番号×16＋n）の文面。"""
        row = self.rows.get(value >> 4)
        text = row[2 + (value & 15)] if row and len(row) > 2 + (value & 15) else None
        return text or None


def find_cdb(explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise ShareError(f'cards.cdb がありません: {path}')
        return path
    for p in (os.environ.get('YGO_CDB'), REPO / CDB, ASSETS / CDB):
        if p and Path(p).is_file() and Path(p).stat().st_size:
            return Path(p)
    return None


# --- エンジンの問い合わせ（ygopro-core の MSG_*）と盤面の読み取り ---

class Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def uint(self, size: int) -> int:
        if self.pos + size > len(self.data):
            raise RouteError('エンジンの問い合わせが途中で切れています')
        self.pos += size
        return int.from_bytes(self.data[self.pos - size:self.pos], 'little')

    def card(self, extra: Optional[str] = None) -> dict:
        """extra: description(u32) / sum(u32) / counter(u16) / sub(u8: 表示形式・X素材の番号・リリース数)"""
        code, controller, location, sequence = self.uint(4), self.uint(1), self.uint(1), self.uint(1)
        place = LOCATIONS.get(location & ~OVERLAY)
        if place is None:
            raise RouteError(f'未知の場所コードです: {location}')
        card = {'code': code, 'controller': controller, 'location': place, 'sequence': sequence}
        if location & OVERLAY:
            card['overlay'] = True
        if extra:
            value = self.uint({'description': 4, 'sum': 4, 'counter': 2, 'sub': 1}[extra])
            if extra == 'description':
                card['description'] = value
            elif extra == 'sub' and location & OVERLAY:
                card['overlay_sequence'] = value
        return card

    def cards(self, extra: Optional[str] = None) -> list[dict]:
        return [self.card(extra) for _ in range(self.uint(1))]


PROMPTS = {10: 'battle', 11: 'idle', 12: 'effect_yes_no', 13: 'yes_no', 14: 'option', 15: 'select_card', 16: 'chain', 18: 'place',
           19: 'position', 20: 'select_tribute', 22: 'counter', 23: 'select_sum', 24: 'disable_field', 25: 'sort',
           26: 'select_unselect', 140: 'announce_race', 141: 'announce_attribute', 142: 'announce_card', 143: 'announce_number'}


def parse_prompt(data: bytes) -> dict:
    r = Reader(data)
    message = r.uint(1)
    kind = PROMPTS.get(message)
    if kind is None:
        raise RouteError(f'未知の問い合わせです: MSG {message}')
    if kind == 'select_sum':
        r.uint(1)
    p: dict[str, Any] = {'kind': kind, 'message': message, 'player': r.uint(1)}
    if kind == 'idle':
        p['actions'] = [{'command': name, 'card': card, 'response': i << 16 | n} for n, name in enumerate(COMMANDS)
                        for i, card in enumerate(r.cards('description' if name == 'activate' else None))]
    elif kind == 'chain':
        count = r.uint(1)
        r.uint(9)
        p['cards'] = []
        for _ in range(count):
            r.uint(1)
            forced = r.uint(1)
            card = r.card('sub')
            p['cards'].append({**card, 'description': r.uint(4), 'forced': bool(forced)})
    elif kind in ('select_card', 'select_tribute'):
        p['cancelable'], p['min'], p['max'] = bool(r.uint(1)), r.uint(1), r.uint(1)
        p['cards'] = r.cards('sub')
    elif kind == 'select_unselect':
        p['finishable'], p['cancelable'], p['min'], p['max'] = bool(r.uint(1)), bool(r.uint(1)), r.uint(1), r.uint(1)
        p['cards'], p['selected'] = r.cards('sub'), r.cards('sub')
    elif kind == 'select_sum':
        p['sum'], p['min'], p['max'] = r.uint(4), r.uint(1), r.uint(1)
        p['mandatory'] = r.cards('sum')
        p['cards'] = r.cards('sum')
    elif kind in ('place', 'disable_field'):
        p['count'] = r.uint(1)
    elif kind == 'position':
        p['code'], p['choices'] = r.uint(4), r.uint(1)
    elif kind == 'effect_yes_no':
        p['card'], p['description'] = r.card('sub'), r.uint(4)
    elif kind == 'yes_no':
        p['description'] = r.uint(4)
    elif kind in ('option', 'announce_number'):
        p['values'] = [r.uint(4) for _ in range(r.uint(1))]
    elif kind == 'sort':
        p['cards'] = r.cards()
    elif kind == 'counter':
        p['counter'], p['count'] = r.uint(2), r.uint(2)
        p['cards'] = r.cards('counter')
    elif kind in ('announce_race', 'announce_attribute'):
        p['count'], p['choices'] = r.uint(1), r.uint(4)
    return p


QUERY_FIELDS = (0x1, 0x2, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200)


def parse_query(data: bytes) -> list[dict]:
    """ある場所のカードの一覧。空きゾーンは飛ばす。"""
    out, pos = [], 0
    while pos + 4 <= len(data):
        size = struct.unpack_from('<I', data, pos)[0]
        if size < 4 or pos + size > len(data):
            raise RouteError('エンジンの盤面データが壊れています')
        body, pos = Reader(data[pos + 4:pos + size]), pos + size
        if size == 4:
            continue
        flags = body.uint(4)
        values = {bit: body.uint(4) for bit in QUERY_FIELDS if flags & bit}
        where = values.get(0x2, 0)
        out.append({'code': values.get(0x1, 0), 'sequence': where >> 16 & 255, 'position': where >> 24 & 127,
                    'materials': [body.uint(4) for _ in range(body.uint(4))] if flags & 0x10000 else []})
    return out


def zone_index(location: str, sequence: int) -> int:
    """目標盤面のゾーン指定と同じ 0〜12 の番号（モンスター 0〜6、魔法罠 7〜11、フィールド 12）。"""
    return sequence if location == 'mzone' else 12 if sequence == 5 else 7 + sequence


def parse_board(raw: list[dict]) -> dict:
    sides = []
    for side in raw:
        piles = {name: parse_query(bytes.fromhex(data)) for name, data in side.items()}
        sides.append({
            'field': [{'code': c['code'], 'zone': zone_index(loc, c['sequence']), 'position': c['position'],
                       **({'materials': c['materials']} if c['materials'] else {})}
                      for loc in ('mzone', 'szone') for c in piles[loc]],
            **{name: [c['code'] for c in piles[name]] for name in ('hand', 'grave', 'removed')},
            'deck_count': len(piles['deck']), 'extra_count': len(piles['extra'])})
    sides[0]['deck_count'] = max(0, sides[0]['deck_count'] - DUMMY_DECK)
    return {'self': sides[0], 'opponent': sides[1]}


# --- 応答の意味づけ ---

def pick(values: list, index: int, what: str) -> Any:
    if not 0 <= index < len(values):
        raise RouteError(f'{what}の番号 {index} が範囲外です（候補 {len(values)} 個）')
    return values[index]


def interpret(prompt: dict, response: Any) -> dict:
    """問い合わせと応答の組を、対象のカードまで決まった操作にする。解釈できなければ RouteError。"""
    kind = prompt['kind']
    number = response if is_int(response) else None
    if kind == 'idle' and number is not None:
        for action in prompt['actions']:
            if action['response'] == number:
                return {'type': action['command'], 'card': action['card']}
        special = {6: 'to_battle_phase', 7: 'end_turn', 8: 'shuffle_hand'}.get(number)
        if special:
            return {'type': special}
    elif kind == 'battle' and number is not None:
        special = {2: 'to_main_phase_2', 3: 'end_turn'}.get(number)
        if special:
            return {'type': special}
    elif kind == 'chain' and number is not None:
        return {'type': 'pass'} if number == -1 else {'type': 'activate', 'card': pick(prompt['cards'], number, 'チェーン')}
    elif kind in ('select_card', 'select_tribute', 'select_unselect', 'select_sum'):
        if number == -1:
            return {'type': 'finish_selection' if prompt.get('finishable') else 'cancel_selection'}
        if number is None and response and response[0] == len(response) - 1:
            forced, chosen = prompt.get('mandatory', []), response[1:]
            # 合計を選ぶ問い合わせでは、必ず使うカードの分が先頭に入る（中身は読まれない）
            chosen = chosen[len(forced):]
            if len(response) - 1 < len(forced) or len(set(chosen)) != len(chosen):
                raise RouteError(f'選択の応答が不正です: {response}')
            count = len(prompt['cards'])
            picked = [pick(prompt['cards'] + prompt.get('selected', []), i, '選択') for i in chosen]
            action = {'type': 'select_cards', 'cards': picked}
            if forced:
                action['mandatory'] = forced
            if kind == 'select_unselect' and any(i >= count for i in chosen):
                action['type'] = 'unselect_cards'
            return action
    elif kind in ('place', 'disable_field') and number is None:
        if response and len(response) % 3 == 0 and len(response) // 3 == max(1, prompt['count']):
            places = []
            for controller, location, sequence in zip(*[iter(response)] * 3):
                name = LOCATIONS.get(location)
                if controller > 1 or name not in ('mzone', 'szone') or sequence > (6 if name == 'mzone' else 7):
                    raise RouteError(f'未知のゾーンです: {[controller, location, sequence]}')
                places.append({'controller': controller, 'location': name, 'sequence': sequence,
                               'zone': zone_index(name, sequence)})
            return {'type': 'select_place', 'places': places}
    elif kind == 'position' and number in POSITIONS:
        return {'type': 'select_position', 'code': prompt['code'], 'position': number}
    elif kind in ('yes_no', 'effect_yes_no') and number in (0, 1):
        return {'type': 'yes' if number else 'no', 'description': prompt['description'],
                **({'card': prompt['card']} if 'card' in prompt else {})}
    elif kind in ('option', 'announce_number') and number is not None:
        return {'type': 'select_option' if kind == 'option' else 'announce_number', 'index': number,
                'value': pick(prompt['values'], number, '選択肢')}
    elif kind == 'sort':
        if number == -1:
            return {'type': 'sort_default'}
        if number is None and sorted(response) == list(range(len(prompt['cards']))):
            return {'type': 'sort_cards', 'order': response, 'cards': prompt['cards']}
    elif kind == 'counter' and number is None and len(response) == 2 * len(prompt['cards']):
        return {'type': 'remove_counters', 'counter': prompt['counter'], 'cards': prompt['cards'],
                'counts': [response[i] | response[i + 1] << 8 for i in range(0, len(response), 2)]}
    elif kind in ('announce_race', 'announce_attribute', 'announce_card') and number is not None and number > 0:
        return {'type': kind, 'value': number}
    raise RouteError(f'問い合わせ {kind} に対する未知の応答です: {response!r}')


def effect_label(number: int) -> str:
    """エンジンが返す効果番号。1〜9 が①〜⑨、Ｐ効果は 16 を足した値、0 は番号のない効果。"""
    mark = '①②③④⑤⑥⑦⑧⑨'[number % 16 - 1] if 1 <= number % 16 <= 9 else f'番号{number}' if number else ''
    return f'Ｐ効果の{mark}' if number > 16 else mark


def card_place(card: dict) -> str:
    owner = '相手の' if card['controller'] else ''
    if card.get('overlay'):
        return f'{owner}X素材'
    if card['location'] in ('mzone', 'szone') and card['sequence'] <= 6:
        return owner + ZONES[zone_index(card['location'], card['sequence'])]
    return owner + LOCATION_NAMES[card['location']]


def head_title(action: dict, prompt: dict, before: dict, cards: Cards) -> Optional[str]:
    """新しい操作の始まりなら見出し、前の操作の続きなら None。"""
    kind = action['type']
    fixed = {'end_turn': 'ターンを終了', 'to_battle_phase': 'バトルフェイズへ', 'to_main_phase_2': 'メインフェイズ2へ'}.get(kind)
    if fixed:
        return fixed
    if kind not in COMMANDS:
        return None
    card = action['card']
    name = cards.name(card['code'])
    if kind != 'activate':
        return COMMAND_TITLES[kind].format(name)
    types = cards.types.get(card['code'], 0)
    if types & TYPE_PENDULUM and card['location'] == 'hand' and card.get('description') == DESC_PENDULUM_SCALE:
        return f'{name}をPゾーンに発動'
    face_up = card['location'] == 'szone' and any(
        c['zone'] == zone_index('szone', card['sequence']) and c['position'] & 5
        for c in before['opponent' if card['controller'] else 'self']['field'])
    if not types & TYPE_MONSTER and types & (TYPE_SPELL | TYPE_TRAP) and (
            card['location'] == 'hand' or card['location'] == 'szone' and not face_up):
        return f'{name}を発動'
    return f'{name}の効果を発動'


def detail_text(action: dict, prompt: dict, cards: Cards) -> Optional[str]:
    kind = action['type']

    def listed(items: list[dict]) -> str:
        return '、'.join(f'{cards.name(c["code"])}（{card_place(c)}）' for c in items)

    def described(value: int) -> str:
        text = cards.description(value)
        return f'『{text}』' if text else SYSTEM_TEXTS.get(value, f'説明番号 {value}')

    if kind == 'pass':
        return 'チェーンしない' if prompt['cards'] else None
    if kind in ('select_cards', 'unselect_cards'):
        text = ('選択：' if kind == 'select_cards' else '選択を外す：') + (listed(action['cards']) or 'なし')
        return text + (f'／必須：{listed(action["mandatory"])}' if action.get('mandatory') else '')
    if kind == 'select_place':
        return '場所：' + '、'.join(('相手の' if p['controller'] else '') + ZONES[p['zone']] for p in action['places'])
    if kind == 'select_position':
        return f'表示形式：{cards.name(action["code"])}を{POSITIONS[action["position"]]}'
    if kind in ('yes', 'no'):
        who = f'{cards.name(action["card"]["code"])}の効果：' if 'card' in action else ''
        return f'{who}{"はい" if kind == "yes" else "いいえ"}（{described(action["description"])}）'
    if kind == 'select_option':
        return f'選択肢{action["index"] + 1}：{described(action["value"])}'
    if kind == 'sort_cards':
        return f'並べ替え：{action["order"]}（{listed(action["cards"])}）'
    if kind == 'remove_counters':
        return '取り除くカウンター：' + '、'.join(f'{cards.name(c["code"])} {n}個' for c, n in zip(action['cards'], action['counts']) if n)
    if kind == 'announce_card':
        return f'宣言：{cards.name(action["value"])}'
    return {'finish_selection': '選択を終える', 'cancel_selection': '選択しない', 'sort_default': '並べ替えない',
            'shuffle_hand': '手札をシャッフル'}.get(kind) or f'宣言：{action["value"]}（{kind}）'


def annotate(value: Any, cards: Cards) -> Any:
    """JSON を人が読めるよう、code の隣に name を付ける。"""
    if isinstance(value, list):
        return [annotate(v, cards) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out[k] = annotate(v, cards)
            if k == 'code':
                out['name'] = cards.name(v)
        return out
    return value


def describe_trace(route: list, trace: dict, cards: Cards) -> dict:
    """再生の記録を、応答ごとの意味（responses）と、ひとまとまりの操作（steps）にする。"""
    board = parse_board(trace['initial'])
    out: dict[str, Any] = {'status': 'complete', 'initial_board': board, 'responses': [], 'steps': [], 'final_board': board}
    for i, response in enumerate(route):
        try:
            if i >= len(trace['steps']):
                raise RouteError('エンジンの再生がここまで届いていません')
            raw = trace['steps'][i]
            if raw['prompt'] is None:
                raise RouteError('エンジンが応答を求めていない時点で、手順が続いています')
            prompt = parse_prompt(bytes.fromhex(raw['prompt']))
            action = interpret(prompt, response)
            if not raw['accepted']:
                raise RouteError('エンジンがこの応答を受け付けませんでした')
        except RouteError as e:
            out.update(status='failed', error=f'応答 {i}（{response!r}）: {e}')
            break
        title = head_title(action, prompt, board, cards)
        text = title or detail_text(action, prompt, cards)
        if title or not out['steps']:
            head = action.get('card', {})
            out['steps'].append({'index': len(out['steps']) + 1, 'title': title or '（開始時の選択）', 'action': action['type'],
                                 'prompt': prompt['kind'], **({'card': head} if head else {}),
                                 'details': [], 'effects': [], 'responses': []})
        step = out['steps'][-1]
        step['responses'].append(i)
        if text and not title:
            step['details'].append(text)
        for code, number, user in raw['effects']:
            effect = {'code': code, 'number': number, 'label': effect_label(number), 'user': user}
            same = cards.canonical(user) == cards.canonical(step.get('card', {}).get('code', -1))
            if same and not step['effects'] and step['action'] in ('activate', 'special_summon'):
                # この操作そのものの効果。特殊召喚で番号が無いものは、召喚手順（素材を使う・自身の効果で出す）にあたる
                effect['role'] = 'activated' if step['action'] == 'activate' else 'after_summon' if number else 'summon_procedure'
                if step['title'].endswith('の効果を発動') and number:
                    name, label = cards.name(step['card']['code']), effect['label']
                    step['title'] = (f'{name}の{label}の効果を発動' if cards.canonical(code) == cards.canonical(user)
                                     else f'{name}（{cards.name(code)}の{label}）の効果を発動')
            if not any((e['code'], e['number']) == (code, number) for e in step['effects']):
                step['effects'].append(effect)
        board = parse_board(raw['board'])
        step['board'] = out['final_board'] = board
        candidates = {k: v for k, v in prompt.items() if k not in ('kind', 'message')}
        out['responses'].append({'index': i, 'step': step['index'], 'response': response, 'prompt': prompt['kind'],
                                 'message': prompt['message'], 'action': action, 'text': text, 'candidates': candidates})
    return out


def goal_reached(share: dict, board: dict, cards: Cards) -> bool:
    """サイトと同じ判定: 指定したカードが（ゾーン指定があればその場所に）そろっていればよい。余りは問わない。"""
    side = board['self']
    have = {**side, 'field': [c['code'] for c in side['field']]}
    for group in GROUPS:
        if group == 'field' and share['zones'] is not None:
            at = {c['zone']: cards.canonical(c['code']) for c in side['field']}
            if any(at.get(z) != cards.canonical(c) for z, c in zip(share['zones'], share['goal']['field'])):
                return False
        elif Counter(map(cards.canonical, share['goal'][group])) - Counter(map(cards.canonical, have[group])):
            return False
    return True


# --- エンジンの取得と再生 ---

def cache_root() -> Path:
    return Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'yugioh-ai' / 'board-sim'


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={'User-Agent': 'board-sim-decode'})
    with urllib.request.urlopen(request, timeout=60) as r:
        data = r.read(MAX_ENGINE_FILE + 1)
        expected = r.headers.get('Content-Length')
    if expected and len(data) != int(expected):
        raise OSError(f'途中で切れました: {url}')
    if len(data) > MAX_ENGINE_FILE:
        raise RouteError(f'エンジンのファイルが大きすぎます: {url}')
    return data


def ensure_engine(version: str, root: Path, offline: bool = False, get: Callable[[str], bytes] = download) -> Path:
    """URL の版のエンジンを root/<版>/ に用意する。版は URL 由来なので、パスに使う前に形を確かめる。"""
    if not re.fullmatch(r'\d{8}-[0-9a-f]{8}', version):
        raise RouteError(f'エンジンの版の書き方が未知です: {version!r}')
    folder = root / version
    if all((folder / f).is_file() for f in ENGINE_FILES):
        return folder
    if offline:
        raise RouteError(f'エンジン {version} が {root} にありません（--offline なので取得しません）')
    print(f'[board-sim-decode] エンジン {version} を {ENGINE_URL} から取得します', file=sys.stderr)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix='.part-') as temp:
            for f in ENGINE_FILES:
                (Path(temp) / f).write_bytes(get(f'{ENGINE_URL}/{version}/{f}'))
            folder.mkdir(exist_ok=True)
            for f in ENGINE_FILES:
                os.replace(Path(temp) / f, folder / f)
    except (OSError, http.client.HTTPException) as e:  # URLError・HTTPError は OSError の一種
        raise RouteError(f'エンジン {version} を取得できません: {e}') from e
    return folder


def load_ledger(folder: Path) -> list:
    try:
        return json.loads((folder / 'cards.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise RouteError(f'エンジンのカード台帳を読めません: {e}') from e


def engine_input(share: dict, cards: Cards) -> dict:
    """サイトと同じ積み方: 初手を抜いた残りデッキを並び順のまま使い、未実装カードは 0（不明なカード）にする。"""
    def piled(codes: list[int]) -> list[int]:
        return [c if c in cards.supported else 0 for c in map(cards.canonical, codes)]

    deck = [cards.canonical(c) for c in share['main']]
    for code in map(cards.canonical, share['hand']):
        if code not in deck:
            raise RouteError(f'初手の {cards.name(code)} がメインデッキにありません')
        deck.remove(code)
    return {'deck': piled(deck), 'hand': piled(share['hand']), 'extra': piled(share['extra']), 'route': share['route']}


def run_engine(folder: Path, payload: dict) -> dict:
    node = shutil.which('node')
    if not node:
        raise RouteError('手順の再生に必要な Node.js（node）がありません')
    # サイトから取得したコードを動かすので、読めるファイルを絞り、書き込みと子プロセスを禁じる（--permission は Node 22.13 以降。通信は制限されない）
    flags = ['--permission', f'--allow-fs-read={folder.resolve()}', f'--allow-fs-read={REPLAY}']
    try:
        done = subprocess.run([node, *flags, str(REPLAY), str(folder.resolve())], input=json.dumps(payload), capture_output=True,
                              text=True, encoding='utf-8', timeout=120, env={'PATH': os.environ.get('PATH', '')})
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RouteError(f'エンジンを動かせません: {e}') from e
    if done.returncode:
        raise RouteError(f'エンジンの再生が失敗しました（終了コード {done.returncode}）: {done.stderr.strip()[-800:]}')
    return json.loads(done.stdout)


# --- 出力 ---

def question_warnings(share: dict, cards: Cards) -> list[str]:
    out = []
    if share['memo']:
        out.append(f'要素 2（通常は空文字列）に値があります: {share["memo"]!r}')
    main, extra = (Counter(map(cards.canonical, share[k])) for k in ('main', 'extra'))
    if len(share['main']) != 40:
        out.append(f'メインデッキが {len(share["main"])} 枚です')
    if Counter(map(cards.canonical, share['hand'])) - main:
        out.append('初手にメインデッキに無いカードがあります')
    if Counter(cards.canonical(c) for g in GROUPS for c in share['goal'][g]) - (main + extra):
        out.append('目標盤面にデッキに無いカードがあります')
    unknown = sorted({c for k in ('main', 'extra') for c in share[k] if not cards.known(c)})
    if unknown:
        out.append(f'カード名が分からないので番号で表示します: {", ".join(map(str, unknown))}')
    return out


def to_json(share: dict, route: dict, cards: Cards, warnings: list[str]) -> dict:
    def listed(codes: list[int]) -> list[dict]:
        return [{'code': c, 'name': cards.name(c)} for c in codes]

    goal: dict[str, Any] = {g: listed(share['goal'][g]) for g in GROUPS}
    for card, zone in zip(goal['field'], share['zones'] or []):
        card.update(zone=zone, zone_name=ZONES[zone])
    return {'schema': SCHEMA, 'format_version': FORMAT_VERSION, 'engine_version': share['engine_version'], 'memo': share['memo'],
            'deck': {'main': listed(share['main']), 'extra': listed(share['extra'])}, 'hand': listed(share['hand']),
            'goal': {**goal, 'zones_specified': share['zones'] is not None},
            'route': {'raw': share['route'], **annotate(route, cards)}, 'warnings': warnings}


def to_ydk(share: dict) -> str:
    return '\n'.join(['#created by board_sim_decode', '#main', *map(str, share['main']), '#extra', *map(str, share['extra']),
                      '!side', ''])


def to_text(share: dict, route: dict, cards: Cards) -> str:
    def counted(codes: list[int]) -> list[str]:
        return [f'  {n} {cards.name(c)} [{c}]' for c, n in Counter(codes).items()]

    lines = [f'エンジンの版: {share["engine_version"]}', '', f'■ メインデッキ {len(share["main"])}枚', *counted(share['main']),
             '', f'■ EXデッキ {len(share["extra"])}枚', *counted(share['extra']),
             '', f'■ 初手 {len(share["hand"])}枚', *counted(share['hand']),
             '', '■ 目標盤面（' + ('フィールドはゾーンまで指定' if share['zones'] is not None else 'フィールドのゾーンは自由')
             + '。ほかのカードが残ってもよい）']
    for group in GROUPS:
        codes = share['goal'][group]
        if not codes:
            continue
        lines.append(f'  {GROUP_NAMES[group]}:')
        if group == 'field' and share['zones'] is not None:
            lines += [f'    {ZONES[z]}: {cards.name(c)} [{c}]' for c, z in zip(codes, share['zones'])]
        else:
            lines += ['  ' + line for line in counted(codes)]
    lines.append('')
    status = route['status']
    if status == 'none':
        return '\n'.join([*lines, '■ 展開手順: この URL には入っていません', ''])
    lines.append(f'■ 展開手順（応答 {len(share["route"])} 個）')
    if status in ('skipped', 'unresolved'):
        why = '--no-replay' if status == 'skipped' else route['error']
        return '\n'.join([*lines, f'  意味は復元していません（{why}）。生の応答列:', f'  {json.dumps(share["route"])}', ''])
    for step in route['steps']:
        lines.append(f'{step["index"]:3}. {step["title"]}' + (f'  ← {card_place(step["card"])}' if 'card' in step else ''))
        lines += [f'       {d}' for d in step['details']]
        others = [f'{cards.name(e["code"])}{"の" + e["label"] if e["label"] else ""}' for e in step['effects']
                  if e.get('role') not in ('activated', 'summon_procedure')]
        if others:
            lines.append(f'       適用された効果：{"、".join(others)}')
    if status == 'failed':
        return '\n'.join([*lines, f'  ★ここで復元が止まりました: {route["error"]}', ''])
    side = route['final_board']['self']
    lines += ['', f'■ 最終盤面（目標盤面に{"到達" if route["goal_reached"] else "★未到達"}）']
    for c in side['field']:
        materials = f'（X素材: {"、".join(map(cards.name, c["materials"]))}）' if c.get('materials') else ''
        lines.append(f'  {ZONES[c["zone"]]}: {cards.name(c["code"])} {"" if c["zone"] > 6 and c["position"] & 5 else POSITIONS.get(c["position"], "") if c["zone"] < 7 else "セット"}{materials}'.rstrip())
    for group in GROUPS[1:]:
        lines.append(f'  {GROUP_NAMES[group]}: {"、".join(map(cards.name, side[group])) or "なし"}')
    return '\n'.join([*lines, f'  残りデッキ {side["deck_count"]}枚、EXデッキ {side["extra_count"]}枚', ''])


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('share', help='結果 URL 全体、または d= の文字列')
    form = parser.add_mutually_exclusive_group()
    form.add_argument('--json', action='store_true', help='構造化 JSON を出力する')
    form.add_argument('--ydk', action='store_true', help='デッキを .ydk 形式で出力する（手順は読まない）')
    parser.add_argument('--cdb', metavar='PATH', help='カード名に使う cards.cdb（既定: 自動で探す）')
    parser.add_argument('--engine-dir', metavar='DIR', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    parser.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    parser.add_argument('--no-replay', action='store_true', help='手順の意味を復元せず、生の応答列だけを出す')
    args = parser.parse_args(argv)

    def warn(message: str) -> None:
        print(f'[board-sim-decode] 警告: {message}', file=sys.stderr)

    try:
        share = decode_share(args.share)
        if args.ydk:
            sys.stdout.write(to_ydk(share))
            return 0
        cdb = find_cdb(args.cdb)
        cards = Cards(cdb)
    except (ShareError, sqlite3.Error) as e:
        print(f'[board-sim-decode] エラー: {e}', file=sys.stderr)
        return 2

    if share['route'] is None:
        route: dict[str, Any] = {'status': 'none'}
    elif args.no_replay:
        route = {'status': 'skipped'}
    else:
        try:
            folder = ensure_engine(share['engine_version'], args.engine_dir or cache_root(), args.offline)
            cards = Cards(cdb, load_ledger(folder))
            route = describe_trace(share['route'], run_engine(folder, engine_input(share, cards)), cards)
            route['goal_reached'] = route['status'] == 'complete' and goal_reached(share, route['final_board'], cards)
        except RouteError as e:
            route = {'status': 'unresolved', 'error': str(e)}

    warnings = question_warnings(share, cards)
    if route['status'] in ('failed', 'unresolved'):
        warnings.append(f'手順を復元できませんでした: {route["error"]}')
    elif route['status'] == 'complete' and not route['goal_reached']:
        warnings.append('手順は最後まで再生できましたが、目標盤面を満たしていません')
    for w in warnings:
        warn(w)
    if args.json:
        print(json.dumps(to_json(share, route, cards, warnings), ensure_ascii=False, indent=1))
    else:
        sys.stdout.write(to_text(share, route, cards))
    return 3 if route['status'] in ('failed', 'unresolved') else 0


if __name__ == '__main__':
    raise SystemExit(main())
