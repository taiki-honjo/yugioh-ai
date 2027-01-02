#!/usr/bin/env python3
"""「遊戯王盤面シミュレーター」の共有 URL（?d=...）から、デッキ・初手・目標盤面・操作手順を復元する。

  python3 scripts/board_sim_decode.py 'https://yazirusis.com/yugioh_board_sim/index.html?d=...#result'
  python3 scripts/board_sim_decode.py --json 'd=...'          # 対戦エンジンでの自動再現に渡す JSON
  python3 scripts/board_sim_decode.py --ydk '...' > deck.ydk   # デッキだけ

手順は「エンジンの問い合わせに何と答えたか」の数字の列で、数字の意味は問い合わせの種類で変わる（1 が「はい」にも「特殊召喚」にもなる）。
そのため、URL に書かれた版のエンジン（WASM）を Node.js で再生し、各時点の問い合わせと突き合わせて意味を決める。
エンジンはサイトから取得して ~/.cache に置く。Python 側は標準ライブラリだけで動く。形式の説明は docs/board-sim-share-format.md。
逆向き（デッキ・初手・目標盤面から URL を作る）は encode_share() と share_url()。

終了コード: 0=成功、2=入力が壊れている・未知の形式、3=デッキ等は読めたが手順を最後まで復元できなかった。
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Optional
import urllib.parse
import urllib.request
import zlib

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get('YGO_ASSET_ROOT') or '/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
CDB = 'duel_arena/card_data/ja-latest-cards.cdb'
ENGINE_HOST = 'yazirusis.com'
ENGINE_URL = f'https://{ENGINE_HOST}/sim'
ENGINE_FILES = ('search_engine.mjs', 'search_engine.wasm', 'defs.bin', 'cards.json')
# 公開サンプルの再生で確かめた版の SHA-256。ここに無い版のコードは、明示的に許可されない限り取得も実行もしない
ENGINE_SHA256 = {
    '20261229-e1b38a13': {
        'search_engine.mjs': '6260ed17f48d3f4d0532a58646388d2cc1c44b653239ac91e238041cc43510c6',
        'search_engine.wasm': 'cc492db2e5dc0cc498753df053e479ba7c369d09b17d13152fb111fc9bdfb555',
        'defs.bin': '3fa9397016befd77765601f360d4d750db5acb80e408f8e9aa4a45cc2dbe4dcf',
        'cards.json': '87f995c1908c60523703592e3ad6399b6d689905002bc6e30e17bc3a7d373e1a',
    },
    '20261231-9312ea5b': {
        'search_engine.mjs': '97c71aefd5b94c748388614ebb5faffcdf1af7598ae13f9f1740250f6f1d1ea5',
        'search_engine.wasm': 'b8f7e51e4e9be4cdd67f490f1d7fedad04001a11f7c49985b2aedecc70ea568a',
        'defs.bin': '62b5a501975e6a68aa953c99989f7e766996825041b1e6b45faa79bf1a67bed9',
        'cards.json': '1fc12998466debef4eb3d11d8b7332b681930db2a490ba57ec740b8c2477c108',
    },
}
REPLAY = Path(__file__).with_name('board_sim_replay.mjs')

LATEST_ENGINE = '20261231-9312ea5b'  # 手順なしの URL を作るときに書く版（登録済みの中で最新）
SHARE_URL = f'https://{ENGINE_HOST}/yugioh_board_sim/index.html'

FORMAT_VERSION = 1
SCHEMA = 'board-sim-decode/1'
MAX_RAW = 1 << 20  # 展開後の上限（実物は 1 KB 以下）
MAX_ENGINE_FILE = 64 << 20
MAX_MAIN, MAX_EXTRA, MAX_COPIES = 60, 15, 3  # 共有データを作るときの上限
MAX_RESPONSES = 1000  # 公開サンプルの最大は 124（board_sim_replay.mjs と同じ）
MAX_STDOUT = 16 << 20
MAX_STDERR = 1 << 20
REPLAY_TIMEOUT = 120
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
BATTLE_COMMANDS = ('activate', 'attack')
COMMAND_TITLES = {'attack': '{}で攻撃', 'summon': '{}を召喚', 'special_summon': '{}を特殊召喚', 'change_position': '{}の表示形式を変更',
                  'set_monster': '{}をセット', 'set_spell_trap': '{}をセット'}
TYPE_MONSTER, TYPE_SPELL, TYPE_TRAP, TYPE_PENDULUM = 1, 2, 4, 0x1000000
DESC_PENDULUM_SCALE = 1160  # 「Pゾーンに置く」を表すシステム文字列
SYSTEM_TEXTS = {0: '効果を発動するか', 200: '効果を発動するか', 221: '効果を発動するか'}  # カードの文面ではない説明番号（0 は文面なし）


class ShareError(ValueError):
    """入力が壊れている、または知らない形式。"""


class RouteError(RuntimeError):
    """デッキなどは読めたが、手順を復元できない。"""


class EngineUnavailable(RouteError):
    """入力によらず、この環境ではエンジンを動かせない（ファイルが無い・SHA-256 の不一致・Node.js や bwrap が無い）。"""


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
    is_url = '?' in text or '://' in text
    if is_url:
        text = text.partition('?')[2]
    if is_url or '=' in text.rstrip('='):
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


def check_zones(zones: Any, field: list[int]) -> None:
    if zones is not None and (not is_codes(zones) or len(zones) != len(field) or len(set(zones)) != len(zones) or any(z > 12 for z in zones)):
        raise ShareError('目標盤面のゾーン指定が、フィールドのカードと 1 対 1 に対応していません')


def check_route(route: Any) -> None:
    """要素は整数かバイト列（整数の配列）だけで、それより深い入れ子や循環は通らない。値は repr しない（深い入れ子で落ちる）。"""
    if route is None:
        return
    if not isinstance(route, list):
        raise ShareError('要素 7（手順）が配列ではありません')
    for i, r in enumerate(route):
        if not (is_int(r) and -2**31 <= r < 2**31) and not (is_codes(r) and all(v < 256 for v in r)):
            raise ShareError(f'手順の {i} 番目が、32 ビットの整数でもバイト列でもありません（{type(r).__name__}）')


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
    check_zones(zones, goal[0])
    check_route(route)
    return {'engine_version': engine, 'memo': memo, 'main': main, 'extra': extra, 'hand': hand,
            'goal': dict(zip(GROUPS, goal)), 'zones': zones, 'route': route}


# --- 逆向き: MessagePack → raw deflate → base64url ---

def pack_msgpack(value: Any) -> bytes:
    """共有データに出てくる型（None・整数・文字列・配列）だけを、いちばん短い形で書く（サイトの書き方と同じ）。"""
    def sized(size: int, short: int, limit: int, tags: dict[int, int]) -> bytes:
        if size < limit:
            return bytes([short | size])
        width = next(w for w in tags if size < 1 << 8 * w)
        return bytes([tags[width]]) + size.to_bytes(width, 'big')

    if value is None:
        return b'\xc0'
    if is_int(value):
        if 0 <= value < 128:
            return bytes([value])
        if -32 <= value < 0:
            return bytes([value + 256])
        for i, width in enumerate((1, 2, 4, 8)):
            if 0 <= value < 1 << 8 * width:
                return bytes([0xcc + i]) + value.to_bytes(width, 'big')
            if -(1 << 8 * width - 1) <= value < 0:
                return bytes([0xd0 + i]) + value.to_bytes(width, 'big', signed=True)
    if isinstance(value, str):
        try:
            raw = value.encode('utf-8')
        except UnicodeEncodeError as e:
            raise ShareError(f'文字列を UTF-8 にできません: {e}') from e
        return sized(len(raw), 0xa0, 32, {1: 0xd9, 2: 0xda, 4: 0xdb}) + raw
    if isinstance(value, list):
        return sized(len(value), 0x90, 16, {2: 0xdc, 4: 0xdd}) + b''.join(map(pack_msgpack, value))
    raise ShareError(f'共有データに書けない値です: {value!r:.80}')


def encode_share(share: dict, canonical: Callable[[int], int] = lambda code: code) -> str:
    """decode_share() と同じ形の辞書から d= の値を作る。route が None なら手順なし（サイトに探索させる問題）の URL になる。

    カードの並び・重複・ゾーンの指定はそのまま書く。サイトで解けない問題（上限を超えるデッキ、デッキに無い初手や目標、空の目標）は
    ShareError。canonical はイラスト違いを同じカードとして数えるための関数（既定は番号どおり）。"""
    if not isinstance(share, dict) or not all(isinstance(k, str) for k in share):
        raise ShareError('共有データが、項目名を文字列で書いた辞書ではありません')
    unknown = share.keys() - {'engine_version', 'memo', 'main', 'extra', 'hand', 'goal', 'zones', 'route'}
    if unknown or not {'main', 'extra', 'hand', 'goal'} <= share.keys():
        raise ShareError(f'共有データの項目が違います: {sorted(share)}')
    main, extra, hand, goal, zones = (share.get(k) for k in ('main', 'extra', 'hand', 'goal', 'zones'))
    if not isinstance(goal, dict) or set(goal) != set(GROUPS):
        raise ShareError(f'目標盤面の項目が {"、".join(GROUPS)} ではありません')
    for label, codes in (('メイン', main), ('EX', extra), ('初手', hand), *((f'目標盤面の{GROUP_NAMES[g]}', goal[g]) for g in GROUPS)):
        if not is_codes(codes) or not all(map(is_u32, codes)) or 0 in codes:
            raise ShareError(f'{label}が、1 以上のカード番号の配列ではありません')
    check_zones(zones, goal['field'])
    check_route(share.get('route'))
    if not 1 <= len(main) <= MAX_MAIN:
        raise ShareError(f'メインデッキが 1〜{MAX_MAIN} 枚ではありません: {len(main)} 枚')
    if len(extra) > MAX_EXTRA:
        raise ShareError(f'EXデッキが {MAX_EXTRA} 枚を超えています: {len(extra)} 枚')
    if not hand:
        raise ShareError('初手が空です')
    if not any(goal.values()):
        raise ShareError('目標盤面が空です')
    deck = Counter(map(canonical, [*main, *extra]))
    for label, over in (
            (f'同名カードが {MAX_COPIES} 枚を超えています', [c for c, n in deck.items() if n > MAX_COPIES]),
            ('初手に、メインデッキの枚数を超えるカードがあります', Counter(map(canonical, hand)) - Counter(map(canonical, main))),
            ('目標盤面に、デッキの枚数を超えるカードがあります', Counter(canonical(c) for g in GROUPS for c in goal[g]) - deck)):
        if over:
            raise ShareError(f'{label}: {sorted(over)}')
    version, memo, route = share.get('engine_version', LATEST_ENGINE), share.get('memo', ''), share.get('route')
    if not isinstance(version, str) or not re.fullmatch(r'[0-9]{8}-[0-9a-f]{8}', version, re.ASCII):
        raise ShareError(f'エンジンの版の書き方が未知です: {repr(version[:80]) if isinstance(version, str) else type(version).__name__}')
    if not isinstance(memo, str):
        raise ShareError(f'予備の文字列が文字列ではありません（{type(memo).__name__}）')
    raw = pack_msgpack([FORMAT_VERSION, version, memo, main, extra, hand,
                        [*(goal[g] for g in GROUPS), *([zones] if zones is not None else [])], route])
    deflater = zlib.compressobj(9, zlib.DEFLATED, -15)
    data = base64.urlsafe_b64encode(deflater.compress(raw) + deflater.flush()).decode().rstrip('=')
    # 書いたものが同じ内容に戻ることを確かめる
    want = {'engine_version': version, 'memo': memo, 'main': main, 'extra': extra, 'hand': hand, 'goal': goal, 'zones': zones, 'route': route}
    if decode_share(data) != want:
        raise ShareError('書き出した共有データが、元の内容に戻りません')
    return data


def share_url(share: dict, canonical: Callable[[int], int] = lambda code: code) -> str:
    return f'{SHARE_URL}?d={encode_share(share, canonical)}'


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
        if not p:
            continue
        try:
            if Path(p).is_file() and Path(p).stat().st_size:
                return Path(p)
        except PermissionError:
            continue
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
        """extra: description(u32) / sum(u32) / counter(u16) / direct_attack(u8) / sub(u8: 表示形式・X素材の番号・リリース数)"""
        code, controller, location, sequence = self.uint(4), self.uint(1), self.uint(1), self.uint(1)
        if controller > 1:
            raise RouteError(f'カードのコントローラーが不正です: {controller}')
        place = LOCATIONS.get(location & ~OVERLAY)
        if place is None:
            raise RouteError(f'未知の場所コードです: {location}')
        if place in ('mzone', 'szone'):
            zone_index(place, sequence)
        card = {'code': code, 'controller': controller, 'location': place, 'sequence': sequence}
        if location & OVERLAY:
            card['overlay'] = True
        if extra:
            value = self.uint({'description': 4, 'sum': 4, 'counter': 2, 'direct_attack': 1, 'sub': 1}[extra])
            if extra in ('description', 'sum', 'counter'):
                card[extra] = value
            elif extra == 'direct_attack':
                card[extra] = bool(value)
            elif extra == 'sub' and location & OVERLAY:
                card['overlay_sequence'] = value
        return card

    def cards(self, extra: Optional[str] = None) -> list[dict]:
        return [self.card(extra) for _ in range(self.uint(1))]


PROMPTS = {10: 'battle', 11: 'idle', 12: 'effect_yes_no', 13: 'yes_no', 14: 'option', 15: 'select_card', 16: 'chain', 18: 'place',
           19: 'position', 20: 'select_tribute', 22: 'counter', 23: 'select_sum', 24: 'disable_field', 25: 'sort',
           26: 'select_unselect', 140: 'announce_race', 141: 'announce_attribute', 142: 'announce_card', 143: 'announce_number'}


def open_places(mask: int, player: int) -> list[dict]:
    """場所を選ぶ問い合わせの、選べるゾーン。マスクは立っているビットが選べない側で、下位 16 ビットが問い合わせを受けた本人、
    上位が相手。それぞれ 0〜6 がモンスター、8〜13 が魔法罠（13 はフィールド）。14・15（旧ルールのＰゾーン）は扱わない。"""
    return [{'controller': controller, 'location': location, 'sequence': sequence, 'zone': zone_index(location, sequence)}
            for controller in (player, 1 - player) for location, count, shift in (('mzone', 7, 0), ('szone', 6, 8))
            for sequence in range(count) if not mask >> (sequence + shift + (0 if controller == player else 16)) & 1]


def parse_prompt(data: bytes) -> dict:
    r = Reader(data)
    message = r.uint(1)
    kind = PROMPTS.get(message)
    if kind is None:
        raise RouteError(f'未知の問い合わせです: MSG {message}')
    mode = r.uint(1) if kind == 'select_sum' else None
    p: dict[str, Any] = {'kind': kind, 'message': message, 'player': r.uint(1)}
    if p['player'] > 1:
        raise RouteError(f'問い合わせ {kind} のプレイヤーが不正です: {p["player"]}')
    if kind == 'battle':
        p['actions'] = [{'command': name, 'card': card, 'response': i << 16 | n} for n, name in enumerate(BATTLE_COMMANDS)
                        for i, card in enumerate(r.cards('description' if name == 'activate' else 'direct_attack'))]
        p['can_main_phase_2'], p['can_end_turn'] = bool(r.uint(1)), bool(r.uint(1))
    elif kind == 'idle':
        p['actions'] = [{'command': name, 'card': card, 'response': i << 16 | n} for n, name in enumerate(COMMANDS)
                        for i, card in enumerate(r.cards('description' if name == 'activate' else None))]
        p['can_battle_phase'], p['can_end_turn'], p['can_shuffle_hand'] = bool(r.uint(1)), bool(r.uint(1)), bool(r.uint(1))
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
        p['mode'] = mode
        p['sum'], p['min'], p['max'] = r.uint(4), r.uint(1), r.uint(1)
        p['mandatory'] = r.cards('sum')
        p['cards'] = r.cards('sum')
    elif kind in ('place', 'disable_field'):
        p['count'], p['unavailable_mask'] = r.uint(1), r.uint(4)
        p['places'] = open_places(p['unavailable_mask'], p['player'])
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


QUERY_U32_PRE = (0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000)
QUERY_KNOWN_MASK = sum(QUERY_U32_PRE) | 0x8000 | 0x10000 | 0x20000 | 0x40000 | 0x80000 | 0x200000 | 0x400000 | 0x800000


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
        if flags & ~QUERY_KNOWN_MASK or not (flags & 0x1) or not (flags & 0x2):
            raise RouteError('エンジンの盤面レコードが壊れています')
        values = {bit: body.uint(4) for bit in QUERY_U32_PRE if flags & bit}
        if flags & 0x8000:
            for _ in range(body.uint(4)):
                body.uint(4)
        materials = [body.uint(4) for _ in range(body.uint(4))] if flags & 0x10000 else []
        if flags & 0x20000:
            for _ in range(body.uint(4)):
                body.uint(4)
        for bit in (0x40000, 0x80000, 0x200000, 0x400000):
            if flags & bit:
                body.uint(4)
        if flags & 0x800000:
            body.uint(4)
            body.uint(4)
        if body.pos != len(body.data):
            raise RouteError('エンジンの盤面レコードが壊れています')
        where = values[0x2]
        out.append({'code': values[0x1], 'sequence': where >> 16 & 255, 'position': where >> 24 & 127,
                    'materials': materials})
    if pos != len(data):
        raise RouteError('エンジンの盤面データの後ろに余分なデータがあります')
    return out


def zone_index(location: str, sequence: int) -> int:
    """目標盤面のゾーン指定と同じ 0〜12 の番号（モンスター 0〜6、魔法罠 7〜11、フィールド 12）。

    魔法罠の列 6・7 は旧ルールのＰゾーンで、このサイトの形式には対応する番号が無い。"""
    if sequence > (6 if location == 'mzone' else 5):
        raise RouteError(f'未対応の列です: {LOCATION_NAMES[location]}の {sequence}')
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
    if kind in ('idle', 'battle') and number is not None:
        for action in prompt['actions']:
            if action['response'] == number:
                return {'type': action['command'], 'card': action['card']}
        special = {'idle': {6: ('to_battle_phase', 'can_battle_phase'), 7: ('end_turn', 'can_end_turn'), 8: ('shuffle_hand', 'can_shuffle_hand')},
                   'battle': {2: ('to_main_phase_2', 'can_main_phase_2'), 3: ('end_turn', 'can_end_turn')}}[kind].get(number)
        if special and prompt[special[1]]:
            return {'type': special[0]}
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
            places, seen = [], set()
            for controller, location, sequence in zip(*[iter(response)] * 3):
                name = LOCATIONS.get(location)
                if controller > 1 or name not in ('mzone', 'szone'):
                    raise RouteError(f'未知のゾーンです: {[controller, location, sequence]}')
                key = (controller, name, sequence)
                if key in seen:
                    raise RouteError(f'同じゾーンが重複しています: {[controller, location, sequence]}')
                seen.add(key)
                place = {'controller': controller, 'location': name, 'sequence': sequence, 'zone': zone_index(name, sequence)}
                if place not in prompt['places']:
                    raise RouteError(f'選べないゾーンです: {[controller, location, sequence]}')
                places.append(place)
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
    if card['location'] in ('mzone', 'szone'):
        return owner + ZONES[zone_index(card['location'], card['sequence'])]
    return owner + LOCATION_NAMES[card['location']]


def head_title(action: dict, prompt: dict, before: dict, cards: Cards) -> Optional[str]:
    """新しい操作の始まりなら見出し、前の操作の続きなら None。"""
    kind = action['type']
    fixed = {'end_turn': 'ターンを終了', 'to_battle_phase': 'バトルフェイズへ', 'to_main_phase_2': 'メインフェイズ2へ'}.get(kind)
    if fixed:
        return fixed
    if kind != 'activate' and kind not in COMMAND_TITLES:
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
            after = parse_board(raw['board'])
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
        board = after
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


def check_origin(url: str) -> None:
    try:
        parts = urllib.parse.urlsplit(url)
        allowed = (parts.scheme, parts.netloc) in (('https', ENGINE_HOST), ('https', f'{ENGINE_HOST}:443'))
    except ValueError:
        allowed = False
    if not allowed:
        raise RouteError(f'エンジンの取得先が https://{ENGINE_HOST}/ ではありません: {url}')


class SameOriginRedirect(urllib.request.HTTPRedirectHandler):
    """同じ HTTPS オリジンの中のリダイレクトだけに従う。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        check_origin(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str) -> bytes:
    check_origin(url)
    request = urllib.request.Request(url, headers={'User-Agent': 'board-sim-decode'})
    with urllib.request.build_opener(SameOriginRedirect).open(request, timeout=60) as r:
        length = r.headers.get('Content-Length')
        if length is not None and not re.fullmatch(r'[ \t]*[0-9]{1,18}[ \t]*', length, re.ASCII):
            raise RouteError(f'Content-Length が不正です（{length[:40]!r}）: {url}')
        expected = None if length is None else int(length)
        if expected is not None and expected > MAX_ENGINE_FILE:
            raise RouteError(f'エンジンのファイルが大きすぎます: {url}')
        data = r.read(MAX_ENGINE_FILE + 1)
    if len(data) > MAX_ENGINE_FILE:
        raise RouteError(f'エンジンのファイルが大きすぎます: {url}')
    if expected is not None and len(data) != expected:
        raise RouteError(f'途中で切れました（{len(data)} / {expected} バイト）: {url}')
    return data


def verify_engine(folder: Path, version: str) -> dict[str, bytes]:
    """4 ファイルがそろい、登録済みの版なら SHA-256 も一致することを確かめ、検証済みバイト列を返す。"""
    known = ENGINE_SHA256.get(version)
    blobs: dict[str, bytes] = {}
    for name in ENGINE_FILES:
        path = folder / name
        try:
            if not path.is_file():
                raise RouteError(f'エンジン {version} の {name} がありません（{folder} を消すと取得し直します）')
            if path.stat().st_size > MAX_ENGINE_FILE:
                raise RouteError(f'エンジン {version} の {name} が大きすぎます')
            with path.open('rb') as f:
                data = f.read(MAX_ENGINE_FILE + 1)
            if len(data) > MAX_ENGINE_FILE:
                raise RouteError(f'エンジン {version} の {name} が大きすぎます')
            if known:
                actual = hashlib.sha256(data).hexdigest()
                if actual != known[name]:
                    raise RouteError(f'エンジン {version} の {name} の SHA-256 が登録値と違います（{actual}）。'
                                     f'キャッシュが壊れた場合は {folder} を消すと取得し直します')
            blobs[name] = data
        except OSError as e:
            raise RouteError(f'エンジン {version} の {name} を読めません: {e}') from e
    return blobs


def ensure_engine(version: str, root: Path, offline: bool = False, get: Callable[[str], bytes] = download,
                  allow_unverified: bool = False) -> Path:
    """URL の版のエンジンを root/<版>/ に用意する。版は URL 由来なので、パスに使う前に形を確かめる。

    キャッシュも毎回検証する。取得したものは一時フォルダで 4 ファイルとも検証してから、フォルダごと改名して公開する。"""
    if not re.fullmatch(r'[0-9]{8}-[0-9a-f]{8}', version, re.ASCII):
        raise RouteError(f'エンジンの版の書き方が未知です: {version!r}')
    if version not in ENGINE_SHA256:
        if not allow_unverified:
            raise RouteError(f'エンジン {version} は SHA-256 が登録されていない版なので動かしません'
                             '（サイトのコードを信頼して動かす場合だけ --allow-unverified-engine を付ける）')
        print(f'[board-sim-decode] 警告: エンジン {version} は未登録の版で、SHA-256 を検証していません', file=sys.stderr)
    folder = root / version
    if os.path.lexists(folder):
        verify_engine(folder, version)
        return folder
    if offline:
        raise RouteError(f'エンジン {version} が {root} にありません（--offline なので取得しません）')
    print(f'[board-sim-decode] エンジン {version} を {ENGINE_URL} から取得します', file=sys.stderr)
    try:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix='.part-') as temp:
            part = Path(temp) / version
            part.mkdir()
            for f in ENGINE_FILES:
                (part / f).write_bytes(get(f'{ENGINE_URL}/{version}/{f}'))
            verify_engine(part, version)
            try:
                part.rename(folder)
            except OSError:
                if not folder.is_dir():
                    raise
                verify_engine(folder, version)  # 同時に動いた別のプロセスが先に公開した
    except (OSError, ValueError, http.client.HTTPException) as e:  # URLError・HTTPError は OSError の一種
        raise RouteError(f'エンジン {version} を取得できません: {e}') from e
    return folder


def is_u32(value: Any) -> bool:
    return is_int(value) and 0 <= value < 1 << 32


def load_ledger(folder: Path) -> list:
    try:
        data = (folder / 'cards.json').read_bytes()
    except OSError as e:
        raise RouteError(f'エンジンのカード台帳を読めません: {e}') from e
    return parse_ledger(data)


def parse_ledger(data: bytes) -> list:
    """サイトのカード台帳（cards.json の中身）。[カード番号, 同名扱いの元, 種類, 名前, 実装済みか(0/1)] の配列。"""
    try:
        rows = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError) as e:
        raise RouteError(f'エンジンのカード台帳を読めません: {e}') from e
    if not isinstance(rows, list) or not rows:
        raise RouteError('エンジンのカード台帳が、空でない配列ではありません')
    for i, row in enumerate(rows):
        if not (isinstance(row, list) and len(row) == 5 and all(map(is_u32, row[:3])) and isinstance(row[3], str)
                and not re.search('[\ud800-\udfff]', row[3]) and is_int(row[4]) and row[4] in (0, 1)):
            raise RouteError(f'エンジンのカード台帳の {i} 行目が不正です: {row!r:.200}')
    return rows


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


def sandbox_commands(node: str, folder: Path, script: Path = REPLAY) -> list[list[str]]:
    """通信とホストの UNIX ソケットを OS レベルで断つ起動のしかた（bwrap のみ）。"""
    # bwrap は必要なファイルだけを見せるので、/run や他パスの UNIX ソケット（ネットワーク名前空間では隔離されない）にも届かない
    shown = [x for path in ('/usr', '/lib', '/lib64', '/etc/ld.so.cache') for x in ('--ro-bind-try', path, path)]
    shown += [x for path in (node, str(folder), str(script)) for x in ('--ro-bind', path, path)]
    return [['bwrap', '--unshare-all', '--die-with-parent', *shown, '--proc', '/proc', '--dev', '/dev', '--']]


def find_sandbox(node: str, folder: Path, script: Path = REPLAY) -> Optional[list[str]]:
    """実際にネットワーク名前空間が分かれる起動のしかたを返す。無ければ None。"""
    try:
        host = os.readlink('/proc/self/ns/net')
    except OSError:
        return None
    probe = 'import { readlinkSync } from "node:fs"; process.stdout.write(readlinkSync("/proc/self/ns/net"))'
    for command in sandbox_commands(node, folder, script):
        tool = shutil.which(command[0])
        if not tool:
            continue
        prefix = [tool, *command[1:]]
        try:
            done = subprocess.run([*prefix, node, '--input-type=module', '-e', probe], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, errors='replace', timeout=20, env={'PATH': os.environ.get('PATH', '')})
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and re.fullmatch(r'net:\[[0-9]+\]', done.stdout) and done.stdout != host:
            return prefix
    return None


def run_limited(command: list[str], data: bytes, timeout: float = REPLAY_TIMEOUT, limits: tuple[int, int] = (MAX_STDOUT, MAX_STDERR),
                extra_env: Optional[dict[str, str]] = None) -> tuple[int, bytes, bytes]:
    """コマンドを動かし、(終了コード, stdout, stderr) を返す。出力か時間が上限を超えたら、子孫ごと止めて RouteError。"""
    deadline = time.monotonic() + timeout
    env = {'PATH': os.environ.get('PATH', ''), **(extra_env or {})}
    with tempfile.TemporaryFile() as stdin:
        stdin.write(data)
        stdin.seek(0)
        process = subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                   env=env)
    try:
        outputs = (bytearray(), bytearray())
        with selectors.DefaultSelector() as selector:
            for pipe, out, limit, name in zip((process.stdout, process.stderr), outputs, limits, ('stdout', 'stderr')):
                selector.register(pipe, selectors.EVENT_READ, (out, limit, name))
            while selector.get_map():
                ready = selector.select(max(0, deadline - time.monotonic()))
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command[0], timeout)
                for key, _ in ready:
                    out, limit, name = key.data
                    chunk = os.read(key.fd, min(65536, limit - len(out) + 1))
                    if not chunk:
                        selector.unregister(key.fileobj)
                    out += chunk
                    if len(out) > limit:
                        raise RouteError(f'エンジンの再生の出力（{name}）が上限 {limit} バイトを超えました')
        return process.wait(max(0, deadline - time.monotonic())), bytes(outputs[0]), bytes(outputs[1])
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        process.wait()
        process.stdout.close()
        process.stderr.close()


def parse_trace(data: bytes, responses: int) -> dict:
    """再生の出力（board_sim_replay.mjs の JSON）を、使う前に型と構造まで確かめる。"""
    def is_hex(value: Any) -> bool:
        return isinstance(value, str) and re.fullmatch(r'(?:[0-9a-f]{2})*', value) is not None

    def is_board(value: Any) -> bool:
        return isinstance(value, list) and len(value) == 2 and all(
            isinstance(side, dict) and set(side) == set(LOCATIONS.values()) and all(map(is_hex, side.values())) for side in value)

    def is_step(step: Any) -> bool:
        return (isinstance(step, dict) and set(step) == {'prompt', 'accepted', 'effects', 'board'}
                and (step['prompt'] is None or is_hex(step['prompt'])) and isinstance(step['accepted'], bool)
                and (is_board(step['board']) and step['prompt'] is not None if step['accepted'] else step['board'] is None)
                and isinstance(step['effects'], list)
                and all(isinstance(e, list) and len(e) == 3 and all(map(is_u32, e)) for e in step['effects']))

    try:
        trace = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError) as e:
        raise RouteError(f'エンジンの再生の出力を JSON として読めません: {e}') from e
    if not isinstance(trace, dict) or not is_board(trace.get('initial')) or not isinstance(trace.get('steps'), list):
        raise RouteError('エンジンの再生の出力の構造が不正です')
    if len(trace['steps']) > responses:
        raise RouteError(f'エンジンの再生の記録が応答より多くあります: {len(trace["steps"])} > {responses}')
    for i, step in enumerate(trace['steps']):
        if not is_step(step):
            raise RouteError(f'エンジンの再生の出力の構造が不正です（応答 {i}）')
    return trace


def run_isolated(folder: Path, version: str, script: Path, payload: dict, allow_unisolated: bool = False, timeout: float = REPLAY_TIMEOUT,
                 limits: tuple[int, int] = (MAX_STDOUT, MAX_STDERR)) -> tuple[int, bytes, bytes]:
    """検証済みのエンジンと補助スクリプト（.mjs）だけを見せ、通信を断って Node.js を動かす。(終了コード, stdout, stderr) を返す。"""
    node = shutil.which('node')
    if not node:
        raise EngineUnavailable('エンジンを動かすのに必要な Node.js（node）がありません')
    # 共有キャッシュの書き換え（TOCTOU）を防ぐため、検証済みの 4 ファイルを毎回このプロセス専用の 0700 一時フォルダへ複写してから渡す
    try:
        blobs = verify_engine(folder, version)
    except RouteError as e:
        raise EngineUnavailable(str(e)) from e
    node = os.path.realpath(node)
    with tempfile.TemporaryDirectory(prefix='board-sim-engine-') as staged_dir:
        staged = Path(staged_dir).resolve()
        for name, raw in blobs.items():
            (staged / name).write_bytes(raw)
        sandbox = find_sandbox(node, staged, script)
        if sandbox is None:
            if not allow_unisolated:
                raise EngineUnavailable('通信を隔離する手段（bwrap）がこの環境で使えないので、エンジンを動かしません'
                                        '（手順の再生だけは、board_sim_decode.py の --allow-unisolated-replay で隔離なしでも動かせる）')
            print('[board-sim-decode] 警告: 通信を隔離せずに再生します', file=sys.stderr)
        extra_env: dict[str, str] = {}
        flags = ['--permission', f'--allow-fs-read={staged}', f'--allow-fs-read={script}']
        if sandbox is not None:
            try:
                extra_env['BOARD_SIM_HOST_NET_NS'] = os.readlink('/proc/self/ns/net')
                flags.append('--allow-fs-read=/proc/self/ns/net')
            except OSError as e:
                raise EngineUnavailable(f'ネットワーク名前空間を確認できません: {e}') from e
        return run_limited([*(sandbox or []), node, *flags, str(script), str(staged)], json.dumps(payload).encode(), timeout, limits, extra_env)


def run_engine(folder: Path, payload: dict, allow_unisolated: bool = False, version: Optional[str] = None) -> dict:
    if len(payload['route']) > MAX_RESPONSES:
        raise RouteError(f'手順の応答が多すぎます: {len(payload["route"])} 個（上限 {MAX_RESPONSES}）')
    try:
        code, out, err = run_isolated(folder, version if version is not None else folder.name, REPLAY, payload, allow_unisolated)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RouteError(f'エンジンを動かせません: {e}') from e
    if code:
        raise RouteError(f'エンジンの再生が失敗しました（終了コード {code}）: {err.decode("utf-8", "replace").strip()[-800:]}')
    return parse_trace(out, len(payload['route']))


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
    parser.add_argument('--allow-unverified-engine', action='store_true',
                        help='SHA-256 が登録されていない版のエンジンも取得して動かす（サイトのコードを無検証で信頼する）')
    parser.add_argument('--allow-unisolated-replay', action='store_true',
                        help='通信を隔離できない環境でも再生する（取得したコードが通信できる状態になる）')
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
            folder = ensure_engine(share['engine_version'], args.engine_dir or cache_root(), args.offline,
                                   allow_unverified=args.allow_unverified_engine)
            cards = Cards(cdb, load_ledger(folder))
            trace = run_engine(folder, engine_input(share, cards), args.allow_unisolated_replay, version=share['engine_version'])
            route = describe_trace(share['route'], trace, cards)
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
