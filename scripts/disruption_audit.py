#!/usr/bin/env python3
"""全デッキ共通の「無意味な妨害」の検出・集計・フィルタ。標準ライブラリだけで動き、入力は読むだけ。

  python3 scripts/disruption_audit.py <ファイル・フォルダ・glob>... [--json out.json] [--md out.md] [--recorded-only]

already_disabled は、盤面に disabled が記録されているときだけ判定する（diag 形式には記録がない）。過去の無効からは推定しない。

検出する種類（1 手につき 1 種類。迷うものは検出しない）:
  self_negate        直前のチェーンが自分の発動なのに、その発動・効果を自分で無効にした
  already_disabled   すでに無効化されているモンスターへ、さらに無効を打った
  unnecessary_stack  自分の無効が通る見込みのまま（相手の追加チェーンも回避札もない）、同じ相手へ無効を重ねた
  dp_sp_waste        チェーンのないドロー／スタンバイフェイズに、脅威のない相手へ無効（泡影・ヴェーラー等）や除去専用のカードを先撃ちした
  dp_sp_early        同じ状況で、効果を選べるカード（ヤミー☆サプライズ）を使った。除去の空打ちとは限らないので分けて数え、
                     その後の選択から分かる使い方（バウンス・特殊召喚など）を mode に記録する

読める形式:
  diag     diag_r*_first_seat/out/*.jsonl.gz。1 行 1 局。盤面・フェイズ・チェーンの記録がある
  arena    アリーナのリプレイ（actions）と training-games（steps）。盤面の記録がないので行動から推定する
           loss-trace（trace）も同じ扱い。フェイズの記録はあるが、置いた場所がないので DP/SP の先撃ちは判定しない
  record   手本の record.json。隣の observations.npz から盤面・フェイズ・チェーンを読む（npz がなければ判定不能）

他のスクリプトから使うとき:
  from disruption_audit import CardDB, Game, step_from_snapshot, audit_game, check_last
  db = CardDB.default()
  findings, stats = audit_game(game, db)      # 1 局すべて
  finding = check_last(game, db)              # 最後の手だけ（反実仮想の候補手を足して呼ぶ。問題なければ None）

Finding.confidence は、盤面の記録から判定したものが 'recorded'、行動の列から推定したものが 'inferred'。
学習データを自動で除くフィルタには、'recorded' で mode が空の検出だけを使う（check_last は mode の付くものを返さない）。
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import importlib.util
import json
import os
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

REPO = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get('YGO_ASSET_ROOT') or '/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
CDB = 'duel_arena/card_data/ja-latest-cards.cdb'
VOCAB = 'experiments/card-expansion-20261119/vocab/code_list-all.txt'

CATEGORIES = {
    'self_negate': '自爆無効',
    'already_disabled': '無効化済みへの重ね無効',
    'unnecessary_stack': '回避なしの単純重ね打ち',
    'dp_sp_waste': 'DP/SP の無意味な先撃ち',
    'dp_sp_early': 'DP/SP の早期消費',
}
# 補足（Finding.mode）。選択式カードの使い方と、自爆無効に付く追加効果。付いている検出は、無意味と言い切れないので自動フィルタに使わない
MODES = {'benefit': '追加効果あり', 'bounce': 'バウンス', 'special_summon': '特殊召喚', 'field_return': 'フィールド魔法の回収', 'other': 'その他', 'unknown': '不明'}
RECORDED, INFERRED = 'recorded', 'inferred'

HAND, MZONE, SZONE = 2, 4, 8
DRAW, STANDBY = 1, 2
FACEUP = 0x5
T_MONSTER, T_SPELL, T_TRAP, T_NORMAL, T_EFFECT = 0x1, 0x2, 0x4, 0x10, 0x20
T_TOKEN, T_QUICK, T_CONTINUOUS, T_COUNTER = 0x4000, 0x10000, 0x20000, 0x100000
EXTRA_DECK = 0x40 | 0x2000 | 0x800000 | 0x4000000  # 融合・S・X・L
T_PENDULUM = 0x1000000
STR0 = 10010  # 効果番号 10010 + k は、カード DB の str(k+1)

IMPERM, VEILER, ARC, FALLEN = 10045474, 97268402, 79606837, 30271097
CROSSOUT, CALLED_BY = 65681983, 24224830

# 表側モンスター 1 体を対象に取り、その効果を無効にするだけのカード。
# 混沌の三幻魔のように LP 回復などの利得が付くものは、無意味と言い切れないので入れない。
FIELD_NEGATORS = {IMPERM: '無限泡影', VEILER: 'エフェクト・ヴェーラー', 52038441: '朔夜しぐれ', 78474168: 'ブレイクスルー・スキル'}

# 直前のチェーンの発動・効果を無効にするカード: {コード: 効果番号の集合。None はどの効果でも}。
# 「相手が発動した時」に限るもの（γ・ファンシーボール等）と、1 つ前のリンクも無効にできる鎖縛竜ザレンは入れない。
LINK_NEGATORS: Dict[int, Optional[frozenset]] = {
    ARC: frozenset({STR0}),               # 虹光の宣告者
    97045737: None,                       # 聖王の粉砕
    40366667: None,                       # 霊王の波動
    14558127: None,                       # 灰流うらら
    73642296: None,                       # 屋敷わらし
    41420027: None,                       # 神の宣告
    40605147: None,                       # 神の通告
    84749824: None,                       # 神の警告
    84815190: frozenset({STR0 + 1}),      # フルール・ド・バロネス
    50954680: frozenset({STR0}),          # クリスタルウィング
}

# 墓地・除外など、フィールドと手札を離れてから使う効果の文面
GONE_EFFECT = ('墓地のこの|除外されているこのカード|除外状態のこのカード|このカードを墓地から|墓地からこのカード|'
               'このカードが[^。、]*(墓地へ送られ|墓地に存在|破壊され|除外され|リリースされ|リリースまたは|素材と)')
HAND_EFFECT = 'このカードを手札から|手札のこのカード|このカードが手札'
# 無効にする効果の文で、無効・破壊のほかに何かをすることを示す語（negation_benefit）
GAIN = '特殊召喚|ドロー|手札|アップ|回復|ダメージ|セット|装備|コントロール|リリース|墓地|デッキ|除外|戻|置|素材|相手フィールド|相手の'

# 自分の無効がかわされうる札。チェーンのどこかにあれば重ね打ちを許す。直近に使われていれば「無効が通った」とも推定しない。
DODGES = {
    CROSSOUT: '抹殺の指名者', CALLED_BY: '墓穴の指名者', FALLEN: 'Ｔｈｅ Ｆａｌｌｅｎ ＆ Ｔｈｅ Ｖｉｒｔｕｏｕｓ',
    24299458: '禁じられた一滴', 27243130: '禁じられた聖槍', 96864811: '禁じられた聖衣', 69279219: '我が身を盾に',
}

# 場にいても起動・誘発効果を持たないモンスター（カード DB がないときの控え。DB があれば文面から判定する）
HAND_ONLY = frozenset({26084285, 14558127, 73642296, 62015408, 60643553, 23434538, 42141493, 84192580, 94145021, 97268402, 52038441, 27204311})

# DP/SP に使うのが正当なカード。増殖するＧ・フワロス等はモンスターなので、そもそも対象にならないが明示しておく。
DP_SP_OK = frozenset({23434538, 42141493, 84192580, 94145021, CROSSOUT, CALLED_BY, 83326048, 36361633})

DECK_NAMES = {'clown': 'ClownTroupe', 'lddm': 'LightDarkDarkMagician', 'elfnotes': 'ElfnotesKewlTune', 'dracotail': 'BrandedDracotail',
              'artmage': 'Artmage', 'sacredbeasts': 'SacredBeasts'}


# ------------------------------------------------------------------ カード
class CardDB:
    """カードの種類と日本語の文面。path がなければ、コードの一覧だけで判定する。"""

    def __init__(self, path: Union[str, Path, None] = None):
        self.types: Dict[int, int] = {}
        self.alias: Dict[int, int] = {}
        self.names: Dict[int, str] = {}
        self.desc: Dict[int, str] = {}
        self.strs: Dict[int, tuple] = {}
        self._hand_only: Dict[int, bool] = {}
        self._removal: Dict[int, bool] = {}
        self._link_neg: Dict[int, Optional[tuple]] = {}
        self._benefit: Dict[int, bool] = {}
        self.path = path and Path(path)
        if path:
            con = sqlite3.connect(f'{Path(path).resolve().as_uri()}?immutable=1', uri=True)
            try:
                for code, alias, typ in con.execute('SELECT id, alias, type FROM datas'):
                    self.alias[code], self.types[code] = alias, typ
                for row in con.execute('SELECT * FROM texts'):
                    self.names[row[0]], self.desc[row[0]], self.strs[row[0]] = row[1], row[2] or '', row[3:]
            finally:
                con.close()

    @classmethod
    def default(cls) -> 'CardDB':
        for p in (os.environ.get('YGO_CDB'), REPO / CDB, ASSETS / CDB):
            if p and Path(p).is_file() and Path(p).stat().st_size:
                return cls(p)
        return cls()

    def base(self, code: int) -> int:
        """イラスト違いを元のコードにそろえる。同名扱いの別カード（番号が離れている）はそのまま。"""
        a = self.alias.get(code, 0)
        if a and abs(a - code) < 20:
            return a
        if not self.types:
            for known in (*FIELD_NEGATORS, *LINK_NEGATORS, *DODGES, *HAND_ONLY):
                if 0 < code - known < 5:
                    return known
        return code

    def name(self, code: int) -> str:
        return self.names.get(code) or FIELD_NEGATORS.get(code) or DODGES.get(code) or str(code)

    def is_field_negator(self, code: int) -> bool:
        return self.base(code) in FIELD_NEGATORS

    def is_link_negator(self, code: int, effect: Optional[int], spec: str = '') -> bool:
        """直前のリンクの発動・効果を無効にする効果か。明示の表（LINK_NEGATORS）になければ、カード DB の文面から判定する。

        spec は発動した場所。どの効果を使ったのか決められないとき（effect が None で効果が複数あるときなど）は数えない。"""
        c = self.base(code)
        if c in LINK_NEGATORS:
            return LINK_NEGATORS[c] is None or effect in LINK_NEGATORS[c]
        if c not in self._link_neg:
            self._link_neg[c] = self._parse_link_negation(c)
        if self._link_neg[c] is None:
            return False
        neg, rest = self._link_neg[c]
        if spec:  # 墓地などで使う効果、手札で使う効果、それ以外は、発動した場所で見分ける
            here = lambda xs: [x for x in xs if bool(re.search(GONE_EFFECT, x)) == (spec[:1] in 'grx') and (spec[:1] == 'h' or not re.search(HAND_EFFECT, x))]
            neg, rest = here(neg), here(rest)
        if not neg:
            return False
        if not rest:
            return True
        k = -1 if effect is None else effect - STR0
        strs = self.strs.get(c, ())
        named = [i for i, x in enumerate(strs) if x and '無効' in x and '攻撃を無効' not in x]
        if len(named) > 1:  # 対象の効果を無効にする別の効果もある。「発動」を無効にするものが 1 つに決まるときだけ
            named = [i for i in named if '発動を無効' in strs[i]]
        return named == [k]

    def negation_benefit(self, code: int) -> bool:
        """無効にすること以外に、文面上の有利効果があるか（リンドブルムのバウンス、ドラグーンやクリスタルウィングの攻撃力上昇など）。

        コスト（「発動できる」より前）と、無効にしたカードを破壊・除外するだけの文、「発動できない」制約は数えない。"""
        c = self.base(code)
        if c not in self._benefit:
            self._benefit[c] = any(map(self._gains, (self._parse_link_negation(c) or ((),))[0]))
        return self._benefit[c]

    @staticmethod
    def _gains(clause: str) -> bool:
        body = re.split('発動(?:できる|する)(?:（[^）]*）)?。', clause, maxsplit=1)[-1]
        if 'その後' in body:
            return True
        for x in body.split('。'):
            x = re.sub('その[^。、]*を無効に(?:する|して|し)?(?:破壊|除外|デッキに戻)?(?:する|す|し)?', '', x)
            x = re.sub('^.*場合、(?:さらに)?', '', x)
            if '発動できない' not in x and re.search(GAIN, x):
                return True
        return False

    def _parse_link_negation(self, c: int) -> Optional[tuple]:
        """文面から (直前のリンクを無効にする効果の文, チェーンできうる他の効果の文)。該当しなければ None。

        「相手が発動した時」に限るもの、相手チェーン時のみ無効にする条件付きのもの（無死虫団の補給兵など）、
        鎖縛竜ザレンのように 1 つ前のリンクも無効にできるものは入れない。"""
        text = re.sub(r'\s', '', self.desc.get(c, ''))
        if '無効' not in text or re.search('チェーンしたカードの効果を無効|チェーン[^。]*相手[^。]*(全て|すべて)', text):
            return None
        neg, rest = [], []
        clauses: List[str] = []
        for z in re.split('[①-⑳]：', text)[1:] or [text]:
            head, *items = z.split('●')
            # 「発動した時、以下から選ぶ」形は、どれを選んでも無効にするときだけ、まとめて 1 つの効果とみなす
            clauses += [z] if items and '発動した時' in head and all('無効' in y for y in items) else [head, *items]
        for x in clauses:
            m = re.search('発動(した|する)?(時|際)|効果の発動に対して', x)
            trigger = re.sub('相手(の)?(墓地|フィールド|手札)に[^、。]*、|相手(の)?(ターン|メインフェイズ|バトルフェイズ|スタンバイフェイズ|エンドフェイズ)', '', x[:m.start()]) if m else ''
            anyone = '相手' not in re.sub('自分(か|または|・|と)相手', '', trigger)
            tail = x[m.start():] if m else ''
            opp_cond_neg = bool(re.search('相手[^。]*(?:場合|なら)[^。]*無効', tail))
            if m and anyone and not opp_cond_neg and re.search('その[^。、]{0,12}(発動|効果)(と効果)?を無効|発動と効果を無効', tail):
                neg.append(x)
            elif re.search('発動(できる|する)', x) and not re.search('以下の(効果)?から|以下の効果を|する際に', x) and not self._ignition(x):
                rest.append(x)
        return (neg, rest) if neg else None

    @staticmethod
    def _ignition(clause: str) -> bool:
        """自分のメインフェイズにしか使えない（チェーンできない）起動効果か。"""
        head = clause[:re.search('発動(できる|する)', clause).start()]
        return not re.search('場合|時|相手(の)?(ターン|メイン|バトル)|相手フェイズ|お互い|ダメージ|(バトル|スタンバイ|エンド|ドロー)フェイズ|チェーン', head)

    def is_negator(self, code: int, effect: Optional[int], spec: str = '') -> bool:
        return self.is_field_negator(code) or self.is_link_negator(code, effect, spec)

    def is_dodge(self, code: int) -> bool:
        return self.base(code) in DODGES

    def hand_only(self, code: int) -> bool:
        """効果がすべて「手札のこのカード」を使うもので、場では何もしないモンスターか。"""
        c = self.base(code)
        if c not in self._hand_only:
            if c not in self.types:
                self._hand_only[c] = c in HAND_ONLY
            else:
                t = self.types[c]
                cl = re.split('[①-⑳]：', self.desc.get(c, ''))[1:]
                self._hand_only[c] = bool(t & T_MONSTER and t & T_EFFECT and not t & (EXTRA_DECK | T_PENDULUM) and cl) and all(
                    re.search('このカードを手札から|手札のこのカード', x) for x in cl)
        return self._hand_only[c]

    def vanilla(self, code: int) -> bool:
        t = self.types.get(self.base(code), 0)
        return bool(t & T_MONSTER and t & (T_NORMAL | T_TOKEN) and not t & T_EFFECT)

    def harmless(self, card: 'Card') -> bool:
        """表側のまま放置しても、効果による脅威がないモンスターか。"""
        return bool(card.code and card.position & FACEUP and (card.disabled or self.vanilla(card.code) or self.hand_only(card.code)))

    def is_removal(self, code: int) -> bool:
        """「相手フィールド」のカードへの除去・無効を本来の役割とする、速攻魔法か通常罠か。

        自分のカードにも使えるもの（星辰の裂角・The Fallen 等は自分のカードを動かす展開にも使う）、永続罠（めくっておく意味がある）、
        カウンター罠、墓地で使う効果、「その後」の追加効果だけのものは含めない。"""
        c = self.base(code)
        if c not in self._removal:
            t = self.types.get(c, 0)
            ok = bool(t & T_QUICK or (t & T_TRAP and not t & (T_CONTINUOUS | T_COUNTER)))
            text = self.desc.get(c, '').replace('\r', '').replace('\n', '')
            hit = False
            for x in re.split('[①-⑳]：', text)[1:]:
                if re.search('墓地のこのカード|このカードを墓地から|自分メインフェイズに', x):
                    continue
                main = re.split('その後|さらに', x)[0]
                m = re.search('相手フィールド', main)
                hit |= bool(m and re.search('破壊|戻す|除外|墓地へ送る|無効|裏側|コントロール', main[m.start():]))
            self._removal[c] = ok and hit
        return self._removal[c]

    def is_modal(self, code: int) -> bool:
        """「以下から１つを選択して発動できる」カードか。"""
        return bool(re.search('以下(の効果)?から１つを選択して発動', self.desc.get(self.base(code), '')))

    def may_resist(self, code: int) -> bool:
        """罠の効果を受けないなど、無効が通らないかもしれないモンスターか（文面から控えめに判定）。"""
        text = re.sub('対象とする効果以外の[^。]*効果を受けない', '', self.desc.get(self.base(code), ''))  # 泡影などは対象に取るので通る
        return bool(re.search('効果を受けない|効果は無効化されない', text))

    def effect_of_text(self, code: int, text: str) -> Optional[int]:
        """アリーナの表示「発動 X [場所] (説明)」の説明から効果番号を求める。"""
        for k, s in enumerate(self.strs.get(code, ())):
            if s and s == text:
                return STR0 + k
        return None


# ------------------------------------------------------------------ 共通の対局表現
@dataclass(frozen=True)
class Link:
    player: int
    code: int


@dataclass(frozen=True)
class Card:
    controller: int
    location: int
    sequence: int
    code: int
    position: int
    disabled: Optional[bool] = None  # None = 記録がない

    @property
    def key(self):
        return self.controller, self.sequence, self.code


@dataclass
class Step:
    """1 回の選択と、その直前の公開状態。不明なものは None にする（不明なら検出しない）。"""
    index: int
    player: int
    message: str
    act: str
    code: int = 0
    effect: Optional[int] = None
    spec: str = ''                                  # 's2' = 自分の魔罠ゾーン 2、'om1' = 相手のモンスターゾーン 1（1 始まり）
    turn: Optional[int] = None
    turn_player: Optional[int] = None
    phase: Optional[int] = None                     # エンジンの値。推定で DP か SP かが分からないときは None
    pre_main: Optional[bool] = None                 # DP か SP か
    chain: Optional[List[Optional[Link]]] = None    # None = 不明、[] = チェーンなし、要素の None = 中身の分からないリンク
    cards: Union[None, List[Card], Callable[[], List[Card]]] = None
    opp_seen: Optional[tuple] = None                # 推定用: (相手の場に出たモンスターのコード, 出たカードをすべて把握しているか, 魔罠を出したか)
    trained: Optional[bool] = None                  # 手本だけ: 学習で正解として使う手か（loss > 0）

    def board(self) -> Optional[List[Card]]:
        if callable(self.cards):
            self.cards = self.cards()
        return self.cards


@dataclass
class Game:
    source: str
    name: str
    decks: Tuple[str, str]
    steps: List[Step]
    fmt: str
    confidence: str = RECORDED
    players: Tuple[int, ...] = (0, 1)  # 手が記録されている席
    assessable: bool = True


@dataclass
class Finding:
    category: str
    source: str
    game: str
    deck: str
    opponent: str
    player: int
    step_index: int   # 0 始まり。アリーナ画面の「n 手目」は step_index + 1
    turn: Optional[int]
    phase: str
    code: int
    card: str
    target: str
    chain: List[str]
    reason: str
    confidence: str
    trained: Optional[bool] = None
    mode: str = ''    # MODES のキー


# ------------------------------------------------------------------ 判定
def self_negate_mode(st: Step, db: CardDB) -> Optional[str]:
    """st が自爆無効なら '' か 'benefit'（追加の有利効果あり）、そうでなければ None。盤面と過去の手は見ない。

    監査（_Tracker.check）と対局時のガード（self_negate_guard.py）が同じ判定を使うための、唯一の定義。"""
    if st.act != 'Activate' or st.message in ('select_option', 'select_yesno'):
        return None
    if not (st.chain and st.chain[-1] and st.chain[-1].player == st.player and db.is_link_negator(st.code, st.effect, st.spec)):
        return None
    return 'benefit' if db.negation_benefit(st.code) else ''


def _faceup_monsters(st: Step) -> Optional[List[Card]]:
    """相手の表側モンスター。"""
    b = st.board()
    return None if b is None else [c for c in b if c.controller != st.player and c.location == MZONE and c.position & FACEUP]


def _pick(steps: List[Step], i: int) -> Optional[Step]:
    """steps[i] の発動で、直後に対象を選んだ手。手札からの罠はゾーンを先に選ぶので、それを飛ばす。"""
    for nx in steps[i + 1:i + 3]:
        if nx.player != steps[i].player or nx.message not in ('select_place', 'select_card'):
            return None
        if nx.message == 'select_card':
            return nx
    return None


def _mode(steps: List[Step], i: int, db: CardDB) -> str:
    """選択式カード steps[i] の使い方。直後の効果の選択から決め、選択がなければ（選べる効果が 1 つだけ）最初に選んだカードから決める。"""
    st = steps[i]
    for nx in steps[i + 1:i + 12]:
        if nx.message == 'select_option' and nx.player == st.player and db.base(nx.code) == db.base(st.code):
            k = -1 if nx.effect is None else nx.effect - STR0
            text = db.strs.get(db.base(st.code), ())[k:k + 1] if k >= 0 else ()
            text = text[0] or '' if text else ''
            for key, pat in (('special_summon', '特殊召喚'), ('bounce', '相手.*手札に戻'), ('field_return', 'フィールド.*回収')):
                if re.search(pat, text):
                    return key
            return 'other' if text else 'unknown'
        if nx.act == 'Activate' or nx.message in ('select_idlecmd', 'select_battlecmd') or nx.turn != st.turn:
            break
        if nx.message == 'select_position' and nx.player == st.player:
            return 'special_summon'  # 候補が 1 体だけで、選ばずに出した
        if nx.message == 'select_card' and nx.player == st.player:
            # 1 枚目は、バウンスなら自分の場のモンスター、特殊召喚なら手札・墓地のモンスター、回収ならフィールド魔法
            monster = db.types.get(db.base(nx.code), 0) & T_MONSTER
            return 'bounce' if monster and re.match('o?m', nx.spec) else 'special_summon' if monster and nx.spec[:1] in ('h', 'g') else 'unknown'
    return 'unknown'


def _is_disabled(c: Card) -> bool:
    """盤面に無効化済みと記録されているか。記録がない（None）ときは、罠の効果を受けないモンスターなどがあるので推定しない。"""
    return c.disabled is True


def _candidates(steps: List[Step], i: int) -> Optional[List[Card]]:
    """steps[i] の無効が対象に取った（取りうる）相手モンスター。記録から 1 体に決まるときは 1 体だけ返す。"""
    st = steps[i]
    ups = _faceup_monsters(st)
    nx = _pick(steps, i)
    if nx:
        m = re.fullmatch(r'om(\d+)', nx.spec)
        return [c for c in ups or () if m and c.sequence == int(m[1]) - 1 and c.code == nx.code] or None
    # エンジンは候補が 1 体なら選ばせない。無効化済みのモンスターは候補に入らない（utility.lua の NegateMonsterFilter）
    ups = [c for c in ups or () if not _is_disabled(c)] or ups
    return ups or None


class _Tracker:
    """1 局を順に見て、今のチェーンに載っている無効とその対象を覚える。"""

    def __init__(self, game: Game, db: CardDB):
        self.g, self.db = game, db
        self.turn = None
        self.negates: List[dict] = []        # 今のチェーンに載っている無効
        self.dodged: Dict[int, int] = {}     # 席 → 最後に回避札を使ったターン

    def _dodge_recent(self, st: Step) -> bool:
        t = self.dodged.get(1 - st.player)
        return t is not None and (st.turn is None or st.turn - t <= 1)

    def _settle(self, i: int) -> None:
        """チェーンが終わっていれば、載っていた無効を忘れる。"""
        st = self.g.steps[i]
        if self.negates and self.negates[-1]['i'] == i - 1 and st.message == 'select_place':
            return  # 手札からの罠は、ゾーンを選び終わるまでチェーンに載らない
        if st.turn != self.turn:
            self.turn, self.negates = st.turn, []
        if self.negates and st.chain is not None and st.chain[self.negates[0]['at']:][:1] != [Link(self.negates[0]['player'], self.negates[0]['code'])]:
            self.negates = []

    def _harmless(self, c: Card) -> bool:
        return self.db.harmless(c)

    def check(self, i: int) -> Optional[Tuple[str, ...]]:
        """steps[i] の判定。(種類, 対象, 理由[, 使い方]) か None。"""
        st, db = self.g.steps[i], self.db
        if st.act != 'Activate' or st.message in ('select_option', 'select_yesno'):
            return None
        chain, fieldneg = st.chain, db.is_field_negator(st.code)
        # 1. 自爆無効
        mode = self_negate_mode(st, db)
        if mode is not None:
            return 'self_negate', db.name(chain[-1].code), '直前のチェーンは自分の発動。それを自分で無効にしている', mode
        dodge = chain is None or any(x is None or db.is_dodge(x.code) for x in chain) or self._dodge_recent(st)
        targets = _candidates(self.g.steps, i) if fieldneg else None
        names = '・'.join(sorted({db.name(c.code) for c in targets or ()}))
        # 2. 無効化済みへの重ね無効
        if targets and not dodge and all(map(_is_disabled, targets)) and not self._hits_column(st):
            return 'already_disabled', names, '対象はすでに効果が無効になっている'
        # 3. 単純重ね打ち
        if fieldneg and chain and not dodge and not self._hits_column(st):
            r = self._stack(i, targets)
            if r:
                return 'unnecessary_stack', *r
        # 4. DP/SP の先撃ち
        if st.pre_main and chain == [] and st.message == 'select_chain' and db.base(st.code) not in DP_SP_OK:
            return self._early(i, targets, names, fieldneg)
        return None

    def _stack(self, i: int, targets) -> Optional[Tuple[str, str]]:
        st, db = self.g.steps[i], self.db
        chain = st.chain
        last_opp = max((k for k, x in enumerate(chain) if x.player != st.player), default=-1)
        ups = _faceup_monsters(st)
        for n in self.negates:
            if n['player'] != st.player or n['at'] <= last_opp:
                continue
            if n['field']:
                if targets and any(db.may_resist(c.code) for c in targets):
                    continue  # 1 枚目が効かない相手かもしれない
                if targets and n['targets'] and len(targets) == len(n['targets']) == 1 and targets[0].key == n['targets'][0].key:
                    return db.name(targets[0].code), f"{db.name(n['code'])}の対象と同じモンスター。相手のチェーンも回避札もない"
                pick = _pick(self.g.steps, i)
                code = pick.code if pick else st.opp_seen[0][0] if st.opp_seen and st.opp_seen[0] else 0
                if ups is None and n['spec'] and n['spec'] == self._next_target(i) and not db.may_resist(code):
                    return n['spec'], f"{db.name(n['code'])}の対象と同じモンスター。相手のチェーンも回避札もない"
            elif n['at'] == last_opp + 1 and last_opp >= 0 and ups is not None and len(ups) == 1 and ups[0].code == chain[last_opp].code:
                return db.name(ups[0].code), f"{db.name(n['code'])}がその効果を無効にする。相手の表側モンスターは発動元の 1 体だけ"
        return None

    def _next_target(self, i: int) -> str:
        """推定用: 直後に選んだ相手モンスターの位置。1 体しか出ていなければ、選択がなくてもその 1 体。"""
        st, nx = self.g.steps[i], _pick(self.g.steps, i)
        if nx:
            return nx.spec if nx.spec.startswith('om') else ''
        if st.opp_seen and st.opp_seen[1] and len(st.opp_seen[0]) == 1:
            return self.db.name(st.opp_seen[0][0])
        return ''

    def _early(self, i: int, targets, names: str, fieldneg: bool) -> Optional[Tuple[str, ...]]:
        st = self.g.steps[i]
        db, board = self.db, st.board()
        if board is None:  # 推定: これまでに相手の場へ出たカードがすべて分かり、どれも無害なときだけ
            if not st.opp_seen:
                return None
            codes, known, backrow = st.opp_seen
            if not known or backrow or not all(db.hand_only(c) or db.vanilla(c) for c in codes):
                return None
            names = '・'.join(sorted({db.name(c) for c in codes}))
            if fieldneg:
                return ('dp_sp_waste', names, '対象は場で使う効果を持たない') if codes else None
        elif fieldneg:
            if not targets or not all(self._harmless(c) for c in targets) or self._same_column(st, board):
                return None
            return 'dp_sp_waste', names, '対象は場で使う効果を持たない'
        if not db.is_removal(st.code) or st.turn_player is None or st.turn_player == st.player or st.spec[:1] not in ('s', 'h'):
            return None
        if board is not None:
            opp = [c for c in board if c.controller != st.player and c.location in (MZONE, SZONE)]
            if any(c.location == SZONE or not self._harmless(c) for c in opp):
                return None
            names = '・'.join(sorted({db.name(c.code) for c in opp}))
        if db.is_modal(st.code):
            mode = _mode(self.g.steps, i, db)
            return 'dp_sp_early', names or '（相手の場は空）', f'何の発動にも応じずに使った。選んだ効果: {MODES[mode]}', mode
        return 'dp_sp_waste', names or '（相手の場は空）', '相手の場に脅威がなく、何の発動にも応じていない'

    def _same_column(self, st: Step, board: List[Card]) -> bool:
        """セットした無限泡影で、同じ縦列の相手の魔罠を止める狙いがありうるか。"""
        m = re.fullmatch(r's(\d+)', st.spec)
        if self.db.base(st.code) != IMPERM or st.spec.startswith('h'):
            return False
        backs = {c.sequence for c in board if c.controller != st.player and c.location == SZONE and c.sequence < 5}
        return bool(backs) if not m else 4 - (int(m[1]) - 1) in backs

    def _hits_column(self, st: Step) -> bool:
        """セットした無限泡影で、同じ縦列にある相手の表側の魔法・罠（P ゾーンを含む）も止められるか。

        2 枚の無限泡影は別のゾーンにあるので、1 枚目とは必ず別の縦列になる。盤面の記録がなければ、相手が魔罠を出したかどうかで控えめに判定する。"""
        if self.db.base(st.code) != IMPERM or st.spec.startswith('h'):
            return False
        board = st.board()
        if board is None:
            return not st.opp_seen or st.opp_seen[2]
        return self._same_column(st, [c for c in board if c.position & FACEUP])

    def before(self, i: int) -> None:
        self._settle(i)

    def after(self, i: int) -> None:
        st, db = self.g.steps[i], self.db
        if st.act != 'Activate' or st.message in ('select_option', 'select_yesno'):
            return
        if db.is_dodge(st.code) and st.turn is not None:
            self.dodged[st.player] = st.turn
        if st.chain is not None and db.is_negator(st.code, st.effect, st.spec):
            f = db.is_field_negator(st.code)
            self.negates.append(dict(i=i, at=len(st.chain), player=st.player, code=st.code, field=f,
                                     targets=_candidates(self.g.steps, i) if f else None, spec=self._next_target(i) if f else ''))


def _finding(game: Game, st: Step, hit: Tuple[str, ...], db: CardDB) -> Finding:
    ph = {DRAW: 'DP', STANDBY: 'SP'}.get(st.phase) or ('DP/SP' if st.pre_main else str(st.phase or '不明'))
    ch = ['?' if x is None else f"{'自分' if x.player == st.player else '相手'}:{db.name(x.code)}" for x in st.chain or ()]
    return Finding(hit[0], game.source, game.name, game.decks[st.player], game.decks[1 - st.player], st.player, st.index, st.turn, ph,
                   db.base(st.code), db.name(st.code), hit[1], ch, hit[2], game.confidence, st.trained, *hit[3:])


def audit_game(game: Game, db: CardDB) -> Tuple[List[Finding], collections.Counter]:
    """1 局の検出結果と母数。母数のキーは (デッキ, 'games' | 'negates' | 'dp_sp') の件数。"""
    out, stats = [], collections.Counter()
    if not game.assessable:
        return out, stats
    for p in game.players:
        stats[game.decks[p], 'games'] += 1
    tr = _Tracker(game, db)
    for i, st in enumerate(game.steps):
        tr.before(i)
        hit = tr.check(i)
        if hit:
            out.append(_finding(game, st, hit, db))
        if st.act == 'Activate' and st.message not in ('select_option', 'select_yesno'):
            stats[game.decks[st.player], 'negates'] += db.is_negator(st.code, st.effect, st.spec)
            early = st.pre_main and st.chain == [] and st.message == 'select_chain'
            stats[game.decks[st.player], 'dp_sp'] += bool(early and (db.is_field_negator(st.code) or db.is_removal(st.code)))
        tr.after(i)
    return out, stats


def check_last(game: Game, db: CardDB) -> Optional[Finding]:
    """最後の手だけを判定する。候補手を game.steps の末尾に足して呼ぶ。

    末尾の手はまだ対象を選んでいないので、対象候補の全員が条件に当てはまるときだけ検出する。
    無意味と言い切れない検出（dp_sp_early と、追加効果のある自爆無効）は返さない。"""
    if not game.steps or not game.assessable:
        return None
    tr = _Tracker(game, db)
    for i in range(len(game.steps) - 1):
        tr.before(i)
        tr.after(i)
    last = len(game.steps) - 1
    tr.before(last)
    hit = tr.check(last)
    return _finding(game, game.steps[last], hit, db) if hit and not any(hit[3:]) else None


# ------------------------------------------------------------------ 読み込み: 盤面つき
def _card(c) -> Card:
    if isinstance(c, dict):
        d = c.get('disabled')
        return Card(int(c['controller']), int(c['location']), int(c['sequence']), int(c['code']), int(c['position']), None if d is None else bool(d))
    return Card(*map(int, c[:5]), disabled=bool(c[5]) if len(c) > 5 else None)


def step_from_snapshot(snap: dict, action, index: int, player: int) -> Step:
    """エンジンの benchmark_snapshot() と行動（dict か [act, code, effect, spec, ...]）から Step を作る。"""
    a = action if isinstance(action, dict) else dict(zip(('act', 'code', 'effect', 'spec'), action))
    t, ph = int(snap['turn_count']), int(snap['phase'])
    return Step(index, player, snap['message'], a['act'], int(a.get('code') or 0), a.get('effect'), a.get('spec') or '', t,
                int(snap['turn_player']) if 'turn_player' in snap else (t - 1) % 2, ph, ph in (DRAW, STANDBY),
                [Link(int(c['player']), int(c['code'])) for c in snap.get('public_chain') or ()], [_card(c) for c in snap.get('cards') or ()])


def parse_diag(row: dict, source: str, learner_deck: str = 'Map40B') -> Game:
    """diag_r*_first_seat の 1 局。席 0 が学習側、cards は変わったときだけ書かれている。"""
    steps, cards = [], None
    for r in row['steps']:
        if r.get('cards') is not None:
            cards = [_card(c) for c in r['cards']]
        a = r['a'] if 'a' in r else r['o'][r['idx']]
        steps.append(Step(int(r['i']), int(r['p']), r['m'], a[0], int(a[1]), int(a[2]), a[3], int(r['t']), (int(r['t']) - 1) % 2, int(r['ph']),
                          int(r['ph']) in (DRAW, STANDBY), [Link(int(p), int(c)) for p, c in r['ch']], cards))
    opp = row.get('opp', '?')
    return Game(source, '-'.join(str(row[k]) for k in ('ev', 'opp', 'pair', 'seed') if k in row), (row.get('deck', learner_deck), DECK_NAMES.get(opp, opp)),
                steps, 'diag')


# ------------------------------------------------------------------ 読み込み: アリーナ（行動の列だけ）
PHASE_JA = {'ドロー': 1, 'スタンバイ': 2, 'メイン1': 4, 'バトル開始': 8, 'バトルステップ': 16, 'ダメージ': 32, 'ダメ計': 64, 'バトル': 128, 'メイン2': 256, 'エンド': 512}
PLACE = re.compile(r'(自分|相手)の(EXモンスターゾーン|モンスターゾーン|魔法＆罠ゾーン|フィールドゾーン)\s*(\d*)')
WHERE = re.compile(r'\[(自分|相手)(手札|Mゾーン|EXゾーン|魔罠ゾーン|墓地|除外|デッキ|EXデッキ)(\d*)[^\]]*\]')


def _label_spec(label: str, own: str) -> str:
    m = WHERE.search(label)
    if not m:
        return ''
    side, where, n = m.groups()
    loc = {'手札': 'h', 'Mゾーン': 'm', 'EXゾーン': 'm', '魔罠ゾーン': 's', '墓地': 'g', '除外': 'r', 'デッキ': '', 'EXデッキ': 'x'}[where]
    num = str(int(n) + 5) if where == 'EXゾーン' and n else n
    return ('' if side == own else 'o') + loc + num


def _viewer(rows: List[dict]) -> int:
    """表示文の「自分」がどちらの席か。自分のカードしか使えない行動から求める。"""
    for r in rows:
        m = WHERE.search(r.get('label', ''))
        if m and r['message'] in ('select_idlecmd', 'select_chain') and r['act'] in ('Activate', 'Summon', 'Set', 'SpSummon', 'MSet'):
            return int(r['to_play']) if m[1] == '自分' else 1 - int(r['to_play'])
    return 0


def parse_trace(d: dict, source: str, db: CardDB) -> Game:
    """敗戦記録（loss-trace）。選択肢の一覧と選んだ番号、ターン・フェイズがある。"""
    rows = []
    for t in d['trace']:
        a = t['options'][t['chosen']]
        rows.append(dict(to_play=t['seat'], message=t['message'], act=a['act'], code=a['code'], effect=a['effect'], spec=a['spec'], turn=t['turn'], phase=t['phase']))
    decks = [d.get('learner_deck', '?'), d.get('opp_deck', '?')]
    if d.get('candidate_seat') == 1:
        decks.reverse()
    return parse_arena(dict(actions=rows, deck0=decks[0], deck1=decks[1]), source, db)


def parse_arena(d: dict, source: str, db: CardDB) -> Game:
    """アリーナのリプレイ。盤面・チェーンの記録がないので、確実に言える範囲だけを行動の順番から復元する。

    ・チェーン: 使える無効を持つ人には必ず選択が来るので、パスせずに続けて発動していれば同じチェーン。
    ・DP/SP: ターン終了の後、次の人の最初のメインフェイズの前。エンドフェイズの発動と区別するため、
      そのターンにセットした罠・速攻魔法を使ったこと（＝ターンが替わったこと）を確かめる。training-games はフェイズの記録を使う。"""
    rows = d.get('actions') or d.get('steps') or []
    viewer = _viewer(rows)
    seats = {'自分': viewer, '相手': 1 - viewer}
    recorded_phase = bool(rows) and ('phase_name' in rows[0] or 'phase' in rows[0])
    turn, turn_player, pre_main, ended = 1, 0, True, False
    links: List[Link] = []
    passed: set = set()
    prev: Optional[Step] = None
    cost = False                    # 直前の発動の対象・コストを選んでいる間
    set_at: Dict[tuple, int] = {}   # (席, 魔罠ゾーン) → セットしたターン
    pending: Optional[Step] = None  # ゾーンをまだ選んでいない召喚・セット
    seen = {0: [], 1: []}           # 席の場に出たモンスター
    known, back = {0: True, 1: True}, {0: False, 1: False}
    steps: List[Step] = []
    for i, r in enumerate(rows):
        p, msg, act, label = int(r['to_play']), r['message'], r['act'], r.get('label', '')
        code = int(r.get('code') or r.get('raw_code') or 0)
        own = '自分' if p == viewer else '相手'
        spec = r.get('spec') or _label_spec(label, own)
        m = re.search(r'\] \((.*)\)$', label)
        effect = r['effect'] if 'effect' in r else db.effect_of_text(code, m[1] if m else label) if m or msg == 'select_option' else None
        place = PLACE.search(label) if msg == 'select_place' else None
        if msg == 'select_place' and not place:
            known[p] = False
        onto_field = msg == 'select_place' and ('モンスター' in place[2] if place else not (prev and prev.spec.startswith('h')))
        # --- ターンとフェイズ
        if recorded_phase:
            turn = int(r['turn'])
            turn_player, phase = (turn - 1) % 2, r['phase'] if 'phase' in r else PHASE_JA.get(r['phase_name'])
            pre = phase in (DRAW, STANDBY)
        else:
            phase = None
            if msg in ('select_idlecmd', 'select_battlecmd'):
                if p != turn_player:
                    turn, turn_player = turn + 1, p
                pre_main, ended = False, False
            elif ended and act == 'Activate' and msg == 'select_chain' and set_at.get((p, spec)) == turn and 'セットしたターンでも' not in db.desc.get(db.base(code), ''):
                turn, turn_player, pre_main, ended = turn + 1, 1 - turn_player, True, False
            pre = None if ended else pre_main
        # --- チェーン
        if msg in ('select_idlecmd', 'select_battlecmd'):
            links, cost = [], False
        elif msg == 'select_chain':
            if p in passed:
                links = []
                passed.clear()
            cost = False
        elif msg != 'select_effectyn' and not (cost and prev and prev.player == p and not onto_field):
            links, cost = [], False  # 効果の処理が始まった
            passed.clear()
        st = Step(i, p, msg, act, code, effect, spec, turn, turn_player, phase, pre, list(links),
                  opp_seen=(tuple(seen[1 - p]), known[1 - p], back[1 - p]))
        steps.append(st)
        # --- この手の結果
        if act == 'Activate' and msg not in ('select_option', 'select_yesno'):
            links.append(Link(p, code))
            passed.clear()
            cost = True
            if db.types.get(db.base(code), 0) & (T_SPELL | T_TRAP):
                back[p] = True
        elif act == 'Cancel' and msg == 'select_chain':
            passed.add(p)
        if msg == 'select_idlecmd':
            pending = st if act in ('Summon', 'SpSummon', 'MSet', 'Set') else None
            if act == 'Set':
                back[p] = True
            if act == 'None' and 'ターン終了' in label:
                ended = True
        elif msg == 'select_battlecmd' and act == 'None' and 'メインフェイズ' not in label:
            ended = True
        if place:
            q = seats[place[1]]
            if 'モンスター' not in place[2]:
                back[q] = True
                if pending and pending.act == 'Set':
                    set_at[p, f's{place[3]}'] = turn
            else:
                nx = rows[i + 1] if i + 1 < len(rows) else None
                c = pending.code if pending else int(nx.get('code') or nx.get('raw_code') or 0) if nx and nx['message'] == 'select_position' else 0
                if c:
                    seen[q].append(c)
                else:
                    known[q] = False
            pending = None
        prev = st
    return Game(source, Path(source).stem, (d.get('deck0', '?'), d.get('deck1', '?')), steps, 'arena', INFERRED)


# ------------------------------------------------------------------ 読み込み: 手本（record.json ＋ observations.npz）
MSG = {k + 1: x for k, x in enumerate(('select_idlecmd', 'select_chain', 'select_card', 'select_tribute', 'select_position', 'select_effectyn',
                                       'select_yesno', 'select_battlecmd', 'select_unselect_card', 'select_option', 'select_place', 'select_sum',
                                       'select_disfield', 'announce_attrib', 'announce_number', 'announce_card'))}
ACT = ('None', 'Set', 'Repo', 'SpSummon', 'Summon', 'MSet', 'Attack', 'DirectAttack', 'Activate', 'Cancel')
PHASE = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
LOC = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16, 6: 32, 7: 64}
POS = (0, 1, 2, 3, 4, 5, 8, 10, 12)
_npz = None
_vocab: Optional[List[int]] = None


def _tools():
    """scripts/verify/npz.py（標準ライブラリだけの npz 読み取り）とカード番号表。"""
    global _npz, _vocab
    if _npz is None:
        spec = importlib.util.spec_from_file_location('ygo_disruption_npz', Path(__file__).resolve().parent / 'verify/npz.py')
        _npz = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_npz)
    if _vocab is None:
        path = next((p for p in (REPO / VOCAB, ASSETS / VOCAB) if p.is_file()), None)
        _vocab = [0] + [int(x.split()[0]) for x in path.read_text().splitlines() if x.strip()] if path else []
    return _npz, _vocab


def _record_deck(rec: dict, path: Path) -> Tuple[str, str]:
    make = rec.get('make') or {}
    if make.get('deck1'):
        return make['deck1'], make.get('deck2', '?')
    src = rec.get('source') if isinstance(rec.get('source'), dict) else {}
    if src.get('learner_deck'):
        return src['learner_deck'], DECK_NAMES.get(src.get('opponent'), src.get('opponent', '?'))
    s = str(path).lower()
    for k, v in (('yummy', 'Yummy'), ('sacredbeasts', 'SacredBeasts'), ('sacred-beasts', 'SacredBeasts'), ('sb-hydra', 'SacredBeasts'), ('artmage', 'Artmage'),
                 ('dracotail', 'BrandedDracotail'), ('lddm', 'LightDarkDarkMagician'), ('clown', 'ClownTroupe'), ('elf', 'ElfnotesKewlTune'),
                 ('skystriker', 'SkyStriker'), ('witchcraft', 'Witchcraft'), ('unchained', 'Unchained')):
        if k in s:
            return v, '?'
    return '?', '?'


def parse_record(rec: dict, path: Union[str, Path]) -> Game:
    """手本 1 本。自分（席 0 とする）の手だけが記録されている。盤面は npz があるときだけ分かる。"""
    path = Path(path)
    game = Game(str(path), str(rec.get('case_id') or path.parent.name), _record_deck(rec, path), [], 'record', players=(0,), assessable=False)
    npz = path.with_name('observations.npz')
    if not npz.is_file():
        return game
    Z, vocab = _tools()
    try:
        a = Z.load(npz)
    except Z.FormatError:
        return game
    if not vocab or not {'cards_', 'global_', 'actions_', 'chain', 'labels'} <= set(a) or a['actions_'].shape[-1] < 8 or a['chain'].shape[-1] < 3:
        return game
    labels, cards, glob_, acts, chain = a['labels'].values(), a['cards_'], a['global_'], a['actions_'], a['chain']
    if not (cards.descr == glob_.descr == acts.descr == '|u1' and chain.descr == '<i4'):
        return game
    n, nc, wc = cards.shape
    wg, na, wa, wh = glob_.shape[1], acts.shape[1], acts.shape[2], chain.shape[1]
    code_of = lambda hi, lo: vocab[k] if (k := hi << 8 | lo) < len(vocab) else 0

    def board(i):
        def read():
            out, base = [], i * nc * wc
            for k in range(nc):
                c = cards.data[base + k * wc:base + (k + 1) * wc]
                if c[2] in (3, 4) and not c[6]:
                    out.append(Card(c[4], LOC[c[2]], c[3] - 1, code_of(c[0], c[1]), POS[c[5]], bool(c[11])))
            return out
        return read

    loss = a['loss'].values() if 'loss' in a else None
    links: List[Optional[Link]] = []
    for i in range(n):
        g = glob_.data[i * wg:(i + 1) * wg]
        x = acts.data[(i * na + labels[i]) * wa:(i * na + labels[i] + 1) * wa]
        size, role, cid = (int.from_bytes(chain.data[(i * wh + k) * 4:(i * wh + k + 1) * 4], 'little', signed=True) for k in range(3))
        # 記録にあるのは長さと最後のリンクだけ。前の手で見えていたリンクは引き継ぎ、残りは不明（None）にする
        links = (links[:size - 1] + [None] * (size - 1 - len(links[:size - 1])) + [Link(role - 1, vocab[cid] if cid < len(vocab) else 0)]) if size else []
        msg, act, eff = MSG.get(x[3], '?'), ACT[x[4]] if x[4] < len(ACT) else '?', x[6]
        code, spec = code_of(x[1], x[2]), ''
        if 0 < x[0] <= nc:
            c = cards.data[(i * nc + x[0] - 1) * wc:(i * nc + x[0]) * wc]
            spec = ('o' if c[4] else '') + {2: 'h', 3: 'm', 4: 's', 5: 'g', 6: 'r', 7: 'x'}.get(c[2], '') + (str(c[3]) if c[3] else '')
        ph = PHASE[g[5]] if g[5] < len(PHASE) else None
        game.steps.append(Step(i, 0, msg, act, code, None if not eff else 0 if eff == 1 else STR0 + eff - 2 if eff < 16 else -eff, spec, g[4],
                               0 if g[7] else 1, ph, ph in (DRAW, STANDBY), list(links), board(i), trained=None if loss is None else loss[i] > 0))
        if act == 'Activate' and msg in ('select_chain', 'select_idlecmd', 'select_effectyn', 'select_battlecmd'):
            links = links + [Link(0, code)]
    game.assessable = True
    return game


# ------------------------------------------------------------------ 入出力
def load_games(path: Union[str, Path], db: CardDB) -> Iterator[Game]:
    """1 ファイルの対局。知らない形式は何も返さない。"""
    path = Path(path)
    if path.name.endswith(('.jsonl', '.jsonl.gz')):
        with (gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz' else path.open(encoding='utf-8')) as f:
            for line in f:
                row = json.loads(line) if line.strip() else None
                if isinstance(row, dict) and row.get('steps') and 'ch' in row['steps'][0]:
                    yield parse_diag(row, str(path))
                elif not isinstance(row, dict) or 'steps' not in row:
                    return  # 対局の要約など
        return
    d = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(d, dict):
        return
    if path.name == 'record.json':
        yield parse_record(d, path)
    elif isinstance(d.get('trace'), list) and d['trace'] and {'seat', 'chosen', 'options'} <= set(d['trace'][0]):
        yield parse_trace(d, str(path), db)
    elif isinstance(d.get('actions') or d.get('steps'), list):
        rows = d.get('actions') or d['steps']
        if rows and isinstance(rows[0], dict) and {'to_play', 'message', 'act'} <= set(rows[0]):
            yield parse_arena(d, str(path), db)


def find_files(args: Iterable[str]) -> List[Path]:
    out = []
    for a in args:
        for p in map(Path, sorted(glob.glob(a, recursive=True)) or [a]):
            if p.is_dir():
                out += [Path(r) / f for r, _, fs in os.walk(p) for f in fs if f.endswith(('.json', '.jsonl', '.jsonl.gz'))]
            else:
                out.append(p)
    return sorted(set(out))


def audit_paths(args: Iterable[str], db: CardDB, recorded_only: bool = False) -> dict:
    """複数ファイルの監査。同じ内容の手（同じデッキ・盤面の行動列）が別ファイルにあっても、別の対局として数える。"""
    findings, stats, info, errors = [], collections.Counter(), collections.Counter(), []
    for p in find_files(args):
        try:
            for g in load_games(p, db):
                info['games'] += 1
                info[f'format:{g.fmt}'] += 1
                info['unassessable'] += not g.assessable
                if recorded_only and g.confidence != RECORDED:
                    info['skipped_inferred'] += 1
                    continue
                f, s = audit_game(g, db)
                findings += f
                stats += s
        except (OSError, EOFError, ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append(f'{p}: {exc!r}')
    decks = {}
    for (deck, key), n in sorted(stats.items()):
        decks.setdefault(deck, {})[key] = n
    count = lambda *ks: [dict(zip(ks, k), count=n) for k, n in collections.Counter(tuple(getattr(f, x) for x in ks) for f in findings).most_common()]
    return dict(info=dict(info), errors=errors, decks=decks, by_category=count('category', 'confidence'), by_deck=count('deck', 'category'),
                by_card=count('category', 'card', 'mode'), findings=[asdict(f) for f in findings])


def to_markdown(r: dict, limit: int = 30) -> str:
    cats = list(CATEGORIES)
    n = {(x['deck'], x['category']): x['count'] for x in r['by_deck']}
    out = ['# 無意味な妨害の監査', '', f"対局 {r['info'].get('games', 0)}（判定不能 {r['info'].get('unassessable', 0)}）、検出 {len(r['findings'])} 件、"
           f"読めなかったファイル {len(r['errors'])}", '', '| デッキ | 対局 | 無効の発動 | DP/SP の先撃ち | ' + ' | '.join(CATEGORIES[c] for c in cats) + ' |',
           '|---|---:|---:|---:|' + '---:|' * len(cats)]
    for deck, s in sorted(r['decks'].items()):
        out.append(f"| {deck} | {s.get('games', 0)} | {s.get('negates', 0)} | {s.get('dp_sp', 0)} | " + ' | '.join(str(n.get((deck, c), 0)) for c in cats) + ' |')
    out += ['', '| 種類 | カード | 件数 |', '|---|---|---:|'] + [f"| {CATEGORIES[x['category']]} | {x['card']}{'（' + MODES[x['mode']] + '）' if x['mode'] else ''} | {x['count']} |" for x in r['by_card']]
    out += ['', '| 種類 | デッキ | 対局 | 手（0 始まり） | T | フェイズ | カード → 対象 | チェーン | 根拠 |', '|---|---|---|---:|---:|---|---|---|---|']
    for f in r['findings'][:limit]:
        out.append(f"| {CATEGORIES[f['category']]} | {f['deck']} | {f['game']} | {f['step_index']} | {f['turn']} | {f['phase']} | {f['card']}{'（' + MODES[f['mode']] + '）' if f['mode'] else ''} → {f['target']} | "
                   f"{' → '.join(f['chain']) or 'なし'} | {'記録' if f['confidence'] == RECORDED else '推定'}"
                   f"{'' if f['trained'] is None else '・学習対象' if f['trained'] else '・学習対象外'} |")
    if len(r['findings']) > limit:
        out.append(f"\nほか {len(r['findings']) - limit} 件。")
    return '\n'.join(out) + '\n'


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='ファイル・フォルダ・glob')
    ap.add_argument('--cdb', help=f'カード DB（既定: YGO_CDB、なければ {CDB}）')
    ap.add_argument('--json', help='結果をすべて書き出す')
    ap.add_argument('--md', help='要約を書き出す（省略すると標準出力）')
    ap.add_argument('--limit', type=int, default=30, help='要約に載せる手の数')
    ap.add_argument('--recorded-only', action='store_true', help='盤面の記録がある対局だけを判定する')
    a = ap.parse_args(argv)
    db = CardDB(a.cdb) if a.cdb else CardDB.default()
    if not db.types:
        print('[警告] カード DB がない。コードの一覧だけで判定し、速攻魔法・罠の先撃ちは検出しない', file=sys.stderr)
    r = audit_paths(a.paths, db, a.recorded_only)
    r['cdb'] = str(db.path or '')
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    md = to_markdown(r, a.limit)
    if a.md:
        Path(a.md).write_text(md, encoding='utf-8')
    else:
        print(md)
    for e in r['errors'][:10]:
        print(f'[読めない] {e}', file=sys.stderr)
    return 0 if r['info'].get('games') else 2


if __name__ == '__main__':
    sys.exit(main())
