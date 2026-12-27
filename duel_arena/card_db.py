"""Japanese card metadata and action/phase/message formatters."""
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

# YGOPro Core Constants
TYPE_MONSTER = 0x1
TYPE_SPELL = 0x2
TYPE_TRAP = 0x4
TYPE_NORMAL = 0x10
TYPE_EFFECT = 0x20
TYPE_FUSION = 0x40
TYPE_RITUAL = 0x80
TYPE_SYNCHRO = 0x2000
TYPE_XYZ = 0x800000
TYPE_PENDULUM = 0x1000000
TYPE_LINK = 0x4000000
TYPE_TOKEN = 0x4000
TYPE_TUNER = 0x1000

LOC_DECK = 0x01
LOC_HAND = 0x02
LOC_MZONE = 0x04
LOC_SZONE = 0x08
LOC_GRAVE = 0x10
LOC_REMOVED = 0x20
LOC_EXTRA = 0x40
LOC_OVERLAY = 0x80

POS_FACEUP_ATTACK = 0x1
POS_FACEDOWN_ATTACK = 0x2
POS_FACEUP_DEFENSE = 0x4
POS_FACEDOWN_DEFENSE = 0x8
POS_FACEUP = POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE
POS_FACEDOWN = POS_FACEDOWN_ATTACK | POS_FACEDOWN_DEFENSE

ATTR_NAMES = {
    0x01: "地",
    0x02: "水",
    0x04: "炎",
    0x08: "風",
    0x10: "光",
    0x20: "闇",
    0x40: "神",
}

RACE_NAMES = {
    0x1: "戦士族",
    0x2: "魔法使い族",
    0x4: "天使族",
    0x8: "悪魔族",
    0x10: "アンデット族",
    0x20: "機械族",
    0x40: "水族",
    0x80: "炎族",
    0x100: "岩石族",
    0x200: "鳥獣族",
    0x400: "植物族",
    0x800: "昆虫族",
    0x1000: "雷族",
    0x2000: "ドラゴン族",
    0x4000: "獣族",
    0x8000: "獣戦士族",
    0x10000: "恐竜族",
    0x20000: "魚族",
    0x40000: "海竜族",
    0x80000: "爬虫類族",
    0x100000: "サイキック族",
    0x200000: "幻神獣族",
    0x400000: "創造神族",
    0x800000: "幻竜族",
    0x1000000: "サイバース族",
    0x2000000: "幻想魔族",
}

PHASE_NAMES = {
    0x01: "ドロー",
    0x02: "スタンバイ",
    0x04: "メイン1",
    0x08: "バトル開始",
    0x10: "バトルステップ",
    0x20: "ダメージ",
    0x40: "ダメ計",
    0x80: "バトル",
    0x100: "メイン2",
    0x200: "エンド",
}

MSG_TITLES = {
    "select_idlecmd": "メインフェイズ：行動を選択",
    "select_battlecmd": "バトルフェイズ：行動を選択",
    "select_chain": "チェーン発動の確認",
    "select_card": "カードを選択",
    "select_tribute": "リリースするカードを選択",
    "select_position": "表示形式を選択",
    "select_effectyn": "効果を発動しますか？",
    "select_yesno": "確認（はい / いいえ）",
    "select_unselect_card": "カードを選択 / 確定",
    "select_option": "効果・選択肢を選択",
    "select_place": "配置するゾーンを選択",
    "select_sum": "合計レベル・値の素材を選択",
    "select_disfield": "指定するゾーンを選択",
    "announce_attrib": "属性を宣言",
    "announce_race": "種族を宣言",
    "announce_number": "数字を宣言",
    "announce_card": "カード名を宣言",
}

ACT_JA = {
    "Summon": "通常召喚",
    "SpSummon": "特殊召喚",
    "FlipSummon": "反転召喚",
    "MSet": "裏守備セット",
    "Set": "セット",
    "Repo": "表示形式変更",
    "Activate": "発動",
    "Attack": "攻撃",
    "DirectAttack": "直接攻撃",
    "Cancel": "キャンセル / 発動しない",
    "None": "選択",
}

PHASE_ACT_JA = {
    "Battle": "バトルフェイズへ移行",
    "Main2": "メインフェイズ2へ移行",
    "End": "ターン終了（エンドフェイズへ）",
}

POS_JA = {
    POS_FACEUP_ATTACK: "表側攻撃表示",
    POS_FACEDOWN_ATTACK: "裏側攻撃表示",
    POS_FACEUP_DEFENSE: "表側守備表示",
    POS_FACEDOWN_DEFENSE: "裏側守備表示",
}

# Effect names that are wrong in the Japanese display DB (index = Stringid). The engine uses the English DB, whose
# order matches the scripts; this only fixes the arena labels.
# 2026-12-11: リプロドクス str1/str2 are swapped in ja (script: Stringid 0 = race, 1 = attribute; en: Change Type / Change Attribute)
STRING_FIXES = {
    34989413: {0: "種族変更", 1: "属性変更"},
}

# Mirrors ygopro.h attribute2id order (1-based)
ATTRIB_ID_TO_NAME = {
    1: "地",
    2: "水",
    3: "炎",
    4: "風",
    5: "光",
    6: "闇",
    7: "神",
}

CARD_EFFECT_OFFSET = 10010


def card_frame_kind(ctype: int) -> str:
    if ctype & TYPE_SPELL:
        return "spell"
    if ctype & TYPE_TRAP:
        return "trap"
    if ctype & TYPE_LINK:
        return "link"
    if ctype & TYPE_XYZ:
        return "xyz"
    if ctype & TYPE_SYNCHRO:
        return "synchro"
    if ctype & TYPE_FUSION:
        return "fusion"
    if ctype & TYPE_RITUAL:
        return "ritual"
    if ctype & TYPE_TOKEN:
        return "token"
    if ctype & TYPE_EFFECT:
        return "effect"
    if ctype & TYPE_NORMAL:
        return "normal"
    return "effect"


def card_type_label(ctype: int) -> str:
    if ctype & TYPE_SPELL:
        if ctype & 0x10000:
            return "速攻魔法"
        if ctype & 0x20000:
            return "永続魔法"
        if ctype & 0x40000:
            return "装備魔法"
        if ctype & 0x80000:
            return "フィールド魔法"
        if ctype & 0x80:
            return "儀式魔法"
        return "通常魔法"
    if ctype & TYPE_TRAP:
        if ctype & 0x20000:
            return "永続罠"
        if ctype & 0x100000:
            return "カウンター罠"
        return "通常罠"
    tags = []
    for bit, lbl in [
        (TYPE_FUSION, "融合"),
        (TYPE_SYNCHRO, "シンクロ"),
        (TYPE_XYZ, "エクシーズ"),
        (TYPE_LINK, "リンク"),
        (TYPE_RITUAL, "儀式"),
        (TYPE_PENDULUM, "ペンデュラム"),
        (TYPE_TUNER, "チューナー"),
        (TYPE_EFFECT, "効果"),
        (TYPE_NORMAL, "通常"),
    ]:
        if ctype & bit:
            tags.append(lbl)
    return "・".join(tags) if tags else "モンスター"


def place_to_label(place: int, actor: int = 0, viewer: int = 0, spectate: bool = False) -> str:
    if place <= 0:
        return ""
    if 1 <= place <= 7:
        target_owner = actor
        idx = place
        zone_kind = "m"
    elif 8 <= place <= 15:
        target_owner = actor
        idx = place - 7
        zone_kind = "s"
    elif 16 <= place <= 22:
        target_owner = 1 - actor
        idx = place - 15
        zone_kind = "m"
    elif 23 <= place <= 30:
        target_owner = 1 - actor
        idx = place - 22
        zone_kind = "s"
    else:
        return f"ゾーン {place}"

    if spectate:
        side = "先攻の" if target_owner == 0 else "後攻の"
    else:
        side = "自分の" if target_owner == viewer else "相手の"

    if zone_kind == "m":
        if idx in (6, 7):
            return f"{side}EXモンスターゾーン {idx - 5}"
        return f"{side}モンスターゾーン {idx}"
    if idx == 6:
        return f"{side}フィールドゾーン"
    if idx in (7, 8):
        return f"{side}Pゾーン {idx - 6}"
    return f"{side}魔法＆罠ゾーン {idx}"


def spec_to_zone_label(spec: str, actor: int = 0, viewer: int = 0, spectate: bool = False) -> str:
    if not spec:
        return ""
    opp = spec.startswith("o")
    s = spec[1:] if opp else spec
    target_owner = (1 - actor) if opp else actor
    if spectate:
        side = "先攻" if target_owner == 0 else "後攻"
    else:
        side = "自分" if target_owner == viewer else "相手"
    if s.startswith("h"):
        return f"{side}手札"
    if s.startswith("m"):
        n = re.sub(r"[^0-9]", "", s)
        if n in ("6", "7"):
            return f"{side}EXゾーン{int(n)-5}"
        return f"{side}Mゾーン{n}"
    if s.startswith("s"):
        n = re.sub(r"[^0-9]", "", s)
        if n == "6":
            return f"{side}フィールド"
        return f"{side}魔罠ゾーン{n}"
    if s.startswith("g"):
        return f"{side}墓地"
    if s.startswith("r"):
        return f"{side}除外"
    if s.startswith("x"):
        return f"{side}EXデッキ"
    if s[0].isdigit():
        return f"{side}デッキ"
    return spec


class CardDatabase:
    def __init__(self, cdb_path: Path, strings_path: Optional[Path] = None,
                 extra_cdb: Optional[Path] = None, extra_strings: Optional[Path] = None):
        self.cards: Dict[int, Dict[str, Any]] = {}
        self.system_strings: Dict[int, str] = {}
        self._load_cdb(cdb_path)
        self.engine_codes = set(self.cards)
        # Display-only latest DB (duel_arena/fetch_card_data.py, 2026-11-19): adds the cards the engine DB lacks
        # (name / text / stats for the card search and inspector); engine cards keep the engine's own data.
        if extra_cdb and Path(extra_cdb).is_file():
            try:
                self._load_cdb(extra_cdb, only_missing=True)
            except Exception:
                pass
        if strings_path and strings_path.is_file():
            self._load_strings(strings_path)
        if extra_strings and Path(extra_strings).is_file():
            self._load_strings(extra_strings, only_missing=True)

    def _load_cdb(self, cdb_path: Path, only_missing: bool = False):
        con = sqlite3.connect(f"file:{cdb_path}?immutable=1", uri=True)
        try:
            q = (
                "SELECT d.id, d.alias, d.setcode, d.type, d.atk, d.def, d.level, d.race, d.attribute, "
                "t.name, t.desc, "
                "t.str1, t.str2, t.str3, t.str4, t.str5, t.str6, t.str7, t.str8, "
                "t.str9, t.str10, t.str11, t.str12, t.str13, t.str14, t.str15, t.str16 "
                "FROM datas d JOIN texts t ON d.id = t.id"
            )
            for row in con.execute(q):
                code = int(row[0])
                if only_missing and code in self.cards:
                    continue
                raw_level = int(row[6])
                level = raw_level & 0xFF
                lscale = (raw_level >> 24) & 0xFF
                rscale = (raw_level >> 16) & 0xFF
                ctype = int(row[3])
                atk = int(row[4])
                defense = int(row[5])
                race = int(row[7])
                attrib = int(row[8])
                self.cards[code] = {
                    "code": code,
                    "alias": int(row[1]),
                    "setcode": int(row[2]),
                    "type": ctype,
                    "frame": card_frame_kind(ctype),
                    "type_label": card_type_label(ctype),
                    "atk": atk,
                    "def": defense,
                    "level": level,
                    "lscale": lscale,
                    "rscale": rscale,
                    "race": RACE_NAMES.get(race, ""),
                    "attribute": ATTR_NAMES.get(attrib, ""),
                    "name": row[9] or f"Card#{code}",
                    "desc": row[10] or "",
                    "strings": [s or "" for s in row[11:27]],
                }
                if code in STRING_FIXES:
                    for i, txt in STRING_FIXES[code].items():
                        self.cards[code]["strings"][i] = txt
        finally:
            con.close()

    def _load_strings(self, strings_path: Path, only_missing: bool = False):
        import unicodedata
        if not hasattr(self, "setnames"):
            self.setnames: Dict[str, int] = {}
        for line in strings_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("!system "):
                parts = line.split(" ", 2)
                if len(parts) >= 3:
                    try:
                        sid = int(parts[1])
                        if not (only_missing and sid in self.system_strings):
                            self.system_strings[sid] = parts[2].strip()
                    except ValueError:
                        pass
            elif line.startswith("!counter "):  # 2026-12-03: counter names for the board (魔力カウンター ...)
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    try:
                        cid = int(parts[1], 16)
                    except ValueError:
                        continue
                    if not hasattr(self, "counter_names"):
                        self.counter_names: Dict[int, str] = {}
                    if not (only_missing and cid in self.counter_names):
                        self.counter_names[cid] = parts[2].strip()
            elif line.startswith("!setname "):
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    try:
                        sc = int(parts[1], 16)
                    except ValueError:
                        continue
                    raw_name = parts[2].strip()
                    for piece in re.split(r"[（()）]", raw_name):
                        norm = unicodedata.normalize("NFKC", piece).strip().casefold()
                        if norm:
                            self.setnames.setdefault(norm, sc)

    def get(self, code: int) -> Optional[Dict[str, Any]]:
        if not code:
            return None
        return self.cards.get(int(code))

    def name(self, code: int) -> str:
        if not code:
            return "裏向きカード"
        c = self.cards.get(int(code))
        return c["name"] if c else f"Card#{code}"

    def effect_desc(self, code: int, effect_idx: int) -> str:
        if effect_idx is None or effect_idx <= 0:
            return ""
        if effect_idx >= CARD_EFFECT_OFFSET:
            idx = effect_idx - CARD_EFFECT_OFFSET
            if idx >= 16:
                return ""
            c = self.cards.get(int(code)) if code else None
            if c and 0 <= idx < len(c["strings"]) and c["strings"][idx]:
                return c["strings"][idx]
            return f"効果{idx + 1}"
        s = self.system_strings.get(effect_idx)
        if s:
            if code:
                s = s.replace("[%ls]", self.name(code))
            return s
        return ""

    def raw_effect_desc(self, desc: int, fallback_code: int = 0) -> str:
        """Decode raw YGOPro MSG_CHAINING description (desc < 10000: system string; else (code<<4)|idx)."""
        if desc is None or desc <= 0:
            return ""
        if desc < 10000:
            return self.effect_desc(fallback_code, desc)
        desc_code = desc >> 4
        idx = desc & 0xF
        c = self.cards.get(desc_code) or (self.cards.get(int(fallback_code)) if fallback_code else None)
        if c and 0 <= idx < len(c["strings"]) and c["strings"][idx]:
            return c["strings"][idx]
        return ""

    def format_action(
        self,
        action: Dict[str, Any],
        message: str,
        obs_action_row: Optional[List[int]] = None,
        hidden: bool = False,
        actor: int = 0,
        viewer: int = 0,
        spectate: bool = False,
    ) -> Dict[str, Any]:
        act = action.get("act", "None")
        phase = action.get("phase", "None")
        spec = action.get("spec", "")
        code = int(action.get("code") or 0)
        eff = int(action.get("effect") if action.get("effect") is not None else -1)
        pos = int(action.get("position") or 0)
        place = int(action.get("place") or 0)
        number = int(action.get("number") or 0)
        finish = bool(action.get("finish", False))

        card_name = "裏向きカード" if hidden else (self.name(code) if code else "")
        zone_lbl = spec_to_zone_label(spec, actor=actor, viewer=viewer, spectate=spectate)
        eff_txt = "" if hidden else self.effect_desc(code, eff)

        if phase and phase != "None":
            label = PHASE_ACT_JA.get(phase, f"{phase}フェイズへ")
            kind = "phase"
        elif finish:
            label = "選択を確定（完了）"
            kind = "finish"
        elif act == "Cancel":
            if message == "select_chain":
                label = "チェーンしない（キャンセル）"
            elif message in ("select_yesno", "select_effectyn"):
                label = "いいえ（発動しない）"
            else:
                label = "キャンセル"
            kind = "cancel"
        elif message == "select_position":
            pos_lbl = POS_JA.get(pos, f"表示形式({pos})")
            label = f"{card_name}：{pos_lbl}" if card_name else pos_lbl
            kind = "position"
        elif message in ("select_place", "select_disfield"):
            label = place_to_label(place, actor=actor, viewer=viewer, spectate=spectate)
            kind = "place"
        elif message == "announce_number":
            label = f"数字「{number}」を宣言"
            kind = "number"
        elif message == "announce_attrib":
            attr_id = int(obs_action_row[11]) if obs_action_row is not None else 0
            attr_name = ATTRIB_ID_TO_NAME.get(attr_id, f"属性#{attr_id}")
            label = f"属性「{attr_name}」を宣言"
            kind = "attrib"
        elif message == "announce_race":
            # 2026-12-11: native engine announce-race build (experiments/announce-race-native-20261211);
            # snapshot rows carry the race bit, the obs row has race_to_id (1..26) in the place column
            race_bit = int(action.get("race") or 0)
            if not race_bit and obs_action_row is not None and int(obs_action_row[10]) > 0:
                race_bit = 1 << (int(obs_action_row[10]) - 1)
            label = f"種族「{RACE_NAMES.get(race_bit, f'種族#{race_bit}')}」を宣言"
            kind = "race"
        elif message == "announce_card":
            label = f"宣言：{card_name}"
            kind = "card"
        elif message == "select_yesno":
            if eff_txt:
                label = f"はい：{eff_txt}"
            elif card_name:
                label = f"はい：{card_name}"
            else:
                label = "はい"
            kind = "yesno"
        elif message == "select_effectyn":
            base = f"はい：{card_name}" if card_name else "はい（発動する）"
            if zone_lbl:
                base += f" [{zone_lbl}]"
            if eff_txt and eff_txt != card_name:
                base += f" ({eff_txt})"
            label = base
            kind = "effectyn"
        elif message == "select_option":
            label = eff_txt or (f"{card_name}の効果" if card_name else f"選択肢 {action['index'] + 1}")
            kind = "option"
        elif message in ("select_card", "select_tribute", "select_unselect_card", "select_sum"):
            label = f"{card_name}" if card_name else (zone_lbl or f"選択 {action['index'] + 1}")
            if zone_lbl and card_name:
                label += f" [{zone_lbl}]"
            kind = "select"
        else:
            act_lbl = ACT_JA.get(act, act)
            parts = [act_lbl]
            if card_name:
                parts.append(card_name)
            if zone_lbl:
                parts.append(f"[{zone_lbl}]")
            if eff_txt and eff_txt not in (card_name, "通常召喚", "特殊召喚", "発動", "セット", "攻撃"):
                parts.append(f"({eff_txt})")
            label = " ".join(parts)
            kind = act.lower()

        return {
            "index": int(action["index"]),
            "act": act,
            "phase": phase,
            "spec": spec,
            "place": place,
            "finish": finish,
            "position": pos,
            "number": number,
            "effect": -1 if hidden else eff,
            "code": 0 if hidden else code,
            "card_name": card_name,
            "zone_label": zone_lbl,
            "effect_text": eff_txt,
            "label": label,
            "kind": kind,
        }
