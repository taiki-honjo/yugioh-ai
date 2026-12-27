"""Card effect target & resolution suggestions for /live interactive board."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from .card_db import (
    ATTR_NAMES,
    RACE_NAMES,
    TYPE_FUSION,
    TYPE_LINK,
    TYPE_MONSTER,
    TYPE_PENDULUM,
    TYPE_RITUAL,
    TYPE_SPELL,
    TYPE_SYNCHRO,
    TYPE_TRAP,
    TYPE_TUNER,
    TYPE_XYZ,
)
from .catalog import get_deck_entry


def _norm(s: str) -> str:
    # Normalize fullwidth ASCII/spaces while keeping circled numbers ①-⑤ distinct
    out = []
    for ch in s or "":
        if ch in "①②③④⑤":
            out.append(ch)
        else:
            out.append(unicodedata.normalize("NFKC", ch))
    return "".join(out).strip()


def _card_summary(c: Dict[str, Any], source_zone: str, remaining: int, stems: set) -> Dict[str, Any]:
    has_img = str(c["code"]) in stems or (bool(c.get("alias")) and str(int(c["alias"])) in stems)
    return {
        "code": c["code"],
        "name": c["name"],
        "frame": c["frame"],
        "type_label": c["type_label"],
        "atk": c["atk"],
        "def": c["def"],
        "level": c["level"],
        "attribute": c["attribute"],
        "race": c["race"],
        "source_zone": source_zone,
        "remaining": remaining,
        "has_image": has_img,
    }


def _has_setcode(card_setcode: int, target_sc: int) -> bool:
    if not card_setcode or not target_sc:
        return False
    sub = target_sc & 0xF000
    base = target_sc & 0x0FFF
    for i in range(4):
        part = (card_setcode >> (16 * i)) & 0xFFFF
        if not part:
            continue
        if sub == 0:
            if (part & 0x0FFF) == base:
                return True
        else:
            if part == target_sc:
                return True
    return False


def _match_quoted(c: Dict[str, Any], db: Any, quote: str, mentioned_mode: bool) -> bool:
    nq = _norm(quote).casefold()
    cname = _norm(c["name"]).casefold()
    if mentioned_mode:
        cdesc = _norm(c.get("desc", "")).casefold()
        return f"「{nq}」" in cdesc or cname == nq
    if cname == nq:
        return True
    setnames = getattr(db, "setnames", {}) or {}
    sc = setnames.get(nq)
    if sc and _has_setcode(c.get("setcode", 0), sc):
        return True
    return nq in cname


def _extract_clauses(desc: str) -> List[Tuple[str, str]]:
    text = _norm(desc).replace("\r\n", "\n").replace("\r", "\n")
    if not text:
        return []
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    clauses: List[Tuple[str, str]] = []
    cur_label = "効果"
    cur_lines: List[str] = []
    for ln in lines:
        if ln.startswith("このカード名の") and ("しか使用できない" in ln or "しか発動できない" in ln):
            continue
        if ln.startswith("このカードは") and ("でのみ特殊召喚できる" in ln or "でしか特殊召喚できない" in ln):
            continue
        m = re.match(r"^([①②③④⑤])[:：](.*)$", ln)
        if m:
            if cur_lines:
                clauses.append((cur_label, "\n".join(cur_lines)))
            cur_label = m.group(1)
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_lines:
        clauses.append((cur_label, "\n".join(cur_lines)))
    return clauses


def _parse_destinations(sentence: str) -> Optional[List[str]]:
    if any(bad in sentence for bad in ("無効", "できない", "ドローする", "確認", "宣言する")):
        return None
    if sentence.startswith("●") and sentence.endswith("効果"):
        return None
    if "手札に加えるか特殊召喚" in sentence or ("手札に加える" in sentence and "特殊召喚する" in sentence and "か" in sentence):
        return ["hand", "mzone"]
    if "手札に加えるか" in sentence and "セットする" in sentence:
        return ["hand", "szone_facedown"]
    if "手札に加える" in sentence:
        return ["hand"]
    if "融合召喚する" in sentence or "S召喚する" in sentence or "L召喚する" in sentence or "X召喚する" in sentence or "特殊召喚する" in sentence:
        return ["mzone"]
    if "フィールドゾーンに" in sentence and ("置く" in sentence or "発動" in sentence):
        return ["szone"]
    if "表側表示で置く" in sentence:
        return ["szone"]
    if "セットする" in sentence:
        return ["szone_facedown"]
    if "墓地へ送る" in sentence:
        return ["grave"]
    return None


def _parse_sources(sentence: str, destinations: List[str]) -> List[str]:
    if "mzone" in destinations and any(k in sentence for k in ("融合召喚する", "S召喚する", "L召喚する", "X召喚する")):
        return ["extra"]
    sources: List[str] = []
    if "EXデッキ・デッキ" in sentence or "デッキ・EXデッキ" in sentence:
        sources.extend(["deck", "extra"])
    else:
        if re.search(r"(?<![A-Z])デッキ", sentence) and "デッキの一番" not in sentence and "デッキに戻" not in sentence:
            sources.append("deck")
        if "EXデッキ" in sentence and "EXデッキに戻" not in sentence:
            sources.append("extra")
    if "墓地" in sentence and "墓地へ送" not in sentence and "墓地に存在しない" not in sentence and "墓地に「" not in sentence:
        sources.append("grave")
    if "手札" in sentence and "手札に加え" not in sentence and "手札を" not in sentence:
        sources.append("hand")
    if "除外状態の" in sentence or "除外されている" in sentence:
        sources.append("removed")
    if not sources:
        if "hand" in destinations or "szone" in destinations or "szone_facedown" in destinations or "grave" in destinations:
            sources.append("deck")
        else:
            sources.append("deck")
    out = []
    for s in sources:
        if s not in out:
            out.append(s)
    return out


def _strip_clause_prefix(frag: str, keep_target_clause: bool = False) -> str:
    frag = _norm(frag)
    frag = re.sub(r"^[①②③④⑤][:：]", "", frag).strip()
    if not keep_target_clause:
        for marker in ("発動できる。", "発動する。"):
            if marker in frag:
                tail = frag.split(marker, 1)[1].strip()
                if tail:
                    frag = tail
    # Strip activation costs before comma (e.g. "手札から魔法・罠カード1枚を捨て、")
    frag = re.sub(r"^[^。、]*?(?:を捨て|をリリースし|を除外し|をデッキに戻し|LPを\d+払[いっ]て?)、", "", frag)
    return frag


def _build_filter(fragment: str, self_name: str, db: Any, grave_names: set, keep_target_clause: bool = False) -> Tuple[Any, bool]:
    frag = _strip_clause_prefix(fragment, keep_target_clause=keep_target_clause)

    exclude_names = set()
    for m in re.finditer(r"「([^」]+)」(?:以外の|を除く)", frag):
        exclude_names.add(_norm(m.group(1)).casefold())
    if "このカード名以外の" in frag:
        exclude_names.add(_norm(self_name).casefold())
    exclude_pendulum = "Pモンスター以外の" in frag
    exclude_ritual = "儀式モンスター以外の" in frag
    exclude_not_in_grave = "同名カードが自分の墓地に存在しない" in frag

    mentioned_quotes = re.findall(r"「([^」]+)」(?:のカード名が記された|を融合素材とする)", frag)
    cleaned = re.sub(r"「[^」]+」(?:以外の|を除く|のカード名が記された|を融合素材とする)", " ", frag)
    cleaned = re.sub(r"自分フィールドに「[^」]+」[^。、]*", " ", cleaned)
    include_quotes = re.findall(r"「([^」]+)」", cleaned)

    req_monster = "モンスター" in cleaned and not ("魔法・罠" in cleaned)
    req_st = "魔法・罠" in cleaned
    req_spell = any(k in cleaned for k in ("魔法カード", "通常魔法", "速攻魔法", "儀式魔法", "フィールド魔法", "装備魔法", "永続魔法")) and not req_st
    req_trap = any(k in cleaned for k in ("罠カード", "通常罠", "永続罠", "カウンター罠")) and not req_st
    req_fusion = "融合モンスター" in cleaned or "融合召喚" in cleaned
    req_synchro = "Sモンスター" in cleaned
    req_xyz = "Xモンスター" in cleaned
    req_link = "Lモンスター" in cleaned
    req_ritual = "儀式モンスター" in cleaned
    req_tuner = "チューナー" in cleaned and "チューナー以外の" not in cleaned
    req_non_tuner = "チューナー以外の" in cleaned

    req_spell_sub = 0
    if "速攻魔法" in cleaned:
        req_spell_sub |= 0x10000
    if "永続魔法" in cleaned or "永続罠" in cleaned:
        req_spell_sub |= 0x20000
    if "装備魔法" in cleaned:
        req_spell_sub |= 0x40000
    if "フィールド魔法" in cleaned:
        req_spell_sub |= 0x80000
    if "儀式魔法" in cleaned:
        req_spell_sub |= 0x80
    if "カウンター罠" in cleaned:
        req_spell_sub |= 0x100000

    attrs = [a for a in ATTR_NAMES.values() if f"{a}属性" in cleaned or re.search(rf"{a}・[^属性]*属性|・{a}属性", cleaned)]
    races = [r for r in RACE_NAMES.values() if r in cleaned]

    lv_max = lv_min = lv_eq = None
    m_lv = re.search(r"レベル(\d+)(以下|以上|の)", cleaned)
    if m_lv:
        v = int(m_lv.group(1))
        if m_lv.group(2) == "以下":
            lv_max = v
        elif m_lv.group(2) == "以上":
            lv_min = v
        else:
            lv_eq = v
    atk_max = None
    m_atk = re.search(r"攻撃力(\d+)以下", cleaned)
    if m_atk:
        atk_max = int(m_atk.group(1))

    has_any_constraint = any([
        exclude_names, exclude_pendulum, exclude_ritual, exclude_not_in_grave,
        mentioned_quotes, include_quotes, req_monster, req_st, req_spell, req_trap,
        req_fusion, req_synchro, req_xyz, req_link, req_ritual, req_tuner, req_non_tuner,
        req_spell_sub, attrs, races, lv_max is not None, lv_min is not None, lv_eq is not None,
        atk_max is not None,
    ])

    def matches(c: Dict[str, Any]) -> bool:
        if not has_any_constraint:
            return False
        cname = _norm(c["name"]).casefold()
        if cname in exclude_names:
            return False
        if exclude_not_in_grave and cname in grave_names:
            return False
        ctype = c["type"]
        if exclude_pendulum and (ctype & TYPE_PENDULUM):
            return False
        if exclude_ritual and (ctype & TYPE_RITUAL):
            return False
        if req_monster and not (ctype & TYPE_MONSTER):
            return False
        if req_st and not (ctype & (TYPE_SPELL | TYPE_TRAP)):
            return False
        if req_spell and not (ctype & TYPE_SPELL):
            return False
        if req_trap and not (ctype & TYPE_TRAP):
            return False
        if req_fusion and not (ctype & TYPE_FUSION):
            return False
        if req_synchro and not (ctype & TYPE_SYNCHRO):
            return False
        if req_xyz and not (ctype & TYPE_XYZ):
            return False
        if req_link and not (ctype & TYPE_LINK):
            return False
        if req_ritual and not (ctype & TYPE_RITUAL):
            return False
        if req_tuner and not (ctype & TYPE_TUNER):
            return False
        if req_non_tuner and (ctype & TYPE_TUNER):
            return False
        if req_spell_sub and not (ctype & req_spell_sub):
            return False
        if attrs and c.get("attribute") not in attrs:
            return False
        if races and c.get("race") not in races:
            return False
        if lv_max is not None and (not (ctype & TYPE_MONSTER) or c["level"] > lv_max or (ctype & (TYPE_XYZ | TYPE_LINK))):
            return False
        if lv_min is not None and (not (ctype & TYPE_MONSTER) or c["level"] < lv_min or (ctype & (TYPE_XYZ | TYPE_LINK))):
            return False
        if lv_eq is not None and (not (ctype & TYPE_MONSTER) or c["level"] != lv_eq or (ctype & (TYPE_XYZ | TYPE_LINK))):
            return False
        if atk_max is not None and (not (ctype & TYPE_MONSTER) or c["atk"] < 0 or c["atk"] > atk_max):
            return False
        if mentioned_quotes:
            if not any(_match_quoted(c, db, q, True) for q in mentioned_quotes):
                return False
        if include_quotes:
            if not any(_match_quoted(c, db, q, False) for q in include_quotes):
                return False
        return True

    return matches, has_any_constraint


def _load_deck_pools(db: Any, deck_id: str, cards: List[Dict[str, Any]]) -> Tuple[Dict[int, int], Dict[int, int]]:
    deck = get_deck_entry(deck_id)
    main_counts: Counter = Counter()
    extra_counts: Counter = Counter()
    section = "main"
    for line in Path(deck["ydk"]).read_text().splitlines():
        s = line.strip()
        if s == "#extra":
            section = "extra"
        elif s == "!side":
            break
        elif s.isdigit():
            code = int(s)
            if section == "extra":
                extra_counts[code] += 1
            else:
                main_counts[code] += 1

    for c in cards or []:
        if c.get("owner") != "self":
            continue
        code = int(c.get("code") or 0)
        if not code:
            continue
        zone = c.get("zone")
        if zone in ("hand", "mzone", "szone", "grave", "removed"):
            if main_counts.get(code, 0) > 0:
                main_counts[code] -= 1
            elif extra_counts.get(code, 0) > 0:
                extra_counts[code] -= 1

    self_extra = [c for c in (cards or []) if c.get("owner") == "self" and c.get("zone") == "extra" and int(c.get("code") or 0) > 0]
    if self_extra:
        extra_counts = Counter(int(c["code"]) for c in self_extra)

    return dict(main_counts), dict(extra_counts)


def effect_suggestions(
    db: Any,
    card_code: int,
    deck_id: str,
    cards: List[Dict[str, Any]],
    source_zone: Optional[str] = None,
) -> Dict[str, Any]:
    from .live_analysis import _available_image_stems

    meta = db.get(int(card_code))
    if not meta:
        raise ValueError(f"未登録のカードIDです: {card_code}")

    main_counts, extra_counts = _load_deck_pools(db, deck_id, cards)
    stems = _available_image_stems()

    grave_codes = Counter(int(c["code"]) for c in (cards or []) if c.get("owner") == "self" and c.get("zone") == "grave" and int(c.get("code") or 0) > 0)
    hand_codes = Counter(int(c["code"]) for c in (cards or []) if c.get("owner") == "self" and c.get("zone") == "hand" and int(c.get("code") or 0) > 0)
    removed_codes = Counter(int(c["code"]) for c in (cards or []) if c.get("owner") == "self" and c.get("zone") == "removed" and int(c.get("code") or 0) > 0)
    grave_names = {_norm(db.name(code)).casefold() for code in grave_codes}

    zone_pools: Dict[str, Dict[int, int]] = {
        "deck": {k: v for k, v in main_counts.items() if v > 0},
        "extra": {k: v for k, v in extra_counts.items() if v > 0},
        "grave": dict(grave_codes),
        "hand": dict(hand_codes),
        "removed": dict(removed_codes),
    }

    clauses = _extract_clauses(meta.get("desc", ""))
    options: List[Dict[str, Any]] = []

    for clause_id, clause_text in clauses:
        # Skip negation clauses like Ash Blossom / Dominus Impulse
        if "以下のいずれかの効果を含む" in clause_text and "無効" in clause_text:
            continue
        steps: List[Dict[str, Any]] = []
        sub_lines = [s.strip() for s in re.split(r"\n|(?<=。)", clause_text) if s.strip()]
        is_grave_clause = "墓地に存在する" in clause_text or "墓地のこのカード" in clause_text or "墓地へ送られた場合" in clause_text
        is_hand_clause = "手札から" in clause_text or "このカードを手札から" in clause_text

        prev_target_sent: Optional[str] = None
        for sent in sub_lines:
            if re.search(r"このカードを(?:手札から)?特殊召喚する", sent) and "、このカードを" not in sent:
                steps.append({
                    "kind": "self_summon",
                    "description": sent,
                    "destinations": ["mzone"],
                    "sources": [source_zone or "hand"],
                    "candidates": [_card_summary(meta, source_zone or "hand", 1, stems)],
                })
                prev_target_sent = sent
                continue

            dests = _parse_destinations(sent)
            if not dests:
                if any(k in sent for k in ("対象として発動", "宣言して発動", "選んで発動", "墓地へ送")):
                    prev_target_sent = sent
                continue

            if "このカードを" in sent and not any(w in sent for w in ("デッキ", "EXデッキ", "墓地から", "対象の", "モンスター", "カード1枚", "1体")):
                prev_target_sent = sent
                continue

            # If sentence refers back to declared/targeted card ("そのカード", "対象の", "宣言した")
            filter_text = sent
            referential = any(k in sent for k in ("そのカード", "そのモンスター", "対象の", "宣言した"))
            if referential and prev_target_sent:
                cleaned_prev = _strip_clause_prefix(prev_target_sent, keep_target_clause=True)
                filter_text = f"{cleaned_prev} {sent}"

            sources = _parse_sources(filter_text, dests)
            matcher, has_constraint = _build_filter(filter_text, meta["name"], db, grave_names, keep_target_clause=bool(referential and prev_target_sent))
            if not has_constraint:
                prev_target_sent = sent
                continue

            cands: List[Dict[str, Any]] = []
            seen_keys = set()
            for src in sources:
                pool = zone_pools.get(src, {})
                for code, rem in pool.items():
                    if rem <= 0:
                        continue
                    tmeta = db.get(code)
                    if not tmeta:
                        continue
                    if matcher(tmeta):
                        key = (src, code)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        cands.append(_card_summary(tmeta, src, rem, stems))

            steps.append({
                "kind": "target",
                "description": sent if not referential else f"{sent}（{prev_target_sent[:35]}）",
                "destinations": dests,
                "sources": sources,
                "candidates": cands,
            })
            prev_target_sent = sent

        if steps:
            priority = 0
            if source_zone == "grave" and is_grave_clause:
                priority = 2
            elif source_zone == "hand" and is_hand_clause:
                priority = 2
            elif source_zone in ("mzone", "szone") and not is_grave_clause:
                priority = 1
            options.append({
                "clause_id": clause_id,
                "label": f"{clause_id}：{clause_text.splitlines()[0][:64]}",
                "full_text": clause_text,
                "priority": priority,
                "steps": steps,
            })

    options.sort(key=lambda o: -o["priority"])

    fallback_cards: List[Dict[str, Any]] = []
    for src in ("deck", "extra", "grave"):
        for code, rem in zone_pools[src].items():
            if rem <= 0:
                continue
            tmeta = db.get(code)
            if tmeta:
                fallback_cards.append(_card_summary(tmeta, src, rem, stems))

    ctype = meta["type"]
    is_spell_or_trap = bool(ctype & (TYPE_SPELL | TYPE_TRAP))
    stays_on_field = bool(ctype & (0x20000 | 0x40000 | 0x80000))
    auto_grave_after = is_spell_or_trap and not stays_on_field
    is_field_spell = bool(ctype & 0x80000)

    return {
        "card": _card_summary(meta, source_zone or "hand", 1, stems),
        "is_spell_or_trap": is_spell_or_trap,
        "is_field_spell": is_field_spell,
        "auto_grave_after": auto_grave_after,
        "options": options,
        "fallback_cards": fallback_cards,
    }
