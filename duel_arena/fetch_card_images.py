"""Download local card images for Duel Arena decks into duel_arena/card_images/."""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Set

from .catalog import CARDS_CDB_JA, DECK_CATALOG

CARD_IMAGES_DIR = Path(__file__).resolve().parent / "card_images"
YGOPRODECK_IMG_URL = "https://images.ygoprodeck.com/images/cards_small/{code}.jpg"
YGOPRODECK_API_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php?id={code}"

# Extra token/related codes that may appear during duels with the 5 decks
EXTRA_TOKENS = [
    27204312,  # 原始生命態トークン (Primal Being Token)
    52340445,  # 閃刀姫トークン (Sky Striker Ace Token)
]


def collect_deck_codes() -> Set[int]:
    codes: Set[int] = set()
    for d in DECK_CATALOG:
        ydk = Path(d["ydk"])
        if not ydk.is_file():
            continue
        for line in ydk.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.isdigit():
                codes.add(int(s))
    return codes


def load_db_meta(codes: Set[int]) -> Dict[int, Dict[str, str]]:
    meta: Dict[int, Dict[str, str]] = {}
    if not CARDS_CDB_JA.is_file():
        return meta
    con = sqlite3.connect(f"file:{CARDS_CDB_JA}?immutable=1", uri=True)
    try:
        for code in codes:
            row = con.execute(
                "SELECT d.alias, t.name FROM datas d LEFT JOIN texts t ON d.id = t.id WHERE d.id = ?",
                (code,),
            ).fetchone()
            if row:
                meta[code] = {"alias": int(row[0] or 0), "name": row[1] or f"Card#{code}"}
    finally:
        con.close()
    return meta


def download_image(code: int, dest: Path, timeout: float = 15.0) -> bool:
    url = YGOPRODECK_IMG_URL.format(code=code)
    req = urllib.request.Request(url, headers={"User-Agent": "DuelArenaImageFetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
            if len(data) < 500:
                return False
            dest.write_bytes(data)
            return True
    except urllib.error.HTTPError:
        return False
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Fetch card images for Duel Arena decks.")
    parser.add_argument("--force", action="store_true", help="Re-download existing images.")
    parser.add_argument("--delay", type=float, default=0.07, help="Delay between HTTP requests (seconds).")
    args = parser.parse_args()

    CARD_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    codes = collect_deck_codes()
    for t in EXTRA_TOKENS:
        codes.add(t)
    meta = load_db_meta(codes)
    sorted_codes = sorted(codes)

    downloaded = 0
    skipped = 0
    missing: List[Dict[str, object]] = []

    print(f"Target cards: {len(sorted_codes)} -> {CARD_IMAGES_DIR}")
    for i, code in enumerate(sorted_codes, 1):
        dest = CARD_IMAGES_DIR / f"{code}.jpg"
        if dest.is_file() and dest.stat().st_size > 500 and not args.force:
            skipped += 1
            continue

        ok = download_image(code, dest)
        if not ok:
            alias = int(meta.get(code, {}).get("alias") or 0)
            if alias > 0:
                time.sleep(args.delay)
                ok = download_image(alias, dest)
        if ok:
            downloaded += 1
        else:
            name = meta.get(code, {}).get("name", f"Card#{code}")
            missing.append({"code": code, "name": name})
            print(f"  [MISS] {code} ({name})")
        if i % 25 == 0 or i == len(sorted_codes):
            print(f"  Progress: {i}/{len(sorted_codes)} (downloaded={downloaded}, skipped={skipped}, missing={len(missing)})")
        time.sleep(args.delay)

    report = {
        "total": len(sorted_codes),
        "downloaded": downloaded,
        "skipped": skipped,
        "missing": missing,
    }
    (CARD_IMAGES_DIR / "_missing.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done: total={len(sorted_codes)}, available={len(sorted_codes) - len(missing)}, missing={len(missing)}")


if __name__ == "__main__":
    main()
