"""Card data for display in the Duel Arena: the latest Japanese card database and images of all cards (user request 2026-11-19).

  python3 -m duel_arena.fetch_card_data cdb      # latest ja-JP cards.cdb + strings.conf (mycard/ygopro-database) -> card_data/
  python3 -m duel_arena.fetch_card_data images   # images of every card (engine DB + latest DB) -> card_images/ (resumable)

Display only: the engine (game rules, training, replays) keeps its own cards.cdb / scripts; cards that exist only in the
latest DB can be looked at (name, text, image) but not played until the engine gets their scripts.
Images: YGOPro English CDN (cdn02.moecube.com:444/images/ygopro-images-en-US/{code}.jpg) with fallback to
images.ygoprodeck.com cards_small, including alternate artworks (alias != 0, user request 2026-12-22).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .catalog import CARDS_CDB_JA

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "card_data"
LATEST_CDB = DATA_DIR / "ja-latest-cards.cdb"
LATEST_STRINGS = DATA_DIR / "ja-latest-strings.conf"
MANIFEST = DATA_DIR / "manifest.json"
MISSES = DATA_DIR / "image-misses.json"
IMAGES_DIR = HERE / "card_images"
SRC = "https://raw.githubusercontent.com/mycard/ygopro-database/master/locales/ja-JP/{name}"
COMMITS = "https://api.github.com/repos/mycard/ygopro-database/commits?path=locales/ja-JP/{name}&per_page=1"
IMG_SOURCES = (
    "https://cdn02.moecube.com:444/images/ygopro-images-en-US/{code}.jpg",
    "https://images.ygoprodeck.com/images/cards_small/{code}.jpg",
)
UA = {"User-Agent": "DuelArenaCardFetcher/1.0"}


def _get(url: str, timeout: float = 60.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def fetch_cdb() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    man = {"source": "github.com/mycard/ygopro-database locales/ja-JP", "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for name, dest in (("cards.cdb", LATEST_CDB), ("strings.conf", LATEST_STRINGS)):
        data = _get(SRC.format(name=name))
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        if name == "cards.cdb":
            con = sqlite3.connect(f"file:{tmp}?immutable=1", uri=True)
            n = con.execute("select count(*) from datas").fetchone()[0]
            con.close()
            if n < 10000:
                raise RuntimeError(f"downloaded cards.cdb looks wrong ({n} cards)")
            man["cards"] = n
        tmp.replace(dest)
        try:
            c = json.loads(_get(COMMITS.format(name=name)))[0]
            man[f"{name}_commit"] = {"sha": c["sha"], "date": c["commit"]["committer"]["date"]}
        except Exception as exc:  # informational only
            man[f"{name}_commit"] = {"error": repr(exc)}
        man[f"{name}_sha256"] = hashlib.sha256(data).hexdigest()
    eng = sqlite3.connect(f"file:{CARDS_CDB_JA}?immutable=1", uri=True)
    ids = {r[0] for r in eng.execute("select id from datas")}
    eng.close()
    lat = sqlite3.connect(f"file:{LATEST_CDB}?immutable=1", uri=True)
    new = [r[0] for r in lat.execute("select id from datas") if r[0] not in ids]
    lat.close()
    man["not_in_engine_db"] = len(new)
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(man, ensure_ascii=False, indent=1))


def _codes() -> list:
    """All card codes across engine DB and latest DB, including alternate artworks (alias != 0)."""
    return sorted(_card_rows().keys())


def _card_rows() -> dict:
    rows, names = {}, {}
    for p in (CARDS_CDB_JA, LATEST_CDB):
        if not Path(p).is_file():
            continue
        con = sqlite3.connect(f"file:{p}?immutable=1", uri=True)  # immutable: never touch the WAL side files
        for code, alias, name in con.execute("select d.id, d.alias, t.name from datas d join texts t on d.id = t.id"):
            rows[int(code)] = (int(alias or 0), name)
            names[int(code)] = name
        con.close()
    return {c: (a, n, names) for c, (a, n) in rows.items()}


def _is_duplicate(code: int, alias: int, name: str, names: dict) -> bool:
    """Same card under another code (user request 2026-11-19: no duplicate images): alternate artworks
    (|alias - code| < 10) and same-name copies such as the many 幻獣機トークン codes. The server serves the alias' image."""
    return bool(alias) and (abs(alias - code) < 10 or names.get(alias) == name)


def prune_duplicates() -> None:
    removed = 0
    for code, (alias, name, names) in _card_rows().items():
        if not _is_duplicate(code, alias, name, names):
            continue
        if not any((IMAGES_DIR / f"{alias}{e}").is_file() for e in (".jpg", ".png", ".webp")):
            continue  # keep it when the base card has no image of its own
        for e in (".jpg", ".jpeg", ".png", ".webp"):
            f = IMAGES_DIR / f"{code}{e}"
            if f.is_file():
                f.unlink()
                removed += 1
    print(f"removed {removed} duplicate images", flush=True)


def _fetch_one_image(code: int) -> tuple[bytes | None, bool]:
    """Try each image source in order. Returns (jpeg_bytes, all_404)."""
    all_404 = True
    for tmpl in IMG_SOURCES:
        try:
            data = _get(tmpl.format(code=code), timeout=20)
            if len(data) > 500 and data[:2] == b"\xff\xd8":
                return data, False
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            all_404 = False
            if exc.code == 429:
                print("rate limited; sleeping 60 s", flush=True)
                time.sleep(60)
        except Exception:
            all_404 = False
    return None, all_404


def fetch_images(delay: float = 0.12) -> None:
    IMAGES_DIR.mkdir(exist_ok=True)
    misses = set(json.loads(MISSES.read_text())) if MISSES.is_file() else set()
    todo = [c for c in _codes() if c not in misses and not any((IMAGES_DIR / f"{c}{e}").is_file() for e in (".jpg", ".png", ".webp"))]
    print(f"images to fetch: {len(todo)} (known misses {len(misses)})", flush=True)
    ok = 0
    for i, code in enumerate(todo, 1):
        t0 = time.monotonic()
        data, all_404 = _fetch_one_image(code)
        if data is not None:
            tmp = IMAGES_DIR / f".{code}.tmp"
            tmp.write_bytes(data)
            tmp.replace(IMAGES_DIR / f"{code}.jpg")
            ok += 1
        elif all_404:
            misses.add(code)
        if i % 200 == 0 or i == len(todo):
            MISSES.write_text(json.dumps(sorted(misses)) + "\n")
            print(f"{i}/{len(todo)} fetched {ok} misses {len(misses)}", flush=True)
        time.sleep(max(0.0, delay - (time.monotonic() - t0)))
    MISSES.write_text(json.dumps(sorted(misses)) + "\n")
    print(f"DONE fetched {ok}, misses {len(misses)}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "cdb":
        fetch_cdb()
    elif cmd == "images":
        fetch_images()
    elif cmd == "prune":
        prune_duplicates()
    else:
        print(__doc__)
        sys.exit(2)
