"""Local HTTP + JSON API server for Duel Arena with strict serialization, mode gating, and state_version checks."""
from __future__ import annotations

import argparse
import json
import mimetypes
import random
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse, parse_qs

from .card_db import CardDatabase
from .catalog import (
    CARDS_CDB_JA,
    STRINGS_CONF_JA,
    get_catalog_summary,
    get_deck_entry,
    get_environment_hashes,
    validate_match_config,
    verify_startup_diagnostics,
)
from . import self_negate
from .engine import (
    SELF_NEGATE_GUARD,
    DuelSession,
    ModelPool,
    StateVersionConflict,
    build_opening_fixture,
    verify_and_import_replay,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
CARD_IMAGES_DIR = Path(__file__).resolve().parent / "card_images"


def _card_image_exists(code: int, alias: int) -> bool:
    for s in (code, alias):
        if s and any((CARD_IMAGES_DIR / f"{s}{e}").is_file() for e in (".jpg", ".jpeg", ".png", ".webp")):
            return True
    return False


def _in_set(setcode: int, sc) -> bool:
    if not sc:
        return False
    while setcode:
        part = setcode & 0xFFFF
        if (part & 0xFFF) == (sc & 0xFFF) and (part & sc) == sc:
            return True
        setcode >>= 16
    return False


def search_cards(db, query) -> Dict[str, Any]:
    """Card search over the engine DB + the display-only latest DB (user request 2026-11-19).
    q: words (all must match name, or name/text with in=text); newest first by default."""
    import unicodedata
    norm = lambda s: unicodedata.normalize("NFKC", s or "").casefold()
    q = norm(query.get("q", [""])[0]).split()
    in_text = query.get("in", ["name"])[0] == "text"
    only_new = query.get("only", [""])[0] == "new"
    limit = max(1, min(int(query.get("limit", ["60"])[0] or 60), 200))
    sets = getattr(db, "setnames", {})  # archetype names (「ドラゴンテイル」 finds 星辰竜ウルグラ)
    hits = []
    for code, c in db.cards.items():
        if only_new and code in db.engine_codes:
            continue
        a = c.get("alias")
        if a and (abs(a - code) < 10 or (db.cards.get(a) or {}).get("name") == c["name"]):
            continue  # the same card under another code (alternate artwork, same-name copy)
        name = norm(c["name"])
        hay = name + " " + norm(c["desc"]) if in_text else name
        if q and not all(w in hay or _in_set(c.get("setcode", 0), sets.get(w)) for w in q):
            continue
        hits.append((0 if q and all(w in name for w in q) else 1, code, c))
    # name matches first, then the cards new in the latest DB, then by name
    hits.sort(key=lambda h: (h[0], h[1] in db.engine_codes, h[2]["name"]))
    out = []
    for _, code, c in hits[:limit]:
        out.append({k: c[k] for k in ("code", "name", "type_label", "frame", "atk", "def", "level", "race", "attribute", "desc")}
                   | {"playable": code in db.engine_codes, "has_image": _card_image_exists(code, c.get("alias", 0))})
    return {"total": len(hits), "cards": out, "new_in_latest_db": len(db.cards) - len(db.engine_codes)}


class ArenaState:
    def __init__(self):
        self.lock = threading.RLock()
        _cd = Path(__file__).resolve().parent / "card_data"
        self.db = CardDatabase(CARDS_CDB_JA, STRINGS_CONF_JA,
                               extra_cdb=_cd / "ja-latest-cards.cdb", extra_strings=_cd / "ja-latest-strings.conf")
        self.pool = ModelPool()
        self.session: Optional[DuelSession] = None

    def _ensure_session_unlocked(self) -> DuelSession:
        if self.session is None:
            self.session = DuelSession(
                card_db=self.db,
                model_pool=self.pool,
                deck0="Artmage",
                deck1="BrandedDracotail",
                model0_id="artmage-s0090",  # 2026-12-12 adopted (before: artmage-s0130)
                model1_id="dracotail-s0130",  # 2026-12-11 adopted (before: dracotail-s0040)
                ctrl0="human",
                ctrl1="ai",
                mode="practice",
                seed=None,
                use_position_adapter=True,
                reveal_opponent=False,
                show_hint=True,
            )
        return self.session

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return self._ensure_session_unlocked().get_state_unlocked()

    def deck_lists(self) -> Dict[str, Any]:
        with self.lock:
            return self._ensure_session_unlocked().deck_lists()

    def deck_recipe(self, deck_id: str) -> Dict[str, Any]:
        """Card list of a deck before a game (新規対局: 「デッキ内容」)."""
        from .engine import read_ydk_sections
        entry = get_deck_entry(deck_id)
        sec = read_ydk_sections(entry["ydk"])
        def listing(codes):
            counts: Dict[int, int] = {}
            for c in codes:
                counts[c] = counts.get(c, 0) + 1
            out = []
            for c, n in counts.items():
                m = self.db.get(c) or {}
                out.append({"code": c, "name": m.get("name") or self.db.name(c), "frame": m.get("frame", "normal"),
                            "type_label": m.get("type_label", ""), "atk": m.get("atk"), "def": m.get("def"),
                            "level": m.get("level", 0), "race": m.get("race", ""), "attribute": m.get("attribute", ""),
                            "desc": m.get("desc", ""), "visible": True, "controller": -1, "location": 0, "sequence": -1,
                            "position": 1, "count": n, "left": n})
            return out
        return {"decks": [{"seat": -1, "deck_id": deck_id, "deck_name": entry.get("name", deck_id),
                           "main": listing(sec["main"]), "extra": listing(sec["extra"]),
                           "main_total": len(sec["main"]), "extra_total": len(sec["extra"]),
                           "main_left": len(sec["main"]), "extra_left": len(sec["extra"])}]}

    def surrender(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            return self._ensure_session_unlocked().surrender(body.get("state_version"))

    def new_game(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            mode = str(cfg.get("mode", "practice"))
            ctrl0 = str(cfg.get("ctrl0", "human"))
            ctrl1 = str(cfg.get("ctrl1", "ai"))
            deck0 = str(cfg.get("deck0", "Artmage"))
            deck1 = str(cfg.get("deck1", "BrandedDracotail"))
            model0_id = str(cfg.get("model0_id", "artmage-s0090"))
            model1_id = str(cfg.get("model1_id", "dracotail-s0130"))
            use_position_adapter = bool(cfg.get("use_position_adapter", True))

            # Validate config, model weights, and env hashes BEFORE closing existing session
            validate_match_config(mode, ctrl0, deck0, model0_id, ctrl1, deck1, model1_id)
            self.pool.get(model0_id)
            self.pool.get(model1_id)
            get_environment_hashes()

            seed_val = cfg.get("seed")
            if seed_val in ("", None):
                seed_int = None
            else:
                if mode in ("match", "practice"):
                    raise ValueError("対戦・練習モードでは固定seedを指定できません（観戦または検討モードで行ってください）。")
                seed_int = int(seed_val)

            # 2026-12-27: chosen opening hands (検討 / 観戦 only, so they never enter the training records)
            hand0 = [int(c) for c in cfg.get("hand0") or []]
            hand1 = [int(c) for c in cfg.get("hand1") or []]
            custom_fixture = None
            fixture_draw_count = 0
            if hand0 or hand1:
                if mode not in ("review", "spectate"):
                    raise ValueError("初手の指定は検討・観戦モードでのみ使えます。")
                if seed_int is None:
                    seed_int = random.randint(1, 2**31 - 2)
                custom_fixture = build_opening_fixture(deck0, hand0, deck1, hand1, seed_int)
                fixture_draw_count = int(cfg.get("fixture_draw_count", 1))
                if fixture_draw_count not in (0, 1):
                    raise ValueError("fixture_draw_count は 0 または 1 を指定してください。")

            reveal_opponent = bool(cfg.get("reveal_opponent", mode == "spectate" or custom_fixture is not None))
            show_hint = cfg.get("show_hint")
            if show_hint is not None:
                show_hint = bool(show_hint)

            if self.session is not None:
                self.session.close()
                self.session = None

            self.session = DuelSession(
                card_db=self.db,
                model_pool=self.pool,
                deck0=deck0,
                deck1=deck1,
                model0_id=model0_id,
                model1_id=model1_id,
                ctrl0=ctrl0,
                ctrl1=ctrl1,
                mode=mode,
                seed=seed_int,
                use_position_adapter=use_position_adapter,
                reveal_opponent=reveal_opponent,
                show_hint=show_hint,
                custom_fixture=custom_fixture,
                fixture_draw_count=fixture_draw_count,
            )
            sess = self.session
            if cfg.get("auto_advance_ai", mode in ("match", "practice")) and mode != "spectate":
                return sess.run_ai(max_steps=40, max_seconds=3.0)
            return sess.get_state_unlocked()

    def step(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            idx = body.get("action_index")
            if idx is None:
                raise ValueError("action_index が必要です。")
            expected_ver = body.get("state_version")
            sess.human_or_review_step(int(idx), expected_version=expected_ver, auto_pass=bool(body.get("auto_pass", False)))
            if body.get("auto_advance_ai", False):
                return sess.run_ai(
                    max_steps=int(body.get("max_steps", 20)),
                    max_seconds=float(body.get("max_seconds", 2.5)),
                )
            return sess.get_state_unlocked()

    def ai_step(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.ai_step(expected_version=body.get("state_version"))

    def ai_run(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.run_ai(
                max_steps=int(body.get("max_steps", 20)),
                max_seconds=float(body.get("max_seconds", 2.5)),
                expected_version=body.get("state_version"),
            )

    def jump(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.jump_to(
                int(body.get("step_index", 0)),
                expected_version=body.get("state_version"),
            )

    def switch_branch(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            branch_id = str(body.get("branch_id", "main"))
            step_idx = body.get("step_index")
            return sess.switch_branch(
                branch_id,
                step_index=None if step_idx is None else int(step_idx),
                expected_version=body.get("state_version"),
            )

    def undo_own(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.undo_own(expected_version=body.get("state_version"))

    def enter_review(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.enter_review(expected_version=body.get("state_version"))

    def toggle_reveal(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.set_reveal(
                bool(body.get("reveal", False)),
                expected_version=body.get("state_version"),
            )

    def set_hint(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.set_hint(
                bool(body.get("show_hint", True)),
                expected_version=body.get("state_version"),
            )

    def export_replay(self) -> Dict[str, Any]:
        with self.lock:
            sess = self._ensure_session_unlocked()
            return sess.export_replay()

    def import_replay(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            # Close existing session only after closing cleanly; keep backup params if step verification fails
            backup = None
            if self.session is not None:
                s = self.session
                backup = {
                    "deck0": s.deck0,
                    "deck1": s.deck1,
                    "model0_id": s.model0_id,
                    "model1_id": s.model1_id,
                    "ctrl0": s.ctrl[0],
                    "ctrl1": s.ctrl[1],
                    "mode": s.mode,
                    "seed": s.seed,
                    "use_position_adapter": s.use_position_adapter,
                    "reveal_opponent": s.reveal_opponent,
                    "show_hint": s.show_hint,
                    "actions": list(s.action_history),
                    "guard_replaced": dict(s.guard_replaced),
                    "saved_guard_status": json.loads(json.dumps(s.saved_guard_status)) if getattr(s, "saved_guard_status", None) is not None else None,
                    "guard_dirty": bool(getattr(s, "_guard_dirty", False)),
                }
            # Validate schema/hashes cleanly first before closing active session
            if not isinstance(data, dict):
                raise ValueError("リプレイJSONの形式が不正です。")
            if self.session is not None:
                # Close old env before opening candidate env because native benchmark_active is process-wide
                self.session.close()
                self.session = None
            try:
                new_sess = verify_and_import_replay(data, self.db, self.pool)
                self.session = new_sess
                return new_sess.get_state_unlocked()
            except Exception:
                # Roll back previous session if import verification failed
                if backup is not None:
                    try:
                        restored = DuelSession(
                            card_db=self.db,
                            model_pool=self.pool,
                            deck0=backup["deck0"],
                            deck1=backup["deck1"],
                            model0_id=backup["model0_id"],
                            model1_id=backup["model1_id"],
                            ctrl0=backup["ctrl0"],
                            ctrl1=backup["ctrl1"],
                            mode=backup["mode"],
                            seed=backup["seed"],
                            use_position_adapter=backup["use_position_adapter"],
                            reveal_opponent=backup["reveal_opponent"],
                            show_hint=backup["show_hint"],
                        )
                        for a_idx in backup["actions"]:
                            if restored.done:
                                break
                            restored._record_step_and_advance(a_idx)
                        restored.guard_replaced = dict(backup["guard_replaced"])
                        restored.saved_guard_status = backup["saved_guard_status"]
                        restored._guard_dirty = backup["guard_dirty"]
                        restored._sync_active_branch()
                        self.session = restored
                    except Exception:
                        self.session = None
                raise


ARENA = ArenaState()


class ArenaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any):
        pass

    def _send_bytes(self, code: int, body: bytes, content_type: str, cache_control: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Any):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, body, "application/json; charset=utf-8")

    MAX_BODY = 32 * 1024 * 1024  # 2026-12-03 review fix: replay imports are a few MB; refuse anything absurd

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > self.MAX_BODY:
            raise ValueError("リクエストが大きすぎます。")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _handle_error(self, exc: Exception):
        if isinstance(exc, StateVersionConflict):
            try:
                latest = ARENA.get_state()
            except Exception:
                latest = None
            return self._send_json(409, {"error": str(exc), "code": "state_version_conflict", "latest_state": latest})
        if isinstance(exc, PermissionError):
            return self._send_json(403, {"error": str(exc), "code": "forbidden"})
        if isinstance(exc, (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError)):
            return self._send_json(400, {"error": str(exc), "code": "bad_request"})
        traceback.print_exc()
        return self._send_json(500, {"error": "サーバー内部エラーが発生しました。", "code": "internal_error"})

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/live":
                return self._send_bytes(200, (STATIC_DIR / "live.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/live/cards":
                from .live_analysis import card_choices
                query = parse_qs(parsed.query)
                codes_raw = query.get("codes", [""])[0]
                codes = [int(x) for x in codes_raw.split(",") if x.strip().isdigit()] if codes_raw else None
                return self._send_json(200, {"cards": card_choices(ARENA.db, query.get("deck", [None])[0], query.get("q", [""])[0], codes=codes)})
            if path == "/" or path == "/index.html":
                file_path = STATIC_DIR / "index.html"
                return self._send_bytes(200, file_path.read_bytes(), "text/html; charset=utf-8")
            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                target = (STATIC_DIR / rel).resolve()
                # 2026-12-03 review fix: real containment check (startswith also matched e.g. /static_other) and the
                # .snapshot backups next to the files are not served
                if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file() or target.suffix == ".snapshot":
                    return self._send_json(404, {"error": "Not found"})
                ctype, _ = mimetypes.guess_type(str(target))
                return self._send_bytes(200, target.read_bytes(), (ctype or "application/octet-stream") + "; charset=utf-8")
            if path.startswith("/card-images/"):
                name = path[len("/card-images/"):]
                if "/" in name or ".." in name:
                    return self._send_json(404, {"error": "Not found"})
                stem = Path(name).stem
                stems = [stem]
                if stem.isdigit():
                    meta = ARENA.db.get(int(stem))
                    if meta and meta.get("alias"):
                        stems.append(str(int(meta["alias"])))
                for s in stems:
                    for ext in (".jpg", ".jpeg", ".png", ".webp"):
                        cand = CARD_IMAGES_DIR / f"{s}{ext}"
                        if cand.is_file():
                            ctype, _ = mimetypes.guess_type(str(cand))
                            return self._send_bytes(
                                200,
                                cand.read_bytes(),
                                ctype or "image/jpeg",
                                cache_control="public, max-age=86400",
                            )
                return self._send_json(404, {"error": "No local card image"})
            if path == "/api/cards/search":
                return self._send_json(200, search_cards(ARENA.db, parse_qs(parsed.query)))
            if path == "/api/catalog":
                return self._send_json(200, {"decks": get_catalog_summary()})
            if path == "/api/deck":
                deck_id = parse_qs(parsed.query).get("deck_id", [""])[0]
                return self._send_json(200, ARENA.deck_recipe(deck_id) if deck_id else ARENA.deck_lists())
            if path == "/api/card":  # card text for the choice dialogs (2026-12-03)
                code = int(parse_qs(parsed.query).get("code", ["0"])[0] or 0)
                meta = ARENA.db.get(code) if code else None
                if not meta:
                    return self._send_json(404, {"error": "Not found"})
                keys = ("code", "name", "type_label", "frame", "atk", "def", "level", "race", "attribute", "desc")
                return self._send_json(200, {k: meta.get(k) for k in keys} | {"code": code, "visible": True})
            if path == "/api/state":
                return self._send_json(200, ARENA.get_state())
            if path == "/api/export":
                return self._send_json(200, ARENA.export_replay())
            return self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            return self._handle_error(exc)

    def _foreign_origin(self) -> bool:
        """2026-12-03 review fix: a web page on another site must not be able to drive the arena through the
        browser (it is served on localhost without login). Same-origin requests and tools without Origin pass."""
        origin = self.headers.get("Origin")
        if not origin or origin == "null":
            return origin == "null"
        return urlparse(origin).netloc != (self.headers.get("Host") or "")

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            if self._foreign_origin():
                return self._send_json(403, {"error": "別のサイトからの操作は受け付けません。", "code": "forbidden"})
            body = self._read_json()
            if path == "/api/live/analyze":
                from .live_analysis import analyze
                with ARENA.lock:
                    result = analyze(body, ARENA.db, ARENA.pool)
                return self._send_json(200, result)
            if path == "/api/live/effect_suggestions":
                from .live_effects import effect_suggestions
                result = effect_suggestions(
                    ARENA.db,
                    int(body.get("code") or 0),
                    str(body.get("deck_id") or ""),
                    list(body.get("cards") or []),
                    body.get("source_zone"),
                )
                return self._send_json(200, result)
            if path == "/api/new_game":
                return self._send_json(200, ARENA.new_game(body))
            if path == "/api/step":
                return self._send_json(200, ARENA.step(body))
            if path == "/api/ai_step":
                return self._send_json(200, ARENA.ai_step(body))
            if path == "/api/ai_run":
                return self._send_json(200, ARENA.ai_run(body))
            if path == "/api/jump":
                return self._send_json(200, ARENA.jump(body))
            if path == "/api/switch_branch":
                return self._send_json(200, ARENA.switch_branch(body))
            if path == "/api/surrender":
                return self._send_json(200, ARENA.surrender(body))
            if path == "/api/undo_own":
                return self._send_json(200, ARENA.undo_own(body))
            if path == "/api/enter_review":
                return self._send_json(200, ARENA.enter_review(body))
            if path == "/api/toggle_reveal":
                return self._send_json(200, ARENA.toggle_reveal(body))
            if path == "/api/set_hint":
                return self._send_json(200, ARENA.set_hint(body))
            if path == "/api/import":
                return self._send_json(200, ARENA.import_replay(body))
            return self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            return self._handle_error(exc)


def main():
    parser = argparse.ArgumentParser(description="Yu-Gi-Oh! AI Duel Arena Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preload", action="store_true", help="Warmup default session and JIT compile at startup")
    args = parser.parse_args()

    diag = verify_startup_diagnostics()
    print(
        f"Startup diagnostics: {diag['deck_count']} decks registered, "
        f"missing_models={diag['missing_models']}, "
        f"self_negate_guard={self_negate.status(SELF_NEGATE_GUARD)}",
        flush=True,
    )

    if args.preload:
        print("Warming up engine and JAX JIT compilation (CPU)...", flush=True)
        ARENA.get_state()
        print("Warmup complete.", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), ArenaHandler)
    print(f"Duel Arena listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Duel Arena...", flush=True)
        with ARENA.lock:
            if ARENA.session is not None:
                ARENA.session.close()
        server.server_close()


if __name__ == "__main__":
    main()
