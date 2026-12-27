"""Comprehensive Phases 1-3 verification suite and CPU performance benchmark for Duel Arena."""
from __future__ import annotations

import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .card_db import CardDatabase
from .catalog import (
    CARDS_CDB_JA,
    DECKS_DIR,
    STRINGS_CONF_JA,
    get_catalog_summary,
    validate_match_config,
    verify_startup_diagnostics,
)
from .engine import DuelSession, ModelPool, StateVersionConflict, verify_and_import_replay
from .server import ARENA, ArenaHandler


def _load_ydk_cards(deck_name: str):
    main: List[int] = []
    extra: List[int] = []
    sec = "main"
    for line in (DECKS_DIR / f"{deck_name}.ydk").read_text().splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s == "#main":
            sec = "main"
        elif s == "#extra":
            sec = "extra"
        elif s == "!side":
            sec = "side"
        elif s.isdigit() and sec in ("main", "extra"):
            (main if sec == "main" else extra).append(int(s))
    return main, extra


def _build_fixture(deck0: str, p0_hand: List[int], deck1: str, p1_hand: List[int]) -> List[List[int]]:
    rows: List[List[int]] = []
    for player, dname, hand in ((0, deck0, p0_hand), (1, deck1, p1_hand)):
        main, extra = _load_ydk_cards(dname)
        rem = list(main)
        for seq, code in enumerate(hand):
            rem.remove(code)
            rows.append([code, player, player, 2, seq, 8])
        for seq, code in enumerate(rem):
            rows.append([code, player, player, 1, seq, 8])
        for seq, code in enumerate(extra):
            rows.append([code, player, player, 64, seq, 8])
    return rows


def test_catalog_and_validation():
    diag = verify_startup_diagnostics()
    assert diag["deck_count"] == 6 and diag["missing_models"] == [], f"Diagnostics failed: {diag}"

    cat = get_catalog_summary()
    deck_ids = [d["id"] for d in cat]
    print(f"[1] Catalog decks ({len(deck_ids)}): {deck_ids}")
    assert len(deck_ids) == 6

    # Human vs human must be rejected
    for bad in (
        ("match", "human", "Artmage", "artmage-s0055", "human", "BrandedDracotail", "dracotail-s0050"),
        ("match", "human", "Artmage", "dracotail-s0050", "ai", "BrandedDracotail", "dracotail-s0050"),
        ("spectate", "human", "Artmage", "artmage-s0055", "ai", "BrandedDracotail", "dracotail-s0050"),
        ("invalid_mode", "human", "Artmage", "artmage-s0055", "ai", "BrandedDracotail", "dracotail-s0050"),
    ):
        try:
            validate_match_config(*bad)
            raise AssertionError(f"Expected ValueError for config {bad}")
        except ValueError:
            pass

    db = CardDatabase(CARDS_CDB_JA, STRINGS_CONF_JA)
    assert len(db.cards) > 10000
    ash = db.get(14558127)
    assert ash is not None and "うらら" in ash["name"]
    print(f"[1] CardDB ({len(db.cards)} cards) + startup diagnostics + config validation passed.")
    return db, cat


def test_models_cold_load_and_turn_order(db: CardDatabase, cat):
    pool = ModelPool()
    t0 = time.perf_counter()
    first = True
    cold_jit_sec = 0.0
    model_count = 0

    for deck in cat:
        for m in deck["models"]:
            model_count += 1
            sess = DuelSession(
                card_db=db,
                model_pool=pool,
                deck0=deck["id"],
                deck1="BrandedDracotail",
                model0_id=m["id"],
                model1_id="dracotail-s0050",
                ctrl0="ai",
                ctrl1="ai",
                mode="spectate",
                seed=42,
                use_position_adapter=True,
                reveal_opponent=True,
            )
            st = sess.get_state_unlocked()
            if first:
                cold_jit_sec = time.perf_counter() - t0
                first = False
            assert st["turn_count"] == 1 and st["turn_player"] == 0, f"P0 should go first: {st['turn_player']}"
            ev = st["eval"]
            assert ev is not None and ev["eval_valid"], f"Invalid eval for {m['id']}"
            assert -1.01 <= ev["value_p0"] <= 1.01
            assert ev["eval_type"] == "AI参考評価・未補正"
            assert ev["calibration_status"] == "uncalibrated"
            assert len(ev["top_candidates"]) >= 1
            print(
                f"[2] Model {m['id']} ({deck['id']}): step0 win_p0={ev['win_prob_p0']*100:.1f}% "
                f"shogi={ev['shogi_score_p0']:+d} top='{ev['top_candidates'][0]['label']}'"
            )
            sess.close()

    assert model_count == 17  # 2026-12-06: + clown-s0075 (new default), lddm-s0053 (new deck); 2026-12-05: + artmage-s0015, elfnotes-s0071, dracotail-s0035, clown-s0085 (new defaults); 2026-12-02: + elfnotes-s0040, clown-s0020 (non-default); 2026-12-03: + clown-s0040
    print(f"[2] All 11 models verified. Cold load + JAX JIT time (CPU): {cold_jit_sec:.2f}s")
    return pool, cold_jit_sec


def test_secret_invariance_and_spectate(db: CardDatabase, pool: ModelPool):
    # Use Elfnotes vs Elfnotes with identical P0 hand and DIFFERENT P1 secret hand!
    p0_hand = [13597785, 14558127, 97268402, 94145021, 23434538]
    p1_hand_a = [59581480, 85976588, 64491754, 24092792, 56651978]
    p1_hand_b = [14558127, 97268402, 94145021, 23434538, 43904702]

    fix_a = _build_fixture("ElfnotesKewlTune", p0_hand, "ElfnotesKewlTune", p1_hand_a)
    fix_b = _build_fixture("ElfnotesKewlTune", p0_hand, "ElfnotesKewlTune", p1_hand_b)

    def _public_digest(st: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "players": st["players"],
            "actions": st["actions"],
            "eval": st["eval"],
            "initial_win_prob_p0": st["initial_win_prob_p0"],
            "eval_timeline": st["eval_timeline"],
            "history": st["history"],
            "seed": st["seed"],
            "chain": st["chain"],
        }

    # Test 3a: Practice mode (human P0 vs AI P1) - outputs must be 100% identical despite different P1 hand
    s_a = DuelSession(db, pool, "ElfnotesKewlTune", "ElfnotesKewlTune", "elfnotes-s0045", "elfnotes-s0045",
                      ctrl0="human", ctrl1="ai", mode="practice", seed=9001, custom_fixture=fix_a)
    st_a = s_a.get_state_unlocked()
    assert st_a["seed"] is None, "Seed leaked in practice mode!"
    assert not st_a["can_export"] and not st_a["can_jump"] and not st_a["can_toggle_reveal"]
    assert st_a["initial_win_prob_p0"] == st_a["eval"]["win_prob_p0"]
    for c in st_a["players"]["1"]["hand"]:
        assert c["code"] == 0 and c["level"] == 0 and not c["visible"] and c["name"] == "裏向きカード"
    # Repeated get_state must NOT change RNN state or eval
    r0_before = [np.asarray(x).copy() for x in s_a.rstates[0]]
    st_a_repeat = s_a.get_state_unlocked()
    assert st_a_repeat["eval"] == st_a["eval"]
    for arr0, arr1 in zip(r0_before, s_a.rstates[0]):
        assert np.array_equal(arr0, np.asarray(arr1)), "get_state altered RNN state!"
    s_a.close()

    s_b = DuelSession(db, pool, "ElfnotesKewlTune", "ElfnotesKewlTune", "elfnotes-s0045", "elfnotes-s0045",
                      ctrl0="human", ctrl1="ai", mode="practice", seed=9001, custom_fixture=fix_b)
    st_b = s_b.get_state_unlocked()
    s_b.close()

    assert _public_digest(st_a) == _public_digest(st_b), "Secret opponent hand leaked into human state/eval!"

    # Test 3b: Match mode (hints hidden, cannot toggle reveal/hint/ai_assist/export/jump)
    s_m = DuelSession(db, pool, "ElfnotesKewlTune", "ElfnotesKewlTune", "elfnotes-s0045", "elfnotes-s0045",
                      ctrl0="human", ctrl1="ai", mode="match", seed=9002, custom_fixture=fix_a)
    st_m = s_m.get_state_unlocked()
    assert st_m["seed"] is None and not st_m["show_hint"]
    assert st_m["eval"]["available"] is False and st_m["initial_win_prob_p0"] is None
    assert all(a["prob"] is None and not a["is_ai_top"] for a in st_m["actions"])
    for fn in (
        lambda: s_m.export_replay(),
        lambda: s_m.jump_to(0),
        lambda: s_m.set_reveal(True),
        lambda: s_m.set_hint(True),
        lambda: s_m.ai_step(),
    ):
        try:
            fn()
            raise AssertionError("Expected PermissionError in match mode")
        except PermissionError:
            pass
    # Enter review unlocks review powers permanently (disclosed_review=True)
    st_rev = s_m.enter_review()
    assert st_rev["mode"] == "review" and st_rev["disclosed_review"] is True
    assert st_rev["can_export"] and st_rev["can_jump"] and st_rev["can_toggle_reveal"]
    s_m.close()

    # Test 3c: Spectate mode (both hands visible at step 0, yet AI obs/eval still ignores opponent secret!)
    sp_a = DuelSession(db, pool, "ElfnotesKewlTune", "ElfnotesKewlTune", "elfnotes-s0045", "elfnotes-s0045",
                       ctrl0="ai", ctrl1="ai", mode="spectate", seed=9001, custom_fixture=fix_a)
    st_spa = sp_a.get_state_unlocked()
    assert st_spa["seed"] == 9001
    assert all(c["visible"] and c["code"] != 0 for c in st_spa["players"]["0"]["hand"])
    assert all(c["visible"] and c["code"] != 0 for c in st_spa["players"]["1"]["hand"])
    hand1_a = [c["code"] for c in st_spa["players"]["1"]["hand"]]
    ev_spa = st_spa["eval"]
    sp_a.close()

    sp_b = DuelSession(db, pool, "ElfnotesKewlTune", "ElfnotesKewlTune", "elfnotes-s0045", "elfnotes-s0045",
                       ctrl0="ai", ctrl1="ai", mode="spectate", seed=9001, custom_fixture=fix_b)
    st_spb = sp_b.get_state_unlocked()
    hand1_b = [c["code"] for c in st_spb["players"]["1"]["hand"]]
    ev_spb = st_spb["eval"]
    sp_b.close()

    assert hand1_a != hand1_b, "Spectate should display different opponent hands"
    assert ev_spa["value_p0"] == ev_spb["value_p0"] and ev_spa["top_candidates"] == ev_spb["top_candidates"], (
        "AI obs/eval leaked opponent secret in spectate mode!"
    )
    print("[3] Secret invariance, match restrictions, and spectate dual-hand isolation verified!")


def test_going_second_and_opponent_turn_masking(db: CardDatabase, pool: ModelPool):
    # Human goes 2nd (ctrl0="ai", ctrl1="human") in practice mode
    sess = DuelSession(
        card_db=db,
        model_pool=pool,
        deck0="Artmage",
        deck1="SkyStriker",
        model0_id="artmage-s0055",
        model1_id="skystriker-s0094",
        ctrl0="ai",
        ctrl1="human",
        mode="practice",
        seed=31415,
    )
    st = sess.get_state_unlocked()
    assert st["viewer"] == 1 and st["to_play"] == 0 and st["to_play_ctrl"] == "ai"
    # While opponent AI (seat 0) is to play, human viewer must NOT see opponent actions or opponent eval!
    assert st["actions"] == [], "Opponent actions leaked!"
    assert st["eval"]["available"] is False
    assert st["initial_win_prob_p0"] is None
    assert st["message"] == "ai_thinking"

    # Advance AI until human gets a decision (either chain/handtrap during turn 1 or turn 2 draw/main)
    st = sess.run_ai(max_steps=80, max_seconds=5.0)
    assert st["done"] or st["to_play"] == 1, f"AI failed to hand control to human P1: to_play={st['to_play']}, steps={st['step_count']}"
    if not st["done"]:
        assert st["to_play"] == 1 and st["to_play_ctrl"] == "human" and len(st["actions"]) >= 1
        assert st["eval"]["available"] is True and st["eval"]["observer_seat"] == 1
        # Verify P0 sign convention: value_p0 == -value_actor when observer is seat 1!
        assert abs(st["eval"]["value_p0"] + st["eval"]["value_actor"]) < 1e-6
    print(
        f"[4] Human going 2nd verified: P1 reached control at step {st['step_count']} "
        f"(turn={st['turn_count']}, phase={st['phase_name']}, actions={len(st['actions'])})"
    )
    sess.close()


def test_opponent_activation_revealed_in_history(db: CardDatabase, pool: ModelPool):
    # Seed 3 (2026-12-01, new Artmage/Dracotail lists; was seed 1 with the old lists): P0 plays the recommended move,
    # P1 responds with a handtrap (増殖するＧ, Activate from hand).
    # Opponent's Activate must reveal the real card name/code publicly (not "裏向きカード"),
    # while subsequent secret hand/extra selections stay masked.
    sess = DuelSession(
        card_db=db,
        model_pool=pool,
        deck0="Artmage",
        deck1="BrandedDracotail",
        model0_id="artmage-s0055",
        model1_id="dracotail-s0050",
        ctrl0="human",
        ctrl1="ai",
        mode="practice",
        seed=3,
    )
    try:
        st = sess.get_state_unlocked()
        act_idx = st["eval"]["recommended_index"]
        st2 = sess.human_or_review_step(act_idx)
        assert st2["to_play"] == 1
        st3 = sess.ai_step()
        opp_hist = [h for h in st3["history"] if h["to_play"] == 1]
        assert opp_hist and opp_hist[0]["act"] == "Activate"
        assert not opp_hist[0]["secret_masked"]
        assert opp_hist[0]["code"] != 0 and "裏向き" not in opp_hist[0]["card_name"]
        assert "裏向き" not in opp_hist[0]["label"]
        # Ensure GY cards are always visible to viewer
        for gc in st3["players"]["1"]["grave"]:
            assert gc["visible"] and gc["code"] != 0 and not gc["face_down"]
        # Advance remaining AI steps; secret hand/extra choices stay masked
        st4 = sess.run_ai(max_steps=10)
        masked_rows = [h for h in st4["history"] if h["secret_masked"]]
        assert all(r["code"] == 0 and r["act"] == "Hidden" for r in masked_rows)
        print(f"[4b] Opponent handtrap face-up reveal verified: '{opp_hist[0]['label']}'")
    finally:
        sess.close()



def test_branching_import_and_cpu_perf(db: CardDatabase, pool: ModelPool):
    # Warm AI vs AI run to benchmark warm step latency + 30-step rewind + branching + export/import verification
    sess = DuelSession(
        card_db=db,
        model_pool=pool,
        deck0="Artmage",
        deck1="BrandedDracotail",
        model0_id="artmage-s0055",
        model1_id="dracotail-s0050",
        ctrl0="ai",
        ctrl1="ai",
        mode="spectate",
        seed=12345,
        use_position_adapter=True,
    )
    step0_st = sess.get_state_unlocked()
    assert abs(step0_st["initial_win_prob_p0"] - step0_st["eval"]["win_prob_p0"]) < 1e-9
    step_times_ms: List[float] = []
    # 1 warmup step, then measure 35 steps
    sess.ai_step()
    for _ in range(35):
        if sess.done:
            break
        t0 = time.perf_counter()
        sess.ai_step()
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = statistics.median(step_times_ms)
    p95_ms = float(np.percentile(step_times_ms, 95))
    main_st = sess.get_state_unlocked()
    total_main_steps = main_st["step_count"]
    assert total_main_steps >= 20, f"Expected >=20 steps, got {total_main_steps}"

    # Capture state at step 15
    t_rew0 = time.perf_counter()
    j15 = sess.jump_to(15)
    rewind_15_ms = (time.perf_counter() - t_rew0) * 1000.0
    assert abs(j15["initial_win_prob_p0"] - step0_st["eval"]["win_prob_p0"]) < 1e-9
    assert abs(j15["history"][-1]["post_win_prob_p0"] - j15["eval"]["win_prob_p0"]) < 1e-9

    # Also measure jump to 30 if available
    target_rew = min(30, total_main_steps)
    t_rew1 = time.perf_counter()
    j_long = sess.jump_to(target_rew)
    rewind_long_ms = (time.perf_counter() - t_rew1) * 1000.0

    # Jump back to step 5 and take an alternative move -> must fork branch-1 while preserving main!
    j5 = sess.jump_to(5)
    alt_idx = None
    if not j5["done"] and len(j5["actions"]) >= 2:
        orig_act = sess.branches["main"]["action_history"][5]
        alt_idx = 1 if orig_act == 0 else 0
        branched = sess.human_or_review_step(alt_idx)
        assert branched["active_branch_id"] == "branch-1"
        assert len(branched["branches"]) == 2
        main_meta = [b for b in branched["branches"] if b["branch_id"] == "main"][0]
        assert main_meta["total_steps"] == total_main_steps, "Main branch history was destroyed!"
        # Switch back to main at final step -> exact restore
        restored = sess.switch_branch("main", target_rew)
        assert restored["active_branch_id"] == "main" and restored["eval"] == j_long["eval"]
        print(f"[5] Non-destructive branching verified (main={total_main_steps} steps, branch-1 forked at step 5).")

    # Export & verified import
    replay = sess.export_replay()
    assert replay["schema_version"] == 2 and "environment_hashes" in replay
    assert replay["seed"] == 12345 and len(replay["actions"]) == total_main_steps
    sess.close()

    # Exact replay verification succeeds
    imported = verify_and_import_replay(replay, db, pool)
    st_imp = imported.get_state_unlocked()
    assert st_imp["step_count"] == total_main_steps
    imported.close()

    # Tampered replay (wrong action code / hash) must fail clearly
    bad_replay = json.loads(json.dumps(replay))
    bad_replay["actions"][0]["state_hash"] = "0000000000000000"
    try:
        verify_and_import_replay(bad_replay, db, pool)
        raise AssertionError("Tampered replay should have failed")
    except ValueError as e:
        assert "手数 0" in str(e)

    # Also test full duel to termination (guarding against terminal benchmark_snapshot crash),
    # end_marker separation, and 100-step rewind.
    full_sess = DuelSession(
        card_db=db,
        model_pool=pool,
        deck0="Artmage",
        deck1="BrandedDracotail",
        model0_id="artmage-s0055",
        model1_id="dracotail-s0050",
        ctrl0="ai",
        ctrl1="ai",
        mode="spectate",
        seed=12345,
        use_position_adapter=True,
    )
    while not full_sess.done and full_sess.get_state_unlocked()["step_count"] < 400:
        full_sess.ai_step()
    st_full = full_sess.get_state_unlocked()
    assert st_full["done"], f"Full duel did not terminate within 400 steps ({st_full['step_count']})"
    assert st_full["end_marker"] is not None
    assert st_full["end_info"]["end_reason"] in ("normal_win", "draw", "step_limit", "timeout")
    assert len(st_full["eval_timeline"]) == st_full["step_count"], "Fake terminal point must not be in eval_timeline"
    assert st_full["can_export"] and st_full["can_jump"] and st_full["seed"] == 12345

    rew_100_target = min(100, st_full["step_count"])
    t_rew_100 = time.perf_counter()
    st_rew_100 = full_sess.jump_to(rew_100_target)
    rewind_100_ms = (time.perf_counter() - t_rew_100) * 1000.0
    assert st_rew_100["mode"] == "review" and st_rew_100["disclosed_review"] is True
    assert st_rew_100["step_count"] == rew_100_target

    full_rep = full_sess.export_replay()
    full_sess.close()
    imp_full = verify_and_import_replay(full_rep, db, pool)
    st_imp_full = imp_full.get_state_unlocked()
    assert st_imp_full["done"] and st_imp_full["step_count"] == st_full["step_count"]
    imp_full.close()

    print(
        f"[5] CPU Perf: warm step median={med_ms:.2f}ms p95={p95_ms:.2f}ms | "
        f"rewind({target_rew})={rewind_long_ms:.1f}ms, rewind({rew_100_target})={rewind_100_ms:.1f}ms | "
        f"full duel ({st_full['step_count']} steps, {st_full['end_info']['end_reason']}) + replay verify passed!"
    )
    return {
        "warm_median_ms": med_ms,
        "warm_p95_ms": p95_ms,
        "rewind_steps": target_rew,
        "rewind_ms": rewind_long_ms,
        "rewind_100_steps": rew_100_target,
        "rewind_100_ms": rewind_100_ms,
        "full_steps": st_full["step_count"],
    }


def _http_req(url: str, method: str = "GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_http_api_and_conflicts():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ArenaHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=10) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "Yu-Gi-Oh! AI Duel Arena" in html
        with urllib.request.urlopen(f"{base}/static/app.js", timeout=10) as r:
            assert r.status == 200
        with urllib.request.urlopen(f"{base}/card-images/14558127.jpg", timeout=10) as r:
            img_bytes = r.read()
            assert r.status == 200 and len(img_bytes) > 500
            assert "image/jpeg" in r.headers.get("Content-Type", "")
            assert "public" in r.headers.get("Cache-Control", "")
        code_miss, _ = _http_req(f"{base}/card-images/99999999.jpg")
        assert code_miss == 404

        code, cat = _http_req(f"{base}/api/catalog")
        assert code == 200 and len(cat["decks"]) == 5

        # Reject human vs human with 400
        code, err = _http_req(
            f"{base}/api/new_game",
            "POST",
            {"mode": "match", "deck0": "Artmage", "model0_id": "artmage-s0055", "ctrl0": "human",
             "deck1": "SkyStriker", "model1_id": "skystriker-s0094", "ctrl1": "human"},
        )
        assert code == 400, f"Expected 400 for human+human, got {code}: {err}"

        # Reject fixed seed in match mode with 400
        code, err = _http_req(
            f"{base}/api/new_game",
            "POST",
            {"mode": "match", "deck0": "Artmage", "model0_id": "artmage-s0055", "ctrl0": "human",
             "deck1": "SkyStriker", "model1_id": "skystriker-s0094", "ctrl1": "ai", "seed": 777},
        )
        assert code == 400, f"Expected 400 for fixed seed in match, got {code}: {err}"

        # Start practice game (human vs AI, no seed)
        code, st = _http_req(
            f"{base}/api/new_game",
            "POST",
            {"mode": "practice", "deck0": "SkyStriker", "model0_id": "skystriker-s0094", "ctrl0": "human",
             "deck1": "ClownTroupe", "model1_id": "clown-s0066", "ctrl1": "ai", "auto_advance_ai": False},
        )
        assert code == 200 and st["seed"] is None and st["mode"] == "practice"

        # Export in practice must return 403
        code, _ = _http_req(f"{base}/api/export")
        assert code == 403

        # Stale state_version must return 409 with latest_state
        code, conflict = _http_req(f"{base}/api/ai_step", "POST", {"state_version": 99999})
        assert code == 409 and conflict["code"] == "state_version_conflict" and conflict["latest_state"]["state_version"] == st["state_version"]

        # Valid step with current state_version
        # (random seed: the AI can hold the first decision, e.g. a response window, so step whoever is to play)
        if st["to_play_ctrl"] == "human":
            code, st2 = _http_req(f"{base}/api/step", "POST", {"action_index": 0, "state_version": st["state_version"], "auto_advance_ai": False})
        else:
            code, st2 = _http_req(f"{base}/api/ai_step", "POST", {"state_version": st["state_version"]})
        assert code == 200 and st2["step_count"] == 1 and st2["state_version"] > st["state_version"], \
            (code, {k: st2.get(k) for k in ("step_count", "state_version", "error", "code", "message")}, st["state_version"])

        # Enter review -> now export succeeds -> bad import rolls back and keeps session alive!
        code, st3 = _http_req(f"{base}/api/enter_review", "POST", {"state_version": st2["state_version"]})
        assert code == 200 and st3["mode"] == "review" and st3["seed"] is not None
        code, rep = _http_req(f"{base}/api/export")
        assert code == 200 and rep["schema_version"] == 2

        bad_rep = dict(rep)
        bad_rep["schema_version"] = 99
        code, _ = _http_req(f"{base}/api/import", "POST", bad_rep)
        assert code == 400

        # Active session should still be intact after failed import!
        code, st_after = _http_req(f"{base}/api/state")
        assert code == 200 and st_after["step_count"] == 1

        # Valid import succeeds
        code, st_ok = _http_req(f"{base}/api/import", "POST", rep)
        assert code == 200 and st_ok["step_count"] == 1 and st_ok["mode"] == "review"
        print(f"[6] HTTP API, 400/403/409, export/import rollback tests passed on port {port}!")
    finally:
        with ARENA.lock:
            if ARENA.session is not None:
                ARENA.session.close()
                ARENA.session = None
        server.shutdown()
        server.server_close()


def test_chosen_opening_hands():
    """2026-12-27: chosen opening hands (検討 / 観戦 only): dealt as chosen, other side random 5, replayable, never recorded."""
    from duel_arena.engine import build_opening_fixture
    from duel_arena.server import ArenaState

    arena = ArenaState()
    base = dict(deck0="Artmage", deck1="BrandedDracotail", model0_id="artmage-s0090", model1_id="dracotail-s0130",
                ctrl0="human", ctrl1="ai", seed=5, auto_advance_ai=False)
    main0, extra0 = _load_ydk_cards("Artmage")
    hand0 = main0[:3]
    st = arena.new_game({**base, "mode": "review", "hand0": hand0})
    assert st["custom_hands"] is True and st["fixture_draw_count"] == 1 and st["reveal_opponent"] is True
    assert sorted(c["code"] for c in st["players"]["0"]["hand"]) == sorted(hand0)
    assert st["players"]["0"]["deck_count"] == len(main0) - 3 and len(st["players"]["0"]["extra"]) == len(extra0)
    assert len(st["players"]["1"]["hand"]) == 5
    a = build_opening_fixture("Artmage", hand0, "BrandedDracotail", [], 5)
    assert a == build_opening_fixture("Artmage", hand0, "BrandedDracotail", [], 5) != build_opening_fixture("Artmage", hand0, "BrandedDracotail", [], 6)
    for _ in range(4):
        st = arena.ai_step({"state_version": st["state_version"]}) if st["to_play_ctrl"] == "ai" else \
            arena.step({"action_index": 0, "state_version": st["state_version"]})
    exp = arena.export_replay()
    assert exp.get("fixture_draw_count") == 1
    back = arena.import_replay(exp)
    assert back["step_count"] == 4 and back["custom_hands"] is True and back["fixture_draw_count"] == 1
    for bad in ({"mode": "practice", "hand0": hand0}, {"mode": "match", "hand1": [main0[0]]},
                {"mode": "review", "hand0": main0[:6]}, {"mode": "review", "hand0": [1]}):
        try:
            arena.new_game({**base, "seed": None, **bad})
        except ValueError:
            continue
        raise AssertionError(f"accepted: {bad}")
    assert arena.new_game({**base, "mode": "review"})["custom_hands"] is False
    print("[PASS] chosen opening hands")


def main():
    db, cat = test_catalog_and_validation()
    pool, cold_jit_sec = test_models_cold_load_and_turn_order(db, cat)
    test_secret_invariance_and_spectate(db, pool)
    test_going_second_and_opponent_turn_masking(db, pool)
    test_opponent_activation_revealed_in_history(db, pool)
    perf = test_branching_import_and_cpu_perf(db, pool)
    test_http_api_and_conflicts()
    test_chosen_opening_hands()
    print(
        "ALL PHASES 1-3 VERIFICATION TESTS PASSED! "
        f"(cold_load_jit={cold_jit_sec:.2f}s, warm_med={perf['warm_median_ms']:.2f}ms, "
        f"warm_p95={perf['warm_p95_ms']:.2f}ms, rewind_{perf['rewind_steps']}={perf['rewind_ms']:.1f}ms)"
    )


if __name__ == "__main__":
    main()
