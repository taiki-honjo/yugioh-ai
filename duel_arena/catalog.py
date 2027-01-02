"""Catalog of available decks, RL-trained AI checkpoints, hash verification, and config validation."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

DECKS_DIR = REPO_ROOT / "experiments/meta-opponents-20261107/run-20261107-224631/decks"
# 2026-12-01 (user: 「アリーナのAIも切り替えておいて」): Artmage / BrandedDracotail use the 2026-11-28 lists the adopted AIs were
# trained on (assets/deck/opponents-20261128). run_arena.sh mounts them over DECKS_DIR/{Artmage,BrandedDracotail}.ydk (the
# engine loads decks by name from DECKS_DIR), as the training runners do. Replays saved with the old lists fail the deck hash check.
NEW_DECKS_DIR = REPO_ROOT / "assets/deck/opponents-20261128"
EXP = REPO_ROOT / "experiments"
# Card expansion (switched 2026-11-19, user request): all-card AI vocabulary (append-only, CAP 20000), engine card DB /
# scripts with 120 new cards, AI checkpoints converted to the larger tables (same decisions for the old cards; verified by
# experiments/card-expansion-20261119/tests and an independent parameter check). Old files: *.before-card-expansion.*.snapshot.
CARD_EXP = REPO_ROOT / "experiments/card-expansion-20261119"
MODEL_CAP = 20000
CODE_LIST_FILE = CARD_EXP / "vocab/code_list-all.txt"
# 2026-11-27: arena build with a public event log (moves / draws / reveals, display only; same game engine).
# 2026-12-03: + current ATK/DEF, negation, counters, Xyz materials, multi-select progress (arena-cardstat-native-20261203)
# 2026-12-11: + race declaration (MSG_ANNOUNCE_RACE, リプロドクス etc.; before: env crash), current race / attribute on
# the board (experiments/announce-race-native-20261211). Other messages and observations are unchanged.
# 2026-12-27: + optional draw_count arg on set_benchmark_fixture (default 0, arena uses 1 for new chosen-hand games).
NATIVE_SO = REPO_ROOT / "experiments/arena-fixture-draw-native-20261227/arena/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so"
# Same game engine as the training .so (alias fix, a203d60b) plus chain targets / select hints in benchmark_snapshot
# (display only, 2026-11-19). Replays saved with the training .so stay importable (state hashes are checked step by step).
NATIVE_SO_EQUIVALENT = {"a203d60bab01a0e7838392505f49ac50f8bb6cdfe451c214e0ebf2d0615999a7",
                        "fba849204a931710a11fc2e0ce11ce527e4abe60fb392c43252203314e75a02b",  # arena build with the event log (2026-11-27)
                        "ef338ea4c2090f056168ef223c0824d7a3e00157bf927d0529c36d7d99c69ad7",  # first arena build (targets only)
                        "ef399bd5175d4d37d6d70f5f160ecf6d0297545412e1d32b51bde72ce443962c",  # arena build before the event log
                        "0cb8928c5e2b519b60d684c82df5ebac047c6d4fe272fbb1a37bf7e17b0a6794",  # arena-cardstat build (2026-12-03)
                        "4e71e350165f6d44b4491e849c9a0f18a52ef25bbb2cff108ed9e5f30f2e4180",  # training build + race declaration (2026-12-11)
                        "f2e8a59f838d41894b5958454c132209304ab3bdad1123bc01cd502b079bc7f6"}  # arena build + race declaration (2026-12-11)
RUNTIME_DIR = REPO_ROOT / "experiments/artmage-autonomous-university-gpu-20261112/runtime"
# run_arena.sh mounts runtime-overlay/{locale,card-scripts} over the runtime's own (the engine reads them there)
CARDS_CDB_JA = CARD_EXP / "runtime-overlay/locale/ja/cards.cdb"
CARDS_CDB_EN = CARD_EXP / "runtime-overlay/locale/en/cards.cdb"
STRINGS_CONF_JA = CARD_EXP / "runtime-overlay/locale/ja/strings.conf"
# Replays saved before the switch stay importable: the old files' hashes are accepted (old cards behave identically,
# state hashes are re-checked step by step on import).
ENV_HASH_EQUIVALENT = {
    "cards_cdb_ja_sha256": {"103c8455d379a81d7ed35986434096fe8f9eb5cb3a1c3b9c6f1e9f0aa67d0c74"},
    "cards_cdb_en_sha256": {"7f57ae28bb1d0b5987c8159c193c18ff820b1119a513949b1bf3cb5aa36234ef"},
    "strings_conf_ja_sha256": {"f701eaa82d8e05db3afa431ff4a02aed710f6aba3444fc74806b5b53a7bb1b8a"},
    "code_list_sha256": {"aeb5be89d4a5591ccc5cce6af96def74ef47463a55265f75c11b92029e772e7b"},
}


@lru_cache(maxsize=1)
def model_hash_equivalents() -> Dict[str, set]:
    """converted file sha256 -> {original file sha256} (from the converted checkpoints' manifests)."""
    import json
    out: Dict[str, set] = {}
    for man in (CARD_EXP / "checkpoints").glob("*/manifest.json"):
        m = json.loads(man.read_text())
        for f in ("base.flax_model", "chain-head.flax_model"):
            new, old = m.get("files", {}).get(f), m.get("source", {}).get("files", {}).get(f)
            if new and old:
                out.setdefault(new, set()).add(old)
    return out
POSITION_CARDS_JSON = REPO_ROOT / "evaluation/all-deck-position-20261109/code/position_cards.json"
BATTLE_POSITION_PY = REPO_ROOT / "evaluation/all-deck-position-20261109/code/battle_position.py"

VALID_MODES = ("match", "practice", "spectate", "review")
VALID_CTRLS = ("human", "ai")

VALUE_TARGET_DESC = "PPO端末報酬 (+1勝利 / -1敗北 / 0引分, gamma=1.0, gae_lambda=0.95) に対する自己対戦V値予測（未補正）"

DECK_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "Artmage",
        "name": "アルトメギア (Artmage)",
        "ydk": str(NEW_DECKS_DIR / "Artmage.ydk"),
        "models": [
            # 2026-12-05 user 「アリーナのデッキは更新しておいて」: default = the adopted model (first in the list); older ones kept for old replays / records
            # 2026-12-12 user 「誤差ならS0090でいいですもう」: run-one-card-20261212 s0090 (one-card-first openings, same 2026-11-28 list)
            {
                "id": "artmage-s0090",
                "label": "採用 RL s0090 (2026-12-12、1枚初動優先)",
                "base": str(EXP / "artmage-ai-20261128/run-one-card-20261212/checkpoints/003300337-s0090/base.flax_model"),
                "head": str(EXP / "artmage-ai-20261128/run-one-card-20261212/checkpoints/003300337-s0090/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 73%・エルフェンノーツs0080 73%・光と闇ブラマジs0156 28%・ドラゴンテイルs0130 30%・ミラー68%、初動257/264（ランダム手札196/200）",
            },
            # 2026-12-11 user 「s130を採用する」: run-random-hands-20261211 s0130 (same 2026-11-28 list)
            {
                "id": "artmage-s0130",
                "label": "旧採用 RL s0130 (2026-12-11、ランダム手札)",
                "base": str(EXP / "artmage-ai-20261128/run-random-hands-20261211/checkpoints/004766825-s0130/base.flax_model"),
                "head": str(EXP / "artmage-ai-20261128/run-random-hands-20261211/checkpoints/004766825-s0130/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 73%・エルフェンノーツs0071 74%・光と闇ブラマジs0156 24%・ドラゴンテイルs0130 21%・ミラー84%、初動253/264",
            },
            {
                "id": "artmage-s0015",
                "label": "旧採用 RL s0015 (2026-12-04)",
                "base": str(EXP / "artmage-ai-20261128/run-ppo-3deck-20261203b/checkpoints/000493319-s0015/base.flax_model"),
                "head": str(EXP / "artmage-ai-20261128/run-ppo-3deck-20261203b/checkpoints/000493319-s0015/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 対ドラゴンテイルs0050 60%・エルフェンノーツs0040 84%・ミラー56%、初動56/64",
            },
            {
                "id": "artmage-s0055",
                "label": "旧採用 RL s0055 (2026-12-01、新リスト)",
                "base": str(EXP / "artmage-ai-20261128/run-ppo-20261130/checkpoints/001810145-s0055/base.flax_model"),
                "head": str(EXP / "artmage-ai-20261128/run-ppo-20261130/checkpoints/001810145-s0055/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 対新ドラゴンテイルs0075 65%・ミラー58%、初動36/36",
            },
        ],
    },
    {
        "id": "ElfnotesKewlTune",
        "name": "エルフェンノーツ＋キラーチューン (Elfnotes)",
        "ydk": str(DECKS_DIR / "ElfnotesKewlTune.ydk"),
        "models": [
            # 2026-12-05 user 「アリーナのデッキは更新しておいて」: default = the adopted model (first in the list); older ones kept for old replays / records
            # 2026-12-15 user 「10時間学習（run-long-k8-20261215）の s0240 を新しい採用モデルにしてください」
            {
                "id": "elfnotes-s0240",
                "label": "採用 RL s0240 (2026-12-15、K=8長時間学習)",
                "base": str(EXP / "training-ab-20261214/run-long-k8-20261215/checkpoints/008840284-s0240/base.flax_model"),
                "head": str(EXP / "training-ab-20261214/run-long-k8-20261215/checkpoints/008840284-s0240/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 73%・光と闇ブラマジs0156 63%・アルトメギアs0090 44%・ドラゴンテイルs0130 62%・三幻魔s0110 63%（別配札2組計 56.5%）、初動306/347（基本65/81・ランダム手札183/200・誘発を受けたとき58/66）",
            },
            {
                "id": "elfnotes-d1-s0040",
                "label": "旧採用 RL s0040 (2026-12-14、PPO 8区間まとめ)",
                "base": str(EXP / "training-ab-20261214/run-D1/checkpoints/001466916-s0040/base.flax_model"),
                "head": str(EXP / "training-ab-20261214/run-D1/checkpoints/001466916-s0040/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 64%・光と闇ブラマジs0156 56%・アルトメギアs0090 38%・ドラゴンテイルs0130 40%・三幻魔s0110 35%、初動307/347（基本64/81・ランダム手札184/200・誘発を受けたとき59/66）",
            },
            {
                "id": "elfnotes-b5c-s0080",
                "label": "旧採用 RL s0080 (2026-12-14、誘発対応+KLアンカー)",
                "base": str(EXP / "four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214c/checkpoints/002920243-s0080/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-elfnotes-beta5-rl-20261214c/checkpoints/002920243-s0080/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 65%・光と闇ブラマジs0156 52%・アルトメギアs0090 39%・ドラゴンテイルs0130 34%・三幻魔s0110 33%、初動303/347（基本64/81・ランダム手札181/200・誘発を受けたとき58/66）",
            },
            {
                "id": "elfnotes-s0080",
                "label": "旧採用 RL s0080 (2026-12-12、ランダム手札)",
                "base": str(EXP / "four-deck-rl-20261129/run-elfnotes-random-hands-20261212/checkpoints/002906009-s0080/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-elfnotes-random-hands-20261212/checkpoints/002906009-s0080/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対道化s0075 43%・光と闇ブラマジs0156 30%・アルトメギアs0130 25%・ドラゴンテイルs0130 16%・ミラー70%、初動264/281（ランダム手札186/200）",
            },
            {
                "id": "elfnotes-s0071",
                "label": "旧採用 RL s0071 (2026-12-04)",
                "base": str(EXP / "four-deck-rl-20261129/run-elfnotes-3deck-20261203/checkpoints/002336299-s0071/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-elfnotes-3deck-20261203/checkpoints/002336299-s0071/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): ドラゴンテイルs0050 46%・アルトメギアs0015 29%・自分66%、初動81/81",
            },
            {
                "id": "elfnotes-s0040",
                "label": "旧採用 RL s0040 (2026-12-02)",
                "base": str(EXP / "four-deck-rl-20261129/run-elfnotes-20261201/checkpoints/001315898-s0040/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-elfnotes-20261201/checkpoints/001315898-s0040/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 道化s0065 73%・新ドラゴンテイル45%・新アルトメギア23%、初動66/66",
            },
            {
                "id": "elfnotes-s0073",
                "label": "旧採用 RL s0073 (2026-11-30)",
                "base": str(EXP / "four-deck-rl-20261129/run-elfnotes/checkpoints/002402870-s0073/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-elfnotes/checkpoints/002402870-s0073/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 道化89%・新ドラゴンテイル32%・新アルトメギア19%、初動66/66",
            },
            {
                "id": "elfnotes-s0045",
                "label": "旧採用 RL s0045",
                "base": str(CARD_EXP / "checkpoints/elfnotes-s0045-prev/base.flax_model"),
                "head": str(CARD_EXP / "checkpoints/elfnotes-s0045-prev/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "過去検証メモ: プール再評価60.7%・初動66/66（強さランキングではなく参考履歴）",
            },
        ],
    },
    {
        "id": "BrandedDracotail",
        "name": "烙印ドラゴンテイル (BrandedDracotail)",
        # 2026-12-11 user 「s130採用で」: the Mixia list (EX アルビオン1 + 昏淆するミクシィア1, assets/deck/opponents-20261208) that
        # s0130 was trained on; run_arena.sh mounts assets/deck/engine-decks-20261208 as the engine decks folder. Before:
        # NEW_DECKS_DIR / "BrandedDracotail.ydk" (2026-11-28 list). Old Dracotail replays fail the deck hash check.
        "ydk": str(REPO_ROOT / "assets/deck/opponents-20261208/BrandedDracotail.ydk"),
        "models": [
            # 2026-12-11 user 「s130採用で」: default = adopted s0130 (run-ppo-20261211, Mixia list); older ones (old list) kept
            {
                "id": "dracotail-s0130",
                "label": "採用 RL s0130 (2026-12-11、ミクシィア構築)",
                "base": str(EXP / "dracotail-ai-20261128/run-ppo-20261211/checkpoints/004937580-s0130/base.flax_model"),
                "head": str(EXP / "dracotail-ai-20261128/run-ppo-20261211/checkpoints/004937580-s0130/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 対アルトメギアs0015 83%・エルフェンノーツs0071 81%・道化s0075 80%・光と闇ブラマジs0053 76%・ミラー65%、初動52/52",
            },
            # 2026-12-07 user 「ついでに採用しておいて」: s0040 (rehearsal-every-4 run), trained on the 2026-11-28 list
            {
                "id": "dracotail-s0040",
                "label": "旧採用 RL s0040 (2026-12-07、旧リストで学習)",
                "base": str(EXP / "dracotail-ai-20261128/run-reh4-20261207/checkpoints/001358498-s0040/base.flax_model"),
                "head": str(EXP / "dracotail-ai-20261128/run-reh4-20261207/checkpoints/001358498-s0040/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 対アルトメギアs0015 72%・エルフェンノーツs0071 75%・道化s0075 74%・光と闇ブラマジs0053 54%・ミラー55%、初動58/62",
            },
            {
                "id": "dracotail-s0035",
                "label": "旧採用 RL s0035 (2026-12-04)",
                "base": str(EXP / "dracotail-ai-20261128/run-ppo-3deck-20261204/checkpoints/001150993-s0035/base.flax_model"),
                "head": str(EXP / "dracotail-ai-20261128/run-ppo-3deck-20261204/checkpoints/001150993-s0035/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 対アルトメギアs0015 66%・エルフェンノーツs0071 78%・ミラー51%、初動58/62",
            },
            {
                "id": "dracotail-s0050",
                "label": "旧採用 RL s0050 (2026-12-01、新リスト)",
                "base": str(EXP / "dracotail-ai-20261128/run-ppo-20261130/checkpoints/001645690-s0050/base.flax_model"),
                "head": str(EXP / "dracotail-ai-20261128/run-ppo-20261130/checkpoints/001645690-s0050/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): 対新アルトメギアs0065 54%・ミラー66%、初動23/23",
            },
        ],
    },
    {
        "id": "ClownTroupe",
        "name": "道化の一座 (ClownTroupe)",
        "ydk": str(DECKS_DIR / "ClownTroupe.ydk"),
        "models": [
            # 2026-12-06 user 「両方推奨を採択」: default = adopted s0075 (first in the list); older ones kept for old replays / records
            {
                "id": "clown-s0075",
                "label": "採用 RL s0075 (2026-12-06、アルトメギア対策2)",
                "base": str(EXP / "four-deck-rl-20261129/run-clown-artmage2-20261205/checkpoints/002467781-s0075/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-clown-artmage2-20261205/checkpoints/002467781-s0075/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0071 63%・ドラゴンテイルs0035 37%・アルトメギアs0015 31%、初動76/87",
            },
            {
                "id": "clown-s0085",
                "label": "旧採用 RL s0085 (2026-12-04、アルトメギア対策)",
                "base": str(EXP / "four-deck-rl-20261129/run-clown-artmage-20261204/checkpoints/002797801-s0085/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-clown-artmage-20261204/checkpoints/002797801-s0085/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0071 55%・ドラゴンテイルs0035 21%・アルトメギアs0015 23%、初動73/87",
            },
            {
                "id": "clown-s0040",
                "label": "旧採用 RL s0040 (2026-12-03、エンドフェイズ規則版)",
                "base": str(EXP / "four-deck-rl-20261129/run-clown-ep-a-20261202/checkpoints/001317366-s0040/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-clown-ep-a-20261202/checkpoints/001317366-s0040/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0040 41%・新ドラゴンテイル50%・新アルトメギア12%、初動56/69",
            },
            {
                "id": "clown-s0065",
                "label": "旧採用 RL s0065 (2026-11-30)",
                "base": str(EXP / "four-deck-rl-20261129/run-clown/checkpoints/002139713-s0065/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-clown/checkpoints/002139713-s0065/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0040 41%・新ドラゴンテイル28%・新アルトメギア13%、初動60/69",
            },
            {
                "id": "clown-s0066",
                "label": "旧採用 RL s0066",
                "base": str(CARD_EXP / "checkpoints/clown-s0066-adopted/base.flax_model"),
                "head": str(CARD_EXP / "checkpoints/clown-s0066-adopted/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "過去検証メモ: 採用済みモデル・初動56/75（強さランキングではなく参考履歴）",
            },
            {
                "id": "clown-s0057",
                "label": "研究候補 RL s0057 (run2)",
                "base": str(CARD_EXP / "checkpoints/clown-s0057/base.flax_model"),
                "head": str(CARD_EXP / "checkpoints/clown-s0057/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "過去検証メモ: 追加RL研究候補・未採用",
            },
            {
                "id": "clown-s0020",
                "label": "旧採用 RL s0020 (2026-12-02)",
                "base": str(EXP / "four-deck-rl-20261129/run-clown-20261201/checkpoints/000658638-s0020/base.flax_model"),
                "head": str(EXP / "four-deck-rl-20261129/run-clown-20261201/checkpoints/000658638-s0020/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0073 48%・新ドラゴンテイル21%・新アルトメギア10%、初動59/69",
            },
        ],
    },
    {
        # 2026-12-06 user 「両方推奨を採択」: new deck (references/light-dark-dark-magician-openings-20261205). run_arena.sh mounts
        # experiments/lddm-ai-20261205/engine-decks over DECKS_DIR so the engine finds LightDarkDarkMagician by name.
        "id": "LightDarkDarkMagician",
        "name": "光と闇ブラック・マジシャン (LightDarkDarkMagician)",
        "ydk": str(REPO_ROOT / "references/light-dark-dark-magician-openings-20261205/decks/LightDarkDarkMagician.ydk"),
        "models": [
            {
                # 2026-12-11 user 「光と闇は新しいやつを採用しておいて」
                "id": "lddm-s0156",
                "label": "採用 RL s0156 (2026-12-11)",
                "base": str(EXP / "lddm-ai-20261205/run-handtraps-20261210/checkpoints/005807447-s0156/base.flax_model"),
                "head": str(EXP / "lddm-ai-20261205/run-handtraps-20261210/checkpoints/005807447-s0156/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "評価(各64組): 道化s0075 82%・アルトメギアs0015 81%・エルフェンノーツs0071 73%・ドラゴンテイルs0040 73%、初動49/56（12-11版テスト50/52）",
            },
            {
                "id": "lddm-s0053",
                "label": "旧採用 RL s0053 (2026-12-06)",
                "base": str(EXP / "lddm-ai-20261205/run-ppo-20261205/checkpoints/001744303-s0053/base.flax_model"),
                "head": str(EXP / "lddm-ai-20261205/run-ppo-20261205/checkpoints/001744303-s0053/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "再評価(各64組): エルフェンノーツs0071 60%・ドラゴンテイルs0035 63%・アルトメギアs0015 66%・道化s0085 73%、初動48/57",
            },
        ],
    },
    {
        "id": "Map40B",
        "name": "ヤミー (Map40B)",
        # 2027-01-02 user 「3番も行って欲しい」: formal adoption of R9b 3+1 s0050; run_arena.sh mounts
        # assets/deck/engine-decks-20270102 (existing 6 decks + Map40B.ydk) over DECKS_DIR.
        "ydk": str(REPO_ROOT / "assets/deck/engine-decks-20270102/Map40B.ydk"),
        "models": [
            {
                "id": "yummy-r9b-3plus1-s0050",
                "label": "採用 RL R9b 3+1 s0050 (2027-01-02、自陣無効化ガード推奨)",
                "base": str(EXP / "yummy-map40b-20261223/train_map40b/run-r9b-3plus1/checkpoints/001901980-s0050/base.flax_model"),
                "head": str(EXP / "yummy-map40b-20261223/train_map40b/run-r9b-3plus1/checkpoints/001901980-s0050/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "未見256組(3,072局): ガードON 67.35%（先67.64%/後67.06%, 道化78.7%・LDDM 71.3%・エルフ66.8%・ドラテ67.6%・アルト60.5%・三幻魔59.2%）、OFF 66.67%、holdout 100/100",
            },
            {
                "id": "yummy-r6-s0060",
                "label": "旧採用基準 RL R6 s0060 (2026-12-30)",
                "base": str(EXP / "yummy-map40b-20261223/train_map40b/run-r6-full/checkpoints/002250010-s0060/base.flax_model"),
                "head": str(EXP / "yummy-map40b-20261223/train_map40b/run-r6-full/checkpoints/002250010-s0060/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "未見256組(3,072局・OFF): 64.45%（先65.17%/後63.74%）、holdout 100/100",
            },
        ],
    },
    {
        "id": "SkyStriker",
        "name": "閃刀姫 (SkyStriker)",
        "ydk": str(DECKS_DIR / "SkyStriker.ydk"),
        "models": [
            {
                "id": "skystriker-s0094",
                "label": "RL run1 best s0094 (PPO実戦学習済み)",
                "base": str(CARD_EXP / "checkpoints/skystriker-s0094/base.flax_model"),
                "head": str(CARD_EXP / "checkpoints/skystriker-s0094/chain-head.flax_model"),
                "value_trained": True,
                "value_target": VALUE_TARGET_DESC,
                "calibration_status": "uncalibrated",
                "benchmark_note": "過去検証メモ: RL run1ベスト・初動27/28（強さランキングではなく参考履歴）",
            },
        ],
    },
]


@lru_cache(maxsize=64)
def file_sha256(path_str: str) -> str:
    p = Path(path_str)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def get_environment_hashes() -> Dict[str, str]:
    required = {
        "cards_cdb_ja_sha256": CARDS_CDB_JA,
        "cards_cdb_en_sha256": CARDS_CDB_EN,
        "strings_conf_ja_sha256": STRINGS_CONF_JA,
        "code_list_sha256": CODE_LIST_FILE,
        "native_so_sha256": NATIVE_SO,
        "battle_position_sha256": BATTLE_POSITION_PY,
        "position_cards_sha256": POSITION_CARDS_JSON,
    }
    missing = [f"{k}: {p}" for k, p in required.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError("必須エンジン/資産ファイルが見つかりません: " + "; ".join(missing))
    return {k: file_sha256(str(p)) for k, p in required.items()}


def get_deck_entry(deck_id: str) -> Dict[str, Any]:
    for d in DECK_CATALOG:
        if d["id"] == deck_id:
            if not Path(d["ydk"]).is_file():
                raise FileNotFoundError(f"デッキファイルが見つかりません: {d['ydk']}")
            return d
    raise ValueError(f"未登録のデッキIDです: {deck_id}")


def resolve_model(model_id: str) -> Tuple[str, Dict[str, Any]]:
    for d in DECK_CATALOG:
        for m in d["models"]:
            if m["id"] == model_id:
                for key in ("base", "head"):
                    if not Path(m[key]).is_file():
                        raise FileNotFoundError(f"モデルファイルが見つかりません ({model_id}): {m[key]}")
                return d["id"], m
    raise ValueError(f"未登録のモデルIDです: {model_id}")


def validate_match_config(
    mode: str,
    ctrl0: str,
    deck0: str,
    model0_id: str,
    ctrl1: str,
    deck1: str,
    model1_id: str,
) -> None:
    if mode not in VALID_MODES:
        raise ValueError(f"不正なモードです: {mode} (許可: {', '.join(VALID_MODES)})")
    if ctrl0 not in VALID_CTRLS or ctrl1 not in VALID_CTRLS:
        raise ValueError(f"不正な操作者指定です: ctrl0={ctrl0}, ctrl1={ctrl1}")
    if ctrl0 == "human" and ctrl1 == "human":
        raise ValueError("人間同士の対戦は初期版の対象外です（どちらかをAIにしてください）。")
    if mode == "spectate" and (ctrl0 != "ai" or ctrl1 != "ai"):
        raise ValueError("観戦モードは両プレイヤーともAIである必要があります。")
    if mode in ("match", "practice") and not ((ctrl0 == "human" and ctrl1 == "ai") or (ctrl0 == "ai" and ctrl1 == "human")):
        raise ValueError(f"{mode}モードでは先攻・後攻のいずれか一方のみ人間を指定してください。")

    get_deck_entry(deck0)
    get_deck_entry(deck1)
    m0_deck, _ = resolve_model(model0_id)
    m1_deck, _ = resolve_model(model1_id)
    if m0_deck != deck0:
        raise ValueError(f"先攻モデル '{model0_id}' はデッキ '{m0_deck}' 用であり、'{deck0}' とは一致しません。")
    if m1_deck != deck1:
        raise ValueError(f"後攻モデル '{model1_id}' はデッキ '{m1_deck}' 用であり、'{deck1}' とは一致しません。")


def get_catalog_summary() -> List[Dict[str, Any]]:
    out = []
    for d in DECK_CATALOG:
        ydk_ok = Path(d["ydk"]).is_file()
        models = []
        for m in d["models"]:
            available = ydk_ok and Path(m["base"]).is_file() and Path(m["head"]).is_file()
            models.append({
                "id": m["id"],
                "label": m["label"],
                "available": available,
                "value_trained": m["value_trained"],
                "value_target": m["value_target"],
                "calibration_status": m["calibration_status"],
                "benchmark_note": m["benchmark_note"],
                "missing_reason": None if available else "ファイル不足",
            })
        out.append({
            "id": d["id"],
            "name": d["name"],
            "available": ydk_ok and any(m["available"] for m in models),
            "models": models,
        })
    return out


def verify_startup_diagnostics() -> Dict[str, Any]:
    env_hashes = get_environment_hashes()
    catalog = get_catalog_summary()
    missing_models = [
        f"{d['id']}/{m['id']}"
        for d in catalog
        for m in d["models"]
        if not m["available"]
    ]
    return {
        "environment_hashes": env_hashes,
        "deck_count": len(catalog),
        "missing_models": missing_models,
    }
