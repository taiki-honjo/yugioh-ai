"""Duel engine, AI policy/value inference, secret protection, replay verification, and branching manager."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .card_db import (
    LOC_DECK,
    LOC_EXTRA,
    LOC_GRAVE,
    LOC_HAND,
    LOC_MZONE,
    LOC_OVERLAY,
    LOC_REMOVED,
    LOC_SZONE,
    MSG_TITLES,
    PHASE_NAMES,
    POS_FACEDOWN,
    ATTR_NAMES,
    RACE_NAMES,
    CardDatabase,
)
from .catalog import (
    BATTLE_POSITION_PY,
    CODE_LIST_FILE,
    DECKS_DIR,
    NATIVE_SO,
    POSITION_CARDS_JSON,
    REPO_ROOT,
    RUNTIME_DIR,
    file_sha256,
    get_deck_entry,
    get_environment_hashes,
    NATIVE_SO_EQUIVALENT,
    ENV_HASH_EQUIVALENT,
    MODEL_CAP,
    model_hash_equivalents,
    resolve_model,
    validate_match_config,
)
from . import self_negate

SCHEMA_VERSION = 2
TRAINING_SCHEMA = 'arena-training-v1'
TRAINING_DIR = Path(__file__).resolve().parent / 'training-games'
EVAL_VERSION = "v1-uncalibrated-rl-value"
EVAL_TYPE_LABEL = "AI参考評価・未補正"

# Ensure stubs (distrax) and runtime packages (ygoenv, ygoai) are importable
STUBS_DIR = REPO_ROOT / "experiments/artmage-autonomous-university-gpu-20261112/code/stubs"
for p in (str(STUBS_DIR), str(RUNTIME_DIR / "agent"), str(RUNTIME_DIR / "agent/ygoenv")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Load the alias-fixed native .so before importing ygoenv.ygopro
import ygoenv  # noqa: E402
import ygoenv.ygopro as ygopro_pkg  # noqa: E402

_native_spec = importlib.util.spec_from_file_location("ygoenv.ygopro.ygopro_ygoenv", str(NATIVE_SO))
_native_mod = importlib.util.module_from_spec(_native_spec)
_native_spec.loader.exec_module(_native_mod)
sys.modules["ygoenv.ygopro.ygopro_ygoenv"] = _native_mod
ygopro_pkg.ygopro_ygoenv = _native_mod

import flax.linen as nn  # noqa: E402
import flax.serialization as serialization  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from ygoai.rl.jax.agent import ModelArgs, RNNAgent  # noqa: E402
from ygoai.rl.utils import EnvPreprocess  # noqa: E402
from ygoai.utils import init_ygopro  # noqa: E402

# Load PositionDecision from evaluation/all-deck-position-20261109/code/battle_position.py
_bp_spec = importlib.util.spec_from_file_location("arena_battle_position", str(BATTLE_POSITION_PY))
_bp_mod = importlib.util.module_from_spec(_bp_spec)
_bp_spec.loader.exec_module(_bp_mod)
PositionDecision = _bp_mod.PositionDecision

# YGO_SELF_NEGATE_GUARD=learner|all: the AI never negates its own chain link for nothing. None = off (default).
SELF_NEGATE_GUARD = self_negate.from_env()

OBS_KEYS = ("cards_", "global_", "actions_", "h_actions_")
CARD_TABLES = {2: 9, 3: 76, 4: 2, 5: 9, 6: 2, 7: 8, 8: 27, 9: 14, 10: 16, 11: 3}
MAX_GAME_DECISIONS = 4000
NATIVE_TIMEOUT = 15

_INIT_LOCK = threading.Lock()
_INITIALIZED = False


def ensure_engine_initialized():
    global _INITIALIZED
    with _INIT_LOCK:
        if _INITIALIZED:
            return
        os.chdir(str(RUNTIME_DIR / "agent/scripts"))
        init_ygopro("YGOPro-v1", "english", str(DECKS_DIR), str(CODE_LIST_FILE))
        _INITIALIZED = True


def clamp_obs(obs: Dict[str, Any]) -> Dict[str, Any]:
    c = np.asarray(obs["cards_"])
    over = [(col, n) for col, n in CARD_TABLES.items() if (c[..., col] >= n).any()]
    if not over:
        return obs
    c = c.copy()
    for col, n in over:
        c[..., col] = np.minimum(c[..., col], n - 1)
    return dict(obs, cards_=c)


def extract_chain_features(info: Dict[str, Any]) -> np.ndarray:
    length = np.asarray(info["public_chain_length"], np.int32)
    owner = np.asarray(info["public_chain_player"], np.int32)
    player = np.asarray(info["to_play"], np.int32)
    role = np.where(length > 0, np.where(owner == player, 1, 2), 0)
    return np.stack(
        [
            length,
            role,
            np.asarray(info["public_chain_card_id"], np.int32),
            np.asarray(info["public_chain_effect"], np.int32),
        ],
        axis=-1,
    )


class ChainHead(nn.Module):
    @nn.compact
    def __call__(self, chain, actions):
        ids = actions[..., 1].astype(jnp.int32) * 256 + actions[..., 2].astype(jnp.int32)
        ae = nn.Embed(MODEL_CAP + 1, 8, name="action_card")(jnp.clip(ids, 0, MODEL_CAP))
        ce = nn.Embed(MODEL_CAP + 1, 8, name="chain_card")(jnp.clip(chain[:, 2], 0, MODEL_CAP))
        role = jax.nn.one_hot(jnp.clip(chain[:, 1], 0, 2), 3)
        effect = jax.nn.one_hot(jnp.clip(chain[:, 3], 0, 15), 16)
        context = jnp.concatenate([ce, role, effect, jnp.minimum(chain[:, :1], 16) / 16.0], axis=-1)
        context = jnp.broadcast_to(context[:, None, :], (*actions.shape[:2], context.shape[-1]))
        act = jax.nn.one_hot(jnp.clip(actions[..., 4].astype(jnp.int32), 0, 9), 10)
        x = jnp.concatenate([ae, act, context], axis=-1)
        x = nn.tanh(nn.Dense(64, name="hidden")(x))
        delta = nn.Dense(
            1,
            kernel_init=nn.initializers.zeros_init(),
            bias_init=nn.initializers.zeros_init(),
            name="output",
        )(x)[..., 0]
        return delta * (chain[:, 0:1] > 0)


AGENT = RNNAgent(**asdict(ModelArgs()), embedding_shape=(MODEL_CAP, 1024))  # card expansion: CAP 20000 (was 999)
HEAD = ChainHead()


@jax.jit
def _apply_step(params, batch_stats, state, obs, chain):
    x = {k: obs[k] for k in OBS_KEYS}
    x["mask_"] = None
    state, logits, value, _ = AGENT.apply({"params": params["base"], "batch_stats": batch_stats}, x, state)
    logits = logits + HEAD.apply({"params": params["head"]}, chain, obs["actions_"])
    return state, logits, value[..., 0]


def init_rnn_state():
    return jax.tree.map(jnp.asarray, AGENT.init_rnn_state(1))


class ModelPool:
    """Thread-safe lazy loader and cache for base+chain-head checkpoints."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[Any, Any, Dict[str, Any]]] = {}
        self.id_codes: Dict[int, int] = {
            i + 1: int(line.split()[0])
            for i, line in enumerate(CODE_LIST_FILE.read_text().splitlines())
            if line.strip()
        }
        self.position_cards = json.loads(POSITION_CARDS_JSON.read_text())

    def get(self, model_id: str):
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            deck_id, meta = resolve_model(model_id)
            base_bytes = Path(meta["base"]).read_bytes()
            head_bytes = Path(meta["head"]).read_bytes()
            base = serialization.msgpack_restore(base_bytes)
            head = serialization.msgpack_restore(head_bytes)
            params = jax.device_put({"base": base["params"], "head": head["params"]})
            bstats = jax.device_put(base.get("batch_stats", {}))
            info = dict(
                meta,
                deck=deck_id,
                base_sha256=file_sha256(meta["base"]),
                head_sha256=file_sha256(meta["head"]),
            )
            self._cache[model_id] = (params, bstats, info)
            return self._cache[model_id]

    def infer(self, model_id: str, rstate, obs: Dict[str, Any], info: Dict[str, Any]):
        params, bstats, meta = self.get(model_id)
        obs_in = {k: jnp.asarray(obs[k]) for k in OBS_KEYS}
        chain_in = jnp.asarray(extract_chain_features(info))
        next_state, logits, value = _apply_step(params, bstats, rstate, obs_in, chain_in)
        logits_np = np.asarray(logits[0], dtype=np.float32)
        val_scalar = float(np.asarray(value[0]))
        return next_state, logits_np, val_scalar, meta


def _softmax(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return logits
    if not np.all(np.isfinite(logits)):
        return np.ones_like(logits) / len(logits)
    m = float(np.max(logits))
    exps = np.exp(logits - m)
    s = float(np.sum(exps))
    if s <= 0 or not math.isfinite(s):
        return np.ones_like(logits) / len(logits)
    return exps / s


def _place_to_board_coord(place: int, actor: int) -> Optional[Dict[str, Any]]:
    if place <= 0:
        return None
    if 1 <= place <= 7:
        return {"owner": actor, "zone": "mzone", "slot": place - 1}
    if 8 <= place <= 15:
        return {"owner": actor, "zone": "szone", "slot": place - 8}
    if 16 <= place <= 22:
        return {"owner": 1 - actor, "zone": "mzone", "slot": place - 16}
    if 23 <= place <= 30:
        return {"owner": 1 - actor, "zone": "szone", "slot": place - 23}
    return None


def read_ydk_sections(path) -> Dict[str, List[int]]:
    """Main / EX deck codes of a .ydk file (side deck ignored)."""
    sections: Dict[str, List[int]] = {"main": [], "extra": []}
    cur = None
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line == "#main":
            cur = "main"
        elif line == "#extra":
            cur = "extra"
        elif line.startswith("!"):
            cur = None
        elif cur and line.isdigit():
            sections[cur].append(int(line))
    return sections


def compute_snapshot_hash(snap: Dict[str, Any]) -> str:
    """Deterministic SHA256 digest of engine snapshot for replay verification."""
    cards_norm = sorted(
        (
            int(c.get("controller", 0)),
            int(c.get("location", 0)),
            int(c.get("sequence", 0)),
            int(c.get("position", 0)),
            int(c.get("code", 0)),
        )
        for c in snap.get("cards", [])
    )
    actions_norm = [
        (
            str(a.get("act", "")),
            str(a.get("phase", "")),
            str(a.get("spec", "")),
            int(a.get("place", 0)),
            bool(a.get("finish", False)),
            int(a.get("position", 0)),
            int(a.get("number", 0)),
            int(a.get("effect", 0)),
            int(a.get("code", 0)),
        )
        for a in snap.get("actions", [])
    ]
    payload = {
        "done": bool(snap.get("done", False)),
        "to_play": int(snap.get("to_play", 0)),
        "turn_player": int(snap.get("turn_player", 0)),
        "turn_count": int(snap.get("turn_count", 0)),
        "phase": int(snap.get("phase", 0)),
        "lp0": int(snap.get("lp0", 0)),
        "lp1": int(snap.get("lp1", 0)),
        "message": str(snap.get("message", "")),
        "cards": cards_norm,
        "actions": actions_norm,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class DuelSession:
    """Single playable / inspectable duel with strict secret masking, state_version, replay verification, and branching."""

    def __init__(
        self,
        card_db: CardDatabase,
        model_pool: ModelPool,
        deck0: str,
        deck1: str,
        model0_id: str,
        model1_id: str,
        ctrl0: str = "human",
        ctrl1: str = "ai",
        mode: str = "practice",
        seed: Optional[int] = None,
        use_position_adapter: bool = True,
        reveal_opponent: Optional[bool] = None,
        show_hint: Optional[bool] = None,
        parent_session_id: Optional[str] = None,
        branch_step: Optional[int] = None,
        custom_fixture: Optional[List[List[int]]] = None,
        fixture_draw_count: int = 0,
    ):
        validate_match_config(mode, ctrl0, deck0, model0_id, ctrl1, deck1, model1_id)
        ensure_engine_initialized()

        # Pre-resolve & verify models before touching engine
        model_pool.get(model0_id)
        model_pool.get(model1_id)
        get_environment_hashes()

        self.session_id = uuid.uuid4().hex[:16]
        self.parent_session_id = parent_session_id
        self.initial_branch_step = branch_step
        self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        self.db = card_db
        self.pool = model_pool
        self.deck0 = deck0
        self.deck1 = deck1
        self.model0_id = model0_id
        self.model1_id = model1_id
        self.ctrl = {0: ctrl0, 1: ctrl1}
        self.mode = mode  # "match" | "practice" | "spectate" | "review"
        self.disclosed_review = mode in ("spectate", "review")
        self.seed = int(seed if seed is not None else random.randint(1, 2**31 - 2))
        self.use_position_adapter = bool(use_position_adapter)
        self.custom_fixture = custom_fixture
        self.fixture_draw_count = int(fixture_draw_count) if custom_fixture is not None else 0

        if reveal_opponent is None:
            self.reveal_opponent = (mode == "spectate")
        else:
            if mode in ("match", "practice"):
                self.reveal_opponent = False
            elif mode == "spectate":
                self.reveal_opponent = True
            else:
                self.reveal_opponent = bool(reveal_opponent)

        if show_hint is None:
            self.show_hint = (mode != "match")
        else:
            self.show_hint = False if mode == "match" else bool(show_hint)

        self.state_version = 1
        self.status = "ready"  # "ready" | "finished" | "error"
        self.error_message: Optional[str] = None

        self.env = None
        self.obs = None
        self.info = None
        self.snapshot = None
        self.done = False
        self.end_info: Optional[Dict[str, Any]] = None
        self.end_marker: Optional[Dict[str, Any]] = None
        self.rstates = {0: None, 1: None}
        self.pos_adapters = {0: None, 1: None}

        self.action_history: List[int] = []
        self.step_records: List[Dict[str, Any]] = []
        self.eval_timeline: List[Dict[str, Any]] = []
        self.current_eval: Optional[Dict[str, Any]] = None
        self.initial_eval: Optional[Dict[str, Any]] = None
        self.last_human_eval: Optional[Dict[str, Any]] = None
        self.current_actions: List[Dict[str, Any]] = []
        self.pending_next_rstate = None
        self.guard_replaced = {0: 0, 1: 0}  # AI moves changed by SELF_NEGATE_GUARD and played (not lowered by undo / rewind)
        self.saved_guard_status: Optional[Dict[str, Any]] = None  # preserved from loaded replay metadata
        self._guard_dirty = False  # True once the live guard replaces a played move in this session

        # Branch archive: keeps full history of original + forked branches
        self._branch_seq = 0
        self.active_branch_id = "main"
        self.branches: Dict[str, Dict[str, Any]] = {}

        self._reset_from_scratch()
        self._sync_active_branch()

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None
            gc.collect()

    def _create_env(self):
        self.close()
        fx = self.custom_fixture if self.custom_fixture is not None else []
        if self.fixture_draw_count:
            _native_mod.set_benchmark_fixture(fx, self.fixture_draw_count)
        else:
            _native_mod.set_benchmark_fixture(fx)
        raw = ygoenv.make(
            "YGOPro-v1",
            env_type="gymnasium",
            num_envs=1,
            num_threads=1,
            seed=self.seed,
            deck1=self.deck0,
            deck2=self.deck1,
            player=-1,
            play_mode="self",
            max_options=128,
            n_history_actions=32,
            oppo_info=False,
            async_reset=False,
            max_steps=MAX_GAME_DECISIONS,
            max_episode_steps=MAX_GAME_DECISIONS,
            timeout=NATIVE_TIMEOUT,
            greedy_reward=False,
        )
        raw.num_envs = 1
        env = EnvPreprocess(raw, skip_mask=True)
        obs, info = env.reset()
        return env, clamp_obs(obs), info

    def _reset_from_scratch(self):
        self.env, self.obs, self.info = self._create_env()
        self.snapshot = _native_mod.benchmark_snapshot()
        self._events_seen = int(self.snapshot.get("events_total", 0))
        self._shown = []
        self.chain_log = []
        self._prev_chain = []
        self._update_chain_log(0)
        self.done = bool(self.snapshot.get("done", False))
        self.status = "finished" if self.done else "ready"
        self.error_message = None
        self.end_info = None
        self.end_marker = None
        self.rstates = {0: init_rnn_state(), 1: init_rnn_state()}
        self.pos_adapters = {
            0: PositionDecision(self.pool.position_cards),
            1: PositionDecision(self.pool.position_cards),
        }
        self.action_history = []
        self.step_records = []
        self.eval_timeline = []
        self.current_eval = None
        self.initial_eval = None
        self.last_human_eval = None
        self.current_actions = []
        self.pending_next_rstate = None
        self._analyze_current_state()
        self.initial_eval = dict(self.current_eval) if self.current_eval is not None else None

    def _model_for(self, seat: int) -> str:
        return self.model0_id if seat == 0 else self.model1_id

    def _viewer_perspective(self) -> int:
        if self.ctrl[0] == "human" and self.ctrl[1] != "human":
            return 0
        if self.ctrl[1] == "human" and self.ctrl[0] != "human":
            return 1
        return 0

    def _is_secret_mode(self) -> bool:
        """True when opponent's private cards, actions, eval, and seed must be strictly withheld.
        2026-12-03 review fix: after the game ends this follows 「相手公開」 (turned ON once at the end of a match /
        practice game) instead of always revealing, so unticking it hides the opponent's cards again."""
        if self.mode == "spectate":
            return False
        if (self.done or self.mode == "review") and self.reveal_opponent:
            return False
        return True

    def _can_expose_seed_and_export(self) -> bool:
        if self.done:
            return True
        return self.mode in ("spectate", "review")

    def _is_card_visible_to_viewer(self, c: Dict[str, Any], viewer: int) -> bool:
        if self.mode == "spectate":
            return True
        if (self.done or self.mode == "review") and self.reveal_opponent:
            return True
        if int(c["controller"]) == viewer:
            return True
        loc = int(c["location"])
        pos = int(c["position"])
        if loc == LOC_GRAVE:
            return True
        if loc == LOC_HAND:
            return False
        if loc == LOC_EXTRA:
            return not (pos & POS_FACEDOWN)
        if loc & LOC_OVERLAY:
            return True
        if pos & POS_FACEDOWN:
            return False
        return True

    def _is_coord_visible_on_board(self, owner: int, zone: str, slot: int, viewer: int) -> bool:
        """Check whether a card on the board at (owner, zone, slot) is publicly visible to `viewer`."""
        if owner == viewer:
            return True
        if zone in ("grave",):
            return True
        if zone in ("hand", "deck"):
            return False
        loc_map = {"mzone": LOC_MZONE, "szone": LOC_SZONE, "removed": LOC_REMOVED, "extra": LOC_EXTRA}
        target_loc = loc_map.get(zone)
        if target_loc is None:
            return False
        for c in (self.snapshot or {}).get("cards", []):
            if int(c["controller"]) == owner and int(c["location"]) == target_loc and int(c["sequence"]) == slot:
                return not (int(c["position"]) & POS_FACEDOWN)
        return False

    @staticmethod
    def _spec_to_board_coord(spec: str, actor: int) -> Optional[Dict[str, Any]]:
        if not spec:
            return None
        opp = spec.startswith("o")
        s = spec[1:] if opp else spec
        owner = (1 - actor) if opp else actor
        if not s:
            return None
        if s[0].isdigit():
            return {"owner": owner, "zone": "deck", "slot": int(s) - 1}
        zmap = {"h": "hand", "m": "mzone", "s": "szone", "g": "grave", "r": "removed", "x": "extra"}
        zone = zmap.get(s[0])
        if not zone:
            return None
        digits = ""
        for ch in s[1:]:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            return None
        return {"owner": owner, "zone": zone, "slot": int(digits) - 1}

    def _is_opponent_action_secret(self, raw_a: Dict[str, Any], message: str, actor: int, viewer: int) -> bool:
        """Determine whether an opponent action involves hidden cards whose identity must not leak in logs."""
        if actor == viewer:
            return False
        act = str(raw_a.get("act", "None"))
        phase = str(raw_a.get("phase", "None"))
        if phase != "None" or act == "Cancel" or bool(raw_a.get("finish", False)):
            return False
        if act in ("MSet", "Set"):
            return True
        spec = str(raw_a.get("spec", ""))
        sc = self._spec_to_board_coord(spec, actor)
        if message in ("select_card", "select_tribute", "select_unselect_card", "select_sum", "select_position", "select_option"):
            if sc is None:
                return True
            if not self._is_coord_visible_on_board(sc["owner"], sc["zone"], sc["slot"], viewer):
                return True
        if message in ("select_place", "select_disfield"):
            return True
        if sc is not None and sc["owner"] != viewer and sc["zone"] in ("mzone", "szone", "removed", "extra"):
            if not self._is_coord_visible_on_board(sc["owner"], sc["zone"], sc["slot"], viewer):
                # Activating a face-down S/T reveals it, whereas other actions on face-down cards stay hidden
                if act != "Activate":
                    return True
        return False

    def _analyze_current_state(self):
        if self.done:
            self.current_eval = None
            self.current_actions = []
            self.pending_next_rstate = None
            return

        tp = int(self.info["to_play"][0])
        n_opt = int(self.info["num_options"][0])
        model_id = self._model_for(tp)

        next_rstate, logits_all, v_tp, meta = self.pool.infer(model_id, self.rstates[tp], self.obs, self.info)
        self.pending_next_rstate = next_rstate

        raw_actions = list(self.snapshot.get("actions", []))
        n_legal = len(raw_actions)
        valid_logits = logits_all[:n_legal] if n_legal > 0 else np.zeros((0,), dtype=np.float32)

        eval_valid = bool(math.isfinite(v_tp)) and (n_legal == 0 or bool(np.all(np.isfinite(valid_logits))))
        probs = _softmax(valid_logits) if n_legal > 0 else np.zeros((0,), dtype=np.float32)
        raw_argmax = int(np.argmax(valid_logits)) if (n_legal > 0 and np.all(np.isfinite(valid_logits))) else 0
        recommended_idx = raw_argmax
        adapter_note = None

        msg = str(self.snapshot.get("message", ""))
        if self.use_position_adapter and msg == "select_position" and n_legal > 0:
            actions_arr = np.asarray(self.obs["actions_"])[0]
            cards_arr = np.asarray(self.obs["cards_"])[0]
            g_arr = np.asarray(self.obs["global_"])[0]
            code = self.pool.id_codes.get(int(actions_arr[raw_argmax, 1]) * 256 + int(actions_arr[raw_argmax, 2]), 0)
            public_tuner = any(
                (int(c[0]) * 256 + int(c[1]))
                and int(c[4]) == 1
                and (int(c[2]) == 5 or int(c[2]) == 3 and int(c[5]) in (1, 4, 5))
                and bool(c[27])
                for c in cards_arr
            )
            chosen = self.pos_adapters[tp].choose(
                code,
                actions_arr[:n_opt, 8].astype(int).tolist(),
                raw_argmax,
                int(g_arr[4]),
                bool(g_arr[7]),
                int(g_arr[5]) in (8, 9),
                public_tuner,
                None,
                None,
            )
            if chosen != raw_argmax:
                adapter_note = self.pos_adapters[tp].events[-1]["reason"]
            recommended_idx = int(chosen)

        recommended_idx, guard_overrode = self_negate.recommend(SELF_NEGATE_GUARD, self.snapshot, recommended_idx, valid_logits)

        if not eval_valid:
            v_tp = 0.0
        v_p0 = float(v_tp if tp == 0 else -v_tp)
        win_prob_p0 = float(np.clip((v_p0 + 1.0) * 0.5, 0.0, 1.0))
        p_clamped = float(np.clip(win_prob_p0, 0.001, 0.999))
        shogi_score_p0 = int(round(600.0 * math.log(p_clamped / (1.0 - p_clamped))))

        viewer = self._viewer_perspective()
        spectate = self.mode == "spectate"
        obs_actions = np.asarray(self.obs["actions_"])[0]

        formatted_actions: List[Dict[str, Any]] = []
        for i, a in enumerate(raw_actions):
            hidden = False
            sc = self._spec_to_board_coord(str(a.get("spec", "")), tp)
            # Protect opponent's secret cards when viewer is looking at viewer's actions.
            # When opponent AI is acting (tp != viewer), out_actions is withheld in secret mode anyway,
            # and public revelations (Activate/Summon/SpSummon) must keep their real card name/code.
            if self._is_secret_mode() and tp == viewer and sc is not None and sc["owner"] != viewer:
                if sc["zone"] in ("hand", "deck", "extra") or not self._is_coord_visible_on_board(sc["owner"], sc["zone"], sc["slot"], viewer):
                    hidden = not self._shown_to(viewer, sc["owner"], sc["zone"], int(a.get("code") or 0))

            row = obs_actions[i].tolist() if i < len(obs_actions) else None
            fa = self.db.format_action(
                a,
                msg,
                obs_action_row=row,
                hidden=hidden,
                actor=tp,
                viewer=viewer,
                spectate=spectate,
            )
            fa["prob"] = float(probs[i]) if i < len(probs) else 0.0
            fa["logit"] = float(valid_logits[i]) if (i < len(valid_logits) and math.isfinite(float(valid_logits[i]))) else 0.0
            fa["is_ai_top"] = i == recommended_idx
            fa["is_raw_argmax"] = i == raw_argmax
            coord = _place_to_board_coord(fa["place"], tp) if fa["place"] else None
            if coord:
                fa["board_coord"] = coord
            if sc:
                fa["spec_coord"] = sc
            formatted_actions.append(fa)

        ranked = sorted(formatted_actions, key=lambda x: x["prob"], reverse=True)
        shown = list(ranked[:6])
        if not any(c["index"] == recommended_idx for c in shown):
            rec_action = next((c for c in formatted_actions if c["index"] == recommended_idx), None)
            if rec_action is not None:
                shown = shown[:5] + [rec_action] if len(shown) >= 6 else shown + [rec_action]
        top_candidates = [
            {
                "index": c["index"],
                "label": c["label"],
                "prob": c["prob"],
                "is_ai_top": c["is_ai_top"],
                "is_raw_argmax": c["is_raw_argmax"],
                "code": c["code"],
            }
            for c in shown
        ]

        self.current_actions = formatted_actions
        self.current_eval = {
            "available": True,
            "eval_valid": eval_valid,
            "is_stale": False,
            "stale_reason": None,
            "step_index": len(self.action_history),
            "to_play": tp,
            "observer_seat": tp,
            "viewer_seat": viewer,
            "turn": int(self.snapshot.get("turn_count", 0)),
            "phase": int(self.snapshot.get("phase", 0)),
            "phase_name": PHASE_NAMES.get(int(self.snapshot.get("phase", 0)), ""),
            "model_id": model_id,
            "eval_version": EVAL_VERSION,
            "eval_type": EVAL_TYPE_LABEL,
            "calibration_status": meta.get("calibration_status", "uncalibrated"),
            "value_target": meta.get("value_target", ""),
            "value_trained": bool(meta.get("value_trained", True)),
            "value_actor": v_tp,
            "value_p0": v_p0,
            "win_prob_p0": win_prob_p0,
            "shogi_score_p0": shogi_score_p0,
            "recommended_index": recommended_idx,
            "raw_argmax": raw_argmax,
            "adapter_overrode": recommended_idx != raw_argmax,
            "adapter_note": adapter_note,
            "guard_overrode": guard_overrode,
            "top_candidates": top_candidates,
        }
        if tp == viewer:
            self.last_human_eval = dict(self.current_eval)

    # ------------------------------------------------------------ chain links and their targets (display, 2026-11-19)
    # The arena native (experiments/arena-target-native-20261119) adds, per public chain link, the activating card's place
    # ('source') and the cards it targeted (MSG_BECOME_TARGET, 'targets'), plus the last select hint. Every new link and
    # every new target is kept in self.chain_log (rebuilt on every replay, as the session always replays from scratch).
    def _raw_card_at(self, ctl: int, loc: int, seq: int) -> Optional[Dict[str, Any]]:
        for c in (self.snapshot or {}).get("cards", []):
            if int(c["controller"]) == ctl and int(c["location"]) == loc and int(c["sequence"]) == seq:
                return dict(c)
        return None

    def _update_chain_log(self, step_index: int) -> None:
        if not hasattr(self, "chain_log"):
            self.chain_log, self._prev_chain = [], []
        if not hasattr(self, "_chain_entries"):
            self._chain_entries = []
        chain = list((self.snapshot or {}).get("public_chain", []))
        prev = self._prev_chain
        turn = int((self.snapshot or {}).get("turn_count", 0))
        for k, link in enumerate(chain):
            same = k < len(prev) and prev[k].get("code") == link.get("code") and prev[k].get("player") == link.get("player")
            if not same:
                src = link.get("source")
                self.chain_log.append({
                    "step_index": step_index, "turn": turn, "link": k + 1, "player": int(link.get("player", 0)),
                    "code": int(link.get("code", 0)), "description": int(link.get("description", 0)),
                    "source": list(src) if src else None,
                    "source_card": self._raw_card_at(*src) if src else None,
                    "targets": [],
                })
                n_old = 0
            else:
                n_old = len(prev[k].get("targets", []))
            entry = next((e for e in reversed(self.chain_log) if e["link"] == k + 1), None)
            for t in list(link.get("targets", []))[n_old:]:
                if entry is not None:
                    entry["targets"].append({"place": list(t), "card": self._raw_card_at(*t)})
        # the log entries of the current chain, in link order (cards as they were when activated / targeted)
        entries = []
        for k in range(len(chain)):
            entries.append(next((e for e in reversed(self.chain_log) if e["link"] == k + 1), None))
        self._chain_entries = entries
        self._prev_chain = [dict(l, targets=list(l.get("targets", []))) for l in chain]
        if len(self.chain_log) > 400:
            del self.chain_log[:-400]

    def _public_card_ref(self, raw: Optional[Dict[str, Any]], place, viewer: int) -> Dict[str, Any]:
        ctl, loc, seq = (int(x) for x in place)
        zone = {LOC_HAND: "手札", LOC_MZONE: "モンスターゾーン", LOC_SZONE: "魔法・罠ゾーン", LOC_GRAVE: "墓地",
                LOC_REMOVED: "除外", LOC_EXTRA: "EXデッキ", 0x01: "デッキ"}.get(loc & 0x7F, "場")
        if loc & LOC_OVERLAY:
            zone = "エクシーズ素材"
        if loc == LOC_SZONE and seq == 5:
            zone = "フィールドゾーン"
        visible = raw is not None and self._is_card_visible_to_viewer(raw, viewer)
        code = int(raw["code"]) if visible else 0
        return {"owner": ctl, "location": loc, "sequence": seq,
                "zone": ("自分の" if ctl == viewer else "相手の") + zone,
                "code": code, "name": self.db.name(code) if code else "裏向きカード"}

    def _chain_log_public(self, viewer: int) -> List[Dict[str, Any]]:
        out = []
        for e in self.chain_log[-60:]:
            out.append({
                "step_index": e["step_index"], "turn": e["turn"], "link": e["link"], "player": e["player"],
                "code": e["code"], "name": self.db.name(e["code"]),
                "effect_text": self.db.raw_effect_desc(e["description"], e["code"]),
                "source": self._public_card_ref(e["source_card"], e["source"], viewer) if e["source"] else None,
                "targets": [self._public_card_ref(t["card"], t["place"], viewer) for t in e["targets"]],
            })
        return out

    # ------------------------------------------------------------ public event log (display, 2026-11-27)
    # User request: 「相手が効果で何をセットしたか何をサーチしたかが全くわからない」. The arena native
    # (experiments/arena-events-native-20261127) logs every MSG_MOVE / MSG_DRAW / MSG_CONFIRM_CARDS / MSG_CONFIRM_DECKTOP
    # with the chain link being resolved. Each step keeps the raw events it produced (rebuilt on every replay); what a
    # viewer may see is decided when the state is built: a card's name is shown only if it was public before or after
    # the move, belongs to the viewer, or was shown to the viewer (ConfirmCards, as search effects do).
    _REASONS = [(0x80, "コスト"), (0x1, "破壊"), (0x20, "戦闘"), (0x2, "リリース"), (0x8, "素材"), (0x4000, "捨てる")]

    def _pull_events(self, turn: int) -> List[List[int]]:
        try:
            new = [list(map(int, e)) for e in _native_mod.benchmark_events(int(getattr(self, "_events_seen", 0)))]
        except Exception:
            return []
        self._events_seen = int(getattr(self, "_events_seen", 0)) + len(new)
        return new

    def _update_shown(self, events: List[List[int]]) -> None:
        """Cards the engine has just shown to a player (ConfirmCards to that player, ConfirmDecktop to both), kept until
        the next card movement, like the native disclosures. A selection among them may then name them (キラーチューン・
        キュー / クラックル: confirm, then choose)."""
        for e in events:
            kind, code, frm = e[0], e[1], e[2]
            if kind == 1:
                self._shown = []
            elif kind in (2, 4):
                c, loc = frm & 0xFF, (frm >> 8) & 0xFF
                for pl in ((e[5],) if kind == 2 else (0, 1)):
                    self._shown.append((pl, c, loc, code))

    def _shown_to(self, viewer: int, owner: int, zone: str, code: int) -> bool:
        loc = {"hand": LOC_HAND, "deck": LOC_DECK, "extra": LOC_EXTRA}.get(zone)
        return bool(code) and loc is not None and (viewer, owner, loc, code) in getattr(self, "_shown", [])

    def _public_card_obj(self, code: int) -> Dict[str, Any]:
        meta = self.db.get(code) if code else None
        return {"code": code, "name": meta["name"] if meta else self.db.name(code),
                "frame": meta["frame"] if meta else "normal", "type_label": meta["type_label"] if meta else "",
                "atk": meta["atk"] if meta else None, "def": meta["def"] if meta else None,
                "level": meta["level"] if meta else 0, "race": meta["race"] if meta else "",
                "attribute": meta["attribute"] if meta else "", "desc": meta["desc"] if meta else "",
                "controller": -1, "location": 0, "sequence": -1, "position": 1, "face_down": False,
                "defense_pos": False, "visible": True}

    @staticmethod
    def _unpack_place(x: int):
        return x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF, (x >> 24) & 0xFF

    @staticmethod
    def _place_public(loc: int, pos: int) -> bool:
        if loc & LOC_OVERLAY or loc == LOC_GRAVE:
            return True
        if loc in (LOC_MZONE, LOC_SZONE, LOC_REMOVED, LOC_EXTRA):
            return not (pos & POS_FACEDOWN)
        return False

    @staticmethod
    def _zone_ja(loc: int, seq: int) -> str:
        if loc & LOC_OVERLAY:
            return "エクシーズ素材"
        if loc == LOC_SZONE and seq == 5:
            return "フィールドゾーン"
        return {LOC_DECK: "デッキ", LOC_HAND: "手札", LOC_MZONE: "モンスターゾーン", LOC_SZONE: "魔法・罠ゾーン",
                LOC_GRAVE: "墓地", LOC_REMOVED: "除外", LOC_EXTRA: "EXデッキ"}.get(loc, "場")

    def _format_events(self, events: List[List[int]], viewer: int, secret: bool) -> List[Dict[str, Any]]:
        spectate = self.mode == "spectate"

        def who(seat: int) -> str:
            if spectate:
                return "先攻" if seat == 0 else "後攻"
            return "自分" if seat == viewer else "相手"

        confirms = [i for i, e in enumerate(events) if e[0] == 2]
        used = set()
        out: List[Dict[str, Any]] = []
        i = 0
        while i < len(events):
            kind, code, frm, to, reason, player, src_code, src_player = events[i]
            n_before = len(out)
            src = ""
            if src_player != 0xFF and src_code and src_code != code:
                src = f"「{self.db.name(src_code)}」の効果"
            if kind == 3:  # draws (grouped)
                codes = [code]
                while i + 1 < len(events) and events[i + 1][0] == 3 and events[i + 1][5] == player:
                    i += 1
                    codes.append(events[i][1])
                shown = (not secret) or player == viewer
                names = "".join(f"「{self.db.name(c)}」" for c in codes) if shown else ""
                out.append({"kind": "draw", "seat": player, "important": False, "hidden": not shown,
                            "code": codes[0] if shown and len(codes) == 1 else 0,
                            "text": f"{who(player)}：カードを{len(codes)}枚ドロー" + (f"（{names}）" if names else ""),
                            "source": src})
            elif kind in (2, 4):
                if i in used:
                    i += 1
                    continue
                c, loc, seq, _ = self._unpack_place(frm)
                if kind == 2 and secret and player != viewer:
                    i += 1
                    continue  # the viewer showed a card to the opponent: nothing new for the viewer
                if kind == 2 and c == player:
                    i += 1
                    continue  # a player confirming own cards (e.g. a deck look) is not a reveal to the other
                codes = [code]
                j = i + 1
                while j < len(events) and events[j][0] == kind and j not in used and events[j][5] == player \
                        and (events[j][2] & 0xFF) == c and ((events[j][2] >> 8) & 0xFF) == loc:
                    codes.append(events[j][1])
                    used.add(j)
                    j += 1
                i = j - 1
                names = "".join(f"「{self.db.name(x)}」" for x in codes[:8]) + (f"ほか{len(codes) - 8}枚" if len(codes) > 8 else "")
                zone = self._zone_ja(loc, seq)
                if kind == 4:
                    text, title = f"{who(c)}のデッキの上から{len(codes)}枚めくった：{names}", f"{who(c)}のデッキの上（{len(codes)}枚）"
                elif src_player == player:  # looked at by the player whose effect is resolving (キラーチューン・ロタリー etc.)
                    looker = "" if (not spectate and player == viewer) else f"{who(player)}が"
                    text = f"{looker}{who(c)}の{zone}を確認（{len(codes)}枚）：{names}"
                    title = f"{who(c)}の{zone}（{len(codes)}枚）"
                else:
                    text, title = f"{who(c)}：{zone}の{names}を公開", f"{who(c)}が公開した{zone}のカード"
                out.append({"kind": "reveal", "seat": c, "important": True, "hidden": False, "code": codes[0],
                            "text": text, "source": src, "cards_title": title,
                            "cards": [self._public_card_obj(x) for x in codes]})
            elif kind == 1:
                fc, fl, fs, fp = self._unpack_place(frm)
                tc, tl, ts, tp = self._unpack_place(to)
                if fl == 0 and tl == 0:
                    i += 1
                    continue
                seat = tc if tl else fc
                visible = (not secret) or fc == viewer or tc == viewer or self._place_public(fl, fp) \
                    or self._place_public(tl, tp)
                if not visible and tl == LOC_HAND:
                    for j in confirms:
                        if j > i and j not in used and events[j][1] == code and events[j][5] == viewer \
                                and (events[j][2] & 0xFF) == tc and ((events[j][2] >> 8) & 0xFF) == LOC_HAND:
                            used.add(j)
                            visible = True
                            break
                name = f"「{self.db.name(code)}」" if visible else "カード1枚（非公開）"
                fz, tz = self._zone_ja(fl, fs), self._zone_ja(tl, ts)
                facedown = bool(tp & POS_FACEDOWN)
                important = False
                if tl & LOC_OVERLAY:
                    verb = f"{name}が{fz}からエクシーズ素材になった"
                elif tl == LOC_HAND:
                    if fl in (LOC_DECK, LOC_GRAVE, LOC_REMOVED):
                        verb, important = f"{name}を{fz}から手札に加えた", True
                    else:
                        verb = f"{name}が{fz}から手札に戻った"
                elif tl == LOC_DECK:
                    verb = f"{name}が{fz}からデッキに戻った"
                elif tl == LOC_EXTRA:
                    verb = f"{name}が{fz}からEXデッキに" + ("表側で加わった" if not facedown else "戻った")
                elif tl == LOC_GRAVE:
                    if fl == LOC_HAND and reason & 0x4000:
                        verb = f"{name}を手札から捨てた"
                    elif reason & 0x1:
                        verb = f"{name}が破壊され{fz}から墓地へ送られた"
                    else:
                        verb = f"{name}が{fz}から墓地へ送られた"
                        important = fl == LOC_DECK
                elif tl == LOC_REMOVED:
                    verb = f"{name}が{fz}から" + ("裏側で" if facedown else "") + "除外された"
                    important = fl in (LOC_DECK, LOC_EXTRA)
                elif tl == LOC_MZONE:
                    if fl == LOC_MZONE:
                        verb = f"{name}のコントロールが移った" if fc != tc else f"{name}がモンスターゾーンを移動"
                    elif facedown:
                        verb, important = f"{name}を{fz}から裏側守備表示でセット", True
                    elif fl == 0:
                        verb = f"{name}を特殊召喚（トークン）"
                    else:
                        verb = f"{name}が{fz}からモンスターゾーンに出た"
                elif tl == LOC_SZONE:
                    if fl == LOC_SZONE and fc == tc:
                        verb = f"{name}が{tz}を移動"
                    elif facedown:
                        verb, important = f"{name}を{fz}から{tz}にセット", True
                    else:
                        verb = f"{name}を{fz}から{tz}に置いた"
                        important = fl == LOC_DECK
                elif tl == 0:
                    verb = f"{name}が{fz}から取り除かれた"
                else:
                    verb = f"{name}が{fz}から{tz}へ移動"
                tags = [lbl for flag, lbl in self._REASONS if reason & flag and lbl not in verb]
                if "破壊" in verb:
                    tags = [t for t in tags if t != "破壊"]
                out.append({"kind": "move", "seat": seat, "important": important, "hidden": not visible,
                            "code": code if visible else 0, "from": fz, "to": tz,
                            "text": f"{who(seat)}：{verb}" + (f"（{'・'.join(tags)}）" if tags and "コスト" in tags else ""),
                            "source": src})
            for e in out[n_before:]:
                e["src_seat"] = src_player if src_player != 0xFF else None
            i += 1
        return out

    def _reveal_popup(self, events_by_step: Dict[int, List[Dict[str, Any]]], viewer: int) -> Optional[Dict[str, Any]]:
        """The opponent's cards the viewer was just shown (last step), to open as a card list once."""
        if self.mode == "spectate" or not self.step_records:
            return None
        k = self.step_records[-1]["step_index"]
        evs = events_by_step.get(k) or []
        # 2026-12-02 (user: カードを手札に加えた時のUI…毎回×押すの面倒くさい): no window to close any more. Cards the
        # viewer's OWN effect let them look at (キラーチューン・ロタリー: 相手の手札を確認→サーチ / キュー / クラックル) are a
        # "peek": shown until the viewer's next click. The opponent showing a card (手札の…を公開, their own excavations)
        # is a "toast": shown briefly. Both let clicks through; 「相手の動き」 / history lines still open the card list.
        for n in range(len(evs) - 1, -1, -1):
            e = evs[n]
            if e["kind"] == "reveal" and e.get("cards") and e["seat"] != viewer:
                style = "peek" if e.get("src_seat") == viewer else "toast"
                return {"id": f"{self.session_id}:{k}:{n}", "title": e["cards_title"], "cards": e["cards"],
                        "text": e.get("text", ""), "style": style}
        return None

    def _events_for_viewer(self, viewer: int, secret: bool):
        """Per step formatted events, and the events since the viewer's last own decision (event bar)."""
        per_step = {r["step_index"]: self._format_events(r.get("events") or [], viewer, secret)
                    for r in self.step_records[-2000:]}
        last_own = max((r["step_index"] for r in self.step_records
                        if r["to_play"] == viewer and self.ctrl.get(viewer) == "human"), default=None)
        if last_own is None:
            recent_steps = [r["step_index"] for r in self.step_records[-1:]]
        else:
            recent_steps = [r["step_index"] for r in self.step_records if r["step_index"] >= last_own]
        recent = []
        for k in recent_steps:
            for e in per_step.get(k) or self._format_events(
                    next((r.get("events") or [] for r in self.step_records if r["step_index"] == k), []), viewer, secret):
                if e["kind"] == "draw" and e["seat"] == viewer:
                    continue
                recent.append(dict(e, step_index=k))
        return per_step, recent[-16:]

    # select_chain timing (arena native 'chain_timing' = core hint timings of the asked player / the other player).
    _PHASE_TIMINGS = [  # (flag, label); phase windows: the turn player is moving on, quick effects can be used now
        (0x1, "ドローフェイズ"), (0x2, "スタンバイフェイズ"), (0x4, "メインフェイズ終了時"), (0x8, "バトルフェイズ開始時"),
        (0x4000000, "バトルステップ終了時"), (0x10, "バトルフェイズ終了時"), (0x20, "エンドフェイズ"),
    ]
    _EVENT_TIMINGS = [
        (0x1000, "攻撃宣言時"), (0x4000, "ダメージ計算時"), (0x2000, "ダメージステップ"), (0x8000000, "戦闘後"),
        (0x40, "召喚成功時"), (0x100, "反転召喚成功時"), (0x80, "特殊召喚成功時"), (0x200, "モンスターのセット後"),
        (0x400, "魔法・罠のセット後"), (0x800, "表示形式の変更後"), (0x80000, "カードの破壊後"), (0x800000, "墓地へ送られた後"),
        (0x100000, "除外後"), (0x200000, "手札に加わった後"), (0x400000, "デッキに戻った後"), (0x10000, "ドロー後"),
        (0x20000, "ダメージ後"), (0x40000, "回復後"), (0x2000000, "装備後"), (0x8000, "チェーン処理後"),
        (0x1000000, "バトルフェイズ中"),
    ]

    def _chain_timing_info(self, snap: Dict[str, Any], viewer: int) -> Dict[str, Any]:
        if str(snap.get("message", "")) != "select_chain":
            return {"label": "", "phase_window": False}
        tp = int(snap.get("to_play", 0))
        turn_player = int(snap.get("turn_player", 0))
        whose = "自分の" if turn_player == viewer else "相手の"
        if snap.get("public_chain"):
            last = snap["public_chain"][-1]
            who = "自分" if int(last.get("player", 0)) == viewer else "相手"
            return {"label": f"チェーン{len(snap['public_chain'])}（{who}の「{self.db.name(int(last.get('code', 0)))}」）に対して",
                    "phase_window": False}
        t_self, t_other = (list(snap.get("chain_timing") or (0, 0)) + [0, 0])[:2]
        t_turn = t_self if tp == turn_player else t_other
        t_all = int(t_self) | int(t_other)
        phase = int(snap.get("phase", 0))
        for flag, label in self._PHASE_TIMINGS:
            if int(t_turn) & flag:
                if flag == 0x4:
                    label = "メインフェイズ2終了時" if phase == 0x100 else "メインフェイズ1終了時"
                return {"label": f"{whose}{label}", "phase_window": True}
        for flag, label in self._EVENT_TIMINGS:
            if t_all & flag:
                return {"label": f"{whose}ターン：{label}", "phase_window": False}
        return {"label": f"{whose}{PHASE_NAMES.get(phase, '')}", "phase_window": False}

    def _build_public_history_row(self, full_row: Dict[str, Any], raw_a: Dict[str, Any], msg: str, tp: int, viewer: int) -> Dict[str, Any]:
        is_secret = self._is_opponent_action_secret(raw_a, msg, tp, viewer)
        if not is_secret:
            return {
                "step_index": full_row["step_index"],
                "to_play": full_row["to_play"],
                "ctrl": full_row["ctrl"],
                "turn": full_row["turn"],
                "phase_name": full_row["phase_name"],
                "act": full_row["act"],
                "zone_label": full_row.get("zone_label", ""),
                "label": full_row["label"],
                "card_name": full_row["card_name"],
                "code": full_row["code"],
                "is_ai_top": full_row["is_ai_top"] if tp == viewer else False,
                "win_prob_p0": full_row["win_prob_p0"] if tp == viewer else None,
                "shogi_score_p0": full_row["shogi_score_p0"] if tp == viewer else None,
                "post_win_prob_p0": None,
                "post_shogi_score_p0": None,
                "secret_masked": False,
            }
        act = str(raw_a.get("act", "None"))
        if act in ("MSet", "Set"):
            masked_label = "カードをセット（非公開）"
        elif msg in ("select_place", "select_disfield"):
            from .card_db import place_to_label
            masked_label = place_to_label(int(raw_a.get("place") or 0), actor=tp, viewer=viewer, spectate=False)
        else:
            masked_label = "相手：非公開カードを選択"
        return {
            "step_index": full_row["step_index"],
            "to_play": full_row["to_play"],
            "ctrl": full_row["ctrl"],
            "turn": full_row["turn"],
            "phase_name": full_row["phase_name"],
            "act": "Hidden",
            "zone_label": "",
            "label": masked_label,
            "card_name": "裏向きカード",
            "code": 0,
            "is_ai_top": False,
            "win_prob_p0": None,
            "shogi_score_p0": None,
            "post_win_prob_p0": None,
            "post_shogi_score_p0": None,
            "secret_masked": True,
        }

    _HINTED_SELECTS = ("select_card", "select_tribute", "select_unselect_card", "select_sum", "select_counter")

    def _select_hint_is_stale(self, snap: Dict[str, Any], hint_val: int, tp: int) -> bool:
        """2026-12-11 (user: 手札から捨てるカードを選ぶときも「手札に加えるカードを選んでください」と出る): the engine keeps
        the last Duel.Hint(HINT_SELECTMSG) until a script sends a new one, and many scripts select a second time
        without one (e.g. 幻魔皇ラビエル: search with HINTMSG_ATOHAND, then pick the card to discard with no hint).
        A hint is stale when this is a fresh choice (not the next pick of a multi-card choice) and an earlier choice
        by the same player in the same resolution (no chain / main-phase / battle prompt in between) already used the
        very same hint, with no other hint shown in between."""
        ms = snap.get("multi_select")
        if ms is not None and len(ms) > 0 and int(ms[0]) > 0:
            return False  # next pick of the same multi-card choice: the hint still applies
        last = self.step_records[-1] if self.step_records else None
        if (last is not None and str(snap.get("message", "")) == "select_unselect_card" and last["message"] == "select_unselect_card"
                and last["to_play"] == tp and not last.get("was_finish", False)):
            return False  # select_unselect_card asks again after every pick (no multi_select count): same choice
        for rec in reversed(self.step_records):
            if "hint_val" not in rec:
                return False
            if rec["message"] in ("select_chain", "select_idlecmd", "select_battlecmd"):
                return False  # a new activation / chain step: its own (possibly identical) hint was sent again
            if rec["hint_val"] != hint_val:
                return False  # another hint came in between: this one was sent again for this choice
            if rec["message"] in self._HINTED_SELECTS and rec["to_play"] == tp and rec.get("hint_player") == tp:
                return True
        return False

    def _fallback_select_hint(self, snap: Dict[str, Any], tp: int) -> str:
        """Neutral title for a choice whose script gave no hint: name the place when all the cards share one."""
        places = set()
        for a in self.current_actions or []:
            if a.get("kind") in ("select", "card"):
                places.add(a.get("zone_label") or "")
        names = {"自分手札": "手札", "自分デッキ": "デッキ", "自分墓地": "墓地", "自分除外": "除外されている", "自分EXデッキ": "EXデッキ"}
        if len(places) == 1:
            p = next(iter(places))
            if p in names:
                return f"{names[p]}のカードを選んでください"
        return "カードを選んでください"

    def _record_step_and_advance(self, action_index: int, source: str = 'replay') -> None:
        tp = int(self.info["to_play"][0])
        viewer = self._viewer_perspective()
        raw_actions = list(self.snapshot.get("actions", []))
        raw_a = raw_actions[action_index]
        msg = str(self.snapshot.get("message", ""))
        chosen = self.current_actions[action_index]
        ev = self.current_eval
        snap_hash = compute_snapshot_hash(self.snapshot)

        # Advance RNN state for `tp` even if human acted, so AI memory stays consistent
        if self.pending_next_rstate is not None:
            self.rstates[tp] = self.pending_next_rstate

        full_row: Dict[str, Any] = {
            "step_index": len(self.action_history),
            "to_play": tp,
            "ctrl": self.ctrl[tp],
            "turn": ev["turn"],
            "phase_name": ev["phase_name"],
            "message": msg,
            "action_index": action_index,
            "act": chosen["act"],
            "spec": chosen["spec"],
            "zone_label": chosen.get("zone_label", ""),
            "place": chosen["place"],
            "code": chosen["code"],
            "raw_code": int(raw_a.get("code") or 0),
            "card_name": chosen["card_name"],
            "label": chosen["label"],
            "prob": chosen["prob"],
            "is_ai_top": chosen["is_ai_top"],
            "is_raw_argmax": chosen["is_raw_argmax"],
            "ai_top_label": ev["top_candidates"][0]["label"] if ev["top_candidates"] else "",
            "ai_top_prob": ev["top_candidates"][0]["prob"] if ev["top_candidates"] else 0.0,
            "model_id": ev["model_id"],
            "observer_seat": ev["observer_seat"],
            "eval_type": ev["eval_type"],
            "eval_valid": ev["eval_valid"],
            "value_p0": ev["value_p0"],
            "win_prob_p0": ev["win_prob_p0"],
            "shogi_score_p0": ev["shogi_score_p0"],
            "post_to_play": None,
            "post_win_prob_p0": None,
            "post_shogi_score_p0": None,
            "state_hash": snap_hash,
            # the select hint shown at this decision (stale-hint check in get_state, 2026-12-11)
            "hint_val": int(self.snapshot.get("select_hint", 0) or 0),
            "hint_player": int(self.snapshot.get("select_hint_player", -1)),
            "was_finish": bool(raw_a.get("finish", False)),
        }
        full_row["source"] = source
        full_row["public_view"] = self._build_public_history_row(full_row, raw_a, msg, tp, viewer)

        self.step_records.append(full_row)
        self.eval_timeline.append({
            "step_index": len(self.action_history),
            "to_play": tp,
            "observer_seat": ev["observer_seat"],
            "model_id": ev["model_id"],
            "eval_type": ev["eval_type"],
            "eval_valid": ev["eval_valid"],
            "turn": ev["turn"],
            "win_prob_p0": ev["win_prob_p0"],
            "shogi_score_p0": ev["shogi_score_p0"],
            "label": chosen["label"],
            "public_label": full_row["public_view"]["label"],
            "is_ai_top": chosen["is_ai_top"],
        })
        self.action_history.append(action_index)

        try:
            obs, reward, terminated, truncated, info = self.env.step(np.array([action_index], dtype=np.int32))
            is_term = bool(terminated[0]) or bool(truncated[0])
            self.info = info
            if is_term:
                # Native engine deletes pduel_ on termination; never call benchmark_snapshot() afterwards.
                term_snap = dict(self.snapshot or {})
                term_snap["done"] = True
                term_snap["actions"] = []
                term_snap["public_chain"] = []
                rw_term = int(info["raw_winner"][0]) if "raw_winner" in info else -1
                rwr_term = int(info["raw_win_reason"][0]) if "raw_win_reason" in info else 0
                if rwr_term == 1 and rw_term in (0, 1):
                    term_snap[f"lp{1 - rw_term}"] = 0
                self.snapshot = term_snap
            else:
                self.obs = clamp_obs(obs)
                self.snapshot = _native_mod.benchmark_snapshot()
                self._update_chain_log(len(self.action_history))
            full_row["events"] = self._pull_events(full_row["turn"])
            self._update_shown(full_row["events"])
        except Exception as exc:
            self.done = True
            self.status = "error"
            self.error_message = f"エンジン実行エラー: {exc}"
            self.end_info = {
                "winner": None,
                "end_reason": "engine_error",
                "termination_reason": -1,
                "raw_winner": -1,
                "label": self.error_message,
            }
            self.end_marker = {
                "step_index": len(self.action_history),
                "winner": None,
                "end_reason": "engine_error",
                "label": "異常終了",
            }
            self.current_eval = None
            self.current_actions = []
            self.pending_next_rstate = None
            self.state_version += 1
            self._sync_active_branch()
            return

        if is_term or bool(self.snapshot.get("done", False)):
            self.done = True
            self.status = "finished"
            if self.mode in ("match", "practice"):
                self.reveal_opponent = True  # the game is over: show everything (「相手公開」 can turn it off again)
            tr = int(info["termination_reason"][0]) if "termination_reason" in info else 0
            rw = int(info["raw_winner"][0]) if "raw_winner" in info else -1
            if tr == 2:
                end_reason = "timeout"
                result_label = "時間上限により終了"
                winner = None
            elif tr == 1 or bool(truncated[0]):
                end_reason = "step_limit"
                result_label = "判断数上限により終了"
                winner = None
            elif rw in (0, 1):
                end_reason = "normal_win"
                winner = rw
                result_label = f"プレイヤー{rw + 1} ({'先攻' if rw == 0 else '後攻'}) の勝利！"
            elif rw == 2:
                end_reason = "draw"
                winner = None
                result_label = "引き分け"
            else:
                end_reason = "engine_error"
                winner = None
                result_label = f"終了情報異常 (tr={tr}, rw={rw})"
                self.status = "error"

            self.end_info = {
                "winner": winner,
                "end_reason": end_reason,
                "termination_reason": tr,
                "raw_winner": rw,
                "label": result_label,
            }
            # Dedicated terminal marker (not added as a +/-4000 fake prediction point!)
            self.end_marker = {
                "step_index": len(self.action_history),
                "winner": winner,
                "end_reason": end_reason,
                "label": result_label,
            }
        self._analyze_current_state()
        if self.done and self.end_info is not None:
            w = self.end_info.get("winner")
            full_row["post_to_play"] = None
            full_row["post_win_prob_p0"] = 1.0 if w == 0 else (0.0 if w == 1 else None)
            full_row["post_shogi_score_p0"] = None
            full_row["public_view"]["post_win_prob_p0"] = full_row["post_win_prob_p0"]
            full_row["public_view"]["post_shogi_score_p0"] = None
        elif self.current_eval is not None:
            post_tp = self.current_eval["to_play"]
            full_row["post_to_play"] = post_tp
            full_row["post_win_prob_p0"] = self.current_eval["win_prob_p0"]
            full_row["post_shogi_score_p0"] = self.current_eval["shogi_score_p0"]
            if post_tp == viewer:
                full_row["public_view"]["post_win_prob_p0"] = self.current_eval["win_prob_p0"]
                full_row["public_view"]["post_shogi_score_p0"] = self.current_eval["shogi_score_p0"]
        self.state_version += 1

    def check_state_version(self, expected_version: Optional[int]):
        if expected_version is not None and int(expected_version) != self.state_version:
            raise StateVersionConflict(
                f"状態が更新されています (送信版: {expected_version}, 最新版: {self.state_version})"
            )

    def human_or_review_step(self, action_index: int, expected_version: Optional[int] = None, auto_pass: bool = False) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if self.done:
            raise PermissionError("対局はすでに終了しています。")
        tp = int(self.info["to_play"][0])
        if self.ctrl[tp] != "human" and self.mode != "review":
            raise PermissionError("現在はAIの手番です（人間が操作できる局面ではありません）。")
        n_legal = len(self.current_actions)
        if action_index < 0 or action_index >= n_legal:
            raise ValueError(f"不正な行動indexです: {action_index} (有効範囲: 0..{n_legal - 1})")

        self._handle_branch_before_step(action_index)
        self._record_step_and_advance(action_index, source="human" if self.mode in ("match", "practice") else "review")
        if auto_pass:  # 2026-12-05: the client's 「チェーン: OFF」 passed this empty-chain prompt by itself (undo_own skips these)
            self.step_records[-1]["auto_pass"] = True
        self._sync_active_branch()
        self._save_training_record()
        return self.get_state_unlocked()

    def _count_guarded_move(self) -> None:
        """Called right before the AI plays its recommended move."""
        if not self.current_eval["guard_overrode"]:
            return
        tp = int(self.info["to_play"][0])
        self.guard_replaced[tp] += 1
        self._guard_dirty = True
        if self._is_secret_mode() and tp != self._viewer_perspective():
            return  # do not leak hidden opponent hand/set info via server logs
        print(f"[self-negate-guard] session={self.session_id} step={len(self.action_history)} seat={tp} "
              f"replaced={self.guard_replaced[tp]}", flush=True)

    def _guard_status(self, viewer: Optional[int] = None) -> Dict[str, Any]:
        return self_negate.status(SELF_NEGATE_GUARD, self.guard_replaced, viewer)

    def _export_guard_status(self) -> Optional[Dict[str, Any]]:
        saved = getattr(self, "saved_guard_status", None)
        if saved is not None and not getattr(self, "_guard_dirty", False):
            return json.loads(json.dumps(saved))
        return self._guard_status() if SELF_NEGATE_GUARD is not None else None

    def ai_step(self, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if self.done:
            return self.get_state_unlocked()
        tp = int(self.info["to_play"][0])
        if self.mode == "match" and self.ctrl[tp] == "human":
            raise PermissionError("対戦モードでは人間の判断をAI代行できません（練習または検討へ切り替えてください）。")
        action_index = int(self.current_eval["recommended_index"])
        self._count_guarded_move()
        self._handle_branch_before_step(action_index)
        self._record_step_and_advance(action_index, source="ai_assist" if self.ctrl[tp] == "human" else "ai")
        self._sync_active_branch()
        self._save_training_record()
        return self.get_state_unlocked()

    def run_ai(
        self,
        max_steps: int = 20,
        max_seconds: float = 2.5,
        expected_version: Optional[int] = None,
    ) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        max_steps = max(1, min(int(max_steps), 80))
        max_seconds = max(0.1, min(float(max_seconds), 10.0))
        t0 = time.monotonic()
        steps = 0
        while not self.done and steps < max_steps and (time.monotonic() - t0) < max_seconds:
            tp = int(self.info["to_play"][0])
            if self.ctrl[tp] == "human":
                break
            action_index = int(self.current_eval["recommended_index"])
            self._count_guarded_move()
            self._handle_branch_before_step(action_index)
            self._record_step_and_advance(action_index, source="ai")
            steps += 1
        self._sync_active_branch()
        self._save_training_record()
        return self.get_state_unlocked()

    def _save_training_record(self) -> None:
        """Training record (user-approved 2026-11-19): every practice / match game with a human seat is written to
        duel_arena/training-games/ after each step, while the game is still in practice / match mode (no rewind, no
        disclosed opponent cards). Once the session switches to review the record is frozen. Never raises."""
        try:
            if self.mode not in ("match", "practice") or "human" not in self.ctrl.values():
                return
            if getattr(self, "_training_path", None) is None:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                self._training_path = TRAINING_DIR / f"{stamp}-{self.session_id}.json"
                self._training_env_hashes = get_environment_hashes()
            rec = {
                "schema": TRAINING_SCHEMA,
                "session_id": self.session_id,
                "created_at": self.created_at,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "mode": self.mode,
                "seed": self.seed,
                "custom_fixture": self.custom_fixture,
                "deck0": self.deck0,
                "deck1": self.deck1,
                "model0_id": self.model0_id,
                "model1_id": self.model1_id,
                "ctrl0": self.ctrl[0],
                "ctrl1": self.ctrl[1],
                "use_position_adapter": self.use_position_adapter,
                "environment_hashes": self._training_env_hashes,
                **({"self_negate_guard": guard_meta} if (guard_meta := self._export_guard_status()) is not None else {}),
                "finished": bool(self.done),
                "end_info": self.end_info,
                "undos": list(getattr(self, "_undos", [])),
                "steps": [
                    {k: r.get(k) for k in ("step_index", "to_play", "ctrl", "source", "turn", "phase_name", "message",
                                           "action_index", "act", "raw_code", "card_name", "label", "is_ai_top", "state_hash")}
                    for r in self.step_records
                ],
            }
            TRAINING_DIR.mkdir(parents=True, exist_ok=True)
            tmp = self._training_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
            os.replace(tmp, self._training_path)
        except Exception as exc:  # pragma: no cover - recording must never break play
            print(f"[training-record] save failed: {exc!r}", flush=True)

    def _handle_branch_before_step(self, action_index: int):
        """If we are rewound inside an existing branch and pick a different move, fork a new branch while preserving the original."""
        cur_branch = self.branches.get(self.active_branch_id)
        if cur_branch is None:
            return
        cur_len = len(self.action_history)
        saved_actions = cur_branch["action_history"]
        if cur_len < len(saved_actions):
            if saved_actions[cur_len] != action_index:
                self._branch_seq += 1
                new_id = f"branch-{self._branch_seq}"
                parent_id = self.active_branch_id
                self.active_branch_id = new_id
                self.branches[new_id] = {
                    "branch_id": new_id,
                    "label": f"分岐 #{self._branch_seq} (手数{cur_len}から)",
                    "parent_branch_id": parent_id,
                    "branch_step": cur_len,
                    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "action_history": list(self.action_history),
                    "step_records": list(self.step_records),
                    "eval_timeline": list(self.eval_timeline),
                    "end_info": None,
                    "end_marker": None,
                }
            # If they picked the exact same move as saved_actions[cur_len], keep advancing along the existing branch
            # without clobbering future moves beyond cur_len + 1? No, we shouldn't overwrite cur_branch["action_history"]
            # in _sync_active_branch if we haven't diverged! Let's handle that cleanly:
            # Actually if we only sync when cur_len >= len(saved_actions), saved future stays intact!

    def _sync_active_branch(self):
        cur = self.branches.get(self.active_branch_id)
        if cur is None:
            self.branches[self.active_branch_id] = {
                "branch_id": self.active_branch_id,
                "label": "本譜 (Main)",
                "parent_branch_id": self.parent_session_id,
                "branch_step": 0,
                "created_at": self.created_at,
                "action_history": list(self.action_history),
                "step_records": list(self.step_records),
                "eval_timeline": list(self.eval_timeline),
                "end_info": self.end_info,
                "end_marker": self.end_marker,
            }
            return
        # Only overwrite branch tail if we have reached/passed its saved length or are at the frontier
        if len(self.action_history) >= len(cur["action_history"]):
            cur["action_history"] = list(self.action_history)
            cur["step_records"] = list(self.step_records)
            cur["eval_timeline"] = list(self.eval_timeline)
            cur["end_info"] = self.end_info
            cur["end_marker"] = self.end_marker

    def undo_own(self, expected_version: Optional[int] = None) -> Dict[str, Any]:
        """Practice mode only (user request 2026-11-19, misclicks): go back to just before the human's last decision,
        removing it and every later step (the AI moves after it are recomputed when play resumes). The game stays in
        practice mode on the main line (no branch), so the training record stays valid; each undo is logged there."""
        self.check_state_version(expected_version)
        if self.mode != "practice":
            raise PermissionError("「一手戻す」は練習モードでのみ使えます（対戦モードでは戻せません）。")
        if self.done:  # 2026-12-03 review fix: would reopen the finished game and overwrite its saved record
            raise PermissionError("終局後は「1判断戻る」や判断履歴のクリックで振り返ってください（対局結果と記録はそのまま残ります）。")
        human_seats = {p for p, c in self.ctrl.items() if c == "human"}
        # 2026-12-05 (user: 「対戦中にまきもどせない」): prompts the client passed by itself (「チェーン: OFF」) are skipped, else
        # the undo landed on such a prompt, the client passed it again at once and the button seemed to do nothing.
        cut = max((i for i, r in enumerate(self.step_records) if r["to_play"] in human_seats and not r.get("auto_pass")), default=None)
        if cut is None:
            raise ValueError("戻せる自分の判断がありません。")
        keep = [(int(r["action_index"]), r.get("source", "replay"), bool(r.get("auto_pass"))) for r in self.step_records[:cut]]
        removed = [{"step_index": r["step_index"], "to_play": r["to_play"], "source": r.get("source"), "label": r.get("label")}
                   for r in self.step_records[cut:]]
        self._undos = list(getattr(self, "_undos", [])) + [{
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "back_to_step": cut, "removed": removed}]
        self._reset_from_scratch()
        for a_idx, src, auto in keep:
            if self.done:
                break
            self._record_step_and_advance(a_idx, source=src)
            if auto:
                self.step_records[-1]["auto_pass"] = True
        cur = self.branches.get(self.active_branch_id)
        if cur is not None:  # overwrite the line itself (a shorter history would otherwise look like a rewind -> fork)
            cur.update(action_history=list(self.action_history), step_records=list(self.step_records),
                       eval_timeline=list(self.eval_timeline), end_info=self.end_info, end_marker=self.end_marker)
        self.state_version += 1
        self._save_training_record()
        return self.get_state_unlocked()

    def deck_lists(self) -> Dict[str, Any]:
        """2026-12-03 (review: デッキレシピ／残りデッキ内容を確認する画面がない): the decks' card lists for the 「デッキ」
        view. The opponent's list only when their cards may be shown (spectate / review with 相手公開 / after the end)."""
        viewer = self._viewer_perspective()
        secret = self._is_secret_mode()
        out = {"viewer": viewer, "decks": []}
        for seat, deck_id in ((0, self.deck0), (1, self.deck1)):
            if secret and seat != viewer:
                continue
            entry = get_deck_entry(deck_id)
            sections = read_ydk_sections(entry["ydk"])
            # review 2 fix: remaining copies come from the engine itself (the deck and the EX deck as they are now), so
            # taken cards, face-up pendulums in the EX deck etc. no longer throw the numbers off
            snap = self.snapshot or {}
            deck_now = (snap.get("deck_codes") or [[], []])[seat]
            extra_now = [int(c["code"]) for c in snap.get("cards", [])
                         if int(c["location"]) == LOC_EXTRA and int(c.get("owner", c["controller"])) == seat]
            def listing(codes: List[int], now: List[int]) -> List[Dict[str, Any]]:
                counts: Dict[int, int] = {}
                for c in codes:
                    counts[c] = counts.get(c, 0) + 1
                return [dict(self._public_card_obj(c), count=n, left=sum(1 for x in now if int(x) == c)) for c, n in counts.items()]
            out["decks"].append({"seat": seat, "deck_id": deck_id, "deck_name": entry.get("name", deck_id),
                                 "main": listing(sections["main"], deck_now), "extra": listing(sections["extra"], extra_now),
                                 "main_total": len(sections["main"]), "extra_total": len(sections["extra"]),
                                 "main_left": len(deck_now), "extra_left": len(extra_now)})
        return out

    def surrender(self, expected_version: Optional[int] = None) -> Dict[str, Any]:
        """2026-12-03 (review 2: 降参ボタンがない): the human concedes a match / practice game. The game ends as a loss,
        the opponent's cards are shown and the training record is saved as finished (end_reason 'surrender')."""
        self.check_state_version(expected_version)
        if self.done:
            raise PermissionError("対局はすでに終了しています。")
        if self.mode not in ("match", "practice"):
            raise PermissionError("降参は対戦・練習モードでのみ使えます。")
        humans = [p for p, c in self.ctrl.items() if c == "human"]
        if len(humans) != 1:
            raise PermissionError("降参できるのは人間対AIの対局だけです。")
        loser = humans[0]
        winner = 1 - loser
        self.done = True
        self.status = "finished"
        self.reveal_opponent = True
        label = f"{'先攻' if loser == 0 else '後攻'}が降参しました（{'先攻' if winner == 0 else '後攻'}の勝利）"
        self.end_info = {"winner": winner, "end_reason": "surrender", "termination_reason": -2, "raw_winner": winner, "label": label}
        self.end_marker = {"step_index": len(self.action_history), "winner": winner, "end_reason": "surrender", "label": "降参"}
        self.current_actions = []
        self.pending_next_rstate = None
        self._sync_active_branch()
        cur = self.branches.get(self.active_branch_id)
        if cur is not None:
            cur["end_info"], cur["end_marker"] = self.end_info, self.end_marker
        self.state_version += 1
        self._save_training_record()
        return self.get_state_unlocked()

    def _restore_saved_end(self, saved_end: Optional[Dict[str, Any]], saved_marker: Optional[Dict[str, Any]], line_len: int) -> None:
        """Review 3 fix: an ending the engine cannot replay (降参) was lost when jumping to the last move of the line
        (or importing such a replay); re-apply it when we stand at the end of that line again."""
        if self.done or not saved_end or saved_end.get("end_reason") != "surrender":
            return
        if len(self.action_history) != line_len:
            return
        self.done = True
        self.status = "finished"
        self.end_info = dict(saved_end)
        self.end_marker = dict(saved_marker) if saved_marker else None
        self.current_actions = []
        self.pending_next_rstate = None

    def jump_to(self, target_step: int, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if not self.done and self.mode in ("match", "practice"):
            raise PermissionError("対戦・練習中の巻き戻しは「検討へ切替」を行った後で利用できます。")
        if self.mode != "review":
            self.mode = "review"
            self.show_hint = True
        cur_branch = self.branches.get(self.active_branch_id)
        full_actions = cur_branch["action_history"] if cur_branch is not None else self.action_history
        full_actions = list(full_actions)
        saved_end = (cur_branch or {}).get("end_info") or (self.end_info if self.done else None)
        saved_marker = (cur_branch or {}).get("end_marker") or (self.end_marker if self.done else None)
        target = max(0, min(int(target_step), len(full_actions)))
        cur = len(self.action_history)
        if cur <= target and not self.done and list(full_actions[:cur]) == list(self.action_history):
            # 2026-12-03 review fix: forward on the same line = just play the next recorded moves (was O(N) per step)
            for a_idx in full_actions[cur:target]:
                if self.done:
                    break
                self._record_step_and_advance(a_idx)
            self._restore_saved_end(saved_end, saved_marker, len(full_actions))
            self.state_version += 1
            return self.get_state_unlocked()
        actions_to_replay = list(full_actions[:target])
        self._reset_from_scratch()
        for a_idx in actions_to_replay:
            if self.done:
                break
            self._record_step_and_advance(a_idx)
        self._restore_saved_end(saved_end, saved_marker, len(full_actions))
        self.state_version += 1
        return self.get_state_unlocked()

    def switch_branch(self, branch_id: str, step_index: Optional[int] = None, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if not self.done and self.mode in ("match", "practice"):
            raise PermissionError("枝の切替は終局後または検討モードで利用できます。")
        if branch_id not in self.branches:
            raise ValueError(f"指定された枝が見つかりません: {branch_id}")
        if self.mode != "review":
            self.mode = "review"
            self.show_hint = True
        self.active_branch_id = branch_id
        full_actions = list(self.branches[branch_id]["action_history"])
        saved_end, saved_marker = self.branches[branch_id].get("end_info"), self.branches[branch_id].get("end_marker")
        target = len(full_actions) if step_index is None else max(0, min(int(step_index), len(full_actions)))
        self._reset_from_scratch()
        for a_idx in full_actions[:target]:
            if self.done:
                break
            self._record_step_and_advance(a_idx)
        self._restore_saved_end(saved_end, saved_marker, len(full_actions))
        self.state_version += 1
        return self.get_state_unlocked()

    def enter_review(self, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if self.mode == "spectate":
            self.mode = "review"
            self.show_hint = True
        elif self.mode in ("match", "practice"):
            self.mode = "review"
            self.show_hint = True
            if not self.done:
                self.disclosed_review = True
        self.state_version += 1
        return self.get_state_unlocked()

    def set_reveal(self, reveal: bool, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if not self.done and self.mode in ("match", "practice"):
            raise PermissionError("対戦・練習中は相手カードを公開できません（先に「検討へ切替」を実行してください）。")
        if self.mode == "spectate":
            self.reveal_opponent = True
        else:
            self.reveal_opponent = bool(reveal)
        if not self.done:
            self._analyze_current_state()
        self.state_version += 1
        return self.get_state_unlocked()

    def set_hint(self, show_hint: bool, expected_version: Optional[int] = None) -> Dict[str, Any]:
        self.check_state_version(expected_version)
        if self.mode == "match":
            raise PermissionError("対戦モードではヒントを表示できません（練習または検討モードをご利用ください）。")
        self.show_hint = bool(show_hint)
        self.state_version += 1
        return self.get_state_unlocked()

    def export_replay(self) -> Dict[str, Any]:
        if not self._can_expose_seed_and_export():
            raise PermissionError("対戦・練習中は終局までリプレイ保存・seed出力が禁止されています（終局後または検討切替後に保存できます）。")
        env_hashes = get_environment_hashes()
        _, m0_meta = resolve_model(self.model0_id)
        _, m1_meta = resolve_model(self.model1_id)
        d0 = get_deck_entry(self.deck0)
        d1 = get_deck_entry(self.deck1)
        cur_branch = self.branches[self.active_branch_id]
        actions_detail = [
            {
                "step_index": r["step_index"],
                "to_play": r["to_play"],
                "message": r["message"],
                "action_index": r["action_index"],
                "act": r["act"],
                "spec": r["spec"],
                "code": r.get("raw_code", r["code"]),
                "label": r["label"],
                "state_hash": r["state_hash"],
            }
            for r in cur_branch["step_records"]
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "branch_id": self.active_branch_id,
            "parent_session_id": self.parent_session_id,
            "branch_step": cur_branch["branch_step"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": self.mode,
            "disclosed_review": self.disclosed_review,
            "seed": self.seed,
            # 2026-12-07: dealt-hand fixture (閃刀姫 turn-1 search lines); None for normal duels
            # 2026-12-27: fixture_draw_count=1 enables normal Draw Phase draw (omitted/0 in older replays = no draw)
            "custom_fixture": self.custom_fixture,
            **({"fixture_draw_count": self.fixture_draw_count} if self.custom_fixture is not None else {}),
            "deck0": self.deck0,
            "deck1": self.deck1,
            "deck0_sha256": file_sha256(d0["ydk"]),
            "deck1_sha256": file_sha256(d1["ydk"]),
            "model0_id": self.model0_id,
            "model0_base_sha256": file_sha256(m0_meta["base"]),
            "model0_head_sha256": file_sha256(m0_meta["head"]),
            "model1_id": self.model1_id,
            "model1_base_sha256": file_sha256(m1_meta["base"]),
            "model1_head_sha256": file_sha256(m1_meta["head"]),
            "ctrl0": self.ctrl[0],
            "ctrl1": self.ctrl[1],
            "use_position_adapter": self.use_position_adapter,
            "eval_version": EVAL_VERSION,
            "eval_type": EVAL_TYPE_LABEL,
            "environment_hashes": env_hashes,
            **({"self_negate_guard": guard_meta} if (guard_meta := self._export_guard_status()) is not None else {}),
            "action_history": list(cur_branch["action_history"]),
            "actions": actions_detail,
            "end_info": cur_branch["end_info"],
        }

    def get_state_unlocked(self) -> Dict[str, Any]:
        snap = self.snapshot or {}
        viewer = self._viewer_perspective()
        tp = int(snap.get("to_play", 0))
        turn_player = int(snap.get("turn_player", 0))
        phase = int(snap.get("phase", 0))
        msg = str(snap.get("message", ""))
        secret_mode = self._is_secret_mode()

        g = np.asarray(self.obs["global_"])[0] if self.obs is not None else np.zeros((23,), dtype=np.uint8)
        deck_counts = {tp: int(g[8]), 1 - tp: int(g[15])}

        zones: Dict[int, Dict[str, Any]] = {
            0: {
                "hand": [],
                "mzone": [None] * 7,
                "szone": [None] * 8,
                "grave": [],
                "removed": [],
                "extra": [],
                "overlays": {},
                "deck_count": deck_counts.get(0, 0),
                "lp": int(snap.get("lp0", 8000)),
                "deck_name": self.deck0,
                "model_id": self.model0_id,
                "ctrl": self.ctrl[0],
            },
            1: {
                "hand": [],
                "mzone": [None] * 7,
                "szone": [None] * 8,
                "grave": [],
                "removed": [],
                "extra": [],
                "overlays": {},
                "deck_count": deck_counts.get(1, 0),
                "lp": int(snap.get("lp1", 8000)),
                "deck_name": self.deck1,
                "model_id": self.model1_id,
                "ctrl": self.ctrl[1],
            },
        }

        for raw_c in snap.get("cards", []):
            owner = int(raw_c["controller"])
            loc = int(raw_c["location"])
            seq = int(raw_c["sequence"])
            pos = int(raw_c["position"])
            visible = self._is_card_visible_to_viewer(raw_c, viewer)
            code = int(raw_c["code"]) if visible else 0
            meta = self.db.get(code) if code else None
            card_obj = {
                "code": code,
                "name": meta["name"] if meta else "裏向きカード",
                "frame": meta["frame"] if meta else "facedown",
                "type_label": meta["type_label"] if meta else "裏向き",
                "atk": meta["atk"] if meta else None,
                "def": meta["def"] if meta else None,
                "level": (int(raw_c.get("level") or (meta["level"] if meta else 0))) if visible else 0,
                "race": meta["race"] if meta else "",
                "attribute": meta["attribute"] if meta else "",
                "desc": meta["desc"] if meta else "",
                "controller": owner,
                "location": loc,
                "sequence": seq,
                "position": pos,
                "face_down": bool(pos & POS_FACEDOWN) or not visible,
                "defense_pos": (loc == LOC_MZONE) and bool(pos & 0xC),
                "visible": visible,
            }
            # 2026-12-03 (arena-cardstat native): current ATK/DEF, negation, counters, Xyz materials of public cards.
            face_up_field = visible and loc in (LOC_MZONE, LOC_SZONE) and not (pos & POS_FACEDOWN)
            if face_up_field and loc == LOC_MZONE and raw_c.get("attack") is not None:
                # review 2 fix: the original values come from the engine (a printed 「?」 is -2 in the DB and made every
                # such monster look buffed); trap monsters in the monster zone get their stats too.
                is_link = bool(meta and meta.get("frame") == "link")
                card_obj["atk"] = int(raw_c["attack"])
                card_obj["def"] = None if is_link else int(raw_c["defense"])
                card_obj["base_atk"] = int(raw_c.get("base_attack", raw_c["attack"]))
                card_obj["base_def"] = None if is_link else int(raw_c.get("base_defense", raw_c["defense"]))
                # printed 「?」 (e.g. ニビルの原始生命態トークン): the value comes from the effect that made it, not a buff
                card_obj["atk_by_effect"] = bool(meta and meta.get("atk") == -2)
                card_obj["def_by_effect"] = bool(meta and meta.get("def") == -2)
                if int(raw_c.get("rank") or 0):
                    card_obj["rank"] = int(raw_c["rank"])
                if int(raw_c.get("link") or 0):
                    card_obj["link_rating"] = int(raw_c["link"])
                # 2026-12-11 (announce-race native): current race / attribute, e.g. after リプロドクス changed them
                if int(raw_c.get("race") or 0):
                    card_obj["race"] = RACE_NAMES.get(int(raw_c["race"]), card_obj["race"])
                if int(raw_c.get("attribute") or 0):
                    card_obj["attribute"] = ATTR_NAMES.get(int(raw_c["attribute"]), card_obj["attribute"])
            if visible and "owner" in raw_c and int(raw_c["owner"]) != owner and not (meta and meta.get("frame") == "token"):
                # (tokens are "owned" by whoever made them, e.g. ニビル's token on your field: not a taken card)
                card_obj["owner_seat"] = int(raw_c["owner"])  # controlled by the other player (taken)
            if face_up_field and raw_c.get("equip_target"):
                tc, tl, ts = (int(x) for x in raw_c["equip_target"])
                tgt = self._raw_card_at(tc, tl, ts)
                tvis = bool(tgt) and self._is_card_visible_to_viewer(tgt, viewer)
                card_obj["equip_target"] = {"controller": tc, "location": tl, "sequence": ts,
                                            "name": self.db.name(int(tgt["code"])) if tvis else "裏向きカード"}
            if face_up_field:
                card_obj["disabled"] = bool(raw_c.get("disabled", False))
                names = getattr(self.db, "counter_names", {})
                card_obj["counters"] = [{"name": names.get(int(k), f"カウンター(0x{int(k):x})"), "count": int(v)}
                                        for k, v in (raw_c.get("counters") or {}).items() if int(v)]
            if loc == LOC_MZONE and raw_c.get("overlay"):
                card_obj["materials"] = [self._public_card_obj(int(x)) for x in raw_c["overlay"]]  # materials are public

            if loc & LOC_OVERLAY:
                key = f"{loc & ~LOC_OVERLAY}:{seq}"
                zones[owner]["overlays"].setdefault(key, []).append(card_obj)
            elif loc == LOC_HAND:
                zones[owner]["hand"].append(card_obj)
            elif loc == LOC_MZONE and 0 <= seq < 7:
                zones[owner]["mzone"][seq] = card_obj
            elif loc == LOC_SZONE and 0 <= seq < 8:
                zones[owner]["szone"][seq] = card_obj
            elif loc == LOC_GRAVE:
                zones[owner]["grave"].append(card_obj)
            elif loc == LOC_REMOVED:
                zones[owner]["removed"].append(card_obj)
            elif loc == LOC_EXTRA:
                zones[owner]["extra"].append(card_obj)

        for owner in (0, 1):
            for seq, card_obj in enumerate(zones[owner]["mzone"]):
                if card_obj is not None and not card_obj.get("materials"):
                    card_obj["materials"] = zones[owner]["overlays"].get(f"{LOC_MZONE}:{seq}", [])

        chain_items = []
        for idx, ch in enumerate(snap.get("public_chain", [])):
            ccode = int(ch.get("code", 0))
            cplayer = int(ch.get("player", 0))
            cdesc = int(ch.get("description", 0))
            src = ch.get("source")
            chain_items.append({
                "link": idx + 1,
                "code": ccode,
                "name": self.db.name(ccode),
                "player": cplayer,
                "effect_text": self.db.raw_effect_desc(cdesc, ccode),
                "source": self._public_card_ref(self._raw_card_at(*src), src, viewer) if src else None,
                "targets": [self._public_card_ref(self._raw_card_at(*t), t, viewer) for t in ch.get("targets", [])],
            })
            ent = self._chain_entries[idx] if idx < len(getattr(self, "_chain_entries", [])) else None
            if ent is not None and ent["code"] == ccode:
                if ent["source"]:
                    chain_items[-1]["source"] = self._public_card_ref(ent["source_card"], ent["source"], viewer)
                chain_items[-1]["targets"] = [self._public_card_ref(t["card"], t["place"], viewer) for t in ent["targets"]]
        hint_val = int(snap.get("select_hint", 0) or 0)
        select_hint_text = ""
        if (int(snap.get("select_hint_player", -1)) == tp and not (secret_mode and tp != viewer)
                and msg in ("select_card", "select_tribute", "select_unselect_card", "select_sum", "select_counter")):
            select_hint_text = self.db.system_strings.get(hint_val, "") if 0 < hint_val < 2000 and hint_val != 574 else ""
            if select_hint_text and self._select_hint_is_stale(snap, hint_val, tp):
                select_hint_text = self._fallback_select_hint(snap, tp)

        # Actions & Evaluation with strict secret & mode gating
        can_show_hint = self.show_hint and (self.mode != "match")
        if secret_mode and tp != viewer:
            # Opponent AI is deciding: withhold opponent's actions & internal evaluation completely!
            out_actions = []
            if can_show_hint and self.last_human_eval is not None:
                out_eval = dict(
                    self.last_human_eval,
                    is_stale=True,
                    stale_reason="相手AI思考中は非公開情報保護のため最終自分視点評価を表示中",
                    top_candidates=[],
                )
            else:
                out_eval = {
                    "available": False,
                    "eval_type": EVAL_TYPE_LABEL,
                    "eval_version": EVAL_VERSION,
                    "status": "hidden_opponent_turn" if can_show_hint else "hint_off",
                    "stale_reason": "相手の非公開情報を保護するため、自分の判断点まで評価は非表示です",
                    "top_candidates": [],
                }
        else:
            out_actions = []
            for a in self.current_actions:
                ac = dict(a)
                if not can_show_hint:
                    ac["prob"] = None
                    ac["logit"] = None
                    ac["is_ai_top"] = False
                    ac["is_raw_argmax"] = False
                out_actions.append(ac)
            if not can_show_hint or self.done or self.current_eval is None:
                out_eval = None if self.done else {
                    "available": False,
                    "eval_type": EVAL_TYPE_LABEL,
                    "eval_version": EVAL_VERSION,
                    "status": "hint_off",
                    "stale_reason": "ヒント表示OFF（対戦モードまたはヒント非表示設定）",
                    "top_candidates": [],
                }
            else:
                out_eval = self.current_eval

        # Timeline & History gating
        if not can_show_hint and not self.done:
            out_timeline = []
        elif secret_mode:
            out_timeline = [
                {
                    "step_index": p["step_index"],
                    "to_play": p["to_play"],
                    "observer_seat": p["observer_seat"],
                    "model_id": p["model_id"],
                    "eval_type": p["eval_type"],
                    "turn": p["turn"],
                    "win_prob_p0": p["win_prob_p0"],
                    "shogi_score_p0": p["shogi_score_p0"],
                    "label": p["public_label"],
                    "is_ai_top": p["is_ai_top"],
                }
                for p in self.eval_timeline
                if p["to_play"] == viewer
            ]
        else:
            out_timeline = self.eval_timeline

        future_timeline = []
        fb = self.branches.get(self.active_branch_id)
        if fb is not None and (can_show_hint or self.done) and len(fb.get("eval_timeline") or []) > len(self.eval_timeline):
            for p in fb["eval_timeline"][len(self.eval_timeline):]:
                if secret_mode and p["to_play"] != viewer:
                    continue
                future_timeline.append({k: p.get(k) for k in ("step_index", "to_play", "turn", "win_prob_p0", "shogi_score_p0")}
                                       | {"label": p.get("public_label") if secret_mode else p.get("label", p.get("public_label"))})

        events_by_step, recent_events = self._events_for_viewer(viewer, secret_mode)
        def history_row(r: Dict[str, Any]) -> Dict[str, Any]:
            if secret_mode:
                row = dict(r["public_view"])
                if not can_show_hint:
                    row["win_prob_p0"] = None
                    row["shogi_score_p0"] = None
                    row["post_win_prob_p0"] = None
                    row["post_shogi_score_p0"] = None
                    row["is_ai_top"] = False
                return row
            return {
                "step_index": r["step_index"],
                "to_play": r["to_play"],
                "ctrl": r["ctrl"],
                "turn": r["turn"],
                "phase_name": r["phase_name"],
                "act": r["act"],
                "zone_label": r.get("zone_label", ""),
                "label": r["label"],
                "card_name": r["card_name"],
                "code": r["code"],
                "is_ai_top": r["is_ai_top"] if can_show_hint else False,
                "win_prob_p0": r["win_prob_p0"] if (can_show_hint or self.done) else None,
                "shogi_score_p0": r["shogi_score_p0"] if (can_show_hint or self.done) else None,
                "post_win_prob_p0": r.get("post_win_prob_p0") if (can_show_hint or self.done) else None,
                "post_shogi_score_p0": r.get("post_shogi_score_p0") if (can_show_hint or self.done) else None,
                "secret_masked": False,
            }

        out_history = [history_row(r) for r in self.step_records[-2000:]]
        # 2026-12-03 review fix: after rewinding (review), the rest of the recorded line used to vanish from the
        # history list; it is sent as "future" rows (shown dimmed, click = jump there).
        future_history = []
        fut_branch = self.branches.get(self.active_branch_id)
        if fut_branch is not None and len(fut_branch.get("step_records") or []) > len(self.step_records):
            for r in fut_branch["step_records"][len(self.step_records):][:2000]:
                future_history.append(dict(history_row(r), future=True,
                                           events=self._format_events(r.get("events") or [], viewer, secret_mode)))

        initial_win_prob_p0 = None
        if self.initial_eval is not None and (can_show_hint or self.done):
            if not secret_mode or self.initial_eval["to_play"] == viewer:
                initial_win_prob_p0 = self.initial_eval["win_prob_p0"]

        cur_branch = self.branches.get(self.active_branch_id)
        total_branch_steps = len(cur_branch["action_history"]) if cur_branch else len(self.action_history)
        branch_list = [
            {
                "branch_id": b["branch_id"],
                "label": b["label"],
                "parent_branch_id": b["parent_branch_id"],
                "branch_step": b["branch_step"],
                "total_steps": len(b["action_history"]),
                "active": b["branch_id"] == self.active_branch_id,
            }
            for b in self.branches.values()
        ]

        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "state_version": self.state_version,
            "mode": self.mode,
            "custom_hands": self.custom_fixture is not None,
            "fixture_draw_count": self.fixture_draw_count,
            "disclosed_review": self.disclosed_review,
            "status": self.status,
            "error_message": self.error_message,
            "seed": self.seed if self._can_expose_seed_and_export() else None,
            "can_export": self._can_expose_seed_and_export(),
            "can_jump": self.done or self.mode in ("review", "spectate"),
            "can_toggle_reveal": self.done or self.mode == "review",
            "can_toggle_hint": self.mode != "match",
            "can_ai_assist": self.mode != "match",
            "show_hint": can_show_hint,
            "done": self.done,
            "end_info": self.end_info,
            "end_marker": self.end_marker,
            "viewer": viewer,
            "to_play": tp,
            "to_play_ctrl": self.ctrl[tp],
            "turn_player": turn_player,
            "turn_count": int(snap.get("turn_count", 0)),
            "phase": phase,
            "phase_name": PHASE_NAMES.get(phase, f"Phase({phase})"),
            "message": msg if not (secret_mode and tp != viewer) else "ai_thinking",
            "message_title": (
                "相手AIが選択中..." if (secret_mode and tp != viewer) else MSG_TITLES.get(msg, msg)
            ),
            "reveal_opponent": self.reveal_opponent,
            "use_position_adapter": self.use_position_adapter,
            "self_negate_guard": self._guard_status(viewer if secret_mode else None),
            "step_count": len(self.action_history),
            "branch_total_steps": total_branch_steps,
            "active_branch_id": self.active_branch_id,
            "branches": branch_list,
            "players": {
                "0": zones[0],
                "1": zones[1],
            },
            "chain": chain_items,
            "chain_log": self._chain_log_public(viewer),
            "select_hint": select_hint_text,
            "select_hint_is_target": hint_val == 551 and bool(select_hint_text),
            "chain_timing": self._chain_timing_info(snap, viewer) if not (secret_mode and tp != viewer) else {"label": "", "phase_window": False},
            "actions": out_actions,
            "eval": out_eval,
            "initial_win_prob_p0": initial_win_prob_p0,
            "eval_timeline": out_timeline,
            "history": [dict(h, events=events_by_step.get(h["step_index"], [])) for h in out_history],
            "future_history": future_history,
            "future_timeline": future_timeline,
            "future_end_marker": (fb or {}).get("end_marker") if (fb is not None and not self.done) else None,
            # the attack being declared / resolved: attacker and target places (public)
            "battle": ({"attacker": dict(zip(("controller", "location", "sequence"), snap["battle"][0])),
                        "target": dict(zip(("controller", "location", "sequence"), snap["battle"][1])) if snap["battle"][1] else None}
                       if snap.get("battle") else None),
            # [selected so far, min, max] while picking several cards one at a time (materials, tributes, costs)
            "multi_select": list(snap.get("multi_select")) if snap.get("multi_select") is not None else None,
            "recent_events": recent_events,
            "reveal_popup": self._reveal_popup(events_by_step, viewer),
            "total_history": len(self.step_records),
        }


class StateVersionConflict(RuntimeError):
    pass


def _model_hash_ok(path: str, saved: str) -> bool:
    """Saved hash == the current file, or the current file is the card-expansion conversion of the saved one."""
    cur = file_sha256(path)
    return cur == saved or saved in model_hash_equivalents().get(cur, set())


def _fixture_or_none(fx: Any) -> Optional[List[List[int]]]:
    """2026-12-07: replays may carry a dealt-hand fixture (rows [code, controller, owner, location, sequence, position])."""
    if fx is None:
        return None
    if not isinstance(fx, list) or len(fx) > 400 or not all(isinstance(r, list) and len(r) == 6 for r in fx):
        raise ValueError("リプレイの custom_fixture の形式が不正です。")
    return [[int(v) for v in r] for r in fx]


OPENING_HAND_MAX = 5


def build_opening_fixture(deck0: str, hand0: List[int], deck1: str, hand1: List[int], seed: int) -> List[List[int]]:
    """2026-12-27 (user: 動画のシミュレーターの初手指定を参考に): both decks with chosen opening hands, for 検討 / 観戦.
    A side without a chosen card gets 5 random ones; 1-4 chosen cards are dealt as they are (no refill). The rest of the
    deck is shuffled here with the game's seed because the engine does not shuffle a fixture.
    Normal Draw Phase draw is controlled per session by fixture_draw_count (1 for new games, 0 for legacy replays)."""
    rng = random.Random(int(seed))
    rows: List[List[int]] = []
    for player, deck_id, hand in ((0, deck0, hand0), (1, deck1, hand1)):
        side = "先攻" if player == 0 else "後攻"
        sections = read_ydk_sections(get_deck_entry(deck_id)["ydk"])
        rest = list(sections["main"])
        if len(hand) > OPENING_HAND_MAX:
            raise ValueError(f"{side}の初手は{OPENING_HAND_MAX}枚までです。")
        for code in hand:
            if code not in rest:
                raise ValueError(f"{side}の初手に、デッキにないカードか枚数を超えたカードがあります（{code}）。")
            rest.remove(code)
        rng.shuffle(rest)
        if not hand:
            hand, rest = rest[:OPENING_HAND_MAX], rest[OPENING_HAND_MAX:]
        rows += [[code, player, player, LOC_HAND, i, 8] for i, code in enumerate(hand)]
        rows += [[code, player, player, LOC_DECK, i, 8] for i, code in enumerate(rest)]
        rows += [[code, player, player, LOC_EXTRA, i, 8] for i, code in enumerate(sections["extra"])]
    return rows


def verify_and_import_replay(
    data: Dict[str, Any],
    card_db: CardDatabase,
    model_pool: ModelPool,
) -> DuelSession:
    """Validate replay hashes/schema and step-by-step determinism BEFORE replacing active session."""
    if not isinstance(data, dict):
        raise ValueError("リプレイJSONの形式が不正です。")
    ver = int(data.get("schema_version", 0))
    if ver != SCHEMA_VERSION:
        raise ValueError(f"非対応のリプレイschema版です: {ver} (対応版: {SCHEMA_VERSION})")

    for req_key in ("seed", "deck0", "deck1", "model0_id", "model1_id", "ctrl0", "ctrl1"):
        if req_key not in data:
            raise ValueError(f"必須項目が不足しています: {req_key}")

    mode = str(data.get("mode", "review"))
    if mode in ("match", "practice"):
        mode = "review"
    ctrl0 = str(data["ctrl0"])
    ctrl1 = str(data["ctrl1"])
    deck0 = str(data["deck0"])
    deck1 = str(data["deck1"])
    model0_id = str(data["model0_id"])
    model1_id = str(data["model1_id"])

    validate_match_config(mode, ctrl0, deck0, model0_id, ctrl1, deck1, model1_id)

    # Verify dependency hashes
    cur_env = get_environment_hashes()
    saved_env = data.get("environment_hashes", {})
    for k, expected in saved_env.items():
        if cur_env.get(k) != expected and not (k == "native_so_sha256" and expected in NATIVE_SO_EQUIVALENT) \
                and expected not in ENV_HASH_EQUIVALENT.get(k, ()):
            raise ValueError(f"環境ハッシュ不一致 ({k}): 保存時と現在のエンジン/DBが異なります。")

    d0 = get_deck_entry(deck0)
    d1 = get_deck_entry(deck1)
    if data.get("deck0_sha256") and file_sha256(d0["ydk"]) != data["deck0_sha256"]:
        raise ValueError(f"先攻デッキ({deck0})のハッシュが一致しません。")
    if data.get("deck1_sha256") and file_sha256(d1["ydk"]) != data["deck1_sha256"]:
        raise ValueError(f"後攻デッキ({deck1})のハッシュが一致しません。")

    _, m0_meta = resolve_model(model0_id)
    _, m1_meta = resolve_model(model1_id)
    if data.get("model0_base_sha256") and not _model_hash_ok(m0_meta["base"], data["model0_base_sha256"]):
        raise ValueError(f"先攻モデル({model0_id})の重みハッシュが一致しません。")
    if data.get("model0_head_sha256") and not _model_hash_ok(m0_meta["head"], data["model0_head_sha256"]):
        raise ValueError(f"先攻モデル({model0_id})のheadハッシュが一致しません。")
    if data.get("model1_base_sha256") and not _model_hash_ok(m1_meta["base"], data["model1_base_sha256"]):
        raise ValueError(f"後攻モデル({model1_id})の重みハッシュが一致しません。")
    if data.get("model1_head_sha256") and not _model_hash_ok(m1_meta["head"], data["model1_head_sha256"]):
        raise ValueError(f"後攻モデル({model1_id})のheadハッシュが一致しません。")

    sess = DuelSession(
        card_db=card_db,
        model_pool=model_pool,
        deck0=deck0,
        deck1=deck1,
        model0_id=model0_id,
        model1_id=model1_id,
        ctrl0=ctrl0,
        ctrl1=ctrl1,
        mode="review",
        seed=int(data["seed"]),
        use_position_adapter=bool(data.get("use_position_adapter", True)),
        reveal_opponent=True,
        show_hint=True,
        parent_session_id=data.get("session_id"),
        branch_step=data.get("branch_step"),
        custom_fixture=_fixture_or_none(data.get("custom_fixture")),
        fixture_draw_count=int(data.get("fixture_draw_count", 0)),
    )
    sess.disclosed_review = bool(data.get("disclosed_review", True))

    try:
        detailed_actions = data.get("actions")
        if detailed_actions:
            for i, step_spec in enumerate(detailed_actions):
                if sess.done:
                    raise ValueError(f"相違位置: 手数 {i} で予定より早く終局しました。")
                tp = int(sess.info["to_play"][0])
                msg = str(sess.snapshot.get("message", ""))
                if tp != int(step_spec["to_play"]) or msg != str(step_spec["message"]):
                    raise ValueError(
                        f"相違位置: 手数 {i} の手番/要求メッセージ不一致 "
                        f"(保存: tp={step_spec['to_play']} {step_spec['message']}, 実測: tp={tp} {msg})"
                    )
                cur_hash = compute_snapshot_hash(sess.snapshot)
                if step_spec.get("state_hash") and cur_hash != step_spec["state_hash"]:
                    raise ValueError(f"相違位置: 手数 {i} の局面ハッシュが一致しません。")
                a_idx = int(step_spec["action_index"])
                if a_idx < 0 or a_idx >= len(sess.current_actions):
                    raise ValueError(f"相違位置: 手数 {i} の行動index {a_idx} が合法手範囲外です。")
                chosen = sess.current_actions[a_idx]
                if chosen["act"] != step_spec["act"] or chosen["spec"] != step_spec["spec"] or int(chosen["code"]) != int(step_spec["code"]):
                    raise ValueError(
                        f"相違位置: 手数 {i} の合法手意味が一致しません "
                        f"(保存: {step_spec['act']}/{step_spec['spec']}/{step_spec['code']}, "
                        f"実測: {chosen['act']}/{chosen['spec']}/{chosen['code']})"
                    )
                sess._record_step_and_advance(a_idx)
        else:
            for a_idx in data.get("action_history", []):
                if sess.done:
                    break
                sess._record_step_and_advance(int(a_idx))
        n_line = len(data.get("actions") or data.get("action_history") or [])
        end = data.get("end_info")
        sess._restore_saved_end(end, {"step_index": n_line, "winner": (end or {}).get("winner"), "end_reason": "surrender",
                                      "label": "降参"} if end else None, n_line)
        saved_guard = data.get("self_negate_guard")
        if isinstance(saved_guard, dict):
            sess.saved_guard_status = json.loads(json.dumps(saved_guard))
            rep = saved_guard.get("replaced")
            if isinstance(rep, dict):
                sess.guard_replaced = {
                    p: rep[str(p)] if type(rep.get(str(p))) is int and rep[str(p)] >= 0 else 0
                    for p in (0, 1)
                }
        sess._sync_active_branch()
        return sess
    except Exception:
        sess.close()
        raise
