"""Isolated Artmage entry for the autonomous university run (explicit pinned paths and hashes; never reads or writes
the common registry). Based on experiments/artmage-rl-training-20261112/code/artmage_entry.py; differences:
  - pins from ./artmage_pins.py (private runtime and native, compat model code);
  - after import, the native module actually loaded must be the pinned private native (path and SHA256);
  - create_policy has no default pair: base, head and their expected hashes are required;
  - close(env) is replaced by release(box): close, drop the last reference held by the caller, GC, then check that no
    duel is alive (the old order checked live_duels while the caller still held the env).
Importing this module initialises the local engine (no server access).
"""
import gc
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from artmage_pins import (P, W, MODEL_CODE, ADAPTER_DIR, RUNTIME, META_RUN, NATIVE, DECK_KEY, PINS,  # noqa: E402,F401
                          sha, verify_pins)

PIN_HASHES = verify_pins()
sys.path.insert(0, str(MODEL_CODE))
from opponent_article_bc_common import Policy, v, np  # noqa: E402

assert Path(v.__file__).resolve() == (MODEL_CODE / 'article_witness.py').resolve(), v.__file__
assert Path(v.run).resolve() == META_RUN.resolve(), ('engine deck run differs', v.run)
assert Path(v.R).resolve() == RUNTIME.resolve(), ('runtime differs', v.R)
LOADED_NATIVE = Path(v.native.__file__).resolve()
assert LOADED_NATIVE == NATIVE.resolve(), ('loaded native differs from the pinned private native', LOADED_NATIVE)
LOADED_NATIVE_SHA256 = sha(LOADED_NATIVE)
assert LOADED_NATIVE_SHA256 == PINS['native'][1], ('loaded native hash differs', LOADED_NATIVE_SHA256)
_IDS = {i + 1: int(line.split()[0]) for i, line in enumerate(PINS['vocabulary'][0].read_text().splitlines())}
assert _IDS == v.ID_CODES, 'Loaded native vocabulary differs from the pinned vocabulary'


def loaded():
    """What this process actually loaded (recorded at every job start)."""
    import jax
    return dict(native=str(LOADED_NATIVE), native_sha256=LOADED_NATIVE_SHA256, runtime=str(RUNTIME), pins=PIN_HASHES,
                vocabulary_size=len(_IDS), deck=DECK_KEY, jax_devices=[str(d) for d in jax.devices()], jax_version=jax.__version__)


def _adapter():
    spec = importlib.util.spec_from_file_location('artmage_isolated_battle_position', PINS['adapter'][0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_policy(base, head, expected, positions=True):
    """Policy for an explicit base + chain-head pair; expected = (base_sha256, head_sha256)."""
    base, head = Path(base), Path(head)
    got = (sha(base), sha(head))
    if got != tuple(expected):
        raise RuntimeError(f'Model hash mismatch: {got} != {tuple(expected)}')
    policy = Policy(str(base), str(head))
    if positions:
        policy = _adapter().PositionPolicy(policy, _IDS)
    policy.deck_name = DECK_KEY
    policy.policy_metadata = dict(base=str(base), base_sha256=got[0], head=str(head), head_sha256=got[1],
                                  positions_enabled=positions, registry_read=False)
    return policy


def create_teacher(teacher):
    """Wrap a legal teacher with the same position adapter (positions decided from public information only)."""
    module = _adapter()
    return module.PositionTeacher(teacher, module.load_card_data())


def env_for(case, rows=None):
    """Fresh single env from a fixed-hand fixture (both players get case['hand']); returns env, obs, info."""
    v.native.set_benchmark_fixture(rows if rows is not None else v.fixture(case, DECK_KEY, case['seed']))
    env = v.ygoenv.make('YGOPro-v1', env_type='gymnasium', num_envs=1, num_threads=1, seed=case['seed'], deck1=DECK_KEY,
                        deck2=DECK_KEY, player=-1, play_mode='self', max_options=128, n_history_actions=32, oppo_info=False,
                        async_reset=False, max_steps=2048, max_episode_steps=2048, timeout=10)
    env.num_envs = 1
    env = v.EnvPreprocess(env, skip_mask=True)
    return (env, *env.reset())


def natural_env(seed, max_decisions, native_timeout):
    """Natural duel: benchmark fixture reset to empty = normal dealing and draws; per-game caps."""
    v.native.set_benchmark_fixture([])
    env = v.ygoenv.make('YGOPro-v1', env_type='gymnasium', num_envs=1, num_threads=1, seed=seed, deck1=DECK_KEY, deck2=DECK_KEY,
                        player=-1, play_mode='self', max_options=128, n_history_actions=32, oppo_info=False, async_reset=False,
                        max_steps=max_decisions, max_episode_steps=max_decisions, timeout=native_timeout, greedy_reward=False)
    env.num_envs = 1
    env = v.EnvPreprocess(env, skip_mask=True)
    return (env, *env.reset())


def live_duels():
    return int(v.native.get_env_resource_stats()['live_duels'])


def release(box):
    """box: dict holding the only remaining reference under key 'env'. Close, drop it, GC, then require 0 live duels."""
    env = box.pop('env', None)
    if env is not None:
        env.close()
    del env
    gc.collect()
    n = live_duels()
    if n != 0:
        raise RuntimeError(f'{n} duel(s) still alive after close + release + GC')


def close(env):
    """Compatibility for the frozen hb_runs helpers (they call E.close(env) and drop their own reference afterwards);
    callers check live_duels after their frame has released the env."""
    env.close()
