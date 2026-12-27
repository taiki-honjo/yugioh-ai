"""Engine-only entry for scripts/rl_env_worker.py (2026-12-13, docs/claude-training-efficiency-proposals-2026-12-13.md A-3;
user: 「自分はよくわからないので確かめてみて」). Opt-in: the worker uses it when RL_WORKER_LIGHT=1 (elf_train sets that for
config speedup.light_workers).

The worker only plays the engine: it needs article_witness (ygoenv + native + EnvPreprocess), META_RUN and live_duels.
artmage_entry also imports the model code (opponent_article_bc_common: JAX, Flax, the agent), and article_witness imports
EnvPreprocess through ygoai.rl.utils, which imports torch. Neither runs in a worker, but each of the 32 workers pays their
import memory. Here:
  - the pins are checked exactly as artmage_entry does (artmage_pins.verify_pins: every pinned file incl. the model code);
  - ygoai.rl.utils is answered by a stand-in module whose only name is EnvPreprocess, taken from ygoai.rl.env (the
    module where ygoai.rl.utils itself imports it from: the same class object);
  - after the import, the same asserts as artmage_entry: witness file, engine deck run, runtime, loaded native path and
    SHA256, vocabulary;
  - JAX / Flax / torch must not have been imported.
"""
import importlib
import sys
import types
from pathlib import Path

REPO = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
AREA = REPO / 'experiments/artmage-autonomous-university-gpu-20261112'
sys.path.insert(0, str(AREA / 'code'))

from artmage_pins import META_RUN, MODEL_CODE, NATIVE, PINS, RUNTIME, sha, verify_pins  # noqa: E402

PIN_HASHES = verify_pins()
sys.path.insert(0, str(MODEL_CODE))


class _Utils(types.ModuleType):
    """Stand-in for ygoai.rl.utils: EnvPreprocess only (imported on first use, after article_witness set sys.path)."""

    def __getattr__(self, name):
        if name != 'EnvPreprocess':
            raise AttributeError(f'rl_env_light stand-in for ygoai.rl.utils has no {name!r}')
        return importlib.import_module('ygoai.rl.env').EnvPreprocess


sys.modules['ygoai.rl.utils'] = _Utils('ygoai.rl.utils')
import article_witness as v  # noqa: E402
np = v.np

assert Path(v.__file__).resolve() == (MODEL_CODE / 'article_witness.py').resolve(), v.__file__
assert Path(v.run).resolve() == META_RUN.resolve(), ('engine deck run differs', v.run)
assert Path(v.R).resolve() == RUNTIME.resolve(), ('runtime differs', v.R)
LOADED_NATIVE = Path(v.native.__file__).resolve()
assert LOADED_NATIVE == NATIVE.resolve(), ('loaded native differs from the pinned private native', LOADED_NATIVE)
LOADED_NATIVE_SHA256 = sha(LOADED_NATIVE)
assert LOADED_NATIVE_SHA256 == PINS['native'][1], ('loaded native hash differs', LOADED_NATIVE_SHA256)
_IDS = {i + 1: int(line.split()[0]) for i, line in enumerate(PINS['vocabulary'][0].read_text().splitlines()) if line.strip()}
assert _IDS == v.ID_CODES, 'Loaded native vocabulary differs from the pinned vocabulary'
assert v.EnvPreprocess is importlib.import_module('ygoai.rl.env').EnvPreprocess
HEAVY = sorted(m for m in ('jax', 'flax', 'torch') if m in sys.modules)
assert not HEAVY, ('light engine entry imported', HEAVY)


def live_duels():
    return int(v.native.get_env_resource_stats()['live_duels'])
