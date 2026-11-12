"""Pinned paths and hashes for the autonomous university GPU run (rocm/jax container; no engine import).

Differences from experiments/artmage-rl-training-20261112/code/artmage_pins.py:
  - the engine is this run's private runtime (ARTMAGE_PRIVATE_RUNTIME, patched draw / end info; native hash from
    ARTMAGE_NATIVE_SHA256, registered in config/artmage-continuous.json);
  - the model code is the copy in ./compat (article_witness reads the private runtime; opponent_article_bc_common is
    byte-identical to the original);
  - old research assets are read through the read-only compatibility mount of the repository at ARTMAGE_COMPAT_ROOT
    (default /home/hatk8/projects/yugioh-ai), so their recorded absolute paths and hashes stay valid;
  - no default model pair: every policy needs an explicit base/head and their hashes.
"""
import hashlib
import os
from pathlib import Path
import sysconfig

P = Path(os.environ.get('ARTMAGE_COMPAT_ROOT', '/home/hatk8/projects/yugioh-ai'))
CODE = Path(__file__).resolve().parent
W = P / 'experiments/artmage-parallel-20261110'
MODEL_CODE = CODE / 'compat'
ADAPTER_DIR = P / 'evaluation/all-deck-position-20261109/code'
RUNTIME = Path(os.environ['ARTMAGE_PRIVATE_RUNTIME'])
META_RUN = P / 'experiments/meta-opponents-20261107/run-20261107-224631'
NATIVE = RUNTIME / ('agent/ygoenv/ygoenv/ygopro/ygopro_ygoenv' + sysconfig.get_config_var('EXT_SUFFIX'))  # GPU run: CPython 3.12
DECK_KEY = 'Artmage'

PINS = {
    'deck_copy': (W / 'decks/Artmage.ydk', 'a93c4d30d0945f58f741f1e135fdcbc0b0c438aff575cf6d0d02ce9a82c381d6'),
    'engine_deck': (META_RUN / 'decks/Artmage.ydk', 'a93c4d30d0945f58f741f1e135fdcbc0b0c438aff575cf6d0d02ce9a82c381d6'),
    'vocabulary': (META_RUN / 'code_list.txt', 'aeb5be89d4a5591ccc5cce6af96def74ef47463a55265f75c11b92029e772e7b'),
    'meta_manifest': (META_RUN / 'manifest.json', 'ace4f6b8408011a55e9b61d3c4917580942d86960bb3f087afe75ce2774c824a'),
    'meta_latest_run': (P / 'experiments/meta-opponents-20261107/latest-run.txt', '32770bc4534c729e66f7addbc76770b78798ee4e618b40fd9baa45e83392e544'),
    'article_latest_run': (P / 'experiments/opponent-article-training-20261108/latest-run.txt', '39db5d660d4bde37dbd9b6fc0c662781da48b71b0e6c50d8357a7a42f73b0159'),
    'model_code': (MODEL_CODE / 'opponent_article_bc_common.py', 'f4c3903e3a4841b97f6ffb8840bb4cfa5513b5abfead9ff41fa7c785ceba6cce'),
    'witness_code': (MODEL_CODE / 'article_witness.py', '3eeacfc33d01eeb2a6e32f57920b016f83abe4123f378140d8b65605307457ac'),
    'adapter': (ADAPTER_DIR / 'battle_position.py', '4fe74c83a460ee3565c3ff276ce2d080b233a6152439ec92147ba90d60d46f90'),
    'adapter_cards': (ADAPTER_DIR / 'position_cards.json', '1baa04349bb31833ff01b05cb365ee0f9416de827ac4fbf52b835011a35f1fde'),
    'native': (NATIVE, os.environ['ARTMAGE_NATIVE_SHA256']),
    'cards_cdb_ja': (RUNTIME / 'agent/assets/locale/ja/cards.cdb', os.environ['ARTMAGE_CARDS_CDB_SHA256']),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pins():
    """Hash every pinned file; raise on any difference. Returns {name: sha256}."""
    out = {}
    for name, (path, digest) in PINS.items():
        got = sha(path)
        if got != digest:
            raise RuntimeError(f'Pinned file changed: {name} {path} {got} != {digest}')
        out[name] = got
    return out
