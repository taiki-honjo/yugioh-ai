"""One game engine in its own process, for scripts/rl_parallel.py (2026-12-06, user: 「1を始めて」 = play several training
games at once and batch the model's moves on the GPU).

Why a process per game: the native keeps one process-wide "active duel" pointer (set at every reset), and the training
hooks read the board through it (E.v.native.benchmark_snapshot(): e.g. the Dracotail ウルグラ guard). With one game per
process that pointer is always this game's duel, and the release rule (0 live duels after closing the env) stays exact.

The engine is the same as in the trainer: artmage_entry (pins checked at import), the same ygoenv.make arguments as
elf_train.natural_env (normal dealing, fixture empty), EnvPreprocess, the elf_train observation clamp, and the same
dealt-hand check per seat. JAX is kept on the CPU here (the engine import pulls the model code in; no model runs here).

Protocol: length-prefixed pickles on the original stdin / stdout; everything printed by the engine goes to stderr.
  ('init', card_tables)                                   -> ('ok', None)
  ('reset', seed, deck0, deck1, max_decisions, timeout)   -> ('ok', (obs, info))
  ('step', action)                                        -> ('ok', (obs, reward, term, trunc, info, clamps, seconds))
  ('snapshot',)                                           -> ('ok', benchmark_snapshot())
  ('close',)                                              -> ('ok', None)   (env closed, 0 live duels checked)
  ('exit',)                                               -> process ends
An exception answers ('err', (kind, text)); kind 'technical' for the trainer's TechnicalError cases.
"""
import os
import pickle
import struct
import sys
import time
import traceback

PROTO_OUT = os.fdopen(os.dup(1), 'wb')
PROTO_IN = os.fdopen(os.dup(0), 'rb')
os.dup2(2, 1)
sys.stdout = sys.stderr
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['ARTMAGE_COMPAT_ROOT'] = '/home/hatk8/projects/yugioh-ai'

from pathlib import Path  # noqa: E402

REPO = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
AREA = REPO / 'experiments/artmage-autonomous-university-gpu-20261112'
sys.path.insert(0, str(AREA / 'code'))
if os.environ.get('RL_WORKER_LIGHT') == '1':  # 2026-12-13 opt-in (speedup.light_workers): engine only, see rl_env_light.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rl_env_light as E  # noqa: E402
else:
    import artmage_entry as E  # noqa: E402
import numpy as np  # noqa: E402


class TechnicalError(RuntimeError):
    pass


def send(obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    PROTO_OUT.write(struct.pack('<Q', len(data)))
    PROTO_OUT.write(data)
    PROTO_OUT.flush()


def recv():
    head = PROTO_IN.read(8)
    if len(head) < 8:
        raise EOFError
    return pickle.loads(PROTO_IN.read(struct.unpack('<Q', head)[0]))


CARDS = {}
TABLES = {}
CLAMPS = {}


def deck_set(key):
    if key not in CARDS:
        lines = (E.META_RUN / 'decks' / f'{key}.ydk').read_text().split()
        CARDS[key] = {int(x) for x in lines if x.isdigit()}
    return CARDS[key]


def clamp_obs(obs):
    """= elf_train.clamp_obs (tables sent by the trainer)."""
    c = np.asarray(obs['cards_'])
    over = [(col, n) for col, n in TABLES.items() if (c[..., col] >= n).any()]
    if not over:
        return obs
    c = c.copy()
    for col, n in over:
        CLAMPS[col] = CLAMPS.get(col, 0) + int((c[..., col] >= n).sum())
        c[..., col] = np.minimum(c[..., col], n - 1)
    return dict(obs, cards_=c)


def plain(x):
    """obs / info as plain numpy (picklable, same values)."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return np.asarray(x) if hasattr(x, '__array__') else x


def release(box):
    """= rl_speedup.make_release / artmage_entry.release: close, drop the only reference, require 0 live duels (full GC
    only if a duel is still alive)."""
    import gc
    env = box.pop('env', None)
    if env is not None:
        env.close()
    del env
    if E.live_duels() != 0:
        gc.collect()
    n = E.live_duels()
    if n != 0:
        raise TechnicalError(f'{n} duel(s) still alive after close + release + GC')


BOX = {}


def op_reset(seed, deck0, deck1, max_decisions, timeout):
    release(BOX)
    E.v.native.set_benchmark_fixture([])
    env = E.v.ygoenv.make('YGOPro-v1', env_type='gymnasium', num_envs=1, num_threads=1, seed=seed, deck1=deck0, deck2=deck1,
                          player=-1, play_mode='self', max_options=128, n_history_actions=32, oppo_info=False,
                          async_reset=False, max_steps=max_decisions, max_episode_steps=max_decisions, timeout=timeout,
                          greedy_reward=False)
    env.num_envs = 1
    BOX['env'] = E.v.EnvPreprocess(env, skip_mask=True)
    del env
    obs, info = BOX['env'].reset()
    obs = clamp_obs(obs)
    s = E.v.native.benchmark_snapshot()
    for p, key in ((0, deck0), (1, deck1)):
        hand = {x['code'] for x in s['cards'] if x['controller'] == p and x['location'] == 2}
        if not hand <= deck_set(key):
            raise TechnicalError(f'seat {p} hand {sorted(hand)} is not from deck {key}')
    return plain(obs), plain(info)


def op_step(action):
    CLAMPS.clear()
    t = time.perf_counter()
    obs, reward, term, trunc, info = BOX['env'].step(np.array([int(action)], np.int32))
    sec = time.perf_counter() - t
    obs = clamp_obs(obs)
    return plain(obs), plain(reward), plain(term), plain(trunc), plain(info), dict(CLAMPS), sec


def handle(msg):
    op = msg[0]
    if op == 'init':
        TABLES.clear()
        TABLES.update({int(k): int(v) for k, v in msg[1].items()})
        return None
    if op == 'reset':
        return op_reset(*msg[1:])
    if op == 'step':
        return op_step(msg[1])
    if op == 'snapshot':
        return E.v.native.benchmark_snapshot()
    if op == 'close':
        release(BOX)
        return None
    raise ValueError(f'unknown op {op!r}')


def main():
    while True:
        try:
            msg = recv()
        except EOFError:
            return
        if msg[0] == 'exit':
            release(BOX)
            return
        try:
            send(('ok', handle(msg)))
        except Exception as exc:
            traceback.print_exc()
            kind = 'technical' if isinstance(exc, TechnicalError) else 'unknown'
            send(('err', (kind, f'{type(exc).__name__}: {exc}')))


if __name__ == '__main__':
    main()
