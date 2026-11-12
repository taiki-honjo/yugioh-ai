"""Engine equivalence of the rebuilt natives (technical preflight; no model, no learning).

Plays natural Artmage mirror duels (normal dealing and draws) with a seeded uniform-random legal action per decision
and writes one digest per step (observation arrays, reward, flags, to_play, options, termination_reason, win_reason).
Run once per native variant (ARTMAGE_PRIVATE_RUNTIME / ARTMAGE_NATIVE_SHA256 select it) and compare the files.

  engine_equivalence.py OUT.json SEED...
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.environ['ARTMAGE_CODE'])
import numpy as np  # noqa: E402

import artmage_entry as E  # noqa: E402


def digest(obs, reward, term, trunc, info):
    h = hashlib.sha256()
    for k in ('cards_', 'global_', 'actions_', 'h_actions_'):
        h.update(np.ascontiguousarray(np.asarray(obs[k])).tobytes())
    for k in ('to_play', 'num_options', 'termination_reason', 'win_reason', 'public_chain_length', 'public_chain_player',
              'public_chain_card_id', 'public_chain_effect'):
        h.update(np.asarray(info[k]).astype(np.int64).tobytes())
    h.update(np.asarray([float(np.asarray(reward).reshape(-1)[0])], np.float64).tobytes())
    h.update(bytes([int(term[0]), int(trunc[0])]))
    return h.hexdigest()[:16]


def main(out, seeds):
    games = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        box = {}
        box['env'], obs, info = E.natural_env(seed, 4000, 30)
        steps, trail, end = 0, [], None
        while True:
            n = int(info['num_options'][0])
            actor = int(info['to_play'][0])
            obs, reward, term, trunc, info = box['env'].step(np.array([int(rng.integers(0, n))], np.int32))
            steps += 1
            trail.append(digest(obs, reward, term, trunc, info))
            if term[0] or trunc[0]:
                end = dict(steps=steps, actor=actor, reward=float(np.asarray(reward).reshape(-1)[0]), terminated=bool(term[0]),
                           truncated=bool(trunc[0]), termination_reason=int(info['termination_reason'][0]), win_reason=int(info['win_reason'][0]),
                           raw_winner=int(info['raw_winner'][0]) if 'raw_winner' in info else None,
                           raw_win_reason=int(info['raw_win_reason'][0]) if 'raw_win_reason' in info else None)
                break
        del obs, info
        E.release(box)
        games.append(dict(seed=seed, end=end, trail_sha256=hashlib.sha256(''.join(trail).encode()).hexdigest(), trail=trail))
        print('GAME', json.dumps(dict(seed=seed, **end)), flush=True)
    with open(out, 'w') as handle:
        json.dump(dict(loaded=E.loaded(), lua_errors=E.v.native.get_lua_error_count(), games=games), handle)


if __name__ == '__main__':
    main(sys.argv[1], [int(s) for s in sys.argv[2:]])
