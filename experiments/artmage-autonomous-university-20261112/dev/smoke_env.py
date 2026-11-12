import os, sys, time, json
sys.path.insert(0, os.environ['ARTMAGE_CODE'])
import numpy as np
import artmage_entry as E
print('LOADED', json.dumps(E.loaded()))
rng = np.random.default_rng(1)
for seed in [11, 12]:
    box = {}
    box['env'], obs, info = E.natural_env(seed, 4000, 30)
    print('info keys', sorted(info.keys()))
    steps = 0
    while True:
        n = int(info['num_options'][0])
        obs, r, term, trunc, info = box['env'].step(np.array([int(rng.integers(0, n))], np.int32))
        steps += 1
        if term[0] or trunc[0]:
            print('END seed', seed, 'steps', steps, 'reward', float(r[0]), 'to_play', int(info['to_play'][0]), 'tr', int(info['termination_reason'][0]),
                  'raw_winner', int(info['raw_winner'][0]), 'raw_reason', int(info['raw_win_reason'][0]), 'win_reason', int(info['win_reason'][0]))
            break
    del obs, info
    print('live before release', E.live_duels())
    E.release(box)
    print('live after release', E.live_duels())
