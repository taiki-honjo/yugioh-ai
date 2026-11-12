"""End-of-duel paths of the private runtime (technical preflight; no model, no learning).

  end_paths.py OUT.json hook      (test-hooks native) the core's own win check announces winner 0 / 1 / PLAYER_NONE
                                  (core.win_player, as Duel.Win does) -> MSG_WIN -> reward / raw info / release
  end_paths.py OUT.json limits    (production native) step budget end, release in the middle of a duel
  end_paths.py OUT.json timeout   (test-hooks native) one step sleeps 3 s with a 1 s native timeout -> timeout dummy state

Each duel: natural dealing, seeded uniform-random legal actions.
"""
import json
import os
import sys

sys.path.insert(0, os.environ['ARTMAGE_CODE'])
import numpy as np  # noqa: E402

import artmage_entry as E  # noqa: E402


def play(seed, max_decisions=4000, timeout=30, request=None, cut_after=None, delay=None):
    rng = np.random.default_rng(seed)
    box = {}
    box['env'], obs, info = E.natural_env(seed, max_decisions, timeout)
    steps, end, requested_at = 0, None, None
    while True:
        if request is not None and steps == request['after'] and requested_at is None:
            E.v.native.test_request_win(request['winner'], request['reason'])
            requested_at = steps
        if delay is not None and steps == delay['after']:
            E.v.native.test_delay_next_step(delay['ms'])
        if cut_after is not None and steps == cut_after:
            live = E.live_duels()
            del obs, info
            E.release(box)
            return dict(seed=seed, cut_after=steps, live_before_release=live, live_after_release=E.live_duels())
        n = int(info['num_options'][0])
        actor = int(info['to_play'][0])
        obs, reward, term, trunc, info = box['env'].step(np.array([int(rng.integers(0, n))], np.int32))
        steps += 1
        if term[0] or trunc[0]:
            end = dict(steps=steps, actor=actor, reward=float(np.asarray(reward).reshape(-1)[0]), terminated=bool(term[0]),
                       truncated=bool(trunc[0]), termination_reason=int(info['termination_reason'][0]), win_reason=int(info['win_reason'][0]),
                       raw_winner=int(info['raw_winner'][0]), raw_win_reason=int(info['raw_win_reason'][0]))
            break
    live = E.live_duels()
    del obs, info
    E.release(box)
    return dict(seed=seed, request=request, requested_at=requested_at, end=end, live_before_release=live, live_after_release=E.live_duels())


def main(out, mode):
    rows = []
    if mode == 'hook':
        for i, (winner, reason) in enumerate([(2, 1), (2, 2), (0, 1), (1, 1), (2, 1)]):
            rows.append(play(201 + i, request=dict(winner=winner, reason=reason, after=25)))
            print('HOOK', json.dumps(rows[-1]), flush=True)
    elif mode == 'limits':
        rows.append(dict(kind='step_budget', **play(301, max_decisions=60)))
        rows.append(dict(kind='cut_mid_game', **play(302, cut_after=40)))
        for r in rows:
            print('LIMIT', json.dumps(r), flush=True)
    elif mode == 'timeout':
        rows.append(dict(kind='native_step_timeout', **play(303, timeout=1, delay=dict(after=30, ms=3000))))
        print('TIMEOUT', json.dumps(rows[-1]), flush=True)
    with open(out, 'w') as handle:
        json.dump(dict(loaded=E.loaded(), lua_errors=E.v.native.get_lua_error_count(), rows=rows), handle, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
