"""Offline tests of the v2 (GPU container) controller/backend rules (no engine, no JAX, no model, no docker run).

  ~/.local/opt/ygo-ai-univ/env310/bin/python -B -m unittest tests.test_artmage_continuous_v2
"""
import collections
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.append(str(REPO / 'experiments/artmage-rl-training-20261112/code'))
import numpy as np  # noqa: E402

import artmage_rl_backend_v2 as B  # noqa: E402
import artmage_continuous_v2 as CT  # noqa: E402
import rlt_train as RT  # noqa: E402


# ------------------------------------------------------------------ end classification
class EndRules(unittest.TestCase):
    def test_natural_win_loss_from_the_seat_not_the_last_actor(self):
        for seat in (0, 1):
            self.assertEqual(B.classify_end(True, False, 0, seat, seat)['reward'], 1.0)
            self.assertEqual(B.classify_end(True, False, 0, 1 - seat, seat)['reward'], -1.0)

    def test_player_none_is_a_natural_draw_with_zero_reward(self):
        r = B.classify_end(True, False, 0, 2, 0)
        self.assertEqual((r['kind'], r['outcome'], r['reward']), ('natural', 'draw', 0.0))

    def test_timeout_is_never_a_draw_even_with_terminated_set(self):
        r = B.classify_end(True, False, 2, -1, 0)
        self.assertEqual((r['kind'], r['outcome'], r['reward']), ('timeout', None, None))
        # winner 2 (draw) and termination_reason 2 (timeout) are different fields
        self.assertEqual(B.classify_end(True, False, 2, 2, 0)['kind'], 'timeout')

    def test_step_limit_is_not_natural(self):
        for tr, trunc in ((1, True), (1, False), (0, True)):
            r = B.classify_end(False, trunc, tr, -1, 0)
            self.assertEqual((r['kind'], r['reward']), ('step_limit', None))

    def test_missing_end_information_stops(self):
        for args in ((True, False, 0, -1, 0), (True, False, 0, 255, 0), (False, False, 0, 0, 0), (True, False, 7, 0, 0)):
            with self.assertRaises(B.TechnicalError):
                B.classify_end(*args)

    def test_seat_alternates_with_the_global_episode_index(self):
        self.assertEqual([B.seat_for(e, 0) for e in range(5)], [0, 1, 0, 1, 0])
        self.assertEqual([B.seat_for(e, 1) for e in range(3)], [1, 0, 1])


# ------------------------------------------------------------------ pair statistics
def game(pair, seat, outcome=None, kind='natural', error=None):
    return dict(pair=pair, candidate_seat=seat, error=error, result=None if error else dict(kind=kind, outcome=outcome))


class PairStats(unittest.TestCase):
    def test_draws_are_half_points_only_in_the_score_rate(self):
        games = [game(0, 0, 'win'), game(0, 1, 'draw'), game(1, 0, 'loss'), game(1, 1, 'loss')]
        s = B.pair_summary(games)
        self.assertEqual((s['wins'], s['losses'], s['draws'], s['verified_games']), (1, 2, 1, 4))
        self.assertAlmostEqual(s['win_rate'], 0.25)
        self.assertAlmostEqual(s['score_rate'], 0.375)

    def test_pairs_with_step_limit_timeout_or_error_are_excluded_as_pairs(self):
        games = [game(0, 0, 'win'), game(0, 1, kind='step_limit'), game(1, 0, 'win'), game(1, 1, kind='timeout'),
                 game(2, 0, 'win'), game(2, 1, error='boom'), game(3, 0, 'win'), game(3, 1, 'draw')]
        s = B.pair_summary(games)
        self.assertEqual(s['verified_pairs'], 1)
        self.assertEqual(len(s['excluded_pairs']), 3)
        self.assertEqual((s['raw']['step_limit'], s['raw']['timeout'], s['raw']['errors']), (1, 1, 1))

    def test_landing_by_card_name_counts_copies(self):
        names = {1: 'A', 2: 'B', 3: 'B'}
        free = dict(checkpoints=dict(own_turn1_end=dict(monsters=[1, 2, 9])))
        self.assertTrue(B.landing(free, ['A', 'B'], names)['all_present'])
        self.assertEqual(B.landing(free, ['A', 'B', 'B'], names)['missing'], ['B'])
        self.assertIsNone(B.landing(dict(checkpoints={}), ['A'], names))

    def test_bootstrap_is_seeded(self):
        games = [game(i, s, 'win' if (i + s) % 3 else 'loss') for i in range(20) for s in (0, 1)]
        a, b = B.pair_summary(games, reps=2000), B.pair_summary(games, reps=2000)
        self.assertEqual(a['score_rate_bootstrap95_pairs'], b['score_rate_bootstrap95_pairs'])


# ------------------------------------------------------------------ the segment loop with a fake engine
def fake_obs():
    return dict(actions_=np.zeros((1, 128, 12), np.uint8), cards_=np.zeros((1, 160, 41), np.uint8), global_=np.zeros((1, 23), np.uint8))


class FakeEnv:
    """script: list of seats to move; end: (termination_reason, raw_winner, truncated) after the last move."""

    def __init__(self, script, end, live):
        self.script, self.end, self.t, self.live = script, end, 0, live
        live[0] += 1

    def info(self, tp, tr=0, winner=-1):
        return dict(to_play=np.array([tp]), num_options=np.array([2]), termination_reason=np.array([tr]), raw_winner=np.array([winner]),
                    raw_win_reason=np.array([1]))

    def step(self, action):
        self.t += 1
        obs = fake_obs()
        if self.t >= len(self.script):
            tr, winner, trunc = self.end
            return obs, np.array([0.0]), np.array([not trunc and tr != 1]), np.array([trunc]), self.info(0, tr, winner)
        return obs, np.array([0.0]), np.array([False]), np.array([False]), self.info(self.script[self.t])

    def close(self):
        if self.live[0] > 0:
            self.live[0] -= 1


def make_context(episodes, stop_after_episodes=None):
    live = [0]
    made = []

    def natural_env(seed, max_dec, timeout):
        script, end = episodes[len(made)]
        env = FakeEnv(script, end, live)
        made.append(seed)
        return env, fake_obs(), env.info(script[0])

    def release(box):
        env = box.pop('env', None)
        if env is not None:
            env.close()
        if live[0]:
            raise RuntimeError('alive')
    E = types.SimpleNamespace(natural_env=natural_env, release=release, _IDS={})
    C = types.SimpleNamespace(np=np, RT=RT, E=E)
    C.stop_requested = lambda: stop_after_episodes is not None and len(made) >= stop_after_episodes
    return C, made


class FakeHooks:
    def __init__(self, C):
        self.C = C
        self.updates = []

    def init_state(self):
        return (0,)

    def infer(self, role, state, obs, info):
        return state, np.zeros(2, np.float32), 0.25

    def sample(self):
        return 0

    def bootstrap(self, state, obs, info):
        return 0.5

    def reset_adapters(self):
        pass

    def position_final(self, seat, raw, obs, info):
        return raw

    def message_type(self, obs, idx):
        return 1

    def card_code(self, obs, idx):
        return 0

    def step_row(self, obs, info):
        return {}

    def update(self, steps):
        self.updates.append([(s['episode'], s['reward'], s['done'], round(s['target'], 4)) for s in steps])
        return []

    def notfinite(self):
        return dict(notfinite_count=0, total_notfinite=0)

    def episode_extra(self):
        return {}


class Clock:
    def __init__(self):
        self.rows = []

    def past_deadline(self):
        return False

    def heartbeat(self, row):
        self.rows.append(row)


def segment(episodes, soft=10 ** 6, hard=10 ** 6, cap=None, window=128, stop_after=None, start=0):
    C, made = make_context(episodes, stop_after)
    H = FakeHooks(C)
    with tempfile.TemporaryDirectory() as d:
        job = dict(episode_index_start=start, seeds=list(range(100, 100 + len(episodes))), first_learner_seat=0, soft_decisions=soft,
                   hard_decisions=hard, episode_cap=cap or len(episodes), window=window, max_game_decisions=4000, native_timeout=30)
        stats = B.collect_segment(H, Path(d), job, Clock())
        eps = [json.loads(line) for line in (Path(d) / 'episodes.jsonl').read_text().splitlines()]
        starts = (Path(d) / 'episode-starts.jsonl').read_text().splitlines()
    return stats, H, eps, len(starts)


class Segment(unittest.TestCase):
    def test_draw_gives_zero_reward_to_the_learner_last_step(self):
        stats, H, eps, _ = segment([([0, 1, 0, 1], (0, 2, False))])
        self.assertEqual(eps[0]['end']['outcome'], 'draw')
        self.assertEqual(H.updates[-1][-1][1:3], (0.0, True))
        self.assertEqual(stats['counts']['natural_draw'], 1)

    def test_learner_seat_1_wins_when_the_opponent_moved_last(self):
        stats, H, eps, _ = segment([([0, 1, 0], (0, 1, False)), ([0, 1, 0], (0, 1, False))], start=1)
        self.assertEqual(eps[0]['learner_seat'], 1)
        self.assertEqual(eps[0]['end']['outcome'], 'win')
        self.assertEqual(eps[1]['end']['outcome'], 'loss')

    def test_timeout_and_step_limit_drop_the_open_window_steps_without_an_outcome(self):
        stats, H, eps, _ = segment([([0, 1, 0, 1], (0, 0, False)), ([0, 1, 0, 1], (2, -1, False)), ([0, 1, 0], (1, -1, True))])
        self.assertEqual([e['end']['kind'] for e in eps], ['natural', 'timeout', 'step_limit'])
        self.assertEqual(stats['counts']['dropped_timeout'], 2)
        self.assertEqual(stats['counts']['dropped_step_limit'], 2)
        trained = [s for u in H.updates for s in u]
        self.assertEqual({s[0] for s in trained}, {0})
        self.assertNotIn('natural_draw', stats['counts'])

    def test_stop_between_episodes_flushes_the_short_window(self):
        stats, H, eps, n = segment([([0, 1, 0, 1], (0, 0, False))] * 3, stop_after=1)
        self.assertEqual(stats['stop_reason'], 'stop_requested')
        self.assertEqual(n, 1)
        self.assertEqual(len(H.updates), 1)
        self.assertEqual(H.updates[0][-1][1:3], (1.0, True))

    def test_soft_budget_ends_only_at_an_episode_end(self):
        stats, H, eps, n = segment([([0, 1] * 5, (0, 1, False))] * 3, soft=3)
        self.assertEqual(stats['stop_reason'], 'segment_complete')
        self.assertEqual((n, stats['env_decisions']), (1, 10))
        self.assertTrue(H.updates[-1][-1][2])

    def test_hard_cap_cuts_and_bootstraps_or_drops(self):
        # cap reached right after a learner move -> the opponent moves next -> unfinished episode steps are dropped
        stats, H, eps, _ = segment([([0, 1] * 5, (0, 1, False))], hard=3)
        self.assertEqual(stats['stop_reason'], 'hard_decision_cap')
        self.assertEqual(stats['counts']['dropped_cut'], 2)
        self.assertEqual(eps[0]['end'], None)
        # cap reached right after an opponent move -> learner next -> exact bootstrap, nothing dropped
        stats, H, eps, _ = segment([([0, 1] * 5, (0, 1, False))], hard=4)
        self.assertEqual(stats['counts'].get('dropped_cut', 0), 0)
        self.assertEqual(H.updates[-1][-1][1:3], (0.0, False))

    def test_end_information_failure_is_a_technical_error(self):
        stats, H, eps, _ = segment([([0, 1, 0], (0, -1, False))])
        self.assertEqual((stats['stop_reason'], stats['error_kind']), ('error', 'technical'))

    def test_every_episode_start_is_recorded_before_the_engine_is_used(self):
        stats, H, eps, n = segment([([0, 1, 0, 1], (0, 0, False))] * 4, cap=3)
        self.assertEqual((n, stats['episodes_started'], stats['stop_reason']), (3, 3, 'episode_cap'))


# ------------------------------------------------------------------ controller rules
class Controller(unittest.TestCase):
    def make(self, **over):
        cfg = json.loads((REPO / 'config/artmage-continuous-gpu.json').read_text())
        for k, v in over.items():
            cfg[k] = v
        d = tempfile.mkdtemp()
        path = Path(d) / 'c.json'
        path.write_text(json.dumps(cfg))
        r = CT.Run(path)
        r.root = Path(d)
        r.args = types.SimpleNamespace(acknowledge_error=False)
        r.terminating = False
        return r

    def state(self, **c):
        consumed = dict(env_decisions=0, learner_decisions=0, frozen_decisions=0, training_episodes=0, eval_games=0, lost_env_decisions=0)
        consumed.update(c)
        return dict(consumed=consumed, accumulated_seconds=0.0, consecutive_errors=[], phase='training')

    def test_limits(self):
        r = self.make()
        lim = r.cfg['limits']
        self.assertIsNone(r.limit_reason(self.state()))
        self.assertEqual(r.limit_reason(self.state(env_decisions=lim['env_decisions'])), 'env_decision_cap')
        self.assertEqual(r.limit_reason(self.state(training_episodes=lim['training_episodes'])), 'episode_cap')
        s = self.state()
        s['accumulated_seconds'] = lim['wall_seconds'] - r.cfg['evaluation']['final_eval_reserve_seconds']
        self.assertEqual(r.limit_reason(s), 'wall_limit')
        r.set_stop('now')
        self.assertEqual(r.limit_reason(self.state()), 'stop_requested')

    def test_retry_policy(self):
        r = self.make()
        r.cfg['retry']['wait_seconds'] = 0
        r.save = lambda s: None
        r.log = lambda *a, **k: None
        s = self.state()
        self.assertEqual(r.on_error(s, 'train', 'technical'), 'technical')
        self.assertEqual(r.on_error(self.state(), 'train', 'unknown'), 'unknown')
        s = self.state()
        self.assertIsNone(r.on_error(s, 'train', 'crash'))
        self.assertIsNone(r.on_error(s, 'train', 'crash'))
        self.assertEqual(r.on_error(s, 'train', 'crash'), 'crash')
        r.terminating = True
        self.assertIsNone(r.on_error(self.state(), 'train', 'killed_signal'))

    def test_seeds_are_fixed_disjoint_and_exclude_past_records(self):
        r = self.make()
        r.cfg['limits']['training_episodes'] = 300
        a, b = r.seeds(), r.seeds()
        self.assertEqual(a, b)
        self.assertEqual(len(set(a['training'])), 300)
        self.assertFalse(set(a['training']) & set(a['evaluation']))
        old = json.loads((REPO / 'experiments/artmage-rl-training-20261112/data/seeds.json').read_text())
        past = set(old['training']) | set(old['evaluation'])
        self.assertFalse(past & (set(a['training']) | set(a['evaluation'])))
        self.assertGreater(a['exclusion']['count'], 0)


class ContainerExecutor(unittest.TestCase):
    def make(self):
        r = Controller.make(self)
        r.root = r.area  # the GPU run's root is its area
        return r

    def test_docker_command_keeps_the_sandbox_visibility(self):
        r = self.make()
        cmd = r.docker_cmd(['train', str(r.root / 'jobs/j0001-train')], 'j0001')
        mounts = [cmd[i + 1] for i, x in enumerate(cmd) if x == '-v']
        repo, compat = str(CT.REPO), r.cfg['compat_root']
        self.assertIn(f'{repo}:{compat}:ro', mounts)
        self.assertIn(f'{repo}:{repo}:ro', mounts)
        self.assertIn(f'{r.root}:{r.root}:rw', mounts)
        for sub in ('code', 'runtime'):
            self.assertIn(f'{r.area / sub}:{r.area / sub}:ro', mounts)
        locale = r.area / 'runtime/agent/assets/locale'
        self.assertIn(f'{locale}:{locale}:rw', mounts)
        self.assertEqual([m for m in mounts if m.endswith(':rw')], [f'{r.root}:{r.root}:rw', f'{r.root}:{compat}/{r.root.relative_to(CT.REPO)}:rw',
                                                                  f'{locale}:{locale}:rw', f'{r.root / "tmp"}:/tmp:rw'])
        self.assertIn('--memory-swap=' + r.cfg['resources']['memory_max'], cmd)
        self.assertIn('--device', cmd)
        self.assertIn(f'--name={r.unit}-j0001', cmd)
        self.assertEqual(cmd[-3:-1], [str(CT.BACKEND), 'train'])
        envs = [cmd[i + 1] for i, x in enumerate(cmd) if x == '-e']
        self.assertIn('JAX_PLATFORMS=', envs)
        self.assertIn('XLA_PYTHON_CLIENT_PREALLOCATE=false', envs)

    def test_gpu_users_and_wait(self):
        r = Controller.make(self)  # temporary root: this test writes STOP and must never touch a real run directory
        self.assertTrue(str(r.root).startswith(tempfile.gettempdir()))
        d = Path(tempfile.mkdtemp())
        r.cfg['executor']['kfd_proc'] = str(d)
        r.cfg['executor']['gpu_wait_poll_seconds'] = 0
        r.save = lambda s: None
        r.log = lambda *a, **k: None
        self.assertEqual(r.gpu_users(), [])
        s = Controller.state(self)
        self.assertIsNone(r.wait_for_gpu(s))
        (d / '4242').mkdir()
        self.assertEqual(r.gpu_users(), ['4242'])
        r.set_stop('now')
        self.assertEqual(r.wait_for_gpu(s), 'stop_requested')
        self.assertEqual(s['phase'], 'training')  # stopped before entering the waiting phase
        (r.root / 'STOP').unlink()
        s['accumulated_seconds'] = r.cfg['limits']['wall_seconds']
        self.assertEqual(r.wait_for_gpu(s, final=True), 'wall_limit')


class Amendment(unittest.TestCase):
    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('artmage_amend_t', REPO / 'scripts/artmage_amend.py')
        self.A = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.A)

    def seeds(self):
        return dict(master=7, rule='r', evaluation=[1, 2], training=[11, 12, 13], ppo_seed=5, rehearsal_seed=6, walked=dict(training=3),
                    exclusion=dict(sha256='x'))

    def test_only_limits_may_change(self):
        cfg = json.loads((REPO / 'config/artmage-continuous-gpu.json').read_text())
        new = json.loads(json.dumps(cfg))
        new['limits']['wall_seconds'] += 1
        self.assertEqual(self.A.plan(cfg, new, self.seeds(), self.seeds())[1], [])
        new['training']['window_min_decisions'] = 1
        self.assertEqual(self.A.plan(cfg, new, self.seeds(), self.seeds())[1], ['training.window_min_decisions'])

    def test_extension_keeps_the_prefix_and_other_seeds(self):
        old = self.seeds()
        new = self.A.extend_training(old, 10, past={99})
        self.assertEqual(new['training'][:3], old['training'])
        self.assertEqual(len(set(new['training'])), 10)
        self.assertFalse(set(new['training'][3:]) & ({99} | set(old['evaluation'])))
        self.assertEqual(self.A.plan({}, {}, old, new)[1], [])
        bad = dict(new, evaluation=[3])
        self.assertIn('seeds.evaluation would change', self.A.plan({}, {}, old, bad)[1])
        shrunk = dict(old, training=old['training'][:2])
        self.assertIn('training seed list would shrink', self.A.plan({}, {}, old, shrunk)[1])


if __name__ == '__main__':
    unittest.main()
