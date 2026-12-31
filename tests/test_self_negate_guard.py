"""Tests for scripts/self_negate_guard.py（全デッキ共通の自陣無効化ガード）。標準ライブラリだけで動く。

接続点（ConnectionTest）だけは numpy と jax が要る。なければ飛ばす。"""
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'scripts'), str(REPO / 'tests')]
import disruption_audit as M  # noqa: E402
import self_negate_guard as G  # noqa: E402
import test_disruption_audit as D  # noqa: E402

ARC, ASH, OGRE_BELLE, FUWA, SURPRISE, BOSS = D.ARC, D.ASH, D.OGRE_BELLE, D.FUWA, D.SURPRISE, D.BOSS
DRAGOON, SUPPLY, BARONNE, CRYSTAL_WING = D.DRAGOON, D.SUPPLY, D.BARONNE, 50954680
S = M.STR0
NO = [('Cancel', 0, -1, '')]
R5 = M.ASSETS / 'experiments/yummy-map40b-20261223/train_map40b/diag_r5_first_seat/out/eval-0.jsonl.gz'


def snap(chain, *acts, p=0, msg='select_chain'):
    """席 p の選択。acts は (act, code, effect, spec)。"""
    return dict(to_play=p, turn_player=0, turn_count=1, phase=4, message=msg, cards=[], public_chain=[dict(player=q, code=c, description=0) for q, c in chain],
                actions=[dict(index=i, act=a, code=c, effect=e, spec=s, finish=False) for i, (a, c, e, s) in enumerate(acts)])


def use(code, effect=0, spec='h1'):
    return 'Activate', code, effect, spec


class SyntheticTest(D.Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.guard = G.SelfNegateGuard(cls.db)

    def blocked(self, *a, **k):
        return self.guard.blocked(snap(*a, **k))

    def test_pointless_self_negation_is_blocked(self):
        self.assertEqual(self.blocked([(0, SURPRISE)], use(ARC, S, 'm6'), *NO), [0])                      # ヤミー: 自分のサプライズへ虹光
        self.assertEqual(self.blocked([(0, FUWA)], use(ASH), *NO), [0])                                   # LDDM: 自分のフワロスへうらら
        self.assertEqual(self.blocked([(1, BOSS), (0, FUWA)], use(ASH), use(BOSS), *NO), [0])             # 他の手は残す
        self.assertEqual(self.blocked([(1, FUWA)], use(ASH), *NO, p=1), [0])                              # 後攻の席でも同じ
        self.assertEqual(self.blocked([(0, FUWA)], use(ASH), *NO, msg='select_effectyn'), [0])

    def test_opponent_on_top_of_the_chain(self):
        for chain in ([(1, BOSS)], [(0, FUWA), (1, ASH)], [(1, BOSS), (0, FUWA), (1, ASH)]):
            self.assertEqual(self.blocked(chain, use(ASH), use(ARC, S, 'm6'), *NO), [])
        self.assertEqual(self.blocked([(0, FUWA)], use(ASH), *NO, p=1), [])

    def test_no_chain(self):
        self.assertEqual(self.blocked([], use(ASH), *NO), [])

    def test_benefit_and_opponent_only_negation_are_allowed(self):
        for a in (use(DRAGOON, S + 1, 'm6'), use(SUPPLY, S), use(D.LIND, 0, 'm1'), use(D.ENEMY_ONLY, 0, 'm1'), use(BARONNE, S, 'm6')):
            with self.subTest(a=a):
                self.assertEqual(self.blocked([(0, FUWA)], a, *NO), [])

    def test_forced_activation_is_allowed(self):
        self.assertEqual(self.blocked([(0, FUWA)], use(ASH)), [])                # 他に合法手がない
        self.assertEqual(self.blocked([(0, FUWA)], use(ASH), use(BOSS)), [])     # パスできない
        self.assertEqual(self.guard.choose(snap([(0, FUWA)], use(ASH), use(BOSS)), 0, [5., 1.]), 0)

    def test_option_prompts_are_not_activations(self):
        for msg in ('select_option', 'select_yesno'):
            self.assertEqual(self.blocked([(0, FUWA)], use(ASH), *NO, msg=msg), [])

    def test_mask_and_choose(self):
        s = snap([(0, FUWA)], use(ASH), use(BOSS), *NO)
        self.assertEqual(self.guard.mask(s), [False, True, True])
        self.assertEqual(self.guard.choose(s, 1, [9., 0., 0.]), 1)                 # 選んだ手が問題なければ変えない
        self.assertEqual(self.guard.choose(s, 0, [9., 2., 1., 99.]), 1)            # 2 番目に良い手。選択肢の外（詰め物）は見ない
        self.assertEqual(self.guard.choose(s, 0), 2)                               # logits がなければパス
        self.assertEqual(self.guard.choose(s, 0, [9., float('nan'), 1.]), 2)
        self.assertEqual([self.guard.choose(s, 0, [9., 1., 1.], u=u) for u in (0., .49, .51, .9999999999999999)], [1, 1, 2, 2])

    def test_guard_never_removes_every_action(self):
        codes = [c[0] for c in D.CARDS]
        for with_cancel in (True, False):
            for msg in ('select_chain', 'select_effectyn'):
                s = snap([(0, FUWA)], *[use(c, S) for c in codes], *(NO if with_cancel else ()), msg=msg)
                self.assertTrue(any(self.guard.mask(s)))

    def test_same_verdict_as_the_audit(self):
        """監査の check_last が self_negate とする手と、パスがあるときに外す手が一致する。"""
        for code, *_ in D.CARDS:
            for effect in (0, S, S + 1):
                for top in (0, 1):
                    s = snap([(top, FUWA)], use(code, effect, 'm1'), *NO)
                    game = M.Game('t', 'g', ('A', 'B'), [M.step_from_snapshot(s, s['actions'][0], 0, 0)], 'diag')
                    f = M.check_last(game, self.db)
                    self.assertEqual(self.guard.blocked(s) == [0], bool(f and f.category == 'self_negate'), (code, effect, top))

    def test_apply_reads_the_snapshot_only_when_needed(self):
        s = snap([(0, FUWA)], use(ASH), *NO)
        info = lambda n, owner: dict(public_chain_length=[n], public_chain_player=[owner], to_play=[0])
        never = mock.Mock(side_effect=AssertionError)
        self.assertEqual(self.guard.apply('learner', info(0, -1), never, 0), 0)
        self.assertEqual(self.guard.apply('learner', info(1, 1), never, 0), 0)
        self.assertEqual(self.guard.apply('frozen', info(1, 0), never, 0), 0)      # 既定は学習側だけ
        self.assertEqual(self.guard.apply('learner', info(1, 0), lambda: s, 0), 1)
        self.assertEqual(G.SelfNegateGuard(self.db, 'all').apply('frozen', info(1, 0), lambda: s, 0), 1)

    def test_environment_switch(self):
        with mock.patch.dict(os.environ, YGO_CDB=str(self.cdb)):
            G._load.cache_clear()
            self.addCleanup(G._load.cache_clear)
            for v in ('', '0', 'off'):
                with mock.patch.dict(os.environ, {G.ENV: v}):
                    self.assertIsNone(G.from_env())
            with mock.patch.dict(os.environ, {G.ENV: 'all'}), mock.patch('builtins.print'):
                self.assertEqual(G.from_env().scope, 'all')
                self.assertIs(G.from_env(), G.from_env())
            with mock.patch.dict(os.environ, {G.ENV: '1'}), self.assertRaises(ValueError):
                G.from_env()

    def test_card_db_is_required(self):
        with self.assertRaises(FileNotFoundError):
            G.SelfNegateGuard(M.CardDB())


class RealDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db = M.CardDB.default()
        if not db.desc:
            raise unittest.SkipTest('カード DB がない')
        cls.guard = G.SelfNegateGuard(db)

    def test_real_card_texts(self):
        for code, effect, spec, want in ((ARC, S, 'm6', True), (ARC, S + 1, 'g1', False), (ASH, 0, 'h1', True), (OGRE_BELLE, 0, 'h1', True),
                                         (BARONNE, S + 1, 'm6', True), (BARONNE, S, 'm6', False), (DRAGOON, S + 1, 'm6', False),
                                         (SUPPLY, S, 'h1', False), (CRYSTAL_WING, S, 'm6', False)):
            with self.subTest(card=self.guard.db.name(code), effect=effect):
                self.assertEqual(self.guard.blocked(snap([(0, FUWA)], use(code, effect, spec), *NO)), [0] if want else [])
                self.assertEqual(self.guard.blocked(snap([(0, FUWA), (1, BOSS)], use(code, effect, spec), *NO)), [])
                self.assertEqual(self.guard.blocked(snap([(0, FUWA)], use(code, effect, spec))), [])

    def test_benefits_in_real_texts(self):
        """「その発動を無効にし、～する」や、無効の前に行う処理も追加効果と読む。破壊・除外と発動の制約だけなら読まない。"""
        gain = {89604813: '青眼の究極霊竜', 84343351: 'クリスタルクリアウィング', 86509711: 'マジシャンズ・コンビネーション', 51409648: 'リンドブルム'}
        none = {97045737: '聖王の粉砕', 40366667: '霊王の波動', 41420027: '神の宣告', 18158393: '伍世壊浄心', 10443957: 'インフィニティ'}
        for codes, want in ((gain, True), (none, False)):
            for code, name in codes.items():
                with self.subTest(card=name):
                    self.assertIn(name, self.guard.db.name(code))
                    self.assertEqual(self.guard.db.negation_benefit(code), want)

    def test_recorded_games(self):
        """実際の対局の全判断で、選んだ手への判定が監査の結果と一致し、選べる手が必ず残る。"""
        if not R5.is_file():
            self.skipTest('実データがない')
        hits = 0
        with gzip.open(R5, 'rt') as f:
            for row in map(json.loads, f):
                want = {x.step_index for x in M.audit_game(M.parse_diag(row, ''), self.guard.db)[0] if x.category == 'self_negate' and not x.mode}
                got = set()
                for r in row['steps']:
                    acts = [a[:4] for a in r['o']] if 'o' in r else [r['a'][:4], *NO]  # 相手の選択肢は記録がないので、パスがあるとみなす
                    s = snap(r['ch'], *acts, p=r['p'], msg=r['m'])
                    bad = self.guard.blocked(s)
                    self.assertLess(len(bad), len(acts))
                    if (r['idx'] if 'o' in r else 0) in bad:
                        got.add(r['i'])
                self.assertEqual(got, want)
                hits += len(got)
        self.assertGreater(hits, 0)


class ConnectionTest(D.Base):
    """学習（逐次・並列）と評価の接続点を、偽のエンジンとモデルで動かす。1 局は、フワロスを発動 → それにうららをチェーンするか、の 2 手。"""
    GAME = [snap([], use(FUWA), *NO), snap([(0, FUWA)], use(ASH), *NO)]

    def setUp(self):
        try:
            import jax
            import numpy as np
        except ImportError:
            self.skipTest('numpy と jax がない')
        self.jax, self.np = jax, np
        import artmage_rl_backend_v2 as V
        import rl_parallel as RP
        self.V, self.RP = V, RP
        G._load.cache_clear()
        self.addCleanup(G._load.cache_clear)
        self.out = tempfile.TemporaryDirectory()
        self.addCleanup(self.out.cleanup)

    def env(self):
        np, test = self.np, self

        class Env:
            def __init__(self):
                self.t, self.taken = 0, []

            def obs(self):
                s = test.GAME[min(self.t, 1)]
                n, top = len(s['actions']), (s['public_chain'] or [dict(player=-1)])[-1]['player']
                return dict(global_=np.zeros((1, 23), np.uint8)), dict(
                    to_play=np.array([0]), num_options=np.array([n]), public_chain_length=np.array([len(s['public_chain'])]), public_chain_player=np.array([top]),
                    termination_reason=np.array([0]), raw_winner=np.array([0]), raw_win_reason=np.array([1]))

            def reset(self):
                return self.obs()

            def step(self, a):
                self.taken.append(int(np.asarray(a).reshape(-1)[0]))
                self.t += 1
                o, i = self.obs()
                return o, np.array([0.]), np.array([self.t == 2]), np.array([False]), i

            def benchmark_snapshot(self):
                return dict(test.GAME[self.t], cards=[], lp0=8000, lp1=8000)

            def get_lua_error_count(self):
                return 0
        return Env()

    def play(self, how, seat=0):
        """(選んだ手, 学習に渡った行, カウンタ)"""
        np, V, env = self.np, self.V, self.env()
        logits = np.full((1, 4), -40., np.float32)
        logits[0, 0] = 40.  # 必ず 0 番（発動）を選ぶモデル
        rows = []
        state = lambda *_: (np.zeros((1, 2)), np.zeros((1, 2)))

        def infer(params, bstats, st, o, ch):
            n = len(ch)
            return tuple(np.zeros((n, 2)) for _ in range(2)), np.repeat(logits, n, 0), np.zeros(n)
        E = types.SimpleNamespace(v=types.SimpleNamespace(native=env), _IDS={}, natural_env=lambda *_: (env, *env.reset()), release=lambda box: None)
        RT = types.SimpleNamespace(close_window=lambda w, *_: (list(w), dict(bootstrap='terminal', dropped=0)))
        C = types.SimpleNamespace(np=np, jax=self.jax, RT=RT, E=E, M=types.SimpleNamespace(OBS_KEYS=('global_',), infer=infer),
                                  features=lambda info: np.zeros((1, 4)), stop_requested=lambda: False)
        H = types.SimpleNamespace(
            C=C, params=0, bstats=0, frozen=0, frozen_bstats=0, key=self.jax.random.PRNGKey(0), init_state=state, reset_adapters=lambda: None,
            infer=lambda role, st, o, i: (state(), logits[0], 0.), sample=lambda: 0, position_final=lambda tp, raw, o, i: raw, message_type=lambda o, a: 2,
            card_code=lambda o, a: 0, step_row=lambda o, i: {}, bootstrap=lambda *_: 0., episode_extra=dict,
            update=lambda steps: rows.extend(steps) or [], notfinite=lambda: dict(notfinite_count=0, total_notfinite=0))
        job = dict(episode_index_start=0, seeds=[7], first_learner_seat=seat, soft_decisions=2, hard_decisions=100, episode_cap=1, window=100,
                   max_game_decisions=100, native_timeout=1)
        clock = types.SimpleNamespace(heartbeat=lambda row: None, past_deadline=lambda: False)
        out = Path(self.out.name)
        with mock.patch.object(V, 'audit', lambda *_: ([], None)), mock.patch('builtins.print'):
            if how == 'battle':
                policy = types.SimpleNamespace(act=lambda o, i: 0, reset=lambda: None, positions=types.SimpleNamespace(events=[]))
                battle_fn = G.wrap_battle(V.battle)
                g = battle_fn(C, dict(candidate=policy, opponent=policy), 7, seat, 'g', 100, 1)
                self.assertIsNone(g['error'])
                return env.taken, rows, g.get('self_negate_guard')
            if how == 'parallel':
                class Worker:
                    def send(self, op, *a):
                        self.reply = env.reset() if op == 'reset' else (*env.step(a[0]), {}, 0.) if op == 'step' else env.benchmark_snapshot() if op == 'snapshot' else None

                    def recv(self):
                        return self.reply

                    def call(self, *msg):
                        self.send(*msg)
                        return self.reply
                with mock.patch.object(self.RP, 'pool', lambda n, tables: [Worker()]):
                    r = self.RP.make_collect_segment(V, 1, {}, {}, {0: 'a', 1: 'b'})(H, out, job, clock)
            else:
                r = V.collect_segment(H, out, job, clock)
        self.assertIsNone(r['error'])
        return env.taken, rows, {k: v for k, v in r['counts'].items() if 'guard' in k}

    def test_off_by_default(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(G.ENV, None)
            for how in ('parallel', 'battle'):
                with self.subTest(how=how):
                    taken, rows, counts = self.play(how)
                    self.assertEqual(taken, [0, 0])
                    self.assertFalse(counts)
                    self.assertFalse(any(r['controlled'] for r in rows))

    def test_enabled(self):
        with mock.patch.dict(os.environ, {G.ENV: 'learner', 'YGO_CDB': str(self.cdb)}):
            taken, rows, counts = self.play('parallel')
            self.assertEqual((taken, counts), ([0, 1], {'self_negate_guard_learner': 1}))
            # 差し替えた手は、位置アダプタと同じく元の手のまま PPO の損失から外れる
            self.assertEqual([(r['action'], r['controlled']) for r in rows], [(0, False), (0, True)])
            self.assertEqual(self.play('parallel', seat=1)[0], [0, 0])  # 相手役の手は変えない
            self.assertEqual(self.play('battle')[::2], ([0, 1], dict(scope='learner', replaced=dict(candidate=1))))
            self.assertEqual(self.play('battle', seat=1)[0], [0, 0])

    def test_opponent_scope(self):
        with mock.patch.dict(os.environ, {G.ENV: 'all', 'YGO_CDB': str(self.cdb)}):
            for how in ('parallel', 'battle'):
                with self.subTest(how=how):
                    self.assertEqual(self.play(how, seat=1)[0], [0, 1])

    def test_ppo_loss_masked_huge_log_ratio_finite(self):
        """mask=0 の行で新旧 log_prob 差が 120 以上になっても KL と勾配が NaN にならないこと。"""
        import importlib.util
        import jax
        import jax.numpy as jnp
        import rl_anchor as A

        rlt_path = Path(__file__).resolve().parent.parent / 'experiments/artmage-rl-training-20261112/code/rlt_model.py'
        spec = importlib.util.spec_from_file_location('_rlt_model_test', rlt_path)
        M = importlib.util.module_from_spec(spec)
        stub = types.SimpleNamespace(AGENT=None, HEAD=None)
        with mock.patch.dict(sys.modules, {'opponent_article_bc_common': stub}):
            spec.loader.exec_module(M)

        logits = jnp.array([[[0.0, -120.0]], [[0.0, -1.0]]], dtype=jnp.float32)
        old_logits = jnp.array([[[-120.0, 0.0]], [[0.0, -1.0]]], dtype=jnp.float32)
        chunk = dict(
            init_state=jnp.zeros((1, 1), dtype=jnp.float32),
            first=jnp.zeros((2, 1), dtype=jnp.bool_),
            actions=jnp.array([[0], [0]], dtype=jnp.int32),
            old_logits=old_logits,
            advantages=jnp.array([[1.0], [1.0]], dtype=jnp.float32),
            targets=jnp.array([[0.0], [0.0]], dtype=jnp.float32),
            mask=jnp.array([[0.0], [1.0]], dtype=jnp.float32),
            global_=jnp.zeros((2, 1, 23), dtype=jnp.uint8),
            ref_logits=old_logits,
        )

        def fake_unroll(params, batch_stats, init_state, c, first):
            return logits + params['w'], jnp.zeros((2, 1), dtype=jnp.float32) + params['v']

        params = {'w': jnp.zeros_like(logits), 'v': jnp.zeros((2, 1), dtype=jnp.float32)}
        with mock.patch.object(M, 'unroll', fake_unroll):
            safe_loss = G.make_safe_ppo_loss(M)
            (loss, aux), grads = jax.value_and_grad(safe_loss, has_aux=True)(params, {}, chunk)
            self.assertTrue(bool(jnp.isfinite(loss)))
            self.assertTrue(bool(jnp.isfinite(aux['approx_kl'])))
            self.assertTrue(all(bool(jnp.all(jnp.isfinite(g))) for g in grads.values()))

            anchored = A.make_ppo_loss(M, safe_loss, 0.3, 0.0)
            (aloss, aaux), agrads = jax.value_and_grad(anchored, has_aux=True)(params, {}, chunk)
            self.assertTrue(bool(jnp.isfinite(aloss)))
            self.assertTrue(bool(jnp.isfinite(aaux['approx_kl'])))
            self.assertTrue(all(bool(jnp.all(jnp.isfinite(g))) for g in agrads.values()))

        # rlt_model.py 本体のハッシュは artmage_rl_backend_v2.OLD_CODE_SHA と一致したまま
        self.assertEqual(self.V.sha(rlt_path), self.V.OLD_CODE_SHA['rlt_model.py'])


class RetrogradeAndLangTest(unittest.TestCase):
    def test_english_db_rejected(self):
        db = G.CardDB()
        db.desc[14558127] = 'When a card or effect is activated: Negate that effect.'
        with self.assertRaises(ValueError):
            G.SelfNegateGuard(db=db, scope='learner')

    def test_retrograde_real_db_allowed(self):
        db = G.CardDB.default()
        if not db.desc:
            self.skipTest('実カード DB がない')
        self.assertTrue(db.negation_benefit(76587747))
        guard = G.SelfNegateGuard(db=db, scope='learner')
        s = snap([(0, FUWA)], use(76587747), *NO)
        self.assertEqual(guard.blocked(s), [])
        self.assertEqual(guard.choose(s, 0), 0)


if __name__ == '__main__':
    unittest.main()
