"""アリーナ（duel_arena/）への自陣無効化ガードの接続のテスト。

GuardTest・LaunchTest は標準ライブラリだけで動く。EngineTest は、本物の engine.py の手の選択を偽の対局とモデルで動かすので、
numpy・jax とアリーナの未追跡資産が要る（なければ飛ばす）。"""
import contextlib
import io
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(REPO / 'tests')]
import disruption_audit as M  # noqa: E402
import self_negate_guard as G  # noqa: E402
import test_disruption_audit as D  # noqa: E402
from test_self_negate_guard import NO, S, snap, use  # noqa: E402
from duel_arena import self_negate as A  # noqa: E402

ARC, ASH, FUWA, SURPRISE, BOSS, DRAGOON, SUPPLY, BARONNE = D.ARC, D.ASH, D.FUWA, D.SURPRISE, D.BOSS, D.DRAGOON, D.SUPPLY, D.BARONNE
# (自分のカードへのチェーン, 外すか)
OWN_CHAIN = [(use(ARC, S, 'm6'), True), (use(BARONNE, S + 1, 'm6'), True), (use(ASH), True), (use(DRAGOON, S + 1, 'm6'), False), (use(SUPPLY, S), False)]


class Env(D.Base):
    def setUp(self):
        G._load.cache_clear()
        self.addCleanup(G._load.cache_clear)

    def from_env(self, value, cdb=None):
        env = {k: v for k, v in os.environ.items() if k != A.ENV} | {'YGO_CDB': str(cdb or self.cdb)}
        if value is not None:
            env[A.ENV] = value
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            guard = A.from_env()
        self.log = out.getvalue()
        return guard


class GuardTest(Env):
    def test_off_changes_nothing(self):
        for value in (None, '', '0', 'off'):
            guard = self.from_env(value)
            self.assertIsNone(guard)
            self.assertEqual(self.log, '')
        for act, _ in OWN_CHAIN:
            self.assertEqual(A.recommend(None, snap([(0, SURPRISE)], act, *NO), 0, [9., 1.]), (0, False))
        self.assertEqual(A.status(None, {0: 0, 1: 0}), {'enabled': False})

    def test_on_for_both_seats(self):
        for scope in ('learner', 'all'):
            guard = self.from_env(scope)
            self.assertIn(f'scope={scope}', self.log)
            for seat in (0, 1):
                for act, bad in OWN_CHAIN:
                    with self.subTest(scope=scope, seat=seat, act=act):
                        own, enemy = ([(q, FUWA)] for q in (seat, 1 - seat))
                        self.assertEqual(A.recommend(guard, snap(own, act, *NO, p=seat), 0, [9., 1.]), (int(bad), bad))
                        self.assertEqual(A.recommend(guard, snap(enemy, act, *NO, p=seat), 0, [9., 1.]), (0, False))
                        self.assertEqual(A.recommend(guard, snap([], act, *NO, p=seat), 0, [9., 1.]), (0, False))

    def test_replacement_is_the_shared_one(self):
        guard = self.from_env('all')
        s = snap([(0, FUWA)], use(ASH), use(BOSS), *NO)
        for logits in ([9., 2., 1.], [9., 1., 2.], [9., float('nan'), 1.], None):
            self.assertEqual(A.recommend(guard, s, 0, logits), (guard.choose(s, 0, logits), True))
        self.assertEqual(A.recommend(guard, s, 0, [9., float('nan'), 1.]), (2, True))  # 有限でなければパス
        self.assertEqual(A.recommend(guard, s, 1, [9., 0., 0.]), (1, False))           # 問題のない手は変えない

    def test_a_legal_action_always_remains(self):
        guard = self.from_env('all')
        for cancel in ((), NO):
            for msg in ('select_chain', 'select_effectyn'):
                s = snap([(0, FUWA)], *[use(c[0], e) for c in D.CARDS for e in (0, S, S + 1)], *cancel, msg=msg)
                n = len(s['actions'])
                self.assertTrue(any(guard.mask(s)))
                for i in range(n):
                    j, changed = A.recommend(guard, s, i, [0.] * n)
                    self.assertTrue(0 <= j < n and j not in guard.blocked(s))
                    self.assertFalse(changed and not cancel)  # パスがなければ変えない
        self.assertEqual(A.recommend(guard, dict(snap([(0, FUWA)]), actions=[]), 0, []), (0, False))

    def test_status(self):
        guard, n = self.from_env('all'), {0: 2, 1: 3}
        base = {'enabled': True, 'scope': 'all', 'cdb': self.cdb.name}
        self.assertEqual(A.status(guard), base)
        self.assertEqual(A.status(guard, n), base | {'replaced': {'0': 2, '1': 3}})
        self.assertEqual(A.status(guard, n, viewer=0), base | {'replaced': {'0': 2, '1': None}})  # 相手席の回数は伏せる

    def test_bad_settings_stop(self):
        with self.assertRaises(ValueError):
            self.from_env('1')
        with mock.patch.object(M, 'REPO', Path('/nonexistent')), mock.patch.object(M, 'ASSETS', Path('/nonexistent')):
            with self.assertRaises(FileNotFoundError):
                self.from_env('all', cdb='/nonexistent/cards.cdb')

    def test_broken_or_english_db_stops(self):
        with tempfile.TemporaryDirectory() as d:
            bad, en = Path(d, 'bad.cdb'), Path(d, 'en.cdb')
            bad.write_bytes(b'not a database' * 100)
            en.write_bytes(self.cdb.read_bytes())
            con = sqlite3.connect(en)
            con.execute("UPDATE texts SET desc = 'Negate that effect.'")
            con.commit()
            con.close()
            with self.assertRaises(sqlite3.DatabaseError):
                self.from_env('all', cdb=bad)
            with self.assertRaises(ValueError):
                self.from_env('all', cdb=en)

    def test_db_is_opened_immutable(self):
        """WAL モードの DB を、横に -wal・-shm を作らずに読む（アリーナのコンテナは読み取り専用で載せる）。"""
        opened, real = [], sqlite3.connect
        with tempfile.TemporaryDirectory() as d:
            cdb = Path(d, 'cards.cdb')
            cdb.write_bytes(self.cdb.read_bytes())
            con = real(cdb)
            con.execute('PRAGMA journal_mode=WAL')
            con.close()
            with mock.patch.object(M.sqlite3, 'connect', lambda *a, **k: opened.append((a, k)) or real(*a, **k)):
                self.assertIsNotNone(self.from_env('all', cdb=cdb))
            self.assertEqual([p.name for p in Path(d).iterdir()], ['cards.cdb'])
        self.assertEqual(len(opened), 1)
        (uri,), kw = opened[0]
        self.assertTrue(uri.startswith('file:') and uri.endswith('?immutable=1') and kw == {'uri': True}, opened)


class LaunchTest(unittest.TestCase):
    def test_launcher_passes_the_switch_without_enabling_it(self):
        text = (REPO / 'duel_arena/run_arena.sh').read_text()
        self.assertEqual(re.findall(r'.*YGO_SELF_NEGATE_GUARD.*', text), ['  -e YGO_SELF_NEGATE_GUARD \\'])

    def test_import_leaves_the_path_alone(self):
        import subprocess
        code = 'import sys; p = list(sys.path); import duel_arena.self_negate; assert sys.path == p, sys.path'
        subprocess.run([sys.executable, '-c', code], cwd=REPO, check=True)


class EngineTest(Env):
    """engine.DuelSession の本物のメソッド（推奨手・ai_step・run_ai・作動回数）。エンジンとモデルだけを偽物にする。"""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        try:
            import numpy as np
            from duel_arena import engine
        except (ImportError, FileNotFoundError) as exc:
            raise unittest.SkipTest(f'アリーナの実行環境がない: {exc!r}')
        cls.np, cls.E = np, engine

    def session(self, snapshot, guard, logits=(9., 1.), seat=0):
        np, E = self.np, self.E
        s = E.DuelSession.__new__(E.DuelSession)
        fmt = lambda a, msg, **k: dict(index=a['index'], label=a['act'], act=a['act'], code=a['code'], place=None)
        vars(s).update(
            session_id='t', done=False, mode='spectate', ctrl={0: 'ai', 1: 'ai'}, state_version=1, snapshot=snapshot, action_history=[], model0_id='a', model1_id='b',
            rstates={0: None, 1: None}, info=dict(to_play=[seat], num_options=[len(snapshot['actions'])]), use_position_adapter=True, last_human_eval=None,
            obs=dict(actions_=np.zeros((1, 4, 12)), cards_=np.zeros((1, 4, 41)), global_=np.zeros((1, 23))), guard_replaced={0: 0, 1: 0},
            pool=types.SimpleNamespace(infer=lambda *a: (None, np.array(logits, np.float32), 0.25, {}), id_codes={}), db=types.SimpleNamespace(format_action=fmt),
            _sync_active_branch=lambda: None, _save_training_record=lambda: None, _handle_branch_before_step=lambda i: None, get_state_unlocked=lambda: None)

        def advance(i, source='replay'):
            s.action_history.append(i)
            s.done = True
        s._record_step_and_advance = advance
        with mock.patch.object(E, 'SELF_NEGATE_GUARD', guard):
            s._analyze_current_state()
        return s

    def test_off_is_the_plain_argmax(self):
        for act, _ in OWN_CHAIN:
            s = self.session(snap([(0, SURPRISE)], act, *NO), None)
            self.assertEqual((s.current_eval['recommended_index'], s.current_eval['guard_overrode'], s.current_eval['adapter_overrode']), (0, False, False))

    def test_on(self):
        guard = self.from_env('all')
        for seat in (0, 1):
            for act, bad in OWN_CHAIN:
                off = self.session(snap([(seat, FUWA)], act, *NO, p=seat), None, seat=seat).current_eval
                s = self.session(snap([(seat, FUWA)], act, *NO, p=seat), guard, seat=seat)
                ev = s.current_eval
                self.assertEqual((ev['recommended_index'], ev['guard_overrode'], ev['raw_argmax']), (int(bad), bad, 0), act)
                self.assertEqual([a['is_ai_top'] for a in s.current_actions], [not bad, bad])
                self.assertEqual((ev['value_p0'], [c['prob'] for c in ev['top_candidates']]), (off['value_p0'], [c['prob'] for c in off['top_candidates']]))
                self.assertFalse(self.session(snap([(1 - seat, FUWA)], act, *NO, p=seat), guard, seat=seat).current_eval['guard_overrode'])

    def test_nonfinite_logits_fall_back_to_pass(self):
        ev = self.session(snap([(0, FUWA)], use(ASH), use(BOSS), *NO), self.from_env('all'), logits=(9., float('nan'), 1.)).current_eval
        self.assertEqual((ev['recommended_index'], ev['guard_overrode'], ev['eval_valid']), (2, True, False))

    def test_played_moves_are_counted_and_logged(self):
        guard = self.from_env('all')
        for play in ('ai_step', 'run_ai'):
            for top, want in ((1, 1), (0, 0)):
                s = self.session(snap([(top, FUWA)], use(ASH), *NO, p=1), guard, seat=1)
                self.assertEqual(s.guard_replaced, {0: 0, 1: 0})  # 推奨しただけでは数えない
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    getattr(s, play)()
                self.assertEqual((s.action_history, s.guard_replaced), ([want], {0: 0, 1: want}), play)
                self.assertEqual('[self-negate-guard] session=t step=0 seat=1 replaced=1' in out.getvalue(), bool(want))
                with mock.patch.object(self.E, 'SELF_NEGATE_GUARD', guard):
                    self.assertEqual(s._guard_status(0)['replaced'], {'0': 0, '1': None})

    def test_secret_mode_suppresses_opponent_guard_log(self):
        guard = self.from_env('all')
        s = self.session(snap([(1, FUWA)], use(ASH), *NO, p=1), guard, seat=1)
        s.mode, s.ctrl, s.reveal_opponent = 'match', {0: 'human', 1: 'ai'}, False
        with contextlib.redirect_stdout(io.StringIO()) as out:
            s.ai_step()
        self.assertEqual(s.guard_replaced, {0: 0, 1: 1})
        self.assertEqual(out.getvalue(), '')

    def test_recommended_7th_action_appears_in_top_candidates(self):
        guard = self.from_env('all')
        acts = [use(ASH), use(BOSS), use(BOSS), use(BOSS), use(BOSS), use(BOSS), *NO]
        s = self.session(snap([(0, FUWA)], *acts), guard, logits=(9., float('nan'), 8., 7., 6., 5., 4.))
        ev = s.current_eval
        self.assertEqual((ev['recommended_index'], ev['guard_overrode']), (6, True))
        cands = ev['top_candidates']
        self.assertEqual(len(cands), 6)
        self.assertIn(6, [c['index'] for c in cands])
        self.assertTrue(any(c['index'] == 6 and c['is_ai_top'] for c in cands))

    def test_replay_preserves_saved_guard_metadata_and_counts(self):
        guard = self.from_env('all')
        E = self.E
        s = self.session(snap([(0, FUWA)], use(ASH), *NO), None)
        s.saved_guard_status = {'enabled': True, 'scope': 'learner', 'cdb': 'orig-cards.cdb', 'replaced': {'0': 1, '1': 0}}
        s.guard_replaced = {0: 1, 1: 0}
        s._guard_dirty = False
        s.deck0 = s.deck1 = 'Map40B'
        s.seed, s.custom_fixture, s.fixture_draw_count = 1, None, 0
        s.parent_session_id, s.disclosed_review = None, False
        s.active_branch_id = 'main'
        s.branches = {'main': {'action_history': [], 'step_records': [], 'end_info': None, 'branch_step': None}}
        fake_deck = {'ydk': '/dev/null'}
        fake_meta = {'base': '/dev/null', 'head': '/dev/null'}
        with mock.patch.object(E, 'get_deck_entry', return_value=fake_deck), \
             mock.patch.object(E, 'resolve_model', return_value=(None, fake_meta)), \
             mock.patch.object(E, 'file_sha256', return_value='0' * 64), \
             mock.patch.object(E, 'get_environment_hashes', return_value={}):
            with mock.patch.object(E, 'SELF_NEGATE_GUARD', None):
                off_data = s.export_replay()
            self.assertEqual(off_data.get('self_negate_guard'), s.saved_guard_status)
            # Without advancing, re-saving in a different guard-ON config keeps original scope/cdb
            with mock.patch.object(E, 'SELF_NEGATE_GUARD', guard):
                on_unchanged = s.export_replay()
            self.assertEqual(on_unchanged.get('self_negate_guard'), s.saved_guard_status)
            # After a live guard replacement in this session, export reflects live guard + accumulated counts
            s._guard_dirty = True
            s.guard_replaced[0] = 2
            with mock.patch.object(E, 'SELF_NEGATE_GUARD', guard):
                on_dirty = s.export_replay()
            self.assertEqual(on_dirty['self_negate_guard']['scope'], 'all')
            self.assertEqual(on_dirty['self_negate_guard']['replaced'], {'0': 2, '1': 0})

    def test_failed_import_rollback_preserves_guard_state(self):
        from duel_arena import card_db as CDB
        with mock.patch.object(CDB, 'CardDatabase', return_value=None), \
             mock.patch.object(self.E, 'ModelPool', return_value=None):
            from duel_arena import server as S
        mgr = S.ArenaState.__new__(S.ArenaState)
        mgr.lock = threading.RLock()
        mgr.db, mgr.pool = None, None
        saved = {'enabled': True, 'scope': 'learner', 'cdb': 'orig.cdb', 'replaced': {'0': 1, '1': 2}}
        old = types.SimpleNamespace(
            deck0='Map40B', deck1='Map40B', model0_id='a', model1_id='b',
            ctrl={0: 'ai', 1: 'ai'}, mode='review', seed=1, use_position_adapter=True,
            reveal_opponent=True, show_hint=True, action_history=[],
            guard_replaced={0: 1, 1: 2}, saved_guard_status=saved, _guard_dirty=False,
            close=lambda: None,
        )
        mgr.session = old
        created = []

        def fake_duel_session(**kw):
            r = types.SimpleNamespace(
                done=False, guard_replaced={0: 0, 1: 0}, saved_guard_status=None, _guard_dirty=False,
                _record_step_and_advance=lambda i: None, _sync_active_branch=lambda: None,
            )
            created.append(r)
            return r

        with mock.patch.object(S, 'verify_and_import_replay', side_effect=ValueError('bad replay')), \
             mock.patch.object(S, 'DuelSession', side_effect=fake_duel_session):
            with self.assertRaises(ValueError):
                mgr.import_replay({'bad': True})
        self.assertIs(mgr.session, created[0])
        self.assertEqual(mgr.session.guard_replaced, {0: 1, 1: 2})
        self.assertEqual(mgr.session.saved_guard_status, saved)
        self.assertFalse(mgr.session._guard_dirty)


if __name__ == '__main__':
    unittest.main()
