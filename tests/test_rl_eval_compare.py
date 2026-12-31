"""scripts/rl_eval_compare.py のテスト。合成した評価だけを使う。"""
import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import rl_eval_compare as C  # noqa: E402

OPPS = ('clown', 'artmage')


def game(opp, pair, seat, outcome, seed=None, **over):
    return dict(dict(name=f'start-{opp}-{pair:02d}-{seat}', pair=pair, seed=1000 + pair if seed is None else seed, candidate_seat=seat,
                     result=dict(kind='natural', outcome=outcome), error=None), **over)


def games(pairs=4, outcome=lambda opp, pair, seat: 'win', opps=OPPS):
    return {o: [game(o, p, s, outcome(o, p, s)) for p in range(pairs) for s in (0, 1)] for o in opps}


class EvalCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, name, played, model='a', seed=1, guard=None, opponents=None, log=True, pairs=None):
        run = self.root / name
        (run / 'evals').mkdir(parents=True)
        hashes = {o: dict(deck=o.title(), base_sha256=f'base-{o}', head_sha256=f'head-{o}') for o in OPPS}
        config = dict(seed=seed, start=dict(deck='Yummy', base_sha256=model, head_sha256=model), rl=dict(eval_pairs=pairs),
                      opponents={**hashes, **(opponents or {})})
        (run / 'config.json').write_text(json.dumps(config))
        battles = {o: {k: sum(g['result'].get('outcome') == w for g in gs) for k, w in
                       (('wins', 'win'), ('losses', 'loss'), ('draws', 'draw'))} for o, gs in played.items()}
        (run / 'evals/start.json').write_text(json.dumps(dict(label='start', games=played, battles=battles)))
        if log:
            (run / 'stdout.log').write_text('boot\n' + (f'SELF_NEGATE_GUARD scope={guard} cdb=/x\n' if guard else ''))
        return run

    def build(self, a, b, **kw):
        return C.build([a] if isinstance(a, Path) else a, [b] if isinstance(b, Path) else b, **kw)

    def assertWarns_(self, rep, *words):
        self.assertTrue(any(all(w in x for w in words) for x in rep['warnings']), rep['warnings'])


class ConditionTest(EvalCase):
    def test_clean(self):
        rep = self.build(self.make('a', games(), pairs=4), self.make('b', games(), 'b', pairs=4))
        self.assertEqual(rep['warnings'], [])
        self.assertTrue(any('有効化の記録なし' in n for n in rep['notes']))

    def test_guard_difference(self):
        rep = self.build(self.make('a', games()), self.make('b', games(), 'b', guard='learner'))
        self.assertWarns_(rep, 'ガード', 'scope=learner')
        rep = self.build(self.make('c', games(), guard='all'), self.make('d', games(), 'b', guard='learner'))
        self.assertWarns_(rep, 'scope=all', 'scope=learner')

    def test_guard_from_worker_log_and_results(self):
        a, b = self.make('a', games()), self.make('b', games(), 'b')
        for run in (a, b):
            (run / 'eval-queue').mkdir()
            (run / 'eval-queue/worker0.out').write_text('SELF_NEGATE_GUARD scope=learner cdb=/x\n')
        rep = self.build(a, b)
        self.assertEqual((rep['warnings'], rep['a']['sources'][0]['guard']), ([], 'scope=learner'))
        played = games()
        played['clown'][0]['result']['self_negate_guard'] = dict(scope='learner', replaced={})
        self.assertWarns_(self.build(self.make('c', played), self.make('d', games(), 'b')), 'ガード')

    def test_guard_unknown_without_logs(self):
        self.assertWarns_(self.build(self.make('a', games(), log=False), self.make('b', games(), 'b')), 'ガード', '不明')

    def test_opponent_hashes(self):
        other = dict(clown=dict(deck='Clown', base_sha256='new', head_sha256='head-clown'))
        rep = self.build(self.make('a', games()), self.make('b', games(), 'b', opponents=other))
        self.assertWarns_(rep, 'clown', 'base_sha256')
        self.assertFalse(any('head_sha256' in w for w in rep['warnings']))
        head = dict(clown=dict(deck='Clown', base_sha256='base-clown', head_sha256='new'))
        self.assertWarns_(self.build(self.root / 'a', self.make('c', games(), 'b', opponents=head)), 'clown', 'head_sha256')

    def test_opponent_list_and_missing_hash(self):
        rep = self.build(self.make('a', games()), self.make('b', games(opps=('clown', 'lddm')), 'b'))
        self.assertWarns_(rep, '相手一覧が違う', 'artmage', 'lddm')
        self.assertWarns_(rep, 'lddm', 'モデルハッシュがない')
        self.assertEqual(set(rep['comparison']['by_opponent']), {'clown'})

    def test_model_mix_same_model_and_seed(self):
        a1, b1 = self.make('a1', games()), self.make('b1', games(), 'a', seed=2)
        rep = self.build(a1, b1)
        self.assertWarns_(rep, '同じモデル')
        self.assertWarns_(rep, '評価シードが違う')
        self.assertWarns_(self.build([a1, self.make('a2', games(), 'z')], b1), '違うモデルが混ざっている')

    def test_checkpoint_label_model(self):
        a = self.make('a', games())
        row = dict(event='checkpoint', id='s0010', base_sha256='ck', head_sha256='h')
        (a / 'log.jsonl').write_text(json.dumps(row) + '\n')
        (a / 'evals/s0010.json').write_text(json.dumps(dict(label='s0010', games=games())))
        with self.assertRaisesRegex(ValueError, '2 個'):
            self.build(a, a)
        self.assertEqual(C.load_source(a / 'evals/s0010.json')['model'], 'ck:h')

    def test_bare_json(self):
        path = self.root / 'x.json'
        path.write_text(json.dumps(dict(games=games())))
        self.assertWarns_(self.build(path, self.make('b', games(), 'b')), 'config.json がなく')


class KeyTest(EvalCase):
    def test_one_sided(self):
        played = games()
        played['clown'].pop()
        rep = self.build(self.make('a', games(), pairs=4), self.make('b', played, 'b', pairs=4))
        self.assertWarns_(rep, 'A だけにある配牌キーが 1 件', 'clown')
        self.assertWarns_(rep, 'B b', '片方しかない')
        self.assertEqual(rep['comparison']['overall']['n'], 15)

    def test_missing_on_both_sides(self):
        rep = self.build(self.make('a', games(3), pairs=4), self.make('b', games(3), 'b', pairs=4))
        self.assertWarns_(rep, '3 組', '4 組')

    def test_duplicates_are_dropped(self):
        played = games()
        played['clown'].append(game('clown', 0, 0, 'loss'))
        rep = self.build(self.make('a', played), self.make('b', games(), 'b'))
        self.assertWarns_(rep, '重複した配牌キーが 1 件')
        self.assertEqual(rep['comparison']['overall']['n'], 15)
        a = self.make('c', games())
        self.assertIsNone(self.build([a, a], self.make('d', games(), 'b'))['comparison']['overall'])

    def test_different_deal_seed_is_not_matched(self):
        played = games()
        played['clown'][0]['seed'] = 5
        rep = self.build(self.make('a', games()), self.make('b', played, 'b'))
        self.assertWarns_(rep, 'A だけ')
        self.assertWarns_(rep, 'B だけ')
        self.assertEqual(rep['matched_games'], 15)

    def test_missing_key_field(self):
        played = games()
        played['clown'][0]['pair'] = None
        self.assertWarns_(self.build(self.make('a', played), self.make('b', games(), 'b')), '配牌キーが欠けた')

    def test_abnormal_game_drops_the_seat_pair(self):
        for i, over in enumerate((dict(error='boom', result=dict()), dict(result=dict(kind='timeout', outcome=None)))):
            played = games()
            played['clown'][0].update(over)
            rep = self.build(self.make(f'a{i}', played), self.make(f'b{i}', games(), 'b'))
            self.assertWarns_(rep, '異常終了', '1 局')
            self.assertEqual(rep['comparison']['by_opponent']['clown']['n'], 6)

    def test_summary_mismatch(self):
        a = self.make('a', games())
        d = json.loads((a / 'evals/start.json').read_text())
        d['battles']['clown']['wins'] -= 1
        (a / 'evals/start.json').write_text(json.dumps(d))
        self.assertWarns_(self.build(a, self.make('b', games(), 'b')), '集計値')

    def test_self_is_separate(self):
        opps = (*OPPS, 'self')
        lose_self = games(outcome=lambda o, p, s: 'loss' if o == 'self' else 'win', opps=opps)
        rep = self.build(self.make('a', games(opps=opps)), self.make('b', lose_self, 'b'))
        c = rep['comparison']
        self.assertEqual((rep['warnings'], c['overall']['n'], c['overall']['win_rate']['diff_pt']), ([], 16, 0))
        self.assertEqual((c['self_play']['n'], c['self_play']['win_rate']['diff_pt']), (8, -100))
        self.assertNotIn('self', c['by_opponent'])


class StatsTest(unittest.TestCase):
    def test_paired_statistics(self):
        rows = [('win', 'loss')] * 30 + [('loss', 'win')] * 50 + [('win', 'win')] * 20
        r = C.compare({(i, 'x', 0, 0): v for i, v in enumerate(rows)})
        w = r['win_rate']
        se = math.sqrt((0.8 - 0.04) / 100)
        self.assertEqual((r['a_win_b_loss'], r['a_loss_b_win'], w['test']), (30, 50, 'z'))
        self.assertAlmostEqual(w['diff_pt'], 20)
        self.assertAlmostEqual(w['se_pt'], 100 * se)
        self.assertAlmostEqual(w['z'], 0.2 / se)
        self.assertAlmostEqual(w['p'], math.erfc(0.2 / se / math.sqrt(2)))

    def test_win_and_score_rates_differ_with_draws(self):
        r = C.compare({(0, 'x', 0, 0): ('win', 'draw'), (1, 'x', 1, 0): ('loss', 'draw'), (2, 'x', 2, 0): ('draw', 'draw')})
        self.assertAlmostEqual(r['win_rate']['diff_pt'], -100 / 3)
        self.assertAlmostEqual(r['score_rate']['diff_pt'], 0)
        self.assertAlmostEqual(r['score_rate']['b'], 0.5)
        self.assertEqual((r['a_win_b_loss'], r['a_loss_b_win'], r['discordant_with_draw']), (0, 0, 2))

    def test_exact_mcnemar(self):
        self.assertAlmostEqual(C.mcnemar_exact(5, 0), 0.0625)
        self.assertEqual((C.mcnemar_exact(0, 0), C.mcnemar_exact(3, 3)), (1.0, 1.0))
        self.assertLess(C.mcnemar_exact(0, 3000), 1e-300)

    def test_constant_difference_uses_the_exact_test(self):
        r = C.judge_one(C.compare({(i, 'x', i, 0): ('loss', 'win') for i in range(5)}), 0.05)
        self.assertIsNone(r['win_rate']['p'])
        self.assertEqual(r['win_rate']['verdict'], '判定不能（有意差なし）')
        r = C.judge_one(C.compare({(i, 'x', i, 0): ('loss', 'win') for i in range(30)}), 0.05)
        self.assertEqual(r['win_rate']['verdict'], 'B が有意に高い')

    def test_correlated_deals_are_not_significant(self):
        # 4 つの配牌で全局がそろって動く。局を独立とみなすと有意だが、配牌単位では有意でない
        rows = {(s, f'o{o}', s, 0): ('loss', 'win') if s < 3 else ('win', 'loss') for s in range(4) for o in range(20)}
        w = C.judge_one(C.compare(rows), 0.05)['win_rate']
        self.assertLess(w['p'], 0.001)
        self.assertGreater(w['by_deal_seed']['p'], 0.05)
        self.assertEqual(w['verdict'], '判定不能（有意差なし）')

    def test_holm(self):
        rows = {k: dict(win_rate=dict(decision_p=p, diff_pt=-1)) for k, p in (('a', 0.01), ('b', 0.03), ('c', 0.04))}
        C.judge_family(rows, 0.05)
        self.assertEqual([round(rows[k]['win_rate']['holm_p'], 6) for k in 'abc'], [0.03, 0.06, 0.06])
        self.assertEqual([rows[k]['win_rate']['verdict'] for k in 'abc'], ['A が有意に高い'] + ['判定不能（有意差なし）'] * 2)


class CliTest(EvalCase):
    def call(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = C.main([str(a) for a in args])
        return code, out.getvalue()

    def test_strict_stops_only_on_warnings(self):
        a, b = self.make('a', games()), self.make('b', games(), 'b')
        code, text = self.call('--a', a, '--b', b, '--strict')
        self.assertEqual(code, 0)
        self.assertIn('判定不能（有意差なし）', text)
        c = self.make('c', games(), 'b', guard='learner')
        self.assertEqual(self.call('--a', a, '--b', c)[0], 0)
        code, text = self.call('--a', a, '--b', c, '--strict')
        self.assertEqual(code, 1)
        self.assertIn('比較せずに停止', text)
        self.assertNotIn('=== 全体', text)

    def test_json(self):
        a, b = self.make('a', games()), self.make('b', games(outcome=lambda o, p, s: 'loss'), 'b')
        code, text = self.call('--a', a, '--b', b, '--json')
        rep = json.loads(text)
        self.assertEqual((code, rep['comparison']['overall']['win_rate']['diff_pt']), (0, -100))
        self.assertEqual(set(rep['comparison']['by_seat']), {'先攻', '後攻'})
        c = self.make('c', games(), 'b', guard='all')
        code, text = self.call('--a', a, '--b', c, '--json', '--strict')
        self.assertEqual((code, json.loads(text)['comparison']), (1, None))

    def test_no_common_deals(self):
        played = {o: [dict(g, seed=g['seed'] + 99) for g in gs] for o, gs in games().items()}
        code, text = self.call('--a', self.make('a', games()), '--b', self.make('b', played, 'b'))
        self.assertEqual(code, 0)
        self.assertIn('共通の配牌がなく、判定不能', text)

    def test_bad_path(self):
        with self.assertRaises(SystemExit) as e, contextlib.redirect_stderr(io.StringIO()):
            self.call('--a', self.root, '--b', self.root)
        self.assertEqual(e.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
