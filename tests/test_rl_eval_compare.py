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
LEARNER = 'SELF_NEGATE_GUARD scope=learner cdb=/x\n'
READY = 'LOG ' + json.dumps(dict(event='eval-worker-ready')) + '\n'


def task(label, kind='battles', task_id='0001-001.json'):
    return json.dumps(dict(event='eval-task', task=task_id, label=label, kind=kind)) + '\n'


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

    def make(self, name, played, model='a', seed=1, guard='learner', opponents=None, log=True, pairs=None, workers=None, **config_over):
        run = self.root / name
        (run / 'evals').mkdir(parents=True)
        hashes = {o: dict(deck=o.title(), base_sha256=f'base-{o}', head_sha256=f'head-{o}') for o in OPPS}
        config = {**dict(seed=seed, start=dict(deck='Yummy', base_sha256=model, head_sha256=model), rl=dict(eval_pairs=pairs),
                         self_opponent=False, opponents={**hashes, **(opponents or {})}), **config_over}
        if config.get('self_opponent') is None:
            config.pop('self_opponent', None)
        (run / 'config.json').write_text(json.dumps(config))
        battles = {o: {k: sum(g['result'].get('outcome') == w for g in gs) for k, w in
                       (('wins', 'win'), ('losses', 'loss'), ('draws', 'draw'))} for o, gs in played.items()}
        (run / 'evals/start.json').write_text(json.dumps(dict(label='start', games=played, battles=battles)))
        if log:
            (run / 'stdout.log').write_text('boot\n' + (f'SELF_NEGATE_GUARD scope={guard} cdb=/x\n' if guard else ''))
        if workers is not None:
            (run / 'eval-queue').mkdir()
            for i, text in enumerate(workers):
                (run / f'eval-queue/worker{i}.out').write_text(text)
        return run

    def build(self, a, b, **kw):
        return C.build([a] if isinstance(a, Path) else a, [b] if isinstance(b, Path) else b, **kw)

    def assertWarns_(self, rep, *words):
        self.assertTrue(any(all(w in x for w in words) for x in rep['warnings']), rep['warnings'])


class ConditionTest(EvalCase):
    def test_clean(self):
        rep = self.build(self.make('a', games(), pairs=4), self.make('b', games(), 'b', pairs=4))
        self.assertEqual(rep['warnings'], [])

    def test_guard_difference(self):
        rep = self.build(self.make('a', games(), guard=None), self.make('b', games(), 'b'))
        self.assertWarns_(rep, 'ガード', 'scope=learner')
        rep = self.build(self.make('c', games(), guard='all'), self.make('d', games(), 'b', guard='learner'))
        self.assertWarns_(rep, 'scope=all', 'scope=learner')

    def test_guard_from_worker_log_and_results(self):
        a, b = (self.make(n, games(), n, guard=None, workers=[LEARNER]) for n in 'ab')
        rep = self.build(a, b)
        self.assertEqual((rep['warnings'], rep['a']['sources'][0]['guard']), ([], 'scope=learner'))
        played = games()
        played['clown'][0]['result']['self_negate_guard'] = dict(scope='learner', replaced={})
        self.assertWarns_(self.build(self.make('c', played), self.make('d', games(), 'b')), 'A c', '混在')

    def test_guard_missing_on_both_sides(self):
        a, b = self.make('a', games(), guard=None), self.make('b', games(), 'b', guard=None)
        rep = self.build(a, b, strict=True)
        for n in 'AB':
            self.assertWarns_(rep, f'{n}: ', '確認できない', '有効化の記録なし')
        self.assertIsNone(rep['comparison'])

    def test_guard_mixed_between_workers(self):
        # 学習本体の stdout.log に記録があっても、評価したワーカーの記録で決める
        a, b = (self.make(n, games(), n, workers=[LEARNER, 'boot\n']) for n in 'ab')
        rep = self.build(a, b)
        self.assertWarns_(rep, 'A a', '混在', 'worker0: scope=learner', 'worker1: 有効化の記録なし')
        self.assertWarns_(rep, 'B b', '混在')
        rep = self.build(*(self.make(n, games(), n, workers=[LEARNER, LEARNER.replace('learner', 'all')]) for n in 'cd'))
        self.assertWarns_(rep, 'A c', '混在', 'scope=all')
        self.assertFalse(any('確認できない' in w for w in rep['warnings']))

    def test_only_workers_that_played_the_evaluation_count(self):
        mine, other = task('start'), task('s0010') + task('start', 'opening')
        good = self.make('a', games(), workers=[LEARNER + READY + mine, READY + other])
        self.assertEqual(self.build(good, self.make('b', games(), 'b'))['warnings'], [])
        # 担当したワーカーの .out が上書きされている、ログが丸ごとない
        (good / 'eval-queue/worker1.jsonl').write_text(mine)
        self.assertWarns_(self.build(good, self.root / 'b'), 'A: ', '確認できない', 'worker1: 不明')
        lost = self.make('c', games(), workers=[LEARNER + READY + mine], async_eval=dict(workers=2))
        self.assertWarns_(self.build(lost, self.root / 'b'), 'A: ', '確認できない', 'worker1: 不明')
        # 同じワーカーの .out に 1 件だけ残り、.jsonl に別タスクが残る（部分上書き）場合も不明を混ぜて警告する
        partial = self.make('d', games(), workers=[LEARNER + READY + task('start', task_id='t1')])
        (partial / 'eval-queue/worker0.jsonl').write_text(task('start', task_id='t1') + task('start', task_id='t2'))
        self.assertWarns_(self.build(partial, self.root / 'b', strict=True), 'A d', '混在', 'worker0: scope=learner / 不明')

    def test_guard_is_not_inherited_by_a_later_process(self):
        a = self.make('a', games(), workers=[LEARNER + READY + task('s0010') + READY + task('start')])
        self.assertEqual(C.load_source(a)['guard'], C.NO_GUARD)

    def test_guard_recorded_in_every_game_is_enough(self):
        played = games()
        for gs in played.values():
            for g in gs:
                g['result']['self_negate_guard'] = dict(scope='learner', replaced={})
        rep = self.build(self.make('a', played, guard=None), self.make('b', games(), 'b'))
        self.assertEqual(rep['warnings'], [])

    def test_guard_differs_between_evaluations_of_one_side(self):
        a = [self.make('a1', games()), self.make('a2', games(), guard='all')]
        self.assertWarns_(self.build(a, self.make('b', games(), 'b')), 'A: ', '評価ごとに違う')

    def test_guard_unknown_without_logs(self):
        self.assertWarns_(self.build(self.make('a', games(), log=False), self.make('b', games(), 'b')), 'ガード', '不明')

    def test_opponent_hashes(self):
        other = dict(clown=dict(deck='Clown', base_sha256='new', head_sha256='head-clown'))
        rep = self.build(self.make('a', games()), self.make('b', games(), 'b', opponents=other))
        self.assertWarns_(rep, 'clown', 'base_sha256')
        self.assertFalse(any('head_sha256' in w for w in rep['warnings']))
        head = dict(clown=dict(deck='Clown', base_sha256='base-clown', head_sha256='new'))
        self.assertWarns_(self.build(self.root / 'a', self.make('c', games(), 'b', opponents=head)), 'clown', 'head_sha256')

    def test_configured_opponent_missing_on_both_sides(self):
        a, b = (self.make(n, games(opps=('clown',)), n) for n in 'ab')
        rep = self.build(a, b, strict=True)
        self.assertWarns_(rep, 'A a', '設定にある相手の結果がない', 'artmage')
        self.assertWarns_(rep, 'B b', '設定にある相手の結果がない', 'artmage')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(C.main(['--a', str(a), '--b', str(b), '--strict']), 1)
        rep = self.build(*(self.make(n, games(), n, self_opponent=True) for n in 'cd'))
        self.assertWarns_(rep, 'A c', '設定にある相手の結果がない', 'self')
        # self_opponent 省略時は既定で有効なので、両側から self が欠けても警告し --strict を止める
        e, f = (self.make(n, games(), n, self_opponent=None) for n in 'ef')
        rep = self.build(e, f, strict=True)
        self.assertWarns_(rep, 'A e', '設定にある相手の結果がない', 'self')
        self.assertWarns_(rep, 'B f', '設定にある相手の結果がない', 'self')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(C.main(['--a', str(e), '--b', str(f), '--strict']), 1)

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

    def test_one_deal_seed_cannot_be_tested(self):
        # 1 配牌シード・6 相手・両先後の 12 局がすべて B の勝ちに転じても、標本は 1 つ
        rep = C.compare_all({(7, f'o{o}', 0, s): ('loss', 'win') for o in range(6) for s in (0, 1)}, 0.05)
        rows = [rep['overall'], *rep['by_seat'].values(), *rep['by_opponent'].values(), *rep['by_opponent_seat'].values()]
        self.assertEqual({r['win_rate']['verdict'] for r in rows}, {'判定不能（配牌シード不足）'})
        self.assertEqual({r['win_rate']['decision_p'] for r in rows}, {None})
        C.stat_table(rep['by_seat'])

    def test_tables_use_the_deal_seed_level(self):
        # 先攻だけ、3 シードで全相手が B に、1 シードで全相手が A に動く（シード単位の z 検定は p = 0.3173）
        rows = {(d, f'o{o:02d}', d, s): (('loss', 'win') if d < 3 else ('win', 'loss')) if s == 0 else ('win', 'win')
                for d in range(4) for o in range(20) for s in (0, 1)}
        w = C.compare_all(rows, 0.05)['by_seat']['先攻']['win_rate']
        self.assertLess(w['p'], 0.001)
        self.assertGreater(w['by_deal_seed']['p'], 0.05)
        self.assertGreaterEqual(w['decision_p'], w['by_deal_seed']['p'])
        self.assertGreaterEqual(w['holm_p'], w['decision_p'])
        self.assertEqual(w['verdict'], '判定不能（有意差なし）')

    def test_few_deal_seeds_are_not_significant_by_the_normal_approximation(self):
        # 2 シードが同じ向きに大きく動くと z は極端になるが、符号の入れ替えは 4 通りしかない
        rows = {(d, f'o{o}', d, 0): ('loss', 'win') if o < 19 + d else ('win', 'win') for d in (0, 1) for o in range(20)}
        w = C.judge_one(C.compare(rows), 0.05)['win_rate']
        self.assertLess(w['by_deal_seed']['p'], 0.001)
        self.assertEqual((w['by_deal_seed']['exact_p'], w['decision_p'], w['verdict']), (0.5, 0.5, '判定不能（有意差なし）'))

    def test_sign_flip_matches_mcnemar_for_single_games(self):
        diffs = [1.0] * 9 + [-1.0] * 2 + [0.0] * 5
        self.assertEqual(C.sign_flip_exact(diffs, list(range(16))), (11, C.mcnemar_exact(9, 2)))
        # ±3 ±1 ±1 のうち、合計の絶対値が 3 以上になるのは 8 通り中 6 通り
        self.assertEqual(C.sign_flip_exact([1, 1, 1, 1, -1], [0, 0, 0, 1, 2]), (3, 0.75))

    def test_consistent_effect_over_many_seeds_is_significant_everywhere(self):
        rows = {(d, o, d, s): ('loss', 'win') if d % 4 else ('win', 'win') for d in range(60) for o in 'xy' for s in (0, 1)}
        rep = C.compare_all(rows, 0.05)
        for r in (rep['overall'], *rep['by_seat'].values(), *rep['by_opponent'].values()):
            self.assertEqual(r['win_rate']['verdict'], 'B が有意に高い')

    def test_holm_counts_untestable_rows(self):
        rows = {k: dict(win_rate=dict(decision_p=p, diff_pt=1)) for k, p in (('a', 0.03), ('b', None))}
        C.judge_family(rows, 0.05)
        self.assertEqual((rows['a']['win_rate']['holm_p'], rows['b']['win_rate']['holm_p']), (0.06, None))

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
        c = self.make('c', games(), 'b', guard='all')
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
