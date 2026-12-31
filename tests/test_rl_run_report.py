"""scripts/rl_run_report.py のテスト。合成した学習ランだけを使う。"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import rl_run_report as R  # noqa: E402

CONFIG = {
    'elf_base_demos': 'demos/base',
    'elf_extra_demos': [{'path': 'demos/r7/split/frozen', 'repeat': 3}],
    'speedup': {'reh_buckets': [128, 176], 'ppo_buckets': [16, 32]},
}


def stamp(second):
    return f'2026-01-01T00:{second // 60:02d}:{second % 60:02d}+09:00'


def batch(names, context, labels, acc, src):
    return dict(rehearsal=names, reh_context_steps=context, reh_steps=float(labels), reh_acc=acc,
                chunk_steps=sum(s[2] for s in src), ppo_steps=sum(s[3] for s in src), src=src)


SHORT = batch(['b1', 'x1#1'], 150, 91, 1.0, [[0, 0, 10, 9], [0, 1, 16, 12]])
LONG = batch(['b2', 'x1'], 200, 121, 1 - 1 / 121, [[1, 0, 17, 15], [1, 1, 12, 12]])


class RunCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / 'exp/run-x'
        self.run_dir.mkdir(parents=True)
        self.index('demos/base', [dict(case_id='b1', ok=True, kind='none', decisions=100, loss_steps=90),
                                  dict(case_id='b2', ok=True, kind='trap', decisions=150, loss_steps=120),
                                  dict(case_id='ng', ok=False, kind='trap', decisions=999, loss_steps=1)])
        self.index('demos/r7/split/frozen', [dict(case_id='x1', ok=True, kind='t2', decisions=50, loss_steps=1)])
        (self.run_dir / 'config.json').write_text(json.dumps(CONFIG))

    def index(self, path, rows):
        d = self.root / path
        d.mkdir(parents=True, exist_ok=True)
        (d / 'train-index.json').write_text(json.dumps(rows))

    def log(self, *rows, tail=''):
        (self.run_dir / 'log.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows) + tail)

    def segment(self, n, rows, tail=''):
        d = self.run_dir / 'segments' / f'{n:04d}'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'minibatches.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows) + tail)

    def start(self, t=0):
        return dict(time_jst=stamp(t), event='start', data=dict(max_length=150), config=CONFIG)

    def seg(self, n, t, updates, seconds, step, fetch, env=0.0, total=None):
        return dict(time_jst=stamp(t), event='segment', segment=n, updates=updates, seconds=seconds, total=total or n * 100,
                    seconds_total=dict(update_step=step, update_fetch=fetch, env_wait=1.0 * n, env_step=env))

    def finished(self):
        self.log(self.start(), dict(time_jst=stamp(10), event='imitation'),
                 dict(time_jst=stamp(50), event='checkpoint', id='start', ok=True, seconds=39.8),
                 self.seg(1, 150, 2, 100, 60, 20, 500), self.seg(2, 200, 2, 50, 61, 21, 900), self.seg(3, 250, 4, 50, 63, 23, 1300),
                 dict(time_jst=stamp(251), event='end', total=300, segments=3))
        for n, rows in ((1, [SHORT, LONG]), (2, [SHORT, LONG]), (3, [SHORT, LONG, SHORT, LONG])):
            self.segment(n, rows)

    def analyze(self):
        return R.analyze(self.run_dir)


class TimeTest(RunCase):
    def test_cumulative_totals_and_first_segment(self):
        self.finished()
        r = self.analyze()
        self.assertTrue(r['complete'])
        self.assertEqual((r['segments'], r['updates'], r['total_steps'], r['segment_seconds']), (3, 8, 300, 200))
        # 累積なので合計は最後の値。初回区間（80 秒）は定常に入らない
        self.assertEqual(r['wall_breakdown']['update_step'], 63)
        self.assertEqual(r['steady']['updates'], 6)
        self.assertAlmostEqual(r['steady']['seconds_per_update'], (3 + 3) / 6)
        self.assertEqual(r['notes'], [])

    def test_worker_seconds_are_not_wall_time(self):
        self.finished()
        r = self.analyze()
        self.assertNotIn('env_step', r['wall_breakdown'])
        self.assertEqual(r['worker_seconds'], {'env_step': 1300})
        self.assertAlmostEqual(r['unaccounted_seconds'], 200 - 63 - 23 - 3)
        self.assertIn('壁時計ではない', R.render(r))

    def test_checkpoint_gap(self):
        self.finished()
        ck = self.analyze()['checkpoints']
        self.assertEqual((ck['gap_seconds'], ck['seconds'], ck['estimated']), (40, 39.8, 0))
        self.assertNotIn('推定値', R.render(self.analyze()))

    def test_recorded_checkpoint_seconds_win_over_the_gap(self):
        # 直前の imitation 行が欠けると、差（320 秒）には保存以外の時間が入る
        self.log(self.start(), dict(time_jst=stamp(320), event='checkpoint', id='start', ok=True, seconds=20))
        r = self.analyze()
        self.assertEqual((r['checkpoints']['seconds'], r['checkpoints']['gap_seconds']), (20, 320))
        self.assertRegex(R.render(r), r'checkpoint 検証・保存（1 回） +20\.0 ')
        self.assertTrue(any('合わない' in n for n in r['notes']))

    def test_missing_checkpoint_seconds_are_marked_as_estimates(self):
        self.log(self.start(), dict(time_jst=stamp(30), event='checkpoint', id='start', ok=True),
                 dict(time_jst=stamp(50), event='checkpoint', id='s1', ok=True, seconds=0))
        r = self.analyze()
        self.assertEqual((r['checkpoints']['seconds'], r['checkpoints']['estimated']), (30, 1))
        self.assertEqual([c['estimated'] for c in r['checkpoints']['rows']], [True, False])
        self.assertIn('1 回は直前イベントとの差による推定値', R.render(r))
        self.assertIn('推定を含む', R.render_comparison([r, r]))

    def test_unknown_checkpoint_time_is_not_shown_as_zero_estimate(self):
        self.log(dict(event='checkpoint', id='start', ok=True))
        r = self.analyze()
        comp = R.render_comparison([r, r])
        self.assertIn('-（時間不明）', comp)
        self.assertNotIn('0（推定を含む）', comp)

    def test_restart_excludes_each_first_segment(self):
        self.log(self.start(), self.seg(1, 100, 2, 100, 80, 0), self.seg(2, 150, 2, 50, 82, 0),
                 self.start(160), self.seg(3, 260, 2, 100, 90, 0), self.seg(4, 300, 2, 50, 94, 0))
        r = self.analyze()
        self.assertFalse(r['complete'])
        self.assertEqual((r['starts'], r['steady']['segments'], r['steady']['updates']), (2, 2, 4))
        self.assertAlmostEqual(r['steady']['seconds_per_update'], (2 + 4) / 4)
        self.assertEqual(r['wall_breakdown']['update_step'], 82 + 94)

    def test_decreasing_totals_without_start(self):
        self.log(self.start(), self.seg(1, 100, 2, 100, 80, 0), self.seg(2, 150, 2, 50, 82, 0), self.seg(3, 200, 2, 50, 30, 0))
        r = self.analyze()
        self.assertEqual((r['steady']['segments'], r['steady']['updates']), (1, 2))
        self.assertAlmostEqual(r['steady']['seconds_per_update'], 1.0)
        self.assertTrue(any('減った' in n for n in r['notes']))

    def test_restart_after_end_is_incomplete(self):
        self.log(self.start(), dict(time_jst=stamp(5), event='end', total=0), self.start(10))
        self.assertFalse(self.analyze()['complete'])


class FillTest(RunCase):
    def test_shapes_and_fill(self):
        self.finished()
        b = self.analyze()['minibatches']
        # 復習: 128×2 と、最長の手本（150）×2。PPO: 16×2 と 32×2
        self.assertEqual([(s['length'], s['sequences'], s['count'], s['share']) for s in b['rehearsal']['shapes']],
                         [(128, 2, 4, 0.5), (150, 2, 4, 0.5)])
        self.assertEqual(b['rehearsal']['allocated_cells'], 4 * (256 + 300))
        self.assertAlmostEqual(b['rehearsal']['fill_rate'], (150 + 200) / 556)
        self.assertEqual([(s['length'], s['count']) for s in b['ppo']['shapes']], [(16, 4), (32, 4)])
        self.assertAlmostEqual(b['ppo']['fill_rate'], (26 + 29) / (32 + 64))
        self.assertAlmostEqual(b['ppo']['loss_fill_rate'], (21 + 27) / 96)

    def test_compact_update_is_noted(self):
        self.finished()
        noted = lambda: [x for x in self.analyze()['notes'] if 'compact_update' in x]
        self.assertEqual(noted(), [])
        cfg = dict(CONFIG, speedup=dict(CONFIG['speedup'], compact_update=dict(actions=[32])))
        (self.run_dir / 'config.json').write_text(json.dumps(cfg))
        self.assertEqual(len(noted()), 1)

    def test_changed_index_is_not_trusted(self):
        self.finished()
        self.index('demos/base', [dict(case_id='b1', ok=True, kind='none', decisions=101, loss_steps=90),
                                  dict(case_id='b2', ok=True, kind='trap', decisions=150, loss_steps=120)])
        r = self.analyze()
        self.assertEqual(r['minibatches']['rehearsal']['unknown_shape_batches'], 4)
        self.assertAlmostEqual(r['minibatches']['rehearsal']['fill_rate'], 200 / 300)
        self.assertTrue(any('合わない' in n for n in r['notes']))

    def test_update_without_rehearsal_or_src(self):
        self.log(self.start(), self.seg(1, 100, 1, 10, 1, 0))
        self.segment(1, [dict(rehearsal=[], rehearsal_kind='none', chunk_steps=20, ppo_steps=18, reh_context_steps=0)])
        b = self.analyze()['minibatches']
        self.assertEqual((b['no_rehearsal_updates'], b['rehearsal']['batches'], b['ppo']['allocated_cells']), (1, 0, 32))


class CategoryTest(RunCase):
    def test_draws_labels_weight_and_copies(self):
        self.finished()
        cats = {c['category']: c for c in self.analyze()['minibatches']['categories']}
        self.assertEqual(set(cats), {'base:none', 'base:trap', 'r7/split'})
        x = cats['r7/split']
        self.assertEqual((x['unique_cases'], x['repeat'], x['sequences']), (1, 3, 3))
        self.assertEqual((x['draws'], x['original_draws'], x['copy_draws'], x['distinct_cases_drawn']), (8, 4, 4, 1))
        self.assertEqual(x['labels'], 8)
        self.assertAlmostEqual(x['draw_share'], 0.5)
        self.assertAlmostEqual(x['expected_draw_share'], 3 / 5)
        # 抽選の半分を占めても、損失の重みは 1% ほど
        self.assertAlmostEqual(x['batch_weight'], (1 / 91 + 1 / 121) / 2)
        self.assertAlmostEqual(sum(c['batch_weight'] for c in cats.values()), 1)

    def test_miss_bounds(self):
        self.finished()
        b = self.analyze()['minibatches']
        cats = {c['category']: c for c in b['categories']}
        self.assertEqual((b['misses'], b['labels']), (4, 4 * (91 + 121)))
        self.assertEqual(cats['base:none']['miss_rate_high'], 0)
        self.assertEqual((cats['r7/split']['miss_rate_low'], cats['r7/split']['miss_rate_high']), (0, 0.5))
        self.assertAlmostEqual(cats['base:trap']['miss_rate_high'], 1 / 120)

    def regress(self, rows):
        fit = R.MissRegression()
        for x, y in rows:
            fit.add(x, y)
        return fit.solve(iter(rows))

    def test_regression_standard_error(self):
        # 1 カテゴリなら、傾き = Σxy/Σx²、頑健な分散 = Σx²e²/(Σx²)²
        rows = [({'a': 1}, 1), ({'a': 2}, 1), ({'a': 3}, 5)]
        beta, xx = 18 / 14, 14
        want = sum(x['a'] ** 2 * (y - beta * x['a']) ** 2 for x, y in rows) ** 0.5 / xx
        got = self.regress(rows)['a']
        self.assertAlmostEqual(got[0], beta)
        self.assertAlmostEqual(got[1], want)

    def test_batches_are_not_kept_in_memory(self):
        def peak(n):
            self.log(self.start(), self.seg(1, 100, n, 100, 80, 0))
            self.segment(1, [SHORT, LONG] * (n // 2))
            tracemalloc.start()
            try:
                self.assertEqual(self.analyze()['minibatches']['misses'], n // 2)
                return tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        peak(20)  # 初回だけの確保を除く
        self.assertLess(peak(6000) - peak(200), 100_000)

    def test_excluded_batches_are_reported(self):
        self.finished()
        self.assertTrue(self.analyze()['minibatches']['categories_complete'])
        self.assertNotIn('完全集計ではない', R.render(self.analyze()))
        # 索引にない手本 z1 と組んだ b1 のバッチだけにミスがある。残りのバッチだけなら base:none のミス率は 0%
        self.segment(3, [SHORT, LONG, SHORT, batch(['b1', 'z1'], 150, 91, 1 - 5 / 91, [[0, 0, 10, 9]])])
        r = self.analyze()
        b, text = r['minibatches'], R.render(r)
        want = dict(target_batches=8, counted_batches=7, excluded_batches=1, coverage=7 / 8)
        self.assertEqual((b['label_coverage'], b['miss_coverage'], b['categories_complete']), (want, want, False))
        none = next(c for c in b['categories'] if c['category'] == 'base:none')
        self.assertEqual(none['miss_rate_high'], 0)
        self.assertEqual(none['miss_coverage'], dict(target_batches=5, counted_batches=4, excluded_batches=1, coverage=0.8))
        self.assertIn('完全集計ではない', text)
        self.assertIn('復習 8 バッチのうち 7、除外 1、カバー率 87.50%', text)
        self.assertIn('4/5（80.0%・除外1）', text)
        self.assertIn('100.0%', text)

    def test_missing_accuracy_lowers_only_the_miss_coverage(self):
        self.finished()
        self.segment(3, [SHORT, LONG, SHORT, {k: v for k, v in LONG.items() if k != 'reh_acc'}])
        b = self.analyze()['minibatches']
        self.assertEqual((b['label_coverage']['excluded_batches'], b['miss_coverage']['excluded_batches']), (0, 1))
        self.assertFalse(b['categories_complete'])

    def test_regression_recovers_rates(self):
        rows = [({'a': 100, 'b': n}, 10 + n) for n in (1, 2, 3)] + [({'a': 50}, 5)]
        got = self.regress(rows)
        self.assertAlmostEqual(got['a'][0], 0.1)
        self.assertAlmostEqual(got['b'][0], 1.0)
        self.assertAlmostEqual(got['b'][1], 0.0, places=6)
        self.assertEqual(self.regress([({'a': 1, 'b': 1}, 1)] * 5), {})  # 分離できない

    def test_missing_index(self):
        self.finished()
        (self.root / 'demos/r7/split/frozen/train-index.json').unlink()
        r = self.analyze()
        cats = {c['category']: c for c in r['minibatches']['categories']}
        self.assertEqual(cats['索引なし:x1']['draws'], 8)
        self.assertIsNone(cats['base:none']['batch_weight'])
        self.assertEqual(r['minibatches']['rehearsal']['unknown_shape_batches'], 8)
        self.assertTrue(any('索引を読めない' in n for n in r['notes']))
        R.render(r)

    def test_colliding_names_use_full_path(self):
        self.assertEqual(R.short_names(['p/cf/t1/a/frozen_x', 'q/m/n', 'r/m/n']),
                         {'p/cf/t1/a/frozen_x': 'cf/t1/a', 'q/m/n': 'q/m/n', 'r/m/n': 'r/m/n'})


class IncompleteTest(RunCase):
    def test_running_with_missing_and_torn_files(self):
        self.log(self.start(), self.seg(1, 100, 2, 100, 80, 0), self.seg(2, 150, 2, 50, 82, 0), self.seg(3, 200, 3, 50, 85, 0),
                 tail='{"event": "segm')
        self.segment(1, [SHORT, LONG])
        self.segment(3, [SHORT, LONG])
        self.segment(4, [SHORT], tail='{"rehearsal": ["b1"')
        r = self.analyze()
        b = r['minibatches']
        self.assertFalse(r['complete'])
        self.assertEqual(b['missing_segments'], [2])
        self.assertEqual(b['short_segments'], [dict(segment=3, rows=2, expected=3)])
        self.assertEqual(b['unlogged_segments'], {4: 1})
        self.assertEqual(sum('書きかけ' in n for n in r['notes']), 2)
        self.assertIn('未完了', R.render(r))

    def test_renumbered_segments_are_summed(self):
        # 同じフォルダで再開して番号を振り直すと、minibatches.jsonl に 2 回分が追記される
        self.log(self.start(), self.seg(1, 100, 1, 100, 80, 0), self.start(150), self.seg(1, 250, 1, 100, 70, 0))
        self.segment(1, [SHORT, LONG])
        r = self.analyze()
        self.assertEqual((r['minibatches']['short_segments'], r['updates'], r['minibatches']['updates']), ([], 2, 2))
        self.assertFalse(any('行数が合わない' in n for n in r['notes']))
        self.assertTrue(any('複数回' in n for n in r['notes']))
        self.segment(1, [SHORT])
        b = self.analyze()['minibatches']
        self.assertEqual(b['short_segments'], [dict(segment=1, rows=1, expected=2)])
        self.assertEqual((b['unread_updates'], b['categories_complete']), (1, False))

    def test_only_started(self):
        self.log(self.start())
        r = self.analyze()
        self.assertIsNone(r['steady']['seconds_per_update'])
        self.assertIn('未完了', R.render(r))

    def test_corrupt_middle_line(self):
        self.finished()
        path = self.run_dir / 'segments/0002/minibatches.jsonl'
        path.write_text('{broken\n' + path.read_text())
        r = self.analyze()
        self.assertEqual(r['minibatches']['updates'], 8)
        self.assertTrue(any('壊れた行 1 行' in n for n in r['notes']))

    def test_config_falls_back_to_the_start_event(self):
        self.finished()
        (self.run_dir / 'config.json').unlink()
        self.assertAlmostEqual(self.analyze()['minibatches']['rehearsal']['fill_rate'], 350 / 556)


class CliTest(RunCase):
    def call(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(R.main([str(a) for a in args]), 0)
        return out.getvalue()

    def test_json_and_comparison(self):
        self.finished()
        runs = json.loads(self.call(self.run_dir, '--json'))['runs']
        self.assertEqual(runs[0]['run'], 'run-x')
        self.assertIn('+0.0%', self.call(self.run_dir, self.run_dir))

    def test_rejects_other_folders(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            R.main([str(self.root)])



class FocusedRehearsalTest(RunCase):
    """ppo_batch.extra_per_batch（scripts/rl_focus.py）のあるランの集計。"""
    def setUp(self):
        super().setUp()
        self.set_batch(extra_per_batch=1)

    def set_batch(self, **more):
        cfg = dict(CONFIG, ppo_batch=dict(chunks=2, rehearsal_items=1, rehearsal_lambda=3.75, **more))
        (self.run_dir / 'config.json').write_text(json.dumps(cfg))

    def by_category(self, b, key):
        return {c['category']: c[key] for c in b['categories']}

    def test_draw_share_and_weight(self):
        self.finished()
        b = self.analyze()['minibatches']
        # 2 本中 1 本が追加手本。通常手本は 2 本が半分ずつを分ける（repeat 3 は期待抽選比に効かない）
        self.assertEqual(self.by_category(b, 'expected_draw_share'), {'base:none': 0.25, 'base:trap': 0.25, 'r7/split': 0.5})
        g = b['extra_demos']
        self.assertEqual((g['expected_draw_share'], g['draw_share'], g['draws'], g['labels']), (0.5, 0.5, 8, 8))
        self.assertAlmostEqual(g['batch_weight'], (1 / 91 + 1 / 121) / 2)
        self.assertAlmostEqual(g['label_share'], 2 / (91 + 121))
        self.assertEqual(b['focused_rehearsal'], dict(batch=2, extra_per_batch=1, batches=8, as_configured=8, unclassified=0, mismatched=0))
        text = R.render(self.analyze())
        self.assertIn('設定どおりのバッチ 8/8', text)
        self.assertEqual(self.analyze()['notes'], [])

    def test_wrong_and_unclassified_batches_are_reported(self):
        self.finished()
        self.segment(3, [SHORT, batch(['b1', 'b2'], 250, 210, 1.0, [[0, 0, 10, 9]]), batch(['b1', '??'], 150, 91, 1.0, [[0, 0, 10, 9]]), LONG])
        r = self.analyze()
        f = r['minibatches']['focused_rehearsal']
        self.assertEqual((f['batches'], f['as_configured'], f['mismatched'], f['unclassified']), (8, 6, 1, 1))
        self.assertTrue(any('違う復習バッチ 1 件' in n for n in r['notes']))
        self.assertTrue(any('確かめられない復習バッチ 1 件' in n for n in r['notes']))

    def test_uniform_runs_keep_the_pool_share(self):
        for more in ({}, dict(extra_per_batch=0)):
            self.set_batch(**more)
            self.finished()
            b = self.analyze()['minibatches']
            self.assertIsNone(b['focused_rehearsal'])
            self.assertAlmostEqual(b['extra_demos']['expected_draw_share'], 3 / 5)
            self.assertNotIn('重点学習', R.render(self.analyze()))

    def test_bad_setting_is_noted(self):
        self.set_batch(extra_per_batch=9)
        self.finished()
        r = self.analyze()
        self.assertIsNone(r['minibatches']['focused_rehearsal'])
        self.assertTrue(any('重点学習の設定を読めない' in n for n in r['notes']))

    def test_train_split_validation_uses_validation_index(self):
        val_rows = [dict(case_id='vb1', decisions=100, loss_steps=90, family='none')]
        (self.root / 'demos/base/validation-index.json').write_text(json.dumps(val_rows))
        cfg = dict(CONFIG, train_split='validation', ppo_batch=dict(chunks=2, rehearsal_items=1, rehearsal_lambda=3.75, extra_per_batch=1))
        (self.run_dir / 'config.json').write_text(json.dumps(cfg))
        for p in (self.run_dir / 'segments').glob('*'):
            import shutil
            shutil.rmtree(p)
        self.segment(1, [batch(['vb1', 'x1'], 150, 91, 1.0, [[0, 0, 10, 9]])])
        r = self.analyze()
        f = r['minibatches']['focused_rehearsal']
        self.assertEqual((f['batches'], f['as_configured'], f['unclassified'], f['mismatched']), (1, 1, 0, 0))


if __name__ == '__main__':
    unittest.main()
