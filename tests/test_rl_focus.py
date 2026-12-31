"""scripts/rl_focus.py（重点学習: 復習バッチの k 本を必ず追加手本から引く）のテスト。

CI とホスト（標準ライブラリだけ）: python3 scripts/run_ci_tests.py test_rl_focus
numpy の乱数器と実物の elf_train.py の DemoSampler を使う分（NumpyTest）は、numpy のある環境で:
  python -m unittest tests.test_rl_focus
実物の ElfTrainer・更新・チェックポイント検査を通す確認は tests/check_rl_focus_trainer.py（CPU コンテナ）。
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rl_focus as F  # noqa: E402
import rl_parallel as RP  # noqa: E402
import rl_speedup as SP  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

ELF_TRAIN = Path(os.environ.get('YGO_ASSET_ROOT', REPO)) / 'experiments/elfnotes-rl-20261114/code/elf_train.py'
BASE, EXTRA = 40, 9  # 模擬の手本数（追加は固有 5 本、repeat 込みで 9 列）


class FakeRng:
    """numpy の Generator の代わり（CI に numpy がない）。使う機能は integers と bit_generator.state だけ。"""
    def __init__(self, seed=0):
        self.r, self.bit_generator = random.Random(seed), self

    def integers(self, low, high, size):
        return [self.r.randrange(low, high) for _ in range(size)]

    @property
    def state(self):
        v, internal, gauss = self.r.getstate()
        return [v, list(internal), gauss]

    @state.setter
    def state(self, s):
        self.r.setstate((s[0], tuple(s[1]), s[2]))


# elf_train.py と同じ形の小さな学習コード。接続点の呼ばれ方（モジュール変数、順番）をそろえる
TRAINER = '''
PPO_BATCH = CFG.get('ppo_batch')
BATCH_STEP = SP.make_update_step(M, 3.75) if PPO_BATCH else None

def demo_rows(split):
    return [dict(case_id=f'{split}-b{i}') for i in range(BASE)]

def load_demos():
    names = [r['case_id'] for r in demo_rows(CFG.get('train_split', 'train'))] + EXTRA_NAMES
    return [dict(labels=[0]) for _ in names], names

class DemoSampler:
    def __init__(self, n, seed):
        self.n, self.rng, self.queue = n, RNG(seed), []
    def next(self):
        return ('demo', tuple(int(x) for x in self.rng.integers(0, self.n, 2)))

class ElfTrainer:
    def __init__(self, seed):
        self.seqs, self.seq_names = load_demos()
        self.data_stats = dict(sequences=len(self.seqs))
        self.sampler = DemoSampler(len(self.seqs), seed + 1)
    def sampler_state(self):
        return dict(rng=self.sampler.rng.bit_generator.state, existing_rng=None, queue=[])
    def restore_sampler(self, state):
        s = DemoSampler(len(self.seqs), 0)
        s.rng.bit_generator.state = state['rng']
        return s
    def update_batched(self, steps):
        return [[i for _ in range(PPO_BATCH.get('rehearsal_items', 1)) for i in self.sampler.next()[1]] for _ in range(steps)]

UNPATCHED = ElfTrainer
if CFG.get('speedup', {}).get('parallel_games'):
    V.collect_segment = RP.make_collect_segment(V, 2, None, {}, {})
'''
EXTRA_NAMES = ['x0', 'x0#1', 'x1', 'x1#1', 'x2', 'x2#1', 'x3', 'x3#1', 'x4']


def config(k=None, items=2, **more):
    batch = dict(chunks=8, rehearsal_every=1, rehearsal_items=items, rehearsal_lambda=3.75)
    if k is not None:
        batch['extra_per_batch'] = k
    return dict(dict(ppo_batch=batch, speedup=dict(single_vjp=True, parallel_games=32)), **more)


def trainer_module(cfg, extra=EXTRA_NAMES, rng=FakeRng, base=BASE):
    g = dict(__name__='fake_elf_train', CFG=cfg, SP=SP, RP=RP, M=types.SimpleNamespace(CONFIG={}), V=types.SimpleNamespace(),
             BASE=base, EXTRA_NAMES=list(extra), RNG=rng, np=types.SimpleNamespace(random=types.SimpleNamespace(default_rng=rng)))
    # make_update_step は先頭で JAX を import するだけで、ここでは動かさない
    fake = {} if 'jax' in sys.modules else {name: types.ModuleType(name) for name in ('jax', 'jax.numpy', 'optax')}
    if fake:
        fake['jax'].numpy = fake['jax.numpy']
    with mock.patch.dict(sys.modules, fake):
        exec(TRAINER, g)
    return g


def setUpModule():
    quiet = mock.patch('builtins.print')  # FOCUSED_REHEARSAL の行
    quiet.start()
    unittest.addModuleCleanup(quiet.stop)


class SettingsTest(unittest.TestCase):
    def test_off(self):
        for cfg in ({}, dict(ppo_batch=None), config(), config(0)):
            self.assertIsNone(F.settings(cfg), cfg)

    def test_on(self):
        self.assertEqual(F.settings(config(1)), (4, 1))
        self.assertEqual(F.settings(config(4)), (4, 4))
        self.assertEqual(F.settings(dict(ppo_batch=dict(chunks=8, extra_per_batch=2))), (2, 2))  # rehearsal_items の既定は 1

    def test_bad_values(self):
        for bad in (-1, 5, 1.0, 1.5, True, False, None, '1', [1]):
            cfg = config()
            cfg['ppo_batch']['extra_per_batch'] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                F.settings(cfg)

    def test_misplaced_or_misspelled_keys_are_not_ignored(self):
        for cfg in (config(extra_per_batch=1), dict(extra_per_batch=1)):
            with self.assertRaises(ValueError):
                F.settings(cfg)
        cfg = config()
        cfg['ppo_batch']['extras_per_batch'] = 1
        with self.assertRaises(ValueError):
            F.settings(cfg)


class OffTest(unittest.TestCase):
    def test_nothing_is_replaced(self):
        for cfg in (config(), config(0)):
            g = trainer_module(cfg)
            self.assertIs(g['ElfTrainer'], g['UNPATCHED'])
            a, b = g['ElfTrainer'](7), g['DemoSampler'](BASE + EXTRA, 8)
            self.assertEqual(a.update_batched(50), [[i for _ in range(2) for i in b.next()[1]] for _ in range(50)])
            self.assertEqual(a.sampler_state(), dict(rng=b.rng.state, existing_rng=None, queue=[]))
            self.assertEqual(a.data_stats, dict(sequences=BASE + EXTRA))


class HookTest(unittest.TestCase):
    def test_bad_config_stops_at_import(self):
        for k in (-1, 5):
            with self.assertRaises(ValueError):
                trainer_module(config(k))

    def test_needs_parallel_games(self):
        cfg = config(1)
        del cfg['speedup']['parallel_games']
        with self.assertRaisesRegex(ValueError, 'parallel_games'):
            trainer_module(cfg)
        trainer_module(config(0, speedup={}))  # オフなら従来どおり通る

    def test_other_callers_are_left_alone(self):
        RP.make_collect_segment(types.SimpleNamespace(), 2, None, {}, {})  # この呼び出し元に CFG・V はない

    def test_deck_trainer_can_still_patch_the_class_and_load_demos(self):
        g = trainer_module(config(1))
        g['ElfTrainer'].message_type = lambda self: 'patched'
        usual = g['load_demos']
        g['load_demos'] = lambda: tuple(x + y for x, y in zip(usual(), ([dict(labels=[0])], ['arena-1'])))
        h = g['ElfTrainer'](7)
        self.assertEqual((h.message_type(), h.sampler.n_base, h.sampler.n_extra), ('patched', BASE, EXTRA + 1))


class FocusedTest(unittest.TestCase):
    def setUp(self):
        self.g = trainer_module(config(1))
        self.h = self.g['ElfTrainer'](7)

    def restored(self, state):
        return self.h.restore_sampler(json.loads(json.dumps(state)))

    def test_every_batch_has_three_base_and_one_extra(self):
        batches = self.h.update_batched(3000)
        self.assertEqual({len(b) for b in batches}, {4})
        self.assertEqual({sum(i >= BASE for i in b) for b in batches}, {1})
        self.assertEqual({i for b in batches for i in b}, set(range(BASE + EXTRA)))  # 全手本が出る
        # repeat は追加手本の中での重みになる（x0〜x3 は 2/9、x4 は 1/9）
        x4 = sum(b[3] == BASE + 8 for b in batches) / 3000
        self.assertAlmostEqual(x4, 1 / 9, delta=0.03)
        self.assertEqual(
            self.h.data_stats['focused_rehearsal'],
            dict(base=BASE, extra=EXTRA, batch=4, extra_per_batch=1, order_sha256=F.order_digest(self.h.seq_names), extra_unique=5),
        )

    def test_other_sizes(self):
        for items, k in ((1, 1), (1, 2), (2, 2), (2, 3), (2, 4), (3, 1)):
            h = trainer_module(config(k, items))['ElfTrainer'](1)
            self.assertEqual({(len(b), sum(i >= BASE for i in b)) for b in h.update_batched(200)}, {(2 * items, k)})

    def test_imitation_stage_keeps_the_uniform_draws(self):
        plain = self.g['DemoSampler'](BASE + EXTRA, 8)
        self.assertEqual([self.h.sampler.next() for _ in range(31)], [plain.next() for _ in range(31)])  # 奇数回でもバッチはずれない
        self.assertEqual({sum(i >= BASE for i in b) for b in self.h.update_batched(200)}, {1})

    def test_state_round_trip(self):
        for steps in (0, 1, 57):  # 切り替え前と後
            if steps:
                self.h.update_batched(steps)
            state = self.h.sampler_state()
            self.assertEqual(set(state), {'rng', 'existing_rng', 'queue', 'focus'})
            self.assertEqual((state['focus']['active'], state['queue']), (steps > 0, []))
            # verify_saved の sampler_equal と同じ比べ方。元の抽選は進めない
            probe, again = copy.deepcopy(self.h.sampler), self.restored(state)
            self.assertEqual([probe.next() for _ in range(12)], [again.next() for _ in range(12)])
            self.assertEqual(self.h.sampler_state(), state)

    def test_state_in_the_middle_of_a_batch(self):
        self.h.update_batched(3)
        first = self.h.sampler.next()[1]
        state = self.h.sampler_state()
        self.assertEqual(len(state['queue']), 1)
        again = self.restored(state)
        rest = again.next()
        self.assertEqual(rest, self.h.sampler.next())
        self.assertEqual(sum(i >= BASE for i in first + rest[1]), 1)
        self.assertEqual(again.state(), self.h.sampler_state())

    def test_state_of_another_setting_is_refused(self):
        self.h.update_batched(1)
        state = self.h.sampler_state()
        reordered = list(reversed(EXTRA_NAMES))
        for other in (
            trainer_module(config(2)),
            trainer_module(config(1), extra=EXTRA_NAMES[:-1]),
            trainer_module(config(1), base=BASE + 1),
            trainer_module(config(1), extra=reordered),
        ):
            with self.assertRaises(ValueError):
                other['ElfTrainer'](7).restore_sampler(state)

    def test_state_without_focus_starts_before_the_switch(self):
        plain = self.g['UNPATCHED'](3)
        again = self.restored(plain.sampler_state())
        self.assertFalse(again.active)
        self.assertEqual([again.next() for _ in range(9)], [plain.sampler.next() for _ in range(9)])


class PoolTest(unittest.TestCase):
    def make(self, k, extra, base=BASE):
        return trainer_module(config(k), extra=extra, base=base)['ElfTrainer'](7)

    def test_no_extra_demos(self):
        g = trainer_module(config(1), extra=[])
        with self.assertRaisesRegex(ValueError, '固有 0 本'):
            g['ElfTrainer'](7)
        self.assertIs(g['ElfTrainer'], g['UNPATCHED'])
        self.make(0, [])

    def test_guard_error_leaves_trainer_unpatched(self):
        import os
        from unittest import mock
        import rl_parallel as RP
        g = trainer_module(config(1), extra=EXTRA_NAMES)
        g['ElfTrainer'] = g['UNPATCHED']
        g['V'] = object()
        g['RP'] = RP
        with mock.patch.dict(os.environ, {'YGO_SELF_NEGATE_GUARD': 'invalid_scope'}):
            with self.assertRaises(ValueError):
                exec('RP.make_collect_segment(V, 1, {}, {}, {})', g)
        self.assertIs(g['ElfTrainer'], g['UNPATCHED'])

    def test_fewer_extra_demos_than_k(self):
        with self.assertRaisesRegex(ValueError, '固有 1 本'):
            self.make(2, ['x0', 'x0#1', 'x0#2'])  # repeat の複製は本数に数えない
        self.make(1, ['x0'])
        self.make(2, ['x0', 'x1'])

    def test_no_base_demos(self):
        with self.assertRaisesRegex(ValueError, '通常手本が 0 本'):
            self.make(1, EXTRA_NAMES, base=0)
        self.make(4, EXTRA_NAMES, base=0)

    def test_unexpected_order(self):
        self.assertEqual(F.base_count(['a', 'b', 'x'], ['a', 'b']), 2)
        for names in (['b', 'a', 'x'], ['x', 'a', 'b'], ['a']):
            with self.assertRaises(ValueError):
                F.base_count(names, ['a', 'b'])


class SourceTest(unittest.TestCase):
    def test_registered_model_code_is_unchanged(self):
        tree = ast.parse((REPO / 'scripts/artmage_rl_backend_v2.py').read_text())
        want = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'OLD_CODE_SHA')
        got = hashlib.sha256((REPO / 'experiments/artmage-rl-training-20261112/code/rlt_model.py').read_bytes()).hexdigest()
        self.assertEqual(got, want['rlt_model.py'])


@unittest.skipUnless(np is not None and ELF_TRAIN.is_file(), 'numpy と実物の elf_train.py が必要（YGO_ASSET_ROOT）')
class NumpyTest(unittest.TestCase):
    """実物の elf_train.py から DemoSampler と sampler_state / restore_sampler を取り出し、numpy の乱数器で比べる。"""
    def real(self, cfg):
        g = trainer_module(cfg, rng=np.random.default_rng)
        tree = ast.parse(ELF_TRAIN.read_text())
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        space = dict(np=np)
        methods = [n for n in classes['ElfTrainer'].body if isinstance(n, ast.FunctionDef) and n.name in ('sampler_state', 'restore_sampler')]
        exec(compile(ast.Module([classes['DemoSampler'], *methods], []), str(ELF_TRAIN), 'exec'), space)
        g['DemoSampler'] = space['DemoSampler']
        g['UNPATCHED'].sampler_state, g['UNPATCHED'].restore_sampler = space['sampler_state'], space['restore_sampler']
        g['np'] = np
        return g

    def test_off_is_the_original_stream(self):
        for cfg in (config(), config(0)):
            g = self.real(cfg)
            h, rng = g['ElfTrainer'](7), np.random.default_rng(8)
            self.assertIs(g['ElfTrainer'], g['UNPATCHED'])
            self.assertEqual(h.update_batched(500), [[int(x) for _ in range(2) for x in rng.integers(0, BASE + EXTRA, 2)] for _ in range(500)])
            self.assertEqual(json.dumps(h.sampler_state()), json.dumps(dict(rng=rng.bit_generator.state, existing_rng=None, queue=[])))

    def test_on_before_the_switch_is_the_original_stream(self):
        h, rng = self.real(config(1))['ElfTrainer'](7), np.random.default_rng(8)
        self.assertEqual([h.sampler.next()[1] for _ in range(99)], [tuple(rng.integers(0, BASE + EXTRA, 2).tolist()) for _ in range(99)])

    def test_state_round_trip_through_json(self):
        h = self.real(config(1))['ElfTrainer'](7)
        batches = h.update_batched(500)
        self.assertEqual({sum(i >= BASE for i in b) for b in batches}, {1})
        again = h.restore_sampler(json.loads(json.dumps(h.sampler_state())))
        self.assertEqual([h.sampler.next() for _ in range(200)], [again.next() for _ in range(200)])
        self.assertEqual(h.sampler_state(), again.state())


if __name__ == '__main__':
    unittest.main()
