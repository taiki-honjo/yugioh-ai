"""後攻2ターン目の KL アンカー（scripts/rl_anchor.py の kl_coef_turn2_second）のテスト。

ホスト（JAX なし。elf_train.py の sha256、凍結の控え、設定の検査、実データの global_ だけ）:
  python3 -B -m unittest tests.test_rl_anchor_t2
全部（CPU コンテナ。WORK はリポジトリ内の書き込み先）:
  WORK=<フォルダ> GPU=0 CPUS=4 MEM=3500M NAME=test-t2 scripts/docker/train_container.sh <リポジトリ>/tests/test_rl_anchor_t2.py
elf_train.py の import は重いので、接続部分（ANCHOR の行と ElfTrainer.set_anchor / with_ref）だけを実物のソースから取り出して動かす。
実物の学習クラスを通した確認は experiments/yummy-map40b-20261223/train_map40b/t2anchor/check_real_trainer.py。
"""
import ast
import collections
import hashlib
import importlib.util
import itertools
import math
from pathlib import Path
import sys
import types
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO))
import rl_anchor as RA  # noqa: E402
from scripts.verify import npz  # noqa: E402

try:
    import jax
    import jax.numpy as jnp
    import numpy as np
except ImportError:
    jax = None

ELF_TRAIN = REPO / 'experiments/elfnotes-rl-20261114/code/elf_train.py'
ELF_TRAIN_SHA = '1032a2eb6a454f8c8f1e9f8b6c9ba942eaa5ea27aa179b9a45c7b4c576b11fea'  # 2026-12-26。elf_train.py を意図して変えたら更新する
FROZEN = REPO / 'scripts/v_pre_t2anchor'
DEMOS = [REPO / 'experiments/yummy-map40b-20261223/phases/demos-v4/breakb', REPO / 'experiments/curtain-yummy-openings-20261222/phases/demos-v4/defend']
IDLECMD, BATTLECMD = 1, 8  # message: メインフェイズの行動選択、バトルフェイズの行動選択
A = 6  # 行動の数


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_old():
    spec = importlib.util.spec_from_file_location('rl_anchor_before_t2', FROZEN / 'rl_anchor.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cfg_of(c2=None, phases=None, skip=True, distill=False):
    anchor = dict(kl_coef=0.3, ent_coef_turn1=0.0)
    if c2 is not None:
        anchor['kl_coef_turn2_second'] = c2
    if phases:
        anchor['turn2_second_phases'] = phases
    cfg = dict(anchor=anchor, speedup=dict(skip_ref_no_turn1=skip, fast_act=True))
    if distill:
        cfg['imitation'] = dict(distill=dict(beta=5.0))
    return cfg


class Files(unittest.TestCase):
    @unittest.skipUnless(ELF_TRAIN.is_file() or not (REPO / '.git').is_file(), f'未追跡の {ELF_TRAIN.relative_to(REPO)} がない（linked worktree）')
    def test_elf_train_unchanged(self):
        self.assertEqual(sha(ELF_TRAIN), ELF_TRAIN_SHA)

    def test_frozen_copy(self):
        for line in (FROZEN / 'SHA256SUMS').read_text().splitlines():
            want, name = line.split()
            self.assertEqual(sha(FROZEN / name), want, name)


class Config(unittest.TestCase):
    def test_off(self):
        for cfg in ({}, dict(anchor=None), cfg_of(), cfg_of(0.0), cfg_of(0), cfg_of(0.0, 'all')):
            self.assertIsNone(RA.turn2_config(cfg), cfg)

    def test_on(self):
        self.assertEqual(RA.turn2_config(cfg_of(0.05)), (0.05, (2, 8)))
        self.assertEqual(RA.turn2_config(cfg_of(1, 'main')), (1.0, (2, 8)))
        self.assertEqual(RA.turn2_config(cfg_of(0.1, 'all')), (0.1, None))

    def test_bad(self):
        for bad in (-0.1, math.nan, math.inf, True, '0.1', [0.1]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RA.turn2_config(cfg_of(bad))
        for c2 in (0.0, 0.1):
            with self.assertRaises(ValueError):
                RA.turn2_config(cfg_of(c2, 'battle'))
        with self.assertRaises(ValueError):
            RA.turn2_config(dict(anchor=dict(kl_coef=0.3, ent_coef_turn1=0.0, kl_coef_turn2=0.1)))


@unittest.skipUnless(all(d.exists() for d in DEMOS), '手本がない')
class RealData(unittest.TestCase):
    def test_global_layout(self):
        """実エンジンで記録した観測: 行動選択の種類とフェイズ番号、先後とターン番号の対応。"""
        seen = collections.Counter()
        for d, second in zip(DEMOS, (True, False)):
            for f in sorted(d.rglob('observations.npz')):
                z = npz.load(f)
                g, w = z['global_'], z['global_'].shape[1]
                self.assertEqual((g.descr, w), ('|u1', 23))
                for t, m in enumerate(z['message'].values()):
                    turn, phase, first, mine = g.data[t * w + 4:t * w + 8]
                    self.assertEqual(first, 0 if second else 1)
                    self.assertEqual(mine, int(turn % 2 == (0 if second else 1)), (f, t))  # 自分の2ターン目があるのは後攻だけ
                    if m == IDLECMD:
                        self.assertIn(phase, RA.MAIN_PHASES)
                    if m == BATTLECMD:
                        self.assertNotIn(phase, RA.MAIN_PHASES)
                    seen[m, phase, second] += 1
        for key in ((IDLECMD, 2, True), (IDLECMD, 8, True), (BATTLECMD, 3, True), (IDLECMD, 2, False)):
            self.assertGreater(seen[key], 0, key)


def model():
    """手ごとの logits と価値がそのままパラメータ（勾配を手ごとに見られる）。"""
    return types.SimpleNamespace(
        CONFIG=dict(clip_coef=0.25, dual_clip_coef=3.0, vf_coef=1.0, ent_coef=0.003),
        unroll=lambda params, bs, state, steps, first=None: (params['logits'] + steps['bias'], params['v']),
        value_loss=lambda v, t: 0.5 * (v - t) ** 2,
        ppo_loss=lambda params, bs, chunk: (jnp.sum(params['v']), dict(base=jnp.ones(()))))


# elf_train の「ANCHOR = ...」「if ANCHOR: ... make_ppo_loss」と、ElfTrainer の set_anchor・with_ref の実物
def elf_module(cfg, M, ra=RA):
    tree = ast.parse(ELF_TRAIN.read_text(encoding='utf-8'))
    top = [n for n in tree.body if (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'ANCHOR')
           or (isinstance(n, ast.If) and ast.unparse(n.test) == 'ANCHOR')]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ElfTrainer')
    cls.bases, cls.body = [], [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('set_anchor', 'with_ref')]
    assert len(top) == 2 and len(cls.body) == 2
    g = dict(__name__='elf_train_part', CFG=cfg, SPEED=cfg.get('speedup', {}), M=M, np=np)
    saved = sys.modules['rl_anchor']
    sys.modules['rl_anchor'] = ra
    try:
        exec(compile(ast.Module([*top, cls], []), str(ELF_TRAIN), 'exec'), g)
    finally:
        sys.modules['rl_anchor'] = saved
    return types.SimpleNamespace(g=g, M=M, H=g['ElfTrainer']())


def make_chunk(rows, seed=0):
    """rows = [(ターン, 自分のターンか, フェイズ, mask)] → 1 列のチャンク（ホスト側の配列）と、今の方策・参照方策のパラメータ。"""
    rng, T = np.random.default_rng(seed), len(rows)
    g = np.zeros((T, 1, 23), np.uint8)
    for t, (turn, mine, phase, _) in enumerate(rows):
        g[t, 0, 4:8] = turn, phase, int(mine == turn % 2), mine
    f = lambda *s: rng.normal(size=s).astype(np.float32)
    bias = np.zeros((T, 1, A), np.float32)
    bias[:, :, -1] = -1e9  # 選べない行動（どの方策でも同じ）
    chunk = dict(init_state=np.zeros((1, 1), np.float32), first=np.zeros((T, 1), bool), global_=g, bias=bias, old_logits=f(T, 1, A) + bias,
                 actions=rng.integers(0, A - 1, (T, 1)).astype(np.int32), advantages=f(T, 1), targets=f(T, 1),
                 mask=np.array([[r[3]] for r in rows], np.float32))
    return chunk, dict(logits=f(T, 1, A), v=f(T, 1)), dict(logits=f(T, 1, A), v=f(T, 1))


ALL_ROWS = list(itertools.product((1, 2, 3, 4), (0, 1), range(10), (0.0, 1.0)))
T1 = [(1, 1, 2, 1.0)]
OTHER = [(1, 0, 2, 1.0), (2, 0, 2, 1.0), (2, 1, 0, 1.0), (2, 1, 1, 1.0), (2, 1, 3, 1.0), (2, 1, 9, 1.0), (3, 1, 2, 1.0), (4, 1, 2, 1.0)]


def run(cfg, chunk, params, ref, ra=RA):
    """→ (損失, メトリクス, 勾配, 参照の計算回数)。実物の with_ref を通す。"""
    e = elf_module(cfg, model(), ra)
    e.H.set_anchor(dict(params=ref, bstats=None))
    calls = []
    unroll = e.M.unroll
    e.M.unroll = lambda *a: (calls.append(1), unroll(*a))[1]  # jit の追跡（= 初回の計算）で 1 回呼ばれる
    dev = e.H.with_ref(jax.tree.map(jnp.asarray, chunk), chunk)
    n = len(calls)
    e.M.unroll = unroll
    (loss, aux), grad = jax.jit(jax.value_and_grad(e.M.ppo_loss, has_aux=True))(params, None, dev)
    return np.asarray(loss), jax.device_get(aux), jax.device_get(grad), n, dev


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


@unittest.skipIf(jax is None, 'JAX がない（コンテナで動かす）')
class Loss(unittest.TestCase):
    def same(self, a, b):
        la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
        self.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
        for x, y in zip(la, lb):
            self.assertTrue(np.array_equal(np.asarray(x), np.asarray(y)), (x, y))

    def test_off_is_the_old_code(self):
        """キーなし・0 では、旧版と損失・メトリクス（キーも）・勾配・参照の計算回数がビット一致。"""
        old = load_old()
        for rows in (ALL_ROWS, T1, OTHER, [(2, 1, 2, 1.0)]):
            data = make_chunk(rows)
            for skip in (True, False):
                want = run(cfg_of(skip=skip), *data, ra=old)
                self.assertNotIn('turn2_second_steps', want[1])
                for c2, phases in ((None, None), (0.0, None), (0, 'all')):
                    cfg = cfg_of(c2, phases, skip)
                    self.same(run(cfg, *data)[:4], want[:4])
                    self.assertIs(elf_module(cfg, model()).g['SPEED'], cfg['speedup'])  # elf_train の設定に触らない

    def test_no_reference_is_the_base_loss(self):
        chunk, params, _ = make_chunk(T1)
        loss, aux = elf_module(cfg_of(0.1), model()).M.ppo_loss(params, None, jax.tree.map(jnp.asarray, chunk))
        self.assertEqual((float(loss), set(aux)), (float(np.sum(params['v'])), {'base'}))

    def check(self, phases, ids):
        chunk, params, ref = make_chunk(ALL_ROWS)
        base, on = run(cfg_of(skip=False), chunk, params, ref), run(cfg_of(0.1, phases, False), chunk, params, ref)
        hit = np.array([t == 2 and mine == 1 and ph in ids and m > 0 for t, mine, ph, m in ALL_ROWS])
        self.assertEqual(hit.sum(), len(ids))
        p, q = softmax(params['logits'] + chunk['bias'])[:, 0], softmax(ref['logits'] + chunk['bias'])[:, 0]
        kl = np.sum(np.where(q > 0, q * (np.log(np.maximum(q, 1e-30)) - np.log(np.maximum(p, 1e-30))), 0), -1)
        n = chunk['mask'].sum()
        self.assertAlmostEqual(float(on[0] - base[0]), 0.1 * kl[hit].sum() / n, places=5)
        self.assertAlmostEqual(float(on[1].pop('ref_kl_turn2_second')), kl[hit].mean(), places=5)
        self.assertEqual(float(on[1].pop('turn2_second_steps')), len(ids))
        self.same(on[1], base[1])  # ほかのメトリクスは同じ（先攻1ターン目の項も）
        gb, go = base[2]['logits'][:, 0], on[2]['logits'][:, 0]
        self.assertTrue(np.array_equal(gb[~hit], go[~hit]))  # 対象外の手の勾配はビット一致
        np.testing.assert_allclose((go - gb)[hit], 0.1 * (p - q)[hit] / n, atol=1e-7)
        self.assertTrue((np.abs(go - gb)[hit].max(-1) > 0).all())
        self.same(on[2]['v'], base[2]['v'])

    def test_main_phases_only(self):
        self.check(None, (2, 8))
        self.check('main', (2, 8))

    def test_whole_turn(self):
        self.check('all', tuple(range(10)))

    def test_entropy_stays_ent_coef(self):
        """後攻2ターン目のエントロピー係数は ent_coef のまま（ent_coef_turn1 は先攻1ターン目だけ）。"""
        chunk, params, ref = make_chunk([(2, 1, 2, 1.0)])
        chunk['advantages'][:] = 0
        chunk['targets'][:] = params['v']
        ref = dict(params)  # KL = 0
        p = softmax(params['logits'] + chunk['bias'])
        ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0))
        self.assertAlmostEqual(float(run(cfg_of(0.5), chunk, params, ref)[0]), -0.003 * ent, places=6)


@unittest.skipIf(jax is None, 'JAX がない（コンテナで動かす）')
class Skip(unittest.TestCase):
    def refs(self, rows, *a, **k):
        chunk, params, ref = make_chunk(rows)
        out = run(cfg_of(*a, **k), chunk, params, ref)
        real = np.array_equal(np.asarray(out[4]['ref_logits']), ref['logits'] + chunk['bias'])
        self.assertEqual(real, out[3] == 1)
        if not real:
            self.assertTrue(np.array_equal(np.asarray(out[4]['ref_logits']), chunk['old_logits']))
        return real

    def test_old_condition_misses_turn2(self):
        """前提の確認: elf_train の判定のままなら、後攻2ターン目だけのチャンクは参照を計算しない。"""
        self.assertFalse(self.refs([(2, 1, 2, 1.0)]))

    def test_turn2_chunk_is_not_skipped(self):
        for phase in (2, 8):
            self.assertTrue(self.refs(OTHER + [(2, 1, phase, 1.0)], 0.1))
        self.assertTrue(self.refs(T1, 0.1))  # 先攻1ターン目も従来どおり

    def test_chunk_without_anchored_steps_is_skipped(self):
        self.assertFalse(self.refs(OTHER, 0.1))
        self.assertFalse(self.refs([(2, 1, 2, 0.0), (1, 1, 2, 0.0), (3, 1, 2, 1.0)], 0.1))  # mask 0 の手だけ
        self.assertTrue(self.refs([(2, 1, 3, 1.0)], 0.1, 'all'))
        self.assertFalse(self.refs([(2, 0, 2, 1.0), (1, 0, 2, 1.0)], 0.1, 'all'))

    def test_skip_does_not_change_the_result(self):
        for rows in (OTHER, OTHER + T1, OTHER + [(2, 1, 8, 1.0)]):
            data = make_chunk(rows)
            a, b = run(cfg_of(0.1, skip=True), *data), run(cfg_of(0.1, skip=False), *data)
            for x, y in zip(jax.tree.leaves(a[:3]), jax.tree.leaves(b[:3])):
                self.assertTrue(np.array_equal(x, y))

    def test_no_skip_configured_or_distill(self):
        self.assertTrue(self.refs(OTHER, 0.1, skip=False))
        self.assertTrue(self.refs(OTHER, 0.1, distill=True))  # 蒸留は対象外の手の参照も使う

    def test_config_object_is_kept(self):
        cfg = cfg_of(0.1)
        e = elf_module(cfg, model())
        self.assertIs(cfg['speedup']['skip_ref_no_turn1'], True)  # log.jsonl に残る config は書いたまま
        self.assertEqual(e.g['SPEED'], dict(cfg['speedup'], skip_ref_no_turn1=False))


if __name__ == '__main__':
    unittest.main(verbosity=2)
