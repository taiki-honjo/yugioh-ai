"""更新の余白を省く計算（scripts/rl_compact.py、config の speedup.compact_update）のテスト。

ホスト（JAX・numpy なし。設定の検査と、キーがないときに何も差し替えないこと）:
  python3 -B -m unittest tests.test_rl_compact
全部（CPU コンテナ。WORK はリポジトリ内の書き込み先。クラス名を足すと、その部分だけ動く）:
  WORK=<フォルダ> GPU=0 CPUS=4 MEM=3500M NAME=test-compact scripts/docker/train_container.sh <リポジトリ>/tests/test_rl_compact.py
モデルは本物のコード（RNNAgent・ChainHead・rlt_model・fast_unroll）で、カード表と幅だけを小さくする。Exact は全体を float64 で計算し、
丸めの影響を除いて値と勾配が同じことを確かめる。
"""
import ast
import importlib
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rl_compact as RC  # noqa: E402

try:
    import jax
    import numpy as np
except ImportError:
    jax = np = None

MAIN = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')  # 未追跡のモデルのコード
CAP = 300
RNN = 48
POOL = [0, *range(3, CAP + 1, 3)]  # 観測に出すカード ID（101 種類。0 = 不明、CAP = 表の最後）
FULL = dict(ppo_steps=[24], reh_steps=[40], actions=[16], cards=[64], ids=[128])
ONE = {'steps': dict(ppo_steps=[24], reh_steps=[40]), 'actions': dict(actions=[16]), 'cards': dict(cards=[64]), 'ids': dict(ids=[128])}


# ------------------------------------------------------------------ ホストだけで動く部分
class Parse(unittest.TestCase):
    def test_off(self):
        self.assertIsNone(RC.parse(None))
        self.assertIsNone(RC.parse(False))

    def test_on(self):
        self.assertEqual(RC.parse(dict(actions=[32])), dict(ppo_steps=[], reh_steps=[], actions=[32], cards=[], ids=[]))

    def test_bad(self):
        for bad in (True, 1, [], dict(action=[32]), dict(actions=32), dict(actions=[32, 16]), dict(actions=[16, 16]), dict(actions=[0]),
                    dict(actions=[True]), dict(actions=[1.5]), dict(cards=[1])):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RC.parse(bad)

    def test_fit(self):
        self.assertEqual([RC.fit(n, [4, 8], 10) for n in (1, 4, 5, 8, 9, 10)], [4, 4, 8, 8, 10, 10])
        self.assertEqual(RC.fit(3, [16], 10), 10)  # 元より大きい候補は使わない


class Off(unittest.TestCase):
    def test_nothing_is_replaced(self):
        for speedup in (None, {}, dict(single_vjp=True), dict(compact_update=None), dict(compact_update=False)):
            unroll, to_device = object(), object()
            M, RT = types.SimpleNamespace(unroll=unroll), types.SimpleNamespace(to_device=to_device)
            for cfg in ({}, dict(speedup=speedup)):
                self.assertFalse(RC.install(M, dict(CFG=cfg, RT=RT)))
            self.assertIs(M.unroll, unroll)
            self.assertIs(RT.to_device, to_device)
        self.assertFalse(RC.install(M, {}))

    def test_distill_is_refused(self):
        with self.assertRaises(ValueError):
            RC.install(None, dict(CFG=dict(speedup=dict(compact_update=dict(actions=[32])), imitation=dict(distill=dict(beta=5.0)))))


# ------------------------------------------------------------------ 本物のモデルのコード
class Float64Numpy:
    """jax.numpy の代わり。コードに直書きされた float32 を float64 にする。"""

    def __getattr__(self, name):
        import jax.numpy as jnp
        return jnp.float64 if name == 'float32' else getattr(jnp, name)


def load_model(double=False, **kw):
    """小さいカード表の本物のモデル → rlt_model（unroll は fast_unroll）。"""
    import flax.linen as nn
    import jax.numpy as jnp
    root = MAIN / 'experiments'
    for p in (Path(os.environ['ARTMAGE_PRIVATE_RUNTIME']) / 'agent', root / 'artmage-rl-training-20261112/code', root / 'elfnotes-rl-20261114/code'):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    from ygoai.rl.jax import agent, modules, transformer
    space = Float64Numpy() if double else jnp
    agent.jnp = modules.jnp = transformer.jnp = space
    source = ast.parse((root / 'card-expansion-20261119/code/compat/opponent_article_bc_common.py').read_text())
    g = dict(nn=nn, jax=jax, jnp=space, CAP=CAP)
    exec(compile(ast.Module([n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'ChainHead'], []), 'ChainHead', 'exec'), g)
    common = types.ModuleType('opponent_article_bc_common')
    dtype = jnp.float64 if double else jnp.float32
    args = dict(vars(agent.ModelArgs()), num_channels=32, rnn_channels=RNN, critic_width=32, **kw)
    common.AGENT = agent.RNNAgent(**args, embedding_shape=(CAP, 32), dtype=dtype, param_dtype=dtype)
    common.HEAD = g['ChainHead']()
    with mock.patch.dict(sys.modules, opponent_article_bc_common=common):
        sys.modules.pop('rlt_model', None)
        M = importlib.import_module('rlt_model')
        import fast_unroll
    M.jnp = space
    M.init_state = lambda batch: tuple(jnp.zeros((batch, RNN), dtype) for _ in range(2))
    M.CONFIG = dict(M.CONFIG, ent_coef=0.003)
    M.unroll = fast_unroll.make(M)
    return M


def init_params(M, double):
    obs = {k: v[0] for k, v in observations(np.random.default_rng(0), 1, 1).items()}
    base = jax.jit(M.AGENT.init)(jax.random.PRNGKey(0), dict({k: obs[k] for k in M.OBS_KEYS}, mask_=None), M.AGENT.init_rnn_state(1))
    head = jax.jit(M.HEAD.init)(jax.random.PRNGKey(1), obs['chain'], obs['actions_'])
    rng = np.random.default_rng(1)  # 出力層の初期値は 0 か小さいので、どの経路にも勾配が流れる大きさの乱数を足す
    return jax.tree.map(lambda x: (np.asarray(x) + rng.normal(0, 0.05, x.shape)).astype(np.float64 if double else np.float32),
                        dict(base=base['params'], head=head['params']))


def observations(rng, T, B, cards=50, options=12):
    """実際の観測と同じ形・値の範囲の乱数。カード・行動の後ろの行は空。"""
    lead = (T, B)
    c = np.zeros((*lead, 160, 41), np.uint8)
    for t in range(T):
        for b in range(B):
            n = int(rng.integers(cards - 10, cards + 1))
            c[t, b, :n] = rng.integers(0, 256, (n, 41))
            ids = rng.choice(POOL, n)
            c[t, b, :n, 0], c[t, b, :n, 1] = ids // 256, ids % 256
            for col, top in {2: 9, 3: 76, 4: 2, 5: 9, 6: 2, 7: 8, 8: 27, 9: 14, 10: 16, 11: 3}.items():
                c[t, b, :n, col] = rng.integers(0, top, n)
            c[t, b, :n, 16:] = rng.integers(0, 2, (n, 25))

    def acts(rows, used, width):
        a = np.zeros((*lead, rows, width), np.uint8)
        for t in range(T):
            for b in range(B):
                n = int(rng.integers(1, used + 1))
                ids = rng.choice(POOL, n)
                a[t, b, :n, 0] = rng.integers(0, cards - 9, n)
                a[t, b, :n, 1], a[t, b, :n, 2] = ids // 256, ids % 256
                for col, (low, top) in {3: (1, 30), 4: (0, 10), 5: (0, 3), 6: (0, 256), 7: (0, 4), 8: (0, 9), 9: (0, 13), 10: (0, 31), 11: (0, 10)}.items():
                    a[t, b, :n, col] = rng.integers(low, top, n)
                if width == 14:
                    a[t, b, :n, 12], a[t, b, :n, 13] = rng.integers(0, 17, n), rng.integers(0, 12, n)
        return a
    g = rng.integers(0, 100, (*lead, 23)).astype(np.uint8)
    g[..., 4], g[..., 5] = rng.integers(1, 4, lead), rng.choice([2, 3, 8], lead)
    g[..., 6], g[..., 7], g[..., 22] = rng.integers(0, 2, lead), rng.integers(0, 2, lead), 0
    chain = np.stack([rng.integers(0, 3, lead), rng.integers(0, 3, lead), rng.integers(0, CAP + 1, lead), rng.integers(0, 16, lead)], -1).astype(np.int32)
    return dict(cards_=c, global_=g, actions_=acts(128, options, 12), h_actions_=acts(32, 32, 14), chain=chain)


def pad(batch, lengths):
    """列ごとに長さより後ろを最後の実手で埋める（pilot_data.batch・chunk_arrays と同じ）。"""
    T = len(batch['global_'])
    for b, n in enumerate(lengths):
        ix = np.minimum(np.arange(T), max(n, 1) - 1)
        for v in batch.values():
            v[:, b] = v[ix, b]
    return batch


def rehearsal(rng, lengths=(16, 9, 12, 1), T=16):
    r = pad(observations(rng, T, len(lengths)), lengths)
    n = (r['actions_'][..., 3] != 0).sum(-1)
    r['labels'] = (rng.integers(0, 1 << 30, n.shape) % n).astype(np.int32)
    r['real'] = (np.arange(T)[:, None] < np.array(lengths)).astype(np.float32)
    r['loss'] = r['real'] * (rng.random(n.shape) < 0.8)
    r['source'] = np.zeros(len(lengths), np.int32)
    return r


def ppo_chunk(rng, lengths=(8, 5, 7, 3, 0), T=8):
    B = len(lengths)
    c = pad(observations(rng, T, B), lengths)
    c['global_'][0, :, 4], c['global_'][0, :, 7] = 1, 1  # 1 ターン目のアンカーの対象
    c['global_'][1, :, 4], c['global_'][1, :, 7], c['global_'][1, :, 5] = 2, 1, 2  # 後攻 2 ターン目のアンカーの対象
    n = (c['actions_'][..., 3] != 0).sum(-1)
    legal = np.arange(128) < n[..., None]
    c['actions'] = (rng.integers(0, 1 << 30, n.shape) % n).astype(np.int32)
    for k in ('old_logits', 'ref_logits'):
        c[k] = np.where(legal, rng.normal(size=legal.shape), np.finfo(np.float32).min).astype(np.float32)
    c['advantages'], c['targets'] = (rng.normal(size=n.shape).astype(np.float32) for _ in range(2))
    c['mask'] = ((np.arange(T)[:, None] < np.array(lengths)) & (rng.random(n.shape) < 0.85)).astype(np.float32)
    c['first'] = np.zeros(n.shape, bool)
    c['first'][0, 0] = c['first'][3, 1] = True  # チャンクの途中で次の対局が始まる
    c['init_state'] = tuple(rng.normal(size=(B, RNN)).astype(np.float32) for _ in range(2))
    return c


def max_abs_diff(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb)
    return max(float(np.max(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)))) for x, y in zip(la, lb))


def biggest(tree):
    return max(float(np.max(np.abs(np.asarray(x)))) for x in jax.tree.leaves(tree))


class Compact(unittest.TestCase):
    """詰め方（ホスト側の numpy だけ）。"""

    def test_steps(self):
        r = rehearsal(np.random.default_rng(3))
        before = {k: v.copy() for k, v in r.items()}
        out = RC.compact(r, RC.parse(FULL), CAP + 1)
        self.assertTrue(all(np.array_equal(r[k], before[k]) for k in r), '入力を書き換えない')
        grid, pos, loss = out[RC.GRID], out['compact_pos'], r['loss']
        want = [t * 4 + b for t in range(16) for b in range(4) if loss[t:, b].any()]
        n = len(want)
        self.assertEqual((pos[:n].tolist(), len(pos)), (want, 40))
        self.assertEqual(grid.reshape(-1)[want].tolist(), list(range(n)))
        self.assertEqual((out['loss'].sum(), out['loss'][n:].sum()), (loss.sum(), 0))
        self.assertEqual({k: out[k].shape for k in ('cards_', 'actions_', 'h_actions_', 'labels')},
                         dict(cards_=(40, 1, 64, 41), actions_=(40, 1, 16, 12), h_actions_=(40, 1, 32, 14), labels=(40, 1)))
        self.assertEqual(out['compact_empty'], 160 - 63)
        ids = out['compact_ids'][out['compact_remap']]
        for x in (out['cards_'][..., :2], out['h_actions_'][..., 1:3], out['actions_'][..., 1:3]):
            x = x[..., 0].astype(int) * 256 + x[..., 1]
            self.assertTrue(np.array_equal(ids[x], x))

    def test_too_big_falls_back(self):
        r = rehearsal(np.random.default_rng(3))
        self.assertTrue({'compact_empty', 'compact_ids', 'compact_remap'} <= set(RC.compact(r, RC.parse(FULL), CAP + 1)))
        out = RC.compact(r, RC.parse(dict(reh_steps=[8], actions=[4], cards=[20], ids=[16])), CAP + 1)
        self.assertEqual(out['cards_'].shape, (64, 1, 160, 41))
        self.assertEqual(out['actions_'].shape, (64, 1, 128, 12))
        self.assertFalse({'compact_empty', 'compact_ids', 'compact_remap'} & set(out))

    def test_no_loss_steps(self):
        c = ppo_chunk(np.random.default_rng(4))
        c['mask'][:] = 0
        out = RC.compact(c, RC.parse(FULL), CAP + 1)
        self.assertEqual((out['mask'].shape, out['mask'].sum()), ((24, 1), 0))

    def test_unknown_card(self):
        r = rehearsal(np.random.default_rng(3))
        r['cards_'][0, 0, 0, :2] = 255
        with self.assertRaises(ValueError):
            RC.compact(r, RC.parse(FULL), CAP + 1)


class Same(unittest.TestCase):
    """値・メトリクス・勾配・更新後のパラメータ。元の計算 = 詰めた計算。"""
    DOUBLE, TOL = False, 2e-5

    @classmethod
    def setUpClass(cls):
        cls.x64 = jax.enable_x64(True) if cls.DOUBLE else None
        if cls.x64:
            cls.x64.__enter__()
            cls.addClassCleanup(cls.x64.__exit__, None, None, None)
        cls.M = load_model(cls.DOUBLE)
        cls.params = init_params(cls.M, cls.DOUBLE)
        cls.M.unroll = RC.make_unroll(cls.M)
        import rl_anchor
        CFG = dict(anchor=dict(kl_coef=0.3, ent_coef_turn1=0.0, kl_coef_turn2_second=0.1))
        cls.base_loss = staticmethod(cls.M.ppo_loss)
        with mock.patch.object(rl_anchor, 'trainer_globals', lambda M: dict(CFG=CFG)):
            cls.loss = staticmethod(rl_anchor.make_ppo_loss(cls.M, cls.M.ppo_loss, 0.3, 0.0))

    def cast(self, batch):
        return jax.tree.map(lambda x: np.asarray(x, np.float64) if self.DOUBLE and np.asarray(x).dtype == np.float32 else x, batch)

    def pack(self, batch, opt):
        return RC.compact(batch, RC.parse(opt), CAP + 1)

    def check(self, got, want, what):
        """最大の絶対差を、比べる木の最大の絶対値で割った大きさで見る。"""
        diff, scale = max_abs_diff(got, want), biggest(want)
        print(f'{type(self).__name__} {what}: max_abs_diff {diff:.2e}（最大値 {scale:.2e}）', flush=True)
        self.assertGreater(scale, 0, what)
        self.assertLessEqual(diff, self.TOL * max(scale, 1e-3), what)

    def rehearsal_grad(self, batch):
        import jax.numpy as jnp

        def f(p, b):
            ce, hit = self.M.rehearsal_step_ce(p, {}, b)
            return jnp.sum(ce * b['loss']), jnp.sum(hit * b['loss'])
        return jax.jit(jax.value_and_grad(f, has_aux=True))(self.params, self.cast(batch))

    def ppo_grad(self, loss, batch):
        return jax.jit(jax.value_and_grad(lambda p, b: loss(p, {}, b), has_aux=True))(self.params, self.cast(batch))

    def test_rehearsal(self):
        r = rehearsal(np.random.default_rng(5))
        want = self.rehearsal_grad(r)
        for name, opt in dict(ONE, all=FULL).items():
            got = self.rehearsal_grad(self.pack(r, opt))
            self.check(got[0], want[0], f'復習の損失・正解数 {name}')
            self.check(got[1], want[1], f'復習の勾配 {name}')

    def test_ppo(self):
        c = ppo_chunk(np.random.default_rng(6))
        for title, loss in (('PPO', self.base_loss), ('PPO + アンカー', self.loss)):
            want = self.ppo_grad(loss, c)
            got = self.ppo_grad(loss, self.pack(c, FULL))
            self.assertEqual(set(got[0][1]), set(want[0][1]))
            self.check(got[0], want[0], f'{title} の損失・メトリクス')
            self.check(got[1], want[1], f'{title} の勾配')
        self.assertGreater(float(want[0][1]['turn1_steps']), 0)
        self.assertGreater(float(want[0][1]['turn2_second_steps']), 0)

    def test_update_step(self):
        import optax
        import rl_speedup
        rng = np.random.default_rng(7)
        r, c = rehearsal(rng), ppo_chunk(rng)
        opt = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1.5e-5, eps=1e-5)), max_consecutive_errors=10)
        self.M.ppo_loss = self.loss
        self.addCleanup(setattr, self.M, 'ppo_loss', self.base_loss)
        step = rl_speedup.make_update_step(self.M, 3.75, split_clip=(1.0, 1.0))
        run = jax.jit(lambda c, r: step(self.params, opt.init(self.params), {}, c, r, opt, 1))
        want, got = (run(self.cast(x), self.cast(y)) for x, y in ((c, r), (self.pack(c, FULL), self.pack(r, FULL))))
        self.assertEqual(int(got[1].total_notfinite), 0)
        self.check(got[2], want[2], '更新のメトリクス')
        move = lambda new: jax.tree.map(lambda a, b: np.asarray(a, np.float64) - np.asarray(b, np.float64), new[0], self.params)
        diff, scale = max_abs_diff(move(got), move(want)), biggest(move(want))
        print(f'{type(self).__name__} パラメータの変化: max_abs_diff {diff:.2e}（最大値 {scale:.2e}）', flush=True)
        # Adam は小さい勾配を割って大きくするので、変化量の差は勾配の差より大きい。float64 では 1e-6 倍以下
        self.assertLessEqual(diff, (1e-6 if self.DOUBLE else 2e-2) * scale)


class Exact(Same):
    DOUBLE, TOL = True, 1e-11


class Connect(unittest.TestCase):
    """elf_train と同じ呼び方での接続。"""

    def trainer(self, speedup):
        M = types.SimpleNamespace(unroll=lambda *a: 'original', AGENT=types.SimpleNamespace(embedding_shape=(CAP, 32), num_layers=2),
                                  HEAD=None, OBS_KEYS=())
        sent = []
        RT = types.SimpleNamespace(to_device=lambda jnp, tree: sent.append(tree) or tree)
        import rl_speedup
        g = dict(M=M, RT=RT, SP=rl_speedup, CFG=dict(speedup=speedup))
        self.before = (M.unroll, RT.to_device)
        exec('STEP = SP.make_update_step(M)\nBATCH = SP.make_update_step(M, 3.75, split_clip=(1.0, 1.0))', g)
        return g, sent

    def test_off(self):
        g, _ = self.trainer(dict(single_vjp=True))
        self.assertEqual((g['M'].unroll, g['RT'].to_device), self.before)
        self.assertNotIn('compact_original', dir(g['M'].unroll))

    def test_on(self):
        g, sent = self.trainer(dict(single_vjp=True, compact_update=FULL))
        self.assertIs(g['M'].unroll.compact_original, self.before[0])  # 2 回呼んでも重ねない
        self.assertEqual(g['M'].unroll(None, None, None, {}), 'original')  # 詰めていないバッチは元の関数
        rng = np.random.default_rng(8)
        r, c = rehearsal(rng), ppo_chunk(rng)
        plain = {k: v for k, v in r.items() if k != 'source'}  # demo_accuracy のバッチ
        for x in (r, c, plain):
            g['RT'].to_device(None, x)
        self.assertEqual([RC.GRID in x for x in sent], [True, True, False])
        self.assertIs(sent[2], plain)
        with self.assertRaises(AssertionError):  # 復習の出所が複数の更新では使えない
            g['STEP'](None, None, None, c, r, None, 9)

    def test_invalid_split_clip_leaves_no_hooks(self):
        M = types.SimpleNamespace(unroll=lambda *a: 'original', AGENT=types.SimpleNamespace(embedding_shape=(CAP, 32), num_layers=2),
                                  HEAD=None, OBS_KEYS=())
        RT = types.SimpleNamespace(to_device=lambda jnp, tree: tree)
        import rl_speedup
        before = (M.unroll, RT.to_device)
        g = dict(M=M, RT=RT, SP=rl_speedup, CFG=dict(speedup=dict(single_vjp=True, compact_update=FULL)))
        with self.assertRaises(ValueError):
            exec('SP.make_update_step(M, 3.75, split_clip=(0.0, 1.0))', g)
        self.assertEqual((M.unroll, RT.to_device), before)


class ThreadSafeAttentionBias(unittest.TestCase):
    def test_concurrent_masked_and_unmasked_threads_do_not_interfere(self):
        import threading

        mod = types.SimpleNamespace(
            dot_product_attention=lambda query, key, value, bias=None, mask=None: (query, key, value, mask, bias)
        )
        entered = threading.Event()
        proceed = threading.Event()
        errors = []
        results = {}

        def worker_a():
            try:
                with RC.attention_bias(mod, 'BIAS_A'):
                    entered.set()
                    proceed.wait(timeout=5)
                    results['a'] = mod.dot_product_attention('qa', 'ka', 'va')
            except Exception as exc:
                errors.append(('a', exc))

        def worker_b():
            try:
                entered.wait(timeout=5)
                results['b_masked'] = mod.dot_product_attention('qb', 'kb', 'vb', mask='MASK_B')
                results['b_pos'] = mod.dot_product_attention('qb', 'kb', 'vb', None, 'MASK_POS')
                results['b_kw'] = mod.dot_product_attention(query='qb', key='kb', value='vb', mask='MASK_KW')
                results['b_plain'] = mod.dot_product_attention('qb', 'kb', 'vb')
            except Exception as exc:
                errors.append(('b', exc))
            finally:
                proceed.set()

        ta = threading.Thread(target=worker_a)
        tb = threading.Thread(target=worker_b)
        ta.start()
        tb.start()
        ta.join(timeout=5)
        tb.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(results['a'], ('qa', 'ka', 'va', None, 'BIAS_A'))
        self.assertEqual(results['b_masked'], ('qb', 'kb', 'vb', 'MASK_B', None))
        self.assertEqual(results['b_pos'], ('qb', 'kb', 'vb', 'MASK_POS', None))
        self.assertEqual(results['b_kw'], ('qb', 'kb', 'vb', 'MASK_KW', None))
        self.assertEqual(results['b_plain'], ('qb', 'kb', 'vb', None, None))
        self.assertEqual(mod.dot_product_attention('qc', 'kc', 'vc', None, 'MASK_AFTER'), ('qc', 'kc', 'vc', 'MASK_AFTER', None))
        self.assertEqual(mod.dot_product_attention(query='qc', key='kc', value='vc', mask='MASK_AFTER_KW'), ('qc', 'kc', 'vc', 'MASK_AFTER_KW', None))


class WrongModel(unittest.TestCase):
    def test_card_mask(self):
        M = load_model(card_mask=True)
        params = init_params(M, False)
        M.unroll = RC.make_unroll(M)
        r = RC.compact(rehearsal(np.random.default_rng(9)), RC.parse(dict(cards=[64])), CAP + 1)
        with self.assertRaises(RuntimeError):
            jax.jit(lambda p, b: M.rehearsal_step_ce(p, {}, b))(params, r)


if jax is None:
    for _case in (Compact, Same, Exact, Connect, WrongModel):
        _case = unittest.skip('JAX がない（学習用コンテナで動かす）')(_case)

if __name__ == '__main__':
    unittest.main(verbosity=2)
