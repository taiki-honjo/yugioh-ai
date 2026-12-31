"""チェックポイント検証の詰め込み方式（rl_speedup.make_verify_saved_batched の pack）のテスト。

  python3 -B -m unittest tests.test_ckpt_verify_pack                                          # 行の詰め方だけ（標準ライブラリ）
  /home/ubuntu/.local/opt/ygo-ai-univ/env310/bin/python -B -m unittest tests.test_ckpt_verify_pack   # 全部（JAX CPU）
検証と保存のコード（artmage_rl_backend_v2.save_checkpoint、rl_speedup）は実物。モデルとアリーナの入口だけ、同じ形の小さな LSTM に置き換える。
実物のモデルでの確認は scripts/bench_ckpt_verify.py。
"""
import contextlib
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import rl_speedup as SP  # noqa: E402

try:
    import flax.serialization as ser
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import artmage_rl_backend_v2 as V
except ImportError:
    jax = None

A, D = 5, 7  # 行動の数、LSTM の幅


class PackRows(unittest.TestCase):
    def check(self, lengths, capacity):
        rows = SP.pack_rows(lengths, capacity)
        self.assertEqual(sorted(i for r in rows for i in r), list(range(len(lengths))))
        self.assertTrue(all(0 < sum(lengths[i] for i in r) <= capacity for r in rows))
        return rows

    def test_every_sequence_once_within_capacity(self):
        rng = random.Random(0)
        for _ in range(200):
            cap = rng.randint(1, 60)
            self.check([rng.randint(1, cap) for _ in range(rng.randint(0, 80))], cap)

    def test_fills_rows(self):
        self.assertEqual(len(self.check([6, 4, 5, 5, 3, 7], 10)), 3)

    def test_rejects_what_does_not_fit(self):
        for bad in (0, 11):
            with self.assertRaises(ValueError):
                SP.pack_rows([3, bad], 10)

    def test_pack_setting(self):
        for bad in (True, -1, 3, 1.0, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                SP.make_verify_saved_batched(None, batch=8, pack=bad)


def batch(items, length):
    """pilot_data.batch と同じ規則（余白 = 最後の手の繰り返し、loss 0）。"""
    out, t = {}, np.arange(length)
    for k in PD.STEP_KEYS + ('labels', 'loss'):
        out[k] = np.stack([s[k][np.minimum(t, len(s['labels']) - 1)] for s in items], axis=1)
    out['real'] = np.stack([(t < len(s['labels'])).astype(np.float32) for s in items], axis=1)
    return out


OBS = ('cards_', 'global_', 'actions_', 'h_actions_')
PD = types.SimpleNamespace(STEP_KEYS=OBS + ('chain',), batch=batch)


def step(p, bs, state, o, chain):
    """rlt_model.apply_step と同じ形: (c, h) を持つ 1 手分。"""
    c, h = state
    x = jnp.concatenate([o['cards_'], o['global_'], h], -1).astype(jnp.float32)
    h = jnp.tanh(x @ p['base']['w'] + bs['bias'])
    c = 0.9 * c + h
    logits = c @ p['base']['out'] + o['actions_'][..., 1].astype(jnp.float32) * p['head']['k'] * (chain[:, :1] > 0)
    return (c, h), logits, c.sum(-1)


def unroll(p, bs, state, b, first=None):
    first = jnp.zeros(b['labels'].shape, bool) if first is None else first

    def body(carry, x):
        carry = jax.tree.map(lambda s: jnp.where(x['first'][:, None], 0.0, s), carry)
        carry, logits, value = step(p, bs, carry, x, x['chain'])
        return carry, (logits, value)
    return jax.lax.scan(body, state, dict({k: b[k] for k in PD.STEP_KEYS}, first=first))[1]


def init_state(n):
    return jnp.zeros((n, D)), jnp.zeros((n, D))


def load_pair(base, head):
    b, h = (ser.msgpack_restore(Path(x).read_bytes()) for x in (base, head))
    return jax.device_put({'base': b['params'], 'head': h['params']}), jax.device_put(b['batch_stats']), b


def save_pair(params, original, base, head):
    params = jax.device_get(params)
    Path(base).write_bytes(ser.msgpack_serialize(dict(original, params=params['base'])))
    Path(head).write_bytes(ser.msgpack_serialize({'params': params['head']}))


class Policy:
    """アリーナの Policy の代わり: 保存ファイルを読み、1 手ずつ進める。"""
    def __init__(self, base, head):
        p, self.bs, _ = load_pair(base, head)
        self.base, self.head = p['base'], p['head']
        self.infer = jax.jit(lambda b, h, s, o, c: step({'base': b, 'head': h}, self.bs, s, o, c)[:2])
        self.reset()

    def reset(self):
        self.state = init_state(1)

    def act(self, obs, info):
        chain = np.stack([info['public_chain_length']] * 4, -1)
        self.state, logits = self.infer(self.base, self.head, self.state, dict(obs, mask_=None), chain)
        return int(np.asarray(logits)[0].argmax())


class PositionPolicy:
    def __init__(self, base, ids):
        self.base = base

    def reset(self):
        self.base.reset()

    def act(self, obs, info):
        return self.base.act(obs, info)


def create_policy(base, head, want, positions):
    if (V.sha(base), V.sha(head)) != tuple(want):
        raise RuntimeError('Model hash mismatch')
    p = Policy(base, head)
    return PositionPolicy(p, {}) if positions else p


class Sampler:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def next(self):
        return int(self.rng.integers(0, 1000))


def sequence(rng, n):
    return dict(cards_=rng.integers(0, 3, (n, 4)).astype(np.uint8), global_=rng.integers(0, 3, (n, 3)).astype(np.uint8),
                actions_=rng.integers(1, 9, (n, A, 4)).astype(np.uint8), h_actions_=np.zeros((n, 2), np.uint8),
                chain=rng.integers(0, 2, (n, 1)).repeat(4, 1).astype(np.int32), labels=np.zeros(n, np.int32), loss=np.ones(n, np.float32))


@unittest.skipIf(jax is None, 'JAX がない')
class Verify(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        patch = mock.patch.dict(sys.modules, pilot_data=PD)
        patch.start()
        self.addCleanup(patch.stop)
        rng = np.random.default_rng(3)
        seqs = [sequence(rng, int(n)) for n in rng.integers(1, 20, 23)] + [sequence(rng, 21)]
        self.unique = len(seqs)
        self.steps = sum(len(s['labels']) for s in seqs)
        self.seqs = seqs + seqs[:5] * 2  # repeat = 同じ物体
        params = {'base': dict(w=rng.normal(size=(7 + D, D)).astype(np.float32), out=rng.normal(size=(D, A)).astype(np.float32)),
                  'head': dict(k=rng.normal(size=A).astype(np.float32))}
        bstats = dict(bias=rng.normal(size=D).astype(np.float32))
        M = types.SimpleNamespace(OBS_KEYS=OBS, unroll=unroll, init_state=init_state, load_pair=load_pair, save_pair=save_pair,
                                  infer=jax.jit(step))
        E = types.SimpleNamespace(create_policy=create_policy, _adapter=lambda: types.SimpleNamespace(PositionPolicy=PositionPolicy), _IDS={})
        H = self.H = types.SimpleNamespace()
        H.C = types.SimpleNamespace(E=E, jax=jax, jnp=jnp, np=np, M=M, cfg=dict(training=dict(verify_logit_tolerance=0.0)))
        H.params, H.bstats = jax.device_put(params), jax.device_put(bstats)
        H.original_base = dict(batch_stats=bstats, params=params['base'])
        opt = optax.adam(1e-3)
        H.opt_state = opt.update(H.params, opt.init(H.params), H.params)[1]
        H.restore_opt = lambda p: ser.from_state_dict(opt.init(H.params), ser.msgpack_restore(Path(p).read_bytes()))
        H.key = jax.random.PRNGKey(4)
        H.sampler, H.sampler_counts = Sampler(), {}
        H.sampler_state = lambda: dict(rng=H.sampler.rng.bit_generator.state)
        H.existing, H.pairs = {'demo': self.seqs}, {}

        def restore_sampler(state):
            s = Sampler()
            s.rng.bit_generator.state = state['rng']
            return s
        H.restore_sampler = restore_sampler
        self.plain = SP.make_verify_saved_batched(V, batch=8, arena_sequences=3)
        self.pack = SP.make_verify_saved_batched(V, batch=8, arena_sequences=3, pack=2)

    def save(self, verify, name='ck'):
        with mock.patch.object(V, 'verify_saved', verify):
            return V.save_checkpoint(self.H, self.root, name, {}, {})

    def edit(self, ck, name, change, rehash=True):
        """保存ファイルを壊す。rehash=True は manifest の SHA256 も合わせ、照合だけでは見つからない破損にする。"""
        p = ck / name
        ck.chmod(0o755)
        p.chmod(0o644)
        tree = ser.msgpack_restore(p.read_bytes())
        tree = jax.tree.map(np.array, tree)
        change(tree)
        p.write_bytes(ser.msgpack_serialize(tree))
        if rehash:
            m = json.loads((ck / 'manifest.json').read_text())
            m['files'][name] = V.sha(p)
            (ck / 'manifest.json').chmod(0o644)
            (ck / 'manifest.json').write_text(json.dumps(m))

    def test_same_result_as_plain(self):
        ck1, a = self.save(self.plain, 'a')
        ck2, b = self.save(self.pack, 'b')
        self.assertTrue(a['ok'] and b['ok'])
        self.assertEqual({k: v for k, v in a.items() if k != 'verify'}, {k: b[k] for k in a if k != 'verify'})
        self.assertEqual(b['batched_max_abs_logit_diff_memory_vs_saved'], 0.0)
        self.assertEqual((b['sequences_checked'], b['batched_unique_sequences'], b['batched_steps_checked']),
                         (len(self.seqs), self.unique, self.steps))
        self.assertLess(b['batched_calls'], -(-len(self.seqs) // 8))
        for name in ('base.flax_model', 'chain-head.flax_model', 'opt_state.msgpack'):
            self.assertEqual(V.sha(ck1 / name), V.sha(ck2 / name))

    def test_packed_logits_equal_each_sequence_alone(self):
        items, H = self.seqs[:self.unique], self.H
        rows = SP.pack_rows([len(s['labels']) for s in items], 42)
        seen = 0
        for j, (b, n) in enumerate(SP._packed_batches(np, PD, items, 4, 42)):
            out = np.asarray(unroll(H.params, H.bstats, init_state(4), b, b['first'])[0])
            for c, row in enumerate(rows[j * 4:j * 4 + n]):
                at = 0
                for i in row:
                    m = len(items[i]['labels'])
                    alone = unroll(H.params, H.bstats, init_state(1), batch([items[i]], m))[0][:, 0]
                    np.testing.assert_allclose(out[at:at + m, c], alone, atol=1e-5)
                    at += m
                    seen += m
                self.assertEqual(b['real'][:, c].sum(), at)
        self.assertEqual(seen, self.steps)

    def test_one_compile_for_all_checkpoints(self):
        self.save(self.pack, 'a')
        self.save(self.pack, 'b')
        self.assertEqual(self.H._verify_unroll_packed._cache_size(), 1)

    def rejected(self, ck):
        for f in (self.plain, self.pack):
            self.assertFalse(f(self.H, ck)['ok'])

    def test_one_changed_weight_is_rejected(self):
        ck, _ = self.save(self.pack)

        def bump(t):
            old = t['params']['out'][2, 3]
            t['params']['out'][2, 3] = np.nextafter(old, np.float32(np.inf))
            self.assertNotEqual(old, t['params']['out'][2, 3])
        self.edit(ck, 'base.flax_model', bump)
        self.rejected(ck)
        self.assertFalse(self.pack(self.H, ck)['weights_bitwise_equal'])

    def test_signed_zero_weight_tamper_is_rejected(self):
        self.H.params['base']['out'] = self.H.params['base']['out'].at[0, 0].set(jnp.float32(0.0))
        ck, _ = self.save(self.pack)

        def flip_zero(t):
            t['params']['out'][0, 0] = np.float32(-0.0)
        self.edit(ck, 'base.flax_model', flip_zero)
        self.rejected(ck)
        self.assertFalse(self.pack(self.H, ck)['weights_bitwise_equal'])

    def test_extra_batch_stats_tamper_is_rejected(self):
        ck, _ = self.save(self.pack)

        def add_unused(t):
            t['batch_stats']['unused_extra'] = np.zeros((1,), dtype=np.float32)
        self.edit(ck, 'base.flax_model', add_unused)
        self.rejected(ck)
        self.assertFalse(self.pack(self.H, ck)['bstats_bitwise_equal'])

    def test_chain_head_batch_stats_tamper_is_rejected(self):
        for tag, val in (('empty', {}), ('zero_arr', np.zeros((1,), dtype=np.float32))):
            with self.subTest(tag=tag):
                ck, _ = self.save(self.pack, f'head-bs-{tag}')
                self.edit(ck, 'chain-head.flax_model', lambda t, v=val: t.__setitem__('batch_stats', v))
                self.rejected(ck)
                self.assertFalse(self.pack(self.H, ck)['bstats_bitwise_equal'])

    def test_batched_pass_alone_detects_a_difference(self):
        """重みは一致したまま、memory 側の batch_stats だけが違う: 全手本の出力比較だけが見つける。"""
        ck, _ = self.save(self.pack)
        self.H.bstats = dict(bias=self.H.bstats['bias'] + 1e-3)
        res = self.pack(self.H, ck)
        self.assertTrue(res['weights_bitwise_equal'] and res['max_abs_logit_diff_memory_vs_saved'] == 0.0)
        self.assertGreater(res['batched_max_abs_logit_diff_memory_vs_saved'], 0.0)
        self.rejected(ck)

    def test_difference_on_any_single_step_is_seen(self):
        """手本 1 本の 1 手だけで出力が違っても、詰めた計算が拾う（全手本の最後の手で試す）。"""
        real = SP._packed_batches
        ck, _ = self.save(self.pack)
        for k, s in enumerate(self.seqs[:self.unique]):
            target = s['actions_'][-1]

            def spy(p, bs, state, b, first=None):
                logits, values = unroll(p, bs, state, b, first)
                hit = (b['actions_'] == target).all((-1, -2)) & b['is_last'].astype(bool)
                return logits.at[..., 0].add(jnp.where(hit, bs.get('bump', 0.0), 0.0)), values

            def marked(np_, PD_, items, n, length):
                for b, m in real(np_, PD_, items, n, length):
                    last = (b['real'] > 0) & ~np.concatenate([(b['real'][1:] > 0) & ~b['first'][1:], np.zeros((1, n), bool)])
                    yield dict(b, is_last=last), m
            H = types.SimpleNamespace(**{a: v for a, v in vars(self.H).items() if a != '_verify_unroll_packed'})
            H.C = types.SimpleNamespace(**dict(vars(self.H.C), M=types.SimpleNamespace(**dict(vars(self.H.C.M), unroll=spy))))
            H.bstats = dict(self.H.bstats, bump=jnp.float32(1.0))
            with mock.patch.object(SP, '_packed_batches', marked):
                self.assertFalse(self.pack(H, ck)['ok'], k)

    def test_non_finite_weight_is_rejected(self):
        self.H.params['head']['k'] = self.H.params['head']['k'].at[0].set(jnp.nan)
        for name, f in (('a', self.plain), ('b', self.pack)):
            with self.assertRaises(V.TechnicalError):
                self.save(f, name)
            self.assertFalse((self.root / name).exists())

    def test_sha_mismatch_missing_and_truncated_files_are_rejected(self):
        def bump(t):
            t['params']['k'][0] += 1

        def drop(t):
            del t['params']['out']
        cases = dict(sha=lambda ck: self.edit(ck, 'chain-head.flax_model', bump, rehash=False),
                     key=lambda ck: self.edit(ck, 'base.flax_model', drop),
                     missing=lambda ck: (ck.chmod(0o755), (ck / 'base.flax_model').unlink()),
                     truncated=lambda ck: ((ck / 'base.flax_model').chmod(0o644),
                                           (ck / 'base.flax_model').write_bytes((ck / 'base.flax_model').read_bytes()[:-9])))
        for name, damage in cases.items():
            ck, _ = self.save(self.pack, name)
            damage(ck)
            for f in (self.plain, self.pack):
                with self.subTest(name), self.assertRaises(Exception):
                    f(self.H, ck)

    def test_optimizer_key_and_sampler_are_still_checked(self):
        ck, _ = self.save(self.pack)
        opt, key, rng = self.H.opt_state, self.H.key, self.H.sampler
        self.H.opt_state = jax.tree.map(lambda x: x + 1, opt)
        self.assertFalse(self.pack(self.H, ck)['ok'])
        self.H.opt_state, self.H.key = opt, jax.random.PRNGKey(5)
        self.assertFalse(self.pack(self.H, ck)['ok'])
        self.H.key, self.H.sampler = key, Sampler(9)
        self.assertFalse(self.pack(self.H, ck)['ok'])
        self.H.sampler = rng
        self.assertTrue(self.pack(self.H, ck)['ok'])

    def test_skipped_steps_fail_the_check(self):
        ck, _ = self.save(self.pack)
        real = SP._packed_batches

        def lossy(*a):
            with contextlib.suppress(StopIteration):
                it = real(*a)
                next(it)
                yield from it
        with mock.patch.object(SP, '_packed_batches', lossy):
            res = self.pack(self.H, ck)
        self.assertFalse(res['ok'] or res['batched_steps_complete'])


if __name__ == '__main__':
    unittest.main()
