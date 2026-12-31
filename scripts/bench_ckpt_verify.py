"""チェックポイント保存・検証の時間内訳と、speedup.batched_verify の従来方式・pack 方式の一致を実物のモデルと手本で測る。

学習はしない。結果は <out-dir>/result.json。保存したチェックポイントは測定後に消す（--keep で残す）。
  WORK=<リポジトリ内のフォルダ> PREFIX=ckbench NAME=cpu GPU=0 CPUS=4 MEM=3500M \
    scripts/docker/train_container.sh <リポジトリ>/scripts/bench_ckpt_verify.py <out-dir> <学習ランのフォルダ> <checkpoint id> [--sequences 48] [--batch 4] [--pack 2] [--arena 3] [--tamper]
--sequences 0 は手本を全部使う（R8 で観測だけで約 3.6 GiB）。既定は一覧からの等間隔の抜き取り。
--batch 32 は R8 の設定だが、CPU の MEM=3500M には収まらない（2026-12-31 に 8 でも OOM）。
"""
import argparse
import collections
import json
import os
from pathlib import Path
import shutil
import sys
import time
import types

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('run')
ap.add_argument('checkpoint')
ap.add_argument('--sequences', type=int, default=48)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--pack', type=int, default=2)
ap.add_argument('--arena', type=int, default=3, help='1 手ずつ見る本数。学習の設定は 24')
ap.add_argument('--trace', action='store_true', help='区切りごとに最大 RSS を出す')
ap.add_argument('--tamper', action='store_true', help='最後に、壊した重みを両方式が拒否するかも見る')
ap.add_argument('--keep', action='store_true')
args = ap.parse_args()
OUT, RUN = Path(args.out).resolve(), Path(args.run).resolve()
ASSETS = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
SCRIPTS = Path(__file__).resolve().parent
# 以下の import 順とパスは elf_train.py と同じ（rl_speedup だけはこの作業ツリーのもの）
os.environ['ARTMAGE_COMPAT_ROOT'] = '/home/hatk8/projects/yugioh-ai'
sys.path.insert(0, str(ASSETS / 'experiments/elfnotes-rl-20261114/code'))
sys.path.insert(0, str(SCRIPTS))
import artmage_rl_backend_v2 as V  # noqa: E402
sys.path.insert(0, str(ASSETS / 'experiments/artmage-autonomous-university-gpu-20261112/code'))
import artmage_entry as E  # noqa: E402
sys.path.append(str(ASSETS / V.OLD_RL / 'code'))
import jax  # noqa: E402
jax.config.update('jax_default_matmul_precision', 'highest')
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax.serialization import msgpack_restore, msgpack_serialize  # noqa: E402
import rlt_model as M  # noqa: E402
import pilot_data as PD  # noqa: E402
import fast_unroll  # noqa: E402
M.unroll = fast_unroll.make(M)
import rl_speedup as SP  # noqa: E402

assert Path(SP.__file__).resolve().parent == SCRIPTS, SP.__file__
CFG = json.loads((RUN / 'config.json').read_text())
CK = RUN / 'checkpoints' / args.checkpoint
SPENT, PEAK = collections.Counter(), collections.Counter()


def rss_mib():
    return int(next(line for line in open('/proc/self/status') if line.startswith('VmHWM')).split()[1]) // 1024


def timed(owner, name, label):
    f = getattr(owner, name)

    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            SPENT[label] += time.perf_counter() - t
            PEAK[label] = max(PEAK[label], rss_mib())
            if args.trace:
                print('TRACE', label, rss_mib(), flush=True)
    setattr(owner, name, wrap)


def on_compile(event, seconds, **_):
    if event.startswith('/jax/core/compile/'):
        SPENT['jax:' + event.rsplit('/', 1)[1]] += seconds


jax.monitoring.register_event_duration_secs_listener(on_compile)


def demos():
    """elf_train.load_demos と同じ並び（repeat は同じ物体の繰り返し）。--sequences 分だけ読む。"""
    rows = []
    base = ASSETS / CFG['elf_base_demos']
    for r in json.loads((base / 'train-index.json').read_text()):
        if r['ok']:
            rows.append((base / 'train' / r['case_id'], 1))
    for spec in CFG.get('elf_extra_demos', []):
        d = ASSETS / spec['path']
        rows += [(d / 'train' / r['case_id'], int(spec.get('repeat', 1)))
                 for r in json.loads((d / 'train-index.json').read_text()) if r['ok']]
    if args.sequences and args.sequences < len(rows):
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, args.sequences).round().astype(int)]
    seqs = []
    for path, repeat in rows:
        with np.load(path / 'observations.npz') as z:
            s = {k: z[k] for k in z.files if k != 'turn'}
        s['loss'] = s['loss'] * (s['message'] != PD.POSITION_MESSAGE)
        seqs += [s] * repeat
    return seqs


class Sampler:
    def __init__(self, n):
        self.n, self.rng = n, np.random.default_rng(1)

    def next(self):
        return ('demo', tuple(int(x) for x in self.rng.integers(0, self.n, 2)))


class Trainer:
    """save_checkpoint / verify_saved が読む属性だけ。"""
    restore_opt = V.Trainer.restore_opt

    def __init__(self):
        self.C = types.SimpleNamespace(E=E, jax=jax, jnp=jnp, np=np, M=M, features=None,
                                       cfg=dict(training=dict(verify_logit_tolerance=0.0)))
        want = V.read_json(CK / 'manifest.json')['files']
        for name in ('base.flax_model', 'chain-head.flax_model', 'opt_state.msgpack'):
            assert V.sha(CK / name) == want[name], name
        self.params, self.bstats, self.original_base = M.load_pair(CK / 'base.flax_model', CK / 'chain-head.flax_model')
        self.optimizer = optax.apply_if_finite(optax.chain(
            optax.clip_by_global_norm(M.CONFIG['max_grad_norm']),
            optax.adam(CFG['ppo']['learning_rate'], eps=M.CONFIG['adam_eps'])), max_consecutive_errors=10)
        self.opt_state = jax.device_put(self.restore_opt(CK / 'opt_state.msgpack'))
        self.key = jnp.asarray(V.read_json(CK / 'rng.json')['key'], jnp.uint32)
        self.seqs = demos()
        self.existing, self.pairs = {'demo': self.seqs}, {}
        self.sampler, self.sampler_counts = Sampler(len(self.seqs)), {}

    def sampler_state(self):
        return dict(rng=self.sampler.rng.bit_generator.state, existing_rng=None, queue=[])

    def restore_sampler(self, state):
        s = Sampler(len(self.seqs))
        s.rng.bit_generator.state = state['rng']
        return s


timed(M, 'save_pair', 'save_pair')
timed(V, 'sha', 'sha256(manifest)')
timed(E, 'create_policy', 'arena:create_policy(sha+load)')
timed(M, 'load_pair', 'load_pair')
timed(Trainer, 'restore_opt', 'restore_opt')
timed(PD, 'batch', 'PD.batch')
H = Trainer()
lengths = [len(s['labels']) for s in H.seqs]
unique = [len(s['labels']) for s in {id(s): s for s in H.seqs}.values()]
B, P = args.batch, args.pack
K = args.arena
result = dict(device=str(jax.devices()[0]), checkpoint=str(CK), sequences=len(lengths), unique=len(unique), max_length=max(lengths),
              decisions=sum(lengths), unique_decisions=sum(unique), batch=B, pack=P, batches_plain=-(-len(lengths) // B),
              batches_pack=-(-len(SP.pack_rows(unique, P * max(lengths))) // (B // P)), runs=[])
print('DATA', json.dumps(result), 'peak_rss_mib', rss_mib(), dict(PEAK), flush=True)
MODES = dict(plain=SP.make_verify_saved_batched(V, B, K), pack=SP.make_verify_saved_batched(V, B, K, pack=P))
arena_only = SP.make_verify_saved
root = OUT / 'checkpoints'
root.mkdir(parents=True, exist_ok=True)


def timed_arena(sub):
    f = arena_only(sub)

    def run(H_, ck):
        t = time.perf_counter()
        try:
            return f(H_, ck)
        finally:
            SPENT['arena_and_state_total'] += time.perf_counter() - t
    return run


SP.make_verify_saved = timed_arena
for i, mode in enumerate(['plain', 'pack', 'plain', 'pack']):
    SPENT.clear()
    V.verify_saved = MODES[mode]
    t = time.perf_counter()
    ck, ver = V.save_checkpoint(H, root, f'{i}-{mode}-{int(time.time())}', {}, dict(run='bench'))
    row = dict(mode=mode, total=round(time.perf_counter() - t, 2), spent={k: round(v, 2) for k, v in sorted(SPENT.items())}, verification=ver, peak_rss_mib=dict(PEAK, end=rss_mib()))
    result['runs'].append(row)
    print('RUN', json.dumps(row), flush=True)
    if not args.keep:
        shutil.rmtree(ck)
a, b = result['runs'][2]['verification'], result['runs'][3]['verification']
result['same'] = {k: a[k] == b[k] for k in a if k != 'verify'}
want = V.read_json(CK / 'manifest.json')['files']
result['same_sha256_as_source'] = b['base_sha256'] == want['base.flax_model'] and b['head_sha256'] == want['chain-head.flax_model']

# 同じ手本の logits が、詰めても詰めなくても丸めの範囲で同じか（状態のリセットの確認）
probe = list({id(s): s for s in H.seqs}.values())[:B]
T = max(lengths)
plain = [np.asarray(H._verify_unroll(H.params, H.bstats, dict(b_)))[:, :n] for b_, n in SP._plain_batches(np, PD, probe, B, T)]
alone = [plain[i // B][:len(s['labels']), i % B] for i, s in enumerate(probe)]
rows, R = SP.pack_rows([len(s['labels']) for s in probe], P * T), B // P
diffs, argmax_eq = [], True
for j, (b_, n) in enumerate(SP._packed_batches(np, PD, probe, R, P * T)):
    out = np.asarray(H._verify_unroll_packed(H.params, H.bstats, dict(b_)))
    for c, row in enumerate(rows[j * R:j * R + n]):
        at = 0
        for i in row:
            m = len(alone[i])
            legal = probe[i]['actions_'][..., 3] != 0
            seg = out[at:at + m, c]
            diffs.append(float(np.abs(seg - alone[i])[legal].max()))
            argmax_eq &= bool((seg.argmax(-1) == alone[i].argmax(-1)).all())
            at += m
result['pack_vs_plain_max_abs_logit_diff'] = max(diffs)
result['pack_vs_plain_argmax_equal'] = bool(argmax_eq)
result['ok'] = bool(
    all(result['same'].values()) and result['same_sha256_as_source']
    and all(r['verification']['ok'] for r in result['runs'])
    and result['pack_vs_plain_argmax_equal']
    and result['pack_vs_plain_max_abs_logit_diff'] <= 1e-4)
if args.tamper:
    V.verify_saved = MODES['pack']
    ck, _ = V.save_checkpoint(H, root, f'tamper-{int(time.time())}', {}, dict(run='bench'))
    original = H.params
    H.params = dict(original, head=jax.tree.map(lambda x: x + 1e-3, original['head']))  # memory 側の行動ヘッドだけ
    result['tamper'] = dict(memory={m: f(H, ck) for m, f in MODES.items()})
    H.params = original
    path = ck / 'base.flax_model'  # ファイルの重み 1 個を 1 ulp 変え、manifest の SHA256 も合わせる
    tree = jax.tree.map(np.array, msgpack_restore(path.read_bytes()))
    leaf = jax.tree.leaves(tree['params'])[0]
    leaf.flat[0] = np.nextafter(leaf.flat[0], np.float32(np.inf), dtype=leaf.dtype)
    for p in (path, ck / 'manifest.json'):
        os.chmod(p, 0o644)
    path.write_bytes(msgpack_serialize(tree))
    manifest = V.read_json(ck / 'manifest.json')
    manifest['files']['base.flax_model'] = V.sha(path)
    V.write_json(ck / 'manifest.json', manifest)
    result['tamper']['one_ulp_in_file'] = {m: f(H, ck) for m, f in MODES.items()}
    result['ok'] &= not any(v['ok'] for case in result['tamper'].values() for v in case.values())
    if not args.keep:
        shutil.rmtree(ck)
(OUT / 'result.json').write_text(json.dumps(result, indent=1) + '\n')
print('RESULT', json.dumps({k: v for k, v in result.items() if k not in ('runs', 'tamper')}), flush=True)
