"""Device timing and numerics of the unchanged rlt_model on fixed inputs (no engine, no learning kept).

Runs in either environment (CPU: JAX 0.4.28 / Python 3.10; GPU: JAX 0.9.2 ROCm / Python 3.12) with the engine-free
copy of the model definitions (dev/gpu_shim). Fixed inputs: the start model, a 32-step PPO chunk built from rehearsal
sequence F0[0], and the first 8 rehearsal items of BlockSampler(seed 1). Writes timings and, for comparison, the
logits of 20 steps and the parameters after 8 consecutive updates.

  bench_device.py OUT_PREFIX
"""
import json
import os
import sys
import time

REPO = os.environ['ARTMAGE_REPO']
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_shim'))
sys.path.insert(1, os.environ['ARTMAGE_PRIVATE_RUNTIME'] + '/agent')
sys.path.append(REPO + '/experiments/artmage-rl-training-20261112/code')
import numpy as np  # noqa: E402
import jax  # noqa: E402
jax.config.update('jax_default_matmul_precision', 'highest')
import jax.numpy as jnp  # noqa: E402
import hb_data as HD  # noqa: E402
import rlt_model as M  # noqa: E402
import rlt_train as RT  # noqa: E402

out = dict(jax=jax.__version__, devices=[str(d) for d in jax.devices()], python=sys.version.split()[0])
params, bstats, _ = M.load_pair(REPO + '/experiments/artmage-rl-training-20261112/train/candidate/base.flax_model',
                                REPO + '/experiments/artmage-rl-training-20261112/train/candidate/chain-head.flax_model')
opt = M.make_optimizer()
state = opt.init(params)
existing, names, pairs, stats = HD.load()
length = max([len(s['labels']) for g in existing for s in existing[g]] + [len(s['labels']) for g in pairs for p in pairs[g] for _, _, s in p['hands']])
seq = existing['F0'][0]
rng = np.random.default_rng(0)
steps = [dict(obs={k: seq[k][t] for k in M.OBS_KEYS}, chain=seq['chain'][t], action=int(seq['labels'][t]),
              logits=np.zeros(128, np.float32), controlled=False, first=t == 0,
              pre_state=tuple(np.zeros((1, 512), np.float32) for _ in range(2)), advantage=float(rng.normal()), target=float(rng.normal()))
         for t in range(32)]
chunk = RT.to_device(jnp, RT.chunk_arrays(steps, steps[0], 32, M.OBS_KEYS))
sampler = HD.BlockSampler(existing, pairs, 1)
rehs = []
for _ in range(8):
    item = sampler.next()
    reh, _ = HD.make_batch(existing, pairs, item, length)
    reh['source'] = np.array(RT.source_index(item), np.int32)
    rehs.append(RT.to_device(jnp, reh))
# inference latency (batch 1, one decision)
st = M.init_state(1)
o = {k: jnp.asarray(seq[k][0:1]) for k in M.OBS_KEYS}
ch = jnp.asarray(seq['chain'][0:1])
M.infer(params, bstats, st, o, ch)[1].block_until_ready()
t = time.time()
for _ in range(200):
    st2, lg, v = M.infer(params, bstats, st, o, ch)
    lg.block_until_ready()
out['infer_ms'] = (time.time() - t) / 200 * 1000
# logits of 20 consecutive steps from the start params
st = M.init_state(1)
logits = []
for t_ in range(20):
    o = {k: jnp.asarray(seq[k][t_:t_ + 1]) for k in M.OBS_KEYS}
    st, lg, _ = M.infer(params, bstats, st, o, jnp.asarray(seq['chain'][t_:t_ + 1]))
    logits.append(np.asarray(lg)[0])
np.save(sys.argv[1] + '-logits.npy', np.stack(logits))
print('STAGE infer', json.dumps(dict(infer_ms=out['infer_ms'])), flush=True)
fn = jax.jit(lambda p, o, c, r: M.update_step(p, o, bstats, c, r, opt, 9))
t = time.time()
p, s, m = fn(params, state, chunk, rehs[0])
jax.block_until_ready(p)
out['update_compile_plus_first_s'] = time.time() - t
p, s = params, state
times, metrics = [], []
for r in rehs:
    t = time.time()
    p, s, m = fn(p, s, chunk, r)
    jax.block_until_ready(p)
    times.append(time.time() - t)
    metrics.append({k: float(np.asarray(m[k])) for k in ('loss', 'pg', 'v', 'reh_ce', 'combined_grad', 'base_update', 'head_update')})
out['update_step_s'] = times
out['metrics'] = metrics
flat = np.concatenate([np.asarray(x, np.float32).ravel() for x in jax.tree.leaves(p)])
np.savez(sys.argv[1] + '.npz', params_after_8=flat,
         start=np.concatenate([np.asarray(x, np.float32).ravel() for x in jax.tree.leaves(params)]))
print(json.dumps(out), flush=True)
with open(sys.argv[1] + '.json', 'w') as handle:
    json.dump(out, handle, indent=1)
