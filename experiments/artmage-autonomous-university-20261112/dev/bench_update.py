"""Timing of the unchanged rlt_model.update_step and infer on this machine (no engine duel, no learning kept).

  bench_update.py OUT.json   (XLA_FLAGS / thread settings come from the environment)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ['ARTMAGE_CODE'])
REPO = os.environ['ARTMAGE_REPO']
sys.path.append(REPO + '/experiments/artmage-rl-training-20261112/code')
import numpy as np  # noqa: E402

import artmage_entry as E  # noqa: E402,F401
import jax  # noqa: E402
jax.config.update('jax_default_matmul_precision', 'highest')
import jax.numpy as jnp  # noqa: E402
import hb_data as HD  # noqa: E402
import rlt_model as M  # noqa: E402
import rlt_train as RT  # noqa: E402

out = dict(xla_flags=os.environ.get('XLA_FLAGS', ''), devices=[str(d) for d in jax.devices()])
params, bstats, _ = M.load_pair(REPO + '/experiments/artmage-rl-training-20261112/train/candidate/base.flax_model',
                                REPO + '/experiments/artmage-rl-training-20261112/train/candidate/chain-head.flax_model')
opt = M.make_optimizer()
state = opt.init(params)
existing, names, pairs, stats = HD.load()
length = max([len(s['labels']) for g in existing for s in existing[g]] + [len(s['labels']) for g in pairs for p in pairs[g] for _, _, s in p['hands']])
seq = existing['F0'][0]
steps = [dict(obs={k: seq[k][t] for k in M.OBS_KEYS}, chain=seq['chain'][t], action=int(seq['labels'][t]), logits=np.zeros(128, np.float32),
              controlled=False, first=t == 0, pre_state=tuple(np.zeros((1, 512), np.float32) for _ in range(2)), advantage=0.1, target=0.0)
         for t in range(32)]
chunk = RT.chunk_arrays(steps, steps[0], 32, M.OBS_KEYS)
sampler = HD.BlockSampler(existing, pairs, 1)
item = sampler.next()
reh, _ = HD.make_batch(existing, pairs, item, length)
reh['source'] = np.array(RT.source_index(item), np.int32)
fn = jax.jit(lambda p, o, c, r: M.update_step(p, o, bstats, c, r, opt, 9))
c_dev, r_dev = RT.to_device(jnp, chunk), RT.to_device(jnp, reh)
t = time.time()
p2, s2, m = fn(params, state, c_dev, r_dev)
jax.block_until_ready(p2)
out['update_compile_plus_first_s'] = time.time() - t
times = []
for _ in range(4):
    t = time.time()
    p2, s2, m = fn(params, state, c_dev, r_dev)
    jax.block_until_ready(p2)
    times.append(time.time() - t)
out['update_step_s'] = times
st = M.init_state(1)
o = {k: jnp.asarray(seq[k][0:1]) for k in M.OBS_KEYS}
ch = jnp.asarray(seq['chain'][0:1])
M.infer(params, bstats, st, o, ch)[1].block_until_ready()
t = time.time()
for _ in range(100):
    st2, lg, v = M.infer(params, bstats, st, o, ch)
    lg.block_until_ready()
out['infer_ms'] = (time.time() - t) * 10
out['rehearsal_length'] = length
print(json.dumps(out), flush=True)
with open(sys.argv[1], 'w') as handle:
    json.dump(out, handle, indent=1)
