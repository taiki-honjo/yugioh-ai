"""Which part of rlt_model.update_step fails on the device (one part per process; a crash ends only that process).

  probe_gpu_parts.py PART   PART in: ppo_fwd ppo_grad reh_fwd reh_vjp reh_vjp_masked opt_update update
"""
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

part = sys.argv[1]
params, bstats, _ = M.load_pair(REPO + '/experiments/artmage-rl-training-20261112/train/candidate/base.flax_model',
                                REPO + '/experiments/artmage-rl-training-20261112/train/candidate/chain-head.flax_model')
existing, names, pairs, stats = HD.load()
seq = existing['F0'][0]
steps = [dict(obs={k: seq[k][t] for k in M.OBS_KEYS}, chain=seq['chain'][t], action=int(seq['labels'][t]), logits=np.zeros(128, np.float32),
              controlled=False, first=t == 0, pre_state=tuple(np.zeros((1, 512), np.float32) for _ in range(2)), advantage=0.1, target=0.0)
         for t in range(32)]
chunk = RT.to_device(jnp, RT.chunk_arrays(steps, steps[0], 32, M.OBS_KEYS))
item = HD.BlockSampler(existing, pairs, 1).next()
reh, _ = HD.make_batch(existing, pairs, item, 115)
reh = RT.to_device(jnp, reh)
fns = {
    'ppo_fwd': lambda: M.ppo_loss(params, bstats, chunk)[0],
    'ppo_grad': lambda: jax.grad(lambda p: M.ppo_loss(p, bstats, chunk)[0])(params),
    'reh_fwd': lambda: M.rehearsal_step_ce(params, bstats, reh)[0],
    'reh_vjp': lambda: jax.vjp(lambda p: M.rehearsal_step_ce(p, bstats, reh), params, has_aux=True)[1](jnp.ones_like(reh['loss']))[0],
    'opt_update': lambda: M.make_optimizer().update(params, M.make_optimizer().init(params), params)[0],
    'reh_vjp_masked': lambda: [jax.vjp(lambda p: M.rehearsal_step_ce(p, bstats, reh), params, has_aux=True)[1](
        jnp.zeros_like(reh['loss']).at[:, j].set(reh['loss'][:, j]))[0] for j in range(2)],
}
if part == 'update':
    reh['source'] = jnp.asarray(np.array(RT.source_index(item), np.int32))
    opt = M.make_optimizer()
    st = opt.init(params)
    fns['update'] = lambda: M.update_step(params, st, bstats, chunk, reh, opt, 9)[0]
f = jax.jit(fns[part])
t = time.time()
jax.block_until_ready(f())
c = time.time() - t
t = time.time()
jax.block_until_ready(f())
print('PART', part, 'ok', 'first', round(c, 1), 's', 'second', round(time.time() - t, 3), 's', flush=True)
