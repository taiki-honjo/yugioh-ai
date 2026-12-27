"""Keep the battle policy during stage-1 imitation (2026-12-13, docs/claude-training-efficiency-proposals-2026-12-13.md
B-4.1; user: 「1,2は行ってみて」).

Why: run-elfnotes-handtraps-sb-20261213 started from the adopted s0080 (mean score rate .314 on the same yardstick) and
6000 rehearsal-only imitation steps on the demos (turn-1 openings + hand-trap lines) took it to .251 before RL began:
the demo loss only sees turn-1 decisions, nothing holds the rest of the game in place.

Opt-in: run config imitation.distill = {"decisions_per_opponent": n, "beta": b, "chunks_per_step": k, "opponents": [...]}.
Absent = unchanged. Before stage 1 the trainer plays n decisions against each listed pool opponent (default: the
schedule; 'self' = the start model) with the start params (no updates), cuts the learner's windows into the PPO
chunks (rlt_train.chunk_arrays) and stores the start policy's logits for them (reference unroll, gradient stopped).
Each stage-1 step then adds, to the rehearsal gradient lam * g_reh, the gradient of
    b * KL(start || current) averaged over the learner's own decisions of k buffer chunks with turn count != 1
(global_[4]; turn-1 decisions are left to the demos, which is what the imitation is for). Same unroll / state handling
as scripts/rl_anchor.py (chunk init_state = the start policy's LSTM state at the chunk start).
"""


def _kl_terms(M, params, batch_stats, chunk):
    import jax
    import jax.numpy as jnp
    logits, _ = M.unroll(params, batch_stats, chunk['init_state'], chunk, chunk['first'])
    logp = jax.nn.log_softmax(logits, -1)
    ref_logp = jax.nn.log_softmax(jax.lax.stop_gradient(chunk['ref_logits']), -1)
    ref_p = jnp.exp(ref_logp)
    kl = jnp.sum(jnp.where(ref_p > 0, ref_p * (ref_logp - logp), 0.0), -1)
    w = chunk['mask'] * (chunk['global_'][..., 4] != 1).astype(jnp.float32)
    n = jnp.maximum(jnp.sum(w), 1.0)
    agree = (jnp.argmax(logits, -1) == jnp.argmax(chunk['ref_logits'], -1)).astype(jnp.float32)
    return jnp.sum(kl * w) / n, dict(distill_steps=jnp.sum(w), distill_agree=jnp.sum(agree * w) / n)


def make_distill_step(M, beta):
    """= rl_speedup.make_imitation_step (one rehearsal VJP, g = lam * g_reh) plus beta * grad of the buffer KL."""
    import jax
    import jax.numpy as jnp
    import optax

    def distill_step(params, opt_state, batch_stats, reh, chunk, optimizer):
        lam = M.CONFIG['rehearsal_lambda']
        ce, vjp, hit = jax.vjp(lambda p: M.rehearsal_step_ce(p, batch_stats, reh), params, has_aux=True)
        mask = reh['loss']
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        g_reh = vjp(mask / denom)[0]
        (kl, aux), g_kl = jax.value_and_grad(lambda p: _kl_terms(M, p, batch_stats, chunk), has_aux=True)(params)
        total = jax.tree.map(lambda a, b: lam * a + beta * b, g_reh, g_kl)
        updates, opt_state = optimizer.update(total, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, opt_state, dict(reh_ce=jnp.sum(ce * mask) / denom, reh_acc=jnp.sum(hit * mask) / denom,
                                           reh_steps=jnp.sum(mask), reh_grad_weighted=lam * M.tree_norm(g_reh),
                                           distill_kl=kl, distill_grad_weighted=beta * M.tree_norm(g_kl),
                                           combined_grad=M.tree_norm(total), **aux)
    return distill_step


def make_metrics(M):
    import jax
    return jax.jit(lambda p, bs, c: _kl_terms(M, p, bs, c))


def batch(chunks, idx):
    """Stack chunks (each [T, 1], init_state ((1, 512), (1, 512))) along the batch axis."""
    import numpy as np
    out = {}
    for k in chunks[idx[0]]:
        if k == 'init_state':
            out[k] = tuple(np.concatenate([chunks[i][k][j] for i in idx], 0) for j in range(len(chunks[idx[0]][k])))
        else:
            out[k] = np.concatenate([chunks[i][k] for i in idx], 1)
    return out
