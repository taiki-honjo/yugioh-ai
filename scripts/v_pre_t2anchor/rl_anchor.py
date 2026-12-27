"""Turn-1 anchor for the PPO loss (2026-12-13, docs/claude-training-efficiency-proposals-2026-12-13.md B-3.3 / B-3.4;
user: 「この先のやつを進めていい」 after the Elfnotes run run-elfnotes-handtraps-sb-20261213 lost its openings during RL:
start 281/347 (hand-trap openings 47/66) -> s0010 234 (22/66) -> s0040 108, while the training demos stayed at 0.999).

Opt-in: run config "anchor": {"kl_coef": c, "ent_coef_turn1": e}. Absent = unchanged.
On the learner's own turn-1 decisions (observation global_[4] = turn count == 1 and global_[7] = it is my turn == 1; the
decisions the opening tests measure, here on the real random hands of the training games):
  - KL(reference || current) of the action distributions, reference = the run's start policy (after stage 1), weighted
    per decision like the policy-gradient term (sum over masked steps / number of masked steps) times kl_coef;
  - the entropy bonus uses ent_coef_turn1 instead of ent_coef.
Every other term of rlt_model.ppo_loss is unchanged (same code below). The reference logits come in the chunk as
chunk['ref_logits'] (computed by the trainer with the reference params, gradient stopped); without that key the loss is
exactly the original one. Logged in addition: ref_kl_turn1 (mean KL over turn-1 decisions), turn1_steps.
The reference unroll starts from the chunk's LSTM state (the current policy's state at the chunk start); after an
episode start (first) both start from zero, so the opening decisions of a game see the reference's own state.
2026-12-15 (Codex review §4): with elf_train config anchor.own_state the chunk carries ref_init_state (the reference's own
state at the chunk start, kept during the collection by scripts/rl_parallel.py) and make_ref_fn starts from it.
"""


def make_ppo_loss(M, base_loss, kl_coef, ent_coef_turn1):
    import jax
    import jax.numpy as jnp
    CONFIG = M.CONFIG

    def ppo_loss(params, batch_stats, chunk):
        if 'ref_logits' not in chunk:
            return base_loss(params, batch_stats, chunk)
        logits, values = M.unroll(params, batch_stats, chunk['init_state'], chunk, chunk['first'])
        logp = jax.nn.log_softmax(logits, -1)
        old_logp = jax.nn.log_softmax(chunk['old_logits'], -1)
        a = chunk['actions'][..., None]
        ratio = jnp.exp(jnp.take_along_axis(logp, a, -1)[..., 0] - jnp.take_along_axis(old_logp, a, -1)[..., 0])
        adv = jax.lax.stop_gradient(chunk['advantages'])
        clipped = jnp.fmin(ratio * adv, jnp.clip(ratio, 1 - CONFIG['clip_coef'], 1 + CONFIG['clip_coef']) * adv)
        clipped = jnp.where(adv >= 0, clipped, jnp.fmax(clipped, CONFIG['dual_clip_coef'] * adv))
        pg = -clipped
        v = M.value_loss(values, chunk['targets'])
        p = jnp.exp(logp)
        ent = -jnp.sum(jnp.where(p > 0, p * logp, 0.0), -1)
        approx_kl = (ratio - 1) - jnp.log(ratio)
        mask = chunk['mask']
        n = jnp.maximum(jnp.sum(mask), 1.0)
        g = chunk['global_']
        turn1 = ((g[..., 4] == 1) & (g[..., 7] == 1)).astype(jnp.float32) * mask
        ref_logp = jax.nn.log_softmax(jax.lax.stop_gradient(chunk['ref_logits']), -1)
        ref_p = jnp.exp(ref_logp)
        ref_kl = jnp.sum(jnp.where(ref_p > 0, ref_p * (ref_logp - logp), 0.0), -1)
        ent_w = jnp.where(turn1 > 0, ent_coef_turn1, CONFIG['ent_coef'])
        ent_term = jnp.sum(ent_w * ent * mask) / n
        kl_term = jnp.sum(ref_kl * turn1) / n
        n1 = jnp.sum(turn1)
        pg, v, ent, kl = [jnp.sum(x * mask) / n for x in (pg, v, ent, approx_kl)]
        loss = pg - ent_term + CONFIG['vf_coef'] * v + kl_coef * kl_term
        return loss, dict(pg=pg, v=v, ent=ent, approx_kl=kl, steps=jnp.sum(mask),
                          clipfrac=jnp.sum((jnp.abs(ratio - 1) > CONFIG['clip_coef']) * mask) / n,
                          ref_kl_turn1=jnp.sum(ref_kl * turn1) / jnp.maximum(n1, 1.0), turn1_steps=n1)
    return ppo_loss


def make_ref_fn(M):
    """2026-12-15: a chunk with 'ref_init_state' (elf_train config anchor.own_state: the reference model's own LSTM state at
    the chunk start, kept during the collection) starts the reference unroll from it; without that key, as before, from
    the chunk's init_state (the learner's state)."""
    import jax
    return jax.jit(lambda p, bs, c: jax.lax.stop_gradient(M.unroll(p, bs, c.get('ref_init_state', c['init_state']), c, c['first'])[0]))
