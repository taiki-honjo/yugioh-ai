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

2026-12-26 turn-2 anchor (experiments/yummy-map40b-20261223/train_map40b/diag_r3_regression/report.md: the going-second
losses came from the learner's own turn 2, which nothing protected). Opt-in, absent or 0 = exactly the loss, metrics and
reference unrolls above:
  config "anchor": {..., "kl_coef_turn2_second": c2, "turn2_second_phases": "main" (default) | "all"}
adds c2 * sum(KL(reference || current) over the anchored decisions) / (number of masked steps) to the loss. Anchored = the
learner's decisions (mask) in its own turn 2, i.e. global_[4] == 2 and global_[7] == 1: only the player going second has a turn
2 of its own. "main" keeps those with global_[5] in MAIN_PHASES (every decision taken there: idle commands, chains, targets,
materials, zones); "all" keeps the whole turn. The entropy bonus there stays ent_coef. Logged in addition:
ref_kl_turn2_second (mean KL over these decisions), turn2_second_steps.
global_ (uint8; ygoenv ygopro.h _set_obs_global): [4] min(turn count, 16), one count over both players' turns; [5] phase id,
0-based in the order Draw 0, Standby 1, Main 1 = 2, Battle Start 3, Battle Step 4, Damage 5, Damage Calculation 6, Battle 7,
Main 2 = 8, End 9 (the engine does not announce the steps inside the battle phase: observations show 3 for all of it);
[6] the observing player is player 0 (goes first); [7] it is the observing player's turn. Checked against the engine's own
state in 12 real games: experiments/yummy-map40b-20261223/train_map40b/t2anchor/check_global_live.py.
elf_train.py passes only kl_coef and ent_coef_turn1 and stays unchanged (its sha256 is recorded as provenance), so the new keys
are read from the calling trainer module's CFG (see trainer_globals).
  - speedup.skip_ref_no_turn1: elf_train.with_ref tests only for turn-1 decisions and would hand a chunk with turn-2 decisions
    its own collection logits as the reference (a wrong anchor term, no error). With the turn-2 anchor on, make_ppo_loss turns
    that test off in the trainer module (its SPEED name is bound to a copy; CFG, hence the logged config, is unchanged) and the
    function from make_ref_fn makes the decision instead: old_logits only for a chunk with neither kind of decision.
  - imitation.distill calls make_ref_fn too, for chunks whose other decisions need the real reference: with it configured,
    nothing is skipped.
  - anchor.own_state keeps the reference's own LSTM state only until turn 1 is over; a chunk that starts later uses the
    learner's state at the chunk start, as without own_state.
"""
MAIN_PHASES = (2, 8)
ANCHOR_KEYS = {'kl_coef', 'ent_coef_turn1', 'reference', 'own_state', 'kl_coef_turn2_second', 'turn2_second_phases'}


def trainer_globals(M):
    """Globals of the trainer module (elf_train) two frames up, i.e. of the caller of the function that calls this; {} when
    the caller is not a trainer with this model module and a config (check scripts, tests of the bare functions)."""
    import sys
    g = sys._getframe(2).f_globals
    return g if g.get('M') is M and isinstance(g.get('CFG'), dict) else {}


def turn2_config(cfg):
    """Run config -> (coefficient, phase ids or None for the whole turn), or None when the turn-2 anchor is off."""
    import math
    anchor = cfg.get('anchor') or {}
    if unknown := sorted(k for k in anchor if 'turn2' in k and k not in ANCHOR_KEYS):
        raise ValueError(f'unknown anchor keys {unknown}')
    coef, phases = anchor.get('kl_coef_turn2_second', 0.0), anchor.get('turn2_second_phases', 'main')
    if isinstance(coef, bool) or not isinstance(coef, (int, float)) or not math.isfinite(coef) or coef < 0:
        raise ValueError(f'anchor.kl_coef_turn2_second must be a finite number >= 0, got {coef!r}')
    if phases not in ('main', 'all'):
        raise ValueError(f"anchor.turn2_second_phases must be 'main' or 'all', got {phases!r}")
    return (float(coef), MAIN_PHASES if phases == 'main' else None) if coef > 0 else None


def turn1_own(g):
    return (g[..., 4] == 1) & (g[..., 7] == 1)


def turn2_second(g, phases):
    """Boolean mask over global_ rows (numpy or jax): own turn 2 of the player going second, in the given phases."""
    own = (g[..., 4] == 2) & (g[..., 7] == 1)
    if phases is None:
        return own
    in_phase = g[..., 5] == phases[0]
    for p in phases[1:]:
        in_phase = in_phase | (g[..., 5] == p)
    return own & in_phase


def make_ppo_loss(M, base_loss, kl_coef, ent_coef_turn1):
    import jax
    import jax.numpy as jnp
    CONFIG = M.CONFIG
    trainer = trainer_globals(M)
    turn2 = turn2_config(trainer.get('CFG', {}))
    if turn2 and trainer.get('SPEED', {}).get('skip_ref_no_turn1'):
        trainer['SPEED'] = dict(trainer['SPEED'], skip_ref_no_turn1=False)  # make_ref_fn skips instead

    def ppo_loss(params, batch_stats, chunk):
        if 'ref_logits' not in chunk:
            return base_loss(params, batch_stats, chunk)
        logits, values = M.unroll(params, batch_stats, chunk['init_state'], chunk, chunk['first'])
        logp = jax.nn.log_softmax(logits, -1)
        old_logp = jax.nn.log_softmax(chunk['old_logits'], -1)
        mask = chunk['mask']
        a = chunk['actions'][..., None]
        log_ratio = jnp.where(
            mask > 0,
            jnp.take_along_axis(logp, a, -1)[..., 0] - jnp.take_along_axis(old_logp, a, -1)[..., 0],
            0.0,
        )
        ratio = jnp.exp(log_ratio)
        adv = jax.lax.stop_gradient(chunk['advantages'])
        clipped = jnp.fmin(ratio * adv, jnp.clip(ratio, 1 - CONFIG['clip_coef'], 1 + CONFIG['clip_coef']) * adv)
        clipped = jnp.where(adv >= 0, clipped, jnp.fmax(clipped, CONFIG['dual_clip_coef'] * adv))
        pg = -clipped
        v = M.value_loss(values, chunk['targets'])
        p = jnp.exp(logp)
        ent = -jnp.sum(jnp.where(p > 0, p * logp, 0.0), -1)
        approx_kl = (ratio - 1) - log_ratio
        n = jnp.maximum(jnp.sum(mask), 1.0)
        g = chunk['global_']
        turn1 = turn1_own(g).astype(jnp.float32) * mask
        ref_logp = jax.nn.log_softmax(jax.lax.stop_gradient(chunk['ref_logits']), -1)
        ref_p = jnp.exp(ref_logp)
        ref_kl = jnp.sum(jnp.where(ref_p > 0, ref_p * (ref_logp - logp), 0.0), -1)
        ent_w = jnp.where(turn1 > 0, ent_coef_turn1, CONFIG['ent_coef'])
        ent_term = jnp.sum(ent_w * ent * mask) / n
        kl_term = jnp.sum(ref_kl * turn1) / n
        n1 = jnp.sum(turn1)
        pg, v, ent, kl = [jnp.sum(x * mask) / n for x in (pg, v, ent, approx_kl)]
        loss = pg - ent_term + CONFIG['vf_coef'] * v + kl_coef * kl_term
        aux = dict(pg=pg, v=v, ent=ent, approx_kl=kl, steps=jnp.sum(mask),
                   clipfrac=jnp.sum((jnp.abs(ratio - 1) > CONFIG['clip_coef']) * mask) / n,
                   ref_kl_turn1=jnp.sum(ref_kl * turn1) / jnp.maximum(n1, 1.0), turn1_steps=n1)
        if turn2:
            coef2, phases = turn2
            t2 = turn2_second(g, phases).astype(jnp.float32) * mask
            n2, kl2 = jnp.sum(t2), jnp.sum(ref_kl * t2)
            loss = loss + coef2 * kl2 / n
            aux.update(ref_kl_turn2_second=kl2 / jnp.maximum(n2, 1.0), turn2_second_steps=n2)
        return loss, aux
    return ppo_loss


def make_ref_fn(M):
    """2026-12-15: a chunk with 'ref_init_state' (elf_train config anchor.own_state: the reference model's own LSTM state at
    the chunk start, kept during the collection) starts the reference unroll from it; without that key, as before, from
    the chunk's init_state (the learner's state)."""
    import jax
    ref_fn = jax.jit(lambda p, bs, c: jax.lax.stop_gradient(M.unroll(p, bs, c.get('ref_init_state', c['init_state']), c, c['first'])[0]))
    cfg = trainer_globals(M).get('CFG', {})
    turn2 = turn2_config(cfg)
    if not (turn2 and cfg.get('speedup', {}).get('skip_ref_no_turn1')) or cfg.get('imitation', {}).get('distill'):
        return ref_fn
    import numpy as np

    def ref_or_skip(p, bs, c):
        """Turn-2 anchor with speedup.skip_ref_no_turn1: the reference unroll only for a chunk with an anchored decision (the
        anchor terms of the others are 0 whatever ref_logits is; old_logits has the same action-mask pattern)."""
        g = np.asarray(c['global_'])
        if np.any((turn1_own(g) | turn2_second(g, turn2[1])) & (np.asarray(c['mask']) > 0)):
            return ref_fn(p, bs, c)
        return c['old_logits']
    return ref_or_skip
