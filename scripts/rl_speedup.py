"""Speed-ups for the PPO + rehearsal trainers (Elfnotes / Clown style, artmage_rl_backend_v2 + rlt_model), opt-in.

Nothing here changes what is learned or what is checked; each piece is a cheaper way to compute the same thing.
  1. verify_saved (checkpoint check): same checks as artmage_rl_backend_v2.verify_saved, but
     - the saved pair is loaded once per check for each entry (positions off / on) instead of once per sequence
       (the original made a new Policy, i.e. a new jit, for each of the 416 sequences);
     - logits are copied to the host once per sequence (one batched copy) instead of 3 host syncs per decision;
     - the in-memory side of the adapter check reuses the neural argmax of the logit check (same inputs, same
       M.infer calls) through the position adapter, as Trainer.position_final does during play.
     A non-finite logit counts as a mismatch (the original's max() skipped NaN).
  2. update_step with one rehearsal VJP when there is a single rehearsal source (all sequences source 0): the
     original takes one VJP per sequence only to log per-source gradient norms; with one source the sum of the
     per-sequence gradients is the VJP of the summed cotangent (same per_source metric).
  3. length buckets: the rehearsal batch and the PPO chunk are padded to the smallest bucket that holds the real
     steps instead of always to the maximum (padding = trailing steps with zero loss; the LSTM is causal, so real
     steps see the same inputs). Each bucket pair is one more compile.
  4. timers: seconds spent preparing update inputs, in the update itself (until the metrics are on the host), and in
     env.step.
  5. update_step for several rehearsal sources (Artmage: 9): the per-sequence gradients the per-source log needs are
     taken in one batched VJP (jax.vmap over the per-sequence cotangents) instead of one VJP after another; everything
     after the per-sequence gradients is the original code, so the logged metrics (per_source too) are the same.
  6. acting (Trainer.infer + Trainer.sample): the PRNG split and the categorical draw run in one jitted call right after
     the same M.infer call, and the host gets logits, value and action in one copy (learner) or only the action
     (opponent: its logits / value were never used). Same key sequence (one split per decision, both seats), same draw.
     The observation goes to the jitted M.infer as numpy arrays (one transfer inside the jit call) instead of one eager
     jnp.asarray per key; same values / dtypes.
  7. release of a finished game: artmage_entry.release runs a full gc.collect() after every game (~0.9 s with the trainer's
     heap) only to make sure the native duel is gone. Here the duel count is checked first and the full collection runs
     only when a duel is still alive; the requirement (0 live duels after the release) is unchanged.
  12. compact batches (2026-12-31, scripts/rl_compact.py, config speedup.compact_update; absent = nothing is replaced): the
     encoder / actor / critic run only on the real steps, action rows, card rows and card ids of the PPO chunk and the
     rehearsal batch instead of the padded [T, B] x 160 cards x 128 actions. Needs single_vjp. Same function and
     gradient, different summation order (rounding-level differences, not bitwise).
"""
import sys
import time
from collections import Counter

import rl_focus

TIMES = Counter()


def bucket(n, buckets):
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f'{n} steps exceed the largest bucket {buckets[-1]}')


# ------------------------------------------------------------------ 2. single rehearsal VJP
def make_update_step(M, lam=None, split_clip=None):
    """lam (2026-12-14, elf_train ppo_batch; user: 「まずステップ1」): rehearsal weight of this step function instead of
    M.CONFIG['rehearsal_lambda']; None (default) = unchanged.
    split_clip (2026-12-22, elf_train ppo.split_grad_clip) = (c_ppo, c_reh): the PPO gradient and the lam-weighted rehearsal
    gradient are each clipped to their own global norm before they are summed (so a large rehearsal gradient no longer
    scales the PPO gradient down through the optimizer's clip of the sum). None (default) = unchanged. Single source only."""
    import jax
    import jax.numpy as jnp
    import optax
    lam_fixed = lam
    caller = sys._getframe(1).f_globals
    if caller.get('M') is M:  # elf_train: refuse a wrong ppo_batch.extra_per_batch before anything runs (rl_focus)
        rl_focus.check_trainer(caller)
    if split_clip is not None:
        c_ppo, c_reh = split_clip
        if not (c_ppo > 0 and c_reh > 0):
            raise ValueError(f'split_clip limits must be positive, got {split_clip}')
    # 12. compact batches: the config is read from the calling trainer (elf_train.py itself stays unchanged)
    import rl_anchor
    trainer = rl_anchor.trainer_globals(M)
    compact = 'compact_update' in ((trainer.get('CFG') or {}).get('speedup') or {})
    if compact:
        import rl_compact
        compact = rl_compact.install(M, trainer)

    def update_step(params, opt_state, batch_stats, chunk, reh, optimizer, n_sources):
        if n_sources != 1:
            assert lam_fixed is None, 'lam is only for the single-source step'
            assert split_clip is None, 'split_clip is only for the single-source step'
            assert not compact, 'speedup.compact_update is only for the single-source step'
            return M.update_step(params, opt_state, batch_stats, chunk, reh, optimizer, n_sources)
        lam = M.CONFIG['rehearsal_lambda'] if lam_fixed is None else lam_fixed
        (loss, aux), g_ppo = jax.value_and_grad(M.ppo_loss, has_aux=True)(params, batch_stats, chunk)
        ce, vjp, hit = jax.vjp(lambda p: M.rehearsal_step_ce(p, batch_stats, reh), params, has_aux=True)
        mask = reh['loss']
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        g_reh = vjp(mask / denom)[0]
        if split_clip is None:
            total = jax.tree.map(lambda a, b: a + lam * b, g_ppo, g_reh)
        else:
            c_ppo, c_reh = split_clip
            g_ppo_c = jax.tree.map(lambda a: a * jnp.minimum(1.0, c_ppo / jnp.maximum(M.tree_norm(g_ppo), 1e-12)), g_ppo)
            g_reh_w = jax.tree.map(lambda b: lam * b, g_reh)
            g_reh_c = jax.tree.map(lambda b: b * jnp.minimum(1.0, c_reh / jnp.maximum(M.tree_norm(g_reh_w), 1e-12)), g_reh_w)
            total = jax.tree.map(lambda a, b: a + b, g_ppo_c, g_reh_c)
        reh_ce = jnp.sum(ce * mask) / denom
        per_source = jnp.stack([jnp.stack([jnp.sum(mask), reh_ce, lam * M.tree_norm(g_reh)])])
        dot = sum(jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(g_ppo), jax.tree.leaves(g_reh)))
        cos = dot / jnp.maximum(M.tree_norm(g_ppo) * M.tree_norm(g_reh), 1e-12)
        updates, opt_state = optimizer.update(total, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        metrics = dict(loss=loss, **aux, reh_ce=reh_ce, reh_acc=jnp.sum(hit * mask) / denom, reh_steps=jnp.sum(mask),
                       ppo_grad=M.tree_norm(g_ppo), reh_grad_weighted=lam * M.tree_norm(g_reh), combined_grad=M.tree_norm(total),
                       combined_grad_after_clip=jnp.minimum(M.tree_norm(total), M.CONFIG['max_grad_norm']), ppo_reh_cosine=cos,
                       base_update=M.tree_norm(updates['base']), head_update=M.tree_norm(updates['head']), per_source=per_source)
        if split_clip is not None:
            metrics['ppo_grad_clipped'] = M.tree_norm(g_ppo_c)
            metrics['reh_grad_clipped'] = M.tree_norm(g_reh_c)
        return new_params, opt_state, metrics
    return update_step


# ------------------------------------------------------------------ 5. several rehearsal sources: one batched VJP
def make_update_step_vmap(M):
    import jax
    import jax.numpy as jnp
    import optax

    def update_step(params, opt_state, batch_stats, chunk, reh, optimizer, n_sources):
        lam = M.CONFIG['rehearsal_lambda']
        (loss, aux), g_ppo = jax.value_and_grad(M.ppo_loss, has_aux=True)(params, batch_stats, chunk)
        ce, vjp, hit = jax.vjp(lambda p: M.rehearsal_step_ce(p, batch_stats, reh), params, has_aux=True)
        mask = reh['loss']
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        nseq = mask.shape[1]
        cts = jnp.stack([jnp.zeros_like(mask).at[:, j].set(mask[:, j] / denom) for j in range(nseq)])
        stacked = jax.vmap(lambda c: vjp(c)[0])(cts)
        seq_grads = [jax.tree.map(lambda g, j=j: g[j], stacked) for j in range(nseq)]
        # ---- from here on: rlt_model.update_step unchanged
        g_reh = jax.tree.map(lambda *g: sum(g), *seq_grads)
        total = jax.tree.map(lambda a, b: a + lam * b, g_ppo, g_reh)
        src = reh['source']
        per_source = []
        for k in range(n_sources):
            g_k = jax.tree.map(lambda *g: sum(jnp.where(src[j] == k, g[j], 0.0) for j in range(len(g))), *seq_grads)
            steps_k = jnp.sum(jnp.where(src[None, :] == k, mask, 0.0))
            ce_k = jnp.sum(jnp.where(src[None, :] == k, ce * mask, 0.0)) / jnp.maximum(steps_k, 1.0)
            per_source.append(jnp.stack([steps_k, ce_k, lam * M.tree_norm(g_k)]))
        dot = sum(jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(g_ppo), jax.tree.leaves(g_reh)))
        cos = dot / jnp.maximum(M.tree_norm(g_ppo) * M.tree_norm(g_reh), 1e-12)
        updates, opt_state = optimizer.update(total, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        metrics = dict(loss=loss, **aux, reh_ce=jnp.sum(ce * mask) / denom, reh_acc=jnp.sum(hit * mask) / denom, reh_steps=jnp.sum(mask),
                       ppo_grad=M.tree_norm(g_ppo), reh_grad_weighted=lam * M.tree_norm(g_reh), combined_grad=M.tree_norm(total),
                       combined_grad_after_clip=jnp.minimum(M.tree_norm(total), M.CONFIG['max_grad_norm']), ppo_reh_cosine=cos,
                       base_update=M.tree_norm(updates['base']), head_update=M.tree_norm(updates['head']),
                       per_source=jnp.stack(per_source))
        return new_params, opt_state, metrics
    return update_step


# ------------------------------------------------------------------ 6. acting: one jitted draw, one host copy
_DRAW = None


def _draw(jax):
    global _DRAW
    if _DRAW is None:
        def draw(key, logits):
            key, sub = jax.random.split(key)
            return key, jax.random.categorical(sub, logits[0])
        _DRAW = jax.jit(draw)
    return _DRAW


def fast_infer(H, role, state, obs, info):
    """Drop-in for artmage_rl_backend_v2.Trainer.infer (+ the draw of Trainer.sample, returned by fast_sample)."""
    C = H.C
    jax, np, M = C.jax, C.np, C.M
    params, bstats = (H.params, H.bstats) if role == 'learner' else (H.frozen, H.frozen_bstats)
    with Timer('act_infer'):
        o = {k: np.asarray(obs[k]) for k in M.OBS_KEYS}
        new_state, logits, value = M.infer(params, bstats, state, o, np.asarray(C.features(info)))
        H.key, a = _draw(jax)(H.key, logits)
    with Timer('act_host'):
        if role == 'learner':
            logits, value, a = jax.device_get((logits, value, a))
            H._action = int(a)
            return new_state, np.asarray(logits)[0].copy(), float(np.asarray(value)[0])
        H._action = int(jax.device_get(a))
        return new_state, None, None


def fast_sample(H):
    return H._action


# ------------------------------------------------------------------ 7. release without a full GC when nothing is left
def make_release(E):
    import gc

    def release(box):
        """Same contract as artmage_entry.release: close, drop the only reference, require 0 live duels."""
        with Timer('release'):
            env = box.pop('env', None)
            if env is not None:
                env.close()
            del env
            n = E.live_duels()
            if n != 0:
                TIMES['release_gc_fallbacks'] += 1
                gc.collect()
                n = E.live_duels()
            if n != 0:
                raise RuntimeError(f'{n} duel(s) still alive after close + release + GC')
    return release


# ------------------------------------------------------------------ 1. checkpoint verification
def make_verify_saved(V):
    def verify_saved(H, ck):
        """Same checks and result keys as artmage_rl_backend_v2.verify_saved (see the module docstring)."""
        import copy
        import flax.serialization as ser
        C = H.C
        jax, jnp, np, E, M = C.jax, C.jnp, C.np, C.E, C.M
        files = V.read_json(ck / 'manifest.json')['files']
        want = (files['base.flax_model'], files['chain-head.flax_model'])
        reloaded = E.create_policy(ck / 'base.flax_model', ck / 'chain-head.flax_model', want, positions=False)
        positioned = E.create_policy(ck / 'base.flax_model', ck / 'chain-head.flax_model', want, positions=True)
        bstats = M.load_pair(ck / 'base.flax_model', ck / 'chain-head.flax_model')[1]
        items = V.rehearsal_items(H)
        max_diff, argmax_equal, raws = 0.0, True, []
        for s in items:
            st_mem, st_file = M.init_state(1), reloaded.state
            lm, lf = [], []
            for t in range(len(s['labels'])):
                o = {k: jnp.asarray(s[k][t:t + 1]) for k in M.OBS_KEYS}
                ch = jnp.asarray(s['chain'][t:t + 1])
                st_mem, l_mem, _ = M.infer(H.params, bstats, st_mem, o, ch)
                st_file, l_file = reloaded.infer(reloaded.base, reloaded.head, st_file, dict(o, mask_=None), ch)
                lm.append(l_mem); lf.append(l_file)
            # one batched device->host copy per sequence (an eager device concatenate of ~120 operands crashed the
            # ROCm runtime with a memory fault on 2026-11-15), then compare on the host
            lm, lf = (np.concatenate(x) for x in jax.device_get((lm, lf)))
            diff = float(np.max(np.abs(lm - lf)))
            max_diff = max(max_diff, diff if np.isfinite(diff) else float('inf'))
            am, af = lm.argmax(-1), lf.argmax(-1)
            argmax_equal &= bool((am == af).all())
            raws.append(am.tolist())

        class Preset:
            raw = None

            def act(self, obs, info):
                return self.raw

            def reset(self):
                self.raw = None
        memory = E._adapter().PositionPolicy(Preset(), E._IDS)
        adapter_equal = True
        for s, raw in zip(items, raws):
            positioned.reset(); memory.reset()
            for t in range(len(s['labels'])):
                obs = {k: s[k][t:t + 1] for k in M.OBS_KEYS}
                obs['mask_'] = None
                ch = s['chain'][t]
                info = dict(num_options=np.array([int(np.sum(s['actions_'][t, :, 3] != 0))]), to_play=np.zeros(1, np.int32),
                            public_chain_length=np.array([ch[0]]), public_chain_player=np.array([1 if ch[1] == 2 else 0]),
                            public_chain_card_id=np.array([ch[2]]), public_chain_effect=np.array([ch[3]]))
                a_file = int(positioned.act(obs, info))
                memory.base.raw = raw[t]
                adapter_equal &= a_file == int(memory.act(obs, info))
        def bitwise_equal(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return a.dtype == b.dtype and a.shape == b.shape and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()

        finite, saved, saved_bs, has_bs = {}, {}, {}, {}
        for name in ['base.flax_model', 'chain-head.flax_model']:
            tree = ser.msgpack_restore((ck / name).read_bytes())
            saved[name] = tree['params']
            has_bs[name] = 'batch_stats' in tree
            saved_bs[name] = tree.get('batch_stats', {})
            finite[name] = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(tree)))
        mem = jax.device_get(H.params)
        mem_bs = jax.device_get(H.bstats)
        weights_bitwise_equal = all(
            jax.tree.structure(saved[f]) == jax.tree.structure(mem[part])
            and all(bitwise_equal(a, b) for a, b in zip(jax.tree.leaves(saved[f]), jax.tree.leaves(mem[part])))
            for f, part in (('base.flax_model', 'base'), ('chain-head.flax_model', 'head')))
        bstats_bitwise_equal = (
            jax.tree.structure(saved_bs['base.flax_model']) == jax.tree.structure(mem_bs)
            and all(bitwise_equal(a, b) for a, b in zip(jax.tree.leaves(saved_bs['base.flax_model']), jax.tree.leaves(mem_bs)))
            and not has_bs['chain-head.flax_model'])
        tolerance = float(C.cfg['training'].get('verify_logit_tolerance', 0.0))
        mem_finite = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(H.params)))
        opt_back = H.restore_opt(ck / 'opt_state.msgpack')
        la, lb = jax.tree.leaves(H.opt_state), jax.tree.leaves(opt_back)
        opt_equal = len(la) == len(lb) and all(bitwise_equal(a, b) for a, b in zip(la, lb))
        key_equal = V.read_json(ck / 'rng.json')['key'] == np.asarray(H.key).tolist()
        probe_a = copy.deepcopy(H.sampler)
        probe_b = H.restore_sampler(V.read_json(ck / 'sampler.json'))
        sampler_equal = [probe_a.next() for _ in range(12)] == [probe_b.next() for _ in range(12)]
        ok = (weights_bitwise_equal and bstats_bitwise_equal and max_diff <= tolerance and argmax_equal and adapter_equal
              and all(finite.values()) and mem_finite and opt_equal and key_equal and sampler_equal)
        return dict(ok=ok, weights_bitwise_equal=weights_bitwise_equal, bstats_bitwise_equal=bstats_bitwise_equal,
                    logit_tolerance=tolerance,
                    max_abs_logit_diff_memory_vs_saved=max_diff, argmax_equal=argmax_equal, adapter_final_actions_equal=adapter_equal,
                    saved_weights_finite=finite, memory_weights_finite=mem_finite, optimizer_state_equal=opt_equal, prng_key_equal=key_equal,
                    sampler_next12_equal=sampler_equal, sequences_checked=len(items), base_sha256=want[0], head_sha256=want[1],
                    verify='rl_speedup.verify_saved')
    return verify_saved


# ------------------------------------------------------------------ 8. checkpoint verification, batched (2026-12-13)
def pack_rows(lengths, capacity):
    """Best-fit decreasing: lists of indices whose lengths add up to at most capacity (every index exactly once)."""
    space = [[] for _ in range(capacity + 1)]  # space[r] = rows with r free steps
    rows = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        n = lengths[i]
        if not 0 < n <= capacity:
            raise ValueError(f'sequence {i} has {n} steps (row capacity {capacity})')
        free = next((r for r in range(n, capacity + 1) if space[r]), None)
        if free is None:
            rows.append([])
            row, free = len(rows) - 1, capacity
        else:
            row = space[free].pop()
        rows[row].append(i)
        space[free - n].append(row)
    return rows


def _plain_batches(np, PD, items, batch, length):
    """One sequence per row, padded to length: (PD.batch output, number of real rows)."""
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        real_n = len(part)
        part = part + [part[-1]] * (batch - real_n)  # fixed shape: one compile
        yield PD.batch(part, length=length), real_n


def _packed_batches(np, PD, items, batch, length):
    """Several whole sequences per row; 'first' marks the first step of each one (the unroll zeroes the state there)."""
    keys = PD.STEP_KEYS + ('labels', 'loss')
    rows = pack_rows([len(s['labels']) for s in items], length)
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        real_n = len(part)
        part = part + [part[-1]] * (batch - real_n)
        b = PD.batch([{k: np.concatenate([items[j][k] for j in row]) for k in keys} for row in part], length=length)
        first = np.zeros((length, batch), bool)
        for c, row in enumerate(part):
            first[np.cumsum([0] + [len(items[j]['labels']) for j in row[:-1]]), c] = True
        yield dict(b, first=first), real_n


def make_verify_saved_batched(V, batch=32, arena_sequences=24, pack=0):
    """Opt-in speedup.batched_verify = {"batch": B, "arena_sequences": K} (docs/claude-training-efficiency-proposals-2026-12-13.md
    A-1; user: 「自分はよくわからないので確かめてみて」). verify 1 walks every rehearsal sequence one decision at a time twice
    (memory, then the saved pair through the arena Policy) plus the adapter replay: 738 Elfnotes sequences = 51,762
    decisions, ~3.5 min per checkpoint. Here:
      - every sequence: logits of the in-memory params (H.params, H.bstats) and of the pair read back from the saved files
        (M.load_pair), B sequences per call through the training unroll; max abs diff <= the logit tolerance, equal
        argmax and finite logits on every real step;
      - K sequences spread evenly over the list (and the longest): exactly verify 1 (one decision at a time, the saved
        pair through the arena Policy with and without the position adapter vs the in-memory params);
      - weights bitwise, saved / in-memory weights finite, optimizer state, PRNG key, sampler: verify 1, unchanged.
    The arena code path is the same for every checkpoint and the saved weights must be bitwise equal anyway; the batched
    pass covers every sequence for the saved pair's numbers.

    pack=k ("pack": 2, 2026-12-31, docs/ckpt-verify-speedup-2026-12-31.md; 0 = off): the same checks on the same steps with
    less padding. A call has B / k rows of k x the longest sequence (as many decisions as before), filled with several whole
    sequences each (the state is zeroed at each one's first step, as PPO windows do at an episode start), and a sequence
    that is in the list several times as the same object (demo 'repeat') is computed once. The number of compared steps
    must equal the sum of the sequence lengths, or the check fails."""
    if type(pack) is not int or pack < 0 or (pack and batch % pack):
        raise ValueError(f'pack must be 0 (off) or a whole number that divides batch={batch}, got {pack!r}')
    import types
    import numpy as np

    def verify_saved(H, ck):
        C = H.C
        jax, M = C.jax, C.M
        items = V.rehearsal_items(H)
        n = len(items)
        t0 = time.time()
        pick = sorted(set(np.linspace(0, n - 1, min(arena_sequences, n)).round().astype(int).tolist())
                      | {int(np.argmax([len(s['labels']) for s in items]))})
        sub = types.SimpleNamespace(read_json=V.read_json, rehearsal_items=lambda _H: [items[i] for i in pick])
        res = make_verify_saved(sub)(H, ck)
        res['arena_sequences_checked'] = res.pop('sequences_checked')
        t1 = time.time()
        import pilot_data as PD
        fparams, fbstats, _ = M.load_pair(ck / 'base.flax_model', ck / 'chain-head.flax_model')
        length = max(len(s['labels']) for s in items)
        if pack:
            if not hasattr(H, '_verify_unroll_packed'):
                H._verify_unroll_packed = jax.jit(
                    lambda p, bs, b: M.unroll(p, bs, M.init_state(b['labels'].shape[1]), b, b['first'])[0])
            fn, todo = H._verify_unroll_packed, list({id(s): s for s in items}.values())
            batches = _packed_batches(np, PD, todo, batch // pack, length * pack)
        else:
            if not hasattr(H, '_verify_unroll'):
                H._verify_unroll = jax.jit(lambda p, bs, b: M.unroll(p, bs, M.init_state(b['labels'].shape[1]), b)[0])
            fn, todo = H._verify_unroll, items
            batches = _plain_batches(np, PD, todo, batch, length)
        max_diff, argmax_equal, finite, calls, steps = 0.0, True, True, 0, 0
        for b, real_n in batches:
            real = b['real'][:, :real_n] > 0
            dev = jax.tree.map(C.jnp.asarray, {k: v for k, v in b.items()})
            lm, lf = jax.device_get((fn(H.params, H.bstats, dev), fn(fparams, fbstats, dev)))
            lm, lf = np.asarray(lm)[:, :real_n][real], np.asarray(lf)[:, :real_n][real]
            ok_f = bool(np.isfinite(lm).all() and np.isfinite(lf).all())
            finite &= ok_f
            diff = float(np.max(np.abs(lm - lf))) if ok_f else float('inf')
            max_diff = max(max_diff, diff)
            argmax_equal &= bool((lm.argmax(-1) == lf.argmax(-1)).all())
            calls += 1
            steps += len(lm)
        tol = res['logit_tolerance']
        res.update(sequences_checked=n, batched_max_abs_logit_diff_memory_vs_saved=max_diff, batched_argmax_equal=argmax_equal,
                   batched_logits_finite=finite, verify='rl_speedup.verify_saved_batched')
        res['ok'] = bool(res['ok'] and max_diff <= tol and argmax_equal and finite)
        if pack:
            complete = steps == sum(len(s['labels']) for s in todo)
            res.update(verify=f'rl_speedup.verify_saved_batched(pack={pack})', batched_unique_sequences=len(todo), batched_steps_checked=steps,
                       batched_steps_complete=complete, batched_calls=calls,
                       seconds=dict(arena_and_state=round(t1 - t0, 1), batched=round(time.time() - t1, 1)))
            res['ok'] = bool(res['ok'] and complete)
        return res
    return verify_saved


# ------------------------------------------------------------------ 9. log lines without a disk sync per line (2026-12-13)
def make_append_flush(V):
    """Opt-in speedup.segment_fsync (proposals A-5): artmage_rl_backend_v2.append writes one JSON line and fsyncs the file
    for every line (3.8 ms each on this disk, ~2,100 lines per Elfnotes segment = ~8 s). Same line, same flush, no
    per-line fsync; the trainer fsyncs the segment's files once at the segment end (fsync_files). A process crash keeps
    every flushed line (it is in the OS cache); only an OS crash / power loss could drop the current segment's lines.
    Checkpoints keep their own fsyncs."""
    import json
    from pathlib import Path

    def append(path, row):
        with Path(path).open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
            handle.flush()
    return append


def fsync_files(folder):
    import os
    from pathlib import Path
    for p in sorted(Path(folder).iterdir()):
        if p.is_file():
            with p.open('rb') as handle:
                os.fsync(handle.fileno())


# ------------------------------------------------------------------ 10. imitation step without the empty PPO pass (2026-12-13)
def make_imitation_step(M):
    """Opt-in speedup.imitation_only_step (proposals A-2): stage-1 imitation calls the update step with an all-zero PPO
    chunk (mask 0), so the PPO forward/backward runs only to add a zero gradient. This is update_step 2 (one rehearsal
    VJP, n_sources 1) without the PPO pass: g_total = lam * g_reh (= 0 + lam * g_reh). Metrics: the rehearsal ones; the
    PPO ones are 0 (as with the zero chunk, where they are masked out)."""
    import jax
    import jax.numpy as jnp
    import optax

    def imitation_step(params, opt_state, batch_stats, reh, optimizer):
        lam = M.CONFIG['rehearsal_lambda']
        ce, vjp, hit = jax.vjp(lambda p: M.rehearsal_step_ce(p, batch_stats, reh), params, has_aux=True)
        mask = reh['loss']
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        g_reh = vjp(mask / denom)[0]
        total = jax.tree.map(lambda b: lam * b, g_reh)
        updates, opt_state = optimizer.update(total, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        reh_ce = jnp.sum(ce * mask) / denom
        return new_params, opt_state, dict(reh_ce=reh_ce, reh_acc=jnp.sum(hit * mask) / denom, reh_steps=jnp.sum(mask),
                                           reh_grad_weighted=lam * M.tree_norm(g_reh), combined_grad=M.tree_norm(total))
    return imitation_step


# ------------------------------------------------------------------ 4. timers
class Timer:
    def __init__(self, key):
        self.key = key

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *exc):
        TIMES[self.key] += time.perf_counter() - self.t


def snapshot():
    return {k: round(v, 2) for k, v in TIMES.items()}


# ------------------------------------------------------------------ 11. opponent sampling (PFSP-style), elf_train opponent_sampling
class OpponentSampler:
    """2026-12-22 (elf_train config opponent_sampling {"mode": "pfsp", "self_prob", "min_prob", "ema_alpha", "init_win_rate"}).
    Picks the opponent of each RL segment from the learner's per-opponent win-rate EMA instead of the fixed rotation.
    Own RNG (elf_train passes TRAIN_SEED + 31): the deal RNG (TRAIN_SEED + 7) is never touched. 'self' (if among names) is
    chosen with probability self_prob; the rest of the probability goes to the external opponents with weight w (1 - w)
    (w = win-rate EMA), floored at min_prob each (min_prob is capped at 1 / n_ext); all weights 0 -> uniform."""

    def __init__(self, cfg, names, seed):
        import numpy as np
        assert cfg.get('mode', 'pfsp') == 'pfsp', f"unknown opponent_sampling mode {cfg.get('mode')}"
        self.rng = np.random.default_rng(seed)
        self.np = np
        self.self_prob = float(cfg.get('self_prob', 0.5))
        self.min_prob = float(cfg.get('min_prob', 0.05))
        self.alpha = float(cfg.get('ema_alpha', 0.5))
        self.init = float(cfg.get('init_win_rate', 0.5))
        if not (0.0 <= self.self_prob <= 1.0):
            raise ValueError(f'self_prob must be in [0, 1], got {self.self_prob}')
        if self.min_prob < 0.0:
            raise ValueError(f'min_prob must be >= 0, got {self.min_prob}')
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f'ema_alpha must be in (0, 1], got {self.alpha}')
        if not (0.0 <= self.init <= 1.0):
            raise ValueError(f'init_win_rate must be in [0, 1], got {self.init}')
        self.has_self = 'self' in names
        self.ext = [n for n in names if n != 'self']
        assert self.ext or self.has_self, 'opponent_sampling needs at least one opponent'
        self.ema = {}

    def win_rate(self, name):
        return self.ema.get(name, self.init)

    def ext_probs(self):
        n = len(self.ext)
        raw = [self.win_rate(x) * (1.0 - self.win_rate(x)) for x in self.ext]
        tot = sum(raw)
        if tot <= 0:
            return [1.0 / n] * n
        m = min(self.min_prob, 1.0 / n)
        return [m + (1.0 - m * n) * r / tot for r in raw]

    def probs(self):
        """Probability of each name (external ones scaled by 1 - self_prob when 'self' is a candidate)."""
        if not self.ext:
            return {'self': 1.0}
        scale = (1.0 - self.self_prob) if self.has_self else 1.0
        out = {x: scale * p for x, p in zip(self.ext, self.ext_probs())}
        if self.has_self:
            out['self'] = self.self_prob
        return out

    def choose(self):
        if not self.ext:
            return 'self'
        if self.has_self and self.rng.random() < self.self_prob:
            return 'self'
        return self.ext[int(self.rng.choice(len(self.ext), p=self.np.asarray(self.ext_probs())))]

    def update(self, name, wins, losses, draws):
        games = wins + losses + draws
        if games <= 0:
            return
        rate = (wins + 0.5 * draws) / max(games, 1)
        self.ema[name] = rate if name not in self.ema else self.alpha * rate + (1.0 - self.alpha) * self.ema[name]


class TieredOpponents:
    """2026-12-22 (elf_train config opponent_tiers; opt-in, user-approved design "③ opponent difficulty tiers").
    Per deck, an easier checkpoint ladder (novice < intermediate) sits below the adopted opponent ('advanced' = the entry of
    CFG['opponents']). The learner trains against its current tier (prob mix.current) plus advanced_floor of advanced; when the
    win-rate EMA of the current tier reaches `promote` (after >= min_games games) it moves up one tier, at `demote` or below it
    moves down one. Own RNG (elf_train passes TRAIN_SEED + 37): the deal RNG (+7) and OpponentSampler RNG (+31) are never touched.
    cfg = {"decks": {name: {"novice": [spec...], "intermediate": [spec...]}}, "promote", "demote", "ema_alpha", "min_games",
           "mix": {"current", "advanced_floor"}, "max_loaded"}; spec = {"base", "base_sha256", "head", "head_sha256"}."""
    TIERS = ('novice', 'intermediate', 'advanced')

    def __init__(self, cfg, seed):
        import math
        import numpy as np
        from collections import OrderedDict
        self.rng = np.random.default_rng(seed)
        self.np = np
        self.promote = float(cfg.get('promote', 0.55))
        self.demote = float(cfg.get('demote', 0.25))
        self.alpha = float(cfg.get('ema_alpha', 0.5))
        self.min_games = int(cfg.get('min_games', 300))
        mix = cfg.get('mix', {})
        self.p_current = float(mix.get('current', 0.7))
        self.p_floor = float(mix.get('advanced_floor', 0.2))
        self.max_loaded = int(cfg.get('max_loaded', 4))
        if not all(math.isfinite(x) for x in (self.promote, self.demote, self.alpha, self.p_current, self.p_floor)):
            raise ValueError('opponent_tiers numeric parameters must be finite')
        if not (0.0 <= self.demote < self.promote <= 1.0):
            raise ValueError(f'need 0 <= demote < promote <= 1, got demote={self.demote} promote={self.promote}')
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f'ema_alpha must be in (0, 1], got {self.alpha}')
        if self.min_games < 1:
            raise ValueError(f'min_games must be >= 1, got {self.min_games}')
        if self.p_current <= 0.0 or self.p_floor < 0.0 or self.p_current + self.p_floor > 1.0 + 1e-12:
            raise ValueError(f'mix needs current > 0, advanced_floor >= 0, current + advanced_floor <= 1; got {self.p_current}, {self.p_floor}')
        if self.max_loaded < 1:
            raise ValueError(f'max_loaded must be >= 1, got {self.max_loaded}')
        self.specs = {}
        for deck, tiers in (cfg.get('decks') or {}).items():
            d = {}
            for t in ('novice', 'intermediate'):
                lst = list(tiers.get(t) or [])
                for s in lst:
                    if not all(k in s for k in ('base', 'base_sha256', 'head', 'head_sha256')):
                        raise ValueError(f'opponent_tiers spec of {deck}/{t} needs base/base_sha256/head/head_sha256: {s}')
                if lst:
                    d[t] = lst
            if d:
                self.specs[deck] = d
        self.tier = {}   # deck -> 0 novice / 1 intermediate / 2 advanced
        self.ema = {}    # deck -> EMA of the current tier's win rate (absent until the first games)
        self.games = {}  # deck -> games played at the current tier
        for deck, d in self.specs.items():
            self.tier[deck] = 0 if 'novice' in d else 1
            self.games[deck] = 0
        self.cache = OrderedDict()
        self.loads = 0

    def _has(self, deck, t):
        return t == 2 or self.TIERS[t] in self.specs.get(deck, {})

    def tier_probs(self, deck):
        """{tier index: probability} for deck (advanced-only decks: {2: 1.0})."""
        if deck not in self.specs or self.tier[deck] == 2:
            return {2: 1.0}
        cur = self.tier[deck]
        out = {}
        out[2] = self.p_floor
        out[cur] = out.get(cur, 0.0) + self.p_current
        rest = 1.0 - self.p_current - self.p_floor
        if rest > 1e-12:
            others = [t for t in (0, 1) if t != cur and self._has(deck, t)] or [2]
            for t in others:
                out[t] = out.get(t, 0.0) + rest / len(others)
        return out

    def select(self, deck):
        if deck not in self.specs or self.tier[deck] == 2:
            return ('advanced', None)
        probs = self.tier_probs(deck)
        ts = sorted(probs)
        t = ts[int(self.rng.choice(len(ts), p=self.np.asarray([probs[x] for x in ts])))]
        if t == 2:
            return ('advanced', None)
        lst = self.specs[deck][self.TIERS[t]]
        return (self.TIERS[t], lst[int(self.rng.integers(len(lst)))])

    def update(self, deck, tier_name, wins, losses, draws):
        games = wins + losses + draws
        if games <= 0 or deck not in self.specs:
            return
        cur = self.tier[deck]
        if tier_name != self.TIERS[cur]:
            return
        rate = (wins + 0.5 * draws) / games
        self.ema[deck] = rate if deck not in self.ema else self.alpha * rate + (1.0 - self.alpha) * self.ema[deck]
        self.games[deck] += games
        if self.games[deck] < self.min_games:
            return
        if self.ema[deck] >= self.promote:
            if cur >= 2:
                return  # already at advanced: keep counting
            nxt = cur + 1
            while nxt < 2 and not self._has(deck, nxt):
                nxt += 1
            self.tier[deck] = nxt
        elif self.ema[deck] <= self.demote:
            nxt = cur - 1
            while nxt >= 0 and not self._has(deck, nxt):
                nxt -= 1
            if nxt < 0:
                return  # already at the lowest tier: keep counting
            self.tier[deck] = nxt
        else:
            return
        self.games[deck] = 0
        self.ema.pop(deck, None)

    def load(self, spec, loader_fn):
        key = (spec['base'], spec['base_sha256'], spec['head'], spec['head_sha256'])
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        model = loader_fn(spec)  # elf_train.load_model checks the SHA256; a mismatch propagates
        self.loads += 1
        self.cache[key] = model
        while len(self.cache) > self.max_loaded:
            self.cache.popitem(last=False)
        return model

    def state(self):
        return dict(tier={k: self.TIERS[v] for k, v in self.tier.items()}, ema=dict(self.ema), games=dict(self.games))

    def load_state(self, d):
        for k, v in d.get('tier', {}).items():
            if k in self.tier:
                self.tier[k] = self.TIERS.index(v)
        self.ema = {k: float(v) for k, v in d.get('ema', {}).items() if k in self.specs}
        self.games = {k: int(d.get('games', {}).get(k, 0)) for k in self.specs}
