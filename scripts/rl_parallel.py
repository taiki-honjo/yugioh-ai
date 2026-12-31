"""Parallel games for the PPO + rehearsal trainers (elf_train and the trainers built on it), opt-in by config
speedup.parallel_games = N (2026-12-06, user: 「1を始めて」).

artmage_rl_backend_v2.collect_segment plays one game at a time and asks the GPU for one move at a time; the GPU work
per call is tiny, so most of the acting time is call latency, and only one CPU core is used. Here N games run at
once, each engine in its own process (scripts/rl_env_worker.py), and the moves waiting in all games are computed in
one batched model call per role (learner params / opponent params), followed by one host copy.

What stays the same (per game exactly the rules of collect_segment):
  - the episode seed list, the learner seat per episode index (V.seat_for, which also sets the decks per seat),
    the dealt-hand check, the observation clamp, the audit of opponent hand/deck identities, the position adapter and
    any guards of the trainer (reset_adapters / position_final / message_type, per game), the end classification,
    the timeout / step-limit drop rule;
  - windows: each game slot keeps its own window with collect_segment's rule (close after W decisions of that slot at
    an episode end or before a learner decision, exact bootstrap there, terminal bootstrap at an episode end), so a
    window is one time-ordered stream as before and rlt_train.close_window / gae / chunk_arrays / H.update see the
    same kind of input; the number of updates per decision is the same;
  - the segment ends at its soft budget only at episode ends (no new games after the budget; running games finish).
What changes:
  - the order of games and of updates: a window can contain moves sampled before another slot's update (the PPO ratio
    uses the stored behaviour logits, as always);
  - the sampling key: one split per batched call, then one subkey per row (deterministic, a different sequence);
  - STOP / deadline / hard cap: every running game is cut at once; the open episode's steps are dropped from its window
    (close_window's cut rule) and the rest of the window is updated.
Per-game state of the trainer hooks (adapters, guards) is swapped in and out of H around each game's hook calls, and
E.v.native.benchmark_snapshot() is answered by the worker of the game being processed.
"""
import collections
import json
import os
import pickle
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import rl_focus
import rl_speedup as SP
import self_negate_guard

WORKER = Path(__file__).resolve().parent / 'rl_env_worker.py'
SLOT_ATTRS = ('adapters', 'urgula', 'urgula_override')
CHECK = os.environ.get('RL_PARALLEL_CHECK') == '1'  # test only (see the hook loop)
# 2026-12-15 (elf_train config anchor.own_state; Codex review §4): True -> while a game's turn 1 is not over (the
# learner's observation global_[4] <= 1), each learner decision also runs the trainer's reference model (H.ref_params /
# H.ref_bstats, set by H.set_anchor) on the same observation, from the reference's own state of that game, in one batched
# call; the learner row gets ref_pre_state = the reference state before the decision. The learner's actions, logits and
# states are unchanged. Set by elf_train. False = unchanged.
ANCHOR_OWN_STATE = False


class WorkerError(RuntimeError):
    def __init__(self, kind, text):
        super().__init__(text)
        self.kind = kind


class Worker:
    def __init__(self, card_tables, wait=True):
        env = dict(os.environ, JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')
        self.p = subprocess.Popen([sys.executable, '-B', '-u', str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env=env, bufsize=0)
        self.waiting = False
        self.send('init', card_tables)
        if wait:
            self.recv()

    def send(self, *msg):
        assert not self.waiting
        data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        self.p.stdin.write(struct.pack('<Q', len(data)) + data)
        self.p.stdin.flush()
        self.waiting = True

    def _read(self, n):
        buf = b''
        while len(buf) < n:
            part = self.p.stdout.read(n - len(buf))
            if not part:
                raise WorkerError('unknown', f'env worker {self.p.pid} exited (code {self.p.poll()})')
            buf += part
        return buf

    def recv(self):
        assert self.waiting
        self.waiting = False
        status, value = pickle.loads(self._read(struct.unpack('<Q', self._read(8))[0]))
        if status == 'err':
            raise WorkerError(*value)
        return value

    def call(self, *msg):
        self.send(*msg)
        return self.recv()

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(10)
        except Exception:
            pass


POOL = []
# 2026-12-08 (user: 「対戦用プロセスを作り直すように修正して」): the engine worker processes grow while they play (measured
# 0.61 -> 0.67 GB each in 25 min for Elfnotes, 0.61 -> 0.64 for Dracotail; the Elfnotes league stint hit its 26G container
# limit after 1 h 40 min, experiments/league-20261207/memtest-20261208). So the pool is restarted every RECYCLE_EVERY
# segments, at a segment start (every game of the previous segment has finished and closed its duel, so nothing is
# lost: episodes, seeds and windows do not span segments). Config speedup.recycle_workers_every (elf_train sets it;
# 0 = never, the old behaviour).
RECYCLE_EVERY = 10
POOL_USES = [0]
LAST_START = {}


def pool(n, card_tables):
    """N workers, reused across segments; restarted when broken or after RECYCLE_EVERY segments (started in parallel)."""
    broken = len(POOL) != n or any(w.p.poll() is not None or w.waiting for w in POOL)
    recycle = not broken and RECYCLE_EVERY > 0 and POOL_USES[0] >= RECYCLE_EVERY
    LAST_START.clear()
    if broken or recycle:
        t = time.time()
        for w in POOL:
            w.kill()
        POOL.clear()
        ws = [Worker(card_tables, wait=False) for _ in range(n)]
        for w in ws:
            w.recv()
        POOL.extend(ws)
        POOL_USES[0] = 0
        LAST_START.update(kind='recycle' if recycle else 'start', seconds=round(time.time() - t, 2))
        print('WORKER_POOL', json.dumps(dict(LAST_START, workers=n, every=RECYCLE_EVERY)), flush=True)
    POOL_USES[0] += 1
    return POOL


class NativeProxy:
    """Stands in for E.v.native while the slots play: benchmark_snapshot() comes from the current slot's engine."""
    def __init__(self, real):
        self._real, self.current = real, None

    def benchmark_snapshot(self):
        if self.current is None:
            raise RuntimeError('No active benchmark duel')
        return self.current.call('snapshot')

    def __getattr__(self, k):
        return getattr(self._real, k)


class Slot:
    def __init__(self, i, worker):
        self.i, self.w = i, worker
        self.active = False
        self.attrs = {}
        self.window, self.window_start, self.decisions = [], 0, 0


def bucket(n):
    b = 1
    while b < n:
        b *= 2
    return b


def make_collect_segment(V, n_slots, card_tables, clamps, deckmap):
    """V = artmage_rl_backend_v2 (its seat_for / audit / classify_end / append / now_jst / TechnicalError are used);
    clamps = the trainer's clamp Counter (worker clamp counts are added to it); deckmap = the trainer's seat -> deck dict
    (set by the patched V.seat_for, read right after it, as natural_env reads it)."""
    draw_fn = {}
    guard = self_negate_guard.from_env()  # None unless YGO_SELF_NEGATE_GUARD is set (docs/self-negate-guard-2026-12-31.md)
    caller = sys._getframe(1).f_globals
    if caller.get('V') is V:  # elf_train, whose ElfTrainer is defined by now (docs/focused-rehearsal-2026-12-31.md)
        rl_focus.install(caller)  # no-op unless config ppo_batch.extra_per_batch > 0
    if guard is not None and hasattr(V, 'battle'):
        V.battle = self_negate_guard.wrap_battle(V.battle)

    def draw(jax, key, logits):
        if 'f' not in draw_fn:
            def f(key, logits):
                key, sub = jax.random.split(key)
                subs = jax.random.split(sub, logits.shape[0])
                return key, jax.vmap(jax.random.categorical)(subs, logits)
            draw_fn['f'] = jax.jit(f)
        return draw_fn['f'](key, logits)

    def collect_segment(H, out, job, clock):
        C = H.C
        np, RT, E, M, jax = C.np, C.RT, C.E, C.M, C.jax
        if guard is not None and hasattr(M, 'ppo_loss') and not getattr(M.ppo_loss, '_self_negate_safe', False) and getattr(M.ppo_loss, '__module__', '') == 'rlt_model':
            M.ppo_loss = self_negate_guard.make_safe_ppo_loss(M)
        counts = collections.Counter()
        total, updates, window_index, episodes_started = 0, 0, 0, 0
        stop_reason, error, error_kind = None, None, None
        e = int(job['episode_index_start']) - 1
        seeds = job['seeds']
        W = int(job['window'])
        t0 = time.time()
        last_stop_check = [0.0, False]
        slots = [Slot(i, w) for i, w in enumerate(pool(n_slots, card_tables))]
        if LAST_START.get('kind') == 'recycle':
            counts['worker_recycles'] += 1
        proxy = NativeProxy(E.v.native)
        real_native = E.v.native
        E.v.native = proxy

        def progress(extra=None):
            row = dict(time=time.time(), time_jst=V.now_jst(), env_decisions=total, episodes_started=episodes_started,
                       next_episode_index=e + 1, windows=window_index, updates=updates, seconds=time.time() - t0,
                       in_episode=extra, counts=dict(counts), parallel_games=n_slots)
            clock.heartbeat(row)

        def stop_now():
            """STOP file / deadline, read at most once a second."""
            if time.time() - last_stop_check[0] >= 1.0:
                last_stop_check[0] = time.time()
                if C.stop_requested():
                    last_stop_check[1] = 'stop_requested'
                elif clock.past_deadline():
                    last_stop_check[1] = 'deadline'
            return last_stop_check[1]

        class use:
            """H carries the slot's per-game hook state (adapters, guards) and the proxy answers from its engine."""
            def __init__(self, s):
                self.s = s

            def __enter__(self):
                for k, v in self.s.attrs.items():
                    setattr(H, k, v)
                proxy.current = self.s.w

            def __exit__(self, *exc):
                for k in self.s.attrs:
                    self.s.attrs[k] = getattr(H, k)
                proxy.current = None

        def close(s, open_episode, learner_next, bootstrap_fn):
            """collect_segment.close for the slot's own window."""
            nonlocal window_index, updates
            steps, binfo = RT.close_window(s.window, open_episode, learner_next, bootstrap_fn)
            counts['dropped_cut'] += binfo['dropped'] if binfo['bootstrap'] == 'cut_dropped' else 0
            wrow = dict(window=window_index, slot=s.i, start_total=s.window_start, end_total=s.decisions,
                        decisions=s.decisions - s.window_start, segment_total=total, learner_steps=len(s.window),
                        update_steps=len(steps), loss_steps=sum(not x['controlled'] for x in steps), minibatches=[],
                        seconds=time.time() - t0, **binfo)
            if steps:
                for m in H.update(steps):
                    m.update(minibatch=updates, window=window_index)
                    V.append(out / 'minibatches.jsonl', m)
                    wrow['minibatches'].append(updates)
                    counts['ppo_loss_steps'] += int(m['ppo_steps'])
                    counts['rehearsal_sequences'] += len(m['rehearsal'])
                    counts['rehearsal_loss_steps'] += int(m['reh_steps'])
                    updates += 1
            nf = H.notfinite()
            wrow.update(nf)
            V.append(out / 'windows.jsonl', wrow)
            window_index += 1
            s.window, s.window_start = [], s.decisions
            if nf['notfinite_count'] or nf['total_notfinite']:
                raise V.TechnicalError(f'non-finite update skipped by apply_if_finite: {nf}')

        def can_start():
            return (total < job['hard_decisions'] and total < job['soft_decisions'] and episodes_started < job['episode_cap']
                    and not stop_now())

        def start(group):
            """Register and deal one new episode per slot of the group (the engines reset in parallel)."""
            nonlocal e, episodes_started
            for s in group:
                e += 1
                k = e - int(job['episode_index_start'])
                if k >= len(seeds):
                    raise V.TechnicalError('no registered episode seed left')
                seat = V.seat_for(e, job['first_learner_seat'])  # also sets the decks per seat (trainer patch)
                decks = (deckmap[0], deckmap[1])
                s.e, s.k, s.seat = e, k, seat
                s.ep = dict(episode=e, env_seed=seeds[k], learner_seat=seat, start_total=total, slot=s.i)
                V.append(out / 'episode-starts.jsonl', dict(episode=e, env_seed=seeds[k], learner_seat=seat, start_total=total,
                                                            slot=s.i, time_jst=V.now_jst()))
                episodes_started += 1
                s.ep_learner, s.learner_first, s.ep_dec, s.prev_action, s.end = [], True, collections.Counter(), None, None
                s.active, s.started = True, False
                s.w.send('reset', seeds[k], *decks, job['max_game_decisions'], job['native_timeout'])
            for s in group:
                s.obs, s.info = s.w.recv()
                s.started = True
                s.states = {0: H.init_state(), 1: H.init_state()}
                s.states = {p: tuple(np.asarray(x) for x in st) for p, st in s.states.items()}
                s.ref_state = (tuple(np.asarray(x) for x in H.init_state())
                               if ANCHOR_OWN_STATE and getattr(H, 'ref_params', None) is not None else None)
                s.ref_new_state = None
                # fresh per-game hook state, kept in the slot
                s.attrs = {}
                before = {k: getattr(H, k, None) for k in SLOT_ATTRS}
                H.reset_adapters()
                s.attrs = {k: getattr(H, k) for k in SLOT_ATTRS if hasattr(H, k)}
                for k, v in before.items():
                    if v is not None:
                        setattr(H, k, v)
            progress(dict(started=[s.e for s in group]))

        def finish(s):
            """collect_segment's finally block for the slot's episode."""
            nonlocal stop_reason, error, error_kind
            if s.end is None:
                s.ep.update(end=None, cut_by=stop_reason or 'unknown')
                counts['episodes_cut'] += 1
            with use(s):
                extra = H.episode_extra()
            s.ep.update(end_total=total, decisions=s.ep_dec['total'], learner_decisions=s.ep_dec['learner'],
                        frozen_decisions=s.ep_dec['frozen'], learner_steps=len(s.ep_learner), **extra)
            try:
                s.obs = s.info = None
                if s.started:
                    s.w.call('close')
            except Exception as exc:
                error = error or f'release: {type(exc).__name__}: {exc}'
                error_kind = error_kind or 'technical'
                stop_reason = 'error'
                s.ep['release_error'] = str(exc)
                traceback.print_exc()
            V.append(out / 'episodes.jsonl', s.ep)
            guard = s.attrs.get('urgula')
            for k, v in (dict(getattr(guard, 'events', {})) if guard is not None else {}).items():
                counts[f'urgula_{k}'] += v
            s.active = False
            print('EPISODE', json.dumps(dict(episode=s.e, slot=s.i, seat=s.seat, decisions=s.ep['decisions'],
                                             end=(s.ep['end'] or {}).get('kind'), outcome=(s.ep['end'] or {}).get('outcome'))),
                  'total', total, 'updates', updates, f'{time.time() - t0:.0f}s', flush=True)

        def act(role, group):
            """One batched model call for the slots of one role: new states, logits, values, sampled raw actions."""
            params, bstats = (H.params, H.bstats) if role == 'learner' else (H.frozen, H.frozen_bstats)
            n = len(group)
            B = bucket(n)
            pad = list(range(n)) + [0] * (B - n)
            with SP.Timer('act_infer'):
                o = {k: np.concatenate([np.asarray(group[j].obs[k]) for j in pad]) for k in M.OBS_KEYS}
                ch = np.concatenate([np.asarray(C.features(group[j].info)) for j in pad])
                st = tuple(np.concatenate([group[j].states[group[j].tp][q] for j in pad]) for q in range(2))
                new_state, logits, value = M.infer(params, bstats, st, o, ch)
                H.key, a = draw(jax, H.key, logits)
            with SP.Timer('act_host'):
                if role == 'learner':
                    new_state, logits, value, a = jax.device_get((new_state, logits, value, a))
                else:
                    # the opponent's logits are only needed when the self-negate guard also covers its moves
                    new_state, a, logits = jax.device_get((new_state, a, logits if guard is not None and guard.covers(role) else None))
                    value = None
            for j, s in enumerate(group):
                s.new_state = tuple(np.asarray(x[j:j + 1]) for x in new_state)
                s.logits = None if logits is None else np.asarray(logits[j]).copy()
                s.value = None if value is None else float(value[j])
                s.raw = int(a[j])
            if role == 'learner' and ANCHOR_OWN_STATE:
                ref_step(group)

        def ref_step(group):
            """ANCHOR_OWN_STATE: the reference model's step for the learner slots whose turn 1 is not over."""
            for s in group:
                s.ref_new_state = None
                if s.ref_state is not None and int(np.asarray(s.obs['global_'])[0, 4]) > 1:
                    s.ref_state = None  # turn 1 is over: no anchored decision left in this game
            sub = [s for s in group if s.ref_state is not None]
            if not sub:
                return
            n = len(sub)
            pad = list(range(n)) + [0] * (bucket(n) - n)
            with SP.Timer('act_ref'):
                o = {k: np.concatenate([np.asarray(sub[j].obs[k]) for j in pad]) for k in M.OBS_KEYS}
                ch = np.concatenate([np.asarray(C.features(sub[j].info)) for j in pad])
                st = tuple(np.concatenate([sub[j].ref_state[q] for j in pad]) for q in range(2))
                new_state = jax.device_get(M.infer(H.ref_params, H.ref_bstats, st, o, ch)[0])
            for j, s in enumerate(sub):
                s.ref_new_state = tuple(np.asarray(x[j:j + 1]) for x in new_state)

        def cut_all(reason):
            nonlocal stop_reason
            stop_reason = stop_reason or reason
            for s in slots:
                if s.active:
                    if s.window:
                        close(s, s.e, False, lambda: 0.0)
                    finish(s)

        try:
            while True:
                idle = [s for s in slots if not s.active]
                group = []
                for s in idle:
                    if can_start():
                        group.append(s)
                if group:
                    start(group)
                live = [s for s in slots if s.active]
                if not live:
                    break
                # ---- decisions: audit, one batched call per role, hooks per game, engine steps in parallel
                for s in live:
                    s.tp = int(s.info['to_play'][0])
                    s.role = 'learner' if s.tp == s.seat else 'frozen'
                    shown, reason = V.audit(np, E._IDS, s.obs, s.ep_dec['total'])
                    if shown:
                        counts['visibility_events'] += 1
                        counts['visible_cards'] += len(shown)
                        counts['visible_unverified'] += sum(c['origin'] == 'unverified' for c in shown)
                        counts['visible_selection_prompt'] += sum(c['origin'] == 'selection_prompt' for c in shown)
                        g = np.asarray(s.obs['global_'])[0]
                        V.append(out / 'visibility-events.jsonl', dict(episode=s.e, env_seed=seeds[s.k], total=total, viewer_seat=s.tp,
                                                                       role=s.role, previous_action=s.prev_action, cards=shown,
                                                                       stopped=reason, turn=int(g[4]), phase=int(g[5]), slot=s.i))
                        if reason:
                            raise V.TechnicalError('clear exposure: ' + reason)
                for role in ('learner', 'frozen'):
                    group = [s for s in live if s.role == role]
                    if group:
                        t_inf = time.time()
                        act(role, group)
                        counts[f'{role}_infer_seconds'] += time.time() - t_inf
                for s in live:
                    n = int(s.info['num_options'][0])
                    raw = s.raw
                    if not 0 <= raw < n:
                        raise V.TechnicalError('sampled an illegal option')
                    with use(s):
                        if CHECK:  # test only: the proxy must answer from this game's engine
                            snap = proxy.benchmark_snapshot()
                            assert snap['to_play'] == s.tp and len(snap['actions']) == n, (snap['to_play'], s.tp, len(snap['actions']), n)
                            counts['check_snapshots'] += 1
                        final = H.position_final(s.tp, raw, s.obs, s.info)
                        controlled = H.message_type(s.obs, raw) == V.POSITION_MESSAGE
                        if final != raw and not controlled:
                            raise V.TechnicalError('position adapter changed a non-position action')
                        if guard is not None:
                            allowed = guard.apply(s.role, s.info, proxy.benchmark_snapshot, final, s.logits,
                                                  np.random.default_rng((seeds[s.k], s.ep_dec['total'])).random())
                            if allowed != final:  # as with the position adapter: no PPO loss on a replaced action
                                final, controlled = allowed, True
                                counts[f'self_negate_guard_{s.role}'] += 1
                        prev = dict(seat=s.tp, role=s.role, index=final, message_type=H.message_type(s.obs, final),
                                    card_code=H.card_code(s.obs, final))
                    pre = s.states[s.tp]
                    s.states[s.tp] = s.new_state
                    if s.role == 'learner':
                        row = dict(H.step_row(s.obs, s.info), action=raw, logits=s.logits, value=float(s.value), controlled=controlled,
                                   first=s.learner_first, pre_state=pre, reward=0.0, done=False, episode=s.e)
                        if s.ref_state is not None:  # ANCHOR_OWN_STATE, turn 1 not over
                            row['ref_pre_state'] = s.ref_state
                            s.ref_state = s.ref_new_state
                            counts['ref_own_steps'] += 1
                        s.learner_first = False
                        s.window.append(row)
                        s.ep_learner.append(row)
                        counts['learner'] += 1
                        counts['learner_adapter_controlled'] += int(controlled)
                    else:
                        counts['frozen'] += 1
                    s.ep_dec[s.role] += 1
                    s.ep_dec['total'] += 1
                    s.prev_action = prev
                    s.w.send('step', final)
                with SP.Timer('env_wait'):
                    for s in live:
                        s.result = s.w.recv()
                for s in live:
                    obs, reward, term, trunc, info, clamp_counts, sec = s.result
                    s.result = None
                    SP.TIMES['env_step'] += sec
                    for col, c in clamp_counts.items():
                        clamps[col] += c
                    s.obs, s.info = obs, info
                    total += 1
                    s.decisions += 1
                    ended = bool(term[0] or trunc[0])
                    if ended:
                        end = V.classify_end(term[0], trunc[0], int(info['termination_reason'][0]), int(info['raw_winner'][0]), s.seat)
                        end['raw_win_reason'] = int(info['raw_win_reason'][0])
                        end['env_reward_actor_view'] = float(np.asarray(reward).reshape(-1)[0])
                        counts['end_' + end['kind']] += 1
                        if end['kind'] in ('timeout', 'step_limit'):
                            before = len(s.window)
                            s.window = [x for x in s.window if x['episode'] != s.e]
                            counts[f"dropped_{end['kind']}"] += before - len(s.window)
                            end['dropped_learner_steps'] = before - len(s.window)
                        else:
                            counts['natural_' + end['outcome']] += 1
                            if s.ep_learner:
                                s.ep_learner[-1]['reward'] = end['reward']
                                s.ep_learner[-1]['done'] = True
                        s.end = end
                        s.ep.update(end=end, last_actor=s.tp, last_actor_role=s.role)
                    learner_next = not ended and int(info['to_play'][0]) == s.seat
                    at_hard = total >= job['hard_decisions']
                    closing_end = ended and (total >= job['soft_decisions'] or episodes_started >= job['episode_cap'])
                    if (s.decisions - s.window_start >= W and (ended or learner_next)) or (ended and at_hard) or closing_end:
                        st = s.states[s.seat]
                        close(s, None if ended else s.e, learner_next, lambda: H.bootstrap(st, obs, info))
                        progress(dict(episode=s.e, slot=s.i, decisions=s.ep_dec['total']))
                    if ended:
                        finish(s)
                if total >= job['hard_decisions']:
                    cut_all('hard_decision_cap')
                    break
                why = stop_now()
                if why:
                    cut_all(why)
                    break
            if stop_reason is None:
                if total >= job['hard_decisions']:
                    stop_reason = 'hard_decision_cap'
                elif total >= job['soft_decisions']:
                    stop_reason = 'segment_complete'
                elif episodes_started >= job['episode_cap']:
                    stop_reason = 'episode_cap'
                else:
                    stop_reason = stop_now() or 'segment_complete'
            for s in slots:  # finished episodes only: terminal bootstrap
                if s.window:
                    close(s, None, False, lambda: 0.0)
            progress(None)
        except Exception as exc:
            kind = exc.kind if isinstance(exc, WorkerError) else ('technical' if isinstance(exc, V.TechnicalError) else
                                                                    'transient' if isinstance(exc, MemoryError) else 'unknown')
            error, error_kind, stop_reason = f'{type(exc).__name__}: {exc}', kind, 'error'
            traceback.print_exc()
            for s in slots:
                if s.active:
                    try:
                        finish(s)
                    except Exception:
                        traceback.print_exc()
                s.window = []  # an errored segment publishes nothing
            for w in POOL:
                w.kill()
            POOL.clear()
        finally:
            E.v.native = real_native
        if stop_reason == 'error':
            for s in slots:
                s.window = []
        left = sum(len(s.window) for s in slots)
        if left:
            raise V.TechnicalError(f'{left} learner steps left in unclosed windows')
        return dict(env_decisions=total, episodes_started=episodes_started, next_episode_index=e + 1, windows=window_index,
                    updates=updates, stop_reason=stop_reason, error=error, error_kind=error_kind, seconds=time.time() - t0,
                    counts=dict(counts), parallel_games=n_slots)
    return collect_segment
