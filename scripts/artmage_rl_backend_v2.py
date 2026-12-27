"""Artmage autonomous training backend, v2: the child jobs that scripts/artmage_continuous_v2.py starts (one at a time).
Same rules as v1 (scripts/artmage_rl_backend.py, kept unchanged for the CPU run); v2 adds the GPU device check and a
bit-exact comparison of every saved weight with memory at checkpoint time (the logits comparison keeps a configured
tolerance, 0 by default).

  artmage_rl_backend.py train JOB_DIR      one training segment from the latest valid checkpoint (or the registered
                                           start model) -> verified checkpoint published under ROOT/checkpoints/
  artmage_rl_backend.py evaluate JOB_DIR   128 natural battles (64 dev seed pairs, seats swapped) vs the fixed opponent
                                           + the 13 retention cases, for one checkpoint (or the start model)

The job directory holds job.json (written by the controller); the job writes progress.json (heartbeat), its logs and
result.json there. Runs inside the controller's sandbox: the repository is mounted read-only (also at the old absolute
path ARTMAGE_COMPAT_ROOT), only the run root is writable. No network, no LLM/API calls.

Training (natural Artmage mirror, normal dealing and draws, fixture empty, fresh env per episode):
  - learner = current params (sampling from its final base + chain-head logits), fixed opponent = the registered
    opponent pair (sampling, never updated); separate params, RNN states and position adapters per seat, reset every
    episode; the learner seat alternates with the global episode index; adapter-owned position decisions stay in the
    RNN history and are excluded from the PPO loss;
  - episode end from the native's raw end info (patched runtime): termination_reason 2 -> native timeout, 1 or
    truncated -> step limit; both drop the episode's learner steps still in the open window (no outcome is invented,
    never counted as a draw). termination_reason 0 + terminated: raw_winner 0/1 -> +1/-1 from the learner seat,
    raw_winner 2 (PLAYER_NONE) -> natural draw, reward 0. Anything else stops the run (end information failure);
  - windows, bootstrap, GAE, PPO + rehearsal: the rules and functions of experiments/artmage-rl-training-20261112
    (rlt_train.close_window / gae / chunk_arrays, rlt_model.update_step, hb_data.BlockSampler; hash-checked);
  - the segment ends at its soft budget only at an episode end (the window closes there, terminal bootstrap); a hard
    cap (run budget) cuts the episode with the registered cut rule; STOP / deadline end it at a window close;
  - the checkpoint (params, Adam state, PRNG key, sampler state, counters) is written to a temporary directory,
    re-read and compared with the in-memory state in this process (logits, argmax and adapter actions on the 40
    rehearsal histories, finiteness, optimizer leaves, key, sampler), and only then renamed into place.
"""
import collections
import copy
import gc
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

T_PROCESS = time.time()

POSITION_MESSAGE = 5
HAND, DECK = 2, 1
MAX_VISIBLE = 15
SOURCES = ('F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'pairs-A', 'pairs-B')
RETAIN = [f'Artmage-g{i:02d}-p0' for i in range(6, 12)] + [f'F{i}-V' for i in range(7)]
# Registered hashes (experiments/artmage-rl-training-20261112/amendment-1.json) of the old modules reused unchanged.
OLD_CODE_SHA = {
    'artmage_teacher.py': 'a126284eff7a2d7ef3c602ade0aa5f196f7ddea77333213c27a197ade21b78f3',
    'batch_data.py': '3f21a0f495111f82678e93c5434d9c2dd65b2467c4f7c3341a0eddab66b3aad7',
    'batch_plans.py': '68d5945d80d663ba7f85b56ffbd6490a00998aaa1d5cca14663e18e6956f1123',
    'hb_data.py': '502de35cabab73e9448e5d20e61aa53ce594aa8eb08ad2beebe0740618ebc893',
    'hb_plans.py': '8fc90ad7f704a2f141669d1075827cf3513f015989a95d472f353aaae6ab40cd',
    'hb_runs.py': '88e694125079d2a9687490f1120186b536939b8750f731266efae56b167a0c14',
    'pilot_data.py': 'dc749fb5ea77419741d0e7469edd7f423db241eae11ccafe399f76a04c3417e8',
    'rlt_model.py': '7b3e77e69a80ae4297b917670521cc3e4fde4eec0e7d45dd06e19906fdb0208d',
    'rlt_stats.py': '74d09387f69bf9ed42257e48e99bec96af69c9be466c0d0e4820f1b8c7a0ec6d',
    'rlt_train.py': '05088b05dc4118421a5c886ec1df92449ee9c4e061e2b57d32841ac89d0fe6f1',
}
OLD_RL = 'experiments/artmage-rl-training-20261112'
HAND_BRANCH_CODE = 'experiments/artmage-hand-branch-20261110/code'
BATCH = 'experiments/artmage-basic-openings-batch-20261110'


# ------------------------------------------------------------------ small io helpers
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now_jst():
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec='seconds')


def append(path, row):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=float) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1, default=float) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DeadlineReached(RuntimeError):
    """The run's wall-time deadline arrived during an evaluation: a normal, incomplete end (not an error)."""


class TechnicalError(RuntimeError):
    """Stops the run without retry: non-finite values, clear information exposure, hash mismatch, end-information or
    save-verification failure."""
    kind = 'technical'


# ------------------------------------------------------------------ pure end rules (unit-tested without the engine)
def classify_end(terminated, truncated, termination_reason, raw_winner, seat):
    """Episode end from the patched native's raw information, from the view of `seat` (learner or candidate).

    termination_reason 2 = native timeout dummy state (checked first: it also sets terminated), 1 / truncated = step
    limit; 0 + terminated = natural end with the core's MSG_WIN winner: 0 / 1 = that player won, 2 = PLAYER_NONE =
    draw. Returns kind in {timeout, step_limit, natural}; reward is None unless natural."""
    tr = None if termination_reason is None else int(termination_reason)
    w = None if raw_winner is None else int(raw_winner)
    base = dict(termination_reason=tr, raw_winner=w, seat=seat)
    if tr == 2:
        return dict(base, kind='timeout', outcome=None, reward=None)
    if tr == 1 or bool(truncated):
        return dict(base, kind='step_limit', outcome=None, reward=None)
    if not bool(terminated):
        raise TechnicalError(f'episode end without terminated/truncated (termination_reason={tr})')
    if tr != 0:
        raise TechnicalError(f'unknown termination_reason {tr}')
    if w in (0, 1):
        won = w == seat
        return dict(base, kind='natural', outcome='win' if won else 'loss', reward=1.0 if won else -1.0)
    if w == 2:
        return dict(base, kind='natural', outcome='draw', reward=0.0)
    raise TechnicalError(f'natural end without a winner record (raw_winner={w})')


def seat_for(episode_index, first_seat):
    return (int(episode_index) + int(first_seat)) % 2


# ------------------------------------------------------------------ environment bootstrap inside the sandbox
class Context:
    """Paths, config and imported modules of one job (engine and JAX are imported here)."""

    def __init__(self, job_dir):
        self.job_dir = Path(job_dir)
        self.job = read_json(self.job_dir / 'job.json')
        self.cfg = read_json(self.job['config_snapshot'])
        self.repo = Path(self.cfg['repo'])
        self.root = Path(self.job['root'])
        self.area = self.repo / self.cfg['area']
        self.compat = Path(self.cfg['compat_root'])
        os.environ['ARTMAGE_COMPAT_ROOT'] = str(self.compat)
        os.environ['ARTMAGE_PRIVATE_RUNTIME'] = str(self.area / self.cfg['runtime']['dir'])
        os.environ['ARTMAGE_NATIVE_SHA256'] = self.cfg['runtime']['native_sha256']
        os.environ['ARTMAGE_CARDS_CDB_SHA256'] = self.cfg['runtime']['cards_cdb_sha256']
        old_code = self.repo / OLD_RL / 'code'
        for name, digest in OLD_CODE_SHA.items():
            if sha(old_code / name) != digest:
                raise TechnicalError(f'reused module changed: {old_code / name}')
        sys.path.insert(0, str(self.area / 'code'))
        import artmage_entry as E  # private runtime and native, checked at import
        assert Path(E.__file__).resolve().parent == (self.area / 'code').resolve(), E.__file__
        sys.path.append(str(old_code))
        import jax
        jax.config.update('jax_default_matmul_precision', 'highest')
        if self.cfg['device'] == 'cpu' and any(d.platform != 'cpu' for d in jax.devices()):
            raise TechnicalError(f'device registered as cpu but JAX sees {jax.devices()}')
        if self.cfg['device'] == 'gpu' and not all(d.platform in ('gpu', 'rocm') for d in jax.devices()):
            raise TechnicalError(f'device registered as gpu but JAX sees {jax.devices()}')
        import numpy as np
        import jax.numpy as jnp
        self.E, self.jax, self.np, self.jnp = E, jax, np, jnp
        self.M = importlib.import_module('rlt_model')
        self.RT = importlib.import_module('rlt_train')
        self.HD = importlib.import_module('hb_data')
        for m in (self.M, self.RT, self.HD):
            assert Path(m.__file__).resolve().parent == old_code.resolve(), m.__file__
        from opponent_article_bc_common import features
        self.features = features
        self.loaded = E.loaded()

    def model_pair(self, spec):
        """spec = dict(base, base_sha256, head, head_sha256) with repo-relative or absolute paths -> (pair, want)."""
        pair = tuple(Path(spec[k]) if Path(spec[k]).is_absolute() else self.repo / spec[k] for k in ('base', 'head'))
        want = (spec['base_sha256'], spec['head_sha256'])
        got = (sha(pair[0]), sha(pair[1]))
        if got != want:
            raise TechnicalError(f'model hash mismatch {pair}: {got} != {want}')
        return pair, want

    def stop_requested(self):
        path = self.root / 'STOP'
        return path.exists() and path.read_text().strip() == 'now'


# ------------------------------------------------------------------ training hooks (engine + JAX)
class Trainer:
    def __init__(self, C):
        self.C = C
        jax, np, M, HD = C.jax, C.np, C.M, C.HD
        job = C.job
        assert (M.CONFIG['gamma'], M.CONFIG['gae_lambda']) == (C.RT.GAMMA, C.RT.GAE_LAMBDA) == (1.0, 0.95)
        for k, v in C.cfg['training']['ppo'].items():
            if M.CONFIG[k] != v:
                raise TechnicalError(f'rlt_model.CONFIG[{k}] = {M.CONFIG[k]} differs from the registered {v}')
        self.optimizer = M.make_optimizer()
        self.existing, self.names, self.pairs, self.data_stats = HD.load()
        self.length = max([len(s['labels']) for g in self.existing for s in self.existing[g]] +
                          [len(s['labels']) for g in self.pairs for p in self.pairs[g] for _, _, s in p['hands']])
        resume = job.get('resume')
        if resume:
            ck = Path(resume['dir'])
            files = read_json(ck / 'manifest.json')['files']
            for name, digest in files.items():
                if sha(ck / name) != digest:
                    raise TechnicalError(f'checkpoint file changed: {ck / name}')
            self.params, self.bstats, self.original_base = M.load_pair(ck / 'base.flax_model', ck / 'chain-head.flax_model')
            self.opt_state = self.restore_opt(ck / 'opt_state.msgpack')
            self.key = jax.numpy.asarray(read_json(ck / 'rng.json')['key'], dtype=jax.numpy.uint32)
            self.sampler = self.restore_sampler(read_json(ck / 'sampler.json'))
            self.sampler_counts = read_json(ck / 'sampler.json')['counts']
            self.lineage = read_json(ck / 'counters.json')
        else:
            (b, h), _ = C.model_pair(C.cfg['models']['start'])
            self.params, self.bstats, self.original_base = M.load_pair(b, h)
            self.opt_state = self.optimizer.init(self.params)  # fresh Adam: the old run saved no optimizer state
            self.key = jax.random.PRNGKey(int(job['ppo_seed']))
            self.sampler = HD.BlockSampler(self.existing, self.pairs, int(job['rehearsal_seed']))
            self.sampler_counts = dict(existing_minibatches=0, pair_minibatches=0)
            self.lineage = dict(env_decisions=0, learner_decisions=0, frozen_decisions=0, updates=0, windows=0, episodes=0,
                                learner_loss_steps=0, segments=0)
        (fb, fh), self.frozen_want = C.model_pair(C.cfg['models']['opponent'])
        self.frozen, self.frozen_bstats, _ = M.load_pair(fb, fh)
        seq0 = self.existing['F0'][0]
        self.dummy = dict(obs={k: seq0[k][0] for k in M.OBS_KEYS}, chain=seq0['chain'][0], action=0, logits=np.zeros(128, np.float32),
                          controlled=True, first=True, pre_state=tuple(np.zeros((1, 512), np.float32) for _ in range(2)))
        bstats, optimizer = self.bstats, self.optimizer
        self.step_fn = jax.jit(lambda p, o, c, r: M.update_step(p, o, bstats, c, r, optimizer, len(SOURCES)))
        self.adapter_module = C.E._adapter()
        self.adapters = {}
        self._logits = None

    # ---- state files
    def opt_template(self):
        return self.optimizer.init(self.params)

    def restore_opt(self, path):
        import flax.serialization as ser
        return ser.from_state_dict(self.optimizer.init(self.params), ser.msgpack_restore(Path(path).read_bytes()))

    def sampler_state(self):
        s = self.sampler

        def rng(r):
            return r.bit_generator.state
        return dict(rng=rng(s.rng), existing_rng=rng(s.existing.rng), queue=[[k, v] for k, v in s.queue])

    def restore_sampler(self, state):
        import numpy as np
        s = self.C.HD.BlockSampler(self.existing, self.pairs, 0)
        s.rng = np.random.default_rng()
        s.rng.bit_generator.state = state['rng']
        s.existing.rng = np.random.default_rng()
        s.existing.rng.bit_generator.state = state['existing_rng']

        def item(k, v):
            if k == 'existing':
                return (k, [tuple(x) for x in v])
            return (k, tuple(v))
        s.queue = [item(k, v) for k, v in state['queue']]
        return s

    # ---- engine / model hooks
    def init_state(self):
        return self.C.M.init_state(1)

    def _obs(self, obs):
        jnp, np = self.C.jnp, self.C.np
        return {k: jnp.asarray(np.asarray(obs[k])) for k in self.C.M.OBS_KEYS}

    def infer(self, role, state, obs, info):
        M, np, jnp = self.C.M, self.C.np, self.C.jnp
        params, bstats = (self.params, self.bstats) if role == 'learner' else (self.frozen, self.frozen_bstats)
        new_state, logits, value = M.infer(params, bstats, state, self._obs(obs), jnp.asarray(self.C.features(info)))
        self._logits = logits
        return new_state, np.asarray(logits)[0].copy(), float(np.asarray(value)[0])

    def sample(self):
        jax = self.C.jax
        self.key, sub = jax.random.split(self.key)
        return int(jax.random.categorical(sub, self._logits[0]))

    def bootstrap(self, state, obs, info):
        _, _, value = self.C.M.infer(self.params, self.bstats, state, self._obs(obs), self.C.jnp.asarray(self.C.features(info)))
        return float(self.C.np.asarray(value)[0])

    def reset_adapters(self):
        class Preset:
            def __init__(self):
                self.raw = None

            def act(self, obs, info):
                return self.raw

            def reset(self):
                self.raw = None
        self.adapters = {p: self.adapter_module.PositionPolicy(Preset(), self.C.E._IDS) for p in (0, 1)}

    def position_final(self, seat, raw, obs, info):
        self.adapters[seat].base.raw = raw
        return int(self.adapters[seat].act(obs, info))

    def message_type(self, obs, idx):
        return int(self.C.np.asarray(obs['actions_'])[0, idx, 3])

    def card_code(self, obs, idx):
        row = self.C.np.asarray(obs['actions_'])[0, idx]
        return self.C.E._IDS.get(int(row[1]) * 256 + int(row[2]), 0)

    def step_row(self, obs, info):
        np = self.C.np
        return dict(obs={k: np.asarray(obs[k])[0].copy() for k in self.C.M.OBS_KEYS}, chain=np.asarray(self.C.features(info))[0].copy())

    def update(self, steps):
        np, M, RT = self.C.np, self.C.M, self.C.RT
        out = []
        for part in np.array_split(np.arange(len(steps)), M.CONFIG['minibatches_per_window']):
            chunk = RT.chunk_arrays([steps[i] for i in part], self.dummy, M.CONFIG['chunk_length'], M.OBS_KEYS)
            item = self.sampler.next()
            self.sampler_counts['existing_minibatches' if item[0] == 'existing' else 'pair_minibatches'] += 1
            reh, names = self.C.HD.make_batch(self.existing, self.pairs, item, self.length)
            reh['source'] = np.array(RT.source_index(item), np.int32)
            params, opt_state, metrics = self.step_fn(self.params, self.opt_state, RT.to_device(self.C.jnp, chunk), RT.to_device(self.C.jnp, reh))
            self.params, self.opt_state = params, opt_state
            m = {k: np.asarray(x).tolist() for k, x in metrics.items()}
            m.update(rehearsal=names, rehearsal_kind=item[0], ppo_steps=int(chunk['mask'].sum()), chunk_steps=len(part),
                     reh_context_steps=int(reh['real'].sum()))
            out.append(m)
        return out

    def notfinite(self):
        s = self.opt_state
        return dict(notfinite_count=int(self.C.np.asarray(s.notfinite_count)), total_notfinite=int(self.C.np.asarray(s.total_notfinite)))

    def episode_extra(self):
        return dict(position_events={str(p): len(a.positions.events) for p, a in self.adapters.items()},
                    position_changed={str(p): sum(1 for x in a.positions.events if x.get('changed')) for p, a in self.adapters.items()})


def audit(np, ids, obs, actions_so_far):
    """Opponent hand/deck identities in the observation (pilot amendment-1 rules, unchanged): every visible identity is
    recorded with its origin (selection_prompt = also offered as an action, otherwise unverified); a clear exposure
    (before any action of the episode, or more than 15 at once) stops the run. Audit values never reach the model."""
    cards = np.asarray(obs['cards_'])[0]
    actions = np.asarray(obs['actions_'])[0]
    action_ids = {int(x[1]) * 256 + int(x[2]) for x in actions[actions[:, 3] != 0]}
    hidden = (cards[:, 4] == 1) & np.isin(cards[:, 2], [DECK, HAND])
    shown = []
    for i in np.where(hidden & ((cards[:, 0] > 0) | (cards[:, 1] > 0)))[0]:
        cid = int(cards[i, 0]) * 256 + int(cards[i, 1])
        shown.append(dict(row=int(i), location='deck' if int(cards[i, 2]) == DECK else 'hand', card_id=cid, code=ids.get(cid, 0),
                          origin='selection_prompt' if cid in action_ids else 'unverified'))
    # 2026-12-14 (user: 「続けて」 after experiments/visibility-audit-20261214): the two 'clear exposure' stops of 12-13/14 were
    # an opponent whose hand had grown to 17-18 cards (増殖するＧ / マルチャミー・フワロス draws on the learner's turn 1)
    # being shown in full by キラーチューン・ロタリー ② 「相手の手札を全て確認する」 (a legal reveal, ~2 decisions). When the
    # shown cards are exactly every opponent hand row of the observation (no deck card, no hidden hand card), it is such a
    # full-hand confirmation: recorded (origin 'full_hand_confirm'), not a stop. Every other case is unchanged.
    opp_hand_rows = int(((cards[:, 4] == 1) & (cards[:, 2] == HAND)).sum())
    full_hand = bool(shown) and all(c['location'] == 'hand' for c in shown) and len(shown) == opp_hand_rows
    reason = None
    if shown and actions_so_far == 0:
        reason = 'opponent hand/deck identity visible before any action of the episode'
    elif len(shown) > MAX_VISIBLE and full_hand:
        for c in shown:
            c['origin'] = 'full_hand_confirm'
    elif len(shown) > MAX_VISIBLE:
        reason = f'{len(shown)} opponent hand/deck identities visible at once'
    return shown, reason


def collect_segment(H, out, job, clock):
    """One training segment. job: episode_index_start, seeds (list for episode_index_start..), first_learner_seat,
    soft_decisions, hard_decisions, episode_cap, window. clock: deadline() / heartbeat(progress)."""
    C = H.C
    np, RT, E = C.np, C.RT, C.E
    counts = collections.Counter()
    total, window_start, window = 0, 0, []
    updates = 0
    window_index = 0
    stop_reason, error, error_kind = None, None, None
    e = int(job['episode_index_start']) - 1
    seeds = job['seeds']
    W = int(job['window'])
    t0 = time.time()
    episodes_started = 0

    def progress(extra=None):
        row = dict(time=time.time(), time_jst=now_jst(), env_decisions=total, episodes_started=episodes_started,
                   next_episode_index=e + 1, windows=window_index, updates=updates, seconds=time.time() - t0,
                   in_episode=extra, counts=dict(counts))
        clock.heartbeat(row)

    def close(open_episode, learner_next, bootstrap_fn):
        """Close the current window (rlt_train.close_window rules), update, log; raises on a non-finite update."""
        nonlocal window, window_start, window_index, updates
        steps, binfo = RT.close_window(window, open_episode, learner_next, bootstrap_fn)
        counts['dropped_cut'] += binfo['dropped'] if binfo['bootstrap'] == 'cut_dropped' else 0
        wrow = dict(window=window_index, start_total=window_start, end_total=total, decisions=total - window_start,
                    learner_steps=len(window), update_steps=len(steps), loss_steps=sum(not s['controlled'] for s in steps),
                    minibatches=[], seconds=time.time() - t0, **binfo)
        if steps:
            for m in H.update(steps):
                m.update(minibatch=updates, window=window_index)
                append(out / 'minibatches.jsonl', m)
                wrow['minibatches'].append(updates)
                counts['ppo_loss_steps'] += int(m['ppo_steps'])
                counts['rehearsal_sequences'] += len(m['rehearsal'])
                counts['rehearsal_loss_steps'] += int(m['reh_steps'])
                updates += 1
        nf = H.notfinite()
        wrow.update(nf)
        append(out / 'windows.jsonl', wrow)
        window_index += 1
        window, window_start = [], total
        if nf['notfinite_count'] or nf['total_notfinite']:
            raise TechnicalError(f'non-finite update skipped by apply_if_finite: {nf}')

    while stop_reason is None:
        if total >= job['hard_decisions']:
            stop_reason = 'hard_decision_cap'
        elif total >= job['soft_decisions']:
            stop_reason = 'segment_complete'
        elif episodes_started >= job['episode_cap']:
            stop_reason = 'episode_cap'
        elif C.stop_requested():
            stop_reason = 'stop_requested'
        elif clock.past_deadline():
            stop_reason = 'deadline'
        if stop_reason:
            if window:  # finished episodes only (between episodes): terminal bootstrap
                try:
                    close(None, False, lambda: 0.0)
                except TechnicalError as exc:
                    error, error_kind, stop_reason = f'TechnicalError: {exc}', 'technical', 'error'
                    traceback.print_exc()
                progress(None)
            break
        e += 1
        k = e - int(job['episode_index_start'])
        if k >= len(seeds):
            raise TechnicalError('no registered episode seed left')
        seat = seat_for(e, job['first_learner_seat'])
        ep = dict(episode=e, env_seed=seeds[k], learner_seat=seat, start_total=total)
        append(out / 'episode-starts.jsonl', dict(episode=e, env_seed=seeds[k], learner_seat=seat, start_total=total, time_jst=now_jst()))
        episodes_started += 1
        ep_learner, learner_first, ep_dec, prev_action = [], True, collections.Counter(), None
        end, box = None, {}
        progress(dict(episode=e, started=True))
        try:
            box['env'], obs, info = E.natural_env(seeds[k], job['max_game_decisions'], job['native_timeout'])
            states = {0: H.init_state(), 1: H.init_state()}
            H.reset_adapters()
            while True:
                tp = int(info['to_play'][0])
                role = 'learner' if tp == seat else 'frozen'
                shown, reason = audit(np, E._IDS, obs, ep_dec['total'])
                if shown:
                    counts['visibility_events'] += 1
                    counts['visible_cards'] += len(shown)
                    counts['visible_unverified'] += sum(c['origin'] == 'unverified' for c in shown)
                    counts['visible_selection_prompt'] += sum(c['origin'] == 'selection_prompt' for c in shown)
                    g = np.asarray(obs['global_'])[0]
                    append(out / 'visibility-events.jsonl', dict(episode=e, env_seed=seeds[k], total=total, viewer_seat=tp, role=role,
                                                                 previous_action=prev_action, cards=shown, stopped=reason,
                                                                 turn=int(g[4]), phase=int(g[5])))
                    if reason:
                        raise TechnicalError('clear exposure: ' + reason)
                pre = states[tp]
                t_inf = time.time()
                new_state, logits, value = H.infer(role, pre, obs, info)
                counts[f'{role}_infer_seconds'] += time.time() - t_inf
                n = int(info['num_options'][0])
                raw = H.sample()
                if not 0 <= raw < n:
                    raise TechnicalError('sampled an illegal option')
                final = H.position_final(tp, raw, obs, info)
                controlled = H.message_type(obs, raw) == POSITION_MESSAGE
                if final != raw and not controlled:
                    raise TechnicalError('position adapter changed a non-position action')
                states[tp] = new_state
                if role == 'learner':
                    row = dict(H.step_row(obs, info), action=raw, logits=logits, value=float(value), controlled=controlled,
                               first=learner_first, pre_state=pre, reward=0.0, done=False, episode=e)
                    learner_first = False
                    window.append(row)
                    ep_learner.append(row)
                    counts['learner'] += 1
                    counts['learner_adapter_controlled'] += int(controlled)
                else:
                    counts['frozen'] += 1
                ep_dec[role] += 1
                ep_dec['total'] += 1
                prev_action = dict(seat=tp, role=role, index=final, message_type=H.message_type(obs, final), card_code=H.card_code(obs, final))
                obs, reward, term, trunc, info = box['env'].step(np.array([final], np.int32))
                total += 1
                ended = bool(term[0] or trunc[0])
                if ended:
                    end = classify_end(term[0], trunc[0], int(info['termination_reason'][0]), int(info['raw_winner'][0]), seat)
                    end['raw_win_reason'] = int(info['raw_win_reason'][0])
                    end['env_reward_actor_view'] = float(np.asarray(reward).reshape(-1)[0])
                    counts['end_' + end['kind']] += 1
                    if end['kind'] in ('timeout', 'step_limit'):
                        before = len(window)
                        window = [s for s in window if s['episode'] != e]
                        counts[f"dropped_{end['kind']}"] += before - len(window)
                        end['dropped_learner_steps'] = before - len(window)
                    else:
                        counts['natural_' + end['outcome']] += 1
                        if ep_learner:
                            ep_learner[-1]['reward'] = end['reward']
                            ep_learner[-1]['done'] = True
                    ep.update(end=end, last_actor=tp, last_actor_role=role)
                learner_next = not ended and int(info['to_play'][0]) == seat
                at_hard = total >= job['hard_decisions']
                closing_end = ended and (total >= job['soft_decisions'] or episodes_started >= job['episode_cap'])
                if (total - window_start >= W and (ended or learner_next)) or at_hard or closing_end:
                    close(None if ended else e, learner_next, lambda: H.bootstrap(states[seat], obs, info))
                    progress(dict(episode=e, decisions=ep_dec['total']))
                    if not ended:
                        if at_hard:
                            stop_reason = 'hard_decision_cap'
                        elif C.stop_requested():
                            stop_reason = 'stop_requested'
                        elif clock.past_deadline():
                            stop_reason = 'deadline'
                if ended or stop_reason:
                    break
        except TechnicalError as exc:
            error, error_kind, stop_reason = f'{type(exc).__name__}: {exc}', 'technical', 'error'
            traceback.print_exc()
        except MemoryError as exc:
            error, error_kind, stop_reason = f'{type(exc).__name__}: {exc}', 'transient', 'error'
            traceback.print_exc()
        except Exception as exc:
            error, error_kind, stop_reason = f'{type(exc).__name__}: {exc}', 'unknown', 'error'
            traceback.print_exc()
        finally:
            if end is None:
                ep.update(end=None, cut_by=stop_reason or 'unknown')
                counts['episodes_cut'] += 1
            ep.update(end_total=total, decisions=total - ep['start_total'], learner_decisions=ep_dec['learner'],
                      frozen_decisions=ep_dec['frozen'], learner_steps=len(ep_learner), **H.episode_extra())
            try:
                obs = info = None  # noqa: F841  (drop step outputs before the release)
                E.release(box)
            except Exception as exc:
                error = error or f'release: {type(exc).__name__}: {exc}'
                error_kind = error_kind or 'technical'
                stop_reason = 'error'
                ep['release_error'] = str(exc)
                traceback.print_exc()
            append(out / 'episodes.jsonl', ep)
        print('EPISODE', json.dumps(dict(episode=e, seat=seat, decisions=ep['decisions'], end=(ep['end'] or {}).get('kind'),
                                         outcome=(ep['end'] or {}).get('outcome'))), 'total', total, 'updates', updates,
              f'{time.time() - t0:.0f}s', flush=True)
    progress(None)
    if stop_reason == 'error':
        window = []  # an errored segment publishes nothing; its open window is discarded with the job
    if window:
        raise TechnicalError(f'{len(window)} learner steps left in an unclosed window')
    return dict(env_decisions=total, episodes_started=episodes_started, next_episode_index=e + 1, windows=window_index, updates=updates,
                stop_reason=stop_reason, error=error, error_kind=error_kind, seconds=time.time() - t0, counts=dict(counts))


# ------------------------------------------------------------------ checkpoint: write, verify in-process, publish
def rehearsal_items(H):
    return [s for g in sorted(H.existing) for s in H.existing[g]] + [s for g in sorted(H.pairs) for p in H.pairs[g] for _, _, s in p['hands']]


def verify_saved(H, ck):
    """Re-read the saved pair through the isolated entry (hash-checked) and compare with the in-memory params on all
    40 rehearsal histories: logits (max abs diff must be 0), neural argmax, adapter final actions; weights finite;
    optimizer leaves, PRNG key and sampler state round-trip exactly."""
    C = H.C
    jax, jnp, np, E, M = C.jax, C.jnp, C.np, C.E, C.M
    files = read_json(ck / 'manifest.json')['files']
    want = (files['base.flax_model'], files['chain-head.flax_model'])
    reloaded = E.create_policy(ck / 'base.flax_model', ck / 'chain-head.flax_model', want, positions=False)
    bstats = M.load_pair(ck / 'base.flax_model', ck / 'chain-head.flax_model')[1]
    items = rehearsal_items(H)
    max_diff, argmax_equal = 0.0, True
    for s in items:
        st_mem, st_file = M.init_state(1), reloaded.state
        for t in range(len(s['labels'])):
            o = {k: jnp.asarray(s[k][t:t + 1]) for k in M.OBS_KEYS}
            ch = jnp.asarray(s['chain'][t:t + 1])
            st_mem, l_mem, _ = M.infer(H.params, bstats, st_mem, o, ch)
            st_file, l_file = reloaded.infer(reloaded.base, reloaded.head, st_file, dict(o, mask_=None), ch)
            max_diff = max(max_diff, float(jnp.max(jnp.abs(l_mem - l_file))))
            argmax_equal &= int(jnp.argmax(l_mem[0])) == int(jnp.argmax(l_file[0]))

    class MemoryPolicy:
        def __init__(self):
            self.reset()

        def reset(self):
            self.state = M.init_state(1)

        def act(self, obs, info):
            o = {k: jnp.asarray(obs[k]) for k in M.OBS_KEYS}
            self.state, logits, _ = M.infer(H.params, bstats, self.state, o, jnp.asarray(C.features(info)))
            return int(np.asarray(logits)[0].argmax())
    module = E._adapter()
    adapter_equal = True
    for s in items:
        finals = []
        for pol in [E.create_policy(ck / 'base.flax_model', ck / 'chain-head.flax_model', want, positions=True),
                    module.PositionPolicy(MemoryPolicy(), E._IDS)]:
            pol.reset()
            acts = []
            for t in range(len(s['labels'])):
                obs = {k: s[k][t:t + 1] for k in M.OBS_KEYS}
                obs['mask_'] = None
                ch = s['chain'][t]
                info = dict(num_options=np.array([int(np.sum(s['actions_'][t, :, 3] != 0))]), to_play=np.zeros(1, np.int32),
                            public_chain_length=np.array([ch[0]]), public_chain_player=np.array([1 if ch[1] == 2 else 0]),
                            public_chain_card_id=np.array([ch[2]]), public_chain_effect=np.array([ch[3]]))
                acts.append(int(pol.act(obs, info)))
            finals.append(acts)
        adapter_equal &= finals[0] == finals[1]
    import flax.serialization as ser
    finite = {}
    saved = {}
    for name in ['base.flax_model', 'chain-head.flax_model']:
        tree = ser.msgpack_restore((ck / name).read_bytes())
        saved[name] = tree['params']
        finite[name] = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(tree)))
    mem = jax.device_get(H.params)
    weights_bitwise_equal = all(
        jax.tree.structure(saved[f]) == jax.tree.structure(mem[part])
        and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree.leaves(saved[f]), jax.tree.leaves(mem[part])))
        for f, part in (('base.flax_model', 'base'), ('chain-head.flax_model', 'head')))
    tolerance = float(C.cfg['training'].get('verify_logit_tolerance', 0.0))
    mem_finite = bool(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(H.params)))
    opt_back = H.restore_opt(ck / 'opt_state.msgpack')
    la, lb = jax.tree.leaves(H.opt_state), jax.tree.leaves(opt_back)
    opt_equal = len(la) == len(lb) and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(la, lb))
    key_equal = read_json(ck / 'rng.json')['key'] == np.asarray(H.key).tolist()
    probe_a = copy.deepcopy(H.sampler)
    probe_b = H.restore_sampler(read_json(ck / 'sampler.json'))
    sampler_equal = [probe_a.next() for _ in range(12)] == [probe_b.next() for _ in range(12)]
    ok = (weights_bitwise_equal and max_diff <= tolerance and argmax_equal and adapter_equal and all(finite.values()) and mem_finite
          and opt_equal and key_equal and sampler_equal)
    return dict(ok=ok, weights_bitwise_equal=weights_bitwise_equal, logit_tolerance=tolerance,
                max_abs_logit_diff_memory_vs_saved=max_diff, argmax_equal=argmax_equal, adapter_final_actions_equal=adapter_equal,
                saved_weights_finite=finite, memory_weights_finite=mem_finite, optimizer_state_equal=opt_equal, prng_key_equal=key_equal,
                sampler_next12_equal=sampler_equal, sequences_checked=len(items), base_sha256=want[0], head_sha256=want[1])


def save_checkpoint(H, ckroot, ck_id, counters, meta):
    """Write to ckroot/.tmp-<id>, verify in this process, rename to ckroot/<id>. Returns (dir, verification)."""
    import flax.serialization as ser
    C = H.C
    tmp = ckroot / f'.tmp-{ck_id}'
    final = ckroot / ck_id
    if final.exists():
        raise TechnicalError(f'checkpoint exists: {final}')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    C.M.save_pair(H.params, H.original_base, tmp / 'base.flax_model', tmp / 'chain-head.flax_model')
    (tmp / 'opt_state.msgpack').write_bytes(ser.msgpack_serialize(ser.to_state_dict(C.jax.device_get(H.opt_state))))
    write_json(tmp / 'rng.json', dict(key=C.np.asarray(H.key).tolist(), kind='jax PRNGKey (uint32[2]) used for both seats\' sampling'))
    write_json(tmp / 'sampler.json', dict(H.sampler_state(), counts=H.sampler_counts))
    write_json(tmp / 'counters.json', counters)
    files = {p.name: sha(p) for p in sorted(tmp.iterdir()) if p.is_file()}
    write_json(tmp / 'manifest.json', dict(id=ck_id, files=files, **meta))
    for p in tmp.iterdir():
        with p.open('rb') as handle:
            os.fsync(handle.fileno())
    verification = verify_saved(H, tmp)
    manifest = read_json(tmp / 'manifest.json')
    manifest['verification'] = verification
    write_json(tmp / 'manifest.json', manifest)
    if not verification['ok']:
        failed = ckroot / f'.failed-{ck_id}'
        tmp.rename(failed)
        fsync_dir(ckroot)
        raise TechnicalError(f'saved checkpoint does not reproduce the in-memory state: {verification}')
    for p in tmp.iterdir():
        os.chmod(p, 0o444)
    tmp.rename(final)
    fsync_dir(ckroot)
    return final, verification


class Clock:
    def __init__(self, job_dir, deadline):
        self.path = Path(job_dir) / 'progress.json'
        self.deadline = float(deadline)

    def past_deadline(self):
        return time.time() >= self.deadline

    def heartbeat(self, row):
        write_json(self.path, row)


def train_job(job_dir):
    C = Context(job_dir)
    job = C.job
    out = C.job_dir
    print('LOADED', json.dumps(C.loaded), flush=True)
    H = Trainer(C)
    clock = Clock(out, job['deadline_unix'])
    stats = collect_segment(H, out, job, clock)
    result = dict(job=job['id'], kind='train', started_jst=job.get('started_jst'), loaded=C.loaded, segment=stats,
                  sampler_counts=H.sampler_counts, native_lua_errors=C.E.v.native.get_lua_error_count(), live_duels=C.E.live_duels(),
                  data=H.data_stats, rehearsal_length=H.length)
    if stats['error']:
        result.update(status='error', error=stats['error'], error_kind=stats['error_kind'])
        write_json(out / 'result.json', result)
        print('RESULT', json.dumps({k: result[k] for k in ['status', 'error', 'error_kind']}), flush=True)
        return 3
    c = stats['counts']
    lineage = dict(H.lineage)
    lineage.update(env_decisions=lineage['env_decisions'] + stats['env_decisions'],
                   learner_decisions=lineage['learner_decisions'] + c.get('learner', 0),
                   frozen_decisions=lineage['frozen_decisions'] + c.get('frozen', 0),
                   learner_loss_steps=lineage['learner_loss_steps'] + c.get('ppo_loss_steps', 0),
                   updates=lineage['updates'] + stats['updates'], windows=lineage['windows'] + stats['windows'],
                   episodes=lineage['episodes'] + stats['episodes_started'], segments=lineage['segments'] + 1,
                   next_episode_index=stats['next_episode_index'])
    if stats['env_decisions'] == 0 and stats['updates'] == 0:
        result.update(status='ok', checkpoint=None, note='no decision in this job (stopped before the first episode); nothing saved')
        write_json(out / 'result.json', result)
        print('RESULT', json.dumps(dict(status='ok', checkpoint=None, stop_reason=stats['stop_reason'])), flush=True)
        return 0
    ck_id = f"{job['consumed_env_decisions_before'] + stats['env_decisions']:09d}-{job['id']}"
    meta = dict(job=job['id'], parent=(job.get('resume') or {}).get('id', 'start-model'), created_jst=now_jst(),
                start_model=C.cfg['models']['start'], opponent=C.cfg['models']['opponent'], loaded_native_sha256=C.loaded['native_sha256'],
                resume_scope='weights + Adam state + PRNG key + rehearsal sampler + counters at an episode/window boundary; '
                             'no native duel, RNN history or unfinished rollout is saved: a resumed segment starts a new episode')
    ck, verification = save_checkpoint(H, C.root / 'checkpoints', ck_id, lineage, meta)
    result.update(status='ok', checkpoint=dict(id=ck_id, dir=str(ck), base_sha256=verification['base_sha256'],
                                              head_sha256=verification['head_sha256'], manifest_sha256=sha(ck / 'manifest.json')),
                  verification=verification, lineage=lineage)
    write_json(out / 'result.json', result)
    print('RESULT', json.dumps(dict(status='ok', checkpoint=ck_id, stop_reason=stats['stop_reason'], env_decisions=stats['env_decisions'],
                                    updates=stats['updates'], verification_ok=verification['ok'])), flush=True)
    return 0


# ------------------------------------------------------------------ evaluation
def public_board(s):
    """Public board at a turn start. The native snapshot does not list deck cards, so deck counts are unknown (null),
    never 0."""
    cards = s['cards']

    def count(c, loc):
        return sum(1 for x in cards if x['controller'] == c and x['location'] == loc)
    out = dict(turn=s['turn_count'], turn_player=s['turn_player'], phase=s['phase'], lp=[s['lp0'], s['lp1']])
    for c in (0, 1):
        field = []
        for x in cards:
            if x['controller'] == c and x['location'] in (4, 8):
                up = bool(x['position'] & 5)
                field.append(dict(location=x['location'], sequence=x['sequence'], face_up=up, code=x['code'] if up else None, position=x['position']))
        out[f'p{c}'] = dict(hand=count(c, 2), deck=None, deck_note='not in the native snapshot (unknown)', extra=count(c, 64),
                            field=sorted(field, key=lambda r: (r['location'], r['sequence'])),
                            graveyard=sorted(x['code'] for x in cards if x['controller'] == c and x['location'] == 16),
                            banished_face_up=sorted(x['code'] for x in cards if x['controller'] == c and x['location'] == 32 and x['position'] & 5),
                            banished_face_down=sum(1 for x in cards if x['controller'] == c and x['location'] == 32 and not x['position'] & 5))
    return out


def battle(C, policies, seed, cand_seat, name, max_decisions, native_timeout):
    np, E = C.np, C.E
    v = E.v
    box = {}
    roles = {cand_seat: 'candidate', 1 - cand_seat: 'opponent'}
    for p in policies.values():
        p.reset()
    trace, boards, disclosed = [], [], []
    infer_s, decisions = collections.Counter(), collections.Counter()
    last_turn, result, error, step, max_wall = None, None, None, 0, 0.0
    try:
        box['env'], obs, info = E.natural_env(seed, max_decisions, native_timeout)
        while True:
            s = v.native.benchmark_snapshot()
            if s['turn_count'] != last_turn:
                boards.append(dict(step=step, **public_board(s)))
                last_turn = s['turn_count']
            shown, reason = audit(np, E._IDS, obs, step)
            if shown:
                disclosed.append(dict(step=step, turn=s['turn_count'], phase=s['phase'], to_play=s['to_play'], cards=shown, stopped=reason))
                if reason:
                    raise TechnicalError('clear exposure: ' + reason)
            tp = int(info['to_play'][0])
            if tp != s['to_play']:
                raise TechnicalError('to_play differs between info and snapshot')
            role = roles[tp]
            t = time.time()
            idx = int(policies[role].act(obs, info))
            infer_s[role] += time.time() - t
            decisions[role] += 1
            if not 0 <= idx < int(info['num_options'][0]):
                raise TechnicalError('illegal action index')
            a = s['actions'][idx] if idx < len(s['actions']) else {}
            trace.append(dict(step=step, seat=tp, role=role, turn=s['turn_count'], phase=s['phase'], message=s['message'],
                              selected={k: a.get(k) for k in ('act', 'code', 'effect', 'spec', 'place', 'position', 'phase', 'finish')}))
            t = time.time()
            obs, reward, term, trunc, info = box['env'].step(np.array([idx], np.int32))
            max_wall = max(max_wall, time.time() - t)
            step += 1
            if term[0] or trunc[0]:
                result = classify_end(term[0], trunc[0], int(info['termination_reason'][0]), int(info['raw_winner'][0]), cand_seat)
                result.update(raw_win_reason=int(info['raw_win_reason'][0]), last_actor=role, max_step_wall_seconds=max_wall)
                break
    except TechnicalError as exc:
        error = f'TechnicalError: {exc}'
        traceback.print_exc()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        obs = info = None  # noqa: F841
        E.release(box)
    positions = {role: dict(decisions=len(p.positions.events), changed=sum(1 for x in p.positions.events if x.get('changed'))) for role, p in policies.items()}
    return dict(name=name, seed=seed, candidate_seat=cand_seat, result=result, error=error, env_steps=step, decisions=dict(decisions),
                inference_seconds=dict(infer_s), last_turn=last_turn, position_adapter=positions, boards=boards, trace=trace,
                disclosed=disclosed, lua_errors=v.native.get_lua_error_count())


def game_valid(g):
    r = g['result']
    return bool(r) and not g['error'] and r['kind'] == 'natural'


def pair_summary(games, ev=None, boot_seed=90111202, reps=20000):
    """Seed pairs (candidate seat 0 and 1). Verified = both games natural ends (win/loss/draw) without error; a pair with
    a step limit, native timeout or error is excluded as a pair (raw rows kept). Win rate W/N and score rate
    (W + 0.5 D)/N over verified games. Intervals: the reviewed scripts/evaluate.py paired_wilson_ci95 for the win
    rate (pair score = wins/2, unit = seed pair; draws count as non-wins, never as half wins) and a seed-pair bootstrap
    (fixed seed) for the score rate - both exploratory on a reused development pool."""
    import random
    by = collections.defaultdict(dict)
    for g in games:
        by[g['pair']][g['candidate_seat']] = g
    verified, excluded, pair_scores, pair_points = [], [], [], []
    for pid in sorted(by):
        seat = by[pid]
        if 0 not in seat or 1 not in seat:
            excluded.append(dict(pair=pid, why='incomplete pair'))
            continue
        bad = [g for g in (seat[0], seat[1]) if not game_valid(g)]
        if bad:
            excluded.append(dict(pair=pid, why=[(g['candidate_seat'], g['error'] or (g['result'] or {}).get('kind')) for g in bad]))
            continue
        verified.append((pid, seat[0], seat[1]))
        w = sum(g['result']['outcome'] == 'win' for g in (seat[0], seat[1]))
        d = sum(g['result']['outcome'] == 'draw' for g in (seat[0], seat[1]))
        pair_scores.append(w / 2)
        pair_points.append((w + 0.5 * d) / 2)
    games_v = [g for _, a, b in verified for g in (a, b)]
    n = len(games_v)
    W = sum(g['result']['outcome'] == 'win' for g in games_v)
    D = sum(g['result']['outcome'] == 'draw' for g in games_v)
    L = sum(g['result']['outcome'] == 'loss' for g in games_v)
    out = dict(pairs_total=len(by), verified_pairs=len(verified), verified_games=n, wins=W, losses=L, draws=D,
               win_rate=W / n if n else None, score_rate=(W + 0.5 * D) / n if n else None, excluded_pairs=excluded,
               seats={label: dict(games=sum(1 for g in games_v if g['candidate_seat'] == s),
                                  wins=sum(1 for g in games_v if g['candidate_seat'] == s and g['result']['outcome'] == 'win'),
                                  losses=sum(1 for g in games_v if g['candidate_seat'] == s and g['result']['outcome'] == 'loss'),
                                  draws=sum(1 for g in games_v if g['candidate_seat'] == s and g['result']['outcome'] == 'draw'))
                      for s, label in [(0, 'first'), (1, 'second')]},
               raw=dict(games=len(games), natural=sum(1 for g in games if game_valid(g)),
                        step_limit=sum(1 for g in games if (g['result'] or {}).get('kind') == 'step_limit'),
                        timeout=sum(1 for g in games if (g['result'] or {}).get('kind') == 'timeout'),
                        errors=sum(1 for g in games if g['error'])))
    if ev is not None and n:
        lo, hi, se, k = ev.paired_wilson_ci95(pair_scores, W, n)
        out['win_rate_ci95_pairs'] = [lo, hi]
        out['win_rate_interval'] = 'scripts/evaluate.py paired_wilson_ci95 (unit = seed pair, pair score = wins/2)'
    if pair_points:
        rng = random.Random(boot_seed)
        m = len(pair_points)
        means = sorted(sum(pair_points[rng.randrange(m)] for _ in range(m)) / m for _ in range(reps))
        out['score_rate_bootstrap95_pairs'] = [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]
        out['score_rate_interval'] = f'seed-pair bootstrap, seed {boot_seed}, {reps} resamples (exploratory)'
    return out


def landing(free, reference_names, names):
    """rlt_summarize.landing by card name: every monster of the scripted own-turn-end board must be on the free run's
    own turn 1 end board. The scripted boards come from the batch study's summary.json (names; the per-case validation
    files were not migrated)."""
    t1 = free['checkpoints'].get('own_turn1_end')
    if not (t1 and reference_names):
        return None
    have = [names.get(c, str(c)) for c in t1['monsters']]
    miss = collections.Counter(reference_names) - collections.Counter(have)
    return dict(all_present=not miss, missing=sorted(miss.elements()), turn1_monsters=have, reference=list(reference_names))


def evaluate_job(job_dir):
    C = Context(job_dir)
    job = C.job
    out = C.job_dir
    print('LOADED', json.dumps(C.loaded), flush=True)
    np, E = C.np, C.E
    pair, want = C.model_pair(job['model'])
    opp_pair, opp_want = C.model_pair(C.cfg['models']['opponent'])
    ledger = C.root / 'eval-games.jsonl'
    clock = Clock(out, job['deadline_unix'])
    games, retention, status, error, error_kind = [], {}, 'ok', None, None
    try:
        # battles
        policies = dict(candidate=E.create_policy(pair[0], pair[1], want, positions=True),
                        opponent=E.create_policy(opp_pair[0], opp_pair[1], opp_want, positions=True))
        write_json(out / 'policies.json', {r: p.policy_metadata for r, p in policies.items()})
        (out / 'games').mkdir(exist_ok=True)
        for i, seed in enumerate(job['eval_seeds']):
            for cs in (0, 1):
                name = f'battle-{i:02d}-cand{cs}'
                if clock.past_deadline():
                    raise DeadlineReached('evaluation deadline reached')
                append(ledger, dict(event='start', job=job['id'], game=name, kind='battle', time_jst=now_jst()))
                g = battle(C, policies, seed, cs, name, job['max_game_decisions'], job['native_timeout'])
                g['pair'] = i
                with gzip.open(out / 'games' / f'{name}.json.gz', 'wt') as handle:
                    json.dump(g, handle)
                row = {k: g[k] for k in ['name', 'pair', 'seed', 'candidate_seat', 'result', 'error', 'env_steps', 'decisions',
                                         'inference_seconds', 'last_turn', 'position_adapter', 'lua_errors']}
                row.update(visible=sum(len(d['cards']) for d in g['disclosed']),
                           visible_unverified=sum(c['origin'] == 'unverified' for d in g['disclosed'] for c in d['cards']))
                append(out / 'games.jsonl', row)
                games.append(row)
                if E.live_duels() != 0:
                    raise TechnicalError('a duel is alive after a battle')
                clock.heartbeat(dict(time=time.time(), time_jst=now_jst(), games=len(games), last=name))
                r = g['result'] or {}
                print('BATTLE', json.dumps(dict(name=name, seed=seed, kind=r.get('kind'), outcome=r.get('outcome'), steps=g['env_steps'],
                                                error=g['error'])), flush=True)
                if g['error'] and 'TechnicalError' in g['error']:
                    raise TechnicalError(g['error'])
        # retention (frozen hb_runs, outputs rebound to this job directory)
        if job.get('retention', True):
            retention = run_retention(C, pair, want, out, ledger, clock)
    except DeadlineReached as exc:
        status, error = 'incomplete', str(exc)
    except TechnicalError as exc:
        status, error, error_kind = 'error', f'TechnicalError: {exc}', 'technical'
        traceback.print_exc()
    except Exception as exc:
        status, error, error_kind = 'error', f'{type(exc).__name__}: {exc}', 'unknown'
        traceback.print_exc()
    ev = importlib.import_module('rlt_stats').evaluate_module()  # reviewed scripts/evaluate.py, hash-checked
    summary = pair_summary(games, ev)
    result = dict(job=job['id'], kind='evaluate', status=status, error=error, error_kind=error_kind, model=job['model'], label=job['label'],
                  loaded=C.loaded, battles=summary, retention=retention, games_played=len(games) + len(retention.get('cases', {})),
                  native_lua_errors=E.v.native.get_lua_error_count(), live_duels=E.live_duels())
    write_json(out / 'result.json', result)
    print('RESULT', json.dumps(dict(status=status, error=error, verified_pairs=summary['verified_pairs'], W=summary['wins'], L=summary['losses'],
                                    D=summary['draws'], score_rate=summary['score_rate'],
                                    retention=retention.get('successes'))), flush=True)
    return 0 if status in ('ok', 'incomplete') else 3


def run_retention(C, pair, want, out, ledger, clock):
    old_code = C.repo / OLD_RL / 'code'
    hb_code = str(C.compat / HAND_BRANCH_CODE)
    for name in ('artmage_teacher', 'batch_plans', 'hb_plans'):
        importlib.import_module(name)  # cached from the old RL code dir before hb_runs inserts the hand-branch dir
    HR = importlib.import_module('hb_runs')
    while hb_code in sys.path:
        sys.path.remove(hb_code)
    for m in ('hb_runs', 'artmage_teacher', 'batch_plans', 'hb_plans'):
        assert Path(sys.modules[m].__file__).resolve().parent == old_code.resolve(), sys.modules[m].__file__
    A = HR.analysis()
    batch_summary = C.compat / BATCH / 'summary.json'
    reference = {n: v['own_turn_end']['monsters'] for n, v in read_json(batch_summary)['validation'].items()
                 if v.get('completed') and v.get('own_turn_end')}
    HR.ROOT = out
    HR.models = lambda which: (pair, want)
    cases = {}
    for name in RETAIN:
        if clock.past_deadline():
            raise DeadlineReached('evaluation deadline reached')
        append(ledger, dict(event='start', job=C.job['id'], game=name, kind='retention', time_jst=now_jst()))
        if name.startswith('Artmage-g'):
            row = HR.rt1(C.E, A, 'candidate', name)
            cases[name] = dict(kind='RT1', passed=bool(row['passed']), reason=row['reason'], visible=len(row['disclosed']), lua=row['lua_errors'])
        else:
            free = HR.free_run(C.E, A, 'candidate', name, out_dir='retain')
            land = landing(free, reference.get(name), C.E.v.names)
            cases[name] = dict(kind='F-V', passed=bool(land and land['all_present']), landing=land, failure=free['failure'],
                               reason=free['reason'], game_over=free['game_over'], visible=len(free['disclosed']), lua=free['lua_errors'])
        gc.collect()
        if C.E.live_duels() != 0:
            raise TechnicalError('a duel is alive after a retention case')
        clock.heartbeat(dict(time=time.time(), time_jst=now_jst(), retention=len(cases), last=name))
    return dict(cases=cases, successes=sorted(n for n, x in cases.items() if x['passed']), evaluated=len(cases),
                reference=dict(path=str(BATCH + '/summary.json'), sha256=sha(batch_summary)),
                rule='RT1: hb_runs.rt1 passed; F-V: every monster (by card name) of the scripted own-turn-end board present at the '
                     'free run\'s own turn 1 end')


def job_lock(job_dir):
    """One job process per run root at any time (OS lock, released when the process dies): a job that finds the lock
    held by a leftover process stops the run instead of training next to it."""
    import fcntl
    root = Path(read_json(Path(job_dir) / 'job.json')['root'])
    fd = os.open(str(root / '.job.lock'), os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise TechnicalError('another job process of this run root is still alive (job lock held)')
    return fd


def main(argv):
    kind, job_dir = argv[0], argv[1]
    try:
        _lock = job_lock(job_dir)  # noqa: F841  (held for the life of the process)
        code = train_job(job_dir) if kind == 'train' else evaluate_job(job_dir) if kind == 'evaluate' else None
        if code is None:
            raise SystemExit(__doc__)
        return code
    except TechnicalError as exc:
        traceback.print_exc()
        write_json(Path(job_dir) / 'result.json', dict(status='error', error=f'TechnicalError: {exc}', error_kind='technical'))
        return 3
    except MemoryError as exc:
        traceback.print_exc()
        write_json(Path(job_dir) / 'result.json', dict(status='error', error=f'MemoryError: {exc}', error_kind='transient'))
        return 3
    except BaseException as exc:
        traceback.print_exc()
        if not (Path(job_dir) / 'result.json').exists():
            write_json(Path(job_dir) / 'result.json', dict(status='error', error=f'{type(exc).__name__}: {exc}', error_kind='unknown'))
        raise


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
