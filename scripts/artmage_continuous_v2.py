#!/usr/bin/env python3
"""Artmage autonomous training controller, v2 (university PC): v1 plus a container executor for the GPU run.
Standard library only; never calls an LLM or API. v1 (scripts/artmage_continuous.py) stays unchanged for the CPU run
that was registered with it.

executor.kind = "bwrap" (v1 behaviour, CPU) or "docker" (rocm/jax container, GPU): every child job runs in its own
container named <unit>-<job id> with the GPU devices, the repository read-only (also at the old compat path), only the
run root writable (code/ and runtime/ read-only inside it), Docker memory / swap / CPU limits and nice; stopping a job
stops its container. Before each job the controller waits while another process uses the GPU (KFD process list),
and that waiting counts as running time.

  artmage_continuous.py register [--config C]            fix seeds, code/model/runtime hashes (before the first start)
  artmage_continuous.py start    [--config C]            start a registered run as a transient systemd user service
  artmage_continuous.py status   [--config C] [--json]   state, budgets, latest/best, last evaluation, service
  artmage_continuous.py stop     [--config C] [--now]    graceful: STOP=now, ends at the next safe boundary with a
                                                         verified checkpoint; --now: stop the service immediately
                                                         (children killed, the last verified checkpoint stays latest)
  artmage_continuous.py resume   [--config C] [--acknowledge-error]
                                                         continue a stopped run from its last verified checkpoint
  artmage_continuous.py run      [--config C]            the service's main loop (started by start/resume only)

Loop: limits/STOP/disk/lock checks -> baseline evaluation of the start model (once) -> training segments from the
latest verified checkpoint -> an evaluation every `evaluation.every_env_decisions` -> ... -> final evaluation at a
budget end. Evaluation results never change what the next segment trains from (always latest); the research best is
tracked separately and is never adopted or registered anywhere. Children run one at a time inside a read-only
sandbox (bwrap) where only the run root is writable.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO / 'config/artmage-continuous.json'
BACKEND = REPO / 'scripts/artmage_rl_backend_v2.py'
JST = timezone(timedelta(hours=9))
PHASES = ('registered', 'preparing', 'training', 'evaluating', 'waiting', 'stopped', 'error')
NORMAL_STOPS = ('stop_requested', 'wall_limit', 'env_decision_cap', 'episode_cap', 'eval_budget', 'disk_space', 'signal')
SEED_RULE = 'seed(stream, i) = 1 + int.from_bytes(sha256(f"artmage-autonomous/{master}/{stream}/{i}")[:8], "big") % (2**31 - 2), ' \
            'walked in order of i, skipping seeds found in the registered exclusion set and repeats'


# ------------------------------------------------------------------ helpers
def now_jst():
    return datetime.now(JST).isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1, default=str) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())


def append(path, row):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


class Run:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.cfg = json.loads(self.config_path.read_text())
        assert Path(self.cfg['repo']).resolve() == REPO, ('config repo differs from this checkout', self.cfg['repo'], REPO)
        self.root = (REPO / self.cfg['root']).resolve()
        self.area = (REPO / self.cfg['area']).resolve()  # private code/ and runtime/ (read-only for a trial root inside it)
        self.unit = self.cfg['service']['unit']
        self.log_path = self.root / 'logs/controller.log'

    # ---- files
    def p(self, *parts):
        return self.root.joinpath(*parts)

    def state(self):
        return read_json(self.p('state.json'))

    def save(self, state):
        state['updated_jst'] = now_jst()
        write_json(self.p('state.json'), state)
        self.write_status(state)

    def log(self, msg, **kw):
        line = f'{now_jst()} {msg}' + (f' {json.dumps(kw, ensure_ascii=False, default=str)}' if kw else '')
        print(line, flush=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a') as handle:
            handle.write(line + '\n')

    def stop_flag(self):
        path = self.p('STOP')
        return path.read_text().strip() if path.exists() else None

    def set_stop(self, text):
        path = self.p('STOP')
        tmp = path.with_name('STOP.tmp')
        tmp.write_text(text + '\n')
        tmp.replace(path)

    # ---- registration
    def code_files(self):
        files = [REPO / 'scripts/artmage_continuous_v2.py', BACKEND, self.area / 'build_runtime.sh']
        files += sorted((self.area / 'code').rglob('*.py'))
        rt = self.area / self.cfg['runtime']['dir']
        files += [rt / 'CMakeLists.txt', rt / 'agent/ygoenv/ygoenv/ygopro/ygopro.h', rt / 'agent/ygoenv/ygoenv/ygopro/ygopro.cpp']
        return {str(f.relative_to(REPO)): sha(f) for f in files}

    def seeds(self):
        """Training episode seeds (episode cap) and the fixed development evaluation seeds, with the exclusion set."""
        master = int(self.cfg['seeds']['master'])

        def stream(name, n, exclude):
            out, seen, i = [], set(exclude), 0
            while len(out) < n:
                d = hashlib.sha256(f'artmage-autonomous/{master}/{name}/{i}'.encode()).digest()
                s = 1 + int.from_bytes(d[:8], 'big') % (2 ** 31 - 2)
                i += 1
                if s in seen:
                    continue
                seen.add(s)
                out.append(s)
            return out, i
        past, sources = past_seeds()
        evaluation, ev_walk = stream('evaluation', int(self.cfg['evaluation']['battle_pairs']), past)
        training, tr_walk = stream('training', int(self.cfg['limits']['training_episodes']), past | set(evaluation))

        def single(name):
            d = hashlib.sha256(f'artmage-autonomous/{master}/{name}'.encode()).digest()
            return 1 + int.from_bytes(d[:8], 'big') % (2 ** 31 - 2)
        return dict(master=master, rule=SEED_RULE, evaluation=evaluation, training=training,
                    ppo_seed=single('ppo'), rehearsal_seed=single('rehearsal'),
                    walked=dict(evaluation=ev_walk, training=tr_walk),
                    exclusion=dict(count=len(past), sha256=hashlib.sha256(json.dumps(sorted(past)).encode()).hexdigest(),
                                   sources=sources,
                                   scope='integer values under keys containing "seed" in the JSON / JSONL files tracked by git in '
                                         'this repository (the migration snapshot); history that was not migrated is not covered'))

    def register(self):
        state = self.state()
        if state and state.get('jobs'):
            raise SystemExit('this root already has jobs; registration is fixed')
        self.root.mkdir(parents=True, exist_ok=True)
        if self.stop_flag() is None:
            self.set_stop('now')
        cfg = self.cfg
        models = {}
        for role in ('start', 'opponent'):
            m = cfg['models'][role]
            got = (sha(REPO / m['base']), sha(REPO / m['head']))
            if got != (m['base_sha256'], m['head_sha256']):
                raise SystemExit(f'{role} model hash differs: {got}')
            models[role] = dict(m, verified=True)
            for other in m.get('same_as', []):
                if (sha(REPO / other / 'base.flax_model'), sha(REPO / other / 'chain-head.flax_model')) != got:
                    raise SystemExit(f'{role}: {other} differs from {m["base"]}')
        if (models['start']['base_sha256'], models['start']['head_sha256']) == (models['opponent']['base_sha256'], models['opponent']['head_sha256']):
            raise SystemExit('start model and opponent must be the registered different pairs')
        native = self.area / cfg['runtime']['dir'] / 'agent/ygoenv/ygoenv/ygopro' / cfg['runtime']['native_name']
        if sha(native) != cfg['runtime']['native_sha256']:
            raise SystemExit('private native hash differs from the config')
        seeds = self.seeds()
        write_json(self.p('seeds.json'), seeds)
        reg = dict(registered_jst=now_jst(), config=str(self.config_path.relative_to(REPO)), config_sha256=sha(self.config_path),
                   code=self.code_files(), models=models, native=dict(path=str(native.relative_to(REPO)), sha256=sha(native)),
                   seeds_sha256=sha(self.p('seeds.json')), limits=cfg['limits'], segment=cfg['segment'], evaluation=cfg['evaluation'],
                   resources=cfg['resources'], device=cfg['device'], training=cfg['training'], retry=cfg['retry'],
                   auto_adopt=False, shared_registry_update=False)
        write_json(self.p('registration.json'), reg)
        self.save(dict(phase='registered', status='registered', root=str(self.root), unit=self.unit, jobs=[], evals=[],
                       consumed=dict(env_decisions=0, learner_decisions=0, frozen_decisions=0, training_episodes=0, eval_games=0,
                                     lost_env_decisions=0),
                       accumulated_seconds=0.0, next_episode_index=0, latest=None, best=None, last_eval_env_decisions=None,
                       last_evaluated=None, evaluating=None, zero_segments=0,
                       baseline=None, stop_reason=None, error=None, child_pid=None, controller_pid=None, retries={}, consecutive_errors=[]))
        print(json.dumps(dict(registered=str(self.p('registration.json')), seeds=dict(training=len(seeds['training']),
                                                                                      evaluation=len(seeds['evaluation']),
                                                                                      excluded_past=seeds['exclusion']['count'])), indent=1))

    def check_registration(self):
        reg = read_json(self.p('registration.json'))
        if reg is None:
            raise SystemExit('not registered')
        if sha(self.config_path) != reg['config_sha256']:
            return 'config changed after registration'
        if self.code_files() != reg['code']:
            changed = [k for k, v in self.code_files().items() if reg['code'].get(k) != v]
            return f'code changed after registration: {changed}'
        if sha(self.p('seeds.json')) != reg['seeds_sha256']:
            return 'seeds changed after registration'
        return None

    # ---- service control
    def systemctl(self, *args):
        return subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True)

    def unit_active(self):
        return self.systemctl('is-active', self.unit).stdout.strip()

    def locked(self):
        self.p('.lock').touch()
        fd = os.open(str(self.p('.lock')), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    def launch(self, mode):
        state = self.state()
        if state is None:
            raise SystemExit('not registered: run register first')
        if self.locked() or self.unit_active() in ('active', 'activating', 'deactivating'):
            raise SystemExit(f'already running ({self.unit})')
        problem = self.check_registration()
        if problem:
            raise SystemExit(problem)
        if mode == 'start' and state['jobs']:
            raise SystemExit('this run has started before; use resume')
        if mode == 'resume':
            if not state['jobs']:
                raise SystemExit('nothing to resume; use start')
            if state['phase'] == 'error' and not self.args.acknowledge_error:
                raise SystemExit(f"the run stopped on an error ({state.get('error')}); resume with --acknowledge-error after the cause is handled")
            exhausted = self.limit_reason(state, at_start=True)
            if exhausted and exhausted not in ('stop_requested',):
                raise SystemExit(f'nothing left to run: {exhausted}')
        linger = subprocess.run(['loginctl', 'show-user', os.environ.get('USER', ''), '-p', 'Linger', '--value'], capture_output=True, text=True).stdout.strip()
        if linger != 'yes':
            r = subprocess.run(['loginctl', 'enable-linger'], capture_output=True, text=True)
            print('loginctl enable-linger:', r.returncode, r.stderr.strip())
        res = self.cfg['resources']
        py = self.cfg['controller_python']
        cmd = ['systemd-run', '--user', '--collect', f'--unit={self.unit}', f'--description=Artmage autonomous training ({self.root.name})',
               f'--working-directory={REPO}', '-p', f"MemoryMax={res['memory_max']}", '-p', f"MemorySwapMax={res['swap_max']}",
               '-p', f"CPUQuota={res['cpu_quota']}", '-p', f"Nice={res['nice']}", '-p', 'KillMode=mixed',
               '-p', f"TimeoutStopSec={res['stop_timeout_seconds']}", '-p', 'Restart=no',
               py, '-B', '-u', str(Path(__file__).resolve()), 'run', '--config', str(self.config_path)]
        self.set_stop(f'lifted by {mode} at {now_jst()}')
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            self.set_stop('now')
            raise SystemExit(f'systemd-run failed: {r.stderr.strip()}')
        append(self.p('launches.jsonl'), dict(time_jst=now_jst(), mode=mode, command=cmd, systemd=r.stderr.strip() or r.stdout.strip()))
        time.sleep(3)
        print(json.dumps(dict(started=self.unit, active=self.unit_active(), status=f'python3 scripts/artmage_continuous_v2.py status --config {self.config_path.relative_to(REPO)}'), indent=1))

    def stop(self, now):
        self.set_stop('now')
        print('STOP=now written:', self.p('STOP'))
        if now:
            r = self.systemctl('stop', self.unit)
            print('systemctl --user stop', self.unit, '->', r.returncode, r.stderr.strip())
        else:
            print('graceful: the controller ends at the next window/episode boundary with a verified checkpoint (see status)')

    # ---- limits
    def limit_reason(self, state, at_start=False):
        lim, c = self.cfg['limits'], state['consumed']
        if not at_start and self.stop_flag() == 'now':
            return 'stop_requested'
        if state['accumulated_seconds'] >= lim['wall_seconds'] - self.cfg['evaluation']['final_eval_reserve_seconds']:
            return 'wall_limit'  # the rest of the wall budget is reserved for the final evaluation
        if c['env_decisions'] >= lim['env_decisions']:
            return 'env_decision_cap'
        if c['training_episodes'] >= lim['training_episodes']:
            return 'episode_cap'
        if shutil.disk_usage(self.root).free < self.cfg['resources']['min_free_gib'] * 2 ** 30:
            return 'disk_space'
        return None

    # ---- jobs
    def job_env(self):
        cfg = self.cfg
        tmp = self.p('tmp')
        tmp.mkdir(exist_ok=True)
        env = dict(JAX_PLATFORMS='cpu' if cfg['device'] == 'cpu' else '', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   XLA_FLAGS=cfg['resources'].get('xla_flags', ''), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MALLOC_ARENA_MAX='2',
                   PYTHONDONTWRITEBYTECODE='1', HOME=str(tmp), XDG_CACHE_HOME=str(tmp / 'cache'), TF_CPP_MIN_LOG_LEVEL='2',
                   JAX_COMPILATION_CACHE_DIR=str(tmp / 'jax-compilation-cache'), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='1')
        env.update(cfg['executor'].get('env', {}))
        return env

    def container_name(self, job_id):
        return f"{self.unit}-{job_id}"

    def job_command(self, argv, job_id):
        return self.docker_cmd(argv, job_id) if self.cfg['executor']['kind'] == 'docker' else self.sandbox(argv)

    def docker_cmd(self, argv, job_id):
        """docker run for one job: same visibility as the bwrap sandbox (repository read-only at its path and at the old
        compat path, run root writable, code/ and runtime/ read-only, card DB directory writable for the SQLite WAL index),
        plus the GPU devices and the conda libraries the native links to (read-only)."""
        cfg, ex = self.cfg, self.cfg['executor']
        compat = Path(cfg['compat_root'])
        rel = self.root.relative_to(REPO)
        area_rel = self.area.relative_to(REPO)
        locale = self.area / cfg['runtime']['dir'] / 'agent/assets/locale'
        res = cfg['resources']
        cmd = ['docker', 'run', '--rm', '--init', f'--name={self.container_name(job_id)}', '--label', f'artmage-unit={self.unit}',
               f"--memory={res['memory_max']}", f"--memory-swap={res['memory_max']}", f"--cpus={res['cpus']}",
               '--security-opt', 'seccomp=unconfined', '--user', f'{os.getuid()}:{os.getgid()}']
        for dev in ex.get('devices', []):
            cmd += ['--device', dev]
        for group in ex.get('groups', []):
            cmd += ['--group-add', str(group)]
        mounts = [(REPO, compat, 'ro'), (REPO, REPO, 'ro'), (self.root, self.root, 'rw'), (self.root, compat / rel, 'rw')]
        for sub in ('code', cfg['runtime']['dir']):
            mounts += [(self.area / sub, self.area / sub, 'ro'), (self.area / sub, compat / area_rel / sub, 'ro')]
        mounts += [(locale, locale, 'rw'), (self.p('tmp'), Path('/tmp'), 'rw')]
        mounts += [(Path(m), Path(m), 'ro') for m in ex.get('readonly_mounts', [])]
        for src, dst, mode in mounts:
            cmd += ['-v', f'{src}:{dst}:{mode}']
        for k, v in self.job_env().items():
            cmd += ['-e', f'{k}={v}']
        cmd += ['-w', str(self.root), ex['image'], 'nice', '-n', str(res['nice']), cfg['python'], '-B', '-u', str(BACKEND)] + argv
        return cmd

    def docker_cleanup(self, name=None):
        """Remove this unit's job containers (one by name, or every leftover one at run start)."""
        if self.cfg['executor']['kind'] != 'docker':
            return []
        names = [name] if name else subprocess.run(['docker', 'ps', '-aq', '--filter', f'label=artmage-unit={self.unit}'],
                                                   capture_output=True, text=True).stdout.split()
        for n in names:
            subprocess.run(['docker', 'rm', '-f', n], capture_output=True, text=True)
        return names

    def gpu_users(self):
        """PIDs using the GPU (KFD) right now; an empty list when the device is free or the run is on CPU."""
        if self.cfg['device'] == 'cpu':
            return []
        d = Path(self.cfg['executor'].get('kfd_proc', '/sys/class/kfd/kfd/proc'))
        return sorted(p.name for p in d.iterdir()) if d.exists() else []

    def wait_for_gpu(self, state, final=False):
        """Wait (phase waiting, counted as running time) while another process holds the GPU. Returns a stop reason or None.
        final: the final evaluation may use the reserved last part of the wall budget, so only the absolute limit applies."""
        poll = self.cfg['executor'].get('gpu_wait_poll_seconds', 60)
        while True:
            users = self.gpu_users()
            if not users:
                return None
            if final:
                reason = 'signal' if self.terminating else ('wall_limit' if state['accumulated_seconds'] >= self.cfg['limits']['wall_seconds'] else None)
            else:
                reason = 'signal' if self.terminating else self.limit_reason(state)
            if reason:
                return reason
            if state['phase'] != 'waiting':
                self.log('GPU in use by other processes; waiting', pids=users)
                state.setdefault('gpu_waits', []).append(dict(start_jst=now_jst(), pids=users))
            state['phase'] = 'waiting'
            self.save(state)
            time.sleep(poll)
            state['accumulated_seconds'] += poll
            state['gpu_waits'][-1]['seconds'] = state['gpu_waits'][-1].get('seconds', 0) + poll

    def sandbox(self, argv):
        cfg = self.cfg
        compat = Path(cfg['compat_root'])
        rel = self.root.relative_to(REPO)
        tmp = self.p('tmp')
        tmp.mkdir(exist_ok=True)
        home = Path.home()
        env = dict(JAX_PLATFORMS='cpu' if cfg['device'] == 'cpu' else '', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   XLA_FLAGS=cfg['resources'].get('xla_flags', ''), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MALLOC_ARENA_MAX='2',
                   PYTHONDONTWRITEBYTECODE='1', HOME=str(tmp), XDG_CACHE_HOME=str(tmp / 'cache'), TF_CPP_MIN_LOG_LEVEL='2',
                   PATH='/usr/bin:/bin',
                   # XLA persistent compilation cache: the same executable is reloaded instead of recompiled (~200 s per
                   # job on this CPU); it changes no result.
                   JAX_COMPILATION_CACHE_DIR=str(tmp / 'jax-compilation-cache'), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS='1')
        # Writable: the run root only, plus the private card DB directory (SQLite WAL index of the read-only cards.cdb).
        # Read-only even inside the root: the private code/ and runtime/ (native, scripts, sources).
        protect = []
        for sub in ('code', cfg['runtime']['dir']):
            for base in (self.area, compat / self.area.relative_to(REPO)):
                protect += ['--ro-bind', str(self.area / sub), str(base / sub)]
        locale = self.area / cfg['runtime']['dir'] / 'agent/assets/locale'
        return ([cfg['sandbox']['bwrap'], '--die-with-parent', '--ro-bind', '/', '/', '--dev-bind', '/dev', '/dev', '--proc', '/proc',
                 '--tmpfs', '/home', '--ro-bind', str(home), str(home), '--ro-bind', str(REPO), str(compat),
                 '--bind', str(self.root), str(self.root), '--bind', str(self.root), str(compat / rel)] + protect
                + ['--bind', str(locale), str(locale), '--bind', str(tmp), '/tmp',
                   '--chdir', str(self.root), '--', '/usr/bin/env', '-i'] + [f'{k}={v}' for k, v in env.items()]
                + [cfg['python'], '-B', '-u', str(BACKEND)] + argv)

    def run_job(self, state, kind, job):
        n = len(state['jobs']) + 1
        job_id = f'j{n:04d}'
        job_dir = self.p('jobs', f'{job_id}-{kind}')
        job_dir.mkdir(parents=True)
        job.update(id=job_id, kind=kind, root=str(self.root), config_snapshot=str(self.p('config.json')), started_jst=now_jst())
        write_json(job_dir / 'job.json', job)
        entry = dict(id=job_id, kind=kind, dir=str(job_dir.relative_to(self.root)), started_jst=job['started_jst'], label=job.get('label'))
        state['jobs'].append(entry)
        cmd = self.job_command([kind, str(job_dir)], job_id)
        log = (job_dir / 'job.log').open('a')
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(self.root))
        state['child_pid'] = proc.pid
        state['child_container'] = self.container_name(job_id) if self.cfg['executor']['kind'] == 'docker' else None
        state['phase'] = 'training' if kind == 'train' else 'evaluating'
        self.save(state)
        self.log(f'job start {job_id} {kind}', pid=proc.pid, label=job.get('label'))
        watchdog = self.cfg['resources']['watchdog_seconds']
        killed = None
        last_tick = time.time()
        while proc.poll() is None:
            time.sleep(5)
            t = time.time()
            state['accumulated_seconds'] += t - last_tick
            last_tick = t
            state['heartbeat_jst'] = now_jst()
            hb = job_dir / 'progress.json'
            age = t - (hb.stat().st_mtime if hb.exists() else t0)
            if self.terminating and killed is None:
                killed = 'signal'
                self.kill_child(proc, job_id)
            elif age > watchdog and killed is None:
                killed = 'watchdog'
                self.log(f'watchdog: no heartbeat for {age:.0f}s; stopping {job_id}')
                self.kill_child(proc, job_id)
            elif int(t) % 30 < 5:
                self.save(state)
        log.close()
        try:  # nothing of the job may outlive it (its process group, and its container)
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.docker_cleanup(self.container_name(job_id))
        state['accumulated_seconds'] += time.time() - last_tick
        state['child_pid'] = None
        state['child_container'] = None
        result = read_json(job_dir / 'result.json', {})
        entry.update(finished_jst=now_jst(), exit_code=proc.returncode, seconds=time.time() - t0, status=result.get('status'),
                     killed=killed, error=result.get('error'), error_kind=result.get('error_kind') or (killed and f'killed_{killed}') or
                     (None if result.get('status') in ('ok', 'incomplete') else 'crash'))
        self.log(f'job end {job_id} {kind}', exit=proc.returncode, status=entry['status'], error=entry['error'], killed=killed)
        return job_dir, result, entry

    def kill_child(self, proc, job_id=None):
        if self.cfg['executor']['kind'] == 'docker' and job_id:
            # the docker client does not forward a kill to the container: stop the container itself (TERM, then KILL)
            subprocess.run(['docker', 'kill', '--signal=TERM', self.container_name(job_id)], capture_output=True, text=True)
            for _ in range(60):
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            subprocess.run(['docker', 'kill', self.container_name(job_id)], capture_output=True, text=True)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(60):
            if proc.poll() is not None:
                return
            time.sleep(0.5)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    # ---- training segment
    def train(self, state, seeds):
        cfg, lim, c = self.cfg, self.cfg['limits'], state['consumed']
        remaining_dec = lim['env_decisions'] - c['env_decisions']
        remaining_ep = lim['training_episodes'] - c['training_episodes']
        wall_left = lim['wall_seconds'] - state['accumulated_seconds']
        reserve = cfg['evaluation']['final_eval_reserve_seconds']
        start = state['next_episode_index']
        job = dict(resume=state['latest'] and dict(id=state['latest']['id'], dir=str(self.root / state['latest']['dir'])),
                   episode_index_start=start, seeds=seeds['training'][start:start + remaining_ep],
                   first_learner_seat=cfg['training']['first_learner_seat'],
                   soft_decisions=min(cfg['segment']['env_decisions'], remaining_dec), hard_decisions=remaining_dec,
                   episode_cap=remaining_ep, window=cfg['training']['window_min_decisions'],
                   max_game_decisions=cfg['training']['max_game_decisions'], native_timeout=cfg['training']['native_timeout_seconds'],
                   deadline_unix=time.time() + max(0.0, wall_left - reserve), ppo_seed=seeds['ppo_seed'], rehearsal_seed=seeds['rehearsal_seed'],
                   consumed_env_decisions_before=c['env_decisions'], label='train')
        job_dir, result, entry = self.run_job(state, 'train', job)
        # consumption: exact from the result; otherwise the last heartbeat + one full game per started-but-unfinished episode
        starts = (job_dir / 'episode-starts.jsonl').read_text().splitlines() if (job_dir / 'episode-starts.jsonl').exists() else []
        seg = result.get('segment')
        if seg:
            used, learner, frozen = seg['env_decisions'], seg['counts'].get('learner', 0), seg['counts'].get('frozen', 0)
        else:
            prog = read_json(job_dir / 'progress.json', {})
            open_episode = bool(starts) and (prog.get('in_episode') is not None or not prog)
            used = prog.get('env_decisions', 0) + (cfg['training']['max_game_decisions'] if open_episode else 0)
            learner = prog.get('counts', {}).get('learner', 0)
            frozen = prog.get('counts', {}).get('frozen', 0)
            entry['accounting'] = 'conservative (no result): last heartbeat + max game decisions for the open episode'
        c['env_decisions'] += used
        c['learner_decisions'] += learner
        c['frozen_decisions'] += frozen
        c['training_episodes'] += len(starts)
        state['next_episode_index'] = start + len(starts)
        entry.update(env_decisions=used, episodes=len(starts))
        if result.get('status') == 'ok' and result.get('checkpoint') is None:
            state['zero_segments'] = state.get('zero_segments', 0) + 1
            entry['checkpoint'] = None
            if state['zero_segments'] >= 2 and not self.terminating and self.stop_flag() != 'now':
                state['error'] = 'two consecutive training jobs ended without a decision'
                return 'no_progress'
            return None
        if result.get('status') == 'ok':
            state['zero_segments'] = 0
            ck = result['checkpoint']
            ckdir = Path(ck['dir'])
            man = read_json(ckdir / 'manifest.json')
            files_ok = all(sha(ckdir / n) == d for n, d in man['files'].items()) and sha(ckdir / 'manifest.json') == ck['manifest_sha256']
            if not (files_ok and man['verification']['ok']):
                state['error'] = f'published checkpoint {ck["id"]} does not match its manifest'
                return 'technical'
            state['latest'] = dict(id=ck['id'], dir=str(ckdir.relative_to(self.root)), base_sha256=ck['base_sha256'], head_sha256=ck['head_sha256'],
                                   lineage=result['lineage'], created_jst=man['created_jst'], job=entry['id'])
            write_json(self.p('latest.json'), state['latest'])
            entry['checkpoint'] = ck['id']
            state['consecutive_errors'] = []
            self.prune(state)
            return None
        c['lost_env_decisions'] += used
        state['error'] = entry['error']
        return entry['error_kind'] or 'crash'

    # ---- evaluation
    def evaluate(self, state, seeds, label, model, model_id):
        per = 2 * self.cfg['evaluation']['battle_pairs'] + (len(RETAIN_CASES) if self.cfg['evaluation']['retention'] else 0)
        if state['consumed']['eval_games'] + per > self.cfg['limits']['eval_games']:
            state['evals'].append(dict(label=label, model=model_id, status='skipped_budget', time_jst=now_jst(),
                                       at_env_decisions=state['consumed']['env_decisions']))
            return 'eval_budget'
        wall_left = self.cfg['limits']['wall_seconds'] - state['accumulated_seconds']
        job = dict(model=model, model_id=model_id, label=label, eval_seeds=seeds['evaluation'], retention=self.cfg['evaluation']['retention'],
                   max_game_decisions=self.cfg['training']['max_game_decisions'], native_timeout=self.cfg['training']['native_timeout_seconds'],
                   deadline_unix=time.time() + max(0.0, wall_left))
        state['evaluating'] = model_id
        job_dir, result, entry = self.run_job(state, 'evaluate', job)
        state['evaluating'] = None
        started = sum(1 for line in self.p('eval-games.jsonl').read_text().splitlines() if f'"job": "{entry["id"]}"' in line) \
            if self.p('eval-games.jsonl').exists() else 0
        state['consumed']['eval_games'] += started
        b = result.get('battles') or {}
        row = dict(label=label, model=model_id, job=entry['id'], status=result.get('status'), time_jst=now_jst(), games_started=started,
                   at_env_decisions=state['consumed']['env_decisions'], verified_pairs=b.get('verified_pairs'), wins=b.get('wins'),
                   losses=b.get('losses'), draws=b.get('draws'), win_rate=b.get('win_rate'), score_rate=b.get('score_rate'),
                   win_rate_ci95_pairs=b.get('win_rate_ci95_pairs'), score_rate_bootstrap95_pairs=b.get('score_rate_bootstrap95_pairs'),
                   excluded_pairs=len(b.get('excluded_pairs', [])), raw=b.get('raw'),
                   retention_successes=(result.get('retention') or {}).get('successes'))
        if label == 'baseline':
            state['baseline'] = row
        if row['retention_successes'] is not None and state.get('baseline') and state['baseline'].get('retention_successes') is not None:
            base = set(state['baseline']['retention_successes'])
            row.update(retention_lost_vs_baseline=sorted(base - set(row['retention_successes'])),
                       retention_new_vs_baseline=sorted(set(row['retention_successes']) - base))
        state['evals'].append(row)
        if result.get('status') == 'ok':
            self.update_best(state, row, model, model_id)
            return None
        if result.get('status') == 'incomplete':
            return 'wall_limit'
        state['error'] = entry['error']
        return entry['error_kind'] or 'crash'

    def update_best(self, state, row, model, model_id):
        """Research best (development pool, pre-registered rule): higher score rate (W + 0.5 D)/N than the current best,
        with at least `min_verified_pairs` verified seed pairs. Never adopted; latest stays the training state."""
        rule = self.cfg['evaluation']
        if (row['verified_pairs'] or 0) < rule['min_verified_pairs']:
            row['best_update'] = 'not comparable (too few verified pairs)'
            return
        best = state.get('best')
        if best is None or row['score_rate'] > best['score_rate']:
            state['best'] = dict(model=model_id, model_files=model, score_rate=row['score_rate'], win_rate=row['win_rate'],
                                 verified_pairs=row['verified_pairs'], eval_job=row['job'], label=row['label'], time_jst=row['time_jst'],
                                 retention_successes=row['retention_successes'], retention_lost_vs_baseline=row.get('retention_lost_vs_baseline'),
                                 note='research best on a reused development pool; not a production model, not a retention pass')
            write_json(self.p('best.json'), state['best'])
            row['best_update'] = 'new best'
        else:
            row['best_update'] = 'kept'

    def prune(self, state):
        keep_n = self.cfg['checkpoints']['keep_latest']
        cks = sorted(d for d in self.p('checkpoints').iterdir() if d.is_dir() and not d.name.startswith('.'))
        protected = {state['latest']['id']} if state['latest'] else set()
        if state.get('best') and state['best']['model'] != 'start-model':
            protected.add(state['best']['model'])
        if state.get('evaluating'):
            protected.add(state['evaluating'])
        for d in cks[:-keep_n] if len(cks) > keep_n else []:
            if d.name in protected:
                continue
            shutil.rmtree(d)
            append(self.p('pruned.jsonl'), dict(time_jst=now_jst(), checkpoint=d.name, kept=sorted(protected), keep_latest=keep_n))

    # ---- main loop
    def run(self):
        self.terminating = False
        lock_fd = os.open(str(self.p('.lock')), os.O_RDWR | os.O_CREAT)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('another controller holds the lock for this root')
        if self.stop_flag() == 'now':
            raise SystemExit('STOP=now: not starting (use start/resume, which lift STOP explicitly)')
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGINT, self.on_signal)
        state = self.state()
        state.update(phase='preparing', status='running', controller_pid=os.getpid(), stop_reason=None, started_service_jst=now_jst(),
                     error=None, consecutive_errors=[], zero_segments=0)
        self.save(state)
        reason, kind = None, None
        try:
            problem = self.check_registration()
            if problem:
                reason, kind = problem, 'technical'
                state['error'] = problem
                return
            write_json(self.p('config.json'), self.cfg)
            stale = self.docker_cleanup()
            if stale:
                self.log('removed leftover job containers', containers=stale)
            seeds = read_json(self.p('seeds.json'))
            self.log('run start', consumed=state['consumed'], latest=(state['latest'] or {}).get('id'))
            while True:
                reason = 'signal' if self.terminating else self.limit_reason(state)
                if reason:
                    break
                reason = self.wait_for_gpu(state)
                if reason:
                    break
                if state.get('baseline') is None:
                    err = self.evaluate(state, seeds, 'baseline', self.cfg['models']['start'], 'start-model')
                    if err == 'eval_budget':
                        reason = err
                        break
                    if err:
                        kind = self.on_error(state, 'evaluate-baseline', err)
                        if kind:
                            reason = 'error'
                            break
                    if state.get('baseline') is not None and state['last_eval_env_decisions'] is None:
                        state['last_eval_env_decisions'] = state['consumed']['env_decisions']
                    self.save(state)
                    continue
                if state['latest'] and state['consumed']['env_decisions'] - state['last_eval_env_decisions'] >= self.cfg['evaluation']['every_env_decisions'] \
                        and state.get('last_evaluated') != state['latest']['id']:
                    err = self.evaluate(state, seeds, 'periodic', self.ck_model(state['latest']), state['latest']['id'])
                    if err == 'eval_budget':
                        reason = err
                        break
                    if err:
                        kind = self.on_error(state, 'evaluate', err)
                        if kind:
                            reason = 'error'
                            break
                    state['last_eval_env_decisions'] = state['consumed']['env_decisions']
                    state['last_evaluated'] = state['latest']['id']
                    self.save(state)
                    continue
                state['phase'] = 'training'
                err = self.train(state, seeds)
                self.save(state)
                if err:
                    kind = self.on_error(state, 'train', err)
                    if kind:
                        reason = 'error'
                        break
            # final evaluation at a budget end (not after STOP, a signal or an error)
            if reason in ('wall_limit', 'env_decision_cap', 'episode_cap') and state['latest'] and state.get('last_evaluated') != state['latest']['id'] \
                    and not self.terminating and self.wait_for_gpu(state, final=True) is None:
                err = self.evaluate(state, seeds, 'final', self.ck_model(state['latest']), state['latest']['id'])
                if err is None:
                    state['last_evaluated'] = state['latest']['id']
                elif err not in ('eval_budget', 'wall_limit'):
                    kind = self.on_error(state, 'evaluate-final', err, final=True)
        except Exception as exc:
            reason, kind = 'error', 'controller'
            state['error'] = f'controller: {type(exc).__name__}: {exc}'
            import traceback
            traceback.print_exc()
        finally:
            state['stop_reason'] = reason
            state['phase'] = 'error' if reason == 'error' or kind else 'stopped'
            state['status'] = state['phase']
            state['child_pid'] = None
            state['controller_pid'] = None
            state['stopped_jst'] = now_jst()
            self.save(state)
            self.set_stop('now')
            self.log('run end', reason=reason, phase=state['phase'], error=state.get('error'), consumed=state['consumed'],
                     latest=(state['latest'] or {}).get('id'), best=(state.get('best') or {}).get('model'))
            os.close(lock_fd)

    def ck_model(self, latest):
        d = self.root / latest['dir']
        return dict(base=str(d / 'base.flax_model'), base_sha256=latest['base_sha256'], head=str(d / 'chain-head.flax_model'),
                    head_sha256=latest['head_sha256'])

    def on_error(self, state, where, kind, final=False):
        """Returns the stopping kind, or None to retry. technical / unknown / controller: stop now. crash, watchdog and
        transient (resource) failures: retry from the last verified checkpoint, at most `max_retries` times in a row
        and never a third consecutive error of the same kind."""
        if self.terminating:  # the job was ended by our own stop signal: a normal stop, not an error
            state['error'] = None
            return None
        state['consecutive_errors'].append(dict(where=where, kind=kind, error=state.get('error'), time_jst=now_jst()))
        self.log(f'error in {where}', kind=kind, error=state.get('error'))
        if kind in ('technical', 'unknown', 'controller', 'no_progress') or final:
            return kind
        same = [e for e in state['consecutive_errors'] if e['kind'] == kind]
        if len(state['consecutive_errors']) > self.cfg['retry']['max_retries'] or len(same) >= self.cfg['retry']['max_consecutive_same_error']:
            return kind
        state['phase'] = 'waiting'
        self.save(state)
        time.sleep(self.cfg['retry']['wait_seconds'])
        state['accumulated_seconds'] += self.cfg['retry']['wait_seconds']
        return None

    def on_signal(self, signum, frame):
        self.terminating = True
        self.log(f'signal {signum}: stopping (children get SIGTERM; the last verified checkpoint stays latest)')

    # ---- status
    def write_status(self, state):
        lim, c = self.cfg['limits'], state['consumed']
        last = next((e for e in reversed(state.get('evals', [])) if e.get('status') == 'ok'), None)
        lines = [f'# Artmage autonomous run: {self.root.name}', '', f"- phase: **{state['phase']}** (updated {state.get('updated_jst')})",
                 f"- heartbeat: {state.get('heartbeat_jst')}", f"- stop reason: {state.get('stop_reason')}", f"- error: {state.get('error')}",
                 f"- service: `{self.unit}` / controller pid {state.get('controller_pid')} / child pid {state.get('child_pid')}",
                 f"- running time: {state['accumulated_seconds'] / 3600:.2f} h of {lim['wall_seconds'] / 3600:.1f} h",
                 f"- env decisions (this run, both sides): {c['env_decisions']:,} of {lim['env_decisions']:,} "
                 f"(learner {c['learner_decisions']:,}, fixed opponent {c['frozen_decisions']:,}, lost in failed jobs {c['lost_env_decisions']:,})",
                 f"- training episodes: {c['training_episodes']:,} of {lim['training_episodes']:,}",
                 f"- evaluation games: {c['eval_games']:,} of {lim['eval_games']:,}",
                 f"- latest: {(state.get('latest') or {}).get('id')} (updates {((state.get('latest') or {}).get('lineage') or {}).get('updates')})",
                 f"- research best: {(state.get('best') or {}).get('model')} score rate {(state.get('best') or {}).get('score_rate')}",
                 f"- baseline (start model): {json.dumps({k: (state.get('baseline') or {}).get(k) for k in ('wins', 'losses', 'draws', 'score_rate', 'retention_successes')})}"]
        if last:
            lines.append(f"- last evaluation: {last['label']} {last['model']} W{last['wins']}-L{last['losses']}-D{last['draws']} "
                         f"score {last['score_rate']} pairs {last['verified_pairs']} retention {len(last['retention_successes'] or [])}/13 "
                         f"lost {last.get('retention_lost_vs_baseline')} new {last.get('retention_new_vs_baseline')}")
        lines += ['', 'Logs: `logs/controller.log`, `jobs/<id>/job.log`; state: `state.json`.', '']
        tmp = self.p('STATUS.md.tmp')
        tmp.write_text('\n'.join(lines))
        tmp.replace(self.p('STATUS.md'))

    def status(self, as_json):
        state = self.state()
        if state is None:
            raise SystemExit('not registered')
        hb = None
        if state.get('heartbeat_jst'):
            hb = (datetime.now(JST) - datetime.fromisoformat(state['heartbeat_jst'])).total_seconds()
        lim, c = self.cfg['limits'], state['consumed']
        out = dict(root=str(self.root), phase=state['phase'], service=self.unit_active(), stop_flag=self.stop_flag(),
                   heartbeat_age_seconds=hb, stop_reason=state.get('stop_reason'), error=state.get('error'),
                   running_hours=round(state['accumulated_seconds'] / 3600, 3),
                   remaining=dict(hours=round((lim['wall_seconds'] - state['accumulated_seconds']) / 3600, 3),
                                  env_decisions=lim['env_decisions'] - c['env_decisions'],
                                  training_episodes=lim['training_episodes'] - c['training_episodes'],
                                  eval_games=lim['eval_games'] - c['eval_games']),
                   consumed=c, latest=state.get('latest'), best=state.get('best'), baseline=state.get('baseline'),
                   evals=state.get('evals', [])[-3:], jobs=state['jobs'][-3:], child_pid=state.get('child_pid'))
        if as_json:
            print(json.dumps(out, indent=1, ensure_ascii=False))
            return
        print(self.p('STATUS.md').read_text() if self.p('STATUS.md').exists() else '')
        print(f"service {self.unit}: {out['service']}   STOP: {out['stop_flag']}   heartbeat age: {hb and round(hb)} s")
        print('remaining:', json.dumps(out['remaining']))


RETAIN_CASES = [f'Artmage-g{i:02d}-p0' for i in range(6, 12)] + [f'F{i}-V' for i in range(7)]


def past_seeds():
    """Integer values under keys containing 'seed' in the git-tracked JSON / JSONL files of this repository."""
    files = subprocess.run(['git', '-C', str(REPO), 'ls-files', '*.json', '*.jsonl'], capture_output=True, text=True).stdout.split()
    found, sources = set(), []

    def walk(x, under_seed):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, under_seed or 'seed' in str(k).lower())
        elif isinstance(x, list):
            for v in x:
                walk(v, under_seed)
        elif under_seed and isinstance(x, int) and not isinstance(x, bool) and x > 0:
            found.add(x)
    for f in files:
        path = REPO / f
        if not path.is_file() or path.stat().st_size > 50 * 2 ** 20:
            continue
        before = len(found)
        try:
            text = path.read_text()
            rows = [json.loads(line) for line in text.splitlines() if line.strip()] if f.endswith('.jsonl') else [json.loads(text)]
        except (ValueError, UnicodeDecodeError):
            continue
        for r in rows:
            walk(r, False)
        if len(found) > before:
            sources.append(f)
    return found, dict(files_scanned=len(files), files_with_seeds=len(sources))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['register', 'start', 'status', 'stop', 'resume', 'run'])
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--now', action='store_true')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--acknowledge-error', action='store_true')
    args = ap.parse_args()
    r = Run(args.config)
    r.args = args
    if args.command == 'register':
        r.register()
    elif args.command in ('start', 'resume'):
        r.launch(args.command)
    elif args.command == 'status':
        r.status(args.json)
    elif args.command == 'stop':
        r.stop(args.now)
    elif args.command == 'run':
        r.run()


if __name__ == '__main__':
    main()
