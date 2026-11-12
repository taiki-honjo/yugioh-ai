#!/usr/bin/env python3
"""Recorded, user-requested change of a registered run's budgets (never automatic; only while the run is stopped).

  python3 scripts/artmage_amend.py --reason TEXT [--config C] [--dry-run]

Edit the budgets in the config file first, then run this. Only `limits.*` may differ from the run's registered
configuration (config.json snapshot of its last start); anything else is refused. If limits.training_episodes grows,
the training seed list is extended with the registered generator: the existing list must stay an exact prefix and the
evaluation / PPO / rehearsal seeds must not change (the extension continues the registered walk from seeds.json
walked.training, with the exclusion set as it was at registration, checked against its recorded hash). Writes amendment-N.json (old and new config hashes, the diff, the
reason, the consumption at that moment), keeps the original registration as registration.v0.json, and updates
registration.json so that resume accepts the amended config. The run then continues from its latest verified
checkpoint with its counters, seeds position and accumulated running time.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / 'config/artmage-continuous-gpu.json'
ALLOWED = {'limits'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controller():
    spec = importlib.util.spec_from_file_location('artmage_continuous_v2_for_amend', HERE / 'artmage_continuous_v2.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def diff(old, new, prefix=''):
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += diff(a, b, prefix + k + '.')
        elif a != b:
            out.append(dict(key=prefix + k, old=a, new=b))
    return out


def registration_exclusion(CT, root, old_seeds):
    """Past seeds exactly as excluded at registration: git-tracked JSON/JSONL of the commit before this run's seeds.json
    was first committed (or the currently tracked files if it was never committed), hash-checked."""
    rel = str((root / 'seeds.json').relative_to(CT.REPO))
    added = subprocess.run(['git', '-C', str(CT.REPO), 'log', '--diff-filter=A', '--format=%H', '--', rel], capture_output=True, text=True).stdout.split()
    if added:
        base = added[-1] + '^'
        files = subprocess.run(['git', '-C', str(CT.REPO), 'ls-tree', '-r', '--name-only', base], capture_output=True, text=True).stdout.split()
        files = [f for f in files if f.endswith('.json') or f.endswith('.jsonl')]
        if subprocess.run(['git', '-C', str(CT.REPO), 'diff', '--quiet', base, '--'] + files).returncode != 0:
            raise SystemExit('records tracked at registration changed since; cannot rebuild the exclusion set')
    else:
        files = subprocess.run(['git', '-C', str(CT.REPO), 'ls-files', '*.json', '*.jsonl'], capture_output=True, text=True).stdout.split()
    found = set()

    def walk(x, under):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, under or 'seed' in str(k).lower())
        elif isinstance(x, list):
            for v in x:
                walk(v, under)
        elif under and isinstance(x, int) and not isinstance(x, bool) and x > 0:
            found.add(x)
    for f in files:
        path = CT.REPO / f
        if not path.is_file() or path.stat().st_size > 50 * 2 ** 20:
            continue
        try:
            text = path.read_text()
            rows = [json.loads(line) for line in text.splitlines() if line.strip()] if f.endswith('.jsonl') else [json.loads(text)]
        except (ValueError, UnicodeDecodeError):
            continue
        for row in rows:
            walk(row, False)
    if hashlib.sha256(json.dumps(sorted(found)).encode()).hexdigest() != old_seeds['exclusion']['sha256']:
        raise SystemExit('rebuilt exclusion set differs from the registered one')
    return found


def extend_training(old_seeds, n, past):
    """Continue the registered training walk until the list has n seeds (the existing list is kept as the prefix)."""
    master = int(old_seeds['master'])
    seen = set(past) | set(old_seeds['evaluation']) | set(old_seeds['training'])
    out, i = list(old_seeds['training']), int(old_seeds['walked']['training'])
    while len(out) < n:
        d = hashlib.sha256(f'artmage-autonomous/{master}/training/{i}'.encode()).digest()
        seed = 1 + int.from_bytes(d[:8], 'big') % (2 ** 31 - 2)
        i += 1
        if seed in seen:
            continue
        seen.add(seed)
        out.append(seed)
    return dict(old_seeds, training=out, walked=dict(old_seeds['walked'], training=i))


def plan(old_cfg, new_cfg, old_seeds, new_seeds):
    """Pure check of an amendment. Returns (changes, problems)."""
    changes = diff(old_cfg, new_cfg)
    problems = [c['key'] for c in changes if c['key'].split('.')[0] not in ALLOWED and c['key'] != 'note']
    for k in ('evaluation', 'ppo_seed', 'rehearsal_seed', 'master', 'rule'):
        if old_seeds.get(k) != new_seeds.get(k):
            problems.append(f'seeds.{k} would change')
    n = len(old_seeds['training'])
    if new_seeds['training'][:n] != old_seeds['training'][:min(n, len(new_seeds['training']))]:
        problems.append('existing training seeds are not a prefix of the new list')
    if len(new_seeds['training']) < n:
        problems.append('training seed list would shrink')
    return changes, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(DEFAULT))
    ap.add_argument('--reason', required=True)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    CT = controller()
    r = CT.Run(args.config)
    state = r.state()
    if state is None:
        raise SystemExit('not registered')
    if state['phase'] not in ('stopped', 'registered', 'error') or r.unit_active() in ('active', 'activating', 'deactivating'):
        raise SystemExit(f"the run is {state['phase']} / service {r.unit_active()}: stop it first (python3 scripts/artmage.py stop)")
    fd = os.open(str(r.p('.lock')), os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('the controller lock is held: the run is still active')
    reg = json.loads(r.p('registration.json').read_text())
    if not r.p('config.json').exists():
        raise SystemExit('no config snapshot of the run (config.json)')
    old_cfg = json.loads(r.p('config.json').read_text())
    new_cfg = json.loads(Path(args.config).read_text())
    old_seeds = json.loads(r.p('seeds.json').read_text())
    n_new = int(new_cfg['limits']['training_episodes'])
    new_seeds = old_seeds if n_new <= len(old_seeds['training']) else extend_training(old_seeds, n_new, registration_exclusion(CT, r.root, old_seeds))
    changes, problems = plan(old_cfg, new_cfg, old_seeds, new_seeds)
    print(json.dumps(dict(changes=changes, problems=problems, training_seeds=[len(old_seeds['training']), len(new_seeds['training'])]),
                     indent=1, ensure_ascii=False))
    if problems:
        raise SystemExit('refused: only limits.* may change and the existing seeds must stay')
    if not changes:
        raise SystemExit('nothing to amend')
    if args.dry_run:
        return
    n = len(sorted(r.root.glob('amendment-*.json'))) + 1
    if not r.p('registration.v0.json').exists():
        shutil.copy2(r.p('registration.json'), r.p('registration.v0.json'))
    if len(new_seeds['training']) != len(old_seeds['training']):
        shutil.copy2(r.p('seeds.json'), r.p(f'seeds.before-amendment-{n}.json'))
        CT.write_json(r.p('seeds.json'), new_seeds)
    amendment = dict(n=n, time_jst=CT.now_jst(), reason=args.reason, requested_by='user', changes=changes,
                     config=str(r.config_path.relative_to(CT.REPO)), old_config_sha256=reg['config_sha256'], new_config_sha256=sha(r.config_path),
                     old_seeds_sha256=reg['seeds_sha256'], new_seeds_sha256=sha(r.p('seeds.json')),
                     state_at_amendment={k: state.get(k) for k in ('phase', 'stop_reason', 'accumulated_seconds', 'consumed', 'next_episode_index')},
                     latest=(state.get('latest') or {}).get('id'),
                     continues='from the latest verified checkpoint with the same counters, seed position and accumulated running time')
    CT.write_json(r.p(f'amendment-{n}.json'), amendment)
    reg.update(config_sha256=amendment['new_config_sha256'], seeds_sha256=amendment['new_seeds_sha256'], limits=new_cfg['limits'])
    reg.setdefault('amendments', []).append(dict(n=n, file=f'amendment-{n}.json', sha256=sha(r.p(f'amendment-{n}.json')), time_jst=amendment['time_jst']))
    CT.write_json(r.p('registration.json'), reg)
    problem = r.check_registration()
    if problem:
        raise SystemExit(f'amendment written but the registration check fails: {problem}')
    print(f'amendment-{n}.json written; registration updated. Resume with: python3 scripts/artmage.py resume')


if __name__ == '__main__':
    main()
