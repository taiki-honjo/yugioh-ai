"""Provenance digests shared by elf_select.py (writes them into decisions), elf_replay.py and elf_check.py (refuses
demos whose decisions are not those of the current inputs). Pure python (numpy arrays are only read through .dtype /
.shape / .tobytes()).

v2: added after review experiments/auto-demo-review-20261215 §6.
v3: added after review experiments/auto-demo-review-20261215/v2 §2 and §5.
  - replay_env and replay_key: a replay row is reused, or read by the selection, only when the candidate's own steps,
    the deal, the expected boards and the replay code / engine are the same as when it was replayed.
  - decision_digest covers the whole decision row (every field but itself), so elf_check can recompute it.
  - arrays_sha: the digest of the training arrays written by record. It is kept in the index and in record.json, and
    elf_check recomputes it from observations.npz.
v4: inputs_digest also covers replay_env (review experiments/auto-demo-review-20261215/v3 §6).
"""
import hashlib, json, os, re
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')


def sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def inputs_digest(ver, d):
    """What the decisions of folder d (= ver, or ver/ht-<kind>) depend on; a disruption folder also on the undisrupted
    decisions and (v3) on its replayed precedents. Paths relative to ver. v4 (review v3 §6): also the replay version
    (replay_env), so decisions and demos of an older replay code / engine are stale for elf_check."""
    ver, d = Path(ver), Path(d)
    files = [ver / 'hands.json', ver / 'rules.json'] + [d / f for f in ('probe.jsonl', 'ai-classified.jsonl', 'replay.jsonl', 'answers.json', 'fixtures.json')]
    if d != ver:
        files += [ver / 'decisions.jsonl', d / 'precedents.json']
    return sha(dict({str(p.relative_to(ver)): file_sha(p) for p in files}, replay_env=replay_env()['digest']))


def decision_digest(d, kind):
    """v3: the whole decision row (every field except decision_digest itself) and the disruption kind."""
    return sha(dict(kind=kind, row={k: v for k, v in d.items() if k != 'decision_digest'}))


_ENV = {}


def replay_env():
    """The version of the replay: the code it runs (this folder's elf_replay.py / elf_ai.py: MAKE, make_fixture, NM;
    elf_train.py: ClampedEnv, passive, ident) and the engine pins of code/docker.sh (native .so path + sha, cards.cdb sha).
    The same on the host (elf_select) and in the container (elf_replay)."""
    if not _ENV:
        dock = (CODE / 'docker.sh').read_text()
        pins = {k: (re.search(rf'{k}=(\S+)', dock) or [None, None])[1] for k in ('ARTMAGE_NATIVE_SHA256', 'ARTMAGE_CARDS_CDB_SHA256', 'FIXED_SO')}
        _ENV.update(code={n: file_sha(CODE / n) for n in ('elf_replay.py', 'elf_ai.py')},
                    elf_train=file_sha(REPO / 'experiments/elfnotes-rl-20261114/code/elf_train.py'), pins=pins)
        if os.environ.get('ELF_DECKS_DIR'):
            _ENV['elf_deck_sha'] = file_sha(Path(os.environ['ELF_DECKS_DIR']) / 'ElfnotesKewlTune.ydk')
        _ENV['digest'] = sha({k: v for k, v in _ENV.items() if k != 'digest'})
    return _ENV


def replay_key(row, codes, seed, fixture=None):
    """One candidate's replay identity: its seat-0 steps, the opponent's steps (disruption), the hand and seed of the
    deal (+ the disruption fixture), the boards the replay must reproduce, and replay_env."""
    return sha(dict(trace=row['trace'], opp_trace=row.get('opp_trace') or [], codes=list(codes), seed=seed, fixture=fixture,
                    want=dict(turn1=row.get('turn1'), turn2=row.get('turn2')), env=replay_env()['digest']))


def arrays_sha(arrays):
    """Digest of the arrays of one observations.npz (name, dtype, shape, bytes; sorted by name)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = arrays[k]
        h.update(k.encode()); h.update(a.dtype.str.encode()); h.update(repr(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()
