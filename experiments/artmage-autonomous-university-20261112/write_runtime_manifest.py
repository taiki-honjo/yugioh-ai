"""Write runtime-manifest.json: sources, patch, native variants and toolchain of this run's private runtime (no engine)."""
import hashlib
import json
import subprocess
from pathlib import Path

A = Path(__file__).resolve().parent
R = A.parent.parent
B = Path.home() / '.local/opt/ygo-ai-univ'
SO = 'ygopro_ygoenv.cpython-310-x86_64-linux-gnu.so'
ELF = R / 'experiments/elfnotes-20261106/runtime'
OA = R / 'evaluation/opponent-article-basics-20261108/runtime'
rt = A / 'runtime'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree(d):
    h, n = hashlib.sha256(), 0
    for p in sorted(Path(d).rglob('*')):
        if p.is_file() and not p.is_symlink():
            h.update(str(p.relative_to(d)).encode())
            h.update(sha(p).encode())
            n += 1
    return dict(files=n, sha256=h.hexdigest())


src = {}
for d in ['core', 'fmt', 'sqlitecpp', 'unordered-dense', 'card-scripts']:
    a, b = tree(ELF / d), tree(rt / d)
    src[d] = dict(copied_from=str((ELF / d).relative_to(R)), original=a, private=b, identical=a == b)
conda = {p['name']: p['version'] for p in json.loads((B / 'env310-conda-list.json').read_text())['packages']}
pip = (B / 'requirements-univ-freeze.txt').read_text().split()
m = dict(
    created_jst=subprocess.run(['date', '-Iseconds'], capture_output=True, text=True).stdout.strip(),
    purpose='Private Artmage runtime of the autonomous university run; the shared runtime is untouched.',
    sources=src,
    agent=dict(copied_from=str((OA / 'agent').relative_to(R)), note='copied without the old native; scripts/script -> ../../card-scripts (relative)'),
    effect_checks_h=dict(original=sha(ELF / 'effect_checks.h'), private=sha(rt / 'effect_checks.h')),
    cards_cdb=dict(ja_original=sha(OA / 'agent/assets/locale/ja/cards.cdb'), ja_private=sha(rt / 'agent/assets/locale/ja/cards.cdb'),
                   note='WAL mode; the sandbox keeps only this locale directory writable (SQLite -shm/-wal index)'),
    concurrentqueue=dict(source='https://github.com/cameron314/concurrentqueue/archive/refs/tags/v1.0.3.tar.gz',
                         tarball_sha256='eb37336bf9ae59aca7b954db3350d9b30d1cab24b96c7676f36040aa76e915e8',
                         headers={p.name: sha(p) for p in sorted((rt / 'include/concurrentqueue/moodycamel').iterdir())},
                         why='the home build used /usr/include/concurrentqueue (Ubuntu libconcurrentqueue-dev); not installed here'),
    ygopro=dict(original_h=sha(OA / 'agent/ygoenv/ygoenv/ygopro/ygopro.h'), private_h=sha(rt / 'agent/ygoenv/ygoenv/ygopro/ygopro.h'),
                original_cpp=sha(OA / 'agent/ygoenv/ygoenv/ygopro/ygopro.cpp'), private_cpp=sha(rt / 'agent/ygoenv/ygoenv/ygopro/ygopro.cpp'),
                patches={p.name: sha(p) for p in sorted((A / 'runtime-patches').iterdir())},
                changes=['natural draw (MSG_WIN winner PLAYER_NONE = 2, or any non-0/1 winner): reward 0 for every seat (was -1 for the last actor)',
                         'MSG_WIN never indexes players_[] with PLAYER_NONE (verbose notify only for 0/1)',
                         'info:raw_winner / info:raw_win_reason = the raw MSG_WIN values of a natural end, -1 when there is none (live, step '
                         'budget, native timeout dummy state); written before the terminal early return',
                         'observation arrays, vocabulary and dimensions unchanged',
                         'test hooks (test_request_win, test_delay_next_step) only under -DARTMAGE_TEST_HOOKS; the production build is '
                         'byte-identical with and without the hook source']),
    cmake=dict(private=sha(rt / 'CMakeLists.txt'), note='self-contained: builds ocgcore / SQLiteCpp / fmt from the copies'),
    natives={
        'production': dict(path=str((rt / 'agent/ygoenv/ygoenv/ygopro' / SO).relative_to(R)), sha256=sha(rt / 'agent/ygoenv/ygoenv/ygopro' / SO),
                           used_by='the run'),
        'testhooks': dict(sha256=sha(A / 'reference/natives/testhooks' / SO), used_by='end-path preflight only'),
        'unpatched_rebuild': dict(sha256=sha(A / 'reference/natives/unpatched' / SO), used_by='equivalence preflight only'),
        'old_home': dict(path=str((OA / 'agent/ygoenv/ygoenv/ygopro' / SO).relative_to(R)), sha256=sha(OA / 'agent/ygoenv/ygoenv/ygopro' / SO),
                         used_by='equivalence preflight only (glog 0.5 + liblua5.4.so.0 shims)')},
    toolchain=dict(builder='build_runtime.sh', env=str(B / 'env310'), compiler='conda-forge gcc/g++ ' + conda.get('gxx_linux-64', '?'),
                   why_gcc11='GCC 13 rejects an ambiguous brace initialisation in ygoenv/core/spec.h; the home build used Ubuntu 22.04 GCC 11',
                   conda={k: conda[k] for k in ['python', 'cmake', 'ninja', 'pybind11', 'lua', 'glog', 'gflags', 'sqlite', 'libunwind'] if k in conda},
                   pip=pip),
)
(A / 'runtime-manifest.json').write_text(json.dumps(m, indent=1, ensure_ascii=False) + '\n')
print(json.dumps({k: v['identical'] for k, v in src.items()}), m['effect_checks_h']['original'] == m['effect_checks_h']['private'],
      m['cards_cdb']['ja_original'] == m['cards_cdb']['ja_private'])
print(json.dumps({k: v['sha256'][:16] for k, v in m['natives'].items()}))
