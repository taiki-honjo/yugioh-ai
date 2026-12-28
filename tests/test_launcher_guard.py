"""独自ランチャーが共通リソースガードを通ることのテスト（docs/guard-and-verify-design-2026-12-25.md の 1.2・3.1）。

  python3 -B -m unittest tests.test_launcher_guard
実際の docker・cgroup・予約には触らない（偽の docker・meminfo は tests/test_resource_guard.py と同じ）。
TestScan は scripts/・experiments/・duel_arena/ の全 .sh を調べる。experiments/ の新しいランチャーは差分で気づきにくいので、ここで止める。
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tests import test_resource_guard as RG  # noqa: E402

GUARD = REPO / 'scripts/docker/resource_guard.py'
IMPROVE = 'experiments/training-improvement-20261222/cf'
CF = REPO / IMPROVE
FROZEN = CF / 't1/v_guard0'  # ガードを接続する前の控え

# ---- ランチャー: (接続前の控え, コンテナ名の頭) --------------------------------------------------------------------------
CF_LAUNCHERS = {f'{IMPROVE}/run_cf.sh': (FROZEN / 'launchers/run_cf.sh', 'cf-'),
                f'{IMPROVE}/run_p0.sh': (FROZEN / 'launchers/run_p0.sh', 'cf-'),
                f'{IMPROVE}/t1/run_t1.sh': (FROZEN / 'run_t1.sh', 'cft1-'),
                f'{IMPROVE}/t2/run_t2.sh': (CF / 't2/v_guard0/run_t2.sh', 'cft2-')}
PROBE_LAUNCHERS = {'experiments/curtain-yummy-openings-20261222/phases/run.sh': (FROZEN / 'launchers/curtain-phases-run.sh', ''),
                   'experiments/curtain-yummy-openings-20261222/train_map40/gen/run_gen.sh': (FROZEN / 'launchers/curtain-map40-run_gen.sh', ''),
                   'experiments/yummy-map40b-20261223/phases/run.sh': (FROZEN / 'launchers/map40b-phases-run.sh', ''),
                   'experiments/yummy-map40b-20261223/train_map40b/gen/run_gen.sh': (FROZEN / 'launchers/map40b-run_gen.sh', '')}
LAUNCHERS = {**CF_LAUNCHERS, **PROBE_LAUNCHERS}
COMMON = ('scripts/docker/train_container.sh', 'scripts/docker/probe_container.sh')  # 共通入口。クリーンな worktree にもある
# experiments/ の独自ランチャーは未追跡。linked worktree（.git がファイル）で 1 本もないときだけ飛ばす（メインツリーでの欠損は失敗させる）
IS_LINKED_WORKTREE = (REPO / '.git').is_file()
HAVE = any((REPO / f).exists() for f in LAUNCHERS)
needs_experiments = unittest.skipUnless(HAVE or not IS_LINKED_WORKTREE, '未追跡の experiments/ の独自ランチャーがない（linked worktree）')

# ---- 走査の除外（1 ファイルずつ、理由付き）。新しいランチャーはここに足さず、ガードを通す ---------------------------------------
OLD = '2026-12-16 以前の凍結ランチャー。当時の環境の再現用'
BEFORE = '2026-12-16 のリファクタリング前の全文の控え。実行しない'
GUARD0 = 'ガード接続前の控え（2026-12-25）。実行しない'
EXCLUDED = {
    'duel_arena/run_arena.sh': 'アリーナ本体。常駐として扱い、起動手順は AGENTS.md で別に決まっている',
    f'{IMPROVE}/v_k64/run_cf.sh': '凍結版（README.txt: ここからは実行しない）',
    f'{IMPROVE}/t1/v_guard0/run_t1.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/run_cf.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/run_p0.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/curtain-phases-run.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/curtain-map40-run_gen.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/map40b-phases-run.sh': GUARD0,
    f'{IMPROVE}/t1/v_guard0/launchers/map40b-run_gen.sh': GUARD0,
    f'{IMPROVE}/t2/v_guard0/run_t2.sh': GUARD0,
    'scripts/docker/before-refactor-20261216/artmage-ai-20261128/code/docker-sb.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/auto-demo-20261215/code/arena_docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/auto-demo-20261215/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/elfnotes-rl-20261114/code/arena_docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/elfnotes-unified-sft-20261216/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/four-deck-rl-20261129/code/docker-sb.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/sacred-beasts-ai-20261212/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/training-ab-20261214/code/arena_docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/training-ab-20261214/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/training-review-fixes-20261215/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/training-speedup-20261213/code/docker.sh': BEFORE,
    'scripts/docker/before-refactor-20261216/visibility-audit-20261214/code/docker.sh': BEFORE,
    'experiments/announce-race-native-20261211/run_in_arena_container.sh': OLD,
    'experiments/artmage-ai-20261128/code/arena_docker.sh': OLD,
    'experiments/artmage-ai-20261128/code/docker-alldecks.sh': OLD,
    'experiments/artmage-ai-20261128/code/docker-mixia.sh': OLD,
    'experiments/artmage-ai-20261128/code/docker.sh': OLD,
    'experiments/artmage-autonomous-university-20261112/dev/container_probe.sh': OLD,
    'experiments/artmage-autonomous-university-gpu-20261112/dev/ctr.sh': OLD,
    'experiments/artmage-rl-20261115/code/docker.sh': OLD,
    'experiments/artmage-speed-bench-20261113/code/docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v1/arena_docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v1/docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v2/arena_docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v2/docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v3/arena_docker.sh': OLD,
    'experiments/auto-demo-20261215/code-v3/docker.sh': OLD,
    'experiments/auto-demo-20261215/snapshots/before-no-playlist-c-20261215/arena_docker.sh': OLD,
    'experiments/auto-demo-20261215/snapshots/before-no-playlist-c-20261215/docker.sh': OLD,
    'experiments/card-ai-methods-20261206/run.sh': OLD,
    'experiments/card-expansion-20261119/code/docker.sh': OLD,
    'experiments/card-expansion-20261119/code/docker_phase1.sh': OLD,
    'experiments/card-expansion-20261119/tmp/quem-check/docker-quem.sh': OLD,
    'experiments/clown-ai-20261113/code/docker-run.sh': OLD,
    'experiments/clown-ai-20261113/code/docker.sh': OLD,
    'experiments/clown-rl-20261115/code/docker.sh': OLD,
    'experiments/dracotail-ai-20261115/code/docker.sh': OLD,
    'experiments/dracotail-ai-20261128/code/docker-alldecks.sh': OLD,
    'experiments/dracotail-ai-20261128/code/docker-mixia.sh': OLD,
    'experiments/dracotail-ai-20261128/code/docker-newartmage.sh': OLD,
    'experiments/dracotail-ai-20261128/code/docker.sh': OLD,
    'experiments/elfnotes-rl-20261114/code/docker.sh': OLD,
    'experiments/four-deck-rl-20261129/code/docker-alldecks.sh': OLD,
    'experiments/four-deck-rl-20261129/code/docker-mixia.sh': OLD,
    'experiments/four-deck-rl-20261129/code/docker.sh': OLD,
    'experiments/lddm-ai-20261205/code/arena_docker.sh': OLD,
    'experiments/lddm-ai-20261205/code/docker.sh': OLD,
    'experiments/newdecks-rl-20261116/code/docker.sh': OLD,
    'experiments/skystriker-ai-20261115/code/docker.sh': OLD,
    'experiments/skystriker-ai-20261208/code/docker.sh': OLD,
    'experiments/skystriker-rules-20261207/code/arena_docker.sh': OLD,
    'experiments/skystriker-rules-20261207/code/docker.sh': OLD,
}
# docker run / create（グローバル引数・container 付き、変数経由の "$DOCKER" run も）。docker.sh や arena_docker の引数は当たらない
STARTS = re.compile(r'(?:(?<![\w./-])(?:/usr/bin/)?docker|\$\{?DOCKER\w*\}?)"?\s+(?:-\S+(?:\s+(?!run\b|create\b|container\b)[^\s;|&]+)?\s+)*(?:container\s+)?(?:run|create)\b')
# 共通入口の DRYRUN 出力を加工して自分で起動する形。入口を呼んでいてもガードは通らない
DRYRUNS = re.compile(r'\bDRYRUN=["\']?[^\s"\';)]')
CHECKS = re.compile(r'(?:^|[;&|]\s*)(?:python3?\s+(?:-\S+\s+)*)?["\']?(?:[^\s"\']*/)?(?:resource_guard\.py|\$\{?GUARD\}?)["\']?\s+check\b', re.M)


def code_of(text):
    """行の継続をつなぎ、コメントだけの行を除く。"""
    return '\n'.join(x for x in text.replace('\\\n', ' ').splitlines() if not x.lstrip().startswith('#'))


def unguarded(text):
    code = code_of(text)
    if not (STARTS.search(code) or DRYRUNS.search(code)):
        return False
    return not ('resource_guard.py' in code and CHECKS.search(code))


def scan(root, tops=('scripts', 'experiments', 'duel_arena')):
    """ガードを通らずにコンテナを起動する .sh の一覧（root からの相対パス）。"""
    out = []
    for top in tops:
        for d, _, files in os.walk(root / top):
            for f in files:
                path = Path(d) / f
                if f.endswith('.sh') and path.is_file() and unguarded(path.read_text(errors='replace')):
                    out.append(path.relative_to(root).as_posix())
    return sorted(out)


class TestScan(unittest.TestCase):
    def test_every_launcher_goes_through_the_guard(self):
        new = [f for f in scan(REPO) if f not in EXCLUDED]
        self.assertEqual(new, [], 'ガードなしでコンテナを起動する。scripts/docker/ の共通入口を使うか、exec の直前に resource_guard.py check を足す')

    def test_exclusions_are_needed_and_have_a_reason(self):
        for f, why in EXCLUDED.items():
            self.assertTrue(why.strip(), f)
            if (REPO / f).exists():  # 接続したら除外から外す
                self.assertTrue(unguarded((REPO / f).read_text()), f'{f} は除外しなくてよい')
        self.assertFalse(set(LAUNCHERS) & set(EXCLUDED))

    def test_a_new_unguarded_launcher_is_found(self):
        entry = 'scripts/docker/train_container.sh'
        check = 'python3 -I "$R/scripts/docker/resource_guard.py" check --name x\n'
        bad = {'a.sh': 'exec docker run --rm x\n', 'b.sh': f'mapfile -t A < <(DRYRUN=1 {entry} "$@")\nexec "${{A[@]}}"\n',
               'c.sh': 'docker \\\n  run x\n', 'd.sh': f'# resource_guard.py check\nexec docker run x\n# {entry}\n',
               'e.sh': 'sudo docker container run x\n', 'f.sh': 'cmd=(docker create x)\n', 'g.sh': '"$DOCKER" run x\n',
               'h.sh': 'python3 resource_guard.py release --name x\ndocker run x\n'}
        good = {'p.sh': f'WORK=x exec {entry} "$@"\n', 'q.sh': check + 'exec docker run x\n', 'r.sh': '# docker run x\ndocker ps\nbash docker.sh run\n',
                's.sh': 'if [ -n "${DRYRUN:-}" ]; then exit; fi\n'}
        with tempfile.TemporaryDirectory() as t:
            for i, (f, text) in enumerate({**bad, **good}.items()):
                d = Path(t) / ('scripts', 'experiments/x/code', 'duel_arena')[i % 3]
                d.mkdir(parents=True, exist_ok=True)
                (d / f).write_text(text)
            self.assertEqual(sorted(Path(f).name for f in scan(Path(t))), sorted(bad))


class LauncherCase(RG.GuardCase):
    """run のたびに引数を runs.jsonl に足す偽の docker。"""
    RUN = "if sys.argv[1] == 'run':\n    open(d + '/runs.jsonl', 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"

    def setUp(self):
        super().setUp()
        self.hook(self.RUN)

    def runs(self):
        f = self.d / 'runs.jsonl'
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def requests(self):
        """ガードに出た要求（許可・拒否とも）。"""
        return [(r['event'], r['request']['name']) for r in self.log()] if (self.d / 'log/memory.jsonl').exists() else []

    def clear(self):
        for f in ('runs.jsonl', 'log/memory.jsonl'):
            (self.d / f).unlink(missing_ok=True)

    def launch(self, f, *args, **env):
        return self.run_(['bash', str(REPO / f), 'x.py', *args], **env)

    def work(self):
        """共通入口の WORK。リポジトリの中でなければならない。"""
        d = Path(tempfile.mkdtemp(prefix='.guard-test-', dir=REPO / 'tests'))
        self.addCleanup(shutil.rmtree, d)
        return str(d)


class TestCommonLaunchers(LauncherCase):
    """共通入口がガードを通り、拒否されたら起動しない。未追跡のファイルは使わない。"""

    def test_allowed_and_refused(self):
        work = self.work()
        for f in COMMON:
            with self.subTest(f):
                self.clear()
                self.host(32000, 26000)
                r = self.launch(f, 'a b', NAME='t', WORK=work, CPUS='2', MEM='3G')
                self.assertEqual((r.returncode, self.requests()), (0, [('allowed', 'elf-t')]), r.stderr)
                self.assertEqual(self.runs()[0][-3:], ['python3', 'x.py', 'a b'] if 'probe' in f else ['-u', 'x.py', 'a b'])
                self.clear()
                self.host(32000, 5000)  # 起動後に 4096 MiB 残らない
                r = self.launch(f, NAME='t', WORK=work, CPUS='2', MEM='3G')
                self.assertEqual((r.returncode, r.stdout, self.runs(), self.requests()), (75, '', [], [('refused', 'elf-t')]), r.stderr)
                self.assertIn('起動を拒否', r.stderr)
                self.host(32000, 18000)  # 空きはあるが、GPU 学習と並行する合計を超える
                self.containers(dict(name='train', mem=14000, used=10000, gpu=True), dict(name='side', mem=3000, cpus=3))
                r = self.launch(f, NAME='t', WORK=work, CPUS='2', MEM='3G')
                self.assertEqual((r.returncode, self.runs()), (75, []), r.stderr)
                self.assertIn('並行する CPU ジョブ', r.stderr)
                self.containers()
                self.assertFalse(self.reservations())


@needs_experiments
class TestLaunchers(LauncherCase):
    def test_the_same_docker_arguments_as_before(self):
        """控えを元の場所にあるものとして動かし（bash -c の $0）、引数と回数を比べる。"""
        for f, (old, prefix) in LAUNCHERS.items():
            for env in ({}, dict(CPUS='1', MEM='1500M'), dict(CPUS='2', MEM='1700M', ENGINE='arena', ENGINE_DECKS=str(REPO / 'assets/deck'))):
                with self.subTest(f, env=env):
                    self.clear()
                    text = old.read_text().replace('${BASH_SOURCE[0]}', '$0')
                    r = self.run_(['bash', '-c', text, str(REPO / f), 'x.py', '--adapter', 'map40b', 'a b'], NAME='t', **env)
                    self.assertEqual((r.returncode, self.requests()), (0, []), r.stderr)
                    r = self.launch(f, '--adapter', 'map40b', 'a b', NAME='t', **env)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    before, after = self.runs()
                    self.assertEqual(after, before)
                    self.assertEqual(after[-4:], ['x.py', '--adapter', 'map40b', 'a b'])
                    self.assertIn(f'{prefix}t', ' '.join(after))
                    self.assertEqual(self.requests(), [('allowed', f'{prefix}t')])
                    req = self.log()[-1]['request']
                    opts = dict(zip(after, after[1:])) | dict(x.split('=', 1) for x in after if x.startswith('--') and '=' in x)
                    self.assertEqual((req['kind'], req['gpu'], req['cpus']), ('container', False, float(opts['--cpus'])))
                    self.assertEqual(req['limit'], {'1700M': 1700, '1500M': 1500, '8g': 8192, '4000M': 4000}[opts['--memory']])
                    row = json.loads(self.reservations()[0].read_text())
                    self.assertTrue(row['foreground'])

    def test_default_name(self):
        for f in PROBE_LAUNCHERS:  # 番号入りの既定名でも、予約とコンテナの名前がそろう
            self.clear()
            self.assertEqual(self.launch(f).returncode, 0)
            run = self.runs()[0]
            self.assertEqual(self.requests(), [('allowed', run[run.index('--name') + 1])])

    def test_too_large_is_refused(self):
        for f in LAUNCHERS:
            with self.subTest(f):
                self.clear()
                self.host(32000, 5000)  # 起動後に 4096 MiB 残らない
                r = self.launch(f, NAME='t')
                self.assertEqual((r.returncode, r.stdout, self.runs()), (75, '', []), r.stderr)
                self.assertIn('起動を拒否', r.stderr)
                self.host(32000, 18000)  # 空きはあるが、GPU 学習と並行する合計を超える
                self.containers(dict(name='train', mem=14000, used=10000, gpu=True), dict(name='side', mem=3000, cpus=3))
                r = self.launch(f, NAME='t')
                self.assertEqual((r.returncode, self.runs()), (75, []), r.stderr)
                self.assertIn('並行する CPU ジョブ', r.stderr)
                self.containers()
                self.assertFalse(self.reservations())
        for f in PROBE_LAUNCHERS:
            self.host(32000, 26000)
            self.assertEqual((self.launch(f, NAME='t', MEM='30g').returncode, self.runs()), (75, []))
        for f in CF_LAUNCHERS:  # 単体の上限は従来どおり、ガードより先に 2
            self.clear()
            self.assertEqual((self.launch(f, NAME='t', MEM='3600M').returncode, self.runs(), self.requests()), (2, [], []))

    def test_empty_dryrun_is_an_error(self):
        (self.d / 'realpath').write_text('#!/bin/sh\nexit 1\n')  # train_container.sh が途中で終わる
        (self.d / 'realpath').chmod(0o755)
        for f, (old, _) in CF_LAUNCHERS.items():
            with self.subTest(f):
                r = self.launch(f, NAME='t')
                self.assertEqual((r.returncode, self.runs(), self.requests()), (2, [], []))
                self.assertIn('DRYRUN 出力が空', r.stderr)
                self.assertEqual(self.run_(['bash', '-c', old.read_text(), str(REPO / f), 'x.py']).returncode, 0)  # 接続前は成功扱いだった

    def test_the_same_name_twice_at_once(self):
        self.hook(self.RUN + "    while not os.path.exists(d + '/go'):\n        time.sleep(0.05)\n")
        for f in LAUNCHERS:
            with self.subTest(f):
                self.clear()
                (self.d / 'go').unlink(missing_ok=True)
                env = {**self.env, 'NAME': 't', 'CPUS': '1', 'MEM': '1000M'}
                procs = [subprocess.Popen(['bash', str(REPO / f), 'x.py'], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, text=True) for _ in range(2)]
                end = time.monotonic() + 30
                while all(p.poll() is None for p in procs) and time.monotonic() < end:
                    time.sleep(0.05)
                (self.d / 'go').touch()
                errs = [p.communicate(timeout=30)[1] for p in procs]
                self.assertEqual(sorted(p.returncode for p in procs), [0, 75], errs)
                self.assertIn('同じ名前の', ''.join(errs))
                self.assertEqual(len(self.runs()), 1)


@needs_experiments
class TestDrivers(LauncherCase):
    """呼び出し側から本物のランチャーを動かす。二重に予約すると、2 回目の check が同じ名前で拒否される。"""
    DRIVE = '''
import argparse, sys
from pathlib import Path
from {t} import {t}_cycle as Y
from t1 import t1_cycle as C
C.preflight.__defaults__ = (lambda: 20000, *C.preflight.__defaults__[1:])      # not the real MemAvailable
a = argparse.Namespace(name='g', cpus=2, mem_mb=2000, dry_run=False)
for stage in ('scan', 'merge'):
    Y.container(a, stage, ['x.py', stage], Path(sys.argv[1]))
'''

    def drive(self, t):
        return subprocess.run([sys.executable, '-B', '-c', self.DRIVE.format(t=t), str(self.d)], cwd=CF, env=self.env, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60)

    def test_one_check_per_container(self):
        for t in ('t1', 't2'):
            with self.subTest(t):
                self.clear()
                r = self.drive(t)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(self.requests(), [('allowed', f'cf{t}-g-scan'), ('allowed', f'cf{t}-g-merge')])
                self.assertEqual([x[-2:] for x in self.runs()], [['x.py', 'scan'], ['x.py', 'merge']])

    def test_refusal_is_shown(self):
        self.host(32000, 5000)
        for t in ('t1', 't2'):
            with self.subTest(t):
                self.clear()
                r = self.drive(t)
                self.assertEqual((r.returncode, self.runs(), len(self.requests())), (1, [], 1))
                self.assertIn('stage scan not started: refused by resource_guard.py (exit code 75)', r.stderr)
                self.assertIn('起動を拒否', (self.d / 'scan.log').read_text())
                (self.d / 'scan.log').unlink()

    def test_launch_p1(self):
        text = (CF / 't2/launch_p1.sh').read_text()
        containers, summary = text.split('echo "[$(date -Iseconds)] === Step 5')  # 集計は p1_report.json を書き換えるので動かさない
        self.assertNotIn('run_t', summary)
        r = self.run_(['bash', '-c', containers])
        names = ['cft1-t2ref', 'cft2-t2check', 'cft2-p1a', 'cft2-p1b']
        self.assertEqual((r.returncode, self.requests()), (0, [('allowed', n) for n in names]), r.stderr)
        self.assertEqual(len(self.runs()), 4)
        self.clear()
        self.host(32000, 5000)
        r = self.run_(['bash', '-c', containers])
        self.assertEqual((r.returncode, self.requests(), self.runs()), (75, [('refused', names[0])], []))
        self.assertIn('t2ref not started: refused by resource_guard.py', r.stderr)


class TestSettings(LauncherCase):
    LOOSE = dict(MIN_FREE_MIB='0', RESIDENT_FLOOR_MIB='3071', GPU_SIDE_MEM_MIB='3501', GPU_SIDE_CPUS='4.5', TTL_SEC='0', UNLIMITED_ASSUME_MIB='1')
    STRICT = dict(MIN_FREE_MIB='8192', RESIDENT_FLOOR_MIB='4000', GPU_SIDE_MEM_MIB='1000', GPU_SIDE_CPUS='2', TTL_SEC='90', UNLIMITED_ASSUME_MIB='20000')

    def test_loose_values_are_refused_in_production(self):
        """設定はロックや予約より先に調べるので、本番の状態フォルダと観測ログには触らない。"""
        env = {k: v for k, v in self.env.items() if not k.startswith('YGO_GUARD_')}
        real = {'YGO_GUARD_LOG_DIR': str(self.d / 'log')}
        for state in ({}, {'YGO_GUARD_STATE_DIR': ''}, {'YGO_GUARD_STATE_DIR': str(self.guard().default_state_dir())}):
            for k, v in self.LOOSE.items():
                with self.subTest(k, state=state):
                    r = subprocess.run(self.args('x', '1M'), env={**env, **real, **state, f'YGO_GUARD_{k}': v}, capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 75)
                    self.assertIn('緩いので認めない', r.stderr)
        for k in ('MEMINFO', 'CGROUP_ROOT', 'DOCKER'):
            r = subprocess.run(self.args('x', '1M'), env={**env, **real, f'YGO_GUARD_{k}': str(self.d)}, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 75)
            self.assertIn('テスト用', r.stderr)
        self.assertFalse((self.d / 'log').exists())

    def test_a_launcher_cannot_loosen_it(self):
        env = {k: v for k, v in self.env.items() if not k.startswith('YGO_GUARD_')}
        work = self.work()
        for f in (*COMMON, *(LAUNCHERS if HAVE else ())):  # 独自ランチャーは自分で WORK を決める
            with self.subTest(f):
                r = subprocess.run(['bash', str(REPO / f), 'x.py'], env={**env, **({'WORK': work} if f in COMMON else {}), 'NAME': 'guard-test', 'YGO_GUARD_MIN_FREE_MIB': '0'}, capture_output=True,
                                   text=True, stdin=subprocess.DEVNULL, timeout=60)
                self.assertEqual((r.returncode, self.runs()), (75, []), r.stderr)

    def guard(self):
        spec = importlib.util.spec_from_file_location('resource_guard', GUARD)
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        return g

    def test_strict_values_and_tests(self):
        g = self.guard()
        env = lambda values: {f'YGO_GUARD_{k}': v for k, v in values.items()}
        with mock.patch.dict(os.environ, env(self.STRICT)):
            os.environ.pop('YGO_GUARD_STATE_DIR', None)
            self.assertEqual(g.settings(), dict(min_free=8192, resident_floor=4000, side_mem=1000, side_cpus=2, ttl=90, unlimited=20000))
        self.host(32000, 5000)
        self.check(75, 'a', '2G')
        self.env['YGO_GUARD_MIN_FREE_MIB'] = '0'  # テストでは緩められる
        self.check(0, 'a', '2G')


if __name__ == '__main__':
    unittest.main()
