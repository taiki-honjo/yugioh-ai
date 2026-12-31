"""Tests for scripts/lint_changed_python.py, ruff.toml and the lint workflow."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

try:
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts/lint_changed_python.py'
WORKFLOW = REPO / '.github/workflows/python-lint.yml'


class LintRepoCase(unittest.TestCase):
    """A throwaway repository and a PATH with only git; also used by test_lint_changed_shell.py."""
    SCRIPT = SCRIPT

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'repo'
        self.bin = Path(tmp.name) / 'bin'
        self.root.mkdir()
        self.bin.mkdir()
        # PATH holds only git, so a linter installed on this machine is never picked up.
        (self.bin / 'git').symlink_to(shutil.which('git'))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        self.env['PATH'] = str(self.bin)
        self.git('init', '-q', '-b', 'main')
        self.git('config', 'user.email', 'test@example.com')
        self.git('config', 'user.name', 'Test')
        self.git('config', 'core.hooksPath', '/dev/null')
        self.write('README.md', 'hi\n')
        self.base = self.commit()

    def git(self, *args):
        return subprocess.run(['git', *args], cwd=self.root, env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def write(self, rel, text='x = 1\n'):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'c')
        return self.git('rev-parse', 'HEAD')

    def run_script(self, *args, cwd=None):
        return subprocess.run([sys.executable, str(self.SCRIPT), *args], cwd=cwd or self.root, env=self.env,
                              capture_output=True, text=True)

    def listed(self, *args, cwd=None):
        proc = self.run_script('--list-only', *args, cwd=cwd)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.splitlines()

    def fake_linter(self, name, code):
        log = self.bin / f'{name}.json'
        tool = self.bin / name
        tool.write_text(f'#!{sys.executable}\nimport json, os, sys\n'
                        f'json.dump([os.getcwd(), sys.argv[1:]], open({str(log)!r}, "w"))\n'
                        f'raise SystemExit({code})\n')
        tool.chmod(0o755)
        return log


class LintChangedPythonTest(LintRepoCase):
    def fake_ruff(self, code):
        return self.fake_linter('ruff', code)

    def test_selects_only_live_python_in_target_dirs(self):
        wanted = ['duel_arena/server.py', 'scripts/a b.py', 'scripts/docker/guard.py',
                  'scripts/v_tool.py', 'scripts/verify/日本語.py', 'tests/test_a.py', 'tests/v_new/test_a.py']
        ignored = ['experiments/x/scripts/a.py', 'root.py', 'scripts_old/a.py', 'scripts/run.sh',
                   'scripts/a.pyc.txt', 'scripts/docker/before-refactor-20261216/x/code/p.py',
                   'scripts/v_pre_t2anchor/rl_anchor.py', 'scripts/verify/v_gate0/verify/verify.py']
        for rel in wanted + ignored:
            self.write(rel)
        self.assertEqual(self.listed(), wanted)  # untracked
        self.git('add', '-A')
        self.assertEqual(self.listed('--staged'), wanted)
        head = self.commit()
        self.assertEqual(self.listed('--base', self.base, '--head', head), wanted)
        self.assertEqual(self.listed('--base', self.base, cwd=self.root / 'scripts'), wanted)
        self.assertEqual(self.listed(), [])

    def test_rename_delete_and_typechange(self):
        self.write('scripts/old.py', 'value = 1\n' * 20)
        self.write('scripts/gone.py', 'gone = 1\n')
        self.write('scripts/to_link.py', 'other = 2\n')
        (self.root / 'tests').mkdir()
        (self.root / 'tests/to_file.py').symlink_to('../README.md')
        base = self.commit()
        self.git('mv', 'scripts/old.py', 'scripts/new.py')
        self.git('rm', '-q', 'scripts/gone.py')
        (self.root / 'tests/to_file.py').unlink()
        self.write('tests/to_file.py')
        (self.root / 'scripts/to_link.py').unlink()
        (self.root / 'scripts/to_link.py').symlink_to('../README.md')
        head = self.commit()
        status = self.git('diff', '--name-status', base, head)
        self.assertIn('R100\tscripts/old.py', status)
        self.assertIn('T\ttests/to_file.py', status)
        self.assertEqual(self.listed('--base', base, '--head', head), ['scripts/new.py', 'tests/to_file.py'])

    def test_pr_diff_ignores_later_base_commits(self):
        self.write('scripts/shared.py')
        self.commit()
        self.git('checkout', '-q', '-b', 'feature')
        self.write('scripts/feature.py')
        self.commit()
        self.git('checkout', '-q', 'main')
        self.write('scripts/shared.py', 'x = 2\n')
        self.commit()
        self.git('checkout', '-q', 'feature')
        self.assertEqual(self.listed('--base', 'main', '--head', 'feature'), ['scripts/feature.py'])

    def test_staged_and_worktree_modes_differ(self):
        self.write('scripts/a.py')
        self.write('scripts/b.py')
        self.commit()
        self.write('scripts/a.py', 'x = 2\n')
        self.git('add', 'scripts/a.py')
        self.write('scripts/b.py', 'x = 2\n')
        self.assertEqual(self.listed('--staged'), ['scripts/a.py'])
        self.assertEqual(self.listed(), ['scripts/a.py', 'scripts/b.py'])

    def test_parent_directory_symlink_is_excluded(self):
        outside = self.root.parent / 'outside'
        outside.mkdir()
        (outside / 'leak.py').write_text('x = 1\n')
        self.write('scripts/sub/leak.py')
        self.git('add', 'scripts/sub/leak.py')
        shutil.rmtree(self.root / 'scripts/sub')
        (self.root / 'scripts/sub').symlink_to(outside)
        self.assertEqual(self.listed('--staged'), [])

    def test_no_targets_succeeds_without_running_ruff(self):
        log = self.fake_ruff(1)
        self.write('experiments/a.py')
        head = self.commit()
        proc = self.run_script('--base', self.base, '--head', head)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(log.exists())

    def test_passes_arguments_and_exit_code_to_ruff(self):
        self.write('scripts/a b.py')
        self.write('tests/t.py')
        for code in (0, 1, 2):
            with self.subTest(code=code):
                log = self.fake_ruff(code)
                proc = self.run_script(cwd=self.root / 'scripts')
                self.assertEqual(proc.returncode, code, proc.stderr)
                cwd, argv = json.loads(log.read_text())
                self.assertEqual(Path(cwd).resolve(), self.root.resolve())
                self.assertEqual(argv, ['check', '--config', 'ruff.toml', '--', 'scripts/a b.py', 'tests/t.py'])

    def test_missing_ruff_fails_with_message(self):
        self.write('scripts/a.py')
        proc = self.run_script()
        self.assertEqual(proc.returncode, 127)
        self.assertIn('ruff が見つかりません', proc.stderr)

    def test_errors_do_not_pass_silently(self):
        self.write('scripts/a.py')
        self.commit()
        log = self.fake_ruff(0)
        for args in (('--base', 'no-such-ref'), ('--base', ''), ('--base', self.base, '--head', ''),
                     ('--head', 'HEAD'), ('--staged', '--base', self.base)):
            with self.subTest(args=args):
                self.assertEqual(self.run_script(*args).returncode, 2)
        (self.root / 'scripts/a.py').unlink()  # selected from the commits but absent on disk
        proc = self.run_script('--base', self.base)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('scripts/a.py', proc.stderr)
        self.assertFalse(log.exists())


class LintConfigTest(unittest.TestCase):
    def test_ruff_toml(self):
        config = tomllib.loads((REPO / 'ruff.toml').read_text())
        self.assertEqual(config['target-version'], 'py312')
        self.assertEqual(set(config['lint']['select']), {'E9', 'F63', 'F7', 'F82', 'F811'})

    @unittest.skipIf(yaml is None, 'PyYAML is not installed')
    def test_workflow(self):
        # BaseLoader keeps the `on` key a string instead of the YAML 1.1 boolean.
        flow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
        self.assertEqual(flow['on'], {'pull_request': {'branches': ['main']}})
        self.assertEqual(flow['permissions'], {'contents': 'read'})
        steps = flow['jobs']['ruff-changed']['steps']
        checkout = next(s for s in steps if s.get('uses') == 'actions/checkout@v4')
        self.assertEqual(checkout['with']['ref'], '${{ github.event.pull_request.head.sha }}')
        self.assertEqual(checkout['with']['fetch-depth'], '0')
        for step in steps:
            self.assertNotIn('${{', step.get('run', ''))
        lint = steps[-1]
        self.assertEqual(lint['env'], {'BASE_SHA': '${{ github.event.pull_request.base.sha }}',
                                       'HEAD_SHA': '${{ github.event.pull_request.head.sha }}'})
        self.assertEqual(lint['run'],
                         'python3 scripts/lint_changed_python.py --base "$BASE_SHA" --head "$HEAD_SHA"')


if __name__ == '__main__':
    unittest.main()
