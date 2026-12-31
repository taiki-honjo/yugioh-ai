"""Tests for scripts/lint_changed_shell.py and the shell lint workflow."""
import json
from pathlib import Path
import shutil
import sys
import unittest

try:
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tests import test_lint_changed_python as LP  # noqa: E402

WORKFLOW = REPO / '.github/workflows/shell-lint.yml'
SH = '#!/bin/bash\necho hi\n'


class LintChangedShellTest(LP.LintRepoCase):
    SCRIPT = REPO / 'scripts/lint_changed_shell.py'

    def fake_shellcheck(self, code):
        return self.fake_linter('shellcheck', code)

    def test_selects_only_live_shell_scripts(self):
        wanted = ['.githooks/pre-commit', 'duel_arena/run_arena.sh', 'duel_arena/tools/x.sh', 'scripts/a b.sh',
                  'scripts/docker/before-refactor.sh', 'scripts/docker/guard.sh', 'scripts/docker/new/before-refactor-x/a.sh',
                  'scripts/v_pre_note.sh', 'scripts/v_tool.sh', 'scripts/verify/run.sh', 'scripts/verify/v_run.sh',
                  'scripts/verify/日本語.sh']
        ignored = ['.githooks/other', '.githooks/pre-commit.sh', 'experiments/x/scripts/a.sh', 'root.sh',
                   'scripts/a.py', 'scripts/a.sh.txt', 'scripts/docker/before-refactor-20261216/x/code/docker.sh',
                   'scripts/v_pre_t2anchor/a.sh', 'scripts/verify/v_gate0/train_container.sh',
                   'scripts_old/a.sh', 'sub/.githooks/pre-commit', 'tests/a.sh']
        for rel in wanted + ignored:
            self.write(rel, SH)
        self.assertEqual(self.listed(), wanted)  # untracked
        self.git('add', '-A')
        self.assertEqual(self.listed('--staged'), wanted)
        head = self.commit()
        self.assertEqual(self.listed('--base', self.base, '--head', head), wanted)
        self.assertEqual(self.listed('--base', self.base, cwd=self.root / 'scripts'), wanted)
        self.assertEqual(self.listed(), [])

    def test_pr_diff_ignores_later_base_commits_and_deletions(self):
        self.write('scripts/shared.sh', SH)
        self.write('scripts/gone.sh', '#!/bin/sh\necho gone\n')
        self.commit()
        self.git('checkout', '-q', '-b', 'feature')
        self.write('scripts/feature.sh', SH * 5)
        self.git('rm', '-q', 'scripts/gone.sh')
        self.commit()
        self.git('checkout', '-q', 'main')
        self.write('scripts/shared.sh', SH + 'echo later\n')
        self.commit()
        self.git('checkout', '-q', 'feature')
        self.assertEqual(self.listed('--base', 'main', '--head', 'feature'), ['scripts/feature.sh'])

    def test_staged_and_worktree_modes_differ(self):
        self.write('scripts/a.sh', SH)
        self.write('scripts/b.sh', SH)
        self.commit()
        self.write('scripts/a.sh', SH + 'echo 2\n')
        self.git('add', 'scripts/a.sh')
        self.write('scripts/b.sh', SH + 'echo 2\n')
        self.assertEqual(self.listed('--staged'), ['scripts/a.sh'])
        self.assertEqual(self.listed(), ['scripts/a.sh', 'scripts/b.sh'])

    def test_symlinks_are_excluded(self):
        outside = self.root.parent / 'outside'
        outside.mkdir()
        (outside / 'leak.sh').write_text(SH)
        self.write('scripts/sub/leak.sh', SH)
        self.git('add', 'scripts/sub/leak.sh')
        shutil.rmtree(self.root / 'scripts/sub')
        (self.root / 'scripts/sub').symlink_to(outside)
        (self.root / 'scripts/link.sh').symlink_to(outside / 'leak.sh')
        self.git('add', 'scripts/link.sh')
        self.assertEqual(self.listed('--staged'), [])

    def test_no_targets_succeeds_without_running_shellcheck(self):
        log = self.fake_shellcheck(1)
        self.write('experiments/a.sh', SH)
        head = self.commit()
        proc = self.run_script('--base', self.base, '--head', head)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(log.exists())

    def test_passes_arguments_and_exit_code_to_shellcheck(self):
        self.write('scripts/a b.sh', SH)
        self.write('duel_arena/r.sh', SH)
        for code in (0, 1, 2):
            with self.subTest(code=code):
                log = self.fake_shellcheck(code)
                proc = self.run_script(cwd=self.root / 'scripts')
                self.assertEqual(proc.returncode, code, proc.stderr)
                cwd, argv = json.loads(log.read_text())
                self.assertEqual(Path(cwd).resolve(), self.root.resolve())
                self.assertEqual(argv, ['--norc', '--severity=warning', '--', 'duel_arena/r.sh', 'scripts/a b.sh'])

    def test_missing_shellcheck_fails_with_message(self):
        self.write('scripts/a.sh', SH)
        proc = self.run_script()
        self.assertEqual(proc.returncode, 127)
        self.assertIn('shellcheck が見つかりません', proc.stderr)

    def test_errors_do_not_pass_silently(self):
        self.write('scripts/a.sh', SH)
        self.commit()
        log = self.fake_shellcheck(0)
        for args in (('--base', 'no-such-ref'), ('--base', ''), ('--base', self.base, '--head', ''),
                     ('--head', 'HEAD'), ('--staged', '--base', self.base)):
            with self.subTest(args=args):
                self.assertEqual(self.run_script(*args).returncode, 2)
        (self.root / 'scripts/a.sh').unlink()  # selected from the commits but absent on disk
        proc = self.run_script('--base', self.base)
        self.assertEqual(proc.returncode, 2)
        self.assertIn('scripts/a.sh', proc.stderr)
        self.assertFalse(log.exists())


class ShellLintWorkflowTest(unittest.TestCase):
    @unittest.skipIf(yaml is None, 'PyYAML is not installed')
    def test_workflow(self):
        # Trigger, permissions, checkout and expression rules are checked for every workflow in test_run_ci_tests.py.
        flow = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)
        steps = flow['jobs']['shellcheck-changed']['steps']
        runs = [s['run'] for s in steps if 'run' in s]
        self.assertRegex(runs[0], r'^python3 -m pip install shellcheck-py==\d+(\.\d+){3}$')
        self.assertEqual(steps[-1]['env'], {'BASE_SHA': '${{ github.event.pull_request.base.sha }}',
                                            'HEAD_SHA': '${{ github.event.pull_request.head.sha }}'})
        self.assertEqual(runs[1:], ['python3 scripts/lint_changed_shell.py --base "$BASE_SHA" --head "$HEAD_SHA"'])


if __name__ == '__main__':
    unittest.main()
