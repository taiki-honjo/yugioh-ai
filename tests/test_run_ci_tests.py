"""Tests for scripts/run_ci_tests.py (the CI test list) and the rules every workflow must follow."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

try:
    import yaml
except ImportError:
    yaml = None

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / '.github/workflows'
_spec = importlib.util.spec_from_file_location('ygo_run_ci_tests', REPO / 'scripts/run_ci_tests.py')
CI = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CI)


class SuiteTest(unittest.TestCase):
    def test_every_test_file_is_registered_once(self):
        files = {p.stem for p in (REPO / 'tests').glob('test_*.py')}
        self.assertEqual(set(CI.SUITE) & set(CI.NOT_IN_CI), set())
        self.assertEqual(set(CI.SUITE) | set(CI.NOT_IN_CI), files,
                         'tests/test_*.py は scripts/run_ci_tests.py の SUITE か NOT_IN_CI に登録する')

    def test_every_exclusion_has_a_reason(self):
        for reasons in (CI.NOT_IN_CI, *CI.SUITE.values()):
            for name, why in reasons.items():
                self.assertTrue(why.strip(), name)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        class Sample(unittest.TestCase):
            def test_ok(self):
                pass

            def test_skip(self):
                self.skipTest('環境がない')

            def test_bad(self):
                self.fail('bad')

        Sample.__qualname__, Sample.__module__ = 'Sample', 'tests.sample'
        module = types.ModuleType('tests.sample')
        module.Sample = Sample
        package = types.ModuleType('tests')
        package.__path__, package.sample = [], module
        patch = mock.patch.dict(sys.modules, {'tests': package, 'tests.sample': module})
        patch.start()
        self.addCleanup(patch.stop)

    def go(self, excluded, *args):
        with mock.patch.object(CI, 'SUITE', {'sample': excluded}), contextlib.redirect_stderr(io.StringIO()) as err, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = CI.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_failures_and_skips(self):
        self.assertEqual(self.go({})[0], 1)
        self.assertEqual(self.go({'Sample.test_bad': 'x'})[0], 0)
        code, _, err = self.go({'Sample.test_bad': 'x'}, '--fail-on-skip')
        self.assertEqual(code, 1)
        self.assertIn('Sample.test_skip: 環境がない', err)
        self.assertEqual(self.go({'Sample.test_bad': 'x', 'Sample.test_skip': 'x'}, '--fail-on-skip')[0], 0)

    def test_list_applies_exclusions(self):
        self.assertEqual(self.go({'Sample.test_bad': 'x'}, '--list')[1].splitlines(),
                         ['tests.sample.Sample.test_ok', 'tests.sample.Sample.test_skip'])
        self.assertEqual(self.go({'Sample': 'x'}, '--list')[1], '')

    def test_stale_exclusion_and_unknown_module_stop(self):
        with self.assertRaisesRegex(SystemExit, 'Sample.test_gone'):
            self.go({'Sample.test_gone': 'x'})
        with self.assertRaises(SystemExit) as stop:
            self.go({}, 'no_such_module')
        self.assertEqual(stop.exception.code, 2)

    def test_empty_selection_fails(self):
        code, _, err = self.go({'Sample': 'x'})
        self.assertEqual(code, 1)
        self.assertIn('0 件', err)
        code, _, err = self.go({'Sample': 'x'}, '--fail-on-skip')
        self.assertEqual(code, 1)
        self.assertIn('0 件', err)

    def test_unimportable_module_fails(self):
        with mock.patch.object(CI, 'SUITE', {'missing': {'Any': 'x'}}), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(CI.main([]), 1)
        with mock.patch.object(CI, 'SUITE', {'missing': {'Any': 'x'}}), \
                contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(CI.main(['--list']), 1)
            self.assertEqual(out.getvalue(), '')
            self.assertIn('missing', err.getvalue())


@unittest.skipIf(yaml is None, 'PyYAML is not installed')
class WorkflowTest(unittest.TestCase):
    PR_WORKFLOWS = ('python-lint.yml', 'shell-lint.yml', 'unit-tests.yml')

    def flows(self):
        # BaseLoader keeps the `on` key a string instead of the YAML 1.1 boolean.
        return {p.name: yaml.load(p.read_text(), Loader=yaml.BaseLoader)
                for p in sorted(WORKFLOWS.iterdir()) if p.suffix in ('.yml', '.yaml')}

    def test_common_safety_rules(self):
        flows = self.flows()
        self.assertLessEqual(set(self.PR_WORKFLOWS), set(flows))
        for name, flow in flows.items():
            self.assertIn('permissions', flow, name)
            for job_name, job in flow['jobs'].items():
                with self.subTest(name, job=job_name):
                    self.assertIn('timeout-minutes', job)
                    for step in job['steps']:
                        self.assertNotIn('${{', step.get('run', ''))
                        self.assertNotIn('continue-on-error', step)
                        if step.get('uses', '').startswith('actions/checkout@'):
                            self.assertEqual(step.get('with', {}).get('persist-credentials'), 'false')
                        if 'pip install' in step.get('run', ''):
                            self.assertRegex(step['run'], r'^python3 -m pip install [\w-]+==[\d.]+$')

    def test_pr_workflows(self):
        flows = self.flows()
        for name in self.PR_WORKFLOWS:
            flow = flows[name]
            self.assertEqual(flow['on'], {'pull_request': {'branches': ['main']}}, name)
            self.assertEqual(flow['permissions'], {'contents': 'read'}, name)
            for job_name, job in flow['jobs'].items():
                with self.subTest(name, job=job_name):
                    self.assertNotIn('permissions', job)
                    self.assertEqual(job['runs-on'], 'ubuntu-latest')
                    steps = job['steps']
                    self.assertEqual([s['uses'] for s in steps if 'uses' in s],
                                     ['actions/checkout@v4', 'actions/setup-python@v5'])
                    self.assertEqual(steps[0]['with'], {'ref': '${{ github.event.pull_request.head.sha }}',
                                                        'fetch-depth': '0', 'persist-credentials': 'false'})
                    self.assertEqual(steps[1]['with'], {'python-version': '3.12'})

    def test_unit_tests_workflow_runs_the_list(self):
        steps = self.flows()['unit-tests.yml']['jobs']['unit-tests']['steps']
        self.assertEqual(steps[-1]['run'], 'python3 scripts/run_ci_tests.py --fail-on-skip')


if __name__ == '__main__':
    unittest.main()
