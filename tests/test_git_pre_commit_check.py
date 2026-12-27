"""Tests for scripts/git_pre_commit_check.py and .githooks/pre-commit."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import git_pre_commit_check as mod  # noqa: E402


class PreCommitCheckTest(unittest.TestCase):
    def test_allows_normal_code_and_docs(self):
        entries = [
            ('AGENTS.md', 3000, b'# guidelines\n'),
            ('scripts/docker/resource_guard.py', 25000, b'print("ok")\n'),
            ('duel_arena/server.py', 26000, b'PORT = 8765\n'),
            ('.env.example', 120, b'API_KEY=replace_me\n'),
        ]
        self.assertEqual(mod.check_entries(entries), [])

    def test_blocks_oversized_file(self):
        errs = mod.check_entries([('experiments/foo/big.bin', 6 * 1024 * 1024, b'')])
        self.assertEqual(len(errs), 1)
        self.assertIn('サイズ超過', errs[0])

    def test_env_example_still_checks_size_and_secret_content(self):
        gh_tok = ('TOKEN=' + 'ghp_' + 'A' * 36 + '\n').encode()
        errs_sec = mod.check_entries([('.env.example', len(gh_tok), gh_tok)])
        self.assertTrue(any('機密情報の疑い' in e for e in errs_sec), errs_sec)
        errs_big = mod.check_entries([('.env.example', 6 * 1024 * 1024, b'')])
        self.assertTrue(any('サイズ超過' in e for e in errs_big), errs_big)

    def test_blocks_secret_in_3mib_text_file(self):
        payload = (b'a' * (3 * 1024 * 1024)) + b'\n' + ('ghp_' + 'Q' * 36).encode() + b'\n'
        errs = mod.check_entries([('large_doc.txt', len(payload), payload)])
        self.assertTrue(any('機密情報の疑い' in e for e in errs), errs)

    def test_blocks_forbidden_paths_and_secrets(self):
        bad = [
            ('duel_arena/card_images/12345.jpg', 100, b''),
            ('experiments/x/tmp/a.py', 100, b''),
            ('experiments/x/cache/a.thumbs.npz', 100, b''),
            ('docs/data.jsonl.gz', 100, b''),
            ('.env', 50, b''),
            ('keys/server.pem', 50, b''),
        ]
        errs = mod.check_entries(bad)
        self.assertEqual(len(errs), len(bad))

    def test_blocks_secret_content(self):
        priv_key = ('-----BEGIN RSA ' + 'PRIVATE KEY-----\nMIIE...\n').encode()
        gh_tok = ('token = "' + 'ghp_' + 'A' * 36 + '"\n').encode()
        ant_tok = ('key = "' + 'sk-ant-' + 'B' * 30 + '"\n').encode()
        aws_tok = ('aws = "' + 'AKIA' + '1234567890ABCDEF' + '"\n').encode()
        for name, payload in (('a.txt', priv_key), ('b.py', gh_tok), ('c.py', ant_tok), ('d.py', aws_tok)):
            with self.subTest(name):
                errs = mod.check_entries([(name, len(payload), payload)])
                self.assertTrue(any('機密情報の疑い' in e for e in errs), errs)

    def test_skips_binary_content_scan(self):
        payload = b'\x00\x01' + ('ghp_' + 'A' * 36).encode()
        self.assertEqual(mod.check_entries([('asset.bin', len(payload), payload)]), [])

    def test_cli_blocks_rename_typechange_colon_name_and_oversized(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
            subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=root, check=True)
            subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
            (root / 'ok.py').write_text('print(1)\n')
            (root / 'link.txt').symlink_to('ok.py')
            subprocess.run(['git', 'add', 'ok.py', 'link.txt'], cwd=root, check=True)
            r1 = subprocess.run([sys.executable, str(REPO / 'scripts/git_pre_commit_check.py')],
                                cwd=root, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=root, check=True)

            # Typechange (T): symlink -> regular file with secret must be caught
            (root / 'link.txt').unlink()
            (root / 'link.txt').write_text('TOKEN=' + 'ghp_' + 'T' * 36 + '\n')
            subprocess.run(['git', 'add', 'link.txt'], cwd=root, check=True)
            r_t = subprocess.run([sys.executable, str(REPO / 'scripts/git_pre_commit_check.py')],
                                 cwd=root, capture_output=True, text=True)
            self.assertEqual(r_t.returncode, 1)
            self.assertIn('機密情報の疑い', r_t.stderr)
            subprocess.run(['git', 'reset', '-q', 'HEAD', '--', 'link.txt'], cwd=root, check=True)

            # Filename starting with "0:" must inspect its own blob via OID
            (root / '0:ok.py').write_text('TOKEN=' + 'ghp_' + 'C' * 36 + '\n')
            subprocess.run(['git', 'add', '0:ok.py'], cwd=root, check=True)
            r_col = subprocess.run([sys.executable, str(REPO / 'scripts/git_pre_commit_check.py')],
                                   cwd=root, capture_output=True, text=True)
            self.assertEqual(r_col.returncode, 1)
            self.assertIn('機密情報の疑い', r_col.stderr)
            subprocess.run(['git', 'reset', '-q', 'HEAD', '--', '0:ok.py'], cwd=root, check=True)

            # Rename to forbidden path must be caught (R in diff-filter)
            (root / 'tmp').mkdir()
            subprocess.run(['git', 'mv', 'ok.py', 'tmp/ok.py'], cwd=root, check=True)
            r_ren = subprocess.run([sys.executable, str(REPO / 'scripts/git_pre_commit_check.py')],
                                   cwd=root, capture_output=True, text=True)
            self.assertEqual(r_ren.returncode, 1)
            self.assertIn('禁止対象', r_ren.stderr)
            subprocess.run(['git', 'mv', 'tmp/ok.py', 'ok.py'], cwd=root, check=True)

            # Oversized file must be caught
            (root / 'huge.dat').write_bytes(b'x' * (6 * 1024 * 1024))
            subprocess.run(['git', 'add', 'huge.dat'], cwd=root, check=True)
            r2 = subprocess.run([sys.executable, str(REPO / 'scripts/git_pre_commit_check.py')],
                                cwd=root, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 1)
            self.assertIn('サイズ超過', r2.stderr)

    def test_hook_fallback_for_separate_git_dir_worktree_and_fail_closed(self):
        hook_src = (REPO / '.githooks/pre-commit').read_text()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            main_repo = base / 'main'
            git_dir = base / 'separate.git'
            wt_repo = base / 'wt'
            main_repo.mkdir()
            subprocess.run(['git', 'init', '-q', f'--separate-git-dir={git_dir}'], cwd=main_repo, check=True)
            subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=main_repo, check=True)
            subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=main_repo, check=True)
            (main_repo / 'README.md').write_text('hi\n')
            subprocess.run(['git', 'add', 'README.md'], cwd=main_repo, check=True)
            subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=main_repo, check=True)

            # Install tracked hook via core.hooksPath and place script ONLY in main_repo
            hooks_dir = main_repo / '.githooks'
            hooks_dir.mkdir()
            hook = hooks_dir / 'pre-commit'
            hook.write_text(hook_src)
            hook.chmod(0o755)
            subprocess.run(['git', 'config', 'core.hooksPath', str(hooks_dir)], cwd=main_repo, check=True)
            (main_repo / 'scripts').mkdir()
            (main_repo / 'scripts/git_pre_commit_check.py').write_text(
                (REPO / 'scripts/git_pre_commit_check.py').read_text()
            )

            subprocess.run(['git', 'worktree', 'add', '-q', '-b', 'wt-test', str(wt_repo)], cwd=main_repo, check=True)
            (wt_repo / 'huge.dat').write_bytes(b'x' * (6 * 1024 * 1024))
            subprocess.run(['git', 'add', 'huge.dat'], cwd=wt_repo, check=True)
            r_wt = subprocess.run(['git', 'commit', '-m', 'should fail'], cwd=wt_repo, capture_output=True, text=True)
            self.assertNotEqual(r_wt.returncode, 0)
            self.assertIn('サイズ超過', r_wt.stderr)

            # If script is missing in both worktree and main repo, hook must fail closed
            (main_repo / 'scripts/git_pre_commit_check.py').unlink()
            r_missing = subprocess.run(['git', 'commit', '-m', 'missing script'], cwd=wt_repo, capture_output=True, text=True)
            self.assertNotEqual(r_missing.returncode, 0)
            self.assertIn('git_pre_commit_check.py', r_missing.stderr)


if __name__ == '__main__':
    unittest.main()
