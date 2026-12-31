#!/usr/bin/env python3
"""Run Ruff only on changed Python files under scripts/, tests/ and duel_arena/.

  --base REF [--head REF]  files changed on HEAD's side since the merge base (PR diff)
  --staged                 files staged for commit
  (no option)              uncommitted changes, including untracked files

Ruff reads the working tree, whichever way the file list was selected.
Exit status: Ruff's own (0 clean, 1 violations), 2 on usage/git errors, 127 without Ruff.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable

TARGET_DIRS = ('scripts/', 'tests/', 'duel_arena/')
# Frozen copies kept for comparison only under known frozen paths.
FROZEN_DIR = re.compile(r'^(scripts/docker/before-refactor-[^/]+/|scripts/v_pre_[^/]+/|scripts/verify/v_[^/]+/)')
DIFF = ('diff', '--name-only', '--diff-filter=ACMRT', '-z')


class LintError(Exception):
    """A problem that prevents the check from running."""


def git(root: Path | None, *args: str) -> str:
    try:
        proc = subprocess.run(['git', *args], cwd=root, capture_output=True)
    except FileNotFoundError as exc:
        raise LintError('git が見つかりません') from exc
    if proc.returncode:
        raise LintError(f'git {args[0]} に失敗しました: {os.fsdecode(proc.stderr).strip()}')
    return os.fsdecode(proc.stdout)


def resolve_commit(root: Path, ref: str) -> str:
    return git(root, 'rev-parse', '--verify', '--end-of-options', f'{ref}^{{commit}}').strip()


def is_target(path: str) -> bool:
    return path.startswith(TARGET_DIRS) and path.endswith('.py') and not FROZEN_DIR.search(path)


def has_symlink(root: Path, rel: str) -> bool:
    """Return True if the path or any parent directory inside root is a symlink."""
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def changed_files(root: Path, base: str | None, head: str, staged: bool,
                  target: Callable[[str], bool] = is_target) -> list[str]:
    if base is not None:
        # Three dots: ignore commits that landed on the base branch after the PR forked.
        raw = git(root, *DIFF, f'{resolve_commit(root, base)}...{resolve_commit(root, head)}', '--')
    elif staged:
        raw = git(root, *DIFF, '--cached', '--')
    else:
        raw = git(root, *DIFF, 'HEAD', '--')
        raw += git(root, 'ls-files', '--others', '--exclude-standard', '-z')
    # Symlinks (including parent directory symlinks) may point outside the repository.
    return sorted(p for p in set(raw.split('\0')) if target(p) and not has_symlink(root, p))


def run_ruff(root: Path, files: list[str]) -> int:
    missing = [p for p in files if not (root / p).is_file()]
    if missing:
        raise LintError('作業ツリーに無いファイルは検査できません。対象の版を checkout してください: '
                        + ', '.join(missing))
    ruff = shutil.which('ruff')
    if ruff is None:
        print('[lint-changed-python] ruff が見つかりません。`python3 -m pip install ruff` などで'
              '導入し、PATH を確認してください。', file=sys.stderr)
        return 127
    return subprocess.run([ruff, 'check', '--config', 'ruff.toml', '--', *files], cwd=root).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--base', help='PR の基準 ref')
    mode.add_argument('--staged', action='store_true', help='ステージ済みの変更を対象にする')
    parser.add_argument('--head', help='PR の先端 ref（既定: HEAD、--base と併用）')
    parser.add_argument('--list-only', action='store_true', help='対象ファイルを表示して終了する')
    args = parser.parse_args(argv)
    if args.head is not None and args.base is None:
        parser.error('--head は --base と一緒に指定してください')

    try:
        root = Path(git(None, 'rev-parse', '--show-toplevel').removesuffix('\n'))
        head = 'HEAD' if args.head is None else args.head
        files = changed_files(root, args.base, head, args.staged)
        if args.list_only:
            for path in files:
                print(path)
            return 0
        if not files:
            print('[lint-changed-python] 対象の Python ファイルはありません')
            return 0
        print(f'[lint-changed-python] {len(files)} 件を検査します', flush=True)
        return run_ruff(root, files)
    except LintError as exc:
        print(f'[lint-changed-python] {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
