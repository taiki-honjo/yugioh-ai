#!/usr/bin/env python3
"""Run ShellCheck only on changed shell scripts: .githooks/pre-commit and *.sh under scripts/ and duel_arena/.

  --base REF [--head REF]  files changed on HEAD's side since the merge base (PR diff)
  --staged                 files staged for commit
  (no option)              uncommitted changes, including untracked files

ShellCheck reads the working tree, whichever way the file list was selected.
Exit status: ShellCheck's own (0 clean, 1 violations), 2 on usage/git errors, 127 without ShellCheck.
File selection (diff modes, frozen copies, symlinks) is shared with lint_changed_python.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from lint_changed_python import FROZEN_DIR, LintError, changed_files, git

TARGET_DIRS = ('scripts/', 'duel_arena/')
TARGET_FILES = ('.githooks/pre-commit',)
# error と warning だけで止める（Ruff と同じく、書式や好みの指摘は入れない）。info の SC1091 は CI に無い .venv などの
# source 先を追えないだけの通知なので、この重大度で自然に外れる。個人の ~/.shellcheckrc で結果が変わらないよう --norc を付ける。
# SC2034（未使用変数）は変数名の打ち間違いを見つけるので、全体でもファイル単位でも無効にしない。既存の指摘は
# scripts/docker/train_container.sh の YDK（本当に使われていない代入）だけで、このファイルを次に変更するときに消す。
SHELLCHECK_ARGS = ('--norc', '--severity=warning')


def is_target(path: str) -> bool:
    if path in TARGET_FILES:
        return True
    return path.startswith(TARGET_DIRS) and path.endswith('.sh') and not FROZEN_DIR.search(path)


def run_shellcheck(root: Path, files: list[str]) -> int:
    missing = [p for p in files if not (root / p).is_file()]
    if missing:
        raise LintError('作業ツリーに無いファイルは検査できません。対象の版を checkout してください: '
                        + ', '.join(missing))
    shellcheck = shutil.which('shellcheck')
    if shellcheck is None:
        print('[lint-changed-shell] shellcheck が見つかりません。`python3 -m pip install shellcheck-py` や '
              '`apt install shellcheck` などで導入し、PATH を確認してください。', file=sys.stderr)
        return 127
    return subprocess.run([shellcheck, *SHELLCHECK_ARGS, '--', *files], cwd=root).returncode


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
        files = changed_files(root, args.base, head, args.staged, is_target)
        if args.list_only:
            for path in files:
                print(path)
            return 0
        if not files:
            print('[lint-changed-shell] 対象のシェルスクリプトはありません')
            return 0
        print(f'[lint-changed-shell] {len(files)} 件を検査します', flush=True)
        return run_shellcheck(root, files)
    except LintError as exc:
        print(f'[lint-changed-shell] {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
