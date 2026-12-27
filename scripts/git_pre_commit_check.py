#!/usr/bin/env python3
"""Pre-commit safety check: block oversized files, runtime caches, and secrets."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

DEFAULT_MAX_BYTES = 5 * 1024 * 1024  # 5 MiB

FORBIDDEN_PATH_PATTERNS = (
    (re.compile(r'(^|/)duel_arena/(card_images|training-games|\.tmp)/'), 'Arena の画像・対局・一時データ'),
    (re.compile(r'(^|/)(tmp|\.tmp|tmp-arena|cache)/'), '一時フォルダまたはキャッシュ'),
    (re.compile(r'\.(flax_model|cdb|cdb-wal|cdb-shm|thumbs\.npz|jsonl\.gz)$'), '大容量バイナリまたは圧縮ログ'),
    (re.compile(r'(^|/)(\.env(\..+)?|id_rsa|id_ed25519)$'), '認証情報・秘密鍵ファイル'),
    (re.compile(r'\.(pem|p12|pfx|key)$'), '証明書・秘密鍵ファイル'),
)

ALLOWED_PATH_EXCEPTIONS = (
    re.compile(r'(^|/)\.env\.example$'),
)

SECRET_CONTENT_PATTERNS = (
    (re.compile(r'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----'), '秘密鍵ブロック'),
    (re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'), 'GitHub トークン'),
    (re.compile(r'\bgithub_pat_[A-Za-z0-9_]{30,}\b'), 'GitHub PAT'),
    (re.compile(r'\bsk-ant-[A-Za-z0-9_-]{20,}\b'), 'Anthropic API キー'),
    (re.compile(r'\bsk-(?:proj-|live-)?[A-Za-z0-9_-]{32,}\b'), 'API シークレットキー'),
    (re.compile(r'\bAKIA[0-9A-Z]{16}\b'), 'AWS アクセスキー'),
    (re.compile(r'\bxox[baprs]-[A-Za-z0-9-]{20,}\b'), 'Slack トークン'),
)


def parse_raw_diff(raw: bytes) -> list[tuple[str, str, str]]:
    """Parse `git diff --cached --raw --diff-filter=ACMRT -z` into (new_mode, new_oid, new_path)."""
    tokens = raw.split(b'\0')
    out: list[tuple[str, str, str]] = []
    i = 0
    while i < len(tokens):
        meta = tokens[i]
        if not meta:
            i += 1
            continue
        if not meta.startswith(b':'):
            raise ValueError(f'unexpected raw diff entry: {meta!r}')
        parts = meta[1:].decode('ascii').split()
        # parts: [old_mode, new_mode, old_oid, new_oid, status]
        new_mode, new_oid, status = parts[1], parts[3], parts[4]
        if status[0] in ('R', 'C'):
            # Followed by old_path, new_path
            new_path = tokens[i + 2].decode('utf-8', 'surrogateescape')
            i += 3
        else:
            new_path = tokens[i + 1].decode('utf-8', 'surrogateescape')
            i += 2
        out.append((new_mode, new_oid, new_path))
    return out


def staged_entries(repo_root: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> list[tuple[str, int, bytes]]:
    """Return (path, staged_blob_size, content_for_scan) for staged A/C/M/R/T entries."""
    proc = subprocess.run(
        ['git', 'diff', '--cached', '--raw', '--no-abbrev', '--diff-filter=ACMRT', '-z'],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    out: list[tuple[str, int, bytes]] = []
    for mode, oid, rel in parse_raw_diff(proc.stdout):
        if mode == '160000':
            # Submodule gitlink: blob does not exist in parent object DB
            out.append((rel, 0, b''))
            continue
        sz_proc = subprocess.run(
            ['git', 'cat-file', '-s', oid],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        size = int(sz_proc.stdout.strip())
        content = b''
        if 0 < size <= max_bytes:
            blob = subprocess.run(
                ['git', 'cat-file', '-p', oid],
                cwd=repo_root,
                capture_output=True,
                check=True,
            )
            content = blob.stdout
        out.append((rel, size, content))
    return out


def scan_secret_content(content: bytes) -> list[str]:
    """Detect secret patterns in UTF-8 text blobs (skip binary blobs containing NUL)."""
    if not content or b'\x00' in content:
        return []
    text = content.decode('utf-8', 'ignore')
    hits: list[str] = []
    for pat, label in SECRET_CONTENT_PATTERNS:
        if pat.search(text):
            hits.append(label)
    return hits


def check_entries(entries: list[tuple[str, int] | tuple[str, int, bytes]], max_bytes: int = DEFAULT_MAX_BYTES) -> list[str]:
    errors: list[str] = []
    for item in entries:
        rel, size = item[0], item[1]
        content = item[2] if len(item) >= 3 else b''
        norm = rel.replace('\\', '/')
        path_exempt = any(pat.search(norm) for pat in ALLOWED_PATH_EXCEPTIONS)
        if not path_exempt:
            for pat, reason in FORBIDDEN_PATH_PATTERNS:
                if pat.search(norm):
                    errors.append(f'{norm}: 禁止対象（{reason}）')
                    break
        if size > max_bytes:
            mb = size / (1024 * 1024)
            lim_mb = max_bytes / (1024 * 1024)
            errors.append(f'{norm}: サイズ超過（{mb:.2f} MiB > 上限 {lim_mb:.1f} MiB）')
        for label in scan_secret_content(content):
            errors.append(f'{norm}: 機密情報の疑い（{label}）')
    return errors


def main(argv: list[str] | None = None) -> int:
    _ = argv
    repo_root = Path(
        subprocess.run(
            ['git', 'rev-parse', '--show-toplevel'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    max_bytes = int(os.environ.get('YGO_GIT_MAX_FILE_BYTES', str(DEFAULT_MAX_BYTES)))
    entries = staged_entries(repo_root, max_bytes=max_bytes)
    errors = check_entries(entries, max_bytes=max_bytes)
    if errors:
        print('[git-pre-commit-check] コミットを中止しました:', file=sys.stderr)
        for err in errors:
            print(f'  - {err}', file=sys.stderr)
        print('対象を git reset HEAD -- <path> で外すか、.gitignore を見直してください。', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
