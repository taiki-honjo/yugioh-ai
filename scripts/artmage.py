#!/usr/bin/env python3
"""Short entry for the default Artmage autonomous run (GPU, rocm/jax container).

  python3 scripts/artmage.py status
  python3 scripts/artmage.py start
  python3 scripts/artmage.py stop            (graceful)    python3 scripts/artmage.py stop --now   (immediate)
  python3 scripts/artmage.py resume          [--acknowledge-error]

Runs scripts/artmage_continuous_v2.py with config/artmage-continuous-gpu.json unless --config is given. It only picks
the config; the registered controller and its checks are unchanged (this file is not part of any run's registration).
The CPU run stays on scripts/artmage_continuous.py (v1) with config/artmage-continuous.json.
"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / 'config/artmage-continuous-gpu.json'

args = sys.argv[1:]
if not args or args[0] in ('-h', '--help'):
    print(__doc__)
    sys.exit(0)
if not any(a == '--config' or a.startswith('--config=') for a in args):
    args += ['--config', str(DEFAULT)]
os.execv(sys.executable, [sys.executable, '-B', str(HERE / 'artmage_continuous_v2.py')] + args)
