"""自陣無効化ガード（scripts/self_negate_guard.py）のアリーナ側の接続。標準ライブラリだけで動く。

判定・選び直し・環境変数 YGO_SELF_NEGATE_GUARD の読み方は、学習・評価と同じ部品をそのまま使う（ここでは再実装しない）。
  なし・空・0・off   無効（既定）
  learner / all      有効。アリーナには学習側・相手役の区別がないので、どちらも両席の AI に効く
それ以外の値や、日本語のカード DB がない・英語版のときは例外にして、無効のまま起動しないようにする。
人間が選ぶ手は制限しない（推奨手だけが変わる）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_SCRIPTS = str(Path(__file__).resolve().parent.parent / "scripts")
_path = list(sys.path)
sys.path.insert(0, _SCRIPTS)
try:
    import self_negate_guard  # noqa: E402
finally:
    sys.path[:] = _path  # scripts/ の名前（verify など）がアリーナの import に混ざらないようにする

ENV = self_negate_guard.ENV
from_env = self_negate_guard.from_env


def recommend(guard, snapshot: Dict[str, Any], idx: int, logits=None) -> Tuple[int, bool]:
    """(AI の手, ガードが差し替えたか)。差し替え先は残りで logits が最大の手、logits がないか有限でなければパス。"""
    if guard is None or not snapshot.get("actions"):
        return idx, False
    allowed = guard.choose(snapshot, idx, logits)
    return allowed, allowed != idx


def status(guard, replaced: Optional[Dict[int, int]] = None, viewer: Optional[int] = None) -> Dict[str, Any]:
    """API・起動ログ用の状態。replaced は席ごとの作動回数。

    viewer を渡すと（相手の情報を隠す対局）、相手席の回数は None にする。回数だけでも、相手の手札に無効札があると分かるため。"""
    out: Dict[str, Any] = {"enabled": guard is not None}
    if guard is not None:
        out.update(scope=guard.scope, cdb=Path(guard.db.path).name)
        if replaced is not None:
            out["replaced"] = {str(p): n if viewer is None or p == viewer else None for p, n in sorted(replaced.items())}
    return out
