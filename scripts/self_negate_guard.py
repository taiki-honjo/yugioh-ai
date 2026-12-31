#!/usr/bin/env python3
"""全デッキ共通の「無意味な自陣無効化」ガード。自分の発動へ自分の無効をチェーンする手を、対局中の選択肢から外す。

判定は scripts/disruption_audit.py の self_negate と同じ関数（self_negate_mode）を使う。標準ライブラリだけで動く。
既定は無効。環境変数 YGO_SELF_NEGATE_GUARD で有効にする（docs/self-negate-guard-2026-12-31.md）:
  なし・空・0・off   無効（従来と同じ動作）
  learner            学習側（評価では candidate）の手だけに使う
  all                相手役の手にも使う

外さない手（迷うものは許可する）:
  ・チェーンの一番上が相手の発動、またはチェーンなし
  ・追加の有利効果がある無効（監査の mode='benefit'。ドラグーン③など）と、監査が無効札と数えない効果（無死虫団の補給兵など）
  ・パス（Cancel）が選択肢にない強制発動

使い方:
  guard = SelfNegateGuard()                      # カード DB がなければ例外
  guard.blocked(snap)                            # 外す選択肢の番号
  guard.mask(snap)                               # 選択肢ごとの True（選べる）/ False
  guard.choose(snap, idx, logits)                # idx が外す手なら、残りで最大の手。logits がなければパス
  guard.choose(snap, idx, logits, u=乱数)        # 同じく、残りの確率分布から選び直す（学習のサンプリング用）
snap はエンジンの benchmark_snapshot()（to_play・message・public_chain・actions を使う）。
"""
from __future__ import annotations

import collections
import functools
import math
import os
import re
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from disruption_audit import CardDB, self_negate_mode, step_from_snapshot  # noqa: E402

ENV = 'YGO_SELF_NEGATE_GUARD'
SCOPES = ('learner', 'all')


class SelfNegateGuard:
    def __init__(self, db: Optional[CardDB] = None, scope: str = 'learner'):
        if scope not in SCOPES:
            raise ValueError(f'{ENV} は {" / ".join(SCOPES)}（無効は空か 0）: {scope!r}')
        self.db, self.scope = db or CardDB.default(), scope
        if not self.db.desc:  # 文面がないと、追加効果のある無効まで外してしまう
            raise FileNotFoundError('自陣無効化ガードにはカード DB が必要（YGO_CDB か YGO_ASSET_ROOT を確認する）')
        if not any(re.search(r'[ぁ-んァ-ヶ]', t) for t in self.db.desc.values()):
            raise ValueError('自陣無効化ガードには日本語のカード DB が必要（英語版等では追加効果の判定ができない）')

    def covers(self, role: str) -> bool:
        return self.scope == 'all' or role in ('learner', 'candidate')

    def blocked(self, snap: dict) -> List[int]:
        """外す選択肢の番号。空でなければ、パスは必ず残っている。"""
        player, chain, acts = int(snap['to_play']), snap.get('public_chain') or (), snap['actions']
        if not chain or int(chain[-1]['player']) != player or not any(a['act'] == 'Cancel' for a in acts):
            return []
        light = dict(snap, cards=())  # 自爆無効の判定に盤面は要らない
        return [i for i, a in enumerate(acts) if self_negate_mode(step_from_snapshot(light, a, i, player), self.db) == '']

    def mask(self, snap: dict) -> List[bool]:
        bad = set(self.blocked(snap))
        return [i not in bad for i in range(len(snap['actions']))]

    def choose(self, snap: dict, idx: int, logits: Optional[Sequence[float]] = None, u: Optional[float] = None) -> int:
        """idx が外す手でなければそのまま返す。u は [0, 1) の一様乱数で、渡すと残りの手から確率的に選び直す。"""
        bad = self.blocked(snap)
        if idx not in bad:
            return idx
        rest = [i for i in range(len(snap['actions'])) if i not in bad]
        xs = [] if logits is None else [float(logits[i]) for i in rest]
        if not xs or not all(map(math.isfinite, xs)):
            return next(i for i in rest if snap['actions'][i]['act'] == 'Cancel')
        top = max(xs)
        if u is None:
            return rest[xs.index(top)]
        ps = [math.exp(x - top) for x in xs]
        left = u * sum(ps)
        for i, p in zip(rest, ps):
            left -= p
            if left < 0:
                return i
        return rest[-1]

    def apply(self, role: str, info: dict, snapshot: Callable[[], dict], idx: int, logits=None, u: Optional[float] = None) -> int:
        """学習・評価の接続点用。一番上のチェーンが手番側の発動のときだけ snapshot() を呼ぶ。"""
        if not self.covers(role) or int(info['public_chain_length'][0]) == 0 or int(info['public_chain_player'][0]) != int(info['to_play'][0]):
            return idx
        return self.choose(snapshot(), idx, logits, u)


@functools.lru_cache(maxsize=None)
def _load(scope: str) -> SelfNegateGuard:
    guard = SelfNegateGuard(scope=scope)
    print(f'SELF_NEGATE_GUARD scope={scope} cdb={guard.db.path}', flush=True)
    return guard


def from_env() -> Optional[SelfNegateGuard]:
    """環境変数で有効にされていればガード、なければ None。値の誤りは、無効のまま進まないよう例外にする。"""
    scope = os.environ.get(ENV, '').strip().lower()
    return None if scope in ('', '0', 'off') else _load(scope)


class _GuardedPolicy:
    def __init__(self, inner, role: str, guard: SelfNegateGuard, snap_fn: Callable[[], dict], counter: collections.Counter):
        self._inner = inner
        self._role = role
        self._guard = guard
        self._snap_fn = snap_fn
        self._counter = counter

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def reset(self):
        return self._inner.reset()

    def act(self, obs, info):
        raw = int(self._inner.act(obs, info))
        idx = self._guard.apply(
            self._role, info, self._snap_fn, raw,
            getattr(getattr(self._inner, 'base', None), 'logits', None),
        )
        if idx != raw:
            self._counter[self._role] += 1
        return idx


def wrap_battle(battle_fn, guard: Optional[SelfNegateGuard] = None):
    """artmage_rl_backend_v2.battle を本体無改変のままラップし、有効時のみ自陣無効化ガードを適用する。"""
    if getattr(battle_fn, '_self_negate_wrapped', False):
        return battle_fn

    @functools.wraps(battle_fn)
    def wrapped(C, policies, seed, cand_seat, name, max_decisions, native_timeout):
        g = guard if guard is not None else from_env()
        if g is None:
            return battle_fn(C, policies, seed, cand_seat, name, max_decisions, native_timeout)
        guarded = collections.Counter()
        snap_fn = C.E.v.native.benchmark_snapshot
        wrapped_policies = {
            role: _GuardedPolicy(pol, role, g, snap_fn, guarded)
            for role, pol in policies.items()
        }
        res = battle_fn(C, wrapped_policies, seed, cand_seat, name, max_decisions, native_timeout)
        if isinstance(res, dict):
            res['self_negate_guard'] = dict(scope=g.scope, replaced=dict(guarded))
        return res

    wrapped._self_negate_wrapped = True
    return wrapped


def make_safe_ppo_loss(M):
    """rlt_model.py 本体のハッシュを保ったまま、mask==0 行の exp オーバーフロー（NaN）を防ぐ PPO 損失関数。"""
    import jax
    import jax.numpy as jnp

    def ppo_loss(params, batch_stats, chunk):
        logits, values = M.unroll(params, batch_stats, chunk['init_state'], chunk, chunk['first'])
        logp = jax.nn.log_softmax(logits, -1)
        old_logp = jax.nn.log_softmax(chunk['old_logits'], -1)
        mask = chunk['mask']
        a = chunk['actions'][..., None]
        log_ratio = jnp.where(
            mask > 0,
            jnp.take_along_axis(logp, a, -1)[..., 0] - jnp.take_along_axis(old_logp, a, -1)[..., 0],
            0.0,
        )
        ratio = jnp.exp(log_ratio)
        adv = jax.lax.stop_gradient(chunk['advantages'])
        cfg = M.CONFIG
        clipped = jnp.fmin(ratio * adv, jnp.clip(ratio, 1 - cfg['clip_coef'], 1 + cfg['clip_coef']) * adv)
        clipped = jnp.where(adv >= 0, clipped, jnp.fmax(clipped, cfg['dual_clip_coef'] * adv))
        pg = -clipped
        v = M.value_loss(values, chunk['targets'])
        p = jnp.exp(logp)
        ent = -jnp.sum(jnp.where(p > 0, p * logp, 0.0), -1)
        approx_kl = (ratio - 1) - log_ratio
        n = jnp.maximum(jnp.sum(mask), 1.0)
        pg, v, ent, kl = [jnp.sum(x * mask) / n for x in (pg, v, ent, approx_kl)]
        loss = pg - cfg['ent_coef'] * ent + cfg['vf_coef'] * v
        return loss, dict(
            pg=pg, v=v, ent=ent, approx_kl=kl, steps=jnp.sum(mask),
            clipfrac=jnp.sum((jnp.abs(ratio - 1) > cfg['clip_coef']) * mask) / n,
        )

    ppo_loss._self_negate_safe = True
    return ppo_loss
