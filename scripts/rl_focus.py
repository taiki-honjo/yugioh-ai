"""苦手局面の重点学習: 復習バッチの B 本のうち k 本を、必ず追加手本から引く（既定オフ。docs/focused-rehearsal-2026-12-31.md）。

設定: config の ppo_batch.extra_per_batch = k（B = rehearsal_items × 2。R8 の設定なら B = 4 で、k = 1 が「通常 3 + 追加 1」）。
  なし・0  何も差し替えない。抽選列、乱数の消費、sampler_state は従来の DemoSampler のまま
  k > 0    PPO の復習バッチごとに、通常手本から B - k 本、追加手本から k 本を、それぞれ重複ありの一様抽選で引く
通常手本 = elf_train.demo_rows(train_split)（elf_base_demos）。追加手本 = load_demos() がその後ろに足した列（elf_extra_demos など）。
repeat は、追加手本の中での相対的な出やすさとして残る。損失（バッチ内の有効ラベルの平均）と λ は変えない。
Stage 1（模倣）は PPO のバッチではないので、従来の一様抽選のまま。最初の PPO 更新から重点抽選に切り替わる。

elf_train.py は変更しない。読み込み中に呼ばれる次の 2 か所から接続する。
  rl_speedup.make_update_step      設定の検査。誤りと、接続できない設定（speedup.parallel_games なし）を学習前に止める
  rl_parallel.make_collect_segment ElfTrainer を、サンプラだけを差し替えた派生クラスに置き換える
標準ライブラリだけで読み込める（乱数器は学習側の numpy の Generator をそのまま使う）。
"""
from __future__ import annotations

import hashlib

KEY = 'extra_per_batch'


def settings(cfg: dict) -> tuple[int, int] | None:
    """run の設定 -> (B, k)。無効なら None。誤った値と書き間違いは、無効のまま進まないよう例外にする。"""
    batch = cfg.get('ppo_batch') or {}
    if KEY in cfg:
        raise ValueError(f'{KEY} は ppo_batch の中に書く')
    if unknown := sorted(k for k in batch if 'extra' in k and k != KEY):
        raise ValueError(f'ppo_batch に知らない項目がある: {unknown}（{KEY} の間違い？）')
    k = batch.get(KEY, 0)
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f'ppo_batch.{KEY} は整数で書く: {k!r}')
    size = 2 * int(batch.get('rehearsal_items', 1))  # サンプラの 1 回分は 2 本
    if not 0 <= k <= size:
        raise ValueError(f'ppo_batch.{KEY} は 0 以上 {size} 以下（復習バッチは {size} 本）: {k}')
    return (size, k) if k else None


def base_count(names: list[str], base_ids: list[str]) -> int:
    """load_demos() の列のうち、先頭に並ぶ通常手本の数。並びが想定と違えば、取り違えたまま学習しないよう例外にする。"""
    if names[:len(base_ids)] != base_ids:
        raise ValueError('手本の列の先頭が通常手本の索引と一致しないので、通常手本と追加手本を区別できない')
    return len(base_ids)


def check_pools(names: list[str], n_base: int, size: int, k: int) -> int:
    """抽選元が足りるかを調べ、追加手本の固有数（repeat の複製を除く）を返す。"""
    unique = len({x.split('#')[0] for x in names[n_base:]})
    if unique < k:
        raise ValueError(f'追加手本が足りない: ppo_batch.{KEY} = {k} に対して固有 {unique} 本')
    if k < size and not n_base:
        raise ValueError('通常手本が 0 本なので、復習バッチを作れない')
    return unique


class FocusedSampler:
    """next() は従来どおり ('demo', 2 本の番号) を返す。active になるまでは DemoSampler と同じ抽選列。
    active の間は B 本を一度に引いて queue に置き、2 本ずつ渡す（通常手本が先、追加手本が後）。"""
    def __init__(self, n_base: int, n_extra: int, size: int, k: int, rng, active: bool = False, queue=(), order_sha256: str = ''):
        self.n_base, self.n_extra, self.size, self.k = n_base, n_extra, size, k
        self.n = n_base + n_extra
        self.rng, self.active = rng, active
        self.order_sha256 = order_sha256
        self.queue = [(kind, tuple(int(i) for i in idx)) for kind, idx in queue]

    def _draw(self, low: int, high: int, count: int) -> list[int]:
        return [int(x) for x in self.rng.integers(low, high, count)] if count else []

    def next(self):
        if not self.active:
            return ('demo', tuple(self._draw(0, self.n, 2)))
        if not self.queue:
            idx = self._draw(0, self.n_base, self.size - self.k) + self._draw(self.n_base, self.n, self.k)
            self.queue = [('demo', tuple(idx[i:i + 2])) for i in range(0, self.size, 2)]
        return self.queue.pop(0)

    def pools(self) -> dict:
        out = dict(base=self.n_base, extra=self.n_extra, batch=self.size, extra_per_batch=self.k)
        if self.order_sha256:
            out['order_sha256'] = self.order_sha256
        return out

    def state(self) -> dict:
        return dict(rng=self.rng.bit_generator.state, existing_rng=None, queue=[[kind, list(idx)] for kind, idx in self.queue],
                    focus=dict(self.pools(), active=self.active))


def order_digest(seq_names: list[str]) -> str:
    return hashlib.sha256('\0'.join(seq_names).encode('utf-8')).hexdigest()[:16]


def restore(state: dict, pools: dict, rng) -> FocusedSampler:
    """state() から作り直す。focus のない state（重点学習なしで保存）は、切り替え前として扱う。"""
    rng.bit_generator.state = state['rng']
    focus = dict(state.get('focus') or dict(pools, active=False))
    active = focus.pop('active')
    if focus != pools:
        raise ValueError(f'保存時と手本の数か並びか設定が違うので、抽選を再開できない: 保存 {focus}、現在 {pools}')
    return FocusedSampler(pools['base'], pools['extra'], pools['batch'], pools['extra_per_batch'], rng, active, state['queue'],
                          pools.get('order_sha256', ''))


def check_trainer(trainer: dict) -> None:
    """trainer = elf_train のモジュール変数（それ以外から呼ばれたときは設定がないので何もしない）。"""
    cfg = trainer.get('CFG')
    if isinstance(cfg, dict) and settings(cfg) and not (cfg.get('speedup') or {}).get('parallel_games'):
        raise ValueError(f'ppo_batch.{KEY} には speedup.parallel_games が要る（接続点が scripts/rl_parallel.py にある）')


def install(trainer: dict) -> bool:
    """重点学習が有効なら trainer['ElfTrainer'] を派生クラスに置き換える。無効なら何も変えない。"""
    cfg = trainer.get('CFG')
    found = settings(cfg) if isinstance(cfg, dict) else None
    if not found:
        return False
    size, k = found
    base = getattr(trainer['ElfTrainer'], '_rl_focus_original', trainer['ElfTrainer'])
    np = trainer['np']

    class FocusedTrainer(base):
        _rl_focus_original = base

        def __init__(self, *args, **kwargs):
            try:
                super().__init__(*args, **kwargs)
                ids = [r['case_id'] for r in trainer['demo_rows'](cfg.get('train_split', 'train'))]
                n_base = base_count(self.seq_names, ids)
                unique = check_pools(self.seq_names, n_base, size, k)
                # 乱数器は、いま作られた DemoSampler（seed + 1）のものを引き継ぐ
                self.sampler = FocusedSampler(
                    n_base, len(self.seq_names) - n_base, size, k, self.sampler.rng,
                    order_sha256=order_digest(self.seq_names),
                )
            except Exception:
                trainer['ElfTrainer'] = base
                raise
            self.data_stats = dict(self.data_stats, focused_rehearsal=dict(self.sampler.pools(), extra_unique=unique))
            print('FOCUSED_REHEARSAL', self.data_stats['focused_rehearsal'], flush=True)

        def sampler_state(self):
            return self.sampler.state()

        def restore_sampler(self, state):
            return restore(state, self.sampler.pools(), np.random.default_rng())

        def update_batched(self, steps):
            self.sampler.active = True  # Stage 1 が終わり、ここから先の抽選はすべて PPO の復習バッチ
            return super().update_batched(steps)

    FocusedTrainer.__name__ = FocusedTrainer.__qualname__ = base.__name__
    trainer['ElfTrainer'] = FocusedTrainer
    return True
