"""更新 1 回の GPU 計算から余白を省く（2026-12-31、docs/rehearsal-speedup-2026-12-31.md）。

opt-in: 学習の config の speedup.compact_update。キーがなければ rl_speedup は何も差し替えない（従来と同じ計算）。

  "compact_update": {"ppo_steps": [160], "reh_steps": [384], "actions": [32], "cards": [128], "ids": [512]}

elf_train の更新は、[T, B] の全マス（余白を含む）× カード 160 行・行動 128 行を計算していた。Round 8 の実データでは、復習は
512 マスのうち実手が平均 335、行動は 128 行のうち最大 24 行しか使っていない。ここでは同じパラメータの同じ関数を、次の形で計算する。
  1. steps   : 最後の損失対象より後ろの手（LSTM は因果的なので損失に影響しない）を除き、残りだけを 1 列に並べて、エンコーダ・
               actor・critic・chain head を通す。LSTM だけは元の [T, B] に戻して走査する（状態の持ち越しと first は従来どおり）。
  2. actions : 全手で空の後ろの行動行を切る（空の行はマスクされ、確率 0・勾配 0）。
  3. ids     : カード ID の埋め込み（20001 x 1024）は直後に必ず線形層を通るので、バッチに出る ID の行だけを線形層に通してから
               配る。カードごとに 1024 次元を並べて埋め込み表へ足し戻す処理がなくなる。
  4. cards   : 全手で空の後ろのカード行はどれも同じ入力で、位置の情報もないため、エンコーダの中でずっと同じ値になる。1 行に
               まとめ、attention の重みに log(行数) を足す（softmax の中で行数倍）。card_mask を使うモデルでは使わない。
数式の上では値も勾配も同じ。足す順番とバッチの形が変わるので、浮動小数の丸めの差は出る（ビット一致ではない）。

各リストは形の候補（小さい順）。収まらないときは元の大きさを使う。形の組ごとにコンパイルが 1 回増えるので、候補は少なくする。
モデルのコード（ygoai・rlt_model・fast_unroll）は変えない。flax の intercept_methods で、呼び出しの境目の配列だけを差し替える。
"""
import contextlib
import threading

KEYS = ('ppo_steps', 'reh_steps', 'actions', 'cards', 'ids')
GRID = 'compact_grid'  # この鍵があるバッチだけを、詰めた形として扱う


def parse(opt):
    """config の値を検査する。None / false → None。"""
    if opt is None or opt is False:
        return None
    if not isinstance(opt, dict):
        raise ValueError(f'speedup.compact_update は辞書で書く: {opt!r}')
    if unknown := sorted(set(opt) - set(KEYS)):
        raise ValueError(f'speedup.compact_update に知らないキー {unknown}')
    out = {}
    for k in KEYS:
        v = opt.get(k, [])
        if not isinstance(v, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in v) or v != sorted(set(v)):
            raise ValueError(f'speedup.compact_update.{k} は 1 以上の整数の昇順リスト: {v!r}')
        out[k] = v
    if out['cards'] and out['cards'][0] < 2:
        raise ValueError('speedup.compact_update.cards は 2 以上')
    return out


def fit(n, sizes, full):
    """n が収まる最小の候補。なければ full。"""
    return next((s for s in sizes if n <= s < full), full)


# ------------------------------------------------------------------ ホスト側: バッチを詰める（numpy）
def used_rows(filled):
    """[N, R] の真偽 → どの手でも、これより後ろの行はすべて偽になる行数。"""
    import numpy as np
    hit = np.flatnonzero(filled.any(0))
    return int(hit[-1]) + 1 if len(hit) else 0


def compact(batch, opt, n_ids):
    """chunk_arrays / stack_chunks / reh_seqs の出力（時間が先頭の [T, B, ...]）→ 詰めたバッチ。

    手ごとの配列は [N, 1, ...]。[T, B] のまま残すのは first と、詰めた手への番号 compact_grid（余白は 0。出力は使わない）。
    compact_pos は詰めた手から T * B への番号。損失は mask / loss の付いた手だけの和なので、呼び出し側の式は変わらない。"""
    import numpy as np
    weight = 'mask' if 'mask' in batch else 'loss'
    w = np.asarray(batch[weight])
    T, B = w.shape
    # 列ごとに、最後の損失対象の手まで残す
    keep = np.flip(np.maximum.accumulate(np.flip(w != 0, 0), 0), 0)
    pos = np.flatnonzero(keep.reshape(-1))
    n = len(pos)
    N = fit(max(n, 1), opt['ppo_steps' if weight == 'mask' else 'reh_steps'], T * B)
    grid = np.zeros(T * B, np.int32)
    grid[pos] = np.arange(n, dtype=np.int32)
    pos = np.concatenate([pos, np.full(N - n, pos[0] if n else 0)]).astype(np.int32)
    out = {}
    for k, v in batch.items():
        if k in ('init_state', 'ref_init_state', 'first', 'source'):
            out[k] = v
        else:
            v = np.asarray(v)
            out[k] = v.reshape((T * B,) + v.shape[2:])[pos][:, None]
    out[weight][n:] = 0
    out[GRID], out['compact_pos'] = grid.reshape(T, B), pos

    # 行動の行: 空でない行（message != 0）と、選んだ行がすべて収まる大きさ
    act = out['actions_'][:, 0]
    chosen = out['actions' if weight == 'mask' else 'labels']
    R = act.shape[1]
    A = fit(max(used_rows(act[..., 3] != 0), int(chosen.max()) + 1), opt['actions'], R)
    for k in ('actions_', 'old_logits', 'ref_logits'):
        if k in out and A < R:
            out[k] = out[k][:, :, :A]
    act = out['actions_'][:, 0]

    # カードの行: 最後の 1 行 = 残りの空の行の代表。行動が指すカード（1 始まり）は代表より前か代表自身まで
    cards = out['cards_'][:, 0]
    R = cards.shape[1]
    C = fit(max(used_rows(cards.any(-1)), int(act[..., 0].max())) + 1, opt['cards'], R)
    if C < R:
        out['cards_'], cards = out['cards_'][:, :, :C], cards[:, :C]
        out['compact_empty'] = np.float32(R - C + 1)

    # バッチに出るカード ID
    if opt['ids']:
        seen = np.zeros(65536, bool)
        h = out['h_actions_'][:, 0]
        for x in (cards[..., :2], h[..., 1:3], act[..., 1:3]):
            seen[x[..., 0].astype(np.int32) * 256 + x[..., 1]] = True
        ids = np.flatnonzero(seen)
        if ids[-1] >= n_ids:
            raise ValueError(f'カード ID {ids[-1]} が埋め込み表（{n_ids} 行）の外')
        U = fit(len(ids), opt['ids'], n_ids)
        if U < n_ids:
            remap = np.zeros(n_ids, np.int32)
            remap[ids] = np.arange(len(ids), dtype=np.int32)
            out['compact_ids'] = np.concatenate([ids, np.zeros(U - len(ids), ids.dtype)]).astype(np.int32)
            out['compact_remap'] = remap
    return out


# ------------------------------------------------------------------ モデル側: 呼び出しの境目だけを差し替える
class IdRows:
    """埋め込み表をまだ引いていないカード ID（線形層に渡すまでの入れ物）。"""

    def __init__(self, table, ids):
        self.table, self.ids = table, ids


_BIAS_LOCK = threading.Lock()
_BIAS_TLS = threading.local()


def _install_bias_dispatcher(module):
    """module.dot_product_attention を一度だけスレッドローカル参照ラッパーへ差し替える（並行安全）。"""
    with _BIAS_LOCK:
        fn = module.dot_product_attention
        if getattr(fn, '_rl_compact_dispatcher', False):
            return
        original = fn
        key = id(module)

        def dispatched(*args, **kwargs):
            stacks = getattr(_BIAS_TLS, 'stacks', None)
            stack = stacks.get(key) if stacks else None
            if not stack:
                return original(*args, **kwargs)
            bias = stack[-1]
            if len(args) != 3 or kwargs.get('mask') is not None or 'bias' in kwargs:
                raise RuntimeError('カードの attention にマスクか bias がある（card_mask のモデルでは cards を使えない）')
            return original(*args, bias=bias, **kwargs)

        dispatched._rl_compact_dispatcher = True
        dispatched._rl_compact_original = original
        module.dot_product_attention = dispatched


@contextlib.contextmanager
def attention_bias(module, bias):
    """このスレッドのブロック内で作る attention のうち、マスクのないもの（カード同士）に bias を足す（トレース中だけ効く）。"""
    _install_bias_dispatcher(module)
    stacks = getattr(_BIAS_TLS, 'stacks', None)
    if stacks is None:
        stacks = _BIAS_TLS.stacks = {}
    stack = stacks.setdefault(id(module), [])
    stack.append(bias)
    try:
        yield
    finally:
        stack.pop()


def interceptor(steps, n_ids):
    import sys

    import flax.linen as nn
    import jax.numpy as jnp
    grid, pos = steps[GRID].reshape(-1), steps['compact_pos']
    count = dict(embed=0, dense=0, encoder=0, head=0, cards=0)

    def fn(next_fun, args, kwargs, context):
        m, name = context.module, type(context.module).__name__
        if context.method_name != '__call__':
            return next_fun(*args, **kwargs)
        if 'compact_ids' in steps:
            if isinstance(m, nn.Embed) and m.num_embeddings == n_ids:
                count['embed'] += 1
                return IdRows(m.embedding, args[0])
            if isinstance(m, nn.Dense) and isinstance(args[0], IdRows):
                count['dense'] += 1
                rows = next_fun(jnp.take(args[0].table, steps['compact_ids'], axis=0), *args[1:], **kwargs)
                return jnp.take(rows, jnp.take(steps['compact_remap'], args[0].ids, axis=0), axis=0)
        if name == 'Encoder':  # f_state を LSTM の [T * B] に並べ直す
            count['encoder'] += 1
            f_actions, f_state, *rest = next_fun(*args, **kwargs)
            return (f_actions, jnp.take(f_state, grid, axis=0), *rest)
        if name in ('FiLMActor', 'Actor', 'Critic'):  # LSTM の出力から、詰めた手だけを取り出す
            count['head'] += 1
            return next_fun(jnp.take(args[0], pos, axis=0), *args[1:], **kwargs)
        # カードの transformer は、カードの行数 + 1（先頭の g_card）の列を受け取り、マスクを受け取らない
        if 'compact_empty' in steps and name == 'LlamaEncoderLayer' and not m.rope and len(args) == 1 and kwargs.get('src_key_padding_mask') is None:
            count['cards'] += 1
            rows = args[0].shape[1]
            if rows != steps['cards_'].shape[2] + 1:
                raise RuntimeError(f'カードの列の長さが想定と違う: {args[0].shape}')
            bias = jnp.zeros((1, 1, 1, rows), args[0].dtype).at[..., -1].set(jnp.log(steps['compact_empty']))
            with attention_bias(sys.modules[type(m).__module__], bias):
                return next_fun(*args, **kwargs)
        return next_fun(*args, **kwargs)
    return fn, count


def make_unroll(M):
    """M.unroll と同じ引数。詰めたバッチ（compact_grid がある）だけを新しい計算に通し、それ以外は元の関数を呼ぶ。"""
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    AGENT, HEAD, OBS_KEYS, original = M.AGENT, M.HEAD, M.OBS_KEYS, M.unroll
    n_ids, layers = table_rows(M), AGENT.num_layers

    def unroll(params, batch_stats, state, steps, first=None):
        if GRID not in steps:
            return original(params, batch_stats, state, steps, first)
        T, B = steps[GRID].shape
        first = jnp.zeros((T, B), bool) if first is None else first
        # 復習は列数 1 の零状態で呼ばれる（labels が [N, 1] のため）
        state = jax.tree.map(lambda s: jnp.where(first[0][:, None], 0.0, jnp.broadcast_to(s, (B, s.shape[-1]))), state)
        done = jnp.concatenate([first[1:], jnp.zeros((1, B), bool)], 0).reshape(-1)
        x = {k: steps[k][:, 0] for k in OBS_KEYS}
        x['mask_'] = None
        fn, count = interceptor(steps, n_ids)
        with nn.intercept_methods(fn):
            _, logits, value, _ = AGENT.apply({'params': params['base'], 'batch_stats': batch_stats}, x, state, done=done)
        ids = 3 * ('compact_ids' in steps)  # カード・履歴・行動
        want = dict(embed=ids, dense=ids, encoder=1, head=2, cards=layers * ('compact_empty' in steps))
        if count != want:
            raise RuntimeError(f'モデルの構造が想定と違う: 差し替えた回数 {count}、想定 {want}')
        logits = logits + HEAD.apply({'params': params['head']}, steps['chain'][:, 0], x['actions_'])
        return logits[:, None], value[..., 0][:, None]
    unroll.compact_original = original
    return unroll


def table_rows(M):
    shape = M.AGENT.embedding_shape
    return 1 + (shape if isinstance(shape, int) else shape[0])


# ------------------------------------------------------------------ 学習側への接続
def install(M, trainer):
    """trainer = 学習モジュール（elf_train）の globals。config に speedup.compact_update があれば、M.unroll と RT.to_device を差し替える。

    RT.to_device は更新の直前に、PPO のチャンクと復習のバッチを GPU へ送る関数。詰めるのは、PPO のチャンク（mask と init_state を持つ）と
    更新用の復習（reh_seqs の付ける source を持つ）だけ。[T, B] の出力を読む demo_accuracy などのバッチはそのまま送る。
    2 回目以降の呼び出しは何もしない。→ 有効か。"""
    opt = parse(((trainer.get('CFG') or {}).get('speedup') or {}).get('compact_update'))
    if opt is None:
        return False
    if (trainer['CFG'].get('imitation') or {}).get('distill'):
        raise ValueError('speedup.compact_update は imitation.distill と同時に使えない（collect_distill が参照の logits を [T, B] で保存する）')
    RT = trainer['RT']
    if hasattr(M.unroll, 'compact_original'):
        return True
    M.unroll = make_unroll(M)
    n_ids, original = table_rows(M), RT.to_device

    def to_device(jnp, tree):
        if isinstance(tree, dict) and (('mask' in tree and 'init_state' in tree) or 'source' in tree):
            tree = compact(tree, opt, n_ids)
        return original(jnp, tree)
    RT.to_device = to_device
    return True
