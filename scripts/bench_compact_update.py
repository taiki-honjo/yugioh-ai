"""speedup.compact_update（scripts/rl_compact.py）の前後比較。実物の ElfTrainer.update_batched を、終わった学習の更新ログどおりに動かす。

  WORK=<W> GPU=1 CPUS=6 MEM=12G ENGINE_DECKS=<学習と同じ> scripts/docker/train_container.sh \
      <リポジトリ>/scripts/bench_compact_update.py <run-dir>/log.jsonl <W> before|after|compare [更新数]

  <run-dir> = 終わった学習の実行フォルダ（config.json・segments/*/minibatches.jsonl・checkpoints を読むだけ）。学習前ゲートは
  引数のフォルダを「これから学習する設定」とみなすため、フォルダではなく中のファイルを渡す。このベンチは学習を起動しない。
  before / after は <W>/bench-<名前>.json と、1 更新後の勾配・最後の重みを残す。compare（CPU でよい）が前後を比べる。
復習の列・PPO のチャンク長はログのまま。PPO の観測は手本の手で代用する（学習中の手は残っていない。行動数・カード数の分布は近い）。
今の重み = 最後のチェックポイント、アンカーの参照 = 学習の開始モデル。学習・保存・config の変更はしない。
対象は、ログの更新から等間隔に選んだ、PPO のチャンクが 16 手より長く、復習の列が 128 手以下で合計 416 手以下のもの（形を絞って
コンパイルを減らすため。Round 8 では全体の約 8 割）。1 形状の初回コンパイルは数分かかる。各形状の最初の 2 回は時間に入れない。
"""
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
MAIN = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')
AFTER = dict(ppo_steps=[176], reh_steps=[416, 560], actions=[32], cards=[128], ids=[512])


def compare(work):
    import numpy as np
    a, b = (json.loads((work / f'bench-{k}.json').read_text()) for k in ('before', 'after'))
    assert a['updates'] == b['updates']
    for k in ('total', 'update_prep', 'update_step', 'update_fetch'):
        x, y = a['ms'][k], b['ms'][k]
        print(f'{k:13s} {x:8.1f} -> {y:8.1f} ms/更新  {100 * (y / x - 1):+.1f}%')
    with np.load(work / 'bench-before.npz') as za, np.load(work / 'bench-after.npz') as zb:
        assert set(za.files) == set(zb.files)
        for part, title in (('repeat', '同じ計算の 2 回目（前どうし）の勾配'), ('grad', '1 更新目の勾配（クリップ後）'), ('last', '最後の重みの変化')):
            keys = [k for k in za.files if k.startswith(part + '/')]
            other = za if part == 'repeat' else zb
            pairs = [(za[k.replace('repeat/', 'grad/')], other[k]) for k in keys]
            print(f'{title}: max_abs_diff {max(float(np.abs(x - y).max()) for x, y in pairs):.3e}、最大値 {max(float(np.abs(x).max()) for x, _ in pairs):.3e}、'
                  f'相対 L2 {(sum(float(((x - y).astype(np.float64) ** 2).sum()) for x, y in pairs) / sum(float((x.astype(np.float64) ** 2).sum()) for x, _ in pairs)) ** .5:.3e}')
    for i in (0, len(a['rows']) - 1):
        diff = {k: abs(a['rows'][i][k] - b['rows'][i][k]) for k in a['rows'][i]}
        worst = max(diff, key=diff.get)
        print(f'{i + 1} 更新目のメトリクス: 損失の差 {diff["loss"]:.2e}、最大の差 {worst} {diff[worst]:.2e}（値 {a["rows"][i][worst]:.4g}）')


def main(run, work, variant, count):
    cfg = json.loads((run / 'config.json').read_text())
    cfg['rl']['max_decisions'] = 0  # 評価だけの設定（学習はしない）
    if variant == 'after':
        cfg['speedup'].update(compact_update=AFTER, ppo_buckets=[32])
        del cfg['speedup']['reh_buckets']  # LSTM の長さは手本の最大 1 種類
    folder = work / f'bench-cfg-{variant}'
    folder.mkdir(exist_ok=True)
    (folder / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1))
    sys.argv = [sys.argv[0], str(folder)]
    sys.path.insert(0, str(HERE))
    import rl_speedup as SP  # elf_train より先に、この作業ツリーの版を読み込む
    import rl_anchor  # noqa: F401
    sys.path.insert(0, str(MAIN / 'experiments/elfnotes-rl-20261114/code'))
    import elf_train as T
    assert Path(T.SP.__file__).parent == HERE and hasattr(T.M.unroll, 'compact_original') == (variant == 'after')
    jax, np = T.jax, T.np
    ck = sorted((run / 'checkpoints').glob('*-s*'))[-1]
    files = json.loads((ck / 'manifest.json').read_text())['files']
    spec = {f'{k}{s}': v for k, n in (('base', 'base.flax_model'), ('head', 'chain-head.flax_model'))
            for s, v in (('', os.path.relpath(ck / n, MAIN)), ('_sha256', files[n]))}
    H = T.ElfTrainer(T.Ctx(), T.load_model(spec), T.TRAIN_SEED, cfg['ppo']['learning_rate'])
    H.set_anchor(T.load_model(cfg['start']))

    index = {n: i for i, n in enumerate(H.seq_names)}
    logged = [json.loads(x) for p in sorted((run / 'segments').glob('*/minibatches.jsonl')) for x in p.open()]
    length = lambda name: len(H.seqs[index[name]]['labels'])
    logged = [r for r in logged if max(s[2] for s in r['src']) > 16 and r['reh_context_steps'] <= 416 and max(map(length, r['rehearsal'])) <= 128]
    logged = logged[::len(logged) // count][:count]
    rng = np.random.default_rng(20261231)

    def part(n):
        s = H.seqs[int(rng.integers(len(H.seqs)))]
        L = len(s['labels'])
        a, out = int(rng.integers(0, max(1, L - n))), []
        for i in (min(a + t, L - 1) for t in range(n)):
            legal = s['actions_'][i, :, 3] != 0
            out.append(dict(obs={k: s[k][i] for k in T.M.OBS_KEYS}, chain=s['chain'][i], action=int(s['labels'][i]),
                            logits=np.where(legal, rng.normal(size=128), np.finfo(np.float32).min).astype(np.float32),
                            controlled=bool(rng.random() < 0.12), first=i == 0 and not out,
                            pre_state=tuple(rng.normal(0, 0.1, (1, 512)).astype(np.float32) for _ in range(2)),
                            advantage=float(rng.normal()), target=float(rng.normal())))
        return out
    start, opt0 = H.params, H.opt_state
    seen, times, rows, arrays = {}, [], [], {}

    def names(tree, prefix):
        return {prefix + jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_flatten_with_path(jax.device_get(tree))[0]}

    def gradient():
        """Adam の 1 次モーメント（1 更新後）= 0.1 x クリップ後の勾配。"""
        adam = [x for x in jax.tree.leaves(H.opt_state, is_leaf=lambda x: hasattr(x, 'mu')) if hasattr(x, 'mu')]
        return jax.tree.map(lambda x: x * 10, adam[0].mu)

    def update(parts, r):
        pairs = iter([('demo', tuple(index[x] for x in r['rehearsal'][i:i + 2])) for i in range(0, len(r['rehearsal']), 2)])
        H.sampler.next = lambda: next(pairs)
        H.ppo_queue, H.ppo_src = list(parts), [[0, 0, len(p), 0] for p in parts]
        before, t = dict(SP.TIMES), time.perf_counter()
        got = H.update_batched([])
        ms = {k: 1e3 * (SP.TIMES[k] - before.get(k, 0)) for k in ('update_prep', 'update_step', 'update_fetch')}
        assert len(got) == 1 and got[0]['rehearsal'] == r['rehearsal']
        return dict(ms, total=1e3 * (time.perf_counter() - t)), got[0]

    for i, r in enumerate(logged):
        parts = [part(s[2]) for s in r['src']]
        if i == 0:
            t = time.perf_counter()
            update(parts, r)
            print('最初の更新（コンパイルを含む）', round(time.perf_counter() - t, 1), '秒', flush=True)
            arrays.update(names(gradient(), 'repeat/'))
            H.params, H.opt_state = start, opt0
        ms, m = update(parts, r)
        if i == 0:
            arrays.update(names(gradient(), 'grad/'))
        shape = (sum(s[2] for s in r['src']) <= 176) if variant == 'after' else True
        seen[shape] = seen.get(shape, 0) + 1
        if seen[shape] > 2:
            times.append(ms)
        rows.append({k: v for k, v in m.items() if isinstance(v, float)})
    assert not H.notfinite()['total_notfinite']
    arrays.update(names(jax.tree.map(lambda a, b: a - b, H.params, start), 'last/'))
    np.savez(work / f'bench-{variant}.npz', **arrays)
    mean = {k: round(sum(t[k] for t in times) / len(times), 2) for k in times[0]}
    (work / f'bench-{variant}.json').write_text(json.dumps(dict(ms=mean, timed=len(times), updates=len(rows), rows=rows, device=str(jax.devices()[0]))))
    print(variant, len(times), '更新の平均 ms', mean, 'デバイスメモリの最大 MiB', (jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use', 0) >> 20, flush=True)


if __name__ == '__main__':
    RUN, WORK, VARIANT = Path(sys.argv[1]).resolve().parent, Path(sys.argv[2]).resolve(), sys.argv[3]
    if VARIANT == 'compare':
        compare(WORK)
    else:
        main(RUN, WORK, VARIANT, int(sys.argv[4]) if len(sys.argv) > 4 else 40)
