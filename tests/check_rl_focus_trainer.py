"""重点学習（scripts/rl_focus.py）を、実物の elf_train.ElfTrainer・R8 の設定・実物の手本で確かめる（CPU。学習の run は作らない）。

  WORK=<リポジトリ内の書き込み先> GPU=0 CPUS=4 MEM=8000M NAME=check-focus scripts/docker/train_container.sh <リポジトリ>/tests/check_rl_focus_trainer.py

設定なし（off）・0（zero）・1（on）を別プロセスで動かして照合する。elf_train.py はメイン作業ツリーの実物（無改変）を読み、
scripts/ の rl_focus・rl_speedup・rl_parallel だけをこのツリーのものにする。off は比較用に、メイン作業ツリーのものも動かす（main）。
手本は軽くするため、通常手本を validation の 32 本、追加手本を先頭 4 フォルダにする。PPO の手は手本の観測から作る（アンカーなし）。
手本の列は先頭 16 手、PPO のチャンクも 16 手に切る（元の長さでは MEM=8000M でもメモリ不足になった）。
"""
import hashlib
import importlib
import json
from pathlib import Path
import resource
import subprocess
import sys

HERE = Path(__file__).resolve()
MAIN = Path('/home/ubuntu/Documents/Codex/2026-11-12/https-github-com-taiki-honjo-yugioh/.yugioh-ai')  # elf_train.py の REPO
R8 = MAIN / 'experiments/yummy-map40b-20261223/train_map40b/run-r8-full'
OUT = Path.cwd() / 'focus-check'
NAMES = ('main', 'off', 'zero', 'on')


def compare():
    r = {}
    for name in NAMES:
        subprocess.run([sys.executable, '-B', str(HERE), name], check=True)
        r[name] = json.loads((OUT / f'{name}.json').read_text())
    on = r['on']
    counts = [(len(x['rehearsal']), sum(n in on['extra_names'] for n in x['rehearsal'])) for x in on['rows']]
    checks = {
        '設定なし・0 は、抽選・重み・Adam・メトリクス・sampler.json がメイン作業ツリーの版と一致': all(
            r[k][x] == r['main'][x] for k in ('off', 'zero') for x in ('rows', 'params', 'opt', 'sampler', 'class_replaced')),
        '1 は全更新で 4 本中 1 本が追加手本': set(counts) == {(4, 1)},
        '1 の sampler.json に切り替え済みの状態が残る': on['sampler']['focus'] == dict(base=on['base'], extra=on['extra'], batch=4, extra_per_batch=1, active=True),
        '全条件でチェックポイント検査に合格（sampler_next12_equal を含む）': all(x['verify']['ok'] and x['verify']['sampler_next12_equal'] for x in r.values()),
        '保存した sampler.json からの再開で、続きの抽選が一致': all(x['resume_equal'] for x in r.values()),
        '損失が有限で、NaN の更新がない': all(x['finite'] for x in r.values()),
    }
    for text, ok in checks.items():
        print('PASS' if ok else 'FAIL', text)
    print('最大メモリ MiB', max(x['rss_mib'] for x in r.values()))
    print('手本', on['base'], '+', on['extra'], '列、更新', len(on['rows']), '回、検査した系列', on['verify']['sequences_checked'], '検査', on['verify'].get('verify'))
    return 0 if all(checks.values()) else 1


def run(name):
    cfg = json.loads((R8 / 'config.json').read_text())
    cfg.pop('anchor')
    cfg.update(train_split='validation', elf_extra_demos=cfg['elf_extra_demos'][:4])
    if name in ('zero', 'on'):
        cfg['ppo_batch']['extra_per_batch'] = int(name == 'on')
    d = OUT / f'cfg-{name}'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'config.json').write_text(json.dumps(cfg, ensure_ascii=False))
    if name != 'main':
        sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
        for module in ('rl_focus', 'rl_speedup', 'rl_parallel'):
            assert Path(importlib.import_module(module).__file__).parent == HERE.parents[1] / 'scripts'
    sys.argv = [sys.argv[0], str(d)]
    sys.path.insert(0, str(MAIN / 'experiments/elfnotes-rl-20261114/code'))
    import elf_train as T
    np, jax = T.np, T.jax
    H = T.ElfTrainer(T.Ctx(), T.load_model(cfg['start']), T.TRAIN_SEED, cfg['ppo']['learning_rate'])
    H.seqs = [{k: v[:16] for k, v in s.items()} for s in H.seqs]
    H.existing = {'demo': H.seqs}
    H.length = 16
    rng, steps = np.random.default_rng(1), []
    zero = tuple(np.zeros((1, 512), np.float32) for _ in range(2))
    for s in H.seqs[:4]:
        for t in range(len(s['labels'])):
            steps.append(dict(obs={k: s[k][t] for k in T.M.OBS_KEYS}, chain=s['chain'][t], action=int(s['labels'][t]), logits=np.zeros(128, np.float32),
                              controlled=False, first=t == 0, pre_state=zero, advantage=float(rng.normal()), target=float(rng.normal())))
    rows = [m for _ in range(8) for m in H.update(steps)]  # 最大 64 手 → 4 チャンク。K = 8 なので 2 回で 1 更新

    def digest(tree):
        h = hashlib.sha256()
        for x in jax.tree.leaves(jax.device_get(tree)):
            h.update(np.asarray(x).tobytes())
        return h.hexdigest()
    ck, verify = T.V.save_checkpoint(H, d / 'checkpoints', 'check', {}, {})
    saved = json.loads((ck / 'sampler.json').read_text())
    again = H.restore_sampler(saved)
    n_base = len(T.demo_rows('validation'))
    (OUT / f'{name}.json').write_text(json.dumps(dict(
        rows=rows, params=digest(H.params), opt=digest(H.opt_state), sampler=saved, verify=verify, base=n_base, extra=len(H.seq_names) - n_base,
        extra_names=H.seq_names[n_base:], rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, class_replaced=T.ElfTrainer.__module__ != 'elf_train',
        resume_equal=[H.sampler.next() for _ in range(40)] == [again.next() for _ in range(40)],
        finite=all(np.isfinite(m['loss']) and np.isfinite(m['reh_ce']) for m in rows) and not H.notfinite()['total_notfinite'])))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    sys.exit(run(sys.argv[1]) if len(sys.argv) > 1 else compare())
