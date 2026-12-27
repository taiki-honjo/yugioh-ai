"""Generate / verify the config 'opponent_tiers' snippet for elf_train (2026-12-22, rl_speedup.TieredOpponents).
For each opponent of a run config (default: the six adopted opponents of curtain-yummy through-v1), the checkpoints of the run
that produced the adopted model are scanned: 'start' + the checkpoints with segment 10..20 are novice, segments 40..70
intermediate (the adopted checkpoint itself is never used). Every spec carries the SHA256 of base / head.
Usage: python3 scripts/opponent_tiers.py [--config PATH] [--out FILE] [--verify FILE] [--novice-seg 10 20] [--inter-seg 40 70]
  no --out: JSON to stdout. --out refuses to overwrite an existing file. --verify re-hashes a snippet (exit 1 on any problem)."""
import argparse, hashlib, json, re, sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
DEFAULT_CFG = 'experiments/curtain-yummy-openings-20261217/combat-20261218/through-v1/run/config.json'
MAX_PER_TIER = 2


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def spec_for(ckdir):
    base, head = ckdir / 'base.flax_model', ckdir / 'chain-head.flax_model'
    return dict(base=str(base.relative_to(REPO)), base_sha256=sha(base), head=str(head.relative_to(REPO)), head_sha256=sha(head))


def pick(cands, lo, hi, n):
    """up to n checkpoints with segment in [lo, hi], spread over the range (first, last, ...)."""
    sel = [c for c in cands if lo <= c[0] <= hi]
    if len(sel) <= n:
        return sel
    idx = sorted({round(i * (len(sel) - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]
    return [sel[i] for i in idx]


def build(cfg_path, novice_seg, inter_seg):
    if novice_seg[0] > novice_seg[1] or inter_seg[0] > inter_seg[1] or novice_seg[1] >= inter_seg[0]:
        raise SystemExit(f'invalid/overlapping segment ranges: novice={novice_seg}, inter={inter_seg}')
    cfg = json.loads((REPO / cfg_path).read_text())  # absolute paths pass through
    decks = {}
    for name, o in cfg['opponents'].items():
        ckroot = (REPO / o['base']).parent.parent
        cands = []
        for d in sorted(ckroot.iterdir()):
            m = re.fullmatch(r'\d+-s(\d+)', d.name)
            if m and (d / 'base.flax_model').exists() and (d / 'chain-head.flax_model').exists():
                cands.append((int(m.group(1)), d))
        adopted = (REPO / o['base']).parent
        cands = [c for c in cands if c[1] != adopted]
        nov = []
        if (ckroot / 'start' / 'base.flax_model').exists():
            nov.append(ckroot / 'start')
        nov += [d for _, d in pick(cands, *novice_seg, MAX_PER_TIER)]
        inter = [d for _, d in pick(cands, *inter_seg, MAX_PER_TIER)]
        if not nov or not inter:
            raise SystemExit(f'{name}: no novice ({len(nov)}) / intermediate ({len(inter)}) checkpoints under {ckroot}')
        decks[name] = dict(novice=[spec_for(d) for d in nov], intermediate=[spec_for(d) for d in inter])
    return dict(decks=decks, promote=0.55, demote=0.25, ema_alpha=0.5, min_games=300, mix=dict(current=0.7, advanced_floor=0.2), max_loaded=4)


def verify(snippet):
    if 'opponent_tiers' in snippet and isinstance(snippet['opponent_tiers'], dict):
        snippet = snippet['opponent_tiers']
    decks = snippet.get('decks')
    if not isinstance(decks, dict) or not decks:
        return ['empty or missing decks']
    bad = []
    total = 0
    for deck, tiers in decks.items():
        if not isinstance(tiers, dict) or not tiers:
            bad.append(f'{deck}: empty tiers')
            continue
        for t, lst in tiers.items():
            if not isinstance(lst, list) or not lst:
                bad.append(f'{deck}/{t}: empty spec list')
                continue
            for s in lst:
                total += 1
                for k in ('base', 'head'):
                    p = REPO / s[k]
                    if not p.exists():
                        bad.append(f'{deck}/{t}: missing {s[k]}')
                    elif sha(p) != s[k + '_sha256']:
                        bad.append(f'{deck}/{t}: sha mismatch {s[k]}')
    if total == 0:
        bad.append('no specs to verify')
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=DEFAULT_CFG)
    ap.add_argument('--out')
    ap.add_argument('--verify')
    ap.add_argument('--novice-seg', type=int, nargs=2, default=[10, 20])
    ap.add_argument('--inter-seg', type=int, nargs=2, default=[40, 70])
    a = ap.parse_args()
    if a.verify:
        snip = json.loads(Path(a.verify).read_text())
        inner = snip.get('opponent_tiers', snip)
        bad = verify(snip)
        n_specs = sum(len(l) for t in (inner.get('decks') or {}).values() for l in (t or {}).values()) if isinstance(inner, dict) else 0
        print('\n'.join(bad) if bad else f'OK: {n_specs} specs verified')
        sys.exit(1 if bad else 0)
    snip = build(a.config, a.novice_seg, a.inter_seg)
    text = json.dumps(dict(opponent_tiers=snip), indent=1, ensure_ascii=False)
    if a.out:
        out = Path(a.out)
        try:
            with open(out, 'x', encoding='utf-8') as f:
                f.write(text + '\n')
        except FileExistsError:
            raise SystemExit(f'{out} exists; not overwriting')
        print(f'wrote {out}')
    else:
        print(text)


if __name__ == '__main__':
    main()
