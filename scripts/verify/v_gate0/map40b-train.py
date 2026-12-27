"""Map40B trainer entry: elf_train with PositionPolicy and Map40B turn-1 opening test."""
import json
from collections import defaultdict
from demo_io import *  # noqa: F401,F403

assert T.CFG['learner'] == KEY and T.CFG['train_split'] == 'train'
assert T.base_demo_dir().parent == HERE, T.base_demo_dir()
setup()
BASE = T.base_demo_dir()


def opening_test(policy, split='validation', limit=None, **_ignored):
    rows, fam = [], defaultdict(lambda: [0, 0])
    for ix in T.demo_rows(split)[:limit]:
        rec = json.loads((BASE / split / ix['case_id'] / 'record.json').read_text())
        r = play_policy(rec, policy)
        ok, ip, why = (False, None, ['no board']) if r['board'] is None else judge(r['board'])
        if r['mset_ht']:
            ok, why = False, why + ['hand trap Set as a monster']
        fam[rec['eval_family']][0] += int(ok)
        fam[rec['eval_family']][1] += 1
        board = r['board'] and sorted(c for c, _, _ in r['board']['monsters'] + r['board']['spells'])
        rows.append(dict(case=ix['case_id'], family=rec['eval_family'], ok=ok, board=board, failure=r['failure'],
                         reason=r['reason'] or (', '.join(why) if not ok else None),
                         decisions=r['steps'], ip_on_field=ip, normal_summons=r['normal_summons'], sets=r['sets'],
                         demo_ip_on_field=rec['ip_on_field']))
    return dict(passed=sum(r['ok'] for r in rows), n=len(rows), rows=rows,
                families={k: f'{a}/{b}' for k, (a, b) in sorted(fam.items())})


T.opening_test = opening_test

if __name__ == '__main__':
    T.main()
