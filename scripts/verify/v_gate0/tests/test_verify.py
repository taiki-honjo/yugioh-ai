"""学習前の手本の検査（scripts/verify）のテスト。設計書 docs/guard-and-verify-design-2026-12-25.md の 3.2（項目 1〜3）と例外の異常系。

  python3 -B -m unittest tests.test_verify
Docker・GPU・学習エンジンは使わない。実際の Map40B の手本を一時フォルダに写し、1 か所だけ壊して、狙った項目だけが落ちることを見る。
学習入口は、load_demos() などの口だけを持つ偽の elf_train で代用する（本物は jax とエンジンが要る）。
"""
import contextlib
import datetime
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
VERIFY = REPO / 'scripts/verify/verify.py'
_spec = importlib.util.spec_from_file_location('ygo_verify_main', VERIFY)
V = importlib.util.module_from_spec(_spec)
_path = list(sys.path)
_spec.loader.exec_module(V)
sys.path[:] = _path
P, Z = V.P, V.Z

DEMOS = REPO / 'experiments/yummy-map40b-20261223/train_map40b/demos'
TRAIN = ('none-CURTAIN-81132', 'none-CURTAIN-81133', 'none-CURTAIN-81134')
REGRESSION = 'multi_trap-Multi-ImpSLol-Nib-87157'
TODAY = datetime.date(2026, 12, 25)
ASH, IMPERM, SERVANT, CURTAIN, LOLLI = 14558127, 10045474, 23020408, 41350417, 4215180
POT = 55144522  # 強欲な壺（通常魔法）
ELF_TRAIN = '''
import json, sys
from pathlib import Path
Z = sys.modules['ygo_verify_npz']
RUN = Path(sys.argv[1]).resolve()
CFG = json.loads((RUN / 'config.json').read_text())
REPO = RUN.parent
LEARNER_DECK = CFG['start']['deck']
def main(): (RUN / 'TRAINED').write_text('x')
def log(**row): (RUN / 'log.jsonl').write_text('x')
def base_demo_dir(): return REPO / CFG['elf_base_demos']
def one(d):
    a = Z.load(d / 'observations.npz'); a.pop('turn', None)
    n, loss = a['labels'].shape[0], a['loss']
    a['loss'] = Z.Arr(loss.descr, loss.shape, b''.join(bytes(4) if m == 5 else loss.data[i*4:i*4+4] for i, m in enumerate(a['message'].values())))
    return a
def load_demos():
    log(event='load')
    seqs, names = [], []
    for root, k in [(base_demo_dir(), 1)] + [(REPO / x['path'], x.get('repeat', 1)) for x in CFG.get('elf_extra_demos', [])]:
        for r in json.loads((root / 'train-index.json').read_text()):
            s = one(root / 'train' / r['case_id'])
            seqs += [s] * k; names += [r['case_id']] * k
    return seqs, names
def opening_test(policy): pass
def opening_cases(split, additions):
    for r in json.loads((base_demo_dir() / f'{split}-index.json').read_text()):
        rec = json.loads((base_demo_dir() / split / r['case_id'] / 'record.json').read_text())
        yield rec, dict(fixture=rec['fixture'])
'''
TRAIN_PY = 'import elf_train as T\nT.opening_test = lambda policy: None\nif __name__ == "__main__":\n    T.main()\n'


def write_npz(path, arrays):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for k, a in arrays.items():
            h = repr(dict(descr=a.descr, fortran_order=False, shape=a.shape)).encode()
            h += b' ' * (-(len(h) + 11) % 64) + b'\n'
            z.writestr(f'{k}.npy', b'\x93NUMPY\x01\x00' + struct.pack('<H', len(h)) + h + a.data)


class Edit:
    """手本の配列を 1 か所だけ書き換える。"""

    def __init__(self, folder):
        self.path = folder / 'observations.npz'
        self.a = {k: [v.descr, v.shape, bytearray(v.data)] for k, v in Z.load(self.path).items()}
        self.labels = Z.Arr(*self.a['labels']).values()

    def save(self):
        write_npz(self.path, {k: Z.Arr(*v) for k, v in self.a.items()})

    def option(self, t, i):
        nopt = self.a['actions_'][1][1]
        at = (t * nopt + i) * V.ACTION_COLS
        return memoryview(self.a['actions_'][2])[at:at + V.ACTION_COLS]

    def glob(self, t):
        return memoryview(self.a['global_'][2])[t * V.GLOBAL_COLS:(t + 1) * V.GLOBAL_COLS]

    def cards(self, t):
        n = self.a['cards_'][1][1]
        m = memoryview(self.a['cards_'][2])
        return [m[(t * n + i) * V.CARD_COLS:(t * n + i + 1) * V.CARD_COLS] for i in range(n)]

    def loss(self, t, x):
        self.a['loss'][2][t * 4:t * 4 + 4] = struct.pack('<f', x)

    def end(self):
        """End を選ぶ手。"""
        return next(t for t, i in enumerate(self.labels) if self.option(t, i)[V.A_PHASE] == V.PHASE_END)

    def play(self):
        """メインフェイズに行動を選ぶ、学習対象の手（End 以外）。"""
        idle, loss = self.option(self.end(), self.labels[self.end()])[V.A_MSG], Z.Arr(*self.a['loss']).values()
        return next(t for t, i in enumerate(self.labels) if self.option(t, i)[V.A_MSG] == idle and loss[t] > 0 and self.option(t, i)[V.A_ACT])

    def add_option(self, t, code, act):
        nopt = self.a['actions_'][1][1]
        i = next(i for i in range(nopt) if self.option(t, i)[V.A_MSG] == 0)
        self.put(t, i, code, act)
        self.option(t, i)[V.A_MSG] = self.option(t, self.labels[t])[V.A_MSG]

    def put(self, t, i, code, act):
        o = self.option(t, i)
        o[1], o[2] = divmod(card_id(code), 256)
        o[V.A_ACT], o[V.A_PHASE] = act, 0


def card_id(code):
    return CODES.index(code) + 1


READY = DEMOS.is_dir() and P.CDB.is_file() and V.VOCAB.is_file()
if READY:
    CARDS = P.CardDB()
    CODES = V.Lookup(CARDS).codes


def policy(deck='Map40B', **kw):
    return dict(dict(schema=1, deck=deck, hand_family=deck.lower(), eval_sets=[], rule_exceptions=[], case_waivers=[]), **kw)


def exception(**kw):
    return dict(dict(id='x', check=P.UNSET, cards=[dict(code=SERVANT, name='魂のしもべ')], reason='理由', approved_by='user', approved_on='2026-12-09',
                     source='メモ', expires=None, review_on='2027-03-31'), **kw)


def waiver(**kw):
    return dict(dict(id='w', check=P.UNSET, demo_set='demos', cases={'a': '0' * 64}, reason='修正まで', approved_by='user', approved_on='2026-12-25',
                     expires='2027-01-08'), **kw)


@unittest.skipUnless(READY, '実験の手本・cards.cdb・語彙がない')
class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        self.demos, self.run_dir, self.policies = self.repo / 'demos', self.repo / 'run', self.repo / 'policy'
        val = [r['case_id'] for r in json.loads((DEMOS / 'validation-index.json').read_text())]
        # 別イラストのあるカードを含む評価の手札を選ぶ
        self.alt = {CARDS.norm(c): c for c in CODES if c in CARDS.alias}
        self.val = next(c for c in val if set(json.loads((DEMOS / 'validation' / c / 'record.json').read_text())['hand']) & set(self.alt))
        for split, cases in (('train', TRAIN), ('validation', [self.val])):
            for c in cases:
                shutil.copytree(DEMOS / split / c, self.demos / split / c)
            self.index(split, cases)
        self.run_dir.mkdir()
        self.config = dict(seed=20261217, start=dict(deck='Map40B'), elf_base_demos='demos', rl=dict(eval_pairs=8), ppo=dict(learning_rate=1e-5))
        (self.repo / 'code').mkdir()
        (self.repo / 'code/elf_train.py').write_text(ELF_TRAIN)
        self.entry = self.repo / 'code/train.py'
        self.entry.write_text(TRAIN_PY)
        shutil.copytree(P.POLICY_DIR, self.policies)
        self.heldout = dict(path='demos', split='validation', role='heldout')
        self.set_policy(policy(eval_sets=[self.heldout]))
        self.argv, self.sys_path = list(sys.argv), list(sys.path)

    def tearDown(self):
        sys.argv, sys.path[:] = self.argv, self.sys_path
        self.forget()

    def forget(self):
        for k in ('elf_train', 'ygo_verify_entry'):
            sys.modules.pop(k, None)

    def index(self, split, cases, root=None):
        ((root or self.demos) / f'{split}-index.json').write_text(json.dumps([dict(case_id=c, ok=True) for c in cases]))

    def set_policy(self, d):
        (self.policies / f"{d['deck']}.json").write_text(json.dumps(d, ensure_ascii=False))

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        self.forget()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = V.main([str(x) for x in argv], repo=self.repo, policy_dir=self.policies, today=TODAY)
        self.out, self.err = out.getvalue(), err.getvalue()
        return code

    def run_mode(self, *argv, entry=True):
        """run の結果。(終了コード, 落ちた項目)"""
        (self.run_dir / 'config.json').write_text(json.dumps(self.config))
        code = self.main('run', self.run_dir, *(['--entry', self.entry] if entry else []), *argv)
        path = self.run_dir / 'verify.json'
        self.res = json.loads(path.read_text()) if path.exists() else None
        return code, self.failed() if self.res else None

    def demos_mode(self, *argv, deck='Map40B'):
        out = self.repo / 'out.json'
        out.unlink(missing_ok=True)
        code = self.main('demos', self.demos, '--deck', deck, '--out', out, *argv)
        self.res = json.loads(out.read_text()) if out.exists() else None
        return code, self.failed() if self.res else None

    def failed(self, status='fail'):
        return [k for k, s in self.res['checks'].items() if s['status'] == status]

    def kinds(self, item):
        return {v['kind'] for v in self.res['checks'][str(item)]['violations']}

    def add_train(self, src, name):
        """評価側の手本を学習側へ写す。"""
        dst = self.demos / 'train' / name
        shutil.copytree(src, dst)
        self.index('train', [*TRAIN, name])
        return dst

    def edit_record(self, folder, **kw):
        p = folder / 'record.json'
        r = json.loads(p.read_text())
        r.update(kw)
        p.write_text(json.dumps({k: v for k, v in r.items() if v is not None}))
        return r


class TestBaseline(Base):
    def test_pass_and_certificate(self):
        self.assertEqual(self.run_mode(), (0, []), self.out + self.err)
        self.assertEqual([self.res[k] for k in ('result', 'report_only', 'items', 'complete')], ['pass', False, [1, 2, 3], False])  # 項目 4 は未実装
        self.assertEqual(self.res['checks']['4']['status'], 'not_run')
        self.assertEqual(self.res['checks']['3']['counts']['判定した'], 3)
        self.assertEqual(self.res['eval_sets'][0]['overlap'], 0)
        files = self.res['demo_sets'][0]['files']
        self.assertEqual(files[TRAIN[0]][0], P.file_sha(self.demos / 'train' / TRAIN[0] / 'observations.npz'))
        self.assertFalse((self.run_dir / 'TRAINED').exists() or (self.run_dir / 'log.jsonl').exists(), '学習やログの書き込みが起きた')

    def test_without_entry_never_passes(self):
        self.assertEqual(self.run_mode(entry=False), (3, []))
        self.assertEqual(self.failed('uncheckable'), ['columns'])

    def test_report_only_writes_no_certificate(self):
        cert = self.run_dir / 'verify.json'
        cert.write_text('"以前の検査証"')
        (self.run_dir / 'config.json').write_text(json.dumps(self.config))
        self.assertEqual(self.main('run', self.run_dir, '--entry', self.entry, '--report-only'), 0)
        self.assertEqual(cert.read_text(), '"以前の検査証"')
        self.assertEqual({p.name for p in self.run_dir.iterdir()}, {'config.json', 'verify.json'})
        self.assertEqual(self.main('run', self.run_dir, '--entry', self.entry, '--report-only', '--out', cert), 2)
        out = self.repo / 'report.json'
        self.assertEqual(self.main('run', self.run_dir, '--entry', self.entry, '--report-only', '--out', out), 0)
        self.assertIs(json.loads(out.read_text())['report_only'], True)

    def test_demos_certificate_is_named_by_digest(self):
        self.assertEqual(self.main('demos', self.demos, '--deck', 'Map40B'), 0)
        path, = (self.repo / 'verification/demo-sets').iterdir()
        res = json.loads(path.read_text())
        self.assertEqual((path.stem, res['report_only']), (res['demo_sets'][0]['digest'], False))

    def test_arguments(self):
        for argv in (['demos', self.demos], ['demos', self.demos, '--deck', 'Map40B', '--only', '1'], ['demos', self.demos, '--deck', 'NoSuchDeck'],
                     ['demos', self.demos, '--deck', 'common'], ['demos', self.repo / 'none', '--deck', 'Map40B'], ['run', self.run_dir],
                     ['run', self.run_dir, '--only', '4'], ['run', self.run_dir, '--only', ''], ['run', self.run_dir, '--out', 'x.json'], []):
            with self.subTest(argv=argv):
                self.assertEqual(self.main(*argv), 2)

    def test_only(self):
        self.assertEqual(self.demos_mode('--only', '3'), (0, []))
        self.assertEqual(self.res['checks']['2']['status'], 'not_run')

    def test_uncheckable_demo(self):
        d = self.demos / 'train' / TRAIN[0]
        good = (d / 'observations.npz').read_bytes()

        def empty_label():
            e = Edit(d)
            e.option(3, e.labels[3])[V.A_MSG] = 0
            e.save()
        for name, act in (('壊れた zip', lambda: (d / 'observations.npz').write_bytes(good[:500])), ('空の選択肢', empty_label),
                          ('ファイルがない', lambda: (d / 'observations.npz').unlink()), ('手本 0 本', lambda: self.index('train', []))):
            with self.subTest(name):
                (d / 'observations.npz').write_bytes(good)
                act()
                self.assertEqual(self.main('demos', self.demos, '--deck', 'Map40B', '--report-only'), 3)

    def test_card_db_is_opened_immutable(self):
        with mock.patch.object(P.sqlite3, 'connect', wraps=sqlite3.connect) as m:
            P.CardDB()
        m.assert_called_once_with(f'file:{P.CDB}?immutable=1', uri=True)


class TestItem1(Base):
    def setUp(self):
        super().setUp()
        self.src = self.demos / 'validation' / self.val

    def test_heldout_demo_in_training(self):
        self.add_train(self.src, 'leak')
        self.assertEqual(self.run_mode(), (1, ['1']))
        v, = self.res['checks']['1']['violations']
        self.assertEqual([v[k] for k in ('kind', 'case', 'eval_case')], ['heldout_overlap', 'leak', self.val])
        self.assertIn('直し方', self.out)

    def test_same_hand_other_order_deck_and_art(self):
        dst = self.add_train(self.src, 'leak')
        rec = json.loads((dst / 'record.json').read_text())
        swap = lambda c: self.alt.get(c, c)
        fixture = [[swap(r[0]) if r[3] == 2 else r[0], *r[1:]] for r in rec['fixture']]
        hand = [r for r in fixture if r[1] == 0 and r[3] == 2][::-1]
        deck = [r for r in fixture if r[1] == 0 and r[3] == 1][::-1]
        self.edit_record(dst, hand=[r[0] for r in hand], fixture=hand + deck + [r for r in fixture if r[1] == 1])
        e = Edit(dst)
        rows = [r for r in e.cards(0) if r[V.C_LOC] == 2 and r[V.C_OWNER] == 0]
        for r, h in zip(rows, hand, strict=True):
            r[0], r[1] = divmod(card_id(h[0]), 256)
        e.save()
        self.assertNotEqual(sorted(rec['hand']), sorted(r[0] for r in hand))
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.assertEqual(self.kinds(1), {'heldout_overlap'})

    def test_record_hand_edited(self):
        d = self.demos / 'train' / TRAIN[0]
        hand = json.loads((d / 'record.json').read_text())['hand']
        self.edit_record(d, hand=[POT, *hand[1:]])
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.assertEqual(self.kinds(1), {'hand_mismatch'})

    def test_record_hand_by_name(self):
        d = self.demos / 'train' / TRAIN[0]
        hand = json.loads((d / 'record.json').read_text())['hand']
        self.edit_record(d, hand=[CARDS.name(c) for c in hand])
        self.assertEqual(self.run_mode(), (0, []))

    def test_column_of_unknown_origin(self):
        shutil.copytree(self.src, self.repo / 'own' / 'x')
        self.entry.write_text('import elf_train as T\n_load = T.load_demos\ndef load():\n    s, n = _load()\n'
                              '    return s + [T.one(T.REPO / "own/x")], n + ["own-x"]\nT.load_demos = load\n')
        self.assertEqual(self.run_mode(), (1, ['columns']))
        self.assertEqual([v['case'] for v in self.res['checks']['columns']['violations']], ['own-x'])

    def test_changed_loss_is_unknown_origin(self):
        """入口が文脈の手を学習対象に変えたら、ファイルで検査した内容とは別物。"""
        self.entry.write_text('import elf_train as T\n_load = T.load_demos\ndef load():\n    s, n = _load()\n    l = s[0]["loss"]\n'
                              '    s[0]["loss"] = T.Z.Arr(l.descr, l.shape, bytes(len(l.data)))\n    return s, n\nT.load_demos = load\n')
        self.assertEqual(self.run_mode(), (1, ['columns']))

    def test_repeat_and_extra_demos(self):
        extra = self.repo / 'extra'
        shutil.copytree(self.src, extra / 'train/leak')
        self.index('train', ['leak'], extra)
        self.config['elf_extra_demos'] = [dict(path='extra', repeat=2)]
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.assertEqual(self.res['checks']['columns']['counts']['列'], 5)

    def test_recall_overlap_is_counted(self):
        self.add_train(self.src, 'same')
        self.set_policy(policy(eval_sets=[dict(self.heldout, role='recall')]))
        self.assertEqual(self.run_mode(), (0, []))
        self.assertEqual([(e['role'], e['overlap']) for e in self.res['eval_sets']], [('recall', 1)])
        self.assertIn('評価セット recall: demos [validation] — 手札 1、学習側と重複 1', self.out)

    def test_unregistered_set_is_heldout(self):
        self.set_policy(policy())
        self.assertEqual(self.run_mode(), (0, []))
        self.add_train(self.src, 'leak')
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.assertIs(self.res['eval_sets'][0]['registered'], False)

    def test_entry_cases_are_checked(self):
        hand = json.loads((self.demos / 'train' / TRAIN[0] / 'record.json').read_text())['hand']
        self.entry.write_text(TRAIN_PY + f'CASES = [("doc-1", "見出し", {hand})]\n')
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.set_policy(policy(eval_sets=[self.heldout, dict(entry_attr='CASES', role='recall')]))
        self.assertEqual(self.run_mode(), (0, []))
        self.set_policy(policy(eval_sets=[self.heldout, dict(entry_attr='NONE', role='recall')]))
        self.assertEqual(self.run_mode()[0], 2)

    def test_hand_file(self):
        hand = json.loads((self.demos / 'train' / TRAIN[0] / 'record.json').read_text())['hand']
        path = self.repo / 'hands.json'
        s = dict(path='hands.json', key='splits.final', role='heldout')
        self.set_policy(policy(eval_sets=[self.heldout, s]))
        self.assertEqual(self.run_mode()[0], 2, '登録したファイルがない')
        path.write_text(json.dumps(dict(splits=dict(final=[dict(hand_id=1, codes=hand[::-1])]))))
        self.assertEqual(self.run_mode(), (1, ['1']))
        path.write_text(json.dumps(dict(splits=dict(final=[dict(hand_id=1, codes=[POT] * 5)]))))
        self.assertEqual(self.run_mode(), (0, []))

    def test_eval_battle_seed(self):
        d = self.demos / 'train' / TRAIN[0]
        self.set_policy(policy(eval_sets=[self.heldout], eval_seeds=[dict(seed=777, pairs=4)]))
        for seed, want in ((Z.deal_seeds(20261217 + 99, 8)[-1], (1, ['1'])), (20261217 + 99, (1, ['1'])), (Z.deal_seeds(777 + 99, 4)[2], (1, ['1'])),
                           (251238004, (0, []))):
            with self.subTest(seed=seed):
                self.edit_record(d, source=dict(opponent='lddm', seed=seed))
                self.assertEqual(self.run_mode(), want)
                self.assertEqual(self.kinds(1), {'eval_seed'} if want[0] else set())

    def test_deal_seeds_match_numpy(self):
        """numpy 2.4.4 の default_rng(20261416).integers(1, 2**31 - 1, 4) と、実際の評価の記録。"""
        self.assertEqual(Z.deal_seeds(20261416, 4), [1664995620, 2069969409, 509499137, 607964632])
        path = DEMOS.parent / 'run-eval-indep/evals/start.json'
        if path.exists():
            for games in json.loads(path.read_text())['games'].values():
                self.assertEqual([g['seed'] for g in games][::2], Z.deal_seeds(20261317 + 99, 64))

    def test_hand_from_fixture_or_uncheckable(self):
        """最初の観測が 1 ターン目でない手本（後攻など）は fixture を使い、それもなければ検査できない。"""
        d = self.demos / 'train' / TRAIN[0]
        e = Edit(d)
        for t in range(len(e.labels)):
            e.glob(t)[V.G_TURN] = 2
        e.save()
        self.assertEqual(self.run_mode(), (0, []))
        self.edit_record(d, fixture=None)
        self.assertEqual(self.run_mode(), (3, []))
        self.assertEqual(self.failed('uncheckable'), ['1'])

    def test_entry_that_starts_training_on_import(self):
        self.entry.write_text('import elf_train as T\nT.main()\n')  # clown_user_rl.py の形
        self.assertEqual(self.run_mode(), (0, []))
        self.assertFalse((self.run_dir / 'TRAINED').exists())

    def test_entry_that_cannot_be_trusted(self):
        for text in ('import elf_train as T\ndef main():\n    T.load_demos = None\n    T.main()\nif __name__ == "__main__":\n    main()\n',
                     'import json\n', 'import no_such_module\n'):
            with self.subTest(text=text):
                self.entry.write_text(text)
                self.assertEqual(self.run_mode()[0], 3)

    def test_entry_deck_differs(self):
        self.entry.write_text('import elf_train as T\nT.LEARNER_DECK = "SacredBeasts"\n')
        self.assertEqual(self.run_mode()[0], 2)


class TestItem2(Base):
    def edit(self, code, act, loss=None, turn=None):
        d = self.demos / 'train' / TRAIN[0]
        e = Edit(d)
        t = e.play()
        e.put(t, e.labels[t], code, act)
        if loss is not None:
            e.loss(t, loss)
        if turn is not None:
            e.glob(t)[V.G_TURN] = turn
        e.save()
        return t

    def test_hand_trap_set(self):
        t = self.edit(ASH, V.ACT_MSET)
        self.assertEqual(self.run_mode(), (1, ['2']))
        v, = self.res['checks']['2']['violations']
        self.assertEqual((v['case'], v['step'], v['cards']), (TRAIN[0], t, ['灰流うらら']))

    def test_alternate_art_and_later_turn(self):
        self.edit(self.alt[ASH], V.ACT_MSET, turn=5)
        self.assertEqual(self.demos_mode(), (1, ['2']))

    def test_context_step_is_only_counted(self):
        self.edit(ASH, V.ACT_MSET, loss=0.0)
        self.assertEqual(self.demos_mode(), (0, []))
        self.assertEqual(self.res['checks']['2']['counts']['学習対象でない手のセット（記録のみ）'], 1)

    def test_other_actions_are_allowed(self):
        for name, code, act in (('誘発でないモンスターのセット', LOLLI, V.ACT_MSET), ('うららの通常召喚', ASH, 4), ('うららの特殊召喚', ASH, 3)):
            with self.subTest(name):
                self.edit(code, act)
                self.assertEqual(self.demos_mode(), (0, []))


class TestItem3(Base):
    def end(self, *codes, folder=None, change=None):
        """End を選ぶ手に Set の選択肢を足す。"""
        d = folder or self.demos / 'train' / TRAIN[0]
        e = Edit(d)
        t = e.end()
        for c in codes:
            e.add_option(t, c, V.ACT_SET)
        if change:
            change(e, t)
        e.save()
        return t

    def test_imperm_left(self):
        t = self.end(IMPERM)
        self.assertEqual(self.run_mode(), (1, ['3']))
        v, = self.res['checks']['3']['violations']
        self.assertEqual((v['case'], v['step'], v['cards']), (TRAIN[0], t, ['無限泡影']))
        self.assertIn('Set 無限泡影', v['options'][0])

    def test_normal_spell_or_no_free_zone(self):
        """魔法・罠ゾーンが埋まっていればエンジンは Set を出さない（= 元の手本）。通常魔法の Set は数えない。"""
        self.assertEqual(self.demos_mode(), (0, []))
        self.end(POT)
        self.assertEqual(self.demos_mode(), (0, []))
        self.end(CURTAIN)  # 速攻魔法
        self.assertEqual(self.demos_mode(), (1, ['3']))

    def test_souls_servant_only_for_lddm(self):
        self.end(SERVANT)
        self.assertEqual(self.demos_mode(deck='LightDarkDarkMagician'), (0, []))
        x, = self.res['exceptions']
        self.assertEqual((x['id'], x['demos'], x['uses'][0]['cards']), ('lddm-keep-souls-servant', 1, ['魂のしもべ']))
        for word in ('lddm-keep-souls-servant', '1 本で使用', x['reason'], '2027-03-31'):
            self.assertIn(word, self.out)
        self.assertEqual(self.demos_mode(deck='Map40B'), (1, ['3']))

    def test_lddm_with_a_trap_left_too(self):
        self.end(SERVANT, IMPERM)
        self.assertEqual(self.demos_mode(deck='LightDarkDarkMagician'), (1, ['3']))
        self.assertEqual(self.res['checks']['3']['violations'][0]['cards'], ['無限泡影'])

    def test_unused_exception_is_shown(self):
        self.assertEqual(self.demos_mode(deck='LightDarkDarkMagician'), (0, []))
        self.assertIn('使われなかった', self.out)

    def test_out_of_scope(self):
        def every(col, value):
            def change(e, _t):
                for t in range(len(e.labels)):
                    e.glob(t)[col] = value
            return change
        good = (self.demos / 'train' / TRAIN[0] / 'observations.npz').read_bytes()
        for name, change, state in (('後攻', every(V.G_MY_TURN, 0), 'no_first_turn'), ('2 ターン目以降', every(V.G_TURN, 3), 'no_first_turn'),
                                    ('End が文脈', lambda e, t: e.loss(t, 0.0), 'end_not_taught')):
            with self.subTest(name):
                (self.demos / 'train' / TRAIN[0] / 'observations.npz').write_bytes(good)
                self.end(IMPERM, change=change)
                self.assertEqual(self.demos_mode(), (0, []))
                self.assertEqual(self.res['checks']['3']['counts'][V.END_STATES[state]], 1)

    def test_all_out_of_scope_is_noted(self):
        for c in TRAIN:
            self.end(folder=self.demos / 'train' / c, change=lambda e, t: e.loss(t, 0.0))
        self.assertEqual(self.demos_mode(), (0, []))
        self.assertIn('全件が対象外', self.out)

    def test_case_waiver_is_tied_to_the_content(self):
        self.end(IMPERM)
        sha = P.file_sha(self.demos / 'train' / TRAIN[0] / 'observations.npz')
        self.set_policy(policy(eval_sets=[self.heldout], case_waivers=[waiver(cases={TRAIN[0]: sha})]))
        self.assertEqual(self.demos_mode(), (0, []))
        self.assertEqual(self.res['exceptions'][0]['demos'], 1)
        self.end(CURTAIN)
        self.assertEqual(self.demos_mode(), (1, ['3']))
        self.assertIn('承認時と違う', self.out)

    def test_regression_multi_trap_87157(self):
        """実例: 無限泡影とヤミー☆サプライズを伏せずに終えた Map40B の手本。実際のコマンドで落ちる。"""
        root = self.repo / 'real'
        shutil.copytree(DEMOS / 'train' / REGRESSION, root / 'train' / REGRESSION)
        self.index('train', [REGRESSION], root)
        out = self.repo / 'real.json'
        r = subprocess.run([sys.executable, '-B', str(VERIFY), 'demos', str(root), '--deck', 'Map40B', '--report-only', '--out', str(out)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.res = json.loads(out.read_text())
        self.assertEqual(self.failed(), ['3'])
        v, = self.res['checks']['3']['violations']
        self.assertEqual((v['case'], v['cards']), (REGRESSION, ['無限泡影', 'ヤミー☆サプライズ']))
        self.assertIn(REGRESSION, r.stdout)


class TestPolicy(Base):
    def problems(self, d):
        self.set_policy(d)
        self.assertEqual(self.demos_mode()[0], 2, self.out)
        self.assertIsNone(self.res)
        return self.err

    def test_repository_policies(self):
        for deck in P.decks():
            p = P.load_policy(deck, cards=CARDS)
            self.assertTrue(p.hand_traps)
        lddm = P.load_policy('LightDarkDarkMagician', cards=CARDS)
        self.assertEqual([x['codes'] for x in lddm.rule_exceptions], [{SERVANT}])
        m = P.load_policy('Map40B', cards=CARDS)
        self.assertEqual((m.rule_exceptions, m.case_waivers, {(s['split'], s['role']) for s in m.eval_sets}),
                         ([], [], {('validation', 'heldout'), ('holdout', 'heldout')}))

    def test_rule_exceptions(self):
        self.set_policy(policy(rule_exceptions=[exception()]))
        self.assertEqual(self.demos_mode()[0], 0)
        no_review = exception()
        del no_review['review_on']
        for name, x, word in (
                ('期限切れ', exception(expires='2026-12-24'), '期限切れ'), ('理由が空', exception(reason=' '), 'reason'),
                ('承認者が空', exception(approved_by=''), 'approved_by'), ('出典が空', exception(source=''), 'source'),
                ('カード名の不一致', exception(cards=[dict(code=SERVANT, name='無限泡影')]), '一致しない'),
                ('cdb にないコード', exception(cards=[dict(code=1, name='x')]), 'cards.cdb にない'),
                ('項目 1 への例外', exception(check=P.LEAK), '項目 1'), ('項目 1 への例外（番号）', exception(check=1), '項目 1'),
                ('知らない項目', exception(check='all'), 'check'), ('項目 4 はカード単位で許せない', exception(check=P.REPLAY), 'check'),
                ('全カード', exception(cards='*'), '全カード'), ('全カード（要素）', exception(cards=['*']), '全カード'),
                ('カードなし', exception(cards=[]), '全カード'), ('見直し日なし', no_review, 'review_on'),
                ('綴り違い', dict(exception(), expire='2027-01-01'), '知らない項目'), ('未来の承認日', exception(approved_on='2026-12-26'), '未来')):
            with self.subTest(name):
                self.assertIn(word, self.problems(policy(rule_exceptions=[x])))
        self.assertIn('重複', self.problems(policy(rule_exceptions=[exception(), exception()])))

    def test_review_date_passed_is_a_notice(self):
        self.set_policy(policy(rule_exceptions=[exception(review_on='2026-12-24')]))
        self.assertEqual(self.demos_mode()[0], 0)
        self.assertIn('見直し日', self.out)

    def test_case_waivers(self):
        for approved, expires in (('2026-12-25', '2027-01-24'), ('2026-12-01', '2026-12-25')):  # ちょうど 30 日、今日が期限
            self.set_policy(policy(case_waivers=[waiver(approved_on=approved, expires=expires)]))
            self.assertEqual(self.demos_mode()[0], 0, self.err)
        for name, x, word in (
                ('30 日を超える', waiver(expires='2027-01-25'), '30 日以内'), ('期限切れ', waiver(approved_on='2026-12-01', expires='2026-12-24'), '期限切れ'),
                ('期限なし', waiver(expires=None), 'expires'), ('sha256 が空', waiver(cases={'a': ''}), 'sha256'),
                ('sha256 がない', waiver(cases={'a': None}), 'sha256'), ('名前だけの列', waiver(cases=['a']), 'sha256'),
                ('全手本', waiver(cases={'*': '0' * 64}), '全手本'), ('全手本（文字列）', waiver(cases='all'), '全手本'), ('手本なし', waiver(cases={}), '全手本'),
                ('項目 1', waiver(check=P.LEAK), '項目 1'), ('理由が空', waiver(reason=''), 'reason'), ('承認者が空', waiver(approved_by=''), 'approved_by'),
                ('手本フォルダが広い', waiver(demo_set='experiments/*'), 'demo_set')):
            with self.subTest(name):
                self.assertIn(word, self.problems(policy(case_waivers=[x])))

    def test_eval_sets(self):
        for name, x, word in (('役割の誤り', dict(self.heldout, role='ignore'), 'role'), ('役割なし', dict(path='demos', split='validation'), 'role'),
                              ('種類なし', dict(path='demos', role='heldout'), 'split'), ('全件', dict(path='demos', split='*', role='recall'), 'split'),
                              ('外のパス', dict(self.heldout, path='../x'), 'path')):
            with self.subTest(name):
                self.assertIn(word, self.problems(policy(eval_sets=[x])))
        self.assertIn('2 回', self.problems(policy(eval_sets=[self.heldout, dict(self.heldout, role='recall')])))

    def test_broken_files(self):
        path = self.policies / 'Map40B.json'
        for name, text in (('JSON でない', '{'), ('同じ項目が 2 回', json.dumps(policy())[:-1] + ', "schema": 1}'), ('版の違い', json.dumps(policy(schema=2))),
                           ('別のデッキ名', json.dumps(dict(policy(), deck='SacredBeasts'))), ('項目の不足', '{"schema": 1, "deck": "Map40B"}')):
            with self.subTest(name):
                path.write_text(text)
                self.assertEqual(self.demos_mode()[0], 2)
        self.set_policy(policy())
        common = json.loads((self.policies / 'common.json').read_text())
        for name, d in (('誘発なし', dict(common, hand_traps=[])), ('共通の例外', dict(common, rule_exceptions=[exception()])),
                        ('gpu_tools の理由なし', dict(common, gpu_tools=[dict(path='a.py', reason='', approved_by='user', approved_on='2026-12-25')]))):
            with self.subTest(name):
                (self.policies / 'common.json').write_text(json.dumps(d))
                self.assertEqual(self.demos_mode()[0], 2)

    def test_loader_runs_isolated(self):
        """gate.py がホストの python3 -I で再利用する。"""
        r = subprocess.run([sys.executable, '-I', '-B', str(VERIFY.with_name('policy_loader.py'))], capture_output=True, text=True, cwd=os.sep)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('Map40B: OK', r.stdout)
        r = subprocess.run([sys.executable, '-I', '-B', str(VERIFY.with_name('policy_loader.py')), 'NoSuchDeck'], capture_output=True, text=True, cwd=os.sep)
        self.assertEqual(r.returncode, 2)


if __name__ == '__main__':
    unittest.main()
