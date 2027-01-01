"""学習前の手本の検査（scripts/verify）のテスト。設計書 docs/guard-and-verify-design-2026-12-25.md の 3.2 と例外の異常系。

  python3 -B -m unittest tests.test_verify
Docker・GPU・学習エンジンは使わない。実際の Map40B の手本を一時フォルダに写し、1 か所だけ壊して、狙った項目だけが落ちることを見る。
学習入口は、load_demos() などの口だけを持つ偽の elf_train で代用する（本物は jax とエンジンが要る）。項目 4 の再生は、壊す前の手本の
記録どおりに進む偽のエンジンで代用する。本物のエンジンで同じ壊し方を試すのは TestRealEngine（学習用コンテナの中だけ。ホストでは skip）:
  WORK=experiments/verify-item4-20261225 ENGINE_DECKS=$PWD/experiments/verify-item4-20261225/engine-decks CPUS=4 MEM=3500M \\
    scripts/docker/train_container.sh $PWD/tests/test_verify.py TestRealEngine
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
P, Z, G, R = V.P, V.Z, V.G, V.R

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
CARD_TABLES = {}
E = PD = None
def features(info): return info
def clamp_obs(o): return o
class ClampedEnv: pass
def passive(s): return 0
class RecordedOpponent: pass
def ident(a): return a
def demo_rows(split): return []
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
OPENING_ADDITIONS = None
def opening_additions_path(): return OPENING_ADDITIONS
def hand_opening_cases(): return []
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
    ENGINE = G.engine_sha()


def policy(deck='Map40B', **kw):
    return dict(dict(schema=1, deck=deck, hand_family=deck.lower(), eval_sets=[], rule_exceptions=[], case_waivers=[]), **kw)


def exception(**kw):
    return dict(dict(id='x', check=P.UNSET, cards=[dict(code=SERVANT, name='魂のしもべ')], reason='理由', approved_by='user', approved_on='2026-12-09',
                     source='メモ', expires=None, review_on='2027-03-31'), **kw)


def waiver(**kw):
    return dict(dict(id='w', check=P.UNSET, demo_set='demos', cases={'a': '0' * 64}, reason='修正まで', approved_by='user', approved_on='2026-12-25',
                     expires='2027-01-08'), **kw)


class FakeEngine:
    """壊す前の手本 1 本の記録どおりに進む、偽のエンジン。記録と違う配置・シード・手を渡すと、その後の観測が変わる。"""

    def __init__(self, folder, final=None, lua=0, extra_hand=()):
        self.rec, self.a = json.loads((folder / 'record.json').read_text()), Z.load(folder / 'observations.npz')
        self.lua, self.states, n = lua, [], 0
        look, mine, turn = V.Lookup(CARDS), self.rec['mine'], self.a['turn'].values()
        for j, idx in enumerate(self.rec['hist']):
            if n < len(mine) and mine[n][0] == idx:  # 先頭から順に対応させる（どの手が自分のものかは、記録だけでは決まらない）
                acts = self.row(n)['actions_']
                count = sum(acts[i * V.ACTION_COLS + V.A_MSG] != 0 for i in range(len(acts) // V.ACTION_COLS))
                cards = [dict(code=look.code(c[0], c[1]), controller=0, location=R.HAND, sequence=0)
                         for c in self.cards(n) if c[V.C_LOC] == V.LOC_HAND and c[V.C_OWNER] == 0]
                cards += [dict(code=c, controller=0, location=R.HAND, sequence=9) for c in extra_hand]
                self.states.append(dict(n=n, idx=idx, to_play=0, turn_count=turn[n], cards=cards,
                                        actions=[self.action(mine[n][1] if i == idx else None, i) for i in range(count)]))
                n += 1
            else:
                self.states.append(dict(n=None, idx=idx, to_play=1, turn_count=1, cards=[], actions=[self.action(None, i) for i in range(idx + 1)]))
        assert n == len(mine)
        board = self.rec['board'] if final is None else final
        self.states.append(dict(n=None, idx=0, to_play=1, turn_count=2, actions=[self.action(None, 0)],
                                cards=[dict(code=c, controller=0, location=R.MZONE, sequence=i) for i, c in enumerate(board)]))
        for s in self.states:
            s.update(turn_player=s['turn_count'] - 1, chain_size=0, message='idle')

    @staticmethod
    def action(sig, i):
        sig = sig or ['Other', i, 'None', '', -1, 0, False, 0]
        return dict(zip(('act', 'code', 'phase', 'spec', 'effect', 'place', 'finish', 'position'), sig), index=i)

    def row(self, n):
        out = {}
        for k in R.OBS:
            w = len(self.a[k].data) // self.a[k].shape[0]
            out[k] = bytes(self.a[k].data[n * w:(n + 1) * w])
        c = self.a['chain']
        return dict(out, chain=Z.Arr(c.descr, (len(c.data) // int(c.descr[2:]),), c.data).values()[n * c.shape[1]:(n + 1) * c.shape[1]])

    def cards(self, n):
        x = self.row(n)['cards_']
        return [x[i:i + V.CARD_COLS] for i in range(0, len(x), V.CARD_COLS)]

    def open(self, fixture, make):
        return FakeSession(self, [fixture, make] == [self.rec['fixture'], self.rec['make']])


class FakeSession:
    ident = staticmethod(lambda a: [a['act'], a['code']])

    def __init__(self, engine, same):
        self.e, self.same, self.at = engine, same, 0

    def snapshot(self):
        return self.e.states[self.at]

    def passive(self, s):
        return s['idx']

    def row(self):
        r = self.e.row(self.snapshot()['n'])
        return r if self.same else dict(r, cards_=bytes(len(r['cards_'])))

    def step(self, idx):
        self.same, self.at = self.same and idx == self.snapshot()['idx'], self.at + 1
        return self.at >= len(self.e.states)

    def winner(self):
        return self.e.winner

    def lua_errors(self):
        return self.e.lua

    def close(self):
        pass


@unittest.skipUnless(READY, '実験の手本・cards.cdb・語彙がない')
class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workers = mock.Mock(side_effect=lambda tasks, *a: {t['i']: dict(ok=True, step=None, error=None, ends=[]) for t in tasks})
        for obj, name, value in ((R, 'run_workers', self.workers), (G, 'engine_sha', lambda: dict(ENGINE)), (G, 'MOUNTED_DECKS', Path(tmp.name) / 'decks')):
            patch = mock.patch.object(obj, name, value)
            patch.start()
            self.addCleanup(patch.stop)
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
        (self.repo / V.ELF_CODE).mkdir(parents=True)  # demos が版を調べる学習本体
        (self.repo / V.ELF_CODE / 'elf_train.py').write_text(ELF_TRAIN)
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
        self.assertEqual([self.res[k] for k in ('result', 'report_only', 'items', 'complete')], ['pass', False, [1, 2, 3, 4], True])
        self.assertEqual({s['status'] for s in self.res['checks'].values()}, {'pass'})
        self.assertEqual(self.res['checks']['4']['counts'], {'手本': 3, '再生した': 3})
        self.assertEqual(self.res['seal'], G.seal(self.res))
        self.assertEqual(self.res['checks']['3']['counts']['判定した'], 3)
        self.assertEqual(self.res['eval_sets'][0]['overlap'], 0)
        files = self.res['demo_sets'][0]['files']
        self.assertEqual(files[TRAIN[0]][0], P.file_sha(self.demos / 'train' / TRAIN[0] / 'observations.npz'))
        self.assertFalse((self.run_dir / 'TRAINED').exists() or (self.run_dir / 'log.jsonl').exists(), '学習やログの書き込みが起きた')

    def test_complete_needs_all_items(self):
        for only in ('1,2,3', '4', '1,2,4'):
            with self.subTest(only):
                self.assertEqual(self.run_mode('--only', only), (0, []))
                self.assertIs(self.res['complete'], False)
        self.config['seed'] = 20261217
        out = self.repo / 'report.json'
        self.assertEqual(self.main('run', self.run_dir, '--entry', self.entry, '--report-only', '--out', out), 0)
        self.assertIs(json.loads(out.read_text())['complete'], False)

    def test_engine_changed_during_the_check(self):
        self.workers.side_effect = lambda tasks, *a: (self.entry.with_name('elf_train.py').write_text(ELF_TRAIN.replace('return 0', 'return 1')),
                                                      {t['i']: dict(ok=True, step=None, error=None, ends=[]) for t in tasks})[1]
        self.assertEqual(self.run_mode()[0], 3)
        self.assertIn('検査の途中で', self.err)
        self.assertFalse((self.run_dir / 'verify.json').exists())

    def test_opponent_decks(self):
        """Sol 指摘 1: 対戦相手のデッキ名と .ydk の sha256 を検査証に残す。"""
        self.config['opponents'] = dict(lddm=dict(deck='LightDarkDarkMagician', base='a'), self2=dict(deck='Map40B'))
        self.assertEqual(self.run_mode(), (2, None))
        self.assertIn('LightDarkDarkMagician', self.err)
        G.MOUNTED_DECKS.mkdir()
        for d in ('LightDarkDarkMagician', 'Map40B'):
            (G.MOUNTED_DECKS / f'{d}.ydk').write_text(d)
        self.assertEqual(self.run_mode(), (0, []), self.out + self.err)
        self.assertEqual(self.res['config']['opponents'], dict(lddm='LightDarkDarkMagician', self2='Map40B'))
        self.assertEqual(self.res['versions']['decks']['LightDarkDarkMagician'], P.file_sha(G.MOUNTED_DECKS / 'LightDarkDarkMagician.ydk'))
        for bad in (['lddm'], dict(lddm=dict(base='a')), dict(lddm='x', y=3)):
            with self.subTest(bad):
                self.config['opponents'] = bad
                self.assertEqual(self.run_mode()[0], 2)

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
                     ['run', self.run_dir, '--jobs', '0'], ['run', self.run_dir, '--only', ''], ['run', self.run_dir, '--out', 'x.json'], []):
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
        self.assertEqual([(v['kind'], v['case']) for v in self.res['checks']['columns']['violations']], [('unknown_column', 'own-x'), ('unknown_source', 'x')])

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

    def test_recall_does_not_reach_an_unregistered_set(self):
        """Sol 指摘 3: recall に登録した手札と同じ 5 枚が、未登録の CASES にもある。未登録側は heldout として落とす。"""
        self.add_train(self.src, 'same')
        recall = dict(self.heldout, role='recall')
        self.set_policy(policy(eval_sets=[recall]))
        hand = json.loads((self.src / 'record.json').read_text())['hand']
        self.entry.write_text(TRAIN_PY + f'CASES = [("{self.val}", "見出し", {hand})]\n')  # 件の名前まで同じでも、出所が違う
        self.assertEqual(self.run_mode(), (1, ['1']), self.out + self.err)
        v, = self.res['checks']['1']['violations']
        self.assertEqual((v['kind'], v['case'], v['eval_set']), ('heldout_overlap', 'same', '学習入口の CASES（未登録）'))
        self.assertEqual([(e['role'], e['registered'], e['overlap']) for e in self.res['eval_sets']], [('recall', True, 1), ('heldout', False, 1)])
        self.set_policy(policy(eval_sets=[recall, dict(entry_attr='CASES', role='recall')]))
        self.assertEqual(self.run_mode(), (0, []))
        self.entry.write_text(TRAIN_PY)  # 自動で見つかる別の評価セット
        self.set_policy(policy(eval_sets=[recall]))
        (self.demos / 'opening-cases.json').write_text(json.dumps([dict(case_id='x', hand=hand)]))
        self.assertEqual(self.run_mode(), (1, ['1']))

    def test_origin_of_the_stock_opening_cases(self):
        """標準の opening_cases が、登録済みの評価セットから読んだ件だけは、その役割で扱う。"""
        self.add_train(self.src, 'same')
        self.set_policy(policy(eval_sets=[dict(self.heldout, role='recall')]))
        self.entry.write_text('import elf_train as T\n')
        self.assertEqual(self.run_mode(), (0, []), self.out + self.err)
        elf = self.entry.with_name('elf_train.py')
        elf.write_text(ELF_TRAIN + "        yield dict(rec, case_id='other'), dict(fixture=rec['fixture'])\n")
        self.assertEqual(self.run_mode(), (1, ['1']))
        self.assertEqual([v['eval_case'] for v in self.res['checks']['1']['violations']], ['other'])

    def test_same_set_registered_through_a_link(self):
        """同じ場所を別の名前で登録しても、heldout の登録は消えない。"""
        self.add_train(self.src, 'same')
        (self.repo / 'link').symlink_to(self.demos)
        self.set_policy(policy(eval_sets=[dict(self.heldout, role='recall'), dict(self.heldout, path='link')]))
        self.assertEqual(self.run_mode(), (1, ['1']))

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
        self.assertEqual(self.failed('uncheckable'), ['1', '4'])  # fixture がないと再生もできない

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


class TestColumns(Base):
    """学習する列と検査した手本の 1 対 1 の照合（Sol 指摘 2）。"""
    LOAD = 'import elf_train as T\nT.opening_test = lambda policy: None\n_load = T.load_demos\ndef load():\n    s, n = _load()\n    {}\n    return s, n\nT.load_demos = load\n'

    def rows(self, body, want=(1, ['columns'])):
        self.entry.write_text(self.LOAD.format(body))
        self.assertEqual(self.run_mode(), want, self.out + self.err)
        return sorted((v['kind'], v['case']) for v in self.res['checks']['columns']['violations'])

    def test_exact(self):
        self.assertEqual(self.rows('pass', (0, [])), [])

    def test_extra_and_missing_columns(self):
        self.assertEqual(self.rows('s.append(s[0]); n.append(n[0])'), [('extra_column', TRAIN[0])])
        self.assertIn('config では 1 列、学習入口が読んだのは 2 列', self.out)
        self.assertEqual(self.rows('s.append(s[0]); n.append(n[0] + "#1")'), [('extra_column', TRAIN[0])])
        self.assertEqual(self.rows('s.pop(); n.pop()'), [('missing_column', TRAIN[2])])
        self.assertEqual(self.rows('s[1] = s[0]'), [('missing_column', TRAIN[1]), ('unknown_column', TRAIN[1])])  # 名前だけ合わせた差し替え
        self.assertEqual(self.rows('n[0] = "x"'), [('missing_column', TRAIN[0]), ('unknown_column', 'x')])

    def test_repeat_differs(self):
        extra = self.repo / 'extra'
        shutil.copytree(self.demos / 'train' / TRAIN[0], extra / 'train/e')
        self.index('train', ['e'], extra)
        self.config['elf_extra_demos'] = [dict(path='extra', repeat=2)]
        self.assertEqual(self.rows('pass', (0, [])), [])
        self.assertEqual(self.rows('s.pop(); n.pop()'), [('missing_column', 'e')])
        self.assertEqual(self.rows('s.append(s[-1]); n.append(n[-1])'), [('extra_column', 'e')])

    def test_demo_set_not_loaded(self):
        """config にあるのに学習入口が読まない手本フォルダ。"""
        self.config['extra_demos'] = [dict(path='extra')]
        shutil.copytree(self.demos / 'train' / TRAIN[0], self.repo / 'extra/train/e')
        self.index('train', ['e'], self.repo / 'extra')
        self.assertEqual(self.rows('pass'), [('missing_column', 'e')])

    def test_same_content_from_another_folder(self):
        """中身も名前も同じ手本を、検査していない場所から読む。後でその場所だけを変えられてしまう。"""
        shutil.copytree(self.demos / 'train' / TRAIN[0], self.repo / 'own' / TRAIN[0])
        got = self.rows(f's[0] = T.one(T.REPO / "own/{TRAIN[0]}")')
        self.assertIn(('unknown_source', TRAIN[0]), got)
        self.assertIn(('missing_column', TRAIN[0]), got)
        self.assertIn(('unknown_column', TRAIN[0]), got)
        self.assertIn('検査していない手本を読んだ: own/', self.out)
        elf = self.entry.with_name('elf_train.py')
        elf.write_text(ELF_TRAIN.replace("one(root / 'train' / r['case_id'])", "one((REPO / 'own' if r['case_id'] == '%s' else root / 'train') / r['case_id'])" % TRAIN[0]))
        got2 = self.rows('pass')
        self.assertIn(('unknown_source', TRAIN[0]), got2)
        self.assertIn(('missing_column', TRAIN[0]), got2)

    def test_same_case_two_files_repeat_swap_and_count_mismatch(self):
        """Sol 再確認 #2: 同名・同ハッシュの 2 ファイル間で列を付け替えても検出し、列数と名前数の不一致も違反 1 にする。"""
        extra = self.repo / 'extra'
        shutil.copytree(self.demos / 'train' / TRAIN[0], extra / 'train' / TRAIN[0])
        self.index('train', [TRAIN[0]], extra)
        self.config['elf_extra_demos'] = [dict(path='extra', repeat=2)]
        self.assertEqual(self.rows('pass', (0, [])), [])
        # extra の repeat=2 の 1 本を、同じケース名・同じ中身の base の列で置き換える
        got = self.rows('s[-1] = s[0]')
        self.assertEqual(got, [('extra_column', TRAIN[0]), ('missing_column', TRAIN[0])])
        # 列だけ 1 本削って名前を残す → 3 ではなく 1
        got2 = self.rows('s.pop()')
        self.assertIn(('column_count_mismatch', 'load_demos'), got2)

    def test_symlinked_npz_with_different_target_name(self):
        """Sol 最終確認 #2: observations.npz が別名ファイルへのシンボリックリンクでも出所を追跡できる。"""
        npz = self.demos / 'train' / TRAIN[0] / 'observations.npz'
        stored = npz.with_name('stored.npz')
        npz.rename(stored)
        npz.symlink_to(stored)
        self.assertEqual(self.rows('pass', (0, [])), [])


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
        r = subprocess.run([sys.executable, '-B', str(VERIFY), 'demos', str(root), '--deck', 'Map40B', '--only', '2,3', '--report-only', '--out', str(out)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.res = json.loads(out.read_text())
        self.assertEqual(self.failed(), ['3'])
        v, = self.res['checks']['3']['violations']
        self.assertEqual((v['case'], v['cards']), (REGRESSION, ['無限泡影', 'ヤミー☆サプライズ']))
        self.assertIn(REGRESSION, r.stdout)


class TestItem4(Base):
    """項目 4（再生）。偽のエンジンは、壊す前の手本の記録どおりに進む。"""

    def setUp(self):
        super().setUp()
        self.workers.side_effect = self.replay
        self.engine = {}  # {手本: FakeEngine の追加の引数}
        self.d = self.demos / 'train' / TRAIN[0]

    def replay(self, tasks, elf, expect, jobs):
        out = {}
        for t in tasks:
            d = Path(t['path'])
            self.assertEqual(t['sha'], [P.file_sha(d / 'observations.npz'), P.file_sha(d / 'record.json')])
            eng = FakeEngine(DEMOS / 'train' / d.name, **self.engine.get(d.name, {}))
            try:
                out[t['i']] = R.replay(eng.open, json.loads((d / 'record.json').read_text()), Z.load(d / 'observations.npz'))
            except R.Unsupported as exc:
                out[t['i']] = dict(uncheckable=str(exc))
        return out

    def only4(self, step, word=''):
        """項目 4 だけが、狙った 1 本の、狙った手で落ちる。"""
        self.assertEqual(self.run_mode(), (1, ['4']), self.out + self.err)
        v, = self.res['checks']['4']['violations']
        self.assertEqual((v['case'], v.get('step'), v['kind']), (TRAIN[0], step, P.REPLAY))
        self.assertIn(word, v['detail'])
        self.assertIn('直し方', self.out)
        self.assertIs(self.res['complete'], False)

    def restore(self):
        shutil.rmtree(self.d)
        shutil.copytree(DEMOS / 'train' / TRAIN[0], self.d)

    def test_same(self):
        self.assertEqual(self.run_mode(), (0, []), self.out + self.err)
        self.assertEqual(self.res['checks']['4']['counts']['再生した'], 3)
        self.assertNotIn('state_differences', self.res['checks']['3'])

    def relabel(self, step=None):
        """1 手だけ別の合法手に変える。項目 2・3 に触れないよう、同じメッセージの選択肢を選ぶ。"""
        e = Edit(self.d)
        for t, label in enumerate(e.labels):
            for i in range(e.a['actions_'][1][1]):
                o, now = e.option(t, i), e.option(t, label)
                if i != label and o[V.A_MSG] == now[V.A_MSG] and V.PHASE_END not in (o[V.A_PHASE], now[V.A_PHASE]) and o[V.A_ACT] != V.ACT_MSET:
                    struct.pack_into('<i', e.a['labels'][2], t * 4, i)
                    e.save()
                    return t, i
        self.fail('変えられる手がない')

    def test_label_changed(self):
        t, _ = self.relabel()
        self.only4(t, '選んだ番号がそろわない')

    def test_label_and_hist_changed(self):
        """番号の記録をすべて合わせ直しても、選択肢の中身か、次の観測で落ちる。似た手への読み替えはしない。"""
        t, i = self.relabel()
        rec = json.loads((self.d / 'record.json').read_text())
        at = [j for j, s in enumerate(FakeEngine(DEMOS / 'train' / TRAIN[0]).states) if s['n'] == t][0]
        rec['hist'][at], rec['mine'][t][0] = i, i
        self.edit_record(self.d, hist=rec['hist'], mine=rec['mine'])
        self.only4(t, '選択肢の中身が記録と違う')
        rec['mine'][t][1] = R.sig(FakeEngine.action(None, i))
        self.edit_record(self.d, mine=rec['mine'])
        self.only4(t + 1, '観測が記録と違う: cards_')

    def test_observation_byte(self):
        """1 バイトだけ変え、索引の sha256 も合わせ直す。"""
        e = Edit(self.d)
        for k, at in (('cards_', 11), ('global_', 1), ('actions_', 10), ('h_actions_', 5)):
            with self.subTest(k):
                self.restore()
                e = Edit(self.d)
                w = len(e.a[k][2]) // len(e.labels)
                e.a[k][2][4 * w + at] ^= 1
                e.save()
                self.index_sha()
                self.only4(4, f'観測が記録と違う: {k}')
        self.restore()
        e = Edit(self.d)
        e.a['chain'][2][4 * len(e.a['chain'][2]) // len(e.labels)] ^= 1
        e.save()
        self.only4(4, '観測が記録と違う: chain')

    def index_sha(self):
        rows = [dict(case_id=c, ok=True, npz_sha256=P.file_sha(self.demos / 'train' / c / 'observations.npz')) for c in TRAIN]
        (self.demos / 'train-index.json').write_text(json.dumps(rows))

    def test_board_seed_and_counts(self):
        rec = json.loads((self.d / 'record.json').read_text())
        for name, kw, step, word in (
                ('board', dict(board=[*rec['board'][:-1], POT]), None, '最終盤面'), ('board が 1 枚少ない', dict(board=rec['board'][1:]), None, '最終盤面'),
                ('seed', dict(seed=1), None, 'seed'), ('make の seed', dict(seed=1, make=dict(rec['make'], seed=1)), 0, '観測'),
                ('decisions', dict(decisions=5), None, 'decisions'), ('hist が短い', dict(hist=rec['hist'][:-1]), None, ''),
                ('mine が短い', dict(mine=rec['mine'][:-1]), len(rec['mine']) - 1, '選んだ番号')):
            with self.subTest(name):
                self.restore()
                self.edit_record(self.d, **kw)
                self.only4(step, word)

    def test_board_by_name(self):
        rec = json.loads((self.d / 'record.json').read_text())
        self.edit_record(self.d, board=[CARDS.name(c) for c in rec['board']])
        self.assertEqual(self.run_mode(), (0, []))

    def test_engine_changed(self):
        self.engine[TRAIN[0]] = dict(final=[POT])
        self.only4(None, '最終盤面')
        self.engine[TRAIN[0]] = dict(lua=2)
        self.only4(None, 'Lua エラーが 2 件')

    def test_missing_information(self):
        rec = json.loads((self.d / 'record.json').read_text())
        no_seed = {k: v for k, v in rec['make'].items() if k != 'seed'}
        for name, kw in (('fixture なし', dict(fixture=None)), ('make なし', dict(make=None)), ('board なし', dict(board=None)), ('make の seed なし', dict(make=no_seed)),
                         ('後攻', dict(seat=1)), ('相手の手がない手札誘発', dict(hist=None, handtrap='Droll', opponent_steps=None))):
            with self.subTest(name):
                self.restore()
                self.edit_record(self.d, **kw)
                self.assertEqual(self.run_mode(), (3, []), self.out + self.err)
                self.assertEqual(self.failed('uncheckable'), ['4'])
                self.assertIs(self.res['complete'], False)

    def to_fixture(self, opponent=None, own='mine'):
        """fixture 形式（自分は mine か trace、相手は opponent_steps かパス）に書き直す。own=None は、labels しか手順を持たない手本。"""
        mine = json.loads((DEMOS / 'train' / TRAIN[0] / 'record.json').read_text())['mine']
        trace = [[s['turn_count'], 4, s['message'], a['index'], a['act'], a['code'], a['effect'], a['spec'], a['place'], '-', dict(position=a['position'], n=len(s['actions']))]
                 for s in FakeEngine(DEMOS / 'train' / TRAIN[0]).states if s['n'] is not None for a in [s['actions'][s['idx']]]]
        self.edit_record(self.d, hist=None, mine=mine if own == 'mine' else None, trace=trace if own == 'trace' else None, opponent_steps=opponent)

    def relabel_last(self):
        """最後の手のラベルだけを、別の選択肢に変える（observations.npz は、その後に変わる観測を持たない）。"""
        e = Edit(self.d)
        t, label = len(e.labels) - 1, e.labels[-1]
        i = next(i for i in range(e.a['actions_'][1][1]) if i != label and e.option(t, i)[V.A_MSG] == e.option(t, label)[V.A_MSG])
        struct.pack_into('<i', e.a['labels'][2], t * 4, i)
        e.save()
        return t

    def test_last_label_changed(self):
        """Sol 指摘 4: 最後の手には後に続く観測がなく、盤面も変わらないので、独立した記録と比べないと気づけない。"""
        for own in ('hist', 'mine', 'trace'):
            with self.subTest(own):
                self.restore()
                if own != 'hist':
                    self.to_fixture(own=own)
                self.assertEqual(self.run_mode('--only', '4'), (0, []), self.out + self.err)
                t = self.relabel_last()
                self.assertEqual(self.run_mode('--only', '4'), (1, ['4']))
                v, = self.res['checks']['4']['violations']
                self.assertEqual((v['case'], v['step']), (TRAIN[0], t))
                self.assertIn('選んだ番号がそろわない', v['detail'])

    # ---- 学習側が後攻（seat=1）の手本: 両席の選択番号で再生し、終局か 3 ターン目のメインフェイズ開始時の状態を end と比べる
    def second(self, over=None, at=3, **end):
        """先攻の手本を、席を入れ替えた後攻の手本に書き直す。over は終局したときの勝者（None なら at ターン目の開始で終わる）。"""
        eng = FakeEngine(DEMOS / 'train' / TRAIN[0], final=[])
        for s in eng.states:
            s['to_play'] = 1 - s['to_play']
        eng.winner = over
        eng.states[-1].update(turn_count=at, message='select_idlecmd', phase=R.MAIN1, lp0=1200, lp1=7000, cards=[
            dict(controller=c, location=loc, sequence=q, code=code, position=pos)
            for c, loc, q, code, pos in ((1, R.MZONE, 5, LOLLI, 1), (1, R.SZONE, 0, IMPERM, 2), (0, R.FZONE, 0, CURTAIN, 1), (1, R.HAND, 0, ASH, 2), (0, R.HAND, 0, POT, 2))])
        if over is not None or end.pop('cut', False):
            eng.states.pop()  # 最後の手で対局が終わる
        want = dict(win=over == 1, done=True) if len(eng.states) == len(eng.rec['hist']) else dict(
            win=False, done=False, lp=7000, olp=1200, turn=3, hand=[ASH],
            field=[[0, R.FZONE, 0, CURTAIN, 1], [1, R.MZONE, 5, LOLLI, 1], [1, R.SZONE, 0, IMPERM, 2]])
        rec = {k: v for k, v in eng.rec.items() if k != 'board'} | dict(seat=1, end=want | end)
        return eng, rec, Z.load(DEMOS / 'train' / TRAIN[0] / 'observations.npz')

    def test_second_seat(self):
        for name, kw in (('3 ターン目の開始', {}), ('勝ち', dict(over=1)), ('負け', dict(over=0))):
            with self.subTest(name):
                eng, rec, a = self.second(**kw)
                self.assertEqual(R.kind_of(rec), 'second')
                self.assertEqual(R.replay(eng.open, rec, a), dict(ok=True, step=None, error=None, ends=[]))

    def test_second_seat_end_differs(self):
        for name, kw, word in (('自分の LP', dict(lp=6900), 'lp 再生 7000'), ('相手の LP', dict(olp=0), 'olp'), ('手札', dict(hand=[]), 'hand'),
                               ('盤面', dict(field=[[1, R.MZONE, 5, LOLLI, 1]]), 'field'), ('表示形式', dict(field=[
                                   [0, R.FZONE, 0, CURTAIN, 1], [1, R.MZONE, 5, LOLLI, 4], [1, R.SZONE, 0, IMPERM, 2]]), 'field'),
                               ('ターン', dict(turn=2), 'turn'), ('知らない項目', dict(memo=1), 'memo'),
                               ('勝敗', dict(over=1, win=False), 'win'), ('負けを勝ちと記録', dict(over=0, win=True), 'win'),
                               ('終局していないのに終局', dict(done=True, win=True), 'done'), ('終局したのに続きがある', dict(
                                   over=1, done=False, win=False, lp=1, olp=1, turn=3, field=[], hand=[]), 'done'),
                               ('勝敗なしの打ち切り', dict(cut=True), '打ち切られた'), ('2 ターン目の途中で終わる', dict(at=2), '2 ターン目が終わっていない')):
            with self.subTest(name):
                eng, rec, a = self.second(**kw)
                r = R.replay(eng.open, rec, a)
                self.assertEqual((r['ok'], r['step']), (False, None))
                self.assertIn(word, r['error'])

    def test_second_seat_boundary(self):
        """盤面も LP も変わらない余分な選択は、end の比較だけでは見つからない（Codex 再レビュー 2027-01-01、zeroday2nd-Artmage-2019）。"""
        for name, extra, over in (('相手がバトルへ移る', [5], None), ('相手の手の後に自分の手', [5, 0], None), ('T3 メイン開始後に終局勝ち', [5], 1)):
            with self.subTest(name):
                eng, rec, a = self.second()
                for i in extra:  # 余分な選択の後も、同じ盤面のまま続く
                    eng.states[-1]['idx'] = i
                    eng.states[-1]['actions'] = [eng.action(None, x) for x in range(i + 1)]
                    eng.states.append(dict(eng.states[-1], idx=0, phase=8, message='select_battlecmd'))
                if over is not None:
                    eng.states.pop()
                    eng.winner = over
                    rec = dict(rec, end=dict(win=over == 1, done=True), result='win')
                r = R.replay(eng.open, dict(rec, hist=rec['hist'] + extra), a)
                self.assertEqual((r['ok'], r['step']), (False, None))
                self.assertIn(f'余分な選択がある（hist の {len(rec["hist"])} 番目から {len(extra)} 手）', r['error'])
        for name, kw in (('ドローフェイズ', dict(phase=1, message='select_chain')), ('バトルフェイズ', dict(phase=8, message='select_battlecmd')),
                         ('自分の選択', dict(to_play=1)), ('チェーンの途中', dict(message='select_chain'))):  # 手前で終わる
            with self.subTest(name):
                eng, rec, a = self.second()
                eng.states[-1].update(kw)
                r = R.replay(eng.open, rec, a)
                self.assertEqual((r['ok'], r['step']), (False, None))
                self.assertIn('最初のメインフェイズではない', r['error'])

    def test_second_seat_result(self):
        for name, over, result, word in (('勝ち', 1, 'win', None), ('続いている', None, 'clear', None), ('続いているのに win', None, 'win', 'result win と'),
                                         ('勝ったのに clear', 1, 'clear', 'result clear と'), ('負けたのに win', 0, 'win', 'result win と'), ('負けたのに clear', 0, 'clear', 'result clear と')):
            with self.subTest(name):
                eng, rec, a = self.second(over=over)
                r = R.replay(eng.open, dict(rec, result=result), a)
                self.assertEqual((r['ok'], r['step']), (word is None, None))
                self.assertIn(word or '', r['error'] or '')
        for result in ('lose', None, 1, ['win']):
            with self.subTest(result), self.assertRaisesRegex(R.Unsupported, 'result'):
                eng, rec, a = self.second()
                R.replay(eng.open, dict(rec, result=result), a)

    def test_second_seat_moves_differ(self):
        eng, rec, a = self.second()
        mine = [j for j, s in enumerate(eng.states) if s['n'] is not None]
        other = [j for j, s in enumerate(eng.states[:-1]) if s['n'] is None]
        j, n = mine[3], 3
        hist = lambda j, i: dict(rec, hist=[*rec['hist'][:j], i, *rec['hist'][j + 1:]])
        bad_sig = [list(x) for x in rec['mine']]
        bad_sig[n][1] = [*bad_sig[n][1][:1], POT, *bad_sig[n][1][2:]]
        for name, r, step, word in (('自分の hist', hist(j, rec['hist'][j] + 1), n, '選んだ番号がそろわない'), ('mine の中身', dict(rec, mine=bad_sig), n, '選択肢の中身が記録と違う'),
                                    ('hist が短い', dict(rec, hist=rec['hist'][:-1]), None, ''), ('mine が短い', dict(rec, mine=rec['mine'][:-1]), None, ''),
                                    ('相手の hist', hist(other[0], 999), eng.states[other[0] + 1]['n'], '相手側の選択')):
            with self.subTest(name):
                got = R.replay(self.second()[0].open, r, a)
                self.assertFalse(got['ok'])
                self.assertIn(word, got['error'])
                if step is not None:
                    self.assertEqual(got['step'], step)
        eng.states = eng.states[:5]  # 記録の途中で対局が終わる
        self.assertIn('で対局が終わった', R.replay(eng.open, rec, a)['error'])

    def test_second_seat_missing_information(self):
        for name, kw in (('end なし', dict(end=None)), ('done なし', dict(end=dict(win=True))), ('終局していないのに盤面なし', dict(end=dict(win=False, done=False))),
                         ('hist なし', dict(hist=None)), ('mine なし', dict(mine=None)), ('seat 2', dict(seat=2)), ('seat true', dict(seat=True)), ('make なし', dict(make=None))):
            with self.subTest(name), self.assertRaises(R.Unsupported):
                eng, rec, a = self.second()
                R.replay(eng.open, rec | kw, a)

    def test_labels_only_is_uncheckable(self):
        """独立した記録がない fixture 形式は、書き換えの有無によらず検査できない。形の足りない記録も同じ。"""
        rec = json.loads((self.d / 'record.json').read_text())
        for change in (False, True):
            self.restore()
            self.to_fixture(own=None)
            if change:
                self.relabel_last()
            self.assertEqual(self.run_mode('--only', '4'), (3, []), self.out + self.err)
            self.assertEqual(self.failed('uncheckable'), ['4'])
            self.assertIn('独立した記録', self.out)
        for name, kw in (('番号だけ', dict(mine=[x[0] for x in rec['mine']])), ('空', dict(mine=[])), ('中身なし', dict(mine=[[x[0], None] for x in rec['mine']])),
                         ('番号のない trace', dict(mine=None, trace=[[1, 0, 'select_chain', 'Cancel', 0, 1]]))):
            with self.subTest(name):
                self.restore()
                self.edit_record(self.d, hist=None, **kw)
                self.assertEqual(self.run_mode('--only', '4'), (3, []))

    def test_own_record_is_replayed(self):
        """再生に使うのは独立した記録。labels と一緒に番号を書き換えても、中身の記録と合わない。"""
        for own in ('mine', 'trace'):
            with self.subTest(own):
                self.restore()
                self.to_fixture(own=own)
                t = self.relabel_last()
                rec = json.loads((self.d / 'record.json').read_text())
                rec[own][t][0 if own == 'mine' else 3] = Z.load(self.d / 'observations.npz')['labels'].values()[t]
                self.edit_record(self.d, **{own: rec[own]})
                self.only4(t, '選択肢の中身が記録と違う')
        self.restore()
        self.to_fixture()
        rec = json.loads((self.d / 'record.json').read_text())
        for mine, step in ((rec['mine'][:-1], len(rec['mine']) - 1), ([*rec['mine'], rec['mine'][-1]], len(rec['mine']))):
            self.edit_record(self.d, mine=mine)
            self.only4(step)

    def test_fixture_format(self):
        opp = [dict(chosen=FakeSession.ident(s['actions'][s['idx']]), turn=s['turn_count'], message=s['message'])
               for s in FakeEngine(DEMOS / 'train' / TRAIN[0]).states[:-1] if s['to_play'] == 1]
        self.assertGreater(len(opp), 1)
        for name, steps, own in (('相手はパス', None, 'mine'), ('相手の手の記録', opp, 'mine'), ('trace', opp, 'trace')):
            with self.subTest(name):
                self.to_fixture(steps, own)
                self.assertEqual(self.run_mode(), (0, []), self.out + self.err)
        self.to_fixture([*opp[:-1], dict(opp[-1], chosen=['Other', 999])])
        self.assertEqual(self.run_mode(), (1, ['4']))
        self.assertIn(f'相手の手 {len(opp) - 1}', self.res['checks']['4']['violations'][0]['detail'])
        self.to_fixture()
        t, _ = self.relabel()
        self.only4(t, '選んだ番号がそろわない')

    def test_waiver(self):
        self.edit_record(self.d, board=[POT])
        sha = P.file_sha(self.d / 'observations.npz')
        self.set_policy(policy(eval_sets=[self.heldout], case_waivers=[waiver(check=P.REPLAY, cases={TRAIN[0]: sha})]))
        self.assertEqual(self.run_mode(), (0, []))
        self.assertEqual((self.res['exceptions'][0]['demos'], self.res['complete']), (1, True))

    def test_end_state_is_compared(self):
        """項目 3 の補助確認: エンジンが Set を出さないのに、手札には伏せられるカードがある。記録だけで、合否は選択肢による。"""
        self.engine[TRAIN[0]] = dict(extra_hand=[self.alt.get(IMPERM, IMPERM), POT, ASH])
        self.assertEqual(self.run_mode(), (0, []))
        x, = self.res['checks']['3']['state_differences']
        self.assertEqual((x['case'], x['state'], x['offered']), (TRAIN[0], ['無限泡影'], []))
        self.assertIn('補助確認', self.out)

    def test_replay_from(self):
        first = self.repo / 'first.json'
        self.assertEqual(self.main('demos', self.demos, '--deck', 'Map40B', '--out', first), 0)
        self.workers.reset_mock()
        self.assertEqual(self.run_mode('--replay-from', first), (0, []))
        self.workers.assert_not_called()
        self.assertEqual(self.res['checks']['4']['counts'], {'手本': 3, '再生済み（--replay-from）': 3})
        self.assertIs(self.res['complete'], True)
        self.edit_record(self.d, board=[POT])  # 変わった手本だけを再生する
        self.assertEqual(self.run_mode('--replay-from', first), (1, ['4']))
        self.assertEqual(len(self.workers.call_args.args[0]), 1)
        self.restore()
        good = json.loads(first.read_text())

        def cert(**kw):
            x = {k: v for k, v in dict(good, **kw).items() if k != 'seal'}
            first.write_text(json.dumps(dict(x, seal=G.seal(x)), ensure_ascii=False))
        for name, kw in (('別のエンジン', dict(versions=dict(good['versions'], engine=dict(ENGINE, native='0' * 64)))), ('--report-only', dict(report_only=True)),
                         ('別の検査コード', dict(versions=dict(good['versions'], code={}))), ('不合格', dict(checks=dict(good['checks'], **{'4': dict(good['checks']['4'], status='fail')})))):
            with self.subTest(name):
                cert(**kw)
                self.workers.reset_mock()
                self.assertEqual(self.run_mode('--replay-from', first), (0, []))
                self.assertEqual(len(self.workers.call_args.args[0]), 3)
                self.assertIn('は使わない', self.out)
        first.write_text(json.dumps(dict(good, deck='x')))
        self.assertEqual(self.run_mode('--replay-from', first)[0], 2)

    def test_replay_from_after_the_observation_code_changed(self):
        """Sol 指摘 5: features() や EnvPreprocess の実装だけが変わった。以前の再生結果は使えない。"""
        copy = self.repo / 'observation'
        for k, p in G.OBSERVATION.items():
            shutil.copytree(p, copy / k, ignore=lambda d, names: [n for n in names if not n.endswith('.py') and not (Path(d) / n).is_dir()]) if p.is_dir() \
                else (copy.mkdir(exist_ok=True), shutil.copy(p, copy / k))
        first = self.repo / 'first.json'
        with mock.patch.object(G, 'OBSERVATION', {k: copy / k for k in G.OBSERVATION}):
            self.assertEqual(self.main('demos', self.demos, '--deck', 'Map40B', '--out', first), 0)
            for path in (copy / 'features', copy / 'witness', copy / 'ygoai/rl/env.py', copy / 'ygoenv/registration.py'):
                with self.subTest(path.name):
                    good = path.read_text()
                    self.workers.reset_mock()
                    self.assertEqual(self.run_mode('--replay-from', first), (0, []))
                    self.workers.assert_not_called()
                    path.write_text(good + '# x\n')
                    self.assertEqual(self.run_mode('--replay-from', first), (0, []))
                    self.assertEqual(len(self.workers.call_args.args[0]), 3)
                    self.assertIn('observation', self.out)
                    path.write_text(good)
            (copy / 'features').unlink()
            self.assertEqual(self.run_mode()[0], 3)
        self.assertEqual(set(self.workers.call_args.args[2]), {*ENGINE, *G.OBSERVATION})  # 再生プロセスが読み込んだものとも比べる

    def test_workers_unavailable(self):
        self.workers.side_effect = R.Unsupported('エンジンを読み込めない')
        self.assertEqual(self.run_mode(), (3, None))

    # ---- 反実仮想（再生せず、専用の検査の報告と照合する）
    def frozen(self):
        """<抽出>/validate_report.json と <抽出>/frozen/{manifest.json,train-index.json,train/} を作る。"""
        root = self.repo / 'pilot/frozen'
        shutil.copytree(DEMOS / 'train' / TRAIN[0], root / 'train/cf-1')
        self.edit_record(root / 'train/cf-1', branch=dict(at=3), search=dict(k=64), fixture=None, make=None, hist=None, mine=None, t1_ledger_sha256='a' * 64)
        self.index('train', ['cf-1'], root)
        self.demos = root
        return root

    def report(self, root, *, row=None, top=None, manifest=None):
        shas = {f: P.file_sha(root / 'train/cf-1' / f) for f in ('observations.npz', 'record.json')}
        rep = dict(dict(cases=[dict(dict(case_id='cf-1', ok=True, errors=[], files_sha256=shas), **(row or {}))], t1_ledger_sha256='a' * 64), **(top or {}))
        (root.parent / 'validate_report.json').write_text(json.dumps(rep))
        files = {f'train/cf-1/{f}': s for f, s in shas.items()} | {'train-index.json': P.file_sha(root / 'train-index.json')}
        man = dict(dict(files=files, validate_report_sha256=P.file_sha(root.parent / 'validate_report.json')), **(manifest or {}))
        (root / 'manifest.json').write_text(json.dumps(man))
        R._json.cache_clear()

    def test_counterfactual(self):
        root = self.frozen()
        self.assertEqual(self.demos_mode('--only', '4'), (3, []))  # 報告がない
        self.report(root)
        self.assertEqual(self.demos_mode('--only', '4'), (0, []), self.out)
        self.workers.assert_not_called()
        self.assertEqual(set(self.res['inputs']['report']), {'pilot/frozen/manifest.json', 'pilot/validate_report.json'})
        for name, kw, want in (('検査に不合格', dict(row=dict(ok=False, errors=['x'])), 1), ('報告の sha256 が違う', dict(row=dict(files_sha256={'observations.npz': '0', 'record.json': '0'})), 1),
                               ('台帳が違う', dict(top=dict(t1_ledger_sha256='b' * 64)), 1), ('索引が違う', dict(manifest=dict(files={})), 1),
                               ('報告が差し替わった', dict(manifest=dict(validate_report_sha256='0')), 1), ('報告に載っていない', dict(row=dict(case_id='cf-2')), 3),
                               ('動作確認用の報告', dict(top=dict(smoke=True)), 3),
                               ('manifest に報告の sha256 がない', dict(manifest=dict(validate_report_sha256=None)), 3)):
            with self.subTest(name):
                self.report(root, **kw)
                self.assertEqual(self.demos_mode('--only', '4')[0], want, self.out)
        self.report(root)
        path = root / 'manifest.json'  # Sol 指摘 6: 旧形式（項目そのものがない）で報告書を差し替える
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != 'validate_report_sha256'}))
        for change in ({}, dict(note='差し替え')):
            rep = root.parent / 'validate_report.json'
            rep.write_text(json.dumps(dict(json.loads(rep.read_text()), **change)))
            R._json.cache_clear()
            self.assertEqual(self.demos_mode('--only', '4'), (3, []), self.out)
            self.assertIn('validate_report_sha256 がない', self.out)
        self.report(root)
        e = Edit(root / 'train/cf-1')
        e.a['cards_'][2][0] ^= 1
        e.save()
        self.assertEqual(self.demos_mode('--only', '4'), (1, ['4']))


class TestWorkers(unittest.TestCase):
    """再生プロセスとのやりとり（本物の run_workers と、偽の再生プロセス）。"""
    WORKER = '''
import json, os, sys
tasks = [json.loads(x) for x in sys.stdin]
mode = open(sys.argv[2] + '/mode').read()
if mode == 'import':
    sys.exit(1)
print(json.dumps(dict(ready=dict(native='x' if mode == 'other' else 'n'))), flush=True)
for t in tasks:
    if t['path'] == 'crash':
        os.abort()
    if t['path'] == 'error':
        print(json.dumps(dict(i=t['i'], uncheckable='e')), flush=True); sys.exit(1)
    if mode == 'quit' and t['i'] == 1:
        sys.exit(0)
    print(json.dumps(dict(i=t['i'], ok=True)), flush=True)
'''

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        (self.d / 'replay.py').write_text(self.WORKER)
        patch = mock.patch.object(R, 'HERE', self.d)
        patch.start()
        self.addCleanup(patch.stop)

    def go(self, paths, mode='', jobs=1):
        (self.d / 'mode').write_text(mode)
        return R.run_workers([dict(i=i, path=p) for i, p in enumerate(paths)], self.d, dict(native='n'), jobs)

    def test_crash_marks_only_the_culprit(self):
        for jobs in (1, 2, 9):
            got = self.go(['a', 'crash', 'b', 'error', 'crash', 'c'], jobs=jobs)
            self.assertEqual([i for i in range(6) if got[i].get('ok')], [0, 2, 5])
            self.assertIn('エンジンが落ちた', got[1]['uncheckable'])
            self.assertEqual(got[3], dict(uncheckable='e'))

    def test_engine_must_be_the_standard_one(self):
        for mode, word in (('other', '標準と違う: native'), ('import', '読み込めない'), ('quit', '途中で終わった')):
            with self.subTest(mode), self.assertRaisesRegex(R.Unsupported, word):
                self.go(['a', 'b', 'c'], mode)


REAL_WORK = REPO / 'experiments/verify-item4-20261225'
SECOND = REPO / 'experiments/sb-zeroday-20270101/demos_2nd_v4'


@unittest.skipUnless(READY and os.environ.get('ARTMAGE_PRIVATE_RUNTIME'), '学習用コンテナの中だけ（本物のエンジンが要る）')
class TestRealEngine(unittest.TestCase):
    """本物のエンジンで、手本を 1 か所ずつ壊して再生する。"""
    FORMATS = {'hist': (DEMOS, TRAIN[0], {}), 'mine': (DEMOS, TRAIN[0], dict(hist=None)),
               'trace': (REPO / 'experiments/curtain-yummy-ai-20261216/CurtainYummyMap/demos', None, {}),
               'second': (SECOND, None, {}), 'second-clear': (SECOND, 'zeroday2nd-Artmage-2019', {})}  # 学習側が後攻（2 ターン目に勝つ／3 ターン目の開始まで）
    LABELS_ONLY = (REPO / 'experiments/auto-demo-20261215/elfnotes/openings-v1/base', None, {})  # 自分の手の独立した記録がない

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d, self.n = Path(tmp.name), 0
        self.tasks, self.want = [], {}

    def add(self, name, want, kind='hist', change=None, **rec):
        root, case, base = self.FORMATS.get(kind, self.LABELS_ONLY)
        rec = {**base, **rec}
        case = case or next(r['case_id'] for r in json.loads((root / 'train-index.json').read_text()) if r['ok'])
        d = self.d / str(len(self.tasks))
        shutil.copytree(next(p for s in ('train', 'validation') if (p := root / s / case).is_dir()), d)
        if change:
            e = Edit(d)
            change(e)
            e.save()
        if rec:
            r = json.loads((d / 'record.json').read_text())
            r.update({k: v(r) if callable(v) else v for k, v in rec.items()})
            (d / 'record.json').write_text(json.dumps(r))
        i = len(self.tasks)
        self.want[i] = (f'{kind}: {name}', want)
        self.tasks.append(dict(i=i, path=str(d), sha=[P.file_sha(d / 'observations.npz'), P.file_sha(d / 'record.json')]))

    def test_broken_demos(self):
        self.broken('hist', 'mine', 'trace', 'labels だけ')

    @unittest.skipUnless((SECOND / 'train-index.json').is_file(), '後攻の手本がない')
    def test_broken_second_seat(self):
        """ENGINE_DECKS は experiments/sb-zeroday-20270101/second/engine-decks（手本と同じデッキ）で動かす。"""
        self.broken('second', 'second-clear')

    def broken(self, *kinds):
        def other_label(e):
            for t, label in enumerate(e.labels):
                i = next((i for i in range(128) if i != label and e.option(t, i)[V.A_MSG] == e.option(t, label)[V.A_MSG]), None)
                if i is not None:
                    struct.pack_into('<i', e.a['labels'][2], t * 4, i)
                    return
            self.fail('変えられる手がない')

        def last_label(e):
            t, label = len(e.labels) - 1, e.labels[-1]
            i = next(i for i in range(128) if i != label and e.option(t, i)[V.A_MSG] == e.option(t, label)[V.A_MSG])
            struct.pack_into('<i', e.a['labels'][2], t * 4, i)

        def byte(k):
            def change(e):
                e.a[k][2][3 * (len(e.a[k][2]) // len(e.labels)) + 1] ^= 1
            return change
        for kind in [k for k in kinds if k in self.FORMATS]:
            self.add('そのまま', 'ok', kind)
            self.add('labels を 1 手変える', 'fail', kind, other_label)
            self.add('最後の labels だけ変える', 'fail', kind, last_label)
            for k in R.OBS:
                self.add(f'{k} を 1 バイト変える', 'fail', kind, byte(k))
            if kind.startswith('second'):
                self.add('勝敗だけ変える', 'fail', kind, end=lambda r: dict(r['end'], win=not r['end']['win']))
                self.add('終局の記録を消す', 'uncheckable', kind, end=None)
                self.add('両席の選択番号の先頭を変える', 'fail', kind, hist=lambda r: [r['hist'][0] + 1, *r['hist'][1:]])
                self.add('result だけ変える', 'fail', kind, result=lambda r: {'win': 'clear', 'clear': 'win'}[r['result']])
                self.add('知らない result', 'uncheckable', kind, result='draw')
                self.add('最後の選択を消す', 'fail', kind, hist=lambda r: r['hist'][:-1])
                for i in (0, 5):  # Artmage-2019 の 5 は、相手がバトルフェイズへ移る選択（盤面も LP も変わらない）
                    self.add(f'hist の末尾に余分な選択 {i} を足す', 'fail', kind, hist=lambda r, i=i: [*r['hist'], i])
            else:
                self.add('board だけ変える', 'fail', kind, board=lambda r: [*r['board'][:-1], POT if type(r['board'][0]) is int else CARDS.name(POT)])
            self.add('シードだけ変える', 'fail', kind, seed=lambda r: r['make']['seed'] + 1)
            place, loc = ('手札', R.HAND) if kind == 'second-clear' else ('山札', 1)  # Artmage-2019 では、山札の最後の 1 枚は引かず見えもしないので、観測に出ない
            self.add(f'fixture の自分の{place}の 1 枚を変える', 'fail', kind, fixture=lambda r, loc=loc: [[POT, *x[1:]] if j == max(
                j for j, y in enumerate(r['fixture']) if y[1] == (r.get('seat') or 0) and y[3] == loc) else x for j, x in enumerate(r['fixture'])])
            self.add('fixture を消す', 'uncheckable', kind, fixture=None)
            self.add('デッキがない', 'uncheckable', kind, make=lambda r: dict(r['make'], deck2='NoSuchDeck'))
            self.add('最後にもう一度そのまま', 'ok', kind)
        if 'labels だけ' in kinds:
            self.add('そのまま', 'uncheckable', 'labels だけ')
            self.add('最後の labels だけ変える', 'uncheckable', 'labels だけ', last_label)
        got = R.run_workers(self.tasks, REPO / V.ELF_CODE, G.engine_sha() | G.observation_sha(), 2)
        for i, (name, want) in self.want.items():
            with self.subTest(name):
                r = got[i]
                self.assertEqual('uncheckable' if 'uncheckable' in r else 'ok' if r['ok'] else 'fail', want, r)
            print(name, '→', r.get('uncheckable') or (r['ok'], r['step'], r['error']), file=sys.stderr)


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
