"""Tests for scripts/board_sim_compare_decks.py（候補構築の等条件比較）。標準ライブラリだけで動き、通信・bwrap・本物のエンジン・cards.cdb は使わない。"""
from collections import Counter
import contextlib
import dataclasses
import hashlib
import io
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import board_sim_compare_decks as B  # noqa: E402

D, F, K, M, R, S = B.D, B.F, B.K, B.M, B.R, B.S
VERSION = D.LATEST_ENGINE
# 架空のデッキ: メイン 1001〜1013 が 3 枚ずつと 1014 が 1 枚、EX 2001〜2015。1051 は 1001 のイラスト違い。1020 は候補の差し替え用
STARTER, PAIR_A, PAIR_B, TRAP, BRICK, ALT, SWAP = 1001, 1002, 1003, 1004, 1014, 1051, 1020
MAIN = [c for c in range(1001, 1014) for _ in range(3)] + [BRICK]
EXTRA = list(range(2001, 2016))
SWAPPED = ([*MAIN[:-1], SWAP], EXTRA)
SPLIT = [1005, 1006, 1007, 1008, 1009]
BLOBS = {name: name.encode() for name in D.ENGINE_FILES} | {'cards.json': json.dumps(
    [[c, 0, 0x21 if c < 2000 else 0x41, f'カード{c}', 1] for c in (*range(1001, 1021), *EXTRA)]).encode()}
DIGESTS = {name: hashlib.sha256(data).hexdigest() for name, data in BLOBS.items()}


def has_starter(hand):
    return STARTER in hand or PAIR_A in hand and bool(hand & {PAIR_B, 1010})


CONFIG = K.DeckConfig(
    name='fake', deck='Fake', family='fake', ydk='decks/fake.ydk', judge=lambda board, acts: K.Judgement({}, []), has_starter=has_starter,
    goals=(K.Goal('core', '核', (1012,)), K.Goal('full', 'フル', (1012, 2001))), main_recipe=dict(Counter(MAIN)), extra_recipe=dict(Counter(EXTRA)))


def norm(code):
    return STARTER if code == ALT else code


def key(codes):
    return F.hand_key('fake', list(codes), norm)


def brute(main, rule, traps, garnets):
    """全部の組み合わせを 1 つずつ見る。"""
    out = Counter()
    for hand in combinations(main, 5):
        cards, held = frozenset(hand), sum(c in traps for c in hand)
        starter, bad = rule(cards), bool(cards & garnets)
        out.update(total=1, starter=starter, garnet=bad, both=starter and bad, sum=held, **{f'n{held}': 1})
    return out


class ExactTest(unittest.TestCase):
    def check(self, main, starter, rule, traps=frozenset({TRAP, 1005}), garnets=frozenset({BRICK, 1005})):
        want, got = brute(main, rule, traps, garnets), B.exact_hands(main, starter, traps, garnets)
        total = want['total']
        self.assertEqual(got['hands'], total)
        self.assertEqual(got['starter'], {'ways': want['starter'], 'rate': want['starter'] / total})
        self.assertEqual(got['no_starter']['ways'], total - want['starter'])
        self.assertEqual(got['hand_traps']['ways_by_count'], [want[f'n{n}'] for n in range(6)])
        self.assertEqual(got['hand_traps']['expected'], want['sum'] / total)
        self.assertEqual((got['hand_traps']['at_least_1']['ways'], got['hand_traps']['at_least_2']['ways']), (total - want['n0'], total - want['n0'] - want['n1']))
        self.assertEqual((got['garnet']['drawn']['ways'], got['garnet']['with_starter']['ways']), (want['garnet'], want['both']))

    def test_matches_brute_force(self):
        small = [STARTER] * 2 + [PAIR_A] * 3 + [PAIR_B] * 2 + [TRAP] * 3 + [1005] * 2 + [BRICK] + [1006] * 3 + [1010]
        self.check(small, B.config_starter(CONFIG, set(small)), has_starter)
        single = [STARTER, PAIR_A, PAIR_B, TRAP, *range(1005, 1019)]  # 全部 1 枚ずつ
        self.check(single, B.config_starter(CONFIG, set(single)), has_starter)

    def test_listed_starter_matches_brute_force(self):
        main = [1, 1, 2, 2, 2, 3, 3, 4, 5, 5, 6, 6, 7, 8, TRAP, TRAP, TRAP, 1005, BRICK, 9]
        for text in ('1', '1,2+3', '2+3,2+4,2+5', '2+3+4,5+6', '1+2,2+3,3+1', '1,1+2,7+8', '2+3,4+3,2+5,4+5', f'2+{TRAP},{BRICK}+3'):
            clauses = B.parse_starter(text)
            self.check(main, B.listed_starter(clauses), lambda hand: any(c <= hand for c in clauses))

    def test_same_partners_are_merged(self):
        starter = B.listed_starter(B.parse_starter('1,2,3+5,3+6,1+9'))
        self.assertEqual(len(set(starter.group.values())), 3)  # {1, 2}・{3}・{5, 6}
        self.assertNotIn(9, starter.group)  # 1 だけで初動なので、1+9 は要らない

    def test_registered_sacred_beasts_census(self):
        """2027-01-01 の両構築の全初手調査（658,008 通り）で数えた値と同じ。"""
        for name, traps in (('sb-hydra-20270101', [65780, 209300, 236600, 118300, 26026, 2002]), ('sb-zeroday-20270101', [80730, 228150, 228150, 100386, 19305, 1287])):
            config = K.CONFIGS[name]
            main = list(Counter(config.main_recipe).elements())
            got = B.exact_hands(main, B.config_starter(config, set(main)), K.SACRED_BEASTS_HAND_TRAPS, {8662794})
            self.assertEqual((got['hands'], got['no_starter']['ways'], got['hand_traps']['ways_by_count']), (658008, 54285, traps))
            self.assertEqual(got['garnet']['drawn']['ways'], 82251 if 'zeroday' in name else 0)

    def test_largest_deck(self):
        main = [c for c in range(1, 21) for _ in range(3)]
        got = B.exact_hands(main, B.listed_starter(B.parse_starter('1,2,3+4')), {5, 6}, set())
        self.assertEqual(got['hands'], 5461512)
        self.assertAlmostEqual(got['hand_traps']['expected'], 5 * 6 / 60, places=12)
        self.assertIsNone(got['garnet'])

    def test_relevant_cards(self):
        codes = set(MAIN)
        for rule, want in ((has_starter, {STARTER, PAIR_A, PAIR_B, 1010}), (lambda h: bool({1005, 99} & h), {1005}), (lambda h: not h.isdisjoint({1006}), {1006}),
                           (lambda h: 1005 in h and 1006 in h and 1007 in h and 1008 in h and 1009 in h, {*range(1005, 1010)}), (lambda h: False, set()),
                           (lambda h: len(h) < 4, codes), (lambda h: {1005, 1006} <= h, codes), (lambda h: h.issuperset({1005}), codes), (lambda h: isinstance(h, frozenset), codes)):
            self.assertEqual(B.relevant_cards(rule, codes, 'x'), want)
        for rule in (lambda h: isinstance(h, frozenset) and 1005 in h, lambda h: type(h) is frozenset and 1005 in h and 1006 in h,
                     lambda h: 1007 in h or isinstance(h, frozenset) and 1005 in h):  # 記録役では、見る札を見落とす
            self.assertEqual(B.relevant_cards(rule, codes, 'x'), codes)
            with self.assertRaisesRegex(M.InputError, '上限'):
                B.relevant_cards(rule, set(range(990, 1030)), 'x')
        with self.assertRaisesRegex(M.InputError, '上限'):  # 見る札が分からず、数えきれない
            B.relevant_cards(lambda h: len(h) < 4, set(range(60)), 'x')

    def test_opaque_rule_is_still_exact(self):
        main = [1001] * 3 + [1002] * 3 + [1003] * 3 + [TRAP] * 3 + [1005, BRICK]
        for rule in (lambda hand: len(hand) <= 3, lambda hand: isinstance(hand, frozenset) and STARTER in hand):
            config = dataclasses.replace(CONFIG, has_starter=rule)
            self.check(main, B.config_starter(config, set(main)), rule)

    def test_wilson(self):
        for hits, of, low, high in ((0, 10, 0.0, 0.27753), (10, 10, 0.72247, 1.0), (5, 10, 0.23659, 0.76341), (81, 263, 0.25529, 0.36621), (3, 3, 0.43850, 1.0)):
            got = B.wilson(hits, of)
            self.assertAlmostEqual(got[0], low, places=4)
            self.assertAlmostEqual(got[1], high, places=4)
        self.assertIsNone(B.wilson(0, 0))


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name).resolve()
        self.cdb, self.engine, self.out = self.d / 'cards.cdb', self.d / 'engine', self.d / 'out'
        con = sqlite3.connect(self.cdb)
        con.execute('CREATE TABLE datas(id, alias, type)')
        con.execute('CREATE TABLE texts(id, name)')
        for c in (*range(1001, 1021), ALT, *EXTRA):
            con.execute('INSERT INTO datas VALUES(?,?,?)', (c, norm(c) if c == ALT else 0, 0x41 if c > 2000 else 0x21))
            con.execute('INSERT INTO texts VALUES(?,?)', (c, f'カード{norm(c)}'))
        con.commit()
        con.close()
        self.write('policy/common.json', {'schema': 1, 'hand_traps': [{'code': TRAP, 'name': 'カード1004'}], 'gpu_tools': []})
        self.write('policy/Fake.json', {'schema': 1, 'deck': 'Fake', 'hand_family': 'fake', 'eval_sets': [{'path': 'eval.json', 'key': 'hands', 'role': 'heldout'}], 'rule_exceptions': [], 'case_waivers': []})
        self.write('eval.json', {'hands': [SPLIT]})
        for name, data in BLOBS.items():
            self.write(f'engine/{VERSION}/{name}', data.decode())
        self.base = self.ydk('decks/fake.ydk')
        self.swap = self.ydk('swap.ydk', [*MAIN[:-1], SWAP])
        self.extra = self.ydk('extra.ydk', extra=EXTRA[:-1])
        self.solved, self.answer = [], lambda share: 'found' if STARTER in share['hand'] else 'not_found'
        hand_traps = R.load_hand_traps
        which = shutil.which
        for patch in (mock.patch.object(D, 'ASSETS', self.d), mock.patch.dict(K.CONFIGS, {'fake': CONFIG}), mock.patch.dict(D.ENGINE_SHA256, {VERSION: DIGESTS}),
                      mock.patch.object(R, 'load_hand_traps', side_effect=lambda cards: hand_traps(cards, self.d / 'policy/common.json')),
                      mock.patch.object(shutil, 'which', side_effect=lambda name: sys.executable if name == 'node' else which(name)),
                      mock.patch.object(D, 'find_sandbox', return_value=['box', '--']), mock.patch.object(S, 'solve', side_effect=self.solve),
                      mock.patch.object(D, 'download', side_effect=AssertionError('通信してはいけない'))):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, name, value):
        path = self.d / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), encoding='utf-8')
        return path

    def ydk(self, name, main=MAIN, extra=EXTRA):
        return self.write(name, '\n'.join(['#main', *map(str, main), '#extra', *map(str, extra), '!side', '']))

    def solve(self, share, ctx):
        """board_sim_search.solve の代わり。answer が状態か、起こす例外を返す。"""
        status = self.answer(share)
        if isinstance(status, BaseException):
            raise status
        self.solved.append((tuple(share['main']), tuple(share['extra']), tuple(share['hand']), tuple(share['goal']['field'])))
        proven = status == 'proven'
        row = {'status': 'not_found' if proven else status, 'reason': None, 'proven': proven, 'nodes': 1, 'elapsed_ms': 1000, 'budget_used': ctx.budget['timeout']}
        if status != 'found':
            return row, None
        return {**row, 'url': S.route_url(share, [0], ctx), 'route': [0]}, {'route': {'raw': [0]}}

    def run_cli(self, *argv, want=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = B.main([*map(str, argv), '--cdb', str(self.cdb)], policy_dir=self.d / 'policy')
        self.assertEqual(code, want, err.getvalue())
        return err.getvalue() if want > 1 else out.getvalue()

    def exact(self, *argv, want=0):
        out = self.d / 'exact.json'
        out.unlink(missing_ok=True)
        text = self.run_cli('exact', *argv, '--out', out, want=want)
        self.assertEqual(out.exists(), not want)
        return text if want else json.loads(out.read_text(encoding='utf-8'))

    def sample(self, *argv, decks=None, count=30, want=0, out=None):
        decks = decks or ['--config', 'fake', '--deck', f'B={self.swap}', '--rules', 'fake']
        return self.run_cli('sample', *decks, '--count', count, '--offline', '--engine-dir', self.engine, '--out', out or self.out, *argv, want=want)

    def load(self, name):
        return json.loads((self.out / name).read_text(encoding='utf-8'))

    def rows(self, kind='result'):
        return [r for r in map(json.loads, (self.out / 'rows.jsonl').read_text(encoding='utf-8').splitlines()) if r['type'] == kind]


class ExactCliTest(Base):
    def test_report(self):
        got = self.exact('--config', 'fake', '--deck', f'差し替え={self.swap}', '--deck', f'EX={self.extra}', '--rules', 'fake', '--garnet', BRICK)
        self.assertEqual([d['label'] for d in got['decks']], ['fake', '差し替え', 'EX'])
        self.assertEqual(got['diff'], {'main': [{'code': BRICK, 'name': 'カード1014', 'counts': {'fake': 1, '差し替え': 0, 'EX': 1}},
                                                {'code': SWAP, 'name': 'カード1020', 'counts': {'fake': 0, '差し替え': 1, 'EX': 0}}],
                                       'extra': [{'code': 2015, 'name': 'カード2015', 'counts': {'fake': 1, '差し替え': 1, 'EX': 0}}]})
        a, b, c = got['decks']
        self.assertEqual(a['hand_trap_cards'], [{'code': TRAP, 'name': 'カード1004', 'copies': 3}])
        self.assertEqual((a['exact']['garnet']['drawn']['rate'], b['exact']['garnet']['drawn']['ways']), (5 / 40, 0))
        self.assertEqual(a['exact'], c['exact'])
        self.assertEqual(a['main_multiset_sha256'], c['main_multiset_sha256'])
        self.assertNotEqual(a['extra_multiset_sha256'], c['extra_multiset_sha256'])

    def test_starter_options(self):
        decks = ['--config', 'fake', '--deck', f'B={self.swap}']
        self.assertEqual([d['exact']['starter'] is None for d in self.exact(*decks)['decks']], [False, True])  # 定義の無い構築は「-」
        self.assertIn('-', self.run_cli('exact', *decks))
        got = self.exact(*decks, '--starter', f'{ALT},{PAIR_A}+{PAIR_B}', '--starter', f'{PAIR_A}+1010')
        want = self.exact(*decks, '--rules', 'fake')
        self.assertEqual([d['exact']['starter'] for d in got['decks']], [d['exact']['starter'] for d in want['decks']])

    def test_alt_art_and_order_do_not_matter(self):
        alt = self.ydk('alt.ydk', [ALT, *reversed(MAIN[1:])], list(reversed(EXTRA)))
        got = self.exact('--config', 'fake', '--deck', f'絵違い={alt}', '--rules', 'fake')
        self.assertEqual(got['diff'], {'main': [], 'extra': []})
        a, b = got['decks']
        self.assertEqual((a['main_multiset_sha256'], a['extra_multiset_sha256']), (b['main_multiset_sha256'], b['extra_multiset_sha256']))

    def test_bad_input(self):
        good = ['--deck', f'A={self.base}', '--deck', f'B={self.swap}']
        for name, main, extra in (('39', MAIN[:-1], EXTRA), ('61', [*MAIN, *([1015, 1016, 1017, 1018, 1019, 1020] * 3), 1014, 1014, 1014], EXTRA), ('4copies', [*MAIN, 1001], EXTRA),
                                  ('alias', [*MAIN, ALT], EXTRA), ('ex16', MAIN, [*EXTRA, 2001]), ('wrong_part', [*MAIN, 2001], EXTRA)):
            self.exact('--deck', f'A={self.base}', '--deck', f'B={self.ydk("bad.ydk", main, extra)}', want=2)
            self.assertTrue(name)
        text = self.base.read_text(encoding='utf-8')
        for bad in (text.replace('\n', '\r\n'), text.replace('1005\n', '1005 \n', 1), text.replace('1005\n', '1005\n\n', 1)):  # エンジンが別のデッキとして読む
            self.exact('--deck', f'A={self.base}', '--deck', f'B={self.write("bad.ydk", bad)}', want=2)
        for argv in (['--config', 'fake'], ['--config', 'fake', '--config', 'fake'], ['--config', 'none', *good], [*good, '--rules', 'none'], [*good, '--starter', '1019'],
                     [*good, '--garnet', '1019'], [*good, '--starter', f'{STARTER}+{ALT}'], [*good, '--starter', f'{PAIR_A},{PAIR_B}+{ALT}+{STARTER}'],
                     ['--deck', f'A={self.d}/none.ydk', *good[2:]]):
            self.exact(*argv, want=2)
        for argv in (['--deck', 'x'], ['--deck', '=x'], ['--starter', 'a'], ['--starter', '1+1'], ['--starter', '1++2'], ['--starter', ''], ['--garnet', '0'], ['--garnet', '1,,2']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                B.main(['exact', *good, *argv])
        self.ydk('decks/fake.ydk', [*MAIN[:-1], SWAP])  # 登録した構築と違う中身
        self.exact('--config', 'fake', '--deck', f'B={self.swap}', want=2)

    def test_cdb_path(self):
        for ch in '?#%':
            bad = self.d / f'a{ch}b.cdb'
            shutil.copy(self.cdb, bad)
            self.cdb = bad
            self.assertIn('使えません', self.exact('--deck', f'A={self.base}', '--deck', f'B={self.swap}', want=2))

    def test_out_is_protected(self):
        argv = ['exact', '--deck', f'A={self.base}', '--deck', f'B={self.swap}', '--out']
        (self.d / 'real').mkdir()
        (self.d / 'link').symlink_to(self.d / 'real')
        (self.d / 'dangling').symlink_to(self.d / 'real/none')
        kept = self.write('kept.json', 'もとの中身')
        for out in (kept, self.d / 'dangling', self.d / 'link/x.json', self.d / 'real/../x.json', self.d / 'none/x.json', self.d / 'real'):
            self.run_cli(*argv, out, want=2)
        self.assertEqual((kept.read_text(encoding='utf-8'), list((self.d / 'real').iterdir())), ('もとの中身', []))
        load = B.load_decks

        def raced(*args):  # 計算の間に、同じ名前で作られた
            self.write('raced.json', '先客')
            return load(*args)
        with mock.patch.object(B, 'load_decks', side_effect=raced):
            self.run_cli(*argv, self.d / 'raced.json', want=2)
        self.assertEqual((self.d / 'raced.json').read_text(encoding='utf-8'), '先客')
        self.assertEqual([p.name for p in self.d.iterdir() if p.name.endswith('.tmp')], [])


class DealTest(unittest.TestCase):
    def test_excluded_hands_never_appear(self):
        small = [1, 1, 2, 3, 4, 5, 6]
        everything = {key(h) for h in combinations(small, 5)}
        excluded = set(sorted(everything)[::2])
        hands, redrawn = B.deal(small, 300, 1, key, excluded)
        self.assertEqual({h['key'] for h in hands}, everything - excluded)
        self.assertGreater(redrawn, 0)
        self.assertEqual(hands[:50], B.deal(small, 50, 1, key, excluded)[0])  # 手数を変えても、先頭は同じ
        self.assertNotEqual(hands[:50], B.deal(small, 50, 2, key, excluded)[0])
        with mock.patch.object(B, 'MAX_REDRAWS', 20), self.assertRaises(M.InputError):
            B.deal(small, 1, 1, key, everything)

    def test_same_positions_across_decks(self):
        a, b = (SimpleNamespace(main=sorted(x)) for x in (MAIN, [1000, *MAIN[:-1]]))
        x, y = B.aligned([a, b])
        self.assertEqual((sorted(x), sorted(y), x[:-1], x[-1], y[-1]), (a.main, b.main, y[:-1], BRICK, 1000))
        for h, k in zip(B.deal(x, 200, 1, key, set())[0], B.deal(y, 200, 1, key, set())[0]):
            self.assertEqual(sorted(1000 if c == BRICK else c for c in h['codes']), k['codes'])  # 差し替えた枠だけが違う


class CacheKeyTest(unittest.TestCase):
    def test_every_part_matters(self):
        deck = B.Deck('a', 'deck', Path('a'), sorted(MAIN), EXTRA, 'x', CONFIG)
        hand, goal = {'key': key(SPLIT), 'codes': SPLIT}, CONFIG.goals[0]
        base = B.cache_key(deck, hand, goal, VERSION)
        self.assertLessEqual({'main_multiset_sha256', 'extra_multiset_sha256', 'hand_key', 'stage', 'engine_version'}, base.keys())
        self.assertEqual(B.cache_key(deck._replace(label='b', path=Path('b'), file_sha256='y'), hand, goal, VERSION), base)  # ラベルやファイルは問わない
        others = [B.cache_key(*x) for x in (
            (deck._replace(main=sorted([*MAIN[:-1], SWAP])), hand, goal, VERSION), (deck._replace(main=sorted([*MAIN, 1014])), hand, goal, VERSION),
            (deck._replace(extra=EXTRA[:-1]), hand, goal, VERSION), (deck, {**hand, 'key': key([1001, *SPLIT[1:]])}, goal, VERSION), (deck, hand, CONFIG.goals[1], VERSION),
            (deck, hand, goal._replace(grave=(1005,)), VERSION), (deck, hand, goal._replace(zones=(1,)), VERSION), (deck, hand, goal, '20261229-e1b38a13'))]
        keys = [F.sha(k) for k in (base, *others)]
        self.assertEqual(len(set(keys)), len(keys))


class SampleTest(Base):
    def test_report_and_journal(self):
        self.answer = lambda share: {0: 'found', 1: 'timeout', 2: 'proven', 3: 'not_found', 4: 'error'}[sum(share['hand']) % 5]
        text = self.sample('--stage', 'core', '--stage', 'full', '--garnet', BRICK, '--seed', 7)
        self.assertIn('総合: core', text)
        summary, run = self.load('summary.json'), self.load('run.json')
        self.assertEqual(run['engine_sha256'], DIGESTS)
        for deck in run['decks']:
            order = [sum(h['codes']) % 5 for h in deck['hands']]
            got = summary['stages']['core'][deck['label']]
            self.assertEqual([got[k] for k in ('hands', 'found', 'timeout', 'proven_unreachable', 'not_found', 'error')],
                             [30, order.count(0), order.count(1), order.count(2), order.count(2) + order.count(3), order.count(4)])
            self.assertEqual((got['judged'], got['reach_rate'], got['reach_wilson95']), (30 - order.count(4), order.count(0) / (30 - order.count(4)), B.wilson(order.count(0), 30 - order.count(4))))
            self.assertEqual(got['mean_elapsed_ms'], 1000)
        self.assertEqual({goal for *_, goal in self.solved}, {(1012,), (1012, 2001)})
        self.assertEqual(summary['decks'][0]['exact']['garnet']['drawn']['rate'], 5 / 40)

    def test_no_sharing_between_different_decks(self):
        """同じ手札でも、メインか EX が違えば解き直す。中身が同じ構築どうしと、同じ手が二度出たときだけ使い回す。"""
        decks = [x for name, path in (('A', self.base), ('A2', self.base), ('EX', self.extra), ('B', self.swap)) for x in ('--deck', f'{name}={path}')]
        self.sample(decks=[*decks, '--rules', 'fake'])
        run, results = self.load('run.json'), {r['id']: r for r in self.rows()}
        hands = {d['label']: [h['key'] for h in d['hands']] for d in run['decks']}
        self.assertEqual(hands['A'], hands['A2'])
        self.assertEqual(hands['A'], hands['EX'])
        distinct = {(*(tuple(d[k]) for k in ('main', 'extra')), h['key']) for d in run['decks'] for h in d['hands']}
        self.assertEqual(len(distinct), len({k for k in hands['A']}) * 2 + len(set(hands['B'])))
        self.assertEqual((len(results), len(self.solved), len(set(self.solved))), (len(distinct),) * 3)
        for main, extra, hand, _ in self.solved:
            self.assertIn((main, extra, key(hand)), distinct)
        self.assertEqual(self.load('summary.json')['questions'], {'distinct': len(distinct), 'uses': 120, 'reused': 120 - len(distinct)})

    def test_repeated_hand_is_counted_each_time(self):
        hand = {'key': key([1001, *SPLIT[1:]]), 'codes': [1001, *SPLIT[1:]]}
        with mock.patch.object(B, 'deal', return_value=([hand] * 30, 0)):
            self.sample()
        got = self.load('summary.json')['stages']['core']['fake']
        self.assertEqual((len(self.solved), got['hands'], got['found'], got['distinct_questions']), (2, 30, 30, 1))

    def test_evaluation_hands_are_excluded(self):
        self.sample(count=40)
        drawn = [h['key'] for h in self.load('run.json')['decks'][0]['hands']]
        self.write('eval.json', {'hands': [[int(c) for c in k.partition(':')[2].split('-')] for k in drawn[:20]]})
        more = self.write('more.json', [[int(c) for c in k.partition(':')[2].split('-')] for k in drawn[20:]])
        self.out = self.d / 'out2'
        self.sample('--exclude', more, count=40)
        run = self.load('run.json')
        self.assertEqual([d['redrawn_evaluation'] >= 20 for d in run['decks']], [True, True])
        for d in run['decks']:
            self.assertFalse({h['key'] for h in d['hands']} & set(drawn))
        self.write('eval.json', {'hands': [['読めない']]})
        self.sample(out=self.d / 'out3', want=2)  # 評価手札が読めなければ、除外せずに続けたりしない
        self.assertFalse((self.d / 'out3').exists())

    def test_resume(self):
        self.sample('--max-questions', 5, want=1)
        self.assertFalse((self.out / 'summary.json').exists())
        self.answer = lambda share: KeyboardInterrupt() if len(self.solved) == 9 else 'found'
        self.sample('--resume', want=130)
        self.answer = lambda share: 'found'
        with open(self.out / 'rows.jsonl', 'ab') as f:
            f.write(b'{"type": "res')  # 書いている途中で止まった行
        self.sample('--resume')
        ids = [r['id'] for r in self.rows()]
        self.assertEqual((len(ids), len(set(ids)), len(self.solved)), (self.load('run.json')['questions'],) * 3)
        before = {p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}
        self.sample('--resume')  # 終わった後にもう一度動かしても、何も変わらない
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir() if p.is_file()}, before)
        self.assertEqual(len(self.solved), len(ids))

    def test_resume_needs_the_same_conditions(self):
        self.sample()
        for argv, more in ((['--seed', 2], {}), ([], {'count': 31}), (['--stage', 'full'], {}), (['--timeout', 5], {}),
                           ([], {'decks': ['--config', 'fake', '--deck', f'B={self.extra}', '--rules', 'fake']})):
            self.assertIn('違う', self.sample('--resume', *argv, **more, want=2))
        self.write('eval.json', {'hands': [SPLIT, [1001, *SPLIT[1:]]]})
        self.assertIn('evaluation', self.sample('--resume', want=2))
        self.write('eval.json', {'hands': [SPLIT]})
        with mock.patch.object(B, 'CODE', (self.cdb,)):
            self.assertIn('code_sha256', self.sample('--resume', want=2))
        self.sample('--resume')

    def test_retry_timeouts(self):
        self.answer = lambda share: 'timeout'
        self.sample('--timeout', 1)
        self.sample('--retry-timeouts', out=self.d / 'new', want=2)
        self.answer = lambda share: 'found'
        self.sample('--resume', '--retry-timeouts', '--timeout', 9)
        summary = self.load('summary.json')
        everything = [{'budget': {'timeout': 9, 'max_nodes': 0, 'max_iterations': 0}, 'questions': summary['questions']['distinct']}]
        self.assertEqual((summary['budgets'], summary['stages']['core']['B']['reach_rate']), (everything, 1.0))
        self.sample('--resume')  # 続きを動かしても、上限は解き直したときのまま
        self.assertEqual(self.load('summary.json'), summary)

    def test_mixed_budgets(self):
        self.answer = lambda share: 'timeout' if PAIR_A in share['hand'] else 'found'
        self.sample('--timeout', 1)
        slow = sum(r['status'] == 'timeout' for r in self.rows())
        self.answer = lambda share: 'found'
        self.assertIn('1 秒 が', self.sample('--resume', '--retry-timeouts', '--timeout', 9, '--max-nodes', 5))
        text = self.sample('--resume')
        summary = self.load('summary.json')
        fast = summary['questions']['distinct'] - slow
        self.assertTrue(slow and fast)
        self.assertEqual(summary['budgets'], [{'budget': {'timeout': 1, 'max_nodes': 0, 'max_iterations': 0}, 'questions': fast},
                                              {'budget': {'timeout': 9, 'max_nodes': 5, 'max_iterations': 0}, 'questions': slow}])
        self.assertIn(f'1 秒 が {fast} 問、9 秒・ノード 5 が {slow} 問', text)
        rows = (self.out / 'rows.jsonl').read_text(encoding='utf-8')
        (self.out / 'rows.jsonl').write_text(rows.replace('"budget": {"timeout": 1.0', '"budget": {"timeout": "x"'), encoding='utf-8')
        self.assertIn('budget', self.sample('--resume', want=2))

    def test_foreign_summary_is_kept(self):
        """summary.json がこのコマンドの集計でなければ、消しも置き換えもしない。found.jsonl には触らない。"""
        self.answer = lambda share: 'timeout'
        self.sample()
        ours, found, target = self.out / 'summary.json', self.write('out/found.jsonl', 'ほかのファイル'), self.d / 'target.json'
        good = ours.read_text(encoding='utf-8')
        target.write_text(good, encoding='utf-8')
        rows, solved = (self.out / 'rows.jsonl').read_bytes(), len(self.solved)
        for make in (lambda: ours.write_text(json.dumps({'schema': S.SUMMARY_SCHEMA}), encoding='utf-8'), lambda: ours.write_text('[]', encoding='utf-8'),
                     lambda: ours.write_text('メモ', encoding='utf-8'), lambda: ours.write_bytes(b'\xff'), lambda: ours.symlink_to(target),
                     lambda: ours.symlink_to(self.d / 'nowhere'), lambda: os.mkfifo(ours)):
            ours.unlink()
            make()
            before = ours.lstat()
            for argv in ([], ['--retry-timeouts', '--timeout', 9]):
                self.assertIn('summary.json', self.sample('--resume', *argv, want=2))
            self.assertEqual(ours.lstat(), before)
        self.assertEqual(((self.out / 'rows.jsonl').read_bytes(), len(self.solved), target.read_text(encoding='utf-8')), (rows, solved, good))
        ours.unlink()
        ours.write_text(good, encoding='utf-8')
        self.answer = lambda share: 'found'
        self.sample('--resume', '--retry-timeouts', '--timeout', 9)  # 自分の集計なら置き換える
        self.assertEqual(self.load('summary.json')['stages']['core']['B']['reach_rate'], 1.0)
        self.assertEqual(found.read_text(encoding='utf-8'), 'ほかのファイル')

    def test_summary_made_during_the_search_is_kept(self):
        def answer(share):
            self.write('out/summary.json', '先客')
            return 'found'
        self.answer = answer
        self.assertIn('summary.json', self.sample(want=2))
        self.assertEqual((self.out / 'summary.json').read_text(encoding='utf-8'), '先客')
        (self.out / 'summary.json').unlink()
        with mock.patch.object(B, 'own_summary', return_value=None):
            self.write('out/summary.json', '先客')  # 確かめた直後に作られた
            self.assertIn('途中で作られた', self.sample('--resume', want=2))
        self.assertEqual((self.out / 'summary.json').read_text(encoding='utf-8'), '先客')
        # ハードリンクされた summary.json も置き換えない
        (self.out / 'summary.json').unlink()
        other = self.write('linked-summary.json', {'schema': B.SUMMARY_SCHEMA})
        os.link(other, self.out / 'summary.json')
        self.assertIn('単独の通常ファイル', self.sample('--resume', want=2))
        (self.out / 'summary.json').unlink()
        # 探索中に同じ schema のファイルが置かれても上書きしない
        self.assertIn('未処理が', self.sample('--max-questions', 1, out=self.d / 'mid', want=1))
        real_solve = self.answer

        def drop_summary(share):
            (self.d / 'mid/summary.json').write_text(json.dumps({'schema': B.SUMMARY_SCHEMA}), encoding='utf-8')
            return real_solve(share)
        self.answer = drop_summary
        self.assertIn('途中で作られた', self.sample('--resume', out=self.d / 'mid', want=2))

    def test_interrupted_cap_is_not_counted_in_budgets(self):
        rows = [{'id': 'a', 'status': 'found', 'budget': {'timeout': 15.0, 'max_nodes': 0, 'max_iterations': 0}},
                {'id': 'b', 'status': 'error', 'reason': 'interrupted', 'budget': {'timeout': 99.0, 'max_nodes': 0, 'max_iterations': 0}},
                {'id': 'c', 'status': 'out_of_scope', 'budget': {'timeout': 88.0, 'max_nodes': 0, 'max_iterations': 0}}]
        self.assertEqual(B.used_budgets(rows, 'x'), [{'budget': {'timeout': 15.0, 'max_nodes': 0, 'max_iterations': 0}, 'questions': 1}])

    def test_assert_frozenset_starter_falls_back(self):
        def strict_starter(hand):
            assert isinstance(hand, frozenset)
            return STARTER in hand
        self.assertEqual(B.relevant_cards(strict_starter, {STARTER, 1002, 1003}, 'test'), {STARTER, 1002, 1003})

    def test_tampered_records(self):
        self.answer = lambda share: 'found'
        self.sample()
        rows = (self.out / 'rows.jsonl').read_text(encoding='utf-8')
        (self.out / 'rows.jsonl').write_text(rows.replace(F.sha(sorted(MAIN)), '0' * 64), encoding='utf-8')
        self.assertIn('cache_key', self.sample('--resume', want=2))
        (self.out / 'rows.jsonl').write_text(rows, encoding='utf-8')
        next((self.out / 'routes').iterdir()).write_text('{}', encoding='utf-8')
        self.assertIn('route_sha256', self.sample('--resume', want=2))

    def test_out_is_protected(self):
        (self.d / 'real').mkdir()
        (self.d / 'link').symlink_to(self.d / 'real')
        for out in (self.d / 'real', self.d / 'link', self.d / 'link/x', self.d / 'real/../x', self.d / 'none/x'):
            self.sample(out=out, want=2)
        self.sample('--resume', want=2)
        self.assertEqual((list((self.d / 'real').iterdir()), self.solved), ([], []))
        self.sample()
        with S.opened_output(self.out):
            self.assertIn('別の探索', self.sample('--resume', want=2))  # 同時には書かない
        self.sample(want=2)

    def test_isolation_and_engine_are_required(self):
        with mock.patch.object(D, 'find_sandbox', return_value=None):
            self.sample(want=3)
        self.sample('--engine-version', '20990101-00000000', want=3)
        self.write(f'engine/{VERSION}/search_engine.wasm', 'tampered')
        self.assertIn('SHA-256', self.sample(want=3))
        self.assertEqual((self.out.exists(), self.solved), (False, []))

    def test_goals(self):
        plain = ['--deck', f'A={self.base}', '--deck', f'B={self.swap}']
        self.assertIn('--rules', self.sample(decks=plain, want=2))
        self.sample('--stage', 'none', want=2)
        other = dataclasses.replace(CONFIG, name='other', goals=(K.Goal('core', '別の核', (1011,)),))
        with mock.patch.dict(K.CONFIGS, {'other': other}):
            self.assertIn('目標盤面が', self.sample(decks=['--config', 'fake', '--config', 'other'], want=2))

    def test_goal_cards_must_be_in_every_deck(self):
        """目標のカードを抜いた候補は、全手が対象外になって到達率が欠けるので、探索の前に断る。"""
        no_extra = self.ydk('no-extra.ydk', extra=EXTRA[1:])
        no_main = self.ydk('no-main.ydk', [*(c for c in MAIN if c != 1012), 1015, 1015, 1015])
        for path, stage, card in ((no_extra, 'full', 2001), (no_main, 'core', 1012)):
            text = self.sample('--stage', stage, decks=['--config', 'fake', '--deck', f'抜き={path}', '--rules', 'fake'], want=2)
            self.assertIn(f'抜き: {stage} の目標', text)
            self.assertIn(f'[{card}] があと 1 枚', text)
        self.assertEqual((self.out.exists(), self.solved), (False, []))
        twice = dataclasses.replace(CONFIG, goals=(K.Goal('core', '2 枚', (BRICK,), grave=(BRICK,)),))  # 場所をまたいだ枚数も数える
        with mock.patch.dict(K.CONFIGS, {'fake': twice}):
            self.assertIn('[1014] があと 1 枚', self.sample(decks=['--config', 'fake', '--deck', f'EX={self.extra}', '--rules', 'fake'], want=2))
        self.sample('--stage', 'core', decks=['--config', 'fake', '--deck', f'抜き={no_extra}', '--rules', 'fake'])  # core には要らない

    def test_same_family_needs_the_same_evaluation_hands(self):
        policy = json.loads((self.d / 'policy/Fake.json').read_text(encoding='utf-8'))
        policy['eval_sets'].append({'entry_attr': 'CASES', 'role': 'heldout'})
        self.write('policy/Fake.json', policy)
        self.write('a.json', [[1001, *SPLIT[1:]]])
        self.write('b.json', [[1002, *SPLIT[1:]]])
        self.write('c.json', [[*reversed(SPLIT[1:]), ALT]])  # 中身は a と同じ
        made = {n: dataclasses.replace(CONFIG, name=n, substitutes={'entry_attr:CASES': K.Source(f'{n}.json')}) for n in 'abc'}
        with mock.patch.dict(K.CONFIGS, made):
            self.assertIn('評価手札が 2 手', self.sample(decks=['--config', 'a', '--config', 'b'], want=2))
            self.assertEqual((self.out.exists(), self.solved), (False, []))
            self.sample(decks=['--config', 'a', '--config', 'c'])

    def test_unsupported_card_is_not_a_failure_to_reach(self):
        ledger = [(*row[:4], 0) if row[0] == STARTER else row for row in json.loads(BLOBS['cards.json'])]
        with mock.patch.object(D, 'parse_ledger', return_value=ledger):
            self.sample()
        run, got = self.load('run.json'), self.load('summary.json')['stages']['core']['fake']
        blocked = sum(STARTER in h['codes'] for h in run['decks'][0]['hands'])
        self.assertEqual((got['out_of_scope'], got['judged'], got['reach_rate']), (blocked, 30 - blocked, 0.0))


class ResilienceTest(Base):
    def report(self, name, windows, traps=('ash', 'nibiru', 'droll'), seed=1, hand=('カード1001', *(f'カード{c}' for c in SPLIT[1:])), deck=(MAIN, EXTRA), **more):
        routes = [{'label': f'r{n}', 'status': 'measured', 'hand': list(hand), 'deck': deck and dict(zip(('main', 'extra'), deck)), 'traps': {k: {'windows': w} for k in traps},
                   'metrics': {'droll': {'searches_after': w} if 'droll' in traps else None, 'special_summon_times': 3, 'deck_extra_ss': 1,
                               'remaining_hand_traps': {'usable': 2}}} for n, w in enumerate(windows)]
        return self.write(name, {'schema': R.SCHEMA, 'seed': seed, 'traps': list(traps), 'routes': routes, **more})

    def test_combined_table(self):
        a, b = self.report('a.json', [1, 4]), self.report('b.json', [2], deck=SWAPPED)
        text = self.sample('--resilience', f'fake={a}', '--resilience', f'B={b}')
        row = next(line for line in text.partition('総合: core')[2].splitlines() if line.startswith('1  fake')).split()
        got = self.load('summary.json')
        self.assertEqual(got['decks'][0]['resilience']['mean'], {'nibiru': 2.5, 'droll': 2.5, 'single': 2.5, 'draws': 4.0, 'remaining': 2.0})
        x = got['decks'][0]['exact']
        self.assertEqual(row[2:], [f'{got["stages"]["core"]["fake"]["reach_rate"]:.2%}', f'{x["no_starter"]["rate"]:.2%}', f'{x["hand_traps"]["expected"]:.3f}', '2.5', '2.5', '2.5', '4.0', '2.0'])
        solved = len(self.solved)
        self.sample('--resume')  # 探索をやり直さずに、取り込みだけを変えられる
        self.assertEqual((len(self.solved), self.load('summary.json')['decks'][0]['resilience']), (solved, None))

    def test_unmeasured_is_not_zero(self):
        self.sample('--resilience', f'fake={self.report("a.json", [1], traps=("gamma",))}')
        self.assertEqual(self.load('summary.json')['decks'][0]['resilience']['mean'], {'nibiru': None, 'droll': None, 'single': None, 'draws': 4.0, 'remaining': 2.0})

    def test_bad_reports(self):
        good = self.report('a.json', [1])
        failed = json.loads(good.read_text(encoding='utf-8'))
        failed['routes'][0]['status'] = 'failed'
        for argv in ([f'x={good}'], [f'fake={good}', f'fake={good}'], [f'fake={self.d}/none.json'], [f'fake={self.write("x.json", "[")}'], [f'fake={self.write("x1.json", failed)}'],
                     [f'fake={self.report("x2.json", [1], schema="other")}'], [f'fake={self.report("x3.json", [])}'], [f'fake={self.report("x4.json", ["1"])}'],
                     [f'fake={self.report("x5.json", [1], hand=["カード1020"])}'],  # fake のデッキには無いカード
                     [f'fake={good}', f'B={self.report("x6.json", [1], seed=2, deck=SWAPPED)}'], [f'fake={good}', f'B={self.report("x7.json", [1], traps=("ash",), deck=SWAPPED)}']):
            self.sample(*(w for x in argv for w in ('--resilience', x)), want=2)
        self.assertEqual((self.out.exists(), self.solved), (False, []))

    def test_measured_deck_must_match(self):
        """初手がどちらの構築からも引けても、メインか EX が違う構築の測定は受け取らない。"""
        for n, (label, deck) in enumerate((('B', (MAIN, EXTRA)), ('fake', SWAPPED), ('fake', (MAIN, EXTRA[:-1])), ('fake', ([*MAIN, 1015], EXTRA)))):
            self.assertIn('違う構築', self.sample('--resilience', f'{label}={self.report(f"d{n}.json", [1], deck=deck)}', want=2))
        for n, deck in enumerate((([], EXTRA), (MAIN, None), (['1001'], EXTRA), (MAIN,))):
            self.sample('--resilience', f'fake={self.report(f"e{n}.json", [1], deck=deck)}', want=2)
        mixed = json.loads(self.report('m.json', [1, 2]).read_text(encoding='utf-8'))
        mixed['routes'][1]['deck']['main'] = SWAPPED[0]  # 1 本だけ違っても断る
        self.sample('--resilience', f'fake={self.write("m.json", mixed)}', want=2)
        self.assertEqual((self.out.exists(), self.solved), (False, []))
        self.sample('--resilience', f'fake={self.report("ok.json", [1], deck=([ALT, *reversed(MAIN[1:])], EXTRA[::-1]))}')  # 並びとイラスト違いは問わない

    def test_old_report_is_checked_against_the_route(self):
        """deck の無い古い JSON は、元の手順の JSON を SHA-256 で照合できたときだけ受け取る。"""
        def old(name, **more):
            data = json.loads(self.report(name, [1], deck=None).read_text(encoding='utf-8'))
            del data['routes'][0]['deck']
            data['routes'][0].update(more)
            return self.write(name, data)
        route = self.write('route.json', '手順')
        digest = hashlib.sha256('手順'.encode()).hexdigest()

        def loaded(main):
            return mock.patch.object(M, 'load_route', return_value={'deck': {'main': [{'code': c} for c in main], 'extra': [{'code': c} for c in EXTRA]}})
        with loaded(MAIN):
            for more in ({}, {'path': str(route)}, {'path': str(route), 'sha256': '0' * 64}, {'path': str(self.d / 'none.json'), 'sha256': digest}):
                self.assertIn('測り直して', self.sample('--resilience', f'fake={old("old.json", **more)}', want=2))
        good = old('old.json', path=str(route), sha256=digest)
        self.assertIn('測り直して', self.sample('--resilience', f'fake={good}', want=2))  # 手順の JSON ではない
        with loaded(SWAPPED[0]):
            self.assertIn('違う構築', self.sample('--resilience', f'fake={good}', want=2))
        self.assertFalse(self.out.exists())
        with loaded(MAIN):
            self.sample('--resilience', f'fake={good}')


if __name__ == '__main__':
    unittest.main()
