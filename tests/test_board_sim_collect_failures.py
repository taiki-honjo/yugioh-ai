"""Tests for scripts/board_sim_collect_failures.py（失敗初手の収集）。標準ライブラリだけで動き、エンジン・モデル・通信・実物の cards.cdb は使わない。"""
from collections import Counter
import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import board_sim_collect_decks as K  # noqa: E402
import board_sim_collect_failures as C  # noqa: E402
import board_sim_decode as D  # noqa: E402

# 架空のデッキ: メイン 101〜113 が 3 枚ずつと 114 が 1 枚、EX 201〜215。151 は 101 の、251 は 201 のイラスト違い
STARTER, TRAP_MONSTER, TRAP, LURE, CORE, EXTRA_GOAL = 101, 102, 113, 112, 201, 202
MAIN = [c for c in range(101, 114) for _ in range(3)] + [114]
EXTRA = list(range(201, 216))
FILLER = [103, 104, 105, 106, 107]
MONSTER, FUSION, TRAP_TYPE = 0x21, 0x41, 0x4


def judge(board, acts):
    field = [c['code'] for c in board['field']]
    return K.Judgement({'罠を伏せた': TRAP in field}, ['囮を場に残した'] if LURE in field else [])


CONFIG = K.DeckConfig(
    name='fake', deck='Fake', family='fake', ydk='decks/Fake.ydk', judge=judge, has_starter=lambda hand: STARTER in hand,
    goals=(K.Goal('core', '核', (CORE,)), K.Goal('full', 'フル', (CORE, EXTRA_GOAL))),
    main_recipe=dict(Counter(MAIN)), extra_recipe=dict(Counter(EXTRA)),
    substitutes={'entry_attr:CASES': K.Source('eval/copy.json', 'opening', column=2)},
    learned=(K.Source('learned.json'),), model='model', model_sha256=('b1', 'h1'))
EVAL_SETS = [{'path': 'eval/demos', 'split': 'validation', 'role': 'recall'}, {'path': 'eval/final.json', 'key': 'splits.final', 'role': 'heldout'},
             {'entry_attr': 'CASES', 'role': 'recall'}]


def key(*codes):
    return C.hand_key('fake', list(codes), lambda c: {151: 101, 251: 201}.get(c, c))


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines()]


def board(*field, hand=(), grave=()):
    """(番号) はモンスターゾーンか、罠なら魔法罠ゾーンに置く。"""
    rows, mine, back = [], 0, 7
    for code in field:
        if code == TRAP:
            rows, back = [*rows, (code, 8, back - 7, 10)], back + 1
        else:
            rows, mine = [*rows, (code, 4, mine, 1)], mine + 1
    return [*rows, *((c, 2, i, 8) for i, c in enumerate(hand)), *((c, 16, i, 5) for i, c in enumerate(grave))]


NOTHING, HALF, FULL = board(), board(CORE), board(CORE, EXTRA_GOAL, TRAP)


class FakeSession:
    """筋書きどおりに動くエンジンとモデル。plan(手札キー, 何回目の山札順か) が、最終盤面か、起こす異常を返す。"""

    def __init__(self, plan, decks, model='m1', weights=('b1', 'h1')):
        self.plan, self.decks, self.engine = plan, decks, {'native_sha256': 'n'}
        self.model = {'id': model, 'base_sha256': weights[0], 'head_sha256': weights[1]}
        self.lua_first = False
        self.opened, self.played, self.closed, self.errors, self.orders = [], [], 0, 0, {}

    def open(self, fixture, seed):
        hand = [r[0] for r in fixture if r[1] == 0 and r[3] == 2]
        k = key(*hand)
        self.now = self.plan(k, self.orders[k].index(seed))
        self.opened.append(fixture)
        self.played.append((k, self.orders[k].index(seed)))
        self.turn = 1
        self.cards = [(c, loc, i, pos, p) for c, p, _, loc, i, pos in fixture]
        if self.now == 'wrong_deal':
            self.cards = self.cards[1:]
        elif isinstance(self.now, tuple):  # (席, 場所): その席のその場所のカードが 1 枚作られない
            self.cards.remove(next(c for c in self.cards if (c[4], c[1]) == self.now))

    def snapshot(self):
        return {'turn_count': self.turn, 'turn_player': self.turn - 1, 'chain_size': 0, 'to_play': 0, 'actions': [{'index': 0, 'act': 'MSet' if self.now == 'mset' else 'Activate', 'code': TRAP_MONSTER}],
                'cards': [{'code': c, 'controller': p[0] if p else 0, 'location': loc, 'sequence': i, 'position': pos} for c, loc, i, pos, *p in self.cards if loc != 1]}  # 本物も山札は出さない

    def deck_counts(self):
        return tuple(sum(c[1] == 1 and c[4] == p for c in self.cards) for p in (0, 1))

    def act(self):
        if self.lua_first:
            self.errors += 2
        if self.now == 'illegal':
            return 9
        if isinstance(self.now, BaseException):
            raise self.now
        return 0

    def passive(self, s):
        raise AssertionError('相手の番は来ない')

    def step(self, index):
        if self.now == 'endless':
            return False
        if self.now == 'lua':
            self.errors += 1
        self.turn, self.cards = 2, self.now if isinstance(self.now, list) else []
        return self.now == 'ended'

    def lua_errors(self):
        return self.errors

    def close(self):
        self.closed += 1
        if self.now == 'stuck':
            raise RuntimeError('解放できない')


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        self.cdb = self.d / 'cards.cdb'
        con = sqlite3.connect(self.cdb)
        con.execute('CREATE TABLE datas(id, alias, type)')
        con.execute('CREATE TABLE texts(id, name)')
        names = {c: f'カード{c}' for c in (*MAIN, *EXTRA)} | {151: 'カード101', 251: 'カード201', 999: 'デッキ外'}
        for c, name in names.items():
            con.execute('INSERT INTO datas VALUES(?,?,?)', (c, {151: 101, 251: 201}.get(c, 0), FUSION if 200 < c < 300 else TRAP_TYPE if c == TRAP else MONSTER))
            con.execute('INSERT INTO texts VALUES(?,?)', (c, name))
        con.commit()
        con.close()
        self.write_policy(EVAL_SETS)
        self.ydk()
        self.write('eval/demos/validation-index.json', [{'case_id': 'a', 'ok': True}, {'case_id': 'b', 'ok': False}])
        self.write('eval/demos/validation/a/record.json', {'codes': [101, 103, 104, 105, 106]})
        self.write('eval/final.json', {'splits': {'final': [{'hand_id': 1, 'hand': [103, 104, 105, 106, 107]}], 'train': []}})
        self.write('eval/copy.json', {'opening': [['x', [201, 202, 203, 204, 205], ['カード103', 103, 104, 104, 105]]]})
        self.write('learned.json', [[101, 104, 105, 106, 107]])
        for patch in (mock.patch.object(D, 'ASSETS', self.d), mock.patch.dict(K.CONFIGS, {'fake': CONFIG})):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, name, value):
        path = self.d / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False), encoding='utf-8')
        return path

    def write_policy(self, eval_sets, **more):
        self.write('policy/common.json', {'schema': 1, 'hand_traps': [{'code': TRAP_MONSTER, 'name': f'カード{TRAP_MONSTER}'}], 'gpu_tools': []})
        self.write('policy/Fake.json', {'schema': 1, 'deck': 'Fake', 'hand_family': 'fake', 'eval_sets': eval_sets, 'rule_exceptions': [], 'case_waivers': [], **more})

    def ydk(self, main=MAIN, extra=EXTRA, name='decks/Fake.ydk'):
        return self.write(name, '\n'.join(['#main', *map(str, main), '#extra', *map(str, extra), '!side', '']))

    def run_tool(self, *argv, session=None):
        """(終了コード, 標準出力, 標準エラー)"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = C.main([*map(str, argv), '--cdb', str(self.cdb)], policy_dir=self.d / 'policy', open_session=session and (lambda config, model: session))
        return code, out.getvalue(), err.getvalue()

    def draw(self, *more, name='draw.json', count=5, want=0):
        code, out, err = self.run_tool('draw', '--config', 'fake', '--count', count, '--seed', 3, '--out', self.d / name, *more)
        self.assertEqual(code, want, err)
        if want:
            self.assertFalse((self.d / name).exists())
            return err
        return json.loads((self.d / name).read_text(encoding='utf-8'))

    def db(self):
        return C.Rules(CONFIG, str(self.cdb), self.d / 'policy').db

    def hands(self, *hands, learned=()):
        """決めた手札だけの draw.json。"""
        (self.d / 'draw.json').unlink(missing_ok=True)
        data = self.draw(count=1)
        data['hands'] = [{'hand_id': i, 'key': key(*h), 'codes': list(h), 'times': 1, 'names': [], 'learned': h in learned, 'starter': STARTER in h,
                          'order_seeds': [C.order_seed(key(*h), 3, n) for n in range(4)]} for i, h in enumerate(hands, 1)]
        self.write('draw.json', data)
        return data

    def play(self, plan, *more, want=0, decks=None, model='m1', weights=('b1', 'h1'), lua_first=False):
        session = FakeSession(plan if callable(plan) else lambda k, n: plan, decks or self.d / 'decks', model, weights)
        session.lua_first = lua_first
        data = json.loads((self.d / 'draw.json').read_text(encoding='utf-8'))
        session.orders = {h['key']: h['order_seeds'] for h in data['hands']}
        code, _, self.err = self.run_tool('play', self.d / 'draw.json', '--out', self.d / 'play', *more, session=session)
        self.assertEqual(code, want, self.err)
        return session

    def classify(self, *more, want=0, out='classified'):
        code, _, err = self.run_tool('classify', self.d / 'draw.json', self.d / 'play', '--out', self.d / out, *more)
        self.assertEqual(code, want, err)
        return err if want else (json.loads((self.d / out / 'summary.json').read_text(encoding='utf-8')), lines(self.d / out / 'hands.jsonl'), lines(self.d / out / 'failures.jsonl'))


H1, H2, H3, H4 = (101, 101, 103, 104, 105), (101, 103, 103, 104, 105), (103, 103, 104, 105, 107), (101, 101, 101, 103, 104)


class HandFormatTest(Base):
    def test_known_shapes(self):
        hand, db = [101, 103, 104, 105, 106], self.db()
        fixture = [[c, 0, 0, 2, i, 8] for i, c in enumerate(hand)] + [[107, 0, 0, 1, 0, 8], [108, 1, 1, 2, 0, 8]]
        for case, column in (({'codes': hand}, None), ({'hand': hand, 'x': 1}, None), ({'hand0': hand}, None), ({'fixture': fixture}, None), ({'codes': hand, 'fixture': fixture}, None),
                             (hand, None), (['名前', '系統', hand], None), (['名前', [1, 2], hand, None], None), (['名前', [201, 202, 203, 204, 205], hand], 2),
                             ([f'カード{c}' for c in hand], None), (['名前', [f'カード{c}' for c in hand]], None)):
            self.assertEqual(C.case_hand(case, 'x', db, column), hand, case)

    def test_unknown_shapes_stop(self):
        hand, db = [101, 103, 104, 105, 106], self.db()
        for case, column, message in (
                ({'cards': hand}, None, '未知の形式'), (['名前', '手札'], None, '未知の形式'), ('abc', None, '未知の形式'), (None, None, '未知の形式'), ([], None, '未知の形式'),
                (['名前', [201, 202, 203, 204, 205], hand], None, 'どれが手札か決まりません'), (['名前', hand], 5, '未知の形式'), ({'codes': hand}, 1, '配列ではありません'),
                ({'codes': hand[:4]}, None, '5 枚の配列ではありません'), ({'codes': [*hand[:4], 12345]}, None, '特定できません'), ({'codes': [*hand[:4], 'ない名前']}, None, '特定できません'),
                ({'codes': [*hand[:4], True]}, None, '特定できません'), ({'codes': hand, 'hand': [103, 103, 104, 105, 106]}, None, '食い違って'), ({'fixture': [[1, 0]]}, None, 'fixture')):
            with self.assertRaisesRegex(C.M.InputError, message, msg=case):
                C.case_hand(case, 'x', db, column)


class DrawTest(Base):
    def test_draws(self):
        data = self.draw(count=300)
        again = self.draw(count=300, name='again.json')
        self.assertEqual(data, again)  # 同じシードなら同じ手札
        keys = [h['key'] for h in data['hands']]
        self.assertEqual(len(set(keys)), 300)
        self.assertEqual(data['counts']['natural_draws'], 300 + data['counts']['duplicates'] + data['counts']['excluded_evaluation'])
        for h in data['hands']:
            self.assertEqual(h['key'], key(*h['codes']))
            self.assertFalse(Counter(h['codes']) - Counter(MAIN))
            self.assertEqual(h['starter'], STARTER in h['codes'])
            self.assertEqual(len(set(h['order_seeds'])), 4)
        self.assertEqual(self.draw(count=20, name='short.json')['hands'][0]['order_seeds'], data['hands'][0]['order_seeds'])
        self.assertEqual((data['deck']['main'], data['deck']['extra']), (MAIN, EXTRA))
        self.assertEqual([(s['registered_as'], s['distinct_hands']) for s in data['evaluation']['sources']], [('eval_sets', 1), ('eval_sets', 1), ('entry_attr:CASES', 1)])
        self.assertEqual(data['evaluation']['sources'][0]['failed_rows_without_record'], 1)

    def test_excluded_before_playing(self):
        plain = self.draw(count=30, name='plain.json')
        victims = [h['codes'] for h in plain['hands'][:3]]
        self.write('more.json', victims)
        again = self.draw('--exclude', self.d / 'more.json', count=30)
        self.assertFalse({key(*v) for v in victims} & {h['key'] for h in again['hands']})
        self.assertGreaterEqual(again['counts']['excluded_evaluation'], 3)
        self.assertNotEqual(again['evaluation']['sha256'], plain['evaluation']['sha256'])
        # 前回の draw の手札も除ける
        next_ = self.draw('--exclude', f'{self.d / "plain.json"}#hands', count=30, name='next.json')
        self.assertFalse({h['key'] for h in plain['hands']} & {h['key'] for h in next_['hands']})
        self.write('more.jsonl', ''.join(json.dumps({'codes': v}) + '\n' for v in victims))
        self.assertEqual(self.draw('--exclude', self.d / 'more.jsonl', count=30, name='l.json')['hands'], again['hands'])

    def test_key_and_dedupe(self):
        self.assertEqual(key(151, 103, 101, 104, 105), key(105, 104, 101, 101, 103))
        self.assertNotEqual(key(101, 103, 103, 104, 105), key(101, 101, 103, 104, 105))  # 枚数が違えば別の手札
        five = [101, 151, 101, 103, 104, 105]
        hands, counts = C.draw_hands(five, 3, 1, set(), lambda h: key(*h))
        self.assertEqual(sum(h['times'] for h in hands), 3 + counts['duplicates'])
        with mock.patch.object(C, 'MAX_MISSES', 50), self.assertRaisesRegex(C.M.InputError, '手を引けません'):
            C.draw_hands(five, 5, 1, set(), lambda h: key(*h))
        with mock.patch.object(C, 'MAX_MISSES', 50), self.assertRaisesRegex(C.M.InputError, '手を引けません'):
            C.draw_hands(five[1:], 1, 1, {key(101, 101, 103, 104, 105)}, lambda h: key(*h))

    def test_learned_hands_are_kept_and_marked(self):
        first = self.draw(count=10, name='a.json')['hands'][4]
        self.write('learned.json', [first['codes']])
        self.assertEqual([h['hand_id'] for h in self.draw(count=10)['hands'] if h['learned']], [first['hand_id']])

    def test_missing_sources_stop(self):
        for name, broken in (('eval/demos/validation-index.json', None), ('eval/demos/validation/a/record.json', None), ('eval/final.json', None), ('eval/copy.json', None), ('learned.json', None),
                             ('eval/final.json', {'splits': {}}), ('eval/final.json', {'splits': {'final': []}}), ('eval/final.json', {'splits': {'final': [{'cards': [1]}]}}),
                             ('eval/final.json', {'splits': {'final': {'a': 1}}}), ('eval/final.json', '{'), ('eval/demos/validation-index.json', [{'case_id': '../a', 'ok': True}]),
                             ('eval/demos/validation-index.json', [{'case_id': 'a'}]), ('eval/demos/validation/a/record.json', [1])):
            with self.subTest(name, broken=broken):
                path = self.d / name
                before = path.read_text(encoding='utf-8')
                path.unlink() if broken is None else self.write(name, broken)
                self.draw(want=2)
                path.write_text(before, encoding='utf-8')
        for bad in ('none.json', 'eval/demos', 'eval/demos#none', 'eval/final.json#none'):
            self.draw('--exclude', self.d / bad, want=2)
        self.draw()

    def test_unreadable_registration_stops(self):
        self.write_policy([*EVAL_SETS, {'entry_attr': 'OTHER', 'role': 'heldout'}])
        self.assertIn('entry_attr:OTHER', self.draw(want=2))
        self.write_policy(EVAL_SETS, eval_seeds=[{'seed': 7, 'pairs': 10}])
        self.assertIn('eval_seed:7', self.draw(want=2))
        self.write('seeds.json', [[101, 101, 103, 104, 106]])
        with mock.patch.dict(K.CONFIGS, {'fake': dataclasses.replace(CONFIG, substitutes={**CONFIG.substitutes, 'eval_seed:7': K.Source('seeds.json')})}):
            self.assertEqual(self.draw()['evaluation']['distinct_hands'], 4)

    def test_deck_must_match(self):
        for main, extra in ((MAIN[1:], EXTRA), ([*MAIN, 114], EXTRA), (MAIN, EXTRA[1:]), ([*MAIN[:-1], 999], EXTRA), (MAIN, [*EXTRA[1:], 202])):
            self.ydk(main, extra)
            self.draw(want=2)
        self.ydk([151, *MAIN[1:]])  # イラスト違いは同じ構築
        self.assertEqual(self.draw()['deck']['main'][0], 151)
        self.draw('--ydk', self.d / 'none.ydk', name='none.json', want=2)

    def test_output_and_arguments(self):
        self.draw()
        before = (self.d / 'draw.json').read_bytes()
        self.assertEqual(self.run_tool('draw', '--config', 'fake', '--count', 2, '--out', self.d / 'draw.json')[0], 2)
        self.assertEqual((self.d / 'draw.json').read_bytes(), before)
        self.draw(name='zero.json', count=0, want=2)
        self.assertEqual(self.run_tool('draw', '--config', 'none', '--count', 2, '--out', self.d / 'x.json')[0], 2)
        self.assertFalse(list(self.d.glob('.board-sim-*')))

    def test_cdb_is_opened_immutable(self):
        with mock.patch.object(sqlite3, 'connect', wraps=sqlite3.connect) as connect:
            self.draw()
        self.assertGreaterEqual(connect.call_count, 2)
        for call in connect.call_args_list:
            self.assertTrue(call.args[0].startswith('file:') and call.args[0].endswith('?immutable=1') and call.kwargs['uri'], call)


    def test_cdb_path_with_uri_special_chars_stops(self):
        """?・#・% を含むパスの cards.cdb は immutable=1 の URI が壊れるため開かずに止める。"""
        for name in ('cards?fixture.cdb', 'cards#1.cdb', 'cards%3f.cdb'):
            folder = self.d / f'cdb {name}'
            folder.mkdir()
            cdb = folder / name
            cdb.write_bytes(self.cdb.read_bytes())
            with mock.patch.object(sqlite3, 'connect', wraps=sqlite3.connect) as connect:
                with self.assertRaisesRegex(C.M.InputError, 'URI'):
                    C.Rules(CONFIG, str(cdb), self.d / 'policy')
            self.assertEqual(connect.call_count, 0)
            self.assertEqual([p.name for p in folder.iterdir()], [name])


class PlayTest(Base):
    def rows(self):
        return [r for r in lines(self.d / 'play/rows.jsonl') if r['type'] == 'result']

    def test_first_pass_then_extra_orders(self):
        self.hands(H1, H2, H3)
        session = self.play(lambda k, n: FULL if k == key(*H1) or n == 2 else HALF)
        self.assertEqual(session.played, [(key(*H1), 0), (key(*H2), 0), (key(*H3), 0), *((key(*h), n) for h in (H2, H3) for n in (1, 2, 3))])
        self.assertEqual(session.closed, len(session.played))
        fixture = session.opened[1]
        for player in (0, 1):
            cards = {place: [r[0] for r in fixture if r[1] == r[2] == player and r[3] == place] for place in (1, 2, 64)}
            self.assertEqual((Counter(cards[1] + cards[2]), cards[64], len(cards[2])), (Counter(MAIN), EXTRA, 5))
        self.assertEqual([r[0] for r in fixture if r[1] == 0 and r[3] == 2], list(H2))
        deck = lambda i: [r[0] for r in session.opened[i] if r[1] == 0 and r[3] == 1]  # noqa: E731
        self.assertNotEqual(deck(1), deck(3))  # 同じ手札でも、山札順は変わる
        row = self.rows()[0]
        self.assertEqual(row['acts'], [{'act': 'Activate', 'code': TRAP_MONSTER, 'effect': None, 'spec': None}])
        self.assertEqual(row['board']['field'], [{'code': CORE, 'zone': 0, 'position': 1}, {'code': EXTRA_GOAL, 'zone': 1, 'position': 1}, {'code': TRAP, 'zone': 7, 'position': 10}])

    def test_errors_are_not_failures(self):
        self.hands(H1, H2, H3, H4)
        plans = {key(*H1): 'lua', key(*H2): RuntimeError('boom'), key(*H3): 'illegal', key(*H4): 'ended'}
        session = self.play(lambda k, n: plans[k])
        self.assertEqual(len(session.played), 4)  # 盤面未達ではないので、打ち直さない
        self.assertEqual([(r['error']['kind'], r['board']) for r in self.rows()], [('lua_error', None), ('exception', None), ('illegal_action', None), ('episode_ended', None)])
        summary, hands, _ = self.classify()
        self.assertEqual((summary['first_pass']['engine_error'], summary['first_pass']['judged'], summary['first_pass']['success_rate']), (4, 0, None))
        self.assertEqual({h['category'] for h in hands}, {'engine_error'})
        self.play(HALF, '--resume')
        self.assertEqual(len(self.rows()), 4)
        self.play(FULL, '--resume', '--retry-errors')
        self.assertEqual([r['error'] for r in self.rows()[4:]], [None] * 4)
        self.assertEqual(self.classify(out='again')[0]['first_pass']['success'], 4)

    def test_step_limit(self):
        self.hands(H1)
        with mock.patch.object(C.M, 'MAX_STEPS', 5):
            self.play('endless')
        self.assertEqual((self.rows()[0]['error']['kind'], self.rows()[0]['decisions']), ('step_limit', 5))

    def test_fatal_errors_stop(self):
        for plan, kind in ((MemoryError(), 'out_of_memory'), ('wrong_deal', 'wrong_deal'), ('stuck', 'release_failed')):
            with self.subTest(kind):
                self.hands(H1, H2)
                self.assertEqual(len(self.play(plan, want=1).played), 1)
                self.assertEqual([r['error']['kind'] for r in self.rows()], [kind])
                self.assertIn('--resume', self.err)
                (self.d / 'play').rename(self.d / kind)

    def test_resume(self):
        self.hands(H1, H2, H3)
        plan = lambda k, n: FULL if n == 3 else HALF  # noqa: E731
        whole = self.play(plan).played
        rows = self.rows()
        (self.d / 'play').rename(self.d / 'whole')
        first = self.play(plan, '--max-episodes', 4, want=1).played
        with open(self.d / 'play/rows.jsonl', 'ab') as f:
            f.write(b'{"type": "result", "key": "fake:10')  # 書いている途中で止まった行
        self.classify(want=2)
        rest = self.play(plan, '--resume').played
        self.assertEqual(first + rest, whole)
        strip = lambda rs: [{k: v for k, v in r.items() if k != 'seconds'} for r in rs]  # noqa: E731
        self.assertEqual(strip(self.rows()), strip(rows))
        self.assertEqual(self.play(plan, '--resume').played, [])

    def test_changed_evaluation_stops(self):
        """draw の後で評価手札が変わったら、始めるときも続けるときも、1 局も打たずに止まる。"""
        self.write('more.json', [[101, 101, 103, 104, 106]])
        self.draw('--exclude', self.d / 'more.json', count=2)
        plan = lambda k, n: FULL  # noqa: E731
        self.play(plan, '--max-episodes', 1, want=1)
        rest = json.loads((self.d / 'draw.json').read_text(encoding='utf-8'))['hands'][1]['codes']
        for name, changed in (('eval/final.json', {'splits': {'final': [{'hand': [103, 104, 105, 106, 107]}, {'hand': rest}]}}), ('more.json', [[101, 101, 103, 104, 106], rest]),
                              ('more.json', [[101, 101, 103, 104, 107]])):
            with self.subTest(name):
                before = (self.d / name).read_text(encoding='utf-8')
                self.write(name, changed)
                self.assertEqual(self.play(plan, '--resume', want=2).played, [])
                self.assertIn('評価手札', self.err)
                self.assertEqual(self.play(plan, '--out', self.d / 'fresh', want=2).played, [])
                self.write(name, before)
        (self.d / 'more.json').rename(self.d / 'gone.json')
        self.play(plan, '--resume', want=2)
        (self.d / 'gone.json').rename(self.d / 'more.json')
        self.assertEqual(len(self.play(plan, '--resume').played), 1)

    def test_evaluation_hand_in_draw_stops(self):
        self.hands(H1, (103, 104, 105, 106, 107))
        self.assertEqual(self.play(FULL, want=2).played, [])
        self.assertIn('混ざっています: 手札 [2]', self.err)

    def test_changed_policy_stops_resume(self):
        self.hands(H1, H2)
        self.play(FULL, '--max-episodes', 1, want=1)
        run = json.loads((self.d / 'play/run.json').read_text(encoding='utf-8'))
        self.assertEqual(run['policy_sha256'], {n: C.sha(self.d / 'policy' / n) for n in ('common.json', 'Fake.json')})
        common = (self.d / 'policy/common.json').read_text(encoding='utf-8')
        self.write('policy/common.json', {'schema': 1, 'hand_traps': [], 'gpu_tools': []})
        self.assertEqual(self.play(FULL, '--resume', want=2).played, [])
        self.assertIn('方針', self.err)
        self.write('policy/common.json', common)
        self.assertEqual(len(self.play(FULL, '--resume').played), 1)

    def test_lua_errors_do_not_hide_fatal_ones(self):
        for plan, kind, want in ((MemoryError(), 'out_of_memory', 1), (RuntimeError('boom'), 'exception', 0), ('illegal', 'illegal_action', 0), (FULL, 'lua_error', 0)):
            with self.subTest(kind):
                self.hands(H1, H2)
                session = self.play(plan, want=want, lua_first=True)
                self.assertEqual(len(session.played), 1 if want else 2)
                self.assertEqual({(r['error']['kind'], r['error']['lua_errors']) for r in self.rows()}, {(kind, 2)})
                (self.d / 'play').rename(self.d / kind)
        self.hands(H1)
        self.play('stuck', want=1, lua_first=True)
        error = self.rows()[0]['error']
        self.assertEqual((error['kind'], error['before']['lua_errors']), ('release_failed', 2))

    def test_wrong_deal_with_lua_errors_is_fatal(self):
        """対局を開くときに Lua エラーが増えて、配札も崩れた場合。"""
        self.hands(H1)
        fixture = C.make_fixture(list(H1), MAIN, EXTRA, 1)
        session = FakeSession(lambda k, n: 'wrong_deal', self.d)
        session.orders = {key(*H1): [1]}
        counts = iter((0, 3))
        session.lua_errors = lambda: next(counts)
        got = C.play_turn(session, fixture, 1)
        self.assertEqual((got['error']['kind'], got['error']['lua_errors'], got['fatal'], got['board']), ('wrong_deal', 3, True, None))

    def test_deal_is_checked_for_both_seats(self):
        for player, seat in enumerate(('先攻', '相手')):
            for place, name in ((1, '山札'), (2, '手札'), (64, 'EX')):
                with self.subTest(seat=seat, place=name):
                    self.hands(H1, H2)
                    self.assertEqual(len(self.play((player, place), want=1).played), 1)
                    error = self.rows()[0]['error']
                    self.assertEqual(error['kind'], 'wrong_deal')
                    self.assertRegex(error['detail'], f'{seat}の{name}')
                    (self.d / 'play').rename(self.d / f'{player}-{place}')

    def test_deck_counts_follow_the_side_to_play(self):
        session = object.__new__(C.ModelSession)
        session.np = SimpleNamespace(asarray=lambda x: x)
        for first, want in ((1, (35, 34)), (0, (34, 35))):  # 6 番目は、手番の側が席 0 か
            row = [0] * 23
            row[6], row[8], row[15] = first, 35, 34
            session.obs = {'global_': [row]}
            self.assertEqual(session.deck_counts(), want)

    def test_ydk_must_read_the_same_in_the_engine(self):
        """エンジンは数字だけの行しかカードと認めない。Python の読み方では合う .ydk も、食い違うなら止める。"""
        self.hands(H1)
        good = (self.d / 'decks/Fake.ydk').read_text(encoding='utf-8')
        for name, bad in (('EX の末尾の空白', good.replace('215\n', '215 \n')), ('メインの先頭の空白', good.replace('\n114\n', '\n\t114\n')), ('CRLF', good.replace('\n', '\r\n')),
                          ('空行', good.replace('#extra', '\n#extra')), ('サイドの後の空行', good + '\n'), ('見出しに見えるコメント', good.replace('#main\n', '#main\n#no side deck\n'))):
            with self.subTest(name):
                self.write('engine/Fake.ydk', '').write_bytes(bad.encode())
                self.assertEqual(self.play(FULL, decks=self.d / 'engine', want=2).played, [])
                self.assertIn('エンジンが', self.err)
                self.assertFalse((self.d / 'play').exists())
                self.draw('--ydk', self.d / 'engine/Fake.ydk', name='bad.json', want=2)
        for ok in ('#created by someone\n' + good, good.rstrip('\n'), good + '999\n'):
            self.write('engine/Fake.ydk', ok)
            self.assertEqual(C.read_deck(self.d / 'engine/Fake.ydk', C.Rules(CONFIG, str(self.cdb), self.d / 'policy').cards), (MAIN, EXTRA))

    def test_killed_episode(self):
        self.hands(H1, H2)
        plan = lambda k, n: KeyboardInterrupt() if k == key(*H1) else FULL  # noqa: E731 - プロセスごと落ちた代わり
        for more in ((), ('--resume',)):
            with self.assertRaises(KeyboardInterrupt):
                self.play(plan, *more)
            self.assertEqual(self.rows(), [])
        self.assertIn('中断 1 局', self.classify(want=2))
        partial = self.classify('--allow-partial')[0]
        self.assertEqual((partial['complete'], partial['interrupted_episodes'], partial['missing_episodes'], partial['first_pass']['engine_error']), (False, 1, 1, 1))
        self.assertEqual(self.play(plan, '--resume').played, [(key(*H2), 0)])  # 2 回続けて落ちた局は、もう動かさない
        self.assertEqual([r['error'] and r['error']['kind'] for r in self.rows()], ['interrupted', None])
        self.assertTrue(self.classify(out='done')[0]['complete'])
        self.play(FULL, '--resume', '--retry-errors')
        self.assertEqual(self.classify(out='retried')[0]['first_pass']['success'], 2)

    def test_wrong_deck_stops(self):
        self.hands(H1)
        other = [*MAIN[:-1], 999]
        for main, extra in ((other, EXTRA), (MAIN, [251, *EXTRA[1:]]), (MAIN[::-1], EXTRA)):  # 絵違いや並び順の違いも、同じ山札順にならないので止める
            self.ydk(main, extra, 'engine/Fake.ydk')
            self.assertEqual(self.play(FULL, decks=self.d / 'engine', want=2).played, [])
            self.assertFalse((self.d / 'play').exists())
        self.assertIn('ENGINE_DECKS', self.err)
        (self.d / 'engine/Fake.ydk').unlink()
        self.play(FULL, decks=self.d / 'engine', want=2)

    def test_output_is_protected(self):
        self.hands(H1)
        self.play(FULL, '--resume', want=2)
        self.play(FULL)
        before = (self.d / 'play/rows.jsonl').read_bytes()
        self.play(FULL, want=2)
        self.play(FULL, '--resume', model='m2', want=2)
        with C.locked(self.d / 'play'):
            self.play(FULL, '--resume', want=2)
        self.assertEqual((self.d / 'play/rows.jsonl').read_bytes(), before)
        self.hands(H2)
        self.play(FULL, '--resume', want=2)
        self.classify(want=2)
        (self.d / 'play/rows.jsonl').write_text('{"type": "other"}\n')
        self.hands(H1)
        self.play(FULL, '--resume', want=2)

    def test_edited_draw_stops(self):
        for change in (lambda d: d['hands'][0].update(key='fake:1'), lambda d: d['hands'][0].update(codes=[114, 114, 103, 104, 105]), lambda d: d['hands'].append(d['hands'][0]),
                       lambda d: d['deck']['main'].reverse(), lambda d: d.update(schema='x'), lambda d: d.update(hands=[]), lambda d: d['hands'][0].update(order_seeds=[1])):
            data = self.hands(H1)
            change(data)
            self.write('draw.json', data)
            self.assertEqual(self.run_tool('play', self.d / 'draw.json', '--out', self.d / 'play', session=FakeSession(None, self.d / 'decks'))[0], 2)
            (self.d / 'draw.json').unlink()

    def test_scratch_folders_do_not_collide(self):
        """コンテナの中の PID は同じになるので、同じ TMPDIR で並べて動かしても、モデルの読み込み用の一時フォルダが重ならない。"""
        model = self.d / 'run/checkpoints/m'
        weights = {n: C.hashlib.sha256(b'w').hexdigest() for n in ('base.flax_model', 'chain-head.flax_model')}
        self.write('run/checkpoints/m/manifest.json', {'files': weights})
        for n in weights:
            (model / n).write_bytes(b'w')
        self.write('run/config.json', {})
        made = []
        with mock.patch.object(tempfile, 'tempdir', str(self.d)), mock.patch.object(C.shutil, 'rmtree', lambda path, **_: made.append(path)), \
                mock.patch.object(C.T, 'open_cdb_immutable', side_effect=KeyError('ARTMAGE_PRIVATE_RUNTIME')):
            for _ in range(2):
                with self.assertRaises(C.M.Unavailable):
                    C.ModelSession(CONFIG, model)
        self.assertEqual(len(set(made)), 2)


class ClassifyTest(Base):
    def test_categories(self):
        learned = (101, 104, 105, 106, 107)
        hands = {H1: FULL, H2: NOTHING, H3: NOTHING, H4: HALF, learned: HALF, (101, 102, 103, 104, 105): 'mset', (101, 103, 104, 105, 113): board(CORE, hand=[TRAP]),
                 (101, 103, 104, 105, 112): board(CORE, EXTRA_GOAL, TRAP, LURE), (101, 103, 104, 105, 108): 'lua', (101, 103, 104, 105, 109): board(CORE, EXTRA_GOAL)}
        self.hands(*hands, learned=(learned,))
        self.play(lambda k, n: next(v for h, v in hands.items() if key(*h) == k))
        summary, rows, failures = self.classify()
        want = ['success', 'core_unreached', 'no_starter', 'full_unreached', 'learned_hand', 'policy_violation', 'policy_violation', 'policy_violation', 'engine_error', 'full_unreached']
        self.assertEqual([r['category'] for r in rows], want)
        self.assertEqual([r['hand_id'] for r in failures], list(range(2, 11)))
        first, more = summary['first_pass'], summary['extra_orders']
        self.assertEqual((first['episodes'], first['engine_error'], first['judged'], first['success'], first['success_rate']), (10, 1, 9, 1, 0.1111))
        self.assertEqual(first['categories'], {'engine_error': 1, 'policy_violation': 3, 'no_starter': 1, 'learned_hand': 1, 'core_unreached': 1, 'full_unreached': 2})
        self.assertEqual(first['site_goals'], {'core': 6, 'full': 3})
        self.assertEqual((more['episodes'], more['hands'], more['hands_recovered']), (24, 8, 0))  # 初回とは分母を分ける
        violations = [r['orders'][0]['violations'] for r in rows[5:8]]
        for got, part in zip(violations, ('手札誘発をモンスターとしてセット', '手札に残した: カード113', '囮')):
            self.assertRegex(''.join(got), part)
        # サイトの目標は満たしても、実戦の条件（罠の伏せ）が足りなければ成功にしない
        last = rows[-1]['orders'][0]
        self.assertEqual((last['site_goals'], last['checks'], last['missing']), ({'core': True, 'full': True}, {'罠を伏せた': False}, ['実戦 罠を伏せた']))

    def test_learned_hand_needs_the_matching_model(self):
        learned = (101, 104, 105, 106, 107)
        for name, more, want in (('default', (), 'learned_hand'), ('other', ('--model', self.d / 'other-model'), 'full_unreached')):
            self.hands(learned, learned=(learned,))
            self.play(HALF, *more)
            summary, rows, _ = self.classify(out=name)
            self.assertEqual((rows[0]['category'], rows[0]['learned'], summary['model']['learned_hands_match_model']), (want, True, not more))
            self.assertEqual(summary['first_pass']['categories']['learned_hand'], int(not more))
            (self.d / 'play').rename(self.d / f'play-{name}')
        # 同じパスでもモデルの中身（sha256）が差し替わったら、既定モデルの学習手札とはみなさない
        self.hands(learned, learned=(learned,))
        self.play(HALF, weights=('b2', 'h1'))
        summary, rows, _ = self.classify(out='swapped')
        self.assertEqual((rows[0]['category'], summary['model']['learned_hands_match_model']), ('full_unreached', False))
        (self.d / 'play').rename(self.d / 'play-swapped')
        # 設定の既定モデルを変えたら、前の draw の learned はもう対応しない
        self.hands(learned, learned=(learned,))
        with mock.patch.dict(K.CONFIGS, {'fake': dataclasses.replace(CONFIG, model='new-model')}):
            self.play(HALF)
            self.assertEqual(self.classify(out='changed')[1][0]['category'], 'full_unreached')

    def test_changed_policy_stops_classify(self):
        """play の後で方針が変わったら、classify は未実行と誤報せず止める。"""
        self.hands(H1)
        self.play(FULL)
        common = (self.d / 'policy/common.json').read_text(encoding='utf-8')
        self.write('policy/common.json', {'schema': 1, 'hand_traps': [], 'gpu_tools': []})
        self.assertIn('方針', self.classify(want=2))
        self.assertFalse((self.d / 'classified').exists())
        self.write('policy/common.json', common)
        self.assertEqual(self.classify()[0]['first_pass']['success'], 1)

    def test_unset_trap_needs_a_zone(self):
        self.hands(H1)
        self.play(board(CORE, *[TRAP] * 5, hand=[TRAP]))
        self.assertEqual(self.classify()[1][0]['category'], 'full_unreached')

    def test_recovered_by_another_order(self):
        self.hands(H1, H2)
        self.play(lambda k, n: FULL if k == key(*H1) and n == 2 else NOTHING)
        summary, rows, failures = self.classify()
        self.assertEqual((summary['first_pass']['success'], summary['first_pass']['episodes']), (0, 2))
        self.assertEqual({k: summary['extra_orders'][k] for k in ('episodes', 'success', 'hands', 'hands_recovered')}, {'episodes': 6, 'success': 1, 'hands': 2, 'hands_recovered': 1})
        self.assertEqual([r['site_goals_any_order'] for r in rows], [['core', 'full'], []])
        self.assertEqual(len(failures), 2)  # 区分は初回の結果で決める

    def test_metadata(self):
        data = self.hands(H1)
        self.play(FULL)
        got = self.classify()[0]
        self.assertEqual((got['config'], got['complete'], got['model'], got['engine']),
                         ('fake', True, {'id': 'm1', 'base_sha256': 'b1', 'head_sha256': 'h1', 'learned_hands_match_model': True}, {'native_sha256': 'n'}))
        self.assertEqual((got['deck'], got['evaluation'], got['learned']), (data['deck'], data['evaluation'], data['learned']))
        self.assertEqual((got['deck']['family'], got['deck']['main_sha256'], got['deck']['extra_sha256']), ('fake', C.sha(MAIN), C.sha(EXTRA)))
        self.assertEqual(got['draw'], {'sha256': C.sha(self.d / 'draw.json'), 'seed': 3, 'hands': 1, **data['counts']})
        self.classify(want=2)  # 既存の出力は上書きしない
        self.assertFalse(list(self.d.glob('.board-sim-*')))

    def test_incomplete(self):
        self.hands(H1, H2)
        self.play(HALF, '--max-episodes', 3, want=1)
        self.assertIn('未実行 5 局', self.classify(want=2))
        self.assertFalse((self.d / 'classified').exists())
        got = self.classify('--allow-partial')[0]
        self.assertEqual((got['complete'], got['missing_episodes'], got['first_pass']['episodes'], got['extra_orders']['episodes']), (False, 5, 2, 1))


class QuestionsTest(Base):
    def questions(self, source, *more, missing=(), want=0, config=CONFIG, out='questions.jsonl'):
        ledger = [[c, 0, 33, f'台帳{c}', int(c not in missing)] for c in (*sorted(set(MAIN)), *EXTRA)]
        self.write('engine/cards.json', ledger)
        with mock.patch.object(D, 'ensure_engine', return_value=self.d / 'engine') as engine, mock.patch.dict(K.CONFIGS, {'fake': config}):
            code, _, err = self.run_tool('questions', self.d / source, '--out', self.d / out, *more)
        self.assertEqual(code, want, err)
        self.engine = engine
        return lines(self.d / out) if not want else err

    def test_stages(self):
        self.hands(H1, H2, H3)
        self.play(lambda k, n: {key(*H1): FULL, key(*H2): HALF, key(*H3): 'lua'}[k])
        self.classify()
        rows = self.questions('classified')
        self.assertEqual([(r['id'], r['status'], r['reached_by_model'], r['category']) for r in rows],  # 成功とエンジンエラーは問題にしない
                         [('2-core', 'ready', True, 'full_unreached'), ('2-full', 'ready', False, 'full_unreached')])
        for row, field in zip(rows, ([CORE], [CORE, EXTRA_GOAL])):
            got = D.decode_share(row['url'])
            self.assertEqual((got['route'], got['engine_version'], got['main'], got['extra'], got['hand']), (None, D.LATEST_ENGINE, MAIN, EXTRA, list(H2)))
            self.assertEqual((got['goal'], got['zones']), ({'field': field, 'hand': [], 'grave': [], 'removed': []}, None))
        self.assertEqual(rows[0]['source'], {'kind': 'classify', 'sha256': C.sha(self.d / 'classified/summary.json')})
        self.questions('classified', want=2)

    def test_from_draw(self):
        self.hands(H1, H2)
        rows = self.questions('draw.json', '--engine-version', '20261229-e1b38a13', '--offline')
        self.assertEqual([(r['hand_id'], r['stage'], r['category']) for r in rows], [(h, s, 'not_played') for h in (1, 2) for s in ('core', 'full')])
        self.assertEqual(D.decode_share(rows[0]['url'])['engine_version'], '20261229-e1b38a13')
        self.assertEqual((self.engine.call_args.args[0], self.engine.call_args.args[2]), ('20261229-e1b38a13', True))

    def test_zones(self):
        self.hands(H1)
        config = dataclasses.replace(CONFIG, goals=(K.Goal('core', '核', (CORE, TRAP), zones=(5, 7)),))
        row, = self.questions('draw.json', config=config)
        self.assertEqual((D.decode_share(row['url'])['zones'], row['zones']), ([5, 7], [5, 7]))

    def test_out_of_scope(self):
        self.hands(H1, H3)
        rows = self.questions('draw.json', missing=(STARTER, EXTRA_GOAL, 110))
        self.assertEqual([(r['id'], r['status'], r['url'] is None, len(r['out_of_scope_reasons'])) for r in rows],
                         [('1-core', 'out_of_scope', True, 1), ('1-full', 'out_of_scope', True, 2), ('2-core', 'ready', False, 0), ('2-full', 'out_of_scope', True, 1)])
        self.assertRegex(rows[0]['out_of_scope_reasons'][0], '初手に、サイトが未対応.*カード101')
        self.assertRegex(rows[3]['out_of_scope_reasons'][0], '目標に、サイトが未対応.*カード202')
        self.assertEqual(rows[2]['unknown_deck_cards'], [STARTER, 110, EXTRA_GOAL])  # デッキだけにあるものは、知らせるだけ

    def test_unknown_number_and_bad_goal(self):
        self.hands(H1)
        for goal, reason in ((K.Goal('core', '核', (0,)), r'不明なカード \[0\]'), (K.Goal('core', '核', (CORE, CORE)), '枚数を超える'), (K.Goal('core', '核', ()), '目標盤面が空')):
            row, = self.questions('draw.json', config=dataclasses.replace(CONFIG, goals=(goal,)), out=f'{len(goal.field)}-{sum(goal.field)}.jsonl')
            self.assertEqual((row['status'], row['url']), ('out_of_scope', None))
            self.assertRegex(row['out_of_scope_reasons'][0], reason)
        config = C.QuestionInput(CONFIG, {'main': MAIN, 'extra': EXTRA, 'main_sha256': '', 'extra_sha256': ''}, [], {})
        cards = D.Cards(self.cdb, [[c, 0, 33, 'x', 1] for c in (*MAIN, *EXTRA)])
        row = C.make_question(config, {'hand_id': 1, 'key': 'k', 'codes': [0, 101], 'category': 'core_unreached', 'site_goals_any_order': []}, CONFIG.goals[0], cards, D.LATEST_ENGINE)
        self.assertRegex(row['out_of_scope_reasons'][0], r'初手に.*\[0\]')

    def test_ledger_unavailable(self):
        self.hands(H1)
        code, _, err = self.run_tool('questions', self.d / 'draw.json', '--out', self.d / 'q.jsonl', '--offline', '--engine-dir', self.d)
        self.assertEqual((code, (self.d / 'q.jsonl').exists()), (3, False), err)


class SacredBeastsTest(unittest.TestCase):
    """三幻魔の設定（ヒドラ型・ゼロデイ型）。"""
    HYDRA, ZERO_DAY = K.CONFIGS['sb-hydra-20270101'], K.CONFIGS['sb-zeroday-20270101']

    def test_recipes(self):
        for config in (self.HYDRA, self.ZERO_DAY):
            deck = {**config.main_recipe, **config.extra_recipe}
            self.assertEqual((sum(config.main_recipe.values()), sum(config.extra_recipe.values())), (40, 15))
            self.assertLessEqual(max(deck.values()), 3)
            for goal in config.goals:
                self.assertFalse(Counter([*goal.field, *goal.hand, *goal.grave, *goal.removed]) - Counter(deck))
            self.assertEqual([g.id for g in config.goals], ['core', 'core-four', 'full'])
        self.assertEqual((self.HYDRA.extra_recipe.keys() ^ self.ZERO_DAY.extra_recipe.keys()), {30342076, 13536606, 37458564, 94259633})

    def test_every_registered_evaluation_is_readable(self):
        """policy に登録された評価のうち、ホストで読めないものには必ず控えがある。"""
        policy = json.loads((REPO / 'scripts/verify/policy/SacredBeasts.json').read_text(encoding='utf-8'))
        for config in (self.HYDRA, self.ZERO_DAY):
            self.assertEqual(config.family, policy['hand_family'])
            got = C.evaluation_sources(config, SimpleNamespace(eval_sets=policy['eval_sets'], eval_seeds=policy.get('eval_seeds', [])))
            self.assertEqual(len(got), len(policy['eval_sets']))

    def test_starter(self):
        for hand, want in (({K.HAMON}, True), ({K.SOUL}, True), ({K.LIBERATION}, True), ({K.MARTYR, K.THUNDERCLAP}, True), ({K.MARTYR, K.URIA}, True),
                           ({K.MARTYR}, False), ({K.URIA, K.PARADISE, K.THUNDERCLAP}, False), ({K.CONTROLLER, 14558127}, False)):
            self.assertEqual(K.sacred_beasts_starter(frozenset(hand)), want, hand)

    def judge(self, acts=(), **over):
        field = [(K.SUPER_THUNDER, 5, 1), (K.URIA, 3, 1), (K.FOUR, 2, 1), (K.GOUSATSU, 7, 10)]
        b = {'field': over.pop('field', field), 'hand': [K.RAVIEL], 'grave': [K.FIREWALL, K.HYDRIVE, K.HAMON], 'removed': [], **over}
        b['field'] = [dict(zip(('code', 'zone', 'position'), c)) for c in b['field']]
        got = K.judge_sacred_beasts(b, list(acts))
        return {name for name, ok in got.checks.items() if not ok}, got.violations

    def test_judge(self):
        field = [(K.SUPER_THUNDER, 5, 1), (K.URIA, 3, 1), (K.FOUR, 2, 1)]
        self.assertEqual(self.judge(), (set(), []))
        self.assertEqual(self.judge(field=[*field, (K.GOUSATSU, 7, 5)])[0], {'合殺の伏せ', '相手ターン融合の準備'})  # 表側の合殺は数えない
        self.assertEqual(self.judge(hand=[])[0], {'相手ターン融合の準備'})
        self.assertEqual(self.judge(hand=[K.RAVIEL, K.HAMON], grave=[K.FIREWALL, K.HYDRIVE])[0], set())
        self.assertEqual(self.judge(grave=[K.HAMON, K.FIREWALL])[0], {'四花の蘇生先'})
        self.assertEqual(self.judge(field=[(K.SUPER_THUNDER, 0, 1), *field[1:], (K.GOUSATSU, 7, 10)])[0], {'メイン1・2の空き', '超雷龍（EXゾーン）'})
        self.assertEqual(self.judge(field=[(K.SUPER_THUNDER, 5, 1), (K.FOUR, 2, 1), (K.GOUSATSU, 7, 10)])[0], {'場のウリア', '相手ターン融合の準備'})
        used, again = {'act': 'Activate', 'code': K.FOUR}, {'act': 'SpSummon', 'code': K.FOUR}
        self.assertEqual(self.judge([again, used])[0], {'四花②が未使用'})
        self.assertEqual(self.judge([again, used, again])[0], set())
        violations = self.judge(field=[*field, (K.GOUSATSU, 7, 10), (14558127, 4, 8)])[1]
        self.assertRegex(violations[0], '手札誘発のモンスターを場に残した.*14558127')

    def test_placement(self):
        """置き場所は実戦判定だけが見る。サイトの目標（カードがそろったか）は、場所によらず満たす。"""
        cards = D.Cards()
        rules = SimpleNamespace(cards=cards, db=SimpleNamespace(norm=lambda c: c), policy=SimpleNamespace(hand_traps=()), must_set=lambda c: False)
        hand = {'codes': [K.HAMON, K.SOUL, K.BOLT, K.MARTYR, K.LIBERATION], 'learned': False}
        for thunder, four, missing in ((5, 2, []), (6, 2, []), (2, 6, ['実戦 超雷龍（EXゾーン）', '実戦 四花繚乱（メイン3）']), (4, 2, ['実戦 超雷龍（EXゾーン）']), (5, 4, ['実戦 四花繚乱（メイン3）'])):
            field = [(K.SUPER_THUNDER, thunder, 1), (K.URIA, 3, 1), (K.FOUR, four, 1), (K.GOUSATSU, 7, 10)]
            b = {'field': [dict(zip(('code', 'zone', 'position'), c)) for c in field], 'hand': [K.RAVIEL], 'grave': [K.FIREWALL, K.HYDRIVE, K.HAMON], 'removed': []}
            for config in (self.HYDRA, self.ZERO_DAY):
                got = C.evaluate(config, rules, hand, {'error': None, 'board': b, 'acts': []}, True)
                self.assertEqual((got['outcome'], got['missing']), ('full_unreached' if missing else 'success', missing), (config.name, thunder, four))
                self.assertEqual(got['site_goals'], {'core': True, 'core-four': True, 'full': True})

    def test_common_code_has_no_deck_knowledge(self):
        """三幻魔固有の条件は、設定の側だけに置く。"""
        source = (REPO / 'scripts/board_sim_collect_failures.py').read_text(encoding='utf-8')
        for code in {**self.HYDRA.main_recipe, **self.HYDRA.extra_recipe, **self.ZERO_DAY.main_recipe, **self.ZERO_DAY.extra_recipe}:
            self.assertNotIn(str(code), source)


if __name__ == '__main__':
    unittest.main()
