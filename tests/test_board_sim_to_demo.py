"""Tests for scripts/board_sim_to_demo.py（盤面シミュレーターの手順を手本にする変換）。

標準ライブラリだけで動く。アリーナと学習用のエンジンは、問い合わせの列を書いた偽物に置き換える。書き出した手本は、本物の
scripts/verify の読み込みと再生の照合（replay.replay）にかける。"""
import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import board_sim_to_demo as T  # noqa: E402
from tests import test_board_sim_reproduce as H  # noqa: E402

M, D = T.M, T.D
VERIFY = REPO / 'scripts/verify'
Z, R, V = (T.verify_module(n, VERIFY) for n in ('npz', 'replay', 'verify'))
A, B, C, X, TRAP = H.A, H.B, H.C, H.X, H.TRAP
GHOST, OGRE, QUICK, PLAIN, WALL = 10000500, 10000600, 10000700, 10000800, 10000900  # 手札誘発 2 種、速攻魔法、ほか
LEDGER = [(A, 0, 33, 'エー', 1), (A + 1, A, 33, 'エー（別絵）', 1), (B, 0, 33, 'ビー', 1), (C, 0, 33, 'シー', 1), (X, 0, 97, 'エックス', 1), (TRAP, 0, 4, 'トラップ', 1),
          (GHOST, 0, 33, 'うさぎ', 1), (OGRE, 0, 33, 'わらし', 1), (QUICK, 0, 0x10002, '速攻', 1), (PLAIN, 0, 33, 'ただの', 1), (WALL, 0, 33, 'かべ', 1)]
CARDS = T.Cards(ledger=LEDGER)
RULES = T.Rules(lambda c: c in (GHOST, OGRE), lambda c: c in (TRAP, QUICK))
MAIN = [A] * 3 + [B] * 3 + [C] * 3 + [TRAP] * 3 + [GHOST] * 3 + [OGRE] * 3 + [QUICK] * 3 + [PLAIN] * 3 + [WALL] * 16
DECK = (MAIN, [X])
card, side, idle, opt, ask, END, END_PHASE, CANCEL = H.card, H.side, H.idle, H.opt, H.ask, H.END, H.END_PHASE, H.CANCEL


def summon_route(*extra, **kw):
    """A を召喚してターンを終える。残りデッキはサイトの 4 枚のデッキの 3 枚。"""
    on = side(field=[(A, 0, 1)])
    return H.route([idle('summon', card(A, 'hand')), H.place(0)], [*extra, END], final=on, boards=[on, on], goal=[(A, 0)], **kw)


def hand_rows(codes):
    return [(c, 'hand', i) for i, c in enumerate(codes)]


def state(message, *options, field=(), hand=(), **kw):
    """自分の盤面を決めた問い合わせ。山札は 40 枚から初手 5 枚を引いた 35 枚。"""
    return ask(message, *options, cards=[*field, *hand_rows(hand)] or [(C, 'grave', 0)], **{'deck': 35, **kw})


class Fill(unittest.TestCase):
    def fill(self, hand=(A,), chosen=(), need=None, seed=1, main=MAIN):
        need = T.required_cards(summon_route(), CARDS) if need is None else need
        return T.fill_hand(list(hand), main, need, list(chosen), RULES, CARDS, random.Random(seed))

    def test_prefers_hand_traps_and_sets_without_duplicates(self):
        for seed in range(20):
            self.assertEqual(sorted(self.fill(seed=seed)), sorted([TRAP, GHOST, OGRE, QUICK]))

    def test_never_takes_a_card_the_route_uses(self):
        need = T.Counter({A: 1, TRAP: 1, GHOST: 1})
        for seed in range(20):
            self.assertFalse({A, TRAP, GHOST} & set(self.fill(need=need, seed=seed)))

    def test_same_seed_same_hand(self):
        self.assertEqual(self.fill(seed=3), self.fill(seed=3))

    def test_chosen_cards_come_first(self):
        out = self.fill(chosen=['ただの', str(B)])
        self.assertEqual(out[:2], [PLAIN, B])
        self.assertEqual(len(out), 4)

    def test_chosen_card_of_the_route_needs_a_spare_copy(self):
        self.assertEqual(self.fill(chosen=['エー'])[0], A)  # 3 枚のうち 1 枚だけ手順に要る
        with self.assertRaisesRegex(M.InputError, '残っていません'):
            self.fill(chosen=['エー'], need=T.Counter({A: 3}))

    def test_bad_requests(self):
        for kw, text in ((dict(chosen=['無い札']), 'ありません'), (dict(chosen=['ただの'] * 5), '4 枚まで'), (dict(hand=(A,) * 6), '超えています'),
                         (dict(main=[A] * 40), '足りず')):
            with self.subTest(text), self.assertRaisesRegex(M.InputError, text):
                self.fill(**kw)

    def test_full_hand_needs_nothing(self):
        self.assertEqual(self.fill(hand=(A, B, C, TRAP, WALL)), [])


class Decks(unittest.TestCase):
    def test_every_zone_counts(self):
        on = {**side(field=[(A, 0, 1), (X, 5, 1)], hand=(B,), grave=(C, C), removed=(TRAP,))}
        on['field'][1]['materials'] = [B]
        need = T.required_cards(H.route([END], final=on, goal=[(A, 0)]), CARDS)
        self.assertEqual(need, {A: 1, X: 1, B: 2, C: 2, TRAP: 1})

    def test_selected_card_counts_even_if_never_seen_on_a_board(self):
        self.assertEqual(T.required_cards(summon_route(H.select([card(C, 'deck', 2)])), CARDS)[C], 1)

    def test_missing_cards_are_named(self):
        with self.assertRaisesRegex(M.InputError, 'トラップ（必要 4 枚、デッキに 3 枚）'):
            T.check_deck(T.Counter({TRAP: 4, A: 1}), DECK, 'D', CARDS)

    def test_other_illustration_is_the_same_card(self):
        far = T.Cards(ledger=[(A, 0, 33, 'エー', 1), (A + 500, A, 33, 'エー', 1), (A + 600, A, 33, 'ルール上エー', 1)])
        far.rows = {A: ('エー',), A + 500: ('エー',), A + 600: ('ルール上エー',)}
        self.assertEqual([far.canonical(c) for c in (A, A + 500, A + 600)], [A, A, A + 600])

    def test_ydk(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d, 'decks')
            folder.mkdir()
            text = '#created by x\n#main\n' + '\n'.join(map(str, MAIN)) + f'\n#extra\n{X}\n!side\n{B}\n'
            (folder / 'My.ydk').write_text(text)
            self.assertEqual(T.load_deck('My', folder), ('My', DECK))
            other = Path(d, 'My.ydk')
            other.write_text(text.replace(str(TRAP), str(A), 1))
            with self.assertRaisesRegex(M.InputError, '中身が違います'):
                T.load_deck(str(other), folder)
            with self.assertRaisesRegex(M.InputError, 'ありません'):
                T.load_deck('None', folder)
            (folder / 'Bad.ydk').write_text('#main\nabc\n')
            with self.assertRaises(M.InputError):
                T.load_deck('Bad', folder)


class Planning(unittest.TestCase):
    def plan(self, data, **kw):
        return T.make_plan(data, 'Mine', DECK, 'Other', ([B] * 40, [X] * 2), kw.pop('chosen', []), 7, RULES, CARDS)

    def test_fixture_is_the_real_decks(self):
        plan = self.plan(summon_route(H.select([card(C, 'deck', 2)])))
        mine, other = ([r for r in plan.fixture if r[1] == p] for p in (0, 1))
        self.assertEqual(sorted(r[0] for r in mine), sorted(MAIN + [X]))
        self.assertEqual(sorted(r[0] for r in other), sorted([B] * 40 + [X] * 2))
        for rows in (mine, other):
            self.assertEqual(sum(r[3] == M.HAND for r in rows), 5)
        self.assertEqual([r[0] for r in mine if r[3] == M.HAND], [A, *plan.filler])
        library = [r[0] in (A, C) for r in mine if r[3] == M.DECK]
        self.assertEqual(library, sorted(library))  # 手順で使うカードは下
        self.assertEqual((plan.make['deck1'], plan.make['deck2'], plan.make['seed']), ('Mine', 'Other', 7))

    def test_boards_get_the_filler_and_the_deck_size(self):
        plan = self.plan(summon_route())
        for b in T.boards(plan.data):
            self.assertEqual((b['hand'][-4:], b['deck_count'], b['extra_count']), (plan.filler, 3 + 36 - 4, 1))

    def test_missing_end_turn_is_added(self):
        on = side(field=[(A, 0, 1)])
        plan = self.plan(H.route([idle('summon', card(A, 'hand')), H.place(0)], final=on, goal=[(A, 0)]))
        self.assertEqual(plan.data['route']['responses'][-1]['action'], {'type': 'end_turn'})
        self.assertIn('補った', plan.assumptions[0]['text'])
        M.load_route(json.dumps(plan.data))  # 直した手順も、入力の検査を通る
        self.assertEqual(self.plan(summon_route()).assumptions, [])

    def test_setting_a_hand_trap_is_refused_before_the_engine(self):
        data = H.route([idle('set_monster', card(GHOST, 'hand'))], [END], hand=(GHOST,))
        data['deck']['main'].append({'code': GHOST})
        with self.assertRaises(T.Rejected) as e:
            self.plan(data)
        self.assertIn('うさぎ', e.exception.reasons[0])


class Play(unittest.TestCase):
    """アリーナ側の打ち直し。"""

    def play(self, data, filler, *prompts, auto_set=True):
        data = M.load_route(json.dumps(data))
        adapted, assumptions = T.adapt(data, DECK, filler, CARDS)
        self.plan = T.Plan(adapted, [], {**M.make_config(1), 'deck1': 'Mine', 'deck2': 'Other'}, filler, assumptions)
        session = H.FakeSession(*prompts)
        result = T.play(self.plan, session, CARDS, RULES, auto_set)
        json.dumps(result)
        T.to_text({**T.report(self.plan, result, result['rejections'], CARDS), 'out': 'x'})
        return result, session.chosen

    def start(self, filler):
        return (state('select_idlecmd', opt('Summon', 'h1', A), END_PHASE, hand=[A, *filler]), state('select_place', opt(place=1), opt(place=2), hand=filler))

    def test_sets_what_is_left_then_ends(self):
        filler, on = [TRAP, GHOST, QUICK, PLAIN], (A, 'mzone', 0)
        result, chosen = self.play(
            summon_route(), filler, *self.start(filler),
            state('select_idlecmd', opt('MSet', 'h2', GHOST), opt('Set', 'h1', TRAP), opt('Set', 'h3', QUICK), END_PHASE, field=[on], hand=filler),
            state('select_place', *(opt(place=p) for p in range(8, 13)), field=[on], hand=filler),
            state('select_idlecmd', opt('Set', 'h2', QUICK), END_PHASE, field=[on, (TRAP, 'szone', 1, 10)], hand=[GHOST, QUICK, PLAIN]),
            state('select_place', *(opt(place=p) for p in (8, 10, 11, 12)), field=[on, (TRAP, 'szone', 1, 10)], hand=[GHOST, QUICK, PLAIN]),
            state('select_idlecmd', END_PHASE, field=[on, (TRAP, 'szone', 1, 10), (QUICK, 'szone', 2, 10)], hand=[GHOST, PLAIN]),
            state('x', turn=2, to_play=1, field=[on, (TRAP, 'szone', 1, 10), (QUICK, 'szone', 2, 10)], hand=[GHOST, PLAIN]))
        self.assertEqual((result['rejections'], result['failure']), ([], None))
        self.assertEqual(chosen, [0, 0, 1, 1, 0, 1, 0])
        self.assertEqual([c['zone'] for c in result['auto_sets']], [8, 9])
        self.assertTrue(result['final_board_match'] and result['goal_reached'])
        self.assertEqual(result['record']['board'], sorted([A, TRAP, QUICK]))  # 手本の盤面には、伏せたカードも入る
        self.assertEqual(result['left_in_hand']['cards'], [])
        self.assertEqual(result['record']['hand'], [A, *filler])
        line = T.make_line('c', self.plan, result, {'route_sha256': 'ab' * 32})
        self.assertEqual((line['summons'], line['sets'], line['opponent']), (1, 2, 'Other'))

    def end_with_trap(self, auto_set=True, options=(opt('Set', 'h1', TRAP), END_PHASE), field=(), final=None):
        filler, on = [TRAP, GHOST, OGRE, PLAIN], [(A, 'mzone', 0), *field]
        return self.play(summon_route(), filler, *self.start(filler), state('select_idlecmd', *options, field=on, hand=filler),
                         state('x', turn=2, to_play=1, field=final or on, hand=filler), auto_set=auto_set)[0]

    def test_without_auto_set_a_leftover_is_refused(self):
        result = self.end_with_trap(auto_set=False)
        self.assertEqual(len(result['rejections']), 1)
        self.assertIn('トラップ', result['rejections'][0])
        self.assertIsNone(result['record'])

    def test_a_trap_that_cannot_be_set_is_reported_not_refused(self):
        result = self.end_with_trap(options=(END_PHASE,))
        self.assertEqual((result['rejections'], result['left_in_hand']), ([], {'cards': [TRAP], 'free_zones': 5}))

    def test_other_differences_are_still_found(self):
        result = self.end_with_trap(options=(END_PHASE,), final=[(A, 'mzone', 0), (C, 'szone', 0)])
        self.assertIn('最終盤面がサイトと違う', result['rejections'][0])

    def test_leaves_the_zone_the_route_uses_later(self):
        """ターン終了後に手順が置くゾーンは最後まで空けておく。空きがそこだけになれば、エンジンは場所を尋ねない。"""
        spot = [{'controller': 0, 'location': 'szone', 'sequence': z, 'zone': 7 + z} for z in range(5)]
        late = H.reply('place', {'type': 'select_place', 'places': [spot[2]]}, places=spot)
        on = side(field=[(A, 0, 1)])
        data = H.route([idle('summon', card(A, 'hand')), H.place(0)], [END, late], final=on, boards=[on, on], goal=[(A, 0)])
        filler, field = [TRAP, GHOST, OGRE, PLAIN], [(A, 'mzone', 0), (C, 'szone', 0), (C, 'szone', 3), (C, 'szone', 4)]
        used = [{'code': C, 'zone': z, 'position': 1} for z in (7, 10, 11)]
        for b in T.boards(data)[1:]:
            b['field'] += used if not any(c['code'] == C for c in b['field']) else []
        rest = [GHOST, OGRE, PLAIN]
        result, chosen = self.play(
            data, filler, *self.start(filler), state('select_idlecmd', opt('Set', 'h1', TRAP), END_PHASE, field=field, hand=filler),
            state('select_place', opt(place=10), opt(place=9), field=field, hand=filler),
            state('select_idlecmd', END_PHASE, field=[*field, (TRAP, 'szone', 1, 10)], hand=rest),
            state('x', turn=2, to_play=1, field=[*field, (TRAP, 'szone', 1, 10)], hand=rest))
        self.assertEqual((result['rejections'], result['failure'], chosen[3]), ([], None, 1))
        self.assertEqual(result['responses'][-1]['result'], 'skipped')

    def test_hand_trap_set_as_a_monster_is_refused_afterwards(self):
        result = self.end_with_trap(options=(END_PHASE,))
        result['decisions'].append({'to_play': 0, 'sig': ['MSet', GHOST]})
        self.assertIn('手札誘発', T.rejections(result, RULES, CARDS)[0])

    def test_unknown_card_is_the_drawn_one_not_the_filler(self):
        """ドローしたカード（不明なカード）をコストにする。"""
        filler = [GHOST, OGRE, TRAP, WALL]
        cost = H.select([card(0, 'hand')], [card(0, 'hand'), card(B, 'hand', 1)], prompt='select_card')
        after = side(hand=(B,), grave=(0,), deck=1)
        data = H.route([idle('activate', card(A, 'hand', description=A << 4)), cost], [END], boards=[after, after], final=after)
        drawn = [*filler, PLAIN, B]
        grave, left = PLAIN, [*filler, B]
        result, chosen = self.play(data, filler, state('select_idlecmd', opt('Activate', 'h1', A, 10010), END_PHASE, hand=[A, *filler], deck=35),
                         state('select_card', *(opt(spec=f'h{i + 1}', code=c) for i, c in enumerate(drawn)), hand=drawn, deck=33),
                         state('select_idlecmd', END_PHASE, field=[(grave, 'grave', 0)], hand=left, deck=33),
                         state('x', turn=2, to_play=1, field=[(grave, 'grave', 0)], hand=left, deck=33))
        self.assertEqual((result['rejections'], chosen[1]), ([], 4))
        self.assertIn('ただの', result['assumptions'][0]['text'])

    def ask_end_trigger(self, *prompts, passes=()):
        filler, on = [GHOST, OGRE, PLAIN, WALL], [(A, 'mzone', 0)]
        yes = H.yes_no('yes', 0, card(A, 'mzone'))
        rows = H.route([idle('summon', card(A, 'hand')), H.place(0)], [END, *passes, yes], final=side(field=[(A, 0, 1)]),
                       boards=[side(field=[(A, 0, 1)])] * 2, goal=[(A, 0)])
        return self.play(rows, filler, *self.start(filler), state('select_idlecmd', END_PHASE, field=on, hand=filler),
                         *(state(m, *o, field=on, hand=filler) for m, *o in prompts), state('x', turn=2, to_play=1, field=on, hand=filler))

    def test_trigger_asked_as_a_chain_choice(self):
        """手札誘発が一緒に候補になると、「はい・いいえ」がチェーンの選択に変わる。発動せずに飛ばさない。"""
        both = ('select_chain', opt('Activate', 'h1', GHOST, 10010), opt('Activate', 'm1', A, 10010), CANCEL)
        for passes in ((), (H.chain_pass(card(C, 'grave', description=C << 4)),)):
            result, chosen = self.ask_end_trigger(both, passes=passes)
            self.assertEqual((result['rejections'], chosen[3]), ([], 1))
            self.assertTrue(any('説明番号' in a['text'] for a in result['assumptions']))

    def test_pass_that_already_listed_the_effect_stays_a_pass(self):
        both = ('select_chain', opt('Activate', 'm1', A, 10010), CANCEL)
        result, chosen = self.ask_end_trigger(both, both, passes=(H.chain_pass(card(A, 'mzone', description=A << 4)),))
        self.assertEqual((result['rejections'], chosen[3:]), ([], [1, 0]))

    def test_new_optional_effect_is_declined_and_noted(self):
        filler, on = [GHOST, OGRE, PLAIN, WALL], [(A, 'mzone', 0)]
        for message in ('select_effectyn', 'select_yesno'):
            result, chosen = self.play(
                summon_route(), filler, *self.start(filler), state(message, opt('Activate', '', B, 10012), CANCEL, field=on, hand=filler),
                state('select_idlecmd', END_PHASE, field=on, hand=filler), state('x', turn=2, to_play=1, field=on, hand=filler))
            self.assertEqual((result['rejections'], chosen[2]), ([], 1))
            self.assertIn('ビー', result['assumptions'][0]['text'])

    def test_a_forced_choice_still_stops(self):
        filler = [GHOST, OGRE, PLAIN, WALL]
        result, _ = self.play(summon_route(), filler, *self.start(filler), state('select_card', opt(spec='h1', code=GHOST), opt(spec='h2', code=OGRE), hand=filler))
        self.assertEqual(result['status'], 'diverged')
        self.assertIn('止まった理由', result['rejections'][-1])


class TrainFake:
    """学習用のエンジン。replay.Session と observe() の両方の口を持つ。X素材・山札・選択の途中経過は出さない。"""

    def __init__(self, *prompts, message=11, lua=0):
        self.prompts, self.n, self.message, self.lua = prompts, 0, message, lua

    def snapshot(self):
        s = self.prompts[self.n]
        return {**{k: v for k, v in s.items() if k != 'deck_codes'}, 'turn_player': 0, 'cards': [{k: v for k, v in c.items() if k != 'overlay'} for c in s['cards']]}

    def observe(self):
        actions = bytearray(8 * 12)
        for i in range(len(self.prompts[self.n]['actions'])):
            actions[i * 12 + 3] = self.message
        arr = Z.Arr
        return {'cards_': arr('|u1', (2, 41), bytes([self.n] * 82)), 'global_': arr('|u1', (23,), bytes(23)), 'actions_': arr('|u1', (8, 12), bytes(actions)),
                'h_actions_': arr('|u1', (4, 14), bytes(56)), 'chain': (self.n, 0, -1, 0)}

    def row(self):
        return {k: v if k == 'chain' else v.data for k, v in self.observe().items()}

    def step(self, index):
        self.n += 1
        return False

    def lua_errors(self):
        return self.lua

    def close(self):
        pass


class Export(unittest.TestCase):
    def prompts(self, final=((A, 'mzone', 0), (TRAP, 'szone', 1, 10))):
        return (state('select_idlecmd', opt('Summon', 'h1', A), END_PHASE, hand=[A, TRAP]), state('select_chain', CANCEL, to_play=1, hand=[TRAP]),
                state('select_idlecmd', opt('Set', 'h1', TRAP), END_PHASE, field=[(A, 'mzone', 0)], hand=[TRAP]),
                state('select_idlecmd', END_PHASE, field=final), state('x', turn=2, to_play=1, field=final))

    def line(self):
        p = self.prompts()
        mine = [[i, M.sig(p[n]['actions'][i])] for n, i in ((0, 0), (2, 0), (3, 0))]
        return {'schema': T.LINE_SCHEMA, 'case_id': 'case-1', 'fixture': [], 'make': {**M.make_config(5), 'deck1': 'Mine', 'deck2': 'Other'}, 'seed': 5,
                'hand': [A, TRAP], 'hist': [0, 0, 0, 0], 'mine': mine, 'board': sorted([A, TRAP]), 'field': M.read_board(p[-1]),
                'opponent_steps': [], 'board_sim': {'route_sha256': 'ab' * 32}}

    def test_written_demo_passes_the_replay_of_verify(self):
        line = self.line()
        arrays = T.record_line(line, TrainFake(*self.prompts()), Z.Arr)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            T.write_index(root, [T.write_demo(root, line, arrays)])
            (case, path), = V.DemoSet(root).demos
            self.assertEqual(case, 'case-1')
            got, rec = V.load_arrays(path / 'observations.npz'), json.loads((path / 'record.json').read_text())
        self.assertEqual({k: (v.descr, v.shape) for k, v in got.items()},
                         {'cards_': ('|u1', (3, 2, 41)), 'global_': ('|u1', (3, 23)), 'actions_': ('|u1', (3, 8, 12)), 'h_actions_': ('|u1', (3, 4, 14)),
                          'chain': ('<i4', (3, 4)), 'labels': ('<i4', (3,)), 'loss': ('<f4', (3,)), 'message': ('<i4', (3,)), 'turn': ('<i4', (3,))})
        self.assertEqual((R.kind_of(rec), got['loss'].values(), rec['decisions']), ('hist', (1.0,) * 3, 3))
        for change, ok in ({}, True), ({'board': [A]}, False), ({'hist': [0, 0, 1, 0]}, False):
            self.assertIs(R.replay(lambda *_: TrainFake(*self.prompts()), {**rec, **change}, got)['ok'], ok)

    def test_position_choices_are_not_taught(self):
        arrays = T.record_line(self.line(), TrainFake(*self.prompts(), message=T.POSITION_MESSAGE), Z.Arr)
        self.assertEqual(arrays['loss'].values(), (0.0,) * 3)
        self.assertEqual(T.POSITION_MESSAGE, V.POSITION_MESSAGE)

    def test_any_difference_between_the_engines_is_refused(self):
        other = [(A, 'mzone', 0), (TRAP, 'szone', 2, 10)]
        mine = self.line()['mine']
        for text, line, session in (
                ('選択肢の中身', {'mine': [mine[0], [0, ['Set', B, *mine[1][1][2:]]], mine[2]]}, TrainFake(*self.prompts())),
                ('選択肢 9', {'hist': [9, 0, 0, 0]}, TrainFake(*self.prompts())), ('1 ターン目が同じところ', {'hist': [0, 0, 0]}, TrainFake(*self.prompts())),
                ('最終盤面', {}, TrainFake(*self.prompts(other))), ('スクリプト', {}, TrainFake(*self.prompts(), lua=2))):
            with self.subTest(text), self.assertRaisesRegex(T.Rejected, text):
                T.record_line({**self.line(), **line}, session, Z.Arr)

    def test_nothing_is_left_after_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, 'demos')
            with self.assertRaises(T.Rejected), T.staged(out) as tmp:
                (tmp / 'x').write_text('x')
                raise T.Rejected(['だめ'])
            self.assertEqual(list(Path(d).iterdir()), [])
            with T.staged(out) as tmp:
                (tmp / 'x').write_text('x')
            self.assertEqual([p.name for p in Path(d).iterdir()], ['demos'])

    def verify(self, code, **status):
        def fake(argv, **_kw):
            checks = {k: {'status': status.get(f'i{k}', 'pass'), 'counts': {}, 'violations': [{'kind': 'unset_spell_trap'}] if status else [], 'uncheckable': []} for k in '234'}
            Path(argv[-1]).write_text(json.dumps({'checks': checks}))
            return code
        with tempfile.TemporaryDirectory() as d:
            return T.verified(Path(d), 'Mine', mock.Mock(main=fake))

    def test_verify_must_pass_every_item(self):
        self.assertEqual(self.verify(0)['items'], {'2': 'pass', '3': 'pass', '4': 'pass'})
        for code, status in ((1, {'i3': 'fail'}), (0, {'i4': 'not_run'}), (3, {})):
            with self.subTest(code), self.assertRaisesRegex(T.Rejected, 'verify に不合格'):
                self.verify(code, **status)

    def test_lines_must_match_the_decks(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('Mine', 'Other'):
                Path(d, f'{name}.ydk').write_text('#main\n' + f'{WALL}\n' * 40 + '#extra\n!side\n')
            line = {**self.line(), 'fixture': [[WALL, p, p, 1, i, 8] for p in (0, 1) for i in range(40)]}
            paths = [Path(d, f'{i}.json') for i in range(2)]
            paths[0].write_text(json.dumps(line))
            self.assertEqual(len(T.load_lines(paths[:1], Path(d))), 1)
            for text, other in (('重複', line), ('play のときと違います', {**line, 'case_id': 'b', 'fixture': line['fixture'][1:]}), ('play の出力では', {'schema': 'x'})):
                paths[1].write_text(json.dumps(other))
                with self.subTest(text), self.assertRaisesRegex(M.InputError, text):
                    T.load_lines(paths, Path(d))


class Main(unittest.TestCase):
    def run_main(self, *argv, data=None):
        with tempfile.TemporaryDirectory() as d:
            for name in ('Mine', 'Artmage'):
                Path(d, f'{name}.ydk').write_text('#main\n' + '\n'.join(map(str, MAIN)) + f'\n#extra\n{X}\n!side\n')
            route = Path(d, 'route.json')
            route.write_text(json.dumps(data or summon_route()))
            out, err = io.StringIO(), io.StringIO()
            with (mock.patch.object(T, 'verify_dir', lambda: VERIFY), mock.patch.object(T, 'load_rules', lambda *_: RULES), mock.patch.object(T, 'Cards', lambda _: CARDS),
                  mock.patch.dict(T.os.environ, {'ENGINE_DECKS': d}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
                code = T.main([x.format(d=d, route=route) for x in argv])
        return code, out.getvalue(), err.getvalue()

    def test_check(self):
        code, out, _ = self.run_main('check', '{route}', '--deck', 'Mine', '--json')
        row = json.loads(out)
        self.assertEqual((code, row['status'], len(row['hand']), row['opponent']), (0, 'checked', 5, 'Artmage'))

    def test_input_errors(self):
        short = summon_route()
        short['deck']['main'] = [{'code': c} for c in (A, GHOST, GHOST, GHOST, GHOST)]
        short['goal']['hand'] = [{'code': GHOST}] * 4
        for argv, data, text in ((('check', '{route}', '--deck', 'Nope'), None, 'Nope'), (('check', '{d}/none.json', '--deck', 'Mine'), None, 'none'),
                                 (('check', '{route}', '--deck', 'Mine'), short, '足りません'), (('play', '{route}', '--deck', 'Mine', '--out', '{route}'), None, '既にある'),
                                 (('check', '{route}', '--deck', 'Mine', '--case-id', '../x'), None, 'case-id')):
            with self.subTest(text):
                code, out, err = self.run_main(*argv, data=data)
                self.assertIn(text, err)
                self.assertEqual((code, out), (3 if 'none' in text else 2, ''))

    def test_rejection_is_one(self):
        data = H.route([idle('set_monster', card(GHOST, 'hand'))], [END], hand=(GHOST,))
        data['deck']['main'].append({'code': GHOST})
        code, out, _ = self.run_main('check', '{route}', '--deck', 'Mine', data=data)
        self.assertEqual(code, 1)
        self.assertIn('手札誘発', out)


if __name__ == '__main__':
    unittest.main()
