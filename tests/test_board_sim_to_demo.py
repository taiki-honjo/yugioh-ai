"""Tests for scripts/board_sim_to_demo.py（盤面シミュレーターの手順を手本にする変換）。

標準ライブラリだけで動く。アリーナと学習用のエンジンは、問い合わせの列を書いた偽物に置き換える。書き出した手本は、本物の
scripts/verify の読み込みと再生の照合（replay.replay）にかける。"""
import contextlib
import ctypes
import errno
import io
import json
import os
from pathlib import Path
import random
import re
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
MAIN = [A] * 3 + [B] * 3 + [C] * 3 + [TRAP] * 3 + [GHOST] * 3 + [OGRE] * 3 + [QUICK] * 3 + [PLAIN] * 3 + [WALL] * 3 + [10002000 + 100 * i for i in range(13)]
DECK = (MAIN, [X])
card, side, idle, opt, ask, END, END_PHASE, CANCEL = H.card, H.side, H.idle, H.opt, H.ask, H.END, H.END_PHASE, H.CANCEL


def summon_route(*extra, **kw):
    """A を召喚してターンを終える。残りデッキはサイトの 4 枚のデッキの 3 枚。"""
    on = side(field=[(A, 0, 1)])
    return H.route([idle('summon', card(A, 'hand')), H.place(0)], [*extra, END], final=on, boards=[on, on], goal=[(A, 0)], **kw)


def ydk(main=MAIN, extra=(X,)):
    return '\n'.join(['#main', *map(str, main), '#extra', *map(str, extra), '!side', ''])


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
            self.assertEqual(T.load_deck('My', folder, CARDS), ('My', DECK))
            other = Path(d, 'My.ydk')
            other.write_text(text.replace(str(TRAP), '10009000', 1))
            with self.assertRaisesRegex(M.InputError, '中身が違います'):
                T.load_deck(str(other), folder, CARDS)
            with self.assertRaisesRegex(M.InputError, 'ありません'):
                T.load_deck('None', folder, CARDS)
            (folder / 'Bad.ydk').write_text('#main\nabc\n')
            with self.assertRaises(M.InputError):
                T.load_deck('Bad', folder, CARDS)

    def test_illegal_decks_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for text, main, extra in (('3 枚を超えています: かべ（16 枚）', [WALL] * 16 + MAIN[:24], [X]), ('エー（4 枚）', [A + 1, *MAIN], [X]),
                                      ('メインデッキに入れられない.*エックス', [*MAIN, X], []), ('EXデッキに入れられない.*ビー', MAIN[:3] + MAIN[6:] + [10009000] * 3, [B]),
                                      ('カード番号ではない', [*MAIN, '²'], [X]), ('カード番号ではない', [*MAIN, '１２'], [X]), ('カード番号ではない', [*MAIN, '9' * 5000], [X]),
                                      ('カード番号ではない', [*MAIN, 0], [X]), ('カード番号ではない', [*MAIN, '1_0'], [X])):
                Path(d, 'Bad.ydk').write_text(ydk(main, extra))
                with self.subTest(text), self.assertRaisesRegex(M.InputError, text):
                    T.load_deck('Bad', Path(d), CARDS)
            Path(d, 'Ok.ydk').write_text(ydk([*MAIN, 10009999], [X]))  # 種類の分からないカードは、枚数だけを見る
            self.assertEqual(len(T.load_deck('Ok', Path(d), CARDS)[1][0]), 41)

    def test_copies_picked_together_are_all_reserved(self):
        two = [card(C, 'deck', 2), card(C, 'deck', 3)]
        stock = lambda data, n=3: data['deck'].update(main=[{'code': c} for c in (A, A, A, B, C, C, C, TRAP)][:5 + n]) or data  # noqa: E731
        need = T.required_cards(stock(summon_route(H.select(two))), CARDS)
        self.assertEqual(need[C], 2)
        with self.assertRaisesRegex(M.InputError, '残っていません'):
            T.fill_hand([A], MAIN, need, ['シー', 'シー'], RULES, CARDS, random.Random(1))
        # 1 枚ずつ選ぶ形式では、もう選んだカードも同時に要る
        unselect = H.select(two[1:], [*two[1:], card(B, 'deck')], prompt='select_unselect', selected=two[:1])
        self.assertEqual(T.required_cards(stock(summon_route(unselect)), CARDS)[C], 2)
        # 手札の A を出してから、山札の A を 2 枚選ぶ
        both = H.select([card(A, 'deck', 0), card(A, 'deck', 1)])
        self.assertEqual(T.required_cards(stock(summon_route(both)), CARDS)[A], 3)
        # 先に選んだ手札の A は山札に戻ったかもしれない。サイトのデッキの枚数も超えない
        back = H.route([idle('activate', card(B, 'hand', description=B << 4)), H.select([card(A, 'hand')]), H.select([card(A, 'deck', 0)])], [END], hand=(A, B))
        self.assertEqual(T.required_cards(stock(back), CARDS)[A], 1)
        data = summon_route(H.select([card(A, 'deck')]))
        self.assertEqual(T.required_cards(data, CARDS)[A], 1)  # サイトのデッキに 1 枚だけ

    def test_hand_must_come_from_the_main_deck(self):
        self.assertEqual(T.deal([A, A, A + 1], [A, A + 1, A + 1], CARDS), [A, A + 1, A + 1])  # イラスト違いが混ざったデッキ
        data = H.route([END], hand=(X,))
        data['deck']['main'].append({'code': X})
        with self.assertRaisesRegex(M.InputError, '初手: エックス'):
            T.make_plan(data, 'Mine', DECK, 'Other', DECK, [], 1, RULES, CARDS)

    def test_fill_takes_only_ascii_numbers(self):
        for text in ('²', '１', '9' * 5000):
            with self.subTest(text[:3]), self.assertRaisesRegex(M.InputError, 'ありません'):
                T.fill_hand([A], MAIN, T.Counter({A: 1}), [text], RULES, CARDS, random.Random(1))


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

    def set_trap(self, *after):
        filler, on = [TRAP, GHOST, OGRE, PLAIN], (A, 'mzone', 0)
        return self.play(summon_route(), filler, *self.start(filler), state('select_idlecmd', opt('Set', 'h1', TRAP), END_PHASE, field=[on], hand=filler),
                         state('select_place', *(opt(place=p) for p in range(8, 13)), field=[on], hand=filler),
                         *(state('select_idlecmd', END_PHASE, field=[on, *f], hand=filler[1:]) for f in after[:-1]),
                         state('x', turn=2, to_play=1, field=[on, *after[-1]], hand=filler[1:]))[0]

    def test_only_the_observed_zone_of_an_auto_set_may_differ(self):
        right, other = (TRAP, 'szone', 1, 10), (TRAP, 'szone', 3, 10)
        result = self.set_trap([right], [right])
        self.assertEqual((result['rejections'], result['auto_sets']), ([], [{'code': TRAP, 'zone': 8}]))
        self.assertEqual(self.set_trap([right])['rejections'], [])  # 伏せた直後に自動でターンが終わる
        for text, after in (('最初から別の列', ([other], [other])), ('すぐ終わる', ([other],)), ('後で動く', ([right], [other])), ('増える', ([right], [right, other])),
                            ('表になる', ([right], [(TRAP, 'szone', 1, 5)])), ('同時に 2 枚', ([right, other], [right, other]))):
            with self.subTest(text):
                result = self.set_trap(*after)
                self.assertTrue(any('最終盤面がサイトと違う' in x for x in result['rejections']), result['rejections'])
                self.assertIsNone(result['record'])

    def test_line_of_a_played_route_passes_the_check_of_export(self):
        plan = T.make_plan(summon_route(), 'Mine', DECK, 'Other', DECK, ['トラップ', 'うさぎ', 'わらし', 'ただの'], 7, RULES, CARDS)
        on, rest, trap = (A, 'mzone', 0), plan.filler[1:], (TRAP, 'szone', 1, 10)
        result = T.play(plan, H.FakeSession(
            *self.start(plan.filler), state('select_chain', CANCEL, to_play=1, field=[on], hand=plan.filler),
            state('select_idlecmd', opt('Set', 'h1', TRAP), END_PHASE, field=[on], hand=plan.filler),
            state('select_place', opt(place=8), opt(place=9), field=[on], hand=plan.filler), state('select_idlecmd', END_PHASE, field=[on, trap], hand=rest),
            state('x', turn=2, to_play=1, field=[on, trap], hand=rest)), CARDS, RULES)
        line = T.make_line('c', plan, result, {'route_sha256': 'ab' * 32})
        T.check_line(json.loads(json.dumps(line)), 'x')
        self.assertEqual([d['to_play'] for d in line['decisions']], [0, 0, 1, 0, 0, 0])
        self.assertEqual(line['decisions'][0]['pick']['spec'], 'h1')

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
    def prompts(self, final=((A, 'mzone', 0), (TRAP, 'szone', 1, 10)), first=opt('Summon', 'h1', A), reply=CANCEL):
        return (state('select_idlecmd', first, END_PHASE, hand=[A, TRAP]), state('select_chain', reply, to_play=1, hand=[TRAP]),
                state('select_idlecmd', opt('Set', 'h1', TRAP), END_PHASE, field=[(A, 'mzone', 0)], hand=[TRAP]),
                state('select_idlecmd', END_PHASE, field=final), state('x', turn=2, to_play=1, field=final))

    def line(self):
        p = self.prompts()
        mine = [[i, M.sig(p[n]['actions'][i])] for n, i in ((0, 0), (2, 0), (3, 0))]
        hand = [A, TRAP, GHOST, OGRE, PLAIN]
        fixture = [r for player in (0, 1) for r in T.build_fixture(hand, DECK, DECK, {}, CARDS, random.Random(1)) if r[1] == player]
        return {'schema': T.LINE_SCHEMA, 'case_id': 'case-1', 'fixture': fixture, 'make': {**M.make_config(5), 'deck1': 'Mine', 'deck2': 'Other'}, 'seed': 5,
                'hand': hand, 'hist': [0, 0, 0, 0], 'mine': mine, 'decisions': [T.decision(s, 0) for s in p[:4]], 'opponent': 'Other',
                'filler': hand[1:], 'auto_sets': [], 'left_in_hand': {}, 'assumptions': [], 'summons': 1, 'sets': 1, 'note': '', 'board': sorted([A, TRAP]), 'field': M.read_board(p[-1]),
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
                ('選択肢 9', {'hist': [9, 0, 0, 0]}, TrainFake(*self.prompts())), ('1 ターン目が同じところ', {'hist': [0, 0, 0], 'decisions': self.line()['decisions'][:3]}, TrainFake(*self.prompts())),
                ('最終盤面', {}, TrainFake(*self.prompts(other))), ('スクリプト', {}, TrainFake(*self.prompts(), lua=2))):
            with self.subTest(text), self.assertRaisesRegex(T.Rejected, text):
                T.record_line({**self.line(), **line}, session, Z.Arr)

    def test_every_choice_of_both_seats_must_match(self):
        line, prompts = self.line(), list(self.prompts())
        seat = lambda n, **kw: [{**s, **kw} if i == n else s for i, s in enumerate(prompts)]  # noqa: E731
        for text, session in (
                ("相手の選択.*act: 'Cancel' → 'Activate'", self.prompts(reply=opt('Activate', 'h1', GHOST, 10010))), ("自分の選択.*spec: 'h1' → 'h2'", self.prompts(first=opt('Summon', 'h2', A))),
                ('相手の選択.*effect: -1 → 10011', self.prompts(reply=opt('Cancel', effect=10011))), ('to_play: 1 → 0', seat(1, to_play=0)), ('message: .* → .select_card', seat(1, message='select_card')),
                ('chain_size: 0 → 1', seat(1, chain_size=1)), ('options: 1 → 2', seat(1, actions=[dict(CANCEL, index=0), dict(CANCEL, index=1)]))):
            with self.subTest(text), self.assertRaisesRegex(T.Rejected, text):
                T.record_line(line, TrainFake(*session), Z.Arr)

    def test_a_choice_after_turn_one_is_refused(self):
        line, last = self.line(), self.prompts()[-1]
        extra = state('select_idlecmd', END_PHASE, to_play=1, turn=2, field=[(A, 'mzone', 0), (TRAP, 'szone', 1, 10)])
        longer = {**line, 'hist': [*line['hist'], 0], 'decisions': [*line['decisions'], T.decision(extra, 0)]}
        with self.assertRaisesRegex(T.Rejected, '4 手目.*2 ターン目'):
            T.record_line(longer, TrainFake(*self.prompts()[:-1], extra, last), Z.Arr)
        with self.assertRaisesRegex(M.InputError, 'turn_count'):
            T.check_line(longer, 'x')

    def test_extra_deck_count_must_match(self):
        *head, last = self.prompts()
        last = {**last, 'cards': [c for c in last['cards'] if c['location'] != M.EXTRA]}
        with self.assertRaisesRegex(T.Rejected, '最終盤面'):
            T.record_line(self.line(), TrainFake(*head, last), Z.Arr)

    def test_line_is_checked_before_the_engine(self):
        good = self.line()
        T.check_line(json.loads(json.dumps(good)), 'x')
        for key in good:
            with self.subTest(missing=key), self.assertRaises(M.InputError):
                T.check_line({k: v for k, v in good.items() if k != key}, 'x')
            for value in (None, 1.5, 'x', [None], {'x': 1}):
                if key not in ('note', 'assumptions', 'auto_sets', 'left_in_hand') and not (key == 'case_id' and value == 'x'):
                    with self.subTest(key=key, value=value), self.assertRaises(M.InputError):
                        T.check_line({**good, key: value}, 'x')
        for case in ('/tmp/evil', '../x', '..', '.x', 'a/b', '', 'a\n', 'あ', '-x', 'x' * 101):
            with self.subTest(case=case), self.assertRaisesRegex(M.InputError, 'case_id'):
                T.check_line({**good, 'case_id': case}, 'x')
        d = good['decisions']
        for bad in ({'extra': 1}, {'hist': [0, 0, 0]}, {'hist': [0, 0, 1, 0]}, {'mine': good['mine'][:2]}, {'board': [A]}, {'hand': good['hand'][::-1]}, {'seed': 6},
                    {'make': {**good['make'], 'num_envs': 2}}, {'make': {**good['make'], 'deck2': 'SkyStriker'}, 'opponent': 'SkyStriker'}, {'opponent_steps': [1]},
                    {'decisions': [{**d[0], 'pick': {**d[0]['pick'], 'spec': None}}, *d[1:]]}, {'decisions': [{**d[0], 'options': 0}, *d[1:]]}, {'fixture': good['fixture'][1:]},
                    {'fixture': [[A, 0, 1, 2, 0, 8], *good['fixture'][1:]]}, {'board_sim': {'route_sha256': '../x'}}):
            with self.subTest(bad=list(bad)), self.assertRaises(M.InputError):
                T.check_line({**good, **bad}, 'x')

    def test_existing_output_is_never_replaced(self):
        for folder in (True, False):
            for make in (Path.mkdir, Path.touch, lambda p: p.symlink_to('nowhere')):
                with self.subTest(folder=folder), tempfile.TemporaryDirectory() as d:
                    out = Path(d, 'out')
                    with self.assertRaisesRegex(M.InputError, '途中で作られ'), T.staged(out, folder) as tmp:
                        (tmp / 'x' if folder else tmp).write_text('x')
                        make(out)  # 存在を確かめた後に、ほかのプロセスが作った
                    self.assertEqual([p.name for p in Path(d).iterdir()], ['out'])
                    self.assertFalse(out.is_dir() and list(out.iterdir()) or out.is_file() and out.read_text())
                    with self.assertRaisesRegex(M.InputError, '既にある'):
                        T.output_path(out)

    def test_rename_noreplace_with_folders_and_fallback(self):
        def unsupported(*_):
            ctypes.set_errno(errno.EINVAL)
            return -1
        for libc in (None, mock.Mock(renameat2=unsupported), mock.Mock(spec=[])):  # 本物、ファイルシステムが未対応、libc に無い
            with self.subTest(libc=libc), tempfile.TemporaryDirectory() as d, mock.patch.object(T.ctypes, 'CDLL', return_value=libc) if libc else contextlib.nullcontext():
                fds = []
                for name in ('a', 'b'):
                    Path(d, name).mkdir()
                    fds.append(os.open(Path(d, name), os.O_RDONLY))
                    self.addCleanup(os.close, fds[-1])
                Path(d, 'a/x').write_text('new')
                T.rename_noreplace('x', 'y', src_dir_fd=fds[0], dst_dir_fd=fds[1])
                self.assertEqual((os.listdir(fds[0]), Path(d, 'b/y').read_text()), ([], 'new'))
                Path(d, 'a/x').write_text('newer')
                with self.assertRaises(FileExistsError):
                    T.rename_noreplace('x', 'y', src_dir_fd=fds[0], dst_dir_fd=fds[1])
                self.assertEqual((Path(d, 'a/x').read_text(), Path(d, 'b/y').read_text()), ('newer', 'new'))

    def test_half_written_line_is_not_left(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(OSError), T.staged(Path(d, 'line.json'), folder=False) as tmp:
                tmp.write_text('{"schema"')
                raise OSError('disk full')
            self.assertEqual(os.listdir(d), [])
            with T.staged(Path(d, 'line.json'), folder=False) as tmp:
                tmp.write_text('{}')
                self.assertFalse(Path(d, 'line.json').exists())
            self.assertEqual(os.listdir(d), ['line.json'])

    def test_training_engine_gets_an_immutable_uri(self):
        calls = []
        module = mock.Mock(init_module=lambda *a: calls.append(a))
        with mock.patch.dict(os.environ, {'ARTMAGE_PRIVATE_RUNTIME': '/r'}), mock.patch.object(sys, 'path', list(sys.path)), \
                mock.patch.object(T.importlib, 'import_module', lambda name: module):
            T.open_cdb_immutable()
            module.init_module('/r/a b/cards.cdb', 'codes', {})
        self.assertEqual(calls, [('file:///r/a%20b/cards.cdb?immutable=1', 'codes', {})])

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
        with self.assertRaisesRegex(M.InputError, '設定の誤り'):
            self.verify(2)

    def test_lines_must_match_the_decks(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('Mine', 'Other'):
                Path(d, f'{name}.ydk').write_text(ydk())
            line, swapped = self.line(), self.line()
            next(r for r in swapped['fixture'] if r[3] == M.EXTRA)[0] = B
            paths = [Path(d, f'{i}.json') for i in range(2)]
            paths[0].write_text(json.dumps(line))
            self.assertEqual(len(T.load_lines(paths[:1], Path(d), CARDS)), 1)
            for text, other in (('重複', line), ('play のときと違います', {**swapped, 'case_id': 'b'}), ('play の出力', {'schema': 'x'})):
                paths[1].write_text(json.dumps(other))
                with self.subTest(text), self.assertRaisesRegex(M.InputError, text):
                    T.load_lines(paths, Path(d), CARDS)


class Main(unittest.TestCase):
    def run_main(self, *argv, data=None):
        with tempfile.TemporaryDirectory() as d:
            for name in ('Mine', 'SkyStriker', *T.OPPONENTS):
                Path(d, f'{name}.ydk').write_text(ydk())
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
                                 (('check', '{route}', '--deck', 'Mine', '--case-id', '../x'), None, 'case-id'),
                                 (('check', '{route}', '--deck', 'Mine', '--fill', '²'), None, '²'), (('check', '{route}', '--deck', 'Mine', '--opponent', 'SkyStriker'), None, 'SkyStriker'),
                                 (('check', '{route}', '--deck', 'Mine', '--opponent', '{d}/SkyStriker.ydk'), None, 'SkyStriker')):
            with self.subTest(text):
                code, out, err = self.run_main(*argv, data=data)
                self.assertIn(text, err)
                self.assertEqual((code, out), (2, ''))

    def test_default_opponents_are_the_arena_without_skystriker(self):
        arena = re.findall(r'^        "id": "(\w+)"', (REPO / 'duel_arena/catalog.py').read_text(encoding='utf-8'), re.M)
        self.assertEqual(set(T.OPPONENTS), {*arena, 'SacredBeasts'} - {'SkyStriker'})
        self.assertIn('SkyStriker', arena)
        rows = [json.loads(self.run_main('check', '{route}', '--deck', 'Mine', '--json', '--seed', str(s))[1]) for s in range(1, len(T.OPPONENTS) + 2)]
        self.assertEqual([r['opponent'] for r in rows], [*T.OPPONENTS, T.OPPONENTS[0]])
        self.assertEqual(rows[0]['default_opponents'], list(T.OPPONENTS))

    def export(self, line, **kw):
        """エンジンは起動しない（起動しようとすれば失敗する）。"""
        with tempfile.TemporaryDirectory() as d:
            for name in ('Mine', 'Other'):
                Path(d, f'{name}.ydk').write_text(ydk())
            Path(d, 'line.json').write_text(line if isinstance(line, str) else json.dumps(line))
            err, gate = io.StringIO(), mock.Mock(MOUNTED_DECKS=Path(d))
            real = T.verify_module
            with (mock.patch.object(T, 'verify_dir', lambda: VERIFY), mock.patch.object(T, 'Cards', lambda _: CARDS), mock.patch.object(T, 'export', kw.get('run', self.fail)),
                  mock.patch.object(T, 'verify_module', lambda n, root: gate if n == 'gate' else real(n, root)), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err),
                  mock.patch.object(T, 'load_rules', kw.get('rules', lambda *_: RULES))):
                code = T.main(['export', str(Path(d, 'line.json')), '--out', str(Path(d, 'demos'))])
            self.assertEqual(sorted(os.listdir(d)), ['Mine.ydk', 'Other.ydk', 'line.json'])
        return code, err.getvalue()

    def test_export_refuses_bad_input_with_two(self):
        good = Export().line()
        for text, line in (('case_id', {**good, 'case_id': '/tmp/evil'}), ('make', {k: v for k, v in good.items() if k != 'make'}), ('JSON', '{'), ('JSON', '1' * 5000), ('play の出力', '[]')):
            with self.subTest(text):
                code, err = self.export(line)
                self.assertEqual(code, 2)
                self.assertIn(text, err)

    def test_export_without_a_policy_is_two(self):
        def no_policy(*_):
            raise M.InputError('設定がない')

        def late(*_):  # verify が終了コード 2 を返した
            return T.verified(Path('/nonexistent'), 'Mine', mock.Mock(main=lambda *_a, **_k: 2))
        self.assertEqual(self.export(Export().line(), rules=no_policy)[0], 2)
        self.assertEqual(self.export(Export().line(), run=late)[0], 2)
        self.assertEqual(self.export(Export().line(), run=lambda *_: {'counts': {}})[0], 0)

    def test_rejection_is_one(self):
        data = H.route([idle('set_monster', card(GHOST, 'hand'))], [END], hand=(GHOST,))
        data['deck']['main'].append({'code': GHOST})
        code, out, _ = self.run_main('check', '{route}', '--deck', 'Mine', data=data)
        self.assertEqual(code, 1)
        self.assertIn('手札誘発', out)


class ReReviewRegressions(unittest.TestCase):
    def test_turn_player_and_race_attribute_must_match_on_export(self):
        # turn_player / race / attribute だけが変わった選択も record_line が拒否する
        base_line = Export().line()
        s0 = {**H.ask('select_idlecmd', H.END_PHASE), 'turn_player': 0}
        t2 = {**H.TURN_2, 'turn_player': 1}
        for label, mutate in (
            ('turn_player', lambda s: {**s, 'turn_player': 1}),
            ('race', lambda s: {**s, 'actions': [{**s['actions'][0], 'race': 1}]}),
            ('attribute', lambda s: {**s, 'actions': [{**s['actions'][0], 'attribute': 2}]}),
        ):
            with self.subTest(label):
                with self.assertRaises(T.Rejected):
                    T.record_line(base_line, H.FakeSession(mutate(s0), t2), list)

    def test_bad_auto_sets_left_in_hand_and_bool_in_mine_are_input_errors(self):
        good = Export().line()
        for label, change in (
            ('auto_sets null', lambda x: x.update(auto_sets=[None])),
            ('left_in_hand bad', lambda x: x.update(left_in_hand={'cards': 'bad'})),
            ('mine bool', lambda x: x['mine'][0].__setitem__(0, False)),
        ):
            with self.subTest(label):
                bad = json.loads(json.dumps(good))
                change(bad)
                with self.assertRaises(M.InputError):
                    T.check_line(bad, 'x')

    def test_selected_hand_copy_plus_deck_copy_reserves_all_three(self):
        # 手札に A が 2 枚あり、1 枚を選んだ状態で山札から A を 1 枚選ぶ手順では 3 枚すべて取り置く
        h0, h1, dk = card(A, 'hand', 0), card(A, 'hand', 1), card(A, 'deck', 0)
        r1 = H.select([h0], [h0, h1], prompt='select_unselect')
        r2 = H.select([dk], [dk], prompt='select_unselect', selected=[h0])
        data = H.route([r1, r2], [END], hand=(A, A))
        data['deck']['main'] = [{'code': c} for c in (A, A, A, B)]
        need = T.required_cards(data, CARDS)
        self.assertEqual(need[A], 3)

    def test_output_path_does_not_follow_leaf_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            real_out = Path(d) / 'target'
            out = Path(d) / 'out'
            resolved = T.output_path(out)
            self.assertEqual(resolved, Path(d).resolve() / 'out')
            # 存在確認の直後にシンボリックリンクが作られた場合でも、output_path はリンクを辿らずそのまま拒否する
            out.symlink_to(real_out)
            with self.assertRaises(M.InputError):
                T.output_path(out)


if __name__ == '__main__':
    unittest.main()
