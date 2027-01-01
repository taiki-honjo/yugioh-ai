"""Tests for scripts/board_sim_compare_routes.py（手順の被弾窓と構造の比較）。

標準ライブラリだけで動く。対戦エンジンは、問い合わせと移動の記録を書いた偽物（FakeEngine）に置き換える。"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import board_sim_compare_routes as R  # noqa: E402
from tests import test_board_sim_reproduce as H  # noqa: E402

M = R.M
A, B, C, X, TRAP = H.A, H.B, H.C, H.X, H.TRAP
ASH, IMPERM, FUWALOS, GAMMA = (R.TRAPS[k].code for k in ('ash', 'imperm', 'fuwalos', 'gamma'))
HAND_TRAPS = R.load_hand_traps(H.CARDS)
HAND, DECK, MZONE, GRAVE, EXTRA = 2, 1, 4, 16, 64


# --- 偽エンジンの部品 ---

def move(code, source, to):
    """公開の移動の記録だけで、召喚・サーチの成功イベントにならないもの。"""
    return (1, code, source << 8, to << 8 | 1 << 24, 0x40, 0, 0, 255)


def success(kind, *rows):
    """エンジンの成功イベント 1 件。rows は (番号, 元の場所[, プレイヤー[, モンスターか]])。"""
    return {'kind': kind, 'cards': [{'player': (*r[2:3], 0)[0], 'from': r[1], 'code': r[0], 'monster': (*r[3:], True)[0]} for r in rows]}


def draw(*codes, player=0):
    return success('hand', *((c, DECK, player) for c in codes))


def special(code=C, source=HAND):
    return success('special', (code, source))


NORMAL = success('summon', (A, HAND))
SEARCH = success('hand', (B, DECK))


def own(prompt, *events):
    return {'prompt': prompt, 'events': events}


def opp(*keys, events=(), chain=(), phase=4, message='select_chain', effects=(10010,), extra=(), cards=()):
    """相手への問い合わせ。keys のうち、相手の手札にある誘発だけが発動できる。どれも無ければ、問い合わせ自体が無い。"""
    return {'keys': keys, 'events': events, 'chain': chain, 'phase': phase, 'message': message, 'effects': effects, 'extra': extra, 'cards': cards}


class FakeEngine:
    def __init__(self, fixture, script, lua=0):
        self.rows, self.lua, self.log, self.chosen = fixture, lua, [], []
        self.hand = [r[0] for r in fixture if (r[1], r[3]) == (1, HAND)]
        self.script, pending = [], []
        for item in script:
            pending += item['events']
            if 'prompt' in item or item['extra'] or {R.TRAPS[k].code for k in item['keys']} & set(self.hand):
                self.script.append({**item, 'events': pending})
                pending = []
        self.log += self.script[0]['events']

    def snapshot(self):
        item = self.script[len(self.chosen)]
        if 'prompt' in item:
            s = {'public_chain': [], **item['prompt']}
        else:
            options = [H.opt('Activate', f'h{i + 1}', c, e) for i, c in enumerate(self.hand) if c in {R.TRAPS[k].code for k in item['keys']} for e in item['effects']]
            s = {**H.ask(item['message'], *options, *item['extra'], H.CANCEL, cards=item['cards'], to_play=1, chain=len(item['chain'])), 'phase': item['phase'],
                 'public_chain': [{'code': c, 'player': 0, 'description': c << 4, 'targets': []} for c in item['chain']]}
        theirs = [dict(code=r[0], controller=1, location=r[3], sequence=r[4], position=8, overlay=[]) for r in self.rows if r[1] == 1 and r[3] != DECK]
        return {**s, 'cards': [*s['cards'], *theirs], 'deck_codes': [[r[0] for r in self.rows if (r[1], r[3]) == (p, DECK)] for p in (0, 1)]}

    def step(self, index):
        self.chosen.append(index)
        self.log += self.script[len(self.chosen)]['events']
        return False

    def events(self, start):
        return [e for e in self.log if isinstance(e, tuple)][start:]

    def successes(self, start):
        return [e for e in self.log if isinstance(e, dict)][start:]

    def lua_errors(self):
        return self.lua


def data(**kw):
    """手順 1: A を召喚、手順 2: A の効果、手順 3: ターン終了。"""
    return M.load_route(json.dumps(H.route(
        [H.idle('summon', H.card(A, 'hand'))], [H.idle('activate', H.card(A, 'mzone', 0, description=A << 4))], [H.END], **kw)))


FIELD = [(A, 'mzone', 0, 1)]
SUMMON = H.ask('select_idlecmd', H.opt('Summon', 'h1', A), H.END_PHASE)
ACTIVATE = H.ask('select_idlecmd', H.opt('Activate', 'm1', A, 10010), H.END_PHASE, cards=FIELD)
FINISH = H.ask('select_idlecmd', H.opt('Repo', 'm1', A), H.END_PHASE, cards=FIELD)


def turn_2(*cards):
    return {**H.TURN_2, 'cards': H.ask('x', cards=cards or FIELD)['cards']}


def script(after_summon=(), after_effect=(), at_end=(), before=(), end=None):
    return [*before, own(SUMMON), *after_summon, own(ACTIVATE), *after_effect, own(FINISH), *at_end, own(end or turn_2())]


def measure(rows, traps=('ash',), d=None, lua=0):
    return R.measure(d or data(), list(traps), HAND_TRAPS, H.CARDS, lambda fixture, batch: R.replay(d or data(), FakeEngine(fixture, rows, lua), H.CARDS, fixture, batch))


def counts(report, key):
    return [(s['step'], s['windows']) for s in report['traps'][key]['steps']]


class Traps(unittest.TestCase):
    def test_presets(self):
        self.assertEqual([R.TRAPS[k].code for k in R.parse_traps('default')],
                         [14558127, 59438930, 97268402, 10045474, 23434538, 42141493, 94145021, 27204311, 70088809])
        self.assertEqual([R.TRAPS[k].code for k in R.parse_traps('all')][9:], [40366667, 97045737, 52038441, 38814750, 73642296, 33854624])
        self.assertEqual((len(R.parse_traps('default')), len(R.parse_traps('all'))), (9, 15))

    def test_names_are_merged_in_list_order(self):
        self.assertEqual(R.parse_traps('gamma, ash,gamma'), ['ash', 'gamma'])
        self.assertEqual(R.parse_traps('purge,default,impulse'), [*R.DEFAULT, 'impulse', 'purge'])

    def test_bad_names(self):
        for text in ('', 'ashh', 'default,', 'ash,,ogre', 'ALL', '14558127'):
            with self.subTest(text), self.assertRaises(argparse.ArgumentTypeError):
                R.parse_traps(text)

    def test_batches_fit_the_hand(self):
        got = R.batches(R.parse_traps('all'))
        self.assertEqual([len(b) for b in got], [5, 5, 5])
        self.assertEqual(sum(got, []), list(R.TRAPS))

    def test_sort(self):
        self.assertEqual(R.parse_sort('draws,droll'), ['draws', 'droll', 'nibiru', 'single', 'remaining'])
        for text in ('', 'x', 'droll,droll'):
            with self.subTest(text), self.assertRaises(argparse.ArgumentTypeError):
                R.parse_sort(text)

    def test_names_match_the_common_policy(self):
        names = {r['code']: r['name'] for r in json.loads(R.COMMON.read_text(encoding='utf-8'))['hand_traps']}
        for t in R.TRAPS.values():
            self.assertEqual(t.name, names.get(t.code, t.name))
        self.assertEqual(set(HAND_TRAPS), {*names, IMPERM})


class Opponent(unittest.TestCase):
    def test_sizes_and_fillers(self):
        for batch in ([], ['ash'], *R.batches(list(R.TRAPS))):
            cards = R.opponent_cards(batch)
            self.assertEqual((len(cards[HAND]), len(cards[HAND]) + len(cards[DECK])), (5, M.OPPONENT_DECK))
            self.assertEqual(cards[HAND][:len(batch)], [R.TRAPS[k].code for k in batch])
        with self.assertRaises(M.InputError):
            R.opponent_cards(list(R.DEFAULT))

    def test_harmonia_gets_five_synchros(self):
        cards = R.opponent_cards(['harmonia'])
        self.assertEqual((len(set(cards[EXTRA])), R.DRIVER in cards[DECK]), (5, False))

    def test_gamma_gets_the_driver(self):
        cards = R.opponent_cards(['gamma'])
        self.assertEqual((cards[DECK].count(49036338), cards[EXTRA]), (1, []))

    def test_own_side_is_the_same_as_reproduce(self):
        d = data()
        base, ours = M.build_fixture(d), R.build_fixture(d, R.opponent_cards([]))
        self.assertEqual([r for r in base if r[1] == 0], [r for r in ours if r[1] == 0])
        opp_base, opp_ours = ([r for r in rows if r[1] == 1] for rows in (base, ours))
        self.assertEqual(len(opp_ours), len(opp_base))
        self.assertEqual(sum(r[0] == R.HOOK_CARD and r[3] == DECK for r in opp_ours), 1)

    def test_start_is_checked(self):
        fixture = R.build_fixture(data(), R.opponent_cards(['harmonia', 'gamma']))
        good = FakeEngine(fixture, script()).snapshot()
        R.check_start(good, fixture)
        for place, player in ((HAND, 1), (DECK, 1), (EXTRA, 1), (HAND, 0), (DECK, 0)):
            bad = [list(r) for r in fixture]
            next(r for r in bad if (r[1], r[3]) == (player, place))[0] = 99
            with self.subTest(place=place, player=player), self.assertRaisesRegex(RuntimeError, '想定と違います'):
                R.check_start(good, bad)


class Windows(unittest.TestCase):
    def test_steps_chain_and_previous_move(self):
        report = measure(script(before=[opp('maxx_c', phase=1)], after_summon=[opp('maxx_c', events=[NORMAL])],
                                after_effect=[opp('ash', 'maxx_c', chain=[A], cards=FIELD)], at_end=[opp('maxx_c', phase=0x200)]), ('ash', 'maxx_c'))
        self.assertEqual(report['status'], 'measured')
        self.assertEqual((counts(report, 'ash'), counts(report, 'maxx_c')), ([(2, 1)], [(0, 1), (1, 1), (2, 1), (3, 1)]))
        detail = report['traps']['ash']['details'][0]
        self.assertEqual((detail['title'], detail['phase'], detail['effects'], detail['monsters']), ('操作2', 'メイン1', [10010], ['エー']))
        self.assertEqual(detail['chain'], [{'code': A, 'name': 'エー', 'player': 0}])
        self.assertIn('Activate エー', detail['previous'])
        self.assertIsNone(report['traps']['maxx_c']['details'][0]['previous'])
        json.dumps(report)

    def test_each_chain_link_is_a_window_but_a_repeated_question_is_not(self):
        report = measure(script(after_effect=[opp('ash', chain=[A]), opp('ash', chain=[A]), opp('ash', chain=[A, B]), opp('ash', events=[SEARCH])]))
        self.assertEqual(counts(report, 'ash'), [(2, 3)])
        self.assertEqual([d['prompts'] for d in report['traps']['ash']['details']], [2, 1, 1])

    def test_two_effects_of_one_card_are_one_window(self):
        report = measure(script(after_effect=[opp('bystial', chain=[A], effects=(10010, 10011))]), ('bystial',))
        self.assertEqual((counts(report, 'bystial'), report['traps']['bystial']['details'][0]['effects']), ([(2, 1)], [10010, 10011]))

    def test_trigger_question_counts_too(self):
        report = measure(script(after_summon=[opp('mourner', message='select_effectyn')]), ('mourner',))
        self.assertEqual(counts(report, 'mourner'), [(1, 1)])

    def test_only_activations_from_the_opponents_hand_count(self):
        others = [H.opt('Activate', 'g1', ASH, 10010), H.opt('Activate', 'oh1', ASH, 10010), H.opt('Set', 'h1', ASH), H.opt('Activate', '', ASH, 221)]
        report = measure(script(after_effect=[opp(chain=[A], extra=others)]))
        self.assertEqual((report['traps']['ash']['windows'], report['traps']['ash']['first_step']), (0, None))

    def test_batches_are_replayed_separately(self):
        runs = []

        def run(fixture, batch):
            runs.append((batch, [r[0] for r in fixture if (r[1], r[3]) == (1, HAND)]))
            return R.replay(data(), FakeEngine(fixture, script(after_effect=[opp(*R.TRAPS, chain=[A])])), H.CARDS, fixture, batch)
        report = R.measure(data(), R.parse_traps('all'), HAND_TRAPS, H.CARDS, run)
        self.assertEqual([len(b) for b, _ in runs], [0, 5, 5, 5])
        self.assertEqual(runs[0][1], [M.OPPONENT_CARD] * 5)
        self.assertEqual([counts(report, k) for k in R.TRAPS], [[(2, 1)]] * 15)

    def test_opponent_always_passes(self):
        fixture = R.build_fixture(data(), R.opponent_cards(['ash']))
        result = R.replay(data(), FakeEngine(fixture, script(after_effect=[opp('ash', chain=[A])])), H.CARDS, fixture, ['ash'])
        self.assertEqual([d['sig'][0] for d in result['decisions'] if d['to_play'] == 1], ['Cancel'])


class Structure(unittest.TestCase):
    def metrics(self, rows, traps=('ash',), **kw):
        report = measure(rows, traps, **kw)
        self.assertEqual(report['status'], 'measured', report.get('reason'))
        return report['metrics']

    def test_summons(self):
        """手札・墓地・デッキ・EX・トークンの特殊召喚と、相手の召喚、モンスターでないカード、成功イベントにならない移動。"""
        events = [special(C), special(C, GRAVE), special(C, DECK), special(X, EXTRA), special(C, 0), success('special', (C, DECK, 1)), success('summon', (C, HAND, 1)),
                  success('special', (TRAP, DECK, 0, False)), move(C, HAND, MZONE), move(C, DECK, GRAVE)]
        m = self.metrics(script(after_summon=[opp('ash', events=[NORMAL])], after_effect=[opp('ash', events=events)]))
        self.assertEqual((m['summons'], m['special_summons'], m['total_summons'], m['special_summon_times'], m['deck_extra_ss']), (1, 6, 7, 6, 2))

    def test_one_event_draws_once(self):
        """1 つのイベントなら何体でも 1 回。続けて起きても、別のイベントなら別の回。"""
        for events, want in (([success('special', (C, DECK), (B, DECK))], (1, 1, 2)), ([special(C, DECK), special(B, DECK)], (2, 2, 2)),
                             ([success('special', (C, HAND), (B, EXTRA))], (1, 1, 1)), ([special(C, HAND), special(B, DECK)], (2, 1, 1))):
            with self.subTest(events):
                m = self.metrics(script(after_effect=[opp('ash', events=events)]))
                self.assertEqual((m['special_summons'], m['special_summon_times'], m['deck_extra_ss'], m['deck_extra_ss_cards']), (2, *want))

    def test_droll_counts_searches_after_the_first_window(self):
        rows = script(after_summon=[opp('ash', events=[NORMAL, SEARCH]), opp('droll')],
                      after_effect=[opp('droll', events=[draw(C, C)]), opp('droll', events=[draw(C)])],
                      at_end=[opp('ash', events=[draw(C, player=1), success('hand', (C, GRAVE)), move(C, DECK, GRAVE)])])
        m = self.metrics(rows, ('ash', 'droll'))
        self.assertEqual((m['searches'], m['droll']), (3, {'first_step': 1, 'searches_after': 2, 'cards_after': 3}))

    def test_two_searches_in_one_resolution_are_two(self):
        """成金ゴブリン（ドロー）→ 融合募兵（1 つの効果の中で、別々に 2 枚を加える）。"""
        m = self.metrics(script(after_summon=[opp('droll', events=[draw(C)])], after_effect=[opp('droll', events=[draw(B), draw(B)])]), ('droll',))
        self.assertEqual((m['searches'], m['droll']), (3, {'first_step': 1, 'searches_after': 2, 'cards_after': 2}))

    def test_droll_without_later_searches_or_windows(self):
        self.assertEqual(self.metrics(script(after_effect=[opp('droll', events=[SEARCH])]), ('droll',))['droll'], {'first_step': 2, 'searches_after': 0, 'cards_after': 0})
        self.assertEqual(self.metrics(script(), ('droll',))['droll'], {'first_step': None, 'searches_after': 0, 'cards_after': 0})
        self.assertIsNone(self.metrics(script())['droll'])

    def test_nibiru_from_the_fifth_summon(self):
        rows = script(after_summon=[opp('ash', events=[NORMAL])], after_effect=[opp('ash', events=[special() for _ in range(3)]), opp('nibiru', events=[special()])],
                      at_end=[opp('nibiru', phase=4)])
        m = self.metrics(rows, ('ash', 'nibiru'))
        self.assertEqual((m['fifth_summon_step'], m['nibiru']), (2, {'first_step': 2, 'windows': 2}))
        m = self.metrics(script(after_effect=[opp('ash', events=[special() for _ in range(4)])]), ('ash', 'nibiru'))
        self.assertEqual((m['fifth_summon_step'], m['nibiru']), (None, {'first_step': None, 'windows': 0}))

    def test_gemini_second_summon_is_the_fifth(self):
        """3 体の特殊召喚 → 通常召喚 → もう一度召喚。2 回目の召喚はカードが動かないが、ニビルの 5 体目になる。"""
        rows = script(after_summon=[opp('ash', events=[special(), special(), special(), NORMAL])], after_effect=[opp('nibiru', events=[success('summon', (A, HAND))])])
        m = self.metrics(rows, ('ash', 'nibiru'))
        self.assertEqual((m['summons'], m['total_summons'], m['fifth_summon_step'], m['nibiru']['first_step']), (2, 5, 2, 2))

    def test_cards_summoned_together_all_count_for_nibiru(self):
        m = self.metrics(script(after_effect=[opp('nibiru', events=[success('special', *[(C, HAND)] * 5)])]), ('nibiru',))
        self.assertEqual((m['fifth_summon_step'], m['special_summon_times']), (2, 1))

    def left(self, codes, field=FIELD, known=None, deck=(), grave=()):
        cards = [*field, *((c, 'hand', i) for i, c in enumerate(codes)), *((c, 'grave', i) for i, c in enumerate(grave))]
        end = {**turn_2(*cards), 'deck_codes': [[*deck, 0], []]}
        final = H.side(field=[(A, 0, 1)] if field else [], hand=codes if known is None else known)
        fixture = R.build_fixture(data(), R.opponent_cards([]))
        d = data(final=final)
        engine = FakeEngine(fixture, script(end=end))
        real = engine.snapshot
        engine.snapshot = lambda: {**real(), 'deck_codes': end['deck_codes']} if len(engine.chosen) == len(engine.script) - 1 else real()  # 最後だけ、残りのデッキを差し替える
        return R.structure(R.replay(d, engine, H.CARDS, fixture, []), HAND_TRAPS, H.CARDS)['remaining_hand_traps']

    def test_remaining_hand_traps(self):
        got = self.left([ASH, FUWALOS, IMPERM, B])
        self.assertEqual((got['count'], got['usable'], got['drawn']), (3, 1, 0))
        self.assertEqual([(c['code'], c['usable']) for c in got['cards']], [(ASH, True), (FUWALOS, False), (IMPERM, False)])
        self.assertEqual(self.left([FUWALOS, IMPERM], field=())['usable'], 2)
        self.assertEqual(self.left([B, C]), {'count': 0, 'usable': 0, 'drawn': 0, 'cards': []})

    def test_gamma_needs_the_driver(self):
        self.assertRegex(self.left([GAMMA], field=())['cards'][0]['blocked'], 'ドライバー')
        for where in ({'deck': [R.DRIVER]}, {'grave': [R.DRIVER]}, {'codes': [GAMMA, R.DRIVER]}):
            with self.subTest(where):
                self.assertEqual(self.left(**{'codes': [GAMMA], 'field': (), **where})['usable'], 1)

    def test_gamma_and_monsters_on_the_field(self):
        lam = (R.LAMBDA, 'mzone', 5, 1)
        for field, want in ((FIELD, 0), ([lam], 1), ([*FIELD, lam], 1), ([(R.LAMBDA, 'mzone', 0, 8)], 0), ([(TRAP, 'szone', 0, 1)], 1),
                            ([lam, *((C, 'mzone', i, 1) for i in range(3))], 1), ([lam, *((C, 'mzone', i, 1) for i in range(4))], 0)):
            with self.subTest(field):
                self.assertEqual(self.left([GAMMA], field=field, deck=[R.DRIVER])['usable'], want)
        self.assertEqual(self.left([GAMMA], field=[lam])['usable'], 0)
        rows = {'cards': [{'controller': 0, 'location': MZONE, 'sequence': 5, 'code': R.LAMBDA, 'position': 1, 'disabled': True}], 'deck_codes': [[R.DRIVER], []]}
        self.assertIsNotNone(R.gamma_blocked(rows, H.CARDS))

    def test_cards_drawn_on_the_way_are_not_a_sure_rest(self):
        got = self.left([ASH, ASH], known=[ASH, 0])
        self.assertEqual((got['count'], got['usable'], got['drawn'], [c['drawn'] for c in got['cards']]), (2, 1, 1, [False, True]))


class Failures(unittest.TestCase):
    def test_unusable_replays(self):
        self.assertIn('カードスクリプト', measure(script(), lua=2)['reason'])
        self.assertIn('目標盤面', measure(script(), d=data(goal=[(C, 0)]))['reason'])
        broken = script()
        broken[1] = own(FINISH)
        self.assertRegex(measure(broken)['reason'], '誘発なしの再生: .*期待した操作')

    def test_own_side_must_not_change(self):
        for changed in (script(after_effect=[opp('ash', events=[SEARCH])]), script(end=turn_2((A, 'mzone', 1, 1)))):
            def run(fixture, batch, changed=changed):
                return R.replay(data(), FakeEngine(fixture, changed if batch else script()), H.CARDS, fixture, batch)
            got = R.measure(data(), ['ash'], HAND_TRAPS, H.CARDS, run)
            self.assertEqual(got['status'], 'failed')
            self.assertRegex(got['reason'], '灰流うらら を持たせた再生: .*変わった')

    def replays(self, changed, d=None):
        """誘発なしの再生だけ、ふつうの台本にする。"""
        def run(fixture, batch):
            return R.replay(d or data(), FakeEngine(fixture, changed if batch else script()), H.CARDS, fixture, batch)
        return R.measure(d or data(), ['harmonia'], HAND_TRAPS, H.CARDS, run)

    def test_shifted_option_numbers_are_the_same_play(self):
        """相手の EX にモンスターがいると、自分の選択肢が増えて「ターン終了」の番号がずれる。"""
        rows = script()
        rows[2] = own(H.ask('select_idlecmd', H.opt('Activate', 'm1', A, 10011), H.opt('Repo', 'm1', A), H.END_PHASE, cards=FIELD))
        self.assertEqual(self.replays(rows)['status'], 'measured')

    def test_forced_moves_may_be_asked_in_one_replay_only(self):
        """選べる行動が「ターン終了」だけなら、エンジンは尋ねずに終える。"""
        rows = script()
        del rows[2]
        self.assertEqual(self.replays(rows)['status'], 'measured')

    def test_a_different_place_is_a_different_play(self):
        def op(**kw):
            return [3, ['select_idlecmd', [], [A, 0, 'mzone', 0, None], *kw.values()]]
        self.assertTrue(R.same_operations([op(x=1), op(x=2)], [op(x=2), op(x=1)]))
        self.assertTrue(R.same_operations([op(x=1)], [op(x=1), [4, 'x']]))
        self.assertFalse(R.same_operations([op(x=1)], [op(x=2)]))

    def test_what_an_operation_records(self):
        fixture = R.build_fixture(data(), R.opponent_cards([]))
        tracker = R.Tracker(data(), FakeEngine(fixture, script()), H.CARDS)
        rows = []
        for index, spec, cards in ((0, 'h1', [(A, 'hand', 0), (A, 'hand', 1)]), (5, 'h2', [(A, 'hand', 0), (A, 'hand', 1)]), (0, 'm1', FIELD), (0, 'm2', [(A, 'mzone', 1, 1)])):
            s = H.ask('select_card', H.opt('None', spec, A), cards=cards)
            tracker.record_operation(s, {**s['actions'][0], 'index': index}, {'index': 0})
            rows.append(tracker.operations[-1])
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(len({json.dumps(r) for r in rows}), 3)
        tracker.record_operation(H.ask('select_chain', H.CANCEL), H.CANCEL, None)
        self.assertEqual(len(tracker.operations), 4)


class EngineLog(unittest.TestCase):
    """エンジンの標準出力から成功イベントを読む部分（エンジンは使わない）。"""

    def test_lines(self):
        events, others = R.parse_successes(f'{R.MARK} ready\nほかの表示\n{R.MARK} special 0:64:{X}:1 1:0:{C}:0\n{R.MARK} hand 0:1:{B}:1\n')
        self.assertEqual([e['kind'] for e in events], ['ready', 'special', 'hand'])
        self.assertEqual(events[1], success('special', (X, EXTRA, 0, True), (C, 0, 1, False)))
        self.assertEqual(others, ['ほかの表示'])

    def test_scripts_are_linked_and_the_recorder_is_added(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / 'source'
            source.mkdir()
            (source / 'utility.lua').write_text('-- 元の中身\n')
            (source / 'c1.lua').write_text('-- カード\n')
            R.make_scripts(source, Path(work) / 'script')
            made = Path(work) / 'script'
            self.assertEqual((made / 'c1.lua').resolve(), (source / 'c1.lua').resolve())
            self.assertEqual((made / 'utility.lua').read_text(), '-- 元の中身\n' + R.RECORDER)
            self.assertFalse((made / 'utility.lua').is_symlink())
            self.assertEqual((source / 'utility.lua').read_text(), '-- 元の中身\n')
        for event in ('EVENT_SUMMON_SUCCESS', 'EVENT_SPSUMMON_SUCCESS', 'EVENT_TO_HAND'):
            self.assertIn(event, R.RECORDER)

    def test_partial_lines_wait_for_the_rest(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'log'
            session = R.Session.__new__(R.Session)
            session.heard, session.rest = [], b''
            line = f'{R.MARK} hand 0:1:{B}:1\n'.encode()
            with open(path, 'ab', buffering=0) as out, open(path, 'rb') as session.log:
                out.write(line + line[:12])
                self.assertEqual(len(session.successes(0)), 1)
                out.write(line[12:])
                self.assertEqual((len(session.successes(1)), len(session.successes(0))), (1, 2))


def measured(label, nibiru=0, after=0, single=0, times=0, deck=0, usable=0):
    trap = {'windows': 0, 'step_count': 0, 'first_step': None, 'steps': [], 'details': []}
    left = {'count': usable, 'usable': usable, 'drawn': 0, 'cards': []}
    return {'label': label, 'status': 'measured', 'traps': {'ash': {**trap, 'windows': single}, 'nibiru': {**trap, 'windows': nibiru}},
            'metrics': {'droll': {'searches_after': after}, 'special_summon_times': times, 'deck_extra_ss': deck, 'remaining_hand_traps': left}}


class Ranking(unittest.TestCase):
    def order(self, *routes, keys='nibiru'):
        return [(r['label'], r['rank']) for r in R.rank(list(routes), R.parse_sort(keys))]

    def test_each_key_in_order(self):
        rows = [measured('nib', nibiru=1), measured('droll', after=1), measured('single', single=1), measured('draws', times=1), measured('deck', times=1, deck=1),
                measured('best', usable=1), measured('none')]
        self.assertEqual(self.order(*rows), [('best', 1), ('none', 2), ('draws', 3), ('deck', 4), ('single', 5), ('droll', 6), ('nib', 7)])
        self.assertEqual(self.order(*rows, keys='single,draws')[-1], ('single', 7))

    def test_ties_and_failures(self):
        bad = {'label': 'bad', 'status': 'failed', 'reason': 'x'}
        self.assertEqual(self.order(bad, measured('b'), measured('a'), measured('c', after=1)), [('b', 1), ('a', 1), ('c', 3), ('bad', None)])

    def test_missing_traps_do_not_matter(self):
        row = measured('a')
        row['traps'], row['metrics']['droll'] = {}, None
        self.assertEqual(R.score(row), dict.fromkeys(R.SORT_KEYS, 0))


class Command(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.routes = [self.dir / 'a.json', self.dir / 'b.json']
        for p in self.routes:
            p.write_text(json.dumps(data()), encoding='utf-8')
        self.out, self.plays, self.rows = self.dir / 'out.json', [], script(after_summon=[opp('ogre', events=[NORMAL])], after_effect=[opp('ash', 'impulse', 'droll', chain=[A])])

    def run_main(self, *args):
        def play(d, fixture, traps, seed, cards, root):
            self.plays.append(traps)
            return R.replay(d, FakeEngine(fixture, self.rows), cards, fixture, traps)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(R, 'play', play), mock.patch.object(M, 'runtime_root', lambda: self.dir), mock.patch.object(M, 'check_cards'), \
                mock.patch.object(R.D, 'Cards', lambda cdb: H.CARDS), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = R.main([*map(str, args)])
        return code, stdout.getvalue(), stderr.getvalue()

    def files(self):
        return sorted(p.name for p in self.dir.iterdir())

    def test_table_and_json(self):
        code, text, _ = self.run_main(*self.routes, '--traps', 'default,impulse', '--out', self.out)
        self.assertEqual(code, 0)
        for want in ('既定の誘発', 'オプションの誘発', '波動', '灰流うらら: 手順 2×1[エー]', '手札に残る誘発: なし'):
            self.assertIn(want, text)
        report = json.loads(self.out.read_text(encoding='utf-8'))
        self.assertEqual((report['schema'], report['traps'], report['batches']), (R.SCHEMA, [*R.DEFAULT, 'impulse'], [list(R.DEFAULT)[:5], [*list(R.DEFAULT)[5:], 'impulse']]))
        self.assertEqual([(r['label'], r['rank']) for r in report['routes']], [('a', 1), ('b', 1)])
        for route, path in zip(report['routes'], self.routes):  # どの構築で測ったか
            self.assertEqual(route['deck'], {k: [c['code'] for c in v] for k, v in json.loads(Path(path).read_text(encoding='utf-8'))['deck'].items()})
        self.assertEqual(self.files(), ['a.json', 'b.json', 'out.json'])

    def test_default_traps_have_no_option_table(self):
        code, text, _ = self.run_main(self.routes[0])
        self.assertEqual((code, 'オプションの誘発' in text, self.files()), (0, False, ['a.json', 'b.json']))
        self.assertEqual(sum(self.plays, []), list(R.DEFAULT))

    def test_same_file_names_are_told_apart(self):
        (self.dir / 'sub').mkdir()
        twin = self.dir / 'sub/a.json'
        twin.write_bytes(self.routes[0].read_bytes())
        _, text, _ = self.run_main(self.routes[0], twin)
        self.assertIn(str(twin), text)

    def test_existing_output_is_kept(self):
        self.out.write_text('大事')
        self.assertEqual(self.run_main(self.routes[0], '--out', self.out)[0], 2)
        self.assertEqual((self.out.read_text(), self.plays), ('大事', []))
        link = self.dir / 'link.json'
        link.symlink_to(self.dir / 'nowhere')
        self.assertEqual(self.run_main(self.routes[0], '--out', link)[0], 2)
        self.assertEqual(self.run_main(self.routes[0], '--out', self.dir / 'none/out.json')[0], 2)
        self.assertEqual(self.plays, [])

    def test_symlinks_on_the_way_to_the_output_are_refused(self):
        real = self.dir / 'real'
        (real / 'sub').mkdir(parents=True)
        (self.dir / 'link').symlink_to(real)
        for path in ('link/out.json', 'link/sub/out.json', 'link/../out.json', 'real/../out.json'):
            with self.subTest(path):
                code, _, err = self.run_main(self.routes[0], '--out', self.dir / path)
                self.assertEqual((code, self.plays), (2, []))
                self.assertRegex(err, 'シンボリックリンク|\\.\\.')
        self.assertEqual(sorted(p.name for p in real.rglob('*')), ['sub'])
        with R.S.opened_folder(Path('/')) as root_fd:
            os.fsync(root_fd)  # O_PATH ではなく O_RDONLY で開かれていること（EBADF にならない）

    def test_output_stays_in_the_folder_opened_first(self):
        """再生の途中で親フォルダがリンクに差し替えられても、リンク先には書かない。"""
        folder, moved, other = (self.dir / x for x in ('folder', 'moved', 'other'))
        folder.mkdir()
        other.mkdir()
        real = R.compare

        def compare(*args):
            folder.rename(moved)
            folder.symlink_to(other)
            return real(*args)
        with mock.patch.object(R, 'compare', compare):
            self.assertEqual(self.run_main(self.routes[0], '--out', folder / 'out.json')[0], 0)
        self.assertEqual(([p.name for p in moved.iterdir()], list(other.iterdir())), (['out.json'], []))

    def test_temporary_file_is_exclusive_and_does_not_follow_links(self):
        victim = self.dir / 'victim'
        victim.write_text('大事')
        tmp = self.dir / '.board-sim-fixed.tmp'
        tmp.symlink_to(victim)
        with mock.patch.object(R.S.secrets, 'token_hex', lambda n: 'fixed'):
            self.assertEqual(self.run_main(self.routes[0], '--out', self.out)[0], 2)
        self.assertEqual((victim.read_text(), tmp.is_symlink(), self.out.exists()), ('大事', True, False))

    def test_make_scripts_hooks_opponent_hook_card(self):
        src, dst = self.dir / 'src', self.dir / 'dst'
        src.mkdir()
        (src / 'utility.lua').write_text('-- util\n')
        (src / 'other.lua').write_text('-- other\n')
        R.make_scripts(src, dst)
        self.assertIn('_board_sim_init', (dst / 'utility.lua').read_text())
        self.assertIn('_board_sim_init', (dst / f'c{R.HOOK_CARD}.lua').read_text())
        self.assertTrue((dst / 'other.lua').is_symlink())

    def test_file_and_folder_are_synced(self):
        synced, real = [], os.fsync

        def fsync(fd):
            synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
            real(fd)
        with mock.patch.object(R.os, 'fsync', fsync):
            self.assertEqual(self.run_main(self.routes[0], '--out', self.out)[0], 0)
        self.assertEqual(synced, [False, True])

    def test_output_made_while_running_is_kept(self):
        real = R.compare

        def compare(*args):
            self.out.write_text('先客')
            return real(*args)
        with mock.patch.object(R, 'compare', compare):
            self.assertEqual(self.run_main(self.routes[0], '--out', self.out)[0], 2)
        self.assertEqual((self.out.read_text(), self.files()), ('先客', ['a.json', 'b.json', 'out.json']))

    def test_no_output_when_a_route_fails(self):
        self.rows[1] = own(FINISH)
        code, text, err = self.run_main(*self.routes, '--out', self.out)
        self.assertEqual((code, self.files()), (1, ['a.json', 'b.json']))
        self.assertIn('★測れませんでした: a', text)
        self.assertIn('書きません', err)

    def test_no_output_on_errors(self):
        with mock.patch.object(R, 'compare', side_effect=M.Unavailable('x')):
            self.assertEqual(self.run_main(self.routes[0], '--out', self.out)[0], 3)
        self.routes[1].write_text('{"schema": "x"}')
        code, _, err = self.run_main(*self.routes, '--out', self.out)
        self.assertEqual((code, self.plays), (2, []))
        self.assertIn('b.json', err)
        self.assertEqual(self.run_main(self.dir / 'missing.json')[0], 2)
        self.assertEqual(self.files(), ['a.json', 'b.json'])

    def test_bad_trap_name_stops_before_running(self):
        with self.assertRaises(SystemExit) as e:
            self.run_main(self.routes[0], '--traps', 'nope')
        self.assertEqual((e.exception.code, self.plays), (2, []))


if __name__ == '__main__':
    unittest.main()
