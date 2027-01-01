"""Tests for scripts/board_sim_compare_routes.py（手順の被弾窓と構造の比較）。

標準ライブラリだけで動く。対戦エンジンは、問い合わせと移動の記録を書いた偽物（FakeEngine）に置き換える。"""
import argparse
import contextlib
import io
import json
from pathlib import Path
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

def move(code, source, to, reason=0x40, position=1, controller=0, link=0):
    return (1, code, source << 8 | controller, controller | to << 8 | position << 24, reason, controller, link, 0 if link else 255)


def draw(code, controller=0, link=0):
    return (3, code, 0, controller | HAND << 8, 0, controller, link, 0 if link else 255)


def special(code=C, source=HAND, link=0):
    return move(code, source, MZONE, 0x800, link=link)


NORMAL = move(A, HAND, MZONE, 0)            # 本物のエンジンは、通常召喚の移動に理由を付けない
SEARCH = move(B, DECK, HAND, position=10)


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
        return self.log[start:]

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
        d, sides = data(), []
        for rows in (M.build_fixture(d), R.build_fixture(d, R.opponent_cards([]))):
            sides.append([sorted(r for r in rows if r[1] == p) for p in (0, 1)])
        self.assertEqual(*sides)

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
        """通常召喚とセット、手札・墓地・デッキ・EX からの特殊召喚、場の中の移動、X素材になる移動。"""
        events = [special(C), special(C, GRAVE), special(C, DECK, 7), special(X, EXTRA), move(C, MZONE, MZONE, 0x800), move(C, MZONE, 0x84, 0x800),
                  move(B, HAND, MZONE, 0, position=8), move(C, DECK, GRAVE), move(C, 32, MZONE, 4)]
        m = self.metrics(script(after_summon=[opp('ash', events=[NORMAL])], after_effect=[opp('ash', events=events)]))
        self.assertEqual((m['summons'], m['special_summons'], m['total_summons'], m['deck_extra_ss']), (1, 4, 5, 2))

    def test_simultaneous_summons_draw_once(self):
        """同じ効果の中で続いたものは 1 回。間に別の移動があるか、別の効果なら別の回。"""
        for events, want in (([special(C, DECK, 7), special(B, DECK, 7)], (1, 1, 2)), ([special(C, DECK, 7), special(B, DECK, 8)], (2, 2, 2)),
                             ([special(C, DECK, 7), SEARCH, special(B, DECK, 7)], (2, 2, 2)), ([special(C, HAND, 7), special(B, EXTRA, 7)], (1, 1, 1)),
                             ([special(C, HAND, 7), special(B, DECK, 8)], (2, 1, 1))):
            with self.subTest(events):
                m = self.metrics(script(after_effect=[opp('ash', events=events)]))
                self.assertEqual((m['special_summons'], m['special_summon_times'], m['deck_extra_ss'], m['deck_extra_ss_cards']), (2, *want))

    def test_droll_counts_searches_after_the_first_window(self):
        rows = script(after_summon=[opp('ash', events=[NORMAL, SEARCH]), opp('droll')],
                      after_effect=[opp('droll', events=[draw(C, link=5), draw(C, link=5)]), opp('droll', events=[move(C, DECK, HAND)])],
                      at_end=[opp('ash', events=[draw(C, controller=1), move(C, GRAVE, HAND), move(C, DECK, GRAVE)])])
        m = self.metrics(rows, ('ash', 'droll'))
        self.assertEqual((m['searches'], m['droll']), (3, {'first_step': 1, 'searches_after': 2, 'cards_after': 3}))

    def test_droll_without_later_searches_or_windows(self):
        self.assertEqual(self.metrics(script(after_effect=[opp('droll', events=[SEARCH])]), ('droll',))['droll'], {'first_step': 2, 'searches_after': 0, 'cards_after': 0})
        self.assertEqual(self.metrics(script(), ('droll',))['droll'], {'first_step': None, 'searches_after': 0, 'cards_after': 0})
        self.assertIsNone(self.metrics(script())['droll'])

    def test_nibiru_from_the_fifth_summon(self):
        rows = script(after_summon=[opp('ash', events=[NORMAL])], after_effect=[opp('ash', events=[special(link=n) for n in range(1, 4)]), opp('nibiru', events=[special(link=4)])],
                      at_end=[opp('nibiru', phase=4)])
        m = self.metrics(rows, ('ash', 'nibiru'))
        self.assertEqual((m['fifth_summon_step'], m['nibiru']), (2, {'first_step': 2, 'windows': 2}))
        m = self.metrics(script(after_effect=[opp('ash', events=[special(link=n) for n in range(1, 5)])]), ('ash', 'nibiru'))
        self.assertEqual((m['fifth_summon_step'], m['nibiru']), (None, {'first_step': None, 'windows': 0}))

    def left(self, codes, field=True, known=None):
        end = turn_2(*(FIELD if field else ()), *((c, 'hand', i) for i, c in enumerate(codes)))
        final = H.side(field=[(A, 0, 1)] if field else [], hand=codes if known is None else known)
        return self.metrics(script(end=end), d=data(final=final))['remaining_hand_traps']

    def test_remaining_hand_traps(self):
        got = self.left([ASH, FUWALOS, IMPERM, B])
        self.assertEqual((got['count'], got['usable'], got['drawn']), (3, 1, 0))
        self.assertEqual([(c['code'], c['usable']) for c in got['cards']], [(ASH, True), (FUWALOS, False), (IMPERM, False)])
        self.assertEqual((self.left([FUWALOS, IMPERM], field=False)['usable'], self.left([GAMMA])['usable'], self.left([GAMMA], field=False)['usable']), (2, 0, 1))
        self.assertEqual(self.left([B, C]), {'count': 0, 'usable': 0, 'drawn': 0, 'cards': []})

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
