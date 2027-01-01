"""Tests for scripts/board_sim_reproduce.py（盤面シミュレーターの手順を対戦エンジンで再現する照合）。

標準ライブラリだけで動く。対戦エンジンは、問い合わせの列を書いた偽物（FakeSession）に置き換える。"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import board_sim_reproduce as M  # noqa: E402

A, B, C, X, TRAP = 10000001, 10000100, 10000200, 10000300, 10000400
CARDS = M.D.Cards(ledger=[(A, 0, 33, 'エー', 1), (A + 1, A, 33, 'エー（別絵）', 1), (B, 0, 33, 'ビー', 1), (C, 0, 33, 'シー', 1),
                          (X, 0, 97, 'エックス', 1), (TRAP, 0, 4, 'トラップ', 1)])
LOC = {'deck': 1, 'hand': 2, 'mzone': 4, 'szone': 8, 'grave': 16, 'removed': 32, 'extra': 64}


# --- サイト側の部品 ---

def card(code, location, sequence=0, **extra):
    return {'code': code, 'controller': 0, 'location': location, 'sequence': sequence, **extra}


def side(field=(), hand=(), grave=(), removed=(), deck=3, extra=1):
    return {'field': [{'code': c, 'zone': z, 'position': p} for c, z, p in field], 'hand': list(hand), 'grave': list(grave),
            'removed': list(removed), 'deck_count': deck, 'extra_count': extra}


def reply(prompt, action, response=0, **candidates):
    return {'prompt': prompt, 'action': action, 'response': response, 'candidates': {'player': 0, **candidates}}


def idle(kind, c=None, response=0, actions=()):
    return reply('idle', {'type': kind, **({'card': c} if c else {})}, response, actions=list(actions))


def select(cards, candidates=None, prompt='select_card', **extra):
    return reply(prompt, {'type': 'select_cards', 'cards': cards}, cards=candidates or [*cards, card(C, 'deck', 9)], **extra)


def chain_pass(*cards):
    return reply('chain', {'type': 'pass'}, -1, cards=list(cards))


def place(zone, count=5):
    where = {'controller': 0, 'location': 'mzone', 'sequence': zone, 'zone': zone}
    return reply('place', {'type': 'select_place', 'places': [where]}, places=[where] * count)


END = idle('end_turn')


def route(*steps, final=None, goal=(), boards=None, hand=(A,)):
    """steps は操作ごとの応答の列。盤面は boards（操作の後の盤面）で上書きできる。"""
    final = final or side(hand=hand)
    boards = boards or [side(hand=hand)] * (len(steps) - 1) + [final]
    responses, rows = [], []
    for n, (step, board) in enumerate(zip(steps, boards), 1):
        rows.append({'index': n, 'title': f'操作{n}', 'responses': list(range(len(responses), len(responses) + len(step))),
                     'board': {'self': board}})
        for r in step:
            responses.append({**copy.deepcopy(r), 'index': len(responses), 'step': n})
    def named(codes):
        return [{'code': c} for c in codes]
    return {'schema': 'board-sim-decode/1', 'deck': {'main': named([A, B, C, TRAP]), 'extra': named([X])}, 'hand': named(hand),
            'goal': {'field': [dict(code=c, zone=z) if z is not None else {'code': c} for c, z in goal], 'hand': [], 'grave': [], 'removed': []},
            'route': {'status': 'complete', 'raw': ['使わない'], 'initial_board': {'self': side(hand=hand)},
                      'final_board': {'self': final}, 'responses': responses, 'steps': rows}}


# --- エンジン側の部品 ---

def opt(act='None', spec='', code=0, effect=-1, place=0, finish=False, position=0, phase='None', number=0, race=0):
    return dict(act=act, spec=spec, code=code, effect=effect, place=place, finish=finish, position=position, phase=phase, number=number,
                race=race)


CANCEL, FINISH, END_PHASE = opt('Cancel'), opt(finish=True), opt(phase='End')


def ask(message, *options, cards=(), to_play=0, turn=1, chain=0, multi=None, deck=3):
    """cards は (番号, 場所, 列[, 表示形式[, X素材]])。既定では手札に A だけがある。"""
    rows = [dict(code=c[0], controller=0, location=LOC[c[1]], sequence=c[2], position=(c[3:] or [1])[0], overlay=(c[4:] or [[]])[0])
            for c in cards or [(A, 'hand', 0)]]
    rows.append(dict(code=X, controller=0, location=64, sequence=0, position=8, overlay=[]))
    return dict(message=message, actions=[dict(o, index=i) for i, o in enumerate(options)], cards=rows, to_play=to_play, turn_count=turn,
                phase=4, chain_size=chain, deck_codes=[[0] * deck, []], **({'multi_select': (multi, 1, 9)} if multi is not None else {}))


TURN_2 = ask('select_idlecmd', END_PHASE, to_play=1, turn=2)


class FakeSession:
    def __init__(self, *prompts, over_at=None):
        self.prompts, self.chosen, self.over_at = list(prompts), [], over_at

    def snapshot(self):
        return self.prompts[len(self.chosen)]

    def step(self, index):
        self.chosen.append(index)
        return len(self.chosen) == self.over_at

    def lua_errors(self):
        return 0


class Case(unittest.TestCase):
    def play(self, data, *prompts, **kw):
        session = FakeSession(*prompts, **kw)
        result = M.reproduce(data, session, CARDS, [], M.make_config(1))
        json.dumps(result)
        M.to_text(data, result, CARDS)
        return result, session.chosen

    def assertDone(self, result):
        self.assertEqual((result['status'], result['failure']), ('complete', None))


class Matching(Case):
    def test_idle_uses_meaning_not_numbers(self):
        """並び順も応答番号も違うが、操作とカードで対応する。場所・表示形式も同じ。"""
        data = route([idle('summon', card(A, 'hand', 3), response=5 << 16), place(2),
                      reply('position', {'type': 'select_position', 'code': A, 'position': 4}, choices=5)], [END],
                     final=side(field=[(A, 2, 4)]), goal=[(A, 2)], boards=[side(field=[(A, 2, 4)])] * 2)
        on = dict(cards=[(A, 'mzone', 2, 4)])
        result, chosen = self.play(
            data, ask('select_idlecmd', opt('MSet', 'h1', A), opt('Summon', 'h2', B), opt('Summon', 'h1', A), END_PHASE,
                      cards=[(A, 'hand', 0), (B, 'hand', 1)]),
            ask('select_place', opt(place=1), opt(place=2), opt(place=3)),
            ask('select_position', opt(code=A, position=1), opt(code=A, position=4)), ask('select_idlecmd', opt('Repo', 'm3', A), END_PHASE, **on),
            {**TURN_2, 'cards': ask('x', **on)['cards']})
        self.assertDone(result)
        self.assertEqual(chosen, [2, 2, 1, 1])
        self.assertTrue(result['goal_reached'] and result['final_board_match'] and M.passed(result))
        self.assertEqual([c['match'] for c in result['step_boards']], [False, True])  # 開始時の手札が違うことも見つける

    def test_effect_number_chooses_between_effects(self):
        data = route([idle('activate', card(A, 'mzone', 0, description=A << 4 | 1))], [END])
        on = [(A, 'mzone', 0), (A, 'mzone', 1)]
        result, chosen = self.play(data, ask('select_idlecmd', opt('Activate', 'm2', A, 10011), opt('Activate', 'm1', A, 10010),
                                             opt('Activate', 'm1', A, 10011), cards=on), ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), TURN_2)
        self.assertDone(result)
        self.assertEqual(chosen, [2, 1])

    def test_granted_effect_is_found_by_its_place(self):
        """選択肢の code は文面を持つカード（B）なので、場所にある実物（A）で照合する。"""
        data = route([idle('activate', card(A, 'mzone', 0, description=B << 4))])
        result, chosen = self.play(data, ask('select_idlecmd', END_PHASE, opt('Activate', 'm1', B, 10010), cards=[(A, 'mzone', 0)]),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1])

    def test_different_description_needs_a_single_candidate(self):
        data = route([idle('activate', card(A, 'hand', 0, description=A << 4 | 5))])
        after = ask('select_idlecmd', END_PHASE)
        result, _ = self.play(data, ask('select_idlecmd', opt('Activate', 'h1', A, 10010), END_PHASE), after)
        self.assertDone(result)
        self.assertIn('説明番号', result['responses'][0]['notes'][0])
        result, _ = self.play(data, ask('select_idlecmd', opt('Activate', 'h1', A, 10010), opt('Activate', 'h1', A, 10011)), after)
        self.assertEqual(result['status'], 'diverged')

    def test_same_art_and_twin_procedures(self):
        want = card(A + 1, 'hand', 0)
        twins = [{'command': 'special_summon', 'card': want, 'response': r} for r in (1, 65537)]
        data = route([idle('special_summon', want, 65537, twins)])
        options = [opt('SpSummon', 'h1', A), opt('SpSummon', 'h1', A), END_PHASE]
        result, chosen = self.play(data, ask('select_idlecmd', *options), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1])
        self.assertIn('2 番目', result['responses'][0]['notes'][0])

    def test_yes_no_option_and_declarations(self):
        effect = A << 4 | 2
        data = route([reply('yes_no', {'type': 'no', 'description': effect}), reply('effect_yes_no', {'type': 'yes', 'description': 221, 'card': card(A, 'hand')}),
                      reply('option', {'type': 'select_option', 'index': 0, 'value': effect}, values=[effect, effect + 1]),
                      reply('announce_number', {'type': 'announce_number', 'index': 0, 'value': 4}, values=[4, 8]),
                      reply('announce_race', {'type': 'announce_race', 'value': 2}, choices=3),
                      reply('announce_attribute', {'type': 'announce_attribute', 'value': 16}, choices=0b10010),
                      reply('announce_card', {'type': 'announce_card', 'value': B})])
        result, chosen = self.play(
            data, ask('select_yesno', opt('Activate', '', A, 10012), CANCEL), ask('select_effectyn', opt('Activate', 'h1', A, 221), CANCEL),
            ask('select_option', opt('Activate', '', A, 10013), opt('Activate', '', A, 10012)), ask('announce_number', opt(number=8), opt(number=4)),
            ask('announce_race', opt(race=1), opt(race=2)), ask('announce_attrib', opt(), opt()), ask('announce_card', opt(code=A), opt(code=B)),
            ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1, 0, 1, 1, 1, 1, 1])

    def test_overlay_material(self):
        data = route([select([card(B, 'mzone', 0, overlay=True, overlay_sequence=1)], [1, 2])])
        on = [(X, 'mzone', 0, 1, [A, B])]
        result, chosen = self.play(data, ask('select_card', opt(spec='m1', code=X), opt(spec='m1a'), opt(spec='m1b'), cards=on),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [2])


class Counts(Case):
    """問い合わせの回数の差。"""

    def test_batch_is_split_and_the_last_is_automatic(self):
        picks = [card(B, 'deck', 0), card(C, 'deck', 1)]
        data = route([select(picks, picks)], [END])
        result, chosen = self.play(data, ask('select_card', opt(spec='2', code=C), opt(spec='1', code=B), multi=0),
                                   ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), TURN_2)
        self.assertDone(result)
        self.assertEqual(chosen, [1, 1])
        self.assertIn('シー', result['responses'][0]['notes'][0])

    def test_batch_then_finish_even_if_next_card_is_legal(self):
        """1 枚で終える選択の後、次の選択のカードが候補に残っていても、選び足さずに終える。"""
        data = route([select([card(B, 'deck')]), select([card(C, 'deck', 1)])])
        result, chosen = self.play(data, ask('select_card', opt(spec='1', code=B), opt(spec='2', code=C), multi=0),
                                   ask('select_card', opt(spec='2', code=C), FINISH, multi=1),
                                   ask('select_card', opt(spec='5', code=A), opt(spec='2', code=C), multi=0), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [0, 1, 1])
        self.assertEqual([d['how'] for d in result['decisions']], ['matched', 'finish', 'matched'])

    def test_one_by_one_answers_fill_one_multi_select(self):
        b, c = card(B, 'mzone', 0), card(C, 'mzone', 1)
        data = route([select([b], [b, c, 1], 'select_unselect', selected=[]), select([c], [c, 1], 'select_unselect', selected=[b]),
                      reply('select_unselect', {'type': 'finish_selection'}, -1, cards=[1], selected=[b, c])])
        on = [(B, 'mzone', 0), (C, 'mzone', 1)]
        options = [opt(spec='m1', code=B), opt(spec='m2', code=C)]
        for again in (ask('select_card', options[1], opt(spec='h1', code=A), multi=1, cards=on),
                      ask('select_unselect_card', options[1], opt(spec='h1', code=A), FINISH, cards=on)):
            result, chosen = self.play(data, ask(again['message'], *options, multi=0, cards=on), again, ask('select_idlecmd', END_PHASE))
            self.assertDone(result)
            self.assertEqual(chosen, [0, 0])
            self.assertEqual(result['responses'][2]['result'], 'skipped')

    def test_unselect_finishes_when_the_site_does(self):
        b = card(B, 'mzone', 0)
        data = route([select([b], [b, 1], 'select_unselect', selected=[]), select([card(C, 'deck')])])
        on = [(B, 'mzone', 0)]
        result, chosen = self.play(data, ask('select_unselect_card', opt(spec='h1', code=A), opt(spec='m1', code=B), cards=on),
                                   ask('select_unselect_card', opt(spec='h1', code=A), FINISH, cards=on), ask('select_card', opt(spec='1', code=C), opt(spec='2', code=B)),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1, 1, 0])

    def test_single_candidates_are_skipped_only_when_single(self):
        steps = [[idle('summon', card(A, 'hand')), place(2, count=1), chain_pass()], [END]]
        prompts = ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), TURN_2
        result, _ = self.play(route(*steps), *prompts)
        self.assertDone(result)
        self.assertEqual([r['result'] for r in result['responses']], ['matched', 'skipped', 'skipped', 'matched'])
        steps[0][1] = place(2)
        result, _ = self.play(route(*steps), *prompts)
        self.assertEqual((result['status'], result['failure']['response']), ('diverged', 1))

    def test_extra_and_missing_chain_prompts(self):
        ours = card(B, 'hand', 1, description=B << 4)
        theirs = card(C, 'hand', 2, description=C << 4)
        data = route([chain_pass(theirs), reply('chain', {'type': 'activate', 'card': ours}, cards=[ours])])
        hand = [(A, 'hand', 0), (B, 'hand', 1), (TRAP, 'hand', 2)]
        activate = ask('select_chain', opt('Activate', 'h2', B, 10010), CANCEL, cards=hand)
        # サイトの最初の確認が無い: 発動できるカードの顔ぶれで 2 番目の確認に合わせる
        result, chosen = self.play(data, activate, ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [0])
        # サイトに無い確認は「チェーンしない」で補う
        data = route([reply('chain', {'type': 'activate', 'card': ours}, cards=[ours])])
        result, chosen = self.play(data, ask('select_chain', opt('Activate', 'h3', TRAP, 10010), CANCEL, cards=hand), activate, ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual((chosen, [d['how'] for d in result['decisions']]), ([1, 0], ['auto_pass', 'matched']))

    def test_engine_ends_the_turn_by_itself(self):
        data = route([idle('summon', card(A, 'hand'))], [chain_pass(), END])
        result, _ = self.play(data, ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), TURN_2)
        self.assertDone(result)
        self.assertIn('自動でターンが終わった', result['responses'][-1]['notes'][0])
        data = route([idle('summon', card(A, 'hand'))], [idle('summon', card(B, 'hand')), END])
        result, _ = self.play(data, ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), TURN_2)
        self.assertEqual((result['status'], result['failure']['response']), ('diverged', 1))

    def test_opponent_passes(self):
        data = route([idle('summon', card(A, 'hand'))], [END])
        result, chosen = self.play(data, ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), ask('select_chain', opt('Activate', 'h1', B, 10010), CANCEL, to_play=1),
                                   ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), TURN_2)
        self.assertDone(result)
        self.assertEqual(chosen, [0, 1, 1])
        # 手本の形式: hist は両席の番号、mine は 1 ターン目の自分の手
        self.assertEqual(result['record']['hist'], [0, 1, 1])
        self.assertEqual(result['record']['mine'], [[0, ['Summon', A, 'None', 'h', -1, 0, False, 0]], [1, ['None', 0, 'End', '', -1, 0, False, 0]]])


class Unknown(Case):
    def data(self):
        return route([select([card(0, 'hand', 1)], [card(A, 'hand', 0), card(0, 'hand', 1)])])

    def test_drawn_card_replaces_the_unknown_card(self):
        hand = [(A, 'hand', 0), (TRAP, 'hand', 1)]
        result, chosen = self.play(self.data(), ask('select_card', opt(spec='h1', code=A), opt(spec='h2', code=TRAP), cards=hand),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1])
        self.assertIn('トラップ', result['assumptions'][0]['text'])

    def test_named_cards_are_not_used_instead(self):
        result, _ = self.play(self.data(), ask('select_card', opt(spec='h1', code=A), opt(spec='g1', code=B), cards=[(A, 'hand', 0), (B, 'grave', 0)]))
        self.assertEqual(result['status'], 'diverged')


class Results(Case):
    def test_diagnosis(self):
        data = route([idle('summon', card(A, 'hand')), select([card(B, 'deck')])], [END])
        result, _ = self.play(data, ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), ask('select_card', opt(spec='1', code=C), opt(spec='2', code=TRAP)))
        failure = result['failure']
        self.assertEqual((result['status'], failure['step'], failure['response'], failure['message']), ('diverged', 1, 1, 'select_card'))
        self.assertIn('ビー（デッキ1）', failure['expected'])
        self.assertEqual(failure['legal_actions'], ['シー（デッキ1）', 'トラップ（デッキ2）'])
        self.assertEqual([r['result'] for r in result['responses']], ['matched', 'failed', 'pending'])
        self.assertIsNone(result['record'])
        text = M.to_text(data, result, CARDS)
        for part in ('★ここで止まりました', '操作1', '0: シー', '手順 2〜2 は未実行', '★再現できませんでした'):
            self.assertIn(part, text)

    def test_second_pick_missing(self):
        data = route([select([card(B, 'deck'), card(TRAP, 'deck', 1)])])
        result, _ = self.play(data, ask('select_card', opt(spec='1', code=B), opt(spec='3', code=C), multi=0), ask('select_card', opt(spec='3', code=C), opt(spec='4', code=A), multi=1))
        self.assertEqual((result['status'], result['failure']['response']), ('diverged', 0))
        self.assertIn('途中', result['failure']['reason'])

    def test_goal_and_board_are_separate(self):
        def final(field, goal):
            data = route([END], final=side(field=[(A, 0, 1)]), goal=goal)
            result, _ = self.play(data, ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), {**TURN_2, 'cards': ask('x', cards=field)['cards']})
            self.assertDone(result)
            return result['goal_reached'], result['final_board_match'], len(result['final_board_differences'])
        self.assertEqual(final([(A, 'mzone', 0)], [(A, 0)]), (True, True, 0))
        self.assertEqual(final([(A, 'mzone', 0), (B, 'grave', 0)], [(A, 0)]), (True, False, 1))
        self.assertEqual(final([(A, 'mzone', 1)], [(A, None)]), (True, False, 2))
        self.assertEqual(final([(A, 'mzone', 1)], [(A, 0)]), (False, False, 2))

    def test_compare_boards(self):
        want = side(field=[(TRAP, 7, 10), (A + 1, 0, 1)], hand=[0, B])
        have = side(field=[(TRAP, 7, 8), (A, 0, 1)], hand=[B, C])
        self.assertEqual(M.compare_boards(want, have, CARDS), [])
        self.assertEqual(len(M.compare_boards(want, {**have, 'hand': [B]}, CARDS)), 1)
        self.assertEqual(len(M.compare_boards(want, {**have, 'hand': [C, C]}, CARDS)), 1)
        self.assertEqual(len(M.compare_boards(want, {**have, 'field': [{'code': A, 'zone': 0, 'position': 4}], 'deck_count': 2}, CARDS)), 3)

    def test_game_over_and_endless(self):
        data = route([idle('summon', card(A, 'hand'))], [END])
        result, _ = self.play(data, ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), over_at=1)
        self.assertEqual(result['status'], 'diverged')
        with mock.patch.object(M, 'MAX_STEPS', 2):
            result, _ = self.play(data, *[ask('select_chain', opt('Activate', 'h1', B, 10010), CANCEL)] * 3)
        self.assertEqual(result['status'], 'diverged')


class Input(unittest.TestCase):
    def test_load_route(self):
        data = route([END])
        self.assertEqual(M.load_route(json.dumps(data))['hand'], [{'code': A}])
        for change in (lambda d: d.update(schema='x'), lambda d: d['route'].update(status='failed'), lambda d: d.pop('deck'),
                       lambda d: d['hand'].append({'code': X}), lambda d: d['deck']['main'].append({'code': 0}),
                       lambda d: d['route']['responses'][0].update(step=9), lambda d: d['route'].pop('final_board')):
            bad = copy.deepcopy(data)
            change(bad)
            with self.assertRaises(M.InputError):
                M.load_route(json.dumps(bad))
        for text in ('', '[]', '[' * 100000):
            with self.assertRaises(M.InputError):
                M.load_route(text)

    def test_fixture_keeps_route_cards_off_the_top(self):
        rows = M.build_fixture(route([select([card(B, 'deck')])], goal=[(C, None)]))
        own = [r for r in rows if r[1] == 0]
        self.assertEqual([r[0] for r in own if r[3] == 2], [A])
        self.assertEqual([r[0] for r in own if r[3] == 1], [TRAP, B, C])  # 先の行が山札の上
        self.assertEqual([r[0] for r in own if r[3] == 64], [X])
        self.assertEqual({r[0] for r in rows if r[1] == 1}, {M.OPPONENT_CARD})


class Process(unittest.TestCase):
    """子プロセスで動かす部分と終了コード。"""

    def test_isolated_result_and_noise(self):
        def work(send):
            os.write(1, b'')
            send({'decision': {'text': '手'}, 'log': {'index': 0}})
            return {'status': 'complete'}
        self.assertEqual(M.collect(M.run_isolated(work)), {'status': 'complete'})

    def test_crash_keeps_the_log(self):
        def work(send):
            send({'decision': {'text': '最後の手'}, 'log': {'index': 3}})
            os._exit(9)
        result = M.collect(M.run_isolated(work))
        self.assertEqual((result['status'], result['failure']['response'], len(result['decisions'])), ('engine_error', 3, 1))
        self.assertIn('終了コード 9', result['failure']['reason'])
        self.assertIn('最後の手', result['failure']['reason'])

    def test_errors(self):
        def work(error):
            def run(send):
                raise error
            return run
        self.assertEqual(M.collect(M.run_isolated(work(RuntimeError('x'))))['status'], 'engine_error')
        with self.assertRaises(M.Unavailable):
            M.collect(M.run_isolated(work(ImportError('numpy'))))

    def main(self, data, *prompts, argv=()):
        stdin, out, err = io.StringIO(data if isinstance(data, str) else json.dumps(data)), io.StringIO(), io.StringIO()
        with mock.patch.object(M, 'runtime_root', return_value=REPO), mock.patch.object(M.D, 'find_cdb', return_value=None), \
                mock.patch.object(M, 'check_cards'), mock.patch.object(M, 'EngineSession', lambda *a: FakeSession(*prompts)), \
                mock.patch.object(sys, 'stdin', stdin), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return M.main(['-', *argv]), out.getvalue(), err.getvalue()

    def test_exit_codes(self):
        start = ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE)
        code, out, _ = self.main(route([END]), start, TURN_2, argv=['--json'])
        result = json.loads(out)
        self.assertEqual((code, result['schema'], result['record']['hist']), (0, M.SCHEMA, [1]))
        self.assertEqual(self.main(route([END], goal=[(B, None)]), start, TURN_2)[0], 1)  # 目標に届かない
        self.assertEqual(self.main(route([idle('summon', card(B, 'hand'))]), start)[0], 1)
        self.assertEqual(self.main('{}')[0], 2)

    def test_engine_missing(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(M.D, 'REPO', Path(empty)), mock.patch.object(M.D, 'ASSETS', Path(empty)), \
                mock.patch.object(sys, 'stdin', io.StringIO(json.dumps(route([END])))), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(M.main(['-']), 3)
        self.assertIn('probe_container.sh', err.getvalue())


if __name__ == '__main__':
    unittest.main()
