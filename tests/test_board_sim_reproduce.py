"""Tests for scripts/board_sim_reproduce.py（盤面シミュレーターの手順を対戦エンジンで再現する照合）。

標準ライブラリだけで動く。対戦エンジンは、問い合わせの列を書いた偽物（FakeSession）に置き換える。"""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import board_sim_reproduce as M  # noqa: E402

A, B, C, X, TRAP = 10000001, 10000100, 10000200, 10000300, 10000400
OPP = M.OPPONENT_CARD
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
    rows = list(actions) or ([{'command': kind, 'card': c, 'response': response}] if c else [])
    return reply('idle', {'type': kind, **({'card': c} if c else {})}, response, actions=rows)


def select(cards, candidates=None, prompt='select_card', **extra):
    if prompt == 'select_unselect':
        extra = {'selected': [], 'finishable': False, **extra}
    return reply(prompt, {'type': 'select_cards', 'cards': cards}, cards=candidates or [*cards, card(C, 'deck', 9)], **extra)


def finish(cards, selected):
    return reply('select_unselect', {'type': 'finish_selection'}, -1, cards=cards, selected=selected, finishable=True)


def yes_no(kind, description, c=None, player=0):
    extra = {'description': description, **({'card': c} if c else {})}
    return reply('effect_yes_no' if c else 'yes_no', {'type': kind, **extra}, player=player, **extra)


def chain_pass(*cards):
    return reply('chain', {'type': 'pass'}, -1, cards=list(cards))


def place(zone, count=5):
    zones = [{'controller': 0, 'location': 'mzone', 'sequence': z, 'zone': z} for z in range(7)]
    return reply('place', {'type': 'select_place', 'places': [zones[zone]]}, places=zones[:count] if count > 1 else [zones[zone]])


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

def opt(act='None', spec='', code=0, effect=-1, place=0, finish=False, position=0, phase='None', number=0, race=0, attribute=0):
    return dict(act=act, spec=spec, code=code, effect=effect, place=place, finish=finish, position=position, phase=phase, number=number,
                race=race, attribute=attribute)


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
        data = M.load_route(json.dumps(data))  # テストの手順も、本物と同じ検査を通る形にする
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
        data = route([yes_no('no', effect), yes_no('yes', 221, card(A, 'hand')),
                      reply('option', {'type': 'select_option', 'index': 0, 'value': effect}, values=[effect, effect + 1]),
                      reply('announce_number', {'type': 'announce_number', 'index': 0, 'value': 4}, values=[4, 8]),
                      reply('announce_race', {'type': 'announce_race', 'value': 2}, choices=3, count=1),
                      reply('announce_attribute', {'type': 'announce_attribute', 'value': 16}, choices=0b10010, count=1),
                      reply('announce_card', {'type': 'announce_card', 'value': B})])
        result, chosen = self.play(
            data, ask('select_yesno', opt('Activate', '', A, 10012), CANCEL), ask('select_effectyn', opt('Activate', 'h1', A, 221), CANCEL),
            ask('select_option', opt('Activate', '', A, 10013), opt('Activate', '', A, 10012)), ask('announce_number', opt(number=8), opt(number=4)),
            ask('announce_race', opt(race=1), opt(race=2)), ask('announce_attrib', opt(attribute=2), opt(attribute=16)), ask('announce_card', opt(code=A), opt(code=B)),
            ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1, 0, 1, 1, 1, 1, 1])

    def test_overlay_material(self):
        data = route([select([card(B, 'mzone', 0, overlay=True, overlay_sequence=1)])])
        on = [(X, 'mzone', 0, 1, [A, B])]
        result, chosen = self.play(data, ask('select_card', opt(spec='m1', code=X), opt(spec='m1a'), opt(spec='m1b'), cards=on),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [2])


class Counts(Case):
    """問い合わせの回数の差。"""

    def test_batch_is_split(self):
        """こちらのエンジンは、残りの候補が一つになっても尋ねる（本物で確認済み）。"""
        picks = [card(B, 'deck', 0), card(C, 'deck', 1)]
        data = route([select(picks, picks)], [END])
        result, chosen = self.play(data, ask('select_card', opt(spec='2', code=C), opt(spec='1', code=B), multi=0), ask('select_card', opt(spec='2', code=C), multi=1),
                                   ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE), TURN_2)
        self.assertDone(result)
        self.assertEqual(chosen, [1, 0, 1])
        self.assertEqual(result['responses'][0]['decisions'], [0, 1])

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
        b, c, rest = card(B, 'mzone', 0), card(C, 'mzone', 1), card(A, 'hand')
        data = route([select([b], [b, c, rest], 'select_unselect'), select([c], [c, rest], 'select_unselect', selected=[b]), finish([rest], [b, c])])
        on = [(B, 'mzone', 0), (C, 'mzone', 1), (A, 'hand', 0)]
        options = [opt(spec='m1', code=B), opt(spec='m2', code=C), opt(spec='h1', code=A)]
        for message, first, again in (('select_card', dict(multi=0), ask('select_card', *options[1:], multi=1, cards=on)),
                                      ('select_unselect_card', {}, ask('select_unselect_card', *options[1:], FINISH, cards=on))):
            result, chosen = self.play(data, ask(message, *options, cards=on, **first), again, ask('select_idlecmd', END_PHASE))
            self.assertDone(result)
            self.assertEqual(chosen, [0, 0])
            self.assertEqual(result['responses'][2]['result'], 'skipped')

    def test_unselect_finishes_when_the_site_does(self):
        b = card(B, 'mzone', 0)
        data = route([select([b], [b, card(A, 'hand')], 'select_unselect'), select([card(C, 'deck')])])
        on = [(B, 'mzone', 0), (A, 'hand', 0)]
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
        self.assertEqual(result['record_blockers'], [])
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
        result, _ = self.play(data, ask('select_card', opt(spec='1', code=B), opt(spec='3', code=C), multi=0), ask('select_card', opt(spec='3', code=C), multi=1))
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


class ReviewRegressions(Case):
    """独立レビュー（2027-01-01）の指摘。番号は指摘の番号。"""

    def stopped(self, data, *prompts, reason='', response=0, **kw):
        result, chosen = self.play(data, *prompts, **kw)
        self.assertEqual((result['status'], result['failure']['response']), ('diverged', response))
        self.assertIn(reason, result['failure']['reason'])
        self.assertFalse(M.passed(result))
        self.assertIsNone(result['record'])
        return result, chosen

    # 1. 未回答の問い合わせ
    def test_unanswered_prompt_is_not_complete(self):
        data = route([idle('activate', card(A, 'hand', 0, description=A << 4))])
        start = ask('select_idlecmd', opt('Activate', 'h1', A, 10010), END_PHASE)
        for left in (ask('select_yesno', opt('Activate', '', A, 10011), CANCEL), ask('select_effectyn', opt('Activate', 'h1', A, 221), CANCEL),
                     ask('select_card', opt(spec='1', code=B), opt(spec='2', code=C), multi=0), ask('select_place', opt(place=1), opt(place=2)),
                     ask('select_position', opt(code=A, position=1), opt(code=A, position=4)), ask('select_option', opt('Activate', '', A, 10010), opt('Activate', '', A, 10011)),
                     ask('announce_number', opt(number=1), opt(number=2)), ask('select_unselect_card', opt(spec='1', code=B), FINISH)):
            with self.subTest(left['message']):
                result, _ = self.stopped(data, start, left, reason='未回答', response=None)
                self.assertEqual(result['responses'][0]['result'], 'matched')
        for message in ('select_idlecmd', 'select_battlecmd'):
            self.assertDone(self.play(data, start, ask(message, END_PHASE))[0])

    def test_chain_in_progress_is_not_complete(self):
        data = route([idle('activate', card(A, 'hand', 0, description=A << 4))])
        result, chosen = self.play(data, ask('select_idlecmd', opt('Activate', 'h1', A, 10010), END_PHASE), ask('select_chain', opt('Activate', 'h1', A, 10011), CANCEL, chain=1),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [0, 1])

    # 2. 複数枚の選択の持ち越し
    def test_leftover_pick_is_not_carried_over(self):
        picks = [card(B, 'deck', 0), card(C, 'deck', 1)]
        data = route([select(picks)])
        options = opt(spec='1', code=B), opt(spec='2', code=C), opt(spec='3', code=TRAP)
        first, done = ask('select_card', *options, multi=0), ask('select_idlecmd', END_PHASE)
        for after in (ask('select_card', *options[1:], multi=0),                         # 枚数が戻った
                      ask('select_card', *options[1:]),                                  # 途中の情報が無い
                      {**ask('select_card', *options[1:], multi=1), 'multi_select': (1, 2, 2)},  # 最小・最大が違う
                      ask('select_card', *options, multi=1),                             # 選んだカードがまだ候補にある
                      ask('select_card', *options[1:], opt(spec='4', code=A), multi=1),  # 候補が増えた
                      ask('select_card', *options[1:], multi=2), ask('select_tribute', *options[1:], multi=1),
                      ask('select_card', *options[1:], multi=1, to_play=1), done):
            with self.subTest(after):
                result, chosen = self.stopped(data, first, after, done, reason='シー')
                self.assertEqual((chosen, result['responses'][0]['result']), ([0], 'failed'))

    def test_leftover_pick_does_not_replace_the_next_answer(self):
        """レビューの再現例: [B, C] の途中で次の選択に移り、そこで C を選ぶと、2 番目の応答を省いて成功していた。"""
        options = opt(spec='1', code=B), opt(spec='2', code=C), opt(spec='3', code=TRAP)
        data = route([select([card(B, 'deck'), card(C, 'deck', 1)]), select([card(C, 'deck', 1)], [card(C, 'deck', 1)])])
        self.stopped(data, ask('select_card', *options, multi=0), ask('select_card', *options[1:], multi=0), ask('select_idlecmd', END_PHASE))

    def test_leftover_pick_when_the_turn_ends(self):
        data = route([select([card(B, 'deck'), card(C, 'deck', 1)])], [END])
        self.stopped(data, ask('select_card', opt(spec='1', code=B), opt(spec='2', code=C), multi=0), TURN_2, reason='シー')

    def test_batch_is_not_carried_through_select_unselect(self):
        """1 枚ずつの問い合わせは、同じ選択の続きかを確かめられない。"""
        data = route([select([card(B, 'deck'), card(C, 'deck', 1)])])
        self.stopped(data, ask('select_unselect_card', opt(spec='1', code=B), opt(spec='2', code=C)), ask('select_unselect_card', opt(spec='2', code=C), opt(spec='3', code=A)))

    def test_finish_is_not_used_for_another_selection(self):
        b = card(B, 'deck')
        data = route([select([b], [b, card(A, 'deck', 2)], 'select_unselect')])
        again = ask('select_unselect_card', opt(spec='1', code=B), opt(spec='3', code=A), FINISH)  # 選んだ B がまた候補にある
        self.stopped(data, ask('select_unselect_card', opt(spec='1', code=B), opt(spec='3', code=A)), again, reason='未回答', response=None)

    def sums(self, picks, values, total):
        codes, on = [A, B, C], [(A, 'mzone', 0), (B, 'mzone', 1), (C, 'mzone', 2)]
        cards = [card(codes[i], 'mzone', i, sum=v) for i, v in enumerate(values)]
        data = route([select([cards[i] for i in picks], cards, 'select_sum', mandatory=[], sum=total)])
        def prompt(count, *shown):
            return ask('select_sum', *[opt(spec=f'm{i + 1}', code=codes[i]) for i in shown], multi=count, cards=on)
        return data, prompt

    def test_sum_follows_the_engine_order(self):
        """合計の選択では候補の順に選ばないと、前のカードを選べなくなる。サイトの応答が [C, A] でも A から選ぶ。"""
        data, prompt = self.sums([2, 0], [3, 3, 3], 6)
        result, chosen = self.play(data, prompt(0, 0, 1), prompt(1, 1, 2), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [0, 1])

    def test_sum_automatic_prefix(self):
        """どの組み合わせにも要るカードは、最初に尋ねる前に自動で選ばれ、選んだ枚数が 1 から始まる。"""
        data, prompt = self.sums([0, 2], [4, 2, 2], 6)
        result, chosen = self.play(data, prompt(1, 1, 2), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1])
        self.assertIn('エー', result['responses'][0]['notes'][0])
        self.stopped(data, prompt(0, 0, 2), ask('select_idlecmd', END_PHASE), reason='シー')  # 途中で終わった

    def test_sum_is_skipped_only_with_a_single_combination(self):
        done = ask('select_idlecmd', END_PHASE)
        self.assertDone(self.play(self.sums([0, 1], [3, 3, 1], 6)[0], done)[0])
        self.stopped(self.sums([0, 1], [3, 3, 3], 6)[0], done)

    # 3. 確認・特殊召喚・属性
    def test_effect_question_needs_the_same_card_and_description(self):
        for kind in ('yes', 'no'):
            for site, spec, code, effect, reason in ((card(B, 'hand', 1), 'h1', A, 221, 'カード'), (card(A, 'hand'), 'h1', A, 10011, '説明番号')):
                with self.subTest((kind, effect)):
                    self.stopped(route([yes_no(kind, 221, site)]), ask('select_effectyn', opt('Activate', spec, code, effect), CANCEL), reason=reason)
        self.stopped(route([yes_no('no', A << 4 | 1)]), ask('select_yesno', opt('Activate', '', A, 10012), CANCEL), reason='説明番号')

    def test_answers_belong_to_their_player(self):
        data = route([yes_no('yes', A << 4 | 1, player=1)])
        mine = ask('select_yesno', opt('Activate', '', A, 10011), CANCEL)
        self.stopped(data, mine, reason='答える側')
        result, chosen = self.play(data, {**mine, 'to_play': 1}, ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual((chosen, result['decisions'][0]['how']), ([0], 'matched'))
        for r, prompt in ((reply('option', {'type': 'select_option', 'index': 0, 'value': 5}, values=[5, 6], player=1), ask('select_option', opt('Activate', '', 0, 5), opt('Activate', '', 0, 6))),
                          (reply('announce_number', {'type': 'announce_number', 'index': 0, 'value': 5}, values=[5, 6], player=1), ask('announce_number', opt(number=5), opt(number=6)))):
            self.stopped(route([r]), prompt, reason='答える側')

    def test_opponent_selects_several_cards(self):
        picks = [{**card(OPP, 'hand', i), 'controller': 1} for i in (1, 2)]
        everything = [{**card(OPP, 'hand', i), 'controller': 1} for i in range(3)]
        response = select(picks, everything)
        response['candidates']['player'] = 1
        options = [opt(spec=f'h{i}', code=OPP) for i in (1, 2, 3)]
        result, chosen = self.play(route([response]), ask('select_card', *options, multi=0, to_play=1), ask('select_card', options[0], options[2], multi=1, to_play=1),
                                   ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1, 1])

    def test_summon_procedures_need_the_same_count(self):
        want = card(A, 'hand', 0)
        def data(chosen, count):
            return route([idle('special_summon', want, chosen, [{'command': 'special_summon', 'card': want, 'response': i << 16 | 1} for i in range(count)])])
        twin, done = opt('SpSummon', 'h1', A), ask('select_idlecmd', END_PHASE)
        self.stopped(data(1, 1), ask('select_idlecmd', twin, twin, END_PHASE), reason='サイトは 1 通り、こちらは 2 通り')
        self.stopped(data(1, 2), ask('select_idlecmd', twin, END_PHASE), reason='サイトは 2 通り、こちらは 1 通り')
        for order in (0, 1):  # 先頭を使うときも仮定として残す
            result, chosen = self.play(data(order << 16 | 1, 2), ask('select_idlecmd', twin, twin, END_PHASE), done)
            self.assertEqual((chosen, [a['index'] for a in result['assumptions']]), ([order], [0]))
            self.assertIn(f'{order + 1} 番目', result['assumptions'][0]['text'])
        self.assertEqual(self.play(data(1, 1), ask('select_idlecmd', twin, END_PHASE), done)[0]['assumptions'], [])

    def test_attribute_uses_the_engine_value(self):
        data = route([reply('announce_attribute', {'type': 'announce_attribute', 'value': 16}, choices=0b110000, count=1)])
        result, chosen = self.play(data, ask('announce_attrib', opt(attribute=32), opt(attribute=16)), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual(chosen, [1])
        self.stopped(data, ask('announce_attrib', opt(attribute=1), opt(attribute=2)))
        self.stopped(data, ask('announce_attrib', opt(), opt()), reason='属性の値')

    def test_engine_session_reads_the_attribute(self):
        session = M.EngineSession.__new__(M.EngineSession)
        session.native = mock.Mock()
        session.native.benchmark_snapshot.return_value = {'message': 'announce_attrib', 'actions': [{'index': 0}, {'index': 1}, {'index': 2}]}
        session.obs = {'actions_': [[[0] * 11 + [n] for n in (1, 6, 0)]]}
        self.assertEqual([a['attribute'] for a in session.snapshot()['actions']], [1, 32, 0])

    # 4. 不明な枠と X 素材
    def test_known_copy_is_matched_by_place_first(self):
        unknown = card(0, 'hand', 1)
        done = ask('select_idlecmd', END_PHASE)
        data = route([select([unknown], [card(A, 'hand', 0), unknown])])
        result, chosen = self.play(data, ask('select_card', opt(spec='h1', code=A), opt(spec='h2', code=A), cards=[(A, 'hand', 0), (A, 'hand', 1)]), done)
        self.assertDone(result)
        self.assertEqual((chosen, len(result['assumptions'])), ([1], 1))
        # 列がずれた既知のカードも、残りを不明な枠に回す前に対応させる
        result, chosen = self.play(data, ask('select_card', opt(spec='h3', code=A), opt(spec='h2', code=TRAP), cards=[(TRAP, 'hand', 1), (A, 'hand', 2)]), done)
        self.assertEqual(chosen, [1])

    def test_known_copy_elsewhere_or_already_taken_is_ignored(self):
        unknown = card(0, 'hand', 1)
        done = ask('select_idlecmd', END_PHASE)
        data = route([select([unknown], [card(A, 'grave', 0), unknown])])
        cards = [(A, 'hand', 1), (A, 'grave', 0)]
        self.assertEqual(self.play(data, ask('select_card', opt(spec='g1', code=A), opt(spec='h2', code=A), cards=cards), done)[1], [1])
        cards = [(A, 'hand', 0), (A, 'hand', 1), (TRAP, 'hand', 2)]
        options = [opt(spec=f'h{i + 1}', code=c[0]) for i, c in enumerate(cards)]
        data = route([select([card(A, 'hand', 0), unknown], [card(A, 'hand', 0), unknown, card(0, 'hand', 2)])])
        result, chosen = self.play(data, ask('select_card', *options, multi=0, cards=cards), ask('select_card', *options[1:], multi=1, cards=cards), done)
        self.assertDone(result)
        self.assertEqual(chosen, [0, 0])

    def test_overlay_material_number_is_required(self):
        on = [(X, 'mzone', 0, 1, [A, A])]
        options = [opt(spec='m1a'), opt(spec='m1b')]
        def data(number):
            return route([select([card(A, 'mzone', 0, overlay=True, overlay_sequence=number)])])
        self.assertEqual(self.play(data(1), ask('select_card', *options, cards=on), ask('select_idlecmd', END_PHASE))[1], [1])
        self.stopped(data(2), ask('select_card', *options, cards=on))

    # 5. 省略
    def test_sorting_is_skipped_only_in_the_default_order(self):
        cards, done = [card(B, 'deck', 0), card(C, 'deck', 1)], ask('select_idlecmd', END_PHASE)
        def data(**action):
            return route([reply('sort', action, cards=cards)])
        for action in (dict(type='sort_default'), dict(type='sort_cards', order=[0, 1], cards=cards)):
            self.assertEqual(self.play(data(**action), done)[0]['responses'][0]['result'], 'skipped')
        self.stopped(route([reply('sort', dict(type='sort_cards', order=[1, 0], cards=cards), cards=cards)], [END]), TURN_2, reason='並べ替え')
        self.stopped(data(type='sort_cards', order=[1, 0], cards=cards), done, reason='並べ替え')

    def test_unselect_is_never_skipped(self):
        b, c = card(B, 'mzone', 0), card(C, 'mzone', 1)
        data = route([reply('select_unselect', {'type': 'unselect_cards', 'cards': [b]}, cards=[c], selected=[b], finishable=False)])
        self.stopped(data, ask('select_idlecmd', END_PHASE), reason='外す操作')
        self.stopped(data, ask('select_unselect_card', opt(spec='m2', code=C), opt(spec='h1', code=A), cards=[(C, 'mzone', 1), (A, 'hand', 0)]), reason='外す操作')

    def test_other_unconfirmed_answers_are_not_skipped(self):
        b, c, done = card(B, 'mzone', 0), card(C, 'mzone', 1), ask('select_idlecmd', END_PHASE)
        for r in (select([b, c], [b, c]), finish([b], [c]), select([b], [b], 'select_unselect', selected=[c], finishable=True),
                  reply('select_card', {'type': 'cancel_selection'}, -1, cards=[b]), reply('select_card', {'type': 'select_cards', 'cards': []}, cards=[])):
            with self.subTest(r):
                self.stopped(route([r]), done)

    def test_counters_are_skipped_only_when_forced(self):
        def data(counts, *have):
            cards = [card(c, 'mzone', i, counter=n) for i, (c, n) in enumerate(zip((A, B), have))]
            return route([reply('counter', {'type': 'remove_counters', 'counter': 1, 'cards': cards, 'counts': counts}, cards=cards, counter=1, count=sum(counts))])
        done = ask('select_idlecmd', END_PHASE)
        for forced in (data([2], 3), data([1, 2], 1, 2)):
            self.assertDone(self.play(forced, done)[0])
        self.stopped(data([0, 1], 1, 1), done, reason='カウンター')

    def test_selection_prefers_the_same_candidates(self):
        """自動で決まった 1 枚だけの選択が、次の選択の候補にも偶然あるとき。"""
        b, c = card(B, 'deck'), card(C, 'deck', 1)
        data = route([select([b], [b]), select([c], [b, c])])
        result, chosen = self.play(data, ask('select_card', opt(spec='1', code=B), opt(spec='2', code=C), multi=0), ask('select_idlecmd', END_PHASE))
        self.assertDone(result)
        self.assertEqual((chosen, result['responses'][0]['result']), ([1], 'skipped'))

    # 7. record
    def test_record_follows_success_and_replay_rules(self):
        path = REPO / 'scripts/verify/replay.py'
        spec = importlib.util.spec_from_file_location('board_sim_replay_rules', path)
        replay = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(replay)
        start = ask('select_idlecmd', opt('Set', 'h1', A), END_PHASE)
        result, _ = self.play(route([END]), start, TURN_2)
        self.assertEqual((replay.kind_of(result['record']), len(replay.own_steps(result['record']))), ('hist', 1))
        def blocked(reason, *prompts, goal=(), errors=0, data=None):
            with mock.patch.object(FakeSession, 'lua_errors', return_value=errors):
                result, _ = self.play(data or route([END], goal=goal), *prompts)
            self.assertIsNone(result['record'])
            self.assertIn(reason, '、'.join(result['record_blockers']))
            return result
        blocked('目標盤面', start, TURN_2, goal=[(B, None)])
        blocked('エラーが 2 件', start, TURN_2, errors=2)
        blocked('3 ターン目', start, {**TURN_2, 'turn_count': 3})
        blocked('自分の手が無い', TURN_2)
        blocked('1 ターン目', ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), ask('select_idlecmd', END_PHASE), data=route([idle('summon', card(A, 'hand'))]))
        # 盤面の差は record を止めないが、結果に残る
        result, _ = self.play(route([END], final=side()), start, TURN_2)
        self.assertEqual((result['final_board_match'], bool(result['record'])), (False, True))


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

    def test_every_broken_field_is_an_input_error(self):
        b = card(B, 'deck', description=B << 4)
        x = card(A, 'mzone', 0, overlay=True, overlay_sequence=0)
        data = route([idle('activate', card(A, 'hand', 0, description=A << 4)), chain_pass(b), select([b]), place(2), yes_no('yes', 221, b),
                      reply('position', {'type': 'select_position', 'code': A, 'position': 4}, choices=5),
                      reply('option', {'type': 'select_option', 'index': 0, 'value': 5}, values=[5, 6]),
                      select([{**x, 'sum': 1}], [{**x, 'sum': 1}], 'select_sum', mandatory=[], sum=1), finish([b], [x]),
                      reply('announce_race', {'type': 'announce_race', 'value': 2}, choices=3, count=1),
                      reply('sort', {'type': 'sort_cards', 'order': [0], 'cards': [b]}, cards=[b]),
                      reply('counter', {'type': 'remove_counters', 'cards': [x], 'counts': [1]}, cards=[{**x, 'counter': 1}], count=1)], [END],
                     final=side(field=[(A, 0, 1)], hand=[0]), goal=[(A, 0)])
        M.load_route(json.dumps(data))

        def paths(value, path=()):
            for k, v in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
                yield (*path, k)
                yield from paths(v, (*path, k))
        # レビューの 4 例と、手順の JSON のすべての値を、ほかの型に替えたもの。例外は InputError だけで、通ったものは再現の入口まで動く
        data = json.loads(json.dumps(data))  # 同じ辞書を共有しない
        for path in list(paths(data)):
            for value in (None, [], {}, 'x', -1, 0, 1.5, True, 2**40):
                bad = copy.deepcopy(data)
                holder = bad
                for k in path[:-1]:
                    holder = holder[k]
                holder[path[-1]] = value
                try:
                    loaded = M.load_route(json.dumps(bad))
                except M.InputError:
                    continue
                with self.subTest((path, value)):
                    M.build_fixture(loaded)
                    for prompt in (TURN_2, ask('select_idlecmd', opt('Activate', 'h1', A, 10010), END_PHASE)):
                        M.to_text(loaded, M.reproduce(loaded, FakeSession(prompt, TURN_2), CARDS, [], M.make_config(1)), CARDS)
                    if path[-1] in ('code', 'step', 'responses', 'self', 'board', 'action', 'candidates', 'type', 'prompt', 'location', 'steps'):
                        self.assertEqual((path[-1], value), ('code', 0))  # 番号 0（不明なカード）だけは、盤面と候補で正しい値

    def test_review_examples_and_references(self):
        def change(path, value):
            bad = json.loads(json.dumps(route([idle('summon', card(A, 'hand')), place(2)], [END])))
            *head, last = path
            holder = bad
            for k in head:
                holder = holder[k]
            holder[last] = value
            return bad
        first = ('route', 'responses', 0)
        for path, value in (((*first, 'action', 'card', 'code'), []), (('route', 'final_board', 'self'), None), (('route', 'responses'), {}), ((*first, 'step'), 0),
                            ((*first, 'step'), 2), ((*first, 'index'), True), (('route', 'responses'), []), (('route', 'steps', 0, 'responses'), [0]),
                            (('route', 'steps', 0, 'responses'), [1, 0]), ((*first, 'action', 'card', 'code'), B), ((*first, 'response'), 7), ((*first, 'action', 'type'), 'pass'),
                            ((*first, 'candidates', 'player'), 2), (('route', 'responses', 1, 'action', 'places', 0, 'sequence'), 6), (('route', 'steps', 0, 'title'), '\ud800'),
                            (('deck', 'main'), [{'code': A}] * 61), (('goal', 'field'), [{'code': A, 'zone': 1}, {'code': B}])):
            with self.subTest((path, value)), self.assertRaises(M.InputError):
                M.load_route(json.dumps(change(path, value)))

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
            send({'decision': {'text': '手'}, 'log': [{'index': 0}]})
            return {'status': 'complete'}
        self.assertEqual(M.collect(M.run_isolated(work)), {'status': 'complete'})

    def test_crash_keeps_everything_so_far(self):
        """省略した応答と途中の盤面の比較も残り、実行中だった手は実行済みにならない。"""
        class Crash(FakeSession):
            def step(self, index):
                if len(self.chosen) == 1:
                    os._exit(9)
                return super().step(index)
        data = route([idle('summon', card(A, 'hand')), place(2, count=1)], [idle('summon', card(B, 'hand')), END], boards=[side(hand=[B]), side()])
        prompts = ask('select_idlecmd', opt('Summon', 'h1', A), END_PHASE), ask('select_idlecmd', opt('Summon', 'h1', B), END_PHASE, cards=[(B, 'hand', 0)])
        result = M.collect(M.run_isolated(lambda send: M.reproduce(data, Crash(*prompts), CARDS, [], M.make_config(1), send)))
        self.assertEqual((result['status'], result['failure']['response'], result['record']), ('engine_error', 2, None))
        self.assertEqual([r['result'] for r in result['responses']], ['matched', 'skipped', 'attempted', 'pending'])
        self.assertEqual([d['executed'] for d in result['decisions']], [True, False])
        self.assertEqual([(c['after_step'], c['match']) for c in result['step_boards']], [(0, True), (1, True)])
        self.assertIn('終了コード 9', result['failure']['reason'])
        self.assertIn('ビー（手札1）（実行中）', result['failure']['reason'])
        text = M.to_text(data, result, CARDS)
        for part in ('？  2. 操作2', '盤面一致', '★再現できませんでした'):
            self.assertIn(part, text)
        self.assertNoChild()

    def test_assumptions_survive_a_crash(self):
        class Crash(FakeSession):
            def step(self, index):
                os._exit(9)
        data = route([select([card(0, 'hand')], [card(0, 'hand'), card(B, 'deck')])])
        result = M.collect(M.run_isolated(lambda send: M.reproduce(data, Crash(ask('select_card', opt(spec='h1', code=A), opt(spec='1', code=B))), CARDS, [], M.make_config(1), send)))
        self.assertEqual([a['index'] for a in result['assumptions']], [0])

    def assertNoChild(self):
        with self.assertRaises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)

    def test_child_is_always_reaped(self):
        def fail(send):
            raise ImportError('numpy')
        M.collect(M.run_isolated(lambda send: {'status': 'complete'}))
        self.assertNoChild()
        with self.assertRaises(M.Unavailable):
            M.collect(M.run_isolated(fail))
        self.assertNoChild()
        def hang(send):
            send({'log': []})
            time.sleep(60)
        rows = M.run_isolated(hang)
        next(rows)
        began = time.monotonic()
        rows.close()
        self.assertLess(time.monotonic() - began, 10)
        self.assertNoChild()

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
        for change in (lambda r: r['responses'][0]['action']['card'].update(code=[]), lambda r: r['final_board'].update(self=None),
                       lambda r: r.update(responses={}), lambda r: r['responses'][0].update(step=0)):
            bad = route([idle('summon', card(A, 'hand'))])
            change(bad['route'])
            code, out, err = self.main(bad)
            self.assertEqual((code, out), (2, ''))
            self.assertIn('エラー', err)
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
            M.main(['-', '--seed', '-1'])
        self.assertEqual(stop.exception.code, 2)

    def test_engine_missing(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(M.D, 'REPO', Path(empty)), mock.patch.object(M.D, 'ASSETS', Path(empty)), \
                mock.patch.object(sys, 'stdin', io.StringIO(json.dumps(route([END])))), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(M.main(['-']), 3)
        self.assertIn('probe_container.sh', err.getvalue())


class ReReviewRegressions(Case):
    def test_opponent_mandatory_prompt_stops_and_turn2_move_blocks_record(self):
        # 相手側にパスできない必須問い合わせ（announce_number 等）が出たら先頭候補を勝手に選ばず止める
        opp_num = ask('announce_number', opt('Declare', '', 0, number=1), opt('Declare', '', 0, number=2), to_play=1)
        result, _ = self.play(route([END]), ask('select_idlecmd', END_PHASE), opp_num)
        self.assertEqual((result['status'], result['record']), ('diverged', None))
        self.assertIn('相手側', result['failure']['reason'])
        # 2ターン目の選択をしてから止まった場合は hist 記録を出さない
        turn2_chain = ask('select_chain', CANCEL, turn=2, chain=1)
        result, _ = self.play(route([END]), ask('select_idlecmd', END_PHASE), turn2_chain, TURN_2)
        self.assertEqual(result['status'], 'complete')
        self.assertIsNone(result['record'])
        self.assertTrue(any('2 ターン目' in b for b in result['record_blockers']))

    def test_sum_automatic_prefix_must_match_unoffered_card(self):
        # エンジンは A を自動選択して [B, C] を提示。サイトは [B, C] を選んだのに、エンジンで C を選んだあと B が残るのは不一致
        a, b, c = card(A, 'mzone', 0), card(B, 'mzone', 1), card(C, 'mzone', 2)
        step = select([b, c], [{**a, 'sum': 1}, {**b, 'sum': 1}, {**c, 'sum': 1}], prompt='select_sum', mandatory=[], sum=2)
        p1 = ask('select_sum', opt('Select', 'm2', B), opt('Select', 'm3', C), multi=1,
                 cards=[(A, 'mzone', 0), (B, 'mzone', 1), (C, 'mzone', 2)])
        result, _ = self.play(route([step, END]), p1, ask('select_idlecmd', END_PHASE), TURN_2)
        self.assertEqual(result['status'], 'diverged')
        self.assertIn('自動で選ばれたと確認できない', result['failure']['reason'])

    def test_cancel_is_not_finish_and_finish_skip_checks_player(self):
        # cancel_selection は finish=True の選択肢に照合しない
        a = card(A, 'hand', 0)
        cancel_step = reply('select_card', {'type': 'cancel_selection'}, -1, cards=[a], cancelable=True)
        finish_only = ask('select_card', FINISH, cards=[(A, 'hand', 0)])
        result, _ = self.play(route([cancel_step, END]), finish_only, ask('select_idlecmd', END_PHASE), TURN_2)
        self.assertEqual(result['status'], 'diverged')
        # finish_selection の省略は直前の select_cards と同じ回答者（player）のときだけ
        pick_step = select([a], [a], prompt='select_unselect')
        other_finish = reply('select_unselect', {'type': 'finish_selection'}, -1, player=1, cards=[], selected=[a], finishable=True)
        p1 = ask('select_unselect_card', opt('Select', 'h1', A), cards=[(A, 'hand', 0)])
        result, _ = self.play(route([pick_step, other_finish, END]), p1, ask('select_idlecmd', END_PHASE), TURN_2)
        self.assertEqual(result['status'], 'diverged')

    def test_missing_overlay_sequence_and_mismatched_description_are_input_errors(self):
        bad_xyz = card(A, 'mzone', 0, overlay=True)  # overlay_sequence 欠落
        bad_data = route([select([bad_xyz], [bad_xyz])])
        with self.assertRaises(M.InputError):
            M.load_route(json.dumps(bad_data))
        bad_act = route([idle('activate', card(A, 'hand', 0, description=16))])
        bad_act['route']['responses'][0]['action']['card'] = {**bad_act['route']['responses'][0]['action']['card'], 'description': 999}
        with self.assertRaises(M.InputError):
            M.load_route(json.dumps(bad_act))


if __name__ == '__main__':
    unittest.main()
