"""Tests for scripts/disruption_audit.py（全デッキ共通の「無意味な妨害」の検出）。標準ライブラリだけで動く。"""
import contextlib
import gzip
import io
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import disruption_audit as M  # noqa: E402

IMPERM, VEILER, ARC, ASH, OGRE_BELLE, SMASH = 10045474, 97268402, 79606837, 14558127, 73642296, 97045737
CROSSOUT, CALLED, FALLEN = 65681983, 24224830, 30271097
MAXX, FUWA, SURPRISE, KEEPER, GAMMA = 23434538, 42141493, 29369059, 26084285, 38814750
SOLEMN, BARONNE, ZAREN = 41420027, 84815190, 4891376
BOSS, BOSS2, VANILLA, SPELL, LOCK, RECOVER, CONT = 900001, 900002, 900003, 900004, 900005, 900006, 900007  # 試験用の架空カード
REINFORCE, INFINITY, WILDMAN, PENDULUM, REMOVAL = 32807846, 10443957, 86188410, 900008, 900009
LIND, ENEMY_ONLY, QUICK2 = 51409648, 900010, 900011
SUPPLY, DRAGOON = 23738096, 37818794
S = M.STR0

CARDS = [  # コード, 種類, 名前, 文面, str1, str2[, str3]
    (IMPERM, 0x4, '無限泡影', '①：相手フィールドの表側表示モンスター１体を対象として発動できる。そのモンスターの効果をターン終了時まで無効にする。', '', ''),
    (VEILER, 0x1021, 'エフェクト・ヴェーラー', '①：相手メインフェイズに、このカードを手札から墓地へ送り、相手フィールドの効果モンスター１体を対象として発動できる。', '', ''),
    (ARC, 0x2021, '虹光の宣告者', '①：除外される。②：発動した時、このカードをリリースして発動できる。その発動を無効にし破壊する。', 'その発動を無効にし破壊する。', ''),
    (ASH, 0x1021, '灰流うらら', '①：このカードを手札から捨てて発動できる。その効果を無効にする。', '', ''),
    (KEEPER, 0x21, '墓守の監視者', '①：相手が発動した時、このカードを手札から墓地へ送って発動できる。その発動を無効にし破壊する。', '', ''),
    (SURPRISE, 0x10002, 'ヤミー☆サプライズ', '①：以下から１つを選択して発動できる。\r\n●自分のモンスター２体と相手フィールドのカード２枚を対象として発動できる。\r\nそのカードを手札に戻す。\r\n●自分の手札・墓地から「ヤミー」モンスター１体を特殊召喚する。', '発動', '自分と相手フィールドのカードを手札に戻す', '「ヤミー」モンスターを特殊召喚'),
    (BARONNE, 0x2021, 'フルール・ド・バロネス', '①：破壊する。②：その発動を無効にし破壊する。', '破壊', '発動を無効にし破壊'),
    (MAXX, 0x21, '増殖するＧ', '①：このカードを手札から墓地へ送って発動できる。', '', ''),
    (FUWA, 0x21, 'マルチャミー・フワロス', '①：このカードを手札から捨てて発動できる。', '', ''),
    (FALLEN, 0x10002, 'Ｔｈｅ Ｆａｌｌｅｎ ＆ Ｔｈｅ Ｖｉｒｔｕｏｕｓ', '①：フィールドの表側表示カード１枚を対象として発動できる。そのカードを破壊する。', '', ''),
    (BOSS, 0x21, '場で働くモンスター', '①：このカードが召喚した場合に発動できる。デッキからカード１枚を手札に加える。', '', ''),
    (BOSS2, 0x61, '場で働く融合', '①：１ターンに１度、発動できる。', '', ''),
    (VANILLA, 0x11, '通常モンスター', 'ただの岩。', '', ''),
    (SPELL, 0x2, '通常魔法', '①：デッキからカード１枚を手札に加える。', '', ''),
    (LOCK, 0x20004, '永続罠', '①：相手フィールドのモンスターの効果は無効になる。', '', ''),
    (RECOVER, 0x10002, '展開用の速攻魔法', '①：手札のモンスター１体を特殊召喚する。その後、相手フィールドのカード１枚を破壊できる。', '', ''),
    (CROSSOUT, 0x10002, '抹殺の指名者', '①：デッキから除外する。', '', ''),
    (REINFORCE, 0x2, '増援', '①：デッキからレベル４以下の戦士族モンスター１体を手札に加える。', '', ''),
    (INFINITY, 0x800021, 'サイバー・ドラゴン・インフィニティ', '「サイバー・ドラゴン・インフィニティ」は１ターンに１度、「サイバー・ドラゴン・ノヴァ」の上に重ねてＸ召喚する事もできる。\r\n'
     '①：このカードの攻撃力は、このカードのＸ素材の数×２００アップする。\r\n②：１ターンに１度、フィールドの表側攻撃表示モンスター１体を対象として発動できる。\r\n'
     'そのモンスターをこのカードのＸ素材にする。\r\n③：１ターンに１度、魔法・罠・モンスターの効果が発動した時、このカードのＸ素材を１つ取り除いて発動できる。\r\n'
     'その発動を無効にし破壊する。', '「サイバー・ドラゴン・ノヴァ」の上に重ねてＸ召喚しますか？', ''),
    (WILDMAN, 0x21, 'Ｅ・ＨＥＲＯ ワイルドマン', '①：このカードはモンスターゾーンに存在する限り、罠カードの効果を受けない。', '', ''),
    (PENDULUM, 0x1000021, 'P カード', '①：自分メインフェイズに発動できる。', '', ''),
    (REMOVAL, 0x4, '除去専用の罠', '①：相手フィールドのカード１枚を対象として発動できる。そのカードを破壊する。', '', ''),
    (LIND, 0x61, '追加効果つきの無効', '①：モンスターの効果が発動した時に発動できる。その効果を無効にする。その後、モンスター１体を手札に戻す事ができる。', '', ''),
    (ENEMY_ONLY, 0x21, '相手の発動だけ', '①：相手がカードの効果を発動した時に発動できる。その発動を無効にする。', '', ''),
    (QUICK2, 0x21, 'チェーンできる効果が 2 つ', '①：自分・相手のメインフェイズに発動できる。カードを破壊する。②：カードの効果が発動した時に発動できる。その発動を無効にする。', '破壊', '発動を無効'),
    (CALLED, 0x10002, '墓穴の指名者', '①：相手の墓地のモンスター１体を対象として発動できる。', '', ''),
    (SUPPLY, 0x21, '無死虫団の補給兵', '①：昆虫族モンスターの効果が発動した時に発動できる。このカードを手札から特殊召喚する。相手の効果の発動にチェーンしてこの効果を発動した場合、さらにその効果を無効にする。②：自分メインフェイズに発動できる。融合召喚する。', '', ''),
    (DRAGOON, 0x61, '超魔導竜騎士－ドラグーン・オブ・レッドアイズ', '①：破壊されない。②：自分メインフェイズに発動できる。破壊する。③：１ターンに１度、カードの効果が発動した時、手札を１枚捨てて発動できる。その発動を無効にして破壊し、このカードの攻撃力を１０００アップする。', '', ''),
]


def make_cdb(path):
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE datas (id INTEGER, alias INTEGER, type INTEGER)')
    con.execute('CREATE TABLE texts (id INTEGER, name TEXT, desc TEXT, str1 TEXT, str2 TEXT, str3 TEXT)')
    con.executemany('INSERT INTO datas VALUES (?, 0, ?)', [(c[0], c[1]) for c in CARDS])
    con.executemany('INSERT INTO texts VALUES (?, ?, ?, ?, ?, ?)', [(c[0], c[2], *c[3:], *[''] * (7 - len(c))) for c in CARDS])
    con.executemany('INSERT INTO datas VALUES (?, ?, ?)', [(IMPERM + 1, IMPERM, 4), (MAXX + 1, MAXX, 0x21), (CROSSOUT + 1, CROSSOUT, 0x10002)])  # 別イラスト
    con.commit()
    con.close()


def mon(code, seq=2, who=1, pos=1, disabled=None):
    return M.Card(who, M.MZONE, seq, code, pos, disabled)


def back(code, seq=0, who=1, pos=10):
    return M.Card(who, M.SZONE, seq, code, pos)


def step(code=0, chain=(), field=(), *, p=0, act=None, msg='select_chain', effect=0, spec='', turn=2, phase=4):
    """既定は「相手のターン 2 のメインフェイズに、席 0 がチェーン確認で行動する」。"""
    return M.Step(0, p, msg, act or ('Activate' if code else 'Cancel'), code, effect, spec, turn, (turn - 1) % 2, phase, phase in (1, 2),
                  [M.Link(*x) for x in chain], list(field))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.cdb = Path(cls.tmp.name) / 'cards.cdb'
        make_cdb(cls.cdb)
        cls.db = M.CardDB(cls.cdb)

    def game(self, *steps):
        for i, s in enumerate(steps):
            s.index = i
        return M.Game('test', 'g', ('DeckA', 'DeckB'), list(steps), 'diag')

    def found(self, *steps):
        return [(f.step_index, f.category) for f in M.audit_game(self.game(*steps), self.db)[0]]


class SelfNegateTest(Base):
    def test_negating_own_link(self):
        for code, effect in ((ARC, S), (SOLEMN, 0), (ASH, 0), (SMASH, 0), (BARONNE, S + 1)):
            with self.subTest(code=code):
                self.assertEqual(self.found(step(code, [(0, SURPRISE)], effect=effect)), [(0, 'self_negate')])

    def test_own_link_above_opponent_link(self):
        self.assertEqual(self.found(step(ARC, [(1, BOSS), (0, IMPERM)], [mon(BOSS)], effect=S)), [(0, 'self_negate')])

    def test_negating_opponent_link_is_fine(self):
        self.assertEqual(self.found(step(ARC, [(1, BOSS)], effect=S)), [])
        self.assertEqual(self.found(step(ARC, [(0, SURPRISE), (1, BOSS)], effect=S)), [])

    def test_other_effects_and_ambiguous_cards_are_not_counted(self):
        self.assertEqual(self.found(step(BARONNE, [(0, SURPRISE)], effect=S)), [])   # ①の破壊
        self.assertEqual(self.found(step(ARC, [(0, SURPRISE)], effect=221)), [])     # ③の誘発
        self.assertEqual(self.found(step(ZAREN, [(1, BOSS), (0, SURPRISE)], effect=S + 1)), [])  # 1 つ前の相手リンクも無効にできる
        self.assertEqual(self.found(step(GAMMA, [(0, SURPRISE)], effect=S)), [])     # 相手の発動にしか使えない

    def test_negators_found_by_card_text(self):
        """明示の表にないカードは、文面から補う。《増援》→《サイバー・ドラゴン・インフィニティ》③。"""
        self.assertNotIn(INFINITY, M.LINK_NEGATORS)
        for effect in (0, S + 1, None):  # ③には効果の説明がない。①は永続、②は起動効果なのでチェーンできない
            with self.subTest(effect=effect):
                self.assertEqual(self.found(step(INFINITY, [(0, REINFORCE)], effect=effect, spec='m6')), [(0, 'self_negate')])
        self.assertEqual(self.found(step(INFINITY, [(1, REINFORCE)], effect=0, spec='m6')), [])
        self.assertEqual(self.found(step(INFINITY, [(0, REINFORCE), (1, ASH)], effect=0, spec='m6')), [])

    def test_card_text_is_read_conservatively(self):
        self.assertEqual(self.found(step(ENEMY_ONLY, [(0, REINFORCE)], spec='m1')), [])
        self.assertEqual(self.found(step(QUICK2, [(0, REINFORCE)], effect=S, spec='m1')), [])           # 破壊の効果
        self.assertEqual(self.found(step(QUICK2, [(0, REINFORCE)], effect=None, spec='m1')), [])        # どちらか分からない
        self.assertEqual(self.found(step(QUICK2, [(0, REINFORCE)], effect=S + 1, spec='m1')), [(0, 'self_negate')])

    def test_extra_benefit_is_marked_and_not_filtered(self):
        g = self.game(step(LIND, [(0, BOSS)], spec='m1'))
        f, = M.audit_game(g, self.db)[0]
        self.assertEqual((f.category, f.mode), ('self_negate', 'benefit'))
        self.assertIsNone(M.check_last(g, self.db))

    def test_unknown_chain_is_not_judged(self):
        s = step(ARC, effect=S)
        s.chain = None
        self.assertEqual(self.found(s), [])
        s.chain = [None]
        self.assertEqual(self.found(s), [])


class StackTest(Base):
    def test_same_target_twice_in_response_to_one_effect(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f), step(VEILER, [(1, BOSS), (0, IMPERM)], f)), [(1, 'unnecessary_stack')])

    def test_same_target_on_empty_chain(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(VEILER, [], f), step(VEILER, [(0, VEILER)], f)), [(1, 'unnecessary_stack')])

    def test_same_target_chosen_among_many(self):
        f = [mon(BOSS, 1), mon(BOSS2, 3)]
        pick = lambda n, chain: step(BOSS2, chain, f, msg='select_card', act='None', spec=n)
        c1, c2 = [(0, VEILER)], [(0, VEILER), (0, IMPERM)]
        self.assertEqual(self.found(step(VEILER, [], f), pick('om4', c1), step(IMPERM, c1, f), pick('om4', c2)), [(2, 'unnecessary_stack')])

    def test_field_negate_after_link_negate_on_the_only_monster(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(ASH, [(1, BOSS)], f), step(IMPERM, [(1, BOSS), (0, ASH)], f)), [(1, 'unnecessary_stack')])

    def test_trap_from_hand_chooses_zone_first(self):
        """手札の無限泡影は、ゾーンを選ぶ間チェーンに載っていない。その間に「解決した」と数えない。"""
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(IMPERM, [], f, spec='h1'), step(0, [], f, msg='select_place', act='None'), step(VEILER, [(0, IMPERM)], f)),
                         [(2, 'unnecessary_stack')])

    def test_dodge_cards_in_chain_allow_a_second_negate(self):
        """相手が回避札をチェーンしてきた後の追撃は許す。"""
        f = [mon(BOSS)]
        for dodge in (CROSSOUT, CROSSOUT + 1, CALLED, FALLEN):
            with self.subTest(dodge=dodge):
                self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f), step(dodge, [(1, BOSS), (0, IMPERM)], f, p=1),
                                            step(VEILER, [(1, BOSS), (0, IMPERM), (1, dodge)], f)), [])

    def test_dodge_card_at_the_bottom_allows_a_second_negate(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(IMPERM, [(1, FALLEN)], f), step(VEILER, [(1, FALLEN), (0, IMPERM)], f)), [])

    def test_recent_dodge_allows_a_second_negate(self):
        """先に抹殺の指名者で無限泡影を無効にされているなら、別の無効を重ねるのは正しい。"""
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(CROSSOUT, [], f, p=1), step(IMPERM, [(1, BOSS)], f), step(VEILER, [(1, BOSS), (0, IMPERM)], f)), [])

    def test_opponent_link_after_own_negate_allows_another(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f), step(BOSS2, [(1, BOSS), (0, IMPERM)], f, p=1),
                                    step(VEILER, [(1, BOSS), (0, IMPERM), (1, BOSS2)], f)), [])

    def test_different_or_unclear_target_is_fine(self):
        f = [mon(BOSS, 1), mon(BOSS2, 3)]
        self.assertEqual(self.found(step(ASH, [(1, BOSS)], f), step(IMPERM, [(1, BOSS), (0, ASH)], f)), [])
        c = [(0, VEILER)]
        self.assertEqual(self.found(step(VEILER, [], f), step(BOSS, c, f, msg='select_card', act='None', spec='om2'), step(IMPERM, c, f),
                                    step(BOSS2, c + [(0, IMPERM)], f, msg='select_card', act='None', spec='om4')), [])
        self.assertEqual(self.found(step(ASH, [(1, SPELL)], [mon(BOSS)]), step(IMPERM, [(1, SPELL), (0, ASH)], [mon(BOSS)])), [])

    def test_set_imperm_negating_another_column_is_fine(self):
        """2 枚目のセット無限泡影が、同じ縦列の表側の魔法・罠や P カードも止めるなら別の目的がある。s1 の正面は相手の魔罠ゾーン 5。"""
        def pair(cards, spec='s1', code=IMPERM):
            f = [mon(BOSS), *cards]
            return self.found(step(IMPERM, [(1, SPELL)], f, spec='s2'), step(code, [(1, SPELL), (0, IMPERM)], f, spec=spec))
        for c in (back(PENDULUM, 4, pos=5), back(LOCK, 4, pos=5)):
            self.assertEqual(pair([c]), [])
        bad = [(1, 'unnecessary_stack')]
        self.assertEqual(pair([back(PENDULUM, 3, pos=5)]), bad)                 # 1 枚目がすでに止めた縦列
        self.assertEqual(pair([back(SPELL, 5, pos=5)]), bad)                    # フィールドゾーンは縦列に入らない
        self.assertEqual(pair([back(0, 4)]), bad)                               # 裏側
        self.assertEqual(pair([back(PENDULUM, 4, pos=5)], spec='h1'), bad)      # 手札からは縦列を止めない
        self.assertEqual(pair([back(PENDULUM, 4, pos=5)], spec='h1', code=VEILER), bad)

    def test_first_negate_may_not_work(self):
        """罠の効果を受けないモンスターへは、無限泡影の後にヴェーラーを重ねるのが正しい。"""
        f = [mon(WILDMAN)]
        self.assertEqual(self.found(step(IMPERM, [(1, WILDMAN)], f), step(VEILER, [(1, WILDMAN), (0, IMPERM)], f)), [])

    def test_unknown_link_is_not_judged(self):
        f = [mon(BOSS)]
        a, b = step(IMPERM, [(1, BOSS)], f), step(VEILER, [(1, BOSS), (0, IMPERM)], f)
        b.chain[0] = None
        self.assertEqual(self.found(a, b), [])


class EarlyTest(Base):
    def test_imperm_on_harmless_monsters(self):
        for t in (mon(KEEPER, pos=4), mon(VANILLA), mon(ASH)):
            for phase in (1, 2):
                with self.subTest(target=t.code, phase=phase):
                    self.assertEqual(self.found(step(IMPERM, [], [t], phase=phase, spec='s2')), [(0, 'dp_sp_waste')])

    def test_removal_into_a_board_without_threats(self):
        for f in ([], [mon(KEEPER, pos=4)]):
            self.assertEqual(self.found(step(REMOVAL, [], f, phase=1, spec='s1', effect=S)), [(0, 'dp_sp_waste')])

    def test_surprise_is_separate_and_its_mode_comes_from_later_choices(self):
        use = lambda: step(SURPRISE, [], [], phase=1, spec='s1', effect=S)
        nx = lambda msg, code=0, spec='', act='None', effect=-1, p=0: step(code, [(0, SURPRISE)], [], p=p, msg=msg, act=act, spec=spec, effect=effect, phase=1)
        option = lambda k: nx('select_option', SURPRISE, act='Activate', effect=S + k)
        for mode, tail in (('bounce', [option(1)]), ('special_summon', [option(2)]), ('special_summon', [nx('select_place'), option(2)]),
                           ('special_summon', [nx('select_card', BOSS, 'g2')]), ('bounce', [nx('select_card', BOSS, 'm1')]),
                           ('special_summon', [nx('select_place'), nx('select_position', BOSS)]),
                           ('unknown', []), ('unknown', [nx('select_chain', ASH, 'h1', 'Activate', 0, p=1), nx('select_card', BOSS, 'g2')])):
            with self.subTest(mode=mode, tail=[x.message for x in tail]):
                f, = M.audit_game(self.game(use(), *tail), self.db)[0]
                self.assertEqual((f.category, f.mode, M.MODES[mode] in f.reason), ('dp_sp_early', mode, True))
        self.assertIsNone(M.check_last(self.game(use()), self.db))  # 使い方が決まる前の候補手は除かない

    def test_maxx_c_and_fuwalos_are_fine(self):
        for code in (MAXX, MAXX + 1, FUWA, 84192580, 94145021):
            with self.subTest(code=code):
                for phase in (1, 2):
                    self.assertEqual(self.found(step(code, [], [mon(KEEPER)], phase=phase, spec='h1', effect=S)), [])
                self.assertIn(self.db.base(code), M.DP_SP_OK)

    def test_real_threats_are_fine(self):
        self.assertEqual(self.found(step(IMPERM, [], [mon(BOSS)], phase=1, spec='s2')), [])
        self.assertEqual(self.found(step(IMPERM, [], [mon(BOSS, 1), mon(KEEPER, 3)], phase=1, spec='s2')), [])  # 対象が分からない
        for threat in (mon(BOSS), mon(BOSS, pos=8), back(LOCK, pos=5), back(0)):
            self.assertEqual(self.found(step(SURPRISE, [], [threat], phase=1, spec='s1')), [])

    def test_imperm_aimed_at_the_same_column_is_fine(self):
        self.assertEqual(self.found(step(IMPERM, [], [mon(KEEPER), back(SPELL, 3)], phase=1, spec='s2')), [])
        self.assertEqual(self.found(step(IMPERM, [], [mon(KEEPER), back(SPELL, 0)], phase=1, spec='s2')), [(0, 'dp_sp_waste')])

    def test_responses_main_phase_and_own_turn_are_fine(self):
        self.assertEqual(self.found(step(IMPERM, [(1, SPELL)], [mon(KEEPER)], phase=1, spec='s2')), [])
        self.assertEqual(self.found(step(IMPERM, [], [mon(KEEPER)], phase=4, spec='s2')), [])
        self.assertEqual(self.found(step(SURPRISE, [], [], phase=1, turn=3, spec='s1')), [])

    def test_non_removal_cards_are_fine(self):
        """永続罠、展開が主のカード、自分のカードにも使うカード、指名者。"""
        for code in (LOCK, RECOVER, FALLEN, CROSSOUT, CALLED):
            self.assertEqual(self.found(step(code, [], [], phase=1, spec='s1')), [])


class DisabledTest(Base):
    def test_recorded_flag(self):
        for code in (IMPERM, VEILER):
            self.assertEqual(self.found(step(code, [(1, BOSS)], [mon(BOSS, disabled=True)])), [(0, 'already_disabled')])
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], [mon(BOSS, disabled=False)])), [])

    def test_never_inferred_from_an_earlier_negate(self):
        """盤面に disabled の記録がなければ、前の無限泡影から無効化済みと推定しない。ワイルドマンは罠の効果を受けない。"""
        for code in (WILDMAN, BOSS):
            f = [mon(code)]
            moves = lambda f: (step(IMPERM, [(1, code)], f), step(0, [], f), step(VEILER, [(1, code)], f))
            self.assertEqual(self.found(*moves(f)), [])
            self.assertEqual(self.found(*moves([mon(code, disabled=False)])), [])
        after = [mon(WILDMAN, disabled=True)]  # 記録があれば検出する
        self.assertEqual(self.found(step(IMPERM, [(1, WILDMAN)], [mon(WILDMAN, disabled=False)]), step(0, [], after), step(VEILER, [(1, WILDMAN)], after)),
                         [(2, 'already_disabled')])

    def test_early_negate_does_not_infer_a_disabled_target(self):
        f = [mon(BOSS)]
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f, phase=1), step(0, [], f, phase=1), step(VEILER, [], f, phase=2)), [])

    def test_imperm_for_the_column_is_fine(self):
        f = [mon(BOSS, disabled=True), back(LOCK, 4, pos=5)]
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f, spec='s1')), [])
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS)], f, spec='s2')), [(0, 'already_disabled')])

    def test_dodge_in_chain_allows_it(self):
        self.assertEqual(self.found(step(IMPERM, [(1, BOSS), (0, ASH), (1, CALLED)], [mon(BOSS, disabled=True)])), [])

    def test_another_target_is_available(self):
        self.assertEqual(self.found(step(IMPERM, [], [mon(BOSS, 1, disabled=True), mon(BOSS2, 3, disabled=False)])), [])


class ApiTest(Base):
    def test_check_last_for_candidate_moves(self):
        """CF フィルタでの使い方: 同じ局面で候補手だけを差し替える。"""
        snap = dict(turn_count=2, turn_player=1, phase=4, message='select_chain', public_chain=[dict(player=1, code=BOSS)],
                    cards=[dict(controller=1, location=4, sequence=2, code=BOSS, position=1)])
        g = self.game(M.step_from_snapshot(snap, dict(act='Activate', code=IMPERM, effect=0, spec='s1'), 0, 0))
        self.assertIsNone(M.check_last(g, self.db))
        snap2 = dict(snap, public_chain=snap['public_chain'] + [dict(player=0, code=IMPERM)])
        for act, want in ((['Activate', VEILER, S, 'h1'], 'unnecessary_stack'), (['Activate', ARC, S, 'm5'], 'self_negate'), (['Cancel', 0, -1, ''], None)):
            with self.subTest(act=act):
                f = M.check_last(M.Game('t', 'g', ('A', 'B'), g.steps + [M.step_from_snapshot(snap2, act, 1, 0)], 'diag'), self.db)
                self.assertEqual(f and f.category, want)

    def test_stats_are_denominators(self):
        _, s = M.audit_game(self.game(step(IMPERM, [], [mon(KEEPER)], phase=1, spec='s2'), step(ASH, [(0, SPELL)], [], p=1)), self.db)
        self.assertEqual((s['DeckA', 'games'], s['DeckA', 'negates'], s['DeckA', 'dp_sp'], s['DeckB', 'negates']), (1, 1, 1, 1))

    def test_works_without_card_db(self):
        db = M.CardDB()
        self.assertTrue(db.harmless(mon(KEEPER)))
        self.assertTrue(db.is_field_negator(IMPERM + 1))
        self.assertFalse(db.is_removal(SURPRISE))

    def test_card_db_is_opened_immutable(self):
        """WAL の補助ファイルを作らず、書き込めない場所でも読める。"""
        before = sorted(p.name for p in self.cdb.parent.iterdir())
        M.CardDB(self.cdb)
        self.assertEqual(sorted(p.name for p in self.cdb.parent.iterdir()), before)

    def test_opponent_only_conditional_negation_is_not_self_negate(self):
        """無死虫団の補給兵①は相手チェーン時のみ無効にするため、自分の増Gへのチェーンは自爆無効ではない。"""
        g = self.game(step(SUPPLY, [(0, MAXX)], [], spec='h1'))
        self.assertEqual(M.audit_game(g, self.db)[0], [])
        self.assertIsNone(M.check_last(g, self.db))

    def test_dragoon_atk_boost_has_benefit_mode(self):
        """ドラグーン③は攻撃力上昇を伴うため mode=benefit となり、check_last の自動除外対象外になる。"""
        g = self.game(step(DRAGOON, [(0, SPELL)], [], spec='m1'))
        fs = M.audit_game(g, self.db)[0]
        self.assertEqual([(f.category, f.mode) for f in fs], [('self_negate', 'benefit')])
        self.assertIsNone(M.check_last(g, self.db))


# ------------------------------------------------------------------ 形式ごとの読み込み
def row(p, msg, act, code=0, spec='', label=''):
    return dict(to_play=p, message=msg, act=act, code=code, spec=spec, label=label)


def cancel(p):
    return row(p, 'select_chain', 'Cancel', label='チェーンしない（キャンセル）')


def set_card(code, zone):
    return [row(0, 'select_idlecmd', 'Set', code, 'h1', 'セット X [自分手札]'), row(0, 'select_place', 'None', label=f'自分の魔法＆罠ゾーン {zone}')]


def activate(p, code, spec):
    who, zone = '自分' if p == 0 else '相手', {'s': '魔罠ゾーン', 'h': '手札', 'm': 'Mゾーン'}[spec[0]]
    return row(p, 'select_chain', 'Activate', code, spec, f'発動 X [{who}{zone}{spec[1:]}]')


END = row(0, 'select_idlecmd', 'None', label='ターン終了（エンドフェイズへ）')
SUMMONED = lambda code: [row(1, 'select_place', 'None', label='相手のモンスターゾーン 2'), row(1, 'select_position', 'None', code)]


class ArenaTest(Base):
    def audit(self, rows):
        g = M.parse_arena(dict(actions=rows, deck0='A', deck1='B'), 'x/replay.json', self.db)
        return [(f.step_index, f.category, f.confidence) for f in M.audit_game(g, self.db)[0]]

    def test_imperm_after_turn_end(self):
        rows = SUMMONED(KEEPER) + set_card(IMPERM, 2) + [END, activate(0, IMPERM, 's2')]
        self.assertEqual(self.audit(rows), [(5, 'dp_sp_waste', 'inferred')])

    def test_end_phase_cannot_be_ruled_out(self):
        """前からセットしてあった罠なら、エンドフェイズの発動かもしれないので数えない。"""
        self.assertEqual(self.audit(SUMMONED(KEEPER) + [END, activate(0, IMPERM, 's2')]), [])

    def test_unknown_or_threatening_monster(self):
        tail = set_card(IMPERM, 2) + [END, activate(0, IMPERM, 's2')]
        self.assertEqual(self.audit(SUMMONED(BOSS) + tail), [])
        self.assertEqual(self.audit(SUMMONED(KEEPER) + [row(1, 'select_place', 'None', label='相手のモンスターゾーン 3'), cancel(1)] + tail), [])
        self.assertEqual(self.audit(SUMMONED(KEEPER) + [activate(1, SPELL, 'h1')] + tail), [])  # 相手の魔法・罠がある

    def test_self_negate_and_resolution(self):
        self.assertEqual(self.audit([activate(0, SURPRISE, 's1'), dict(activate(0, ASH, 'h1'))]), [(1, 'self_negate', 'inferred')])
        self.assertEqual(self.audit([activate(0, SURPRISE, 's1'), activate(1, BOSS, 'm1'), activate(0, ASH, 'h1')]), [])
        self.assertEqual(self.audit([activate(0, SURPRISE, 's1'), cancel(0), activate(0, ASH, 'h1')]), [])  # 前のチェーンは終わっている

    def test_stack_on_the_only_monster(self):
        start = SUMMONED(BOSS) + [row(1, 'select_idlecmd', 'Activate', BOSS, 'm2'), activate(0, IMPERM, 's1')]
        self.assertEqual(self.audit(start + [activate(0, VEILER, 'h1')]), [(4, 'unnecessary_stack', 'inferred')])
        resist = SUMMONED(WILDMAN) + [row(1, 'select_idlecmd', 'Activate', WILDMAN, 'm2'), activate(0, IMPERM, 's1'), activate(0, VEILER, 'h1')]
        self.assertEqual(self.audit(resist), [])
        for dodge in (CROSSOUT, CALLED, FALLEN):
            self.assertEqual(self.audit(start + [activate(1, dodge, 's1'), activate(0, VEILER, 'h1')]), [])

    def test_viewer_can_be_the_second_player(self):
        self.assertEqual(M._viewer([row(0, 'select_chain', 'Activate', ASH, label='発動 X [相手手札]')]), 1)


class FileTest(Base):
    def test_diag_jsonl_and_cli(self):
        rows = [dict(i=0, t=2, p=1, ph=1, m='select_chain', ch=[], cards=[[1, 4, 1, KEEPER, 4]], a=['Cancel', 0, -1, '', 'None', 0, 0, False]),
                dict(i=1, t=2, p=0, ph=1, m='select_chain', ch=[], idx=1, o=[['Cancel', 0, -1, ''], ['Activate', IMPERM, 0, 's2']])]
        d = Path(self.tmp.name) / 'diag'
        d.mkdir()
        with gzip.open(d / 'eval-0.jsonl.gz', 'wt') as f:
            f.write(json.dumps(dict(ev='e', opp='sacredbeasts', pair=1, seed=5, steps=rows)) + '\n')
        (d / 'other.json').write_text('[1, 2]')
        (d / 'broken.json').write_text('{')
        out, md = d / 'r.out', d / 'r.md'
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(M.main([str(d), '--cdb', str(self.cdb), '--json', str(out), '--md', str(md)]), 0)
        r = json.loads(out.read_text())
        self.assertEqual([(f['category'], f['deck'], f['opponent'], f['phase'], f['target'], f['confidence']) for f in r['findings']],
                         [('dp_sp_waste', 'Map40B', 'SacredBeasts', 'DP', '墓守の監視者', 'recorded')])
        self.assertEqual((r['info']['games'], len(r['errors'])), (1, 1))
        self.assertIn('| Map40B | 1 | 1 | 1 | 0 | 0 | 0 | 1 | 0 |', md.read_text())

    def test_loss_trace(self):
        opt = lambda act, code=0, spec='': dict(act=act, code=code, effect=S if code == ARC else 0, spec=spec)
        t = lambda *o: dict(seat=1, turn=2, phase=4, message='select_chain', chosen=len(o) - 1, options=list(o))
        p = Path(self.tmp.name) / 'trace.json'
        p.write_text(json.dumps(dict(trace=[t(opt('Activate', SURPRISE, 's1')), t(opt('Cancel'), opt('Activate', ARC, 'm1'))],
                                     candidate_seat=1, learner_deck='L', opp_deck='O')))
        g, = M.load_games(p, self.db)
        f, = M.audit_game(g, self.db)[0]
        self.assertEqual((f.category, f.deck, f.opponent, f.turn), ('self_negate', 'L', 'O', 2))

    def record(self, name, with_npz):
        """2 手の手本: DP に墓守の監視者へ無限泡影 → 自分のサプライズへ虹光。"""
        d = Path(self.tmp.name) / name
        d.mkdir()
        (d / 'record.json').write_text(json.dumps(dict(case_id=name, make=dict(deck1='A', deck2='B'))))
        if with_npz:
            card = lambda cid, loc, seq, who, pos: bytes([0, cid, loc, seq, who, pos] + [0] * 6)
            cards = (card(3, 3, 2, 1, 4) + card(1, 4, 2, 0, 7)) * 2
            glob_ = b''.join(bytes([0, 0, 0, 0, 2, ph, 1, 0]) for ph in (0, 2))
            act = lambda cid, spec, eff: bytes([spec, 0, cid, 2, 8, 0, eff, 0])
            acts = act(1, 2, 1) + act(2, 0, 2)
            chain = struct.pack('<8i', 0, 0, 0, 0, 1, 1, 4, 0)
            arrays = {'cards_': ('|u1', (2, 2, 12), cards), 'global_': ('|u1', (2, 8), glob_), 'actions_': ('|u1', (2, 1, 8), acts),
                      'chain': ('<i4', (2, 4), chain), 'labels': ('<i4', (2,), struct.pack('<2i', 0, 0)), 'loss': ('<f4', (2,), struct.pack('<2f', 1, 0))}
            with zipfile.ZipFile(d / 'observations.npz', 'w') as z:
                for k, (descr, shape, data) in arrays.items():
                    h = repr(dict(descr=descr, fortran_order=False, shape=shape)).encode() + b'\n'
                    z.writestr(k + '.npy', b'\x93NUMPY\x01\x00' + struct.pack('<H', len(h)) + h + data)
        return d / 'record.json'

    def test_record_with_observations(self):
        old = M._vocab
        self.addCleanup(setattr, M, '_vocab', old)
        M._vocab = [0, IMPERM, ARC, KEEPER, SURPRISE]
        g, = M.load_games(self.record('demo', True), self.db)
        self.assertEqual([(f.category, f.phase, f.target, f.trained) for f in M.audit_game(g, self.db)[0]],
                         [('dp_sp_waste', 'DP', '墓守の監視者', True), ('self_negate', '4', 'ヤミー☆サプライズ', False)])

    def test_record_without_observations_is_unassessable(self):
        r = M.audit_paths([str(self.record('bare', False))], self.db)
        self.assertEqual((r['info']['unassessable'], r['decks'], r['findings']), (1, {}, []))


class RealDataTest(unittest.TestCase):
    """共有ツリーの実データ（読むだけ）。ない環境では飛ばす。"""
    VIEW = M.ASSETS / 'experiments/yummy-map40b-20261223/train_map40b/diag_r6_first_seat/view/2-base.json'
    DIAG = M.ASSETS / 'experiments/yummy-map40b-20261223/train_map40b/diag_r5_first_seat/out/eval-4.jsonl.gz'

    def setUp(self):
        self.db = M.CardDB.default()
        if not self.db.types:
            self.skipTest('カード DB がない')

    def test_r6_replay_move_117(self):
        if not self.VIEW.is_file():
            self.skipTest('実データがない')
        g, = M.load_games(self.VIEW, self.db)
        f = {x.step_index + 1: x for x in M.audit_game(g, self.db)[0]}
        x = f[117]  # アリーナの表示は 1 始まり
        self.assertEqual((x.category, x.code, x.target, x.turn, x.deck), ('dp_sp_waste', IMPERM, '墓守の監視者', 2, 'Map40B'))
        self.assertEqual((f[121].category, f[121].code, f[121].mode), ('dp_sp_early', SURPRISE, 'special_summon'))  # 122 手目で特殊召喚を選んでいる
        self.assertNotIn(128, f)  # ウリアへの虹光は正しい妨害

    def test_r5_second_imperm_for_another_column(self):
        """2 枚目の無限泡影は、P ゾーンの『ハット』と同じ縦列を止めている。"""
        p = self.DIAG.with_name('eval-0.jsonl.gz')
        if not p.is_file():
            self.skipTest('実データがない')
        g = next(g for g in M.load_games(p, self.db) if g.name == '20261317-clown-36-198636311')
        self.assertEqual((g.steps[29].code, g.steps[29].spec, g.steps[29].chain[-1].code), (IMPERM, 's1', IMPERM))
        self.assertNotIn(29, [f.step_index for f in M.audit_game(g, self.db)[0]])

    def test_real_card_texts(self):
        self.assertTrue(self.db.is_link_negator(INFINITY, 0, 'm6'))
        self.assertTrue(self.db.may_resist(WILDMAN))
        self.assertFalse(self.db.may_resist(70405001))  # カオス・ソルジャーは、対象に取る効果なら受ける
        self.assertTrue(self.db.is_modal(SURPRISE))
        self.assertFalse(self.db.is_link_negator(ZAREN, S + 1, 'm1'))
        self.assertFalse(self.db.is_link_negator(GAMMA, S, 'h1'))
        for c, effects in M.LINK_NEGATORS.items():  # 表のカードは文面からも見つかる
            self.assertIsNotNone(self.db._parse_link_negation(c), self.db.name(c))

    def test_hand_only_cards_match_the_text(self):
        for c in M.HAND_ONLY:
            self.assertTrue(self.db.hand_only(c), self.db.name(c))
        for name in ('幽鬼うさぎ', '黒き森のウィッチ', 'アルバスの落胤', '虹光の宣告者'):  # 場でも働く
            code = next(c for c, n in self.db.names.items() if n == name)
            self.assertFalse(self.db.hand_only(code), name)

    def test_listed_codes_exist(self):
        for table in (M.FIELD_NEGATORS, M.DODGES):
            for code, name in table.items():
                self.assertEqual(self.db.names.get(code), name)
        for code, effects in M.LINK_NEGATORS.items():
            self.assertIn('無効', self.db.desc[code])
            for e in effects or ():
                self.assertIn('無効', self.db.strs[code][e - S])

    def test_recorded_games_never_flag_a_live_response(self):
        """実際の 128 局で、検出した手に許可条件（相手リンク・回避札）が混ざっていない。"""
        if not self.DIAG.is_file():
            self.skipTest('実データがない')
        n = 0
        for g in M.load_games(self.DIAG, self.db):
            by = {s.index: s for s in g.steps}
            for f in M.audit_game(g, self.db)[0]:
                n += 1
                ch = by[f.step_index].chain
                if f.category in ('self_negate', 'unnecessary_stack'):
                    self.assertEqual(ch[-1].player, f.player)
                if f.category == 'unnecessary_stack':
                    self.assertFalse(any(self.db.is_dodge(x.code) for x in ch))
                if f.category == 'dp_sp_waste':
                    self.assertEqual((ch, by[f.step_index].phase in (1, 2)), ([], True))
        self.assertGreater(n, 0)


if __name__ == '__main__':
    unittest.main()
