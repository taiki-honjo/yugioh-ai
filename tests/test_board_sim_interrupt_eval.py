"""Tests for scripts/board_sim_interrupt_eval.py（誘発を撃たれた後の立て直しの評価）。通信・bwrap・Docker・本物のエンジンは使わない。

隔離の中で動く 3 本のスクリプト（interrupt_scan・search・replay）は、純 JS の偽エンジン（場面のグラフ）を読み込ませて、本物の Node.js で動かす。"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
import board_sim_interrupt_eval as E  # noqa: E402

C, D, M, S = E.C, E.D, E.M, E.S
VERSION = '20261231-9312ea5b'
A, B, GOAL, OTHER = 501, 502, 601, 602   # 初手、山札、目標、別の EX モンスター
ASH, VEILER, DROLL = (C.TRAPS[k].code for k in ('ash', 'veiler', 'droll'))
LEDGER = [[c, 0, 0x21, f'カード{c}', 1] for c in (A, B, GOAL, OTHER)] + [[t.code, 0, 0x21, t.name, 1] for t in C.TRAPS.values()] + \
    [[c, 0, 0x21, f'相手{c}', 1] for c in (C.DRIVER, *C.SYNCHROS)]
HAND, MZONE, GRAVE = 2, 4, 16


def card(code, controller, location, sequence=0):
    return struct.pack('<IBBB', code, controller, location, sequence)


def idle(*codes):
    """効果の発動だけが並ぶメインフェイズの問い合わせ。i 番目の発動は i<<16|5、ターン終了は 7。"""
    rows = b''.join(card(c, 0, HAND, i) + struct.pack('<I', 0) for i, c in enumerate(codes))
    return (bytes([11, 0, 0, 0, 0, 0, 0, len(codes)]) + rows + bytes([0, 1, 0])).hex()


def chain(player, code, description=0, forced=0):
    return (bytes([16, player, 1, *[0] * 9, 0, forced]) + card(code, player, HAND) + b'\0' + struct.pack('<I', description)).hex()


def select(player, *cards, low=1, high=1):
    return (bytes([15, player, 0, low, high, len(cards)]) + b''.join(card(*c) + b'\0' for c in cards)).hex()


def unselect(player, *cards):
    return (bytes([26, player, 0, 0, 1, 5, len(cards)]) + b''.join(card(*c) + b'\0' for c in cards) + b'\0').hex()


def effect_yes_no(player, code):
    return (bytes([12, player]) + card(code, player, MZONE) + bytes(5)).hex()


def node(prompt, after=None, field=(), search=None):
    """場面。after は 応答 → 次の場面。search は、ここから探索を始めたときの報告。"""
    return {'prompt': prompt, 'next': {json.dumps(k, separators=(',', ':')) if isinstance(k, int) else k: v for k, v in (after or {}).items()},
            'field': list(field), 'search': search}


def found(*answers):
    return 'stopped=goal goal_nodes=1 nodes=5\n0 | ' + (' '.join(f'i:{a}' for a in answers) or '-') + ' | x'


NONE, TIME = 'stopped=complete nodes=3', 'stopped=time nodes=3'
# 手順: A を発動（5）→ B を発動（5）→ ターン終了（7）。うららは A と B に 1 回ずつ撃て、A なら探索で立て直せ、B なら届かない
GAME = {
    'start': {'0': 'm0', str(ASH): 'm0a', str(VEILER): 'm0v', str(DROLL): 'm0'},
    'nodes': {
        'm0': node(idle(A), {5: 'm1'}), 'm1': node(idle(B), {5: 'm2'}), 'm2': node(idle(), {7: 'end'}, [GOAL]), 'end': node(None, field=[GOAL]),
        'm0a': node(idle(A), {5: 'a1'}), 'a1': node(chain(1, ASH), {-1: 'm1a', 0: 'r1'}),
        'm1a': node(idle(B), {5: 'a2'}), 'a2': node(chain(1, ASH), {-1: 'm2', 0: 'r2'}),
        'r1': node(idle(OTHER), {5: 'm2'}, search=found(5, 7)), 'r2': node(idle(), {7: 'dead'}, search=NONE), 'dead': node(None, field=[OTHER]),
        # ヴェーラーは対象が 2 体。1 体目なら元の手順のまま届き、2 体目は探索でも届かない。撃った後に自分のチェーンの機会がある
        'm0v': node(idle(A), {5: 'v1'}), 'v1': node(chain(1, VEILER, 9), {-1: 'm1', 0: 'v2'}),
        'v2': node(select(1, (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1)), {'[1,0]': 'v3', '[1,1]': 'v4'}),
        'v3': node(chain(0, B), {-1: 'm1', 0: 'dead'}), 'v4': node(chain(0, B), {-1: 'r2'}, search=NONE),
    }}

FAKE_ENGINE = r"""
export default async ({ wasmBinary }) => {
  const plan = JSON.parse(new TextDecoder().decode(wasmBinary)), names = Object.keys(plan.nodes), codes = [], HEAPU8 = new Uint8Array(1 << 23);
  const view = new DataView(HEAPU8.buffer), text = (s) => new TextEncoder().encode(s);
  let top = 8, report = '', at = null;
  const node = (state) => plan.nodes[names[view.getUint32(state, true)]];
  const respond = (state, answer) => {
    const next = node(state).next[JSON.stringify(answer)];
    if (next === undefined) return 0;
    view.setUint32(state, names.indexOf(next), true);
    return 1;
  };
  return {
    HEAPU8, UTF8ToString: (p) => new TextDecoder().decode(HEAPU8.subarray(p, HEAPU8.indexOf(0, p))), _free() {},
    _malloc(size) { const p = top; top += (size + 7) & ~7; return p; },
    _se_defs_load: () => 11, _se_state_size: () => 64, _se_set_random_first() {}, _se_set_halt_turn_end() {}, _se_run() {},
    _se_defs_find: (defs, code) => { if (!codes.includes(code)) codes.push(code); return codes.indexOf(code); },
    _se_init: (defs, state, lp, seed, ...a) => {
      const sizes = [1, 3, 5, 7, 9, 11].map((i) => a[i]);
      if (sizes.slice(3).join() !== '55,5,15') throw new Error(`相手の枚数: ${sizes}`);
      view.setUint32(state, names.indexOf(plan.start[codes[view.getUint16(a[8], true)]]), true);
      return 1;
    },
    _se_prompt: (defs, state, out) => { const hex = node(state).prompt; if (!hex) return 0; const raw = Buffer.from(hex, 'hex'); HEAPU8.set(raw, out); return raw.length; },
    _se_respond_int: (defs, state, v) => respond(state, v),
    _se_respond_bytes: (defs, state, p, n) => respond(state, [...HEAPU8.slice(p, p + n)]),
    _se_query: (defs, state, player, location, out) => {
      if (player !== 0 || location !== 4) return 0;
      node(state).field.forEach((code, i) => [16, 3, code, (1 << 24) | (i << 16) | (4 << 8)].forEach((v, k) => view.setUint32(out + i * 16 + k * 4, v, true)));
      return node(state).field.length * 16;
    },
    _sew_search_begin: (defs, state) => { at = node(state); return 100; }, _sew_search_guide() {}, _se_search_end() {},
    _sew_search_continue: () => { if (!at.search) throw new Error('ここから探索してはいけない'); report = at.search; return text(report).length; },
    _se_search_report: (run, p) => { const raw = text(report); HEAPU8.set(raw, p); HEAPU8[p + raw.length] = 0; },
  };
};
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.node = shutil.which('node')
        self.assertTrue(self.node, 'Node.js が要ります')
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'report.json'
        self.route = self.root / 'r.json'
        self.commands, self.scripts = [], []
        self.install(GAME)
        real = D.run_limited

        def direct(command, data, timeout, limits, extra_env):
            """bwrap の代わり。隔離の前置きを外し、別の名前空間に見える環境変数で Node.js を動かす。"""
            self.assertEqual(command[:2], ['box', '--'])
            self.assertEqual(extra_env, {'BOARD_SIM_HOST_NET_NS': os.readlink('/proc/self/ns/net')})
            self.commands.append(command)
            self.scripts.append(Path(command[-2]).name)
            return real(command[2:], data, timeout, limits, {'BOARD_SIM_HOST_NET_NS': 'net:[1]'})
        for patch in (mock.patch.object(D, 'find_cdb', return_value=None), mock.patch.object(D, 'find_sandbox', return_value=['box', '--']),
                      mock.patch.object(D, 'run_limited', side_effect=direct), mock.patch.object(D, 'download', side_effect=AssertionError('通信してはいけない'))):
            patch.start()
            self.addCleanup(patch.stop)

    def install(self, game, ledger=LEDGER):
        """偽エンジンを、SHA-256 を登録した版として置き、手順の JSON を作り直す。"""
        folder = self.root / 'engine' / VERSION
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in (('search_engine.mjs', FAKE_ENGINE), ('search_engine.wasm', json.dumps(game)), ('defs.bin', 'defs'), ('cards.json', json.dumps(ledger))):
            (folder / name).write_text(text, encoding='utf-8')
        digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        patch = mock.patch.dict(D.ENGINE_SHA256, {VERSION: digests})
        patch.start()
        self.addCleanup(patch.stop)

    def write_route(self, route=(5, 5, 7), goal=(GOAL,), path=None, **change):
        """偽エンジンの盤面に合わせた board-sim-decode/1。"""
        cards = D.Cards(None, LEDGER)
        share = {'engine_version': VERSION, 'memo': '', 'main': [A, B, *[B] * 2], 'extra': [GOAL, OTHER], 'hand': [A],
                 'goal': {'field': list(goal), 'hand': [], 'grave': [], 'removed': []}, 'zones': None, 'route': list(route)}
        empty = {k: '' for k in D.LOCATIONS.values()}

        def board(name):
            raw = b''.join(struct.pack('<IIII', 16, 3, c, 1 << 24 | i << 16 | 4 << 8) for i, c in enumerate(GAME['nodes'][name]['field']))
            return [{**empty, 'mzone': raw.hex()}, empty]
        names = ('m0', 'm1', 'm2', 'end')
        steps = [{'prompt': GAME['nodes'][a]['prompt'], 'accepted': True, 'effects': [], 'board': board(b)} for a, b in zip(names, names[1:])]
        result = D.describe_trace([5, 5, 7], {'initial': board('m0'), 'steps': steps, 'next_prompt': None}, cards)
        data = D.to_json(share, {**result, 'goal_reached': True}, cards, [])
        path = path or self.route
        path.write_text(json.dumps({**data, **change}, ensure_ascii=False), encoding='utf-8')
        return path

    def run_cli(self, *argv, routes=None):
        out, err = io.StringIO(), io.StringIO()
        routes = routes or [self.write_route()]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = E.main([*map(str, routes), '--engine-dir', str(self.root / 'engine'), '--offline', '--timeout', '5', *map(str, argv)])
        self.text, self.err = out.getvalue(), err.getvalue()
        return code

    def report(self, *argv, code=0, **more):
        self.out.unlink(missing_ok=True)
        self.assertEqual(self.run_cli('--out', self.out, *argv, **more), code, self.err + self.text)
        return json.loads(self.out.read_text(encoding='utf-8'))


class EvaluateTest(Base):
    def test_each_window_is_fired_once_and_searched(self):
        report = self.report('--traps', 'ash')
        ash = report['routes'][0]['traps']['ash']
        self.assertEqual((ash['status'], ash['windows_total'], ash['windows_tested'], ash['counts']['recovered'], ash['counts']['not_found'], ash['not_found_proven'], ash['recovery_rate']),
                         ('not_found', 2, 2, 1, 1, 1, 0.5))
        self.assertEqual([(w['index'], w['at'], w['step'], w['status']) for w in ash['windows']], [(1, 1, 1, 'recovered'), (2, 2, 2, 'not_found')])
        self.assertEqual((ash['worst_window']['index'], ash['worst_window']['step']), (2, 2))
        first = ash['windows'][0]['variants'][0]
        # 相手の発動（0）を含む全応答と、自分の応答だけの列。応答の番号は元と同じまま通るので探索しないが、発動するカードが違うので「元の手順のまま」ではない
        self.assertEqual((first['method'], first['answers'], first['responses'], first['prefix']), ('reused', [5, 7], [5, 0, 5, 7], [5, 0]))
        self.assertEqual(ash['recovered_by_original'], 0)
        self.assertEqual(first['steps'][0], '灰流うららの効果を発動')
        self.assertEqual(report['settings']['traps'], ['ash'])
        self.assertIn('手順2', self.text)

    def test_search_is_used_when_the_original_route_fails(self):
        game = json.loads(json.dumps(GAME))
        game['nodes']['r1'] = node(idle(B, OTHER), {5: 'r2', 65541: 'm2'}, search=found(65541, 7))
        self.install(game)
        first = self.report('--traps', 'ash')['routes'][0]['traps']['ash']['windows'][0]['variants'][0]
        self.assertEqual((first['status'], first['method'], first['answers']), ('recovered', 'search', [65541, 7]))

    def test_unverified_search_result_is_an_error(self):
        for answers in ((5, 7), (9,)):  # 再生しても目標に届かない、受け付けられない
            game = json.loads(json.dumps(GAME))
            game['nodes']['r1'] = node(idle(B), {5: 'r2'}, search=found(*answers))
            self.install(game)
            ash = self.report('--traps', 'ash', code=1)['routes'][0]['traps']['ash']
            self.assertEqual((ash['status'], ash['counts']['error']), ('error', 1))
            self.assertIn('検証に通りません', self.text)

    def test_timeout_is_not_a_failure(self):
        game = json.loads(json.dumps(GAME))
        game['nodes']['r2']['search'] = TIME
        self.install(game)
        ash = self.report('--traps', 'ash', '--timeout', '0.3')['routes'][0]['traps']['ash']
        self.assertEqual((ash['status'], ash['counts']['timeout'], ash['counts']['not_found']), ('timeout', 1, 0))

    def test_worst_target_decides(self):
        veiler = self.report('--traps', 'veiler')['routes'][0]['traps']['veiler']
        window, = veiler['windows']
        self.assertEqual([(v['status'], v['choices'], v['chain_chance']) for v in window['variants']],
                         [('recovered', f'カード{OTHER}（メインモンスターゾーン1）', True), ('not_found', f'カード{GOAL}（メインモンスターゾーン2）', True)])
        self.assertEqual((window['status'], window['variants'][0]['answers'], window['variants'][0]['method']), ('not_found', [-1, 5, 7], 'original'))

    def test_no_window(self):
        droll = self.report('--traps', 'droll')['routes'][0]['traps']['droll']
        self.assertEqual((droll['status'], droll['recovery_rate'], droll['worst_window']), ('no_window', None, None))
        self.assertIn('窓なし', self.text)
        self.assertNotIn('board_sim_search.mjs', self.scripts)

    def test_opponent_choice_inside_the_recovery_is_checked(self):
        """自分のチェーンの後に相手が選ぶなら、どれを選ばれても届く手順だけを立て直しとする。"""
        for second, want in (('m2', 'recovered'), ('r2', 'not_found')):
            game = json.loads(json.dumps(GAME))
            game['nodes'].update({
                'r1': node(chain(0, B), {-1: 'x', 0: 'x'}, search=found(0, 7)),
                'x': node(select(1, (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1)), {'[1,0]': 'm2', '[1,1]': second})})
            game['nodes']['m2']['search'] = found(7)
            self.install(game)
            first = self.report('--traps', 'ash')['routes'][0]['traps']['ash']['windows'][0]
            self.assertEqual(first['status'], want)
            if want == 'recovered':
                self.assertEqual(len(first['variants'][0]['outcomes']), 2)
            else:  # 見つけた手順が、相手の選択によっては届かないだけ。エラーでも、証明済みでもない
                self.assertEqual((first['variants'][0]['reason'], first['variants'][0]['proven']), ('opponent_dependent', False))

    def first_window(self, *argv, code=0, route=(5, 5, 7), **nodes):
        """GAME の場面を差し替えて評価した、最初の窓の結果。"""
        game = json.loads(json.dumps(GAME))
        game['nodes'].update(nodes)
        self.install(game)
        self.trap = self.report('--traps', 'ash', '--windows', 'all', *argv, code=code, routes=[self.write_route(route=route)])['routes'][0]['traps']['ash']
        return self.trap['windows'][0]

    def test_goal_before_the_interruption_resolves_is_not_recovery(self):
        """妨害の処理が残っている間だけ目標を満たす盤面は、空の手順が見つかっても立て直しにしない。"""
        lost = node(idle(), {7: 'dead'}, [OTHER], search=NONE)
        for prompt, decline in ((chain(0, B), -1), (effect_yes_no(0, B), 0), (select(0, (B, 0, HAND)), None)):
            window = self.first_window(code=1, r1=node(prompt, {decline: 'lost'} if decline is not None else {}, [GOAL], search=found()), lost=lost)
            self.assertEqual((window['status'], self.trap['recovery_rate']), ('error', 0.0))
            self.assertIn('検証に通りません', window['variants'][0]['error'])

    def test_goal_after_the_interruption_resolves_is_recovery(self):
        window = self.first_window(r1=node(chain(0, B), {-1: 'kept'}, search=found()), kept=node(effect_yes_no(0, B), {0: 'm2'}))
        row, = window['variants']
        self.assertEqual((row['status'], row['method'], row['answers'], row['responses']), ('recovered', 'search', [-1, 0], [5, 0, -1, 0]))

    def test_replay_needs_a_settled_board(self):
        game = json.loads(json.dumps(GAME))
        for prompt, ok in ((chain(0, B), False), (effect_yes_no(0, B), False), (chain(1, ASH), False), (idle(), True), (None, True)):
            game['nodes']['r1'] = node(prompt, field=[GOAL])
            self.install(game)
            ctx = S.Context(self.root / 'engine' / VERSION, VERSION, D.Cards(None, LEDGER), S.DEFAULT_BUDGET)
            share = E.route_share(json.loads(self.write_route().read_text(encoding='utf-8')), 'x')
            with contextlib.nullcontext() if ok else self.assertRaisesRegex(D.RouteError, '処理が残っている'):
                E.replay(share, ctx, [5, 0], {'hand': [ASH]})

    def test_windows_after_the_last_response(self):
        """最後の応答の直後（自分のチェーン確認を挟んだ後や、エンドフェイズも含む）に開く窓も撃つ。"""
        last = node(chain(1, ASH), {-1: 'm2', 0: 'r2'})
        for more in ({'m1a': node(idle(B), {5: 'a2'}), 'a2': last}, {'m1a': node(idle(B), {5: 'own'}), 'own': node(chain(0, A), {-1: 'a2'}), 'a2': last}):
            self.first_window(route=(5, 5), **more)
            self.assertEqual([(w['index'], w['at'], w['step'], w['status']) for w in self.trap['windows']], [(1, 1, 1, 'recovered'), (2, 2, 2, 'not_found')])
        # ターン終了後に撃たれても、目標を満たしたままなら立て直し。崩れたなら、証明済みの「見つからず」
        for after, want in (('end', ('recovered', 'original', [], False)), ('dead', ('not_found', None, None, True))):
            self.first_window(a2=node(idle(), {7: 'e'}, [GOAL]), e=node(chain(1, ASH), {-1: 'end', 0: after}, [GOAL]))
            window = self.trap['windows'][1]
            row, = window['variants']
            self.assertEqual((window['at'], row['status'], row['method'], row.get('answers'), row['proven']), (3, *want))

    def test_unfinished_route_is_reported(self):
        """手順がカードを選ぶ途中で終わるなら、窓を黙って落とさずにエラーにする。"""
        self.install({**GAME, 'nodes': {**GAME['nodes'], 'm1a': node(idle(B), {5: 'pick'}), 'pick': node(select(0, (B, 0, HAND)))}})
        ash = self.report('--traps', 'ash', code=1, routes=[self.write_route(route=(5, 5))])['routes'][0]['traps']['ash']
        self.assertEqual(ash['status'], 'error')
        self.assertIn('処理の途中', ash['error'])

    def test_original_means_the_same_actions(self):
        """応答の番号が同じでも、カード・効果・対象のどれかが違えば original と数えない。"""
        window = self.first_window(r1=node(idle(B), {5: 'm2'}))
        self.assertEqual((window['variants'][0]['method'], self.trap['recovered_by_original']), ('original', 1))
        other_effect = bytearray.fromhex(idle(B))
        other_effect[-7] = 1  # 説明番号（効果の区別）だけを変える
        for prompt in (idle(OTHER), other_effect.hex()):
            self.assertEqual(self.first_window(r1=node(prompt, {5: 'm2'}))['variants'][0]['method'], 'reused')
            self.assertEqual(self.trap['recovered_by_original'], 0)
        # 対象だけが違う: B の発動の後に、元は OTHER を、妨害の後は GOAL を選ぶ
        pick = {name: node(select(0, (code, 0, MZONE)), {'[1,0]': after}) for name, code, after in
                (('p0', OTHER, 'm2'), ('pa', OTHER, 'a2'), ('px', GOAL, 'm2'), ('py', OTHER, 'm2'))}
        for target, want in (('px', 'reused'), ('py', 'original')):
            window = self.first_window(route=(5, 5, [1, 0], 7), m1=node(idle(B), {5: 'p0'}), m1a=node(idle(B), {5: 'pa'}), r1=node(idle(B), {5: target}), **pick)
            self.assertEqual((window['variants'][0]['method'], self.trap['recovered_by_original']), (want, int(want == 'original')))

    def test_unproven_chain_line_is_kept(self):
        """チェーンせずに受けると対象によって届かないとき、チェーンする手順が時間切れなら、証明済みにしない。"""
        target = select(1, (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1))
        window = self.first_window('--timeout', '0.3', r1=node(chain(0, B), {-1: 'x', 0: 'm2'}, search=TIME), x=node(target, {'[1,0]': 'm1', '[1,1]': 'r2'}))
        self.assertEqual((window['status'], window['variants'][0]['proven'], self.trap['counts']['timeout']), ('timeout', False, 1))

    def test_goal_and_stage(self):
        goal = json.dumps({'field': [OTHER]})  # 偽エンジンの探索は元の目標の手順を返すので、窓 1 は検証で落ちて終了コード 1 になる
        self.assertEqual(self.report('--traps', 'ash', '--goal', goal, code=1)['routes'][0]['goal']['field'], [f'カード{OTHER}'])
        with mock.patch.dict(E.K.CONFIGS, {'x': mock.Mock(goals=(E.K.Goal('mine', '', (OTHER,)),)), 'y': mock.Mock(goals=(E.K.Goal('mine', '', (GOAL,)),))}):
            for name, config in E.K.CONFIGS.items():
                if name in ('x', 'y'):
                    config.name = name
            self.assertEqual(self.report('--traps', 'ash', '--stage', 'x:mine', code=1)['routes'][0]['goal']['field'], [f'カード{OTHER}'])
            self.assertEqual(self.run_cli('--stage', 'mine'), 2)
            self.assertIn('設定によって', self.err)
        self.assertEqual(E.stage_goal('core')[0], E.K.SACRED_BEASTS_GOALS[0].share())
        self.assertEqual(self.run_cli('--stage', 'none'), 2)
        self.assertEqual(self.run_cli('--stage', 'core'), 2)  # このデッキには無いカード
        for bad in ('{', '[]', '{}', '{"field": ["x"]}', '{"deck": [1]}', '{"field": [1], "zones": [1, 2]}'):
            with self.assertRaises(SystemExit, msg=bad):
                self.run_cli('--goal', bad)

    def test_broken_route_does_not_stop_the_others(self):
        bad = self.write_route(route=(5, 9, 7), path=self.root / 'bad.json')
        report = self.report('--traps', 'ash', '--jobs', '2', code=1, routes=[bad, self.write_route()])
        self.assertEqual([r['status'] for r in report['routes']], ['failed', 'evaluated'])
        self.assertIn('★調べられませんでした', self.text)


class SafetyTest(Base):
    def test_sandbox_is_required(self):
        with mock.patch.object(D, 'find_sandbox', return_value=None):
            self.assertEqual(self.run_cli('--out', self.out), 3)
        self.assertEqual((self.commands, self.out.exists()), ([], False))
        with self.assertRaises(SystemExit):
            self.run_cli('--allow-unisolated-replay')

    def test_node_is_restricted(self):
        self.run_cli('--traps', 'ash')
        self.assertEqual(set(self.scripts), {'board_sim_replay.mjs', 'board_sim_interrupt_scan.mjs', 'board_sim_search.mjs'})
        for command in self.commands:
            self.assertIn('--permission', command)
            self.assertFalse([a for a in command if 'write' in a or 'child' in a or 'worker' in a])
            self.assertNotIn(str(self.root / 'engine'), ' '.join(command))

    def test_scripts_refuse_the_host_network(self):
        for env in ({}, {'BOARD_SIM_HOST_NET_NS': os.readlink('/proc/self/ns/net')}):
            done = subprocess.run([self.node, str(E.SCAN), str(self.root / 'engine' / VERSION)], input=b'{}', capture_output=True, timeout=60, env={'PATH': os.environ['PATH'], **env})
            self.assertNotEqual(done.returncode, 0)
            self.assertIn('隔離を確認できません', done.stderr.decode())

    def test_host_namespace_is_validated(self):
        """ホスト側の値の形が違えば、3 本とも動かない。妨害ありの再生は、値が無くても動かない。"""
        def start(script, env, payload):
            done = subprocess.run([self.node, str(script), str(self.root / 'engine' / VERSION)], input=json.dumps(payload).encode(), capture_output=True, timeout=60,
                                  env={'PATH': os.environ['PATH'], **env})
            return done.returncode, done.stderr.decode()
        plain = {'deck': [B], 'hand': [A], 'extra': [], 'route': []}
        for value in ('', 'x', '1', 'net:[]', 'net:[1]x', ' net:[1]', 'mnt:[1]'):
            for script in (E.SCAN, S.SEARCH, D.REPLAY):
                code, err = start(script, {'BOARD_SIM_HOST_NET_NS': value}, plain)
                self.assertNotEqual(code, 0, (script.name, value))
                self.assertIn('隔離を確認できません', err)
        for more in ({'opponent': {'hand': [ASH]}}, {'prefix': []}):
            code, err = start(D.REPLAY, {}, {**plain, **more})
            self.assertNotEqual(code, 0)
            self.assertIn('BOARD_SIM_HOST_NET_NS', err)
        self.install({**GAME, 'start': {**GAME['start'], '0': 'm0'}})
        self.assertEqual(start(D.REPLAY, {}, plain)[0], 0)  # 妨害の無い再生は、これまでどおり隔離なしの指定でも動く
        self.assertEqual(start(D.REPLAY, {'BOARD_SIM_HOST_NET_NS': 'net:[1]'}, {**plain, 'opponent': {'hand': [ASH]}})[0], 0)

    def test_engine_digest(self):
        (self.root / 'engine' / VERSION / 'search_engine.wasm').write_text('tampered')
        self.assertEqual(self.run_cli(), 3)
        self.assertIn('SHA-256', self.err)
        self.assertEqual(self.run_cli(routes=[self.write_route(engine_version='20990101-00000000')]), 3)
        self.assertEqual(self.commands, [])

    def test_output_is_protected(self):
        self.out.write_text('old')
        self.assertEqual(self.run_cli('--out', self.out), 2)
        self.assertEqual(self.out.read_text(), 'old')
        (self.root / 'link').symlink_to(self.root)
        self.assertEqual(self.run_cli('--out', self.root / 'link' / 'x.json'), 2)
        self.assertEqual(self.run_cli('--out', f'{self.root}/../x.json'), 2)
        self.assertEqual(self.commands, [])

    def test_interrupt_writes_nothing(self):
        with mock.patch.object(E, 'evaluate', side_effect=KeyboardInterrupt):
            self.assertEqual(self.run_cli('--out', self.out), 130)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob('.board-sim-*')))

    def test_bad_input(self):
        text = self.root / 'bad.json'
        text.write_text('{}')
        self.assertEqual(self.run_cli(routes=[text]), 2)
        self.assertEqual(self.run_cli(routes=[self.write_route(), self.write_route(path=self.root / 'o.json', engine_version='20261229-e1b38a13')]), 2)
        for argv in (('--traps', 'x'), ('--timeout', '0'), ('--max-windows', '-1'), ('--jobs', '99'), ('--goal', '{"field":[1]}', '--stage', 'core')):
            with self.assertRaises(SystemExit):
                self.run_cli(*argv)
        self.install(GAME, [(*row[:4], 0) if row[0] == ASH else row for row in LEDGER])
        self.assertEqual(self.run_cli('--traps', 'ash'), 3)
        self.assertIn('灰流うらら', self.err)

    def test_script_constants(self):
        script = E.SCAN.read_text(encoding='utf-8')
        self.assertIn(f'const DUMMY_DECK = {D.DUMMY_DECK};', script)
        self.assertIn(f'const MAX_RESPONSES = {D.MAX_RESPONSES};', script)


class ScanTest(Base):
    def scan(self, mode, *cases, game=None, route=(5, 5, 7)):
        if game:
            self.install(game)
        cards = D.Cards(None, LEDGER)
        ctx = S.Context(self.root / 'engine' / VERSION, VERSION, cards, S.DEFAULT_BUDGET)
        share = {'main': [A, B], 'extra': [GOAL], 'hand': [A], 'route': list(route)}
        return E.scan(share, ctx, mode, [{'opponent': {'hand': [ASH]}, 'code': ASH, **c} for c in cases], **({} if mode == 'check' else {'route': list(route)}))

    def test_opponent_policy(self):
        """相手自身のカードは上限まで、墓地の同名も位置ごとに全通り、選択肢は全通り、置き場所は最初の空き。"""
        def after(prompt, **answers):
            game = json.loads(json.dumps(GAME))
            game['nodes']['r1'] = node(prompt, {k: 'm1' for k in answers.pop('ok')})
            return [v['prefix'][2:] for v in self.scan('fire', {'window': 0}, game=game)[0].get('variants', [])]
        self.assertEqual(after(select(1, (ASH, 1, 64), (ASH, 1, 64, 1), high=5), ok=['[2,0,1]']), [[[2, 0, 1]]])
        self.assertEqual(after(unselect(1, (ASH, 1, 64), (ASH, 1, 64, 1)), ok=['[1,0]']), [[[1, 0]]])
        self.assertEqual(after(select(1, (OTHER, 0, GRAVE), (OTHER, 0, GRAVE, 1), (GOAL, 0, GRAVE, 2)), ok=['[1,0]', '[1,1]', '[1,2]']), [[[1, 0]], [[1, 1]], [[1, 2]]])
        self.assertEqual(after((bytes([14, 1, 2]) + bytes(8)).hex(), ok=[0, 1]), [[0], [1]])
        self.assertEqual(after((bytes([18, 1, 1]) + struct.pack('<I', 0xffffffe1)).hex(), ok=['[1,4,1]']), [[[1, 4, 1]]])
        self.assertEqual(after((bytes([18, 1, 1]) + struct.pack('<I', 0xffe0ffff)).hex(), ok=['[0,4,0]']), [[[0, 4, 0]]])  # 自分の場に出すトークン
        self.assertEqual(after((bytes([19, 1]) + struct.pack('<IB', ASH, 4)).hex(), ok=[4]), [[4]])
        self.assertEqual(after((bytes([13, 1]) + bytes(4)).hex(), ok=[1]), [[1]])
        self.assertEqual(after(chain(1, OTHER, forced=1), ok=[0]), [[0]])
        self.assertEqual(after((bytes([12, 1]) + card(OTHER, 1, MZONE) + bytes(5)).hex(), ok=[0, 1]), [[0]])  # 任意の誘発効果は使わない（探索中のエンジンと同じ）

    def test_failures_are_reported(self):
        self.assertIn('窓がありません', self.scan('fire', {'window': 5})[0]['failed'])
        game = json.loads(json.dumps(GAME))
        game['nodes']['r1'] = node((bytes([23, 0, 1]) + bytes(20)).hex())
        self.assertIn('対応していない', self.scan('fire', {'window': 0}, game=game)[0]['failed'])
        self.install(GAME)
        self.assertIn('応答 1', self.scan('windows', {}, route=(5, 9))[0]['error'])
        game['nodes']['r1'] = node(select(1, (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1)), {'[1,0]': 'm2', '[1,1]': 'dead'})
        half, = self.scan('check', {'prefix': [5, 0], 'answers': [7]}, game=game)
        self.assertEqual((half['ok'], half['dependent'], len(half['routes'])), (False, True, 1))  # 2 つ目の選択でだけ、応答が通らない
        # 片方が目標未達で、もう片方が拒否される場合は opponent_dependent にしない（Missed）
        # 逆に片方が目標到達し、もう片方で必須選択（settle 失敗）が残る場合は error でなく opponent_dependent
        settle_game = json.loads(json.dumps(GAME))
        settle_game['nodes'].update(r1=node(select(1, (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1)), {'[1,0]': 'ok_end', '[1,1]': 'need_pick'}),
                                    ok_end=node(idle(A), {7: 'done'}), need_pick=node(select(0, (A, 0, HAND)), {}), done=node(None, {}, [GOAL]))
        half_settle, = self.scan('check', {'prefix': [5, 0], 'answers': [7]}, game=settle_game)
        self.assertEqual((half_settle['ok'], half_settle['dependent'], len(half_settle['routes'])), (False, True, 1))
        self.install(GAME)
        bad, good = self.scan('check', {'prefix': [5, 0], 'answers': [5, 8]}, {'prefix': [5, 0], 'answers': [5, 7]})
        self.assertFalse(bad['dependent'])
        self.assertEqual((bad['ok'], good['ok'], good['routes']), (False, True, [{'responses': [5, 0, 5, 7], 'answers': [5, 7]}]))

    def test_mandatory_opponent_selection_after_last_response_keeps_scanning(self):
        """最終応答の後に相手の必須カード選択を挟んでも、その先の発動窓を拾う。"""
        game = json.loads(json.dumps(GAME))
        game['nodes'].update(
            c1=node(chain(1, ASH), {-1: 'm1'}),
            m1=node(idle(A), {5: 'opp_pick'}),
            opp_pick=node(select(1, (ASH, 1, HAND)), {'[1,0]': 'after_pick'}),
            after_pick=node(chain(1, ASH), {-1: 'done'}),
            done=node(None, {}, [GOAL]),
        )
        got, = self.scan('windows', {}, route=[5, 5], game=game)
        self.assertEqual((got['error'], [w['at'] for w in got['windows']]), (None, [1, 2]))

    def test_branch_limit(self):
        game = json.loads(json.dumps(GAME))
        options = (bytes([14, 1, 9]) + bytes(36)).hex()
        game['nodes'].update(r1=node(options, {i: 'y' for i in range(9)}), y=node(options, {i: 'm1' for i in range(9)}))
        self.assertIn('多すぎます', self.scan('fire', {'window': 0}, game=game)[0]['failed'])

    def picks(self, **nodes):
        """うららの処理で相手が選ぶ組。→ (応答の一覧, 結果)"""
        result, = self.scan('fire', {'window': 0}, game={**GAME, 'nodes': {**GAME['nodes'], **nodes}})
        return [v['prefix'][2:] for v in result.get('variants', [])], result

    def test_every_number_of_cards_is_tried(self):
        """1〜2 枚のように幅のある選択は、合法な枚数の組を全部試す。"""
        cards = [(OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1), (A, 0, MZONE, 2)]

        def table(*answers):
            return {json.dumps(a, separators=(',', ':')): 'm1' for a in answers}
        singles, pairs, triple = [[1, 0], [1, 1], [1, 2]], [[2, 0, 1], [2, 0, 2], [2, 1, 2]], [[3, 0, 1, 2]]
        for low, high, want in ((1, 2, singles + pairs), (2, 2, pairs), (2, 3, pairs + triple), (0, 1, [[0], *singles]), (1, 9, singles + pairs + triple)):
            got, result = self.picks(r1=node(select(1, *cards, low=low, high=high), table(*want)))
            self.assertEqual(got, [[a] for a in want])
        choices = [[c['code'] for c in v['choices']] for v in result['variants']]
        self.assertEqual((choices[0], choices[3], choices[6]), ([OTHER], [OTHER, GOAL], [OTHER, GOAL, A]))
        # 墓地などの同名カードも候補位置ごとに区別してすべて試す
        want_gy = [[1, 0], [1, 1], [1, 2], [2, 0, 1], [2, 0, 2], [2, 1, 2]]
        self.assertEqual(self.picks(r1=node(select(1, (A, 0, GRAVE, 0), (A, 0, GRAVE, 1), (ASH, 1, GRAVE, 0), high=2), table(*want_gy)))[0],
                         [[a] for a in want_gy])

    def test_one_by_one_selection_can_stop_early(self):
        first, second = (OTHER, 0, MZONE, 0), (GOAL, 0, MZONE, 1)
        stop = bytearray.fromhex(unselect(1, second))
        stop[2] = 1  # ここで選び終えてもよい
        got, _ = self.picks(r1=node(unselect(1, first, second), {'[1,0]': 's', '[1,1]': 'm1'}), s=node(stop.hex(), {'[1,0]': 'm1', -1: 'm1'}))
        self.assertEqual(got, [[[1, 0], [1, 0]], [[1, 0], -1], [[1, 1]]])

    def test_too_many_selections_is_an_error(self):
        """組が上限を超えたら、途中までの組で結果を出さない。"""
        cards = [(A, 0, MZONE, i) for i in range(7)]
        got, result = self.picks(r1=node(select(1, *cards, high=7)))  # 127 通り
        self.assertEqual(got, [])
        self.assertIn('多すぎます', result['failed'])
        self.install({**GAME, 'nodes': {**GAME['nodes'], 'r1': node(select(1, *cards, high=7))}})
        ash = self.report('--traps', 'ash', code=1)['routes'][0]['traps']['ash']
        self.assertEqual((ash['windows'][0]['status'], ash['status']), ('error', 'error'))

    def test_bad_output(self):
        good = {'results': [{'windows': [{'at': 1, 'description': 0}], 'error': None}]}
        self.assertEqual(E.parse_scan(json.dumps(good).encode(), 'windows', 1), good['results'])
        fire = {'at': 0, 'fired': 1, 'variants': [{'prefix': [1], 'choices': [], 'ended': False, 'outcomes': []}]}
        E.parse_scan(json.dumps({'results': [fire]}).encode(), 'fire', 1)
        for mode, rows in (('windows', []), ('windows', [5]), ('windows', [{'windows': [{'at': -1, 'description': 0}], 'error': None}]), ('windows', [{'failed': 5}]),
                           ('fire', [{**fire, 'variants': []}]), ('fire', [{**fire, 'variants': [{'prefix': ['x']}]}]), ('check', [{'ok': True, 'dependent': False, 'error': None, 'routes': []}]),
                           ('check', [{'ok': True, 'dependent': False, 'error': None, 'routes': [[0]]}]),
                           ('check', [{'ok': True, 'dependent': False, 'error': None, 'routes': [{'answers': [], 'responses': [0] * (D.MAX_RESPONSES + 1)}]}])):
            with self.assertRaises(D.RouteError, msg=(mode, rows)):
                E.parse_scan(json.dumps({'results': rows}).encode(), mode, 1)
        for data in (b'', b'[]', b'\xff', b'[' * 200000):
            with self.assertRaises(D.RouteError):
                E.parse_scan(data, 'windows', 1)


class WindowTest(unittest.TestCase):
    def test_pick(self):
        windows = [{'step': s} for s in (0, 0, 1, 2, 2, 2, 3, 4, 5)]
        self.assertEqual(E.pick_windows(windows, 'all', 0), list(range(9)))
        self.assertEqual(E.pick_windows(windows, 'representative', 0), [0, 2, 3, 6, 7, 8])
        self.assertEqual(E.pick_windows(windows, 'representative', 3), [0, 3, 8])
        self.assertEqual(E.pick_windows(windows, 'all', 1), [0])
        self.assertEqual(E.pick_windows([], 'all', 3), [])
        for limit in range(1, 9):
            got = E.pick_windows(windows, 'all', limit)
            self.assertEqual((len(set(got)), got), (limit, sorted(got)))

    def test_worst(self):
        rows = [{'status': s, 'n': n} for n, s in enumerate(('recovered', 'timeout', 'not_found', 'not_found'))]
        self.assertEqual(E.worst(rows)['n'], 2)
        self.assertEqual(E.worst([*rows, {'status': 'error', 'n': 9}])['n'], 9)

    def test_worst_prefers_proven(self):
        rows = [{'status': 'timeout', 'proven': False}, {'status': 'not_found', 'proven': False}, {'status': 'not_found', 'proven': True}]
        self.assertIs(E.worst(rows), rows[2])  # 相手が選べる 1 つで届かないと証明できれば、十分

    def test_own_choices_are_aggregated(self):
        """チェーンする・しないの結果の全部の組み合わせ。未確定が 1 つでもあれば proven にしない。"""
        kinds = [('recovered', False), ('timeout', False), ('error', False), ('not_found', False), ('not_found', True)]
        for outcomes in (1, 2):
            variant = {'prefix': ['chain'], 'choices': [], 'ended': False, 'outcomes': [{'prefix': [i], 'choices': [], 'ended': False} for i in range(outcomes)]}
            for chained in kinds:
                for passed in kinds:
                    def solve(share, ctx, opponent, node, fired, rest):
                        # 2 つに分かれるときは、2 つ目だけを passed にする
                        status, proven = chained if node is variant else passed if node['prefix'] == [outcomes - 1] else kinds[0]
                        return {'prefix': node['prefix'], 'status': status, 'proven': proven, 'method': 'original' if node['prefix'] == [0] else 'search'}
                    with mock.patch.object(E, 'solve', solve):
                        row = E.solve_variant({}, None, {}, variant, 0, E.Rest([], []))
                    self.assertEqual((row['status'], row['proven']), min(chained, passed, key=kinds.index), (outcomes, chained, passed))
                    if outcomes == 2 and passed == kinds[0]:
                        self.assertEqual(row['method'], 'search')  # 片方だけ元の手順のままなら、original にしない

    def test_same_description_different_recorded_effect_is_reused(self):
        r1 = {'responses': [{'index': 0, 'candidates': {'player': 0}, 'action': {'type': 'activate', 'card': {'code': A, 'description': 0}}}],
              'steps': [{'responses': [0], 'effects': [{'code': A, 'number': 1, 'user': A}]}]}
        r2 = {'responses': r1['responses'], 'steps': [{'responses': [0], 'effects': [{'code': A, 'number': 2, 'user': A}]}]}
        cards = D.Cards(None, LEDGER)
        self.assertNotEqual(E.trace_actions(r1, 0, cards), E.trace_actions(r2, 0, cards))

    def test_trap_cards_fit(self):
        for trap in C.TRAPS.values():
            cards = E.opponent_cards(trap)
            self.assertEqual(cards['hand'], [trap.code])
            self.assertTrue(len(cards['deck']) <= 55 and len(cards['extra']) <= 15)


if __name__ == '__main__':
    unittest.main()
