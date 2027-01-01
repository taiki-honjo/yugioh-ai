"""Tests for scripts/board_sim_search.py（盤面シミュレーターの問題の自動探索）。標準ライブラリだけで動き、通信・bwrap・本物のエンジンは使わない。

DriverTest だけは Node.js を使い、board_sim_search.mjs に純 JS の偽エンジンを読み込ませて実際に動かす。"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
import board_sim_search as S  # noqa: E402
import tests.test_board_sim_decode as DT  # noqa: E402

D = S.D
SOLVED = D.decode_share(DT.SAMPLE)
VERSION = SOLVED['engine_version']
ROUTE = SOLVED['route']
PROBLEM = {**SOLVED, 'route': None}
URL = D.share_url(PROBLEM)
BLOBS = {name: name.encode() for name in D.ENGINE_FILES} | {'cards.json': json.dumps(DT.LEDGER).encode()}
DIGESTS = {name: hashlib.sha256(data).hexdigest() for name, data in BLOBS.items()}


def result(status='found', **more):
    """board_sim_search.mjs の出力。"""
    return {'status': status, 'reason': None, 'proven': False, 'routes': [ROUTE] if status == 'found' else [], 'nodes': 10, 'iterations': 1,
            'elapsed_ms': 5, 'plan': 'not_started', 'passes': [], **({'error': 'だめ'} if status == 'error' else {}), **more}


def question(name, stage='core', **more):
    row = {'schema': S.F.QUESTION_SCHEMA, 'id': name, 'hand_id': 1, 'key': 'k', 'stage': stage, 'reached_by_model': False, 'status': 'ready', 'out_of_scope_reasons': [],
           'hand': [{'code': c} for c in PROBLEM['hand']], 'goal': PROBLEM['goal'], 'zones': PROBLEM['zones'], 'engine_version': VERSION, 'url': URL}
    return {**row, **more}


OUT_OF_SCOPE = {'status': 'out_of_scope', 'out_of_scope_reasons': ['初手に、サイトが未対応のカードがあります'], 'url': None}


class Base(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine, self.out = self.root / 'engine', self.root / 'out'
        (self.engine / VERSION).mkdir(parents=True)
        for name, data in BLOBS.items():
            (self.engine / VERSION / name).write_bytes(data)
        self.answers, self.calls, self.trace = [], [], DT.TRACE
        which = shutil.which
        for patch in (mock.patch.dict(D.ENGINE_SHA256, {VERSION: DIGESTS}), mock.patch.object(D, 'find_cdb', return_value=None),
                      mock.patch.object(shutil, 'which', side_effect=lambda name: sys.executable if name == 'node' else which(name)),
                      mock.patch.object(D, 'find_sandbox', return_value=['box', '--']), mock.patch.object(D, 'run_limited', side_effect=self.engine_run),
                      mock.patch.object(D, 'download', side_effect=AssertionError('通信してはいけない'))):
            patch.start()
            self.addCleanup(patch.stop)

    def engine_run(self, command, data, timeout, limits, extra_env):
        """隔離プロセスの代わり。探索は answers を順に返し（無くなれば found）、再生は公開サンプルの記録を返す。"""
        staged = Path(command[-1])
        self.assertEqual(command[:2], ['box', '--'])
        self.assertEqual({p.name: p.read_bytes() for p in staged.iterdir()}, BLOBS)
        self.assertEqual(staged.stat().st_mode & 0o777, 0o700)
        if command[-2] == str(D.REPLAY):
            return 0, json.dumps(self.trace).encode(), b''
        self.calls.append({'command': command, 'input': json.loads(data), 'timeout': timeout, 'limits': limits, 'env': extra_env})
        answer = self.answers.pop(0) if self.answers else result()
        if isinstance(answer, BaseException):
            raise answer
        return answer if isinstance(answer, tuple) else (0, json.dumps(answer).encode(), b'')

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = S.main([*map(str, argv), '--engine-dir', str(self.engine), '--offline'])
        self.err = err.getvalue()
        return code, out.getvalue()

    def batch(self, *argv, rows=None):
        path = self.root / 'questions.jsonl'
        if rows is not None:
            path.write_text(S.F.dump_lines(rows), encoding='utf-8')
        return self.run_cli(path, '--out', self.out, *argv)[0]

    def rows(self, kind='result'):
        return [r for r in map(json.loads, (self.out / 'rows.jsonl').read_text(encoding='utf-8').splitlines()) if r['type'] == kind]

    def statuses(self):
        return {r['id']: r['status'] for r in self.rows()}

    def summary(self):
        return json.loads((self.out / 'summary.json').read_text(encoding='utf-8'))


class SingleTest(Base):
    def test_found_url_round_trips(self):
        for source in (URL, URL.partition('?')[2], URL + '#result', D.share_url(SOLVED)):  # 手順入りの URL は、手順を捨てて探し直す
            code, out = self.run_cli(source)
            got = json.loads(out)
            self.assertEqual((code, got['status'], got['question_url']), (0, 'found', URL))
            self.assertTrue(got['url'].endswith('#result'))
            self.assertEqual(D.decode_share(got['url']), SOLVED)
        call = self.calls[0]
        cards = D.Cards(None, DT.LEDGER)
        self.assertEqual({k: call['input'][k] for k in ('deck', 'hand', 'extra')}, {k: v for k, v in D.engine_input(PROBLEM, cards).items() if k != 'route'})
        self.assertEqual((call['input']['goal'], call['input']['zones'], call['input']['timeout_ms']), (PROBLEM['goal'], PROBLEM['zones'], 60000))
        self.assertEqual(call['input']['monsters'], sorted({c for c in PROBLEM['goal']['field'] if cards.types[c] & 1}))
        self.assertEqual((call['timeout'], call['limits']), (60 + S.GRACE, (S.MAX_STDOUT, D.MAX_STDERR)))

    def test_alt_art_in_single_url_goal(self):
        target = PROBLEM['goal']['field'][0]
        alt = target + 1
        ledger = [*DT.LEDGER, [alt, target, 0x4000021, '別イラスト', 1]]
        alt_field = [alt, *PROBLEM['goal']['field'][1:]]
        alt_problem = {**PROBLEM, 'goal': {**PROBLEM['goal'], 'field': alt_field}}
        alt_url = D.share_url(alt_problem, lambda c: target if c == alt else c)
        with mock.patch.object(D, 'parse_ledger', return_value=ledger):
            code, out = self.run_cli(alt_url)
        got = json.loads(out)
        self.assertEqual((code, got['status'], got['question_url']), (0, 'found', alt_url))
        self.assertEqual(D.decode_share(got['url'])['goal']['field'], alt_field)

    def test_other_outcomes(self):
        for answer, want in (
                (result('not_found', proven=True, reason='exhausted'), ('not_found', 'exhausted', True)),
                (result('timeout', reason='time'), ('timeout', 'time', False)),
                (subprocess.TimeoutExpired('node', 1), ('timeout', 'hard_timeout', False)),
                (result('error'), ('error', None, False))):
            self.answers = [answer]
            code, out = self.run_cli(URL)
            got = json.loads(out)
            self.assertEqual((code, (got['status'], got['reason'], got['proven'])), (1, want))
            self.assertNotIn('url', got)

    def test_unknown_deck_card_is_not_a_proof(self):
        card = next(c for c in PROBLEM['main'] if c not in PROBLEM['hand'] and not any(c in g for g in PROBLEM['goal'].values()))
        self.answers = [result('not_found', proven=True, reason='exhausted')]
        with mock.patch.object(D, 'parse_ledger', return_value=[(*r[:4], 0) if r[0] == card else r for r in DT.LEDGER]):
            got = json.loads(self.run_cli(URL)[1])
        self.assertEqual((got['status'], got['reason'], got['proven']), ('not_found', 'exhausted_without_unknown', False))

    def test_bad_output_is_an_error(self):
        for answer in ((9, b'', 'だめ'.encode()), (0, b'{', b''), (0, b'[]', b''), (0, b'[' * 200000, b''), D.RouteError('出力が上限を超えました'),
                       {'status': 'found'}, result(routes=[]), result('timeout', routes=[ROUTE]), result(routes=[None]), result(routes=[['x']]), result(routes=[[256, [256]]]),
                       result(routes=[[0] * (D.MAX_RESPONSES + 1)]), result(routes=[ROUTE] * (S.MAX_ROUTES + 1)), result(nodes=-1), result(proven=True), result('error', error=5)):
            self.answers = [answer]
            code, out = self.run_cli(URL)
            self.assertEqual((code, json.loads(out)['status']), (1, 'error'), answer)

    def test_route_must_pass_the_replay(self):
        self.answers = [result(routes=[ROUTE[:-1] + [[9, 9]], ROUTE])]  # 1 本目は再生と食い違い、2 本目が通る
        code, out = self.run_cli(URL)
        self.assertEqual((code, D.decode_share(json.loads(out)['url'])['route']), (0, ROUTE))
        other = {**PROBLEM, 'goal': {**PROBLEM['goal'], 'removed': [DT.ROZE]}}  # 再生しても届かない目標
        code, out = self.run_cli(D.share_url(other))
        got = json.loads(out)
        self.assertEqual((code, got['status']), (1, 'error'))
        self.assertIn('目標盤面を満たしません', got['error'])
        self.trace = {**DT.TRACE, 'steps': DT.TRACE['steps'][:3]}
        self.assertIn('最後まで再生できません', json.loads(self.run_cli(URL)[1])['error'])

    def test_unsupported_card(self):
        ledger = [(*row[:4], 0) if row[0] == PROBLEM['hand'][0] else row for row in DT.LEDGER]
        with mock.patch.object(D, 'parse_ledger', return_value=ledger):
            code, out = self.run_cli(URL)
        self.assertEqual((code, json.loads(out)['status'], self.calls), (1, 'out_of_scope', []))

    def test_bad_input(self):
        for source in ('', 'd=!!!', URL[:80], str(self.root / 'none.jsonl'), str(self.root)):
            self.assertEqual(self.run_cli(source)[0], 2, source)
        for argv in (['--resume'], ['--retry-timeouts'], ['--stage', 'core']):
            self.assertEqual(self.run_cli(URL, *argv)[0], 2, argv)
        for argv in (['--timeout', '0'], ['--timeout', 'nan'], ['--timeout', '1e9'], ['--max-questions', '0'], ['--max-nodes', '-1']):
            with self.assertRaises(SystemExit):
                self.run_cli(URL, *argv)
        self.assertEqual(self.calls, [])

    def test_with_out(self):
        self.assertEqual(self.run_cli(URL, '--out', self.out)[0], 0)
        self.assertEqual(self.summary()['total']['found'], 1)
        self.answers = [result('timeout', reason='time')]
        self.assertEqual(self.run_cli(URL, '--out', self.root / 'out2')[0], 1)


class SafetyTest(Base):
    def test_sandbox_is_required(self):
        with mock.patch.object(D, 'find_sandbox', return_value=None):
            self.assertEqual(self.run_cli(URL)[0], 3)
            self.assertEqual(self.batch(rows=[question('a')]), 3)
        with mock.patch.object(shutil, 'which', return_value=None):
            self.assertEqual(self.run_cli(URL)[0], 3)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.calls, [])
        with self.assertRaises(SystemExit):  # 隔離なしで動かす指定は無い
            self.run_cli(URL, '--allow-unisolated-replay')
        # 始めた後で隔離できなくなっても、隔離なしでは動かさず、問題の失敗にも数えない
        with mock.patch.object(D, 'find_sandbox', side_effect=[['box', '--'], None]):
            self.assertEqual(self.batch(), 3)
        self.assertEqual((self.calls, self.rows(), len(self.rows('aborted'))), ([], [], 1))

    def test_real_sandbox_needs_bwrap(self):
        mock.patch.stopall()
        with mock.patch.object(shutil, 'which', return_value=None):
            self.assertIsNone(D.find_sandbox('/bin/node', Path('/x'), S.SEARCH))
        command = D.sandbox_commands('/bin/node', Path('/x'), S.SEARCH)[0]
        self.assertEqual(command[:2], ['bwrap', '--unshare-all'])
        self.assertIn(str(S.SEARCH), command)
        self.assertNotIn(str(D.REPLAY), command)
        self.assertNotIn('--bind', command)

    def test_node_is_restricted(self):
        self.run_cli(URL)
        call = self.calls[0]
        self.assertIn('--permission', call['command'])
        self.assertFalse([a for a in call['command'] if 'write' in a or 'child' in a or 'worker' in a])
        self.assertEqual(call['env'], {'BOARD_SIM_HOST_NET_NS': os.readlink('/proc/self/ns/net')})
        self.assertFalse(str(self.engine) in ' '.join(call['command']))  # 共有キャッシュは渡さず、検証済みの複写だけを渡す

    def test_engine_digest(self):
        wasm = self.engine / VERSION / 'search_engine.wasm'
        wasm.write_bytes(b'tampered')
        self.assertEqual(self.run_cli(URL)[0], 3)
        self.assertIn('SHA-256', self.err)
        wasm.write_bytes(BLOBS[wasm.name])
        unknown = D.share_url({**PROBLEM, 'engine_version': '20990101-00000000'})
        self.assertEqual(self.run_cli(unknown)[0], 3)
        self.assertIn('登録されていない', self.err)
        (self.engine / '20990101-00000000').mkdir()
        for name, data in BLOBS.items():
            (self.engine / '20990101-00000000' / name).write_bytes(data)
        self.assertEqual(self.run_cli(unknown)[0], 3)  # 手元にそろっていても、登録が無ければ動かさない
        with self.assertRaises(SystemExit):
            self.run_cli(unknown, '--allow-unverified-engine')
        self.assertEqual(self.run_cli(URL, '--engine-version', '../x')[0], 3)
        self.assertEqual(self.calls, [])

        def tamper(*_):  # 途中で書き換えられたら、次の問題から動かさない
            wasm.write_bytes(b'tampered')
            return result('not_found')
        with mock.patch.object(S, 'parse_result', side_effect=tamper):
            self.assertEqual(self.batch(rows=[question('a'), question('b')]), 3)
        self.assertEqual((self.statuses(), len(self.calls)), ({'a': 'not_found'}, 1))
        wasm.write_bytes(BLOBS[wasm.name])
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(self.statuses(), {'a': 'not_found', 'b': 'found'})

    def test_ledger_comes_from_the_verified_bytes(self):
        verify, path = D.verify_engine, self.engine / VERSION / 'cards.json'

        def swapped(*args):  # 照合した直後に、共有キャッシュの台帳が差し替わる
            blobs = verify(*args)
            path.write_text('[]')
            return blobs
        args = S.argparse.Namespace(engine_dir=self.engine, offline=True)
        with mock.patch.object(D, 'ensure_engine', return_value=self.engine / VERSION), mock.patch.object(D, 'verify_engine', side_effect=swapped):
            self.assertEqual(S.load_engine(VERSION, args)[1], BLOBS)
            path.write_bytes(BLOBS['cards.json'])
            with mock.patch.object(S, 'solve', return_value=({'status': 'not_found'}, None)) as solve, mock.patch.object(D, 'load_ledger', side_effect=AssertionError):
                self.assertEqual(self.run_cli(URL)[0], 1)
        self.assertEqual(solve.call_args[0][1].cards.supported, D.Cards(None, DT.LEDGER).supported)

    def test_script_matches(self):
        script = S.SEARCH.read_text(encoding='utf-8')
        for name, value in (('DUMMY_DECK', D.DUMMY_DECK), ('MAX_RESPONSES', D.MAX_RESPONSES), ('MAX_ROUTES', S.MAX_ROUTES)):
            self.assertIn(f'const {name} = {value};', script)
        factors = re.search(r'const MAX_OUTPUT = (\d+) \* (\d+);', script)
        self.assertEqual(int(factors[1]) * int(factors[2]), S.MAX_STDOUT)
        self.assertRegex(script, r'if \(!hostNetNs \|\| .*currentNetNs === hostNetNs\)')  # 変数が無いときも止まる


class BatchTest(Base):
    def test_outcomes_and_outputs(self):
        self.answers = [result(), result('not_found', proven=True, reason='exhausted'), result('timeout', reason='time'), result('error'), result()]
        rows = [question('1-core'), question('2-core'), question('x', **OUT_OF_SCOPE), question('3-core'), question('4-core'), question('1-full', 'full')]
        self.assertEqual(self.batch(rows=rows), 0)
        self.assertEqual(self.statuses(), {'1-core': 'found', '2-core': 'not_found', 'x': 'out_of_scope', '3-core': 'timeout', '4-core': 'error', '1-full': 'found'})
        self.assertEqual(len(self.calls), 5)
        self.assertEqual([r for r in self.rows() if r['id'] == 'x'][0]['reasons'], OUT_OF_SCOPE['out_of_scope_reasons'])
        summary = self.summary()
        self.assertEqual(summary['total'], {'questions': 6, 'found': 2, 'not_found': 1, 'timeout': 1, 'error': 1, 'out_of_scope': 1, 'proven_unreachable': 1})
        self.assertEqual((summary['by_stage']['full']['found'], summary['by_stage']['core']['questions']), (1, 5))
        found = [json.loads(line) for line in (self.out / 'found.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([f['id'] for f in found], ['1-core', '1-full'])
        for f in found:
            self.assertEqual(D.decode_share(f['url']), SOLVED)
            # board_sim_to_demo.py に渡す手順の JSON は、board_sim_decode.py --json と同じ内容
            text = (self.out / f['route_json']).read_text(encoding='utf-8')
            S.M.load_route(text)
            with mock.patch.object(D, 'run_engine', return_value=DT.TRACE), contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(D.main(['--json', f['url'], '--engine-dir', str(self.engine), '--offline']), 0)
            self.assertEqual(json.loads(text), json.loads(out.getvalue()))
        run = json.loads((self.out / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual((run['engine_version'], run['engine_sha256'], run['budget']['timeout']), (VERSION, DIGESTS, 60.0))
        self.assertEqual(run['source']['sha256'], hashlib.sha256((self.root / 'questions.jsonl').read_bytes()).hexdigest())
        self.assertFalse(list(self.out.rglob('.board-sim-*')))

    def test_never_overwrites(self):
        self.assertEqual(self.batch(rows=[question('a')]), 0)
        before = {p: p.read_bytes() for p in self.out.rglob('*') if p.is_file()}
        self.assertEqual(self.batch(), 2)
        self.assertEqual(self.batch('--resume'), 0)  # 終わっていれば、何も探さない
        self.assertEqual(({p: p.read_bytes() for p in self.out.rglob('*') if p.is_file()}, len(self.calls)), (before, 1))
        self.out = self.root / 'missing'
        self.assertEqual(self.batch('--resume'), 2)
        self.assertEqual(self.run_cli(self.root / 'questions.jsonl')[0], 2)  # --out が無い

    def test_max_questions_then_resume(self):
        rows = [question('x', **OUT_OF_SCOPE), *(question(str(i)) for i in range(5))]
        self.assertEqual(self.batch('--max-questions', 2, rows=rows), 1)
        self.assertEqual(list(self.statuses()), ['x', '0', '1'])
        self.assertFalse((self.out / 'summary.json').exists())
        self.assertEqual(self.batch('--resume', '--max-questions', 2), 1)
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(([r['id'] for r in self.rows()], len(self.calls)), (['x', '0', '1', '2', '3', '4'], 5))
        self.assertEqual(self.summary()['total']['found'], 5)

    def test_interrupt_then_resume(self):
        rows = [question('a'), question('b')]
        self.answers = [result(), KeyboardInterrupt()]
        self.assertEqual(self.batch(rows=rows), 130)
        for _ in range(S.MAX_INTERRUPTS + 1):  # 自分で止めた分は、落ちた回数に数えない
            self.answers = [KeyboardInterrupt()]
            self.assertEqual(self.batch('--resume'), 130)
        self.assertEqual(self.statuses(), {'a': 'found'})
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(self.statuses(), {'a': 'found', 'b': 'found'})

    def test_killed_runs(self):
        self.answers = [KeyboardInterrupt()]
        self.assertEqual(self.batch(rows=[question('a'), question('b')]), 130)
        path = self.out / 'rows.jsonl'

        def kill():  # 強制終了: start だけが残り、最後の行は途中で切れる
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps({'type': 'start', 'id': 'a'}) + '\n{"type": "resu')
        kill()
        self.answers = [KeyboardInterrupt()]
        self.assertEqual(self.batch('--resume'), 130)  # 1 回目はもう一度動かす。切れた行は捨てる
        self.assertNotIn('resu{', path.read_text(encoding='utf-8'))
        kill()
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(self.statuses(), {'a': 'error', 'b': 'found'})
        self.assertEqual(self.rows()[0]['reason'], 'interrupted')
        self.assertEqual(self.batch('--resume', '--retry-errors'), 0)
        self.assertEqual(self.statuses(), {'a': 'found', 'b': 'found'})

    def test_retry(self):
        self.answers = [result('timeout', reason='time'), result('error'), result('not_found'), result('timeout', reason='time')]
        self.assertEqual(self.batch(rows=[question(i) for i in 'abcd']), 0)
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(len(self.calls), 4)
        self.answers = [result('error')]
        self.assertEqual(self.batch('--resume', '--retry-errors'), 0)
        self.assertEqual((len(self.calls), self.statuses()['b']), (5, 'error'))
        # 上限を変えた解き直し。途中で止めて続けても、解き直し済みの a はもう解かない
        self.assertEqual(self.batch('--resume', '--timeout', 300), 2)
        self.assertEqual(self.batch('--resume', '--retry-errors', '--timeout', 300), 2)
        self.answers = [result('timeout', reason='time')]
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 300, '--max-questions', 1), 1)
        self.assertFalse((self.out / 'summary.json').exists())  # 古い集計を残さない
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 300), 0)
        self.assertEqual([c['input']['timeout_ms'] for c in self.calls[5:]], [300000, 300000])
        self.assertEqual(self.statuses(), {'a': 'timeout', 'b': 'error', 'c': 'not_found', 'd': 'found'})
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 300), 0)  # 終わった後なら、新しい回として解き直す
        self.assertEqual((len(self.calls), self.statuses()['a']), (8, 'found'))
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--retry-errors'), 0)
        self.assertEqual((len(self.calls), self.summary()['total']['found']), (9, 3))

    def test_unfinished_retry_is_carried_over(self):
        late = result('timeout', reason='time')
        self.answers = [late, late, result('error')]
        self.assertEqual(self.batch(rows=[question(i) for i in 'abc']), 0)
        self.answers = [late]
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 300, '--max-questions', 1), 1)
        for argv in (['--timeout', 60], ['--max-nodes', 5], ['--retry-errors'], ['--retry-timeouts', '--retry-errors'], ['--retry-timeouts', '--timeout', 600]):
            self.assertEqual(self.batch('--resume', *argv), 2, argv)  # 残りを忘れる条件では続けない
            self.assertIn('終わっていない解き直し', self.err)
        self.assertEqual((len(self.calls), (self.out / 'summary.json').exists()), (4, False))
        self.assertEqual(self.batch('--resume'), 0)  # 何も付けなくても、残りの b を同じ上限で解く
        self.assertEqual((self.statuses(), self.calls[-1]['input']['timeout_ms'], len(self.calls)), ({'a': 'timeout', 'b': 'found', 'c': 'error'}, 300000, 5))
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(len(self.calls), 5)

    def test_retry_limits_cover_unprocessed_questions(self):
        self.assertEqual(self.batch('--max-questions', 1, rows=[question(i) for i in 'abc']), 1)
        self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 300, '--max-questions', 1), 1)  # 時間切れは無いが、残りに新しい上限を使う
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual([c['input']['timeout_ms'] for c in self.calls], [60000, 300000, 300000])

    def test_resume_keeps_the_limits(self):
        self.assertEqual(self.batch('--timeout', 5, '--max-nodes', 7, '--max-questions', 1, rows=[question('a'), question('b')]), 1)
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual([(c['input']['timeout_ms'], c['input']['max_nodes']) for c in self.calls], [(5000, 7)] * 2)

    def test_damaged_routes_are_not_counted(self):
        self.assertEqual(self.batch('--max-questions', 2, rows=[question('a'), question('b', goal={**PROBLEM['goal']}), question('c')]), 1)
        path = self.out / 'routes/a.json'
        good = path.read_bytes()
        self.assertEqual(self.rows()[0]['route_sha256'], hashlib.sha256(good).hexdigest())

        def refused(why):
            calls = len(self.calls)
            self.assertEqual(self.batch('--resume'), 2)
            self.assertIn('a.json', self.err)
            self.assertIn(why, self.err)
            self.assertEqual((len(self.calls), (self.out / 'summary.json').exists() and self.summary()['total']['found']), (calls, done))
        for done in (False, 3):  # 残りがあるときも、全問終わった後も
            for bad in (good[:len(good) // 2], b'', b'{}', good + b' '):
                path.write_bytes(bad)
                refused('route_sha256')
            path.unlink()
            refused('読めません')
            (self.root / 'copy.json').write_bytes(good)
            path.symlink_to(self.root / 'copy.json')  # 中身が同じでも、リンクは辿らない
            refused('読めません')
            path.unlink()
            path.write_bytes(good)
            self.assertEqual(self.batch('--resume'), 0)
        # 記録の側の url が、問題と手順に合わない
        rows = self.out / 'rows.jsonl'
        rows.write_text(rows.read_text(encoding='utf-8').replace(self.rows()[0]['url'], URL + '#result'), encoding='utf-8')
        done = 3
        refused('url')

    def test_damage_during_the_run_is_found_at_the_summary(self):
        def damage(*_):
            if (path := self.out / 'routes/a.json').exists():
                path.write_bytes(b'{')
            return result()
        with mock.patch.object(S, 'parse_result', side_effect=damage):
            self.assertEqual(self.batch(rows=[question('a'), question('b')]), 2)
        self.assertFalse((self.out / 'summary.json').exists())

    def test_stop_around_publishing_a_route(self):
        write = S.Output.write
        for published in (False, True):  # 手順を公開する直前と、公開して result を書く直前
            self.out = self.root / f'out{published}'

            def stop(out, name, data, folder=None, replace=False):
                if folder is not None and published:
                    write(out, name, data, folder, replace)
                if folder is not None:
                    raise KeyboardInterrupt
                write(out, name, data, folder, replace)
            with mock.patch.object(S.Output, 'write', stop):
                self.assertEqual(self.batch(rows=[question('a')]), 130)
            self.assertEqual((self.rows(), (self.out / 'routes/a.json').exists()), ([], published))
            calls = len(self.calls)
            if published:
                good = (self.out / 'routes/a.json').read_bytes()
                (self.out / 'routes/a.json').write_bytes(good[:50])
                self.assertEqual(self.batch('--resume'), 2)
                (self.out / 'routes/a.json').write_bytes(good)
            self.assertEqual(self.batch('--resume'), 0)
            self.assertEqual((self.statuses(), len(self.calls) - calls), ({'a': 'found'}, 0 if published else 1))

    def test_foreign_route_is_not_replaced(self):
        self.assertEqual(self.batch('--max-questions', 1, rows=[question('a'), question('b')]), 1)
        path = self.out / 'routes/b.json'
        path.write_text('mine')
        self.assertEqual(self.batch('--resume'), 2)
        self.assertEqual(len(self.calls), 1)  # 探す前に止まる
        path.unlink()

        def appear(*_):
            path.write_text('mine')
            return result()
        with mock.patch.object(S, 'parse_result', side_effect=appear):
            self.assertEqual(self.batch('--resume'), 2)
        self.assertEqual((path.read_text(), self.statuses()), ('mine', {'a': 'found'}))

    def test_symlinks_are_not_followed(self):
        self.assertEqual(self.batch('--max-questions', 1, rows=[question('a'), question('b')]), 1)
        real, outside = self.out, self.root / 'outside'
        outside.mkdir()
        (self.root / 'link').symlink_to(real)
        (self.root / 'parent').symlink_to(self.root)
        for path in (self.root / 'link', self.root / 'parent/out'):
            self.out = path
            self.assertEqual(self.batch('--resume'), 2)
            self.assertIn('シンボリックリンク', self.err)
        self.out = self.root / 'parent/new'
        self.assertEqual(self.batch(), 2)
        self.assertFalse((self.root / 'new').exists())
        self.out = real
        for name in ('routes', 'rows.jsonl', 'run.json'):
            (real / name).rename(self.root / 'moved')
            (real / name).symlink_to(self.root / 'moved')
            self.assertEqual(self.batch('--resume'), 2, name)
            (real / name).unlink()
            (self.root / 'moved').rename(real / name)
        os.link(real / 'rows.jsonl', outside / 'rows.jsonl')
        self.assertEqual(self.batch('--resume'), 2)
        (outside / 'rows.jsonl').unlink()
        self.assertEqual(len(self.calls), 1)
        for name in ('summary.json', 'found.jsonl'):  # 集計は、リンク先ではなくリンクそのものを置き換える
            (outside / name).write_text('keep')
            (real / name).symlink_to(outside / name)
        self.assertEqual(self.batch('--resume'), 0)
        for name in ('summary.json', 'found.jsonl'):
            self.assertEqual((outside / name).read_text(), 'keep')
            self.assertFalse((real / name).is_symlink())

    def test_swapped_folders_do_not_redirect_writes(self):
        outside, moved = self.root / 'outside', self.root / 'moved'
        (outside / 'routes').mkdir(parents=True)

        def swap(*_):  # 探索中に、出力フォルダがほかの場所へのリンクに差し替わる
            if not moved.exists():
                self.out.rename(moved)
                self.out.symlink_to(outside)
            return result()
        with mock.patch.object(S, 'parse_result', side_effect=swap):
            self.assertEqual(self.batch(rows=[question('a'), question('b')]), 0)
        self.assertEqual([p.name for p in outside.rglob('*')], ['routes'])
        self.assertEqual(sorted(p.name for p in (moved / 'routes').iterdir()), ['a.json', 'b.json'])
        self.assertTrue((moved / 'summary.json').is_file())

    def test_retry_removes_stale_summary_before_recording_retry(self):
        self.answers = [result('timeout', reason='time')]
        self.assertEqual(self.batch(rows=[question('a')]), 0)
        self.assertTrue((self.out / 'summary.json').is_file() and (self.out / 'found.jsonl').is_file())
        append = S.Journal.append

        def stop_after_retry(journal, row):
            append(journal, row)
            if row['type'] == 'retry':
                raise KeyboardInterrupt
        with mock.patch.object(S.Journal, 'append', stop_after_retry):
            self.assertEqual(self.batch('--resume', '--retry-timeouts', '--timeout', 90), 130)
        self.assertFalse((self.out / 'summary.json').exists())
        self.assertFalse((self.out / 'found.jsonl').exists())
        self.answers = [result()]
        self.assertEqual(self.batch('--resume'), 0)
        self.assertEqual(self.summary()['total']['found'], 1)

    def test_routes_are_synced_before_the_result(self):
        events, fsync, append = [], os.fsync, S.Journal.append

        def sync(fd):
            events.append(os.path.basename(os.readlink(f'/proc/self/fd/{fd}')))
            fsync(fd)

        def record(journal, row):
            events.append(row['type'])
            append(journal, row)
        with mock.patch.object(os, 'fsync', sync), mock.patch.object(S.Journal, 'append', record):
            self.assertEqual(self.batch(rows=[question('a')]), 0)
        part = events[events.index('route'):events.index('result')]
        self.assertEqual((part[:2], part[-1], len(part)), (['route', 'rows.jsonl'], 'routes', 4))
        self.assertTrue(part[2].startswith('.board-sim-'))

    def test_resume_refuses_other_conditions(self):
        rows = [question('a'), question('b', 'full')]
        self.assertEqual(self.batch('--max-questions', 1, rows=rows), 1)
        for argv in (['--timeout', 5], ['--max-nodes', 5], ['--stage', 'core']):
            self.assertEqual(self.batch('--resume', *argv), 2, argv)
            self.assertIn('条件が違う', self.err)
        self.assertEqual([p.name for p in S.CODE], ['board_sim_search.mjs', 'board_sim_replay.mjs', 'board_sim_search.py', 'board_sim_decode.py'])
        for path in S.CODE:
            changed = self.root / path.name
            changed.write_text('changed')
            with mock.patch.object(S, 'CODE', tuple(changed if p == path else p for p in S.CODE)):
                self.assertEqual(self.batch('--resume'), 2)
            self.assertIn('code_sha256', self.err)
        self.assertEqual(self.batch('--resume', rows=[*rows, question('c')]), 2)
        self.assertIn('source', self.err)
        other = {**BLOBS, 'defs.bin': b'new'}
        (self.engine / VERSION / 'defs.bin').write_bytes(b'new')
        with mock.patch.dict(D.ENGINE_SHA256, {VERSION: {k: hashlib.sha256(v).hexdigest() for k, v in other.items()}}):
            self.assertEqual(self.batch('--resume', rows=rows), 2)
        self.assertIn('engine_sha256', self.err)
        self.assertEqual(len(self.calls), 1)

    def test_cdb_is_part_of_the_conditions(self):
        def cdb(name, text):
            path = self.root / name
            path.unlink(missing_ok=True)
            with contextlib.closing(sqlite3.connect(path)) as con, con:
                con.execute('CREATE TABLE datas (id, alias, type)')
                con.execute('CREATE TABLE texts (id, name)')
                con.execute('INSERT INTO texts VALUES (1, ?)', (text,))
            return path
        path = cdb('a.cdb', 'x')
        with mock.patch.object(D, 'find_cdb', side_effect=lambda given: given and Path(given)):
            self.assertEqual(self.batch('--max-questions', 1, '--cdb', path, rows=[question('a'), question('b')]), 1)
            run = json.loads((self.out / 'run.json').read_text(encoding='utf-8'))
            self.assertEqual((run['cdb_sha256'], run['cdb_path']), (hashlib.sha256(path.read_bytes()).hexdigest(), str(path)))
            for argv in ([], ['--cdb', cdb('b.cdb', 'y')]):
                self.assertEqual(self.batch('--resume', *argv), 2)
                self.assertIn('cdb_sha256', self.err)
            self.assertEqual(self.batch('--resume', '--cdb', shutil.copy(path, self.root / 'moved.cdb')), 0)  # 中身が同じなら、置き場所は問わない

    def test_lock_and_broken_rows(self):
        self.assertEqual(self.batch('--max-questions', 1, rows=[question('a'), question('b')]), 1)
        fd = os.open(self.out, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertEqual(self.batch('--resume'), 2)
            self.assertIn('別の探索', self.err)
        finally:
            os.close(fd)
        path = self.out / 'rows.jsonl'
        good = path.read_text(encoding='utf-8')
        for bad in ('x\n', '[]\n', '{"type": "?"}\n', '{"type": "result", "id": "b", "status": "found"}\n'):
            path.write_text(good + bad, encoding='utf-8')
            self.assertEqual(self.batch('--resume'), 2, bad)
        self.assertEqual(len(self.calls), 1)

    def test_stage(self):
        rows = [question('1-core'), question('1-full', 'full'), question('2-core')]
        self.assertEqual(self.batch('--stage', 'core', rows=rows), 0)
        self.assertEqual(list(self.statuses()), ['1-core', '2-core'])
        self.out = self.root / 'other'
        self.assertEqual(self.batch('--stage', 'none'), 2)
        self.assertIn('core', self.err)

    def test_bad_questions(self):
        other = D.share_url({**PROBLEM, 'hand': [DT.LINKAGE]})
        for rows in ([], [question('a'), question('a')], [5], [question('../a')], [question('a', schema='x')], [question('a', url=None)], [question('a', url='d=x')],
                     [question('a', url=other)], [question('a', url=D.share_url(SOLVED))], [question('a', goal={})], [question('a', stage=None)],
                     [question('a', out_of_scope_reasons=None)], [question('a', engine_version='20261231-9312ea5b')]):
            self.assertEqual(self.batch(rows=rows), 2, rows)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.calls, [])

    def test_mixed_engine_versions(self):
        new = '20261231-9312ea5b'
        rows = [question('a'), question('b', engine_version=new, url=D.share_url({**PROBLEM, 'engine_version': new}))]
        self.assertEqual(self.batch(rows=rows), 2)
        self.assertEqual(self.batch('--engine-version', VERSION), 0)  # 1 つに決めれば、見つけた URL もその版になる
        self.assertEqual({D.decode_share(r['url'])['engine_version'] for r in self.rows()}, {VERSION})


# 純 JS の偽エンジン。search_engine.wasm を筋書き（JSON）として読み、呼び出しの引数を標準エラーへ 1 行ずつ書く。
FAKE_ENGINE = r"""
export default async ({ wasmBinary, printErr }) => {
  const plan = JSON.parse(new TextDecoder().decode(wasmBinary)), codes = [], HEAPU8 = new Uint8Array(1 << 20);
  const view = new DataView(HEAPU8.buffer), log = (name, ...args) => printErr(JSON.stringify([name, ...args]));
  let top = 8, report = '', runs = 0;
  const text = (ptr) => new TextDecoder().decode(HEAPU8.subarray(ptr, HEAPU8.indexOf(0, ptr)));
  const u32 = (ptr, n) => Array.from({ length: n }, (_, i) => view.getUint32(ptr + i * 4, true));
  const cards = (ptr, n) => Array.from({ length: n }, (_, i) => codes[view.getUint16(ptr + i * 2, true)]);
  const wait = (ms) => { const end = performance.now() + ms; while (performance.now() < end); };
  const M = {
    HEAPU8, UTF8ToString: text, _free() {},
    _malloc(size) { const ptr = top; top += (size + 7) & ~7; return ptr; },
    _se_defs_load: (ptr, size) => { log('defs', size); return 11; },
    _se_defs_find: (defs, code) => { if (!codes.includes(code)) codes.push(code); return codes.indexOf(code); },
    _se_state_size: () => 64,
    _se_init: (defs, state, lp, seed, ...a) => { log('init', defs, lp, seed, [0, 2, 4, 6, 8, 10].map((i) => cards(a[i], a[i + 1])), a.slice(12)); return 1; },
    _se_set_random_first: (state, v) => log('random_first', v), _se_set_halt_turn_end: (state, v) => log('halt', v), _se_run: (defs) => log('run', defs),
    _sew_search_begin: (defs, state, flags, comb, a, b, c, memory, d, goal, n, goal2, e) => {
      log('begin', [defs, flags, comb, a, b, c, memory, d, e], Array.from({ length: n }, (_, i) => u32(goal + i * 20, 5)), goal === goal2);
      return 100 + runs++;
    },
    _sew_search_guide: (run, ptr, size) => log('guide', run, [...HEAPU8.slice(ptr, ptr + size)]),
    _sew_search_continue: (run, seconds, zero) => {
      const step = plan.steps.shift() ?? { stats: 'stopped=time nodes=1' };
      log('continue', run, seconds <= 0.5, zero);
      wait(step.wait ?? seconds * 1000);
      report = [step.stats, ...(step.routes ?? [])].join('\n');
      return report.length;
    },
    _se_search_report: (run, ptr, size) => { HEAPU8.set(new TextEncoder().encode(report), ptr); HEAPU8[ptr + report.length] = 0; },
    _se_search_end() {},
  };
  if (plan.planner) Object.assign(M, {
    _se_plan_deck_new: (defs, main, n, extra, m, ...rest) => { log('plan_deck', u32(main, n), u32(extra, m), rest); return 21; },
    _se_plan_deck_free() {},
    _se_planner_new: (deck, hand, n, one) => { log('planner', deck, u32(hand, n), one); return 22; },
    _sew_planner_solve: (planner, one, goal, n, ...rest) => log('solve', planner, one, Array.from({ length: n }, (_, i) => u32(goal + i * 16, 4)), rest),
    _sew_planner_continue: () => plan.planner.code,
    _sew_planner_steps: (planner, ptr) => { if (ptr) HEAPU8.set(plan.planner.steps, ptr); return plan.planner.steps.length; },
  });
  return M;
};
"""


class DriverTest(unittest.TestCase):
    """board_sim_search.mjs を、偽エンジンと本物の Node.js で動かす。隔離の確認だけは、別の名前空間に見える環境変数で通す。"""
    INPUT = {'deck': [501, 502, 0], 'hand': [503, 503], 'extra': [504], 'monsters': [601], 'zones': None, 'timeout_ms': 20000, 'max_nodes': 0, 'max_iterations': 0,
             'goal': {'field': [601, 602, 601], 'hand': [603], 'grave': [604, 604], 'removed': [605]}}

    def setUp(self):
        self.node = shutil.which('node')
        self.assertTrue(self.node, 'Node.js が要ります')

    def drive(self, *steps, planner=None, env='net:[1]', **more):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (('search_engine.mjs', FAKE_ENGINE), ('search_engine.wasm', json.dumps({'steps': steps, 'planner': planner})), ('defs.bin', 'defs')):
                Path(d, name).write_text(text, encoding='utf-8')
            done = subprocess.run([self.node, str(S.SEARCH), d], input=json.dumps({**self.INPUT, **more}).encode(), capture_output=True, timeout=60,
                                  env={'PATH': os.environ['PATH'], **({'BOARD_SIM_HOST_NET_NS': env} if env else {})})
        self.code, self.stderr = done.returncode, done.stderr.decode()
        if done.returncode:
            return None
        self.log = [json.loads(line) for line in self.stderr.splitlines()]
        out = S.parse_result(done.stdout)  # 呼び出し側の検査も通ること
        return {k: out[k] for k in ('status', 'reason', 'proven', 'nodes', 'iterations')} | {'all': out}

    def logged(self, name):
        return [row[1:] for row in self.log if row[0] == name]

    def check(self, got, status, reason, proven=False, **more):
        want = {'status': status, 'reason': reason, 'proven': proven, **more}
        self.assertEqual({k: got[k] for k in want}, want, got)

    def test_engine_arguments(self):
        got = self.drive({'stats': 'stopped=complete nodes=5', 'wait': 0})
        self.check(got, 'not_found', 'exhausted', True, nodes=5, iterations=1)
        piles = [[501, 502, 0, *[0] * D.DUMMY_DECK], [503, 503], [504], [0] * 55, [0] * 5, [0] * 15]
        self.assertEqual(self.logged('init'), [[11, 8000, 0, piles, [0]]])
        self.assertEqual([self.logged(k) for k in ('defs', 'random_first', 'halt', 'run')], [[[4]], [[1]], [[1]], [[11]]])
        rows = [[601, 6, 2, 0, 0], [602, 6, 1, 0, 0], [603, 1, 1, 0, 0], [604, 8, 2, 0, 0], [605, 16, 1, 0, 0]]
        self.assertEqual(self.logged('begin'), [[[11, 1 | 256 | 134217728, 12, 8, 2, 1, 512 * 2**20, 1, 0], rows, True]])
        self.assertEqual(self.logged('continue'), [[100, True, 0]])
        # ゾーン指定があれば、場のカードは 1 枚ずつ。モンスター 0〜6 と魔法罠 7〜12 で場所とビットが変わる
        self.drive({'stats': 'stopped=complete nodes=5', 'wait': 0}, zones=[6, 12, 0])
        self.assertEqual(self.logged('begin')[0][1][:3], [[601, 2, 1, 0, 1 << 6], [602, 4, 1, 0, 1 << 5], [601, 2, 1, 0, 1]])

    def test_plan_arguments(self):
        full = {'stats': 'stopped=memory nodes=3', 'wait': 0}
        end = {'stats': 'stopped=complete nodes=9', 'wait': 0}
        got = self.drive(full, full, end, planner={'code': 0, 'steps': [7, 8, 9]})
        self.check(got, 'not_found', 'exhausted', True, nodes=12)
        self.assertEqual(got['all']['plan'], 'found')
        self.assertEqual([row[0][2] for row in self.logged('begin')], [12, 255])
        self.assertEqual((self.logged('plan_deck'), self.logged('planner')), ([[[503, 503, 501, 502], [504], [0, 0, 0]]], [[21, [503, 503], 1]]))
        rows = [[601, 4, 1, 0], [602, 8, 0, 0], [601, 4, 1, 0], [603, 2, 0, 0], [604, 16, 0, 0], [604, 16, 0, 0], [605, 32, 0, 0]]
        self.assertEqual(self.logged('solve'), [[22, 1, rows, [1e9, 0, 0, 0]]])
        self.assertEqual(self.logged('guide'), [[100, [7, 8, 9]]])
        self.drive(full, full, end, planner={'code': 0, 'steps': [7]}, zones=[6, 12, 0])
        self.assertEqual(self.logged('solve')[0][2][:3], [[601, 4, 1, 1 << 6], [602, 8, 0, 0], [601, 4, 1, 1]])

    def test_found(self):
        got = self.drive({'stats': 'stopped=goal goal_nodes=1 nodes=4', 'routes': ['0 | i:3 b:0aff i:-1 | x', '0 | i:3 b:0aff i:-1 | y', '0 | - | z'], 'wait': 0})
        self.check(got, 'found', None, nodes=4)
        self.assertEqual(got['all']['routes'], [[3, [10, 255], -1], []])
        for bad in (['0 | q:1 | x'], []):
            self.check(self.drive({'stats': 'goal_nodes=1 nodes=4', 'routes': bad, 'wait': 0}), 'error', None)

    def test_unproven(self):
        for stats, reason in (('stopped=complete selections_capped=1', 'capped'), ('stopped=complete places_narrowed=1', 'capped'), ('stopped=complete unsupported=1', 'unsupported'),
                              ('stopped=memory', 'memory')):
            self.check(self.drive(*[{'stats': f'{stats} nodes=2', 'wait': 0}] * 2), 'not_found', reason, nodes=4, iterations=2)
            self.assertEqual(len(self.logged('begin')), 2)  # 1 段目だけで終わりにしない

    def test_limits(self):
        step = {'stats': 'stopped=time nodes=10', 'wait': 0}
        self.check(self.drive(step, step, max_nodes=10), 'timeout', 'max_nodes', nodes=10, iterations=1)
        self.check(self.drive(step, step, step, max_iterations=2), 'timeout', 'max_iterations', iterations=2)
        self.check(self.drive(step, step, max_iterations=1, max_nodes=10), 'timeout', 'max_nodes', iterations=1)
        self.check(self.drive(timeout_ms=300), 'timeout', 'time')

    def test_priority_when_everything_happens_at_once(self):
        late = {'wait': 650}  # 最後の 1 回で、時間（600 ms）とノード数・反復の上限に同時に達する
        limits = {'timeout_ms': 600, 'max_nodes': 10, 'max_iterations': 1}
        self.check(self.drive({'stats': 'stopped=complete goal_nodes=1 nodes=10', 'routes': ['0 | i:1 | x'], **late}, **limits), 'found', None)
        self.check(self.drive({'stats': 'stopped=complete nodes=10', **late}, **limits), 'not_found', 'exhausted', True)
        self.check(self.drive({'stats': 'stopped=time nodes=10', **late}, **limits), 'timeout', 'max_nodes')
        self.check(self.drive({'stats': 'stopped=time nodes=9', **late}, **limits), 'timeout', 'max_iterations')
        self.check(self.drive({'stats': 'stopped=time nodes=9', **late}, timeout_ms=600, max_nodes=10), 'timeout', 'time')
        # 筋書き作成前に両段が capped で終わり、同時に時間・ノード・反復上限にも達した場合は、上限より「探索の完了（capped）」を採る
        capped1 = {'stats': 'stopped=complete selections_capped=1 nodes=5', 'wait': 0}
        capped2 = {'stats': 'stopped=complete selections_capped=1 nodes=5', 'wait': 650}
        self.check(self.drive(capped1, capped2, timeout_ms=600, max_nodes=10, max_iterations=2), 'not_found', 'capped', nodes=10, iterations=2)
        # 筋書きの後で、残った段も調べ終えたなら、上限より「探索の完了」を採る
        done = {'stats': 'stopped=memory nodes=5', 'wait': 0}
        self.check(self.drive(done, done, done, done, planner={'code': 0, 'steps': [1]}, max_iterations=4), 'not_found', 'memory', iterations=4)
        self.check(self.drive(done, done, done, done, planner={'code': 0, 'steps': [1]}, max_iterations=3), 'timeout', 'max_iterations', iterations=3)

    def test_refuses_without_isolation_or_bad_input(self):
        for more in ({'env': None}, {'env': os.readlink('/proc/self/ns/net')}, {'zones': [1]}, {'timeout_ms': 0}, {'hand': ['x']}):
            self.assertIsNone(self.drive(**more), more)
            self.assertIn('隔離を確認できません' if 'env' in more else '入力が不正です', self.stderr)
            self.assertNotIn('"init"', self.stderr)


if __name__ == '__main__':
    unittest.main()
