"""Tests for scripts/board_sim_search.py（盤面シミュレーターの問題の自動探索）。標準ライブラリだけで動き、通信・Node.js・bwrap・本物のエンジンは使わない。"""
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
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
        with mock.patch.object(D, 'load_ledger', return_value=[(*r[:4], 0) if r[0] == card else r for r in DT.LEDGER]):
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
        with mock.patch.object(D, 'load_ledger', return_value=ledger):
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

    def test_resume_refuses_other_conditions(self):
        rows = [question('a'), question('b', 'full')]
        self.assertEqual(self.batch('--max-questions', 1, rows=rows), 1)
        for argv in (['--timeout', 5], ['--max-nodes', 5], ['--stage', 'core']):
            self.assertEqual(self.batch('--resume', *argv), 2, argv)
            self.assertIn('条件が違う', self.err)
        with mock.patch.object(S, 'SEARCH', self.root / 'board_sim_search.mjs'):
            S.SEARCH.write_text('changed')
            self.assertEqual(self.batch('--resume'), 2)
        self.assertEqual(self.batch('--resume', rows=[*rows, question('c')]), 2)
        self.assertIn('source', self.err)
        other = {**BLOBS, 'defs.bin': b'new'}
        (self.engine / VERSION / 'defs.bin').write_bytes(b'new')
        with mock.patch.dict(D.ENGINE_SHA256, {VERSION: {k: hashlib.sha256(v).hexdigest() for k, v in other.items()}}):
            self.assertEqual(self.batch('--resume', rows=rows), 2)
        self.assertIn('engine_sha256', self.err)
        self.assertEqual(len(self.calls), 1)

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


if __name__ == '__main__':
    unittest.main()
