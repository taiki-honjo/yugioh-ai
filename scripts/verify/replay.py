"""項目 4: 手本を再生すると同じ結果になる（docs/guard-and-verify-design-2026-12-25.md の 2.3）。verify.py から使う。

  kind_of(rec)      record.json の形式を見分ける（先攻は 1 ターン目の終わり、後攻は終局か、相手の 3 ターン目の最初のメインフェイズまで）
  check_cf(...)     反実仮想（対局の途中を切り出した手本）。再生はせず、専用の検査の報告とファイルの sha256 を照合する
  replay(sess, ...) 1 本の再生と照合。エンジンの口（Session）だけを使うので、テストでは偽のエンジンでも動く
  run_workers(...)  別プロセス（replay.py --worker）で再生する。エンジンが落ちても、その 1 本だけが「検査できない」になる

記録と違えば、その手の番号（0 始まり。observations.npz の行）を出して止める。似た選択肢への読み替えはしない。
"""
import argparse
import concurrent.futures
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != HERE]  # 学習側の import に、このフォルダの同名ファイルを拾わせない


def sibling(name):
    key = f'ygo_verify_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f'{name}.py')
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


P, Z, G = sibling('policy_loader'), sibling('npz'), sibling('gate')

OBS = ('cards_', 'global_', 'actions_', 'h_actions_')
ACTION_COLS, A_MSG = 12, 3
HAND, MZONE, SZONE, FZONE = 2, 4, 8, 256
LIMIT = 4000  # 1 本の手数（両席の合計）の上限
MAIN1 = 4  # snapshot の phase: メインフェイズ 1
RESULTS = {'win': dict(done=True, win=True), 'clear': dict(done=False, win=False)}  # 後攻の手本の result と、end の対応


class Unsupported(Exception):
    """記録不足・未対応の形式・エンジンの異常（検査できない）。"""


class Mismatch(Exception):
    """記録と違う。step は observations.npz の行番号（手と結び付かなければ None）。"""

    def __init__(self, step, msg):
        super().__init__(msg)
        self.step = step


class Over(Mismatch):
    """対局が終わった。先攻の手本では不一致、後攻の手本では最後の手なら正常。"""


# ------------------------------------------------------------------ 形式
def kind_of(rec):
    """'hist'・'fixture'・'second'（学習側が後攻）・'cf' のどれか。再生できない形式なら Unsupported。"""
    if isinstance(rec.get('branch'), dict) and isinstance(rec.get('search'), dict):
        return 'cf'
    if not (isinstance(rec.get('fixture'), list) and isinstance(rec.get('make'), dict)):
        raise Unsupported('再生情報（fixture・make）が record.json にない。新しい学習に使うなら記録し直す')
    if 'seed' not in rec['make']:
        raise Unsupported('make に seed がない')
    if rec.get('seat') not in (None, 0):
        return _second(rec)
    if not isinstance(rec.get('board'), list):
        raise Unsupported('照合する盤面（board）が record.json にない')
    if isinstance(rec.get('hist'), list) and isinstance(rec.get('mine'), list):
        return 'hist'
    if (rec.get('handtrap') or rec.get('ht_kind')) and not isinstance(rec.get('opponent_steps'), list):
        raise Unsupported('相手が手札誘発を使う手本なのに、相手の手（opponent_steps）が record.json にない')
    if own_steps(rec) is None:
        raise Unsupported('自分の手の独立した記録（mine か trace）が record.json にない。labels だけでは、最後の手などの書き換えに気づけない。記録し直す')
    return 'fixture'


def _second(rec):
    """学習側が後攻（seat=1）の記録。両席の選択番号（hist）と、終局か 3 ターン目のメインフェイズ開始時の状態（end）が要る。"""
    if type(rec['seat']) is not int or rec['seat'] != 1:
        raise Unsupported(f"seat {rec['seat']!r} は未対応（0 か 1）")
    if not (isinstance(rec.get('hist'), list) and isinstance(rec.get('mine'), list)):
        raise Unsupported('後攻の記録には、両席の選択番号（hist）と自分の手の記録（mine）が要る')
    end = rec.get('end')
    if not isinstance(end, dict) or type(end.get('done')) is not bool or type(end.get('win')) is not bool:
        raise Unsupported('後攻の記録には、終了時の状態（end の done・win）が要る')
    if not end['done'] and not ({'lp', 'olp', 'turn', 'field', 'hand'} <= set(end) and isinstance(end['field'], list) and isinstance(end['hand'], list)):
        raise Unsupported('終局していない後攻の記録には、end に lp・olp・turn・field・hand が要る')
    if 'result' in rec and rec['result'] not in [*RESULTS]:
        raise Unsupported(f"後攻の記録の result {rec['result']!r} は未対応（{'・'.join(RESULTS)} のどれか。なくてもよい）")
    return 'second'


def own_steps(rec):
    """labels とは別に記録した自分の手 [(選択番号, 選択肢の中身, 中身を取り出す関数)]。なければ None。番号と中身の両方が要る。

    mine   [番号, sig()]（hist 形式と同じ。新しい手本はこれで記録する）
    trace  [ターン, フェイズ, メッセージ, 番号, act, code, effect, spec, place, 名前, {position, n}]（ad_replay.step_row。カーテンヤミー 12-16 版）
    """
    rows = rec.get('mine')
    if isinstance(rows, list) and rows and all(isinstance(x, list) and len(x) == 2 and type(x[0]) is int and isinstance(x[1], list) and len(x[1]) == 8 for x in rows):
        return [(i, want, lambda s, a: sig(a)) for i, want in rows]
    rows = rec.get('trace')
    if isinstance(rows, list) and rows and all(isinstance(x, list) and len(x) == 11 and type(x[3]) is int and isinstance(x[4], str)
                                               and isinstance(x[10], dict) and {'position', 'n'} <= set(x[10]) for x in rows):
        return [(x[3], [x[0], *x[2:9], x[10]['position'], x[10]['n']], _trace_row) for x in rows]
    return None


def _trace_row(s, a):
    return [s['turn_count'], s['message'], a['index'], a['act'], a['code'], a['effect'], a['spec'], a['place'], a['position'], len(s['actions'])]


@functools.lru_cache(maxsize=None)
def _json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8')), P.file_sha(path)
    except (OSError, ValueError) as exc:
        raise Unsupported(f'反実仮想の手本は、専用の検査（t1_validate.py など）の報告が要る: {path.name}: {exc}') from exc


def check_cf(root, split, index, case, rec, npz_sha, rec_sha):
    """凍結した反実仮想の手本 <抽出>/frozen を、<抽出>/validate_report.json と照合する。→ 使った報告 {パス: sha256}"""
    root = Path(root)
    manifest, manifest_sha = _json(root / 'manifest.json')
    if not isinstance(manifest, dict) or not isinstance(manifest.get('validate_report_sha256'), str):
        raise Unsupported('manifest.json に validate_report_sha256 がない（旧形式）。検査の報告が差し替わっていないことを確かめられない。凍結し直す')
    report, report_sha = _json(root.parent / 'validate_report.json')
    try:
        files, rows = manifest['files'], [r for r in report['cases'] if r['case_id'] == case]
        want = {f: (files.get(f'{split}/{case}/{f}'), rows[0]['files_sha256'][f] if rows else None) for f in ('observations.npz', 'record.json')}
    except (KeyError, TypeError) as exc:
        raise Unsupported(f'検査の報告が未対応の形式: {exc!r}') from exc
    if len(rows) != 1:
        raise Unsupported(f'検査の報告にこの手本が {len(rows)} 件ある')
    if report.get('smoke'):
        raise Unsupported('動作確認用（--smoke）の検査の報告は使えない')
    if rows[0].get('ok') is not True or rows[0].get('errors'):
        raise Mismatch(None, f"専用の検査に合格していない: {rows[0].get('errors')}")
    if bad := [f for f, sha in (('observations.npz', npz_sha), ('record.json', rec_sha)) if want[f] != (sha, sha)]:
        raise Mismatch(None, f"{'・'.join(bad)} の sha256 が、検査の報告か manifest.json と違う")
    if files.get(Path(index).name) != _json(Path(index))[1]:
        raise Mismatch(None, '索引の sha256 が manifest.json と違う')
    if manifest['validate_report_sha256'] != report_sha:
        raise Mismatch(None, 'validate_report.json の sha256 が manifest.json と違う')
    for k in ('t1_ledger_sha256', 't2_ledger_sha256', 'plan_ledger_sha256'):
        if len({x[k] for x in (rec, manifest, report) if k in x}) > 1:
            raise Mismatch(None, f'{k} が、手本・manifest.json・検査の報告でそろわない')
    return {root / 'manifest.json': manifest_sha, root.parent / 'validate_report.json': report_sha}


# ------------------------------------------------------------------ 1 本の再生
def sig(a):
    """hist 形式の mine に記録した、選択肢の中身（= engine_map40b.sig）。"""
    return [a['act'], a['code'], a['phase'], a['spec'][:1], a['effect'], a['place'], a['finish'], a['position']]


_cards = functools.lru_cache(maxsize=None)(P.CardDB)


def field(s):
    return sorted(int(c['code']) for c in s['cards'] if c['controller'] == 0 and c['location'] in (MZONE, SZONE))


class Line:
    """自分の手を記録と 1 手ずつ比べる。"""

    def __init__(self, sess, rec, arrays, steps):
        self.sess, self.rec, self.a, self.steps = sess, rec, arrays, steps
        self.labels, self.message = arrays['labels'].values(), arrays['message'].values()
        self.turns = arrays['turn'].values() if 'turn' in arrays else None
        self.n, self.ends = 0, []

    def step(self, s, idx, who=None):
        if not 0 <= idx < len(s['actions']):
            raise Mismatch(who, f"選択肢 {idx} がない（{len(s['actions'])} 個。{s['message']}）")
        if self.sess.step(idx):
            raise Over(who, '対局が途中で終わった')

    def own(self, s, idx=None):
        """自分の手。進めるのは labels ではなく、別に記録した番号。idx は hist の番号（fixture 形式では None）。"""
        n = self.n
        if n >= len(self.labels):
            raise Mismatch(n, f"手本の手をすべて使った後に、自分の選択が残っている（{s['message']}、ターン {s['turn_count']}）")
        label, row = self.labels[n], self.sess.row()
        diff = []
        for k, got in row.items():
            w = len(self.a[k].data) // len(self.labels)
            want = self.a[k].data[n * w:(n + 1) * w]
            # chain は、書き出しスクリプトによって int32 か int64 で保存されている（中身は同じ整数）ので、数として比べる
            if got != (want if k != 'chain' else Z.Arr(self.a[k].descr, (w // int(self.a[k].descr[2:]),), want).values()):
                diff.append(k)
        if diff:
            raise Mismatch(n, f"観測が記録と違う: {'、'.join(diff)}")
        if not 0 <= label < len(s['actions']):
            raise Mismatch(n, f"ラベル {label} の選択肢がない（{len(s['actions'])} 個）")
        if row['actions_'][label * ACTION_COLS + A_MSG] != self.message[n]:
            raise Mismatch(n, f'message {self.message[n]} が、再生した選択肢と違う')
        if self.turns and self.turns[n] != s['turn_count']:
            raise Mismatch(n, f"turn {self.turns[n]} が、再生した {s['turn_count']} と違う")
        a = s['actions'][label]
        want_idx, want, view = self.steps[n] if n < len(self.steps) else (None, None, None)
        if not label == want_idx == (want_idx if idx is None else idx):
            raise Mismatch(n, f"選んだ番号がそろわない: labels {label}、記録した手 {want_idx}{'' if idx is None else f'、hist {idx}'}")
        if view(s, a) != want:
            raise Mismatch(n, f'選択肢の中身が記録と違う: {view(s, a)}、記録は {want}')
        if a['phase'] == 'End' and s['turn_count'] == 1 and s['to_play'] == 0:  # 項目 3 の補助確認
            own = [c for c in s['cards'] if c['controller'] == 0]
            self.ends.append(dict(step=n, hand=[int(c['code']) for c in own if c['location'] == HAND],
                                  free=5 - len({c['sequence'] for c in own if c['location'] == SZONE and c['sequence'] < 5})))
        self.n += 1  # 進めた後に対局が終わっても、この手は数える
        self.step(s, want_idx, n)


def _hist(line):
    """両席の選択番号をそのまま使う（= demo_io.replay）。→ 最終盤面"""
    sess, rec = line.sess, line.rec
    for j, idx in enumerate(rec['hist']):
        s = sess.snapshot()
        if s['to_play'] == 0 and s['turn_count'] == 1:
            line.own(s, idx)
        else:
            try:
                line.step(s, idx)
            except Mismatch as exc:
                raise Mismatch(line.n, f'この手の前にある相手側の選択（hist の {j} 番目）: {exc}') from exc
    if line.n != len(line.labels):
        raise Mismatch(line.n, f'自分の手の数がそろわない: 再生 {line.n}、labels {len(line.labels)}')
    s = sess.snapshot()
    if s['turn_count'] != 2 or s['chain_size']:
        raise Mismatch(None, f"hist を使い切っても 1 ターン目が終わっていない（ターン {s['turn_count']}）")
    return field(s)


def end_state(s):
    """後攻の手本の end と同じ形: 自分は席 1。盤面は両者の表側・裏側の位置まで含む。"""
    return dict(win=False, done=False, lp=s['lp1'], olp=s['lp0'], turn=s['turn_count'],
                field=sorted([c['controller'], c['location'], c['sequence'], c['code'], c['position']] for c in s['cards'] if c['location'] in (MZONE, SZONE, FZONE)),
                hand=sorted(c['code'] for c in s['cards'] if c['controller'] == 1 and c['location'] == HAND))


def second_goal(s):
    """続いている後攻の手本の終わり: 相手の 3 ターン目の、最初のメインフェイズの選択。"""
    return s['turn_count'] == 3 and s['to_play'] == 0 and s['phase'] == MAIN1 and s['message'] == 'select_idlecmd' and not s['chain_size']


def _second_line(line):
    """学習側が後攻。両席の選択番号をそのまま使い、自分の全ターンの手を記録と比べる。→ 終局か 3 ターン目のメインフェイズ開始時の状態"""
    sess, hist, done = line.sess, line.rec['hist'], False
    for j, idx in enumerate(hist):
        s = sess.snapshot()
        if second_goal(s):  # 盤面も LP も変えない手（フェイズの移動など）や、T3 メイン開始後に続けて終局した手本は、end の比較だけでは見つからない
            raise Mismatch(None, f'3 ターン目のメインフェイズに着いた後に、余分な選択がある（hist の {j} 番目から {len(hist) - j} 手）')
        mine, n = s['to_play'] == 1, line.n
        try:
            line.own(s, idx) if mine else line.step(s, idx)
        except Over as exc:
            if j != len(hist) - 1:
                raise Mismatch(n if mine else line.n, f'hist の {j} 番目で対局が終わった（記録は {len(hist)} 手）') from exc
            done = True
        except Mismatch as exc:
            if mine:
                raise
            raise Mismatch(line.n, f'この手の前にある相手側の選択（hist の {j} 番目）: {exc}') from exc
    if line.n != len(line.labels):
        raise Mismatch(line.n, f'自分の手の数がそろわない: 再生 {line.n}、labels {len(line.labels)}')
    if done:
        if (won := sess.winner()) is None:
            raise Mismatch(None, '勝敗が付かずに対局が打ち切られた')
        return dict(win=won == 1, done=True)
    s = sess.snapshot()
    if s['turn_count'] != 3 or s['chain_size']:
        raise Mismatch(None, f"hist を使い切っても 2 ターン目が終わっていない（ターン {s['turn_count']}）")
    if not second_goal(s):
        raise Mismatch(None, f"hist を使い切った所が、相手の 3 ターン目の最初のメインフェイズではない（席 {s['to_play']}、フェイズ {s['phase']}、{s['message']}）")
    return end_state(s)


def _fixture(line):
    """自分は別に記録した手、相手は opponent_steps（順番どおり、違えば不合格）、なければパス。→ 1 ターン目が終わった時点の盤面"""
    sess, opp, board, k = line.sess, line.rec.get('opponent_steps') or [], None, 0
    for _ in range(LIMIT):
        s = sess.snapshot()
        if board is None and s['turn_player'] == 1 and s['chain_size'] == 0:
            board = field(s)
        if board is not None and line.n == len(line.labels) and k == len(opp):
            return board
        if s['to_play'] == 0:
            line.own(s)
        elif k < len(opp):
            want = opp[k]
            acts = [sess.ident(a) for a in s['actions']]
            if want['chosen'] not in acts or want.get('turn', s['turn_count']) != s['turn_count'] or want.get('message', s['message']) != s['message']:
                raise Mismatch(line.n, f"この手の前にある相手の手 {k}（{want['chosen']}）が選択肢にない（{s['message']}、ターン {s['turn_count']}）")
            k += 1
            line.step(s, acts.index(want['chosen']), line.n)
        else:
            line.step(s, sess.passive(s), line.n)
    raise Mismatch(line.n, f'{LIMIT} 手を超えても終わらない')


def replay(open_session, rec, arrays):
    """→ dict(ok, step, error, ends)。Unsupported（検査できない）はそのまま出す。"""
    kind = kind_of(rec)
    if rec.get('seed', rec['make']['seed']) != rec['make']['seed']:
        return dict(ok=False, step=None, error=f"seed {rec['seed']} と make の seed {rec['make']['seed']} が違う", ends=[])
    if rec.get('decisions', arrays['labels'].shape[0]) != arrays['labels'].shape[0]:
        return dict(ok=False, step=None, error=f"decisions {rec['decisions']} と labels の {arrays['labels'].shape[0]} 手が違う", ends=[])
    if kind == 'second' and 'result' in rec and {k: rec['end'][k] for k in ('done', 'win')} != RESULTS[rec['result']]:
        return dict(ok=False, step=None, error=f"result {rec['result']} と、終了時の状態 end（done {rec['end']['done']}、win {rec['end']['win']}）が合わない", ends=[])
    if (steps := own_steps(rec)) is None:
        raise Unsupported('自分の手の記録（mine）が未対応の形式')
    sess = open_session(rec['fixture'], rec['make'])
    line = Line(sess, rec, arrays, steps)
    try:
        board = dict(hist=_hist, fixture=_fixture, second=_second_line)[kind](line)
        if len(steps) != line.n:
            raise Mismatch(line.n, f'記録した自分の手は {len(steps)} 手、labels は {line.n} 手')
        if kind == 'second':
            if bad := [k for k in sorted({*board, *rec['end']}) if board.get(k) != rec['end'].get(k)]:
                raise Mismatch(None, '終了時の状態が record.json の end と違う: ' + '、'.join(f"{k} 再生 {board.get(k)} / 記録 {rec['end'].get(k)}" for k in bad))
        elif any(isinstance(c, str) for c in rec['board']):  # 盤面をカード名で書いた手本（自動手本 v20 など）
            board = [_cards().name(c) for c in board]
        if kind != 'second' and sorted(board) != sorted(rec['board']):
            extra, lost = list(board), list(rec['board'])
            for c in rec['board']:
                if c in extra:
                    extra.remove(c)
                    lost.remove(c)
            raise Mismatch(None, f'最終盤面が record.json の board と違う: 再生だけにある {extra}、記録だけにある {lost}')
        if n := sess.lua_errors():
            raise Mismatch(None, f'再生中に Lua エラーが {n} 件')
        return dict(ok=True, step=None, error=None, ends=line.ends)
    except Mismatch as exc:
        return dict(ok=False, step=exc.step, error=str(exc), ends=line.ends)
    finally:
        sess.close()


# ------------------------------------------------------------------ 本物のエンジン（学習用コンテナの中だけ）
class Engine:
    """elf_train を読み込み、手本の書き出しと同じ環境（ClampedEnv + EnvPreprocess）を作る。学習はしない。"""

    def __init__(self, elf_dir):
        run = Path(tempfile.mkdtemp(prefix='verify-replay-'))
        (run / 'config.json').write_text(json.dumps(dict(seed=1, ppo={}, imitation={}, rl={})))
        sys.argv = [str(HERE / 'replay.py'), str(run)]  # elf_train は import のときに argv[1]/config.json を読む
        sys.path.insert(0, str(elf_dir))
        self.T = importlib.import_module('elf_train')
        self.E, self.np = self.T.E, self.T.np

    def loaded(self):
        """実際に読み込んだものの sha256。train_container.sh の既定（gate.engine_sha と gate.observation_sha）と違えば、verify.py が検査を止める。"""
        pins, root = self.E.PINS, Path(self.E.RUNTIME)
        file = lambda x: Path(sys.modules[getattr(x, '__module__', None) or x.__name__].__file__).resolve()
        agent = root.resolve() / 'agent'
        tree = lambda x, d: G.tree_sha(d, '.py') if file(x).is_relative_to(d) else f'別の場所: {file(x)}'
        seen = dict(features=P.file_sha(file(self.T.features)), witness=P.file_sha(file(self.E.v)), entry=P.file_sha(file(self.E)),
                    pins=P.file_sha(file(sys.modules['artmage_pins'])), pilot_data=P.file_sha(file(self.T.PD)),
                    ygoai=tree(self.E.v.EnvPreprocess, agent / 'ygoai'), ygoenv=tree(self.E.v.ygoenv, agent / 'ygoenv/ygoenv'))
        return dict(seen, native=P.file_sha(self.E.LOADED_NATIVE), vocab=P.file_sha(pins['vocabulary'][0]), card_scripts=G.tree_sha(root / 'card-scripts'),
                    cards_cdb=P.file_sha(root / 'agent/assets/locale/ja/cards.cdb'))

    def open(self, fixture, make):
        for k in ('deck1', 'deck2'):
            if not (Path(self.E.META_RUN) / f'decks/{make.get(k)}.ydk').is_file():
                raise Unsupported(f'エンジンのデッキフォルダに {make.get(k)}.ydk がない（ENGINE_DECKS を学習と同じにする）')
        return Session(self, fixture, make)


class Session:
    """1 局。snapshot・row・step・winner・ident・passive・lua_errors・close だけを replay() に見せる。"""

    def __init__(self, engine, fixture, make):
        self.T, self.np, self.native = engine.T, engine.np, engine.E.v.native
        self.ident, self.passive = engine.T.ident, engine.T.passive
        v = engine.E.v
        self.lua0 = self.native.get_lua_error_count()
        self.native.set_benchmark_fixture(fixture)
        env = v.ygoenv.make('YGOPro-v1', env_type='gymnasium', **{k: x for k, x in make.items() if k != 'env_type'})
        env.num_envs = 1
        self.box = dict(env=self.T.ClampedEnv(v.EnvPreprocess(env, skip_mask=True)))
        self.obs, self.info = self.box['env'].reset()

    def snapshot(self):
        return self.native.benchmark_snapshot()

    def row(self):
        out = {k: self.np.asarray(self.obs[k])[0].tobytes() for k in OBS}
        return dict(out, chain=tuple(self.T.features(self.info)[0].tolist()))

    def step(self, idx):
        self.obs, _, term, trunc, self.info = self.box['env'].step(self.np.array([idx], self.np.int32))
        self.won = int(self.info['raw_winner'][0]) if term[0] else None
        return bool(term[0] or trunc[0])

    def winner(self):
        """終局したときの勝者の席。手数の上限などで打ち切られたなら None。"""
        return self.won

    def lua_errors(self):
        return self.native.get_lua_error_count() - self.lua0

    def close(self):
        self.obs = self.info = None  # 参照が残っていると、対局が解放されない
        self.T.E.release(self.box)


def worker(elf_dir):
    """標準入力の仕事を 1 本ずつ再生し、結果を 1 行ずつ返す。エンジンの異常が出たら、そこで終わる（残りは新しいプロセスで続ける）。"""
    tasks = [json.loads(x) for x in sys.stdin]
    out = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    os.dup2(2, 1)  # エンジンや学習側の表示が、結果に混ざらないようにする

    def send(**row):
        out.write(json.dumps(row, ensure_ascii=False) + '\n')
        out.flush()
    engine = Engine(elf_dir)
    send(ready=engine.loaded())
    for t in tasks:
        d = Path(t['path'])
        try:
            if [P.file_sha(d / 'observations.npz'), P.file_sha(d / 'record.json')] != t['sha']:
                raise Unsupported('検査の途中でファイルが変わった')
            res = replay(engine.open, json.loads((d / 'record.json').read_text(encoding='utf-8')), Z.load(d / 'observations.npz'))
        except Unsupported as exc:
            res = dict(uncheckable=str(exc))
        except Exception as exc:
            send(i=t['i'], uncheckable=f'再生中のエラー: {exc!r}')
            raise
        send(i=t['i'], **res)


# ------------------------------------------------------------------ 呼び出し側
def _drive(tasks, elf_dir, expect):
    env = {k: v for k, v in os.environ.items() if k != 'ELF_EVAL_WORKER'} | {'JAX_PLATFORMS': 'cpu'}
    todo, out = list(tasks), {}
    while todo:
        with tempfile.TemporaryFile('w+', encoding='utf-8') as f:
            f.write(''.join(json.dumps(t) + '\n' for t in todo))
            f.seek(0)
            p = subprocess.Popen([sys.executable, '-B', str(HERE / 'replay.py'), '--worker', str(elf_dir)], stdin=f, stdout=subprocess.PIPE,
                                 text=True, encoding='utf-8', env=env)
        ready = None
        with p:
            for line in p.stdout:
                row = json.loads(line)
                if 'ready' in row:
                    ready = row['ready']
                    if bad := G.changed(expect, ready):
                        p.kill()
                        raise Unsupported(f"読み込んだエンジンか観測を作るコードが train_container.sh の標準と違う: {'、'.join(bad)}")
                else:
                    out[row.pop('i')] = row
        if ready is None:
            raise Unsupported(f'再生用のエンジンを読み込めない（学習用コンテナで実行する。終了コード {p.returncode}）')
        left = [t for t in todo if t['i'] not in out]
        if left and p.returncode == 0:
            raise Unsupported('再生プロセスが途中で終わった')
        if left and len(left) == len(todo):  # 1 本も返さずに落ちた。先頭の 1 本が原因
            out[left[0]['i']] = dict(uncheckable=f'再生中にエンジンが落ちた（終了コード {p.returncode}）')
            left = left[1:]
        todo = left
    return out


def run_workers(tasks, elf_dir, expect, jobs=1):
    """tasks: [{i, path, sha}]。expect は gate.engine_sha() と gate.observation_sha() の値。→ {i: 結果}"""
    parts = [x for x in (tasks[k::jobs] for k in range(jobs)) if x]
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max(len(parts), 1)) as ex:
        for got in ex.map(lambda x: _drive(x, elf_dir, expect), parts):
            out |= got
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='verify.py が使う再生プロセス。直接は使わない。')
    ap.add_argument('--worker', required=True, metavar='<elf_train.py のフォルダ>')
    worker(ap.parse_args().worker)
