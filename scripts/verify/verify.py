"""学習前の手本の検査（docs/guard-and-verify-design-2026-12-25.md の項目 1〜4）。使い方と終了コードは README.md。

  verify.py run <run-dir> --entry <train.py> [--only 1,2,3,4] [--jobs N] [--replay-from <json>] [--report-only] [--out <json>]
  verify.py demos <手本フォルダ> --deck <デッキ> [--only 2,3,4] [--jobs N] [--replay-from <json>] [--report-only] [--out <json>]

判定は、学習器が読む observations.npz を正とする。--entry と項目 4 が使えるのは学習用コンテナの中だけ（jax・エンジンが要る）。
それ以外は標準ライブラリだけで動くので、`demos --only 2,3` はホストでも使える。
"""
import argparse
import ast
import collections
import contextlib
import ctypes
import datetime
import gc
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 学習入口が `import verify` などで自分の近くのファイルを読むとき、このフォルダが先に見つからないようにする
sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != HERE]


def sibling(name):
    key = f'ygo_verify_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f'{name}.py')
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


P, Z, G, R = sibling('policy_loader'), sibling('npz'), sibling('gate'), sibling('replay')
REPO, VOCAB, rel, lexical = P.REPO, G.VOCAB, G.rel, G.lexical
ELF_CODE = 'experiments/elfnotes-rl-20261114/code'  # 学習本体 elf_train.py

# ---- observations.npz の列（ygopro.h の _set_obs_card_ / _set_obs_global / _set_obs_action）。番号は 0 始まり
CARD_COLS, GLOBAL_COLS, ACTION_COLS = 41, 23, 12
C_LOC, C_OWNER, C_OVERLAY = 2, 4, 6        # cards_: 0-1 カード番号, 2 場所, 4 持ち主（0 = 自分）, 6 素材
LOC_HAND, LOC_USED = 2, (3, 4, 5, 6)       # 手札 / モンスター・魔法罠・墓地・除外
G_TURN, G_FIRST, G_MY_TURN = 4, 6, 7       # global_: ターン数, 自分がプレイヤー 0 か, 自分のターンか
A_MSG, A_ACT, A_PHASE = 3, 4, 7            # actions_: 1-2 カード番号, 3 メッセージ, 4 行動, 7 フェイズ
ACT_SET, ACT_MSET, PHASE_END = 1, 5, 3
POSITION_MESSAGE = 5                       # pilot_data.POSITION_MESSAGE。学習器はこの手の loss を 0 にする
ARRAYS = ('cards_', 'global_', 'actions_', 'h_actions_', 'chain', 'labels', 'loss', 'message')

TITLES = {1: '評価用の手札が学習側に混ざっていない', 2: '手札誘発をモンスターとしてセットしていない',
          3: '1ターン目終了時に、セットできる罠・速攻魔法を残していない', 4: '手本を再生すると同じ結果になる'}
FIX = {'heldout_overlap': '重複した手本を学習側から外すか、評価セットの手札を引き直す（heldout との重複に例外はない）',
       'eval_seed': 'この対局から作った手本を学習側から外す',
       'hand_mismatch': 'record.json と observations.npz のどちらが正しいかを確かめ、手本を記録し直す',
       'unknown_column': '入口が独自に足した手本を、config の elf_extra_demos か extra_demos から読ませる',
       'unknown_source': '入口が読む手本フォルダを、config の elf_extra_demos か extra_demos に書いたものだけにする',
       'extra_column': 'config の repeat と、入口が同じ手本を読む回数を合わせる',
       'missing_column': 'config の repeat と、入口が同じ手本を読む回数を合わせる。学習に使わない手本は config から外す',
       'column_count_mismatch': 'load_demos() が返す列の本数と名前の個数を一致させる',
       P.HANDTRAP: 'この手本を外すか、手札誘発をセットしない手順で記録し直す',
       P.UNSET: 'End の前に対象のカードをセットする手順で記録し直すか、この手本を外す',
       P.REPLAY: '今のエンジンで手本を記録し直すか、この手本を外す'}
OK, VIOLATION, BAD_CONFIG, UNCHECKABLE = 0, 1, 2, 3


class Uncheckable(Exception):
    """記録不足・未対応の形式（終了コード 3）。"""


def release_memory():
    """使い終わった配列をホストへ返す。glibc は解放済みの領域を抱え続けるので、続けて動かす再生プロセスと合わせて上限を超えてしまう。"""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None).malloc_trim(0)


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise Uncheckable(f'{path}: 読めない: {exc}') from exc


# ------------------------------------------------------------------ 手本
class DemoSet:
    """手本フォルダの 1 区分。<split>-index.json 形式と、クラウンの index.json 形式（<route>-<seed>/）を読む。"""

    def __init__(self, root, split='train', repeat=1, skip_seeds=()):
        self.root, self.split, self.repeat = Path(root).resolve(), split, repeat
        self.index = self.root / f'{split}-index.json'
        plain = split == 'train' and not self.index.exists() and (self.root / 'index.json').exists()
        if plain:
            self.index = self.root / 'index.json'
        self.folder = '' if plain else split  # 手本 1 本ごとのフォルダがある場所
        rows = load_json(self.index)
        try:
            self.demos = [(f"{r['route']}-{r['seed']}", self.root / f"{r['route']}-{r['seed']}") if plain else
                          (r['case_id'], self.root / split / r['case_id'])
                          for r in rows if r['ok'] and not (skip_seeds and int(r['seed']) in skip_seeds)]
        except (KeyError, TypeError) as exc:
            raise Uncheckable(f'{self.index}: 未対応の索引: {exc!r}') from exc
        self.index_sha = P.file_sha(self.index)


def load_arrays(path):
    try:
        a = Z.load(path)
        if missing := [k for k in ARRAYS if k not in a]:
            raise Uncheckable(f'配列がない: {missing}')
        n = a['labels'].shape[0]
        if n == 0 or any(x.shape[0] != n for x in a.values()):
            raise Uncheckable('手の数が配列ごとに違う、または 0')
        for k, cols, dims in (('cards_', CARD_COLS, 3), ('global_', GLOBAL_COLS, 2), ('actions_', ACTION_COLS, 3)):
            if a[k].descr != '|u1' or len(a[k].shape) != dims or a[k].shape[-1] != cols:
                raise Uncheckable(f'{k}: 未対応の形 {a[k].descr} {a[k].shape}')
        return a
    except (Z.FormatError, OSError, KeyError, IndexError) as exc:
        raise Uncheckable(f'observations.npz: {exc}') from exc


def digest(arrays):
    """学習器が使う列としての同一性。loss は load_demos() と同じく、表示形式を選ぶ手を 0 にした値で比べる。"""
    h = hashlib.sha256()
    for k in sorted(set(arrays) - {'turn'}):
        a = arrays[k]
        data = a.data
        if k == 'loss':
            w = len(data) // a.shape[0]
            data = b''.join(bytes(w) if m == POSITION_MESSAGE else data[i * w:(i + 1) * w] for i, m in enumerate(arrays['message'].values()))
        h.update(f'{k}|{a.descr}|{a.shape}|'.encode())
        h.update(data)
    return h.hexdigest()


class Lookup:
    """カード番号（語彙の行番号、1 始まり）と名前からコードへ。"""

    def __init__(self, cards, vocab=VOCAB):
        self.cards = cards
        self.codes = [int(x.split()[0]) for x in Path(vocab).read_text().splitlines() if x.strip()]

    def code(self, hi, lo):
        i = hi * 256 + lo
        if not 1 <= i <= len(self.codes) or self.codes[i - 1] not in self.cards.types:
            raise Uncheckable(f'カード番号 {i} を復号できない')
        return self.cards.norm(self.codes[i - 1])

    def hand(self, items):
        """record.json などの手札（コードかカード名）→ 正規化したコードの昇順。"""
        out = []
        for x in items:
            code = x if type(x) is int else self.cards.by_name.get(x) if isinstance(x, str) else None
            if code not in self.cards.types:
                raise Uncheckable(f'手札のカードを特定できない: {x!r}')
            out.append(self.cards.norm(code))
        return tuple(sorted(out))

    def names(self, codes):
        return [self.cards.name(c) for c in codes]


def fixture_hand(fixture, seat, look):
    """初期配置 [コード, 持ち主, 操作者, 場所, 位置, 表示] の行から、その席の手札 5 枚。5 枚でなければ None。"""
    if not isinstance(fixture, list):
        return None
    try:
        hand = [r[0] for r in fixture if r[1] == seat and r[3] == LOC_HAND]
    except (IndexError, TypeError):
        raise Uncheckable('fixture が未対応の形式') from None
    return look.hand(hand) if len(hand) == 5 else None


def decoded_hand(a, look):
    """最初の自分の選択の観測から初手 5 枚。1 ターン目でない、または自分のカードがもう動いているなら None。"""
    g, c = a['global_'].data, a['cards_']
    if g[G_TURN] != 1:
        return None
    hand = []
    for i in range(c.shape[1]):
        r = c.data[i * CARD_COLS:(i + 1) * CARD_COLS]
        if r[C_OWNER] == 0:
            if r[C_LOC] in LOC_USED:
                return None
            if r[C_LOC] == LOC_HAND and not r[C_OVERLAY]:
                hand.append((r[0], r[1]))
    return tuple(sorted(look.code(*x) for x in hand)) if len(hand) == 5 else None


class Demo:
    """手本 1 本の検査結果。配列は大きいので、必要なものを取り出したら捨てる。"""

    def __init__(self, ds, case, path, look, traps, items, with_digest):
        self.ds, self.case, self.path = ds, case, path
        self.errors = []  # (項目, 理由)。0 = 読めない（全項目）、1 = 手札、2 = 手の中身（項目 2・3）
        self.hand, self.mismatch, self.rec = None, None, {}
        self.msets, self.msets_context, self.ends, self.end_state = [], 0, [], None
        self.digest = self.npz_sha = self.rec_sha = None
        self.kind, self.no_replay, self.decks = None, None, []  # 項目 4: 形式、再生できない理由、エンジンのデッキ名
        try:
            self.npz_sha = P.file_sha(path / 'observations.npz')
            if (path / 'record.json').exists():
                self.rec_sha = P.file_sha(path / 'record.json')
                self.rec = load_json(path / 'record.json')
                if not isinstance(self.rec, dict):
                    raise Uncheckable('record.json がオブジェクトではない')
            a = load_arrays(path / 'observations.npz')
            if with_digest:
                self.digest = digest(a)
        except (Uncheckable, OSError) as exc:
            self.errors.append((0, str(exc)))
            return
        for item, fn in ((1, lambda: self._hand(a, look)), (2, lambda: self._steps(a, look, traps))):
            if item in items or (item == 2 and 3 in items):
                try:
                    fn()
                except Uncheckable as exc:
                    self.errors.append((item, str(exc)))
        if 4 in items:
            try:
                self.kind = R.kind_of(self.rec)
                self.decks = [self.rec['make'].get(k) for k in ('deck1', 'deck2')] if self.kind != 'cf' else []
            except R.Unsupported as exc:
                self.no_replay = str(exc)
        self.rec = {k: self.rec[k] for k in ('source',) if k in self.rec}  # fixture や手順は大きいので、使い終わったら捨てる

    def _hand(self, a, look):
        seat = 0 if a['global_'].data[G_FIRST] == 1 else 1
        seen, fix = decoded_hand(a, look), fixture_hand(self.rec.get('fixture'), seat, look)
        self.hand = seen or fix
        if self.hand is None:
            raise Uncheckable('初手 5 枚を観測からも fixture からも取れない')
        want = [('観測', seen), ('fixture', fix)]
        if isinstance(self.rec.get('hand'), list):
            want.append(('record.json の hand', look.hand(self.rec['hand'])))
        if len({h for _, h in want if h is not None}) > 1:
            self.mismatch = {k: look.names(h) for k, h in want if h is not None}

    def _steps(self, a, look, traps):
        """項目 2・3 で使う手を取り出す。"""
        g, acts, nopt = a['global_'], a['actions_'], a['actions_'].shape[1]
        labels, loss, message = (a[k].values() for k in ('labels', 'loss', 'message'))
        own_first = turn_over = end_context = False
        for t, label in enumerate(labels):
            block = acts.data[t * nopt * ACTION_COLS:(t + 1) * nopt * ACTION_COLS]
            opts = [block[i * ACTION_COLS:(i + 1) * ACTION_COLS] for i in range(nopt)]
            if not 0 <= label < nopt or opts[label][A_MSG] == 0:
                raise Uncheckable(f'手 {t}: ラベル {label} が選択肢を指していない')
            if message[t] != opts[label][A_MSG]:
                raise Uncheckable(f'手 {t}: message {message[t]} が選択肢の {opts[label][A_MSG]} と違う')
            taught = loss[t] > 0 and message[t] != POSITION_MESSAGE
            pick = opts[label]
            if pick[A_ACT] == ACT_MSET:
                code = look.code(pick[1], pick[2])
                if code in traps and taught:
                    self.msets.append((t, label, [code]))
                elif code in traps:
                    self.msets_context += 1
            row = g.data[t * GLOBAL_COLS:(t + 1) * GLOBAL_COLS]
            if row[G_TURN] == 1 and row[G_MY_TURN] == 1:
                own_first = True
                if pick[A_PHASE] == PHASE_END:
                    if not taught:
                        end_context = True
                        continue
                    left = [(i, look.code(o[1], o[2])) for i, o in enumerate(opts) if o[A_MSG] and o[A_ACT] == ACT_SET]
                    self.ends.append((t, label, [(i, c) for i, c in left if look.cards.must_set(c)]))
            else:
                turn_over = turn_over or own_first
        self.end_state = ('checked' if self.ends else 'no_first_turn' if not own_first else 'end_not_taught' if end_context
                          else 'auto_end' if turn_over else 'no_end')


END_STATES = {'checked': '判定した', 'no_first_turn': '対象外: 先攻 1 ターン目の手がない（後攻など）', 'end_not_taught': '対象外: End が学習対象でない',
              'auto_end': '対象外: 選択なしでターンが終わった', 'no_end': '対象外: End を選ぶ前に手本が終わる（自動終了を含む）'}


# ------------------------------------------------------------------ 評価セット
def value_at(obj, key, path):
    for k in key.split('.') if key else ():
        if not isinstance(obj, dict) or k not in obj:
            raise P.PolicyError(f'{path}: 項目 {key!r} がない')
        obj = obj[k]
    return obj


def case_hand(x, look):
    """評価の 1 件（辞書か列）から手札 5 枚。実際に配る fixture を優先する。"""
    if isinstance(x, dict):
        hand = fixture_hand(x.get('fixture'), 0, look)
        if hand:
            return hand
        pool = [x.get(k) for k in ('codes', 'hand', 'hand0')]
    else:
        pool = list(x) if isinstance(x, (list, tuple)) else []
    for h in pool:
        if isinstance(h, (list, tuple)) and len(h) == 5 and all(type(c) is int or isinstance(c, str) for c in h):
            return look.hand(h)
    raise Uncheckable('手札 5 枚を取れない')


def case_name(x, i):
    if isinstance(x, dict):
        return str(next((x[k] for k in ('case_id', 'hand_id', 'route', 'seed') if k in x), i))
    return str(x[0]) if isinstance(x, (list, tuple)) and x and isinstance(x[0], (str, int)) else str(i)


class EvalSet:
    """評価セット 1 つ。役割（heldout・recall）はセットごとに決まり、同じ手札のある別のセットには及ばない。origin = (場所, 区分か項目)。"""

    def __init__(self, name, role, cases, registered, source=None, origin=None):
        self.name, self.role, self.registered, self.source, self.origin = name, role, registered, source, origin
        self.hands, self.errors = [], []
        for case, get in cases:
            try:
                self.hands.append((case, get()))
            except Uncheckable as exc:
                self.errors.append(f'{name}: {case}: {exc}')
        if not cases:
            self.errors.append(f'{name}: 評価の手札が 0 件')


def split_cases(root, split, look, read):
    """read: 読んだファイルの {パス: sha256}（検査証に残す）。"""
    ds = DemoSet(root, split)
    read[ds.index] = ds.index_sha

    def one(case, path):
        d = Demo(ds, case, path, look, (), (1,), False)
        read.update({path / 'observations.npz': d.npz_sha, path / 'record.json': d.rec_sha})
        if d.errors:
            raise Uncheckable(d.errors[0][1])
        if d.mismatch:
            raise Uncheckable(f'手札が記録どうしで一致しない: {d.mismatch}')
        return d.hand
    return [(c, lambda c=c, p=p: one(c, p)) for c, p in ds.demos], ds.index


def file_cases(path, key, look, read):
    path = Path(path)
    read[path] = G.sha_or_none(path)
    if path.suffix == '.jsonl':
        try:
            rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        except (OSError, ValueError) as exc:
            raise Uncheckable(f'{path}: 読めない: {exc}') from exc
    else:
        rows = value_at(load_json(path), key, path)
    if not isinstance(rows, list):
        raise P.PolicyError(f'{path}: {key!r} は配列ではない')
    return [(case_name(x, i), lambda x=x: case_hand(x, look)) for i, x in enumerate(rows)], path


# ------------------------------------------------------------------ 学習入口
class _Ready(BaseException):
    """入口が T.main() を呼んだ。学習を始めずに検査へ戻る（入口の `except Exception` に捕まらないよう BaseException）。"""


class _TrackedNpz:
    """np.load() が返した NpzFile を包み、取り出した配列ごとの読み込み元パスを記録する。"""

    def __init__(self, inner, rp, origins, keep):
        self._inner, self._rp, self._origins, self._keep = inner, rp, origins, keep

    def __getitem__(self, k):
        v = self._inner[k]
        self._origins[id(v)] = self._rp
        self._keep.append(v)
        return v

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *a):
        return self._inner.__exit__(*a)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __iter__(self):
        return iter(self._inner)

    def __contains__(self, k):
        return k in self._inner

    def __len__(self):
        return len(self._inner)


class Opened:
    """with の中で開いた observations.npz の実際の場所と、各配列の読み込み元。監査フックは 1 回だけ入れて使い回す。"""
    active = None

    def __enter__(self):
        if Opened.active is None:
            sys.addaudithook(Opened.hook)
        Opened.active = self.paths = set()
        self.origins, self._keep = {}, []
        self._orig_z = Z.load
        self._np = sys.modules.get('numpy')
        self._orig_np = getattr(self._np, 'load', None) if self._np is not None else None

        def tracked_z(path, *a, **kw):
            res = self._orig_z(path, *a, **kw)
            raw = os.fsdecode(os.fspath(path))
            if os.path.basename(raw) == 'observations.npz':
                rp = os.path.realpath(raw)
                self.paths.add(rp)
                for v in res.values():
                    self.origins[id(v)] = rp
                    self._keep.append(v)
            return res

        Z.load = tracked_z
        if self._orig_np is not None:
            def tracked_np(file, *a, **kw):
                res = self._orig_np(file, *a, **kw)
                if isinstance(file, (str, bytes, os.PathLike)):
                    raw = os.fsdecode(os.fspath(file))
                    if os.path.basename(raw) == 'observations.npz' and hasattr(res, 'files'):
                        rp = os.path.realpath(raw)
                        self.paths.add(rp)
                        return _TrackedNpz(res, rp, self.origins, self._keep)
                return res
            self._np.load = tracked_np
        return self

    def __exit__(self, *_exc):
        Opened.active = ()  # 空の組は「フックは入れたが、記録していない」
        Z.load = self._orig_z
        if self._np is not None and self._orig_np is not None:
            self._np.load = self._orig_np

    @staticmethod
    def hook(event, args):
        if event == 'open' and isinstance(Opened.active, set) and isinstance(args[0], (str, bytes)):
            path = os.fsdecode(args[0])
            if os.path.basename(path) == 'observations.npz':
                Opened.active.add(os.path.realpath(path))

    def origin_of(self, seq):
        found = set()
        for v in seq.values():
            if id(v) in self.origins:
                found.add(self.origins[id(v)])
            elif (base := getattr(v, 'base', None)) is not None and id(base) in self.origins:
                found.add(self.origins[id(base)])
        return next(iter(found)) if len(found) == 1 else None


class Entry:
    """学習入口を読み込み、学習が始まる直前の T.load_demos() と評価の一覧を得る。学習はしない。"""

    def __init__(self, path, run_dir, repo):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise P.PolicyError(f'学習入口がない: {path}')
        elf = self.path.parent if (self.path.parent / 'elf_train.py').exists() else Path(repo) / ELF_CODE
        cwd, ready = os.getcwd(), False
        sys.argv = [str(self.path), str(run_dir)]
        sys.path[:0] = [str(self.path.parent), str(elf)]

        def stop(*_a, **_k):
            raise _Ready
        try:
            self.T = importlib.import_module('elf_train')
            self.T.main, self.T.log = stop, lambda *a, **k: None  # 学習と、実行フォルダのログへの書き込みを止める
            stock_test, stock_cases = getattr(self.T, 'opening_test', None), getattr(self.T, 'opening_cases', None)
            self.mod = self.T
            if self.path != Path(self.T.__file__).resolve():
                spec = importlib.util.spec_from_file_location('ygo_verify_entry', self.path)
                self.mod = sys.modules['ygo_verify_entry'] = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self.mod)
        except _Ready:
            ready = True
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            raise Uncheckable(f'学習入口を読み込めない（学習用コンテナで実行する）: {exc!r}') from exc
        finally:
            os.chdir(cwd)
        if self.mod is not self.T and not any(v is self.T for v in vars(self.mod).values()):
            raise Uncheckable(f'{self.path.name} は elf_train を使っていないので、学習する手本を確かめられない')
        if not ready and self._late_patch():
            raise Uncheckable(f'{self.path.name} は関数の中で load_demos を差し替えるので、読み込むだけでは学習する手本を確かめられない')
        self.own_test = getattr(self.T, 'opening_test', None) is not stock_test
        self.stock_cases = not self.own_test and stock_cases is not None and self.T.opening_cases is stock_cases

    def files(self):
        """学習入口と、同じフォルダから読み込んだコード（学習本体は、使う部分だけを版に入れるので除く）。"""
        elf = Path(self.T.__file__)
        got = {Path(f) for m in list(sys.modules.values()) if (f := getattr(m, '__file__', None))} | {self.path}
        return {f: P.file_sha(f) for f in sorted(got) if f.parent == self.path.parent and f != elf and f.is_file()}

    def _late_patch(self):
        """import では実行されない場所（関数・`if __name__` の中）に load_demos への代入があるか。"""
        tree = ast.parse(self.path.read_text(encoding='utf-8'))
        blocks = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        blocks += [n for n in tree.body if isinstance(n, ast.If) and any(isinstance(x, ast.Name) and x.id == '__name__' for x in ast.walk(n.test))]
        return any(isinstance(t, ast.Attribute) and t.attr == 'load_demos'
                   for b in blocks for n in ast.walk(b) if isinstance(n, ast.Assign) for t in n.targets)

    def columns(self):
        """→ [(名前, 中身の sha256, 読み込み元パス)], 読んだ observations.npz の場所, (列数, 名前数)"""
        try:
            with Opened() as opened:
                seqs, names = self.T.load_demos()
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            raise Uncheckable(f'load_demos() が失敗した: {exc!r}') from exc
        done, out = {}, []
        for s, n in zip(seqs, names):  # repeat の列は同じオブジェクトなので 1 回だけ計算する
            if id(s) not in done:
                done[id(s)] = (digest({k: Z.as_arr(v) for k, v in s.items()}), opened.origin_of(s))
            dig, src = done[id(s)]
            out.append((str(n), dig, src))
        opened._keep.clear()
        return out, opened.paths, (len(seqs), len(names))

    def attr(self, dotted):
        obj = self.mod
        for k in dotted.split('.'):
            if not hasattr(obj, k):
                raise P.PolicyError(f'entry_attr {dotted!r} が {self.path.name} にない')
            obj = getattr(obj, k)
        return list(obj() if callable(obj) else obj)

    def cases(self, additions):
        """入口の展開テストの一覧。(名前, 件の列)。一覧を持たない独自のテストなら None。"""
        try:
            if not self.own_test and hasattr(self.T, 'opening_cases'):
                return 'opening_cases', [dict(r, fixture=t['fixture']) for r, t in self.T.opening_cases('validation', additions)]
            if hasattr(self.mod, 'CASES'):
                return 'CASES', self.attr('CASES')
            fn = getattr(self.mod, 'opening_cases', None)
            if callable(fn) and fn is not getattr(self.T, 'opening_cases', None):
                return 'opening_cases', self.attr('opening_cases')
        except P.PolicyError:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise Uncheckable(f'入口の展開テストの一覧を取れない: {exc!r}') from exc
        return None


# ------------------------------------------------------------------ 検査
class Report:
    def __init__(self, items):
        self.items = items
        self.sections = {k: dict(title=t, status='not_run', violations=[], uncheckable=[], counts={}, notes=[])
                         for k, t in [('columns', '学習する列と、検査した手本の照合'), *((str(i), TITLES[i]) for i in TITLES)]}

    def sec(self, k):
        return self.sections[str(k)]

    def error(self, k, msg, **where):
        self.sec(k)['uncheckable'].append(dict(where, error=msg))

    def close(self, ran):
        for k in map(str, ran):
            s = self.sections[k]
            s['status'] = 'fail' if s['violations'] else 'uncheckable' if s['uncheckable'] else 'pass'

    @property
    def code(self):
        st = [s['status'] for s in self.sections.values()]
        return VIOLATION if 'fail' in st else UNCHECKABLE if 'uncheckable' in st else OK


class Verifier:
    def __init__(self, deck, items, repo, policy_dir, today, jobs=1, replay_from=()):
        self.repo, self.items = Path(repo).resolve(), items
        self.cards = P.CardDB()
        self.policy = P.load_policy(deck, policy_dir, self.cards, today)
        self.look = Lookup(self.cards)
        self.rep = Report(items)
        self.sets, self.demos, self.used = [], [], collections.defaultdict(list)
        self.evals, self.eval_rows, self.config, self.sources, self.locate = [], [], {}, {}, dict
        self.jobs, self.replay_from, self.opponents = jobs, replay_from, []
        self.elf, self.entry, self.versions = self.repo / ELF_CODE / 'elf_train.py', None, None
        self.inputs = dict(eval={}, entry={}, report={})  # 手本のほかに読んだファイル {区分: {パス: sha256}}

    def add_set(self, ds, with_digest):
        if not ds.demos:
            raise Uncheckable(f'{ds.index}: 学習に使う手本が 0 本')
        self.sets.append(ds)
        self.demos += [Demo(ds, c, p, self.look, self.policy.hand_traps, self.items, with_digest) for c, p in ds.demos]

    def where(self, d):
        return dict(demo_set=rel(d.ds.root, self.repo), case=d.case)

    # ---- 例外
    def waived(self, check, d, codes=()):
        """手本 1 本ずつの一時許可があるか。使った許可を記録する。"""
        for w in self.policy.case_waivers:
            if w['check'] == check and (self.repo / w['demo_set']).resolve() == d.ds.root and d.case in w['cases']:
                if w['cases'][d.case] == d.npz_sha:
                    self.used[w['id']].append(dict(self.where(d), cards=self.look.names(sorted(set(codes)))))
                    return True
                item = next(k for k, v in P.CHECKS.items() if v == check)
                self.rep.sec(item)['notes'].append(f"一時許可 {w['id']} は {d.case} の中身が承認時と違うので無効")
        return False

    def excused(self, check, d, codes):
        """違反するカードのうち、例外で許すもの。使った例外を記録する。"""
        if self.waived(check, d, codes):
            return set(codes)
        left = set()
        for x in self.policy.rule_exceptions:
            hit = set(codes) & x['codes'] if x['check'] == check else set()
            if hit:
                self.used[x['id']].append(dict(self.where(d), cards=self.look.names(sorted(hit))))
                left |= hit
        return left

    # ---- 項目 2・3
    def check_steps(self):
        for d in self.demos:
            for item, msg in (e for e in d.errors if e[0] != 1):
                for i in self.items:
                    if item == 0 or i in (2, 3):
                        self.rep.error(i, msg, **self.where(d))
        ok = [d for d in self.demos if not any(e[0] != 1 for e in d.errors)]
        if 2 in self.items:
            s = self.rep.sec(2)
            for d in ok:
                for t, label, codes in d.msets:
                    if not set(codes) - self.excused(P.HANDTRAP, d, codes):
                        continue
                    s['violations'].append(dict(self.where(d), kind=P.HANDTRAP, step=t, chosen=label, cards=self.look.names(codes), codes=codes,
                                                options=[f'選択肢 {label}: MSet {self.look.names(codes)[0]}'], fix=FIX[P.HANDTRAP]))
            s['counts'] = {'手本': len(ok), '学習対象でない手のセット（記録のみ）': sum(d.msets_context for d in ok)}
        if 3 in self.items:
            s = self.rep.sec(3)
            for d in ok:
                for t, label, left in d.ends:
                    if not left:
                        continue
                    excused = self.excused(P.UNSET, d, [c for _, c in left])
                    bad = [(i, c) for i, c in left if c not in excused]
                    if bad:
                        codes = sorted({c for _, c in bad})
                        s['violations'].append(dict(self.where(d), kind=P.UNSET, step=t, chosen=label, cards=self.look.names(codes), codes=codes,
                                                    options=[f'選択肢 {i}: Set {self.cards.name(c)}' for i, c in bad], fix=FIX[P.UNSET]))
            n = collections.Counter(d.end_state for d in ok)
            s['counts'] = {'手本': len(ok), **{v: n[k] for k, v in END_STATES.items() if n[k]}}
            if ok and not n['checked']:
                s['notes'].append('全件が対象外。1 ターン目の End を教える手本が 1 本もない')

    # ---- 項目 4
    def check_replay(self):
        s, n, tasks, by_i = self.rep.sec(4), collections.Counter(), [], {}
        known = self.known_replays()
        for i, d in enumerate(self.demos):
            if any(e[0] == 0 for e in d.errors):  # 読めない手本は check_steps が記録済み
                continue
            if d.no_replay:
                self.rep.error(4, d.no_replay, **self.where(d))
            elif d.kind == 'cf':
                n['対局の途中（専用の検査の報告と照合）'] += 1
                try:
                    rec = load_json(d.path / 'record.json')
                    self.inputs['report'] |= R.check_cf(d.ds.root, d.ds.split, d.ds.index, d.case, rec, d.npz_sha, d.rec_sha)
                except R.Unsupported as exc:
                    self.rep.error(4, str(exc), **self.where(d))
                except R.Mismatch as exc:
                    self.differs(d, None, str(exc))
            elif (d.npz_sha, d.rec_sha) in known:
                n['再生済み（--replay-from）'] += 1
            else:
                by_i[i] = d
                tasks.append(dict(i=i, path=str(d.path), sha=[d.npz_sha, d.rec_sha]))
        odd = []
        if tasks:
            try:
                got = R.run_workers(tasks, self.elf.parent, self.versions['engine'] | self.versions['observation'], self.jobs)
            except R.Unsupported as exc:
                raise Uncheckable(f'項目 4: {exc}') from exc
            for i, d in by_i.items():
                r = got[i]
                if 'uncheckable' in r:
                    self.rep.error(4, r['uncheckable'], **self.where(d))
                    continue
                n['再生した'] += 1
                if not r['ok']:
                    self.differs(d, r['step'], r['error'])
                elif 3 in self.items:
                    odd += self.compare_end(d, r['ends'])
        if odd:
            s3 = self.rep.sec(3)
            s3['state_differences'] = odd
            s3['notes'].append(f"補助確認: 再生した局面の手札・魔法罠ゾーンから数えた伏せられるカードが、エンジンの選択肢と違う手本 {len(odd)} 本"
                               f"（判定は選択肢による）: {G.some(f'{x['case']} 手札から {x['state']} / 選択肢 {x['offered']}' for x in odd)}")
        s['counts'] = {'手本': len(self.demos), **n}

    def differs(self, d, step, msg):
        if not self.waived(P.REPLAY, d):
            self.rep.sec(4)['violations'].append(dict(self.where(d), kind=P.REPLAY, **({} if step is None else {'step': step}), detail=msg, cards=[],
                                                      fix=FIX[P.REPLAY]))

    def compare_end(self, d, ends):
        """項目 3 の補助確認。End を選ぶ直前の手札と魔法・罠ゾーンの空きから、伏せられるカードを数える。"""
        offered, out = {t: {c for _, c in left} for t, _, left in d.ends}, []
        for e in ends:
            hand = {self.cards.norm(c) for c in e['hand']} if e['free'] > 0 else set()
            state = {c for c in hand if c in self.cards.types and self.cards.must_set(c)}
            if e['step'] in offered and state != offered[e['step']]:
                out.append(dict(self.where(d), step=e['step'], state=self.look.names(sorted(state)), offered=self.look.names(sorted(offered[e['step']]))))
        return out

    def known_replays(self):
        """--replay-from の結果のうち、同じエンジン・観測を作るコード・検査コードで再生に合格した手本（中身の sha256）。"""
        out = set()
        for path in self.replay_from:
            cert, why = G.read_cert(path)
            if why:
                raise P.PolicyError(f'--replay-from: {why}')
            old, now = cert['versions'], self.versions
            bad = [k for k in ('code', 'engine', 'observation') if old[k] != now[k]] + [f'デッキ {k}' for k in old['decks'] if k in now['decks'] and old['decks'][k] != now['decks'][k]]
            bad += ['elf_train の再生部分'] if old['elf_train']['replay'] != now['elf_train']['replay'] else []
            if bad or cert['report_only'] or cert['checks']['4']['status'] != 'pass':
                self.rep.sec(4)['notes'].append(f"--replay-from {path} は使わない: {('今と違う: ' + '、'.join(bad)) if bad else '項目 4 に合格した結果ではない'}")
                continue
            waived = {(u['demo_set'], u['case']) for x in cert['exceptions'] if x['check'] == P.REPLAY for u in x['uses']}
            out |= {tuple(sha) for ds in cert['demo_sets'] for case, sha in ds['files'].items() if (ds['path'], case) not in waived}
        return out

    # ---- 項目 1
    def check_hands(self, cfg):
        s = self.rep.sec(1)
        by_hand = collections.defaultdict(list)
        for d in self.demos:
            for _, msg in (e for e in d.errors if e[0] == 1):
                self.rep.error(1, msg, **self.where(d))
            if d.mismatch:
                s['violations'].append(dict(self.where(d), kind='hand_mismatch', hands=d.mismatch, cards=[], fix=FIX['hand_mismatch']))
            if d.hand:
                by_hand[d.hand].append(d)
        for e in self.evals:
            for msg in e.errors:
                self.rep.error(1, msg)
            hits = [(case, h) for case, h in e.hands if h in by_hand]
            self.eval_rows.append(dict(name=e.name, role=e.role, registered=e.registered, hands=len(e.hands), overlap=len(hits),
                                       sha256=P.file_sha(e.source) if e.source else None))
            if e.role == 'recall':
                continue
            for case, h in hits:
                for d in by_hand[h]:
                    s['violations'].append(dict(self.where(d), kind='heldout_overlap', eval_set=e.name, eval_case=case, cards=self.look.names(h),
                                                hand=f"{self.policy.family}:{'-'.join(map(str, h))}", fix=FIX['heldout_overlap']))
        seeds = {}
        for seed, pairs, name in [(cfg['seed'], int(cfg.get('rl', {}).get('eval_pairs') or 0), 'config の seed'),
                                  *((x['seed'], x['pairs'], f"policy の eval_seeds {x['seed']}") for x in self.policy.eval_seeds)]:
            for x in [seed + 99, *Z.deal_seeds(seed + 99, pairs)]:  # elf_train: 評価は seed + 99 から対局ごとの配牌シードを引く
                seeds.setdefault(x, name)
        games = 0
        for d in self.demos:
            src = d.rec.get('source')
            if isinstance(src, dict) and 'seed' in src:
                games += 1
                if src['seed'] in seeds:
                    s['violations'].append(dict(self.where(d), kind='eval_seed', seed=src['seed'], eval_set=seeds[src['seed']], cards=[],
                                                fix=FIX['eval_seed']))
        s['counts'] = {'手本': len(self.demos), '初手の種類': len(by_hand), '対局から作った手本': games, '評価対局のシード': len(seeds)}

    def add_eval(self, name, role, make, registered, origin=None):
        try:
            cases, source = make()
        except Uncheckable as exc:
            if registered:
                raise P.PolicyError(f'評価セットを読めない: {name}: {exc}') from exc
            self.rep.error(1, str(exc))
            return
        self.evals.append(EvalSet(name, role, cases, registered, source, origin))

    def collect_evals(self, cfg, entry):
        """policy に登録した評価セットと、この学習が使う評価セット。登録のないものは heldout とみなす。"""
        known, self.read = set(), self.inputs['eval']
        found = G.eval_sources(cfg, self.policy, self.repo)
        for ds in self.sets:
            train = {s.split for s in self.sets if s.root == ds.root}
            for name in G.indexes(ds.root):
                if name == 'opening-cases.json':
                    found.append((ds.root / name, '', False, 'heldout', False))
                elif name != 'index.json' and (split := name.removesuffix('-index.json')) not in train:
                    found.append((ds.root, split, True, 'heldout', False))
        for path, sel, is_split, role, registered in found:  # 登録済みが先。登録済みと同じ場所なら、登録した役割を使う
            path = path.resolve()
            if (path, sel) in known and not registered:
                continue
            known.add((path, sel))
            self.add_eval(f'{rel(path, self.repo)}' + (f' [{sel}]' if sel else ''), role,
                          lambda p=path, v=sel, fn=split_cases if is_split else file_cases: fn(p, v, self.look, self.read), registered, (path, sel))
        for path in G.opening_deck_files(cfg, self.repo):
            self.read[path] = G.sha_or_none(path)
            if self.read[path] is None:
                raise P.PolicyError(f'展開テストの相手デッキがない: {path}')
        if entry is None:
            return
        attrs = {x['entry_attr']: x['role'] for x in self.policy.eval_sets if 'entry_attr' in x}
        for a, role in attrs.items():
            self.add_eval(f'学習入口の {a}', role, lambda a=a: ([(case_name(x, i), lambda x=x: case_hand(x, self.look))
                                                          for i, x in enumerate(entry.attr(a))], None), True)
        additions = {}
        if self.policy.deck == 'ElfnotesKewlTune':
            path = self.repo / (cfg.get('elf_opening_additions') or G.ELF_ADDITIONS)
            additions, self.read[path] = load_json(path), G.sha_or_none(path)
        got = entry.cases(additions)
        if got is None:
            if self.evals:
                self.rep.sec(1)['notes'].append('入口の展開テストは独自で、手札の一覧（CASES・opening_cases）を持たない。索引と policy の評価セットだけを照合した')
            else:
                self.rep.error(1, '評価用の手札が 1 件も分からない。policy の eval_sets に登録する')
        elif got[0] not in attrs:
            # 標準の opening_cases が上の評価セットから読んだ件（名前も手札も同じ）は、そのセットの役割で判定済み。ほかは登録漏れとして heldout で調べる。
            # 手札が同じだけの件は除かない（recall の役割が、登録していない評価に及ばないようにする）
            judged = self.stock_origins(cfg, entry) if entry.stock_cases else collections.Counter()
            rest = EvalSet(f'学習入口の {got[0]}（未登録）', 'heldout',
                           [(case_name(x, i), lambda x=x: case_hand(x, self.look)) for i, x in enumerate(got[1])], False)
            own = []
            for x in rest.hands:
                if judged[x]:
                    judged[x] -= 1
                else:
                    own.append(x)
            rest.hands = own
            if rest.hands or rest.errors:
                self.evals.append(rest)

    def stock_origins(self, cfg, entry):
        """elf_train.opening_cases が返す件の出所。→ {(件の名前, 手札): 数}。手札の追加の評価では、名前の前にフォルダ名が付く。"""
        where = [(Path(entry.T.base_demo_dir()), '')]
        where += [(self.repo / d, f'{Path(d).name}:') for k in ('elf_hand_opening_validation', 'elf_ht_opening_validation') for d in cfg.get(k, [])]
        if self.policy.deck == 'ElfnotesKewlTune':
            where.append((self.repo / (cfg.get('elf_opening_additions') or G.ELF_ADDITIONS), ''))
        sets = {e.origin: e for e in self.evals if e.origin}
        return collections.Counter((prefix + case, hand) for path, prefix in where if (e := sets.get((path.resolve(), 'validation'))) for case, hand in e.hands)

    # ---- 学習する列との照合
    def check_columns(self, entry):
        s = self.rep.sec('columns')
        if entry is None:
            self.rep.error('columns', '--entry がないので、学習入口が実際に読む手本と照合していない')
            return
        cols, opened, (n_seqs, n_names) = entry.columns()
        release_memory()
        if n_seqs != n_names:
            s['violations'].append(dict(demo_set='不明', case='load_demos', kind='column_count_mismatch', cards=[],
                                        detail=f'load_demos() の列 {n_seqs} 本と名前 {n_names} 個が合わない', fix=FIX['column_count_mismatch']))
        # 列は（読み込み元パス, 手本の名前, 中身）で数える。期待する数は config の repeat の合計。名前に付く #1 などは、入口が付けた繰り返しの番号
        want, got, where = collections.Counter(), collections.Counter(), {}
        unread, names = set(), {d.case for d in self.demos}
        for d in self.demos:
            rp = os.path.realpath(d.path / 'observations.npz')
            if d.digest:
                want[rp, d.case, d.digest] += d.ds.repeat
                where.setdefault((rp, d.case, d.digest), d)
            else:
                unread.add((rp, d.case))
                self.rep.error('columns', d.errors[0][1], **self.where(d))
        for name, x, src in cols:
            norm = name if name in names else re.sub(r'#\d+$', '', name)
            got[src, norm, x] += 1
        for key in {**got, **want}:
            n, m, d = got[key], want[key], where.get(key)
            kind = 'unknown_column' if d is None else 'extra_column' if n > m else 'missing_column' if n < m else None
            if kind and not (d is None and (key[0], key[1]) in unread):
                s['violations'].append(dict(self.where(d) if d else dict(demo_set=rel(key[0], self.repo) if key[0] else '不明', case=key[1]),
                                            kind=kind, cards=[],
                                            detail=f'config では {m} 列、学習入口が読んだのは {n} 列', fix=FIX[kind]))
        # 中身と名前が同じでも、検査していない場所から読んでいれば、後でそのファイルだけが変わっても気づけない
        files = {os.path.realpath(d.path / 'observations.npz'): d for d in self.demos}
        for path in sorted(opened - set(files)):
            s['violations'].append(dict(demo_set='不明', case=Path(path).parent.name, kind='unknown_source', cards=[], fix=FIX['unknown_source'],
                                        detail=f'検査していない手本を読んだ: {rel(path, self.repo)}'))
        for path in sorted(set(files) - opened):
            d = files[path]
            if d.digest and got[path, d.case, d.digest]:  # 列がないものは missing_column に出ている
                s['violations'].append(dict(self.where(d), kind='unknown_source', cards=[], fix=FIX['unknown_source'],
                                            detail='列はあるのに、load_demos() がこの手本のファイルを読んでいない'))
        s['counts'] = {'列': n_seqs, '照合できた列': sum((got & want).values()), '手本': len(self.demos)}

    # ---- 実行
    def run(self, run_dir, cfg, entry_path):
        entry = Entry(entry_path, run_dir, self.repo) if entry_path else None
        if entry:
            self.elf, self.entry, self.inputs['entry'] = Path(entry.T.__file__), rel(entry.path, self.repo), entry.files()
        if entry and getattr(entry.T, 'LEARNER_DECK', self.policy.deck) != self.policy.deck:
            raise P.PolicyError(f'config の start.deck {self.policy.deck!r} と入口の学習デッキ {entry.T.LEARNER_DECK!r} が違う')
        try:
            base = self.entry_base(run_dir, cfg, entry)
            self.locate = lambda: G.sources(cfg, run_dir, self.policy, self.repo, base)
            self.opponents, self.sources = G.opponent_decks(cfg), self.locate()
            sets = G.demo_sources(cfg, run_dir, self.repo, base)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise P.PolicyError(f'config の手本・評価の書き方が未対応: {exc!r}') from exc
        for path, split, repeat, skip in sets:
            self.add_set(DemoSet(path, split, repeat, skip), entry is not None)
        if not self.sets:
            raise Uncheckable('学習に使う手本フォルダが config から分からない（--entry を付ける）')
        self.check_columns(entry)
        self.config = G.config_view(cfg)
        self.versions = self.measure()
        if lost := [d for d in self.opponents if self.versions['decks'][d] is None]:
            raise P.PolicyError(f"config の opponents のデッキがエンジンのデッキフォルダにない（ENGINE_DECKS を学習と同じにする）: {'、'.join(lost)}")
        self.check_steps()
        if 1 in self.items:
            self.collect_evals(cfg, entry)
            self.check_hands(cfg)
        self.finish(['columns', *self.items])

    def measure(self):
        """エンジンなどの版。デッキは、コンテナの中では ENGINE_DECKS が載っている場所を見る。"""
        got = G.versions(self.elf, G.MOUNTED_DECKS, [self.policy.deck, *self.opponents, *(str(k) for d in self.demos for k in d.decks)], self.repo)
        return dict(got, policy=self.policy.files)

    def finish(self, ran):
        if 4 in self.items:
            if lost := {k: v for k in ('engine', 'observation', 'elf_train') if None in (v := self.versions[k]).values()}:
                raise Uncheckable(f'エンジン・観測を作るコード・学習本体の版を調べられない: {lost}')
            self.check_replay()
        if self.measure() != self.versions or self.locate() != self.sources:
            raise Uncheckable('検査の途中で、エンジン・デッキ・検査コード・手本や評価セットの場所のどれかが変わった。もう一度検査する')
        self.rep.close(ran)

    def entry_base(self, run_dir, cfg, entry):
        """学習入口が、config から分かる場所と違う基本の手本フォルダを読むときの、そのパス。同じなら None。"""
        if entry is None or isinstance(cfg.get('demos'), str):  # クラウンの入口は base_demo_dir() を使わない
            return None
        base, known = Path(entry.T.base_demo_dir()), G.config_base(cfg, Path(run_dir), self.repo)
        if known and base.resolve() == known.resolve():
            return None
        return lexical(base, self.repo) if known or (base / f"{cfg.get('train_split', 'train')}-index.json").exists() else None

    def run_demos(self, demo_dir):
        self.add_set(DemoSet(demo_dir), False)
        self.versions = self.measure()
        self.check_steps()
        self.finish(self.items)

    # ---- 出力
    def result(self, mode, target, report_only):
        exceptions = []
        for x in [*self.policy.rule_exceptions, *self.policy.case_waivers]:
            uses = self.used.get(x['id'], [])
            exceptions.append({k: x.get(k) for k in ('id', 'check', 'reason', 'approved_by', 'approved_on', 'expires', 'review_on')}
                              | dict(demos=len({(u['demo_set'], u['case']) for u in uses}), uses=uses))
        sets = []
        for ds in self.sets:
            files = {d.case: [d.npz_sha, d.rec_sha] for d in self.demos if d.ds is ds}
            sets.append(dict(path=rel(ds.root, self.repo), split=ds.split, index=ds.index.name, folder=ds.folder, repeat=ds.repeat, index_sha256=ds.index_sha, demos=len(files), files=files,
                             digest=hashlib.sha256(json.dumps([ds.index_sha, files], sort_keys=True).encode()).hexdigest()))
        code = self.rep.code
        passed = {k for k, s in self.rep.sections.items() if s['status'] == 'pass'}
        res = dict(schema=G.SCHEMA, tool='scripts/verify/verify.py', mode=mode, target=rel(target, self.repo), deck=self.policy.deck, report_only=report_only,
                    created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    result={OK: 'pass', VIOLATION: 'fail', UNCHECKABLE: 'uncheckable'}[code], exit_code=code, items=list(self.items),
                    complete=mode == 'run' and not report_only and list(self.items) == G.ITEMS and passed == set(self.rep.sections),
                    checks=self.rep.sections, eval_sets=self.eval_rows, exceptions=exceptions, policy_notices=self.policy.notices,
                    config=self.config, sources=self.sources, demo_sets=sets, entry=self.entry,
                    inputs={k: {lexical(f, self.repo): sha for f, sha in v.items()} for k, v in self.inputs.items()}, versions=self.versions)
        res = json.loads(json.dumps(res, ensure_ascii=False))
        return dict(res, seal=G.seal(res))


def show(res, out=print, examples=5):
    """画面用の要約。同じ種類の違反は件数でまとめる。"""
    mark = {'pass': '合格', 'fail': '違反', 'uncheckable': '検査できない', 'not_run': '未実施'}
    out(f"{res['deck']} {res['target']}" + ('（--report-only: 学習開始の検査証にはならない）' if res['report_only'] else ''))
    for k, s in res['checks'].items():
        if s['status'] == 'not_run':
            continue
        out(f"\n[{mark[s['status']]}] {'項目 ' + k + ': ' if k != 'columns' else ''}{s['title']}")
        if s['counts']:
            out('  ' + '、'.join(f'{a} {b}' for a, b in s['counts'].items()))
        if k == '1':
            for e in res['eval_sets']:
                out(f"  評価セット {e['role']}{'' if e['registered'] else '（未登録）'}: {e['name']} — 手札 {e['hands']}、学習側と重複 {e['overlap']}")
        if s['violations']:
            out(f"  違反は合計 {len({(v['demo_set'], v['case']) for v in s['violations']})} 本")
        groups = collections.defaultdict(list)
        for v in s['violations']:
            groups[(v['kind'], v.get('eval_set'), tuple(v['cards']) if v['kind'] != 'heldout_overlap' else ())].append(v)
        for (kind, eval_set, cards), rows in sorted(groups.items(), key=lambda x: -len(x[1])):
            n = len({(v['demo_set'], v['case']) for v in rows})
            out(f"  違反 {n} 本: {kind}" + (f'「{eval_set}」' if eval_set else '') + (f" {'、'.join(cards)}" if cards else ''))
            for v in rows[:examples]:
                more = [f"手 {v['step']}（0 始まり）" + (f"で選択肢 {v['chosen']} を選択" if 'chosen' in v else '')] if 'step' in v else []
                more += [v['detail']] if 'detail' in v else []
                more += [' / '.join(v['options'])] if 'options' in v else []
                more += [f"評価の {v['eval_case']}（{'、'.join(v['cards'])}）"] if 'eval_case' in v else []
                more += [f"{a}: {'、'.join(b)}" for a, b in v.get('hands', {}).items()] + ([f"対局シード {v['seed']}"] if 'seed' in v else [])
                out(f"    {v['case']}: {'; '.join(more)}")
            if len(rows) > examples:
                out(f'    ほか {len(rows) - examples} 件')
            out(f"    直し方: {rows[0]['fix']}")
        errs = collections.defaultdict(list)
        for v in s['uncheckable']:
            errs[v['error']].append(v.get('case'))
        for msg, cases in sorted(errs.items(), key=lambda x: -len(x[1]))[:examples]:
            out(f"  検査できない {len(cases)} 件: {msg}" + (f"（{', '.join(cases[:3])}）" if cases[0] else ''))
        if len(errs) > examples:
            out(f'  検査できない理由はほかに {len(errs) - examples} 種類')
        for n in dict.fromkeys(s['notes']):
            out(f'  注意: {n}')
    for x in res['exceptions']:
        until = x['expires'] or f"なし（見直し {x['review_on']}）"
        out(f"\n例外 {x['id']}: " + (f"{x['demos']} 本で使用" if x['demos'] else '注意: 使われなかった') + f"。理由: {x['reason']}。期限: {until}")
    for n in res['policy_notices']:
        out(f'注意: {n}')


def write_json(path, obj):
    tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def parse(argv):
    ap = argparse.ArgumentParser(prog='verify.py', description='学習前の手本の検査。終了コードは README.md。')
    sub = ap.add_subparsers(dest='mode', required=True)
    run, demos = sub.add_parser('run', help='学習設定 1 件'), sub.add_parser('demos', help='手本フォルダ 1 つ')
    run.add_argument('target')
    run.add_argument('--entry', help='学習入口（train.py）。ないと、学習する列と照合できないので合格にならない')
    demos.add_argument('target')
    demos.add_argument('--deck', required=True)
    for p, items in ((run, '1,2,3,4'), (demos, '2,3,4')):
        p.add_argument('--only', default=items, help=f'検査する項目（既定 {items}）')
        p.add_argument('--report-only', action='store_true', help='検査証を作らない。--out があればそこへ結果を書く')
        p.add_argument('--out', help='結果の JSON')
        p.add_argument('--jobs', type=int, default=1, help='項目 4 の並列数（既定 1）。1 本ごとにエンジンのプロセスが増える')
        p.add_argument('--replay-from', action='append', default=[], metavar='<json>',
                       help='項目 4 に合格した以前の結果。エンジンと手本が同じなら再生を省く（何度でも指定できる）')
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error('--jobs は 1 以上')
    allowed = {'run': '1234', 'demos': '234'}[a.mode]
    got = a.only.split(',')
    if not got or any(x not in list(allowed) for x in got):
        ap.error(f"--only は {','.join(allowed)} から選ぶ: {a.only!r}")
    a.items = sorted({int(x) for x in got})
    if a.mode == 'run' and a.out and not a.report_only:
        ap.error('run の検査証は <run-dir>/verify.json に書く。--out は --report-only と一緒に使う')
    if a.report_only and a.out and Path(a.out).name == 'verify.json':
        ap.error('--report-only の結果を verify.json には書けない')
    return a


def main(argv=None, *, repo=REPO, policy_dir=P.POLICY_DIR, today=None):
    try:
        a = parse(argv)
    except SystemExit as exc:
        return exc.code or 0
    try:
        target = Path(a.target).resolve()
        if not target.is_dir():
            raise P.PolicyError(f'フォルダがない: {a.target}')
        out = Path(a.out).resolve() if a.out else target / 'verify.json' if a.mode == 'run' and not a.report_only else None
        store = Path(repo) / 'verification/demo-sets' if a.mode == 'demos' and not a.report_only and not out else None
        folder = out.parent if out else store
        while folder and store and not folder.exists():
            folder = folder.parent
        if folder and not os.access(folder, os.W_OK | os.X_OK):
            raise P.PolicyError(f'結果を書けない: {folder}（demos は --out で書き込めるフォルダを指定する）')
        if a.mode == 'run':
            cfg = P.read_json(target / 'config.json')
            deck = cfg.get('start', {}).get('deck') if isinstance(cfg, dict) and isinstance(cfg.get('start'), dict) else None
            if not isinstance(deck, str) or type(cfg.get('seed')) is not int:
                raise P.PolicyError(f'{target}/config.json に start.deck か seed がない')
            v = Verifier(deck, a.items, repo, policy_dir, today, a.jobs, a.replay_from)
            with contextlib.redirect_stdout(sys.stderr):  # 入口の表示を結果に混ぜない
                v.run(target, cfg, a.entry)
        else:
            v = Verifier(a.deck, a.items, repo, policy_dir, today, a.jobs, a.replay_from)
            v.run_demos(target)
        res = v.result(a.mode, target, a.report_only)
    except P.PolicyError as exc:
        print('\n'.join(f'設定の誤り: {x}' for x in exc.problems), file=sys.stderr)
        return BAD_CONFIG
    except Uncheckable as exc:
        print(f'検査できない: {exc}', file=sys.stderr)
        return UNCHECKABLE
    show(res)
    if store:
        store.mkdir(parents=True, exist_ok=True)
        out = store / f"{res['demo_sets'][0]['digest']}.json"
    if out:
        write_json(out, res)
    print(f"\n結果: {res['result']}（終了コード {res['exit_code']}）" + (f' 詳細: {out}' if out else ' 詳細を残すには --out <json>'))
    return res['exit_code']


if __name__ == '__main__':
    sys.exit(main())
