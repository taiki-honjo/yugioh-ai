"""policy/*.json（手札誘発の一覧、デッキ別の例外と評価セット）の読み込みと検査。

標準ライブラリだけで、このファイル単体で動く。`python3 -I` では隣のファイルを import できないので、gate.py からは
importlib.util.spec_from_file_location で読み込む（verify.py の `sibling` と同じ）。
  python3 -I scripts/verify/policy_loader.py [<デッキ> ...]   # 例外ファイルだけを検査する。既定は全デッキ
誤りが 1 つでもあれば PolicyError（終了コード 2）。使わない項目や綴り違いも誤りにし、例外が黙って無効になるのを防ぐ。
"""
import datetime
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
POLICY_DIR = HERE / 'policy'
CDB = REPO / 'experiments/card-expansion-20261119/runtime-overlay/locale/ja/cards.cdb'  # 学習用コンテナが使う版

HANDTRAP, UNSET, REPLAY, LEAK = 'handtrap_monster_set', 'unset_spell_trap', 'replay_mismatch', 'eval_hand_leak'
CHECKS = {1: LEAK, 2: HANDTRAP, 3: UNSET, 4: REPLAY}
RULE_CHECKS, WAIVER_CHECKS = (HANDTRAP, UNSET), (HANDTRAP, UNSET, REPLAY)
ROLES = ('heldout', 'recall')
MAX_WAIVER_DAYS = 30
TRAP, QUICK_PLAY = 0x4, 0x10002
WILD = {'*', 'all', 'any', '全て', 'すべて', '全件', '全手本', '全カード'}


class PolicyError(Exception):
    exit_code = 2

    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__('\n'.join(self.problems))


def today_jst():
    """承認日・期限は日本の日付で書く（コンテナの時計は UTC）。"""
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).date()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


class CardDB:
    def __init__(self, path=CDB):
        self.path = Path(path)
        if not self.path.is_file():
            raise PolicyError(f'cards.cdb がない: {path}')
        db = sqlite3.connect(f'{self.path.resolve().as_uri()}?immutable=1', uri=True)  # パスの ? や # で immutable が外れないよう符号化する
        try:
            self.names = dict(db.execute('select id, name from texts'))
            rows = db.execute('select id, alias, type from datas').fetchall()
        except sqlite3.Error as exc:
            raise PolicyError(f'{path}: cards.cdb を読めない: {exc}') from exc
        finally:
            db.close()
        self.types = {i: t for i, _, t in rows}
        # 別イラストだけを元のコードにそろえる。alias は「ルール上同名」の別カードにも付くので、名前が同じものに限る（= ad_core.norm）
        self.alias = {i: a for i, a, _ in rows if a and self.names.get(a) == self.names.get(i)}
        self.by_name = {}
        for i in sorted(self.types, reverse=True):
            if i not in self.alias and i in self.names:
                self.by_name[self.names[i]] = i

    def norm(self, code):
        return self.alias.get(int(code), int(code))

    def name(self, code):
        return self.names.get(code, f'不明なカード {code}')

    def must_set(self, code):
        """罠か速攻魔法。"""
        t = self.types[code]
        return bool(t & TRAP) or t & QUICK_PLAY == QUICK_PLAY


def read_json(path):
    def unique(pairs):
        keys = [k for k, _ in pairs]
        if dup := sorted({k for k in keys if keys.count(k) > 1}):
            raise ValueError(f'同じ項目が 2 回ある: {dup}')
        return dict(pairs)
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:  # JSONDecodeError・UnicodeDecodeError は ValueError
        raise PolicyError(f'{path}: 読めない: {exc}') from exc


class Checker:
    """1 ファイル分の検査。誤りは最後にまとめて出す。"""

    def __init__(self, name, cards, today):
        self.name, self.cards, self.today, self.errs, self.notices, self.ids = name, cards, today, [], [], set()

    def err(self, where, msg):
        self.errs.append(f'{self.name}: {where}: {msg}')

    def fields(self, x, where, required, optional=()):
        if not isinstance(x, dict):
            self.err(where, 'オブジェクトではない')
            return False
        for k in required:
            if k not in x:
                self.err(where, f'{k} がない')
        if extra := sorted(set(x) - set(required) - set(optional)):
            self.err(where, f'知らない項目 {extra}')
        return all(k in x for k in required)

    def rows(self, x, where):
        if not isinstance(x, list):
            self.err(where, '配列ではない')
            return []
        return x

    def text(self, x, k, where):
        if not isinstance(x.get(k), str) or not x[k].strip():
            self.err(where, f'{k} が空')

    def date(self, x, k, where):
        v = x.get(k)
        try:
            if not re.fullmatch(r'\d{4}-\d\d-\d\d', v):
                raise ValueError
            return datetime.date.fromisoformat(v)
        except (TypeError, ValueError):
            self.err(where, f'{k} が日付（YYYY-MM-DD）ではない: {v!r}')

    def path(self, v, where, k='path'):
        if not isinstance(v, str) or not v.strip() or set(v) & set('*?[') or Path(v).is_absolute() or '..' in Path(v).parts or v.strip() in ('.', './'):
            self.err(where, f'{k} はリポジトリからの相対パスで 1 つだけ書く: {v!r}')

    def card_list(self, x, where):
        """[{code, name}] → 正規化したコードの集合。"""
        out = set()
        if not isinstance(x, list) or not x:
            self.err(where, 'カードの指定がない（全カードの指定はできない。1 枚ずつ書く）')
            return out
        for i, c in enumerate(x):
            w = f'{where}[{i}]'
            if not isinstance(c, dict):
                self.err(w, f'カードは code と name で書く（全カードの指定はできない）: {c!r}')
            elif self.fields(c, w, ('code', 'name')):
                code = c['code']
                if type(code) is not int or code not in self.cards.types:
                    self.err(w, f'cards.cdb にないコード: {code!r}')
                elif c['name'] != self.cards.name(code):
                    self.err(w, f"カード名がコードと一致しない: {code} は「{self.cards.name(code)}」、記載は {c['name']!r}")
                elif self.cards.norm(code) in out:
                    self.err(w, f'同じカードが 2 回ある: {code}')
                else:
                    out.add(self.cards.norm(code))
        return out

    def exception(self, x, where, checks):
        """例外に共通の項目。→ 承認日"""
        for k in ('id', 'reason', 'approved_by'):
            self.text(x, k, where)
        if isinstance(x.get('id'), str):
            if x['id'] in self.ids:
                self.err(where, f"id が重複: {x['id']!r}")
            self.ids.add(x['id'])
        if x.get('check') not in checks:
            self.err(where, '項目 1（評価用の手札の重複）に例外は認めない' if x.get('check') in (LEAK, 1, '1')
                     else f"check は {' / '.join(checks)} のどれか: {x.get('check')!r}")
        on = self.date(x, 'approved_on', where)
        if on and on > self.today:
            self.err(where, f'approved_on が未来の日付: {on}')
        return on

    def expiry(self, x, where):
        until = self.date(x, 'expires', where)
        if until and until < self.today:
            self.err(where, f'期限切れ: {until}（今日は {self.today}）')
        return until


class Policy:
    """検査済みの設定。コードはすべて別イラストをそろえた値。"""

    def __init__(self):
        self.deck = self.family = None
        self.hand_traps, self.gpu_tools = set(), []
        self.eval_sets, self.eval_seeds, self.rule_exceptions, self.case_waivers = [], [], [], []
        self.notices, self.files = [], {}


def _common(c, d, out):
    if not c.fields(d, '全体', ('schema', 'hand_traps', 'gpu_tools'), ('note',)):
        return
    out.hand_traps = c.card_list(d['hand_traps'], 'hand_traps')
    for i, t in enumerate(c.rows(d['gpu_tools'], 'gpu_tools')):
        w = f'gpu_tools[{i}]'
        if c.fields(t, w, ('path', 'reason', 'approved_by', 'approved_on')):
            c.path(t['path'], w)
            c.text(t, 'reason', w)
            c.text(t, 'approved_by', w)
            c.date(t, 'approved_on', w)
    out.gpu_tools = d['gpu_tools']


def _eval_sets(c, rows):
    seen = set()
    for i, s in enumerate(c.rows(rows, 'eval_sets')):
        w = f'eval_sets[{i}]'
        if not isinstance(s, dict):
            c.err(w, 'オブジェクトではない')
            continue
        kind = [k for k in ('split', 'key', 'entry_attr') if k in s]
        if len(kind) != 1:
            c.err(w, 'split（手本フォルダ）、key（手札の JSON）、entry_attr（学習入口の変数）のどれか 1 つを書く')
            continue
        req = ('entry_attr', 'role') if kind == ['entry_attr'] else ('path', kind[0], 'role')
        if not c.fields(s, w, req, ('note',)):
            continue
        if s['role'] not in ROLES:
            c.err(w, f"role は {' / '.join(ROLES)} のどちらか: {s['role']!r}")
        if 'path' in s:
            c.path(s['path'], w)
        v = s[kind[0]]
        if not isinstance(v, str) or v.strip() in WILD or not re.fullmatch(r'[\w.\-]*' if kind == ['key'] else r'[\w.\-]+', v):
            c.err(w, f'{kind[0]} が正しくない: {v!r}')
        k = (str(Path(str(s.get('path')))), str(v))
        if k in seen:
            c.err(w, '同じ評価セットが 2 回ある')
        seen.add(k)


def _deck(c, d, deck, out):
    if not c.fields(d, '全体', ('schema', 'deck', 'hand_family', 'eval_sets', 'rule_exceptions', 'case_waivers'), ('eval_seeds', 'note')):
        return
    if d['deck'] != deck:
        c.err('deck', f"ファイル名と違う: {d['deck']!r}")
    if not isinstance(d['hand_family'], str) or not re.fullmatch(r'[a-z0-9_]+', d['hand_family']):
        c.err('hand_family', f"英小文字・数字で書く: {d['hand_family']!r}")
    _eval_sets(c, d['eval_sets'])
    for i, s in enumerate(c.rows(d.get('eval_seeds', []), 'eval_seeds')):
        w = f'eval_seeds[{i}]'
        if c.fields(s, w, ('seed', 'pairs'), ('note',)) and not all(type(s[k]) is int and s[k] > 0 for k in ('seed', 'pairs')):
            c.err(w, 'seed と pairs は正の整数')
    for i, x in enumerate(c.rows(d['rule_exceptions'], 'rule_exceptions')):
        w = f'rule_exceptions[{i}]'
        if not c.fields(x, w, ('id', 'check', 'cards', 'reason', 'approved_by', 'approved_on', 'source', 'expires', 'review_on')):
            continue
        c.exception(x, w, RULE_CHECKS)
        c.text(x, 'source', w)
        codes = c.card_list(x['cards'], f'{w}.cards')
        if x['expires'] is not None:
            c.expiry(x, w)
        review = c.date(x, 'review_on', w)
        if review and review < c.today:
            c.notices.append(f"例外 {x['id']} は見直し日（{review}）を過ぎている")
        out.rule_exceptions.append(dict(x, codes=codes))
    for i, x in enumerate(c.rows(d['case_waivers'], 'case_waivers')):
        w = f'case_waivers[{i}]'
        if not c.fields(x, w, ('id', 'check', 'demo_set', 'cases', 'reason', 'approved_by', 'approved_on', 'expires'), ('source',)):
            continue
        on = c.exception(x, w, WAIVER_CHECKS)
        if 'source' in x:
            c.text(x, 'source', w)
        c.path(x['demo_set'], w, 'demo_set')
        until = c.expiry(x, w)
        if on and until and not 0 <= (until - on).days <= MAX_WAIVER_DAYS:
            c.err(w, f'期限は承認日から {MAX_WAIVER_DAYS} 日以内: {on} → {until}')
        if not isinstance(x['cases'], dict) or not x['cases']:
            c.err(w, 'cases は {手本名: observations.npz の sha256} で 1 本ずつ書く（全手本の指定はできない）')
            continue
        for case, sha in x['cases'].items():
            if not case.strip() or case.strip().lower() in WILD or set(case) & set('*?'):
                c.err(w, f'全手本の指定はできない: {case!r}')
            if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
                c.err(w, f'{case}: sha256 がない、または正しくない: {sha!r}')
        out.case_waivers.append(x)
    out.family, out.eval_sets, out.eval_seeds = d['hand_family'], d['eval_sets'], d.get('eval_seeds', [])


def decks(policy_dir=POLICY_DIR):
    return sorted(p.stem for p in Path(policy_dir).glob('*.json') if p.stem != 'common')


def load_common(policy_dir=POLICY_DIR, cards=None, today=None):
    """common.json だけを読んで検査する（gate.py が、デッキに関係なく gpu_tools を見るため）。"""
    path = Path(policy_dir) / 'common.json'
    d, c, out = read_json(path), Checker(path.name, cards or CardDB(), today or today_jst()), Policy()
    if not isinstance(d, dict) or type(d.get('schema')) is not int or d['schema'] != 1:
        c.err('schema', '1 ではない')
    else:
        _common(c, d, out)
    if c.errs:
        raise PolicyError(c.errs)
    return d


def load_policy(deck, policy_dir=POLICY_DIR, cards=None, today=None):
    """common.json と <deck>.json を読んで検査する。誤りがあれば PolicyError。"""
    policy_dir, cards, today = Path(policy_dir), cards or CardDB(), today or today_jst()
    if deck not in decks(policy_dir):
        raise PolicyError(f"デッキの設定がない: {deck!r}（あるもの: {', '.join(decks(policy_dir))}）。{policy_dir} に <デッキ>.json を作る")
    out, errs = Policy(), []
    out.deck = deck
    for name in ('common', deck):
        path = policy_dir / f'{name}.json'
        d = read_json(path)
        c = Checker(path.name, cards, today)
        if not isinstance(d, dict) or type(d.get('schema')) is not int or d['schema'] != 1:
            c.err('schema', '1 ではない')
        elif name == 'common':
            _common(c, d, out)
        else:
            _deck(c, d, deck, out)
        errs += c.errs
        out.notices += c.notices
        out.files[path.name] = file_sha(path)
    if errs:
        raise PolicyError(errs)
    return out


def main(argv):
    try:
        cards = CardDB()
        for deck in argv or decks():
            p = load_policy(deck, cards=cards)
            print(f'{deck}: OK（評価セット {len(p.eval_sets)}、例外 {len(p.rule_exceptions)}、一時許可 {len(p.case_waivers)}）')
            for n in p.notices:
                print(f'  注意: {n}')
    except PolicyError as exc:
        print('\n'.join(f'設定の誤り: {x}' for x in exc.problems), file=sys.stderr)
        return exc.exit_code
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
