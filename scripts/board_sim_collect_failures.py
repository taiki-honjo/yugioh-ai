#!/usr/bin/env python3
"""学習済みモデルが展開に失敗する初手を集め、盤面シミュレーターに解かせる「手順なし」の URL を作る。

  T="$PWD/scripts/board_sim_collect_failures.py"; W=experiments/<フォルダ>; C=sb-hydra-20270101
  python3 $T draw --config $C --count 200 --seed 1 --out $W/draw.json
  WORK=$W PREFIX=bsim CPUS=4 MEM=3500M ENGINE_DECKS=<同じデッキのフォルダ> scripts/docker/train_container.sh \\
    "$T" play "$PWD/$W/draw.json" --out "$PWD/$W/play"                        # 途中で止まったら --resume を付けて続ける
  python3 $T classify $W/draw.json $W/play --out $W/classified
  python3 $T questions $W/classified --out $W/questions.jsonl                  # draw.json を渡せば、打たせる前の全手札から作る

デッキ別の設定は board_sim_collect_decks.py。データの流れと制約は docs/board-sim-collect-failures.md。

終了コード: 0=成功、1=play が最後まで終わっていない、2=入力・デッキ・設定の誤り（除外する評価手札が読めない場合も）、3=エンジンや資産が無い。
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sqlite3
import sys
import tempfile
import time
from typing import Any, NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_sim_collect_decks as K  # noqa: E402
import board_sim_decode as D  # noqa: E402
import board_sim_reproduce as M  # noqa: E402
import board_sim_to_demo as T  # noqa: E402

DRAW_SCHEMA, RUN_SCHEMA = 'board-sim-collect-draw/2', 'board-sim-collect-play/2'
SUMMARY_SCHEMA, HAND_SCHEMA, QUESTION_SCHEMA = 'board-sim-collect-summary/1', 'board-sim-collect-hand/1', 'board-sim-question/1'
HAND_SIZE, MAIN_SIZE, EXTRA_SIZE = 5, 40, 15
EXTRA_ORDERS = 3         # 初回で未達だった手札だけ、山札順を変えて打ち直す回数
MAX_MISSES = 20000       # 新しい手札がこれだけ続けて出なければ、引き尽くしたとみなす
MAX_INTERRUPTS = 2       # 同じ局がこれだけ続けて途中で落ちたら、もう動かさない
ACTS = ('Summon', 'SpSummon', 'MSet', 'Set', 'Activate')
SUCCESS = 'success'
CATEGORIES = {'engine_error': 'エンジンエラー', 'policy_violation': '方針違反', 'no_starter': '初動なし', 'learned_hand': '学習済み手札の失敗',
              'core_unreached': '核未到達', 'full_unreached': '核到達・フル未到達'}
POLICY = T.verify_module('policy_loader', D.REPO / 'scripts/verify')


def fail(where: Any, what: str) -> None:
    raise M.InputError(f'{where}: {what}')


def sha(value: Any) -> str:
    """ファイル（Path）か、JSON にできる値の sha256。"""
    data = value.read_bytes() if isinstance(value, Path) else json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    try:
        return POLICY.read_json(path)
    except POLICY.PolicyError as e:
        raise M.InputError(str(e)) from e


def find_asset(text: str) -> Path:
    """リポジトリからの相対パス。未追跡の資産は、この作業ツリーに無ければ共有資産ルートのものを使う。"""
    return next((p for p in (D.REPO / text, D.ASSETS / text) if p.exists()), D.REPO / text)


def dump_lines(rows: list[dict]) -> str:
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


# --- カードと方針 ---

class Rules:
    """カード DB（?immutable=1 で開く）と、scripts/verify/policy の方針。"""

    def __init__(self, config: K.DeckConfig, cdb: Optional[str], policy_dir: Optional[Path]):
        path = D.find_cdb(cdb)
        if path is None:
            raise M.Unavailable('cards.cdb がありません（--cdb で指定できます）')
        if any(ch in str(path) for ch in '?#%'):
            fail(path, 'cards.cdb のパスに ?・#・% は使えません（immutable=1 の URI が壊れるため）')
        try:
            self.db = POLICY.CardDB(path)
            self.policy = POLICY.load_policy(config.deck, policy_dir or POLICY.POLICY_DIR, self.db)
        except POLICY.PolicyError as e:
            raise M.InputError(f'方針（scripts/verify/policy）を使えません: {e}') from e
        if self.policy.family != config.family:
            fail(config.name, f'family が policy の hand_family と違います: {config.family!r} と {self.policy.family!r}')
        self.cards = T.Cards(path)
        self.cards.canonical = self.db.norm  # 手札キーと同じそろえ方に統一する
        self.keep = {c for x in self.policy.rule_exceptions if x['check'] == POLICY.UNSET for c in x['codes']}

    def must_set(self, code: int) -> bool:
        return code in self.db.types and self.db.must_set(code) and self.db.norm(code) not in self.keep

    def names(self, codes: Any) -> list[str]:
        return [self.db.name(c) for c in codes]


def hand_key(family: str, codes: list[int], norm: Callable[[int], int]) -> str:
    """初手の識別。イラスト違いをそろえた番号を、枚数分並べて昇順にする（デッキの版には依存しない）。"""
    return f'{family}:' + '-'.join(map(str, sorted(map(norm, codes))))


def check_recipe(config: K.DeckConfig, main: list[int], extra: list[int], where: Any, norm: Callable[[int], int]) -> None:
    for label, codes, size, recipe in (('メイン', main, MAIN_SIZE, config.main_recipe), ('EX', extra, EXTRA_SIZE, config.extra_recipe)):
        if len(codes) != size:
            fail(where, f'{label}が {size} 枚ではありません: {len(codes)} 枚')
        if recipe is None:
            continue
        have, want = Counter(map(norm, codes)), Counter({norm(c): n for c, n in recipe.items()})
        if have != want:
            fail(where, f'{label}が {config.name} の構築と違います（多い: {dict(have - want)}、足りない: {dict(want - have)}）')


def read_deck(path: Path, cards: D.Cards) -> tuple[list[int], list[int]]:
    """.ydk を読む。エンジン（ygopro.h の read_decks）は数字だけの行しかカードと認めないので、同じ読み方をしても同じ中身になるものだけを通す。"""
    deck = T.read_ydk(path, cards)
    parts: list[list[int]] = [[], [], []]  # メイン・EX・サイド
    now = 0
    data = path.read_bytes()
    for n, line in enumerate((data[:-1] if data.endswith(b'\n') else data).split(b'\n'), 1):
        if now < 2 and b'side' in line:
            now = 2
        elif now == 0 and b'extra' in line:
            now = 1
        elif not line:
            fail(path, f'{n} 行目が空行です（エンジンが読み込みに失敗します）')
        elif line.isdigit():
            parts[now].append(int(line))
    for label, mine, native in zip(('メイン', 'EX'), deck, parts):
        if mine != native:
            fail(path, f'エンジンが読む{label}と食い違います（{len(mine)} 枚のうち、エンジンが読むのは {len(native)} 枚）。カードの行の前後の空白、CRLF の改行、見出しの書き方を確認してください')
    return deck


# --- 評価手札・学習済み手札の読み取り ---

def check_hand(codes: Any, where: str, db: Any) -> list[int]:
    """番号かカード名の 5 枚 → 番号。"""
    if not isinstance(codes, list) or len(codes) != HAND_SIZE:
        fail(where, f'手札が {HAND_SIZE} 枚の配列ではありません: {codes!r:.120}')
    out = [db.by_name.get(c) if isinstance(c, str) else c for c in codes]
    for c, code in zip(codes, out):
        if not D.is_int(code) or code not in db.types:
            fail(where, f'手札のカードを特定できません: {c!r:.80}')
    return out


def fixture_hand(fixture: Any, where: str) -> list[int]:
    """固定初手の行 [番号, 持ち主, 操作者, 場所, 列, 表示] から、先攻（席 0）の手札。"""
    if not isinstance(fixture, list) or not all(isinstance(r, list) and len(r) >= 4 and all(map(D.is_int, r)) for r in fixture):
        fail(where, 'fixture が未対応の形式です')
    return [r[0] for r in fixture if r[1] == 0 and r[3] == M.HAND]


def case_hand(case: Any, where: str, db: Any, column: Optional[int] = None) -> list[int]:
    """評価の 1 件から手札を取り出す。辞書でも配列でもよい。読み方が一つに決まらなければ、推測せずに止める。"""
    if isinstance(case, dict):
        if column is not None:
            fail(where, f'手札の列（{column}）が指定されていますが、配列ではありません')
        found = [case[k] for k in ('codes', 'hand', 'hand0') if k in case]
        if case.get('fixture') is not None:
            found.append(fixture_hand(case['fixture'], where))
    elif isinstance(case, list):
        if column is not None:
            found = case[column:column + 1]
        elif len(case) == HAND_SIZE and not any(isinstance(x, list) for x in case):
            found = [case]  # 手札そのもの
        else:
            found = [x for x in case if isinstance(x, list) and len(x) == HAND_SIZE]
            if len(found) > 1:
                fail(where, f'{HAND_SIZE} 枚の配列が {len(found)} 個あり、どれが手札か決まりません（Source の column で列を指定します）')
    else:
        found = []
    if not found:
        fail(where, f'手札が見つかりません（未知の形式）: {json.dumps(case, ensure_ascii=False):.160}')
    hands = [check_hand(h, where, db) for h in found]
    if len({tuple(sorted(map(db.norm, h))) for h in hands}) > 1:
        fail(where, '同じ件の中で、手札の記録が食い違っています')
    return hands[0]


def source_cases(source: K.Source, db: Any) -> tuple[list[tuple[str, list[int]]], dict]:
    """([(件の名前, 手札)], 来歴)。読めない・0 件・未知の形式は、飛ばさずに InputError。"""
    path = find_asset(source.path)
    label = source.path + (f' [{source.split or source.key}]' if source.split or source.key else '')
    if source.split is not None:
        if source.key or source.column is not None:
            fail(label, 'split と key・column は同時に使えません')
        index = path / f'{source.split}-index.json'
        rows, digest = read_json(index), hashlib.sha256(sha(index).encode() if index.is_file() else b'')
        if not isinstance(rows, list):
            fail(index, '配列ではありません')
        cases, unusable = [], 0
        for i, row in enumerate(rows):
            name = row.get('case_id') if isinstance(row, dict) else None
            if not isinstance(name, str) or name in ('', '.', '..') or '/' in name or not isinstance(row.get('ok'), bool):
                fail(f'{index} の {i} 件目', f'未対応の索引です: {row!r:.120}')
            record = path / source.split / name / 'record.json'
            if not row['ok'] and not record.exists():  # 記録に失敗した件。評価にも学習にも使われていない
                unusable += 1
                continue
            data = read_json(record)
            if not isinstance(data, dict):
                fail(record, 'オブジェクトではありません')
            cases.append((name, case_hand(data, str(record), db)))
            digest.update(sha(record).encode())
        info = {'sha256': digest.hexdigest(), 'failed_rows_without_record': unusable}
    else:
        if path.suffix == '.jsonl':
            if source.key:
                fail(label, '.jsonl に key は使えません')
            try:
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            except (OSError, ValueError) as e:
                raise M.InputError(f'{path}: 読めません: {e}') from e
        else:
            rows = read_json(path)
            for part in source.key.split('.') if source.key else ():
                if not isinstance(rows, dict) or part not in rows:
                    fail(path, f'項目 {source.key!r} がありません')
                rows = rows[part]
        if not isinstance(rows, list):
            fail(label, '配列ではありません')
        cases = []
        for i, row in enumerate(rows):
            first = row[0] if isinstance(row, list) and row and isinstance(row[0], str) else None
            name = str(next((row[k] for k in ('case_id', 'hand_id', 'key') if k in row), i)) if isinstance(row, dict) else first or str(i)
            cases.append((name, case_hand(row, f'{label} の {i} 件目（{name}）', db, source.column)))
        info = {'sha256': sha(path)}
    if not cases:
        fail(label, '手札が 0 件です')
    return cases, {'source': label, 'path': str(path), 'cases': len(cases), **info}


def parse_source(text: str) -> K.Source:
    """--exclude の「ファイル[#項目]」「手本フォルダ#区分」。"""
    name, _, part = text.partition('#')
    path = Path(name).resolve()
    if path.is_dir():
        if not part:
            fail(text, '手本フォルダには #区分（train・validation など）が要ります')
        return K.Source(str(path), split=part)
    return K.Source(str(path), part)


def evaluation_sources(config: K.DeckConfig, policy: Any) -> list[tuple[K.Source, str]]:
    """policy に登録されたすべての評価セット（役割によらない）。ホストで読めない登録は、設定の控えに置き換える。控えが無ければ止める。"""
    out, where = [], f'policy/{config.deck}.json'

    def substitute(name: str) -> K.Source:
        if name not in config.substitutes:
            fail(where, f'{name} はホストで読めず、{config.name} の substitutes にも控えがありません。評価手札を除外できないので止めます')
        return config.substitutes[name]

    for row in policy.eval_sets:
        if 'entry_attr' in row:
            name = f'entry_attr:{row["entry_attr"]}'
            out.append((substitute(name), name))
        else:
            out.append((K.Source(row['path'], row.get('key', ''), row.get('split')), 'eval_sets'))
    for row in policy.eval_seeds:
        name = f'eval_seed:{row["seed"]}'
        out.append((substitute(name), name))
    return out


def collect_keys(sources: list[tuple[K.Source, str]], family: str, db: Any) -> tuple[set[str], list[dict]]:
    keys: set[str] = set()
    used = []
    for source, registered in sources:
        cases, info = source_cases(source, db)
        found = {hand_key(family, hand, db.norm) for _, hand in cases}
        keys |= found
        used.append({**info, 'registered_as': registered, 'distinct_hands': len(found)})
    return keys, used


def excluded_hands(config: K.DeckConfig, rules: Rules, more: list[K.Source]) -> tuple[set[str], list[dict]]:
    """打たせてはいけない手札: policy に登録されたすべての評価セットと、--exclude。"""
    return collect_keys([*evaluation_sources(config, rules.policy), *((s, '--exclude') for s in more)], config.family, rules.db)


def check_evaluation(draw: dict, config: K.DeckConfig, rules: Rules, where: Any) -> None:
    """draw の後で評価手札が変わっていないこと。変わっていれば、いまの評価手札を打ってしまうおそれがあるので止める。"""
    try:
        recorded, more = draw['evaluation']['sha256'], [K.Source(**s) for s in draw['evaluation']['exclude']]
    except (KeyError, TypeError) as e:
        raise M.InputError(f'{where}: 評価手札の除外の記録が読めません: {e!r}') from e
    excluded, _ = excluded_hands(config, rules, more)
    if sha(sorted(excluded)) != recorded:
        fail(where, '評価手札（登録された評価セットか --exclude）が draw のときと違います。draw からやり直してください')
    if bad := [h['hand_id'] for h in draw['hands'] if h['key'] in excluded]:
        fail(where, f'評価手札が混ざっています: 手札 {bad[:5]}')


# --- draw ---

def draw_hands(main: list[int], count: int, seed: int, excluded: set[str], key: Callable[[list[int]], str]) -> tuple[list[dict], dict]:
    """自然配札から、除外した手札と既に出た手札を飛ばして count 手を引く。"""
    rng, found, hits, misses = random.Random(seed), {}, Counter(), 0
    while len(found) < count:
        if misses >= MAX_MISSES:
            fail('--count', f'{count} 手を引けません（{len(found)} 手の後、{MAX_MISSES} 回続けて除外済みか重複でした）')
        hand = rng.sample(main, HAND_SIZE)
        k = key(hand)
        hits['natural_draws'] += 1
        misses += 1
        if k in excluded:
            hits['excluded_evaluation'] += 1
        elif k in found:
            hits['duplicates'] += 1
            found[k]['times'] += 1
        else:
            found[k] = {'key': k, 'codes': hand, 'times': 1}
            misses = 0
    return list(found.values()), {k: hits[k] for k in ('natural_draws', 'excluded_evaluation', 'duplicates')}


def order_seed(key: str, seed: int, order: int) -> int:
    """山札順とエンジンの乱数シード。手札キーから決めるので、引く手数を変えても同じ手札なら同じ並びになる。"""
    return int(hashlib.sha256(f'{key}|{seed}|{order}'.encode()).hexdigest()[:8], 16) % M.MAX_SEED + 1


def run_draw(args: argparse.Namespace, policy_dir: Optional[Path]) -> int:
    config, out = get_config(args.config), T.output_path(args.out)
    if args.count < 1:
        fail('--count', '1 以上を指定してください')
    rules = Rules(config, args.cdb, policy_dir)
    ydk = args.ydk or find_asset(config.ydk)
    main, extra = read_deck(ydk, rules.cards)
    check_recipe(config, main, extra, ydk, rules.db.norm)
    more = [parse_source(x) for x in args.exclude]
    excluded, evaluation = excluded_hands(config, rules, more)
    learned, learned_from = collect_keys([(s, 'learned') for s in config.learned], config.family, rules.db)
    hands, counts = draw_hands(main, args.count, args.seed, excluded, lambda h: hand_key(config.family, h, rules.db.norm))
    rows = [{'hand_id': i, **h, 'names': rules.names(h['codes']), 'learned': h['key'] in learned,
             'starter': config.has_starter(frozenset(map(rules.db.norm, h['codes']))),
             'order_seeds': [order_seed(h['key'], args.seed, n) for n in range(1 + EXTRA_ORDERS)]} for i, h in enumerate(hands, 1)]
    data = {'schema': DRAW_SCHEMA, 'config': config.name, 'deck': deck_info(config, main, extra, ydk), 'seed': args.seed, 'count': args.count, 'counts': counts,
            'evaluation': {'sha256': sha(sorted(excluded)), 'distinct_hands': len(excluded), 'sources': evaluation,
                           'exclude': [s._asdict() for s in more]},
            'learned': {'model': config.model, 'model_sha256': list(config.model_sha256) if config.model_sha256 else None,
                        'sha256': sha(sorted(learned)), 'distinct_hands': len(learned), 'sources': learned_from},
            'policy_sha256': rules.policy.files, 'hands': rows}
    with T.staged(out, folder=False) as tmp:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'{config.name}: {len(rows)} 手（自然配札 {counts["natural_draws"]} 回、評価手札の除外 {counts["excluded_evaluation"]} 回、重複 {counts["duplicates"]} 回）'
          f'、除外対象 {len(excluded)} 手（{len(evaluation)} か所）、初動なし {sum(not r["starter"] for r in rows)} 手、学習済み {sum(r["learned"] for r in rows)} 手 → {args.out}')
    return 0


def deck_info(config: K.DeckConfig, main: list[int], extra: list[int], path: Path) -> dict:
    return {'name': config.deck, 'family': config.family, 'path': str(path), 'file_sha256': sha(path),
            'main': main, 'extra': extra, 'main_sha256': sha(main), 'extra_sha256': sha(extra)}


def get_config(name: str) -> K.DeckConfig:
    if name not in K.CONFIGS:
        fail('--config', f'未知の設定です: {name!r}（あるもの: {"、".join(K.CONFIGS)}）')
    return K.CONFIGS[name]


def check_deck_info(deck: Any, where: Any) -> tuple[list[int], list[int]]:
    main, extra = M.get_ints(deck, 'main', str(where)), M.get_ints(deck, 'extra', str(where))
    if (sha(main), sha(extra)) != (deck.get('main_sha256'), deck.get('extra_sha256')):
        fail(where, 'デッキの中身と sha256 が合いません')
    return main, extra


def load_draw(path: Path, rules_for: Callable[[K.DeckConfig], Rules]) -> tuple[dict, K.DeckConfig, Rules]:
    data = read_json(path)
    if not isinstance(data, dict) or data.get('schema') != DRAW_SCHEMA:
        fail(path, f'{DRAW_SCHEMA} の JSON ではありません（draw の出力を渡してください）')
    config = get_config(data.get('config'))
    rules = rules_for(config)
    main, extra = check_deck_info(M.get(data, 'deck', str(path)), path)
    check_recipe(config, main, extra, path, rules.db.norm)
    seen = set()
    for h in M.get_list(data, 'hands', str(path)):
        codes, where = M.get_ints(h, 'codes', f'{path} の手札'), f'{path} の手札 {h.get("hand_id")}'
        seeds = M.get_ints(h, 'order_seeds', where)
        M.need(len(codes) == HAND_SIZE and not Counter(codes) - Counter(main), where, f'メインデッキから引ける {HAND_SIZE} 枚ではありません')
        M.need(h.get('key') == hand_key(config.family, codes, rules.db.norm) and h['key'] not in seen, where, '手札キーが合わないか、重複しています')
        M.need(len(seeds) == 1 + EXTRA_ORDERS and isinstance(h.get('learned'), bool), where, '山札順のシードか learned が不正です')
        seen.add(h['key'])
    M.need(seen, str(path), '手札がありません')
    return data, config, rules


# --- 盤面の判定（play の打ち直しと classify で共通） ---

def backrow_space(board: dict) -> int:
    return 5 - sum(7 <= c['zone'] <= 11 for c in board['field'])


def evaluate(config: K.DeckConfig, rules: Rules, hand: dict, row: dict, learned_matches: bool) -> dict:
    """1 局の結果を、サイトの目標と実戦での判定に分けて調べ、区分を決める。learned_matches: 手札の learned が、打ったモデルの学習手札か。"""
    if row['error']:
        return {'outcome': 'engine_error', 'error': row['error'], 'site_goals': {}, 'checks': {}, 'violations': [], 'missing': []}
    board, acts = row['board'], row['acts']
    goals = {g.id: D.goal_reached({'goal': g.share(), 'zones': list(g.zones) if g.zones else None}, {'self': board}, rules.cards) for g in config.goals}
    judged = config.judge(board, acts)
    violations = list(judged.violations)
    trapped = {a['code'] for a in acts if a['act'] == 'MSet' and rules.db.norm(a['code']) in rules.policy.hand_traps}
    if trapped:
        violations.append(f'手札誘発をモンスターとしてセットした: {"、".join(rules.names(sorted(trapped)))}')
    unset = [c for c in board['hand'] if rules.must_set(c)]
    if unset and backrow_space(board) > 0:
        violations.append(f'伏せられる罠・速攻魔法を手札に残した: {"、".join(rules.names(unset))}')
    core, full = config.goals[0].id, config.goals[-1].id
    missing = [f'サイト目標 {g.name}' for g in config.goals if not goals[g.id]] + [f'実戦 {name}' for name, ok in judged.checks.items() if not ok]
    if violations:
        outcome = 'policy_violation'
    elif goals[full] and all(judged.checks.values()):
        outcome = SUCCESS
    elif not config.has_starter(frozenset(map(rules.db.norm, hand['codes']))):
        outcome = 'no_starter'
    elif learned_matches and hand['learned']:
        outcome = 'learned_hand'
    else:
        outcome = 'full_unreached' if goals[core] else 'core_unreached'
    return {'outcome': outcome, 'error': None, 'site_goals': goals, 'checks': judged.checks, 'violations': violations, 'missing': missing}


# --- play ---

def make_fixture(hand: list[int], main: list[int], extra: list[int], seed: int) -> list[list[int]]:
    """固定初手の並び。相手は同じデッキで、何もしない（手札もシードで決める）。"""
    rng, rows = random.Random(seed), []
    for player in (0, 1):
        rest = list(main)
        mine = list(hand) if player == 0 else rng.sample(main, HAND_SIZE)
        for code in mine:
            rest.remove(code)
        rng.shuffle(rest)
        rows += [[code, player, player, place, i, M.FACEDOWN] for place, codes in ((M.HAND, mine), (M.DECK, rest), (M.EXTRA, extra)) for i, code in enumerate(codes)]
    return rows


def check_deal(session: Any, snapshot: dict, fixture: list[list[int]]) -> None:
    """両席の手札・EX の中身と、山札の枚数が固定初手どおりか。山札の中身はエンジンが出さないが、作れなかったカードは枚数に出る。"""
    decks = session.deck_counts()
    for player, seat in enumerate(('先攻', '相手')):
        def want(place: int) -> Counter:
            return Counter(r[0] for r in fixture if r[1] == player and r[3] == place)

        for label, place in (('手札', M.HAND), ('EXデッキ', M.EXTRA)):
            have = Counter(int(c['code']) for c in snapshot['cards'] if c['controller'] == player and c['location'] == place)
            if have != want(place):
                raise EpisodeError('wrong_deal', f'{seat}の{label}が固定初手と違います（多い: {dict(have - want(place))}、足りない: {dict(want(place) - have)}）')
        if decks[player] != want(M.DECK).total():
            raise EpisodeError('wrong_deal', f'{seat}の山札が {want(M.DECK).total()} 枚ではありません: {decks[player]} 枚')


def own_board(snapshot: dict) -> dict:
    """自分側の盤面（board_sim_decode.py の final_board の self と同じ形。学習用のエンジンは X 素材の中身を出さないので持たない）。"""
    out: dict[str, Any] = {g: [] for g in D.GROUPS}
    for c in sorted((c for c in snapshot['cards'] if c['controller'] == 0), key=lambda c: (c['location'], c['sequence'])):
        place = D.LOCATIONS.get(c['location'])
        if place in M.FIELD:
            out['field'].append({'code': int(c['code']), 'zone': D.zone_index(place, c['sequence']), 'position': int(c['position'])})
        elif place in D.GROUPS:
            out[place].append(int(c['code']))
    return out


class EpisodeError(Exception):
    """盤面未達ではなく、局そのものが成り立たなかった。"""

    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind


def play_turn(session: Any, fixture: list[list[int]], seed: int) -> dict:
    """1 ターン目を、先攻はモデルの最善手（貪欲）、相手はパスで打つ。エンジンの異常は error に入れ、盤面は残さない。"""
    acts: list[dict] = []
    decisions, board, error = 0, None, None
    lua = session.lua_errors()
    try:
        session.open(fixture, seed)
        s = session.snapshot()
        check_deal(session, s, fixture)
        while not (s['turn_count'] >= 2 or s['turn_player'] == 1 and s['chain_size'] == 0):
            if decisions >= M.MAX_STEPS:
                raise EpisodeError('step_limit', f'{M.MAX_STEPS} 手を超えても 1 ターン目が終わりません')
            index = session.act() if s['to_play'] == 0 else session.passive(s)
            action = next((a for a in s['actions'] if a['index'] == index), None)
            if action is None:
                raise EpisodeError('illegal_action', f'選択肢に無い番号が選ばれました: {index}')
            if s['to_play'] == 0 and action['act'] in ACTS:
                acts.append({'act': action['act'], 'code': int(action['code']), 'effect': action.get('effect'), 'spec': action.get('spec')})
            decisions += 1
            if session.step(index):
                raise EpisodeError('episode_ended', '1 ターン目の途中で対局が終わりました')
            s = session.snapshot()
        board = own_board(s)
    except EpisodeError as e:
        error = {'kind': e.kind, 'detail': str(e)}
    except MemoryError as e:
        error = {'kind': 'out_of_memory', 'detail': repr(e)}
    except Exception as e:  # noqa: BLE001 - エンジン・モデルの例外はすべて、盤面未達と分けて記録する
        error = {'kind': 'exception', 'detail': repr(e)[:800]}
    fatal = error is not None and error['kind'] in ('out_of_memory', 'wrong_deal')
    if n := session.lua_errors() - lua:  # 先に起きたエラーの種類は残し、件数だけを添える
        error = {**(error or {'kind': 'lua_error', 'detail': f'カードスクリプトのエラーが {n} 件'}), 'lua_errors': n}
    try:
        session.close()
    except Exception as e:  # noqa: BLE001
        error, fatal = {'kind': 'release_failed', 'detail': repr(e)[:800], **({'before': error} if error else {})}, True
    return {'error': error, 'board': None if error else board, 'acts': acts, 'decisions': decisions, 'fatal': fatal}


class Journal:
    """play の記録（rows.jsonl）。1 局ごとに start と result の 1 行ずつを追記し、ディスクに書き終えてから次へ進む。"""

    def __init__(self, path: Path):
        self.path = path
        self.results: dict[tuple[str, int], dict] = {}
        self.interrupted: Counter = Counter()  # 最後の result の後の、result の無い start の数
        self.end = 0                           # 壊れていない部分の長さ
        try:
            data = path.read_bytes()
        except OSError as e:
            raise M.InputError(f'{path}: 読めません: {e}') from e
        for n, line in enumerate(data.splitlines(keepends=True), 1):
            if not line.endswith(b'\n'):
                break  # 書いている途中で止まった最後の行
            try:
                row = json.loads(line)
                at = (row['key'], row['order'])
                if row['type'] == 'start':
                    self.interrupted[at] += 1
                elif row['type'] == 'result' and {'error', 'board', 'acts'} <= row.keys() and (row['error'] is None) == (row['board'] is not None):
                    self.results[at] = row
                    self.interrupted[at] = 0
                else:
                    raise ValueError('知らない行')
            except (ValueError, KeyError, TypeError) as e:
                raise M.InputError(f'{path} の {n} 行目が壊れています: {e}') from e
            self.end += len(line)
        self.fd: Optional[int] = None

    @contextlib.contextmanager
    def writing(self) -> Iterator[None]:
        self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        try:
            os.ftruncate(self.fd, self.end)
            yield
        finally:
            os.close(self.fd)
            self.fd = None

    def append(self, row: dict) -> None:
        data = memoryview((json.dumps(row, ensure_ascii=False) + '\n').encode())
        while data:
            data = data[os.write(self.fd, data):]
        os.fsync(self.fd)
        at = (row['key'], row['order'])
        if row['type'] == 'result':
            self.results[at], self.interrupted[at] = row, 0


@contextlib.contextmanager
def locked(folder: Path) -> Iterator[None]:
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise M.InputError(f'{folder}: 別の play が書いています') from e
        yield
    finally:
        os.close(fd)


def check_engine_deck(deck: dict, folder: Path, rules: Rules) -> None:
    """ENGINE_DECKS の取り違えを防ぐ。並び順まで draw のときと同じでなければ止める。"""
    path = folder / f'{deck["name"]}.ydk'
    have = read_deck(path, rules.cards)
    for label, a, b in (('メイン', have[0], deck['main']), ('EX', have[1], deck['extra'])):
        if a != b:
            fail(path, f'エンジンが読む{label}が、draw のときのデッキと違います（ENGINE_DECKS を確認してください。エンジンだけ: {dict(Counter(a) - Counter(b))}、draw だけ: {dict(Counter(b) - Counter(a))}）')


def due(hands: list[dict], journal: Journal, judge: Callable[[dict, dict], dict], retry: bool, tried: set) -> Iterator[tuple[dict, int, bool]]:
    """次に打つ (手札, 山札順, 打たずに中断として閉じるか)。初回を全件終えてから、未達だった手札だけを残りの山札順で打つ。"""
    def todo(hand: dict, order: int) -> bool:
        at = (hand['key'], order)
        row = journal.results.get(at)
        return row is None or retry and at not in tried and row['error'] is not None

    def give_up(hand: dict, order: int) -> bool:
        return not retry and journal.interrupted[hand['key'], order] >= MAX_INTERRUPTS

    for hand in hands:
        if todo(hand, 0):
            yield hand, 0, give_up(hand, 0)
    for hand in hands:
        if needs_more(judge(hand, journal.results[hand['key'], 0])):
            for order in range(1, 1 + EXTRA_ORDERS):
                if todo(hand, order):
                    yield hand, order, give_up(hand, order)


def needs_more(first: dict) -> bool:
    """初回が盤面未達（方針違反を含む）か。エンジンエラーは未達ではないので、山札順を変えた打ち直しはしない。"""
    return first['outcome'] not in (SUCCESS, 'engine_error')


def run_play(args: argparse.Namespace, policy_dir: Optional[Path], open_session: Optional[Callable]) -> int:
    draw_path, out = args.draw.resolve(), args.out.resolve()
    draw, config, rules = load_draw(draw_path, lambda c: Rules(c, args.cdb, policy_dir))
    check_evaluation(draw, config, rules, draw_path)
    if args.resume:
        if not (out / 'run.json').is_file():
            fail(out, '続きから始める play の出力ではありません')
    else:
        out = T.output_path(out)
    model = (args.model or find_asset(config.model)).resolve()
    if open_session is None:
        check_engine_deck(draw['deck'], T.verify_module('gate', D.REPO / 'scripts/verify').MOUNTED_DECKS, rules)  # 重い読み込みの前に調べる
    session = (open_session or ModelSession)(config, model)
    check_engine_deck(draw['deck'], session.decks, rules)  # エンジンが実際に読むフォルダ
    learned_info = M.get(draw, 'learned', str(draw_path))
    learned_matches = (
        M.get(learned_info, 'model', str(draw_path)) == config.model
        and config.model_sha256 is not None
        and learned_info.get('model_sha256') == list(config.model_sha256)
        and model == find_asset(config.model).resolve()
        and (session.model.get('base_sha256'), session.model.get('head_sha256')) == config.model_sha256
    )
    run = {'schema': RUN_SCHEMA, 'config': config.name, 'draw_sha256': sha(draw_path), 'orders': 1 + EXTRA_ORDERS, 'opponent': '同じデッキ・パスのみ',
           'model': session.model, 'learned_hands_match_model': learned_matches, 'engine': session.engine,
           'policy_sha256': rules.policy.files, 'evaluation_sha256': draw['evaluation']['sha256']}
    if args.resume:
        if read_json(out / 'run.json') != run:
            fail(out, 'draw・モデル・エンジン・方針（scripts/verify/policy）のどれかが、前回の play と違います（続きにはできません）')
    else:
        with T.staged(out) as tmp:
            (tmp / 'run.json').write_text(json.dumps(run, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            (tmp / 'rows.jsonl').touch()
    main, extra = draw['deck']['main'], draw['deck']['extra']
    done, tried, stopped = 0, set(), None
    judged: dict[int, dict] = {}

    def judge(hand: dict, row: dict) -> dict:
        if id(row) not in judged:
            judged[id(row)] = evaluate(config, rules, hand, row, learned_matches)
        return judged[id(row)]

    with locked(out):
        journal = Journal(out / 'rows.jsonl')
        with journal.writing():
            for hand, order, give_up in due(draw['hands'], journal, judge, args.retry_errors, tried):
                if args.max_episodes is not None and done >= args.max_episodes:
                    stopped = f'--max-episodes {args.max_episodes} に達しました'
                    break
                at = {'key': hand['key'], 'order': order}
                tried.add((hand['key'], order))
                if give_up:
                    error = {'kind': 'interrupted', 'detail': f'{journal.interrupted[hand["key"], order]} 回続けて、結果を残さずに止まりました（エンジンの異常終了・時間切れ・メモリ不足など）'}
                    journal.append({'type': 'result', **at, 'hand_id': hand['hand_id'], 'error': error, 'board': None, 'acts': [], 'decisions': 0})
                    continue
                journal.append({'type': 'start', **at})
                began, seed = time.monotonic(), hand['order_seeds'][order]
                row = play_turn(session, make_fixture(hand['codes'], main, extra, seed), seed)
                fatal = row.pop('fatal')
                row = {'type': 'result', **at, 'hand_id': hand['hand_id'], 'seed': seed, **row, 'seconds': round(time.monotonic() - began, 2)}
                journal.append(row)
                done += 1
                result = judge(hand, row)
                print(f'手札 {hand["hand_id"]} 山札 {order}: {CATEGORIES.get(result["outcome"], "成功")}（{row["decisions"]} 手、{row["seconds"]} 秒）'
                      + (f' {row["error"]}' if row['error'] else ''), file=sys.stderr, flush=True)
                if fatal:
                    stopped = f'続けられないエラーです: {row["error"]}'
                    break
    if stopped:
        print(f'[board-sim-collect] 途中で止めました: {stopped}（--resume で続けられます）', file=sys.stderr)
        return 1
    print(f'play 完了: 今回 {done} 局、合計 {len(journal.results)} 局 → {out}')
    return 0


class ModelSession:
    """学習用のエンジンとモデル（train_container.sh の中だけ）。elf_train の展開テストと同じ環境・貪欲な方策で打つ。"""

    def __init__(self, config: K.DeckConfig, model: Path):
        manifest = read_json(model / 'manifest.json')
        run_config = model.parents[1] / 'config.json'
        weights = {name: M.get(M.get(manifest, 'files', str(model)), name, str(model)) for name in ('base.flax_model', 'chain-head.flax_model')}
        for name, want in weights.items():
            if not (model / name).is_file() or sha(model / name) != want:
                raise M.Unavailable(f'{model / name}: モデルが無いか、manifest.json の sha256 と違います')
        # elf_train は import のときに argv[1]/config.json を読み、作業フォルダを変える。学習側の記録を汚さないよう、写しを渡す
        self.scratch = Path(tempfile.mkdtemp(prefix='board-sim-collect-'))  # コンテナの PID は重なるので、名前には使えない
        shutil.copyfile(run_config, self.scratch / 'config.json')
        argv = sys.argv
        try:
            T.open_cdb_immutable()
            sys.argv = [argv[0], str(self.scratch)]
            sys.path.insert(0, str(D.ASSETS / 'experiments/elfnotes-rl-20261114/code'))
            import elf_train
        except (ImportError, KeyError, AssertionError, RuntimeError, SystemExit) as e:
            raise M.Unavailable(f'学習用のエンジンを読み込めません（train_container.sh で動かしてください）: {e!r}') from e
        finally:
            sys.argv = argv
            shutil.rmtree(self.scratch, ignore_errors=True)
        self.T, self.E, self.np, self.native = elf_train, elf_train.E, elf_train.np, elf_train.E.v.native
        elf_train.LEARNER_DECK = self.E.DECK_KEY = config.deck
        elf_train.DECKMAP.update({0: config.deck, 1: config.deck})
        self.deck, self.decks, self.passive = config.deck, Path(self.E.META_RUN) / 'decks', elf_train.passive
        self.policy = elf_train.policy_from(elf_train.checkpoint_model(model))
        self.model = {'id': manifest.get('id'), 'path': str(model), 'base_sha256': weights['base.flax_model'], 'head_sha256': weights['chain-head.flax_model'],
                      'run_config_sha256': sha(run_config)}
        self.engine = {'native_sha256': self.E.LOADED_NATIVE_SHA256, 'vocabulary_sha256': self.E.PIN_HASHES['vocabulary'],
                       'cards_cdb_sha256': sha(Path(self.E.RUNTIME) / 'agent/assets/locale/en/cards.cdb')}
        self.box: dict = {}
        self.obs = self.info = None

    def open(self, fixture: list, seed: int) -> None:
        v = self.E.v
        self.policy.reset()
        make = {k: x for k, x in M.make_config(seed).items() if k != 'env_type'}
        signal.alarm(M.STEP_TIMEOUT)  # 応答しなくなったらプロセスごと終わる（--resume が中断として数える）
        self.native.set_benchmark_fixture(fixture)
        env = v.ygoenv.make('YGOPro-v1', env_type='gymnasium', **{**make, 'deck1': self.deck, 'deck2': self.deck})
        env.num_envs = 1
        self.box = {'env': self.T.ClampedEnv(v.EnvPreprocess(env, skip_mask=True))}
        self.obs, self.info = self.box['env'].reset()
        signal.alarm(0)

    def snapshot(self) -> dict:
        return self.native.benchmark_snapshot()

    def deck_counts(self) -> tuple[int, int]:
        """(席 0, 席 1) の山札の枚数。観測の global_ の 8 番目から、手番の側・相手の側の順に 7 か所ずつ（先頭が山札）の枚数が並ぶ。"""
        row = self.np.asarray(self.obs['global_'])[0]
        mine, other = int(row[8]), int(row[15])
        return (mine, other) if int(row[6]) else (other, mine)

    def act(self) -> int:
        return int(self.policy.act(self.obs, self.info))

    def step(self, index: int) -> bool:
        signal.alarm(M.STEP_TIMEOUT)
        self.obs, _, terminated, truncated, self.info = self.box['env'].step(self.np.array([index], self.np.int32))
        signal.alarm(0)
        return bool(terminated[0] or truncated[0])

    def lua_errors(self) -> int:
        return self.native.get_lua_error_count()

    def close(self) -> None:
        signal.alarm(0)
        self.obs = self.info = None  # 参照が残っていると、対局が解放されない
        self.E.release(self.box)


# --- classify ---

def rate(n: int, of: int) -> Optional[float]:
    return round(n / of, 4) if of else None


def tally(results: list[dict], goals: tuple[K.Goal, ...]) -> dict:
    """results は evaluate() の結果。率の分母は、エンジンエラーを除いた judged。"""
    judged = [r for r in results if r['outcome'] != 'engine_error']
    counts = Counter(r['outcome'] for r in results)
    return {'episodes': len(results), 'engine_error': counts['engine_error'], 'judged': len(judged), 'success': counts[SUCCESS],
            'success_rate': rate(counts[SUCCESS], len(judged)), 'categories': {c: counts[c] for c in CATEGORIES},
            'site_goals': {g.id: sum(r['site_goals'][g.id] for r in judged) for g in goals},
            'site_goal_rates': {g.id: rate(sum(r['site_goals'][g.id] for r in judged), len(judged)) for g in goals},
            'practical_checks': dict(Counter(name for r in judged for name, ok in r['checks'].items() if ok))}


def run_classify(args: argparse.Namespace, policy_dir: Optional[Path]) -> int:
    out = T.output_path(args.out)
    draw, config, rules = load_draw(args.draw, lambda c: Rules(c, args.cdb, policy_dir))
    run = read_json(args.play / 'run.json')
    if not isinstance(run, dict) or run.get('schema') != RUN_SCHEMA or run.get('draw_sha256') != sha(args.draw) or run.get('config') != config.name \
            or not isinstance(run.get('learned_hands_match_model'), bool):
        fail(args.play, 'この draw から作った play の出力ではありません')
    if run.get('policy_sha256') != rules.policy.files or run.get('evaluation_sha256') != draw['evaluation']['sha256']:
        fail(args.play, '方針（scripts/verify/policy）または評価手札が play のときと違います（同じ条件で classify するか、play をやり直してください）')
    journal = Journal(args.play / 'rows.jsonl')
    known = {(h['key'], n) for h in draw['hands'] for n in range(1 + EXTRA_ORDERS)}
    if extra := journal.results.keys() - known:
        fail(args.play, f'draw に無い局があります: {sorted(extra)[:3]}')
    results: dict[tuple[str, int], dict] = {}
    missing, unfinished = 0, 0
    for hand in draw['hands']:
        for order in range(1 + EXTRA_ORDERS):
            if order and not ((first := results.get((hand['key'], 0))) and needs_more(first)):
                break
            at = (hand['key'], order)
            row = journal.results.get(at)
            if row is None and journal.interrupted[at]:  # 盤面未達ではなく、止まったもの
                unfinished += 1
                row = {'error': {'kind': 'interrupted', 'detail': '結果を残さずに止まりました'}, 'board': None, 'acts': []}
            if row is None:
                missing += 1
            else:
                results[at] = evaluate(config, rules, hand, row, run['learned_hands_match_model'])
    if (missing or unfinished) and not args.allow_partial:
        fail(args.play, f'play が終わっていません（未実行 {missing} 局、中断 {unfinished} 局）。--resume で続けるか、途中の集計なら --allow-partial を付けてください')
    rows, retried, recovered = [], 0, 0
    for hand in draw['hands']:
        orders = [(n, results[hand['key'], n]) for n in range(1 + EXTRA_ORDERS) if (hand['key'], n) in results]
        if not orders or orders[0][0]:
            continue
        again = [r for n, r in orders if n]
        retried += bool(again)
        recovered += any(r['outcome'] == SUCCESS for r in again)
        rows.append({'schema': HAND_SCHEMA, 'hand_id': hand['hand_id'], 'key': hand['key'], 'codes': hand['codes'], 'names': rules.names(hand['codes']),
                     'learned': hand['learned'], 'category': orders[0][1]['outcome'],
                     'site_goals_any_order': [g.id for g in config.goals if any(r['site_goals'].get(g.id) for _, r in orders)],
                     'orders': [{'order': n, 'seed': hand['order_seeds'][n], **r} for n, r in orders]})
    summary = {
        'schema': SUMMARY_SCHEMA, 'config': config.name, 'complete': not missing and not unfinished, 'missing_episodes': missing, 'interrupted_episodes': unfinished,
        'deck': draw['deck'], 'model': {**run['model'], 'learned_hands_match_model': run['learned_hands_match_model']}, 'engine': run['engine'],
        'evaluation': draw['evaluation'], 'learned': draw['learned'], 'policy_sha256': {'draw': draw['policy_sha256'], 'classify': rules.policy.files},
        'draw': {'sha256': run['draw_sha256'], 'seed': draw['seed'], 'hands': len(draw['hands']), **draw['counts']},
        'category_names': CATEGORIES, 'goals': [{'id': g.id, 'name': g.name} for g in config.goals],
        'first_pass': tally([r for (_, n), r in results.items() if n == 0], config.goals),
        'extra_orders': {**tally([r for (_, n), r in results.items() if n], config.goals), 'hands': retried, 'hands_recovered': recovered}}
    with T.staged(out) as tmp:
        (tmp / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        (tmp / 'hands.jsonl').write_text(dump_lines(rows), encoding='utf-8')
        (tmp / 'failures.jsonl').write_text(dump_lines([r for r in rows if r['category'] != SUCCESS]), encoding='utf-8')
    first, more = summary['first_pass'], summary['extra_orders']
    print(f'{config.name}: 初回 {first["episodes"]} 局（成功 {first["success"]} / 判定できた {first["judged"]}）'
          + ''.join(f'、{name} {first["categories"][c]}' for c, name in CATEGORIES.items()))
    print(f'山札を変えた打ち直し {more["episodes"]} 局（{retried} 手、うち一度でも成功 {recovered} 手） → {args.out}')
    return 0


# --- questions ---

class QuestionInput(NamedTuple):
    config: K.DeckConfig
    deck: dict
    hands: list[dict]
    source: dict


def load_questions_input(path: Path, rules_for: Callable[[K.DeckConfig], Rules]) -> QuestionInput:
    """classify のフォルダなら失敗した手札、draw.json なら全手札（まだ打たせていない）。"""
    if not path.is_dir():
        draw, config, _ = load_draw(path, rules_for)
        return QuestionInput(config, draw['deck'], [{**h, 'category': 'not_played', 'site_goals_any_order': []} for h in draw['hands']],
                             {'kind': 'draw', 'sha256': sha(path)})
    summary = read_json(path / 'summary.json')
    if not isinstance(summary, dict) or summary.get('schema') != SUMMARY_SCHEMA:
        fail(path, 'classify の出力ではありません')
    config = get_config(summary.get('config'))
    main, extra = check_deck_info(M.get(summary, 'deck', str(path)), path)
    check_recipe(config, main, extra, path, rules_for(config).db.norm)
    try:
        hands = [json.loads(line) for line in (path / 'failures.jsonl').read_text(encoding='utf-8').splitlines()]
    except (OSError, ValueError) as e:
        raise M.InputError(f'{path / "failures.jsonl"}: 読めません: {e}') from e
    for h in hands:
        M.need(isinstance(h, dict) and h.get('schema') == HAND_SCHEMA and h.get('category') in CATEGORIES and isinstance(h.get('site_goals_any_order'), list),
               str(path / 'failures.jsonl'), '未対応の行があります')
        M.get_ints(h, 'codes', f'{path} の手札 {h.get("hand_id")}')
    return QuestionInput(config, summary['deck'], hands, {'kind': 'classify', 'sha256': sha(path / 'summary.json')})


def make_question(data: QuestionInput, hand: dict, goal: K.Goal, cards: D.Cards, version: str) -> dict:
    """1 手札 × 1 段階。サイトで解けないものは url を作らず、探索対象外の理由を書く。"""
    def blocked(codes: list[int]) -> list[int]:
        return sorted({c for c in codes if c == 0 or cards.canonical(c) not in cards.supported})

    target = goal.share()
    reasons = [f'{label}に、サイトが未対応のカードがあります: ' + '、'.join(f'{cards.name(c)} [{c}]' for c in bad)
               for label, codes in (('初手', hand['codes']), ('目標', [c for g in D.GROUPS for c in target[g]])) if (bad := blocked(codes))]
    url = None
    if not reasons:
        try:
            url = D.share_url({'engine_version': version, 'main': data.deck['main'], 'extra': data.deck['extra'], 'hand': hand['codes'],
                               'goal': target, 'zones': list(goal.zones) if goal.zones else None, 'route': None}, cards.canonical)
        except D.ShareError as e:
            reasons.append(str(e))
    return {'schema': QUESTION_SCHEMA, 'id': f'{hand["hand_id"]}-{goal.id}', 'hand_id': hand['hand_id'], 'key': hand['key'], 'hand': [{'code': c, 'name': cards.name(c)} for c in hand['codes']],
            'category': hand['category'], 'stage': goal.id, 'stage_name': goal.name, 'goal': target, 'zones': list(goal.zones) if goal.zones else None,
            'reached_by_model': goal.id in hand['site_goals_any_order'], 'status': 'out_of_scope' if reasons else 'ready', 'out_of_scope_reasons': reasons,
            'url': url, 'engine_version': version, 'config': data.config.name, 'main_sha256': data.deck['main_sha256'], 'extra_sha256': data.deck['extra_sha256'],
            'unknown_deck_cards': blocked([*data.deck['main'], *data.deck['extra']]), 'source': data.source}


def run_questions(args: argparse.Namespace, policy_dir: Optional[Path]) -> int:
    out = T.output_path(args.out)
    data = load_questions_input(args.source, lambda c: Rules(c, args.cdb, policy_dir))
    try:
        folder = D.ensure_engine(args.engine_version, args.engine_dir or D.cache_root(), args.offline)
        cards = D.Cards(D.find_cdb(args.cdb), D.load_ledger(folder))
    except D.RouteError as e:
        raise M.Unavailable(f'サイトの台帳（cards.json）を使えません: {e}') from e
    hands = [h for h in data.hands if h['category'] != 'engine_error']  # 盤面未達ではないので、解かせる問題にしない
    rows = [make_question(data, h, g, cards, args.engine_version) for h in hands for g in data.config.goals]
    with T.staged(out, folder=False) as tmp:
        tmp.write_text(dump_lines(rows), encoding='utf-8')
    ready = sum(r['status'] == 'ready' for r in rows)
    print(f'{data.config.name}: {len(hands)} 手 × {len(data.config.goals)} 段階 = {len(rows)} 問（URL あり {ready}、探索対象外 {len(rows) - ready}）'
          + (f'、エンジンエラーの {len(data.hands) - len(hands)} 手は除いた' if len(data.hands) != len(hands) else '') + f' → {args.out}')
    return 0


# --- 入口 ---

def main(argv: Optional[list[str]] = None, *, policy_dir: Optional[Path] = None, open_session: Optional[Callable] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('draw', help='評価手札を除いた自然配札を引く（ホスト）')
    p.add_argument('--config', required=True, help=f'デッキの設定（{"、".join(K.CONFIGS)}）')
    p.add_argument('--ydk', type=Path, help='デッキ（既定は設定のもの。設定の構築と違えば止まる）')
    p.add_argument('--count', type=int, required=True, help='引く手数（重複と評価手札を除いた数）')
    p.add_argument('--seed', type=M.seed_number, default=1, help='配札と山札順のシード（既定 1）')
    p.add_argument('--exclude', action='append', default=[], metavar='PATH[#項目]', help='追加で除外する手札（JSON・JSONL、手本フォルダ#区分、前回の draw.json#hands）。何度でも指定できる')
    p.add_argument('--out', type=Path, required=True, help='書き出す JSON（新しく作る）')
    p = sub.add_parser('play', help='モデルに 1 ターン目を打たせる（train_container.sh）')
    p.add_argument('draw', type=Path, help='draw の出力')
    p.add_argument('--model', type=Path, help='モデルのフォルダ（manifest.json がある場所。既定は設定のもの）')
    p.add_argument('--out', type=Path, required=True, help='記録のフォルダ（新しく作る。--resume のときは前回のもの）')
    p.add_argument('--resume', action='store_true', help='前回の続きから始める')
    p.add_argument('--retry-errors', action='store_true', help='エンジンエラーになった局も、もう一度打つ')
    p.add_argument('--max-episodes', type=int, help='今回打つ局数の上限（超えたら終了コード 1 で止まる）')
    p = sub.add_parser('classify', help='結果を区分ごとに集計する（ホスト）')
    p.add_argument('draw', type=Path, help='draw の出力')
    p.add_argument('play', type=Path, help='play の出力')
    p.add_argument('--out', type=Path, required=True, help='集計のフォルダ（新しく作る）')
    p.add_argument('--allow-partial', action='store_true', help='play が途中でも集計する（summary.json の complete は false）')
    p = sub.add_parser('questions', help='手順なしの URL を作る（ホスト）')
    p.add_argument('source', type=Path, help='classify の出力フォルダ（失敗した手札）か、draw の出力（全手札）')
    p.add_argument('--out', type=Path, required=True, help='書き出す JSONL（新しく作る）')
    p.add_argument('--engine-version', default=D.LATEST_ENGINE, help=f'URL に書くサイトのエンジンの版（既定 {D.LATEST_ENGINE}）。台帳もこの版を使う')
    p.add_argument('--engine-dir', type=Path, help='エンジンの置き場（既定: ~/.cache/yugioh-ai/board-sim）')
    p.add_argument('--offline', action='store_true', help='エンジンをサイトから取得しない')
    for p in sub.choices.values():
        p.add_argument('--cdb', metavar='PATH', help='cards.cdb（既定: 自動で探す）')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'play':
            return run_play(args, policy_dir, open_session)
        return {'draw': run_draw, 'classify': run_classify, 'questions': run_questions}[args.mode](args, policy_dir)
    except (M.InputError, D.ShareError, UnicodeDecodeError) as e:
        print(f'[board-sim-collect] エラー: {e}', file=sys.stderr)
        return 2
    except (M.Unavailable, OSError, sqlite3.Error) as e:
        print(f'[board-sim-collect] エラー: {e}', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
