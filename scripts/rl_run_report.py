#!/usr/bin/env python3
"""学習ランのログから、時間の内訳・充填率・手本カテゴリ別の統計を集計する（標準ライブラリだけ、読み取り専用）。

  python3 scripts/rl_run_report.py RUN [RUN ...] [--json] [--repo-root DIR]

RUN は log.jsonl・config.json・segments/*/minibatches.jsonl がある学習ラン。複数渡すと、先頭のランとの差も出す。
稼働中・途中終了のランも集計し、未完了と明示する。欠けた区間や壊れた行は「注意」に出す。

数え方:
  ・seconds_total はプロセス起動からの累積なので、区間ごとの差分を取る。再開（start の再出力や値の減少）でリセットを扱う。
  ・定常更新時間 = (update_step + update_fetch の増分) / 更新回数。各プロセスの初回区間（コンパイルを含む）は除く。
  ・env_step は並列ワーカーの合計秒数で、壁時計ではない。
  ・確保マスはログに記録がない。手本の索引（train-index.json）とバケット設定から、学習コードと同じ規則で再計算する。
    系列長の合計が記録（reh_context_steps）と合わないバッチは「不明」に分け、充填率に入れない。
  ・復習損失はバッチ内の有効ラベル全体の平均なので、手本の重みは「その有効ラベル数 / バッチの有効ラベル数」。
  ・checkpoint の時間は記録値（seconds）を使う。ないときだけ直前イベントとの差で代え、推定値と明示する。
  ・索引の欠けなどで有効ラベルをカテゴリに割り当てられないバッチは、重み・ミスの集計から除く。除いた数とカバー率を出す。
  ・「追加手本の合計」は elf_extra_demos の全カテゴリの和。ppo_batch.extra_per_batch（重点学習、scripts/rl_focus.py）があるランでは、
    期待抽選比をその本数から出し、バッチごとの追加手本の本数が設定どおりかも確かめる。
  ・ミスはバッチ単位でしか記録されない。カテゴリ別には、確実な下限・上限と、最小二乗による推定（±標準誤差）を出す。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import sys
from typing import Iterable, Iterator
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_focus  # noqa: E402

UPDATE_KEYS = ('update_step', 'update_fetch')
WALL_KEYS = ('update_fetch', 'update_step', 'update_prep', 'env_wait', 'act_infer', 'act_host')
WORKER_KEYS = ('env_step',)  # 並列ワーカーの合計秒数


def read_jsonl(path: Path, notes: list[str]) -> Iterator[dict]:
    """1 行ずつ読む。書きかけの末尾と壊れた行は飛ばして notes に残す。"""
    bad = 0
    with path.open('rb') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
            except ValueError:
                if line.endswith(b'\n'):
                    bad += 1
                else:
                    notes.append(f'{path.parent.name}/{path.name}: 末尾の書きかけの行を除外')
                continue
            yield row
    if bad:
        notes.append(f'{path.parent.name}/{path.name}: 壊れた行 {bad} 行を除外')


def ratio(a, b):
    return a / b if b else None


# ------------------------------------------------------------------ log.jsonl
def analyze_log(path: Path, notes: list[str]) -> dict:
    segments: dict[int, int] = {}
    checkpoints, starts, ended, last_time, prev_time, end = [], 0, False, None, None, None
    data, config, repeated = {}, {}, []
    totals: Counter = Counter()
    base: dict[str, float] = {}
    first = True  # プロセスの初回区間を待っている
    pending = dict(updates=0, seconds=0.0, first=False)
    steady = dict(updates=0, segments=0, segment_seconds=0.0)
    steady_time: Counter = Counter()
    seconds = updates = rows = 0
    total = None
    for d in read_jsonl(path, notes) if path.is_file() else ():
        event = d.get('event')
        try:
            now = datetime.fromisoformat(d['time_jst'])
        except (KeyError, TypeError, ValueError):
            now = None
        if event == 'start':
            starts, ended, base, first = starts + 1, False, {}, True
            pending = dict(updates=0, seconds=0.0, first=False)
            data, config = d.get('data') or data, d.get('config') or config
        elif event == 'end':
            ended, end, total = True, d, d.get('total', total)
        elif event == 'checkpoint':
            gap = (now - prev_time).total_seconds() if now and prev_time else None
            took = d.get('seconds')
            checkpoints.append(dict(id=d.get('id'), ok=d.get('ok'), seconds=gap if took is None else took, estimated=took is None,
                                    gap_seconds=gap, recorded_seconds=took))
            if gap is not None and d.get('seconds') is not None and abs(gap - d['seconds']) > 5:
                notes.append(f"checkpoint {d.get('id')}: 直前イベントとの差 {gap:.0f} 秒と記録値 {d['seconds']:.0f} 秒が合わない（記録値を使う）")
        elif event == 'segment':
            n, u, s = d.get('segment'), d.get('updates') or 0, d.get('seconds') or 0.0
            if n in segments:
                repeated.append(n)
            segments[n] = segments.get(n, 0) + u  # 番号を振り直した再開では、同じフォルダに追記される
            if d.get('error'):
                notes.append(f"区間 {n}: エラー {d['error']}")
            rows, updates, seconds, total = rows + 1, updates + u, seconds + s, d.get('total', total)
            pending = dict(updates=pending['updates'] + u, seconds=pending['seconds'] + s, first=pending['first'] or first)
            if not first and not pending['first']:
                steady['segments'] += 1
                steady['segment_seconds'] += s
            first = False
            cum = d.get('seconds_total')
            if not cum:
                notes.append(f'区間 {n}: seconds_total がない')
            else:
                if any(cum.get(k, 0) < v for k, v in base.items()):
                    notes.append(f'区間 {n}: seconds_total が減った（再開とみなし、初回区間として扱う）')
                    if not pending['first']:
                        steady['segments'] -= 1
                        steady['segment_seconds'] -= s
                    base, pending['first'] = {}, True
                delta = {k: v - base.get(k, 0) for k, v in cum.items()}
                totals.update(delta)
                if not pending['first']:
                    steady['updates'] += pending['updates']
                    steady_time.update(delta)
                base, pending = cum, dict(updates=0, seconds=0.0, first=False)
        if now:
            prev_time = last_time = now
    if repeated:
        notes.append(f'同じ番号の区間が複数回記録されている: {repeated}（更新回数は合算して照合する）')
    su = steady['updates']
    known = sum(totals[k] for k in totals if k not in WORKER_KEYS)
    return dict(
        complete=ended, starts=starts, last_event=last_time.isoformat() if last_time else None, end=end,
        segments=rows, total_steps=total, updates=updates, segment_seconds=seconds,
        checkpoints=dict(count=len(checkpoints), rows=checkpoints,
                         seconds=sum(c['seconds'] or 0 for c in checkpoints),
                         estimated=sum(c['estimated'] for c in checkpoints), unknown=sum(c['seconds'] is None for c in checkpoints),
                         gap_seconds=sum(c['gap_seconds'] or 0 for c in checkpoints),
                         recorded_seconds=sum(c['recorded_seconds'] or 0 for c in checkpoints)),
        wall_breakdown=dict({k: totals[k] for k in WALL_KEYS if k in totals},
                            **{k: v for k, v in totals.items() if k not in WALL_KEYS + WORKER_KEYS}),
        unaccounted_seconds=seconds - known if totals else None,
        worker_seconds={k: totals[k] for k in WORKER_KEYS if k in totals},
        steady=dict(updates=su, segments=steady['segments'],
                    seconds_per_update=ratio(sum(steady_time[k] for k in UPDATE_KEYS), su),
                    segment_seconds_per_segment=ratio(steady['segment_seconds'], steady['segments']),
                    per_update={k: v / su for k, v in steady_time.items()} if su else {}),
        data=data, config=config, segment_updates=segments)


# ------------------------------------------------------------------ 手本の索引
def short_names(paths: list[str]) -> dict[str, str]:
    """手本フォルダの表示名。末尾の frozen* を除いた最後の 2 階層（cf/ の下は cf から）。重なるときは全体を使う。"""
    out = {}
    for p in paths:
        parts = [x for x in Path(p).parts if x not in ('.', '/')]
        if len(parts) > 2 and parts[-1].startswith('frozen'):
            parts.pop()
        out[p] = '/'.join(parts[parts.index('cf'):] if 'cf' in parts else parts[-2:])
    count = Counter(out.values())
    return {p: n if count[n] == 1 else p for p, n in out.items()}


def find_root(run: Path, rel: str) -> Path | None:
    return next((p for p in run.resolve().parents if (p / rel).is_dir()), None)


def load_demos(config: dict, run: Path, root: Path | None, notes: list[str]) -> tuple[dict, dict, bool]:
    """(手本の id -> 情報, カテゴリ -> 固有数など, 全索引を読めたか)。"""
    base = config.get('elf_base_demos')
    specs = [dict(path=base, repeat=1, base=True)] if base else []
    specs += [dict(path=s['path'], repeat=int(s.get('repeat', 1)), base=False) for s in config.get('elf_extra_demos') or []]
    names = short_names([s['path'] for s in specs if not s['base']])
    cases, cats, whole = {}, {}, bool(base)
    if not base:
        notes.append('config に elf_base_demos がないので、基本手本は id の接頭辞で分類する')
    split = str(config.get('train_split') or 'train')
    for spec in specs:
        where = root or find_root(run, spec['path'])
        idx_name = f'{split}-index.json' if spec['base'] else 'train-index.json'
        index = where / spec['path'] / idx_name if where else None
        try:
            rows = json.loads(index.read_text()) if index else None
        except (OSError, ValueError):
            rows = None
        if rows is None:
            notes.append(f"手本の索引を読めない: {spec['path']}/{idx_name}")
            whole = False
            continue
        for r in rows:
            if not r.get('ok', True):
                continue
            name = f"base:{r.get('kind', '?')}" if spec['base'] else names[spec['path']]
            if r['case_id'] in cases:
                notes.append(f"手本 id が複数の索引にある: {r['case_id']}（先の索引に数える）")
                continue
            cases[r['case_id']] = dict(category=name, length=r.get('decisions'), labels=r.get('loss_steps'))
            c = cats.setdefault(name, dict(unique_cases=0, repeat=spec['repeat'], sequences=0, base=spec['base']))
            c['unique_cases'] += 1
            c['sequences'] += spec['repeat']
    return cases, cats, whole


# ------------------------------------------------------------------ minibatches.jsonl
def bucket(n: int, buckets: list[int]) -> int | None:
    return next((b for b in sorted(buckets) if n <= b), None)


class Fill:
    """確保マスと実データ。形状が分からないバッチは件数だけ数える。"""
    def __init__(self):
        self.shapes, self.unknown, self.cells, self.real, self.loss = Counter(), 0, 0, 0, 0

    def add(self, length: int | None, width: int, real: int, loss: int):
        if length is None:
            self.unknown += 1
            return
        self.shapes[length, width] += 1
        self.cells += length * width
        self.real += real
        self.loss += loss

    def result(self) -> dict:
        n = sum(self.shapes.values())
        return dict(batches=n, unknown_shape_batches=self.unknown, allocated_cells=self.cells, real_steps=self.real,
                    loss_steps=self.loss, fill_rate=ratio(self.real, self.cells), loss_fill_rate=ratio(self.loss, self.cells),
                    shapes=[dict(length=t, sequences=k, count=c, share=c / n) for (t, k), c in sorted(self.shapes.items())])


def solve(a: list[list[float]]) -> list[list[float]] | None:
    """逆行列（ガウス・ジョルダン）。特異なら None。"""
    n = len(a)
    m = [row[:] + [float(i == j) for j in range(n)] for i, row in enumerate(a)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[p][i]) < 1e-9:
            return None
        m[i], m[p] = m[p], m[i]
        m[i] = [x / m[i][i] for x in m[i]]
        for r in range(n):
            if r != i and m[r][i]:
                f = m[r][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [row[n:] for row in m]


class MissRegression:
    """ミス数 = Σ カテゴリのミス率 × 有効ラベル数、の最小二乗解と不均一分散に頑健な標準誤差。
    バッチは保持しない。add で正規方程式を足し込み、残差が要る標準誤差だけ solve で同じ行をもう一度読む。"""
    def __init__(self):
        self.n, self.xx, self.xy = 0, defaultdict(Counter), Counter()

    def add(self, x: dict[str, int], y: int):
        self.n += 1
        for a, va in x.items():
            self.xy[a] += va * y
            for b, vb in x.items():
                self.xx[a][b] += va * vb

    def solve(self, again: Iterable[tuple[dict[str, int], int]]) -> dict[str, tuple[float, float]]:
        names = sorted(self.xx)
        n = len(names)
        inv = solve([[float(self.xx[a][b]) for b in names] for a in names]) if self.n > n else None
        if not inv:
            return {}
        beta = {k: sum(p * self.xy[b] for p, b in zip(inv[i], names)) for i, k in enumerate(names)}
        meat: dict[str, Counter] = defaultdict(Counter)
        for x, y in again:
            e2 = (y - sum(v * beta[k] for k, v in x.items())) ** 2
            for a, va in x.items():
                for b, vb in x.items():
                    meat[a][b] += va * vb * e2
        out = {}
        for i, k in enumerate(names):
            var = sum(inv[i][p] * meat[a][b] * inv[q][i] for p, a in enumerate(names) for q, b in enumerate(names))
            out[k] = (beta[k], max(var, 0.0) ** 0.5)
        return out


def assign_labels(m: dict, cases: dict) -> tuple[dict[str, int] | None, int | None]:
    """(カテゴリごとの有効ラベル数, ミス数)。割り当てられないバッチと、正解率の記録がないバッチは None。"""
    labels, acc = int(m.get('reh_steps') or 0), m.get('reh_acc')
    infos = [cases.get(x.split('#')[0]) for x in m.get('rehearsal') or []]
    here: Counter = Counter()
    for i in infos:
        if i and i['labels'] is not None:
            here[i['category']] += i['labels']
    known = all(i and i['labels'] is not None for i in infos) and sum(here.values()) == labels
    return here if known else None, None if acc is None else round((1 - acc) * labels)


def fit_rows(files: list[tuple[Path, int]], cases: dict) -> Iterator[tuple[dict[str, int], int]]:
    """回帰に使うバッチを読み直す。稼働中に増えた行は、1 回目に読んだ行数で切る。"""
    for path, count in files:
        for m in islice(read_jsonl(path, []), count):
            here, misses = assign_labels(m, cases) if m.get('rehearsal') else (None, None)
            if here is not None and misses is not None:
                yield {c: k for c, k in here.items() if k}, misses


def analyze_minibatches(run: Path, config: dict, log: dict, root: Path | None, notes: list[str]) -> dict:
    cases, cats, whole = load_demos(config, run, root, notes)
    try:
        focus = rl_focus.settings(config)
    except (TypeError, ValueError) as e:
        focus = None
        notes.append(f'重点学習の設定を読めないので、一様抽選として扱う: {e}')
    extra_count: Counter = Counter()  # 復習バッチごとの (本数, 追加手本の本数)。分類できない手本があれば None
    speed = config.get('speedup') or {}
    longest = (log['data'] or {}).get('max_length') or (max((c['length'] or 0 for c in cases.values()), default=0) if whole else None)
    reh_buckets = ([b for b in speed.get('reh_buckets') or [] if b < longest] + [longest]) if longest else None
    ppo_buckets = speed.get('ppo_buckets')
    if speed.get('compact_update'):
        notes.append('compact_update が有効: 充填率は LSTM の [長さ x 列数] の値。モデルの大半は詰めた手だけを計算するので、更新時間の目安には使えない')
    reh, ppo = Fill(), Fill()
    stat: dict[str, Counter] = defaultdict(Counter)
    share: Counter = Counter()
    drawn: dict[str, set] = defaultdict(set)
    fit, files = MissRegression(), []
    tally: Counter = Counter()
    missing, short, open_rows = [], [], {}
    done = log['segment_updates']
    dirs = {int(p.name): p for p in (run / 'segments').glob('*') if p.name.isdigit()}
    for n in sorted(set(dirs) | {k for k in done if isinstance(k, int)}):
        path = dirs[n] / 'minibatches.jsonl' if n in dirs else None
        if path is None or not path.is_file():
            if n in done:
                missing.append(n)
            else:
                open_rows[n] = 0
            continue
        count = 0
        for m in read_jsonl(path, notes):
            count += 1
            tally['updates'] += 1
            # PPO: src = [呼び出し, 分割, 長さ, 損失手数] をチャンクごとに持つ。なければ 1 チャンク
            sizes = [s[2] for s in m.get('src') or []] or [m.get('chunk_steps') or 0]
            ppo.add(bucket(max(sizes), ppo_buckets) if ppo_buckets else None, len(sizes), sum(sizes), m.get('ppo_steps') or 0)
            names = m.get('rehearsal') or []
            if not names:
                tally['no_rehearsal'] += 1
                continue
            tally['rehearsals'] += 1
            labels = int(m.get('reh_steps') or 0)
            infos = [cases.get(x.split('#')[0]) for x in names]
            lengths = [i and i['length'] for i in infos]
            real = m.get('reh_context_steps') or 0
            known = all(x is not None for x in lengths) and sum(lengths) == real
            if not known and all(x is not None for x in lengths):
                tally['length_mismatch'] += 1
            reh.add(bucket(max(lengths), reh_buckets) if known and reh_buckets else None, len(names), real, labels)
            seen = set()
            for x, info in zip(names, infos):
                case = x.split('#')[0]
                cat = info['category'] if info else '索引なし:' + case.split('-')[0]
                stat[cat]['draws'] += 1
                stat[cat]['copy_draws'] += '#' in x
                drawn[cat].add(case)
                seen.add(cat)
            kinds = [cats[i['category']]['base'] if i else None for i in infos]
            extra_count[None if None in kinds else (len(names), kinds.count(False))] += 1
            here, misses = assign_labels(m, cases)
            for cat in seen:
                stat[cat]['batches'] += 1
                stat[cat]['label_batches'] += here is not None
                stat[cat]['miss_batches'] += here is not None and misses is not None
            if misses is not None:
                tally['labels'] += labels
                tally['misses'] += misses
            if here is None:
                tally['label_unknown'] += 1
                continue
            tally['label_known'] += 1
            for cat, k in here.items():
                stat[cat]['labels'] += k
                share[cat] += k / labels if labels else 0
                if misses is not None:
                    stat[cat]['miss_labels'] += k
                    stat[cat]['miss_low'] += max(0, misses - (labels - k))
                    stat[cat]['miss_high'] += min(misses, k)
            if misses is not None:
                tally['miss_known'] += 1
                fit.add({c: k for c, k in here.items() if k}, misses)
        files.append((path, count))
        if n not in done:
            open_rows[n] = count
        elif count != done[n]:
            short.append(dict(segment=n, rows=count, expected=done[n]))
    if missing:
        notes.append(f'minibatches.jsonl がない区間: {missing}（充填率と手本の統計に入っていない）')
    if short:
        notes.append('更新回数と minibatches.jsonl の行数が合わない区間: '
                     + ', '.join(f"{s['segment']}（{s['rows']}/{s['expected']}）" for s in short))
    if open_rows:
        notes.append('log.jsonl に完了の記録がない区間: ' + ', '.join(f'{k}（{v} 更新）' for k, v in open_rows.items())
                     + '。充填率と手本の統計には含む')
    if tally['length_mismatch']:
        notes.append(f"索引の系列長と記録が合わない復習バッチ {tally['length_mismatch']} 件（索引が学習時から変わった可能性）")
    if tally['label_unknown']:
        notes.append(f"有効ラベルをカテゴリに割り当てられない復習バッチ {tally['label_unknown']} 件（ラベル・重み・ミスから除外）")
    if tally['label_known'] > tally['miss_known']:
        notes.append(f"正解率（reh_acc）の記録がない復習バッチ {tally['label_known'] - tally['miss_known']} 件（ミスから除外）")
    rates = fit.solve(fit_rows(files, cases))
    unread = sum(done[n] for n in missing) + sum(max(0, s['expected'] - s['rows']) for s in short)

    def coverage(target, counted):
        return dict(target_batches=target, counted_batches=counted, excluded_batches=target - counted, coverage=ratio(counted, target))
    draws = sum(s['draws'] for s in stat.values())
    pool = sum(c['sequences'] for c in cats.values()) if whole else None
    pools = {b: sum(c['sequences'] for c in cats.values() if c['base'] == b) for b in (True, False)}

    def expected(c):
        if not pool:
            return None
        if not focus:
            return ratio(c['sequences'], pool)
        size, k = focus
        return ratio(c['sequences'] * (size - k if c['base'] else k), size * pools[c['base']])
    rows = []
    for cat in dict.fromkeys([*cats, *sorted(stat)]):
        s, c, k = stat[cat], cats.get(cat), stat[cat]['miss_labels']
        est = rates.get(cat)
        rows.append(dict(
            category=cat, unique_cases=c and c['unique_cases'], repeat=c and c['repeat'], sequences=c and c['sequences'],
            expected_draw_share=expected(c) if c else None,
            draws=s['draws'], draw_share=ratio(s['draws'], draws), original_draws=s['draws'] - s['copy_draws'],
            copy_draws=s['copy_draws'], distinct_cases_drawn=len(drawn[cat]), batches=s['batches'], labels=s['labels'],
            label_coverage=coverage(s['batches'], s['label_batches']), miss_coverage=coverage(s['batches'], s['miss_batches']),
            label_share=ratio(s['labels'], sum(x['labels'] for x in stat.values())),
            batch_weight=ratio(share[cat], tally['label_known']),
            miss_rate_low=ratio(s['miss_low'], k), miss_rate_high=ratio(s['miss_high'], k),
            miss_rate_estimate=est and est[0], miss_rate_stderr=est and est[1]))
    extra = [r for r in rows if r['category'] in cats and not cats[r['category']]['base']]

    def total(key):
        return None if any(r[key] is None for r in extra) else sum(r[key] for r in extra)
    group = dict(unique_cases=total('unique_cases'), sequences=total('sequences'), unclassified_batches=extra_count[None],
                 **{k: total(k) for k in ('expected_draw_share', 'draws', 'draw_share', 'labels', 'label_share', 'batch_weight')}) if extra else None
    checked = None
    if focus:
        good, seen_batches = extra_count[focus], sum(extra_count.values())
        checked = dict(batch=focus[0], extra_per_batch=focus[1], batches=seen_batches, as_configured=good, unclassified=extra_count[None],
                       mismatched=seen_batches - good - extra_count[None])
        if checked['mismatched']:
            notes.append(f"重点学習の本数が設定（{focus[0]} 本中 {focus[1]} 本）と違う復習バッチ {checked['mismatched']} 件")
        if checked['unclassified']:
            notes.append(f"索引にない手本があり、重点学習の本数を確かめられない復習バッチ {checked['unclassified']} 件")
    return dict(focused_rehearsal=checked, extra_demos=group,
                updates=tally['updates'], rehearsal_updates=tally['rehearsals'], no_rehearsal_updates=tally['no_rehearsal'],
                missing_segments=missing, short_segments=short, unlogged_segments=open_rows,
                rehearsal=reh.result(), ppo=ppo.result(), categories=rows,
                label_coverage=coverage(tally['rehearsals'], tally['label_known']),
                miss_coverage=coverage(tally['rehearsals'], tally['miss_known']), unread_updates=unread,
                categories_complete=tally['miss_known'] == tally['rehearsals'] and not unread,
                labels=tally['labels'], misses=tally['misses'], miss_rate=ratio(tally['misses'], tally['labels']))


def analyze(run: Path, root: Path | None = None) -> dict:
    notes: list[str] = []
    if not (run / 'log.jsonl').is_file():
        notes.append('log.jsonl がない')
    log = analyze_log(run / 'log.jsonl', notes)
    try:
        config = json.loads((run / 'config.json').read_text())
    except (OSError, ValueError):
        config = log['config']
        notes.append('config.json を読めない' + ('ので、log.jsonl の start の設定を使う' if config else ''))
    batches = analyze_minibatches(run, config, log, root, notes)
    for k in ('config', 'segment_updates'):
        log.pop(k)
    return dict(run=run.name, path=str(run), **log, minibatches=batches, notes=notes)


# ------------------------------------------------------------------ 表示
def table(rows: list[list]) -> str:
    def width(s):
        return sum(2 if unicodedata.east_asian_width(c) in 'WFA' else 1 for c in s)
    cells = [[str(c) for c in r] for r in rows]
    w = [max(width(r[i]) for r in cells) for i in range(len(cells[0]))]
    return '\n'.join('  ' + '  '.join(c + ' ' * (w[i] - width(c)) if i == 0 else ' ' * (w[i] - width(c)) + c
                                      for i, c in enumerate(r)) for r in cells)


def num(x, digits=0, unit=''):
    return '-' if x is None else f'{x:,.{digits}f}{unit}'


def pct(x, digits=1):
    return '-' if x is None else f'{100 * x:.{digits}f}%'


def checkpoint_basis(ck: dict) -> str:
    """記録値でないものが混ざるときの断り書き。"""
    guessed = ck['estimated'] - ck['unknown']
    return (f"、うち {guessed} 回は直前イベントとの差による推定値" if guessed else '') + (f"、{ck['unknown']} 回は時間不明" if ck['unknown'] else '')


def cover(c: dict) -> str:
    if not c['target_batches']:
        return '0/0'
    ex = f"・除外{num(c['excluded_batches'])}" if c['excluded_batches'] else ''
    return f"{num(c['counted_batches'])}/{num(c['target_batches'])}（{pct(c['coverage'])}{ex}）"


def checkpoint_cell(ck: dict) -> str:
    if ck['count'] and ck['unknown'] == ck['count']:
        return '-（時間不明）'
    guessed = ck['estimated'] - ck['unknown']
    tags = (['推定'] if guessed else []) + (['時間不明'] if ck['unknown'] else [])
    return num(ck['seconds']) + (f"（{'・'.join(tags)}を含む）" if tags else '')


def render(r: dict) -> str:
    s, b, ck = r['steady'], r['minibatches'], r['checkpoints']
    state = '完了' if r['complete'] else f"未完了（end の記録なし。稼働中か途中終了。最終イベント {r['last_event']}）"
    out = [f"=== {r['run']} ===", f'状態: {state}',
           f"区間 {r['segments']} / 総ステップ {num(r['total_steps'])} / 更新 {num(r['updates'])}"
           + (f" / 起動 {r['starts']} 回" if r['starts'] > 1 else ''),
           '', '[1] 時間', table([
               ['項目', '秒', '時間'],
               ['セグメント壁時計の合計', num(r['segment_seconds'], 1), num(r['segment_seconds'] / 3600, 2)],
               [f"checkpoint 検証・保存（{ck['count']} 回{checkpoint_basis(ck)}）", num(ck['seconds'], 1), num(ck['seconds'] / 3600, 2)]]),
           f"定常更新時間: {num(s['seconds_per_update'], 3)} 秒/更新"
           f"（update_step + update_fetch、初回区間を除く {s['segments']} 区間・{num(s['updates'])} 更新）", '',
           '壁時計の内訳（seconds_total、初回区間を含む）']
    wall = r['segment_seconds']
    rows = [['項目', '秒', '割合', '定常 秒/更新']]
    rows += [[k, num(v, 1), pct(ratio(v, wall)), num(s['per_update'].get(k), 4)] for k, v in r['wall_breakdown'].items()]
    rows.append(['計測外', num(r['unaccounted_seconds'], 1), pct(ratio(r['unaccounted_seconds'] or 0, wall)), ''])
    out.append(table(rows))
    for k, v in r['worker_seconds'].items():
        out.append(f'  ※ {k} = {v:,.1f} 秒は並列ワーカーの合計秒数で、壁時計ではない（上の表と足さない）')
    out += ['', '[2] 充填率（確保マスは索引とバケット設定からの再計算）']
    rows = [['', 'バッチ', '確保マス', '実データ', '充填率', '損失対象', '損失充填率', '形状不明']]
    for name, f in (('復習', b['rehearsal']), ('PPO', b['ppo'])):
        rows.append([name, num(f['batches']), num(f['allocated_cells']), num(f['real_steps']), pct(f['fill_rate']),
                     num(f['loss_steps']), pct(f['loss_fill_rate']), num(f['unknown_shape_batches'])])
    out.append(table(rows))
    rows = [['形状（長さ×本数）', '回数', '割合']]
    for name, f in (('復習', b['rehearsal']), ('PPO', b['ppo'])):
        rows += [[f"{name} {x['length']}×{x['sequences']}", num(x['count']), pct(x['share'])] for x in f['shapes']]
    out.append(table(rows))
    out += ['', f"[3] 手本カテゴリ別（復習 {num(b['rehearsal_updates'])} 更新、全体ミス率 {pct(b['miss_rate'], 3)}"
                f" = {num(b['misses'])}/{num(b['labels'])}）"]
    for name, c in (('重み', b['label_coverage']), ('ミス', b['miss_coverage'])):
        out.append(f"  {name}の集計対象: 復習 {num(c['target_batches'])} バッチのうち {num(c['counted_batches'])}、"
                   f"除外 {num(c['excluded_batches'])}、カバー率 {pct(c['coverage'], 2)}")
    if not b['categories_complete']:
        out.append('  ※ 完全集計ではない。有効ラベル・実重み・ミス率（下限〜上限、推定）は集計できたバッチだけの値で、全体の範囲ではない'
                   + (f"。ほかに読めない更新が {num(b['unread_updates'])} 回ある" if b['unread_updates'] else ''))
    rows = [['カテゴリ', '固有', '×repeat', '抽選', '割合', 'うち複製', '出た固有', '有効ラベル', 'ラベル比', '実重み', '重み集計', 'ミス集計', 'ミス率 下限〜上限', '推定±SE']]
    for c in b['categories']:
        est = '-' if c['miss_rate_estimate'] is None else f"{100 * c['miss_rate_estimate']:.1f}±{100 * c['miss_rate_stderr']:.1f}%"
        rows.append([c['category'], num(c['unique_cases']), num(c['repeat']), num(c['draws']), pct(c['draw_share']), num(c['copy_draws']),
                     num(c['distinct_cases_drawn']), num(c['labels']), pct(c['label_share'], 2), pct(c['batch_weight'], 2),
                     cover(c['label_coverage']), cover(c['miss_coverage']),
                     f"{pct(c['miss_rate_low'])}〜{pct(c['miss_rate_high'])}", est])
    out.append(table(rows))
    if g := b['extra_demos']:
        out.append(f"  追加手本の合計: 抽選 {num(g['draws'])}（{pct(g['draw_share'], 2)}、期待 {pct(g['expected_draw_share'], 2)}）、"
                   f"有効ラベル {num(g['labels'])}（{pct(g['label_share'], 2)}）、実重み {pct(g['batch_weight'], 2)}")
    if f := b['focused_rehearsal']:
        out.append(f"  重点学習: {f['batch']} 本中 {f['extra_per_batch']} 本を追加手本から抽選。設定どおりのバッチ {num(f['as_configured'])}/{num(f['batches'])}")
    out += ['  実重み = バッチ内の有効ラベルに占める割合の平均（損失はバッチ内ラベルの平均）。λ と勾配クリップは含まない。',
            '  重み集計・ミス集計 = そのカテゴリが出たバッチのうち、集計できた数。',
            '  ミスはバッチ単位の記録しかない。下限〜上限は確実な範囲、推定は最小二乗（0〜100% を外れることもある）。']
    if r['notes']:
        out += ['', '注意', *(f'  ・{n}' for n in r['notes'])]
    return '\n'.join(out)


def render_comparison(reports: list[dict]) -> str:
    base = reports[0]['steady']['seconds_per_update']
    rows = [['ラン', '状態', '区間', '更新', '定常 秒/更新', '先頭との差', '復習充填率', 'PPO 充填率', '壁時計 時間', 'checkpoint 秒']]
    for r in reports:
        x, b = r['steady']['seconds_per_update'], r['minibatches']
        rows.append([r['run'], '完了' if r['complete'] else '未完了', r['segments'], num(r['updates']), num(x, 3),
                     '基準' if r is reports[0] else f'{100 * (x / base - 1):+.1f}%' if x and base else '-',
                     pct(b['rehearsal']['fill_rate']), pct(b['ppo']['fill_rate']), num(r['segment_seconds'] / 3600, 2),
                     checkpoint_cell(r['checkpoints'])])
    return '=== 比較 ===\n' + table(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path, metavar='RUN')
    p.add_argument('--json', action='store_true', help='JSON で出力する')
    p.add_argument('--repo-root', type=Path, help='手本の相対パスの基準（既定: RUN の親フォルダから探す）')
    args = p.parse_args(argv)
    for run in args.runs:
        if not run.is_dir():
            p.error(f'フォルダがありません: {run}')
        if not any((run / x).exists() for x in ('log.jsonl', 'segments')):
            p.error(f'学習ランではありません（log.jsonl も segments もない）: {run}')
    reports = [analyze(run, args.repo_root) for run in args.runs]
    if args.json:
        print(json.dumps(dict(runs=reports), ensure_ascii=False, indent=1))
    else:
        print('\n\n'.join([render(r) for r in reports] + ([render_comparison(reports)] if len(reports) > 1 else [])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
