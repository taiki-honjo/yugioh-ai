"""学習を始める直前の照合（docs/guard-and-verify-design-2026-12-25.md の 2.6）。使い方は README.md。

  python3 -I scripts/verify/gate.py --work <WORK> --gpu <0|1> -- <script.py> <引数...>   # train_container.sh が呼ぶ
  gate.require(run_dir)                                                                 # 学習入口が T.main() の直前に呼ぶ

重い検査はしない。<run-dir>/verify.json（verify.py run の検査証）が、今の config・手本・評価セット・例外・エンジン・相手デッキ・
観測を作るコード・検査コードと一致するかだけを計算し直す。手本と評価セットの場所も、今の config と例外ファイルから求め直す。1 つでも違えば終了コード 78。標準ライブラリだけで、ホストの `python3 -I` でもコンテナでも動く。
通す方法は、直して検査し直すか、期限付きの例外を記録するかの 2 つだけ（検査を飛ばす変数や引数はない）。
検査証に記録する値（versions・config_view・sources・seal）は、verify.py もここの関数で作る。
"""
import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sibling(name):
    """同じフォルダのファイルを読む（`python3 -I` では import できないため、パスで指定する）。"""
    key = f'ygo_verify_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f'{name}.py')
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


P = sibling('policy_loader')
REPO = P.REPO
OK, USAGE, REFUSED = 0, 2, 78
SCHEMA = 4  # 検査証の形式。3 には索引リンク先と elf_train.eval がない
ITEMS = [1, 2, 3, 4]

LAUNCHER = REPO / 'scripts/docker/train_container.sh'
OVERLAY = REPO / 'experiments/card-expansion-20261119'
CARD_SCRIPTS = OVERLAY / 'runtime-overlay/card-scripts'
VOCAB = OVERLAY / 'vocab/code_list-all.txt'
ENGINE_DECKS = REPO / 'assets/deck/engine-decks-20261215'  # train_container.sh の既定
MOUNTED_DECKS = REPO / 'experiments/meta-opponents-20261107/run-20261107-224631/decks'  # コンテナの中で ENGINE_DECKS が見える場所
ELF_DEMOS = 'experiments/elfnotes-rl-20261114/demos'
ELF_ADDITIONS = 'references/elfnotes-openings-20261203/opening-manifest.json'  # elf_train.OPENING_ADDITIONS
OPENING_DECKS = 'assets/deck/engine-decks-20261208'  # elf_train.opponent_fixture の既定
# 観測（cards_ など）と chain を作るコード。ファイルか、中の *.py をすべて見るフォルダ。train_container.sh が載せる元の場所で書く
RUNTIME_AREA = REPO / 'experiments/artmage-autonomous-university-gpu-20261112'
OBSERVATION = {'features': OVERLAY / 'code/compat/opponent_article_bc_common.py',  # features()
               'witness': OVERLAY / 'code/compat/article_witness.py',  # エンジンの初期化、EnvPreprocess の読み込み
               'entry': OVERLAY / 'code/artmage_entry.py', 'pins': REPO / 'experiments/artmage-ai-20261128/code/artmage_pins.py',
               'pilot_data': REPO / 'experiments/artmage-rl-training-20261112/code/pilot_data.py',  # loss を 0 にする手の番号
               'ygoai': RUNTIME_AREA / 'runtime/agent/ygoai', 'ygoenv': RUNTIME_AREA / 'runtime/agent/ygoenv/ygoenv'}  # EnvPreprocess、環境の Python 側
COMPAT = '/home/hatk8/projects/yugioh-ai'  # コンテナの中でのリポジトリの別名
# elf_train.py のうち版に入れる部分。全体を入れると、無関係な学習機能の変更で全手本を検査し直すことになる
REPLAY_PARTS = ('CARD_TABLES', 'clamp_obs', 'ClampedEnv', 'passive', 'RecordedOpponent', 'ident', 'E', 'features')  # 再生（E と features は import 文）
LOAD_PARTS = ('base_demo_dir', 'demo_rows', 'load_demos', 'PD')  # 学習する列の作り方
EVAL_PARTS = ('OPENING_ADDITIONS', 'opening_additions_path', 'hand_opening_cases', 'opening_cases', 'opening_test')  # 評価ケースの作り方

# config のうち、手本にも評価の手札にも関係しない項目。ここにない項目（知らない項目を含む）が変われば検査し直す
UNRELATED = {'anchor', 'async_eval', 'check', 'first_seat_prob', 'imitation', 'mirror', 'opening_floor', 'opening_tolerance', 'opponent_sampling',
             'opponent_tiers', 'ppo', 'ppo_batch', 'rehearsal_every', 'schedule', 'seat_by_segment', 'selection', 'self_opponent',
             'self_opponent_update', 'speedup', 'train_seed', 'urgula_guard', 'wall_hours'}


# ------------------------------------------------------------------ 検査証に記録する値
def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def seal(cert):
    """検査証の書きかけ・手直しに気づくための値。秘密鍵の署名ではないので、意図的な偽造は防げない。"""
    return sha_json({k: v for k, v in cert.items() if k != 'seal'})


def config_view(cfg):
    """config のうち、検査の結果に関わる部分。start・rl・opponents は、使う項目だけを取り出す（モデルの差し替えでは検査し直さない）。"""
    out = {k: v for k, v in cfg.items() if k not in UNRELATED and k not in ('start', 'rl', 'opponents') and not k.startswith('note')}
    start, rl = cfg.get('start'), cfg.get('rl')
    opponents = cfg.get('opponents')
    if isinstance(opponents, dict):
        opponents = {k: v.get('deck') if isinstance(v, dict) else v for k, v in opponents.items()}
    return dict(out, deck=start.get('deck') if isinstance(start, dict) else None, opponents=opponents,
                eval_pairs=rl.get('eval_pairs') if isinstance(rl, dict) else None)


def opponent_decks(cfg):
    """学習と評価の対戦相手が使う、エンジンのデッキ名。読み取れない書き方なら PolicyError。"""
    got = config_view(cfg)['opponents'] or {}
    if not isinstance(got, dict) or not all(isinstance(d, str) and d for d in got.values()):
        raise P.PolicyError(f'config の opponents は {{名前: {{"deck": デッキ名, ...}}}} で書く: {got!r}')
    return sorted(set(got.values()))


def sha_or_none(path):
    try:
        return P.file_sha(path)
    except OSError:
        return None


def tree_sha(root, suffix=''):
    """フォルダの中の全ファイル（suffix で終わるもの）の（相対パス, sha256）の一覧の sha256。"""
    rows = sorted((os.path.relpath(os.path.join(d, f), root), sha_or_none(os.path.join(d, f)))
                  for d, _, files in os.walk(root) for f in files if f.endswith(suffix))
    return sha_json(rows) if rows else None


def _dump(node):
    """構文木 → 比べられる値。行番号と空の項目は入れない（Python の版による ast.dump の差を避ける）。"""
    if isinstance(node, ast.AST):
        return [type(node).__name__, {k: _dump(v) for k, v in ast.iter_fields(node) if v is not None and v != []}]
    return [_dump(x) for x in node] if isinstance(node, list) else repr(node)


def parts_sha(path, names):
    """最上位の関数・クラス・代入・import の構文木の sha256。1 つでも見つからなければ None。"""
    try:
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, SyntaxError):
        return None
    found = {}
    for n in tree.body:
        targets = [n.name] if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else [t.id for t in n.targets if isinstance(t, ast.Name)] \
            if isinstance(n, ast.Assign) else [a.asname or a.name for a in n.names] if isinstance(n, (ast.Import, ast.ImportFrom)) else []
        for name in set(targets) & set(names):
            found.setdefault(name, []).append(_dump(n))
    return sha_json(found) if set(found) == set(names) else None


def native_path():
    """train_container.sh が載せる学習用ネイティブ。"""
    m = re.search(r'^FIXED_SO=(\S+)', LAUNCHER.read_text(encoding='utf-8'), re.M)
    return Path(m[1].replace('$REPO', str(REPO))) if m else None


def engine_sha():
    so = native_path()
    return dict(native=so and sha_or_none(so), cards_cdb=sha_or_none(P.CDB), card_scripts=tree_sha(CARD_SCRIPTS), vocab=sha_or_none(VOCAB))


def observation_sha():
    """観測を作るコード。.so はネイティブとして engine_sha で見る。"""
    return {k: tree_sha(p, '.py') if p.is_dir() else sha_or_none(p) for k, p in OBSERVATION.items()}


def versions(elf_train, decks_dir, decks, repo=REPO):
    """検査の結果が依存する、手本以外のもの。ホストとコンテナで同じ値になる。例外ファイルは load_policy の files を使う。"""
    return dict(code={p.name: P.file_sha(p) for p in sorted(HERE.glob('*.py'))}, engine=engine_sha(), observation=observation_sha(),
                decks={d: sha_or_none(Path(decks_dir) / f'{d}.ydk') for d in sorted(set(decks))},
                elf_train=dict(path=lexical(elf_train, repo), replay=parts_sha(elf_train, REPLAY_PARTS),
                               load=parts_sha(elf_train, LOAD_PARTS), eval=parts_sha(elf_train, EVAL_PARTS)))


def rel(path, repo=REPO):
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path(repo).resolve()))
    except ValueError:
        return str(resolved)


def lexical(path, repo=REPO):
    """リポジトリからの相対パス。rel と違ってリンクをたどらないので、後でリンクが付け替わっても、今の指す先を読み直せる。"""
    return str(path).removeprefix(f'{repo}/')


# ------------------------------------------------------------------ 手本と評価セットの場所（verify.py が読むときも、照合のときも、ここで求める）
INDEXES = ('*-index.json', 'index.json', 'opening-cases.json')  # 手本フォルダの直下から自動で見つける索引


def config_base(cfg, run_dir, repo):
    """config から分かる基本の手本フォルダ。なければ None。"""
    if cfg.get('elf_base_demos'):
        return repo / cfg['elf_base_demos']
    if cfg.get('demo_root'):
        return run_dir.parent / cfg['demo_root'] / 'demos'
    deck = config_view(cfg)['deck']
    return repo / ELF_DEMOS if deck == 'ElfnotesKewlTune' and not isinstance(cfg.get('demos'), str) else None


def demo_sources(cfg, run_dir, repo=REPO, entry_base=None):
    """学習に使う手本フォルダ [(パス, 区分, repeat, 除くシード)]。entry_base は、学習入口が config と違う場所を読むときのそのパス。"""
    run_dir, repo, out = Path(run_dir), Path(repo), []
    if base := repo / entry_base if entry_base else config_base(cfg, run_dir, repo):
        out.append((base, cfg.get('train_split', 'train'), 1, ()))
    for k in ('elf_extra_demos', 'extra_demos'):
        out += [(repo / x['path'], 'train', int(x.get('repeat', 1)), ()) for x in cfg.get(k, [])]
    if isinstance(cfg.get('demos'), str):  # クラウン
        out.append((repo / cfg['demos'], 'train', 1, ()))
    users = cfg.get('user_demos', [])
    out += [(repo / x['dir'], 'train', int(x['repeat']), tuple(sorted(int(v) for v in x.get('holdout', []))))
            for x in (users if isinstance(users, list) else [users])]
    return out


def eval_sources(cfg, policy, repo=REPO):
    """例外ファイルと config が指す評価セット [(パス, 区分か項目, 手本フォルダか, 役割, 登録済みか)]。自動で見つける索引は indexes。"""
    repo = Path(repo)
    out = [(repo / x['path'], x.get('split', x.get('key')), 'split' in x, x['role'], True) for x in policy.eval_sets if 'path' in x]
    for k in ('elf_hand_opening_validation', 'elf_ht_opening_validation'):
        out += [(repo / d, 'validation', True, 'heldout', False) for d in cfg.get(k, [])]
    if policy.deck == 'ElfnotesKewlTune':
        out.append((repo / (cfg.get('elf_opening_additions') or ELF_ADDITIONS), 'validation', False, 'heldout', False))
    return out


def opening_deck_files(cfg, repo=REPO):
    """展開テストで相手に持たせるデッキのファイル（elf_opening_opponent_decks）。"""
    root = Path(repo) / cfg.get('elf_opening_opponent_deck_dir', OPENING_DECKS)
    return [root / f'{d}.ydk' for d in cfg.get('elf_opening_opponent_decks') or []]


def indexes(root):
    return sorted({p.name for pattern in INDEXES for p in Path(root).glob(pattern)})


def sources(cfg, run_dir, policy, repo=REPO, entry_base=None):
    """手本と評価セットの場所。書かれたパスと、リンクをたどった先の組で残す。"""
    pair = lambda p: [lexical(p, repo), rel(p, repo)]
    demos = demo_sources(cfg, run_dir, repo, entry_base)
    out = dict(entry_base=entry_base, demos=[[*pair(p), split, repeat, list(skip)] for p, split, repeat, skip in demos],
               evals=[[*pair(p), sel] for p, sel, *_ in eval_sources(cfg, policy, repo)], opening_decks=[pair(p) for p in opening_deck_files(cfg, repo)],
               indexes={rel(p, repo): [[n, rel(p / n, repo)] for n in indexes(p)] for p, *_ in demos})
    return json.loads(json.dumps(out))


# ------------------------------------------------------------------ 照合
def some(names, n=3):
    names = list(names)
    return '、'.join(map(str, names[:n])) + (f' ほか {len(names) - n} 件' if len(names) > n else '')


def changed(old, new):
    old, new = old if isinstance(old, dict) else {}, new if isinstance(new, dict) else {}
    return [k for k in sorted(set(old) | set(new)) if old.get(k, ...) != new.get(k, ...)]


def read_cert(path):
    """→ (検査証, 理由)。読めないか、書かれた後に中身が変わっていれば、検査証は None。"""
    try:
        cert = P.read_json(path)
    except P.PolicyError as exc:
        return None, str(exc)
    if not isinstance(cert, dict) or cert.get('schema') != SCHEMA:
        return None, f'{path}: 古い形式、または検査証ではない'
    return (cert, None) if cert.get('seal') == seal(cert) else (None, f'{path}: 検査証の中身が書き換えられている')


def problems(run_dir, cfg, script=None, *, decks_dir, repo=REPO, policy_dir=P.POLICY_DIR, today=None):
    """学習を始めてはいけない理由の一覧。空なら検査証は今も有効。→ (理由, 検査証)"""
    path = Path(run_dir) / 'verify.json'
    if not path.exists():
        return ['検査証 verify.json がない'], None
    cert, why = read_cert(path)
    if why:
        return [why], None
    out = []
    if cert.get('mode') != 'run' or cert.get('report_only') is not False:
        out.append('--report-only の結果、または手本フォルダだけの検査結果で、学習開始の検査証ではない')
    status = {k: s.get('status') for k, s in cert.get('checks', {}).items()}
    if cert.get('result') != 'pass' or cert.get('exit_code') != 0:
        out.append(f"検査に合格していない（{cert.get('result')}。項目ごと: {status}）")
    elif cert.get('complete') is not True or cert.get('items') != ITEMS or set(status) != {'columns', *map(str, ITEMS)} or set(status.values()) != {'pass'}:
        out.append(f"一部の項目しか検査していない（{status}）。--only を付けずに検査する")
    if out:
        return out, cert

    view = json.loads(json.dumps(config_view(cfg)))
    if d := changed(cert['config'], view):
        out.append(f'config の、手本・評価に関わる項目が検査後に変わった: {some(d)}')
    policy = None
    try:
        policy = P.load_policy(view['deck'], policy_dir, today=today)
        if d := changed(cert['versions']['policy'], policy.files):
            out.append(f'例外ファイルが検査後に変わった: {some(d)}')
    except P.PolicyError as exc:  # 期限切れもここ
        out.append(f'例外ファイルの誤り: {some(exc.problems)}')
    if policy:
        was = cert['sources']
        now = sources(cfg, Path(run_dir).resolve(), policy, repo, was['entry_base'])
        for k, name in (('demos', '手本'), ('evals', '評価セット'), ('opening_decks', '展開テストの相手デッキ')):
            if was[k] != now[k]:
                diff = [x for x in now[k] if x not in was[k]] or [x for x in was[k] if x not in now[k]] or now[k]
                out.append(f"{name}の場所が検査後に変わった（リンクの付け替えを含む）: {some(' → '.join(dict.fromkeys(x[:2])) for x in diff)}")
        if d := changed(was['indexes'], now['indexes']):
            diff = {x[0] for k in d for x in (set(map(tuple, was['indexes'].get(k) or [])) ^ set(map(tuple, now['indexes'].get(k) or [])))}
            out.append(f'手本フォルダにある索引が検査後に増えた、減った、またはリンク先が変わった: {some(sorted(diff) or d)}')
    old = cert['versions']
    now = versions(Path(repo) / old['elf_train']['path'], decks_dir, [*old['decks'], *opponent_decks(cfg)], repo)
    for k, name in (('code', '検査のコード scripts/verify'), ('engine', 'エンジン'), ('observation', '観測を作るコード'), ('decks', f'エンジンのデッキファイル（{decks_dir}）'),
                    ('elf_train', '学習本体の再生・手本読み込みの部分')):
        if (d := changed(old[k], now[k])) or None in now[k].values():
            out.append(f"{name}が検査後に変わった、または読めない: {some(d or [x for x, v in now[k].items() if v is None])}")

    for ds in cert['demo_sets']:
        root = Path(repo) / ds['path']
        bad = [] if sha_or_none(root / ds['index']) == ds['index_sha256'] else [ds['index']]
        for case, want in ds['files'].items():
            d = root / ds['folder'] / case
            if [sha_or_none(d / 'observations.npz'), sha_or_none(d / 'record.json')] != want:
                bad.append(case)
        if bad:
            out.append(f"手本が検査後に変わった（{ds['path']}）: {some(bad)}")
    for k, name in (('eval', '評価セット'), ('entry', '学習入口のコード'), ('report', '反実仮想の検証報告')):
        if bad := [f for f, sha in cert['inputs'][k].items() if sha_or_none(Path(repo) / f) != sha]:
            out.append(f'{name}が検査後に変わった: {some(bad)}')
    if script and rel(script, repo) != cert['entry']:
        out.append(f"検査した学習入口は {cert['entry']}、起動するのは {rel(script, repo)}")
    return out, cert


def is_training(cfg):
    """学習する設定か。学習量がどちらも 0 なら評価だけ。"""
    zero = lambda part, k: isinstance(part, dict) and type(part.get(k)) in (int, float) and part[k] == 0
    return isinstance(cfg, dict) and 'imitation' in cfg and 'rl' in cfg and not (zero(cfg['rl'], 'max_decisions') and zero(cfg['imitation'], 'max_steps'))


def say(msg):
    print(f'学習前ゲート: {msg}', file=sys.stderr, flush=True)


def judge(run_dir, cfg, script=None, **kw):
    """1 つの学習設定を照合し、結果を標準エラーに出す。→ 通してよいか。想定外の誤りも拒否にする。"""
    try:
        bad, cert = problems(run_dir, cfg, script, **kw)
    except Exception as exc:
        bad, cert = [f'検査証を照合できない: {exc!r}'], None
    if not bad:
        used = [f"{x['id']}（{x['demos']} 本、理由: {x['reason']}、期限: {x['expires'] or 'なし'}）" for x in cert['exceptions'] if x['demos']]
        say(f"{run_dir} の検査証（{cert['created_at']}）は有効。使った例外 {len(used)} 件" + (f": {'、'.join(used)}" if used else ''))
        return True
    say(f'学習の開始を拒否（終了コード {REFUSED}）: {run_dir}')
    for x in bad:
        print(f'  - {x}', file=sys.stderr)
    print(f'  直し方: 手本か設定を直してから検査し直す（待っても通らない）。\n'
          f'    WORK=<書き込み先> ENGINE_DECKS=<学習と同じ> NAME=verify CPUS=4 scripts/docker/train_container.sh \\\n'
          f"      {HERE / 'verify.py'} run {run_dir} --entry {script or '<学習入口>'}\n"
          f'  学習済みの run を GPU で読むだけの測定なら、policy/common.json の gpu_tools に登録する。詳しくは {HERE / "README.md"}', file=sys.stderr, flush=True)
    return False


def require(run_dir, **kw):
    """学習入口（コンテナの中）から T.main() の直前に呼ぶ。有効な検査証がなければ終了コード 78 で終わる。"""
    if os.environ.get('ELF_EVAL_WORKER') is not None:  # elf_train.main() はこの変数があれば評価だけをする
        return
    run_dir = Path(run_dir).resolve()
    try:
        cfg = P.read_json(run_dir / 'config.json')
    except P.PolicyError as exc:
        say(f'学習の開始を拒否（終了コード {REFUSED}）: {exc}')
        sys.exit(REFUSED)
    script = getattr(sys.modules.get('__main__'), '__file__', None)
    if is_training(cfg) and not judge(run_dir, cfg, script, **{'decks_dir': MOUNTED_DECKS, **kw}):
        sys.exit(REFUSED)


# ------------------------------------------------------------------ 起動スクリプトから
def host_path(arg, work):
    """コンテナの中のパス → ホストのパス（作業フォルダは WORK、/tmp は WORK/tmp）。"""
    for inside, outside in ((str(REPO), REPO), (COMPAT, REPO), ('/tmp', work / 'tmp')):
        if arg == inside or arg.startswith(inside + '/'):
            return Path(str(outside) + arg[len(inside):])
    return work / arg


def find_runs(args, work):
    """引数（`--x=<フォルダ>` も）のうち、config.json のあるフォルダ。"""
    out = []
    for a in args:
        for x in (a, a.partition('=')[2] if a.startswith('-') else ''):
            try:
                d = host_path(x, work).resolve() if x else None
                if d and d not in out and (d / 'config.json').is_file():
                    out.append(d)
            except (OSError, ValueError):  # 長すぎる引数など、パスではないもの
                pass
    return out


def main(argv):
    cut = argv.index('--') if '--' in argv else len(argv)
    opts, args = argv[:cut], argv[cut + 1:]
    if len(opts) != 4 or (opts[0], opts[2]) != ('--work', '--gpu') or cut == len(argv):
        print('usage: gate.py --work <WORK> --gpu <0|1> -- <script.py> <引数...>', file=sys.stderr)
        return USAGE
    work, gpu = Path(opts[1]).resolve(), opts[3] == '1'  # train_container.sh も "1" だけを GPU とみなす
    runs = []
    for d in find_runs(args, work):
        try:
            cfg = P.read_json(d / 'config.json')
        except P.PolicyError as exc:
            if gpu:
                say(f'学習の開始を拒否（終了コード {REFUSED}）: {exc}')
                return REFUSED
            continue
        if is_training(cfg):
            runs.append((d, cfg))
    if not runs:
        return OK
    if not gpu:
        say(f'GPU=0 なので止めない（学習する設定 {some(d for d, _ in runs)}。検査証は照合していない）')
        return OK
    script = host_path(args[0], work).resolve()
    try:
        tools = {t['path'] for t in P.load_common()['gpu_tools']}
    except P.PolicyError:  # 例外ファイルが壊れていれば、下の照合が理由を出して拒否する
        tools = set()
    if rel(script) in tools:
        say(f'{rel(script)} は登録済みの測定スクリプト（gpu_tools）なので通す')
        return OK
    decks = Path(os.environ.get('ENGINE_DECKS') or ENGINE_DECKS).resolve()
    return OK if all([judge(d, cfg, script, decks_dir=decks) for d, cfg in runs]) else REFUSED


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
