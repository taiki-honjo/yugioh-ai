"""学習前ゲート（scripts/verify/gate.py と train_container.sh への接続）のテスト。設計書 docs/guard-and-verify-design-2026-12-25.md の 2.6・3.3。

  python3 -B -m unittest tests.test_verify_gate
実際の docker・GPU・予約には触らない。リポジトリの必要な部分だけを一時フォルダに写し、偽の docker・meminfo（tests/test_resource_guard.py）で
本物の train_container.sh を動かす。検査証は本物の verify.py で作る（項目 4 の再生だけ、合格を返す偽物にする）。
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tests import test_resource_guard as RG  # noqa: E402
from tests import test_verify as TV  # noqa: E402

LAUNCHER = 'scripts/docker/train_container.sh'
OLD = REPO / 'scripts/verify/v_gate0/train_container.sh'  # ゲートを接続する前の控え
G, P = TV.G, TV.P
SO = 'experiments/announce-race-native-20261211/train/native/ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so'
SCRIPT = 'experiments/card-expansion-20261119/runtime-overlay/card-scripts'
VOCAB = 'experiments/card-expansion-20261119/vocab/code_list-all.txt'
DECKS, MOUNTED = 'assets/deck/engine-decks-20261215', 'experiments/meta-opponents-20261107/run-20261107-224631/decks'
W = 'experiments/x'  # WORK
# 新しい学習入口の形（train_map40b/train.py と同じ二重化）
TRAIN_PY = '''import importlib.util
from pathlib import Path
import elf_train as T
import helper
T.opening_test = lambda policy: None
if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('ygo_verify_gate', Path(__file__).resolve().parents[2] / 'scripts/verify/gate.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    gate.require(T.RUN)
    T.main()
'''
DRIVER = '''import datetime, importlib.util, sys
spec = importlib.util.spec_from_file_location('ygo_verify_main', sys.argv[1] + '/scripts/verify/verify.py')
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
V.R.run_workers = lambda tasks, *a: {t['i']: dict(ok=True, step=None, error=None, ends=[]) for t in tasks}
sys.exit(V.main(sys.argv[3:], today=datetime.date.fromisoformat(sys.argv[2])))
'''


@unittest.skipUnless(TV.READY, '実験の手本・cards.cdb・語彙がない')
class GateCase(RG.GuardCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name).resolve() / 'base'
        cls.build(cls.base)

    @classmethod
    def build(cls, r):
        def put(path, text):
            (r / path).parent.mkdir(parents=True, exist_ok=True)
            (r / path).write_text(text)
        for f in ('scripts/docker/resource_guard.py', *(str(p.relative_to(REPO)) for p in (REPO / 'scripts/verify').glob('*.py'))):
            put(f, (REPO / f).read_text())
        text = (REPO / LAUNCHER).read_text()
        assert text.count(f'\nREPO={REPO}\n') == 1
        put(LAUNCHER, text.replace(f'\nREPO={REPO}\n', '\nREPO=@REPO@\n'))
        put('driver.py', DRIVER)
        shutil.copytree(P.POLICY_DIR, r / 'scripts/verify/policy')
        put('scripts/verify/policy/Map40B.json', json.dumps(TV.policy(eval_sets=[dict(path=f'{W}/demos', split='validation', role='heldout')])))
        put(SO, 'native')
        for f in ('c1.lua', 'c2.lua', 'sub/c3.lua'):
            put(f'{SCRIPT}/{f}', f)
        put(VOCAB, TV.V.VOCAB.read_text())
        cdb = r / P.CDB.relative_to(REPO)
        cdb.parent.mkdir(parents=True, exist_ok=True)
        cdb.symlink_to(P.CDB)
        for d in (DECKS, MOUNTED):
            for k in ('Map40B', 'LightDarkDarkMagician', 'ClownTroupe'):
                put(f'{d}/{k}.ydk', f'#main\n1\n# {k}\n')
        for k, p in G.OBSERVATION.items():
            p = p.relative_to(REPO)
            for f in ([p / 'a.py', p / 'rl/env.py'] if (REPO / p).is_dir() else [p]):
                put(f, f'# {k}\n')
        val = json.loads((TV.DEMOS / 'validation-index.json').read_text())[0]['case_id']
        for split, cases in (('train', TV.TRAIN[:2]), ('validation', [val])):
            for c in cases:
                shutil.copytree(TV.DEMOS / split / c, r / W / 'demos' / split / c)
            put(f'{W}/demos/{split}-index.json', json.dumps([dict(case_id=c, ok=True) for c in cases]))
        put(f'{W}/elf_train.py', TV.ELF_TRAIN.replace("Z = sys.modules['ygo_verify_npz']", "Z = sys.modules.get('ygo_verify_npz')")
            .replace('REPO = RUN.parent\n', 'REPO = RUN.parents[2]\n') + '\ndef unrelated(): return 1\n')
        put(f'{W}/train.py', TRAIN_PY)
        put(f'{W}/helper.py', 'X = 1\n')

    def setUp(self):
        super().setUp()
        self.r = self.d.resolve() / 'repo'
        shutil.copytree(self.base, self.r, symlinks=True)
        p = self.r / LAUNCHER
        p.write_text(p.read_text().replace('@REPO@', str(self.r)))
        self.w, self.run_dir = self.r / W, self.r / W / 'run'
        self.cert = self.run_dir / 'verify.json'
        self.run_dir.mkdir()
        self.config()

    def config(self, **kw):
        cfg = dict(seed=20261217, start=dict(deck='Map40B', params='a.pkl'), elf_base_demos=f'{W}/demos', ppo=dict(learning_rate=1e-5),
                   rl=dict(eval_pairs=8, max_decisions=100), imitation=dict(max_steps=10), opponents=dict(lddm=dict(deck='LightDarkDarkMagician', base='a')))
        (self.run_dir / 'config.json').write_text(json.dumps(dict(cfg, **kw)))
        return cfg

    def verify(self, *argv, want=0, today='2026-12-25'):
        r = self.run_([sys.executable, '-B', self.r / 'driver.py', self.r, today, 'run', self.run_dir, '--entry', self.w / 'train.py', *argv])
        self.assertEqual(r.returncode, want, r.stdout + r.stderr)

    def launch(self, *args, gpu='1', **env):
        """本物の train_container.sh。→ (結果, docker run が呼ばれたか)"""
        self.clean()
        r = self.run_(['bash', self.r / LAUNCHER, *(args or ('train.py', 'run'))], **dict(dict(WORK=str(self.w), GPU=gpu, NAME='t', MEM='2G'), **env))
        return r, (self.d / 'run.json').exists()

    def clean(self):
        (self.d / 'run.json').unlink(missing_ok=True)
        for x in ('log', 'state'):
            shutil.rmtree(self.d / x, ignore_errors=True)
        shutil.rmtree(self.w / 'tmp', ignore_errors=True)

    def allowed(self, *a, **k):
        r, started = self.launch(*a, **k)
        self.assertEqual((r.returncode, started), (0, True), r.stderr)
        return r

    def refused(self, word='', *a, **k):
        r, started = self.launch(*a, **k)
        self.assertEqual((r.returncode, started, r.stdout), (78, False, ''), r.stderr)
        self.assertFalse((self.d / 'log').exists() or (self.d / 'state').exists(), 'リソースガードが呼ばれた')
        self.assertFalse((self.w / 'tmp').exists())
        for x in (word, '拒否', '78'):
            self.assertIn(x, r.stderr)
        return r


class TestLauncher(GateCase):
    def test_valid_certificate(self):
        self.verify()
        r = self.allowed()
        self.assertIn('有効', r.stderr)
        self.assertEqual(r.stdout, 'container-id\n')
        dry, _ = self.launch(DRYRUN='1')
        self.assertEqual(json.loads((self.d / 'run.json').read_text()) if (self.d / 'run.json').exists() else None, None)
        self.allowed()
        self.assertEqual(['docker', *json.loads((self.d / 'run.json').read_text())], dry.stdout.splitlines(), 'docker の引数が増えた')
        self.allowed(DETACH='1')

    def test_no_or_bad_certificate(self):
        self.assertIn('verify.py', self.refused('verify.json がない').stderr)  # 直し方
        self.verify('--only', '1,2,3')
        self.refused('一部の項目しか検査していない')
        self.verify('--report-only', '--out', self.run_dir / 'report.json')
        shutil.copy(self.run_dir / 'report.json', self.cert)
        self.refused('--report-only の結果')
        rec = self.w / 'demos/train' / TV.TRAIN[0] / 'record.json'
        good = rec.read_text()
        rec.write_text(json.dumps(dict(json.loads(good), fixture=None)))  # 再生できない手本
        self.verify(want=3)
        self.refused('検査に合格していない')
        rec.write_text(json.dumps(dict(json.loads(good), hand=[TV.POT] * 5)))
        self.verify(want=1)
        self.refused('検査に合格していない')
        rec.write_text(good)
        for text in ('', '{', '[]', '{"schema": 1, "complete": true, "result": "pass"}'):
            self.cert.write_text(text)
            self.refused()

    def test_handmade_certificate(self):
        """合格に書き換えた検査証。seal を直しても complete などの食い違いで止まる。"""
        self.verify('--only', '1,2,3')
        c = json.loads(self.cert.read_text())
        self.cert.write_text(json.dumps(dict(c, complete=True, items=[1, 2, 3, 4])))
        self.refused('書き換えられている')
        for kw in (dict(complete=True), dict(complete=True, items=[1, 2, 3, 4]), dict(report_only=True), dict(mode='demos'), dict(complete=1, items=[1, 2, 3, 4]),
                   dict(checks={}), dict(demo_sets=None)):
            x = {k: v for k, v in dict(c, **kw).items() if k != 'seal'}
            self.cert.write_text(json.dumps(dict(x, seal=G.seal(x))))
            with self.subTest(kw):
                self.refused()

    def byte(self, path):
        """1 バイトだけ変える。"""
        b = bytearray(path.read_bytes())
        b[len(b) // 2] ^= 1
        path.write_bytes(b)

    def test_changed_after_the_check(self):
        demo = f'{W}/demos/train/{TV.TRAIN[0]}'
        val = next((self.w / 'demos/validation').iterdir()).name
        policy, index = 'scripts/verify/policy/Map40B.json', f'{W}/demos/train-index.json'

        def add(path, extra):
            return lambda: (self.r / path).write_text((self.r / path).read_text() + extra)

        def add_demo():
            shutil.copytree(self.r / demo, self.w / 'demos/train/new')
            rows = json.loads((self.r / index).read_text())
            (self.r / index).write_text(json.dumps([*rows, dict(case_id='new', ok=True)]))
        changes = [(p, lambda p=p: self.byte(self.r / p), word) for p, word in (
            (f'{demo}/observations.npz', '手本が検査後に変わった'), (f'{demo}/record.json', '手本が検査後に変わった'),
            (f'{W}/demos/validation/{val}/observations.npz', '評価セットが検査後に変わった'), (f'{W}/demos/validation-index.json', '評価セットが検査後に変わった'),
            (f'{SCRIPT}/sub/c3.lua', 'エンジン'), (SO, 'エンジン'), (VOCAB, 'エンジン'), (f'{DECKS}/Map40B.ydk', 'デッキ'),
            (f'{DECKS}/LightDarkDarkMagician.ydk', 'LightDarkDarkMagician'))]  # 対戦相手のデッキ（Sol 指摘 1）
        changes += [('手本を 1 本追加', add_demo, '手本が検査後に変わった'), ('手本を削除', lambda: shutil.rmtree(self.r / demo), '手本が検査後に変わった'),
                    ('カードスクリプトを追加', lambda: (self.r / SCRIPT / 'c9.lua').write_text('x'), 'card_scripts'),
                    ('cards.cdb', lambda: ((self.r / P.CDB.relative_to(REPO)).unlink(), (self.r / P.CDB.relative_to(REPO)).write_text('x')), 'cards_cdb'),
                    ('デッキの例外ファイル', add(policy, '\n'), 'Map40B.json'), ('共通の例外ファイル', add('scripts/verify/policy/common.json', '\n'), 'common.json'),
                    ('壊れた例外ファイル', add(policy, '}'), '例外ファイルの誤り'), ('検査のコード', add('scripts/verify/verify.py', '#\n'), 'verify.py'),
                    ('学習入口', add(f'{W}/train.py', '#\n'), '学習入口のコード'), ('学習入口が読むコード', add(f'{W}/helper.py', '#\n'), 'helper.py'),
                    ('再生関数', lambda: (self.w / 'elf_train.py').write_text((self.w / 'elf_train.py').read_text().replace('def passive(s): return 0', 'def passive(s): return 1')), 'replay')]
        for k, v in dict(seed=1, elf_extra_demos=[dict(path=f'{W}/demos', repeat=2)], train_split='validation', new_key=1, rl=dict(eval_pairs=16, max_decisions=100),
                         opponents=dict(lddm=dict(deck='ClownTroupe', base='a')), start=dict(deck='Map40', params='a.pkl')).items():
            changes.append((f'config の {k}', lambda k=k, v=v: self.config(**{k: v}), 'config' if k != 'start' else 'deck'))
        self.verify()
        keep = self.d / 'keep'
        shutil.copytree(self.r, keep, symlinks=True)
        for name, change, word in changes:
            with self.subTest(name):
                change()
                self.refused(word)
            shutil.rmtree(self.r)
            shutil.copytree(keep, self.r, symlinks=True)
        self.allowed()

    def test_opponent_deck_added_or_removed(self):
        self.verify()
        (self.r / DECKS / 'LightDarkDarkMagician.ydk').unlink()
        self.refused('LightDarkDarkMagician')
        (self.r / DECKS / 'LightDarkDarkMagician.ydk').write_text('#main\n1\n# LightDarkDarkMagician\n')
        self.allowed()
        self.config(opponents=dict(lddm=dict(deck='LightDarkDarkMagician'), clown=dict(deck='ClownTroupe')))
        self.refused('opponents')

    def test_observation_code_changed(self):
        """Sol 指摘 5: features() や EnvPreprocess の実装が検査後に変わった。"""
        self.verify()
        area = 'experiments/artmage-autonomous-university-gpu-20261112/runtime/agent'
        for path, word in (('experiments/card-expansion-20261119/code/compat/opponent_article_bc_common.py', 'features'), (f'{area}/ygoai/rl/env.py', 'ygoai'),
                           (f'{area}/ygoenv/ygoenv/a.py', 'ygoenv'), ('experiments/artmage-ai-20261128/code/artmage_pins.py', 'pins')):
            with self.subTest(path):
                p = self.r / path
                good = p.read_text()
                p.write_text(good + 'x = 1\n')
                self.assertIn(f'観測を作るコードが検査後に変わった、または読めない: {word}', self.refused().stderr)
                p.write_text(good)
        with self.subTest('elf_train が features を読む場所'):
            elf = self.w / 'elf_train.py'
            elf.write_text(elf.read_text().replace('def features(info): return info', 'from other import features'))
            self.refused('replay')

    def test_auto_index_symlink_retarget_and_eval_code_change(self):
        """Sol 再確認 #1・#3: 自動発見した索引リンクの付け替えと、elf_train.opening_cases() 変更をゲートで拒否。"""
        a = self.w / 'cases_a.json'
        b = self.w / 'cases_b.json'
        a.write_text(json.dumps([dict(case_id='c1', hand=[10045474] * 5)]))
        b.write_text(json.dumps([dict(case_id='c2', hand=[10045474] * 5)]))
        link = self.w / 'demos/opening-cases.json'
        link.symlink_to(a)
        self.verify()
        self.allowed()
        # リンク先を付け替える
        link.unlink()
        link.symlink_to(b)
        self.refused('索引')
        # 元に戻せば通る
        link.unlink()
        link.symlink_to(a)
        self.allowed()
        # リポジトリ外の別ファイルへ付け替えても拒否（Sol 最終確認 #1）
        ext_a = self.d / 'ext_a.json'
        ext_b = self.d / 'ext_b.json'
        ext_a.write_text(json.dumps([dict(case_id='e1', hand=[10045474] * 5)]))
        ext_b.write_text(json.dumps([dict(case_id='e2', hand=[10045474] * 5)]))
        link.unlink()
        link.symlink_to(ext_a)
        self.verify()
        self.allowed()
        link.unlink()
        link.symlink_to(ext_b)
        self.refused('索引')
        link.unlink()
        link.symlink_to(ext_a)
        self.allowed()
        # opening_cases() を変更する
        elf = self.w / 'elf_train.py'
        good = elf.read_text()
        elf.write_text(good.replace('def opening_cases(split, additions):', 'def opening_cases(split, additions):\n    _extra = 1'))
        self.refused('eval')
        elf.write_text(good)
        self.allowed()

    def link(self, path, target):
        path.unlink(missing_ok=True)
        path.symlink_to(target)

    def test_relinked_demos(self):
        """Sol 指摘 1: config のパスがリンクで、検査後に別のフォルダへ付け替わった。元のフォルダは変わっていない。"""
        shutil.copytree(self.w / 'demos', self.w / 'demos-b')
        self.link(self.w / 'now', self.w / 'demos')
        self.config(elf_base_demos=f'{W}/now')
        self.verify()
        self.allowed()
        self.link(self.w / 'now', self.w / 'demos-b')
        self.assertIn('手本の場所が検査後に変わった', self.refused('demos-b').stderr)  # 中身が同じでも止める
        self.link(self.w / 'now', self.w / 'demos')
        self.allowed()
        (self.w / 'now').unlink()
        self.refused('手本の場所')

    def test_relinked_extra_demos(self):
        """elf_extra_demos のリンク。付け替えた先の中身も違う。"""
        for name, case in (('extra-a', TV.TRAIN[0]), ('extra-b', TV.TRAIN[1])):
            shutil.copytree(self.w / 'demos/train' / case, self.w / name / 'train' / case)
            (self.w / name / 'train-index.json').write_text(json.dumps([dict(case_id=case, ok=True)]))
        self.link(self.w / 'extra', 'extra-a')
        self.config(elf_extra_demos=[dict(path=f'{W}/extra', repeat=2)])
        self.verify()
        self.allowed()
        self.link(self.w / 'extra', 'extra-b')
        self.refused('extra-b')

    def test_relinked_eval_sets(self):
        """例外ファイルに書いた評価セットのリンクと、手本フォルダの中のリンク。"""
        path = self.r / 'scripts/verify/policy/Map40B.json'
        shutil.copytree(self.w / 'demos', self.w / 'eval-b')
        self.link(self.w / 'eval', self.w / 'demos')
        path.write_text(json.dumps(TV.policy(eval_sets=[dict(path=f'{W}/eval', split='validation', role='heldout')])))
        self.verify()
        self.allowed()
        self.link(self.w / 'eval', self.w / 'eval-b')
        self.refused('評価セットの場所が検査後に変わった')
        self.link(self.w / 'eval', self.w / 'demos')
        self.allowed()
        val = self.w / 'demos/validation'
        val.rename(self.w / 'val-a')
        shutil.copytree(self.w / 'val-a', self.w / 'val-b')
        self.byte(next((self.w / 'val-b').iterdir()) / 'observations.npz')
        self.link(val, self.w / 'val-a')
        self.verify()
        self.allowed()
        self.link(val, self.w / 'val-b')
        self.refused('評価セットが検査後に変わった')

    def test_index_added_or_removed(self):
        """Sol 指摘 1: 自動で見つける評価索引の一覧。"""
        self.verify()
        for name in ('holdout-index.json', 'opening-cases.json'):
            with self.subTest(name):
                (self.w / 'demos' / name).write_text('[]')
                self.assertIn(name, self.refused('索引が検査後に増えた').stderr)
                (self.w / 'demos' / name).unlink()
                self.allowed()
        shutil.copy(self.w / 'demos/validation-index.json', self.w / 'demos/holdout-index.json')
        shutil.copytree(self.w / 'demos/validation', self.w / 'demos/holdout')
        self.verify()
        self.allowed()
        (self.w / 'demos/holdout-index.json').unlink()
        self.refused('holdout-index.json')

    def test_other_engine_decks(self):
        self.verify()
        self.refused('デッキ', ENGINE_DECKS=str(self.w))
        other = self.r / 'assets/deck/same'
        shutil.copytree(self.r / DECKS, other)
        self.allowed(ENGINE_DECKS=str(other))

    def test_other_entry(self):
        self.verify()
        shutil.copy(self.w / 'train.py', self.w / 'train2.py')
        self.refused('起動するのは', 'train2.py', 'run')

    def test_unrelated_changes(self):
        self.verify()
        cfg = self.config()
        for name, kw in (('学習率', dict(ppo=dict(learning_rate=5e-6))), ('相手のモデル', dict(opponents=dict(lddm=dict(deck='LightDarkDarkMagician', base='b')))), ('開始モデル', dict(start=dict(deck='Map40B', params='b.pkl'))),
                         ('学習量', dict(rl=dict(cfg['rl'], max_decisions=5))), ('メモ', dict(note='x', note_2='y'))):
            with self.subTest(name):
                self.config(**kw)
                self.allowed()
        elf = self.w / 'elf_train.py'
        elf.write_text(elf.read_text().replace('def unrelated(): return 1', 'def unrelated(): return 2'))
        (self.r / 'scripts/verify/README.md').write_text('x')
        self.allowed()

    def test_not_training(self):
        """検査証がなくても通るもの。評価だけの config には何も表示しない。"""
        for args in (('x.py',), ('x.py', 'demos', '--out', 'y'), ('x.py', 'a' * 5000), ('-c', 'print(1)')):
            with self.subTest(args=args):
                self.assertNotIn('学習前ゲート', self.allowed(*args).stderr)
        self.config(rl=dict(eval_pairs=8, max_decisions=0), imitation=dict(max_steps=0))
        self.assertNotIn('学習前ゲート', self.allowed().stderr)
        (self.run_dir / 'config.json').write_text('{"seed": 1}')
        self.allowed()
        self.config()
        r = self.allowed(gpu='0')
        self.assertEqual(len([x for x in r.stderr.splitlines() if '学習前ゲート' in x]), 1)
        self.assertIn('GPU=0', r.stderr)

    def test_half_zero_config_is_training(self):
        for kw in (dict(rl=dict(eval_pairs=8, max_decisions=0)), dict(imitation=dict(max_steps=0)), dict(rl=dict(eval_pairs=8), imitation={}),
                   dict(rl=dict(max_decisions=False), imitation=dict(max_steps=False))):
            with self.subTest(kw):
                self.config(**kw)
                self.refused('verify.json がない')

    def test_run_folder_spellings(self):
        for arg in ('run', './run/', str(self.run_dir), f'--run={self.run_dir}', '--run=run'):
            with self.subTest(arg):
                self.refused('verify.json がない', 'train.py', '-v', arg)
        self.assertEqual(G.host_path(f'{G.COMPAT}/a/b', self.w), REPO / 'a/b')
        self.assertEqual(G.host_path('/tmp/a', self.w), self.w / 'tmp/a')

    def test_two_runs(self):
        """1 つでも有効な検査証がなければ止める。"""
        self.verify()
        shutil.copytree(self.run_dir, self.w / 'run2')
        (self.w / 'run2/verify.json').unlink()
        self.refused('run2', 'train.py', 'run', 'run2')

    def test_unreadable_config(self):
        (self.run_dir / 'config.json').write_text('{')
        self.refused('config.json')

    def test_registered_tool(self):
        path = self.r / 'scripts/verify/policy/common.json'
        common = json.loads(path.read_text())
        self.assertEqual(common['gpu_tools'], [], '登録はユーザーの承認が要る。このテストは一時フォルダの中だけで登録する')
        self.refused('gpu_tools', 'probe.py', 'run')
        path.write_text(json.dumps(dict(common, gpu_tools=[dict(path=f'{W}/probe.py', reason='読むだけ', approved_by='user', approved_on='2026-12-25')])))
        self.assertIn('gpu_tools', self.allowed('probe.py', 'run').stderr)
        self.refused('', 'train.py', 'run')

    def test_waiver_expires(self):
        d = self.w / 'demos/train' / TV.TRAIN[0]
        rec = json.loads((d / 'record.json').read_text())
        e = TV.Edit(d)
        e.add_option(e.end(), TV.IMPERM, TV.V.ACT_SET)
        e.save()
        self.assertTrue(rec)
        path = self.r / 'scripts/verify/policy/Map40B.json'
        policy = json.loads(path.read_text())

        def allow(first, last, day):
            w = TV.waiver(demo_set=f'{W}/demos', cases={TV.TRAIN[0]: P.file_sha(d / 'observations.npz')}, approved_on=first, expires=last)
            path.write_text(json.dumps(dict(policy, case_waivers=[w])))
            self.verify(today=day)
        allow('2026-12-01', '2026-12-10', '2026-12-05')
        self.refused('期限切れ')
        today = G.P.datetime.date.today()
        allow(str(today), str(today + G.P.datetime.timedelta(5)), str(today))
        r = self.allowed()
        self.assertIn('使った例外 1 件', r.stderr)
        self.assertIn('修正まで', r.stderr)

    def test_resource_guard_still_decides(self):
        """ゲートを通っても、リソースガードの拒否（75）はそのまま。"""
        self.verify()
        self.host(32000, 4000)
        r, started = self.launch()
        self.assertEqual((r.returncode, started), (75, False), r.stderr)

    def test_broken_gate_stops(self):
        """ゲート自体が動かないときは、通さない。"""
        (self.r / 'scripts/verify/policy_loader.py').unlink()
        r, started = self.launch()
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(started)

    def test_usage(self):
        for argv in ([], ['--work', 'x'], ['--work', 'x', '--gpu', '1'], ['--gpu', '1', '--work', 'x', '--', 'a']):
            self.assertEqual(self.run_([sys.executable, '-I', self.r / 'scripts/verify/gate.py', *argv]).returncode, 2)


class TestRequire(GateCase):
    """二重化。DRYRUN の出力から train.py を直接起動した場合など、起動スクリプトの照合を通らないとき。"""

    def start(self, **env):
        (self.run_dir / 'TRAINED').unlink(missing_ok=True)
        r = self.run_([sys.executable, '-B', self.w / 'train.py', self.run_dir], **env)
        return r.returncode, (self.run_dir / 'TRAINED').exists(), r.stderr

    def test_direct_start(self):
        r, started = self.launch(DRYRUN='1')
        self.assertEqual((r.returncode, started, r.stderr), (0, False, ''))
        self.assertEqual(r.stdout.splitlines()[-2:], ['train.py', 'run'])
        code, trained, err = self.start()
        self.assertEqual((code, trained), (78, False), err)
        self.assertIn('verify.json がない', err)
        self.verify()
        self.assertEqual(self.start()[:2], (0, True))
        self.byte = TestLauncher.byte.__get__(self)
        self.byte(self.w / 'demos/train' / TV.TRAIN[1] / 'observations.npz')
        self.assertEqual(self.start()[:2], (78, False))
        self.assertEqual(self.start(ELF_EVAL_WORKER='0')[:2], (0, True))  # 本物の T.main() は、この変数があれば評価だけをする

    def test_eval_only_and_unreadable(self):
        self.config(rl=dict(eval_pairs=8, max_decisions=0), imitation=dict(max_steps=0))
        self.assertEqual(self.start()[:2], (0, True))

    def test_gpu_or_not(self):
        """GPU の有無によらず止める（入口からは GPU=0 の指定が見えない）。"""
        self.assertEqual(self.start(GPU='0', JAX_PLATFORMS='cpu')[:2], (78, False))


class TestCompatibility(unittest.TestCase):
    """導入前の起動スクリプト（v_gate0）と同じ動きを保つ。"""

    def test_gate_and_pins(self):
        """ゲートの位置と、ほかのコードが正規表現で読む固定値の行。docker の引数が同じことは test_dryrun_is_byte_identical で確かめる。"""
        old, new = (p.read_text().splitlines() for p in (OLD, REPO / LAUNCHER))
        self.assertEqual(new.count('python3 -I "$REPO/scripts/verify/gate.py" --work "$N" --gpu "$GPU" -- "$@" </dev/null'), 1)
        for k in ('FIXED_SO=', 'ARTMAGE_NATIVE_SHA256=', 'ARTMAGE_CARDS_CDB_SHA256='):
            first = [next(x for x in lines if k in x) for lines in (old, new)]
            self.assertEqual(*first)
        text = (REPO / LAUNCHER).read_text()
        self.assertLess(text.index('exit 0\nfi\n'), text.index('gate.py'))
        self.assertLess(text.index('gate.py" --work'), text.index('"$GUARD" check'))

    def test_frozen_copy(self):
        r = subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=OLD.parent, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_dryrun_is_byte_identical(self):
        if f'\nREPO={REPO}\n' not in OLD.read_text():
            self.skipTest('控えはメイン作業ツリーの絶対パスでしか動かない（worktree での引数は tests/test_resource_guard.py の Worktree）')
        env = {k: v for k, v in os.environ.items() if k not in ('WORK', 'NAME', 'PREFIX', 'MEM', 'CPUS', 'GPU', 'DETACH', 'DRYRUN', 'PASS_ENV', 'ENGINE_DECKS')}
        run = 'experiments/yummy-map40b-20261223/train_map40b'
        for name, kw in (('既定', dict(WORK='experiments/x')), ('GPU', dict(WORK=run, GPU='1', CPUS='28', MEM='26G', NAME='a', PREFIX='b')),
                         ('学習する設定（検査証なし）', dict(WORK=run, GPU='1', args=('train.py', 'run-20261223'))),
                         ('DETACH・PASS_ENV・デッキ', dict(WORK=run, DETACH='1', PASS_ENV='A B', ENGINE_DECKS=run)), ('空の PASS_ENV', dict(WORK=run, PASS_ENV='')),
                         ('空白を含む引数', dict(WORK='experiments/x', args=('-c', 'print(1)\nprint(2)', ''))), ('引数なし', dict(WORK='experiments/x', args=())),
                         ('WORK なし', {}), ('リポジトリの外', dict(WORK='/usr'))):
            kw = dict(kw)
            args = kw.pop('args', ('x.py', 'y'))
            got = []
            for launcher in (OLD, REPO / LAUNCHER):
                r = subprocess.run(['bash', str(launcher), *args], env={**env, **kw, 'DRYRUN': '1'}, cwd=REPO, capture_output=True, stdin=subprocess.DEVNULL)
                got.append((r.returncode, r.stdout, r.stderr.replace(str(launcher).encode(), b'LAUNCHER')))
            with self.subTest(name):
                if name == 'WORK なし':  # bash の誤り表示に付く行番号も同じ
                    self.assertNotEqual(got[0][0], 0)
                self.assertEqual(*got)

    def test_replay_env_digests(self):
        """自動手本の再生の版。導入前後の起動スクリプトだけを差し替えて比べる。"""
        def load(path):
            spec = importlib.util.spec_from_file_location(f'compat_{path.stem}', path)
            m = importlib.util.module_from_spec(spec)
            cwd, saved = os.getcwd(), list(sys.path)
            try:
                sys.path.insert(0, str(path.parent))
                spec.loader.exec_module(m)
            finally:
                os.chdir(cwd)
                sys.path[:] = saved
            return m
        elf, sb = 'experiments/auto-demo-20261215/code/provenance.py', 'experiments/auto-demo-sb-20261216/code/ad_core.py'
        files = ['experiments/elfnotes-rl-20261114/code/elf_train.py', 'experiments/auto-demo-sb-20261216/code/sb_play.py']
        if not all((REPO / f).is_file() for f in (elf, sb, *files)):
            self.skipTest('自動手本のコードがない')
        got = []
        for launcher in (OLD, REPO / LAUNCHER):
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                for f, src in ((LAUNCHER, launcher), *((f, REPO / f) for f in files)):
                    (d / f).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, d / f)
                a, b = load(REPO / elf), load(REPO / sb)
                a.REPO = b.REPO = d
                got.append((a.replay_env(), b.replay_env([d / files[1]])))
        self.assertEqual(*got)
        pins = got[0][0]['pins']
        self.assertEqual([len(pins[k]) for k in ('ARTMAGE_NATIVE_SHA256', 'ARTMAGE_CARDS_CDB_SHA256')], [64, 64])
        self.assertTrue(pins['FIXED_SO'].endswith('.so'))
        self.assertEqual(G.native_path(), REPO / pins['FIXED_SO'].removeprefix('$REPO/'))

    def test_no_way_around(self):
        """検査を飛ばす環境変数を作らない。ENGINE_DECKS は学習側の値、ELF_EVAL_WORKER は評価だけのプロセスの印。"""
        text = (REPO / 'scripts/verify/gate.py').read_text()
        self.assertEqual(set(re.findall(r"environ\W+(?:get\W+)?(\w+)", text)), {'ENGINE_DECKS', 'ELF_EVAL_WORKER'})
        self.assertNotRegex(text + (REPO / LAUNCHER).read_text(), r'(?i)skip_?verify|no_?verify|force')

    def test_standard_library_only(self):
        for f in ('gate.py', 'policy_loader.py'):
            for n in ast.walk(ast.parse((REPO / 'scripts/verify' / f).read_text())):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) else []
                for x in names:
                    self.assertIn(x.split('.')[0], sys.stdlib_module_names)

    def test_map40b_entry_is_doubled(self):
        path = REPO / 'experiments/yummy-map40b-20261223/train_map40b/train.py'
        if not path.is_file():
            self.skipTest('Map40B の学習入口がない')
        tree = ast.parse(path.read_text())
        calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.assertEqual((calls.count('T.main'), calls.count('gate.require')), (1, 1))
        self.assertEqual(ast.unparse(tree.body[-1]), "if __name__ == '__main__':\n    require_verified()\n    T.main()")


if __name__ == '__main__':
    unittest.main()
