"""共通リソースガード（scripts/docker/resource_guard.py）のテスト。実際の docker・cgroup・記録先には触らない。

  python3 -m unittest tests.test_resource_guard -v
偽の docker コマンド・meminfo・cgroup を環境変数で差し込み、スクリプトを本物と同じく別プロセスで動かす。
"""
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
D = REPO / 'scripts/docker'
GUARD = D / 'resource_guard.py'
MIB = 1024 * 1024
FAKE_DOCKER = '''#!/usr/bin/env python3
import datetime
import json, os, sys, time
d = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(d + '/containers.json'))
# hook.py: テストごとの割り込み（d・rows・sys.argv を見て、状態を変えたり途中で終わったりする）
if os.path.exists(d + '/hook.py'):
    exec(open(d + '/hook.py').read())
if os.path.exists(d + '/broken'):
    sys.exit('Cannot connect to the Docker daemon')
if sys.argv[1] == 'ps' and 'status=created' in sys.argv:
    print(open(d + '/created').read() if os.path.exists(d + '/created') else '')
elif sys.argv[1] == 'ps':
    print(*[r['Id'] for r in rows], sep='\\n')
elif sys.argv[1] == 'inspect':
    print(json.dumps([r for r in rows if r['Id'] in sys.argv[2:]]))
else:
    json.dump(sys.argv[1:], open(d + '/run.json', 'w'))
    print('container-id')
'''
FAKE_SYSTEMD_RUN = '''#!/usr/bin/env python3
import datetime
import json, os, sys
d = os.path.dirname(os.path.abspath(__file__))
json.dump(sys.argv[1:], open(d + '/unit.json', 'w'))
sys.exit(int(open(d + '/unit_rc').read()) if os.path.exists(d + '/unit_rc') else 0)
'''


class GuardCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        for name, text in (('docker', FAKE_DOCKER), ('systemd-run', FAKE_SYSTEMD_RUN)):
            (self.d / name).write_text(text)
            (self.d / name).chmod(0o755)
        self.user = self.d / f'cg/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service'
        self.user.mkdir(parents=True)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('YGO_GUARD_')
                    and k not in ('NAME', 'PREFIX', 'MEM', 'CPUS', 'GPU', 'DETACH', 'DRYRUN', 'PASS_ENV', 'ENGINE_DECKS')}
        self.env.update(PATH=f'{self.d}:{os.environ["PATH"]}', YGO_GUARD_STATE_DIR=str(self.d / 'state'),
                        YGO_GUARD_LOG_DIR=str(self.d / 'log'), YGO_GUARD_MEMINFO=str(self.d / 'meminfo'),
                        YGO_GUARD_CGROUP_ROOT=str(self.d / 'cg'))
        self.host(32000, 26000)
        self.containers()

    def host(self, total, available):
        (self.d / 'meminfo').write_text(f'MemTotal: {total * 1024} kB\nMemAvailable: {available * 1024} kB\n')

    def cgroup(self, path, used, cache=0, limit='max', cpu='max 100000'):
        path.mkdir(parents=True, exist_ok=True)
        (path / 'memory.current').write_text(str((used + cache) * MIB))
        (path / 'memory.stat').write_text(f'anon {used * MIB}\ninactive_file {cache * MIB}\nactive_file 0\nslab_reclaimable 0\n')
        (path / 'memory.max').write_text(str(limit))
        (path / 'cpu.max').write_text(cpu)
        (path / 'cgroup.events').write_text('populated 1\n')

    def containers(self, *rows):
        out = []
        for i, r in enumerate(rows):
            cid = f'{i:064x}'
            self.cgroup(self.d / f'cg/system.slice/docker-{cid}.scope', r.get('used', 0), r.get('cache', 0))
            out.append(dict(Id=cid, Name='/' + r['name'], State=dict(Pid=0), Created=r.get('created', '2026-01-01T00:00:00.123456789Z'),
                            Config=dict(Image=r.get('image', 'rocm/jax:x'), Labels=r.get('labels'), Cmd=r.get('cmd')),
                            HostConfig=dict(Memory=r.get('mem', 0) * MIB, NanoCpus=int(r.get('cpus', 0) * 1e9),
                                            Devices=[dict(PathOnHost=r.get('dev', '/dev/kfd'))] if r.get('gpu') or r.get('dev') else None,
                                            DeviceRequests=r.get('requests'))))
        (self.d / 'containers.json').write_text(json.dumps(out))

    def hook(self, text):
        (self.d / 'hook.py').write_text(text)

    def args(self, name, mem, cpus=1, gpu=0, pid=None, kind='container', foreground=False):
        return [sys.executable, str(GUARD), 'check', '--name', name, '--mem', str(mem), '--cpus', str(cpus),
                '--gpu', str(gpu), '--pid', str(pid or os.getpid()), '--kind', kind, *(['--foreground'] if foreground else [])]

    def run_(self, cmd, **env):
        return subprocess.run(cmd, env={**self.env, **env}, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)

    def check(self, code, *a, **k):
        r = self.run_(self.args(*a, **k))
        self.assertEqual(r.returncode, code, r.stderr)
        self.assertEqual(r.stdout, '')
        return r.stderr

    def reservations(self):
        return sorted((self.d / 'state').glob('*.reservation.json'))

    def dead_launcher(self, name, mem, **k):
        """予約した後に起動元だけが消えた状態。"""
        p = subprocess.Popen(['sleep', '60'])
        self.check(0, name, mem, pid=p.pid, **k)
        p.kill()
        p.wait()

    def now(self, offset=0.0):
        dt = datetime.datetime.fromtimestamp(time.time() + offset, tz=datetime.timezone.utc)
        return dt.isoformat(timespec='microseconds').replace('+00:00', 'Z')

    def log(self):
        return [json.loads(x) for x in (self.d / 'log/memory.jsonl').read_text().splitlines()]


class Memory(GuardCase):
    def test_allowed_and_reserved(self):
        self.assertIn('許可', self.check(0, 'a', '14G', 4))
        self.assertEqual(len(self.reservations()), 1)

    def test_host_floor_boundary(self):
        self.check(0, 'edge', 26000 - 4096)
        self.reservations()[0].unlink()
        err = self.check(75, 'over', f'{26000 - 4095}M')
        self.assertFalse(self.reservations())
        for word in ('ホストの空きが足りない', 'MemAvailable 26000', 'エージェント本体の RSS'):
            self.assertIn(word, err)

    def test_growth_not_double_counted(self):
        # 上限 10000・使用 6000（＋回収できるキャッシュ 3000）。使用分は MemAvailable に反映済みなので、増え得る 4000 だけを引く。
        self.containers(dict(name='job', mem=10000, used=6000, cache=3000))
        self.host(32000, 20000)
        err = self.check(75, 'b', '11905M')
        self.assertIn('job [container] MEM 10000 使用 6000 MiB', err)
        self.check(0, 'b', '11904M')

    def test_resident_floor_budget(self):
        # 常駐消費が一時的に 1000 しかなくても 3072 は残す: 32000 − 4096 − 3072 = 24832
        self.host(32000, 31000)
        self.assertIn('総メモリ予算', self.check(75, 'c', '24833M'))
        self.check(0, 'c', '24832M')

    def test_resident_services_and_unlimited_jobs(self):
        compose = {'com.docker.compose.project': 'rag'}
        arena_cmd = ['python3', '-m', 'duel_arena.server', '--port', '8765']
        self.containers(dict(name='rag-langfuse-web-1', image='langfuse', labels=compose, used=300),
                        dict(name='rag_project-db-1', image='postgres', labels=compose, mem=20000, used=100),
                        dict(name='ygo-duel-arena-8765', cmd=arena_cmd, used=1500))
        self.check(0, 'd', '14G')
        self.assertEqual(self.log()[-1]['jobs'], [])
        self.containers(dict(name='old', used=100))  # --memory のない作業コンテナは 14336 まで増えるとみなす
        self.reservations()[0].unlink()
        self.assertIn('上限なし（見込み 14336）', self.check(75, 'd', '14G'))

    def test_bad_requests_and_docker_failure_are_refused(self):
        self.check(75, 'e', '0')
        self.check(75, 'e', 'lots')
        self.check(75, 'e', '1G', 'nan')
        (self.d / 'broken').touch()
        self.assertIn('docker ps が失敗', self.check(75, 'e', '1G'))
        self.assertEqual(self.log()[-1]['event'], 'error')
        self.assertFalse(self.reservations())


class Measurement(GuardCase):
    # ---- 指摘 2: 使用量と MemAvailable を読む間の変動 ----

    def test_memory_freed_while_sampling(self):
        # 使用量 10000 を読んだ後にジョブが 6000 を解放。本当の空きは 起動後 14096 − 上限まで 6000 − 要求 10000 = −1904
        self.host(32000, 8096)
        self.containers(dict(name='job', mem=10000, used=10000))
        cg = next((self.d / 'cg/system.slice').iterdir())
        real = GUARD.read_text()  # 使用量を読んだ直後に変える（読み取り関数の間に割り込む）
        spy = self.d / 'guard.py'
        spy.write_text(real.replace("if __name__ == '__main__':", f"""
_rows, _done = docker_containers, []
def docker_containers(cfg):
    rows = _rows(cfg)
    if not _done:
        _done.append(1)
        open({str(cg / 'memory.current')!r}, 'w').write(str(4000 * MIB))
        open({str(self.d / 'meminfo')!r}, 'w').write('MemTotal: {32000 * 1024} kB\\nMemAvailable: {14096 * 1024} kB\\n')
    return rows
if __name__ == '__main__':"""))
        r = self.run_([sys.executable, str(spy), *self.args('b', '10000M')[2:]])
        self.assertEqual(r.returncode, 75, r.stderr)
        self.assertIn('起動後の見込み -1904 MiB', r.stderr)

    def test_unstable_memory_uses_minimum(self):
        # inspect のたびに 6000 ずつ増減し続ける。測り直しは有限回で、小さい方で判定する
        self.containers(dict(name='job', mem=100, used=100))
        self.hook("""if sys.argv[1] == 'inspect':
    n = int(open(d + '/n').read()) if os.path.exists(d + '/n') else 0
    open(d + '/n', 'w').write(str(n + 1))
    open(d + '/meminfo', 'w').write(f'MemTotal: {32000 * 1024} kB\\nMemAvailable: {(26000 if n % 2 else 20000) * 1024} kB\\n')
""")
        self.check(75, 'b', '16000M')
        self.assertEqual((self.d / 'n').read_text(), '4')
        self.assertEqual(self.log()[-1]['available'], 20000)

    # ---- 指摘 3: docker inspect の失敗・欠落 ----

    def test_inspect_failure_or_missing_is_refused(self):
        self.containers(dict(name='big', mem=22000), dict(name='small', mem=100))
        extra_row = "rows.append({**rows[0], 'Id': 'f' * 64}); print(json.dumps(rows)); sys.exit(0)"
        for how in ("sys.exit(1)", "print('[]'); sys.exit(1)", "print('[]'); sys.exit(0)", "rows = rows[1:]",
                    "print('Error: No such object: x', file=sys.stderr); print(json.dumps(rows[1:])); sys.exit(1)",
                    "print('{bad json'); sys.exit(0)", extra_row):
            with self.subTest(how):
                self.hook(f"if sys.argv[1] == 'inspect':\n    {how}\n")
                self.assertIn('docker inspect が失敗', self.check(75, 'b', '4G'))
                self.assertFalse(self.reservations())

    def test_inspect_bad_json_retries_three_times(self):
        self.containers(dict(name='big', mem=22000))
        self.hook("""if sys.argv[1] == 'inspect':
    n = int(open(d + '/badn').read()) if os.path.exists(d + '/badn') else 0
    open(d + '/badn', 'w').write(str(n + 1))
    print('{bad')
    sys.exit(0)
""")
        self.assertIn('docker inspect が失敗', self.check(75, 'b', '4G'))
        self.assertEqual((self.d / 'badn').read_text(), '3')

    def test_container_gone_between_ps_and_inspect(self):
        self.containers(dict(name='big', mem=22000), dict(name='small', mem=100))
        self.hook("""if sys.argv[1] == 'inspect' and len(rows) == 2:
    json.dump(rows[1:], open(d + '/containers.json', 'w'))
    print(json.dumps(rows[1:]))
    sys.exit('Error: No such object')
""")
        self.check(0, 'b', '4G')
        self.assertEqual([j['name'] for j in self.log()[-1]['jobs']], ['small'])


class Classification(GuardCase):
    # ---- 指摘 4: 常駐と GPU の分類 ----

    def roles(self, *rows):
        self.containers(*rows)
        r = self.run_([sys.executable, str(GUARD), 'status', '--json'])
        self.assertEqual(r.returncode, 0, r.stderr)
        rec = json.loads(r.stdout)
        return {j['name']: j['gpu'] for j in rec['jobs']}, set(rec['residents'])

    def test_residents_are_exact(self):
        compose = {'com.docker.compose.project': 'x'}
        arena_cmd = ['python3', '-m', 'duel_arena.server', '--port', '8765']
        resident = [dict(name='ygo-duel-arena-8765', cmd=arena_cmd), dict(name='rag-langfuse-web-1', labels=compose), dict(name='rag_project-rag-1', labels=compose)]
        work = [dict(name=n, mem=3000) for n in ('ygo-duel-arena-probe', 'ygo-duel-arena-8765-x', 'arena-1', 'elf-arena-123', 'rag-langfuse-x')]
        work += [dict(name='other-1', labels=compose, image='x'),
                 dict(name='ygo-duel-arena-9999', mem=3000, cmd=['python3', 'train.py']),
                 dict(name='ygo-duel-arena-9998', mem=3000, cmd=arena_cmd, gpu=True)]
        jobs, residents = self.roles(*resident, *work)
        self.assertEqual(residents, {r['name'] for r in resident})
        self.assertEqual(set(jobs), {r['name'] for r in work})
        self.assertTrue(jobs['ygo-duel-arena-9998'])

    def test_container_gpu(self):
        jobs, _ = self.roles(dict(name='nv', dev='/dev/nvidia0'), dict(name='dri', dev='/dev/dri/renderD128'), dict(name='kfd', gpu=True),
                             dict(name='req', requests=[dict(Capabilities=[['gpu']])]), dict(name='gpu-x'), dict(name='snd', dev='/dev/snd'))
        self.assertEqual(jobs, dict(nv=True, dri=True, kfd=True, req=True, snd=False, **{'gpu-x': False}))

    def test_host_gpu_is_not_from_name(self):
        for gpu in '01':
            with self.subTest(gpu):
                r = self.run_([str(D / 'host_guarded_run.sh'), 'true'], GPU=gpu, NAME='gpu-x', MEM='1G', CPUS='1', DRYRUN='1')
                unit = next(x for x in r.stdout.splitlines() if x.startswith('--unit=')).removeprefix('--unit=')
                path = self.user / 'ygo.slice/ygo-work.slice' / unit
                self.cgroup(path, 1, limit=1024 * MIB, cpu='100000 100000')
                self.assertEqual(self.roles()[0], {unit: gpu == '1'})
                shutil.rmtree(path)


class GpuSide(GuardCase):
    def setUp(self):
        super().setUp()
        self.gpu = dict(name='train', mem=14000, used=10000, cpus=28, gpu=True)
        self.containers(self.gpu)
        self.host(32000, 18000)

    def test_cpu_jobs_up_to_total_cap(self):
        self.check(0, 'a', '1700M', 2)
        self.check(0, 'b', '1800M', 2)
        self.assertIn('MEM=3501 MiB CPUS=4.5', self.check(75, 'c', '1M', 0.5))

    def test_two_containers_over_memory_or_cpu(self):
        side = dict(name='side', mem=2000, used=100, cpus=2)
        self.containers(self.gpu, side)
        self.assertIn('MEM=4000', self.check(75, 'm', '2000M', 1))
        self.assertIn('CPUS=5', self.check(75, 'p', '1000M', 3))
        self.check(0, 'ok', '1500M', 2)

    # ---- 指摘 5: CPUQuota の切り上げ ----

    def test_host_cpu_is_rounded_like_quota(self):
        self.check(0, 'a', '1G', '3.996', kind='host')
        self.assertEqual(self.log()[-1]['request']['cpus'], 4)
        self.assertIn('CPUS=4.01', self.check(75, 'b', '1G', '0.004', kind='host'))
        for cpus, quota in (('3.996', 400), ('0.004', 1), ('1.1', 110), ('0.29', 29), ('2.501', 251)):
            out = self.run_([sys.executable, str(GUARD), 'systemd-limits', '1G', cpus]).stdout
            self.assertEqual(out.split()[1], f'{quota}%')

    def test_second_gpu(self):
        self.assertIn('GPU ジョブは 1 件まで: train', self.check(75, 'g', '1G', 1, gpu=1))

    def test_gpu_reservation_counts(self):
        self.containers()
        self.check(0, 'g1', '2G', 28, gpu=1)
        self.assertIn('GPU ジョブは 1 件まで', self.check(75, 'g2', '1G', gpu=1))
        self.assertIn('並行する CPU ジョブ', self.check(75, 'c', '3600M'))

    def test_gpu_start_beside_large_cpu_job(self):
        self.containers(dict(name='big', mem=6000, cpus=3))
        self.assertIn('並行する CPU ジョブ', self.check(75, 'g', '1G', gpu=1))

    def test_host_units(self):
        self.cgroup(self.user / 'app.slice/job.service', 100, limit=3000 * MIB, cpu='300000 100000')
        self.cgroup(self.user / 'app.slice/t3code.service', 500, limit=9000 * MIB)
        self.assertIn('job.service [host]', self.check(75, 'c', '600M', 1))
        self.check(0, 'c', '500M', 1)
        self.cgroup(self.user / 'ygo.slice/ygo-work.slice/ygowork-x-1.scope', 1)  # 上限なし
        self.assertIn('MEM=inf', self.check(75, 'd', '1M', 0.1))

    def test_launcher_unit_is_not_a_side_job(self):
        self.cgroup(self.user / 'app.slice/run-train.service', 10, limit=500 * MIB)
        fake = subprocess.Popen(['bash', '-c', 'echo -n docker > /proc/$$/comm; read'], stdin=subprocess.PIPE)
        self.addCleanup(fake.communicate)
        (self.user / 'app.slice/run-train.service/cgroup.procs').write_text(f'{fake.pid}\n')
        for _ in range(100):
            if Path(f'/proc/{fake.pid}/comm').read_text() == 'docker\n':
                break
            time.sleep(0.02)
        self.check(0, 'c', '3500M', 4)

    def test_side_unit_with_docker_and_worker_is_still_counted(self):
        # ygo-work.slice の作業ユニットや他プロセス同居ユニットは、中に docker が 1 ついても並行上限から外れない
        unit = self.user / 'ygo.slice/ygo-work.slice/ygowork-cpu-1.scope'
        self.cgroup(unit, 100, limit=3000 * MIB, cpu='300000 100000')
        fake = subprocess.Popen(['bash', '-c', 'echo -n docker > /proc/$$/comm; read'], stdin=subprocess.PIPE)
        self.addCleanup(fake.communicate)
        (unit / 'cgroup.procs').write_text(f'{fake.pid}\n{os.getpid()}\n')
        for _ in range(100):
            if Path(f'/proc/{fake.pid}/comm').read_text() == 'docker\n':
                break
            time.sleep(0.02)
        self.assertIn('並行する CPU ジョブ', self.check(75, 'c', '600M', 1))

    def test_spoofed_arena_gpu_blocks_second_gpu(self):
        self.containers(dict(name='ygo-duel-arena-9999', mem=10000, cpus=4, gpu=True, cmd=['python3', 'train.py']))
        self.assertIn('GPU ジョブは 1 件まで: ygo-duel-arena-9999', self.check(75, 'g2', '1G', 1, gpu=1))


class Reservations(GuardCase):
    def test_simultaneous_launches(self):
        for _ in range(5):
            procs = [subprocess.Popen(self.args(n, '12G'), env=self.env, stderr=subprocess.PIPE, text=True) for n in 'ab']
            errs = [p.communicate(timeout=60)[1] for p in procs]
            self.assertEqual(sorted(p.returncode for p in procs), [0, 75], errs)
            self.assertIn('起動中の予約 1 件（12288 MiB）', ''.join(errs))
            self.reservations()[0].unlink()

    def test_visible_container_replaces_reservation(self):
        self.check(0, 'a', '10G')
        self.containers(dict(name='a', mem=10240, created=self.now()))
        self.check(0, 'b', '11G')  # 二重計上なら 26000 − 20480 − 11264 < 0
        self.assertEqual([p.name.split('.')[0] for p in self.reservations()], ['b'])

    # ---- 指摘 1: 未起動の予約が消えて、別の大きな要求が通る ----

    def test_same_name_is_refused(self):
        self.check(0, 'a', '1G')
        self.assertIn('同じ名前の a [container] が既に', self.check(75, 'a', '1G', pid=os.getppid()))
        self.reservations()[0].unlink()
        self.containers(dict(name='a', mem=1000))
        self.assertIn('同じ名前の a [container] が既に', self.check(75, 'a', '1G'))
        self.containers(dict(name='ygo-duel-arena-8765', cmd=['python3', '-m', 'duel_arena.server']))  # 常駐とも重ならない
        self.check(75, 'ygo-duel-arena-8765', '1G')
        self.containers()
        (self.d / 'created').write_text('c1\n')  # created 状態の同名も拒否
        self.assertIn('同じ名前の c1 [container] が既に', self.check(75, 'c1', '1G'))

    def test_created_keeps_detached_reservation_past_ttl(self):
        self.dead_launcher('a', '12G')
        (self.d / 'created').write_text('a\n')
        self.check(75, 'b', '12G')
        path = self.reservations()[0]
        row = json.loads(path.read_text())
        path.write_text(json.dumps({**row, 'lost': row['lost'] - 120}))
        self.check(75, 'b', '12G')  # created がある間は TTL 超過でも保持
        self.assertTrue(path.exists())

    def test_created_appearing_after_first_list_keeps_foreground_reservation(self):
        self.dead_launcher('a', '12G', foreground=True)
        self.hook("""if 'status=created' in sys.argv:
    n = int(open(d + '/cn').read()) if os.path.exists(d + '/cn') else 0
    open(d + '/cn', 'w').write(str(n + 1))
    print('a' if n >= 1 else '')
    sys.exit(0)
""")
        self.check(75, 'b', '12G')
        self.assertEqual(len(self.reservations()), 1)

    def test_same_second_older_container_does_not_clear_reservation(self):
        self.check(0, 'a', '12G')
        row = json.loads(self.reservations()[0].read_text())
        earlier = datetime.datetime.fromtimestamp(row['started_at'] - 0.05, tz=datetime.timezone.utc)
        created = earlier.isoformat(timespec='microseconds').replace('+00:00', 'Z')
        self.containers(dict(name='a', mem=12288, created=created))
        self.check(75, 'b', '12G')
        self.assertEqual(len(self.reservations()), 1)

    def test_live_launcher_never_expires(self):
        self.check(0, 'slow', '12G')
        path = self.reservations()[0]
        row = json.loads(path.read_text())
        path.write_text(json.dumps({**row, **{k: time.time() - 3600 for k in ('started_at', 'expires') if k in row}}))
        self.check(75, 'b', '12G')
        self.assertTrue(path.exists())

    def test_unrelated_same_name_container_keeps_reservation(self):
        self.check(0, 'a', '12G')
        for other in (dict(created='2026-01-01T00:00:00Z', mem=12288), dict(created=self.now(), mem=100)):  # 前からある／上限が違う
            self.containers(dict(name='a', **other))
            self.check(75, 'b', '12G')
            self.assertEqual(len(self.reservations()), 1)

    def test_lost_detached_launcher_has_grace(self):
        self.dead_launcher('a', '12G')
        self.assertIn('起動元', self.check(75, 'b', '12G'))
        self.check(75, 'b', '12G')
        path = self.reservations()[0]
        row = json.loads(path.read_text())
        path.write_text(json.dumps({**row, 'lost': row['lost'] - 61}))
        self.check(0, 'b', '12G')
        self.assertFalse(path.exists())

    def test_lost_foreground_launcher(self):
        self.dead_launcher('a', '12G', foreground=True)
        (self.d / 'created').write_text('x\na\n')  # docker 側ではまだ起動処理中
        self.check(75, 'b', '12G')
        (self.d / 'created').unlink()  # 起動しなかった、または終わった
        self.check(0, 'b', '12G')

    def test_container_starting_during_check_is_not_missed(self):
        # created を見た直後に動き始めても、稼働中の一覧に必ず出る
        self.dead_launcher('a', '12G', foreground=True)
        self.containers(dict(name='a', mem=12288, created=self.now()))
        after = (self.d / 'containers.json').read_text()
        self.containers()
        self.hook("if 'status=created' in sys.argv:\n    open(d + '/containers.json', 'w').write(" + repr(after) + ')\n')
        self.check(75, 'b', '12G')

    def test_release(self):
        self.check(0, 'a', '12G')
        for pid, left in ((1, 1), (os.getpid(), 0)):
            r = self.run_([sys.executable, str(GUARD), 'release', '--name', 'a', '--pid', str(pid)])
            self.assertEqual((r.returncode, len(self.reservations())), (0, left), r.stderr)

    def test_unreadable_reservation_is_refused(self):
        self.check(0, 'a', '1G')
        self.reservations()[0].write_text('{')
        self.assertIn('を読めない', self.check(75, 'b', '1G'))

    def test_reused_pid_is_not_alive(self):
        self.check(0, 'old', '20G', foreground=True)
        path = self.reservations()[0]
        path.write_text(json.dumps({**json.loads(path.read_text()), 'start': '1'}))
        self.check(0, 'new', '20G')


class Records(GuardCase):
    def test_log_status_history(self):
        self.containers(dict(name='job', mem=2000, used=700, cpus=2))
        self.check(0, 'a', '1G')
        self.check(75, 'b', '30G')
        allowed, refused = self.log()
        self.assertEqual((allowed['event'], refused['event']), ('allowed', 'refused'))
        self.assertEqual(allowed['request']['limit'], 1024)
        self.assertEqual((allowed['jobs'][0]['limit'], allowed['jobs'][0]['used']), (2000, 700))
        self.assertIn('rss', allowed['agents'])
        self.assertTrue(refused['reasons'])
        st = self.run_([sys.executable, str(GUARD), 'status'])
        self.assertEqual(st.returncode, 0, st.stderr)
        self.assertIn('job [container] MEM 2000 使用 700', st.stdout)
        self.assertEqual(len(self.log()), 2)
        js = self.run_([sys.executable, str(GUARD), 'status', '--json', '--record'])
        self.assertEqual(json.loads(js.stdout)['available'], 26000)
        self.assertEqual(self.log()[-1]['event'], 'status')
        hist = self.run_([sys.executable, str(GUARD), 'history', '-n', '2']).stdout.splitlines()
        self.assertEqual(len(hist), 3)
        self.assertIn('refused', hist[1])

    def test_rotation(self):
        self.env['YGO_GUARD_LOG_MAX_BYTES'] = '1'
        for _ in range(6):
            self.check(75, 'b', '30G')
        self.assertEqual(sorted(p.name for p in (self.d / 'log').iterdir()),
                         ['memory.jsonl', 'memory.jsonl.1', 'memory.jsonl.2', 'memory.jsonl.3'])


class Scripts(GuardCase):
    def setUp(self):
        super().setUp()
        self.work = Path(tempfile.mkdtemp(prefix='.guard-test-', dir=REPO / 'tests'))
        self.addCleanup(shutil.rmtree, self.work)

    def test_containers(self):
        for script, gpu in (('train_container.sh', '1'), ('probe_container.sh', '0')):
            with self.subTest(script):
                env = dict(WORK=str(self.work), NAME='t', GPU=gpu, CPUS='2', MEM='3G')
                cmd = [str(D / script), 'x.py', 'a b']
                (self.d / 'run.json').unlink(missing_ok=True)
                shutil.rmtree(self.d / 'log', ignore_errors=True)
                dry = self.run_(cmd, DRYRUN='1', **env)
                self.assertEqual((dry.returncode, dry.stderr), (0, ''))
                self.assertFalse((self.d / 'log').exists())
                self.assertFalse((self.d / 'run.json').exists())
                real = self.run_(cmd, **env)
                self.assertEqual((real.returncode, real.stdout), (0, 'container-id\n'), real.stderr)
                self.assertEqual(['docker', *json.loads((self.d / 'run.json').read_text())], dry.stdout.splitlines())
                self.assertEqual(self.log()[-1]['request'], dict(kind='container', name='elf-t', limit=3072, cpus=2, gpu=gpu == '1'))
                (self.d / 'run.json').unlink()
                refused = self.run_(cmd, **{**env, 'MEM': '30G'})
                self.assertEqual((refused.returncode, refused.stdout), (75, ''))
                self.assertFalse((self.d / 'run.json').exists())

    def test_host_wrapper(self):
        cmd = [str(D / 'host_guarded_run.sh'), 'echo', '$HOME']
        out = self.run_(cmd, DRYRUN='1', MEM='1.5G', CPUS='2.5').stdout.splitlines()
        for arg in ('--slice=ygo-work.slice', f'MemoryMax={1536 * MIB}', 'CPUQuota=250%', '--scope'):
            self.assertIn(arg, out)
        self.assertEqual(self.run_(cmd, MEM='30G').returncode, 75)
        self.assertEqual(self.run_([str(D / 'host_guarded_run.sh'), 'docker', 'run', 'x']).returncode, 2)

    def test_detach_releases_after_result(self):
        # 起動コマンドの実行中は予約があり、成功・失敗のどちらでも戻ったら消える。シグナルで切れたときは残る。
        train = [str(D / 'train_container.sh'), 'x.py']
        host = [str(D / 'host_guarded_run.sh'), 'true']
        for rc, left in ((0, 0), (125, 0), (137, 1)):
            with self.subTest(rc):
                shutil.rmtree(self.d / 'state', ignore_errors=True)
                self.hook(f"""if sys.argv[1] == 'run':
    open(d + '/held', 'w').write(str(len([x for x in os.listdir(d + '/state') if x.endswith('.reservation.json')])))
    sys.exit({rc})
""")
                r = self.run_(train, WORK=str(self.work), DETACH='1', MEM='12G')
                self.assertEqual((r.returncode, (self.d / 'held').read_text(), len(self.reservations())), (rc, '1', left), r.stderr)
                shutil.rmtree(self.d / 'state')
                (self.d / 'unit_rc').write_text(str(rc))
                r = self.run_(host, DETACH='1', MEM='12G')
                self.assertEqual((r.returncode, len(self.reservations())), (rc, left), r.stderr)

    def test_sequential_foreground_runs(self):
        # 同じ名前で続けて動かす使い方が、前の回の予約で止まらない（失敗した回の後も）
        for rc in (0, 125, 137, 0):
            self.hook(f"if sys.argv[1] == 'run':\n    sys.exit({rc})\n")
            r = self.run_([str(D / 'train_container.sh'), 'x.py'], WORK=str(self.work), MEM='12G')
            self.assertEqual(r.returncode, rc, r.stderr)


class Worktree(GuardCase):
    """別の worktree（未追跡ファイルなし）から起動したとき。コードは worktree、未追跡の資産は共有資産ルートのものを使う。"""
    SO = 'ygopro_ygoenv.cpython-312-x86_64-linux-gnu.so'
    RUN = 'experiments/meta-opponents-20261107/run-20261107-224631'
    AREA = 'experiments/artmage-autonomous-university-gpu-20261112'
    EXP = 'experiments/card-expansion-20261119'
    TRACKED = ('scripts/docker/train_container.sh', 'scripts/docker/probe_container.sh', 'scripts/docker/resource_guard.py', 'duel_arena/run_arena.sh')
    TREE = (f'{RUN}/decks/x.ydk', f'{RUN}/code_list.txt', 'experiments/artmage-parallel-20261110/decks/Artmage.ydk', f'{AREA}/code/artmage_pins.py',
            f'{AREA}/code/artmage_entry.py', f'{AREA}/code/compat/x.py', 'assets/deck/engine-decks-20261215/x.ydk', 'assets/deck/engine-decks-20261208/x.ydk', 'assets/deck/engine-decks-20270102/x.ydk',
            'assets/deck/opponents-20261128/Artmage.ydk', 'references/x.md', 'duel_arena/card_data/manifest.json')
    ASSETS = (f'{AREA}/runtime/agent/ygoenv/ygoenv/ygopro/{SO}', f'{AREA}/runtime/agent/assets/locale/x', f'{AREA}/runtime/card-scripts/c1.lua',
              f'{EXP}/runtime-overlay/locale/ja/cards.cdb', f'{EXP}/runtime-overlay/card-scripts/c1.lua', f'{EXP}/vocab/code_list-all.txt',
              f'{EXP}/code/artmage_entry.py', f'{EXP}/code/compat/x.py', f'experiments/announce-race-native-20261211/train/native/{SO}',
              f'experiments/arena-fixture-draw-native-20261227/arena/native/{SO}', 'experiments/artmage-ai-20261128/code/artmage_pins.py',
              'experiments/newdecks-rl-20261116/ADOPTED.dracotail.json', 'experiments/dracotail-ai-20261128/ADOPTED.json',
              'experiments/skystriker-ai-20261115/run-20261115b/checkpoints/x', 'duel_arena/card_images/1.jpg', 'duel_arena/card_data/ja-latest-cards.cdb')

    def setUp(self):
        super().setUp()
        self.wt, self.main = self.d.resolve() / 'wt', self.d.resolve() / 'main'
        for root, files in ((self.wt, self.TREE), (self.main, self.TREE + self.ASSETS)):
            for f in files:
                self.put(root / f)
            for f in self.TRACKED:
                self.put(root / f, (REPO / f).read_text())
        self.put(self.wt / 'scripts/verify/gate.py', '')
        self.work = self.wt / 'experiments/new'
        for d in ('tmp', 'tmp-arena'):  # 実際の起動では mkdir -p される
            (self.work / d).mkdir(parents=True)
        self.env.update(YGO_ASSET_ROOT=str(self.main))

    def put(self, path, text='x'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def docker_args(self, script, root=None, **env):
        (self.d / 'run.json').unlink(missing_ok=True)
        r = self.run_(['bash', str((root or self.wt) / script), 'x.py'], **{'WORK': str(self.work), 'MEM': '3G', 'CPUS': '1', **env})
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads((self.d / 'run.json').read_text())

    def mounts(self, args):
        """{載せる先: 元}。docker は深さの順に載せるので、読み取り専用の親の中に載せる先がなければ起動に失敗する。"""
        rows = [args[i + 1].split(':') for i, a in enumerate(args) if a == '-v']
        out = {dst: src for src, dst, *_ in rows}
        self.assertEqual(len(out), len(rows), '同じ場所に 2 回載せている')
        for dst, src in out.items():
            self.assertTrue(Path(src).exists(), src)
            parents = [p for p in out if p != '/tmp' and dst.startswith(p + '/')]  # /tmp は書き込めるので別（このテストの置き場所でもある）
            if parents:
                p = max(parents, key=len)
                self.assertTrue((Path(out[p]) / dst[len(p) + 1:]).exists(), f'{dst} が {out[p]} にない')
        return out

    def test_containers(self):
        for script, native in (('train_container.sh', 'announce-race-native-20261211/train'), ('probe_container.sh', 'arena-fixture-draw-native-20261227/arena')):
            with self.subTest(script):
                args = self.docker_args(f'scripts/docker/{script}')
                m = self.mounts(args)
                self.assertEqual((m[str(self.wt)], m[str(self.main)], m[str(self.work)]), (str(self.wt), str(self.main), str(self.work)))
                self.assertEqual(m[f'{self.main}/{self.TREE_SO}'], f'{self.main}/experiments/{native}/native/{self.SO}')
                for root in (self.wt, self.main):  # 直接パスを書いたスクリプトも、worktree のスクリプトも、同じデッキを読む
                    self.assertEqual(m[f'{root}/{self.RUN}/decks'], f'{self.wt}/assets/deck/engine-decks-20261215')
                for x in args:
                    if x.startswith(('ARTMAGE_PRIVATE_RUNTIME=', 'CARD_EXP_ROOT=', 'ELF_ROOT=', 'DRACOTAIL_ROOT=', 'SKYSTRIKER_ROOT=')):
                        self.assertTrue(x.split('=')[1].startswith(f'{self.main}/'), x)
                r = self.run_(['bash', str(self.wt / 'scripts/docker' / script), 'x.py'], WORK=str(self.main / 'experiments/new'))
                self.assertEqual(r.returncode, 2)  # 書き込めるのは自分の worktree の中だけ
                self.assertIn(f'must be inside {self.wt}', r.stderr)

    TREE_SO = f'{AREA}/runtime/agent/ygoenv/ygoenv/ygopro/{SO}'

    def test_own_assets_come_first(self):
        so = f'experiments/announce-race-native-20261211/train/native/{self.SO}'
        self.put(self.wt / so)
        m = self.mounts(self.docker_args('scripts/docker/train_container.sh'))
        self.assertEqual(m[f'{self.main}/{self.TREE_SO}'], f'{self.wt}/{so}')
        for f in self.ASSETS:
            self.put(self.wt / f)
        for script in ('scripts/docker/train_container.sh', 'scripts/docker/probe_container.sh', 'duel_arena/run_arena.sh'):
            with self.subTest(script):  # 全部そろっていれば共有資産ルートは出てこない（メイン作業ツリーと同じ）
                self.assertNotIn(str(self.main), ' '.join(self.docker_args(script)))

    def test_missing_assets_stop(self):
        for script in ('scripts/docker/train_container.sh', 'scripts/docker/probe_container.sh', 'duel_arena/run_arena.sh'):
            with self.subTest(script):
                r = self.run_(['bash', str(self.wt / script), 'x.py'], WORK=str(self.work), YGO_ASSET_ROOT=str(self.d / 'none'))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn('YGO_ASSET_ROOT', r.stderr)
                self.assertFalse((self.d / 'run.json').exists())

    def test_arena(self):
        runtime = f'{self.AREA}/runtime'
        for _ in range(2):  # 2 回目（載せる先を作った後）も同じ
            m = self.mounts(self.docker_args('duel_arena/run_arena.sh', PORT='8799'))
            self.assertNotIn(f'{self.wt}/experiments', m)  # experiments/ 全体は重ねない（追跡済みコードを隠さない）
            self.assertEqual(m[f'{self.wt}/{runtime}'], f'{self.main}/{runtime}')
            self.assertEqual(m[f'{self.wt}/duel_arena'], f'{self.wt}/duel_arena')
            self.assertEqual(m[f'{self.wt}/duel_arena/card_images'], f'{self.main}/duel_arena/card_images')
            self.assertEqual(m[f'{self.wt}/{self.TREE_SO}'], f'{self.main}/experiments/arena-fixture-draw-native-20261227/arena/native/{self.SO}')
        main = self.docker_args('duel_arena/run_arena.sh', root=self.main)
        self.assertNotIn(f'{self.main}/{runtime}', self.mounts(main))
        # マウント先がシンボリックリンクなら拒否する（ツリー外への作成を防ぐ）
        (self.wt / 'duel_arena/card_data/ja-latest-cards.cdb').unlink(missing_ok=True)
        (self.wt / 'duel_arena/card_data/ja-latest-cards.cdb').symlink_to(self.d / 'outside.cdb')
        r = self.run_(['bash', str(self.wt / 'duel_arena/run_arena.sh')], PORT='8799', YGO_ASSET_ROOT=str(self.main))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse((self.d / 'outside.cdb').exists())


if __name__ == '__main__':
    unittest.main()
