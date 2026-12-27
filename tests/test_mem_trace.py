"""scripts/docker/mem_trace.py のテスト。偽の cgroup・/proc・docker を使い、実環境には触らない。

  python3 -B -m unittest tests.test_mem_trace
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'scripts/docker/mem_trace.py'
spec = importlib.util.spec_from_file_location('mem_trace', TOOL)
MT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MT)
MIB, CID = 1024 * 1024, 'c' * 64


class MemTrace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.proc, self.cg = self.d / 'proc', self.d / f'cg/system.slice/docker-{CID}.scope'
        self.proc.mkdir()
        self.cg.mkdir(parents=True)
        (self.cg / 'memory.max').write_text(f'{1000 * MIB}\n')
        (self.cg / 'cgroup.procs').write_text('')
        self.memory(500, 100)
        self.available(9000)
        (self.d / 'docker').write_text(f'#!/bin/sh\n[ "$6" = job ] || exit 1\necho {CID} 11\n')
        (self.d / 'docker').chmod(0o755)
        self.out = self.d / 'out/trace.jsonl'

    def memory(self, anon, shmem, peak=900, oom=0):
        (self.cg / 'memory.stat').write_text(f'anon {anon * MIB}\nfile {300 * MIB}\nshmem {shmem * MIB}\n')
        (self.cg / 'memory.peak').write_text(f'{peak * MIB}\n')
        (self.cg / 'memory.events').write_text(f'low 0\nhigh 0\nmax {oom}\noom {oom}\noom_kill {oom}\n')
        (self.cg / 'memory.current').write_text(f'{(anon + 300) * MIB}\n')

    def available(self, mib):
        (self.proc / 'meminfo').write_text(f'MemTotal: 32000 kB\nMemAvailable:   {mib * 1024} kB\n')

    def process(self, pid, argv, rss, env='', ppid=1):
        d = self.proc / str(pid)
        d.mkdir()
        (d / 'status').write_text(f'Name:\tx\nPPid:\t{ppid}\nVmRSS:\t  {rss * 1024} kB\nRssAnon:\t  {rss * 512} kB\n')
        (d / 'cmdline').write_text('\0'.join(argv) + '\0')
        (d / 'environ').write_text(env)
        with open(self.cg / 'cgroup.procs', 'a') as f:
            f.write(f'{pid}\n')

    def cmd(self, *more):
        return [sys.executable, '-I', str(TOOL), '--container', 'job', '--out', str(self.out), '--cgroup-root', str(self.d / 'cg'),
                '--proc', str(self.proc), *more]

    def env(self):
        return dict(os.environ, PATH=f'{self.d}:{os.environ["PATH"]}')

    def rows(self):
        return [json.loads(x) for x in self.out.read_text().splitlines()] if self.out.exists() else []

    def wait_for(self, what):
        for _ in range(200):
            if what():
                return
            time.sleep(0.05)
        self.fail('時間内に記録されない')

    def test_sample(self):
        row = MT.sample(self.cg, self.proc / 'meminfo')
        self.assertEqual({k: row[k] for k in ('anon', 'shmem', 'unreclaimable', 'current', 'peak', 'available')},
                         dict(anon=500, shmem=100, unreclaimable=600, current=800, peak=900, available=9000))
        self.assertEqual((row['events']['max'], row['events']['oom_kill']), (0, 0))
        self.memory(0, 0)
        self.assertEqual(MT.sample(self.cg, self.proc / 'meminfo')['unreclaimable'], 0)
        (self.cg / 'memory.peak').unlink()  # 読めない値は 0 ではなく null
        (self.cg / 'memory.stat').unlink()
        row = MT.sample(self.cg, self.proc / 'meminfo')
        self.assertEqual((row['peak'], row['unreclaimable']), (None, None))
        (self.cg / 'memory.current').unlink()
        self.assertIsNone(MT.sample(self.cg, self.proc / 'meminfo'))

    def test_processes_by_role(self):
        self.process(1, ['/sbin/docker-init', '--', 'python3'], 1)
        self.process(11, ['python3', '-B', 'train.py'], 4000, env='SECRET=x\0')
        self.process(12, ['/usr/bin/python3', '/x/train.py'], 2600, env='A=1\0ELF_EVAL_WORKER=0\0', ppid=11)
        self.process(13, ['/usr/bin/python3', '-B', '/x/rl_env_worker.py'], 110, ppid=11)
        self.process(14, ['/usr/bin/python3', '-B', '/x/rl_env_worker.py'], 110, env='ELF_EVAL_WORKER=0\0', ppid=12)
        with open(self.cg / 'cgroup.procs', 'a') as f:
            f.write('99\n')  # 読む間に終わった
        row = MT.processes(self.cg, self.proc)
        self.assertEqual(row['roles'], dict(other=dict(n=1, rss=1), main=dict(n=1, rss=4000), eval=dict(n=1, rss=2600), engine=dict(n=2, rss=220)))
        self.assertEqual(row['processes'][1], dict(pid=11, ppid=1, role='main', rss=4000, rss_anon=2000))
        self.assertNotIn('SECRET', json.dumps(row))

    def test_until_the_container_is_gone(self):
        self.process(11, ['python3', 'train.py'], 400)
        p = subprocess.Popen(self.cmd('--interval', '0.1', '--proc-interval', '0.5'), env=self.env())
        self.addCleanup(p.kill)
        self.wait_for(lambda: len(self.rows()) >= 3)
        self.memory(800, 150, peak=990, oom=1)
        self.available(4000)
        self.wait_for(lambda: self.rows()[-1].get('unreclaimable') == 950)
        self.memory(100, 0, peak=990, oom=1)
        self.available(8000)
        self.wait_for(lambda: self.rows()[-1].get('unreclaimable') == 100)
        shutil.rmtree(self.cg)
        self.assertEqual(p.wait(timeout=20), 0)
        rows = self.rows()
        self.assertEqual((rows[0]['event'], rows[0]['limit'], rows[0]['target']), ('start', 1000, 'job'))
        end = rows[-1]
        self.assertEqual({k: end[k] for k in ('event', 'reason', 'max_unreclaimable', 'max_unreclaimable_pct', 'max_peak', 'min_available')},
                         dict(event='summary', reason='gone', max_unreclaimable=950, max_unreclaimable_pct=95, max_peak=990, min_available=4000))
        self.assertEqual((end['events']['oom_kill'], end['max_role_rss']), (1, dict(main=400)))
        self.assertEqual(end['samples'], sum(r['event'] == 'mem' for r in rows))
        self.assertLess(sum(r['event'] == 'procs' for r in rows), end['samples'])

    def test_stop_and_duration(self):
        p = subprocess.Popen(self.cmd(), env=self.env())
        self.addCleanup(p.kill)
        self.wait_for(lambda: len(self.rows()) >= 2)
        p.send_signal(signal.SIGTERM)  # 5 秒の待ちの途中でも、まとめを書いて終わる
        self.assertEqual(p.wait(timeout=3), 0)
        self.assertEqual(self.rows()[-1]['reason'], 'stopped')
        rows = []
        end = MT.trace(self.cg, rows.append, threading.Event(), 0.1, 60, 0.35, self.proc / 'meminfo', self.proc)
        self.assertEqual((end['reason'], end['samples']), ('duration', 4))

    def test_target_not_found(self):
        run = lambda *more: subprocess.run([*self.cmd(*more)], env=self.env(), capture_output=True, text=True, timeout=30)
        shutil.rmtree(self.cg)
        r = run('--wait', '0.5')
        self.assertEqual(r.returncode, 2)
        self.assertIn('見つからない', r.stderr)
        self.assertFalse(self.out.exists())
        for bad in ('0', '-1', 'nan'):
            self.assertEqual(run('--interval', bad).returncode, 2)

    def test_no_limit(self):
        (self.cg / 'memory.max').write_text('max\n')
        end = MT.trace(self.cg, lambda r: None, threading.Event(), 0.1, 60, 0.05, self.proc / 'meminfo', self.proc)
        self.assertEqual((end['limit'], end['max_unreclaimable_pct'], end['max_unreclaimable']), (None, None, 600))


if __name__ == '__main__':
    unittest.main()
