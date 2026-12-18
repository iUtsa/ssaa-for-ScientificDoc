"""Train all 12 medium (206M) runs one after another: seed 42 for M1-M4, then 123, then 7.

Finished runs (medium_runs/<run>/log.json) are skipped and interrupted runs resume from their last
epoch, so this script can simply be started again after a reboot. Output: medium_runs/queue.log.
"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.makedirs('medium_runs', exist_ok=True)
if os.name == 'nt':  # keep Windows from sleeping while this queue runs (released when it exits)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
LOG = open('medium_runs/queue.log', 'a', buffering=1, encoding='utf-8')
for seed in [42, 123, 7]:
    for v in ['M1', 'M2', 'M3', 'M4']:
        run = f'{v}_seed{seed}'
        if os.path.exists(f'medium_runs/{run}/log.json'):
            LOG.write(f'{time.ctime()} skip {run} (done)\n'); continue
        for attempt in range(1, 6):  # an interrupted run resumes from its last saved epoch
            LOG.write(f'{time.ctime()} start {run} (attempt {attempt})\n')
            r = subprocess.run([sys.executable, 'experiments/train_medium.py', '--variant', v,
                                '--seed', str(seed), '--ckpt'], stdout=LOG, stderr=subprocess.STDOUT)
            LOG.write(f'{time.ctime()} end {run} exit={r.returncode}\n')
            if r.returncode == 0:
                break
            time.sleep(60)
        else:
            LOG.write('stopping queue: run failed 5 times\n'); sys.exit(1)
LOG.write(f'{time.ctime()} all 12 runs done\n')
