"""Run the 206M test evaluation, then the 206M section probe (both resume if interrupted).
Keeps Windows awake while running; logs to medium_runs/eval.log."""
import ctypes, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
if os.name == 'nt':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
log = open('medium_runs/eval.log', 'a', buffering=1)
for script in ('eval_medium.py', 'section_probe_medium.py'):
    for attempt in range(1, 4):
        log.write(f'{time.ctime()} start {script} (attempt {attempt})\n')
        rc = subprocess.call([sys.executable, '-u', f'experiments/{script}'], stdout=log, stderr=subprocess.STDOUT)
        log.write(f'{time.ctime()} end {script} exit={rc}\n')
        if rc == 0:
            break
        time.sleep(30)
log.write(f'{time.ctime()} ALL_EVAL_DONE\n')
