"""
run_all.py - run T2, then T1 (PLAN.md §6), logging to log_T2.txt / log_T1.txt.
On Windows it asks the OS not to idle-sleep while it runs (SetThreadExecutionState;
released automatically when this process exits).

    python run_all.py
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

if os.name == 'nt':
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED

for task in ('T2', 'T1'):
    t = time.time()
    with open(os.path.join(HERE, f'log_{task}.txt'), 'a') as log:
        log.write(f'=== {task} start {time.ctime()} ===\n'); log.flush()
        rc = subprocess.call([sys.executable, '-u', os.path.join(HERE, 'run.py'), '--task', task],
                             stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
        log.write(f'=== {task} end {time.ctime()} rc={rc} wall {time.time() - t:.0f} s ===\n')
    if rc != 0:
        sys.exit(rc)
