"""run_main.py - the main run at the frozen tau (RUNLOG.md), logging to log_main.txt.
On Windows it asks the OS not to idle-sleep while it runs."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TAU = '2'                                    # frozen by the pilot, RUNLOG.md

if os.name == 'nt':
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

t = time.time()
with open(os.path.join(HERE, 'log_main.txt'), 'a') as log:
    log.write(f'=== main start {time.ctime()} tau {TAU} ===\n'); log.flush()
    rc = subprocess.call([sys.executable, '-u', os.path.join(HERE, 'run.py'), 'main', '--tau', TAU],
                         stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    log.write(f'=== main end {time.ctime()} rc={rc} wall {time.time() - t:.0f} s ===\n')
sys.exit(rc)
