"""run_posthoc.py - the post hoc replay (G7, G8 x seeds 0-7, 8 workers), logging to log_posthoc.txt.
On Windows it asks the OS not to idle-sleep while it runs."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

if os.name == 'nt':
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

t = time.time()
with open(os.path.join(HERE, 'log_posthoc.txt'), 'a') as log:
    log.write(f'=== posthoc start {time.ctime()} python {sys.executable} ===\n'); log.flush()
    rc = subprocess.call([sys.executable, '-u', os.path.join(HERE, 'posthoc_replay.py')] + sys.argv[1:],
                         stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
    log.write(f'=== posthoc end {time.ctime()} rc={rc} wall {time.time() - t:.0f} s ===\n')
sys.exit(rc)
