@echo off
REM Mushroom-body odor-reward learning on the GPU. Log: experiments\flybrain\results\mb_run.log
REM Run 1: neuromod_lr 0.02 (10x bioneuron default), real vs shuffled PN->KC wiring, 8 seeds
REM Run 2: bioneuron default neuromod_lr 0.002, same protocol
cd /d "%~dp0..\.."
if not exist "experiments\flybrain\results" mkdir "experiments\flybrain\results"
set PY=D:\Projects\itsAlive\env\python.exe
set LOG=experiments\flybrain\results\mb_run.log
echo started %date% %time% > %LOG%
"%PY%" -u experiments\flybrain\mb_learning.py --seeds 8 --n_train 10 --n_test 2 --neuromod_lr 0.02 --tag lr0.02 >> %LOG% 2>&1
"%PY%" -u experiments\flybrain\mb_learning.py --seeds 8 --n_train 10 --n_test 2 --tag lr_default >> %LOG% 2>&1
echo finished %date% %time% exit=%errorlevel% >> %LOG%
type %LOG%
pause
