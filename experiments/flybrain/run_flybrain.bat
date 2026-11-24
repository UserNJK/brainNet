@echo off
REM Full-brain sugar->MN9 replication on the GPU. Log: experiments\flybrain\results\run.log
cd /d "%~dp0..\.."
if not exist "experiments\flybrain\results" mkdir "experiments\flybrain\results"
echo started %date% %time% > "experiments\flybrain\results\run.log"
"D:\Projects\itsAlive\env\python.exe" -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())" >> "experiments\flybrain\results\run.log" 2>&1
"D:\Projects\itsAlive\env\python.exe" -u "experiments\flybrain\flybrain_replicate.py" --trials 30 >> "experiments\flybrain\results\run.log" 2>&1
echo finished %date% %time% exit=%errorlevel% >> "experiments\flybrain\results\run.log"
type "experiments\flybrain\results\run.log"
pause
