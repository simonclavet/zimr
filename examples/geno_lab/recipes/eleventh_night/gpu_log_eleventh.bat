@echo off
rem THE ELEVENTH NIGHT's GPU, EVERY FIVE MINUTES WHILE ITS TRAINERS RUN (started by run_eleventh.bat): a line a sample,
rem each written by an nvidia-smi that exits - the one that loops (-l 300 -f) holds its lines in a buffer and loses
rem them all when it is stopped (the tenth night's finding). It stops itself once no geno_trainer runs, after one last
rem line. The tenth night's log found the GPU held by its software power cap (0x4) at about 24 W in 42 of 51 samples,
rem its updates 1.56 times slower than when the cap lifted: this log says whether tonight's are.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > night11_gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> night11_gpu_log.csv 2>&1
tasklist /fi "imagename eq geno_trainer*" 2>nul | find /i "geno_trainer" > nul
if not errorlevel 1 goto again
exit /b 0
