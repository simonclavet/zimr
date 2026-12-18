@echo off
rem THE THIRTEENTH NIGHT's GPU, EVERY FIVE MINUTES (started by run_thirteenth.bat): a line a sample, each written by an
rem nvidia-smi that exits - the one that loops (-l 300 -f) holds its lines in a buffer and loses them all when it is
rem stopped (the tenth night's finding). It stops once run_thirteenth.bat writes night13_gpu_log.stop - not when no
rem trainer runs, as the twelfth night's did: tonight one trainer hands over to the other between runs 1 and 2. The
rem twelfth night's log found the GPU held by its software power cap (0x4) at about 24 W in 68% of its samples.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > night13_gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> night13_gpu_log.csv 2>&1
if not exist night13_gpu_log.stop goto again
exit /b 0
