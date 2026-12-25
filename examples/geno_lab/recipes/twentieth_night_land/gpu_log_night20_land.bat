@echo off
rem THE TWENTIETH NIGHT's GPU, EVERY FIVE MINUTES (started by run_night20_land.bat): a line a sample, each written by an
rem nvidia-smi that exits - the one that loops (-l 300 -f) holds its lines in a buffer and loses them all when it is
rem stopped (the tenth night's finding). It stops once run_night20_land.bat writes night20_land_gpu_log.stop, not when no
rem trainer runs: the queue starts a run again that a fault ended.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu
set QUERY=%QUERY%,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > night20_land_gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> night20_land_gpu_log.csv 2>&1
if not exist night20_land_gpu_log.stop goto again
exit /b 0
