@echo off
rem THE GPU IN THE TWENTY-FIRST NIGHT's LAST TWO HOURS, EVERY FIVE MINUTES (started by run_night21_steps.bat): a line a
rem sample, each written by an nvidia-smi that exits - the one that loops (-l 300 -f) holds its lines in a buffer and
rem loses them all when it is stopped (the tenth night's finding). It stops once run_night21_steps.bat writes
rem night21_steps_gpu_log.stop, not when no trainer runs: the queue starts a run again that a fault ended.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu
set QUERY=%QUERY%,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > night21_steps_gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> night21_steps_gpu_log.csv 2>&1
if not exist night21_steps_gpu_log.stop goto again
exit /b 0
