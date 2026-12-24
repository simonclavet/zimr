@echo off
rem THE GPU's STATE EVERY FIVE MINUTES, FROM 09:00 TO NOON (started by run_eighteenth_to_noon.bat; gpu_log_eighteenth.bat
rem is the night's): a line a sample, until night18_to_noon.stop is there.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu
set QUERY=%QUERY%,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > night18_to_noon_gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> night18_to_noon_gpu_log.csv 2>&1
if not exist night18_to_noon.stop goto again
exit /b 0
