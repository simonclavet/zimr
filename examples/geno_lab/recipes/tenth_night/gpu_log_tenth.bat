@echo off
rem THE TENTH NIGHT's GPU, EVERY FIVE MINUTES WHILE ITS TRAINERS RUN (started beside the night, Dec 8 23:20, in place of
rem run_tenth.bat's own logger): a line a sample, each written by an nvidia-smi that exits. The one that loops
rem (-l 300 -f) holds its lines in a buffer and loses them all when it is stopped - seen: 0 bytes after six samples,
rem and 0 after a forced stop. This one stops itself once no geno_trainer runs, after one last line.
setlocal
cd /d "%~dp0"
set QUERY=--query-gpu=timestamp,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used,clocks_event_reasons.active
nvidia-smi %QUERY% --format=csv > tenth_night\gpu_log.csv 2>&1
:again
timeout /t 300 /nobreak > nul
nvidia-smi %QUERY% --format=csv,noheader >> tenth_night\gpu_log.csv 2>&1
tasklist /fi "imagename eq geno_trainer*" 2>nul | find /i "geno_trainer" > nul
if not errorlevel 1 goto again
exit /b 0
