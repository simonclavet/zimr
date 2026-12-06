@echo off
rem THE PROJECTION's BENCH: the machine described, every run's dry run, then the three runs of two and a half hours one
rem after another and their report, and the results packed (pack_results.bat). The runs are the folders of runs\, each
rem holding its run.zon; the queue trains them in the order of their names. Started again after an interruption, the
rem finished runs are skipped and the interrupted one carries on from its last save.
setlocal
cd /d "%~dp0"
rem The validation layer off, for the dry runs and the runs alike: installed, it would check every call and slow the
rem training several times over.
set ZIMR_VK_VALIDATE=0

echo === The machine ===
echo %DATE% %TIME% > runs\machine.txt
ver >> runs\machine.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> runs\machine.txt 2>&1
type runs\machine.txt

echo.
echo === The dry runs: every recipe at its smallest, a few minutes each ===
geno_trainer.exe --queue=runs --dry-run
if errorlevel 1 goto dry_runs_failed

echo.
echo === The three runs: two and a half hours each, one after another ===
rem Each run stops itself after its two and a half hours and is judged once more at its end; the queue's half hour
rem beyond the seven and a half is those judgements and the runs' starts, so that the last run is not cut short.
nvidia-smi > runs\gpu_before.txt 2>&1
geno_trainer.exe --queue=runs --hours=8
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER > runs\gpu_after.txt 2>&1

echo.
echo === The report: every run against 01_change, the world model that says the change ===
geno_trainer.exe --report=runs --control=01_change

echo.
call pack_results.bat
echo The bench is over: send results.zip.
pause
exit /b 0

:dry_runs_failed
echo.
echo A dry run did not finish, so the runs were not started.
echo The verdicts are in runs\dry_run_queue.txt, each run's reason in its dry_run_console.txt.
call pack_results.bat
pause
exit /b 1
