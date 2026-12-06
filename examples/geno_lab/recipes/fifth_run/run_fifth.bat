@echo off
rem THE FIFTH RUN: the machine described, every run's dry run, then the five runs of six hours one after another and
rem their report, then the profile - run 2's rounds, every dispatch timed - and its report, and the results packed
rem (pack_results.bat). The runs are the folders of runs\, each holding its run.zon; the queue trains them in the order
rem of their names. Started again after an interruption, the finished runs are skipped and the interrupted one carries
rem on from its last save.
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
echo === The five runs: six hours each, one after another ===
rem Each run stops itself after six hours and is judged once more at its end; the queue's hour and a half beyond the
rem thirty is those last judgements and the runs' starts, so that the last run is not cut short.
nvidia-smi > runs\gpu_before.txt 2>&1
geno_trainer.exe --queue=runs --hours=31.5
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER > runs\gpu_after.txt 2>&1

echo.
echo === The report: every run against 01_control ===
geno_trainer.exe --report=runs --control=01_control

echo.
echo === The profile: 30 rounds of 02_plans, every dispatch timed, a few minutes ===
rem After the runs, so that nothing of it can delay them; whatever becomes of it, the results are packed.
geno_trainer.exe --queue=profile --hours=1
geno_trainer.exe --report=profile --control=02_plans

echo.
call pack_results.bat
echo The fifth run is over: send results.zip.
pause
exit /b 0

:dry_runs_failed
echo.
echo A dry run did not finish, so the runs were not started.
echo The verdicts are in runs\dry_run_queue.txt, each run's reason in its dry_run_console.txt.
call pack_results.bat
pause
exit /b 1
