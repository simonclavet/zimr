@echo off
rem THE THIRD NIGHT: the machine described, every run's dry run, then the night's queue for 12 hours and its report,
rem then the profile - run 1's rounds, every dispatch timed - and its report, and the results packed
rem (pack_results.bat). The runs are the folders of night\, each holding its run.zon; the queue trains them in the
rem order of their names. Started again after an interruption, the finished runs are skipped and the interrupted one
rem carries on from its last save.
setlocal
cd /d "%~dp0"
rem The validation layer off, for the dry runs and the night alike: installed, it would check every call and slow
rem the training several times over.
set ZIMR_VK_VALIDATE=0

echo === The machine ===
echo %DATE% %TIME% > night\machine.txt
ver >> night\machine.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> night\machine.txt 2>&1
type night\machine.txt

echo.
echo === The dry runs: every recipe at its smallest, a minute or two each ===
geno_trainer.exe --queue=night --dry-run
if errorlevel 1 goto dry_runs_failed

echo.
echo === The night: 12 hours, one run after another ===
nvidia-smi > night\gpu_before.txt 2>&1
geno_trainer.exe --queue=night --hours=12
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER > night\gpu_after.txt 2>&1

echo.
echo === The report: every run against 01_foundation ===
geno_trainer.exe --report=night --control=01_foundation

echo.
echo === The profile: 30 rounds of 01_foundation, every dispatch timed, about 3 minutes ===
rem After the night, so that nothing of it can delay the night; whatever becomes of it, the results are packed.
geno_trainer.exe --queue=profile --hours=1
geno_trainer.exe --report=profile --control=01_foundation

echo.
call pack_results.bat
echo The night is over: send results.zip.
pause
exit /b 0

:dry_runs_failed
echo.
echo A dry run did not finish, so the night was not started.
echo The verdicts are in night\dry_run_queue.txt, each run's reason in its dry_run_console.txt.
call pack_results.bat
pause
exit /b 1
