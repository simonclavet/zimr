@echo off
rem THE SEARCH ON THE TRUE PHYSICS (P0): every run's dry run, then the four runs of p0\ one after another, and their
rem report against the first. The runs are the folders of p0\, each holding its run.zon; the queue trains them in the
rem order of their names. Started again after an interruption, the finished runs are skipped and the interrupted one
rem carries on from its last save.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it would check every call and slow the training several times over.
set ZIMR_VK_VALIDATE=0

echo === The dry runs: every recipe at its smallest, a minute or two each ===
geno_trainer.exe --queue=p0 --dry-run
if errorlevel 1 goto dry_runs_failed

echo.
echo === The four runs: about 20 minutes each ===
geno_trainer.exe --queue=p0 --hours=2

echo.
echo === The report: every point against 01_c16_r1_h8 ===
geno_trainer.exe --report=p0 --control=01_c16_r1_h8
goto done

:dry_runs_failed
echo.
echo A dry run did not finish: its console (dry_run_console.txt in its folder) says why. Nothing was trained.

:done
pause
