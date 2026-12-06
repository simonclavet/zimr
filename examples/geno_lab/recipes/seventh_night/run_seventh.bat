@echo off
rem THE SEVENTH NIGHT: the machine described, every run's dry run, then the three runs one after another - eight hours,
rem then three and three - and their report, and the results packed (pack_results.bat). The runs are the folders of
rem runs\, each holding its run.zon; the queue trains them in the order of their names. Every run reads the get-up
rem database's takes from getups\ beside this file. Started again after an interruption, the finished runs are skipped
rem and the interrupted one carries on from its last save.
setlocal
cd /d "%~dp0"
rem The validation layer off, for the dry runs and the runs alike: installed, it would check every call and slow the
rem training several times over.
set ZIMR_VK_VALIDATE=0

if not exist getups\fallAndGetUp3_subject1.bvh (
    echo The get-up database's takes are not in getups\ beside this file: see README.txt.
    pause
    exit /b 1
)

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
echo === The three runs: eight hours, then three and three, one after another ===
rem Each run stops itself after its hours - run 1's flow three and its tracker five, run 2's tracker three after its
rem flow's probes, run 3's three - and a tracker is judged once more at its end; the queue's two hours beyond the
rem fourteen are those judgements, the probes and the runs' starts, so that the last run is not cut short.
nvidia-smi > runs\gpu_before.txt 2>&1
geno_trainer.exe --queue=runs --hours=16
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > runs\gpu_after.txt 2>&1

echo.
echo === The report: every run against 03_mocap_getups, the motion capture's get-ups ===
geno_trainer.exe --report=runs --control=03_mocap_getups

echo.
call pack_results.bat
echo The seventh night is over: send results.zip.
pause
exit /b 0

:dry_runs_failed
echo.
echo A dry run did not finish, so the runs were not started.
echo The verdicts are in runs\dry_run_queue.txt, each run's reason in its dry_run_console.txt.
call pack_results.bat
pause
exit /b 1
