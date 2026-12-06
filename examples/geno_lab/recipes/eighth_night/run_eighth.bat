@echo off
rem THE EIGHTH NIGHT: the machine described, every run's dry run, then the four runs one after another - six hours,
rem fourteen, seven, and five and a half - and their report, and the results packed (pack_results.bat). The runs are
rem the folders of runs\, each holding its run.zon; the queue trains them in the order of their names. Every run reads
rem the get-up database's takes from getups\ beside this file, and runs 2 and 3 start from the seventh night's tracker
rem in seventh\. Started again after an interruption, the finished runs are skipped and the interrupted one carries on
rem from its last save.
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
if not exist seventh\tracker.znet (
    echo The seventh night's tracker is not in seventh\ beside this file: copy runs\01_everything\tracker.znet from
    echo the seventh night's folder into seventh\ - see README.txt.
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
rem A dry run that does not finish leaves its verdict and reason in runs\, and the night goes on all the same: a run
rem refused at its start costs its minutes, and the queue goes on to the next.
geno_trainer.exe --queue=runs --dry-run
if errorlevel 1 (
    echo.
    echo A dry run did not finish: its verdict is in runs\dry_run_queue.txt, its reason in its dry_run_console.txt.
    echo The runs start all the same.
)

echo.
echo === The four runs: six hours, fourteen, seven, and five and a half, one after another ===
rem Each run stops itself after its hours - run 1's flow six, run 2's tracker fourteen after the flow's file is read
rem and probed, run 3's seven, run 4's flow five and a half - and a tracker is judged once more at its end; the queue's
rem hours beyond the 32.5 are the flows' probes, the judgements and the runs' starts, so that the last run is not cut
rem short.
nvidia-smi > runs\gpu_before.txt 2>&1
geno_trainer.exe --queue=runs --hours=35
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > runs\gpu_after.txt 2>&1

echo.
echo === The report: every run against 03_mocap_getups, the tracker without live get-ups ===
geno_trainer.exe --report=runs --control=03_mocap_getups

echo.
call pack_results.bat
echo The eighth night is over: send results.zip.
pause
exit /b 0
