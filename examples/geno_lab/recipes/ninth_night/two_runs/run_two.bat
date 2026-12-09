@echo off
rem THE NINTH NIGHT's TWO RUNS, ON THE LAPTOP (Dec 6; Simon: "2 big 4hour runs during the night. One that is as simple
rem as possible, and one that has everything"): night2\01_simple - the reference's frame-latent flow - then
rem night2\02_everything - the chunk code's improved mean flow, then the tracker from nothing with the planners, live
rem get-ups and a student. Each from scratch (robotgpu_plan.md V64), each sized to end inside its four hours; their dry
rem runs were made before the launch. Beside this file: geno_trainer.exe (the trainer of Dec 6, with E8 and K3),
rem lafan\ (the fourteen takes) and night2\.
rem The queue trains the runs in the order of their names, keeps everything each trainer says in its run's console.txt,
rem starts a run that failed for the machine's sake again a minute later - three times at most, from its last save -
rem and at its deadline - ten hours, a guard - asks the running trainer to save and stop: only a tracker reads that
rem (a flow phase does not, E14), and the runs are sized so that no flow phase meets it. Should the queue
rem itself end with an error, this file
rem starts it again, twice at most. The trainer keeps the computer awake while it runs: plugged in, the lid open.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    pause
    exit /b 1
)
if not exist night2\01_simple\run.zon (
    echo The runs' recipes are not in night2\.
    pause
    exit /b 1
)

echo %DATE% %TIME% > night2\machine.txt
ver >> night2\machine.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> night2\machine.txt 2>&1
nvidia-smi > night2\gpu_before.txt 2>&1

rem The trainer named by this file's own folder: a shell that never looks for programs in the current folder
rem (NoDefaultCurrentDirectoryInExePath) finds it all the same.
set attempt=1
:queue
echo === The queue, attempt %attempt%: %DATE% %TIME% ===
echo === The queue, attempt %attempt%: %DATE% %TIME% === >> night2\queue_console.txt
"%~dp0geno_trainer.exe" --queue=night2 --hours=10 >> night2\queue_console.txt 2>&1
if not errorlevel 1 goto done
if %attempt% geq 3 goto done
set /a attempt+=1
goto queue

:done
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night2\gpu_after.txt 2>&1
echo The ninth night's two runs are over: %DATE% %TIME%
echo The ninth night's two runs are over: %DATE% %TIME% >> night2\queue_console.txt
exit /b 0
