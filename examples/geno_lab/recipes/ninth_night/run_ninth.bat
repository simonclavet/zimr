@echo off
rem THE NINTH NIGHT, ON THE LAPTOP (Dec 6): the chunk flow alone on LAFAN1's walks, runs, dances and get-ups, some
rem seven and a half hours by its update count - runs\01_lafan_flow\run.zon, the recipe ninth_night\01_lafan_flow.zon.
rem Beside this file: geno_trainer.exe (the trainer of Dec 6, with E8 and K3), lafan\ (the fourteen takes) and runs\.
rem The queue trains the run, keeps everything the trainer says in runs\01_lafan_flow\console.txt, starts a run that
rem failed for the machine's sake again a minute later - three times at most, from its last save - and at its deadline
rem asks the trainer to save and stop. The deadline is eleven hours, a guard against a hang alone: a flow phase still
rem training at it is ended before it writes a rollout, and the run's own count ends it well before. Should the queue
rem itself end with an error, this file starts it again, twice at most: the run carries on from its last save. The
rem trainer keeps the computer awake while it runs: the laptop stays plugged in, its lid open.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    pause
    exit /b 1
)
if not exist runs\01_lafan_flow\run.zon (
    echo The run's recipe is not in runs\01_lafan_flow\run.zon.
    pause
    exit /b 1
)

echo %DATE% %TIME% > runs\machine.txt
ver >> runs\machine.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >> runs\machine.txt 2>&1
nvidia-smi > runs\gpu_before.txt 2>&1

rem The trainer named by this file's own folder: a shell that never looks for programs in the current folder
rem (NoDefaultCurrentDirectoryInExePath) finds it all the same.
set attempt=1
:queue
echo === The queue, attempt %attempt%: %DATE% %TIME% ===
echo === The queue, attempt %attempt%: %DATE% %TIME% === >> runs\queue_console.txt
"%~dp0geno_trainer.exe" --queue=runs --hours=11 >> runs\queue_console.txt 2>&1
if not errorlevel 1 goto done
if %attempt% geq 3 goto done
set /a attempt+=1
goto queue

:done
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > runs\gpu_after.txt 2>&1
echo The ninth night is over: %DATE% %TIME%
echo The ninth night is over: %DATE% %TIME% >> runs\queue_console.txt
exit /b 0
