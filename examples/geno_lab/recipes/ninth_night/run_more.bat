@echo off
rem OBSOLETE (Dec 6, Simon: every night starts from scratch - no start_from; robotgpu_plan.md V64).
rem THE NINTH NIGHT's CONTINUATION (Dec 6): waits for the night to be over - run_ninth.bat's last line, "The ninth
rem night is over", in runs\queue_console.txt - then, if the night left its flow (runs\01_lafan_flow\flow.znet), runs
rem the continuation's dry run, and the continuation itself if the dry run finished: more\02_lafan_flow_more, by a
rem queue of its own (its trainer's console in more\02_lafan_flow_more\console.txt), so that the night's queue and its
rem deadline never touch it. A dry run that does not finish skips it. Beside this file: run_ninth.bat's bench, and
rem more\. Everything it says goes to more\more_console.txt.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

echo === Waiting for the night to be over: %DATE% %TIME% === >> more\more_console.txt
:wait
findstr /C:"The ninth night is over" runs\queue_console.txt >nul 2>&1
if not errorlevel 1 goto night_over
rem A minute's wait that needs no console (`timeout` refuses to run without one): ping's one-second pauses.
ping -n 61 127.0.0.1 >nul
goto wait

:night_over
echo === The night is over: %DATE% %TIME% === >> more\more_console.txt
if not exist runs\01_lafan_flow\flow.znet (
    echo The night left no flow in runs\01_lafan_flow\flow.znet: the continuation skipped. >> more\more_console.txt
    exit /b 1
)

rem The trainer named by this file's own folder: a shell that never looks for programs in the current folder
rem (NoDefaultCurrentDirectoryInExePath) finds it all the same.
echo === The continuation's dry run: %DATE% %TIME% === >> more\more_console.txt
"%~dp0geno_trainer.exe" --queue=more --dry-run >> more\more_console.txt 2>&1
if errorlevel 1 (
    echo The continuation's dry run did not finish, more\dry_run_queue.txt: skipped. >> more\more_console.txt
    exit /b 1
)

echo === The continuation: %DATE% %TIME% === >> more\more_console.txt
nvidia-smi > more\gpu_before.txt 2>&1
"%~dp0geno_trainer.exe" --queue=more --hours=5 >> more\more_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > more\gpu_after.txt 2>&1
echo The continuation is over: %DATE% %TIME% >> more\more_console.txt
exit /b 0
