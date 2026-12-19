@echo off
rem D21's ABLATIONS ON THE LAPTOP (robotgpu_plan.md v8, the journal, Dec 19 07:30): the thirteenth night's run 2 - G1
rem passed - changed in one thing each, to round 432, one after another, each with the CPU to itself:
rem
rem     d21\01_g1_own_pose          commanded from the body's own pose (D21's form; its bar G1's)
rem     d21\02_g1_pose              commanded from the ranges' middle (a reading)
rem     d21\03_g1_tracker_seed_2    the tracker's form at seed 2 (the noise bar)
rem
rem Recipes: examples\geno_lab\recipes\dynaflow_d21. Started by the session once the night's batch has ended; the queue
rem gives up at 2 hours, each run stops at its round 432 or its hour.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0
echo === D21's ablations: %DATE% %TIME% === >> d21\queue_console.txt
"%~dp0geno_trainer_d21.exe" --queue=d21 --hours=2.0 >> d21\queue_console.txt 2>&1
echo D21's ablations over: %DATE% %TIME% >> d21\queue_console.txt
exit /b 0
