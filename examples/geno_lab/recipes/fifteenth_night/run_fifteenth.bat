@echo off
rem THE FIFTEENTH NIGHT ON THE LAPTOP (Dec 20, about 22:00; robotgpu_plan.md v9, 4.5 and D28 - Simon: "Yes, run the
rem ladder tonight"). Four queues, one after another, each run with the CPU to itself (every run here is CPU-bound) -
rem the get-up run FIRST (Simon: "(a) Get-up first", relayed by the PM), so that a night cut short still holds it:
rem
rem     night15_getup\03_getup_database            run 3: get-ups from noise (4.8), the control's form, 3 hours
rem     night15_side\00_side_own_pose_filter_off   D27's side check: the own pose, the filter off, to round 432
rem     night15_control\01_control_ranges_middle    rung 1: the ranges' middle with the deviation end, 3 hours
rem     night15_filter\02_filter_off                rung 2: rung 1 with the decision filter off, 3 hours
rem
rem Recipes: examples\geno_lab\recipes\fifteenth_night (README.md); the trainer Dec 20's (geno_trainer_n15.exe), every
rem recipe dry-run on it. Each queue gives up at its hours - a run's judging comes on top of its training hours; the
rem GPU's state every five minutes beside them (night15_gpu_log.csv). Plugged in, THE LID OPEN. Windows Update is not
rem paused tonight.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist geno_trainer_n15.exe (
    echo The trainer geno_trainer_n15.exe is not beside this file.
    exit /b 1
)
set RUNS=night15_getup\03_getup_database night15_side\00_side_own_pose_filter_off
set RUNS=%RUNS% night15_control\01_control_ranges_middle night15_filter\02_filter_off
for %%r in (%RUNS%) do (
    if not exist %%r\run.zon (
        echo The recipe %%r\run.zon is missing.
        exit /b 1
    )
)

echo %DATE% %TIME% > night15_machine.txt
nvidia-smi > night15_gpu_before.txt 2>&1
if exist night15_gpu_log.stop del night15_gpu_log.stop
start "night15_gpu_log" /min cmd /c gpu_log_fifteenth.bat

echo === Run 3, get-ups from noise, first: %DATE% %TIME% === >> night15_getup\queue_console.txt
"%~dp0geno_trainer_n15.exe" --queue=night15_getup --hours=4.5 >> night15_getup\queue_console.txt 2>&1
echo === D27's side check: %DATE% %TIME% === >> night15_side\queue_console.txt
"%~dp0geno_trainer_n15.exe" --queue=night15_side --hours=1.5 >> night15_side\queue_console.txt 2>&1
echo === Rung 1, the form's control: %DATE% %TIME% === >> night15_control\queue_console.txt
"%~dp0geno_trainer_n15.exe" --queue=night15_control --hours=4.5 >> night15_control\queue_console.txt 2>&1
echo === Rung 2, the filter off: %DATE% %TIME% === >> night15_filter\queue_console.txt
"%~dp0geno_trainer_n15.exe" --queue=night15_filter --hours=4.5 >> night15_filter\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night15_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night15_filter\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night15_gpu_log.stop
exit /b 0
