@echo off
rem THE FIFTEENTH NIGHT ON THE LAPTOP (Dec 20, about 22:00; robotgpu_plan.md v9, 4.5 and D28 - Simon: "Yes, run the
rem ladder tonight"). Four queues, one after another, each run with the CPU to itself (every run here is CPU-bound) -
rem the get-up run FIRST (Simon: "(a) Get-up first", relayed by the PM), so that a night cut short still holds it:
rem UNTIL 07:00 ON DEC 21 (Simon: "Make it run until 7am tomorrow. Keep it running if there is time left"): each
rem queue's hours capped by the time left to 07:00, worked out when its turn comes (:hours_left) - at its deadline
rem the running trainer saves and ends - and a queue whose turn comes after 07:00 starts nothing.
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

call :hours_left 4.5 2026 12 21 7
echo === Run 3, get-ups from noise, first, %RUN_HOURS% h at most: %DATE% %TIME% === >> night15_getup\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n15.exe" --queue=night15_getup --hours=%RUN_HOURS% >> night15_getup\queue_console.txt 2>&1
call :hours_left 1.5 2026 12 21 7
echo === D27's side check, %RUN_HOURS% h at most: %DATE% %TIME% === >> night15_side\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n15.exe" --queue=night15_side --hours=%RUN_HOURS% >> night15_side\queue_console.txt 2>&1
call :hours_left 4.5 2026 12 21 7
echo === Rung 1, the form's control, %RUN_HOURS% h at most: %DATE% %TIME% === >> night15_control\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n15.exe" --queue=night15_control --hours=%RUN_HOURS% >> night15_control\queue_console.txt 2>&1
call :hours_left 4.5 2026 12 21 7
echo === Rung 2, the filter off, %RUN_HOURS% h at most: %DATE% %TIME% === >> night15_filter\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n15.exe" --queue=night15_filter --hours=%RUN_HOURS% >> night15_filter\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night15_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night15_filter\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night15_gpu_log.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
