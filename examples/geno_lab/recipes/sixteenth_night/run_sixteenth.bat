@echo off
rem THE SIXTEENTH NIGHT ON THE LAPTOP (Dec 21, about 22:00; robotgpu_plan.md v9, 4.10 - PROPOSED, launched only on
rem Simon's "go"). Three queues, one after another, each run with the CPU to itself - the fifteenth night's control
rem (N15-1) with one change each, the pushed control FIRST (Simon, Dec 21: push reactions), so that a night cut short
rem still holds it; UNTIL 07:00 ON DEC 22: each queue's hours capped by the time left to 07:00, worked out when its
rem turn comes (:hours_left) - at its deadline the running trainer saves and ends - and a queue whose turn comes after
rem 07:00 starts nothing.
rem
rem     night16_pushed\01_pushed_control                run 1: N15-1 trained with the foundation's pushes, 3 hours
rem     night16_both\02_pushed_minute_and_getups         run 2: the pushes and the get-up database, 3 hours
rem     night16_getups\03_minute_and_getups              run 3: the get-up database beside the minute, what is left
rem
rem Recipes: examples\geno_lab\recipes\sixteenth_night (README.md); the trainer Dec 21's (geno_trainer_n16.exe), every
rem recipe dry-run on it. Each queue gives up at its hours - a run's judging comes on top of its training hours; the
rem GPU's state every five minutes beside them (night16_gpu_log.csv). Plugged in, THE LID OPEN. Windows Update is not
rem paused tonight.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist geno_trainer_n16.exe (
    echo The trainer geno_trainer_n16.exe is not beside this file.
    exit /b 1
)
set RUNS=night16_pushed\01_pushed_control night16_both\02_pushed_minute_and_getups night16_getups\03_minute_and_getups
for %%r in (%RUNS%) do (
    if not exist %%r\run.zon (
        echo The recipe %%r\run.zon is missing.
        exit /b 1
    )
)

echo %DATE% %TIME% > night16_machine.txt
nvidia-smi > night16_gpu_before.txt 2>&1
if exist night16_gpu_log.stop del night16_gpu_log.stop
start "night16_gpu_log" /min cmd /c gpu_log_sixteenth.bat

call :hours_left 3.7 2026 12 22 7
echo === Run 1, the pushed control, %RUN_HOURS% h at most: %DATE% %TIME% === >> night16_pushed\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n16.exe" --queue=night16_pushed --hours=%RUN_HOURS% >> night16_pushed\queue_console.txt 2>&1
call :hours_left 3.7 2026 12 22 7
echo === Run 2, the pushes and the get-ups, %RUN_HOURS% h at most: %DATE% %TIME% === >> night16_both\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n16.exe" --queue=night16_both --hours=%RUN_HOURS% >> night16_both\queue_console.txt 2>&1
call :hours_left 3.7 2026 12 22 7
echo === Run 3, the minute and the get-ups, %RUN_HOURS% h at most: %DATE% %TIME% === >> night16_getups\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n16.exe" --queue=night16_getups --hours=%RUN_HOURS% >> night16_getups\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night16_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night16_getups\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night16_gpu_log.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
