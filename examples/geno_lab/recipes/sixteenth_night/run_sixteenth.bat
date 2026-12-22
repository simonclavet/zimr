@echo off
rem THE SIXTEENTH NIGHT ON THE LAPTOP (Dec 21, about 21:30; robotgpu_plan.md v9, 4.11), launched only on Simon's "go":
rem ONE RUN, ONE POLICY, UNTIL 07:00 ON DEC 22 - "train tonight one very powerfull dynaflow+ model that can both get up
rem from falls, resist perturbations, dance randomly when we toggle a checkbox, and walk in a desired direction when we
rem use wasd or left stick on a controler" (Simon, Dec 21). Its hours are what is left to 07:00 (:hours_left); at its
rem deadline the trainer saves and ends.
rem
rem     night16_one\01_one_policy       orders (a style, a path), walks and runs, dances, falls and get-ups, pushes
rem
rem It takes the place of 4.10's three runs (night16_pushed, night16_rise, night16_getups), which never ran. Recipe and
rem README: examples\geno_lab\recipes\sixteenth_night. The trainer: geno_trainer_n16_one.exe, ReleaseFast
rem (-Dtrainer-fast=true), the recipe dry-run on it. The GPU's state every five minutes beside it
rem (night16_gpu_log.csv). Plugged in, THE LID OPEN. Windows Update is not paused tonight.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist geno_trainer_n16_one.exe (
    echo The trainer geno_trainer_n16_one.exe is not beside this file.
    exit /b 1
)
if not exist night16_one\01_one_policy\run.zon (
    echo The recipe night16_one\01_one_policy\run.zon is missing.
    exit /b 1
)

echo %DATE% %TIME% > night16_machine.txt
nvidia-smi > night16_gpu_before.txt 2>&1
if exist night16_gpu_log.stop del night16_gpu_log.stop
start "night16_gpu_log" /min cmd /c gpu_log_sixteenth.bat

call :hours_left 12 2026 12 22 7
echo === One policy, %RUN_HOURS% h at most: %DATE% %TIME% === >> night16_one\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n16_one.exe" --queue=night16_one --hours=%RUN_HOURS% >> night16_one\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night16_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night16_one\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night16_gpu_log.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
