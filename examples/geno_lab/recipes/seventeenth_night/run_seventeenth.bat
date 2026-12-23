@echo off
rem THE SEVENTEENTH NIGHT ON THE LAPTOP (Dec 22, about 23:00; robotgpu_plan.md v10), launched only on Simon's "go":
rem ONE CHARACTER, STEERED, IN TWO RUNS, UNTIL 07:00 ON DEC 23 - "we will train dynaflow+ on a motion matching character
rem that can run around and volontarily go lie down on the floor" (Simon, Dec 22). The queue's hours are what is left to
rem 07:00 (:hours_left); at its deadline the trainer saves and ends.
rem
rem     night17_steered\01_follow        from nothing: he learns to follow; 1,440 rounds, about fifty minutes
rem     night17_steered\02_steered       on its policy, to the morning: nobody is put back for having strayed
rem
rem Recipes and README, the bars in it: examples\geno_lab\recipes\seventeenth_night. The trainer: geno_trainer_n17.exe,
rem ReleaseFast (-Dtrainer-fast=true), the recipes dry-run on it. The takes its stream plays: lafan_stream, beside the
rem night's folder. The GPU's state every five minutes beside it (night17_gpu_log.csv). Plugged in, THE LID OPEN.
rem Windows Update is not paused tonight.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist geno_trainer_n17.exe (
    echo The trainer geno_trainer_n17.exe is not beside this file.
    exit /b 1
)
if not exist night17_steered\01_follow\run.zon (
    echo The recipe night17_steered\01_follow\run.zon is missing.
    exit /b 1
)
if not exist night17_steered\02_steered\run.zon (
    echo The recipe night17_steered\02_steered\run.zon is missing.
    exit /b 1
)

if not exist lafan_stream\motions.zon (
    echo The stream's takes lafan_stream\motions.zon are missing.
    exit /b 1
)

echo %DATE% %TIME% > night17_machine.txt
nvidia-smi > night17_gpu_before.txt 2>&1
if exist night17_gpu_log.stop del night17_gpu_log.stop
start "night17_gpu_log" /min cmd /c gpu_log_seventeenth.bat

call :hours_left 12 2026 12 23 7
echo === One character, steered, %RUN_HOURS% h at most: %DATE% %TIME% === >> night17_steered\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n17.exe" --queue=night17_steered --hours=%RUN_HOURS% >> night17_steered\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night17_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night17_steered\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night17_gpu_log.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
