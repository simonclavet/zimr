@echo off
rem THE EIGHTEENTH NIGHT ON THE LAPTOP (Dec 23, 23:00; robotgpu_plan.md 4.25), ten hours, on Simon's word: "We run a 10h
rem training at 23:00" (Dec 23). HE FOLLOWS WHAT IS IMAGINED FOR HIM, in two runs, until 09:00 on Dec 24. The queue's
rem hours are what is left to 09:00 (:hours_left); at its deadline the trainer saves and ends.
rem
rem     night18_imagined\01_follow       from nothing: he learns to follow; 1,440 rounds, about fifty minutes
rem     night18_imagined\02_steered      on its policy, to the morning: nobody is put back for having strayed
rem
rem Beside him, on what he leaves free of the card, three imaginers are taught for the morning
rem (imaginers_eighteenth.bat).
rem
rem Recipes and README, the bars in it: examples\geno_lab\recipes\eighteenth_night. The trainer: geno_trainer_n18.exe,
rem ReleaseFast (-Dtrainer-fast=true), the recipes dry-run on it. The network that leads half of the characters:
rem night18_imagined\imaginer.znet. The takes the stream plays: lafan_stream_dances, beside the night's folder. The
rem GPU's state every five minutes beside it (night18_gpu_log.csv). Plugged in, THE LID OPEN.
rem STARTED THROUGH EXPLORER (a double click, or explorer.exe and this file's path): from another program's shell
rem the two `start` lines below say nothing and start nothing (Dec 23), and only the follower would run.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

for %%f in (
    geno_trainer_n18.exe
    night18_imagined\imaginer.znet
    night18_imagined\01_follow\run.zon
    night18_imagined\02_steered\run.zon
    lafan_stream_dances\motions.zon
    imaginer_trainer_n18.exe
    imaginers_eighteenth.bat
    night18_imaginers\01_precise\imaginer.zon
    night18_imaginers\02_long\imaginer.zon
    night18_imaginers\03_small\imaginer.zon
    n43_from_nothing\02_steered\answers.znet
    i2\01_imaginer\imaginer.znet
) do if not exist %%f (
    echo %%f is not beside this file.
    exit /b 1
)

echo %DATE% %TIME% > night18_machine.txt
nvidia-smi > night18_gpu_before.txt 2>&1
if exist night18_gpu_log.stop del night18_gpu_log.stop
start "night18_gpu_log" /min cmd /c gpu_log_eighteenth.bat
start "night18_imaginers" /min /belownormal cmd /c imaginers_eighteenth.bat

call :hours_left 12 2026 12 24 9
echo === He follows what is imagined for him, %RUN_HOURS% h at most: %DATE% %TIME% === >> night18_imagined\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n18.exe" --queue=night18_imagined --hours=%RUN_HOURS% >> night18_imagined\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night18_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night18_imagined\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night18_gpu_log.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
