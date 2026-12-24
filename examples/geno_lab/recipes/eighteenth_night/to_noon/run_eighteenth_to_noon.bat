@echo off
rem THE EIGHTEENTH NIGHT GOES ON TO NOON (Dec 24; robotgpu_plan.md 4.26), on Simon's word: "If there is a chance that
rem the result can be better, keep it running until noon". Started during the night: it touches nothing, and waits for
rem run_eighteenth.bat to be over (its last act writes night18_gpu_log.stop). Then a queue of its own, in a folder of
rem its own, night18_to_noon - the night's folder stays as the night left it:
rem
rem     01_smaller_steps    from the night's last policy, a third of its learning rate, an hour and a quarter
rem     02_from_yesterdays  the same recipe from yesterday's policy, n42_follower/01_from_own, to noon
rem     03_as_it_was        the night's rate: only if the two before it are refused
rem
rem (Its second run was 02_smallest_steps, a tenth of the rate, until 06:16: changed while this file waited, which
rem names no run once it waits.)
rem The queue's hours are what is left to 12:00; at its deadline the trainer saves, is judged, and ends.
rem STARTED THROUGH EXPLORER, as the night was.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
for %%f in (
    geno_trainer_n18.exe
    night18_imagined\imaginer.znet
    night18_to_noon\01_smaller_steps\run.zon
    night18_to_noon\02_from_yesterdays\run.zon
    night18_to_noon\03_as_it_was\run.zon
    lafan_stream_dances\motions.zon
) do if not exist %%f (
    echo %%f is not beside this file.
    exit /b 1
)
echo Waiting for the night's end: %DATE% %TIME% >> night18_to_noon\queue_console.txt
:wait
if exist night18_gpu_log.stop goto go_on
timeout /t 15 /nobreak > nul
goto wait
:go_on
if exist night18_to_noon.stop del night18_to_noon.stop
start "night18_to_noon_gpu_log" /min cmd /c gpu_log_to_noon.bat
call :hours_left 3.5 2026 12 24 12
echo === On to noon, %RUN_HOURS% h at most: %DATE% %TIME% === >> night18_to_noon\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0geno_trainer_n18.exe" --queue=night18_to_noon --hours=%RUN_HOURS% >> night18_to_noon\queue_console.txt 2>&1
echo It is over: %DATE% %TIME% >> night18_to_noon\queue_console.txt
echo stop > night18_to_noon.stop
exit /b 0

rem :hours_left CAP YEAR MONTH DAY HOUR - RUN_HOURS: the hours left to that hour, CAP at most, 0 when under
rem three minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%2, %3, %4, %5, 0, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round([math]::Min($left, %1), 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
