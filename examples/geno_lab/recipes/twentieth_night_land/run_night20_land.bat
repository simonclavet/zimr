@echo off
rem THE TWENTIETH NIGHT ON THE FOREST's FLOOR (examples/geno_lab/recipes/twentieth_night_land/README.md): he learns on
rem land with steps. TO START IT: a double click on this file, on Simon's word alone, with the lab closed and the charger
rem in. It ends by itself at nine in the morning; closing its window ends it at once.
rem
rem     night20_land_first\01_follow      from nothing, he learns to follow: about fifty minutes
rem     night20_land_on\02_broad          everything he may be asked for: five hours at most
rem     night20_land_end\03_own_motion    nobody rehearses alone any more: about half an hour
rem     night20_land_end\04_following     he follows what is shown him: about half an hour
rem     night20_land_end\05_hints         he is only told where six points of him go: until the end
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0
set TRAINER=geno_trainer_land.exe
rem Until when, as year month day hour minute: the next nine o'clock that is two hours away or more; the long run
rem leaves the last two and a half hours to the three after it.
for /f "usebackq delims=" %%e in (`powershell -NoProfile -Command "$end = (Get-Date).Date.AddHours(9); if ($end -lt (Get-Date).AddHours(2)) { $end = $end.AddDays(1) }; $end.ToString('yyyy M d H m')"`) do set ENDS=%%e
for /f "usebackq delims=" %%e in (`powershell -NoProfile -Command "$end = (Get-Date).Date.AddHours(9); if ($end -lt (Get-Date).AddHours(2)) { $end = $end.AddDays(1) }; $end.AddHours(-2.5).ToString('yyyy M d H m')"`) do set BROAD_ENDS=%%e

for %%f in (
    %TRAINER%
    night20_land_first\01_follow\run.zon
    night20_land_on\02_broad\run.zon
    night20_land_end\03_own_motion\run.zon
    night20_land_end\04_following\run.zon
    night20_land_end\05_hints\run.zon
    night19_first\imaginer.znet
    lafan_stream_strafing\motions.zon
    gpu_log_night20_land.bat
) do if not exist %%f (
    echo %%f is not where this file looks for it.
    pause
    exit /b 1
)

echo The training runs until %ENDS%. Leave this window open.
echo %DATE% %TIME% until %ENDS%, the long run until %BROAD_ENDS% > night20_land_machine.txt
nvidia-smi > night20_land_gpu_before.txt 2>&1
if exist night20_land_gpu_log.stop del night20_land_gpu_log.stop
start "night20_land_gpu_log" /min cmd /c gpu_log_night20_land.bat

call :play night20_land_first %BROAD_ENDS% 12
call :play night20_land_on %BROAD_ENDS% 5
call :play night20_land_end %ENDS% 12

nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night20_land_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night20_land_end\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night20_land_gpu_log.stop
exit /b 0

rem :play FOLDER YEAR MONTH DAY HOUR MINUTE MOST_HOURS - the folder's runs in the order of their names, until then.
:play
call :hours_left %2 %3 %4 %5 %6 %7
echo === %1, %RUN_HOURS% h at most: %DATE% %TIME% === >> %1\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0%TRAINER%" --queue=%1 --hours=%RUN_HOURS% >> %1\queue_console.txt 2>&1
exit /b 0

rem :hours_left YEAR MONTH DAY HOUR MINUTE MOST_HOURS - RUN_HOURS: the hours left until then, 0 when under three
rem minutes (the trainer refuses --hours=0); written with a point whatever the machine's language.
rem [double]: between a whole number and a fraction, PowerShell's Min would round the fraction.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%1, %2, %3, %4, %5, 0); $left = [math]::Min([double]%6, ($end - (Get-Date)).TotalHours); if ($left -le 0.05) { '0' } else { ([math]::Round($left, 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
