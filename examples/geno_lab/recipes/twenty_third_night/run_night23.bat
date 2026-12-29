@echo off
rem THE TWENTY-THIRD NIGHT (examples/geno_lab/recipes/twenty_third_night/README.md): last night's quick walker learns a
rem game's speeds, and to push off harder, behind a leader who speeds up twice as hard. TO START IT: a double click on
rem this file, on Simon's word alone, with the lab closed and the charger in. It ends by itself at eight in the morning;
rem closing its window ends it at once.
rem
rem     night23_first\01_quicker       until half past three
rem     night23_second\02_on_the_land  from the first one's last network, onto hills of cubes: until the end
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0
rem Not the trials' trainer: this one lets a walker who learned on a flat floor begin to see the ground.
set TRAINER=geno_trainer_n23b.exe
rem Until when, as year month day hour minute: the next eight o'clock that is two hours away or more; the
rem first run leaves the last four hours and a half to the second.
for /f "usebackq delims=" %%e in (`powershell -NoProfile -Command "$end = (Get-Date).Date.AddHours(8); if ($end -lt (Get-Date).AddHours(2)) { $end = $end.AddDays(1) }; $end.ToString('yyyy M d H m')"`) do set ENDS=%%e
for /f "usebackq delims=" %%e in (`powershell -NoProfile -Command "$end = (Get-Date).Date.AddHours(8); if ($end -lt (Get-Date).AddHours(2)) { $end = $end.AddDays(1) }; $end.AddMinutes(-270).ToString('yyyy M d H m')"`) do set FIRST_ENDS=%%e

for %%f in (
    %TRAINER%
    night23_first\01_quicker\run.zon
    night23_second\02_on_the_land\run.zon
    night22_second\02_thrifty\chunk_policy.znet
    lantern_nav\motions.zon
    gpu_log_night23.bat
) do if not exist %%f (
    echo %%f is not where this file looks for it.
    pause
    exit /b 1
)

echo The training runs until %ENDS%. Leave this window open.
echo %DATE% %TIME% until %ENDS%, the first run until %FIRST_ENDS% > night23_machine.txt
nvidia-smi > night23_gpu_before.txt 2>&1
if exist night23_gpu_log.stop del night23_gpu_log.stop
start "night23_gpu_log" /min cmd /c gpu_log_night23.bat

call :play night23_first %FIRST_ENDS% 12
call :play night23_second %ENDS% 12

nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night23_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night23_second\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night23_gpu_log.stop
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
