@echo off
rem THE TWENTY-FIRST NIGHT'S LAST TWO HOURS, CHANGED (examples/geno_lab/recipes/twenty_first_night/README.md): big steps
rem and turns, no shoves, from the network the night had by then. Started on Simon's word, Dec 27, in place of what
rem run_night21.bat had left to do. It ends by itself at eight in the morning; closing its window ends it at once.
rem
rem     night21_steps\06_big_steps   told where six points of him go, he takes the steps himself: until the end
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0
set TRAINER=geno_trainer_n21.exe
rem Until when, as year month day hour minute.
set ENDS=2026 12 27 8 0

for %%f in (
    %TRAINER%
    night21_steps\06_big_steps\run.zon
    night21_on\02_broad\chunk_policy.znet
    lantern_nav\motions.zon
    gpu_log_night21_steps.bat
) do if not exist %%f (
    echo %%f is not where this file looks for it.
    pause
    exit /b 1
)

echo The training runs until %ENDS%. Leave this window open.
echo %DATE% %TIME% until %ENDS% > night21_steps_machine.txt
if exist night21_steps_gpu_log.stop del night21_steps_gpu_log.stop
start "night21_steps_gpu_log" /min cmd /c gpu_log_night21_steps.bat

call :play night21_steps %ENDS% 12

echo The night is over: %DATE% %TIME% >> night21_steps\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night21_steps_gpu_log.stop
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
