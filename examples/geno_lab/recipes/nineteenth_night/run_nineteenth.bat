@echo off
rem THE NINETEENTH NIGHT ON THE LAPTOP (robotgpu_plan.md 4.27 and 4.28), on Simon's word alone. ONE POLICY FROM
rem NOTHING, broad first and following last. Each part of it ends by the clock, whatever the hour it is started: at its
rem deadline the trainer judges, saves and ends.
rem
rem     night19_first\01_follow          from nothing, he learns to follow: 1,440 rounds, about fifty minutes
rem     night19_first\01_leaning         the same, on his leader's own pose
rem     choose_start.py                  which of the two the night goes on from, by a rule written before they ran
rem     night19_on\02_broad              everything he may be asked for, until BROAD_ENDS
rem     choose_leader.py                 which imaginer leads the two last runs: the afternoon's, or the nearest to motion
rem                                      matching of those taught in the night, by a rule written before them too
rem     night19_end\03_own_motion        nobody rehearses alone any more: 720 rounds
rem     night19_end\04_following         he follows what is shown him: 720 rounds
rem     night19_end\05_both_leaders      the imagined motion leads half of them, until ENDS
rem
rem Beside him, on what he leaves free of the card, the imaginers are taught (imaginers_nineteenth.bat).
rem STARTED THROUGH EXPLORER (a double click, or explorer.exe and this file's path): from another program's shell
rem the two `start` lines below say nothing and start nothing (Dec 23), and only the follower would run.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0
set TRAINER=geno_trainer_n19.exe
set PYTHON=C:\Python314\python.exe
rem Until when: year month day hour minute.
set BROAD_ENDS=2026 12 25 6 40
set ENDS=2026 12 25 9 0

for %%f in (
    %TRAINER%
    %PYTHON%
    choose_start.py
    choose_leader.py
    night19_first\imaginer.znet
    night19_first\imaginer_motions.json
    night19_first\01_follow\run.zon
    night19_first\01_leaning\run.zon
    night19_on\02_broad\run.zon
    night19_end\03_own_motion\run.zon
    night19_end\04_following\run.zon
    night19_end\05_both_leaders\run.zon
    lafan_stream_dances\motions.zon
    gpu_log_nineteenth.bat
    imaginers_nineteenth.bat
) do if not exist %%f (
    echo %%f is not where this file looks for it.
    exit /b 1
)

echo %DATE% %TIME% > night19_machine.txt
nvidia-smi > night19_gpu_before.txt 2>&1
if exist night19_gpu_log.stop del night19_gpu_log.stop
start "night19_gpu_log" /min cmd /c gpu_log_nineteenth.bat
start "night19_imaginers" /min /belownormal cmd /c imaginers_nineteenth.bat

call :play night19_first %BROAD_ENDS%
%PYTHON% -I choose_start.py night19_first\01_follow\course.csv night19_first\01_leaning\course.csv ^
    night19_on\02_broad\run.zon night19_end\03_own_motion\run.zon night19_end\04_following\run.zon ^
    night19_end\05_both_leaders\run.zon >> night19_first\queue_console.txt 2>&1
call :play night19_on %BROAD_ENDS%
rem Of the night's imaginers those of the same shape as the afternoon's: 02_long plays other chunks, 04_small is narrow.
%PYTHON% -I choose_leader.py night19_first\imaginer.znet night19_first\imaginer_motions.json ^
    night19_imaginers\01_corrected night19_imaginers\03_from_bodies night19_imaginers\05_sharper ^
    >> night19_end\queue_console.txt 2>&1
call :play night19_end %ENDS%

nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night19_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night19_end\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night19_gpu_log.stop
exit /b 0

rem :play FOLDER YEAR MONTH DAY HOUR MINUTE - the folder's runs in the order of their names, until then.
:play
call :hours_left %2 %3 %4 %5 %6
echo === %1, %RUN_HOURS% h at most: %DATE% %TIME% === >> %1\queue_console.txt
if not "%RUN_HOURS%"=="0" "%~dp0%TRAINER%" --queue=%1 --hours=%RUN_HOURS% >> %1\queue_console.txt 2>&1
exit /b 0

rem :hours_left YEAR MONTH DAY HOUR MINUTE - RUN_HOURS: the hours left until then, 0 when under three minutes (the
rem trainer refuses --hours=0); written with a point whatever the machine's language.
:hours_left
set RUN_HOURS=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "$end = [datetime]::new(%1, %2, %3, %4, %5, 0); $left = ($end - (Get-Date)).TotalHours; if ($left -le 0.05) { '0' } else { ([math]::Round($left, 2)).ToString([cultureinfo]::InvariantCulture) }"`) do set RUN_HOURS=%%h
exit /b 0
