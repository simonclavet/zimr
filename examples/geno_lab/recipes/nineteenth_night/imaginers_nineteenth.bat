@echo off
rem THE NINETEENTH NIGHT's IMAGINERS (robotgpu_plan.md 4.28 l), beside the follower on what he leaves free of the card,
rem each from nothing in 100 minutes, and each corrected where he himself comes to, every twenty minutes of it. The
rem second to the fifth ask one question each:
rem
rem     night19_imaginers\01_corrected    the afternoon's lesson with those corrections
rem     night19_imaginers\02_long         chunks of a whole second: is that where a step and a gesture are decided?
rem     night19_imaginers\03_from_bodies  besides, what motion matching did from bodies as physics left them
rem     night19_imaginers\04_small        half as wide, for the web page
rem     night19_imaginers\05_sharper      his error weighed as a velocity's
rem
rem Below the follower's priority. None is begun that would not be done by ENDS; a fault in one ends that one alone.
rem Started by run_nineteenth.bat.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
set TRAINER=imaginer_trainer_n19.exe
rem Until when: year, month, day, hour, minute.
set ENDS=2026, 12, 25, 9, 0
set SAID=night19_imaginers\queue_console.txt
for %%f in (
    %TRAINER%
    night19_imaginers\01_corrected\imaginer.zon
    night19_imaginers\02_long\imaginer.zon
    night19_imaginers\03_from_bodies\imaginer.zon
    night19_imaginers\04_small\imaginer.zon
    night19_imaginers\05_sharper\imaginer.zon
    n45_by_hand\whole_floor\imaginer.znet
    n43_from_nothing\02_steered\answers.znet
    lafan_stream_dances\motions.zon
) do if not exist %%f (
    echo %%f is not beside this file: %DATE% %TIME% >> %SAID%
    exit /b 1
)
rem Each with the minutes it takes: its lesson, and what comes before and after it, its takes, its answers, its measures.
call :teach 01_corrected 115
call :teach 02_long 115
call :teach 03_from_bodies 115
call :teach 04_small 115
call :teach 05_sharper 115
echo It is over: %DATE% %TIME% >> %SAID%
exit /b 0

rem :teach RUN MINUTES
:teach
if exist night19_imaginers\stop exit /b 0
set IN_TIME=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "if ((Get-Date).AddMinutes(%2) -le [datetime]::new(%ENDS%, 0)) { '1' } else { '0' }"`) do set IN_TIME=%%h
if not "%IN_TIME%"=="1" (
    echo %1 is not begun, it would not be done in time: %DATE% %TIME% >> %SAID%
    exit /b 0
)
echo %1 begins: %DATE% %TIME% >> %SAID%
start "" /b /wait /belownormal "%~dp0%TRAINER%" --run=night19_imaginers\%1 --threads=6 ^
    > night19_imaginers\%1\console.txt 2>&1
echo %1 ended with %ERRORLEVEL%: %DATE% %TIME% >> %SAID%
exit /b 0
