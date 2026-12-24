@echo off
rem THREE IMAGINERS MORE, TO NOON (Dec 24; robotgpu_plan.md 4.26), beside the follower on what he leaves free of the
rem card, as at night: imaginers_eighteenth.bat's way, in a folder of their own. Each is to find why his dance dies:
rem
rem     night18_to_noon_imaginers\01_pulled_back        half of the windows pushed off the motion, twice as far
rem     night18_to_noon_imaginers\02_short_and_exact    chunks of 8 frames in 256 numbers
rem     night18_to_noon_imaginers\03_speeds_first       the code taught a frame's change four times as hard
rem
rem An hour and twenty minutes each, below his priority. Started during the night: it waits for the night's third
rem imaginer to end. None begins later than 10:38, so that the machine is free at noon. A fault in one ends that one
rem alone. STARTED THROUGH EXPLORER.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
for %%f in (
    imaginer_trainer_n18.exe
    night18_to_noon_imaginers\01_pulled_back\imaginer.zon
    night18_to_noon_imaginers\02_short_and_exact\imaginer.zon
    night18_to_noon_imaginers\03_speeds_first\imaginer.zon
    lafan_stream_dances\motions.zon
) do if not exist %%f (
    echo %%f is not beside this file.
    exit /b 1
)
echo Waiting for the night's third imaginer to end: %DATE% %TIME% >> night18_to_noon_imaginers\queue_console.txt
:wait
findstr /c:"03_small ended" night18_imaginers\queue_console.txt > nul 2>&1
if not errorlevel 1 goto go_on
timeout /t 15 /nobreak > nul
goto wait
:go_on
for %%r in (01_pulled_back 02_short_and_exact 03_speeds_first) do call :teach %%r
echo It is over: %DATE% %TIME% >> night18_to_noon_imaginers\queue_console.txt
exit /b 0

:teach
if exist night18_to_noon_imaginers\stop exit /b 0
set IN_TIME=0
for /f "usebackq delims=" %%h in (`powershell -NoProfile -Command "if ((Get-Date) -lt [datetime]::new(2026, 12, 24, 10, 38, 0)) { '1' } else { '0' }"`) do set IN_TIME=%%h
if not "%IN_TIME%"=="1" (
    echo %1 is not begun, too late for noon: %DATE% %TIME% >> night18_to_noon_imaginers\queue_console.txt
    exit /b 0
)
echo %1 begins: %DATE% %TIME% >> night18_to_noon_imaginers\queue_console.txt
start "" /b /wait /belownormal "%~dp0imaginer_trainer_n18.exe" --run=night18_to_noon_imaginers\%1 --threads=6 ^
    > night18_to_noon_imaginers\%1\console.txt 2>&1
echo %1 ended with %ERRORLEVEL%: %DATE% %TIME% >> night18_to_noon_imaginers\queue_console.txt
exit /b 0
