@echo off
rem The night's small files - the queue's logs, each run's console, logs, judgements and status, the profile's kernel
rem times, the reports, the GPU's state before and after - packed as results.zip beside this file. The weights and the
rem saved states are left out.
setlocal
cd /d "%~dp0"
if exist results rmdir /s /q results
if exist results.zip del /q results.zip
robocopy night results\night *.txt *.csv *.zon /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
if exist profile robocopy profile results\profile *.txt *.csv *.zon /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
if exist results rmdir /s /q results
if exist results.zip (
    echo results.zip is ready, beside run_night.bat.
) else (
    echo results.zip could not be made: send the .txt and .csv files of the night folder instead.
)
