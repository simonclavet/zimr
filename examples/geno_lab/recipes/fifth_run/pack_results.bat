@echo off
rem The fifth run's small files - the queue's logs, each run's console, logs, judgements, probes, returns and status,
rem the profile's kernel times, the reports, the GPU's state before and after - packed as results.zip beside this file.
rem The weights and the saved states are left out.
setlocal
cd /d "%~dp0"
if exist results rmdir /s /q results
if exist results.zip del /q results.zip
robocopy runs results\runs *.txt *.csv *.zon /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
if exist profile robocopy profile results\profile *.txt *.csv *.zon /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
if exist results rmdir /s /q results
if exist results.zip (
    echo results.zip is ready, beside run_fifth.bat.
) else (
    echo results.zip could not be made: send the .txt and .csv files of the runs folder instead.
)
