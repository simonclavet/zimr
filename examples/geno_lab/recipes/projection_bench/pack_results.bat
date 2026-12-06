@echo off
rem The bench's small files - the queue's logs, each run's console, logs, judgements, probes, returns and status, the
rem report, the GPU's state before and after - packed as results.zip beside this file. The weights, the saved states
rem and the networks' files are left in runs\.
setlocal
cd /d "%~dp0"
if exist results rmdir /s /q results
if exist results.zip del /q results.zip
robocopy runs results\runs *.txt *.csv *.zon *.svg /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
if exist results rmdir /s /q results
if exist results.zip (
    echo results.zip is ready, beside run_bench.bat.
) else (
    echo results.zip could not be made: send the .txt, .csv and .svg files of the runs folder instead.
)
