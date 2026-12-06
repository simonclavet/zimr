@echo off
rem The seventh night's small files - the queue's logs, each run's console, logs, judgements, probes, returns and
rem status, each flow's logs, measures, curve, displays, branches, get-up probes and rollout pictures, the report, the
rem GPU's state before and after - packed as results.zip beside this file. The weights, the saved states, the flow's
rem networks (flow.znet), the rollouts' and get-ups' clips and captures and the kept rollouts (flow_rollouts.bin) are
rem left in runs\.
setlocal
cd /d "%~dp0"
if exist results rmdir /s /q results
if exist results.zip del /q results.zip
robocopy runs results\runs *.txt *.csv *.zon *.svg /S /XD dry_run /NFL /NDL /NJH /NJS /NP > nul
powershell -NoProfile -Command "Compress-Archive -Path results\* -DestinationPath results.zip -Force"
if exist results rmdir /s /q results
if exist results.zip (
    echo results.zip is ready, beside run_seventh.bat.
) else (
    echo results.zip could not be made: send the .txt, .csv and .svg files of the runs folder instead.
)
