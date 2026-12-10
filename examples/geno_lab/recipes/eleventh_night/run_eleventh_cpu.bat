@echo off
rem LANE C OF THE ELEVENTH NIGHT (started by run_eleventh.bat, in a window of its own): the simulator's gradient's
rem eight runs, night11_cpu\01 to 08, one after another in the order of their names, on the portable build beside lane
rem G's full-size trainer - run 1 sharing the CPU half and half with lane G's run 0. Each run says its question in its
rem run.zon. The queue stops by 30 h at the latest.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
echo === Lane C: %DATE% %TIME% === >> night11_cpu\queue_console.txt
"%~dp0geno_trainer_night11_portable.exe" --queue=night11_cpu --hours=30 >> night11_cpu\queue_console.txt 2>&1
echo Lane C is over: %DATE% %TIME% >> night11_cpu\queue_console.txt
exit /b 0
