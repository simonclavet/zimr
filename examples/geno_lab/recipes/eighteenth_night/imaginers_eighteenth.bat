@echo off
rem THE EIGHTEENTH NIGHT's IMAGINERS (started by run_eighteenth.bat), TAUGHT BESIDE THE FOLLOWER, one after the other:
rem
rem     night18_imaginers\01_precise     five dances, a finer code       about three hours and a quarter
rem     night18_imaginers\02_long        chunks of a second, two steps   about three hours and a half
rem     night18_imaginers\03_small       for the web page                about two hours and a half
rem
rem None of them leads tonight: they are measured in the morning. The follower comes first: he takes his memory before
rem they begin, and they run below his priority. On Dec 23 one taught beside him cost him nothing: 500 of his rounds
rem took 18.9 minutes with it, 19.1 alone. A fault in one ends that one only. None begins once the night is over.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
timeout /t 240 /nobreak > nul
for %%r in (01_precise 02_long 03_small) do call :teach %%r
exit /b 0

:teach
if exist night18_gpu_log.stop exit /b 0
echo %1 begins: %DATE% %TIME% >> night18_imaginers\queue_console.txt
"%~dp0imaginer_trainer_n18.exe" --run=night18_imaginers\%1 --threads=6 > night18_imaginers\%1\console.txt 2>&1
echo %1 ended with %ERRORLEVEL%: %DATE% %TIME% >> night18_imaginers\queue_console.txt
exit /b 0
