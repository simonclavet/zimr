@echo off
rem FOUR SHORT TRIALS BEFORE THE TWENTY-SECOND NIGHT (README.md, "Four trials"): last night's walker judged as he is,
rem then each trial trained for 120 rounds from him and judged the same way. About 25 minutes, with the card and the
rem processor to itself. What it says is in night22_try\results.txt; the lines to read are those with "from noise".
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
set TRAINER=geno_trainer_n22.exe
set JUDGE=--run=night22_first/01_balance --judge-course --course-ways=from_noise --course-characters=32
set JUDGE=%JUDGE% --course-sticks=strafing,turning,wild,gentle
echo the walker: %DATE% %TIME%> night22_try\results.txt
"%~dp0%TRAINER%" %JUDGE% --policy=night21_steps/06_big_steps/chunk_policy.znet >> night22_try\results.txt 2>&1
call :try 1_plain
call :try 2_wide
call :try 3_smooth
call :try 4_hips
exit /b 0

rem :try NAME - the trial's run, then its last network judged as the walker was.
:try
"%~dp0%TRAINER%" --run=night22_try/%1 > night22_try\%1\console.txt 2>&1
echo %1: %DATE% %TIME%>> night22_try\results.txt
"%~dp0%TRAINER%" %JUDGE% --policy=night22_try/%1/chunk_policy.znet >> night22_try\results.txt 2>&1
exit /b 0
