@echo off
rem SEVEN SHORT TRIALS BEFORE THE TWENTY-THIRD NIGHT (README.md, "The trials"): last night's quick walker judged as he
rem is, then each trial trained for 120 rounds from him and judged the same way, behind the first trial's leader. About
rem 35 minutes, with the card and the processor to itself. A judgement a file: night23_try\judged_NAME.txt.
setlocal
cd /d "%~dp0"
set ZIMR_VK_VALIDATE=0
set TRAINER=geno_trainer_n23.exe
set STICKS=--course-sticks=gentle,wild,turning,strafing,keys --course-characters=32
set EXAMINER=--run=night23_try/1_speeds --judge-course --course-ways=from_noise %STICKS%
rem The leaders alone, no walker and no physics: some seconds each.
for %%r in (night22_second/02_thrifty night23_try/1_speeds night23_try/4_pace night23_try/5_harder) do (
    echo leader of %%r>> night23_try\leaders.txt
    "%~dp0%TRAINER%" --run=%%r --judge-leader %STICKS% >> night23_try\leaders.txt 2>&1
)
"%~dp0%TRAINER%" %EXAMINER% --policy=night22_second/02_thrifty/chunk_policy.znet > night23_try\judged_0_last_night.txt 2>&1
for %%t in (1_speeds 2_asked 3_free 4_pace 5_harder 6_push 7_pull) do call :try %%t
echo done: %DATE% %TIME%> night23_try\done.txt
exit /b 0

rem :try NAME - the trial's run, then its last network judged as the walker was. A file named "stop" ends the trials.
:try
if exist night23_try\stop exit /b 0
"%~dp0%TRAINER%" --run=night23_try/%1 > night23_try\%1\console.txt 2>&1
"%~dp0%TRAINER%" %EXAMINER% --policy=night23_try/%1/chunk_policy.znet > night23_try\judged_%1.txt 2>&1
exit /b 0
