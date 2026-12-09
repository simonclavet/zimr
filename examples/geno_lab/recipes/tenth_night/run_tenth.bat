@echo off
rem THE TENTH NIGHT ON THE LAPTOP (Dec 8; robotgpu_plan.md KL): tenth_night\01_states - the ninth night's A with the
rem states asked (normal, on the ground, dancing), from scratch, 7 h by its phase's clock, then 24 rollouts of 60 s
rem asked in fours (examples\geno_lab\recipes\tenth_night\01_states.zon). Beside this file: geno_trainer.exe, lafan\
rem and tenth_night\. The queue keeps everything the trainer says in the run's console.txt; its deadline - nine hours,
rem a guard - is past the run's end (the phase ends with its hours, E10, and reads its stop file, E14). The trainer
rem keeps the computer awake while it runs: plugged in, the lid open.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    exit /b 1
)
if not exist tenth_night\01_states\run.zon (
    echo The run's recipe is not in tenth_night\01_states\.
    exit /b 1
)

echo %DATE% %TIME% > tenth_night\machine.txt
nvidia-smi > tenth_night\gpu_before.txt 2>&1
echo === The queue: %DATE% %TIME% === >> tenth_night\queue_console.txt
"%~dp0geno_trainer.exe" --queue=tenth_night --hours=9 >> tenth_night\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > tenth_night\gpu_after.txt 2>&1
echo The tenth night is over: %DATE% %TIME% >> tenth_night\queue_console.txt
exit /b 0
