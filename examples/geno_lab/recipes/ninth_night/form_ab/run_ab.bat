@echo off
rem THE FORM's A/B, ON THE LAPTOP (Dec 8; the ninth night's reading: its run A ran our chunked form, not the
rem reference's): form_ab\01_reference_form - the reference's frame-latent flow as its code trains it, a frame a sample,
rem no projection, no goal - then form_ab\02_our_form - the night's A for the same hour. Each from scratch
rem (robotgpu_plan.md V64), each one hour by its phase's own clock, then 24 rollouts of 60 s judged. Beside this file:
rem geno_trainer.exe, lafan\ (the fourteen takes) and form_ab\.
rem The queue trains the runs in the order of their names and keeps everything each trainer says in its run's
rem console.txt; its deadline - five hours, a guard - is past both runs' ends (a flow phase does not read the stop file,
rem E14). The trainer keeps the computer awake while it runs: plugged in, the lid open.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    exit /b 1
)
if not exist form_ab\01_reference_form\run.zon (
    echo The runs' recipes are not in form_ab\.
    exit /b 1
)

echo %DATE% %TIME% > form_ab\machine.txt
nvidia-smi > form_ab\gpu_before.txt 2>&1
echo === The queue: %DATE% %TIME% === >> form_ab\queue_console.txt
"%~dp0geno_trainer.exe" --queue=form_ab --hours=5 >> form_ab\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > form_ab\gpu_after.txt 2>&1
echo The form's A/B is over: %DATE% %TIME% >> form_ab\queue_console.txt
exit /b 0
