@echo off
rem THE TENTH NIGHT ON THE LAPTOP (Dec 8; robotgpu_plan.md KL): tenth_night\01_states - the ninth night's A with the
rem states asked (normal, on the ground, dancing), from scratch, 7 h by its phase's clock, then 24 rollouts of 60 s
rem asked in fours (examples\geno_lab\recipes\tenth_night\01_states.zon). Beside this file: geno_trainer.exe,
rem geno_trainer_keep.exe, lafan\ and tenth_night\. The queue keeps everything the trainer says in the run's
rem console.txt; its deadline - nine hours, a guard - is past the run's end (the phase ends with its hours, E10, and
rem reads its stop file, E14). The trainer keeps the computer awake while it runs: plugged in, the lid open.
rem SO THE NIGHT TEACHES AS MUCH AS IT CAN (Simon, Dec 8, 23:10: "Set it up so we learn as much as possible"): the
rem GPU's state every five minutes all night - its clocks, heat, power, use and why its clocks drop (gpu_log.csv,
rem written by gpu_log_tenth.bat, which stops itself once no trainer runs), so a slow stretch can be explained; and
rem after the run, its flow kept for the lab and the phone's page by the trainer with KL5.2
rem (geno_trainer_keep.exe --keep-flow: flow_kept.zon, flow_bind.bvh, flow_page.zflow beside the run's flow.znet;
rem nothing trained) - the morning starts from the night's flow, read on the phone.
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
start "tenth_night_gpu_log" /min cmd /c gpu_log_tenth.bat
echo === The queue: %DATE% %TIME% === >> tenth_night\queue_console.txt
"%~dp0geno_trainer.exe" --queue=tenth_night --hours=9 >> tenth_night\queue_console.txt 2>&1
echo === The flow kept: %DATE% %TIME% === >> tenth_night\keep_flow_console.txt
"%~dp0geno_trainer_keep.exe" --keep-flow=tenth_night/01_states >> tenth_night\keep_flow_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > tenth_night\gpu_after.txt 2>&1
echo The tenth night is over: %DATE% %TIME% >> tenth_night\queue_console.txt
exit /b 0
