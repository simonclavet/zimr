@echo off
rem THE FOURTEENTH NIGHT ON THE LAPTOP (Dec 19, 22:00; robotgpu_plan.md v9, D24 - Simon: "Maybe A"). Three queues, one
rem after another, each run with the CPU to itself (every run here is CPU-bound):
rem
rem     d21\01_g1_own_pose ... 04_g1_tracker_seed_1      B1: D21's four ablations, to round 432 each (about 100 min)
rem     night14_gen\01_generation_own_pose               B4: generation's first reading - own pose, 3 hours
rem     night14_critic\02_generation_own_pose_critic     B2: the value tail's first reading - and the critic, 3 hours
rem
rem Recipes: examples\geno_lab\recipes\dynaflow_d21 and fourteenth_night (README.md); the trainer Dec 19's
rem (geno_trainer_n14.exe), every recipe dry-run on it. Each queue gives up at its hours; the GPU's state every five
rem minutes beside them (night14_gpu_log.csv) - the generation runs' queues 4.5 hours, their judging from noise on
rem top of three hours of training. Plugged in, THE LID OPEN. Windows Update is not paused tonight.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist geno_trainer_n14.exe (
    echo The trainer geno_trainer_n14.exe is not beside this file.
    exit /b 1
)
set RUNS=d21\01_g1_own_pose d21\02_g1_pose d21\03_g1_tracker_seed_2 d21\04_g1_tracker_seed_1
set RUNS=%RUNS% night14_gen\01_generation_own_pose night14_critic\02_generation_own_pose_critic
for %%r in (%RUNS%) do (
    if not exist %%r\run.zon (
        echo The recipe %%r\run.zon is missing.
        exit /b 1
    )
)

echo %DATE% %TIME% > night14_machine.txt
nvidia-smi > night14_gpu_before.txt 2>&1
if exist night14_gpu_log.stop del night14_gpu_log.stop
start "night14_gpu_log" /min cmd /c gpu_log_fourteenth.bat

echo === D21's ablations: %DATE% %TIME% === >> d21\queue_console.txt
"%~dp0geno_trainer_n14.exe" --queue=d21 --hours=2.5 >> d21\queue_console.txt 2>&1
echo === Generation's first reading: %DATE% %TIME% === >> night14_gen\queue_console.txt
"%~dp0geno_trainer_n14.exe" --queue=night14_gen --hours=4.5 >> night14_gen\queue_console.txt 2>&1
echo === The value tail's first reading: %DATE% %TIME% === >> night14_critic\queue_console.txt
"%~dp0geno_trainer_n14.exe" --queue=night14_critic --hours=4.5 >> night14_critic\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night14_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night14_critic\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night14_gpu_log.stop
exit /b 0
