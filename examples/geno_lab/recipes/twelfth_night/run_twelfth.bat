@echo off
rem THE TWELFTH NIGHT ON THE LAPTOP - 48 HOURS, TWO LANES SIDE BY SIDE (the eleventh night's layout, its long runs
rem made longer, four ablations added; recipes in examples/geno_lab/recipes/twelfth_night). Was: THE ELEVENTH NIGHT (Dec 9; Simon: "At 22h we will launch a big
rem 30 hour training run, that you can use to learn as much as possible about what works and what does not work").
rem
rem LANE G - this script, on geno_trainer_night11.exe (the full-size build: 4.1 GB of the GPU's 8):
rem     night12_gpu_a\00_world_model_cpu   the world model's gradient on the CPU's fleet, 3 h, beside lane C's run 1:
rem                                        the same fleet, task and policy, the CPU shared half and half (D5)
rem     night12_gpu_a\01_states            the tenth night again, cut at 03:28 by the app's update: the frame latent's
rem                                        flow with the states asked (KL), 7 h, then its 24 rollouts and probes
rem     then that flow kept for the lab and the phone's page (--keep-flow; nothing trained)
rem     night12_gpu_b\02_tracker_minute    the world-model tracker - the foundation - on the minute, 6 h
rem     night12_gpu_b\03_mean_flow_long    the mean flow with the goal's gain, 240,000 updates, some 6 h
rem     night12_gpu_b\04_gradient_database the simulator's gradient on the fourteen takes, tracked, to the 30th hour
rem LANE C - run_eleventh_cpu.bat, started here in a window of its own, on geno_trainer_night11_portable.exe (the
rem portable build: 0.4 GB of the GPU) - the simulator's gradient (NablaMimic on the CPU's fleet):
rem     night12_cpu\01_gradient_long_plain plain, 3 h, beside lane G's run 0 (D5)
rem     night12_cpu\02_gradient_pushes     under the foundation's pushes, 7 h
rem     night12_cpu\03_gradient_512        twice the characters, 8 h
rem     night12_cpu\04 to 09               one setting changed each, 1.5 h each
rem Each run's recipe (run.zon) says its question, its numbers and its bar; examples\geno_lab\recipes\eleventh_night
rem holds them. Lane G's queues stop by the 30th hour at the latest (11.5 h, then 18.5), lane C's by its 30th.
rem
rem Beside this file: both trainers, lafan\, the night12_* run folders, run_eleventh_cpu.bat, gpu_log_eleventh.bat.
rem The GPU's state every five minutes all night (night12_gpu_log.csv) - why its clocks drop, if they do. The trainers
rem keep the computer awake while they run: plugged in, the lid open.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    exit /b 1
)
if not exist geno_trainer_night11.exe (
    echo The full-size trainer geno_trainer_night11.exe is not beside this file.
    exit /b 1
)
if not exist geno_trainer_night11_portable.exe (
    echo The portable trainer geno_trainer_night11_portable.exe is not beside this file.
    exit /b 1
)
for %%r in (night12_gpu_a\00_world_model_cpu night12_gpu_a\01_states night12_gpu_b\02_tracker_minute night12_gpu_b\03_mean_flow_long night12_gpu_b\04_gradient_database night12_cpu\01_gradient_long_plain night12_cpu\03_gradient_512 night12_cpu\13_gradient_no_stiffness) do (
    if not exist %%r\run.zon (
        echo The recipe %%r\run.zon is missing.
        exit /b 1
    )
)

echo %DATE% %TIME% > night12_machine.txt
nvidia-smi > night12_gpu_before.txt 2>&1
start "night12_gpu_log" /min cmd /c gpu_log_twelfth.bat
start "night12_cpu_lane" /min cmd /c run_twelfth_cpu.bat

echo === Lane G, its first queue: %DATE% %TIME% === >> night12_gpu_a\queue_console.txt
"%~dp0geno_trainer_night11.exe" --queue=night12_gpu_a --hours=11.5 >> night12_gpu_a\queue_console.txt 2>&1
echo === The flow kept: %DATE% %TIME% === >> night12_gpu_a\keep_flow_console.txt
"%~dp0geno_trainer_night11.exe" --keep-flow=night12_gpu_a/01_states >> night12_gpu_a\keep_flow_console.txt 2>&1
echo === Lane G, its second queue: %DATE% %TIME% === >> night12_gpu_b\queue_console.txt
"%~dp0geno_trainer_night11.exe" --queue=night12_gpu_b --hours=36.5 >> night12_gpu_b\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night12_gpu_after.txt 2>&1
echo Lane G is over: %DATE% %TIME% >> night12_gpu_b\queue_console.txt
exit /b 0
