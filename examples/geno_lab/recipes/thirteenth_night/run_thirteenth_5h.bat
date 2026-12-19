@echo off
rem THE THIRTEENTH NIGHT ON THE LAPTOP - TWO RUNS OF 5 HOURS, ONE AFTER ANOTHER (Dec 18, 22:28; Simon, 22:26: "Ok lets
rem just run 2 longer experiments. 5 hour each. Try to learn as much as possible and resolve the most important
rem question... make the decision and start the run"). The night's three runs of 3 hours (run_thirteenth.bat) made two
rem of 5: the two gates still standing between the plan and DF9, the one that needs hours first. Recipes and their
rem questions: examples\geno_lab\recipes\thirteenth_night (README.md); the plan: src\notes\robotgpu_plan.md v8, 4.1.
rem
rem     night13_full\01_gradient_database        G0's scale half: the simulator's gradient on the fourteen takes
rem                                              (geno_trainer_night11.exe, the twelfth night's full-size build)
rem     night13_portable\02_dynaflow_g1_attempt  G1's attempt: DynaFlow+'s chunk policy to N4a's success
rem                                              (geno_trainer_n13_portable.exe, Dec 18: it needs D20's objective)
rem
rem Each run stops at its own 5 hours; each queue gives up at 5.5. One after another, so each run has the CPU to itself
rem (both are CPU-bound). The GPU's state every five minutes beside them (night13_gpu_log.csv). Plugged in, THE LID
rem OPEN. Windows Update is not paused tonight. The noise bar (night13_noise) waits for a day.
setlocal
cd /d "%~dp0"
rem The validation layer off: installed, it checks every call and slows the training several times over.
set ZIMR_VK_VALIDATE=0

if not exist lafan\fallAndGetUp3_subject1.bvh (
    echo The takes are not in lafan\ beside this file.
    exit /b 1
)
for %%t in (geno_trainer_night11.exe geno_trainer_n13_portable.exe) do (
    if not exist %%t (
        echo The trainer %%t is not beside this file.
        exit /b 1
    )
)
for %%r in (night13_full\01_gradient_database night13_portable\02_dynaflow_g1_attempt) do (
    if not exist %%r\run.zon (
        echo The recipe %%r\run.zon is missing.
        exit /b 1
    )
)

echo %DATE% %TIME% > night13_machine.txt
nvidia-smi > night13_gpu_before.txt 2>&1
if exist night13_gpu_log.stop del night13_gpu_log.stop
start "night13_gpu_log" /min cmd /c gpu_log_thirteenth.bat

echo === Run 1, the twelfth night's full-size trainer: %DATE% %TIME% === >> night13_full\queue_console.txt
"%~dp0geno_trainer_night11.exe" --queue=night13_full --hours=5.5 >> night13_full\queue_console.txt 2>&1
echo === Run 2, Dec 18's portable trainer: %DATE% %TIME% === >> night13_portable\queue_console.txt
"%~dp0geno_trainer_n13_portable.exe" --queue=night13_portable --hours=5.5 >> night13_portable\queue_console.txt 2>&1
nvidia-smi -q -d PERFORMANCE,CLOCK,TEMPERATURE,POWER,MEMORY > night13_gpu_after.txt 2>&1
echo The night is over: %DATE% %TIME% >> night13_portable\queue_console.txt
rem The GPU's logger stops at its next sample once this file is there.
echo stop > night13_gpu_log.stop
exit /b 0
