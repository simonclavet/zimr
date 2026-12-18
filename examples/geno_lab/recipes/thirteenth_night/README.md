# The thirteenth night: three runs of 3 hours (prepared Dec 18; to launch at 22:00 on Simon's go)

Simon, Dec 18: "Tonight at 10pm we will launch 3 3h runs to test what you think will be the most useful things to
test. ... I guess the answer is 1? But i also want to progress along the plan quickly." The plan is
`src/notes/robotgpu_plan.md` v8 - D15 and section 4.1 say why these three; its journal says what each run before them
found.

One after another, each with the CPU to itself - every run tonight is CPU-bound (the simulator's gradient on the CPU
fleet), and side by side each would get a third of the rounds. About 22:00 to 07:00 with the judgements.

| run | trainer | what | the question, and its bar |
|---|---|---|---|
| `full/01_gradient_database` | full | G0's scale half: N4a on the 14 LAFAN1 takes with mirrors | does the exact gradient track a database a hundred times the minute with 256 characters? The minute's success within the 3 hours passes G0's scale half; the round it comes at, against the 500 of the twelfth night's 01, is what the database costs |
| `portable/02_dynaflow_g1_attempt` | portable | G1's attempt: DynaFlow+'s chunk policy, rung 3, half the flow times tracking, the floor on, a chunk's first choice alone explored | N4a's success on the minute's four clips at t0 = 0.99 by round 432 (N4a's control: 288); past it, to 3 hours, how its curve bends |
| `portable/03_gradient_seed_2` | portable | the twelfth night's control at seed 2 | how far two seeds of one recipe differ at equal rounds - the noise bar every twelfth-night ablation lacked |

Run 2's objective is the day's last reading: DF8's 29 and 30 (the same recipe on DynaFlow+'s chunk terms, and by regime
- N4a's kernels in the tracking regime, D20) decide it by the rule in their heads.

## Launch (on Simon's go, outside the Claude app)

Double-click `zig-out/windows/ninth/run_thirteenth.bat`. Beside it: both trainers (built from the committed tree with
Zig 0.18.0-dev.1829), `lafan\`, and the run folders `night13_full\01_gradient_database` and
`night13_portable\02_dynaflow_g1_attempt`, `night13_portable\03_gradient_seed_2`, each with its `run.zon`. The script
checks they are there, starts the GPU's logger (`gpu_log_thirteenth.bat`, every five minutes, stopped by the script at
the end), then the two queues in turn. The lid stays open (Simon sees to it); Windows Update is not paused.

## Reading it (with Simon)

`geno_trainer --report=night13_portable --control=03_gradient_seed_2` and the same for `night13_full`;
`python scripts/geno_judge_table.py night13_portable/02_dynaflow_g1_attempt/judge.csv` beside DF8's 01 control for G1;
the seed-2 run's training bins beside the twelfth night's `night12_cpu` report (its control, 01_gradient_long_plain).
