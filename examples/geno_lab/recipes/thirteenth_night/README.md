> **CHANGED AT LAUNCH (Dec 18, 22:28): TWO RUNS OF 5 HOURS.** Simon, 22:26: "Ok lets just run 2 longer experiments. 5
> hour each. Try to learn as much as possible and resolve the most important question... make the decision and start
> the run". Run 1 (G0's scale half, `full/`) then run 2 (G1's attempt, `portable/`), each to 5 hours, launched by
> `run_thirteenth_5h.bat`; each bar read where it was written (G0's at 3 hours, G1's at round 432), the hours past it
> a reading. The noise bar (`noise/`) waits for a day. The plan's journal (robotgpu_plan.md v8, Dec 18 22:28) has
> the reasoning.

# The thirteenth night: three runs of 3 hours (prepared Dec 18; to launch at 22:00 on Simon's go)

Simon, Dec 18: "Tonight at 10pm we will launch 3 3h runs to test what you think will be the most useful things to
test. ... I guess the answer is 1? But i also want to progress along the plan quickly." The plan is
`src/notes/robotgpu_plan.md` v8 - D15 and section 4.1 say why these three; its journal says what each run before them
found.

One after another, each with the CPU to itself - every run tonight is CPU-bound (the simulator's gradient on the CPU
fleet), and side by side each would get a third of the rounds. About 22:00 to 07:00 with the judgements.

| run | trainer | what | the question, and its bar |
|---|---|---|---|
| `full/01_gradient_database` | the twelfth night's full build | G0's scale half: N4a on the 14 LAFAN1 takes with mirrors | does the exact gradient track a database a hundred times the minute with 256 characters? The minute's success within the 3 hours passes G0's scale half; the round it comes at, against the 500 of the twelfth night's 01, is what the database costs |
| `portable/02_dynaflow_g1_attempt` | Dec 18's portable build (D20) | G1's attempt: DynaFlow+'s chunk policy, rung 3, half the flow times tracking, the floor on, scored by regime (D20), a chunk's first choice alone explored at half sigma | N4a's success on the minute's four clips at t0 = 0.99 by round 432 (N4a's control: 288); past it, to 3 hours, how its curve bends |
| `noise/03_gradient_seed_2` | the twelfth night's portable build | the twelfth night's control at seed 2 | how far two seeds of one recipe differ at equal rounds - the noise bar every twelfth-night ablation lacked |

Run 2's form is the day's readings, each by the rule in its recipe's head: DF8's 29 and 30 chose its objective (by
regime - N4a's kernels in the tracking regime, D20), and 31 and 32 its exploration (half N4a's sigma).

## Launch (on Simon's go, outside the Claude app)

Double-click `zig-out/windows/ninth/run_thirteenth.bat`. Beside it: three trainers - the twelfth night's two
(`geno_trainer_night11.exe` and `geno_trainer_night11_portable.exe`, built Dec 9 from commit ee705e02) and Dec 18's
portable one (`geno_trainer_n13_portable.exe`, from commit fe28c955 with Zig 0.18.0-dev.1829) - `lafan\`, and the run
folders `night13_full\01_gradient_database`, `night13_portable\02_dynaflow_g1_attempt` and
`night13_noise\03_gradient_seed_2`, each with its `run.zon`. The script checks they are there, starts the GPU's logger
(`gpu_log_thirteenth.bat`, every five minutes, stopped by the script at the end), then the three queues in turn.
WHY THREE TRAINERS: runs 1 and 3 are read against the twelfth night's runs, so they run on that night's very builds - a
noise bar between two seeds must differ in the seed alone, not in a compiler and nine days of code; run 2 needs
today's (D20). The lid stays open (Simon sees to it); Windows Update is not paused.

## Reading it (with Simon)

`geno_trainer_night11_portable --report=night13_noise` beside the twelfth night's `night12_cpu` report;
`python scripts/geno_judge_table.py night13_portable/02_dynaflow_g1_attempt/judge.csv` beside DF8's 01 control for G1;
the seed-2 run's training bins beside its seed 1 (`night12_cpu/01_gradient_long_plain`), bin by bin - the bar the
twelfth night's ablations, and Dec 18's by-day ones, are read against.
