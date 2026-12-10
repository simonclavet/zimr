# The twelfth night: 48 hours, two lanes (prepared Dec 9, 20:50-21:30)

Simon, Dec 9: "Make a run that will last 48 hours. Make as many small ablations as you think will be interesting to
look at... Have some runs that you think will need more time take more time... Don't interfere with this run after it
is started... We will look at the results together when I come back."

The eleventh night's recipes (`../eleventh_night`, dry-run Dec 9 19:45), with its long runs made longer and four
ablations added. Same two trainers, built at 19:32 and 19:44 from the tree of the commit that adds this folder (no rebuild). Launched by
double-clicking `zig-out/windows/ninth/run_twelfth.bat`, which starts lane C's script and the GPU's logger beside it.

## The three long runs (the most promising avenues)

| lane | run | hours | the question |
|---|---|---|---|
| G | `gpu_b/04_gradient_database` | 18 | the simulator's exact gradient on all 14 LAFAN1 takes (95.7 min with mirrors): does it scale? |
| C | `cpu/02_gradient_pushes` | 16 | the exact gradient under the foundation's pushes: does it stay up and keep tracking? |
| G | `gpu_b/03_mean_flow_long` | <= 13 | the default flow (mean flow + gain column + funnel) at 480,000 updates: slip and get-ups vs. its hour |

## The medium runs

| lane | run | hours | the question |
|---|---|---|---|
| G | `gpu_a/00_world_model_cpu` | 3 | the world model's gradient on the same CPU fleet and task as `cpu/01` (D5): which teaches faster? |
| C | `cpu/01_gradient_long_plain` | 3 | the second gradient hour, three hours, beside `gpu_a/00` (CPU shared 8 + 8 threads) |
| G | `gpu_a/01_states` | ~7.5 | the activity labels (KL) from scratch, the tenth night again: does a labelled walk stay up? Then `--keep-flow` |
| G | `gpu_b/02_tracker_minute` | 6 | the world-model tracker (the foundation) on the minute: the bar for the exact gradient |
| C | `cpu/03_gradient_512` | 8 | 512 characters and 16 regression steps: is the gradient's own noise the limit? |

## The ablations (lane C, 2 h each, one setting changed from `cpu/01`; read at EQUAL ROUNDS)

04 no survival term · 05 32 regression steps · 06 PODS step doubled (0.16) · 07 windows of 64 · 08 half the
exploration · 09 regression in the choice's space · **10 the control with seed 2 (the noise bar for all of them)** ·
11 PODS step halved (0.04) · 12 windows of 16 · 13 no stiffness in the action.

They run in lane C's hours 27 to 47, beside `gpu_b/04` (also on the CPU fleet): both lanes then share the CPU, as
`cpu/01` and `gpu_a/00` do in hours 0 to 3. Rounds per hour differ between the two settings; compare at equal rounds.

## Reading it (with Simon, on his return)

`geno_trainer --report=<folder> --control=<run>` for each run against its control (the day plan's morning commands,
`src/notes/day_plan_dec9.md`): the judge's rows (`judge.csv`), the training's falls (`log.csv`), the console's two
gradient lines, the flows' curves and their 24 rollouts. `night12_gpu_log.csv`: the GPU's power cap, every 5 minutes.
Each run's `run.zon` states its question, its numbers and its bar. The queues skip a run that fails on its own and
retry one the machine failed, so a missing result means a run that failed: its `console.txt` says why.
