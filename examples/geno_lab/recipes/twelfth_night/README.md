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

## Read (Dec 18, with Simon back) - what ran, and what it found

THE MACHINE CUT THE NIGHT AT 34 HOURS. The lid was closed at 08:23 on Dec 11 ("Reason: Lid"); Modern Standby slept
the laptop through both trainers' keep-awake requests until 03:41 on Dec 12, when Windows Update woke it and restarted
it 15 s later. Nothing resumed after the boot. And from 09:58 on Dec 10 the GPU ran under its SOFTWARE POWER CAP
(`clocks_event_reasons` 0x4, about 24 W against 61 to 66 W before): 68% of the log's samples, all of G02 and G03.

| run | state | what it found |
|---|---|---|
| G00 world model, CPU fleet (D5) | finished 3.1 h | the judge's ceiling (511 s, 4 of 4 clips) at iteration 1,000, 40 min; at 3 h joints 3.6 deg, bodies 2.2 cm, return 0.98; 31% back from 1 m/s pushes it never trained on |
| C01 exact gradient, plain (D5's other half) | finished 3.0 h | the ceiling at iteration 2,000, 131 min; at 3 h joints 2.5 deg, bodies 3.6 cm, return 0.98; 18% back at 1 m/s. Per iteration level with G00, per minute slower (3.90 s a round against 2.36, the CPU shared) |
| C02 exact gradient under pushes (G0) | finished 16.1 h | the judge at its ceiling throughout; recovery the best yet - half-way speed 1.96 m/s at 8 h, 88% back at 1 m/s, 48% at 2 m/s. Then it TURNED JITTERY: from about 9 h the action's rate in recoveries 1/s to 8-12/s, training falls 0.005/s to 0.018/s, joints 3.4 to 8.1 deg, 1 m/s 88% to 64%. N4a differentiates only SuperMimic's tracking and the soft fall - the action-rate penalty is in its reward and not in its gradient |
| C03 512 characters, 16 steps | finished 8.1 h | better per iteration in 28 of 32 bins; 0.0010-0.0016 falls/s from iteration 4,000 |
| C04 no survival term | finished 2.1 h | worse in 13 of 30 bins: survival counts |
| C05 32 regression steps | finished 2.1 h | better in 16 of 26 bins, 35% more time a round |
| C06 PODS step doubled (0.16) | finished 2.1 h | better in 13 of 31 bins at the same cost a round |
| C07 windows of 64 | 20 min, cut by the sleep | unread |
| C08-C13 (half noise, choice-space labels, SEED 2, half step, windows of 16, no stiffness) | never started that night | the seed-2 control is missing, so every + and - above reads counting errors alone. All but seed 2, and C07 again, ran short on Dec 18 (`day18_ablations`): read Dec 24, `robotgpu_plan.md` 4.26 i, B7 |
| G01 KL states (the tenth night again) | finished 7.3 h | slip raw 0.79 cm a frame (shown 0.25), novelty 1.89; from lying frames 20 of 24 rise but slowly (median 13.9 s, the takes 4.1 s); from simulated falls the rollouts start 65 cm from the body (snap 62 m/s); `flow_page.zflow` kept |
| G02 the foundation on the minute | finished 6.2 h | flat at 1.6-2.0 s judged for 3,000 iterations, then 3.2, 6.2, 39.6 s; 2 of 4 clips at 6 h, 34% back at 1 m/s - an order slower than G00's recipe, which differs from it in about ten features |
| G03 the mean flow, 480,000 updates | cut at 375,000 | slip 0.74-0.92 cm a frame and jitter 0.13-0.18 FLAT from about 25,000 updates (the phase's first 50 minutes) to the end |
| G04 the exact gradient on the 14 takes (G0's scale half) | never started | unanswered |

The conclusions, and what they change, are in `src/notes/robotgpu_plan.md` (v8).
