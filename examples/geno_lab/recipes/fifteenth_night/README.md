# The fifteenth night (Dec 20, about 22:00)

robotgpu_plan.md v9, 4.5 and D28 (Simon, Dec 20: "Yes, run the ladder tonight"). Generation did not stand on the
fourteenth night (R3; R5: 0 of 200 rollouts stood 20 s), so the night asks why - the cheapest suspects of
`src/notes/dynaflow_vs_paper.md`, one at a time, each run one change from the one before, read at equal rounds.
Four queues, one after another (`run_fifteenth.bat`, beside the trainer in zig-out/windows/ninth):

| queue | run | its one change | the question |
|---|---|---|---|
| `night15_side` | 00_side_own_pose_filter_off, to round 432 | N14-2 (the own pose, the deviation end) with the filter off | D27's side check: is the filter what the own pose pays for? |
| `night15_control` | 01_control_ranges_middle, 3 h | N14-2 commanded from the ranges' middle (D27's form) | the form's first reading with the deviation end; the base of 02 and 03 |
| `night15_filter` | 02_filter_off, 3 h | 01 with the decision filter off (`filter = 1`) | B2: does the filter's lag hold the pose path back? |
| `night15_times` | 03_flow_times_uniform, 3 h | 02 with every flow time uniform in [0, 1) | B8: does generation learn faster with the paper's flow times? |

Each recipe's bar is written in its head. Every run ends its episodes at the deviation end (B3: the root half a metre
off its reference) and is judged at every 144th round and at its end: as a tracker (the starts, the wholes), from
noise on each judged clip's first frame (`judge_generation`), and by G2's probe in the paper's protocol (4.4's P1,
`generation_rollouts = 32`): 32 noises at once from ONE standing pose - the dance's first standing frame - the
reference held there, in five Euler steps, in one, and in five pushed at 3 m/s at 4 s: how many never fall in 20 s,
their poses' coverage of the four clips' pooled against the one-step sampler's, how many stay up under the push.
Three hours of training each, the judging on top; their queues 4.5 hours.

The trainer, `geno_trainer_n15.exe`: main at 23972d56 (Dec 20, 13:31; sha256 bb73c6d99f02f2d6...) - on Simon's
"(a) New build", relayed by the PM - so each run writes its G2 rollouts to watch (`g2_<play>_NN.zclip` and `.bvh` in
its folder, the last judgement's kept). Its condition held: the four recipes' dry runs on it equal to the morning's
(`dry_run_day` beside each `dry_run`) in every column but the minutes, at 13:48 to 13:51. The morning's build, of main
at b6c5245f (09:28; sha256 8186b5e41b3e342d...), is kept beside it as `geno_trainer_n15_morning.exe`, the fallback.
The dry run is deterministic: the control's, run twice on one binary, differed only in `training_minutes` and
`minutes`.

## Read

To be written the morning of Dec 21, with Simon.
