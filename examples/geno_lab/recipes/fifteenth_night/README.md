# The fifteenth night (Dec 20, about 22:00)

robotgpu_plan.md v9, 4.5 and D28 (Simon, Dec 20: "Yes, run the ladder tonight"). Generation did not stand on the
fourteenth night (R3; R5: 0 of 200 rollouts stood 20 s), so the night asks why - the cheapest suspects of
`src/notes/dynaflow_vs_paper.md`, one at a time, each run one change from the one before, read at equal rounds.
Four queues, one after another (`run_fifteenth.bat`, beside the trainer in zig-out/windows/ninth) - the get-up run
FIRST (Simon: "(a) Get-up first", relayed by the PM), so that a night cut short still holds it:

| queue | run | its one change | the question |
|---|---|---|---|
| `night15_getup` | 03_getup_database, 3 h | 01's form on the get-ups alone: the get-up clip and the get-up database (four fallAndGetUp takes, 20.8 min), mirrored | 4.8: can DynaFlow+ generate a variety of get-ups from noise, in physics? Judged by GU1, the get-ups from a lying pose |
| `night15_side` | 00_side_own_pose_filter_off, to round 432 | N14-2 (the own pose, the deviation end) with the filter off | D27's side check: is the filter what the own pose pays for? |
| `night15_control` | 01_control_ranges_middle, 3 h | N14-2 commanded from the ranges' middle (D27's form) | the form's first reading with the deviation end; the base of 02 and 03 |
| `night15_filter` | 02_filter_off, 3 h | 01 with the decision filter off (`filter = 1`) | B2: does the filter's lag hold the pose path back? |

THE LAST RUNG SWAPPED (Simon, Dec 20, relayed by the PM: "(a) Swap it in"): the paper's flow times
(`times/03_flow_times_uniform.zon`, dry-run, kept) move to tomorrow; the get-up run takes their place - the focus Simon
set the same afternoon (robotgpu_plan.md 4.8: "a dynaflow+ setup proving that we can generate a variety of getups from
noise, in physics").

Each recipe's bar is written in its head. Every run ends its episodes at the deviation end (B3: the root half a metre
off its reference) and is judged at every 144th round and at its end: as a tracker (the starts, the wholes), from
noise on each judged clip's first frame (`judge_generation`), and by G2's probe in the paper's protocol (4.4's P1,
`generation_rollouts = 32`): 32 noises at once from ONE standing pose - the dance's first standing frame - the
reference held there, in five Euler steps, in one, and in five pushed at 3 m/s at 4 s: how many never fall in 20 s,
their poses' coverage of the four clips' pooled against the one-step sampler's, how many stay up under the push.
Three hours of training each, the judging on top; their queues 4.5 hours.

The trainer, `geno_trainer_n15.exe` (sha256 1fa1c672f3818771...): GU1, the get-up probe, its rollouts watched 20 s;
the get-up motion's clip fixed (below) and its weights tag its own - built at 14:47 from main 44ff3397 and this commit's
changes to `robot_lab.zig` and `robot_dynaflow_trainer.zig`, on Simon's "(a) New build" and "(a) Swap it in", relayed
by the PM. Each run writes its G2 rollouts to watch (`g2_<play>_NN.zclip` and `.bvh` in its folder, the last
judgement's kept), and the get-up run its get-ups from noise (`g2_getup_NN`). Its gates held at 14:48 to 14:53: the
three unchanged recipes' dry runs equal to the morning's (`dry_run_day` beside each `dry_run`) in every column but the
minutes, and the get-up run's dry run whole (its probe 32 rollouts of 20 s from the get-up's frame 411). Kept beside
it, FOR THE FIRST THREE RUNS ONLY - on either, the get-up run would train on the dance: the G2V build
(`geno_trainer_g2view.exe`, sha256 bb73c6d99f02f2d6..., the three equal on it too) and the morning's
(`geno_trainer_n15_morning.exe`, b6c5245f, sha256 8186b5e41b3e342d...).
THE GET-UP MOTION's CLIP, FIXED: `task.motion = .getup` had trained on the DANCE labelled the get-up - the trainer took
a motion's clips as the first of Geno's four (`lab.GenoMotion.clipPlaces` now says where each sits, and the get-up's weights tag is its own); no recipe before
tonight's get-up run had asked for that motion alone. The dry run is deterministic: the control's, run twice on one
binary, differed only in `training_minutes` and `minutes`.

## Read

To be written the morning of Dec 21, with Simon.
