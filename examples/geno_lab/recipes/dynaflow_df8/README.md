# DF8: DynaFlow+'s chunk learner against N4a's control (Dec 17-18, the 4-core container)

`dynaflow_plan.md`'s DF8 and G1: the chunk learner (`robot_dynaflow_learner.Learner`) in N4a's place, behind the
recipe's own switch (`.supertrack.dynaflow`), read against N4a's control at EQUAL ROUNDS. Each folder holds a
`run.zon`; its header says what the run asks. The results, judgement by judgement, are in `dynaflow_plan.md`'s
journal (Dec 17, night: "DF8's RUNGS READ AT EQUAL ROUNDS"; Dec 18: "THE OPEN LOOP IS NOT WHAT COSTS" - whose
title claims too much, as its own correction says - and after; "THE REVIEW, AND THE NEXT TURNS" for 14 and 15).
The runs here had 4 cores, so every recipe says `physics_threads = 4`; on the laptop raise it.

Run one: `geno_trainer --run=<folder>` (built by `zbuild geno-trainer -Dtrainer-portable=true`; on this container
with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` and `--skip-kernel-check`). A `stop` file in the
folder ends a run gracefully, with a final judgement.

| run | what changes from the control | here |
|---|---|---|
| `01_n4a_control` | nothing: N4a's lt10 recipe | SuperMimic's success at round 288 (0.964); stopped at 378 |
| `02_dynaflow_h1` | DynaFlow+ at H = 1 (rung 2), the kit's plain Adam | 0.726 at round 192; ended by a restart at 261 |
| `03_dynaflow_h3` | DynaFlow+ at H = 3 (rung 3), the kit's plain Adam | 0.560 at round 375, stopped there |
| `05_dynaflow_h3_critic` | rung 3 with the critic at the window's end (5.7) | not run |
| `06_dynaflow_h3_pose` | rung 3 commanded by pose (5.3a) | not run |
| `07_dynaflow_h3_pose_from_file` | 06 started from 06's policy file | not run (its dry run reads 06's) |
| `08_dynaflow_h3_n4a_step` | rung 3 on N4a's step and warm average | 0.279 at round 48; ended by a restart at 69 |
| `09_dynaflow_h3_replanned_judge` | 08's round-48 policy, judged replanned every decision | 0.114 (10: 0.279): a policy trained on whole chunks is not rescued by replanning at play time |
| `10_dynaflow_h3_plain_judge` | 08's round-48 policy, judged as 08 judged it | 0.279, 08's own to the digit |
| `11_dynaflow_h3_time_per_chunk` | 08 with a flow time a chunk (`draws.time_per_chunk`) | 0.298 at round 96 |
| `12_dynaflow_h3_n4a_step_again` | 08 again, 11's control | 0.377 at round 96 |
| `13_dynaflow_h2` | 08 at H = 2 | written, not run |
| `14_dynaflow_h3_tracking_share` | 12 with half the flow times in [0.95, 1) (`draws.time_draw`) | 0.337 at round 48 (12 there: 0.279) - the walk's 0.74; round 96 in the journal |
| `15_dynaflow_h3_half_exploration` | 12 with the exploration's sigma 0.05 | 0.187 at round 48 (12 there: 0.279); round 96 in the journal |

09 and 10 start from `chunk_policy_08_round48.znet` in their own folder: 08's `chunk_policy.znet` as its round-48
judgement wrote it (the file is not kept here: copy any judged rung-3 tracker policy's file under that name to rerun
them). 07 starts from 06's file (`../06_dynaflow_h3_pose/chunk_policy.znet`).

Before running 06 or 07: a pose policy is judged in other ranges than it trained in, and explored otherwise than
its control (the journal's review, R1 and R5) - `dynaflow_plan.md` 12.6's turn 2 mends both.
