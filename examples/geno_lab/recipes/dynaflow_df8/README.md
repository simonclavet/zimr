# DF8: DynaFlow+'s chunk learner against N4a's control (Dec 17-18, the 4-core container)

`dynaflow_plan.md`'s DF8 and G1: the chunk learner (`robot_dynaflow_learner.Learner`) in N4a's place, behind the
recipe's own switch (`.supertrack.dynaflow`), read against N4a's control at EQUAL ROUNDS. Each folder holds a
`run.zon`; its header says what the run asks. The results, judgement by judgement, are in `dynaflow_plan.md`'s
journal - read them from its Dec 18 entry "THE INSTRUMENT; DF8 READ AGAIN" back: the entries before it compared runs
on the whole clips, which this table no longer does - and what the next runs are for is its section 12.6.
The runs here had 4 cores, so every recipe says `physics_threads = 4`; on the laptop raise it.

Run one: `geno_trainer --run=<folder>` (built by `zbuild geno-trainer -Dtrainer-portable=true`; on this container
with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` and `--skip-kernel-check`). A `stop` file in the
folder ends a run gracefully, with a final judgement.

## How a run is read

A judgement writes two kinds of rows a clip into `judge.csv`: a row of MANY STARTS along the clip (20 for the dance,
18 the get-up, 11 the walk, 11 the run - 60 in all) and the clip's `/whole` row, ONE episode from its first frame.
N4a's success - G1's bar - is the whole rows': every clip completed, their mean normalised return 0.82 or more. But
four episodes compare nothing: a clip's whole number moves by tenths between two judgements of one run. TWO RUNS ARE
COMPARED ON THE STARTS, at equal rounds:

    python3 scripts/geno_judge_table.py <run folder>/judge.csv [more]

prints each judgement's normalised return over every start and the starts that fell. The numbers below are those:
the return, then the falls of 60.

| run | what it asks | round 48 | 96 | 144 | 192 | 240 | 288 | 336 |
|---|---|---|---|---|---|---|---|---|
| `01_n4a_control` | N4a's lt10 recipe (success at 288) | 0.519 38 | 0.581 23 | 0.751 11 | 0.898 3 | 0.907 2 | 0.910 3 | 0.910 3 |
| `02_dynaflow_h1` | DynaFlow+ at H = 1 (rung 2), the kit's plain Adam | 0.291 46 | 0.417 38 | 0.486 29 | 0.563 21 | 0.575 21 | | |
| `03_dynaflow_h3` | DynaFlow+ at H = 3 (rung 3), the kit's plain Adam | 0.308 50 | 0.357 45 | 0.366 43 | 0.418 37 | 0.460 26 | 0.492 25 | 0.535 27 |
| `08_dynaflow_h3_n4a_step` | rung 3 on N4a's step and warm average | 0.314 49 | | | | | | |
| `12_dynaflow_h3_n4a_step_again` | 08 again (08 ended at 69) | 0.314 49 | 0.347 46 | | | | | |
| `11_dynaflow_h3_time_per_chunk` | 12 with a flow time a chunk | 0.286 46 | 0.349 48 | | | | | |
| `14_dynaflow_h3_tracking_share` | 12 with half the flow times in [0.95, 1) | 0.302 51 | 0.379 36 | | | | | |
| `15_dynaflow_h3_half_exploration` | 12 with the exploration's sigma 0.05 | 0.304 46 | 0.407 36 | | | | | |
| `18_dynaflow_h3_floored` | 12 with T's floor on | running | | | | | | |
| `19_dynaflow_h3_all_tracking` | 12 with every flow time in [0.95, 1): a tracker only | running | | | | | | |
| `20_dynaflow_h1_all_tracking` | 19 at H = 1: the learner asked what N4a's is | running | | | | | | |
| `17_dynaflow_h1_n4a_step` | 02 on N4a's step | next | | | | | | |

One policy, two judges (08's at round 48): `10_dynaflow_h3_plain_judge` 0.314 49, as 08 judged it;
`09_dynaflow_h3_replanned_judge`, replanned every decision, 0.251 49 - a policy trained on whole chunks is not
rescued by replanning at play time.

Written, not run: `05_dynaflow_h3_critic` (the critic at the window's end, 5.7), `06_dynaflow_h3_pose` (rung 3
commanded by pose, 5.3a), `07_dynaflow_h3_pose_from_file` (06 started from 06's policy file), `13_dynaflow_h2`.

T's FLOOR (`dynaflow.floor_terms`, Dec 18): on by default from 18 on. Every recipe that ran before it says
`floor_terms = false`, the objective it ran with.

09 and 10 start from `chunk_policy_08_round48.znet` in their own folder: 08's `chunk_policy.znet` as its round-48
judgement wrote it (the file is not kept here: copy any judged rung-3 tracker policy's file under that name to rerun
them). 07 starts from 06's file (`../06_dynaflow_h3_pose/chunk_policy.znet`).

Before running 06 or 07: a pose policy is judged in other ranges than it trained in, and explored otherwise than
its control (the journal's review, R1 and R5) - `dynaflow_plan.md` 12.6's turn 2 mends both.
