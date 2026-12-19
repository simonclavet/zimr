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

A RUN STARTED AGAIN IN ITS FOLDER CARRIES ON (Dec 18) from its last judgement: `chunk_policy.znet`, written at each
judgement, holds the policy, where the run stood (its rounds, its minutes, its average's updates) and what its rows
mean (the features' normaliser, the rule's numbers, the rotation boxes). The next window draws what an uninterrupted
run's would. NOT carried: the optimiser's moments, and the fleet's episodes (every character starts on its
reference) - so a run carried on is not, round for round, the run left alone. A recipe changed since in what the rows
mean is refused by the number that differs; a policy file from before a run could be carried on is refused by name
(move it away to start over). The runs in the table below were each one process, start to end, but 21 and 22:
each carried on from its round 48 (the container stopped between two turns).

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
| `18_dynaflow_h3_floored` | 12 with T's floor on | 0.289 51 | 0.355 42 | | | | | |
| `19_dynaflow_h3_all_tracking` | 12 with every flow time in [0.95, 1): a tracker only | 0.383 44 | 0.420 35 | 0.532 25 | | | | |
| `20_dynaflow_h1_all_tracking` | 19 at H = 1: the learner asked what N4a's is | 0.358 43 | 0.592 20 | 0.593 21 | 0.696 12 | | | |
| `21_dynaflow_h3_all_tracking_half_exploration` | 19 with the exploration's sigma 0.05 | 0.437 38 | 0.553 27 | 0.611 23 | | | | |
| `22_dynaflow_h2_all_tracking` | 19 at H = 2 | 0.433 41 | 0.509 34 | 0.565 20 | | | | |
| `23_dynaflow_h1_all_tracking_kernels` | 20 scored by N4a's kernels (`objective = .kernels`) | 0.484 33 | 0.599 23 | 0.800 8 | | | | |
| `24_dynaflow_h3_tracking_share_pose` | 14 commanded by pose (after 12.6's 2a and 2b) | 0.095 55 | | | | | | |
| `25_dynaflow_h3_all_tracking_first_explored` | 19 with a chunk's first choice alone explored | 0.403 39 | | | | | | |
| `26_dynaflow_h3_tracking_share_pose_generation` | 24 with generation judged too (12.6's 3a) | next | | | | | | |
| `23` on the laptop (Dec 18) | 23 again from its recipe, 7 threads | 0.499 29 | 0.613 20 | 0.841 6 | 0.874 5 | | | |
| `25` on the laptop (Dec 18) | 25 again from its recipe, 7 threads | 0.410 37 | 0.497 27 | 0.597 21 | | | | |
| `27_dynaflow_h1_all_tracking_no_rate` | 20 with the choice's rate off | 0.390 44 | 0.532 24 | 0.599 20 | 0.680 12 | | | |
| `28_dynaflow_h1_all_tracking_no_aux` | 20 with every aux term off | 0.332 46 | 0.572 22 | 0.612 22 | 0.686 12 | | | |
| `29_dynaflow_h3_g1_attempt` | G1's attempt as the thirteenth night's run 2 has it, on the chunk terms | 0.364 49 | 0.480 31 | 0.522 25 | 0.570 24 | | | |
| `30_dynaflow_h3_g1_attempt_by_regime` | 29 scored by regime (D20: N4a's kernels in the tracking regime) | 0.403 39 | 0.484 32 | 0.517 26 | 0.598 24 | | | |
| `31_dynaflow_h3_g1_attempt_by_regime_first_half_sigma` | 30, a chunk's first choice alone explored at half sigma | 0.424 40 | 0.555 26 | 0.605 25 | 0.687 21 | | | |
| `32_dynaflow_h3_g1_attempt_by_regime_every_half_sigma` | 30, every choice explored at half sigma | 0.484 36 | 0.517 32 | 0.616 22 | 0.662 20 | | | |

From Dec 18 the runs are read on the laptop (16 threads; the container's rounds took about ten times as long) and
journaled in `src/notes/robotgpu_plan.md` v8's section 10 (its D19: one journal). What 23 to 30 found: 23's rule
passed far - DynaFlow+'s chunk terms are what its H = 1 tracker lacked against N4a's; 27 and 28 say the aux terms are
not that cost, the squared term is; v8's D20 then scores the tracking regime by N4a's kernels, and 29 against 30 found
it ahead by a hair at H = 3 with half the windows tracking.

## What the ladder says (18, 19, 20; `dynaflow_plan.md`'s journal, Dec 18: "THE LADDER READ")

- ASKED ONLY TO TRACK, A DECISION AT A TIME (20), DynaFlow+'s learner is level with N4a's control at round 96 (0.592
  against 0.581; 20 falls against 23) and 0.16 behind it at rounds 48 and 144. The control is flat from 48 to 96 and
  then jumps a clip at a time; 20 reads as the control some 24 to 48 rounds late, or as a plateau - its round 192
  says which (`dynaflow_plan.md` 12.6 has the rule, written before the judgement). AT ROUND 192: 0.696 against
  0.898, 12 falls against 3 - under that rule's line (0.70) by 0.004, so 23 asks whether DynaFlow+'s objective is
  what it lacks: 20 again, its window scored by N4a's own tracking kernels.
- THE CHUNK COSTS A TRACKER 0.17 at round 96 and 0.06 at 144 (19 against 20), where at round 48 the two were level.
  21 and 22 asked what in it does: THE EXPLORATION CARRIED OPEN LOOP - at half N4a's sigma the H = 3 tracker is
  level with the H = 1 tracker at round 144 (21: 0.611 against 20's 0.593) - and the H = 2 tracker sits between the
  two at every judgement (22).
- THE FLOW TIME's SPREAD IS THE LARGEST COST FOUND: every window tracking, the learner leads its U(0, 1) twin at
  rounds 96 and 144 at both chunk lengths (20 against 02: 0.592 and 0.593 against 0.417 and 0.486; 19 against 12 and
  03: 0.420 and 0.532 against 0.347 and 0.366).
- THE CURVES JUMP A CLIP AT A TIME, so two runs' order at one round is not their order at the next: read two
  judgements before building on a difference.
- T's FLOOR changes nothing that these rounds measure (18 against 12: 0.025 behind at round 48, 0.008 ahead at 96):
  by 12.6's rule it stays on - the guard it is, at no cost.

One policy, two judges (08's at round 48): `10_dynaflow_h3_plain_judge` 0.314 49, as 08 judged it;
`09_dynaflow_h3_replanned_judge`, replanned every decision, 0.251 49 - a policy trained on whole chunks is not
rescued by replanning at play time.

Written, not run: `05_dynaflow_h3_critic` (the critic at the window's end, 5.7), `06_dynaflow_h3_pose` (rung 3
commanded by pose, 5.3a), `07_dynaflow_h3_pose_from_file` (06 started from 06's policy file), `13_dynaflow_h2` (H = 2
under U(0, 1); 22 asks its question of a tracker first), `17_dynaflow_h1_n4a_step` (02 on N4a's step: 20 against 02
says what the spread costs at H = 1 nearly as well, N4a's step having changed nothing at H = 3).

T's FLOOR (`dynaflow.floor_terms`, Dec 18): on by default, and on in G1's attempt. Every recipe that ran before it
says `floor_terms = false`, the objective it ran with; the ladder's own rungs (19 to 22) say it too, so that each is
one switch from its neighbour.

09 and 10 start from `chunk_policy_08_round48.znet` in their own folder: 08's `chunk_policy.znet` as its round-48
judgement wrote it (the file is not kept here: copy any judged rung-3 tracker policy's file under that name to rerun
them). 07 starts from 06's file (`../06_dynaflow_h3_pose/chunk_policy.znet`).

Before Dec 18's noon, a pose policy was judged in other ranges than it trained in, and explored otherwise than its
control (the journal's review, R1 and R5); `dynaflow_plan.md` 12.6's turn 2 mended both (2a, 2b) - run 06 and 07
on a trainer built since.

WHERE THE RUNS STOOD when the work moved to Simon's machine (Dec 18; `dynaflow_plan.md`'s journal, "GENERATION JUDGED"
and "THE RUNS' LAST NUMBERS"): 23 tracks at round 96 as 20 did (0.599 against 0.592), and at round 144 is at 0.800, 8
falls, past the control's 0.751 there and 0.21 past 20; its rule reads the mean of rounds 144 and 192 against 0.735,
which round 192 misses only below 0.670: N4a's SuperMimic term as the objective is, so far, what the H = 1 tracker
lacked. 24, commanded by pose, is at 0.095 at round 48, below its own servo holding the start pose (0.172) and 0.21
behind 14, and it trains away from its reference: its window's tracking distance rises from 2.43 at round 1 to about 3.0
by round 61, where 14's stayed between 1.30 and 1.51 - the pose path is to be read before any run commands by pose (the
journal lists what, in order). 25 is at 0.403, 39 falls, at round 48, between 19 (0.383) and 21 (0.437). The runs
stopped at rounds 179, 89 and 62, none at its rule's round: each recipe's head has its rule, to be read on runs started
again. 26 is 24 with generation judged (12.6's 3a): its generation.csv holds a row a clip and a mode at each judgement.
