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

The trainer, `geno_trainer_n15.exe` (sha256 8a09f997f12cab34...): the get-up probe from lying (GU1) and from 32
limp falls (GU3's first item, `getup_fall_rollouts`), each rollout watched 20 s whole and a stand held on the floor;
the get-up motion's clip fixed (below) and its weights tag its own - built at 16:32 from main d8a2c164 and this
commit's changes to the trainer's files, on Simon's "(a) New build" and "(a) Swap it in", relayed by the PM. Each run
writes its G2 rollouts to watch (`g2_<play>_NN.zclip` and `.bvh` in its folder, the last judgement's kept), and the
get-up run its get-ups (`g2_getup_NN` from lying, `g2_fallen_NN` from the falls). Its gates held at 16:35 to 16:41: the
three unchanged recipes' dry runs equal to the morning's (`dry_run_day` beside each `dry_run`) in every column but the
minutes, and the get-up run's dry run whole (both probes, every rollout watched its 20 s, the untrained policy 0 of 32
from each). Kept beside it: the build before the probe's two fixes (`geno_trainer_n15_1fa1c672.exe`, whose probe
could not count a stand - below) and, FOR THE FIRST THREE RUNS ONLY - on either, the get-up run would train on the
dance - the G2V build (`geno_trainer_g2view.exe`, sha256 bb73c6d99f02f2d6...) and the morning's
(`geno_trainer_n15_morning.exe`, b6c5245f, sha256 8186b5e41b3e342d...).
UNTIL 07:00 ON DEC 21 (Simon, at the launch: "Make it run until 7am tomorrow. Keep it running if there is time
left"): `run_fifteenth.bat` caps each queue's hours by the time left to 07:00, worked out when its turn comes
(`:hours_left`, PowerShell's clock; checked: 4.5 and 1.5 kept, 20 capped to the 9.24 h left at 21:45, a past hour 0).
At its deadline the queue asks the running trainer to stop, which saves and ends; a queue whose turn comes after 07:00
starts nothing. With the runs' own lengths (about 3.5 h, 1 h, 3.5 h, 3.5 h with their judging) the filter run is the
one cut, after about 1.3 h; the queue ends before 07:00 only if runs fail.
THE LIMP FALLS OFF TONIGHT (17:24): the get-up run's recipe has `getup_fall_rollouts = 0`. Measured after the gate: a
limp fall twists 20 to 23 of Geno's balls out of the rotation boxes the get-up clip makes, the worst by 3.2 to 3.5 rad -
a pose no body holds, which any pose command (always a place inside the boxes) snaps back: the bodies thrown 2 m up.
The falls are read tomorrow, eased into the boxes first, on the night's saved policy (`--judge-saved`). The get-up
run's dry run on tonight's trainer with them off: whole, the lying start's rollouts all watched their 20 s.
THE PROBE's TWO FIXES (Dec 20, 15:40 to 16:35): (1) `track.Judging` gives every judged fleet the judge's task, whose
episodes end at SuperMimic's fall measured against the held reference - so a body rising off the lying reference was
ended as fallen and the probe could never count a stand (last night's policy: 18 of 32 ended so), and a clip of limp
falls, whose metres are measured from lying, ended every fall at its first decision; the probe now puts every limit
past reach on the judged fleet itself, after it is made. (2) A stand is held on the floor (some body's lowest point
within 5 cm of it): an untrained policy flung limp-fallen bodies 2 m into the air, and their heads counted.
THE GET-UP MOTION's CLIP, FIXED: `task.motion = .getup` had trained on the DANCE labelled the get-up - the trainer took
a motion's clips as the first of Geno's four (`lab.GenoMotion.clipPlaces` now says where each sits, and the get-up's
weights tag is its own); no recipe before tonight's get-up run had asked for that motion alone. The dry run is
deterministic: the control's, run twice on one binary, differed only in `training_minutes` and `minutes`.

## Read

Read the morning of Dec 21, with Simon. The night ran 21:47 to 07:01, the queue as written: the get-up run 3.69 h,
the side check 20.8 min, the control 3.62 h, the filter off stopped at its 07:00 deadline after 1.57 h (round 1935).
No crash, no restart. G2's line below is its 32 rollouts from standing, free, five steps: how many never fell in 20 s.

| run | read |
|---|---|
| `night15_getup` (get-ups) | GET-UPS FROM NOISE: from the get-up's lying frame 411, 1 to 5 of 32 stood from round 2736 on (16% at its best, 2 of 32 at the last, round 4346), 1.5 to 4.7 m apart, in 7 to 18 s; no rollout ended early. The final policy judged Dec 21 from the limp falls (kept in their boxes, stopped at their limits, at rest): 7 of 32 stood (22%), in 11.9 s (spread 4.7 s), 5.0 m apart - each place measured from its own start (the first reading's 3.4 m measured where the falls lay; Dec 21's review). The kept rollouts rise - two to kneeling, two to standing height - and sink back: it gets up, and falls again, as its takes do. As a tracker the get-up whole completed, 0.905, bodies 4.5 cm; from standing, free, 0 of 200 stay up |
| `night15_control` | THE BEST GENERATION YET: G2's line 5 to 13 of 32 from round 1584 on, 11 of 32 (34%) at the last (4245), coverage up to 0.156 (N14-2: 0 of 200); every clip tracked whole - dance 0.960, get-up 0.907, walk 0.992, run 0.988 |
| `night15_filter` | THE FILTER OFF LOSES: G2's line 0 to 1 of 32 to round 1935, where the control had 4 to 7 at the same rounds, at half its coverage; its tracking a little below the control's. B2 answered: the decision filter stays |
| `night15_side` | MIXED at round 432 against N14-2 (the own pose with the filter on): the dance tracked closer (bodies 10 cm against 20), the get-up and the run worse; the filter does not explain the own pose's cost - and the ranges' middle (the control) now leads it |

Captures to watch: each run's `g2_*_NN.bvh` in its folder (the last judgement's kept rollouts); the get-up policy's
from the falls in `zig-out/windows/ninth/g2_view/n15_getup_final/`.
