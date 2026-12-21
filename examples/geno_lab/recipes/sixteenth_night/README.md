# The sixteenth night (Dec 21) - PROPOSED

robotgpu_plan.md v9, 4.10. Launched only on Simon's "go" (`run_sixteenth.bat`, through Explorer), until 07:00 on Dec 22.

The fifteenth night's control (N15-1: the minute, commanded from the ranges' middle, the deviation end) with ONE CHANGE
a run, read beside N15-1 at equal rounds - the two levers Dec 21 found for the result Simon looks at on the page (Dec 21: "get up smoothly and reliably after getting shoved on the ground, and have him stumble realistically and keep standing when pushed just a bit"):

| run | change | the question |
| --- | --- | --- |
| 01_pushed_control | the foundation's pushes (0.5 a second, 0.5 to 5 m/s, opening over 1.5 h) | does it take a push - stumble and stay up? N15-1: 0 to 1 of 32 stayed up under G2's 3 m/s push, generating |
| 02_push_fall_rise | 01's pushes, the trackers' return lane (6 s to rise after a loss, a return after 0.5 s held, a quarter of the episodes begun lying under a standing reference) and 03's get-up database | Simon's goal whole: back up after a shove to the floor, a stumble and stay up after a small push |
| 03_minute_and_getups | the get-up database (four fallAndGetUp takes, 20.8 min) beside the minute, the fall's leash from the standing frames | does it rise more often and more variously? N15-1 rose from 22 of 32 limp falls, 29 of 32 from lying |

Every run with the recovery probe on (while tracking: pushes of 0.5, 1, 1.5 and 2 m/s, four directions - how many
recover their tracking): Simon's "keep standing when pushed just a bit", read run beside run.

Why these two: N15-1, judged on Dec 21 by `--judge-saved`, already gets up (22 of 32 limp falls, 69%) where the
dedicated get-up run (N15-3) rose from 7 - on a fall's leash under half the control's, its clips' median root a lying
one (`track.MetresFrom`, built Dec 21: measured from its standing frames, a get-up take's metres are the dance's within
2%). And N15-1 never trained with a push, and it shows: on the page's own show (the shove probe, Dec 21: Geno built as
the page builds him, 5 s tracking, then shoved in eight directions) it kept standing 1 time of 8 at 1 m/s and never at
2 m/s or more - down within 1.6 s, wherever its reference is (re-placed on it every decision, 2 of 8). Every one that
went down rose and tracked on, in 8 to 11 s. (Read on the page Dec 21 morning as "it takes them": the browser tool's
click never fired the push button.)

Why the pushes should work: the twelfth night trained the same teacher - the simulator's gradient, from nothing, 256
characters - with exactly these pushes and without. By its third hour, the pushed run fell 5 times in 132 pushes at
1 m/s, 7 at 2 m/s and 10 at 3 m/s; the unpushed run fell 79, 103 and 110 times (night12_cpu's recovery.csv).

Every recipe dry-run on Dec 21's trainer (geno_trainer_n16.exe): 8 rounds each, judged, exit 0 - the pushes at the
foundation's in 01 and 02, off in 03; the return lane in 02; the leash from the standing frames in 02 and 03; the recovery probe in each.

## Read

(After the night.) In this order, each run beside N15-1 at equal rounds:
1. Its recovery probe's last lines (`recovery.csv`, "recovery probe, the learner's actor"): how many of the pushes at
   0.5 to 2 m/s it stayed up through - "keep standing when pushed just a bit".
2. G2's pushed line (how many of 32 stay up under a 3 m/s push, generating) and its 5-step line.
3. The get-ups from limp falls and from lying (`--judge-saved` reads them again where the night's judgement did not).
4. The page's shove probe (robot_dynaflow_tests, `-Dtest-report`) on the best run's player, once it is in the asset
   table - the page's own show, shoved and risen.
