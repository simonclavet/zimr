# The sixteenth night (Dec 21) - ONE POLICY

Simon, Dec 21: "The goal now is to train tonight one very powerfull dynaflow+ model that can both get up from falls,
resist perturbations, dance randomly when we toggle a checkbox, and walk in a desired direction when we use wasd or left
stick on a controler." robotgpu_plan.md v9, 4.11. Launched only on Simon's "go" (`run_sixteenth.bat`, through Explorer),
until 07:00 on Dec 22: one run, `one_policy/01_one_policy.zon`, from nothing, queue `night16_one`. It started at
23:15 on Dec 21.

What each of the four needs, and where it comes from in training:

| at play | in training |
| --- | --- |
| dance when the box is ticked | the order's style, read off each clip: dance2's subjects 3 and 5, and the minute's dance |
| walk where W A S D or the stick sends him, stop when they let go | the order's path - where the clip's own root is over the next second - on walks with turns, a walk that stops and starts, ten seconds of standing, runs |
| get up | three fall-and-get-up takes, and a fifth of the episodes begun on a body fallen limp in Geno's own physics |
| take a shove | a push every 3 s, 0.5 m/s at first and up to 5 as they are borne, the reference pushed with him |

And what the day's tests found missing, whatever he is asked (the plan's journal, Dec 21, 18:39 to 19:31):

| found | tonight |
| --- | --- |
| he falls where nobody puts him back on a clip | half the episodes begin on a body another episode left (`carry_on`) |
| played from noise he looks at his own guess again and again, a loop no window trained; in one look from little noise he keeps his feet, and obeys nothing | 45 of 100 characters act a window exactly as at play (`rehearsal`): two in three in one look from a quarter of the noise, the third in five looks from all of it |
| the pushes never opened past 0.6 m/s: their brake counted every reference lost, and he loses his every 2 s, on his feet | the brake counts falls alone (`brake_counts_falls`) |
| sent another way he stops, and never sets off again (the 45-minute trial of this recipe, 22:11 to 22:59): the walks and runs held 8 starts from standing in five minutes | three more pieces of the same takes, a minute with 11 starts, every way round - added after the trial, their gain not tried |

How he is played: on his feet in one look from a quarter of the noise, down in five looks from all of it. The bars,
written before the run, are the recipe's head. The page he is shown on: geno_lab, its "steer" mode.

## Read

(After the night.) In this order:
1. The last judgement in `night16_one/01_one_policy/console.txt`: `generated from` (dancing free, 5 steps and 1), then the
   same `each pushed`; `GET-UPS FROM NOISE` and `FROM LIMP FALLS`; `STEERED FROM NOISE`, walked and ran. Each says how
   long he stayed on his feet on average, which tells two judgements apart while neither has a rollout that never falls.
2. The same lines over the night (`grep "generated from" console.txt`): still rising at the end, or flat for hours? The
   policy of every judgement is kept beside the last (`chunk_policy_round_<n>.znet`): the best one is the page's.
   And the pushes (`grep "push top" console.txt`): how far the top opened, how many watched ones he came back from.
3. Tracking: `falls every` for each of the minute's four clips, and the recovery probe.
4. `--judge-saved` again at less noise and replanning every decision (`judge_noise_share`, `judge_replan`): what the
   page should start with.
5. The page, his policy written as its player's file: `geno_trainer --judge-saved --policy=<chunk_policy.znet>
   --player=assets/policies/geno_policy_one.znet`.

## The three runs first proposed, never run (4.10)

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
