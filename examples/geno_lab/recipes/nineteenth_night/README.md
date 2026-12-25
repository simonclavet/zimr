# The nineteenth night (Dec 24) - THE MOTION WRITTEN BY HAND

Simon, Dec 24, 08:43: "I would also like to try without any autoencoder in the next night. I want to also try different
clever ways to encode animations. That would actively pump back energy in the motion: say, average world or local speed
of the bones as an output of the network, so we can simply scale up the energy." And at 09:19: "Phase should not be
explicit. Thats the job of velocity spaces and big chunks." robotgpu_plan.md, 4.27 and 4.28.

WHAT IS NEW. The imaginer, the network that makes up the next half second of motion, has no autoencoder any more. Until
today a second network squeezed each half second into 256 numbers and rebuilt it from them, and in a dance it gave back
0.86 of the speed. Half a second is now a sum of cosines, written and read by a formula (`src/motion_code.zig`):

| | last night's imaginer | tonight's |
| --- | --- | --- |
| half a second of motion is | 256 numbers of a learned code | 736 cosines and 14 sizes, by a formula |
| a dance written and read back | 0.86 of its speed | 0.99 of it, 5.6 mm off |
| how much each limb moves | not said | said beside which way, and given back to it at play |
| his feet and hands | wherever nine joints in a row end up | drawn in the world, and reached by the legs and arms |
| the network answers | the way toward the motion | the motion itself |
| pushes in the lesson | half of all windows | half of those that walk or stand, none that dance |
| where nobody showed him what to do | he was left there | every twenty minutes motion matching shows him |

The follower, the network that drives the body in physics, is taught as the best one there is was taught
(`n42_follower`, Dec 23), all of it in one night and from nothing. What is new for him comes last.

## The runs

Launched only on Simon's word (`run_nineteenth.bat`, through Explorer). Each part ends by the clock, whatever the hour
it is started. Beside him, on what he leaves free of the card, `imaginers_nineteenth.bat` teaches imaginers.

| the follower | how long | what it is for |
| --- | --- | --- |
| `01_follow` | 1,440 rounds, 50 min | from nothing, he learns to follow; put back when he strays half a metre |
| `01_leaning` | the same | the same, beginning on his leader's own pose (`leans_on_leader`) |
| `02_broad` | until 06:40 | everything he may be asked for: the seventeenth night's run, field for field but five dances |
| `03_own_motion` | 720 rounds, 24 min | nobody rehearses alone any more: `n40`'s |
| `04_following` | 720 rounds, 24 min | eight chunks of ten handed to him whole: `n42`'s |
| `05_both_leaders` | until 09:00 | what is new: the imaginer leads half of them, and he practises saving himself as at play |

`choose_start.py` decides, by a rule written before either had run, which of the first two the night goes on from: the
one that leans, if led by motion matching it falls at most 0.6 times as often as the other, and from noise at most 1.2
times (the gentle, wild, course and turning sticks); otherwise the other one.

`05_both_leaders` may turn out worse than `04_following`. Then `04_following`'s policy is the night's.

| the imaginers, 100 minutes each | what each asks |
| --- | --- |
| `01_corrected` | the afternoon's lesson, and every twenty minutes HE PLAYS, motion matching says from where he then stands what it would do, and he learns that |
| `02_long` | chunks of a whole second: is that where a step and a gesture are decided? |
| `03_from_bodies` | besides, what motion matching did from bodies as physics left them: does he lead better out of a fall? |
| `04_small` | half as wide, a quarter of the weights: for the web page |
| `05_sharper` | his error weighed as a velocity's (arXiv 2611.38246) |

All five are corrected as the first is: in 12,288 places at a time, `02_long` and `03_from_bodies` in 8,192, as the card
has no room for more beside what else they hold. None is begun that would not be done by 09:00.

`choose_leader.py` decides, by a rule written before any of them had begun, who leads the two last runs beside motion
matching: the afternoon's imaginer, or the nearest to motion matching of `01_corrected`, `03_from_bodies` and
`05_sharper`. How near is the measure of the paper Simon sent on Dec 24 (FMP, arXiv 2611.38630; the plan's 4.29 c): 0 is
the same motion, 1 a statue. One of the night's leads if his distance is at most 0.9 times the afternoon's over all the
sticks, and on none too far: more than 1.5 times it and more than 0.03 above it.

## The bars, set before the run

THE FOLLOWER, beside the best one so far (`n42_follower`), judged by the same trainer; the last three judgements read
together, as one scatters by about 4 of 32:

| what | the best so far | the bar |
| --- | --- | --- |
| falls a minute over all the sticks but the shoved stand: led by motion matching, by the imaginer, from noise | .20, .14, .09 | all three together 0.10 (0.15) |
| gentle stick: his steps as a share of motion matching's, the same three | .92, .86, .87 | .95, .90, .90 |
| told to dance behind the imaginer: hardly moving | 3 % | under 5 %, and his hands and feet at 0.6 m/s beside his hips |
| shoved down and up again, both ways, of 32 | 29 and 32 | 31 |
| up again after lying, from noise, of 32 | 30 | 28 |

THE IMAGINER ALONE, set in the morning, before there was one (4.28 h):

| what | the bar | last night's best (`01_precise`) | the afternoon's, who leads tonight | motion matching |
| --- | --- | --- | --- | --- |
| a dance written and read back: how far off, its speed | 5 mm, 0.99 | -, 0.86 | 5.6 mm, 0.99 | |
| a dance: his hands and feet beside his hips | 0.65 to 0.95 m/s | 0.33 | 0.86 | 1.02 |
| a dance: hardly moving | under 5 % | 24 % | 1 % | 2 % |
| gentle stick: his step | 1.27 m | 1.20 | 1.29 | 1.34 |
| gentle stick: his way, after the first second | 90 % | 86 % | 93 % | 95 % |
| gentle stick: his toes near the floor | 37 cm/s | 59 | 16 | 31 |
| the body in physics behind him, who never saw him: falls in 162 minutes | - | 33 | 32 | |
| the same body's dance, as lively as motion matching's | - | 0.42 | 0.89 | 1 |

NOT AS HE SHOULD BE YET: his feet travel less in a dance than motion matching's (steps of 0.17 m for 0.39). In the first
second of a turn he does nothing of what is asked (1 % of the way, for 7). A quarter of the moments of a walk ask for a
push that no body could give (25 %, for 22), and of a dance too (24 %, for 9).

## What was settled in the day, and why

- **THE FLOOR.** The code says how a toe goes over the floor, not how high the floor is. He sank or floated by a few
  centimetres, and the leg that stood was too long or too short. Where each toe stands is measured from the takes; a toe
  that is said to be down comes to that height, and none goes under it.
- **THE FOOT THAT SWINGS WAS PULLED DOWN.** His toes went at 42 cm/s near the floor, and that was read as sliding. It
  was not: a foot that stands moves 3 cm in a stay, as motion matching's does. Swinging feet passed too low, for a toe
  was pulled to the height of the drawn pose, an average's, whose knees bend too little. Its height is its own now: 16
  cm/s, and THE BODY IN PHYSICS FALLS A THIRD LESS behind him (32 times for 51).
- **THE SEAM.** A new chunk is drawn every 0.3 s from the pose he is in, and nothing made its first step as fast as his
  last. His hands changed speed by 21 m/s2 there, in any other frame by 13. What lies between the two steps is now
  taken up over a few frames, as by a spring: 16.
- **MORE TIME ALONE DID NOT HELP.** The whole lesson, seven times the quarter hour's, danced no better than it. From
  motion matching's own frames every chunk he draws is whole. What he loses he loses chunk after chunk, in places that
  he comes to by himself, where nobody showed him what to do. So he is corrected there, and again as he changes.
- **MORE LOOKS DO NOT HELP.** 8 looks a chunk draw what 4 draw; so does the other way of stepping, with a small gain in
  how far he goes the way he is asked. What is missing is in the network, not in how it is asked.
- **HIS BODY LED BY THE FOOT THAT STANDS, TRIED AND LEFT OUT.** He made more moves that no body could (35 % of the
  dance for 20).
- **THE WHOLE NIGHT WAS REHEARSED** in 35 minutes, from the batch files, with the night's own programs. Two of the five
  lessons did not fit into the card's buffers: more room for the first, fewer places for both. While an imaginer plays
  on the processor, an eighth of his time, the follower's rounds take twice as long.
- **THE TRAINERS WITHOUT THE SAFETY CHECKS.** The day's were built with them, an oversight: a round's physics took 626
  ms for 415, its walk back 957 for 598. The night's two are built as the last nights' were, from fe6b0e48 (`zbuild
  geno-trainer imaginer-trainer -Dtrainer-fast=true`), after the checked ones had run the whole rehearsal. The best
  policy moves the same in both, byte for byte. A trainer that has the checks now says so as it starts.
- **THE CARD ROUNDS A LAYER TO 8 BITS.** Its tensor cores multiply in bfloat16. A code written by such a layer was 7 mm
  off, so the codes have a kernel of their own (`code_cosines`) that sums in 32 bits.
- **FROM THE NOON'S RUN**: a rate of learning that falls did not help the follower (0.40 falls a minute after its first
  ten minutes, where 0.22 was the bar), so it is not in the night.

## What the judge's lines do not say

The eighteenth night's README has them, under the same heading. One more, of this night alone:

- **THE FIVE IMAGINERS DID NOT GET THE SAME NIGHT.** At 23:15:32 nobody had touched the laptop for a quarter of an hour,
  the screen went dark, Windows went into standby, and from then on the card got 24 W instead of 64. An update of the
  imaginer took 50 ms before and 86 ms after. It stayed dark until 07:03, when all five were done. Their updates:
  `01_corrected` 97,037, `02_long` 47,827 (its chunks are twice as long), `03_from_bodies` 66,961, `04_small` 132,656 (a
  quarter of the weights), `05_sharper` 65,916. Where `01_corrected` beats `03` or `05`, that alone may be why. The
  follower does not feel it, 2.2 s a round before and after. `night19_gpu_log.csv` says which hours were dark: 24 W.

## Read

KNOWN AT 07:15, before the night's end:

- **Leaning on the leader's pose is worse.** After 1,440 rounds `01_leaning` fell 12.85 times a minute behind motion
  matching where `01_follow` fell 9.41, and 25.46 for 13.85 from noise. The night went on from `01_follow`.
- **The long run did not fall less after five hours.** `02_broad`'s falls a minute behind motion matching: 0.45, 0.40,
  0.31, 0.33. Its steps there still grew by 2 to 8 %. From noise it fell more and more: 0.34, 0.45, 0.67, 2.24.
- **Sixteen minutes without rehearsals brought most.** After `03_own_motion`: 0.30 and 0.28; from noise his steps went
  from 0.43 to 0.93 of motion matching's behind the gentle stick, from 0.59 to 0.97 on the course.
- **The afternoon's imaginer leads the last two runs.** `05_sharper` is nearer to motion matching over all the sticks,
  0.62 of the afternoon's distance, but 1.52 times as far in the dance, where the rule allows 1.5.

READ AFTER THE NIGHT (it ended by itself at 09:06:09; every run finished, one start each):

Falls a minute over every player but the one shoved to the floor, 32 characters, each run's own judge:

| run, its best round | motion matching leads | an imaginer leads | from noise |
|---|---|---|---|
| `02_broad`, 11,229 | 0.33 | - | 2.24 |
| `03_own_motion`, 720 | 0.30 | - | 0.28 |
| `04_following`, 720 | 0.20 | 0.33 | 0.09 |
| `05_both_leaders`, 720 | 0.26 | 0.32 | 3.99 |
| `05_both_leaders`, 1,861 | 0.45 | 0.41 | 7.06 |

- **`04_following`'s policy is the night's**, as the rule above foresaw: `05_both_leaders` got worse in every way he is
  led, and forgot nearly all he knew from noise.
- **Against Dec 23's best** (`n42_follower/01_from_own`), the same judge and the same leaders for both, 64 characters
  each (09:25 to 09:43, on the processor):

| | motion matching leads | the imaginer leads | from noise |
|---|---|---|---|
| Dec 23's: falls a minute (falls) | 0.20 (60) | **0.23 (69)** | 0.16 (41) |
| the night's | 0.21 (62) | **0.36 (101)** | 0.12 (31) |

  Equal behind motion matching; behind the imaginer the night's falls half as often again; from noise the difference
  is no more than chance. THE STEPS ARE EQUAL, 0.99 and 0.97 of motion matching's behind the gentle stick for the
  night's, 0.99 and 0.96 for Dec 23's: the 0.92 known for Dec 23 came from an older judge. So the night is no better
  than Dec 23, and Dec 23's policy stays in the lab and on the page.
- **He falls least when he is only given hints.** Behind the gentle stick, both policies together: 1 fall in 128
  minutes from noise, told six points of his leader's body, and 22 in 128 when he is handed its whole motion. From
  noise his leader also begins again from him every second; that is not what does it: handed the whole motion by a
  leader who does the same (`--course-again=1.1`), he fell 19 times in 128. The price: 9.5 cm off its poses instead of
  4, steps of 0.86 instead of 0.99. For the game, where a fall without a reason is the worst that can happen, that is
  the way to lead him.
- **The falls that are left come from sudden wishes:** behind a leader the wild stick 14 to 33 of 64 minutes, turning
  about 8 to 21; dancing 1 to 5, standing 0 to 2. From noise 2 and 11, 3 and 6.
- **Pushed at 5 m/s in the dance** (robotgpu_plan.md, 4.30 d 1): 64 of 64 come back behind either leader; Dec 23's 64
  and 63.
- **The five imaginers beside motion matching** (steps 1.67 m; the way in the first second and after it 30 and 80 %;
  toes 24 cm/s; dance steps 0.33 m; moments no body could do 23 %):

| | steps | way | toes | dance steps | impossible |
|---|---|---|---|---|---|
| `01_corrected` | 1.65 | 28/77 | 26 | 0.17 | 25 % |
| `02_long` | 1.65 | 27/76 | 25 | 0.16 | 27 % |
| `03_from_bodies` | 1.58 | 26/74 | 28 | 0.13 | 31 % |
| `04_small` | 1.64 | 26/77 | 24 | 0.17 | 27 % |
| `05_sharper` | 1.59 | 27/74 | 22 | 0.22 | 27 % |

  The small one is as good as the large ones: it is the size a page can carry.

STILL TO DO: `05_sharper` by hand as the leader; steering him in the lab, with Simon.
