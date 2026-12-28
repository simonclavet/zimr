# The twenty-second night: a target that a body can do, soft and stiff limbs, and a price on trembling

WHAT IT IS FOR. Simon, Dec 27: "We will try to be as physically correct as possible, but add magic forces to be more
responsive and not fall". And: "I want to try to bring back the stiffness as action, and make sure the energy/torque is
well minimised." At 23:28 he gave the word: "lets start the new network training on my machine, with just the lantern
data, and tweaked so we get a better result than yesterday, using the learnings effectively. [...] We need a good robot
base, on which we will add some magic forces." The plan it belongs to: `robotgpu_plan.md`, 4.33 and 4.34.

THREE THINGS ARE NEW against last night's last run (`../twenty_first_night/06_big_steps.zon`), from whose network it
begins (Simon, 23:31: "From last night's walker"):

1. **THE TARGET.** Until now motion matching showed him things no body can do: behind a wild stick, in 70 % of its
   moments it was pushed from more than ten centimetres outside its feet. Now whoever leads him goes only as his feet
   can push him, and where a quick turn asks for more, it names that push from outside, as a share of his weight. He
   gets the same push (`task.stream.balance`, `task.stream.pushes_share`).
2. **HIS LIMBS REACH FROM SOFT TO RIGID.** The stiffness of each of his six limbs has always been a number of his
   choice, but the softest and the stiffest were 15 and 26 Hz: a factor of 1.4 in how far a joint goes in a step. Now
   they are 2.5 and 160 Hz (`dynaflow.stiffness_octaves = 3`).
3. **TORQUE AND TREMBLING COST HIM**, by what his limbs get, without the flywheels on his joints
   (`dynaflow.aux.torque`, `.acceleration`). Nothing did before.

The takes are Simon's own (`lantern_nav`), the floor is flat, nobody shoves him, a fall ends the episode.

TO START IT, on Simon's word or by his own hand: a double click on
`C:\dev\zimr\zig-out\windows\ninth\run_night22.bat`, with the lab closed, the charger in and the lid open. Its window
stays open, and closing it ends the night. It ends by itself at eight in the morning.

| Run | What he learns | How long |
|---|---|---|
| **`night22_first/01_balance`** | behind the new target, from last night's walker, his limbs' reach wide, a small price | until a quarter to five |
| `night22_second/02_thrifty` | as planned: the same from the first run's last network, and torque and trembling cost two and a half times as much, his joints' power a little. AS PLAYED: `02_quick.zon`, see "The night" | until eight o'clock |

## Measured before it: four trials

At 23:35 a small training in the cloud, a quarter of the night's size, had lost his long steps in 80 rounds. So the
recipe was chosen at the night's own size, on the laptop, on Simon's takes: 120 rounds each from last night's walker,
two and a half minutes, then judged - told where six points of him go, 32 characters, on the processor. The runs are
`try_1_plain.zon` to `try_4_hips.zon`, played by `run_tries22.bat`; each adds one thing to the one before it.

| The stick | | the walker | 1 plain | 2 wide | 3 smooth | 4 hips |
|---|---|---|---|---|---|---|
| gentle | a step | 1.64 m | 1.61 m | 1.64 m | 1.82 m | 1.86 m |
| | a fall every | 1,919 s | 1,919 s | 1,919 s | 920 s | 1,919 s |
| | of the way asked, first second | 85 % | 87 % | 86 % | 87 % | 88 % |
| | of the speed asked, after it | 104 % | 106 % | 105 % | 107 % | 109 % |
| | trembling | 28 rad/s² | 30 rad/s² | 28 rad/s² | 20 rad/s² | 22 rad/s² |
| | work a kilogram and metre | 7.9 J | 8.9 J | 8.6 J | 7.0 J | 7.7 J |
| wild | a step | 1.70 m | 1.63 m | 1.67 m | 1.81 m | 1.94 m |
| | a fall every | 203 s | 214 s | 237 s | 447 s | 246 s |
| | of the way asked, first second | 49 % | 49 % | 47 % | 46 % | 49 % |
| | of the speed asked, after it | 93 % | 97 % | 95 % | 94 % | 96 % |
| | trembling | 35 rad/s² | 38 rad/s² | 36 rad/s² | 25 rad/s² | 27 rad/s² |
| | work a kilogram and metre | 11.8 J | 12.9 J | 12.1 J | 9.5 J | 10.0 J |
| a run turned back | a step | 1.71 m | 1.68 m | 1.67 m | 1.83 m | 1.91 m |
| | a fall every | 191 s | 263 s | 387 s | 191 s | 150 s |
| | of the way asked, first second | 8 % | 2 % | 3 % | -1 % | 5 % |
| | of the speed asked, after it | 92 % | 97 % | 94 % | 94 % | 96 % |
| | trembling | 37 rad/s² | 40 rad/s² | 37 rad/s² | 26 rad/s² | 28 rad/s² |
| | work a kilogram and metre | 12.6 J | 13.8 J | 12.5 J | 10.1 J | 10.6 J |
| a walk, the facing held | a step | 1.18 m | 1.15 m | 1.15 m | 1.24 m | 1.25 m |
| | a fall every | 799 s | 782 s | 379 s | 799 s | 257 s |
| | of the way asked, first second | 33 % | 27 % | 22 % | 21 % | 25 % |
| | of the speed asked, after it | 93 % | 96 % | 95 % | 93 % | 100 % |
| | trembling | 28 rad/s² | 29 rad/s² | 28 rad/s² | 20 rad/s² | 23 rad/s² |
| | work a kilogram and metre | 10.9 J | 11.9 J | 11.7 J | 9.9 J | 10.6 J |

WHAT THEY SAY. The plain lesson keeps him as he is, so it was the quarter's size that had cost him his steps, not the
lesson. A wide reach costs nothing: his legs begin to choose softer springs (17.9 Hz for 19.2 behind the gentle stick).

THE PRICE IS WHAT HELPS: longer steps, half the falls behind the wild stick, a quarter less trembling, a tenth to a
fifth less work, at the same speed. What it does not mend is the first second of a turn: all of them lose a little of
it. Few falls among 32 characters in 25 s: the falls behind the last two sticks say little.

HIS HIPS' SPEED, counted besides (`AuxWeights.root_velocity`), makes him quicker - 25 % of a strafe's first second for
the third trial's 21, 5 % of a run turned back for -1 - and his steps longer still, 1.94 m behind the wild stick. But he
falls more often: every 246 s there for 447, every 257 s in the walk for 799. The rule, sent to the laptop before it had
run: into the night with 26 % and a fall no more often than every 300 s. So it stays out, and is the first thing to try
once he stays up.

Trembling is his joints' accelerations, and work what his limbs get, given and braked, without the flywheels on his
joints (`robot_course.Effort`). A person burns about 3.3 J for a kilogram and a metre, in food.

THE TARGET ON SIMON'S TAKES is pushed from more than ten centimetres outside its feet, the heels and the help counted,
in 8 % of its moments behind the walk and 15 % behind the wild stick; the limit was 20.

## Its files, on the laptop

In `zig-out/windows/ninth`: the trainer as `geno_trainer_n22.exe` (`zbuild --complete geno-trainer
-Dtrainer-fast=true`), built from 1951759f; `01_balance.zon` as `night22_first/01_balance/run.zon` and `02_thrifty.zon`
as `night22_second/02_thrifty/run.zon`, each folder with that one run; the batch files beside the trainer. A round takes
1.3 s. The `_hips` files are the same two with the fourth trial's term.

## The rule, written before it has run

The last network of each run, judged as the trials were, 64 characters, beside the walker:

1. HE STAYS UP if he falls every five minutes or less often behind each of the four sticks (the walker: 203 s behind the
   wild one, 191 where a run is turned back).
2. HE IS STILL QUICK if his steps are the walker's or longer (1.64, 1.70, 1.71 and 1.18 m), and his first seconds no
   more than 5 points under the walker's (85, 49, 8 and 33 %).
3. HE TREMBLES LESS if his joints speed up by 17 rad/s^2 or less behind the gentle stick and by 22 behind the wild one
   (the walker 28 and 35, the third trial 20 and 25).
4. HE IS THRIFTY if his limbs work 6.5 J a kilogram and metre behind the gentle stick and 9 behind the wild one (the
   walker 7.9 and 11.8, the third trial 7.0 and 9.5).
5. All four: he goes into the lab and is the one for the game's first try. Of the two runs, the second if it meets 1 and
   2, for it is the thriftier; else the first. Falling still: the push grows, or he is shoved in training. Not quick:
   his hips' speed is counted, or the price goes down.

## The night, as it went

**THE FIRST RUN, `01_balance`,** 00:15 to 4:45, 11,521 rounds, **and the second, `02_quick`,** 4:46 to 8:01, 8,309
rounds. Their last networks, judged as the trials were, 32 characters, pushed as in training:

| The stick | | last night's walker | the first run | the second run |
|---|---|---|---|---|
| gentle | never fell | 32 of 32 | 32 of 32 | 31 of 32 |
|  | a step | 1.64 m | 1.83 m | 1.86 m |
|  | of the way asked, first second | 85 % | 87 % | 92 % |
|  | of the speed asked, after it | 104 % | 105 % | 110 % |
|  | off its leader's poses | 8.2 cm | 7.8 cm | 8.2 cm |
|  | trembling | 28 rad/s² | 11 rad/s² | 17 rad/s² |
|  | work a kilogram and metre | 7.9 J | 4.7 J | 6.4 J |
|  | the spring of a leg on the floor | 19.2 Hz | 3.4 Hz | 6.5 Hz |
|  | asked to stand, he goes at | 0.10 m/s | 0.15 m/s | 0.19 m/s |
| wild | never fell | 24 of 32 | 32 of 32 | 26 of 32 |
|  | a step | 1.70 m | 1.96 m | 2.00 m |
|  | of the way asked, first second | 49 % | 47 % | 50 % |
|  | of the speed asked, after it | 93 % | 97 % | 102 % |
|  | off its leader's poses | 10.7 cm | 9.8 cm | 10.2 cm |
|  | trembling | 35 rad/s² | 16 rad/s² | 23 rad/s² |
|  | work a kilogram and metre | 11.8 J | 6.9 J | 9.2 J |
|  | the spring of a leg on the floor | 20.6 Hz | 3.8 Hz | 7.4 Hz |
|  | asked to stand, he goes at | 0.10 m/s | 0.19 m/s | 0.24 m/s |
| a run turned back | never fell | 28 of 32 | 32 of 32 | 31 of 32 |
|  | a step | 1.71 m | 2.02 m | 2.06 m |
|  | of the way asked, first second | 8 % | -1 % | 1 % |
|  | of the speed asked, after it | 92 % | 96 % | 101 % |
|  | off its leader's poses | 10.7 cm | 9.8 cm | 10.2 cm |
|  | trembling | 37 rad/s² | 16 rad/s² | 23 rad/s² |
|  | work a kilogram and metre | 12.6 J | 7.2 J | 9.5 J |
|  | the spring of a leg on the floor | 20.7 Hz | 4.0 Hz | 7.4 Hz |
| a walk, the facing held | never fell | 32 of 32 | 32 of 32 | 32 of 32 |
|  | a step | 1.18 m | 1.52 m | 1.51 m |
|  | of the way asked, first second | 33 % | 20 % | 25 % |
|  | of the speed asked, after it | 93 % | 104 % | 110 % |
|  | off its leader's poses | 9.8 cm | 9.2 cm | 9.8 cm |
|  | trembling | 28 rad/s² | 12 rad/s² | 17 rad/s² |
|  | work a kilogram and metre | 10.9 J | 7.3 J | 9.0 J |
|  | the spring of a leg on the floor | 20.4 Hz | 3.6 Hz | 7.2 Hz |

THE FIRST RUN IS THE ONE FOR THE GAME. Read by the rule:

1. HE STAYS UP. Nobody fell, behind any of the four sticks, in 91 minutes, all of them together. Of last night's
   walkers 12 of 128 fell.
2. HE IS QUICK BEHIND TWO OF THE FOUR. His steps are longer everywhere. His first second is within five points of the
   walker's behind the gentle and the wild stick, but not where a run is turned back (-1 %, the bar 3) and not where he
   sets off sideways (20 %, the bar 28). The third trial had the same two after 120 rounds, -1 and 21: four hours more
   changed nothing there.
3. HE TREMBLES LESS: 11 and 16 rad/s², the bars 17 and 22.
4. HE IS THRIFTY: 4.7 and 6.9 J, the bars 6.5 and 9.

Besides: he drifts where he is to stand. And his legs' springs went from 20 Hz to under 4; he goes closer to his
leader's poses with them than before.

**A RUN'S OWN LINES WERE OF ANOTHER MEASURE.** Until Dec 28 a run judged its policy without the push that it trained
with (`RunCourse.Watch.help` in `tools/geno_trainer.zig`; `--judge-course` did give it). What the push is worth in the
first second, with it and without it:

| | gentle | wild | a run turned back | the facing held |
|---|---|---|---|---|
| last night's walker, who never trained with it (the game's seven takes, 16 characters) | 84, 77 % | 50, 35 % | 7, -15 % | 33, 15 % |
| the first run (Simon's takes; without it at round 10,080, by the run itself) | 87, 77 % | 47, 25 % | -1, -43 % | 20, -11 % |

So he has learned to count on it, and whoever plays him has to give it to him: the lab does where "keeps his balance"
is on, and the game must.

**THE SECOND RUN was changed before it began**, at 4:36, with Simon's yes: `02_quick.zon` in the place of
`02_thrifty.zon`. The run's own lines had made the start of a turn look far worse than it is, and a dearer price would
not have mended it. So the second run is another walker instead of a thriftier one: from last night's walker again, a
quarter of the first run's price, springs no softer than 7 Hz, and his hips asked to go as fast as his leader's. Its
own lines are without the push too: its trainer is the one of the first run.

WHAT IT GAVE. 2 to 5 points more of the first second and 5 more of the speed after it, and for that 8 of 128 fell, he
works a fifth to a third more and trembles half as much again. So a quarter of the price, stiffer limbs and hips that
are asked to hurry bring back a part of the slow start sideways, 25 % for the first run's 20, not the 33 of last night's
walker and of his leader; the plain trial, without any price, had already come down to 27. Where a run is turned back,
his leader makes no more than 1 % of the way himself. What is left to try is in `robotgpu_plan.md`, 4.32 c: he is told
where he goes 0.13 s ahead, and sees a turn no sooner.

ON THE GAME'S OWN SEVEN TAKES, which none of them learned from, 16 characters a stick, pushed: of 64 fell 8 of last
night's walkers, 3 of the first run's, 2 of the second's. The first run's steps 1.81, 2.12, 2.21 and 1.55 m, 5.1 to 7.7
J, 81, 47, -2 and 18 % of the first second.
