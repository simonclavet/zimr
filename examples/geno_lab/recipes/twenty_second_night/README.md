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
| **`night22_first/01_balance`** | behind the new target, from last night's walker: a tenth of his weight for each m/s that is missing | until a quarter to five |
| `night22_second/02_half_the_push` | the same with half the push | until eight o'clock |

What differs from last night's last run (`../twenty_first_night/06_big_steps.zon`): `task.stream.balance` and
`task.stream.pushes_share`, the start, and how long the rate stays full. The takes are Simon's own, the floor is flat,
nobody shoves him, a fall ends the episode.

## Measured before it, on Dec 27

Last night's walker, who never saw the new target, on the game's seven takes; told where six points of him go, 32
characters, on the processor. In brackets the same network behind the old target.

| The stick | A fall every | 1st second | After it | A step | Pushed from outside, of his weight |
|---|---|---|---|---|---|
| a walk, the facing held | 787 s (799) | 33 % (17) | 90 % (78) | 1.07 m (0.81) | 4 % |
| a run turned back | 192 s (254) | 9 % (-5) | 88 % (71) | 1.76 m (1.49) | 8 % |
| wild | 166 s (359) | 48 % (32) | 88 % (71) | 1.69 m (1.40) | 8 % |
| gentle | 1,919 s (947) | 82 % (69) | 100 % (86) | 1.54 m (1.36) | 3 % |

So he is quicker and takes longer steps before he has learned anything; what is left to learn is to fall less. A force
that holds him upright instead makes him fall every 32 minutes behind the wild stick, and shuffle along at 38 % of the
speed.

## Before it starts, on the laptop

1. `zbuild --complete geno-trainer -Dtrainer-fast=true -p <folder> -j7`, copied to
   `zig-out/windows/ninth/geno_trainer_n22.exe`; the two recipes to `night22_first/01_balance/run.zon` and
   `night22_second/02_half_the_push/run.zon`; the two batch files beside the trainer.
2. THE TARGET ON SIMON'S TAKES, which nobody has read yet: the walker judged behind it, a few minutes, no card -
   `geno_trainer_n22 --run=night22_first/01_balance --judge-course
   --policy=night21_steps/06_big_steps/chunk_policy.znet --course-sticks=strafing,turning,wild,gentle`.
   These lines are the night's own mark to beat. IF THE TARGET ITSELF is pushed from outside in more than 20 % of the
   moments behind the walk or the wild stick ("with the heels and the help counted"), the night does not start.
3. A rehearsal of both runs with a few rounds each, and their `console.txt` read. A round takes about 1.8 s.

## The rule, written before it has run

The last network of each run, judged as in 2, 64 characters:

1. HE STAYS UP if he falls every five minutes or less often behind each of the four sticks.
2. HE IS STILL QUICK if his first seconds and his steps are the walker's of 2 or better, behind each stick.
3. Both: he goes into the lab and is the one for the game's first try. Quick but falling: another night of the same.
   Not quick: the target's own first second is read, for he cannot be quicker than what he is shown.
4. WHAT THE PUSH IS WORTH: how much of the first second is lost with half of it. Less than 5 points: half it is.
