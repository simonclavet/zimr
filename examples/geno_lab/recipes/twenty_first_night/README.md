# The twenty-first night: strafing and quick turns

WHAT IT IS FOR. Simon, Dec 26: "Train it on the data I gave you. We focus on trying to learn responsive strafing, and
quick turns when running aligned. Timescale the anims 30% up and down, for coverage." Walking and running come first
now; dances and getting up wait a day or two. The plan it belongs to: `robotgpu_plan.md`, 4.31.

TO START IT, on Simon's word or by his own hand: a double click on
`C:\dev\zimr\zig-out\windows\ninth\run_night21.bat`, with the lab closed, the charger in and the lid open. Its window
stays open, and closing it ends the night. It ends by itself at eight in the morning.

| Run | What he learns | How long |
|---|---|---|
| `01_follow` | from nothing, to follow motion matching | 1,440 rounds, about three quarters of an hour |
| `02_broad` | everything that may be asked of him | until twenty to six |
| `03_own_motion` | nobody rehearses alone any more | 720 rounds, about a quarter of an hour |
| `04_following` | he follows what is shown him | the same |
| **`05_hints`** | **he is told only where six points of him go** | to eight o'clock |

The runs are the flat twentieth night's (`../twentieth_night/`), which never ran, with these differences:

- **The takes.** Simon's own, captured in a suit, his right hand up as if it held a lantern: 8.6 minutes of walking,
  running, turning, strafing and stepping back, up to 3.3 m/s. Nothing else: no LAFAN1, no floor, no dance.
  `takes_onto_geno.py` puts them onto Geno. Each take but the two of standing is there three times: at 0.7, at 1 and at
  1.3 of its speed. They lie in `zig-out/windows/ninth/lantern_nav`, on this machine alone.
- **What is asked of him.** Of the travels that are no sprint, six in ten are STRAFES: he faces on where he faces, and
  the way he goes turns from the way he last went. From the second run on he is asked for something new every 0.4 to 2
  seconds, where it was 0.5 to 3.
- **A fall is the end.** No take gets up, so an episode ends with the fall. On the lab's floor this network will lie
  where it falls.
- **A flat floor**, and he is told nothing of the ground.

## Measured before it, on Dec 26

THE TARGET IS QUICKER ON THESE TAKES. How much of a new way motion matching itself makes in the first second, with the
library of the night before and with this one:

| The stick | Before | These takes |
|---|---|---|
| calm | 79 % | 88 % |
| wild | 41 % | 58 % |
| a strafe, its way turned by 135 degrees every 3 s | 41 % | 53 % |
| a run turned back every 3 s | 10 % | 21 % |

THE MARK TO BEAT: Dec 23's best (`n42_follower/01_from_own`), who never saw these takes. Behind motion matching on
them, told where six points of him go, 32 characters for a minute each. He hardly falls, but he is slow:

| The stick | A fall every | In the first second, he | the target |
|---|---|---|---|
| calm | 1,919 s | 70 % | 90 % |
| wild | 600 s | 30 % | 57 % |
| strafes | 799 s | **7 %** | 54 % |
| runs turned back | 789 s | **-4 %** | 17 % |

(Under nothing: a second after he was asked to turn back he has still gone the wrong way.) The twentieth night's
network, on the same takes: a fall every 77, 22, 103 and 19 s, and 67, 28, 8 and -6 %.

## The rule, written before it has run

1. `04_following`'s policy and `05_hints`' best are judged on the processor beside Dec 23's best, on this night's takes
   and on the flat floor: `--judge-course --course-ways=answered,from_noise --course-characters=64`.
2. HE IS QUICKER if in the first second of a strafe he makes 25 % or more of the way asked, and of a run turned back 5 %
   or more.
3. HE IS AS SAFE if behind the wild stick, the strafes and the turns he falls every five minutes or less often.
4. Quicker and safe: he goes into the lab, and the next night adds LAFAN1's own fast turns. Quicker but falling: the
   next night asks the same of him with more hours. Not quicker: more practice is not what is missing, and the next
   night gives him a target that a body can follow through its turns (`robotgpu_plan.md`, 4.31).

## Changed at 05:48: big steps and turns

Simon, Dec 27, about 05:40: "Maybe stop and restart with different params. We want big steps and turns. The pushes can
wait. Warmstart with the net we have". The long run had just ended by itself; the third was stopped after 160 rounds,
and the fourth and the fifth never ran. In their place, until eight, one run: `06_big_steps`, started by
`run_night21_steps.bat` from the long run's last network.

WHAT THE NIGHT HAD LEARNED BY THEN, told where six points of him go, 32 characters, beside Dec 23's best and the target:

| | Dec 23's best | the long run's end | 160 rounds without rehearsal | motion matching |
|---|---|---|---|---|
| a step behind the wild stick | 139 cm | 113 cm | 147 cm | 184 cm |
| a step behind the calm one | 136 cm | 62 cm | 113 cm | 159 cm |
| a step in a strafe | 57 cm | 44 cm | 45 cm | 139 cm |
| of a strafe, in the first second | 7 % | 24 % | 21 % | 54 % |
| of a run turned back, in the first second | -4 % | -2 % | -3 % | 17 % |
| of the speed asked, wild, after it | 66 % | 72 % | 76 % | 94 % |

THE REHEARSAL IS WHAT MAKES HIS STEPS SHORT. For 45 % of the long run's practice he makes up his motion alone, and what
that teaches is the middle of all that could come (`robotgpu_plan.md`, 4.23). Without it, three and a half minutes gave
longer steps than any of the long run's four tests, behind six sticks of seven; strafes stayed as they were. Two other
things differed: each chunk drew a flow time of its own, and the shoves began again from soft ones, up to 2.5 m/s. The
shoves are not it: under no more than 1.6 m/s, at the long run's first test, his steps were 114 and 70 cm.

A RUN TURNED BACK IS MOSTLY BRAKING. A body that changes its speed by 4.5 m/s2 makes -3 % of the way asked in the first
second, by 5.9, motion matching's own setting, 18 %. So the 5 % of the rule above asks for half of gravity and more.

WHAT IS DIFFERENT FROM `05_hints`: nobody shoves him; he goes one way for 0.6 to 3 s, where it was 0.4 to 2, so that he
comes to the speed asked; half of the travels are strafes, where it was six in ten; and the learning rate falls to a
tenth from the 78th minute to the 120th, so that the last network is a settled one.

ITS BARS, written before its first test: a step of 160 cm behind the wild stick and of 70 in a strafe; 85 % of the speed
asked after the first second; and, unshoved, a fall every five minutes at most.

## What it came to

`06_big_steps` ran from 05:48:20 to 08:01:32, 5,744 rounds, and ended by itself. Its last network beside Dec 23's best
and motion matching, told where six points of him go, 64 characters on the flat floor, behind motion matching on
Simon's takes:

| The stick | A step | Of the speed asked, after the first second | Of the way asked, in the first second | A fall every |
|---|---|---|---|---|
| calm | 135 -> **161** cm, target 158 | 88 -> **99** %, target 102 | 70 -> **80** %, target 90 | 3,812 -> 3,790 s |
| wild | 138 -> **166** cm, target 184 | 67 -> **85** %, target 94 | 30 -> **38** %, target 57 | 733 -> **310** s |
| a run turned back | 139 -> **168** cm, target 184 | 63 -> **83** %, target 99 | -4 -> -6 %, target 17 | 390 -> **214** s |
| strafes | 57 -> **105** cm, target 139 | 58 -> **87** %, target 105 | 7 -> **22** %, target 54 | none in 1,598 s, both |

THE BARS OF `06_big_steps`. Met: the steps, the speed behind the wild stick and in strafes, and five minutes between
falls behind three sticks of four. Not met: a run turned back, at 83 % of the speed where 85 was asked, and a fall
every 214 s.

THE RULE OF THE FIRST RUN: not quicker. 22 % of a strafe in the first second, where 25 was asked, and nothing of a run
turned back. So, by the same rule, more practice is not what is missing, and a target that a body can follow comes
next.

WHAT IT COST. He falls about twice as often as Dec 23's best where the stick is wild or turns him about, and his toes
slide faster on the floor: 68 cm/s in a strafe, where they slid at 45. The target's own slide at 108. Shoves were not
measured: he had none in these two hours.

WHAT HELPED: no rehearsal, as above; and the falling rate. In the last 40 minutes, while it fell, his falls went from
1.74 to 0.94 a round, after an hour in which they had hardly changed.

BEHIND LAFAN1'S TAKES he does it too, told the six points: steps of 130 cm behind the calm stick (Dec 23's best 114,
the target 134) and 53 in a strafe (42, the target 73). Handed the whole of a motion he has never seen, he shuffles, 50
cm a step.

### Where the first second goes

The speed of the hips along the new way, from the wish on, 8 characters, 28 to 56 wishes a line (20 for him at 3 m/s).
The change is from the speed he had to nine tenths of what is asked:

| | 15 % of the change after | Half | 80 % | Its steepest |
|---|---|---|---|---|
| a strafe at 1.4 m/s turned by 135 degrees: he | 0.23 s | 0.40 s | 0.73 s | 5.0 m/s2 |
| motion matching | 0.17 s | 0.27 s | 0.33 s | 7.7 m/s2 |
| a run at 2 m/s turned back: he | 0.30 s | 0.53 s | 0.77 s | 5.8 m/s2 |
| motion matching | 0.30 s | 0.40 s | 0.50 s | 12.0 m/s2 |
| a run at 3 m/s turned back: he | 0.33 s | 0.60 s | 1.03 s | 8.0 m/s2 |
| motion matching | 0.27 s | 0.43 s | 0.60 s | 11.5 m/s2 |

IN A RUN TURNED BACK HE IS NOT LATE: the target itself waits a quarter of a second, and then asks for more than feet
can push. IN A STRAFE he is a tenth of a second late and pushes two thirds as hard. A body that pushed at 5.9 m/s2 from
the wish on would make 63 % of the strafe's first second, and 32 % of the 2 m/s run's.

(To read motion matching by itself, take the way `answered` with `--course-strayed=inf --course-apart=inf`: in the way
`from_noise` it is set back beside him every 1.1 s, and those jumps count as way lost.)
