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
