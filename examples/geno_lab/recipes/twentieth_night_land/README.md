# The twentieth night, on the forest's floor

WHAT IT IS FOR. In the game he walks over cubes of a third of a metre, and he must not fall for no reason. Until now
he has only ever walked on a flat floor. This night he learns to climb those steps, and to step aside and back while
he faces where one looks (`robot_oft_plan.md`, 5.6). The network it makes is step R6 of `ragdoll_work_plan.md`.

TO START IT, on Simon's word or by his own hand: a double click on
`C:\dev\zimr\zig-out\windows\ninth\run_night20_land.bat`, with the lab closed, the charger in and the lid open. Its
window stays open, and closing it ends the night. It ends by itself at noon, whatever the hour it was started.

| Run | What he learns | The ground | How long |
|---|---|---|---|
| `01_follow` | from nothing, to follow motion matching | flat, but he is told how it lies | about 50 minutes |
| `02_broad` | everything he may be asked for | the steps grow from nothing | 6.5 hours at most |
| `03_own_motion` | nobody rehearses alone any more | whole steps | 720 rounds, about half an hour |
| `04_following` | he follows what is shown him | whole steps | the same |
| **`05_hints`** | **he is told only where six points of him go** | **whole steps** | to the night's end |

The runs are the flat night's (`../twentieth_night/`), with four differences:

- **The ground.** Hills of steps, `src/robot_ground.zig`. A quarter of the characters stay on a flat floor for good,
  and they are the measure: the steps under the others grow while they go down at most three times as often as those.
- **What he is told.** 35 numbers more: how high the ground is around his feet, and before him.
- **His takes.** `lafan_stream_strafing`: the old library, and 411 seconds of LAFAN1 that step aside and back.
- **What is asked of him.** Half of his strolls and walks ask him to face another way than he goes.

TRIED FIRST, on Dec 25, on the RTX with the screen on:

- A policy that is told the ground learns on a flat floor as fast as one that is not, and a round costs the same: 1.8
  s.
- With last night's long run as its start, 100 rounds: the steps grew to 3.6 cm, a tenth of whole ones, and those on
  the land went down as often as those on the flat floor (1.3 in a hundred a round). At that pace they are whole after
  about 550 rounds.
- The same policy put on whole steps at once fell 9.4 times a minute, against 3.1 on the flat floor.
- Motion matching itself, asked to walk with his facing held: 89 % of the speed asked and 8 degrees off. With the old
  library: 55 % and 15 degrees.

REHEARSED: on Dec 25, 17:58 to 18:05, started through Explorer as the real night is, with four rounds a run and judges
of four characters: all five ran one after the other, each from the policy of the one before, on the RTX, and nothing
was left on it afterwards.

WHAT IT DOES NOT SAY BY ITSELF. Its own judge still plays on a flat floor. How he does on steps is in each
`console.txt`, in the lines "the land": how high the steps are, and how many in a hundred go down in a round, on the
land and on the flat floor.

THE JUDGE ON STEPS, for the morning (`robot_course.Land`, written on Dec 25, 18:40): the course with
`--course-ground=1` is played on hills of whole steps, another draw than those he learns on. Motion matching leads him
as in training, begun again from his body, its feet laid onto the steps:

    geno_trainer --run=<run> --judge-course --policy=<file> --course-ways=answered,from_noise --course-ground=1 \
        --course-characters=64

THE MARK TO BEAT: Dec 23's best, who never met a step and is told nothing of the ground. He is told six points, behind
a gentle stick, 32 characters for a minute each:

| Steps of | Never fell | A fall every | Up and down in a minute |
|---|---|---|---|
| none | 32 of 32 | nobody fell in 32 min | - |
| 0.3 cm | 32 of 32 | the same | 0.0 m |
| 3 cm | 31 of 32 | 32 min | 0.4 m |
| 8 cm | 5 of 32 | 38 s | 1.1 m |
| 17 cm | none | 12 s | 1.6 m |
| **33 cm, a cube of the game** | **none** | **9 s** | 2.3 m |

THE RULE, written before it has run:

1. The steps are whole at the end of `02_broad`. If not, that run was too short or the lesson too hard, and what
   follows began on ground he did not know: `02_broad`'s own policy is then the night's best.
2. `05_hints`' best and `04_following`'s policy are judged on the processor beside Dec 23's best
   (`n42_follower/01_from_own`), on the flat floor and on whole steps (above): the same leaders, 64 characters.
3. On the flat floor he may fall 0.20 times a minute, led by hints; Dec 23's falls 0.16.
4. On whole steps he falls at most twice as often as on the flat floor. Then he goes into the game.
5. If he falls more from one judgement to the next, an earlier checkpoint is taken: there is one every 240 rounds.

## Read, on Dec 26

It ran from 22:39 to 11:41, 13 hours, when Simon ended it: `02_broad` 13,721 rounds, `05_hints` 11,492. Nine networks
were judged alike, 64 characters for a minute each, behind motion matching on the game's own seven takes. A fall
every:

| | Flat, alone: handed the motion, six points | Steps of 33 cm, alone: the same | Steps, helped, calm and wild | It pulls |
|---|---|---|---|---|
| Dec 23's best | 352 s, 3838 s | 8 s, 8 s | 64 min, 21 min | 75 %, 83 % |
| `02_broad`, round 8,640 | 85 s, 610 s | 11 s, 9 s | nobody, 10 min | 83 %, 86 % |
| `04_following` | 171 s, 164 s | 12 s, 13 s | nobody, 10 min | 60 %, 75 % |
| `05_hints`, round 5,760 | 130 s, 151 s | 9 s, 11 s | nobody, 21 min | 67 %, 76 % |
| **`05_hints`, the last** | 202 s, 115 s | 10 s, 10 s | **nobody, 21 min** | **60 %, 74 %** |

(Alone: behind a calm stick. Helped: the game's setting, `ragdoll_work_plan.md`, R4; "it pulls" as a share of his
weight.)

- BY THE RULE ABOVE HE FAILS, points 3 and 4: on the flat floor he falls more than Dec 23's, and on steps every ten
  seconds. He did not learn to walk steps by himself, only a little better than one who never saw any.
- WITH THE HELPING FORCE HE IS THE BETTER ONE: it pulls a fifth less behind a calm stick. As the game begins with the
  force on, the last network is the game's (`geno_policy_ground`), and Dec 23's stays the lab's.
- IT HAD STOPPED LEARNING early: in `02_broad` those on steps went down 7.9 % a round from 3:30 on, to its end. More
  hours of this lesson are not what is missing.
