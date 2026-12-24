# The eighteenth night (Dec 23) - HE FOLLOWS WHAT IS IMAGINED FOR HIM

Simon, Dec 23, in the morning: "The character does not generate any dance or walking now. It is clearly going to the
average. And we get stuck in poses. So we need to get more diversity. And maybe have bigger chunks, and go more in
velocity space, to get larger feet velocities and good large steps." And at noon: "Yes proceed in the best order. We run
a 10h training at 23:00." robotgpu_plan.md, 4.23 to 4.25.

WHY HE WENT TO THE AVERAGE. Last night's policy, told only what the stick asks, took steps of 0.34 m where motion matching
takes 1.19. The same network, on the same body, takes the whole step when the motion is handed to it. So making a motion
up and carrying it out on a body are two jobs now, with a network each:

| | the imaginer | the follower |
| --- | --- | --- |
| what it does | makes up the next half second of motion, whole steps, from the frame he is at and what is asked | makes the simulated body do it, and keeps it on its feet |
| what it learns from | hours of motion matching on LAFAN1, played in seconds; and what motion matching does next from a pushed or a fallen body, and from where the imaginer's own dance drifts to | the simulator's gradient, on 256 characters |
| when | by day, two hours | tonight, ten hours, from nothing |

Half of tonight's characters follow the imaginer and half follow motion matching, so that he can be steered behind
either: the web page has motion matching, the lab on the laptop has both.

Launched only on Simon's word (`run_eighteenth.bat`, through Explorer), at 23:00, until 09:00 on Dec 24; queue
`night18_imagined`. `01_follow.zon`, from nothing: he learns to follow, 1,440 rounds, about fifty minutes. `02_steered.zon`
goes on from its policy to the morning, and there nobody is put back for having strayed. The rounds, the network, the
pushes (up to 4 m/s as they are borne, over four hours) and the fallen bodies are last night's. What is new:

| last night | tonight |
| --- | --- |
| one chunk in thirty was handed to him whole; mostly he had to make it up | eight in ten, every site told, at the flow times he is played at |
| he rehearsed playing alone, from noise, and learned its middle | no rehearsal |
| motion matching led everybody | the imaginer leads half |
| a minute and a half of one dance | nine minutes of five |
| who strayed half a metre went on beside a motion he had lost | his leader begins again from his body, as at play (0.3 m off as a round ends; at play, half a metre) |

## The bars, set before the run

The judge's trials, 32 characters each, every 2,160 rounds (`course.csv`, and the console's lines "led by"). One judgement
scatters by about 4 of 32: the last three are read together. STEPS FIRST: a count of who stays up rewards standing still.
They are read from the judged motions (`--judge-saved --course-motions`), beside the leader's own.

"The trial" is tonight's recipe, from nothing, for 75 minutes this afternoon (`n43_from_nothing`). "The best so far" is
last night's network, 48 minutes further on this recipe's idea (`n42_follower`).

| what | leader | the trial | the best so far | the bar |
| --- | --- | --- | --- | --- |
| gentle stick: the length of his steps, against his leader's | imaginer | 1.17 of 1.17 m | 1.15 of 1.16 m | 0.9 of it |
| told to dance: the share of the time his limbs hardly move | imaginer | 5 % | 3 % | under 5 % |
| gentle stick: a fall every | imaginer | 112 s | 183 s | 300 s |
| | motion matching | 43 s | 243 s | 300 s |
| wild stick: a fall every | imaginer | 36 s | 47 s | 90 s |
| | motion matching | 21 s | 112 s | 120 s |
| the course, everything in a minute: a fall every | imaginer | 45 s | 82 s | 150 s |
| | motion matching | 30 s | 106 s | 150 s |
| a dance of 20 s: never fell, of 32 | imaginer | 9 | 30 | 30 |
| | motion matching | 1 | 28 | 28 |
| a long stand: never fell, of 32 | imaginer | 28 | 30 | 31, drifting under 0.05 m/s |
| | motion matching | 10 | 25 | 31, drifting under 0.05 m/s |
| lies down and gets up: never fell, of 32 | imaginer | 20 | 13 | 28 |
| | motion matching | 22 | 30 | 30 |
| shoved at 3 m/s while running: on his feet, or up again in 6 s, of 32 | both | not read | 29 and 32 | 31 |

## What the judge's lines do not say (read through on Dec 23, 21:10)

- `course.csv` has two pairs of rows `standing,answered` and `standing,imagined` in each judgement. The 12th and 13th
  are the shove to the floor, at 6 m/s; the 17th and 18th are the long stand of the bars. Both `running` rows are
  shoved, at 3 m/s. The console's lines say so, the file does not.
- Should the queue start a run again after a fault, `course.csv` begins again with it. The console's lines are all kept:
  `grep "led by"`.
- On the course, "in the first second" and the median step are not what they say: a stick that turns a little at every
  tenth of a second counts as newly asked, and the dance's small steps are counted with the walk's. Read the gentle and
  the wild stick.
- "His steps are short" is said of every dance: there, read "hardly moving".
- "Moves as no body could" is measured on the feet's toes, and a simulated body, too, has 10 to 19 % of it. It compares
  two of a kind, nothing more.
- A median step of 2.00 m is 2 m or more.

## Read

(After the night.) In this order:

1. The steps, the feet and the dance of the best judgements, by `--judge-saved --course-motions`; then the falls, the last
   three judgements against the bars. Still rising at the end, or flat for hours? Every judgement's policy is kept
   (`chunk_policy_round_<n>.znet`).
2. What he falls in: `grep "the stream, a round"` in the console - lost a minute travelling, going down, getting up and
   dancing, the imaginer's own losses, and the three rows lost in most.
3. The pushes (`grep "push top"`): how far the top opened, how many watched ones he came back from.
4. Steer him: the lab on the laptop, "imagined motion in physics".
5. The page's player file: `geno_trainer_n18 --judge-saved --policy=<the best>.znet --player=<file>`, WITH THE NIGHT'S OWN
   TRAINER, which stays beside its queue: a pose command is a place in the joints' boxes, measured on the stream it was
   trained on.

## What it showed (read on Dec 24)

The run went from 22:27 to 09:06: `01_follow` until 23:20, then 16,004 rounds of `02_steered`. A run of smaller steps
followed, which Simon ended after its first ten minutes. Falls a minute over all the judge's sticks but the shoved
stand:

| led by | round 2,160 | 6,480 | 12,960 | 15,120 | 16,004 | yesterday's best (`n42_follower`) |
| --- | --- | --- | --- | --- | --- | --- |
| motion matching | .59 | .32 | .39 | .34 | .46 | .20 |
| the imaginer | .40 | .30 | .24 | .29 | .40 | .14 |
| himself, from noise | .74 | .45 | .27 | .37 | .45 | .09 |
| all three | .57 | .35 | .30 | .33 | .43 | .15 |

- **Nothing was gained for good after round 6,480**, and yesterday's policy stays the better one. The bars met: gentle
  steps 0.97 of motion matching's behind it and 0.87 behind the imaginer; told to dance, he hardly ever stands still.
  Not met: every bar that counts falls.
- **Smaller steps of learning did not help**: all three at 0.40 after those ten minutes, where 0.22 was the bar.
- **The imagined walk is a walk, the imagined dance is not a dance.** `01_precise`, alone: gentle steps of 1.20 m
  against 1.34, 86 % of the way asked against 95. In a dance his hands and feet go at 0.34 m/s beside his hips, motion
  matching's at 0.78, and he hardly moves for a quarter of it. `01_pulled_back`, the noon's, was slower still: 0.27.
- **Why the dance dies** (robotgpu_plan.md 4.28): seven eighths of the speed is lost by the autoencoder, which gives
  back 0.86 of how fast the joints turn; each chunk goes on from the last one's frame, so what is lost adds up; and the
  mean of two motions that go different ways is slow. The nineteenth night's code of a motion is written by hand, says
  how much movement there is in it, and is given it back at play.

## Changed in the evening (Dec 23, 20:00), before the run

The second recipe: `saves_himself_apart_metres = 0.12`, `answers_apart_metres = 0.18`; both judged `from_noise` besides.
(The first had the two rules too until 21:10. From nothing a pose 12 cm off is the common case, and three chunks of
four would have been made from noise in the run where he learns to follow: it is the afternoon's again, whose policy is
known.)
The judge plays by the same two rules (`robot_stream.Together`), and motion matching's stand is held since this
afternoon. Behind both leaders the policy of n42 now falls about every five and seven minutes over all the sticks but
the shoved stand: it meets most of the bars above already. Read the night beside those numbers, not only the bars.

## Three imaginers beside him (Dec 23, 21:00)

Simon, 20:46: "Maybe we need big chunks and enough variety and precision so that we get actual generation of clean
walking with real big steps." The follower's chunk is the paper's, a tenth of a second; it is the imaginer who draws the
steps. So three are taught tonight, one after the other, on what the follower leaves free of the card
(`imaginers_eighteenth.bat`, `imaginers/`; robotgpu_plan.md 4.25 m). The first of today still leads him.

Their trainer is the one repaired at 21:25, after its code was read through (`imaginer_trainer_n18.exe`):

- one window in six begins exactly where he was answered, as each of his chunks does at play; it was one in twenty
  (`answers_first_share`);
- a half-risen body is answered as one on its way up, whatever the body before it was doing;
- his file is written before the last check on the card.

| | what it is to show | about |
| --- | --- | --- |
| `01_precise` | 16 frames in a code twice as fine, taught six times as long, five dances | 23:05 to 02:20 |
| `02_long` | 32 frames, two steps drawn at once | 02:20 to 05:45 |
| `03_small` | the first, half as wide, for the web page | 05:45 to 08:10 |

THEIR BARS, set before: alone, beside motion matching on the same sticks (the last lines of each `console.txt`). In
brackets, the one that leads tonight.

| what | the bar |
| --- | --- |
| a step, gentle and wild stick | 0.95 of motion matching's (0.95 and 0.91) |
| the way asked, once a second has passed | 0.95 of motion matching's (0.95 and 0.90) |
| turned about, the way asked | 78 % (71; motion matching 82) |
| toes sliding, gentle and wild stick | 1.2 times motion matching's (1.4 and 1.8) |
| five dances: hardly moving | under 5 % (2 % on one dance; today's second, on five: 49 %) |

In the morning, first the follower's judgements, a column each (from `zig-out/windows/ninth`):

    python -I n19_morning_night/night_table.py night18_imagined/02_steered/course.csv

then the imaginers', side by side (`play_table.py` there, over `night18_imaginers/*/console.txt`); then tonight's
follower behind each of them,
judged on the processor. `n19_morning_night/<imaginer>/run.zon` is `02_steered.zon` with that imaginer in the place of
`../imaginer.znet`; from `zig-out/windows/ninth`:

    geno_trainer_n18.exe --run=n19_morning_night/01_precise --judge-course --course-ways=answered,imagined
        --policy=night18_imagined/02_steered/chunk_policy.znet --course-motions=01_precise.json

Tried at 22:01 on the trial's files: each of the three leads, a judgement of four characters in 3 to 6 seconds.
