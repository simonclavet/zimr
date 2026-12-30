# The twenty-fourth night: he learns by trial

WHAT IT IS FOR. Simon, Dec 29, 08:19: "Lets try to be as physical as possible by default. Next nights lets use ppo to
finetune so we actually control velocity precisely without falling. Ppo is slow and noisy, but normally, after a night,
it ends up doing what we want, right?" How he learns, and why so, is in `src/notes/robotgpu_plan.md`, 4.37; here is what
is played, what was tried before it, and what it has to reach.

    walker.zon        the night: 256 of him in the game itself, on the laptop's processor
    run_night24.bat   starts it, and ends it at half past seven in the morning

TO PLAY IT, or a trial of it: a folder with a `walker.zon` in it, then

    zbuild walker-trainer -Dtrainer-fast=true
    zig-out/headless/bin/walker_trainer --run <folder> --threads 16

It starts from the network that the game has, writes his average to `walker.znet` at each judgement, one every hour to
`walker_060.znet` and so on, and what he did to `practice.csv` and `judged.csv`. `--measure <file>` judges a network by
itself, land by land. No graphics card is asked for.

## How a number is read

Every network is judged on the same 948 s of play: level land, nine stairs and hills of cubes, at the game's walk (3.78
m/s) and run (6.16), straight on, turning, aside and back, jumping, and right about, with a new wish every second or
two; four times over, his leader waiting for him by a little more or less. Right about came last, with "A pace of his
own": every table before that one is of the other 756 s.

- FIRST SECOND: of the way that a new wish asks for in its first second, the player makes so much.
- THEN OFF: after that second, how far the player's speed is from the one asked, in m/s, whichever way it is off.
- PULLED: how hard the force draws him along, on average, in his own weights. TURNED: how hard it turns him upright, as
  his weight on a lever of so many metres.
- SLIDES: how fast a foot goes over the ground that it stands on. LOW: the share of the time that he is down, or nearly.

And in four holds, which differ in how much he is helped:

| Hold | draws him by at most | turns him upright | his say where the player goes | asked for what he lacks, caught |
|---|---|---|---|---|
| `looser`, the game's | 2 weights | at 4 Hz | half | yes |
| `lighter` (`robot_walker.Settings.light`) | 1 weight | at 1 Hz | three quarters | yes |
| `own_legs` | half his weight | at 1 Hz | three quarters | yes |
| `none` | nothing | nothing | all | no |

ASKED FOR WHAT HE LACKS: his leader asks for more than the keys, by twice what he lacks of the speed that is due by then
(below, "What is due"). CAUGHT: the further his hips lean from upright, past 20 degrees, the more quickly he is turned
back, and at 45 at 8 Hz. All trials but the last were played before that: the first six without any hand, and turned
upright at 2 Hz in `lighter` and `own_legs`; the others with one of 5 Hz. In `looser` there was neither.

## What there was before it

The network that the game has, and those of the night before (`../twenty_third_night/README.md`), untaught and without
being asked for what they lack:

| Network | hold | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|---|
| the game's | `looser` | 66.6 % | 0.44 | 0.79 | 0.58 m | 92 cm/s | 0.2 % |
| | `lighter` | 52.6 % | 1.02 | 0.65 | 0.48 m | 91 cm/s | 4.8 % |
| | `own_legs` | 36.2 % | 1.75 | 0.47 | 0.40 m | 66 cm/s | 1.4 % |
| | `none` | 12.9 % | 3.70 | 0 | 0 | 44 cm/s | 24.1 % |
| night 23, the steadiest | `looser` | | 0.46 | 0.74 | 0.57 m | | |
| night 23, inside the force | `looser` | 68.2 % | 0.39 | 0.70 | | | |
| | `lighter` | 58.3 % | 0.81 | 0.57 | | | |

So the networks of Simon's own takes are not needed to begin with: a quarter of an hour of trying, from the game's own
network, does more. And what comes of it may go into the game, since that network and its takes are public.

## How much a night is

THE LAPTOP PLAYS 27,500 DECISIONS A SECOND, on 16 threads (Ryzen 7 260). That makes about 790 million in eight hours, or
63,000 rounds of 4,096 tenths of a second. Walkers of others need 147 to 197 million steps from nothing (IsaacLab), and
he walks already. The cloud's box plays 4,000 to 6,000, so twelve minutes there are two or three on the laptop.

THE FIRST GAINS COME WITHIN MINUTES, and then he goes on by little and little. That is not noise that more hours would
overcome: 128 changes tried in one and the same moment say what could be gained there at all, and most of it is no rule
that a network could learn (4.37 m). What moved him most on Dec 29 was not more practice but what he practised in, and
what he was asked for.

## The trials

Twelve minutes each on the cloud's box, 64 of him, from the game's network; a step of 3e-3 at first and 3e-4 at last.
Judged without being asked for what he lacks (first three), and with it, however fast (last three).

| Trial | what he practised | hold | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|---|---|
| 1 | in three holds at once (`looser`, `lighter`, `none`), stretches of 4 tenths | `looser` | 68.3 % | 0.38 | 0.69 | 0.43 m | 61 | 0.2 % |
| | | `lighter` | 55.0 % | 0.61 | 0.57 | 0.30 m | 56 | 1.7 % |
| 2 | the same, stretches of 16 tenths | `looser` | 67.1 % | 0.32 | 0.70 | 0.44 m | 65 | 0.0 % |
| | | `lighter` | 54.3 % | 0.65 | 0.59 | 0.30 m | 55 | 0.3 % |
| | | `own_legs` | 38.9 % | 1.18 | 0.45 | 0.29 m | 47 | 0.3 % |
| 3 | in `own_legs` alone | `looser` | 67.2 % | 0.34 | 0.69 | 0.44 m | 77 | 0.1 % |
| | | `lighter` | 55.2 % | 0.55 | 0.56 | 0.29 m | 51 | 0.1 % |
| | | `own_legs` | 40.3 % | 0.98 | 0.43 | 0.27 m | 47 | 0.0 % |
| 3, asked for more | | `lighter` | 58.7 % | 0.44 | 0.61 | 0.33 m | 72 | 1.8 % |
| | | `own_legs` | 43.2 % | 0.79 | 0.44 | 0.29 m | 55 | 0.3 % |
| 4 | half in `lighter`, half in `own_legs`, asked for more | `lighter` | 59.4 % | 0.42 | 0.62 | 0.31 m | 67 | 1.1 % |
| | | `own_legs` | 41.5 % | 0.82 | 0.45 | 0.28 m | 50 | 0.1 % |
| 5 | half in `own_legs`, half so and turned upright at 1 Hz | `lighter` | 59.0 % | 0.44 | 0.63 | 0.32 m | 68 | 0.9 % |
| | | `own_legs` | 43.4 % | 0.90 | 0.46 | 0.31 m | 55 | 0.9 % |
| 6 | as 4, but on the laptop: 256 of him, 20 minutes, 2,638 rounds | `looser` | 68.3 % | 0.37 | 0.67 | 0.39 m | 64 | 0.1 % |
| | | `lighter` | 62.3 % | 0.33 | 0.58 | 0.27 m | 57 | 0.2 % |
| | | `own_legs` | 45.2 % | 0.61 | 0.44 | 0.26 m | 48 | 0.0 % |
| | | `none` | 6.0 % | 4.26 | 0 | 0 | 55 | 54.3 % |

- **A CRITIC FROM SHORT STRETCHES HARDLY FEARS A FALL** (2 against 1): 4.37 k.
- **WHAT HE LACKS TEACHES HIM** (3 against 2): with at most half his weight to draw him along he is slow and does not
  fall, and practice there makes him better in every light hold.
- **HE IS ASKED FOR WHAT HE LACKS** (3, asked for more): nothing had told him that he was slow. At the walk he is a
  quarter more exact, 0.32 m/s off for 0.44, and never low. At the run he does nearly all he can already, and falls. So
  nobody asked him to go faster than 6 m/s for it: low for 0.6 % of the time for 1.8, 0.48 m/s off for 0.44. (Until the
  hand below.)
- **LESS HELP TO KEEP UPRIGHT TEACHES NOTHING MORE** (5): turned at 1 Hz he lies for 7 % of the time after that
  practice, and for 8 % after trial 4, which never saw it.
- **AT FULL SIZE** (6) the first five minutes brought most of it, and the other fifteen went on by little and little:
  `lighter` 0.83, 0.37, 0.37, 0.37, 0.33 m/s off after 0, 5, 10, 15, 20 minutes; `own_legs` 1.64, 0.84, 0.74, 0.73,
  0.61. Without any force he became worse: nobody teaches him that, and a night of it would not do.

## The hand that catches him

In 1,512 s he fell 21 times, nearly always as he ran backward or aside, or up stairs; and over the half second before,
his hips came to lean 30 to 50 degrees. So there is a hand (`robot_walker.Settings.Catch`) from 20 degrees on, and none
before that. Another trial like 4, but twice as long, was then judged so:

| At most his weight draws him | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|
| turned upright at 2 Hz, no hand | 60.0 % | 0.44 | 0.58 | 0.28 m | 56 | 0.4 % |
| at 2 Hz, and the hand | 60.3 % | 0.44 | 0.59 | 0.28 m | 57 | 0.0 % |
| at 1 Hz, and the hand | 60.6 % | 0.42 | 0.60 | 0.19 m | 59 | 0.2 % |
| at half a Hz, and the hand | 61.9 % | 0.43 | 0.62 | 0.15 m | 65 | 0.1 % |
| at 1 Hz, no hand (trials 4 and 5) | | | | | | 7 to 8 % |

(That hand also drew him, by up to two weights. The one of now only turns him: the same falls, and `own_legs` 0.69 m/s
off for 0.62 after trial 7. What he had won by leaning, he would have leaned for after a night.)

It takes the falls away, helps him no more than before on average, and then he needs a quarter of the rest: `lighter`
and `own_legs` are turned upright at 1 Hz since, a sixteenth of the game's spring. Twelve minutes more of practice with
it (trial 7, a quarter each at 1, 0.5, 0.25 and 0.05 of his weight): never low in any of them, 0.43, 0.68, 1.19 and 2.01
m/s off. How exact he is hangs on how hard he is drawn, and he learns to do without it only slowly.

HOW OFTEN IT IS THERE (the last column of `judged.csv`): 2 % of the time as he walks over level land, 5 to 8 % on hills
and stairs, and at the run 15, 23 and 20 %, for a runner leans, and so does his leader. That costs nothing: he is turned
to where his leader leans, and where both lean alike there is nothing to turn. A hand that looks at how far he leans
otherwise than his leader is there less often, and does no better: from 20 to 45 degrees it comes too late, low for 1.0
%; from 15 to 35 he is low for 0.3 % and turned as much, 0.20 m.

And with the hand there his leader may ask him for up to 8 m/s, in place of 6: 0.38 m/s off for 0.42, all of it won at
the run; his feet slide 63 cm/s for 53, and he is low for 0.1 %.

HOW MUCH OF THE LEAD IS HIS is a choice of the game's, and not of the night's: after trial 7, held by at most his
weight, he makes 65 % of the first second with half the lead, 62 % with three quarters and 62 % with all of it, is then
0.34, 0.38 and 0.45 m/s off, and is pulled by 0.62, 0.60 and 0.61.

WHAT IS EXACT ALREADY: walking straight on over level land for five seconds, after trial 7, in `lighter`, he goes 3.79
m/s with a wobble of 0.06 where 3.78 is asked, drawn by 0.19 of his weight; the game's network in `looser` 3.66 with
0.29, drawn by 0.35. What is left comes in the second after a turn, and at the run.

## More of it, at full size

Two more trials on the laptop, 256 of him, half in `lighter` and half in `own_legs`, both with that hand: 8 with steps
that fall from 3e-3 to 3e-4 within its 20 minutes, 9 the beginning of a night, with large ones all the while.

| Trial | hold | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|---|
| 8, after 2,451 rounds | `looser` | 68.8 % | 0.36 | 0.67 | 0.41 m | 67 | 0.1 % |
| | `lighter` | 62.2 % | 0.36 | 0.59 | 0.19 m | 55 | 0.1 % |
| | `own_legs` | 46.5 % | 0.63 | 0.47 | 0.19 m | 53 | 0.1 % |
| 9, after 3,017 rounds | `looser` | 68.7 % | 0.37 | 0.66 | 0.40 m | 58 | 0.1 % |
| | `lighter` | 62.6 % | 0.36 | 0.58 | 0.19 m | 55 | 0.1 % |
| | `own_legs` | 45.2 % | 0.61 | 0.44 | 0.18 m | 50 | 0.0 % |

`lighter` stands still from ten minutes on in both. 17,472 single tries say why: by then one more step brings a tenth of
what it brought in the beginning, and the other layers of his network would learn the same as the last one (4.37 u).

## What is due

Then somebody drew him, today's body beside the practised one, the same keys. After a turn right about at the run he
went 7.1 m/s where 6.2 was asked: what he lacked was counted from the keys, all of the turn at once, and his leader
still asked for more when he had made it. Now a new wish is due by and by, 16 m/s more in each second
(`robot_walker.Settings.due_mps2`), and he is asked for twice what he lacks of that. The hand turns at up to 8 Hz since,
and the game has both. Nobody had practised anything new for it:

| Network | held as | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|---|
| the game's | in the game until Dec 29 | 66.6 % | 0.44 | 0.79 | 0.58 m | 92 | 0.2 % |
| | `looser` | 69.6 % | 0.34 | 0.84 | 0.60 m | 93 | 0.1 % |
| | `looser`, but a quarter of the lead | 74.1 % | 0.20 | 0.91 | 0.61 m | 98 | 0.4 % |
| | `lighter` | 59.1 % | 0.94 | 0.68 | 0.44 m | 100 | 0.9 % |
| | `own_legs` | 39.0 % | 1.50 | 0.48 | 0.38 m | 72 | 0.7 % |
| after 37 minutes of practice in the cloud | `looser` | 70.5 % | 0.27 | 0.74 | 0.46 m | 83 | 0.1 % |
| | `lighter`, before | 62.5 % | 0.39 | 0.59 | 0.19 m | 61 | 0.2 % |
| | `lighter` | 62.0 % | 0.34 | 0.59 | 0.20 m | 57 | 0.1 % |
| | `own_legs` | 45.2 % | 0.72 | 0.45 | 0.19 m | 54 | 0.0 % |

In `own_legs` it changes nothing: there he lacks the strength, and nobody has it by asking. With it a tenth trial on the
laptop, 1,854 rounds in 14 minutes until somebody touched it: `lighter` 62.3 %, 0.31 off, pulled 0.59, turned 0.20 m;
`own_legs` 45.8 %, 0.65; `looser` 70.9 %, 0.29.

## A pace of his own

The same drawing had more to say. For half a second after such a turn he was drawn along with both legs behind him, like
somebody on water skis, and none of the numbers had seen it. His leader did the same: its motions were captured at up to
4 m/s, it is asked for 6 to 8, and it made up for that with longer strides alone. It begins to run back by a motion of
1.5 m/s, so its strides had to be 4.7 times as long; its feet were left up to 1.9 m behind it, a metre further than its
legs reach. Now its motions play faster too, by the root of what is missing, up to 1.8 times
(`robot_walker.Settings.most_pace`). It is what Simon had proposed the evening before, a leader played 40 percent
faster. Again nobody has practised anything for it:

| Network | held as | first second | then off | pulled | turned | slides | low |
|---|---|---|---|---|---|---|---|
| the game's | `looser`, before | 63.6 % | 0.36 | 0.86 | 0.62 m | 98 | 0.2 % |
| | `looser` | 65.9 % | 0.22 | 0.75 | 0.62 m | 95 | 0.0 % |
| | `lighter`, before | 52.8 % | 1.07 | 0.68 | 0.46 m | 101 | 1.0 % |
| | `lighter` | 52.5 % | 0.70 | 0.66 | 0.41 m | 91 | 0.5 % |
| | `own_legs`, before | 31.6 % | 1.55 | 0.46 | 0.39 m | 72 | 0.8 % |
| | `own_legs` | 36.1 % | 1.15 | 0.46 | 0.33 m | 76 | 0.1 % |
| after 37 minutes of practice in the cloud, before this | `looser`, before | 64.3 % | 0.27 | 0.76 | 0.47 m | 85 | 0.1 % |
| | `looser` | 67.1 % | 0.24 | 0.68 | 0.50 m | 73 | 0.0 % |
| | `lighter`, before | 53.1 % | 0.37 | 0.60 | 0.21 m | 61 | 0.1 % |
| | `lighter` | 55.2 % | 0.35 | 0.61 | 0.23 m | 63 | 0.2 % |
| | `own_legs`, before | 34.6 % | 0.81 | 0.44 | 0.20 m | 54 | 0.0 % |
| | `own_legs` | 37.7 % | 0.78 | 0.45 | 0.23 m | 58 | 0.0 % |

He also learns more quickly behind such a leader. After 14 minutes in the cloud (6.4 million decisions, four minutes of
the laptop's) he was as good as after 37 before it: `lighter` 0.38 m/s off, pulled by 0.60 of his weight, `own_legs`
0.79, and `looser` 0.23 at 0.66 of his weight.

## Paused on Dec 29, 18:18, on Simon's word

Nothing runs or waits anywhere, and the night has not been started. What is left, in this order:

1. A folder for the night built from main: the one on the laptop is of 39040eb1, before the leader had a pace of his own.
2. Twenty minutes of it on the laptop at full size, and from that the bars that the night has to pass.
3. The night, on Simon's word alone. He was asked on Dec 29 at 15:19 whether it may start by itself, and has not answered.
4. For him to try it: the trainer writes the layer that learned beside each network (`walker_head.znet`, 461 KB), and a
   game puts it on with `Player.wearHead`. The button for it is on the game's branch of this thread, not in its main.

## The night

`walker.zon`: 256 of him, half in `lighter` and half in `own_legs`, judged every 20 minutes in all four holds, kept
every hour. A round may change him by 3e-3 (a KL divergence) as he begins and by 2e-4 as he ends; his average is over
the last fifth of all rounds, and that is who is judged and kept.

TO START IT, on Simon's word alone and with the charger in: a folder with `walker_trainer.exe`, built on that machine
from main with `zbuild walker-trainer -Dtrainer-fast=true`, `run_night24.bat`, and `walker.zon` in a folder `night`;
then a double click on the `.bat`. It runs below normal priority, asks for no graphics card, and is over at half past
seven in the morning, or when a file `stop` is laid into `night`, or when its window is closed.
