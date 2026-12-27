# The walking body, from a cloud session

Everything a session needs that has only this repository: to put the body into the game, to judge a network, to train
on.

**To put him into the game, a normal checkout is enough.** His network is `assets/policies/geno_policy_ground.znet`
(12 MB; `geno_policy_ground` in `assets/assets.zon`); a game with a repository of its own takes a copy of that file into
its assets, and finds him under `@import("zimr").robot_lab.ChunkShow`. The shortest example that plays him in the game's
own setting - the file read, a field of the land's tops, a leader, the helping force - is the test "the game's network,
on land high up" in `src/robot_lab.zig`. The plan, step by step, is `ragdoll_work_plan.md` among the game's notes, part
one: R1, R2, R3, R5.

```sh
zbuild test-robot_lab "-Dtest-filter=the game's network" -Dtest-report
```

All of him runs on the processor: no graphics card is needed to play, test or judge him.

**To judge or to train, take the branch `networks`** beside your own folder. It holds the trainer's files as they lie
on Simon's laptop, so every recipe's paths are right as they are:

```sh
git fetch --depth 1 origin networks && git worktree add --detach ../zimr_networks FETCH_HEAD
```

| In the branch | What it is |
|---|---|
| **`night21_steps/06_big_steps/chunk_policy.znet`** | **THE NEWEST, Dec 27: walks, runs and strafes with big steps on a flat floor, his right hand up** |
| `night21_on/02_broad` | the long run of that night, which it began from |
| `night20_land_end/05_hints/chunk_policy.znet` | Dec 26's last network, whole, to train on from: the game's is made of it |
| `night20_land_end/04_following`, `03_own_motion` | the two before it; each run's `run.zon` says what it began from |
| `n42_follower/01_from_own` | Dec 23's best, the one that falls least on a flat floor |
| `night19_first/imaginer.znet` | the network that makes up motions, which the recipes read |
| `game_judge/night20/run.zon` | the judge's folder, for all of them: behind the game's own seven takes |
| `lantern_nav/motions.zon` | the list of the takes the newest learned from, not the takes |

**Two of them, and each has its own way to be led.** The game's network sees the ground and gets up; the newest sees no
ground, was never shoved and does not get up: where he falls, he lies. The newest is TOLD WHERE SIX POINTS OF HIM GO
(`from_noise`) and never handed the whole motion (`answered`): handed it, he shuffles.

THE TAKES ARE NOT IN IT. LAFAN1's are Ubisoft's, to be had from their own repository under their own licence. Simon's
own, which the newest learned from, are on his laptop alone, so its runs can be judged here but not carried on. With
LAFAN1's, the two other libraries are cut again, to the byte as on the laptop:

```sh
python remake_library.py <LAFAN1's .bvh> library_game.txt ../zimr_networks/game_takes
python remake_library.py <LAFAN1's .bvh> library_training.txt ../zimr_networks/lafan_stream_strafing
```

The judge in the game's setting, run from the branch's folder (built by `zbuild geno-trainer -Dmode=release`, it lies
in `zig-out/headless/bin`; on the laptop 64 characters take half a minute). Without the flags after `--course-ground`
he is alone:

```sh
geno_trainer --run=game_judge/night20 --judge-course --policy=night20_land_end/05_hints/chunk_policy.znet \
    --course-ways=answered --course-sticks=gentle,wild --course-characters=64 --course-ground=1 \
    --course-help=2 --course-help-frequency=1.5 --course-help-joints=0.5 --course-help-lever=5 \
    --course-help-turning=10 --course-wall-grip=0 --course-strayed=inf --course-apart=inf --course-again=inf
```

And the newest beside Dec 23's best, on the flat floor, which takes about a minute and a half each. The policy is read
from `--policy`; the run's folder gives only the takes and the settings of the judge:

```sh
for net in night21_steps/06_big_steps n42_follower/01_from_own; do
    geno_trainer --run=game_judge/night20 --judge-course --policy=$net/chunk_policy.znet \
        --course-ways=answered,from_noise --course-sticks=gentle,wild,turning,strafing --course-characters=64 \
        --course-ground=0 > $(basename $net).log
done
python ../zimr/scripts/geno_course_table.py 01_from_own.log 06_big_steps.log
```

It should say this (Dec 27; told six points; on takes that the newest had never seen; the seconds between two falls
scatter by a third from one judgement to the next):

| The stick | | A fall every | Of the way asked, in the 1st second | After it | A step |
|---|---|---|---|---|---|
| calm | Dec 23's best | none in 3,838 s | 65 % | 81 % | 1.20 m |
| | the newest | 3,833 s | 68 % | 85 % | 1.34 m |
| | the game's | 115 s | 61 % | 78 % | 0.89 m |
| | motion matching | - | 83 % | 99 % | 1.58 m |
| wild | Dec 23's best | 728 s | 28 % | 62 % | 1.25 m |
| | the newest | 522 s | 32 % | 72 % | 1.44 m |
| | the game's | 25 s | 25 % | 59 % | 0.97 m |
| | motion matching | - | 39 % | 74 % | 1.57 m |
| a run turned back | Dec 23's best | none in 1,598 s | -3 % | 59 % | 1.27 m |
| | the newest | 307 s | -4 % | 70 % | 1.52 m |
| | the game's | 24 s | -5 % | 55 % | 0.98 m |
| | motion matching | - | 5 % | 76 % | 1.64 m |
| strafes | Dec 23's best | 1,580 s | 8 % | 53 % | 0.49 m |
| | the newest | none in 1,598 s | 17 % | 77 % | 0.81 m |
| | the game's | 64 s | 6 % | 57 % | 0.50 m |
| | motion matching | - | 38 % | 88 % | 1.12 m |

`scripts/geno_first_second.py` looks at that first second by the tenth, and `scripts/geno_motion_page.py` makes a page
that plays the judged minutes on a phone.

Training itself needs a real graphics card: a night is the laptop's (`src/notes/robotgpu_plan.md`, 4.32). A new
network for the game is made of a trained one with
`--run=<run> --judge-saved --policy=<chunk_policy.znet> --player=<file>`, which opens the card too.

CHECKED on Windows, Dec 26 and 27, from a folder holding that branch and the libraries alone: 8 characters on the
game's ground, nobody fell, helped with 59 % of his weight; and the table above, 64 characters. Not tried on Linux.
