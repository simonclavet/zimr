# The walking body, from a cloud session

Everything a session needs that has only this repository: to put the body into the game, to judge a network, to train
on.

**To put him into the game, a normal checkout is enough.** His network is `assets/policies/geno_policy_ground.znet`
(12 MB; `geno_policy_ground` in `assets/assets.zon`). The shortest example that plays him in the game's own setting -
the file read, a field of the land's tops, a leader, the helping force - is the test "the game's network, on land high
up" in `src/robot_lab.zig`. The plan, step by step, is `src/notes/ragdoll_work_plan.md`, part one: R1, R2, R3, R5.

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
| `night20_land_end/05_hints/chunk_policy.znet` | the night's last network, whole, to train on from: the game's is made of it |
| `night20_land_end/04_following`, `03_own_motion` | the two before it; each run's `run.zon` says what it began from |
| `n42_follower/01_from_own` | Dec 23's best, the one to beat on a flat floor |
| `night19_first/imaginer.znet` | the network that makes up motions, which the recipes read |
| `game_judge/night20/run.zon` | the judge's folder: behind the game's own seven takes |

The recordings (LAFAN1) are not in it: they are Ubisoft's, to be had from their own repository under their own
licence. With them, the two libraries are cut again, to the byte as on the laptop:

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

Training itself needs a real graphics card: a night is the laptop's. A new network for the game is made of a trained
one with `--run=<run> --judge-saved --policy=<chunk_policy.znet> --player=<file>`, which opens the card too.

CHECKED on Windows, Dec 26, from a folder holding that branch and the libraries alone: 8 characters, nobody fell,
helped with 59 % of his weight. Not tried on Linux.
