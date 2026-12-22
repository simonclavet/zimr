# Motion-matching fixtures

The test data of `src/motion_matching.zig` (`src/notes/motion_matching_plan.md`, stage MM0): flomo's own numbers,
which the port is checked against (decision D10), a capture whose aim moves independently of its walk, and one of a
skeleton turned otherwise than Geno's.

| file | what it is | size |
|---|---|---|
| `flomo_walk1_subject2.mmdump` | flomo's database for `assets/mocap/lafan1/walk1_subject2.bvh` (Geno, 20 s at 60 fps, no fingers) | 1.2 MB |
| `aiming1_subject1_cut.bvh` | 6 s of LAFAN1-resolved `aiming1_subject1` on Geno, fingers dropped: walking at about 0.9 m/s while aiming 40 degrees aside on average, 82 at most, the aim turning at 89 degrees a second on average | 1.0 MB |
| `flomo_aiming1_subject1_cut.mmdump` | flomo's database for the cut above | 0.4 MB |
| `walk1_subject5_cut.bvh` | the first 8 frames of LAFAN1's own `walk1_subject5`, on LAFAN1's own skeleton, standing with its arms down: y up in the poses, while the spine's bones lie along x | 8 KB |

LAFAN1 is Ubisoft La Forge's dataset (CC BY-NC-ND 4.0), here as Holden's LaFAN resolved on Geno, like the clips in
`assets/mocap/lafan1`.

## The dumps

Written by flomo itself: `flomo.exe -dumpmm <take.bvh> <out.mmdump>`, a headless mode added to Simon's
`C:\dev\tests202601\Flomo\src\flomo.cpp` (`DumpMotionMatchingGolden`, an uncommitted addition in his tree). It loads
the one take exactly as flomo's window loads it - `CharacterDataLoadFromFile`, then `flomo_config.json` (Simon's tuned
weights: 34 feature numbers), then `AnimDatabaseRebuild` - and writes:

* what was loaded: frame count and time, scale (0.01: centimetres), up axis, the skeleton with its end sites (flomo
  keeps each one as a joint named `End Site`: 46 joints here, 35 of them named), the roles flomo's candidate lists
  found, and the configuration;
* the anchor's tracks over the whole take: the magic anchor's position and yaw, its smoothed velocity and acceleration,
  its velocity in its own frame and its yaw rate, their lookahead extrapolations, the aim direction and rate, the hips
  in the anchor, the toes in the anchor (current and lookahead), the legal start frames;
* the per-joint arrays at sampled frames (every tenth, and three at each end): global positions and rotations, local
  positions and rotations (the hips relative to the anchor, as flomo overwrites them), joint velocities in the anchor's
  frame, and the pose rows the cursors play (`6j + 21` numbers);
* the features over the whole take, raw and normalised, with their per-dimension mean, min and max and per-kind spread;
* 100 queries and flomo's brute-force answers: even queries are a frame's own features, odd ones get noise of half
  their kind's spread (a fixed xorshift32), sources spread over the whole take. Each answer is `MotionMatchingSearch`'s
  own, checked against a second scan that also records the runner-up.

The format: `FLOMOMM1`, a u32 version (1), then sections to the end of the file, each a 48-byte zero-padded name, a
u32 kind (0 f32, 1 i32, 2 text), u32 rows, u32 cols, then rows x cols values, little endian. Vector3 arrays have 3
columns, Rot6d arrays 6 (the turned x axis, then the turned y axis - `zm.twoAxis`'s layout). `FlomoDump` in
`src/motion_matching.zig` reads it in place, by name.

### How they were made (Dec 20)

Simon's flomo tree did not build as it stood: his uncommitted `balltree.h` (Mar 22, 12:28) declares
`BisectionCluster`, `PointAt` and `FeatureDistSquared`, which `kmeans_clustering.h` also declares. So the dumps came
from a copy of `Flomo/src` with `balltree.h` taken from the repository's HEAD (2ac1660), configured with
`-DUSE_TINY_CUDA_NN=OFF` (tiny-cuda-nn is used only behind its `#ifdef`, by a test the dump never runs) on the
Visual Studio 2022 Community instance (`-DCMAKE_GENERATOR_INSTANCE`; the BuildTools instance has no CUDA integration).
`balltree.h` is not on the dump's path at all; the copy only made the file compile.

To regenerate, from the folder holding a built `flomo.exe` (its `flomo_config.json` is read from flomo's source root):

    flomo.exe -dumpmm C:/dev/zimr_bob/assets/mocap/lafan1/walk1_subject2.bvh flomo_walk1_subject2.mmdump
    flomo.exe -dumpmm aiming1_subject1_cut.bvh flomo_aiming1_subject1_cut.mmdump

## The aiming cut

    zig build bvh-trim -- <Flomo>/data/lafan/bvh/aiming1_subject1.bvh src/tests/fixtures/motion_matching/aiming1_subject1_cut.bvh 3180 360 Thumb Index Middle Ring Pinky

Frames 3180 to 3540 of the take's 14,367: the six seconds, among those of frames 600 to 3600, where the character
walks the whole time and the aim moves most - read from a flomo dump of those 50 seconds (the aim's angle to the
anchor's velocity, and its rate).

## The cut on LAFAN1's own skeleton (Dec 21)

`walk1_subject5.bvh` as `zig build lafan-db` writes it out of Holden's database (`assets/mocap/lafan1` held it until Dec
21) up to its eighth frame - the first 142 lines - with `Frames: 3600` made `Frames: 8`. Its hips' and spine's joints
are turned otherwise than Geno's, so it tells a rule read from the poses from one read from the offsets: the up axis,
and which of a joint's own axes points forward (the plan's F17 and F18).
