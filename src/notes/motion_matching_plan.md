# motion_matching_plan.md - flomo's motion matching, native to zimr

STATUS (Dec 20, v15 FINAL - every decision agreed Dec 19 - and UNDER WAY since Simon's go, Dec 20: "You can start
working on the plan in the bob branch"): written after a full read of flomo and a survey of zimr. MM0 to MM4 and the
take viewer (MM2v) DONE (Dec 21): the database, its search and the controller, checked against flomo's own numbers.
MM5, the feet, DONE (Dec 22). MM6: the page steers since Dec 21, by hand or by drops; its panels come next. MM10 is the
leader's since Dec 22, in geno_lab. Where the work stands is the journal (section 11).
  * D1 DECIDED (section 9): motion matching first, no machine learning, the feet included, and the product a page
    where dropped BVH or FBX becomes a controllable character at once. That settled D8 and D11 too.
  * D2 DECIDED: any humanoid skeleton; capsules first, then Geno's mesh, then the FBX's own skin.
  * D3 DECIDED: a starter set on arrival, which a drop replaces.
  * D4 DECIDED: build on character_flow now, by additions; consolidate the skeleton copies later.
  * D5 DECIDED: the ball tree in zimrnum, beside its nearest-neighbour measures.
  * D16 DECIDED: the 2-D ball-tree lab, built with the tree in MM1.
  * D14 DECIDED: guess the up axis, a units selector (auto by default), FBX's own settings, the stick's speed from
    the data.
  * D15 DECIDED: a drop of another skeleton replaces the database; within one drop the first skeleton wins.
  * D17 DECIDED (Dec 20): the order changed so that something runs on screen early - a take viewer right after
    MM2 (MM2v), and the page (MM6) before the feet (MM5).
  * D18 DECIDED (Dec 21): the search tree's nodes hold 8 children, not 64 - measured fastest on our tables (M-G4).
  * D19 DECIDED (Dec 21): a take's bones are each of one length, the skeleton's (F15); the search tree's clusters are
    counted rounded up, as RBMM's.
  * D20 DECIDED (Dec 21): LiXin's captures are never used; motion matching is tested on LAFAN1.
  * D6 DECIDED: one configurable anchor, flomo's and Holden's as presets, the hips and the root motion from one
    trajectory.
  * D7 DECIDED: flomo's two blend modes ported and configurable; inertialisation later, as a third mode.
  * D9 DECIDED: fix flomo's plain bugs, unify its doubled definitions, F8 a switch off by default.
  * D10 DECIDED: golden numbers from flomo itself, through a small dump mode added to flomo.cpp.
  * D12 DECIDED: the physics reference is this plan's last stage, MM10.
  * D13 DECIDED: this session ("Bob motion matching") does the work, in Bob's branch `zimr_bob` and folder
    `C:\dev\zimr_bob`, beside Bob's own session, and the plan lives there.
  * FINAL (Dec 19): every decision was listed back to Simon, and he agreed with all of them ("Yes agree on all").
    Implementation still waits for his go (claude.md, "MAKE A PLAN"; Simon, Dec 19: "Dont start just yet").
  * The robot work (`robotgpu_plan.md`, v8) stays the current plan until Simon names this one.

## 0. In one paragraph

flomo (`C:\dev\tests202601\Flomo`, C++20 + raylib + libtorch, Jan 28 to Mar 22 2026) is Simon's motion-matching
testbed. Its motion matching:
  * builds a database over Geno-skeleton clips: 12 kinds of features, normalised per kind;
  * searches it by brute force every 0.1-0.23 s;
  * plays up to ten blend cursors, each a copied 0.3 s segment of "pose features", their weights eased by double
    springs;
  * filters the blended pose by "lookahead dragging", moves the root from a "magic anchor", and keeps the feet with
    "virtual toes" (speed clamps, timed unlocking) and a two-bone leg IK.
Around it sit a GlimpseFlow + GlimpseDecompressor pair that can replace the search by a flow-matching generator,
and - uncommitted, Mar 22 - a K-ary ball tree meant to make the search sublinear.
zimr has no motion matching, but has most of what it stands on: BVH and FBX, a skeleton-and-take type with
mirroring and filters (`character_flow.zig`), the double spring and two-axis rotations (zm), Geno's skinned look
(`geno_dance`), gamepads, file input (drop and pick, browser and Windows), jobs, and a numerics library. This plan
builds a page where BVH or FBX takes are dropped and a character, steered by motion matching over them, appears at
once:
  * flomo's motion matching ported faithfully - its feet included, no learning - as one engine file and one
    example, measured;
  * each generic piece placed where zimr's other code can use it;
  * then improvements, one measured change at a time.

## 1. The goal, and what done means

THE GOAL (Simon, Dec 19, D1): "I want to focus on motion matching first. No machine learning. Including the clever
foot ik velocity representation. The end result of this example would be a web app in which we can drop bvh of fbx
and get a controllable character immediately".

The flow, on the web first and on Windows from the same source:
  * Drop one or more BVH or FBX takes of one skeleton.
  * They are read and prepared off the frame, in workers.
  * A character appears as soon as the first take is ready. Keys, a gamepad or touch sticks steer it - a velocity
    and an aim direction - by motion matching over what was dropped.
  * It behaves as flomo does: cursors, lookahead dragging, the anchor, the virtual toes and the leg IK.
  * Further drops of the same skeleton grow the database; a drop of another skeleton replaces it (D15).
  * Last (D12, MM10): on Geno's skeleton, the same steering drives Geno's simulated body, whose physics tracker
    follows the motion-matching pose.

THE GATES (each has its test or measurement in section 8):
  M-G1  THE PORT DOES WHAT FLOMO DOES. Played back exactly, one cursor at a time, the controller reproduces the
        database's poses (to 1e-5). The query's current-pose features equal the database row of the frame being
        played (to 1e-4). The search returns the brute-force answer. Optional (D10): flomo's own numbers for the
        same clip, matched.
  M-G2  THE CONTROLLER IS GOOD. On a scripted input course (straight, turns, stops, strafes, an aim held while
        moving): foot slip, joint jitter, the largest pose pop, and the gap between the root's velocity and the
        wanted one. Each is read as a ratio to the data's own (`character_flow.MotionMeasures`), and the course is
        repeated bitwise.
  M-G3  DROP TO CONTROL. Measured from the drop to a controllable character:
        * one 4-minute LAFAN1-resolved take (about 80 MB of text) on the laptop's Chrome, within a bar set from
          the first measurement (MM6): 2.5 s, where it took 1.8 to 2.1 (Dec 21);
        * the page at 60 fps throughout, the reading and preparing in workers - NOT YET: the take's landing holds its
          longest frame for 41 to 65 ms (F22 says what is left);
        * several takes dropped together: control as soon as the first is ready;
        * the phone: a smaller take, the same rules, and the search under a millisecond.
  M-G4  THE TREE. On every query of the course and on every database row, the ball tree returns the brute force's
        frame; its speed-up is measured on the largest database the native build loads.
  M-G5  WHAT A DROP MAY BE (D2: any humanoid). Each fixture of MM0 gives a standing, steerable character of the right
        size and up axis, or a refusal that names what is missing: Geno, a Mixamo FBX, an inch-unit BVH at
        120 fps, a Z-up file, a skeleton without toe joints.

## 2. Inventory of flomo

### 2.0 Where it is and what state it is in
* `C:\dev\tests202601` is github.com/simonclavet/tests202601 at `2ac1660` (Feb 26), plus uncommitted work of Mar 22:
  `Flomo/src/balltree.h` rewritten (648+, 391-), the previous version kept as `balltree_old.h`, and
  `flomo.cpp:4518-4519` turned on: `TestBallTree(); if (true) return 0;`. **As the tree stands, the GUI never
  opens** - flomo runs the ball-tree benchmark and exits.
* `BallTreeTestbed/` (Mar 22): a raylib window that collects clicked points - the start of a 2-D ball-tree
  visualiser - with an earlier copy of balltree.h and an `array2d.h`.
* The rest of the repository is not motion matching:
  * `FlomoGMR` is a GMR retargeter (Xsens to Geno), already mined by zimr's retarget arc (claude.md, "CHECK
    WHETHER THE REFERENCE ALREADY SOLVED IT").
  * `goforest` and `gogus` are Go, already zimr's `goban`.
* Code: about 27,000 lines of C++ in `Flomo/src`. `networksOldExperiments.h` (4,588) is included nowhere and no
  longer compiles. Much of the non-motion-matching code descends from Holden's BVHView and GenoView (the parser,
  scrubber, capsule renderer, profiler, geno_renderer, shaders, scripts) - which zimr already ported its own way
  (`mocap_plan.md`).
* Data on disk (`Flomo/data`):
  * `lafan/bvh`: 77 takes of LAFAN1-resolved on Geno - 75 joints (40 of them fingers), 60 fps, 6 channels on
    every joint; 978,767 frames, 271 minutes (walk 48, run 16, sprint 9, aiming 23, obstacles 62, dance 25, fight
    20, push 18, fall 15, ground 14, multiple 10, jumps 8). zimr's robot work already reads these
    (`robotgpu_plan.md` D26; 14 of them copied to `zig-out/windows/ninth/lafan`).
  * `lafan/fbx`, `motorica-retarget` (Geno.fbx, bind and stance), `Geno.bin`.
  * `timi/`: LiXin's captures, NEVER USED (D20): about 380 Xsens FBX files from a game studio's motion-matching shoot,
    plus a few converted `xs_*.fbx.bvh`.
* No trained network weights exist anywhere: `saved/` is gitignored and empty. A port of the networks retrains.

### 2.1 The database, built offline (`anim_database.h`, `AnimDatabaseRebuild` :1380-2721)
All clips must share the first clip's joint count. Joints are found by candidate names (:1470-1496): hips, toes,
feet, shins, thighs and hands, plus spine3 or chest, spine1 and head. A broken leg chain is only warned about.

| step | lines | what it computes |
|---|---|---|
| sample + FK | :1615-1648 | per frame: global positions and two-axis rotations, local positions and rotations (from Euler, every frame) |
| magic anchor | :1650-1713 | position = Spine1 on the floor (not smoothed); yaw = hips' forward on the floor, or (mode `HeadToRightHand`, the config's) `LerpAngle(hipYaw, head-to-right-hand yaw, 0.5)` |
| joint velocities | :1715-1760 | forward difference `(p[f+1]-p[f])/dt`, rotated by the inverse of the midpoint anchor yaw |
| joint accelerations | :1762-1799 | difference of those velocities |
| lookahead pose | :1803-1902 | `curr + n (next - curr)`, n = lookahead / frame time (0.07 s at 60 fps: n = 4.2), the two axes renormalised |
| anchor velocity | :1904-1986 | forward difference, then a Gaussian over 0.2 s (sigma = window / 4), per clip |
| root-space velocity, yaw rate | :1988-2006, :1945 | the smoothed velocity in the anchor's frame; the yaw rate from the wrapped yaw difference |
| anchor acceleration | :2008-2075 | difference of the smoothed velocity, Gaussian over 0.4 s |
| lookahead root motion | :2088-2135 | the same extrapolation applied to the root velocity and yaw rate |
| aim | :2137-2205 | per frame a unit XZ direction (head-to-right-hand, head forward or hips forward) and its yaw rate |
| hips in the anchor | :2213-2310 | the hips' position and rotation relative to the anchor overwrite joint 0's local transform: the hips become "just another bone" parented to the anchor; the same for the lookahead hips |
| toes in root space | :2314-2378 | current and lookahead toe positions in the anchor's frame |
| legal frames | :2382-2404 | at least 0.1 s from a clip's start and 1.0 s from its end (the search uses another rule: F5) |
| features | :2406-2443 | `ComputeRawFeaturesForFrame` (:935-1375) on every frame |
| normalisation | :2447-2535 | per-dimension mean, min and max; ONE standard deviation per feature KIND (pooled); then times the kind's weight - the weights are baked into the normalised table |
| pose features | :2540-2599 | the segment rows cursors play (`PoseFeatures`, `definitions.h:354`): lookahead two-axis rotation per joint (j x 6), hips position (3), lookahead root velocity XZ (2), yaw rate (1), lookahead toe positions (6), toe velocities (6), toe position difference XZ (2), toe speed difference (1) - `6j + 21` numbers |
| their normalisation | :2601-2715 | per-dimension mean and standard deviation, times hand weights: a bone table keyed by Geno names, times 5; root 0.4; yaw rate 3; toe terms 1 - used only by the networks and PCA |

Optional extras, outside the rebuild:
  * `CreateAugmentations` (`flomo.cpp:1494`) adds four copies of every clip - aim offset -45 and +45 degrees spread
    over spine1 to spine3 (`character_data.h:261`), and timescale 0.9 and 1.1 (`:337`) - then rebuilds.
  * Clustering, PCA and the precomputed training tables, used only by the networks (2.8).

### 2.2 The twelve feature kinds (`definitions.h:112`)
"pts" is the number of future times, 3 (0.2, 0.4 and 0.8 s). Database values come from `anim_database.h`, query
values from `motion_matching.h`. Weights are those in `flomo_config.json` (Simon's tuning); 0 turns a kind off.

| kind | dims | database value | query value | weight |
|---|---|---|---|---|
| ToePos | 4 | toes in the anchor's frame, XZ | toes of the pre-IK pose | 0 |
| ToeVel | 4 | BACKWARD difference, rotated by the current yaw | the cursors' blended toe velocities (FORWARD difference, midpoint yaw) - F3 | 1.3 |
| ToePosDiff | 2 | left minus right, XZ | blended from the segments | 1.3 |
| FutureVel | 2 x pts | smoothed anchor velocity at f + t | velocity plan: current eased toward wanted at max acceleration 4 m/s^2 (`motion_matching.h:20`) | 0 |
| FutureVelClamped | 2 x pts | the same, its length clamped to 1 m/s | the same | 0.8 |
| FutureSpeed | pts | its length | the same | 0.2 |
| PastPosition | 2 | anchor at f - 0.1 s | the position history (10 ms samples, 0.5 s) - F1 | 0.1 |
| FutureAimDirection | 2 x pts | aim at f + t | aim plan: from the live bones toward the wanted aim at most 180 degrees per 0.5 s (`:73`) | 0.6 |
| FutureAimVelocity | pts | aim yaw rate at f + t | the plan's angular velocity | 0.1 |
| HeadToSlowestToe | 2 | head to the speed-weighted toe | the same from the blended speeds | 0 |
| HeadToToeAverage | 2 | head to the toes' mean | the same | 0.1 |
| FutureAccelClamped | 2 x pts | smoothed acceleration, a dead zone of 1 m/s^2, remapped and capped at 3 | the plan's constant acceleration, the same remap | 0.6 |

With these weights the feature vector has 34 numbers.

### 2.3 Normalisation and search (`motion_matching.h:574`)
* The query is normalised like the table: (x - mean) / kind std x kind weight. A clamping variant exists
  (`anim_database.h:47`) but only the networks use it.
* The search is an exact brute-force squared L2 over every frame of every clip, 60 frames in from both ends
  (`controlled_character.h:485`) - not the legal frames of 2.1 (F5).
* Nothing biases toward continuing the current clip: every search spawns a cursor, even at the frame already
  playing. `preventBlendingCloseToExisting` exists but is off (`:503`).

### 2.4 The runtime controller (`controlled_character.h`, `ControlledCharacterUpdate` :318-1368)
In order, each frame:
1. VIRTUAL CONTROL (:363-392): a smoothed velocity that chases the wanted velocity at
   `virtualControlMaxAcceleration` (5.92 m/s^2 in the config) - not the 4.0 the feature plan assumes (F2).
2. EARLY SEARCH (:396-431): a big input change (velocity jump > 1 m/s or aim jump > 0.5) brings the next search to
   within 0.02 s, with a 0.2 s cooldown. The "previous input" is sampled every 15 ms so slow motion cannot
   accumulate a false trigger.
3. MODES (:433-550):
   * RandomSwitch: jump to a random legal frame every `switchInterval`.
   * MotionMatching: query (`ComputeMotionFeatures`), search, spawn a cursor every `mmSearchPeriod` (0.23 s).
   * GlimpseMode: the network makes the segment (2.9).
4. CURSORS (:553-637): at most 10. A spawned cursor copies `ceil(0.3 / dt) + 1` rows of pose features
   (`SpawnBlendCursor` :142) and every other cursor's target weight goes to 0. Two `DoubleSpringDamper`s per cursor:
   * the weight's, over `blendTime` (0.16 s);
   * a fast one, 0.07 s, used only for the yaw rate.
   Weights are clamped to [0, 1] and normalised; cursors whose weights fade are freed.
5. SAMPLING (:657-741): each cursor interpolates between two rows of its segment - root position, lookahead
   rotations, root velocity, yaw rate, toe positions, velocities and differences.
6. BLEND (:765-806): a weighted sum of the two-axis rotations, renormalised. Positions other than the hips are the
   skeleton's offsets.
7. CURSOR BLEND MODE (:870-985):
   * Basic: the blend is shown as it is. The segment rows hold only the LOOKAHEAD rotations and hips position
     (:692-697), so Basic plays the motion 0.07 s early, extrapolated.
   * LookaheadDragging (the config's): a running pose moves toward the blended LOOKAHEAD pose by
     `alpha = dt / max(dt, 0.07 s)`. Because the target is extrapolated by the same 0.07 s the lag eats, the
     dragged pose tracks the motion and smooths every transition - Simon's alternative to inertialisation. The root
     velocity is dragged the same way; the yaw rate is NOT, because dragging made turns imprecise (:938-950).
   * Why it tracks: dragging toward `x + T x'` is, in steady state, the identity - y' = (x + T x' - y) / T holds
     y = x. Only a jump of the target (a new cursor) is smoothed, over about T. With the ACTUAL pose T ahead as the
     target instead, y' = (x(t + T) - y) / T follows x with a slight low-pass and no derivative noise (F6).
8. ROOT MOTION (:987-1009): position += root velocity x dt, yaw += yaw rate x dt (in the anchor's frame), the
   rotation kept to yaw only, then FK and the world transform.
9. VIRTUAL TOES (:1067-1146):
   * A dragged toe target in root space moves toward the blended lookahead toe positions.
   * The virtual toe chases it, its horizontal step limited to the blended toe speed x 1.1-1.3 (smoothly, by how
     fast the toe is).
10. TOE SPEED DIFFERENCE (:1148-1227): the two feet's speed difference is pulled toward the data's `toeSpeedDiff`
    (soft dead zone 0.2 m/s), speeding a foot up toward its far lookahead target or slowing it back along its step.
11. TIMED UNLOCKING (:1229-1285): when a virtual toe lags its free target by more than 0.18 m (only one foot at a
    time), it unlocks for 0.35 s, its allowed lag shrinking along a smootherstep - a shrinking sphere.
12. HISTORY (:1289-1313): every 10 ms the anchor's position, the last 0.5 s kept (`vector::erase` at the front).
13. LEG IK (:1329-1347): `SolveLegIKInPlace` toward each virtual toe (2.5); then the toes' velocity after IK.

### 2.5 The leg IK (`leg_ik.h`)
* The toe is the target. The ankle target is the toe target minus the toe offset rotated by the foot's global
  rotation, which is kept (:183-205).
* SOFT HYPEREXTENSION CLAMP (:225-256): the reach allowed is the current extension plus half the slack left to a
  straight leg, easing in from a quarter of it. `SoftClampDistance` is linear today; its sine ease is commented out.
* THE KNEE (:88-177): the law of cosines. The bend plane is the animation's own thigh x shin, with blended fallbacks
  - hip-to-target x foot-forward, then hip-to-knee - before an arbitrary perpendicular.
* `RecomputeLegFK` (:394) re-poses the four leg joints and then their descendants, in repeated passes.
* `AlignBone` (:23) uses raylib's `QuaternionFromVector3ToVector3`, which is unsafe for opposite vectors.

### 2.6 Around the controller (`flomo.cpp`)
* INPUT (:2847-2929): WASD or the left stick (dead zone 0.15 per axis) set a camera-relative velocity, length at
  most 1, times `maxSpeed` (2 m/s). The right stick sets the aim; without it the aim is the camera's forward. Input
  is ignored in the fly camera.
* TIME (:2513-2593): dt clamped to 0.1 s, times a debug timescale. Space pauses; numpad keys give slow motion,
  frame stepping and reverse. `worldTime` accumulates the scaled dt.
* CAMERA (`camera.h`): orbit (target on a double spring), Unreal fly, a lazy turret follower; "track hips on the
  ground".
* DEBUG DRAWING (:3426-4114), each a toggle:
  * the lookahead pose and the basic blend as ghosts, every cursor's skeleton faded by its weight;
  * joint velocities and accelerations, the anchor's axes, root velocities per cursor;
  * toe velocities, before and after IK; virtual toes, the unlock sphere, the IK's corrections;
  * the player's input (wanted, virtual and aim arrows) and the past history.
  * There is NO drawing of the future trajectory - the trajectory features are only numbers in the Features
    window.
* UI (Dear ImGui): Rendering, Camera, Characters, Scrubber, Anim Settings (every weight, the future times, the
  modes, "Rebuild Database"), Player Control, Features (the query beside the database row), Blend Stack,
  Neural Networks, Saved Configs, Test Augmentations, converter and retarget drop zones, Profile.
* RENDERING: a BVHView-style capsule skeleton with analytic capsule AO and soft shadows (lookup tables), or Geno's
  skinned mesh (GPU skinning, a 1024^2 shadow map); a checker ground. GenoView's SSAO, blur, FXAA and lighting
  shaders are present but unused.
* PERSISTENCE: `flomo_config.json` (hand-rolled JSON, written at exit). `saved/<date>/` holds the config, the clip
  list, the derived data and the networks.
* THREADS: only network training runs off the main thread; database builds, PCA and FBX parsing block the UI.

### 2.7 The ball tree (`balltree.h`, uncommitted)
* `BallTree<K>` (:89): fixed-size `Node<K>` (:55) - for each of up to K children, the squared radius, the index of
  a REPRESENTATIVE point (a real data point: the one nearest the cluster's mean) and the child node (-1 at a leaf).
  The representatives' coordinates are kept contiguously, per node, in `nodeSystemRepPoints`. Every data point is
  stored exactly once, as a representative somewhere.
* BUILD (`BuildBallTree` :736): breadth-first.
  * Fewer than K points: a leaf.
  * Otherwise `PartitionIntoEqualRadiusClusters` (:426) splits the node into `max(2, min(K, n/K))` clusters by
    repeatedly cutting the WIDEST cluster in two with a k-means++-seeded 2-means (`SplitClusterBisection` :295).
    Clusters come out of near-equal radius rather than near-equal size.
  * Each cluster's representative is pulled out of it, and the rest becomes the child.
* SEARCH (`BallTreeSearchNearestNeighbor` :597): best-first over a priority queue of lower bounds.
  * At each node, every representative is a candidate.
  * A child is queued when `(max(0, d - r))^2 < best`, by the triangle inequality.
  * An optional point budget makes it approximate.
  * It prefetches the first child; the radii are `alignas(32)` for a future SIMD pass.
* TEST (`TestBallTree` :886): 800,000 points in 20 dimensions, eight of them correlated functions of the others.
  It times brute force against the tree, checks exactness, and sweeps the bisection iterations against build
  time, search time, accuracy and the budgeted search's distance ratio.
* NOT YET IN THE MOTION MATCHING: the search above is still brute force. To join it, the tree must cover only the
  legal frames (an index map), and be rebuilt when a weight changes, since the weights live in the table.
* The previous version (`balltree_old.h`) built with plain k-means and variable-size nodes.

### 2.8 Clustering, PCA, the derived cache (networks only)
* `AnimDatabaseClusterFeatures2` (`anim_database.h:475`) makes 500 equal-radius bisection clusters
  (`kmeans_clustering.h:203`) over the legal frames' features. Training samples a cluster, then a frame, so rare
  motion is not drowned. `AnimDatabaseClusterFeatures` (:335), a time-budgeted k-means, is dead.
* PCA by libtorch's SVD: segments (K = 150 of a flattened 0.3 s segment, 19 frames x (6j + 21) numbers - about
  9,000 with fingers, 4,400 without), features (34 to 20), and the dead toe PCA.
* Precomputed per-frame tables (`:727`); all of it cached raw in `database_derived.bin` (no version field).

### 2.9 The networks (`networks.h`; full inventory in the session's subagent report, summarised)
* LIVE: GlimpseFlow + GlimpseDecompressor, used by GlimpseMode.
  * GlimpseFlow (293k parameters): flow matching from noise to a 16-number "glimpse" - both toes' XZ position and
    velocity at +0.1 and +0.3 s - conditioned on the 20 feature-PCA numbers and t. The condition is re-injected
    at every layer. Inference: 8 Euler steps from noise at temperature 0.5.
  * GlimpseDecompressor (663k): glimpse + feature PCA to the 150 segment-PCA coefficients, so a whole 0.3 s
    segment. A cursor plays it exactly as it plays a copied one - the database path and the network path share
    everything downstream.
  * Training: libtorch on CUDA in a thread, Adam 1e-3, batch 256, from the precomputed tables. Weights handed to
    the app every 10 s under a mutex.
* DEAD (`networksOldExperiments.h`, 12 models): autoencoders, latent predictors (they "made mud": regression to
  the mean), latent and full-segment flows, FridayFlow (a near-transcription of Control Operators' recipe), steppers.
* AS LEARNED MOTION MATCHING SEES THEM: the decompressor is LMM's decompressor over segments, with a hand-designed
  z (the glimpse). GlimpseFlow is a GENERATIVE projector, which is how it avoids the mud. There is no stepper:
  every 0.23 s it re-projects and cross-fades.
* Bugs for a port: the flow's noise scale is not saved; "continue training" after a load restarts from scratch;
  loaded and staged models run on different devices; no seeds anywhere.

### 2.10 What the reading found (things a port must settle)
F1  PastPosition's query reads the wall clock (`GetTime()`, `motion_matching.h:293`), its history the scaled world
    time (`controlled_character.h:1296`, `flomo.cpp:2593`): in slow motion or reverse the feature reads the wrong
    sample. A plain bug.
F2  Two maximum accelerations: the feature plan assumes 4.0 m/s^2 (`motion_matching.h:203`), the virtual control
    uses the config's 5.92. The query promises a trajectory the virtual control does not follow.
F3  Toe velocity in the features is a backward difference rotated by the current yaw (`anim_database.h:1034`); the
    toe velocity the cursors carry, and the query reads, is a forward difference rotated by the midpoint yaw
    (:1755) - half a frame apart, and a different frame. HeadToSlowestToe has the same split.
F4  The magic anchor's position uses Spine1 (`:1666`), but only Spine3 and the head are checked to exist
    (:1589-1598). A skeleton without "Spine1" indexes -1. The comments say spine3.
F5  Two notions of legal: the legal frames (0.1 s / 1.0 s, used by random switching and training) and the search's
    60 frames from both ends (1 s at 60 fps, 2 s at 30). A cursor needs 0.3 s ahead of it, nothing more.
F6  The lookahead pose extrapolates one frame's difference 4.2 times: mocap jitter is amplified 4.2x in the
    lookahead target, then smoothed by the dragging.
F7  The hips' offset is relative to the RAW anchor (Spine1 on the floor, unsmoothed), while the root moves by the
    SMOOTHED anchor velocity. Each frame's offset is exact, so nothing accumulates, but the two disagree by the
    smoothing's residual inside a segment. (Gone by construction in the configurable anchor, section 7.6, except
    in its FLOMO preset.)
F8  Every search spawns a cursor, even onto the frame already playing (2.3).
(D9 settled F1-F5 and F8: the bugs fixed, the doubles unified, F8 a switch - section 9.)
F9  `ArgFind` matches by prefix; `SaveConfigToFolder` saves the file on disk, not the UI's state; Clear races the
    training thread; the scrubber's loop wrap is wrong with a minimum frame; FBX import hard-codes centimetres and
    30 fps. These are app quirks; the port has its own app.
F10 (found in MM1, Dec 20) The knee's bend turns the reach direction about the bend plane's normal as the pose has it
    (`leg_ik.h`, `CalculateIdealKneePos`), which is not perpendicular to the reach once the target leaves that plane:
    the thigh leaves the reach line at less than the law of cosines' angle, and the ankle falls short - 0.35 mm on
    Geno's aiming cut for a 3 cm move. The port turns about the normal made perpendicular to the reach.
F11 (found in MM1, Dec 20) The anchor's first raw acceleration copies the second before the second is computed
    (`anim_database.h:2028`), so it is zero, and the smoothed acceleration of the take's first 0.2 s leans toward
    zero. A plain bug (D9): the port's database (MM2) fixes it, and its golden check reproduces flomo's raw signal
    where it compares those frames.
F12 (found in MM2, Dec 20) The hips' position in the anchor's frame is turned by PLUS the anchor's yaw
    (`anim_database.h:2236`, x cos(-y) - z sin(-y)), where their rotation (:2246) and the toes (:2343) are turned by
    minus it; the controller places joint 0 by plus the yaw (`controlled_character.h:1004`), so the hips' offset from
    the anchor comes out turned by twice the heading - a few centimetres wrong whenever the anchor faces away from +z.
    The walk's dump shows it: flomo's value is the port's turned by twice the yaw, to 1e-4. A plain bug (D9): fixed.
F13 (found in MM4, Dec 21) The controller moves the root by the velocity of the frame a cursor ARRIVES at: it advances
    each cursor (`controlled_character.h:564`) before sampling the root velocity (:700) and integrating it (:988). The
    rows' velocity is the forward difference to the next frame, so even exact playback runs the anchor a frame ahead
    of the pose. The port samples the root's motion where the cursor stood before it moved on - the frame it leaves -
    and exact playback then lands on the take's own anchor, to the bit on the walk. A plain bug (D9): fixed.
F14 (found in MM4, Dec 21) Lookahead dragging moves `dt / max(dt, T)` of the way toward a target T ahead of the frame
    shown (:901-903): in steady motion the dragged pose settles one frame ahead of the motion, dt x its speed. At
    `dt / (T + dt)` it holds steady motion exactly - the plan's own test of 7.7 ("holds the pose exactly"), with
    flomo's share as its mutation. Fixed (D9).
F15 (found in MM4, Dec 21) Two lengths for a bone: the database poses a take with the file's per-frame positions
    (`TransformDataSampleFrame` reads every joint's position channels), the controller with the skeleton's offsets
    (:790, :931). LAFAN1's knees change length by up to 2.7 mm from frame to frame (the right forearm 0.6 mm), so the
    query's toes and head can differ from their database row by that much. Fixed (D19): `takeWithRoles` puts every
    joint but the root at its offset, so that the database is measured on the very bones the controller plays, and
    playback of the walk as captured is exact. flomo's own reading stays beside it (`takeAsCaptured`), for the tests
    against its numbers. A limit: a BVH that gives its joints positions over OFFSETs of zero would collapse to a
    point; none at hand is so written.
F16 (found in MM6, Dec 21; CLOSED by D20) LiXin's captures (`data/timi/*.fbx`) are refused, "no spine", and stay
    refused: nothing is to be done for them. What it shows is a limit of D2's "any humanoid": a skeleton with Unreal's
    names, or one whose hips hang from a node on the floor, is not read.
F17 (found in MM6, Dec 21) The up axis guessed from the bones' offsets (D14) is wrong on LAFAN1's own skeleton: every
    bone lies along x and the rotations stand it up, so its walk read as z up and lay on its side. Fixed: up is the
    way from the toes to the head, summed over 32 frames spread through the take (`stanceOfCapture`).
F18 (found in MM6, Dec 21) flomo takes a body's forward as its hips' +z, and its head's (`FacingSource`, `AimSource`).
    That is Geno's forward, not every skeleton's: on LAFAN1's own, the character played back 37 degrees off its feet.
    Fixed: the forward in the hips' frame is read from the thighs and the spine (`readForwards`) - exactly +z on Geno,
    +y on LAFAN1's own, 15 degrees off its feet now. It is read take by take, and the controller's query uses the
    first take's: takes of one skeleton have agreed so far.
F19 (found in MM6, Dec 21) A LAFAN1 take opens on a T-pose held for 2 to 3 s, and no feature sees the arms: with whole
    takes in the database, a character that stopped stood in a T for 19 to 23 % of the time. Fixed: a binding pose
    held at either end of a take - standing, the hands further apart than 0.6 of the height - is not searched, nor is
    the half second beside it (`framesOfMotion`). The tree's own `walk1_subject2` and `run1_subject2` open on the end
    of one, for 1.1 and 1.4 s.
F20 (found in MM6, Dec 21) The auto unit measured a figure by its highest joint at the first frame (flomo's rule, D14),
    so takes of one skeleton read in different units by the pose each begins in: Geno's at 81 to 92 units a metre. A
    character going from one take to another had its hips 12 % higher over the same legs. Fixed: the unit is read from
    the bones (`figureHeightOf`) - a thigh, a shin and the back from the hips up to the head are 0.831 of a person's
    height (Drillis and Contini). Units a metre found, against the true ones:
        Geno (LAFAN1 resolved)    98.5   for 100     flomo's rule: 80.8 to 92.2, take by take
        LAFAN1's own skeleton    104.2   for 100                   86.5 to 89.4
        Mixamo's (FBX)            97.0   for 100     its file says 100, which wins
        CMU's jump (inches)       37.5   for 39.37                 31.9
F21 (found in MM6, Dec 21, by eye: the anchor's arrow pointed 40 degrees off the way the character walked) Simon's
    settings turn the anchor halfway from the hips toward the right hand, and take the aim from that hand too: made for
    his aiming takes. A walker's hand hangs at its side, so there it turned the anchor 29 to 42 degrees to the right -
    and jumped, by 160 degrees in one frame at the worst, whenever the hand passed under the head: at each of the
    starters' 8 turns of over 20 degrees in a frame the hand is within 6 cm of being straight under it. The hips hang
    from the anchor, so they shook. Fixed: the anchor faces the way the aim is read (`AnchorSettings.steady`), smoothed
    over 0.25 s as 7.6's first guess was; flomo has both rules, `Hips` and `HeadToRightHand`. Measured over the starter
    set, whose aim is the hips', six seeds (the hips: their yaw's acceleration, rms, rad/s2; the takes played on: 8):
        anchor                                  score    hips, course by course    from the hips' facing
        flomo's                                 0.527    32 to 152                 35 to 38 degrees
        Holden's                                0.521     5 to 9                    1 to 2
        7.6's first guess                       0.507    13 to 26                  35 to 38
        flomo's, facing with the hips           0.505     6 to 12                   0
        THE STEADY ONE: 0.25 s, with the hips   0.496     6 to 9                    0
    With an aiming take beside a walk and a run, whole, and the aim the hand's, two seeds, the order turns round: 0.976
    for the steady one, which is the first guess there, 0.990 for flomo's, 1.40 to 1.47 for those facing with the hips.
F22 (found in MM6, Dec 21) What a landing costs the page's frame. A 4-minute take read and prepared in its job still
    held the page for 147 ms when it landed (81.7 MB of text, 14,269 frames, the laptop's Chrome), and a second one
    dropped with it for 315. Three causes, two of them fixed:
    * The search's tree: 39 of the 44 ms that adding the take costs natively. Built in a job of its own now, as 7.2
      asked, every row read by the searches until it comes: 98 ms, and 96 for the second take.
    * Everything in one frame: the file copied into the page and then to its job; the job's result copied, read back
      and added. A step a frame now (`landNextDrop`): 41 to 65 ms for one take, and about 30 when it is dropped. Two
      takes were only measured so while the machine was short of memory: to measure again.
    * NOT FIXED: the browser's `memory.grow`, 21 of the 47 ms left in a profile of the landing. Zig's wasm allocator
      asks for every large array by itself, and in Chrome a call costs about 1 ms for 1 MiB and about 4 ms for 16 or
      for 64. An allocator of zimr's own that grows 16 MiB at a time would serve every page: an engine choice, Simon's.
    The page's memory: 190 MiB with one such take, 500 with two, most of it the files' own bytes, kept so that a change
    of the unit or of the up axis can read them again. A take already read could be scaled and turned instead and its
    file let go, as 7.2 has it: wanted for the phone.
    The page's memory watch (`memwatch.zig`) took each such load for a leak, and said so in red over the page: 128 MiB
    climbed and not yet settled was one. One frame's growth now counts for 8 MiB at most, so a load is a step, and a
    leak of any size still warns.
F23 (found in MM6, Dec 21) Several files dropped together all took the last one's name, and came in the order their
    reads happened to end: `bridge.zig` kept the name in one variable while several reads were in flight. Every page
    that takes drops had it. Fixed: a file has its record and its place from the moment it is given, and one the browser
    cannot read gives its place up with a warning, where it was silent. The bridge has no tests: seen in Chrome with
    four made files, the first the slowest to read, one unreadable, one no capture.
F24 (found in MM5, Dec 22) Dragging turned on again after a while of the Basic mode went on from the pose it was left
    at (`lookaheadDragInitialized` is set once and never cleared by the mode, `controlled_character.h:875`), so the
    character jumped to an old pose for a tenth of a second. The port had it as well. Fixed: a drag begins again at the
    pose shown.

## 3. What zimr already has (and what it lacks)

| flomo | zimr today | for the port |
|---|---|---|
| BVH parse/save (`bvh_parser.h`) | `codecs.bvh` (codecs.zig:16584): lossless parse and encode, any channel layout and order | reuse |
| FBX via ufbx (`fbx_loader.h`) | `codecs.fbx` (:14040) + `bvh.fromFbx` (:17482); `draw3d.loadFbxModel` (draw3d.zig:8717). Units and up axis are not read from the file | reuse; the data arrives as BVH anyway |
| Euler-per-frame clips (`BVHData`, its TODO to drop Euler) | `character_flow.readTake` (:636): BVH to local quaternions in metres, fingers dropped by name (`JointRule` :93), signs made continuous | reuse - flomo's TODO, done |
| skeleton, FK (`transform_data.h`) | `character_flow.Skeleton` (:109), `Take` (:142), `forwardKinematics` (:279), `inverseKinematics` (:302). The survey found 4-5 other copies (draw3d's `BvhSkeletalClip`, `robot_geno`, `robot_dance`) | reuse character_flow's; consolidation is a separate step (D4) |
| timescale copies (`CreateTimescaleBVH`) | `character_flow.resampleTake` (:1680) | reuse |
| (no mirroring in flomo) | `character_flow.mirrorTake` (:789) | reuse, as an improvement (8, MM9) |
| magic anchor | the SIMULATION BONE, `character_flow.prepareTake` (:1010): Spine2 on the floor, Savitzky-Golay over 31 frames, hips' forward smoothed over 61 | a different root (D6) |
| Gaussian smoothing (inline) | `character_flow.savitzkyGolay` (:462), `medianFilterNearest` (:511) | add a Gaussian beside them |
| Rot6d (`math_utils.h:466`) | `zm.twoAxis` / `zm.fromTwoAxis` (zimrmath.zig:8059/8096): the same two columns; Gram-Schmidt that never fails | reuse |
| `DoubleSpringDamper` | `zm.DoubleSpring(T)` (:12244): the same constants (half-life = blend / 4), exact exp instead of FastNegExp | reuse |
| yaw helpers (SignedAngleY, WrapAngleToPi, LerpAngle, RotateXZByAngle, QuaternionYComponent) | none generic: `character_flow.yawBetween` (:844), Z-up copies in robot code | add to zm (Y-up named in the function) |
| leg IK (`leg_ik.h`) | `character_flow`'s private `reachHeel` (:2215, Holden's two-joint IK with a soft reach), `robot.solveTwoBoneLimb` (robot.zig:27994) | port flomo's (D8) |
| foot locking (virtual toes) | `character_flow.lockFeet` (:2282): toe locks by contact, cubic inertialisation, IK | a different method (D8) |
| feature table, normalisation per kind | `character_flow.PoseStatistics` (:1430): Holden's per-kind scale - the same pooling flomo uses | the motion-matching table is its own |
| brute-force search | five private scans. `tools/flow_judge.zig:842` `nearestPoint` is the only SIMD one (`@Vector(8, f32)`, early exit) | its pattern for the brute force |
| ball tree, k-NN, k-means | NONE (`robot.zig:31031`'s `BallTree` is a robot made of ball joints) | new (D5) |
| PCA / SVD (libtorch) | `zn.eigh` (zimrnum.zig:10430), `zn.svd` (:9491); `character_flow_kit.PrincipalAxes` (:769) | reuse when the networks come |
| MLPs, flow matching, Adam (libtorch) | zimrnum's `Graph`, `Mlp`, `Optimizer`; the GPU kit: `KitMlp`, `KitSkipNetwork`, `KitFlow`, `NetworkFile` | the networks' later home (D11) |
| training thread | `jobs.zig`: Web Workers or native threads, `submit`/`poll`; `.lent_to_one_job` for state-carrying chains | database build and tree build off the frame |
| camera (`camera.h`) | `z.OrbitCamera` (wgpu_app.zig:2529); follow cameras are example-local (flow_player, geno_lab) | example-local follow |
| gamepad + keys | `z.getGamepadAxisMovement` (runtime.zig:2530; no dead zone), `z.isKeyDown`; scripted input for headless runs (native_input.zig:992) | example-local mapping, scripted course |
| drag-and-drop, file picker | `z.userfile` (wgpu_app.zig:2056): browser and Windows | reuse: the page's whole input of data |
| a dropped file to motion: FBX sniffed by its magic, its frame rate read, both formats ending in one `bvh.Data` | `mocap_viewer.addClip` (mocap_viewer.zig:171), example-local | lift into codecs: two pages, one reader |
| units and up axis of a drop | the viewer's m/cm/inch/feet/auto selector (auto = a 1.8 m figure). The up-axis and unit GUESS was never built (`mocap_plan.md` Phase 6: "the heuristic is provably wrong on 2FeetJump", an inch file). FBX's `UnitScaleFactor` and `UpAxis` are never read | guess + selector, FBX settings read |
| finding a skeleton's hips, spine, head, hands, legs and toes | `codecs.bvh.mapJointsByName` (:17111, strips prefixes like `mixamorig:`), robot match tables - pairings of two skeletons, not roles | a roles finder: flomo's candidate lists, generalised |
| a capsule figure | `geno_dance`'s `drawSkeletonCapsules` (:3536), `mocap_viewer`'s line skeleton, `z.drawCapsule` | lift into draw3d (a third user) |
| config JSON | `z.saveValue`/`loadValue`, `serialize` | reuse |
| profiler | `z.profiler` zones, `profiler_ui` | reuse |
| Geno skinned + GenoView look | CPU skinning in draw3d; shadow map, G-buffer, SSAO, bilateral blur inside `examples/geno_dance`; `flow_player` skins Geno from a finger-less skeleton ("carrier" joints) | copy what the page needs, for Geno skeletons (D2) |
| capsule AO and shadows | none (`mocap_plan.md` section 7a, future) | not ported |
| packed motion for pages | `tools/flow_pack.zig` (16-bit per channel, "ZFLOWRL1"), `robot_clip_bake.zig` (bake offline, read back and compare) | only for an embedded starter set (D3) |
| an MM-like chooser | `robot_track` recovery "ways" (`bestWayFrame` :9353), `character_flow_kit.TakeProjection.nearestTake` (:1128) | possible users of the new search |
| motion-matching data | `assets/lafan1`: four Geno clips (20 s each) and three subject-5 takes on LAFAN's own skeleton "kept for the motion-matching work later" (`tools/lafan_db.zig`) | test fixtures |

Never built, though planned before:
  * the rl_track plans' T27 and M1 (a feature database, a GPU search, inertialised transitions);
  * robotgpu v7's B710 to B714 ("motion matching makes the references");
  * the flow-matching plan's navigation control (F7) and its ZFMDB001 database.
This plan is the first to build motion matching.

## 4. Brainstorm - every option, by question

A. WHAT FIRST - DECIDED (D1): motion matching with flomo's feet, no learning. The port faithful, plain bugs fixed
   (A1); a redesign while porting (A2) and the textbook method (A4) are not taken. Simon confirmed A1 in the final
   listing (Dec 19, "Yes agree on all").
B. WHAT A DROP MAY BE - DECIDED (D2): B1.
  B1 Any humanoid skeleton whose roles the finder resolves (section 7.5): LAFAN1-resolved on Geno, Mixamo, Xsens,
     100style, CMU-like.
  B2 Geno's skeleton only (LAFAN1-resolved, and the other Geno-retargeted sets: motorica, 100style); anything else
     refused.
  B3 Any humanoid, retargeted onto Geno at the drop.
C. BEFORE THE FIRST DROP - DECIDED (D3): C2.
  C1 An empty stage with a drop hint and a Load button (`z.userfile`'s picker; on the phone, the file chooser).
  C2 A small embedded LAFAN1-resolved starter set, steerable on arrival; a drop replaces it.
     * A few minutes of walk, run and aim, fingers dropped.
     * Packed as `flow_pack` packs: 16 bits a channel, about 290 bytes a frame - about 1.6 MB for three minutes at
       30 fps.
     * Read by the same `prepareTake` as a drop.
  C3 The starter set, which drops of Geno's skeleton ADD to; another skeleton replaces it.
D. WHERE A DROP IS READ AND PREPARED
  D1 On the main thread, a slice a frame under an adaptive budget (cartpole's pattern).
  D2 In `jobs.zig`: one take per job, up to four at once (workers on the web, threads natively). Each job turns
     bytes into a prepared take - flat arrays - and the main thread merges, normalises and searches.
  D3 One job for the whole set.
E. THE SEARCH
  E1 Brute force over the legal rows (flomo today).
  E2 The same with `@Vector` and an early exit (flow_judge's pattern), rows padded to a multiple of 8.
  E3 Holden's AABBs over runs of consecutive frames (16 and 64).
  E4 Simon's ball tree (K = 64, representatives, equal-radius bisection, best-first, exact or budgeted); its K is 8
     in the database since D18 (Dec 21), measured.
  E5 A k-d tree.
  E6 A GPU brute force (a kompute kernel), worth it only for crowds.
F. THE ROOT - DECIDED (D6): F4.
  F1 flomo's magic anchor.
  F2 character_flow's simulation bone.
  F3 Both behind a switch.
  F4 One configurable anchor of which F1 and F2 are presets, consistent by construction (section 7.6).
G. THE BLEND - DECIDED (D7): G1, made configurable (section 7.7); G2 later, as a third mode.
  G1 Cursors + double springs + lookahead dragging.
  G2 Inertialisation.
  G3 Both behind a switch.
H. THE FEET - DECIDED (D1, "the clever foot ik velocity representation"): the toes' positions and velocities
   carried in every segment row, the virtual toes speed-clamped by the blended toe velocity, the speed difference
   held, timed unlocking, flomo's leg IK.
I. LEARNING - DECIDED (D1): none - no networks, no PCA, no clustering for training. (The ball tree's bisection is
   part of a search structure, not learning.)
J. THE PHYSICS - DECIDED (D12): J1, as MM10.
  J1 The motion-matching pose as the Geno tracker's reference (robotgpu's Goal II), as a last stage.
  J2 A separate plan.
K. HOW THE CHARACTER IS DRAWN - DECIDED (D2): K1, then K2, then K3.
  K1 Capsules on the skeleton's own bones (flomo's and BVHView's look; any skeleton).
  K2 Geno's skinned mesh when the skeleton is Geno's: names match; flow_player's carriers stand in for the dropped
     fingers.
  K3 The dropped FBX's own skinned mesh when it carries one (`loadFbxModel`, CPU skinning driven by the live pose).
  K4 Always Geno (needs B3).
L. SIZE AND UP AXIS OF A DROP - DECIDED (D14): L1 and L3, and the stick's full speed read from the data.
  L1 Guess, then show the viewer's selector, auto by default: a figure 1.8 m tall. The guess: an up axis from the
     bone offsets, the root's own offset excluded (`mocap_plan.md` section 2).
  L2 The selector alone.
  L3 For FBX, the file's `GlobalSettings` (`UnitScaleFactor`, `UpAxis`) read first.
M. WHICH JOINTS ARE NEEDED - section 7.5's roles, found by name; a missing role is named in the refusal.
N. A SECOND SKELETON DROPPED - DECIDED (D15): N2.
  N1 Refused, the reason listed, a Clear button to start over.
  N2 It replaces the database.
  N3 It becomes a second character.

## 5. Preferred choices, and why

* B1 with K1 first, then K2, then K3 - DECIDED (D2). "Drop BVH or FBX" means files nobody prepared, and capsules
  work for every skeleton. Geno's mesh comes next for the data zimr already uses, and the FBX's own skin last, since
  driving a skin from a live pose is the newest code. B3 is rejected: retargeting is an arc of its own (the retarget
  notes), and its errors would land in the database.
* C2, the starter set that a drop replaces - DECIDED (D3; v0 and v1 had preferred C1). The reasons, found while
  thinking about D2:
  * Simon follows and tests from his phone, where a BVH or FBX is rarely at hand.
  * The starter set is also the page's fixed course: the `check.script` run, M-G2's table and M-G3's phone
    measurement all need data that does not depend on what was last dropped.
  The cost is about 1.6 MB of page and a small packer (flow_pack's pattern, read back and compared). C3 mixes data
  a person did not choose with theirs, for little gain.
* D2, one job per take. A 4-minute LAFAN1 take is about 80 MB of text, and reading it on the main thread would
  freeze the page for seconds. Takes are independent until normalisation, so jobs run them in parallel, and the
  first finished take makes the character.
* E2 then E4. The SIMD brute force is the oracle and the fallback; the ball tree, Simon's design, is the
  accelerator, required equal to the oracle (M-G4). E3 is worth an afternoon as a measured comparison.
* F4, the configurable anchor - DECIDED (D6). Its FLOMO preset keeps the port checkable against flomo, its HOLDEN
  preset is zimr's simulation bone, and its default is chosen by measurement.
* G1, flomo's two blend modes made configurable - DECIDED (D7). Inertialisation comes later as a third mode,
  measured on the course; zimr already holds its pieces.
* L1 and L3 together, with the stick's full speed read from the data - DECIDED (D14). The guess fails on some files
  (the inch fixture); the selector makes that recoverable, and FBX can simply say. A fixed 2 m/s is too slow for a
  sprint set and too fast for a stroll, whatever the units.
* N2, a later drop of another skeleton replaces what was loaded - DECIDED (D15; v1 to v6 preferred N1, refusal).
  D3 made a drop replace the starter set, and the same rule for every drop is the one a person can predict. Within
  ONE drop, the first file's skeleton wins, and the others of that drop are refused with the reason. N3 is a later
  idea.
* J1, the physics reference as this plan's last stage, MM10 - DECIDED (D12; v1 to v12 preferred J2, a separate
  plan). It comes after the measured page and is written in detail then, against the robot stack of that day.

## 6. Where each generic piece goes

The rule: a piece goes where the code that will use it can import it without dragging in what it does not need:
  * zm for math a shader could use;
  * zimrnum for numerics;
  * codecs for reading files;
  * draw3d for drawing;
  * character_flow, for now, for skeletal motion data.
Every new home is an ADDITION first (a new file, or declarations appended), so the other session's work is
undisturbed.

| piece | home | why |
|---|---|---|
| the motion matching itself: the per-take preparation, the database, the one feature function, normalisation, search, controller, virtual toes, leg IK | NEW `src/motion_matching.zig` - one file, its own fast test root (`test-motion_matching`), std + zm + zn + codecs + character_flow | headless and testable; the page and later the physics can import it. One file, because Simon keeps the important logic in plain sight, and zimr's systems are single files (character_flow, 5k lines) |
| the page | NEW `examples/motion_matching/` (its `kernels.zig` holds the per-take job) | rendering, UI, input and camera are example-local in zimr |
| a dropped file to motion: BVH or FBX by its bytes, FBX's frame rate, finger joints dropped | codecs (lifted from `mocap_viewer.addClip`), with `character_flow.readTake`'s rule | the viewer and this page read drops the same way |
| a take read from `bvh.Data` (FBX arrives as one) with a unit scale and an up-axis turn, keeping a foot's end site when there is no toe joint | an addition beside `character_flow.readTake` (:636), which reads text only, assumes centimetres and drops end sites | readTake becomes a wrapper over it; its tests keep holding |
| unit and up-axis guess; FBX's `GlobalSettings` read | codecs (`bvh` and `fbx`) | `mocap_plan.md`'s Phase 6, never built, now needed |
| humanoid roles by name: hips, spine, head, hands, the legs down to the toes | codecs.bvh, beside `mapJointsByName` | skeleton knowledge used at import; the retarget helpers live there already |
| ball tree, brute-force k-NN with early exit, equal-radius bisection | zimrnum, a new layer appended beside L18's nearest-neighbour measures (`zn.BallTree`) - DECIDED (D5) | zimrnum is where its other users already look: character_flow_kit's `nearestTake`, `coverageDensity` (O(n^2) today), flow_judge's scan, robot_track's ways |
| heading about +y: the yaw of a quaternion, the quaternion of a yaw, wrapping, lerp and signed angle on the floor | zm | "every gap in zimrmath is a workaround somewhere else"; robot code has Z-up copies, character_flow a private Y-up one |
| a Gaussian smoother of a per-take signal | beside `savitzkyGolay` in character_flow.zig, or private to motion_matching | filters together |
| flomo's leg IK | in motion_matching for the port; beside `lockFeet` and `reachHeel` once the skeleton code is consolidated | it is tuned together with the virtual toes |
| capsules on a skeleton's bones | draw3d, lifted from geno_dance's `drawSkeletonCapsules` | geno_dance, this page and mocap_viewer make three users |
| Skeleton, Take, FK, mirror, resample | stay in character_flow.zig - DECIDED (D4); a later step lifts them, with the 4-5 duplicates, into one skeletal-motion module | the survey's main consolidation; it touches files other work uses |
| follow camera, stick-to-velocity mapping, dead zone | the page | zimr's convention; promoted when a third example needs them |
| Geno's mesh and the GenoView look | copied from flow_player and geno_dance as the page needs them; an engine renderer for skinned characters is a separate engine plan | `mocap_plan.md`'s end-state API was never built |
| a 2-D ball-tree lab (BallTreeTestbed's successor) | `examples/ball_tree_lab`, built with the tree in MM1 - DECIDED (D16) | the generic tree shown and checked by eye |

## 7. The design in zimr

### 7.1 The one feature function (fixes F3 by construction)
Everything a feature row is made of is gathered first, in the anchor's frame, into one struct, and ONE function
turns it into the row - for the database and for the query alike:

    FeatureInputs = { toe positions[2], toe velocities[2], head position, past anchor position,
                      future velocities[pts], future accelerations[pts], future aim directions[pts],
                      future aim rates[pts] }
    writeFeatureRow(config, inputs, out_row)       clamps, dead zones, the slowest-toe weighting - all here once

* The database fills `FeatureInputs` from the data; the controller fills it from its pose, cursors, history and
  plans. Only the gathering differs.
* The gathering of the CURRENT state is tested against the database (M-G1: play a frame exactly, gather, compare).
* Toe velocity is defined once, as a central difference (D9), in both places.

### 7.2 A take prepared, then the database
`prepareTake(bytes, settings) -> PreparedTake` is a pure function: bytes in, flat arrays out, no state - a job can
run it.
* Input: the bytes, plus the settings - units, up axis, the roles, the lookahead and future times.
* Per frame, its output keeps:
  * the segment row: flomo's `PoseFeatures`, `6j + 21` numbers - 231 for Geno without fingers;
  * the `FeatureInputs` (about 40 numbers);
  * the take's legal mask: one rule, from seconds - a full segment ahead, and the farthest future time inside the
    take.
On the main thread the database concatenates prepared takes and:
  * writes the raw features;
  * normalises them per kind;
  * builds the search table of the legal rows, with an index map, padded for SIMD;
  * builds the tree in a job.
A change of weight or of future times rebuilds the features in milliseconds, without touching poses.
Sizes, at about 1.3 KB a frame:
  * a 4-minute take at 60 fps is about 20 MB;
  * all LAFAN1 locomotion (96 minutes) about 450 MB, which is within wasm32's reach but not a phone's.
The dropped file's bytes are freed as soon as its take is prepared. (NOT YET: the page keeps them, F22.)

### 7.3 The controller
`Controller.step(database, input, dt)` does flomo's 13 steps in order (2.4), in one long, visible function as flomo
does. Its state is one struct:
  * the cursors, at most 10, each a `DoubleSpring(f32)` pair and a segment slice into the database (no copy);
  * the dragged pose, the root, the virtual control;
  * the plans, the toes, the unlock timers;
  * a ring buffer for the history.
Angles are radians where they are differentiated (yaw rates); an angle shown to a person is in turns (claude.md).
The pose comes out as locals and globals for the renderer, with a debug record - query, best frame, cost, cursors -
for the panels.

### 7.4 The page
* DROPPING:
  * Drop zones on the whole canvas, plus a Load button (the phone's file chooser).
  * A list of takes, each with its state: reading, preparing, ready, or refused - with the reason, such as "no left
    toe".
  * The roles found; the units and up-axis selector (auto by default); Clear.
  * A drop of the loaded skeleton adds its takes; a drop of another replaces the database; within one drop, the
    first file's skeleton wins (D15).
* THE CHARACTER: it appears with the first ready take, on a shadowed ground, drawn as capsules - later Geno's mesh,
  or the FBX's own. A follow camera.
* STEERING: keys, a gamepad, and on the phone two virtual sticks. The stick's full deflection is the data's fast end
  - a high percentile of the anchor's smoothed speed over the legal frames (D14) - shown, and adjustable, in the
  panel.
* PANELS:
  * the feature weights and future times, rebuilding live;
  * the anchor's preset and settings (7.6), re-preparing the takes;
  * the blend and feet settings;
  * the debug toggles: flomo's, plus the future trajectory - wanted and matched - which flomo never drew;
  * a search cost plot, and the blend stack.
* NATIVELY: the same page, plus files named on the command line.

### 7.5 The roles a skeleton must have
* Hips; a spine joint for the anchor (flomo: Spine1, falling back to the next spine joint); the head.
* Each leg's thigh, shin, foot and toe. Without a toe joint, the foot's end site serves; it is a real joint in
  `codecs.bvh`, which `readTake` drops today - the take reader keeps it in that case.
* The hands, for the head-to-right-hand aim and anchor modes. Without them, the hips' or head's forward is used.
* Found by flomo's candidate lists (`anim_database.h:1470-1496`), extended for Mixamo (`mixamorig:` stripped) and
  Xsens names. Each leg chain's parenting is checked. A missing role refuses the take and names the role.

### 7.6 The anchor, configurable (D6)
The anchor is the root on the floor: root motion moves it, the hips hang from it, and the features are measured
in its frame. flomo's magic anchor and Holden's simulation bone are two settings of one thing:

    AnchorSettings = {
      position_joints           roles and weights, averaged, dropped to the floor    flomo: Spine1    Holden: Spine2
      position_smoothing        seconds, a zero-phase Gaussian; 0 = raw               flomo: 0         Holden: ~0.5
      facing_from               hips | chest | head | head-to-right-hand              flomo: hips      Holden: hips
      facing_toward, share      a second source, and how far toward it               flomo: head-to-right-hand, 0.5
      facing_smoothing          seconds; the facing DIRECTION smoothed, then          flomo: 0         Holden: ~1.0
                                normalised (no angle unwrapping)
      root_velocity_smoothing   seconds, on top of the anchor's own derivative        flomo: 0.2       consistent: 0
    }

THE IMPROVEMENT - ONE TRAJECTORY:
* The anchor's position and yaw are computed once per frame, smoothed as set.
* The hips' offset is taken against that same trajectory.
* The root motion a cursor plays is that trajectory's own derivative (the yaw unwrapped) - a FORWARD difference, as
  flomo's: the controller integrates forward (position plus velocity times dt), and only the forward difference lands
  it on the next frame exactly (decided in MM2, Dec 20; the plan said central differences).
Played back exactly, the root lands where the take's hips were, so F7's disagreement is gone by construction.
Smoothing moves the gait's sway out of the root's velocity and into the hips' local offset, where the pose carries
it. The FLOMO preset keeps flomo's 0.2 s velocity smoothing on top, so it reproduces flomo for the cross-check
(D10).

PRESETS:
* FLOMO.
* HOLDEN - the simulation bone.
* STEADY, the page's since Dec 21 (F21): Spine1; 0.25 s; the hips, and halfway toward head-to-right-hand only where the
  aim is the hand's; 0.25 s; 0. `TakePreparation` alone still defaults to FLOMO, which the tests against flomo's
  numbers read.
* THE DEFAULT, chosen on the measured course (MM8: root-velocity error, foot slip, pops, how a stick turn is
  followed): STEADY has won its first reading, on the starter set.

FALLBACKS FOR DROPS:
* No hands: the facing's second source falls back to the hips, and the panel says so.
* A missing position joint: the next spine role.
* A smoothed facing direction near zero (a fast spin inside the window): the raw direction for that frame.

THE PAGE: an Anchor section holding the preset combo and the six settings. A change re-prepares the takes in jobs,
in seconds. The anchor is drawn - its axes, and its trajectory over the playing segment - as flomo's debug view
drew it.

TESTS:
* With `root_velocity_smoothing` 0, exact playback lands the root on the take's hips within 1e-4 m over the whole
  take. Mutation: the offsets taken against the raw anchor fail it.
* A synthetic take (`bvh_synth`: constant velocity and yaw rate) gives the analytic anchor under every preset.
* Smoothing 0 equals the raw sources bitwise.
* A spin in place survives the 1 s facing smoothing.

LATER (D4's consolidation): character_flow's `prepareTake` can become the HOLDEN preset of this one function.

### 7.7 The blend, configurable (D7)
flomo's two modes, Basic and LookaheadDragging (2.4, step 7), ported with their hard-coded choices made settings:

    BlendSettings = {
      mode                   basic | lookahead_dragging        (later: inertialised)       flomo: lookahead_dragging
      blend_seconds          the cursors' weight springs                                  flomo: 0.16
      yaw_spring_seconds     the fast spring the yaw rate is blended with                 flomo: 0.07
      lookahead_seconds      how far ahead the segment rows' pose is                      flomo: 0.07
      lookahead_target       one_frame_extrapolated | smoothed_derivative | actual_future flomo: one_frame
      drag_root_velocity     drag the root velocity like the pose                         flomo: yes
      drag_yaw_rate          drag the yaw rate like the pose                              flomo: no
      cursor_count           at most                                                      flomo: 10
    }

* `lookahead_target` is F6's answer, chosen when a take is prepared:
  * one_frame_extrapolated: `curr + n (next - curr)`, flomo's;
  * smoothed_derivative: `curr + T v`, with v a central difference over a few frames, so less jitter;
  * actual_future: the pose T later in the take, so no derivative at all, and a slight low-pass (2.4, step 7).
* A change of `lookahead_seconds` or `lookahead_target` re-prepares the takes. The others apply at once.
* TESTS:
  * With constant-velocity motion, dragging toward an exact extrapolation holds the pose exactly (steady-state
    identity). Mutation: alpha off by a frame.
  * A target jump settles within about T.
  * The jitter each target adds is measured on a real take, as frame-to-frame angular acceleration against the
    take's own.
* INERTIALISATION, LATER (MM9+): a third mode with one cursor at a time. The pose offset at a transition decays
  by a critically damped spring - zm's `restSpringShare`, and character_flow's cubic inertialiser as the model.
  It is read on the course beside dragging.

## 8. The order of the work

Each stage ends green: its tests, a mutation seen red, lint, and its code reread. The work happens in
`C:\dev\zimr_bob` on branch `zimr_bob` (D13), beside Bob's own session.
* Stages that touch shared files (build.zig, zimr.zig, zimrnum.zig, zimrmath.zig, codecs.zig, draw3d.zig,
  character_flow.zig) are announced to Bob first, as additions.
* They reach the other branches by Bob's sync plan.
* THE ORDER (D17, Dec 20): MM0, MM1, MM2, MM2v, MM3, MM4, MM6, MM5, MM7 and on - the stages keep their names, so
  every reference to them stands. MM2v puts the prepared takes on screen as soon as they exist; MM6 gives a steerable
  character before the feet, which then arrive in a page already running.

  MM0  FIXTURES (D10). Mostly in the tree already:
       * `assets/lafan1/walk1_subject2.bvh` (Geno, 20 s);
       * `assets/Drop_Kick.fbx` (Mixamo; its first take is empty);
       * `assets/0005_2FeetJump001.bvh` (inches, 120 fps, XYZ order);
       * a synthetic Z-up file and a toe-less skeleton (`bvh_synth`);
       * a short aiming cut (`bvh-trim`);
       * flomo's golden numbers for the Geno cut (D10): the `-dumpmm` mode added to flomo.cpp, flomo rebuilt, the
         dump written beside zimr's fixtures.
  MM1  GENERIC PIECES, each with its tests:
       * zm's heading helpers; the Gaussian smoother;
       * the dropped-file reader, with the unit and up-axis guess, FBX's settings and the roles finder - each MM0
         fixture read, sized and resolved, or refused for its stated reason (M-G5);
       * the leg IK - reaches every reachable target, keeps the foot's rotation, never extends past the clamp;
         mutation: the clamp off;
       * the ball tree and the SIMD brute force (D5) - exact against a plain scan on random correlated data,
         duplicates, n < K, dimension 1 and all-equal points; the budgeted search's ratio; a timing table under
         `-Dtest-report`;
       * the capsule figure in draw3d - moved to MM2v, its first user (Dec 20);
       * the 2-D ball-tree lab (D16), `examples/ball_tree_lab` - the tree's visual check, on the web and natively.
  MM2  THE DATABASE: `prepareTake`, the configurable anchor (7.6), the merge, the one feature function,
       normalisation, the legal mask. Tests:
       * the anchor transform times the hips' local equals the hips' world;
       * the anchor's own tests (7.6): exact playback onto the hips, the analytic synthetic take, the presets;
       * lookahead with n = 0 is the pose;
       * each kind's pooled standard deviation is 1 before weights;
       * every number is finite; the dimensions follow the config;
       * a weight change rebuilds the features bitwise as a fresh build does;
       * a take prepared in a job equals one prepared inline - moved to MM2v (Dec 20).
  MM2v THE TAKE VIEWER (D17), web and Windows from one source: dropped files (or files named on the command line)
       read, their roles found and prepared exactly as the page will (MM2), each take played as capsules on a
       ground with a follow camera - a timeline, the anchor and its future trajectory drawn, the unit, up axis and
       roles shown with the selector, the capsule figure beside `z.drawCapsule` (from MM1). Its check is by eye: the
       right size, standing up, the anchor under the body.
       It grows into the page (MM6): no second program.
       Its test: a take prepared in a job (its serialisation) equals one prepared inline, bit for bit.
  MM3  THE SEARCH: brute force over the legal table, then the tree. Test: the tree equals the brute force for every
       database row with noise added (M-G4). Timings on the fixture and on the largest native set.
  MM4  THE CONTROLLER, HEADLESS: steps 1-8 and 12, with the configurable blend (7.7) and its tests. Tests:
       * exact playback (one immediate cursor) reproduces the database poses (M-G1);
       * the gathered current features equal the row;
       * the weights sum to 1;
       * a scripted course is bitwise repeatable.
  MM5  THE FEET (after MM6, D17): steps 9-11 and 13, into the running page. DONE Dec 22 (the journal). Tests:
       * the toe speed difference is held;
       * unlocking happens one foot at a time;
       * foot slip is lower with the IK than without;
       * a take played back keeps its toes, and the query still reads the pose before the leg IK.
  MM6  THE PAGE WITH CAPSULES, web and native (section 7.4), before the feet (D17):
       * drop to jobs to character;
       * the first measurement of drop-to-control, which sets M-G3's bar;
       * the starter set (D3):
         * no packer of its own: `bvh-trim` writes zimr's baked takes (`.ztake`), one frame in two and without the
           joints' positions, each compared with its capture (Dec 21);
         * three minutes in the page, 1.65 MB, their choice shown to Simon - strolling, walking, jogging, running, and
           no aiming take, which made it hold a rifle while it walked (Dec 21, the journal);
         * on arrival the page prepares them exactly as a drop, and the first drop replaces them;
       * a `check.script` course for headless runs.
       STEERABLE SINCE DEC 21 (the journal). STILL TO DO:
       * section 7.4's panels: the feature weights and future times, rebuilding live; the anchor's preset and settings;
         the blend's; the debug toggles; the search's cost and the blend stack as plots;
       * the files' own bytes let go once read (F22), and M-G3 measured on a phone;
       * files named on the command line, natively.
  MM7  THE MESHES: Geno's for Geno skeletons, then the dropped FBX's own skin.
  MM8  THE MEASURED COURSE (M-G2): the table every improvement is read against, journalled. Its first use:
       choosing the anchor's default preset (7.6).
  MM9+ IMPROVEMENTS, one change each, each read on the course:
       * the tree on by default, with the bigger drops it allows;
       * mirrored takes at the drop (left and right paired by name);
       * flomo's aim and timescale copies;
       * no transition onto the frame already playing (F8);
       * a foot that catches up STEPS: flomo's slides over the floor at about 0.9 m/s for its 0.35 s, 18 times a minute
         on a course of many turns and stops (MM5's journal). Lifted along an arc it would be a step, and a better
         reference for a simulated body;
       * inertialisation as the blend's third mode (7.7), read beside dragging;
       * a GPU batch search for crowds;
       * the skeleton consolidation (D4).
  MM10 THE PHYSICS REFERENCE (D12) - the last stage: Geno's simulated body, steered by the sticks, tracking the
       motion-matching pose. robotgpu's Goal II (the navigator) by the DReCon pattern - a kinematic controller
       ahead, a physics tracker behind - which zimr has planned twice and never built. Its pieces:
       * THE DATA: Geno's skeleton only - the starter set, or a Geno drop. The simulated body is Geno-shaped
         (`robot_geno`: built from Geno's own skeleton, so a capture needs no retarget). Another skeleton keeps the
         kinematic page and greys the physics out, saying why.
       * THE REFERENCE WINDOW: the tracker reads reference frames ahead of now (a chunk of decisions). So the
         motion matching runs a fixed lead ahead of the physics, writing its poses - through `robot_geno`'s
         copy onto Geno's coordinates - into the ring the tracker reads. The lead is the input's latency; measured,
         and kept as short as the tracker's window allows.
       * NO DRIFT: the kinematic root is pulled toward the simulated root, as DReCon does, so the two never part.
         The pull's strength is a setting, and its effect on tracking is measured. The means is there since Dec 22:
         `Controller.pullAnchor`. Running ahead of the body, it is given the anchor moved as the reference of now has
         to move to stand on the body of now, not the body's own place.
       * THE FEET: the reference keeps its virtual toes and IK - the pose the tracker is asked for. The simulated
         body's feet are its own.
       * THE TRACKER: the best one robotgpu has when MM10 starts (today DynaFlow+'s, or the gradient tracker), loaded
         from its file. Not trained here; a policy trained for references like these is robotgpu's work.
       * WHERE: natively in geno_lab first, where `robot_lab.LiveFlow` (:17796) already feeds the trainer's tracker
         live get-ups from the flow character - the precedent for a live kinematic source. Then the page, if the
         tracker runs there.
       * MEASURES: tracking error on motion-matching references against the same tracker on clips; falls a minute;
         the simulated feet's slip; the latency from stick to motion.
       * WRITTEN IN DETAIL when MM9 ends, against the robot stack as it is then, and agreed with Simon before it
         starts. The stack changes every night, so its interfaces are not fixed here.

## 9. Decisions (asked one at a time)

All sixteen were listed back together and agreed on Dec 19 (Simon: "Yes agree on all. Dont start just yet").

  D1  DECIDED (Simon, Dec 19): "I want to focus on motion matching first. No machine learning. Including the clever
      foot ik velocity representation. The end result of this example would be a web app in which we can drop bvh
      of fbx and get a controllable character immediately". Read as:
      * A1, a faithful port with its plain bugs fixed, without networks, PCA or training clusters;
      * the feet decided (former D8);
      * learning decided (former D11);
      * the platform decided: web first, Windows from the same source, the database built in the page from what
        is dropped.
      The former bake stage is gone.
  D2  DECIDED (Simon, Dec 19): "any humanoid, capsules first, then Geno mesh and FBX skin". Any skeleton the roles
      finder resolves (section 7.5), drawn first as capsules on its own bones (MM6), then with Geno's skinned mesh
      when the skeleton is Geno's, then with the dropped FBX's own skin (MM7).
  D3  DECIDED (Simon, Dec 19): "starter set that a drop replaces". A few minutes of LAFAN1-resolved walk, run and
      aim on Geno, fingers dropped, packed (about 1.6 MB), steerable on arrival; the first drop replaces it. Built in
      MM6.
  D4  DECIDED (Simon, Dec 19): "build on character_flow now, consolidate later".
      * One `src/motion_matching.zig` on character_flow's Skeleton, Take and FK, extended by ADDITIONS where a drop
        needs more: a take from `bvh.Data`, with units, an up axis and kept foot end sites.
      * The consolidation of the 4-5 skeleton copies (draw3d's `BvhSkeletalClip`, character_flow, robot_geno,
        robot_dance) into one skeletal-motion module is a separate later step (MM9+), agreed with the robot
        session first.
  D5  DECIDED (Simon, Dec 19: "A"): zimrnum, a new layer appended beside L18's nearest-neighbour measures -
      `zn.BallTree`, the SIMD brute force with its early exit, the equal-radius bisection - seeded by `zn.Rng`,
      tested in zimrnum's own root, announced to the robot session as an addition.
  D16 DECIDED (Simon, Dec 19: "A"): the 2-D ball-tree lab (BallTreeTestbed's successor), `examples/ball_tree_lab`,
      built with the tree in MM1 as its visual check:
      * points clicked or generated in clusters;
      * each node's balls drawn - representatives and radii, level by level;
      * the mouse is the query, the visited and pruned nodes coloured;
      * an exact/budgeted toggle, with nodes visited and points checked.
  D6  DECIDED (Simon, Dec 19): "Make it a bit better and configurable somehow?" - THE ANCHOR, CONFIGURABLE (section
      7.6):
      * flomo's magic anchor and Holden's simulation bone as two presets of one function: position joints and
        smoothing, facing sources, share and smoothing, root-velocity smoothing;
      * better than both by one rule - the hips' offsets and the root motion come from the SAME anchor trajectory,
        so exact playback lands on the take's hips;
      * the default preset chosen on the measured course (MM8);
      * every setting in the page's panel.
  D7  DECIDED (Simon, Dec 19): "configurable blend modes, inertialization later". flomo's two modes ported, their
      choices made settings (section 7.7): the lookahead target - which answers F6 - and its time, the yaw spring,
      the dragged root channels, the cursor count. Inertialisation comes as a third mode in MM9+, measured.
  D8  DECIDED by D1: the virtual toes and flomo's leg IK.
  D9  DECIDED (Simon, Dec 19: "A"): flomo's remaining inconsistencies (F6 went to D7, F7 to D6):
      * F1: the past position read on the controller's own clock;
      * F2: one maximum acceleration, the configured one, for the virtual control and the feature plan;
      * F4: the anchor's joints from the roles finder, never an unchecked -1;
      * F3: one toe velocity - a central difference in the anchor's frame - for the features, the segment rows and
        the query alike;
      * F5: one legal rule from seconds;
      * F8: a switch, "no transition onto a frame already playing", off by default as in flomo, measured in MM9+.
  D10 DECIDED (Simon, Dec 19: "A"): golden numbers from flomo.
      * A small command-line mode is added to flomo.cpp, `-dumpmm <take.bvh> <out>`, placed before Simon's
        `TestBallTree` lines, which are left as they are; an uncommitted addition in his flomo tree.
      * flomo is rebuilt incrementally: the RelWithDebInfo build of Mar 22, libtorch, CUDA 13.1, VS 2022 and CMake
        are all on this machine.
      * The dump, for the Geno fixture, holds the anchor (FLOMO preset), the local poses, the lookahead rows, the
        raw and normalised features, and the brute-force answer for about 100 queries. Kept small (about 1 MB),
        beside zimr's fixtures.
      * zimr's tests compare against it everywhere but where D9's fixes differ by design (F3's toe velocity, F5's
        legal set), and those have tests of their own.
      * Built in MM0.
  D11 DECIDED by D1: no learning.
  D12 DECIDED (Simon, Dec 19: "B"): this plan's last stage, MM10 - the motion-matching pose as the reference of
      Geno's physics tracker:
      * Geno's skeleton only;
      * the motion matching running a measured lead ahead;
      * the kinematic root pulled toward the simulated one;
      * the best existing tracker, loaded, not trained here;
      * geno_lab first, then the page.
      Its detail is written when MM9 ends, against the robot stack of that day.
  D13 DECIDED (Simon, Dec 19): "This session, in bob branch because robot and asset is busier ... Dont start the
      work yet".
      * This session, "Bob motion matching", works in Bob's branch `zimr_bob`, in `C:\dev\zimr_bob`, beside Bob's
        own session ("Bob viz").
      * The rules of a shared folder apply between the two: tell the other what changes, leave its modified files
        alone, commit only one's own paths by name, additions first.
      * The plan is committed and pushed on `zimr_bob`.
      * The work starts on Simon's go, after he agrees with the list of decisions.
  D14 DECIDED (Simon, Dec 19: "A"):
      * BVH: the up axis guessed from the bone offsets, the root's own offset excluded - since Dec 21 read from the
        poses instead, the guess kept for a capture with no figure to measure (F17);
      * the viewer's m/cm/inch/feet/auto selector, auto (a 1.8 m figure) by default, and an up-axis toggle - the
        figure measured by its bones since Dec 21, not by its first pose (F20);
      * FBX: `GlobalSettings` (`UnitScaleFactor`, `UpAxis`) read first;
      * the stick's full speed read from the data (the fast end of the anchor's speeds over the legal frames), not
        flomo's fixed 2 m/s.
  D15 DECIDED (Simon, Dec 19: "B"):
      * a drop of the loaded skeleton adds its takes;
      * a later drop of another skeleton replaces what was loaded, as the first drop replaces the starter set;
      * within one drop, the first file's skeleton wins and the others are refused with the reason.
  D17 DECIDED (Simon, Dec 20: "yes, do both reorders and continue"), asked when he asked how soon a walking
      character could be steered on Windows:
      * a take viewer, MM2v, right after the database: the takes on screen as capsules, checked by eye;
      * the page, MM6, before the feet, MM5: a steerable character as soon as the controller works, its feet
        sliding until MM5 brings the toe locking and the leg IK into it.
  D18 DECIDED (Simon, Dec 21: "Yes do both"), asked with MM3's measurement (M-G4, the journal of Dec 21): the
      database's ball tree has 8 children a node. Every tree answered every query as the brute force; on the walk
      and the aiming cut (1,452 rows) and on every Geno take of the assets (6,210 rows), with queries 0.1, 0.3 and 1
      kind-spread off the table, K = 8 read the fewest rows and was the fastest, or within a few percent of it - 4.6x
      and 2.3x the brute force near the table, where K = 64 gave 2.4x and 1.4x, and 0.9x at a third of a spread on
      the larger table. K = 64 was Simon's choice for flomo's benchmark, 800,000 points of 20 numbers, a scale these
      tables do not reach; the timing table (`-Dtest-report`) keeps trying 8, 16, 32 and 64, so the choice can be
      measured again as the databases grow.
  D19 DECIDED (Simon, Dec 21: "Push and continue. I agree with you for the decisions"), asked with MM4's findings and
      with the comparison to RBMM's tree:
      * F15 by its option A: a take's bones are fixed at the skeleton's offsets when it is read;
      * the clusters a tree's node is cut into, `rows / K`, are rounded UP as RBMM's, not down as flomo's: 6 to 8 %
        fewer nodes and 7 to 8 % less time a search, the same answers.
  D20 DECIDED (Simon, Dec 21: "We dont want to do any lixin captures ever. We should use lafan for mm tests"):
      * LiXin's captures (`data/timi`) are not read, tried or measured, in the page or beside it: F16 is closed;
      * motion matching is tested and measured on LAFAN1: on Geno, and on LAFAN1's own skeleton where a second one is
        needed.

## 10. Risks

* WHAT PEOPLE DROP: names, units, up axes, missing toes, rates (30, 60, 120), FBX with an empty first take, takes
  that are not locomotion. Each fixture of MM0 is a known shape of it; a refusal must name its cause rather than
  draw a broken figure.
* BROWSER MEMORY AND TIME: a 4-minute LAFAN1 take is 80 MB of text. The page holds the bytes until its job reads
  them, and jobs copy their input. wasm32's heap is large but a phone's is not. Parse speed in wasm is unmeasured
  until MM6, which is why M-G3's bar is set from a measurement.
* TWO PATHS THAT MUST AGREE: the feature function is one, but its inputs are gathered twice. The exact-playback test
  keeps them honest; it must run on a take whose feet and aim move.
* THE TREE IN 34 DIMENSIONS: ball trees weaken as the intrinsic dimension grows. Mocap features lie near a
  low-dimensional manifold, which is why it should work; M-G4 measures it on real tables, not on random data.
* LOOKAHEAD JITTER (F6): n changes with the take's rate (4.2 at 60 fps, 2.1 at 30, 8.4 at 120), so the dragging's
  feel depends on the drop. The lookahead may need to come from a smoothed velocity rather than one frame's
  difference: measured on the course before deciding.
* SHARED FILES: build.zig, zimr.zig, zimrnum, zimrmath, codecs, draw3d and character_flow are edited by other
  work; every touch is an announced addition.
* LICENCES: LAFAN1 is CC BY-NC-ND (zimr already ships cuts of it).

## 11. Journal

- Dec 19: v0 written. flomo read end to end (anim_database.h, motion_matching.h, controlled_character.h,
  definitions.h, balltree.h, leg_ik.h, the springs and Rot6d); the app, the networks and zimr's coverage read by
  four read-only subagents, whose reports are sections 2.6, 2.9 and 3. D1 asked.
- Dec 19: D1 DECIDED (Simon's words in section 9). The product is now a page where dropped BVH or FBX becomes a
  steerable character at once:
  * the bake stage is gone; the database is built in the page, one take per job;
  * new sections 7.4 (the page) and 7.5 (the roles a skeleton must have);
  * new gate M-G5 (what a drop may be); M-G3 is now drop-to-control;
  * new decisions D14 (size and up axis) and D15 (a second skeleton);
  * D8 and D11 settled by D1.
  v1. D2 asked.
- Dec 19: D2 DECIDED (Simon: "any humanoid, capsules first, then Geno mesh and FBX skin") - B1 with K1, then K2,
  then K3. D3's recommendation changed from the empty stage to the starter set:
  * a page tested from the phone needs data there;
  * the page's fixed course needs data that does not depend on the last drop.
  MM6 gains the packer, conditional on D3. v2. D3 asked.
- Dec 19: D3 DECIDED (Simon: "starter set that a drop replaces"). MM6 builds the packer and the packed minutes
  unconditionally; which minutes is shown to Simon there. Found while preparing D4: `character_flow.readTake` reads
  BVH text only, assumes centimetres and drops end sites, so a drop needs a take reader over `bvh.Data` with units,
  an up axis and kept foot end sites (section 6). v3. D4 asked.
- Dec 19: D4 DECIDED (Simon: "build on character_flow now, consolidate later"). D5's sub-question split out as D16
  (the 2-D lab). v4. D5 asked.
- Dec 19: D5 DECIDED (Simon: "A"): the ball tree in zimrnum, a new layer beside L18. v5. D16 asked.
- Dec 19: D16 DECIDED (Simon: "A"): the 2-D lab in MM1, with the tree. D14 now carries a proposal found while
  preparing it: the stick's full speed read from the dropped data, since a fixed 2 m/s is too slow for a sprint set
  and too fast for a stroll. v6. D14 asked.
- Dec 19: D14 DECIDED (Simon: "A"). D15's recommendation changed from refusal to replacement: D3 made a drop
  replace the starter set, and one rule for every drop is the predictable one (section 5). v7. D15 asked.
- Dec 19: D15 DECIDED (Simon: "B"): another skeleton replaces, the same skeleton adds, the first skeleton of a drop
  wins. v8. D6 asked.
- Dec 19: D6 DECIDED (Simon: "Make it a bit better and configurable somehow?"). New section 7.6, the configurable
  anchor:
  * six settings, with FLOMO and HOLDEN as presets;
  * the improvement: one trajectory for the hips' offsets and the root motion, so F7 is gone by construction;
  * its tests;
  * the default chosen on the course.
  v9. D7 asked, in the same spirit.
- Dec 19: D7 DECIDED (Simon: "configurable blend modes, inertialization later"):
  * new section 7.7 - eight settings, F6's three lookahead targets, the steady-state identity test;
  * the inventory corrected: flomo's Basic mode plays the lookahead pose, 0.07 s early (2.4, step 7);
  * D9 re-scoped, since D6 and D7 answered F6 and F7.
  v10. D9 asked.
- Dec 19: D9 DECIDED (Simon: "A"). Found while preparing D10: flomo has been built on this machine
  (`build/src/RelWithDebInfo/flomo.exe`, Mar 22), with libtorch (14 GB), CUDA 13.1, VS 2022 and CMake present, so
  a dump mode costs an incremental rebuild. v11. D10 asked.
- Dec 19: D10 DECIDED (Simon: "A"): the flomo dump, built in MM0. Noted for D13: since Dec 19 every agent on this
  machine works in its own long-lived branch and folder (claude.md, "ON SIMON'S MACHINE, EVERY AGENT WORKS IN ITS
  OWN BRANCH"). The other Zimr session committed and pushed this plan as a snapshot in 5eb7b550. v12. D12 asked.
- Dec 19: D12 DECIDED (Simon: "B"). MM10 added:
  * Geno's skeleton; the motion matching a measured lead ahead, writing into the tracker's ring;
  * the kinematic root pulled toward the simulated one;
  * the best existing tracker, loaded; geno_lab first, beside `robot_lab.LiveFlow`'s precedent;
  * its detail written when MM9 ends.
  v13. D13 asked, with the branch-per-agent rule of Dec 19.
- Dec 19: D13 DECIDED (Simon: "This session, in bob branch because robot and asset is busier. Tell bob viz that you
  place the plan in bob branch and push it. Dont start the work yet"):
  * Bob was told; the plan was committed on `zimr_bob` (its own path alone) and the branch pushed;
  * main's working copy of the plan was put back to its committed snapshot (5eb7b550), so the plan has one live
    copy, on `zimr_bob`.
  v14: every decision taken, and listed back to Simon for his agreement. No work started.
- Dec 19: AGREED (Simon: "Yes agree on all. Dont start just yet"): every decision, D1 to D16, as listed back. v15,
  FINAL. Since v14 the plan has reached main through Bob's sync, as 9863e0ae; its live copy stays here, on
  `zimr_bob`. No work started: MM0 begins on Simon's go.
- Dec 20: GO (Simon: "You can start working on the plan in the bob branch. Synchronise with bob viz to avoid
  stepping on eachothers toes"). Bob told of every file before it was touched (the board, and direct messages).
  MM0 DONE:
  * flomo's `-dumpmm` mode, in Simon's `flomo.cpp` before his `TestBallTree` lines (uncommitted, in his tree):
    one take loaded as the window loads it, then the anchor's tracks, the poses at sampled frames, the features raw
    and normalised, and 100 brute-force answers with their runners-up, each checked against `MotionMatchingSearch`.
  * FOUND: flomo's tree does not build as it stands. Simon's uncommitted `balltree.h` (Mar 22, 12:28, after the last
    build at 12:10) declares `BisectionCluster`, `PointAt` and `FeatureDistSquared`, which `kmeans_clustering.h`
    declares too: 47 errors, none in the dump. The dumps came from a scratch copy with HEAD's `balltree.h`,
    tiny-cuda-nn off; Simon's files and his Mar 22 exe are as they were.
  * The fixtures, in `src/tests/fixtures/motion_matching/` (src's, since `@embedFile` resolves from src/; its README
    says how each was made): the walk's dump (1.2 MB), a 6 s aiming cut chosen from a dump of 50 s where the aim
    moves most (1.0 MB), and its dump (0.4 MB). Drop_Kick.fbx and the inch fixture were in the tree already.
    Since Dec 23 the tests read them through the asset table, as `assets.<row>.bytes()` (a08aa832, by Charlie
    assets). A new fixture gets a row in assets/assets.zon too, its path in lowercase: `lint-check` refuses an
    `@embedFile` of a path (`embed-by-path`).
  * FOUND: flomo's "spine3" role is Spine2 on Geno - its candidate search takes the first joint any candidate names.
    flomo keeps every end site as a joint named "End Site" (46 joints on the fixtures), where character_flow drops
    them: the cross-checks match joints by name.
  * `src/motion_matching.zig` begun, a fast test root (`test-motion_matching`): `FlomoDump`, and three tests - sizes,
    roles and configuration as flomo printed them; the normalised table recomputed from the raw one; a plain scan of
    the normalised table giving all 100 answers, best and runner-up. Mutation: the table read transposed fails both
    data tests (expected frame 1086, found 64). 3 tests, 0.3 s.
  * Left to MM1: the synthetic Z-up and toe-less files, made by `bvh_synth` where the reader's tests need them.
- Dec 20: MM1 begun - zm's heading helpers about +y, appended after `wrap32` (zimrmath.zig): `wrapAngleRad`,
  `lerpAngleRad` (its result unwrapped, as flomo's `LerpAngle`), `yawOfDirectionYUpRad`, `quatFromYawYUp`,
  `rotateAboutYUp`, `signedAngleAboutYUpRad` (flomo's `SignedAngleY`). Three tests on hand-worked values, the
  matrix and quaternion forms of the turn held to each other; zimrmath's 204 tests green; mutation: the turn's sign
  flipped fails (expected -1, found 1). The ball tree's design is read (balltree.h, whole) and its port settled -
  one change: a cluster 2-means cannot split is halved by position. Paused before zimrnum.zig: main moved
  (Charlie's ae7e13b2), and Bob's rebase of zimr_bob waits on this plan's uncommitted paths - a commit is Simon's
  word.
- Dec 20: resumed once Bob had cherry-picked his commits onto main (Simon's choice), so these paths no longer held his
  sync up. THE BALL TREE (D5), zimrnum's new L19 between L18 and the tutorial gate:
  * `nearestRow`: every row read eight numbers at a time, each given up once its partial sum reaches the best.
  * `BallTree(K)`, Simon's design: built breadth first, each node's rows split into clusters of near-equal radius
    (k-means++-seeded 2-means on the widest), each representative the row nearest its cluster's mean; searched best
    first, exactly or within a row budget, from a heap `BallTreeScratch` lends, so a search allocates nothing.
  * One distance function and one tie rule (the lowest row) for both, so the tree answers as the brute force does,
    to the bit. Changes from flomo's: a cluster the 2-means cannot split is halved by position; a ball's lower bound
    is lowered by (2 d + 8) eps (distance + radius) against rounding; no empty child node is made.
  * Tests: the brute force against a plain scan; the tree against the brute force, bit for bit, on correlated rows
    (flomo's generator, 20 numbers), rows three times over, fewer rows than a node, one number a row and 300 equal
    rows, at K = 8 and 64, with the tree's shape checked (every row once, every row inside its ball); the budget.
    Mutation: the radius left out of the bound fails both tree tests (expected row 0, found 2209). zimrnum: 254
    tests green.
  * The tutorial's reference table regenerated (`zimrnum-ref`): notes added to `tools/zimrnum_ref.zig` for L19 and
    for L18's `CoverageDensity` pair, which had rows but no notes. The page's source folds, stale since Dec 19's cast
    conversion, came back with it; zimrrl's page, which the same run rewrote, was put back as it was.
  Next in MM1: the 2-D lab (D16), then the dropped-file reader and roles, the leg IK, the capsules.
- Dec 20: for the lab, `BallTreeSearch.node_states`: each node's part in one search (untouched, waited, visited),
  told into a slice the caller lends - tested with the tree's every search (the root visited, as many visited as the
  search counted). Committed and pushed on Simon's word ("Commit and push as soon as possible").
- Dec 20: THE 2-D LAB (D16), `examples/ball_tree_lab`: points clicked or scattered (six clusters of fifty), the tree
  (K = 8) rebuilt at each change, its balls drawn down to a chosen level and coloured by the mouse-query's search -
  visited, set waiting then left, never reached (`node_states`) - exact or within a budget of points read, the brute
  force's answer beside it (a red ring when the two differ). In the gallery's catalog (`src/web/manifest.json`, which
  the build checks against its app table) and the app list. Web standalone built (3.4 MB); smoke test clean (live
  bytes 0 -> 0 for both sides). Not seen yet: the built-in browser has no WebGPU, so the look is Simon's verdict (or
  a headless Vulkan shot, on the leader's OK).
- Dec 20: the lab committed (310a2c2b), main merged into zimr_bob (bc8c9ad1: lint, motion_matching, zimrnum, the
  lab's page and smoke test green after the merge) and pushed, on Simon's word ("commit and push. Don't continue just
  yet"); the leader told "ready: zimr_bob bc8c9ad1". A headless Vulkan gallery shot, on the leader's OK: 300 points,
  80 nodes, 3 levels, 0 validation errors or warnings.
- Dec 20: resumed on Simon's word ("Continue"). In `src/motion_matching.zig`:
  * THE LEG IK (2.5), `solveLegIk(pose, leg, toe_target)`: flomo's `SolveLegIK` - the ankle's target from the toe's
    with the foot's global rotation kept, the soft clamp (the pose's extension plus half the slack, eased in from a
    quarter of it, never past a straight leg), the knee by the law of cosines in the animation's bend plane with
    flomo's blended fallbacks, the thigh and the shin turned onto it (`AlignBone`), the foot's local rotation set
    back - then `character_flow.forwardKinematics` over the whole pose, in place of flomo's repeated passes. Two
    changes from flomo's: the shortest turn is safe for opposite directions (2.5's note), and the knee turns about
    the bend normal made perpendicular to the reach (F10). The chain is asserted (each joint the next's parent).
  * Tests: a hand-made leg (42 cm thigh, 40 cm shin, the knee bent 0.6 rad) - six toe targets in reach, each reached
    to 0.1 mm, the foot's global rotation kept to 1e-3 rad, the knee still ahead of the leg; a toe 1 m out of reach
    stopped at the clamp's reach, short of a straight leg, and the leg holding it; a straight leg and a target at
    the hip, finite. Geno's aiming cut, every tenth frame, both legs, the toe moved 3 cm: reached to 0.2 mm or
    clamped, the foot's rotation kept. Mutations: the clamp off fails the out-of-reach test alone; flomo's own bend
    axis fails the in-reach test and Geno's (the toe 0.35 mm short at frame 180).
  * THE SMOOTHER, `gaussianSmooth(values, frame_seconds, window_seconds, out_smoothed)`: flomo's Gaussian over a
    take (sigma a quarter of the window, its reach ceil(window / 2 dt) frames, the missing frames at the ends left out
    and the weights renormalised). Checked against both dumps: the anchor's velocity (its position's forward
    difference, over 0.2 s) and its acceleration (the smoothed velocity's backward difference, over 0.4 s), each to
    1e-4 and 5e-4 over every frame; a constant and a ramp kept. Mutations: sigma at half the window fails the
    velocity's check; the first raw acceleration copied from the second fails the acceleration's (F11, so flomo's
    zero is real).
  `test-motion_matching`: 59 tests green, 1 skipped (the file's own 10, the rest from the files it reaches). Next
  in MM1: the dropped-file reader in codecs with the unit and up-axis guess and the roles finder, the take reader
  beside `character_flow.readTake`, the capsules.
- Dec 20: THE DROPPED-FILE READER (D14, 7.5), additions to `src/codecs.zig` (posted, Bob viz told):
  * `fbx.GlobalSettings` / `fbx.globalSettings`: `UpAxis`, `UpAxisSign`, `UnitScaleFactor`, as ufbx reads them
    (ufbx.c:23794); `fbx.propertyOfRecord` reads any record's `Properties70`, and `Scene.property` now goes through it.
  * `bvh.readDroppedCapture`: a baked take, a binary FBX (an ASCII one refused as one) or a BVH's text, told by the
    bytes - `mocap_viewer.addClip`'s sniffing made one call (the viewer itself untouched); FBX at its own frame rate,
    its unit and up axis declared (+y or +z, anything else refused); a BVH's or a baked take's unit left to the caller
    (auto, D14), its up axis guessed.
  * `bvh.guessUpAxis`: flomo's (summed |z| over 1.5 x summed |y|), the root's offset left out (D14).
  * `bvh.findRoles`: flomo's name lists plus Xsens's thigh, shin and hand names (FlomoGMR's xsens configs), names
    compared without Mixamo's `mixamorig:`, exact pass then substring pass, each in the list's order (flomo's takes
    the first joint, so finds Spine2 for "spine3"); the spine and the chest stand in for each other; a foot's end site
    plays a missing toe; each leg checked as a chain; the first role missing, or out of chain, named.
  * Tests (test-codecs 226 green, 5 skipped, none of them these): the formats told apart (LAFAN1's 300 frames,
    2FeetJump, its baked take, drop_kick and dance1 FBX - both y up in centimetres, as their bytes say); an ASCII FBX
    and a broken BVH's line; drop_kick's own `UpAxis` set to 0 in a copy (refused) and to 2 (z up, declared); a test
    humanoid written as BVH text - y up, z up, toe-less, a root 5 m along z, a name prefix; the roles on LAFAN1,
    2FeetJump, Mixamo, Xsens names and the toe-less humanoid; a missing head and a broken right leg named. Mutation:
    the root kept in the up-axis sum fails the up-axis test alone.
  Next in MM1: the take reader beside `character_flow.readTake` (unit scale, the up-axis turn, a foot's end site
  kept; main merged first, test-character_flow), then the capsules.
- Dec 20: D17 decided on Simon's word: MM2v (a take viewer) after MM2, and MM6 (the page) before MM5 (the feet).
  `zimr_bob` = 525e9bd0 pushed ("merge commit and push"), the leader told "ready". Continuing MM1: the take reader.
- Dec 20: THE TAKE READER (section 6's row), in `src/character_flow.zig` (posted, Bob viz told):
  * `CaptureReading` {units_per_metre (100: a division, as before, so `takeFromCapture`'s takes keep every bit -
    b842849d's digests), up_axis, kept_end_sites} and `takeOfCapture(gpa, data, rule, reading, out_take_joint_of)`;
    `takeFromCapture` is now its wrapper with the defaults. A z-up capture is turned onto y up by moving numbers - the
    quarter turn about x, (x, y, z) to (x, z, -y), on offsets and positions, and its conjugation on each rotation
    (the axis turned, the angle kept) - so nothing is rounded. `out_take_joint_of` maps the capture's joints to the
    take's, for the roles (`codecs.bvh.findRoles`).
  * Tests (test-character_flow 78 green, 1 skipped, not these): the walk read as z up equals its y-up reading turned
    by `quatFromAxisAngle(x, -90 deg)` - positions and rotations, every joint, every 37th frame; 2FeetJump in inches is
    the centimetre reading times 2.54, and stands 1.567 m tall over all its joints and end sites (mocap_viewer's 61.7
    units) - the first version of this check compared the kept joints' height (1.46 m, no head end site) with that
    figure, an adjacent quantity, and failed; a kept end site under its toe at its offset, the other joints bit for bit
    the plain take's, every capture joint mapped. Mutation: the rotations left unturned fails the z-up test alone.
  * THE CAPSULE FIGURE MOVES TO MM2v, its first user: drawing lives in `wgpu_app.zig` (`drawCapsule`), whose tests
    run only in the engine's long binary, so its check is by eye, in the take viewer.
  MM1 DONE but for the capsule figure (moved). Next: MM2, the database.
- Dec 20: MM2, FIRST PIECE - THE TAKE WITH ITS ROLES, ITS POSES, ITS ANCHOR (`src/motion_matching.zig`):
  * `takeWithRoles(gpa, data, units_per_metre, up_axis)`: the roles found (`codecs.bvh.findRoles`), the take read
    (`character_flow.takeOfCapture`, a foot's end site kept where there is no toe), the roles carried to the take's
    joints (`TakeRoles`, each leg's `LegJoints` ready for the leg IK); a missing or out-of-chain role is answered by
    name (`TakeReading`), as the page will refuse a drop.
  * `posesOfTake`: every frame's global pose (`TakePoses`).
  * `AnchorSettings` (7.6) with its `flomo` and `holden` presets, and `anchorOfTake`: the position a weighted mean of
    hips, spine and chest on the floor; the facing from the hips or head-to-right-hand, a share of the way toward the
    other; each smoothed as set - the facing as a DIRECTION, never an unwrapped angle; the hips' fallback where there
    is no right hand. The chest and head facings of 7.6 wait for a preset that uses them.
  * WITHDRAWN, my change to flomo's role search (Dec 20, the reader): it tried the names in the list's order, and so
    found Spine3 for "spine3" on Geno - but flomo's dump says Spine2 (`role_spine3` = 3), and Holden's simulation bone
    wants Spine2. `jointNamedAny` is flomo's again: the first JOINT, in file order, any name matches.
  * Tests against the walk dump: the roles are flomo's, index for index; every joint of the take at every sampled
    frame is flomo's pose to 1e-4 (positions, and rotations as flomo's Rot6d); the FLOMO anchor is flomo's magic
    anchor over all 1200 frames to 1e-4 (position and yaw). And a spin in place at 3 rad/s through half a turn three
    times keeps its heading under 1 s of facing smoothing. Mutations: the facing's share ignored fails the anchor
    test; the facing smoothed as an angle fails the spin; the role search in list order fails the roles.
  test-motion_matching 62 green (1 skipped), test-codecs 226 green, lint clean on the three files.
  Next in MM2: the anchor's velocities and yaw rate, the hips and toes in its frame, the aim; then the features.
- Dec 20: MM2, SECOND PIECE - THE ANCHOR's MOTION (`anchorMotionOfTake`, `AnchorMotion`): the anchor's velocity
  (its position's forward difference, smoothed over `root_velocity_smoothing_seconds`), its acceleration (the
  smoothed velocity's backward difference, smoothed over `acceleration_smoothing_seconds`, F11 fixed), the root
  velocity (turned by minus the yaw), the yaw rate, the hips in the anchor's frame (F12 fixed), the toes in it, the
  aim (`AimSource`: flomo's three modes, the head's forward where there is no right hand) and its yaw rate.
  * A FORWARD difference for the root motion, not 7.6's central one: the controller integrates forward, and only the
    forward difference plays back exactly. 7.6 now says so.
  * F12 FOUND (section 2.10): flomo turns the hips' position into the anchor's frame by plus the yaw.
  * Tests against the walk dump: velocity, root velocity (1e-4), yaw rate (1e-3), acceleration from frame 13 on (5e-4:
    F11's zero reaches 12 frames in); the aim (1e-4) and its rate (1e-3); the toes (1e-4); the hips placed back by the
    anchor land on the take's hips (1e-5) and turned back on its rotation (1e-3), and flomo's hips are ours turned by
    twice the yaw (1e-4), their rotation ours (1e-4). Mutations: the hips turned by plus the yaw, the root velocity
    turned by plus the yaw, the acceleration smoothed over 0.2 s - each fails its test.
  test-motion_matching 65 green (1 skipped), lint clean. Next in MM2: the 34 features (`FeatureInputs`, one
  `writeFeatureRow`), then the normalisation and the legal rule, then the segment rows.
- Dec 20: MM2, THIRD PIECE - THE FEATURES (7.1): `FeatureKind` (flomo's twelve, in its order), `FeatureSettings`
  (weights - a kind weighted 0 is left out, as `IsFeatureEnabled` does - future times, past time; Simon's tuning by
  default, 34 numbers), `FeatureInputs` (everything a row reads, in the anchor's frame), the one `writeFeatureRow`
  (flomo's `ComputeRawFeaturesForFrame`: the 1 m/s clamp, the slowest toe weighted by the other's speed, the
  acceleration's dead zone, remap and cap), `featureInputsOfFrame` (the database's gathering: future and past frames
  rounded half up and kept inside the take, as flomo's; the toes' velocity a central difference, D9) and
  `featuresOfTake`.
  * Tests: the walk's 34 columns are flomo's column by column - its weights, future and past times and every
    column's kind checked against the dump first - to 1e-4 (aim rates 1e-3), but for the toes' velocity (D9's central
    difference, checked against one built from the poses, 1e-3) and the acceleration's first 13 frames (F11);
    `writeFeatureRow` on hand-made inputs: the velocity clamp, the dead zone (0.5 to none), the remap (2 to 1.5), the
    cap (10 to 3), the slowest toe (the planted one whole; halfway when both are still).
  * Mutations: the slowest toe weighted by its own speed fails the hand-made test; the future frame truncated, not
    rounded, fails the walk's columns; the velocity clamp at 1.5 m/s fails the hand-made test - and ONLY it: the walk
    never moves faster than 0.905 m/s (flomo's clamped columns never reach 1), so the dumps cannot see the clamp. A
    run take's dump would; until then the hand-made test guards it.
  test-motion_matching 68 green (1 skipped), lint clean. Next in MM2: the normalisation, the legal rule (F5), the
  segment rows.
- Dec 20: MM2, FOURTH PIECE - THE NORMALISATION AND THE LEGAL RULE (2.3, 7.2, F5):
  * `FeatureNormalisation` / `normalisationOfFeatures`: each column's mean and each kind's pooled standard deviation,
    summed in f64 as flomo sums them (a kind no column holds, or that never varies, spreads 1); `normaliseRow` - (x -
    mean) / the kind's spread, times its weight - for the database and the query alike. `columnKinds` gives a row's
    layout.
  * `frameIsLegal` (F5, D9's one rule from seconds): the past time behind, and a whole segment and the farthest future
    time ahead, inside the take - so nothing a legal frame is matched on was clamped at the take's ends. On the walk:
    frames 6 to 1151 (flomo's legal frames, its 0.1 s / 1.0 s rule, run 6 to 1139).
  * Tests: fed flomo's own raw rows, the normalisation gives back flomo's means (1e-6), kind spreads (1e-6) and all
    1200 normalised rows (1e-5) - exact where the port's own rows differ by design (D9, F11); on the port's rows every
    column's mean is 0 and every kind's pooled spread 1 before the weights; the walk's legal frames, at both ends and
    for a segment longer than the farthest future time. Mutations: the weight left out fails flomo's rows; the past
    time dropped from the rule fails the legal frames (its first try did not compile - an unused constant - and was
    redone so the TEST failed).
  test-motion_matching 71 green (1 skipped), lint clean. Next in MM2: the segment rows (flomo's PoseFeatures), then
  the prepared take and the database that holds them.
- Dec 20: MM2, FIFTH PIECE - THE SEGMENT ROWS (7.2, flomo's PoseFeatures): `segmentRowsOfTake` and
  `segmentRowWidth` (6 j + 21: 231 for Geno without fingers). Each joint's local rotation as two axes, carried 0.07 s
  ahead along its step to the next frame and made orthonormal again (joint 0 from the anchor); the root's position
  from the anchor carried ahead (F12 fixed); the root velocity carried ahead and the yaw rate; the toes' positions
  carried ahead, each frame's in its own anchor frame; the toes' velocities (`toeVelocitiesAtFrame` - now the ONE
  definition the feature rows and the segment rows both read, D9), their difference and their speed difference.
  * FOUND: flomo re-normalises its mixed two-axis rotations with the fast inverse square root (math_utils.h:472, the
    Quake approximation, up to 0.18% off), so its axes are not quite unit; the port normalises exactly. Not a bug of
    consequence - flomo's quaternion conversion re-normalises - but it bounds the comparison at 4e-3.
  * Tests: the walk's rows are flomo's at its 125 sampled frames - every joint's rotation by name (4e-3), the root
    velocity (1e-4), yaw rate (1e-3), the toes' lookahead positions and their difference (1e-4) - but the root
    position (F12) and the toe velocities and speed difference (D9); with no lookahead a row is the frame's own pose
    (the plan's "lookahead with n = 0 is the pose", 1e-6). Mutation: the lookahead's weights swapped fails the walk.
  test-motion_matching 73 green (1 skipped), lint clean. Left in MM2: the prepared take and the database that holds
  prepared takes - the merge, the search table of legal rows, a weight change rebuilt bitwise as a fresh build, a
  take prepared in a job equal to one prepared inline.
- Dec 20: MM2, LAST PIECE - THE PREPARED TAKE AND THE DATABASE (7.2):
  * `TakePreparation` {anchor, aim, segment seconds, lookahead} and `prepareTake(gpa, take, roles, preparation)` - a
    pure function, job-ready: poses, anchor, its motion, the head and the toes' velocities in the anchor's frame, the
    segment rows, the skeleton copied; the poses DROPPED. `PreparedTake` holds the rest, and the feature gathering
    (`featureInputsOfFrame`, `writeFeatureRowsOfTake`, `featuresOfTake`) now reads only it - so 7.2's "a change of
    weight or of future times rebuilds the features without touching poses" holds by construction.
  * `Database`: prepared takes of one skeleton (`addTake` refuses another - `error.OtherSkeleton`, the take staying
    the caller's, D15), and `rebuild(features)`: every raw row, the normalisation over all takes, every row
    normalised, and the SEARCH TABLE - the legal rows' normalised features with their (take, frame) - each array
    made before the old is freed, so a failure leaves the database as it was.
  * Tests: the walk and the aiming cut together - each take's raw rows its own features bit for bit, the search table
    exactly the legal frames of each take in order with their normalised rows bit for bit, the walk's first legal
    frame 6, every number finite (rows, search table, segment rows); a weight and future-time change rebuilt bit for
    bit as a fresh build (raw rows, means, spreads, normalised rows, search table - the walk's last legal frame moving
    from 1151 to 1139 with 1.0 s ahead); a take of another skeleton (2FeetJump) refused and the database unchanged.
    Mutations: the search table copying raw rows, and `rebuild` keeping the old settings, each fail their test.
  * "A take prepared in a job equals one prepared inline" MOVES TO MM2v: a job's kernel takes bytes and writes bytes
    (`jobs.zig`), so preparing in a job means a prepared take's serialisation - the drop-to-character path the take
    viewer builds, where it will be tested.
  MM2 DONE (but that test, moved). test-motion_matching 76 green (1 skipped), lint clean. Next: MM2v, the take viewer.
  * FOUND ON REREADING `addTake`: a rebuild that ran out of memory left the take inside the database while the
    caller, told of the error, would free it - a double free, and rows for fewer takes than listed. Now the take is
    handed back on any error and the database stays as it was; tested with std's failing allocator failing the
    rebuild's first allocation (the mutation that keeps the take fails the test's own count, then crashes on the
    double free it predicted). test-motion_matching 77 green.
- Dec 20: MM2 committed and pushed (2c6a38a5, main 11364544 merged: e797fe4a; "merge commit push"). MM2v BEGUN on
  Simon's word ("then start the take viewer"): `examples/motion_matching/` - the page's own folder (section 6), its
  first version the take viewer.
  * Shared files, additions only (posted; Bob viz cleared manifest.json): `src/zimr.zig` exports `motion_matching`
    beside `character_flow`; build.zig's app line (the asset row `walk` - the walk on arrival, read as a drop is);
    `src/web/manifest.json` its catalog entry.
  * The viewer: drops (and Load) read with `readDroppedCapture`, the unit chosen (D14: the file's own, else a 1.8 m
    figure - its highest joint at the first frame - or m / cm / inch / feet) and the up axis (declared or guessed, or
    picked), roles found, the take prepared and added to the database (another skeleton starts it again, D15); a file
    that cannot be a character is listed with its reason. The selected take plays as capsules on its bones (the root a
    ball), the anchor drawn on the floor with its facing, its path a second ahead with the future times marked, the
    aim from the head; a follow camera; a timeline; the roles named; the database's counts. A unit or up-axis change
    reads every take again from its kept capture.
  * Built: the web page (zig-out/standalone/motion_matching.html, 4.5 MB) and the Windows app
    (zig-out/windows/motion_matching.exe, 3.8 MB); smoke test PASS (live bytes 0 -> 0, both sides). Not yet seen: a
    headless gallery shot waits on the leader's OK for the GPU; Simon's eye is the check.
  * Left for MM2v: the take prepared in a job and its test (a prepared take's serialisation, equal to one prepared
    inline); files named on the command line natively (no app reads its command line today - engine surface); the
    capsule figure lifted beside `z.drawCapsule` once a second page draws one (today it lives in the viewer).
  * SEEN (the leader's OK for the GPU, posted): the gallery shot and two full frames, headless on Vulkan, 0 validation
    errors. The walk stands upright at its 1.8 m, the anchor disc under its feet; from the side its toes, the
    anchor's arrow and the aim from the head all point one way. The future-time spheres sit within a few centimetres
    of the anchor - TRUE OF THE TAKE, measured on the BVH itself: over its 20 s the hips stay inside a box about
    0.5 m across, moving 7.8 cm in the 0.8 s after 2 s and 5.8 cm after 5 s (34 cm at most, after 4 s).
  * FOUND ON SCREEN, fixed: the panel was 380 px of a fixed font, its long lines cut at its edge; it is now sized to
    the viewport (`scaleToViewport`, the house rule) and wraps them. And `ui.Ui.button` shows its whole label -
    "view##0" on screen - since `visibleLabelPart` (Dear ImGui's `##` rule) reaches combos and rows but not buttons:
    each take's button now gets its own id with `pushIdInt`. The button's gap is an engine note, not fixed here (ui.zig
    is shared).
    Rebuilt: web 335/335, smoke PASS (live bytes 0 -> 0), Windows 218/218.
- Dec 20: MM2v committed and pushed (f803bb99, main 44ff3397 merged: 89fd9f48, landed in main by the leader; "merge
  commit push, then continue with the job path"). THE JOB PATH (D2, one take a job), on Simon's word:
  * `motion_matching.readDrop(gpa, bytes, choices) -> DropReading`: a drop's bytes read as a character - the capture
    read, the unit and up axis chosen (D14's `UnitChoice`, `UpChoice` and the 1.8 m figure, moved from the viewer),
    the roles found, the take made and prepared - or the reason it is refused: unreadable (the reader's error and
    line), a role missing or out of its leg's chain, or TOO SHORT (a new reason: fewer than `min_drop_frames` = 2, the
    motion being a difference between frames; one frame would have indexed past the take in a worker). The height for
    `auto` now runs forward kinematics on the first frame only (the viewer posed every frame to read one).
  * Its BYTES: `writeDropReading` / `readDropReading`, one reflective writer and reader over the reading's types -
    every field in declared order, numbers little-endian in their own width (`usize` as 64 bits, so wasm32 and native
    agree), an enum's value and a union's tag in 32 bits, slices as a length then elements, the numeric arrays in one
    copy. A kind of value it does not know is a compile error, so a field the reading gains is written or the build
    says why not. Reading refuses bytes cut short, running on, or of another kind (`error.MalformedDropReading`),
    freeing whatever it had read; a length is checked against the bytes left before it sizes an allocation.
  * The job: `examples/motion_matching/kernels.zig`, `readDropJob` - `readDrop` then `writeDropReading`; the header an
    extern struct of the two choices; `max_input` 64 MB + the header, `max_output` 64 MB (a 4-minute take at 60 fps is
    about 34 MB). The kernel wasm builds with zero imports: the job reaches only pure code.
  * The page: each drop - the walk on arrival too - goes to a job; the page keeps its own copy of the bytes (a unit
    or up-axis change submits them again; the plan's "bytes freed once prepared" gives way to the selector), collects
    readings in the order they land, adds a character to the database (another skeleton starts it again, D15) and
    notes a refusal with its reason. "reading N file(s), in jobs..." while any is out.
  * TESTS. test-motion_matching 82 green (1 skipped): the walk read at `auto` stands 1.8 m at its first frame; read in
    cm it is `testWalkTake` and its prepared take `prepareTake`'s, bit for bit; a character and each refusal written
    and read back are themselves, bit for bit (compared field by field, named one by one - not walked as the
    serialisation walks them); 35 cuts, a byte too many and another magic refused with nothing leaked; a two-frame
    take prepares finite, a one-frame one is too short. NEW STEP test-motion-matching-job (build.zig, after
    test-zimrnum-fit; the kernel wasm's modules plus the tests' assets): MM2v's test - the page's walk read and
    prepared in a job (a thread natively) is the walk read inline, byte for byte; the unit asked of the job is the one
    it reads in; a file that is no capture comes back refused. 3 green.
  * Mutations, each failing its test by name: the first number of every array read back corrupted (round trip), the
    unit choice ignored (centimetres), bytes running on accepted (refusals), a half-read struct not freed (2037
    allocations leaked); the kernel ignoring the header's unit (the job's unit test).
  * FOUND: the walk renamed headless ("Head" to "Hood") still read as a character - its `HeadEnd` joint answers the
    role search's "head" names; the test renames both.
  * Built: web 339/339 (the kernel wasm in it), smoke PASS (live bytes 0 -> 0), Windows 218/218. Seen headless on
    Vulkan (the leader's standing OK for short runs): at frame 2 "reading 1 file(s), in jobs..." over an empty floor,
    by 2 s the walk on screen - the same pose and database as read inline before (1200 frames, 1146 searchable, 34
    numbers a row); 0 validation errors.
  * Left for MM2v: files named on the command line natively (engine surface); the capsule figure lifted beside
    `z.drawCapsule` once a second page draws one. Next stage: MM3, the search.
- Dec 20: the job path committed and pushed (955fa57c, main dbd4f1d8 merged: 34baa94a, in main by the leader;
  "Commit, push, continue"). Checked on the merge, main having changed codecs.zig: test-codecs as well (rule 6),
  362/362. Pushed at 21:21, before the night's 21:30.
- Dec 20, night (nothing built or run after 21:30 - the fifteenth night holds the laptop): MM3 BEGUN, WRITTEN BUT NOT
  YET COMPILED. The search's two engines exist since MM1 (zimrnum's L19: `nearestRow`, the brute force with its early
  exit; `BallTree(K)`, Simon's tree, the brute force's answer to the bit); MM3 joins them to the database:
  * `SearchTree` = `zn.BallTree(64)` (E4: Simon's K); `SearchIndex` - the tree over the search table and the heap its
    searches borrow, so a search allocates nothing - built in `Database.rebuild` with the table, before anything old
    is freed (a failure leaves the database as it was), null while no frame is legal; freed with the rows.
  * `Database.search(query, .{ .method = .brute_force | .tree, .row_budget })`: the legal frame nearest a normalised
    query - `SearchResult` {search_row, take_frame, squared_distance, rows_read} - or null with no legal frame; the
    query's width and finiteness asserted. One search at a time (the heap is the database's).
  * The tree is built on the page's thread at each landing for now; the plan's 7.2 puts it in a job, at MM6.
  * Tests written: M-G4 on the walk and the aiming cut - every legal row searched with no noise (each finds itself
    or an identical earlier row, at 0), then noise of 0.1, 1 and 3 kind-spreads: the tree's row, frame and squared
    distance the brute force's, to the bit; a feature change (FutureVel weighted) rebuilds the tree at the new width
    and it still answers as the brute force; a budget of 64 rows read is kept to within a node's 64 more, never
    nearer than exact; a database of a two-frame take (no legal frame) answers null by both; a rebuild failing at
    each of its allocations in turn (FailingAllocator) leaves the width, the search table and a search's answer as
    they were, until one goes through. MEASUREMENT (`-Dtest-report`): a thousand noisy queries by each method on the
    fixture and on every Geno take of the assets (walk, run, both dances, the fall and get-up) - us a search, rows
    read, the tree's speed-up and build time - and the two agreeing on every query.
  * FIRST THING ONCE THE NIGHT ENDS: lint-fix and lint, test-motion_matching, the page's builds; then mutations -
    the tree answering its first row read (M-G4), `rebuild` keeping the old tree (the feature change), the index not
    freed (a leak), the budget ignored - each must fail its test by name; then the timing table.
- Dec 21, morning (the fifteenth night ended at 07:02 by its logs; posted): MM3 COMPILED AND GREEN. One lint finding
  (`constructor-in-view`: a `.init(17)` passed straight into a call, now a typed `zn.Rng` first); everything else built
  and passed on its first run. test-motion_matching 87 green (2 skipped: the old one, and the timing table without
  `-Dtest-report`); test-motion-matching-job 3; the page's web build, smoke test (live bytes 0 -> 0) and Windows build
  green - the page builds the tree at each landing.
  * Mutations, each failing its test by name: exact tree searches stopped after the first node (M-G4: expected row 0,
    found 1081; the feature change; the budget); `rebuild` keeping the old tree (the feature change: expected width 40,
    found 34; M-G4, the second take's rows not in the first take's tree); the tree never freed (leaked allocations);
    the budget ignored (the budget test).
  * M-G4 MEASURED (`-Dtest-report`, ReleaseFast): a thousand queries a noise level - table rows with noise of 0.1, 0.3
    and 1 kind-spread - searched by the brute force through the database and by trees of K = 8, 16, 32 and 64; EVERY
    TREE ANSWERED EVERY QUERY AS THE BRUTE FORCE (12,000 queries a table). Times a search, and the tree's speed-up:
        walk + aiming cut, 1,452 rows of 34   noise 0.1: brute 5.4 us; K=8 4.64x, 16 4.21x, 32 2.64x, 64 2.39x
                                              noise 0.3: brute 6.3 us; K=8 2.98x, 16 2.52x, 32 1.84x, 64 1.73x
                                              noise 1.0: brute 8.5 us; K=8 1.16x, 16 1.27x, 32 1.20x, 64 1.29x
        every Geno take of the assets         noise 0.1: brute 18.1 us; K=8 2.34x, 16 2.33x, 32 1.75x, 64 1.39x
        (walk, run, two dances, the fall      noise 0.3: brute 20.5 us; K=8 1.36x, 16 1.34x, 32 1.10x, 64 0.90x
        and get-up), 6,210 rows of 34         noise 1.0: brute 38.1 us; K=8 1.35x, 16 1.17x, 32 1.19x, 64 1.21x
    Trees built in 1-1.5 ms (1,452 rows) and 9-15 ms (6,210 rows). On our tables the small node wins: K = 8 reads the
    fewest rows and is the fastest, or within a few percent of it, at every noise. K = 64 was Simon's choice for
    flomo's benchmark - 800,000 points of 20 numbers - a scale our tables do not reach; the database keeps 64 until
    Simon decides (the plan's E4). The brute force itself stays well under the phone's millisecond (M-G3) at these
    sizes: 5-38 us on the laptop. The noise of real queries is MM4's to measure: M-G4 also asks every query of its
    course.
- Dec 21: D18 DECIDED and applied (Simon: "Yes do both"): `search_tree_children` = 8. Green again: test-motion_matching
  87 (2 skipped), the job test 3, the page's web build, smoke test (live bytes 0 -> 0) and Windows build. The timing
  table once more (ReleaseFast), the database's tree now K = 8: near the table 4.2x the brute force on the fixture and
  2.2x on every Geno take (K = 64: 2.3x and 1.4x); a third of a spread off, 2.6x and 1.7x (1.6x and 1.2x); far, 1.6x
  and 1.2x. MM3 DONE: committed with main merged on Simon's word. Next: MM4, the controller, headless.
- Dec 21: MM4 - THE CONTROLLER, HEADLESS (flomo's `ControlledCharacterUpdate`, steps 1 to 8 and 12; the plan's 7.3
  and 7.7). `Controller` in `src/motion_matching.zig`: `init` for a database's skeleton, `startAt` (a take's frame,
  one cursor at full weight), `step(database, input, dt)` in flomo's order in one function - the virtual control
  (F2: one acceleration, 5.92), the early search (a big change of the stick, a 0.2 s cooldown, the stick sampled
  every 15 ms), the mode (motion matching every 0.23 s, a random switch every 0.41 s, or PLAYBACK, a new mode: the
  take as it is, cut to its next stretch at each segment's end - M-G1's exact playback), the cursors (at most 10,
  zm's `DoubleSpring` for their weights: flomo's damping, the exponential exact where flomo approximates it), the
  sampling and blend (two-axis rotations lerped and made orthonormal exactly), the blend mode (basic, or lookahead
  dragging), the root motion, the forward kinematics in the world, the anchor's history (10 ms, 0.5 s, on the
  controller's own clock - F1). `queryInputs` gathers the query into the one `FeatureInputs` (7.1): toes and head
  from the pose before IK, toe velocities from the rows (F3), the past from the history, the trajectory planned at
  the one acceleration, the aim planned from the pose's own at half a turn in half a second. `aimDirection`'s rule
  lifted into `aimOfPose`, which the take's frames and the controller's pose share.
  * Three findings, F13 and F14 fixed (D9), F15 open - section 2.10. And one change: a cursor faded to nothing is let
    go and the shares taken again over the rest, so that they always sum to 1 (flomo kept the shares from before).
  * TESTS (test-motion_matching 92 green, 2 skipped): exact playback of the walk, two seconds from three starts across
    six cuts - with fixed bones its joints within 1.7e-6 m, the anchor exact, the yaw exact; with the bones as
    captured, each joint within its chain's own changes of length (2.7 mm at most) - M-G1; the query gathered while
    playing back is the row's own (toes, toe velocities, head, past; fixed bones, to 1e-4) - M-G1; the cursors'
    shares sum to 1 at every step of a random tour that blends three at once; a scripted course (ahead, right, a
    stop, back-left while aiming right) played twice, bit for bit, searching more than 20 times and moving more than a
    metre; dragging holds steady motion exactly toward a target the lookahead ahead, and leaves 2-7 % of a jump after
    three times the lookahead and a frame (F14).
  * Mutations, each failing its test by name: the root's motion sampled after moving on (playback, query); flomo's
    drag share (the drag); the quicker weights shared over the slower total (the shares); the history answering with
    its newest sample, the toes not turned into the anchor's frame, the toe-velocity column misread (the query).
  * Left for MM4 by the plan: none of its four tests; 7.7's jitter measurement on a real take (with MM8's measures).
    The page (MM6) is next by D17's order - the controller steered by keys, a gamepad and the phone's sticks.

- Dec 21: THE TREE COMPARED WITH RBMM's (Simon's later ball tree, for Unreal; "Are all differences justified?").
  Measured outside the tree, by a scratch program holding L19 as it stands with each of RBMM's choices as a switch, on
  3,284 queries the controller itself made - 12 minutes at 60 steps a second, the stick changing every 0.4 to 2.5 s,
  0 to 4.5 m/s - over 9,384 rows (zimr's four walks and runs) and 121,698 rows (eight of flomo's takes, 60 fps).
  * M-G4 ON THE CONTROLLER's OWN QUERIES: every answer the brute force's, at 33 us against 38 (9,384 rows) and 158 us
    against 446 (121,698): 1.1x and 2.8x (2.5x in a second run). Its queries lie far from the table, as the noise of 1
    does above, not that of 0.1. The gate's own course is still MM8's.
  * OURS TO CHANGE (APPLIED later that day, D19): the clusters a node is cut into, `rows / K` rounded UP as RBMM's, not
    down as flomo's. The same rows read through 6-8 % fewer nodes, 7-8 % less time at both sizes.
  * MISSING FROM OURS: rows left out of one search (RBMM's exclusion ranges, the general form of F8's switch), and at
    which row the winner was read - the median 2,161 of 4,908 on the large table. A budget of 8,000 rows is exact
    99.3 % of the time there, one of 4,000 82 %, the distance then 3 % above the least on average.
  * KEPT, measured: 20 rounds of 2-means (4 rounds read 5-10 % more rows, 6-15 % slower; the build 484 ms becomes 217);
    K = 8 (16 is 1-5 % slower); the `break` at the first ball out of reach (draining the heap costs 2-4 %); equal rows
    halved by position (8,000 of them: 895 nodes in 4 ms, against 7,985 in 0.9 s); the eight-lane sum (a scalar one
    makes a search 1.4-1.6x slower); the rounding allowance (rows along one slanted line of 34 numbers, queries midway
    between neighbours: without it 41 of 19,995 answer another row, 0.0013 % farther at worst; it costs about 2 %).
  * WORTH LITTLE: the radius stored, not its square (1 %); flat child arrays (nothing at 9,384 rows, about 4 % at
    121,698); the lent heap's struct held in a local (3 %).
  * A first reading had every variant 5 % faster than ours: the baseline ran first in each round. The figures above
    are from identical code entered several times and the order turned each round (it then agrees to 1.5 %).
  * FOR MM6: `rebuild` takes 0.5 s at 121,698 rows, nearly all of it the tree, and `addTake` rebuilds at each take - a
    drop of many files must add them all, then build once, in a job.
- Dec 21: D19 APPLIED (Simon: "Push and continue. I agree with you for the decisions"), MM4 committed and pushed first
  (3ead22d9).
  * The tree: `@divCeil` in `BallTree`, with `expectBallTreeSound` holding every node to what a search relies on. On
    the comparison's own queries, 330 nodes a search become 305 and 989 become 926; 33.4 us become 31.1 and 157.7
    become 145.3. Every answer the brute force's.
  * The bones (F15): `takeWithRoles` fixes them, `takeAsCaptured` keeps flomo's reading for the tests against its
    numbers. M-G1's playback no longer needs its allowance for the bones' stretch.
- Dec 21: MM6 - THE PAGE, BEGUN WITH WHAT ITS CHARACTER MOVES BY. The 20 s of walk the viewer arrived with could not be
  steered by: a stick at rest or off its one heading found nothing near it.
  * THE STARTER SET (D3): four cuts of LAFAN1 on Geno - strolling, walking, jogging, running; 3 minutes, 5,400 frames,
    1.65 MB in `assets/mocap/lafan1/starter/`, whose README has the commands and the measurements. `bvh-trim` gained
    `--every=<n>` (30 fps is followed as well as 60, on half the bytes) and `--root-positions-only`, and stores a
    channel that never moves once. Each cut against its capture, frame for frame by a scratch program: its farthest
    joint 0.000000 m off, against 0.06 to 0.19 m for the frame after.
  * CHOSEN BY A COURSE, headless, six seeds: stroll, walk, jog, run and strafe, with stops. With the anchor the page
    ended on (F21), the error of the velocity is 11, 23, 30, 45 and 55 % of what was asked; the direction is within 2 to
    3 degrees (16 strafing), the feet 5 to 6 degrees from the way it goes (9 strafing), and a stop leaves 0.03 to
    0.04 m/s. It jogs at 0.71 of the speed asked and runs at 0.55: the set's fast end holds few seconds. Its score,
    0.496, lies near both whole captures' (0.477, 491 s) and ahead of the walk's alone (0.612, 257 s).
  * NO AIMING TAKE, a departure from D3's "walk, run and aim" for Simon to see: with one, strafing's error falls from
    46 % to 41-43 %, and the character holds a rifle through 15 to 40 % of ordinary walking - no feature sees the arms.
  * THE STICK's FULL SPEED (D14): `Database.movingSpeed(share)`, the speed that share of the moving frames (over
    0.3 m/s) do not pass; at 0.95 the set says 2.7 m/s. Frames that stand are left out, or a take that stands for a
    minute would be a slower one.
  * THE AIM RULE: with no aim asked, Geno walked backwards at some headings, since the takes hold such steps. The page
    reads its takes with their aim along the hips' forward, and asks the character to face the way it goes unless the
    aim stick points elsewhere; the aim's weight stays flomo's 0.6.
  * EIGHT FINDINGS on the way, F16 to F23 (section 2.10): F16, Simon's LiXin captures, waits for the dropped files; the
    others are fixed, F22 in part, each with a test seen red by its mutation but F23's, which is the browser's side. F17
    and F18 needed a second skeleton: `walk1_subject5_cut.bvh`, 8 frames of LAFAN1's own, joins the fixtures.
  * THE LARGEST FILE the page reads is 128 MiB, no longer 64: 47 of flomo's 77 captures are over 64, none over 128
    (aiming2_subject3, 107 MB, 18,343 frames).
- Dec 21: MM6 - THE PAGE STEERS. `examples/motion_matching` is MM2v's viewer grown, no second program: two views of one
  database, STEER and TAKES.
  * HANDS: the left stick asks for a velocity, the right one for a way to face - a gamepad's; the keys' (W A S D for
    half the stick, all of it with Shift, and the arrows); or the two drawn on the glass, for thumbs or a mouse. They
    add up to no more than one stick, past a dead zone; `steering.zig` has these rules, each with its test. With the aim
    left alone it faces the way it goes. A finger that lands on no stick and not on the panel turns the camera, two come
    nearer.
  * THE GROUND and the camera go along with the character, and each capsule casts a flat shadow along the light the
    shader shades with: it shows whether a foot is down.
  * A DROP: read and prepared in a job, two at a time, landed in the list's order a step a frame (F22). The user's first
    take replaces the starters, and one of another skeleton the rest (D15). Once every file has landed the tree is built
    in a job of its own (`kernels.buildTreeJob`; `Database.tree_builder`): until it comes a search reads every row and
    answers the same, and the tree of an earlier table is not taken (`Database.installTree`).
  * M-G3's FIRST MEASUREMENT, in the laptop's Chrome. run1_subject2, 81.7 MB and 14,269 frames: steerable 1.8 to 2.1 s
    after the drop, the page's longest frame 41 to 65 ms. With walk1_subject1 dropped beside it, 171 MB in all: the
    first steerable after 1.7 s, the second in the database after 2.0.
  * RUN: `check.script` headless on Vulkan, 1,417 frames, no line failed and no validation message, its ten pictures
    looked at one by one; the gallery's shot of it, a row of `gallery_shot_recipes`. In Chrome at 1100 x 760; and with
    real touches at a phone's size, upright and on its side - 812 x 375 and the smallest, 568 x 320 - where the panel
    begins with its texts folded so that both sticks keep their corners. A file that is empty or over the limit is
    refused by its name. Web 347/347, Windows 223/223, the smoke test 330/330.
  * SEEN AND LEFT: the feet slide, which is MM5's; and a run asked for at 2.7 m/s comes at 1.6 to 1.7, since the set
    holds few seconds of running.
- Dec 21: D20 DECIDED (Simon: "We dont want to do any lixin captures ever. We should use lafan for mm tests"). F16 is
  closed and its list of work taken out; no LiXin file is in the tree. MM6 goes on with section 7.4's panels. Of the
  motion matching tests that read a capture, one does not read LAFAN1: "a take of another skeleton is refused" reads
  2FeetJump. TO DO FIRST, once the night is over and tests may run: that test on LAFAN1's own skeleton, a fixture
  already (`own_skeleton_bvh`).
- Dec 22: MM5 - THE FEET, and the anchor's pull. The leader's order after the night, which passes on Simon's goal of a
  character controlled by different techniques, in physics or not: the leader takes MM10 in geno_lab, this session the
  pull it needs, then the feet before the panels.
  * D20's test first: another skeleton refused is LAFAN1's own now, beside Geno's walk. No motion matching test reads
    anything but LAFAN1.
  * `Controller.pullAnchor(.{ .position, .yaw, .share, .toes })`: the anchor, the pose and the history go along as one
    rigid move, so the next query finds the toes, the head and the past where they were. What the player asks stays in
    the world. The virtual toes stay too by default - a planted foot does not slide under a pull, its leg takes it up -
    or go along (the leader's wish): after a shove of half a metre, the legs would reach back for toes left behind.
  * THE VIRTUAL TOES (`moveVirtualToes`, flomo's steps 9 to 11, in one function so that its rules can be tested by
    hand) and the leg IK of MM1 toward them. As flomo's but for: the free place is dragged by F14's share; the IK runs
    in the anchor's frame before the pose is put in the world, since `solveLegIk` poses the skeleton from its root; a
    toe's catching up ends exactly on its free place. `Controller.toes_before_ik` is what the query reads.
  * MEASURED on the page's starter takes, half a minute of steering with turns and stops. A toe that stands in the
    takes goes 0.018 m/s over the floor there, 0.177 in the blend, and 0.026 with the leg IK. 9 times a toe was left
    behind and had to catch up, which slides (MM9's list has what to do). A take played back keeps its toes to 0.5 mm,
    9 mm at most.
  * TRIED AND LEFT AS FLOMO'S: hurrying a toe toward its place ahead in the world, not from the anchor - the same slide
    to the third decimal; no correction of the speeds' difference - a planted toe the same, one in the air 0.148 m/s
    faster than its take against 0.128.
  * F24 found and fixed. The page has the feet on, and a checkbox to see it without.
- Dec 22: THE PAGE IN THE README (Simon: "Put motion matching demo in the readme with a paragraph explaining it"),
  after "Motion capture on a robot". Its box on a phone is 347 x 195 pixels, and there the panel hid the character and
  both sticks: under 300 pixels of height it waits behind a button now (`hasRoomForPanel`, `drawPanelButton`), and the
  file picker that lies over Load goes with it. Seen in the box: a finger on the left stick walks the character. Met on
  the way and fixed: two of the UI's functions had never compiled, since nobody had called them -
  `alignTextToFramePadding` and `setScrollFromPosY`, a test each.
- Dec 22: what makes the system better, beyond the port's own stages, is planned in `motion_matching_better_plan.md`, a
  draft whose decisions, D21 on, are Simon's to take.
