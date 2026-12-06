# robotgpu - the SuperMimic foundation - the plan, v4 (Nov 22, 2026)

STATUS: FINAL, THE OFFICIAL VERSION (Simon, Nov 22: "agree. Make this plan the official version, but don't start work
on it yet"). Every decision is settled (section 10). Nothing in section 5 starts before Simon's go.

v3 (Nov 6 - Nov 22) is archived in `src/notes/archive/robotgpu_plan_v3.md`, v2 and v1 beside it. The tracking plan,
`rl_track_plan.md` (v6, Nov 2), and its journal are archived there too (V1): since Nov 6 this plan has been the
tracker's as well as its simulator's. This version summarises v3 (section 1), keeps what is in force (section 2), says
where the work stands (section 4), and is precise about what remains (section 5): the SuperMimic foundation finished
and checked against BlinkMimic's own curve, then our ideas on top of it, one at a time.

v3's names - its C1-C19 (the night's components), O1-O7, H1-H8, I1-I26, X1-X10, L1-L5, W1-W6 and 4j's S1-S4 - are
history, cited as "v3's I5". The names in force are 4q's - C1-C9 (the choices), S0-S9 (the foundation's items), T1-T9
(ours on top), B1-B6 (the brainstorm's) - with S4's D1-D4, and this version's T10, T11 and V1-V4 (section 10).

## 0. The goal

THE GOAL (Simon, Nov 15): beat SuperMimic - from a couple of minutes of motion capture, not its hours - on training
time, tracking quality, robustness, and a fluid return from very large perturbations: where SuperMimic's episode ends,
pushed hard or fallen, ours finds its way back to where the reference has got to. Our minute is a dance, a get-up, a
walk and a run, also played mirrored and at 0.8 and 1.2 times its speed.

THE WAY (Simon, Nov 20): SuperMimic first, as BlinkMimic's PRESET[main] runs in XMimic - THE FOUNDATION - checked
against BlinkMimic's logs iteration for iteration (section 4's bar); then our ideas on top, each a "+X" run kept only
when both its seeds beat both of the foundation's (C6).

AFTER IT (the tracking plan's GT4 and GT5): the tracker trained in the browser, and the result shown as one page.

THE SCOREBOARD, at equal minutes, on the original clips (the variants are trained on, never judged), judged by the CPU
twin with the weights the device trained:
  (a) the active minutes to SuperMimic's success: every judged clip completed and their mean normalised return 0.82 or
      more, held for three judgements in a row (4 replicas a clip). Across our two GPUs it is read in iterations; in
      minutes only between runs on the same GPU, which each run's console names (V4);
  (b) the tracking error's mean and 90th percentile, and BlinkMimic's quality columns;
  (c) the return rate under pushes of 1 to 5 m/s;
  (d) the return rate and time from starts in trouble;
  (e) the action rate and the root's jerk during the returns.

THE GATES, kept from v3:
  G1 the CPU twin equals robot.zig, and the CPU fleet, bit for bit wherever both have the feature;
  G2 the device equals its twin within each array's bar - on lavapipe, on both RTXs (the 5070, the 5060 Laptop GPU),
     on WebGPU;
  G3 parity with MuJoCo where robot.zig lacks the feature, against real MuJoCo's fixtures;
  G4 the throughput measured;
  G5 THE TRACKER TRAINS ON IT;
  G6 every row of v1's parity table done or declined with a reason.
G1-G4 and G6 hold for everything built (section 1). G5 is this plan's question, and it is still open.

## 1. v3, summarised

v3 set out to build THE NIGHT: one training run on the RTX, with every idea on and everything on the device. It built
that piece by piece (Nov 6-19) and ran it: the dry run (Nov 19), then the three hours (Nov 20). Nothing in it learned
to track, and on Nov 20 it turned to building SuperMimic's own recipe first (v3's 4q).

WHAT IT BUILT. Every piece was checked: the twin against the CPU fleet bit for bit, the device against the twin within
bars on lavapipe and the RTX, and its WGSL through Tint.
  THE TASK ON THE DEVICE (Nov 6-12).
    - The judgement, defined once in robot.zig and called by the fleet and the kernels: the tracking error, SuperMimic's
      reward whole (`superMimicTrackingOver`, generic over a body storage), the termination, the episode rule
      (`judgeEpisode`) and the effort.
    - The starts: draws by counter, resets, rest on the floor, starts in trouble and pushes, with SuperMimic's start
      curriculum in bins of 1 s.
    - Rotation boxes for Geno's ball joints, which the servo's targets are clamped into.
  ACTING ON THE DEVICE.
    - The policy's inputs, the kit's layers over rows, exploration by counter, the decision filter and the applied
      action, all as one call (`Sim.actWithKit`).
    - The closed loop, twin and kit against the trainer and fleet, bit for bit over 60 decisions.
  RECORDS AND THE TRAINER ON THE DEVICE (Nov 13-17).
    - The replay's ring and its books, from the device's own counters.
    - `geno_trainer` and its run folder: run.zon, log.csv, time.csv, kernel_times.csv, judge.csv, status.zon,
      checkpoints and resume.
    - A round fed by the device equals one fed by the host within 7.78 epsilons.
  THE LEARNERS' PARTS (Nov 13-20).
    - The physics teacher (lookaheads, knots, `PlanFollowing`), its labels, and the gate.
    - The variants: baked mirrored clips, with Geno made symmetric, and the speeds.
    - Pushes by rule.
    - The skip model (two heads, skip batches, consistency) and the planners through it.
    - Muon, and the root target.
    - SuperMimic's success in the judge, and the policy's slow average.
    - Running input moments.
    - The blocked product, and the two-pass statistics (a round's statistics from 49.6 s to 0.79 s).
    - The teacher on the device.
  THE LAB AND THE CHECKS.
    - `geno_lab` follows the newest policy; `geno_trainer --report=` sets runs side by side; the tripwires
      (`lab.Tripwire`) stop a run that cannot learn.
    - vk-host-test runs as test blocks over a coverage ledger: 61 of 61 robotgpu kernels have been dispatched on the
      device. Every kernel is in a program, and every entry point is scanned.

WHAT IT MEASURED.
  SPEED: 8,436 world-decisions a second at 1,024 worlds on the RTX, with `newton_solve` 85-90% of the physics. Training
    then ran at 1-2% of the f32 peak, measured before the blocked products.
  LEARNING, THE THREE HOURS (Nov 20; 13 minutes a run; runs 1-4 of 12). The judged time to a loss: the servo 2.25 s,
    plain SuperTrack 1.29 s, the control 0.88 s and 0.65 s (seed 2), the teacher's labels alone 0.74 s. NO LEARNED
    POLICY BEAT THE SERVO.
    - The world model's error was 60-75% of the no-change model's, against the gate's bar of 25%.
    - Its answer to an action was 1-5% of the physics'.
    - The teacher's plans beat their baseline 2 times in 88.
    Read against BlinkMimic's logs, those 13 minutes were its iterations 55 to 175: too few to show what the recipe can
    do. They were enough to show ours climbing a world model's wrong gradient, with the policy ending worse than the
    servo it started as.

THE FOUNDATION SO FAR (v3's 4q, Nov 20-22). S0 to S3 are built.
  S0 THE TRAINER CHECKS ITS KERNELS AT ITS START. It runs them on the learner's own pipe against the pages' CPU twin,
     15 sequences today, and refuses to start past the bar (1e-5), naming the sequence, the field and its worst value.
  S1 THE WORLD MODEL AS SUPERMIMIC's.
     (a) Its loss in units of each feature's one-step change: the change's running spread over the collected
         transitions, floored by kind at XMimic's floors.
     (b) Its output standardised by the change's running moments.
     (c) Every input column normalised by its running moments (`lat_world_moments`).
     (d) The normed form - 3 x 1,024, linear, layer norm, SiLU, torch's initialisation, the last layer zero - as the
         only form. The tanh form stays only as the skip head's trunk.
     (e) MuonAdam at 4e-4, with Muon's decay 0 and the gradient bounded at 1.
     (f) Its log in its own units: the mean step, the last step and six kinds of feature, beside the bound's share
         (turn 1).
  S2 THE DATA AS XMIMIC's.
     (a) The world model's windows of 8 from any record, the falls' included (turn 2).
     (b) The policy's starts as single records, the last horizon before a fall among them, their goals from the clip's
         tables (turn 4).
     (c) The ring in a buffer of its own, the eighth binding (turn 3).
     (d) The warm-up: 256 decisions (turn 2).
  S3 THE ITERATION (turn 5), halved to fit the trainer's 2 GB of activations (C1).
     - 10 decisions collected, then 10 updates of the world model on 1,024 windows of 8 and 2 of the policy on 1,024
       starts of 20 decisions, each rate over the square root of 2.
     - The policy's rate x4 for 1,400 iterations, then a ramp to 1 over 300 (`RateBoost`). Only the bound is built:
       the return trigger is in 5.4.
     - The foundation's recipes (`recipes/foundation/`).
  Turns 1-5 were written on the Windows machine and built there by Simon. Their journal entries are v3's last.

## 2. What is in force

THE PRINCIPLES (v3's P1-P8):
  P1 follow MuJoCo Warp closely;
  P2 understandability: one descriptive vocabulary, the code read like a course;
  P3 one definition of the arithmetic: a kernel calls the CPU's own function, moved to robot.zig where both need it;
  P4 deterministic by construction: no float atomics in state, draws by counter;
  P5 web and native both first-class;
  P6 agnostic to measurement;
  P7 each component checked before the next;
  P8 the diagnostics built with the components.

THE RULE (Simon, Nov 20): THE FOUNDATION IS BLINKMIMIC's PRESET[main] AS XMIMIC RUNS IT; where BlinkMimic says nothing,
the official SuperMimic. Inside the foundation a deviation needs evidence. Everything of ours comes back on top, one
part at a time, as a "+X" run against the foundation's two seeds.

NO OLD BEHAVIOUR (Simon, Nov 21: "we never need backward compatibility: we never tried anything").
  - Each S item's result is THE behaviour, the learner's only form, and what it replaces goes: no option for the old
    way, and no default kept for packages already sent.
  - Options are for our ideas (the "+X"s) and for the method's own constants.
  - Working first try means each piece is checked where it is built.
  - THE ONE EXCEPTION, the foundation's four ablations (V3, Simon, Nov 22): each keeps one option for the form it
    ablates (5.4).

THE DEVIATIONS KEPT INSIDE THE FOUNDATION, each with its reason:
  - The state is the character's features, with no observation history and no sensor noise: a game character reads its
    own state.
  - No domain randomisation.
  - f32 products, where XMimic's are bf16.
  - Our physics, body and clock: 30 Hz decisions over 60 Hz physics, so time is kept in seconds and volume in records
    (C2).

THE CHOICES THAT RAISE OUR ODDS (4q's C1-C9):
  C1 OUR ITERATION IS XMIMIC's, IN RECORDS AND BATCHES: 10 decisions of 1,024 characters, then 5 updates of the world
     model on 2,048 windows of 8 and one of the policy on 2,048 rollouts of 20.
     - Where 2 GB of activations hold only half, both batches are halved, their updates doubled, and each rate divided
       by sqrt(2). This is the first check's form: XMimic's 2,048 rows would need about 680 million floats, past 2^29.
     - Never fewer records an update than XMimic's.
  C2 TIME IN SECONDS, VOLUME IN RECORDS:
     - the horizon 0.67 s (20 decisions);
     - gamma 0.983 and lambda 0.918 a decision;
     - the goal's frames 0.2 s (6);
     - the drift weight 0.75 at two physics steps a decision;
     - the warm-up 262,144 records (256 decisions);
     - the replay 20 s (600 decisions), which holds 60 of our iterations' data where XMimic's holds 400.
  C3 THE MOMENTS BEFORE A FALL ARE IN BOTH NETWORKS' DATA (S2).
  C4 ONE CHANGE OF MEANING AT A TIME: the first check changes the world model, the data and the iteration, and nothing
     the policy is asked; S4 then changes the objective and the action together.
  C5 THE BAR ITERATION FOR ITERATION (section 4), ITS TRIPWIRES AT TWICE ITS MILESTONES' ITERATIONS, SUCCESS AS
     BLINKMIMIC's.
  C6 TWO SEEDS A RUN. A "+X" IS KEPT ONLY WHEN BOTH ITS SEEDS BEAT BOTH OF THE FOUNDATION's, at the same iteration.
  C7 THE KERNELS ARE CHECKED AT EVERY TRAINER START (S0).
  C8 BLINKMIMIC OVER THE OFFICIAL where they differ: Muon's decay 0, the rate 4e-4, and the critic's fit.
  C9 THE SPEED AS THE REFERENCE FOUND IT: Newton's kernels made faster, never its budget cut.

THE CHECKS' RULES (v3's R1-R7):
  R1 seen to fail: a check counts once it has failed on the thing it is for;
  R2 one rule for a gap (`gapInUnits`, `largestGapEpsilons`);
  R3 from one state: the device takes the twin's worlds whole;
  R4 by whole blocks;
  R5 bars from measurements, the devices named;
  R6 a test policy has weights that matter in every layer;
  R7 unchanged means measured: the same printed numbers before and after.

HOW THE WORK GOES ON THE WINDOWS MACHINE (Nov 22):
  - Claude writes the code and checks it with `zig fmt --check`, `zig ast-check` and the built linter. Claude never
    compiles there; Simon builds and runs.
  - Each turn names its own targeted tests. The whole suite and the device test run at a stage's end: the full gate.
  - Every turn shows its new code in the chat, with its file and line, and buttons that open them in Zed.

ONE SETUP FOR BOTH GPUs (V4, Simon, Nov 22: "make sure our setup works on both, without trying too much to optimize
for one of them"):
  - Every recipe fits the smaller device, the 5060's 8 GB: `--layout` before each new recipe.
  - Nothing is tuned for one GPU: one build and one set of sizes, and the same recipes, batch files and checks.
  - The start check (S0) runs on whichever device a run starts on.
  - Runs compare by iteration (V2); minutes only between runs on the same GPU.

## 3. What exists, and where

  the simulator                 robotgpu.zig (its opening map; sections by banner), robotgpu_program.zig (programs)
  its host                      robotgpu_host.zig: `Sim`, submit-then-collect readbacks, `recordMomentsFrom`
  the CPU fleet and the task    robot_track.zig: `Fleet`, `Task`, the tracking errors and rewards, the replay and its
                                books (`Replay.Books`: `sampleWindowStarting`, `sampleStart`, `framesLeftAt`)
  the shared arithmetic         robot.zig: the physics, the servo, the judgement (`superMimicTrackingOver`), the
                                features (`LocalLayout`, `LocalFeatureKind`), `RecordMoment`
  the learner's kit             robot_latent_kit.zig: `LatentKit`, `Resident(M)` (its tables and the ring),
                                `RecordRing`, `DeviceStats` (the device's numbers, read back every round),
                                `KernelCheck(M)` (the device test's and the trainer's start check)
  the learner                   robot_track_resident.zig: `Resident`, the trainer's loop - its windows and starts, the
                                warm-up, the rate boost (`RateBoost`), the critic, the teacher and the planners
  the kernels                   gpu/zn_mlp.zig, listed in gpu/zn_mlp_kernels.zig. Their sizes:
                                - zn_mlp_sizes.zig: the pages, a ring of 2^20 floats;
                                - zn_mlp_sizes_trainer.zig: 2^29 floats of activations, a ring of 5 x 2^26;
                                - zn_mlp_sizes_trainer_portable.zig: a ring of 2^25.
  the layout's checks           kit_mlp.zig: `KitLayout`, `reserveRing`, `checkFitsKit` (`KitRingTooSmall`)
  the run's files, shared       robot_lab.zig: the run file (`GenoRun`), `SuperTrackLearner`, the logs
                                (`SuperTrackLog.Line`, whose columns follow `DeviceStats` by reflection), `Tripwire`
  the trainer                   tools/geno_trainer.zig: `--run=<folder>`, `--layout`, `--report=`, `--machine-share=`
  the lab and the recipes       examples/geno_lab. The recipes are in examples/geno_lab/recipes/, the foundation's in
                                foundation/ (01 to 03, README.txt, run_first_check.bat); build.zig embeds them
  the checks                    robotgpu_tests.zig: the twin against robot.zig
                                robot_latent_kit_tests.zig and robot_track_resident_tests.zig: the twin against the
                                fleet (the second holds the lab's and the kit's tests too)
                                gpu_learn_tests.zig: the kit's kernels
                                tools/vk_host_test.zig: the device against the twin
                                the pages: through Tint
  the tutorial                  src/notes/tutorials/robot-mocap-tutorial.html: a section for each turn of the foundation

## 4. Where it stands (Nov 22)

THE BAR. These are BlinkMimic's logs, its seed 0; seeds 1 and 2 are close at every row. Our iteration is its iteration
in records and in the world model's updates (C1).
     iteration  records  W loss  W at step 8  survival  episode  falls  eval return (clips failing)
        100      1.3 M     0.75       1.51       0.64     1.0 s    91%       0.003 (40)
        200      2.3 M     0.41       0.76       0.91     4.2 s    84%       0.004 (40)
        300      3.3 M     0.33       0.60       0.96     9.0 s     6%       0.004 (40)
        500      5.4 M     0.28       0.48       0.99     9.6 s     4%       0.56  (16)
      1,000     10.5 M     0.16       0.28       1.00     9.2 s     6%       0.77   (6)
      1,300     13.6 M     0.15       0.27       1.00     9.6 s     6%       0.83   (1)
  W's losses are in its units, S1 (f)'s: comparable in kind but not to the digit, since our state is the bodies' and its
  is the root's and the joints'. Survival is the imagined survival, after the horizon. Falls are the share of the
  training episodes' ends that are terminations.
  THE MILESTONES:
    - by iteration 300, falls under a tenth of the ends and the imagined survival over 0.95;
    - by 500, the judge's normalised return over 0.5;
    - SUCCESS by about 1,500.
  A BAR, NOT A LAW: missing it by twice the iterations says the foundation is not yet SuperMimic's; missing it by a
  fifth says little.
  OUR ITERATION IN THE LOG: log.csv's `world_updates` divided by the recipe's `world_updates` (10 in the halved form).

THE FIRST CHECK: S1-S3 under plain SuperTrack's objective and action (C4). It is `recipes/foundation/`: three runs by
`run_first_check.bat` - 01, 02 (seed 2), and 03 (the three hours' run 2 on today's code) - each to iteration 200
(`stop_after_training_rounds = 200`, half an hour at most), judged once at its end.
  ITS FIRST START (Nov 22) passed the kernels' check, then stopped at round 7 on a false tripwire inside the warm-up.
  Fixed: the tripwires now read nothing while the learner warms up.
  THE HAND RUN AFTER THE FIX was run from PowerShell, so with Vulkan's validation on and half the machine. It resumed
  at round 7, and Simon pasted it up to round 79, which is iteration 47.
    THE START CHECK: 15 sequences, the largest gap 3.22e-6 (the bar 1e-5).
    THE WARM-UP: rounds 8 to 32. The ring is not in the state file, so a resumed run warms up again. The servo's time to
      a loss, a running mean still filling, was 2.66 s at round 13 and 1.97 s at the warm-up's end.
    THE WORLD MODEL IN ITS UNITS (the mean step).
      - 4.77 at iteration 3, 2.40 at 7, 1.29 at 15, 1.04 at 19 and 0.85 at 27.
      - Then 0.79 to 0.90 up to iteration 47: FLAT FROM ABOUT ITERATION 27.
      - Its step 8 is about 1.5 times its mean step, where BlinkMimic's is 2.0 at iteration 100.
      - In the clips' units: 0.68 at iteration 3 and 0.43 at 15, then 0.44 to 0.49.
      - EVERY UPDATE WAS CLIPPED by the bound of 1.
    THE POLICY WORSE THAN THE SERVO.
      - The training's time to a loss was 1.97 s at the first update and 1.55 s at iteration 47, shorter at every
        reading after the first.
      - Its tracking loss stayed between 0.66 and 1.03, not falling: the three hours' pattern again.
    THE ROUND: about 6 s while training (5.5 to 6.5 s; the device busy 41-46% of it, the world model's updates 1.4 s),
      and 2.4 to 2.9 s while warming up. At that pace 13 minutes reach about iteration 115: the bar's 100 row, but not
      its 200 (V2).
  READ SO FAR: the world model starts on BlinkMimic's road (its 0.75 at iteration 100) and stops at 0.8. The policy
  fails the PASS's second half unless its trend turns by iteration 100.
  THE BATCH FILE's THREE RUNS (Nov 23, on the 5070, half the machine, validation off) - READ IN 5.1: PASSED. The hand
  run's flat world model and declining policy were the start of a dip that both runs climbed out of by iteration 100.

OPEN BESIDE IT:
  I26, THE KIT CHECK's INTERMITTENT FAILURE.
    - The device test's kit check on this machine (Nov 22) left 44 values of `plan_gather`'s blocks wrong in the
      planner's sequence: the worst was -0.2857, against the twin's 1.097. That is a wrong value, where Nov 21's
      lavapipe run lost a write of 0. Every later sequence then read those values.
    - The trainer's start check passed the same day: 15 sequences within 3.22e-6.
    - Cause unknown. The first check's recipes run no planner.
  THE FULL GATE OF TURNS 1-5 has never been reported whole.
    - Turn 1's targeted tests and vk-host-test: 70 of 74, three of the failures stale tests since fixed in the code, not
      yet run again.
    - Turn 3's `zig build test`: one failure, the pages' ring, fixed.
    - The trainer was built for the first check.
  THE SLOW TESTS (Simon's `zig build test-fast -Dslow-tests`, Nov 22): three failures and three noisy passes,
    diagnosed by reading the code. NOTHING IS FIXED YET (Simon: "stop. Take note in the plan of what you wanted to
    fix"). All of them are slow tests, run only under `-Dslow-tests`, so they went stale unseen. Their fix is one small
    turn, on Simon's go:
    (1) "the judge's actor - zero weights ARE the servo, ..." (robot_track_resident_tests.zig:352), failed without
        output.
        CAUSE: since the slow average (v3's I2, Nov 17) the judge's actor plays `host.judged` (`actOnJudgedFleet`,
        robot_track_resident.zig:5476-5509), and `init` seeds it from the first readback (`syncMirror`, :2503). The
        test zeroes only `host.mirror` (:391), so its "zero weights" judgement plays the seeded policy, not the
        servo. Also, its `host.element_count = @max(learner.data.end, ...)` (:383) can narrow the readback below
        `params_end`: turn 3 made `data.end` smaller by moving the ring out. `syncMirror` then keeps the old weights
        (:2986), so "trained ones act" would judge the seeded policy.
        FIX: zero `host.judged`; widen the readback only, `@max(host.element_count, learner.data.end)`.
    (2) "a planning character acts from its own plan, at the step the stamp says" (:1515): the slices differ, the
        actions found about a quarter of those expected.
        CAUSE: every chosen action reaches the character's slot through the action filter (`giveAction`,
        robot_track_resident.zig:3243-3270), at `Options.filter`, 0.25 by default since Nov 11 (commit f8fb3101). The
        test (Oct 31, commit 73b20aa6) compares the slot with the unfiltered policy row plus the plan's correction.
        FIX: filter the expectation as `giveAction` does - the slot's previous action copied before the step, then
        blended at `options.filter` (`robot.filterAction`; a plain copy at a share of 1) - and set `host.applied` to the
        character's slot before `policyRow`, as `computeAction` does (:3095).
    (3) "planning keeps to its frame - one decision per call, the judge sees the policy alone" (:1622), failed without
        output: one of its bare `expect`s after six calls of eight steps (`decisions_made > 0`, or `slots[0] !=
        null`). Which one is not known.
        CAUSE, probably: the pushed character's first decision, or its slot, no longer falls inside those 48 steps.
        Its last check has (2)'s filter problem too.
        FIX: call `act(8, ...)` until a replan has been made while character 0 plans (`decisions_made >= 2`, its slot
        held), at most 30 calls, each still making at most one decision. Then filter the judged step's expectation
        as in (2). Replace the bare `expect`s with checks that print their numbers (`report.failure`), so a failure
        says which one.
    (4) NOISE: robotgpu_tests' "a world made a copy of another steps as its source does" (robotgpu_tests.zig:2223)
        passes but prints "joint_positions[0]: world 1 0.1026532, world 2 0.1538313". Its seen-to-fail half expects
        `error.WorldsDiffer` (:2261), and `expectWorldsIdentical` prints the first difference before it returns that
        error (:2186, :2208). The comment above the call says world 3 where the call compares world 2.
        FIX: a quiet form that returns the first difference (or null), printed only by the helper that fails; the
        test's second half asks the quiet form.
    (5) NOISE: robot_track's "the recovery probe - a nudge survived more often than a hard push; every loss accounted
        for" (robot_track.zig:6383) prints its bands with `std.log.warn` (:6412, :6431). It runs in robot_lab's slow
        tests and in robot_tests' shard 2, which pass.
        FIX: `report.print`, silent unless `-Dtest-report`.
        ALSO FOUND: the servo reads "survived 0.00" at 0 m/s as well as at 1.5, with one push a band. So the check that
        a nudge is survived more often than a hard push holds only as 0 >= 0, and cannot fail as it stands. It needs a
        setup where the servo survives the nudge (more starts, or the clip not lifted), and an assertion that it does.
  TWO GPUs (V4). Simon's runs go on either of two GPUs, indiscriminately: the RTX 5070 that v1-v3 name, and the
    Windows laptop's NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, 7,899 MB device-local, bindings up to 4 GB). The first
    check ran on the 5060, its buffers 4.6 GB of it (58%), and so did Nov 22's device test with I26's failure. The
    earlier results stand as v3 recorded them.

## 5. What remains, in order

THE ORDER:
  5.0 the next five turns, then the first night (Nov 23);
  5.1 the first check, read;
  5.2 S4 in five turns, then the second check;
  5.3 S5 to S9;
  5.4 the foundation's runs, with what they need first;
  5.5 our ideas on top, T1 to T11;
  5.6 the speed, beside them all.
Sizes are in turns: about 20 turns up to the foundation's runs. Each turn ends as turns 1-5 did: its code checked by
hand, the tutorial's section written, the plan's journal entry, and Simon's build of the tests the turn names.

### 5.0 The next five turns, then the first night (Nov 23)

SIMON (Nov 23, with the first check's results): "in a few turns i will want to prepare the first night test, tweaked
so it runs for 12 hours ... Improve the plan for the next 5 turns. I will not test more before then".
WHAT FOLLOWS FROM IT:
  - NO GPU RUN BEFORE THE NIGHT: every line written in the five turns meets the RTX first in the night. So the night
    must survive its own new code: a run that fails or is refused ends alone and the next starts, and the safest,
    most valuable runs go first.
  - THE NIGHT IS THE FOUNDATION AS IT STANDS, RUN LONG: S0-S3 under SuperTrack's objective passed at iteration 200,
    and nothing is known of its curve after. S4 is built in the five turns behind its option, and takes one place in
    the night as a first look; its check stays the second check's (D4: all of S4 at once).
  - "The first night" is this night. night1's ten one-hour runs (section 9) stay superseded.
SIMON (Nov 23, after N2b): "Note that i dont really care about trying many seeds. Having more ablations and testing
the flow offset and plans is more important." WHAT FOLLOWS: one seed a run (C6 relaxed: a difference read against
the judge's standard errors, row by row, not against a second seed); the night's places go to the plans and the flow
offset on the foundation, as a ladder - each run one thing added to another - and to the foundation's own ablations.
S4's first look leaves the night: N3 and N4 come after it.
THE NIGHT (recomposed Nov 23): 12 hours at a full share of the machine, a queue in the order of its numbers:
  1. 01_foundation: the control, to iteration 1,500 - about 70 minutes (2.7 s a round);
  2. 02_plans_flow: + the plans and the flow offset (T3, T4) - the policy's average plus a flow learned from the plans
     that beat it, the flow's mode the label from phase 2 - about 95 minutes by estimate;
  3. 03_plans_labels: + the plans as labels (T3) - alone until the gate or 10 minutes, a tenth after;
  4. 04_plans_lookaheads: + the planners alone - their lookaheads a quarter of W's windows, nothing taught the policy;
  5. 05_plans_flow_model_planner: 2 + the model planner (T2) in danger, from phase 2;
  6. 06_boost_1: the control without the boost;
  7. 07_world_model_first: the control with B12 (`world_alone_updates` = 1,000), until the deadline.
  Each to iteration 1,500 but the last, judged at the bar's rows, its policy kept every 500 iterations, the schedules
  in updates; the queue ends 12 hours after its start. About 9.5 hours for runs 1 to 6 by estimate; run 7 has the rest.
  READ IN THE MORNING: up the ladder, each step against the one below at every row of the bar - 4 against 1 (W's answer
  to an action, from the lookaheads), 3 against 4 (the labels, above all in the dip to iteration 100), 2 against 3 (the
  flow offset), 5 against 2 (the model planner); 6 and 7 against 1 (the boost, the world model first); and the clock
  against the machine's night.
THE FIVE TURNS:
  N1 THE NIGHT's MACHINE. DONE (Nov 23).
    BUILT  - the trainer keeps the computer awake while it trains (`native_os.keepComputerAwake`: ES_CONTINUOUS |
             ES_SYSTEM_REQUIRED, released at its end) - the display still free to turn off and the session to lock;
           - it opts out of Windows' power throttling (`optOutOfPowerThrottling`: its execution speed and its timer
             resolution, the speed alone where the system knows only that);
           - QuickEdit off on its console, the console's mode given back at its end (`turnOffConsoleQuickEdit`);
           - a start line with the date and time and what each of the three did: "geno_trainer: started 2026-11-23
             18:04:11 local - the computer kept awake while it trains, the program out of power throttling, the
             console's QuickEdit off" (`native_os.dateAndTimeNow`: the local time on Windows, UTC elsewhere);
           - `unix_seconds`, the time of day, on every row of log.csv and time.csv;
           - THE SLOW-ROUND WATCH (`lab.SlowRoundWatch`): a training round whose WORKING time (its wall time less the
             share's rests) is past twice the median of the last 50 training rounds' is said on the console with the
             time of day, the device's busy time and the host's wait. Working time rather than the device's: a host
             held for minutes - the first check's 5-minute wait in 03 - leaves the device idle and its time short.
             The first 20 training rounds set the median; a lasting slowdown is said for its first rounds only.
    MOVED  the console's file (console.txt) to N2's queue: the queue is the children's parent and holds their output's
           pipe, so the trainer itself keeps one place to write, its console, and needs no file handle carried through
           every line it says.
    TESTS  the date's arithmetic (1970, a leap day, the year's end, the longest text); the watch on a made series; the
           time log's 13 columns; a lavapipe run of 80 training rounds held 2 s at round 40 by the shell - "round 40
           slow, at 2026-11-23 17:51:24 UTC: 2.1 s of work against the latest rounds' median of 0.1 s"; the new
           Windows declarations against MinGW's headers (win32-abi-check); the Windows trainer built.
  N2 THE NIGHT's QUEUE AND RECIPES, IN TWO TURNS.
  N2a THE QUEUE. DONE (Nov 23).
    BUILT  - `geno_trainer --queue=<folder> --hours=12`: every run folder holding a run.zon, by name, each by a child
             `geno_trainer --run=` with the queue's --machine-share and --report-seconds, its input the null device.
             After each start the verdict (`lab.startVerdict`, from the exit and the status's state after):
             finished / refused / failed of its own (nonfinite, tripwire) -> the next run; stopped -> the queue's end if
             its deadline asked, else the next run; kernels differ (exit 4, new: `TrainerExit.kernels_differ`) -> the
             same run at once with --skip-kernel-check; anything else (exit 2 still training, a crash, a signal, a
             trainer silent 20 minutes) -> the same run after 60 s, 3 times at most (`QueueSettings`);
           - each trainer's two streams read as they come (`Io.File.MultiReader`, as zbuild reads the build), passed
             on in whole lines to the queue's console and appended to the run's console.txt (`RunFile.console`,
             `native_os.AppendingFile`), each start under a line with its date and time; the queue's own log,
             queue.txt, a line per start and end and its outcomes at its end;
           - at the deadline the running trainer's stop file; a trainer still running 15 minutes after is ended. A
             queue started again passes over every run whose status says finished or failed of its own;
           - `say` prints a line of any length (a refusal quoting run.zon's fields was longer than its buffer, and
             printed nothing - the hour check's batch file would have lost it too).
    TESTS  `startVerdict` on twelve cases; the appending file over two openings; on lavapipe, a queue of five runs
           and a folder without a run.zon: finished, refused (its reason in its console), killed mid-run by the shell
           -> started again after 60 s, resumed from round 76 and finished, stopped at the deadline, not reached; the
           queue started again on the same folder: the finished runs passed over, the stopped one resumed from round
           725 and stopped at the new deadline. The Windows trainer and the lab page built.
    WHY NOT A FILE AS THE CHILD's OUTPUT: Zig's spawn on Windows opens a passed file again (a new handle, its write
           position at 0), so the child would write over the file's start, its two streams over each other.
  N2b THE JUDGE BY ITERATION, THE RATES BY UPDATES, THE NIGHT's RECIPES. DONE (Nov 23).
    BUILT  - B8: `lab.JudgeSchedule` (`at_iterations`, default the bar's rows 100 ... 3,000; `every_iterations`,
             default 1,000) and `checkpoint_every_iterations` (default 500) in both learners' controls, in place of
             `judge_minutes` and `checkpoint_minutes`, which go. An iteration is a PPO run's batch, a SuperTrack run's
             round of training. Each judged and kept once at its iteration, a resume included (rounds that only refill
             the replay leave the iteration where it was). judge.csv gained `iteration` beside its `batch` (the log's
             round); log.csv gained `iteration`. Checkpoints named by iteration (`policy_i0000500`,
             `supertrack_state_i0000500`): by minute, the checkpoints of one minute overwrote each other. The lab's
             curve points carry their iteration (`RunCurve.Point.iteration`), and a click shows the checkpoint
             nearest it;
           - B7: `rate_decay_hours` gone, from the learner's options and its saved state (a padding word in its place,
             the state file's version 29); the rates' cosine counts each network's updates alone;
           - the night's recipes, `recipes/first_night/`: 01 and 02 the foundation's two seeds to iteration 3,000, 03
             without the boost, 05 the world model first (`world_alone_updates` = 1,000) with no limit - each
             `rate_decay_updates` = 500,000, judged at the bar's rows and every 1,000, its policy kept every 500, no
             probe (nothing is pushed in training), no limit in hours (the queue's deadline). Slot 04 waits for N5;
           - night1/, three_hours/ and foundation/ removed, with their tests and embeds: never to run again, their
             results in this plan. The first run's recipe takes the new controls.
    TESTS  `JudgeSchedule` (rows, multiples, never 0, a row at 0 refused); the night's recipes read back, each run 1 but
           for its one difference; the curve's iteration; checkpoint names; robot_lab whole; the saved state's resume
           tests; on lavapipe, a run judged at 10, 20, 25, 40, 60 (rows 10 and 25, every 20), its policies kept at
           15, 30, 45, 60, then resumed to 80: no second judgement or checkpoint at 60, kept at 75, judged at 80. The
           Windows trainer, the lab page and the layout check built.
  N2c THE LADDER's RECIPES AND THE DRY RUN. DONE (Nov 23).
    BUILT  - the night recomposed (above): seed 2 gone; 02 to 05 the ladder of the plans and the flow offset, each a
             teacher (32 planners, 16 candidates, a replan every 8), phases (labels until the gate or 10 minutes, a
             tenth after), the flow (256 x 2, on the policy's average, FlowDPG off), the model planner (16 candidates
             over 4 decisions, no skip head) added in turn; every run to 1,500, the last until the deadline. Run 4 has
             no trouble planners: they plan from phase 2, which it has not. The test reads each rung back as the one
             below it plus its one change;
           - `GenoRun.dryRun` and `geno_trainer --dry-run`: the recipe at its smallest (64 characters, or the
             planners; 32 windows; networks 256 wide; 2 rounds of warm-up; 4 candidates a planner, 8 a model plan;
             phases of a second; every phase-2 policy update a label update) for 3 rounds of training, judged at 1 and
             at the end, kept at 2, saved every round, in `<run>/dry_run` made afresh; `--queue --dry-run` runs every
             run's, never started again, its words in `<run>/dry_run_console.txt`, its log `dry_run_queue.txt`;
           - FIXED, A USE AFTER FREE MADE LIVE BY B8: the run's parsed slices (the judge's rows, the probe's speeds)
             were in main's scratch arena, which the training empties every round - the judge read freed rows (the
             lavapipe test of N2b judged right by luck), and the dry run's folder path crashed the trainer. The run and
             the dry run's folder now live in the program's lasting arena;
           - a learner its kernel buffers cannot hold exits 1, refused: it is the run's own, and the queue passed it to
             three restarts a minute apart.
    TESTS  every night recipe's dry run on lavapipe, by the queue: all seven finished. Reached: the warm-up's end, the
           world model's and the policy's updates, the planners and their lookaheads, the labels kept, phase 2, the
           labels' updates (run 3: 2 at iterations 2 and 3), the model planner (run 5: 280 and 400 decisions), the
           judgements, the checkpoint, the saves. NOT REACHED: the flow's learning and its mode as the label - the
           flow's examples are good only once their plan's stretch has settled with its label kept, later than 3
           rounds, and runs 2 and 5 made no policy update in their phase 2.
  N2d THE PHASES BY ITERATION, AND THE NIGHT's FOLDER. DONE (Nov 23; the package sent as first_night.zip).
    BUILD  - THE PHASES BY ITERATION: phase 1's bound, the ramp and the gate's interval in rounds of training, not in
             minutes - so that phase 2 begins at the same iteration on any machine and at any share of one (V2), and a
             dry run holds phase 1 for its first rounds and reaches phase 2 after: its labels, the flow's settled
             examples, the flow's mode. The dry run's rounds as many as that takes (5?);
           - `run_night.bat`: the run folders made from the recipes, the machine's description, every run's dry run
             (stop at a failure), the queue (`--hours=12`), the report, the pack; `pack_results.bat`: queue.txt, every
             console.txt, the small files; the README with the machine's settings (section 7).
    TESTS  the phases' tests by iteration; every night recipe's dry run reaching the flow's learning on lavapipe.
  N5 after N2d: the night (Nov 23-24), started from the package - RUNNING since Nov 23, 17:00; the full gate - DONE
  (Nov 23, its findings in the journal); the report by iteration - DONE (Nov 23). N3 and N4 (S4) after the night; the
  slow rounds in the status and B16 when a turn has room.
  N3 S4.1b, AND THE NIGHT's DIAGNOSTICS. BUILT (Nov 23, two turns), its tests in the first batch.
    BUILD  - S4.1b (5.2): the root imagined in every learner, the reward on the policy's rollouts logged
             (`policy_super_mimic_reward`);
           - B10's column: the world model's own rollout over recorded actions, scored by the reward against what
             happened (`world_super_mimic_reward`);
           - B13's columns: the tilt's error along that rollout, from the `up` feature and from the integrated root's
             rotation, against the recorded `up` (`world_tilt_error_up`, `world_tilt_error_root`).
    CHECKS as S4.1's, in the batch.
  N4 S4.2, THE REWARD's GRADIENT AND THE ACTION RATE, as written (5.2), under `.super_mimic_reward` only; the start
    check's seventeenth sequence, the reward's backward on the device against the twin. SIZE 1.5. S4.2a to S4.2d
    BUILT AND TESTED, the sequence built and charging every term (Nov 23-24); on lavapipe (Nov 24), every one of the
    seventeen sequences within 2.1e-6 of the twin (bar 1e-5).
  N5 THE NIGHT's PACKAGE AND THE FULL GATE. SIZE 1.
           - the S4 first look's recipe if N4 holds, else B12's in its place;
           - the full gate (S4.5's list, without its recipes); the dry run of every night recipe and the queue's test on
             lavapipe;
           - the Windows build; the night's folder sent: the two programs, the recipes, run_night.bat, the README.
  IF THE TURNS RUN LONG: N1, N2 and N5 are the night's own; N3's columns, then N4, move after the night, and B12's run
  takes the S4 first look's place. N2 takes three turns (Nov 23): the night is seven turns from N1, not five - N3
  and N4 the first to move after it if the night is wanted sooner.
  THEN: Simon's night; its reading; S4.3, S4.4 and S4.5 as 5.2 has them, and the second check.
  5.7's DECISIONS (Simon, Nov 23): X1 and X2 join S4 as S4.2c and S4.2d; X4 joins S4.4; X6 is the second check's
    reading; X3 replaces S5, after B36. N4's remainder goes on first: S4.2a (the loss and the root's chain), then
    S4.2b (the action rate) and the start check's sequence.

### 5.1 The first check, read (Nov 23): PASSED

  THE RUNS: 01 and 02 to iteration 200 (225 rounds with the warm-up's 25), 03 to its half hour at round 132 - on the
  RTX 5070, half the machine, validation off; the trainer of the hour's check (its start check 17 sequences within
  3.22e-6, the reward in imagination among them: the new kernel agrees with its twin on NVIDIA).
  THE WORLD MODEL, AHEAD OF THE BAR (its units; 01, then 02):
       iteration   W step          W at step 8     clips' units    the bar: W step, step 8
          100      0.612  0.618    0.903  0.892    0.318  0.338    0.75   1.51
          200      0.280  0.259    0.391  0.361    0.137  0.132    0.41   0.76
    - Its shape: 5.9 at the first update, 0.89 by iteration 25, FLAT AT 0.83-0.89 FROM 25 TO ABOUT 75 (the hand run's
      plateau), then falling again, still steeply at 200 (0.32 to 0.28 over the last 25 iterations).
    - Its kinds at iteration 200: `up` worst (0.66, 0.75), then heights (0.38, 0.42), rotation axes (0.34, 0.31),
      velocities (0.31, 0.29), angular velocities (0.24, 0.20), positions (0.14, 0.11). THE ROOT's TILT IS WHAT IT
      PREDICTS WORST - and S4.3's soft termination reads the tilt (B13).
    - Every update clipped: the gradient's length 13.5 to 17 before the bound of 1, as XMimic's bound has it. MuonAdam
      is blind to a common scale, so the bound costs nothing here.
  THE POLICY, A DIP THEN ABOVE THE SERVO. The training's decisions per loss, over 10 rounds (the servo's: 55 in both):
       iteration     5   10   25   50   75   90  100  110  125  150  175  200
          01        52   48   31   43   43   58   54   58   62   76   96  109
          02        55   55   33   45   49   51   52   61   69   78   97  117
    - Below the servo from about iteration 10 to 90 (0.57 of it at 25), level at 100, twice it at 200 and climbing.
    - THE JUDGE at iteration 200: 3.48 s (01) and 4.04 s (02), the servo 2.25 s - THE FIRST LEARNED POLICIES TO BEAT THE
      SERVO in this work. Clip by clip (01, 02; the servo): dance 3.11, 3.67 (1.54); walk 3.30, 4.65 (2.10); run 4.14,
      4.53 (2.06); get-up 3.57, 3.78 (3.45) - the get-up alone not past the servo. No clip completed; the normalised
      return of the whole clips 0.26 and 0.14 (the servo's 0.12).
  PASS: both halves. The world model below the bar's rows; the training's episodes at the servo's at iteration 100
    (54 and 52 against 55 - level within the noise) and above it at every reading after.
  03 AGAINST 01 AND 02 - WHAT S1 TO S3 CHANGED. At about the same number of the world model's updates (2,112 against
    2,000), 03's error in the clips' units is 0.82 against 0.14: S1-S3 made the world model about six times better.
    03's was rising at its end (0.52 at iteration 100, 0.82 at 132), its bound of 50 never clipping. Its judged policy
    is as good (3.37 s), from five times the policy's updates (2,112 against 400) and twice the training minutes.
  01 AGAINST 02 - THE SEEDS' NOISE: the world models within 8% of each other; the judge 0.56 s apart, 1.2 standard
    errors.
  THE CLOCK. A steady round: 4.7 s (01) and 5.2 s (02) on the clock at half the machine - 2.6 and 2.8 s of work, the
    device busy 2.1 and 2.3 s, the rest the device's rests. The rounds are the device's: AT A FULL SHARE, ABOUT 2.7 s A
    ROUND, so 3,000 iterations in about 2.3 hours and 12 hours about 15,000 iterations. A start: the pipe 17-28 s, the
    simulator 23-27 s. A judgement: 14-18 s.
  THE DAY's INTERFERENCE. In every run, stretches where the same work took the device 2 to 5 times as long (01's
    rounds 31-45, 03's 16-30 and 37-42, single rounds in 01 and 02): the learning kernels' time grew while the physics'
    did not, so the GPU itself ran slower - another program's work on it, or its clocks dropping between the half
    share's rests. In 03's round 41 a wait of 298 s for one readback, and the host's own steps grown too (acting's host
    time 23 s against 0.7 s): the CPU taken by other work, which the half share's priority (below normal) yields to.
    The trainer carried on through all of it. A night at a full share, alone on the machine, has neither cause; a
    locked or darkened screen would be a third, and time.csv has no time of day to tell (N1 adds it).
  NOT RUN: the hour's check (its device checks five times, and 04) - Simon ran the first check's batch file instead.
    I26 is still open; 04 goes into the night.
  WHAT IT CHANGES:
    - The bar's tripwire on the policy (5.4) as written - "shorter than the servo's after iteration 100" - would have
      stopped both runs at iteration 100. It is read from iteration 200, at 0.8 of the servo's (5.4).
    - The night comes before S4's end (5.0): the foundation as it stands is worth a long run.
    - The rates' schedule over 8 hours on the clock (`rate_decay_hours`) makes a run's rates depend on its share of
      the machine and its GPU; the night's recipes take SuperMimic's schedule in updates (`rate_decay_updates`).

  AS PLANNED (Nov 22), FOR THE RECORD: the control `stop_after_training_rounds` built first (done Nov 22, with the
  judgement at a run's end); the reading list above; and two branches, neither of which fired - the policy failing
  past iteration 100 (then 04, the boost at 1) and the world model flat above 0.75 at iteration 100 (then B6's
  column). 04 runs in the night all the same: the dip before iteration 100 is real, and the boost may be its cause.

### 5.2 S4: SuperMimic's objective, termination, critic and action (5 turns), then the second check

DECIDED (Simon, Nov 22):
  D1 THE REWARD's CODE: the kit's kernels import `robot` beside `zm`, as robotgpu's do. One definition serves the
     fleet, the device's judge and the imagined rollout.
  D2 THE CONTACT TERM (InstantTrack's, weight 0.25) is a "+X" after S4 (T10), not part of the foundation.
     REVISITED (Nov 23, 5.7 X1): XMimic's imagined reward carries it by default - so BlinkMimic's PRESET[main] does.
     It is S4.2c (Simon, Nov 23).
  D3 THE IMAGINED ROOT's HEIGHT COMES FROM ITS HEIGHT FEATURE.
     - x, y and the rotation come from the integrated pose; z comes from the root's predicted height at each step,
       written over the pose's before the reward and the soft termination read it.
     - The reason: a height integrated from velocities drifts. 1 cm/s over 20 decisions is 20 cm, near the 0.25 m
       limit.
     - Its gradient goes to the height feature.
     - AS BUILT (the review of Nov 23): the reward's bodies read the height feature where they need the root's height
       (`zn_mlp.ImaginedBodies`), and the pose's block keeps the integrated height - which only the root's drift in
       the log reads, the root target being off in the foundation. S4.3's soft termination reads the height through
       the same bodies.
  D4 ALL OF S4, ONE CHECK: the action rate's penalty replaces the filter's smoothing, so the objective and the action
     change together.

WHAT THE SURVEY FOUND (Nov 22):
  - `rbt.superMimicTrackingOver` reads each body's world position, rotation, velocity and angular velocity, and no
    joint angles. The imagined features hold all four in the root's frame (`LocalLayout`). So with the imagined root
    pose (P, R), a body is P + R p, R fromTwoAxis(axes), R v and R w. The reference's side comes from its table rows
    the same way. No local-to-world helper exists: it and its backward are new.
  - robotgpu's kernels already call `robot.superMimicTrackingOver` on the device (`judge_rewards`, over
    `DeviceBodies`). The kit's `Bodies` is a type over the imagined blocks, with `lowest` stubbed: `requireBodies` asks
    for it, and nothing here reads it.
  - The imagined root's blocks exist only with `root_target` on. S4 needs them whenever the reward is the objective.
  - CAPS's smoothness (`w_smooth`, the lab's default 1.0, on in every recipe) is a mean over the window's steps on the
    raw action, with no pair to the start's action. SuperMimic's action rate is -0.1 x the summed squared change from
    the action applied before.
  - Our `up` limit measures another quantity than SuperMimic's tilt: ours fires near 47 degrees at 0.8, theirs near 78.
    No field holds the root's height error.
  - The critic's imagined fit reads `Source.steps`, which since turn 2 is the world model's 8: it sees 8 steps of a
    horizon of 20. The first check has no critic. S4.4's critic reads the whole horizon.

  S4.1 THE REWARD ON THE IMAGINED STATES, FORWARD. In two turns (Nov 23): S4.1a, the module, the bodies, the kernel
    and its test - DONE; S4.1b, the option, the root's blocks, the log and the start check's sequence.
    S4.1a DONE (Nov 23): `zn_mlp.ImaginedBodies` reads the bodies from the packed states `blockZ(k)` and goals
      `blockG(k)` - the goals' features and goal roots[k - 1] are the reference's - rather than from table rows: the
      same reference, already gathered. `lat_super_mimic_reward` writes `LatRewardNumber`'s seven blocks of
      [state - 1][row]; its scales come from the task's (`zn_mlp.withSuperMimicReward`). Its WGSL validates (naga).
    S4.1b BUILT (Nov 23), its tests in the first batch: THE ROOT IMAGINED IN EVERY LEARNER - with the root target off,
      `ImaginedRoot.feeds_policy` false: moved as ever, its blocks filled by the gather (`lat_root_blocks`, apart from
      the slots' `lat_root_target`), its slots left zeros, no gradient carried, no planner's root (`forPlans` null);
      the kit's `recordSuperMimicReward` after each acting rollout (a block of 7 x steps x rows, the total's mean and
      deviation into `DeviceStats.policy_super_mimic_reward`), so the log column in every run; and with it B10 and
      B13 (N3): the world model's rollouts over recorded actions scored by the reward and their tilt measured
      (`recordWorldModelInReward`, `zn_mlp.lat_world_tilt`), a window of records' second root block holding the
      recorded roots. `Options.policy_objective` was built for the log and taken out the next turn: with the log in
      every run it changed nothing, and it returns in S4.2 with the loss it names. TESTED (the first batch, Nov 23):
      the tilt's kernel against the host's arithmetic on a fleet's recorded states (`lat_world_tilt`: the record
      itself 0, a root tilted 0.3 rad the chord 2 sin(0.15)); a window of records' second root block its records'
      roots, a policy start's the reference's (the gather's tests); a root the policy does not read - the reward and
      the tilts logged in range, the slots zeros, and two learners' networks after a world and a policy update the
      same bit for bit with and without it. ON THE DEVICE: the tilt's kernel joins the start check with N4's
      sequence, and vk-host-test runs it in the next batch.
    BUILD  - the `robot` module beside `zm` for the kit's kernels (build.zig, as for robotgpu's);
           - `zn_mlp.ImaginedBodies`: a `Bodies` over a row's imagined features at step k and its imagined root pose.
             The root's own body comes from the pose, not its features, with D3's z.
           - the reference's bodies likewise, from table row k (its features and its root pose);
           - `lat_super_mimic_reward`: one thread a (row, step), `superMimicTrackingOver` of the two, its six terms and
             its total written into acts;
           - the imagined root's blocks in every learner (S4.1b);
           - the reward logged as `policy_super_mimic_reward`; nothing trains on it yet.
    TESTS  - the kernel's reward against `superMimicTrackingOver` on the host's own bodies for the same states: a
             fleet's recorded states encoded as features and posed back, to rounding;
           - each of the six terms;
           - a root at rest, and a root turned;
           - the root's z equal to its height feature.
    CHECKS test-gpu_learn_tests; test-robot_latent_kit_tests (the module's new import); the start check's sixteenth
           sequence (the reward), in test-robot_track_resident_tests.
    TUTOR  "The reward in imagination".
  S4.2 ITS GRADIENT, AND THE ACTION RATE.
    PROGRESS (Nov 23): THE GRADIENT's ARITHMETIC BUILT AND TESTED - robot.zig's `superMimicTrackingBackward`: the
      total's gradient with respect to every simulated body's position, rotation (a rotation vector on the left),
      velocity and angular velocity, the reference held still, the anchor's and the heading's shares gathered to the
      root (`turnBetween`, `headingGradient`), written body by body to a sink (`requireTrackingGradientSink`) - against
      the total's central differences on a character of five bodies near its reference and far from it, every number
      of every kind. THE DEVICE's SIDE BUILT AND TESTED (Nov 23): `zm.fromTwoAxisBackward` (the Gram-Schmidt step's
      gradient, against central differences), `zn_mlp.ImaginedBodiesGradient` (the sink: R^T g into each body's
      features, the two axes through it, the height into the root's height feature, the root's place and turn
      gathered) and the kernel `lat_super_mimic_reward_bwd` - its features' gradient added into the states', the
      root's pose's written per state for the root's chain - against the forward kernel's central differences on the
      CPU twin, every feature and the pose's six numbers of four of a fleet's records, passing. S4.2a BUILT AND TESTED
      (Nov 23): `PolicyObjective` and `Options.policy_discount` (saved, ZSTSTA31; the lab refuses the reward with a
      value tail, planners, the teacher, a flow actor or the policy's skips); `ImaginedRoot.RewardLoss`; the kit's
      `rewardGrad` before the walk back, SuperTrack's distance and the action's prices not charged; the kernel's
      discount by products (`gamma`^(k - 1)); `lat_root_bwd` adding each state's pose gradient
      (`lat_reward_pose_gradient_off`). TESTED: the kernel's test with a discount of 0.5; THE WIRING end to end - the
      policy's gradient against central differences of minus the discounted reward along the gradient itself and the
      three largest weights, passing within 2%, SEEN TO FAIL with the root's chain blind to the reward (6% along the
      gradient, 44% on one weight). Single weights' slopes are useless there: two rollouts' losses differ by about 1e-7
      of the loss in f32 rounding, as much as many weights' gradients. S4.2b BUILT AND TESTED (Nov 23): the action
      rate in `lat_act_bwd` (`lat_rate_previous`, `lat_rate_next`, `lat_rate_start_off`), the kit's `actionRateAt` -
      -0.1 x the raw action's squared change, each pair at its state's discount, the first against the action given
      before the window over the action scale; the wiring test's loss with the rate, at an action scale of 0.6, passing,
      SEEN TO FAIL without the first pair (29% along the gradient). One unit throughout: the learner's kit keeps an
      action scale of 1, its raw action the fleet's own, which the judge's rate reads (`robot_track.superMimicReward`).
      THE START CHECK's SEVENTEENTH SEQUENCE BUILT (Nov 23): the reward's backward at a discount of 0.9 and the tilt's
      kernel on the reward's data, every kind of feature but the up reached and no tilt zero (a host test); its run
      on lavapipe in the next vk-host-test. NEXT: S4.2c, the contact term.
    BUILD, IN FOUR PARTS (the reward's whole step as XMimic's: its tracking terms, the action rate, the contact term
           and the joint limits, times dt):
      S4.2a THE LOSS. `Options.policy_objective` (`.supertrack_distance`, the default until S4.5, or
             `.super_mimic_reward`) and `Options.policy_discount` (0.983 a decision: XMimic's 0.99 a 50 Hz step, in
             seconds), saved with the state. Under `.super_mimic_reward` the policy's loss is minus the discounted
             reward, J = sum_k gamma^(k-1) r_k dt, a mean over the rows - XMimic's equation (1) before the survival
             (S4.3) and the critic (S4.4):
             - every rolled state's gradient by one dispatch of `lat_super_mimic_reward_bwd` before the walk back, the
               states' gradients emptied first, SuperTrack's distance no longer charged;
             - the root's chain reading each state's pose gradient (`lat_root_bwd`): under the reward the root is
               differentiated whether or not the policy reads its target, and SuperTrack's root cost is off;
             - refused with the value tail (S4.4 brings the reward's critic) and with the policy's skips.
      S4.2b THE ACTION RATE on the raw action: -0.1 x the summed squared change, times dt, discounted as the reward of
             the state it leads to. Its first pair is with the action applied before the start (`start_actions_at`).
             Under the objective it replaces CAPS (`w_smooth`) and the action's price (`w_action`).
      S4.2c THE CONTACT TERM (5.7 X1; T10's): each foot's contact - a sigmoid of its height under 4.5 cm, 5 mm wide,
             re-based for Geno's foot origins - against the reference's, from a table of the clip's contacts per
             frame; its slip where the reference's foot is down; 0.25 x the mean over the feet, times dt.
             AS XMIMIC HAS IT (read Nov 23): in imagination alone - its simulator's reward passes no contact weight -
             so the judge and the fleet's reward stay as they are; the feet its two ankle-roll links; the reference's
             contact 1 where the foot is under its clip's own floor (the 5% quantile of its heights over the clip) plus
             1.5 cm and slower across the floor than 0.5 m/s (BlinkMimic's `--ref_contact_fix`).
             FOR GENO: the feet `LeftFoot` and `RightFoot`, the bodies whose origins ride at the ankles - 8 to 9.5 cm
             above the soles, past XMimic's 4.5 cm for the G1's link - so the character's contact height is the clips'
             own floor for the feet, over every clip, plus the same 1.5 cm: the character and the reference read
             alike. A task's names, as `contact_exempt` and `head_body` are.
             PROGRESS (Nov 23): THE ARITHMETIC BUILT AND TESTED in robot.zig - `superMimicContactOver` and
             `superMimicContactBackward` over `Bodies` and the tracking sink (the gradient against central differences
             at a foot 3 mm under the height and one 8 mm over it), `referenceFootContacts` and `quantileOf` (numpy's
             default); the scales' `contact_weight`, `contact_width` and `contact_slip_scale`. THE KERNELS' SIDE BUILT
             AND TESTED (Nov 23): `lat_super_mimic_reward` writes the term as an eighth number beside the total
             (`LatRewardNumber.contact`, the judge's total left as it was), `lat_super_mimic_reward_bwd` adds its
             gradient at G x the weight, both where `lat_contacts_off` names the goals' contacts
             (`withSuperMimicContacts`: the feet and their height); the kit's `ImaginedReward.contacts` passes them to
             both, and the log gains
             `policy_super_mimic_contact`. The start check's two reward sequences charge it, at a sigmoid 30 cm wide so
             that its slope is there to compare. THE WIRING TEST charges it too (two feet, contacts at random, the term
             at 2), passing; SEEN TO FAIL with the contact's backward skipped - by 3% at the term's own 0.25, the
             reason it is weighed at 2 there. THE DATA's SIDE BUILT AND TESTED (Nov 24): each table row ends with
             its frame's two contacts (`latTableContacts`), read per clip by the rule from the feet's heights and
             speeds in its reference states (`uploadTables`, `writeClipContacts`); both gathers copy each goal's into
             the contacts block (`latGatherReferenceContact`); the task names the feet (`Task.contact_feet`, Geno's
             `LeftFoot` and `RightFoot`) and holds the rule (`Task.reference_contacts`); `uploadTables` returns the
             feet and their height - the median of every clip's two floors, plus the margin; the resident charges
             the term under `.super_mimic_reward` for a robot whose task names its feet. Tested on the test robot's
             two clips (every row's contacts the rule's; the height the floors' median plus 1.5 cm) and on a
             hand-kept trainer's policy update under the reward (every goal's contacts its table row's; the term
             logged in [0, 2], at 0.72; the policy learned). FOUND: the test robot's four floors spread 6 cm, 0.073
             to 0.135 m - twelve of the sigmoid's widths (B44).
      S4.2d THE JOINT LIMITS IN IMAGINATION (5.7 X2): over `Bodies` in robot.zig, a ball's rotation from its two
             bodies' - (R_parent q_rest)^-1 R_child - and its excess past its box (`ballBoxExcess`, the judge's: the
             0.9 is the hinges' and slides'; a ball's box is drawn around the captures plus a margin, so 0.9 of it
             would charge the reference's own widest poses), -2 x the summed excess, times dt; its backward through the
             sink's rotations. The same function serves the tree's bodies in S5. THE ARITHMETIC BUILT AND TESTED (Nov
             24): `ballRotationOf`, `superMimicBodiesLimitExcess` and `superMimicBodiesLimitBackward` over `Bodies`
             and a type of ball limits (`ModelBallLimits` on the host), the gradient through the rotation vector
             (`rotationVectorOfBackward`, the transposed inverse left Jacobian, its series under 0.1 rad). Each body
             takes F J^-T(v) slope(v) and its parent the opposite, F = R_parent rest center. Tested on a free root and
             three balls at rest rotations of their own: the term from the bodies is the judge's from the joints, and
             the excess set by hand (0, 1.5, 5.7); the gradient against central differences of every body's turn;
             the rotation vector's gradient from 1e-4 rad to 3 rad. Both SEEN TO FAIL: without the parent's half,
             and with the Jacobian's first-order term's sign flipped. THE DEVICE's SIDE BUILT AND TESTED (Nov 24): the
             limits table, a row of 16 a body (`latLimitRow`, read by the kernels' `ImaginedLimits`), uploaded with
             the tables from the fleet's boxes (`Resident.uploadLimits`, `limits_at`); `lat_limits_off` and the
             weight in the params; the reward's kernels charging the excess and its backward
             (`LatRewardNumber.joint_limit`, logged as `policy_super_mimic_joint_limit`); the kit's
             `ImaginedReward.limits`; the resident charging it under `.super_mimic_reward` wherever a body hangs by
             a boxed ball. Tested: the excess read off the posed bodies is the host's on real states (the boxes
             narrowed to their middles), a turned character's the same; the gradient against central differences,
             1164 features checked, none at a crease, the root's pose taking nothing; the start check's reward data
             charging it, every pair past its boxes; the hand-kept trainer's limits table the model's row by row, its
             excess logged (0.6 rad over 6 limited bodies before training). The robot family's root: 709 passed, 123
             skipped, 0 failed.
      S4.2e EACH CLIP's OWN CONTACT HEIGHTS, PER FOOT (B44, decided Nov 24): two more numbers in a table row - each
             foot's floor in the row's clip plus the margin - written by `uploadTables` from the clip's own floors in
             place of the median of all; the gathers copy them beside the reference's contacts, and the reward's
             kernels read the imagined foot against its goal's own height, as the reference's contacts were read. BUILT
             AND TESTED (Nov 24): `zn_mlp.lat_table_contacts` 4 - two contacts, two heights; `rbt.ContactFeet` a height
             a foot, read by `superMimicContactOver` and its backward; the kernels' feet from the goal's block
             (`latContactFeet`), the params' one height gone; `writeClipContacts` writing each clip's heights,
             `uploadTables` returning the feet alone. Tested: every row's heights its clip's floors plus the margin, the
             test robot's two clips' differing; the goals' four numbers each their table row's; the contact term's
             gradient by central differences with a height a foot, a foot read against its own height and not the
             other's; the reward's gradient through the rollout; the kit's reward sequences on lavapipe (7.8e-7 and
             2.0e-6). The judge's contact measure is the shapes' lowest points against the floor, its own rule: it
             needs no clip's floor.
    TESTS  every gradient against zimrnum's graph of the same arithmetic, at states near and far from the reference.
           Finite differences where the graph lacks an op: the heading's atan2, and angleBetween's asin. THE WIRING:
           the policy's weight gradients against central differences of the discounted reward over whole rollouts.
    CHECKS test-gpu_learn_tests; test-robot_track_resident_tests.
    TUTOR  "The reward's gradient, and the action rate".
  S4.3 THE TERMINATION, THE SOFT TERMINATION AND THE SURVIVAL. In six parts, in this order: S4.3a the two
    quantities, their limits and the metres' scale; S4.3b the soft termination and the survival in the policy's loss;
    S4.3c the training termination of the two alone, on the CPU fleet and the device; S4.3d the judge's failure and
    `superMimicSuccess`; S4.3e the fall's own state recorded and the grace removed; S4.3f the world model's windows
    masked after a cut, as XMimic's (5.11 Y1).
    S4.3a BUILT AND TESTED (Nov 24):
           - `TrackingError.root_height` (|z_ref - z| of the roots) and `.up_vertical` (|u_ref - u|, u a root's
             uprightness: the vertical part of its up axis turned into the world, `rbt.uprightness`), with their
             `Termination` limits, off by default; the device's judge computes both, its world array one term wider
             each, by the same function;
           - THE ROOT's UP AXIS (`rbt.rootUpAxis`): SuperMimic reads its G1 pelvis's R[2][2], the pelvis's z being its
             up. Geno's hips have the capture's frame, up along their y (measured: the hips' y within 1.95 degrees,
             0.9994 upright at the dance's first frame) - R[2][2] there would read the hips' forward axis, its pitch
             alone. So the axis is the one the world's up has in the model's rest pose: the G1's z by the same rule,
             a translation and not a deviation (`Fleet.root_up`, the judges', the device's from its rest rotation);
           - THE METRES' SCALE (`rbt.metresScale`, `Fleet.metres_scale`): the root's median height over every frame of
             the fleet's clips over the G1's 0.76 m - Geno's 1.049 (hips at 0.797 m), so SuperMimic's fall is 0.262 m
             of his and its sigmoid 0.021 m wide;
           - SuperMimic's fall constants in `SuperMimicScales` (0.25 m, 0.8, the widths 0.02 m and 0.04, the G1's
             0.76 m) and `superMimicTermination`: its two limits, every other off.
           Tested by hand-built poses for both root frames (a root dropped 0.3 m; leaning 60 degrees about either
           horizontal axis, 0.5; lying the other way up, 0), the termination's limits either side, the median, and
           Geno's axis and metres on the minute's clips.
    S4.3b's HOST PART BUILT AND TESTED (Nov 24):
           - `rbt.SoftFall` (the fall in the robot's units: SuperMimic's height and width times the metres' scale, the
             tilt and its width, the root's up axis) and `rbt.superMimicSoftTermination`: d = 1 - (1 - s_z)(1 - s_t),
             read off bodies as the tracking terms are;
           - `rbt.superMimicSoftTerminationBackward`: the height's slope (1 - s_t) s_z (1 - s_z) / w_h onto the root's
             z by the gap's sign, the tilt's (1 - s_z) s_t (1 - s_t) / w_t onto the root's turn along (R a) x z - the
             vertical part u of R a moves with a turn delta on the left as delta . ((R a) x z);
           - `rbt.survivalOver` over a type of steps (`requireSurvivalSteps`): the running product c_t forward, then
             the walk back from the bootstrap, dJ/dd_t = -c_t R_t with R_(t-1) = A_t + (1 - d_t) R_t - no division by
             a survival that may be 0; it returns alive at the horizon.
           Tested by hand at Geno's metres (0.25 m low 0.358; lying on the side, the tilt alone, sig(5)); the gradient
           against central differences of every number of the root's position and turn near both limits, every other
           body's nothing; the survival by hand (rewards 1, 2, 3, terminations 0.1, 0.5, 0.2, B 4: survivals 1, 0.9,
           0.45, alive 0.36, J 5.59, gradients -5.1, -5.58, -1.8), against central differences, and a certain fall.
    S4.3b's DEVICE PART, in two steps:
           (1) THE FORWARD, BUILT AND TESTED (Nov 24): `lat_super_mimic_reward` writes two more numbers a state - the
               action rate of the raw action that led to it, the first decision's against the action given before the
               window over the action scale (`latActionRate`, given `lat_rate_raw_off`), and the soft termination at
               the fall in the robot's units (`latSoftFall`: four numbers and the root's up axis in the params, set by
               `withSuperMimicReward` from `rbt.SoftFall`, which `ImaginedReward.fall` carries - `SoftFall.of` the
               task's scales, the fleet's metres and root axis); `lat_survival`, a thread a row, walks
               `rbt.survivalOver` over the reward's blocks (`ImaginedSurvival`): each state's survival [state - 1][row]
               and past the horizon [row] at `RewardLoss.survival_at`, each termination's gradient times the loss's
               weight -dt / rows at `RewardLoss.termination_gradient_at`, no bootstrap; both run in `policyBackward`
               before the gradient (`rewardSurvival`), and the log reads the block after (`policy_survival`, its
               mean and deviation over the rows). The world model's scoring writes the terminations too (B68's
               numbers, unread).
               Tested: the reward's numbers against robot.zig's on real states posed back, the termination at a fall
               wide enough to keep every pair on its slopes; the kernel's action rate against the host's at every
               moved rollout of the reward's slope test; `lat_survival` by hand - the worked example without its
               bootstrap (gradients -3.5, -2.7, 0) and a row with every term charged and a certain fall (-0.95, -0.1,
               0); the start check's reward sequence now the reward with its rate and fall, then the survival, its
               numbers on the slopes; the resident's log in [0, 1] at the fleet's fall.
           (2) THE BACKWARD, BUILT AND TESTED (Nov 24): `lat_super_mimic_reward_bwd` weighs each state's reward
               gradient by its survival (`lat_survival_off`) and adds its soft termination's gradient onto the root
               (`rbt.superMimicSoftTerminationBackward` through `ImaginedBodiesGradient`, from
               `lat_termination_gradient_off`); `lat_act_bwd` weighs each rate pull by the survival of the state its
               pair is charged in (`lat_rate_survival_off`, in `_p34`'s place; `ActionRate.survival_at`). Offsets of 0
               are none: every state at 1, no termination charged.
               Tested: the policy's weight gradients against central differences of minus the discounted, survived
               reward over whole rollouts, each moved rollout's terminations the kernel's - the survival past the
               horizon 0.20, 0.25 and 0.04 by row, the slopes within 1e-4 of the gradient's; seen to fail (R1) with
               the terminations' gradients dropped, by up to 2.7%; the start check's backward sequence after its
               forward, every kind of feature and every pose number reached.
           The rate's pull and the tracking's both weighed by c_t: the state a fall happens at still earns.
    S4.3c BUILT AND TESTED (Nov 24): a task's `termination_rule` (`robot_track.TerminationRule`): its own limits,
           or SuperMimic's fall - the fleet, its metres measured from its clips, puts `rbt.superMimicTermination` in the
           task's place, the grace kept (`robot_track.taskTermination`), which the CPU's steps, the device's judgement
           weights (`trackingSettings`) and the planners' trouble read. The SuperTrack learner's training task takes the
           fall (`lab.superTrackTrainingTask`); the judge keeps Geno's rule until S4.3d; the trainer's round line says
           falls. Tested on Geno's minute: his own task's limits kept as written, a falling task's SuperMimic's two in
           his metres (0.262 m, 0.8) with every other off and the grace kept, on the CPU and in the device's settings.
           WHAT IT CHANGES: from the next night on, a training episode lives on while the character stands, however
           badly it tracks; the training's own times to failure are times to a fall, longer than the first two
           nights' times to a loss, and the servo's baseline with them.
    S4.3d BUILT AND TESTED (Nov 24): THE JUDGE's RULE IS SUPERMIMIC's FALL (`robot_track.judgeTask`, applied in
           `Judging.init`: the trainer's and the lab's judgements, the learner's diagnostics). The recovery probe keeps
           the task's own rule: its losses and returns are to the reference's place. A fleet keeps its task's own
           limits (`Fleet.own_limits`) and asks them beside its rule at every decision (`Fleet.outside_own_limits`,
           `rbt.outsideLimits`: past the grace, a broken character always - `rbt.trackingBroken`, which
           `judgeEpisode` now calls too); the judgement counts each start's first decision outside them and the
           decisions kept until it (`Judgement.reference_losses`, `.reference_kept_steps`, `meanTimeToReferenceLoss`),
           two more columns in judge.csv. THE SUCCESS (`JudgeLog.SuccessBar`: 0.82, three judgements in a row) is the
           judgement that completes the first run of three that each succeed. The trainer says falls and losses at
           every judgement, "fell" for a whole clip not completed.
           Tested: the judge's two counts against two fleets stepped by hand from its starts with the servo, one ending
           at the fall, one at the task's own limits - the falls, the starts to the end and the decisions watched the
           first fleet's; the losses where the second fleet's loss came no later than the first's end, the decisions
           kept to it - all equal; on the walk the servo fell at 8 of 10 starts (every 1.08 s) and lost the reference
           at 9, each before its episode ended (every 0.84 s). A judgement's two new sums its starts' own; the streak by
           hand (rounds 7 and 9, a fall at 11, then 13, 15 and 17: round 17), with one and two in a row, one clip, the
           bar at the success's mean and a history that ends two in a row.
           WHAT IT CHANGES: from the third night on, judge.csv's time to failure is a time to a fall; the first two
           nights' number is `meanTimeToReferenceLoss`, the `reference_*` columns. The second night's judge.csv has
           two columns fewer: it is read with its package's own trainer (`--report=`).
    S4.3e BUILT AND TESTED (Nov 24, evening): THE FALL's OWN STATE RECORDED, AND THE GRACE REMOVED. The replay keeps
           the state each decision starts from, so a character reset at its fall left the state the fall reached in no
           record, and the transition across the limit in no window (5.11 Y1). The SuperTrack learner's fleet now
           lives one decision on after a fall (`lab.SuperTrackLearner.aftermath_steps` 1, every character - the
           aftermath fleets had since v3): the fallen state is the next record, flagged after the loss, the last of its
           segment, and the episode ends at that decision. The training task has no grace (`superTrackTrainingTask()`,
           its argument gone): the rule is asked from an episode's first decision, as in SuperMimic, BlinkMimic and
           XMimic. Nothing starves: a policy's start is one record with a horizon of its clip ahead
           (`Books.sampleStart`, XMimic's `sample_valid_starts`), and a window of 8 needs an episode of 9 records,
           0.3 s - where BlinkMimic's training episodes lasted 0.69 s at iteration 50 and 1.0 s at 100 (seed 0's log),
           and the servo's falls on the walk come every 1.08 s. The page's fleet (geno_train) takes the same aftermath.
           Tested: on the walk with the servo and the fall, at every fall the next record is bit for bit the state the
           fall's decision ended in, after the loss, in the fall's segment, and the episode ends at that decision as an
           aftermath; 512 policy starts, none after a loss.
           WHAT IT CHANGES: from the next night on, the world model is given each fall's last transition - the one the
           soft termination's sigmoid sits on - and episodes are one decision longer.
    S4.3f BUILT AND TESTED (Nov 24): THE WORLD MODEL's WINDOWS DRAWN ACROSS CUTS (XMimic's `sample_windows`, 5.11 Y1).
           - THE DRAW (`Books.sampleWindowAcrossCuts`): a character and a first record uniformly among those with the
             window's records after them in the ring, kept when its first transition counts - a segment's last record
             begins none, so no window starts there; each window's count of steps in its first record's segment
             (`Books.stepsInSegment`, `Window.counted_steps`), staged with its start (`Start.counted_steps`, one
             number a row of each slot at `Resident.countedAt`);
           - THE CUT (`LatentKit.world_counted_at`, `cutWindows`, `lat_world_cut`): after the recorded rollout, every
             step past its row's count given its target, so its error, its gradient and its log are exactly 0; the
             steps before it untouched - a window cut after 5 counted steps learns as a window of 5, to the bit. The
             loss XMimic's: summed over the steps, averaged over the batch, a cut step at 0, never renormalised;
           - THE LOG as XMimic's: the mean step over every step, the cut at 0 (`wm`); the last step over the windows
             reaching it (`wm8`, `stat_world_loss_in_units` with `RowMask.counting_column`); a number a step's mean and
             deviation over the counted steps (`stat_counted_mean_and_deviation`);
           - THE SKIP MODEL cuts its jumps by the same kernel, a block a jump (`SkipModel.Windows.counted_at`,
             `isCountedBlock`): a jump counts when its last step does; the gate's pair cut on the same rows;
           - DRAWN WHOLE where a reader takes every step as real (`windowsCrossCuts`, `trainWorld`): the critic over the
             windows, and the skip head's batches (several records a step);
           - THE DEVICE's START CHECK: "the windows' cut", its eighteenth sequence - both cuts, the counted loss and
             the counted mean against the CPU twin.
           Tested: the count by hand across a cut; every start staged with its count, a critic's windows whole; the
           gradient of windows cut after 5 against windows of 5, to the bit; the cut, the loss's last step and the
           counted means by hand, and the cut by jumps; on books kept by hand, the fall's transition counted in 8 of 23
           windows at its share, every first record drawn; the skip model changing nothing the world model and the
           policy learn, to the bit; the start check's cut on the CPU twin.
           WHAT IT CHANGES: an episode's last transitions are learned in eight windows each, at every open-loop depth,
           where they were in one, at depth 8 only. At the servo's falls on the walk, one every 32 decisions, 7 windows
           in 32 cross a cut and the counted steps are 228 in 256: the batch shrinks by a ninth.
    BUILD  - `TrackingError.root_height` and `.up_vertical` (SuperMimic's quantities), with their `Termination` limits;
           - the metres' scale s: Geno's standing root height (the clips' median standing frame) over the G1's 0.76 m;
           - a training termination of those two alone;
           - the judge's failure the same, with ours (losing the reference) counted beside it;
           - `superMimicSuccess` held for three judgements;
           - on each imagined state, d = 1 - (1 - sig((e_z - 0.25 s) / 0.02 s)) (1 - sig((e_tilt - 0.8) / 0.04));
             the survival is its running product, and the loss is equation (1), with its gradient through the sigmoids;
           - the device's judge by the same fields, a wider world array;
           - the training task's grace after a reset (`superTrackTrainingTask`, a policy horizon) removed: a policy's
             start is one record, so no episode needs a window's length (S4.3e); first the fall's own state recorded,
             then the world model's windows masked after a cut (S4.3f).
    TESTS  the two errors against hand-built poses; the survival's product and gradient by hand; the judge's two counts
           on one fleet.
    CHECKS test-gpu_learn_tests; test-robot_latent_kit_tests (it classifies the wider world array);
           test-robot_track_resident_tests; robotgpu-wgsl and test-robotgpu_tests (the device's judge).
    TUTOR  "Falling: the termination and the survival".
  S4.4 THE CRITIC AS SUPERMIMIC's. (5.7 X4, decided: its input adds the bodies' anchored errors and the reference's
    turn.) In six parts, in this order: S4.4a ELU and the critic's network on the kit; S4.4b the critic's view of a
    state; S4.4c its inputs along every rollout - its rollout's two ends gathered with the starts; S4.4d its normaliser,
    its network and its values; S4.4e its targets, the lambda-return with the soft terminations as dones, and its fit;
    S4.4f its value bootstrapping the policy's loss.
    S4.4a BUILT AND TESTED (Nov 24): ELU AND THE CRITIC's NETWORK ON THE KIT.
           - `zm.elu`, `zm.eluSlope` (from the input) and `zm.eluSlopeOfOutput` (from the output: 1 above zero,
             y + alpha below) - the one definition: zimrnum's tensor `elu` and its graph's backward call them, and so
             do the kit's kernels (`Act.elu`, `activate`, `derivative`);
           - the kit's dense ELU layer (`DenseActivation.elu`, `KitLayerKind.dense_elu`), fused into the linear part
             as tanh and relu are, its slope read from its output in place (`act_bwd`); the host's forward the same;
           - `KitNetwork.writeDenseParams`: a plain network started from zimrnum `Dense` layers - XMimic's critic from
             PyTorch's start, `zn.InitScheme.fan_in_uniform` (weights and biases within 1 / sqrt(fan-in));
           - THE DEVICE's START CHECK: "ELU layer", its nineteenth sequence - the forward in tiles, the error's
             gradient, the slope from the output, the weights' and the inputs' gradients, sums on both sides of the
             bend.
           Tested: ELU's values, its slope against central differences at alpha 1 and 2, the slope from the output
           equal to the slope from the input; a 5 -> 8 -> 7 -> 1 ELU network on the kit, started from zimrnum's
           PyTorch start, against zimrnum's graph of the same layers - its outputs, every parameter's gradient and the
           inputs' gradient within 1e-6, both branches taken.
    S4.4b BUILT AND TESTED (Nov 25): THE CRITIC's VIEW OF A STATE (5.7 X4).
           - `rbt.SuperMimicAnchoring`: SuperMimic's re-anchoring as one definition - the reward, its gradient and the
             critic's view all carry the reference onto the character through it;
           - `rbt.superMimicCriticErrors`: the root's error and every body's re-anchored error in the character's
             heading frame, and the reference root's turn relative to the character's as two axes (`zm.twoAxis`),
             written through a sink (`put(index, value)`) - 3 + 3 (n - 1) + 6 numbers;
           - `zn_mlp.lat_critic_inputs`: a thread a (state, row) of a rollout, states 0 .. H, writing [features | goal |
             view]: the start's features from its wide row, the imagined ones from their blocks; the goal the reference
             a decision on (goal block k, past the horizon its own block); the view against the reference at the
             state's own frame (goal block k - 1 and its root; the start's from its own two blocks) - the reward's
             reads. `Params` gains the two ends' blocks (`lat_critic_start_off`, `lat_critic_start_root_off`,
             `lat_critic_last_goal_off`).
           Tested: the view by hand - zero on the re-anchored reference wherever the character stands and faces, a
           body's offset, the root's, the identity's axes facing the reference's way, the whole scene turned reading
           the same numbers, every number written once; the kernel on the fleet's records under an uneven normaliser,
           every state's features and goal copied exactly, its view the host's from the records' own bodies to 2e-5;
           SuperMimic's tracking gradient against central differences, through the shared anchoring.
    S4.4c BUILT AND TESTED (Nov 25): THE CRITIC's INPUTS ALONG EVERY ROLLOUT.
           - `Options.policy_bootstrap` (on; the lab's `SuperTrackLearner` carries it, saved with the options): under
             the reward as the loss, the reward's critic (`ImaginedRoot.RewardCritic`, beside `RewardLoss`) - its two
             ends' blocks and every state's input, [state][row][width], reserved after the reward's blocks;
           - THE TWO ENDS gathered with the starts (`zn_mlp.latGatherCriticEnds`, by the goal columns' threads of the
             first and last steps): the reference at the start's own frame - its features and its root - and the
             features a decision past the horizon. Starts are drawn a decision earlier in their clip
             (`Resident.policyStartDecisions`): XMimic holds the goal at the clip's last frame instead, and the
             tables hold no clip's end; the extra decision costs each clip only its last decision of starts;
           - THE INPUTS written after every rollout's forward (`LatentKit.recordCriticInputs`, `lat_critic_inputs`);
           - THE DEVICE's START CHECK: the reward's sequence gains the critic's inputs, on the same states.
           Tested: after a policy update under the reward, every row's two ends against the tables - the start's own
           frame's features normalised and its root, the features a decision past the horizon - that decision inside
           the start's clip, and every state's input: its features and goal from where they lie, its view finite; a
           learner without the reward has no critic and starts a horizon long; the robot family's root (828), the kit's
           start check on lavapipe (the reward's sequence 7.8e-7), `zbuild check`, lint.
    S4.4a-c REVIEWED (Nov 25, Simon: "Review deeply"), against XMimic's `critic_features` and `_anchored_ref` - the
           view is XMimic's less its q_ref - q and its sim context (5.7 X4), its 6D the same columns in another order:
           - THE REWARD THROUGH SKIPS: the critic's goal of a state is the reference a decision on, which a step of the
             skip head is not; the reward itself counts every step as one decision. The lab's recipes refused the
             pair, the learner did not: now it asserts it too. So the end past the horizon is the last step's own table
             row plus a decision (`latGatherCriticEnds(step, row, column, table_row)`, as `latGatherReferenceContact`
             takes it), no schedule's offset in it;
           - the gather's ends need a goal as wide as the features and the root's pose: asserted as such;
           - one definition of the reward's critic, `LatentKit.rewardCritic()` - the gather, the starts' decisions and
             `recordCriticInputs` read it (`rewardCriticOf` gone); a critic without the reward's block is an error, not
             a silent skip;
           - `lat_critic_start_off` -> `lat_critic_start_reference_off`, as `RewardCritic.start_reference_at`;
           - documents: `superMimicCriticErrors` said a character on its re-anchored reference reads zeros everywhere
             but in the turn - the root's error is its drift, not zero; `drawPolicyStarts` still drew a horizon's
             frames; `lat_gather_policy_starts`'s columns lacked the critic's ends; the kit's ELU alpha named;
           - THE TEST'S GAP: the learner's test read each view only as finite. Now each imagined state's view gives back
             the reward's two position terms the policy's loss charged it - its errors' squared lengths, the bodies'
             mean and the root's - to 9e-8, with terms down to 0.42 and 0.23 (not a test on states at their goals);
           - the device's start check runs the starts' gather without the critic's ends: its moments' goal is 3
             features, a root pose 7 (the ends are read on the CPU twin by the learner's test);
           - TUTOR: "The reward's critic: what it reads" in 11.12 - the view by a worked example seen from above, the
             two ends on a rollout's timeline.
    S4.4d BUILT AND TESTED (Nov 25): ITS NORMALISER, ITS NETWORK AND ITS VALUES.
           - REUSE, SETTLED: the kit's own pieces, no second machinery - the network a `KitNetwork.initDense` (width
             -> 256 -> 128 -> 1, `.elu`) started by `writeDenseParams` from zimrnum's `fan_in_uniform` layers (a
             stream of its own, from the learner's seed); its normaliser read where the world model's is, through the
             first layer's input affine (`zn_mlp.inputAffine`), so its forward and - for S4.4f - its inputs' gradient
             both read through it; and ONE FOLD of running moments for both (`zn_mlp.latFoldBatch`, two passes and
             `latPooledMoments`, its batch duck-typed and checked by `requireFoldBatch`): the world model's statistics
             (`FoldedTransitions`, bit for bit as before) and the critic's inputs (`CriticInputColumn`);
           - `zn_mlp.lat_critic_moments`: a thread a column, the rollout's (H + 1) x rows inputs pooled into its
             moments from XMimic's start until 2e8 rows, then the affine (mean, 1 / sqrt(var + 1e-2^2)) - a fold of no
             rows writes the affine alone, as at a start;
           - `RewardCritic` (now `init`) holds the network, its parameters' range (for S4.4e's optimiser), the moments
             and the affine, and the values' application over every state, forward only; the learner builds it with
             the extras (`buildExtras`), straight after SuperTrack critic's parameters, saved with them
             (`StateHeader.reward_critic_parameter_count`, and `reward_critic_updates` for its fit);
           - `LatentKit.criticValues`, after the policy's step as XMimic orders its update: the normaliser given the
             rollout, then V(s_0) .. V(s_H) on the new affine, their mean and deviation in the log
             (`DeviceStats.reward_critic_value`);
           - THE DEVICE's START CHECK: the reward's sequence gains the normaliser on the critic's inputs.
           Tested: the normaliser by itself - two batches pooled against f64 moments of every row so far, a column that
           never moves read at a spread of 1e-2, a third batch past the limit leaving the moments, a fold of no rows
           writing the affine alone; on the learner - XMimic's start after `init`, then after one update every
           column's moments the rollout's own and every value the host's network on the normalised input (0 apart on
           the CPU twin), the log's mean theirs; the robot family (851 passed with the measurements, none failed); the
           kit's start check on lavapipe, every sequence; `zbuild check`, lint.
    S4.4e BUILT AND TESTED (Nov 25): ITS RETURNS AND ITS FIT.
           - THE RECURRENCE: `zn_mlp.value_lambda_combine` gains a soft-done block (`value_dones_off`, 0 for none):
             each step's trace and next value times 1 - d - XMimic's `gae` in the advantage form, both critics one
             kernel; SuperTrack critic's numbers unchanged bit for bit (no block given);
           - THE REWARDS: `latStepReward`, the one sum the survival's walk and the critic both read (the tracking total,
             the contact term, the joints' excess and the action rate at their weights); `lat_critic_rewards` writes
             it times a decision's seconds, [step][row];
           - THE FIT's NETWORK USE: `kit_mlp.ApplicationUse.fit` (and `LayerBackward`, what each layer's backward
             computes): the backward to the parameters alone, the first layer's inputs' gradient - 855 wide at Geno -
             neither reserved nor computed; the three application constructors one body (`applicationFor`);
           - `RewardCritic.Fit` (lambda 0.918, 5 epochs, 4 minibatches, clip 1, Adam 0.9 / 0.999 / 1e-8) and its
             regions: rewards, returns, the running advantage, every epoch's order (a table uploaded once a fit, drawn
             by `zimrrl.MinibatchOrder` from a stream split by the update, so a resumed run draws the same), a
             minibatch's inputs and returns (`gather_rows`), the fit application and its own `ClippedAdam`;
           - `LatentKit.trainRewardCritic` - values, rewards, returns (`criticReturns`), then `fitRewardCritic`'s 20
             steps; the learner calls it after the policy's step at the world model's rate as it stands (XMimic's
             critic shares the world model's lr, 4e-4, on the same cosine), counting `reward_critic_updates` for
             Adam's corrections; `criticValues` leaves the policy's step;
           - the log: `reward_critic_target` (mean, deviation), `reward_critic_error` (before the fit, on states it was
             never fitted to), `reward_critic_loss` (the last minibatch's);
           - THE MINIBATCHES' TAIL: XMimic drops n mod 4 transitions an epoch (`perms[:, :mb * 4]`); ours keeps a short
             last minibatch. With rows a multiple of 4 - every recipe - the two are the same.
           Tested: on the learner after one update - the rewards the reward block's terms at their weights (to 1e-6),
           every return XMimic's recursion on the host (4e-8 relative; the survival down to 0.55, so the dones cut),
           the log's returns and pre-fit error theirs, the fit's 20 steps counted and the network moved (pre-fit error
           0.028, the last minibatch's loss 0.0046); the values against the host's network at the weights before the
           fit; a fit application's gradients equal, bit for bit, to the full backward's (itself checked against
           zimrnum's graph), with the inputs' gradient's region gone; the kit's start check's 20th sequence (rewards,
           returns with dones, gathers) on lavapipe at 1.1e-6; the robot family, check, lint, the layout.
    S4.4f BUILT AND TESTED (Nov 25): ITS BOOTSTRAP. S4.4 IS WHOLE.
           - `rbt.superMimicCriticErrorsBackward`: the view's gradient into the character - each body's place, and the
             root's place and turn through the heading psi, the anchoring's turn phi and the reference's turn's two
             axes ((R_root G_c) x (R_ref e_c)) - written to the tracking gradient's sinks;
           - `zn_mlp.lat_survival` starts its walk from B = gamma^H V(s_H) / dt where given (`lat_bootstrap_off`),
             and writes the value's own gradient, loss_weight alive gamma^H / dt - minus alive gamma^H over the rows,
             XMimic's; `lat_critic_bootstrap_bwd` takes the input's gradient into the last state: its features
             directly, the view through `ImaginedBodiesGradient` (its root's pose added to the reward's,
             `finishAdding`), the goal held;
           - `RewardCritic.bootstrap` (an application over the rows, back to its input) and `bootstrap_gradient_at`;
             `criticBootstrap` in `rewardSurvival` - the critic before the update, its normaliser not yet given the
             rollout - and `bootstrapGrad` after `rewardGrad`, the critic's weights held (`ParameterGradients.none`);
           - the log's `reward_critic_bootstrap` (mean, deviation).
           Tested: the view's backward against central differences, near and far, the reference turned away (every
           body's place and turn; the velocities and the bodies' turns take exactly nothing); the policy's gradient
           with the bootstrap against central differences of the whole loss, the value read again from every moved
           rollout - its share of the gradient 0.38, the slopes within 1.2e-4 - and through the view alone (share
           0.16, within 1.5e-4); the learner's bootstrap the host's network at the critic's starting affine and
           weights (to the bit); the start check's 21st sequence on lavapipe at 1.1e-6; the robot family, check, lint.
           THE HORIZON's LAST FALL, from the survival's own example: without a value past the horizon, the last
           state's termination has no gradient (rewards 1, 2, 3, terminations 0.1, 0.5, 0.2: gradients -3.5, -2.7, 0),
           the state a fall happens at still earning its reward; with B = 4 the gradients are -5.1, -5.58, -1.8. The
           second night's reward ran without a critic: no window ever taught its last decision to stay up (B99).
    BUILD  - `Act.elu`, its derivative taken from its output (S4.4a);
           - a dense 256-128 ELU critic with one scalar head and no target copy, no layer norm, torch's default start
             (weights and biases uniform within 1 / sqrt(fan-in)), its last layer not zeroed (XMimic's `critic_init`).
             Its input is [features | goal | the root's error | the bodies' anchored errors | the reference's turn],
             with its own running normaliser (`lat_world_moments`' pattern; eps 1e-2, frozen past 2e8 samples), updated
             at each policy update from the rollout's H + 1 states BEFORE its targets are computed;
           - its fit after each policy update, on that update's own rollout, its states detached: the targets the
             lambda-return with the soft terminations as dones,
                 R_t = r_t + gamma (1 - d_t) ((1 - lambda) V(s_t+1) + lambda R_t+1),   R_H = V(s_H)
             for the states s_0 ... s_H-1 (XMimic's `gae`; the official's `gae_returns`, the same numbers), gamma 0.983
             and lambda 0.918 a decision (`value_lambda_combine`, one head). The fit is 5 epochs, each a fresh
             permutation in 4 minibatches, of squared error; Adam (0.9, 0.999) at the base rate, never the policy's
             boost; its gradient bounded at 1;
           - its value bootstrapping equation (1) at the horizon - gamma^H c_H V(s_H), the critic as it was before this
             update's fit, its gradient through V's input into s_H and on into the policy, the critic's own weights
             still. NO CLAMP: the official clamps the value and the targets at the most a state can earn over
             1 - gamma; BlinkMimic and XMimic do not, and the foundation follows them. `Options.policy_bootstrap` (on)
             drops that term, and the critic's fit with it, for the foundation's first ablation (V3);
           - ours, the two-hot ensemble with target networks fit on real transitions, kept as an option, a "+X" (T11).
    TESTS  GAE against a host recurrence; one minibatch's update against a host fit; ELU's forward and backward.
    CHECKS test-gpu_learn_tests; test-robot_track_resident_tests.
    TUTOR  "The critic".
  S4.5 THE ACTION, THE RECIPES, THE FULL GATE.
    BUILD  - `Options.rollout_sigma`: the imagined rollouts' noise, apart from collection's - 0 under SuperMimic's
             action;
           - THE ACTION's SCALE PER JOINT (5.7 X8, Simon, Nov 23): each dof's a quarter of its torque limit over its
             servo's gain, BlinkMimic's rule; `rbt.applyAction` taking a scale a dof, the fleet's a table;
           - THE RULE: `.super_mimic_reward` becomes the only objective, and SuperTrack's squared distances go. CAPS
             and the action's price stay as options of ours, off (T1's), as do the stiffness per limb and the filter;
           - the first check's recipes leave the tree (they are kept in git and in their results);
           - the second check's two recipes: limb_stiffness off, the filter at 1 (none), and the reward, termination,
             survival and critic on, each stopping after 300 training rounds (V2);
           - the test that reads the foundation's recipes reading the new ones.
    CHECKS THE FULL GATE: lint-fix and lint; doc-folds, doc-gate, and doc-pages in release; `zig build test` and
           test-robot_track_resident_tests; vk-host-test; the page with every kernel (`zbuild cartpole-duel
           -Dplatform=web -Dmode=release`); the trainer's `--layout` on the new recipes.
    TUTOR  "The action".
    STATE (Nov 25, 5.16): `rollout_sigma` BUILT (5.15); the recipes, the gate and the package done for the third
           night; THE SCALE PER JOINT DECLINED, with the numbers (5.16's X8 READ AGAIN); THE RULE (S4.5a) open, for
           Simon.
  THE SECOND CHECK (Simon's): its two seeds to iteration 300, against the first check. (Nov 25, 5.14: read from the
    third night's control at its two seeds, at its iteration-300 row; the second night's evidence on the filter -
    5.13's 2 - makes the filter at 1 the foundation's and the filter's gain the night's question.)
    PASS: the bar's 300 row - falls under a tenth of the training episodes' ends and the imagined survival over 0.95.
    READ AS (5.7 X6, Simon, Nov 23): the falls as a rate - the log's failures over its steps watched, in falls per
    character-second - over iterations 250 to 350, where one row of the share of ends reads the time limits' phase.
    BlinkMimic's logs hold no such rate; its share of ends over its episodes' mean length estimates one, roughly (the
    same timeouts bias it): 0.034 a second over 250 to 350, 0.012 over 550 to 650. PASS: at most 0.034 over 250 to
    350, and the imagined survival over 0.95 at 300.
    Also, the episodes never shorter than the servo's (its warm-up level) after iteration 100, and the world model as in
    the first check. The bar's tripwires (5.4) watch it once built; until then it is read by hand.

### 5.3 S5 to S9 (12 turns)

  S5 THE INTEGRATING STEP (v3's I5: the official's `MaxCoordRepresentation`, in our features). SIZE 4.
    REPLACED (Simon, Nov 23; 5.7 X3) by XMimic's reduced state - the physics' coordinates and rates, the bodies by
    Geno's tree - SIZE 8, after B36 has measured the imagined bones. The text below is kept for its checks, which carry
    over: (a) becomes the tree's integration against the physics', (b) and (c) as written.
    WHAT   The world model predicts, per body, its velocity's and its angular velocity's change in the root's frame:
           6 a body, 144 at Geno against today's 387. The step integrates the rest, as `apply_prediction` does:
           - the velocities: v' = v + dv, w' = w + dw;
           - the poses' rates: v + c dv, w + c dw, with c = (n + 1) / (2n) = 0.75 at n = 2 physics steps a decision.
             That is semi-implicit Euler's exact weight for a velocity ramping across the steps;
           - the positions: relative to the root, plus the rate relative to the root's times dt, in the old root's
             frame;
           - each body's two axes, turned by Rodrigues by its rate times dt;
           - the root's world pose, carried through the rollout as an auxiliary state (the root target's integration,
             now every body's);
           - everything turned into the new root's frame;
           - the up, from the new root's rotation;
           - each body's height, from the root's height and its position along the up.
           The output's moments (S1 (b)) then become the residuals'. The integrating step is the default;
           today's change form stays as `Options.world_step = .change` for the foundation's second ablation (V3).
    D3 AT S5: whether the root's height is then integrated with the rest, as the official's is, or still the predicted
           feature. S5's first turn settles it by check (a): the integration's own height error over 20 decisions. Under
           `.change`, D3 stands as it is.
    ONE DEFINITION: the step on values in robot.zig, with the kernel calling it; its backward by hand (Rodrigues', the
           frame change's), checked against zimrnum's graph of the same arithmetic.
    CHECK  (a) given the physics' own dv and dw, the integration reproduces the physics' next features within a bar
           measured over a recorded corpus: the integration's own error, per group.
           (b) the kernel against zimrnum's graph, forward and backward.
           (c) the open-loop error at 8, 16 and 32 decisions on held-out windows, against S1's change form: the number
           that keeps it.
           SEEN TO FAIL: with c at 1, (a)'s error grows; with the frame change left out, (a) and (b) fail.
  S6 THE GOAL WINDOW AND THE ACTOR's FORM (v3's I8, in BlinkMimic's form). SIZE 5.
    WHAT   - The goal: the next 6 reference frames (0.2 s), each relative to the reference's own heading at the current
             frame - the root's displacement and rotation, its local velocities, the servo's targets and their rates
             x 0.1 - held at the clip's last frame, never running into the next clip.
           - An encoder takes it to a tanh latent of 32: one pass over every step's goal before the rollout, and its
             backward once after (XMimic's hoisting).
           - The decoder works over the latent and the state's features: ELU, torch's initialisation, the last layer
             x 0.01 with its bias 0, over the reference-action skip.
           - THE WIDTHS are BlinkMimic's, 2048-1024-512-256 each, where the arena holds them at pi's batch. They are
             halved before the batch is: the batch is what XMimic measured, and its widths nobody has.
           - THE OPTIMISER is XMimic's: MuonAdam on every hidden matrix of the encoder and the decoder (every linear
             layer's but each network's first and last), Adam's betas (0.9, 0.95) on the rest, the global bound 1, and
             BlinkMimic's element clip 0.1.
           - Those matrices are RECTANGULAR (2048 x 1024, 1024 x 512, 512 x 256). Muon takes a (rows, columns) shape,
             iterates on the wide orientation as torch does, and steps at 0.2 sqrt(the longer side).
           - `Options.policy_muon` then goes (THE RULE).
    CHECK  - the gathered goal rows against the tables by hand, at a clip's end too. SEEN TO FAIL without the hold (the
             next clip's rows);
           - the encoder's gradient against zimrnum's;
           - rectangular Muon against torch's algorithm in f64, tall and wide;
           - `--layout` at the widths chosen.
  S7 THE STARTS BEFORE RECENT FAILURES (v3's X7, BlinkMimic's `--fail_reset 0.3`). SIZE 1.
    WHAT   - At each terminated episode, the bin it ended in gains a running average of terminations: 0.9 old, 0.1 new,
             every bin x 0.999 at each ending.
           - 30% of starts are drawn in proportion to it, shifted a bin earlier within its clip.
           - The bins' returns are discounted 0.983 a decision: XMimic's 0.99 a 50 Hz step, in seconds.
    CHECK  the mixture's shares and the table, against a hand computation on a fixed list of terminations.
    BUILT (Nov 25, turn 8, 5.16): XMimic's `step_tail` and `sample_frames` read again and followed - every bin's rate
           kept at 0.999 at each decision that ended an episode, then each bin where episodes ended moved a tenth of
           the way to the share of them that failed (their mean, as `_bin_ema_w` takes it, not one after the other);
           the rate counted at the bin an episode ENDED in; a start drawn by the next bin's rate, the clip's first bin
           keeping its own (`bin_prev`); 0.3 of the starts by them, normalised within the clip, SuperMimic's mixture
           where none failed. `rbt.StartCurriculumRule`'s `failure_share`, `failure_memory`, `failure_keep`;
           `startBinFailureAfter`, `failureWeightOf`, `binOfFrame`; the CPU fleet's `countEndingInBin` and
           `foldStartBinFailures`; the device's three arrays in the host's window, folded in `curriculum_round`.
           The learner's curriculum on by default, bins of 1 s discounted 0.983 a decision.
           TESTED: the rule by hand; the twin against the fleet bit for bit, two failures in one bin; the device
           against the twin on lavapipe (the tracking check's fifth bin array).
  S8 HALF OF THE WORLD MODEL's BATCHES MIRRORED (v3's I15, BlinkMimic's `--wm_mirror 0.5`). SIZE 2.
    WHAT   Half of each batch's windows are mirrored in the gather, by a map built once on the host:
           - each body's numbers from its partner's (`CaptureMirror`'s pairs);
           - positions and velocities reflected across the root's sagittal plane;
           - angular velocities reflected as axial vectors;
           - the two axes through the reflection, with each body's rest correction;
           - heights kept, and the up reflected;
           - the action's offsets from the partner joint's;
           - the reference row the mirrored clip's at the same frame (the variants list each clip beside its mirror
             image).
           A run without the mirrored variants is refused by name. Geno is symmetric since Nov 16, so a mirrored record
           is Geno's own physics.
    CHECK  - the map applied twice is the identity;
           - A MIRRORED WORLD STAYS MIRRORED: two worlds, one started at the other's image and given its mirrored
             actions, stay each other's image after many decisions, within a bar measured on the twin. SEEN TO FAIL
             with the angular velocities' sign;
           - the unmirrored half to the bit (R7).
    DECLINED (Nov 25, turn 11; Simon: "We already have mirrored clips. Maybe we dont need more mirroring?"). The
           batch mirror is XMimic's way to symmetric data where its clips have none: XMimic plays its clips as they
           are (nothing in its motions mirrors one), and BlinkMimic's `--wm_mirror` is off by default - XMimic's
           config turns it on. Our nights play every clip beside its mirror image (`.variants.mirrored`), so the
           replay is left-right symmetric in distribution already, and the policy trains on the mirrored motions
           too, which a mirrored batch never gives it. What the batch mirror would add - each transition's exact
           image - is the world model's, and the world model is not where we lag: its loss in its units reads below
           the bar at every row on the second night (5.4's REPORT's BAR), its falls above it (B113). No mirror map is
           built; the mirrored variants stay required of a night's task, as they are.
  S9 THE GOAL's ROOT, as the official actor's: the root target's rotation alone, its position a "+X" (T7). A goal option
    and a recipe line. SIZE 0.5.

### 5.4 The foundation's runs (3 turns of tools, then a night)

  FIRST, WHAT THE LONG RUNS NEED:
    THE BAR's TRIPWIRES (C5; not built). A run that has not reached a milestone by twice its iteration stops itself:
      falls under a tenth and survival over 0.95 by 600, the judge's return over 0.5 by 1,000, success by 3,000. A
      policy whose training episodes are shorter than 0.8 of the servo's from iteration 200 on stops too - not from
      100, as first written: the first check's policies were level with the servo at iteration 100 (54 and 52
      decisions a loss against its 55), and that rule would have stopped both. `lab.Tripwire`'s reasons gain them; the
      first night's curves set the bars where the bar's own rows say little. SIZE 1.
      READ AGAINST THE SECOND NIGHT (turn 10), NOT BUILT YET: at these bars run 07 (no filter) stops at 600 - 0.21
      falls a second around 500 - and its verdict, the filter's evidence both ways, is lost with it. A night's
      ablations are read for how they learn, so the tripwires are for the long runs alone: a control
      (`bar_tripwires`, off by default), set from the third night's curves, built with the long runs (K6).
    THE REPORT's BAR. `geno_trainer --report=` prints the bar's rows beside each run's own, at the same iterations.
      SIZE 0.5.
      BUILT (Nov 25, turn 10): `lab.BarRow`, `RunsReport.bar` (BlinkMimic's six rows, a defaulted field) and
      `writeBar`, after the judge by iteration: W loss and W at step 8 in its units and the imagined survival - each a
      run's log's mean over the 100 iterations around the row (`ReportRun.meanAround`) - the training's falls a
      character-second over them (`fallsPerSecondAround`), and the judge's mean normalised return at the row with the
      clips not completed (`wholeReturnAt`). A mean of exactly 0 is a number not measured, a dash. READ ON THE SECOND
      NIGHT (01, 03): the world model's loss in its units below the bar at every row (0.16 and 0.13 at 300 against
      0.33; 0.07 and 0.08 at 500 against 0.28) - alike in kind, not to the digit; the falls above it (0.126 and 0.061 a
      second over 250 to 350, against its 0.034); the judge's return above it (0.63 and 0.74 at 300, 0.73 and 0.94 at
      500, against 0.004 and 0.56) - our four clips, its forty (B113).
    THE BOOST's RETURN TRIGGER (S3's rest). A device tally of the finished training episodes' normalised returns:
      each episode's rewards over its decisions x the largest step reward, as XMimic computes it. It is read once a
      round and averaged over 50 iterations; at 0.75 the ramp starts, with the bound of 1,400 kept. It means something
      only under SuperMimic's reward (S4).
      READ (5.7 X5; again Nov 24, 5.11): it fired at iteration 1,050 in one seed of five, and the bound of 1,400 in
      the four others - after 300, so it stays here. SIZE 1.
    THE ABLATIONS' LAST OPTION (V3). `Options.world_loss_units = .clips`: the world model's loss weights all 1 in the
      clips' normaliser's units - SuperTrack's loss, S1 (a)'s form before Nov 21 - with S1's output and inputs kept, so
      that the ablation changes the loss alone. Its test: the loss with `.clips` equals the plain mean square in the
      clips' units, which the log still carries (`world_model_loss`). SIZE 0.5.
  THE RUNS: the foundation, S0 to S9, two seeds, each to success or to its tripwires - `stop_after_training_rounds`
    3,000 at most (V2).
    - At the 5060's 6 s a round (validation on, half the machine), iteration 1,500 is about 2.5 hours a seed, and more
      with S4's and S6's networks: a night for the pair.
    - READ: every row of the bar; the scoreboard (section 0) at success; and the gap between the seeds, which every
      "+X" is read against (C6).
  THE FOUR ABLATIONS (V3): which of the reference's parts matter for Geno's body. Each is one change from the
    foundation's recipe, one seed, to iteration 500 - where the bar's rows have parted (W 0.28, survival 0.99, the
    judge's return 0.56) - with a second seed where its curve lies inside the foundation's two:
    - WITHOUT THE CRITIC's BOOTSTRAP: `policy_bootstrap = false` (S4.4);
    - WITHOUT THE INTEGRATION: `world_step = .change` (S5);
    - WITH SUPERTRACK's WORLD-MODEL LOSS: `world_loss_units = .clips` (above);
    - WITH THE OLD ITERATION: the three hours' run 2's round by recipe fields alone - collect 16, then 16 updates of
      each network on 1,024 rows, both rates 2e-4, no boost - so it needs no code. The warm-up, the windows and the
      starts are S2's, and stay.
    About 50 minutes each at the 5060's 6 s a round: with the two seeds, the foundation's night.

### 5.5 Our ideas on top, each a "+X" against the foundation's two seeds (C6)

They come in this order: the planning and the flow offset are built on what the foundation gives them - its world
model, its objective and its critic. Each item is planned turn by turn once the one before it has been judged.
  T1 OUR ACTION: the stiffness per limb; DReCon's filter at 0.25, with the action rate's penalty kept; CAPS's
     smoothness. One run each.
     The filter's run adds the previous applied action to the world model's input (T16, 5.7).
  T2 THE MODEL PLANNER ON THE FOUNDATION's OBJECTIVE. EfficientTDMPC's search around pi through W, its candidates scored
     by equation (1): the same reward, survival and critic at the horizon's end. The characters that plan are those
     whose survival over the next steps is lowest - one definition of danger, in place of `planningHazard`'s.
  T3 THE PHYSICS TEACHER WORTH ITS LABELS (v3's I25, its second half).
     - Its lookaheads are scored by S4's reward on the real states, with the critic's value at their end.
     - More search: rounds of the cross-entropy method about the elites, candidates drawn correlated along the joints'
       synergies, and a warm start that duplicates the baseline redrawn.
     - The planners start where the training fails (S7's table).
     - Its labels are a "+X" before the world model answers, and the flow's data after.
     - THE FIRST NIGHT (5.8): whole-action plans stop teaching once the policy passes the servo, and their labels alone
       made the policy worse than it; T3 runs again only on B52's plans, its labels at B56's share.
  T4 THE FLOW OFFSET on the foundation's averaged policy: trained on the plans that beat it, FlowDPG through W. The
     deployed actor is pi + F, with F's own slow average.
     - THE FIRST NIGHT (5.8): the flow actor collapsed (02, 05), worse than the servo from the first quarter to the
       last; T4 runs again only with B55's lanes.
  T5 THE SKIP HEAD ON THE NORMED TRUNK: a second last layer over the normed form's last hidden layer. Then pi through
     skips. PLACED (Simon, Nov 24: "continue in the most logical order"): right after S5's reduced state - which
     changes what the world model predicts, so a skip head built before it would be built twice - with B32's
     disagreement first as a diagnostic: logged beside the one-step chain's real error on recorded windows, to see
     whether it predicts the error before it is let to end a rollout. Then the reward and the survival over a
     multi-decision step (each skip's reward k times its end state's, discounted a decision at a time, its action rate
     once a held action), and the policy through skips. 5.12 proposes what the skip head grows into (J1 to J7): the
     jump's reward and survival as heads, its consistency under the policy rather than a held action, and the
     model's doubt setting where the critic takes over.
  T6 RECOVERY, THE TERMINATION PROBLEM, WITH XSOMA's RECIPE FOR BALANCE.
     - The episode lives on past SuperMimic's termination (aftermaths, returns), and the pushes come back.
     - For the windows after a loss, XSoma's choices: a horizon of a second (30 decisions); the termination exact in the
       return, its gradient from the sigmoid (straight-through); no critic in those windows; and an alive term weighed
       up.
     - The time-to-return value (`return_cost_cap`) is a "+X" on that.
  T7 THE ROOT's POSITION IN THE GOAL. InstantMimic's search chose it; the official keeps it from its actor only
     because a robot cannot measure it.
  T8 THE PROBES, XMimic's evaluation-guided resets. From iteration 1,000, a sweep every 125 iterations, the failures'
     focus 15% of the starts. The sweep runs as a lane of the fleet's worlds (64 of 1,024) acting with the averaged
     policy, with no noise or pushes, walking every clip from its first frame in turn - so no sweep stalls the training.
  T9 THE DETERMINISTIC HALF (XSoma): half the characters collect without noise. First in the long runs, where XSoma's
     failure showed after 45 minutes; sooner if the judged, noiseless policy lags the training's episodes.
  T10 THE CONTACT TERM (D2; InstantTrack's 0.25). In S4 as S4.2c (5.7 X1, Simon, Nov 23).
     - Each foot's contact against the reference's. The sim's contact is a sigmoid of the foot's height under 4.5 cm,
       width 5 mm, re-based for Geno's foot origins.
     - The foot's slip where the reference's foot is down.
     - A table of the reference's contacts per frame.
  T11 OUR CRITIC, which S4.4 keeps as an option: EfficientTDMPC's two-hot heads with target networks, on the real
     transitions of W's windows, its input gaining the root target. A value is a time to return, and that depends on
     the distance.
  FROM THE BRAINSTORM (v3's 4q):
    B5 W's BATCHES DRAWN TOWARD WHAT IT PREDICTS WORST: half of each batch from the windows whose last loss was in the
       worst quarter, a window's loss kept with its start in the books. A "+X", read on W's error on the pushes'
       windows and on the recovery probe.
    B6 THE ACTION's SHARE OF W's DATA: a log column first (5.1). If the share is under about a tenth, a "+X": a share of
       the characters collecting at a larger noise, their records the world model's alone.
    B2 THE KERNELS' CANARY DURING A RUN: the start check's sequences every few hundred rounds, on a pipe of their own,
       a failure logged with its round. After I26's answer.
  FROM THE BRAINSTORM (Nov 22, 5.1's turn):
    B7 EVERY SCHEDULE BY ROUNDS OF TRAINING. The rates' cosine (`rate_decay_hours`) and the pushes' opening
       (`pushes.full_hours`) run on the wall clock, while V2 compares by iteration and V4 runs on either GPU: at
       iteration 1,000 the faster card's run has lower pushes and higher rates than the slower's. Each schedule's
       length in rounds (`rate_decay_rounds`, `pushes.full_rounds`), the hours dropped (no old behaviour). Small for
       the first check (half an hour of an 8 hours' cosine), large for the foundation's runs: a tool of 5.4, before
       them.
    B8 THE JUDGE BY ITERATION. `judge_every_training_rounds` in place of `judge_minutes`, so the judgements fall on the
       bar's rows (100, 200, 300, 500, 1,000) on either card, and two runs' judge.csv line up row by row. With B7, no
       control of a check counts minutes but the cap and the saves.
    B10 W's ERROR IN THE REWARD's UNITS (Nov 23, S4.1a's turn). The reward's kernel scores any two states, not only a
       state against its reference: run on the world model's own rollout over recorded actions (`forwardRecorded`),
       with the recorded next states in the reference's place, it says how well W predicts in the judge's own
       measure - "W's states would score 4.7 of 5 against what happened". The features' squared error weighs every
       feature by the normaliser; this weighs them as the objective will (S4.2), so it says whether W is accurate
       where the policy's gradient will look. A log column first, read in the second check; then, if W's reward
       error stays large while its loss falls, a "+X": that error as a term of W's loss.
    B11 THE POLICY's STEP TRIED IN THE SIMULATOR (Nov 23, the hour's check). Every few hundred rounds, a few
       characters' starts are played twice in the physics from the same state - the policy's actions, and the same
       actions moved a small step along the policy's gradient through W - and their real tracking costs compared.
       If the step W recommends makes the real cost worse more often than better, the policy's decline is W's
       gradient, read directly; the boost's run (04) reads it only by elimination. Cheap: a handful of starts on the
       fleet's own worlds, no learning.
  FROM THE FIRST CHECK (Nov 23):
    B12 THE WORLD MODEL FIRST. The policies fell to 0.57 of the servo by iteration 25 while W's loss went from 5.9 to
       0.9, and climbed back as W left its plateau (iterations 25 to 75): the policy's first updates followed a model
       that could not yet answer an action. `world_alone_updates` (built) holds the policy's updates until W has had
       that many; a reproduction of SuperMimic held them for 500 iterations. A recipe line: the first night's fifth
       run, at 1,000 updates (iteration 100, the dip's end). Read against 1 and 3: the dip's depth, and the iteration
       at which the training's episodes pass the servo's.
    B13 THE TILT's SOURCE FOR THE SOFT TERMINATION (S4.3). W predicts `up` worst of its six kinds (0.66 and 0.75 at
       iteration 200, about five times its positions' error), and S4.3's survival reads the tilt at every imagined
       step. The tilt can also come from the integrated root's rotation (S4.1's pose, from the predicted angular
       velocities). N3 logs both against the recorded tilt along W's rollouts over recorded actions; S4.3 reads the
       better one, chosen on the night's numbers.
    B14 THE POLICY's STEP SCALED BY W's TRUST. B12 as a dial rather than a switch: each policy update's rate times
       min(1, a / W's recent last-step loss), so the policy moves little while the model it learns through is wrong,
       and at its full rate once W is good - without a fixed count of iterations, which depends on the recipe. Its
       constant a from the first check: W's last-step loss is about 0.9 at iteration 100, when the policy passes the
       servo. A "+X" after B12's run says whether waiting helps at all.
  FROM THE NIGHT's MACHINE (Nov 23, N1):
    B15 THE SERVO IN IMAGINATION, BESIDE THE POLICY. Each round, from a few of the replay's starts, W plays the
       servo's actions (no offsets) for the policy's horizon beside the policy's own rollout, and the reward's kernel
       (S4.1a) scores both against the reference: the policy's advantage over the servo as W sees it, every round,
       where the judge gives one every 100 iterations. Set against the judge's real advantage at each judgement, the
       gap between the two is how far the policy exploits W's errors - the first check's dip read directly, a policy
       that W says beats the servo while the physics says it loses. If the two agree, W is a judge between the
       judgements, and B14's trust can be that agreement rather than W's loss. One more forward rollout of W a round.
    B16 THE BEST POLICY KEPT. A twelve-hour run can fall late - a rate too high for its length, a model drifting - and
       its last policy is then not its best. At each judgement that beats every earlier one of the run, the policy is
       copied to `policy_best` with its iteration; the report reads best beside last, so a fall is seen as their gap
       and the morning still has the best policy to watch. A copy at a judgement: N2, if the turn has room.
  FROM THE NIGHT's QUEUE (Nov 23, N2a):
    B17 THE NIGHT AS SUCCESSIVE HALVING. The queue resumes any run from its folder, so a night need not train its runs
       one whole run at a time: every recipe to iteration 500 first, judged; the better half on to 1,500; the best
       on to the deadline. More recipes tried in a night, and the hours spent on the ones that earn them. Only once
       the report's verdict (control, repeats, standard errors) can rank runs beyond their noise at 500 - else the
       halving is a lottery. A queue file naming the stages; the rounds' limit raised per stage.
    B18 A RESTART's EMPTY REPLAY. The replay is not saved: a run started again - by the queue after a crash, or the
       next night - trains the world model for its first rounds on a ring holding only the newest policy's records,
       a narrow distribution after hours of a wide one. Read in the night's logs around each restart (queue.txt says
       when): a jump in W's loss or a dip of the policy after it says so. Then either the ring saved with the state
       (large: read its size from --layout), or the updates held after a resume until the ring is as full as a
       warm-up asks.
  FROM THE JUDGE BY ITERATION (Nov 23, N2b):
    B19 THE JUDGE's ROWS AS A LEARNING CURVE WITH ERROR BARS. Every judgement has its standard error, and now every
       run is judged at the same iterations: the night gives each run a curve of nine points with error bars, the
       bar's rows. Two curves are then compared row by row, not only at their ends - the dip (100), the crossing of
       the servo (where), the slope after 1,000 - and the seeds' gap (C6) is known at each row, not once. The report
       draws it (N2c's report by iteration); then B17's halving reads its ranks off the same rows.
    B20 THE POLICY's RATE BY THE JUDGE, NOT BY A COUNT. The boost (`policy_rate_boost`) holds 4x for 1,400 rounds by
       count. With judgements at fixed iterations, the boost could end when the judged policy first passes the
       servo - the point where SuperMimic's boost is meant to have done its work - so a run that learns fast leaves
       the high rate early, one that learns slowly keeps it. Read 03 against 01 first: if the boost does nothing, B20
       is moot.
  FROM THE LADDER (Nov 23, N2c):
    B21 THE FLOW WHERE IT LEARNED. The flow's examples come from plans that beat the policy - from phase 2 the trouble
       planners', the characters in most trouble. It learns ways back; where nothing is wrong it has nothing to add,
       and its noise is all it gives. So the flow acts in proportion to the character's trouble - its offset scaled by
       the hazard the flags read (`projectedHazard`), the policy alone where the character tracks well: SuperTrack's
       tracking where it is good, the plans' ways back where it is not - the termination problem split between the
       two. A recipe setting; read against 02 on the recovery probe and the judge.
    B22 THE FLOW OFFSET WITHOUT THE LABELS. 02 teaches the policy the plans twice: as labels, and through the flow
       that corrects it. A rung beside 02: the flow learns the plans, the policy never sees a label - its whole
       gradient the world model's - and the actor pi + F carries the plans alone. If it matches 02, the labels only
       pull the policy from the world model's gradient; if it falls short, the policy needs the plans in itself.
       Needs the flow trained outside label updates (it learns in them now): a setting, then a night-2 rung.
  FROM THE NIGHT's FOLDER (Nov 23, N2d):
    B23 THE TRIPWIRES AT THE FLOW's FIRST EXAMPLES. The flow is judged only when its examples had come by the
       tripwires' first reading; in a night they come within the warm-up, in a dry run after it, so the dry run never
       judges the flow. The first reading could wait for the flow's first examples where a run has a flow that learns
       from plans - the night unchanged, the dry run then judging every network it trains.
    B24 THE FLOW's LEARNING AS ITS OWN COUNT. The tripwires infer that the flow had updates from the label updates
       after its first examples; a count of the flow's own steps (`flow_updates`) would say it directly, in the log
       too, beside the policy's and the critic's - and would make B22's flow outside the label updates visible.
  FROM THE FULL GATE AND THE REPORT BY ITERATION (Nov 23):
    B25 THE LADDER IN THE REPORT. The report marks every run against one control, while a ladder reads each run
       against the run below it (4 against 1, 3 against 4, 2 against 3, 5 against 2). A recipe naming the run it is
       read against (`controls.read_against`, a folder's name) would let one report mark each row of the judge by
       iteration against its own base - the morning's reading in one table. Derived from the recipes instead (the
       nearest by differing lines) it is ambiguous: 4 lies about as near 3 as 1. Named, then.
    B26 THE FLOW's SHARE READ INSIDE ITS RUN. A run whose actor is pi + F is judged as pi + F; judged at each row as pi
       alone too, its flow's own contribution is read at every iteration against the very policy it corrects - an
       ablation without another run, at twice the judge's time for those runs only. Read beside B22's rung: what F
       adds to a policy that learned the labels, and to one that did not.
    B27 THE REWARD's GAP AS THE WORLD MODEL's REPORT CARD. The same reward now scores the characters' real steps
       (the fleet's `super_mimic_rewards`) and the policy's imagined ones (`policy_super_mimic_reward`). Their gap,
       per round in the log, is how much the world model flatters the policy - a number in the reward's own units
       that the losses in feature units are not. A widening gap says the policy has found states the model
       mispredicts in its favour: the moment to draw W's batches toward the policy's own states (B5), or to trust
       the labels more (the phases' share). A column first; a trigger after a night shows its shape.
    B28 THE TILT FROM WHICHEVER SOURCE IS RIGHT AT THAT DEPTH. B13 compares the predicted `up` with the integrated
       rotation over a whole window; the two likely err differently with depth - the feature fresh at every step but
       noisy, the integration exact early and drifting late. S4.3's survival could read their blend by step, weighted
       by each one's measured error at that step (a table of two errors per step from the log, inverse-variance
       weights): the first steps from the integration, the late ones from the feature - or whichever the night says.
       Needs the errors by step, not their window's mean: a column per step for the first test.
    B29 THE REWARD's GRADIENT WHERE THE REWARD GOES SILENT. Each of SuperMimic's terms is exp(-e^2 / s^2): its slope
       peaks at e = s / sqrt(2) and falls to nothing past 2 s - a character far from its reference, falling, earns a
       reward whose gradient through the world model says almost nothing about the way back. SuperTrack's squared
       distance speaks loudest there. S4.2's loss, -reward, inherits the silence exactly where the termination problem
       lives. Two remedies, each a "+X" on S4.2: a small share of the distance kept beside the reward, or each term's
       log - -e^2 / s^2, whose slope never fades - past e = 2 s. Read on the recovery probe, once T6 brings the pushes
       back.
    B30 THE HEADING's AND THE ANCHOR's GRADIENT. SuperMimic re-anchors the reference to the character's heading and
       ground position before it compares the bodies, so the bodies' four terms depend on the root's yaw and place as
       well as on the bodies: `superMimicTrackingBackward` sends that gradient to the root, as autodiff would. Whether
       XMimic's differentiated reward does - or detaches the turn and the anchor, leaving the root's turn and place to
       the root's own two terms - is in its code, not its paper. ANSWERED (5.7; again Nov 24, 5.11): `_anchored_ref`
       computes both from the character's root inside the loss, with no stop_gradient - as ours does.
    B31 WHICH TERM PULLS THE POLICY. The total's gradient is the sum of six terms' - and each term's slope fades past
       twice its scale (B29), so near the reference the tight ones (the rotations, 0.4 rad) pull hardest and far from
       it the loose ones (the angular velocities, 3.14) are all that still pull. A log column per term - each term's
       gradient's length at the rolled states, as the backward writes it in passes of one term - says which part of
       SuperMimic's objective the policy is actually following, round by round. A column first; it informs B29's
       remedy.
    B9 PUSHES AIMED BY W's GRADIENT (the termination problem, T6). The world model's survival (S4) is differentiable
       in its input: the gradient of the imagined survival with respect to the root's velocity names the direction a
       push hurts most. A share of the pushes aimed along it, at the curriculum's size, finds the hardest recoveries
       without random search - an adversary that costs one backward pass of W per push. What PPO finds by trying
       states at random, the model's gradient points at; the policy still learns its way back through W, as
       SuperTrack does. Read on the recovery probe against random pushes of the same size. After T6.

### 5.6 Beside them all: the speed

No item here changes what a run learns. Each is checked against the twin, and taken up when a check waits on Simon
(C9).
  NEWTON's ROUNDS LOGGED: the device writes `newton_iterations` per world, and log.csv takes their mean and most -
    before Newton is touched.
  v3's I10: Newton's phases across the lanes, where the count says so, its budget kept.
  v3's I21: the weights' gradients after the walk, as one product a layer over steps x rows.
  v3's I6: the layers recomputed in the backward, from about 12,000 floats a row-step to 2,000 for W. This makes room
    for XMimic's full batches. Until then one `rows` serves both networks, in C1's halved form; `policy_rows` comes
    with I6.
  THE RING OF SIMULATOR STATES, the features recomputed at the gather: about three times the replay in the same memory.
    XMimic stores the state and computes its features.
  THE COOPERATIVE MATRICES: bf16 took XMimic's policy update from 41.6 to 29.9 ms on an H100.
  THE ROUND's OWN COSTS, measured in the first check:
    - half the machine (`--machine-share=0.5` rests the device after each submission);
    - Vulkan's validation (on by default in a run started by hand; `ZIMR_VK_VALIDATE=0` in the batch files).

### 5.7 XMimic's code and terrain-grounded imagination, read against ours (Nov 23)

SIMON (Nov 23): "Study xmimic and grounded terrain navigation. Find differences between what they do and what we do.
Maybe improve our plan according to what you learn."
DECIDED (Simon, Nov 23: "I agree with all if you think they could help. Add to the plan and proceed"): X1, X2, X3, X4
and X6 as proposed below, each placed where it is built - S4.2c, S4.2d, S5, S4.4 and the second check (5.2, 5.3).
THE TWO CODES:
  - XMIMIC: BlinkMimic's trainer (PRESET[main], commit d264658) rebuilt in JAX - the foundation's reference (THE RULE).
    Read whole: config, algorithm, mdp, nets, kin, rot, motion, sim, buffer, optim, and BlinkMimic's own five training
    logs (results/blinkmimic/raw: a row every 50 iterations to 3,500).
  - TGI, TERRAIN-GROUNDED IMAGINATION (Heyrman and Hutter, ETH, 2026): SuperMimic's scheme for the G1 walking over
    stairs, gaps and stepping stones. Its world model reads the terrain under the pelvis and the soles from the
    heightmap; the rewards, terminations and critic read the same map; the return backpropagated through 32 imagined
    steps is cut at touchdowns on poorly supported soles, where the critic takes over. A locomotion code, so no step of
    the foundation follows it: what it measured is evidence for choices it shares with XMimic, and the source of five
    "+X"s.
  COUNTING EVIDENCE: supermimic_vibed -> InstantTrack -> BlinkMimic -> XMimic is one line of code, so a choice all four
  make is one choice. TGI is the one independent second opinion.

WHAT WE ALREADY DO AS XMIMIC DOES (checked in its code):
  - The iteration in records: 2.5 steps of 4,096 worlds (10,240 records) against our 10 decisions of 1,024.
  - The world model: windows of 8 open loop, drawn across cuts and masked as XMimic's (S4.3f, 5.11 Y1); the
    error in the true state's frame over the increments' spread, floored at 3e-3, 5e-3, 2e-2 and 5e-2 (the joints'
    3e-3 and 5e-2); 3 x 1,024, layer norm, SiLU, the last layer zero; MuonAdam at 4e-4, betas (0.9, 0.999), the
    bound 1.
  - The policy's update: the bound 1 then the element clip 0.1, betas (0.9, 0.95); the slow average 0.995 judged and
    probed while the live weights collect with noise 0.1; the boost 4, then a ramp over 300.
  - The warm-up's 262,144 records; the horizon 0.67 s against its 0.64 s; gamma and lambda per second; the critic's
    5 x 4.
  - The reward: the reference re-anchored by the heading of the roots' relative rotation, at the character's ground
    position and the reference's height; the velocities compared without the turn; the root among the bodies.
  - B30 ANSWERED: neither the heading nor the anchor is detached (`_anchored_ref` inside the loss, no stop_gradient), as
    `superMimicTrackingBackward` has it.

THE DIFFERENCES, AND WHAT EACH CHANGES:
  X1 THE CONTACT TERM IS IN XMIMIC's IMAGINED REWARD. `contact_reward = 0.25` is the config's default, and the policy's
     loss passes it to the reward (algorithm.py, `w_contact=c.contact_reward`): each foot's contact - a sigmoid of its
     height under 4.5 cm, 5 mm wide - against the reference's, and the slip where the reference's foot is down. So
     InstantTrack's term is part of BlinkMimic's PRESET[main], and THE RULE puts it inside the foundation, where D2 put
     it after S4 (T10). DECIDED: T10 becomes S4.2c, beside the action rate.
  X2 THE JOINT-LIMIT TERM ON THE IMAGINED STATES. XMimic's reward charges -2 x each joint's excess past 0.9 of its
     range on every state, the imagined ones included. Ours has it on the fleet's (`superMimicJointLimitExcess`, the
     same -2 and 0.9), and S4 leaves it out of imagination. Geno's joints are balls with rotation boxes: a joint's
     rotation is its body's relative to its parent's, both read from their two axes, and its excess per box axis past
     the box, as the judge's (Nov 24: not past 0.9 of it - the 0.9 is the hinges'). DECIDED: S4.2d, its gradient
     through the axes by `fromTwoAxisBackward`.
  X3 THE WORLD MODEL's STATE. XMimic's world model works in the physics' own reduced state S = (p, R, v, w, q, qd):
     - its input the invariant form - the root's tilt as 6D in its heading's frame, v and w in the root's frame, q and
       qd - with the action and the normalised sim context;
     - its output 12 + 2J increments: the velocities' changes, and the positions' and rotations' residuals over a
       semi-implicit drift dt ((1 - W) v + W v'), W = 5/8 = (n + 1) / (2n) for n = 4 physics substeps;
     - the reward's bodies by forward kinematics (kin.py): every imagined pose is one the skeleton can take, its limbs
       attached and its joint limits readable.
     TGI does the same, without the drift. Ours predicts the max-coordinate features as changes - each body's position,
     two axes, velocity, angular velocity and height in the root's frame, 387 numbers at Geno - and S5 integrates them,
     as the official's `MaxCoordRepresentation` does.
     WHAT THE FIRST CHECK SAYS: the root's tilt (`up`) is what our world model predicts worst (0.66 and 0.75 in its
     units at iteration 200), the heights next. In the reduced state the tilt is integrated from w, and every height
     follows by kinematics.
     DECIDED - S5 IN XMIMIC's FORM, in place of S5 as written (5.3):
       - Geno's tree on values in robot.zig: each body's world position, rotation, velocity and angular velocity from
         the root's pose and velocities and each ball joint's rotation and rate; its backward by hand, against central
         differences, as `superMimicTrackingBackward`'s;
       - the records the physics' 99 coordinates and 75 rates (174 floats against 387), the invariant form built at the
         gather - 5.6's ring of simulator states by the same road;
       - the step: XMimic's increments at Geno's drift weight 3/4 (n = 2), and its backward; the loss in the true
         state's frame over the increments' spread, floored;
       - the reward's bodies from the tree: S4.2's sink feeds the tree's backward in place of the features';
       - the policy's input, S6's question: the bodies' features computed from the tree, or XMimic's proprioception.
       GAINS: a skeleton that cannot come apart in imagination; 12 + 6 x 23 = 150 outputs against 387; the records
       under half; X2 direct; D3 retired (XMimic integrates the height with the rest). COSTS: about 8 turns against
       S5's 4, and S4.1-S4.2's bodies moved from the features onto the tree. AGAINST IT: the official's MaxCoord form,
       and a first check that passed on the features.
       THE EVIDENCE TO TAKE FIRST, cheaply (B36): how far the imagined skeleton actually comes apart over the policy's
       horizon. Bones that stay within a centimetre leave X3 a matter of following the reference; bones that open by
       several make it a matter of what the policy learns from.
  X4 THE CRITIC's INPUT. XMimic's: the invariant state, q_ref - q, every tracked body's anchored error in the heading's
     frame, the root's error, the reference's rotation relative to the root (6D) and the sim context. S4.4's: [features
     | goal | the root's error]. DECIDED: S4.4's input gains the bodies' anchored errors - the reward's kernel has them
     - and the reference's rotation relative to the root.
  X5 THE BOOST's TRIGGER, IN BLINKMIMIC's LOGS: the policy's rate left 4x at iteration 1,100 in one seed (its training
     return at 0.75 by 1,050) and at the bound of 1,400 in the four others (0.75 reached at 1,500 to 1,700). The bound
     alone, as built, is four seeds in five: the trigger stays in 5.4, after the tripwires.
  X6 THE BAR, FROM THE SAME LOGS (five seeds' means):
       iteration                       100     200     300     400     500     600     1,000   2,000
       falls' share of episode ends    0.97    0.85    0.058   0.18    0.041   0.13    0.052   0.007
       imagined survival               0.60    0.91    0.961   0.974   0.990   0.996   0.997   0.999
       W's error at step 8             1.58    0.82    0.63    0.57    0.51    0.36    0.31    0.26
       the policy's gradient length    2.25    1.24    1.52    0.93    0.81    0.72    0.74    0.52
     THE FALLS' SHARE SWINGS WITH A PERIOD OF 200 ITERATIONS (0.58 at 250, 0.06 at 300, 0.24 at 450, 0.04 at 500): 200
     iterations are 500 steps, the length the episodes approach (486 at iteration 900). Episodes whose time limits end
     together make the rows at 300, 500 and 700 mostly timeouts - the likely reading. The second check's "falls under
     a tenth at 300" meets one of BlinkMimic's lucky rows. DECIDED: the second check reads the falls as a rate -
     falls per character-second over iterations 250 to 350 - beside the imagined survival, which is smooth in every
     log (0.961 at 300); the share of ends stays a log column.
  X8 THE ACTION's SCALE PER JOINT (found Nov 23, after the decisions). XMimic's action is scaled joint by joint
     (`meta.json`'s `action_scale`, from BlinkMimic's robot: 0.35 to 0.55 rad a unit - as mjlab's G1 sets it, a quarter
     of each joint's effort limit over its stiffness), its target q0 + scale_j a_j. Ours has one scale for every dof
     (`rbt.applyAction`'s), so a unit of the raw action is the same turn at a finger's ball and at a hip's - and the
     action rate, the exploration noise and the policy's last layer weigh every joint alike in radians. DECIDED
     (Simon, Nov 23: "I agree"): Geno's scale per joint from its servo, a quarter of each dof's torque limit over its
     gain, as BlinkMimic's; the fleet's scale as a table (B39). Built in S4.5, with the action's other changes.
  X7 KEPT, each with its reason (section 2): no observation noise in imagination and no history (XMimic's SuperMimic
     Table A.1 noise and 10 steps); no domain randomisation; `angleBetween` by asin where XMimic's `rot_angle_sq` takes
     acos of the trace - the same angle, but acos near a trace of 3 resolves only about 5e-4 rad in f32 where asin of
     the chord stays exact, and the backward goes through `turnBetween` either way.

FROM TGI:
  EVIDENCE FOR CHOICES WE SHARE WITH XMIMIC:
    - the horizon: 64 steps (1.3 s) gave policy gradients about 10 times as long, 27% slower, no gain - 0.67 s stands;
    - Muon on the world model halved its 8-step error in a two-seed test - S1 (e) stands;
    - the policy waits 300 iterations for the world model (`--wm_only_iters`): B12's question, the night's run 07, in a
      second code;
    - Muon on the policy "learned clearly slower" (one seed, locomotion), against XMimic's Muon there. S6 keeps
      XMimic's; the Adam policy is a "+X" (T12).
  T12 THE POLICY ON ADAM, betas (0.9, 0.95), TGI's: one run against the foundation, after S6.
  T13 THE RETURN CUT WHERE THE MODEL's GRADIENT IS LEAST TRUSTED (TGI's event-gated return). The objective becomes the
      recursion G_t = r_t + gamma (1 - d_t) ((1 - l_t) V(s_t+1) + l_t G_t+1), with l_t = 1 except at an event, where
      the critic's value takes over. The value's gradient still flows through the state into the policy, so the cut
      drops only the model's path beyond the event. TGI's events are touchdowns on half-supported soles; on flat ground
      every sole is supported, so ours need their own signal (B32). After S4.4.
  T14 THE SCORE FUNCTION BESIDE BACKPROPAGATION (TGI's `--lr_coef 0.1`, the imagined actions drawn mu + 0.2 eps). The
      loss gains -0.1 x the mean over steps of c_t log pi(a_t) A_t, A the lambda-return advantages from the critic's
      own targets, normalised over the batch: PPO's kind of credit on the same imagined rollouts, at no simulator
      cost - the cheapest form of SuperTrack with PPO. It credits actions where the model's gradient is zero or wrong:
      past the reward's silent zone (B29), across a fall. TGI kept 0.1; 0.5 was worse. After S4.4.
  T15 THE POLICY's MIRROR CONSISTENCY (TGI's `--sym_coef 2`): 2 x the mean of (pi(mirror(o)) - mirror(pi(o)))^2 over
      the rollout's inputs, beside S8's mirrored windows, by S8's maps.
  T16 THE WORLD MODEL READS THE PREVIOUS APPLIED ACTION UNDER A FILTER (TGI's input "under actuation delay"). The
      foundation applies the action as decided, so the state is complete. Under T1's filter it is not: the applied
      action carries the filter's memory, and a world model that does not read it is not Markov. T1 adds the input.

THE BRAINSTORM (Nov 23, from these readings):
  B32 THE MODEL's DOUBT AS T13's EVENT. The skip head and the one-step chain predict the same state k decisions on;
     where they disagree past a bar, l_t = 0 and the critic takes over - the model's own uncertainty, from a pair of
     heads the learner already has.
  B33 THE IMAGINED GRADIENT AGAINST ITS DIFFERENCES (TGI's grad_check). For a few starts, the objective's gradient with
     respect to the first action, by backpropagation and by central differences through the same imagined rollout, and
     their cosine by horizon (4, 8, 12, 16, 20 decisions). Geno's 75 action numbers take 150 perturbed rollouts a start:
     6 starts fill a batch of 1,024 rows, one forward pass. It says whether 0.67 s of backpropagation through W is still
     a direction - beside v3's other question, W's answer against the physics'. A judge-time diagnostic.
  B34 THE REFERENCE RELABELLED IN IMAGINATION (from TGI's `--imag_stand`: its world model never reads the command, so
     imagination may choose one). Ours never reads the reference either. A share of the imagined rollouts can track a
     reference other than the record's own: the same clip some frames ahead or behind - a phase error to catch up, a
     start in trouble that costs no fall - or the clip's speed variant at the same phase. Recovery practice from real
     states, free of the simulator; the critic reads the goal, so it follows. Read on the recovery probe.
  B35 THE LAMBDA-RETURN THROUGH THE MODEL (TGI's `--pg_lambda`, Dreamer's objective): T13's recursion with l_t = lambda
     at every step, the critic's gradient entering each step at weight 1 - lambda. A "+X" against equation (1)'s single
     bootstrap at the horizon's end.
  B37 THE HEADING's SINGULARITY IN IMAGINATION. The reward's anchoring turns the reference by the heading of the roots'
     relative rotation, and that heading's gradient grows as f_z / rho^2 as the root's facing turns toward the vertical:
     a root pitched past about 80 degrees moves its heading by radians for a milliradian (the end-to-end test met it
     with roots turned at random). Imagined falls pitch the root. Until S4.3's survival weighs those states down, their
     gradient can be dominated by the heading's, and the policy's bound of 1 then hides the rest (TGI's lesson at a
     sharp heightmap: clipped, but learning stalls). A log column first: the share of the policy's gradient that the
     heading carries, from the backward's own sums. If it is large near falls, a "+X": the heading's gradient faded
     by rho^2 below a floor.
  B38 THE WORLD MODEL's LOSS WEIGHED BY THE REWARD's SLOPE (value-gradient weighting, VaGraM's idea). The world model
     learns in the normaliser's units, while the policy learns from the reward's gradient: a feature the reward hardly
     reads is fitted as hard as one it reads steeply. Each feature's loss weight scaled by the reward's slope with
     respect to it - its mean square over the recorded states, from `lat_super_mimic_reward_bwd` run on the records -
     spends the model's capacity where the policy's gradient comes from. Read on B27's report card and B33's cosines.
  B39 THE ACTION's UNIT AS THE SERVO's REACH (X8). A quarter of a joint's torque limit over its gain is how far its
     target can move before the servo saturates on a quarter of its strength: a unit of action then means "a quarter of
     what this joint can do" everywhere. The exploration noise of 0.1 and the rate's -0.1 inherit that meaning - the
     same share of each joint's authority. Read on the judge per limb (the hands' and the feet's errors) beside the
     foundation.
  B40 THE RATE ON THE DEPLOYED ACTOR's ACTION (for T4). With the flow offset, the action given is pi + F, and the rate
     should charge that action's change, not the policy's alone: otherwise F can jitter unpunished. The flow's rollout
     loss (FlowDPG through W) reads the same rate, so its pair is (pi + F)_k against (pi + F)_(k-1).
  B41 THE CONTACTS' AGREEMENT AS THE WORLD MODEL's REPORT CARD. The contact term turns on a sigmoid 5 mm wide: a foot
     the world model places a centimetre off is read down where it is up. On the world model's own rollout over
     recorded actions (`recordWorldModelInReward`), each foot's predicted contact against the recorded state's - the
     share that agree, a log column beside `world_super_mimic_reward`. Below about nine in ten, the term teaches the
     policy from the model's errors rather than its feet; TGI's world model predicts its contacts with a head of their
     own (a cross-entropy at 0.5) for this reason.
  B42 THE CONTACT's GRADIENT WIDER THAN ITS VALUE. The sigmoid's slope is nearly 0 two centimetres from the height, so a
     swing foot that should land feels nothing until it is about to. Read through a wider sigmoid in the backward only
     (straight-through), the term would pull from further. Against it: TGI's `--grad_blur` - the gradient from a
     blurred heightmap - did not rescue its 1 cm training. A "+X" after B41 says the feet are predicted well.
  B43 THE CONTACT TERM's SHARE, MEASURED. In the wiring test the term at its 0.25 carried a few hundredths of the
     policy's gradient. On Geno's real rollouts, where the feet sit within millimetres of the sigmoid only at touchdown
     and lift-off, it may carry less still - or, at those instants, everything. A log column: the gradient's length
     from the contact term against the tracking terms', from the backward's own two passes. It says whether
     InstantTrack's 0.25 does on Geno what it does on the G1, before T6 or B42 lean on it.
  B44 EACH CLIP's OWN CONTACT HEIGHT, PER FOOT. The reference's contacts read each foot against its own clip's floor
     (BlinkMimic's rule), the imagined foot against one height for all (XMimic's one `CONTACT_Z`). On the test robot's
     two clips the four floors spread 6 cm, 0.073 to 0.135 m - twelve of the sigmoid's widths: one clip's planted foot
     reads down far below the height, and its swing still reads down for its first 6 cm; another's planted foot reads
     only 0.75 down. Both fight the tracking terms. Two more numbers a table row - each foot's floor plus the margin,
     from its clip - and the imagined foot is read against its goal's clip's own, as the reference's is. A deviation
     from XMimic, so its evidence first: Geno's floors per clip and foot, printed when the tables are built. If they
     spread past a sigmoid width or two, the two numbers go in. THE EVIDENCE (Nov 24, the minute's eight clips): the
     walk's, the run's and the dance's floors lie within 0.092 to 0.097 m, the get-up's at 0.064 and 0.076 m - lying,
     an ankle rides lower than standing - a spread of 3.3 cm, 6.7 sigmoid widths. A character on the reference exactly
     scores the agreement part 0.89 a foot and frame with the one height and 0.97 with each clip's own; 2.5% of its
     planted frames read up and 18% of its swing frames read down with the one height, against 0% and 1.3%. The
     misreads are the get-up's. DECIDED (Nov 24, 10.): each clip's own two heights, a deviation from XMimic's one;
     built as S4.2e.
  B45 THE SOLE IN IMAGINATION. Geno's foot body rides at the ankle and its sole is a box below. A heel strike tilts the
     foot: the heel is down while the ankle stands as high as a flat foot's. The simulator reads contacts off the
     shapes' lowest points (`rbt.bodyLowestPoints`); imagination has no shapes, but the foot box's corners are the
     model's constants, so the lowest corner of the box posed by the imagined rotation is one function over `Bodies`.
     The sigmoid then reads the sole, as the physics does, and the rule could read the reference's sole alike. Its
     evidence: how often the ankle's rule and the sole's disagree on Geno's clips, frame by frame.
  B46 THE PLANTS AHEAD. The goal says where the reference's bodies are at the next decision, not when its feet will
     touch: a touchdown is implicit in a few decisions of goals. The contact tables make it explicit and cheap - the
     next k decisions' reference contacts, 2k numbers in the policy's input. XMimic's observation has none, so it is an
     ablation after the foundation holds, beside S4.4's input.
  B47 THE JOINT EXCESS OF IMAGINED STATES, X3's evidence beside B36. The world model's own rollout over recorded
     actions, scored by the joint-limit term on bodies (S4.2d), against the records' own excess: a max-coordinate world
     model that drifts into poses no skeleton takes shows excess its records never had. One more column beside
     `world_super_mimic_reward`, from S4.2d's kernel; if it is near the records', X3's reduced state buys less than its
     cost.
  B50 THE GET-UP's FALL READ BLIND TO ITS DIRECTION. SuperMimic's tilt reads how far the root leans, not which way
     (S4.3a): lying on the front where the reference lies on its back is no fall. Its G1 clips rarely lie; the get-up
     lies for seconds, so a character may roll over, track nothing of the reference's root, and live on. The root's
     rotation term pays for it, the termination not. Its evidence first: the judge's get-up episodes where the
     character's up axis and the reference's point opposite ways for a second. Only then a termination on the up
     axes' angle in the get-up's lying frames.
  B51 THE IMAGINED SURVIVAL AS A START's PRIORITY. Each policy start's imagined survival to the horizon (S4.3b) is a
     free estimate of how close to a fall it is, the world model's. S7 aims starts at the bins where the real
     episodes failed; the survival could aim them at the records the model thinks are about to fail - more of the
     policy's starts where its imagined survival is low, weighed back by the share drawn. A "+X" against S7's.
  B49 THE TWO EXCESSES SIDE BY SIDE. The joints' excess the policy's imagined states pay
     (`policy_super_mimic_joint_limit`) beside the excess the fleet's characters actually reach, as the judge
     measures it each step: imagined far above real says the world model invents poses the physics refuses, or the
     policy leans on a model error - either way the limits term trains against something that is not there. One
     column in the judge's log; read in the second check beside B47.
  B48 THE GET-UP's OTHER CONTACTS. In the get-up the hands, knees, hips and back meet the floor, and the term reads the
     feet alone. The reference's lowest points are already in the judge's bodies (`clipReferenceBodies`); with B45's
     corners for every box, imagination could read each body's contact against the reference's. Weird for tracking,
     natural for a get-up: an ablation on the get-up clips, after B45.
  B36 THE BONES' LENGTHS IN IMAGINATION, X3's evidence. Each joint's anchor placed twice - by its parent's imagined
     pose and by its child's - and their distance, which is 0 for any pose the skeleton can take: its mean and most
     over the policy's rollout, by depth, a log column beside `policy_super_mimic_reward`. One kernel over the bodies
     the reward already poses (`ImaginedBodies`), the anchors from the model's constants. It also says where the reward
     is read off limbs the physics would never allow.
  B52 THE PLANS AROUND THE POLICY FROM THE START (the night's 4 and 5, 5.8). A whole-action plan is drawn about the
     planner's previous plan - the servo's zeros at first - and teaches only where it beats the servo: it can never
     teach a policy better than the servo, and its labels come only from the states the servo fails in. Around the
     policy in every phase, its baseline the policy's own candidate, a plan teaches only where it beats the policy, so
     the teacher keeps teaching as the policy improves and its labels stay near what the policy does. Whole actions
     go (no old way kept); T3 is reconsidered on this form alone.
  B53 THE WORLD MODEL's TWO LOSSES APART. The log's world loss is the round's last update's batch, which alternates
     round by round between a characters' batch and a lookaheads' (5.8's 3): each round's mean over its updates of
     each kind, two columns, and the candidates' offsets' median beside the policy's, to read how far from the
     characters' states the lookaheads go. BUILT (Nov 24): a tally a source (`zn_mlp.stat_loss_tally`,
     `LatentKit.WorldBatchSource`, `recordLossTally`) - each round's updates of the source and their mean loss in the
     clips' units and in its own (`DeviceStats.world_updates_on_characters` and `..._on_lookaheads`), restarted at the
     source's first update of each round; the report's last table reads them, and leaves the gate's readings blank
     where a run never measured its gate. The offsets' median is not needed: N1 draws the candidates at one
     exploration spread.
  B54 THE LOOKAHEADS NEAR THE POLICY. The candidates' noise in units of the policy's own offsets - their spread, the
     exploration's - not a fixed 0.3 rad a knot, three times the policy's typical offset: lookahead states within reach
     of the characters', so the world model's answer to an action is learned where the policy acts. One run against
     04's recipe; with B52 it comes for free (the plans are offsets around the policy).
  B55 THE FLOW's CORRECTIONS EARNED (before T4 runs again). A lane of characters acting on the base alone beside the
     flow's lane, and the flow's corrections scaled by the lanes' measured difference in failure rate - zero until the
     flow's lane fails less, beyond the errors (`robot_track.Judgement.failureRateError`'s form, from the training's
     own counts). A flow learned from a few hundred examples then cannot wreck the data it learns from, as it did in 02
     and 05.
  B56 THE LABELS BESIDE THE MODEL's GRADIENT, NEVER ALONE (the night's 5 and 6). No phase of labels alone: the labels
     at a small share from the first update, beside the policy's updates through the world model - as 03's phase 2
     ran, the part of 03 that learned. 04 shows the world model's gradient alone already passes the servo by iteration
     200. On B52's plans, a "+X" against the foundation.
  B57 THE GET-UP's FAILING START. One judged start of the get-up's 18 fails 45 steps (0.75 s) after it begins, at every
     judgement from iteration 1,000 (01 and 04 alike): its frame, its first state's lowest point against the floor,
     and its feet against B44's per-clip floors - whether the start itself is out of reach (the get-up's floor sits 3 cm
     below the other clips') before any training could save it. Evidence for B44's decision either way.
  B58 THE ANTITHETIC PAIRS (for N2). The drawn candidates in mirrored pairs about the policy, d and -d: N2's weighted
     mean then cancels the score's even part - its curvature - and the evolution strategies' estimate of the gradient
     loses half its variance for the same lookaheads. Free: half the draws are negations.
  B59 THE LOOKAHEADS' SHARE BY THE GATE. The world model's share of lookahead batches set by its own answer to an
     action: more while the gate's cosine is low, fewer as it rises - its capacity spent on the answer while that is
     the weak part, on the characters' states after. N1's second night says whether a fixed share already suffices.
  B60 A PROBE LANE FOR THE GATE. The gate needs planners only for their copies: a few characters copied each round into
     two worlds, each run one decision with its own exploration draw, measure the model's answer to an action in any
     run - the control's too - at two worlds a probe, not a teacher's block of sixteen.
  B61 THE ANSWER TO AN ACTION AS A LOSS. Sixteen candidates from one state let the world model be taught the
     difference between two outcomes, not only each outcome: a term on the predicted difference of two candidates'
     next states against the physics' - the gate's measure, made a loss. Their common error cancels, so the term
     teaches exactly the derivative the policy's gradient is read through. After N1's night, if the gate's cosine
     stays below 0.8 with the lookaheads in its batches.
  B62 THE WORLD MODELS JUDGED ON COMMON WINDOWS. Each run's world model is measured on its own characters' windows,
     which its own policy made: two runs' losses are read on different states. The servo's judged episodes are the
     same in every run - the same starts, the same actions - so every run's world model rolled over them, at the
     judge's rows, gives one yardstick for all; the judge already plays them.
  B63 THE GATE BY KIND. The gate's answer to an action pooled over all features hides which part is wrong: its cosine
     and length per kind of feature, as the loss is kept per kind - positions, rotations, velocities, angular
     velocities, heights, up. A model that answers an action well in poses and badly in velocities shows it there
     first, and the policy's gradient reads both.
  B64 THE MEAN SCORED. The mean plan's score is read to first order from its candidates', never run: a lookahead in two
     rounds - the draws, then the mean and a few draws about it at a third of the noise - scores it in the same physics
     from the same state, and the second round's best is the plan, its advantage measured. Twice the lookahead's
     physics for the planners alone; for the labels' honesty, if N2's labels teach and the first-order reading is found
     off.
  B65 THE TEMPERATURE BY THE EFFECTIVE COUNT. A fixed T gives a third of the candidates' worth to normal scores, but
     one outlier - a candidate that fell - stretches the spread and flattens the rest. Each block's T chosen instead so
     the weights' effective count, (sum w)^2 / sum w^2, is a set share of the candidates: a few steps of bisection on
     sixteen numbers, the same denoising whatever the scores' shape.
  B66 A FOOT's FLOOR BY STRETCH. Each clip's own floor leaves 1.3% of a perfect tracker's swing frames read down, all in
     the get-up, whose ankles lie 3 cm lower on the floor than standing: one clip, two floors. The floor as the 5%
     quantile over a window of a few seconds about each frame - each stretch its own - in the same two numbers of the
     row, at no cost to the device. Its evidence first: the misreads by frame, against the lying and standing
     stretches.
  B67 A FLOOR ON THE SURVIVAL, AFTER T6. Under equation (1) the rewards after an imagined fall weigh c_t, near 0: the
     policy's loss learns to avoid the fall and nothing of what follows it - no way back is ever practised in
     imagination. Once T6 lets episodes live past the termination, so that the world model has seen fallen states, a
     floor e on the weight - (e + (1 - e) c_t) A_t, the termination's gradient times (1 - e) - keeps e of the way
     back's gradient while the fall is still charged in full. e = 0.05 first. Read on the recovery probe against T6
     alone; a "+X".
  B68 THE WORLD MODEL's FALLS, CALIBRATED. The world model's rollout over the window's recorded actions is already
     scored with the reward (`world_super_mimic_reward`); the same kernel's soft termination there, against the
     recorded states' own, says whether W predicts falls where they happened - a column pair, `world_survival` and
     `records_survival`, a mean over the windows. If W's survival runs well above the records', the policy's loss
     cannot see the falls it causes, whatever S4.3b weighs. At no cost: the numbers exist once S4.3b's forward does.
  B69 THE IMAGINED FALLS BY KIND. The soft termination joins two sigmoids, the height's and the tilt's; their means over
     the rolled states, `policy_fall_height` and `policy_fall_tilt`, say which limit the imagined characters cross -
     beside the judge's falls by kind (two more counts the judge would keep: which limit each fall crossed), which say
     which one the physics' characters cross. A model that
     imagines every fall as a lean while the characters sink, or the other way, misleads the policy's loss about the
     falls it should avoid. Two more numbers in the reward's block, two statistics; read with B68.
  B70 THE NIGHT AS A FACTORIAL. Sixteen runs of one change each read sixteen effects and no interaction; a two-level
     factorial of four of the same changes - the objective, the filter, the lookaheads, the labels - is sixteen runs
     that read all four effects and their six pairwise interactions, each from eight runs against eight. The night's
     1, 3, 7 and 8 already cross two. A night whose questions are about which parts work together, not alone, could be
     run that way; its verdicts need a model of the runs, not a control.
  B71 THE SURVIVAL's SLOPE WHERE IT VANISHES. A rollout whose character falls early has c near 0 at every later state:
     their rewards, the rate's pulls and the terminations past the fall give the policy nothing, and the fall's own
     termination - deep in its sigmoid, d near 1 - little more. The gradient that would have taught the policy not to
     fall there arrives only through the state where d crossed its limit. A straight-through slope past the limit
     (T6's "its gradient from the sigmoid") keeps the forward's survival and gives each fallen state the slope it had
     at the limit, so the pull back toward standing never fades with the depth of the fall. Its evidence first: the
     share of the policy's rows whose survival past the horizon is under 0.05, from `policy_survival`'s spread.
  B72 THE FALL's HEIGHT READ FROM THE FEET. SuperMimic's height gap is the root's against the reference root's: a
     character that sinks into a deep crouch where the reference stands reads as falling with both feet planted, and
     one that keeps its hips up while its feet slide from under it does not, until it lands. The gap of the root over
     its lower foot, against the reference's same span, reads a body that has gone down whatever its feet do. Its
     evidence first: the judge's episodes that end by the height while both feet are down.
  B73 THE DRIFT BEFORE THE FALL. The judge now sees, for a start that both loses the reference and falls, the decisions
     between the two: L, its loss by the task's limits, and F, its fall. A policy that fails with F - L long drifts and
     stays up - a tracking failure, the world model's or the reward's; one with F - L near 0 falls where it tracks - a
     balance failure. Their mean over such starts, and the share of starts that lose the reference and never fall, sort
     a run's failures into the two kinds without watching it. For our returns the window is the opportunity: every
     decision in it is one where a return to the reference was still possible. Two more sums in the judgement.
  B74 THE JUDGE's RETURNS. With judged episodes living past the reference's loss, a start that loses it may come back
     within the task's limits on its own, with no push: the rule `judgeEpisode` already asks in an aftermath (held
     again for `return_steps` decisions). Counted per start, after its first loss - `reference_returns` and the
     decisions each took - the judge reads the returns from the policy's own drift, the scoreboard's (d) on every clip
     at every judgement rather than in the probe's pushed starts alone. Ours is the policy that comes back; this is the
     count that says it does.
  B75 THE REPORT's SECOND RATE. The report compares runs by their failure rates, now falls: a policy near success falls
     rarely, and a rate over a handful of falls has a wide error. Losses of the reference are more frequent wherever
     the policy is imperfect; the loss rate with its standard error - the same delta method over the decisions kept,
     two more sums (each start's kept decisions squared, and those of the starts that lost it) - gives a second,
     sharper verdict beside the first. A run better by its falls and worse by its losses stays up by drifting.
  B76 THE WORLD MODEL PAST THE LIMIT. S4.3e records one fallen state per fall; imagination still rolls on past the
     limit - a rollout whose character falls at step 5 has 15 more states, every one read by the soft termination and
     the reward where the world model has never been. A few decisions of aftermath (k = 5, 0.17 s) record where falls
     go, so the states past the limit that imagination visits are ones the model has seen; the policy's loss there is
     weighted by c near 0 anyway, but the soft termination's own slope at the limit (B71) is read off them. A "+X" on
     S4.3e's one decision, read on B68's calibration: the imagined survival against the records' along the same windows.
  B77 IMAGINATION's STARTS BEFORE FALLS. XMimic draws the policy's starts uniformly over the buffer, and most records
     are far from any fall, where the survival's gradient is nothing. The books know where each episode ended and how:
     a share of the starts (a quarter) drawn among the records 0.2 to 0.7 s before a fall - the rollouts in which the
     survival's gradient lives - is S7's resets before failures moved into imagination, at no simulator cost. Read on
     the falls per character-second (the second check's measure) and the imagined survival's spread.
  B78 THE CUT's SHARE IN THE LOG. Windows across cuts weigh a cut window by its counted steps, as XMimic does: a
     batch's effective size is its counted share. That share - the mean count over the window's length, one more
     statistic of the counts the kit already stages - says how much of each batch is an episode's end; read beside the
     falls per character-second it says whether a run's world model is spending its updates on falls or on steady
     tracking, and a share falling as the policy improves is the curriculum the cut gives for free.
  B79 THE SKIP HEAD ACROSS CUTS. The skip head's batches are still drawn whole, so the head that plans the long
     lookahead never sees a fall's last steps. Its steps are blocks of `skip_steps` records, and the cut already works
     by blocks (`isCountedBlock`): a skip step counted when its last record is. A "+X" for T-arms that plan through the
     skip head - the planner's long view would see falls as the one-step model does.
  B80 A CONTINUATION HEAD LEARNED FROM THE CUTS. The counts say where each window's segment ends, and the books say
     why: a fall's reset, a push, the cap. A head on the world model predicting "the episode continues" (Dreamer's
     continue predictor), trained on every counted step with the falls' cuts as its zeros - pushes and the cap left out,
     being no failure - is a learned soft termination beside SuperMimic's two sigmoids. Ablation: the survival from
     the head against the sigmoids, read on B68's calibration; the head knows falls the sigmoids' height and tilt miss
     (a knee folding before the root drops).
  B81 THE BOOTSTRAP's GRADIENT THROUGH THE CRITIC's NORMALISER. S4.4e's gradient reaches s_H through V's input, and
     the input is normalised: dV/ds = (dV/dx) / sigma, sigma floored only at eps 1e-2. A feature that barely moves in
     the rollouts' states - a joint velocity near rest, a contact flag - has sigma near the floor, and the bootstrap
     pushes on it a hundred times harder per unit of the network's own slope. Logged by kind of feature, the share of
     the bootstrap's gradient says whether the critic steers the policy by what matters (heights, tilts, positions) or
     by its quietest inputs; if the latter, a floor by kind as the world model's (S1 (a)).
  B82 THE CRITIC's EXPLAINED VARIANCE. PPO's logs carry 1 - Var(R - V) / Var(R) over each fit's targets: near 1 the
     critic predicts its returns, near 0 it says nothing, below 0 it is worse than their mean. One more pair of sums in
     S4.4d's fit, a column beside the critic's loss - and the reading that says when the bootstrap (S4.4e) has
     something to bootstrap with, before the policy is trusted to it.
  B83 THE VIEW AS THE WORLD MODEL's REPORT CARD. The critic's view (`superMimicCriticErrors`) taken on a world model's
     prediction and on the record it predicts, over the windows' steps, says by body where the model is wrong in the
     reward's own terms - a foot's anchored error predicted 3 cm off while the hips are exact, say. One kernel already
     written, run on the windows' blocks, its difference's mean square by body into the log: which bodies to weigh more
     in the world model's loss, read rather than guessed.
  B84 THE BODIES' VELOCITY ERRORS FOR THE CRITIC. XMimic's critic reads positions' errors and the joints' (q_ref - q),
     no velocities' beyond the state's own. A fall is decided by momentum before it shows in a position: the bodies'
     velocity errors in the heading frame (3 (n - 1) numbers more, the reward's own velocity terms before squaring) are
     what a value needs to see a fall coming a few decisions sooner. An ablation on S4.4's critic, read on B68's
     calibration of the survival.
  B85 FURTHER GOALS FOR THE CRITIC. XMimic's critic reads the policy's K goal frames; ours reads one, the reference a
     decision on. A value of two seconds of discounted reward depends on what the clip does in those two seconds - a
     jump coming, a fall in the capture's own get-up - which one frame cannot show. The critic alone could read the
     references at +1, +4, +16 and +32 decisions (three more blocks the gather writes from the tables, as it writes the
     end past the horizon), the policy unchanged. An ablation on S4.4's critic, read on its explained variance (B82).
  B86 TIME LEFT IN THE CLIP. A clip's end ends the reward: a value near it is smaller, and a critic that cannot see how
     near is biased there - Pardo et al.'s time-limit bias, the fix their time-aware value. The tables do not know a
     clip's end (the reason the starts leave a decision, S4.4c); a column of decisions left a table row, the critic's
     input reading it scaled by the discount's horizon, would let the value see it - and the starts' extra decision
     could go, the goal past a clip's end held at its last frame as XMimic holds it.
  B87 THE STATE's OWN TERMS FOR THE CRITIC. The view gives the reward's position errors, not its rotation or velocity
     errors (B84), and the value's first term is the next state's reward, close to this one's: tracking quality
     persists. The reward's kernel has every term of every rolled state; the critic could read them - six bounded
     numbers and the soft termination, a state's whole reward in seven - for the start, the one state the reward
     never scores, the same function on its own frame. Cheaper than B84's 6 (n - 1) velocity numbers and in the
     reward's own units. An ablation on the critic's explained variance (B82).
  B88 THE HEADING FROM THE ROOT's REST. The critic's heading frame and the re-anchoring read the root's x axis turned
     flat: horizontal at rest for the G1's pelvis and Geno's hips (whose rest turn is about x), degenerate for a model
     whose root's x is its up. The heading of q_root q_rest^-1 is the same number for both and defined for every
     model, the rest rotation the one `rootUpAxis` reads. A robustness change, for the first model that needs it.
  B89 THE REFLEX HEAD. A second action head, unfiltered, added straight to the joints' targets, its size priced in
     the action rate's units so that it stays quiet while the character tracks: the filtered head tracks, the reflex
     answers a push. A learned K1 - the policy decides when its actions must land at once.
  B90 A WATCHED SLICE INSTEAD OF A JUDGE. 64 of the fleet's 1,024 characters act the slow average's mean, without
     noise, every round: the judge's question asked continuously at 6% of the data, its failures counted per round as
     the training's are. The judgements stay for the clip-by-clip quality and the probe.
  B91 THE GATE WITHOUT PLANNERS. A few characters branched each round - the state copied, two actions from it, the
     policy's and the policy's plus a draw at the exploration's spread, one decision each - give the model's answer
     to an action in every run, its cosine and its length (K4's instrument), at a sliver of the planners' cost.
  B92 THE ANSWER's LENGTH BY IMPORTANCE. Each window's loss weighed by how far its recorded actions lie from what the
     state alone predicts (the current policy's mean): the samples that carry an action's own effect weigh more, and
     K4's shrinkage is fought in the data the model already has.
  B93 PUSHES IN IMAGINATION (J6, sooner). Once the fleet trains with pushes (K3), the replay holds pushed transitions;
     a push becomes a column of the step it lands on, and the policy's rollouts can be kicked at no simulator cost -
     recovery practised in imagination from every start.
  B94 THE FILTER's SHARE AS A FEATURE. With K1, the share a character's filter had at its last decision joins its
     state: the world model and the policy see whether actions now land at once.
  B95 THE GET-UP's LAST FAILURES. Past iteration 500 every run's judged failures are the get-up's (B57's start among
     them): its clip weighed up among the policy's starts, a share of them drawn where the training's failures
     cluster in it.
  B96 THE REWARD's CRITIC ON THE RECORDED WINDOWS TOO. XMimic fits its critic on imagined rollouts alone, so it learns
     the world model's optimism with its returns. SuperTrack critic's second fit is on real transitions; the reward's
     critic can have one: the world model's windows, the judge's reward on the recorded states (`superMimicReward`,
     already run for the log), the soft terminations from the same fall, the inputs from the records' own frames -
     returns at a short lambda (the acting's noise is in them, 5.11), a share of its loss. Read on the pre-fit error
     of the imagined fit: a critic anchored in reality should predict the rollouts no worse.
  B97 STARTS WHERE THE CRITIC IS SURPRISED. Each fit's pre-fit error by row says which starts the critic misjudged -
     where the rollouts went worse (or better) than it expected. Kept per start record, a share of the next starts
     drawn in proportion to it, as prioritised replay draws by TD error: the policy practises where the value is
     wrong, which is where falls begin (B95, the get-up) - with the starts' importance weights, the bias corrected.
  B98 THE ORDERS ON THE DEVICE. The fit's minibatch table is drawn on the host and uploaded once a fit (H x rows x 5
     floats, 400 KB at 1,024 x 20). A keyed bijection on [0, n) - a Feistel network walked back into range, as
     TensorFlow's `index_shuffle` - names each row's place from (seed, update, epoch) on the device: no table, no
     upload. Only if K5's timing shows the upload.
  B99 THE HORIZON's LAST FALL. Without a value past the horizon, the last state's termination takes no gradient (S4.4f:
     the state a fall happens at still earns, and nothing after the horizon counts), so the second night's reward
     runs never taught a window's last decision to keep the character up. A prediction for the third night: the critic
     lowers the failures most at the shorter horizon (10 against 30), where the last state is a larger share of the
     window - and "critic off" (V3) at horizon 10 is where its absence shows first. Read it in the night's report.
  B100 THE BOOTSTRAP's TRUST, MEASURED BEFORE IT IS RAMPED. XMimic reads its critic from the first update, untrained
     (S4.4f follows it); SuperTrack critic's tail ramps in (`value_tail_ramp_updates`). The log has V(s_H)'s mean and
     deviation beside the returns' mean and the critic's pre-fit error: if the first hundred rounds show the
     bootstrap's deviation far above the returns' while the error is still near the returns' variance, the policy is
     steered by noise there, and a ramp on its weight - from the explained variance (B82) - is the evidence-backed
     change. Not before.
  B102 THE SEEDS' SPREAD AS A SHARE. One repeat's gap in a bin is a draw of its own: the second night's seeds were
     within 1% to 11% of each other bin by bin, and a run between them can be marked beyond the gap. The repeat's gap
     as a share of the control's rate, pooled over the late bins (where the counts' errors are smallest), applied to
     every bin - a steadier yardstick - with two repeats where the budget allows.
  B103 THE TRAINING's OWN RECOVERY RATE. The probe pushes 33 times at an iteration; once the fleet trains with pushes
     (K3), every round pushes hundreds of characters. The log counting the pushes survived a round - a push begun, its
     character still up a second later - gives recovery the training's verdict that K2 gives tracking: thousands of
     pushes a bin, a count's error.
  B104 THE LOG's KERNELS ON A SLOWER SCHEDULE. Once a round is K5's first half; the curves need fewer: the world model
     in the reward's units every tenth round would keep its curve and drop nine tenths of the rest. Only if K5's timed
     run shows the log's kernels among the round's costs.
  B101 THE PLANNERS SCORED BY THE POLICY's OWN OBJECTIVE (an input to S4.5a). With the critic, the reward's objective
     is whole: sum gamma^t c_t r_t dt + gamma^H alive V(s_H). The planners now score candidates by SuperTrack's
     distance; scored by this J instead - the reward kernel and the bootstrap on each candidate's rollout, both built -
     they keep a role under the reward the only objective, at no new code but the scoring's.
  B105 PINK EXPLORATION, BY OCTAVES. If correlated noise is K7's gain, the next step is noise whose correlation spans
     every time scale - pink, 1/f, which beat white and the OU process across continuous control (Eberhard et al.,
     "Pink noise is all you need", 2023). A sum of K7's filters at shares a halving apart (1/2, 1/4, ... 1/32), each
     weighted for an equal share of the variance a decade, is pink over the decisions that matter - and stays
     stateless by counter, each filter its own draws (a purpose index apart): some 400 draws an action a decision at
     a thousandth left out (10, 25, 52, 107 and 218 terms), small beside a decision's physics.
  B106 THE STIFFNESSES' OWN NOISE SHARE. K7 filters every action number at one share; the action filter moves the
     stiffnesses at 0.5. If 7 matches 3, a second share for the limbs' numbers mirrors the filter's noise exactly.
  B107 EXPLORATION THAT GROWS WITH TROUBLE. The noise's spread a function of the reward's own body error - small where
     the character tracks, larger where it is losing the reference (K1's g for the noise instead of the filter):
     the recoveries a push needs are explored where they are needed, the tracking left quiet where it is good.
     BUILT (Nov 25, turn 9): `Options.exploration_trouble` (the gain, 0 off) and `trouble_scale` (0.1 m), the
     device's alone: spread x (1 + gain g), g = 1 - exp(-e / s^2) from the judgement's re-anchored body error at the
     decision before (`rbt.troubleShare`, `troubledSpread`; the world array `trouble_errors`, written by
     `judge_rewards`, cleared at a start). The trainer's acting at a decision is one value now, `rbt.TrainerActing`:
     the action's filter shares, the noise's, the trouble's growth. A "+X" for the fourth night, with the pushes:
     gain 1.
  B108 THE PROFILE EVERY NIGHT. The profile as a standing part of each night's package, its kernel times compared
     night to night in the report: a slower round is found by kernel the morning after, not guessed.
  B109 THE PROBE's PUSHES AS THE CRITIC's EXAMINATION. At each judgement, the reward's critic read on the probe's
     states just before each push and through the second after it, against what followed - fell or stood: a critic
     that prices a fall drops before the fall. Its ranking of the pushes by the value's drop against their outcomes
     (the area under that curve) says directly whether the bootstrap can teach a recovery - the termination problem's
     own question - before any policy shows it. One forward of the small network on states the probe already has.
  B110 THE FILTERED NOISE IN IMAGINATION, AS A DISTURBANCE. If K7 wins and run 9 (the imagined actions noisy) loses,
     the imagination's noise was the wrong noise, not noise as such: white jitter blurs the gradient, while a slow,
     correlated error - K7's noise in the rollouts, `rollout_sigma` through the same filter - is what a push's lasting
     effect looks like to the policy. A policy trained through rollouts so disturbed learns corrections that hold
     against the disturbances it will meet.
  B111 THE ACTION's UNIT AGAINST THE SERVO's REACH. Our unit is 0.6 rad, 2.5 times the 0.24 rad at which the servo
     saturates (X8 read again); XMimic's is about a quarter of its servo's reach. Most of our actions are past the
     servo's bound - its spring then pushes at its full 400 rad/s^2 whatever the size of the offset, and an offset's
     size says little more than its sign. A run at 0.15 rad a unit (with the exploration and the action's prices
     scaled with it) asks whether actions inside the servo's proportional range learn finer control.
  B112 THE RETURNS FOLDED AS XMIMIC's, A DECISION's MEAN. XMimic moves a bin's G toward the mean return of the
     episodes a step ended in it (`_bin_ema_w`); ours folds them one after the other, in the worlds' order, so two
     episodes ending in one bin in one decision count 0.16 and 0.2 where XMimic's count 0.1 each. The failures follow
     XMimic's mean (S7); the returns can too, with the same two counts a bin.
  B113 THE FALLS AGAINST THE BAR. The second night's foundation fell 0.126 times a character-second around iteration
     300 - 3.7 times BlinkMimic's 0.034 - while its world model's loss in its units read half the bar's and its judge
     a higher return. Either our minute of four clips is harder, character for character, than its forty (a get-up and
     a dance among four), or our policy learns slower where it falls. The fourth night's foundation draws starts where
     returns are low and a second before recent falls, as XMimic's always did; its falls around 300 against the third
     night's say which.

### 5.8 The first night, read (Nov 24)

Seven runs on the RTX 5070, 1,500 iterations each (53 to 63 minutes), the control the foundation's recipe - S1 to S3:
SuperTrack's objective on XMimic's world model, data and iteration. The verdicts are the report regenerated after its
fix (9 below), by failure rate; "quarters" are the training's own time to failure in each quarter of its minutes.

    run                      judged     tracked   cm   ended  verdict    the training's quarters, s
    01_foundation            505.8 s     0.99     2.5   4/4   control     2.7   32.3   90.4  136.1
    02_plans_flow              0.39 s    0.09    33.7   0/4   shorter     0.90   0.73   0.71   0.72
    03_plans_labels           64.2 s     0.92     5.3   1/4   shorter     0.81   2.65  10.0   21.9
    04_plans_lookaheads      505.8 s     0.99     2.9   4/4   noise       2.8   24.7   62.0  100.8
    05_flow_model_planner      0.34 s    0.08    31.1   0/4   shorter     0.87   0.73   0.73   0.71
    06_boost_1               161.4 s     0.96     3.4   3/4   noise       2.5   14.1   37.5   58.8
    07_world_model_first     ended by a false tripwire at round 32 (8 below)
    the servo                  2.25 s    0.36    10.8   0/4

  1. THE FOUNDATION WORKS. The control learned the minute: 0.99 of its clips tracked at 2.5 cm, every whole clip ended,
     its characters' failures a round 161 at iteration 100, 40 at 300, 12 at 500, one from 750 on (of 10,240
     decisions). One start of the get-up's 18 fails 45 steps in at every judgement from 1,000 (B57).
  2. XMIMIC's BOOST OF 4 HOLDS (06 against 01). Without it the policy learns slower: judged 23 s against 94 s at
     iteration 500, shorter beyond the noise; its training's last quarter 59 s against 136 s. At 1,500, three
     failures against one: inside the noise.
  3. THE LOOKAHEADS HELP EARLY AND COST LATER (04). Longer at iteration 200 (6.2 s against 3.7), shorter at 500 (30 s
     against 94), level at 1,500; its training's quarters behind the control's from the second on. The world model's
     loss on the
     characters' windows ends 2.2 times the control's (0.029 against 0.013, the clips' units), and on the lookaheads'
     windows it stays 70 times that (2.0) all run: the candidates act the servo plus 0.3 rad of noise a knot, three
     times the policy's typical offset - states the characters never reach. The log's world loss alternates between
     the two round by round (B53, B54).
  4. THE WHOLE-ACTION TEACHER STOPS ONCE THE POLICY PASSES THE SERVO (04). A whole-action plan is drawn about the
     planner's last plan - zeros, the servo, at first - never about the policy's action, and teaches only where it
     beats the servo's plan of zeros: 3% to 16% of the replans taught until iteration 250, rarely any after. By
     design - and so whole actions can never teach a policy better than the servo (B52).
  5. THE LABELS ALONE HURT (03). Distilled from those plans, the policy acted worse than the servo through phase 1
     (0.81 s in the first quarter, the servo 2.25, the control 2.7) and is still shorter at 1,500 (64 s). The labels
     exist only where a noisy servo beats the servo - in the states the servo fails in - so the policy learns large
     corrections everywhere, from 10 to 18 labels a round (B56).
  6. THE SHOCK AT PHASE 2. A world model trained on phase 1's data - 80% lookaheads, the rest a label-trained policy's
     falls - gives the policy gradients near 1e5 when its updates through the model begin (the control's: 14), clipped
     to 1. 03 recovered over the next 400 iterations; 02 and 05 never did.
  7. THE FLOW ACTOR COLLAPSES (02, 05). Acting as the policy's slow average plus the flow's correction, the characters
     fail within 0.7 s from the first quarter to the last - worse than the servo - and the policy never learns: its
     tracking loss through the model stays near 20 (03's ends at 0.2), its gradient 1e4 to 1e5. The flow learns from
     180 to 470 good examples of 32 planners, and corrects every character's action. The model planner (05) changes
     nothing (B55).
  8. THE TRIPWIRE THAT ENDED 07 - FIXED. `gradient_vanished` read the policy's gradient while the policy waited out the
     world model's 1,000 updates alone: a length never taken, the zero it started at. Each network's gradient is now
     read with its motion, and only for a network due updates (`lab.NetworkMotion.gradient_norm`); the tripwires' test
     holds the night's case. 07 runs again in the next night.
  9. THE REPORT's VERDICT WAS BLIND - FIXED. It compared times to failure by their delta-method errors; the control
     failed once (505.8 s, error 515 s), so every run read as noise - 02's 0.39 s too. Runs are now compared by their
     failure rates, each error at least a count's, sqrt(failures) over the time watched (`Judgement.failureRate`,
     `failureRateError`, `AgainstControl`). Regenerated: 02, 03 and 05 shorter; 04 and 06 inside the noise at 1,500,
     both shorter at 500.
  10. THE WORLD MODEL's BOUND IS ALWAYS ON (every run): its gradient's length 8 to 45 against XMimic's bound of 1 in
     the same units. Under Adam it makes every update's step alike in length; XMimic's would be the same if its
     lengths are ours - read in the second check beside its loss.
  11. THE TIME (01): 2.1 s a round, the device's - the world model's ten updates 0.77 s, the physics 0.56, the policy's
     two 0.33. The teacher adds 0.3 s (04) and the model planner 0.4 (05).

WHAT CHANGES. The foundation's path (S4 to S9) goes on as planned: it is what works. T3 and T4 as built do not run
again: the plans move around the policy from the start (B52), the labels sit beside the model's gradient (B56), and
the flow's corrections are earned against a lane without them (B55) - each a "+X" on the foundation once built. The
next night repeats 07 and adds the control's second seed (C6), so its repeats set the recipe's noise.

### 5.9 Making the new ideas work (Nov 24)

Simon: "I trust you to take the best decisions. Continue working on the plan. Find ways to make our new ideas work".

WHY THEY FAILED - one cause under the night's several (5.8):
  - THE PLANS WERE NOISE. A replan kept the best of 16 candidates, each the warm start plus 0.3 rad of noise at every
    knot of every joint. The score sees a few directions of a plan's ~150 numbers; in every other the winner is as
    noisy as any draw. A label (03) or a flow example (02) was a few numbers of signal in 0.3 rad of noise, and the
    warm start - the last winner - carried that noise into the next replan's draws: the plans walked, until the reach
    stopped them. A policy distilled from 10 to 18 such labels a round learns the noise; a flow learns the noise's
    spread and samples it onto every character.
  - WHOLE ACTIONS WERE JUDGED AGAINST THE SERVO, NOT THE POLICY (5.8's 4): no lesson past the servo.
  - LABELS WERE UPDATES OF THEIR OWN. Adam's step takes the scale of the gradients it sees: in phase 1, labels alone,
    their gradients of length 0.02 took full steps of noise; in phase 2 the rollouts' gradients, clipped to length 1,
    set the scale, and a label update's 0.02 barely moved the policy - 03's phase 2 learned from the world model.
  - THE LOOKAHEADS LEFT THE POLICY's STATES: five times the exploration's noise.

WHAT EACH IDEA IS FOR, AND HOW IT CAN WORK:
  N1 THE LOOKAHEADS AS THE WORLD MODEL's ANSWER TO AN ACTION (T3's data). SuperTrack's policy gradient is read through
     the world model's derivative of the next state by the action, along the policy's own states. A recorded state
     has one action; a lookahead has sixteen from one state, the derivative measured directly. Drawn around the policy
     at one exploration spread, they lie where the gradient is read. The gate measures exactly this answer - the
     model's difference between two candidates' outcomes against the physics', its cosine and its length - and the
     night's 0.65 to 0.76 and 0.56 to 0.88 (02, 03, 05) say it is the weak part. BUILT (Nov 24): plans around the policy
     outside phase 1 (a run without phases from its first replan), drawn about the policy at the characters'
     exploration, never about the warm start (`rbt.PlanDrawing`, `drawPlan`); the gate measured in every run with
     planners. TEST (the second night): the control with planners whose lookaheads are only measured
     (`candidate_batch_share` 0) against 04' (0.25) - the gate's cosine and length, and the learning curve.
  N2 THE TEACHER's DIRECTION, NOT ITS WINNER (T3's labels). The best of N keeps its noise; a weighted mean averages it
     away. MPPI's: the candidates' offsets weighed by exp(advantage / temperature), the baseline's zeros among them,
     the temperature read against the advantages' own spread. In the directions the score does not see its noise is a
     draw's over the square root of the weights' effective count; in those it sees, it leans toward the gain - at a
     high temperature it is the evolution strategies' estimate of the physics' own gradient by the plan. The plan a
     planner follows, and so its labels: the policy's action plus that mean. BUILT (Nov 24): each new plan its
     candidates' weighted mean (`rbt.PlanningOptions.temperature`, 1; `robotgpu_host.candidateWeights`,
     `Planning.meanPlan`), weights exp((s - best) / (T x spread)) over the finite scores; a plan's advantage the
     weighted mean score less the baseline's (`Planning.meanScore`, `judgePlans`). The warm start of the next replan
     is the mean moved on. At T = 1 the effective count is about a third of the candidates.
  N3 THE LABELS INSIDE THE POLICY's UPDATE, SCALED (B56). A label term in the rollout update - its loss beside the
     model's, weighed so its gradient's length is a set share of the rollout's, both measured at every update - in
     place of label updates of their own. From the first update: no phase 1, and so no phases and no whole actions
     (dropped, no old way kept) once the second night has read N1.
  N4 THE CRITIC AT THE LOOKAHEAD's END (T3, after S4.4). Eight decisions are 0.27 s: a plan that tracks better for
     0.27 s and falls after scores well. SuperMimic's critic at the lookahead's end, as T3 planned.
  N5 THE FLOW, EARNED (T4, B55). Its examples N2's means, not winners; its acting its mode, not a sample; its
     corrections scaled by a lane's measured gain. Last: it needs N2's examples.
  N6 THE PLANNERS WHERE THE POLICY FAILS. Around the policy the planners may be chosen by trouble from the first
     replan (built with N1): the search goes where recoveries are needed, and the lookaheads of falls go to the world
     model, which has the fewest of them.
  N7 JUDGED WHERE THEY CAN SHOW. The minute's judge saturates by iteration 750 (5.8's 1): a teacher shows in the
     learning curve's rows 100 to 500, and in the recovery probe's pushes (T6's question) - on in the second night.

THE ORDER, S4's turns between: N1 (built); B53's two losses apart, the gate's columns in the report; N2; the second
night - the control at two seeds (C6), 07 again, the measured-only gate, 04', N2's labels in 03's place, the recovery
probe on; then N3, N4 after S4.4, N5 last.

### 5.10 The second night: sixteen runs to verify the setup (Nov 24)

Simon: "Start preparing the night run. Find the most useful set of ablations and grid searches we can do in 12 hours
to verify our setup."

THE BUDGET. The first night's control took 2.08 s a round (52.9 minutes for 1,525 rounds), its planners' runs 2.41 s;
a judgement 10 to 26 s. Its runs parted in rows 100 to 500, and its control's judge was near its ceiling by 750 (5.8's
1). So every run stops at iteration 1,000 - about 40 minutes, 45 with the planners - and the night holds sixteen:
about 11 hours of training, the dry runs a minute each before them. The recovery probe is on at every judgement (N7),
cut to its two softest pushes, 1 and 2 m/s, with no returns followed: about 10 s a judgement.

THE RUNS, in the order the queue trains them - each the control with one change, or another run with one change
(`recipes/second_night/`; robot_lab's test puts each change back and finds the run it changes, to the last field):
    01 foundation                  the control
    02 foundation_seed_2           the seed (C6): the report's repeats' gap, every verdict's yardstick
    03 supermimic_reward           SuperMimic's reward as the policy's loss (S4.2; the survival logged, not yet in the
                                   gradient)
    04 lookaheads                  + 32 planners around the policy, a quarter of the world model's batches (N1, 04')
    05 gate_measured               4, the lookaheads only measured (N1's control: the foundation's own model's answer
                                   to an action)
    06 mean_plan_labels            4 + the mean plans as labels: no phase 1, a tenth of the updates, a weight of 30
                                   (N2, B56; 03')
    07 no_action_filter            the filter at 1 for the offsets and the stiffnesses (T1)
    08 supermimic_reward_no_filter 3 without the filter: the objective crossed with the filter (with 1, 3, 7)
    09 no_smoothness_price         `w_smooth` 0 (T1's CAPS)
    10 world_bound_off             the world model's bound at 1,000 (5.8's 10)
    11 world_model_first           1,000 updates of the world model alone (the first night's 07, again)
    12 flow_mean_plans             6 + the flow offset learning the mean plans (T4 on N2's examples)
    13 horizon_10                  the policy's horizon 10 decisions
    14 horizon_30                  30 decisions
    15 exploration_half            sigma 0.05
    16 exploration_double          sigma 0.2

WHY THESE. The control twice, so the report has its noise. S4's objective (3), because S4 builds on it: if the reward
does not learn as the distance does on the same model, nothing after it can be read. N1 and N2 as planned in 5.9 (4,
5, 6), the flow on them last (12): whether the plans around the policy now help where the first night's hurt. Our
parts inside the foundation (T1) each taken away (7, 9), and with the reward (8): S4.5 makes XMimic's action the
foundation, and these say what that costs or saves. The two world-model questions the first night left (10, 11). And a
grid over the two settings of the policy most likely to be wrong for our body and clock, the horizon and the
exploration, each at a half and at a larger value (13 to 16). Seeds beyond one second run are not worth their nights
(Simon, Nov 23); ablations are.

LEFT OUT, each with its reason:
  - THE STIFFNESS PER LIMB, TAKEN AWAY: refused - a device's actions and records carry a stiffness per limb
    (`GenoRun.problem`). S4.5's second check needs `limb_stiffness` off on the device: an item for S4.5.
  - THE HORIZON AT 40: its blocks need 129% of the trainer's activations; 30 decisions fit (97%).
  - XMIMIC's FULL BATCH (C1): 2,048 rows would need about 680 million floats, past 2^29.
  - THE V3 ABLATIONS but the old iteration: the critic's bootstrap, the integration and SuperTrack's world-model loss
    are not built; the old iteration is known from the first check.
  - THE MODEL PLANNER (T2): it scores by SuperTrack's distance and waits for S4's objective.

THE BUILD: the night's package was made before S4.3b's backward, so runs 3 and 8 train on SuperMimic's equation (1)
without the survival in their gradient (logged, `policy_survival`); the next night's reward runs carry it.

THE JUDGE's RULE, THEN: the task's own limits ended its judged episodes (S4.3d came after the package), so its
failures are losses of the reference, and its judge.csv lacks the `reference_*` columns - its own trainer reads it.

HOW IT IS READ. Each run against the control at every judged row, by failure rate (`AgainstControl`) beyond the
standard errors and beyond run 2's gap; the training's own quarters; the probe's two pushes where the judge is at its
ceiling; the world model's losses by source and the gate's cosine and length for 4, 5, 6 and 12; the imagined reward
and survival for 3 and 8. Runs 1 here and 1 of the first night, at the same seed and on the same machine, are compared
step for step in their logs: the training repeating itself across builds where nothing it runs has changed.

### 5.11 The three codes read again (Nov 24, evening)

Simon: "Here are implementations. Continue" - `xmimic-main`, `blinkmimic-main` and `supermimic-main` (the official),
read for the turns ahead: S4.3e, S4.4 and S4.5.

ALREADY ANSWERED (Nov 23, 5.7), AND READ AGAIN: the boost's trigger (X5) - BlinkMimic's five logs leave 4x at 1,050
(seed 1, its training return at 0.75) and at the bound of 1,400 in the four others; B30 - no detach in `_anchored_ref`.
5.4's and B30's texts now point here.

  Y1 THE FALL's OWN STEP, AND WINDOWS ACROSS AN EPISODE's END. XMimic's buffer keeps each transition's state and next
     state (`s`, `s1`), the terminal one included, and its windows of 8 start anywhere: step j counts while no cut came
     in steps 0 to j - 1 (`sample_windows`' mask), so every fall's last transition is learned, in eight windows, at
     every open-loop depth. The official's windows lie inside an episode and may end on its terminal transition
     (`sample`: "interior done-free"). Ours were neither: the ring keeps the state each decision starts from, and a
     fall resets before its fallen state is recorded, so the transition across the limit was in NO window; and a window
     inside one segment holds an episode's last transitions in fewer windows (the last in one). The grace hid the
     first: a fall inside it lived on and was recorded. 5.7's "masked after an episode's end" was wrong.
     DECIDED: S4.3e records the fallen state (a decision lived on after a fall), so ours are the official's windows;
     S4.3f masks them as XMimic's (THE RULE: the foundation follows XMimic).
  Y2 THE CRITIC, for S4.4 (XMimic's `critic_init`, `policy_update`; the official's `ActorCriticPolicyLearner`): written
     into S4.4's BUILD - the start, the normaliser's moment of update, the targets' recursion with soft dones, fresh
     permutations, Adam at the base rate, the bootstrap's gradient into the last state, and no clamp.
  Y3 CONFIRMED AS BUILT: each state's reward counted at the survival before its own termination, c_t =
     prod_(i < t) (1 - d_i), in all three (BlinkMimic's `actor_objective`, XMimic's `imagine`, the official's loop); no
     grace in any (the rule asked from an episode's first step); a policy's start any record with a horizon of its
     clip ahead (`sample_valid_starts`); the imagined actions without noise (S4.5's `rollout_sigma` 0), the collected
     ones at 0.1 and clipped at 20; gamma 0.99 and lambda 0.95 a 50 Hz step - 0.983 and 0.918 a decision at 30 Hz.

### 5.12 The skip model as the long horizon (Nov 24, night)

Simon: "Discuss how we could make the skip model better, so we could go further in the future, so the critic becomes
less important. We will still use the critic and try to use some of it somehow at later points in the imagined
trajectory but i feel like the skip model quality is the key."

THE NUMBERS. At gamma 0.983 a decision and a steady reward, the share of the discounted return past a horizon of H
decisions is gamma^H: 71% past the foundation's 20 (0.67 s), 60% past 30, 50% past 40, 36% past 60 (2 s), 13% past 120
(4 s). The critic carries most of the policy's credit today; it becomes a minor tail only past 2 to 4 s - 60 to 120
decisions, where single steps cannot go (30 fill 97% of the trainer's activations, 5.10) and their errors compound.
Jumps can: 8 single steps, 4 jumps of 4 and 3 of 16 are 72 decisions (2.4 s, 29% left to the critic) in 15 blocks.

THE VIEW. A skip model good enough to take over from the critic is CLOSED-LOOP: it predicts where "this action now,
then the policy" leads - so it is a critic whose output is a state, with the reward and the survival over the jump,
instead of one number. What it has over the scalar critic: the reward is known, and computed exactly on the predicted
states; its targets are the physics, dozens of numbers a sample; and its gradient - all the policy uses - is learned
through what it predicts, where a critic's is a by-product of fitting values. What limits today's two skips:
  - THE HELD ACTION: the policy through skips holds one action over a jump, and the skip head's consistency chains
    the one-step model under a held mean action - a different controller from a policy that balances every decision,
    and the more wrong the longer the jump;
  - THE MEAN STATE: a jump fit by squared error predicts the average outcome; near a fall the average of falling and
    recovering is a state that never happens, and the reward and the sigmoids read on it misjudge both;
  - THE EXPLOITATION: a longer imagination gives the policy more room to find the model's errors;
  - THE DATA: a jump of 16 needs windows of 17 records - S4.3f's windows across cuts give them, falls included.

PROPOSED, each a "+X" on T5 (the skip head on the normed trunk, after S5):
  J1 THE JUMP AS AN OPTION MODEL (Sutton, Precup and Singh's multi-time models): beside its end state, heads for the
     jump's discounted reward, sum_i gamma^i c_i r_i, and its survival, prod_i (1 - d_i) - their targets equation (1)'s
     own terms on the recorded states over the jump (the reward's kernel on real states, the counted jumps by S4.3f's
     cut by blocks). The policy through skips reads them, not k times the end state's reward: the mean state no longer
     decides what the objective reads.
  J2 THE CONSISTENCY UNDER THE POLICY: the skip head's input action the jump's FIRST action, and its consistency target
     the slow average's one-step model chained under the CURRENT policy after it - not under a held action. A jump then
     means "a now, then pi", the critic's Q, and its target is a model's TD target (Sutton's TD models, Janner's
     gamma-models): trained at any state, imagined ones included, and on-policy as a critic's target is. The recorded
     windows - the first action recorded, the behaviour after it - still anchor it to the physics. The policy through
     skips acts once a jump, from the jump's start, and nothing is held.
  J3 JUMPS OF JUMPS: a second head of 16 decisions, trained toward four of J2's jumps chained under the policy and
     toward the recorded windows of 16 wherever they are counted: the horizon grown by bootstrapping, as a critic's.
  J4 THE MODEL's DOUBT AS LAMBDA (B32 into B35; STEVE's weighting, Buckman et al.): lambda_t from the disagreement
     between the jump and the one-step chain over the same decisions, or between two jump heads - the critic entering
     every step at weight 1 - lambda_t: little where the model is trusted, much where it doubts. The critic used at the
     imagination's later points, by the model's own measure. After S4.4.
  J5 THE JUMP IN THE REFERENCE's TERMS: its end state predicted as the error from the reference at the jump's end -
     small and smooth while the policy tracks - its loss in units of that error's own spread over the span.
  J6 PUSHES AS INPUTS: a push's impulse a column of the step it lands on, so that a push no longer cuts a segment:
     longer windows for the jumps, and imagined pushes - recovery practised in imagination, at no simulator cost.
  J7 THE CHECK THAT DECIDES (B33 against the physics): the gradient of the return over k decisions with respect to the
     first action - through single steps, through jumps, and the critic's - against the simulator's own central
     differences, the current policy acting after the first action, on branched characters of the device. The cosines
     by horizon say where the jumps' gradient stops beating the critic's.

THE COUNTERPOINT: the critic's weakness is its gradient, and a critic can learn its gradient too - value-gradient
learning (dual heuristic programming), its target dr/ds + gamma (ds'/ds)^T dV/ds' through the world model and the
policy. The other road to a better bootstrap; J7 reads both. The bet on the jumps: in tracking, the far future is
mostly "fall or not, drift back or not", which a state-valued model represents directly.

FIRST EVIDENCE: none - the second night's queue ended before its horizons ran (5.13's 7).

### 5.13 The second night, read (Nov 25)

Twelve of the sixteen runs, 1,000 iterations each, on the RTX 5070; 13 stopped at the queue's deadline after 86 rounds,
14 to 16 never started - a round took 3.15 s, not the 2.08 s the night was planned on (7). Read first by the training's
own failures - 10,240 decisions a round, the two seeds within 11% of each other in every bin and 5% in the last - then
by the judge and the recovery probe (its pushes of 1 and 2 m/s on every judged start).

THE TRAINING's OWN TIME TO FAILURE, s, by iterations (the characters' seconds of decisions over their failures):

    run                       0-100  100-200  200-300  300-500  500-700  700-900  900-1000  failures, last bin
    01 foundation              1.43     2.59     5.48     15.3     44.3     71.4     113.0     302
    02 foundation, seed 2      1.45     2.54     5.10     16.0     45.8     79.6     107.4     318
    03 supermimic_reward       2.30     6.10    12.22     27.2     75.2    165.3     210.2     162
    04 lookaheads              1.28     2.32     5.06     14.9     44.2     79.5     105.1     325
    05 gate_measured           1.48     2.61     5.52     16.5     45.4     76.5      95.8     356
    06 mean_plan_labels        1.38     2.52     5.37     15.6     36.3     64.6      83.5     409
    07 no_action_filter        0.87     1.25     1.64      2.6      8.1     15.3      19.2    1782
    08 reward, no filter       1.16     2.19     5.33     17.6     35.2     49.1      79.3     430
    09 no_smoothness_price     1.31     2.52     4.87     13.8     48.0     81.6     102.0     335
    10 world_bound_off         1.43     2.62     5.31     16.8     47.4     82.2      85.8     398
    11 world_model_first          -     2.27     5.21     16.4     41.0     67.8      79.8     428
    12 flow_mean_plans         2.23     2.44     3.08      3.8      4.8      5.9       7.0    4876
    (the last bin: 1,024,000 decisions, 34,133 s; a count's error is its square root - 302 +- 17)

THE RECOVERY PROBE, pushes survived at 1 and at 2 m/s (no pushes trained), iterations 500 and 1,000:
    01 16/32 2/32, 20/32 1/32    02 10/33 0/32, 15/32 1/32    03 17/33 1/33, 19/33 1/33    04 19/33 4/32, 24/33 4/32
    05 14/32 1/32, 17/32 1/32    06 23/33 3/32, 25/33 2/32    07 3/32 0/32, 27/32 2/32     08 32/33 11/33, 33/33 5/33
    09 19/33 3/32, 17/32 2/32    10 17/32 1/32, 17/32 2/32    11 14/33 1/32, 17/32 1/32    12 1/32 0/32, 1/32 0/32

  1. THE REWARD LEARNS TWICE AS FAST (03). SuperMimic's reward as the policy's loss - its survival not yet in the
     gradient - halves the failures in every bin from the first (2.30 s against 1.43 at iterations 0 to 100; 162
     failures against 302 and 318 at the end). Judged at 1,000 it fails nowhere and tracks tighter: bodies 2.3 cm
     against 2.8, its feet slipping as the reference's do (12.5 cm/s against 12.6; the control's 14.3), SuperMimic's
     measure 4.77 a step against 4.71. Its policy's gradient is 0.2 to 0.6 long, never at the bound of 1; the
     distance's is 4 to 24, every update clipped. The bounded terms give a body far from its goal a fading gradient,
     where the squared distance gives it the largest. S4.5's rule - the reward the only objective - has its evidence.
  2. THE FILTER, BOTH WAYS (07, 08). Without it the world model's loss ends 4 to 6 times higher (0.068 and 0.088
     against 0.015 to 0.018 in its own units) and the policy learns slower - under the distance 5.9 times the failures
     (1,782), under the reward 2.7 times its own with the filter (430 against 162) - and tracks looser (5.0 and 6.1
     cm). But pushed, the unfiltered policies stay up: the reward's survives 33 of 33 pushes of 1 m/s at iteration
     1,000 and 11 of 33 of 2 m/s at 500, with the filter 19 and 1; the distance's 27 of 32, the control's seeds 20 and
     15. A filter of 0.25 moves an action a quarter of the way each decision - 58% after three, a tenth of a second -
     where a push needs a step sooner. Its gain for learning has two causes the night did not part: smoother actions
     are easier for the world model, and the filter divides the exploration's noise by 2.6 (sqrt((2 - 0.25) / 0.25))
     and correlates it. The exploration runs (15, 16) that would have parted them never ran.
  3. THE PLANS AROUND THE POLICY DO NOT HELP (04, 05, 06). The lookaheads (04) and their measurement alone (05) leave
     the training inside or near the seeds' spread (325 and 356 failures at the end); the mean plans as labels (06)
     cost a little late (409); the probe reads noise (24, 17 and 25 of 33 at 1 m/s). A plan's advantage over the
     policy's own turns negative at iteration 250 and stays near -0.14: sixteen candidates at the exploration's spread
     around a policy that tracks well find nothing better. They cost 22% of a round. THE GATE: the model's answer to an
     action improves with the model - its cosine with the physics' 0.91 after a step, 0.75 to 0.80 after the window's
     last - but stays SHORT, 0.81 to 0.85 of the physics' length after a step. The world model gives an action five
     sixths of its effect (K4).
  4. THE FLOW STILL BREAKS THE POLICY (12): its characters' time to failure 2.2 s in the first 100 iterations, 7.0 s
     at 1,000 (4,876 failures), 1 of 32 pushes survived, the world model's loss twice the control's. Its examples
     were means, as N5 asked; its corrections still act on every character before earning it.
  5. NOTHING FROM THE WORLD MODEL's OTHER QUESTIONS. Its bound off (10) and its 1,000 updates alone first (11) end
     with 398 and 428 failures against the control's 302 and 318 - beyond the seeds' gap and the counts' errors; the
     smoothness price off (9) inside the noise. The bound stays (XMimic's); the lone start goes, an option with no
     gain; the smoothness price goes with SuperTrack's distance (S4.5).
  6. THE JUDGE SATURATES BY ITERATION 500: one or two failures in 64 starts. The seeds' judged times are 506 and
     249 s where their training curves agree within 5% at the end, and at iteration 500 the verdict read seed 2
     shorter than seed 1 beyond the noise. The judge reads the first 300 iterations; past them, the training's own
     failures (K2) and the probe's pushes read the runs.
  7. A ROUND TOOK 3.15 s, the first night's 2.08: the device's physics 0.97 s a round (0.56), the world model's ten
     updates 1.07 (0.77), the policy's two 0.46 (0.33); the device busy 2.53 s of 2.89, drawing 77 to 96 W of its 250
     - waiting on dispatches (6,189 a round in 53 submissions), not on arithmetic. The night's runs agree with one
     another to 1%; between the nights the build changed, and perhaps the machine's other load (an editor and browsers
     held the GPU at 18% before the queue started). Twelve runs fit, not sixteen (K5).
  8. CLEAN: no tripwire, no refused window, no action not finite, in any run.

WHAT CHANGES: 5.14.

### 5.14 Fifteen turns to the third night (Nov 25)

Simon: "The results are in. Learn as much as possible from them. Maybe tweak the code and the plan. We have 15 turns
until the next 12 hour training. Lets get as far as possible and invent new things!"

THE FOUNDATION's PATH, MOVED BY THE NIGHT: the reward wins (5.13's 1), so the third night's control is SuperMimic's
whole objective - its reward, termination, survival and critic - on XMimic's action (S4.5). The filter is ours, a "+X"
with the night's strongest evidence both ways (5.13's 2): the third night asks how to keep its gain without its delay.

NEW, from the night (each a "+X" on the foundation, K for the third night):
  K1 THE FILTER THAT OPENS UNDER TROUBLE. The filter's share at each decision alpha = alpha_0 + (1 - alpha_0) g,
     g = 1 - exp(-e / s_open^2), e the reward's own body-position error (the mean squared gap to the re-anchored
     reference, m^2), s_open 0.1 m: tracking at 3 cm, g = 0.09 and alpha = 0.32; bodies 10 cm off open it to 0.72, 20
     cm to 0.99. Smooth, bounded, in the reward's units; on the device each decision from the bodies the judge poses,
     in imagination from each rolled state before the policy acts (its gradient not taken through g). The world
     model's gain is kept where the character tracks; a push meets actions that land at once.
  K2 THE TRAINING's VERDICT (5.13's 6). The report compares runs by the training's own failures over the judge's
     iteration bins - each bin's failure rate, its error a count's (sqrt(n) over the time watched), the repeat's gap
     the yardstick - beside the judge, which saturates; the probe's survival with its counts.
     BUILT (Nov 25, turn 5): `lab.TrainingBin`, `TrainingBins` (between the judge's iterations, a stretch past 200
     iterations cut into bins of 200, an open end where a log runs past the last judgement; the warm-up's iteration
     0 left out), `ReportRun.trainingBins`, `RunsReport.writeTraining` - each bin's time to failure marked against the
     control's by `AgainstControl.verdict` on the rates, the repeats' gap taken in the bin, and each run's last bin's
     failures +- sqrt(n); `RecoveryLog.Line`, `ReportRun.probeAt` (each clip's last probe of an iteration standing) and
     `RunsReport.writeProbe` - survived of pushes at each speed and iteration judged; the quarters by minutes gone.
     Read on the second night's own files (judge.csv padded with the two columns added since): the table is 5.13's
     by hand - 01 302 +- 17, 02 315 +- 18, 03 160 +- 13 in 900-1000, every bin of 03 beyond the noise - and the
     probe's counts 5.13's. A single repeat's gap is itself a draw: 04's 700-900 bin is marked longer at 79.8 s
     against the seeds' 71.3 and 79.4 (B102).
  K3 PUSHES IN TRAINING, UNDER THE REWARD. The north star's question, not yet asked of a night: the fleet's pushes
     (Nov 15's curriculum: small from the first minute, the top speed ramped while the characters still recover) on
     the new foundation, the probe at 1, 2 and 3 m/s. With the critic, a recovery's value reaches past the horizon.
  K4 THE MODEL's ANSWER, MADE WHOLE (5.13's 3). A model trained on the policy's own actions sees little of an action
     apart from the state that chose it, and a squared error shrinks what it sees little of: five sixths of the
     physics' answer. First its cause read - the exploration's noise (K7's runs read the gate where planners run);
     then a paired loss on branched characters, two actions from one state, the model's difference against the
     physics' (J7's machinery). After the third night.
  K5 THE ROUND's DISPATCHES (5.13's 7). The log's own kernels - the reward, the drift, the tilt - once a round, on its
     last update, not after every one of its twelve; then one short run with every dispatch timed (the report's
     "time by kernel") to find the physics' extra 0.4 s.
     FIRST HALF BUILT (Nov 25, turn 5): `LatentKit.runs_log_kernels` - the world model in the reward's units (the
     root through the window, the reward, the tilt and their statistics) and the policy's drift and reward in
     imagination run on each kind's last update of a round alone (`Resident.train` sets it), the statistics of the
     updates before it being overwritten unread; every number the log keeps unchanged. About 14 dispatches a world
     update at a window of 8 - some 130 of the round's 6,189. The second half - the timed run - is for turn 14's dry
     runs, on Simon's machine.
     SECOND HALF IN THE PACKAGE (Nov 25, 5.15): the third night's profile - run 1's recipe for 30 rounds, never judged,
     `kernel_times` on - trained after the night and its report, so that nothing of it can delay the night.
  K6 THE LONG RUN: the third night's control to 3,000 iterations once, where the reward's run was still improving at
     1,000 (210 s and rising): its curve's end, and the probe's.
  K7 THE NOISE FILTERED, NOT THE ACTION (5.13's 2 parted). The collection's exploration noise through the filter -
     n_t = (1 - beta) n_(t-1) + beta e_t, beta 0.25, so 2.6 times smaller and correlated as the filter makes it -
     and the policy's action itself unfiltered. If the filter's gain is its noise's, this keeps it and drops the delay.
     The cheapest test the night needs: the foundation (no filter) with K7 against the foundation with the filter.
     BUILT (Nov 25, 5.15): `Options.exploration_filter` (the device's alone, 0.05 to 1; 1 white). Computed without a
     state: the recursion unrolled is beta (e_t + (1 - beta) e_(t-1) + ...), every e a counter's draw at its decision's
     number, so each decision sums its last `terms` draws (`rbt.NoiseFilter`: the fewest with (1 - beta)^terms below a
     thousandth, 25 at 0.25) - nothing to reset at an episode's start or to save, the device and the twin equal to the
     bit (`rbt.explorationNoise`, `explore_actions`; the uniform's exploration row holds the share and the terms, set
     with the tracking settings, `DecisionFilterShares.noise`). One share for every action number: the action filter's
     0.5 for the stiffnesses is not mirrored (B106).

THE TURNS (1 is this one):
   1  the second night read (5.13); this plan
   2  S4.4d the critic's normaliser, network and values - the reuse of SuperTrack critic's recurrence decided first
   3  S4.4e its targets and its fit
   4  S4.4f its bootstrap, the view's backward
   5  K2 the training's verdict in the report; K5's first half, the log's kernels once a round
   6  S4.5a the reward the only objective (SuperTrack's distance goes; what scores by it - the planners, the flow's
      teachers, SuperTrack's critic - decided at that turn, with Simon)
   7  S4.5b XMimic's action: the scale per joint; the imagined actions without noise
   8  K7 the noise filtered, not the action; K1 on the device
   9  K1 in imagination
  10  K3 the pushes under the reward: the curriculum's settings checked, the probe's 3 m/s
  11  the tutorials caught up: the critic, the action, the filter's two forms
  12  THE FULL GATE (8)
  13  the third night's recipes, read against the budget at 3.2 s a round, the most important first
  14  the sandbox's dry runs of every recipe; fixes
  15  the package
THE THIRD NIGHT, DRAFTED (to be fixed at turn 13): the foundation at two seeds; + the filter at 0.25; + K7; + K1; +
the pushes (K3) on the best of those; the critic off (V3); the horizons 10 and 30; the exploration at a half and at
double. Each 1,000 iterations, about 60 minutes; the long run (K6) only if the queue has its hours.

### 5.15 The third night: twelve runs and a profile (Nov 25)

Simon: "2 turns before the next night. Make it count".

THE ROADMAP COLLAPSED: 5.14's turns 6 to 11 (S4.5a, the scale per joint, K1, K3's settings, the tutorials) give way
to two - this one: the recipes, their budget and layout, the sandbox's dry runs, and the two small changes the night
needs most (the noiseless imagination, K7); the next: the full gate, the Windows build, the package.

BUILT FOR THE NIGHT:
  - S4.5b's second half: `Options.rollout_sigma`, 0 by default - XMimic's: the policy's actions in its rollouts through
    the world model without noise, the gradient through the actions it will take. The first two nights' rollouts took
    the collection's `sigma`. The learner refuses it below 0.
  - K7, the exploration's noise filtered, not the action: `Options.exploration_filter` (5.14's K7, BUILT).
  - K5's second half, in the package: the profile (`recipes/third_night/profile.zon`).
  - The recipes (`recipes/third_night/`, from the second night's template; robot_lab's test reads each against the
    run it changes, to the last field, and the profile against run 1's learner); the second night's leave the tree,
    kept in its results; `run_night.bat` and `pack_results.bat` with the profile after the night's report.

THE QUEUE, each to iteration 1,000, in the order the reading needs:
    01 foundation          SuperMimic's reward as the loss, its critic bootstrapping the horizon; XMimic's action -
                           the filter at 1, the imagined actions noiseless, the exploration white at 0.1
    02 second_night_reward the second night's run 3 as it ran (no critic, the filter at 0.25 and 0.5, the imagined
                           actions at 0.1): the bridge between the nights
    03 action_filter       + the second night's filter, both shares, as its evidence was
    04 critic_off          the critic off (V3): the horizon's last fall unpriced (B99)
    05 foundation_seed_2   the yardstick
    06 pushes              K3: one push every 2 s a character, 0.5 to 3 m/s over half an hour, braked at 0.6 come
                           back, a quarter of the new episodes pushed
    07 noise_filtered      K7 at 0.25
    08 noise_small         the exploration white at the filtered noise's spread, 0.1 sqrt(0.25 / 1.75) = 0.0378
    09 rollout_noise       the imagined actions at 0.1, the first two nights'
    10 horizon_10, 11 horizon_26, 12 exploration_double (0.2)
  THE FILTER's LADDER - 1, 8, 7, 3 - parts 5.13's 2 in three: the noise's size (8 against 1), its correlation (7
  against 8), the delay of the action itself (3 against 7). If 7 keeps 3's gain, the unfiltered policy's recovery from
  pushes (5.13's 2: 33 of 33 at 1 m/s) comes with it, and K1 is not needed for learning.

CHANGED FROM 5.14's DRAFT, and why:
  - K1 is not built: two turns. K7 is the cheaper half and parts the filter's causes first; K1 waits on its verdict.
  - No third seed (Simon: few seeds, more ablations): run 8 in its place. One repeat's gap is read beside the counts'
    errors, as the report does (B102).
  - The longest horizon 26, not 30: the reward's critic adds its blocks, 18.3 million floats of activations a
    decision of horizon - 26 fills 93% of the buffer, 28 99.95%, 30 does not fit.
  - No run without the stiffness per limb: the device's actions and records carry it (`GenoRun.problem`).
  - S4.5a undecided: SuperTrack's distance stays in the code; no run of the night uses it, the planners or the flow.
  - No long run (K6): twelve runs fill the twelve hours.

THE BUDGET: the second night's round took 3.15 s at 6,189 dispatches, waiting on them, not on arithmetic. The
reward's critic - its values, its fit of 5 epochs of 4 minibatches after each policy update, its bootstrap - adds
about 750 a round and K5 took 130 away: 6,813 in the sandbox's dry runs. At the same cost a dispatch, about 3.5 s a
round: 58 minutes of rounds and 3 of judgements and probes a run, about 12.2 hours for twelve - the deadline cuts run
12. The dry runs before: 1.3 to 2.2 minutes each on the second night's machine, about 20 minutes; the profile after:
about 3.

CHECKED IN THE SANDBOX (lavapipe, the portable build, `-Dtrainer-portable=true`, which binds what lavapipe can - the
night's build binds 2 GB, lavapipe 128 MB): every recipe's dry run and the profile's - 8 rounds of training each, its
judgements and probes, the profile with every dispatch timed; the report on a profile's folder, never judged, its time
by kernel shown.
THE LAYOUT at the night's sizes (the night's build, `--layout`): the foundation's activations 390.3 million floats of
536.9 (73%) - the reward's critic 34.4 million of them (runs 2 and 4, without it: 355.9) - the horizon of 10 207.4
(39%), of 26 500.0 (93%); the replay's ring 290.0 of 335.5 (86%) in every run; the gradients at most 30.6 of 134.2,
the parameters 5.58 of 8.39.
THE GATE (Nov 25, turn 7): `zbuild gate`; vk-host-test whole - its give check now both white and through the noise
filter, 61 of 61 of robotgpu's kernels dispatched on the device; test-gpu_learn_tests; `zbuild test`; the page with
every kernel (cartpole-duel, web, release); doc-pages in release.
THE PACKAGE: `third_night.zip` - the trainer for Windows (ReleaseSafe, the night's buffers) and its .pdb, the twelve
runs as `night\<run>\run.zon`, the profile as `profile\01_foundation\run.zon`, `run_night.bat`, `pack_results.bat`,
README.txt.

### 5.16 Toward the fourth night (Nov 25, evening)

Simon: "Continue. Dont spent too much time on tests. You can clear the cache. Our goal is now to get as far as
possible with the plan, going into the new ideas."

FOUND: NO NIGHT HAS TRAINED WITH THE START CURRICULUM. SuperMimic's curriculum has run on the device since Nov 12
(bins of 1 s, twin and device checked), but only the hand run's recipe turned it on (`first_run.zon`'s
`.curriculum = .{ .bin_seconds = 1 }`): the first night's recipes left it out, and the second and third nights' were
written from them. Every night's episodes started uniformly along their clips, where XMimic draws half its starts
toward the bins of low return and their history, and three tenths of them before recent failures. The nights'
verdicts stand - every run of a night starts alike - but the foundation lacked a part of XMimic's data. FIXED: the
learner's curriculum is on by default (S7's BUILT), so no recipe can leave it out again.

X8 READ AGAIN: THE SCALE PER JOINT IS ALREADY OURS. BlinkMimic's rule - a quarter of a joint's torque limit over its
servo's gain - reads hardware: the G1's effort limits and stiffnesses differ joint by joint (the hips 88 N m over 40,
0.55 rad; the knees 139 over 99, 0.35). Our servo is model-scaled: each dof's spring and its bound are accelerations
(`rbt.servoTorques`: the stable spring at 20 Hz, clamped at 400 rad/s^2, then inverse dynamics), so its "torque
limit over its gain" is one number for every dof - the bound over the stable spring's stiffness at a physics step,
400 / (w^2 / (1 + 2 w dt + w^2 dt^2)) = 400 / 1,649 = 0.24 rad, w = 2 pi 20 and dt = 1/60 - and the rule's table
would hold 0.061 rad at every joint. What X8 meant to give (B39: a unit of action the same share of each joint's
authority) a model-scaled servo gives already. DECLINED: no table, `action_scale` stays one number. What remains is
the scale itself (B111).

NEXT, in the plan's order, while the third night runs: S9 (the goal's root), the long runs' tools (5.4: the
tripwires, the report's bar, the boost's trigger), S8 (the mirrored batches - DECLINED, turn 11), S6 (the goal window
and the actor's form), S5 (the reduced state); and S4.5a when Simon has chosen what the planners score by.

S9 READ AGAIN (turn 9): XMimic's actor reads the reference root's rotation in its own frame, `mat_to_6d(R^T R_ref)`
- tilt and heading both - and no position. Under SuperMimic's reward the heading and the position are anchored
away (`_anchored_ref`: the reference turned by the yaw between the roots and moved under the character), so only the
tilt is charged, and our policy's features already carry each root's up. The rotation-only target touches five
places - the CPU's features, the device's inputs, the kit's gather, its imagined rows and their backward - more than
its 0.5. MOVED after S6, whose goal window rebuilds the policy's goal anyway; built there, in XMimic's form.
B107 BUILT instead (turn 9): a new idea for the pushes' run, the device's exploration grown with trouble.

## 6. The diagnostics

IN THE RUN's FOLDER:
  log.csv, a line a round: its counts; its acting, training and judging times; and every device number, by reflection
    from `DeviceStats`. That includes each network's loss and gradient length, W's loss in its units with its last step
    and its six kinds, the bound's share and the gradient's length, the policy's tracking loss and its rate multiplier,
    and the gate's readings where a gate runs.
  time.csv: a round's time by phase.
  kernel_times.csv: the time per kernel.
  judge.csv and recovery.csv: per clip, at each judgement.
  status.zon: the run's state - what stopped being finite, and the tripwire that fired.
The lab draws every run's curves and plays its policy.

NOT BUILT, each placed:
  - Newton's rounds (5.6);
  - the most constraint rows a world used in a round, against its capacity: overflows go unseen today. A tripwire
    beside the bar's (5.4);
  - the action's share of W's data (B6, 5.1);
  - W's open-loop divergence over several steps against the physics (S5's check (c) measures it once);
  - pictures of judged runs (the lab replays the judge's own instead).

## 7. Risks, and what retires each

  the policy worse than the servo again       RETIRED by the first check (5.1): a dip to iteration 90, then twice the
    (the hand run, iteration 47)              servo at 200. The dip itself: 04 and B12 in the night
  the world model flat at 0.8                 RETIRED by the first check: a plateau from iteration 25 to 75, then
                                              below the bar's rows
  new code first on the GPU in the night      the start check (its sequences, the new ones among them); the queue
    (no run between now and then, 5.0)        passing a refused or failed run; the safest runs first; every night
                                              recipe's dry run on lavapipe (N2, N5)
  THE NIGHT's MACHINE (5.0; the night's README says each, for a work computer locked overnight):
    the computer sleeps                       the trainer's and the queue's request to stay awake (N1, built); the power
                                              plan's sleep at "never" when plugged in. The screen may turn off and
                                              the session lock: neither stops the GPU's work
    Windows Update restarts it at night       updates installed and the computer restarted before the night, then
      (outside active hours)                  paused; active hours over the night. A restart ends the queue: started
                                              again in the morning, each run carries on from its last save
    the GPU driver updated or reset           the queue starts a failed or dead run again after a minute, from its
                                              folder (N2); the NVIDIA app's automatic updates off for the night
    another program on the GPU                the programs that draw closed (the browser among them) before leaving;
      (the first check's day: 2-4 times       the time of day on every round says what happened when, and a slow
      slower, once a 5-minute wait)           round is said on the console with its time (N1, built)
    a click in the console pauses the run     QuickEdit off on the trainer's console (N1, built); the window minimised
    a synced or scanned folder locks a file   the runs in a local folder outside OneDrive and its like
    signing out                               lock (Windows+L), never sign out: signing out ends every program
    a locked session's process throttled      the trainer opts out of power throttling (N1, built)
  a bar's iteration costs hours               runs measured by iteration (V2); the tripwires stop a run at twice a
    (the 5060's 6 s a round: 1,500 in 2.5 h)  milestone's iteration (5.4); the speed (5.6)
  a kernel wrong on one RTX (I26)             the start check at every start, on whichever GPU (S0, C7); B2's canary,
                                              after its answer
  two GPUs, runs on either (V4)               one setup for both: the same build, sizes and recipes; comparisons by
                                              iteration; the GPU named in every run's console
  the 8 GB device                             `--layout` before every new recipe (the first check: 58%); S6's widths
                                              halved before the batch is
  our body, clips and physics are not the     the bar read as a bar: twice its iterations says not SuperMimic's yet,
    G1's and LAFAN1's                         a fifth says little
  the closed loop past an episode's end       v3's decision-66 divergence: twin and kit against the trainer and fleet,
                                              through restarts, part at the root's velocity after a restart (state
                                              [162]). Cause unknown; the check stops at 60 decisions. Read again if a
                                              restart's first records look wrong
  our parts hiding a foundation that fails    the foundation alone first, each part of ours a "+X" on it

## 8. How a change is checked

  lint                    `zbuild lint-check`. On this machine: `zig fmt --check`, `zig ast-check`, and the built
                          zimrlint by hand, with its rules from build.zig's `zimr_lint_rules`
  twin against robot.zig  `zig build test-fast -Dfast-root=src/robotgpu_tests.zig`
  twin against the fleet  `zig build test-robot_track_resident_tests`. It holds every test of robot_lab,
                          robot_latent_kit_tests, robot_latent and the files they reach (634 tests, 106 s on two CPUs),
                          so it is the one suite to run, never beside those files' own. A change to a world's layout
                          also needs `test-robot_latent_kit_tests`: it classifies every world array at compile time
  the kit's kernels       `zig build test-gpu_learn_tests`
  device against twin     `zig build vk-host-test`; and every trainer start's own check (S0)
  robotgpu's kernels      `robotgpu-wgsl test-robotgpu_tests vk-host-test`
  the web                 a page with every kernel (`zbuild cartpole-duel -Dplatform=web -Dmode=release`), each kernel's
                          WGSL through Tint
  the trainer, whole      `geno_trainer --run=<folder> --dry-run`: the recipe at its smallest, 8 rounds, its tripwires
                          judged; `--queue=<night> --dry-run` for every run of a night (exit 2 when one did not finish);
                          `--layout` for the recipe's own sizes against the build's buffers
  the tutorials           `zbuild doc-sync`, `zbuild doc-folds`, `zbuild doc-gate`, `zbuild doc-pages -Dmode=release`
  HOW OFTEN (Simon, Nov 23: "Find way to reduce time spent testing. Test only once in a while?"), by each check's cost
  on this machine's two CPUs (Nov 23):
    EVERY TURN       `zbuild check` - every test, every tool and the focused examples compiled without code
                     generation (`-fno-emit-bin`): 45-60 s - and `zbuild lint-check`, seconds. Nothing runs.
    A TEST BATCH     every 4 or 5 turns, and before Simon's next check: the suites the turns since have touched, once
                     each - test-robot_track_resident_tests 3.5 min, test-gpu_learn_tests 3 min, vk-host-test 8.5 min,
                     `test` 9 min - with the tests those turns wrote; a failure is fixed in the batch's own turn.
    THE FULL GATE    before a package leaves for a night, and otherwise about every 10 turns: `zbuild gate`, 17 min,
                     and the suites above that it does not hold.
    NOT PER TURN     a dry run on lavapipe (1-2 min a recipe, the model planner's past 5 min): the night's script
                     dry-runs every recipe on the GPU before it trains; here only when a turn changes a path no test
                     reaches. Nor a trainer built in ReleaseSafe (2 min) but for a package: `check` compiles it.

## 9. Left out, and what would bring each back

FROM v3 (each with its full text in the archive):
  THE NIGHT AND ITS LADDER - the night's recipes (`recipes/night1/`, never run), night 2's components (v3's C6, C7,
    C15), the learning ladder (17a-17i), the ten one-hour runs (4m), the three hours' runs 5-12. All superseded by the
    foundation and its "+X" runs.
  THE SEARCH (v3's I20: `search.zon`, about 36 hours for 80 cycles): once a run is short and the foundation passes.
  PUSHES AIMED AT FAILED RETURNS (I18), THE REPLAN's CHOICE ON THE DEVICE (I16), ONE RECORDING ACROSS BOTH PIPES (I12),
    A RING OF D DECISIONS (I11): with T6, T3 and the speed, when those are planned.
  THE LAB's WATCHING (v3's W2-W6): when a run needs watching that log.csv cannot give.
  THE GET-UP's CONTACTS AT 60 AGAINST 120 Hz (C13), the reference's torques (they need a contact solve a frame), and the
    effort's weight: with T1, if our action returns.
  THE GO1 (`TooManyRows`: the shared row pool); spirvopt's speed on the RTX; the page's load remedies D2-D6;
    `scanUnreachable`'s corpus report; robots.html's sections on the device's starts, pushes and curriculum.
  THE SMALL DEBTS FOUND IN PASSING:
    - the eight stale-data sites in robot_geno;
    - `adoptFleet`'s limb numbers;
    - the device zeroing non-finite actions without counting them per world;
    - the candidates stepped then discarded (about 9%);
    - `planned_step_share` always 0;
    - the SkipModel's un-normalised actions.
FROM THE TRACKING PLAN (V1):
  - GT4 and GT5 are section 0's AFTER IT.
  - Its T1 (the plans' honesty), T3 (the recovery probe with the planner), T4 (reanalyze), T5 (the head ensemble with
    pessimism), F2's FPO, R1 (the archive of hard states), R2 (returns as clips), R3 (torque limits), E2's Hessian
    update, and D2 (a head-to-head with MuJoCo Warp): with T2 to T6, when those are planned.

## 10. Decisions

DECIDED AND CARRIED:
  - D1-D4 (Simon, Nov 22; 5.2).
  - "Bound only for now" for the policy's rate boost (Simon, Nov 22, turn 5).
DECIDED FOR v4 (Simon, Nov 22):
  V1 THE TRACKING PLAN ARCHIVED: `rl_track_plan.md` is `archive/rl_track_plan_v6.md`, its journal
     `archive/rl_track_journal.md`; their live parts are carried here (sections 0 and 9). The Zig comments citing the
     plan point to its archived versions; those citing the journal by name and section still resolve there.
  V2 THE CHECKS RUN BY ITERATION: a control, `stop_after_training_rounds` (5.1, built Nov 22); the first check to
     iteration 200, the second to 300, the foundation to success, with 3,000 at most. The minutes follow the machine.
  V3 THE FOUR ABLATIONS KEPT (against the recommendation of two seeds alone): without the critic's bootstrap,
     without the integration, with SuperTrack's world-model loss, with the old iteration - each one seed to iteration
     500 (5.4). The one exception to NO OLD BEHAVIOUR: each keeps one option for the form it ablates
     (`policy_bootstrap`, `world_step = .change`, `world_loss_units = .clips`; the old iteration needs none).
  V4 TWO GPUs, RUNS ON EITHER (Simon: "Expect the training runs to be either on the 5060 or the 5070,
     indiscriminately. We should make sure our setup works on both, without trying too much to optimize for one of
     them"): one setup for both (section 2), every recipe sized for the 5060's 8 GB, comparisons by iteration.
ALL OF THEM AGREED (Simon, Nov 22: "agree"), with the plan's own choices listed back with them: the first check's
fourth run with the boost at 1 if its policy fails; S4.5's rule (SuperMimic's reward the only objective, ours kept as
options, off); the second check's PASS at the bar's 300 row; the tools before the foundation's runs (5.4); T10, T11 and
CAPS in T1; the left-out list (section 9). v4 IS FINAL.
DECIDED (Nov 24; Simon: "I trust you to take the best decisions"):
  B44 EACH CLIP's OWN CONTACT HEIGHTS, PER FOOT - a deviation from XMimic's one `CONTACT_Z`, on its evidence: with one
     height a perfect tracker's swing frames read down 18% of the time and its planted frames up 2.5%, against 1.3%
     and 0% with each clip's own; the feet's agreement 0.89 against 0.97 (5.7, B44). Built as S4.2e.
  T3 AND T4 REWORKED, NOT DROPPED (5.9): the plans around the policy, drawn at the exploration's scale; the teacher's
     direction for labels; labels inside the policy's update; the flow last, earned.

## 11. Journal

- Nov 22: v4 written. Simon: "Look at the robot plan as a whole. Lets make a new version, that summarizes what we have
  done. Make what remains to do clearer and more precise. Archive the old version".
  - v3 (9,986 lines) was read whole by seven readers and archived as `archive/robotgpu_plan_v3.md`.
  - v4 holds its summary (section 1), what is in force (2), and where the work stands, with the first check's hand
    run read to iteration 47 (4).
  - It also holds what remains in order, each stage's turns precise (5), the left-out list (9), and four decisions to
    settle (10).
  - The decisions, asked one at a time: V1 the tracking plan and its journal archived (`archive/rl_track_plan_v6.md`,
    `archive/rl_track_journal.md`; the notes and four Zig comments citing the plan re-pointed); V2 the checks run by
    iteration; V3 the four ablations kept (against the recommendation), each with one option; V4 two GPUs, runs on
    either, one setup for both. Then every decision and choice listed back: "agree".
  - v4 FINAL, the official version. claude.md names the two current plans: this one and the flow-matching plan.
  NEXT, ON SIMON's GO ONLY: 5.1's turn, `stop_after_training_rounds`; then the first check again, to iteration 200.

- Nov 22: THE SLOW TESTS' FAILURES NOTED (section 4, "THE SLOW TESTS"). Simon ran `zig build test-fast -Dslow-tests`:
  three failures in robot_track_resident_tests, and two tests printing in three passing binaries. Each was traced by
  reading the code: two stale expectations (the judge plays `host.judged`; the action filter at 0.25 since Nov 11), an
  unknown bare `expect` in the frame test, and two prints that a passing test must not make. Simon: "stop. Take note
  in the plan of what you wanted to fix" - so no code changed. NEXT: their fix, one turn, on Simon's go.

- Nov 22: 5.1's TURN, `stop_after_training_rounds`. Simon: "Continue with the mocap tracking plan".
  - The control: `GenoControls.stop_after_training_rounds` (0, no limit), and `limitReached` deciding all three limits
    - rounds of training, policy updates, hours - the first reached ending the run. Rounds of training are
    SuperTrack's: another learner's recipe naming the control is refused, naming the field.
  - The trainer: its end state asks `limitReached` with `Resident.training_rounds`, so the warm-up's rounds are not
    counted. A run that ends at a limit is now judged at its end unless its newest judgement is from that minute (a
    resumed run reads its judged minutes back from judge.csv, so a finished run started again is not judged twice).
  - The recipes: 01, 02 and 03 to 200 rounds of training, half an hour at most, `judge_minutes = 30`; their headers,
    the README and the batch file say so. The tutorial's quoted `trainSuperTrack` regenerated.
  - Tests: the limits and the refusal (robot_lab); the foundation's recipes read back to 200 rounds, 0.5 h and 30
    minutes; a learner with a warm-up of one round driven by `limitReached` stops after exactly 3 rounds of training,
    4 rounds in all, 3 updates of each network (robot_track_resident_tests, 3 min 14 s). The trainer built.
  - Brainstorm: B7 (every schedule by rounds), B8 (the judge by iteration), B9 (pushes aimed by W's gradient).
  NEXT: Simon's first check, to iteration 200: `run_first_check.bat`, then first_check_results.zip.

- Nov 23: S4.1a, THE REWARD IN IMAGINATION, FORWARD. Simon: "Will test later. Continue" (the first check waits for his
  runs; the slow tests' fix still waits for his go).
  - D1: `zn_mlp.zig` imports `robot`. Every build of the kit's kernels gives it the engine's own robot module: the job
    kernels' module, vk-host-test's entry, the trainer's kernels and their twin, and the seven pages registering
    `zn_mlp` (`wants_robot`).
  - `ImaginedBodies`: a rolled state's features and its imagined root as bodies in the world - P + R p, R
    fromTwoAxis(axes), R v, R w - the root itself the pose, its height the root's height feature (D3). The reference
    the same type, from its goal's features and its root.
  - `lat_super_mimic_reward`, one thread a (row, state): `robot.superMimicTrackingOver` of the two, its six terms and
    its total into seven blocks (`LatRewardNumber`). Params gained a 48-byte block: the bodies, the root, the six
    scales and two weights.
  - The test (robot_latent_kit_tests): six pairs in one dispatch - a character on its reference (every term 1, total
    5), turned 30 degrees about its root and moved 0.2 m (body terms 1, root terms 0.64 and 0.18), four recorded states
    against their frames - every number robot.zig's on the host's bodies within 1e-4; every imagined root raised 0.5 m
    gives the same numbers bit for bit. The first run of the test turned the character about the world's origin,
    which moved the root by more than the 0.2 m the check expected: the test's arithmetic, fixed.
  - Checked: the test; the kit's SPIR-V compiled with `robot` (zimrnum-fit's page in release); the new kernel's WGSL
    through spv2wgsl --strict and naga; the trainer built. The tutorial's 11.11 gained the reward in imagination.
  - Brainstorm: B10, W's error in the reward's units.
  NEXT: S4.1b.

- Nov 23: REVIEW OF THE NEW CODE, AND THE HOUR's CHECK. Simon: "Review new code and surroundings. Then give me a test
  for windows, that i will run for 1 hour. Find the most useful tests to do in that time. Use only half the resources
  ... Make it easy for me to grab the results and package them in a zip at the end".
  - FOUND AND FIXED:
    (1) vk-host-test compiled a non-native kernel's SPIR-V with zimrnum and zimrrl alone, so D1 broke its build
        (`no module named 'robot'`, confirmed by putting the old line back): every module the kernel names now
        (`addComputeOutputWithModules`).
    (2) The end-of-run judgement compared minutes, and the clock runs on through a judgement: a scheduled judgement
        in the last round was followed by a second at the end, and a finished run started again was judged again.
        Now the round of the newest judgement decides (`judged_at_round`, read back from judge.csv's `batch`), and
        the end's judging is counted as a pause, as the schedule's is (`judgeSuperTrackTimed`). On lavapipe: a run of
        3 training rounds judged once, at round 4; started again, it ends with judge.csv unchanged; judged every
        round, 4 judgements and none at the end.
    (3) The foundation's README said a half share runs as fast as a whole one: the trainer's clock leaves the GPU's
        rests out, so a run of 20 training minutes takes about 25 to 35 on the clock.
  - NOTED: the reward's WGSL is 80 KB (88 functions, mostly the quaternions' and atan2's), carried by every page
    that registers the kit.
  - PULLED FORWARD FROM S4.1b: the start check's sixteenth sequence, the reward in imagination - a character tracking
    well, its goals centimetres and degrees away, so that the device's portable atan (3.4e-6 rad from the twin's
    exact one, measured) moves no term past its rounding; a CPU test pins every term in [0.9, 1). On lavapipe, 17
    sequences within 3.13e-7, in vk-host-test and at the trainer's start.
  - 5.1's FOURTH RUN MADE NOW (`04_first_check_boost_1.zon`): the hand run already predicts the policy's failure.
  - THE HOUR's CHECK (`recipes/foundation/run_hour_check.bat`, README_hour_check.txt, pack_results.bat), sent as a
    folder with both Windows programs: vk-host-test's three kit tests five times (the reward on a real driver; I26),
    then 01 and 04 to iteration 200 on half the machine, the report, and hour_check_results.zip. A run its start
    check refuses is trained again without the check, the refusal kept beside it.
  - Brainstorm: B11, the policy's step tried in the simulator.
  NEXT: Simon's hour_check_results.zip; meanwhile S4.1b.

- Nov 23: THE FIRST CHECK READ: PASSED; THE NEXT FIVE TURNS AND THE FIRST NIGHT PLANNED. Simon sent
  first_check_results.zip (the first check's batch file, runs 01-03, on the 5070 at half the machine): "in a few turns
  i will want to prepare the first night test, tweaked so it runs for 12 hours. I want to think about what will happen
  to the machine ... Advise. Learn from the run. Improve the plan for the next 5 turns. I will not test more before
  then".
  - READ (5.1): the world model ahead of the bar (0.61 and 0.27 at iterations 100 and 200, against 0.75 and 0.41); the
    policy in a dip to iteration 90, level with the servo at 100, twice it at 200; the judge 3.48 s and 4.04 s against
    the servo's 2.25 s - the first learned policies to beat the servo. S1-S3 made the world model about six times
    better than run 2's recipe at the same number of updates. `up` is what the model predicts worst. The trainer of
    the hour's check started every run: its 17 sequences, the reward's among them, within 3.22e-6 on NVIDIA.
  - THE CLOCK: 2.7 s a round of work, the device's; at a full share 3,000 iterations take about 2.3 hours, 12 hours
    about 15,000. The day's interference: stretches 2 to 4 times slower in every run, and one 5-minute wait for a
    readback in 03, cause unknown.
  - PLANNED: section 5.0 - five turns (N1 the night's machine, N2 the queue and the night's recipes, N3 S4.1b and the
    night's diagnostics, N4 S4.2, N5 the package and the full gate), then the first night: the foundation's two seeds
    to iteration 3,000, 04, S4's first look, and B12's run. The bar's tripwire on the policy moved to iteration 200
    at 0.8 of the servo (it would have stopped both runs at 100). The night's machine in section 7's risks.
  - The hour's check was not run: I26 stays open, and 04 goes into the night.
  - Brainstorm: B12 (the world model first), B13 (the tilt's source for the soft termination), B14 (the policy's step
    scaled by the world model's trust).
  NEXT: N1.
- Nov 23: N1, THE NIGHT's MACHINE. Simon: "C".
  - BUILT (5.0's N1): the computer kept awake while the trainer trains, the trainer out of power throttling, QuickEdit
    off on its console, each given back at its end; a start line with the date and time and what each did; the time
    of day (`unix_seconds`) on every row of log.csv and time.csv; the slow-round watch on working time, said on the
    console with its time of day. The new Windows calls (GetStdHandle, Get/SetConsoleMode, SetProcessInformation,
    GetLocalTime) declared in win32.zig and checked against MinGW's headers.
  - CHANGED FROM THE PLAN: the watch reads a round's working time, not its device time - a host stalled for minutes
    leaves the device's time short, as 03's 5-minute wait did; console.txt moved to N2's queue, the children's
    parent, which holds their output.
  - Brainstorm: B15 (the servo in imagination beside the policy: W's view of the policy's advantage every round,
    against the judge's), B16 (the best-judged policy kept).
  NEXT: N2.
- Nov 23: N2a, THE NIGHT's QUEUE. Simon: "C".
  - BUILT (5.0's N2a): `geno_trainer --queue=<folder> --hours=12` - the night's runs in turn, each by a trainer of its
    own; a verdict on each start from its exit and its status (`lab.startVerdict`); the machine's failures started
    again after a minute, three times at most; a new exit, 4, for the kernels' refusal, started again without the
    check; each trainer's output in its run's console.txt, the queue's log in queue.txt; the deadline by the run's
    stop file. A trainer's long lines are no longer lost (`say`).
  - CHANGED FROM THE PLAN: N2 is two turns - the queue now, the recipes and their controls next (N2b).
  - Brainstorm: B17 (the night as successive halving, once the report ranks runs beyond their noise at 500), B18 (a
    restart's empty replay, read around each restart in the night's logs).
  NEXT: N2b.
- Nov 23: N2b, THE JUDGE BY ITERATION, THE RATES BY UPDATES, THE NIGHT's RECIPES. Simon: "C".
  - BUILT (5.0's N2b): B8 - the judge and the checkpoints by iteration for both learners, the minutes' fields gone;
    the iteration in judge.csv and log.csv; checkpoints named by iteration, and the lab's click by iteration. B7 -
    `rate_decay_hours` gone. The night's four recipes in `recipes/first_night/`; the old recipe folders removed.
  - FOUND: checkpoints named by minute, taken by iteration, overwrote each other within a minute - hence names by
    iteration.
  - CHANGED FROM THE PLAN: N2 is three turns; the batch file, the dry run and the report by iteration are N2c.
  - Brainstorm: B19 (the judge's rows as a curve with error bars, compared row by row), B20 (the boost ended by the
    judge rather than by a count).
  NEXT: N2c.
- Nov 23: N2c, THE LADDER's RECIPES AND THE DRY RUN. Simon: "Note that i dont really care about trying many seeds.
  Having more ablations and testing the flow offset and plans is more important. Continue".
  - DECIDED: one seed a run (C6 relaxed); the night recomposed as the foundation and a ladder of the plans and the flow
    offset on it (4: the planners' lookaheads, 3: the plans as labels, 2: the flow offset, 5: the model planner), with
    the boost's and the world model first's ablations; S4 after the night.
  - BUILT: the ladder's recipes; the dry run, alone and by the queue; the run's parameters in a lasting arena (a use
    after free B8 had made live); buffer refusals exit 1.
  - FOUND: the dry run's three rounds do not reach the flow's learning; phases in minutes begin phase 2 at a machine's
    iteration - both answered by the phases by iteration (N2d).
  - Brainstorm: B21 (the flow's offset scaled by the character's trouble), B22 (the flow offset without the labels).
  NEXT: N2d.
- Nov 23: N2d, THE PHASES BY ITERATION AND THE NIGHT's FOLDER. Simon: "Ok i can start a run in 2 turns. Review and
  Make the final touches", then "Give me the test package".
  - BUILT: the phases by rounds of training (phase 1's bound, the ramp, the gate's interval); the dry run at 8 rounds,
    its tripwires judged; the dry runs' queue failing when a dry run did not finish; `run_night.bat`,
    `pack_results.bat` and the README in `recipes/first_night/`; the package (the trainer, the 7 runs, the scripts).
  - FOUND: the tripwires read the critic and the flow from the world model's running statistics on - the statistics'
    counts, which grow with every transition, read as the flow's motion (3.8e3), so neither could ever fire; their
    ranges now start where `buildExtras` placed them (the flow's real motion over a dry run: 3e-3). Every recipe
    fits the night build's buffers (`--layout`; run 5's activations at 94%).
  - TESTS: lavapipe dry runs of 01 (the tripwires hold at round 8, the queue's exit 0), 02 (labels in both phases, the
    tripwires hold), a refused run's dry-run queue exiting 2; the 7 layouts.
  - Brainstorm: B23 (the tripwires waiting for the flow's first examples), B24 (the flow's own update count).
  NEXT: the night; then the full gate and the morning's reading.
- Nov 23: THE FULL GATE, AND THE REPORT BY ITERATION. Simon (the night started): "While it runs continue working on
  the plan. What remains?"
  - THE GATE's FINDINGS, each fixed: the first run's recipe still had the phases in minutes (`phase_one_minutes`), so
    its test and the gate's layout check refused it - converted, 200 rounds and a ramp of 60, as the night's; the
    device test built the round's times without the time of day N1 added (`unix_seconds`); the new report's
    functions laid out against the linter's rule. The web launcher's compile was killed for memory beside the other
    jobs, and passed alone. Passed: the gate's tiers but `test` (its one failure the recipe's, rerun after),
    test-robot_track_resident_tests, test-gpu_learn_tests, robotgpu's tests and WGSL, vk-host-test on lavapipe (61 of
    61 kernels), the web page in release, the docs.
  - BUILT: THE REPORT BY ITERATION (B19). Every run is compared with the control at the last iteration both were
    judged at, never at their minutes; a new table, the judge by iteration - each run's pooled time to failure and
    its standard error at every judged row, marked + or - against the control at that row; phase 2 by its iteration;
    clip by clip at the control's last judgement. An iteration judged twice - a run started again after a failure
    carries on from its last save - counts each clip's later judgement alone, not both.
  - Brainstorm: B25 (the ladder in the report, each run read against its own base), B26 (pi judged beside pi + F).
  NEXT: the morning's reading of the night (the report by iteration on its results); then N3.
- Nov 23: S4.1b, AND HOW OFTEN TO TEST. Simon: "Find way to reduce time spent testing. Test only once in a while?
  Continue".
  - DECIDED: section 8's HOW OFTEN - every turn `zbuild check` and lint (about a minute), a test batch every 4 or 5
    turns, the full gate before a package. Measured: check 45 s, the resident suite 3.5 min, `test` 9 min, the gate
    17 min, vk-host-test 8.5 min.
  - BUILT: S4.1b (5.2) - the policy's objective as an option, the root imagined for the reward alone, the reward in
    imagination recorded after each acting rollout into the log (`policy_super_mimic_reward`). Compile-checked; its
    tests wait for the batch.
  - Brainstorm: B27 (the reward's gap as the world model's own report card).
  NEXT: N3's diagnostics (B10's and B13's columns), then the first test batch.
- Nov 23: N3's DIAGNOSTICS (B10, B13). Simon: "C".
  - DECIDED: the root imagined in every learner, so every run logs the reward on the policy's rollouts and the world
    model's in the reward's units - the night's ladder read alike; `policy_objective` out until S4.2 gives it a loss.
  - BUILT: the world model's rollout over a one-step batch's recorded actions scored by SuperMimic's reward against
    the recorded states, each hung from its root - the integrated one, and the recorded one the gather now writes for
    a window of records (`world_super_mimic_reward`); the tilt's error along it, from the predicted `up` and from the
    integrated rotation (`lat_world_tilt`; `world_tilt_error_up`, `world_tilt_error_root`). The reward's and the
    drift's blocks borrowed from the policy's rollout. Run 5's activations with the new blocks: 506.95 M of 536.87 M
    floats, from 506.48 M (`--layout`).
  - CHECKED: `zbuild check`, lint, doc-sync; the layout of runs 1 and 5. The tests wait for the batch.
  - Brainstorm: B28 (the tilt's source chosen per step by its error).
  NEXT: the first test batch - S4.1b's and N3's tests, the suites they touch; then N4 (S4.2).
- Nov 23: THE FIRST TEST BATCH. Simon: "C".
  - RAN: test-robot_track_resident_tests (twice, 3.5 min each), test-gpu_learn_tests (2.7 min), vk-host-test on
    lavapipe (8.5 min) - after `zbuild check` and lint.
  - FOUND: one test held the old design - a policy start's second root block equal to a window's, which now holds the
    records' roots: rewritten to check each against its own (the reference's roots, the records'). Every other test,
    the three new ones among them, passed first time; the device's sequences matched the twin (gaps 3e-7).
  - Brainstorm: B29 (the reward's gradient where the reward goes silent: far from the reference, falling).
  - NEXT: N4 (S4.2), its start-check sequence with the tilt's step; its tests in the second batch.
- Nov 23: N4 BEGUN - THE REWARD's GRADIENT, ITS ARITHMETIC. Simon: "C".
  - BUILT: `superMimicTrackingBackward` in robot.zig (5.2's S4.2 PROGRESS), and its test against central
    differences - every body, kind and axis, near the reference and far from it - passing.
  - FOUND, ON TESTING TIME: robot.zig's own test root (`test-fast -Dfast-root=src/robot.zig`) compiles in 20 s, where
    the robot family's (`robot_tests.zig`) takes 3.5 min - and a test of robot.zig runs only there: the family's root
    holds another module. `-Dtest-optimize=Debug`, Zig's own backend, crashes compiling the family's root.
  - Brainstorm: B30 (whether SuperMimic's reward passes its gradient through the heading and the anchor).
  - NEXT: the imagined bodies' backward and its kernel; then the loss and its wiring.
- Nov 23: N4, THE REWARD's GRADIENT ON THE DEVICE. Simon: "C".
  - BUILT: `zm.fromTwoAxisBackward`; `zn_mlp.ImaginedBodiesGradient` and `lat_super_mimic_reward_bwd` (5.2's S4.2
    PROGRESS).
  - TESTED, each once: the Gram-Schmidt gradient against differences (zimrmath's root, seconds); the kernel against the
    forward kernel's differences on the twin, through the family's root (3.5 min) - both passing first time.
  - Brainstorm: B31 (the reward's gradient read per term in the log).
  - NEXT: the objective's option, the loss and the root's chain; the action rate; the start check's sequence.
- Nov 23: XMIMIC AND TERRAIN-GROUNDED IMAGINATION, READ AGAINST OURS; THE REVIEW OF THE SESSION's CODE. Simon:
  "Study xmimic and grounded terrain navigation. Find differences between what they do and what we do. Maybe improve
  our plan according to what you learn. Then review deeply recent code".
  - READ: XMimic's learner whole and BlinkMimic's five training logs; TGI's trainer, world model, MDP, buffer,
    collector and gradient check. Written up as 5.7: what we already match, the differences X1-X7, TGI's evidence and
    T12-T16.
  - FOUND: InstantTrack's contact term is in XMimic's imagined reward by default (X1, against D2); the joint-limit term
    is charged on imagined states there (X2); XMimic's world model works in the physics' reduced state, with the
    bodies by forward kinematics (X3, against S5's max-coordinate form); its critic reads the bodies' anchored errors
    (X4); the boost's trigger fired before the bound in one seed of five (X5); the falls' share of episode ends swings
    with a period of 200 iterations in BlinkMimic's logs, so one row of it is a poor bar (X6). B30 answered: nothing
    detached, as built.
  - REVIEWED: `superMimicTrackingBackward` term by term against the forward (the anchor, the heading through the
    relative rotation, the root among the bodies); `ImaginedBodiesGradient` and `lat_super_mimic_reward_bwd` (the
    turns' conventions, the root's place and height, the pose's gradient in the root's frame); the gather's root blocks
    for windows and starts; `recordWorldModelInReward`'s blocks (targets and recorded roots at the reward's indices);
    `lat_world_tilt`; `networkParameters`; the report's phases; the dry runs' queue. No error found. One mismatch of
    words: D3 says the height is written over the pose's, where the bodies read the height feature and the pose keeps
    the integrated one - D3 now says what is built.
  - Brainstorm: B32 (the model's doubt as the return's cut), B33 (the imagined gradient against its differences), B34
    (the reference relabelled in imagination), B35 (the lambda-return through the model), B36 (the bones' lengths in
    imagination, X3's evidence).
  - NEXT: Simon's word on 5.7's proposals; meanwhile N4's remainder - the objective's option and loss, the root's
    chain reading the pose's gradient, the action rate, the start check's sequence.
- Nov 23: 5.7's DECISIONS, AND S4.2a - THE REWARD AS THE POLICY's LOSS. Simon: "I agree with all if you think they
  could help. Add to the plan and proceed".
  - PLAN: X1-X6 decided and placed - S4.2c (the contact term), S4.2d (the joint limits), S4.4's input, S5 replaced by
    XMimic's reduced state after B36, the second check's falls read as a rate (BlinkMimic's estimated 0.034 falls a
    character-second over 250 to 350). S4.2 split into its four parts.
  - BUILT: S4.2a (5.2's S4.2 PROGRESS): the objective's option and discount, the loss before the walk back, the root's
    chain reading the reward's pose gradient, the action's prices off under the reward.
  - TESTED: the kernel's discount; the wiring end to end, by directional slopes - seen to fail with the root's chain
    blind to the reward. The robot family's root, every test: 683 passed, 144 skipped (the slow ones), none failed.
  - FOUND: the first form of the wiring test - single weights, roots turned at random - failed on f32 rounding and
    on roots facing straight up, not on the code (B37).
  - Brainstorm: B37 (the heading's singularity in imagination), B38 (the world model's loss weighed by the reward's
    slope).
  - NEXT: S4.2b (the action rate) and the start check's sequence.
- Nov 23: S4.2b - THE ACTION RATE - AND THE START CHECK's SEVENTEENTH SEQUENCE. Simon: "C".
  - BUILT: the rate in the policy's loss under the reward (5.2's S4.2 PROGRESS); the start check's sequence for the
    reward's backward and the tilt's kernel, with a host test of its data.
  - TESTED: the wiring test with the rate, seen to fail without the first decision's pair; the robot family's root,
    every test: 684 passed, 144 skipped, none failed. Lint, doc-sync clean.
  - FOUND: XMimic scales its action joint by joint (X8, proposed); our units agree otherwise - the kit's raw action is
    the fleet's own, which the judge's rate reads.
  - Brainstorm: B39 (the action's unit as the servo's reach), B40 (the rate on the deployed actor's action, for T4).
  - NEXT: S4.2c, the contact term: the clips' contact tables, the feet's sigmoid and slip, forward and backward.
- Nov 23: X8 DECIDED; S4.2c BEGUN - THE CONTACT TERM's ARITHMETIC. Simon: "I agree. C".
  - PLAN: X8 placed in S4.5 (the action's scale per joint). S4.2c read in XMimic's code (imagination alone; the
    reference's rule; the ankle-roll links) and re-based for Geno (the ankles 8-9.5 cm above the soles: the contact
    height from the clips' own floor).
  - BUILT AND TESTED (robot.zig's own root, 24 s): the term and its gradient over `Bodies`, the reference's contact
    rule, the quantile.
  - Brainstorm: B41 (the contacts' agreement as the world model's report card), B42 (the contact's gradient wider
    than its value).
  - NEXT: S4.2c's device side, then S4.2d (the joint limits).
- Nov 23: S4.2c, THE CONTACT TERM ON THE DEVICE. Simon: "C".
  - BUILT: the term in the reward's two kernels (an eighth number; the gradient at its weight), the kit's contacts,
    the log's column, the start check's two reward sequences with contacts.
  - TESTED: the wiring test with the reward's whole step - tracking, rate and contact - passing, and seen to fail
    with the contact's backward skipped; the robot family's root, every test: 684 passed, 144 skipped, none failed.
    FOUND: the build runner reads a test's report lines (`-Dtest-report=true`) as a failure; the test run directly
    passes - a report run is read from its numbers.
  - Brainstorm: B43 (the contact term's share of the gradient, measured).
  - NEXT: S4.2c's data side - the tables' contacts, the gather, the task's feet, the height - then S4.2d; the next test
    batch (vk-host-test for the sequences and kernels changed since the first batch).
- Nov 24: S4.2c's DATA SIDE - THE CONTACT TERM TURNED ON. Simon: "C".
  - BUILT: each table row's two contacts by BlinkMimic's rule, clip by clip; both gathers' copy into the goals' contacts
    block; the task's feet (`Task.contact_feet`, Geno's `LeftFoot` and `RightFoot`) and rule
    (`Task.reference_contacts`); the contact height from the tables (the floors' median plus the margin); the
    resident charging the term under the reward objective.
  - TESTED: the tables' contacts against the rule read by hand over two clips; a hand-kept trainer's policy update
    under the reward with the feet named - its goals' contacts the tables', the term in the log at 0.72, the policy
    learned. The robot family's root: 706 passed, 123 skipped, 1 failed - Geno's task test, which compares the whole
    task and needed the new field named beside the head; fixed, and passing on its own.
  - FOUND: the test robot's floors spread 6 cm over its two clips and two feet (B44).
  - Brainstorm: B44 (each clip's contact height, per foot), B45 (the sole in imagination), B46 (the plants ahead).
  - NEXT: S4.2d, the joint limits in imagination; Geno's floors per clip and foot (B44's evidence); the next test batch
    (vk-host-test for the kernels and sequences changed since the first).
- Nov 24: B44's EVIDENCE; S4.2d's ARITHMETIC. Simon: "C".
  - MEASURED: Geno's feet's floors in the minute's eight clips (a measurement test, printed with -Dtest-report): a
    spread of 3.3 cm, the get-up's 3 cm below the rest; with one height 18% of a perfect tracker's swing frames read
    down, 1.3% with each clip's own (B44, for Simon's decision).
  - BUILT: the joint-limit term on bodies and its gradient (robot.zig, over `Bodies` and a type of ball limits); the
    gradient through the rotation vector. TESTED against the judge's term, by hand, and by central differences; SEEN TO
    FAIL twice.
  - FOUND: S4.2d's text had the ball's excess past 0.9 of its box; the judge's is past the box, and the 0.9 the hinges'
    (corrected in S4.2d and X2).
  - Brainstorm: B47 (the joint excess of imagined states, X3's evidence), B48 (the get-up's other contacts).
  - NEXT: S4.2d's device side - the limits table, the reward's kernels and their backward, the logged number - then
    the resident; the next test batch.
- Nov 24: S4.2d's DEVICE SIDE - THE JOINT LIMITS CHARGED IN IMAGINATION. Simon: "C".
  - BUILT: the limits table (a row of 16 a body) uploaded with the tables; the reward's kernels' excess and backward
    over it; the logged number; the kit's and the resident's wiring under the reward objective; the start check's
    reward data charging it.
  - TESTED: the excess on real states against the host's; the gradient by central differences, creases skipped (none
    met); the start check's data past its boxes at every pair; the hand-kept trainer's table and log. The robot
    family's root: 709 passed, 0 failed.
  - TUTOR: "The joint limits", after "The feet's contacts".
  - Brainstorm: B49 (the two excesses side by side).
  - B44 waits on Simon's decision.
  - NEXT: the test batch - vk-host-test for every kernel and sequence changed since the first (the gathers, the
    reward's two kernels, the seventeenth sequence); then S4.3, the termination and the survival.
- Nov 24: THE TEST BATCH; S4.3a - SUPERMIMIC's FALL, MEASURED. Simon, on what remains and the skip head: "Continue in
  the most logical order. Review as you go".
  - THE BATCH (lavapipe): the kit's seventeen sequences within 2.1e-6 of the twin (the reward with its contacts and
    joint limits 7.8e-7, its backward 2.1e-6); then the whole of vk-host-test, 76 of 76 in 10.5 minutes alone, 61 of
    61 robotgpu kernels dispatched on the device, the validation layer silent. A first whole run was killed by the
    container's memory at test 34 while a build ran beside it: the suite needs the machine to itself (4.4 GB).
  - FOUND BY THE BATCH, FIXED: the start check's report held 17 sequences, the kit's checks and the blocked products
    together - and since S4.2b's seventeenth kit sequence (Nov 23) they are 18, so `checkKernelsAgainstTwin`, the
    trainer's check at every run's start, stopped on an assertion. The first night's package predates it. The count is
    now the sequences' own (`kit_check_sequences`, the length of `KernelCheck.sequences`), so a sequence added
    without it does not compile. No CPU test runs the whole check: the CPU twin's buffers are one per module, so two
    CPU pipes are one pipe.
  - BUILT: S4.3a (5.2): the two quantities and their limits, the root's up axis, the metres' scale, SuperMimic's fall
    constants and termination; the device's judge computing both.
  - TESTED: the quantities by hand for a root up along its z and along its y; Geno's axis (his hips' y within 1.95
    degrees) and metres (1.049: the fall 0.262 m of his); the robot family's root, 710 passed, 0 failed; robotgpu's
    own, 32 of 32; the batch above after it.
  - PLACED: T5, the skip head, right after S5's reduced state, with B32's disagreement first as a diagnostic.
  - REVIEWED as I went: the policy starts never read past their clip (`sampleStart` asks for the horizon's frames);
    the joint limits' gradient leaves the root's pose nothing, as measured; the action rate's weights are per state,
    so S4.3b's survival, per row, must reach `lat_act_bwd` through a block rather than its two scalars.
  - Brainstorm: B50 (the get-up's fall read blind to its direction), B51 (the imagined survival as a start's
    priority).
  - B44 still waits on Simon.
  - NEXT: S4.3b - the soft termination per imagined state, the survival's running product weighing each state's
    reward and action rate, its gradient through the sigmoids into the root's height feature and turn.
- Nov 24: THE FIRST NIGHT, READ. Simon: "Here are the first night results. Learn as much as possible from it. Review
  our code, find bugs".
  - READ: the seven runs' logs, judgements, times and consoles (5.8): the foundation learns the minute; XMimic's boost
    of 4 holds; the lookaheads help early and cost later; the whole-action teacher stops once the policy passes the
    servo; the labels alone and the flow actor make the policy worse than the servo, the flow actor for good.
  - FOUND AND FIXED: the tripwire that ended 07 - the policy's gradient read while the policy waited out the world
    model's updates alone; each network's gradient now read with its motion, for a network due updates alone.
  - FOUND AND FIXED: the report's verdict, blind beside a control that fails once - runs now compared by failure
    rate, each error at least a count's (`Judgement.failureRate`, `failureRateError`, `AgainstControl`); the night's
    report regenerated from its folders: 02, 03 and 05 shorter, 04 and 06 inside the noise at 1,500.
  - TESTED: the tripwires' test with the night's case; the judgement's errors with the rate's, worked from the starts
    and with no failure; the report's test by rates. The robot family's root: 688 passed, 145 skipped, 0 failed; the
    trainer compiled and its layout check passed.
  - TUTOR: the failure rate beside the time to failure; the report's verdict by rates; the tripwire's gradient read
    for a network due updates alone.
  - Brainstorm: B52 (the plans around the policy from the start), B53 (the world model's two losses apart), B54 (the
    lookaheads near the policy), B55 (the flow's corrections earned), B56 (the labels beside the model's gradient),
    B57 (the get-up's failing start).
  - B44 still waits on Simon.
  - NEXT: S4.3b, the soft termination and the survival; B53's two columns when the log is next touched.
- Nov 24: MAKING THE NEW IDEAS WORK - N1 BUILT; B44 DECIDED. Simon: "I trust you to take the best decisions. Continue
  working on the plan. Find ways to make our new ideas work".
  - DECIDED (10.): B44 - each clip's own contact heights, per foot, on its evidence (built as S4.2e); T3 and T4
    reworked rather than dropped.
  - PLANNED: 5.9 - why the night's teacher failed (its plans were noise: best of 16 draws of 0.3 rad, drawn about the
    last winner, so they walked; whole actions judged against the servo; labels as updates of their own; lookaheads
    off the policy's states) and N1 to N7, each idea's job and how it can work, in order.
  - BUILT (N1): plans around the policy outside phase 1 - a run without phases from its first replan, its planners
    chosen by trouble if it asks - their candidates drawn about the policy, never about the warm start, at one
    exploration spread a knot (`rbt.PlanDrawing` in spreads, `drawPlan`, `Planning.exploration_spread`);
    `phase_two_form` gone; the gate measured in every run with planners, whose rows come in pairs.
  - TESTED: the draw (reach, spread, stiffnesses); the replan; the planners' four scenes on lavapipe (following, by
    trouble, around the policy, at a share of 0) and the lookahead's and candidates' tests; the robot family's root,
    688 passed, 145 skipped, 0 failed; the trainer's layout.
  - FOUND: the planners' scene ran its whole-action planners without phases; they now run in phase 1, the only phase
    with whole actions, and its check of the world model's batches sets phase 1's share beside the run's.
  - TUTOR: the robot-mocap tutorial's planners (where the candidates are drawn, and why; plans around the policy; the
    gate in every run with planners); robots.html's replan (the baseline, its figure redrawn, the draw).
  - Brainstorm: B58 (antithetic pairs), B59 (the lookaheads' share by the gate), B60 (a probe lane for the gate), B61
    (the answer to an action as a loss).
  - NEXT: B53 - the world model's two losses apart, the gate's columns in the report - then N2, the weighted mean;
    S4.2e and S4.3b between.
- Nov 24: B53 - THE WORLD MODEL's LOSS BY ITS BATCHES' SOURCE. Simon: "C".
  - BUILT: a tally a source over each round (`zn_mlp.stat_loss_tally`, `LatentKit.WorldBatchSource`,
    `recordLossTally`): the round's updates on the characters' windows and on the lookaheads', and their mean loss in
    the clips' units and in the loss's own (`DeviceStats.world_updates_on_characters` and `..._on_lookaheads`), each
    restarted at its source's first one-step update of the round; the start check's log sequence folding it twice; the
    report's last table reading the two sources' means, and leaving the gate's readings blank for a run that never
    measured its gate.
  - TESTED: the kernel's running means and restart on the twin; a gate trainer without phases - two updates of each
    source a round, as the learner counted them, means finite, restarted the next round - and its gate measured with
    no phases (N1's); the kit's kernels against the twin on lavapipe, the log's sequence at 3.1e-7; the robot family's
    root, 690 passed, 145 skipped, 0 failed; the trainer's layout; the night's report regenerated by the new trainer.
  - TUTOR: "The loss by its batches' source", after the bound's share.
  - Brainstorm: B62 (the world models judged on common windows), B63 (the gate by kind).
  - NEXT: N2 - the plan as the candidates' weighted mean; then S4.2e and S4.3b.
- Nov 24: N2 - THE PLAN AS ITS CANDIDATES' WEIGHTED MEAN. Simon: "C".
  - BUILT: MPPI's weights at a temperature read against the block's scores' spread (`robotgpu_host.candidateWeights`,
    `rbt.PlanningOptions.temperature`, 1, refused at 0 by name); each new plan its candidates' weighted mean
    (`Planning.meanPlan`), a block with no finite score keeping its warm start; each plan's advantage its weighted mean
    score less the baseline's (`Planning.meanScore`, `judgePlans`).
  - TESTED: the weights - the worked example, the scores' units changing nothing, a failed candidate weighing nothing,
    the best alone near 0 and every one alike at a great temperature, equal scores alike, none when none is finite; the
    replan's plans against the check's own weighed knots on the twin and on lavapipe; by hand at the default
    temperature, the plans and the advantages; the planners' four scenes at a temperature near 0, whose plans are their
    best candidates' to the bit - their winners' lookaheads lived; the robot family's root, 690 passed, 145 skipped,
    0 failed; the trainer's layout.
  - TUTOR: robots.html's choice (the weights, a worked block, the advantage); the robot-mocap tutorial's "The plan as
    the candidates' weighted mean".
  - Brainstorm: B64 (the mean scored, in a second round), B65 (the temperature by the effective count).
  - NEXT: S4.2e, each clip's own contact heights; then S4.3b; the second night's recipes after them.
- Nov 24: S4.2e - EACH CLIP's OWN CONTACT HEIGHTS (B44). Simon: "C".
  - BUILT: a table row's feet four numbers - two contacts, then each foot's contact height in the row's clip, its
    floor plus the margin (`zn_mlp.lat_table_contacts`, `writeClipContacts`); `rbt.ContactFeet` a height a foot, read
    by the contact term and its gradient; the reward's kernels taking each state's feet from the goal's block
    (`latContactFeet`), the params' single height gone; `uploadTables` returning the feet's bodies alone.
  - TESTED: every row's heights its clip's floors plus the margin, the test robot's two clips' differing; every goal's
    four numbers its table row's; the term's gradient by central differences at a height a foot, each foot read against
    its own; the reward's gradient through the rollout; the kit's reward sequences against the twin on lavapipe (7.8e-7
    and 2.0e-6); the robot family's root, 690 passed, 145 skipped, 0 failed; robot.zig's own, 160 of 160.
  - FOUND: S4.2e's text had the judge's contact measure reading the clips' heights; it reads the shapes' lowest points
    against the floor (corrected).
  - TUTOR: "The feet's contacts": each clip's own heights, and why - Geno's floors and the misreads with one height.
  - Brainstorm: B66 (a foot's floor by stretch).
  - NEXT: S4.3b, the soft termination and the survival in the policy's loss.
- Nov 24: S4.3b, THE HOST PART - THE SOFT TERMINATION AND THE SURVIVAL. Simon: "C".
  - BUILT: `rbt.SoftFall`, `superMimicSoftTermination` and its backward onto the root's height and turn;
    `survivalOver`, the running product and the walk back from the bootstrap, over a type of steps
    (`requireSurvivalSteps`), returning alive at the horizon.
  - TESTED: by hand at Geno's metres; the gradient against central differences of the root's six numbers near both
    limits; the survival by hand, by central differences and through a certain fall; robot.zig's own, 162 of 162.
  - NOTED: a body lying on its side reads only sig(5) = 0.993 - the uprightness gap 1 is five widths past 0.8, no
    more; a fall to the side ends the training episode at once (the hard limit, S4.3c) but keeps 0.7% of its weight.
  - TUTOR: "Falling: the soft termination and the survival".
  - Brainstorm: B67 (a floor on the survival, after T6), B68 (the world model's falls, calibrated).
  - NEXT: S4.3b's device part - its forward (two reward numbers, `lat_survival`, `policy_survival`), then its
    backward.
- Nov 24: S4.3b, THE DEVICE's FORWARD - THE RATE, THE TERMINATION AND THE SURVIVAL ON THE KIT. Simon: "C".
  - BUILT: the reward's two numbers (`LatRewardNumber.action_rate`, `.termination`), the fall in the params
    (`withSuperMimicReward` takes an `rbt.SoftFall`), `lat_survival` over `rbt.survivalOver`, the survival's blocks
    (`RewardLoss.survival_at`, `termination_gradient_at`), `rewardSurvival` before the policy's gradient, the log's
    `policy_survival`; the resident's fall from the task's scales and the fleet's metres and root axis.
  - TESTED: robot_latent_kit's tests, all passed - the termination against robot.zig's on real states, the rate
    against the host's on every rollout of the reward's slope test, the survival by hand; the resident's reward test.
  - FOUND (by the tests): the survival test's expected gradients were the worked example's with its bootstrap B = 4;
    the kernel bootstraps nothing - fixed in the test, not the kernel.
  - TUTOR: the survival on the kit, `lat_survival`'s fold.
  - Brainstorm: B69 (the imagined falls by kind).
  - NEXT: S4.3b's backward - the survival in the reward's and the rate's gradients, the termination's onto the root.
- Nov 24: THE SECOND NIGHT's RECIPES (5.10). Simon: "Start preparing the night run. Find the most useful set of
  ablations and grid searches we can do in 12 hours to verify our setup."
  - BUILT: sixteen recipes in `recipes/second_night/` (each the control with one change, to iteration 1,000, the probe
    at 1 and 2 m/s), with its README and scripts; build.zig embeds them, robot_lab's test reads each back and puts its
    change back; the first night's folder gone.
  - FOUND: the stiffness per limb cannot be taken away on the device (the recipe is refused); the horizon at 40 needs
    129% of the activations - both replaced (the reward without the filter; the horizon at 30).
  - TESTED: robot_lab's tests (the recipes, each change, the dry runs' recipes); every recipe's `--layout` (the
    control's activations at 66%, the flow's at 85%, the horizon at 30 at 97%); the queue's dry runs of the three
    paths no night has taken, on lavapipe with the portable trainer - 3 (the reward: finished, the tripwires held), 6
    (labels with no phase 1: a label update a round from the first, 118 to 190 labels kept, the tripwires held), 12
    (the flow: 160 to 227 examples, its distillation loss 0.004; its tripwires not yet read at round 8, B23's wait).
  - BUILT: the package, `second_night.zip` - the Windows trainer, the 16 runs' folders, the README and the scripts.
  - Brainstorm: B70 (the night's runs crossed rather than laddered).
  - NEXT: S4.3b's backward while the night runs; the morning's reading.
- Nov 24: S4.3b, THE DEVICE's BACKWARD - THE SURVIVAL IN THE POLICY's GRADIENT. Simon: "Ok we will get the results
  tomorrow. Continue with the plan".
  - BUILT: the reward's gradient weighed by each state's survival, its soft termination's gradient onto the root; the
    action rate's two pulls weighed by their states' survivals (`lat_rate_survival_off`); the kit passing the
    survival's blocks to both (`rewardGrad`, `ActionRate.survival_at`). SuperMimic's equation (1) is now the reward
    objective's whole loss but for its critic.
  - TESTED: the reward's slope test with the survival (the slopes within 1e-4; failing by up to 2.7% with the
    terminations' gradients dropped); the start check's reward sequences, forward then backward.
  - FOUND: the slope test's fall at first let every row fall within the horizon (survival 1e-18): the random states'
    heights lie a metre apart; its limits now sit past most of them.
  - TUTOR: the loss with c_k, the rate's gradient with each pair's survival, the backward on the kit.
  - Brainstorm: B71 (the survival's slope where it vanishes).
  - NEXT: S4.3c - the training termination of SuperMimic's two quantities alone, on the CPU fleet and the device.
- Nov 24: S4.3c - THE TRAINING ENDS EPISODES AT SUPERMIMIC's FALL. Simon: "C".
  - BUILT: `robot_track.TerminationRule` and `taskTermination` - a task's own limits or SuperMimic's fall, resolved by
    the fleet once its metres are measured; the SuperTrack learner's training task on the fall; the trainer's round
    line in falls.
  - TESTED: Geno's minute - his own task's limits as written, the fall's two limits in his metres with the grace kept,
    on the CPU and in the device's settings; robot_lab's tests; the trainer's layout; the robot family's root.
  - TUTOR: "Falling: the training's termination".
  - Brainstorm: B72 (the fall's height read from the feet).
  - NEXT: S4.3d - the judge's failure SuperMimic's fall, ours counted beside it, and `superMimicSuccess`.
- Nov 24: S4.3d - THE JUDGE ENDS ITS EPISODES AT THE FALL, AND COUNTS THE REFERENCE LOST BESIDE IT. Simon: "C".
  - BUILT: `robot_track.judgeTask` - every judgement by SuperMimic's fall; a fleet's own limits asked beside its rule
    (`Fleet.outside_own_limits`, `rbt.outsideLimits`, `rbt.trackingBroken`); `Judgement.reference_losses`,
    `.reference_kept_steps` and `meanTimeToReferenceLoss`; `JudgeLog.SuccessBar`, the success held for three
    judgements in a row; the trainer's judge lines in falls and losses.
  - TESTED: the judge's two counts against two fleets stepped by hand, one by each rule, on the walk; a judgement's new
    sums its starts' own; the success's streak by hand; the robot family's root; robot_lab's root.
  - FOUND: on the walk the servo loses the reference every 0.84 s and falls every 1.08 s: 9 of 10 starts lose it, 8
    fall, and no loss comes at the fall's own decision.
  - TUTOR: "Falling, and losing the reference" (the judge), the success held three judgements running.
  - Brainstorm: B73 (the drift before the fall), B74 (the judge's returns), B75 (the report's second rate).
  - NEXT: S4.3e - the training task's grace after a reset removed.
- Nov 24 (evening): THE THREE CODES AGAIN, AND S4.3e - THE FALL's OWN STATE RECORDED, THE GRACE REMOVED. Simon:
  "Here are implementations. Continue" (xmimic, blinkmimic, supermimic).
  - READ (5.11): the boost's trigger and B30 were answered on Nov 23 (5.7) - read again, the same; the critic's whole
    recipe for S4.4 (Y2); the survival's weights, the grace, the starts and the imagined noise as built (Y3).
  - FOUND (Y1): the fall's last transition was in no window of the world model's - the ring keeps the state a
    decision starts from, and a fall reset before its fallen state was recorded; XMimic's windows also run across an
    episode's end, masked. 5.7 had said ours were masked.
  - BUILT: one decision lived on after each fall in the SuperTrack learner's fleet and the page's
    (`lab.SuperTrackLearner.aftermath_steps` 1); `lab.superTrackTrainingTask()` without the grace.
  - TESTED: on the walk, every fall's state the next record, after the loss, in its segment, the episode ending there;
    no policy start after a loss; the robot_lab root; the trainer's layout.
  - TUTOR: the trainer's fleet - its episodes, the aftermath's decision; the judge's paragraph (it had kept the old
    rule's words).
  - Brainstorm: B76 (the world model past the limit), B77 (imagination's starts before falls).
  - NEXT: S4.3f - the world model's windows masked after a cut, as XMimic's.
- Nov 24 (night): S4.3f - THE WORLD MODEL's WINDOWS DRAWN ACROSS CUTS. Simon: "C".
  - BUILT: `Books.sampleWindowAcrossCuts` and `stepsInSegment`, each window's count staged with its start; the kit's
    cut (`LatentKit.world_counted_at`, `cutWindows`, `lat_world_cut` by blocks), its log over the counted steps
    (`stat_counted_mean_and_deviation`, the loss's last step over the windows reaching it); the skip model's jumps cut
    by the same kernel; the critic over the windows and the skip head's batches drawn whole (`windowsCrossCuts`); the
    device's start check's eighteenth sequence, "the windows' cut".
  - TESTED: the count by hand; the starts' counts staged; the gradient of a cut window against a short one, to the
    bit; the cut, the counted loss and means by hand, the cut by jumps; the fall's transition at its share; the skip
    model changing nothing else, to the bit; the start check's cut on the CPU twin; the robot family's root (825
    passed), `zbuild check`, lint, the trainer's layout.
  - TUTOR: "The world model's windows" - drawn across cuts, the cut, the loss and the log; the replay's sampler
    sentence and the policy's starts paragraph in the present tense.
  - Brainstorm: B78 (the cut's share in the log), B79 (the skip head across cuts), B80 (a continuation head learned
    from the cuts).
  - NEXT: S4.4 - the critic as SuperMimic's (5.11 Y2).
- Nov 24 (night): THE SKIP MODEL AS THE LONG HORIZON, discussed. Simon: "Discuss how we could make the skip model
  better, so we could go further in the future, so the critic becomes less important."
  - PROPOSED (5.12): J1 the jump's reward and survival as heads; J2 its consistency under the current policy; J3 jumps
    of jumps; J4 the model's doubt as the lambda-return's lambda; J5 the jump in the reference's terms; J6 pushes as
    inputs; J7 the gradients against the simulator's differences. T5 points to them.
  - NEXT: S4.4, unchanged.
- Nov 24 (night): S4.4a - ELU AND THE CRITIC's NETWORK ON THE KIT. Simon: "C".
  - PLANNED: S4.4 in five parts - a the network, b the input and its normaliser, c the targets, d the fit, e the
    bootstrap.
  - BUILT: `zm.elu`, `eluSlope`, `eluSlopeOfOutput`, the one definition zimrnum's tensor and graph and the kit's
    kernels call; the kit's dense ELU layer (`Act.elu`, `DenseActivation.elu`, `KitLayerKind.dense_elu`);
    `KitNetwork.writeDenseParams` for a start from zimrnum's `Dense` layers at PyTorch's scheme; the start check's
    nineteenth sequence, "ELU layer".
  - TESTED: ELU's values and slopes against central differences; an ELU network on the kit against zimrnum's graph,
    outputs and every gradient within 1e-6; the robot family's root (826 passed); zimrnum's and zimrmath's ELU tests;
    `zbuild check`, lint.
  - TUTOR: zimrnum's activations - `silu` and `elu` on their `zm` definitions, the kit's ELU layers reading their slope
    from their outputs.
  - Brainstorm: B81 (the bootstrap's gradient through the critic's normaliser), B82 (the critic's explained variance).
  - NEXT: S4.4b - the critic's input and its normaliser.
- Nov 25 (morning): THE DEVICE CHECKS, ON LAVAPIPE AND FOR THE PHONE. Simon: "Is there tests i can do on my phone gpu
  now to verify recent code?"
  - CHECKED on Vulkan (lavapipe, `vk-host-test`): the kit's start check, every sequence within its bar - "ELU layer"
    1.2e-7, "the windows' cut" 1.1e-6 (the bar 1e-5) - the blocked products, the check's clearing; zimrnum's GPU sweep,
    every case.
  - FIXED: the GPU sweep's `elu` kernel (`gpu/zn_unary.zig`) wrote its own e^x - 1: now `zm.elu`, audited as branching
    on the data alone - the one definition on every path; zimrnum's `expm1` and `log1p` docs and the tutorial's
    sentence on them, which still said they kept no precision near zero.
  - FOR THE PHONE: `zimrnum_field` (the sweep, its `elu` row on the device) and `geno_train` (training whose world
    model's windows cross cuts - the cut and the counted statistics on the device), built in release. The kit's start
    check is not in a page: it polls its readbacks within one call, which a page cannot (its readbacks land between
    frames).
  - NEXT: S4.4b, unchanged.
- Nov 25 (morning): S4.4b - THE CRITIC's VIEW OF A STATE. Simon: "All good. Continue" (the two pages ran on his phone).
  - PLANNED: S4.4 re-split - b the critic's view of a state; c the critic in the kit (its ends, inputs, normaliser and
    values); d its targets and fit; e the bootstrap.
  - BUILT: `rbt.SuperMimicAnchoring` (the reward, its gradient and the view share it); `rbt.superMimicCriticErrors`
    and its count; `zn_mlp.lat_critic_inputs`, `latCriticWidth`, `Params`' two ends' blocks.
  - TESTED: the view by hand (five cases); the kernel on the fleet's records against the host's view of their bodies;
    SuperMimic's tracking gradient and every SuperMimic test of robot.zig through the shared anchoring; `zbuild check`,
    lint.
  - TUTOR: the reward's section folds `SuperMimicAnchoring` beside `superMimicTrackingOver`.
  - Brainstorm: B83 (the view as the world model's report card), B84 (the bodies' velocity errors for the critic).
  - NEXT: S4.4c - the critic in the kit.
- Nov 25 (morning): S4.4c - THE CRITIC's INPUTS ALONG EVERY ROLLOUT. Simon: "C".
  - PLANNED: S4.4 in six parts - c the inputs along every rollout, d the normaliser, the network and the values, e the
    targets and the fit, f the bootstrap.
  - BUILT: `Options.policy_bootstrap`; `ImaginedRoot.RewardCritic` and its regions; the two ends gathered with the
    starts (`latGatherCriticEnds`), the starts a decision earlier in their clip (`policyStartDecisions`); the inputs
    after every rollout's forward (`recordCriticInputs`); the start check's reward sequence with the critic's inputs.
  - TESTED: the two ends and every state's input after a policy update under the reward; no critic without it; the
    robot family's root (828 passed); the kit's start check on lavapipe; `zbuild check`, lint.
  - TUTOR: none yet - the critic gets its section when it has values to learn (S4.4d, S4.4e).
  - Brainstorm: B85 (further goals for the critic), B86 (time left in the clip).
  - NEXT: S4.4d - the critic's normaliser, network and values.
- Nov 25 (late morning): THE REVIEW OF S4.4a-c. Simon: "Review deeply. Find bugs, ways to make this code more
  understandable, maybe simpler. Find the true best way to explain it in the tutorials".
  - FOUND AND FIXED: the reward through skips refused by the learner as by the lab (the critic's goals and the
    reward's discount count a step as one decision); the end past the horizon from the last step's own row; the
    gather's ends asserting the root pose's columns too; `LatentKit.rewardCritic()` as the one definition; a document
    that said the root's error is zero off the reference; two documents a decision behind; the start's block renamed.
  - TESTED: each imagined state's view gives back the reward's two position terms (9e-8); the robot family's root
    (828); the kit's start check on lavapipe (the starts 3.1e-7, the reward 7.8e-7); `zbuild check`, lint, doc-gate.
  - TUTOR: 11.12 "The reward's critic: what it reads": why the view (a state and a goal cannot say where the
    reference is), the view by a worked example seen from above, its invariance, the rollout's two ends on a
    timeline, the extra decision of a start's clip.
  - Brainstorm: B87 (the state's own terms for the critic), B88 (the heading from the root's rest).
  - NEXT: S4.4d - the critic's normaliser, network and values, the reuse of SuperTrack critic's recurrence decided
    first.
- Nov 25 (noon): THE SECOND NIGHT, READ (5.13), AND FIFTEEN TURNS TO THE THIRD (5.14). Simon: "The results are in.
  Learn as much as possible from them. Maybe tweak the code and the plan. We have 15 turns until the next 12 hour
  training. Lets get as far as possible and invent new things!"
  - READ: twelve runs of sixteen (a round 3.15 s, the plan's 2.08). The reward as the loss halves the failures in
    every bin and tracks tighter; the filter makes learning 2.7 to 5.9 times surer and pushes far less survivable;
    the plans around the policy add nothing, the flow still breaks the policy; the world model's bound stays, its lone
    start goes; the judge saturates by 500, the training's own failures (two seeds within 5% at the end) read past it.
  - PLANNED: 5.14's fifteen turns - S4.4d to f, S4.5 with the reward the only objective, and K1 to K7 from the night:
    the filter that opens under trouble, the training's verdict, pushes under the reward, the model's answer made
    whole, the round's dispatches, the long run, the noise filtered and not the action.
  - Brainstorm: B89 to B95 (the reflex head, a watched slice, the gate without planners, the answer by importance,
    pushes in imagination, the filter's share as a feature, the get-up's last failures).
  - NEXT: turn 2, S4.4d.
- Nov 25 (afternoon): TURN 2 - S4.4d, THE CRITIC's NORMALISER, NETWORK AND VALUES. Simon: "I trust you. Proceed".
  - DECIDED: the reuse - the kit's network, the world model's input affine, one fold of running moments for both
    normalisers; S4.4e's recurrence is SuperTrack critic's with soft dones and a plain value; and S4.5a's question (what
    scores by SuperTrack's distance) is Claude's to settle, with Simon's trust.
  - BUILT: `latFoldBatch` (the world model's fold rewritten on it, bit for bit), `lat_critic_moments`, `RewardCritic`'s
    network, normaliser and values, built with the extras and saved with them; `criticValues` after each policy step;
    the log's `reward_critic_value`.
  - TESTED: the normaliser against f64 moments, its epsilon, its limit, its start; the values against the host's
    network; the robot family; the start check on lavapipe; check, lint.
  - TUTOR: 11.12's reward critic gains its network and its normaliser.
  - NEXT: turn 3, S4.4e - its targets and its fit.
- Nov 25 (evening): TURN 3 - S4.4e, THE CRITIC's RETURNS AND ITS FIT. Simon: "C".
  - CHECKED AGAINST XMIMIC's SOURCE: the critic shares the world model's lr (4e-4, the same cosine by iteration), Adam
    everywhere (its mask all false), eps 1e-8; its minibatches drop the tail past n - n mod 4.
  - BUILT: soft dones in `value_lambda_combine` (both critics' kernel); `latStepReward` shared with the survival;
    `lat_critic_rewards`, `gather_rows`; `ApplicationUse.fit`, `LayerBackward` and one constructor body for the
    applications; `RewardCritic.Fit`, its regions and optimiser; `trainRewardCritic` after each policy step; the
    log's returns, pre-fit error and last loss.
  - TESTED: the returns against XMimic's recursion on the host, the rewards, the log, the fit's steps and movement;
    the fit's gradients against the full backward; the start check's 20th sequence on lavapipe; the robot family,
    check, lint, the layout.
  - TUTOR: 11.12 "Its returns and its fit": the done in the recurrence, a worked fall reaching the start within a fit,
    the minibatch walk, how to read the error against the returns' variance.
  - Brainstorm: B96 (the reward's critic on the recorded windows too), B97 (starts where the critic is surprised),
    B98 (the orders on the device).
  - NOTE for turn 13: `geno-trainer-layout` measures the first night's recipe, without the reward's critic; the
    third night's largest recipe (the reward, its critic, horizon 30) is the one to measure.
  - NEXT: turn 4, S4.4f - the bootstrap, the view's backward.
- Nov 25 (night): TURN 4 - S4.4f, THE BOOTSTRAP, AND S4.4 WHOLE. Simon: "C".
  - CHECKED AGAINST XMIMIC's SOURCE: `Jr = sum disc c_t r + gamma^H alive v_boot`, the loss -Jr.mean(); v_boot the
    critic at its normaliser before the update; the gradient through the critic's input into S_H (its kinematics and
    anchors not detached) and through alive, the critic's weights held (not among the differentiated arguments).
  - BUILT: `rbt.superMimicCriticErrorsBackward`; the survival's walk from the bootstrap and the value's gradient;
    `lat_critic_bootstrap_bwd`; `RewardCritic.bootstrap`; `criticBootstrap`, `bootstrapGrad`; the log's
    `reward_critic_bootstrap`.
  - TESTED: the view's backward by central differences; the policy's gradient with the bootstrap, and through the view
    alone, against the whole loss's slopes; the learner's bootstrap against the host's network; the start check's 21
    sequences on lavapipe; the robot family, check, lint.
  - TUTOR: 11.12 "Its bootstrap": the objective made whole, the horizon's last fall by the survival's example, the
    three paths of the gradient, the view's backward.
  - Brainstorm: B99 (the horizon's last fall), B100 (the bootstrap's trust, measured before it is ramped), B101 (the
    planners scored by the policy's own objective).
  - NEXT: turn 5 - K2, the training's verdict in the report; K5's first half, the log's kernels once a round.
- Nov 25 (late): TURN 5 - K2 AND K5's FIRST HALF. Simon: "C".
  - BUILT: the report's training by iteration (`TrainingBin`, `TrainingBins`, `writeTraining`) and the recovery probe
    by iteration (`RecoveryLog.Line`, `probeAt`, `writeProbe`), the quarters by minutes gone; the tables' first column
    as wide as the longest run's name; `LatentKit.runs_log_kernels`, set by the round for each kind's last update.
  - READ ON THE SECOND NIGHT's FILES: the training's table reproduces 5.13's by hand; the probe's counts too. The
    night's judge.csv lacks the two columns added since (`reference_losses`, `reference_kept_steps`) and is refused
    by the parser, as an older format is: padded with zeros in a copy for the reading.
  - TESTED: the report's test - the bins, their cut at the most iterations a bin, the training's verdicts (a repeat
    inside the noise, an ablation beyond it), the probe's later probe standing; the robot family, check, lint.
  - TUTOR: the report - the training by iteration, with the night's table as its example; the recovery probe.
  - Brainstorm: B102 (the seeds' spread as a share), B103 (the training's own recovery rate), B104 (the log's kernels
    on a slower schedule).
  - NEXT: turn 6 - S4.5a, the reward the only objective: SuperTrack's distance goes, and what scores by it.
- Nov 25 (night, late): TURN 6 - THE THIRD NIGHT's RECIPES, THEIR DRY RUNS, K7. Simon: "2 turns before the next
  night. Make it count".
  - BUILT: `rollout_sigma` (0, XMimic's); K7, `exploration_filter` - `rbt.NoiseFilter` and `explorationNoise` through
    it, the uniform's exploration row, `DecisionFilterShares.noise`, the learner's ranges (`rollout_sigma` 0 or more,
    `exploration_filter` 0.05 to 1 and on the device); the twelve recipes and the profile (5.15); `run_night.bat`,
    `pack_results.bat`, README.txt; the build's embeds and robot_lab's test for them; the second night's recipes out
    of the tree.
  - TESTED: the noise filter against the recursion it unrolls (equal while the sum holds every draw, within its
    thousandth after) and its variance, 0.25 / 1.75 of the white noise's; the twin's exploration, white and filtered,
    against its draws, exactly; the learner's refusals; every recipe's dry run in the sandbox and the profile's; the
    robot family, check, lint.
  - TUTOR: the action filter's section - the noise filtered alone, its sum, its table of shares; 11.11's noise in the
    rollouts (`rollout_sigma`); the night's recipes, its ladder and its profile.
  - Brainstorm: B105 (pink exploration, by octaves), B106 (the stiffnesses' own noise share), B107 (exploration that
    grows with trouble), B108 (the profile every night).
  - NEXT: turn 7 - THE FULL GATE (8), the Windows build, the package.
- Nov 25 (night, later): TURN 7 - THE FULL GATE AND THE PACKAGE. Simon: "C".
  - THE GATE: `zbuild gate`; vk-host-test whole; test-gpu_learn_tests; `zbuild test`; the page with every kernel in
    release; doc-pages in release - every one passed.
  - THE LAYOUT of the twelve runs and the profile at the night's sizes, every one inside the buffers (5.15).
  - THE PACKAGE: `third_night.zip` (5.15). The night's script dry-runs every run on the GPU before it trains, trains
    the queue for 12 hours, reports, then trains the profile and reports it, and packs the results.
  - Brainstorm: B109 (the probe's pushes as the critic's examination), B110 (the filtered noise in imagination, as a
    disturbance).
  - NEXT: the third night; then its reading (5.16) - the filter's ladder first (1, 8, 7, 3), the critic's ablation
    (4), the pushes (6), the profile's time by kernel.
- Nov 25 (evening): TURN 8 - S7, THE CURRICULUM FOUND OFF, X8 READ AGAIN. Simon: "Continue. Dont spent too much
  time on tests. You can clear the cache. Our goal is now to get as far as possible with the plan, going into the new
  ideas."
  - FOUND: no night's recipe turned the start curriculum on (5.16); the learner's default now does.
  - DECLINED: the scale per joint, with the numbers (5.16).
  - BUILT: S7, BlinkMimic's starts before recent failures, on the CPU fleet and the device (S7's BUILT).
  - TESTED: the rule by hand; the twin's curriculum against the fleet's bit for bit; the device's against the twin's;
    the robot family.
  - TUTOR: "Where episodes start": the starts before recent failures, with a worked clip.
  - Brainstorm: B111 (the action's unit against the servo's reach), B112 (the returns folded as XMimic's).
  - NEXT: S9, the goal's root; then the long runs' tools.
- Nov 25 (evening, later): TURN 9 - B107, EXPLORATION THAT GROWS WITH TROUBLE; S9 MOVED. Simon: "C".
  - S9 read against XMimic's actor and moved after S6 (5.16).
  - BUILT: B107 on the device - the trouble from the judgement's re-anchored body error, the spread grown by it;
    `rbt.TrainerActing` gathers the trainer's acting at a decision.
  - TESTED: the trouble's numbers; the twin's exploration with each world's trouble set apart, exactly; the device's
    against the twin's (the give check's third exploration); the learner's refusals.
  - TUTOR: "Exploration that grows with trouble", beside the noise filter.
  - NEXT: the long runs' tools - the tripwires, the report's bar.
- Nov 25 (evening, later still): TURN 10 - THE REPORT's BAR. Simon: "C".
  - BUILT: the bar in the report (5.4's REPORT's BAR), read on the second night's runs: the world model below the bar,
    the falls above it, the judge's return above it.
  - THE TRIPWIRES read against the second night and kept for the long runs, off by default (5.4).
  - TESTED: the report's test - a run's means around a row, its falls a second, the bar's lines; the second night's
    folder.
  - TUTOR: the report's bar, with two of its rows on the second night.
  - Brainstorm: B113 (the falls against the bar).
  - NEXT: S8, half the world model's batches mirrored; then S6, the goal window.
- Nov 25 (night): TURN 11 - S8 DECLINED. Simon: "We already have mirrored clips. Maybe we dont need more
  mirroring?" Read against XMimic and BlinkMimic (S8's DECLINED): the batch mirror stands in for mirrored clips,
  which we have. NEXT: S6, the goal window and the actor's form.
