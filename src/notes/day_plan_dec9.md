# The day's plan - Dec 9: ∇Mimic, the plans' backlogs, the code's health, the tutorials

STATUS: FINAL (Simon, Dec 9: "Agree. Note that you should work as hard as you can. Review as you go, make
understandable code. Work in a loop independently.") - all seven decisions (section 6). UNDER WAY from block A;
section 7 says which block the work is in.

Simon, Dec 9 07:45: "No more runs in the short term. Focus on nabla engine, and all the backlog items in our plans.
And making the code cleaner, and improving tutorials. Make a detailed plan for today".

## 1. What was read for it

- `nablamimic_plan.md`: N0, N1a, N1b, N1c DONE; N1d's two pure pieces done (`applyActionBackward`,
  `ballTargetInBoxBackward`) - its composition next; then N2 (the measurement, gate G1); N3 (the device's adjoint)
  after G1; N4 (the learner); N5 (a night - not in the short term); N6 (the whole recipe).
- `robotgpu_plan.md` v7, section 4's NEXT: KL5.3 (the page); E13 (the tensor cores' SPIR-V made valid); batch 7's
  second part - E7 (the judge alone), A3 (the model read by depth), E6 (the machine's first lines), the rest of E5
  (B562, B565, B569); the tenth night again (not in the short term). Track C: C4b, C5, C6 open (C7 due later); bank
  C: B687, B694, B698, B699, B700. Two stale entries: E9 and E12 still say "not yet built", built and checked Dec 8.
- `flowmatching_kinematic_character_plan.md`: the current plan's annex - no backlog of its own (its stages are
  Track K's).
- The tutorials: `robots.html` (robot.zig's course, chapters 0-38) has no chapter on the step's gradient - its iLQR
  (31-38) takes its derivatives by finite differences; `robot-mocap-tutorial.html` (1-17) names the state label, the
  page's file and the step's adjoint only in its generated code folds, and says nothing of running a night on the
  laptop. `zbuild doc-sync` today, 07:40: both 0 drifted - robot.zig's changes of Dec 8 left no quote behind.
- What is on the laptop: the ninth night's B (`zig-out\windows\ninth\night2\02_everything`) - its `tracker.znet`
  (the world model, the policy, their averages, the normaliser; about 2 h trained from nothing) and its recipe: N2's
  states without a new run. The flow-player branch (worktree `C:\dev\zimr_flow`): six commits not in main -
  `flow_player`, `flow_pack`, `flow_judge`, the morning report - and work not committed there: another session's.

## 2. What "no runs" leaves, and what it holds back (D1: "Dry runs still allowed")

LEFT (checks of minutes, as every day): the unit tests and the CPU twin's tests; the device's tests
(`vk-host-test`, `test-gpu_learn_tests`, robotgpu's); a batch's dry run and its digits against the kept ones
(`--compare`); a judge's pass on a run's files, nothing trained; measurements on the CPU from files we have.
HELD BACK: every training run - the tenth night again, A4, A5, E4's arms, KM4; any reading that needs a night (N5,
L5, B672).

## 3. Every candidate, and its verdict

    candidate                                         verdict                 why
    N1d the decision's composition                    TODAY, first            the last piece of N1; N2 needs it
    N2 first half: the exact gradient on real states  TODAY                   G1's half the simulator gives alone
    N2 second half: the world model's beside it       TOMORROW                needs the first half's harness
    N3 the device's adjoint, N4 the learner           AFTER G1                the plan's gate
    N5 a night, N6 the recipe                         NOT SHORT TERM          runs
    E13 the tensor cores' SPIR-V valid                TODAY                   a validation-layer error, device-tested
    E5: B562, B565, B569 (the report's readings)      TODAY                   read from files we have
    E6 the machine's first lines (B480, B543)         TOMORROW                its proof is a run's first lines
    E7 the judge alone                                TOMORROW                a judge's pass trains nothing (D1)
    A3 the model read by depth                        TOMORROW                judgement-time code; its reading a run's
    KL5.3 the page                                    TOMORROW, in main       D3: the branch merged, main only
    C5 one options struct (F6)                        TODAY                   the hazard broke a saved seed on Dec 5
    C6 the dormant paths marked                       TODAY                   docs only
    C4b the research files' ids                       TOMORROW                a pass of its own, no digit moves
    C7 the pose command's ranges in one table         LATER                   due when a fleet commands by pose
    B687 a lint rule: nothing public after a test     TOMORROW                the linter is shared; opt-in, a warning
    B694 a flow file's shape by name                  TOMORROW                with C5's kind of care
    B698 a run's differences from the foundation said TOMORROW                small; read at a run's start
    B699 the phone's learner as the foundation smaller LATER                  changes what a phone learns
    B700 a flow-alone run names no tracker            TOMORROW                small; a recipe's parse
    robot.zig's header as a map (C3's form)           TODAY                   50 sections, the adjoint in four places
    the N tests' step helpers made one                TODAY                   two paired steps that differ by a floor
    the plan's stale entries (E9, E12)                TODAY                   the plan must say what is true
    robots.html: chapter 39, the step backwards       TODAY                   the adjoint, taught as the course teaches
    robot-mocap: 13.17 asking a state                 TODAY                   KL, absent from the prose
    robot-mocap: 14.4 a flow for the page             TODAY                   KL5.2's file
    robot-mocap: 16.12 a night on the laptop          TODAY                   the night lost to two restarts, the GPU's
                                                                              power cap, the stop file
    robot-mocap: 11.17 exact gradients                AFTER G1                say what N2 measured, not what we hope
    the test plan's next stage (T2b continued)        TODAY, last (D6)        Simon: "Include its next stage"

## 4. The day, block by block

Each block ends green: lint (robot.zig and the files it touched; `zig fmt` on those files alone - never a tree-wide
`lint-fix` while other sessions edit), its tests by name, mutations seen red on the test's own line, the journal
line in its plan, its code shown in the reply. The times are estimates; the blocks are in priority order, so a late
day drops the last ones first.

### A. N1d - THE DECISION's COMPOSITION (08:00-10:30)                     nablamimic_plan.md, N1d

WHERE: robot_track.zig, beside `Fleet.driveOnce` (robot.zig cannot import robot_track).
WHAT THE DEVICE DOES, AND SO WHAT IS DIFFERENTIATED (read Dec 8, robotgpu.zig): at a decision the policy's choice is
blended into the action given at the decision before (`filter_decision`, `givenAtDecision`: the offsets at the
resident's `filter`, 0.25; the limbs' stiffnesses at `stiffness_filter`, 0.5); at each physics step the applied
action moves toward the given one at the fleet's `action_filter` (`filter_actions`; 1, a copy, by default); each step
the targets (`applyAction`, then `rbt.clampBalls`), the floor's contacts, the servo with the limbs' stiffness, the
step.
STEPS
  A1 THE RECORD: `DecisionRecord` - per physics step its start (q, v, the warm start), the given and applied actions,
     the targets and the servo's inputs - written by a `decideRecorded` that blends the choice by
     `rbt.filteredActionNumber` and then calls the fleet's own `driveOnce` for each physics step: the truth is the
     trainer's step, not a copy of it.
  A2 THE BACKWARD: `decisionBackward` - for each physics step in reverse: `stepBackward` (the torques' cotangent), the
     servo's (`servoTorquesBackward`: the state's, the targets', the stiffnesses'), each boxed ball's target
     (`ballTargetInBoxBackward`), the offsets (`applyActionBackward`), the physics-rate filter; then the decision's
     blend - the choice's cotangent f g-bar, the given-before's (1 - f) g-bar, carried to the decision before.
  A3 ITS TEST: Geno's own model posed on the floor, standing on its feet, the solve converged (as N1c's); the
     cotangents of the state at the decision's start, of the choice and of the given-before against central
     differences of `decideRecorded` itself - the active rows and the clamps unchanged across every difference
     (refused otherwise, as N1c's test refuses them); Richardson's extrapolation where the contacts curve the step.
     And the record replays its decision to the bit (N0's property, one level up).
  A4 SEEN RED: the blend's share dropped, the given-before's carry dropped, a ball's box skipped, a servo channel
     dropped, the steps taken in the wrong order.
DONE WHEN: the test green, five mutations red on its line; the journal's N1d line. ABOUT 2.5 h.

### B. THE CODE's HEALTH, THE QUICK HALF (10:30-11:30)

  B1 ROBOT.ZIG's HEADER AS A MAP of its 50 sections (C3's form, robotgpu.zig's example) - what is where, each banner
     to search for; the adjoint's four sections named together (the tree, the floor and Newton, the servo, the
     action's targets).
  B2 THE N TESTS' PAIRED STEPS MADE ONE: `pairedSmoothStep` is `pairedFloorStep` with no floor - one helper.
  B3 C6, THE DORMANT PATHS MARKED (F7): each one's doc says "dormant: no recipe since the fifth night turns this on" -
     FPO and the planners' distillation on the action flow, the one-step planner and scorer, the dense tanh world
     form, SuperTrack's distance as the default objective. Docs only; removal stays Simon's call.
  B4 THE PLAN SAYS WHAT IS TRUE: E9 and E12 marked built (their checks, Dec 8); the top status paragraph's tenth
     night line already says how it ended.
CHECK: the robot roots green (B2 moves tests); lint. ABOUT 1 h.

### C. N2's FIRST HALF - THE EXACT GRADIENT ON REAL STATES (11:30-14:00)  nablamimic_plan.md, N2

  C1 THE STATES: the ninth night B's policy (its `tracker.znet`, its recipe for the learner's shapes) acting on the
     CPU fleet from the clips' starts - windows of 64 decisions, each decision recorded (A1). Read, not trained (D2).
  C2 THE SIMULATOR's ACTION GRADIENT along each window, through the recorded decisions (A2) - the open-loop part,
     the policy held: d(the window's tracking loss)/d(each action), for windows of 1, 8, 20 and 64.
  C3 THE PAPER's MEASURES on it: each window's gradient norm against its length (growth), each sample's tail over the
     batch's median (∇Mimic's clipping reads it at kappa = 3), the share a clip would cut; the steps after a reset
     marked apart (N1c's measurement: from a cold start while sliding, 3 rounds are not converged).
  C4 FOR TOMORROW (written, not built): the policy's backward on the CPU twin (closed-loop BPTT), and the world
     model's gradient at the same states - the cosines that decide G1.
DONE WHEN: a table of norms and tails by window length, written to the plan, from a test that prints it under
`-Dtest-report` (a measurement asserts what it can: finite, the replay exact). ABOUT 2.5 h - the least certain block.

### D. E13 - THE TENSOR CORES' SPIR-V MADE VALID (14:00-15:30)           robotgpu_plan.md, E13 (F18)

  D1 Read what the Vulkan memory model asks of the kernels (no `Coherent`, no `Volatile`, a barrier's semantics) and
     what the legaliser (`spv_vulkan.zig`) emits where it plans cooperative matrices.
  D2 There, declare `VulkanMemoryModel`, set the module's memory model to Vulkan, and make the device with the
     `vulkanMemoryModel` feature.
  D3 CHECK on the device: `vk-host-test`'s kit products with the validation layer on - no spirv-val error, every
     product within its bar; the kernels' WGSL untouched (`zbuild robotgpu-wgsl`); E13's own check, the laptop's dry
     run with the validation layer on - no spirv-val error, the products within their bar.
ABOUT 1.5 h.

### E. C5 - ONE OPTIONS STRUCT (15:30-17:00)                             robotgpu_plan.md, Track C (F6)

  `resident.Options` saved as it is, `SavedOptions` gone, the state header's padding no longer by hand;
  `lab.SuperTrackLearner` holding one `Options` for its sixty mirrored fields.
  CHECK: the state file's round trip (save, load into a poisoned learner, compare - `poisonLearnerBuffers`); every
  recipe of every night parses to the same values before and after (the lab's recipe tests, and a script that writes
  them out field by field before and after); the robot family's trainer and resume tests; the dry runs of the tenth
  night's recipe and of the eighth's 02 against their kept digits (`--compare`: every table the same). An old run's
  state file no longer resumes (D5). ABOUT 1.5 h.

### F. robots.html, CHAPTER 39 - THE STEP, BACKWARDS (17:00-19:00)

  What a gradient of a step is (the cotangent, the pairing); inverse dynamics' gradient as one more recursive pass
  with three channels; the integrator's; the implicit function theorem at Newton's optimum - H, the active rows held;
  the floor's rows; what a capped solve does to it (N1c's measurement); how each piece is tested (central
  differences, Richardson where contacts curve, mutations). The code quoted through doc-sync's blocks, so it cannot
  drift. CHECK: `zbuild doc-sync`, `zbuild doc-gate`; the styled page built (`zbuild doc-pages`) and sent. ABOUT 2 h.

### G. E5's THREE READINGS (19:00-20:30)                                  robotgpu_plan.md, E5

  B562 back by the lie (face up, on the side, face down) in the returns' probe; B565 the body's verdict beside the
  flow's for every live get-up; B569 the seconds from down to still. Each from lines the runs already write
  (`ReturnLog`, the get-ups' lines). CHECK: the lab's report tests on hand-made lines; the report read on the ninth
  night B's own folder (`--report`, no device) - each new column recounted by hand on three lines. ABOUT 1.5 h.

### H. robot-mocap-tutorial, THREE SECTIONS (20:30-21:30)

  13.17 ASKING A STATE (KL: the goal row, each frame's state, the rollouts in fours, the judge's KL4); 14.4 A FLOW FOR
  THE PAGE (KL5.2: the bfloat16 network file, `flow_page.zflow`, read back within half a step); 16.12 A NIGHT ON THE
  LAPTOP (started by the task scheduler, never from the Claude app, whose updates end its processes; Windows Update
  paused; the GPU's software power cap - 24 W, 90 ms an update against 57.6 uncapped; the stop file; the resume).
  CHECK: doc-sync, doc-gate; the styled page sent. ABOUT 1 h.

### I. THE TEST PLAN's NEXT STAGE - T2b CONTINUED (21:30-23:00)       test_build_everything_plan.md, 9d (D6)

Where it stands (its journal, Dec 8 08:39): the quick tier (`zig build test`) about 2.5 minutes, green, 4,970 tests;
193 tests over the 1 s budget, 1,046 s between them; the longest shard robot_tests' 92.3 s, codecs 50.3 s in one
process, the engine's binary 40.0 s, sound 33.2 s. T2b's rule: the slowest first, each made smaller (shorter takes,
smaller fleets, fewer sweeps) or put behind `slow_tests`, each its own small change with its time before and after.
  I1 MEASURE FIRST: `zig build test test-times` (about 2.5 minutes) - today's table, after yesterday's changes.
  I2 THE SLOWEST, in the table's order - as of Dec 6: the resident's statistics 43.2 s, the weighted PCA 37.6 s (its
     next lever, the rows as slices), the two-hand mixer session 27.8 s, the chunk code 27.8 s, `track.judge` 26.5 s,
     the recovery probe 25.9 s, the kinematic flow 24.8 s - each read before it is cut: what its check needs, how
     much data reaches it, what `-Dtest-report` prints.
  I3 THE ENGINE's BINARY's REPEATS: the mixer's session (27.9 s), the FBX test (16.8 s) and vorbis (8.4 s) run in
     their owners' binaries and again in the engine's through `refAllDecls`; a dedup needs the owners to reach those
     tests first (leaving out `sound.` and `codecs.` lost 53 tests on Dec 6) - measured and proposed, not cut today.
CHECK: each change's test green, its time before and after in the test plan's journal; `zig build test test-times`
at the end - the tier's time against the morning's. ABOUT 1.5 h; a late day leaves it for tomorrow.

## 5. Tomorrow, in order (if today ends where planned)

N2's second half and G1's reading; KL5.3 (as D3 decides); C4b; B694, B698, B700; B687; E6's first lines; A3; E7 (as
D1 decides); robot-mocap 11.17 after G1.

## 6. Decisions (asked one at a time; the recommendation first)

D1 WHAT "NO RUNS" COVERS - DECIDED (Simon, Dec 9: "Dry runs still allowed"): no training run; a batch's dry run
   and its digits, the device's tests and a judge's pass on a run's files still check the work, as before. Not
   chosen: dry runs held back too (recommended); the device's tests held back as well.
D2 N2's STATES - DECIDED (Simon, Dec 9: "Use night B's tracker"): the ninth night B's tracker
   (`night2/02_everything/tracker.znet`, about 2 h from nothing), its policy acting on the CPU fleet from the clips'
   starts - read, not trained; a better tracker redoes the numbers when runs return. Not chosen: waiting for one.
D3 KL5.3 - DECIDED (Simon, Dec 9: "Yes merge the branch. And always work in main."): the flow-player branch merged
   into main (DONE 08:01, the journal), and from now on every piece of work in main, never a branch or a worktree;
   KL5.3 in main's `flow_player`, tomorrow. Not chosen: building it on the branch, or in main before the merge.
D4 THE TUTORIALS' ORDER - DECIDED (Simon, Dec 9: "robots.html chapter 39 first"): the step backwards taught while
   it is fresh, its code quoted through doc-sync; then robot-mocap's three sections. Not chosen: robot-mocap's first.
D5 C5 AND OLD STATE FILES - DECIDED (Simon, Dec 9: "New layout only"): `resident.Options` saved as it is, the
   old layout refused - an old run's state file no longer resumes; its network files (`tracker.znet`, `flow.znet`)
   still start a run. Not chosen: a reader of the old layout kept beside the new.
D6 THE TEST PLAN - DECIDED (Simon, Dec 9: "Include its next stage"): T2b continued, today's last block (I). Not
   chosen: leaving it to its own session (recommended).
D7 THE DAY's ORDER - DECIDED (Simon, Dec 9: "Keep this order"): section 4's, A to I - ∇Mimic first, then the
   backlog, the code's health and the tutorials, long blocks alternating with short ones; a late day leaves the last
   blocks for tomorrow, in the same order. Not chosen: the tutorials and the cleanups earlier; the test plan earlier.

## 7. Journal

- Dec 9, 07:50: written from the study above. D1-D7 open.
- Dec 9: D1 DECIDED - dry runs still allowed; sections 2, 3 (E7), 4 (D's and E's checks) revised.
- Dec 9: D2 DECIDED - N2's states from the ninth night B's tracker (block C as written).
- Dec 9, 08:01: D3 DECIDED, AND THE BRANCH MERGED. `git merge-tree` first: one conflict, build.zig, where main's side
  was empty and the branch's added the `flow-judge` step - taken. The merge commit 891aac4d (main d6c617ee and
  flow-player b5ef733f): the judge's step, `tools/flow_judge.zig` as the branch committed it, the night's two scripts
  (`build_night_page.ps1`, `morning_report.ps1`); `flow_player` itself was already the same in main. Then the
  worktree's own uncommitted judge - Dec 8's KL4, the states asked and the stillness rule, +568 lines - copied into
  main as a change of the tree (main's committed judge and the branch's the same bytes first). `zbuild flow-judge`
  builds it, the tree lints clean, and it judges the tenth night's dry run in 14 s - its KL4 and T5 lines there,
  meaning nothing on an untrained flow. LEFT IN THE WORKTREE (`C:\dev\zimr_flow`), uncommitted: its
  `rollouts.bin`, 18 MB against the 1.5 MB committed - Simon's to keep or drop; the worktree itself, to remove on his
  word. Not pushed.
- Dec 9: D4 DECIDED - robots.html's chapter 39 first (block F), then robot-mocap's sections (block H).
- Dec 9: D5 DECIDED - C5 with the new layout only (block E as written).
- Dec 9: D6 DECIDED - the test plan's next stage in today's list, as block I.
- Dec 9: D7 DECIDED - the order as written. Every decision listed back for Simon's agreement.
- Dec 9: FINAL, and started (Simon: "Agree ... Work in a loop independently."). Block A begins.
- Dec 9, 08:40: BLOCK A DONE - N1d, the decision backwards (`nablamimic_plan.md`'s journal): the composition, its
  test on Geno (the record replays to the bit; every input within 0.26% of its largest), seven mutations red, the
  roots it touches green. Block B next.
- Dec 9, 08:45: BLOCK B DONE. B1 robot.zig's header a map, and a banner for the tracker's vocabulary
  (`robotgpu_plan.md`, C3). B2 one paired step for the N tests, a mutation red in both (`nablamimic_plan.md`). B3
  C6's five dormant paths marked, the planner's claim checked against every recipe since the fifth night
  (`robotgpu_plan.md`, C6). B4 done in block A's turn. The robot-mocap tutorial's stale `Fleet` fold regenerated.
  Lint, doc-sync, the folds, robot.zig's tests green. Block C next.
- Dec 9, 09:20: BLOCK C DONE - N2's first half (`nablamimic_plan.md`'s journal has the table). B5 in robot.zig
  (the bodies' states to q and v), the tracking's gradient and the window backwards in robot_track.zig, each with a
  test against differences and mutations red (3 and 4); `geno_trainer --gradient-probe` on the ninth night B's policy:
  every record replays, every gradient finite; the first choice's gradient grows 20x from 1 to 64 decisions where no
  fall is in the window, and past NablaPO's clip at 3 are 0.3%, 4.4% and 17.8% of the samples at 1, 20 and 64. C4
  written for tomorrow. The robot-mocap tutorial's `Fleet` fold regenerated again. Block D next.
- Dec 9, 09:55: BLOCK D DONE - E13 (`robotgpu_plan.md`'s E13 and journal): the legaliser's seventh adjustment (the
  Vulkan memory model where cooperative matrices are, every workgroup access non-private) and the device's two
  features; its test and three mutations red; the kit's device checks, the WGSL whole; the laptop's dry run with
  validation on silent, its control (Dec 8's trainer) showing F18's three errors. Block E next.
- Dec 9, 10:35: BLOCK E DONE, its first half (`robotgpu_plan.md`'s C5): the state file's options written field by field,
  `SavedOptions` and its hand padding gone, ZSTSTA34; a test of the bytes, mutations red; the trainer's roots green; the
  ninth night B's recipe dry-run before and after on the laptop, all 22 tables the same (and so the 5060 repeats itself
  on the tracker's path). NOT DONE, A QUESTION FOR SIMON: `lab.SuperTrackLearner` holding one `Options` would change
  every recipe's syntax and make every written run.zon unreadable; recommended, keep the checked mirroring. The
  robot-mocap tutorial's state-file passage and folds brought to the new layout.
- Dec 9, 10:35: BLOCK F DONE - robots.html's SECTION 62, "The step, backwards" (Part IX; the plan's "chapter 39" was a
  slip: 39 is taken, and the course numbers its sections in the order they were built). What a step's gradient is and
  the pairing every test differences; inverse dynamics as one more pass with three channels; the integrator; Newton
  by the implicit function theorem; the floor's rows; what the capped solve does; how each piece is checked; from a
  step to a window, with today's measurement. Seven folds of the source (`inverseDynamicsBackward`,
  `positionStepBackward`, `stepBackward`, `turnedFrameBackward`, `pairedStep`, `bodyStatesBackward`,
  `Fleet.windowBackward`). doc-sync, doc-gate, doc-folds green; the styled page sent. Block G next.
- Dec 9, 10:40: BLOCK G BUILT - E5's readings. B562 BACK BY THE LIE: `track.Lie` (face up, on a side, face down) by
  the root's facing at rest turned by its rotation, upward against cos 60 degrees; `clipLies`; the report's returns
  rows of a fallen group split by lie (`returnsCountAt`, `writeReturnsRow`); the trainer's report built once in a
  section of its own ("A folder of runs, reported"). Cross-checked by the bodies' places alone: the get-up take lies
  face up in all its 279 lying frames - the probe samples one lie today. B569 THE SECONDS TO LIE STILL: the live
  loop's `DownSince`, `noteDown`, `chooseStill`; two fields on the round's line; a "still s" column in the rises
  table; tests for each. B565: the tallies are in the rises table; a verdict per get-up needs new records.
- Dec 9, 10:45: BLOCK H DONE - robot-mocap-tutorial's three sections. 13.17 ASKING A STATE: why a state (a frame
  before cannot tell a walk from a walk before a fall), the goal row widened to five, each frame's own state a second
  ahead, the rollouts asked in fours, the judge's KL4 as the code reads it - the head over 1.3 m, under 0.8, the
  nearest take a dance; reached within 6 s, held at 70%, never still past the takes' own longest spell (folds:
  `BodyState`, `writeBodyStates`, `judgeStretch`). 14.4 A FLOW FOR THE PAGE: bfloat16 rounded, not cut - within half
  a step, 2^-8; `flow_page.zflow`, read back before it is written (folds: `largestHalfSteps`, `writePageFlow`). 16.12
  RUN A NIGHT ON THE LAPTOP: outside the Claude app, Windows Update paused, a GPU logger that exits, the power cap,
  the stop file, the resume. doc-sync's list for the page gains `tools/flow_judge.zig`, which the states' section
  folds. doc-sync, doc-gate, doc-folds green; the styled page sent.
- Dec 9, 11:40: BLOCK G FINISHED - B569's dry runs. The first (10:50): the new columns written, every still body at
  0 decisions - the fallen starts begin lying at rest, still when first found down. So a fallen start's FIRST period
  down in its episode is noted as come still already (its later periods, falls after a rise, counted as any);
  `DownSince.episode` optional, none before the first. Dry runs two (11:08, fallen starts left out whole) and three
  (11:27, the rule as built): rc 0, 2.2 minutes trained each, `live_stilled` 2, 0, 1, 2, 3, 5, 3, 2 over rounds 2-9,
  `live_still_decisions` 0 throughout - every body counted was still the round it was first found down: at the round's
  resolution a fall settles within one round's acting, and the waits are for room (`live_waited` up to 15), not for
  stillness. B565's per-get-up verdict still needs new records.
- Dec 9, 11:40: BLOCK I DONE - T2b continued (test plan's journal, Dec 9 entries). I1: the tier GREEN at 10:53, 5,005
  tests, 2 min 22 s. I2, each change alone before and after: the weighted PCA 29 s to 2 (`eigh` by rows, bit for bit
  against the `at2` version, a mutation failing it on its own line); `track.judge` 17 to 11 (the hand fleets stop with
  their first episodes); the kit twin's blocked products read once a row and a column - the chunk code 16 to 5, the
  kinematic flow 15 to 3, the pose autoencoder 9 to 2, the projected statistics 28 to 13 (the blocked products' bit
  test green, summing backwards failing it, `test-zimrnum-fit` green); Newton's Hessian and Cholesky by rows (16 to
  14, 11 to 11 - exact, kept); the mixer's soak seven minutes, 18 s to 12. I3: measured and proposed - the engine's
  binary's 98 `sound.*` tests all run in sound's root (27.7 s to save, nothing lost); codecs' 40 engine-only tests to
  be reached from codecs' root first (47.9 s). CHECK: the tier GREEN at 11:39, 2 min 7 s, its tests' time 989 s to
  761 s, over budget 877 s to 653 s, robot_tests' longest shard 78 s to 55.
- Dec 9, 12:32: PAST THE PLAN - TOMORROW's LIST BEGUN (Simon: "work in a loop independently"; the day's blocks done
  by 11:40). N2's SECOND HALF DONE AND G1 READ (`nablamimic_plan.md`, C4.1-C4.3 and the status line): the kit on held
  actions (`heldRollout`, `heldBackward`, `heldTotals`; its slope test on the twin, two mutations red), the probe
  restructured to roll in lockstep and ask the night's world model on the device. G1 PASSED by its "or more": the
  world model predicts a window's tracking within 3% at one decision, yet its gradient's median cosine with the exact
  one is 0.59 there and 0.15 over twenty decisions, the bulk as far off as the tail. The quick tier green after the
  kit's changes (5,006 tests, 1 min 40 s). ROBOT-MOCAP 11.17 WRITTEN (the plan's "after G1"): "The world model's
  gradient beside the simulator's" - the question, the one objective, the held rollout and its backward as folds, the
  checks, the two tables, the reading; robots.html's window section points to it. doc-folds, doc-sync, doc-gate green;
  the styled page sent. Next: `nablamimic_plan.md`'s N3.

## The afternoon, past the plan (Simon, 13:40: "Do as you wish. I think you can clear the zig cache to make room. Always be careful when deleting things. Dont break my machine.")

- 13:52: THE MEAN FLOW's THREE HOURS LAUNCHED (`zig-out/windows/ninth/meanflow_dec9`, the queue, detached): the plain
  flow, the mean flow, the mean flow with the goal's gain column - each 40,000 updates of the chunk autoencoder and
  40,000 of the flow, counted, so that work beside them changes how long they take and not how much they train. Run 1
  ended at 14:44 after 51.5 minutes; the three are read together when the last ends.
- 13:53: THE ZIG CACHE CLEARED, WITH CARE: measured first (156 GB in 34,805 files under `C:\dev\zimr\.zig-cache`), no
  build running, nothing linking out of it; renamed aside, then that one folder removed. The drive went from 44 GB to
  201 GB free. Nothing else touched. The trainer rebuilt cold in 4.5 minutes, the quick tier green after it.
- 14:00 to 14:47: N4a, THE SIMULATOR's GRADIENT's LEARNER ON THE CPU's FLEET, built and checked
  (`nablamimic_plan.md`, section 7): the fleet's step keeps every decision for its backward; `robot_track_gradient.zig`
  holds the window, its pieces, SuperMimic's survival objective, the per-sample clip and PODS's targets; the resident
  learner's `simulator_gradient` option makes a round the window, the walk back and 8 regression steps. Four tests,
  one mutation red; lint and the quick tier green.
- 14:49: THE GRADIENT's HOUR LAUNCHED (`zig-out/windows/ninth/gradient_dec9/01_gradient_hour`, detached) beside the
  mean flow's: a trainer holds 4.1 GB of the laptop's 8 GB of GPU memory whatever it runs, so this run is on the
  portable build (`-Dtrainer-portable=true`, 0.4 GB), which its layout fits. 256 of Geno on the minute, a window of 32
  decisions a round, 2.7 s a round. Its dry run first: 8 rounds, the tripwires hold, judged, rc 0.
- 15:56: THE MEAN FLOW's RUN 2 ENDED (the mean flow, one jump: 1.20 h; its flow's 40,000 updates in 53.1 minutes,
  rollouts sampled 3.6 times faster than the plain flow's, slips and jitter lower); run 3 started. Read when it ends.
- 15:55 to 16:18: THE GRADIENT's HOUR READ, ITS TARGETS FIXED, ITS SECOND HOUR LAUNCHED (`nablamimic_plan.md`,
  section 7): the characters fell less (every 2.1 s to 7.0 s) and tracked worse after minute 30 - the targets held the
  policy's exploration, 99.3% of the regression's loss. The targets now come from the policy alone; tested, one
  mutation red on both tests, lint and the quick tier green. The second hour started at 16:18:21 on the same recipe.
- 16:25: SIMON: "Take a break. Put the system in a stable shape and push. And after that, do a zig build publish
  -Dmode=release". The tutorials' folds refilled and checked, everything committed to main and pushed, then the
  publish. The second gradient hour and the mean flow's run 3 run on by themselves, each ending near 17:20.
- 17:25 to 17:35: THE SECOND GRADIENT HOUR AND THE MEAN FLOW's THREE HOURS READ (`nablamimic_plan.md` and
  `robotgpu_plan.md`, their journals): the simulator's gradient reached SuperMimic's success on the four judged clips
  at 17 minutes (0.98 at 60); the mean flow samples 3.5 times faster than the plain flow and moves as well.
- 17:35: SIMON: "Continue working as much as possible until 22h. You can also continue working on the flow
  visualization by telling the other chat to continue. I have put it under you. ... At 22h we will launch a big 30
  hour training run, that you can use to learn as much as possible about what works and what does not work." The
  flow visualization's chat told to go on through its plan's steps until 21:45 (a message queued for it, his words
  quoted). The eleventh night prepared: `recipes/eleventh_night`, two lanes (`robotgpu_plan.md`'s journal, 18:00).
- 18:00 to 18:45: THE ELEVENTH NIGHT MADE AND DRY-RUN (`robotgpu_plan.md`'s journal, 18:00, says the layout and what
  preparing it found): two lanes, thirteen runs, every dry run green. The flow chat and the test chat told the night's
  hours; both stop builds by 21:45. Beside it, D6's first two pieces - a critic's gradient to the joints - built,
  tested, each mutation red (`nablamimic_plan.md`, 18:45).
- THE ELEVENTH NIGHT's READING, for the morning (from `zig-out/windows/ninth`; no device, nothing trained):
    `geno_trainer_night11_portable.exe --report=night11_cpu --control=01_gradient_long_plain` - lane C's eight runs
        against its plain run at equal rounds: the training by iteration, the judge, the recovery probe (02's pushes)
    `geno_trainer_night11.exe --report=night11_gpu_b --control=02_tracker_minute` - the foundation, the mean flow's
        rollouts, the simulator's gradient on the takes
    D5 (lane G's 00_world_model_cpu against lane C's 01_gradient_long_plain, started together, the CPU half and half):
        their judge.csv rows at equal minutes - the scratchpad's `gradient_compare.py` reads two runs' consoles and
        judges side by side
    the tenth night's flow again (night11_gpu_a/01_states): `flow_judge --run=...` for KL4, its flow_page.zflow for
        the phone
    the GPU's log (night11_gpu_log.csv): the power cap's share of the samples
- 18:45 to 19:10: D6, THE CRITIC FOR THE SIMULATOR's GRADIENT - EVERYTHING BUT ITS NETWORK (`nablamimic_plan.md`,
  18:45, 19:10, 19:05): the condition's gradient to the joints (`localBackward`, `supertrackConditionBackward`); the
  window valued at its end by a critic (`EndValues`); the critic's lambda-return targets (`valueTargets`). Each
  checked against differences or by hand, each mutation red; lint, doc-sync, the quick tier green. The network
  itself waits on Simon's choice. Not in the night's trainers (built at 17:48 and 17:52).
- 19:10: A FRESH REVIEW OF THE GRADIENT LEARNER's CODE asked of a subagent before the night leans on it for 25 of
  its run-hours (read only).
- 19:10 to 19:50: THE FRESH REVIEW READ AND ACTED ON (`nablamimic_plan.md`, 19:35 and 19:45): a round wasted by one
  broken character's NaN - fixed; the targets' rate guarded; a false bound corrected in the doc, the test and the
  tutorial; the learner refuses planning and a flow actor beside the teacher; the regression in the choice's own
  space added as an option and as lane C's run 9. Both trainers rebuilt (19:32 full, 19:41 portable) and both lanes
  dry-run again.
