# robotgpu plan v8 - one policy, trained through Geno's own physics, that tracks and generates

STATUS (Dec 18 2026): FINAL, UNDER WAY - all six decisions listed back and agreed (Simon, Dec 18: "Agree, final, go").
Today's work is phase A (section 4); tonight at 22:00 the thirteenth night (4.1). Written on Simon's ask the day he
came back: "Now we have to learn as much as possible
from the runs that happened. We also need to make a new version of the plan. That includes the new dynaflow+ plan
and all the remaining items from your current plan." claude.md's "MAKE A PLAN" procedure: the runs read (section 2),
every remaining item of v7, of nablamimic_plan.md and of the day plan of Dec 9 placed (sections 4, 5 and 8), six
decisions open (section 6, D14 to D19), asked one at a time, the plan revised after each, then listed back for
Simon's agreement. NOTHING NEW IS BUILT BEFORE SIMON's GO.
v7 (Dec 5 to Dec 18) is `archive/robotgpu_plan_v7.md`, whole: its journal, its batches, every bank of ideas.
THE MERGE. DynaFlow+'s order of work (`dynaflow_plan.md` 12.3 to 12.6) and ∇Mimic's remaining steps
(`nablamimic_plan.md`: N3 to N6) are this file's now. Those two files keep their designs and their decisions
(DynaFlow+'s D1 to D13, ∇Mimic's D1 to D6), which stay in force. Where this file and an annex differ on ORDER, this
file wins; on DESIGN, the annex does. D19 asks whether this file's journal becomes the one journal of all three.

HOW TO READ THIS FILE
  1  the goal and its proof: one policy, its two dials, the gates G0 to G6          why
  2  what the runs have shown: the twelfth night, DF8's ladder, the nights before    what we learned
  3  the system as built                                                               where everything is
  4  the order of the work: phases A to D, the thirteenth night proposed               what to do next
  5  the tracks: each of v7's placed - on the path, behind a gate, or parked           nothing lost
  6  decisions in force, decisions open (D14 to D19), small questions                  what Simon decides
  7  the rules of the work, the night's checklist among them                           how we work
  8  where the ids went: v7's, ∇Mimic's, the day plan's                                the ledger
  9  the annexes and the references
  10 the journal

NAMES. Gates G0 to G5 are DynaFlow+'s (`dynaflow_plan.md` section 1); G6 is new here (section 1). Stages DF0 to
DF14 are DynaFlow+'s; N0 to N6 are ∇Mimic's, whose own gates are written "∇Mimic's G1" so they never read as
DynaFlow+'s. v7's names keep their meanings (Tracks S, K, H, W, A, N, E, C, J and their steps; B-numbers are v6's,
`archive/robotgpu_plan_v6.md`). New decisions continue DynaFlow+'s numbers: D14 onward.

## 1. The goal, and what counts as proof

WHAT RUNS IN THE END. One network on Geno - THE POLICY - reads the body's state, a noisy reference (a chunk of future
reference states mixed with noise), the flow time t and a masked keypoint condition, and writes a chunk of actions:
PD targets as a pose command and the limbs' stiffnesses, through the action filter. It is trained in one stage
through the exact gradient of Geno's own simulator (∇Mimic's adjoint). At deployment two dials choose what it does:

    t0 near 1, every keypoint on     it TRACKS a clip, one evaluation a chunk
    t0 = 0, some keypoints on        it GENERATES a whole-body motion that meets them (pelvis, head, hands, feet)
    t0 = 0, no keypoint              it GENERATES freely: motion of the takes' kind, from noise

This is v7's STUDENT, reached without a teacher, a planner or a kinematic flow: at t0 = 0 no reference is in its
servo, its goal is the keypoint condition, and the noise that names its way is its own. v7's two goals are what the
dials must reach. GOAL I, THE RETURN: beat SuperMimic from a couple of minutes of mocap plus the get-up takes - in
tracking, in robustness, and in the fluid return from very large pushes: get up, walk back. GOAL II, THE NAVIGATOR:
the same policy told where to go by a sparse query (keypoints) instead of a clip.

FIVE FIRST-CLASS CITIZENS (Simon, Nov 29) still bind every step: the action filter; joint stiffness as action;
planning (now DynaFlow+'s sampler, each Euler step's chunk rolled on the true physics - its D10); the skip model
(Track J, parked, its kit kept; DynaFlow+'s D9 names it the step up if the two regimes run short of room);
SuperMimic's start bins.

THE PROOF, IN GATES. Each has its bar written before its run.
  G0 THE GROUND HOLDS - HALF READ (2.1). Under pushes: PASSED WITH A WARNING - the exact gradient stays up and keeps
     tracking for 16 hours and learns the best recovery ever measured here, then turns jittery after 9 hours (the
     rate's gradient is missing: D16). Its scale: UNANSWERED - the run on the 14 takes never started; the thirteenth
     night asks it (D15). G0 gates DF9 and after (DynaFlow+'s D13).
  G1 THE TRACKING REGIME COSTS NOTHING (DF8). At t0 = 0.99 with every keypoint on, the policy reaches N4a's success
     on the minute's four clips (every whole clip completed from its first frame, normalised return 0.82 or more)
     within 432 rounds - 1.5 times the 288 that N4a's control needed - on the same 256 characters. NOT YET (2.2):
     the best rung, 23, read 0.800 at round 144 against the control's 0.751 there; its round 192 is next.
  G2 IT GENERATES, AND STAYS UP (DF9). From standing, no keypoint, K = 5 Euler steps: at least 90% of 200 rollouts of
     20 s never fall; their poses' coverage against the takes' at least twice the one-step sampler's; at least 80%
     stay up under a 3 m/s push at 4 s. This is v7's L7, the free student.
  G3 SPARSE KEYPOINTS ARE MET (DF9). With 5, 3 and 1 point(s) taken from held clips: success at least 95% on each,
     G-MPKPE at most twice the dense tracker's on the same clips. This is the first half of v7's L8, the navigator:
     its query is a keypoint condition.
  G4 THE TWO SCALING TRICKS MATTER HERE TOO (DF9): the value tail removed, and separately window continuation - the
     tracking success falls; on the held take too once the data ladder reaches the takes.
  G5 ON THE DEVICE, ON THE TAKES (N3, DF11): the 14 takes, 1,024 characters, G1 to G3 again on held clips.
  G6 THE RETURN - NEW, ADDED WITH D14 (GOAL I's centre, v7's L5). From the fallen probe's lies and from pushed
     falls, the policy at t0 = 0 with home's keypoints (the pelvis standing where it was, the head above it) gets up
     and walks back: on its feet within the get-up take's own rise plus 2 s in half the starts or more, back in
     pose and place within 6 s, and 15 points above N4a's tracker shown the rule's mocap rise on the same starts.
     Its data is the get-up takes and the falls the fleet makes (fallen starts). If G6 fails where G2 passes, the way
     back is v7's: the kinematic flow's get-ups given as references (Tracks K and H), which is why their built parts
     are kept, not deleted.

THE SCOREBOARD: v7's, unchanged (`archive/robotgpu_plan_v7.md` section 1: (a) minutes to SuperMimic's success to (i)
the student's time a decision), plus DynaFlow+'s generation measures - the falls a second, the poses' coverage
against the clips', MPKPE and G-MPKPE (DynaFlow+'s 5.9).

## 2. What the runs have shown (read Dec 18)

2.1 THE TWELFTH NIGHT (launched Dec 9 at 22:00; ended by the machine at 34 hours; read with Simon Dec 18). The table
of every run is in `examples/geno_lab/recipes/twelfth_night/README.md` ("Read"); the reports are
`zig-out/windows/ninth/night12_*/report.txt` (`geno_trainer --report=<lane> --control=<run>`).

  THE MACHINE ENDED IT, THREE WAYS, NONE OF THEM A TRAINER'S FAULT.
  * The lid was closed at 08:23 on Dec 11 ("Reason: Lid" in the system's log). Modern Standby slept the laptop
    through both trainers' keep-awake requests for 19 hours.
  * Windows Update woke it at 03:41 on Dec 12 and restarted it 15 seconds later. Nothing resumed after the boot.
  * From 09:58 on Dec 10 the GPU ran under its SOFTWARE POWER CAP (`clocks_event_reasons` 0x4): about 24 W against
    61 to 66 W before - 68% of the log, all of G02 and G03. Dec 9 measured what it costs: 90 ms an update against
    57.6 uncapped. Why the cap engaged at that hour is not known (v7's journal, Dec 9, already asked).
  Fourteen of the 48 hours were lost. G0's scale run, six ablations and the seed-2 control never started.

  D5 - THE WORLD MODEL's GRADIENT AGAINST THE EXACT ONE (G00 against C01: one CPU fleet, the same task, the CPU
  shared 8 threads and 8): A SPLIT.
  * Per iteration, level: the training's falls 0.0050 a character-second against 0.0049 at iterations 1,500 to
    1,700.
  * Per minute, the world model is faster - its learner on the GPU, 2.36 s a round against 3.90 - and reached the
    judge's ceiling (511 s, every clip completed) at 40 minutes, the exact gradient at 131.
  * The exact gradient leads the first half hour (5 judged falls of 60 at 15 minutes; the world model 29 at 12).
    At three hours their precision is split: the exact gradient's joints are closer (2.5 against 3.6 degrees), the
    world model's bodies closer in the world (2.2 against 3.6 cm, the root 2.5 against 3.1 cm); return 0.98 both.
  * From pushes neither had trained on, the world model's policy came back 31% of the time at 1 m/s, the exact
    gradient's 18%.

  G0 UNDER PUSHES (C02, 16.1 hours, the foundation's pushes: 0.5 a second up to 5 m/s, at full strength from
  iteration 2,000): THE BEST RECOVERY MEASURED, THEN A DECAY WITH A CAUSE.
  * The judge (no pushes) stayed at its ceiling for the whole run.
  * By 8 hours: 88% back from 1 m/s pushes, 48% from 2 m/s, the half-way speed 1.96 m/s. Every other run of the
    night was below 1.0 m/s; the foundation at 6 hours came back from 34% at 1 m/s.
  * From iteration 11,000 (about 9 hours) it decayed while the pushes stood still (2.75 m/s on average since
    iteration 2,000): the training's falls 0.0050 to 0.018 a character-second, the judged joints 3.4 to 8.1
    degrees, 1 m/s 88% to 64%, 2 m/s 48% to 19%.
  * THE TELL: in its recoveries the action's rate of change went from about 1 a second to 8 to 12. The policy's
    gradient norm grew tenfold, steadily, from the start.
  * THE CAUSE, IN THE CODE: N4a differentiates two things - SuperMimic's tracking total and the soft termination
    (`Fleet.trackingGradientOfState`, `rbt.superMimicTrackingBackward`). The reward's action-rate penalty (weight
    -0.1, `superMimicActionRate`) and its joint-limit penalty (-2.0) are scored and never differentiated, so nothing
    in N4a's gradient opposes a chattering action. The world model's learner differentiates the rate
    (`robot_latent_kit`'s `actionRateAt`); DynaFlow+'s objective has it (its 5.5, weight 0.1). D16.

  THE ABLATIONS, AT EQUAL ITERATIONS (the training's falls a character-second over iterations 1,000-1,500 and
  1,500-2,000; the control: 0.0071 and 0.0049):
    512 characters with 16 regression steps   0.0037 and 0.0025   half the falls, at twice the time a round
    the PODS step doubled (0.16)              0.0056 and 0.0036   a quarter fewer, at the same time a round
    32 regression steps                       0.0063 and 0.0049   ahead early, level by 1,500; 35% more a round
    no survival term                          0.0114 and 0.0091   twice the falls: survival counts
  Every one reached the judge's ceiling by iteration 2,000, so the judge ranks none of them; the training's falls do.
  THE NOISE BAR IS MISSING: the seed-2 control never ran, so each difference above is read against the counts'
  errors alone, which a second seed of one recipe exceeds.

  TRACK K - THE MEAN FLOW SATURATES WITHIN AN HOUR (G03, cut at 375,000 of 480,000 updates): slip 0.74 to 0.92 cm a
  frame and jitter 0.13 to 0.18, flat from 25,000 updates - the flow phase's first 50 minutes - to the end; the loss
  1.3 down to about 0.65. Thirteen hours bought nothing these measures see.
  KL STATES (G01, the tenth night's run again, 7.3 hours, finished): slip raw 0.79 cm a frame (0.25 shown with the
  locks released at 20 cm), novelty 1.89. From the takes' lying frames 20 of 24 rollouts rise, but slowly: median
  13.9 s against the takes' 4.1 (3 of 24 as their bars ask). From simulated falls the rollouts begin 65 cm a joint
  from the body (a snap of 62 m/s), as in N7. Its page file is kept (`flow_page.zflow`, 67 MB): KL5.3's input.

  THE FOUNDATION ON THE MINUTE (G02, 6.2 hours, the world-model tracker with everything on): flat at 1.6 to 2.0 s
  judged for 3,000 iterations, then 3.2, 6.2 and 39.6 s at 4,000, 5,000 and 6,000; 2 of 4 clips completed at 6
  hours, the get-up's starts failing within 9.7 s; 34% back at 1 m/s. G00 - the same learner on G00's recipe -
  reached the ceiling in 40 minutes. The two recipes differ in ten things: the device's fleet and 1,024
  characters, the pushes, the blends, the fallen starts, the aftermath, the returns' window, the phases, the
  planners, the teacher's ways, the policy's width. WHICH OF THEM COSTS THE ORDER OF MAGNITUDE IS UNMEASURED.

2.2 DF8's LADDER (the cloud container, Dec 17-18, 4 cores; `dynaflow_plan.md` 12.6 and its journal have every number;
read on 60 starts at equal rounds - the starts' normalised return, then how many of the 60 fell):
                                          round 48     96           144          192
    01  N4a's control                     0.519  38    0.581  23    0.751  11    0.898   3   (success at 288)
    20  H = 1, every flow time tracking   0.358  43    0.592  20    0.593  21    0.696  12
    23  20 scored by N4a's kernels        0.484  33    0.599  23    0.800   8    (stopped at 179)
    19  H = 3, every flow time tracking   0.383  44    0.420  35    0.532  25
    21  19 with sigma halved              0.437  38    0.553  27    0.611  23
    22  19 at H = 2                       0.433  41    0.509  34    0.565  20
    24  14 commanded by pose              0.095  55    (stopped at 89)
    25  19, a chunk's first choice alone  0.403  39    (stopped at 62)
  * THE FLOW TIME's SPREAD IS THE LARGEST COST: every flow time tracking leads its U(0, 1) twin at every judgement
    past the first, at H = 1 and at H = 3.
  * THE CHUNK's COST IS ITS EXPLORATION CARRIED OPEN LOOP (21): sigma halved at H = 3 is level with H = 1 at round
    144; H = 2 sits between. A chunk's own exploration is built (`chunk_exploration`); 25 tries its first mode.
  * THE OBJECTIVE (23): DynaFlow+'s learner at H = 1, scored by N4a's kernels instead of its own chunk terms, passed
    the control at round 144. So the chunk terms (DynaFlow+'s 5.5: beta, the space's weights, the aux terms) are what
    the H = 1 tracker lacked - to be confirmed at round 192 by 23's own rule.
  * THE POSE COMMAND TRAINS AWAY FROM ITS REFERENCE (24): its window's tracking cost 2.4 at round 1 rising to 3.0
    by round 81, where the tracker's form held 1.3 to 1.5; its gradients 2 to 4 times larger; at round 48 below
    the servo holding the start pose. Read before any run commands by pose: the command's zero, DF2's adjoint on a
    whole window against differences, the ramp, the ranges' margin.
  * T's floor stays (18); a flow time a chunk does not help (11); a chunk replanned at play time does not rescue a
    policy trained on whole chunks (09).
  * N3a - the CPU adjoint recast per body, per row, per degree of freedom, as the device will run it - is done but
    for the two solves (`nablamimic_plan.md`'s journal); N3b's record is next.
  The container stopped 23, 24 and 25 before their rules' rounds: they run again here, from their recipes.

2.3 THE NIGHTS BEFORE (v7's section 1 has them whole, v6's section 4 every number). Tracking the minute saturates
early. No tracker got up from a lie under a standing reference - 0 of 99 - but from the get-up clip's own lie 22 of
22. Pushes: 92% back at 2 m/s on the minute alone (the fifth run), none at 4. Plans scored by the reward alone found
nothing far from the reference and never taught. A student on real starts with a lane of a quarter was the best by
far and learned slowly. The kinematic flow replays its takes, and its get-ups from falls start far from the body.
The eighth night's chunk code diverged; the ninth made no proof; the tenth was cut by the Claude app's update.

2.4 WHAT THEY SAY TOGETHER.
  * THE EXACT GRADIENT IS THE STRONGEST TEACHER WE HAVE: the closest joints and by far the best push recovery
    measured. Its two weaknesses each have a fix in hand: its pace on the CPU (N3, the device's adjoint) and what it
    is not told (the rate's gradient, D16).
  * THE WORLD MODEL is quicker on an easy task and an order of magnitude slower with everything on; why is
    unmeasured. It stays the control, and DynaFlow+'s D2 fallback.
  * v7's LINE - a kinematic flow proposes, a tracker follows, planners choose, a student keeps - has in twelve nights
    produced neither a get-up from a lie (L5) nor a student that stands alone (L3), and its flow stops improving
    within an hour of training. It failed at its seams: the tracker cannot follow a reference from a pose it has
    never been in (0 of 99), the flow's get-ups from falls start far from the body, the plans never taught.
  * DYNAFLOW+ REMOVES THE SEAMS. One switch away from N4a it already tracks as well as N4a's control (23), and what
    still separates its own form from that is named: the exploration carried open loop, its chunk terms, the pose
    command.
  So THE CRITICAL PATH IS DYNAFLOW+ (D14): G1 by day on the laptop, G0's scale half and the rate's gradient by night,
  then G2 and G6; N3 written beside it, for G5's pace. v7's line is kept, not deleted: its built parts are G6's
  fallback, and its measures are everyone's.

## 3. The system as built

The parts this plan works on (v7's section 2, in the archive, has the resident trainer, the device fleet, the kit
and the room in full; `dynaflow_plan.md` section 3 has each piece of the method against the code):

    src/robot.zig                      Geno's physics; its adjoint (N1) recast per piece for the device (N3a); the
                                       pose command and its adjoint (DF2)
    src/robot_track.zig                the CPU fleet; SuperMimic's reward and the gradients of its tracking and
                                       soft termination; the judge; the probes (pushes, returns)
    src/robot_track_gradient.zig       N4a: the exact gradient's learner - windows, pieces, the clip, PODS targets
    src/robot_critic.zig               the critic (DynaFlow+'s DF5, ∇Mimic's D6), behind a switch, off
    src/robot_dynaflow.zig             the chunk's space, the condition and its sites, the chunk terms (DF1, DF3,
                                       DF4, DF6)
    src/robot_dynaflow_learner.zig     the chunk learner and policy, its exploration modes, its file (DF3, DF4,
                                       DF7)
    src/robot_dynaflow_trainer.zig     DynaFlow+'s run in the trainer: carried on, its file's meaning, generation
                                       judged
    src/robot_track_resident.zig,      v7's foundation: the world model, SuperTrack, the planners, the student
    src/robot_latent_kit.zig
    src/robotgpu.zig, robotgpu_host    the device's fleet - the forward kernels; N3b's backward next
    src/character_flow*.zig            the kinematic flows (Track K)
    tools/geno_trainer.zig             recipes, queues, reports (`--report`), DynaFlow+'s mode (`runDynaFlow`)
    scripts/geno_judge_table.py        DF8's instrument: each judgement's return and falls over the 60 starts

THE MACHINES. The laptop: 16 threads, an RTX 5060 laptop GPU with 8 GB, of which the full trainer holds 4.1 GB, so a
second run beside it uses the portable build. The cloud container: 4 cores, 15 GB, lavapipe - correctness, not speed
(a round there took 6.8 to 7.3 s, about 0.39 of the laptop's pace). The compiler is the repository's
`minimum_zig_version`, 0.18.0-dev.1829+2d368e17e since Dec 17.

## 4. The order of the work

PHASE A - NOW (this week)
  A0 THE COMPILER ON WINDOWS (Dec 18, under way). Synced to the cloud's push; Zig dev.1829 installed in C:\dev and
     named in the user PATH; the line endings stated (`.gitattributes`: a Windows checkout had written CRLF into the
     112 files the cloud's commits touched, and the gate failed on them); the old compiler's cache cleared; the
     tutorials' folds regenerated. Left: the gate green; both trainers built with the new compiler and a recipe
     dry-run on each; `vk-host-test` on the 5060; `test-everything` at a night's start or end.
  A1 THE MACHINE (D17, DECIDED): Simon keeps the lid open; no setting is changed.
  A2 DYNAFLOW+ TO G1, BY DAY ON THE LAPTOP (DynaFlow+'s 12.6, continued). Hour-long runs are allowed by day (since
     Dec 9); each recipe's `physics_threads` raised from the container's 4 to 14. In this order:
       1. 23 run again to round 192 - its rule decides whether the chunk terms are what to change (then each term a
          run beside 23: beta, the space's weights, the aux terms).
       2. 25 to round 144 - a chunk's first choice alone explored; by its rule, then one draw held, then root H.
       3. 24's POSE PATH READ, before any run commands by pose: the command's zero (each joint's range's middle,
          where the tracker's zero is the reference's pose); DF2's adjoint on a whole window against a finite
          difference of the window's T; the ramp; the ranges' margin. v7's C7 (one table for a pose command's
          ranges) joins it.
       4. 16 - G1's ATTEMPT, carried on to round 432: rung 3 (or H = 2) with the floor, the exploration and the
          objective that 1 and 2 favour.
       5. 26 - generation judged beside tracking (12.6's 3a), once the pose path holds.
     The cloud container stays the place to build and check pieces from the phone (correctness on lavapipe); runs
     move to the laptop, at about 2.5 times the container's pace.
  A3 THE RATE's GRADIENT IN THE FLEET's OBJECTIVE (D16, DECIDED): the action rate's gradient on the choices - and the
     joint-limit penalty's through the adjoint - behind a switch, off by default, in the SuperMimic objective that N4a
     and DynaFlow+'s `.kernels` share; each against differences; a mutation each. Its long run on a later night.
  A4 THE THIRTEENTH NIGHT, TONIGHT AT 22:00 (D15, 4.1): G0's scale half, G1's attempt, the noise bar - 3 hours each.

PHASE B - G1 READ
  B1 DF9's night: G2, G3 and G4, after G0's scale half - its recipes at G1's settings; the data ladder: the minute,
     the eight takes in assets/lafan1, then the 14 with one held out.
  B2 G6's probe written: the fallen probe and pushed falls played at t0 = 0 with home's keypoints - DF9's readings
     beside the returns' probe.
  B3 DF10's dials in the lab (a policy played at its two dials, on the phone); DF12's chapter as each part settles.

PHASE C - N3 ON THE 5060 (beside phases A and B; ∇Mimic's N3 to N5)
  C1 N3b's record (12.6's 3b): two kernels around the step program - the start before `filter_actions`, the end
     after the step program and before `advance_frames` - against the CPU window's record, to the bit. On the 5060
     here; on lavapipe in the cloud.
  C2 N3b's backward kernels in 12.5's order - the positions' step, the velocity's bound, the passive forces, then
     the rows, the tree passes, the two solves - each against N3a's function on the twin, to the bit.
  C3 N4's device learner with the chunk and the critic in it from the start (DF11's code): one device learner for
     both plans.
  C4 ∇Mimic's G2: N3's cost and memory on the 5060 (1,024 windows of 32 and of 64 decisions).
  C5 ∇Mimic's N5 (the night on the device's adjoint, its G3) and DF11's speed; G5.

PHASE D - AFTER G2
  D1 DF13 and DF14 - section 11's ideas, each tried on the toy first (DF0b).
  D2 GOAL II: the navigator (Track N), its query a keypoint condition.
  D3 IF G6 FAILS where G2 passes: Tracks K and H woken - the flow's get-ups given as references.

4.1 THE THIRTEENTH NIGHT - TONIGHT, DEC 18 AT 22:00 (D15, DECIDED: Simon, "Tonight at 10pm we will launch 3 3h runs to
test what you think will be the most useful things to test ... I guess the answer is 1? But i also want to progress
along the plan quickly"). Launched outside the Claude app on his "go"; touched by nothing once started; read with
him. Every recipe dry-run first, on the trainers built with dev.1829 from the committed tree. THREE RUNS OF 3 HOURS,
ONE AFTER ANOTHER, EACH ON THE WHOLE CPU (every run here is CPU-bound, and side by side each would get a third of
the rounds) - about 22:00 to 07:00 with the judgements:

    run    trainer    what                                         the question
    N13-1  full       G0's SCALE HALF: N4a on the 14 takes with    does the exact gradient track a database a hundred
                      mirrors (the twelfth night's gpu_b/04, its   times the minute with the same 256 characters - and
                      hours 3, threads 14)                         reach the minute's success while it does?
    N13-2  portable   G1's ATTEMPT: DynaFlow+'s run 16 from        G1 itself: N4a's success on the minute's four clips
                      scratch, with what the day's rungs favour    within 432 rounds (the bar written in its recipe's
                      (A2: 23's objective, 25's exploration, the   head before it runs)
                      floor; not commanded by pose)
    N13-3  portable   THE NOISE BAR: C01's recipe at seed 2        how far one recipe's two seeds differ, bin by bin -
                      (the twelfth night's C10)                    so the twelfth night's ablation marks can be read,
                                                                   and the PODS step doubled adopted or not

  NOT IN IT, AND WHY: the rate's gradient under pushes (D16) - C02 turned after 9 hours, which a 3-hour run cannot
  reach; it waits for a long night. The rest of the missed ablations (C07, C08, C09, C11, C12, C13; DynaFlow+'s D4
  revises n on C07 and C12) run by day as the CPU allows, or on a later night. The foundation's ladder (A7).

## 5. The tracks

Each of v7's tracks is placed ON THE PATH, BEHIND A GATE (named), or PARKED. A parked step keeps its text in v7's
archive; nothing built is deleted.

TRACK DF - DYNAFLOW+ (new in v8; `dynaflow_plan.md`'s stages). ON THE PATH. DF0 to DF7 BUILT (Dec 17); DF8 under way
  (A2); DF9 (B1); DF10 and DF12 (B3); DF11 (C3, C5); DF13 and DF14 (D1).

TRACK ∇ - THE SIMULATOR's GRADIENT (`nablamimic_plan.md`). ON THE PATH. N0 to N2 DONE; N4a (the CPU's learner) DONE
  and the strongest teacher (2.1). N3: N3a done but for the two solves; N3b, N4's device learner, ∇Mimic's G2 and
  N5 are phase C. Joining here: A3 (the rate's gradient, D16) and the clip's median dragged low
  (nablamimic 740-742, "for after the night"). Parked: N6 (the v2 recipe, after N5); of N2, the closed-loop
  gradient (C4(2)) and the cold solve's share - measures no gate waits on; the hybrid `world_model_at_real_states`
  (never built). ∇Mimic's D5 switch stays until its G3 decides.

TRACK S - THE STUDENT. BEHIND G2. If G1 to G3 pass, DynaFlow+'s policy IS the student (DynaFlow+'s D1). Left: S1.4's
  two unbuilt checks; S2.5's verdict (a night's two files); S2.6 (the lane's share by its gaps); S3.1 to S3.3
  (home's goal and the returns - v7's batch 9); S4.1 to S4.4 (the way's noise); S5.1 to S5.3 (the twins - batch 10);
  S6 (the free student). WAKES if G2 fails because one network cannot hold both regimes: distilling into a student
  is then the alternative.

TRACK K - THE KINEMATIC FLOW. BEHIND G6 (D18), but for KL5.3. KL5.3, THE PAGE - `flow_player`'s Geno playing a live
  rollout of a labelled flow, the file picked from the phone - has its input now (G01's `flow_page.zflow`): a small
  step when Simon wants it. Left behind G6: KM1's tangent reader; KM2's loss by row kind; KM3's guidance interval
  (B613); KM4; KM5; KN1 to KN3; K2 (the 39 takes, with Track N); K3's leftovers (the length pair; a kit-check
  sequence); KL4's judge on G01's rollouts. RULE FROM 2.1: no flow trains past an hour in a night unless the change
  under test is the flow's capacity, its data or its form.

TRACK H - THE HAND-OFF. BEHIND G6. Nothing of H8 to H11, H5's loop, H3, H4 or H6 is built; v7's batch 8 (N8's
  question: live get-ups as references) was never asked of a night. WAKES if G6 fails.

TRACK W - THE HELPER. PARKED. W6 (a recipe line), W7 (the device's walk steered), W8 (L1 and L2 read at 200 returns a
  half), W9 (the walk way's rule). The planners stay in the foundation's recipe, the control. DynaFlow+'s sampler on
  the true physics is the planning citizen now.

TRACK A - THE TRACKER's OWN LEVERS. THE CONTROL, KEPT AS IT IS: the foundation runs as the control and as DynaFlow+'s
  D2 fallback. Parked: A3 (the model read by depth), A4 (the price of a fall, an arm at 0.5), A5 (the projection's
  bench, Q10), A6 (the end of an episode from the motion). NEW, PARKED: A7 THE FOUNDATION's LADDER - from G00's
  recipe to the foundation's one difference at a time (2.1's ten), 2 to 4 hours a rung on the device; WAKES if G0's
  scale half fails (D2's fallback is then the road) or a night's GPU lane is free.

TRACK N - THE NAVIGATOR. BEHIND G3. N1 to N4 not started; N1 is rewritten then, its query a keypoint condition.

TRACK E - THE EXPERIMENTS' MACHINERY. ON THE PATH where DynaFlow+ needs it.
  E4 ON THE CLOCK BY ROUNDS: the second seed is the thirteenth night's control; `minutes_a_round` and the 5070 wait.
  E5's remaining readings (B565 - it needs new records - and B621, B476, B446, B507, B512, B591, B592, B552, B559)
     as DynaFlow+'s readings ask for them.
  E6 THE MACHINE IN A RUN's FIRST LINES: the products' milliseconds, the tensor cores - and now the GPU's clocks and
     its cap reason, so a capped night says so in its own log.
  E7 THE JUDGE ALONE (`geno_trainer --judge=<run>`): a run's files judged by today's probes - wanted to judge C02's
     checkpoints (its best is near iteration 10,000) and the twelfth night's other policies again.
  E16 THE NIGHT's MACHINE CHECK - NOT BUILT (D17: "Lets not do weird things about this for now"): a launch script
     that reads the lid's action and the update pause; kept here in case Simon asks for it.
  CLOSED: E2 (the ninth night ran in another form).

TRACK C - THE CODE's HEALTH. ON THE PATH, small steps between pieces. B706 (the native lab analysed by a gate step
  without being made, as `geno-trainer-check` does the trainer); C4b (the research files' forty ids); C5's
  learner half (a question for Simon: one options struct, the learner's half); C6 (the dormant paths' removal -
  Simon's word); C7 (one table for a pose command's ranges - with A2.3); C8 (NEW) the three duplicates ∇Mimic named
  for "one definition at the merge" (nablamimic 824-825, 912-914, 946-947).

TRACK J - THE SKIP MODEL. PARKED since Dec 1, its kit kept; DynaFlow+'s D9 step up if G1 shows the two regimes short
  of room.

OTHER PLANS THIS SESSION KEEPS (each resumes when Simon names it):
  * THE FLOW PAGE (`zimrnum_flow_plan.md`, FINAL): S1, S2 and R1 to R3b done; S3 next - its go was given Dec 9 for
    "once the run frees the laptop", and it is free. Its two questions wait (section 6.3). G10 is Simon's to try.
  * THE TEST PLAN (`test_build_everything_plan.md`): T2b under way (136 tests over the 1 s budget, Dec 9); T3/D9
    (`-Drobot-union=false`) open; D10's budgets proposed; S5 to S7 not written.
  * THE DAY PLAN OF DEC 9 (`day_plan_dec9.md`): CLOSED. A, B, C, D, F, H and I done; E's learner half is C5's
    question; G's last piece is E5's B565. The tutorials' items left (KL5.3, C4b, B687, E6, A3, E7) are placed above.

## 6. Decisions

6.1 IN FORCE. v7's (the archive's section 6; V48, V50 and V62 conditional, as written there). ∇Mimic's D1 to D6 - its
D6 step 1 answered by DynaFlow+'s D8 on Dec 17, the critic built behind `SimulatorGradient.critic`, off; its hour
beside N4a's control and under pushes still to run. DynaFlow+'s D1 to D13 (`dynaflow_plan.md` section 8): one note
on D4 - n (the window's chunks) was to be revised on the twelfth night's windows of 16 and 64, which did not run;
they are among the day runs of 4.1. Closed as stale: v7's Q12 (the ninth night's day - it ran Dec 6).

6.2 OPEN - ASKED ONE AT A TIME, RECOMMENDATION FIRST.

  D14 THE CRITICAL PATH - DECIDED (Simon, Dec 18: "DynaFlow+ leads"): (a), G6 with it.
    (a) RECOMMENDED: DynaFlow+ leads. The path is DynaFlow+ to G1 by day, G0's scale half by night, then G2 and G6;
        N3 beside it. v7's Tracks S, K, H, W, N and J leave the path, each behind a named gate or parked (section
        5), their built parts kept; Tracks A, E and C serve as the control, the instruments and the health. G6 (the
        return) is added, so GOAL I's centre has a gate of its own.
    (b) Two lines at once: DynaFlow+ in one session, v7's batches 7 to 10 in another.
    (c) v7 leads, DynaFlow+ a research arm.
    For (a): the twelfth night and DF8 point the same way (2.4); DynaFlow+'s D1 already said Tracks K and H leave the
    path if G1 to G3 pass - (a) works on that assumption now and is revisited at G2. Against (b): both lines' runs
    are CPU-bound on the same 16 threads, and v7's batches 8 to 10 wait on a night asking N8's question, which
    nothing since has moved. Against (c): it ignores the twelfth night - the flow saturates in an hour and the
    foundation with everything on is an order slower.

  D15 THE THIRTEENTH NIGHT's CONTENT - DECIDED (Simon, Dec 18: "Tonight at 10pm we will launch 3 3h runs to test what
    you think will be the most useful things to test ... I guess the answer is 1? But i also want to progress along
    the plan quickly"): (a)'s ground in 4.1's form - three runs of 3 hours: G0's scale half, G1's attempt, the noise
    bar; the rate's run moved to a long night.
    (a) RECOMMENDED: THE GROUND FIRST - lane G: G0's scale half, 12 h; lane C: the rate's gradient under pushes, 12 h
        (D16's switch, built by day first); the seed-2 control and the missed ablations by day after.
    (b) The twelfth night's missed runs as they were: G04 for 18 h, C08 to C13 at 2 h each - no new code needed.
    (c) DynaFlow+ at night: G1's attempt and the rungs; G0 later.
    For (a): G0 gates DF9 and is half unanswered, and the rate run tests the one cause the night found. (b) costs
    no code but asks nothing new of the pushes. (c) wastes the night: DF8's rungs are hour-long, fit for the day.

  D16 N4a's RATE GRADIENT - DECIDED (Simon, Dec 18: "Switch, off by default"): (a), in the fleet's SuperMimic objective,
    so N4a and DynaFlow+'s `.kernels` objective (run 23's) both get it; its long run on a later night.
    (a) RECOMMENDED: the action rate's gradient on the choices, and the joint-limit penalty's through the adjoint,
        each behind a switch OFF by default - so N4a's control, and with it G1's bar, does not move; on in the
        thirteenth night's pushes run.
    (b) On by default: every N4a run changes, DF8's control among them, mid-ladder.
    (c) Not in N4a: DynaFlow+'s rate term is the fix where the future is, and N4a's late jitter stays a known limit.
    (d) Outside the objective: a learning-rate decay, or the best checkpoint kept by the probe - the symptom
        treated, the cause left.
    For (a): the cause is in N4a's objective, the fix is small (the rate's gradient needs no adjoint - it is on the
    choices directly), and the switch keeps every comparison already made valid.

  D17 THE MACHINE FOR NIGHTS - DECIDED (Simon, Dec 18: "I will make sure nobody closes the lid this time. Lets not do
    weird things about this for now"): no setting changed and no launch-script check (E16 not built); Simon keeps the
    lid open. Known and left: Windows Update is not paused (an update's restart ended the twelfth night), and the
    GPU's 24 W cap's cause is unread - both said before each night, nothing done about them unless Simon asks.
    (a) RECOMMENDED: Simon sets three things by hand - the lid's action on AC to "do nothing", Windows Update paused
        past each night's end, the GPU's power mode at its best (read with him: the cap's cause) - and the launch
        script checks the lid and the pause and refuses to start a night either would end (E16).
    (b) The same three set by me with `powercfg` and the update settings, on Simon's explicit yes for each.
    (c) The script only warns.
    These are the machine's own settings: neither (a) nor (b) changes one without Simon. A night that resumes
    after a reboot (a task at logon) is a small question beside it (6.3).

  D18 TRACK K's HOURS - DECIDED (Simon, Dec 18: "Off the path, page kept"): (a).
    (a) RECOMMENDED: no flow trains past an hour in a night unless the change under test is the flow's capacity,
        data or form; Track K behind G6 but for KL5.3 (the page), kept as a small step.
    (b) Track K goes on as v7 ordered it (KM4, KN1 to KN3, K2, KL4's judge).
    (c) Track K closed.
    For (a): 2.1's saturation says hours buy nothing; DynaFlow+ generates motion itself; and the flow's get-ups are
    G6's fallback - so K is kept, but off the path. Against (c): the fallback.

  D19 ONE PLAN, ONE JOURNAL - DECIDED (Simon, Dec 18: "One journal in v8"): (a). From Dec 18 every session, the cloud's
    included, journals here; the two annexes' journals end with a pointer to this one.
    (a) RECOMMENDED: this file is the one plan and its journal the one journal; `dynaflow_plan.md` and
        `nablamimic_plan.md` keep their designs and decisions, and their journals end with a pointer here.
    (b) Each plan keeps its journal; this file holds the order only.
    For (a): three journals of one piece of work drift apart - the twelfth night's reading would otherwise be
    written three times. Against: the cloud session journals in `dynaflow_plan.md` today; claude.md would tell it.

  D20 THE OBJECTIVE BY REGIME - DECIDED (Simon, Dec 18: "Kernels when tracking"): (a), a switch off by default, built
    today so tonight's G1 attempt can use it (raised Dec 18 by DF8's 23, 27 and 28 - the journal, 11:52; it revisits
    DynaFlow+'s D5 for the tracking regime alone).
    (a) RECOMMENDED: a character's window in the tracking regime (its flow time in [0.95, 1), the tracking share's)
        earns N4a's kernels - SuperMimic's tracking total, D16's penalties where asked; a window below earns the chunk
        terms, 2.4's squared error. G1's regime then trains as 23 did (0.874 at round 192, N4a's control 0.898), and
        generation keeps the squared error 2.4 requires where the posterior is wide. A switch per character in the
        chunk terms' measure; a tracked decision earns about 4.5 of 5 either way (beta's setting), so the two regimes'
        values stand on one scale.
    (b) SuperMimic's total as an aux term of every window (DynaFlow+'s 4.4c) at a small weight: one objective, but the
        exponential's pull toward one mode reaches small t, by its weight.
    (c) The squared term tuned, a run each beside 23 - beta, the space's weights per feature block: inside D5 as
        decided; a gap of 0.2 at round 192 to close.
    (d) As is: G1 attempted tonight on the chunk terms - a reading of how far it gets, G1 likely missed by round 432.
    For (a): 2.4's argument holds at small t and has no force near t = 1, where X_t is X_1 but for 5% of noise; the
    tracking regime is the one G1 judges; and the change is one switch, off by default. Against: two objectives in one
    policy, meeting at t = 0.95.

6.3 SMALL QUESTIONS - asked when their work comes up, each with its recommendation then:
  * C5's learner half - one options struct for the learner too (v7 1783-1787).
  * C6 - the dormant paths' removal (v7 1788-1790).
  * robotgpu's Vulkan passes (v7's journal, 2358-2368).
  * A night that resumes after a reboot: a task at logon that restarts the queue (v7 2721-2722).
  * The mean flow with the gain column as the flows' default - recommended on Dec 9; moot while K is off the path.
  * The `zimr_flow` worktree and its rollouts.bin (the day plan, 233-235).
  * The flow page's S3: its rows' times (S2's uniform t, or `meanFlowRow`'s logit-normal - proposed: logit-normal
    for jump rows, uniform for flow rows), and whether the page's network gets a v output of its own.
  * The test plan: T3/D9 (`-Drobot-union=false`), D10's budgets, the first full run's summary.
  * v7's Q7 (the 39 takes' folder), Q8 (a weekend's long run), Q10 (the projection bench).
  * A Windows Defender exclusion for the compiler's folder, if the "unable to load ... Unexpected" errors of Dec
    18 come back: the new compiler's library files, read by many processes at once, failed to open three times in
    three builds (a security setting - Simon's alone).

## 7. The rules of the work

v7's rules stand (the archive's section 7). Added or restated:
  * RUNS ARE COMPARED AT EQUAL ROUNDS, on many starts (DF8's 60), never on minutes and never on the four whole clips
    alone; a difference is not called before the control's second seed has given the noise bar.
  * A bar is written in a recipe's head before its run (B264). A rule read within 0.05 of its line is read again at
    the next judgement before anything is built on it (12.6).
  * NIGHTS: prepared and dry-run by day; launched only on Simon's "go", outside the Claude app; never touched once
    started; read with him. THE NIGHT's CHECKLIST (D17): the lid stays open (Simon sees to it); the GPU's logger
    beside the night; the trainers built from the committed tree with the repository's compiler; every recipe
    dry-run; and said to Simon before the launch, nothing changed: Windows Update is not paused, the GPU's power cap
    is unexplained. Nights start from scratch.
  * EVERY PIECE: its code, one check that can come out red, one mutation (Simon, Dec 17: architecture before tests).
  * SHARED FILES BY ADDITION; the device's digits unmoved with a new switch off (DynaFlow+'s 5.13).
  * THE TOOLCHAIN: the repository's `minimum_zig_version`, named in the user PATH on Windows; the repository's
    line endings (`.gitattributes`); after a compiler change the cache starts cold.

## 8. Where the ids went

  v7's batches 1 to 6           DONE (Dec 5 to Dec 6); batch 4's C4b is Track C's.
  v7's batch 7, part 2          E7 and E6 to Track E; A3 parked (Track A); B565 with E5.
  v7's N8 FIXES                 DONE but LT3 (the lab on N8's folders) - parked with Track H.
  v7's batch 8 (N8's question)  behind G6, with Track H.
  v7's batches 9 and 10         behind G2, with Track S.
  v7's ninth night's package    CLOSED: another ninth night ran Dec 6; v7's V64 retired its 02.
  v7's N10 to N12               CLOSED: the real tenth to twelfth nights were other runs; their questions live on
                                in Tracks H, S and the gates.
  v7's B706 to B709             B706 (the native lab in the gate: a check step that analyses the Windows lab without
                                making it) to Track C; B707 (every log read by its header) to Track E; B708 (the
                                fallen probe too small to see a lever: 9 starts) to G6's probe (B2); B709 (the
                                chain's drift as a view) parked with Track K.
  v7's B710 to B719             ABSORBED by DynaFlow+: B711 (chunks of targets), B712 (a masked goal), B716 (the
                                gradient as the teacher at the student's own states) are its design; the ladder of
                                Dec 9 (B710 with B713 first) is DF8's; the others are in its section 11 or 10.
  ∇Mimic's N0 to N2, N4a        DONE.  N3, N4's device learner, N5: phase C.  N6: parked.
  ∇Mimic's D6 step 1            ANSWERED by DynaFlow+'s D8 (Dec 17).
  The day plan of Dec 9         CLOSED (section 5).
  DynaFlow+'s 12.6 turns        phase A (A2) and phase C (C1, C2).

## 9. The annexes, and the references

  `dynaflow_plan.md`              DynaFlow+'s design (sections 2 to 11), its decisions D1 to D13, its journal to Dec
                                  18 - and DF8's every number.
  `nablamimic_plan.md`            ∇Mimic's design and decisions D1 to D6; `nablamimic_study.md`, the study.
  `flowmatching_kinematic_character_plan.md`   Track K's design.
  `archive/robotgpu_plan_v7.md`   v7 whole; v1 to v6 beside it.
  `examples/geno_lab/recipes/twelfth_night/README.md`   the twelfth night's runs and their reading.
  `examples/geno_lab/recipes/dynaflow_df8/README.md`    DF8's recipes and their table.
  Papers: DynaFlow+ (arXiv 2612.22298); DynaFlow (arXiv 2509.19804); ∇Mimic (arXiv 2610.41654); SuperMimic;
  BlinkMimic's logs (the bar's rows in every report).

## 10. Journal

- Dec 18: v8 WRITTEN, A DRAFT (Simon, back from vacation: "learn as much as possible from the runs that happened ...
  make a new version of the plan ... includes the new dynaflow+ plan and all the remaining items from your current
  plan"). The twelfth night read from its folders (section 2.1; the README's table): the machine ended it at 34
  hours (the lid, an update's restart, the GPU's power cap); D5 a split; G0's pushes half passed with a warning whose
  cause is in N4a's objective (the rate never differentiated); its scale half never ran; the mean flow saturates
  within an hour; the foundation with everything on is an order slower than its easy recipe. DF8's ladder read from
  `dynaflow_plan.md` (2.2). v7 archived whole; every remaining item of v7, ∇Mimic and the day plan placed (sections
  5 and 8). The compiler: dev.1829 on Windows - synced, PATH switched, line endings stated, the gate under way (A0).
  Six decisions open (D14 to D19); D14 asked first.
- Dec 18: A0 - THE GATE GREEN ON dev.1829 (320 s, from a cold cache). Three runs to get there: the first failed on
  CRLF (882 lint findings - zig fmt and 121-column lines on the 112 files the pull rewrote) and on stale old-compiler
  cache entries the SPIR-V corpus check walks; the second on the tutorials' folds the cloud's N3a pieces left stale
  (regenerated by `lint-fix`); two transient "unable to load <std file>: Unexpected" errors in between (6.3). The
  WGSL corpus re-pinned (`corpus-refresh`: 80 shaders, no new interface, no new WGSL). The jobs test "jobs in lent
  globals run on a thread, one at a time" failed once under load and passed since - its control waits 20,000 yields
  for a second thread, a timing a loaded machine can miss.
- Dec 18: D14 DECIDED (Simon: "DynaFlow+ leads"): DynaFlow+ is the critical path, G6 the return's gate; v7's Tracks
  S, K, H, W, N and J leave the path as section 5 places them. D15 asked next.
- Dec 18: D15 TO D19 DECIDED, one at a time. D15 (Simon: "Tonight at 10pm we will launch 3 3h runs to test what you
  think will be the most useful things to test ... I guess the answer is 1? But i also want to progress along the
  plan quickly"): 4.1 rewritten - three runs of 3 hours one after another on the whole CPU: G0's scale half, G1's
  attempt, the noise bar; the rate's run moved to a long night, since C02 turned only after 9 hours. D16 ("Switch,
  off by default"): the rate's and the joint limit's gradients in the fleet's SuperMimic objective, which N4a and
  DynaFlow+'s `.kernels` share. D17 ("I will make sure nobody closes the lid this time. Lets not do weird things about
  this for now"): nothing changed, E16 not built; the update pause and the GPU cap said before each night. D18 ("Off
  the path, page kept"). D19 ("One journal in v8"): `dynaflow_plan.md`'s and `nablamimic_plan.md`'s journals end
  with a pointer here; claude.md says so. ALL SIX LISTED BACK for Simon's agreement; the plan is final only then, and
  nothing is built before his go.
- Dec 18: A0 - THE TRAINERS BUILT WITH dev.1829: `geno_trainer_1829.exe` (full, 143 s) and
  `geno_trainer_1829_portable.exe` (161 s) in `zig-out/windows/ninth`. Their dry runs come with tonight's recipes.
- Dec 18: v8 FINAL (Simon: "Agree, final, go", and "Commit and push"). Phase A begins: the dry runs and vk-host-test
  with the new trainers; DF8's 23 and 25 on the laptop; D16's switch built beside them; 24's pose path read; tonight's
  three recipes written and dry-run by 20:00.
- Dec 18, 11:45: DF8 ON THE LAPTOP (A2.1, A2.2) - 23 AND 25 READ, BOTH PAST THEIR RULES. Each run again from its
  recipe (`zig-out/windows/ninth/df8_laptop`), 7 threads each, side by side: about 3 s a round against the
  container's 34, and round 48 within the noise of the container's (23: 0.499, 29 falls against 0.484, 33; 25: 0.410,
  37 against 0.403, 39) - the laptop's runs stand in for the container's. The starts' return, then the falls of 60:
                                          round 48     96           144          192
    23  H = 1, every t tracking, N4a's    0.499  29    0.613  20    0.841   6    0.874   5   (whole 0.944 at 192)
        kernels
    25  H = 3, every t tracking, a        0.410  37    0.497  27    0.597  21
        chunk's first choice alone
        explored
  23's RULE (the mean of 144 and 192 against HALFWAY 0.735): 0.858 - PAST, far: scored by N4a's kernels the H = 1
  tracker passes N4a's control at round 144 (0.751) and nears it at 192 (0.898). DynaFlow+'s chunk terms are what it
  lacked; by the rule, each term a run beside 23. 25's RULE (the mean of 96 and 144 against 0.532): 0.547 - PAST: G1's
  attempt explores a chunk's first choice alone, at N4a's sigma. Said beside it: 21 (sigma halved at every decision)
  read higher, 0.582 - the two not yet tried together.
  THE AUX TERMS FIRST (they are the cheapest to read apart, and N4a's kernels carry none of them): 27 - 20 with the
  choice's rate off; 28 - 20 with every aux term off; each to round 192, read on the mean of 144 and 192 against
  HALFWAY 0.751 (20's 0.645, 23's 0.858), the rule in each recipe's head. A link to D16: under `.kernels` no rate term
  acts at all, and N4a's late jitter is the rate never differentiated - if the rate is what slows the first hundreds
  of rounds, it is also what the long runs need, and G1's attempt weighs the two.
- Dec 18, 11:52: 27 AND 28 READ - BOTH SHORT: THE AUX TERMS ARE NOT THE COST; THE SQUARED TERM IS.
                                          round 48     96           144          192
    27  20, the choice's rate off         0.390  44    0.532  24    0.599  20    0.680  12
    28  20, every aux term off            0.332  46    0.572  22    0.612  22    0.686  12
  Their rules (the mean of 144 and 192 against HALFWAY 0.751): 27 at 0.640, 28 at 0.649 - both short, both level with
  20 (0.645) and far below 23 (0.858). So what separates DynaFlow+'s H = 1 tracker from N4a's is the squared term in
  X's normalised space itself - beta, the space's weights, or its form - and the get-up shows it most: 0.36 to 0.41 at
  round 192 here, 0.87 under the kernels. dynaflow_plan.md 2.4 says why the squared term cannot simply go: only a
  squared error makes the policy's X1-hat the posterior mean the sampler's velocity needs at small t; an exponential
  (SuperMimic's) seeks one mode there. At t near 1 the posterior is concentrated on X_1 and that argument has no
  force - the question this raises (the objective by regime) goes to Simon as D20 (section 6.2).
- Dec 18, 11:55: D16 BUILT (A3), checked and mutated - its broad tests running. THE FLEET (robot_track.zig, by
  addition): `StepRecording.counts_joint_limit`, read by `trackingGradientOfState` (its new parameter): the reward's
  joint-limit penalty in the total at `joint_limit_weight`, its slope into the same bodies' cotangents
  (`rbt.superMimicBodiesLimitBackward`) before the walk through the tree; `trackingGradientCounting`, public, with
  `trackingGradient` its call without. THE WINDOW (robot_track_gradient.zig): `Options.action_rate_weight` and
  `counts_joint_limit`; `keepEnds` adds the rate's value to each row (`rbt.superMimicActionRate` of the given actions,
  as the reward measures it); `addActionRateGradients` after the walk back - the rate is of the GIVEN actions, a given
  action the choice blended into the one before, so its slope reaches the choices through the blend
  (`actionRateStepBackward`: s of the given action's cotangent to the choice, 1 - s on back, less the rate's own pull),
  within each episode the window holds. THE SWITCH: `simulator_gradient.differentiates_penalties` (off), read by the
  resident (N4a) and by DynaFlow+'s learner under `.kernels` only (its chunk terms have a rate of their own).
  CHECKS: robot_track_gradient's "the reward's action rate through the blend" - one decision by hand, then five
  decisions with an episode's restart inside, against central differences of the rate taken again through the blend
  in f64 (1/1); RED under two mutations on its own line (the blend's carry dropped: -0.0079 against -0.0017; the share
  dropped). robot_geno's "the reward's joint-limit penalty in the tracking" - every boxed ball turned 1.6 rad: the
  counted tracking less the plain one is the reward's own penalty read from the joints' coordinates, the velocities'
  slopes the same to the bit, the positions' against central differences along random tangents (1/1); RED with the
  slope's call removed (0 against -9.55). The unfiltered suites after it: 69 of 69 steps, 401 of 425 tests (24
  skipped).
- Dec 18, 12:05: D20 DECIDED AND BUILT (Simon: "Kernels when tracking"). `robot_dynaflow_learner.Objective.by_regime`:
  as each chunk begins (`beginChunk`), a character whose chunk's flow time is the tracking regime's
  (`dynaflow.tracking_regime_from`, 0.95) is marked `ChunkTerms.scored_by_kernels`, and the chunk terms' measure gives
  it SuperMimic's tracking total and slope in beta - l's place (`track.Fleet.trackingAtDecisionEnd`, new, public: the
  fleet's reference already where the step left it) - the choice's rate counted in every row as before, so
  `addRateGradients` stays every row's; the terms' read skips the kernels' chunks; the trainer's round line says so;
  D16's joint limit reaches the kernels' rows where `differentiates_penalties` asks. CHECK: robot_dynaflow_tests'
  "the objective by regime" - three learners, one round each on fixtures of their own (kernels, chunk terms, by
  regime; twelve flow times, half drawn tracking; the rate off): every row by regime is the kernels' row where its
  chunk is the tracking regime's and the terms' row below, TO THE BIT (15 rows and 21); RED with the flag never set.
  The unfiltered suites: 69 of 69 steps, 402 of 426 tests. Then 29 and 30, side by side - G1's attempt as tonight's
  run 2 has it, on the chunk terms and by regime - to round 192; the rule in their heads: 30 ahead on the mean of
  rounds 144 and 192, and tonight's run 2 is scored by regime.
- Dec 18, 12:35: 29 AND 30 READ - BY REGIME AHEAD BY A HAIR; TONIGHT's RUN 2 SCORED BY REGIME, BY THE RULE.
                                          round 48     96           144          192
    29  G1's attempt, chunk terms         0.364  49    0.480  31    0.522  25    0.570  24   (whole 0.516)
    30  G1's attempt, by regime           0.403  39    0.484  32    0.517  26    0.598  24   (whole 0.647)
  The mean of 144 and 192: 30 at 0.558, 29 at 0.546 - ahead by 0.011, which the noise covers: the rule's verdict, not
  the data's. What it does say: at H = 3 with half the windows tracking, the kernels in the tracking regime do not
  carry G1's attempt the way they carried the H = 1 tracker (23: 0.841 and 0.874) - the chunk's cost (the exploration
  carried open loop, 21) and the half of the windows that generate weigh as much. Both stand far from N4a's control
  (its mean 0.825): G1 by round 432 is unlikely on this form; tonight's 3 hours say how far the curve goes.
- Dec 18, 13:10: A0 - vk-host-test ON THE 5060 with dev.1829: 30 of 30 steps, 100 of 102 tests (2 skipped). THE GATE
  on today's code: green but for one step, c2js-diff, red on every run at zbuild's 16 jobs and green at 2 - one of its
  104 parallel compiles each time fails "unable to load <a std file>: Unexpected", a different file each run (Pcg,
  log, sinh, valgrind; WriteFile, sparc, pbkdf2 earlier). The new compiler on this machine, under many processes
  loading its library at once - an unmapped Windows error, perhaps the antivirus holding the files (6.3). Nothing
  of today's code is in that step. Committed and pushed on Simon's "Gate, commit, push", this said with it.
