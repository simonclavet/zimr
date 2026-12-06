# robotgpu - the SuperMimic foundation and the components on it - the plan, v5 (Nov 25, 2026)

STATUS: IN FORCE (Nov 25). v4 (Nov 22 - Nov 25) is archived whole in `src/notes/archive/robotgpu_plan_v4.md`: its
sections, its nights' readings, its brainstorm (B1-B113) and its journal, cited as "v4's 5.13" or "v4's B55". v1-v3
are archived beside it.

WHAT CHANGED. v4 grew by the day: each night's reading, each turn's items and the brainstorm, in the order they came.
v5 keeps what is in force and ORGANISES THE WORK BY COMPONENT (Simon, Nov 25: "I would like to get individual
component proven to work"). Each capability the goal needs is a component with one claim, proven alone - everything
else fixed or absent, its pass numbers set before its run - and only then combined with the others (section 1).

THE NAMES. v5's own are the tracks and their components:
  A   the foundation: SuperMimic on XMimic's world model                                     section 3
  P   planning through a world model - the EfficientTDMPC reproduction                       section 4
  F   the flow policy - from plans, and from SuperMimic's imagined trajectories              section 5
  J   the skip model - proven, then put to new uses                                          section 6
  E   exploration, starts and recovery                                                       section 7
A component is its track's letter and a number: P0, F1, J7 (the flow-matching character plan's stages, F0 on, are
that plan's own). v4's names stay in force for what they name - S0-S9 (the foundation's items), C1-C9 (the choices),
K1-K7 (the third night's), T1-T11, N1-N7, Y1-Y3, X1-X10, B1-B113 - and section 14 maps each open one to its
component. The brainstorm goes on from B114 (section 16).

THE RUN BOOK (Nov 27, turn 42): the next milestone - the fifth run, thirty hours - has a section of its own before
section 0: its five runs, the ten turns that make it ready with what each must pass, the cut order if a turn runs
over, its budget. Section 8 keeps the run's reasons and theory; section 3 holds InstantTrack v1.4 read against the
foundation, the reading behind V20 to V22.

## R. The run book: the fifth run, thirty hours, ready in ten turns

THE QUESTION (Simon, Nov 27: "prove that flows and plans, combined in a clever way, will help discovering ways to
getup and walk back to the reference. Plans will be good at discovering various ways to start walking back, and the
flow should be able to learn from these plans without collapsing to the average"). Five runs of six hours, each one
change on a run before it. Section 8 keeps the links (L1 to L4), their theory and the reasons the fourth night's plans
and students gave nothing; this section is what must be true, turn by turn, for the night to leave.

AS PACKED (Nov 27, turn 43: Simon, "Ok we need to start the long 30 hour run now. Build the package"): the run left
after turn 43, the run book's turns 44 to 52 cut. Its five, each six hours, are what runs on what was built:
  01 THE CONTROL          V13 - pushed from the first round, returns live, the reference at its speeds and blended
                          every 3 s across clips - with the root target (V20) and the student flow copying the policy
                          at the real starts and acting on a sixteenth of the characters (B236, B237)
  02 THE PLANS            01 with the physics' planners for the 8 characters in most trouble, a tenth of the policy's
                          updates their recorded actions, none of their lookaheads in the world model's batches  L1, L3b
  03 THE LANE AT A QUARTER  01 with the student acting for a quarter of the characters (the cut order's 3)
  04 THE LONG RETURN      01 with every loss lived on for 6 s, not 2 (B214)
  05 THE ROOT TARGET OFF  01 blind to where its reference is (V20's ablation)
  WHY NOT THE RUN BOOK's FIVE: the flow acting for every character is refused under V9's objective - its teachers
  score by SuperTrack's distance (B271) - so no run's flow learns from the plans; the student learns from the policy
  alone (B218 unbuilt); the planners plan for characters still holding their reference, never for a return (B219,
  B221 unbuilt). L2 to L4 wait for after the run; it reads L1, the root target's part in walking back, the flow's
  lane, and the return's horizon. The judges stay on the training's clock (V21 unbuilt): judged at 1,000, then every
  3,000, and at the end, with pushes of 1 to 4 m/s, to keep their minutes from the rounds - a judgement with its
  student, both probes four ways, about a quarter of an hour (the fourth night's took 215 s with one way).

THE FIVE RUNS (`recipes/fifth_run/`), in the queue's order:
  01 THE CONTROL          V13 with the root target (V20), the return lane (B226), the drifts' starts under the bounded
                          distance (B204), the flow copying the policy at the real starts (B237) and acting on a
                          sixteenth of the characters (B236)
  02 THE PLANS            01 with the physics' planners for the returns' first 1.5 s - Geno's limits as a potential
                          (B219), a return's first replan drawn wide (B220), the best candidate lived followed (B221),
                          no candidate in the world model's batches - and the flow taught their favoured candidates
                          beside its copy (B218, B233)                                         L1, L2, L3a
  03 THE GAUSSIAN TAUGHT  02 with the policy taught the same favoured candidates, labels at a tenth of its updates  L3b
  04 THE LOOP             02 with half of every return's replan's candidates the flow's, its noise held over the
                          lookahead (B222)                                                     L4
  05 THE MERGE            04 with the policy taught the flow's held mode at the returns' states (B232)
  Each judged at 500, 1,000, 2,000, 3,000 and 4,000 iterations and at its end, off the training clock (V21): the
  pushes four ways (V15, B210), the fallen and the drifted starts (B228, V18), every flow twice (B217); the modes'
  split and coverage in every round's log (B227). Compared push by push where the starts are shared (B252).

WHERE THE SHARED PARTS STAND:
  BUILT      V13's pushes and live returns; R1 and R2, the reference at runtime; the flow's lane (B236) and the copy
             at the real starts (B237); the probe's four directions and two rules (V15, B210); the root target,
             on by default since turn 43 (V20: the goal's slots on the CPU and the device, the imagined root through
             the rollout, the root's cost); the physics' planners, their candidates' ring and labels (P0); the
             returns' probe (turn 43: `track.probeReturns`, `returns.csv`) and the fleet's fallen and drifted starts
             (`Fleet.startFallen`, `Fleet.startDrifted`), which the return lane starts from
  TO BUILD   the return lane's starts; the judge off the clock; the planners for returns; the flow from the
             favoured, judged twice; the modes; the labels from a source; the loop

THE TEN TURNS, 43 TO 52 - each its build, its check, and what it must pass before the next begins:
  43 THE WAY BACK SEEN, AND THE RETURNS' PROBE (V20, B228, V14's (d), V22).
     BUILD: the root target on in every fifth-run recipe. The judge's starts apart from their reference
     (`ReturnProbe`), three kinds: FALLEN - the get-up clip's lying frames, the character as the clip lies, his
     reference a frame of the dance, the walk or the run placed on him (its root over his, its heading his); DRIFTED -
     the reference's own pose, the reference placed 1, 2 and 3 m away ahead, left, behind and right of the heading;
     BLENDED - a second of tracking, then the reference blended over 0.3 s into another clip at a random frame. Each
     start followed 6 s (a blend 3 s) and measured at every decision: STAYED UP (the fall never), GOT UP (the head back
     to 0.8 of the reference's height, held 0.5 s), POSE BACK (the bodies seen from the root within 10 cm, held 0.5
     s), PLACE BACK (the root within 0.5 m, held 0.5 s, beyond the drift of the same start's unperturbed twin over the
     same seconds: V22), their times; the root's path over the straight line; THE EXCESS JERK, the bodies' jerk over
     the reference's own at the same frames. A line a start in `returns.csv`.
     CHECK: by hand - a start on its reference is back at its first held half second; a body held still 2 m away
     never is; the servo's fallen starts never get up; the reference's own motion scores an excess jerk of 1. On the
     robot and clip: every start counted once, each kind's lines read back.
     PASSES WHEN: the lines read back, and a policy with the root target trains a round and is judged.
     DONE (turn 43), with three changes the servo's run showed. THE TWIN's DRIFT is along the floor and held at its
     last decision up once the twin falls: a twin lying on the floor lent its start's every variant the height of a
     fallen body, and the servo's drifted starts came back to a place they never walked to. BACK is a fourth measure,
     the three at once and held: a root under its standing reference's is in its place by the root's distance alone.
     The trainer's starts are 3 s apart, fifteen characters each: about 165 a judgement on the four clips. What is
     left of PASSES WHEN - a policy with the root target trained a round and judged - goes to 51's dry runs, which run
     every recipe's judgement.
  44 THE RETURN LANE (B226). BUILD: a fifth of the device's episodes begin inside a return - fallen or drifted as the
     probe's starts, drawn by the episode's own counter - their kind in the episode's flags; every return live to its
     deadline of 6 s; the CPU fleet the same, as the device's twin.
     CHECK: the device against its twin, world by world, on a fleet of every kind (G2's bars); the books' share of the
     policy's starts inside returns, by kind.
     PASSES WHEN: the twin equals the device within the bars, and the log counts each kind's starts and returns.
     DRIFTED HALF DONE (turn 44): `rbt.DriftStarts` and `rbt.drawStartDrift`, shared by the fleet's `restart` and the
     device's `start_drifted` (after the start in trouble), each drawn at the episode's number once the pushes have
     begun; a run's `drift_starts`; the twin's restarts equal the fleet's to the bit with every restart drifted. A
     drifted episode begins lost, so its failure lands in its start bin: drawn whatever the bin, it raises every bin's
     failure rate alike - BlinkMimic's starts before failures see no false preference.
     FALLEN HALF DONE (turn 44): `rbt.FallenStarts`, `rbt.LyingFrames` (one contiguous run of a clip, found by the
     fleet: `findLyingFrames`), `rbt.drawStartFallen` and `rbt.drawLyingFrame`; the fleet's `restart` begins the
     episode on the lying frame, then `placeReferenceOnCharacter` makes the drawn moment its reference; the device's
     `begin_reset` begins on the lying frame and its `start_fallen` (after the settled pose's kinematics) does the
     placing; neither pushed nor drifted. The twin's fallen restarts equal the fleet's to the bit.
     COUNTS DONE (turn 44): the kind a draw of its own (`rbt.StartKind`, `rbt.drawStartKind`), shared by the fleet's
     restart, the device's kernels and the host, which makes it again for each world whose episode ended - no flag
     bits. The round log's `drifted_starts`, `fallen_starts`, `drifted_returns`, `fallen_returns`. LEFT: a fallen
     episode's curriculum bin (B275).
  45 THE JUDGE OFF THE CLOCK (V21). BUILD: every judgement on a thread of its own, on copies of what it judges - the
     policy file, the student's and the flow's weights with their host-side samplers - while the rounds go on; its
     lines written when it ends; one judgement at a time, the next due waiting for it.
     CHECK: a judgement made on its thread equals the same judgement made inline, to the bit; the rounds' count goes
     on while it runs.
     PASSES WHEN: a dry run's judgement ends off the clock with every file written.
     COPY DONE (turn 45): `Resident.Judging`, everything the judge's actors read (the judged and live weights, the
     flow's and the synergies, the normaliser, the options, the scratch, the student's gaps) - lent
     (`lendJudging`) or copied into an arena (`copyJudging`); one `act` for both. The learner's `judgeActor`,
     `studentJudgeActor` and its gaps' methods are gone. The trainer judges from a copy. A copy judged on a thread
     while the learner's weights change equals the lent judgement to the bit.
     THREAD DONE (turn 45): `JudgementSnapshot` (the copies, taken on the training's thread), `JudgedLists` (the five
     files' text and the student's gaps, lent by the progress for as long as the judgement runs - no locks),
     `JudgementJob` on a `std.Thread` (`runSuperTrackJudgement`), `start`/`finish`/`abandonSuperTrackJudgement`,
     `judgeSuperTrackNow` at the run's end. One at a time: one due while another runs is wanted, and begins when it
     ends at the round it begins at. Only the snapshot, and a wait at the end, pause the active clock.
  46 THE PLANNERS FOR RETURNS, I (B226, B219). BUILD: the planners go to the characters in a return's first 1.5 s,
     the farthest from their reference first; a lane character is planned from and labelled, never following its
     plan (F2's DAgger); the candidates scored by the reward and by Geno's limits as a potential, gamma^H Phi(s_H) -
     Phi(s_0).
     CHECK: the allocation by hand on a fleet of known returns; the potential's term against its formula; from a
     drifted start, a candidate that walks back scores above one that stands.
     PASSES WHEN: both hold on the device and its twin.
     ALLOCATION DONE (turn 46): `rbt.ReturnPotential` (`of`, its test); `PlanningOptions.return_planning_seconds`
     (1.5) and `return_potential`, checked by the lab; robotgpu_host's `PlannerReading` and
     `choosePlannerCharacters` (the early returns by potential, then the trouble's ranking, `chooseMostInTrouble`
     passing over the first choices) and `Sim.choosePlanners` (reads the aftermath, the decisions since loss and the
     tracking errors: `readTrackingErrors`), replacing `choosePlannersByTrouble`. The hand test of the worked table;
     the device scene's own check ranks as the replan does, and the replan's planners are its ranking's. LEFT: the
     potential in the candidates' score; a lane character planned for and labelled, never following; and THE BOOKS -
     every label after a loss is dropped (`LabelBooks`), so a return's plan teaches the policy nothing until they keep
     a return's labels (B287).
     SHAPING DONE (turn 46): `score_candidates` adds gamma Phi(s') - Phi(s) at each decision's discount (the
     potential kept per candidate: `candidate_potentials`, begun from the copied character's error by
     `begin_candidate_scores`); `StepOptions` gained two rows of the potential's settings, set with the plan's discount
     and loss cost (`Sim.setPlanScore`, the trainer from `planning.return_potential`). The host's score check computes
     the shaped score decision by decision and its telescoped form, on the twin and on lavapipe. LEFT: a lane
     character planned for and labelled, never following; the books (B287); the scene "a candidate that walks back
     scores above one that stands" - shown by the telescoped form, not yet by a scene.
  47 THE PLANNERS FOR RETURNS, II (B220, B221). BUILD: a return's first replan drawn wide; the plan followed is its
     best candidate lived - its actions, never the weights' mean; no candidate in the world model's batches.
     CHECK: a followed plan's decisions in the physics equal its candidate's lookahead, to the bit (the physics is
     deterministic); the round's time with 16 planners against the budget (4 s).
     PASSES WHEN: both hold; past the budget, the replan interval doubled in the recipe.
  48 THE FLOW FROM THE FAVOURED (B218, B233, B217). BUILD: the student's batch half from the favoured candidates'
     records (the best quarter of each replan), half its copy of the policy at the real starts; every flow judged
     twice - its noise held, and in one Euler step, the mean of its modes.
     CHECK: on a fixed teacher with two ways back at one condition, the student's samples keep both and its one Euler
     step lands between them (B217's theory, section 8); the batch's two halves counted.
     PASSES WHEN: both hold.
  49 THE MODES AND THE LABELS (B227; 03's and 05's parts). BUILD: at every replan the favoured first knots' split
     (their principal direction, both sides a quarter or more, apart by twice their spread) and the flow's sixteen
     samples split at the same condition - the split share and the coverage in the log; the policy taught a source's
     actions at the returns' states at a tenth of its updates - the favoured candidates (03), or the flow's held mode
     (05).
     CHECK: the split test on drawn sets of one mode and of two, by hand; a label's row the source's action.
     PASSES WHEN: both hold, and 02's dry run logs a split share.
  50 THE LOOP (B222; 04's part). BUILD: half of every return's replan's candidates the flow acting in their worlds,
     each world's noise held over the lookahead; the other half drawn about the policy, as in 02.
     CHECK: a flow candidate's lookahead equals the flow acting in a fleet of its own from that state, to the bit.
     PASSES WHEN: it holds, and 04's dry run is inside the budget.
  51 THE RECIPES AND THE REPORT. BUILD: the five recipes, each header naming its link's test and bar before the night
     (B264), their buffers (`--layout`), a dry run of each (8 rounds and a judgement, the portable build on lavapipe);
     the report's tables - get up and walk back by kind, distance and
     direction, the pushes by direction, the modes, the average's cost (the flow's K steps against its one), the
     students' gaps, the paired verdicts between runs (B252); R2e's counts in the log, the blended worlds a round.
     CHECK: each dry run's files read by the report.
     PASSES WHEN: the five dry runs end and the report writes every table from them.
  52 THE GATE AND THE PACKAGE. THE FULL GATE (`zbuild gate` and the suites it does not hold); the night's trainer
     for Windows, the five recipes, the queue (5 x 6 h) and its batch file packed.

THE CUT ORDER, if a turn runs over - each cut a recipe changed, never a part half built:
  1 THE MERGE (05's part, turn 49's second source): 05 becomes 02 with its first replan drawn narrow - L2's cause,
    whether the splits are the wide draws'.
  2 THE REPORT's NEW TABLES (turn 51's second half) and R2e's counts of the blended worlds in the log: the tables
    written while the run runs - the report reads the run's files after it.
  3 THE LOOP (04's part, turn 50): 04 becomes 02 with the flow's lane at a quarter of the characters (`lane_share`
    0.25) - the flow acting four times as often where the plans teach it.
  NEVER CUT: the root target, the return lane, the probes, the judge off the clock, the planners for returns, the
  flow from the favoured - without any one of them no link can be read.
  AFTER THE RUN, whatever the turns allow: the pushes' own pose back and place back (V14's (c) beyond V15's counts and
  the returns' rate and jerk), B205, B214, B239 (unless the control's tracking asks for it: section 12), B256 to B264.

THE BUDGET: a round 2.0 s, the planners at most doubling it (4 s: 5,400 rounds in six hours); the judgements off the
clock (V21), so the probes' four directions and the fallen and drifted starts cost the rounds nothing; past 4 s, the
replan interval doubles, then the horizon shortens to 16 (section 8).

## 0. The goal

THE GOAL (Simon, Nov 15): beat SuperMimic - from a couple of minutes of motion capture, not its hours - on training
time, tracking quality, robustness, and a fluid return from very large perturbations: where SuperMimic's episode ends,
pushed hard or fallen, ours finds its way back to where the reference has got to. Our minute is a dance, a get-up, a
walk and a run, also played mirrored and at 0.8 and 1.2 times its speed.

THE WAY (Simon, Nov 20 and Nov 25):
  1. THE FOUNDATION: SuperMimic as BlinkMimic's PRESET[main] runs in XMimic, checked against BlinkMimic's logs
     iteration for iteration (the bar, section 9). Where BlinkMimic says nothing, the official SuperMimic.
  2. THE COMPONENTS: each of our ideas a component, proven alone (section 1): planning through a world model, the flow
     policy, the skip model, exploration and recovery.
  3. THE COMBINATIONS: a proven component on the foundation, a "+X" run kept only when it beats the foundation (C6).

AFTER IT (the tracking plan's GT4 and GT5): the tracker trained in the browser, and the result shown as one page.

THE SCOREBOARD, at equal minutes, on the original clips (the variants are trained on, never judged), judged by the CPU
twin with the weights the device trained:
  (a) the active minutes to SuperMimic's success: every judged clip completed and their mean normalised return 0.82 or
      more, held for three judgements in a row (4 replicas a clip). Across our two GPUs it is read in iterations; in
      minutes only between runs on the same GPU, which each run's console names (V4);
  (b) the tracking error's mean and 90th percentile, and BlinkMimic's quality columns;
  (c) THE FLUID RETURN under pushes of 1 to 5 m/s (V14, Simon, Nov 27: "the goal is smooth and fluid return from large
      perturbation and random reference blends, not just the basic survival time and bone position error"), each push
      read on three rules and one measure of motion:
        STAYED UP      SuperMimic's fall never fired over the push's follow (6 s)
        POSE BACK      the bodies seen from the root back within 10 cm of the reference's, held 0.5 s: its time
        PLACE BACK     and the root back within 0.5 m of the reference's root, held 0.5 s: its time
        FLUID          over the follow, the bodies' jerk over the reference's own over the same frames (the EXCESS
                       JERK RATIO, 1 the mocap's own smoothness) and the action's rate of change over the unpushed
                       tracking's own
      A FLUID RETURN is a push stayed up, its pose back within 2 s, its place within 6 s, its excess jerk under 3. Per
      speed the shares of each, the times' medians; per judgement THE FLUID SPEED - the push speed a policy makes a
      fluid return from half the time, read between the bands as the half-way speed is - and THE UP SPEED, the same
      for staying up;
  (d) THE BLEND's RESPONSE: the judge's starts each given a random blend across clips, followed 3 s - the falls, the
      body error through the blend and after it over the error before (B198), the time back under 10 cm, the excess
      jerk through it;
  (e) the unpushed tracking's excess jerk and action rate, beside (b): smooth when nothing happens, too;
  (f) GET UP AND WALK BACK (V18; Simon, Nov 27: "discovering ways to getup and walk back to the reference"): from
      FALLEN starts - the get-up's lying frames under a standing reference - the head back to 0.8 of the reference's
      height, held 0.5 s, within 6 s; from DRIFTED starts - the reference's pose placed 1 to 3 m away - the place back
      within 6 s; each its share, its median time and its jerk. A flow's returns are read twice: sampled with its
      noise held, and in one Euler step - the mean of its modes, the price of averaging them (B217).

THE GATES, kept from v3:
  G1 the CPU twin equals robot.zig, and the CPU fleet, bit for bit wherever both have the feature;
  G2 the device equals its twin within each array's bar - on lavapipe, on both RTXs (the 5070, the 5060 Laptop GPU),
     on WebGPU;
  G3 parity with MuJoCo where robot.zig lacks the feature, against real MuJoCo's fixtures;
  G4 the throughput measured;
  G5 THE TRACKER TRAINS ON IT - held since the first night (section 9);
  G6 every row of v1's parity table done or declined with a reason.

## 1. How a component is proven

A COMPONENT is one capability with one claim - "a sampling planner on the true physics tracks the minute", "a flow
fitted to the policy's improved actions acts as well as the policy".

PROVEN ALONE. Its test holds everything else fixed - a network frozen from a saved state, a fixed teacher, or nothing
at all - so that a failure has one cause, and a success is the component's own.

A STUDENT BEFORE AN ACTOR. A learned component that will act - a planner's model, a flow - first learns beside the
training without acting, and is judged alone. It acts only once its judgement has passed. The flow acting on every
character before it had earned it broke the policy on both nights it ran (v4's 5.8's 7, 5.13's 4).

A MEASUREMENT THAT RIDES ALONG. A student that reads the training and writes nothing the training reads leaves the run
unchanged to the bit, and so can learn inside the control itself at no cost to the control's reading. Each such
student is checked once to be inert: the world model's and the policy's weights after a few rounds the same with it
and without it.

THE BAR BEFORE THE RUN. Each test names, in this plan and before it runs, its control, its measure and its pass.

THE LEVELS:
  BUILT    the code; the twin checked against the CPU, the device against the twin
  DRY      a dry run of its recipe in the sandbox
  PROVEN   its test passed on the RTX
  KEPT     a "+X" that beat the foundation (C6)

THE MEASURES the nights found reliable:
  - the training's own failure rate in bins of iterations (v4's K2), each rate's error a count's: sqrt(n) over the
    time watched. The judge saturates by iteration 500 (v4's 5.13's 6) and reads only the first 300;
  - the recovery probe's pushes at 1, 2 and 3 m/s, survived of those given - counted with its survivors and named
    by its rule (V15): the fourth night's report dropped half of them, and read a drift as never come back;
  - the report's bar, against BlinkMimic's logs (section 9);
  - the gate: the world model's answer to an action against the physics' answer, its cosine and its length;
  - for a planner, its plans run in the physics (the lookaheads): a score no model can flatter.

ABLATIONS OVER SEEDS (Simon): one repeat of the control a night sets the noise; every other run is one change.

## 2. The map

    track  component                                   state                                 next
    A      A1 world model, data, iteration (S1-S3)      PROVEN: the first check, the nights   -
           A2 the reward as the policy's loss (S4)      PROVEN: the second night's 03         -
           A3 the reward's critic (S4.4)                OUT (V10): it slows and blurs         back, its share bounded
           A4 XMimic's action (S4.5b)                   NOT KEPT (V9): the filter stays       the imagined noise stays
           A5 the starts: curriculum and S7             BUILT, on by default                  -
           A6 the reward everywhere (S4.5a)             OPEN: it gates P, F and J             with each of them
           A7 the goal window, the actor (S6, S9)       not built                             after the first proofs
           A8 the reduced state (S5)                    not built                             after A7
           A9 the long runs (K6, the bar's tools)       3,000: little past the first hour     six hours, the fifth run
    P      P0 the search on the true physics            the reward saw no way back (V17)      for returns: the fifth run
           P1 the model as the planner's simulator      the model planner BUILT               a lane inside P0
           P2 the model planner acting                  flagged characters only               after P1
           P3 EfficientTDMPC on Geno                    agent, kit, environment BUILT         the trainer's loop
           P4 the planner on the foundation             no gain at 16 candidates              after P0 to P2
    F      F0 the flow fits a teacher                   the pose learned, not the balance     on its own lane (B236)
           F1 the flow from imagined trajectories       they never acted (B212, read)         after the fifth run
           F2 the flow from plans                       the favoured candidates (B218)        the fifth run's 02
           F3 the flow as the planner's prior           the loop in the physics (B222)        the fifth run's 04
           F4 the flow acting, earned                   a lane from the first round (B236)    the fifth run
           F5 the flow's modes under pushes             counted at every replan (B227)        the fifth run
           F6 FlowDPG proper, the Gaussian gone         FlowDPG's target BUILT                last
    J      J0 the jump against the chain                needs the tanh form, not V9's         the normed form's head
           J7 the gradients against the physics         proposed                              after J0
           J1 the jump's reward and survival            proposed                              after J0
           J2-J6 (v4's 5.12), J8-J13 (new uses)         proposed                              by J0's and J7's verdicts
    E      E1 the noise filtered, not the action (K7)   PROVEN: the gain is correlation       inside the filter
           E2 exploration grown by trouble (B107)       inside the noise (05)                 -
           E3 pushes in training (K3)                   PROVEN on V9, from the first round    the way back: B204, B205
           E4 the filter that opens under trouble (K1)  not built                             by E1's verdict
           E5 recovery past termination (T6)            returns from falls; drifts unlearned  the return lane (B226)
           E6 the reference at runtime (R1-R5)          R1 BUILT; R2 BUILT to the learner     R2d3, R2e; the fifth run
           E7 the reference's skips                     no gain (04)                          off

## 3. Track A: the foundation

THE RULE (Simon, Nov 20): THE FOUNDATION IS BLINKMIMIC's PRESET[main] AS XMIMIC RUNS IT; where BlinkMimic says nothing,
the official SuperMimic. Inside the foundation a deviation needs evidence.

THE FOUNDATION TODAY - V9, the fourth night's control (`recipes/fourth_night/01_control.zon`): the third night's
control below with SuperMimic's reward as the loss WITHOUT its critic (V10), the action filter at 0.25 and the
stiffnesses' at 0.5, the imagined actions at the collection's noise (0.1). THE FIFTH RUN's CONTROL, V13: V9 pushed from
the first round with its returns live, its reference at runtime - speeds within 0.2 and random blends (section 15).
THE THIRD NIGHT's CONTROL, the base of both (`recipes/third_night/01_foundation.zon`):
  - THE OBJECTIVE, SuperMimic's whole: its reward as the policy's loss, discounted 0.983 a decision; its soft
    termination and survival; its critic bootstrapping the horizon of 20 decisions (0.67 s).
  - THE WORLD MODEL, XMimic's: 3 x 1,024 in the normed form; the replay of 20 s; windows of 8 across the cuts; the
    gradient bounded at 1.
  - THE ITERATION, XMimic's halved (C1): 10 decisions of 1,024 characters, then 10 updates of the world model on 1,024
    windows and 2 of the policy on 1,024 rollouts, each followed by its critic's fit.
  - THE ACTION, XMimic's: applied at once, no filter; the imagined actions without noise; the exploration white at
    0.1; the stiffness per limb (the device's actions carry it).
  - THE POLICY's OPTIMISER: Muon, the rate 2.83e-4 with XMimic's boost of 4 for 1,400 rounds, the cosine decay over
    500,000 updates; judged as its slow average (0.995).
  - FROM THE FOURTH NIGHT: SuperMimic's start curriculum and S7's starts before recent failures (A5).

  A1 THE WORLD MODEL, ITS DATA, ITS ITERATION (S1-S3). PROVEN: the first check (v4's 5.1); on the second night its loss
     in its units under the bar at every row (0.16 at iteration 300 against BlinkMimic's 0.33).
  A2 THE REWARD AS THE POLICY's LOSS (S4.1-S4.3, S4.5's rule). PROVEN on the second night (v4's 5.13's 1): half the
     failures in every bin from the first - 162 in the last against the control's 302 and 318 - and tighter tracking,
     2.3 cm against 2.8. Its bounded terms give a body far from its goal a fading pull, where the squared distance
     gives it the largest.
  A3 THE REWARD's CRITIC (S4.4: XMimic's normaliser, network, targets with soft dones, its fit after each policy
     update, the bootstrap's gradient into the last state). BUILT. THE THIRD NIGHT READS IT: 01 against 04 (off), the
     horizon's last fall unpriced without it (B99).
  A4 XMIMIC's ACTION (S4.5b). BUILT: `filter` 1, `rollout_sigma` 0. THE THIRD NIGHT READS IT by the filter's ladder -
     01 (no filter), 08 (the noise as small as the filter's), 07 (the noise filtered, E1), 03 (the action filtered) -
     which parts the second night's filter gain into its causes: the noise's size, its correlation, the action's
     delay; and by 09 (the imagined actions at 0.1, as the first two nights had them).
  A5 THE STARTS. SuperMimic's curriculum (bins of 1 s, discounted 0.983 a decision: the uniform half, the hard four
     tenths, the history's tenth) and S7, BlinkMimic's `--fail_reset 0.3` as XMimic's `step_tail` and `sample_frames`
     run it - BUILT (v4's 5.3, S7), on by default (v4's 5.16: no night had trained with the curriculum on).
  A6 THE REWARD EVERYWHERE (S4.5a). Under the reward the learner refuses every part that scores by SuperTrack's
     distance - the model planner, the physics teacher, the flow actor, the critic's tail - and the policy through
     skips, whose steps the reward charges as one decision each (`robot_lab`'s `superTrackProblem`). Every component
     of P, F and J needs its part moved to the reward. A6 is built a part at a time, each with the component that
     needs it:
       the physics teacher (P0)   its candidates already score by the reward (`score_candidates`: the rewards
                                  discounted, less the loss's cost); its labels and its gate never read the distance.
                                  The refusal goes once P0's test passes under the reward
       the model planner (P1)     its scorer by the reward on the imagined states, their survival as the rollout's,
                                  the reward's critic at the plan's end: the policy's own objective (B101)
       the student flow (F1)      the rollout's gradient it learns from is already the reward's
       the policy through skips   J1's heads: the jump's reward and survival
     Once nothing scores by it, SuperTrack's distance goes (NO OLD BEHAVIOUR), with SuperTrack's critic and
     `value_tail`. DECIDED (Nov 25): THE PLANNERS SCORE BY THE REWARD, as the policy learns. v4's S4.5a waited on
     Simon's choice; every planner since v4's T3 was planned on "the same reward, survival and critic", the physics
     teacher already scores by it, and the second night measured the reward ahead of the distance. Reversible: a
     plan's score is one kernel.
  A7 THE GOAL WINDOW AND THE ACTOR's FORM (S6, with S9 folded in; v4's 5.3). The next 6 reference frames relative to
     the reference's heading, an encoder to a tanh latent of 32, BlinkMimic's decoder widths where the arena holds
     them, MuonAdam on rectangular matrices; the goal's root target its rotation alone, as XMimic's actor reads it
     (`mat_to_6d(R^T R_ref)`). SIZE 5. After the components' first proofs: it changes the policy every track reads.
  A8 XMIMIC's REDUCED STATE (S5, v4's 5.3, X3): the physics' coordinates and rates, the bodies by Geno's tree. SIZE 8,
     after B36 has measured the imagined bones.
  A9 THE LONG RUNS: the control to 3,000 iterations once (K6: the reward's run still improving at 1,000); the bar's
     tripwires (C5) built off by default, since they would stop the informative ablations; the boost's trigger as
     BlinkMimic's logs show it (v4's 5.11).
  DECLINED (v4's 5.16): S8, the world model's batches mirrored - our clips play beside their mirror images; X8, the
     scale per joint - our servo is model-scaled, every joint's reach the same 0.24 rad.

THE FOUNDATION AGAINST INSTANTTRACK v1.4 (read Nov 27, turn 42; H. Q. Dao's SuperMimic on mjlab and MuJoCo Warp,
BlinkMimic's parent, and since its v1.3 BlinkMimic's heir; about 280 runs logged, every rejected variant with them).
ITS RESULT: the 40 LAFAN1 clips of the G1 tracked to SuperMimic's success - every clip completed, the normalised return
0.82, held three checkpoints - in about 2,000 iterations, 2.7 minutes on one RTX 5090 (15 seeds), against 5,700 to
7,000 iterations and 33 minutes for SuperMimic with the policy's average. ITS ITERATION IS OURS in records and batches
(C1): 2.5 decisions of 4,096 worlds, 5 updates of the world model on 2,048 windows of 8, one of the policy on 2,048
rollouts of 32 steps at 50 Hz (0.64 s), its critic 5 epochs of 4 batches. It runs that iteration in 84 ms - ours in
2,000 ms: the policy's update alone 61 ms, the world model's 23, the collection 20, overlapped to 82, the GPU then
compute-bound in bf16. Its parts against ours:
  THEIR PART                                      OURS                              VERDICT
  the policy's average 0.995, judged and saved    the judged slow average           the same
  rate 4e-4, 5 world-model batches, MuonAdam      C1, C8, `policy_muon`             the same, halved
  world model 1,024^3, layer norm, SiLU, zeroed   A1, the normed form               the same
  semi-implicit integration (drift weight)        C2's drift weight 0.75            the same
  the increments' error floors                    `world_statistics`                the same
  starts by return bins, and one bin before       A5, S7                            the same
  recent failures (0.3)
  the contact term in imagination, per-clip       S4.2c                             the same
  floors
  the action built on the next reference pose     the servo aims at the reference   the same
  the imagined actions without noise              V9's at the collection's 0.1      kept: the fourth night's 09
                                                                                    read it both ways (section 9)
  policy Adam beta2 0.95, clip 1 and 0.1 a        the recipes' optimiser            the same
  number; the episode 10 s
  the boost of 4 ended once the training's        held 1,400 rounds, then the       B259
  return reaches 0.75 (at 1,400 at the latest)    ramp
  the policy's rate annealed to a tenth over      -                                 NOT ADOPTED: returns keep
  3,000 iterations once the target is reached                                       learning through the run
  EVALUATION-GUIDED STARTS: a sweep of the        T8, not built                     B256, B257 - after the run
  deployed policy every 125 iterations from
  1,000, each world begun 4 to 9 s before its
  tile; 15% of the starts in the 10 s before
  its first failures; the failing tiles first
  RESET NOISE at every start: the root 5 cm,      none                              B261 - after the run
  0.1 to 0.2 rad, 0.5 m/s, 0.5 to 0.8 rad/s;
  the joints 0.1 rad
  THE REFERENCE's ROOT TURN IN THE OBSERVATION    nothing, unless the root          V20: the root target on
  (`rel`, R^T R_ref) - not its place              target is on
  observation history of 10, sensor noise, DR     declined: features                the same deviation
  (friction, encoder offsets, CoM) in the world
  model's and the critic's context
  goals of 10 frames through an encoder           A7, not built                     after the run (B263)
  the critic bootstrapping the horizon            A3, off (V10)                     the same
  mirrored halves of the world model's batches    S8, declined: our clips play      B258, for the flow's plans
                                                  beside their mirror images
  evaluation offline, the sweep beside training   inline, between rounds            V21
  collection, world model, critic and sweep       full barriers                     B262 - after the run
  overlapped on side streams (+15% each)          (`wgpu_vulkan.fullBarrier`)
  bf16 products on tensor cores                   f32                               the same deviation
THEIR NEGATIVE RESULTS, read against ours (each a run or three; they read them as directions, not verdicts):
  - A WIDE ROOT REWARD IN IMAGINATION (0.5 to 1.0, std 1 m) DID NOT LOWER THE ROOT's DRIFT (56 to 60 cm against 53):
    their policy sees the reference's root turn and not its place, as ours without the root target - no gradient can
    teach a correction to an error the policy cannot see (V20). Their drift itself (37 to 60 cm over whole clips) is
    the reference's own: its retargeted feet slide 10.2 cm/s, ours 12.7 (V22).
  - A WORLD-MODEL ENSEMBLE's DISAGREEMENT COLLAPSED to about 1e-4 within the run, its penalty then nothing: a planner's
    trust read from heads trained on one stream says little (P2's trust, B-items on ensembles).
  - A MIXTURE OF TWO DECODERS tracked no better: tracking is one way, and two heads have nothing to split. No word on
    returns, where the ways split (L2).
  - PRIORITISED IMAGINATION STARTS (by the failure rate, by the sweep's failures, extra starts at failure frames) and
    the world model's windows weighted toward failures gave nothing: the uniform starts already hold the hard frames.
    Our quarter of the policy's starts inside returns is another thing - returns are rare, not hard frames.
  - Horizons of 16 and 24 slower than 32 (0.64 s, ours 0.67); 2 critic epochs worse than 5; the policy's average at
    0.99, 0.997 or 0.999 worse than 0.995; Muon on one network alone gives nothing, on both it gives a third.
  - THE HARD MOMENTS: the clips that hold the target back are a jump and the falls and get-ups, each failing at a
    fixed moment until learned, by about iteration 2,300 - as our get-up holds the minute's falls under pushes.
WHAT IT HAS NO WORD ON: pushes (its evaluation has none, its preset none), getting up toward a standing reference,
walking back to a reference's place, several ways back - the fifth run's whole question.

## 4. Track P: planning through a world model - the EfficientTDMPC reproduction

Simon, Nov 25: "tests that focus on trying to repro efficienttdmpc, even not doing supermimic at all and just trying to
get our planning through world model as good as possible".

THE QUESTION: can a planner acting through a learned world model track the minute - how well, and at what cost? The
nights answered a narrower one. Sixteen candidates, one round, drawn around a policy that already tracks, found
nothing better: a plan's advantage over the policy's own turned negative at iteration 250 and stayed near -0.14 (v4's
5.13's 3). And the world model answers an action with five sixths of the physics' answer (the gate's length 0.81 to
0.85 after a step, its cosine 0.91; 0.75 to 0.80 at the window's last step). A weak search failing to improve a strong
policy says nothing of what planning can reach. Track P measures it one part at a time:

    P0  the search alone       the true physics as the planner's model        what planning reaches at a budget
    P1  the model alone        the model planner from P0's states, its plan   what the learned model costs the search
                               run in the physics
    P2  the two together       the model planner acting, its model learning   TD-MPC on our world model
                               from what it does
    P3  EfficientTDMPC         its own networks, search and schedule          the reproduction
    P4  on the foundation      the planner around the trained policy          the planner as a "+X"

WHAT EXISTS:
  - THE PHYSICS TEACHER (`lab.Teacher`, `rbt.PlanningOptions`, robotgpu_host's `Planning` and `Sim.replan`). Each
    planner's state is copied into a block of candidate worlds; each candidate lives its plan through the device's
    own physics - knots of whole actions about the servo (`rbt.PlanForm.whole_actions`) or of offsets around the
    policy. The candidates score by SuperMimic's reward, discounted, less the loss's cost (`score_candidates`). The
    plan is their weighted mean (MPPI's, v4's N2), with the servo's plan or the policy's among them as the baseline.
    Today: one round a replan, 3 knots over 8 decisions (`Counts.plan_knot_count`, `plan_horizon`), 16 candidates, a
    replan every 4 decisions; the policy acting between plans that do not teach.
  - THE MODEL PLANNER (`kit.TrackingPlanner`, `kit.TrackingScorer`): EfficientTDMPC's search on the kit
    (`bmpc_kit.KitMppi`: a Gaussian over plans refitted round by round to its elites, warm-started from the last
    plan, the policy's own plans among the candidates) through SuperTrack's world model, scored by SuperTrack's
    distance with its critic after the plan. Its plans are corrections around the policy, on knots (`fine_steps`,
    `knot_span`), by the objective `final` or `mean_over_depths`; it plans for flagged characters only, in 2 slots of
    16 candidates by default.
  - EFFICIENTTDMPC ITSELF: the CPU agent (`robot_bmpc.Bmpc(T)`). Its parts: an encoder to a latent state; latent
    dynamics with an ensemble of 4 heads that score a plan by their mean (its eq. 9); two-hot reward and value heads;
    a policy distilled from MPPI's answers (BMPC); reanalyze with pessimism 10 (its eq. 10); the mean over depths
    (`Config.efficientTdmpc`). Its kit form runs on the device (`robot_bmpc_kit`: `KitLearner`, `KitPlanner`,
    `KitTrainer`). Both are gated on the cartpole (`zig build bmpc-cartpole`: the pole kept up 0.9 of the steps or
    more, random actions 0.5 or less). Geno's dance is its environment (`robot_bmpc_dance.TrackCharacter`: DReCon's
    observation and controller, the task's reward, a fall's aftermath of a second, then a cut), and the lab holds its
    recipe (`lab.TdmpcLearner`, the two presets and their overrides). The trainer refuses it
    (`GenoLearner.isTrainable`).

  P0 THE SEARCH ON THE TRUE PHYSICS - the ceiling of planning.
     CLAIM: MPPI through the simulator itself, about the servo, tracks the minute. At some budget the device can
       afford, characters acting only from their plans live 10 s or more between failures - a clip-length episode;
       the servo alone 2.25 s, the foundation's own training 113 s at iteration 1,000 - their bodies within 4 cm.
     HELD FIXED: no network acts, and nothing the planners use learns. The objective is the reward on the real states.
     THE CURVE: the time to failure and the body error against the budget - candidates C, rounds R, horizon H in
       decisions, replan interval I, at P planners:
           (P, C, R, H, I) = (32, 16, 1, 8, 4)    the first night's planners, alone
                             (32, 64, 1, 8, 2)    more candidates, replanned twice as often
                             (32, 64, 3, 16, 2)   rounds and a longer horizon (5 knots)
                             (8, 256, 3, 16, 2)   the most candidates, at the same worlds
       Its shape says what is short: the search, if more candidates help; the horizon, if a longer one helps; the
       objective, if nothing helps - a short horizon of the reward cannot see a fall coming.
     BUILD (2 turns):
       a. THE PLANNERS ALONE. BUILT (Nov 25, turn 13): `rbt.PlanningOptions.alone` - every character a planner
          (refused otherwise, and with planners chosen by trouble), whole actions throughout (`planFormNow`), every
          new plan followed at every decision, the weighted mean whether or not it beats the servo (`endReplan`).
          Between a new episode's start or a push and the next replan a character follows no plan
          (`robotgpu.begin_reset` clears its following), so for fewer than a replan interval's decisions the policy
          acts: measured, not hidden (B130). The policy learns from the plans' labels in a first phase that lasts the
          run (the recipe's phases: `phase_one_iterations` past the run's stop, the gate's `passes_needed` 0) - and
          the judge judges it: P0's second reading, the Gaussian distilled from physics plans.
       b. ROUNDS. BUILT (Nov 25, turn 13): `rbt.PlanningOptions.rounds` (1) and `round_spread_share` (0.5); a later
          round `Sim.beginRound` - the candidates copied again from their unmoved planners, candidate 0 the last
          round's mean, candidate 1 the baseline, the rest drawn about the mean at the share's power of the first
          round's spread (`drawPlan` about a centre, `Planning.roundSpreadShare`) - and `Sim.chooseRound`, the scores
          read and each mean taken; `Sim.replan` and the trainer's replan loop the rounds, each round recorded as a
          lookahead of its own (`stepTrainerLookahead`, `completeTrainerLookahead`). TESTED: the draw about a centre
          (its spread, its reach, about no centre the first round's draw to the bit); a replan of three rounds on
          the twin and the device (each round's candidate 0 the last mean, its baseline zeros, its draws' spread at
          the round's share, the plan the last round's weighted mean, no character touched).
       c. THE PLAN's SHAPE. BUILT (Nov 25, turn 14): `rbt.PlanShape` (knots, horizon), `PlanningOptions.shape`,
          given when the simulator is made (`Sim.initGpuTracking`, `initTwinTracking`; `robotgpu.countsWithPlanShape`);
          refused with fewer than 2 knots, no horizon, or a horizon shorter than the world model's window. TESTED: the
          replan in rounds on the twin and the device at 5 knots over 16 decisions.
       d. The world model learns from the planners' records and lookaheads, as v4's phase 1 trained it: P1's model.
       e. A6 for the teacher. BUILT (Nov 25, turn 13): under the reward the learner keeps the physics' planners
          (`superTrackProblem`), refusing still the model's planner, the critic's tail and the flow actor.
       f. THE CHARACTERS' TRACKING IN THE LOG. BUILT (Nov 25, turn 14): `character_reward` and
          `character_body_error` (metres), the characters as the round's last decision's judgement left them
          (`Sim.readTracking`: two readbacks a round) - a snapshot, the round's sum after it (B133).
       g. THE SCORE AS THE POLICY's OBJECTIVE (V6). BUILT (Nov 25, turn 14): the trainer sets the candidates' discount
          to its policy's (0.983 a decision) and the loss's cost to `PlanningOptions.loss_cost` (`Sim.setPlanScore`);
          the cost 300 by default - the critic's forfeited value it stands for, about the reward's best (5 a decision)
          kept for ever at the discount - so a loss within 40 decisions scores below every candidate on its feet.
          The simulator's own defaults the same numbers (`StepOptions.plan_discount`, `plan_loss_cost`).
     COST: P x C candidate worlds step 2 H R / I physics steps a decision. At 32 x 64 = 2,048 worlds, H 16, R 3, I 2:
       48 steps a decision. The second night's physics took 48 ms a step for 1,024 worlds, waiting on its dispatches;
       if 2,048 worlds cost the same, a decision takes 2.3 s, and 15 minutes give each character 390 decisions -
       13 s of motion. The third night's profile gives the physics' time by kernel and worlds; each point of the curve
       is a run of 15 to 30 minutes by it.
     THE RECIPES. BUILT (Nov 25, turn 15): `examples/geno_lab/recipes/p0_search/` - the curve's four points, each
       the first with its budget changed (robot_lab's test: each read as written, taken by the trainer, its dry run
       taken, the first point equal to the last field with the budget put back); the characters every one a planner,
       the candidates' noise 1.5 spreads a knot (0.09 rad, the policy's typical offset's size, where the first night's
       0.3 rad left the characters' states), 4 lookaheads kept, a first phase that lasts the run (the student on the
       labels; the gate measured, never opening), twenty minutes each, the student judged at the end; `run_p0.bat`
       and README.txt for a package of its own or the next night's. The noise's spread is the curve's next dimension
       (B135).
     PASS: one point of the curve at 10 s or more between failures.
     FAIL AT EVERY POINT: the objective is read first (the reward over H decisions against a fall's warning time),
       then the knots, then the draws (B58's antithetic pairs).
     READ (the fourth night): the planners alone fell every 6.0 s unpushed, 3.8 s pushed - the objective first, as
       foreseen: a metre from the reference the reward is saturated, and the score cannot rank a way back.
     P0 FOR THE WAY BACK (V17, the fifth run): not the planners alone, but the planners where the policy has no answer
       - the characters in a return's first 1.5 s (B226) - around the policy, which keeps their balance. Their score
       the reward with Geno's limits as a potential at the horizon's end (B219); a return's first replan drawn wide
       (B220); the plan followed the best candidate lived, not the weighted mean (B221); the favoured quarter the
       flow's examples (B218), none of the candidates in the world model's batches. PASS: the planners' characters get
       up and walk back more often than the policy from the same kinds of starts (L1, section 8).

  P1 THE MODEL AS THE PLANNER's SIMULATOR - what the learned model costs the search.
     CLAIM: from the same states and at the same budget, the plan the model planner finds through the learned world
       model scores, in the physics, within the top quarter of the physics planner's own candidates.
     HELD FIXED: the states (P0's planners'), the budget, the objective; the world model is P0's (d), learning from
       the planners' data only.
     MEASURE - EfficientTDMPC's cross-scoring (its appendix C.1), with the physics as the judge: at every replan the
       model planner plans from the planner's state, whole actions about the servo, and its plan joins the physics
       block as one more candidate. Logged, by iteration as the world model learns:
           the model plan's rank among the physics candidates              (scale-free)
           its REGRET     (the physics mean's score - its own) / the block's spread of scores
           its OPTIMISM   (its score in the model - its score in the physics) / the same spread
     PASS: the model plan's median rank in the top quarter by iteration 500, its optimism under half a spread.
     REMEDIES, each a switch read by the same lane: an ensemble of dynamics heads scoring by their mean
       (EfficientTDMPC's eq. 9 - our world model has one head, so the ensemble is P1's one new part of a network);
       pessimism, the heads' spread (eq. 10); fewer knots; the horizon; the reward's critic as the plan's tail (A3)
       against a longer horizon.
     BUILD (2 turns): the model planner whole actions about the servo (`TrackingScorer`'s rollout with the policy's
       answer read as zero); its scorer by the reward (A6); its plan written as a candidate of the physics block (the
       host writes one candidate's knots, as it writes the baseline's); the three columns.

  P2 THE MODEL PLANNER ACTING - TD-MPC on our world model.
     CLAIM: characters acting from the model planner's plans, through a world model learned from what they do, track at
       half P0's time to failure at the same budget by iteration 500.
     HELD FIXED: no policy acts; the plan's prior is the servo and its warm start.
     BUILD (3 turns): the model planner for every character of a lane (its capacity: the lane x C x H rows of the kit -
       64 characters of 64 candidates over 8 steps are 32,768 rows a step, about a sixth of the activations); the
       reward's critic fitted to the lane's real windows (B96) as the plan's tail. P0's data and model are its start;
       P2 replaces the physics search by the model's.

  P3 EFFICIENTTDMPC ON GENO - the reproduction.
     CLAIM: EfficientTDMPC as it is - its latent model and ensemble, its two-hot heads, its policy distilled from its
       planner, reanalyze, its schedule (the seeding, the burst, one update a step) - learns to track the minute from
       SuperMimic's reward: its characters' time to failure past 10 s within 2 million steps, their bodies within 5 cm.
     HELD FIXED: nothing of ours but the task - Geno, the minute, the clock of 30 Hz, the reward.
     THE COMPARISON: the foundation at equal steps - 2 million records is its iteration 200, about 2.5 s between
       failures - and at equal minutes. EfficientTDMPC is built for few samples; the foundation for many.
     BUILD (3 turns): `tools/geno_trainer` trains `.efficient_tdmpc` - `KitTrainer(zn_mlp, TrackCharacter)` on the
       device's pipe, E characters on the host's physics (8, one update a step each: the reference's ratio).
       SuperMimic's reward is the environment's (`rbt.superMimicTrackingOver`, as the judge computes it; the task's
       gravity-gated reward today); the action XMimic's (no filter, the foundation's scale). Its log: the losses, the
       planner's spreads, the ensemble's cross-score, the episodes' time to failure and body error. Its state saved
       without the replay: a resumed run seeds again. No judge at first: the training's own failures are its measure.
     COST: one update a step, so the updates' time is the run's: a dry run measures it (the kit's cartpole timing test
       measures a frame on the CPU twin). A night's slot of 3 hours.
     PASS: the claim's two numbers. FAIL: its cartpole gate run again at Geno's sizes says whether the agent or the
       task is at fault.

  P4 THE PLANNER ON THE FOUNDATION: P0 to P2's budget around the trained policy, for every character, at deployment -
     the planner as the policy's improvement, judged against the policy alone. The second night's planners (16
     candidates, one round) set no bound on it. After P2.

## 5. Track F: the flow policy

Simon, Nov 25: "maybe there is a way to get a flow policy to learn directly from plans, or directly from a supermimic
imagined trajectory".

THE VIEW: A PLAN IS AN IMPROVED ACTION, AND A FLOW LEARNS IMPROVED ACTIONS. From a state, a planner finds an action
sequence better than the policy's by sampling: MPPI's weighted mean (P0). SuperMimic's imagined trajectory gives one by
its gradient: the policy's actions rolled through the world model, and the return's gradient with respect to each,
a* = a - eta g - one step of a gradient planner. A flow learns from either the same way, by flow matching toward the
improved actions on the states they start from. Unlike the Gaussian, it can hold two improved actions for one state -
a step left, a step right - without averaging them into neither.

WHAT EXISTS: the flow policy (zimrrl's flow: the straight path, the Euler sampler, flow matching, FlowDPG's target,
FPO; `kit_mlp.KitFlow` on the device), and SuperTrack's flow actor (`kit.FlowActor`). That actor is a correction ADDED
to the Gaussian policy - `FlowBase`, the live policy or its slow average - taught by three teachers: FlowDPG through
the rollout's kept gradients, the planners' plans by flow matching, and FPO on the real returns. It has synergies, its
noise's correlation times, and its own plans among the model planner's candidates. Twice it broke the policy, acting
on every character from the first round, before its corrections had earned it (v4's 5.8's 7, 5.13's 4).

THE CHANGE: THE FLOW AS A STUDENT, AND WHOLE (`FlowSettings.student`). The flow outputs whole actions; its `base` is
read only by a flow that acts. It learns beside the training without acting - neither in the fleet nor in the rollout -
and is judged alone at every judgement, beside the policy and on the same starts. It acts only after its proof (F4).
As a student it rides along (section 1): the control's training unchanged to the bit, so F0 and F1 learn inside the
control and its repeat. Its condition is what the policy reads: [goal | state] and the action applied before the
decision - with the action filter at 0.25, the raw action is mostly a function of the applied one, and a student
blind to it could not hold the policy for want of information, not of capacity.

THE STUDENT ACTS (V17, the fourth night's lesson, B212 read). Riding along, the students learned the pose and not the
balance: their joints as near the reference as the policy's own, their bodies drifting, their falls sooner than the
servo's with no action at all (section 9). A student that never acts is taught only the states its teacher visits;
acting, its small errors take it where it was never taught, and they compound over the horizon - quadratically for
behaviour cloning, linearly once it is taught where it goes (DAgger: Ross, Gordon, Bagnell 2011). So the flow acts
from the first round on a lane of its own, a sixteenth of the characters (B236): its noise held (B223), its records
real and in the ring, its targets at its own states the policy's action (the copy, F0) and the planners' favoured
candidates where they plan from its states (F2). The rest of the fleet is the control's. It still corrects nothing:
where it acts, it acts alone, and the policy never adds it.

  F0 THE FLOW FITS A TEACHER - the representation.
     CLAIM: flow-matched to the policy's own actions on the rollout's states, the flow judged alone tracks within the
       noise of the policy it learned from.
     HELD FIXED: the teacher - the foundation's policy, learning as usual; the flow learns nothing else.
     PASS: at iterations 500 and 1,000, its judged time to failure at least 0.8 of the policy's and its body error at
       most 1.1 of the policy's; its mode's action within 0.05 of the policy's, in action units (the exploration's
       spread is 0.1).
     F0 IS F1 AT alpha = 0: one build.

  F1 THE FLOW FROM THE IMAGINED TRAJECTORY.
     CLAIM: learning only from the policy's imagined rollouts - their states, and the policy's actions improved by the
       world model's gradient - the flow judged alone tracks at least as well as the policy.
     THE TARGET is FlowDPG's own (`zimrrl.FlowPolicy.flowDpgTargets`, `KitFlow.flowDpgGradient`), at every (step t,
       row) of each policy update's rollout, the path ending at the action the policy took: the condition c_t (the
       imagined [goal | state], the action applied before); a_t the policy's raw action (`studentActionRows`); x_0 the
       flow's noise, drawn on its own stream; g_t = d loss / d a_t from the rollout's backward
       (`keepFlowCostGradient`) - the reward's gradient under the reward:
           u*  = s (a_t - x_0) + (1 - s) v^ - alpha (max(|v^|, floor) / |g_t|) g_t          s ~ U(0, 1)
           L   = | v - u* |^2 + lambda | v - (a_t - x_0) |^2                               lambda = anchor = 1
       At its fixed point v = (a_t - x_0) - alpha max(|v|, floor) g^_t / (lambda + s): the student's action is the
       policy's, moved down the gradient's direction by about alpha |a_t - x_0| ln(1 + 1/lambda) - 0.69 alpha times
       the action's length at lambda 1. At alpha 0 the fixed point is the straight path to a_t: flow matching, F0.
     WHY FLOWDPG's OWN TARGET: it is the reference's, built and checked on the device; the student changes only which
       action the path ends at - the rollout's own, so nothing is circular - and the anchor holds it there. The target
       first written here (a* = a - eta sigma g / rms(g), each row weighted by its survival) was a step of our own:
       left as B139, for a verdict that FlowDPG's step lengths fit whole actions badly.
     RUNS: alpha 0 (F0) in the control's repeat and alpha 0.1, FlowDPG's own step share, in the control, both riding
       along.
     PASS: at alpha 0.1, judged at least the policy's at iteration 1,000 and above F0's. If it beats the policy beyond
       the noise, the imagined gradient taught the flow what the Gaussian could not take in.
     BUILT: `FlowSettings.student` - no correction in the fleet's actions nor in the rollout's, no noise drawn from the
       learner's stream, no part of the policy file, none of the model planner's plans; the flow's role in the rollout
       one enum (`FlowActor.RolloutPart`: corrects, studies, absent) and its condition named by its parts
       (`FlowActor.Condition`: goal, state, applied); the student's rows, the policy's raw actions
       (`LatentKit.studentActionRows`); its own place on the host (`HostPolicy.student`); its update
       after each policy update, FlowDPG alone (teachers 2 and 3 refused or absent); the judge's actor of the flow
       alone from zero noise (`studentJudgeActor`, `HostPolicy.studentRow`); refusals by name (an acting student, one
       without FlowDPG, one with FPO's steps), and under the reward it stays; the inertness check, to the bit.
     TO BUILD: the trainer's second judgement of the student into its own file; the columns - its loss, its mode's
       distance to the policy's action; the recipes and dry runs.

  F2 THE FLOW FROM PLANS.
     CLAIM: a flow distilled from the physics planners' plans - P0's runs, with no world model and no policy acting -
       tracks, judged alone, at 0.8 of the planners' own time to failure, and beats P0's Gaussian student of the same
       plans.
     THE EXAMPLES: each replan's candidates with their MPPI weights, drawn in proportion to their weights, so that the
       flow learns the plans' weighted distribution - both ways where the plans split - not their mean (the second
       night's N5 learned the means). Then DAGGER: a lane of characters acts from the flow, the planners plan from the
       lane's states, and their plans label those states, never followed - the flow learns where the flow goes.
     BUILD (2 turns, after P0): teacher 2's ring (`FlowExamples`) with whole actions and the weights; the lane, its
       planners labellers only (`plan_following_share` 0 for it), the flow acting.
     V17's FORM (the fifth run's 02): the examples the FAVOURED candidates' records (B218) - the candidate ring
       already keeps every candidate's lookahead, every decision, and marks each planner's best quarter, CEM's elite
       set; the batch's conditions gathered as the policy's starts are, its targets the records' raw choices. The
       teacher 2 of `FlowExamples` (one plan a character a decision, as an offset about the policy) is the mean's
       ring, and stays for the acting flow. The claim judged on the return's measures (V18), not on tracking alone:
       the flow at 0.8 of the planners' get-ups and walk-backs, above its own one-step mean (B217) and above the
       Gaussian taught the same records (the fifth run's 03).

  F3 THE FLOW AS THE PLANNER's PRIOR - BMPC's loop, with several modes. Several of the flow's samples among every
     replan's candidates (the model planner's `flow_plans`, built; the physics teacher's, to build), the search
     refining them. PASS: P0's curve reached with half the candidates.
     V17's FORM (the fifth run's 04, B222): half of a replan's candidates the flow acting in their worlds, each with
     its noise held over the lookahead; the favoured among both halves teach the flow; a flow candidate followed is
     the flow acting with that noise until the next replan. PASS: the planners' returns and splits above 02's.

  F4 THE FLOW ACTING, EARNED. After F1 or F2 passes, the flow replaces the Gaussian as the actor: on a lane first, its
     failures against the other characters' (v4's B55), then on every character. PASS: the training's failure rate in
     the bin after the handover within the noise of the bin before it.
     SINCE V17 its lane comes first, for DAgger's sake (B236): a sixteenth of the characters from the first round. The
     handover to every character still waits for a proof.

  F5 THE FLOW's MODES UNDER PUSHES. At the probe's pushed states, sixteen samples' first actions fall in two clusters
     where the plans' do; the probe's survival at 2 m/s above the Gaussian's. With F4.
     SINCE V17 counted at every replan of the training (B227): the plans' favoured first knots split or not, and the
     flow's sixteen samples at the same condition with them (the coverage).

  F6 FLOWDPG PROPER: the acting flow learning through the world model from its own rollouts (FlowDPG's target), the
     Gaussian gone. Last.

LEFT OUT, with its reason: the flow's policy gradient through its sampler (back-propagating the return through the
Euler steps): K backward passes of the velocity network a step, and gradients that grow along the sampler's path -
the reason FlowDPG and flow Q-learning learn from targets instead.

## 6. Track J: the skip model

Simon, Nov 24 (v4's 5.12): "i feel like the skip model quality is the key"; Nov 25: "including novel ways to use the
skip model".

WHY IT MATTERS (v4's 5.12). At gamma 0.983 a decision the critic carries 71% of the discounted return past the
foundation's horizon of 20 decisions, and becomes a minor tail only past 60 to 120 decisions (2 to 4 s) - where single
steps cannot go (30 fill 97% of the activations) and their errors compound. A jump covers many decisions in one
evaluation: 8 single steps, 4 jumps of 4 and 3 of 16 are 72 decisions in 15 blocks.

WHAT EXISTS - two skip models, neither run in any night:
  - `kit.SkipModel` (`skip_span`): a head on the world model's second hidden layer that predicts the change over a
    span of decisions from the start's encoding and the span's references and actions. Its gradient STOPS at the
    trunk: the world model is unchanged by it. Every update logs its first jump's error beside the world model's own
    error rolled over the same steps from the same recorded start (`skip_model_jump_error`, `world_model_span_error`).
  - `kit.WorldHeads` (`skip_steps`): a second last layer over the trunk, both heads training it, each output a
    projection; its consistency toward the slow average's one-step head chained under a held mean action
    (`skip_consistency_share`; `skip_head_error`, `chained_one_step_error`); the policy through skips
    (`policy_skip_steps`, refused under the reward until J1); the model planner's last steps through it
    (`PlanningSettings.skip_steps`).

  J0 THE JUMP AGAINST THE CHAIN - is one jump the more accurate?
     CLAIM: over 8 decisions, one jump lands nearer the recorded state than the one-step model rolled 8 times.
     HELD FIXED: everything. The SkipModel's gradient stops at the trunk, so it rides along (section 1).
     RUN: inside the fourth night's control (`skip_span` 8). Read in two bands of the reward's body error, on windows
       while tracking and on windows into falls.
     PASS: the jump's error under the chain's from iteration 300, in both bands. Then the jumps are worth a policy's
       reading; if not, J11 and J7 say why.
  J7 THE GRADIENTS AGAINST THE PHYSICS - the decider (v4's 5.12's J7, B33).
     CLAIM: through jumps, the gradient of the return over k decisions with respect to the first action points where
       the physics' does, past the k where the one-step chain's and the critic's stop pointing there.
     MEASURE: branched characters - a character's state copied into 2D candidate worlds (the teacher's blocks), each
       acting the policy with its first knot offset by +eps u_i or -eps u_i along D random directions. The physics'
       directional derivative of the return over k decisions is (R(+eps u_i) - R(-eps u_i)) / (2 eps); against it, the
       same derivative through the world model rolled one step at a time, through jumps, and through the critic's
       value. Cosines and length ratios, at k = 1, 4, 8, 16, 32.
     PASS - the decision it makes: where the jumps' cosine beats the chain's and the critic's, the policy reads
       through jumps there (J3); where the critic's wins, value-gradient learning (v4's 5.12's COUNTERPOINT) is next.
     BUILD (2 turns): the branching (a plan around the policy of one knot, offset at its first); the model's
       derivatives from a rollout started at the branched state (its kept gradients, projected on the first knot).
  J1 THE JUMP AS AN OPTION MODEL (v4's 5.12): heads for the jump's discounted reward, sum_i gamma^i c_i r_i, and its
     survival, prod_i (1 - d_i), their targets the reward's own terms on the recorded states over the jump. The policy
     through skips reads them, not k times the end state's reward. PASS: the survival head's area under the ROC curve
     for falls within the jump 0.9 or more on held-out windows; the reward head's explained variance 0.8 or more.
  J2-J6, AS v4's 5.12 WROTE THEM: J2 the consistency under the policy, not a held action (TD models); J3 jumps of jumps;
     J4 the model's doubt as STEVE's lambda; J5 the jump in the reference's terms; J6 pushes as inputs. Each by J0's
     and J7's verdicts.

NEW USES (Nov 25):
  J8 THE FALL FORECAST. J1's survival head as a forecast of a fall within the jump under the current policy. Its uses:
     the planners chosen by it, in place of `planningHazard`'s projection; the starts weighted by it (A5); a forecast
     logged against the training's falls. PASS: the planners it chooses find more advantage over the policy than
     those the hazard chooses.
  J9 THE FAR SCREEN, a two-level search. Many candidates screened by jumps - a second ahead in four evaluations - the
     best few rolled step by step, and the best of those run in the physics (P0's blocks). PASS: the screen's ranking
     against the physics' (P1's lane), Spearman's rho 0.7 or more; then P0's curve reached at fewer physics candidates.
  J10 THE INVERSE JUMP. A head from a state and the state K decisions on to the mean action that reached it, learned by
     regression on every recorded window and every lookahead - in hindsight, what was reached is the goal of the
     actions that reached it (B117). Given the reference K decisions on, it answers with an action toward it: no
     reward, no critic, no gradient through a model. Its uses: the planners' prior in place of the servo; a fallback
     far from the reference, where the policy has never been; a flow in place of the regression where the ways to a
     goal split (track F's machinery). PASS: acting from it alone outlives the servo (2.25 s); as the planners' prior,
     P0's curve higher at every budget.
  J11 THE JUMP TEACHES THE CHAIN. Where J0 says the jump is the more accurate, the one-step model chained over the span
     is pulled toward the jump's prediction from imagined starts: a multi-step loss at the cost of one evaluation, for
     the policy's long rollouts. PASS: the world model's error at step 8 (the bar's column) lower, its one-step loss
     no higher.
  J12 THE CRITIC's TARGETS THROUGH THE JUMP (model-based value expansion, Feinberg et al.; STEVE, Buckman et al.). The
     reward's critic fitted toward the jump's reward plus gamma^k V at the jump's end (J1's heads), beside its
     imagined rollouts' targets, mixed by J4's lambda. PASS: the critic's explained variance higher (B82).
  J13 THE PLAN's TAIL THROUGH JUMPS. The model planner's last steps through the skip head (built:
     `PlanningSettings.skip_steps`) against the critic's tail, read by P1's lane: the model plan's rank in the physics.

## 7. Track E: exploration, starts and recovery

  E1 THE NOISE FILTERED, NOT THE ACTION (K7). BUILT (v4's 5.14): the exploration's noise through the filter, stateless
     - each decision sums its last 25 counter draws at a share of 0.25. THE THIRD NIGHT READS IT: 07 against 08 (the
     same spread, white) and 03 (the action itself filtered).
  E2 EXPLORATION GROWN BY TROUBLE (B107). BUILT (v4's 5.16): the spread times 1 + gain x g, g = 1 - exp(-e / s^2), e the
     re-anchored body position error, s 0.1 m - 0.09 at 3 cm, 0.63 at 10 cm, 0.98 at 20 cm. For the pushes' run.
  E3 PUSHES IN TRAINING (K3). The third night's 06: one push every 2 s a character, 0.5 to 3 m/s over half an hour,
     braked at 0.6 come back, a quarter of the new episodes pushed; the probe at 1, 2 and 3 m/s.
  E4 THE FILTER THAT OPENS UNDER TROUBLE (K1, v4's 5.14). Not built; by E1's verdict - if the filtered noise keeps the
     filter's gain, the action needs no filter to open.
  E5 RECOVERY PAST TERMINATION (T6, XSoma's recipe). The episodes living on past SuperMimic's termination (aftermaths,
     returns: built), the pushes back, and in the windows after a loss XSoma's choices: a horizon of a second, the
     termination exact in the return with its gradient from the sigmoid, no critic, an alive term weighed up. The
     north star's question; after E3.
  E6 THE REFERENCE AT RUNTIME (Simon, Nov 26: "brainstorm ideas for getting the timescale done at runtime instead.
     And also eventually we will want to have a blending system that will at training runtime blend from clip time to
     cliptime. This will create infinitely more data augmentation for training to switch from pose to pose in 0.3
     seconds with cubic blends. This will improve robustness tremendously. Make a detailed plan item. We will try to
     get this today"). Below in full: E6's own stages are R1 to R5.

  WHY. A reference is a ROW of precomputed tables today: an integer frame of a clip - the device's `world_frame`, the
     fleet's `frame`, a record's table row - read from tables built once (`ClipPoses`, the learner's rows). The speed
     variants are baked copies (`ClipVariants.speed_change`, `robot_geno.clipAtSpeed`): three speeds, the tables
     tripled, nothing between them. A reference evaluated where it is needed - from the clips' joint coordinates, at
     any time and any speed, blended from any moment of any clip to any other - gives the policy references no table
     holds: every tempo, and switches from any pose to any other, placed where the reference stands. A character that
     has followed a thousand switches of pose has learned to leave any pose for any other, and a return from a push is
     such a switch: from wherever the push left it, back to the reference.

  THE IDEA: a world's reference is a CLOCK, not a row - a motion playing (its clip, its time in it, its speed, where
     it stands) and, while a blend lasts, the motion it is leaving - and every reader evaluates the clock where it
     needs the reference. A clock that is a clip's own frame at its own speed with no blend reads the tables as now:
     the evaluation is for everything else, and the foundation's numbers do not move.

  THE CLOCK (`robot.ReferenceClock`, 13 numbers; a world's state on the device and in the fleet, its candidates'
     copies with them, and in each record in place of the table row - a record 472 floats to 484, the ring's 600
     decisions of 1,024 characters 290 to 297 million floats of its 335):
        motion    clip, time (in the clip's frames, fractional), speed (clip frames a physics step), placement - a
                  turn about the vertical and a horizontal offset carrying the clip's root path to where the reference
                  stands (none at an episode's start: the clip where it is)
        leaving   the motion a blend leaves - its clip, time, speed and placement - and the blend's physics steps left
                  of its whole (0: no blend)
     Each physics step every motion's time moves on by its speed and a blend's steps left fall by one; at 0 the motion
     left behind is dropped.

  THE EVALUATION (`robot.referenceAt`: one pure function over a clock, a step offset and the clips' coordinates -
     the device's kernels, the fleet and the learner's kernels all call it, so the three agree to the bit):
     1. Each motion's joint coordinates at its time: the two frames around it, joint by joint - a hinge's or a slide's
        angle linearly, a ball's rotation and the free root's by slerp, the root's position linearly - then placed:
        the root turned about the vertical and moved by the motion's placement.
     2. A blend: the two motions' coordinates mixed joint by joint at w = 3 x^2 - 2 x^3, x the share of the blend
        done - the cubic: its weight's rate 0 at both ends, so the reference's velocity has no jump - angles linearly,
        rotations by slerp. Joint space keeps every blended pose a pose of the skeleton: bodies blended one by one
        would shorten a limb mid-blend, a hand cut through the chord of its arc - the arm 29% short at mid-blend for a
        swing through 90 degrees, cos 45 = 0.71 of its length.
     3. The pose: forward kinematics down the tree by robot.zig's own joint motion (`robot.moveByJoint`), as the
        simulator poses its bodies.
     4. Its velocities: the coordinates' backward difference over the physics step just past - now against a step
        ago, `speed` clip frames back, over the step's seconds - carried down the tree as the simulator carries them:
        the tables' own rule at speed 1 (`Fleet.referenceStateInto`), so a clip played plain evaluates to its table
        row, and at another speed every velocity scales with it.
     5. What each reader takes of it: the servo's targets (the coordinates a physics step on: no kinematics needed),
        the policy's goal features (`robot.localBody`, the tables' rows' kind), the root's pose, the judgement's bodies
        and lowest points, the feet's contacts (the nearer motion's, by w).

  THE DRAWS (robot.zig's hashed draws at each world's numbers, so the device and the fleet draw the same, and the
     host's books make each one again, as the pushes' speeds are made again - `CountedDecision`):
        speed       each episode's at its reset, uniform in [1 - r, 1 + r] (`ReferenceProgram.speed_range`); each
                    blend's new motion its own
        blends      a Poisson process of `blend_rate` a second, made a decision at a time as the pushes' random
                    moments; the target clip uniform among the run's clips, its time uniform over the frames that leave
                    a horizon after the blend; `blend_seconds` long (0.3); its placement the target's root turned and
                    moved onto the reference's root where the blend begins, so the reference never jumps
        the end     (R3) a motion nearing its clip's end blends on into another: the reference never runs out

  THE READERS, and what each becomes:
        device      `reference_targets` (the servo, each physics step), `observe_reference` (the policy's goal),
                    `referenceFrameRow`'s readers - the judgement's bodies, the root target - `record_rows` (the clock
                    in the record), `begin_reset` and `reset_pose` (the clock's start), `advance_frames` (its step),
                    `curriculum_round` and `judge_episode` (a clip's end): one evaluation a world a decision, its bodies
                    kept for the observation and the judgement, the servo's coordinates at each physics step
        fleet       its characters' `frame` and `clips` become clocks: `referenceStateInto`, `driveOnce`, `observe`,
                    the judgement, the curriculum's bins
        learner     the records' clocks; a kernel `lat_reference_rows` evaluates each policy start's clock at every
                    step of its horizon - continued as it stands, no new blend imagined, as no new push is - and each
                    window's records at their own decisions, into a block of rows in the tables' layout, which
                    `lat_gather`, `lat_gather_policy_starts` and the planner's gather read where they read the tables;
                    the clips' coordinates and the tree's constants uploaded with the tables
        books       a record's moment carries its clock; `framesLeftAt` becomes the decisions of reference its motion
                    has left at its speed; a policy's start needs a whole horizon inside its motion
        judge       the clips' own, at speed 1, never blended (H1); the probe likewise

  THE STAGES, each proven before the next:
     R1  THE CLOCK AT ITS SPEED - TODAY. The clock and its evaluation with speeds alone: the device, the fleet, the
         records, the learner's evaluated rows, the books; the baked speed copies go (`ClipVariants.speed_change`),
         the runtime range comes (`ReferenceProgram.speed_range`). PASS: a plain clock is its table row to the bit
         (fleet, device, learner); the evaluation's coordinates against `dance.Clip.atSpeed`'s resampled frames; the
         twin's decisions the fleet's with speeds on; a run with a range of 0 the control, its numbers unmoved.
     R2  THE CUBIC BLENDS - TODAY, after R1. The blend in the clock and the evaluation, its draws and its placement.
         PASS: the reference continuous through a blend - its root never jumps, its velocities bounded; at w = 0 and 1
         the two motions themselves; the twin's decisions the fleet's through blends; a dry run whose log shows blends
         a character-minute near `blend_rate` x 60.
     R3  THE ENDLESS REFERENCE: a motion blends on before its clip ends; episodes end at a failure or the longest
         episode alone. More decisions of motion per episode, and no frame held at a clip's last.
     R4  THE BLENDS' CURRICULUM: the pose distance at a blend's start (the two motions' features apart) opened along
         the training's clock from the take-off and braked by the characters coming back, as the pushes' top is.
     R5  THE TRANSITION PROBE: each judged start blended into fixed targets at fixed pose distances; the tracking
         through and after each blend, and the falls - the probe's returns' measures for switches of pose.

  THE TESTS: the evaluation against the tables at every frame of a clip, plain (the bit); against `atSpeed` at
     speeds of 0.8 and 1.2 (to its interpolation's error); a blend's continuity sampled across its steps (the root's
     step and the velocities' bounded); the cubic's ends; the twin's decisions through a speed and a blend; the books'
     horizon at fractional times; the learner's evaluated rows against the fleet's references for the same clocks.

  THE RISKS: three implementations that must agree to the bit (one function, called by all three); the evaluation's
     cost (a walk down a tree of 25 bodies a world a decision - beside the physics' Newton solve, small); a flight
     phase at another speed is no longer ballistic (the baked copies had it too, at +-20%); a blend between poses
     no character can follow in 0.3 s (R4's curriculum); the books' horizons (a start's horizon must stay inside its
     motion, or the imagined goals hold at a clip's last frame).

  THE RECIPES: the push control's twin with the reference at runtime - a speed range of 0.2 and a blend every 3 s a
     character, 0.3 s long - beside the push control, once R2 has passed.
  E7 THE REFERENCE's SKIPS - E6's switch of pose, made with the tables as they are, for the fourth night (Simon, Nov 26:
     "Ok we will not have time to finish this new thing before the next night. [...] Now find something we can add to
     the test"). BUILT (turn 23): at random moments - a Poisson process, a decision at a time, as the pushes' - a
     character's reference jumps forward or back in its own clip by 0.1 to 0.4 s (`robot_track.ReferenceSkips`,
     `rbt.drawSkip`, the device's `skip_references`): an instant switch of pose the character must close on its own,
     where E6's blends will make the switch itself smooth. Integer frames, so every reader - the servo, the goal, the
     judgement, the records' rows, the books - reads the tables as now: nothing of the learner changes. The state is
     untouched, so no stretch of motion is cut; the world model sees the servo's targets jump, as it sees any
     reference move. Skips begin with the pushes (the take-off); a world pushed, watched after a push, graced or in an
     aftermath takes none; a skip that would move the reference's root by more than half the termination's root
     height is not given - the rule would take it for a fall. The log counts them (`reference_skips`) and their mean
     length. THE QUESTION it puts to the night: does a policy that has closed a skip every few seconds come back from
     bigger pushes (the probe's half-way speed), and at what cost in tracking - the first evidence for E6.

## 8. The order of the work

THE ORDER: each track's first proof before any track's second, the cheapest that can decide first, and the students
that ride along before anything that needs a slot of its own. Since the third night, its verdicts first: V9's
foundation everywhere, then the push runs, whose returns are the north star's measure (V12).

THE TURNS SO FAR: this plan (v5, turn 12); P0 built, its recipes dry (13 to 15); F1's student in the learner (16, 17);
the third night read, the recipes tweaked onto V9 (18); F1 in the trainer (19); the pushes from the take-off (20); the
way back under the distance (21); E6 planned (22); the reference's skips (23).

THE NEXT TURNS, TO THE FOURTH NIGHT (Simon, Nov 26: "We will start the next test in a few turns. We have time to
prepare more ambitious ideas and go farther in our plan"):
   1  F1 IN THE TRAINER - BUILT (turn 19): the student judged alone at every judgement, with the probe, into its own
      files (`student_judge.csv`, `student_recovery.csv`), every probe's lines carried across a resume; the riders in
      the control and its repeat. Left: the report's table of each student against its policy
   2  PUSHES FROM THE TAKE-OFF (V11) - BUILT (turn 20): no push of any kind until the training's recent rounds fail
      no oftener than once every `take_off_seconds` (`PushTop.beginAtTakeOff`), the top's line counted from there,
      the beginning saved with the run; the report's half-way speed by iteration (B154) and its returns at each run's
      newest probe - kept, returned, not returned, come back, the time, the action rate, the jerk
   3  RETURNS THE POLICY CAN LEARN (E5's first form, B149) - BUILT (turn 21): the rows of the policy's batch drawn
      inside returns learned under SuperTrack's distance, bounded far from the reference (a pseudo-Huber of the
      state's whole distance at `return_distance_scale`, 8), at `return_distance_weight` against the reward - the
      rest under the reward; their flags staged with the starts (`Start.inside_return`) and gathered for the loss
   4  J0 ON V9's WORLD MODEL: the SkipModel read from the normed form's last hidden layer, riding along, inert
   5  THE TROUBLE TEACHER UNDER PUSHES - BUILT (turn 24): the physics planners for the characters in most trouble on
      V9, their labels the policy's from the first iteration (the phases' second at once); the planners chosen among
      the characters still holding their reference, a lost one behind every other - the books drop every label after
      a loss (`robotgpu_host.troubleHoldingTheReference`)
   6  F2's FIRST FORM, RIDING ALONG (B145): the push teacher's student also learns the planners' whole actions at the
      label updates, by flow matching - the flow from plans beside the flow from the imagined trajectories
   7  P3: EfficientTDMPC through the trainer (two turns) - its own agent, planning through its own model, under the
      foundation's reward and action, pushed from its take-off - after the night: no time for it before
   8  THE NIGHT's ADDITION (Simon, Nov 26: "We start in 3 or 4 turns") - E7, THE REFERENCE's SKIPS, BUILT (turn 23);
      with it, the action rate inside returns (B164), BUILT, for the push runs' smoothness
   9  THE PACKAGE - BUILT (turns 24, 25): the push runs' recipes, the queue renumbered by importance; every run fits the
      night's buffers (`--layout`); the push runs' dry runs, pushed at once, finished; THE FULL GATE passed once two
      stale tests were brought up to date; the night's trainer for Windows, `fourth_night.zip`
AFTER THE FOURTH NIGHT: E6, the reference at runtime (section 7): R1a the clock and its evaluation, R1b the fleet and
the device, R1c the learner and the books, then R2's cubic blends, R3 to R5 after them - with E7's verdict in hand.
Then, by the fourth night's verdicts: P1's lane, F3, J7 and J1.

THE NEXT TWENTY TURNS (Simon, Nov 26: "What is the plan for the next 20 turns?"), two nights among them. The code that
needs no verdict while the night runs; the night's verdicts read first thing; each night's package after a gate.
  WHILE THE FOURTH NIGHT RUNS
     1  the report's table of each student against its policy (item 1's remainder: question 5 needs it); R1a begins -
        `robot.ReferenceClock` and `robot.referenceAt`, a plain clock its table row to the bit. BUILT (turn 26), with
        the fleet's half of R1b: `rbt.ReferencePlayhead` and the reference between two frames - see the journal
     2  R1b: the fleet and the device on clocks, the speed range at runtime, the baked speed copies gone. BUILT
        (turns 26 to 28): the baked copies went with R1c
     3  R1c: the records' clocks and the learner's evaluated rows (`lat_reference_rows`), the books at fractional times.
        BUILT (turn 28): the records' playheads, the gathers between two rows, the books at the fastest speed; the
        model's planner refuses a speed range (B190)
  THE FOURTH NIGHT READ
     4  the report and its seven questions; V13 - what of 02 to 05 joins the foundation; the plan around the verdicts.
        DONE (turn 36): section 9's fourth night, V13 to V16, B204 to B215 - and the order below is replaced by
        THE FIFTH RUN's (after this list)
     5  R1 proven: a range of 0 the control to the bit, the twin the fleet with speeds; its dry run; the tutorial.
        DONE (turns 28, 29)
  TO THE FIFTH NIGHT
     6  R2a: the cubic blend in the clock and the evaluation, its draws and its placement. BUILT (turn 29) as
        robot.zig's vocabulary - the placement, the cubic, the blend joint by joint with its velocities, the draws
     7  R2b: the blends through the device, the fleet and the learner - continuous, the twin the fleet's, counted.
        R2b BUILT (turns 30 to 32, root motion among them), R2c BUILT (turn 33), R2d1 BUILT (turn 34: the records'
        clock), R2d2 BUILT (turn 35: the learner reads the blend). Split: R2b the fleet's (its motions, the draws at a
        decision, the readers, the records' clock); R2c the device's (its worlds' motions, the readers' kernels, the
        twin against the fleet through blends); R2d the
        learner's - R2d1 the records' clock, R2d2 the blends read in the gathers (the clocks' kernel, the bodies'
        kernel, the readers), R2d3 the books and the check against the fleet; R2e the recipes, the log's counts, a
        dry run
     8  the strongest verdict's next link: the teacher won (03) - F2's first form and the replan at the push (B182);
        the skips won (04) - the blends first in the fifth night; the exploration won (05) - opened along its line
        (B184)
     9  J0 riding along on V9's world model, inert (item 4)
    10  the fifth night's recipes: V13, its twin with the reference at runtime (a speed range of 0.2, a blend every 3 s,
        0.3 s long), the verdicts' runs; their dry runs
    11  THE FULL GATE; the package
  AFTER THE FIFTH NIGHT
    12  the fifth night read
    13  R3: the endless reference
    14  R4: the blends' curriculum, opened from the take-off and braked
    15  R5: the transition probe
    16  the merge's next link, by both nights: P1's lane (the model as the search's simulator) or F3 (the flow as its
        prior)
    17  F4: the flow acting, earned on a lane - if F0's or F1's student held its policy's tracking and returns
    18  the sixth night's recipes and dry runs; the gate; the package
    19  the sixth night read
    20  P3, EfficientTDMPC through the trainer (its first of three turns) - or whichever link the nights put first
  EVERY TURN: the code shown, the tutorial kept with it, the brainstorm into section 16; a gate every five to ten turns.

THE FIFTH RUN, THIRTY HOURS (Simon, Nov 27: "The next run will be 30 hours. We want 5 runs of 6 hours each, to try the
new ideas. We will need to think about how to score adequately our new ideas because the goal is smooth and fluid
return from large perturbation and random reference blends"). ITS QUESTION (Simon, Nov 27: "Our main goal is to find
a way to prove that flows and plans, combined in a clever way, will help discovering ways to getup and walk back to
the reference. Plans will be good at discovering various ways to start walking back, and the flow should be able to
learn from these plans without collapsing to the average"). Five runs of six hours: V17's control, then the proof's
links added one at a time, every run scored by V14 and V18.

  WHY THE FOURTH NIGHT's PLANS AND STUDENTS GAVE NOTHING - each reason a part of the fifth run:
    1 THE OBJECTIVE SAW NO WAY BACK. The candidates scored SuperMimic's reward over their horizon, less a fall's cost.
      A metre from the reference every term of the reward is saturated: the candidates score alike, the weights are
      flat, and the plan is the draws' mean - the policy's own answer. The fall's cost kept characters up (it sees
      the horizon's half second ahead); nothing in the score said where back is. THE PART: Geno's limits as a
      potential (B219).
    2 THE MEAN WAS FOLLOWED, AND TAUGHT. A plan was MPPI's weighted mean - an action sequence no candidate lived - and
      the labels taught the policy that mean again. Where the candidates that came back split (a step left, a step
      right), the mean is the stumble between them. THE PARTS: the plan followed is the best candidate lived (B221);
      the flow learns the favoured candidates themselves (B218).
    3 THE DRAWS WERE NARROW: 1.5 spreads a knot about the policy (0.09 rad) find the policy's own way, varied - not a
      second way. THE PART: a return's first replan drawn wide (B220).
    4 THE PLANNERS WENT TO THE WRONG CHARACTERS: chosen among those still holding their reference, a lost one behind
      every other - those whose way back mattered least. THE PART: the planners for the characters in a return's
      first 1.5 s, the farthest first (B226).
    5 THE CANDIDATES WERE IN THE WORLD MODEL's BATCHES (a quarter of them, `candidate_batch_share`): its loss three
      times the push control's. THE PART: the share 0 - the candidates teach the flow, not the model.
    6 THE STUDENTS NEVER ACTED (B212, read): they learned the pose and not the balance. At iteration 1,000 the
      control's repeat's student held its joints within 3.2 degrees of the reference - the policy's own 3.5 - while
      its bodies drifted 16 cm against the policy's 1.7, and it fell every 2.6 s, sooner than the servo with no action
      at all (3.4 s). Its updates ran: FlowDPG's gradient fell from 5.7e-7 to 1.7e-7 over the run; the zero columns are
      teacher 2's and 3's, which a FlowDPG student never writes. A student that never acts learns only the states its
      teacher visits; acting, its own small errors take it where it never learned, and they compound - behaviour
      cloning's covariate shift (Ross, Gordon, Bagnell 2011), worst where the action is a balance's small correction.
      THE PART: the flow acts on a lane of its own, taught where it goes (B236) - unless B212's check finds the judge
      reading the student wrong.

  THE PROOF, IN FOUR LINKS - each a claim, its measure, and the comparison that isolates it:
    L1 THE PLANS FIND WAYS BACK. From starts inside returns - pushed, fallen, drifted - the physics' planners under the
       return's potential get up and walk back more often than the policy does from the same kinds of starts: their
       characters' shares of V18's get-ups and walk-backs and of V14's fluid returns, against the control's.
    L2 THE WAYS SPLIT. At a share of those replans the favoured candidates' first knots fall in two clusters (B227):
       there are several ways back, and a Gaussian holds only their mean. If no replan splits, L3 has nothing to show,
       and the draws are widened before anything else (B220).
    L3 THE FLOW KEEPS THEM. The flow taught the favoured candidates, acting with its noise held (B223), comes back at
       0.8 or more of the planners' own shares and above (a) ITS OWN MEAN - the same weights sampled in one Euler
       step, which lands on the mean of its modes exactly (B217) - and (b) THE GAUSSIAN TAUGHT THE SAME CANDIDATES (the
       third run). Its samples split where the plans did (B227's coverage).
    L4 THE LOOP COMPOUNDS. With half of every replan's candidates the flow's own (B222), the planners' shares and their
       splits rise as the flow learns, above L1's at the same budget: the flow proposes the ways back it knows, the
       physics chooses among them and finds more about them, and the flow learns what was chosen.

  THE THEORY UNDER THE LINKS:
    - MPPI's weights define the distribution it improves toward, q*(a) proportional to q(a) exp(S(a) / lambda): the
      draws' distribution q tilted by the score S. Its plan is the mean of q*. A flow fitted by flow matching to
      samples of q* - the candidates drawn in proportion to their weights, or the favoured quarter (CEM's elites, the
      tilt made a threshold) - learns q* itself: flow matching's fixed point is the velocity field that carries its
      noise onto the samples' distribution, every mode of it.
    - The same flow knows the mean. At t = 0 the path's point is the noise x0, independent of the target a, so the
      best velocity there is E[a | c] - x0, and one Euler step from any noise lands on E[a | c]: the Gaussian's answer,
      read from the flow's own weights. The gap between the flow's K steps and its one is what the average costs.
    - The loop is MPO's (Abdolmaleki et al. 2018) with the physics as its critic. With the flow as the proposal q_k,
      the favoured candidates sample q_k exp(S / lambda); the flow's fit is the M-step - mass-covering, so no mode of
      it is averaged - and by induction q_k is q_0 exp(the sum of the S_j / lambda), normalised: a policy iteration
      whose every step the elite share bounds. Expert iteration's loop (Anthony et al. 2017), AlphaZero's: a search
      as the improvement, a network as its memory.
    - A potential's shaping gamma Phi(s') - Phi(s) changes no optimal policy (Ng, Harada, Russell 1999), and summed
      over a horizon of H decisions it telescopes to gamma^H Phi(s_H) - Phi(s_0): a terminal value. A short horizon
      given Phi sees which way is closer and higher where the reward is saturated.
    - Two candidates that came back, averaged, were never lived, and in contacts the score is not smooth between
      them. The best candidate's actions, from the same state through deterministic physics, live exactly its
      trajectory: the plan followed is known to come back over the horizon it was scored on.

  THE MEASURES (V14's, and V18's):
    GET UP      from FALLEN starts - the get-up clip's lying frames under a standing reference - the head back to 0.8
                of the reference's height, held 0.5 s, within 6 s: the share and the median time
    WALK BACK   from DRIFTED starts - the reference's own pose placed 1, 2 and 3 m away, in four directions - the place
                back (the root within 0.5 m, held 0.5 s) within 6 s: the share, the median time, the root's path over
                the straight line
    THE PUSHES  V14's: stayed up, the pose back, the place back, fluid; the fluid speed and the up speed
    THE MODES   each round, over the planners' replans: the share whose favoured first knots split (B227), and the
                share of those where the flow's sixteen samples at the same condition split too (the coverage)
    THE AVERAGE's COST  every judgement and probe of the flow made twice - with its noise held, and in one Euler step

  THE RUNS, in the queue's order:
    01 THE CONTROL (V17)       V13 with the root target (V20), the return lane (B226: a fifth of the episodes begin
                               inside a return, fallen or drifted, beside the pushes; every return live to a deadline
                               of 6 s); the starts inside
                               drifts under the bounded distance (B204); the flow copying the policy on the ring's real
                               states (B237) and acting on a lane of its own, a sixteenth of the characters (B236).
                               What the policy, and a flow that copies it, reach without plans
    02 THE PLANS AND THE FLOW  01 with the physics' planners for the characters in a return's first 1.5 s (16 at a
                               time), scored by the reward and Geno's limits as a potential (B219), drawn wide at a
                               return's first replan (B220), each following its best candidate lived (B221), none of
                               their candidates in the world model's batches; the flow learning their favoured
                               candidates' records (B218) beside its copy (B233), its lane's returns planned from and
                               labelled, never followed (F2's DAgger). The policy taught nothing by them. L1, L2, L3a
    03 THE GAUSSIAN TAUGHT     02 with the policy also taught the flow's own batch of favoured records (labels at a
                               tenth of its updates): the Gaussian and the flow on one set of plans. L3b
    04 THE LOOP                02 with half of every replan's candidates the flow acting in their worlds, each with its
                               noise held over the lookahead (B222). L4
    05 THE MERGE               04 with the policy taught the flow's held mode at the returns' states (B232): the
                               Gaussian given one way back the flow keeps, never the plans' mean - the chain whole
  Each judged at 500, 1,000, 2,000, 3,000 and 4,000 iterations and at its end - V14's probe, its pushes four to a start
  (B210); the fallen and drifted probes (V18); the blends' probe - the policy and the flow alike, the flow twice.
  Compared at equal iterations and at equal minutes: 01's rounds are the quickest.

  THE QUESTIONS: (1) without plans, does the policy get up and walk back, and does a flow that acts hold the policy it
  copies (01; B212's verdict)? (2) do the planners find ways back the policy does not, and do the ways split (02
  against 01: L1, L2)? (3) does the flow keep them - against its own mean, and against 01's flow (02: L3a)? (4) does the
  Gaussian average them away (03 against 02: L3b)? (5) does the loop compound (04 against 02: L4)? (6) does the
  Gaussian learn more from the flow's mode than from the plans themselves (05 against 03)?

  THE BUDGET: the planners' lookaheads at most double a round - 4 s a round, 5,400 iterations in six hours. The first
  draft: 16 planners at a time, 32 candidates, 24 decisions ahead (0.8 s) in 4 knots, one round, a replan every 4
  decisions over a return's first 1.5 s - while any planner plans, 2 x 24 / 4 = 12 lookahead physics steps a decision.
  The dry runs judge it: past 4 s a round, the replan interval doubles, then the horizon shortens to 16. The fourth
  night's search took 21 s a round, at 32 planners of 64 candidates over 16 decisions, 3 rounds and a replan every 2
  (48 steps a decision); its training rounds 2 s.

  THE TURNS TO IT: the run book (section R) holds the ten from 43 - each its build, its check and what it must pass -
  and the cut order. DONE before them:
    37  the plan refocused on the proof: its links, its parts, the runs; B212 read; B216 to B241
    38  R2d3, and V19 - the policy's goal a decision ahead, the fault the check found
    39  B212's check (`resident.StudentGaps`) and the copy at the real starts (B237)
    40  the flow's lane (B236, B223; `FlowSettings.lane_share`, `LatentKit.studentLaneOnRows`)
    41  the probe corrected (V15, B210, B158): kept at the watch's end, every loss resolved or unresolved, FELL beside
        LOST (`Fleet.fallen`), four directions against the heading (`PushDirection`, `Task.rest_facing`), the
        take-off over a window each character lived through
    42  InstantTrack v1.4 read against the foundation (section 3); V20 to V22; B256 to B264; the run book
    43  the returns' probe (`track.probeReturns`, `returns.csv`), the fallen and drifted starts, the root target on
        (V20); V22 as built; B265 to B270
  LEFT FOR AFTER IT: B205 (the reference meeting the character - the opposite answer to walking back to it), B206,
  B207, B211, B213, B214, B215, B224, B225, B229, B234, B235, B238 to B241; R3 to R5; J0; P3.
  THE FIRST DRAFT OF THE FIFTH RUN (turn 36), replaced: V13; the way back from a drift (B204, now inside the control);
  the return's horizon (B214); the reference meeting the character (B205); the first two merged.

THE MERGE (Simon, Nov 26: "New ideas are flow, plan, skip. We need to find the best way of merging these ideas").
Each idea where it is strongest, by how far the character is from its reference:
  NEAR THE REFERENCE - the Gaussian policy under SuperMimic's reward, pathwise through the one-step world model: the
    third night's 02 tracks to 2.3 cm. Nothing else need act there.
  OFF IT, ON ITS FEET (a push of 1 to 2 m/s) - the way back takes a second or more, past the policy's 0.67 s. THE
    SKIP MODEL reaches there in a few jumps (J0 first: is a jump the more accurate?); THE PLANNER searches through it
    for the characters in trouble - through the physics (P0) where the model cannot be trusted, just after a push and
    in contacts - and its plans teach the policy (labels, DAgger).
  DOWN, OR FALLING (3 to 5 m/s) - several ways back: a step left or right, a catch, a fall and a get-up. THE FLOW holds
    them where the Gaussian would average them into none: it learns the plans' weighted candidates (F2) and the
    imagined trajectories' improved actions (F1), seeds the planner with its modes (F3), and acts there once it has
    earned it (F4) while the Gaussian keeps the tracking.
  Each link proven alone first: the fourth night asks five questions of them, and the fifth joins those that pass.
  SINCE THE FOURTH NIGHT (V17): the second and third rows are one chain, and the fifth run tests it link by link -
  the planners through the physics for the characters in returns, seeing the way back through Geno's limits as a
  potential; the flow learning their favoured candidates, acting on its own lane, and proposing candidates back to
  them; the Gaussian given the flow's mode, never the plans' mean. The skip model waits on J0.

THE FOURTH NIGHT, DRAFTED (Simon, Nov 26: "test as many new ideas as possible, and continue tweaking what we know
works"; "The next night is actually 15 hours. We can do 2 hour runs to see if a second hour helps us survive bigger
pushes"). Every run on V9's foundation; the probe at 1, 2, 3, 4 and 5 m/s, its returns followed 5 s and counted once
the reference is held 0.5 s (V12) - the probe's own 0.13 s counted bodies passing through the reference's band (the
control's dry run: returns in 0.13 s at 4 and 5 m/s). The control and the push runs train to iteration 3,000, about
two hours, judged at the tables' rows and then every 1,000: each says what its second hour adds at the bigger pushes.
  THE QUEUE IN THE ORDER OF IMPORTANCE (turn 24): the two-hour runs first, the search's next, the tweaks last - if the
  night runs long, the tweaks are the runs cut short.
    01 the control            3,000; F1's student (alpha 0.1) riding along
    02 the push control       3,000; pushes from the take-off (20 s), 0.5 m/s opening to 5 over an hour and a half
                              and braked at 0.6 come back; returns live (an aftermath of 2 s, a return held 0.5 s),
                              their windows under the distance; F1's student riding along, where the ways back split
    03 the push teacher       3,000; 02 with the physics planners for the 8 characters in most trouble still holding
                              their reference, their labels a tenth of the policy's updates from the first iteration
    04 the push control, skipping  3,000; 02 with the reference's skips (E7), one every 4 s a character, 0.1 to 0.4 s,
                              half of them back, from the take-off - pose switches beside the pushes
    05 the push exploration   3,000; 02 with the exploration grown by trouble (E2) from the take-off, a gain of 1
    06 P0, point 3            20 minutes: the search's ceiling on V9's action
    07 P0, point 3 pushed     20 minutes: the planners alone under pushes from the first minute, the brake opening the
                              top while they come back - the search's ways back, and the speed they reach
    08 the horizon 26         1,000; the first tweak: without the critic the horizon is all the policy sees
    09 the imagined noise off 1,000; B148: the imagined noise's own share under the filter
    10 the control's repeat   1,000; seed 2; F0's student (alpha 0) riding along
  The push runs but 02 leave the student out: it writes nothing the training reads, and its judgements cost half an
  hour over a run of 3,000 (B157). F2's first form (item 6) is not built: 03's student would learn at no label update.
  THE QUESTIONS: (1) does the foundation learn to come back, pushed from its take-off with returns live (02), and
  does its second hour reach bigger pushes - with pushes (02) and without (01)? (2) does the physics' search find ways
  back the policy does not (07), and (3) do its plans teach them to the policy (03 against 02)? (4) is a jump more
  accurate than the chain, near the reference and in falls (J0, not built: after the night)? (5) can a flow hold the
  policy, and improve on it from the imagined trajectories (F0 in 10, F1 in 01) - on the ways back too (F1 in 02)?
  (6) does switching pose make returns from pushes reach further (04 against 02)? (7) are the ways back found sooner
  where the exploration grows with trouble (05 against 02)?
  TIME: five runs of 3,000 iterations - about 2.4 hours for 01 and 02, whose students are judged seven times at about
  4 minutes each, 2 for 04 and 05, 2.1 for 03 with its replans - two of 20 minutes, three of 1,000 iterations (40
  minutes, and an hour for 10 with its student): about 14 hours, and the dry runs' half hour, of the night's 15.

## 9. What the nights found

THE BAR - BlinkMimic's logs, its seed 0 (seeds 1 and 2 close at every row). Our iteration is its iteration in records
and in the world model's updates (C1): log.csv's `world_updates` over the recipe's.
     iteration  records  W loss  W at step 8  survival  episode  falls  eval return (clips failing)
        100      1.3 M     0.75       1.51       0.64     1.0 s    91%       0.003 (40)
        200      2.3 M     0.41       0.76       0.91     4.2 s    84%       0.004 (40)
        300      3.3 M     0.33       0.60       0.96     9.0 s     6%       0.004 (40)
        500      5.4 M     0.28       0.48       0.99     9.6 s     4%       0.56  (16)
      1,000     10.5 M     0.16       0.28       1.00     9.2 s     6%       0.77   (6)
      1,300     13.6 M     0.15       0.27       1.00     9.6 s     6%       0.83   (1)
  The world model's losses are in its units: comparable in kind, not to the digit (our state is the bodies', its the
  root's and the joints'). Survival is the imagined survival after the horizon; falls the share of the training
  episodes' ends that are terminations. THE MILESTONES: by iteration 300 falls under a tenth and survival over 0.95;
  by 500 the judge's normalised return over 0.5; SUCCESS by about 1,500. A BAR, NOT A LAW: missing it by twice the
  iterations says the foundation is not yet SuperMimic's; missing it by a fifth says little.

THE FIRST CHECK (Nov 23, v4's 5.1): PASSED. S1-S3 under SuperTrack's objective: the world model under the bar's rows
  (0.61 and 0.28 at iterations 100 and 200 against 0.75 and 0.41), about six times better than the three hours' form
  at equal updates; the policy below the servo from iteration 10 to 90, then twice it at 200 - judged 3.48 and
  4.04 s against the servo's 2.25 s, the first learned policies to beat it.

THE FIRST NIGHT (Nov 24, v4's 5.8): seven runs to iteration 1,500 under SuperTrack's objective.
  - THE FOUNDATION WORKS: 0.99 of the clips tracked at 2.5 cm, every whole clip ended; one failure a round from
    iteration 750 on (of 10,240 decisions).
  - XMimic's boost of 4 holds: without it the policy learns slower.
  - THE LOOKAHEADS help early and cost later: their candidates, 0.3 rad of noise a knot about the servo, left the
    characters' states (the world model's loss on them 70 times its loss on the characters').
  - THE WHOLE-ACTION TEACHER stops once the policy passes the servo; its labels alone made the policy worse than it.
  - THE FLOW ACTOR COLLAPSED (02, 05): acting on every character as the policy's average plus its correction, the
    characters failed within 0.7 s from the first quarter to the last.

THE SECOND NIGHT (Nov 25, v4's 5.13): twelve of sixteen runs to iteration 1,000; a round took 3.15 s, not 2.08.
  - THE REWARD LEARNS TWICE AS FAST (03): half the failures in every bin, tighter tracking (A2).
  - THE FILTER, BOTH WAYS (07, 08): without it the world model's loss ends 4 to 6 times higher and the policy learns
    slower; but pushed, the unfiltered policies stay up - the reward's survives 33 of 33 pushes of 1 m/s, the
    filtered control 20 and 15 of 32. Its gain's two causes - smoother actions, smaller and correlated noise - are
    parted on the third night (A4, E1).
  - THE PLANS AROUND THE POLICY DO NOT HELP (04, 05, 06): inside the seeds' spread, a plan's advantage near -0.14
    from iteration 250. THE GATE: the model's answer to an action 0.91 of the physics' in direction after a step,
    0.81 to 0.85 in length.
  - THE FLOW STILL BREAKS THE POLICY (12): 4,876 failures in the last bin against 302; 1 of 32 pushes survived.
  - Nothing from the world model's other questions: its bound stays (XMimic's); the lone start goes.
  - THE JUDGE SATURATES BY ITERATION 500: one or two failures in 64 starts. The training's own failures read the runs.
  - The device waits on its dispatches (6,189 a round in 53 submissions), not on arithmetic.
THE REPORT's BAR ON THE SECOND NIGHT (v4's 5.4): the world model under the bar at every row (0.16 at 300 against
  0.33); the falls above it (0.126 a second against 0.034, B113); the judge's return above it.

THE THIRD NIGHT (Nov 25 - 26, v4's 5.15): twelve runs to iteration 1,000, 31 to 42 minutes each, 7.6 hours in all,
  and a profile. Every run the foundation - SuperMimic's whole objective on XMimic's action: no filter, the imagined
  actions without noise, the reward's critic past the horizon - with one change. THE TAKE-OFF below is the first
  iteration whose last 50 iterations' training fails less than once every 5, 20 and 100 s.
     run                      take-off 5/20/100 s   training's last bin   body cm  rotation  joints  1 / 2 / 3 m/s
     01 the control             480 /  791 /  -           84 s              9.2    17.2      17.4    25/32  4/33  1/33
     02 the second night's      147 /  301 / 496         322 s              2.3     3.8       3.9    25/33  2/33  0/33
     03 the filter              288 /  383 / 642         406 s              6.0    13.7      14.4    30/33  7/33  0/33
     04 the critic off          193 /  367 / 743         169 s              3.6     5.9       4.5    29/33  7/33  0/33
     05 the control's repeat    533 /  685 /  -           72 s             10.9    24.2      18.4    26/32  6/32  0/32
     07 the noise filtered      298 /  416 / 762         166 s              7.4    16.8      16.4    32/33  7/33  0/33
     08 the noise small         543 /   -  /  -            6 s             16.8    32.1      19.5    14/29  5/31  0/32
     11 the horizon 26          331 /  419 / 797         103 s              9.2    18.2      16.6    32/33  6/33  0/33
     06 pushes, 09 the imagined noise, 10 the horizon 10, 12 the exploration doubled: never took off (1 to 2 s)
  The errors at iteration 1,000 over every judged start (rotation the root mean square, the joints the mean, degrees);
  the pushes the probe's survivals at 1,000.
  - THE SECOND NIGHT's RUN 3 IS THE BEST, BY FAR (02: the filter at 0.25 and 0.5, the imagined actions at the
    collection's noise, no critic). It learns from the first bin - its training's time to failure 2.4, 5.9, 15, 56,
    153, 208 and 322 s bin by bin, against the control's 0.9, 0.9, 1.6, 4.1, 5.8, 25 and 84 - and at iteration 500,
    in 18 minutes, fails once in 64 judged starts. At 1,000: no failure, every clip whole, 2.3 cm, the normalised
    return 0.97 (the bar's 0.77). The second night found it too: it repeats across nights. THE NEW FOUNDATION (V9).
  - THE CRITIC SLOWS AND BLURS THE LEARNING (04 against 01): without it the take-off at 193 against 480, the last bin
    twice as long between failures, and the tracking 2.5 to 4 times tighter - the joints 4.5 deg against 17. With it the
    policy's gradient is 2.6 to 9 times longer (5.5 against 2.1 in the first bin, 3.1 against 0.6 in the last; 03
    against 02, 5.6 against 0.6), always above the norm clip of 1: every update cut to its direction, which the critic's
    term sets. Its one gain is a few more 1 m/s pushes survived (30 to 32 of 33 in 03, 07 and 11 against 25 to 29
    without); none at 3 m/s either way. B99 predicted the opposite. THE CRITIC LEAVES THE FOUNDATION (V10); back only
    with its share of the gradient bounded (B147).
  - THE HORIZON, UNDER THE CRITIC (10, 11): 10 decisions never take off - the shorter the horizon, the more the
    critic's term weighs - and 26 takes off at 331 against 480 and ends above the control (103 s against 84). Without
    the critic the horizon is all the policy sees: 26 is the fourth night's first tweak.
  - THE FILTER HELPS ON THIS FOUNDATION (03): the take-off at 288, the last bin 406 s, 6.0 cm, the policy's gradient
    2 to 3 times shorter after the first bin; and pushed it does better, not worse (30 of 33 at 1 m/s, 7 of 33 at 2,
    against 25 of 32 and 4 of 33). The second night's cost does not repeat.
  - THE NOISE, PARTED (07, 08, 12): the filter's noise without the filter's delay (07) learns nearly as the filter
    does and survives the most 1 m/s pushes (32 of 33); the same spread white (08) stalls, its last bin worse than the
    one before; twice the white noise (12) never takes off. The filter's gain is its noise's correlation first, its
    delay second (E1).
  - THE IMAGINED NOISE WITHOUT THE FILTER NEVER TAKES OFF (09): its policy's gradient explodes (234 in the bin 700 to
    900). Under the filter (02) the same noise is a quarter of itself in the applied action, and learns best. Its own
    share in 02 is not parted yet (B148).
  - PUSHES FROM THE FIRST MINUTE STOP THE LEARNING (06): the brake held the top at 0.58 m/s all run, 6 to 22% of the
    watched pushes came back, and the training never left the servo's level - a push lands on a policy that cannot
    yet stand. The pushes start from the take-off (V11).
  - THE PROBE: every policy that learned survives most pushes of 1 m/s, few of 2 and none of 3 (the control 1 of 33).
    No policy learned with pushes, and the probe did not follow returns: the north star is not yet measured (V12).
  - THE REPEAT (05): judged 39 s against the control's 158 - at iteration 1,000 the judge sits in the control's steep
    rise. The take-off and the training's bins part the runs where the judge cannot.
  - THE DEVICE (the profile): a round 2.1 s - 1.8 at a horizon of 10, 2.4 at 26; the physics' Newton solve 22% of the
    device's time, the networks' dense layers 40%; the world model's gradient clipped at every update.
  - FOUND READING IT: J0 cannot ride along as planned - the SkipModel reads the tanh form's second layer, and the
    foundation's world model is the normed form, which the lab refuses it with.

THE FOURTH NIGHT (Nov 26 - 27, read Nov 27): ten runs in 13.1 hours on the 5070 - five of 3,000 iterations (1.8 to 2.3
  hours), two of the search (20 minutes), three of 1,000 (38 to 51 minutes) - and a profile. Every run V9's foundation
  with one change. A round 2.0 s, 2.5 with a student riding along; a judgement and its probe 65 s, 215 with a student.
  THE PROBE CORRECTED - its numbers below are not the report's (V15): the report dropped every pushed start that kept
  its reference through the 3 s watch but whose clip ended in the 5 s follow after it - 17 of 33 starts at 1 m/s for
  the push runs - so its "came back" read 45 to 48% where the pushes kept were 97 to 100%. Came back, corrected: the
  pushes made less the losses, and the returns, over the pushes made (`scratch/t21/probe.py` on `recovery.csv`):
     run (iteration)              1 m/s  2 m/s  3 m/s  4-5 m/s   training's last bin   falls at the top (4.1-5 m/s)
     01 the control (3,000)         61%     3%     0%     0%          2,008 s                     -
     02 the push control (3,000)    97%    79%     6%     0%             42 s                   17%
     03 the push teacher (3,000)   100%    67%     6%     0%             33 s                   22%
     04 skipping (3,000)           100%    79%     9%     0%             35 s                   19%
     05 exploration (3,000)        100%    76%    12%     0%             36 s                   20%
     01 the control (1,000)         58%     9%     0%     0%            263 s                     -
     10 its repeat (1,000)          76%     9%     3%     0%            259 s                     -
     08 the horizon 26 (1,000)      79%     9%     0%     0%            348 s                     -
     09 imagined noise off (1,000)  79%    27%     0%     0%             73 s                     -
  The last column is the training's own watched pushes, the top fifth of the open range: the share whose watch ended
  in a fall not returned from (by SuperMimic's fall, the training's rule), over the last 500 iterations - 10,300
  pushes a run.
  - THE PUSHES WERE GIVEN FROM THE FIRST ROUND (a bug, V11's take-off read at iteration 0: a first round of no failure,
    341 s of character-time over "at least one" failure, passed the bar of 20 s). The push runs trained pushed from
    the warm-up - and learned: judged 511 s (no failure in 60 starts) by iteration 500 to 1,000, every clip whole, the
    bodies within 2.3 to 2.6 cm, the root 6 to 8 cm off against the control's 4.6. THE THIRD NIGHT's 06 DOES NOT
    REPEAT ON V9: pushed from the first round with the brake, the foundation learns; it costs the first 300 iterations
    (judged 5 to 15 s at 200 and 300 against the control's 10 to 27) and nothing at the end.
  - THE FOUNDATION LEARNS TO COME BACK (question 1): 97 to 100% of the 1 m/s pushes kept and 67 to 79% of the 2 m/s
    come back after 3,000 iterations, against the control's 61% and 3%. THE SECOND HOUR ADDS LITTLE AT THE BIG PUSHES:
    from iteration 1,000 to 3,000 the 2 m/s pushes went from 52-67% to 67-79%, and the 3 m/s stayed at 3-12% - one
    to four of 33. The wall stands between 2 and 3 m/s.
  - THE TWO RULES (V15): THE TRAINING's PUSHES AT 4.1 TO 5 m/s FELL ONLY 17 TO 22% OF THE TIME - by SuperMimic's fall,
    its rule - where the probe's pushes of 4 and 5 m/s came back from none. The probe's loss is Geno's own limits:
    the root a metre from the reference's, a quarter turn, the head 25 cm low. A push of 4 m/s carries the root past
    a metre in a few tenths of a second. THE POLICIES STAY UP WHEN SHOVED HARD, AND NEVER WALK BACK: no gradient
    points back to a reference a metre away - the reward's terms are saturated there - and the distance's pull is
    learned only inside returns, which begin at a fall, not at a drift (B149, B204).
  - THE TRAINING's FALLS UNDER PUSHES ARE THE GET-UP's: at the end every 12 to 17 s on the get-up, 40 to 51 on the
    dance, 69 to 118 on the walk and 100 to 140 on the run (02 to 05) - a push on a body near the floor (B211).
  - THE SEARCH's CEILING IS LOW (06, 07; question 2): the physics' planners acting for 32 characters fell every 6.0 s
    unpushed and every 3.8 s pushed (the top to 2.6 m/s), 14 of 48 watched pushes come back; 21 s a round. A learned
    policy falls every 2,000 s unpushed. P0 pauses (V16).
  - THE TEACHER TEACHES NOTHING (03 against 02; question 3): the same probe within a push or two, its training's time
    to failure a quarter shorter, the world model's loss three times 02's (0.29 against 0.10) - the planners'
    candidates in its windows. It goes (V16).
  - THE SKIPS GIVE NOTHING (04 against 02; question 6): the probe the same, the training a little longer between
    failures in the middle bins (47 to 54 s against 40 to 42). Off (V16).
  - THE EXPLORATION GROWN BY TROUBLE (05 against 02; question 7): 12% at 3 m/s against 6% - four of 33 against two -
    and the bins from 1,000 to 1,800 a third to a half longer between failures: inside the noise, leaning its way.
  - THE STUDENTS NEVER LEARNED (01, 02, 10; question 5): judged alone they fell in 47 to 56 of 60 starts at every
    judgement from iteration 100 to 3,000, and came back from no push. Their loss columns are zero through every run
    (`distillation_loss`, the flow's weight gradients): the students' updates may never have run (B212). The flow
    pauses until B212 says which.
    READ AGAIN (turn 37): THEY LEARNED THE POSE AND NOT THE BALANCE. Their updates ran - 10's FlowDPG gradient
    (`flow_dpg_gradient_rms`) fell from 5.7e-7 at iteration 86 to 1.7e-7 at 1,000; the zero columns are teacher 2's
    and 3's and the shared update's, which a FlowDPG student never writes. Its joints came from 7.0 degrees off the
    reference at iteration 100 to 3.2 at 1,000 - the policy's own 3.5 - while its bodies stayed 14 to 17 cm off (the
    policy's 1.7) and it fell every 2.6 s on the dance, sooner than the servo alone (3.4 s: 1,957 steps watched on
    the 20 starts against the student's 1,413). 02's student the same at 3,000 (3.1 degrees, a fall every 3.3 s). A
    copy that never acts, failing where its own errors take it (V17, B236) - or a judge that reads it wrong: B212's
    check, the student's action at the policy's own states, says which.
  - THE HORIZON 26 (08): its training's time to failure 1.25 to 1.9 times the control's from iteration 200 to 1,000
    - at the edge of the repeat's own gap (10 against 01: up to 1.5) - its probe at 1,000 the repeat's. A lean, not a
    verdict; and without the critic the horizon is all the policy sees of a return (B166).
  - THE IMAGINED NOISE IS NEEDED (09; B148): without it the last bin 73 s against 263, three of 60 judged starts lost
    at 1,000 and the get-up's whole clip failed. It stays.
  - THE JUDGE SAYS NOTHING MORE: every learning run judged 511 s (no failure) from iteration 500 or 1,000. Its errors
    still read: the root 4.6 cm off for the control, 6.1 to 8.1 for the push runs; the joints 3.4 deg against 3.5 to
    3.9; the feet's contacts agreeing 0.79 to 0.80, their slip 12.5 to 13.5 cm/s against the reference's 12.7.
  - THE RETURNS' MOTION (the probe's few returns at 2 m/s): 2.4 to 2.7 s, the action changing 0.63 to 0.75 a second,
    the root's jerk 260 to 370 m/s^3 - no baseline to read them against: the mocap's own jerk is not measured (V14).
  - THE DEVICE (the profile): the Newton solve 33% of the device's time, the dense layers 31%.

## 10. In force

THE PRINCIPLES (v3's P1-P8): follow MuJoCo Warp closely; understandability - one descriptive vocabulary, the code read
like a course; one definition of the arithmetic - a kernel calls the CPU's own function, moved to robot.zig where both
need it; deterministic by construction - no float atomics in state, draws by counter; web and native both
first-class; agnostic to measurement; each component checked before the next; the diagnostics built with the
components.

NO OLD BEHAVIOUR (Simon, Nov 21: "we never need backward compatibility: we never tried anything"). Each item's result
is THE behaviour, and what it replaces goes, with no option kept for the old way. Options are for our ideas (the
"+X"s, the components) and for the method's own constants. THE ONE EXCEPTION: the foundation's ablations (V3) each
keep one option for the form they ablate.

THE DEVIATIONS KEPT INSIDE THE FOUNDATION, each with its reason: the state is the character's features, with no
observation history and no sensor noise - a game character reads its own state; no domain randomisation; f32
products, where XMimic's are bf16; our physics, body and clock - 30 Hz decisions over 60 Hz physics, so time is kept
in seconds and volume in records (C2).

THE CHOICES (v4's C1-C9):
  C1 OUR ITERATION IS XMIMIC's, IN RECORDS AND BATCHES, halved where 2 GB of activations hold only half: both batches
     halved, their updates doubled, each rate divided by sqrt(2). Never fewer records an update than XMimic's.
  C2 TIME IN SECONDS, VOLUME IN RECORDS: the horizon 0.67 s (20 decisions); gamma 0.983 and lambda 0.918 a decision;
     the goal's frames 0.2 s (6); the drift weight 0.75 at two physics steps a decision; the warm-up 262,144 records;
     the replay 20 s (600 decisions).
  C3 THE MOMENTS BEFORE A FALL ARE IN BOTH NETWORKS' DATA.
  C4 ONE CHANGE OF MEANING AT A TIME.
  C5 THE BAR ITERATION FOR ITERATION; ITS TRIPWIRES AT TWICE ITS MILESTONES' ITERATIONS; SUCCESS AS BLINKMIMIC's.
  C6 A "+X" IS KEPT ONLY WHEN IT BEATS THE FOUNDATION at the same iteration - by the training's failure rates beyond
     the counts' errors and the gap to the control's repeat (v4's K2, B102), the probe beside them. As practised
     since the third night (Simon: few seeds, more ablations), in place of v4's two seeds a run.
  C7 THE KERNELS ARE CHECKED AT EVERY TRAINER START (S0).
  C8 BLINKMIMIC OVER THE OFFICIAL where they differ: Muon's decay 0, the rate 4e-4, and the critic's fit.
  C9 THE SPEED AS THE REFERENCE FOUND IT: Newton's kernels made faster, never its budget cut.

THE CHECKS' RULES (v3's R1-R7): a check counts once it has failed on the thing it is for; one rule for a gap
(`gapInUnits`, `largestGapEpsilons`); from one state - the device takes the twin's worlds whole; by whole blocks; bars
from measurements, the devices named; a test policy has weights that matter in every layer; unchanged means
measured - the same printed numbers before and after.

HOW THE WORK GOES. Claude writes the code and checks it in the sandbox (`zbuild check`, `zbuild lint-check`, the
targeted tests, lavapipe's dry runs); Simon builds and runs on Windows. Every turn shows its new code in the chat. Tests
stay under 5 minutes; the full gate before a package (section 12).

ONE SETUP FOR BOTH GPUs (V4): the RTX 5070 and the RTX 5060 Laptop GPU (8 GB). Every recipe fits the 5060
(`--layout` before each new recipe); nothing is tuned for one GPU; the start check runs on whichever device a run
starts on; runs compare by iteration, minutes only between runs on the same GPU.

## 11. What exists, and where

  the simulator                 robotgpu.zig (its opening map; sections by banner), robotgpu_program.zig (programs)
  its host                      robotgpu_host.zig: `Sim`, submit-then-collect readbacks, `recordMomentsFrom`; the
                                physics teacher's `Planning` (`Sim.replan`, `candidateWeights`, `meanPlan`)
  the CPU fleet and the task    robot_track.zig: `Fleet`, `Task`, the tracking errors and rewards, the replay and its
                                books (`Replay.Books`), the start curriculum and its failures
  the shared arithmetic         robot.zig: the physics, the servo, the judgement (`superMimicTrackingOver`), the
                                features, `RecordMoment`, the exploration's noise (`NoiseFilter`, `troubledSpread`),
                                the planners' options (`PlanningOptions`, `PlanDrawing`, `PlanForm`)
  the learner's kit             robot_latent_kit.zig: `LatentKit`, `Resident(M)`, `RecordRing`, `DeviceStats`,
                                `KernelCheck(M)`; the critic; the skip models (`SkipModel`, `WorldHeads`); the flow
                                actor (`FlowActor`, `FlowSettings`); the model planner (`TrackingScorer`,
                                `TrackingPlanner`)
  the learner                   robot_track_resident.zig: `Resident`, the trainer's loop - its windows and starts, the
                                warm-up, the rate boost, the critic, the teacher's phases and labels, the planners'
                                recordings (`CandidateRecording`), the flow's examples (`FlowExamples`)
  EfficientTDMPC                robot_bmpc.zig (the CPU agent, `Config.efficientTdmpc`), robot_bmpc_kit.zig (its kit
                                form: `KitLearner`, `KitPlanner`, `KitMppi`, `KitTrainer`), robot_bmpc_cartpole.zig
                                (its gate), robot_bmpc_dance.zig (Geno's dance as its environment)
  the flow, the generic parts   zimrrl.zig (the flow policy, FlowDPG's target, FPO), kit_mlp.zig (`KitFlow`)
  the kernels                   gpu/zn_mlp.zig, listed in gpu/zn_mlp_kernels.zig. Their sizes: zn_mlp_sizes.zig (the
                                pages, a ring of 2^20 floats); zn_mlp_sizes_trainer.zig (2^29 floats of activations,
                                a ring of 5 x 2^26); zn_mlp_sizes_trainer_portable.zig (a ring of 2^25)
  the layout's checks           kit_mlp.zig: `KitLayout`, `reserveRing`, `checkFitsKit`
  the run's files, shared       robot_lab.zig: the run file (`GenoRun`), `SuperTrackLearner`, `Teacher`,
                                `TdmpcLearner`, the logs (`SuperTrackLog.Line`, its columns `DeviceStats`' by
                                reflection), the report (`RunsReport`: the training's bins, the probe, the bar)
  the trainer                   tools/geno_trainer.zig: `--run=<folder>`, `--queue=<night>`, `--layout`, `--report=`,
                                `--dry-run`, `--machine-share=`
  the lab and the recipes       examples/geno_lab; the recipes in examples/geno_lab/recipes/ (first_run.zon,
                                third_night/, p0_search/, fourth_night/), embedded by build.zig
  the checks                    robotgpu_tests.zig (the twin against robot.zig); robot_latent_kit_tests.zig and
                                robot_track_resident_tests.zig (the twin against the fleet; the second holds the lab's
                                and the kit's tests too); gpu_learn_tests.zig (the kit's kernels);
                                tools/vk_host_test.zig (the device against the twin); the pages through Tint
  the tutorials                 src/notes/tutorials/robot-mocap-tutorial.html (the tracker), robots.html (the
                                simulator), zimrrl-tutorial.html (chapter 9: BMPC and EfficientTDMPC)

## 12. Diagnostics, risks and checks

IN THE RUN's FOLDER: log.csv, a line a round - its counts, its times, and every device number by reflection from
`DeviceStats` (each network's loss and gradient length, the world model's loss in its units by step and by kind, the
gate, the skip models' errors, the critic's numbers); time.csv, a round's time by phase; kernel_times.csv where a
profile asks; judge.csv and recovery.csv, per clip at each judgement; status.zon, the run's state. The report
(`--report=`) reads a night's folders: the training's bins against the control, the probe, the bar, the time by
kernel. NOT BUILT: Newton's rounds; the constraint rows a world used against its capacity; the world model's
open-loop divergence against the physics over several steps (S5's check (c)).

THE RISKS THAT REMAIN:
  - THE NIGHT's MACHINE (v4's section 7, each answered in the night's README): sleep, Windows Update, a driver reset,
    another program on the GPU, QuickEdit, a synced folder, signing out, throttling. The queue restarts a dead run
    from its folder; the trainer stays awake and opts out of throttling.
  - A KERNEL WRONG ON ONE RTX (v4's I26, cause unknown): the start check at every start, on whichever GPU (C7).
  - THE 8 GB DEVICE: `--layout` before every new recipe; P0's candidate worlds and P2's planner kits are new sizes.
  - A STUDENT THAT IS NOT INERT would move the control it rides in: its inertness checked before it rides (section 1).
  - THE CLOSED LOOP PAST AN EPISODE's END: v3's decision-66 divergence of the twin and the kit against the fleet,
    through restarts, at the root's velocity after a restart. Cause unknown; read again if a restart's first records
    look wrong.
  - OUR PARTS HIDING A FOUNDATION THAT FAILS: the foundation alone first; each component proven alone.
  - A MEASURE THAT READS ANOTHER RULE THAN THE TRAINING's (the fourth night, V15): the probe's loss is Geno's limits,
    the training's SuperMimic's fall; a share without its rule named is no measure. Every count of a push or a
    return says which rule it is by.
  - A MEASURE THAT DROPS ITS SUCCESSES (the fourth night, V15): a probe whose follow outlasts its starts' room
    dropped half its survivors. Every count adds up: pushes = kept + lost, lost = returned + not returned +
    unresolved - the report checks it, and says the unresolved.
  - A FLAG READ ON NOTHING (the fourth night, B158): a take-off read from a round with no failure in it, where each
    character had lived a third of a second - a rate needs the time its events take to come.
  - A STUDENT THAT NEVER ACTS (the fourth night, B212): judged alone, a copy fails where its own errors take it, and
    its failure says nothing of what it learned. Every student acts on a lane of its own, or its judgement is read as
    a lower bound (V17).
  - PLANS WITH ONE WAY BACK (the fifth run, L2): if the favoured candidates never split, the flow's advantage cannot
    show, and the fifth run's comparisons say nothing of the average. B227's split share is read first; at none, the
    first replan's draws are widened (B220) before any verdict on the flow.
  - THE PLANNERS' COST (the fifth run's budget): the fourth night's lookaheads took a round from 2 s to 21. The dry
    runs time every planning run's round; past 4 s the replan interval doubles, then the horizon shortens - the
    budget written in the recipe, not discovered in the night.
  - THE LANE MOVING THE CONTROL: a flow acting on a sixteenth of the characters changes what the ring holds. It is in
    every run of the fifth, the control too, so the comparisons stay one change apart (C4).
  - A GOAL READ AT ANOTHER TIME THAN IT IS LEARNED (R2d3, V19): the characters acted from the reference a physics
    step ahead while the learner read the goal a decision ahead - invisible at one physics step a decision, where
    every check of the gather ran. Held now by the check of what the characters acted from against what the windows
    and the starts gather, through blends and speeds, at two steps a decision.
  - THE PROBE's COST (B210): four characters a start, the probe four times the pushes - and with a student, and a
    flow judged twice (B217), the judgements could take a tenth of a six-hour run. A speed stops once every character
    is counted, which halves a speed whose pushes are all kept. The dry runs time a judgement; past 5% of a run, the
    probe's fleets split over threads (B157), then the student probed at every second judgement.
  - A SHARE READ WITHOUT ITS DIRECTIONS (B210): a policy that comes back from three sides and never from the fourth
    reads 75% pooled. The pooled share is the report's first line; the four apart are in recovery.csv, and the console
    says them at every judgement.
  - A POLICY BLIND TO WHERE ITS REFERENCE IS (V20; InstantTrack's root reward): every policy before the fifth run
    read its reference's pose and motion and never its place or turn. A walk back cannot be learned by it, nor taught
    to a flow by plans - a flow would learn the unseen direction as modes. The root target is on in every run of the
    fifth, and the dry runs check its slots filled where the characters act and where the policy learns.
  - A ROOT TARGET FAR OUTSIDE ITS NORMALISER (B239): drifted starts put the reference 1 to 3 m away, where tracking
    keeps it within centimetres; one normaliser over both reads the near ones as nearly zero. If the control's
    tracking error grows past V13's beyond the noise, B239's bounded form, d / (1 + d) for the place, goes in.
  - THE JUDGE's COST (V21): off the clock it costs the rounds nothing but the CPU's threads. A judgement still running
    when the next is due holds the next: the console says how long each took, and a judgement longer than the gap
    between two is the dry run's finding, not the night's.

HOW A CHANGE IS CHECKED:
  lint                    `zbuild lint-check`
  every turn              `zbuild check`: every test, every tool and the focused examples compiled, nothing run
  twin against robot.zig  `zig build test-fast -Dfast-root=src/robotgpu_tests.zig`
  twin against the fleet  `zig build test-robot_track_resident_tests` (it holds robot_lab's, robot_latent_kit_tests'
                          and robot_latent's tests); a world's layout changed also `test-robot_latent_kit_tests`
  the kit's kernels       `zig build test-gpu_learn_tests`
  device against twin     `zig build vk-host-test`, and every trainer start's own check (S0)
  the web                 a page with every kernel (`zbuild cartpole-duel -Dplatform=web -Dmode=release`), its WGSL
                          through Tint
  the trainer, whole      `geno_trainer --run=<folder> --dry-run` (8 rounds, the portable build on lavapipe:
                          `-Dtrainer-portable=true`); `--queue=<night> --dry-run`; `--layout`
  EfficientTDMPC          `zig build bmpc-cartpole` (the CPU agent's gate, minutes) and the kit's cartpole gate
  the tutorials           `zbuild doc-sync`, `doc-folds`, `doc-gate`, `doc-pages -Dmode=release`
  HOW OFTEN: `check` and `lint-check` every turn; the suites a batch of turns touched every 4 or 5 turns; THE FULL
  GATE (`zbuild gate` and the suites it does not hold) before a package leaves for a night.

## 13. Left out, and what would bring each back

FROM v3 AND v4 (each with its full text in the archive): the night and its ladder (superseded by the foundation and
the components); the search over recipes (once a run is short and the foundation passes); pushes aimed at failed
returns, the replan's choice on the device, one recording across both pipes, a ring of D decisions (with E5 and the
speed); the lab's watching; the get-up's contacts at 120 Hz and the reference's torques; the Go1; spirvopt's speed;
the page's load remedies; the small debts found in passing - the eight stale-data sites in robot_geno, `adoptFleet`'s
limb numbers, the device zeroing non-finite actions without counting them per world, the candidates stepped then
discarded (about 9%), `planned_step_share` always 0, the SkipModel's un-normalised actions. FROM THE TRACKING PLAN
(V1): GT4 and GT5 (section 0's AFTER IT).
v4's SLOW TESTS (v4's section 4, five items, each diagnosed with its fix): one small turn, on Simon's go.
NEW IN v5: the flow's policy gradient through its sampler (F's LEFT OUT); a world-model ensemble on the foundation
outside P1's remedies - it changes the foundation, so it comes back only as a "+X" after P1 shows its worth.

## 14. v4's names, by component

  S0 the start check: C7, built. S1-S3: A1. S4.1-S4.3: A2. S4.4: A3. S4.5a: A6. S4.5b: A4. S5: A8. S6 and S9: A7.
    S7: A5, built. S8: declined.
  T1 our action - the stiffness per limb (built, in the foundation), DReCon's filter (A4, E1, E4), CAPS's smoothness
    (gone with SuperTrack's distance). T2 the model planner on the foundation's objective: P1, P2, P4. T3 the physics
    teacher: P0, its labels P0's student and F2. T4 the flow offset: F1 to F6. T5 the skip head: J0, J1, J3. T6
    recovery past termination: E5. T7 the root's position in the goal: a "+X" after A7. T8 the probes' resets
    (XMimic's evaluation-guided starts): A5's next. T9 the deterministic half (XSoma): E, after E1. T10 the contact
    term: A2, built as S4.2c. T11 EfficientTDMPC's two-hot critic: P3 has it; P2's tail may take it.
  N1 the lookaheads as the model's answer: P1 and the gate, built. N2 the teacher's direction, MPPI's mean: P0, built.
    N3 the labels inside the policy's update (B56): P4. N4 the critic at the lookahead's end: P0's objective, a "+X"
    on its curve. N5 the flow earned: F4. N6 the planners where the policy fails: P4, J8. N7 judged where they can
    show: section 1's measures.
  K1: E4. K2 the training's verdict: section 1, built. K3: E3. K4 the model's answer made whole: P1's remedies, and a
    paired loss on branched characters (J7's machinery) as a "+X" on A1. K5 the round's dispatches: built (the log's
    kernels once a round; the profile). K6: A9. K7: E1.
  J1-J7: track J, their numbers kept.
  Y1-Y3 (the three codes read again): built or confirmed in A. X1-X10 (XMimic's code read, v4's 5.7): X3 is A8, X5 the
    boost's trigger (A9), X7 is S7, X8 declined; the others built into A or recorded there.

## 15. Decisions

CARRIED FROM v4 (its section 10): D1-D4 (Simon, Nov 22); "bound only for now" for the policy's rate boost; V1 the
tracking plan archived; V2 the checks run by iteration; V3 the four ablations kept, each with one option; V4 two GPUs,
one setup for both; B44 each clip's own contact heights, per foot; T3 and T4 reworked, not dropped - now tracks P and
F.
DECIDED FOR v5 (Nov 25):
  V5 THE PLAN ORGANISED BY COMPONENT (Simon: "Look at the plan. Organise it better, make it more precise"): v4
     archived whole; the tracks A, P, F, J and E; each component's claim, what it holds fixed, its pass and its build.
  V6 THE PLANNERS SCORE BY THE REWARD (A6; v4's S4.5a): the physics teacher as it does, the model planner moved to it.
  V7 STUDENTS RIDE ALONG: a student that writes nothing the training reads learns inside the control, once checked
     inert (section 1).
  V8 C6 AS PRACTISED: ablations over seeds, one repeat of the control a night.
DECIDED ON THE THIRD NIGHT's EVIDENCE (Nov 26):
  V9 THE NEW FOUNDATION: the third night's run 2 - the second night's run 3 - SuperMimic's reward as the loss without
     its critic, the action filter at 0.25 (the stiffnesses at 0.5), the imagined actions at the collection's noise
     (0.1); every other part the third night's foundation. XMimic's action (A4) is not kept.
  V10 THE CRITIC OUT (A3): it slowed the take-off, blurred the tracking and dominated the clipped gradient. It
     returns only with its share of the gradient bounded (B147) and a run that shows the gain.
  V11 PUSHES FROM THE TAKE-OFF (E3): no push before the training's own time to failure passes a bar; the ramp's clock
     starts there.
  V12 THE NORTH STAR's MEASURES (Simon, Nov 26: "The goal is to increase quality, smoothness of returns from very
     large pushes. small learning time is not really the main goal but still important"): the probe at 1 to 5 m/s
     with its returns followed - how many come back, in what time, with what jerk and action rate - beside the
     tracking's errors; the minutes to the take-off after them.
DECIDED ON THE FOURTH NIGHT's EVIDENCE (Nov 27):
  V13 THE FIFTH RUN's CONTROL: V9 PUSHED FROM THE FIRST ROUND, as the fourth night's push runs were by accident and
     learned - pushes every 2 s a character, 0.5 to 5 m/s over an hour and a half, braked at 0.6 come back; returns
     live (an aftermath of 2 s, a return held 0.5 s, a quarter of the policy's starts inside returns under the bounded
     distance); THE REFERENCE AT RUNTIME - speeds within 0.2 of the clips' own (R1) and a blend every 3 s a
     character, 0.3 s long, across clips (R2). V11 kept as an option, its take-off bug fixed (B158), off in V13.
  V14 THE FLUID RETURN AS THE SCORE (Simon, Nov 27: "the goal is smooth and fluid return from large perturbation and
     random reference blends, not just the basic survival time and bone position error"): the scoreboard's (c) to
     (e) in section 0 - each push read on staying up, the pose back, the place back and its excess jerk; the fluid
     speed and the up speed; the blend's response; the unpushed tracking's smoothness. The judge's time to failure
     and the bodies' error stay, as the floor every run must keep.
  V15 THE PROBE's TWO RULES, AND ITS SURVIVORS: a pushed start that kept its reference through the watch is a
     survivor, whatever its clip does in the follow after; and the probe says FELL (SuperMimic's fall, the training's
     rule) apart from LOST (Geno's limits, a drift) - the fourth night's policies stay up from pushes the probe
     counted as never come back.
  V16 PAUSED OR GONE, by the fourth night: P0 and its trouble teacher (the search's ceiling low, its labels no gain,
     the world model's loss three times worse); the skips (no gain); the flow's students until B212 says whether they
     learned at all.
DECIDED ON THE FIFTH RUN's QUESTION (Nov 27; Simon: "Our main goal is to find a way to prove that flows and plans,
combined in a clever way, will help discovering ways to getup and walk back to the reference"):
  V17 THE PROOF OF PLANS AND A FLOW is the fifth run's question, in four links (section 8: the plans find ways back,
     the ways split, the flow keeps them, the loop compounds). ITS CONTROL: V13 with the return lane (B226), the
     starts inside drifts under the bounded distance (B204), and the flow copying the policy on a lane of its own
     (B236, B237). P0 RETURNS from V16's pause in another form - for the characters in returns only, around the
     policy, under Geno's limits as a potential (B219), following its best candidate lived (B221), its candidates
     teaching the flow and not the world model. THE FLOW's STUDENTS RETURN, acting: B212 read - they learned the pose
     and not the balance, and never acted. Left for after: B205 (the reference meeting the character, the opposite
     answer to walking back to it) and B214 (the return's horizon).
  V18 GET UP AND WALK BACK, AND THE AVERAGE's PRICE, IN THE SCORE: section 0's (f) - the fallen and drifted probes
     (B228); the modes' split and coverage in the log (B227); every flow judged twice, its noise held and in one
     Euler step (B217). V14's measures stay; the judge's time to failure and the bodies' error stay as the floor.
DECIDED ON R2d3's EVIDENCE (Nov 27, turn 38):
  V19 THE POLICY's GOAL A DECISION AHEAD. The learner has always read a decision's goal from the next record's clock
     - the reference where the decision's physics steps end, SuperTrack's K_{t+1} at the policy's own rate - while
     the characters acted from the reference a physics step ahead, the servo's first aim: the same thing at one
     physics step a decision, half a decision apart at two. The check (R2d3) found it: on a fleet at two steps a
     decision, the old goal stood up to 2.6 normalised units off the learned one in its fastest feature outside a
     blend, 17.5 through one. The goal is now the clock carried a decision on (`Fleet.clockAhead`, the device's
     `worldReference` at `decision_physics_steps`) on the fleet, the device and the lab's player alike; the servo
     still aims a physics step ahead. Every night before the fifth trained on the half-decision lag: the fifth run's
     control is the first to act from the goal it learns from, and its tracking is read against the fourth night's
     with that in mind.

DECIDED ON INSTANTTRACK v1.4's READING (Nov 27, turn 42; section 3):
  V20 THE ROOT TARGET IN EVERY RUN OF THE FIFTH (`root_target`, built): the policy's goal carries where its reference
     is - its root's place and turn seen from the character's. WHY: (1) without it a drifted character reads the same
     goal as one on its reference, so no function of its inputs walks back - the fourth night's policies never did;
     (2) InstantTrack's policy, blind to its reference's place as ours, gained nothing from a wide root reward in
     imagination; (3) a flow taught walk-backs whose direction its condition lacks learns the unseen direction as
     modes - L2's split would be the missing input, not two ways back, and the proof confounded. SuperMimic's own
     policy reads the reference root's turn (`rel`); ours did not, unless the target was on - a deviation of the
     foundation's, now closed. Every run of the fifth has it, so the runs stay one change apart (C4); the control is
     read against V13 by the fourth night's numbers.
  V21 THE JUDGE OFF THE TRAINING CLOCK (InstantTrack evaluates offline, its sweep on a side stream): every judgement
     on a thread of its own, on copies of what it judges, while the rounds go on. WHY: a judgement is CPU work while
     the GPU trains; the probe's four directions, the fallen and drifted starts and every flow judged twice would
     otherwise take about a quarter of a six-hour run - a fourth night's judgement with its student took 215 s, with
     four times the pushes and a flow judged twice it nears fifteen minutes, six times a run.
  V22 THE PLACE BACK AGAINST THE UNPERTURBED DRIFT: a return's place is back when its root is within 0.5 m of the
     reference's beyond what the same start's unperturbed twin - beside it in the probe's fleet, never pushed, fallen
     or drifted - drifts over the same seconds. WHY: InstantTrack's drift of 37 to 60 cm is its reference's own -
     retargeted feet that slide 10.2 cm/s, ours 12.7 - which a policy that keeps its feet cannot follow; a return must
     not be failed for the reference's slide. AS BUILT (turn 43): the twin's drift is its root's distance from its
     reference's along the floor, heights left out, while it stays up, and held at its last decision up once
     SuperMimic's fall catches it - the drift of a controller tracking, never the distance of a body on the floor.

## 16. The brainstorm

v4's items still open, by component (their full text in v4's 5.5 and 5.7; built and declined ones left out):
  A   B2 the kernels' canary during a run; B5 the world model's batches toward what it predicts worst; B6 the action's
      share of its data; B10 its error in the reward's units; B13 and B28 the tilt's source; B14 the policy's step
      scaled by the model's trust; B15 the servo in imagination; B16 the best policy kept; B17 the night as
      successive halving; B18 a restart's empty replay; B19 the judge's rows with error bars; B20 the rate by the
      judge; B27 the reward's gap as the model's report card; B29 the reward's gradient where the reward goes silent;
      B30 the heading's and the anchor's gradient; B31 which term pulls; B34 the reference relabelled in imagination;
      B35 the lambda-return through the model; B36 the bones' lengths in imagination; B37 the heading's singularity;
      B38 the model's loss weighed by the reward's slope; B41 the contacts' agreement; B42 the contact's gradient
      wider than its value; B45 the sole; B46 the plants ahead; B47 and B49 the joints' excess; B48 the get-up's other
      contacts; B50 the get-up's fall read blind to its direction; B57 and B95 the get-up's failing starts; B62 the
      world models judged on common windows; B66 a foot's floor by stretch; B67 a floor on the survival; B68 the
      model's falls calibrated; B69 the imagined falls by kind; B70 the night as a factorial; B71 the survival's slope
      where it vanishes; B72 the fall's height from the feet; B73 the drift before the fall; B74 the judge's returns;
      B75 the report's second rate; B76 the world model past the limit; B77 imagination's starts before falls; B78
      the cut's share in the log; B80 a continuation head from the cuts; B81-B88 the critic's (the bootstrap through
      its normaliser, its explained variance, the view as a report card, the bodies' velocity errors, further goals,
      the time left in the clip, the state's own terms, the heading from the root's rest); B90 a watched slice for
      a judge; B92 the answer's length by importance; B96 the reward's critic on the recorded windows; B97 starts
      where the critic is surprised; B98 the orders on the device; B99 the horizon's last fall; B100 the bootstrap's
      trust; B104 the log's kernels on a slower schedule; B108 the profile every night; B109 the probe's pushes as the
      critic's examination; B111 the action's unit against the servo's reach; B112 the returns folded as XMimic's;
      B113 the falls against the bar.
  P   B11 the policy's step tried in the simulator; B56 the labels beside the model's gradient; B58 the antithetic
      pairs; B59 the lookaheads' share by the gate; B60 a probe lane for the gate; B61 the answer to an action as a
      loss; B63 the gate by kind; B64 the mean scored; B65 the temperature by the effective count; B91 the gate
      without planners; B101 the planners scored by the policy's objective (V6).
  F   B21 the flow where it learned; B22 the flow without the labels; B23 and B24 the flow's tripwires and its count;
      B26 the flow's share read inside its run; B40 the rate on the deployed actor's action; B55 the corrections
      earned (F4's lane).
  J   B32 the model's doubt as an event (J4); B33 the imagined gradient against its differences (J7); B79 the skip
      head across cuts; B93 pushes in imagination (J6).
  E   B9 pushes aimed by the model's gradient; B51 the imagined survival as a start's priority; B89 the reflex head;
      B94 the filter's share as a feature; B103 the training's own recovery rate; B105 pink exploration by octaves;
      B106 the stiffnesses' own noise share; B110 the filtered noise in imagination as a disturbance.

NEW (Nov 25, v5):
  B114 ANNEALED ROUNDS (P0; DIAL-MPC's schedule, Xue et al.). Each round's spread a share of the last's, and along the
     plan the spread growing toward the horizon's end: the near knots refined, the far ones still searched - the
     noise where the plan is least known.
  B115 THE PLANNERS' STUDENT AS THEIR PRIOR (P0; BMPC's loop with the simulator as the model). Once P0's Gaussian
     student outlives the servo, the planners plan about the student instead of the servo: the plans start nearer
     their answer, and the student learns from better plans - bootstrapping with no world model anywhere.
  B116 THE MODEL PLAN's RANK AS THE GATE (P1). Wherever a part waits on the world model's trust - the phases, a
     model-based start - the gate read in the planner's own terms, P1's rank of the model's plan among the physics
     candidates, rather than the answer's cosine.
  B117 HINDSIGHT FOR THE INVERSE JUMP (J10). Every candidate's lookahead is a demonstration of reaching its own end
     state - thousands a replan - so J10 learns from every candidate, not only the winners; P0's runs give it most of
     its data.
  B118 THE STUDENT's STEP BY DEPTH (F1). The world model's gradient is least right far in the rollout - the gate's
     cosine 0.91 after a step, 0.75 to 0.80 at the window's end - so F1's eta at depth t is eta times the gate's cosine
     at t, measured.
  B119 TWO STUDENTS, ONE GRADIENT (F1). A Gaussian student of the same improved targets beside the flow: what the
     flow's several modes add, apart from what regression to improved actions adds against back-propagation through
     the policy's own weights.
  B120 THE PLAN AS A CHUNK (F2, F3). The flow over a replan's whole plan - its knots - rather than its first action: an
     amortised planner, each sample a candidate of P0's form, followed open-loop for the replan's interval; F3's
     prior in the planner's own coordinates.
  B121 EFFICIENTTDMPC ON THE FOUNDATION's FEATURES (P3). The agent's observation the foundation's features - the
     bodies in the root's frame and the goal's frames - instead of DReCon's, so the two methods are compared on one
     input.
  B122 EFFICIENTTDMPC's SEARCH ON THE PHYSICS (P3 with P0's blocks). Its policy and value with MPPI's candidates run in
     the physics' candidate worlds: its model taken out of its planner - the reproduction's own P0 and P1 apart.
  B123 THE OPTIMISM AS THE TEMPERATURE (P1, P2). P1's optimism - the model's overestimate of its own plans - sets how
     far the model planner trusts its ranking: a wider mean where the model flatters its plans most.
  B124 THE DOUBT AS THE PLAN's HORIZON (J4, P2). The disagreement between the jump and the chain, read per candidate,
     ends a plan's model rollout where the model doubts and hands the rest to the critic: a horizon per candidate.
  B125 THE CRITIC UNDER THE STUDENT (F1, A3). The reward's critic's targets read with the student flow's actions in
     an imagined rollout: the value of the improved policy before it acts, the policy's bootstrap from it.
  B126 THE ROUNDS' GAIN IN THE LOG (P0). Each replan's weighted mean score round by round, so a run says whether its
     later rounds earn their physics: the mean's rise from the first round to the last, and each round's effective
     count of candidates.
  B127 THE BASELINE RUN ONCE (P0). The same zeros from the same state score the same in every round - the physics is
     deterministic - so a later round could give the baseline's slot to one more draw, the judgement reading the
     first round's baseline score.
  B128 THE WARM START THROUGH THE ROUNDS (P0). The first round's warm start a candidate of every later round: a guard
     against a mean that drifts where the plans split, since the mean of two good ways back can be neither.
  B129 THE FOLLOWED PLAN SCORED (P0, v4's B64). After the last round the mean itself run in the physics as one more
     lookahead, so the plan a planner follows has a measured score, and its advantage is measured, not read to first
     order from its candidates'.
  B130 THE POLICY's SHARE OF AN ALONE RUN (P0). The decisions the policy acts between a new episode's start or a push
     and the next replan, counted and logged: P0's purity measured (and v4's debt, `planned_step_share` always 0).
  B131 THE SPREAD OF THE KEPT (P0). MPPI's weights read against the spread of the candidates that kept the reference,
     a lost one weighing nothing while any kept it: a block with a few falls - scores near -280 - still refines among
     those on their feet, where the fallers' spread would flatten their weights to a plain mean.
  B132 THE LOSS's COST BY A CRITIC (P2). Once a critic has learned from the planners' own windows, the loss costs its
     value at the state lost from - the future that fall forfeits - in place of a constant.
  B133 THE ROUND's TRACKING SUMMED (P0). Each decision's reward and gap added into two accumulators a world on the
     device, read once a round: the round's mean over every decision, not its last decision's snapshot.
  B134 THE HORIZON BY A FALL's WARNING (P0). On the foundation's own falls, the decisions from the hazard's first rise
     to the loss: the horizon a plan needs to see a fall coming, read against P0's curve.
  B135 THE NOISE's SPREAD, THE CURVE's NEXT DIMENSION (P0). One budget at 0.5, 1.5 and 3 spreads a knot: whether a
     search about the servo needs reach - corrections larger than the policy's own - or precision.
  B136 THE STUDENT's DAGGER (P0, F2). P0's student learns from the planners' own states alone - behaviour cloning,
     its errors compounding where it drifts from them - so the DAgger lane that F2 builds serves the Gaussian student
     too: a lane acting from the student, the planners labelling its states.
  B137 THE PLANNERS' WORLD MODEL AS THE FOUNDATION's START (P0, A1). The world model a P0 run trains on the planners'
     records and lookaheads, loaded as a foundation run's first weights: whether planning's data makes a better first
     model than the warm-up's servo, and how many of the foundation's early iterations it saves.
  B138 THE DRY RUN AS THE CURVE's CHEAPEST POINT (P0). The dry run's planners act alone at 4 candidates on any device:
     in the sandbox they lived 2.4 s between failures, about the servo's 2.25 s - the curve's floor, read before the
     night.
  B139 THE STUDENT's OWN STEP (F1). The target first written for F1: a* = a - eta sigma g / rms(g), each row weighted
     by its survival - a step in the exploration's units, its length the gradient's share of the batch's. Kept for a
     verdict that FlowDPG's lengths fit whole actions badly: they scale with |a - x_0|, the action's own length, so a
     state whose action is small barely moves. The log's spread of |v^| across rows says first.
  B140 THE STUDENT ENDS AT THE DRAWN ACTION (F1). The path's end the exploring action, raw + sigma e, in place of the
     raw: the gradient is then taken exactly where the path ends, and at alpha 0 the student holds the Gaussian whole -
     its spread with its mean - a check that the flow keeps a distribution, not only a point.
  B141 TWO STUDENTS IN ONE RUN (F0, F1). Alpha 0 and alpha 0.1 side by side in the same training, both riding along:
     their difference is the gradient's alone, with no run-to-run noise between them - the ablation Simon prefers to
     seeds, at the price of a second flow's update.
  B142 THE STUDENT THROUGH THE JUMP (F1, J). The student's gradient taken through the skip model's jumps - a horizon
     of k-step jumps, its gradient smoother than the chain's and k times cheaper - where the chain's gradient is
     chaotic: a new use of the skip model, judged by the student, not by the policy.
  B143 THE STUDENT's REACH AS THE MODEL's TRUST (F1, A). Where the student's mode sits far from the policy's action
     along the rollout, the gradient is being followed where the data is thin: the distance per state, logged, as a
     measure of where the world model's gradient can be believed.
  B144 THE STUDENT AS THE HANDOVER's FIRST WEIGHTS (F4). When the flow takes over the acting, a student that already
     holds the policy starts the handover from the policy's own actions: the failure rate across it should not dip,
     where the flow actor that broke the policy twice started from zero.
  B145 THE STUDENT AT THE LABEL UPDATES (F1, F2, P0). A student learns at the policy's rollout updates only, so in a
     run whose phase 1 lasts - P0's - it learns nothing. Taught at the label updates too, by flow matching alone with
     the planners' actions at its paths' ends, it becomes F2's flow from plans riding along P0's runs, for free.
  B146 THE GRADIENT's LENGTH IN THE STUDENT's STEP (F1). FlowDPG keeps only each row's gradient direction, so a row
     whose gradient is nearly zero - a state already lost, or tracked perfectly - still takes a full step, in a noisy
     direction. The step scaled by |g| over the batch's mean |g|, at most 1, keeps it where the gradient says something.
  B147 THE CRITIC's SHARE BOUNDED (A3). On the third night the critic made the policy's gradient 3 to 9 times longer,
     and under the norm clip of 1 its term set every update's direction. Its tail's gradient measured apart and
     scaled to a share of the rollout's, as the flow's teachers' shares are (`kit_mlp.TeacherShares`): the critic's
     foresight without its dominance. PASS: 02's take-off and tracking, with the critic runs' 1 m/s pushes.
  B148 THE IMAGINED NOISE UNDER THE FILTER (A4). The third night's best had the filter, the imagined noise and no
     critic at once; the imagined noise without the filter never took off (09). The fourth night's 06 parts it.
  B149 THE WAY BACK UNDER THE DISTANCE (E5). Under the reward a body far from its reference earns nothing and its soft
     termination is saturated: no gradient points back. SuperTrack's squared distance points back from anywhere.
     Windows inside returns learned under the distance, the others under the reward, each window's loss its own: the
     reward's precision near the reference, the distance's pull from far.
  B150 THE TAKE-OFF AS EVERY CURRICULUM's CLOCK (E3, A5). Whatever opens with time - the pushes' top, the starts in
     trouble - opened from the take-off instead, so that a slow recipe is not pushed before it stands and a fast one
     not held back.
  B151 THE GRADIENT's LENGTH AS A TRIPWIRE (diagnostics). Every third-night run that never took off had its policy's
     gradient grow through the run (to 17, 23, 234), every run that took off had it shrink: a run whose gradient grows
     threefold over its first bins named in the report.
  B152 THE PUSH IN THE MODEL's WINDOWS (E3, J6). A push cuts the replay - no window spans it - so the world model
     never learns the moment after a push with its cause known. The push given to the world model's step as an input
     (J6), its windows kept whole.
  B153 THE WORLD MODEL's SHARE OF THE ROUND (A1, the learning's minutes). Its ten updates a round take 0.77 s of the
     round's 1.94 on the third night's best, while its loss falls fivefold by the take-off; five updates from the
     take-off on would cut a round by a fifth. Read against the bar's world-model rows, a night after the fourth.
  B154 THE HALF-SURVIVAL SPEED (V12, the report). The probe's bands read as one number per judgement: the push speed
     a policy survives half the time, interpolated between the bands - the second hour's gain read as its rise, the
     runs ranked by it at the same iteration.
  B155 THE PUSH's MOMENT IN THE GAIT (E3). A push on one foot is not a push on two: the probe's bands split by the feet
     on the floor at the push, so a policy's weakest phase is named - and the training's pushes drawn more often there.
  B156 THE STUDENT's MODES UNDER PUSHES (F5, early). At the probe's pushed states, the student's samples from many
     noises: whether they part into distinct ways back where the policy's Gaussian has one - their first actions'
     spread against the flow's own noise's, logged with the student's probe.
  B157 THE JUDGE's ACTORS ON THREADS (the night's minutes). The judge acts its characters one after another on the
     host; a student's five Euler steps make its judgement several times the policy's. The judged characters split
     over threads, each with its own scratch, as the training's acting is (`Resident.computeEveryAction`).
  B158 THE TAKE-OFF's OWN WINDOW (V11). The pushes' beginning reads the console's 128 rounds, which trail a steep rise;
     the third night's take-off was measured over 50 iterations. If the push control begins well after its neighbours'
     take-off at 20 s, a window of 50 rounds for the beginning alone.
  B159 THE PUSHES' FAILURES APART (diagnostics). Once the pushes begin, the training's time to failure mixes their falls
     with the tracking's own. Failures inside a push's watch counted apart in the log: the tracking's own time to
     failure beside the pushes' come-back share, so a run that tracks worse under pushes is told from one pushed harder.
  B160 THE TOP AT THE HALF-WAY SPEED (E3, V12). The brake reads the watched pushes near the top; the probe's half-way
     speed is a cleaner reading of what a policy comes back from. A top that follows the newest probe's half-way speed
     plus a margin pushes just past what the policy can do - ADR's boundary at the judge's own measure, the watched
     pushes still the brake between probes.
  B161 THE RETURNS' SMOOTHNESS IN TRAINING (V12). The log's returns carry their count and mean time; the probe's action
     rate and jerk summed over training's returns too, so the north star's smoothness is read every round - and, if
     the returns snap back, the action rate's weight raised inside the return windows.
  B162 THE STUDENT's HALF-WAY SPEED (F1, the report). The half-way table read from `student_recovery.csv` beside the
     policy's: F1's question at the pushes, one number per judgement.
  B163 THE WAY BACK's SHARE MEASURED (B149, A3). The distance's weight is set from the second night's ratio - its
     gradient 27 to 40 times the reward's over a batch - and the returns' rows are farther than a batch's. The two kinds
     of row's state gradients measured apart before the walk back, their lengths in the log, then the distance's
     scaled to a share of the reward's each update, as the flow's teachers' shares are: the weight a share, not a guess.
  B164 THE ACTION RATE INSIDE RETURNS (V12's smoothness). A row inside a return is charged no action rate - its pulls
     are weighed by the survival, near 0 there - while the north star asks for smooth returns. Its rate charged at the
     reward's weight, unweighed by the survival.
  B165 THE DISTANCE IN THE REWARD's UNITS (B149's second form). Each tracking term's error charged by a pseudo-Huber of
     its own exponent in place of its exponential: the reward's terms, weights and scales, a pull that never vanishes,
     at the strength of each term at its steepest - commensurate with the reward by construction, no weight to set.
  B166 THE RETURNS' HORIZON (E5). A return lasts seconds, the policy's window 0.67 s. Rows inside returns rolled longer
     - XSoma's second - each kind of row its own horizon, the returns' state gradients carried back further.
  B167 SPEED CURVES (E6, R1). A speed held for a whole episode teaches tempos; a speed that changes within it teaches
     tempo's changes - the reference speeding up into a step, slowing out of a turn. Its log a slow random walk
     (Ornstein-Uhlenbeck, a second's memory) inside the range, or a cubic from one drawn speed to the next each second.
  B168 INERTIALIZATION IN PLACE OF THE CROSSFADE (E6, R2; Bollo 2016). At the switch, the offset between the two
     motions' coordinates and its rate, decayed to nothing by a quintic over the blend: only the target motion is read
     while it lasts, the offset's acceleration continuous too, and the old motion's future never needed - a blend whose
     reference stops being the old clip at once.
  B169 MATCHED AND UNMATCHED TARGETS (E6, R4). A blend's target chosen near the current pose - motion matching's
     natural switch - or far from it, the hardest; the pose distance between the two at the blend's start the
     curriculum's knob, and the log's.
  B170 MIRRORS AT RUNTIME (E6). The mirror image evaluated through the model's mirror map (left joints for right,
     the lateral axis negated) in place of baked mirrored clips: the clips' tables halved, and every blend's target
     mirrored or not by a draw.
  B171 THE SPEED's TOP (E6, V11). The speed range opened with competence - from the take-off, braked by the characters
     coming back - as the pushes' top is: a policy not asked for every tempo before it holds one.
  B172 BLENDS IN THE BRAKE (E6, E3). A blend watched as a push is - kept, returned or failed through the switch - so
     the pushes' brake and the blends' curriculum read one measure of coming back.
  B173 THE FLIGHT AT ITS OWN SPEED (E6, R1). A flight phase (both feet off the floor) played at another speed is no
     longer ballistic; the speed eased back to 1 across flights, so a jump keeps its gravity.
  B174 TIME REVERSED (E6). A speed below 0 for motions whose reversal can be performed (dance in place, turns): the
     same frames, new directions of travel through them, new switches.
  B175 THE PLANNER THROUGH A BLEND (E6, P0). The candidates' clocks copied with their worlds: a planner's lookahead
     sees the switch coming and plans for it - the search's ways through a switch, labels for the policy.
  B176 THE STUDENT's MODES AT A SWITCH (E6, F1). At a blend's start there are several ways to leave a pose - step
     first, turn first; the student's samples there read for modes the Gaussian averages away.
  B177 THE SKIPS' LENGTH OPENED (E7, V11). Skips as short as a decision at the take-off, their longest opened along the
     training's clock and braked by the characters closing them - the pushes' top for the reference's switches.
  B178 SKIPS ACROSS CLIPS, PLACED (E7, E6's R2). A skip into another clip's frame, its root turned and moved onto the
     reference's where the skip begins: every pose of every clip a target, the placement E6 needs, proven without the
     blend's evaluation.
  B179 THE SKIP's CLOSING MEASURED (E7, V12). A skip closed when the reference is held again for half a second, as a
     return is counted: its time, the action rate and the root's jerk on the way - the probe's returns' measures for a
     switch the character did not fall from.
  B180 THE IMAGINED HORIZON ACROSS A SKIP (E7). A policy's start just before a skip imagines the reference without it,
     as it imagines no push; starts drawn just after skips, at a share as the starts inside returns are, would teach
     the closing directly.
  B181 LABELS INSIDE RETURNS (P0, E5). A lost character's candidates score the reward up to their return, no loss's
     cost again; where the plan beats the policy's own candidate, its stretch could label the policy's windows inside
     returns - the rows already under the distance - instead of being dropped with every stretch after a loss.
  B182 A REPLAN AT THE PUSH (P0, 03). The trouble planners are chosen at the replans' tick, up to 8 decisions after a
     push; a pushed character chosen at its push's decision, its first plan from there, would plan the first quarter
     second of the way back, where a step is decided.
  B183 THE LOOKAHEADS WHERE THE RETURNS ARE (E5, 03). The trouble planners' candidates are the pushed characters'
     futures under 16 actions each - the world model's richest data where the policy's gradient in returns is read:
     the world model's error inside returns, with and without them, says whether 03's gain is its labels' or its
     lookaheads'.
  B184 THE EXPLORATION's GROWTH OPENED (E2, V11). The trouble gain opened along the pushes' line from 0 at the take-off,
     as their top is, so the first pushed minutes do not double the noise of every character the first pushes knock.
  B185 THE SPEED's RANGE OPENED (E6's R1, V11). The speed range opened from 0 at the take-off to its full width along
     the training's clock and braked by the characters' failures, as the pushes' top is: tempo where the policy holds
     the clip, not from the first minute.
  B186 A CHANGE OF TEMPO MID-EPISODE (E6). The playhead begun again at its frame with a new speed, at a Poisson rate:
     the reference accelerating or slowing with no switch of pose - the cheapest of E6's switches, and a test of
     whether the policy follows tempo or memorises the clip's timing.
  B187 THE WORLD MODEL ACROSS SPEEDS (E6, A1). The log's world-model loss by the records' speed, in bins of 0.1: whether
     the model learns the motion at every tempo, or the captured one best.
  B188 THE SPEED SEEN BY THE POLICY (E6). The goal's velocities carry the tempo, but a policy reading one goal cannot
     tell a slow clip from a slow moment of it; the speed itself as one more goal number (or the next goal's frame
     time) would let it plan its step's timing.
  B189 SPEEDS IN THE PROBE (E6's R5, V12). The recovery probe pushes at the clip's own speed; at 0.8 and 1.2 too, it
     would say whether the returns hold when the motion is faster - a dance at 1.2 is where a push costs most.
  B190 THE MODEL's PLANNER AT A PLAYHEAD (R1's remainder). `plan_gather` and `gather_plan_states` still read the
     start's row and the decisions after it at the clips' own speed, so a run planning with the model refuses a speed
     range (the first run keeps 0). The states' table as playheads - the origin's row, the steps, the speed, the
     clip's last row - and the planner's rows between two rows, held at the last: the first run's speeds back.
  B191 THE REFERENCE THAT WAITS (E6 x the termination problem). After a push the playhead slows - its speed eased
     toward 0.5 through the aftermath and back to the episode's after the return - so the way back is shorter in
     the clip's time and the return's target does not run away while the character is down. The cheapest form of
     "slow the reference rather than end the episode"; a learned form is B192.
  B192 THE TEMPO AS AN ACTION (E6, the merge). One more action number, the playhead's speed for the next decision,
     bounded to [0.5, 1.5] and charged for its distance from the episode's speed: the policy (or the planner, which
     can search it as one more knot) chooses to let the reference wait or hurry. A planner that can slow the
     reference has a way back no fixed-tempo search has.
  B193 THE MIRROR AT RUNTIME (R1's sibling). As the speeds became the playhead's, the mirror image could be the
     reader's: a flag of the playhead that reads the tables through the mirror's permutation and signs
     (`CaptureMirror`'s map) - half the tables, and every character sees both sides of its clip.
  B194 THE REFERENCE THAT COMES TO FETCH (R2 x the termination problem). After a push, a blend the other way: from the
     character's own pose - its state held as a motion of one frame - to the clip where it will be in half a second.
     The reference starts where the character lies and leads it back, so the distance the judgement reads is the
     way still to go, not the push's; a planner's labels and the policy's returns learn the same path.
  B195 THE BLEND's LENGTH BY ITS DISTANCE (R2, R4). A blend's seconds from the two poses' distance - the features apart
     at its start - by a minimum-jerk law (longer for further), so a switch from a crouch to a stride gets the time a
     character needs, where one length for all makes far switches unfollowable and near ones trivial.
  B196 THE PLANNER CHOOSES THE BLEND (R2, P0, motion matching). A trouble planner's candidates each a blend to another
     moment - several target times of the clip - and the lookahead keeps the one the character reaches best: motion
     matching done by the physics, its choice a label for the policy and the reference the character returns to.
  B197 THE FEET MATCHED AT A BLEND (R2, R4, B169). DROPPED (Simon, Nov 26: "We dont need to fix foot sliding during
     blends. It is just harder for the tracker to follow it perfectly but we want to be robust to this sort of
     noise and expect physics and RL to discover the closest possible motion"). The feet a blend slides are a
     reference no character can follow exactly; the policy is to find the nearest motion physics allows, and that
     is the robustness the blends are for. No phase matching, no foot locking.
  B198 THE BLENDS' OWN TRACKING ERROR (R2e, the log). The tracking error split by whether the world was blending -
     its mean through blends over its mean outside them, per round. Near 1 the policy follows a blend as well as a
     clip; far above it, the blends are noise it cannot follow yet - the signal R4's curriculum would brake on (the
     blends' rate or length), read before any curriculum is built.
  B199 ONE PATH FOR THE REFERENCE's READERS (R2c's kernels, simplification). The kept arrays filled for every world,
     blending or not: the reference's bodies placed once a decision by the same kernels, and every reader - the
     observation, the policy's goal, the judgement - reading only them. One path where there are two (the rows
     placed, or the kept blend), the cost one more (world, body) kernel a decision; the readers' code shorter, and a
     third reader (the learner's records) given the same numbers for free.
  B200 IMAGINED BLENDS IN THE POLICY's HORIZON (R2d, R4). The learner evaluates a reference from its clock and the
     tables alone, so a policy's start can be given a blend its character never played: drawn by the fleet's rule
     from the start's own seed, its arriving moment any row of the tables. References are not dynamics - imagining
     one is exact and costs nothing - so the policy could see a blend's onset in a share of its horizons far above
     the fleet's one every few seconds, where a push imagined would need a world model to trust. The reverse of "no
     new blend imagined, as no new push is", on purpose; worth it if the real blends prove hard to follow (B198).
  B201 A CHANGE OF TEMPO AS A BLEND (R1 x R2, B192). A playhead's speed changed mid-motion is a jump of the
     reference's velocities; made as a blend from the motion at its old speed into the same frame at the new one, the
     change is as smooth as any blend's. The tempo as an action (B192) would need it: a policy that slows its
     reference must not jerk it.
  B202 THE SERVO's TARGETS THROUGH A BLEND, MEASURED (R2d2's one approximation). The learner blends the encoded
     targets on the line; the servo blends the joints' coordinates, a ball along its arc. On the night's records:
     the largest gap between the two over the blends recorded, per joint. Small against the noise the world model
     already learns through, nothing to do; large, the tables keep the coordinates too and the learner blends them
     as the servo does (`robot.interpolatePose` per joint, then `encodeTargets`).
  B203 A START's CLOCK AS THE PLACE TO IMAGINE THE REFERENCE (B200 generalised). Every reference event is a clock's
     change - a skip a jump of the playhead, a blend a new leaving playhead and frame, a tempo a new speed - and the
     learner now reads everything from clocks it computes itself (`lat_start_clocks`). One kernel could draw any of
     them into a start's horizon by the fleet's rules and seed, with no other change: the policy then trains on
     events in a share of its horizons the fleet cannot afford to give its characters.
  FROM THE FOURTH NIGHT (Nov 27):
  B204 THE WAY BACK FROM A DRIFT (E5, B149; in V17's control). The fourth night's policies stay up from pushes of 4
     and 5 m/s and never come back to the reference a metre or more away: the reward's terms are saturated there, and
     the distance's pull is learned only by starts inside returns, which begin at a fall. A drift is outside Geno's own
     limits while the character stands - the judge watches them already (`Fleet.outside_own_limits`). The device
     says it per world beside the fall (an episode flag), the books keep it per record, and the policy's starts
     inside returns are drawn from falls and drifts alike, under the bounded distance: the pull back from wherever the
     push left it, the reward's precision where it came back to.
  B205 THE REFERENCE MEETS THE CHARACTER (B194's simplest form; after the fifth run, V17). At a drift - or the fall that
     begins an aftermath - the reference's placement moved at once so that its trajectory frame is the character's
     (`placementOnto` on the character's root): the reference goes on with its clock where the character stands, and
     the way back is the pose's alone, as a game engine's animation follows its ragdoll. The opposite answer to the
     goal's "back to where the reference has got to": the fifth run puts the two side by side (02 against 04), the
     probe's pose back the measure they share - the place back is the re-placed reference's in 04.
  B206 A PLACEMENT BLENDED (B205's second form, R2). The re-placement made over a blend's length - the turn along its
     arc, the offset on the line, at the cubic weight - so the root target never jumps: one more placement in the
     clock, the records' fifteen numbers become nineteen.
  B207 THE TRAINING's OWN PROBE (V14, B159). Every push of the training a sample, not the top fifth's alone: each
     world keeps its last push's speed band and the decisions since it, and its fall, its drift and its return are
     counted in that band - 70,000 pushes an hour of training, beside the probe's few hundred a judgement, without
     the watch that blocks the next push.
  B208 THE EXCESS JERK RATIO (V14). The bodies' jerk - their velocities' second difference over a decision squared,
     averaged over the bodies - over the reference's own over the same frames: 1 is the mocap's own smoothness, and
     the 60 Hz difference's noise is in both. Over a push's follow, through a blend, and in plain tracking.
  B209 SPARC ON A RETURN (V14's second form). The spectral arc length of the root's speed over the return
     (Balasubramanian et al.): the motor-control measure of smoothness that the difference's noise does not swamp.
     If the jerk ratio proves too noisy to rank runs.
  B210 THE PUSH's DIRECTION AGAINST THE HEADING (V14, B155). The probe's pushes four to a start - ahead, behind, left
     and right of the character's heading - read apart: which way the policy cannot come back from, and four times
     the pushes for the shares' errors.
  B211 THE GET-UP UNDER PUSHES. The training's falls under pushes are the get-up's (every 12 to 17 s against 40 to 140
     on the other clips): pushes on a body near the floor. Pushes given only where the reference's head stands high,
     as the probe's are - or the get-up's pushes read apart in the log, so the clip that falls is not the one whose
     falls hold the brake.
  B212 THE STUDENTS' SILENT LOSSES (F0, F1). Through the fourth night every student's loss columns stayed zero and
     every judgement found it at the servo's level: whether the student's updates ran at all - their dispatches in
     the round, their weights' change - before any flow run. READ (turn 37): they ran - FlowDPG's gradient fell
     threefold through 10's run, the silent columns are the other teachers' - and the students learned the pose (3.2
     degrees, the policy's 3.5) and not the balance (16 cm, a fall every 2.6 s, sooner than the servo's 3.4). THE
     CHECK THAT DECIDES: beside the judged policy, the student's action at the same states - its mode's distance to
     the policy's action, in action units (F0's bar 0.05). Small there, the failure is the copy's never acting (B236);
     large, the judge's student is not the kit's - its condition or its weights read otherwise on the host.
  B213 THE BRAKE BY THE PROBE's RULE (E3, V15). The brake counts a watched push come back by the training's rule, the
     fall; by it the top opened to 5 m/s by iteration 2,000 while the probe's returns stopped at 2. Counted by Geno's
     limits too - kept, drifted and back, drifted for good - the top would hold where the way back is being learned.
  B214 THE RETURN's HORIZON (B166; after V17's run). Without the critic the horizon is all the policy sees, and a
     return from a hard push takes one to three seconds: 40 decisions (1.33 s) for every start - the fourth night's
     26 learned at the repeat's edge faster - and for the starts inside returns alone if the world model's error over
     40 steps costs the tracking.
  B215 THE FLUID SPEED's CURRICULUM (V14, E3). The top of the pushes held at the fluid speed and a margin - not at
     the come-back share of the fall - so the training's hardest pushes are the ones just past what it returns from
     fluidly.
  FROM THE PROOF OF PLANS AND A FLOW (Nov 27; V17, the fifth run):
  B216 THE TILTED DISTRIBUTION, NOT ITS MEAN (L3's theory). MPPI's weights estimate q* proportional to q exp(S /
     lambda); its plan is the mean of q*, and a Gaussian taught plans learns that mean again across states. A flow
     taught samples of q* learns q*: the candidates drawn in proportion to their weights - resampled systematically,
     M of C, so that plain flow matching on the drawn ones learns the weighted distribution with no weight in its
     loss - or the favoured quarter (B218). Either way the flow is taught what the planner found, not what it averaged.
  B217 ONE FLOW, TWO SAMPLERS: THE AVERAGE's PRICE FOR FREE (L3a). One Euler step from any noise lands on E[a | c]: at
     t = 0 the path's point is the noise, independent of the target, so the best velocity there is the conditional
     mean less the noise. The flow judged with its K steps and its noise held, and with one step: the same weights,
     the same training, the gap what averaging the modes costs - no second run, no second network. And the judge's
     zero noise reconsidered: from two modes symmetric about it, the path from the noise's origin ends between them,
     by the symmetry - so the flow's judge draws its noise and holds it (B223).
  B218 THE FAVOURED CANDIDATES' RECORDS AS THE FLOW's DATA (F2's examples). The candidate ring already keeps every
     candidate's lookahead - its states and actions, every decision - and marks each planner's best quarter
     (`favourBestQuarter`). The flow's batch is drawn from the favoured records: conditions gathered as the policy's
     starts are (`lat_gather_policy_starts` over the candidate ring), targets the records' raw choices - the action
     filter's inverse, exact, on the record's applied action and the one before it. Real physics; every decision of
     the lookahead, H times the first knot's data; several ways back from one state wherever the favoured split. The
     favoured quarter is CEM's elite set, q cut to its best quarter: a hard tilt, with no temperature to set.
  B219 GENO's LIMITS AS A POTENTIAL (L1). The candidates' score: the reward, discounted, less the loss's cost, plus
     gamma^H Phi(s_H) - a potential's shaping, telescoped (Ng, Harada, Russell 1999): a terminal value that changes
     no optimum. Phi is minus the three numbers whose thresholds make Geno's limits, each bounded and each worth, at
     its limit, ten decisions of the reward's best (50): the root's distance to the reference's (the limit 1 m, the
     bound 3), the heading's error (a quarter turn, the bound a half), the head's height below the reference's (25 cm,
     the bound 1 m). The judge computes all three for every world every decision (`Fleet.outside_own_limits`). Far
     from the reference, where every term of the reward is saturated, Phi still ranks the candidates: closer, turned
     toward it, higher. In returns only; on the reference the reward alone, as before.
  B220 WIDE AT A RETURN's START, NARROW AFTER (L2). A return's first replan drawn at three or four times the usual
     spread - to find a second way, not to refine the first - and the replans after it at the usual spread about the
     way followed: annealing, as DIAL-MPC anneals its sampling noise for legged MPC (Xue et al. 2024). The rounds'
     share of the spread exists (`round_spread_share`); a return's first replan needs a spread of its own.
  B221 THE PLAN FOLLOWED IS THE BEST CANDIDATE LIVED (L1). From the planner's state through deterministic physics, the
     best candidate's actions live exactly the trajectory that was scored. MPPI's mean was never lived, and in
     contacts the score is not smooth between two candidates that came back. With rounds, the last round's mean is a
     candidate (candidate 0), followed when it is itself the best: the plan followed is always a lived way back.
  B222 THE FLOW AMONG THE CANDIDATES: THE LOOP (L4, F3 in the physics). Half of a replan's candidates the flow acting
     in their worlds, each with a noise held over the lookahead; the other half drawn about the policy, so that new
     ways keep entering. The favoured among both halves teach the flow; a flow candidate followed is the flow acting
     with its noise until the next replan. The flow proposes what it knows, the physics chooses, the flow learns the
     chosen - MPO's E-step by the physics, its M-step the flow's fit - and the search needs no density of the flow:
     the flow is both the proposal and the prior, the favoured its tilt.
  B223 THE NOISE HELD, THE MODE KEPT. The flow's map from noise to action is continuous in the state: a noise held
     keeps the flow on one way back as the state moves, until the state crosses the line between two ways. The acting
     flow draws its noise at a return's start and holds it - the existing correlation times
     (`noise_correlation_seconds`, `flagged_noise_correlation_seconds`) are this - and the judge's flow does the
     same (B217). A noise drawn afresh at every decision may hop between a step left and a step right.
  B224 THE FLOW OF PLANS (after B222). The flow's output the plan's knots - a chunk of H decisions - instead of one
     decision's action: the planner's own representation, so that a flow sample is a candidate as it is, the planner
     warm-starts from the flow's chunk, and acting from a chunk commits to it for the replan's interval (Diffusion
     Policy's action chunks, Chi et al. 2023). The flow's output a knot count times wider.
  B225 THE SEARCH IN THE FLOW's NOISE (after B222). Once the flow holds the ways back, search its noise: MPPI over the
     held noises of the flow's candidates and their weighted mean in noise space, every candidate a behaviour the
     flow knows - DSRL's steering of a diffusion policy through its noise (Wagenmaker et al. 2025). Within one cluster
     of noises an average stays on its mode, which an average of actions across two ways does not.
  B226 THE RETURN LANE (L1's starts, the planners' characters). A fifth of the episodes begin inside a return -
     FALLEN, the get-up clip's lying frames under a standing reference of another clip; DRIFTED, the reference's pose
     placed 1 to 3 m away in a random direction - beside V13's pushes; every return live to a deadline of 6 s (V14's
     place back). The planners go to the characters in a return's first 1.5 s - pushed, fallen or drifted - the
     farthest from their reference first: the moments that decide the way back. The fourth night's choice, among
     those still holding their reference with a lost one last, is the opposite.
  B227 THE MODES COUNTED (L2, F5). At a replan, the favoured candidates' first knots, centred; their principal
     direction by a few power iterations; the split by the sign of each projection on it. A SPLIT when both sides hold
     a quarter of the favoured or more and their means lie further apart than twice the spread within the sides - a
     bimodality test that needs no cluster count. Logged each round: the share of the replans that split; the flow's
     sixteen samples at the same planner's condition, split the same way, and THE COVERAGE - the share of the plans'
     splits the flow's samples split too. "Without collapsing to the average" measured, not asserted.
  B228 GET UP AND WALK BACK IN THE JUDGE (V18). THE FALLEN PROBE: 30 starts from the get-up's lying frames, each under
     a reference of the dance, the walk or the run at a random time, placed on the character - the head back to 0.8 of
     the reference's height held 0.5 s, then the place back, within 6 s. THE DRIFTED PROBE: the reference's own pose
     placed 1, 2 and 3 m away - ahead, behind, left and right of the heading - the place back within 6 s, its time,
     the root's path over the straight line, the jerk. Shares and median times, by distance.
  B229 THE REFERENCE AS A PLAN (B194, B196; after the fifth run). A candidate chooses a temporary reference - a walk
     clip placed toward where the reference has got to, a get-up's frame matched to the fallen pose - and the tracker
     follows it through the physics; the best is followed, and the home reference blended back in at its own time
     once near it. The search over a handful of choices, not seventy actions; the motion the mocap's own; the flow
     learns the actions the tracker took, so that it walks back without the swap. A game engine's locomotion to a
     target and its get-up animations, made physical. Needs a home playhead in the clock.
  B230 THE MINORITY MODE KEPT IN THE DATA. Drawn by weight, a dominant way back fills the batch. Drawn stratified
     across B227's two sides - a quarter of the batch at least from each side of a split - the flow sees the second
     way often enough to keep it: its target no longer q* but q*'s modes balanced, more exploratory, and the loop's
     proposals keep both.
  B231 THE TEMPERATURE BY THE EFFECTIVE SAMPLE SIZE. For B216's resampling: lambda set per planner so that the
     weights' effective sample size is a quarter of the candidates, as CEM's elite share - every state teaches alike,
     whatever its scores' scale, and the tilt's step is bounded (MPO's bound on the step's KL, by another name).
  B232 THE GAUSSIAN TAUGHT THE FLOW's MODE (05). The Gaussian cannot hold two ways back, but it can hold one chosen
     consistently: the flow's sample from one fixed noise - a choice of mode continuous across states - as the
     policy's target at the returns' states (`Resident.trainPolicyOnFlowMode`, built for teacher 2's ring). The
     plans' mean taught to the Gaussian averages the ways; the flow's mode taught to it picks one.
  B233 THE FLOW's BATCH, HALF AND HALF. Half the favoured records (the ways back), half its copy of the policy on the
     ring's real states (the tracking): the flow judged alone must also track once it is back. FlowDPG's improvement
     of the copy (F1) off in the fifth run: one change of meaning at a time (C4).
  B234 THE PLANNER AS ITS CANDIDATES (after the fifth run). A planner owns its C worlds: they step in the fleet's own
     dispatches, each with its plan, and every H decisions all C are set to the best one's state - the character is
     whichever of its worlds lived best. No lookahead's dispatches of its own (the fourth night's 21 s a round); the
     candidates cost their worlds' compute only; the books follow the best world's records. A beam search of width C
     and depth one through the true physics, in the fleet's own time.
  B235 THE GET-UP's REFERENCE AT A FALL (B229's rule, before its search). At a fall inside a return the reference
     blends to the get-up's frame nearest the fallen pose, placed onto the character, and at the get-up's end blends
     back to the home reference at its own time: the plans refine a get-up the tracker already knows, instead of
     discovering one against a standing reference's pose.
  B236 THE FLOW's LANE: DAGGER FOR THE STUDENT (B212's lesson; F2's DAgger and F4's first form). A sixteenth of the
     characters acted by the flow alone, on the device, its noise held; their records real, in the ring; the flow's
     targets at their states the policy's own action (the copy) and the planners' favoured candidates where they plan
     from the lane. A behaviour-cloned student's errors compound with the horizon, quadratically; taught where it
     goes, linearly (Ross, Gordon, Bagnell 2011). The lane's falls are returns too - the states it exists for.
  B237 THE COPY ON REAL STATES. F0's student copies the policy on the imagined rollout's states, the world model's -
     five sixths of the physics' answer a step. Taught instead on the ring's real records, the policy's action there
     computed by the kit: the states the flow will act from, its own lane's among them.
  B238 THE FLOW AS THE PLANS' STYLE. Candidates scored also by how near they stay to the flow's samples at their
     states - its copy of a policy that tracks mocap - so that the plans' ways back keep the motion's style: AMP's
     discriminator, replaced by a flow that knows the motion. After the fifth run.
  B239 THE DIRECTION BACK IN THE GOAL. A reference 3 m away, read as a root target 3 m away, lies outside every range
     the networks were normalised on. The goal's root target as a direction in the character's frame and a bounded
     distance, d / (1 + d): a reference far away reads "that way, far", inside the range learned near it.
  B240 THE DRIFT's CURRICULUM. The drifted starts' distance opened from 0.5 m to 3 m as the walk-backs succeed, and
     braked as the pushes' top is (E3): the walk back learned just past the distance it already comes back from.
  B241 HINDSIGHT PLACEMENTS (Andrychowicz et al. 2017's relabelling). A walk back that ended 0.8 m short is a walk
     back to a reference placed 0.8 m nearer: the window's placement relabelled at the gather so that its end point is
     the reference's. Every walk a return to somewhere, the direction back learned from all locomotion.
  FROM R2d3 (Nov 27, turn 38):
  B242 THE WORLD MODEL's REFERENCE, BOTH AIMS. Within a decision of two physics steps the servo aims at two
     references - a step ahead, then the decision's end - and the world model's reference columns hold the second
     alone (`lat_gather`'s REFERENCE columns). Given both, or the mean of their targets, it reads what the servo did,
     not a half of it: the model's five sixths of the physics' answer may be partly this.
  B243 THE CPU LEARNER's REFERENCES ON THE CLOCK. The CPU reference learner (robot_policy's views, robot_world's
     references) and the model planner's tables read the clip's integer frames ahead of `Fleet.frame` - another
     reference than the fleet's at a speed or through a blend. Each refuses the speed range and the blends where it
     is used, or reads its references through `Fleet.clockCarried` - one definition of where a reference will be.
  B244 A CANDIDATE's REFERENCE IN ITS CLOCK (for B229, B235). A candidate world carries its planner's clock, and a
     blend begun in it at the replan - a walk clip placed toward the reference, a get-up's frame - is a reference
     of its own, stepped by the same clock as every world's; `clockCarried` says where it will stand at the
     lookahead's end without stepping a world. The clock R2 built is the action space B229 needs.
  B245 THE GOAL'S HORIZON FROM THE CLOCK. With the goal one clock carried a decision on, a goal window (A7) is the
     same clock carried two, three, four decisions on - through the blend the character is in - and the policy reads
     where its reference is going over the next tenth of a second as the learner gathers it, at no new cost of truth.
  FROM B212's CHECK (Nov 27, turn 39):
  B246 THE GAPS BY PART. The student's gap split by the action's parts - the joints' offsets by limb, the stiffnesses
     - so a copy that loses its balance says where: the ankles' and hips' small corrections, or everything alike.
  B247 THE LANE OPENED BY THE GAP. The flow's lane (B236) a share that follows the student's gaps: wide while the gap
     after the first second is many times the first second's - the copy drifting where it acts alone - and narrowed
     as the two meet, the DAgger lane costing the training only while it teaches.
  B248 A NOISY TEACHER FOR THE COPY (DART, Laskey et al. 2017). The copy is taught where its teacher goes; noise
     injected into the teacher's own acting widens where that is, toward the states the copy's errors will reach. The
     real starts already carry the exploration's states; the share of starts drawn just after a large exploring
     action, or after a push, is DART's dial without a lane.
  FROM THE FLOW's LANE (Nov 27, turn 40):
  B249 THE LANE's STARTS FOR THE STUDENT ALONE. The student's examples are the policy's starts, where the lane is its
     share of the characters - a sixteenth of the examples from the states the student reaches. A batch of its own
     for the student, half from the lane's records, would weigh DAgger's data as DAgger does: the learner's own states
     a growing share of what it is taught.
  B250 THE LANE IN RETURNS ONLY (with B226). Acting for its characters everywhere, the lane costs the training a
     sixteenth of its tracking; acting only through returns - from a push, a fall or a drift until back - it is taught
     exactly where the flow is meant to earn its place, and the policy keeps the tracking it is best at (the merge's
     rows of section 8).
  B251 THE LANE's NOISE AT A RETURN's START. The drifting noise redrawn whole when a lane character's return begins,
     and held through it at the planners' longer correlation (`flagged_noise_correlation_seconds`, 2 s): one way back
     chosen per return, as B223 asks, rather than the half-second drift of plain acting.
  FROM THE PROBE CORRECTED (Nov 27, turn 41):
  B252 PAIRED PUSHES, PAIRED VERDICTS (L1 to L4's statistics). Every probe pushes the same starts the same four ways
     at the same speeds, from states the deterministic physics makes alike: two controllers' outcomes are paired push
     by push. Their difference is decided by the discordant pairs alone - the pushes one came back from and the other
     did not - McNemar's test: with b and c the two discordant counts, (b - c)^2 / (b + c) against a chi-squared of
     one degree of freedom. Where two independent shares of 132 pushes need a gap of about 12 points to show, pushes
     that mostly agree show a gap of a few. Each push's outcome in the log for it: a letter a push in each band's
     line (kept, returned, not, unresolved; its fall beside), 33 letters a band.
  B253 THE PROBE's STATES AS THE PLANNERS' EXAM (L1 without a run). The judge's states at each push, saved, given to
     the physics' planners on the CPU twin: from the very states the policy failed from, do the plans come back? A
     planner's outcome paired with the policy's (B252) is L1 in its cleanest form - one state, one push, two
     controllers - and costs no training run; its favoured candidates at the first replan are L2's test (B227) on
     states known to need a way back.
  B254 THE WEAK SIDE PUSHED MORE (E3, B210). The training's pushes drawn round each character's heading rather than
     the world: the direction the newest probe finds hardest given half the pushes, the other three the rest - the
     curriculum aimed at the side the policy cannot come back from, as ADR aims at its boundary.
  B255 THE LOSS's TIME AND THE FALL's (V15). The decisions from the push to the loss and from the push to the fall,
     summed per band: a drift that ends in a fall reads apart from a fall at once, and a policy that keeps its feet
     longer while lost is learning balance where it has not yet learned the way back - L1's first sign before any
     return.
  FROM INSTANTTRACK v1.4 (Nov 27, turn 42; section 3):
  B256 RETURN STARTS WHERE THE RETURNS FAIL (InstantTrack's evaluation-guided starts, T8, for the return lane). Each
     judgement's probes give, by kind - pushed by direction and speed, fallen, drifted by distance and direction - the
     share not come back from; the return lane's kinds drawn in proportion to their failures, a share of them (their
     0.15), the rest uniform: the lane spends its starts where the way back is still missing, as their sweep spends
     its resets in the 10 s before the deployed policy's first failures.
  B257 THE SWEEP ON THE DEVICE (InstantTrack v1.4's active sweep). A few of the device's worlds, apart from the
     training's, act with the judged average and no noise, each begun 4 to 9 s before a tile of a clip so that it
     arrives in its own drifted state - the failing tiles first, then the longest unprobed - their first failures
     decayed 0.7 a sweep and spread over the 10 s before each as the starts' focus. The deployed policy's failures
     found every few minutes instead of every 500 iterations, and on the device's clock, not the CPU's.
  B258 THE MIRROR's TWO WAYS (L2, L3; InstantTrack's mirrored world-model batches). The favoured candidates taught
     to the flow with their mirror images - the sagittal reflection of states and actions, left and right swapped -
     so every way back is learned with its twin. Near a symmetric state - standing, pushed straight ahead or behind -
     the two land at nearly one condition: the split L2 looks for made certain by the body's symmetry, and the flow's
     coverage of it L3's cleanest test, its one Euler step falling between a step left and a step right.
  B259 THE BOOST's END BY THE RETURN (InstantTrack's and BlinkMimic's `--lr_decay_ret 0.75 --lr_decay_by 1400`). The
     policy's boost of 4 ramped away once the training's normalised return reaches 0.75, at round 1,400 at the
     latest: a run that learns fast leaves the boost when it has done its work, not at a round set for the slowest.
  B260 THE RATE ANNEALED FOR THE TRACKING ALONE (InstantTrack v1.3's anneal, not adopted as it is). Their policy's
     rate annealed to a tenth once the target is reached stops the deployed policy drifting across borderline clips,
     and would stop the returns' learning with it. Annealed only for the windows near the reference - the returns'
     windows at the full rate - the tracking would hold while the way back goes on learning.
  B261 THE RESET's NOISE (SuperMimic's, InstantTrack's `reset_*`). Every start off its reference by a little: the
     root 5 cm and 0.1 to 0.2 rad, kicked 0.5 m/s and 0.5 to 0.8 rad/s, the joints 0.1 rad. A small push at every
     start, the policy's first decisions always a short return; beside V13's pushes it adds little, so it waits.
  B262 THE ROUND's OVERLAPS (InstantTrack v1.3 and v1.4: +7% and +8%, then +15% for v1.4's three - a third in all).
     The collection one round stale - acting with the round's first weights while the updates run; the world model's
     updates beside the policy's, which imagines with the world model of the round's start; the sweep beside both.
     The host's barriers follow each dispatch's reads and writes instead of one barrier between everything: the
     largest lever left on the round's 2 s, after the run.
  B263 THE GOALS ENCODED IN ONE BATCH (InstantTrack v1.4, for A7). The goal window's encoder runs once over every
     imagined step's goals before the rollout - they depend on the reference alone - off the rollout's serial chain.
  B264 THE VERDICTS FIXED BEFORE THE RUN (InstantTrack's method). The number of paired comparisons, the test (a
     sign-flip test on paired outcomes, McNemar's on paired pushes, B252) and the bar written in the recipe's header
     before the night: their v1.4 stopped at its fifteen pairs fixed in advance, its gain reported as a trend at
     p = 0.10. A link of the proof is read by the test named before its run, or not at all.
  B265 THE WAY's SIGNATURE (L2 and L3 on the returns themselves). Each fallen start's line records which way it got
     up: the side it rolled to (the sign of its root's turn about its long axis before the head rose above half the
     reference's) and its turn from its lying heading when it got up. Over the probe's fallen starts the ways'
     spread: a flow that keeps the plans' modes gets up several ways, a Gaussian one way or none - a fall between two.
     L3 then reads on the judged returns, not only on the labels' split (B227). Two numbers on the line.
  B266 THE PLANNERS ON THE PROBE (L1 measured where L3 is judged). The returns' probe with turn 46's planners as its
     controller, on the judge's own starts: how often plans get up and walk back, against the policy and the flow on
     the same starts - L1's number, and the ceiling of what L3 can copy.
  B267 THE LANE's DRAWS FROM THE PROBE. The return lane (44) draws its kinds, distances and directions in proportion
     to the newest probe's failures - the variants least often back drawn most - so the plans search where the policy
     cannot yet return: BlinkMimic's starts before recent failures, and InstantTrack's evaluation-guided starts, made
     for returns.
  B268 THE PATH IN THE REFERENCE's FRAME. The path measured in the reference's moving trajectory frame
     (`rbt.trajectoryOf` of its root), not the world's: beside a walking reference a drifted start walks forward with
     it as well as back to it, and its world path is long though it went straight back as the reference sees it. Its
     straight line is then the distance it was put away; a ratio of 1, a walk straight back.
  B269 THE JERK OVER THE TWIN's. A return's excess jerk over its twin's: the policy's own jitter divided out, so a
     return as smooth as the policy's tracking reads 1 whatever the tracking's own jerk.
  B270 FACE UP AND FACE DOWN APART. The lying frame's root up axis says whether the body lies on its back or its
     front; the line records it and the report splits by it. Getting up from the back and from the front are two
     searches, and a learner may find one and not the other.
  B271 THE FLOW ACTOR UNDER V9's OBJECTIVE (found packing the fifth run). The flow that acts for every character is
     refused with `policy_objective` `.super_mimic_reward`: FlowDPG, the model planner and the value tail score by
     SuperTrack's distance. For a flow to act and learn the plans on the foundation, its teachers score by SuperMimic's
     reward - FlowDPG's step down the reward's gradient through the world model, the plans' advantage in the reward's
     units, as the physics' planners already score - and the refusal goes. Until then the student and its lane
     (B236) are the only flow on the foundation, and it learns from the policy alone.
  B272 THE DRIFT WITHIN THE AFTERMATH's REACH. A drifted start the aftermath cannot walk back from teaches only the
     loss: at a walk of 1.2 m/s, a 2 s aftermath reaches 2.4 m. The drift's most distance bounded by the aftermath's
     reach - min(metres_max, 1.2 m/s x the aftermath's seconds) - or the aftermath of a drifted episode its own, long
     enough for its drift.
  B273 THE DRIFT TURNED TOO. A drifted start whose reference is also turned about the vertical, up to a quarter turn
     - the task's second limit: the way back both a walk and a turn, as a push that spins the character makes it.
  B274 THE DRIFT's DIRECTIONS WEIGHTED BY THE PROBE. The direction drawn among the probe's four against the heading,
     each weighted by how often the newest probe's drifted starts that way did not come back (B267 for the drift):
     behind and to the sides, likely harder than ahead, drawn more.
  B275 FIXED (Nov 28): both sides book a fallen episode under its drawn moment's bin (the fleet's
     `placeReferenceOnCharacter` via `startBinOf`; the device's `begin_reset` from `drawnStartMoment`). WAS: A FALLEN
     EPISODE's CURRICULUM BIN. A fallen episode begins on the lying clip's frame, so its return is booked
     in the lying clip's bin: the get-up's bins grow hard by the share of fallen starts, and the curriculum draws more
     ordinary starts there. Its bin should be the drawn moment's (the reference it is judged against), or none - a
     fallen start is the lane's, not the curriculum's.
  B276 THE LANE's COUNTS ON THE DEVICE. BUILT as a draw, not flag bits: the host makes each new episode's kind again
     (`rbt.drawStartKind`) and the fleet books the returns by kind. Still open: the books' share of the policy's
     starts inside returns, by kind (44's CHECK) - the ring's windows tagged with their episode's kind.
  B279 RETURNS BY KIND AS THE LANE's OWN CURVE. The lab's curves read `fallen_returns / fallen_starts` and
     `drifted_returns / drifted_starts` per window of rounds: the training-time twin of the probe's "back" share, at
     every round instead of every judgement - the first place a flow that learned from plans would show it.
  B280 KIND-AWARE EXPLORATION. A drifted or fallen episode is where the policy most needs to find a way, not to hold
     one: its exploration noise could be raised for the episode's first seconds (the kind is known at the start), and
     the plans' candidates (B219) given to such episodes first.
  B277 THE FALLEN START's REFERENCE ALREADY STOOD UP. The drawn moment begins standing while the character lies: the
     first second's tracking terms are all loss. A fallen episode's reference could instead begin as a blend from the
     lying frame into the drawn moment over the get-up's own length (the blends of V13, from the character's pose),
     so the reward says "rise" before "walk" - the plans of B219 would then search the getting up against a reference
     that itself gets up.
  B278 LYING FRAMES FROM EVERY CLIP. One run of frames in one clip is the get-up's way down only; the lying table
     could hold every clip's runs under the bar (face down, on the side, on the back), each drawn by its length -
     variety in how the character lies is what the plans need to find several ways up.
  B281 OLD COPIES AS PROPOSERS. A judging copy is a whole frozen policy (and flow) for the price of its weights. Keep
     the last few judgements' copies and let a return's replan draw a share of its candidates about each - policies of
     different ages tend to have found different ways up, so the plans start from several modes, not one (B220's wide
     draw, with structure). The flow then learns from candidates whose modes are the policy's own history.
  B282 THE PROBE AS A LANE CONTROLLER. Off the clock, the returns' probe can run more often on a copy; its back share
     by kind (fallen, drifted by distance and direction) could set the lane's shares and the drift's range for the
     next rounds - more of the starts the newest copy cannot come back from, as BlinkMimic's curriculum does for
     frames.
  B284 JUDGE MORE OFTEN, NOW IT IS NEARLY FREE. With the judgement off the clock, a judgement every 1000 rounds
     costs the run nothing but a core: the curves of the returns' probe (back share by kind, path ratio, excess jerk)
     get three times the points, which is what a paired verdict between runs needs.
  B285 THE JUDGE's THREAD AS THE PLANS' AUDITOR. The same thread could replay a sample of the round's planned returns
     with the policy alone from the same states: the share of plans the policy already matches says how much the
     flow still has to learn from them - a direct reading of "learns from the plans without collapsing to the mean".
  B286 FOUND BY TURN 46: THE HOST TESTS' MEMORY GROWS FROM SCENE TO SCENE. Under lavapipe each planners scene peaks
     at 3.9 GB alone ("at a share of 0" at 5.8 GB), but run one after another in one process the memory never comes
     back: with glibc made to return it (MALLOC_TRIM_THRESHOLD_=0) a floor of 2.8 GB stays after the first scenes,
     and "planners around the policy" is killed at the sandbox's 6 GB. Each passes alone. To find: what a scene keeps
     after it ends - the shared device's pipelines, a pipe or a sim not deinitialised, lavapipe's caches.
     FOUND AND FIXED (Nov 28): a scene's released objects waited for the NEXT scene's first submit to be destroyed,
     so its memory overlapped the next scene's uploads. `queueWaitIdle` now reclaims what the finished submissions
     held (`retireCompleted`), and each host test waits for the queue when it opens the device: the seven planners
     scenes pass together, peaking at 4.8 GB. `Statistics.memory_allocations` added. STILL IN THE SANDBOX: the whole
     suite loses two scenes to its 6 GB limit - "robotgpu training smoke" needs 6.1 GB alone, and "one device, two
     pipelines" (4.8 GB alone) meets a floor of lavapipe's and glibc's retained memory - and the coverage check then
     misses their 66 kernels. Not seen on a machine with the memory; in the sandbox those run alone.
     FIXED FOR ANY MACHINE (Nov 28): a native pipe's pipelines are made at their kernel's first dispatch
     (`PipelinesMade.at_first_dispatch`, `Gpu.pipelineOf`): lavapipe holds some 15 MB a compiled pipeline, and every
     pipe compiled all its kernels - the simulator's 66, the kit's 163 - while a scene dispatches only some. Alone,
     "one device, two pipelines" 4.8 -> 1.8 GB, "robotgpu training smoke" 6.1 -> 2.9 GB, "planners at a share of 0"
     5.8 -> 2.3 GB.
  B287 THE BOOKS KEEP A RETURN's LABELS. `LabelBooks` drops every label after a loss, for planners that searched
     with the reward alone, whose plans far from the reference were the best of noise. With the potential in the
     score (B219) a return's plan is a way back ranked by how far it gets: the books should keep a return's stretch
     when its plan's potential rose over it (the character got closer, turned toward, rose), and drop it otherwise -
     the lane's states then teach the policy what to do on the floor.
  B288 THE POTENTIAL AS THE RETURN's CLOCK. A return lasts 6 s whatever happens; one whose potential has not risen
     in two seconds is stuck (lying still, walking the wrong way). Its planner could be given to another, and the
     character's aftermath cut short - fewer wasted decisions in the ring, more starts.
  B289 THE FAVOURED BY MODE, NOT BY RANK. With the potential in the score a return's candidates spread over hundreds,
     and the favoured quarter (B218) would be the few that went the one best way. Cluster a replan's candidates by
     where they ended (the root's offset from the reference, its heading, its height: the potential's own three
     numbers) and favour the best of each cluster: the flow is then taught every way back the plans found, each by its
     best example - the averaging the flow must not do is not done for it by the selection.
  B290 THE POTENTIAL's GAIN AS THE RETURN's EXAMPLE WEIGHT. An example from a return (teacher 2's, the favoured
     candidates') weighted by how much the potential rose over its stretch: the flow learns most from the stretches
     that made the most progress back, and nothing from those that went nowhere - a soft version of B287's rule.
  B283 FOUND BY TURN 45, FIXED: THREE SLOW TESTS FAILED, EACH A TEST GONE STALE. "Zero weights ARE the servo" zeroed
     the live weights while the judge plays the judged ones (the slow average, which starts as the seeded policy): it
     now zeroes both. "Planning keeps to its frame" and "a planning character acts from its own plan" compared a
     slot's action with the chosen one while the action filter (0.25 by default) blends it in: they open
     the filter for the compared steps. The first also relied on the pushed character still planning 49 steps
     later; it is pushed again and stepped until it plans. RULE (Simon, Nov 28): a failing test is fixed first -
     the code, the test, or the test removed; slow tests run rarely, and what they find is used.

## 17. Journal

v4's journal (Nov 22 - Nov 25, turns of the first check, S4, the three nights' packages, S7, B107, the report's bar)
is in its archive.

- Nov 25 (night): TURN 12 - v5. Simon: "One thing i would like to try is tests that focus on trying to repro
  efficienttdmpc, even not doing supermimic at all and just trying to get out planning through world model as good as
  possible. And maybe one run that focusses to flowdpg: maybe there is a way to get a flow policy to learn directly
  from plans, or directly from a supermimic imagined trajectory. I would like to get individual component proven to
  work. Including novel ways to use the skip model. Look at the plan. Organise it better, make it more precise. Try to
  find the best way to implement these ideas".
  - v4 (3,451 lines) archived whole; v5 organised by component - the method (section 1), the map (2), the tracks A, P,
    F, J and E (3 to 7), the order and the fourth night drafted (8), the nights' evidence (9).
  - READ for it: the physics teacher and the model planner (their forms, scores and capacities), EfficientTDMPC's agent,
    kit and Geno environment, the flow actor and its teachers, both skip models and their columns.
  - FOUND: under the reward the learner refuses the planners, the teacher, the flow actor and the policy through skips
    (A6) - so every component of P, F and J moves its part to the reward as it is built. The physics teacher already
    scores by the reward. DECIDED: the planners score by the reward (V6).
  - THE DESIGNS: P0, MPPI on the true physics about the servo, as the ceiling of planning, with P1's cross-score lane
    inside it; P3, EfficientTDMPC itself through the trainer; F1, a whole-action student flow learning from the
    imagined rollouts' improved actions, riding along in the control (F0 its eta 0); F2, the flow from the physics
    plans' weighted candidates, then DAgger; J0 riding along in the control; J7 the decider; J8-J13 new uses.
  - CODE: the three comments that cited this plan's sections reworded (no plan numbers in code).
  - Brainstorm: B114-B125.
  - NEXT: the third night's reading when its files come; otherwise P0's first turn.
- Nov 25 (night): TURN 13 - P0's FIRST HALF: THE PLANNERS ALONE, THEIR ROUNDS, THE TEACHER UNDER THE REWARD. Simon:
  "Proceed".
  - BUILT: `rbt.PlanningOptions.rounds` and `round_spread_share` - a replan refined over rounds, each later one
    drawn about the last round's mean at a shrinking spread (`Sim.beginRound`, `Sim.chooseRound`; `drawPlan` about a
    centre), in `Sim.replan` and in the trainer's replan, every round a recorded lookahead; `PlanningOptions.alone` -
    every character a planner following every plan whole; under the reward the physics' planners kept (A6).
  - TESTED: the draw about a centre and its reach, about no centre the first round's draw to the bit; a replan of three
    rounds on the twin and on lavapipe; the teacher's and the learner's refusals (robot_lab).
  - TUTOR: "A replan in rounds" and "The planners alone" (robot-mocap); "Rounds" and the alone planners' following
    (robots).
  - Brainstorm: B126-B130.
  - NEXT: P0's second half - the plan's shape as a run option (c), the score as the policy's objective (g), the body
    error in the log (f), the recipes of the curve and their dry runs.
- Nov 25 (night): TURN 14 - P0's SECOND PART: THE PLAN's SHAPE, THE SCORE, THE CHARACTERS' TRACKING. Simon: "C".
  - BUILT: `rbt.PlanShape` and `PlanningOptions.shape`, the simulator made with it (every call of
    `Sim.initGpuTracking` and `initTwinTracking` given its shape); the candidates scored at the policy's discount with
    `PlanningOptions.loss_cost` (300) set by the trainer (`Sim.setPlanScore`), the simulator's defaults the same; the
    log's `character_reward` and `character_body_error` (`Sim.readTracking`); the refusals - the shape's, the cost's,
    a lookahead shorter than the world model's window.
  - TESTED: the replan in rounds at 5 knots over 16 decisions, twin and lavapipe; the planners' and the candidates'
    scenes again at the new defaults; robot_lab's refusals.
  - TUTOR: the plan's shape (robots), the lookahead's score at the policy's discount and its loss's cost (robots,
    robot-mocap), the characters' tracking columns (robot-mocap).
  - Brainstorm: B131-B134.
  - NEXT: P0's recipes - the curve's four points - their layout and dry runs.
- Nov 25 (night): TURN 15 - P0's RECIPES. Simon: "C".
  - BUILT: `examples/geno_lab/recipes/p0_search/` - the four points, `run_p0.bat`, README.txt - embedded by the build
    (`p0_search_<name>`); the layout's check made with the run's plan shape (`--layout` had measured every run at the
    simulator's default shape).
  - TESTED: robot_lab's test of the four (each read as written, taken by the trainer, its dry run taken, the first
    equal to the last field with each point's budget put back).
  - CHECKED: `--layout` at the night's sizes - activations 73%, the ring 5% to 22%, the simulator's per-world floats
    at most 76% (points 2 to 4, 2,048 candidate worlds); the dry runs on lavapipe (the portable build).
  - TUTOR: "The search's recipes" (robot-mocap).
  - Brainstorm: B135-B138.
- Nov 26 (morning): TURN 16 - F1's STUDENT IN THE LEARNER. Simon: "C".
  - BUILT: `FlowSettings.student` - a flow beside the Gaussian policy that never acts: no correction in the rollout
    nor in the fleet's actions, no noise drawn from the learner's stream, no part of the policy file, none of the model
    planner's plans (`Resident.flowActs`). Its rows: the policy's raw actions (`LatentKit.studentActionRows`); its
    condition: [goal | state] and the action applied before; its update: FlowDPG's own after each policy update, the
    path ending at the policy's action, the anchor holding it there. The judge's actor of the student alone
    (`studentJudgeActor`, `HostPolicy.studentRow`). Refusals: an acting student, one without FlowDPG, one with FPO's
    rows; under the reward a student stays.
  - DECIDED: F1's target FlowDPG's own, with the policy's action at the path's end and anchor 1, in place of the
    a*-and-rms target first written (now B139): the reference's, built and checked; the plan's F1 text rewritten,
    with the fixed point - a step of 0.69 alpha times the action's length down the gradient.
  - FOUND: the policy reads the action applied before its decision; a student blind to it could not hold the policy
    (F0) for want of information - so its condition carries it.
  - TESTED: the inertness, to the bit - the world model's and the policy's weights after three rounds with and without
    the student; the student's rows the policy's raw actions, its gradients heard, its weights moved, judged alone the
    action zero at rest and its own after; robot_lab's refusals and the reward's acceptance.
  - TUTOR: "The flow as a student" (robot-mocap 11.13): its rows, its condition, where it settles, a worked example and
    a figure, its judge, its settings.
  - Brainstorm: B139-B144.
  - NEXT: the trainer's judgement of the student into its own file, its columns, F1's recipes and dry runs.
- Nov 26 (morning): TURN 17 - THE STUDENT REVIEWED. Simon: "Review. Make it easy to understand".
  - CLEARER: the flow's role in the rollout one enum, `FlowActor.RolloutPart` (corrects, studies, absent), in place of
    two flags read in an order (`correctsRollout`, `studies`); the flow's condition named by its parts,
    `FlowActor.Condition` (goal, state, applied), in place of a width compared against [goal | state] in the kit and
    on the host; the student its own place on the host (`HostPolicy.student`), so `HostPolicy.flow` is again the flow
    that acts and the policy file's and the corrections' checks read it as before; named locals for teacher 2's rows.
  - CHECKED: teacher 2 and FPO refuse a condition holding the applied action; every flow's training rows assert the
    kit's goal and state widths; the student's noise is fresh at every update (the kit's seed is the update's count).
  - TUTOR: "The flow as a student" rewritten in the order a reader needs it - the question it answers, what it learns
    from, the rule in words before the formula, where it settles with the worked example, why the training is
    unchanged, judging and using it; its flow time named t as in the flow's other sketches.
  - Brainstorm: B145-B146.
  - NEXT: the trainer's judgement of the student into its own file, its columns, F1's recipes and dry runs.
- Nov 26 (morning): TURN 18 - THE THIRD NIGHT READ. Simon: "Results are in. Learn as much as possible. Tweak our
  recipes. Now for the next few turns we can prepare for the next run. We need to test as many new ideas as possible,
  and continue tweaking what we know works. The goal is to increase quality, smoothness of returns from very large
  pushes. small learning time is not really the main goal but still important. New ideas are flow, plan, skip. We need
  to find the best way of merging these ideas".
  - READ: the report, every run's log, judgements and probe, the queue, the profile (section 9).
  - DECIDED: V9 the new foundation (the third night's 02), V10 the critic out, V11 pushes from the take-off, V12 the
    north star's measures.
  - FOUND: J0 cannot ride along V9 as planned - the SkipModel needs the tanh form.
  - TWEAKED: P0's four recipes onto V9's action and objective; the fourth night's first recipes - the control, its
    repeat, the horizon 26, the imagined noise off, P0's point 3 plain and pushed - with their folder, README and
    scripts.
  - THE MERGE and the fourth night drafted (section 8).
  - Brainstorm: B147-B153.
  - NEXT: F1 in the trainer; then the pushes from the take-off.
- Nov 26 (noon): TURN 19 - F1 IN THE TRAINER; THE NIGHT OF 15 HOURS. Simon: "The next night is actually 15 hours. We
  can do 2 hour runs to see if a second hour helps us survive bigger pushes. Continue. We will start the next test in a
  few turns. We have time to prepare more ambitious ideas and go farther in our plan".
  - BUILT: the student judged alone at every judgement beside the policy - the same clips, starts and pushes - its
    lines in `student_judge.csv` and `student_recovery.csv` (`judgeSuperTrackStudent`, `RunFile.student_judgements`
    and `student_recoveries`); the probe's file a parameter of `probeAndRecord`.
  - FIXED: a resumed run lost its probes - `recovery.csv` was rewritten from an empty list at the first judgement after
    a start, the servo's lines with it. Every probe file and the student's now carry across a resume
    (`restoreRunText`).
  - THE NIGHT: 15 hours; the control and the push runs to iteration 3,000 (two hours), judged at the tables' rows and
    then every 1,000; F1's student (alpha 0.1, the policy's width 680) riding in the control, F0's (alpha 0) in its
    repeat. P3 and F2's first form added to the next turns (section 8).
  - TESTED: the fourth night's recipes and the search's (robot_lab); the trainer builds, night and portable.
  - TUTOR: the trainer judging the student (robot-mocap 11.13); the night's recipes.
  - CHECKED: the control's dry run on lavapipe with its student - both judged at iterations 1 and 8, the student's
    files whole (17 and 41 lines against the policy's 25 and 61, the servo's lines the policy's alone), FlowDPG's
    gradient at the student nonzero every update; its judging 312 s against 70 without it (B157).
  - Brainstorm: B154-B157.
  - NEXT: the pushes from the take-off and the report's returns; then returns the policy can learn (B149).
- Nov 26 (afternoon): TURN 20 - THE PUSHES FROM THE TAKE-OFF. Simon: "Continue working on the plan. Maybe we will have
  time to implement and test more things".
  - BUILT: the pushes' beginning (V11) - `Pushes.take_off_seconds`; `PushTop.began_hours`, `beginAtTakeOff` and the
    line counted from the beginning (`lineShareAt`); the training's recent failures (`RecentFailures`, a lower bound
    on its time to failure) told to the fleet each round with its hours (`Fleet.tellTraining`); no push of any kind
    before the beginning on the CPU fleet or the device (`PushRule.has_begun`, the uniform's `push_begun`, the
    decision clock's `pushes_have_begun`); the beginning saved with the run's state (`pushes_began`,
    `pushes_began_hours`) and said at the console. The report's half-way speed by iteration (B154,
    `robot_track.HalfWaySpeed`) and its returns at each run's newest probe, each probe line read whole
    (`RecoveryLog.Line.band`, `RecoveryBand.pool`).
  - TESTED: the top that waits (robot), drawPush before the beginning, the fleet that waits and the twin's pushes
    (latent kit), the beginning saved and refused (resident), the half-way speed (robot_track), the report and the
    pushes' refusals (robot_lab).
  - TUTOR: the take-off, the ramp counted from it (robot-mocap's pushes); the report's half-way speed and returns.
  - Brainstorm: B158-B162.
  - NEXT: returns the policy can learn (B149); the push control's recipe with its take-off at 20 s.
- Nov 26 (afternoon): TURN 21 - THE WAY BACK UNDER THE DISTANCE. Simon: "C".
  - BUILT: B149's first form - the rows of the policy's batch drawn inside returns take, in the reward's backward,
    the gradient of a bounded distance from their goals (`zn_mlp.latBoundedDistanceBackward`): SuperTrack's square
    near the reference, a pseudo-Huber's constant pull past the scale - their roots' poses none; every other row the
    reward's, bit for bit. The flags staged with the policy's starts (`Start.inside_return`, the data's `returns_at`)
    and gathered into the loss's column (`ImaginedRoot.ReturnDistance`); the learner's `return_distance_weight` and
    `return_distance_scale`, refused without returns to learn, under the distance already, or beside the critic.
  - READ: the second night's gradients - SuperTrack's distance 6 to 20, the reward's 0.23 to 0.5 - the weight's scale.
  - TESTED: the kernel against its formula and the formula against central differences, the reward's rows to the bit
    (latent kit); the starts flagged and gathered (resident); the refusals (robot_lab).
  - TUTOR: the way back under the reward (robot-mocap's returns).
  - Brainstorm: B163-B166.
  - NEXT: the push control's recipe - its take-off at 20 s, its returns live and learned under the distance - and its
    dry run; the log's share of the policy's starts inside returns.
- Nov 26 (afternoon): TURN 22 - THE REFERENCE AT RUNTIME, PLANNED. Simon: "I let you decide. Now brainstorm ideas for
  getting the timescale done at runtime instead. And also eventually we will want to have a blending system that will
  at training runtime blend from clip time to cliptime. [...] Make a detailed plan item. We will try to get this
  today".
  - DECIDED: the reward's critic off by default too (`policy_bootstrap` false, V10): the third night's recipes now say
    `policy_bootstrap = true` where they ran it, so they read as they ran.
  - PLANNED: E6, the reference at runtime - the reference a clock evaluated where it is needed, from the clips' joint
    coordinates, its blends in joint space at a cubic weight and posed by the tree's own kinematics; R1 (speeds) and
    R2 (cubic blends) today, R3 to R5 after (section 7, and today's turns in section 8).
  - TESTED: the recipes (robot_lab); the reward's critic, asked for now, and its contacts and limits, now without it
    (resident).
  - Brainstorm: B167-B176.
  - NEXT: R1a, the clock and its evaluation.
- Nov 26 (afternoon): TURN 23 - THE REFERENCE's SKIPS FOR THE NIGHT. Simon: "Ok we will not have time to finish this new
  thing before the next night. Add it at the end of the plan. Now find something we can add to the test. We start in 3
  or 4 turns".
  - MOVED: E6 after the fourth night (section 8's end).
  - BUILT: E7, the reference's skips - robot.zig's one rule (`SkipSettings`, `SkipRule`, `drawSkip`,
    `skipKeepsTheRoot`, three draw purposes appended), the fleet's (`ReferenceSkips`, `skipSettings`, the skip after
    the push in `step`), the device's (`skip_references` in the reset program after `push_worlds`, two uniform rows,
    the `reference_skipped` flag), the host's counts (the skip's length made again from its draw), the log's
    `reference_skips` and `reference_skip_mean_seconds`, the recipe's `skips`, refused by name out of range.
  - THE NIGHT: 10 the push control skipping, in P3's place.
  - TESTED: the draw - its rate, lengths, share back, the clip's ends, never unjudged (robot); the twin's skips the
    fleet's, the same worlds to the same frames (latent kit); the recipes (robot_lab).
  - BUILT, with it: B164, the action rate inside returns - a row learned under the distance has its action rate's
    pairs charged whole, no survival weighing them (`zn_mlp.lat_act_bwd`, `ActionRate.distance_rows_at`): the push
    runs' returns keep the reward's smoothness.
  - TESTED, with it: the rate's pairs weighed and whole, by hand (latent kit).
  - FOUND: the device's compiler has no saturating subtraction (SPIR-V's `sub_sat`): the skip's last frame by a
    comparison. The trainer builds, its kernels with it.
  - Brainstorm: B177-B180.
  - NEXT: the package - 02, 03, 07, 10 - its dry runs and the gate.
- Nov 26 (evening): TURN 24 - THE PACKAGE's RECIPES. Simon: "Continue".
  - BUILT: the push runs' recipes - the push control (02), the push teacher (03), the push control skipping (04), the
    push exploration (05) - and the queue renumbered by importance: the two-hour runs first, the search's, the tweaks
    of 1,000 iterations last (06 to 10). The push runs but 02 without the student, whose judgements cost half an hour.
  - FOUND, in the push teacher's draft: the trouble planners would have been the characters already lost - their loss
    fraction past 1 the largest - whose labels the books drop. Now chosen among the characters still holding their
    reference, a lost one behind every other (`robotgpu_host.troubleHoldingTheReference`, the aftermaths read back with
    the troubles); and the labels reach the policy only with the phases, so 03 is in the second from the first
    iteration, a tenth of its updates on the labels.
  - CHANGED: the exploration's growth with trouble waits for the pushes' beginning (`explore_actions`, the uniform's
    `push_begun`): before the take-off nearly every character is in trouble, and twice the noise everywhere never
    took off (the third night's 12).
  - TESTED: the rank of a lost character, and the replans' planners the check's own ranking with the aftermaths read
    (vk-host-test); the twin's exploration before the pushes have begun, the spread alone (latent kit); the recipes,
    each push run the push control with its change put back (robot_lab).
  - Brainstorm: B181-B184.
  - NEXT: the dry runs - the push runs pushed at once, so that the pushes, the returns, the distance's rows, the skips,
    the trouble's exploration and the teacher all run - `--layout`, THE FULL GATE, the package.
- Nov 26 (evening): TURN 25 - THE FOURTH NIGHT's PACKAGE. Simon: "Ok give me the test package for windows".
  - CHECKED: the push runs' dry runs on lavapipe, pushed from the first round - 02 pushed (the brake holding the top at
    0.51 m/s for an untrained policy), 03's teacher judging 88 plans and keeping 115 labels, none dropped after a loss,
    04 skipping 33 times at 0.22 s on average; no return in 8 rounds, so the distance's rows ran in the tests alone.
    Every run fits the night's buffers (`--layout`): the students' runs at 98.5% of the activations.
  - THE GATE: two stale tests - the log's header counted into 128 names, past which the skips' columns had taken it
    (now a list), and the kit's layout counted without the starts' flags inside returns; both fixed, neither in the
    trainer. The device against the twin, every robotgpu test (vk-host-test, 42): passed.
  - PACKED: `fourth_night.zip` - the Windows trainer, the ten runs in the queue's order, the profile, the batch files.
  - NEXT: the night's report; then E6's R1a (section 8's end).
- Nov 26 (evening): TURN 26 - THE STUDENTS' TABLE; THE REFERENCE AT ITS SPEED, THE FLEET's HALF. Simon: "Proceed. Lets
  try to pick up the speed and test only what is necessary. Be ambitious".
  - BUILT: the report's students against their policies (`RunsReport.writeStudents`): each run's student, read from its
    own files (`ReportRun.studentView`), its policy's line and its own at every iteration it was judged at - the
    judge's numbers and the half-way speed - so the fourth night answers question 5.
  - BUILT: R1a - `rbt.ReferencePlayhead` (an origin, the physics steps since it, a speed; its time steps x speed,
    rounded once, so the fleet, the device and the learner read one frame and phase), `ClipTime`, the reference
    between two frames (`interpolateJointCoordinates`, `interpolatePose` - now the one definition, robot_dance's
    `atSpeed` made of it - `interpolateReferenceVector`, `interpolateReferenceFeature`), `drawReferenceSpeed`.
  - DECIDED, against E6's plan: for speeds alone the reference between two frames is the two frames' TABLES'
    rows interpolated - each body's vectors on the line, its rotation along the arc, the velocities times the speed -
    not the coordinates interpolated and posed by the tree. Every reader keeps the tables it reads now, the device
    needs no kinematics of its own for the reference, and the fleet and the device agree to the bit by one rule; the
    two ways part by the line's error between frames a sixtieth of a second apart, under a millimetre (the test
    below). The servo's targets are the coordinates between the two frames' (`interpolatePose`). The blends (R2) need
    the tree: decided there.
  - BUILT: R1b's fleet - every character on a playhead (`Fleet.playheads`, the frame and phase kept from it at every
    change, `placePlayhead`); each episode's speed drawn (`Options.reference_speed_range`); the servo aiming a step
    ahead at the playhead's speed; the judgement's and the observation's reference between two frames
    (`referenceAt`, `referenceFeaturesAt`, `interpolateState`); a skip begins the playhead again at its frame; the
    clip's end by the playhead (`reachesPast`). At a range of 0 every number as before.
  - TESTED: the playhead, the rules between two frames, the speed's draw (robot); a fleet at 0.8 against the clip
    resampled at 0.8 and played as captured: within a millimetre, a degree and 5 cm/s, the whole frames to the
    rounding (latent kit); the students' table (robot_lab).
  - Brainstorm: B185-B187.
  - NEXT: R1b's device - the playhead in the worlds, the servo's targets, the observation's and the judgement's rows
    between two frames, the speed's draw at a reset; the twin against the fleet at a speed range of 0.2.
- Nov 26 (evening): TURN 27 - THE REFERENCE AT ITS SPEED, THE DEVICE's HALF. Simon: "C".
  - BUILT: every world on a playhead - `reference_origin`, `reference_steps`, `reference_speed`, and the clip time
    kept from them (`world_frame`, `reference_phase`) by one function (`placeWorldPlayhead`): a reset draws the
    episode's speed (`begin_reset`, the uniform's `reference_speed_range` from the fleet's), each physics step moves
    the playhead a step (`advance_frames`), a skip begins it again at its frame. The readers between two rows
    (`ReferenceRows`): the servo's coordinates a step ahead (`reference_targets`), the observation's reference half
    (`observe_reference`), the judgement's and SuperMimic's bodies (`DeviceBodies`, each vector by its kind's rule),
    the policy's goal a step ahead and its root target (`policy_inputs`); the clip's end by the playhead
    (`judge_episode`). `referenceFrameRow` gone. The host's `setWorldClip` begins a world's playhead at its frame.
  - TESTED: the twin against the fleet at a speed range of 0.2 - two characters at 0.8 and 1.2, one knocked off so
    that its next episode draws its speed: every carried number, every observation and every tracking term, bit for
    bit, through twelve decisions (latent kit); every other twin-against-fleet check unchanged; the device against
    the twin, every robotgpu check (vk-host-test).
  - Brainstorm: B188-B189.
  - NEXT: R1c - the records' playheads (origin row, steps, speed), the learner's gathers between two rows (the goal,
    the servo's targets, the roots, the contacts), the books' horizons at a speed; then the baked speed copies go and
    the recipes take a speed range.
- Nov 26 (night): TURN 28 - THE LEARNER READS THE PLAYHEAD; THE SPEED COPIES GONE. Simon: "C" (twice).
  - BUILT: R1c - a record keeps its reference's playhead where its table row was: the origin's row among the tables',
    the steps, the speed (`zn_mlp.latRecordPlayhead`; Geno's record still 472 floats, the padding's two now the
    playhead's). The windows' goals, the servo's targets, the goal roots, the contacts, the critic's ends and the
    policy's starts read between the two rows around each step's time (`latReferenceOf`, `latTableNumber`,
    `latTablePose`); the books keep a horizon at the fastest speed (`rbt.framesReadAhead`). Its writers: the
    device's `record_rows`, the host's `buildStepRecords`, the replay's playheads.
  - BUILT: R1d - the speed copies gone. `task.variants.speed_range` (was `speed_change`) is the fleet's
    `reference_speed_range`, and through the tracking settings the device's; the judge and the probe play the clips
    at their own speed (`track.judgeOptions`); `geno.clipAtSpeed` gone, the run's clips the motion's and their mirror
    images (8, not 24); a speed range refused with the model's planner (B190). Every night's recipes at 0.2; the
    first run at 0 for its model planner, its layout measured again (activations 52.9 of 537 million floats, the
    ring 39.6 of 335 million). The tutorial's speeds rewritten for the playhead.
  - TESTED: the twin's records the host's, bit for bit, the playhead among them; the resident ring and tables against
    the CPU (latent kit); the resident's suites; robot_lab (the variants, every recipe); robot_geno; the trainer built.
  - Brainstorm: B190-B193.
  - NEXT: the fourth night read when its results come (turn 4); until then R1 proven (turn 5) - a dry run of a night
    recipe at 0.2 on the device, the gate's suites.
- Nov 26 (night): TURN 29 - R1 PROVEN; R2a, THE BLEND's VOCABULARY. Simon: "Continue working on the plan. We still
  have many turns before we get night results".
  - RAN: R1's dry run - the fourth night's push control (02) at a speed range of 0.2, at its smallest on the device
    (llvmpipe): 8 clips, 4 judged and 4 mirrored, 7,200 frames; eight rounds, every loss finite, the judge and the
    probes at the clips' own speed. R1 is done.
  - DECIDED, for R2's evaluation: every reader blends from what it already holds - each motion's FEATURES between two
    rows (the bodies in their root's frame, the velocities in its axes) and its root in the world, placed - not from
    the clips' coordinates and a tree of the model's joints. The blend goes JOINT BY JOINT: each body's pose relative
    to its parent's, taken from the two motions' features, blended by the arc and the line, composed up the tree from
    the body: forward kinematics of the blended joints, for the tree's fixed offsets, with no joint axes or types read
    (for hinges, exactly the angles between; for balls, their slerp). THE VELOCITIES are the blended pose's own: the
    blend taken a millisecond before and after, each motion moved along its own velocities, a centred difference -
    exact to its error, where the line's rule (each velocity between, and the weight's rate times the gap) errs by
    the arc's Jacobian on any joint that turns about more than one axis. At each end of a blend each motion's own,
    so a blend begins and ends where the reference between two frames reads. E6's plan (coordinates, a tree walk with
    the joints' axes, velocities by a step's backward difference) would need the device's and the learner's copies of
    the joints' kinematics; these need only the parents.
  - BUILT: robot.zig's blend - `ReferencePlacement` (a turn about the vertical, a move along the floor; nothing a root
    sees changes), `placementOnto` (the arriving root to the standing root's heading - its twist about the vertical -
    and place, its own height and tilt kept), `blendWeight` and `blendWeightRate` (the cubic), `poseBetween`,
    `MovingPose`, `BlendProgress`, `blendedBodyMotion` (the walk, over any reader's `Motions`), the draws
    (`BlendSettings`, `BlendRule`, `drawBlend`, `drawBlendFrame`, `drawBlendSpeed`, `blendKeepsTheRoot`).
  - TESTED (robot): the cubic; the placement; a chain of three hinges in two moving motions, both roots moving and
    turning - each body the forward kinematics of the angles between, each link its own length, its velocities the
    pose's own (centred differences of the blend in time), each end its motion's; the chord a body-by-body blend
    would cut (0.4 m to 0.22); the draws - the rate's chance, the clips, the frames, none outside a judged decision.
  - Brainstorm: B194-B196.
  - NEXT: R2b - the fleet's motions: the leaving motion and the placements beside the playhead, the draw at a
    decision (after the skips, not during a blend, the leaving motion's frames enough for it), the readers between
    the two (the servo's coordinates, the features, the judgement's bodies, the root target), the records' clock.
- Nov 26 (night): TURN 30 - ROOT MOTION THROUGH A BLEND. Simon: "We should be careful with root motion and play
  anims like in an actual game engine, moving pelvis according to the blended delta. We dont the character to slide
  around when the anim changes, right?"
  - CHANGED: turn 29's blend took the root between the two motions' placed roots on the line - their two paths, and
    the weight's rate times the gap between them, a velocity no foot of either motion makes: a walk blended into a
    sidestep at 1.5 m/s was pushed back at 0.375 m/s at the blend's middle, the root slid 1.6 m/s from its steps.
    Now ROOT MOTION, as a game engine plays a blend: each root is its TRAJECTORY FRAME (on the floor under it, turned
    to its heading: `trajectoryOf`) and its pose on that frame (height and tilt: `rootOnTrajectory`). The blend keeps
    its own trajectory frame in the world, stepped each physics step by the two motions' own steps blended, at the
    step's middle weight (`trajectoryStepped`); the root's height and tilt are taken between the two as a joint is;
    the bodies below as before, joint by joint. Its velocity is the two motions' step rates blended - nothing from
    the gap between their paths. Where the blend ends, the arriving motion is placed on the frame the blend carried
    to (`placementOnto`, now from a trajectory frame), so it plays on from there. During a blend no motion's
    placement is read: only each motion's steps and poses. The world keeps the blend's frame - four numbers, a
    placement's - as its state, and so does each record: the learner steps it a horizon on from a record only
    through the blend's remaining steps (18 at most), the placement after.
  - TESTED (robot): the walk into the sidestep - the root's velocity (1 - w) of the walk's and w of the sidestep's at
    every step, its height its own, its frame's way 0.45 m in all, and the line's velocity against it; the chain's
    blend through moving, turning roots on the integrated frame, its velocities the pose's own; the placement onto a
    trajectory frame.
  - Brainstorm: B197 - what root motion does not fix: feet planted differently in the two poses.
  - NEXT: R2b, the fleet's half, on root motion.
- Nov 26 (night): TURN 31 - THE YAW STEPPED AS THE PLACE IS. Simon: foot sliding in blends stays (B197 dropped);
  "Are we sure yaw is combined with blended yaw delta between clips similarly to position delta, rotated in current
  frame?"
  - CONFIRMED, and TESTED (robot): each clip's step is a pose seen from its own trajectory frame at the step's start -
    its yaw's change and its displacement in its own heading; the two are blended (the yaw along the arc, so (1 - w)
    of one's change and w of the other's; the displacement on the line), and the blend's frame composes the blended
    step on its right - the displacement turned by the heading it has now, the yaw added to it. A walk blended into a
    walk turning 1 rad/s: every step turns the heading by w x 1/60 rad, moves 1.5 m/s x 1/60 s straight ahead in the
    heading of the step's start (sideways only the turning walk's chord, 0.2 mm), and the heading has turned 0.15 rad
    by the blend's end - the weight's integral.
  - NEXT: R2b, the fleet's half, on root motion.
- Nov 26 (night): TURN 32 - R2b, THE FLEET's BLENDS. Simon: "Continue".
  - BUILT: the fleet plays blends (`ReferenceBlends`: a rate a second, 0.3 s, within the character's clip or across
    the run's). Each character keeps its motion's placement (none from a start) and its blend (`rbt.ReferenceBlend`:
    the motion it leaves - clip and playhead - the blend's steps and its trajectory frame). A decision with no push
    and no skip given may draw a blend (`tryBlend`: the leaving motion lasting the blend, the root within half the
    termination's height, the arriving moment's frame and speed its own) - a character blending takes no skip and no
    second blend. Each physics step moves the blend's frame by the two motions' steps at the step's middle weight,
    both playheads on, and where the blend ends places the arriving motion on that frame (`advanceReferenceFrame`;
    each clip's roots kept at every frame for it, `clipRootAt`). THE READERS: the judgement's bodies and the
    coordinates (`referenceAt`) and the observation's features (`referenceFeaturesAt`) - plain, a motion where its
    playhead stands, placed (`motionStateInto`, `motionFeaturesInto`, `placeReference`); where a blend begins, the
    motion it leaves; through it the blend (`blendedReferenceInto`: each body joint by joint from the two motions'
    features, `FeatureMotions`; its lowest point from the two depths; the coordinates at the weight, the free root
    the blended root's). The servo aims at the two motions' poses a step ahead at the weight a step ahead
    (`ReferenceAim`, `aimedPose`). The replay keeps each record's placement and blend (`RecordedReference`). The judge
    blends nothing (`judgeOptions`).
  - TESTED (latent kit): a blend in the fleet - the dance's frame 60 into its frame 200 at 0.9 over 18 steps: where it
    begins the leaving motion to the bit; from each step to the next, through the blend and past its end, every body
    moves as its velocities say (their trapezoid within 0.2 mm), and the arriving motion placed after it. Every
    twin-against-fleet check, the resident's and the fleet's suites unchanged by the readers' rewrite.
  - TUTORIAL: section 5.6's blends - the cubic, joint by joint, root motion (with a figure: a walk into a sidestep,
    root motion against the line), the placement, the draws.
  - NEXT: R2c - the device's blends: the worlds' placement and blend arrays, the draw kernel beside the skips', the
    frame's step in `advance_frames`, the readers' kernels through `rbt.blendedBodyMotion`, the twin against the
    fleet through blends.
- Nov 26 (night): TURN 33 - R2c, THE DEVICE's BLENDS. Simon: "Continue".
  - BUILT: every world keeps its placement and its blend (`reference_placement`, `blend_trajectory` - four numbers
    each, a new item kind - `blend_leaving_speed`, `blend_steps`, `blend_leaving_clip`, `_origin`, `_steps`); a reset
    and the host's `setWorldClip` clear them, and a fresh arena's zeros read as none. THE READERS go through one value,
    `DeviceReference` (`worldReference(world, steps)`): its motion's rows and placement, and through a blend the leaving
    motion's rows, the blend's progress and its trajectory frame stepped as the physics between will step it - the
    judgement's bodies (`DeviceBodies`, each vector placed or blended, its lowest point from the two depths), the
    observation's and the policy goal's features (`writeReferenceFeatures`: each blended body seen from the blended
    root, `robot.localBody`, as the fleet's `local`), the root target, and the servo's coordinates
    (`reference_targets`: the two motions' a step ahead at the weight a step ahead, as the fleet's aim). The
    features through `DeviceMotions` (each motion's features between its rows - the numbers the fleet's
    `FeatureMotions` reads). `advance_frames` steps a blend's frame (`blendTrajectoryStepped`) and places the
    arriving motion where it ends; `skip_references` takes no skip during a blend and, where it gives none, draws one
    (`blendWorld`, flagged `reference_blended`). The settings mirrored as two rows of `StepOptions`
    (`robot.TrackingSettings.blends`). `robot.drawBlendFrame` now fills the drawn blend's frame: no optional on a
    device.
  - THE BLENDED BODIES KEPT: the first device build inlined the joint-by-joint walk into every reader's every read
    (lavapipe's NIR inlines every function), and the shader compiler ran out of memory (4 GB, killed). The walk is now
    two kernels of its own, one invocation per (world, body): `blend_reference_now` before the reference's observation
    (the judgement reads what it kept) and `blend_reference_ahead` before the policy's inputs, each body's five
    vectors - position, rotation, velocity, angular velocity, lowest point - into `blended_reference_now` /
    `_ahead`. Every reader through a blend reads those (`DeviceReference.vector`); outside a blend, its rows as
    before. The kernel itself first walked once a vector (five walks, each inlined) - 6.4 GB at the test's peak, the
    machine's 8 killing the three tracking checks run together; one walk for the five (`blendedVectors`) brought it to
    2.2 GB (the plain check 1.9), and each check from 25 s to 12.5. The lesson for the learner's gathers (R2d): a
    walk over the tree is a kernel's, not a reader's, and once an invocation.
  - TESTED: the twin's blends are the fleet's, bit for bit - twelve a second, 0.15 s, sixteen decisions: every world's
    carried state, its placement, frame and leaving motion among them, the observations and the tracking (latent
    kit). THE DEVICE (vk-host-test, "tracking through blends": twelve a second, 0.05 s long, the pushes off): whole
    decisions the twin's, blends begun, read and ended; the placement and the frame half an epsilon from the twin's
    (the device's own sine, cosine and arctangent; their bar 256, the joint positions'), every other array as
    before. The plain tracking check unchanged.
  - Brainstorm: B198, B199.
- Nov 26 (night): TURN 34 - R2d1, THE RECORDS' CLOCK. Simon: "C".
  - BUILT: a record holds its reference's whole CLOCK (`robot.ReferenceClock`, fifteen numbers in place of the
    playhead's three): the playhead, the placement, and the blend - its leaving playhead, its length, its trajectory
    frame - each playhead's origin a row of every clip's tables, so a reader holding the tables alone finds both
    motions of a blend. One function packs it on the device (`record_rows`) and on the host (`buildStepRecords`):
    `ReferenceClock.ofRows`; outside a blend the clock's blend is none, whatever a world kept of its last. A
    placement read back by one rule everywhere (`ReferencePlacement.ofNumbers`: a turn of zeros is none - the
    device's arenas, the tests' hand-made records). The learner reads the clock (`latClockOf`) and places its
    reference's root by the record's placement (`latTablePose`, `latTablePoseNumber`): after a blend has ended, the
    root targets, the goal roots and the critic's start root are where the motion was placed; nothing seen from the
    root moves, so the features, the servo targets and the feet are the tables' as before. Geno's record 472 floats
    to 484.
  - The learner's root pose between two rows is now one `robot.poseBetween` of the two rows' poses (`latTablePose`),
    the numbers `latTableNumber` gave each of the seven, where seven readers each interpolated once a number.
  - Through a blend the learner still reads the arriving motion's rows: R2d2.
  - THE DEVICE CHECKS' MEMORY on lavapipe: a check's process keeps part of each check's memory after it ends - the
    three tracking checks together peak at 3.1 GB where one peaks at 2.2; the trainer's two "fed two ways" checks,
    3.6 GB each, are killed together on this 8 GB machine and pass apart. Run apart here; vk-host-test is not in
    the gate, and a GPU's own driver compiles in far less (the Windows package).
  - TESTED: the clock's numbers and rows (robot); the twin's records the host's, bit for bit, through sixteen
    decisions of blends - clocks in a blend and clocks placed each seen (latent kit); the ring's width; the kit, the
    resident learner, the GPU learner and the device's records and trainer checks.
  - THE LEARNER's BLEND, designed for R2d2 - a walk is a kernel's, once an invocation (turn 33):
      `lat_reference_clocks`  one invocation per (row, step) a gather reads: the clock there - a window's record's
                              own; a policy start's carried k decisions on, the blend's progress advanced, its
                              trajectory frame stepped physics step by physics step on the tables' root poses as the
                              fleet's `advanceReferenceFrame` steps it, the arriving motion placed where it ends
                              (`placementOnto`) - into a small block
      `lat_reference_bodies`  one per (row, step, body), where that clock blends: the walk (`blendedBodyMotion` over
                              the two motions' features between their rows, each root's motion from the tables), each
                              body's pose and velocities kept
      the gathers             each number of the reference through one function: outside a blend the tables
                              between two rows, as now and to the bit; through one the features of the kept bodies
                              seen from the kept root (`localBody`), the servo targets a weight of the way on the
                              line (as between two rows), the root the kept root, the feet the nearer motion's
    The critic's past-horizon goal is one more step a start reads. TEST: the learner's references for a window's
    records and for a start carried through a blend, against the fleet's at the same clocks.
  - Brainstorm: B200, B201.
- Nov 27: TURN 35 - R2d2, THE LEARNER READS THE BLEND. Simon: "C".
  - ONE STEP OF A CLOCK, ONE DEFINITION: `robot.ReferenceClock.blendStepped` (both playheads a step on, the
    trajectory frame stepped at the step's middle weight - `robot.blendFrameStepped` - and on the last step the
    arriving motion placed) on the four roots it is given (`robot.BlendStepRoots`). The fleet's
    `advanceReferenceFrame` and the device's `advance_frames` now call it; the learner carries its starts' clocks
    by it. The twin still the fleet's to the bit.
  - THE TABLES' ROOT MOTION: a table row holds the reference root's world velocity and angular velocity after its
    pose (`lat_root_motion_numbers`, `latTableRootMotion`) - the numbers a blend's walk moves each motion's root by,
    the fleet's and the device's reference states', where the features would only give them back turned twice.
  - THE CLOCKS' KERNELS: `lat_window_clocks` (a window's step, its record's clock) and `lat_start_clocks` (a start's
    clock carried `offset(k)` decisions on, `latClockCarried`: through a blend step by step on the tables' roots,
    otherwise the playhead at once; the step past the horizon for the critic), one invocation per (row, step), into
    a block of clocks (`lat_clocks_off`, `lat_steps + 2` a row).
  - THE BODIES' KERNEL: `lat_reference_bodies`, one invocation per (row, step, body), where that step's clock blends:
    `robot.blendedBodyMotion` over the tables' features (`LatTableMotions`, the model's parents uploaded with the
    tables) and roots (`latTableMovingRoot`), each body's pose and velocities kept (`lat_kept_body_numbers`).
  - THE READERS (`LatReference`, from `latReferenceAt`): features (`latReferenceFeature`: through a blend the kept
    bodies seen from the kept root, `robot.localBody`, by `LocalLayout.placeOf` and `LocalBody.number`), servo
    targets (`latReferenceTarget`: on the line at the blend's weight), feet (`latReferenceFoot`: the nearer motion's),
    root (`latReferencePose`: the kept root). `lat_gather`, `lat_gather_policy_starts`, the critic's two ends and the
    running statistics' fold read through them; outside a blend every number is the tables' as before.
  - THE HOST: the Resident sized for its kit's steps (`steps`; the parents, the clocks and the kept bodies after the
    limits), every gather three dispatches - the clocks, the bodies, the gather.
  - THE MODULE's SIZE: the first device build of the learner's kernels stopped in the SPIR-V optimiser - its ids past
    their 2^22 limit. The tables' one reader of every number (`latTableNumber`) carried the root rotation's arc into
    every one of its many readers - the walk's sixty among them. It is now a reader a kind (`latTableFeature`,
    `latTableOnTheLine`, `latTableFoot`, the root's pose whole by `latTableRootAt`), each reader carrying only its own
    rule; the module builds. The trainer's device checks now peak at 4.1 GB (3.6 before).
  - TESTED: the kit, the resident learner, the GPU learner's kernels on the CPU twin (all as before, to the bit
    outside a blend); the robot's blend tests; the device's trainer and records checks, one at a time.
  - NEXT, R2d3: the check against the fleet - a fleet blending often, its observations' reference halves against
    the windows' goals at the same records; a start's carried clocks against the records after it where they run on
    unbroken; then R2e.
  - Brainstorm: B202, B203.
- Nov 27: TURN 36 - THE FOURTH NIGHT READ. Simon: "Results of the night are in. Learn as much as possible. Update the
  plan. Today we want to go through the rest of the plan and go as far as we can before the next run. The next run
  will be 30 hours. We want 5 runs of 6 hours each, to try the new ideas. We will need to think about how to score
  adequately our new ideas because the goal is smooth and fluid return from large perturbation and random reference
  blends, not just the basic survival time and bone position error."
  - READ: the report, every run's log, judge, recovery and console, the students' files, the profile (section 9's
    fourth night). THREE THINGS THE REPORT HID: the probe dropped every survivor whose clip ended in the follow
    (came back 97 to 100% at 1 m/s, not 45 to 48); the training's pushes at 4.1 to 5 m/s fell only a fifth of the
    time while the probe's of 4 and 5 m/s came back from none - two rules, the fall and Geno's limits; and the pushes
    began at iteration 0 - the take-off read from an empty first round.
  - THE VERDICTS: V9 learns pushed from the first round, comes back from 2 m/s three times in four and stays up from
    4 and 5 m/s four times in five - and never walks back from a drift. The search, its teacher, the skips and the
    flow's students gave nothing; the exploration by trouble and the horizon 26 lean their way inside the noise; the
    imagined noise is needed.
  - DECIDED: V13 (the fifth run's control), V14 (the fluid return as the score, section 0), V15 (the probe's two rules
    and its survivors), V16 (P0, the teacher, the skips paused or gone; the flow until B212).
  - PLANNED: THE FIFTH RUN, thirty hours - five runs of six (section 8): V13; the way back from a drift (B204); the
    return's horizon (B214); the reference meeting the character (B205); 02 and 03 merged - and the seven turns to
    it.
  - Brainstorm: B204 to B215.
- Nov 27: TURN 37 - THE FIFTH RUN REFOCUSED ON THE PROOF OF PLANS AND A FLOW. Simon: "Our main goal is to find a way
  to prove that flows and plans, combined in a clever way, will help discovering ways to getup and walk back to the
  reference. Plans will be good at discovering various ways to start walking back, and the flow should be able to
  learn from these plans without collapsing to the average. Focus on the parts of the plan and brainstorm ideas that
  could help in this direction."
  - READ: why the fourth night's search, its teacher and the students gave nothing (section 8's six reasons): a score
    saturated a metre from the reference; the plans' mean followed and taught; draws too narrow for a second way;
    the planners given to the characters holding their reference; the candidates in the world model's batches; and
    students that learned the pose and not the balance because they never acted - B212 read from the night's own
    columns: FlowDPG's gradient fell threefold, the joints reached the policy's 3.5 degrees, the falls came sooner
    than the servo's.
  - DECIDED: V17 (the proof as the fifth run's question, its control, P0 and the students back in their new forms),
    V18 (get up and walk back, the modes, the average's price in the score; section 0's (f)).
  - PLANNED: the proof's four links (the plans find ways back, the ways split, the flow keeps them, the loop
    compounds) and their theory - MPPI's tilted distribution, the one-step flow's mean, MPO's loop, a potential's
    shaping, the lived candidate; the five runs (the control; the plans and the flow; the Gaussian taught the same
    plans; the loop; the merge) and the nine turns to them (37 to 45). Tracks P and F given their V17 forms; the map.
  - Brainstorm: B216 to B241.
- Nov 27: TURN 38 - R2d3: WHAT THE POLICY ACTS FROM IS WHAT IT LEARNS FROM. Simon: "Proceed".
  - THE CHECK: a learner on a fleet of the two clips at two physics steps a decision, its references at speeds within
    0.2 and blended across the clips three times a second; before every decision each character's goal kept beside
    the record the decision writes; then the windows of the policy's horizon gathered from those records, and the
    starts from their first records. Every window's goal is the goal its decision acted from, to the bit, root target
    included - 144 steps through moving blends, every step at another speed than 1; every start's goal its window's
    to the bit wherever the window's records run on as a clock carried with nothing drawn between (343 steps of 512).
  - THE FAULT IT FOUND (V19): the characters acted from the reference a physics step ahead, the learner learned from
    the reference a decision ahead. At one physics step a decision - every earlier check of the gather - the two are
    one. Fixed on the side that was wrong: the goal is the clock carried a decision on.
  - BUILT: `track.ReferenceScratch` - the scratch a reference is evaluated in, the fleet's own one of them, any other
    caller's its own (acting runs on several threads); the reference at any clock (`Fleet.referenceOfClock`,
    `referenceFeaturesOfClock`); the clock's one step (`Fleet.clockStepped`, under `advanceReferenceFrame`), carried
    (`clockCarried`) and ahead of a character (`clockAhead`); `resident.FeatureRule` - the normaliser, the root target
    and the decision's physics steps - for `supertrackFeaturesInto`, whose goal is now the reference a decision ahead
    through the clock, its root target the placed root there; the lab's player gives its policy's interval; the
    device's `policy_inputs` reads `worldReference` at `decision_physics_steps`, its blended bodies kept there.
  - TESTED: the new check; the twin's policy inputs against the trainer's, bit for bit; every blend test (the twin's
    blends the fleet's); acting on four threads; a reference at a speed; the policy files and the judge's actor.
  - THE TUTORIAL: the goal a decision ahead (11.11's "A decision's goal is where its steps end"), the player's file.
  - Brainstorm: B242 to B245.
- Nov 27: TURN 39 - B212's CHECK, AND THE COPY AT REAL STARTS (B237). Simon: "C".
  - B212's CHECK BUILT: while the student is judged alone, the policy's raw action at the same features beside the
    student's - their squared differences summed (`resident.StudentGaps`), split into an episode's first second
    (the student still where its policy would have kept it: its copy's error where the policy goes) and after it
    (wherever its own actions took it). Over the two judgements of each clip, never the probe's pushes; every round's
    line in log.csv (`student_gap_first_second`, `student_gap_after`) and the student's console line. Small early and
    large later reads a copy that never acted (B236's case); large from the first decision, a judge reading the
    student wrong. The policy the gaps are taken against is the live one the student is taught to copy.
  - B237 BUILT: a student is taught at the rollout's real starts by default (`StudentSteps.real_starts`): the first
    step's rows alone - real records from the ring, the cost gradient at the first action carrying the whole rollout
    after it - where every example is a state the physics produced; `.whole_rollout` keeps the imagined steps. The
    trainer of a student's FlowDPG holds a row per start, not per (step, start).
  - THE STATE FILE: a padding word after the flow's settings (`padding_after_flow`), the student's steps an odd
    word among them.
  - TESTED: a student's gaps at rest - its policy's own raw actions, the measured judging the unmeasured one's to the
    bit; every student test, every flow test (FlowDPG and the correcting flow's), the saved states; `zbuild check`;
    the trainer's layout (it builds).
  - THE TUTORIAL: the student taught at the real starts, and its gaps (11.13's "The flow as a student").
  - THE TURNS RENUMBERED: the flow's lane is turn 40; the return lane 41; to the package at 46.
  - Brainstorm: B246 to B248.
- Nov 27: TURN 40 - THE FLOW's LANE (B236, B223). Simon: "C".
  - BUILT: THE STUDENT's LANE - `FlowSettings.lane_share`, the share of the characters, the first of the fleet's, the
    student acts for alone on the device from the first round (`Resident.studentLaneCount`, at least one for any
    share). The kit reserves it beside the policy's acting rows (`LatentKit.reserveStudentLane`: a sampler over the
    lane's rows, their drifting noise, every row's correction) and acts it after the policy has chosen
    (`studentLaneOnRows`): the student's condition [goal | state | applied] from the acting rows, its noise one
    decision on as a correcting flow's (the OU step at `noise_correlation_seconds`), K Euler steps to its whole
    action, and on each lane row that action less the policy's raw action (`zn_mlp.lat_student_lane_correction`),
    zero on every other row. The giving adds it to the choice as it adds a correcting flow's (`add_flow_corrections`):
    the lane is given the student's action, the exploration and the action filter as everyone's. One path for both
    flows that act: `FlowActingPart` - a correcting flow's rows or the student's lane - in `FlowActing`, the kit's
    `actFlowOnRows`, robotgpu_host's `correctWithFlow`; the model planner's corrections take a correcting flow's
    rows alone, refused by name with a lane.
  - DAGGER's LOOP CLOSED: the lane's records go into the ring like everyone's; the policy's starts draw them; the
    student is taught at its real starts (B237) - the policy's action at states the student's own actions reached.
  - THE LANE's OWN COUNTS: its decisions at risk and its losses (`Resident.countLaneDecision`, robotgpu_host's
    `countTrainerDecisions`), every round's line in log.csv (`student_lane_steps_watched`,
    `student_lane_failures`): the student's time to failure while it acts.
  - REFUSED: a lane on the CPU's fleet (`Resident.act`) - the lane acts on the device alone. The state file's padding
    word of turn 39 went: the lane's share evens the flow settings' words.
  - TESTED: the student acting alone on its lane, four decisions against the host's sampler - each lane row the
    student's action less the policy's, every other row and every padding number zero, within 64 epsilons; a learner
    with a lane reserves it when made to act on a device, its first character in the lane; every student test, the
    correcting flow's rows, the trainers made to act through a simulator, the saved states; `zbuild check`; the
    trainer's layout.
  - THE TUTORIAL: 11.13's "The student's lane", and its recipe line.
  - Brainstorm: B249 to B251.
- Nov 27: TURN 41 - THE PROBE CORRECTED (V15, B210, B158). Simon: "C".
  - BUILT: THE PROBE's COUNTS (`robot_track.probeSpeed`), each character a stage - settling, watched, a loss
    followed, done. KEPT is counted at the watch's end, whatever the clip does after: the fourth night's report
    dropped the kept pushes whose clips ended in the follow. A loss whose clip ran out before its deadline is
    UNRESOLVED, no longer NOT RETURNED - the fleet ends an aftermath at the clip's end as at its limit, and the probe
    now tells the two apart by the episode's last frame. Pushes = kept + lost, lost = returned + not returned +
    unresolved (`RecoveryBand.unresolved`), every band. A speed's probe stops once every character is counted.
  - BUILT: FELL BESIDE LOST. Every fleet watches SuperMimic's fall beside its rule (`Fleet.fall_limits`,
    `Fleet.fallen`; `fallTermination`), as it watched the task's own limits beside the fall; the probe counts the
    pushes the fall caught in the watch, kept or lost (`RecoveryBand.fell`, `stayedUpShare`). `survived` is now
    `kept`: it always meant the task's limits.
  - BUILT: THE FOUR DIRECTIONS (B210). Each start pushed ahead, to the left, behind and to the right of its heading
    (`PushDirection`, `rootHeadingRad`) - four characters a start in one fleet, four bands a speed
    (`RecoveryProbe.bandCount`, `speedBands`; `RecoveryBand.pooled`). The heading reads the robot's facing at rest
    (`Task.rest_facing`; Geno's -y, the capture-point reflex's) turned by the root (`Fleet.root_facing`, from
    `rbt.rootAxisAtRest` as the up axis is). The probe's seed went. recovery.csv's lines carry their direction and
    their falls; the report pools a speed's directions and clips (`ReportRun.probeAt`), its probe table counts the
    pushes come back from (it counted the kept, labelled "stayed up"), its returns table the unresolved and the
    fallen; the console says each speed pooled and its four directions' shares. The policy actor a probe acts with is
    made for four characters a start.
  - BUILT: THE TAKE-OFF's WINDOW (B158). The training's recent failures carry the characters they were watched over
    (`RecentFailures.characters`, `spanSeconds`): the take-off waits until the window spans the bar in each
    character's life - a first round of a thousand characters a third of a second old shows no time to failure.
  - TESTED: the probe's counts on the robot and clip - every band's pushes kept or lost, every loss resolved or not,
    the fall never more often than the pushes, the four unpushed directions one band four times over, kept starts
    whose clip ends before their follow would counted (the fourth night's report dropped them); the heading and the
    directions' turns by hand; under the fall as the rule, the losses exactly where the fleet reads fallen; Geno's
    facing - the run travels 6.5 degrees from his heading, its turns agreeing at 0.85 - and the fall watched beside
    his own limits; the take-off on a young window; the recovery log read back, the report's probe pooled over two
    directions; the probes of the policy file and of a stiffness per limb, a probe with starts without room; the
    returns' motion, on 144 pushes now - its old eight, four ways each, returned none: on that clip one push in 144
    comes back under the servo, which cannot walk back to its reference's place; `zbuild check`.
  - FOUND: THE WALK IS A SIDESTEP. Geno's walk clip travels 104 degrees from his heading, its turns agreeing at 0.98:
    a walk to his right, the whole clip. The drifted probe's walk back (41b) and the blends into the walk read
    against it: a policy that walks back sideways has the walk's own way, not an invented one.
  - THE TUTORIAL: the probe's four directions, its two rules, its counts adding up, the report's tables.
  - Brainstorm: B252 to B255.
- Nov 27: TURN 42 - INSTANTTRACK READ; THE RUN BOOK. Simon: "Study deeply instanttrack. Find the tricks they use and
  we dont. Maybe add them to our plan if they apply to our goals. Look at our plan. Find the best way to organise it so
  we are ready for the 30 hour run in 10 turns".
  - READ: InstantTrack v1.4 whole - its README, changelog, presets, the training loop, the world model and policy,
    the MDP, the starts, the randomisation, the sensing, the mirror, the optimiser, the run list - against the
    foundation (section 3). Its iteration is ours in records and batches; nearly every part of BlinkMimic's preset is
    already ours. What it has and we do not: evaluation-guided starts, the rate annealed after the target, the
    boost's end by the return, reset noise, the reference root's turn in the policy's observation, its overlaps and
    bf16, its evaluation off the training clock. What it has no word on: pushes, getting up toward a standing
    reference, walking back, several ways back.
  - FOUND: OUR POLICIES NEVER SAW WHERE THEIR REFERENCE IS. `root_target` is off by default and in every recipe of
    every night: the goal shows the reference's pose and motion, never its place or its turn - not even the turn
    SuperMimic's policy reads. InstantTrack's wide root reward failed for the same blindness. DECIDED: V20, the root
    target in every run of the fifth.
  - DECIDED: V21, the judge off the training clock; V22, the place back against the unperturbed twin's drift.
  - ORGANISED: the run book (section R), before section 0 - the five runs, the ten turns from 43 to 52 with each
    one's build, check and pass, the cut order, the budget. Section 8's turn list points to it. The blends' response
    (V14's (d)) joins the returns' probe of turn 43; the pushes' own pose and place back wait for after the run.
  - Brainstorm: B256 to B264.
- Nov 27: TURN 43 - THE RETURNS' PROBE; THE ROOT TARGET ON. Simon: "C".
  - BUILT: THE RETURNS' PROBE (`track.probeReturns`, `ReturnProbe`). Every judged start begins fifteen ways side by
    side in one fleet of every clip of the run: its twin on the reference; FALLEN - the character as the get-up lies,
    its reference standing over it, root over root, heading on heading (`Fleet.startFallen`); DRIFTED - the
    reference's own pose moved 1, 2 and 3 m ahead, left, behind and right of the heading (`Fleet.startDrifted`);
    BLENDED - a second of tracking, then the reference blended over 0.3 s into another clip's moment. The fleet's
    episodes never restart; each start is followed 6 s (a blend 3 s after it) and read every decision
    (`ReturnFollow`): stayed up, back, got up, pose back, place back - each held half a second - the root's path
    over the straight line, the bodies' jerk over the reference's (`bodiesJerk`). One line a start
    (`ReturnLine`, `lab.ReturnLog`, `returns.csv`); each kind pooled (`ReturnSummary`) on the trainer's console.
  - BUILT: V20. `root_target` on by default; off kept as the foundation's ablation, SuperTrack's own goal.
  - BUILT: the trainer's SuperTrack judgement probes the returns of the servo once and of every judged policy, on
    each of the motion's clips, the fallen starts lying as the first clip that lies (`track.firstLyingClip`).
  - FOUND: THE TWIN's FALL LENT ITS DRIFT. On the robot with the servo, the twins fall within two seconds; measured
    in three dimensions, their distance from their reference grew by the fall and every variant's place came back
    by the allowance - fallen starts under a standing reference, drifted starts that never walked. The twin's drift
    is now along the floor and held once it falls (V22 as built), and BACK asks the three measures at once.
  - TESTED: the variants' order and the durations at 30 decisions a second; by hand - a start on its reference back
    at exactly its hold, a body held still 2 m away never in its place, a walk back timed and its path straight, a
    stumble breaking a hold, the reference's own motion an excess jerk of 1 and twice its yank 2; on the robot and
    clips, every kept start's fifteen variants once in order, each followed its kind's decisions, no fallen start up
    under the servo, every blend's moment with room; the returns' log, each kind's line read back as written.
  - FIXED: two checks the suites found. Geno's `servo_task` names his facing as `tracking_task` does - turn 41 named
    it on one; the closed loop's twin takes the trainer's root target, as the host sets it - V20 turned the trainer's
    on, and the twin's slots stayed zeros.
  - Brainstorm: B265 to B270.
- Nov 27: TURN 43, THE PACKAGE - THE FIFTH RUN PACKED. Simon: "Ok we need to start the long 30 hour run now. Build the
  package".
  - BUILT: R2e's recipe half - a run's blends (`SuperTrackLearner.blends`, checked by `blendsProblem`), given to the
    training fleet and through it to the device, as the skips are.
  - PACKED: the five runs as section R's AS PACKED names them (`recipes/fifth_run/`), six hours each
    (`stop_after_hours`), judged at 1,000 then every 3,000 iterations and at the end, pushed at 1 to 4 m/s; the queue
    for 31.5 hours, each run stopping itself; run 2's profile after them; `run_fifth.bat`, `pack_results.bat`, the
    README; the Windows trainer.
  - FOUND: THE FLOW ACTOR REFUSED UNDER V9's OBJECTIVE (B271): the run book's plans-teach-the-flow and merge runs could
    not be packed.
  - FOUND BY THE DRY RUN: THE POLICY FILE's CHECK FAILED EVERY SUPERTRACK START SINCE V19. The trainer plays its
    newest policy file through the lab's decider on the learner's own fleet; the decider's goal is `decimation` of a
    player's physics steps ahead, and on the learner's fleet - a decision a step - it read two decisions ahead. The
    check now plays the file at one decision a step on that fleet, and says the gap when it fails.
  - CHECKED: every recipe read as written, the trainer taking it, each one change from the control (`robot_lab`'s
    fifth run's test); `--layout` on each against the desktop build's buffers - activations 74 to 76%, the ring 89%;
    the dry runs of runs 1 and 2 on lavapipe through the policy file's check, the servo's and the policy's
    judgements with both probes and the student's.
- Nov 27: TURN 44 (DURING THE FIFTH RUN) - THE RETURN LANE, ITS DRIFTED HALF. Simon: "While it runs continue with the
  plan".
  - BUILT: DRIFTED STARTS IN TRAINING. `rbt.DriftStarts` (a share, the least and the most distance) and
    `rbt.drawStartDrift` - the chance, the distance and the direction drawn at the episode's number, three new draw
    purposes at the enum's end so no other stream moves - shared by the fleet's `restart` and the device's
    `start_drifted`, which runs after the start in trouble in the new episodes' program; both only once the pushes
    have begun. The reference's placement moved, the character's pose untouched: the episode begins lost and its
    aftermath is the walk back. A run's `drift_starts` (`SuperTrackLearner`, checked by `driftStartsProblem`), given
    to the training fleet; the device takes it through the tracking settings. The fleet counts its drifted starts.
  - TESTED: the twin's restarts against the CPU fleet's, to the bit, with every restart drifted - the knocked
    character's new reference 1 to 3 m away on both sides; the whole compile, the device's kernels among it.
  - Brainstorm: B272 to B274.
- Nov 27: TURN 44, ITS FALLEN HALF. Simon: "C".
  - BUILT: FALLEN STARTS IN TRAINING. `rbt.FallenStarts` (a share; the bar on the root's height, of the clip's
    highest, under which a frame lies) and `rbt.LyingFrames` (a clip, its first lying frame, their count), found when
    the fleet is made (`Fleet.findLyingFrames`: the longest run of start-able frames under the bar). Two new draw
    purposes at the enum's end. The fleet's `restart`, once the pushes have begun: the episode begins on a lying frame
    drawn uniformly, then `placeReferenceOnCharacter` moves its playhead to the drawn moment and lays the moment's
    trajectory frame on the character's root's. The device: `begin_reset` begins a fallen world on its lying frame
    (the reference draw factored into `drawnStartMoment`, made again by `start_fallen`); a new kinematics pass and
    `start_fallen` after `rest_after_noise`; `start_in_trouble` and `start_drifted` skip fallen worlds. The step's
    options gained a row (the share, the lying clip, its first frame, their count). A run's `fallen_starts`
    (`SuperTrackLearner`, checked by `fallenStartsProblem`), given to the training fleet.
  - TESTED: the twin's restarts against the CPU fleet's, to the bit, with every restart fallen (eight frames of the
    first clip as the lying table) and none pushed; the drifted variant again; the whole compile; the portable
    trainer built; a lavapipe dry run of the control with a tenth drifted and a tenth fallen.
  - Brainstorm: B275 to B278.
- Nov 27: TURN 44, THE LANE's COUNTS. Simon: "C".
  - BUILT: `rbt.StartKind` (ordinary, drifted, fallen) and `rbt.drawStartKind` over `rbt.ReturnLaneStarts` (whether
    the pushes have begun, the two shares, the lying frames); `rbt.drawStartDrifts`, the drift's chance alone. The
    fleet's restart decides by the kind and keeps it per character (`Fleet.start_kinds`); each return is booked by
    its episode's kind (`noteReturnOfKind`). The device's `start_drifted` and `start_fallen` ask the same draw
    (`startKindOf`, over `returnLaneStartsOf`). The host, reading a decision's flags, books a return under the ended
    episode's kind, then draws the new episode's kind for each finished world at the number it now holds
    (`Fleet.noteDeviceStart`). Four new round-log columns.
  - TESTED: `drawStartKind` against the restart's own draws over 16,000 starts, each kind near its share; the twin's
    restarts (drifted and fallen) with the host's draw from the device's settings equal to the fleet's kept kind;
    the whole compile; the portable trainer; a lavapipe dry run.
  - Brainstorm: B279, B280.
- Nov 27: TURN 45, THE JUDGE's COPY. Simon: "Continue".
  - BUILT: `Resident.Judging` (nested in the learner, its `JudgedActor` beside it): `actor(.policy)` and
    `actor(.student)`, `beginStudentGaps` and `endStudentGaps`, and the one `act` moved from the learner. Lent by
    `lendJudging` (the learner's slices) or copied by `copyJudging(arena, m)` (weights, normaliser and scratch of its
    own). The trainer copies after its readback and judges the policy, its flow and its student from the copy.
  - TESTED: a copy judged on a `std.Thread` while the learner's weights are drawn afresh equals the lent judgement
    at the copy's moment to the bit, and the lent one then differs; the student's tests and the closed-loop twin on
    the lent judging; the whole compile and lint. FOUND: slow tests failing (B283).
  - Brainstorm: B281 to B283.
- Nov 28: B283 FIXED. Simon: "If you find tests that fail the priority becomes fixing the code or the test or
  removing the test. The slow tests should be ran rarely but when we do we use the info".
  - The resident tests' whole slow suite, then the fleet's and the kit's: three stale tests fixed (B283).
- Nov 28: TURN 45, THE JUDGE OFF THE CLOCK. Simon: "C".
  - BUILT: the policy's judgement split in three - `snapshotSuperTrackJudgement` (the readback, the mirror, the
    learner's judging copied, the policy's file decoded, where in the run: on the training's thread),
    `judgeSuperTrackSnapshot` (every clip, the probes, the student, the five files: any thread) and
    `recordSuperTrackJudgement` (the iteration judged, the student's gaps, the collapse alarm, the success, the
    minutes: the training's thread). The train loop records a judgement whose thread is done, asks for one due once
    at its iteration, and begins it when none runs; a run leaving early joins the one under way.
  - TESTED: the whole compile and lint; the portable trainer; a lavapipe dry run of the return-lane control, its
    judgements on their own thread, every file written.
  - Brainstorm: B284, B285.
- Nov 28: TURN 46, THE PLANNERS FOR RETURNS (I), THE ALLOCATION. Simon: "C".
  - BUILT: the return's potential and the returns-first choice of the planners (the run book's 46, ALLOCATION).
  - FIXED ON THE WAY: "planners around the policy" read the model planner's state rows at features + 2 a state,
    stale since the root target - it reads them by the planner's own layout (`stateInputsAt`).
  - TESTED: the potential's test; the hand test of the choice; the planners' device scenes on lavapipe, each alone
    (together they run out of the sandbox's memory: B286); the whole compile and lint.
  - Brainstorm: B286 to B288.
- Nov 28: FIXES AND A REVIEW. Simon: "Fix what needs fixing and review".
  - FIXED: B286 (the host tests' memory between scenes); B275 (a fallen episode's curriculum bin); the log's
    `judging_ms` documented as the judgement's own time off the clock.
  - REVIEWED (turns 44 to 46): the start kinds' host draw against the device's order of resets (the return booked
    before the new episode's kind); the tracking errors' storage (term = field index, stride per world) as the
    planners' reader assumes; the judging copy against every slice of `HostPolicy` (all copied, the flow actors'
    shapes shared); the judgement thread's reads (the model, the clips and labels: not written while it runs, by
    reading - not proven). Open: the dry-run limit's last judgement is not in any round line (its time only said).
  - TESTED: the planners' host scenes together; the whole host suite (79 of 82: the two scenes above, and coverage);
    the twin's restarts with the bins; the whole compile and lint.
- Nov 28: THE HOST TESTS ON ANY MACHINE. Simon: "Tweak the tests so they work on any machine".
  - BUILT: pipelines made at their first dispatch on a native host (B286's last part); the backends tutorial's
    compute passes say so.
  - TESTED: the whole host suite in one process, every test passing and every robotgpu kernel covered (9 min 45 s,
    from 20); a lavapipe dry run of the return-lane control, every file written.
- Nov 29: TURN 46, THE PLANNERS FOR RETURNS (II), THE SHAPED SCORE. Simon: "C".
  - BUILT: the candidates' score shaped by the return's potential (the run book's 46, SHAPING); the robot-mocap
    tutorial's lookahead section explains it with a worked pair of candidates.
  - TESTED: the host's score check (shaped, decision by decision, and telescoped) on the twin and on lavapipe; the
    whole host suite; the whole compile and lint.
  - Brainstorm: B289, B290.
