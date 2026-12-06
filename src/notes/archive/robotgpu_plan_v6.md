# robotgpu plan v6 - ways back found by plans, kept by flows

STATUS (Nov 29 2026, evening): APPROVED, AND REDIRECTED BY THE FIFTH RUN's READING. The fifth run is read (section 4,
W0). Simon then set the next night (Nov 29, his three answers, section 13's V33 to V35): "The next run will be a 15
hour run with 1 main 3 hour run and 4 3 hours ablations. Spend the next 5 or 10 turns preparing the code accordingly";
the night tests THE KINEMATIC FLOW ITSELF - "Unconditional for now, so no motion matching future trajectory, just
condition on current state so we see random branching through the 4 clips. We should see the character dance and walk
and run randomly. And use this kinematic motion as the ref of supermimic tracking. Maybe we can keep the learning of
the full pd control target flow student for later?" WHERE IT STANDS: track KU (section 8) - the pose vector, the
statistics, the frame decoded and smoothed, the motion written as a capture, the flow trained on the kit and sampled
on the host, a rollout - BUILT and tested on the CPU. THEN AUDITED AGAINST THE REFERENCE (Simon, Nov 29: "We need to
make sure our flow matching setup follows precisely the reference ... Are they all justified?"): five differences
justified, four fixed at once (the noise, the optimiser, the averaged weights, the steps), six to fix - the
autoencoder, the space the flow reads, the skip network, the time column, the feet, the params buffer (section 8,
"THE REFERENCE AUDITED"; KU7 to KU10). Simon then set the autoencoder's port (V36) and the night's new shape -
three experiments of 5 h: the flow 2 h before SuperMimic 3 h on the flow's motion, and on the clips, and the flow alone
(V37, section 7). THEN THE PROOF FIRST (V38): KU4 BUILT - a run trains the flow at its start, its rollouts become the
tracker's clips, the motion capture is judged apart; the night's three recipes dry-run on lavapipe. THEN KU7 AND KU9
BUILT (Simon: "Continue. Turns out we still have lots of time before the next night"): the reference's skip network on
the kit, the flow in the reference's normalised space with its step to the letter, the rollouts sampled on the device
(V39) - the audit's u2, u3, u4 and u6 fixed. THEN KU8 BUILT (Nov 30): the reference's autoencoder, the flow in its
latent of 256, the two networks taking as many updates of the budget each, the samples decoded on the device - u1
fixed; u5 (the feet, KU10) left. THEN (Nov 30, Simon: "Ok for pca 128 as a test. Maybe disregard muon for now for
flow? But it worked in instantmimic variants so i guess we should try eventually"): KU11 BUILT - the poses' weighted
principal axes as the latent, 128 of them, in run 02's flow, the latent's ablation at no extra hour (section 7); and
KU5's first measures BUILT - every rollout's foot slip, jitter and hips beside the takes' own (`flow_measures.csv`),
what the ablation is read by. Muon for the flow waits (B347). THEN KU10 BUILT (same day): the reference controller's
feet - locks, inertialisation, the pelvis lowered, two-bone IK, the heels' turn - on the motion the tracker gets; u5
fixed, the audit's last. THEN THE NEXT TEN (section 11; Simon: "Ok proceed with the plan. Try to avoid testing too
much because that is now very long"): 2 to 4 BUILT - the quality curve, the latent's fit, the raw rollouts kept and
every display measured, the branches and the pictures, the report's flows - and 1, the package: the sixth night's
README, run_sixth.bat and pack_results.bat, one gate, the dry runs. THEN (the same afternoon; Simon: "We still have 3
hours we can work ... Please implement more of the plan and make the new things fit in the test"): H1's audit BUILT
on the night's own rollouts - each audited as a clip on Geno beside the minute's clips (`flow_clips.csv`), and in the
report; B354 BUILT - the branch graph, switches by pair beside the takes' closest approaches
(`flow_transitions.csv`); B356 and B357 BUILT - where each switch happens, and each rollout's novelty, its distance
from the takes against the rebuilt takes' floor, with its slip near the takes and strayed from them; the curve counts
its switches and novelty, its rollouts 20 s. THE SIXTH NIGHT STARTED (Nov 30, 16:17). THEN THE NEXT FIFTY TURNS
WRITTEN (section 11's last part; Simon: "We want the skip model, the planners, the student pd target flow, all new
ideas together. Make the best possible plan for the next 50 turns"): eight nights, the seventh to the fourteenth -
plans find ways (N7), the PD-target student keeps them (N8), the jump plans at runtime (N9), the flow in the tracker's
space on the 39 takes (N10), its ways live and every piece in one run (N11), the flow learns the chosen and takes a
query (N12), the navigator (N13), PRMF whole (N14). W1 to W3 stand built. THEN, THE NIGHT STILL RUNNING (Simon:
"Proceed" - V40 to V47 agreed): THE FIFTY's TURN 2 BUILT - the networks as files (`flow.znet`, `tracker.znet`, one
format of named blocks; a flow started from a file samples the same rollouts, byte for byte), and W4's host side:
the way's code read from the noise along four fixed directions, the body's mirror of an action, the coded ways, the
promise, the potential's rates from the clips (section 5, section 13's V41). THEN (the same night; Simon: "Study
this version of prmf ... I feel we spend too much time testing. Lets pick up the speed and write more code between
each test"): PRMF's NEW VERSION COMPARED (section 2's last part) - its heads, projection and mixed rollout are v5's
kit; its one lever for us is the student's command, PROPOSED as a twin and ASKED (V48, Q9). THE TESTS' COST CUT
(V49): a batch's whole check about 9 minutes where it was 35 to 45. TURN 3's HOST PIECES BUILT in one batch - Geno's
mirror, the trainer's rates and directions, the body read back. THEN (Simon: "Do as you recommend ... we should
continue investigating a lerp projection model ... Maybe just a 3 step projection?"): V48 DECIDED, the twin; THE
PROJECTION INVESTIGATED (section 2's last part, V50) - v5's was the offset form, which under our units is the model
we run; the projected STATE is new, BUILT as a recipe's choice at one K or at each feature's own pace (3 is the
velocities' pace, measured), its bench of three runs written and dry-run. THEN (Simon: "Lets work on getting as far
as possible in the plan"; Q10 left for later): THE FIFTY's TURN 3 BUILT - W4 ON THE DEVICE: a planner coming back
gives each candidate a way of the run's clips by its held code, and lives its best whole - on the twin and lavapipe,
each planner ends where its best candidate ended, to the bit (section 5). THEN (Simon: "C"): THE FIFTY's TURN 4
BUILT - a return's replans: wide at its first choice, the rule's way first; committed after, a switch only by a
margin; a stuck return's planner given up; and a record of every candidate's way, the promise beside what was lived,
kept with its lookahead in the candidates' ring (section 5). THEN (Dec 1; Simon: "Our real goal is to use a database
of getup animations and train a flow on them. Plugging the perturbed state in the flow will give a getup"): V51 -
THE GET-UPS COME FROM THE FLOW, THE PLANNERS ARE A HELPER AT 10% TO 30% OF THE SIMULATION, its budget built and
refused outside; Track J parked; the order re-made (section 11's head): W5 in halves, N7's package with a kinematic
get-up run, then the get-up database, the flow in the tracker's space, the slots and the live get-up - N8. Next:
turn 6, W5 in halves; turn 1, the sixth night read, whenever its files come; Q11, the get-up database, asked. THEN
(Simon: "We will choose the anims later. C"): Q11 deferred; TURN 6 BUILT - the returns in two halves drawn at each
episode's start, planned and ruled, counted as drawn in the round log; every return without a planner given the rule's
way at every replan. Next: turn 7, the package for N7. THEN (Dec 1, morning; Simon: "Wait until i tell you before
making a test package for a night ... i will ask for it only at 16h30. What do you think we should work on today?",
then "Yes proceed"): the package waits for his word; THE KINEMATIC GET-UP PROBE BUILT - every flow phase ends with
rollouts started at the takes' lying frames, each read beside its own take (V53: rises as the take does, too fast, or
began standing); THE PERTURBED STATE INTO THE FLOW BUILT - the copy run backwards, a body's recent positions made the
flow's start (V52), so H2's second layout is not built. THEN (Simon: "C"): THE GET-UPS FROM SIMULATED FALLS BUILT -
Geno shoved and left limp, his last frames the flow's start, the rollouts read against the takes' median rise, and
every start's gap - how well the code holds the pose - in both probes. THEN (Simon: "C"): THE FLOW's GET-UPS AS THE
RULE's RISES BUILT (V54) - those of the falls that rise baked as clips past the trained ones, never started on, and the
rule rising by them where the recipe says; the slots wait. A flow-then-track dry run is killed for memory on this
machine (B435), the sixth night's run 1 too. THEN THE SIXTH NIGHT READ (Dec 1, 09:39; section 4): IT TRACKED NOTHING
- the queue ended every flow run as its flow finished training, its phase silent for hours; V55 BUILT: the phase says
its progress every five minutes, the queue hears any speech. N7 proposed again around the flow (section 11). THEN
(Simon: "C"): B437 BUILT - the flow's checkpoints every 20 minutes, a restarted start resuming from them. THEN (Simon:
"C"): THE GET-UP PROBES SHARPENED AND THE BAKED GET-UPS AUDITED - each fall held to its nearest risen lying frame's
rise (B431), the start's snap read beside the takes' (B426), a third probe from the lying frames prepared at the
window's edge (B429), a baked get-up kept only within twice the motion capture's own audit (B432), the rises counted by
kind of start and by source (B433); the flow's rise checked on the device. THEN (Simon: "Start soon working on the
parts of the plan that are not related to the planners ... We have time to start new topics"): the planners set
aside; THE GET-UP DATABASE BUILT (turn 9) - the flow learns from the takes the recipe names beside the minute's.
THEN (Simon: "C"): THE SLOTS BUILT (turn 11) - clips of fixed length whose frames the host rewrites in place, the
simulator's tables, the learner's and the fleet's roots renewed together. Next: the live get-up (turn 12) toward N8 -
the flow kept beside the tracker, the slots' books, the loop; the student after; the package at Simon's word. THEN
(Dec 1, 16:09; Simon: "Ok lets build the best possible nightly run. Lets make one big 8 hour run that tries to do
everything, and 2 3hour ablations that we should learn from. Here are the getup anims we should learn the flow and
the tracking for."): THE GET-UP DATABASE TRACKED - the database moved to the task (`GetUpDatabase`), its takes copied
onto Geno beside the minute's clips and trained, their lying frames the rule's rises with the minute's get-up's; the
desktop simulator's model table at 512 MB; N7 PACKED (section 11): 01 everything, 8 h; 02 the flow's get-ups alone,
3 h; 03 the motion capture's alone, 3 h. THEN (Dec 1, 17:34, N7 running; Simon: "We have around 15 turns. Testing
and building takes a very long time now. We should limit that."): THE FIFTEEN TURNS WRITTEN (section 11) - the live
get-up in five code turns checked by analysis alone, two test passes, N7 read, N8 packed. THEN (Simon: the flow must
be conditioned to rise): turn 1 built - the trainer's check in seconds; THE RISE CONDITION designed (B462 to B464)
and BUILT (turn 2) - a countdown to the head's steady rise beside the flow's previous frame, a fifth of the rows free,
every probe read free and asked. THEN (Simon: "C"): TURN 3 BUILT - the warm start (a flow file from before the goal
widened by the goal's inputs at zero: the same flow, exactly) and the flow beside the learner (the run's own flow
kept, laid after the learner's buffers, a batch of up to 64 get-ups sampled from given lies, decoded and read back;
tried on the takes' lies at the tracker's start). THEN (Simon: "C"): TURN 4 BUILT - THE LIVE GET-UP: the slots past
every clip with their books (free, live, aging for the rings' span), and the loop once a round - the still, down
characters coming back read back, their get-ups sampled, baked onto Geno, written into slots and begun as their ways.
THEN (Simon: "C"): TURN 5 BUILT - the share of episodes served (the rest the run's own control), every rise counted
by its origin (motion capture, the flow's baked, live) until it is replaced, returns or ends, the round log's live
counts, and the tracker started from another run's file. THEN (Simon: "C"): TEST PASS 1 DONE - every kit and lab
test, the ways' scenes on lavapipe, the live get-ups whole in a sandbox dry run; three fixes (a stale kernel test,
the kept takes' memory, the planners kept off live worlds); N8's run with live get-ups fits the night's buffers only
without the baked get-ups. Next: turn 7, the tutorial; then N7 read. THEN (Dec 1, 22:06; Simon: "Look in the plan.
Find the best new idea to implement. Be ambitious. Find the hidden gem in the brainstorm ideas, that will improve
quality and training speed."): B340 CHOSEN - its trigger, written before the sixth night, fired on that night's log
(44.5 ms a flow update, a quarter of the reference's updates in the budget, the loss still falling when its rate ran
out) - and ITS F32 HALF BUILT: the blocked products that every network on the kit runs read their operands along
their own rows, in steps of 16, the next step in flight; every sum's bits as before. Its tensor-core half cannot be
built or checked here (B340's note); the host reports whether a device offers it. Next: turn 7, the tutorial; then
N7 read. N8's first log lines say what the products gained on the 5070: the flow's milliseconds an update against
the sixth night's 44.5, the rounds' world-model and policy times against N7's. THEN (Dec 1, 23:17 and 23:26; Simon:
"One augmentation that we might want is random data timescale, with a 10% std, evaluated dynamically during
training", then "I like flow from simulated falls also. Proceed as you wish."): THE DATA AT RANDOM SPEEDS BUILT -
every pair both networks learn from, at every update, read at a speed s = 1 + 0.1 n within two deviations: the
second frame between frames, the velocities and the rise's countdown scaled, the flow's batch encoded afresh
(`lab.FlowReference.timescale_spread`) - and THE FALLS CARRIED INTO RISES BUILT (B418 with B430: 32 limp falls,
each carried into the actors' rise nearest its lie, `lab.FallTakes`). Both on by default in N8's recipes; their
ablations are a spread of 0 and no falls. Next: turn 7, the tutorial; then N7 read. THEN (Dec 2, 07:15; Simon: "Yes
i mean reading 2 ... Build all our ideas that you trust will work in the most logical order."): THE FLOW's FORM
BUILT - chunks of six frames with the frame-delta term (B495), each frame a third of the way to its projection (B498,
reading 2), the path's point at one size (B493), all three the defaults; a chunk of one, K of 1 and no scaling the
reference's form, its rows number for number. The night's buffers re-cut for the chunked flow's 32.8 million
parameters beside the learner (5 x 2^23 a parameter buffer; the gradients' 3 x 2^24, measured 21 million at most).
B494, B496, B497, B499 wait. Next: turn 7, the tutorial; then N7 read; N8's ablations add chunk 1 and K 1. THEN THE
SEVENTH NIGHT READ (Dec 2, 08:55; section 4): no tracker gets up or walks back; no flow get-up passed the audit;
the falls' poses lie outside the autoencoder's code (a 67 cm start gap - the reading of the fall checked exact);
a leak from the flow's phase into the tracker's statistics. B504 to B513. THEN (Dec 2, 09:56; Simon: "We may want
to autoencode the full chunk in a small dimension code, maybe 128? To make it easier for the flow to learn? Also,
continue improving our system. We have many turns of work before the next night. The next night run will be 35
hours. Find the best way to use this time."): THE CHUNK CODE CHOSEN (B497 promoted; DART's evidence) and its first
batch BUILT - the kernels, the chunk autoencoder and the flow over its codes on the kit, the walk learned and rolled
out on the twin, every rollout starting at its pose exactly; B504 BUILT (the pipe cleared before the learner, its
statistics zeroed at its start). The turns to the eighth night and its 35 hours proposed (section 11's head).
THEN (Dec 2, 10:53 and 12:41): the chunk code reviewed; T2 BUILT - the flow's space a recipe's choice, the trainer's
phase in either. THEN (Dec 2, 16:18, Simon: "Ok prepare the windows test for the 35 hour run"; 16:48: "Yolo"): T3
BUILT but for the two flows' trial - the live get-ups sampled in the chunk code, each from its body's pose itself;
B506 BUILT (the lock released at 20 cm, a recipe's number); N8 PACKED (section 11's head): the chunk code's flow, the
tracker with live get-ups from N7's, its control, the frame latent's flow - 35 h. Next: read N8.
v5 is in `archive/robotgpu_plan_v5.md`, whole, with its run book, its brainstorm B1 to B290 and its journal.

THE ASK (Simon, Nov 29): "Make a new version of the plan, that includes only the steps and brainstorm ideas that you
think will really help. And merge in the flowmatching plan we wrote the other day. Ask me questions if things are
unclear. Also read carefully this new idea, and find the best way to merge it in the big new plan." The new idea is
PRMF - "Physics-Rectified Motion Flow: Two-Phase World-Model Co-Adaptation and Paired Reflow for Real-Time Multimodal
Humanoid Control". Section 2 says what it is and where each of its parts lands.

v6 IN SEVEN LINES:
  1. PRMF is the frame: a kinematic flow that knows the motion, a tracker that follows what it generates, and a
     student action flow that learns the pair and acts alone.
  2. Our plans go inside it, where PRMF has only a world model's gradient: several ways are LIVED on the simulator's
     own physics and the best is kept. The physics chooses; the flows learn the chosen.
  3. One rule joins plans to flows: ONE NOISE, ONE WAY. A way is a function of the state and a noise; a plan is a
     noise; the student is taught with that same noise (PRMF's paired reflow). No noise is ever taught a mean.
  4. The proof comes first, on what exists: ways taken from the four clips (the get-up and its mirror, the walk
     toward home), plans choosing among them, the student keeping both sides. Six turns and one night.
  5. The flow-matching plan is Track K, its stages unchanged; its design stays in its own file, as this plan's
     annex. Its hand-off to the physics becomes PRMF's second phase (Track H).
  6. FIVE FIRST-CLASS CITIZENS (Simon, Nov 29), none of them PRMF's: the skip model, the action filter, joint
     stiffness as part of the action, planning, and SuperMimic's start bins - the learning focused on the sections
     that fail. Every actor commands stiffness and acts through the filter; plans run on the physics in training and
     through jumps at runtime; the skip model is Track J; every start, of every kind, is drawn by the bins.
  7. Cut: the one-step model as a planner's simulator, the EfficientTDMPC reproduction, FlowDPG on the action flow,
     the goal window, the starts' curricula.
  8. Two goals in order: the return (get up, walk back) proven on the tracker; then PRMF's navigator on top.

NAMES. v6's tracks: A the tracker (v5's foundation, standing), W the ways back, S the student, K the kinematic flow,
H the hand-off, J the skip model. v5's names (V5 to V22, B1 to B290, its tracks P, F, J, E) keep their meaning and
are read in the archive; a B kept here keeps its number.

## 1. The goals, and what counts as proof

GOAL I, THE RETURN (v5's goal, kept). Beat SuperMimic from a couple of minutes of mocap - the dance, the get-up, the
walk, the run, mirrored, at speeds - on training time, tracking quality, robustness, and the fluid return from very
large perturbations. Its centre, in Simon's words (Nov 27): "Our main goal is to find a way to prove that flows and
plans, combined in a clever way, will help discovering ways to getup and walk back to the reference. Plans will be
good at discovering various ways to start walking back, and the flow should be able to learn from these plans without
collapsing to the average."

GOAL I RE-CENTRED (Dec 1, V51). Simon: "The reason our planners exist is so that our deterministic policy and later
our flow policy can return from slightly bigger perturbations than what is possible with basic supermimic. I dont
really expect it to really discover real complicated realistic humanlike getups and return from 3 meters shoves. We
should limit the total budget we give to planning to between 10 and 30%. Our real goal is to use a database of getup
animations and train a flow on them. Plugging the perturbed state in the flow will give a getup."
  * THE GET-UPS COME FROM THE KINEMATIC FLOW: a flow trained on a database of get-up takes, read from the body's own
    perturbed state - its pose on the floor as the flow's previous frame - generates a get-up, and the tracker
    follows it (Track H: H2 in the tracker's space, the slots, the live get-up). This is the run's centre.
  * THE PLANNERS ARE A HELPER: they lift the policy, then the flow policy, back from pushes somewhat bigger than
    SuperMimic takes alone. Their budget is 10% to 30% of a run's simulated decisions (`lab.PlanningBudget`,
    refused outside it); the trainer says their share of the rounds' time beside every progress line.
  * THE LINKS' WEIGHT changes with it: L5 (re-centred below) is the proof that matters; L1 and L2 measure the
    helper, at modest bars; L6 (planning at runtime) is parked with Track J.

GOAL II, THE NAVIGATOR (new: PRMF's deployed form, and the flow-matching plan's "ultimate goal ... to track in
physics the output of the flowmatching controller"). One action flow that acts from proprioception and a sparse
trajectory query, with no reference played at runtime: several ways from one state, two Euler steps a decision.

GOAL II stands on GOAL I's proof: the navigator's student is the return's student with another condition.

THE SCOREBOARD (v5's (a) to (f), kept; all measured by the judge, off the clock):
  (a) minutes to SuperMimic's success; (b) tracking error; (c) the fluid return from pushes - stayed up, pose back
  within 10 cm, place back within 0.5 m, excess jerk; (d) the blend's response; (e) unpushed smoothness;
  (f) GET UP AND WALK BACK - the fallen probe (30 starts from lying frames under a standing reference) and the
      drifted probe (the reference 1, 2 and 3 m away, four directions): back within 6 s, its time, its path, its
      jerk.
  New with GOAL II: (g) navigation - the speed, direction and facing asked for, held in the physics (the flow
  plan's G3 measured on the simulated character); (h) the ways - at a start with two ways back, the share of each
  (S5); (i) the student's time a decision.

THE PROOF, in six links. Each has its number, its bar and its test written before its run (B264).
  L1 PLANS FIND WAYS BACK. In one run, lane returns whose way a planner chose come back more often than lane returns
     whose way was drawn without a choice (bar: 15 points on each kind, fallen and drifted), and both more often
     than the control's returns with no way at all (bar: 30 points).
     AS THE HELPER's MEASURE (Dec 1, V51): planned returns against ruled ones - the rule's way, no search - in one
     run, at the budget: 10 points on the fallen; the drifted read, not barred. Both above the control's returns.
  L2 THE WAYS SPLIT. Among the planned returns of one kind, each side - the get-up and its mirror; a turn left and a
     turn right when home is behind - is chosen for a quarter of them or more.
  L3 THE FLOW KEEPS THEM. The student alone - no planner, no way's reference in its servo, home's goal and a noise -
     comes back on the judge's probes; both sides appear, each in a fifth of its returns or more; and it is above
     the same student with its noise zeroed, which can only learn the average. Test: McNemar's on the probe's paired
     starts (B252), at 0.05.
  L4 THE LOOP COMPOUNDS (later). The student's own samples among the candidates raise L1's number.
  L5 THE KINEMATIC FLOW WIDENS THE WAYS (Track H). Ways the flow generates are lived and chosen, and the student
     comes back from starts no clip of the tracking set covers.
     RE-CENTRED (Dec 1, V51) - THE FLOW GETS IT UP. First kinematically: rollouts of the flow started at lying poses
     - the takes' lying frames, and the poses the pushes' falls leave - RISE AS THEIR TAKES DO in three of four
     (V53): the head above 0.8 of its standing height no later than the take's own rise from the same frame and 2 s,
     not in under a third of the take's time (a jump to standing), and the start held lying by the pose code. Then
     on the physics: from the fallen probe's starts and the pushed falls, the body's own pose read into the flow
     (V52) gives a get-up the tracker follows - back on its feet within 6 s of the takes' own rise in half the starts
     or more, and 15 points above the menu's get-up clip placed by the rule (W3), same starts.
  L6 PLANNING AT RUNTIME (Track J). With no copy of the world, the student's noise chosen through the skip model's
     jumps comes back more often than a noise drawn, on the judge's probes.
  TWO MORE, WITH THE NEXT FIFTY (Nov 30; section 11's last part) - PRMF's student, before and with its query:
  L7 THE FREE STUDENT (S6). With no reference and no pose in its goal, a student that reads the kinematic flow's
     noise lives the flow's motion on the physics: alone, 20 s or more between falls; its changes of clip a minute
     at least half the flow's own rollouts'; above the same student with its noise zeroed.
  L8 THE NAVIGATOR (H7; GOAL II's bar). Told where to go - a query, a noise, no reference - the student holds the
     speed within 0.3 m/s and the direction and facing within 20 degrees on the physics (the flow plan's G3, on the
     simulated character), a minute without a fall in half its trials; a push with two recoveries shows each in a
     fifth of them; above its noise-zeroed twin on both.

## 2. PRMF, and where each part lands

PRMF IN BRIEF. Phase 1 builds two foundations: (A) a kinematic flow - flow matching on mocap - that generates a
short chunk of reference motion from the character's context and a sparse trajectory query (planar positions,
velocities and yaw at 0.1, 0.3 and 0.5 s, the pelvis height); (B) an ensemble of five world models whose mean is the
physics and whose variance is the uncertainty. Phase 2 co-adapts three things. (1) A residual tracker - its PD
targets are the reference's plus an offset - trained by backpropagation through the world models on references the
flow generates, warmed up before the flow is touched. (2) The kinematic flow itself, moved by FlowDPG toward
references the physics favours, with no gradient through its sampler: flow times 0.5 to 0.95, the clean sample
projected in one step, the target moved along the normalised gradient of the tracker's return by a step that shrinks
with the models' disagreement, anchored by the mocap's own flow-matching loss, at a tenth of the tracker's rate.
(3) A student ACTION flow, begun from the kinematic flow with zero-initialised adapters for proprioception and
taught by PAIRED REFLOW: the noise that produced the teacher's reference is the noise of the student's own path to
the tracker's actions - so the paths are straight, two Euler steps are enough, and the student keeps the teacher's
assignment of noise to mode. Deployed: the student alone; action chunks of 16 replanned every 4 ticks; the noise an
Ornstein-Uhlenbeck process (0.92 a replan: a half-life of one step of the gait), so a character does not hop
between modes.

WHERE EACH PART LANDS:
  * THE KINEMATIC FLOW -> Track K, the flow-matching plan's flow (Control Operators'), then the same engine trained
    in the tracker's own space (H2). Not started.
  * THE WORLD-MODEL ENSEMBLE -> the foundation's world model, one head today. The gate's form is decided at H6 -
    PRMF's ensemble, a head that predicts the model's own error, or the physics' measured error (B296). InstantTrack
    found an ensemble's disagreement collapsed to 1e-4: evidence wanted before five models are paid for.
  * THE RESIDUAL TRACKER ON GENERATED REFERENCES -> the foundation as built (SuperMimic's reward through the world
    model; the action an offset on the reference's pose; the reference at runtime). On the clips today; on the
    flow's references at H3.
  * FLOWDPG ON THE KINEMATIC FLOW -> H6, PRMF's recipe as written; before it H5, the same step taken by the physics'
    choice instead of a gradient.
  * THE STUDENT BY PAIRED REFLOW -> Track S. The student flow exists - it copies the policy and acts on a lane; S1 to S3
    give it a command of its own, make it paired and teach it the ways.
  * THE DRIFTING NOISE -> the flow's noise correlation times, as built (0.5 s; 2 s through a return).
  * ACTION CHUNKS -> one decision's command at 30 Hz, through the action filter, as built. Chunks are an A/B at H7
    (B224).
  * NOT IN PRMF -> the four first-class citizens below.

THE FIRST-CLASS CITIZENS (Simon, Nov 29: "we also want to keep skip, action filter, and joint stiffness as action,
and planning, as first class citizens"). PRMF has none of the four; no step of v6 may drop or bypass one:
  * THE ACTION FILTER. Every actor's command passes through it at the foundation's constants (0.25; the stiffness
    0.5): the tracker's, a candidate's, the student's (S1), the navigator's (H7). A student is taught the RAW
    command - what the filter must be given for the applied command to be its teacher's (B310) - and reads the
    command applied before, as the policy does. Chunks, if tried, are chunks of raw commands through the filter.
  * JOINT STIFFNESS AS ACTION. The limbs' stiffnesses are part of every command and of every noise: a way is also a
    choice of how stiff to be - soft into the floor, stiff to push off it (B311). The student commands them as the
    tracker does.
  * PLANNING. In training, on the true physics: the ways' planners (Track W; built for action noise in v5's turn
    46). At runtime, through the skip model: a planner over the student's noise (J4). The plans teach the student,
    the jump and, later, the kinematic flow.
  * THE SKIP MODEL. Track J: a jump is a way's outcome - the plans' screen, the runtime planner's simulator,
    FlowDPG's gradient, the gate.
  * THE START BINS' SCHEDULE (SuperMimic's curriculum, v5's A5; Simon, Nov 29: "the start bin scheduling trick for
    learning supermimic policy should stay in the plan. It is important to focus learning on difficult sections").
    Each clip cut into bins; each bin's discounted return and failure rate kept; the starts drawn by a softmax over
    the bins' returns, with a share before recent failures - so the training spends its episodes where the tracker
    is weakest. IN FORCE, and every new start keeps it: a fallen or a drifted start draws its HOME moment by the
    bins (its lying frame or its drift is only how it begins), and an ending - on a way or not - is booked in home's
    bin, the moment it was judged against (built: v5's B275, and W2 here). The kinematic flow's references (H3) get
    bins of their own when they become starts.
THE DEPLOYED FORM, then: the student flow proposes ways from its noise; a planner scores a handful of noises through
the jump and hands the best to the student; the student's commands - PD targets and stiffnesses - pass through the
action filter. No reference of a way and no copy of the world at runtime.

WHAT WE ADD: THE PHYSICS CHOOSES. PRMF makes generated motion physical by a gradient through learned models, gated
by their disagreement. We own the simulator, and it is fast: a planner copies a character into C worlds, lives a
different way in each, and keeps the one that got furthest back. That choice is exact where models are worst - on
the floor, in a fall, 3 m from any data; it needs no gradient; it works before any co-adaptation; and it ranks whole
ways where a gradient would average them. PRMF's gradient then has a ground truth beside it (B296), and PRMF's
student a teacher the physics has already filtered.

THE RULE THAT JOINS PLANS TO FLOWS: ONE NOISE, ONE WAY (B291).
  * A WAY is a deterministic function of the character's state and a Gaussian noise that drifts slowly through the
    return: way = G(state, noise). Four generators, one interface:
      G0  the policy's action, the noise its exploration (v5's candidates);
      G1  the noise read as a choice among the clips' references - rise, its mirror, walk home, home (W3);
      G2  the noise driving the kinematic flow (H4);
      G3  the student itself (the loop, L4).
  * A PLAN is a noise: the planner lives C noises and follows the best.
  * THE STUDENT IS TAUGHT WITH THAT NOISE. An example is (condition, noise, action), the noise the one that made the
    action - not a fresh draw. A candidate that was not chosen teaches too: its own noise, with the action of the
    best candidate of its own kind of way - or of the best kind, where its own failed (B292). Every noise is taught
    one lived way.
  WHY THIS CANNOT COLLAPSE TO THE AVERAGE. A flow's path starts at its noise. Taught with a fresh noise, the best
  velocity at the start is the mean of the actions less the noise (B217): the first Euler step heads for the average
  of the ways, and only the later steps bend away from it. Taught with the noise that made the action, the target at
  the start is a function of the noise: no mean is a target at any flow time, the paths are straight, and two steps
  land where five did. A network that does not read the noise - a Gaussian's mean, or the student with its noise
  zeroed - can only regress to the mean of the ways: a get-up between the left one and the right one, which is no
  get-up. That is L3's control.

PRMF's FOUR FAILURES, AND WHAT ANSWERS EACH HERE:
  * kinematic hallucinations - motion no body can do    -> the plans live every way before anyone learns it; H5, H6.
  * a cold start's gradients corrupting the generator   -> the tracker first (it exists); the flow moved only by ways
    that were lived (H5); FlowDPG last, and gated (H6).
  * the reference in the loop at runtime                 -> the student: home's goal and a noise, PD targets of its
    own (S1).
  * hopping between modes                                -> the noise drifts, as the flow actor's already does.

PRMF AGAIN: THE VERSION WITH THE 6-STEP PROJECTION AND THE TWO-HEADED SKIP (Simon, Nov 30, night: "Study this version
of prmf that includes skip model and lerp state and action to be more in velocity space. Compare with what we are
doing, maybe improve the plan").
WHAT THIS VERSION ADDS to the one above. Control at 100 Hz, a chunk replanned every 4 ticks. ONE PARAMETERISATION FOR
THE MODEL AND THE POLICY, "six steps on" (60 ms): each head of the world model gives the state six steps on at its
step's mean rate, and a step of k is the lerp k/6 toward it; the policy gives the posture six steps on, and each
tick's PD setpoint is the lerp 1/6 toward it FROM THE MEASURED JOINTS. TWO HEADS over one trunk, one step and four,
both trained against the records in the states' own space and held consistent with one another. THE TRACKER's
ROLLOUT, four single steps then three jumps of four: sixteen steps in seven evaluations. The student gives the
projected postures, in chunks of sixteen.
PIECE BY PIECE - theirs, ours, the verdict:
  1. THE TWO HEADS AND THE PROJECTION. OURS: BUILT in v5, to the letter - `kit.WorldHeads`: a skip head of 4
     decisions beside the one-step head, each head's output the state 6 decisions on, a step z + (k/6)(P - z), the
     loss on the rolled states; a quarter of the world model's updates the skip head's (`first_run.zon`, the first
     nights). On the dense tanh model only: V9's normed model has one head, its output the change in units of each
     feature's running spread, its inputs read at theirs. That is what the projection buys a single head - an
     output of one fixed size, and an action that is not a hundredth of the other inputs - bought per feature
     rather than by one factor of 6. VERDICT: the same idea, already ours; nothing to build for the tracker.
  2. THE CONSISTENCY's DIRECTION differs. THEIRS pulls the one-step head, chained four times, toward the jump (the
     gradient stopped on the jump). OURS pulls the skip head toward the slow average's one-step head chained - the
     reverse. WHY: their jump reads the four actions of its steps; ours reads their mean, and a policy stepping
     through a jump holds one action, which no record ever did - only the one-step head knows what a held action
     does. A jump that reads its steps' actions needs no such teacher (B394).
  3. THE ROLLOUT, FINE THEN COARSE. OURS: BUILT in v5 (`policy_skip_steps`: 5 single decisions, then 5 jumps of 4 -
     25 decisions, 0.83 s, in 10 evaluations), run in the first nights - "skips gave nothing" (section 4) - and
     refused under V9's loss: SuperMimic's reward charges every decision, and a jump's inner decisions had no state
     to charge. WHAT THIS VERSION SHOWS: the lerp gives them one - the state j decisions into a jump is
     lerp(z, P, j/6) - so the reward can be charged inside a jump (B397). VERDICT: PARKED (section 12). V9's policy
     imagines 20 single decisions, 0.67 s - four times their sixteen ticks' 0.16 s - so nothing is short; a mixed
     rollout would only save evaluations (20 down to 4 single and 4 jumps), at most the policy's share of the dense
     layers' third of a round, and it needs a skip head on the normed model first.
  4. THE ACTION SIX STEPS ON, AND THE LERP FROM THE MEASURED JOINTS: a_PD = q + (A - q)/6 at each tick. WHAT IT IS,
     in our servo's terms - two things. (a) A first-order approach with a time constant of 6 ticks, 60 ms. Our
     action filter, 0.25 a physics step at 60 Hz, has a time constant of 3.5 steps, 58 ms: THE SAME SMOOTHING,
     anchored on the body where ours is anchored on the command applied before. (b) Where the servo recomputes it
     every step, it is exactly a spring six times softer toward A; and their servo is soft - 60 ms is a spring near
     3 Hz, where ours is 20 Hz, critically damped, its stiffness a limb's action over a factor of 3. VERDICT FOR
     THE TRACKER: no change. The filter and the stiffness are first class; a command that converges whatever the
     body does lets the servo push with its whole spring against a floor, which a get-up needs; and compliance is
     the policy's to choose, limb by limb.
     FOR THE STUDENT: PRMF's gives an absolute posture, as ours will (Q3's (a)), and its servo is handed a step
     from the measured joints toward it. S1 has that structure already with another anchor - its raw command is
     the filter's inverse, a step from the command applied before (B310). What is new to us is the anchor, THE
     BODY, and what it does to a network's error: V48 (section 13).
  5. THE STUDENT: the projected postures in chunks of 16, replanned every 4 ticks, two Euler steps; begun from the
     kinematic flow's own weights - it is the SIZE of the generator it replaces. OURS: one decision's command; the
     fifth run's student the policy's width, 680, two layers - and it learned slowly, copying a policy that had a
     reference to lean on. A student that keeps the ways has no reference: it holds the motion itself. VERDICT:
     chunks stay B224's A/B (N14); the student's size is a recipe's number at N8, read by a twin (B395).
  6. THE STATES' LERP KEPT ON THE MANIFOLD: rotations interpolated, then made orthonormal again (Gram-Schmidt).
     OURS adds each change to the two axes of every body and never straightens them; the model is trained on its
     own 8-step rollouts, so it has seen its own drift. A measurement before any kernel (B396).
  7. AS BEFORE: the ensemble and its gate (H6), FlowDPG at flow times 0.5 to 0.95 and a tenth of the rate (H6),
     paired reflow (S2), the noise an Ornstein-Uhlenbeck process (built), the query at 0.1, 0.3 and 0.5 s (K7) -
     now with sparse end-effector waypoints, which K7 takes when it comes. The student also reads its two last
     commands and its feet's contacts (B398).
WHAT IT SAYS ABOUT THE PLAN: two thirds of this version is v5's kit - the heads, the projection, the mixed rollout -
which the first nights ran and V9 then set aside for the normed model and the reward as the loss; nothing in it
argues for going back. Its one new lever for us is where the student's command is written from (V48); its two
warnings are the student's size (B395) and the rotations' drift (B396).

THE PROJECTION, TAKEN FURTHER (Simon, Nov 30, night: "we should continue investigating a lerp projection model. This
will make the model more velicity like, and i strongly think it could help. Maybe just a 3 step projection? That we
could lerp 1/3 with the current state to advance? My intuition tells me that such a model cannot do worse than a
normal next state model").
ONE FAMILY. Every such model steps a feature as z' = keep x z + a + b x output. What differs is the share kept and
the size of what the network says:
    THE CHANGE (ours, V9)          keep 1            b = the change's spread      the output: the change, in its units
    THE OFFSET PROJECTION (v5)     keep 1            b = the change's spread      the output: (P - z) / K - the same
    A PROJECTED STATE, K           keep 1 - 1/K      b = the state's spread / K   the output: P itself, a state
    THE SAME, AT ITS OWN PACE      keep 1 - 1/K_i    b = the change's spread      K_i = the state's spread / change's
WHAT THE CODE HAD. v5's projection is the SECOND line: its heads say the offset P - z (`LatentKit.stepScale`), and
with the change in units of its own spread the K cancels - that model is ours, number for number. In that reading
the intuition is exactly right and already where we stand: it cannot do worse, because it is the same model. What no
night has run is the THIRD line, PRMF's own words - "a predicted 6-step anchor state" - where the network says the
state itself and each step keeps only part of the state before.
WHAT A PROJECTED STATE IS. A leak: z' = (1 - 1/K) z + P / K. Two consequences, one each way.
  FOR IT: with the change, a rolled state is the first state plus every change since - an error made at step 2 is
  still whole at step 20, and the policy imagines 20 decisions through a model trained on 8. With a projected state
  each step keeps (1 - 1/K) of the state before: what the state holds of an old error fades, and a rollout cannot
  leave the range of the projections the network gives. It is the bounded, velocity-like step PRMF claims.
  AGAINST IT: the network must say the state as well as its change. An error e in P is e / K in the next state - but
  measured against that feature's typical change it is e x (K_i / K). And where the network is unsure, a projected
  state falls back toward typical states rather than toward "nothing moves": a body on the floor may be imagined
  rising by itself (B408 watches for it).
EACH KIND's OWN PACE, MEASURED on the minute's clips (robot_geno's test; K_i = spread / change's spread, a decision a
thirtieth of a second; the medians by kind, and the quartiles):
    angular velocity  1.7 (1.4 to 2.2)     velocity  2.5 (1.7 to 3.5)     rotation's axis  5.9 (5.1 to 7.3)
    position  9.1 (6.6 to 11.6)            up  21                          height  25 (18 to 35)
SIMON's 3 IS THE VELOCITIES' OWN PACE, and PRMF's 6 the rotations'. At a K of 3 the same error in the network's
output is 3 times as much of a position's typical change as it is with the output the change, 8 times as much of a
height's - the fall rule's own feature - and 0.8 and 0.6 of a velocity's and an angular velocity's. So one K cannot
be right for every kind; AT EACH FEATURE's OWN PACE the output's error weighs as it does for a change, for every
kind, and each feature forgets at its own rate: the fourth line, which no paper has, and which costs one kernel.
SO: "cannot do worse" holds for the offset form, which is ours. A projected state can do worse - on the slow
features - and can do better - where twenty imagined decisions drift. Which, is a measurement: V50, the bench.
BEFORE (D15, Sep 21): the model that integrates accelerations - the most velocity-like of all, SuperTrack's own - lost
to the latent one by 16 times at 8 steps; but it was trained one step at a time and the latent through its rollouts,
so that comparison never separated the form from the training. Its clean version waits behind the bench (B405).

## 3. What stands

BUILT AND IN FORCE (v5's text holds for each; the file map is v5's section 11):
  * THE SIMULATOR: robotgpu on the device (66 kernels, each covered by a host suite that runs on any machine) and
    its CPU twin.
  * THE TRACKER, the foundation V9: SuperMimic's reward as the loss, no critic (V10); the world model 3 x 1,024,
    normed; windows of 8; the action filter 0.25 and stiffness 0.5; imagined actions at noise 0.1; Muon; the slow
    average 0.995 judged. V13, the control of every night: V9 pushed from the first round, returns live to a
    deadline of 6 s (V14), the reference at runtime - a clock a world, speeds within 0.2, cubic blends every 3 s -
    the goal a decision ahead (V19), the root target on (V20).
  * THE RETURN LANE (v5's 44): a fifth of the episodes begin inside a return - FALLEN (the get-up's lying frames
    under another clip's standing reference) or DRIFTED (the reference placed 1 to 3 m away) - counted by kind in
    the round log.
  * THE JUDGE OFF THE CLOCK (45, V21): every clip, the push probes, the fallen and drifted probes (V18), the student
    judged alone; place back against the twin's drift (V22).
  * THE PLANNERS ON THE TRUE PHYSICS (46): 16 candidates a planner; the returns' first 1.5 s first, the farthest
    first; the score shaped by the return's potential (B219); the candidate ring and its favoured quarter.
  * THE STUDENT FLOW: taught the policy's action at the ring's real starts (B237), acting alone on a lane (B236),
    its noise drifting; judged alone.
  * THE ACTION FILTER AND THE STIFFNESS IN THE ACTION: in the tracker's loop, the candidates' and the student's.
  * THE START BINS' SCHEDULE (A5, first class: section 2): on the fleet and on the device alike, the bins folded
    every decision (`curriculum_round`), every kind of start drawn by them.
BUILT, NEVER RUN IN A NIGHT, NOW A TRACK: the skip model's kit (`kit.SkipModel`, `kit.WorldHeads`) - Track J.
BUILT AND NOT USED BY THIS PLAN (the code stays; no step here depends on it): the EfficientTDMPC agent and kit, the
one-step model's planner, the flow as a whole actor with FlowDPG and FPO, the label books' teaching of the Gaussian.
READ (Nov 29): the fifth run (five runs of 6 h, packed at v5's turn 43, before the return lane existed). Section 4.

## 4. What the nights found (v5's section 9, in a few lines)

  * The policies stay up when shoved hard and never walk back: the fourth night's control came back from 97%, 79%,
    6% and 0% of its pushes at 1, 2, 3 and 4-5 m/s.
  * Plans scored by the reward alone found nothing far from the reference: every term saturated - the best of noise.
  * The plans' weighted mean, followed and taught to the Gaussian, taught nothing: a mean nobody had lived.
  * A student taught on imagined states learned the pose and not the balance; taught on real starts and acting on a
    lane is the fifth run's question.
  * Skips and prioritised starts gave nothing; imagined actions need their noise.
  * InstantTrack v1.4's own negatives: an ensemble's disagreement collapsed to 1e-4; a wider root reward did not
    lower drift; a mixture of two decoders tracked no better.
WHAT THEY SAY TOGETHER: far from the reference nothing the tracker optimises says which way is back, and nothing it
has seen shows a way. The way has to come from something that knows one - the mocap - and be chosen by something
that cannot be fooled - the physics. Then a flow can keep it.

THE FIFTH RUN (read Nov 29; results_2.zip: 01 the control, 02 the plans teaching the Gaussian, 03 the student's lane
at a quarter, 04 losses lived 6 s, 05 the root target off; 6 h each, no return lane - it was built after the packing):
  * NO POLICY GETS UP OR WALKS BACK. 0 of 120 drifted starts and 0 of 9 fallen starts under a standing reference came
    back, in all five runs, at every judgement from iteration 1,000 on. Neither the root target (01 against 05), nor
    the long return (04), nor the plans' labels (02) moved it. THE ONE START THAT GETS UP is the get-up clip's own
    fallen start, where the reference is the get-up from that very lie: every policy follows it, in 4.8 s (2.9 s in
    02 and 03). The tracker can already follow a rise that begins at the body's lie - W3's RISE way, measured.
  * THE STUDENT's LANE AT A QUARTER (03) MADE THE BEST STUDENT BY FAR: alone it fell every 27 s against 5 to 12 s,
    tracked 0.90 of the time against 0.59 to 0.74, completed three clips of four whole against at most one, its action
    nearer the policy's (0.075 and 0.099 against 0.090 and 0.117) - and still rising at 6 h. Its policy paid nothing:
    2.1 cm, every clip completed, the pushes the best of the five (126 and 10-12 of 132 at 2 and 3 m/s; within noise).
  * THE LONG RETURN (04) COSTS NOTHING: the training's falls fewer (time to failure +15%), the judge and the pushes
    as the control's. A rise needs it: a lane's fallen start begins lost, and 2 s of aftermath end it mid-rise.
  * THE ROOT TARGET (05 against 01): nothing measurable either way - tracking 2.2 against 2.1 cm, the pushes alike.
    Kept: it is where a student reads home (S3), and it costs nothing.
  * THE PLANS' LABELS (02): nothing, as expected; rounds 6% slower; the fewest comebacks at 3 m/s (2-4 of 132).
  * TRACKING SATURATES EARLY: no fall on any clip from iteration 1,000 (36 minutes), 2.1 cm. The pushes: about 92%
    back at 2 m/s, 6% at 3, none at 4. The judge's time to failure no longer separates runs; the probes do.
  * STUDENTS LEARN SLOWLY: three hours is iteration ~4,600, where the best student fell every ~9 s.
  * MINUTES TO SUCCESS: 214 to 233 for all five - the third judgement in a row (iteration 6,000), an artefact of the
    schedule (1,000 then every 3,000), not of the learning.
  * THE COST: a round 2.35 s (2.49 with the plans' 8 x 16 candidates 8 decisions ahead); the device's time a third
    the Newton solve, a third the dense layers.

THE SIXTH NIGHT (read Dec 1, 09:39; results_3.zip: 01 the flow's motion tracked, 02 the clips tracked with the PCA
latent's flow, 03 the flow alone for 5 h): IT TRACKED NOTHING. Every start of 01 and 02 was ended by the queue "for
its silence" at the end of its flow's training - 01 four times at 1.80 h, 02 four times at 2.06 h - each start
training its flow again from nothing; 03 never began. What the night kept: the two flows' logs and quality curves.
  * THE CAUSE, TWO FAULTS TOGETHER. The flow's phase said nothing on the console while its networks trained - an hour
    and a half (01) or two hours (02) - where the queue holds a trainer silent for twenty minutes hung. And the
    queue, on the night's Windows machine, did not end the trainer at twenty minutes: it ended it at the first thing
    said after the training, every time - the moment the phase spoke again, and before that line reached the
    console. So the queue looked at the silence only when something came, and counted only whole lines as speech:
    its stream's wait did not return at its look's time there, and what came first was most likely a part of a line
    (the console keeps no line from after the training). FIXED (V55): the phase says its progress every
    five minutes of each network's training (`FlowReference.progress_minutes`, `ProgressLines`), and the queue counts
    anything it hears as speech. OPEN: a trainer truly hung on that machine would never be ended (B436).
  * THE TWO FLOWS, AS FAR AS THEY GOT (the curve every 30 minutes, four 20 s rollouts raw; the takes' own slip 0.035
    cm a frame and jitter 0.140):
        01, the autoencoder's latent (256)   rebuilds the takes within 0.08 cm a joint (worst frame 0.70)
             slip 0.71, 0.57, 0.87, 0.84 cm a frame at 30, 60, 90, 107 min; jitter 0.96, 0.69, 0.75, 0.68 cm;
             switches 0.00 a minute; novelty 0.47, 0.38, 0.48, 0.46 steps; the loss 0.31 to 0.013-0.018
        02, the PCA latent (128 axes)        rebuilds the takes within 1.72 cm a joint (worst frame 10.27)
             slip 0.95, 0.90, 0.96 at 30, 60, 90 min; jitter 1.33, 1.17, 1.16 cm; switches 0.75 a minute;
             novelty 0.45, 0.46, 0.43; the loss to 0.04-0.05
    The autoencoder's flow is the cleaner - slip 12% less, jitter 40% less - and never changes clip in 20 s; the
    PCA's branches, 0.75 times a minute, at a 23-fold rebuilding error. Both slip 16 to 27 times the takes and
    jitter 5 to 9 times, raw: the display (the smoothing, the feet) is what the tracker gets, and no rollout of
    either reached it. 01's slip was best at an hour (0.57) and worse after; both hips reach 4 to 6 cm from the floor
    in some rollouts - lying.
  * THE NIGHT's QUESTIONS (section 7) ARE STILL OPEN: whether a flow's motion can be tracked (01), whether the
    latent's choice matters to the tracker (02), what five hours buy (03). They are N7's to answer, with the fix.

THE SEVENTH NIGHT (read Dec 2, 08:55; results_4.zip: 01 everything, the flow 3 h then SuperMimic 5 h; 02 the rule
rising by the flow's get-ups, 3 h; 03 by the motion capture's, 3 h - every run finished, 14 h in all): NO TRACKER
GETS UP, AND THE FLOW's GET-UPS NEVER REACHED ONE.
  * NO FLOW GET-UP WAS BAKED: 0 of 24 passed the audit (9 for the feet's slip, 2 for a joint's jump). So 02 rose by
    the minute's get-up alone, and the night's comparison became the rule's source - the minute's get-up (02) against
    it and the database's lies (03): nothing differs, in the training's falls, its rises or any probe. And 01 against
    03 became two runs of one tracker (their recipes differ only by the rise source, the same with no flow get-up):
    the night's noise floor.
  * THE FALLS' POSES ARE NOT IN THE CODE: their starts rebuilt within 67 cm a joint (the takes' lying frames 0.05),
    the decoded first frame's head 0.13 to 0.66 of standing BELOW the floor, the first quarter second's fastest joint
    151 m/s (the takes' 1.0): each fall's get-up began from a pose the autoencoder made up. The copy turned around
    reads a limp fall exactly (checked Dec 2: the head at 0.116 m in the flow's frame, Geno's at 0.116) - the fault
    is the autoencoder's, trained on poses actors make, encoding one they never make. The falls carried into rises
    (B418, built after the packing, on by default) train both networks on such poses: N8's fall probe's start gap is
    the first number to read.
  * THE TRACKER STILL NEITHER GETS UP NOR WALKS BACK - the fifth run's finding, now with 24 minutes of falls and rises
    tracked and 218,000 rise ways given. The training's fallen starts come back 18 to 21% of the time, flat from
    iteration 500 to 7,780 in all three runs. In the returns' probe, pooled over every judgement: lying under a
    standing reference, 0 of 99 rise; on the rule's ways, 16 of 55 of the dance's rise (none comes back), 0 of 44 of
    the walk's and the run's; the get-up clip's own lie - the reference rising from that very pose - 22 of 22, back in
    3.4 to 5.6 s. Drifted starts: 0.4 to 1.7% back, every one up and in its pose, never in its place. The policy's
    imagined root rides 1.45 m from the reference's once the pushes are at full speed: lost states dominate its
    rollouts, and nothing in them says the way back.
  * THE PUSHES: back from 2 m/s 70% (02) and 72% (03) at 3 h, 85% for 01 at 5 h, rising still (45, 64, 79, 73, 85%
    at its five judgements); 3 m/s 2 to 5%, 4 m/s none - 69% of the 3 m/s pushes stay up and never return. Below the
    fifth run's 92 to 95% and 6 to 9%: the database is 86,396 of the 93,596 frames trained, the judged clips 8%.
  * TRACKING SATURATED: every judged clip completed at every judgement, no judged fall from iteration 1,000.
  * THE FLOW (01's, no rise goal - the goal came after the packing): the autoencoder rebuilds the takes within 0.05
    cm a joint (worst frame 0.86) in 21 minutes; the flow trained 188,401 updates (38% of the reference's 500,000)
    at 45 ms, its loss still falling at the end (0.23 to 0.078) and its curve still improving (raw slip 2.17, 0.96,
    0.88, 0.78, 0.61 cm a frame; jitter 2.89 to 0.85; novelty 3.5 to 0.57 steps). Raw slip 13 times the takes',
    jitter 5.4; shown with the reference's locks 3.7 and 1.3 times; with the lock released at 20 cm, slip 1.25 times
    the takes' at the same jitter. Its rollouts fall and rise as the database does (hips from 4 to 85 cm); from the
    takes' lying frames 16 of 24 rise, 11 within their take's own rise - often to the frame (4.72 s against 4.85,
    2.52 against 2.48): it replays. The autoencoder's update ran at 6.7 ms against the 13.9 timed: the phase ended 15
    minutes inside its budget.
  * THE BRANCH MEASURE IS BLIND WITH THE DATABASE: every database take is labelled "get-up", so every frame of every
    rollout read get-up - 0 switches by construction.
  * A LEAK FROM THE FLOW's PHASE: in 01 and 02, every log column of a part the tracker lacks (the lookaheads' world
    loss, the reward critic, the planner's gain, the critic's values) reads one constant, the same in both, 0 in 03 -
    the flow's weights showing through the statistics block, reserved and never zeroed. And the world model's loss,
    01 against the same tracker in 03, is 20% higher throughout in its own units (6% in the clips'), 02 between them:
    leftovers may reach the training too. Unproven - two runs - and cheap to remove (B504).
  * THE PLANNERS' LABELS NEVER TEACH: every stretch is dropped "after a loss" (50 to 66 a round, none kept) - they
    plan for characters already lost, and the label books keep only stretches lived on the reference. The planners
    cost 9% of the device's time (0.19 s of a 2.2 s round: the world model 0.80, the physics 0.49, the policy 0.35).
  * THE WALK WAY: never chosen in 8 h - the rule's ways rise 218,000, run 48,000, home 13,600, walk 0; the
    planners' alike.

## 5. Track W - the ways back, chosen by plans

W0 READ THE FIFTH RUN. DONE (Nov 29; section 4 has the numbers). 01 against 05: the root target brings no return,
   and costs nothing - V20 stays, as home's place for a student. 01 against 03: a lane of a quarter costs the tracking
   nothing and makes a far better student - a quarter in every recipe from now on (B249's share, measured). 02:
   nothing, as expected. 04: the long return free - 6 s in every recipe that begins returns. And no policy of the
   five walks back or gets up, while every one follows the get-up from its own lie: the ways are the way.

W1 THE POTENTIAL IS THE RETURN FORGONE ON THE WAY BACK (B294; replaces B219's three bounded terms).
   WHY. B219 prices the heading against HOME's heading. A character pushed 3 m ahead of home must turn its back to
   that heading to walk there: the half turn costs 100, and each metre gained pays 50 - over a lookahead of a
   second, to turn round and walk scores BELOW standing still. Plans scored so learn to wait.
   WHAT. Phi(s) = -(r / (1 - gamma)) x (1 - gamma^N(s)): the discounted reward lost over the N(s) decisions the way
   back needs - r the reward's best (5 a decision), gamma the policy's discount (0.983). N(s) = 30 x (RISE + TURN +
   WALK), in seconds: RISE the get-up clip's own time from lying to standing, by the share of home's head height
   still missing; WALK the distance to home's root over the walk clip's speed; TURN the heading's error over a
   quarter turn a second - the error measured to the BEARING of home while further than 1 m, to home's heading
   within 0.5 m, blended between. Far away Phi tends to -r / (1 - gamma) = -294: the planners' cost of a loss (300)
   is the limit of an endless way back - one scale for both.
   Still a potential - a function of the state alone - so the shaping telescopes and changes no optimum (Ng, Harada,
   Russell 1999).
   BUILD: `rbt.ReturnPotential` and the device's score kernel; the bearing as a fourth number of the tracking
   error; the rise time and the walk's speed read from the clips at setup.
   CHECK: the host's score test with the new terms. Hand tests: turned to the bearing and 0.8 m nearer scores above
   standing still at 3 m (it scored below); a head 20 cm higher scores above lying.
   BUILT (Nov 29), on the fleet's side and the device's. `rbt.ReturnGap` - the floor's distance, the bearing's
   error, the heading's error, the head height's gap - by `rbt.returnGapOf` from two roots and two head heights,
   read along the root's facing (`TrackingSettings.root_facing`, a row of the step's options). The device keeps one
   a world (`return_gaps`, written by `judge_tracking`); the score kernel and the host's choice of planners take
   the potential from it (`ReturnPotential.of(gap, discount, decision seconds)`). AS BUILT, two things beyond the
   text above: the rise is the share of `rise_height` (1 m of head height) still missing; and a body on the floor
   has no heading worth reading, so while its head is down its turn counts as a quarter turn and its own heading
   comes in as it rises - rising always shortens the way back (a run's options are checked for it).
   THE RATES FROM THE CLIPS (Nov 30): the rise's seconds and the walk's speed were options at their defaults
   (2.5 s, 1.2 m/s); a run with planners and ways now reads them from its own clips at its start
   (`track.wayRatesOf`, the trainer's `potentialAtTheClipsRates`) - on the minute, 3.70 s and 1.20 m/s.
   CHECKED: the gap's and the potential's unit tests (the worked numbers above); the twin's gap against the fleet's
   own bodies over six decisions, to the bit; the host's score check, shaped and telescoped, on the twin and on
   lavapipe.

W2 HOME, AND THE WAY (B295; the "home playhead" B229 asked for).
   Each world keeps two clocks: its REFERENCE - what the tracker reads, the reward judges and the records hold, as
   today - and HOME, the reference it must come back to. Outside a return they are one. In a return that follows a
   way, the reference IS the way, and home plays on at its own time. From home come the potential's numbers, the
   verdict "back" (V14, Geno's limits) and the student's goal (S3). To the tracker, its reward, the world model and
   the ring, a way is one more blend: nothing in the learner changes.
   BUILD: home's clock a world, on the fleet and on the device; the tracking error's home terms; a record's second
   clock (fifteen numbers); "back" read against home.
   CHECK: the twin and the device agree on home's terms through a blend away and back; every existing test as it
   is - home is the reference wherever no way is taken.
   BUILT ON THE FLEET (Nov 29): `rbt.Way` (a clip's frame, a speed, the frame of the floor it is placed on);
   `Fleet.beginWay`, `returnHome`, `homeClipOf`, `homeClockOf`, `homeReferenceAt`, `characterTrajectory`,
   `gapFromHome`; home's clip and whole clock kept and stepped beside a way; the step judges the episode's rule,
   the task's own limits, the fall and the clip's end against home, keeps each character's gap from home, and
   books an ending in home's bin. FOUND BUILDING IT: A WAY BEGINS AND ENDS AS A CUT, NOT A BLEND (B314) - a blend
   is for a character on its reference; one given a way is not, so the way's frame is placed on the body and the
   reference comes to it. No new kind of blend is needed, and the cut back home is exact.
   CHECKED: a way in the fleet - placed on the character, home to the bit the reference of a character that stayed
   on it, a decision judged against home, the cut back; the twin against the fleet through endings and bins, as
   before.
   BUILT ON THE DEVICE (Nov 29): a world's home (`follows_way`, `home_clip`, `home_origin`, `home_steps`,
   `home_speed`, `home_placement`), stepped by `advance_frames`; two errors judged (`tracking_errors` against the
   way, read by the rewards; `home_tracking_errors` against home, read by the rule, the loss fraction and the
   episode's verdict); the gap from home, the clip's end and the ending's bin against home; ways given by the host as
   orders (`WayOrder`, `Sim.giveWays`, `CpuTwin.giveWays`) and carried out by one kernel (`begin_ways`). TWO RULES
   FOUND BUILDING IT, on both sides: A WAY BEGINS ONLY OUTSIDE A BLEND (`Fleet.canBeginWay`) - so home is a clip, a
   playhead and a placement, never a blend, and no blended home's bodies are kept on the device - and A CHARACTER ON
   A WAY DRAWS NO BLEND. The cut back home is an order (W3's HOME way), not automatic at a return: the plans and the
   rule choose when the way has led near enough.
   CHECKED: the twin against the fleet through a loss, a way begun, five decisions on it and home again - every
   carried array, home's among them, the observations and the tracking terms, the error from home and the rule's
   verdict, to the bit, the split asserted (near the way, a metre from home); the device against the twin on
   lavapipe through a way begun, a return judged against home and the order home; the other tracking scenes with
   the home arrays and the gap compared.
   MOVED TO S3: a record's second clock (home's). The records hold the reference's clock - the way's, what the
   tracker follows; the student is the first reader of home's, so it is built there.

W3 THE WAYS FROM THE CLIPS (G1; B229, B235, B258, B304).
   The menu a returning character is offered, each a reference the tracker already knows:
     RISE  the get-up clip, or its MIRROR, from the lying frame nearest the character's pose (the root's up axis
           and heading), placed on the character. Offered while the head is under half of home's.
     WALK  the walk clip, or its mirror, from a frame whose feet match the character's, placed on the character and
           turned so that its next second travels toward home's bearing, at a speed within the clock's range. The
           run clip likewise beyond 3 m.
     HOME  home itself, blended into at its own time. Always offered; the only way within 1 m and a quarter turn.
   A way begins as the clock's cubic blend from the reference re-placed on the character
   (`placeReferenceOnCharacter`, `startBlend`): the reference comes to the body, then leads it.
   THE CHOICE IS READ FROM THE NOISE: four fixed unit directions in the action's noise give four standard normals -
   the mirror (its sign), the kind among those offered, the frame among the nearest few, the speed. The mirror's
   direction is odd under the body's own mirror, so a mirrored noise chooses the mirrored way.
   WHAT THE PLANS CHOOSE HERE: the side, the frame, the speed and the moment to go home; a rule could choose the
   kind. Their full part comes at H4, where the menu is a flow's and no rule exists.
   CHECK, AND THE PROOF's FIRST NUMBER (no training): THE WAYS' PROBE. The judge's fallen and drifted probes again,
   the judged policy following the plainest rule - RISE while down, WALK while far, HOME when near. Beside the plain
   probes at every judgement from then on: how far the tracker follows a way home is the ceiling of what plans can
   choose. Run first on the fifth run's control policy, if its files come back.
   FOUND BEFORE BUILDING IT (Nov 29). (1) THE WAYS ARE CHOSEN ON THE HOST; THE DEVICE PLAYS CLOCKS (B315): matching
   a frame to a body and a direction is a search over the clips' frames, done on the CPU from states read back -
   for the fleet's probe and for the planners' candidates alike - and a world is only told its way's clock. No
   search kernel. (2) A HOME THAT TRAVELS OUTRUNS A WALK (B316): after a three-second get-up a walking home is four
   metres off, and the walk clip at its fastest closes on it at a quarter of a metre a second. The run clip is in
   the menu from the start. (3) A way is steered by being placed again: at each choice the same motion, its
   playhead kept, is put back on the body and turned toward home - a carrot always just ahead.
   BUILT (Nov 29), on the CPU fleet - the host's side, as B315 has it: `WayClips` (the get-up, the walk, the run,
   each with its mirror image), `WayKind`, `WayRule`; `WayFrame`, `WayClipFrames`, `WayMenu` (`wayMenu`: the get-up's
   lying frames, every walk and run frame that travels 0.5 m in its next second; each read as a body is - the root on
   its trajectory frame, the two feet seen from it, the next second's travel); `ruledWay` (down: RISE from the lying
   frame whose lie is nearest, placed on the body; far: WALK - RUN beyond 3 m - from the frame whose feet match, or
   from where the way has got to, placed on the body and turned toward home; near: HOME) and `followRuledWay`. THE
   WAYS' PROBE: `ReturnProbe.ways` - every fallen and drifted start follows the rule every half second, and every
   measure of the probe now reads HOME (`Fleet.homeReferenceAt`; the reference itself where no way is followed).
   The trainer's judgement runs it beside the plain returns probe, for the policy, its lines labelled
   "<clip> on ways" in `returns.csv` (`wayClipsOf`: the ways' clips by their labels, the mirror images after the
   judged clips).
   AS BUILT, NOT AS THE TEXT ABOVE: the choice is by the rule, not yet read from a noise - the noise's four
   directions come with W4, where candidates need them; a way's speed is the clip's own.
   CHECKED: the rule on the robot's two clips (the dance standing in for a walk) - a lying character rises, the
   get-up placed where it lies; a character 3 m from home walks, and the walk's next second points at home (cosine
   0.9999); at home nothing; near home on a way, home. The ways' probe runs; the plain probe's test as before.

W4 THE PLAN IS A WAY, LIVED (B220, B221, B244, B288, B303).
   A return's planner draws C = 16 noises. Each candidate world begins its noise's way (W3), and the policy acts in
   it on that way's reference with the noise as its exploration. The score: the reward along the way (how well this
   body follows it), less a loss's cost, plus the potential's shaping toward HOME (how far back it leaves the body).
   THE BEST CANDIDATE IS FOLLOWED AS IT WAS LIVED: the character takes that noise - the same way, the same
   exploration, and by the physics' determinism the very trajectory that was scored. No mean of candidates exists.
   THE FIRST REPLAN IS WIDE: every kind offered and both mirrors get candidates before any is drawn twice. LATER
   REPLANS COMMIT: candidate 0 is the way under way, kept unless another beats it by a margin; half the rest vary it
   (frame, speed), half are drawn anew. A return whose potential has not risen in 2 s gives its planner up.
   A way needs time to show where it leads: the returns' lookahead a second (30 decisions), replanned every half
   second - the recipe's numbers, set once the round's cost is measured (budget: section 11).
   Candidates' records go to the candidate ring alone - none into the world model's batches.
   CHECK: device scenes with the servo alone - the chosen candidate's way becomes the character's and its next
   decisions equal the candidate's; the first replan covers the menu; the score as the host computes it.

   THE HOST's SIDE BUILT (Nov 30, the fifty's turn 2), on the CPU fleet, beside the rule:
   - THE WAY's CODE (`track.WayCode`, `WayCodeDirections`): four fixed directions of the action's noise, of length 1
     and at right angles; a noise's parts along them are its code - the side, the kind, the frame, the speed. Each
     is read as a share, Phi of the number: uniform for a drawn noise, so a choice among n is even and the speed is
     even over 0.8 to 1.2. HELD (`hold`, B362): a kept way's four numbers put back into the noise after every drift,
     the rest of the noise untouched.
   - THE BODY's MIRROR OF AN ACTION (`rbt.ActionMirror`), which the side's direction needs: every body's partner by
     its place at rest; a turn mirrors with its sense reversed (about -R w); each dof's mirrored axis written on its
     partner's own axes. M is its own inverse and transpose; the side's direction is a part M turns over (v - M v),
     the other three parts it keeps (v + M v): THE MIRRORED NOISE READS THE OTHER SIDE AND THE SAME KIND, FRAME AND
     SPEED. The limbs' stiffnesses go to their partner limbs'.
   - THE CODED WAYS (`track.codedWays`, `CodedWays`): one body, many codes - a planner's candidates. DOWN, a rise,
     its side and lying frame the code's; NEAR, home; else the kind's number among a walk, a run beyond 1.5 m, home
     within 2 m (the rule's own are 3 m and 1 m: between them the candidates differ, and the scores choose the
     moment). The frame among the 8 nearest the body, no two within a quarter second: the lowest number is the
     rule's own frame.
   - THE PROMISE (`track.wayPromise`, B305): the gap from home a lookahead on, from clocks alone. A way begun or
     kept: the way's reference then against home then. HOME, or a reference kept off any way: THE BODY WHERE IT IS
     against home then - see FOUND.
   - W1's RATES FROM THE CLIPS (`track.wayRatesOf`, `WayRates.appliedTo`): the get-up's seconds from its last lying
     frame to its head up, the walk's speed over the menu's own frames.
   FOUND BUILDING IT: (1) A PROMISE MUST COUNT THE BODY. Read as "where the asked reference will stand", going home
   promises a gap of nothing from any distance, and a screen by promise would send every candidate home. A way's
   reference is on the body; home's is not. (2) AXES NOT AT RIGHT ANGLES: the robot's shoulder is three hinges
   (2 1 1, 0 -1 1, 1 0 0); a mirrored axis read on them by inner products came out half again too long. The parts
   are solved for (a 3 x 3 system); for this robot M is then a signed permutation. (3) THE DIRECTIONS ARE PART OF
   WHAT IS TAUGHT: a student or a jump trained under a code reads it along these directions, so they are drawn once
   from a fixed seed (`CodedWays.directions_seed`) and never from a run's.
   CHECKED: the mirror on the robot - twice is nothing, lengths kept, and the body under M a stands at the mirror
   image of every place it takes under a (to 0.1 mm; under a itself, not); the code - the directions' right angles,
   the mirrored noise's code, the code held through a drift with a fifth direction untouched, the share's table;
   the coded ways on the robot's two clips - rises from the rule's frame and from other moments, the side's clip or
   its image, the speeds, home near, walk or home at 1.5 m; the promises; the rates; the rule's own test as before.
   THEN BUILT (Nov 30, night - turn 3's host pieces, ahead of the device's):
   - THE TRAINER SETS THE POTENTIAL's RATES AND BUILDS THE CODE's DIRECTIONS where a run's planners are set up and
     its clips hold a way (`potentialAtTheClipsRates`, `wayCodeDirectionsOf`). On the minute's clips: THE GET-UP
     RISES IN 3.70 s - the recipes' 2.50 was a guess a third short - and the walk goes 1.20 m/s, the recipes' own.
     A rise shorter than the potential's quarter turn keeps the recipe's, and says so. A body with no mirror of
     its action is refused at the run's start, by its reason.
   - GENO's MIRROR. His pose at rest is a capture's - not its own mirror image: his rest rotations differ from side
     to side, and his hands sit 2 cm apart from their images. THE MIRROR IS FOUND IN THE POSE WHERE A BODY IS ITS
     OWN IMAGE (`ActionMirror.ImagePose`): at rest for the robot; for Geno with every ball turned back to its
     parent's frame. The plane's normal is the root's own axis nearest the side; partners are found there, each
     dof's mirrored axis read on its partner's axes there. MEASURED ON GENO (75 numbers: the joints' and a
     stiffness a limb): twice is nothing (3e-7); under M a each body's frame is its partner's mirror image to
     5e-7 - exact - and his bodies stand within 3.0 cm of their images, his bones' own asymmetry (under a itself:
     frames up to a right angle off, bodies up to 63 cm); the code's directions build, and the image of a noise
     reads the other side and the same kind, frame and speed.
   - THE BODY READ BACK (`track.WayBody`, `codedWaysFor`, `wayPromiseFor`, `ClipClock`): the choice and the promise
     take a body - its root, its head's height, its two feet - and home's state or clock as values; the fleet is
     read for its clips alone. A character of the CPU fleet and a world read back from the device go through one
     code; the fleet's own calls (`codedWays`, `wayPromise`) are these with the character's values.
   THEN BUILT ON THE DEVICE (Nov 30, night - the fifty's turn 3; Simon: "Lets work on getting as far as possible in
   the plan. And review as you go, and write understandable code"): `robotgpu_host.PlannerWays` and three steps of a
   replan (`Sim.prepareWays`, `orderCandidateWays`, `orderChosenWays`), the recipe's `teacher.ways`:
   - WHERE A PLANNER STANDS, read back at a replan (`Sim.readWayStands`, `WayStand`): its root, head and feet, its
     home's clip and clock, its way's, its blend, its aftermath - every world's integers and six arrays of numbers
     in one round trip. A planner CHOOSES A WAY when it is coming back - in an aftermath, or on a way - and its
     reference is not blending.
   - THE CODE IS DRAWN AND HELD, NOT READ: each drawn candidate of such a planner draws four standard normals and
     holds them, at the noise's own scale, in EVERY KNOT of its plan (`WayCodeDirections.hold`) - so the plan reads
     its code at every decision, the knots between included (a held part is a straight line too). Read from one
     knot instead, the plan's later decisions would read other codes: one noise would not be one way.
   - THE BEST, WHOLE (`Planning.takes_best`, `bestAlone`): the weights one-hot on the best candidate - the "mean" is
     then that candidate, its knots and its score, and the plans' judgement runs unchanged (best less baseline). The
     planner follows it at every decision; its world begins the best's way and is observed again, as each candidate
     was after its own. A candidate before a block's first drawn one keeps the planner's way (the warm start goes on,
     the baseline measures the policy on it).
   - A WORLD A WAY WAS BEGUN IN THAT PLANS NO MORE IS SENT HOME at the next replan: a way is its planner's.
   - THE LAB: ways in one round, and not by planners alone. THE TRAINER: refuses ways where the clips hold none,
     says the ways lived beside every progress line (rise, walk, run, home, kept).
   CHECKED, on the twin and on lavapipe (vk-host-test "robotgpu ways"): two planners lying after their losses, home
   standing over them, sixteen worlds: both choose ways; the six drawn candidates read their codes back from every
   knot; all six given rises, each candidate's reference read back exactly as its way asked; each planner's plan its
   best's knots, followed at every decision, its reference its best's way; and stepped through the lookahead's eight
   decisions, EACH PLANNER's BODIES END WHERE ITS BEST CANDIDATE's ENDED, TO THE BIT. The fifth run's plans recipe
   with ways, dry-run on lavapipe (see the journal).
   THEN THE REPLANS BUILT (Nov 30, late night - the fifty's turn 4; Simon: "C"): `track.WayReplans`, the recipe's
   `teacher.way_replans`:
   - THE RULE FOR A BODY READ BACK (`track.ruledWayFor`): the fleet's rule on a `WayBody` and home's state - a kind
     already under way is kept, where the fleet's re-places a walk every decision. THE CODE THAT READS IT
     (`track.wayCodeOfAsked`): the reading turned around, each number at the middle of its share - the side's half,
     the kind's share among those offered, the first of the nearest frames, the speed's place
     (`WayCode.normalOfShare`, the quantile by halving). The coded ways' offered kinds factored out
     (`offeredWayKinds`), so the code and its inverse read the same table.
   - WIDE FIRST (B220): candidate 0 of a return's first choice the rule's way (B329) with its code; the drawn codes
     in MIRRORED PAIRS, the pairs' kind shares one to each equal part of (0, 1) (`track.drawWideCodes`) - every kind
     offered and both sides before any twice.
   - COMMITTED AFTER (B303): a planner's chosen way its COMMITMENT (`PlannerWays.Commitment`: kind, side, code, and
     its return - episode and decisions since the loss); at its next replans candidate 0 KEEPS the way under way, its
     code held; the rule's way next where the rule would leave it; half the drawn VARY the way (its side and kind
     held, frame and speed drawn anew); the rest drawn wide. THE MARGIN: the candidates that keep the way's kind and
     side - kept, varied, the baseline on it - chosen with a bonus of 2 decisions of the best reward, 10
     (`Planning.choice_bonuses`, `bestWithBonuses`): a switch beats them by more. A commitment dies with its return
     (another episode, or fewer decisions since the loss) or its way (a world committed to a way that is on none).
   - A STUCK RETURN GIVES ITS PLANNER UP (B288): every character's return followed at every choice of the planners
     (`PlannerWays.ReturnProgress.note`); a return that plans now and whose potential rose by 3 decisions of the best
     reward, 15, within 2 s ranks with the early returns past its first moments (`PlannerReading.is_progressing`); a
     stuck one falls behind those holding their reference.
   - THE WAY RECORD (B361, `track.WayRecord`): a record a candidate of every replan with ways - origin (the rule,
     kept, varied, drawn, as it was), what it asked, its code, the gap at the start, the promise, THE GAP IT ENDED AT
     AND WHETHER IT WAS LOST (two read-backs a replan), its score, whether lived - copied beside its lookahead's
     records in the candidates' ring (`CandidateRecording.waysOf`). Its rank is its row's scores'.
   - THE TRAINER's LINE: beside the ways lived, where they came from and the committed replans' switches.
   CHECKED, one pass: the CPU test (the rule for a body is the fleet's where nothing is under way; the rule's code
   reads back the rule's way, clip, frame and speed; the wide draw's pairs, kinds and sides); vk-host-test "robotgpu
   ways" on the twin and lavapipe, extended to a COMMITTED SECOND REPLAN - the rule's rise first and both sides drawn
   at the first choice; every candidate's code read back from its knots; every record ended where its world ended,
   scored as planned, one lived; at the second, both planners committed to their rises, keeping them first with the
   commitment's code, the varied holding side and kind, all eight with the margin, each living its choice again;
   the margin, the stuck return and the ranking as host tests; the plans recipe with ways dry-run (journal).
   LEFT: W5's thirds - with turn 5.

W5 L1's NUMBERS FROM THE ROUND LOG (B279). Half of the lane's returns get a planner; the other half take the way
   their own noise reads, unchosen. The lane's counts by kind split once more - planned, unchosen - a line a round
   and a curve in the lab: same run, same policy, same rounds. No planner on the CPU is needed.

## 6. Track S - the student: the action flow that keeps the ways

IN FORCE AS WRITTEN, FROM THE NEXT FIFTY (V40, Nov 30; Simon: "the student pd target flow"): S1's PD targets and
stiffnesses through the filter. V35's warm-started residual is not built: what it bought - a student that tracks from
its first round - is bought by a trained tracker's file and by hours of its own (V41, B360). S1 to S5 are the fifty's
turns 8 to 16; S6 is new, its turn 27 (section 11's last part).

S0 WHAT EXISTS. `FlowSettings.student`: the flow learns the policy's raw action at the ring's real starts, reads
   [goal | state | the action applied before], acts alone on its lane (`lane_share`), is judged alone, its gaps
   logged. Its loss draws a fresh noise; it samples in 5 Euler steps. Its action means what the policy's does: an
   offset on the reference's pose, through the servo damped toward the reference's motion.

S1 THE STUDENT's COMMAND IS ITS OWN (Q3, decided). In a return the student acts with no way's reference - and
   home's pose, standing 3 m off while the body lies on the floor, is no base for its servo. So the student commands
   PD TARGETS THEMSELVES (PRMF's a_PD; DeepMimic's action) AND THE LIMBS' STIFFNESSES, as the tracker commands
   offsets and stiffnesses; BOTH THROUGH THE ACTION FILTER, at the tracker's constants (0.25; 0.5); its servo damped
   toward rest; and it reads its joint angles and the command applied before, beside its state.
   WHAT IT IS TAUGHT. A teacher's applied command - the reference's pose plus its filtered offset, the damping
   toward the reference's velocity, its filtered stiffness - is first re-expressed as the applied pose target that
   makes the same torque at the same state, the stiffness unchanged. The student's target is then the RAW command:
   what the filter must be given, after the command applied before, for the applied one to be that (B310). The
   filter divides the student's own errors by four, as it does the policy's.
   BUILD: the servo's base and damping a world's (the lane's worlds), on the device and the twin; the re-expression
   and the filter's inverse at the gather; the student's condition with the joint angles; its pose targets
   normalised by the clips' joint ranges.
   CHECK: on the twin, a lane world given the policy's commands re-expressed lives the policy's trajectory - to the
   tolerance the two aims of a decision leave (B242), which the check measures.
   BUILT, THE DEVICE's HALF (Dec 5, B605): `robot.PoseCommandRange` - each number a place in its joint's range, -1 to
   1: a ball's rotation box, a hinge's limits, else the tracker's reach about rest - with `poseCommandTarget`,
   `poseCommandOf`, `poseCommandsOf`, `poseCommandTargets`, `askedActionNumber` (the filter's inverse) and
   `poseRampShare`. robotgpu: the first `pose_command_worlds` worlds commanded by pose (`reference_targets`), on a RAMP
   through each decision (`filter_actions`, each world's `decision_steps`, begun by `begin_decision`); every world's
   decision re-expressed as its LAST AIM, its joints' numbers (`aim_pose_commands` in `pose_aims_program`, into
   `aimed_pose_commands`) - the limbs' stiffnesses need none, every world's passing the same filter; a pose world
   begins its episode holding its start pose (`start_pose_commands`); the host's `Sim.setPoseCommandWorlds`. NO
   VELOCITY FOLD: the device's tracker is damped toward rest - `Fleet.trackingSettings` refuses a feedforward - so a
   tracker's target is its own re-expression, and B312 has nothing to decide. THE CHECK (robotgpu_tests), Geno
   following a tracker's filtered
   decisions at up to five radians a second, the ramp against one target held through a decision (the mean of the two
   aims; the last aim): floating, the joints' velocities 0.32 rad/s from the tracker's after a decision (1.4 and 0.70
   held), its joints within a degree and its bodies 1.5 cm, a drift of 10 mm over 40 decisions (14 and 46); on the
   floor bodies 8.1 mm (8.7, 25), joints 1.7 degrees (1.9, 3.5). The two aims' tolerance is the ramp's.
   BUILT, THE WORLDS AND THE JUDGE's FLEET (Dec 5, 08:14): the worlds commanded by pose are a SPAN
   (`rbt.PoseCommandWorlds`, `first_pose_world` and `pose_command_worlds` in the uniform) - a lane sits after any
   planner's candidates - and part of the tracking settings (`TrackingSettings.pose_command_worlds`): a trainer names
   its lane in its acting (`TrainerActing.pose_lane`), a fleet commanded by pose describes every world so, and both
   setters check the span fits (`requirePoseWorldsFit`); the host's own setter is gone. B640: robot_track's
   `CommandForm` (`Fleet.Options.command`) - a fleet commanded by pose ramps its joints' numbers through each decision
   (`driveOnce` told the decision's physics steps taken), aims at `rbt.poseCommandTargets` with no clamp after, and
   begins every episode with its start pose's command applied and as its action before (`startEpisodeAt`); the judge's
   and the probes' actions begin where the fleet's episodes begin (`Fleet.appliedActionsInto`), zero for a tracker.
   CHECKED: the twin against the CPU fleet commanded by pose, bit for bit (kit tests: six decisions through a loss, a
   return and numbers past every range's ends, with and without the limbs' stiffness; restarts in trouble, drifted
   and fallen, each begun at its start pose's command).
   BUILT, THE DEVICE's RECORDS (Dec 5, 08:58): a world commanded by pose records its decision in a TRACKER's FORM
   (`recordCommandAsTracker`: its command's last aim against the reference that many steps ahead,
   `jointPositionDifference` over the scale; a physics-rate filter of 1 assumed, B645) - the world model and the
   policy read every record's action as a tracker's; a simulator made with POSE RECORDS (`robotgpu.SimShape`, which
   replaces the plan shape as the makers' argument: `records_pose_commands`) keeps beside each record a block of its
   own (`pose_records`, `Counts.record_pose_command_numbers`, zn_mlp's `latPoseRecordWidth`): the pose command applied
   before the decision (`pose_commands_before`, kept by `aim_pose_commands` before it writes the decision's own) and
   the decision's own; every episode begins with its start pose's command as its aim, whatever acts in it
   (`start_pose_commands`); the host runs the aims before each record where the records carry them
   (`Sim.runRecordDispatches`). A SECOND RING, NOT A WIDER RECORD: the feature ring's layout has five kernels and the
   host's packing reading it; the pose ring is read by the student's gather alone. CHECKED (robotgpu_tests, Geno and
   the humanoid): each start's aim the CPU's `poseCommandsOf` bit for bit; the pose record's two commands; a tracker
   given a pose world's recorded action re-expresses it to the pose world's command within 1e-4.
   BUILT, THE KIT's LEARNING (Dec 5, 10:57): the POSE RING after the ring in its buffer (`Resident.pose_ring`,
   `initWithActions`' `pose_joint_numbers`, for a learner with a student) and the host's copy of the pose records into
   it at each record's index; the student's EXAMPLES at the policy's starts (`zn_mlp.lat_gather_pose_student`, into
   `FlowActor.PoseExamples`): the condition [goal | state | the pose command before | the stiffnesses given before],
   the label the filter undone toward the decision's own (`robot.askedActionNumber` at the offsets' and the
   stiffnesses' shares), each start's weight 0 in the lane; taught by FLOW MATCHING ALONE (`studentTrainingGradient`,
   `KitFlow.flowMatchingGradient` with row weights, `zn_mlp.scale_gradient_rows`) at the real starts; a student
   studies whether FlowDPG is on or not (the run file no longer asks for it). DROPPED: S0's copy of the policy's raw
   action (`studentActionRows`), `StudentSteps` (the fifth run's files edited), the CPU tests of S0, a student on a
   learner acting on the CPU (refused by name). THE TRAINER: its simulator made with pose records for a student, its
   lane named (`TrainerActing.pose_lane`, after the candidates), the student judged on a fleet commanded by pose. The
   saved options keep the seed aligned (`padding_after_flow`). CHECKED: the gather against the host's arithmetic, bit
   for bit; the lane's examples weigh its world out; the dry runs (journal).
   BUILT, THE GAPS (Dec 5, 10:57): B643 - the student's action against its teacher's label at the same state, in
   the units it asks in; the student's own loss in the log (`student_loss`).
   LEFT: the planners kept off the lane (B639); a twin round with a student and its lane, the student's loss falling
   and nothing outside the lane changed (the property S0's removed test held); later, the joints' readings in the
   condition, the lane labelled by its teacher (B648 - the device's policy row at a lane world reads the pose command
   before as offsets, as the judge's did: re-expressed first, as `teacherLabelAt` does), the clean label (B655).

S2 THE COPY, PAIRED (B299). An example's target becomes the policy's command WITH the example's noise as its
   exploration: mean + sigma x noise, re-expressed (S1). The noise now means one thing everywhere - the exploration
   about what the tracker would do - so: the student at noise zero is the policy's mean; the student with a drifting
   noise is the exploring policy; and a way's example (S3) has the same form. The target is affine in the noise: the
   paths are straight, one Euler step is exact. The judge reads the student at 1, 2 and 5 steps.
   CHECK: the kit's test "two plans distilled" again, paired: no sample between the two at 2 steps, where the
   unpaired flow left a tenth of them at 4.

S3 THE WAYS TAUGHT, EACH NOISE ITS WAY (B291, B292; with B218, B233, B258, B289).
   Three sources, one form of example - (condition with HOME's goal, never the way's; a noise; a command, S1):
     THE RETURNS LIVED: every decision of a return that came back, from the ring - its own noise, its own command.
       Whole returns, seconds long: the bulk of the data.
     THE CANDIDATES: a replan's C candidates grouped by kind and mirror. A group's best is its TEACHER when the
       potential rose along it by a bar; a group with no teacher takes the best group's. Every candidate, chosen or
       not, gives the lookahead's examples: the teacher's states, the candidate's own noise, the teacher's command
       with its exploration replaced by the candidate's own.
     THE LANE's STATES (DAgger): planners also plan from where the student went on its own; those replans teach
       the same way, and the lane's character goes on following the student (the item v5's turn 46 left open).
   Each example again mirrored - state, noise and command (B258). Half the student's batch these, half the copy
   (B233). FlowDPG's step on the student stays off.
   BUILD: the records carry the noise, the way's kind and mirror, and home's clock (a record's second clock,
   fifteen numbers, moved here from W2: the student is its first reader); the gather forms the three columns; the
   kit's flow loss takes its noise from the batch instead of drawing it.
   CHECK: a hand scene of two ways from one state, taught paired: at 2 steps the student's samples split as the sign
   of the noise's mirror direction does; with the noise zeroed they land between.

S4 THE STUDENT ACTS THROUGH ITS RETURNS (B236, B251, B223). On its lane the student's noise is redrawn when a return
   begins and drifts through it at the long correlation (2 s); 0.5 s elsewhere. The planners' candidates draw theirs
   from the same process: the noise the student is taught under is the noise it acts under.

S5 THE CONTROLS, AND THE WAYS COUNTED (L2, L3; B302, B227, B265, B270).
   THE NOISE ZEROED: the same student, the same data, the same lane, its noise zero in the loss and in acting. It
   cannot tell two ways apart, so it is taught their mean - PRMF's deterministic student. It replaces v5's "Gaussian
   taught the same" as L3's control: one difference instead of four.
   UNPAIRED: a fresh noise in the loss, as today - PRMF's ablation, read at 1, 2 and 5 Euler steps beside the paired.
   COUNTED: with the ways named by their noise no clustering is needed - a line a round of the planned returns by
   kind and mirror (L2). In the judge each fallen start's line says which side the body rolled to before its head
   rose and whether it lay face up or down; each drifted start behind home says which way it turned (L3: both
   sides present for the student alone).
   AS TWINS (V45, B373; the fifty's turn 16): the zeroed and the unpaired become second students of the paired one's
   run, a lane each - the same tracker, rounds and ways - and McNemar's pairs are pairs of one run.

S6 THE FREE STUDENT (new, Nov 30; B372, B335, B364, B381; L7).
   A student with no pose in its goal. Its condition: the body's state, its joint angles, the command applied
   before, and the kinematic flow's noise of this decision and of the last - and the query, once the flow takes one
   (H7). Its command is S1's. TAUGHT AS S2 TEACHES, on the worlds that track the flow's motion: the tracker's command
   there, re-expressed, with the noise that made the frame the tracker was following. Given the flow's previous
   frame a noise decides the next one, and a body that tracks is near that previous frame: the example is paired
   decision by decision, whatever the noise's process (B364). Its lane's worlds are on generated references too, so
   the tracker labels the states it reaches, and the lane's noise is the reference's own.
   AT RUNTIME it draws its noise itself, drifting: a body that dances, walks and runs as the flow's rollouts do, with
   no reference - PRMF's student before any query, and the navigator's first weights (H7).
   IT NEEDS NOISE IN VOLUME: eight baked minutes are 14,400 decisions, learned by heart. It comes with the
   references refreshed and the ways live (V42), where every round brings noise it has not read.
   CHECK (L7): judged alone - the seconds between falls; its motion measured as a rollout is (the feet by the
   judge's rule, the changes of clip a minute by the takes' nearest frames); its noise-zeroed twin beside it.

## 7. The sixth night - the kinematic flow, then SuperMimic on it (15 h: three experiments of 5 h)

RAN Nov 30 to Dec 1 - AND TRACKED NOTHING: every flow run was ended by its queue as the flow finished training (section
4, V55). Its questions below stand, for N7.

THE ASK (Simon, Nov 29): first "The next run will be a 15 hour run with 1 main 3 hour run and 4 3 hours ablations";
the night tests "the kinematic flow itself. Unconditional for now ... just condition on current state so we see random
branching through the 4 clips ... And use this kinematic motion as the ref of supermimic tracking." Then, the flow to
follow the reference precisely and its steps costing hours (V36): "Ok for the next night, lets just have 3 experiments
of 5 hours each. One of which can be only the flow. The others should warmstart the flow for just 2 hours before doing
supermimic on mocap and the flow result. Since we have only few clips, we should be able to limit experiments to 5
hours" (V37).

THE FLOW PHASE (KU4, KU7 to KU10): the reference's autoencoder and flow, trained on the minute's four clips and their
mirror images (the same cuts of the same captures the tracker's clips are), on the device, UNDER A TIME BUDGET: the two
networks take equal steps, as the reference's do (500k each); the steps' time is measured over the first ones and their
count then fixed so that the phase ends on its budget, the rate linear from 1e-3 to zero over them - the reference's
schedule, over the steps the budget holds. Then ROLLOUTS of the flow - each from a frame of the data, the next frame
drawn from the frame before alone, branching where the takes pass close, the feet locked as the reference controller
locks them - copied onto Geno (`robot_geno.copyClip`) as the tracker's clips are, and written into the run's folder as
BVH captures and pictures to look at.

IN THE QUEUE's ORDER - the proof first, so that a night cut short has it (recipes `sixth_night/`, Nov 29):
  01 THE FLOW's MOTION 2 h of the flow phase, then SuperMimic 3 h on the flow's rollouts alone: eight of 60 s, the
                       reference's sampler (fresh noise each frame, four Euler steps, the clip, the 0.75 smoothing).
                       The flow's motion IS the reference; the minute's clips are judged, never trained on.
  02 THE CLIPS         2 h of the flow phase, then SuperMimic 3 h on the minute's clips and their mirrors: the
                       control, the fifth run's tracker without its student. ITS FLOW IS THE LATENT's ABLATION (KU11,
                       B346; Simon, Nov 30: "Ok for pca 128 as a test"): 01's, over the poses' weighted principal
                       axes, 128, in the autoencoder's place - solved in seconds, the flow taking the whole 2 h.
  03 THE FLOW ALONE    5 h of the flow phase, no tracker: the recipe as far as five hours take it, its loss logged
                       - what the hours after two buy.
READ AS: "supermimic on mocap and the flow result" - one experiment on each. 02 trains its flow all the same: its
tracker starts at 01's hour. Its flow never reaches its tracker, so it costs the night nothing to make it the PCA's:
the night holds the reference's flow at 2 h (01) and 5 h (03), and the PCA's at 2 h (02). (Were it both on the two
together, 02 would be the clips with the rollouts and 01 the rollouts.)
The judge judges the minute's own four clips in 01 and 02, as every night has: the question is the tracker's, on
mocap it was or was not trained on. The judgements at 1,000, 2,500 and the tracker's end (B337).
WRITTEN IN EACH RECIPE's HEADER BEFORE THE NIGHT (B264): the judged clips' tracking (bodies, joints, falls) and the
probes (pushes; the returns' probes) of 01 against 02 at the same iteration; the flow's own measures - its loss,
its rollouts' foot slip, jitter and hips raw and smoothed beside the takes' (`flow_measures.csv`, KU5) - at 2 h in
01 and 02, at 5 h in 03.
ALSO READ (Nov 30, built for the night): the rollouts on Geno (H1's audit, `flow_clips.csv`) - 01's tracker's
clips audited beside the minute's before any policy follows them: 01 below 02 with the rollouts' fit or feet far from
the clips' puts the cause in the reference, not the tracker; and the branch graph (B354, `flow_transitions.csv`) -
Simon's "random branching through the 4 clips" pair by pair, with the curve's switches over 03's five hours.
WHAT EACH ANSWERS. 01 against 02: can SuperMimic learn from generated motion what it learns from mocap - and does it
track the mocap it never saw as well? 03 against 01's flow: whether two hours make the flow five do. 02's flow
against 01's: whether a linear latent holds the feet as the trained one does (the paper's "w/o Latent": foot slip
0.249 cm with its latent, 0.960 without) - the raw foot slip first, then the jitter; the losses are in two latents
and do not compare.
WHAT WOULD CHANGE THE PLAN. 01 far below 02 on the judged clips: the rollouts are not the clips' motion (G2's
artefacts, KU5) - a better flow before H3's live references (KU7 to KU10, the reference's), and 03 says whether
longer is the cure (then B338: the flow trained before the night). 01 near 02: generated references are trackable;
H3 live (a flow a world, on the device) is next, then H4 (the kinematic ways).
CUT FROM THIS NIGHT by its new shape (V37): V34's ablations - the clips and the rollouts together, the drifting
noise, the smoothing off - the A/Bs of the next flow night.
BEFORE IT (V38, the proof first): KU4 (built), the package, the gate, a dry run of each recipe on lavapipe. The time
before the night took KU7, KU9 (V39) and KU8 too: the night's flow is the reference's - its autoencoder (329 -> 512
-> 256 and back, 0.6 million parameters), then its flow over the latent of 256 (10 x 1,024, 15.1 million parameters,
batches of 2,048), as many updates each - and the feet locked as its controller shows them (KU10, landed Nov 30); run
02's flow the PCA's (KU11). ITS COST, read from the
log's lines (B340): a flow update is about 185 GFLOP, an autoencoder update a twelfth of it; the count both take is
what the device's two times make of the hours - the reference's 500,000 at 14 ms the pair, a fifth of them at 70 ms.

THE PROOF's NIGHT, AS IT WAS PLANNED (W4, W5, S1 to S5, J0, J1), waits behind it (section 11): its five runs were 01
the control, 02 the ways (planned and unchosen), 03 the student taught the ways, 04 its noise zeroed, 05 unpaired -
with the fifth run's learnings folded in: the lane at a quarter, losses lived 6 s, the student warm-started (V35).
NOW TWO NIGHTS OF THE NEXT FIFTY (Nov 30; section 11's last part): N7 holds the control and the ways (L1), N8 the
three students (L2, L3) - each from the week's tracker, commanding PD targets (V40).

## 8. Track K - the kinematic flow (the flow-matching plan, merged)

THE ASK (Simon, Nov 22): the Control Operators paper's flow-matching character in zimr, on geno_lab's examples and
zimrnum's GPU learning kit, everything on the GPU. "Our ultimate goal will be to track in physics the output of the
flowmatching controller. We will focus on navigation for now." In PRMF's words: phase 1's generator.

THE DESIGN STAYS IN ITS OWN FILE. `flowmatching_kinematic_character_plan.md` is this track's ANNEX: the pose vector,
the database, the autoencoder, the skip network, the control operators, the trainer and the frame kernel by kernel,
the speed levers, the risks. Its stages are named K here - K n is its F n, and its T n is Track H's H n - and their
order and every decision are this file's. Where the two differ, this file wins.

ITS GOALS (kept): G1 the autoencoder under 1 cm a joint; G2 uncontrolled rollouts stable, their artefacts within
twice the data's; G3 it goes where it is told (speed within 0.3 m/s, direction and facing within 20 degrees, a
trajectory point within 0.4 m); G4 every frame on the GPU under 4 ms on the RTX 5070; G5 usable within 10 minutes of
training; G6 a 60 s rollout copied to the ragdoll audits clean.

ITS DECISIONS (D0 to D9, Nov 22, kept): everything on the GPU; its own files; the reference's data split (39 takes
uncontrolled, the curated locomotion ranges for the controls, all mirrored: 1.09 M frames); an autoencoder, latent
128; the reference's skip network, 10 x 1,024; a small control-operator schema compiled to a featurizer; a Python
oracle and Zig property checks; the hand-off offline first; THE REFERENCE IMPLEMENTATION's NUMBERS AS THE BASELINE;
measure, baseline, then one A/B at a time.

WHAT THE MERGE CHANGES IN IT - three things, none of them the baseline (D8 holds):
  KA THE POSE VECTOR IS DESCRIBED, NOT FIXED (at K3). The engine takes a layout - joints, parents, what a pose
     holds - so that one database, autoencoder, flow and frame train on Geno's 35 joints (the reproduction) and
     later on the tracker's own reference (H2). A few lines at K3, against a second engine later.
  KB PRMF's QUERY AS A SECOND SCHEMA (an A/B after K8): positions, velocities and yaw at 0.1, 0.3 and 0.5 s and the
     pelvis height, beside the reference's trajectory at a third, two thirds and one second.
  KC THE NOISE DRIFTS (an A/B at K11): each frame's noise an Ornstein-Uhlenbeck step from the last instead of a
     fresh draw - PRMF's persistence - read by G2's artefacts and by how often a rollout changes its mind.
  And one lever more on K14's list: THE FRAME TAUGHT PAIRED (reflow on the flow's own samples), for two Euler steps
  where the reference takes four.

THE STAGES (unchanged; the annex has each whole):
  K0  the kit at the flow's shapes (the bench)         K8   the flow trained - the first RTX 5070 run
  K1  the takes read                                    K9   the frame, kernel by kernel
  K2  the database (ZFMDB001)                           K10  the lab (`examples/flow_lab`)
  K3  the pose vector (with KA)                         K11  the measures (G2, G3)
  K4  the autoencoder's kernels                         K12  the feet (optional)
  K5  the autoencoder trained, the latent table         K13  the page (later)
  K6  the skip network                                  K14  the speed levers
  K7  the control operators                             K15  FlowDPG after imitation (commands, artefacts)
K0 to K11 are the track's body. It needs nothing from W or S: it is built while the nights run.

K1 BUILT (Nov 29), `src/character_flow.zig` (a fast root; its closure `zm` and the codecs): `readTake` (the
fingers dropped by name, the file's channels composed in its order, rotations unrolled), forward and inverse
kinematics, forward kinematics with velocities, `mirrorTake`, scipy's `savitzkyGolay` (interp edges) and
`medianFilterNearest` (nearest edges), `prepareTake` (the simulation bone, the hips local to it, velocities, contacts).
THE REFERENCE READ, NOT GUESSED: its `train.py` is public (github.com/gouruiyu/ControlOperators), read as data; it
settled what the annex left open - the hips' forward axis is their local +z; the velocities' ends are
v_0 = v_1 - (v_3 - v_2) and v_last = v_before + (v_before - v_two_before); the mirror is applied to the GLOBAL
transforms, then inverse kinematics; contacts are the toes' speeds by forward kinematics with velocities (`fk_vel`).
ONE DEPARTURE, MEASURED: the mirrored rotations are made unit again - forward then inverse kinematics leave an end
joint 1.3e-5 short of unit (the reference keeps that drift; the change is a tenth of the oracle's tolerance).
CHECKED: the two filters against scipy 1.18.1's own outputs, to 1e-6 (fitted edges, the median's window and rank);
cubics reproduced to the last sample; the walk's 35 joints and 1,200 frames; the Euler composition against zimrmath's
XYZ order (it fails for the reversed order); the take's pose rebuilt from the simulation bone within 0.1 mm over 200
frames; the simulation bone on the floor and turned about the vertical alone; mirror twice the take; the mirrored left
toe where the right toe was, in the mirror; each toe down 20 to 90% of the walk, ten touchdowns at least; velocities
exact on a line and a steady turn, ends included.
LEFT FOR THE WINDOWS MACHINE: the annex's D6 oracle - the reference's own code on two 300-frame takes, against these
functions within 1e-4. The reference's code is not run here: downloaded code stays data.

KU THE UNCONDITIONED FLOW ON THE FOUR CLIPS (Simon, Nov 29: "Unconditional for now, so no motion matching future
trajectory, just condition on current state so we see random branching through the 4 clips ... And use this
kinematic motion as the ref of supermimic tracking"). The annex's flow with no control encoder, on the minute's
four takes, as the sixth night's reference (section 7) - the reference's flow, followed precisely:

THE REFERENCE AUDITED (Simon, Nov 29: "We need to make sure our flow matching setup follows precisely the reference.
Find differences between then and our code and plan. Are they all justified?"). The reference read whole, as data
(ControlOperators-main: train.py, networks.py, controller.py, control_encoder.py, control_operators.py, quat.py,
bvh.py), against character_flow.zig, character_flow_kit.zig and the kit. Every difference and its verdict:
  THE SAME, line by line: the takes' preparation (K1: the simulation bone, the mirror, the velocities, the contacts);
  the pose vector and its normalisation (Xoffset, one scale a kind, Xdist); the pairs - every frame but a range's
  first, never across ranges (`NullControlEncoder.training_controls`); batches uniform with replacement; t ~ U(0, 1) a
  row; the previous pose noised by sigma_max U(0, 1) a row times a normal a number, 0.5, in the spread's units; four
  Euler steps from t = 0 by 1/4; the clip to the data's range, the clipped sample fed back; the decoding, the root's
  velocities turned by its rotation before, the turn on the left; the 0.75 smoothing (the root's position and
  rotation unmoved by it, as in the reference); the start, a frame of the data decoded at the origin; 1e-3 linear to
  zero; batch 2,048; no gradient clip.
  JUSTIFIED: (j1) NO CONTROL INPUT - the reference's own `NullControlEncoder` (control_encoder.py:51-72, train.py:843),
  Null an empty vector; Simon's ask. (j2) THE DATA, the minute's four takes and their mirrors - Simon's ask; the
  statistics over them, as the reference's over its database. (j3) THE TWO-AXIS ORDER - `zm.twoAxis` lays a bone's six
  numbers in another order than `to_xform_xy`: a permutation of the network's columns, equivalent under an i.i.d.
  initialisation. (j4) THE SEED AND THE GENERATORS - no seed reproduces torch's draws; the distributions are the
  reference's. (j5) THE STILLEST SPREAD - a floor that never acts on a kind's scale (no kind is still, theirs or
  ours); on a still number it serves the whitening, which goes (u2).
  NOT JUSTIFIED, FIXED (Nov 29): (f1) THE NOISE - the kit's sum of four uniforms (kurtosis 2.7, tails at 3.46) where
  the reference draws `torch.randn`: now Box-Muller (`zn_mlp.latGaussian`, `hashed_gaussian`), for the source and the
  previous pose. (f2) THE OPTIMISER - Adam behind a clip: now AdamW with AMSGrad, decay 0.01 on every parameter
  (`kit_mlp.KitAdamW`, `adamw_amsgrad`), checked against PyTorch's step transcribed. (f3) THE AVERAGED WEIGHTS - the
  reference samples from its trained weights: the polyak average (the annex's S6) is gone, an A/B for later. (f4) THE
  STEPS - 20,000: the reference's 500,000 now the default; the budget is V36's.
  NOT JUSTIFIED, TO FIX (KU7 to KU10):
  (u1) THE AUTOENCODER. The reference's flow lives in its latent: MLP(329 -> 512 ELU -> 256) and back, the decoder's
     output times Xdist; trained on pairs of frames - 3 x the weighted L1, 15 x the weighted L1 of the pair's
     difference, 0.01 |Z|, 0.1 |Z1 - Z0| (Holden's per-bone weights, times the bone count less one for rotations and
     angular velocities) - by AdamW-AMSGrad, 500k steps at 2,048 pairs; Z then normalised by its mean and ONE scale
     (its dimensions' mean deviation), with Zdist, Zmin and Zmax (train.py:696-835). The evidence for leaving it - the
     paper's section 6.3.2, "far less impactful" without fingers - is less impact on another set, not none; and the
     reference's noise and scale (u2) are defined in that latent. Its size is the reference's, 256 (the annex's 128
     kept the compression ratio, with no evidence either). Its encoder is also Track H's (T5). THE PAPER AGAINST THE
     CODE (read Nov 30): d_z 128 (the code 256); the latent normalised by its dimensions' LARGEST deviation (the code
     their mean); the autoencoder 250,000 steps at 1,024 pairs, about an hour; the training pseudocode's optimiser
     RAdam (the code AdamW-AMSGrad). The port follows the code, the reference implementation, throughout.
  (u2) THE SPACE THE FLOW READS. Ours whitens - w = x / spread, N(0, I) in every number (the 102 still ones too), a
     uniform loss. The reference's flow reads z unwhitened; its source is Zdist x N(0, I), its velocity Zdist x V, its
     loss mean((Zdist V - (z - z~))^2) - uniform in z (Zdist^2-weighted in whitened units). The annex's 2.G kept that
     loss to the letter but changed what the network reads, and SkipCatMLP reads its input at every layer. Fixed with
     u1: the noise, the velocity and the loss scaled column by column by Zdist; the clip in z.
  (u3) THE NETWORK. Ours: the kit's flow network - three normed layers of 1,024 (linear, LayerNorm, Mish), its output
     layer zero, no skips. The reference's: SkipCatMLP 10 x 1,024 (networks.py:56-89, train.py:854) - a Linear and
     GELU, then nine times LayerNorm, the input concatenated, a Linear and GELU; the output a Linear over [h | input];
     the exact GELU (erf); LayerNorm's epsilon 1e-5, its gain 1 and bias 0; every Linear PyTorch's default, weights and
     biases U(-1/sqrt(fan in), 1/sqrt(fan in)). The paper's Table 1: without the skips "much more noisy and unstable".
     The exact GELU is built (`zm.erfc`, `zm.geluExact`, `gelu_fwd`, `gelu_bwd`); the network is KU7.
  (u4) THE TIME: three sine-cosine pairs where the reference reads one column, its input [z_bar | z_prev | t].
  (u5) THE FEET. The reference controller locks the feet and solves the legs after the smoothing, for what it shows
     (controller.py:529-781): a toe locked while its contact holds and it is within 0.2 m, the lock blended in and out
     by a cubic inertialisation over 0.2 s, released past 1 cm; the pelvis 1 cm down; each heel to its target by
     two-bone IK, then the heel's and the toe's look-at; the toe and heel no lower than the bind pose's. The unlocked
     pose goes on to the next frame. Ours gives the tracker the unlocked pose; it is to get the pose the reference
     shows.
  (u6) THE PARAMS BUFFER: SkipCatMLP 10 x 1,024 over [256 | 256 | 1] is about 15 million parameters - past the
     trainer's 2^23 params; 2^24 (four buffers of 64 MB).
  FIXED SINCE (Nov 29, late; KU7, KU9): u2 (the normalised space, the spread-scaled noise, velocity and loss, the clip
  in it), u3 (SkipCatMLP on the kit, PyTorch's initialisation), u4 (the time one column), u6 (params 2^24 - the
  activations 7 x 2^26, so that the module's struct of buffers stays under the compiler's 4 GB). AND (Nov 30, KU8):
  u1 - the flow lives in the autoencoder's latent of 256, the two networks taking as many updates each. AND (Nov 30,
  KU10): u5 - the feet locked and the legs reaching them, as the reference's controller runs (its two surprises
  ported as they run, KU10). Nothing the audit found is left. The pose's spreads are unfloored, as the reference's
  Xdist: 25 of Geno's numbers are exactly still and 77
  more are float rounding (1e-15, an end joint's rotation as two axes) - noise and velocity nothing there, as in the
  reference.
KU1 THE POSE VECTOR, ITS STATISTICS, THE FRAME DECODED. BUILT (Nov 29), `character_flow.zig`: `PoseKind`,
    `PoseLayout`, `writePoseVector`, `TakeRange`, `PoseStatistics` (`ofRanges`, `normalise`, `denormalise`,
    `clipNormalised`, the spreads, `reference_positions`), `PoseFrame`, `decodePoseVector`, `advancePoseFrame`,
    `startPoseFrame`, `Motion`, `captureOfMotion` (a motion as a BVH capture of the take's own skeleton, six channels a
    joint as the tracking set's captures have), `FlowExamples` (the normalised frames and their pairs, never across
    ranges). CHECKED: 329 numbers in the reference's order; every normalised number centred, its deviation its spread,
    a kind's spreads averaging one; 102 still (spread 0 or rounding's 1e-15): the simulation bone's vertical velocity
    and its two horizontal turns, and the nine of each of Geno's eleven end joints, their clip rounding about 0; the
    walk's own vectors decoded rebuild it - every rotation and the hips to float
    noise, the root integrated from its local velocities within 5 cm of the simulation bone's path over 10 s (the
    annex's F3); a motion written as a capture reads back as the take; pairs never cross ranges.
KU2 THE FLOW ON THE KIT. BUILT (Nov 29), `character_flow_kit.zig`: `KinematicFlowSettings`, `KinematicFlow(M)` (the
    kit's layout from offset 0; `upload`, `trainStep` in one recording, `drawBatch`, `recordLoss`/`readLoss`,
    `readWeights`, `sampleHost`). Its first form (the kit's flow network, whitened, `flow_noisy_conditions`) is
    replaced by KU7 and KU9's: the skip network, the reference's step, the rollouts on the device.
    THE AUDIT's FIXES (Nov 29): Box-Muller noise (`latGaussian`, `hashed_gaussian`); AdamW with AMSGrad (`KitAdamW`,
    `adamw_amsgrad`, the decoupled decay's field now `decoupled_decay`, Muon's and AdamW's); the trained weights
    sampled; 500k steps by default; the exact GELU (`zm.erfc`, `zm.geluExact`, `gelu_fwd`, `gelu_bwd`). CHECKED: erfc
    to 2e-7 relative and GELU against `torch.nn.GELU()`'s values; the GELU kernels to the bit against zimrmath; 16,384
    Gaussian draws - mean, variance and a normal's fourth moment; AdamW-AMSGrad against PyTorch's step transcribed in
    f64, the spike's second moment kept, the decay alone moving a weight with no gradient; the walk's flow still
    learning under the new optimiser.
KU3 THE ROLLOUT. BUILT (Nov 29), and moved onto the device by KU9: `RolloutNoise` (persistence: fresh or drifting;
    smoothing), `RolloutShape`, `drawRolloutNoise` (each rollout's chain of normals on the host), `sampleRollouts`
    (every rollout a row, frame after frame on the device, read back once), `decodeRollout` (the start at the origin,
    each frame decoded and smoothed on the host; the flow fed its own clipped samples). CHECKED on the twin: a
    two-second rollout written as a capture reads back as a take, finite, its hips between the floor and two metres.
KU4 THE TRAINER's FLOW PHASE AND THE GENERATED MOTION. BUILT (Nov 29, moved first by V38): the recipe's
    `task.reference` (`robot_lab.ReferenceMotion`: `source` `.mocap` or `.kinematic_flow`; `flow` a `FlowReference` -
    its hours, what follows it (`then`: `.track_rollouts`, `.track_mocap`, `.stop`), the rollouts' count, length,
    seed and noise, the network's `KinematicFlowSettings`, the log's cadence, the timed updates; its dry run's size;
    its problems); `GenoRun.isFlowAlone`; the run's files `flow_log.csv` (`FlowLog`) and `flow_rollout_NN.zclip` /
    `.bvh`; `robot_geno.minute_cuts` (the four cuts, one definition with the baking's constants) and `bind_bvh` made
    public. IN THE TRAINER (`tools/geno_trainer.zig`): the four takes embedded (`minute_take_*`, build.zig);
    `FlowTakes` (read, prepared whole, mirrored, the eight ranges); `trainFlowForBudget` (the first 200 updates timed,
    the device waited for, then the count fixed so the schedule ends on the budget; a log line every 500, the loss
    waited for); `runFlowPhase` (the rollouts read back where a resumed run finds them all; otherwise trained, the
    weights read back, each rollout sampled on the host from a frame of the takes, written as a capture, copied onto
    Geno from his bind pose, rested on the floor, written as a clip); `runFlowAlone`; `RunClips` holding a flow's
    rollouts last (`flow_count`, `firstTrainedClip`). THE SPLIT, TRAINED FROM JUDGED: `first_trained_clip` in the
    fleet's options, the tracking settings and the device's step options (a padding word of the rest row), one
    definition of a start's clip (`robot.drawStartClip`, the CPU fleet's restart and the device's `begin_reset` both
    call it), the blends' arriving clip among the trained (`BlendRule.first_trained_clip`), the lying frames found
    among them; with 0, every draw the one a fleet always made. The readbacks `readLoss` and `readWeights` now
    requests waited for (the trainer's module mirrors its buffers: no `readRange`). The sixth night's three recipes
    (`examples/geno_lab/recipes/sixth_night/`). CHECKED: the recipes read as the trainer takes them, each dry run's
    too, the two trackers the fifth run's control without its student; `drawStartClip` and the blends' draw - with
    four judged, every start and every arrival among the trained, each reached, and with none the old draws exactly;
    the whole compile; ON LAVAPIPE, the portable trainer's dry runs: the flow alone (7,200 frames of 329 numbers, the
    budget's updates fixed from the first, two rollouts copied onto Geno and written) and the flow's motion (the flow,
    then SuperTrack's 8 rounds on 2 rollouts with the 4 mocap clips judged).
KU5 THE FLOW's MEASURES, in its log and the run's console: its loss by step; its rollouts' foot slip under a contact,
    jitter, the hips' height range, and their BRANCHES - each frame labelled with the clip whose nearest frame it is,
    the changes of label counted (the "random branching through the 4 clips" itself).
    FIRST MEASURES BUILT (Nov 30, for KU11's reading): `character_flow.MotionMeasures` - the paper's (its Table 1, on
    a model's raw output): a toe's displacement across the floor a frame over the frames the motion's own contact
    plants it (the paper's toe joint and predicted labels; across the floor - the paper does not say), cm a frame; the
    joints' second difference, cm a frame; the hips' lowest and highest - summed over motions, merged (`addMeasures`);
    `Motion.ofRange` (the data as a motion), `contactBones`. The trainer measures the takes' eight ranges, then each
    rollout raw and smoothed, into `flow_measures.csv` (`RunFile.flow_measures`, `lab.FlowMeasuresLog`) and a console
    line. CHECKED: the walk's first ten seconds - its toes planted 81% of their frames, slipping 0.023 cm a frame, its
    jitter 0.060 cm, its hips 0.785 to 0.829 m; a held pose slipping nothing and shaking nothing; the held pose carried
    a centimetre a frame with both toes planted, slipping 1 cm a frame and shaking nothing. The minute's takes and
    their mirrors (the dry runs): slip 0.035 cm a frame, jitter 0.140 cm. UNITS: the paper's, cm a frame - at
    Geno's 60 frames a second, times 60 for the judge's cm/s.
    THE REST BUILT (Nov 30, the next ten's 2 to 4): THE CURVE (`FlowCurve` in the trainer; `FlowReference.curve_minutes`
    30, `curve_seconds` 10): the same eight rollouts - starts and noise drawn once under the rollout seed's successor
    - sampled on the device every half hour of the flow's training and at its end, the first frames of the rollouts'
    room alone (`sampleRollouts` and `drawRolloutNoise` take a prefix), decoded and measured raw into
    `flow_curve.csv`. THE LATENT's FIT (`character_flow.jointGap`, `measureLatentFit`): every take frame's latent
    decoded back on the device, each joint's gap from its frame with the root set at the origin - the mean and the
    worst frame in cm, the annex's G1 - into `latent_fit.csv`, for the trained autoencoder and the PCA alike. THE
    BRANCHES (`character_flow_kit.labelNearestTakes`, `character_flow.countSwitches`): each rollout frame labelled
    with the clip of its nearest take frame in the takes' 32 leading weighted principal axes, a run under half a second
    a flicker, the switches and the clips' shares into `flow_branches.csv`. THE REPORT's FLOWS
    (`RunsReport.writeFlows`): a line a run - latent, fit, updates, loss, slip raw and shown, jitter, switches a
    minute - the takes' own under them, then the curves and the displays. CHECKED: the dry runs' files on lavapipe
    (the curve's point at the phase's end, a fit of 13 cm for a dry run's 16-wide autoencoder after 300 updates, the
    six displays, the branches); the report over the dry runs' folders. LEFT: none of KU5.
KU5b THE DISPLAYS AND THE KEPT ROLLOUTS (B353). BUILT (Nov 30): `lab.FlowRollouts` (`ZFROLL01`: the rollouts, frames
    and width, a frame's seconds, then the decoded normalised poses as f32) written as `flow_rollouts.bin`;
    `writeFlowViews` - six displays measured over every rollout into `flow_display.csv` (raw; smoothed; the
    reference's locks on the bind floor; released at 20 cm; on the takes' floor, `character_flow.plantedToeHeight`
    and `FeetRig.withToeHeight`; both), the branches, the pictures; `geno_trainer --flow-views=<run folder>` writes
    them again from the kept rollouts with no device. CHECKED: on a dry run's folder. FOUND, in the dry run: the
    takes' planted toes' median height 1.18 cm against the bind pose's 2.31 (B352's floor).
KU6 THE LAB's VIEW: each rollout as a picture to open in a browser (`flow_rollout_N.svg`: the root's path from above,
    stick figures along it), its BVH for any viewer, and its clip as geno_lab's reference beside the tracking policy.
    THE PICTURES BUILT (Nov 30): `character_flow.pictureOfMotion` - an SVG a rollout: the title and the clips' legend,
    the root's path from above coloured by clip with a dot a second, the character every 2 s from its side in the
    root's frame, coloured by clip, 15 to a row; written as `flow_rollout_NN.svg`. CHECKED: a dry run's picture
    rendered and looked at. LEFT: the rollout as geno_lab's reference beside the tracking policy.
THE AUDIT's BATCHES, before KU4 (each the reference's, checked on the twin against a host transcription):
KU7 THE SKIP NETWORK ON THE KIT (u3, u4, u6). BUILT (Nov 29, late), `kit_mlp.KitSkipNetwork`: `reserve` (its
    parameters layer after layer - the first's weights and bias, each later's norm gains and biases then weights and
    bias, the output's; a joined region [LN(h) | x] for each layer, its linear outputs, its norm's normalised rows and
    inverse spreads, scratch for the GELU's and the norm's outputs), `forward` (dense, `norm_fwd`, `copyColumns` twice,
    `gelu_fwd`), `backward` (`gelu_bwd`, `dense_bwd_w_tiled` over the joined row, `dense_bwd_x_tiled` over the hidden
    rows of the weights alone, `norm_params_bwd`, `norm_bwd`; the input takes no gradient), `writeInitialParams`
    (PyTorch's U(+-1/sqrt(fan in)) for weights and biases, the norms 1 and 0), `forwardHost` (f64 sums); its layers
    described once (`LinearLayer`: `firstLayer`, `laterLayer`, `outputLayer`) for both passes. Params 2^24 in the
    trainer (u6). CHECKED on the twin: a 5 / 8 x 3 / 4 network read from strided rows - the kit's outputs against the
    host's within 1e-5, every one of its 360 parameters' gradients against central differences of the host's; the
    reference-size flow (16,768,052 parameters) inside the trainer's buffers with eight minute-long rollouts.
KU8 THE AUTOENCODER (u1). BUILT (Nov 30), `character_flow_kit.PoseAutoencoder`: the two MLPs (the kit's ELU layers,
    `KitNetwork.initDense`; the encoder's pass a fit, the decoder's forward and back), PyTorch's initialisation
    (`KitNetwork.writePytorchParams`, `kit_mlp.drawPytorchLinear` shared with the skip network), the batch gathered
    (`gather_rows`, the pairs' first frames then their second), the losses' kernels
    (`autoencoder_reconstruction_gradient`: the weighted L1 of each frame and of the pair's change into the decoder's
    outputs' gradient, times the spreads; `autoencoder_latent_gradient`: |z| and |z1 - z0| ADDED at the latents, where
    the decoder's backward left its own), the loss for the log their shares' sum (`stat_sum`, a new chunked
    statistic), AdamW-AMSGrad over both networks; Holden's bone weights (`character_flow.referenceBoneWeight`,
    `writePoseWeights`: the joints' numbers their bone's weight x 35); `encodeFrames`, `LatentStatistics` (the mean,
    the one scale, Zdist, Zmin, Zmax, the normalised table), `decodeRows` on the device (`column_affine`: z x Zscale +
    Zoffset, the decoder, x Xdist); `decodePoseRollout` (the poses made a motion). Settings in the recipe
    (`FlowReference.autoencoder`), the reference's by default. The two networks share the kit's buffers: every piece
    reserves in a layout it is handed (`KinematicFlow.init` takes one now). CHECKED on the twin: the two loss kernels
    against the reference's four losses on the host - every gradient, the shares' sums the losses, a latent at exactly
    0 taking no slope; the pose weights on Geno's skeleton (the hips 9.48, the joints averaging 0.974, a bone the table
    does not name refused); the walk's autoencoder - its loss from 3.45 to 2.19 in 150 updates, every frame encoded
    within 1e-4 of the host's encoder, the latents' statistics, a flow over them, two rollouts sampled and decoded on
    the device within 1e-4 of the host's decoder, a motion of finite poses; the reference's autoencoder and flow
    together inside the trainer's buffers (600,649 and 15,112,704 parameters). NOT YET: the reconstruction measured on
    the four takes against the annex's G1 (1 cm a joint) - the report's line once a night has trained it.
KU9 THE REFERENCE's FLOW STEP (u2). BUILT (Nov 29, late) in the pose's normalised space - the latent's when KU8
    lands: `flow_reference_rows` (the source spread x N(0, I), the time a row, the path's point, the previous frame
    noised in the spread's units, the target, all under four seeds of the update's) and `flow_reference_gradient` (the
    error spread V - target over the target, the output's gradient 2 spread e / n); `trainStep` around the skip
    network's passes, AdamW-AMSGrad over it; the loss the errors' mean square (`stat_root_mean_square`, squared on
    reading). THE ROLLOUTS ON THE DEVICE (V39): `flow_sample_begin` (z = spread x noise, the condition, t = 0),
    `flow_sample_step` (z += spread V / S, the next time), `flow_sample_end` (the clip into the data's range, the
    frame stored) around the network's forward, a recording a frame. CHECKED on the twin: the two kernels' every number
    against the reference's step computed on the host from the same draws, the still number's noise and gradient
    zero; the walk's flow - its loss from 4.66 a number (1.8 times the spreads' mean square) to 1.59 in 150 updates;
    three rollouts sampled side by side, each of their first frames within 1e-4 of the host's sampler from the same
    noise, every frame inside the data's range, one decoded and read back as a take.
KU10 THE FEET (u5): the reference controller's foot locking and two-bone IK (inertialisation, the lock's distances,
    the pelvis offset, the heel and toe look-ats, the bind pose's heights from Geno's bind pose), applied after the
    smoothing to the motion the tracker gets, the unlocked pose carried on. CHECKED: a toe in contact stays within
    1 cm while it is locked; the IK reaches a reachable heel target; the motion still reads back as a take.
    BUILT (Nov 30), `character_flow`: `FootLocking` (the reference's numbers: lock within 0.2 m, release past 0.01 m,
    blends of 0.2 s, the pelvis 1 cm down, the reach's margin 5 mm), `LegBones`, `FeetRig.ofSkeleton` (the bones by
    the reference's names; the toe's and heel's heights from Geno's bind pose, 2.31 and 8.35 cm), `CubicBlend`,
    `ToeLock` (`advance`, `change`: InertializeCubicUpdate and Transition), `reachHeel` (TwoBoneInverseKinematics with
    its soft reach), `lockFeet`; `character_flow_kit.PoseDisplay` (the smoothing and the rig) in
    `decodePoseRollout`, the locks fresh with each rollout; `RolloutNoise.lock_feet` (on); the trainer's rollouts
    shown so, the measures' raw lines without it (`feet_locked` a column). READ TO THE LETTER, two things the
    reference's code does that its names do not say: (1) its `unlockDistance`, 0.2 m, gates the LOCKING, and a lock
    is RELEASED past 1 cm (Holden's motion matching releases past 0.2 m) - so a lock holds a toe that shakes in place,
    and one that slides is caught up in steps; (2) its toe look-at is none - its target is a numpy view of the toe
    end's own place, raised with it - leaving the toe its end's world rotation, the toe's own on Geno. Both ported as
    they run (B351). CHECKED: the heel reaching a target 6 cm off within 0.1 mm, an unreachable one approached on its
    line at the leg's length within 1 mm; a toe shaking on the floor held at its lock's point, let go when lifted and
    followed exactly once the 0.2 s are over, a slide never left more than 1.5 cm behind, relocked again and again;
    the walk shaken 3 mm a frame - every locked toe within 1 cm of its lock, the pose untouched, the toes' turn kept,
    the slip from 0.60 to 0.42 cm a frame; the walk flow's rollout shown with its feet locked, written as a capture
    and read back as a take; the trainer's dry run. FOUND: this walk's planted toes stand 0.6 to 1.9 cm up where the
    bind pose's floor is 2.3 cm, and the release is measured in three axes, so its locks are often let go - the
    reference's data is these takes, so its controller does the same (B352).
KU11 THE WEIGHTED PCA LATENT (B346; Simon, Nov 30: "Ok for pca 128 as a test"). BUILT (Nov 30):
    `character_flow_kit.AutoencoderKind` (`trained`, the reference's; `weighted_pca`) in `AutoencoderSettings.kind`;
    `PrincipalAxes` - every frame's number less its mean, times the square root of its weight in the autoencoder's
    loss, the weighted covariance over the numbers that move (spread at least `PoseStatistics.stillest_spread`),
    summed in f64, its eigenvectors by zimrnum's cyclic Jacobi (`zn.eigh`), the largest variances first;
    `keptShare`; `writeParams` - the encoder W_ik = sqrt(w_i) a_ki, its bias the mean's projection; the decoder in the
    spreads' units, W'_ki = a_ki / (sqrt(w_i) spread_i), b'_i = mean_i / spread_i, a still number's row zero.
    `PoseAutoencoder` of that kind: one plain layer each way, solved at `upload` (`pca_variance_kept`), refused by
    `trainStep`; every later pass the trained one's. The trainer: no autoencoder trained, the flow given every update
    the rest of the budget holds (`flowUpdatesForBudget`); the console line the axes' share of the weighted variance.
    Run 02's flow (section 7). CHECKED: the walk's ten seconds at full rank - every axis unit and square to every
    other within 1e-9, zero on every still number, the variances falling, the whole variance kept; one axis too many
    refused; 24 axes on the twin - every frame's latents the frames' weighted projections within 1e-3, every frame
    decoded on the device, the frames' mean weighted error the left-out axes' variance within 0.1%; the portable
    trainer's dry runs on lavapipe: the PCA's flow alone (16 axes, 80.1% of the weighted variance, the flow 606
    updates) and run 02 whole (its flow, then SuperTrack's 8 rounds and the judge).

KM ONE STEP BY THE IMPROVED MEAN FLOW (Simon, Dec 5: "Study deeply improved meanflow. Do you think it can be applied
to our problem? If so, include it in our plan"). READ: Geng, Lu, Wu, Shechtman, Kolter and He, "Improved Mean Flows:
On the Challenges of Fastforward Generative Models" (arXiv 2512.02012v2), and its JAX code (`imf.py`,
`models/imfDiT.py`). It is the form B600's "MeanFlow left for later" should take, and it supersedes the original
MeanFlow there.
  WHAT IT IS, IN THE CHUNK FLOW's CONVENTION (s = 0 the noise, s = 1 the data; the path z_s = (1 - s) e + s P, its
  velocity v = P - e, P the projection the flow says, in the spreads' units). A MEAN FLOW learns the average velocity
  of a jump, u(z_s, s, h) = (1 / h) times the integral of v from s to s + h, and a sample is z_{s+h} = z_s + h u: one
  jump from the noise to the data, or a few. Differentiating h u = the integral in s, the landing time s + h held,
  gives the MEANFLOW IDENTITY v(z_s) = u - h u', u' the derivative along the path: the network's Jacobian in z times
  v, plus its partial in s, minus its partial in h - the jump shrinking as its start moves (a check: v(s) = s alone
  gives u = s + h/2, u' = 1/2, and u - h u' = s). The original MeanFlow regressed u onto u's own derived target, the
  path's conditional velocity P - e standing in for v inside the derivative. iMF's TWO FINDINGS, both ours to take:
  (1) the same loss is a loss ON v: V = u_theta(z_s, s, h) - h sg[u_theta'] regressed onto P - e, a target that
  does not depend on the network - and the derivative's tangent must be the network's own v, not P - e:
  v_hat = u_theta(z_s, s, 0), the jump of no length being the flow's velocity (the boundary condition, no new
  parameter). With P - e inside the derivative the Jacobian magnifies the noise's variance; the paper's loss curve
  (its Fig. 3) is flat and noisy that way and falls the other. (2) GUIDANCE IS A CONDITION: the guidance's gain read
  as a column, drawn per row in training, so a guided sample is one pass at any gain chosen after training - the best
  gain falls as a model strengthens (its Fig. 4), so it cannot be fixed beforehand.
  THE EVIDENCE (ImageNet 256, one evaluation a sample, its FID): the objective alone, no new parameter, 32.69 to
  29.42 unguided and 6.17 to 5.97 guided on MF-B/2 (2.99 against 3.43 on XL); the guidance and its interval as
  columns, 5.68 to 4.57; the whole recipe 1.72 at one pass, 1.54 at two - the shortcut models' 10.60 and the original
  MeanFlow's 3.43 on the same table. Transformers there; the objective's ablation is the part that carries to an MLP.
  WHY IT FITS OURS: the chunk flow samples four Euler steps of a ten-layer network of 1,024 (`euler_steps` 4), two
  passes a step when its goal is asked for harder (`goal_guidance` above 1); the live get-ups sample it for every
  candidate (B527, B601, B630). One pass a chunk, guided or not, is four to eight times fewer passes; the training
  costs, by estimate, about one and a half times flow matching's (the jump rows' boundary pass and tangent pass, half
  the batch; the guided rows' two boundary passes more). And a
  one-pass generator is a plain function of its noise (B600's last line).
  WHERE IT MAY NOT PAY: our flows are conditional and narrow - a previous frame given, the chunk follows nearly
  determined - and where the paths are nearly straight, one Euler step of plain flow matching already lands near the
  mean. MeanFlow's gain is in the curved, many-moded parts: the rise's many ways up, the goal dropped. The measures
  decide (KM4); the shortcut stays until they do, and goes if iMF's one pass beats it - replaced, not kept.
  NOT TAKEN: the in-context condition tokens (a transformer's; an MLP's input row already holds every condition);
  conditioning on h alone (an image's noise level shows in its pixels' statistics; a chunk of a few hundred numbers
  beside its previous frame hides it - keep s); the auxiliary v-head (a second set of last layers, better in the
  paper with guidance, worse without: later, if the boundary's v proves the bottleneck).
  KM1 THE TANGENT PASS (zimrnum): the forward-mode derivative of a network along an input tangent, reading the primal
      pass's saved pre-activations and layer-norm statistics - the derivative is held as data (stopped), so no second
      order backward ever runs. A skip network's layer, [LN(h) | input] W then GELU, gives its tangent as
      [LN's tangent | the input's tangent] W, no bias, times GELU' of the pre-activation; LN's tangent row-wise,
      gamma (h_dot - mean(h_dot) - y mean(y h_dot)) / sigma. Kernels: the forward's product with no bias, `gelu_tangent`,
      `layer_norm_tangent`; for a plain network (`KitNetwork`: ELU, tanh) the activations' tangents. The input's
      tangent is the caller's: the path's point scaled (`flowPathScale`, c(s) = (s^2 + (1 - s)^2)^-1/2, its tangent
      c'(s) z + c(s) v_hat with c' = (1 - 2s) c^3), the time column 1, the jump's column -1, every condition 0.
      CHECKED against central differences in f64 on the CPU, then the twin against the CPU.
  KM2 THE OBJECTIVE in the chunk flow's trainer (`KinematicFlowSettings.mean_flow`): each row's start and landing
      drawn as the code draws them (both from logit-normal(-0.4, 1), the earlier one the start; half the batch a jump
      of no length - flow matching, its tangent unneeded); the jump's length h in the column the shortcut's step uses;
      the boundary pass (h = 0, no gradient) on the jump rows; the primal pass; the tangent pass; V; the loss per row
      L over sg(L + 0.01) (the paper's adaptive weight, p = 1); the delta term (`flow_chunk_delta_gradient`) on V's
      error frame to frame, as on the velocity's now; the backward through u alone. A sample takes one jump (s 0 to 1)
      or two (0 to 1/2 to 1); the projection and the clip as now. The shortcut's levels and its averaged network are
      not needed: a mean flow needs no target network.
  KM3 THE GOAL's GUIDANCE AS A COLUMN: the gain w read as 1 - 1/w (the code's form), drawn per row from p(w) ~ w^-beta
      on [1, 8] (beta 1 or 2); a guided row's target (P - e) + (1 - 1/w)(v_goal - v_free), the two the network's
      boundary velocities with the goal and with it dropped (two passes, no gradient) - its fixed point the guided
      field w v_goal + (1 - w) v_free, the field `flow_goal_guidance` makes now from two passes a step. The goal's drop
      (`goal_drop_share`) keeps training the free field. A sample at any gain: one pass. Later, the guidance's interval
      (its start and end as two more columns).
  KM4 THE MEASURES, a night's pair at equal device time when Simon asks for one: the four-step flow (the reference),
      the shortcut at one step, iMF at one jump and at two - the live probe's lines, G2's artefacts and G3, the rises
      by origin - and in training, the jump rows' loss apart from the flow-matching rows' (the paper's Fig. 3 read on
      ours: falling, its spread narrowing).
  KM5 BEYOND THE CHUNK FLOW, once KM4 reads well: THE STUDENT (Track S) at one pass - S1's rows and labels under the
      same objective, the network a game runs (B651); THE CORRECTING FLOW (FlowDPG): its targets, the flow's own
      action moved along the world model's gradient, regressed by iMF, so the drifting noise drives the action in one
      pass and every gradient through the generator is exact; FPO's likelihood stand-in stays the flow-matching loss,
      read on the jumps of no length.

## 9. Track H - the hand-off: PRMF's second phase

H1 A ROLLOUT AS A CLIP (the annex's T1). A scripted rollout -> BVH -> `copyClip` -> the audit; geno_lab plays it
   beside the physical Geno. G6: the first evidence that what the flow generates can be tracked at all.
   THE AUDIT BUILT (Nov 30), on the flow phase's own rollouts rather than a scripted one: every rollout copied onto
   Geno is audited as the minute's clips and their mirror images are (`dance.auditClip`: the inverse kinematics'
   fit, the joints' ranges, sign flips, the worst jump), and its feet measured by the judge's rule on the reference
   state a fleet would place (`addClipFeet`: a foot under 1.2 cm counted down, its speed across the floor) - a line a
   clip and a rollout in `flow_clips.csv`, the rollouts' and the clips' sums in the report. The dry run's untrained
   flow: the fit 1.00 cm against the clips' 0.58, the feet 180 cm/s against 11.5. LEFT: geno_lab playing a rollout
   beside the physical Geno.

H2 THE FLOW IN THE TRACKER's SPACE (B298; PRMF's generator proper; open: Q2).
   Every take copied onto the ragdoll offline, as the tracking set was (`copyClip`, the 5 Hz filter, the audit), and
   the same engine (KA) trained on that database. WHY HERE AND NOT ON GENO: (1) a simulated pose is already a pose
   of this space - the body on the floor encodes as the flow's previous latent with no inverse retargeting (the
   annex's T5); (2) the flow's output is the simulator's reference rows, with no retargeting on the device (T4);
   (3) joint targets and PD commands share a space - PRMF's "action = reference + offset", and S1's command.
   CHECK: G1 to G3 again in this space; H1's audit on its rollouts.

H3 THE TRACKER ON GENERATED REFERENCES (PRMF's step 1; the annex's T2 to T4).
   First baked: rollouts as clips in the tracking set. Then live: for a share of the worlds (a quarter) a flow a
   world writes the reference rows the clock would - the slow-average flow, ten Euler steps - commanded by a drawn
   trajectory query. The four clips' worlds keep the scoreboard's tracking.
   CHECK: tracking error on generated references within 1.5 times the clips'; falls a minute.

H4 THE KINEMATIC WAYS (G2; the annex's T5). A return's candidates take their ways from the flow instead of the
   menu: the previous latent is the character's own pose, encoded; the query points home - the path to home's root
   at 0.1, 0.3 and 0.5 s (B301) - for a body on its feet; no query for one on the floor (the uncontrolled flow holds
   the takes' get-ups); the candidate's noise drives the flow. W4 as it is: lived, scored toward home, the best
   followed. S3 as it is: the student taught each noise's way.
   CHECK (L5): the fallen probe from lying frames of other takes (B278), which no clip of the tracking set covers.

H5 THE FLOW LEARNS THE CHOSEN (B297). Half the kinematic flow's batch the references the physics chose, each with
   its noise; half the mocap (PRMF's anchor). The generator moves toward ways that were lived, with no model in
   between: PRMF's rectification, by selection. L4's loop, closed on the generator. Taught paired, it is a physics
   reflow (B596); graded within each group instead of kept or dropped, B603.

H6 FLOWDPG, GATED (PRMF's step 2; the annex's T6). PRMF's recipe as written: the tracker warmed up first; flow times
   0.5 to 0.95; the one-step clean sample; the target moved along the normalised gradient of the tracker's return
   through the world model, the step divided by one plus the uncertainty; the mocap's loss as the anchor; a tenth of
   the tracker's rate. THE GATE's form is decided here, with numbers in hand (Q6): PRMF's ensemble of five; or one
   model and a head that predicts its own error; either fitted to what the candidates' worlds measured (B296).
   CHECK: H3's tracking error on the rectified flow's references against the unrectified, same queries.

H7 THE NAVIGATOR (PRMF's step 3 and its deployed form; GOAL II). The student's condition becomes proprioception and
   the trajectory query - no reference. Taught as S3 teaches, from H3's and H4's worlds: (proprioception, query,
   noise) -> the tracker's command. Two Euler steps; the noise drifting. PRMF's ablations, a run each: the open-loop
   flow with a frozen tracker; the noise zeroed; unpaired at 1, 2 and 10 steps; the student begun from the copy
   against from scratch; fresh noise against drifting. Its benchmarks: navigation (g); a push with two recoveries
   (h: the share of each, the jerk); transitions the data lacks; the time a decision (i). Its command is S1's - PD
   targets and stiffnesses through the action filter; its planner J4's. Chunks (B224) an A/B, through the filter.

AS THE NEXT FIFTY ORDERS IT (Nov 30; V42 to V44; section 11's last part):
  * H2 IS THE RAGDOLL's OWN SKELETON AS THE FLOW's SECOND LAYOUT (KA), AND IT COMES WITH THE 39 TAKES (K2): each take
    prepared, copied onto the ragdoll as the tracking clips were, the flow trained on that database. A rollout is
    then a clip with no retargeting, a body on the floor is a pose the flow reads, and the flow knows get-ups the
    minute does not hold (turns 17, 20, 21; N10).
  * H3 AND H4 COME THROUGH SLOTS, THE HOST IN THE LOOP (V42; B371). Frames of the clip tables are kept for generated
    motion and written by the host - a slot is a clip to the clock, the cut, the bins and the judge. Three steps of
    one mechanism: BAKED (the sixth night's rollouts; the week's flow's rollouts in the ways' menu, turn 16);
    REFRESHED (B342: a generated clip retired once its records have aged out, and replaced, turn 22); LIVE (a way
    made from a returning body's own pose at its replan - sixteen noises sampled on the device a second ahead, their
    frames written into slots, W4 as it is, turn 26). A record that outlives its slot is kept from the policy's
    rollouts by the slot's generation; it still teaches the world model, the student and the jump, which read no
    reference from it. The flow's frame resident in the simulator (B343) is a speed lever for later.
  * H5 IS A REFIT BETWEEN NIGHTS: a merged run writes the ways the physics kept, each with its noise; the flow's
    next training takes them as half its batch, paired, the mocap the other half (turn 32). The same examples
    straighten the frame toward two Euler steps (K14's lever).
  * H7 STANDS ON THE MOVING HOME (V44; B377): home a root path that a command moves; the gap at three horizons the
    query; the potential, the planners, the jump and the student's condition those of the return (turns 38 to 40).
  * H6 LAST, AND FIRST TO BE CUT (turns 44, 45): inside the tracker's run in small batches, its gradient's path and
    its gate decided by J3 and B296 at turn 41.

## 10. Track J - the skip model: a jump is a way's outcome

Simon, Nov 24: "i feel like the skip model quality is the key"; Nov 29 (Q4): a track of v6 now, its first
measurement riding along in the sixth run.

WHAT EXISTS, neither run in a night: `kit.SkipModel` - a head that predicts the change over a span of decisions from
the start's encoding and the span's references and actions, its gradient stopped at the trunk, logging its jump's
error beside the one-step model's rolled over the same span - and `kit.WorldHeads`. The SkipModel reads the tanh
form's second layer; V9's world model is the normed form, so it has never ridden along.

ITS PLACE IN v6. Sixteen candidates LIVE a way for a second to learn where it leads; a jump says it in one
evaluation. Four uses, each where the plan needs it:
  * THE PLANNER AT RUNTIME (J4): where no world can be copied, the jump is the planner's simulator - a handful of
    the student's noises scored in one batch, the best followed.
  * THE SCREEN (H4): thousands of the flow's ways ranked, the best sixteen lived. A way's clock says where its
    reference goes (B305); the jump says whether the body follows.
  * THE GRADIENT (H6): FlowDPG needs the return's slope with respect to a reference a second long - through thirty
    chained steps of the one-step model, or through one jump.
  * THE GATE (H6): the jump's error against what the candidates lived is the uncertainty, measured (B296).
AND THE PLANS ARE ITS DATA (B308): every candidate is a labelled jump from the true physics - a state, a way, the
state a second later - sixteen a replan, on the floor and in falls, the ways that failed beside those that came
back. No ring of ordinary tracking holds that.

J0 THE JUMP AGAINST THE CHAIN (v5's J0). CLAIM: over 8 decisions one jump lands nearer the recorded state than the
   one-step model rolled 8 times. BUILD: the SkipModel read from the normed form's last hidden layer, inert. RUN:
   riding along in the sixth run's 01. PASS: the jump's error under the chain's from iteration 300, on windows while
   tracking and on windows into falls.
J1 THE JUMP OVER A WAY (new; v5's J5 and J2 joined - the jump in the way's terms, under the policy). A head from
   the start's encoding (the state and home's goal), the way's NOISE, and where the way's reference will stand at
   the lookahead's end (its clock's promise; nothing for a way with no reference) to the change of state over the
   lookahead - the commands implied, not given. One noise one way makes the noise enough to name the way, whoever
   lives it: the tracker on the way's reference, or the student alone. Taught on the candidate ring and on the
   ring's returns; inert. RUN: riding along in 02 and 03. READ each round: its ranking of a replan's sixteen
   candidates, by the potential at its predicted end, against the ranking they lived (Spearman's rho), beside the
   one-step model's ranking rolled over the same second - v5's P1, in a jump. PASS: rho 0.7 or more (v5's J9's
   bar).
J2 THE SCREEN (v5's J9; at H4). Many ways ranked by J1, the best sixteen lived. PASS: L1's number held with fewer
   lived candidates, or raised with the same sixteen.
J3 THE GRADIENT AGAINST THE PHYSICS (v5's J7; before H6). The slope of the potential at a way's end with respect to
   the way's noise - through the jump, through the chain - against the physics' own, from candidates drawn in pairs
   (noise plus and minus a small step along a direction). It decides what H6 differentiates.
J4 THE PLANNER AT RUNTIME (L6; B309; v5's P2, through jumps and over ways). No copy of the world: at a return's
   start, and every half second after, N noises are scored through J1 in one batch - the potential at each
   predicted end - and the best is handed to the student, which holds it (B300), the way under way kept unless
   another beats it by a margin (B303). The plans on the physics stay the teachers; this planner is what remains of
   them where there is no simulator to copy. BUILD: the jump head in the judge's copy; the choice as a kernel.
   CHECK (L6): the judged student on the fallen and drifted probes, its noise chosen through jumps against its
   noise drawn - the same starts, McNemar's.
v5's other uses (the fall forecast, the inverse jump, the critic's targets, the plan's tail) stay in its archive.

AS THE NEXT FIFTY ORDERS IT (Nov 30; section 11's last part): the jump is never a night's main question before the
ninth, and never absent from one.
  * J0 AND J1 RIDE FROM THE SEVENTH NIGHT (turn 5), inert, taught on W4's way records (B361). J1's head gives TWO
    READINGS (B366): the change of state, and beside it what a planner reads - the gap from home at the lookahead's
    end and whether the body is lost by then. Its input carries WHO ACTS (B383): the tracker on the way, or a student
    alone - whose own lane gives its jumps with no planner.
  * J4 AT THE NINTH (turn 14), with THE JUDGE ALONE (B375): the eighth night's students are judged again with their
    noise chosen through jumps before the ninth trains anything. The choice is the planners' own kernel (B369), its
    margin the jump's measured error (B370).
  * J2 AT THE ELEVENTH (turn 26), where the menu is a flow's and the candidates are many: the promise first (B305),
    then the jump, sixteen lived.
  * J3 AT TURN 41, with B296: what H6 differentiates, and what gates it.

## 11. The order of the work

THE ORDER PROPOSED (Dec 3, 15:39; Simon: "We still have maybe 20 turns before we get night run results and can
launch more tests. Review recent code and make it more understandable. Look at the tutorials, make them better, with
more diagrams"): THE TWENTY TURNS OF READING. Each turn takes one part of the recent code and one part of the
tutorials: the code read for what a newcomer trips on (a step done three ways, a long function, a stale comment, a
piece with no map), the tutorial given figures where its sketches carry the most.
  R1  THE LIVE GET-UPS (this turn): the three callers of the maker made one shape (`readStartIntoRows`,
      `makeCandidates`, `freeCandidates`); the round's giving split (`beginInFreeSlot`); the pieces' map at the loop;
      §16.10's figures - the round, a slot's life, the two clocks, the best of four, the runs around the chosen, the
      probe's desk. DONE (Dec 3, 16:10).
  R2  THE WAYS: `robot_track`'s menu, rule and rises, `robotgpu_host.PlannerWays`; figures of the rule's choices (down,
      far, near) and a fallen start's way home seen from above. DONE (Dec 3, 19:50): the rule's table made one
      function both rules read (`RuleVerdict`, `ruleVerdictOf`), its rise and its travel two more (`ruledRise`,
      `ruledTravel`), the fleet's carrying on a fourth (`carriedOnWay`) - `ruledWay` and `ruledWayFor` now a switch
      each, their one difference in plain sight; stale docs given the kept rises. Figures: the walk placed toward home
      from above, the rule as a map with a fallen start's path through it, a normal read as a share, a planner's
      block of candidates at its first choice and once committed.
  R3  THE RETURNS' PROBE AND THE JUDGE: the kinds of start, the snapshot, the probe's books; a figure of the four
      kinds of start against home. DONE (Dec 3, 20:45): `probeReturns`, 245 lines, made a page of named steps - the
      starts kept (`standingReturnStarts`), every character begun (`beginReturnStarts`), the ways at a choice
      (`chooseProbeWays`), the blends (`startProbeBlends`), every character read against home (`ReturnReader`); the
      judge's four returns' probes of a clip, sixteen arguments each, one line each through what they share
      (`ClipReturnsProbes.record`). Figures: the four kinds of start (the twin, fallen root over root, drifted from
      above, blended along time) and one start's measures on a timeline - each counted at its first held half second,
      back needing the three at the same decisions.
  R4  THE KINEMATIC FLOW (§13.11): its training, its rollouts and the rise goal; figures of a pose's path from noise,
      a rollout window by window, the rise goal's countdown. DONE (Dec 3, 22:35): `runFlowPhase`, 371 lines, cut at
      its three tails - the rollouts sampled (`sampleFlowRollouts`), made clips on Geno and measured beside the takes
      (`writeRolloutClips`), the get-ups probed and baked (`probeAndBakeFlowGetUps`) - its body now the phase's
      outline; a get-up's judgement against its bar, three booleans with one of them computed twice, made one verdict
      of five in `character_flow` (`GetUpVerdict`, `GetUpReading.verdictAgainst`), tested on the worked example.
      Figures: flow matching on straight paths (a training pair, four Euler steps), the projection on one number with
      an error fading, a rollout chunk by chunk with its goals, the rise goal of a take's frames, the five verdicts on
      one time line.
  R5  THE CHUNK CODE (§13.12): figures of a chunk made a code and the codes sampled one after another. DONE (Dec 3,
      23:15): how many chunks a rollout takes and how many frames its room holds, counted four times in two flows,
      now two functions (`rolloutChunks`, `rolloutRoomFrames`) with a test; the host's path scale, two copies, one
      (`pathScaleHost`); each flow's rollout loop a loop over chunks, its chunk named (`recordChunk`, the device's
      twin of the host's `sampleHost` and `sampleChunkHost`). Figures: one lying start in the two spaces, the chunk
      autoencoder with the frame before going around the code, the chunk's worked example as a plot, a rollout's
      chunks one after another (in place of the sketch).
  R6  THE KEPT FLOW AND THE LAB (P7): `lab.KeptFlow`, `LabGetUps`; a figure of the lab's phases. DONE (Dec 3,
      23:55): the lab's run files read through one function (`readRunFile`: the parameters, the policy, the log, the
      judgements, the status, the kept flow's two files and the networks - eight readers, each a path, a read and its
      own refusal before); its get-ups' slot begun as his way in one place (`beginSlotWay`, for his lie and for a
      get-up), `update`'s off-the-slot check said once for every phase; the trainer's trial lies a function of their
      own (`writeTrialLies`). Figures: the lab's four phases as a state machine, the kept flow's three files - who
      writes and who reads them - and the kept flow laid after the learner's buffers, each in place of an ASCII
      sketch.
  R7  THE TRAINER's LONG FUNCTIONS: `runSuperTrack`, `main`'s setup - read for what can be named as a step. DONE
      (Dec 4, 02:55): `runSuperTrack` names three of its steps - the servo's seconds to a fall
      (`servoSecondsToFailure`), the characters put on the device with their ways (`putCharactersOnDevice`), the
      run's first lines (`sayRunAtStart`); `main`'s setup two - the recipe's files and folders settled from the run's
      folder (`settleRunFiles`), the dry run's folder made (`makeDryRunFolder`); the round loop (`trainSuperTrack`,
      375 lines) is now its outline, each step after the training a function (`superTrackRoundLine`,
      `keepRoundTimes`, `addRecentRounds`, `advanceSuperTrackJudgements`, `sayPlannersSinceLine`, `sayPlannerWays`).
      Three docs that had lost their functions to one inserted between them put back (`syncMirror`,
      `waitForReadback`, `runSuperTrack`). B572 built: each judgement says its policy's fingerprint, by part (the
      weights, the normaliser, the flow). Figure: a round, step by step - the function of each step, the files they
      write, the judgement's thread beside them.
  R8  THE ZIMRNUM TUTORIAL: no figure yet - a tensor's layout, the tape, a kernel's tiles. DONE (Dec 4, 12:20): the
      page's first four figures - a tensor's layout (one store, four views), the product's two loop orders, a
      kernel's tiles (a new section, the tiled product's workgroup, steps, barriers and edge), the tape (the XOR
      network's twelve values, forward and backward); the page's numbers and contents kept by doc_folds (46 links
      one chapter off, the contents out of order); four docs without their stories (`Tensor.base`,
      `isContiguous`, `Graph.scratch`, zn_matmul.zig's).
  R9  THE GPU-COMPUTE TUTORIAL: no figure yet - buffers, dispatches, a pipeline's life. DONE (Dec 4, 12:35): three
      figures - a dispatch (§1.1, in place of the text sketch: three workgroups of 64 for 150 invocations, their
      subgroups and memory, the guard's 42), the four kinds of memory (§1.2, who sees which, with the fluid's
      buffers), and a GPU pipe's life (§7.4: made once - the build, then initGpu's buffers, bind groups and
      pipelines - then every frame one batch recorded and submitted, and a readLatest that asks in frame 1 and
      reads in frame 3).
  R10 THE REPORT (`RunsReport`): its sections' code and what the reader sees, a figure of a report's tables. DONE
      (Dec 4, 12:55): `write`'s doc lists the sixteen sections in the reader's order, each with the files it reads
      and what it answers; every section's doc opens with the title the reader sees; the kernels' doc, which headed
      `writeFlows`, is back on `writeKernels`; the report's own doc names every section kind. Figure: report.txt top
      to bottom (the tutorial's "The report"), with `write`'s fold.
  THE TWENTY TURNS OF READING ARE DONE (R1 to R10).

THE ORDER PROPOSED (Dec 2, 18:20; Simon: "Ok for the next 20 turns, while we wait, what should be the
priorities?"): THE TWENTY TURNS WHILE N8 RUNS. N8 asks two questions and its logs say why either answer came; these
turns make its reading fast, build what N9 needs in either case, and keep one lever for after its numbers.
  P1  N8's READER (a turn): the report reading the flows alone (01 against 04: the start gap, the get-ups from falls
      free and asked, the audit's verdicts, slip, jitter, the curve) and the live counts (given, not risen,
      refused, waited, slots free; the returns by the rise's source, 02 against 03 at the same iterations); B512's
      repeats' gap from N7's pair; B507, the branches by take. A peek the morning after: pack_results.bat run while
      the queue goes on copies 01's files whole and 02's first hours.
      BUILT (Dec 2, 19:45): three sections - THE FLOWS' GET-UPS (every probe file's `all` line), THE RISES IN TRAINING
      (by bin: the fallen, each origin's rises and the share back, the live endings, sampled, refused, waited, slots
      free), THE RETURNS' PROBE (`returns.csv`, new to the report: by kind, the standing reference apart from the
      get-up's own lie, with no way and the rule's). Read on N7's results: its falls' gap 67 cm and snap 151 m/s; its
      fallen probe 0 of 9 under standing references at every judgement. Not built: B507 (the branch graph's clips are
      four by construction - a turn of its own); B512 (N8 has no repeat pair: N7's 01-03 gap read by hand).
      NOT MEASURED BY N8, FOUND READING IT: the judge never gives a live get-up - its fallen starts lie under a
      standing reference or are shown the rule's mocap rise - so 02 against 03 on fixed starts reads a transfer,
      and the live get-ups' own effect is the training's rises by origin (B526).
  P2  H5 ON THE LIVE GET-UPS (three or four turns; B297 brought forward, B525): each live get-up's outcome kept with
      the body's own motion while it played it, read into the flow's space (`geno.flowPoseOfRagdoll`) - the ones
      that came back written as takes, a file a run; the flow refit on the database and those takes, half and half,
      from the night's file; a queue of segments alternating the tracker and the refit - PRMF's co-adaptation, the
      physics choosing instead of a gradient. Built and dry-run here; N9's centre if N8's 02 brings bodies back.
      ITS FIRST BLOCK BUILT (Dec 2, 20:15): how each live get-up ends - RISEN (its character off the slot in the same
      episode: the rule leaves a rise only once the head is up) or LOST (the episode ended on it), from the slots'
      books (`LiveSlots.noteStands`), each round's counts in the log (`live_risen`, `live_lost`); the first
      `most_chosen` risen (2,000) kept as THE CHOSEN - each one's capture as the tracker was given it, a BVH in the
      run's `chosen_getups/`, numbered on across a run's starts. The references the physics chose, first (B297); the
      body's own motion next (B525: the per-decision record of a live character's coordinates), then the refit.
      ITS SECOND BLOCK BUILT (Dec 2, 21:40): THE BODY's OWN RISE (B525). The device's acting records the poses of
      the worlds a `robotgpu_host.PoseRecording` names - every live slot's character, named after each serving - at
      every decision, beside the counters and at the same wait; the loop appends them to the slot's rise from the
      get-up's first decision; a risen one's poses become a take as a lying body's pose is read
      (`geno.takeOfRagdollPoses`) and a BVH (`character_flow.captureOfTake`, new): `chosen_rise_N.bvh` beside
      `chosen_getup_N.bvh`, the pair what the flow proposed and what the body did. Next: the refit (its third block).
      ITS THIRD BLOCK BUILT (Dec 2, 22:30): THE REFIT. `lab.ChosenTakes` (`FlowReference.chosen_takes`): other runs'
      folders of chosen get-ups, the kind learned (rises by default, get-ups, both), the share of every batch (a half),
      the most frames (120,000 with the mirror images), the audit's fastest joint (15 m/s). The trainer's `ChosenSet`
      reads them in the order they were kept, refuses the unreadable, the unlike and the too fast, reads a rise at the
      takes' frame time (`character_flow.resampleTake`: a decision is 1/30 s, the takes 1/60), prepares each with its
      mirror image; they join the training's table alone, after every other row - the poses' and the space's
      statistics, the probes, the lies and the starts stay the actors' and the falls' (`FlowExamples.leading`), so the
      flow kept beside a later tracker measures the same space without them. The batches draw them as a pool at its
      share (`ExampleWindows.poolLastRows`). With `start_from` the run's first flow, a refit; a queue of run folders
      alternates tracker and refit (the tracker's own `start_from`, its live flow the refit's file). The chunk code
      alone: the frame latent measures its space over every frame it learns. Dry-run here on stand-in takes.
  P3  B523, THE SLOTS' THROUGHPUT (two turns): a slot of two banks, so it frees as its character leaves it - about
      three times the live get-ups at the same tables; behind a recipe's switch, read against N8's "waited".
      SETTLED BY MEASUREMENT (Dec 2, 22:40), NOTHING BUILT: banks serve no more than slots at the same tables, and the
      tables are 91-94% full at N8's sizes; the levers are N9's recipe - slot length and count, the database tracked
      or not (B523's note, B535) - read against N8's "waited".
  P4  THE SANDBOX's DRY RUNS WHOLE, AND A TEST PASS (a turn): B524 (glibc's arenas first: MALLOC_ARENA_MAX), so a
      live recipe dry-runs here without a cap; every suite; the tutorial.
  THEN, WITH N8's NUMBERS (01's in the morning, the rest at its end) - the plan re-made:
  P5  WHAT N8's BOTTLENECK SAYS: refused by the audit - the display's numbers or the slack; not risen - the flow
      (B520, B521, its hours, the code's width); waited - P3 on; given and lost - the tracker's side (B510's labels,
      the aftermath, the share served).
  P6  B340's bf16 HALF (two or three turns), if N8's flow update still reads 30 ms or more: the dense products on
      the 5070's cooperative matrices, each kernel checked against its f32 twin at the run's start and the f32 kept
      where they differ (`checkKernelsAtStart`) - safe to ship though lavapipe cannot run it.
      STARTED AHEAD OF N8 at Simon's "C" (Dec 3, 06:44). ITS FIRST BLOCK BUILT (Dec 3, 08:30): THE KERNELS AND THE
      BRIDGE. `zm.floatToBfloat16` (round to nearest, ties to even, integers alone), `roundToBfloat16`. kompute's
      cooperative matrices: placeholder types (f32 arrays whose length encodes use, rows, columns), `matrixZero`,
      `matrixLoad`, `matrixMultiplyAdd`, `matrixStore` as inline SPIR-V through function variables (Zig passes no
      array to asm as a value), `subgroupId` (Zig maps the name to the built-in), and a CPU emulation of each.
      zn_mlp's `dense_fwd_tensor`, `dense_bwd_x_tensor`, `dense_bwd_w_tensor`: the blocked products' blocks, steps and
      copies (`readLeftCopies`/`readRightCopies` now take a placement: `pairSlabPlace`), bf16 pairs in slabs of
      12-word sides, two subgroups of 32 each 2 x 4 tiles, the sums back through workgroup memory half by half (8.7
      KB), the f32 product's finish (`finishTensorSums`); their twin sums the bf16 operands' exact products in the
      inner order; `emulateTensorWorkgroup` runs the device path's own functions a workgroup at a time. A native
      module: `zn_mlp_kernels.zig`'s `native_kernels` and `exported`, build.zig's `addKitNativeKernels` (a generated
      lists file; native only - no WGSL, no optimizer); compute_host runs native kernels by name (`kernelIndex`,
      `komputeTable`); the trainer's table holds them, made at first dispatch. `spv_vulkan.legalize` takes options:
      its sixth adjustment rewrites placeholders (only in a module with cooperative-matrix instructions) into
      `OpTypeCooperativeMatrixKHR` with bf16 or f16 factors, the capabilities and extensions; subgroup built-ins
      declare `GroupNonUniform`. The host records f16 and bf16 shapes, decides `tensor_products` (cooperative matrices,
      bf16 type and matrices, a bf16 16 x 16 x 16 into f32, subgroups of 32), enables both extensions and features,
      says it at bring-up. vk_shader_probe: `--matrix-halves=`, the native module validated in its f16 form.
      Next, its SECOND BLOCK: the kit's switch (`dense_*_tiled` or `_tensor` by the device and the recipe), the start
      check's tensor sequence and its bar, f32 kept where it fails, the recipe's field and its default (Simon's
      call), the log line, a dry run.
      STOPPED at Simon's word (Dec 3, 07:51: "we can stop working on that topic since i dont really plan on training
      elsewhere than on my normal consumer gpu"): the first block parked as built - nothing dispatches the kernels.
      RESUMED at Simon's word (Dec 3, 08:39: "If tensor cores work have real chance of helping lets proceed") - the
      5070 is the consumer GPU they are for. ITS SECOND BLOCK BUILT (Dec 3, 14:30): THE SWITCH. A pipe's STAND-INS
      (`Compute.standIn`): a native kernel run wherever one of the module's own is, the same uniform and invocations -
      on the GPU by its pipeline, on the CPU twin by its function, counted as itself (`dispatchesOf`); none on a
      worker. The start check's tensor sequence (`BlockedProductCheck.tensor_steps`, `checkTensorProducts`): the
      blocked check's layer through the three tensor kernels on the device and the twin, a relative 1e-4 bar
      (`tensor_gap_limit`: the same bf16 operands both sides, only the f32 additions' order differs). The recipe's
      field `controls.dense_products` (`lab.DenseProducts`: `.tensor_cores` by default, `.f32_blocks`), PPO's runs
      too. The trainer's `chooseDenseProducts` after the kit's check in all three runs: the recipe's choice, the
      device's offer, `--skip-kernel-check` (never unchecked), the check - three stand-ins, or the register blocks with
      the reason in the run's first lines. The trainer cannot start on lavapipe at its own sizes (a 1.8 GB binding),
      so its first run anywhere is the 5070's: that run's first lines are block 2's hardware check.
  P7  THE GET-UP AT RUNTIME (three turns): geno_lab plays a fall, the chunk code samples a get-up from the body's own
      pose, the tracker follows it - N8's files, in the page; the first sight of the goal whole (H1's "left").
      ITS FIRST BLOCK BUILT (Dec 3, 11:00): WHAT THE LAB NEEDS, SHARED AND WRITTEN. The page has no run folders, so
      the get-up is the native lab's. A flow is 33 M weights, past the pages' kit buffers, and keeping it needs the
      takes, the falls made again and a pass of the autoencoder over every window - minutes on a CPU. So the trainer
      keeps it once and writes what it kept: `lab.KeptFlow` (the trainer's FlowKept, moved, with the audit's bars)
      written beside flow.znet as flow_kept.zon (`KeptFlowFile`: skeletons, statistics, trial lies, the risen lies'
      points and readings, the bars) and flow_bind.bvh, wherever a run keeps its flow beside its tracker, and by
      `geno_trainer --keep-flow <folder>` for a run made before (N8's). Moved from the trainer into robot_lab, one
      definition for both: `ClipAuditSums`, `addClipFeet`, `GetUpAudit` (bars from any clips, `ofClips`),
      `GetUpBaking` (Geno's import, the bars given), `getUpClipOfMotion`, `KeptNetworks`, `liveGetUpFrames`,
      `LiveFlow(M)` (its `Layout`, laid from any layout). ITS SECOND BLOCK BUILT (Dec 3, 12:30): THE LAB GIVES GENO
      HIS GET-UPS. The kit at the lab's sizes (`zn_mlp_sizes_lab.zig`: params 2^25, acts 2^24, dacts 2^21, no CPU
      twin, every buffer within 128 MB - the frame latent's sampler lays 32.7 M weights, the chunk code's 19.4 M, a
      test guards it), native only from `configureGenoLab` (`zn_mlp_lab`, `zn_mlp_lab_spv`). Shared from the trainer:
      `FlowBlockNames`, `LiveGetUps.isStill`, `slotClipOf`/`writeSlotClip` (the trainer's slots on them). New in
      robot_lab: `LiveFlow.readNetworks` (flow.znet by the sampler's shapes), `BodyGetUps(M)` (one body: window held,
      start read, rise asked, one sampled, decoded, read, baked; the outcome given, not risen or refused with its
      measure - `GetUpBaking.last_refusal`), `PolicyShowSettings.trained_clip_end`. The lab (`LabGetUps`): opened with
      a run that keeps its flow and kept across its policies; a slot past the dance in every show of it; watching -
      home, down (the rule's half of home's head), still (the recipe's bars) - one get-up sampled and begun as his way
      on his own trajectory frame; rising until it has played (a show that restarts nothing holds a clip a frame short
      of its end), then home; a second's rest after one not given; no episode restarts at a fall while the switch is
      on; the ghost now the fleet's placed reference, a way's too. Checked: the native and web labs build, the lab's
      kit test, the kept round trip, the trainer. NOT CHECKED: any of it on a device - Simon's 5070, after
      `--keep-flow` on an N8 folder. Next (P7's third block): what Simon sees there.
  P8  N9's PACKAGE, at Simon's word.
  PARKED until a tracker rises: Track S (the student), H2, Track J, B511.

THE ORDER IN FORCE (Dec 2, 09:56): THE TURNS TO THE EIGHTH NIGHT, AND ITS 35 HOURS. What stands after it - the next
fifty's order (Nov 30) and how the work reached the sixth night - is kept for its items, not its sequence.

THE CHUNK CODE, CHOSEN. Simon asked whether the flow should draw a chunk's code rather than its frames. Yes, for two
reasons, one of them the seventh night's. DART (Zhao, Li and Tang, ICLR 2025) compares the same diffusion model on
a motion primitive's latent and on its raw frames: the latent's peak jerk 0.06 against 0.20, and a model that holds
its motion where the raw one drifts. And the seventh night's falls began 28 to 120 cm from their bodies because each
start was encoded alone, by an autoencoder that never saw such a pose. The chunk code is given the frame before
beside its code, and rebuilds each frame as a change from it: a rollout starts at its pose EXACTLY, whatever pose
that is - the start gap is gone by construction, not trained away. A code of 128 for 8 frames of 329 (2,632
numbers): the flow's network 14.4 million weights where the chunked frame flow's is 32.2.

THE TURNS (each a large batch, reviewed as built):
  T1  the chunk code's kernels; the chunk autoencoder and the flow over its codes on the kit, the walk learned and
      rolled out on the twin; B504, the pipe cleared before the learner.                            DONE Dec 2, 10:45.
  T2  THE TRAINER's CHUNK-CODE PHASE: the flow's space a recipe's choice (the frame latent, the chunk code); the
      phase training the chunk autoencoder, then the flow over its codes, the budget split as the two networks'
      update times say; the rollouts poses from the start (nothing decoded after); the curve, the probes, the audit,
      the files and the checkpoints for the chunk code; the dry runs of both spaces.            DONE Dec 2, 16:45.
  T3  THE LIVE GET-UPS ON THE CHUNK CODE: a body's pose the rollout's first frame, never encoded; the better of two
      flow files taken by their trial on simulated falls' lies; the live dry run's memory on lavapipe (FOUND below).
      BUILT Dec 2, 16:45 but for the trial: the recipe names the file (N8's 02 run 1's chunk code); the memory not
      explained - the chunk code's live dry run set up whole, then killed at its first round as the frame latent's.
  T4  N7's fixes for both runs of the tracker: B505 (the start gap a gate of the audit, for the frame latent), B506
      (the release at 20 cm, the audit at it), B507 (the branches by take), B509 (fallen starts 6 s), B510 (labels
      from returns that came back), B511 (the walk way's rule read against N7's returns).
  T5  the test pass (every suite), the night's layouts (`--layout`), the tutorial's chunk code, the report's
      repeats' gap from N7's pair (B512).
  T6  AT SIMON's WORD: N8's recipes, README and queue - the package.                  PACKED Dec 2, 16:52 (below).

N8 AS PACKED (Dec 2, 16:52; Simon, 16:18: "Ok prepare the windows test for the 35 hour run", then 16:48: "Yolo and
prepare the zip even if the dryrun is not complete"; `eighth_night.zip`, `recipes/eighth_night/`): 01 THE CHUNK
CODE's FLOW alone, 6 h; 02 THE TRACKER WITH LIVE GET-UPS, 14 h - N7's run 1 tracker from its file (`seventh\`), run
1's chunk code kept beside it, 64 slots of 8 s, no baked ways, the rule rising by the motion capture; 03 ITS CONTROL,
7 h, no flow; 04 THE FRAME LATENT's FLOW alone, 5.5 h, last (02 needs only 01's file). 32.5 h of training, the queue
35. From N7's recipe besides: B509 by recipe (aftermath 180 decisions, 6 s), no rate boost from a trained policy,
B506 built (the motion shown and audited with its lock released at 20 cm, `RolloutNoise.lock_release`). Not in it:
B505 (no start gap in the chunk code), B507, B510, B511, the two flows' trial. The batch file starts the runs even
where a dry run fails. CHECKED: lint; the trainer's check; every lab test (the eighth night's recipes: 02's flow run
1's in every shape, the trackers N7's run 1's but for the four changes); `--layout` at the night's sizes (02:
activations 441.5 of 469.8 million, parameters 28.1 of 41.9, the reference tables 122.6 of 134.2 - the flow beside
the tracker 22.8 million weights; 03: 402.7 and 5.3); dry runs on lavapipe: 01 whole, the chunk code from a file
whole (T2's 09), 02 set up whole - the kept chunk code (11,732 windows), the sampler laid (0.3 million weights at
the dry run's size), tried on 16 lying frames (2 of 4 rose, 0.10 s) - and killed at the first round by the sandbox's
8 GB, as the frame latent's live dry run was; 03 and 04 not run.
VERIFIED AFTER THE PACKING (Dec 2, 17:10, Simon: "You can verify more. I might restart it if you find big
problems"): nothing found to restart for. (1) Both spaces' flow phases fit the trainer's buffers on 140,000 frames
with the night's rollouts (a kit test, `both spaces' flows fit`). (2) N7's tracker file fills N8's trackers: their
parameters 5,324,379, N7's run 1 the same count, every required part written by N7's trainer. (3) Every dry run
whole on lavapipe: 03 (peak 6.1 GB), 04, and 02 under a 7 GB address-space cap (`ulimit -v`) - the live loop on the
chunk code end to end: a get-up sampled every round, three given as ways in slots, the rest not risen or waiting for a
slot (an untrained dry-run flow). Without the cap, 02 dies at its first round with any share served (0.001 too) and
with two planners: the growth is the C library's heap - lavapipe's, its LLVM's - at the round's second spike, which
03 survives at 6.1 GB. The Windows trainer has no C library's heap, and the 5070's buffers are its own (N7's run took
4.9 GB of its 12).

THE EIGHTH NIGHT, 35 HOURS (proposed; a run's hours its own):
  01  THE CHUNK CODE's FLOW, ALONE - 6 h. The chunk autoencoder (128 for 8 frames) and the flow over its codes on the
      minute's takes, the database's and 32 falls carried into rises, at random speeds, with the rise goal. Every
      probe: the falls' start gap (0 by construction - read anyway), their rises free and asked, the audit, slip and
      jitter, the curve every half hour. Its file the live get-ups' first candidate.
  02  THE FRAME LATENT's FLOW, ALONE - 6 h. Everything since the packing (C = 6, K = 3, the path scaled, the falls,
      the speeds, the goal), the same probes: 01's comparison, and the live get-ups' second candidate.
  03  THE TRACKER WITH LIVE GET-UPS - 15 h. N7's 01 tracker its start (`start_from`: 5 h already trained); get-ups
      sampled from each still fallen body's own pose by the better of 01's and 02's flows (T3); the fallen starts' 6
      s; N7's fixes (T4). The question the seventh night left: the tracker rose 22 of 22 times from the get-up
      clip's own lie, and never from a lie of its own - a live get-up IS a reference rising from the body's own lie.
  04  THE CONTROL - 7 h. 03 without live get-ups, the rule rising by the motion capture; the same start, settings
      and judgements, compared with 03 at the same iterations.
  01 and 02 run first (03 needs their files); 04 last. 34 h of training and the starts' minutes. What it answers: the
  chunk code against the frame latent on falls; whether a tracker given a reference rising from its own lie learns
  to rise; B504's leak gone (the world model's loss in 03, which kept a flow on its pipe, against 04's).

FOUND WHILE BUILDING T1: the live get-ups' dry run (`05_live`) is killed on lavapipe at the first round - the
trainer's own memory swinging between 3 and 5 GB in spikes of about 2 GB from its first round until one passes the
sandbox's 8 GB; the same with the pipe's clear taken out. Tracking alone (`03_track_db`) peaks at 5.7 GB the same
way and passes. On lavapipe the device's memory is the process's; the night's GPU is not, but the spikes are T3's
to explain before the package.

THE ORDER BEFORE IT (Nov 30): THE NEXT FIFTY's - this section's last part. What stands before that is how the work
reached the sixth night.

TO THE SIXTH RUN - in large batches (Simon, Nov 29), each reviewed as it is built, the robot-mocap tutorial kept in
step; a full gate only every few batches, targeted tests between:
  47  W1 the potential as the return forgone; W2 home's clock.       DONE Nov 29: W1 whole; W2 on the fleet.
  47b W2 on the device: home's clock a world, the rule and the gap against it.               DONE Nov 29.
  THE KINEMATIC FLOW BEGINS NOW (Simon, Nov 29: "Hopefully we can soon start the kinematic flow work?"), its
  batches alternating with the proof's: it needs nothing from W, S or J, and its first stages build and test here on
  the four LAFAN clips on Geno (`assets/lafan1`), while the 39 takes' database is made on the Windows machine with
  one command (the annex's F1: `zbuild flow-db -- <lafan1_bvh> <out> all`).
  K-a K0 the kit at the flow's shapes (the bench); K1 the takes read (the skeleton without fingers, the channels).
      K1 DONE Nov 29 (`src/character_flow.zig`, a fast root): K0 moves to K-b, beside the database tool - both run
      on the Windows machine.
  48  W3 the ways from the clips; the ways' probe.
      W3 DONE Nov 29: the menu, the rule, the ways' probe in the judgement (the noise's choice moves to W4).
  K-b K0 the bench (`flow_trainer --bench`); K2 the database (ZFMDB001, `tools/flow_db.zig`); K3 the pose vector,
      described (KA).
  49  W4 the plan a way, lived; W5 the log's split.
  50  J0 the skip model on the normed form; J1 the jump over a way. Both inert.
  51  S1 the student's command; S2 the copy paired.
  52  S3 the ways taught; S4 the lane through its returns; S5 the controls and the counts.
  53  the gate, the dry runs, the package: THE SIXTH RUN.
W0, reading the fifth run: DONE Nov 29 (section 4).
REORDERED BY THE NIGHT (Nov 29, V33): THE SIXTH NIGHT IS THE KINEMATIC FLOW's (section 7), in five to ten turns:
  54  KU1 the pose vector, its statistics, the frame; KU2 the flow on the kit; KU3 the rollout.    DONE Nov 29.
  54b THE AUDIT (Simon: "follows precisely the reference"): its fixes f1 to f4, the exact GELU.     DONE Nov 29.
  55  KU4 the trainer's flow phase, the generated motion as the tracker's clips, trained and judged apart.
      DONE Nov 29 - moved before the fidelity by V38, the proof first.
  55b the package: THE SIXTH NIGHT can run (57's recipes, the dry runs).
  55c KU7 the skip network on the kit; KU8 the autoencoder; KU9 the reference's flow step; KU10 the feet - the
      flow the reference's. KU7 and KU9 DONE Nov 29 (late; the rollouts on the device with them, V39), KU8 DONE
      Nov 30: the night's flow is the reference's networks and steps. KU11 (the PCA latent, run 02's flow) DONE Nov
      30. KU10 DONE Nov 30: the audit's six all fixed. 55b next.
  56  KU5 the flow's measures (its branches among them); KU6 the pictures; the tutorial's motion generator. KU5's
      foot slip, jitter and hips DONE Nov 30 (KU11 is read by them); the branches left.
  57  the night's three recipes (V37), the gate, the dry runs on lavapipe, the package: THE SIXTH NIGHT.
  THEN the proof's batches as listed (49 to 53, W4 first), with the student warm-started (V35) - and K0 and K2 for
  the 39 takes when the annex's full flow is next.
BETWEEN THE PROOF's BATCHES, AND WHILE THE NIGHT RUNS: K4 to K8 (the first flow trained, on the RTX 5070), K9 to
K11; then H1 and H2; H3 and H4 once L3 holds on the clips; H5, H6 and H7 last. J4, the planner at runtime, as soon
as L3 holds and J1 passes; J2 with H4; J3 before H6. The loop (L4: the student among the candidates) after L3, when
a night is free.
THE NEXT TEN (Nov 30; Simon: "Tell me what are the best possible 10 next steps we should do to progress on our
plan") - the night's yield first, then GOAL I's proof, the speed under both:
  DONE Nov 30 (the turn after the list): 1 to 4 - each as written below, its files in the run's folder and its line
  in the report (KU5, KU6, B353). The same afternoon, inside the night's three runs: H1's audit and B354 (the
  branch graph), the curve's switches; the package again.
  1  55b THE PACKAGE: the full gate (none since KU8), the report's flow lines (both logs, `flow_measures.csv`), the
     run files, the zip. Nothing is measured until the night runs.
  2  THE FLOW's QUALITY CURVE (B348's measuring half, no choosing): every 30 minutes of the phase, four 10 s rollouts
     sampled on the device and measured (slip, jitter, hips) into the log; and the latent's reconstruction in cm a
     joint (G1) for the autoencoder and the PCA alike. 03 becomes a curve of what each hour buys; 01's and 02's
     latents compared before any flow is read.
  3  THE RAW ROLLOUTS KEPT (B353): every rollout's own frames written, and the display re-run offline on them - the
     smoothing, the lock's release (B351), the floor (B352) - each measured. The display's open questions become
     free A/Bs on the night's own rollouts.
  4  THE BRANCHES AND THE PICTURES (KU5's last, KU6): each frame labelled with the clip of its nearest take frame (in
     a 32-axis weighted PCA of the pose, on the host), the switches counted a minute; an SVG a rollout - the root's
     path from above, a stick figure a second, coloured by clip. Simon's "random branching through the 4 clips" as a
     number and a picture.
  5  THE SIXTH NIGHT RUN AND READ (section 7's questions): 01 against 02 on the judged clips; the two latents' flows
     on raw slip; 03's curve. Generated motion trackable -> H3 after the proof; not -> B349, B345, more hours.
  (6 to 10 AND "PAST THEM": REPLACED BY THE NEXT FIFTY, below - W4 and W5 its turns 2 to 4, S its turns 8 to 16,
  the tensor cores its lever in reserve.)
  6  W4: the plan a way, lived (section 5) - L1's mechanism.
  7  W5: L1's numbers from the round log, planned against unchosen - L1 read inside one run.
  8  S1 and S2: the student's own command through the filter; the copy paired - one noise, one way.
  9  S3 to S5 and THE PROOF's NIGHT (section 7's end): the ways taught, the lane, the controls - L2 and L3.
  10 B340, THE TENSOR CORES: the kit's dense layers in bf16 on cooperative matrices - every night's budget times
     four or more, and the flow's Muon (B347) within reach. Built between the batches above.
  Past them: H3 (a flow a world, live), K0 and K2 on the Windows machine toward K7's controls and GOAL II, J0 and J1.
CUT ORDER IF TIME IS SHORT: 05 unpaired; J1 (J0 alone rides); the run clip in the menu; the judge's signatures (S5).
BUDGET: a round 2.0 s; the planners at most double it; a judgement costs the run nothing.

### THE NEXT FIFTY TURNS (Nov 30, evening - the sixth night started)

THE ASK (Simon): "Now look at the plan for the next 50 turns. Lets find the best way to progress along our project. We
want to find the true best way to merge all these ideas together. Look at the brainstorm items, and all the remaining
work. We want the skip model, the planners, the student pd target flow, all new ideas together. Make the best
possible plan for the next 50 turns". READ FOR IT: PRMF again, whole; this file whole; the annex's stages, data and
budget; the nights' recipes; the kit's student flow. THIS ORDER REPLACES the one above from the next ten's 6 on. Its
decisions are proposed in section 13 (V40 to V47); its ideas are B359 to B384; every open step and brainstorm item has
its place in the table at this part's end.

THE MERGE, AS ONE LOOP. Every piece reads the same three things - the body, home, and a noise:

                 HOME - a clip's clock (the return) or a command's path (the navigator)
                                          |
     a NOISE, held through a way ---------+------------------+-------------------------+
                  |                                          |                         |
                  v                                          v                         v
        THE KINEMATIC FLOW                            THE PLANNER                  THE JUMP
        the noise made a way, from                    sixteen noises, each         (body, home, noise) -> the
        the body's own pose                           lived a second in a copy     body a second later:
                  |                                   of the world; the best kept  the screen (J2), the
                  +---------------------+--------------------+                     planner at runtime (J4)
                                        v                                              ^
        THE TRACKER follows the chosen way on the physics: PD offsets and              |
        stiffnesses through the action filter                                          |
                                        |                                              |
                                        +--- every way lived, with its noise ----------+
                                        v
        THE STUDENT - (body, home, noise) -> PD targets and stiffnesses, through the filter
        AT RUNTIME: the student and the jump. No reference, and no copy of the world.

  * A NOISE IS A WAY (V24), and it is now everyone's input: the flow makes it a way, a planner chooses it, the
    tracker lives it, the student is taught its commands, the jump its outcome. One record a decision feeds the four
    learners (B361).
  * THE PHYSICS CHOOSES WHILE TRAINING; THE JUMP CHOOSES AT RUNTIME. It is one choice - the best of N noises, the way
    under way kept unless beaten by a margin - with three scores: lived (W4), promised (B305), jumped (J2, J4). One
    kernel (B369).
  * HOME IS A ROOT THAT MOVES (B377). Moved by a clip's clock it is the return (GOAL I); moved by a command it is the
    navigator (GOAL II). The gap from home, the potential, the planners, the jump and the student read the same
    numbers in both: the navigator is reached by changing what moves home, not by a second system.
  * THE FLOW ENTERS BY THE WAYS' MENU. A way is a clock on frames. The frames were a clip's (W3, built); they become
    a baked rollout's, then a rollout made from the body's own pose at the replan (V42). Nothing after the menu
    changes: W4, the student and the jump are built once, on the clips' ways, and go on working as the generator
    under them is replaced.
  * THE FIRST-CLASS CITIZENS ARE IN EVERY STEP: the filter and the stiffness in the student's command from its first
    line (S1); the bins over every clip and slot (B334); planning on the physics and through jumps; the skip model
    riding from the first night of the fifty.

WHAT THIS ORDER CHANGES:
  1. THE STUDENT COMMANDS PD TARGETS NOW (V40) - Simon's "student pd target flow"; S1 as decided at Q3. V35's
     warm-started residual is not built: its base, home's pose, is no base for a body on the floor (S1's own
     argument), and what it bought - a student that tracks from its first round - is bought by files and hours.
  2. THE NETWORKS ARE FILES (V41; B338, B359). The tracker, each student, the jump, the flow and its autoencoder are
     written by name at every save, and a run starts from any of them. A night's runs start from one tracker and
     differ only in what they test; a student's hours add up from night to night; a flow is trained once and read
     for a week. FOUND WRITING THIS: the sixth night keeps its flows' rollouts and none of their weights - the last
     night that pays for a flow it does not keep.
  3. THE JUMP RIDES FROM THE SEVENTH NIGHT (J0 and J1, inert), plans at runtime from the ninth (J4), screens from the
     eleventh (J2).
  4. THE FLOW's WAYS COME THROUGH SLOTS, THE HOST IN THE LOOP (V42). Frames of the clip tables are kept for generated
     motion and written by the host: rollouts baked, then refreshed, then made from a returning body's own pose. The
     device plays clocks, as B315 has it. The flow's frame resident in the simulator (B343) becomes a speed lever,
     not a prerequisite: two turns or more saved, and every kernel of W2 to W4 used as it is.
  5. THE HAND-OFF's FLOW IS TRAINED IN THE TRACKER's SPACE, ON THE 39 TAKES (V43): H2 and K2 together. A body on the
     floor is then a pose the flow reads, a rollout is a clip with no retargeting, and the flow knows get-ups the
     minute does not hold. The Geno-space reproduction stays as the sixth night has it.
  6. CONTROLS RIDE AS TWINS (V45; B373): the student with its noise zeroed, the unpaired one and the free one are
     second students of one run, a lane each - the same tracker, rounds and ways - so a night's hours can go to one
     long run in segments (B384) instead of three short ones.
  7. EVERY PACKAGE REHEARSES ON THE NIGHT's MACHINE (V46; B380): each recipe's first minute at its own counts, before
     the queue starts. The fault found today at the night's own counts would have stopped the sixth night's queue
     two hours in, at run 01's tracker; a rehearsal finds such a fault at the launch.

A DAY, AND ITS RULES. Six turns between two nights (today's count), four of them building:
  * THE FIRST TURN READS THE NIGHT: its bars - written in the recipes' headers before it ran (B264) - then what the
    night changes, written here. Small fixes ride with it.
  * THREE OR FOUR TURNS BUILD, in large batches (Simon, Nov 29), each reviewed as built, the tutorial kept in step.
    Tested as Simon asks (Nov 30: "Try to avoid testing too much"; and that night: "Lets pick up the speed and
    write more code between each test") - V49's rules: A BATCH IS A TURN's WHOLE CODE, several pieces written before
    anything is compiled; ONE TEST PASS at its end - lint, the batch's own tests by name, compiled in Debug through
    LLVM (under a minute, where ReleaseSafe compiles for four), the trainer built once and ONE dry run, of the
    recipe that takes the most new paths; the robot's whole family and the gate at a package only.
  * THE LAST TURN IS THE PACKAGE, begun two hours before the launch: `--layout` of every recipe, each recipe's dry
    run at the night's own counts, one gate, the Windows build, the rehearsal in the batch file.
  * A BLOCK THAT SLIPS takes the next block's first turns, and the night it misses runs THE BENCH (below). No night
    runs empty, and no night waits for a block.

THE FIFTY. Turns count from the next one; N7 is the seventh night. Each night's bars are in its recipes' headers
before it runs.

BLOCK 1, turns 1 to 6 -> N7: PLANS FIND WAYS (L1). The jump rides; the files begin.
  1  READ THE SIXTH NIGHT (section 7's questions). Beside them, the first numbers of THE WAYS' PROBE on a trained
     tracker (run 02's "on ways" lines): how far a ruled way is followed home - the plans' ceiling, before any plan.
     The flow's milliseconds an update (B340's trigger). The latent and the display the week's flow will use.
  2  THE FILES, OUT (V41): each network written by name and shape at every save. W4's HOST SIDE: the way's code -
     four coordinates of the noise, HELD through the way while the rest drifts (B362) - read as the side, the kind,
     the frame, the speed; a candidate's way chosen from the states read back (B315); its promise (B305); W1's rise
     seconds and walk speed read from the clips.
     BUILT (Nov 30, BEFORE THE SIXTH NIGHT WAS READ - turn 1 waits for its files): V41's note in section 13, W4's
     in section 5. Beyond the line above: the flow's start from a file and the tracker's import, with its test
     (half of turn 8's FILES, IN); the action's mirror.
  3  W4 ON THE DEVICE: a candidate world begins its noise's way; the lookahead a second; the score; the best followed
     as lived; THE WAY RECORD (B361) in the candidate ring and in the ring. Scenes with the servo alone, on the twin
     and the device. WITH IT, from turn 2: the trainer sets the potential's rates from the clips and builds the
     code's directions where the planners are set up; Geno's mirror checked at a run's start.
     BUILT AHEAD (Nov 30, night, the sixth night still running): the "WITH IT" line and the body read back
     (section 5). THE DEVICE's STEPS, read against what the planners already are (`robotgpu_host.Planning`,
     `Sim.replan`) - ONE BATCH, one test pass:
       a. READ BACK, at a replan, for the planners in a return (`choosePlanners` already puts them first): the
          root's pose, the head's height, the two feet, and home's clip and clock - one request beside the gaps
          the replan reads already. A `WayBody` and a `ClipClock` a planner.
       b. THE CODES ARE READ ON THE HOST, WHERE THE NOISE IS DRAWN (`drawPlan` draws every candidate's knots
          there): a candidate's code is its first knot's noise along the four directions - the standard normals,
          before their spread and their reach - no readback, no kernel. The candidates draw no noise along the
          limbs' stiffnesses, so THE DIRECTIONS NOW LIE IN THE JOINTS' OFFSETS ALONE (built: zero along the
          stiffnesses; a direction with a part there read less than a standard normal, and crowded the choices
          toward the middle of their menus). Where the device draws a noise itself (the lane's student, S4), the
          host draws the four numbers and the device holds them in (`hold`, one kernel's line; B400).
       c. THE ORDERS: `codedWaysFor` a planner, then `giveWays` for its block of candidates, after `copyWorlds` has
          made them the planner - the kernels of W2, unchanged. Candidate 0 keeps the way under way.
       d. THE LOOKAHEAD: the plans' horizon 30 decisions for a return's planners; the candidates act around the
          policy as today, each on its own way's reference. THE SCORE (`score_candidates`): the reward along the
          way, the loss's cost, and the potential's rise from the lookahead's first gap to its last - the gap from
          HOME, which a world on a way already keeps (`follows_way`, the judgement's `err_from_home`).
       e. THE BEST, NOT THE MEAN, for a return's planner (`bestInBlock`; section 12 cuts the mean there): its knots
          the plan, followed whole; its way ordered for the planner's own world.
       f. THE WAY RECORD (B361): the kind, the side, the code's four numbers, the gap at the start and at the end,
          the score - a row a candidate in the candidate ring, the chosen one's in the ring.
     SCENES: the servo alone on the twin and on the device - the chosen candidate's way is the character's and its
     next decisions are the candidate's; the score as the host computes it from the read-back gaps.
     BUILT (Nov 30, night): a to e, as section 5's note says - the code drawn and held in every knot rather than read
     (b), the best by one-hot weights (e), ways in one round. f, THE WAY RECORD, moves to turn 4 with the replans'
     order: it is read first by J1 (turn 5).
  4  W4's REPLANS: wide first (B220), then committed (B303); the rule's way candidate 0 (B329); a stuck return given
     up (B288). W5: the lane's returns in thirds - planned, unchosen, ruled - a line a round by kind.
     BUILT (Nov 30, late night): the replans, the stuck return and the way record (f, from turn 3) - section 5's
     note. W5 moves to turn 5, first: the record it compares with is now kept.
THE ORDER FROM DEC 1 (V51; Simon: the planners a helper at 10% to 30% of the simulation, "Our real goal is to use a
database of getup animations and train a flow on them. Plugging the perturbed state in the flow will give a
getup"). It supersedes the turns below from 5 on, until turn 14 re-orders the rest with N8's numbers in hand. The
planners' work ends with W5 and the budget; the get-up flow takes the turns the student and Track J had; the student
follows it; Track J is parked (section 12).
  5  THE PLANNERS' BUDGET (`lab.PlanningBudget`, `planningShareOf`): a recipe outside 10% to 30% of the simulated
     decisions refused, but for planners alone; the trainer says the recipe's share at its start and the replans'
     share of the rounds' time beside each progress line. THE PLAN RE-CENTRED (section 1). BUILT Dec 1.
  6  W5, THE HELPER's MEASURE, IN HALVES: a lane return's group drawn at its start (the world and its episode) -
     PLANNED, a planner's when one is free, else the rule's way; or RULED, the rule's way replanned as a planner's,
     no search. Counted as drawn (intent to treat). The round log's line by group and kind. The unchosen third of
     v6 is dropped: a way drawn from a held noise is the student's matter (S3).
     BUILT (Dec 1, 02:08; Simon: "We will choose the anims later. C"): `robot.ReturnGroup`, `drawReturnGroup` (a
     purpose of its own, at the episode's number - the books and the ways draw it alike); the fleet's
     `start_groups` and `ruled_lane` (`LaneCounts`), counted at every start and return, the round log's four
     `ruled_` columns; `PlannerReading.may_plan` - a ruled return chosen neither among the returns nor by its
     trouble. THE RULE TAKES THE REST (`Sim.orderRuledWays`): every character coming back without a planner, both
     halves, given the rule's way at every replan, read as the rule reads the kind it is committed to - a way of that
     kind kept as it plays; so a world that plans no more is no longer sent home (the given-a-way flags dropped): the
     rule carries its way on and ends it at home. `prepareWays` reads every character's stand in its one round
     trip; `observeWorlds` observes the characters again at once. The trainer's lines: the returns by half, and the
     rule's ways. CHECKED: the CPU test (the halves even within five spreads over 4,096 episodes, drawn again alike;
     the lane's counts by half), the twin's restarts (the host's group the fleet's), the ways scene (a third lying
     character without a planner rises by the rule and keeps its rise at the second replan, the standing ones given
     nothing), the ranking host test (a ruled early return passed over), the lab, the trainer, a dry run (the rule's
     ways: rise 18, home 3 beside the planners'; the dry run's recipe has no lane, so its halves read zero).
  7  THE PACKAGE (N7): every recipe at a fifth of the simulation - eight planners of sixteen candidates, a second
     ahead every half second, beside 1,024 characters; the rehearsal (V46).
     WAITS FOR SIMON's WORD (Dec 1, 07:19: "Wait until i tell you before making a test package for a night ... i
     will ask for it only at 16h30"). Built ahead of it the same morning, 03's measure and turn 10's matter:
     THE GET-UP PROBE (`character_flow.GetUpProbe`, `readGetUp`, `lyingRows`; the trainer's `probeFlowGetUps`, at
     the end of every flow phase - a flow read from a file with no hours is probed too): the takes' head heights,
     the standing head their 90th percentile, the lying frames (head under 0.3 of it) kept a quarter second apart
     and spread over the rollouts as starts; each rollout decoded, its head read - began lying or not, risen (0.8)
     and when - beside the take read on from the same frame; `flow_getups.csv` a line a rollout, the `all` and
     `takes` lines, one report line. THE BAR REPLACED (V53): the dry run's takes rise from their lying frames in a
     median 7.4 s, so 4 s would fail the actors themselves.
     THE PERTURBED STATE INTO THE FLOW (V52; turn 10's matter): `Copier.read`, `takeOfRagdollPoses`,
     `flowPoseOfRagdoll` (geno), `PoseAutoencoder.encodePoses`, `LatentStatistics.normaliseLatents` (the flow's
     kit). CHECKED: the copy turned around on the get-up take (turns within 1e-5, the hips within 0.1 mm, the
     prepared frames within 0.05 at the middle frame and at a 3 s window's end); the walk's frames given as poses
     encode to their own rows within 1e-4; the dry run of the flow alone (an untrained flow's eight rollouts all read
     BEGAN STANDING - the untrained code does not hold a lying pose - where the 4 s bar had passed them).
     THEN (Dec 1, 08:01, Simon: "C") THE GET-UPS FROM SIMULATED FALLS - the real goal's question in the flow's own
     space, on perturbed states the physics made: `geno.limpFall` (Geno at a frame of the dance, the walk or the
     run, with the clip's velocity there, shoved 0.5 to 3 m/s in any direction and tumbled, then no torque at all on
     robot.zig's floor - the device's contacts - for 4 s; the last 90 frames kept); the trainer's second probe
     (`startsAtFalls`: the window through `flowPoseOfRagdoll`, encoded and normalised on the device; each fall held
     to the takes' median rise; `flow_fall_getups.csv`); B425's gauge in both probes - THE START GAP, each start's
     pose against its decoded first frame, cm a joint. The takes' bar is now read from every lying frame (the dry
     run's 38, all rising, median 6.1 s), not the starts alone. CHECKED: a limp fall from the get-up take's first
     frame ends with the head at 0.12 m and the root at 0.02 m/s, its window a finite frame of the flow's; the dry
     run (the falls lie, heads at 0.05 to 0.10 of standing; the untrained code rebuilds them within 64 cm a joint
     and the takes' lying frames within 84 - an untrained code holds neither; all began standing). N7's 03 reads
     both probes on a trained flow.
     THEN (Dec 1, 08:28, Simon: "C") THE FLOW's GET-UPS AS THE RULE's RISES (V54 - V42's BAKED step, for get-ups):
     `FlowReference.getup_ways` bakes the falls' rollouts that rise as their bar asks (`bakeGetUp`: decoded with the
     tracker's display, cut `getup_hold_seconds` after the head is up, copied onto Geno, `flow_getup_NN.zclip` and
     `.bvh`, read back on a resume); `RunClips` holds them last; THE TRAINED CLIPS' RANGE (`Fleet.Options.
     trained_clip_end`, `rbt.TrackingSettings.trained_clip_end`, the device's `StepOptions.trained_clip_end` in the
     uniform's free word): no start, blend or fallen start on them, CPU and device the same draw; the menu's
     `flow_rises` with their lying frames; `track.RiseSource` and `WayRule.rise_from` (`Teacher.rise_from`: mocap,
     flow, both) read by both rules' rises through one `bestRise` - the fleet's own `ruledWay` had kept a copy of the
     rise, which the new test caught. CHECKED: a fleet of three clips, the third past the trained end: 400 restarts
     never on it, the lying frames the trained get-up's, the rule rising by clip 0, 2 and 0 for mocap, flow and both
     (a tie kept by the motion's); the twin's restarts and the ways' tests unchanged; the ways scene on lavapipe as
     before; the dry run's flow phase (8 get-ups baked; "the rule rises by flow (8 of the flow's get-ups)", 16
     clips). THE DRY RUN DIES IN ITS FIRST ROUND on this machine - and so does the sixth night's run 1 recipe, which
     passed here on Nov 30: a flow-then-track run is killed for memory (the flow phase leaves ~3 GB, the tracker
     adds ~5; the plans recipe without a flow peaks at 5.8 GB and passes). The night's machine ran run 1; the cause
     is not found (B435).
  N7 PROPOSED AGAIN (Dec 1, 09:39, the sixth night read: it tracked nothing - section 4): the sixth night's
     questions are still open, and the flow is now the goal's centre (V51). Three of 5 h, each with both get-up
     probes at its flow's end: 01 THE FLOW's MOTION TRACKED - the sixth night's 01 again (2 h of the flow, SuperMimic
     3 h on its rollouts); 02 THE FLOW's GET-UPS AS WAYS (V54) - 2 h of the flow, its get-ups from simulated falls
     baked, SuperMimic 3 h on the minute's clips with the lane's fallen starts and the planners at a fifth, the rule
     rising by the flow's get-ups; 03 THE FLOW ALONE, 5 h - the sixth night's 03. The control/helper pair below waits
     a night: the planners are the helper (V51), and the flow's two questions come first. Simon's at 16:30.
  N7, three of 5 h: 01 THE CONTROL WITH ITS LANE - V13, the return lane, the student copy at a quarter (W0's carry);
     it writes the first tracker file. 02 THE HELPER - 01 with its planners at a fifth, ways, the lane's returns in
     halves (W5). 03 THE GET-UP FROM A LYING POSE, KINEMATICALLY (Simon's idea in the flow's own space, before any
     physics) - the sixth night's flow again, KEPT (at its curve's best, B348, and at its end), and at its end
     rollouts STARTED AT LYING POSES: the get-up's lying frames and their mirror images (B336), other frames of the
     get-up, each read as the flow's previous frame; each rollout measured - does it rise, how soon, its feet and its
     jitter beside the takes'; sixty-four kept (B341). The noise fresh, drifting, held a decision (KC, B379).
  BARS: L1 as the helper's (section 1). 03: L5's kinematic bar - three rollouts of four from lying poses rise as
     their takes do (V53).
  WHAT CHANGES THE PLAN: 03's rollouts do not rise from lying poses - the flow has seen one get-up (and its mirror):
     the database comes first (turn 9) and N8's 03 is the flow refit on it. 02 not above 01 - the helper is kept at
     the budget's least, or off, and its turns go to the flow.
  N7 AS PACKED (Dec 1, 16:09; Simon: "one big 8 hour run that tries to do everything, and 2 3hour ablations that we
     should learn from. Here are the getup anims we should learn the flow and the tracking for"; recipes
     `seventh_night/`). THE DATABASE: five of LaFAN resolved's fall-and-get-up takes (subjects 1 to 5), each cut past
     its actor's still binding pose at both ends and a second before it, and fallAndGetUp2_subject2 from frame 1,320
     - the minute's get-up is its frames 240 to 1,320: 43,198 frames, 12 min. THE DATABASE TRACKED (`.tracked`):
     each take copied onto Geno with its mirror image, trained beside the minute's clips - 94,000 frames with the
     minute's eight - its lying frames among the rule's motion-capture rises. 01 EVERYTHING, 8 h: the flow 3 h on the
     minute and the database, 24 rollouts of 20 s, the three get-up probes, 24 falls rolled out and their get-ups
     baked as ways; SuperMimic 5 h on the minute and the database with the pushes, the blends, the returns, a quarter
     of the starts fallen, the planners at a fifth with their ways, the rule rising by both. 02 THE FLOW's GET-UPS
     ALONE, 3 h: 01's flow read from its file and not trained (its probes and its get-ups again, under the same
     seeds), the rule rising by the flow's get-ups. 03 THE MOTION CAPTURE's ALONE, 3 h: no flow, the rule rising by
     the minute's get-up and the database. The report's control: 03.
     WHY NOT "WITHOUT PLANNERS": the rule's ways live in the planners' machinery (`PlannerWays` needs a planning) -
     a run without planners has no ways at all, and its flow's get-ups would serve nothing. 02 against 03 asks the
     flow's question with everything else equal.
  BARS: 01's flow probes - three rollouts of four from the takes' lying poses rise as their takes do (L5's kinematic
     bar, V53); its baked get-ups - at least half of the 24 falls' pass the audit. 02 against 03 at iterations 1,000
     and 2,500: the fallen starts' and the pushes' returns within a tenth of 03's - the flow's get-ups teach as the
     motion capture's do.
  WHAT CHANGES THE PLAN: 02 well under 03 - the flow's get-ups are not yet ways to learn from: N8's live get-up waits
     for the flow's quality (more hours, the database's own flow), and its control is the database's rises (03's
     rule). 02 at 03 or above - the live get-up (turn 12) goes ahead on 01's flow and 01's tracker.
  THE FIFTEEN TURNS WHILE N7 RUNS (Dec 1, 17:34; Simon: "The night run is started. What should we do during this
     time? We have around 15 turns. Testing and building takes a very long time now. We should limit that."). WRITE
     BIG, CHECK SMALL: each code turn ends with the trainer's compile-only check (semantic analysis, no code made)
     and the touched module's fast tests; the device scenes, the dry runs, the night-size layout and the Windows
     build only at the two test passes and for the package. The work is the live get-up (turn 12), N8's centre.
   1 THE CHECK STEP AND THE LIVE GET-UP's DESIGN: `geno-trainer-check` (the trainer's closure analysed, nothing
     generated); the design's choices settled here (B457 to B460, B462): the start, the rise condition, the slots'
     count and books, the falls served, the fallback.
     BUILT (Dec 1, 17:46): the check takes 9 s from cold and 2.5 s after an edit to the trainer, where its binary
     takes four minutes - a deliberate type error in the trainer was found by it in 2.5 s. DESIGN SETTLED, with
     Simon's point (17:46: "unconditional flow will not really generate get up. We need to somehow condition on
     having the head higher than some threshold one second in the future, or something like that, right?"): THE
     RISE CONDITION (B462) - the flow conditioned on a countdown to its rise, beside its previous frame.
   2 THE RISE CONDITION (B462): every frame of the takes given its time to rise - the seconds until its head is up
     and stays up a second, capped, with a mask; a fifth of the training rows' goals dropped (the same flow
     unconditioned); the network's input [z_bar | previous frame | goal | t]; the rollouts' goals a countdown from
     each one's own seconds, then held at "up". The probes sampled with the countdown beside the unconditioned. The
     kit's flow tests on the twin.
     BUILT (Dec 1, 17:58, Simon: "Go"): `character_flow.RiseGoal` and `writeRiseGoals` (each range walked backwards,
     the run of frames up and the nearest steady rise carried); the kernels' goal - `flow_goal_width`, the training
     rows' goal of the next frame or none for `goal_drop_share` of the rows, the sampling rows' countdown from each
     rollout's start (`flow_goal_off`, `flow_goal_elapsed` in the parameter block's new row); `KinematicFlow` with
     its goals' table and its rollouts' goals (`RolloutGoals`), the host's sampler given the frame's goal, the file's
     shape with the goal's width (a flow file of the old shape is refused by its shape until the warm start reads it);
     the trainer: the takes' goals said and uploaded (`takesRiseGoals`), the phase's and the curve's rollouts free,
     each probe set read free then asked under the same noise into an `_asked` file with the seconds asked, the
     asked falls baked as ways (`FlowReference.rise_goal`, `RunFile.askedGetUps`).
   3 THE WARM START AND THE FLOW BESIDE THE LEARNER: a flow file of the unconditioned shape read into the conditioned
     network, the goal's input weights at zero - the same flow at first, its condition fine-tuned (N8 from N7's
     flow, an hour or two); the autoencoder and the flow laid after the learner's own buffers on the same pipe; a
     batch of get-ups sampled there from given still lies, decoded, read back.
     BUILT (Dec 1, 18:38, Simon: "C"): THE WARM START - `kit_mlp.widenInputs` (a network's weights with inputs
     inserted before an input, their weights zero: the same outputs exactly) and the flow's goalless shape
     (`KinematicFlow.goallessWeightShape`, `uploadGoallessWeights`); the trainer's `uploadFlowFromFile` reads a
     file's flow at this shape or, refused by its shape, at the goalless one, widened and said - N8's flow starts
     from N7's. THE SAMPLER ALONE - `KinematicFlow.initSampler` (no table, no optimiser, passes of the rollouts'
     rows; its optimiser optional) and `uploadSampling` (the latents' spreads and bounds); the autoencoder's
     `uploadPoseStatistics` (an autoencoder with no frames, its weights from a file). THE FLOW BESIDE THE LEARNER -
     `lab.LiveGetUps` (`flow.live_getups`: a batch of at most 64 get-ups of `seconds`; never with `then = .stop`);
     the trainer's `FlowKept` (before the learner lays out: the takes, their statistics, both networks from the run's
     own `flow.znet`, the latents' statistics, 16 lying frames of the takes with their rises) and `LiveFlow` (both
     networks laid after `Resident.buffers_used`, which it extends; `sampleGetUps`: the starts encoded and
     normalised, each asked to rise in its seconds, sampled side by side, decoded on the device, read back;
     `tryOnTheTakes` at the tracker's start: how many rose, how soon against the seconds asked, how long the batch
     took). The parameters' buffer 3 x 2^23 floats (the 15-million-weight flow beside the learner's): the night's
     buffers 4.26 GB of the 4.29 the struct may hold. CHECKED: the trainer's check; the widened network's test
     (exact); the flow's kit test with the sampler laid alone, given the trained weights - the same rollouts, frame
     for frame; the live get-ups' lab test. NOT CHECKED (test pass 1): the warm start from a real goalless file; the
     flow beside the learner on the device (a dry run with `live_getups`).
   4 THE SLOTS' BOOKS AND THE LOOP (B449, B457): a run's slots past its baked get-ups, never started on, each free,
     live, aging for the ring's span, free again; once a round, the worlds down and still with no live get-up (the
     lane's fallen starts first, then the pushes' falls) up to the free slots - each one's pose read back and held
     still over the flow's window, sampled with its countdown, cut at its rise and the hold, copied onto Geno,
     rested, audited, written into its slot (the three copies), its world's way begun on it, placed on the body. A
     refused get-up or no free slot: the rule's rise, counted apart (B439).
     BUILT (Dec 1, 19:26, Simon: "C"), with turn 5's recipe half: `lab.LiveGetUps` gains `slots` (at least the batch,
     at most 128) and the stillness bars (`still_root_speed` 0.3 m/s, `still_turning_speed` 1 rad/s), a dry run's a
     few short ones with every body down counted still and the probe and audit loosened as for the baked get-ups, and
     the run refused without the ways' machinery (`teacher.ways`, planners). THE SLOTS (`LiveSlots`): the run's last
     clips (`RunClips.slot_count`; the trained clips end before them; the normaliser measured without them), a
     standing pose until written, a get-up held at its last frame to the slot's end; THE BOOKS - free, live (world and
     episode), aging (since the decision its character was found off it) - free after the longer of the replay
     ring's span and the candidates' ring's (lookaheads kept x the replan interval). THE LOOP (`LiveGetUpLoop`, once a
     round before the acting): every stand read back at once (`Sim.readWayStands`), the books kept; candidates coming
     back, no planner's, on no live get-up, down (`PlannerWays.isDown`), the fallen starts first; still by the
     velocities read back (`Sim.readWorldBlocks`), up to the batch and the free slots; each body's coordinates held
     over 90 frames into the flow's frame, asked to rise in the nearest risen lie's seconds
     (`FlowKept.riseSecondsOf`); the batch sampled; each read from its head, made a clip on Geno and audited
     (`getUpClipOfMotion`, now what the phase's bake makes its clips with too), written into a free slot, its three
     copies renewed, begun from frame 0 on the body's trajectory frame and committed to as the rule's rises are
     (`PlannerWays.commitLiveRise`); the totals said every 200 rounds. `--layout` counts the slots and the flow beside
     the learner (`LiveFlowLayout`, `FlowPoseShape`). CHECKED: lint; the trainer's check; the live get-ups' lab test
     (the slots' and the stillness' refusals, the dry run's, the run without ways). NOT CHECKED (test pass 1): the loop
     on the device - a dry run of a recipe with `live_getups` (01 everything with them added) takes every step.
   5 THE RECIPE, THE COUNTS AND THE TRACKER FROM A FILE: `flow.live_getups` (the slots, their seconds, the share of
     falls served) and its checks; the round log's live get-ups made, refused and risen; the returns by source;
     `learner.supertrack.start_from`, another run's `tracker.znet` read in after the learner is made
     (`Resident.importTracker`, written already) - so N8 begins from N7's tracker.
     BUILT (Dec 1, 20:10, Simon: "C"): THE SHARE SERVED - `lab.LiveGetUps.serve_share` (above 0, at most 1), drawn by
     world and episode (`robot.DrawPurpose.live_getup_share`, appended): the episodes left out keep the rule's rises,
     the run's own control. THE RETURNS BY SOURCE (B439) - `track.RiseOrigin` (mocap, flow, live) and
     `track.RiseCounts` (begun, replaced, returned, ended): the fleet keeps each character's rise under way
     (`Fleet.noteRiseOf`; returned at `noteReturnOf`, ended at `noteDeviceStart`), told by every commitment to a rise
     (`PlannerWays.commit`, the origin by the clip - a slot's past `first_slot_clip`, a flow get-up by
     `isFlowRise`, else motion capture). THE ROUND LOG - per origin its rises, the replaced and the returns after them;
     the live loop's sampled, never risen, refused and waited, and the slots free (`lab.SuperTrackLog.Line`,
     `RoundRises`). THE TRACKER FROM A FILE - `lab.SuperTrackLearner.start_from`, resolved as the flow's is (a dry
     run's twin), read at the run's first start alone (`ResumeOutcome`, `startTrackerFromFile`: the parts taken said,
     a refused file refusing the run). CHECKED: lint; the trainer's check; the lab's tests (the tracker's start file
     through a run's text and its dry run; the share's refusals). NOT CHECKED (test pass 1): the rises' counts on the
     device (the ways' scenes commit rises); a run started from a real `tracker.znet`.
   6 TEST PASS 1: the kit's tests, a device scene (a lying world given a live get-up in its slot, its reference
     following it, on the twin and lavapipe), the trainer built, a dry run; fixes.
     DONE (Dec 1, 20:29, Simon: "C"). PASSED: the kit's every test on the twin (513, LLVM); the lab's every test
     (398); the fleet's ways tests; the ways' device scenes on the twin and lavapipe, now holding the fleet's rises by
     origin (every rise committed told once, the flow's counted the flow's); the portable trainer and the night's
     built; three sandbox dry runs - the tracker from run 3's `tracker.znet` (its six parts taken, the rises by origin
     in the log), and twice the live get-ups (run 1's flow file from before the goal widened and sampled, kept, laid
     beside the learner and tried; 4 get-ups served in 9 rounds, the slots full by round 6, the still falls past them
     counted waiting; peak 5.6 GB). FIXED: (1) a kit test of the flow's training rows read the time where the goal
     now is - the goal's columns and their drop added to it; (2) THE KEPT FLOW HELD THE TAKES whole for the run - the
     database prepared is gigabytes, and the dry run was killed in its first round - now only the two skeletons and
     the first frame as a capture are kept; (3) THE PLANNERS TOOK THE LIVE WORLDS - a downed character is in trouble,
     a planner's candidates rise by the motion's get-up, and both live rises of round 2 were replaced the same round -
     a character on a live get-up is now no planner's (`PlannerWays.isOnLiveRise`): replaced none after. MEASURED,
     `--layout` at the night's sizes with run 1 of N7 and 64 live get-ups of 8 s: WITH its 24 baked get-ups the
     simulator's model table needs 151.0 of 134.2 million numbers - refused; WITHOUT them 122.6, the activations 449
     of 470 million, the parameters 21.1 of 25.2 (the flow beside the learner 15.7 of them), the ring 300 of 336.
   7 THE TUTORIAL: the rise condition and the live get-up - the countdown, the loop, the books, why the start is held
     still. No build.
   8 READ N7 (its files, tomorrow morning): 02 against 03 decides N8 (section 11's bars above).
   9 N8's RECIPES, and the fixes N7 asks for.
  10 TEST PASS 2 AND THE PACKAGE: the lab's recipe tests, `--layout` at the night's sizes, the dry runs, the
     Windows build; N8 packed.
  11 TO 15, KEPT FREE: what N7 and the test passes find first; then B450 (every lie a fallen start's), B456 (the
     copy against the bake), and S1's design on paper (the student, block 2).
  8  READ N7 (and the sixth night, if turn 1 has not).
  9  THE GET-UP DATABASE (K2, for the get-ups first): the get-up takes - LaFAN1's fallAndGetUp and ground takes on
     the night's machine and the minute's get-up (Q11) - each prepared as the takes are (K1: the simulation bone,
     the mirror, the velocities, the contacts), copied onto the ragdoll (`copyClip`, the 5 Hz filter, the audit),
     kept as one database file. Tested here on the takes the repository holds (fallAndGetUp2, pushAndStumble1).
     BUILT (Dec 1, 12:45; Simon: "Start soon working on the parts of the plan that are not related to the planners.
     I feel we should move on to other subject. We have time to start new topics"), IN THE FLOW's OWN SPACE: the
     copy onto the ragdoll and the database file are not needed (V52: the flow learns in the takes' space, and a
     prepared take is seconds to make). The recipe names the takes - `flow.database_folder` (a path from the run's
     folder, or a whole path) and `flow.database_takes` (`DatabaseTake`: a name, a cut or the whole take) - and
     `FlowTakes` reads each as the minute's are (fingers dropped, prepared whole, mirrored), the minute's first, every
     take's range then every mirror image's. A take of another skeleton or clock, a missing file or a cut the take
     does not hold stops the phase with its name. Everything that reads the takes reads the database: the latent's fit,
     the measures, the probes' lying frames and the falls' bars; where frames are named by clip, the database's are
     get-ups. CHECKED: the lab's test (refused without a folder or a name, kept by the dry run, written as read); a
     dry run of the flow alone with the second dance and the get-up take from frame 120 (2 takes, 2,160 frames; the
     flow's table 11,520 frames where it was 7,200; the lying frames 76 where they were 38). FOUND: the repository's
     subject-5 takes are on LAFAN's own 22-bone skeleton (Holden's motion-matching database) and are refused; the
     database is LaFAN resolved's takes, on Geno's skeleton as the minute's are - the 39 takes on the night's machine.
  10 H2, THE FLOW IN THE TRACKER's SPACE (turns 17 and 20 of the list below): the ragdoll's own skeleton as the
     flow's second layout (KA) - a pose from a clip's frame AND FROM A SIMULATED BODY, the perturbed state itself;
     a frame decoded straight to the simulator's coordinates; the trainer's flow phase in this space, on the get-up
     database and the minute.
     NOT BUILT, AND NOT NEEDED (Dec 1, V52): the copy turns around exactly, so a simulated body enters the flow in the
     takes' own space (`flowPoseOfRagdoll`, built at turn 7's side) and a rollout leaves it by the copy forward
     (`captureOfMotion`, `copyClip`, built). The turn goes to the slots and the live get-up.
  11 THE GET-UP SLOTS (V42, turn 22 below): frames of the clip tables kept for generated motion, written by the
     host - a slot is a clip to the clock, the cut, the bins and the judge.
     BUILT (Dec 1, 13:41, Simon: "C"): A SLOT IS A CLIP OF FIXED LENGTH WHOSE FRAMES ARE REWRITTEN IN PLACE - no
     capacity in the packing, no count changed on the device: a get-up shorter than its slot is held at its last
     frame to the slot's end. Its three copies are renewed by the functions that made them: the simulator's tables
     (`Sim.writeClipFrames` - the coordinates, the reference's features and bodies, as `RunTables` made them, uploaded
     over the clip's rows), the learner's (`Resident.uploadClipTable` - one clip's rows by `writeClipTable`, which
     `uploadTables` now calls clip by clip) and the fleet's roots (`Fleet.refreshClipRoots`, which the fleet's making
     now calls for every clip). THE RECORDS: the ring keeps a reference's clock - rows among the tables - not its
     frames, so a record on a rewritten slot reads the new frames; a slot is rewritten only once the ring holds none
     of its records (the slots' books come with turn 12). CHECKED: the kit (the dance rewritten as the get-up, its
     table written alone: to the bit what a whole upload writes, not what it was, the get-up's rows untouched); a
     device scene on the twin and lavapipe (Geno on two clips of sixty frames, the second a slot rewritten with sixty
     lying frames: its three tables to the bit what a fresh making holds, the first clip's as they were, the fleet's
     roots its new frames'); the ways' five scenes as before.
  12 THE LIVE GET-UP (turn 26 below, without the search first): at a fall - the lane's fallen starts and the
     pushes' falls (B367) - the body's own pose is the flow's previous frame; a get-up sampled on the host, written
     into a slot, the world's reference cut to it as a way (W2's machinery); the tracker follows it. THE HELPER ON
     TOP, within the budget: a planner may choose among a few sampled get-ups (W4 as it is).
  13 THE PACKAGE (N8).
  N8: 01 THE LIVE GET-UP - the tracker from N7's file; the lane's fallen starts and the pushes' falls given the
     flow's get-ups. 02 the same starts given the menu's get-up clip by the rule (W3) - the control. 03 the flow
     refit on the get-up database (or, if N7's 03 rose, the database's flow against the minute's).
  BARS: L5 re-centred, on the physics (section 1).
  14 READ N8, AND THE ORDER AFTER IT: the student (S1 to S5, the flow policy) on the live get-ups; H5, the flow
     learning the get-ups the physics kept; Track J only if the flow's get-up holds on the physics.
  15 THE ONE-PASS FLOW (Track K's KM, Dec 5): the tangent pass in zimrnum (KM1), the improved mean flow's objective in
     the chunk flow's trainer (KM2), the goal's gain as a column (KM3) - independent of S's code, so it can be built
     between S1's halves - then KM4's night pair when Simon asks for one; the student and the correcting flow at one
     pass after it (KM5, B651).

AS IT STOOD BEFORE DEC 1 (superseded from turn 5 by the order above; its pieces are the order's references):
  5  W5 (in thirds), THEN J0 AND J1, INERT: the skip model read from the normed form; the jump over a way from the
     way records, with its two readings (B366) and who acts (B383). Each round: its ranking of a replan's candidates
     against the ranking they lived (Spearman's rho), beside the chain's.
  6  THE PACKAGE; the rehearsal built (V46).
  N7 as it stood: 01 the control with its lane; 02 the ways, the lane's returns in thirds, the jump riding; 03 the
     week's flow, kept and sampled every way the next blocks need.

BLOCK 2, turns 7 to 12 -> N8: THE STUDENT KEEPS THE WAYS (L2, L3). The PD-target flow, paired.
  7  READ N7. THE WEEK's TRACKER chosen: 02's if L1 holds - it has followed ways - else 01's.
  8  THE FILES, IN: a run starts from files, refused where a shape differs. S1's COMMAND: the applied command
     re-expressed as a pose target; the filter's inverse (B310); the lane's worlds' servo on their own targets,
     damped toward rest or toward the target's own motion (B312 - decided by S1's check on the twin).
     WITH IT (Nov 30, night; PRMF's new version): B403's two spreads from one round's records, at the gather - the
     number V48 turns on. If Simon takes V48 and the ratio is two or more: the servo's base a world's with a third
     value, the body's own pose, and the same pairs re-expressed as steps - the twin's command.
  9  S1's CONDITION: home's goal, the gap from home bounded (B318), the joint angles, the command applied before,
     the way's code; the feet's two contacts (B398). S2: the copy paired - the exploration the flow's source, the
     target affine in it. The student's network a recipe's: the policy's size, and the flow's form as a twin (B395).
  10 S3 FROM THE RETURNS LIVED: the way records as examples, each mirrored (B258); half the batch ways, half the
     copy (B233). S4: the lane's noise through a return. THE STUDENT's HOURS ITS OWN (B360): with the tracker from
     a file, the round's budget moves to the student - its updates a round, its batch, its lane's share.
  11 S5: the noise zeroed and the unpaired, as recipes; the returns counted by kind and mirror (L2); the judge's
     signatures (the side rolled to, face up or down, the turn's side); the student judged at 1, 2 and 5 steps.
  12 THE PACKAGE.
  N8, three of 5 h, each from the week's tracker, every hour the student's: 01 PAIRED. 02 ITS NOISE ZEROED. 03
     UNPAIRED. The jump goes on riding, on the student's lane too. TWINS, a lane each in 01 (V45): the step from
     the body (V48, if taken), the flow's network (B395) - two at most beside the student, the lanes' share of
     the characters kept at a quarter in all.
  BARS: L2 - each side a quarter of the planned returns of its kind. L3 - 01's student alone back on the fallen and
     drifted probes, both sides in a fifth of its returns, above 02's by McNemar's at 0.05. And, to go on: 01's
     student alone on the clips no more than a fall in 20 s by its fifth hour (the fifth run's best: 27 s at 6 h,
     at two updates a round).
  WHAT CHANGES THE PLAN: a student that cannot stand by then - THE STUDENT IN TWO STAGES (B365) takes turns 15 and
     16: a small flow that imagines the next reference from the body, home and the noise, under the tracker's own
     policy; the PD-target student is then distilled from it, a teacher that needs no reference (B382). Paired no
     better than zeroed - L2 is read first: with one side taken nine times in ten there was nothing to average, and
     the test waits for the lane's starts to force the mirrored get-up's fork (B293).

BLOCK 3, turns 13 to 18 -> N9: THE JUMP PLANS (L6); THE LOOP (L4). Skip model, planners and PD student in one run.
  13 READ N8.
  14 J4: at a return's start and every half second N noises are scored through the jump in one batch, the best
     handed to the student and held, the way under way kept unless beaten by more than the jump's own measured
     error (B370). THE CHOICE, ONE KERNEL (B369). THE JUDGE ALONE (B375): `--judge=<run>` judges a run's files again
     with any new probe or planner - L6 read on N8's students before N9 trains anything.
  15 S3's TWO OTHER SOURCES: the candidates re-paired with their kind's best (B292); the lane's states - planners
     plan from where the student went, the chosen noise handed to it (B300). THE LOOP (L4, G3): the student's own
     way among a replan's candidates.
  16 THE TWINS (V45): up to three students a run. THE FLOW's ROLLOUTS IN THE MENU: the week's flow's kept rollouts -
     rises from lying frames among them - sieved by the audit (B358), copied onto Geno as way clips beside the
     minute's own.
  17 H2, BEGUN: the ragdoll's own skeleton as the flow's second layout (KA) - a pose from a clip's frame and from a
     simulated body, a frame decoded straight to the simulator's coordinates, the simulation bone as the trajectory
     frame (B325).
  18 THE PACKAGE.
  N9: FIRST, the judge alone on N8's 01 and 02, the noise chosen through jumps against drawn (minutes). 01 THE
     STUDENTS, CONTINUED from N8's files, two segments of 5 h (B384): the paired and the zeroed as twins, the
     candidates' and the lane's teaching, the loop, the jump planning on the lane. 02 THE MENU WIDENED by the flow's
     rollouts, 5 h.
  BARS: L6 - jump-chosen above drawn on the same starts (McNemar's, 0.05). L4 - the lane's planned returns above
     N8's with the student among the candidates. 02 - the push probe's "came back" at 3 and 4 m/s above 01's by 10
     points: L5's first reading, on baked ways.

BLOCK 4, turns 19 to 24 -> N10: THE FLOW IN THE TRACKER's SPACE, ON THE 39 TAKES (H2, K2).
  19 READ N9. ASKED THEN (Q7): the takes' folder on the night's machine.
  20 H2, FINISHED: the trainer's flow phase in the tracker's space - a rollout is a clip, exactly (H1's audit reads
     no fit); the feet's rig on the ragdoll's legs; the measures and the curve as they are.
  21 K2, IN THE TRACKER's SPACE: the takes' folder read where the night runs (the reference's `all` list, mirrored),
     each take prepared, copied onto the ragdoll, kept as a database file; the tables within the buffers
     (`--layout`); the autoencoder given its full count (B345).
  22 THE WAY SLOTS (V42, B371): frames of the clip tables kept for generated motion, written by the host from a flow
     resident beside the learner. THE REFERENCES REFRESHED (B342): a generated clip retired, its records aged out,
     replaced. The bins cut over them (B334).
  23 THE PUSHED FALLS (B367): the falls the pushes make, kept, as the lane's fallen starts and as the judge's - the
     lying poses a runtime meets, which no clip holds. THE SHOW, FIRST HALF (B376): geno_lab plays a run's files -
     the tracker, a student alone, a push by hand.
  24 THE PACKAGE.
  N10: 01 THE MINUTE's FLOW IN THE TRACKER's SPACE, 3 h, kept - the insurance, and H2's own check. 02 THE 39 TAKES'
     FLOW, 8 h, kept. 03 THE STUDENTS, CONTINUED, 4 h, on the pushed falls.
  BARS: the annex's G1 in this space, under 1 cm a joint; 02's rollouts' raw foot slip within twice its takes'; its
     rollouts audited as clips - the feet by the judge's rule within twice the minute's clips'.

BLOCK 5, turns 25 to 30 -> N11: THE FLOW's WAYS, LIVE (L5); THE FREE STUDENT (L7). Every new idea in one run.
  25 READ N10.
  26 H4, LIVE: at a replan the body's own pose is the flow's previous frame (B332, B339); sixteen noises, each held a
     decision along its chain, sampled on the device a second ahead and written into slots by the host; W4 as it
     is. No query yet: a body on the floor rises as the takes rose, and one on its feet is steered by the choice
     alone (B363). J2, THE SCREEN: many ways ranked by their promise, then by the jump; sixteen lived.
  27 S6, THE FREE STUDENT (section 6): no pose in its goal; the flow's noise read; taught on the refreshed
     references and the live ways; a lane of its own.
  28 THE MERGED RECIPE: the lanes' shares; the twins - home's student, the free one, a zeroed one; the round's cost
     against its budget; the candidates spent where the jump is least sure (B313); `--layout`.
  29 SLACK - or THE SHOW's SECOND HALF: a return drawn with its candidates as ghosts and the chosen side named
     (B306), the gap's curve (B320).
  30 THE PACKAGE.
  N11 (a long run, its hours scaled, if a weekend is free - Q8): 01 THE MERGED RUN, in segments - the tracker on the
     clips and the refreshed rollouts; the lane's ways from the 39 takes' flow, screened by the jump, chosen by the
     physics; the students; the jump planning for them. 02 ITS CONTROL: the same with the clips' ways alone.
  BARS: L5 - on the fallen probe from pushed falls and from other takes' lying frames (B278), 01 above 02 by 15
     points. L7 as section 1 has it.

BLOCK 6, turns 31 to 36 -> N12: THE FLOW LEARNS THE CHOSEN (H5); THE QUERY (K7).
  31 READ N11.
  32 H5: the ways the physics kept, each with its noise - written by the merged run - as half the flow's batch at
     its next training, taught paired, so that the frame also straightens toward two Euler steps (K14's lever, by
     the same examples); the mocap the other half; the flow's file written again.
  33 K7, THE SCHEMA: the control operators as data, the featurizer, the raw-controls table and the sample list;
     PRMF's query as a second schema (KB).
  34 K7, TRAINED AND RUN: the encoder's layers trained with the flow; the runtime row from a scripted command track.
  35 G3's MEASURES on commanded rollouts. THE QUERY THAT POINTS HOME (B301) in H4's candidates: every candidate then
     heads home, and the sixteen differ in how.
  36 THE PACKAGE.
  N12: 01 THE FLOW REFIT on N11's chosen ways, 2 h, kept. 02 THE MERGED RUN on it, 5 h. 03 THE COMMANDED FLOW on the
     39 takes, 8 h, kept.
  BARS: the annex's G3 - the speed within 0.3 m/s, the direction and facing within 20 degrees, a trajectory point
     within 0.4 m. H5 - L1's number on the flow's ways above N11's; the refit flow's raw slip and novelty within a
     fifth of what they were.

BLOCK 7, turns 37 to 42 -> N13: THE NAVIGATOR (H7; GOAL II's first reading).
  37 READ N12.
  38 THE MOVING HOME (V44; B377): home a root path drawn from commands; the gap at three horizons its query; tracker
     worlds on commanded references through the slots (H3 proper, a quarter of the worlds).
  39 H7, THE STUDENT: the body, the query and the noise -> the command; begun from the free student's file; its
     twins.
  40 H7, THE BENCHMARKS in the judge: (g) the speed, direction and facing held on the physics; (h) a push with two
     recoveries, the share of each; (i) the time a decision; the jump planning over the noise for a query.
  41 J3: the gradient against the physics, from candidates drawn in pairs. THE GATE FITTED (B296) to what the
     candidates measured. Together they decide what H6 differentiates and what gates it (Q6).
  42 THE PACKAGE.
  N13: 01 THE NAVIGATOR, 10 h in segments. 02 THE RETURN's MERGED RUN on the commanded flow, the query pointing
     home, 5 h.
  BARS: L8 as section 1 has it.

BLOCK 8, turns 43 to 48 -> N14: PRMF WHOLE - FLOWDPG, GATED (H6), AND ITS ABLATIONS.
  43 READ N13.
  44 H6: the one-step clean sample at flow times 0.5 to 0.95; the target moved along what J3 chose; the gate; in
     small batches inside the tracker's run.
  45 H6: the mocap's anchor; the rate a tenth of the tracker's; THE CHECK - the tracking error on rectified
     references against unrectified, the same queries. PRMF's ABLATIONS AS TWINS: the noise zeroed; unpaired at 1, 2
     and 10 steps; begun from the free student against from nothing; fresh noise against drifting.
  46 CHUNKS THROUGH THE FILTER (B224), an A/B. THE STUDENT's TIME A DECISION measured (i), at two Euler steps.
  47 SLACK - what the nights asked for; or THE LEVER IN RESERVE (B340), if a night's flow or round has asked for it.
  48 THE PACKAGE.
  N14: 01 THE NAVIGATOR on the rectified flow against 02 on H5's alone, 5 h each. 03 THE RETURN, every piece on, 5 h
     - the scoreboard's run.
  BARS: H6 - the tracking error on its references a tenth under the unrectified's, its raw slip and novelty within
     a fifth of what they were; then L8's numbers, 01 against 02.
  49 READ N14: THE SCOREBOARD, (a) to (i), against the control; the links L1 to L8, each held or not.
  50 v7 OF THIS FILE - what the fifty proved, cut and left. THE PAGE: the student alone, a push by hand, the noise as
     a command (B306).

THE LINKS' CALENDAR: L1 at N7 | L2 and L3 at N8 | L6 and L4 at N9 | L5 at N9 (baked ways) and N11 (live) | L7 at N11
| L8 at N13.
ALL TOGETHER: the skip model, the planners and the PD-target student in one run at N9 (turn 18's package); with the
kinematic flow as the ways' generator at N11 (turn 30's); with the query at N13 (turn 42's).

THE BENCH - runs kept ready for a night whose block has slipped; each a recipe and a line of bars, no code past its
block's: the tracker on the clips and the rollouts together (V34's); the display that the sixth night's
`flow_display.csv` favours, on the tracker (B351, B352); the lookahead at 0.5 against 1 s, and 8, 16 and 32
candidates; home waiting against the run clip (B316); the potential's rates from the tracker's own returns (B317);
the lane's home moments drawn evenly until the returns rise (B322); the ways' frames drawn by bins of their own
(B321); the residual autoencoder (B349); the flow at twice its hours.
THE DAY HAS HOURS TOO: between a night's end and the next launch the machine stands idle some eight hours. A bench of
its own fits there - THE PROJECTION's (V50), three runs of 2.5 h, first: packaged, its batch file rehearsing each
recipe before the queue. A day's bench is launched by hand and reads no night's files, so a night never waits on it.

THE CUT ORDER, if turns run short - the first to go first: H6 (H5 stays: the rectification by selection is in); the
show's second half; chunks; J3 (with H6); the unpaired twin; PRMF's query as a second schema (KB). NEVER CUT: W4; S1
to S3; J1 and J4; H2 and the slots; the navigator's first reading.

WHERE EVERY OPEN ITEM WENT (a number is a turn of the fifty):
  TRACK W   W4 2 to 4 (built) | W5 5 | W1's rates from the clips 2 (built).
  TRACK S   S1 8, 9 | S2 9 | S3 10, 15 | S4 10 | S5 11, 16 | S6 (new) 27.
  TRACK J   J0, J1 5 | J4 14 | J2 26 | J3 41.
  TRACK H   H1's lab 23 | H2 17, 20 | H3 baked (N6), refreshed 22, commanded 38 | H4 baked 16, live 26 | H5 32 |
            H6 44, 45 | H7 39, 40.
  TRACK K   K2 21 | K3 (KA) 17 | K7 33, 34 | K8 at N10 and N12 | K11's G3 35 | KB 33 | KC in N7's samples | K14 32
            (the paired frame), 46 | K15 is H6. BEHIND THE FIFTY: K0 the bench, K9 the frame resident, K10 the lab,
            K13 the page - the Geno-space character as a product of its own.
  THE BRAINSTORM, IN A TURN: B220, B288, B303, B305, B329 (2 to 4) | B233, B258, B310, B312, B318 (8 to 10) | B292,
            B300, B222 (15) | B336, B341, B358 (16) | B325 (17) | B345 (21) | B334, B342 (22) | B332, B339 (26) |
            B335 (27) | B313 (28) | B306, B320 (29) | B297 (32) | B301 (35) | B296 (41) | B224 (46) | B338, B348
            (N7's flow) | B278 (N11's probe).
  ON THE BENCH: B316, B317, B321, B322, B349, B351, B352 - and B324 if N7 asks for it.
  IN RESERVE: B340, the tensor cores - turn 47, or sooner if a flow update reads past 50 ms and the 39 takes' curve
            is still falling at its end; its documentation read first, since cooperative matrices through this
            pipeline's SPIR-V are untried. B347, Muon for the flow, behind it. B343, the frame in the simulator.
  ALREADY A STEP's OWN: B298 (H2) | B299 (S2) | B302 (S5) | B308 (J1) | B309 (J4) | B311 (W4: candidates differ in
            their stiffnesses too) | B293 (N8's reading) | B307 (turn 1) | B337 (every night's judgements).
  SUBSUMED: B225 by J4 | B239 by B318 | B234 by the slots' candidates | B249 by the twins' lanes | B350 by H1's
            audit | B355 by B348.
  PARKED, as they were: B232, B290, B319, B323, B326, B327, B328, B330, B331, B333, B344; B262 and the round's
            other speed work (section 12); K1's oracle on the Windows machine.

THE RISKS, AND WHAT ANSWERS EACH:
  R1 THE STUDENT IS SLOW (the fifth run: 27 s to a fall at 6 h). Every hour its own, from a tracker's file; more
     updates a round; hours added across nights; paired targets, which average nothing. Past that, B365.
  R2 A NIGHT LOST TO A FAULT AT ITS OWN COUNTS. The rehearsal (V46); runs in segments (B384); the bench.
  R3 THE FLOW's MOTION NOT TRACKABLE - the sixth night's own question. The main questions of blocks 1 to 3 (L1 to
     L4, L6) need no flow. Block 4 trains
     the hand-off's flow four times as long, on a hundred and fifty times the motion (1.09 million frames against
     7,200), in the tracker's own space, where a rollout needs no retargeting.
  R4 THE BUFFERS. They are near their sizes already (run 01 of the sixth night: 369 of 470 million floats of
     activations, the simulator's model table 95% full). The merged run adds lookaheads of a second in the candidate
     ring, three students, the jump, a resident flow and the slots: `--layout` on every recipe; the params buffer
     and the clips' table doubled, or the flow on a pipe of its own - measured at turn 22.
  R5 THE 39 TAKES CANNOT BE REHEARSED HERE (5.3 GB, on the night's machine). The reader is tested here on the
     minute's four files as a folder; the folder's path is asked (Q7); N10's first minute is its rehearsal, and 01
     - the minute's flow - runs first, so the night has a flow whatever 02 does.
  R6 A BLOCK SLIPS. Four building turns a day are planned as four; turns 29 and 47 are slack; the bench; the cut
     order.

## 12. What is cut or parked, and why (v5 has each in full)

CUT - the code stays where it is built; no step here depends on it:
  * THE ONE-STEP MODEL AS A PLANNER's SIMULATOR (v5's P1, P2, P4 as written) and THE EFFICIENTTDMPC REPRODUCTION
    (P3). Planning itself is first class: on the true physics in training (Track W), through jumps at runtime
    (J4), the model's ranking measured against the physics' at every replan (J1). What goes is a second of
    planning as thirty chained one-step predictions, and the reproduction of another method's whole agent.
  * FLOWDPG AND FPO ON THE ACTION FLOW (v5's F1, F6, teacher 3; B271). The action flow learns from paired examples
    alone. PRMF puts the model's gradient on the kinematic flow, where the plans catch a wrong step.
  * THE PLANS' WEIGHTED MEAN, its temperature and rounds, for returns (B216, B231): a way is chosen whole.
  * THE GAUSSIAN TAUGHT THE PLANS (teacher 2's labels, B287) as the proof's control: S5's has one difference.
  * THE GOAL WINDOW AND THE REDUCED STATE (A7, A8, B245, B263); EXPLORATION BY TROUBLE AND REFERENCE SKIPS (E2,
    E7); THE ENDLESS REFERENCE AND THE BLENDS' CURRICULUM (R3, R4).
  * THE RETURN LANE's EXTRA CURRICULA (B213, B215, B240, B254, B257, B274, B282): the pushes' brake, the drift's
    ramp, the weak side pushed more, the sweep. NOT SuperMimic's start bins, which are in force and first class
    (section 2), nor their twin for the lane (B256, B267: the lane's kinds drawn by their failures, kept for later):
    unless the sixth run shows a kind of start starved of successes, the bins' focus is enough.
  * SEEDS: one a recipe; a night's runs are ablations.
PARKED:
  * TRACK J WHOLE (Dec 1, V51): J0 to J4 and L6 - the skip model read from the normed form, the jump over a way,
    planning at runtime through jumps. Planning beyond the helper's budget; back only if the flow's get-up holds on
    the physics and a runtime planner is still wanted. The way records it would read are kept regardless.
  * W5's UNCHOSEN THIRD (Dec 1, V51): a way drawn from a held noise, unchosen - the student's matter (S3), not the
    helper's measure. W5 runs in halves, planned and ruled.
  * THE PLANNERS' NEXT IDEAS (B411 to B416): kept as ideas; built only inside the budget, and only if the helper's
    measure (L1, in halves) asks for them.
  * THE ROUND's OVERLAPS (B262) and the other speed work: after the proof.
  * THE PLANNER AS ITS OWN WORLDS (B234): the cheapest form of W4, once W4 is proven as built.
  * THE POLICY's MIXED ROLLOUT, SINGLE DECISIONS THEN JUMPS (v5's `policy_skip_steps`; PRMF's four fine steps and
    three jumps - section 2's last part). Built in v5, run in the first nights, where the skips gave nothing; then
    refused under V9's loss. WHAT WOULD BRING IT BACK: a horizon the policy lacks. It imagines 20 decisions, 0.67 s,
    four times PRMF's 0.16 s, and a return is carried by the way's own reward decision by decision, not by the
    horizon's end. If J1's jump proves exact over a way (N7 to N9: its ranking against the lived), a rollout that
    ends in jumps is J's next use, and it needs, in order: the skip head on the normed model (J0), the jump
    reading its steps' actions (B394), the reward inside a jump (B397).
    AGREED (Simon, Nov 30, night: "For the skip model, i think i agree with parking it for now"). READ AS THIS
    ITEM - the skip head inside the policy's rollout. Track J's jump over a way (J0 and J1, riding inert from N7,
    turn 5) is another use of a skip model and stays in the fifty as planned - unless Simon meant it too, in which
    case turn 5 goes to W4's replans and N7 runs without it: SAID IN THE REPLY, so that he can say.

## 13. Decisions

IN FORCE FROM v5 (their text is v5's section 15): V9 the foundation; V10 no critic; V13 the control; V14 the fluid
return's score; V15 the probe's two rules; V17 the proof by links; V18 get up and walk back in the score; V19 the
goal a decision ahead; V20 the root target on; V21 the judge off the clock; V22 place back against the twin's drift.
From the flow-matching plan: D0 to D9. The rules of the work are claude.md's and v5's sections 10 and 12 - no old
behaviour kept, a deviation from a reference needs evidence, a failing test fixed first, slow tests rarely.

PROPOSED BY v6 - choices the text above already makes; agreed or changed at the end of the review:
  V23 PRMF is the frame, and the plans are its choice by the physics (section 2).
  V24 ONE NOISE, ONE WAY: paired examples everywhere; the unchosen taught the best of their kind (S2, S3).
  V25 The ways come from the clips first (W3), from the kinematic flow after (H4).
  V26 The potential is the return forgone on the way back (W1).
  V27 Home and the way: two clocks a world; a way is the world's reference (W2).
  V28 L3's control is the student with its noise zeroed (S5).
  V29 One plan and one annex: the flow-matching plan's file keeps the design; this file the order and decisions.

DECIDED IN THE REVIEW:
  V30 THE FIRST-CLASS CITIZENS (Simon, Nov 29): "we also want to keep skip, action filter, and joint stiffness as
      action, and planning, as first class citizens". Section 2 says where each lives; no step drops or bypasses
      one.
  V31 THE START BINS ARE FIRST CLASS TOO (Simon, Nov 29): "the start bin scheduling trick for learning supermimic
      policy should stay in the plan. It is important to focus learning on difficult sections." In force; every
      start of every kind drawn by them, every ending booked in home's bin (section 2).
  V32 THE KINEMATIC FLOW STARTS NOW, alternating with the proof's batches (Simon, Nov 29: "Hopefully we can soon
      start the kinematic flow work?"; section 11).

DECIDED AFTER THE FIFTH RUN (Nov 29, Simon's three answers):
  V33 THE SIXTH NIGHT TESTS THE KINEMATIC FLOW ITSELF - asked "which flow should it test", Simon chose "The kinematic
      flow itself" over the student over planned ways, and said how: "Unconditional for now, so no motion matching
      future trajectory, just condition on current state so we see random branching through the 4 clips. We should
      see the character dance and walk and run randomly. And use this kinematic motion as the ref of supermimic
      tracking." Fifteen hours: one main run of 3 h and four ablations of 3 h (section 7; track KU, section 8).
  V34 THE NIGHT's ABLATIONS ARE THE RECOMMENDED ONES (Simon: "Do as you recommend"), carried over to the kinematic
      flow's night: the clips, both, the noise drifting, the smoothing off (section 7).
  V35 THE STUDENT, WHEN IT COMES, IS WARM-STARTED (Simon chose "Warm-started residual"): the policy - its slow
      average - plus a flow correction begun at zero, reading home's goal, its command an offset on home's pose in the
      policy's own action space: it tracks like the policy from its first round and the flow learns only where the
      ways differ. PRMF's own student is warm-started (from its kinematic flow). It replaces Q3's absolute PD targets
      (S1 rewritten when S comes); "Maybe we can keep the learning of the full pd control target flow student for
      later? Not sure." - the PD-target student is later. SUPERSEDED (Nov 30) BY V40: Simon then asked for "the
      student pd target flow" with the rest; S1 stands as Q3 decided it.
  V36 THE KINEMATIC FLOW FOLLOWS THE REFERENCE PRECISELY (Simon, Nov 29: "We need to make sure our flow matching setup
      follows precisely the reference"): the audit's every unjustified difference fixed (section 8) - the autoencoder
      at latent 256, the flow in its unwhitened latent with Zdist's noise, velocity and loss, SkipCatMLP 10 x 1,024
      with the exact GELU and PyTorch's initialisation, the time one column, AdamW with AMSGrad, Box-Muller noise, the
      trained weights sampled, the reference controller's feet. Asked whether to port the autoencoder, Simon chose
      "Port it, latent 256". THE BUDGET, asked: the reference trains each network 500k steps at batch 2,048; on the kit
      a flow step is about 183 GFLOP (the annex's 3.12), 37 to 92 ms at the 2 to 5 TFLOPS the annex assumes - 5 to 13
      hours with the autoencoder, beyond a 3 h run. Answered by V37.
  V37 THE SIXTH NIGHT IS THREE EXPERIMENTS OF FIVE HOURS (Simon, Nov 29, asked the flow's budget: "Ok for the next
      night, lets just have 3 experiments of 5 hours each. One of which can be only the flow. The others should
      warmstart the flow for just 2 hours before doing supermimic on mocap and the flow result. Since we have only few
      clips, we should be able to limit experiments to 5 hours"): 01 the flow alone, 5 h; 02 the flow 2 h, then
      SuperMimic 3 h on the clips; 03 the flow 2 h, then SuperMimic 3 h on its rollouts (section 7). The flow phase
      runs on a time budget, the reference's equal steps for both networks and its schedule over the steps the budget
      holds. It replaces V33's shape (one main run, four ablations) and cuts V34's ablations from this night.
  V38 THE PROOF FIRST (Simon, Nov 29: "I want to prove quickly that a supermimic setup can use the result of a
      kinematic flow as the reference. Proceed in the most logical order"): the path from a flow to the tracker before
      the flow's fidelity - KU4 (the trainer's flow phase, the rollouts as clips, the trained clips apart from the
      judged), then the package, the night run with the kit's flow as it stands (the audit's fixes f1 to f4 in; u1 to
      u6 - the autoencoder, the space, SkipCatMLP, the time column, the feet, the params - not yet). Whether a tracker
      can follow generated motion does not wait on the flow being the reference's to the letter; how well the motion
      is made does, and KU7 to KU10 come next for it. The queue puts the proof first (01 the flow's motion), so a night
      cut short still has it.
  V39 THE ROLLOUTS ON THE DEVICE (Nov 29, late, with KU7 and KU9; Simon: "Continue. Turns out we still have lots of
      time before the next night"): the reference samples its flow frame by frame where its network is, and so does
      the kit now - every rollout a row of the network's passes, each frame a recording, the frames read back once.
      THE EVIDENCE: the host's forward pass of the reference-size network is 16.8 million multiply-adds, four a frame;
      eight minute-long rollouts are 1.9 million million of them - half an hour or more of one CPU core, inside the
      tracker's budget; on the device, seconds. The host's sampler stays as the transcription the device's is checked
      against. With it the night's flow is the reference's network and step (u2, u3, u4, u6), the autoencoder and the
      feet (u1, u5) still to come.
  CARRIED INTO EVERY RECIPE THAT BEGINS RETURNS (W0): the student's lane at a quarter, losses lived 6 s, the root
  target on.

PROPOSED BY THE NEXT FIFTY (Nov 30, evening) - choices section 11's last part already makes. AGREED (Simon, Nov 30,
having read it: "Proceed"):
  V40 THE STUDENT COMMANDS PD TARGETS NOW. Simon, Nov 30: "We want the skip model, the planners, the student pd
      target flow, all new ideas together." S1 as Q3 decided it - PD targets and the limbs' stiffnesses, through the
      action filter. V35's warm-started residual is not built: home's pose is no base for a body on the floor, and a
      student that tracks from its first round is had another way - a trained tracker's file under it, every hour
      of its run its own, its own file from night to night (V41, B360). If the eighth night shows a student that
      cannot stand, the student in two stages (B365) is the fallback, and then the PD-target student's teacher.
  V41 THE NETWORKS ARE FILES (B338, B359). The tracker (its world model, its policy and the policy's slow average,
      its normaliser), each student, the jump, the flow and its autoencoder: written by name and shape at every
      save; a run starts from any of them and is refused where a shape differs. No older file is read (v0: no
      backward compatibility). A night's runs start from one tracker - the week's - and differ only in what they test.
      AS BUILT (Nov 30, the fifty's turn 2): ONE FORMAT, `kit_mlp.NetworkFile` - "ZNETS001", then named blocks, each
      its shape's few counts and its f32 numbers; a block is read by its name and only where its shape and its count
      are the reader's. TWO FILES A RUN: `flow.znet` (blocks `autoencoder`, `flow`), written once the flow's phase
      has trained them, read by `task.reference.flow.start_from` - the file's autoencoder taken as it is, the flow
      trained on for the phase's hours, 0 allowed (the file's flow sampled); and `tracker.znet`
      (`Resident.exportTracker`: world_model, policy, their slow averages, world_statistics, critic, reward_critic,
      flow, skip_model, the normaliser's two), written with the state at every save. `Resident.importTracker` gives
      a learner the blocks it has a place for: the two networks, the statistics and the normaliser required, any
      other network the file lacks left as the learner made it, a slow average the file lacks begun at the file's
      live weights; Adam's moments and every counter stay the learner's own. WHAT A FILE DOES NOT HOLD, by choice:
      the optimiser and the counters - a run started from a file is a new run with trained networks, and a state
      file remains what carries one run on. LEFT FOR TURN 8 (FILES, IN): the recipe's field and the trainer's start
      of a tracker from a file; whether the live policy starts from the file's average (B391).
  V42 THE FLOW's WAYS COME THROUGH SLOTS, THE HOST IN THE LOOP (B371; section 9). Baked, refreshed, then made from a
      body's own pose at its replan - one mechanism, the device playing clocks (B315). The flow's frame resident in
      the simulator (B343) waits as a speed lever. THE REASONS FOR THE ORDER: every kernel of W2 to W4 is used as it
      is; the host reads the returning states back and chooses the ways in any case (B315, W4's host side); the
      frames a replan writes - eight planners' sixteen candidates, sixty frames each - are an upload of about 30 MB
      every round and a half. MEASURED AT TURN 26 before it is relied on: the host's time to turn those frames
      into the tables' rows.
  V43 THE HAND-OFF's FLOW IS TRAINED IN THE TRACKER's SPACE, ON THE 39 TAKES (H2 with K2; Q2's second half, now).
      The Geno-space flow of the sixth and seventh nights stays as it is - it gives the baked ways of N9 - and the
      Geno-space character's own stages (K0, K9, K10, K13) wait behind the fifty.
  V44 THE NAVIGATOR IS THE RETURN WITH A HOME THAT MOVES (B377): one potential, one planner, one jump and one
      student's condition for GOAL I and GOAL II.
  V45 CONTROLS RIDE AS TWINS, AND A LONG RUN GOES IN SEGMENTS (B373, B384): a control that differs by one input is
      a second student of the same run; a run of ten hours or more is runs of five, each from the last one's files.
  V46 EVERY PACKAGE REHEARSES ON THE NIGHT's MACHINE (B380): its batch file runs each recipe's first minute at the
      night's own counts before the queue starts.
  V47 THE ORDER OF THE THREE: the return's proof with every piece on the clips' ways (N7 to N9); then the flow's
      ways (N10 to N12); then the navigator (N13, N14). Live ways come before the query: a body risen by a way the
      flow made from its own pose is GOAL I's centre, and the navigator stands on the same slots.

FROM PRMF's NEW VERSION, AND THE TESTS' COST (Nov 30, night):
  V48 A SECOND STUDENT WHOSE COMMAND IS A STEP FROM ITS BODY, AS A TWIN - DECIDED (Simon, Nov 30, night: "Do as you
      recommend"; Q9's (a)): built with S1 at turn 8 if the records' ratio is two or more (B403), a lane of N8's run
      01; the PD-target student stays the student. AS PROPOSED - it touches Q3, so it was asked:
      THREE FORMS of a student's command, the teacher's applied target T' at a decision in hand:
        (a)   the pose target itself, through the filter - S1 as decided (Q3, V40); DeepMimic's action
        (a')  a posture A, the servo handed q + f (A - q) at each step - PRMF's law: a spring f as stiff toward A
        (b)   a step u from the body's pose, the target q (+) scale u - Q3's (b), which Simon did not take
      WHAT SEPARATES THEM IS WHAT A NETWORK's ERROR COSTS. A network is right to a few hundredths of its output's
      spread. Over the clips a joint's pose spreads far wider than the servo's own error does - the step from the
      body to its target - by a factor B403 measures from records (the guess: about five). The same network is
      that many times more exact in torque when it says the step, (b). PRMF's (a') cuts an error's torque to f of
      it, but must say a target 1/f times further from the body: it gains about two. WHAT (b) GIVES UP: an
      absolute target holds a pose from decision to decision, so its error is a lean; a step's error is a push,
      and only the student's own reading of its body answers it. PRMF sits between the two, and softens the whole
      servo to do it - which our tracker must not (a get-up pushes; compliance is the policy's, limb by limb).
      PROPOSED: (a) STAYS THE STUDENT - it is the decided form, it is the one a flow's pose can begin (B399), and
      a pose target is the form known to hold at 30 decisions a second. (b) RIDES AS ITS TWIN AT N8 (V45): a second
      student of the same run, a lane of its own, the same pairs re-expressed; the servo's base a world's - the
      reference's pose, rest, or the body's own - one switch in one kernel, built with S1 (turn 8). FIRST, B403's
      ratio: under two, the twin is not built. N8 reads which student stands sooner and which comes back more.
  V49 FEWER TESTS, LARGER BATCHES (Simon, Nov 30, night: "I feel we spend too much time testing. Lets pick up the
      speed and write more code between each test. And find which tests are too long and try to reduce them
      somehow?"). MEASURED, on this machine (two cores, 8 GB):
          a named test of the robot's family, compiled ReleaseSafe     5.5 min, 4 of them the compiler's
          the same, compiled in Debug through LLVM                     56 s (36 s compiling)
          the lab's recipe tests, in Debug through LLVM                19 s
          the robot's whole family, ReleaseSafe                        5 min 22 s; its 771 tests run 68 s of it
          the same family in Debug                                     6 min 56 s - the tests ten times slower
          the trainer, built                                           3 min 18 s
          a tracker's dry run, before                                  24.6 min, most of it the judgement's physics
          the same with planners, its judgement at its smallest (B393) 2 min 54 s
          the gate                                                     15 min
      THE COMPILER AND THE JUDGEMENT WERE THE COST, NOT THE TESTS: the family's slowest four (the flow learns a
      walk 15 s, the weighted latent 11 s, the dance agent 4 s, the returns' probe 3 s) are half of its 68 s and
      stay as they are. THE RULES (section 11's day):
        1. A BATCH IS A TURN's WHOLE CODE - several pieces, written before anything is compiled.
        2. ONE TEST PASS A BATCH, at its end: lint; the batch's own tests by name, compiled in Debug through LLVM
           (`-Dtest-optimize=Debug -Dtest-llvm=true`; Zig's own backend fails on the robot's root); the trainer
           built once; ONE dry run, of the recipe that takes the most new paths.
        3. THE WHOLE FAMILY IN RELEASESAFE AND THE GATE: at a package only.
        4. NO TEST FOR WHAT A DRY RUN OR A SCENE ALREADY SHOWS; a measurement prints under `-Dtest-report` and is
           read once.
      A batch's whole check is then about 9 minutes where it was 35 to 45.
  V55 A PHASE THAT TRAINS FOR HOURS SAYS SO; THE QUEUE HEARS ANY SPEECH (Dec 1, built; the sixth night's evidence,
      section 4). Every start of the sixth night's two flow runs was ended by its queue at the first thing said after
      an hour and a half of silence - eight starts, sixteen hours, no tracker trained. DECIDED: each network's
      training says its update, the minutes into the phase and its loss every `progress_minutes` (5; a recipe's 10 at
      most, refused above); the queue counts anything heard - a part of a line too - as speech. Kept as it was: the
      queue's twenty minutes, and its restarts.
  V54 THE FLOW's GET-UPS ENTER BAKED, AS THE RULE's RISES, BEFORE ANY SLOT (Dec 1, built). V42 orders the flow's
      ways in three steps - baked, refreshed, live - and turns 11 and 12 began at the slots, for the live get-up. The
      slots carry a cost the baked get-ups do not: a clip rewritten while the learner's reference tables and its
      replay still hold it - two pipes' tables to rewrite, and every record's slot generation to keep its windows
      honest (B371). Baked get-ups are clips like the others, fixed for the run, so none of that arises; and the rule
      already chooses a rise by the lying frame nearest the body, so a pool of get-ups begun at physics-made lies is
      chosen among exactly as the motion's get-up is. DECIDED: the get-ups from simulated falls baked as clips past
      the trained ones, the rule rising by them (`Teacher.rise_from`) - the real goal's question on the physics (a
      flow's get-up from a perturbed state, tracked) asked a night before the live get-up could. The live get-up keeps
      turn 12, on slots, the pool its control.
  V53 A GET-UP IS READ AGAINST ITS OWN TAKE (Dec 1, built; the evidence in the dry run). V51's first bar - three
      rollouts of four from lying poses risen within 4 s - read two things wrong. The actors themselves rise from
      the takes' lying frames in a median 7.4 s (the dry run's takes, eight starts, every one rising): a lying frame
      early in a long stretch on the floor is seconds from standing, and a fixed 4 s refuses the data. And a flow
      that jumps to standing in a frame passed it: the untrained flow of the dry run "rose" in 0.0 s from all eight.
      DECIDED: a rollout is read beside the take it began in, read on from the same frame. It RISES AS THE TAKE DOES
      when its head reaches 0.8 of standing no later than the take's own rise and 2 s (`slack_seconds`); it is TOO
      FAST when that takes under a third of the take's time (`fastest_share`); it BEGAN STANDING when its own first
      frame - the lying start encoded and decoded - is not lying, which says the pose code does not hold the pose
      (the untrained dry run's eight all did). L5's kinematic bar is three of four rising as their takes do.
  V52 THE PERTURBED STATE ENTERS THE FLOW THROUGH THE COPY TURNED AROUND; H2's SECOND LAYOUT IS NOT BUILT (Dec 1,
      built and checked). Turn 10 would have given the flow a second layout, the ragdoll's own skeleton, so that a
      simulated body could be its previous frame. Geno's copy makes it needless: every turned capture joint is a
      body of the ragdoll, one capture joint to a body, so the copy is exact and can be run backwards. A body's
      positions read back give each capture joint its turn (the rest times the joint's turn) and the root its place
      and turn (`Copier.read`); laid on the flow's skeleton by name they are a take (`takeOfRagdollPoses`); a window
      of the body's recent positions, prepared as the takes are, gives its present frame normalised
      (`flowPoseOfRagdoll`: the simulation bone needs a window, 61 frames, and the present is the filters' one-sided
      edge); the autoencoder encodes it (`encodePoses`) and the latent's statistics normalise it
      (`normaliseLatents`): the flow's start. EVIDENCE: the get-up take copied onto Geno and read back - every
      joint's turn within 1e-5, the hips within 0.1 mm, the prepared frames within 0.05 (contacts aside) at its
      middle and at the end of a 3 s window ending there; the walk's frames given as poses encode to their own rows
      of the latents' table within 1e-4. KEPT FROM H2: the decode to the simulator's coordinates, which is the copy
      forward (`captureOfMotion`, `copyClip`), already built. The reference followed (PRMF's flow in the character's
      own space) is followed still: the takes' space IS the ragdoll's, up to an exact map.
  V51 THE GET-UPS COME FROM THE FLOW; THE PLANNERS ARE A HELPER, AT 10% TO 30% (Simon, Dec 1: "The reason our
      planners exist is so that our deterministic policy and later our flow policy can return from slightly bigger
      perturbations than what is possible with basic supermimic ... We should limit the total budget we give to
      planning to between 10 and 30%. Our real goal is to use a database of getup animations and train a flow on
      them. Plugging the perturbed state in the flow will give a getup. Hopefully we will succeed with the planning
      project, but i dont want us to spend all our time on it"). DECIDED by Simon; what it changes:
      - GOAL I re-centred, L5 the proof that matters (section 1); L1 and L2 the helper's measures; L6 parked.
      - THE BUDGET BUILT (Dec 1): `lab.PlanningBudget` (0.1 to 0.3) and `lab.planningShareOf` - the planners'
        lookaheads' share of the simulated decisions, P x C x H x rounds / R against the characters, the planners
        chosen by trouble where a run chooses them; a recipe outside it refused, but for planners alone. The trainer
        says the recipe's share at its start, and the replans' share of the rounds' time with each progress line.
      - THE ORDER (section 11's head): the planners' work ends with W5, in halves; the get-up database, H2, the
        slots and the live get-up take turns 9 to 12, N8 their night; the student after; Track J parked.
      - KEPT AS BUILT: W1 to W4 whole - the rule, the coded ways, the replans, the records. They are the helper.

  V50 THE WORLD MODEL's OUTPUT IS A RECIPE's CHOICE, AND A BENCH DECIDES IT (Simon, Nov 30, night: "we should
      continue investigating a lerp projection model ... I strongly think it could help. Maybe just a 3 step
      projection?"; section 2's last part). BUILT: `world_output` - `.change` (the foundation's, the default),
      `.projected_state` (the state `projection_steps` decisions on, each step the lerp a K-th of the way), and
      `.projected_at_own_pace` (each feature's K its spread over its typical change, from the running statistics).
      One kernel's flag and one small kernel; the loss, its weights and every logged number stay in the change's
      units, so the three are read on the same lines. The normed form only; a projected run gives the model updates
      alone first (its start is "the state heads to its mean", not "nothing changes").
      THE BENCH (`recipes/projection_bench/`): three runs of 2.5 h on the sixth night's tracker and the minute's
      clips, alike but for the output - 01 the change, 02 projected 3 on (Simon's), 03 at each feature's own pace.
      THE BARS, in 01's header before any ran: a projected run beats the change when, at the last judgement, it
      falls no more often AND its seconds between falls are a quarter longer, or it comes back from a fifth more of
      the probe's pushes, or the model's loss at its window's last step is a fifth lower from iteration 1,000; it
      loses at a quarter shorter. Between, the change stays - one run an arm tells no less apart.
      READ BESIDE THE BARS: the model's loss by kind of feature (positions and heights are where 02 pays); the
      imagined root's drift at the horizon; the returns' probe's fallen starts (B408).
      WHAT FOLLOWS: a winner becomes the foundation's output from the next night on and the control of every
      recipe; if only 03 wins, the pace is what matters and K is no longer a number anyone sets; if neither,
      the projection is closed with its evidence, and B405 - positions that follow velocities - is the next and
      last form of "more velocity-like" worth a bench.
      WHEN: Q10 - the machine's day after the sixth night (7.5 h), or a fourth run of the seventh night.

THE QUESTIONS - asked one at a time; all six answered:
  Q1 THE GOALS' ORDER. DECIDED (Simon, Nov 29): (a) the return's proof first on the clips, the kinematic flow built
     beside it, the navigator on top. Not taken: (b) PRMF first, the proof made inside it; (c) the return alone.
  Q2 WHERE THE KINEMATIC FLOW LIVES. DECIDED (Simon, Nov 29): (a) reproduced on Geno, then the same engine trained
     in the tracker's space (KA, H2). Not taken: (b) on Geno alone, retargeted on the device; (c) in the tracker's
     space alone, as PRMF's chunks, with no reproduction.
  Q3 WHAT THE STUDENT COMMANDS when no way's reference is in its servo. DECIDED (Simon, Nov 29): (a) PD targets
     themselves, its joint angles read (S1) - with V30: the limbs' stiffnesses commanded too, both through the
     action filter. Not taken: (b) offsets from the body's own pose at the decision; (c) offsets from home's pose,
     as today, the way's pose folded into the offset.
  Q4 THE SKIP MODEL. DECIDED (Simon, Nov 29): a track of this plan now (Track J, section 10), its first measurement
     riding along in the sixth run. Not taken: parked with one use (the recommendation); cut.
  Q5 THE SIXTH RUN's FIVE. DECIDED (Simon, Nov 29): (a) as section 7, 05 the unpaired flow. Not taken: (b) the
     Gaussian taught the plans in place of 05; (c) the loop in place of 05.
  Q6 THE GATE (H6). DECIDED (Simon, Nov 29): its form is chosen at H6, with the jump's and the model's error against
     the lived candidates in hand. Not taken now: PRMF's ensemble of five; two models (Simon's Sep 28 idea) - both
     stay candidates at H6.
  OPEN, FROM THE NEXT FIFTY - each asked when its turn comes:
  Q7 THE TAKES' FOLDER (asked at turn 19, for N10). The annex has the 77 takes at
     `C:\Users\sclav\Downloads\Flomo2\Flomo2\data\lafan1_bvh` on the night's machine: is that still where they are,
     and is the night's machine that one? The trainer reads the folder there; nothing is copied here.
  Q8 A LONG RUN (asked at turn 25, for N11). If the machine is free for a weekend, the merged run takes it, its
     segments' hours scaled; if not, N11 is a night like the others.
  Q9 A STUDENT THAT COMMANDS A STEP FROM ITS BODY (V48; asked Nov 30, night, with PRMF's new version). DECIDED
     (Simon, the same night: "Do as you recommend"): (a) a twin of the PD-target student at N8, built with S1 if the
     records' ratio is two or more (B403). Not taken: (b) not built - the PD-target student alone; (c) PRMF's own
     law as the twin - an absolute posture on a servo softened for the lane's worlds.
  Q10 WHEN THE PROJECTION's BENCH RUNS (V50; ASKED Nov 30, night). (a) in the machine's day, between the sixth
     night's end and the seventh's launch - 7.5 h, its package ready - the recommendation: the answer is in hand
     before N7's recipes are written; (b) as a fourth run of the seventh night, two arms of 2.5 h; (c) later.
  Q11 THE GET-UP DATABASE (V51; ASKED Dec 1). Simon: "a database of getup animations". The default, unless he names
     another: LaFAN1's fallAndGetUp takes (six) and its ground takes (four) on the night's machine, beside the
     minute's get-up, each with its mirror image - a few minutes of falls, lying, rolling and rising. Another set
     (a purchased get-up library, more takes) changes turn 9's reader, nothing after it.
     DEFERRED (Dec 1, 02:08, Simon: "We will choose the anims later."): turn 9's reader is written for a folder of
     takes, whichever they are; the choice comes before the database file is made.

## 14. The brainstorm - what is kept, and what this version adds

KEPT FROM v5, each used by a step above (v5 has their text):
  B217 one Euler step is the mean of the modes under a FRESH noise - the reason for the pairing.
  B218 the candidate ring's records as the flow's data.      B219 the potential (replaced by B294).
  B220 wide at a return's start, narrow after.               B221 the best candidate, followed as lived.
  B223 the noise held, the mode kept.                        B226 the return lane.
  B227 the modes counted.                                    B228 the fallen and drifted probes.
  B229, B235, B244 the reference as a plan; the get-up's reference at a fall; a candidate's reference in its clock.
  B233 the flow's batch half ways, half copy.                B236, B237 the lane; the copy on real states.
  B251 the lane's noise at a return's start.                 B252, B264 paired verdicts, fixed before the run.
  B258 the mirror's two ways.                                B265, B270 the way's signature; face up, face down.
  B279 returns by kind as a curve.                           B288, B289 a stuck return; the favoured by kind.
KEPT FOR LATER: B222 the loop (L4). B224 chunks (H7). B225 the search in the flow's noise (with B300). B232 the
  Gaussian taught the flow's mode - the merge, once the student comes back. B234 the planner as its own worlds.
  B239 the direction home bounded in the goal - if W0 shows the far goal out of range. B249 the lane's starts for
  the student alone. B278 lying frames from every take (H4's check). B290 the potential's gain as an example's
  weight.

NEW (Nov 29):
  B291 ONE NOISE, ONE WAY (section 2). Every way a deterministic function of the state and a noise; a plan a noise;
       the student taught with that noise. PRMF's paired reflow, extended to whatever generates the ways.
  B292 THE UNCHOSEN TAUGHT THE BEST OF THEIR KIND. A choice alone teaches a flow nothing about the noises that lost:
       their part of the noise goes on mapping to ways that failed. Re-paired with their kind's best - or the best
       kind's - every noise is moved onto a lived way, kind by kind, and none onto a mean.
  B293 THE MIRRORED GET-UP IS THE CLEANEST FORK. From a body on its back the get-up and its mirror are two ways
       whose mean is none; the mirror makes the second for nothing and names it. L2 and L3 are read there first.
  B294 THE POTENTIAL IS THE RETURN FORGONE (W1). The reward lost on the way back, discounted: turning toward home's
       bearing gains; a loss's cost is its limit.
  B295 HOME AND THE WAY (W2). Two clocks a world; the tracker and the learner see a blend, the score sees home.
  B296 THE PHYSICS FITS THE GATE. Every candidate's world gives the true next states where the world model gave its
       own - on the floor, in a fall, where the data is thin. FlowDPG's gate, whatever its form, is fitted to that
       measured error and not to a disagreement that may have collapsed.
  B297 THE FLOW LEARNS THE CHOSEN (H5). The generator refit on the ways the physics kept, anchored by the mocap:
       rectification without a gradient.
  B298 THE KINEMATIC FLOW IN THE TRACKER's SPACE (H2). One engine, two layouts; the simulated pose encodes itself.
  B299 THE COPY PAIRED WITH THE POLICY's OWN EXPLORATION (S2). The student begins as the exploring policy, exactly;
       its noise zeroed is the policy's mean.
  B300 THE PLAN HANDED TO THE STUDENT. On the lane, a planned return's chosen noise given to the student: it lives
       the plan's way with its own commands, and where it strays the plan's teacher labels its states - DAgger with
       the expert's intent shared. With one noise one way, any plan is a noise the student can be handed.
  B301 THE QUERY THAT POINTS HOME (H4, H7). PRMF's trajectory query is the walk back's command: the path to home's
       root. The navigator and the return are one student whose query is sometimes "home".
  B302 THE NOISE ZEROED IS THE AVERAGE (S5). The same network, data and lane without the one input that tells two
       ways apart: the cost of averaging, alone.
  B303 A WAY IS A COMMITMENT (W4). The way under way is kept unless another beats it by a margin: no dithering
       between a left and a right at every replan.
  B304 A WAY's FIRST FRAME BY MATCHING (W3). Motion matching's query - the body's pose, the direction home - picks
       the frame a way starts at, so the blend is short. A search over four clips now; the flow replaces it.
  B305 A WAY's PROMISE, READ FROM ITS CLOCK. Where a way's reference will stand at the lookahead's end is known
       without stepping a world (`clockCarried`): thousands of ways ranked by the potential of their promise, the
       best sixteen lived. The first screen, before any jump: the clock says where the reference goes, J1
       whether the body follows.
  B306 THE NOISE AS A COMMAND. With one noise one way, a game picks a way by the noise's mirror coordinate - "get up
       to the left" - and a style by the rest: a choice exposed with no new network.
  B307 THE WAYS' PROBE AS THE TRACKER's OWN MEASURE (W3). How far the judged tracker follows a ruled way home, at
       every judgement: the ceiling of the plans, and the first sign that the lane's ways are teaching the tracker.
  B308 THE PLANS ARE THE JUMP's DATA (J1). Every candidate is a jump labelled by the true physics - a state, a way,
       the state a second later - where no ordinary tracking goes: on the floor, in a fall, along ways that failed.
       The skip model's quality was never tried on such data; the plans produce it at sixteen a replan.
  B309 THE PLANNER OVER THE NOISE, THROUGH JUMPS (J4). With one noise one way, planning at runtime is choosing a
       noise: N of them scored by one batched jump, the best handed to the student. Plans, the flow and the skip
       model in one loop, with no copy of the world.
  B310 THE STUDENT IS TAUGHT THE RAW COMMAND (S1). Its target is the filter's inverse of the teacher's applied
       command, after the command applied before - so the action filter stays in the student's loop as it is in the
       policy's, and smooths the student's errors as it smooths the policy's.
  B311 A WAY IS ALSO A STIFFNESS. The noise's stiffness coordinates are part of the way: soft into the floor, stiff
       to push off it. Candidates that differ only there are different ways to the physics; the potential ranks
       them, the student keeps them, and a get-up's two sides may differ most in which limbs go soft.
  B312 THE STUDENT's SERVO DAMPED TOWARD ITS OWN TARGET's MOTION. Instead of rest: the velocity its applied pose
       target moves at takes the place of the reference's velocity, so the tracker's law is kept whole and no
       velocity term is folded into the pose. An A/B on S1's check, if the fold proves touchy.
  B313 THE JUMP's DOUBT STEERS THE PLANS. Where J1's ranking of a replan's candidates is worst against the lived
       one, the next replans there get more candidates: the physics is spent where the model is least sure, and the
       model learns fastest where the plans need it.
  FROM THE FIRST BATCH (Nov 29, W1 and W2):
  B314 A WAY IS A CUT (W2, built). A blend is for a character on its reference. A way's frame is placed on the body
       and cut to; home is cut back to. Exact, and no second kind of blend.
  B315 THE HOST CHOOSES THE WAYS, THE DEVICE PLAYS CLOCKS (W3). The match over the clips' frames runs on the CPU from
       states read back; a candidate world is told a clock. The same code serves the fleet's probe.
  B316 A HOME THAT TRAVELS. A walking home outruns a walk: the run clip is in the menu - or home WAITS (v5's B191):
       its clock slowed within the speeds the clock already draws (0.8 to 1.2) while its character is away, so that
       it gets away a fifth more slowly. A way would then be a clock for the body and a speed for home.
  B317 THE POTENTIAL's RATES FROM THE TRACKER's OWN RETURNS. The rise's seconds, the walk's speed and the turn's
       rate measured on the returns the ring holds - how long this tracker took - instead of read from the clips:
       the potential becomes the tracker's own time to go, a value in closed form that follows its training.
  B318 THE GAP AS THE STUDENT's QUERY. The four numbers of the gap from home, bounded - the distance as d / (1 + d),
       the two angles as sines and cosines, the head's gap - are a trajectory query in PRMF's sense: "that way,
       this far, this much to rise". Already measured every decision on both sides; B239's bounded direction, whole.
  B319 A LYING BODY's HEADING ALONG ITS LENGTH. On the floor the facing points at the sky, but the line from the
       hips to the head lies along the floor: a lying body's bearing could be read along it, and the potential
       would tell a body that has pivoted toward home from one that has not - before it rises.
  B320 THE GAP KEPT BY THE FLEET AS A CURVE. `Fleet.return_gaps` each decision gives every return its path in four
       numbers: the lab can draw a return as distance, bearing and head height against time - where a way stalls
       is seen at a glance, and the same curve read from two runs is the paired verdict's picture.
  FROM THE SECOND BATCH (Nov 29, W2 on the device; V31):
  B321 BINS FOR THE WAYS' CLIPS. The start bins say which moments of home are hard to keep; the same bins kept over
       the ways - which get-up frame, which walk, followed from which pose, ended home or not - would say which ways
       the tracker cannot yet follow, and W3's menu could draw its frames by them: the bins' focus, turned on the
       ways back.
  B322 THE LANE's HOME MOMENTS ARE THE BINS' HARD ONES. A fallen or drifted start draws its home moment by the bins
       already: the lane practises getting back to exactly the moments the tracker fails at - the hardest returns
       of all. If that starves the lane of successes early, its home moments could be drawn uniformly until the
       returns' curve (B279) rises, then by the bins.
  B323 A WAY's CUT IN THE RECORDS. A way's first decision is a jump of the reference: a window of the world model
       straddling it reads a goal that jumps, as a policy at runtime will. Kept as it is - but the books could mark
       the cut, so W4's check can ask whether the windows across cuts are the ones the model predicts worst.
  B324 A WAY THAT LEADS ONTO HOME. The HOME order cuts the reference back by up to the task's limits (0.6 m, a
       third of a radian). A way whose last stretch is home's own motion, placed on home - the walk's last steps
       blended into home's frame at home's time - would end with no cut at all: the reference arrives where home is
       as the character does.
  FROM THE THIRD BATCH (Nov 29, K1):
  B325 THE TRACKER's CLIPS THROUGH THE SAME PREPARATION. The four tracking clips are LAFAN takes on Geno: prepared by
       `prepareTake`, each gets a simulation bone - a smoothed root on the floor - and contacts. The simulation bone
       is exactly the trajectory frame the ways need (W3: where a walk is heading, placed toward home) and a cleaner
       root target than the hips' own (V20); the contacts are what a way's first frame should match (B304).
  B326 THE GET-UP's CONTACTS AS ITS PHASES. On the get-up the contact vote marks lying, kneeling, rising: a
       fallen start's lying frame could be drawn from the frames where the toes and the hips are down, and the RISE
       way's first frame from the phase the body is in.
  B327 THE MIRROR's DRIFT AS A CHECK OF A SKELETON's SYMMETRY. Mirror twice is the take to 1e-5 only if every left
       bone's offset is its right partner's reflected; a skeleton that is not symmetric shows it here first - a
       one-line audit for any new dataset (100STYLE, ZeroEGGS) before it is trained on.
  FROM THE FOURTH BATCH (Nov 29, W3):
  B328 THE WAYS' PROBE AS THE TRAINING's CURRICULUM. Where the ways' probe comes back and the plain probe does not,
       the policy can follow a way it cannot find; where neither comes back, it cannot follow one either. The
       return lane's ways (W4) are drawn most where the first holds: the plans' search spent where a found way is
       learnable now.
  B329 THE RULE AS THE PLANS' FIRST CANDIDATE. Every replan's candidate 0 the rule's way (W4): the plans then never
       do worse than the rule, and the rule's way is what the planners improve on - the frame, the side, the speed,
       the moment to go home.
  B330 A WAY's FIRST FRAME BY THE HEAD AND THE HANDS. Rising, the body that has rolled onto its hands and knees is
       nearer a get-up frame where the hands are down than the root's tilt alone says: the match could read the
       hands and the head as it reads the feet.
  B331 THE WALK's TURN AS ITS OWN CLIP's TURN. A walk placed at heading b - a turns the reference at the cut; a
       walk frame whose own next second turns toward home - the walk clip's turns, by their curvature - would turn
       the body with the clip's motion instead of a cut's.

FROM THE FIFTH RUN's READING AND THE KINEMATIC FLOW's NIGHT (Nov 29):
  B332 THE FLOW CONDITIONED ON THE TRACKER's OWN BODY. The unconditioned flow's next frame given its last; given the
       SIMULATED body's pose instead (encoded as a pose vector from the ragdoll's state, KA), the reference would bend
       toward wherever the body is - PRMF's phase two in its plainest form, and the way back from a push for free: a
       pushed body's pose is a condition the flow has a next frame for. The baked night measures whether its motion
       is trackable; this would make it responsive.
  B333 VARIETY AS ROBUSTNESS. A tracker that learned from rollouts saw every branch the flow takes - dance into walk,
       a stop, a turn the clips never hold - and so references it was never shown; 03 against 02 on the pushes and
       blends says whether that variety is worth more than the mocap's exactness.
  B334 THE BRANCH POINTS AS THE START BINS' BINS. Where a rollout changes from one clip's frames to another's is
       where a tracker meets a transition the mocap does not have: the start bins (first class, V31) cut over the
       rollouts' frames would find those moments by their failures and spend the training there.
  B335 THE FLOW's NOISE AS THE STUDENT's. A rollout's noise names its branch; the student that later copies the
       tracker on it (V35) can be taught with that same noise - one noise, one way (V24) - the kinematic flow's
       choice and the action flow's become the same choice.
  B336 THE ROLLOUT FROM THE CHARACTER's FALL. The get-up is in the four clips: from a lying frame the unconditioned
       flow rises the way the takes rose. Rollouts begun at lying frames are rises to track - the return lane's way
       for a fallen start (W3), from the flow instead of the clip, and the first step of H4.
  B337 THE JUDGEMENTS OF A SHORT NIGHT. Three hours is ~4,600 rounds; a judgement costs 8 to 12 minutes off the
       clock: at 1,000, 2,500 and the end - early enough to see the start, three to read a trend.
  B338 ONE FLOW A NIGHT, OR A WEEK. Every flow run of a night trains the same flow (the same takes, settings and seed:
       01 and 03 sample it alike, 04 and 05 only sample it otherwise), so it is trained once and its weights are a
       file the others read - keyed by what made it (the takes' bytes, the settings, the seed). Trained before the
       night, on the 5070, it costs a night nothing, and the next night's runs start from the same file: the flow's
       budget stops competing with the tracker's.
  B339 THE AUTOENCODER's LATENT AS THE TRACKER's CHANNEL. The reference's latent is temporally smooth by
       construction (0.1 |Z1 - Z0|, 15 x the pair's difference): a simulated pose encoded is a point the flow already
       reads, so the hand-off (Track H) can condition the kinematic flow on where the body IS, encoded, as PRMF's
       second phase asks - the encoder built for fidelity serves H's T5 unchanged.
  B340 THE DENSE KERNELS ON TENSOR CORES. The reference-size flow is about 205 GFLOP an update at 2,048 rows, nine
       tenths of it in the skip network's ten 1,683 x 1,024 products. The kit's tiled kernels are f32 on the shader
       cores: if the night's first log line reads past 50 ms an update (under 150,000 updates in 2 h), the lever with
       the most reach is a cooperative-matrix path (VK_KHR_cooperative_matrix: f16 or bf16 operands, f32 sums) for
       `dense_fwd_tiled`, `dense_bwd_w_tiled` and `dense_bwd_x_tiled` - every network on the kit gains, SuperMimic's
       world model and policy first. Checked as the GELU was: the twin's sums against the device's, within f16's
       rounding.
       THE TRIGGER FIRED (read Dec 1, 22:06, for Simon's "find the hidden gem ... quality and training speed"): the
       sixth night's 01 trained its autoencoder 125,448 updates in 14 minutes (6.7 ms each) and its flow as many in
       92.6 (44.5 ms each - 4.6 TFLOPS of the 5070's 31 in f32; a quarter of the reference's 500,000, which would take
       6.2 h), and its loss still fell when the rate ran out (0.030 at 99,500, 0.013 at 124,500). The products are
       nine tenths of a flow update and a third of a tracker's round: every hour they gain is flow updates (the get-ups'
       quality, V51) and rounds. SPLIT IN TWO:
       THE F32 HALF, BUILT (Dec 1, 22:06): the products READ ALONG THEIR OPERANDS' OWN ROWS. Each operand was read with
       a lane on each row of the block; for the three that run along the inner index - a forward's inputs and both of
       the inputs' gradient's operands, two thirds of the products' work - every lane of a group of 32 touched its own
       32-byte piece, 32 fetches an instruction where 4 suffice. Now: eight lanes along a row's inner indices, four
       rows at once, written into the slab transposed; slabs of 16 inner indices in rows of 68 (the transposed writes
       in 32 banks, the reads broadcasts); each lane's sums two runs of four neighbours; the next step's 32 numbers in
       flight while the step is multiplied. Every sum in the same order - the twin's bits unchanged, the device within
       1.8e-7 of them (lavapipe; the trainer's start check 1.1e-6); lavapipe as fast as before (11 GFLOP/s, a CPU
       driver does not charge for scattered reads). `zn_mlp.OperandLay`, `slabPlace`, `readLeftCopies`,
       `readRightCopies`, `writeStepCopies`, `laneSumRow`, `laneRunColumn`.
       THE TENSOR-CORE HALF, FOUND OUT, NOT BUILT: (1) ZIG CANNOT DECLARE THE MATRIX: the SPIR-V backend's assembler
       stops at "todo: process type instruction OpTypeCooperativeMatrixKHR" (and at OpTypeArray), but it assembles
       OpCooperativeMatrixLoadKHR, MulAddKHR and StoreKHR when the matrix's type comes in as a Zig type: a placeholder
       - an array of f16 or f32 of a reserved length, an accumulator a function variable of it - which the loader's
       legaliser (`spv_vulkan.legalize`) would rewrite into the cooperative matrix's type with its capability and
       extension, is the bridge (probed in a scratch kernel; f16 needs `vulkan_v1_2+float16`). (2) LAVAPIPE OFFERS
       NONE: Mesa 25.2's lavapipe names VK_KHR_cooperative_matrix in its tables but does not offer it at any vector
       width, so a kernel would first run on the 5070 - safe only behind the trainer's start check, f32 kept where it
       fails. (3) F16 GRADIENTS UNDERFLOW: a flow's loss gradient is about 1e-6 a number, below f16's normal range;
       each slab scaled by a power of two to its largest number, the accumulator rescaled between steps (exact), or
       bf16 where the driver offers it. BUILT FOR IT: the host reads the device's half-precision products
       (`ComputeCapabilities.half_product_shapes`) and says them at bring-up - N8's console answers whether the
       5070's driver offers f16 x f16 into f32 at 16 x 16 x 16.
  B341 MANY ROLLOUTS, THE TRACKER's CHOSEN. Sampling on the device makes a rollout nearly free - eight minutes in
       seconds - so the phase can sample sixty-four and keep the eight that branch the most (KU5's count of label
       changes), or the eight whose clips cover the four takes most evenly: the tracker's references then hold the
       flow's variety, not one draw's luck.
  B342 THE TRACKER's REFERENCES REFRESHED. With the flow resident and its rollouts seconds away, a run can draw fresh
       rollouts every few hundred iterations (the clips' tables rebuilt, the judge untouched): the tracker never sees
       the same generated minute twice - the motion's distribution, not eight samples of it, is what it learns to
       follow. A step toward H3's live references, where the flow draws the next frame at every decision.
  B343 THE SAMPLER AS THE LIVE REFERENCE. `sampleRollouts` is already the frame loop H3 needs, on the device, with no
       read back: one recording a frame, its rows the characters. Feeding the tracker's world model the flow's next
       frame each decision is that loop with the decode on the device (`decodePoseVector` as a kernel) and a row a
       character - the host never in the loop.
  B344 THE TRACKER IN THE LATENT. The autoencoder's latent of 256 is the pose's best short description the data
       knows; SuperMimic's world model and policy read the reference as 300-odd numbers of features. Hand them the
       reference's LATENT next frames instead (or beside), encoded on the device as the flow samples them: the policy
       learns to follow a motion in the space the generator moves in, and a flow conditioned on the body's own latent
       (H's T5, B339) closes the loop - one space for the generator, the tracker and the hand-off.
  B345 THE AUTOENCODER's TIME IS FREE. The autoencoder's update is a twelfth of the flow's; the equal count is the
       reference's rule, not a need. A budgeted run could give the autoencoder its 500,000 whatever the flow gets - a
       sharper decoder costs minutes - and measure the reconstruction against G1 (1 cm a joint) before the flow starts;
       or keep the reference's equal counts and see which the night's numbers ask for. The reference first (Simon's
       rule): equal counts.
  B346 A PCA LATENT, AS AN ABLATION (Simon, Nov 30: "Do you think it could make sense to use pca instead of the
       encoder"). FOR IT: Geno's pose has 102 still numbers, so its rank is at most 227 - the code's latent of 256
       compresses nothing, and a PCA at full rank is exact; PCA's coordinates are uncorrelated, so the source's
       spread x N(0, I) there is a Gaussian of the data's own covariance (PriorGrad's data-dependent prior, faster to
       train); it costs no training - the autoencoder's twelfth of the budget goes to the flow - and on the kit it is
       an autoencoder whose encoder and decoder are one plain layer each with fixed weights (`encodeFrames`,
       `decodeRows` as they are). The paper's own form is closer to a truncated, WEIGHTED PCA: d_z 128, errors weighed
       down the joint chain - scale each number by sqrt(its weight) before the PCA. AGAINST: the paper's "w/o Latent"
       ablation (Table 1) - foot sliding 0.249 cm with the latent, 0.960 cm without it on their main set (far less on
       100STYLE) - and its pose-space flow that "could explode" out of distribution; PCA at full rank is pose space
       rotated, and it has neither the decoder's nonlinearity nor the autoencoder's change loss (15) and latent
       smoothness (0.1 |z1 - z0|), which may be what kept the feet. SO: the reference's autoencoder stays the default;
       a night slot for weighted PCA-128 beside it, judged by KU5's measures, foot sliding first. BUILT (Nov 30,
       KU11; Simon: "Ok for pca 128 as a test"): the slot is run 02's flow, which never reaches its tracker - the
       ablation at no extra hour.
  B347 MUON FOR THE FLOW (Simon, Nov 30: "maybe try muon for optimising the flow"). FOR IT: the budget gives the flow
       perhaps a fifth of the code's 500,000 updates, so an optimiser that gains per step is worth more here than in
       the reference; and the reference is not attached to its optimiser - the paper's Algorithm 1 trains with RAdam,
       the code with AdamW-AMSGrad, neither ablated. AGAINST, TODAY: Newton-Schulz in f32 on the kit - five rounds on
       each 1,537 x 1,024 hidden matrix, 43 GFLOP each, 390 GFLOP an update - is twice the flow's whole forward and
       backward (185 GFLOP at 2,048 rows): Muon's overhead is about rounds x width / batch, and here the batch is
       twice the width. An update would cost three AdamW updates, so Muon must reach the loss in a third of the steps
       to break even per hour - more than the 1.3x to 2x reported for language models. It wins once the products run
       on tensor cores in bf16 (B340: Newton-Schulz then a fraction of an update), or at a batch of 8,192 (the
       overhead a quarter; Muon's lead reported to grow with the batch). The kit's Muon also takes square matrices
       only: the rectangular form (the Gram matrix on the shorter side) first. SO: behind B340, as an ablation.
       DEFERRED (Simon, Nov 30: "Maybe disregard muon for now for flow? But it worked in instantmimic variants so i
       guess we should try eventually"): kept for later - Muon already serves the tracker's policy here (V9,
       `policy_muon`), so the kit's form is proven; the flow's trial waits for the rectangular form and B340.
  B348 THE FLOW's CHECKPOINT CHOSEN BY ITS MEASURES. The loss falls smoothly while what matters - the feet, the
       jitter, a rollout's staying in the motion - need not. Rollouts on the device cost a fraction of a second, so the
       phase could sample four short ones (10 s) every half hour, measure them (KU5), and keep the weights of the best
       raw foot slip rather than the last - the reference keeps the last; an A/B once a night shows the measures
       moving apart from the loss.
  B349 THE PCA AS THE AUTOENCODER's START. A RESIDUAL autoencoder - x' = the PCA's decode of z plus a small MLP's
       correction, the encoder the PCA's projection plus a correction - starts as the best linear code and trains only
       what the linear code misses: the reference's losses and size unchanged, its first steps not spent finding the
       axes. If KU11 holds the feet near the trained autoencoder, this is the cheap way to have both; if it does not,
       this is what to try before giving the autoencoder more hours (B345).
  B350 THE FLOW's MEASURES AGAINST THE JUDGE's. The judge reports the robot's foot slip in cm/s on its own contacts
       (bodies near the floor) - the walk 4.0 cm/s for the mocap reference - and the flow's measures report the
       paper's cm a frame on the pose's predicted contacts (the minute's takes 0.035, about 2.1 cm/s). One more column
       in `flow_measures.csv` - the rollouts' slip by the judge's rule, on the clip copied onto Geno - would put the
       two on one scale, and say whether a rollout's slip is the flow's or the copy's.
  B351 THE LOCK's RELEASE AT 0.2 m. The reference's code releases a lock once the pose's toe is 1 cm from where it is
       shown, and uses its `unlockDistance` of 0.2 m to gate the locking; Holden's motion matching, which its locking
       is adapted from, releases past 0.2 m. With 1 cm a sliding toe is caught up in steps and the slip that reaches
       the tracker is the flow's, smoothed; with 0.2 m a planted toe stays planted and the legs absorb the slide - the
       motion a tracker can follow without its feet skating. An A/B on the shown motion's foot slip (KU5) and on the
       tracker's: the flow's motion (run 01) with each. Its evidence for the default today: none either way - the
       reference's code is the reference.
  B352 THE FLOOR's HEIGHT FROM THE DATA. Geno's bind pose puts the toe 2.31 cm up; the walk's planted toes stand at
       0.6 to 1.9 cm, and since a lock's point is set on the bind floor and the release is measured in three axes, a
       toe planted more than a centimetre below it is let go almost at once - the locks flicker on these takes (the
       test measured 28 toe-frames held two frames running in 1,200). The floor taken from the data instead - the
       median planted toe's height over the takes, a side each - would let the locks hold. A deviation from the
       reference, so an A/B with B351, read by the same measures.
  B353 THE RAW ROLLOUTS KEPT, THE DISPLAY OFFLINE. Everything after the flow's own frames - the decoding, the
       smoothing, the feet - is host arithmetic on what the device sampled. Written beside the clips (the rollouts'
       latents or poses, a few megabytes), they let any display be re-run and measured after the night without a
       GPU or a retrain: B351 and B352 become free A/Bs, and a better display can be chosen before the tracker is
       trained on it. BUILT (Nov 30, KU5b).
  B354 THE BRANCH GRAPH. The labels already say, frame by frame, which clip a rollout is in; their transitions
       counted clip to clip (dance to walk, walk to run, ...) make the flow's own graph of branches. Set beside the
       takes' graph - where a take frame's nearest frame in another clip is closer than a threshold - it says whether
       the flow only takes the branches the data offers, or invents some, and which offered branch it never takes. A
       few lines on top of `labelNearestTakes`; a table in `flow_branches.csv`. BUILT (Nov 30): the labels held half
       a second (`HeldRuns`, shared with `countSwitches`) counted clip to clip (`countTransitions`); the takes' graph
       as each pair's closest approach (`TakeProjection.closestApproaches`: the nearest frames of the two clips, in the
       takes' mean step) rather than a threshold; a table of its own, `flow_transitions.csv`. FOUND: in the minute's
       takes every pair comes within 2.6 steps (dance-walk 1.7, walk-run 2.5, get-up-run 2.6) - the data offers every
       branch, so the graph says which the flow takes and how often, and B356 says where.
  B356 THE SEAMS' PLACES. Every pair of clips meets somewhere, so a switch is told apart from an invention by where
       it happens: at each switch, the rollout's distance from its nearest take frame, in steps - a switch through a
       seam passes within a step of the takes, an invented passage strays from them for its length. One more column
       in `flow_transitions.csv` (the mean distance at the pair's switches), the search already done by the labels.
       BUILT (Nov 30): `HeldRuns.Change.frame`, `addTransitions` (the distance at the run's first frame), the column
       `steps_at_switch`; the distance from `TakeProjection.nearestTake`, in the takes' `mean_step`.
  B357 THE NOVELTY CURVE. The same distance on every frame: its distribution is how far the flow strays from its
       data. A flow that copies the takes stays within a step; one that generalises strays further with clean feet.
       Set against the raw slip, frame by frame, it separates new motion from broken motion; on the curve, it shows
       whether the later hours buy cleaner motion or a closer copy (B348, B355). BUILT (Nov 30), its first half: a
       rollout's mean distance and its share past 3 steps (`stray_steps`: past the furthest seam, 2.6) in
       `flow_branches.csv`, the mean on the curve (`novelty_steps`) and in the report, beside its floor: the takes
       rebuilt through the latent, measured the same way (`latent_fit.csv`'s `rebuilt_novelty_steps`) - every decoded
       pose carries the latent's error, so a copy of the takes does not read zero. The pictures grey every frame past
       3 steps. And the pairing with the slip: each rollout's raw slip and jitter measured apart on its near frames
       and its strayed ones (`MotionMeasures.addFrames`, `flow_branches.csv`'s last four columns).
  B358 THE AUDIT AS THE TRACKER's SIEVE. H1's audit names, before any policy follows them, the rollouts whose fit or
       feet are worse than the minute's worst clip. The tracker could drop them, or lower their starts' share, and
       H3's live references could be audited the same way a window at a time - a kinematic stand-in for PRMF's
       physics rectification, at no simulation cost.
  B355 THE CURVE AS THE PHASE's END. If a flow's curve is flat - its raw slip within a few per cent over its last
       hour - its later hours buy nothing the tracker can use. A recipe could end the phase there and give the rest to
       the tracker; the sixth night's 03 says how early that is, and whether the loss and the curve disagree (B348).

FROM THE NEXT FIFTY's WRITING (Nov 30, evening):
  B359 THE NETWORKS AS FILES (V41). One tracker a week, as B338 has one flow: each network of a run written by name
       and shape at every save; a run starts from any of them and is refused where a shape differs. A night's runs
       then differ only in what they test, and the slowest learner - the student - keeps its hours from night to
       night.
  B360 THE STUDENT's HOURS ARE ITS OWN. A run that starts from a trained tracker spends its rounds on the student:
       more updates a round on larger batches from the ring, a larger lane. The fifth run's student had two updates
       a round, and the tracker's first hours to wait through.
  B361 THE WAY RECORD. One record a decision of a way: the state, home's clock, the way's code and its exploration,
       the promise, the command applied - and, at the lookahead's end, the gap from home and whether the body was
       lost; its group, and its rank among a replan's candidates. The student reads its first half, the jump both,
       the kinematic flow its frames (H5), the lab its curve (B320). Built once, with W4.
  B362 THE WAY's CODE IS HELD; THE REST DRIFTS. The coordinates of the noise that choose a way - the clips' four, or
       the flow's noise along its chain - are held while the way is kept; only the exploration drifts. Otherwise a
       kept way and a drifting noise come to disagree, and a left way is taught under a noise that reads right. A
       replan that changes the way changes the code.
  B363 THE CHOICE STEERS A FLOW THAT TAKES NO COMMAND. Sixteen branches of the unconditioned flow from one pose, the
       one that ends nearest home kept, twice a second: the plans are the control before any control encoder exists
       - and with the promise's screen (B305) over hundreds of branches, a strong one. The query (K7) then makes
       every candidate head home, and leaves the choice the how.
  B364 PAIRED DECISION BY DECISION. Given the flow's previous frame, a noise decides its next frame; a body that
       tracks is near that previous frame. So an example - the body, this decision's noise, the command - is paired
       whatever the noise's process: fresh, drifting or held. Persistence is not needed for the pairing. It is for
       commitment, and for the jump, which must read a second from one noise.
  B365 THE STUDENT IN TWO STAGES. A small flow that imagines the reference a decision ahead from the body, home and
       the noise - taught the ways' own frames, paired - under the tracker's own policy. No reference at runtime, and
       the balance inherited whole instead of learned again. It is H5 in its purest form - a kinematic generator
       taught only what the physics kept - and PRMF's teacher pair, closed on the body. The fallback if the PD-target
       student is too slow (N8), and then that student's teacher (B382).
  B366 THE JUMP's TWO READINGS. Beside the change of state, the jump's head predicts what a planner reads from it:
       the gap from home at the lookahead's end, and whether the body is lost by then. The ranking is taken from
       each and compared. The second reading is a critic of one second with no bootstrap; nothing is trained
       through it (V10 stands).
  B367 THE FALL AFTER A PUSH. What the scoreboard's (c) asks for is a body thrown down by a push, anywhere and
       anyhow, getting up and walking back. The lane's fallen starts are the get-up clip's own lying frames: clean,
       and narrow. The falls the pushes already make, kept in a ring as starts for the lane and for the judge, are
       the lying poses a runtime meets and no clip holds - L5's probe with no new take.
  B368 THE PROBES IN THE ORDER OF THE GOAL. The fallen and drifted probes are the push probe's two halves made clean;
       the push probe at 4 and 5 m/s - "came back" - is the goal itself. It is the first line of every night's
       report.
  B369 THE CHOICE IS ONE KERNEL. The best of N noises, the way under way kept unless beaten by a margin: W4 scores
       them lived, B305 promised, J2 and J4 jumped. One choice, three scores - built once at W4, called by the screen
       and by the planner at runtime.
  B370 THE MARGIN IS THE JUMP's ERROR. A new way must beat the way under way by more than the jump is wrong by - its
       ranking's error, measured each round against the candidates lived (J1's log). The commitment tightens as the
       jump learns.
  B371 THE WAY SLOT (V42). Frames of the clip tables kept for generated motion and written by the host. A slot is a
       clip to everything that reads one: the clock, the cut, the bins, the judge. Generated references then need no
       kernel of their own; and a record that outlives its slot is kept from the policy's rollouts by the slot's
       generation.
  B372 THE FREE STUDENT (S6, L7). A student told nothing but the flow's noise learns the flow's motion on the
       physics: PRMF's student before any query - and the character Simon asked the kinematic flow for ("dance and
       walk and run randomly"), with a body.
  B373 THE TWINS (V45). A control that differs by one input is a second student in the same run, on a lane of its
       own: the same tracker, rounds, ways and hours. McNemar's pairs are then pairs of one run.
  B374 THE TRACKER GOES ON LEARNING FROM ITS FILE. The lane's ways teach it to follow ways (B307); its file is
       written again each night, and the week's tracker has followed every way the plans found.
  B375 THE JUDGE ALONE. A run's files judged again with no training: a probe or a planner built on Thursday reads
       Wednesday's students. Minutes, at a night's start.
  B376 THE SHOW. geno_lab plays a run's files: the tracker, a student alone, a push by hand, a return with its
       candidates as ghosts and the chosen side named. What a night proved, seen.
  B377 HOME IS A ROOT THAT MOVES (V44). The navigator's query is the gap from a home that a command moves; the
       return's is the gap from a home that a clip moves. One potential, one planner, one jump and one student's
       condition for both goals.
  B378 THE GOAL's POSE DROPPED. One student for both goals: a share of its examples with home's pose masked, where
       the noise names the motion (the flow's references). It then tracks a pose when given one, and takes its
       style from the noise when not. An A/B against two students (S3's and S6's) once both stand.
  B379 THE NOISE HELD A DECISION. The flow draws a frame 60 times a second and the body decides 30 times: rollouts
       meant for students draw one noise a decision, for both frames - measured against the reference's fresh noise
       by the flow's own measures before it is used (N7's samples). A departure from the reference's sampler, so it
       is used only if those measures hold.
  B380 THE REHEARSAL (V46). The night's batch file runs every recipe's first minute at its own counts on the
       night's machine - the tables at their size, twenty updates, two rounds, one judgement at its smallest - while
       Simon is there. A fault at the night's counts then costs five minutes at the launch, not the night.
  B381 THE STUDENT READS TWO NOISES. The shown frame is smoothed over the frames before it, which the body shows
       only in part: the free student reads this decision's noise and the last one's.
  B382 A TEACHER WITH NO REFERENCE LABELS ANY STATE. Once one student acts with no reference - the two-stage one, or
       the free one - it can say what it would do wherever another student stands: DAgger with no home, no way and
       no planner in the labels. The single PD-target network is then distilled as PRMF distils its pair.
  B383 THE JUMP KNOWS WHO ACTS. The tracker on a way and the student alone make different outcomes of one noise
       until the student has learned; a bit of the jump's input says which. The student's own lane gives its jumps -
       every decision, and the state a second after - with no planner.
  B384 A NIGHT IN SEGMENTS. A long run as runs of five hours, each starting from the last one's files: a fault costs
       a segment, and every segment ends judged.
FROM THE FIFTY's TURN 2 (Nov 30, night: the files, the way's code):
  B385 THE WEEK's FLOW RESTARTS ITS RATE EACH NIGHT. A flow carried on from its file begins each night with Adam's
       moments at zero and its rate at the top of a new line to zero: warm restarts (SGDR), by construction. If the
       curve's first half hour of a night stands below the last of the night before, the file gains two blocks -
       the moments - and its update count, and the schedule runs over the week's planned hours. Read at N8.
  B386 THE TAKES IN THE FLOW's FILE. A flow's file says what its networks are shaped for, not what they were
       trained on: once the takes are a recipe's choice (turn 19), a block with the takes' frame count and the
       latent's means and spreads, compared at a start - a flow poured onto other takes is refused, as a shape is.
  B387 THE MIRRORED RECORD, AT NO PHYSICS. With the action's mirror and the features' (the same partners, the
       places reflected), every way record has a mirror image: the state mirrored, the noise M e, the command M a,
       the code with its side turned over. The student's and the jump's data doubled, and a left-right symmetry
       taught rather than hoped for. The features' mirror is the piece to build; checked as the action's was, on
       the body's places. For S2, if the paired copy is short of data.
  B388 THE OFFER BY PROMISE. The kinds a body is offered are fixed distances now (a run beyond 1.5 m, home within
       2 m). The promise can make the offer itself: a kind is offered where its promise is within a margin of the
       best kind's - home when a second on it leaves no more than the walk would. One rule for every menu, the
       flow's included, where no distances are known.
  B389 THE PROMISE's SECOND KEY IS THE BLEND. Two ways of one promise differ in how far their first frame is from
       the body (`wayFrameCost`): the screen ranks by promise, then by the nearer frame - the way that asks the
       least of the first half second.
  B390 FOUR SLIDERS. The code's directions are fixed and at right angles, so the lab can hold a noise's code by
       hand (B306): side, kind, frame, speed, over a drifting rest - a way chosen with a thumb, on the judged
       tracker, before any planner exists on a phone. With turn 6's rehearsal.
  B391 A TRACKER STARTED FROM ITS JUDGED WEIGHTS. The file holds the live policy and its slow average; the average
       is the one judged, and the better of the two late in a run. A run may start its live policy from the file's
       average: the recipe's choice at turn 8, A/B'd in one segment if both are cheap.
  B392 THE FILE AS THE PROBE's INPUT. `tracker.znet` is refused by no option: the ways' probe, or any judge, can be
       run on any night's tracker under another night's settings - the fifth run's control under the seventh
       night's probe - from the report's command, with no training.
FROM PRMF's NEW VERSION AND THE TESTS' COST (Nov 30, night; section 2's last part, V48, V49):
  B393 A DRY RUN JUDGES AT ITS SMALLEST. BUILT: `JudgeSchedule.starts_seconds` (a start every second of a clip, a
       recipe's; every 30 s in a dry run) and the probe's hardest push alone. Every path of the judge, the recovery
       probe and the returns' probe on ways is still taken. A tracker's dry run with planners: 2 min 54 s, where
       the fifth run's control took 24.6 min.
  B394 THE JUMP READS ITS STEPS' ACTIONS. PRMF's skip head is given the four actions of its four steps; ours their
       mean. With the actions themselves a jump is trained on the records as they are - no held action that no
       record ever lived - and the consistency can run PRMF's way, the chain pulled toward the jump, which holds
       the chain's own drift. For J1's jump over a way the question does not arise (it reads the way's code, not
       actions); for the policy's mixed rollout, if it returns (B397), this comes first.
  B395 THE STUDENT's SIZE, BY A TWIN. PRMF's student is its kinematic generator's size and begins as it. The fifth
       run's was the policy's (680, two layers) and learned slowly. At N8 a second student of the same run, on a
       lane of its own, with the flow's skip-connected network at a size the round can pay - the flow's own is
       1,024 wide and ten layers, and what an update of it costs is the sixth night's to say: the same pairs, the
       same rounds. Read: the gap to its teacher by the hour, and what it stands.
  B396 THE ROTATIONS' DRIFT IN IMAGINED ROLLOUTS, MEASURED FIRST. PRMF straightens its rotations after every
       lerp; ours adds changes to each body's two axes and never straightens. A line in the gate's log: after 8
       and after 20 imagined decisions, how far the axes are from length 1 and from a right angle, beside the
       same numbers on the lived states' features. A kernel only if the imagined ones are worse by a bar.
  B397 THE REWARD INSIDE A JUMP. V9's loss charges every decision; a jump's inner decisions had no state. The
       lerp gives one: the state j decisions into a jump of k is the start plus j/k of the change. Charged there,
       SuperMimic's reward can be the loss of a mixed rollout. Parked with it (section 12).
  B398 WHAT THE STUDENT READS. PRMF's student reads its two last commands and its feet's contacts. Ours reads the
       command applied before. The feet's contacts are two bits the device already judges by: in S1's condition
       from the start. The second-last command: only if the student's jerk reads above its teacher's.
  B399 THE FREE STUDENT BEGINS AS THE FLOW (S6; PRMF's start). With the flow in the tracker's space (V43) and the
       student commanding poses (Q3's (a)), the flow's next pose IS a command: S6's network the flow's own, with
       adapters at zero that read the body. At its first round it is the servo on the flow's motion, and all it
       has to learn is the correction - the balance. A reason of its own to keep absolute targets as the
       student's main form (V48).
  B400 A CODE DRAWN, THEN HELD IN. Where the device draws a noise itself, the host cannot read its code without a
       readback. The host draws the four numbers instead and the device holds them into its noise (`hold`): the
       noise stays a standard normal, the code is known where the ways are chosen. One mechanism for the lane's
       student, the unchosen returns of W5 and every kept way (B362).
  B401 THE SERVO's PULL FAR FROM THE BODY, MEASURED FIRST. PRMF's setpoint is never more than a sixth of the way
       to its target: a bounded step. Ours pulls with the whole spring however far the reference is - which a
       return's first second is. From N7's way records: the servo's error at a way's first decisions, and how
       often the actuators' limits already bound the torque there. If the errors are large and unbounded, the
       pull is bounded - the error's length clamped at a reach, as the planned offsets' is - on the lane's worlds
       first, as a twin.
  B402 A WAY BEGINS FROM THE BODY, MEASURED FIRST. A way's reference is cut in at its nearest frame, and the
       body's pose is not that frame's. If N7's records show the ways with the larger first gap lost more often,
       the way's first 0.3 s are inertialised: the gap at the cut decays by the blends' cubic, so the servo's
       target starts where the joints are - PRMF's lerp from the measured joints, at the one moment it matters
       to us.
  B403 THE SPREADS THAT DECIDE V48, FROM RECORDS. Over one round's records of a trained tracker: the spread of
       the applied targets as absolute poses, and as steps from the body's own pose at the decision. Their ratio
       is what a step-from-the-body student gains in exactness, before any student is trained. With turn 8's
       gather.
FROM THE PROJECTION (Nov 30, night; section 2's last part, V50):
  B404 THE REVERTING CHANGE - THE LEAK THE DATA ITSELF HAS. A feature that stays within a spread reverts to its
       mean: its change over a decision is, on average, -(1 - rho) of its distance from it, and 1 - rho is half
       the square of its pace's share - 0.17 for an angular velocity, 0.08 for a velocity, 0.014 for a rotation,
       0.006 for a position. A fourth output on the same kernel: keep = rho, the output the change beyond that
       reversion, in the change's units. Its start is the best a model with no network can say, it asks the
       network to say none of the state, and its leak is the weakest of the four - so its gain, if any, is the
       smallest. Built only if the bench shows the leak helps and the exactness hurts.
  B405 POSITIONS THAT FOLLOW VELOCITIES. The most velocity-like model predicts the velocities alone and moves each
       body's position and axes by them - SuperTrack's own, set aside at D15 for a comparison that mixed the form
       with the training (the structured model one step at a time, the latent through its rollouts). The clean
       version inside the kit: the network's output for a position or an axis replaced by the step its own next
       velocities give, in the root's frame, as the imagined root is already moved (`lat_root_step`). Half the
       outputs gone, and no rollout in which a body's place and its velocity disagree. MEASURED FIRST (B406).
  B406 HOW FAR AN IMAGINED BODY DRIFTS FROM ITS OWN VELOCITIES. Over the policy's 20 imagined decisions, each
       body's position against the sum of its imagined velocities: a line in the log, in centimetres at the
       horizon. Centimetres - B405 is worth its kernels; millimetres - the network has learned the kinematics, and
       the form has nothing to add.
  B407 THE MODEL's ERROR BY DEPTH, TO THE POLICY's HORIZON. The model is trained on windows of 8 and the policy
       imagines 20. The loss at depths 1, 8 and 20 along recorded actions - a second, small window of 20, read at
       each judgement - is the curve every form of leak is supposed to bend, and no night has drawn it. With the
       bench's reading if the logs leave it open.
  B408 A PROJECTED STATE's FREE RISE. Where the network is unsure a projected state leans toward typical states -
       standing. Watched in the bench: the returns' probe's fallen starts in imagination against the physics - a
       policy that learned bodies rise by themselves comes back less, not more; and the imagined head's height
       from lying starts with a zero action, against the lived.
  B409 THE STUDENT's OUTPUT HAS THE SAME FAMILY. A command is to the student what a state is to the model: the
       PD target (keep 0), the step from the body (keep 1), PRMF's lerp (keep 5/6). V48's twin is the two ends;
       if B403's ratio is large, the middle - a target at the joints' own pace - is the third lane.
  B410 K FROM THE STATISTICS, FOR THE JUMP TOO. A jump of k decisions at each feature's own pace is the lerp
       k / K_i toward one projection: the heads of v5 shared a K of 6 by hand; at own pace the two heads share
       every feature's K with no number set. For J0, when the skip head is read from the normed form.
  B411 THE MARGIN FROM THE SCORES' OWN NOISE. The candidates that keep a way differ only by their exploration: the
       spread of their scores is the replan's own noise. A switch margin of two of its standard deviations is a
       test of significance, not a constant - wide where a body tumbles, narrow where it walks. Read from the way
       records' kept and varied rows first, then used.
  B412 A STUCK RETURN's OWN WAY OUT. A return that gives its planner up is not left as it is: the rule re-places
       its way at once - a fresh rise from the nearest lying frame, a walk turned toward home again - as the fleet's
       rule does every decision. One stuck again through its aftermath is a start the curriculum should draw more.
  B413 THE RECORD's SURPRISE. A way's promise against the gap its lookahead ended at - both now in the record - is
       the jump's target before there is a jump: the share of lookaheads that end within a metre of their promise,
       by kind and origin, a line a round. A kind whose ends wander from their promises is one the tracker cannot
       follow yet: a curriculum's signal, a way at a time (B320's curve, from the records).
  B414 THE COMMITMENT AS THE STUDENT's CONDITION. A committed way's code is constant over the way; the student
       taught under it, its noise holding the code from the way's start, keeps the mode as the plans kept it (B223,
       B362 on the student's side): the student's noise reads its way.
  B415 THE RULE's CODE AS THE FLOW's PRIOR. A flow that samples ways starts its noise at the rule's code and a
       spread: the rule's way is what most early choices are, and the planners' wins over it are the residual the
       flow has to learn.
  B416 A MIRRORED PAIR SCORES THE BODY's ASYMMETRY. Each wide pair is a way and its mirror image from one body; the
       pair's score difference says how far the pose favours one side. A free label: a small model of the body
       predicts the side to rise over before any lookahead - the wide draw's prior, more pairs on the favoured side.
  THE GET-UP FLOW (Dec 1, V51 - Simon's idea, its first questions):
  B417 THE PERTURBED POSE, MET HALFWAY. A body thrown to the floor lies as no take lies. Read raw as the flow's
       previous frame, it is off the data, and the flow's first frames are a guess. Instead: the database's nearest
       lying frame by the rule's own cost (W3's match), the flow rolled out from it, and the body's offset from it
       blended out over the get-up's first half second - the cut-and-blend a way already makes (B304).
  B418 THE PUSHED FALLS AS THE FLOW's MISSING STARTS. The lying poses the physics makes (B367) are where the flow
       will be asked to start. Each, paired with its nearest database frame's continuation, is a training example the
       takes do not hold: the flow learns to start from where bodies actually land, not only where actors lay down.
       BUILT (Dec 1, 23:26, Simon: "I like flow from simulated falls also. Proceed as you wish."), on limp falls for
       now (`lab.FallTakes`, 32 by default): each fall made a take on the takes' skeleton, the actors' risen lying
       frame nearest its last pose (the autoencoder's weighted distance over the whole pose), that actor's take from
       there to 1.5 s past the rise (8 s at most), and the fall CARRIED INTO it (`character_flow.carryIntoTake`: the
       rise's root turned about the vertical and moved onto the fall's, what still differs fading over 0.5 s by the
       cubic ease). Learned from the fall's last 0.5 s on, with its mirror image, its frames counting down to the rise;
       the probes read the actors' lying frames and standing head alone. The dry run's four falls: 2,040 frames.
  B419 THE GET-UP SAMPLED WHOLE, THEN CUT. A tracker reads its reference ahead; a get-up generated a second at a
       time leaves its tail unknown. At the fall, four seconds sampled on the host before the cut, written into the
       slot once - live refreshing is a later lever, not the first form.
  B420 THE KINEMATIC GET-UP PROBE, AT EVERY FLOW SAVE. A fixed set of lying poses - the get-ups' lying frames, both
       sides, and kept pushed falls - each rolled out eight times: the share that rises, the time to rise, the sides
       taken, the feet's slip. L5's kinematic bar, read as a curve over the flow's training, before any physics.
  B421 THE HELPER CHOOSES AMONG GET-UPS. Within the budget, a planner's candidates are a few sampled get-ups instead
       of coded clip ways - the flow's noise in place of the code; W4 as built scores them and lives the best. The
       helper and the flow meet without either growing.
  B422 THE HALVES' COUNT. Two halves whose return rates sit near one half are told 10 points apart, at two spreads,
       by about 200 returns a half: the spread of a difference of two such rates is the root of 0.5 / n. The round
       log's columns say when a night has that many of each kind; fewer, and the halves' line is read as a direction
       only.
  B423 THE RULED HALF AGAINST THE CONTROL. The control's returns have no way at all; the ruled half's have the
       rule's. Their difference is what the clip ways add by themselves, before any search - the first number the
       get-up flow has to beat (L5's bar against the rule).
  B424 THE RULE's WAY AS THE FLOW's FIRST REPLACEMENT. The rule chooses among a menu's frames; the live get-up
       (turn 12) replaces the menu's rise by a sampled one. Built where the rule begins a rise - one function's
       answer swapped - the halves then measure the flow's get-up against the clip's in the same run.
  THE PERTURBED STATE IN THE FLOW (Dec 1, morning - V52 and V53 built):
  B425 A RAGDOLL's LYING POSE IS NOT AN ACTOR's. A body thrown down lies limp and splayed where an actor lies ready to
       rise; its pose may be far from every lying frame the autoencoder saw, and its code poor. The gauge: the pose
       encoded and decoded again (`encodePoses`, `decodeRows`), its error in centimetres a joint (G1's measure),
       beside the takes' own frames' - read on the pushes' falls before any get-up is judged. If the gap is large:
       the autoencoder trained with simulated lying poses added as frames with no successor (codes, never flow
       pairs) - the flow learns nothing new, the code learns to hold them.
       THE GAUGE BUILT (Dec 1, morning): the start gap in both get-up probes, on limp falls (`geno.limpFall`) for
       now; the pushes' falls when the live get-up has them.
  B430 THE FALLS AS THE CODE's EXTRA FRAMES, CHEAPLY. A limp fall costs 240 CPU steps; a thousand falls are minutes.
       Their windows, prepared, are pose vectors the autoencoder can be shown beside the takes' (B425's remedy), with
       weights that keep the takes' fit (G1) where it was - and the flow's table never holds them, so its pairs stay
       the actors'. The first test of it: the fall probe's start gap before and after, the lying frames' unchanged.
       BUILT WITH B418 (Dec 1, 23:26): the falls are takes, so the autoencoder learns their frames and so does the
       flow - its pairs no longer the actors' alone, B418 asking for exactly that. The test stands: the fall probe's
       start gap with the falls against N7's without.
  B431 THE BAR's TAIL. The takes' median rise (6.1 s in the dry run) is one number for every fall; a fall face down
       and one on the back are different get-ups. Read the falls' rises against the takes' rises from lying frames
       whose pose is nearest each fall's (the take projection's nearest frame, already built for the branches) - a
       bar a fall, as the lying frames have.
       BUILT (Dec 1, 12:07, Simon: "C"): among the lying frames the actor rose from (`TakesGetUps.risen_rows`), the
       one nearest the fall's pose in the takes' leading axes (`TakeProjection.nearestAmong`), its reading the fall's
       bar. The dry run's eight falls got bars from 1.0 to 8.4 s where the median gave all of them 6.1.
  THE BAKED GET-UPS (Dec 1, V54 built):
  B432 AUDIT A GET-UP BEFORE IT IS A WAY. The phase already audits every rollout as a clip on Geno (H1's audit: the
       inverse kinematics' gap, joints past their range, flipping hinges, the feet by the judge's rule). A baked
       get-up the audit flags - skating feet, a joint past its range - would teach the tracker a way it cannot follow;
       keep only those within the minute's clips' own audit.
       BUILT (Dec 1, 12:07): `GetUpAudit` - the feet's slip while down, a joint's largest jump, the hinge-frames past
       their range a frame, each against the worst of the minute's clips and their mirror images times
       `getup_audit_slack` (2): 32.3 cm/s, 75.7 deg, none. The copy's gap is left out: the copy's rotations are exact,
       its gap is the takes' skeleton against Geno's bones (the untrained rollouts sit at 1.0 cm against the clips'
       0.58 for that reason alone). The refused are counted by measure and said; a dry run's audit is open, as its
       bar is, so that every step of the bake is taken.
  B433 THE RULE's CHOICES ARE A MEASURE. With `rise_from = both`, the share of rises the rule takes from the flow's
       get-ups, by the kind of start (the lane's fallen starts lie as the actor did; the pushes' falls as the physics
       left them), says how far the actor's lies are from the physics' - B425's gap, read by the rule itself. Logged
       per kind of start beside the returns by half.
       BUILT (Dec 1, 12:07): `PlannerWays.Taken.rises_by_start` - the planners' and the rule's alone, each kind of
       start's rises and the flow's among them (`isFlowRise`), on a line beside the returns by half. A device scene
       holds the cut get-up twice, the second past the trained clips as a flow's: told to rise by the flow's, the rule
       begins the lying character's rise on the second clip, on the twin and the device alike, and counts it the
       flow's; the planners live their best as with the motion's.
  B434 THE POOL FROM THE NIGHT's OWN FALLS. The limp falls are a stand-in; a night's pushed falls are the lies the
       tracker meets. Kept at their end (the window, B367), they are the next night's starts for the pool - REFRESHED,
       V42's second step, between nights and without slots.
  B435 THE FLOW-THEN-TRACK DRY RUN's MEMORY. On this 8 GB machine both flow-then-track recipes are killed in their
       first round, the sixth night's run 1 among them, which passed here on Nov 30. Measured: the flow phase ends at
       ~3 GB, the tracker's first round adds ~5; a run without a flow peaks at 5.8 GB. To find: what the flow phase
       keeps after it returns (its pipe's buffers are the learner's; the host's takes and networks are freed), and
       whether the tracker's first round grew since Nov 30. Until then a flow-then-track recipe's dry run is its flow
       phase and the tracker's dry run apart.
       THE SANDBOX's ALONE (Dec 1, 12:07): the sixth night's 01 - flow, then the tracker - passed its dry run on the
       night's machine to its round 9. The flow's rise on the device is checked by the ways scene instead (B433).
  THE SIXTH NIGHT's LESSON (Dec 1, V55 built):
  B436 THE QUEUE's WAIT ON WINDOWS. The night says the queue's stream wait did not return at its look's time: a
       trainer that truly hangs, saying nothing ever again, would never be ended, and the night would stand still.
       The queue's look must not hang on the trainer's output: read the streams on a thread of their own, or look at
       the run's status file's age beside them. Tested on Windows before it is relied on.
  B437 A PHASE THAT DIES KEEPS WHAT IT TRAINED. Each restart trained its flow again from nothing - two hours, four
       times. The networks are files (V41): written at each point of the quality curve, a start that finds them
       continues from them for the budget left, as a resumed tracker does.
       BUILT (Dec 1, 11:23, Simon: "C"): every `checkpoint_minutes` (20) of the flow's training, and at its end, both
       networks (`flow.znet`) and then the phase's minutes (`flow_resume.zon`, `lab.FlowResume`); a start that finds
       the record starts from its own file as from another run's - the autoencoder as written, the flow trained on
       for the hours left, the phase counted from that many minutes ago, the logs kept (`FlowLogFile`'s
       `keeps_written`). Only the rate's schedule and Adam's moments begin again. CHECKED on lavapipe at a dry run's
       sizes: a run ended by a kill right after its checkpoint at 0.28 minutes (the flow at update 660) started
       again on its folder - "the flow resumes from its own checkpoint", no autoencoder trained, the latent's fit the
       same 6.74 cm, the flow's log its 34 lines first then the new from 0.37 minutes, and the phase finished.
  B438 A REHEARSAL AS LONG AS THE LONGEST SILENCE. The dry runs passed in five minutes and could not show an hour's
       silence. A night's rehearsal (V46) that runs each recipe's first minutes cannot either: the queue should be
       checked against a trainer that stays silent past its limit, on the night's machine - a child that sleeps.
  B426 THE SNAP AT THE START. From a pose outside the data, the flow's first frames are pulled into it (the clip to
       the latent's bounds, the network's own pull): the decoded pose can jump in its first quarter second, and the
       tracker would chase the jump. Measured as the first 0.25 s's largest joint speed beside the takes'; eased, if
       it shows, by the reference blended from the body's own pose into the rollout over half a second - the cut's
       blend (W2's machinery) run from the body.
       MEASURED (Dec 1, 12:07): `character_flow.fastestJointSpeed` over `GetUpProbe.snap_seconds`, each rollout's in
       the get-up files and the median in their `all` line; the takes' own from every lying frame in the `takes`
       line. The dry run: the untrained flow's starts at 15 to 21 m/s, the takes' 0.94 m/s from their lying frames.
  B427 A KINEMATIC SCREEN BEFORE THE PHYSICS. Sampled get-ups cost no simulation: draw eight from the body's pose,
       keep the one whose start snaps least (B426) and whose rise is nearest the takes' median - the helper's
       cheapest form, outside the planning budget, before a planner lives any of them (B421).
  B428 "BEGAN STANDING" COMPARES THE CODES. The share of lying starts whose decoded first frame still lies is the
       latent's verdict on the floor: the sixth night's 01 (the autoencoder) against 02 (the PCA latent) read on it
       before any of their rollouts - the code that cannot hold a lying pose cannot start a get-up.
  B429 THE WINDOW's EDGE. A live body's frame is prepared at the filters' one-sided edge (the simulation bone over 61
       frames, smoothed to the present); the takes' frames were prepared centred. The probe can start from the takes'
       lying frames prepared at an edge - a window ending at each - and read whether the edge moves the get-ups; if
       it does, the takes' frames are given to the flow both ways in training.
       THE PROBE BUILT (Dec 1, 12:07): `startsAtLyingEdges`, `RunFile.flow_edge_getups` - the centred probe's rows,
       bars and noise, each start prepared from the 90 frames of its take ending at it (a mirror image's mirrored), so
       the two files differ by the preparation alone. Read on the first trained flow (N7).
  THE GET-UPS' NEXT MEASURES (Dec 1, 12:07):
  B439 THE RISES' RETURNS BY SOURCE. B433 counts the rises given; the measure is whether they come back. A
       commitment that remembers whether its rise is the flow's, and a return in the same episode counted by it: the
       returns per rise of each source, beside the halves'. With `rise_from = both` the two sources meet in one run,
       each where it is nearer the body - the within-run comparison a night of `flow` alone cannot give.
  B440 THE AUDIT's KEPT SHARE AS A KINEMATIC GRADE. The share of the falls' get-ups the audit keeps, by measure, needs
       no tracker: read at every flow save beside the get-up probe (B420), it grades the flow's get-ups as ways before
       a night spends hours tracking them.
  B441 THE SNAP SETS THE BLEND. Where a start snaps (B426), the reference blended from the body into the rollout
       lasts until the rollout's fastest joint falls under the takes' lying snap - a length read from the rollout
       itself, not a fixed half second; a start that does not snap needs none.
  B442 THE START GAP CHOOSES THE START. A fall whose start gap is large is better begun from its nearest take lie -
       found already for its bar (B431) - with the body's offset blended out (B417); one whose gap is small, from
       itself. The code's own error decides, fall by fall, which start the flow is given.
  THE GET-UP DATABASE (Dec 1, 12:45, turn 9 built):
  B443 THE BATCH's SHARES BY SOURCE. A database of thirty get-ups outweighs the minute several times: the flow's
       pairs become mostly get-ups, and the dance, the walk and the run get a smaller share of its updates. A batch
       drawn by source - the minute's pairs and the database's in fixed shares, as H5's half-and-half is drawn -
       keeps the minute's motion as well learned whatever the database's size.
  B444 THE ROLLOUTS' STARTS BY SOURCE. The phase's rollouts start at a row of the whole table; with a database they
       start mostly in get-ups. A run that tracks the flow's motion (01) starts them in the minute's ranges; the
       get-up probes already start from the database's lying frames.
  B445 A GET-UP's CUT FOUND, NOT WRITTEN. A get-up take's useful stretch is from a second before its first lying
       frame to a few seconds after its head is up - both read by the probe already (`lyingRows`, `readGetUp`). The
       recipe names the takes; the trainer cuts their get-ups itself, and a long take of walking with one fall in it
       gives the fall alone.
  B446 THE TAKES' OWN BAR, TAKE BY TAKE. The takes' rises (the probe's `takes` line) read by take: a take whose actor
       rises in 3 s and one who rolls for 10 hold the flow to different bars, and a flow that rises well from one
       take's lies and not another's says which get-ups the data lacks.
  THE SLOTS (Dec 1, 13:41, turn 11 built):
  B447 THE SLOT's TAIL WALKS HOME. A get-up written into a slot ends held at its last frame, and the rule then sends
       the risen character home from a still reference. The flow rolled on past the rise - toward home's root once
       it takes a query (H7), freely before - fills the slot's tail with the steps that follow a get-up, as an actor
       takes them.
  B448 SLOTS AS A POOL OF THE NIGHT's LIES. A slot whose character has risen holds a get-up from a lie the physics
       made. Read by the rule as the baked get-ups are (`WayMenu.flow_rises`), the slots become a menu that renews
       itself through the night - B434's pool within one run, before its ring has aged the slot out.
  B449 THE RING's SPAN SETS THE SLOTS' COUNT. A slot is busy for its get-up's seconds and then for the ring's span,
       until no record of it is left: the slots a run needs are its live get-ups a second times that sum. The ring's
       span in decisions is the learner's to say; a recipe asking for too few slots for its share of falls is told
       so at its start, the shortfall counted as the rule's rises.
  B450 EVERY LIE A FALLEN START's. The lane's fallen starts draw from ONE stretch - the longest lying run among the
       trained clips (`Fleet.findLyingFrames`, three numbers in the step's options) - so with the database tracked,
       every fallen start lies as one stretch of one take lies. A table of every lying frame of every trained clip in
       the host's window (beside the curriculum's bins), drawn uniformly or by the curriculum's failures, gives the
       fallen starts the database's whole spread of lies: on the back, the side, the face, a knee.
  B451 THE MINUTE's SHARE OF THE STARTS. The curriculum's bins are a frame each: with the database tracked, 87,000 of
       the 94,000 trained frames are get-ups, and the minute's dance, walk and run get a twelfth of the starts they
       had. If N7's judgements on the minute fall behind the sixth night's clips run, a share of the starts held for
       the judged clips and their mirror images (a recipe's `judged_start_share`) keeps them learned.
  B452 THE MODEL's TABLE BY THE FRAME. 986 numbers a frame - 500 of them the reference's bodies - is what holds the
       desktop trainer to 136,000 frames: an hour of motion capture with its mirror image is 432,000. The bodies are
       the coordinates' forward kinematics; read from the coordinates on the device where they are needed (one
       kinematic pass a reference, a few per world and decision), the table would hold three times the frames.
  B453 THE RULE's RISE SEARCH ON A DATABASE. `bestRise` scans every lying frame of every rise clip - tens of thousands
       with the database. It is asked once a fall, so the scan is small beside a round; if a round's host time shows
       it, a grid over the root's height and tilt (the cost's two terms that need no feet) cuts the scan to a cell.
  B454 A TAKE's STILL ENDS FOUND, NOT MEASURED. The night's cuts were measured by hand (each take's binding pose at its
       two ends, 130 to 240 frames). The joints' speeds find them as the snap measure does (`fastestJointSpeed`): a
       take's cut could be `.still_ends = true`, its first and last moving frames read from the file.
  B455 FRESH GET-UPS FOR A FLOW READ FROM A FILE. Run 2 of N7 bakes run 1's get-ups again under the same seeds - the
       same ways, by design, so that the comparison is the source alone. A run that wants more of the flow's lies
       (B434's pool) bakes under a seed of its own, or from more falls than its rollouts (the falls' count its own).
  B456 THE DATABASE's COPY AGAINST THE MINUTE's BAKE. The minute's get-up was baked from a trimmed file (fingers
       stripped, five decimals); the database copies the whole take (fingers kept, six decimals). The same frames
       through both ways - fallAndGetUp2_subject2's 240 to 1,320 - should give the same clip to the files' rounding:
       a test where the whole take is at hand (the night's machine, or a cut of it kept small in the repository).
  B457 THE LIVE GET-UP BEGINS FROM A STILL LIE. The flow's frame of a body is its recent past (`flowPoseOfRagdoll`:
       the simulation bone smoothed over a window, velocities from differences), and the device keeps no world's
       past. A body lying still needs none: its present pose held over the window is its past, the edge probe's
       start (B429). So a live get-up is asked for a body DOWN and still - its root and head slower than a bar -
       and a falling body waits until it lies; a body that never stills (rolling, sliding) is the rule's. The cost:
       a get-up never begins mid-fall. A device ring of each world's last half second of coordinates lifts it.
  B458 THE SLOTS' DEMAND. A slot is busy for its get-up and then the ring's span (B449: 20 s at 600 decisions a
       character), 25 s or so; the fallen starts alone are tens a second of simulated time at 1,024 characters. All
       of them live would take hundreds of slots - beyond the model's table (B452). So the live get-ups serve a
       share of the falls, and the rule's rises the rest: the run holds its own control, its returns told by source
       (B439). Sixty-four slots of 8 s are 30,720 frames: N8 trims elsewhere (the database's mirror images, or its
       takes' tracked share) to hold them.
  B459 A GENERATION PER SLOT, NOT AGING. The ring's records keep table rows; a slot rewritten under old records
       gives them another reference. If each record kept its slot's generation and the gather dropped one whose slot
       was rewritten since, a slot would be busy for its get-up alone - about five times the live share for the
       same slots. A table of generations in the learner's buffers and one compare in the gather.
  B460 THE POOL BEFORE THE LIVE. If the loop's latency or its slots fall short, the same pieces give B448's pool:
       every few minutes, get-ups sampled from the latest still lies, written into idle slots, which the rule rises
       by as it rises by the baked get-ups (`WayMenu.flow_rises`) - the night's own lies, no fall waiting on the
       flow. The books, the sampling and the writing are the same; only the trigger differs.
  B461 A BINARY ONLY WHEN IT RUNS. Most of a trainer build is code generation (four minutes); its compile errors are
       found by analysis alone. A check step per turn, the binary only where something runs it.
  B462 THE RISE CONDITION: A COUNTDOWN, NOT A FIXED HORIZON (Simon, Dec 1, 17:46). The unconditioned flow continues a
       lie as the database continues it - lying on, rolling, crawling, rising - at the takes' pace and with fresh
       noise every frame, so from a still lie it may hesitate for seconds or never rise in a get-up's length. So the
       flow is given a goal beside its previous frame: THE SECONDS UNTIL ITS HEAD IS UP AND STAYS UP. Per frame of
       the takes: tau, the time to the first frame from it whose head is at least the risen share of the standing
       head and stays so for a second, over a cap (4 s), and a mask - (tau / cap, 1) where that rise comes within the
       cap; (0, 1) on a frame already up that stays up a second; (0, 0), no goal, where no steady rise comes within
       the cap or within the frame's range. A frame up whose head drops within the second - a stumble, a fall
       beginning - counts down to its next steady rise. A fifth of the training rows lose their goal (0, 0):
       one network both conditioned and not (classifier-free), the minute's free branching kept. A rollout asked to
       rise counts its goal down from tau0 - the seconds its nearest lie in the takes took to rise (the per-fall bar,
       `TakeProjection.nearestAmong`), or a recipe's - by a frame's time each frame, then holds (0, 1): be up then,
       and stay up. WHY NOT "THE HEAD UP ONE SECOND FROM NOW": from a flat lie the takes seldom have the head up a
       second later - the rises from their lying frames took 1.0 to 8.4 s (the dry run's per-fall bars, B431), the
       shortest from frames already pushing up - so a fixed horizon asks for motion the data lacks,
       which a flow answers by ignoring the goal or by snapping; the countdown asks for the lie's own pace, and can
       be shortened where a fall must be quick. It is LaFAN1's own device turned around: Harvey et al.'s in-betweening
       conditions on the time to arrival at a keyframe; here, the time to the rise. THE NETWORK: two inputs more,
       [z_bar | previous frame | goal | t]; the training rows read a table of goals a frame (`flow_reference_rows`),
       the sampling rows a countdown from each rollout's tau0 and the frame's index (`flow_sample_begin`). LATER:
       classifier-free guidance - V = V_none + w (V_goal - V_none), two evaluations a step - as a recipe's dial.
  B463 BEST OF K, NO TRAINING. Before the condition is trained, or beside it: K get-ups sampled from one still lie
       side by side (different noise), the one that rises soonest within the audit's bars kept - selection as
       guidance. It costs K rollouts a fall and works only as well as the flow rises at all, which N7's probes say.
  B464 THE CONDITION's WARM START. The conditioned network is the unconditioned one with two input columns more;
       with those columns' weights at zero it computes exactly what the file's flow computes. So an unconditioned
       flow file (N7's) loads into it, and fine-tuning teaches the condition without training the flow again from
       nothing: N8's flow is N7's plus an hour or two.
  B465 THE GOAL's SHARE OF THE BATCH. The takes' frames split three ways (counting down, up, none): with the database,
       most frames are up or lying long, and the countdown's frames - the ones that teach a rise when asked - may be
       a small share. If the asked probes rise no better than the free, the batch's pairs drawn with the countdown's
       frames weighted up (a share of each batch from them) is the first lever, before guidance.
  B466 THE GOAL AS A DIAL OF URGENCY. The countdown's start is the caller's: the bar's rise asks for the takes' pace,
       a shorter one for a hurry. A live get-up under a pushing reference (a character down while its reference
       walks on) asks for less; one in the open asks for the bar's. The asked probes' rise against the seconds asked
       says how far the dial turns before the flow snaps.
  B467 A GOAL FOR THE OTHER WAYS. The same device - a countdown with a mask beside the previous frame - conditions on
       any event the takes mark: the time to the feet's next contact (a step), to a heading reached (a turn), to the
       root at a place (H7's query). The rise is the first; the condition's table and countdown are the same for all.
  B468 THE TRIAL AS THE LIVE FLOW's GATE. The sampler's trial at the tracker's start (`tryOnTheTakes`) reads how many
       of the takes' own lies rise when asked. Below half, the live loop is not trusted: the run keeps the rule's
       rises (B439), says why, and the round log counts nothing as live. A flow that cannot raise the takes' own lies
       will not raise a simulated body's.
  B469 BEST OF K UNDER THE WORLD MODEL. The sampler's batch is 64 side by side and a round's falls are few: each fall
       given K candidates under different noise, and the tracker's world model - on the same pipe now - rolls the
       policy against each candidate's first second; the one with the smallest predicted deviation is written into
       the slot. The planners' idea at the size of one choice, with no search: the flow proposes, the model disposes.
  B470 THE TAKES' COUNTDOWN AS A POTENTIAL. The goals' table is a label on every frame of the takes: the seconds to
       rise. A small network from a pose to those seconds, trained beside the flow on the same rows, read on a fallen
       body (through the copy into the flow's space), is a potential for the get-up where the ways' gap has none: the
       return's shaping (`ReturnPotential`) and a termination's test (a body whose seconds to rise grow for a second
       is not getting up).
  B471 THE STUCK LIVE GET-UP. A body still down once its get-up has played out holds its slot under a standing
       reference while the rule keeps the rise (it keeps any rise while the body is down). Past the get-up's seconds
       and a grace, such a character is offered a new live get-up from where it lies now, its old slot aging: a retry
       from the new lie - the planners' stuck return, given to the rule's rises.
  B472 THE PAST AT THE DECISIONS' RATE. The stillness is there because the device keeps no world's past. The flow's
       frames are a thirtieth of a second apart, a decision's length: a ring of each character's last 90 decisions of
       coordinates (1,024 characters x 90 x ~50 floats, 18 MB), written by one kernel at each decision, gives a falling
       body's true past - a live get-up begun mid-fall, prepared as the takes are at the window's edge.
  B473 THE START GAP AS A BAR. A live get-up's first frame is the body's pose through the flow's code and the copy;
       its distance from the body's own bodies, measured when it is baked, says how far the reference starts from
       where the character lies. Counted in the totals, and a bar (the takes' median start gap times a slack) above
       which the get-up is refused like one the audit refuses.
  B474 THE CONTROL INSIDE THE NIGHT. With `serve_share = 0.5`, one run answers whether live get-ups bring more back
       than the rule's rises - the same tracker, the same hour, the same falls drawn alike - by the rises' counts by
       origin. N8's other two runs are then free for what one run cannot hold: the tracker from N7's file against one
       from nothing, and the flow's warm start against N7's flow as it is.
  B475 THE RISES BY THE LIE. A fallen start lies as an actor lay, and the motion capture's rises fit it; a push's fall
       lies however the physics left it, where a live get-up should help most. The rises' counts kept by origin and by
       the episode's kind of start (`StartKind`) tell the two apart - a second index on the same books.
  B476 HOW SOON EACH RISE BRINGS BACK. The device reports each return's length in decisions; summed by the origin
       of the rise it closes, it gives each kind's mean time to come back - a live get-up asked to rise in the takes'
       time should return as fast as the motion capture's, or the tracker is following it late.
  B477 THE BAKED GET-UPS' TRUE LENGTH. `--layout` stands each baked get-up in as long as a rollout (20 s, 600
       frames); a baked one is cut at its rise and the hold, a few seconds. A cap on a baked get-up's length (the
       recipe's, the rollout cut there) makes the layout honest and lets the baked and the live share a night's
       table: 24 of 8 s take 5,800 frames where the stand-ins take 14,400.
  B478 A DRY RUN THAT AGES ITS SLOTS. A dry run's 9 rounds are 90 decisions; a slot ages for the ring's span (600),
       so no slot is freed and the books' aging is never taken. A dry run's ring of a few rounds' decisions would
       take the free-live-aging-free circle whole.
  B479 THE LIVE GET-UPS AND THE RETURN LANE's HALVES. A live world is no planner's now, as a ruled half's return is
       no planner's (`ReturnGroup`). The comparison by origin is cleanest within one half: the served share drawn
       inside the ruled half, the planned half the planners' with the rule's rises - three arms in one run.
THE PRODUCTS (Dec 1, 22:06 - B340's f32 half built):
  B480 THE PRODUCTS' MILLISECONDS IN THE LOG. A night says a flow update's time and a round's phases; nothing says
       what the products themselves take. The trainer's start check already runs them: timed there at the run's own
       widest shapes (a flow layer's 2,048 x 1,683 x 1,024, the world model's), a line says each product's TFLOPS - the
       number every change to them is read by, on the machine that matters, in the run's first minute.
  B481 THE KERNEL RACED AT THE START. Two forms of a product - a layout, a block size, f16 on tensor cores beside f32
       - each timed on the run's own shapes at its start, and the faster kept for the night, the slower never risked:
       a change to the products costs nothing where it does not pay. With B480's timing, one more loop.
  B482 THE WEIGHTS' GRADIENT SPLIT ALONG THE BATCH. Its inner index is the batch: a flow layer's 1,684 x 1,024
       gradient is 432 blocks, a wave and a tenth of the 5070's 48 processors - the last tenth runs nearly alone. The
       batch's 2,048 rows cut in halves, each half's sums into its own buffer and the two added: twice the blocks, the
       tail a twentieth. The sums' order changes (the twin's would too): a deviation of rounding, not of arithmetic.
  B483 THE SKIP INPUTS MULTIPLIED ONCE. SkipCatMLP's ten layers each read the network's input (659 columns of 1,683)
       beside the hidden one, copied into a joined row a layer (`copyColumns`). The input's ten products are one
       product of 2,048 x 659 by 659 x 10,240 - the same sums, ten copies of the joined row gone - and their gradient to
       the input one product too.
  B484 BLOCKS OF 128 x 64. Each lane's 8 x 8 sums make 32 multiply-adds a number read from the device; 16 x 8 make 43
       and halve the slabs' copies a product - at 128 registers of sums a lane, which a driver holds where it can. A
       form for B481's race, not a replacement.
  B485 THE F16 SLAB's OWN SCALE. Where the tensor-core half runs: each slab's largest number brings it to 2^14 by a
       power of two before the halves are made, and the accumulator is multiplied by the ratio of the old scale to the
       new between steps - exact in f32 - so a gradient of 1e-6 a number keeps its eleven bits where f16 alone would
       keep none.
THE FLOW's DATA (Dec 1, 23:26 - the random speeds and the falls carried into rises built):
  B486 THE SPEED AS THE FLOW's CONDITION. The flow now sees speeds from 0.8 to 1.2 but cannot be asked for one. A
       speed input beside the rise goal, dropped as the goal is, would let a tracker's clip played at 1.15 ask its
       live get-up for the same pace - and a planner ask for a quicker rise without a shorter countdown.
  B487 THE TRACKER's OWN FALLS AS NEXT NIGHT's FALL TAKES. The limp falls lie as ragdolls; a tracked character that
       fails falls braced, an arm out. The live get-ups already read those bodies back (`flowPoseOfRagdoll`): kept as
       windows in the run's folder, they are the next night's fall takes - each night's flow learns the lies the last
       night's tracker ended in.
  B488 THE FADE BY THE GAP. Half a second carries a lie far from the actor's too fast (limbs whipped across) and a near
       one too slowly. The fade's length from the largest joint turn still to make - a fixed angular speed, say 3 rad/s,
       within 0.3 to 1.2 s - so every carried join moves at a body's pace.
  B489 THE NEAREST RISE BY ITS PACE AS WELL. Two lying frames nearly as near a fall's lie may rise in 3 s and in 8. Of
       the k nearest, the quickest riser: the falls teach the brisk get-up from each lie, and the probe's bar for a fall
       is the same frame's (B431).
  B490 THE TUMBLE KEPT UNDER ITS OWN GOAL. Only the fall's last half second is learned; the tumble before it is real
       physics. Learned with a "falling" mark in the goal (a third number, none for every take frame), the flow could
       be asked to fall - the tracker's fallen starts (`fallen_starts`) drawn from the flow, varied without a ragdoll.
  B491 THE FALLS' OWN WIDER SPEEDS. A spread of 0.1 matches the tracker's clips; a rise from a shove may want the
       actor's motion faster than captured. A second spread for the fall takes' pairs alone (0.2: speeds to 1.4) - the
       pair's take is known when it is drawn.
  B492 THE SPEED's DRAW BY THE BATCH's STRATA. Each pair's speed independent: some batches lean slow. Drawn in
       strata - the batch's pairs sorted into the speed's quantiles, one draw within each - every batch holds the whole
       range, the gradient's noise from the speed gone.
THE FLOW's PRECONDITIONING (Dec 2, 06:34 - Holden's "Flow Matching, Normalization, and Custom Losses", Nov 11, read
against ours: its main recipe is already ours, the reference being his; these are its appendix's two extras):
  B493 THE PATH's INPUT AT ONE SIZE (the post's c-bar, Karras's c_in). With noise and data both of the spread's size,
       z_bar = (1 - t) z~ + t z has a deviation of spread x sqrt(t^2 + (1 - t)^2): 71% of it at t = 0.5. Multiplied by
       1 / sqrt(t^2 + (1 - t)^2) in the training rows and the sampler, the network's path input keeps one size at every
       t. One multiply in each; an ablation beside the falls and the speeds. BUILT (Dec 2, 07:15): `zn_mlp.flowPathScale`,
       `KinematicFlowSettings.path_scaling` (on).
  B494 A SKIP FOR A NEXT-FRAME FLOW. The post's residual velocity, c_pre z_bar with c_pre = (2t - 1) / (t^2 + (1 -
       t)^2), is the best guess of the velocity from z_bar alone when the data is spread as the noise is (the residual
       left then has a deviation of spread x c-bar). A next frame is pinned by its previous one far more tightly: the
       skip that fits a Gaussian around the previous frame, with the frames' change spread per number, points from
       z_bar toward z_prev - E[z_next | z_bar, z_prev] - z_bar over 1 - t, held finite near t = 1 - and the network
       learns what is left at that size. Derived and checked on the walk before any night: the flow's early loss and
       its rollouts' drift.
THE FLOW IN CHUNKS (Dec 2, 06:52, Simon: "Do you think it might be a good idea to generate chunks of maybe 3 or 6 or
10 frames from the flow?"):
  B495 CHUNKS OF FRAMES, ONE SAMPLE EACH. The flow makes C frames at once from the frame before them and the goal:
       its path over C x 256 numbers, the target each frame's straight velocity, the loss each frame's L2 plus the
       post's delta term - the change of the error from frame to frame (L2-like, so allowed). PRMF's kinematic flow
       makes short chunks already; Control Operators' makes one frame. Fewer hand-overs (C fewer places for a
       rollout's errors to compound, or its modes to swap), frames made together (no independent noise from one frame
       to the next), and a sample's four Euler steps bought once for C frames. The skip network reads its whole input
       at every layer, so a row costs about 1.4x at C = 3, 2.1x at 6 and 3.2x at 10, and a frame sampled costs 1 / 2.1,
       1 / 2.8, 1 / 3.1 of today's. Training at the same cost: batch_rows halved at C = 6, three times the frames an
       update. The windows of C + 1 frames (the random speeds at k s, k = 1 .. C; the falls as they are), the goal the
       chunk's first frame's, the sampler writing C frames and the rollout advancing C. `chunk_frames` = 1 is the
       reference. C = 6 first (0.1 s); 3 changes little; 10 if 6 helps. Checked on the walk (its rollouts' drift and
       jitter, the second difference of the latents), then a night: 1 against 6 at equal hours. BUILT (Dec 2, 07:15):
       `KinematicFlowSettings.chunk_frames` (6), `ExampleWindows`, `flow_chunk_delta_gradient`; 32.2 million weights at
       the reference's width (its 1,795 inputs read by every layer), the night's parameter buffers enlarged for it.
  B496 THE CHUNK's SEAM. A chunk begins from the last frame of the one before, its velocity in the latent; if seams
       show, overlap - make 6, keep 3 (still 1.4x cheaper a frame than today) - and draw each chunk's noise from the
       one before's (PRMF's Ornstein-Uhlenbeck noise, 0.92 a replan), so a rollout does not hop between modes at seams.
  B497 A CHUNK's OWN LATENT. The autoencoder made temporal: C frames in, one latent out, the decoder making the C
       frames smooth by construction - the flow then makes one latent a chunk, 256 numbers where B495 makes C x 256.
       Larger change: after B495 says whether chunks help at all. PROMOTED AND BUILT (Dec 2, 09:56, Simon: "We may
       want to autoencode the full chunk in a small dimension code, maybe 128?"), in the conditional form the
       seventh night asked for: the decoder given the frame before beside the code, each frame its change from it -
       `ChunkAutoencoder`, `ChunkCodeFlow`, 128 for 8 frames by default; the trainer's phase is T2 (section 11).
  B498 THE FLOW's PROJECTION, A THIRD A FRAME (Dec 2, 07:00, Simon: "kinematic frames could be encoded with the 3
       frame prediction idea, 1/3 lerping current state with the projection output of the flow. That would
       automatically smooth out chunks boundaries and be globally smoother and maybe easier to learn"). The world
       model's projected state (section 2's family) on the kinematic flow, in its exact form: the flow says P, trained
       on P = z + 3 (z_next - z) - z the clean frame before - and each frame steps z' = z + (P - z) / 3. On the data
       the step is the next frame exactly. What the flow gets wrong afresh each frame enters at a third and fades by
       two thirds a frame: their size about half, their frame-to-frame jitter about a quarter. The motion is three times
       the larger share of what the network says, where today the frame it must copy is nearly all of it. A seam - a
       chunk's first frame, a mode taken - enters at a third and eases over about three frames; corrections toward the
       data take as long. Unlike the world model's (where the change was already in its own units and K cancelled),
       here the output is in the frame's units, so the 3 changes the error's weight. Costs nothing: the training
       target and the sampler's step (the clip on z', not on P); `projection_frames` (1 the reference); with chunks,
       each frame's P from the frame before it, stepped in order. NOT THE LITERAL READING - a third of the way to the
       frame three ahead: exact only on a straight line, it cuts every curve's corner, the step's size on a swing
       |2/3 + e^(3iw) / 3| of the motion's - a swing at 1 Hz losing 1% a frame (half its size a second), at 3 Hz 10%
       - unless the flow keeps putting it back: a damper in the loop. Checked on the walk (drift, jitter, the loss),
       then N8's flows at 1 and 3. BUILT (Dec 2, 07:15), reading 2 (Simon: "which is what i think we should do and we
       are already doing with action filter and world model"): `KinematicFlowSettings.projection_frames` (3),
       `zn_mlp.flowProjection`, the sampler's end stepping each frame in order.
  B499 EACH KIND's PACE ON THE FLOW. One K for every number is the world model's lesson again (section 2's table):
       at 60 frames a second a kind's spread over its frame's change is about twice the table's - angular velocities
       about 3, positions about 18. K per kind, from the takes' own ratio - one vector beside the spreads.
THE FLOW's FORM, AFTER BUILDING IT (Dec 2, 07:15):
  B500 THE SKIPS CARRY THE CONDITION, THE FIRST LAYER THE CHUNK. At C = 6 two thirds of the flow's 32.2 million
       weights are its input's columns read again by every layer - 1,795 of them, 1,536 the chunk's points. The
       reference's ablation of the skips (noisier, less stable rollouts) says the layers need the condition near; the
       path's points may not need it at every layer. Each later layer and the output reading [LN(h) | z_prev | g | t]
       alone, the first layer the whole input: 15.7 million weights, a row's cost back near the reference's. Only if C = 6's cost shows in N8's updates an hour; an
       ablation, never a default, without the rollouts' measures beside the full skips'.
  B501 A SAMPLER's WEIGHTS ALONE. A network sampled beside the learner (the live get-ups) holds its index range in all
       five parameter buffers, four of them never touched: 129 million floats idle for the chunked flow. Its weights in
       a region of their own (acts, or a sixth binding) would give the learner's networks the room back - and the
       night's gradients their old length.
  B502 TWO EULER STEPS AT K = 3. A third of the projection's error reaches the frame: the sample's own integration
       error is cut as the network's is. Two steps where the reference takes four, half the sampling's cost - checked
       on the walk's rollouts (jitter, drift) against four, before any night.
  B503 THE DELTA TERM's WEIGHT. Holden's weight is 1 beside the frames' term; at K = 3 the frames' own error already
       fades. An ablation at 0 (the chunk's jitter, the seams' second difference) says whether it earns its gradient.
FROM THE SEVENTH NIGHT (Dec 2, 08:55, section 4's reading):
  B504 THE BUFFERS CLEARED BETWEEN THE PHASES. After the flow's phase every buffer the learner will use filled with
       zeros (one fill a buffer on the device), and the statistics block zeroed at the learner's start: a run with a
       flow phase starts its tracker as a fresh process does. Checked by the next repeat pair: the world model's 20%
       gap between 01 and 03 gone, or noise after all. BUILT (Dec 2, 10:45): `kit_mlp.clearBuffers` before every
       learner (the kernel check, the flow's phase and the kept flow all write the pipe before it), the statistics'
       block zeroed in the learner's init.
THE CHUNK CODE, AFTER BUILDING IT (Dec 2, 10:45):
  B514 THE DECODER TRAINED ON A NOISED FRAME BEFORE. The decoder is given a rollout's own last frame, a little off
       the data after a few chunks. Train it with x_0 noised as the flow's condition is (sigma 0.5 a spread, a share
       a row) and the chunk rebuilt toward the data's frames from there: the decoder learns to pull a drifted frame
       back - the reference's stand-in for scheduled sampling, on the decoder.
  B515 DART's SCHEDULED TRAINING. Past a share of the updates, a batch's frame before is the model's own: its chunk
       rolled out from the data's x_0, the last decoded frame the next window's x_0 - the flow and the decoder trained
       on what they will be fed. DART's ablation: without it, its rollouts drift.
  B516 THE CODE AS THE TRACKER's LOOKAHEAD. A reference's next 8 frames in 128 numbers: the world model and the policy
       read the next chunk's code beside the next frame, a compact goal reaching 0.13 s ahead at no cost in width.
  B517 OVERLAPPING CHUNKS. Decode 8, keep the first 4 and draw again from the fourth: a goal changed mid-chunk heard
       twice as soon, a seam eased by the code's overlap (B496 in the code's form).
  B518 THE AUTOENCODER ON PERTURBED POSES. The chunk code carries x_0 exactly, but its decoder has seen only takes'
       poses: windows whose frame before is a simulated body's (the falls' frames, the pushed clips on Geno read
       back) teach it the chunks that follow poses near, not of, the takes (B513 for the chunk code).
  B519 A VARIATIONAL CODE. DART's code is a VAE's with a KL of 1e-6: a code space without holes between the takes. The
       reference's L1 of 0.01 against it, read by the flow's loss and its rollouts' jitter.
  B520 THE DECODED FRAMES CLIPPED (Dec 2, 10:53, the review). The frame flow clips every frame into the takes' range;
       the chunk code clips only its code, so a decoded pose that drifts past the takes' range is pulled back by
       nothing but the decoder. Clipped in `chunk_decode_frames` number by number - if a minute's rollout shows the
       drift: the hips' height and the joints' ranges over the rollout, first.
  B521 THE SEAM's OWN WEIGHT. The seam's change (ec_1, from x_0) weighs as every change in a chunk; the seams are
       where rollouts hand over. Its second difference measured at the seams against inside the chunks on the
       walk's rollouts; a weight of its own only if the seams stand out.
  B522 THE TWO FLOWS' TRIAL, AFTER N8. T3's trial left out: N8's 02 names its file. Once 01 and 04 are read, a run
       may keep both files and take the one whose get-ups from simulated falls' lies rise more and pass the audit
       more - or, if the chunk code wins every probe, drop the frame latent beside the tracker altogether.
  B523 THE SLOTS' THROUGHPUT. A slot stays busy for the replay's span after its get-up (600 decisions, 20 s): 64
       slots serve about 2.3 get-ups a second, against some 25 fallen starts a second at a quarter of 1,024
       characters' 10 s episodes. A slot of two banks - its character reads one while the other ages - or a record
       that keeps its reference's numbers rather than its rows would free a slot as its character leaves it: three
       times the get-ups at the same tables. N8's round log first: its live get-ups "waited" against "given".
       MEASURED (Dec 2, 22:40) - NO BANKS: a bank holds its clip for its play and the ring's span as a slot does, so two
       banks of 32 serve what 64 slots serve; the get-ups a second are the tables' slot-seconds over (play + span).
       The tables at N8's sizes (`--layout` of 02 on the night-size trainer): the simulator's `model_f` at 122.6 of
       134.2 million numbers (91%) - its clips 124,380 frames, about 986 numbers each: the database tracked 86,396 of
       them, the 64 slots 30,720 (8 s at 60 frames a second) - the learner's activations at 441.5 of 469.8 million
       (94%), the ring at 89%. A record keeping its reference's numbers would need the ring about twice its size. The
       levers are the recipe's: shorter slots - the rule leaves a rise once the head is up, so a get-up's frames past
       its rise are rarely played: 96 slots of 5.5 s hold the tables' room of 64 of 8 s, half as many get-ups again -
       and the database tracked or not: its 86,396 frames are 180 slots of 8 s (B535).
  B524 THE SANDBOX's MEMORY. Every live dry run since the f32 blocked products (B340's half) is killed at its first
       round on lavapipe, where tracking alone peaks at 5.7 GB in spikes of about 2 GB; the live get-ups whole in a
       dry run passed the evening before. On lavapipe the device's memory is the process's and each pipeline is
       compiled by LLVM at its creation: the resident memory read around each pipeline's creation, and around each
       of the first round's steps, says whether a compile is the spike - and a dry run that makes its pipelines
       before the first round, or the sandbox at one thread, keeps it under 8 GB. FOUND (Dec 2, 17:40): the growth is
       in the C library's heap; one lavapipe thread changes nothing; under `ulimit -v 7000000` the live dry run
       finishes whole - the sandbox's way to dry-run a live recipe until the cause is known.
  B525 THE BODY's OWN RISE AS A TAKE. H5 refits the flow on the references the physics chose; a live get-up that
       brought its body back offers more: the body's own motion while it played it - from a lie the tracker really
       falls into, to standing, every frame physical by construction. Read into the flow's space as a simulated
       fall is (`geno.flowPoseOfRagdoll`, its window held), it is a take no actor gave: the lies of the body's own
       distribution - the seventh night's gap - and a rise it can do. Kept beside the reference it followed and the
       reference's noise (paired, B291), both halves of H5 at once; the database the anchor. The loop compounds: a
       better flow, more get-ups followed, more rises kept. Its guard: a kept rise is audited as a take (slip, jumps,
       ranges), and the database stays half of every batch, so the flow cannot drift to the tracker's habits alone.
       ITS RECORDING BUILT (Dec 2, 21:40): kept as a take of the flow's skeleton, a BVH beside the chosen get-up
       (`chosen_rise_N.bvh`) - read into the flow's space when the refit reads it, as every take is (prepared over
       its own frames), rather than at the recording. Its audit and the refit: P2's third block.
  B528 THE DECISION's READ, CUT TO THE COUNTERS. Every decision read back the whole integer arena - `world_u` to its
       used end, 10.2 million integers at N8's sizes (1,152 worlds), 40.8 MB - and every replan's stands the same; the
       host reads 28 counters a world, 129,024 integers, the arena's tail from `world_clip` on. N7's `time.csv`, a
       typical row: the books' wait 670 ms against the physics' 499 ms of GPU work (resets, judgement and acting 46
       ms more); the replans' wait 276 ms against 193 ms of GPU. About 210 ms of a 2,202 ms row - nearly a tenth of
       the training's wall time - is the transfers. BUILT (Dec 2, 21:40): `WorldIntegersLayout.countersFirst`,
       `Sim.requestCounters` / `collectCounters` for the decision's books, the call's last and the way stands; the
       arena's head left zero. Checked: every count of the trainer-on-the-device checks against the flags (read whole
       by the check), the ways' checks, the planners'. N8's trainer reads 41 MB a decision; N9's, half a megabyte.
       THE SAME ROWS SAY WHERE THE GPU's TIME GOES: the world model's update 799 ms (42%), the physics 499 (27%), the
       policy's update 346 (18%), the replans' lookaheads 193 (10%) - P6's bf16 products on the two updates are the
       lever, if N8's rows agree.
  B529 THE RISE's PAST. The recording begins at the get-up's first decision; the database's get-ups begin before the
       fall. Recording every character's last two seconds (a ring on the host, 160 kB a decision now that the counters
       are small) would let a kept rise begin with its fall and its lie settling - the lie's own approach, which the
       flow's start is read from. The ring also gives a live start its true past: the window a start's pose is
       prepared over is now the present held (a still body's past), where it could be the body's own frames.
       BUILT (Dec 3, 15:20): every character recorded each decision (`PoseRecording` names every world) and pushed on
       a host ring (`PoseRing`, the longer of `past_seconds` - 2 s - and the start window's reach); a slot's rise
       begun with its body's last `past_seconds`, within its episode (`WayStand.episode_decisions`, the device's
       `episode_steps`); a live start's window filled from the ring (`fillStartWindow`). FOUND: two clocks - the
       decisions a thirtieth of a second, the flow's frames (the takes', the minute's) a sixtieth. A window built from
       whole decisions never applied (the present held as before), and a kept rise at the decisions' clock would have
       been refused as a way. The window reads a frame between two decisions between their poses
       (`robot.interpolatePose`); the rise stays as recorded, a pose a decision, and its readers read it at the takes'
       clock (`character_flow.resampleTake`, as the refit already did).
  B530 THE KEPT RISES AS WAYS. A body's own rise is a reference its tracker has already followed whole: baked as a
       way (as the flow's get-ups are, `FlowReference.getup_ways`), it begins at a real lie and asks only what the
       body did. Self-imitation (Oh et al., ICML 2018: replaying a policy's own best returns) at the level of
       references - the get-up database grown from the tracker's successes, the rule's mocap rise its fallback.
       BUILT (Dec 3, 15:20): `task.kept_rises` (`lab.KeptRises`: an earlier run's folder of chosen get-ups, the newest
       `most` rises, at most 64; refused without the planners' ways); copied onto Geno as database takes, mirrored
       with the motion's, rested, labelled "kept rise N", laid past the trained clips (`RunClips.keptRiseIndices`);
       the rule's rise searches them beside the motion capture (`WayMenu.kept_rises`, `bestRise`, a tie the motion
       capture's); their own origin (`RiseOrigin.kept`; the round log's `kept_rises`, `kept_rises_replaced`,
       `kept_rise_returns`; the report's kept column). A dry run reads its source run's dry twin, or none.
  B531 THE PAIR's GAP. Each chosen pair - the get-up given, the rise the body made of it - measures where the tracker
       left the flow's proposal: by joint and by phase (lying, kneeling, rising, standing). Summed over a night's
       pairs, a map of what the tracker cannot follow - the flow's refit could weight those frames, or the tracker's
       curriculum could start there.
  B532 THE CHOSEN BY RARITY. The pool draws its windows uniformly; the chosen that matter most begin at lies the actors
       never chose. Each chosen take weighted by its first frame's distance to the database's nearest lie (the kept
       projection the live starts are read through): the refit spends its share where the database is thin, the
       seventh night's gap, rather than on the hundredth rise from the same back-lying pose.
  B533 THE REFIT's CONTROL. A refit on the takes alone, from the same flow for the same hours: what separates "the
       chosen helped" from "three more hours helped". Cheap beside the refit in a night - a run folder, no tracker.
  B534 THE PROBE FROM THE CHOSEN LIES. The probes begin at the actors' lying frames and at limp falls' last; the
       chosen rises begin at lies the tracker really falls into. A probe set from their first frames - free and asked
       to rise - read for both flows, before and after the refit: the refit's direct measure, on the lies it was
       given.
  B535 THE DATABASE's ROOM GIVEN TO THE SLOTS. N8's 02 tracks the database: 86,396 frames of the tables, 70% of its
       clips' room - 180 slots of 8 s. A tracker whose get-ups come live (and by the rule's mocap rises) might learn
       more from three times the live get-ups than from the database's rises tracked whole. A night's pair: the
       database tracked with 64 slots, against untracked with 240; the rises by origin and the returns at the same
       iterations. Read N8's 02 against 03 first: if live get-ups bring nothing, the room stays the database's.
  B536 THE REFERENCE's NUMBERS MADE ON THE DEVICE. A clip frame costs the simulator about 986 numbers: its
       coordinates - a few dozen - and the reference's features and bodies, computed from them once on the host and
       kept (`clip_reference_numbers`, `clip_reference_body_numbers`, a frame each). Made on the device as each world
       reads its frame - the reference's forward kinematics, the features from the bodies, as the observation program
       does for the character - a frame is its coordinates alone: many times the frames at the same room, slots by the
       hundred, the tables no longer the limit. A kernel of pieces the simulator already has; checked against the
       host's tables to the bit, as every program is.
  B537 MUON's PRODUCTS ON TENSOR CORES. Muon's Newton-Schulz iterations are five products a matrix
       (`muon_matmul_tiled`), and their reference implementations run them in bfloat16 - the iteration is
       self-correcting, so its rounding does not accumulate. A fourth tensor-core kernel, the same block with Muon's
       finish (alpha A B + beta D): the orthogonalised update at a fraction of its f32 cost, which makes Muon cheap
       enough to try on the flow (B340's note: "behind B340, as an ablation").
  B538 BLOCKS OF 128 x 128 FOR THE TENSOR CORES. A 64 x 64 block reads 8 KB of operands a step for 131,072
       multiply-adds; one of 128 x 128 reads twice the numbers for four times the products. Its own workgroup of 256
       lanes - eight subgroups, each 2 x 4 tiles - wants the native module's own `config.workgroup`, which the host's
       dispatch reads from the kit's module (`@divCeil(n, M.config.workgroup)`): the invocations a native kernel takes
       would have to come from its own module. Measured first: N9's product line (B480) says whether the 64-block is
       bound by its reads.
  B539 THE ACTIVATIONS KEPT IN BFLOAT16. The tensor-core products round every activation they read; a layer's
       outputs stored as bfloat16 - written so by the forward's finish, read so by the next layer and the weights'
       gradient - halve the activations' buffer and their traffic. The tables are 91-94% full at N8's sizes (P3):
       room for twice the batch, or the slots. The activations' gradients and the norms' statistics stay f32.
  B540 THE START CHECK's BAR FROM ITS OPERANDS. A tensor-core sum differs from the twin's by the f32 rounding of its
       additions - at most (n + 2) 2^-24 of the sum of its products' magnitudes - not by a fixed relative 1e-5 of its
       value (`gpu_learn_tests`'s `f32SumTolerance`). Measured against that bar, the check refuses a tensor core that
       adds in lower precision than f32 (some accumulate in truncated f32), and passes one that adds in another order.
  B541 THE LAB's GET-UP REPLAYED FROM ITS SEED. Each get-up the lab samples at runtime (P7) written beside the run -
       the body's pose, its past window, the flow file and the noise's seed - so a failure seen on the screen is
       sampled again exactly in the trainer's probe (B526) or a test, and the same lie can be given a refit flow's
       get-up for a before-and-after.
  B542 THE GET-UP ASKED BEFORE THE BODY IS STILL. The live loop asks once the body has lain still; the database's
       rises begin while the body still settles. Asked a few decisions after the impact, from the pose the last
       frames' velocities carry it to, the rise begins as the body stops - a quarter of a second sooner each time,
       and from the lie's own approach (B529's past).
  B543 THE TENSOR CHECK WITHOUT A RUN. vk-host-test's blocked products sequence joined by the tensor-core one where
       the device offers them (named as skipped elsewhere): the 5070 checked in a minute, before a night, from the
       Windows host test - the trainer's start check stays the gate, this is its rehearsal.
  B544 THE STAND-IN BY NETWORK. The stand-ins switch every network of a pipe at once. If N9's curves show one network
       hurt by bfloat16 operands - the world model's small changes, the critics' targets - a stand-in scoped to the
       networks that gain (the uniform's own flag read by the tiled kernels, or a second pipe) keeps that one in f32.
       Only on evidence: mixed precision with f32 sums is the norm for networks of this size.
  B545 THE FALL FOLLOWED TOO. The flow was trained on whole falls-and-rises: from the push, a FALL sampled from the
       body's pose and followed - arms out, the knees given, as the actors fell - would land the body in a lie the
       flow knows and the rise has begun from before, where an unguided fall lands anywhere. The tracker's own
       reward for a soft landing, with no hand-written rule: the reference is the actors' fall.
  B546 THE PROBE's FAILURES AS THE NEXT STARTS. The live probe (B526) says which fallen starts a live get-up cannot
       raise. Those starts - their lies - fed back as the next round's fallen starts at a raised share, as
       prioritized level replay (Jiang et al., ICML 2021) feeds back the levels with the largest learning potential:
       the curriculum built from what the flow and the tracker together still fail.
  B547 THE LAB AS THE GET-UP's WORKBENCH. With the flow in the lab, one lie can be sampled many times - other noise,
       other asked seconds - each get-up shown as a ghost beside the body before any is given: the viewer picks, and
       each pick and each pass is kept with the get-up's readings. Human preferences over get-ups from real lies, the
       cheapest labels B527's predictor could be taught from beside the endings - collected while watching.
  B548 THE KEPT FLOW READ, NOT REMADE. A run that tracks a flow another run kept could read its flow_kept.zon instead
       of reading the database, simulating the falls and encoding every window again at its start; a night of four
       runs on one flow keeps it once. And one file for every reader - the live loop, the probe (B526), the lab -
       means one set of statistics, the same space for all of them.
  B549 THE LAB's GET-UP AS A RECORD. Every get-up the lab gives written beside the run as the trainer's chosen are
       (`RunFile.chosen_getups`): the lie's coordinates, the seed, the asked seconds, the clip, and what the tracker
       did on it - B541's replay, made from the lab, so a striking failure seen there is a file to train or test on.
  B550 A PUSH, NOT A DRAG. The lab's hand pulls; a fall in the night comes from the planner's pushes and the
       fallen starts. A button that gives Geno the trainer's own push (`perturbation` at the night's size) makes the
       lab's falls the falls the flow is asked to raise from - the same lies, seen.
  B551 THE CANDIDATES' SPREAD AS THE FLOW's DOUBT. A body's four candidates agree where the flow knows the lie and
       scatter where it does not: the spread of their bar shares, or of their poses a second in, is an uncertainty a
       lie at no cost beyond B527's sampling. Logged with each given get-up, it would say which lies the flow is
       unsure of - B546's curriculum could raise those, and B532's refit weight the chosen takes that begin there.
  B552 THE PROBE's GET-UPS HELD FIXED. The live probe samples afresh each judgement, so its lines mix the tracker's
       learning with the noise's luck. Its first get-up for each fallen start kept at the first judgement (the seed is
       the judgement's) and replayed at every later one: the same references, a changing tracker - "learned to follow"
       read apart from "drew better get-ups". Beside it, the fresh draws as now.
  B553 THE WORLD MODEL AS THE CANDIDATES' JUDGE. B527's cheap reading ranks motion by what the audit measures; what
       matters is whether this tracker follows this get-up from this body. SuperTrack's world model can say it
       before the physics does: the policy rolled through the learned model against each candidate for its first
       second, the lowest predicted tracking error given. A planner over references rather than actions - the world
       model the training already has, used as a critic of the flow's proposals.
  B554 THE LIE HELD IN TRAINING TOO. The lab now gives a fallen body its own lie as its reference until it is
       still; the training gives the rule's mocap rise meanwhile, whose lying frames may start rising before the body
       settles, so the live get-up starts from a body still moving or never comes. A one-frame "lie" way (a slot
       holding the body's own pose) would bring every fall to stillness sooner, and teach the tracker to lie still on
       command - a rest the termination problem has no word for.
  B555 THE KEPT RISES BY THE LIES THEY COVER. B530 reads the newest; a tracker's newest rises begin at the lies it
       falls into most - many near-copies of one back-lying rise. Read instead the set that covers the lies: the
       folder's first lying frames matched to one another (`wayFrameCost`, the rule's own cost) and chosen farthest
       first, so 64 kept rises are 64 different lies. The rule then has a rise near every lie the tracker ever rose
       from, which is what a menu of ways is for.
  B556 THE TRACKER's FALLS AS TAKES. The ring holds every character's last seconds; a fall - the head crossing the
       rule's share on the way down - is two seconds of the tracker's own failure. Kept beside the chosen
       (`chosen_fall_N.bvh`), they are falls the flow's simulated limp falls only stand in for: the lies a refit learns
       to rise from would be the ones the tracker reaches, approach and all. A night's falls are many; a few hundred,
       drawn across the run, would do.
  B557 STILL OVER THE RING, NOT AT AN INSTANT. A body is still when its root and every turning rate are under a bar
       at one read; a body rolling slowly passes the bar mid-roll and is given a get-up from a pose it is leaving.
       The ring has its last half second: still when every pose of it stays within a few centimetres and degrees of
       the present. No velocities read back, and a get-up given only where a lie has settled.
  B558 THE KEPT RISES TRAINED ON. B530 keeps them ways alone; trained, episodes would start on them and blends
       arrive in them, and the world model would learn their dynamics - the tracker's own successes as lessons
       directly, as SuperTrack learns the minute. The risk is the tracker's quirks learned as the reference's; an
       ablation of a night - ways alone against trained - would say which way that goes.
  B559 THE RULE's MAP AS THE PROBE's GRID. The rule reads a body as a point of a map - its distance from home along
       the floor, its head's share of home's (the tutorial's figure). The returns' probe places its starts at a few
       kinds; placed instead over the map's cells - lying, and up at 0.5, 1.5, 2.5, 3.5 m, turned toward and away -
       and read cell by cell, the report would show where on the map the tracker comes back and where it does not:
       the curriculum's next starts, chosen where the map is dark.
  B560 THE DEVICE's WALK STEERED AGAIN. Found reading the two rules side by side: the fleet's rule places a walk on
       the body again at every choice, from the frame it has got to, turned toward home again (`carriedOnWay`); the
       device's (`ruledWayFor`) keeps a walk of the kind already followed as it plays - chosen once, never turned
       again. The ruled half's returns on the device walk where the first choice pointed, however the body drifts;
       the planners' replans re-choose, the rule does not. Reading back each world's clip time with its stand would
       let the device's rule carry a walk on as the fleet's does - the ruled half steered, and the planners' rule
       candidate a steered walk too.
  B561 THE COME-BACK CURVE. The report reads each kind's share back and its mean time; every line of `returns.csv`
       already holds its own time back. The share of a kind's starts back by each second - 1 s, 2 s, ... 6 s - is a
       curve, a survival curve turned over, and two runs' curves side by side say what a mean hides: one run brings
       half back in a second and leaves the rest down, another brings all back slowly. No probing more: the report's
       reading of lines it has.
  B562 BACK BY THE LIE. The fallen starts lie at the get-up's lying frames, spread in order - on the back, the side,
       the front as the actor rolled. Split by the lying frame's root tilt (face up, on a side, face down), the
       fallen share back would say which lie the tracker cannot rise from: where the kept rises (B555) and the flow's
       get-ups are most wanted.
  B563 LATE APART FROM LYING ON. The flow's get-ups' `all` line counts the rollouts risen at all, as their bars, too
       fast and begun standing; late and lay on are only what is left. Now that one verdict names all five
       (`GetUpVerdict`), the line can count each. The remedies differ: a flow that lingers and rises late wants a
       firmer goal; a flow that lies on wants more get-ups among its takes. The report would tell the two apart.
  B564 THE GOAL's GRIP. The probe asks each start to rise as its bar rose. Asked twice from the same start and the
       same noise - at the bar's seconds, and at half of them - the two verdicts and rise times say how far the goal
       steers the rise: a flow whose rise moves with the goal is conditioned, one whose rise stays put ignores it.
       One number a lie, read before the live loop leans on the goal to ask a body for a quick rise.
  B565 THE BODY's VERDICT BESIDE THE FLOW's. Every live get-up a body follows could be read as the flow's rollouts are:
       its own head heights through `readGetUp`, against the clip's own rise as its bar - the same five verdicts for
       the body as for the flow. The two tallies side by side say where a get-up is lost: in the flow (the rollout
       late, or lying on) or in the tracking (the clip rose as its bar, the body did not). The termination question
       with a number on it: a body late against a clip that rose in time is the tracker's to learn, and the window
       that judges the flow - the actor's time and 2 s - is a patience the episode could end on.
  B566 THE SEAM's WEIGHT. The chunk autoencoder trains the change from x_0 into the chunk's first frame at the weight
       of every other change (15). From a lie no actor lay, the seam is where the motion leaves the body's pose; a
       heavier seam - one setting, `seam_weight`, read on the fall probes' snap - would make the decoder carry x_0's
       own velocities into the chunk, so the first frames go on from the body instead of jumping toward a pose the
       code knows.
  B567 THE BODY's WINDOW AS THE END's TEST. Every decision, the body's last nine frames, read into the flow's space as
       the live loop reads a lie (`geno.flowPoseOfRagdoll`), encoded by the chunk code: its code against the codes'
       statistics, each number's distance in its spread. A body moving as people move - a stumble, a crouch, a roll -
       encodes inside the codes' range; a body folded or jerking as no actor did encodes far out. The episode's end
       read from the motion itself, not from a head height or a distance to the reference: room to stumble and
       recover, an end only once the body leaves what the takes hold. B470's potential reads how far a rise is; this
       reads whether the motion is human at all.
  B568 THE GET-UP DRAWN AGAIN FROM THE BODY. A live get-up is sampled once from the lie and played to its end. In the
       chunk code a chunk starts exactly at any pose, so at a chunk's boundary a body that has drifted past a bar from
       its clip can be given the rest of its get-up drawn afresh from its own last frame, the goal's countdown kept:
       the motion bends to where the body is, the deadline does not move. The planners' replans for the ways (B560),
       for the rise.
  B569 THE TIME TO LIE STILL. A body down is given its own lie as its reference and waits until it is still (the
       lab's lying phase, the live loop's waits). How long that takes is a measure of the tracker on the floor: one
       that settles in half a second is ready for a get-up, one that thrashes for five wastes the get-up's chance and
       teaches the replay little. The seconds from down to still, by run, beside the rises by origin - and a body that
       never settles is an ending the episode could take.
  B570 THE LAB's FALLS AS STARTS. In the lab a person pushes Geno over by hand, the hardest falls a person thinks of.
       Each lie the lab sees still - the body's coordinates, its get-up's verdict, whether he came up - written into the
       run's folder (`lab_lies.csv`) is a fifth kind of start for the returns' probe, and a source of kept rises
       (B555) where the get-up rose: the falls chosen by a person, read by the next run.
  B571 THE TRIAL AS THE GOAL's CALIBRATION. At the tracker's start the sampler is tried on the kept lying frames,
       each asked to rise as its take rose; the run says how soon they rose against the seconds asked. Where the flow
       rises later than asked across the trial - the ratio of rise to ask above one - the live loop can ask every body
       for a rise that much sooner, so that its get-ups arrive when the bars want them: one number, measured once,
       beside B468's gate on the same trial.
  B572 THE JUDGEMENT's FINGERPRINT. Every judgement writes, beside its numbers, a hash of what it judged: the
       policy's weights and the features' normaliser as the judge's copy holds them, and the probe's starts. Two runs,
       or one run before and after a change meant to change nothing, then say at once whether a probe's line moved
       because the judged policy moved or because the probe did - a refactor's "nothing changed" checked to the bit
       instead of argued from the lines' digits.
       BUILT (Dec 4, 02:55): `Judging.fingerprint`, three hashes - the judged weights, the normaliser, the acting
       flow - said as each judgement begins. The probe's starts are fixed by the clips and the schedule, so left out.
  B573 A DRY RUN THAT REPEATS ITSELF. The pushes' top follows the training clock (`robot.PushTop`, by hours), so two
       dry runs of one trainer differ from their second round: the pushes, then the data, then every weight (R7's
       journal). A dry run's clock counted by rounds - a fixed quarter minute a round, whatever the machine - would
       give every dry run the same pushes, and so the same training wherever the device computes the same twice: a
       refactor checked to the digit through both judgements, not only through the setup and the servo. The first
       such pair of runs also says whether llvmpipe's dispatches are repeatable at all.
       BUILT (Dec 4, 13:15): `lab.GenoControls.minutes_a_round` - above 0, a SuperTrack run's training minutes are
       its rounds at that many minutes each (`superTrackMinutes`, and the active minutes with them): its pushes, saves,
       hours' limit and log minutes; a dry run's is 0.25. And `lab.FlowReference.updates` - above 0, a phase that
       trains gives each network that many updates, timed for nothing; a dry run's is its timing's 20, which the
       budget's floor gave it before. Two dry runs of N8's 02 on the new build: the judged policy's fingerprints the
       same at both judgements, judge.csv the same byte for byte, log.csv the same but for its four time columns, every
       console line the same but for its times - llvmpipe computes alike. Two dry runs of 01, the chunk flow: flow.znet
       the same byte for byte, the flow's measures the same. B574 is the same setting on a night's run.
  B574 THE PUSHES' TOP BY ITERATION. The judge's schedule counts iterations, not minutes, because a run's iterations
       are the same on every machine and at any share of one. The pushes' top is the one curriculum still on the
       clock: on the 5070 at full share and on half the machine, the same iteration meets different pushes. By
       iteration (the hours' curve read through a nominal minutes per iteration), the pushes a policy meets would
       follow what it has learned, and two machines' runs would be comparable row by row - and B573 would come with it.
  B575 THE SLOW AVERAGE's WARM-UP. The judged policy is the policy's slow average (`policy_average_decay` 0.995): after
       n policy updates it still holds 0.995^n of the starting weights - 99% after the first judgement's 2, 37% after
       200. The judgements at the tables' first rows may read a policy partly still at its start. The usual warm-up -
       the decay at each update the smaller of 0.995 and (1 + n) / (10 + n) - makes the early average follow the
       policy closely and the late one slowly, one line in `followPolicyAverage`.
       BUILT (Dec 4, 14:30): `zm.polyakWarmDecay` - the decay at the average's n-th update, the smaller of d and
       (1 + n) / (10 + n) - and `Resident.followPolicyAverage` following at it, n the policy's updates (saved with the
       learner, so a resumed run goes on). EVIDENCE for leaving the reference: InstantTrack's average (`--pi_ema
       0.995`, torch's AveragedModel: the first update copied, then the constant decay) has no warm-up, but its
       checkpoints are judged thousands of updates in, where the start is gone; ours is judged from its second
       update, where the constant decay holds 99% of the untrained start (37% at iteration 100). The warm-up is
       TensorFlow's ExponentialMovingAverage's (`num_updates`), the same formula as the PyTorch EMA of score-based
       diffusion code; from update 1790 the decay is the reference's 0.995 and the average the reference's. During
       the warm-up the average is EDM2's power-function average with an exponent of 8: a tenth of the updates
       behind. The world model's slow average keeps its constant decay: it is a target, whose slowness is its
       purpose, and no judge reads it. FOUND: a dry run of 02 before and after, compared (`--compare`, below): log.csv
       the same to the digit - nothing in the training reads the judged policy in N8's recipes (the flow's base is
       the live policy) - and judge.csv and returns.csv apart from the first judgement on (the dance's watched steps
       154 before, 150 after; the judged fingerprint baf678b205992793 before, 32a8cf403cfcab6b after).
  B576 THE PROBE's ROLLOUTS AS REPLAY. A judgement lives hundreds of starts on the CPU - fallen, drifted, blended,
       the hardest a policy meets - and throws every step away once measured. Those transitions, on the same model's
       physics, are the world model's weakest region: written to the replay at the judgement's end (a small ring of
       their own, drawn at a share like the returns'), the world model learns the falls and the blends the training
       fleet rarely lives, from a policy a few rounds old, for no extra simulation.
  B577 THE POLICY GRADIENT CHECKED AT A RUN's START. zimrnum's tape checks a gradient against finite differences
       (`checkGradient`); the device kits' backward passes are checked against their CPU twins, which share their
       arithmetic and so their mistakes. Once at a run's start, beside the servo's probe: one small window through the
       world model, a handful of policy weights each nudged by plus and minus a small step, the window's loss
       recomputed forward only, and each difference set against the device's gradient for that weight. A backward
       that is wrong but still trains - a bias's gradient short by a factor, a transposed read - would stop the run
       before its first night instead of slowing it for a whole one.
  B578 THE IMAGINED FALL's PRICE. SuperTrack trains the policy through the world model over a window, every step's
       error counted alike; a window whose imagined body falls early has its later errors grow without bound, and
       their gradient teaches how to be less wrong after a fall. Weighted instead by the chance the body is still up
       at each step (a head on the world model trained on the replay's falls, as the latent kit's survival head is),
       the errors after a likely fall would fade - and the chance of a fall charged a fixed price, the largest error a
       window allows, so that falling early is never the cheap way out. The termination, inside the differentiable
       loss.
       RE-READ (Dec 4, 15:10) before building: N8's recipes train on SuperMimic's reward (`policy_objective`), whose
       soft fall and survival already put the termination inside the loss - a learned survival head would add little
       beside it. What they lack is the price: with no critic (`policy_bootstrap` off, the foundation's) the return
       past the horizon is 0, so a fall costs only the rewards left in the window after it, and a fall at its last
       state nothing - over windows of 20 decisions, two thirds of a second.
       BUILT (Dec 4, 15:30) in that smaller form: `Options.policy_horizon_share` - the return past the horizon as a
       constant, a share of a perfect tracker's return, r_max / (1 - gamma) (`RewardLoss.horizonValue`: 294 at the
       foundation's discount, half of it 147), given to the survival's walk as `lat_horizon_value` (the parameters'
       spare word in the bootstrap's group) - B = gamma^H x it, 104 after 20 decisions, every termination charged its
       share. The lab's field and its refusals (`horizonShareProblem`: from 0 to 1; the reward, no critic, a discount
       below 1); the state file's layout ZSTSTA33. EVIDENCE: SuperMimic and XMimic price a fall through the critic's
       bootstrap; the foundation turned the critic off because it slowed and blurred the reward's learning; the
       muscle-driven tracker built on BlinkMimic clamps that bootstrap at r_max / (1 - gamma), the share's bound. A
       constant keeps the price with nothing learned. 0 by default; an N9 ablation at 0.5. FOUND, two dry runs of 02
       on the new build compared with the last (`--compare`): at 0, all 16 tables the same to the digit - the default
       untouched; at 0.5, the log apart from round 3, the first acted on the policy's first updates (the characters'
       reward 2.6388 against 2.6451, the policy's gradient norm 0.0034 against 0.0037 at round 3 and larger at every
       round after). In N9, `policy_survival` - the imagined characters still up at the horizon - is the first
       reading the price should move, before the judge or the probes can.
  B579 PPO's TRUST REGION FOR SUPERTRACK's STEP. The world model is trained on what the acting policy did; the policy
       is trained through the world model, and one large step can carry it where the model has seen nothing and its
       gradient is fiction. PPO keeps each update near the policy that gathered the data, by clipping the ratio of the
       new policy's probability to the old one's. The same leash for a deterministic policy trained by gradient: each
       update's loss adds the distance between the new policy's actions and the acting policy's on the replay's states
       (the acting weights are in the host's mirror already), weighted so that the distance stays near the actions'
       own spread - the step's size bound to where the world model is right, not to the learning rate alone.
       RE-READ (Dec 4, 15:10) before building, and PARKED: a round makes two policy updates at a rate of 2.8e-4,
       clipped, and the next round's data is gathered where the policy moved; the replay holds sixty rounds of acting
       policies. A leash to the round's acting policy would seldom bind, and a leash to the recorded actions pulls
       toward old behaviour, as TD3+BC does on purpose offline. Unmeasured: B587's gap between the live and the judged
       policy, logged each round, would say how far a round moves the policy, and so whether a leash could bind.
  B580 THE ROUND IN FEWER SUBMISSIONS. A dry run's first round made 1,890 dispatches in 110 submissions; each
       submission has a fixed cost on the host and in the driver, which a batch pays once (the gpu-compute tutorial's
       batching). The round's phases that submit apart - the acting's decisions, the updates, the readbacks' copies -
       read whether they need to: a decision that waits for no readback can join the next in one recording, and on the
       5070 the round's host time may be mostly submissions.
  B581 THE NIGHT IN ONE SCREEN. The report's sixteen tables each mark a run against the control in their own way -
       the training's bins, the judge's verdict, the half-way speed, the returns' probe. A first table of one line a
       run gathering only those marks (`+`, `-` or nothing, from each section's own rule) would say on a phone's
       screen which runs moved and in which reading, and point to the table that says why.
       BUILT (Dec 4, 16:45), with the probes given marks of their own: `RunsReport.writeOneScreen`, the report's first
       table - a line a run: the iteration it shares with the control; the training's bins marked better and worse of
       those compared ("+3 -0 /12", `trainingMark`, the training table's own rule, now shared with it); the fallen
       starts come back from, its newest bin both had them (`fallenMark`); the judge's verdict (`judgeMark`); each
       push speed's share come back (`probeMark`); each kind of start of the returns' probe back, by way. The probes'
       and the fallen starts' marks are new: `shareMark`, the two-proportion test - the shares' difference against
       twice its standard error under no difference, sqrt(p (1 - p) (1/n + 1/m)) with p pooled - and the repeats'
       largest gap in the same reading. `Mark` (`+ - .`, blank where missing); `OneScreenReadings`,
       `writeOneScreenMarks`; `returnsCountAt` (the returns' probe's counting, once, for both tables). A night with
       no repeat of its control is told so under the legend. FOUND, the second night's report read again: its seed
       repeat of the control, not recognised as one (its recipe is of an older format), marks 3 of its 7 training
       bins against the control - the counts' errors alone are too narrow for a second seed, as the training table's
       own doc says; its noise yardstick is the repeat. And the dry runs' report: every reading present, every mark
       within the noise.
  B582 THE JUDGE's STARTS FROM THE TRAINING's FALLS. The judge's fixed starts saturate once a policy rarely fails
       them; the training fails thousands of times a night, each fall a state the policy could not hold. The half
       second before each of a round's falls, kept in a small ring like the kept rises, would give the judge a set of
       starts where the policy is weakest now - its failure rate on them a measure that does not saturate, and the
       same states, given as starts to the training's fleet, a curriculum that follows the policy's own frontier.
       RE-READ (Dec 4, 15:10) before building, and PARKED: the judge's saturation is answered already - since the fifth
       night the probes separate runs where the judge's starts saturate, and the report's training bins read the
       training's own failures. A run's own falls are no shared yardstick: each run's falls are its own, so two runs'
       rates on them do not compare, and a shared set would have to come from an earlier night's falls. The capture
       alone is large - every character's pose and velocity half a second back, on the device - and the curriculum
       half is a training change past BlinkMimic's starts before recent failures, which start on the reference.
       B581, the probes marked against the control and every mark on one screen, serves the same reading.
  B583 THE DRY RUN's DIGITS KEPT. A dry run now repeats itself (B573): its fingerprints, its judge.csv and its log's
       columns but the times are a function of the build. Kept beside each night's recipes after a run of the queue's
       dry runs, they make the next refactor's check one comparison - every number equal, or the first that is not
       named, with the round it parted at - where until now each turn compared console lines by eye.
       THE COMPARISON BUILT (Dec 4, 14:30): `geno_trainer --compare=<folder> --with=<folder>` - every table of
       numbers the two folders hold (`lab.RunFile.isDigitsTable`, an exhaustive switch: a new file has to be placed),
       field by field as text over the rows both hold (`lab.DigitsComparison`), the time columns left out
       (`lab.isTimeColumn`: `unix_seconds`, `..._ms`, the flow phase's `minutes`); a line a table - the same, or the
       first number apart by row (`DigitsComparison.rowName`: "batch 2, clip dance") and column - and exit 5
       (`TrainerExit.digits_apart`) when one is apart. Keeping the digits is a copy of a dry run's folder beside the
       night's recipes; nothing more is needed.
  B584 COMMON RANDOM NUMBERS FOR A NIGHT's ABLATIONS. Two runs of one seed on one machine, on the clock by rounds,
       now share every draw until the setting they differ in first acts: the pushes, the starts, the noise, the
       batches. Their difference is the setting's and the chaos it sets off, not two independent draws of everything
       - the variance reduction of paired samples, for free. Whether the 5070 computes as repeatably as llvmpipe is
       one pair of short runs; where it does, a night's ablations on the clock by rounds compare row by row with far
       less noise than its repeats' gap now allows (the report's yardstick).
       THE PAIR, READY TO RUN when Simon asks for it: two run folders, `pair\a` and `pair\b`, each N8's control with
       `.controls.minutes_a_round` - the 5070's minutes a round, N8's last log row's training minutes over its rounds,
       so N9's curves keep their hours - and `.controls.stop_after_training_rounds` a few hundred; `geno_trainer
       --queue=pair --hours=3`, then `geno_trainer --compare=pair\a --with=pair\b`. The same throughout: N9 goes on
       the clock by rounds, its runs compared with the control row by row. Apart: the first number apart says where
       the 5070 does not repeat itself - a kernel summing in the order its threads finish, the judge's thread
       answering at a different round - the place to look before trusting a pair.
FROM THE AVERAGE's WARM-UP (Dec 4, 14:30; B575):
  B585 THE AVERAGE's SPAN BY EVIDENCE. BlinkMimic's 0.995 is InstantTrack's, which tried 0.997 and 0.999 without
       gain on runs of a few thousand iterations; EDM2 found the best span of a diffusion model's average to be a
       share of the run, and to move with the learning rate. Ours is now a tenth of the run early and 200 updates
       late. Two averages kept - the recipe's, and a power-function one that stays a tenth of the run behind (the
       warm decay never capped) - and the judge reading both at every eighth judgement, the live weights beside
       them, would say which span the tracker wants, and whether the average helps at all past the first hours.
  B586 A SHARE OF THE FLEET ACTS AS JUDGED. The fleet acts with the live weights; the judge, the probes and the
       policy file with the average. A share of the characters acting through the average (the flow's base already
       can, `baseKit`) would put in the replay the states the judged policy reaches - its own falls, its own drifts -
       so the world model learns where the policy that is kept goes, not only where the one still learning goes.
  B587 THE GAP BETWEEN THE LIVE AND THE JUDGED POLICY. The two disagree by the policy's motion over the average's
       span. Their actions' distance on a fixed batch of the replay's states, logged every round, is a speedometer of
       the learning: it shrinks as the policy settles, and a jump in it is a bad update seen the round it happens -
       before the judge, whose policy is the average and moves only a two-hundredth of the way.
FROM THE PRICE OF A FALL (Dec 4, 15:30; B578):
  B588 THE HORIZON's VALUE FROM THE TRAINING's OWN REWARD. The share is a guess fixed in the recipe; the training
       knows what a decision of tracking earns now - the imagined reward's mean, logged every round
       (`policy_super_mimic_reward`). That mean over 1 - gamma as the return past the horizon - a critic of one number,
       fitted to the policy's own rewards as it learns - would price a fall at what staying up is worth today: little
       early, when tracking earns little, more once it tracks well.
  B589 THE PLANNERS' SCORES WITH THE SAME PRICE. The physics' planners score their candidates by the reward over their
       own short horizon (`robotgpu.score_candidates`) - the same blindness: a candidate falling at its horizon's last
       step scores nearly as well as one that stays up. The same constant past their horizon, weighed by each
       candidate's survival there, would make the teacher's plans and the policy's loss price a fall alike.
  B590 A WIDER SLOPE FOR THE PRICE. The price reaches the policy through the soft fall's slope, which lives within
       two centimetres of the height's limit and a few hundredths of the tilt's. A large B on so narrow a band gives a
       steep pull at the last moment and none before. A second, wider soft fall for the price alone - its slope
       beginning a hand's breadth before the limit, as the failure barrier's margin does in SuperTrack's loss - would
       turn the policy away from a fall while there is still room to.
FROM THE NIGHT IN ONE SCREEN (Dec 4, 16:45; B581):
  B591 THE MARKS' CHANCE COUNTED. A run's line carries a dozen marks or more, each at 95%: one of them will often be
       chance. Beside each line, how many marks it carries and how many chance alone would give (5% of them, the
       training's bins included), or each mark's bar raised as the line's number of marks asks (Holm's), would keep a
       lone `+` from reading as a finding.
  B592 THE TRAINING's MARKS IN ORDER. "+3 -0 /12" says how many bins moved, not when: an ablation that helps early and
       fades reads as one that helps late. The last dozen bins' marks in order ("....++++++++") would show the trend
       in the same screen width - the curve's shape, which the training table's own row shows in full.
  B593 A REPEAT IN EVERY NIGHT. The training's marks need the repeats' gap (B581's finding: a seed alone marks 3 bins
       of 7). A queue that always holds one repeat of its control - its seed only changed - costs one run slot a
       night and makes every training mark of every other run mean something; on the clock by rounds (B584) a repeat
       at another seed is also the measure of how much chaos one changed draw sets off.
FROM THE KINEMATIC FLOW's SPEED AND QUALITY (Dec 4, 19:03; Simon: "Brainstorm ideas for improving the speed and
quality of the kinematic flow. Maybe flowdpg-like ideas, consistency, rectifying? Maybe we should work on the final
flow student for direct pd targets? Brainstorm wide."). THE FLOW KIT READ FIRST: two mechanisms stand behind what
the nights measured (slip 16 to 27 times the takes', jitter 5 to 9 times, none of 24 live get-ups through the
audit). (1) THE CHUNK's DECODER CARRIES ITS FRAME BEFORE. It adds its changes to x_0 as x_0 is - by design, so that
a live get-up begins at the body's own lie - but it was trained on the takes' frames alone, and the flow learns its
code from an x_0 noised by sigma_max while its target stays the clean window's code: an error in x_0 is carried,
never corrected, chunk after chunk, and a lie no take holds is read by a decoder that never saw one. (2) EVERY
SAMPLE's NOISE IS FRESH (`RolloutNoise.persistence` 0): neighbouring samples are independent draws wherever the
takes branch. AND THE LOOP EXISTS: H5's refit and the kept rises (B525, B530) are PARC's loop already - generate,
track, keep what the body did, retrain. What follows are that loop's levers, then speed, then the student.
  B594 THE INERTIALISED FUNNEL. The chunk autoencoder and the flow trained on frames before pushed off the takes -
       each joint's turn jittered within its range, the root tilted, the velocities offset, as B513 draws them, on
       a quarter of the rows, the push's size up to the gap measured between the probe's lies and their nearest
       takes (B505) - toward a target that does what inertialisation does after a cut: the take's own chunk plus
       the push, decaying by a critically damped spring on the offset and its velocity (a half-life near 0.15 s).
       The chunk then begins exactly at the pushed frame and returns to the take without a snap. A spring is
       memoryless in (offset, its velocity), both in the pose vector, so an autoregressive flow can learn it; the
       frame flow takes the same targets (its projection lets a correction in at a third a frame; the spring says
       where to). It buys a lie no take holds read as "near a take, on its way back to it" instead of extrapolated,
       a rollout's own errors pulled back over a few hundred milliseconds instead of carried, and costs nothing at
       run time. The push touches the pose's local numbers only: where the body is and which way it faces are its
       own. CHECK: the live get-ups from the probe's lies through the audit, the rollouts' slip and jitter, with and
       without.
       BUILT (Dec 4, 20:10), in the kernel that reads every window - so both spaces, both autoencoders and both flows
       learn from pushed windows alike: `TimescaledWindow` gains its push (a partner row, a share of the way); the
       kernels' `timescale_rows` moves every number of a pushed window but the travel and the contacts by
       `timescalePush`, share(k) lambda (x_B - x_A), share(k) = (1 + y k dt) e^(-y k dt) (`zm.restSpringShare`;
       `zm.restSpringRate` makes the half-life literal), the push read before the speed; `TimescaleColumn.travel`
       marks the simulation bone's velocity and turn, sped and never pushed. The host's `character_flow_kit.Funnel`
       draws the pushes: a partner any frame of the table, uniformly; lambda = u min(1, most / |x_B - x_A|), the
       distance weighed as the autoencoders weigh it over the pushed numbers, the most `most_steps` (30) of the
       takes' mean step. `lab.FlowReference.funnel` (`FunnelSettings`: share 0, half-life 0.15 s, 30 steps), checked
       by `funnelProblem`; the trainer's `TrainingTable.funnel` and `FlowNetworks.setPushRate`. Not built as first
       written: B513's structured pushes (joint turns within range) - a push toward another frame of the table is a
       pose that frame holds, blended, which covers the same ground with no kinematics in the kernel; and the spring
       on the offset's velocity - the pose vector's velocities are pushed as numbers of their own, eased by the same
       spring, not as the derivative of the turns' push. FOUND: with the funnel off, a dry run of the chunk flow is the
       run before it to the digit (15 tables); with a quarter pushed, it trains and differs from round one.
  B595 TRAINED ON ITS OWN ROLLOUTS. B594's pushes stand in for the flow's own errors; the real ones come from its
       rollouts. A share of each batch rolls one or two chunks from a take's frame with the current flow, no
       gradient, and teaches the next chunk from where the rollout ended toward the take's continuation, blended by
       B594's spring. Self Forcing closed the same gap for video by conditioning each frame on the model's own
       outputs during training (exposure bias, Huang et al. 2025); the Motion VAE trained with scheduled sampling
       (Ling et al. 2020). Its cost: a few forward passes for few rows.
  B596 THE REFIT PAIRED: A PHYSICS REFLOW. H5 was written "each with its noise"; its refit as built (P2's third
       block) draws the kept rises into the table's pool, each taught with a fresh noise: the flow learns the
       distribution of what bodies did. Taught with the noise that drew each rise's get-up - regenerated from its
       kept seed, chunk by chunk - it learns the MAP: this lie and this noise give this lived rise. That is reflow
       with the physics in the loop. The paths straighten (fewer Euler steps, K14's lever), and the noise keeps its
       meaning for the planners and the student (S3). Iterated, the generator moves toward a fixed point of "track
       it": what it proposes is what the body does. PARC grows a terrain generator by this loop (the tracker's
       corrected motions added back to the data); PhysDiff projects each denoising step's motion through a tracker
       in simulation and reports physical plausibility improved by over 78%. A chunk's pair is the body's frames
       over the decisions its reference chunk was played, shifted by the tracker's measured lag. The guard B525's:
       the database half of every batch.
       BUILT (Dec 4, 23:10). The live loop keeps the noise (`LiveFlow.sampleGetUps`'s `out_noise`, the chosen
       candidate's row by `ChunkCodeFlow.rolloutNoiseOf`) and the get-up's start in its rise (the past poses it began
       with, in seconds), and writes `chosen_noise_NNNNN.znet` beside each chosen pair (`lab.ChosenNoise`, a
       `NetworkFile` of the noise shaped [code, chunk] and the start; `NetworkFile.blockNumberCount` new). A refit
       with `chosen_takes.paired` (kind rises, `start_from` required) reads each rise with its noise and its get-up
       given (`ChosenSet.initPaired`), no mirror images, then pairs (`pairWindows`): the lag measured on each pair
       (`character_flow.bestLag`, the least mean weighted pose distance over 0 to `most_lag_seconds`, 0.25 s), each
       chunk k inside both the rise and the get-up given windowed at start + k C + lag with the noise's chunk k. The
       pool's draws are those windows alone (`ExampleWindows.pairPool`, `PairedWindow`), at speed 1, never pushed;
       a window's fifth float names its noise row (`TimescaledWindow.noise_row`, -1 none) and the training rows read
       it (`zn_mlp.flowSourceDraw`, `flow_noise_pairs`, the noise table at `flow_noises_off`), the shortcut's rows
       too. Found on the way: a chosen take shorter than a second at the takes' clock reached `prepareTake`'s window
       assert; now refused as too short (`Preparation.leastFrames`). The code statistics are the refit's own,
       measured on the same takes as the live run's flow - the noise's scale matches where the recipes' takes do. Slip, floor penetration and jitter are differentiable in the
       decoded frames: a contact-weighted horizontal speed of feet, hands and knees, the depth under the floor, the
       third difference of every joint. Four Euler steps and the decoder are a short chain, so the penalties'
       gradient can go through the whole sampler into the flow's weights (DRaFT: the reward backpropagated through
       the full sampling chain), beside the flow-matching loss as the anchor. SAC Flow traces the exploding
       gradients of a flow's steps to their being a residual recurrence: four steps are a short one, B600's single
       step none. The measure's own risk: feet lifted a millimetre to escape "contact" - so the contact weight is
       soft and floating near the floor costs too. Read by the physics audit, which no penalty sees.
  B598 THE FLOW's WEIGHTS AVERAGED, ONCE IT TRAINS DURING A RUN. A flow trained alone ends on a rate decayed to zero,
       which averages its last weights already; a flow refit beside a tracker (H5, B596, B597) trains at a rate that
       never ends, and then its samples should come from an average (`zm.polyakWarmDecay`, the tracker's). EDM2 calls
       model averaging indispensable in every high-quality image model, its best span growing with the run; a
       speech model found a short or absent average best. The evidence is for images: the judge reads both.
  B599 THE RISE GOAL GUIDED. The goal is dropped from a fifth of the rows (`goal_drop_share`): the flow is already
       the goal's flow and the free one. Classifier-free guidance, v_free + w (v_goal - v_free), asks harder for the
       rise with no training at all: two passes a step, or one once distilled (B600). The rise's share and the audit
       read across w from 1 to 3.
       BUILT (Dec 4, 20:40): `KinematicFlowSettings.goal_guidance` (1, as trained; `isGuided`, `sampleRows`), both
       flows' Euler steps through `recordSampleVelocity` - the sample rows laid twice in one pass, the copies' goal
       the dropped goal's zeros (`zero_goal_at`, written with the sampling statistics), the mix written over the
       first half by the kernel `flow_goal_guidance` - and the host's samplers through `sampleVelocityHost`. A pass
       holds twice the rollouts when guided (`pass_rows`), so the live get-ups' sampler grows with it and the phase's
       does not. Checked by `FlowReference.problem` (0 or above). FOUND: a dry run guided at 2 is the unguided run in
       12 of its 15 tables - every free rollout reads the same velocity both ways - and apart only in the three
       tables of get-ups asked to rise.
  B600 ONE STEP: THE SHORTCUT, THEN THE MEAN FLOW. A sample's four passes become one. The shortcut model takes its
       step size as an input, and its target for a step is its own two half steps under a stopped gradient: forward
       passes only, the kit as it is. MeanFlow learns the average velocity between two flow times from scratch,
       with no distillation, and leads one-step generation (ImageNet's FID 3.43 at one evaluation); its target needs
       the network's derivative along the path - a tangent pass, a zimrnum building block of its own (one kernel per
       layer kind), or two forward passes differenced under the stopped gradient. Four times fewer passes a chunk;
       and a one-step generator is a plain function of its noise: every gradient method below becomes exact and
       cheap.
       BUILT (Dec 4, 21:30), the shortcut for the chunk code's flow, as the paper and its code have it
       (`KinematicFlowSettings.shortcut_levels`, L, 0 off; `shortcut_share` 0.25, the paper's k - its code's
       default is 1/8, the paper's Table 3 says 0.75 empirical; `shortcut_target_follow` 0.001, its EMA at 0.999,
       which the paper says the bootstrap targets use): a step column after the time holding the step's level over L
       (the code feeds its network `dt_base`, the level, not d); flow matching's rows on the 2^-L grid at the finest
       level (`shortcutGridTime`); the batch's last rows split evenly among the levels 0 to L - 1, each at a multiple
       of its step (`zn_mlp.shortcut_rows`), the averaged network's two half steps (`shortcut_midpoint`,
       `shortcut_target`) with the paper's clip at four spreads on the midpoint and the target; the averaged network
       a second `KitSkipNetwork` followed by `polyak` after each AdamW step (`ChunkCodeFlow.averaged`,
       `recordShortcutTargets`). A sample of K steps (a power of two up to 2^L) writes the level of 1/K
       (`code_sample_begin`, `shortcutLevelOf`); the host's sampler the same (`sampleStepColumn`). The weight file's
       shape gains the levels ([7]u32): N8's chunk-flow files are refused by this build. MeanFlow left for later.
       (Dec 5: the improved MeanFlow is that later, its form Track K's KM: the loss on v with the network's own
       velocity in the derivative, and guidance as a column.)
  B601 SPEED BUYS SEARCH. With one pass a chunk, the live get-ups' candidates (B527: a few a body) can be a hundred
       and a planner's thousands: the audit and the jump (J1) rank them, the physics lives the best few. Quality by
       choosing among many before any training: the same budget, a better best.
       BUILT (Dec 4, 23:45), the live get-ups' side, its screen the cheap reading B527 named: `LiveGetUps.baked` (4,
       the default candidates' count: nothing screened by default) - with more `candidates`, each read on its own
       decoded motion first (`GetUpScreen`: risen, planted toes' slip by `MotionMeasures`, fastest joint by
       `fastestJointSpeed`, over the frames its clip keeps - `cutAfterRise`), ranked within the body's risen and
       ordered by the worse of the two ranks then their sum (`screenOrder`: no bars of its own, the audit still
       judges), the best `baked` made on Geno (`GetUpMaker.makeBest`, for the loop, the probe and the lab). The batch
       stays 64 rows (`most_batch`): sixteen candidates a body serve four bodies a round. A hundred a body waits on
       the room for their frames, the readback of every row, and a screen on the device (B626); J1 does not exist.
  B602 FLOWDPG's PLACE. FlowDPG distils the critic's gradient into the velocity field so as not to backpropagate
       through the sampler; a one-step generator has no sampler to avoid, and the deterministic policy gradient
       through one network is exact (FlowDPG's paper relates its update to vanilla DPG's). So H6 on the one-step
       flow: the return's gradient through the jump - one network - instead of thirty chained steps, the database's
       flow-matching loss the anchor. Before any gradient, the cheaper critic: B603.
  B603 THE PHYSICS AS THE CRITIC, BY RANKS. A planner's candidates and a body's live get-up candidates are groups
       drawn from one condition, each lived or audited. Their outcomes normalised within the group weigh them, and
       the flow learns the group's members paired and weighted - the better half only, so no row pushes away: H5's
       keep-or-drop made graded, with no critic and no gradient through the physics. PhysMoDPO tunes a motion model
       with a whole-body controller in the training loop, so that what the controller executes complies with the
       physics and the instruction: the same loop, by preference pairs.
  B604 THE NOISE STEERED. The generator's weights stay a pure motion-capture prior; reinforcement learning acts on
       its noise. DSRL adapts a diffusion or flow policy by running RL over its latent noise, never touching its
       weights. Ours: a small noise actor, read from the lie and the goal, trained to pick the noise whose way the
       physics rewards - the planners' search over noises (W4) amortised into a network. With a one-step generator
       (B600) and the world model it trains by SuperTrack's own gradient: the return through the world model,
       through the generator, into the noise actor. Its output bounded to the noise's typical set, so every choice
       is still a way the data holds. Latent steering over a MeanFlow policy is already published.
  B605 THE STUDENT FIRST (section 11's item 14 puts it next). What runs in the end is the student: PD targets and
       stiffnesses from the body's state, home's goal and a noise. Its data are physical by construction - the
       commands of characters that lived - so the kinematic flow's artefacts never reach it: the flow becomes a
       teacher at training time, judged by how many ways it lets the physics find. PDP found a diffusion policy
       trained on an RL expert unstable on two legs from compounding errors, and stable once taught from states
       lived under noise (the expert's clean action recorded at its noisy states): S2 and S4 record both. B594 and
       B596 still come first: the student's ways come from the flow's live get-ups.
  B606 THE STUDENT IN ONE STEP, IMPROVED THROUGH THE WORLD MODEL. S2's copy is affine in the noise, so one Euler step
       is exact on it; the ways (S3) are not, and B600's objective makes them so. A one-step student is a
       deterministic function of state, goal and noise: SuperTrack's policy gradient through the world model applies
       to it as to the tracker, flow matching on the teachers' commands its anchor - Flow Q-learning's recipe (a
       one-step policy maximising value, regularised by distillation from a flow trained by imitation) with our
       differentiable world model in the critic's place. OFQL trains such a one-step flow policy with no separate
       actor, by an average velocity. A student that can surpass its teachers.
  B607 THE STUDENT STREAMS. A streaming flow policy starts from a narrow Gaussian around the last action and
       integrates a learned velocity along the action trajectory itself: one pass a tick, smooth by construction,
       still multimodal. The action filter is already a first-order integrator of the student's command; a
       streaming student would learn the command's velocity on the decisions' clock, from near the command applied
       before - no flow time apart from real time.
  B608 STATES AND COMMANDS FROM ONE FLOW. Diffuse-CLoC models a character's future states and actions jointly in one
       diffusion model, steers it by classifier guidance and in-painting, and reports beating the hierarchy of a
       kinematic motion diffusion and a tracker - PRMF's shape. BeyondMimic distils trackers into such a
       state-action model and steers it on a humanoid with simple cost functions at test time. Ours: the student
       also says the states it expects - the jump's question answered by the actor - trained on the lived records,
       home's goal and the obstacles guidance on those states. Flow, tracker and planner collapse into one network
       at run time. The long road; B605 and B606 are its first steps.
  B609 OVERLAPPING CHUNKS AGREE. Draw 8 frames, play 4, draw again: the overlap's frames, drawn twice, are held
       together by a consistency term in training and crossfaded at run time - a seam becomes a blend. With KC's
       drifting noise, two neighbours are no longer independent draws.
  B610 CONTACTS BEYOND THE FEET. KU10 locks toes and reaches heels; a get-up's slip is in hands, knees, hips and
       back on the floor. The same lock - inertialised, released past a distance - for each of those parts,
       detected as the feet's contacts are (height and speed), before the tracker reads the motion.
FROM THE FUNNEL AND THE GUIDANCE (Dec 4, 20:45; B594, B599):
  B611 THE FUNNEL's MOST FROM THE BODY's OWN LIES. `most_steps` is 30 by a guess: half a second of the takes'
       motion. The live get-ups already read each start's lie; its distance from the nearest take frame, in the
       funnel's own weighted units (`Funnel.distance` against `TakeProjection.nearestAmong`'s frame), logged a night,
       says how far the lies the tracker really falls into stand from the takes - the most then set to cover, say,
       nine in ten of them, and the funnel trained on exactly the gap it has to close.
  B612 THE PARTNERS FROM THE CHOSEN LIES. A partner is drawn uniformly over the table, so the chosen takes' frames -
       simulated bodies' lies, the very poses the live get-ups start from - are partners at their share of the rows,
       a tenth or less. Drawn at a share of their own (a half of the partners from the chosen takes' lying frames),
       the funnel would spend its pushes where the bodies lie; with no chosen takes, the falls' simulated takes
       (`FallTakes`) are the same kind of pose.
  B613 GUIDANCE IN AN INTERVAL OF FLOW TIMES. Kynkaanniemi et al. (2024) found classifier-free guidance harmful at
       the start and the end of sampling and best applied only in a middle interval of noise levels: early it
       collapses the samples' variety, late it only sharpens. At four Euler steps that is the guided velocity at the
       second and third steps alone, the first and last as trained - the get-ups' variety kept where the way is
       chosen, the rise asked for where its shape is drawn. One float pair in the settings.
  B614 A PUSH AS A TURN. The push moves a rotation's two axes linearly toward the partner's; a frame between the two
       is a rotation only once its axes are made orthonormal, which the decoder's reading does. A push applied as a
       turn - each joint's rotation slerped a share of the way to the partner's, its two axes then written - keeps
       every pushed frame a rotation the decoders can rebuild exactly; worth it if the autoencoders' rebuild error
       on pushed windows proves above their error on the takes.
  B615 THE STUDENT GUIDED HOME. The same guidance for the student flow (Track S): home's goal dropped from a share
       of its rows in training, and at run time the command v_free + w (v_home - v_free) - the way back asked for
       harder in a return, with no second network and no training of its own.
FROM THE SHORTCUT (Dec 4, 21:30; B600):
  B616 A FLOW MADE A SHORTCUT, NOT TRAINED AGAIN. A trained flow's network is the shortcut's at the finest level
       already. Its weights widened by the step column with zero weights (`KitSkipNetwork.widenInputs`, as the
       goalless warm start widens by the goal) compute the flow's velocity whatever step is asked; trained on as a
       shortcut, only the coarse levels have anything to learn. A night's best chunk flow made a one-step sampler
       in an hour's training instead of six from nothing - `start_from` a flow file into a shortcut recipe.
  B617 THE GUIDANCE BAKED IN. The paper's code has `bootstrap_cfg`: its consistency targets made from guided half
       steps (its ImageNet runs use it), so that the coarse levels learn the guided landing and a guided sample
       costs one pass, not two. For the rise goal: the averaged network's half steps guided at w (both halves'
       rows twice in its pass, as `recordSampleVelocity` lays them), the finest level left as trained - B599's
       knob moved from sampling into training, the live get-ups' cost halved again.
  B618 ONE NETWORK, ANY STEPS. A shortcut samples at 1, 2, 4 .. 2^L steps from the same weights. The phase's
       measures and get-up probes taken at 1, 2 and 4 steps from one network say what each pass buys - the cost of
       quality, per use: the live get-ups at one step, the phase's rollouts at four, a planner's candidates at one.
  B619 THE COARSE LEVELS WEIGHTED. The paper's code can give the coarsest levels more of the consistency rows
       (`bootstrap_dt_bias`: half of them to the levels of the whole way and its half). We sample at one step:
       the level-0 rows are the ones whose error we sample with. Doubling their share is one line in
       `shortcutRow`; read as the one-step rollouts' measures against an even split.
  B620 THE AVERAGE SAMPLES. An average of a network's recent weights often samples better than its last weights -
       diffusion models are commonly evaluated on an EMA - and the shortcut keeps one already. Writing the averaged
       weights to the flow file - a flag - and probing both on the same noise says which the tracker should be
       given.
FROM THE PAIRED REFIT (Dec 4, 23:10; B596):
  B621 THE LAG AS A TRACKER's MEASURE. `bestLag` reads how late a body follows its get-up; the same measure on the
       judge's clips (the reference against the body over a probe's run) is a number no other measure gives - a
       tracker that tracks well late is not one that tracks well. Logged per clip beside the tracking error, and the
       paired refit's lags said per run: a tracker that grows slower shows it there first.
  B622 PURE REFLOW, THE GET-UPS GIVEN. Paired on the get-ups as given (no physics between), the refit is rectified
       flow's second round (Liu, Gong and Liu): the flow taught the straight path from each noise to what it already
       drew - fewer Euler steps for the same motion, nothing of the physics. Beside B596 it separates what the
       physics teaches from what straightening alone buys; with the shortcut (B600), reflow before the one-step
       levels, as InstaFlow straightens a flow before it distils one step from it.
  B623 THE NOISE OF THE LOST. A get-up lost with its episode was a noise whose chunk the body could not live. Kept
       too (its noise and its rise up to the loss), it is the other half of a preference pair at the same lie: B603's
       ranks within a group made from the live loop's own candidates, the lost ones the dispreferred - DPO for flows
       (Diffusion-DPO's form) on pairs the physics labelled.
  B624 A CHUNK's PAIR BY ITS CODE. The window is the body's frames; its target code is the autoencoder's reading of
       them, which carries the autoencoder's error. The live sampler also knows the code it drew for each chunk:
       kept beside the noise, the refit can read how far the body's lived code moved from the drawn one - the
       physics' correction in the code itself, a measure of each chunk's trackability and a weight for its pair.
  B625 STRAIGHTNESS, THE REFIT's OWN MEASURE. Rectified flow measures a coupling by the straightness of its paths:
       the gap between one Euler step and many from the same noise. On the paired noise, before and after a refit,
       it says whether the physics reflow straightened the flow - one number a refit, for the night's report.
FROM THE SCREEN (Dec 4, 23:45; B601):
  B626 THE SCREEN ON THE DEVICE. A hundred candidates a body need their reading where they are sampled: a kernel
       over the rollouts' room - each candidate's head height by forward kinematics of the pose vector (the hips'
       height is in it; the head's chain adds a few rotations), its toes' horizontal speed where its contacts say
       planted, its largest rotation change between frames - writes three numbers a candidate; the host reads those,
       orders them, and reads back only the rows it bakes (a gather into a packed room). The readback, today every
       row's frames, becomes a few rows'.
  B627 THE SCREEN CHECKED AGAINST THE AUDIT. The screen is a guess at the audit. With `baked` equal to `candidates`
       for a night - every candidate read AND audited - the log can give the screen's rank against the audit's share
       per body (Spearman's rho, as J1's bar asks): a screen whose order agrees with the audit's at 0.7 or more earns
       its place; one that does not is replaced by the one that does (slip alone, say).
  B628 THE ASKED RISE IN THE SCREEN. The audit judges what a tracker cannot follow; the probe's verdict judges when the
       head rose against the take's own rise (`GetUpVerdict`). A body's candidates that rise far later than asked are
       followed and still fail: their rise against the asked seconds as a third rank, or a cut - none baked that
       rises later than the bar the probe holds.
  B629 THE SCREEN's REJECTS AS A FLOW's DATA. Every screened candidate is a lie, a noise and a reading - cheap labels
       at scale for B603's ranks within a group, and for B623's preferences: the best and the worst of sixteen from
       one lie, the audit's verdict on the few baked, the screen's on the rest.
  B630 SIXTEEN FROM THE SHORTCUT, FOUR FROM THE FLOW. With the shortcut sampled in one step the device's cost of
       sixteen candidates is that of four at four steps; a night's pair - 02's live get-ups at four candidates and four
       steps against sixteen screened at one step - reads what the screen buys at the same device time, rises by
       origin and the live probe's lines its measure.
FROM THE POSE COMMAND (Dec 5, 01:30; B605, S1's device half):
  B631 THE STUDENT AT THE PHYSICS RATE. The ramp's residue is the reference's curve within a decision and the
       tracker's change of action at its start. A student that decides at every physics step (60 Hz, two decisions
       for the tracker's one) has no two aims at all: its command is each aim's own command. With a one-step student
       (B606) the network's cost doubles from little; the filter's share made the per-step equivalent of a quarter a
       decision (1 - 0.75^(1/2) = 0.13), so the smoothing stays the same in seconds.
  B632 THE JOINTS IN RANGE UNITS FOR THE TRACKER TOO. The tracker reads bodies in its root's frame; the student will
       read its joints as pose commands (`poseCommandOf` of the body) - each number a place in its captured range, a
       body past its captures reading past 1. The same block in the tracker's state is one line of the observation, and
       a cheap ablation: whether the policy and the world model learn faster with each joint's place in its range in
       view.
  B633 THE LANE's EXPLORATION MATCHED IN TORQUE. Sigma 0.1 of a pose command is a tenth of a joint's half range - a
       hip's 0.08 rad, a wrist's 0.02 - where the tracker's 0.1 is 0.06 rad on every joint. Scaled per joint by the
       ratio of its half range to the tracker's reach, the lane explores with the torques the tracker explores with,
       and the student's noise means the same thing in both lanes.
  B634 THE KINEMATIC FLOW IN RANGE UNITS. The flow's poses are normalised by their statistics; the pose command's
       units are the captures' own ranges, the same for every joint and bounded by the boxes. A flow whose rotations are
       read as pose commands (each ball's three numbers about its box's center) would have a pose space where -1 and 1
       are where the captures went, and its decoded frames held in the boxes as a servo's targets are - the artefacts
       past a joint's range cut at the source.
  B635 THE RE-EXPRESSION's GAP AS A MEASURE. Each round, a few tracker worlds paired with pose worlds copied from them
       (as the check does) give the two aims' gap in the run's own motion - its clips, its pushes, its falls - beside
       the student's gaps: where the student is no closer to its teacher than the re-expression itself allows, its
       copy is done and only the ways (S3) can teach it more.
FROM THE POSE COMMAND's REVIEW (Dec 5, 01:26; Simon: "Find ideas for performance, quality"):
  B636 THE RANGES AS A TABLE, READ ONCE. A pose world re-derives each joint's range at every physics step - a box's
       twelve numbers, or its limits, or its rest and the reach - and the device's choice among them mirrors robot.zig's
       `poseCommandRange` in a second copy, kept equal by the bit-for-bit check. A per-joint table of origin, middle,
       half width and hold, written beside the boxes (`setTracking`) from robot.zig's own `poseCommandRange`, makes a
       target one load and one multiply-add and leaves ONE rule. Its hazard is staleness - the reach baked at
       `setTracking`, so a later `setActionScale` must write it again. Worth it once a whole fleet is commanded by pose
       (H7's navigator, the student acting everywhere); a lane of a sixteenth does not need it.
  B637 THE FILTER INSIDE THE TARGETS. Every physics step runs `filter_actions` (a world and number each) and then
       `reference_targets` (a world and joint each); the target kernel could move its joint's numbers itself - filter
       or ramp - and store them as it forms the target, a dispatch fewer per physics step for every world, tracker and
       pose alike (two a decision of some thirty). The limbs' stiffnesses would move where the servo reads them
       (`dofSpringFrequency`), or stay in a small kernel of their own. To weigh against the step's other dispatches in
       the device's time by kernel (`kernel_times.csv`).
  B638 A BALL's READING CONTINUED THROUGH A HALF TURN. A ball's pose command is its turn from its box's center as a
       rotation vector the shorter way round: a joint twisted past half a turn from its captures' mean - a fall can do
       it to a shoulder - reads with its axis flipped and its angle folded. The student's joints read so jump where it
       most needs them steady. The vector nearest the decision before's reading (the one of the two ways round closer to
       it) keeps the reading continuous; robot.zig's `rotationVectorOf` gains a sibling taking the vector to stay near.
  B639 THE PLANNERS AND THE LANE. A planner's plans are offsets on the reference, or whole actions in the tracker's
       form; a lane world following one would read its knots as poses. The lane's worlds stay out of the planners' draw
       (simplest, and the lane acts alone by design), or a pose world's plan is planned in its own units - its knots
       pose commands about the student's choice - the planners then searching the student's own command space, as the
       planner over the student's noise will (J4).
  B640 THE JUDGE's FLEET COMMANDED BY POSE. The student is judged alone on the CPU fleet (the judge's own thread), whose
       `driveOnce` forms only a tracker's targets. Judged in the command it acts in, the student needs the CPU fleet to
       place a pose command in each joint's range (`poseCommandTarget`), ramp it (`poseRampShare`) and begin each
       episode holding its start (`poseCommandOf` of the start pose) - robot.zig's own functions, the device's rules
       by construction. Part of S1's learning half.
       BUILT (Dec 5, 08:14): `track.CommandForm`, a fleet commanded by pose as a whole; the twin mirrors it bit for bit.
  B641 THE FLOOR's DRIFT FROM MANY STARTS. On the floor one open-loop trajectory decides nothing: the check's three ways
       drifted 194, 58 and 244 mm in 40 decisions, each the direction of one fall. Many short runs - twenty starts
       along the clip, ten decisions each - and their median drift would give the floor's open-loop measure a meaning,
       beside the floating drift and the floor's per-decision gaps, which already decide.
  B642 THE ACTION RATE IN A POSE COMMAND's UNITS. SuperMimic's action-rate penalty reads the change of the given
       action from one decision to the next. A fleet commanded by pose - the judge's, a lane's worlds - charges it on
       the pose command, in each joint's range's units, where a tracker's is in offsets: a judged student's reward is
       not its teacher's in that term, and a hip's range of a radian and a half and a wrist's of a few tenths weigh
       alike. Either the rate read on the command's targets re-expressed as a tracker's offsets (the lane records'
       inverse, B645), so both forms pay in one unit; or the judgement's tracking and penalties logged apart, the
       comparison made on the tracking alone. The first keeps one reward for both; the second is a column more.
  B643 THE STUDENT's GAPS IN ONE UNIT. The judge measures the student's gap to its policy number by number
       (`StudentGaps`), the student's raw action against the policy's. A pose student's numbers are commands, the
       policy's offsets: the gap compares two units. In targets it is one: each joint's turn between the servo's last
       aim under the student's given command and under the policy's (the tracker's last aim, `aim_pose_commands`'s
       rule on the CPU), in radians - the measure S1 asks to fall. Needed the moment the S0 student goes.
       BUILT (Dec 5, 10:57), IN THE STUDENT's UNITS rather than radians: the gap is the student's action against the
       label its teacher would give at the same state (`Judging.teacherLabelAt`) - the command before re-expressed as
       a tracker's offsets for the policy to read (`Fleet.trackerOffsetsOfCommands`, `rbt.trackerOffsetsOfPoseCommands`),
       the policy's action through the decision filter, its aim a decision ahead read as a pose command
       (`Fleet.poseCommandsOfTrackerAim`), the filter undone from the command before - the pose records' label made on
       the host, so the judge measures the error the student's loss trains down, at the student's own states (DAgger's
       measure). It also fixed the policy's row, which had read the pose command before as its own offsets. The
       fleet's reference ahead is one function now (`referencePoseAhead`, the servo's aim at one step), and so are a
       tracker's targets (`trackerTargets`). A student is judged on a fleet commanded by pose alone (asserted).
  B644 A LANE ON THE CPU FLEET. The CPU fleet is commanded by pose as a whole (`CommandForm`); a device commands a
       span of worlds. A span on the fleet too (`PoseCommandWorlds` in place of the form, each character asking whether
       it is in it) would let a learner acting on the CPU keep a student's lane - the resident refuses one today - and
       a page train a student in the browser beside its tracker. Small, and worth it only when the CPU learner is
       asked to train a student.
  B645 THE LANE's RECORDS AND THE PHYSICS-RATE FILTER. A lane world's record carries its command's last aim
       re-expressed as the tracker's offset - exact where the tracker's applied action is its given one, a
       physics-rate filter of 1, every run's. At another share the tracker's applied action after a decision depends on
       the one before, which a lane world, ramping its own command, never had: the inverse would invent it. A run with
       a lane and a filter below 1 refused, the reason named, rather than recorded approximately. And the ramp's first
       aim, which the tracker's equivalent misses by the reference's curve - the gap the check measured (0.32 rad/s) -
       is the world model's to absorb on the lane's rows: its loss there, beside the trackers', says whether it does.
  B646 THE POSE RING HALVED. A pose record holds the pose before and the decision's own, and the pose before is the
       record before's own aim at every record but an episode's first. Read from the record before - the start actions'
       gather already reads it, with the flag of a window continuing its episode - the pose ring keeps one command a
       record, and an episode's first record its start's command in that column instead of its aim, flagged; or the
       student is not taught at an episode's first record. Geno's 1024 characters by 600 decisions: 170 MB of the
       device's memory back. Worth it where memory binds; the full record first, for its simplicity.
  B647 THE START's AIM WHERE NOTHING READS IT. Every world's start now writes its start pose's command as its aim, a
       pose command per joint per start, read only by pose records and pose worlds. A run with neither pays it at every
       start - a few per second per thousand characters - for nothing; a switch on the counts would skip it, at the cost
       of an aim whose meaning depends on the run. Kept unconditional while it costs nothing measurable.
  B648 THE LANE TAUGHT ON THE DEVICE BY ITS TEACHER's WOULD-BE COMMAND (DAgger). A lane world's pose record says where
       the student went; masked, the student never learns at the states its own actions reach - the reason for the
       lane. The device holds the policy's choice for every world, the lane's too (`chosen_actions`): its last aim
       re-expressed, by the tracker's rule against the lane world's own reference and applied action, is what the
       teacher would have commanded there. Written as the lane's pose record's second command in place of its own,
       every lane record becomes a labelled example: DAgger's correction where it is needed, with no extra rollout.
  B649 THE LANE's OWN RECORDS IN THE POLICY's TRAINING. The policy's starts include the lane's records - its states,
       the student's actions in a tracker's form. Its world model learns the student's decisions as any; its rollouts
       start at the student's states, which is the coverage the lane was meant to add, now for the teacher as well.
       Whether the lane's share of the starts should follow its share of the characters, or be raised while the
       student is far from its teacher, is a question its gaps (B643) can answer.
FROM THE IMPROVED MEAN FLOW (Dec 5, 10:42; Track K's KM):
  B650 ONE JUMP TO SCREEN, TWO TO KEEP. A mean flow samples at any number of jumps from the same weights: the live
       get-ups' candidates screened at one jump each - sixteen for the passes four take at four steps (B630) - and the
       chosen few drawn again from the same noises at two jumps, the same ways sharpened (the paper's 1.72 to 1.54
       from one pass to two). And B602's noise actor, trained through the world model and the generator by
       SuperTrack's gradient, needs the generator to be one exact differentiable pass: iMF is what makes it so.
  B651 THE ONE-PASS STUDENT, PAIRED. S2 pairs each example's flow noise with the exploration noise it was acted with.
       A coupling fixed per example has the straightest paths a flow can have - MeanFlow's easiest case: u nearly v,
       the derivative's term small. What runs in a game is then one pass of a small network a decision, its noise the
       exploration it was taught with; the tangent pass of a 64-wide network adds nothing to its training.
  B652 THE GOAL's GAIN READ AFTER TRAINING. With the gain a column (KM3), the judge and the live probe sweep it - 1,
       1.5, 2, 3, one pass each - and a night's best is read rather than chosen: it falls as the flow strengthens
       (iMF's Fig. 4), so a gain fixed before a night is wrong at its end.
  B653 THE TANGENT PASS ELSEWHERE. A forward-mode derivative is one pass a direction, where a backward is one pass a
       scalar. Through the world model: how the next states move when a plan's knot moves along a direction - a
       planner's line search, a candidate's sensitivity, without differencing two rollouts. Through the policy: how
       far its action moves as its noise drifts - the drift's step chosen so the action changes as much as
       exploration wants, the same at every state.
  B654 A STOCHASTIC WORLD MODEL AT ONE PASS (weird). SuperTrack's world model is deterministic; on the floor the
       physics is not - a lie's open-loop drift scattered over 58 to 244 mm in S1's check. A world model that is a
       mean flow, given the state, the action and a noise, draws the next state's spread at one pass a step: a
       rollout as cheap as now, a planner scoring a candidate over several drawn futures, and the policy's gradient
       still pathwise - the noise an input like any other (stochastic value gradients). Where falls are bifurcations,
       a model that knows the fork could teach the policy to stay off it.
FROM THE STUDENT's TRAINING (Dec 5, 10:57):
  B655 THE CLEAN LABEL AT THE NOISY STATE (PDP's recipe). The pose records' decision is the policy's choice with its
       exploration added - `explore_actions` writes the noise into `chosen_actions` in place - so the student, a
       flow, learns the exploration's spread around its teacher and draws it again at run time. PDP (Truong et al.,
       SIGGRAPH Asia 2024) trains its diffusion policy on noisy-state clean-action pairs: states reached by acting
       with noise, labelled with the expert's action without it - a correction from where the noise took the body -
       and finds the pairing critical to robustness, ahead of clean-clean and noisy-noisy. Here: the clean choice
       kept before the exploration (`clean_chosen_actions`), its would-be aim - the filter from the applied before,
       the reference a decision ahead - the pose record's label, while `pose_commands_before` keeps the aim taken,
       the filter's real state. One more aim a decision; nothing changes for the policy.
  B656 THE STUDENT's OWN DRAW FROM THE POSE RING. Its examples are the policy's starts: a batch sized for rollouts,
       given to a network that learns from one step each. The pose ring holds every record the ring does; a draw of
       its own, several times the starts, costs a gather and a flow pass, no rollout - the student learning at its
       own batch's size.
  B657 THE LANE's SHARE FROM THE STUDENT's GAPS (DAgger's mixing). DAgger acts with the expert at a share that falls
       over its iterations; the lane is the student's share. None while the student cannot stand, a sixteenth once
       its gaps (B643) near its teacher's own exploration, more after: the lane's characters spent where the
       student's own states teach.
  B658 GOALS IN HINDSIGHT FOR THE STUDENT (weird). Every record's decision answers one question exactly: what reaches
       the frames that followed it. The goal's columns rewritten from the same character's next records - where no
       restart came between - make every record, a fall's too, an example of how this body moves under a command:
       GCSL's relabelling (Ghosh et al. 2019), an inverse model learned from all the data with no teacher. Mixed with
       the teacher's labels on the real goals, a student that knows its body's answers at states no teacher reached.
  B659 THE STUDENT AS A PRIOR, ITS NOISE STEERED. NaP-Control (Chen et al., ETH Zurich, 2026) steers a task-agnostic
       diffusion policy's latent noise with reinforcement learning toward task behaviours, keeping the prior's motion
       quality - outside evidence for B602's noise actor. With S1's student a flow over pose commands, the noise actor
       over it is the game's controller: the student the prior, the noise its steering, trained through the world
       model by SuperTrack's gradient rather than by RL.
  B526 THE LIVE PROBE. The judge's returns probe never gives a live get-up: its fallen starts lie under a standing
       reference, or are shown the rule's mocap rise ("on ways"). L5's physics test asks for the flow's get-up from
       the body's own lie, on fixed starts: at each judgement, every fallen start of the probe given a get-up the
       kept flow samples from its lie - the same sampler, audit and slot as the live loop's, a probe's own slots -
       its lines labelled "<clip> on live". Then 02 against 03, and L5's bar (back within 6 s of the takes' own rise
       in half the starts, 15 points above the rule's mocap rise on the same starts), are read where nothing moves.
       BUILT (Dec 3, 13:40): `track.ReturnProbe.live_rises` (`LiveRises`, `LiveRiseAsk`, the probe's `LiveProbeBooks`):
       the twins and the fallen starts alone; each fallen start asked at its first decision - its lie - then a second
       after each refusal, at once when its get-up played under a body still down; walks, runs and home the rule's;
       `ReturnLine.live_asked`/`live_given`; the slots moved to robot_track (`slotClipOf`, `writeSlotClip`). In the
       trainer, `LiveProbeRises` makes them on the judgement's thread and samples through `LiveRiseDesk` on the
       training's pipe, served at each round's start and while a judgement is waited for. The report pools none,
       rule's and live side by side. Dry run of N8's 02 on lavapipe: both judgements through the desk ("dance on live:
       1 live get-ups given of 6 asked"), no stall.
  B527 THE BEST OF SEVERAL GET-UPS. A still body given one sample is given the noise's luck. Sampled four times -
       the batch's rows spent on fewer bodies - and the one most likely to be followed given: likely by a cheap
       reading first (the audit's slip and jumps, the snap, how soon it rises), then by a predictor taught from the
       endings themselves - each given get-up's start, its motion's readings and whether its body rose on it (the
       chosen against the lost). A planner over the flow's noise with no copy of the world: Track J's idea at the
       size of one decision a body.
       BUILT, ITS CHEAP READING (Dec 3, 13:40): `lab.LiveGetUps.candidates` (4), the batch's rows a body's candidates
       side by side (`bodiesPerBatch`); `lab.GetUpMaker` (the host's half: `readStart`, `makeOfRollout`,
       `copyStartRows`), `GetUpCandidate`, `chooseGetUp` - the lowest `GetUpAudit.barShare`, the largest of the three
       measures' shares of their bars. The training's live loop, the live probe and the lab all choose so. The
       predictor from the endings is not built.
  B505 THE START's GAP IN THE AUDIT. A get-up - baked or live - kept only where its first frame lies within a few
       centimetres a joint of the body's own pose: the night's falls began 28 to 120 cm away, and a way that begins
       elsewhere is no way from that lie, however clean the rest. The audit read the feet and the joints, never this.
  B506 THE WAYS SHOWN AT A 20 CM RELEASE. The displays' measure: slip 1.25 times the takes' against 3.7 at the
       reference's 1 cm, the jitter the same. The baked get-ups and the rollouts made clips that way - the audit
       refused 9 of 11 for slip. Checked first offline: `--flow-views` on 01's kept rollouts, the audit on Geno beside.
  B507 THE BRANCHES BY TAKE. Each database take its own label (or each segment: standing, falling, lying, rising), so
       the switches see a rollout cross from one take to another - with the database, every frame read "get-up".
  B508 THE STARTS' SHARE BY GROUP. The judged clips are 8% of the frames trained: starts drawn by group - the
       minute's clips half, the database half - so the pushes and the judge read a tracker that trained where they
       look, and the database still gets its rises.
  B509 THE LONG AFTERMATH FOR FALLEN STARTS. A fallen start begins lost, and 2 s end it mid-rise (the fifth run's
       04: 6 s cost nothing). Every get-up night at 6 s.
  B510 LABELS FROM RETURNS THAT CAME BACK. The label books drop every stretch lived after a loss - every planned
       return. Keep a return's stretch where its character came back (the way's success is the label's warrant), or
       drop the label phase: it taught nothing all night.
  B511 THE WALK WAY's RULE. Never chosen in 8 h, by the rule or the planners: its criterion read against the
       night's returns before the next night relies on it.
  B512 THE REPORT's REPEATS' GAP FROM N7's PAIR. 01 and 03 ran one tracker: the report flagged 01's early bins "+"
       against it. The gap from this pair, bin by bin, replaces the older nights' in the report's verdicts.
  B513 AN AUTOENCODER THAT FAILS GRACEFULLY. Beside the falls in its data (B418): its training poses perturbed - each
       joint's turn jittered within its range, the root tilted - so a pose near the takes but not of them encodes
       near its nearest, not under the floor; and at runtime each live start's own rebuild gap measured, the
       get-up refused past a bar (B505).

## 15. Journal

v5's journal (Nov 25 to Nov 29: the fourth and fifth nights' packages, turns 43 to 46) is in its archive.

- Nov 29: v6 WRITTEN, UNDER REVIEW. Simon: "Make a new version of the plan, that includes only the steps and
  brainstorm ideas that you think will really help. And merge in the flowmatching plan we wrote the other day. Ask me
  questions if things are unclear. Also read carefully this new idea, and find the best way to merge it in the big
  new plan."
  - READ: PRMF whole; the flow-matching plan whole; v5 whole (its brainstorm to B290, its journal's end); the
    reference clock and its blends, the planners' options, the student's settings and the servo's modes in the code.
  - WRITTEN: this file; v5 archived whole. Nothing built.
  - Brainstorm: B291 to B307.
- Nov 29: THE REVIEW. Simon's answers: Q1 the return's proof first; Q2 Geno, then the tracker's space; Q3 PD targets
  themselves; Q4 the skip model a track now. And, interrupting: "Note that we also want to keep skip, action filter,
  and joint stiffness as action, and planning, as first class citizens" (V30).
  - REVISED: Track J written (section 10: J0 to J4), a turn for it before the student's; the first-class citizens
    and the deployed form in section 2; S1's command with stiffness and the filter; the planner at runtime (J4) and
    L6; the cut list says what of planning goes (the one-step model as its simulator) and what stays.
  - Brainstorm: B308 to B313.
  - THEN: Q5 the sixth run's five as planned (05 the unpaired flow); Q6 the gate's form chosen at H6. All six
    answered; the whole awaits Simon's agreement. Nothing built.
- Nov 29: APPROVED; THE FIRST BATCH - W1, AND W2 ON THE FLEET. Simon: "We will soon receive results of the 30 hour
  run, but we dont need to do anything special about this for now. Now note that the tests and the builds are long
  in our system. I think it can make sense for now to try to go through the plan in large batches so we can pick up
  speed. Make progress, review as you go. Write understandable code with verbose variable names and intermediate
  locals. Proceed."
  - BUILT, W1: `rbt.ReturnGap`, `returnGapOf`, `facingAlongFloor`, `angleAlongFloor`; `rbt.ReturnPotential` as the
    reward forgone on the way back (`secondsToReturn`, `of`); the root's facing in the tracking settings and the
    step's options; the device's `return_gaps`, written by `judge_tracking`, read by the score kernels
    (`worldReturnPotential`) and by the host's choice of planners (`readReturnGaps`); the lab's checks of the
    potential's options.
  - BUILT, W2 on the fleet: `rbt.Way`; home's clip and clock beside a way; `beginWay`, `returnHome`, `homeClipOf`,
    `homeClockOf`, `homeReferenceAt`, `characterTrajectory`, `gapFromHome`; the step's rule, limits, fall, clip's
    end and bins against home; `Fleet.return_gaps`.
  - REVIEWED AS BUILT: the turn-round trap in numbers before and after (a half turn and three metres: -265; turned
    round: -213 - the turn alone gains 52); a direction with no length along the floor has no angle (a facing that
    points at the sky is rounding: caught by the gap's test before the kernel); rising never lengthens the way back
    (checked in a run's options); the fleet's judgement unchanged where no way is followed (the twin's curriculum
    test, to the bit).
  - TESTED: the gap's and the potential's unit tests; the twin's decision against the fleet's with the gap, six
    decisions; the host's score check on the twin and on lavapipe; a way in the fleet; the twin's curriculum
    against the fleet's; the whole compile and lint. No full gate (the next is due after W2's device half).
  - TUTORIAL: the gap from home and the potential as the reward forgone, with the worked numbers; home and a way.
  - Brainstorm: B314 to B320.
- Nov 29: THE SECOND BATCH - W2 ON THE DEVICE; THE START BINS FIRST CLASS; THE KINEMATIC FLOW NEXT. Simon: "Note
  that the start bin scheduling trick for learning supermimic policy should stay in the plan. It is important to
  focus learning on difficult sections. Continue with the plan. Hopefully we can soon start the kinematic flow work?"
  - PLAN: SuperMimic's start bins stated in force and first class (V31, section 2) - v6's cut list named only the
    return lane's extra curricula, and now says so; the kinematic flow starts next, alternating with W3 (V32).
  - BUILT, W2 on the device: home's six arrays, stepped by `advance_frames`; `home_tracking_errors` beside
    `tracking_errors`; the rule, the loss fraction, the verdict, the clip's end and the ending's bin against home;
    `WayCommand`, `WayOrder`, `WorldWayOrder`, `WayOrderNumbers`; `begin_ways` (`ways_program`); `Sim.giveWays`,
    `CpuTwin.giveWays`; `ReferencePlacement.writtenNumbers`. On both sides: a way only outside a blend
    (`Fleet.canBeginWay`), no blend drawn on a way; `rbt.Way.trajectory` a placement's four numbers, so the fleet and
    the device place a way from the same numbers.
  - REVIEWED AS BUILT: why home never blends (a blended home would need its bodies kept on the device, and ways
    begin at returns, which a blend does not outlast); why no automatic cut back at a return (the reference would
    jump by up to the limits; the plans choose); a way's numbers round trip exactly (`ofNumbers` of
    `writtenNumbers`).
  - TESTED: the twin's way against the fleet's, bit for bit; the device's tracking against the twin's with a way,
    and without, and through blends, on lavapipe; the whole compile and lint. No full gate (due after W3).
  - TUTORIAL: home never blends; the device's two errors and the hosts' way orders.
  - Brainstorm: B321 to B324.
- Nov 29: THE THIRD BATCH - THE KINEMATIC FLOW BEGINS: K1, THE TAKES READ. Simon: "C".
  - BUILT: `src/character_flow.zig`, a new fast root (build.zig's list) - section 8's K1 paragraph has the whole.
  - READ: the reference's `train.py` (github.com/gouruiyu/ControlOperators), as data in its own folder: the hips'
    forward axis, the velocities' ends, the mirror on global transforms, the contacts by `fk_vel` - settled from the
    source, not guessed.
  - FOUND AND FIXED: the mirror's round trip left end joints' quaternions 1.3e-5 short of unit (float products down
    twelve levels): made unit again.
  - TESTED: the file's checks, scipy's own outputs among them (a scratch oracle of my own, scipy 1.18.1, its numbers
    in the test); lint; the whole compile. No tutorial yet: the flow character's page is K13.
  - Brainstorm: B325 to B327.
- Nov 29: THE FOURTH BATCH - W3, THE WAYS FROM THE CLIPS AND THE WAYS' PROBE. Simon: "C".
  - BUILT: the menu, the rule and the ways' probe (section 5's W3 has the whole); the probe measures against home;
    the trainer's judgement runs the ways' probe for the policy.
  - TESTED: the rule and the ways' probe on the robot's two clips; the plain probe's test; lint; the whole compile;
    THE GATE: the portable trainer; a lavapipe dry run of the return-lane control with the ways' probe in its
    judgements (24.8 min, every file written, 300 lines "on ways" in returns.csv); the whole host suite (67 of 67
    kernels on the device).
  - TUTORIAL: the ways from the clips and the plainest rule.
  - Brainstorm: B328 to B331.
- Nov 29: THE FIFTH RUN READ, AND THE NIGHT REDIRECTED TO THE KINEMATIC FLOW. Simon: "Results are in. Study them,
  discuss learnings, maybe tweak code and plan accordingly. But keep in mind that the new flow idea is now priority
  ... The next run will be a 15 hour run with 1 main 3 hour run and 4 3 hours ablations. Spend the next 5 or 10 turns
  preparing the code accordingly so we can test new ideas."
  - READ: the five runs' report, returns.csv by kind, distance and direction, the students' judgements and lane
    curves, the profile (section 4; scripts of my own in a scratch folder, the results in their own untrusted one).
  - ASKED, THREE QUESTIONS (section 13): the night tests the kinematic flow itself (V33), the ablations as
    recommended (V34), the student warm-started when it comes (V35).
  - READ: the reference's `controller.py`, fetched as data beside `train.py`: its frame - the sampler, the decoding,
    the root's integration, the smoothing - followed line by line.
  - BUILT: KU1 to KU3 (section 8): the pose vector and its statistics, the frame decoded and smoothed, the motion as a
    capture, the flow on the kit with one new kernel, the rollout.
  - TESTED: `character_flow.zig`'s checks (the decoding against the walk itself; the capture's round trip); the twin's
    (the new kernel; a small flow learning four seconds of the walk; a rollout written and read back); lint.
  - Brainstorm: B332 to B337.

- Nov 29: THE REFERENCE AUDITED. Simon (with ControlOperators-main.zip): "We need to make sure our flow matching setup
  follows precisely the reference. Find differences between then and our code and plan. Are they all justified?"
  - READ, AS DATA (its own folder, nothing run): the whole reference - train.py's database, pose vector, autoencoder,
    latent and flow; networks.py's three networks; controller.py's frame, its feet and its IK; the control encoders
    and operators (the uncontrolled path); quat.py; bvh.py.
  - FOUND (section 8, "THE REFERENCE AUDITED"): five differences justified (j1 to j5), four not and fixed at once (f1
    the noise, f2 the optimiser, f3 the averaged weights, f4 the steps), six not and planned (u1 the autoencoder, u2
    the space the flow reads, u3 the network, u4 the time, u5 the feet, u6 the params buffer): KU7 to KU10.
  - BUILT: `zm.erfc`, `zm.geluExact` and its slope; the kernels `gelu_fwd`, `gelu_bwd`, `hashed_gaussian`,
    `adamw_amsgrad`, and `latGaussian` in `flow_noisy_conditions`; `kit_mlp.KitAdamW`; the kinematic flow on them.
  - TESTED: zimrmath's (erfc, the exact GELU); the twin's (the GELU kernels, the Gaussian draws, AdamW-AMSGrad against
    PyTorch's step, the kinematic flow's two); lint; the whole compile, the device kernels with it.
  - ASKED, TWO QUESTIONS: the autoencoder ("Port it, latent 256": V36); the budget - three experiments of 5 h (V37).
  - Brainstorm: B338, B339.

- Nov 29: THE PROOF FIRST - KU4 BUILT. Simon: "I want to prove quickly that a supermimic setup can use the result of a
  kinematic flow as the reference. Proceed in the most logical order."
  - DECIDED: V38 - the path from the flow to the tracker before the flow's fidelity; the queue's order the proof
    first (01 the flow's motion, 02 the clips, 03 the flow alone).
  - BUILT: KU4 (section 8): the recipe's reference and the flow's phase, the trainer's phase (the takes embedded, the
    budget, the rollouts copied onto Geno and written, read back on a resume), the flow alone, the trained clips apart
    from the judged on the CPU fleet and on the device (`robot.drawStartClip`, the blends, the lying frames); the
    sixth night's three recipes.
  - TESTED: the recipes and their dry runs' recipes; the starts' and the blends' draws with and without judged clips;
    lint; the whole compile; the portable trainer's dry runs on lavapipe - the flow alone, the flow's motion, the clips.
  - NEXT: the package (README, the batch files, the report's flow lines), then KU7 to KU10.

- Nov 29 (late): KU7 AND KU9 BUILT - THE FLOW THE REFERENCE's NETWORK AND STEP. Simon: "Continue. Turns out we still
  have lots of time before the next night. Continue working on the plan."
  - DECIDED: V39 - the rollouts sampled on the device, side by side; the host's sampler kept as the transcription.
  - BUILT: `kit_mlp.KitSkipNetwork` (SkipCatMLP on the kit, PyTorch's initialisation, the host's forward); the pose's
    statistics in the reference's normalised space (`normalise`, `denormalise`, `clipNormalised`, the spreads
    unfloored); the kernels `flow_reference_rows`, `flow_reference_gradient`, `flow_sample_begin`,
    `flow_sample_step`, `flow_sample_end` (`flow_noisy_conditions` gone); `KinematicFlow` on them - its settings the
    reference's (10 x 1,024), `RolloutShape`, `drawRolloutNoise`, `sampleRollouts`, `decodeRollout`; the trainer's
    phase sampling on the device; the trainer's params 2^24, its activations 7 x 2^26 (the buffers' struct under 4
    GB); the recipe's flow refused with no layer, or with more rollouts than a batch's rows; the tutorial's 13.11.
  - TESTED: the skip network's gradients against central differences; the two training kernels against the
    reference's step on the host; the walk's flow and its device rollouts against the host's sampler; the reference
    size inside the trainer's buffers; the pose statistics (102 still, 77 of them at rounding); the decode; lint; the
    whole compile; the layout of every recipe; the portable trainer's dry runs on lavapipe - the flow alone (its loss
    from 3.7 to 2.6 in 172 updates, two rollouts of 120 frames sampled on the device in 2 s), the flow's motion, the
    clips; THE FULL GATE.
  - THE GATE FOUND, AND FIXED: three device twin tests left behind by the playhead (a world placed by its frame
    alone, read now through its playhead): the twin's `setWorldClip` (the host's `Sim.setWorldClip`), the frame test
    holding a clip's last frame; and the blended bodies' kernel reading a world's reference before asking whether it
    blends - a twin with no clip underflowed its last frame - now the blend asked first, as every world outside a
    blend should be left. The tutorial's sync check given the sources its folds name (robotgpu.zig, the flow's two).
  - Brainstorm: B340 to B343.
  - NEXT: KU8 (the autoencoder, latent 256), KU10 (the feet), then the package.

- Nov 30: KU8 BUILT - THE FLOW IN THE AUTOENCODER's LATENT. Simon: "C".
  - BUILT: the kernels `autoencoder_reconstruction_gradient`, `autoencoder_latent_gradient`, `column_affine` and the
    chunked `stat_sum` (two padding words of the kernels' parameters become the losses' two weights);
    `kit_mlp.drawPytorchLinear`, `KitNetwork.writePytorchParams`; `character_flow.referenceBoneWeight`,
    `writePoseWeights`; `character_flow_kit`: `linearRate`, `drawPairs`, `AutoencoderSettings`, `LatentStatistics`,
    `PoseAutoencoder` (`init`, `upload`, `trainStep`, `recordLoss`/`readLoss`, `readWeights`, `encodeFrames`,
    `uploadLatentStatistics`, `decodeRows`), `decodePoseRollout`; `KinematicFlow` reserved in a layout it is handed,
    its frames of any width, its upload its own regions alone and its update count started over; the recipe's
    `FlowReference.autoencoder` and `flow_timing_updates`, the run's `autoencoder_log.csv`; the trainer's phase - the
    flow's update timed, the autoencoder trained for the count both take, every frame encoded, the flow trained on the
    normalised latents, the rollouts sampled and decoded on the device; the tutorial's 13.11 and 16.10.
  - TESTED: the loss kernels against the reference's losses; the pose weights; the walk's autoencoder and a flow over
    its latents, sampled and decoded on the device against the host's networks; the reference's two networks inside
    the trainer's buffers; the flow's tests on the shared layout; the sixth night's recipes; lint; the whole compile;
    every learning-kit test on the twin; the portable trainer's dry runs on lavapipe - the flow alone and the flow's
    motion whole (the autoencoder 168 and 307 updates, the flow as many, two rollouts sampled and decoded in under a
    second); the clips' run past its flow's phase, then stopped by this machine's memory (8 GB) as SuperTrack laid out
    the mirrored clips' 7,200 frames - the phase before it whole.
  - Brainstorm: B344, B345.
  - NEXT: KU10 (the feet: foot locking and two-bone IK after smoothing), then the package.

- Nov 30: B346 AND B347 ANSWERED (Simon: "Do you think it could make sense to use pca instead of the encoder, and
  also maybe try muon for optimising the flow?"): the paper read again for both - its d_z of 128, its "w/o Latent"
  (foot slip 0.249 against 0.960 cm), RAdam in its pseudocode and no optimiser ablation; Newton-Schulz's cost on the
  kit against the flow's update. THE PAPER AGAINST THE CODE noted under u1.
- Nov 30: KU11 AND KU5's FIRST MEASURES BUILT. Simon: "Ok for pca 128 as a test. Maybe disregard muon for now for
  flow? But it worked in instantmimic variants so i guess we should try eventually".
  - READ: the paper's measures (section 7, Table 1: the toe's displacement over the predicted contacts, raw output,
    no foot locking); zimrnum's `eigh` (cyclic Jacobi, columns the vectors, unsorted).
  - BUILT: `AutoencoderKind`, `PrincipalAxes` (`ofFrames`, `keptShare`, `writeParams`), `PoseAutoencoder` of either
    kind (`pca_variance_kept`); `MotionMeasures` (`addMotion`, `addMeasures`, the three reads), `Motion.ofRange`,
    `contactBones`; `RunFile.flow_measures`, `lab.FlowMeasuresLog`; the trainer's `flowUpdatesForBudget`,
    `appendMeasuresLine`, the phase's measures and its console lines by kind; run 02's flow the PCA of 128 (its
    header, run 3's); the tutorial's 13.11 (the linear latent, the measures, two folds) and 16.10.
  - TESTED: the measures on the walk and on two motions made to measure; the PCA's axes on the walk and its 24-axis
    autoencoder on the twin (above, KU11); the sixth night's recipes; lint; the whole compile; the portable
    trainer's dry runs on lavapipe - the PCA's flow alone, the reference's flow alone, and run 02 whole, the machine's
    memory holding it this time.
  - DEFERRED: B347, Muon for the flow (above).
  - Brainstorm: B348 to B350.
  - THEN KU10 BUILT, the same turn - THE FEET (the audit's u5, its last). READ: controller.py:430-781 and 905-1154,
    as data - the two-bone IK, the locking state, the cubic inertialisation's update and transition, the call after
    the smoothing, the heights from Geno_bind.bvh, the states fresh at a reset.
  - BUILT: `FootLocking`, `LegBones`, `FeetRig.ofSkeleton`, `CubicBlend`, `ToeLock`, `reachHeel`, `lockFeet`;
    `PoseDisplay` in `decodePoseRollout`; `RolloutNoise.lock_feet`; the trainer's rollouts shown with their feet
    locked, the measures' `feet_locked` column; the tutorial's 13.11 (the feet, a fold) and 16.10.
  - TESTED: the IK, the lock, the walk shaken through the locks, the walk flow's rollout read back with its feet
    locked (KU10 above); every walk test on the twin; lint; the whole compile; the trainer's dry run.
  - FOUND: the reference's release distance is 1 cm, its 0.2 m gating the lock; its toe look-at is none; the bind
    pose's floor 1.4 cm above this walk's right toe - B351, B352.
  - NEXT: the package (55b): the gate, every recipe's dry run, the zip.
- Nov 30: THE NEXT TEN WRITTEN (section 11; Simon: "Tell me what are the best possible 10 next steps we should do to
  progress on our plan"). B353.
- Nov 30: THE NEXT TEN's 1 TO 4 BUILT. Simon: "Ok proceed with the plan. Try to avoid testing too much because that is
  now very long". Tested as he asks: no new unit tests - the compile, lint, the dry runs on lavapipe, one gate.
  - BUILT: the curve (`FlowCurve`, `FlowCurveLog`, `curve_minutes`, `curve_seconds`; rollouts of a prefix of the
    room); the latent's fit (`jointGap`, `measureLatentFit`, `LatentFitLog`); the kept rollouts (`FlowRollouts`,
    `writeFlowRollouts`) and their views (`writeFlowViews`: six displays, `plantedToeHeight`,
    `FeetRig.withToeHeight`; the branches, `labelNearestTakes`, `countSwitches`; the pictures, `pictureOfMotion`);
    `--flow-views`; the report's flows (`ReportTexts` and `ReportRun` read the six files, `writeFlows`); the sixth
    night's README, run_sixth.bat and pack_results.bat (the svg files packed; the captures and kept rollouts left in
    runs\); the tutorial's 13.11 and 16.10.
  - CHECKED: the dry runs - the flow alone (every new file), run 02 (the PCA's flow, then the tracker); the views
    again from the kept rollouts with no device; the report over the dry runs' folders; a picture rendered; lint;
    doc-sync; the gate.
  - NEXT: the night (5), then W4.
- Nov 30 (afternoon): MORE OF THE PLAN INSIDE THE NIGHT's THREE RUNS. Simon: "We still have 3 hours we can work ...
  Please implement more of the plan and make the new things fit in the test." Nothing added to the night's hours:
  every new measure is host arithmetic at the flow phase's end, or on the curve's own samples.
  - BUILT: H1's audit (`auditFlowClips`, `addClipFeet`, `ClipAuditSums`, `FlowClipsLog`, the report's "ON GENO");
    B354 (`HeldRuns`, `addTransitions`, `TakeProjection` - the takes' axes built once for the curve and the views -
    `closestApproaches`, `FlowTransitionsLog`); B356 (`HeldRuns.Change.frame`, `steps_at_switch`); B357
    (`TakeProjection.nearestTake` and `mean_step`, the novelty and the strayed share in `flow_branches.csv`, the
    rebuilt takes' novelty as its floor in `latent_fit.csv`, `MotionMeasures.addFrames` - the raw slip and jitter
    near the takes and strayed from them - the strayed frames grey in the pictures); the curve's switches and
    novelty, its rollouts 20 s; the report's curve lines and its novelty beside the floor; the views and the audit
    no longer able to stop a run - a failure is said, and the tracker goes on.
  - FOUND: every pair of the minute's clips comes within 2.6 of the takes' steps (dance-walk 1.7, get-up-run 2.6):
    the data offers every branch somewhere - B354's question becomes where and how often, B356's.
  - CHECKED: the dry runs - 01 whole (the flow, then the tracker on its rollouts, judged); the flow alone after each
    change; the views again offline (the same branch graph); the report over the dry runs (a run of the earlier files
    read with its missing columns left out); a picture rendered; lint; doc-folds; doc-sync; the gate.
  - BRAINSTORM: B356 to B358.
  - NEXT: the night (5), then W4.
- Nov 30 (15:10, Simon: "C"): TWO FAULTS FOUND AT THE NIGHT's OWN COUNTS, before it ran. The dry run had made two
  rollouts where the night makes eight, so run 01's tracker had never held the night's clips.
  - FOUND AND FIXED: (1) run 01 holds 12 clips - the minute's four, then eight rollouts - where the tracker's
    progress kept 8 (`SuperTrackProgress.most_clips`, the minute's four and their mirror images): an assert at the
    tracker's start, two hours into the night, taking the queue and runs 02 and 03 with it. Now 4 x 2 +
    `FlowReference.most_rollouts` (24), the recipe checked against it. (2) The ways' probe took "twice the judged
    clips or more" for "the mirror images follow": in 01 it would have probed rollouts 00 to 03 as the clips' mirror
    images. Now the run's own count (`mirrored_clip_count`, `JudgementSnapshot.mirrored_count`).
  - THE DRY RUN AT THE NIGHT's COUNTS: it now makes the recipe's rollouts, two seconds each - 01's tracker held its
    12 clips on lavapipe and was judged. `--layout` measures a flow run with stand-ins as many and as long as its
    rollouts (`placeholderRollout`): 01 at its 32,400 frames - the simulator's model_f 31.9 of 33.6 million floats
    (95 %), the activations 369 of 470 million, the replay's ring 297 of 336 million: it fits, the model's table
    nearly full - nine rollouts of a minute would not.
  - CHECKED: the dry runs (01 twice, at its eight rollouts); `--layout` on 01 and on the first run's recipe; lint;
    the lab's recipe tests (12 of 12); the Windows build. NOT RUN AGAIN: the full gate - a restart of this machine
    cut it, and the launch was near; the gate of 14:33 had passed on everything but these fixes. The next package's
    gate covers them.
  - PACKED: `sixth_night_v2.zip`, the package the night runs.
- Nov 30 (16:17, the sixth night started): THE NEXT FIFTY TURNS WRITTEN. Simon: "Ok i am starting the night run. Now
  look at the plan for the next 50 turns. Lets find the best way to progress along our project. We want to find the
  true best way to merge all these ideas together. Look at the brainstorm items, and all the remaining work. We want
  the skip model, the planners, the student pd target flow, all new ideas together. Make the best possible plan for
  the next 50 turns" (PRMF attached again).
  - READ: PRMF again, whole; this file whole; the annex's stages, data and budget; the nights' recipes; the kit's
    student flow and its settings; the trainer's run files.
  - FOUND WHILE READING: no run keeps a flow's weights - the sixth night's three flows end with the night (V41); the
    takes are on the night's machine, 77 of them (the annex's 1.3; Q7); the tracker's buffers are near their sizes
    with eight rollouts (R4).
  - WRITTEN: section 11's last part - the merge as one loop; a day's rules; eight blocks of six turns, N7 to N14,
    each with its night, its bars and what would change the plan; the links' calendar; the bench; the cut order;
    where every open step and brainstorm item went; six risks. L7 and L8 (section 1); S6 and the twins (section 6);
    the tracks' orders (sections 9 and 10); V40 to V47 proposed and V35 superseded, Q7 and Q8 open (section 13).
    Nothing built; no code changed.
  - BRAINSTORM: B359 to B384.
  - NEXT: the fifty's turn 1 - the sixth night read.
- Nov 30 (16:52, Simon: "Proceed"): THE FIFTY's TURN 2 BUILT WHILE THE SIXTH NIGHT RUNS - the files, out, and the
  host's side of W4. "Proceed" taken as V40 to V47 agreed (section 13). Turn 1 waits for the night's files.
  - BUILT, THE FILES (V41's note): `kit_mlp.NetworkFile`, named blocks with their shapes; `flow.znet`, written once
    a flow's phase has trained, and a flow started from one (`task.reference.flow.start_from`: the autoencoder as
    the file has it, the flow trained on for the phase's hours, 0 allowed; a dry run reads the other run's dry
    run's file); `tracker.znet`, written with the state at every save (`Resident.exportTracker`), and
    `Resident.importTracker`.
  - BUILT, W4's HOST SIDE (section 5's note): the way's code and its four directions, held through a drift; the
    body's mirror of an action; the coded ways; the promise; the potential's rates from the clips.
  - FOUND: (1) A PROMISE MUST COUNT THE BODY - home promised nothing left from any distance; it now reads the body
    where it is. (2) THE ROBOT's SHOULDER IS THREE HINGES NOT AT RIGHT ANGLES: a mirrored axis is solved for on its
    partner's axes, not projected. (3) THE CODE's DIRECTIONS ARE PART OF WHAT IS TAUGHT: one fixed seed, never a
    run's. (4) A SLOW AVERAGE A FILE LACKS begins at the file's live weights: left at the reader's starting weights
    it would be the judged policy for thousands of updates. (5) A START FILE IS SHAPED FOR ITS NIGHT: a dry run
    cannot read it, and reads the file its source's own dry run wrote - the package's dry runs go in the runs'
    order.
  - CHECKED: the codec (a block back to the bit by its name and shape, refused otherwise); the tracker's file
    between two learners on the twin - other step size, seed and normaliser, a world average and a skip model the
    file's learner never had: the first learner's action bit for bit, every block back unchanged, the average begun
    at the live world model, a narrower policy and two broken files refused with nothing written. THE FLOW's FILE
    ON LAVAPIPE: a run started from run 03's file with no hours and the same seed samples THE SAME ROLLOUTS, BYTE
    FOR BYTE, and writes the same file again; another seed's rollouts differ; an hour more trains on and its file
    differs; a narrower network is refused by its block's name. The mirror, the code, the coded ways, the
    promises, the rates and the rule's own test (5 of 5); the lab's flow recipes with the new rule (7 of 7); lint;
    doc-folds; doc-sync; the portable trainer; a tracker's dry run writing `tracker.znet`.
  - NOT RUN: the full gate - none since 14:33, the night's two fixes and this turn's code each under its own tests
    and dry runs; turn 6's package runs it. The Windows build: with the package too.
  - BRAINSTORM: B385 to B392.
  - NEXT: turn 1 when the night's files come; then turn 3, W4 on the device (its first piece: the body read back).
- Nov 30 (18:30, Simon: "We will receive results in about 10 turns. We can continue to work in the meantime. Study
  this version of prmf that includes skip model and lerp state and action to be more in velocity space. Compare with
  what we are doing, maybe improve the plan. I feel we spend too much time testing. Lets pick up the speed and write
  more code between each test. And find which tests are too long and try to reduce them somehow?"): PRMF's NEW
  VERSION READ AGAINST THE CODE; THE TESTS' COST MEASURED AND CUT; TURN 3's HOST PIECES BUILT IN ONE BATCH.
  - PRMF (section 2's last part): its two heads, its projection and its mixed rollout are v5's kit, built and run
    in the first nights; V9 set them aside for the normed model and the reward as the loss, and nothing in this
    version argues for going back (the mixed rollout PARKED with what would bring it back, section 12). Its lerp
    of the action from the measured joints is our filter with another anchor - and a servo six times softer, which
    the tracker must not have. Its one lever for us is the student's: what a network's error costs under each
    form of command (V48, PROPOSED as a twin, Q9 ASKED; B403 measures it from records first).
  - THE TESTS (V49): the compiler and the judgement were the cost. A named test compiled in Debug through LLVM, 56
    s where ReleaseSafe took 5.5 min; a tracker's dry run 2 min 54 s where it took 24.6 min (its judgement at its
    smallest, B393). One test pass a batch; the family and the gate at a package.
  - BUILT, IN ONE BATCH, ONE PASS: the dry run's judgement (`JudgeSchedule.starts_seconds`); Geno's mirror - found
    in the pose where a body is its own image (`ActionMirror.ImagePose`), measured by `imageGap`; the trainer's
    rates and directions (`potentialAtTheClipsRates`, `wayCodeDirectionsOf`); the body read back (`WayBody`,
    `codedWaysFor`, `wayPromiseFor`).
  - FOUND: (1) GENO's REST POSE IS A CAPTURE's, no mirror image of itself: partners matched at rest would have
    been refused or wrong; with the balls turned back his frames mirror exactly (5e-7) and his bodies to 3.0 cm.
    (2) THE GET-UP RISES IN 3.70 s, not the recipes' 2.50: every potential so far ranked a lying body a third
    too near home in time. The walk is the recipes' 1.20 m/s. (3) ZIG's OWN DEBUG BACKEND FAILS on the robot's
    root (a compiler fault); through LLVM it compiles in 36 s. (4) THE CODE's DIRECTIONS HAD A PART ALONG THE
    LIMBS' STIFFNESSES, where a planner's candidates draw no noise: their codes would have read short of a
    standard normal. The directions now lie in the joints' offsets alone - changed before anything was taught
    under them. (5) THE MIRROR's POSES ARE TRIED BONES FIRST: a capture's rest pose near enough its own image
    would have paired, and carried its lopsidedness into the map.
  - CHECKED, once: lint; the five ways' tests and Geno's mirror (6 of 6); the lab's recipes (5 of 5); the portable
    trainer; the fifth run's plans recipe dry-run - the rates and the code's line said, every judge and probe
    taken, the tripwires holding, `tracker.znet` written.
  - NOT RUN: the family in ReleaseSafe, the gate, the Windows build - turn 6's package.
  - BRAINSTORM: B393 to B403.
  - NEXT: W4 ON THE DEVICE, one batch (section 11's turn 3, steps a to f); turn 1 whenever the night's files come.
- Nov 30 (19:46, Simon: "Do as you recommend. For the skip model, i think i agree with parking it for now. But i
  think we should continue investigating a lerp projection model. This will make the model more velicity like, and i
  strongly think it could help. Maybe just a 3 step projection? That we could lerp 1/3 with the current state to
  advance? My intuition tells me that such a model cannot do worse than a normal next state model...."): Q9 DECIDED
  (V48: the twin); THE MIXED ROLLOUT PARKED, AGREED; THE PROJECTION INVESTIGATED - READ IN THE CODE, MEASURED ON THE
  CLIPS, BUILT AS A RECIPE's CHOICE, AND ITS BENCH WRITTEN (V50).
  - FOUND IN THE CODE: v5's projection was the OFFSET form - the heads say P - z - and with the change in units of
    its spread the K cancels (`stepScale`): that model is the one we run. The intuition is right for it, and it is
    already ours. What was never run is the projected STATE: the network says where the state is heading, and
    each step keeps only part of the state before - a leak.
  - MEASURED (robot_geno's new test, the minute's clips): each kind's own pace, the decisions its typical change
    takes to cover its spread - angular velocity 1.7, velocity 2.5, rotation 5.9, position 9.1, up 21, height 25.
    SIMON's 3 IS THE VELOCITIES' PACE. At 3 for all, the network's error weighs 3 times as much on a position's
    change and 8 times on a height's as it does today.
  - BUILT, ONE BATCH: `world_output` (`.change`, `.projected_state` with `projection_steps`,
    `.projected_at_own_pace`); the kernel's flag (`lat_advance`) and `lat_anchor_statistics`; the kit's `anchor_at`,
    the residual path at the kept share (`carryStateGradient`); the learner's statistics after every fold; the
    tracker file's shape with the output; the state file's layout ZSTSTA32; the lab's refusals; the trainer's line;
    the kernels' check at every run's start with the new kernel and the projected step.
  - CHECKED, one pass: the kit's rollout and every gradient against zimrnum with a projected state (states to
    6e-7 of 2.4, gradients to 1e-7 of 0.2), with goal columns too; the policy's gradient through a projected
    state its loss's slope; the learner's three blocks from the affine and the change's spreads, and its loss
    falling over 96 updates for the three outputs; the lab's recipes (13 of 13) and the bench's three (their dry
    runs taken); lint; the trainer; the bench's three dry runs on lavapipe, the kernels' check passing with the
    new steps.
  - ON THE HAND-KEPT TRAINER (160 transitions - a toy, not evidence): the loss after 96 updates, in the change's
    units for all three - the change 0.49, projected 3 on 0.34, at own pace 0.29. A projected state starts under
    the change there (0.42 against 0.54): on bounded features "heading to the mean" beats "nothing moves" (B404).
  - BRAINSTORM: B404 to B410.
  - NEXT: Q10 - the bench in the machine's day, if Simon launches it; W4 on the device, one batch, either way.
- Nov 30 (20:31, Simon: "Ok lets not worry too much about the tests we will do in the next night, we have many turns
  before that. Lets work on getting as far as possible in the plan. And review as you go, and write understandable
  code. Proceed"): Q10 LEFT FOR LATER, as Simon says. THE FIFTY's TURN 3 BUILT: W4 ON THE DEVICE (section 5's note).
  - BUILT: `PlannerWays`, `WayStand`, `Sim.readWayStands`, `prepareWays`, `orderCandidateWays`, `orderChosenWays`,
    `observeWorld`; `Planning.takes_best` and `bestAlone`; the trainer's replan calling the three steps;
    `lab.Teacher.ways` with its two refusals; the trainer's ways and their line.
  - FOUND: (1) THE CODE MUST BE HELD, NOT READ - a plan of knots read at one knot gives other codes at the others.
    (2) A WORLD's WAY OUTLIVES ITS PLANNING unless sent home: a return dropped from the planners would walk its way
    past home. (3) A CANDIDATE GIVEN A WAY READS A STALE GOAL until observed again; so does its planner - both are.
    (4) THE TEST's LYING FRAMES ARE THE MENU's: the get-up's lowest root is not its lowest head - the scene asks the
    menu which frames lie.
  - CHECKED, one pass: lint; the lab's teacher checks; vk-host-test "robotgpu ways" on the twin and lavapipe (every
    count as section 5 says, the planners where their best ended to the bit); doc-folds and doc-sync; the trainer;
    THE FIFTH RUN's PLANS RECIPE WITH WAYS, dry-run on lavapipe: 2 min 51 s, the tripwires holding, and over its
    nine rounds the planners coming back lived 35 rises, 1 home and 27 kept ways - no walk: the dry run's returns
    lie, and a walk is offered to a body on its feet.
  - NEXT: turn 4 - the replans' order (wide, committed, the rule's way first, a stuck return given up), the way
    record, W5's thirds.
- Nov 30 (23:17, Simon: "C"): THE FIFTY's TURN 4 BUILT - W4's REPLANS AND THE WAY RECORD (section 5's note); W5
  moves to turn 5, first.
  - BUILT: `track.ruledWayFor`, `wayCodeOfAsked`, `WayCode.normalOfShare`, `drawWideCodes`, `offeredWayKinds`,
    `WayMenu.sideOf`, `WayReplans`, `WayOrigin`, `WayRecord`; `PlannerWays.Commitment`, `ReturnProgress`,
    `noteProgress`, `holdInKnots`, `commit`; `Planning.choice_bonuses`, `bestWithBonuses`; `WayStand`'s return;
    `PlannerReading.is_progressing`; `CandidateRecording.ways`; `lab.Teacher.way_replans`; the trainer's line.
  - FOUND: (1) THE RULE AND A COMMITMENT AGREE BY CONSTRUCTION: the rule read with the committed kind as the kind
    under way says keep, so candidate 0 is both the rule's way and the way kept - they part only where the rule would
    leave the way (down while walking, near while on a way), and then both are scored. (2) A COMMITMENT NEEDS ITS
    RETURN'S IDENTITY: a world reset between two replans into another lane start is in an aftermath again; its
    episode number says it is another return. (3) THE MIDDLE KIND's THIRD HOLDS ONE WHOLE PART of seven, not two:
    a wide draw of seven pairs covers every kind on both sides, once at least.
  - CHECKED, one pass: lint; the CPU test; vk-host-test "robotgpu ways" with its committed second replan and three
    host tests, on the twin and lavapipe; doc-folds and doc-sync; the trainer; the plans recipe with ways, dry-run on
    lavapipe: 2 min 48 s, the tripwires holding; over its rounds the chosen ways came from the rule 10, kept 4,
    varied 4, drawn 20 and as they were 25 times, and the committed replans switched once in 22.
  - NEXT: turn 5 - W5's thirds, then J0 and J1 inert; turn 1 whenever the sixth night's files come.
- Dec 1 (00:18, Simon: "The reason our planners exist is so that our deterministic policy and later our flow policy
  can return from slightly bigger perturbations than what is possible with basic supermimic ... We should limit the
  total budget we give to planning to between 10 and 30%. Our real goal is to use a database of getup animations and
  train a flow on them. Plugging the perturbed state in the flow will give a getup ... Maybe tweak the plan, and
  continue."): V51 DECIDED. THE PLAN RE-CENTRED AND THE BUDGET BUILT.
  - THE PLAN: section 1 (GOAL I re-centred, L5's new bars, L1 as the helper's), section 11's head (the order from
    Dec 1: the budget, W5 in halves, the package, N7 with its kinematic get-up run, then the get-up database, H2,
    the slots, the live get-up, N8), section 12 (Track J parked, W5's unchosen third, B411 to B416), section 13
    (V51, Q11 the get-up database), section 14 (B417 to B421, the get-up flow's first questions).
  - BUILT: `lab.PlanningBudget`, `lab.planningShareOf`, the teacher's refusal (last of its checks; planners alone
    exempt), `Teacher.planning_budget`; the trainer's two lines - the recipe's share at its start, the replans'
    share of the rounds' time with each progress line. The tutorial's `#planningbudget`.
  - FOUND: the share counts the planners that plan around the policy - the trouble planners where a run chooses
    them: the first run's recipe, 32 planners of which 8 plan after the servo's phase, is a tenth, not a half. Every
    recipe of the past nights is inside the budget but the planners-alone searches, which it exempts.
  - NEXT: turn 6 - W5 in halves; turn 7 the package; turn 1 whenever the sixth night's files come.
- Dec 1 (02:08, Simon: "We will choose the anims later. C"): Q11 DEFERRED; TURN 6 BUILT - W5 IN HALVES, AND THE RULE
  TAKES THE REST (section 11's turn 6 note).
  - FOUND: (1) ONE ROUND TRIP READS EVERY CHARACTER: the stands' read-back already brought every world's arrays; the
    planners' stands are now a slice of every character's, read once in `prepareWays`. (2) WITH THE RULE GIVING
    EVERY PLANNERLESS RETURN A WAY, SENDING A PLANNER's WORLD HOME IS WRONG: it would cut a way the rule then begins
    again. The rule, read with the kind under way, keeps it and ends it at home. (3) THE BOOKS AND THE WAYS DRAW THE
    SAME HALF from the run's seed, the world and the episode - the fleet's `start_groups` is what both read.
  - NEXT: turn 7 - the package for N7 (the budget at a fifth, the lane, ways in halves, the kinematic get-up run);
    turn 1 whenever the sixth night's files come.
- Dec 1 (07:19 and 07:22, Simon: "Wait until i tell you before making a test package for a night ... i will ask for
  it only at 16h30. What do you think we should work on today? What's the real next priority?", then "Yes proceed.
  The results of night 6 will be available soon."): the package waits; the day goes to the real goal's two halves
  that need no night - THE GET-UP READ KINEMATICALLY, AND THE PERTURBED STATE INTO THE FLOW (section 11's turn 7
  note; V52, V53).
  - FOUND: (1) A FIXED BAR READS THE ACTORS AS FAILING: from the dry run's lying frames the takes themselves rise in a
    median 7.4 s; the bar is now each take's own rise, read on from the same frame, and 2 s (V53). (2) A FLOW THAT
    JUMPS TO STANDING PASSED THE OLD BAR: the untrained flow "rose" in 0.0 s from all eight starts; it now reads TOO
    FAST - and, one step earlier, BEGAN STANDING: its decoded first frame was already upright, the untrained code
    holding no lying pose. Three readings that the old bar folded into one. (3) THE COPY RUNS BACKWARDS EXACTLY:
    every turned capture joint is a body, so the positions give back the turns; H2's second layout, planned for the
    perturbed state, is not needed (V52). (4) A BODY's STATE IS A WINDOW: the flow's frame smooths the simulation
    bone over 61 frames and differences the velocities - a live body hands the flow its last 61 frames or more, and
    its present is the filters' edge (B429).
  - NEXT: the sixth night, when its files come (03's flow probed from its file - its first reading of a trained
    flow's get-ups); the live get-up's pieces (B425's gauge on a simulated fall first); turn 7 at Simon's word.
- Dec 1 (08:01, Simon: "C"): THE GET-UPS FROM SIMULATED FALLS BUILT (section 11's turn 7 note): the limp fall, the
  trainer's second probe, the start gap in both (B425's gauge); B430, B431.
  - FOUND: (1) A LIMP GENO LIES IN UNDER FOUR SECONDS: from the get-up take's first frame, shoved, the head ends at
    0.12 m and the root at 0.02 m/s - the window of a fall is a still body's, its last frame a body at rest. (2) THE
    TAKES' BAR FROM EVERY LYING FRAME, NOT FROM THE STARTS: 38 readings where there were 8; the dry run's median
    rise is 6.1 s (7.4 s from the eight starts alone). (3) THE DISK: the build cache had grown to 25 GB of 27; it was
    cleared (a cold build costs the same three minutes - the trainer is one compilation).
  - NEXT: the sixth night when its files come; then the live get-up's machinery (the slots, turn 11) toward N8; turn
    7 at Simon's word.
- Dec 1 (08:28, Simon: "C"): THE FLOW's GET-UPS AS THE RULE's RISES BUILT (V54; section 11's turn 7 note): baked
  from the simulated falls, held past the trained clips, risen by when `teacher.rise_from` says; B432 to B435.
  - FOUND: (1) THE SLOTS CAN WAIT: baked get-ups need no rewritten table and no record's generation, and the rule
    already chooses a rise by the lie nearest the body (V54). (2) TWO RULES HELD THE RISE: the fleet's `ruledWay`
    kept its own copy of the rise beside `ruledWayFor`'s; the new test caught it, and both read `bestRise` now. (3)
    THE DEVICE's UNIFORM HAD A FREE WORD beside `first_trained_clip`: the trained clips' end costs the shader nothing.
    (4) A FLOW-THEN-TRACK DRY RUN IS KILLED FOR MEMORY ON THIS MACHINE - the sixth night's run 1 too (B435); a
    build of last night's tree to bisect it was refused here (an extracted archive), so the cause stays open.
  - NEXT: the sixth night when its files come; B435; turn 7 at Simon's word - N7 can carry a run with the get-ups as
    ways (`getup_ways`, `rise_from = flow`) if he wants the physics' answer a night early.
- Dec 1 (09:39, Simon: results_3.zip): TURN 1 - THE SIXTH NIGHT READ (section 4): it tracked nothing. Every start of
  01 and 02 ended by the queue "for its silence" as its flow finished training, eight starts, each training again
  from nothing; 03 never began. V55 BUILT the same hour: the flow's phase says its progress every five minutes, the
  queue hears any speech. The two flows' curves read: the autoencoder's latent rebuilds the takes 20 times closer
  than the PCA's, its flow slips 12% less and jitters 40% less, and never changes clip in 20 s; the PCA's branches
  0.75 times a minute. N7 PROPOSED AGAIN around the flow (section 11).
  - FOUND: (1) A DRY RUN CANNOT SHOW AN HOUR's SILENCE: the night's three dry runs passed in five minutes (B438).
    (2) THE QUEUE's WAIT ON THAT MACHINE ran until the trainer spoke: a truly hung trainer would hold the night
    (B436). (3) A RESTART TRAINS ITS FLOW AGAIN FROM NOTHING (B437).
  - NEXT: the package at Simon's word (16:30) - N7 as he chooses; B437 if the day allows.
- Dec 1 (11:23, Simon: "C"): B437 BUILT - the flow's checkpoints and the start that resumes from them; B435 measured.
  - FOUND: (1) A RESUMED FLOW TRAINS FOR THE TIME LEFT, NOT THE UPDATES LEFT: the uninterrupted phase shares its
    budget between the two networks, the resumed gives what is left to the flow alone - more updates than planned,
    the same hours. (2) B435 MEASURED: the flow-alone dry run's process peaks at 2.4 GB, the get-up probes 0.3 of it;
    the planners' recipe without a flow at 5.8 GB - together over the sandbox's 8, so a flow-then-track recipe's dry
    run here is its flow phase alone and the tracker's alone. The night's machine is not this one.
  - NEXT: the package at Simon's word (16:30).
- Dec 1 (12:07, Simon: "C"): THE GET-UP PROBES SHARPENED AND THE BAKED GET-UPS AUDITED: B426 measured, B429's probe,
  B431, B432 and B433 BUILT; the flow's rise checked on the device; B439 to B442.
  - FOUND: (1) THE UNTRAINED FLOW SNAPS: its starts' fastest joint in their first quarter second is 15 to 21 m/s, the
    takes' 0.94 m/s from their lying frames - the measure tells a flow that jumps from one that moves. (2) ONE BAR
    FOR ALL FALLS HID THEIR SPREAD: each held to its nearest risen lying frame, the dry run's falls got bars of 1.0 to
    8.4 s; the median gave 6.1 to all. (3) THE COPY's GAP IS NO AUDIT FOR A GET-UP: the copy's rotations are exact,
    its gap the skeleton against Geno's bones - the untrained rollouts' 1.0 cm against the clips' 0.58 says nothing a
    tracker meets; the audit reads the feet, the jumps and the joints' ranges. (4) THE FLOW's RISE RUNS ON THE
    DEVICE: the ways scene with the cut get-up held twice gives the lying character its rise on the flow's copy, on
    the twin and the device alike (B433). (5) B435 IS THE SANDBOX's: the sixth night's 01 dry run passed on the
    night's machine to round 9.
  - NEXT: the package at Simon's word (16:30); B439 (the rises' returns by source) if the day allows.
- Dec 1 (12:45, Simon: "Start soon working on the parts of the plan that are not related to the planners. I feel we
  should move on to other subject. We have time to start new topics"): THE PLANNERS SET ASIDE; the order's
  non-planner path taken - the get-up database (turn 9), the slots (turn 11), the live get-up (turn 12), N8; the
  student after. TURN 9 BUILT, in the flow's own space (section 11's note); B443 to B446.
  - FOUND: (1) THE DATABASE NEEDS NO FILE OF ITS OWN: a take is read and prepared in seconds, and in the flow's own
    space (V52) there is no copy onto the ragdoll to keep - the recipe names BVH takes and the phase reads them. (2)
    TWO LAFAN1s IN THE REPOSITORY: the minute's takes are LaFAN resolved (Geno's skeleton, 60 fps, fingers dropped
    on reading); the subject-5 takes are LAFAN's own 22 bones from Holden's motion-matching database - refused by
    the skeleton's check, as they must be. (3) EVERY READER OF THE TAKES TAKES THE DATABASE WITH NO CHANGE but the
    fixed counts: the takes' table, the latent's fit, the measures, the probes - the ranges were already a list.
  - NEXT: the slots (turn 11); the package at Simon's word (16:30) - N7's flow runs may name LaFAN resolved's get-up
    takes as their database.
- Dec 1 (13:41, Simon: "C"): TURN 11 BUILT - THE SLOTS (section 11's note); B447 to B449.
  - FOUND: (1) A SLOT NEEDS NO CAPACITY: a clip of fixed length, a shorter get-up held at its last frame, changes
    nothing in the packing, the device's counts or the clock - only frames are written. (2) THE LEARNER READS THE
    REFERENCE THROUGH THE CLOCK: a record keeps the rows its reference was at, not their numbers; a rewritten slot
    rewrites its old records' references, so the slots' books must age a slot out of the ring before it is written.
    (3) THE FLOW CANNOT SAMPLE DURING TRACKING AS IT STANDS: its phase runs on the learner's pipe before the learner
    lays its buffers out, and the learner's take the same places. A live get-up needs the flow's two networks laid
    after the learner's on the same pipe, read from the phase's own file (`flow.znet`) - turn 12's first piece.
  - NEXT: turn 12 - the flow kept beside the tracker, the slots' books, the live get-up's loop; the package at
    Simon's word (16:30).
- Dec 1 (15:09, Simon: "Review recent code carefully"): THE DAY's CODE REVIEWED, read again from the files.
  - FOUND AND FIXED: (1) THE RISES BY KIND OF START READ THE WRONG CHARACTER (B433): both counts indexed the
    fleet's start kinds - a character's book - with the simulator's world, and the characters' worlds come after
    every candidate's (`Planning.candidateCapacity`, 128 with 8 planners of 16): each rise was counted under another
    character's kind, and past the last 128 characters the read left the fleet's array. Now the world less the
    characters' first; the ways scene's books give the ruled character a fallen start and the planners drifted ones,
    so a count under another world's kind fails it (its fleet holds every world, which hid the slip). (2) A SLOT's
    FRAME COUNT WAS TRUSTED: a clip rewritten with more frames than it was made with would have been written over
    the next clip's rows in the simulator's tables and the learner's, and over the next clip's roots. The fleet now
    says what each clip was made with (`Fleet.madeFrameCount`, from its roots' places) and the three writers assert
    it; the simulator's first frame for the clip is read from there too, not summed again from the clips as they
    now are. (3) THE DRY RUN's AUDIT WAS SAID OPEN: a slack of a million opens the slip and the jump, but the range's
    bar - the motion capture's none - stays none; the comment says so. (4) A DATABASE TAKE's NAME WAS HELD TO 256
    BYTES by a fixed buffer; now its own allocation.
  - READ AND SOUND: the audit's measures are the clips' audit's own (the slip over the feet-down samples, the range
    over the audit's frames); the falls' nearest lie is sought in the space the projection was made in (the
    normalised table); the edge's window slices a take frame-major as takes are stored, and a prepared take keeps its
    frame count, so its rows are the raw take's frames; the bake's refusal frees its clip once; the takes' error
    paths free in order; the tables' making split by clip writes what it wrote (the kit's 85 tests).
  - TO WATCH (N7): the audit refuses a get-up with any hinge past its range - the motion capture has none - and a
    trained flow's knees may overshoot by a degree in a deep crouch; the phase's line says how many were refused for
    which measure, and a run that bakes none rises by the motion's get-up alone.
  - CHECKED: lint; the kit's tests (85 of 85); the lab's (394, 88 skipped by the filter's build); every robotgpu
    device scene (68) on lavapipe; the trainer; a dry run with the database.
- Dec 1 (16:09, Simon: "Ok lets build the best possible nightly run. Lets make one big 8 hour run that tries to do
  everything, and 2 3hour ablations that we should learn from. Here are the getup anims we should learn the flow and
  the tracking for." - five LaFAN resolved takes: fallAndGetUp1 of subjects 4 and 5, fallAndGetUp2 of 2 and 3,
  fallAndGetUp3 of 1): THE DATABASE TRACKED; N7 PACKED (section 11).
  - BUILT: (1) THE DATABASE IN THE TASK (`GenoRunTask.getup_database`, `GetUpDatabase`): a folder, its takes, and
    `tracked`; checked once for the run (a folder for takes, every take named, at most 16, a tracked one SuperTrack's
    with takes); the flow's `FlowTakes` reads it as before. (2) TRACKED: `makeDatabaseClips` copies each take's cut
    onto Geno as the minute's clips were baked, rests it on the floor, its mirror image beside it where the run
    trains the minute's; `RunClips` holds them after a flow's rollouts and before its baked get-ups, trained.
    (3) THE RULE RISES BY THEM: `WayClips.database_rises`, each with every frame it lies on (`riseClipFramesOf`, the
    flow's get-ups' list made the same way); `bestRise` searches them with the minute's get-up as the motion
    capture, a tie the minute's. (4) A RECIPE's PATH RESOLVED ON PAPER (`resolvedPathIn`): "../../getups" and
    "../01_everything/flow.znet" joined to the run's folder with every ".." taken out before a file is opened - no
    night had climbed out of its run's folder on Windows. (5) THE DESKTOP SIMULATOR's MODEL TABLE 512 MB (1 << 27
    floats, 136,000 frames). (6) THE PROGRESS's CLIPS: the flow's rollouts and get-ups, and the database's 32.
  - FOUND: (1) EVERY TAKE BEGINS AND ENDS STILL - the actor's binding pose, 133 to 236 frames at the start, 7 to 215
    at the end; the cuts begin 27 to 37 frames into the motion and end a second before the still end. (2) THE
    MINUTE's GET-UP IS fallAndGetUp2_subject2's FRAMES 240 TO 1,320, found by matching its first and last frames to
    the take's (exact to the file's rounding); the database's cut of that take begins at 1,320. (3) THE DATABASE
    TRACKED IS SIX TIMES THE SIMULATOR's OLD TABLE: 86,396 frames with the mirror images beside the minute's 7,200 -
    120.7 million of the table's numbers with run 1's 24 get-ups at their longest, where the table held 33.6. (4) "NO
    PLANNERS" REMOVES THE WAYS: the rule's ways run inside the planners' machinery, so the ablation asked at 16:09
    became the flow's get-ups against the motion capture's (02 against 03), everything else equal. (5) THE COPY TAKES
    THE FULL TAKES AS THEY ARE, fingers and all: the dry run's ten clips were copied from them and tracked, so no
    trimmed file is needed. A clip copied from the take's frames 240 to 1,320 against the minute's baked get-up -
    the same frames through the trimmed file - is the check not yet made (B456).
  - CHECKED: lint; the lab's recipe tests (the seventh night's with the third, fourth and sixth) and its database
    test; the kit's rises as ways (the flow's and the database's, 2 of 2); the dry runs through the queue of three
    checks on this machine - run 1's flow alone and run 2's from run 1's file (the database cut to 300 frames a take,
    the folder and the start resolved), run 3 whole but its takes cut to 900 frames (10 clips, 16,200 frames, the rule
    rising by 10 of the database's clips); `--layout` of the three recipes at the night's sizes with the whole
    database - run 1 and 2: 42 clips, 122,396 frames, the model table 120.7 of 134.2 million, the activations 418 of
    470, the ring 300 of 336; run 3: 18 clips, 93,596 frames, 92.3 and 403 million - the copy of the database in
    10 s; the Windows trainer.
  - NOT CHECKED HERE: a flow-then-track dry run (B435, this machine's memory) - the night's queue dry-runs run 1 whole
    on its own machine first, and starts nothing unless it finishes.
  - NEXT: N7 read; turn 12, the live get-up, toward N8 - from 01's flow and 01's tracker.
- Dec 1 (17:34, Simon: "The night run is started. What should we do during this time? We have around 15 turns.
  Testing and building takes a very long time now. We should limit that."): THE FIFTEEN TURNS WRITTEN (section 11,
  after N7 as packed): the live get-up in five code turns, two test passes, N7 read, N8 packed, five kept free;
  each code turn checked by analysis alone (B461). B457 to B461.
  - FOUND: (1) THE TRACKER's FILE IS WRITTEN AND ITS READER EXISTS (`tracker.znet`, `Resident.importTracker`), but
    no recipe reads it: a run starting from another run's tracker is one wiring away. (2) THE LIVE GET-UP NEEDS NO
    DEVICE HISTORY if it begins from a still lie (B457). (3) THE SLOTS CANNOT SERVE EVERY FALL at the ring's span
    (B458): a share, the rule the rest.
  - NEXT: turn 1 of the fifteen - the check step and the design.
- Dec 1 (17:46, Simon: "I agree. Also, note that unconditional flow will not really generate get up. We need to
  somehow condition on having the head higher than some threshold one second in the future, or something like that,
  right?"): TURN 1 OF THE FIFTEEN BUILT - `geno-trainer-check`; THE RISE CONDITION DESIGNED (B462 to B464) and the
  turns re-made around it (section 11: the condition turn 2, its warm start with the flow beside the learner turn 3).
  - FOUND: (1) THE TRAINER's ANALYSIS IS SECONDS: 9 s from cold, 2.5 s after an edit, a deliberate type error found
    - the four minutes of a trainer build are code generation. (2) THE FLOW's INPUT ROW IS [z_bar | condition | t]
    in four kernels with the time at 2 x width: a goal of g numbers moves the time to 2 x width + g and adds one
    table read in training and one countdown in sampling. (3) A FIXED ONE-SECOND HORIZON IS MOSTLY OUT OF THE DATA
    from a flat lie: the rises from the takes' lying frames took 1.0 to 8.4 s (the dry run's per-fall bars).
  - NEXT: turn 2 - the rise condition.
- Dec 1 (17:58, Simon: "Go"): TURN 2 BUILT - THE RISE CONDITION (section 11's turn 2 note; B462). B465 to B467.
  - FOUND: (1) THE TEST BUILD's OWN BACKEND CRASHES ON THE KIT's TWIN (a segfault in the compiler over the twin's
    two-million-float buffers): the kit's tests are built with LLVM, as the notes say (`-Dtest-llvm=true`); the
    trainer's check and the flow's host tests are not. (2) THE GOAL WIDENS EVERY LAYER: the skip network reads its
    input at every layer, so two inputs more are 2 x (10 x 1,024 + 256) = 20,992 weights at the reference's size.
    (3) THE TABLE's GOALS ARE THE NEXT FRAME's: the frame a training row teaches is the frame whose countdown it
    holds, as a sampled frame's is.
  - CHECKED: lint; the trainer's check; the goals' test (three ranges: a rise, a long lie past the cap, a stumble);
    the flow's kit tests on the twin with LLVM (the flow learning the walk with its goals, one rollout free and two
    counting down, each frame against the host's sampler within 1e-4; the autoencoder's two; the buffers' fit at
    15,133,696 weights); the lab's flow tests (28).
  - NOT CHECKED (test pass 1): the device's SPIR-V kernels on lavapipe; a dry run's flow phase.
  - NEXT: turn 3 - the warm start from N7's flow file, and the flow beside the learner.
- Dec 1 (18:38, Simon: "C"): TURN 3 BUILT - THE WARM START AND THE FLOW BESIDE THE LEARNER (section 11's turn 3
  note). B468 to B470.
  - FOUND: (1) A WEIGHTED PCA's AUTOENCODER CANNOT BE STARTED WITH NO FRAMES (its axes are solved from them): the
    autoencoder beside the learner skips the start and takes only the pose's spreads, weights and zero offsets
    (`uploadPoseStatistics`, which the start now calls too) before its weights from the file. (2) A SAMPLER NEEDS NO
    OPTIMISER, and the flow's would be 15 million floats of activations (AMSGrad's largest second moments) beside
    the learner's: a sampler alone reserves none, and its optimiser is optional.
    (3) THE PARAMETERS' BUFFER HELD THE LEARNER's NETWORKS ALONE: 3 x 2^23 floats now, the struct's 4 GiB limit
    nearly reached (4.26 GB) - a fourth network beside them needs another buffer's room given back first.
  - CHECKED: lint; the trainer's check; the widened network's test (exact equality); the flow's kit test on the twin
    with the sampler laid alone from the pipe's start and given the trained weights (the same rollouts, frame for
    frame); the live get-ups' lab test.
  - NOT CHECKED (test pass 1): the warm start from a goalless file; `LiveFlow` on the device beside the learner.
  - NEXT: turn 4 - the slots' books and the loop.
- Dec 1 (19:26, Simon: "C"): TURN 4 BUILT - THE LIVE GET-UP (section 11's turn 4 note, with turn 5's recipe half).
  B471 to B473.
  - FOUND: (1) THE SLOTS WOULD HAVE MOVED THE NORMALISER: 64 slots of 8 s are 15,000 frames of a standing pose
    beside the tracked clips' 94,000 - the features' normaliser is now measured on the clips before the slots.
    (2) THE PROGRESS's CLIPS: its per-clip books hold the most clips a run may have, now with the slots (128 more).
    (3) A LIVE GET-UP NEEDS THE WAYS' MACHINERY: it is a way, begun by the host's orders and kept by the rule's
    commitments, which exist only with the teacher's ways and planners - a recipe without them is refused.
    (4) THE BAKE IS ONE FUNCTION: the phase's get-ups and the live ones are both made clips by
    `getUpClipOfMotion` (decoded motion in, audited clip out); the phase's bake writes files around it.
  - CHECKED: lint; the trainer's check; the live get-ups' lab test.
  - NOT CHECKED (test pass 1): the loop on the device (a dry run of a recipe with live get-ups); `--layout` with
    them at the night's sizes.
  - NEXT: turn 5 - the round log's live counts, the returns by source, the tracker from a file.
- Dec 1 (20:10, Simon: "C"): TURN 5 BUILT - THE SHARE, THE RISES BY ORIGIN, THE LOG, THE TRACKER FROM A FILE
  (section 11's turn 5 note). B474 to B476.
  - FOUND: (1) A RISE IS COMMITTED IN ONE PLACE: the rule's, a planner's and a live one all pass through the ways'
    commitment (`PlannerWays.commit`) - the one place every rise is told to the fleet's books, its origin read from
    its clip. (2) A RISE IS OFTEN REPLACED: a body down is given the rule's rise at once, and a live get-up over it
    once still; counting a rise only at its begin would credit the rule with rises it never finished - so each rise
    ends replaced, returned or ended, and what a kind brings back is its returns over its rises less the replaced.
    (3) THE LEARNER's OPTIONS ARE CHECKED AGAINST THE RECIPE AT COMPILE TIME: a recipe field that is no option of the
    learner is refused unless named as the fleet's or the trainer's - the tracker's start file is the trainer's.
  - CHECKED: lint; the trainer's check; the lab's start-file tests (2) and the live get-ups' test.
  - NOT CHECKED (test pass 1): the rises' counts on the device; a start from a real `tracker.znet`.
  - NEXT: turn 6 - test pass 1.
- Dec 1 (20:29, Simon: "C"): TEST PASS 1 DONE (section 11's turn 6 note). B477 to B479.
  - FOUND AND FIXED: (1) A KERNEL TEST LEFT BEHIND BY THE GOAL: the flow's training rows' own test still read the
    time at 2 x width; the kernel was right, the test now checks the goal's two columns, the next frame's, and the
    rows with every goal dropped. (2) THE KEPT FLOW HELD THE TAKES: read again for the statistics and kept whole for
    the run - with the database, gigabytes once prepared; the sandbox's live dry run was killed in its first round.
    Kept now: the two skeletons and the first frame as a capture; the dry run peaked at 5.6 GB. (3) THE PLANNERS TOOK
    THE LIVE WORLDS: a downed character is the most in trouble, and a planner's coded rises are the motion's get-up
    - round 2's two live rises were both replaced that round. A world committed to a live rise is no planner's; the
    second dry run replaced none.
  - MEASURED: N8's run 1 with 64 live get-ups of 8 s fits the night's buffers only without its 24 baked get-ups -
    the simulator's model table 151.0 of 134.2 million numbers with them, 122.6 without (B477 would let both fit).
  - CHECKED: the kit (513 tests on the twin), the lab (398), the fleet's ways tests, the ways' device scenes on the
    twin and lavapipe with the fleet's rises by origin, the portable and the night's trainers built, the dry runs of
    a tracker from a file and of the live get-ups (twice), `--layout` of two live recipes at the night's sizes.
  - NOT CHECKED (test pass 2): the Windows build; N8's own recipes' layouts and dry runs.
  - NEXT: turn 7 - the tutorial; then N7 read (turn 8).
- Dec 1 (22:06, Simon: "Look in the plan. Find the best new idea to implement. Be ambitious. Find the hidden gem in
  the brainstorm ideas, that will improve quality and training speed."): B340 CHOSEN; ITS F32 HALF BUILT (B340's
  note). B480 to B485.
  - WHY B340: quality and speed meet in the products. The sixth night's flow got a quarter of the reference's updates
    in its budget and was still learning when its rate ran out; the products are nine tenths of its update and a
    third of the tracker's round. Weighed and set aside: the mirrored batches (Simon declined them, Nov 25: "We already
    have mirrored clips"); positions that follow velocities (B405 waits on the projection's bench); the round's
    overlaps (B262: speed alone, and a host change no sandbox can time); the best of K under the world model (B469:
    quality alone).
  - FOUND: (1) THE PRODUCTS READ ACROSS ROWS: two thirds of their work read operands with a lane on each row - on a
    GPU 32 fetches an instruction where 4 suffice. (2) THE TENSOR CORES' TWO WALLS: Zig's SPIR-V assembler cannot
    declare a cooperative matrix's type (the instructions themselves assemble, the type passed in from Zig), and
    lavapipe offers no cooperative matrices - built here, such a kernel would first run on the 5070.
  - BUILT: the blocked products by their operands' lay (`zn_mlp.OperandLay`, `slabPlace`, the copies' readers and
    writer, the lanes' runs), steps of 16, padded slabs, the next step in flight; the host's half-precision products
    read at bring-up and said (`ComputeCapabilities.half_product_shapes`, `logHalfProductShapes`;
    `vk.CooperativeMatrixPropertiesKHR`, the command in the instance's table, called only for a device that names
    the extension).
  - CHECKED: the twin's blocked products to the untiled kernels' bits; the device's against the twin on lavapipe
    (1.8e-7); their WGSL, strict; the portable trainer built, its start check (1.1e-6) and a flow dry run; the bring-up
    line on lavapipe ("none offered"); lint, doc-sync, doc-folds.
  - NOT CHECKED: the products' speed on the 5070 - N8's first lines (the flow's milliseconds an update against the
    sixth night's 44.5).
  - NEXT: turn 7 - the tutorial; then N7 read (turn 8).
- Dec 1 (23:17, Simon: "One augmentation that we might want is random data timescale, with a 10% std, evaluated
  dynamically during training. We did static duplication before, but maybe it would make sense to do it
  dynamically? Or do you have other, better ideas from our plan?"; 23:26: "I like flow from simulated falls also.
  Proceed as you wish."): THE DATA AT RANDOM SPEEDS and THE FALLS CARRIED INTO RISES (B418, B430) BUILT. B486 to
  B492.
  - WHY BOTH: the tracker already draws a speed for each episode (0.8 to 1.2); the flow learned one speed, so its
    get-ups played at another were steps it never took. And the flow is asked to rise from where bodies land (the
    fall probe), from lies no take holds (B425's gap).
  - BUILT: the speeds - `TimescaledPair` and `drawTimescaledPairs` (s = 1 + 0.1 n, n within two deviations; a pair at
    its range's end left at speed 1), the kernels `timescale_rows` (the second frame between frames, contacts the
    nearer's, velocities x' = s x + (s - 1) offset / scale) and `timescale_goals` (the countdown over s, none past
    the cap); the autoencoder's update reads its batch so (`PoseAutoencoder.trainStep`), the flow's encodes its batch
    afresh (`recordTimescaledLatents`, `KinematicFlow.trainStepTimescaled`), the trainer's two loops and the flow's
    timing share one drawing (`FlowBatches`); `lab.FlowReference.timescale_spread` (0.1; 0 the data's speed). The
    falls - `character_flow.yawBetween`, `carryIntoTake`; the trainer's `FallMaker` (from the actors' takes alone: their
    statistics, their risen lying frames, Geno to fall), `FlowTakes.addFalls`, `flowTakesOf` for the three phases that
    prepare the takes; the probes and the rise goals' standing head from the actors' frames (`FlowTakes.standingHead`,
    `isFall`, `rowPlace`); `lab.FallTakes` (32 falls, 0.5 s of lie, a 0.5 s fade, 1.5 s past the rise, 8 s at most).
  - CHECKED: the kernels against hand-worked rows and goals (a slower pair, a faster pair, the data's speed exactly);
    the walk's batch at the data's speed encoded as the table's rows, three pairs at other speeds against the host's
    reading, encoder and normalisation, through two passes of the encoder; the autoencoder and the flow trained so on
    the twin; the weighted PCA's test; the join (the yaw of a tilt then a turn exact, the follow placed past the fade,
    the height halfway at the fade's middle); the portable trainer built; the dry runs of the flow with the database
    (four falls, 2,040 frames; the takes' rises read as before: 38 of 68 lying frames, 6.1 s) and of a flow from a file.
  - FOUND: (1) the live get-ups' dry run (05) is ended by the sandbox's memory - with the falls and the speeds off as
    well: its tracker grows past 8 GB on lavapipe, the falls not the cause. (2) The portable build's activations
    (33.5 million floats) held the twelve-minute database with half a million to spare; its four dry falls overflow
    them (06 refused, KitActivationsTooSmall): the night's recipes need the night's build (470 million).
  - NOT CHECKED: what the speeds and the falls change in a trained flow - N8: the fall probe's start gap and rises
    with the falls against N7's without, the get-ups' pace at 0.8 and 1.2.
  - NEXT: turn 7 - the tutorial; then N7 read (turn 8).
- Dec 2 (06:34, Simon: Holden's "Flow Matching, Normalization, and Custom Losses" - "Are we using best practices?"):
  READ against ours; nothing changed in the code. B493, B494.
  - THE SAME: every number centred, one scale a kind (its numbers' mean deviation; seven kinds where the post has
    positions and rotations); each number's spread multiplying the autoencoder's decoded pose, the flow's velocity,
    its source noise in training and sampling, and the condition's noise; the flow's loss a plain L2 on the velocity
    in the scaled units, its time uniform; the autoencoder's losses (weighted L1 and the change between frames - the
    post's frame-delta term) where any loss is allowed; the latent as one kind - one scale, its spreads for the noise
    and the output - so its weak axes stay weak.
  - NOT DONE: the appendix's input scaling (B493) and residual velocity (B494) - neither in the reference.
  - NOT APPLICABLE: the post's frame-delta term on a flow's errors needs frames generated together; ours makes one at a
    time. Joint weights on the flow's L2: the flow learns latents, the weights shape the autoencoder's loss.
- Dec 2 (06:52, Simon: "Do you think it might be a good idea to generate chunks of maybe 3 or 6 or 10 frames from the
  flow?"): ANSWERED - yes, C = 6 first. B495 to B497.
- Dec 2 (07:00, Simon: "kinematic frames could be encoded with the 3 frame prediction idea, 1/3 lerping current state
  with the projection output of the flow"): ANSWERED - the exact reading (P = z + 3 (z_next - z), a third of the way
  to it) against the literal one (a third of the way to the frame three ahead, a damper on every swing). B498, B499.
- Dec 2 (07:15, Simon: "Yes i mean reading 2. Which is what i think we should do and we are already doing with action
  filter and world model. This is like going a bit in velocity mode for smoothness but without the risk of flying away
  from the manifold. Build all our ideas that you trust will work in the most logical order."): THE FLOW's FORM BUILT
  - B498 (reading 2), B493 and B495, all three on by default. B500 to B503.
  - THE ORDER: the kernels written for a chunk from the start, the projection and the scale inside them (each a
    multiply in the rows and in the sampler), so that the three meet once; then the kit's windows and its flow; the
    trainer; the night's buffers last, measured.
  - BUILT: the kernels - `flow_reference_rows` (a row a window: the chunk's projections P_k = K z_k - (K - 1) z_(k-1)
    from the clean frames, the points read times c(t), the condition and the goal the first frame's; a window's frames
    `flow_frame_step` rows apart - 1 in the table, the batch's windows in a batch at random speeds),
    `flow_reference_gradient` over the chunk, `flow_chunk_delta_gradient` (Holden's frame-delta term),
    `flow_sample_begin` and `flow_sample_step` (a chunk's points laid frame by frame in the rollouts' room, read
    scaled), `flow_sample_end` (each frame a K-th of the way from the one before, clipped, in order), and
    `timescale_rows` and `timescale_goals` over windows (`WindowFrame`: frame k at k s). The kit - `TimescaledWindow`,
    `ExampleWindows` (each pair's frames to its range's end, the windows a chunk fits, drawn uniformly among them, a
    window too long at its speed read at the data's), `KinematicFlowSettings` (batch 1,024, chunk 6, K 3, the scale
    on), `KinematicFlow` (a chunk's input and output widths, the rollouts' room to a chunk's end, `weightShape` with the
    form, `isReferenceForm` - the warm start only into it - `sampleRollouts` a recording a chunk, `sampleHost` a chunk).
    The trainer's `FlowBatches` over windows; `FlowReference.problem` refusing a chunk or a projection of 0. The
    night's buffers (`zn_mlp_sizes_trainer.zig`): the parameters' five 5 x 2^23, the gradients' 3 x 2^24, the struct's
    total unchanged.
  - CHECKED: the reference's rows as before (the old test, its pairs named by their first frames); a chunk of two at
    K = 3, scaled, against the host's reading of the same draws - rows, targets, the frames' and the delta's gradient,
    a chunk's frames stepped and clipped in order; windows at three speeds through two calls against hand-worked rows
    and the host's reading, and their frame 1's goals; the walk's latent flow in chunks of three - its batch at the
    data's speed the table's rows frame by frame, three windows at other speeds against the host's encoder, each
    rollout's first three chunks against the host's sampler; the pose flow at K = 3, scaled, its rollouts' first
    frames against the host's; both forms in the trainer's buffers; the lab's recipes. The night's layouts measured
    (`--layout`): the first run's; N7's run 1 (activations 418 million of 470, gradients 21.3 of 50.3); the live
    get-ups beside N7's tracker without the baked get-ups (the chunked flow's 32.8 million parameters after the
    learner's, 38.1 of 41.9; activations 450 of 470; gradients 23.5). The eight changed kernels translated to WGSL,
    strict. The portable trainer built; the dry runs of the flow with the database and of a flow from its file - the
    file's chunked flow rolling out the same rollouts, measure for measure.
  - FOUND: (1) the chunked flow at the reference's width is 32.2 million weights, 2.1x the reference's - past the
    night's parameter buffers (25.2 million). (2) The gradients' buffer was six times what any recipe asks: 21.3 million
    measured for N7's run 1, 9.3 for the first run. (3) The activations cannot give way: N7's run 1 needs 418 million
    of 470. (4) The pose walk's loss at K = 3: 5.33 a number over the first ten updates, 1.78 over the last (4.66 and
    1.59 at K = 1) - the projection's larger target. (5) Old flow files (a shape of four numbers) are refused: N7's
    `flow.znet` cannot start an N8 run. (6) The phase's first line gave the frames' width and the speeds' spread in
    each other's places ("14280 frames of 0.1 numbers, read at speeds of spread 329"): fixed, and the form said
    beside it.
  - NOT BUILT: B494 (its skip wants a derivation for a chunk's projections first), B496 (only if seams show), B497
    (after B495 answers), B499 (the latent is one kind; a K per latent number after K = 3 is read), B486 to B492.
  - NOT CHECKED: what the form changes in a trained flow - N8: chunk 1 against 6, K 1 against 3, the scale off.
  - NEXT: turn 7, the tutorial's pass; then N7 read.
- Dec 2 (08:55, Simon: results_4.zip - "Results are in. Study them deeply and explain to me in detail what we can
  learn from them."): THE SEVENTH NIGHT READ (section 4). B504 to B513.
  - READ: the report, the queue, every run's console, round log, judgements, recovery and returns probes, timings;
    01's flow files whole - its two networks' logs, the curve, the latent's fit, the measures, the displays, the
    branches, the audit on Geno, the three get-up probes. The recipes diffed: 01 and 03 differ by the rise source
    alone, which no baked flow get-up left different.
  - CHECKED (Dec 2): the copy turned around on a limp fall - its frame decoded on the flow's skeleton, the head at
    0.116 m, Geno's at 0.116: the falls' 67 cm start gap is the autoencoder's code, not the reading. The check stays in
    `robot_geno`'s test of the copy turned around.
  - FOUND: section 4's nine points - the flow's get-ups unbaked; the falls outside the code; no tracker rising or
    walking back; the pushes below the fifth run's; tracking saturated; the flow undertrained and replaying; the
    branches blind; the leak; the labels dropped; the walk way unused.
  - WHAT IT CHANGES FOR N8: the live get-up waits on its start - the fall probe's start gap with the falls trained
    (B418) is N8's first reading, and a gate in the audit (B505); the fallen starts' aftermath 6 s (B509); the
    buffers cleared between the phases (B504); N7's flow file cannot seed N8 (its shape is the old one) - N8 trains
    its own flow with everything since the packing (the rise goal, the falls, the speeds, the form).
  - NEXT: Simon's choice of N8's shape, with B504, B505, B509 first.
- Dec 2 (09:56, Simon: "We may want to autoencode the full chunk in a small dimension code, maybe 128? To make it
  easier for the flow to learn? Also, continue improving our system. We have many turns of work before the next
  night. The next night run will be 35 hours. Find the best way to use this time."): THE CHUNK CODE CHOSEN AND ITS
  FIRST BATCH BUILT (T1); B504 BUILT; the turns to N8 and its 35 hours proposed (section 11's head).
  - ANSWERED: yes - DART's latent primitive against its raw frames (peak jerk 0.06 against 0.20), and the seventh
    night's start gap removed by construction: the decoder given the frame before, each frame its change from it.
  - BUILT, the kernels (`zn_mlp`): `timescale_rows` window by window (`timescale_window_frames`); the chunk
    autoencoder's losses and gradient (`chunk_autoencoder_gradient`: each frame's error and each change's, the seam's
    first); the code's gradient gathered from the decoder's inputs with its L1 (`chunk_code_gradient`); the flow over
    codes' training rows (`code_flow_rows`) and sample's start (`code_sample_begin`), the condition a pose of its own
    width (`flow_condition_width`, the time's column after it); the decoder's inputs from a sampled code, clipped and
    un-normalised (`chunk_decoder_inputs`); a decoded chunk into the rollouts' room (`chunk_decode_frames`);
    `zero_parameter_buffers`.
  - BUILT, the kit (`character_flow_kit`): `ChunkCodeSettings`, `ChunkAutoencoder` (its update, its windows encoded
    for the codes' statistics, its codes normalised for the flow's batches, a chunk decoded on the device and on the
    host), `ChunkCodeFlow` (its update on windows at random speeds, its rollouts sampled and decoded chunk by chunk,
    a chunk sampled on the host); the file's head explains the chunk code.
  - BUILT, B504: `kit_mlp.clearBuffers` before the learner - the kernel check, the flow's phase and the kept flow
    all write the pipe before it - and the learner's statistics block zeroed at its init.
  - CHECKED: every new kernel against the host's arithmetic on hand-made windows (the rows window by window at two
    speeds, the chunk's gradient and shares, the code's gradient, the flow's rows and targets under the same draws,
    the sample's start and one Euler step, the decoder's inputs, a chunk decoded), and the pipe cleared; the walk on
    the twin - the chunk autoencoder's loss 5.32 over its first ten updates, 1.87 over its last; every window's code
    against the host's encoder; a batch at the data's speed its table's frames exactly, its codes the encoded
    windows' normalised; two rollouts whose first frames are their starts exactly, their first three chunks the
    host's sampler and decoder within 1e-4; the motion finite. The ten kernels translated to WGSL, strict. The
    portable trainer built; the flow's dry run (01) whole.
  - FOUND: the live get-ups' dry run (05) killed at the sandbox's 8 GB in its first round, with or without the clear
    - spikes of about 2 GB in the trainer's own memory (section 11's head); T3's to explain.
  - NOT BUILT: the trainer's chunk-code phase (T2), the live get-ups on it (T3); the tutorial's chunk code waits on
    T2, when a run can use it.
  - Brainstorm: B514 to B519.
  - NEXT: T2.
- Dec 2 (10:53, Simon: "Review deeply, make the code and tutorial easy to understand"): THE CHUNK CODE REVIEWED.
  - FIXED: `chunk_autoencoder_gradient` read the decoder's change of frame k - 1 in an expression whose other branch
    indexed below the window at frame 0 (never taken, but unclear) - each value now named, the frame before's change
    zero unless there is one; `chunk_terms_off` renamed `code_terms_off` (it holds the code's terms alone); the
    window-major rows no longer set a window count the kernel does not read; a sampler alone reserves no targets.
  - CLEARER: the kernels' row layouts drawn in their comments (the window's and the decoder's rows, the code flow's
    input row and which threads write it, the decoder's input gradient), each gradient's three terms said in words;
    the kit file's head drawn as four lines; the code flow says which of its settings it reads; the trainer's clear
    names the three jobs before the learner; both tests' heads numbered check by check.
  - TUTORIAL: §13.12, the chunk code - why a start is lost when it is encoded, the window and its code drawn, the
    losses with one number worked through a chunk, the codes' statistics, the flow over codes, a rollout drawn;
    §13.11 points to it.
  - CHECKED: both chunk-code tests again; the lint; the tutorial's folds (four regenerated, the new two filled).
  - Brainstorm: B520, B521.
  - NEXT: T2.
- Dec 2 (12:41, Simon: "C"; 13:07: "The tests seem very long. Is there something we should do about that?"): T2
  BUILT - the flow's space a recipe's choice (`FlowReference.space`), the trainer's phase one sequence for both
  (`FlowNetworks`, a tagged union of `FrameLatentNetworks` and `ChunkCodeNetworks`), the flow file's blocks by space
  (`writeFlowFile`), the chunk code's fit measured (`measureChunkFit`), the starts from the examples' rows.
  - THE TURNS' TIME: compiles, not tests - the release trainer 3 min, the trainer's check and the lab's tests once a
    batch each; a dry run a command, with a short timeout.
- Dec 2 (16:18, Simon: "Ok prepare the windows test for the 35 hour run"; 16:48: "Yolo and prepare the zip even if
  the dryrun is not complete"): T2's DRY RUNS, T3, B506 AND N8 PACKED.
  - T2 CHECKED: both spaces read from a file (the frame latent's 02, the chunk code's 09) whole - the chunk code's fit
    the file's own (6.96 cm), every probe's start rebuilt within 0.00 cm. A flow resumed mid-training starts from its
    own file by the same path; no run was interrupted to show it.
  - T3 BUILT: the kept flow in the recipe's space (`KeptNetworks`: both networks' weights and the space's
    statistics; `keptFrameLatentOf`, `keptChunkCodeOf` - every window encoded, `chunkWindowFirstRows` shared with the
    phase); the sampler beside the tracker a tagged union (`LiveFlowLayout`: the chunk autoencoder with no table, its
    passes the live batch's rows, the code flow a sampler alone); `LiveFlow.sampleGetUps` in either space - in the
    chunk code each body's pose its get-up's first frame as it is. The lab's refusal of live get-ups in the chunk
    code lifted. Not built: the two flows' trial (B522).
  - B506 BUILT: `RolloutNoise.lock_release` (the reference's 1 cm by default; above 0), read by the rollouts shown,
    their pictures, the baked get-ups and the live ones - N8's recipes at 20 cm, N7's display measure the evidence.
  - B509 BY RECIPE: N8's trackers live 180 decisions after a fall (6 s).
  - N8 PACKED (section 11's head): `eighth_night.zip`, the recipes and their test (`the eighth night's recipes`).
  - CHECKED: lint; the trainer's check (12 s); every lab test, 401 passed (1 min 29 s); `--layout` of 02 and 03 at
    the night's sizes on the Debug trainer of `geno-trainer-layout` (built in 26 s by Zig's own backend - the way to
    measure a recipe's buffers without a release build); dry runs on lavapipe of 01 (whole) and 02 (set up whole,
    killed at its first round by the sandbox's memory, B524).
  - TUTORIAL: §13.12 how a recipe chooses the space, and the chunk code beside the tracker; §16.10's kept flow and
    sampler in either space; §13.11's display released where the recipe says.
  - Brainstorm: B522 to B524.
  - NEXT: read N8.
- Dec 2 (17:10, Simon: "You can verify more. I might restart it if you find big problems"): N8 VERIFIED, nothing
  to restart for (section 11's head): both flows' buffers on a night's frames (a kit test, LLVM, 32 s - Zig's own
  backend crashes compiling the kit's tests); N7's tracker file against N8's trackers; every dry run whole, 02's
  under an address-space cap, its live loop end to end on the chunk code.
- Dec 2 (18:20, Simon: "Ok for the next 20 turns, while we wait, what should be the priorities?"): THE TWENTY TURNS
  PROPOSED (section 11's head, P1 to P8): N8's reader; H5 on the live get-ups - the body's own rise kept as a take,
  the flow refit, the queue alternating them (B525); the slots' two banks; the sandbox's dry runs whole and a test
  pass; then, by N8's numbers, its bottleneck, the bf16 products, the get-up at runtime in geno_lab, N9.
  - Brainstorm: B525.
  - NEXT: P1, at Simon's word.
- Dec 2 (19:45, Simon: "C"): P1 BUILT, P2's FIRST BLOCK BUILT.
  - THE REPORT (P1): three sections from files the report never read - the flows' get-up probes, the rises in
    training by origin with the live counts, the returns' probe. Checked on N7's results and N8's dry runs; a lab
    test of all three (`a flow's get-ups, the rises in training and the returns' probe`).
  - THE ENDINGS AND THE CHOSEN (P2): `LiveSlots.noteStands` tells how each live get-up ended; `LiveGetUpLoop.endGetUps`
    counts them and writes the risen among the chosen (`lab.LiveGetUps.most_chosen`, `RunFile.chosen_getups`); the
    log's `live_risen` and `live_lost`, the report's rises table with them. Dry run (02 under the address-space cap):
    four given, one ended lost at round 5, none risen - the dry run's tracker is untrained.
  - CHECKED: lint; the Debug trainer by Zig's own backend (25 s - the compile check now); every lab test, 402.
  - TUTORIAL: §16.10, how each live get-up ends, and the chosen.
  - FOUND: the judge gives no live get-up (B526).
  - Brainstorm: B526, B527.
  - NEXT: P2's second block - the body's own motion (B525).
- Dec 2 (20:44, Simon: "C"): P2's SECOND BLOCK BUILT, AND THE DECISION's READ CUT (B528).
  - THE BODY's OWN RISE (B525): `robotgpu_host.PoseRecording` - the poses of named worlds at every decision of
    `Sim.actTrainerOnDevice`, beside the counters - and the live loop's rises: recorded per slot, written beside the
    chosen get-up as `chosen_rise_N.bvh` (`RunFile.chosenRiseName`) through `geno.takeOfRagdollPoses` and the new
    `character_flow.captureOfTake`.
  - THE COUNTERS ALONE (B528): every decision and every replan read 40.8 MB of integers at N8's sizes where 0.5 MB
    are read; N7's time rows put the transfers at nearly a tenth of the wall time. Cut to the arena's tail.
  - CHECKED: lint; the Debug trainer (25 s); the flow's tests with the new round trip (`captureOfTake: a take written
    as a capture reads back as itself`); the Vulkan host's checks on lavapipe - the trainer on the device (the
    recording: each call's first pose the coordinates read before it, to the bit; the recorded motion's digest the
    same in calls of one decision and of several), the ways (5), the planners (4); the release trainer and 02's dry
    run under the address-space cap (four get-ups given, one lost, the recording through seven rounds).
  - TOOLING: zbuild shows a passing test's stderr under "failed command" - the step's verdict is its exit and
    `zig build --summary all` (the run cached as passed).
  - TUTORIAL: §16.10's chosen, now two takes a get-up; the robotgpu tutorial's decision read, the counters alone,
    and recording a few bodies.
  - Brainstorm: B529 to B531.
  - NEXT: P2's third block - the refit on the database and the chosen.
- Dec 2 (21:35, Simon: "C"): P2's THIRD BLOCK BUILT - THE REFIT ON THE CHOSEN (section 11's head, P2).
  - THE RECIPE: `lab.ChosenTakes` and `ChosenKind` (`FlowReference.chosen_takes`), refused by name - a share of none
    or all, a nameless folder, no audit speed, the frame latent; a dry run reads each folder's twin in its run's dry
    run; a night's run refuses a folder that is not there. `RunFile.chosenOfName` reads a chosen file's place and kind.
  - THE TRAINER: `ChosenSet` (read, resampled, audited, prepared and mirrored), `TrainingTable` (the table and its
    pool) through the autoencoder's, the flow's and the timing's batches, the rise goals over every row
    (`takesRiseGoals` with the chosen ranges).
  - THE KIT: `ExampleWindows.poolLastRows` (a pool of the table's last rows at its share; with no pool the draws are
    the reference's, number for number); `FlowExamples.leading` (the first ranges' examples, a view);
    `character_flow.resampleTake`.
  - CHECKED: lint; the flow's tests (78: `resampleTake` at half the walk's rate exact, back again within 5 mm and a few
    degrees; `FlowExamples.leading` the first two ranges' examples to the bit); the lab's (406: `chosenOfName`, the
    eighth night's flow refit and what is refused); the pool's draws (200,000: its share within 1%, each side uniform
    within 15%, an empty pool the plain draws to the number); the release trainer and a dry run of a refit from run 1's
    dry-run flow on stand-in rises (rollouts copied as chosen files: 6 kept of 8 - one unreadable, one with a joint past
    15 m/s, one at 30 fps read at 60 - the rise goals over 15,956 rows, the flow from the file, finished whole).
  - FOUND: the sandbox's dry-run trainer binds 128 MB at most on lavapipe, so the database's takes are cut to 300
    frames in its recipes - a full database dry-runs only on the night's machine.
  - TUTORIAL: §16.10, a flow refit on the chosen - the share's two pools, the measurements kept the actors', the audit
    and the resampling; the queue of segments sketched.
  - Brainstorm: B532 to B534.
  - NEXT: P3 (B523, the slots' two banks), or N9's queue of segments, at Simon's word.
- Dec 2 (22:20, Simon: "C"): P3 SETTLED BY MEASUREMENT, P4's TEST PASS.
  - P3 (B523): two banks serve no more get-ups than as many slots at the same tables - a bank holds its clip for its
    play and the span as a slot does. Measured at N8's sizes (`--layout` of 02 on the night-size trainer): the
    simulator's clip tables at 91%, the learner's activations at 94%, the ring at 89%. Nothing built; N9's levers
    are its recipe's - shorter slots, the database tracked or not (B535) - and, for the tables themselves, B536.
  - P4: B524 tried - `MALLOC_ARENA_MAX=2` does not keep the live dry run alive (killed at its first round): the
    address-space cap stays the sandbox's way. THE GATE: every tier passed but `robot_tests`, whose ReleaseSafe compile
    is killed by the sandbox's memory, at -j2 and at -j1; Zig's own backend crashes compiling it (as the kit's tests);
    LLVM in Debug instead (below). zbuild's "failed command" over a passing test's stderr again (vorbis, robotgpu,
    lint-test) - the verdict is each run's.
  - TUTORIAL: §16.10, how many slots and how long - the get-ups a second, the tables' room, shorter slots.
  - Brainstorm: B535, B536.
- Dec 3 (06:44, Simon: "C", on "the strongest next item is P6 ... Say C and I'll start it"): P6's FIRST BLOCK
  BUILT - THE TENSOR-CORE KERNELS AND THE BRIDGE TO THEM (P6's note). The sandbox's loop in force: targeted checks
  each step, no release trainer, no dry run, no gate.
  - WHY BFLOAT16, NOT IEEE HALVES: f32's exponent, so the flow's gradients of 1e-6 keep 8 bits with no loss scaling
    (an IEEE half keeps 5 there, 2% error); NVIDIA's drivers offer VK_KHR_shader_bfloat16 since the 2025 beta (Vulkan
    1.4.311), so the 5070's should list a bf16 16 x 16 x 16 product - the bring-up line says.
  - FOUND: (1) Zig refuses an array as an inline-assembly value ("array types cannot be passed to inline
    assembly"), but takes a pointer to one: every matrix lives in a function variable, each operation loads and
    stores it inside its assembly. (2) Zig's backend maps an extern named `subgroup_id` to the `SubgroupId` built-in.
    (3) The sandbox's validation layer (1.3.275) runs spirv-val at module creation and knows SPV_KHR_cooperative_matrix
    but not SPV_KHR_bfloat16; it checks capabilities against features only later, at a pipeline - so the native
    module is validated in its IEEE-half form, the bf16 form differing in its half type, two capabilities and an
    extension. (4) The kit's tests build kompute for wasm32 beside an x86-64 root: a kompute helper the CPU calls must
    be inline, or LLVM fails ("64-bit code requested on a subtarget that doesn't support it"). (5) The worker
    backend's job table must list the native kernels too, or a `run` of one does not compile.
  - CHECKED: the legalizer (14 tests: bf16 and f16 forms, a module's own half reused, refused without matrices, no
    placeholder without a cooperative-matrix instruction, `GroupNonUniform` from `SubgroupId`); bf16 rounding (exact
    cases, ties, NaN, infinities; within 2^-8 over 1e-30 to 1e30); kompute's emulation (a load by rows and by columns,
    a product, a store); the twin's three products against f64 sums of bf16 operands within f32 rounding, the
    accumulate exact; the device path emulated a workgroup at a time against the twin, every value to the bit; the
    native module compiled, legalized and passed by spirv-val (vk-shader-probe, 51 shaders); the blocked products
    on lavapipe through the changed bring-up (vk-host-test, 1.8e-7); the Debug trainer built; lint, doc-folds.
  - NOT CHECKED: anything on cooperative-matrix hardware - the first run on the 5070 is the start check's (block 2).
  - TUTORIAL: §12.3, the same products on tensor cores - bfloat16, the slabs of pairs, the subgroups' halves, the sums
    back to the lanes, the native module and the legaliser's placeholders.
  - Brainstorm: B537 to B540.
  - NEXT: P6's second block (P6's note); N8's results when they come.
- Dec 3 (07:51, Simon: "we can stop working on that topic since i dont really plan on training elsewhere than on my
  normal consumer gpu. Find the next best thing we could work on in our backlog. Maybe propose 3 ideas and i could
  choose?"): P6 STOPPED, its first block parked. Three proposed, Simon's choice awaited:
  - P7, THE GET-UP AT RUNTIME IN THE LAB (three turns): Geno pushed down in geno_lab; once he lies still the run's
    flow samples a get-up from his own pose, the audit passes it, the tracker follows it, the dance resumes - N8's
    files the moment they land. The goal seen whole, and where it breaks.
  - B526 THEN B527, THE LIVE PROBE AND THE BEST OF FOUR (two turns): every fallen start of the judge given a live
    get-up from the kept flow at each judgement ("<clip> on live"), against the rule's mocap rise on the same starts
    (L5's bar); then four get-ups sampled a still body and the one the audit's readings rank best given.
  - B529 WITH B530, THE TRACKER's OWN RISES AS ITS REFERENCES (two or three turns): each character's last two seconds
    kept, so a kept rise begins with its fall and lie; the rises that came back baked as ways the tracker trains on -
    self-imitation (Oh et al., 2018) at the level of references.
  - Beside them: B536 (the reference's numbers made on the device - the tables no longer the slots' limit), if N8's
    "waited" says the slots were short.
  - Brainstorm: B541, B542.
- Dec 3 (08:39, Simon: "If tensor cores work have real chance of helping lets proceed. But also lets verify that the
  whole thing still works on phone webgpu. And i like the 3 ideas. Do the 4 things."): FOUR THINGS, in this order -
  P6's second block, the web checked, then P7, B526 with B527, B529 with B530.
  - BUILT: P6's SECOND BLOCK (P6's note): the stand-ins, the tensor sequence of the start check, the recipe's
    `controls.dense_products`, the trainer's choice in its three runs.
  - THE WEB, CHECKED: the geno_train page built for the web in release (every kit kernel through spv2wgsl
    `--strict`); `dense_fwd_tiled`'s WGSL the same program as before P6 (only SPIR-V ids renumbered - the readers'
    new placement argument changed nothing the web runs); the page's three tiled products run by Dawn (Chrome's
    WebGPU, on llvmpipe) on the start check's layer - every value within its f32 bar, the worst at 0.8% of it - and
    the three accepted by naga (Firefox's). The tensor kernels never reach the web: their module is native only.
  - FOUND: (1) Two CPU pipes of one module share the module's buffers (`M.g.B`): a check of the twin against itself
    compares one memory - the trainer's twin is its own module (`zn_mlp_twin`) for that reason. (2) A module with no
    native kernels must never analyse the stand-ins' tables (an empty array cannot be indexed, even unreached):
    `has_stand_ins` gates them. (3) Dawn's Node binding crashes on llvmpipe two runs in three - its own threads -
    and computes right when it finishes.
  - CHECKED: the stand-in on the twin (the blocked steps through stand-ins equal the tensor steps by name to the bit;
    the dispatches counted to the stand-ins), the tensor sequence's plumbing, the earlier tensor tests; the blocked
    products on lavapipe through the changed dispatch (vk-host-test, 1.8e-7); the Debug trainer; lint, doc-folds.
  - NOT CHECKED: the tensor kernels on cooperative-matrix hardware - the 5070 run's first lines.
  - TUTORIAL: §12.3, how a run uses the tensor cores: the recipe's choice, the check, the stand-ins.
  - Brainstorm: B543 to B546.
  - NEXT: P7 (the lab's get-up at runtime), then B526 with B527, then B529 with B530.
- Dec 3 (09:49, Simon: "C"): P7's FIRST BLOCK (P7's note) - the flow kept once by the trainer and written for the
  lab, the sampler and the baking shared through robot_lab.
  - FOUND: (1) Keeping a flow is the takes read, the falls simulated again and every window encoded - minutes on a
    CPU, a second on the 5070 - so a reader of the run's folder must be given the result, not the recipe for it. (2)
    The pages' kit buffers hold 256 K weights; a flow holds 33 M: the lab needs a kit of its own sizes, and the web lab
    none (no run folders). (3) The bind capture round-trips through BVH text exactly: the writer prints each number's
    shortest exact form.
  - CHECKED: the kept flow's two files read back as the same kept flow (every number; the layout and pose weights made
    again; the risen points alone; the same rise asked of three poses); the Debug trainer built with the shared code
    (`--layout` unchanged: 1792 MB, 1280 MB); lint, doc-folds (the tutorial's two folds now in robot_lab).
  - NOT CHECKED: the trainer writing the files on a device - the next run with live get-ups, or `--keep-flow` on N8's
    folders, on the 5070 (lavapipe cannot start the trainer at its sizes).
  - TUTORIAL: §the live get-ups, the run's folder keeps the flow for other programs: the two files, `--keep-flow`.
  - Brainstorm: B547, B548.
  - NEXT: P7's second block (P7's note).
- Dec 3 (11:29, Simon: "C"): P7's SECOND BLOCK - the lab gives Geno his get-ups (P7's note).
  - FOUND: (1) The lab's sampler needs up to 33 M weights, and 1.7 M floats of the gradients' buffer even to sample
    (the frame latent's autoencoder lays them) - measured by laying both spaces' samplers at the recipe's widths, now
    a test. (2) A show that restarts no episode holds a clip's clock a frame short of its end
    (`Fleet.clockStepped`): a get-up as long as its slot would never be seen to end - the lab leaves it there. (3)
    With episodes restarting at a fall, a fallen Geno never lies still: the lab restarts none at a fall while its
    get-ups are on. (4) The lab's ghost drew the dance's raw pose: a way's reference, placed on the body, needs the
    fleet's placed reference (`Fleet.referenceAt`).
  - CHECKED: the native lab and the web lab build (the web's without the kit or the slot); the lab's kit holds both
    spaces' samplers; the kept round trip; the Debug trainer with the shared slots and stillness; lint, doc-folds.
  - NOT CHECKED: a get-up in the lab on a device.
  - TUTORIAL: the lab, "A get-up from the run's own flow": what it watches for, the sketch of its loop, `--keep-flow`.
  - Brainstorm: B549, B550.
  - NEXT: Simon's look at it (`geno_trainer --keep-flow <N8 folder>`, then the lab on that run); then B526 with B527,
    B529 with B530.
- Dec 3 (12:36, Simon: "Yes clear it. Take note that you dont have to ask permission for that. Continue"): THE BUILD
  CACHE CLEARED (29.8 GB; 28 GB free after). B526 AND B527 BUILT (their notes), with the lab's lie.
  - THE LIVE PROBE (B526): "<clip> on live" lines at every judgement of a run with live get-ups, through a desk to the
    training's pipe; the report's returns table pools none, rule's and live.
  - THE BEST OF SEVERAL (B527, its cheap reading): four candidates a body in the training's loop, the probe and the
    lab; the host's half of a get-up shared by all three (`lab.GetUpMaker`).
  - THE LAB's LIE: a body down at home is given its own lie as its reference (written into the slot) until it is
    still, then its get-up. Under the standing dance the tracker struggles on the floor and need never be still: the
    lab, as built, could wait forever. The trainer's bodies lie under the rule's lying frames for the same reason.
  - FOUND: (1) The judge's fleets held every clip of the run, the live get-ups' slots among them, which the training's
    thread rewrites while the judge reads them; and the blended starts drew among all of them - at N8's 02, 64 slots
    of 81 clips a blend could arrive in, a slot's frames accepted wherever its root stays within the blend's reach
    (its held standing end). 02's blended lines are therefore not 03's question. The snapshot now holds the trained
    clips alone (`trainedClipEnd`). (2) A dry run's live batch of 4 holds one body at four candidates: the dry run
    takes two.
  - CHECKED: lint, doc-folds; robot_lab's tests (409: the report with "on live" lines, `chooseGetUp` and the bar
    share); the kit's live probe test (a giving source - both fallen starts asked together at their first decision,
    low on the floor, given; a refusing one - asked again a second later, never given) and the ways' and returns'
    tests; the lab's kit at four candidates in both spaces; the Debug trainer (`--layout` unchanged); the native and
    web labs; dry runs of N8's 01 and 02 on lavapipe (02 under the 7 GB cap): the live loop at two candidates (4 given
    in 8 rounds), both judgements' live probes through the desk, the end's served while waited for.
  - NOT CHECKED: anything on the 5070; the lab's lie on a device.
  - TUTORIAL: §16.10, the best of several (a worked choice), the live probe and its desk; the lab's lie and its new
    loop; the returns' probe's fleet without the slots.
  - Brainstorm: B551 to B554.
  - NEXT: B529 with B530 (the rise's past ring; kept rises as ways); Simon's look at the lab when he can.
- Dec 3 (14:37, Simon: "C"; 15:10: "Stuck?" - a dry run's minutes in one call, the app showing nothing): B529 AND B530
  BUILT (their notes).
  - THE BODIES' PAST (B529): every character recorded each decision and kept on a host ring; a kept rise begins two
    seconds before its get-up was given; a live start is prepared over the body's own last second and a half.
  - THE KEPT RISES AS WAYS (B530): `task.kept_rises` names an earlier run's chosen get-ups; the newest rises become
    ways the rule rises by beside the motion capture, counted as their own origin in the round log and the report.
  - FOUND: the two clocks (B529's note). The minute and the flow keep 60 frames a second, the decisions 30: the
    window from whole decisions never applied, and every kept rise would have been refused at the next run's start.
  - CHECKED: lint, doc-folds; robot_lab's tests (the report's kept column, the recipe's problems and its text); the
    kit's test of the database's takes and the kept rises as ways (alone, beside the take, the flow's absent); the
    Debug trainer (`--layout`); the native and web labs; dry runs on lavapipe under the 7 GB cap - N8's 03 with two
    kept rises from a stand-in folder, one at 30 frames a second (4 clips with their mirror images, the slower read
    at the minute's clock, the rule's menu holding them, 8 rounds, both judgements, the log's kept columns), and N8's
    02 with its starts prepared over the ring (14 bodies sampled, 1 given, the live probe at both judgements).
  - NOT CHECKED: a kept rise begun in training (the stand-ins - a dry flow's rollouts - were never the nearest lie);
    a body's own rise written (no body rose on its get-up in a dry run); anything on the 5070.
  - TUTORIAL: the body's own past (the two clocks, a sketch), the chosen rise begun with its past, the kept rises as
    ways; the rises' origins and the log's columns.
  - Brainstorm: B555 to B558.
  - NEXT: Simon's look at the lab; a night with 02's rises kept as ways when he asks for one.
- Dec 3 (15:39, Simon: "We still have maybe 20 turns before we get night run results and can launch more tests.
  Review recent code and make it more understandable. Look at the tutorials, make them better, with more diagrams"):
  THE TWENTY TURNS OF READING proposed (§11, R1 to R10); R1 DONE.
  - THE CODE: the three makers of a body's candidates - the trainer's loop, its live probe, the lab - did each step
    their own way; now one shape, the maker's (`readStartIntoRows`, `makeCandidates`, `freeCandidates`). The round's
    giving split from the slot's writing (`beginInFreeSlot`). The loop's doc gained a map of the pieces and where they
    live; the probe's books their fields' words; the maker's window its new meaning (a body's past, or its present
    held).
  - THE TUTORIAL (§16.10): six figures - the round between host and device, a slot's life to scale, the two clocks
    and the window over the past, the best of four as shares of the bars, a night's runs around the chosen, the
    probe's desk as a sequence. FOUND stale: "the device keeps no world's past", the reason given for serving only
    still bodies - the reason is now the lie itself.
  - CHECKED: lint, doc-folds; the Debug trainer; the native lab; the figures rendered (rsvg, then in the page with
    Chrome).
  - NEXT: R2, the ways.
- Dec 3 (19:11, Simon: "C"): R2, THE WAYS, DONE (§11's note).
  - THE CODE: `ruledWay` (the fleet's) and `ruledWayFor` (a body read back) were two copies of the rule's table, each
    with its rise and its walk built in place; now the table is one function (`ruleVerdictOf`, `RuleVerdict`) and
    each rule a four-way switch over it, the rise and the travel shared (`ruledRise`, `ruledTravel`), the fleet's
    walk carried on in its own function (`carriedOnWay`). The menu's and clips' docs name the kept rises; a doc that
    belonged to `bestWayFrame` moved off `ChosenFrame` onto it.
  - FOUND, reading them side by side: the device's rule never steers a walk again once chosen (B560).
  - THE TUTORIAL: four figures in the ways - a walk placed toward home seen from above, the rule as a map with a
    fallen start's path, a normal read as a share (the three thirds of the draws), a planner's candidates at its
    first choice and once committed.
  - CHECKED: lint, doc-folds; the kit's five tests of the rule, the coded ways and the replans (13 of the ways'
    tests); the Debug trainer; the figures in the page.
  - Brainstorm: B559, B560.
  - NEXT: R3, the returns' probe and the judge.
- Dec 3 (20:19, Simon: "C"): R3, THE RETURNS' PROBE AND THE JUDGE, DONE (§11's note).
  - THE CODE: `probeReturns` read top to bottom is now its outline - keep the starts, make the fleet, begin every
    start, then decision by decision the ways, the blends, the physics, every character read - each step a named
    function or `ReturnReader`, its scratch in one place. The judge's four returns' probes of a clip, each a call of
    sixteen arguments differing in four, now one line each (`ClipReturnsProbes`).
  - THE TUTORIAL: the four kinds of start in one figure; a start's measures on a timeline (a stumble breaking a hold,
    a measure counted staying counted, back needing the three at once).
  - CHECKED: lint, doc-folds; the kit's 17 tests of the returns' probe and the live probe; the Debug trainer; the
    figures in the page.
  - Brainstorm: B561, B562.
  - NEXT: R4, the kinematic flow.
- Dec 3 (22:18, Simon: "C"): R4, THE KINEMATIC FLOW, DONE (§11's note).
  - THE CODE: `runFlowPhase` read top to bottom is the phase's outline - read back or resume, the takes and the
    table, the networks, the autoencoder's share, the space, the flow trained and kept, then three named tails: the
    rollouts sampled (`sampleFlowRollouts`), made clips and measured (`writeRolloutClips`), the get-ups probed and
    baked (`probeAndBakeFlowGetUps`). A get-up's judgement against its bar - began standing, too fast, as the bar,
    computed as three booleans, one of them twice - is one verdict of five in `character_flow` (`GetUpVerdict`,
    `GetUpReading.verdictAgainst`), lay on and late apart; the probe counts and bakes by it.
  - THE TUTORIAL (§13.11): five figures - flow matching on straight paths (a training pair, four Euler steps), the
    projection on one number with an error fading, a rollout chunk by chunk with its goals, the rise goal of a take's
    frames, the five verdicts on one time line; the get-up probe's four cases became the code's five, with the
    verdict's and the reading's folds.
  - CHECKED: lint, doc-folds; the get-up reading's test, now with the verdicts; the Debug trainer; the figures in the
    page (two relaid: the projection's labels into a small table, the rollout's box).
  - Brainstorm: B563, B564, B565.
  - NEXT: R5, the chunk code.
- Dec 3 (22:59, Simon: "C"): R5, THE CHUNK CODE, DONE (§11's note).
  - THE CODE: the count of a rollout's chunks and the frames its room holds were worked out in four places - each
    flow's reservation inline, each flow's helpers - now `rolloutChunks` and `rolloutRoomFrames`, beside
    `RolloutShape`, with a test (twenty frames in chunks of six: four chunks, a room of twenty-five; none for none).
    The host's path scale, copied into both flows, is one function. Each flow's `sampleRollouts` loops over its chunks
    and records each with `recordChunk` - the device's chunk side by side with the host's one-row transcription it
    is tested against.
  - THE TUTORIAL (§13.12): four figures - one lying start in the two spaces (the frame latent's nearest pose against
    the pose itself), the chunk autoencoder with x_0 going around the code, the chunk's worked example as a plot (three
    terms, one direction), a rollout's chunks one after another (in place of the ASCII sketch); the rollout's room
    worked through in the text; both flows' `recordChunk` folds.
  - CHECKED: lint, doc-folds; the Debug trainer; five of the learning kit's tests - the new chunks and room, the
    chunk code learning the walk (its device rollouts against the host's), the kinematic flow's walk (the same), the
    flow in chunks, both spaces fitting the trainer's buffers; the figures in the page.
  - Brainstorm: B566, B567, B568.
  - NEXT: R6, the kept flow and the lab.
- Dec 3 (23:17, Simon: "C"): R6, THE KEPT FLOW AND THE LAB, DONE (§11's note).
  - THE CODE: the lab read each of a run's files with its own path buffer, path and read - eight times; now one
    function (`readRunFile`), each reader a line and its refusal. `LabGetUps` begins the slot as his way in one place
    (`beginSlotWay`: the roots refreshed, the way placed on his own trajectory frame) for his lie and for a get-up,
    and `update` checks once, before its switch, that a character in any phase but watching is still on the slot.
    The trainer's trial lies are written by a function of their own (`writeTrialLies`), out of `keptFlowOf`.
  - THE TUTORIAL: three figures, each in place of an ASCII sketch - the lab's four phases as a state machine (§11's
    lab section), the kept flow's three files with who writes and who reads them, the kept flow laid after the
    learner's buffers (§16.10).
  - CHECKED: lint, doc-folds; the Debug trainer; the native lab; the figures in the page. The dry runs of the chunk
    flow and of the live get-ups with the portable trainer (a whole build's buffers are past llvmpipe's 128 MB
    binding): the flow phase's every measure as before R4 to the last digit - the rollouts, the get-up probes' counts
    under the new verdict, the trial lies' rise - so R4's split, R4's verdict, R5's chunks and R6's trial lies change
    nothing they measure. The servo's returns probe as before to the digit, the policy's fallen starts too.
  - FOUND, NOT YET EXPLAINED: the policy's blended start at the dry run's first judgement - the untrained policy -
    measures a jerk of 4.69 of the reference's in three runs of today's code, where the two runs before R2 measured
    4.45; its path, every other kind (within the run-to-run noise, about 0.02) and every servo line unchanged. The
    probe's loop has the order it had (checked against an older copy of `probeReturns`: the ways, the blends, the
    actor, the physics, the reading); moving the blends after the actor gives 4.08, so the order matters but is not
    what moved. Without the code as it was before R2 the change cannot be bisected here; B572 would have shown at
    once whether the judged policy or the probe moved.
  - Brainstorm: B569, B570, B571, B572.
  - NEXT: R7, the trainer's long functions - and first, B572 and the blended start's 4.69.
- Dec 4 (01:52, Simon: "C"): R7, THE TRAINER's LONG FUNCTIONS, DONE (§11's note).
  - THE CODE: `runSuperTrack` reads as the run's outline - the servo measured, the learner made, the characters put
    on the device, the first lines said, the rounds - and `main`'s setup as two steps, the recipe's files settled and
    the dry run's folder made, each refusal now an error (`error.RunRefused`) the caller turns into the refused exit.
    The round loop is its own outline: the ask served, the acting, the training, then six named steps - the round's
    line, its times kept, the recent rounds, the judgements advanced, the planners' lines and their ways. Three docs
    found heading the wrong function (a function had been inserted between a doc and its own): `syncMirror`'s,
    `waitForReadback`'s (half of it above `nonfiniteCause`) and `runSuperTrack`'s, each put back.
  - FOUND (B572): the judged policy differs between two dry runs of one trainer from the first judgement. That
    judgement is at iteration 1, the end of round 2, after 10 updates of the world model and 2 of the policy - round
    2's progress line is said after the judgement has begun, which is why the R6 entry took it for the untrained
    policy. By part, the normaliser and the flow are the same in every run, the weights never. The states saved at
    that round, compared number by number: the world model apart by up to 3e-4, the policy by 1e-4, its slow average
    by 1e-6, Adam's moments likewise - and the push top's share, 0.00275 against 0.00257. The pushes' top follows
    the training clock (`robot.PushTop`), so from round 2 the pushes, then the data, then every weight differ with
    the machine's timing. The policy's probe lines move with the judged policy (the twin's and the drifted starts'
    jerks by up to 0.3 between runs): the R6 entry's "within the run-to-run noise, about 0.02" was wrong.
  - STILL NOT EXPLAINED: the blended start's jerk at the first judgement does not move with the rest - 4.69 in five
    runs of the R6 and R7 trainers, 4.45 in both runs before R2 - and at the second judgement every run gives 4.76.
    Something between R1 and R6 changed what the first judgement's blended start measures; without the old code it
    cannot be bisected here. B573 would make every later change of the kind show to the digit.
  - THE TUTORIAL (§10.7, "A round, step by step"): a figure of the round - its steps with the function of each, the
    files they write, the judgement's thread beside them - and the fold of `advanceSuperTrackJudgements`.
  - CHECKED: lint, doc-folds; the Debug trainer; the portable trainer's dry runs of the live get-ups, four with the
    split of `runSuperTrack` and `main` (two to their end, two to the first judgement), one with the round loop's: the setup and round 1 the same to the digit
    as before R7 (the times aside), every later line in its place, both judgements; the first round's states compared;
    the figure rendered.
  - Brainstorm: B573 to B576.
  - NEXT: R8, the zimrnum tutorial's figures.
- Dec 4 (12:01, Simon: "C"): R8, THE ZIMRNUM TUTORIAL's FIGURES, DONE (§11's note).
  - THE FIGURES, the page's first four: a tensor's layout (§6.2 - one store of twelve numbers and four views of it,
    the tensor, its transpose, a slice and a broadcast row, each cell the offset its view reads, one number found
    through three of them); the product's two loop orders (§9.1 - the specification an element at a time, `matmul` a
    strip of columns at a time, the same sums in the same order); a kernel's tiles (§12.2, a new section - the tiled
    product's workgroup a tile of C, the inner index in steps of 16, two barriers a step, a lane past the edge masked
    by multiplication); the tape (§16.2 - the XOR network's twelve values in the order they were made, forward
    appending, backward walking the list from its end, the constants passed over).
  - THE PAGE: its section numbers, the links to them and its contents now kept by doc_folds, the page added to its
    list for those alone (its folds stay zimrnum_ref's, which carry no `data-src`). 46 links showed numbers one
    chapter off; the hand-kept contents listed chapters out of order and few of their sections. Three chapters that
    only pointed to the zimrrl tutorial are one now (15), Diffusion numbered (18), the tape's convolution section
    numbered (16.6), and "slice and concat, and why they were missing" is "slice and concat on the tape".
  - THE CODE: `Tensor.base`'s doc says what the base is and how a fast path reads a contiguous view
    (`data[base..][0..size()]`) instead of how it came to be; `isContiguous`'s says the same; `Graph.scratch`'s gives
    its reason without the browser's story; zn_matmul.zig's docs lose their asterisks, the tiled kernel's describes
    its walk, and the line about the entries' list, which headed `matmul_bt`, is back on `kernels`.
  - CHECKED: lint, zimrnum-ref, doc-folds, doc-gate, doc-sync; ast-check of the Zig files changed; the four figures
    rendered alone and in the page.
  - Brainstorm: B577, B578.
  - NEXT: R9, the gpu-compute tutorial's figures.
- Dec 4 (12:28, Simon: "C"): R9, THE GPU-COMPUTE TUTORIAL's FIGURES, DONE (§11's note).
  - THE FIGURES, the page's first three. A DISPATCH (§1.1), in place of the text sketch: run(kernel, 150) with
    workgroups of 64 - three workgroups, 192 invocations, each workgroup two subgroups and one workgroup memory, ids
    150 to 191 past the data and returned at the guard - with the three rules beneath (a subgroup in lockstep, a
    workgroup's lanes sharing and waiting, a dispatch's workgroups in any order). THE FOUR KINDS OF MEMORY (§1.2),
    beside the table: two workgroups on their compute units, each lane's private memory, each workgroup's own
    shared memory, and every lane reaching the fluid's storage buffers and the uniform. A GPU PIPE's LIFE (§7.4):
    made once - the build's Zig, SPIR-V and WGSL, initGpu's buffers, bind groups and pipelines - then three frames,
    each one batch recorded and submitted, the GPU behind the host, and readLatest asking for a copy in frame 1,
    finding it in flight in frame 2 and reading it in frame 3.
  - THE CODE: `initGpuMaking`'s doc, whose wrap began a line with a dash, rephrased.
  - CHECKED: lint, doc-folds, doc-gate, doc-sync; the three figures rendered alone and in the page.
  - Brainstorm: B579, B580.
  - NEXT: R10, the report's sections and a figure of its tables - or N8's results, if they have come.
- Dec 4 (12:49, Simon: "C"): R10, THE REPORT, DONE (§11's note) - and with it the twenty turns of reading.
  - THE CODE: `RunsReport.write`'s doc is the report's contents - the sixteen sections in the order a reader meets
    them, the files each reads and the question each answers. Each section's doc now opens with the title the reader
    sees (THE RUNS, THE JUDGE, BY ITERATION, CLIP BY CLIP, AT EACH RUN's END were described in other words). The
    kernels' doc sat above `writeFlows`, ahead of the flows' own - a function inserted between a doc and its own, the
    fifth such found in these turns - and is back on `writeKernels`. The report's doc, which listed half its
    sections, names every kind.
  - THE TUTORIAL ("The report", §10.7): a figure of report.txt top to bottom - each section, the files it reads and
    what it answers, grouped by what they read - with `write`'s fold.
  - CHECKED: ast-check, lint, doc-folds, doc-gate, doc-sync; the figure rendered.
  - Brainstorm: B581, B582.
  - THE READING TURNS IN SUM (R1 to R10): the trainer's long functions read as outlines of named steps, the lab's
    and the flow's steps named, the tests' and tutorials' figures added (robot-mocap: each R turn; zimrnum: its
    first four; gpu-compute: its first three; the report's map), five docs found heading the wrong function, and the
    run-to-run variation of a dry run traced to the pushes' clock (B572, B573).
  - NEXT: N8's results when they come (P1's reader, then P5); meanwhile B573, a dry run that repeats itself, is the
    one tool worth building before them - every later change could then be checked to the digit through training.
- Dec 4 (12:56, Simon: "C"): B573, A DRY RUN THAT REPEATS ITSELF, BUILT (§14's note).
  - THE CODE: `lab.GenoControls.minutes_a_round`, the training clock by rounds - above 0, `superTrackMinutes` is the
    run's rounds at that many minutes each, and `superTrackActiveMinutes` the same (no pause is a round); the
    progress keeps it from the recipe. A dry run's is 0.25. `lab.FlowReference.updates`, a phase counted - above 0,
    `trainAutoencoderForBudget` plans that many updates from the first and times none for a plan, and
    `flowUpdatesForBudget` returns it. A dry run's phase is counted at its timing's 20.
  - FOUND: two dry runs of 02 on one build are now the same to the digit - the judged policy's fingerprints at both
    judgements, judge.csv byte for byte, log.csv but for its four time columns, every console line but for its times.
    Two dry runs of 01 likewise: flow.znet byte for byte, the flow's measures the same. llvmpipe's dispatches are
    repeatable, and the pushes' clock was the only thing between two runs.
  - THE 4.69 EXPLAINED: on the clock by rounds, the first judgement's blended start reads 4.45 in both runs - the
    number of the two runs before R2. The 4.69 every R6 and R7 run read came from their wall clock's pushes, not from
    their code; R7's open item closes.
  - THE DRY RUN's FLOW CHANGED, deliberately: a counted phase sets its autoencoder's schedule over its 20 updates from
    the first, where the timed one ran its first 20 under the recipe's own count and fixed it only after them. The
    dry runs' flows from before are not this build's (02's dry runs start from 01's flow, so its numbers moved too).
  - THE TUTORIAL: the push line's paragraph (a run on the clock by rounds) and the dry run's (its clock and its
    flow's count, two dry runs alike to the digit).
  - CHECKED: lint, doc-folds, doc-gate, doc-sync; the Debug trainer; the test "the clock by rounds" (the working
    clock by default, a dry run's a quarter minute a round, written as read); the portable trainer's two dry runs of
    02 and two of 01.
  - Brainstorm: B583, B584.
  - NEXT: N8's results when they come. A refactor's check is now two dry runs compared number by number (B583
    would keep the numbers); B584 asks one pair of short runs on the 5070.
- Dec 4 (13:51, Simon: "Proceed", after five ideas proposed - in order: B575, then B574 with B584, then B582; B578
  and B579 as N9's ablations): B575, THE SLOW AVERAGE's WARM-UP, BUILT; THE RUNS' DIGITS COMPARED (B583's
  comparison, B584's check) BUILT (§14's notes).
  - THE CODE: `zm.polyakWarmDecay(T, decay, update)`, beside `polyakFollow` - min(d, (1 + n) / (10 + n)), its doc
    the start's share, the span and the shape (EDM2's power-function average, exponent 8). `followPolicyAverage`
    follows at it. In the lab: `RunFile.isDigitsTable`, `isTimeColumn`, `DigitsDifference`, `DigitsComparison`
    (`compare`, `isSame`, `rowName`), `TrainerExit.digits_apart` (5; `startVerdict` reads it as the machine's, never
    a run's exit). In the trainer: `--compare` and `--with`, `compareRuns`, `sayDigitsComparison`, `columnName`.
  - FOUND: 02's dry run before and after B575, compared - log.csv the same to the digit, judge.csv and returns.csv
    apart from the first judgement on; the other 13 tables the same. Nothing in N8's recipes trains on the judged
    policy; the judged numbers of every early row change.
  - THE TUTORIAL: "The average's warm-up" (the table of decays and the start's share; a figure of the lag, constant
    against warmed up; `zm.polyakWarmDecay`'s fold); "Two runs compared" (the command, the times left out, the
    output read, the pair). The dry run's paragraph rewrapped.
  - CHECKED: lint, doc-folds; zimrmath's test of the warm decay (the decays, 6/132 and 10! 11! / 20! of the start
    after 2 and 10 updates); the resident's test of the average, now the warm recurrence bit for bit on the CPU
    twin; the lab's test of the comparison (the same but the times, the first field apart, the rows both hold, a
    row ending early, headers apart, the row's name); the portable trainer; two dry runs of 02 and their comparison.
  - Brainstorm: B585 to B587.
  - NEXT: idea 1's pair runs on the 5070 when Simon asks (B584's note: the recipe and the two commands); then B582,
    the judge's starts from the training's falls. N8's results first whenever they come.
- Dec 4 (15:02, Simon: "C"): IDEAS 3 TO 5 RE-READ BEFORE BUILDING; B578, THE PRICE OF A FALL, BUILT as a return past
  the horizon without a critic (§14's notes).
  - RE-READ: B582 parked - the probes already separate runs where the judge saturates, and a run's own falls are no
    yardstick shared between runs. B579 parked - two updates a round at 2.8e-4 seldom leave the next round's data,
    and a leash to recorded actions pulls toward old behaviour (B587 would measure it). B578 smaller than proposed:
    the reward's survival already carries the termination; what is missing is the price.
  - THE CODE: `zn_mlp.Params.lat_horizon_value` (the spare word of the bootstrap's group) and `lat_survival`
    starting its walk from gamma^H x it where no critic gives a value; `RewardLoss.horizon_value` and
    `RewardLoss.horizonValue` (share x r_max / (1 - gamma)); `rewardSurvival` passing it; the kernels' check walking
    a value too. `Options.policy_horizon_share` (saved, ZSTSTA33, its padding word after it); the resident's
    reward loss given it, its place asserted (the reward, no critic, a discount below 1). The lab's
    `SuperTrackLearner.policy_horizon_share` and `horizonShareProblem`, called with the learner's other checks.
  - FOUND: 02's dry run at 0 the same to the digit as before the change (16 tables); at 0.5, apart from round 3.
  - THE TUTORIAL: "The price of a fall without a critic" - the price's arithmetic at the recipes' numbers, and a row
    whose certain fall costs 0.1 without it and 2.9 with it; the survival's paragraph names the three returns past
    the horizon; the state file's sketch given its current version.
  - CHECKED: lint; the kit's test of the survival walk, now also with a return past the horizon (row 0 the worked
    example's -5.1, -5.58, -1.8; row 1's certain fall -2.9); the lab's test of the share's refusals (from 0 to 1, a
    NaN, the distance's loss, a critic, a discount of 1); the portable trainer; two dry runs of 02 compared.
  - Brainstorm: B588 to B590.
  - NEXT: B581, the night in one screen with the probes marked against the control (B582's reading done soundly),
    unless N8's results come first. N9's candidates so far: the price at 0.5 (B578), the round clock and the pair
    (B584).
- Dec 4 (16:00, Simon: "C"): B581, THE NIGHT IN ONE SCREEN, BUILT (§14's note).
  - THE CODE, in the lab's report: `RunsReport.Mark`, `shareMark` (the two-proportion test, the repeats' gap the second
    yardstick), `trainingMark` and `trainingRepeatsGaps` (out of `writeTraining`, which now reads them), `probe_ways`,
    `ReturnsCount` and `returnsCountAt` (out of `writeReturnsProbe`, which now reads them), `Share`, `ProbeReading`,
    `probeShareAt`, `probeMark`, `fallenMark`, `judgeMark`, `writeTrimmedLine`, `OneScreenReadings`,
    `writeOneScreenMarks`, `writeOneScreen` - first in `write`. A file-scope `trimEnd`, its three inline uses with it.
  - FOUND: the second night's report read again (its seed repeat unrecognised, its recipe older): the repeat marks 3
    of 7 training bins against its own recipe - without a repeat's gap, the training's marks overcount; the screen now
    says so under its legend. The dry runs' report: every column present, every mark within the noise.
  - THE TUTORIAL: "The night in one screen" - an invented screen read column by column, the two-proportion test with
    its worked numbers, the caution about repeats; the report's figure given its first row.
  - CHECKED: lint; the lab's report tests, two new - the shares' marks (worse, within, better, within a repeats' gap,
    pooled at 0 and 1, nothing counted) and the screen's four lines to the character (the control; the ablation, its
    training "+1 -0 /2", the judge and both speeds better; the repeat within the noise and named; the run cut short
    compared at its own iteration); the portable trainer's report of the dry runs and of the second night.
  - Brainstorm: B591 to B593.
  - NEXT: N8's results, read through this screen first. N9's candidates so far: the price at 0.5 (B578), the round
    clock and the pair (B584), a repeat of the control (B593).
- Dec 4 (19:03, Simon: "Brainstorm ideas for improving the speed and quality of the kinematic flow. Maybe
  flowdpg-like ideas, consistency, rectifying? Maybe we should work on the final flow student for direct pd targets?
  Brainstorm wide. Lets find really powerful ideas to really revolutionise this."): THE KINEMATIC FLOW's BRAINSTORM,
  B594 to B610 (§14).
  - READ FIRST, the flow kit: two mechanisms behind the nights' artefacts - the chunk's decoder carries its frame
    before (trained on the takes' frames alone, the flow's condition noised while its target stays clean), and every
    sample's noise is fresh. H5's refit and the kept rises (B525, B530) are already PARC's loop; the brainstorm adds
    its levers.
  - THE ORDER PROPOSED: B594 the inertialised funnel (B595 with it); B596 the refit paired, a physics reflow; B600 one
    step and B601 the search it buys; the student next as section 11's item 14 has it (B605), one-step and improved
    through the world model (B606); B604 the noise steered by SuperTrack's gradient through the one-step student. Free
    or cheap beside them: B599 the rise goal guided, B597 the artefacts' gradient, B598 the average once the flow
    trains during a run. The long road: B608, states and commands from one flow.
  - THE EVIDENCE READ: MeanFlow, the shortcut models (by MeanFlow's comparison), FlowDPG, Flow Q-learning, OFQL, SAC
    Flow, DSRL, latent steering over MeanFlow, PARC, PhysDiff, PhysMoDPO, Diffuse-CLoC, BeyondMimic, PDP, Streaming
    Flow Policy, Self Forcing, DRaFT, EDM2's averaging and a speech model's counter-finding.
  - No code this turn; the tutorial unchanged.
  - NEXT: N8's results, read through the one screen first; then B594 (a flow phase's ablation, an N9 candidate beside
    B578, B584 and B593), or straight to S1 and S2 with B600's objective from their first line.
- Dec 4 (19:40, Simon: "Continue. Implement the new things in the best order."): B594 THE FUNNEL and B599 THE RISE
  GOAL GUIDED, BUILT (§14's notes). The order kept from the brainstorm: the data around the takes first, the free
  sampling knob beside it; next the one-step flow (B600), then the refit paired (B596).
  - THE CODE: `zm.restSpringShare`, `zm.restSpringRate` (and `DoubleSpring`'s doc set right on its half-life);
    `zn_mlp`: `TimescaleColumn.travel`, the window's four floats, `timescale_push_rate` (the spare word of the
    speed's group), `timescalePush` read by `timescale_rows`; `flow_goal_guidance` the kernel, its weight the rise
    goal group's spare word. `character_flow_kit`: `TimescaledWindow`'s push, `FunnelSettings`, `Funnel` (`init`,
    `distance`, `meanStep`, `pushWindows`), both autoencoders' `push_rate`; `KinematicFlowSettings.goal_guidance`,
    `isGuided`, `sampleRows`, `recordSampleVelocity`, `sampleVelocityHost`, both flows' `zero_goal_at` and pass rows,
    their host samplers' free velocity. `lab.FlowReference.funnel`, `funnelProblem`, the guidance's check. The
    trainer's `TrainingTable.funnel`, `FlowBatches` pushing after the speeds, `FlowNetworks.setPushRate`, the phase's
    line naming the funnel and the takes' mean step.
  - FOUND: the chunk flow's dry run with neither is the run before them to the digit (15 tables); with a quarter
    pushed it trains (the takes' mean step 2.82 in the funnel's units) and differs from round one; guided at 2, only
    the three tables of get-ups asked to rise differ - every free rollout reads one velocity both ways.
  - THE TUTORIAL: "Pushed windows" (§13.13: the spring, the partner and the size, what is never pushed, the recipe;
    a figure of a pushed window and of the push left frame by frame; `timescalePush` and `Funnel.pushWindows`
    folded); "Asking harder" beside the rise goal (the mix, its cost and where it acts; `recordSampleVelocity`).
  - CHECKED: lint; zimrmath's spring test; the kit's speed test (a window grown to four floats), a pushed window's
    kernel test (by hand and against the host's reading), the walk's frame flow with a whole batch pushed against
    the host's reading, the walk's chunk flow guided at 2.5 against the host's guided steps (and apart from the
    unguided), the kit's 52 flow tests; the lab's recipe tests of both; the portable trainer; three dry runs.
  - Brainstorm: B611 to B615.
  - NEXT: B600, the shortcut model's one step (the step size an input, its targets its own two half steps), then
    B596 (each live get-up's noise kept, the refit paired). N9's candidates so far: the price at 0.5 (B578), the
    round clock and the pair (B584), a repeat of the control (B593), the chunk flow with a quarter pushed (B594),
    the live get-ups guided at 2 (B599).
- Dec 4 (20:39, Simon: "I am noticing the function flow_goal_guidance which is snake case, but functions should be
  camelCase unless there is a good reason? Are there other such violations?"): THE FUNCTIONS' NAMES AUDITED, no code
  changed.
  - FOUND: every snake_case function in a GPU kernel module is a kernel, and every kernel there is snake_case - 326
    of them (zn_mlp 189, robotgpu 67, zn_unary 27, zn_binary 24, zn_train 7, robotgpu_probe 6, zrl_binary 4,
    zn_matmul 2); `flow_goal_guidance` followed that. No technical reason holds it: a kernel's name is its SPIR-V
    entry (`kompute.installKernel`'s `@export`), its WGSL entry and its dispatch string, and the examples' kernels
    and kompute's own docs are camelCase through the same path ("clearGrid", "particleStep"). Outside the kernels:
    105 ordinary functions (web.zig's 84 wrappers around its `js_*` externs; zimrmath 6, `log2_int` std's spelling;
    codecs 4, spv2wgsl 4, one each in ui, zimrphysics, robot_mjcf, robot, two examples and files_html); 108 exports
    not published through `@export` (bridge_slice's two, the C-to-JS fixtures' 106 `run_test`); 9 keyword escapes
    with a trailing underscore (codecs' `u8_`, `u32_`, `u64_`, ui's `union_` and `fn_`, the bridge's `catch_`).
  - NEXT: Simon's call on the kernels (renamed, or the rule's written exception); then a zimrlint rule for
    functions' case, opt-in first, and the renames in order - the ordinary functions and the exports, then the
    kernels with their lists, dispatch strings and docs if they go too. Then B600 as planned.
- Dec 4 (20:52, Simon: "I dont think we want a lint rule just yet, and i dont feel like working on renaming
  functions for too long, for small benefit. Maybe try to renames the ones that are easy to do and that you think
  will make our code easy to read and more consistent?"): THE EASY RENAMES, DONE. No lint rule; the kernels, web.zig's
  84 wrappers, the C-to-JS fixtures and the keyword escapes left as they are.
  - THE CODE: zimrmath `turnRadians`, `xyzLaneMask`, `xyLaneMask`, `xSignMask` (each given its doc), `log2Int`,
    `cmandelbrotStep` (the three fractal shaders, the Julia page and math.md with it); codecs' BVH test helpers
    `bvhQuatMultiply`, `bvhAxisQuat`, `bvhQuatRotate`, `bvhReferenceKinematics`; spv2wgsl's `pass1Walk`,
    `pass2Decorations`, `pass3TypesGlobals`, `pass4Functions`; ui's `freePendingKey`; zimrphysics' `edgeBit`;
    robot_mjcf's `bodyRestPosition`; robot's `acos_cos` gone - it was `@cos`; the examples' `rectangle` and
    `planCentreOfPressure`; files_html's `writeInlineMarkdown`; bridge_slice's two exports now `pageMain` and
    `frame`, published as `zimr_page_main` and `zimr_frame` with `@export`.
  - CHECKED: lint (the backends tutorial's fold of the passes regenerated); zimrmath's, codecs' and spv2wgsl's tests;
    the bridge slice and the julia, mandel-julia, mandel-sidebyside, textured-curve and humanoid pages built.
  - NEXT: B600, the shortcut model's one step.
- Dec 4 (21:01, Simon: "Good. Continue"): B600 BUILT - the shortcut model for the chunk code's flow, the paper's
  numbers checked against its text and its code (L 7, a quarter of the batch, EMA 0.999, the level as the network's
  input, the clips at 4, flow matching's times on the finest grid).
  - THE CODE: zn_mlp's `flow_shortcut_levels` and `flow_shortcut_first_row` (the chunk code group's two spare words);
    `shortcutStepColumn`, `shortcutGridTime`, `shortcutLevelOf`, `shortcutClip`, `shortcutRow`,
    `shortcutPathPoint`; `code_flow_rows` on the grid with the finest level's column; `code_sample_begin` writing
    the sample's level; the kernels `shortcut_rows`, `shortcut_midpoint`, `shortcut_target` (listed). The kit:
    `KinematicFlowSettings.shortcut_levels`, `shortcut_share`, `shortcut_target_follow`, `isShortcut`,
    `finestSteps`, `shortcutRows`, `sampleStepColumn`; `ChunkCodeFlow.averaged` (its start the network's, followed
    by `polyak`, given the loaded weights too), `inputWidth` with the settings, `rowWidth`, `firstShortcutRow`,
    `recordShortcutTargets`, `weightShape` [7]u32 with the levels; the host sampler's column; the frame latent's flow
    refuses a shortcut. The lab's `shortcutProblem`; the trainer's shortcut line.
  - CHECKED: lint; the kernels on the twin against the host's arithmetic (the grid, the rows, the clipped midpoint
    and target, the sample's column at 4 and 1 steps); the walk's chunk flow as a shortcut (60 updates, the average
    lagging the network, one-step rollouts against the host's); the lab's tests; the portable trainer; dry runs - the
    shortcut's recipe (L 7, one step), the chunk flow without it the same as before in all 15 tables, the live
    get-ups' recipe.
  - Tutorial: §13.14 "The shortcut model" (the mean a single step lands on, the half steps' target drawn, the batch's
    levels for L = 3, the averaged network and the clips, sampling, the recipe; four folds).
  - Brainstorm: B616 to B620.
  - NEXT: B596 (each live get-up's noise kept, the refit paired). N9's candidates: the price at 0.5 (B578), the round
    clock and the pair (B584), a repeat of the control (B593), the chunk flow with a quarter pushed (B594), the live
    get-ups guided at 2 (B599), the chunk flow as a shortcut sampled in one step (B600).
- Dec 4 (22:35, Simon: "C"): B596 BUILT - the refit paired, a physics reflow: each chunk of a chosen rise learned from
  the noise that drew the chunk its body was given, read where the body lived it.
  - THE CODE: the live loop keeps each chosen get-up's noise and its start in the rise and writes
    `chosen_noise_NNNNN.znet` beside the pair (`lab.ChosenNoise`, `RunFile.chosenNoiseName`; `LiveFlow.noiseFloats`,
    the samplers' `out_noise`; `ChunkCodeFlow.rolloutNoiseOf`; `NetworkFile.blockNumberCount`). `ChosenTakes.paired`
    and `most_lag_seconds` (the rises alone, `start_from` required). The trainer's `ChosenSet.initPaired`,
    `readLikeReference`, `readPairing`, `pairWindows`, `ChosenPairs`; `character_flow.bestLag`; the kit's
    `PairedWindow`, `ExampleWindows.pairPool` and `drawFrom`, `TimescaledWindow.noise_row` (five floats a window),
    `ChunkCodeFlow.reservePairedNoise`/`uploadPairedNoise`, the funnel leaving paired windows alone; zn_mlp's
    `flowSourceDraw` and the paired noise's params group. A chosen take too short to prepare is refused
    (`Preparation.leastFrames`), not asserted on.
  - CHECKED: lint; `bestLag` on the walk (three frames late found late, on time found on time); the noise file
    written as read and refused for another code or chunk; the lab's refusals; the kernels' paired source on the
    twin (rows by their window's noise, the others their own draws, a shortcut row the same); the paired pool's
    draws (its share among its windows alone, speed 1, each its noise); the chunk code's five tests; the trainer; dry
    runs - the live recipe writing the noise beside its pair (its log otherwise as before), a paired refit on a
    stand-in rise (15 chunks paired, a lag of 2 frames), and the chunk flow unpaired the same as before in all 15
    tables.
  - Tutorial: "A refit paired" after the refit on the chosen (the noise file in the chosen folder's sketch, the
    pairing drawn, the start, the lag and the chunks, the recipe; three folds).
  - Brainstorm: B621 to B625.
  - NEXT: B601 (the one-step flow's speed spent on many candidates a body), then the student (B605, B606). N9's
    candidates add the refit paired (B596): run 1's flow refit on run 2's chosen rises, paired against unpaired.
- Dec 4 (23:15, Simon: "C"): B601 BUILT, the live get-ups' side - many candidates a body screened by a cheap reading,
  the best few baked on Geno.
  - THE CODE: `lab.LiveGetUps.baked`, `isScreened`, `bakedCount` (the dry run screens a screening recipe: two read,
    one baked); `GetUpScreen`, `screenOrder` (ranks within the body's risen, the worse of two then their sum);
    `GetUpMaker.decodeRollout`, `screenOfRollout`, `makeBest` (in place of `makeCandidates`: the made and their
    rollouts), `cutAfterRise` (the clip's cut, now shared); the trainer's loop, the live probe and the lab's body
    sampler through `makeBest`, the given candidate's row its rollout - so the kept noise (B596) is the given one's.
    The trainer's live line says how many are baked.
  - CHECKED: lint; the lab's 422 tests (the order worked by hand, the setting's refusals and its dry run); the trainer;
    dry runs - a screening recipe (sixteen candidates, four baked; two read, one baked in the dry run) to its end, its
    live probe giving get-ups; the default live recipe as before.
  - Tutorial: "The many screened" after the best of several (the readings, the ranks, a worked order of six, the
    recipe; two folds).
  - Brainstorm: B626 to B630.
  - NEXT: the student (B605, Track S from S1: PD targets and stiffnesses as the student's own command). N9's candidates
    add B630: sixteen screened at one step against four at four steps.
- Dec 5 (00:20, Simon: "C"): B605 BEGUN - S1's DEVICE HALF BUILT, the pose command (§6's S1 note).
  - THE CODE: robot.zig's `PoseCommandRange` (`ofBox`, `ofLimits`, `ofReach`), `poseCommandValueOf`,
    `poseCommandCoordinatesOf`, `poseCommandTarget`, `poseCommandOf`, `poseCommandRange`, `poseCommandsOf`,
    `poseCommandTargets`, `askedActionNumber`. robotgpu: `StepOptions.pose_command_worlds` and `pose_command_aims`
    (a uniform row), `aimed_pose_commands` and `decision_steps` (world arrays); `reference_targets` split into
    `trackerTargetOf` and `poseTargetOf`; `filter_actions` ramps a pose world's joints (`poseRampShare`);
    `begin_decision_steps` in the decision's start, the count in `advance_frames`; `aim_pose_commands`
    (`pose_aims_program`); `start_pose_commands` last of the new episodes. The host's `Sim.setPoseCommands`.
  - EVIDENCE FOR THE RAMP. Built first: a pose world holding one target a decision, the mean of the tracker's two aims.
    Measured on Geno (floor, a tracker's unfiltered actions): joints 1.9 degrees from the tracker after a decision, 10
    at most, bodies 9 mm - the same maxima for every way of holding, the contacts' doing; floating, the servo alone,
    held targets leave the joints' velocities 1.4 rad/s off. The tracker's actions then made a trainer's (filtered at
    a quarter, sigma 0.1), and three ways compared, floating and on the floor (§6's numbers): the ramp best in
    velocities and drift, and on the floor in joints and bodies; the held mean best only in floating joints (0.34
    degrees against 0.64). The ramp kept; the re-expression made the last aim, which the ramp arrives at.
  - CHECKED: lint; robot.zig's pose command (3 tests: a joint there and back, the filter undone, a model's pose); the
    robotgpu root's 34, two new (the targets of pose worlds against robot.zig's, bit for bit on Geno's boxes and the
    humanoid's limits; the check); the trainer; dry runs 01 (the flow alone) and 02 (the live get-ups) - the defaults
    unchanged (no pose world, no aims).
  - Tutorial: §11.6 "A pose as the command" (the ranges, the ramp, a tracker's decision as a pose and the filter's
    inverse; a figure; six folds).
  - Brainstorm: B631 to B635.
  - NEXT: S1's learning half - the trainer's lane commanded by pose, the records carrying the aimed commands and the
    joints' readings, the student's condition and its target (the filter's inverse); then S2, paired.
- Dec 5 (01:26, Simon: "Review deeply. Find the true best way to code this. Make it understandable. Find ideas for
  performance, quality."): THE POSE COMMAND REVIEWED AND REWORKED.
  - A WRONG RULE FIXED: a limb's stiffness had been re-expressed as applied by the decision's last step; a pose world's
    stiffness passes the same physics-rate filter as a tracker's, so the exact re-expression is the GIVEN stiffness -
    the two agreed only at a filter of 1, today's. `aimed_pose_commands` now holds the joints' numbers alone, of a new
    item kind (`action_joint_numbers`); the stiffness is the decision's own (`actions`).
  - PERFORMANCE: `aim_pose_commands` and `start_pose_commands` one invocation per world and joint, as
    `reference_targets` is (Geno's twenty-three balls in parallel, not in a loop); the step count begun in the
    decision's one start kernel (`begin_decision`, which zeroes the effort too) - a dispatch fewer each decision; the
    aims' switch gone - the program runs where its output is read.
  - UNDERSTANDING: the range holds its middle and half width, and a hold clamps the COMMAND to -1 and 1 - the figure's
    "1.3 held at 1" said as the code says it; the ramp's share one function of robot.zig's (`poseRampShare`), the
    device's `worldRampShare` a reading of it - the CPU fleet will need it for the student's judge (B640); the box's
    flag one helper (`isBoxedBall`) where three kernels spelled out `12 * joint + 3`; a section head for the servo's
    targets; `appliedAfterSteps`, `storeJointCommand`; the check's two measuring functions one (`PoseCheckCopies`).
  - CHECKED: lint; robot.zig's pose tests (4: the ramp's shares now among them); robotgpu's 34, the bit-for-bit
    targets now on all three ranges (Geno without boxes takes the reach); the check's numbers unchanged; the trainer;
    the 02 dry run's judgements identical to B601's.
  - Tutorial: the sketch's setter, the stiffness's sentence, the ramp's fold now robot.zig's.
  - Brainstorm: B636 to B641 (the ranges as a table, the filter inside the targets, a ball's reading through a half
    turn, the planners and the lane, the judge commanded by pose, the floor's drift from many starts).
  - NEXT: S1's learning half, B640 and B639 within it.
- Dec 5 (08:14, Simon: "Continue"): S1's LEARNING HALF BEGUN - THE POSE WORLDS A SPAN IN THE SETTINGS, THE JUDGE's
  FLEET COMMANDED BY POSE (B640).
  - A BUG FOUND BEFORE IT RAN: the pose worlds were the first ones, but a trainer's planners' candidates are its first
    worlds and its characters come after them (`acceptDeviceActing`): the lane would have been the candidates. Now a
    span from any world (`first_pose_world`), the bit-for-bit targets check run with a tracker at world 0 before it.
  - ONE VALUE: the span is part of the tracking settings (`rbt.PoseCommandWorlds`), so no call can leave it at a
    default nobody chose - a trainer names its lane in its acting (`TrainerActing.pose_lane`), a fleet commanded by pose
    describes all its worlds so; the host's setter went.
  - B640: `track.CommandForm` on the CPU fleet - the ramp in `driveOnce` (each physics step told the decision's steps
    taken), the pose targets with nothing under them and no clamp after, every episode begun with its start pose's
    command applied and as its action before; the judge's, the recovery probe's and the returns probe's actions begun
    from the fleet's (`appliedActionsInto`), zero for a tracker, as before.
  - CHECKED: lint; the kit's twin tests with two new (a fleet commanded by pose against the twin, bit for bit: six
    decisions with and without the limbs' stiffness; restarts in trouble, drifted and fallen) - 19 pass, the classes of
    the world arrays now naming `decision_steps` and `aimed_pose_commands`; robotgpu's pose tests (3); the trainer;
    the 02 dry run's judgements identical to B601's.
  - NOT YET, THE RECORDS: their layout has three readers (the host's packing, the device's kernel, `lat_gather`), so
    the pose columns and the lane's re-expressed actions land with the gather that reads them, next.
  - Tutorial: §11.6 "Which worlds" (the span, the CPU fleet's form, the actions begun where its episodes begin), the
    sketch's two lines, folds `CommandForm` and `PoseCommandWorlds`.
  - Brainstorm: B642 to B645 (the action rate in a pose command's units, the student's gaps in one unit, a lane on the
    CPU fleet, the lane's records and the physics-rate filter).
  - NEXT: the records' pose columns and the lane's actions in the tracker's form; the kit's gather and the pose
    student's training (its condition, its target the filter's inverse, its gaps in one unit); the trainer's lane and
    the student's judge; the S0 student dropped; B639.
- Dec 5 (08:58, Simon: "C"): S1's LEARNING HALF - THE DEVICE's RECORDS.
  - A POSE WORLD's ACTION IN A TRACKER's FORM (`recordCommandAsTracker`): the world model and the policy read every
    record's action as a tracker's, so a lane's record says the decision taken. The reference a step's servo aims along
    is one function now (`referenceCoordinatesAhead`), the tracker's target and the record's re-expression reading it.
  - THE POSE RECORDS, A RING OF THEIR OWN: first written as a wider record, then moved to a block of its own
    (`pose_records`) - the feature ring's width is read by five kernels and the host's packing, all of them needing a
    new parameter for columns only the student reads. A simulator's shape (`robotgpu.SimShape`) now carries the plan's
    and the pose records' switch; the trainer, the host's makers and the device checks take it.
  - THE POSE BEFORE: `aim_pose_commands` keeps the decision before's aim (`pose_commands_before`) before writing the
    decision's own; every episode's start writes its start pose's command as its aim, a tracker's too. The host runs the
    aims before the records where the records carry them (`runRecordDispatches`), the candidates' lookaheads alike.
  - CHECKED: lint; robotgpu's 35 tests, one new (Geno and the humanoid: the starts' aims bit for bit, the two commands
    of a pose record, a tracker given a pose world's recorded action re-expressing it to the command within 1e-4); the
    kit's 26 twin tests (the host's records still the twin's, bit for bit); the trainer; the 02 dry run's judgements
    identical to B601's.
  - Tutorial: §11.6 "The records", the sketch's record line, fold `recordCommandAsTracker`.
  - Brainstorm: B646 to B649 (the pose ring halved, the start's aim where nothing reads it, the lane taught on the
    device by its teacher's would-be command, the lane's records in the policy's training).
  - NEXT: the kit's pose ring and the host's copy; the student's gather and its training by flow matching; the trainer
    making the pose records, naming the lane and judging the student by pose; its gaps in one unit; S0 dropped; B639.
- Dec 5 (10:42, Simon: "Study deeply improved meanflow. Do you think it can be applied to our problem? If so,
  include it in our plan"): THE IMPROVED MEAN FLOW READ, AND PLANNED.
  - READ: the paper (arXiv 2512.02012v2) and its JAX code - the loss as the code computes it (`iMeanFlow.forward`:
    the start and landing from logit-normal(-0.4, 1), half the batch flow matching, the derivative's tangent the
    v-head's velocity, the loss over sg(L + 0.01)), the guidance's gain drawn from a power law on [1, 8] and fed as
    1 - 1/w, its interval drawn from U[0, 1/2] and U[1/2, 1], the network conditioned on the jump's length alone.
  - THE VERDICT: yes, first for the chunk flow - the one-pass form B600 left for later, the objective's change free of
    new parameters, the goal's guidance in one pass at any gain; then for the student and the correcting flow. Its
    convention turned to the chunk flow's (the jump's column read with a tangent of -1) and checked on a case worked
    by hand. Where our conditional paths are straight it may buy little: the measures decide, the shortcut kept until
    they do.
  - PLAN: Track K's KM (KM1 the tangent pass in zimrnum, KM2 the objective, KM3 the gain as a column, KM4 the night's
    measures, KM5 the student and the correcting flow); B600's pointer; the order's 15; brainstorm B650 to B654.
  - NOTHING BUILT this turn; S1's learning half is next unless Simon puts KM first.
- Dec 5 (10:57, Simon: "Proceed in the best order. Review as you go"): S1's LEARNING HALF BUILT - THE POSE STUDENT
  TRAINED FROM THE RECORDS.
  - THE ORDER: S1's training first - its records were built and nothing learned from them - then B643 and B639, then
    KM.
  - BUILT: the kit's pose ring after the ring and the host's copy into it; the student's examples at the policy's
    starts (`lat_gather_pose_student`): the condition [goal | state | the command before | the stiffnesses before],
    the label the filter undone toward the decision's own, the lane's starts weighing nothing; flow matching alone
    with row weights (`scale_gradient_rows`, `studentTrainingGradient`); the trainer's simulator with pose records,
    its lane named, the student judged on a fleet commanded by pose.
  - DROPPED: S0 - the copy of the policy's raw action, `StudentSteps` (the fifth run's files), its CPU tests, the run
    file's demand for FlowDPG; a student on a learner acting on the CPU is refused by name.
  - REVIEW: the saved options lost their alignment when `student_steps` went - the seed now follows four bytes of
    padding (`padding_after_flow`); the student's gradient had borrowed FlowDPG's slot in the log - a column of its
    own now, the flow matching loss (`student_loss`); the dry run's student gaps read 0 in log.csv because its first
    judgement ended after the last round on two cores, not a fault.
  - B643 BUILT: the student's gaps are its action against the label its teacher would give at the same state
    (`Judging.teacherLabelAt`), in the units it asks in - the command before re-expressed as a tracker's offsets for
    the policy (`Fleet.trackerOffsetsOfCommands` over `rbt.trackerOffsetsOfPoseCommands`), the policy's action
    filtered, its aim a decision ahead read as a pose command (`Fleet.poseCommandsOfTrackerAim`), the filter undone.
    A REVIEW FINDING with it: the judge's policy row had read the pose command before as its own offsets; so does the
    device's policy row at a lane world (`actWithSimulator`'s given actions) - harmless while the lane's action is the
    student's, wrong for B648's teacher labels: noted there. The fleet's reference ahead is one function
    (`referencePoseAhead`), a tracker's targets another (`trackerTargets`), driveOnce reading both.
  - CHECKED: lint; the kit's student tests (3, the gather against the host's arithmetic bit for bit); two new resident
    tests (a command through a tracker's form and back within 1e-4 on every number; the gaps at rest equal to the
    labels made step by step, the judging unmoved by the measurement); the trainer; the 02 dry run's judgements
    identical to B601's; 02st_student clean - the student trained at every policy update (`student_loss` 0.13 to
    0.09 over its few updates), the lane's characters acting and counted, the student judged on its pose fleet, its
    gaps in the first second 0.24 to 0.33 at both judgements - a student barely taught against its labels - where the
    two units had read 0.01 to 0.07; the 02 dry run's judgements still identical after driveOnce's refactor.
  - Tutorial: the student section rewritten for the pose student (its examples, the label, the lane, its judge, its
    loss, the gaps' label and fold `teacherLabelAt`).
  - Brainstorm: B655 to B659 (PDP's clean label at the noisy state, the student's own draw, the lane's share from the
    gaps, hindsight goals, the student as a prior with steered noise).
  - NEXT: B639 (the planners off the lane), a twin round with a student; then KM (KM1 the tangent pass).
