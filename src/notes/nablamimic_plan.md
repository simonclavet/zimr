# THE TRACKER TRAINED ON THE SIMULATOR's OWN GRADIENT - plan v1 (Dec 8), FINAL

AS OF DEC 24: the gradient learner of N4a is what trains every night since Dec 9, under DynaFlow+ since Dec 17. The
critic (D6) is built and was tried on the fourteenth night at a round's end, where it lost; at every step it has never
run. N3b, the device's adjoint, and N4's learner on it are not begun (D29). What is open of all this is
`robotgpu_plan.md` v10's 4.26 i; what follows is the plan as it was written, to Dec 18.

STATUS: FINAL (Simon, Dec 8: "Agree, plan final" - all six decisions, D1-D6, section 5). STARTED Dec 8, 21:10
(Simon: "Go. Proceed carefully, review as you go. Take your time"; "focus on nablamimic for the next 2 hours"). N0,
N1a, N1b, N1c, N1d DONE; N2 DONE Dec 9 - the simulator's gradient on the ninth night B's states, and the world model's
beside it at the same states on the same choices (C4, section 7's journal). G1 READ, Dec 9: PASSED, "or more" - the
world model predicts a window's tracking within 3% at one decision and 21% at twenty, yet its gradient's median cosine
with the exact one is 0.59 at one decision and 0.15 at twenty, the bulk as far off as the tail. N4a BUILT Dec 9 -
the learner's core on the CPU's fleet, behind `simulator_gradient` (section 7's journal). Its FIRST HOUR READ, Dec 9
16:00: the characters fell less (every 2.1 s to every 7.0 s) and tracked worse, the judge's best at 13 to 28 minutes -
its targets held the policy's exploration, which the regression fit; FIXED (the targets taken from the policy alone).
The SECOND HOUR READ, 17:30: SUPERMIMIC's SUCCESS on the four judged clips - every whole clip completed from its first
frame, their normalised return 0.97, 0.96, 0.99, 0.99 (the bar 0.82), 1 fall from 60 starts, the joints 1.7 to 3.3
degrees - reached at 17 minutes, on 256 characters on the CPU. Next: the eleventh night (30 h, from Dec 9 22:00)
asks what it does under pushes, over hours, on the fourteen takes, and which of its settings matter; then the
critic (D6) and N3, the device's adjoint.
Simon, Dec 8: "i think we should investigate nablamimic, maybe we dont need to learn a world model after all? Look
at what is missing from our physics engine to reproduce this"; then, of the study's three ways:
"Plan the whole route (Recommended)". The study behind it: `nablamimic_study.md` (the paper read whole, the archive,
NablaEngine's and NablaPO's sources in part, our engine surveyed). The current plan stays `robotgpu_plan.md`: this one
replaces one part of its foundation - how the tracker (Track A) gets its policy gradient - and touches nothing else.

## 1. The goal and its proof

THE GOAL: the tracker's policy trained from the EXACT gradient of our own simulator - Geno's step on the device,
backwards - in place of the learned world model's, as ∇Mimic does on the G1 (arXiv 2610.41654): SuperMimic's LAFAN1
score in 20 minutes against SuperMimic's stated 1.2 hours, and on to 0.874 (0.93 with its v2 recipe).

THE PROOF, in three links, each a gate:
- G1 THE GRADIENT IS THERE TO FIND (after N2): on our own task - Geno, 60 Hz, the floor, the servo - the exact action
  gradient is finite, matches finite differences, and differs from the world model's where the paper found it differs
  (the bulk alike, the tail apart) or more. If the world model's gradient is already the exact one to within the
  paper's agreement everywhere, the route buys little: stop and say so.
- G2 THE DEVICE's GRADIENT IS THE CPU's (after N3): bit for bit on the CPU twin, as the forward already is; its cost at
  the night's batch measured against the world model's update.
- G3 IT LEARNS FASTER (after N5): a night, from scratch, the simulator-gradient tracker against the world-model tracker
  at equal hours on the minute's clips, judged by the judge - the scoreboard's (a) minutes to SuperMimic's success and
  (b) tracking error, (c) the return from pushes.

## 2. What we start from (the study's sections 3 and 4, in short)

HAVE: the whole forward step on the device for 1,024 characters and the planners' worlds (robotgpu), and its CPU twin
bit for bit; MuJoCo's soft constraints (chosen in robot_port_plan.md 4d for exactly this), Newton with an exact line
search, `constraintResidual` (the KKT residual, groundwork for implicit differentiation); Euler with the joints'
damping implicit - (M + hB) dv = h M a, the structure NablaEngine differentiates as implicitfast; the loss's gradients
with respect to body states, the SE(3) pose integration's adjoint (`zm.integratePoseBackward`), the action filter's
gradient carry and a critic's value tail (`value_tail`) in the world-model learner; the kit's MLP backward and
optimisers; robot_mpc's finite differences to check against.
HAVE NOT: any derivative of the step with respect to position; any adjoint of kinematics, the mass matrix, bias forces,
the servo's inverse dynamics, the floor contacts' geometry, Newton, or the integrator; a pure step (the warm start, the
filter's state and the reference clock are state the step does not take as input); storage for backpropagation through
time; ∇Mimic's learner (per-sample clipping, action targets).
NOT NEEDED, UNLIKE THE G1: NablaEngine's rules for unbounded derivatives - both come from body-body contact, which our
device does not simulate (robotgpu.zig:2743).

## 2b. Every way considered

- THE ANALYTIC ADJOINT, hand-written stage by stage, the solve by the implicit function theorem (NablaEngine's way) -
  CHOSEN: exact to rounding, the cost of about a forward, and the groundwork already laid (robot_port_plan.md 4d).
- NablaEngine itself - rejected: CUDA, JAX and Linux, one hinge per body in its G1 engine against Geno's balls; it is
  the reference read while porting, not a dependency.
- Generic autodiff of robot.zig (zimrnum's `Graph`) - rejected: robot.zig computes on zm vectors, the tape would hold
  every scalar of every step, and it has no GPU half.
- Unrolling Newton's iterations onto a tape - rejected: memory and numerics; the implicit function theorem costs one
  solve whatever the iteration count (robot_port_plan.md 4d's own conclusion).
- Finite differences or forward mode for the policy gradient - rejected: a step per input direction (Geno's 150 state
  numbers and 75 action numbers, per step, per window), and meaningless across contact (foot_slip_plan.md:288).
- A smoothed-contact surrogate (penalty springs, zero impedance at touch, randomized smoothing, bundled gradients) -
  not first: the gradient of another system, which the paper's exact gradients beat; kept as N2's fallback if our
  exact gradients prove unusable.
- ∇Mimic's learner on the world model's gradients - rejected by the paper's own measurement: no lasting gain, and a
  collapse with clipping and targets together.
- SHAC's learner on the exact gradients - rejected by the paper's measurement: every run explodes within minutes.
- Real rollouts through the world model's Jacobians (NablaPO's `wm.mode = backward`) - KEPT AS A CONTROL (D5): it
  separates imagination's drift from the Jacobian's bias, at almost no new cost.
- Gradient-based planning through the adjoint (Track W's helper) - a later use of the same adjoint, not this plan.

## 3. The design

### 3.1 The step the gradient sees (D1)

Geno's step as it is (`robot_geno.physicsOptions`): 1/60 s, a decision every 2 steps, Newton capped at 3 rounds and 5
line-search iterations, the warm start on, floor contacts only, the servo's stable PD through floating-base inverse
dynamics. The policy trains in the physics it plays in. The warm start becomes an INPUT the step reads and the gradient
ignores (NablaEngine's `warm`): recorded, never differentiated. The implicit function theorem is applied at the
iterate Newton returns, as NablaEngine does at its cap.

### 3.2 The adjoint, stage by stage (NablaEngine's structure, our step)

The forward of one physics step, as robot.zig and robotgpu run it, and below it what its backward does - each stage a
pure function of values, written once and called by robot.zig and robotgpu's kernels alike, as the servo's root solve
already is (`rootBlockAcceleration`):

    forward                                         backward (reverse order)
    kinematics: body poses, velocities from q, v    B5 the tree sweeps reversed: pose and twist cotangents to q, v
    mass matrix M (CRB), bias c (RNE)               (never formed: every M and c derivative is a reverse RNE channel)
    servo: targets = reference + offset (clamped),  B6 the stable PD's VJP elementwise (clamps held), the targets'
      stable PD accelerations (clamped 3000),          (rotation boxes held), the stiffnesses' 3^(s/4); then the
      floating-base inverse dynamics -> torques        root block by the implicit function theorem: one more channel
    floor contacts: points, distances, frames       B4 each contact's point and distance through its geom's pose (the
      (sphere, capsule, box against the plane)         normal the floor's, constant; a box's corners held)
    rows: J, R, D, aref = -b J v - k imp d          B4 the rows' VJP: u_e = n +- mu t_k per pyramid edge, the
                                                       impedance's and D's derivatives in the distance
    Newton: a* = argmin, Hessian H, its factor      B2 lambda = H^-1 a*-bar on H's factor, active rows held; then
                                                       theta-bar = -grad[lambda' F(a*, theta)]: inverse dynamics
                                                       contracted with lambda (RNE reversed), the actuator law with
                                                       lambda, the rows' term through J, d, aref
    Euler: (M + hB) dv = h M a*, v' = v + dv,       B1 y = h (M + hB)^-1 v'-bar on the damped factor, a*-bar = M y,
      q' = q (+) h v' (balls: quaternions)             written h v'-bar - h B y (exact to rounding); M's dependence
                                                       on q the channel y' M(q) (a* - dv/h); the quaternion
                                                       exponential map's VJP (sinc-smooth at w = 0)

THE CHANNELS (NablaEngine's identity, `body_local_vjp`): lambda' ID(q, v, a*) - y' M(q) a~ (a~ = a* minus the advanced
acceleration) and the servo's nu' ID(q, v, a_servo) are each a gradient of a scalar over one recursive Newton-Euler
pass, so ONE reverse tree sweep with three channels gives every q and v dependence of M, c and the torques. The
servo's channel: its root acceleration solves the root rows of ID = 0, so its cotangent nu = [mu; lambda_joints] with
M_rr mu = -M_rj lambda_joints (a 6 x 6 solve, the forward's own block).

THE DECISION: 2 physics steps with the action held, the filter's blend (applied = f new + (1 - f) applied_before; 0.25
and 0.5) before them - its cotangent carried decision to decision as the world-model learner carries it now.

### 3.3 The record, and the factors kept or recomputed (D2: both, chosen per run)

NablaEngine's tape holds each substep's factors (1,472 floats a G1 substep); at Geno's 75 dofs the factors alone are
5,700 floats a step - 1,024 windows of 64 decisions, 128 steps, 3 to 4 GB, past the laptop's 8 GB with the trainer
beside it. So the record has two forms, chosen by the run:
- ALWAYS, each step's q, v, the warm start, a*, the action and the filter's state, the contact table (geom and slot),
  the rows' zone bits and the servo's clamp masks - about 330 floats, 170 MB for those windows;
- WHERE THE RUN's BATCH FITS, the two factors beside them (the damped mass matrix's and Newton's Hessian's): the
  backward reads them; otherwise it RECOMPUTES M, both factors and the rows from the record, bitwise as the forward made
  them (the CPU twin's discipline) - a second forward's work for a twentieth of the memory.
The two forms must give the same gradient to the bit - one adjoint, two sources of its factors - and N3 checks it.

### 3.4 The learner (D4, D5, D6)

∇Mimic v1's update in the resident trainer, beside the world-model learner behind one flag - `gradient = world_model |
simulator | world_model_at_real_states` (the last NablaPO's `wm.mode = backward`: real rollouts, the world model's
Jacobians - the control that separates imagination's drift from the Jacobian's bias):

1. WINDOWS of H decisions on the device, all characters at once, each continuing from the last window's end (their best
   ablation, +0.02) - a fall reset from SuperMimic's start bins, as now; the policy's action with noise; the step with
   its record; SuperMimic's reward, its survival, the smooth termination penalty (their Eq. 3).
2. THE OBJECTIVE: the window's discounted reward plus gamma^H V(s_H) - the critic the world-model learner already has
   as a value tail (`value_tail`), fit by TD(lambda) on the states transitions start from.
3. THE BACKWARD, decision by decision in reverse: the reward's and the observation's cotangents to the body states, to
   q and v (B5); the policy's backward (the kit's); THE ACTION's COTANGENT CLIPPED PER SAMPLE to 3 times the batch
   median at that decision (NablaPO's `clip_rows_to_median`: a row's norm over its actions, the median over the live
   rows of that step) before it flows on; the two steps' adjoint (B1-B6); the filter's carry.
4. ACTION TARGETS (PODS): y = a_pi + eta g, eta so that the RMS change over the window's live rows is delta (0.03,
   cosine-decayed to 0.009); the policy regressed onto them, 8 steps of 16,384 samples, an Adam of its own; the
   targets' gradients clipped again over the whole window.
5. KEPT: the five first-class citizens - the action filter and the stiffnesses are differentiated through, not around;
   planning and the start bins are untouched; the skip model stays parked.

WE WANT THE WHOLE RECIPE (Simon, Dec 8, D4: "V1 core first but make it clear in the plan that we want the whole
thing"). The core above comes first because it is the least that works and each of its parts has its ablation; then
EVERY ONE OF v2's ADDITIONS IS PART OF THIS PLAN, not an option - added one at a time, each measured against the
recipe before it (N6), with NablaPO's settings as the starting point:
- the averaged actor: a Polyak average of the actor's weights, decay 0.999 with warmup (min(0.999, (1+n)/(10+n))),
  the one evaluated and given to the student;
- Muon on the actor's hidden matrices (Nesterov 0.95, a consistent RMS of 0.1; the first and last matrices and the
  biases on Adam), in the regression too;
- muP initialisation, SiLU and a one-pass LayerNorm in the actor and the critic, their products in bf16;
- the schedule: the policy's learning rates three times as high to update 500, back to once by 800, held to 1,000,
  then cosine to a tenth over 16,000, and a late drop to 2% from update 16,000 (the critic unboosted);
- 2,048 windows an update with action noise 0.1 - their v2 batch, against v1's 4,096 at 0.05;
- the applied action in the observation, and domain randomisation (friction, encoder bias, the torso's centre of
  mass, observation and reset noise);
- evaluation-guided resets: probes from the averaged actor (15% of the resets' mass, a probe every 150 updates from
  update 300), the ten bins before each probe's fall weighted up, decaying 0.7 a sweep.

### 3.5 Its cost on the laptop (to be measured, N3)

NablaEngine: 1.21 ms forward and 1.78 ms with the gradient per G1 control step of 4,096 worlds (RTX PRO 6000; 3.28 and
5.26 ms on an RTX 3090). Ours runs Geno's 75 dofs (the G1 35), one step per frame (theirs 4 substeps), on an RTX 5060
laptop GPU, through Vulkan. What a night needs: the windows' forward and backward and the policy's, against today's
world model's training and imagined rollouts. N3 measures both before N4 is written.

## 4. The stages, each with its check

N0 A PURE STEP - the warm start, the filter's state and the reference clock as explicit inputs and outputs of a
   decision; a decision replayed from its record reproduces itself bit for bit, on the CPU twin and the device.
   CHECK: a saved state stepped twice gives the same numbers; the device against the twin, as today.
N1 THE CPU ADJOINT (robot.zig, the stages of 3.2 as pure functions), built in the order a test can see each:
   N1a the tree: kinematics and RNE reversed, M's and c's channels, the integrator - a body in flight, joints damped;
   N1b the servo: the stable PD and the floating-base inverse dynamics;
   N1c the floor: contact geometry, the rows, Newton by the implicit function theorem;
   N1d the decision: two steps, the filter, the targets and the stiffnesses.
   CHECK, each: the VJP against central finite differences of robot.zig on smooth states (no row appearing, no clamp
   flipping across the difference; the paper's group G0), with random output cotangents; f32 finite differences are
   good to about 1e-3, so that is the bar - a float64 truth would need robot.zig generic over its float, a decision of
   its own if the bar proves too coarse. And NablaEngine's self-test: the gradient moved by a relative 3e-3 must fail.
N2 THE MEASUREMENT (the paper's section 4 on our task, CPU): states a trained tracker visits (a run's policy and world
   model, its characters' worlds copied out, `copy_world_state`), windows of 1, 8, 20 and 64 decisions: the exact action
   gradient against the world model's at the same real states - norms, cosines, the tail's percentiles over the
   median, their growth with the window. GATE G1.
N3 THE DEVICE's ADJOINT: the record written by the forward kernels, with or without the factors (3.3); the backward as
   kernels, one workgroup per world as Newton already is; the same pure functions as N1. CHECK: bit for bit against N1
   on the twin; the factors kept and recomputed giving the same gradient to the bit; each form's cost and memory at 512
   and 1,024 windows of 32 and 64 decisions. GATE G2.
N4 THE LEARNER: 3.4's core behind the flag; the trainer's dry run; a short laptop run of each source on the minute.
N5 THE NIGHT: the three sources from scratch at equal hours, judged. GATE G3.
N6 THE WHOLE RECIPE: v2's additions (3.4), one a step, each a short run against the recipe before it on the same
   minute and seeds, kept where it helps or is neutral and cheap - until the recipe is ∇Mimic v2's whole, our
   citizens kept. CHECK, each: its own ablation line, as the paper's Table 2.

## 5. Decisions (asked one at a time; recommendation first)

- D1 THE STEP THE GRADIENT SEES - DECIDED (Simon, Dec 8: "Geno's step as it is"): 60 Hz, Newton 3 rounds
  warm-started, the floor only - the policy trains in the physics it plays in, and floor-only contact keeps the
  derivatives bounded; N2 measures what the coarse step and the unconverged solve do to the gradient. Not chosen:
  ∇Mimic-like substeps and a converged cold solve for the windows alone, or everywhere.
- D2 RECORD OR RECOMPUTE - DECIDED (Simon, Dec 8: "Both, chosen per run"): the record of 3.3 always, the factors
  kept beside it where the batch fits and recomputed otherwise, the two giving the same gradient to the bit (N3's
  check). Not chosen: recomputation alone (recommended: one path), the tape of factors alone.
- D3 WHERE TO START - DECIDED (Simon, Dec 8: "CPU first, measure, then GPU"): N1 and N2 on the CPU, gate G1 before
  any kernel; the CPU adjoint then the device's twin. Not chosen: the device directly.
- D4 THE LEARNER's RECIPE - DECIDED (Simon, Dec 8: "V1 core first but make it clear in the plan that we want the
  whole thing"): ∇Mimic v1's core (clipping, targets, critic) with continued windows first (N4); then every v2
  addition, one at a time and measured, until the recipe is whole (3.4's list, N6).
- D5 THE WORLD MODEL - DECIDED (Simon, Dec 8: "Keep it behind a switch"): the flag `gradient = world_model |
  simulator | world_model_at_real_states` until G3 decides; the hybrid tells imagination's drift from the Jacobian's
  bias. Not chosen: removing the world model as soon as the simulator's gradient works.
- D6 THE CRITIC - DECIDED (Simon, Dec 8: "Reuse our value tail"): the world-model learner's value tail, fit by
  TD(lambda) on the states transitions start from, one critic for all three gradient sources - its inputs and size
  brought to ∇Mimic's (256-128) if N4 finds them short. Not chosen: a second critic of ∇Mimic's own.

## 6. Risks

- A 1/60 s step and impedance-stiff floor contacts: the Jacobians' chain over 128 steps may grow faster than the G1's
  over 4 x 5 ms substeps. N2 measures it; per-sample clipping bounds the samples, not the chain.
- Newton's 3-round cap: the implicit gradient taken at an unconverged iterate (0.15% of the largest acceleration off on
  average, robot_geno.zig:1498). N1c measures the gradient's error against finite differences there.
- f32 finite differences as the only truth (N1's bar).
- The jumps that remain: a row appearing at margin 0 with the touchdown's force jump (impedance 0.9 and -b J v), a box
  foot's corners, the impedance's kinks, the servo's 3000 rad/s^2 clamp - all derivatives that jump, none unbounded;
  their share measured in N2.
- The laptop's 8 GB: the batch the route can hold (3.5).
- The size of the work: NablaEngine's G1 adjoint is 1,661 lines of CUDA; ours carries ball joints, the servo's inverse
  dynamics and box feet besides.

## 7. Journal

- Dec 8, evening: written from the study (`nablamimic_study.md`) and two readings of the references (NablaEngine's
  adjoint - its tape, its integrator and implicit-function solves on stored factors, its three-channel reverse RNE, its
  contact VJPs; NablaPO's learner - `clip_rows_to_median` on the action at every step, the targets' eta, the critic on
  pre-transition states, the world-model mode `backward`). D1 to D6 to be asked, one at a time.
- Dec 8, later: the six decisions asked one at a time and answered - D1 Geno's step as it is; D2 both forms of the
  record, chosen per run, bit for bit alike (3.3, N3 revised); D3 the CPU first, measured, then the device; D4 v1's
  core first, and the whole v2 recipe planned (3.4's list, N6 added); D5 the world model kept behind the gradient
  switch with the hybrid control; D6 the value tail as the critic. Waiting for Simon's agreement with all six.
- Dec 8, last: the six decisions listed back; Simon: "Agree, plan final". FINAL, not started - N0 when Simon says so.
- Dec 8, 21:10-21:15: N0 DONE. robot.zig's `State` saved Gauss-Seidel's warm forces and keys but not Newton's warm
  start (`Data.warmstart_accelerations`), which Geno's capped solve depends on: a restored step was not the step it
  replayed. The test first ("a saved state replays bit-for-bit under Geno's solver, Newton capped and
  warm-started (N0)": a box pushed along the floor at 1/60 s, Newton 3 rounds) - red, "slices differ ... at index
  0"; then `State.warm_accelerations`, saved and restored - green; robot, robot_control and robot_mpc's roots green
  (368 passed, 15 skipped). The device was already pure: a world's state holds its warm start, its applied and
  chosen actions (the filter's state) and its clip and frame (the reference clock), `copy_world_state` copies every
  array, and its test ("a world made a copy of another steps as its source does, every number to the bit") pins
  it on Geno.
- Dec 8, 21:15-21:22: N1a's FIRST PIECE WRITTEN AND CHECKED - THE GRADIENT OF lambda' ID(q, v, a) (robot.zig,
  `inverseDynamicsBackward`, beside `inverseDynamics`): each forward operation's exact reverse (`crossMotionBackward`,
  `crossForceBackward`, `inertiaProductBackward`, `bodyForceBackward`; a body's inertia and a joint's dof axes placed
  in the tree's frame, `bodyInertiaBackward`, `jointAxesBackward`), then three sweeps - RNE backwards, the velocity pass
  backwards (`velocityThroughJointBackward`, a ball's three rates against one snapshot as `rotationTriple` takes them,
  a free joint's rotations after its translations), and the geometry back to q: every axis's and inertia's cotangent
  left on its body as a torque and forces at points, summed up the tree as wrenches about the frame's origin, each dof
  reading its own, dq-bar_i = S_i . W_subtree(i) - the kinematics' backward is RNE's own backward sweep. THE FRAME's
  ORIGIN HELD: inverse dynamics does not depend on the point it is expressed about, so the tree's moving centre of mass
  takes no derivative. One joint a body at most, asserted (Geno's). Its test (a free root, a ball, a slanted hinge, a
  slide; off-centre centres of mass, full tensors, anchors off the bodies' origins; posed and moving at random under
  gravity): against central differences of robot.zig's own `inverseDynamics`, q stepped along `integratePos`'s
  tangents - within 2e-3 of the gradient's size; probed, the positions agree to 6e-5 of it and the velocities to the
  differences' own noise (1e-3 on components that are exactly zero). SEEN RED, six mutations, each the test's own line:
  a force cross's term flipped, the turned tensor's torque dropped, the axes' drag dropped, a free joint's
  translations' share dropped, the anchor's force reversed, the acceleration's reach into the axes dropped.
  NEXT, N1a's second piece: the channels (velocities and gravity off for M's), the integrator (Euler with the damping
  implicit, the balls' exponential map), and a smooth step backward against differences of robot.zig's `step`.
- Dec 8, 21:22-21:31: N1a DONE - THE SMOOTH STEP BACKWARDS (robot.zig): `DynamicsChannel` (the tree's backward at rest
  and weightless reads y' M(q) a - the mass matrix's channel - beside lambda' ID(q, v, a)); `positionStepBackward`
  (integratePos's exponential map on the body's side: q-bar = R(dt w) q'-bar, w-bar += dt J_r(dt w)' q'-bar,
  `rightJacobianTransposed` with its series below 0.1 rad); `smoothStepBackward` (Euler with the damping implicit, no
  rows: the bound's cotangent stops at a bounded velocity; y = (M + hB)^-1 h dv-bar on the damped factor, a*-bar =
  h dv-bar - h B y, M's q-dependence the mass channel with a* - dv/h; lambda = M^-1 a*-bar, the applied forces'
  cotangent; the inverse dynamics' channel subtracted; the damping's -B lambda and a hinge's spring's -K lambda).
  Its tests: the step (the tree damped and sprung at 1/60 s, in flight, pushed: q, v and the applied forces against
  central differences of robot.zig's own `step`, the new positions read along their tangents - in two cases, the
  second with the positions' cotangent silent so the dynamics cannot hide behind the positions' direct path); the
  positions' step alone at 25 rad/s, where J_r departs from the identity by a fifth. Agreement at the differences'
  own noise (1e-4 of a block's size; a first failure of the positions' test was that noise - a velocity's step of
  1e-3 rad/s moved the turn by 1.7e-5 rad, under f32's rounding - and a step of 0.05 read the backward's own value).
  SEEN RED, each the tests' own line: the mass channel dropped, fed a* for a* - dv/h, the damping's -B lambda dropped,
  the spring's dropped, the old tangent not turned, J_r dropped, J_r's first term's sign flipped, a*-bar without
  -h B y. The robot roots green (371 passed, 15 skipped). NEXT, N1b: the servo - the stable PD and the floating-base
  inverse dynamics that turns it into torques (robot.zig's `floatingBaseTorques`).
- Dec 8, 21:31-21:38: N1b DONE - THE SERVO BACKWARDS (robot.zig, `servoTorquesBackward`, beside `servoTorques`): the
  forward again (each joint's error toward its target, the law's requests and which the bound clamps, the floating
  base's root acceleration); the root solve by the implicit function theorem - M_rr mu = -M_rj tau-bar_j on the
  forward's own 6 x 6 block (`rootBlockAcceleration`), nu = [mu; tau-bar_j] through the inverse dynamics' channel,
  the requests' cotangent (M nu)_j; the law's partials (the error, the velocity, the target's velocity, and the limb's
  stiffness through w = 2 pi f0 3^(s/4)), a clamped dof stopping; a ball's error e = log(q^-1 t) back to both tangents
  through SO(3)'s inverse Jacobians (`ballErrorBackward`, `logJacobianWeight`: q-bar = -J_r(e)^-1 e-bar, t-bar =
  J_l(e)^-1 e-bar). Its tests: the servo (the tree posed, moving and pulled toward a moving target, two limbs at their
  own stiffness) against central differences of robot.zig's own `servoTorques` - pose, velocities, target, target
  velocities, stiffness, each within 2e-3 of its block's size; a ball's error alone at 0.5 to 2.8 rad, where the
  curved term weighs as much as the rest. SEEN RED: the root's multipliers zeroed, nu for M nu, the velocity slope's
  -w^2 dt dropped, the stiffness's ln(3)/4 dropped, the half turn's sign flipped, the curved term dropped (the second
  test; the servo's errors of a few tenths of a radian leave it under 1%), the target velocity's sign flipped; the
  series of c used to 10 rad stayed green - within 0.5% of the exact weight to 2.8 rad, a near-equivalent, not a
  miss. The robot roots green (373 passed, 15 skipped). NEXT, N1c: the floor - contact geometry, the rows, Newton by
  the implicit function theorem.
- Dec 8, 21:38-22:08: N1c DONE - THE FLOOR AND NEWTON BACKWARDS (robot.zig, a section below the solver, which its
  Hessian needs - the lint's declaration order): `stepBackward` (N1a's `smoothStepBackward` renamed and moved there)
  now takes the floor's contact rows: lambda = H^-1 a*-bar on H = M + J_A' D_A J_A rebuilt at Newton's returned
  iterate, its active rows held (`assembleNewtonHessian`, taken out of `newtonDerivatives`, so the forward and the
  backward assemble H by one arithmetic - the test finds the two factors equal to the bit, D2's premise); then the
  rows' own term (`contactRowsBackward`): each active row's Jacobian through w = f lambda - D u (a* + b v) - its dofs'
  axes, its point, its edge's tangent - aref's damping on v, the distance through the reference's and the weight's
  slopes in the impedance (`Impedance.slopeAt`, new; `referenceGains` and `contactRecoveryCap` taken out of
  `projectConstraints`, one formula for both ways); each contact's point back to the point fixed in its body (a
  sphere's centre, a capsule's end, a box's corner), a capsule's frame back to its axis (`turnedFrameBackward`), all
  summed up the tree (`treeGeometryBackward`, taken out of `inverseDynamicsBackward`). Refused rather than half-done:
  the exact constraint inertia (it moves with q), a cylinder's rim points, rows other than the floor's contacts.
  THE TESTS (`AdjointTestFloorChain`: the damped chain with a box, a capsule and a sphere on the floor - corners 3 and
  5 mm deep, ends 2.8 and 5.2, the sphere 0.75 mm, on the impedance's ramp - Newton converged; resting, every row
  pushing, and sliding at 0.5 m/s, some edges slack): the step against central differences of `step` itself in q, v
  and the forces; the rows' term alone (no solve) at Newton's answer and at a* = 0, where f lambda leads; the frame
  alone, axes tilted 0.1 to 1.2 rad. q's differences of the whole step are Newton's own f32 rounding's: 3e-4 of a*
  moves them 0.2-0.3% - measured, the backward the limit steps of 3e-5, 1e-4 and 3e-4 approach (their h^2 curvature,
  Richardson-extrapolated away) - so that block's bar is 5e-3, the rest 2e-3. SEEN RED (each on a test's own line):
  lambda through M alone, the rows' channel dropped, w without f lambda, without a*, aref's damping off v, the
  point's cotangent dropped, the capsule's frame torque dropped, the weight's slope and the impedance's slope dropped,
  the point's half along n flipped, slack rows not skipped, the tangents' cotangent dropped, the frame's length taken
  as 1 (seen only at a real tilt: the frame's own test), the second tangent's share, the normal's part, the torque's
  sign. The robot roots green (376 passed, 15 skipped).
  MEASURED AT GENO's CAP (3 rounds, 5 line-search steps, tolerance 1e-6; the same state; the capped step's own
  differences as the truth): from a warm start near the answer - the converged one, or it moved 5% - Newton ends 1e-5
  to 1e-4 from converged and the gradient agrees to 0.1%, but for one case at 4.8% (resting, the start moved 5%, 2
  rounds; its iterate 1e-5 from converged, so not its error - most likely the stop deciding differently either side
  of a difference: not verified). From a COLD start while sliding, 3 rounds leave a* 21 of 32 m/s^2 off and the
  gradient is 92% wrong: a reset's first steps should be kept out of the gradient, or given the rounds to converge -
  for N2 and N4 to settle. NEXT, N1d: the decision - two steps, the filter, the targets and the stiffnesses.
- Dec 8, 22:08-22:13: N1d, ITS TWO PURE PIECES (robot.zig): `applyActionBackward` - a tracker's offsets into its
  targets (`applyAction`: a hinge's or a slide's cotangent times the scale; a ball's offset phi = scale a composed on
  the right, so a-bar = scale J_r(phi)' target-bar) - and `ballTargetInBoxBackward` - a ball held in its rotation box
  (`ballTargetInBox`): inside, the cotangent itself; outside, back through exp's right Jacobian at the clamped vector,
  the clamp (a held lane stops), and the log's inverse Jacobian (`ballErrorBackward`'s target side). Their tests:
  against central differences of `applyAction` (the chain posed at random, a ball's offset to half a radian) and of
  `ballTargetInBox` (a turned box, rotations to 0.6 rad a lane, most outside with lanes held and free, none within
  0.01 rad of a bound). SEEN RED: a ball's right Jacobian dropped, a hinge's scale dropped, the held lanes let
  through, the box's exp Jacobian dropped, its log Jacobian dropped. The robot roots green (378 passed, 15 skipped).
  THE DECISION, READ FOR ITS COMPOSITION (what remains of N1d): the device runs two filters. At each decision the
  policy's choice is blended into the action given at the decision before (robotgpu's `filter_decision`,
  `givenAtDecision`: the resident's `filter` 0.25 for the offsets, `stiffness_filter` 0.5 for the limbs); at each
  physics step the applied action moves toward the given one at the fleet's own `action_filter` (`filter_actions`,
  the CPU fleet's `Fleet.driveOnce`: 1 by default, a copy). So the composition differentiates the decision's blend,
  its cotangent carried to the decision before, and the physics-rate share where a run sets it below 1. Each step: the
  reference pose a step
  ahead (no state in it), the targets (`applyAction`, then `rbt.clampBalls`; Geno has no hinge to clamp), the
  feedforward target velocity when the gains ask for it (the reference's: no cotangent), the floor's contacts, the
  servo with the limbs' stiffness (`servoTorquesBackward`), the step (`stepBackward`). robot.zig cannot import
  robot_track, so the composition and its test belong beside `driveOnce` in robot_track.zig, its truth the fleet's
  own decision. NEXT: that composition and its test; then N2.
- Dec 9, 08:05-08:40: N1d DONE - THE DECISION BACKWARDS (robot_track.zig, beside `Fleet.driveOnce`; Simon, Dec 9:
  "Agree ... Work in a loop independently", the day's plan `day_plan_dec9.md`, block A). THE FORWARD, RECORDED:
  `Fleet.decideRecorded` blends the policy's choice into the action given before at the decision's shares
  (`DecisionShares`; `rbt.givenAtDecision`, now robot.zig's one definition - robotgpu's `filter_decision` calls it),
  then takes the decision's physics steps by the fleet's own `driveOnce`, the reference advanced after each as
  `step` advances it, writing each step's start and aim into a `DecisionRecord` (the state, Newton's warm start, the
  physics-rate filter's state before and the action applied, the reference pose a step ahead, the reference's
  velocity, the solve's active rows). `driveOnce`'s servo part became `applyServo` (with `limbsOf`): the body made
  current, the contacts, the bias, the servo's torques - so `stepStartRemade`, which makes a recorded step's start
  again for the backward, runs `driveOnce`'s own code on the record's numbers. THE BACKWARD: `Fleet.decisionBackward`
  - each physics step in reverse: its start made again, `rbt.stepBackward` (the state's cotangent before the step and
  the applied torques'), `rbt.servoTorquesBackward` (its reach to the state, the targets', the stiffnesses'), the
  targets back through their holds (`trackerTargetsBackward`: a hinge at its limit stops, a ball in its box through
  `rbt.ballTargetInBoxBackward`) and the offsets (`rbt.applyActionBackward`), the physics-rate filter split between
  the action given and the filter's state before; then the decision's blend split between the choice and the action
  given before. Refused: a pose command, the collision world's contacts, a root's assist, a pull. THE TEST (robot_geno,
  on Geno and the dance's floor, 2 s into its 5-15 s stretch: the shares 0.25 and 0.5, two physics steps, the
  physics-rate filter at 0.8 and 0.6, the limbs' stiffness on, the solve converged, two balls' boxes tight in one lane
  so a target is held there): the record replays its decision to the bit; the cotangents of the state at the
  decision's start, the choice, the action given before and the filter's state before against central differences of
  `decideRecorded` itself along three random directions each, extrapolated from h and 3h - the positions within 0.15%
  of their largest, the velocities 0.13, the choice 0.06, the action before 0.04, the filter's state 0.26: the solve's
  f32 rounding is the floor for the smallest derivatives (0.2), so the bar is 5e-3 for all - every step's active rows
  the same across each difference (`DecisionProbe`). SEEN RED (each on the test's own line): the blend's share
  dropped, the given-before's carry dropped, a ball's box skipped, the servo's reach to the positions and to the
  velocities dropped, the stiffnesses' reach dropped, the physics-rate filter keeping the whole applied cotangent.
  GREEN after: robot_track and robot_geno (214 passed, 57 skipped), the lab and robot.zig (384), robotgpu's kernels
  built and its 36 tests. NEXT: N2's first half.
- Dec 9, 08:37: REVIEWED - ONE LOG MAP's GRADIENT. N1b's `ballErrorBackward` had written SO(3)'s inverse Jacobian a
  second time (`logJacobianWeight`), beside robot.zig's own `rotationVectorOfBackward` (the ball limits' term, a turn
  on the left): the same weight, c = 1/t^2 - cos(t/2) / (2 t sin(t/2)) = 1/t^2 - (1 + cos t) / (2 t sin t), the same
  series below a tenth of a radian. Now one: the error's pose side is -`rotationVectorOfBackward`(e, e-bar), its
  target side `rotationVectorOfBackward`(-e, e-bar), J_r(e) being J_l(-e); `logJacobianWeight` gone, the gradient
  moved up beside its new reader (the lint's order). The N tests (11) and the robot roots (482 passed) green after.
- Dec 9, 08:45: THE N TESTS' PAIRED STEPS MADE ONE (the day plan's B2). `pairedSmoothStep` and the floor's four
  helpers were one idea twice: now `StepInputs` (q, v, the applied forces, Newton's warm start), `StepPairing` (the
  floor or none, the unperturbed next positions, the two cotangents, the rows Newton left active), `startStep` (the
  state written, posed, the floor's contacts pushed where there is a floor) and `pairedStep`. The smooth step's test
  passes `.ground = null` and no rows; the floor's tests are unchanged but for the names. Mutation: halving the
  velocity term of `pairedStep`'s pairing turned BOTH step tests red on their own lines (8 of 10 passed) - the one
  helper carries both. The N tests (10) and robot.zig's (205) green after.
- Dec 9, 09:00-09:20: N2's FIRST HALF DONE - THE SIMULATOR's ACTION GRADIENT ON REAL STATES (the day plan's
  block C). Four pieces, each with its check:
  * B5, THE BODIES' STATES BACKWARDS (robot.zig, `bodyStatesBackward`, after `inverseDynamicsBackward`): each body's
    four cotangents - its frame origin's position and point velocity, its rotation's, its angular velocity's
    (`BodyStateCotangents`, also SuperMimic's tracking gradient's sink) - to q and v. The poses as wrenches about the
    frame's origin (f = p-bar + u-bar x w, the point velocity reading the position too), the twists down the velocity
    pass reversed (`velocityThroughJointBackward`, N1a's), then `treeGeometryBackward`. Its test, the free root, a
    ball, a hinge and a slide, against differences, the four kinds together and each alone; three mutations red on
    the test's own line (the u-bar x w term, the twist's arm, the velocity pass skipped).
  * THE TRACKING's GRADIENT and THE WINDOW BACKWARDS (robot_track.zig, `Fleet.trackingGradient`,
    `Fleet.windowBackward`): SuperMimic's tracking at a decision's end against the reference where the playhead
    stands, its gradient by `superMimicTrackingBackward` then B5; a window's objective sum_k discount^k T_k carried
    back through `decisionBackward`, each decision handing the one before it the state's, the given action's and the
    filter's cotangents. Its test (robot_geno, N2): three decisions of random choices on Geno, the solve converged,
    the physics-rate filter on, against differences in every choice, the first choice alone, the start's state, the
    given action and the filter's state - all within 0.5% of their largest; the filter's state at 5e-2 (its
    derivatives a fifth of the given's: at 1e-2 the objective's f32 rounding, 8e-5, was the error). Four mutations
    red (the discount dropped, each carry dropped - the filter's too: 0.0803 for 0.0833).
  * THE PROBE (`geno_trainer --run=<folder> --gradient-probe`; `probeActionGradients`): the folder's policy, as the
    lab plays it (`lab.PolicyDecider.decideFor`, new: one character's decision, the applied action given), on the
    run's own fleet (`superTrackFleetOptions`, the motion's clips with their variants), its blend and its discount
    read from the policy file and checked against the recipe; 32 characters, 4 a clip, from evenly spaced frames;
    128 decisions each at Geno's own physics (Newton's 3 rounds: the implicit function theorem at its iterate, D1);
    every first decision replayed from its record to the bit; windows of 1, 8, 20, 64 end to end. 18 s.
  THE NINTH NIGHT B's TRACKER (zig-out/windows/ninth/night2/02_everything; gradient_probe.txt and .csv there): a
  decision's tracking total 2.79 of 5 on average; 24 of 32 characters lost the reference (a total below 1), the
  median 2.18 s after their start - a tracker of two and a half hours from nothing. Every record replays, every
  gradient is finite. The first choice's |dJ/da|, the policy held:

      window  windows | median    p90     largest  growth | tails over the median at each place: p99  largest  past 3x
      EVERY WINDOW
         1     4096   |  0.426   0.744     1.59     1.0   |                                         2.52     3.7    0.37%
         8      512   |  1.24    2.45     10.3      2.9   |                                         3.50     9.2    1.88%
        20      192   |  2.18    8.31     27.5      5.1   |                                         5.11    12.6    5.18%
        64       64   | 13.2    93.5     222       30.9   |                                        15.5     30.6   19.0%
      THE WINDOWS WHOSE CHARACTER KEPT THE REFERENCE THROUGHOUT
         1     3118   |  0.452   0.772     1.59     1.0   |                                         2.45     3.5    0.29%
         8      355   |  1.41    2.65     10.3      3.1   |                                         3.18     8.0    1.62%
        20      124   |  2.78    9.12     27.5      6.2   |                                         4.53    10.6    4.40%
        64       28   |  8.90  123        222       19.7   |                                        19.1     31.6   17.8%

  READ: the gradient is there and finite at every window length; it grows with the window - twenty times from one
  decision to sixty-four where no fall is in the window, thirty with the falls - and its tails grow faster than its
  median: past NablaPO's clip at 3, 0.3% of the samples at one decision, 4-5% at twenty, 18-19% at sixty-four, the
  largest 31 times its median. What it means: at the world-model learner's window of 20 a clip at 3 cuts some 5%,
  the paper's regime; at 64 the chain's tails dominate - the clip is load-bearing there, and the window length a
  choice to make by measurement (N4). THE WINDOWS FROM A START: at 64 decisions their median is 53 against 7.3
  later - but confounded by the falls (the later windows are mostly bodies already down, whose tracking's gradient
  vanishes); at 1, 8 and 20 the two agree within a fifth. Not yet asked: the cold solve's own share - the windows
  from a start with no fall in them apart (a line of the probe's, next time it is opened).
  C4, FOR N2's SECOND HALF (written, not built): (1) the world model's gradient at the same states - the ninth night
  B's world model from its state file, its window rolled from each window's first state on the actions the CPU took
  (`Resident` on the CPU twin, `--layout`'s construction), its action gradient by the kit's own backward, and per
  window the cosine with the simulator's and the ratio of norms, by window length; (2) the closed-loop gradient, the
  policy's backward on the CPU twin, each choice's cotangent carried into the state the policy read - the policy's
  actual gradient, the paper's object. G1 is decided on (1): the bulk alike and the tail apart, or alike everywhere.
- Dec 9, 12:30: C4 READ AGAINST THE CODE - ITS BUILD, IN THREE STEPS (N2's second half; the day plan's list for
  tomorrow, begun early). What the reading settled:
  - THE WORLD MODEL IS IN THE TRACKER's FILE: `tracker.znet` (kit_mlp's `NetworkFile`) holds `world_model` (387
    features, 138 reference numbers, 75 actions, 1,024 wide, 3 deep - 3,117,443 numbers), `world_statistics`,
    `policy`, `policy_average`, `flow` and the normaliser; `Resident.importTracker` takes them. The state file
    (ZSTSTA33, a layout C5 retired today) is not needed.
  - ONE OBJECTIVE ON BOTH SIDES: SuperMimic's tracking total, discounted a decision - what N2's first half
    differences (`Fleet.trackingGradient`, `robot.SuperMimicTracking.total`) and what the kit's reward kernel totals
    (`zn_mlp.lat_super_mimic_reward_bwd`, its `total`). The policy's loss adds a soft survival, the action's rate, the
    root's drift and a barrier; none changes the dynamics' Jacobians, and each is left out on the kit's side (their
    offsets 0, their weights 0) so that the two gradients differ by the dynamics alone.
  - THE ACTIONS HELD: the kit rolls the world model on given actions only for its own fit (`forwardRecorded`, no
    root imagined, no reward). A held rollout is the acting one with the policy's step replaced by the given choice.
  - THE TRAINER KEEPS NO CPU TWIN (`--layout` measures with a pipe that runs nothing): the probe's world-model half
    runs on the device - a measurement, nothing trained (D1). The kit's own check runs on the twin, in the tests.
  - A RECORD's ACTION is the decision's given action (the fleet's `step` is handed what `finishActing` blended);
    `decideRecorded` writes the same into `record.given`.
  THE STEPS:
  C4.1 THE KIT ON HELD ACTIONS (robot_latent_kit.zig): `heldRollout` - for each decision the root imagined to it, the
     given choice (raw, at the policy's raw block) through `lat_act` with no noise into the action columns, the world
     model's step; `heldBackward` - the discounted tracking total's gradient at every rolled state (the reward kernel,
     no survival), back through the world model, the imagined root (its own drift weights 0) and the action filter,
     into each decision's raw choice; each decision's kept in the policy's free hidden block for one readback. CHECK
     on the twin: every held number moved by plus and minus h, the forward's discounted totals differenced, against
     the gradient; a mutation (the filter's carry dropped) red on the test's own line.
  C4.2 THE PROBE's STATES IN THE KIT (geno_trainer, `--gradient-probe`): a learner on the device with the recipe's
     options at the probe's sizes, the tracker imported; the probe's rollouts in lockstep, each decision's records
     built from the live fleet (as `buildStepRecords` builds them) and uploaded into the ring; each window's start
     staged (`kit_mod.Start`) and gathered as the policy's starts are. CHECK: the kit's first state is the record's,
     its first action columns the record's given action.
  C4.3 THE COMPARISON AND G1: per window, the world model's gradient over the action's scale against the
     simulator's - the cosine (the whole window's, the first choice's) and the norms' ratio - by window length, every
     window and those that kept the reference; the bulk's cosine against the tail's. Then G1 read.
- Dec 9, 12:00: C4.1 BUILT AND CHECKED - THE KIT ON HELD ACTIONS (robot_latent_kit.zig). `heldRollout`: the acting
  rollout with the policy's step replaced by the given choice - `writeAction` with no exploration (the acting
  rollout's own `lat_act` call, factored out of `policyStep`), the root imagined beneath every state, `worldStep` (the
  rollout's world step, factored out) after each decision. `heldBackward`: the discounted tracking total's gradient at
  every state at once (`heldTrackingGrad`: the reward's backward with no survival, contact or limits), then back as
  `policyBackward` walks without the policy - the world model's input gradients, each state's carry and the root's
  chain (its drift's weights at 0, `heldRoot`), each choice through `lat_act_bwd` with the filter's carry and no
  price, smoothness or rate (`heldChoiceBackward`) - each decision's gradient written over its choice
  (`heldGradientAt`), where the walk has read it for the last time. CHECK (robot_latent_kit_tests, the twin): on the
  reward's staged kit with the filter at 0.6 and 0.8 on the stiffnesses, the slopes of the objective scored again by
  the reward's forward kernel (`heldObjective`) - Richardson's of two central differences at h = 5e-2 - along the
  gradient (0.0738664 by differences, 0.0738615 backpropagated) and its three largest numbers alone (within 0.6%).
  At h = 1e-2 the second row's second-decision choices came out 2-4% off: the rolled states' f32 rounding over 2h,
  gone at 5e-2. MUTATIONS, each red on the test's own direction lines: the backward without the filter (46% off),
  the root's chain dropped in the walk (6% off). The kit's 258 tests green (the factored rollout changes nothing),
  the 60 rules clean.
- Dec 9, 12:25: C4.2 AND C4.3 BUILT, N2 DONE - THE WORLD MODEL's GRADIENT BESIDE THE SIMULATOR's
  (`geno_trainer --run=zig-out/windows/ninth/night2/02_everything --gradient-probe`, 31 s; the first half's files kept
  as `gradient_probe_n2a.*`). THE PROBE, restructured: the characters rolled in lockstep (`rollProbe`), each decision
  written into the fleet's replay as the fleet's own step writes it (the state it started from, the action given) and
  every decision's records into a learner's ring (`appendLatest`); the learner the recipe's, made on the device - its
  batch 256 windows, its horizon 64 decisions, inside the foundation's 1,024 x 20 - with `tracker.znet` imported
  (`importTracker`: the world model, its statistics, the normaliser), its products the shader cores' f32 sums. Each
  window staged as a policy start and gathered, its choices given over the action's scale, rolled and differentiated
  held (`askWorldModel`). The trainer's pipe keeps a mirror: ranges are read by request (`readActs`). CHECKS: the
  first batch began where the records did - a state's features within 1.91e-6 in the normaliser's units, the actions
  given within 1.19e-7; the world model's own slope along each length's first batch's gradient (`heldSlopeAlong`,
  Richardson at h = 5e-2) - 6.5080 against 6.5080 at one decision, 44.266 against 44.265 at 8, 169.98 against 170.00 at
  20, 1009.4 against 1009.4 at 64: the device's backward is its forward's. The simulator's half as on the first run
  (the starts moved to leave room for the horizon): 21 of 32 lost the reference, the first choice's median 0.429,
  1.22, 2.37, 13.1 at 1, 8, 20, 64; past 3x 0.34%, 2.29%, 6.22%, 20.2%; every record replays, every gradient finite.

      window | objective's gap | window cosine: p25  median  p75 | first choice | norms' ratio | bulk (choices)  tail (choices)
      EVERY WINDOW
         1   |      0.031      |              0.418   0.587 0.727 |    0.587     |    0.793     | 0.587 (4082)    0.675 (14)
         8   |      0.074      |              0.216   0.354 0.476 |    0.328     |    0.884     | 0.405 (4002)    0.370 (94)
        20   |      0.210      |              0.002   0.145 0.274 |    0.063     |    1.082     | 0.209 (3601)    0.109 (239)
        64   |      0.463      |             -0.057   0.022 0.164 |    0.019     |    0.254     | 0.084 (3270)    0.024 (826)
      THE WINDOWS WHOSE CHARACTER KEPT THE REFERENCE THROUGHOUT
         1   |      0.023      |              0.419   0.584 0.721 |    0.584     |    0.804     | 0.584 (3270)    0.301 (7)
         8   |      0.058      |              0.224   0.358 0.476 |    0.329     |    0.935     | 0.405 (2973)    0.284 (43)
        20   |      0.195      |             -0.009   0.139 0.240 |    0.066     |    1.312     | 0.195 (2439)    0.100 (141)
        64   |      0.508      |             -0.065   0.022 0.167 |    0.027     |    0.560     | 0.084 (1651)    0.025 (397)

  (the objective's gap: the median of |J_world - J_simulator| / J_simulator over the windows; the norms' ratio, the
  world model's over the simulator's; the bulk and the tail split each choice by its simulator norm over the median at
  its place, at most 3 or past it.) READ: the world model knows the window's VALUE - within 3% over a decision, 7% over
  eight - and not its SLOPE: over one decision, where nothing has compounded, its gradient's median cosine with the
  exact one is 0.59, a quarter of the windows under 0.42; over the policy's own horizon of twenty, 0.145, a quarter of
  them pointing away; over sixty-four, nothing left. Its norms are about right (0.8 to 1.3) - it is the direction it
  gets wrong. And it is wrong in the bulk, not only in the tail: the paper's "the bulk alike, the tail apart" is the
  better case; ours is the worse. G1 READ: PASSED, BY ITS "OR MORE" - the exact gradient is finite, matches finite
  differences (N1's tests; every record replays to the bit), and the world model's differs from it everywhere: the
  route has room to buy. One caution, written where it applies (N4): this is the ninth night B's world model, two
  hours from nothing; a longer-trained one may agree better, and the comparison is worth repeating on the next
  night's. Not built: C4 (2), the closed-loop gradient through the policy - G1 needed (1) alone.
  THE KIT's SUPPORT (robot_latent_kit.zig, `heldTotals`): the held objective's terms by the reward's forward kernel,
  which the probe and the kit's test both read. The quick tier green after the kit's changes (5,006 tests, 1 min 40 s).
- Dec 9, 13:10: WHAT FOLLOWS THE GRADIENT TRACKER - A BRAINSTORM AT SIMON's ASK, in `robotgpu_plan.md`'s journal
  (B710 to B719): the student's flow taught straight from the gradient tracker's PD targets under motion matching's
  query, no kinematic flow first; B716 is this plan's own - the flow matched toward the gradient's action targets
  at the student's own states. AND AN HOUR-LONG TEST ASKED FOR: there is no learner to run yet (N3, N4). Proposed:
  the learner's core on the CPU fleet first - windows rolled and walked backwards on the cores (`rollProbe`'s loop,
  `windowBackward`), the action's gradient clipped a sample, PODS targets, the policy regressed onto them by the
  kit's label step - which an hour on the laptop can show learning or not, before the device's adjoint is written.
- Dec 9, 14:40: N4a BUILT - THE LEARNER's CORE ON THE CPU's FLEET (Simon: "Do as you wish"; the hour-long test he
  allowed needs a learner, and N3 is days away). What was built, each with its check:
  THE FLEET's OWN STEP KEEPS A DECISION FOR ITS BACKWARD (`robot_track.StepRecording`, `Fleet.recording`): what
  `decideRecorded` keeps of one character is kept of all of them by `Fleet.step` - on its threads, with its judging and
  restarts - and at each decision's end, before an ended episode restarts, SuperMimic's tracking and its SOFT
  TERMINATION with their gradients in q and v (`keepDecisionEnd`; `softTerminationGradient` is `trackingGradient`'s
  twin). The backward works in a named task's drive scratch (`DecisionAdjointScratch.task`), so several characters
  walk back at once.
  THE WINDOW (`robot_track_gradient.zig`, new): every character's decisions of a round, laid [decision][character];
  cut into PIECES where episodes ended; each piece's objective SuperMimic's equation 1 over the simulator's own
  steps - the tracking after each decision, discounted from the piece's first, counted as far as the character lived
  (`rbt.survivalOver`, which the device's reward already used), and a CONSTANT in place of a critic: a character alive
  at a piece's end is credited the window's mean tracking for ever after (mean / (1 - discount)) - what a fall loses.
  Each piece walked back by N2's `windowBackward`, the characters split among the fleet's threads; each character put
  back where it stood. Then NablaPO's per-sample clip at 3 medians a decision (`clipRowsToMedian`) and PODS's targets,
  a root mean square of `target_step` from the choices (0.08 raw: the paper's 0.03 rad a 29-joint action, carried to
  Geno's 75 numbers at 0.6 rad a unit). THE GRADIENT IS THE OPEN LOOP's - PODS's own form; the closed loop's (through
  the policy and its observation) is not built and not needed for targets.
  THE RESIDENT LEARNER (`resident.SimulatorGradient`, `SimulatorTeacher`): with the option on, a round's `collect`
  decisions are the window (`act` keeps each choice before its blend; the fleet's step the rest), and `train` is the
  walk back, the targets and `regression_steps` label steps (8), each a batch of the window's choices staged straight
  into the kit's label rows (`LatentKit.LabelRows.labels_at`, new) - nothing else trains. The lab refuses it off the
  CPU's fleet or beside planners, phases, planning or a flow; the trainer's tripwires no longer expect the world model
  to move under it, and its line is said beside each progress line. The state file's layout is ZSTSTA35 (one option
  more).
  CHECKED: (1) robot_geno, "a window of the fleet's own steps": three of Geno, two physics tasks on threads, episodes
  capped at three decisions - the pieces fall where the episodes ended; the backward leaves every state and warm
  start as it stood and the fleet's next decision lands where a twin's that never walked back does, TO THE BIT; each
  piece's gradients are `windowBackward`'s over the same records, to the bit; a first decision taken again by
  `decideRecorded` writes the record the step wrote, its end's tracking and soft termination and their gradients the
  ones kept; the targets' root mean square distance is the step asked, none past sqrt(2) x 3 steps. (2) robot_geno,
  "a window's objective with survival": Geno lifted 0.29 m, in flight, its soft termination 0.70, 0.47, 0.18 over
  three decisions - the objective's slope along random directions in every choice against the gradient: -0.08938 and
  -0.28768 by differences, -0.08948 and -0.28728 exact (0.14% of the larger). The step is 1e-1, ten times N2's: the
  fall's sigmoid is 0.021 m wide and an f32 root height resolves 1.2e-7 m, 2e-4 of objective - at 1e-2 the
  differences were 2% and 8% off, of a dozen such grains. MUTATED: the alive value halved - the test's last line red
  (exact -0.047 and -0.164). (3) robot_track_resident, on the CPU twin with four of Geno: two rounds make six label
  updates and no world model update; the last batch read back from the kit's rows is the window's choices - each
  row's condition, action before and blended target; the policy's weights moved, the world model's are as seeded.
  (4) robot_track_gradient's own: the clip by hand, a piece's weights by hand. Lint green; the quick tier green
  before the lint's renames, run again after.
  FOUND ON THE WAY: the small test humanoid cannot be walked back (`bodyStatesBackward` takes a body of one joint at
  most), so the resident's test is on Geno; the backward needs each row's inertia the reference pose's
  (`constraint_inertia = .reference_pose`, Geno's own setting) - the teacher refuses a fleet without it by name.
  NOT YET: the run. The recipe is `examples/geno_lab/recipes/laptop/lt10_gradient_hour.zon` - 256 of Geno on the
  minute, windows of 32 decisions (1.07 s), 8 regression steps of 1,024 choices, an hour. The trainer holds 4.1 GB of
  the laptop's 8 GB of GPU memory whatever it runs, and the mean flow's three hours hold theirs until about 17:00: the
  gradient's dry run and its hour follow them, one after the other. No critic, no closed loop, no action-rate price
  yet: the core first, as the plan says.
- Dec 9, 16:20: N4a's FIRST HOUR READ - IT LEARNED TO STAY UP, AND TRACKED WORSE; ITS TARGETS HELD THE EXPLORATION.
  The hour (`zig-out/windows/ninth/gradient_dec9/01_gradient_hour`, the lt10 recipe; it ran beside the mean flow's
  queue on the portable trainer): 1,264 rounds, 10,112 policy updates, no walk back failed, no gradient not finite.
  THE TRAINING's FALLS, exploring: every 2.10 s at round 1, 4.0 s at 10 minutes, 5.5 s at 30, 7.0 s at 60.
  THE WINDOW's TRACKING (SuperMimic's, of 5) fell the other way: 3.46 at round 1, 3.15 at 15 minutes, 3.05 at 30,
  2.27 at 60 - down from minute 30 on, while the falls kept improving.
  THE JUDGE (the policy alone, an episode ending at a fall) was best at 13 to 28 minutes - the walk 26 to 66 s a fall,
  the run 28 s at 13 minutes - and worse after: at 60 minutes the dance 4.6 s, the get-up 4.7, the walk 4.8, the run
  9.1. Its joints' error on the dance grew at every judgement - 0.03 rad (the servo alone), 0.10 at 5 minutes, 0.15 at
  13, 0.18 at 28, 0.25 at 48, 0.28 at 60 - the bodies' 5.0 to 11.8 cm, the root's distance 19 to 45 cm.
  THE LABELS' LOSS stood at 7.7e-4 to 7.8e-4 from the first round to the last: exactly the exploration's variance as
  given - (69 x (0.1 x 0.25)^2 + 6 x (0.1 x 0.5)^2) / 75 = 7.75e-4 (the spread 0.1, the filters 0.25 and 0.5). The
  step's own part, 5.3e-6: 0.7% of it.
  THE DIAGNOSIS: a target was the CHOICE moved up its gradient, and a choice is the policy's action plus its
  exploration - so 99.3% of what the regression was asked to fit was the exploration. Its mean is zero, but Adam
  normalises every step: a gradient of noise moves the weights as far as one of signal, and the policy walked off at
  random, steadily away from the reference. PODS improves the action the policy would give.
  THE FIX (`robot_track_gradient.zig`, `robot_track_resident.zig`): the window keeps the policy alone beside each
  choice (`Window.Choice.policy_alone`), written by the learner's phase 2 before the exploration is added
  (`SimulatorTeacher.acting_policy_alone`); a target is the policy alone moved up the gradient measured at the choice -
  the gradient still taken where the characters went. Two new measures on the trainer's second line
  (`SimulatorTeacher.Measures`): the root mean square of the policy's own actions, offsets and stiffnesses - a drift
  shows there - and the labels' distance at the round's start beside the device's loss at the round's last step - how
  far the regression's steps take the policy to its targets.
  CHECKED: robot_geno's window test with the policy alone half of each choice (each target the policy alone plus the
  rate times its gradient, the step's root mean square from the policy alone); the resident's test (every target from
  the policy alone, the choices 0.0996 from it - the learner's spread - and the measures the window's). MUTATED: the
  targets from the choice again - both tests red on their targets' lines (-0.195 against -0.094; -0.0049 against
  0.044). Lint and the quick tier green (16:14); the portable trainer built; its dry run's tripwires hold.
  ALSO SEEN, not yet acted on: (1) the regression is weak - after the first minute, seven of a round's eight steps
  leave 88 to 98% of the distance to the targets (5.34e-6 at the round's start, 4.7e-6 to 5.2e-6 at its last step);
  in the very first rounds they overshoot it (6.8e-6). (2) The constant alive
  value - the window's mean tracking over (1 - discount), 130 to 200, sixty decisions' worth - prizes staying up over
  tracking: a character that drifts from its reference but stands is credited as one that tracks. A critic values the
  drifted state lower; so would a smaller constant. Either may be part of the first hour's drift; the second hour,
  with clean targets, tells them apart. (3) The training's get-up fell every 17 s at 60 minutes, the judge's every
  4.7 s - not understood yet.
  THE SECOND HOUR (`gradient_dec9/02_policy_alone`, the same recipe, the fixed trainer): started 16:18:21. Its first
  rounds: the policy's own offsets 0.019 to 0.049 in two minutes, the labels' distance 5.34e-6 as asked.
- Dec 9, 17:30: N4a's SECOND HOUR READ - SUPERMIMIC's SUCCESS IN 17 MINUTES. The hour
  (`zig-out/windows/ninth/gradient_dec9/02_policy_alone`, the lt10 recipe, the trainer with the targets from the policy
  alone; from 16:26 to 16:42 the publish build shared the CPU with it): 1,139 rounds against the first hour's 1,264.
  | at 60 minutes                                   the first hour (targets from the choice)   the second hour  |
  | the whole clips completed from their first frame   0 of 4                                     4 of 4          |
  | their normalised return, mean (the bar: 0.82)      0.18                                        0.98            |
  | the judge's falls from its 60 starts               45                                          1               |
  | the joints' error                                  11 to 16 degrees                            1.7 to 3.3      |
  | the training's falls, every                         7 s                                         129 s           |
  | the window's tracking a decision (of 5)            2.2, falling                                4.5, rising     |
  Each clip at round 1,139: the dance 0.967, the get-up 0.964, the walk 0.994, the run 0.990; the bodies 1.2 to 4.0
  cm. All four completed first at round 288 (17 minutes, their mean 0.944); at round 601 the get-up fell once (0.736),
  then held. The policy's own actions grew - the offsets' root mean square 0.06 to 0.14 (settled from 35 minutes), the
  stiffnesses' 0.009 to 0.17 (still growing at the end); the labels' distance at the round's last step stayed near its
  start's (5.3e-6 to 5.5e-6): each round's targets are new ground. NOT YET KNOWN: the recipe has no pushes and no
  fallen starts, and the policy came back from 4% of the returns' probe's drifted starts; four clips and one seed. The
  diagnosis of the first hour stands: its targets held the exploration. The eleventh night asks the rest
  (`recipes/eleventh_night`, lane C).
- Dec 9, 18:45: D6's FIRST TWO PIECES - A CRITIC's ROAD TO THE JOINTS. A critic reads what the policy reads; for
  its value at a window's end to steer the window's gradient (the objective's gamma^L V(s_L), 3.4), its gradient in
  that reading must reach the joints. Built:
  `rbt.localBodyBackward` (robot.zig, beside `localBody`): one body's features - its offset from the root, its two
  axes, its velocity and angular velocity, each R x for a world vector x with R the root's rotation undone, and its
  height - taken back: x takes R^T g, the root's turn (R^T g) x x, an axis's own body's turn a x (R^T g).
  `track.localBackward` (robot_track.zig, beside `local`): the whole layout taken back into a gradient sink, the world's
  up seen from the root its rotation's alone. `resident.supertrackConditionBackward` (beside `supertrackFeaturesInto`):
  the policy's goal and state - the state's numbers over their spreads, then `localBackward`; of the goal only the root
  target's slots, the reference's root seen from the character's (`poseSeenFrom`), the character's root their viewer.
  The sink is the tracking gradient's (`rbt.BodyStateCotangents`), read back to the joints by B5.
  CHECKED: robot_track, "the features' backward": five random bodies, the weighted features' slope by central
  differences in every body's position, velocity, angular velocity and turn - the largest gradient 10.0, the worst
  difference 1.3e-4; MUTATED (the world's up dropped from the root's turn): 0.84, red. robot_track_resident, "the
  condition's backward": Geno on the dance, a random normaliser, the root target on, through B5 to the joints - along
  random directions in the positions and the velocities the worst difference 4.3e-4 of the slope; MUTATED (the root
  target's turn dropped): 0.15, red. Lint green. Not in the night's trainers, built before.
  D6's BUILD ORDER FROM HERE (read against the code, 18:50):
    1 THE CRITIC's NETWORK. The kit holds XMimic's critic already (`LatentKit.ImaginedRoot.RewardCritic`: its 256-128
      network, its running normaliser, its TD(lambda) fit over epochs and minibatches with an optimiser of its own,
      and its bootstrap's gradient taken back to its inputs) - built for imagined rollouts, its input each state's
      features, goal and view of its tracking (`zn_mlp.latCriticWidth`). Either its inputs made on the host from the
      window's real states, laid as the device lays them, or a critic of the policy's condition alone, whose input's
      gradient is exactly what `supertrackConditionBackward` takes. The second is less code and one less layout;
      the first keeps one critic for both learners, as D6 asked. To choose with Simon.
    2 ITS TARGETS: TD(lambda) over each piece from the window's own tracking and soft terminations - the numbers the
      objective weighs (`Window.tracking`, `.termination`) - bootstrapped by V where the window ends; fit after each
      round's walk back.
    3 ITS USE: at each piece's end still alive at the window's end, V(s_L) in place of `Window.aliveValue`, and V's
      gradient in its input taken to the joints (`supertrackConditionBackward`, then B5) added to the last decision's
      end cotangents at the piece's survival and discount.
    4 ITS CHECKS: the fit reaching its targets on a fixed window; V's input gradient against differences; the window's
      objective with V - its slope in the choices against its gradient, as N4a's survival test with V for the
      constant; then an hour on the minute beside tonight's runs, and one under pushes.
- Dec 9, 19:10: D6's STEP 3's PLUMBING BUILT - THE WINDOW TAKES A CRITIC's VALUE AT ITS END
  (`robot_track_gradient.EndValues`, `Window.backward`'s new last argument). For each character, a value of its state
  where the window ends and the value's gradient in that state (positions along their tangents, velocities): the
  character's piece that ends with the window, its episode going on, is credited its own value in place of the
  constant (`aliveValue`), and the value's gradient joins the last decision's end cotangents at the survival past it
  and the discount past it - the weight the value is counted at. A piece whose episode ended inside the window keeps
  the constant (its end state is gone with the restart). The learner passes none yet (`no_critic`): nothing in a run
  moves. CHECKED: robot_geno's survival test, a second phase - the same in-flight window valued at its end by a value
  linear in the end state, written down (`LinearEndValue`): exact 0.15085 and -0.10841, differences 0.15051 and
  -0.10807; the constant phase's numbers unchanged by the refactor (the comparison now `SurvivalSlopes`); MUTATED (the
  value's gradient zeroed): 0.22526 against 0.15051, red. Lint, the quick tier (1 min 42 s), doc-sync green; the
  tutorial's `backwardPiece` fold refilled. What D6 still needs: the critic (step 1, a choice for Simon) and its
  targets (step 2).
- Dec 9, 19:05: D6's STEP 2 BUILT - THE CRITIC's TARGETS (`robot_track_gradient.pieceValueTargets`,
  `Window.valueTargets`). Each decision's lambda-return over its piece, G_k = T_k + discount (1 - d_k) ((1 - lambda)
  V_(k+1) + lambda G_(k+1)), from the window's own tracking and soft terminations - the objective's numbers, so a
  state is worth what the objective would credit a window begun there - and a critic's values of each decision's
  start and of the window's end; a piece whose episode ended inside the window ends on the constant, as the
  objective's does. CHECKED: by hand at lambdas 0, a half and 1 (the piece's weights' test's piece); MUTATED (lambda's
  two shares swapped): 14.2111 against 17.2, red. On Geno's window (three characters, a piece of three ended by its
  episode and one of one ending with the window): every target the piece's own, to the bit, the window's end on the
  character's value; MUTATED (the end values ignored): 4.38 against 53.53, red. Lint, doc-sync, the quick tier green.
  D6 NOW WAITS ON STEP 1, the critic's network - the kit's XMimic critic with its own inputs, or one reading the
  policy's condition (above) - a question for Simon.
- Dec 9, 19:35: A FRESH REVIEW OF THE GRADIENT LEARNER BEFORE THE NIGHT LEANS ON IT, AND ITS FIXES. A subagent read
  the code alone (nothing built or run). The main flow it found correct: the pieces cut where episodes ended, the state
  each decision's record starts from (a push's included, its Jacobian the identity), the objective's weights, the
  policy alone and the action before captured in each character's own row before the noise, no race in the walk back,
  every character put back. FIXED:
  (1) ONE NON-FINITE TRACKING WASTED A WHOLE ROUND: the constant alive value was the mean of every row, so one
  character whose physics broke (its decision's tracking recorded before the restart) made it NaN, and with it every
  piece of every character and every gradient - all zeroed by the clip, the round's targets the policy itself. Now the
  mean over the finite rows (`finiteMeanOf`, by hand: NaN and infinity left out, none finite gives 0); and a discount
  of 1 with survival counted is refused, by the window and by the lab (the value would be infinite).
  (2) The targets' rate is guarded: past f32's reach (a mean square of denormals), no step at all.
  (3) A FALSE BOUND: the doc said no target lies further than sqrt(2) x 3 steps from the policy alone; the true bound
  is sqrt(2 x decisions) x 3 steps - a row is held to its own decision's median, and the early decisions' medians are
  the largest (they carry the window's future). The doc, the Geno test's bound and the tutorial's sentence corrected;
  the journal above (N4a's entry) states the old bound as it was then checked.
  (4) The learner itself refuses planning or a flow actor beside the teacher, as the lab did.
  NOT ACTED ON, for after the night: (a) the clip's median is dragged low where more than half of a decision's
  characters are fallen but still in their episode (an aftermath, fallen starts, the grace) - none of tonight's
  recipes; the median over rows whose survival is not negligible would mend it. (b) THE LABEL LOSS IS IN GIVEN SPACE,
  so it weighs each number by its share of the filter squared: per unit of distance in chosen space a joint's offset
  learns 4 times more weakly than a limb's stiffness (1/16 against 1/4). A candidate for the stiffnesses growing
  while the offsets settled; a regression in chosen space for the simulator's targets would weigh them alike.
  Checked: lint, the gradient file's tests, the N4a tests (unchanged numbers), the learner's, the quick tier, doc-sync.
  THE NIGHT's TRAINERS REBUILT with the fixes (19:28 and 19:32; the earlier builds kept beside them,
  `*_built1748.exe` and `*_built1752.exe`) and both lanes dry-run again.
- Dec 9, 19:45: THE REGRESSION IN THE CHOICE's OWN SPACE, AN OPTION (`SimulatorGradient.chosen_space_labels`, off
  by default; the review's finding (b) above). On, the kit's filter shares are 1 - its label step is all the kit runs
  beside this teacher - and each label is the target itself: the policy's raw choice is pulled to its target every
  number alike, as PODS regresses its actions; the round's labels' distance is then measured in the same space. The
  state file's layout is ZSTSTA36 (one option more). CHECKED: robot_track_resident, "regressing in the choice's
  space": the kit's shares 1, every label read back from the kit's rows its choice's target to the bit, the distance
  the plain mean square; MUTATED (the option's labels path dead, the blend kept): red on that test's own line. Lint,
  the quick tier (1 min 19 s), doc-sync green. Tonight's lane C runs it as its run 9 (1.5 h), the small trainer
  rebuilt with it (19:41; the 19:28 build kept as `*_built1928.exe`); lane G's full trainer (19:32) does not need it.
- Dec 17: D6's STEP 1 ANSWERED - THE CRITIC's NETWORK (Simon, asked in `dynaflow_plan.md`'s D8 as settling this
  plan's question too): a critic of the policy's condition - the policy's own input (its goal with the root
  target, its state), the action before left out - its input's gradient taken to the joints by
  `supertrackConditionBackward`, as the build order above proposed. Not chosen: the kit's XMimic critic with its
  inputs made on the host. dynaflow_plan.md's critic (its 5.7) is this network read with its wider goal; one
  critic, built once, whichever plan reaches it first. Nothing built.
- Dec 17, late night: D6's STEP 1 BUILT, AND STEP 3 WIRED - in `dynaflow_plan.md`'s DF5 (its journal has the whole
  entry and the numbers), behind a switch that is off: `SimulatorGradient.critic`. The critic is
  `robot_critic.ConditionCritic`, a new file: V of the policy's condition, 256-128 normed SiLU, its own Adam, its
  arithmetic on the HOST with zimrnum - the window, its targets and the road to the joints are host code - behind
  three calls (`values`, `valuesAndGradients`, `fit`) a kit version can fill for N4. Two things the building found:
  V = ceiling x (1 - softplus(network)), the ceiling a decision's most tracking over (1 - discount) (5 / 0.017 = 294
  at SuperMimic's scales), so the network learns an order-one shortfall and can never promise more than a motion
  could earn; and A FRESH CRITIC IS THE WINDOW's CONSTANT - its head's bias set before its first round so that
  V = `Window.aliveValue` everywhere, since a fresh network valued Geno's ends at 90 against the constant's 286. In
  the learner: `SimulatorCritic` beside the teacher, `criticEndValues` (step 3: V and its gradient at each piece's
  end, through `supertrackConditionBackward` and B5 into `EndValues`), `fitCritic` (step 2's `valueTargets` at
  lambda 0.95, then the fit). The state file's layout is ZSTSTA37. STEP 4: its first three checks green (the fit
  on a fixed set; V's input gradient; on Geno, the ends at the constant at the first round, each end's condition
  the policy's own, the end gradient in the joints against differences - 4.0e-4 of the slope), each with a
  mutation red; the window's objective with a value at its end was this plan's Dec 9 check. Its hour - beside N4a's
  control, and one under pushes - is still to run (dynaflow_plan.md's DF8 probe first reads its cost here).
- Dec 17, night: `decisionBackward` TAUGHT THE POSE COMMAND - `dynaflow_plan.md`'s DF2 (its journal has the numbers).
  N1d's refusal of "a pose command" is lifted: `rbt.poseCommandTargetsBackward` (beside `poseCommandTargets`) takes
  the targets' cotangent back through each joint's range (a held number passes nothing), and the filter's share at
  each physics step is the pose ramp's (`Fleet.jointsShareAt`). Four lines of `decisionBackward` and one of
  `stepStartRemade` now call the fleet's form (`commandTargetsBackward`, `commandTargets`) where they called the
  tracker's; with a tracker they run the same code, and N1d's test is green unchanged. For N3: the adjoint to port
  is this one, both forms - the pose command's map is a few lines per joint, `rightJacobianTransposed` for a ball.
- Dec 17, night (from dynaflow_plan.md, DF4): `track.StepRecording` GAINED AN OPTIONAL MEASURE. `tracking_measure:
  ?DecisionMeasure = null` - a learner's own value and gradient, called by `Fleet.keepDecisionEnd` in the place of
  SuperMimic's tracking (`trackingGradientOfState`) when it is set; null, every recording as before. Two additions
  (the type `DecisionMeasure` before `StepRecording`, the field) and one branch in `keepDecisionEnd`. N4a's window
  needs nothing else to walk back another objective; N3's device step, when it keeps decision ends, can offer the same
  hook.
- Dec 17, night (from dynaflow_plan.md, DF7): robot_track.zig GAINED A LOOK-AHEAD's COPY. `track.CharacterApart`
  (after `Fleet`): one character's physics apart from the fleet - its own data, collision world and bridge, made as
  `Fleet.init` makes a character's - with `take` (a character's state, Newton's warm start with it, and its filters'
  states, put into the copy) and `decide` (one decision as the step runs one: the choice blended into the action given,
  then `Options.decide_every` calls of the fleet's own `driveOnce`, the clock carried a step after each). The fleet's
  character is never touched. `Fleet.aimAt` (where a servo aims from any clock) is new beside `aimOf`, and `aimOf`
  now returns `aimAt(clockOf(env))` - the same three reads, the one in-place change. On the robot's floor the copy is
  the character to the bit (checked over three decisions against the fleet's own step); on the collision world its
  first step places the bodies rather than sweeping them. A planner or a judge that imagines steps can use it.

- Dec 17, night (from dynaflow_plan.md, DF4's aux terms): robot_track_gradient.zig's `Window` GAINED
  `tracking_weights` - each row's weight in its piece's objective, its survival times the discount from the piece's
  first decision, which `backwardPiece` already computed and now also keeps (one line where it is computed, the
  field and its allocation; nothing else moved). Why: a term whose value is in a row's tracking but whose gradient is
  in the choices themselves - DynaFlow+'s choice rate - must be weighed as the walk back weighs the rest, after it.
  N4a's action-rate price, the day it comes, can use the same.

- Dec 17, night (from dynaflow_plan.md, DF8): DynaFlow+'s learner IN THE TRAINER, by addition behind its own switch.
  robot_lab.zig: `SuperTrackLearner.dynaflow` (`robot_dynaflow_trainer.Recipe`, off by default) and its import; the
  comptime check of the recipe's fields names it among the trainer's own beside `start_from` (the one in-place edit,
  one word); `GenoRun.problem` refuses it without the simulator's gradient or with that teacher's critic.
  tools/geno_trainer.zig: three aliases; a section before `runSuperTrack` (`sayDynaFlowJudgement`, `judgeDynaFlow`,
  `runDynaFlow`); and in `runSuperTrack`, after the normaliser, a branch to `runDynaFlow` where the switch is on - the
  same fleet, clips and normaliser, nothing of SuperTrack's learner made. src/zimr.zig: one export. With the switch off
  nothing a run does moves; the run files gain one field at its default.

- Dec 17, night (from dynaflow_plan.md, 5.7): DynaFlow+'s learner VALUES ITS WINDOW's END BY THE CRITIC where the
  recipe's `simulator_gradient.critic` is on. robot_lab.zig: `GenoRun.problem` no longer refuses DynaFlow+ with that
  critic (the check this plan added above, its condition and message shortened). tools/geno_trainer.zig, in
  `runDynaFlow` (this plan's): the critic's switch and settings passed on, and the critic's line said as N4a's is. The
  chunk learner reads `SimulatorCritic`, `supertrackFeaturesInto` and `supertrackConditionBackward` from the resident
  as they are; its `criticEndValues` and `fitCritic` are twins of the resident's on its own fleet - at the merge, the
  resident's could become calls of one pair.

- Dec 17, night (from dynaflow_plan.md, 5.3a): DynaFlow+'s learner COMMANDED BY POSE where its recipe says
  (`robot_dynaflow_trainer.Recipe.command`). tools/geno_trainer.zig, in `runSuperTrack`: three lines after
  `superTrackFleetOptions` set the fleet's command from that recipe where DynaFlow+'s switch is on - with it off,
  nothing moves. N4a's teacher still refuses a fleet commanded by pose; lifting that assert (in the resident) is
  rung (1)'s other half, not done.

- Dec 17, night (from dynaflow_plan.md's journal): DynaFlow+'s CHUNK POLICY AS A FILE. tools/geno_trainer.zig, in
  `judgeDynaFlow` (this plan's own): after judge.csv, the judged policy written to the run's folder as
  chunk_policy.znet (`robot_dynaflow_trainer.policy_file_name`, a `kit_mlp.NetworkFile` of two blocks); and a run
  started from one (`robot_dynaflow_trainer.Recipe.start_from`): `settleRunFiles` settles that path beside the
  tracker's, ten lines by addition inside its SuperTrack branch (`resolveStartFile`, as for `start_from`), and
  `runDynaFlow` reads it (`startChunkPolicyFromFile`, new). With the switch off, nothing moves; N4a's files and runs
  untouched.

- Dec 17, night (from dynaflow_plan.md's journal): DynaFlow+'s CHUNK POLICY PUSHED by N4a's recovery probe.
  tools/geno_trainer.zig: `judgeDynaFlow` (this plan's own) gains the probe's settings and its lines, and calls
  `probeAndRecord` as it stands, with the chunk policy as the learner's actor; `runDynaFlow` keeps the lines. No
  shared code changed.

- Dec 17, night (from dynaflow_plan.md's journal): DynaFlow+'s CHUNK POLICY STEPPED BY N4a's OPTIMISER. kit_mlp.zig
  (shared), by addition: `MlpOptimizer` gains a third form, `clipped` (`ClippedMlp`: the gradient's whole length
  bounded, then each number, then Adam at the spec's rate and decays - with `muon_hidden`, Muon in Adam's place on
  each square hidden-to-hidden matrix): the resident's policy's own optimiser (`ClippedAdam`, `Muon`, both as they
  stand) on any `KitMlp`. Its regions are placed after every other, so a network of the other two forms is laid out
  as before, to the offset; `recordOptimizerStep`'s switch gains the third arm. And one move: the section of
  `MuonSettings`, `Muon` and `ClippedAdam` now sits above `KitMlp`, word for word, which uses them now (the lint's
  decl-order: a dependency above its dependents). Nothing of N4a's moves.
  (Same night, the same entry's sequel: the chunk policy's average now warms up as N4a's does - `zm.polyakWarmDecay`,
  read as it stands; nothing shared changed.)

- Dec 17, night (dynaflow_plan.md 12.3, phase 3 - written here before its first line, so another session does not
  build it twice): N3a's FIRST PIECE, BY THIS SESSION. robot.zig (shared): `positionStepBackward`'s loop body becomes
  `positionStepBackwardJoint` - one joint's lanes, the shape a device invocation takes (world x joint, as the forward's
  `next_positions`) - and `positionStepBackward` is that function over every joint, its arithmetic and order unchanged
  (12.5's map, its first row). Checked: the joints taken last to first, each by the new function into buffers of their
  own, give `positionStepBackward`'s numbers to the bit on the adjoint's test chain (every joint type) - so no joint
  reads another's lanes, which is what lets a kernel take them in any order.

- Dec 18, past midnight (dynaflow_plan.md 12.5's map, its row of the rows - written here before its first line):
  N3a's SECOND PIECE, BY THIS SESSION. robot.zig (shared): `contactRowsBackward`'s first loop, one active row a pass,
  splits in two. A row's own numbers - u = J lambda, its weight's, residual's and reference's slopes, its share of its
  contact's distance cotangent, its velocity's reach, the joints' motion its w reaches and its point's and tangent's
  cotangents - become `contactRowAdjoint`, a function of the row alone that writes nothing (the shape a device
  invocation takes: world x row, as the forward's `constraint_rows`); what the rows share - their contact's three
  cotangents, the velocity's, the axes' up the chain - is then added in the rows' order, as now, so the step's
  numbers stay its own to the bit and N1's tests stand as the oracle. The rows' reach per dof is recomputed where it
  is added, not kept in the scratch.

- Dec 18, past midnight (dynaflow_plan.md 12.5's map, its rows of the velocity's bound and the passive forces -
  written here before its first line): N3a's THIRD PIECE, BY THIS SESSION. robot.zig (shared): `stepBackward`'s two
  smallest loops become functions of one element - the velocity's bound a dof at a time (`velocityBoundBackwardDof`:
  a bounded dof's cotangent stops; world x dof, as the forward's `next_velocities`) and the passive forces' own reach
  a joint at a time (`passiveForcesBackwardJoint`: the damping's -B v and a hinge's or slide's spring's -K q, into its
  own dofs' lanes alone; world x joint, as `passive_joint_forces`). Their arithmetic and order unchanged, so N1a's
  tests stand as the oracle.

- Dec 18, past midnight (12.5's map, its row of the servo - written here before its first line): N3a's FOURTH PIECE,
  BY THIS SESSION. robot.zig (shared): `servoTorquesBackward`'s law backwards, a dof at a time, becomes
  `servoLawBackwardDof` - one dof's error, velocity and target-velocity cotangents and its share of its limb's
  stiffness cotangent, from that dof alone (world x dof, as the forward's `servo_torques`); the servo's loop writes
  each dof's own lanes and adds the limbs' shares in the dofs' order, as before, so its numbers stay its own to the
  bit and N1b's servo test stands as the oracle.

- Dec 18, 01:45 (BY THE DYNAFLOW+ SESSION - its review of the night's code; dynaflow_plan.md's journal, "THE REVIEW,
  AND THE NEXT TURNS", and its 12.6). THREE THINGS FOR THIS PLAN. (1) A SHARED FILE TOUCHED: robot_lab.zig's recipe
  check, one call inside the `dynaflow` branch (`dynaflow_trainer.fleetProblem`: a DynaFlow+ run refuses pushes that
  wait for a take-off or open along a line, skips and blends); nothing of N4a's path reads it. (2) AN OBSERVATION ON
  N4a's STUDENT's JUDGE, not acted on: `track.Judging.init` makes a fleet of the one judged clip, a fleet measures its
  balls' rotation boxes from its own clips (`Fleet.init`, `rbt.rotationBoxes`), and a pose command is a place in those
  boxes (`rbt.poseCommandRange`) - so a policy commanded by pose is judged in other ranges than the device's
  `ball_boxes` it trained in (every clip's). The student's judgement (`ProbedController.student`, `track.judge` on
  `student_fleet`) goes through that call. DynaFlow+'s side adds `Fleet.Options.rotation_boxes` - another fleet's
  boxes in place of this fleet's clips' - by addition (12.6's turn 2); N4a's student's judge can take it the same way.
  (3) N3a's NEXT PIECES BY THAT SESSION, each written here before its first line as before: the servo's row finished
  (the errors backwards a joint at a time, `applyActionBackward`'s and `poseCommandTargetsBackward`'s joint), then the
  tree passes (`treeGeometryBackward`, `inverseDynamicsBackward`, `bodyStatesBackward`, a body's step each); N3b's
  record after them (12.6's turns 1 to 3).

- Dec 18, 03:00 (BY THE DYNAFLOW+ SESSION; dynaflow_plan.md's journal, "THE LADDER READ; THE RUN CARRIED ON; THE
  FILE's MEANING"). TWO THINGS FOR THIS PLAN. (1) A SHARED FILE TOUCHED, inside DynaFlow+'s own functions:
  tools/geno_trainer.zig - `runDynaFlow` (a run started again in its folder carries on from its policy's file;
  `start_from` is read at a first start only), `judgeDynaFlow` (the file written through `Run.encodePolicy`, with the
  run's minutes; `Run.round` is `Run.learnRound` now), `startChunkPolicyFromFile` (a file whose rows were made
  otherwise is refused by its reason), and three new functions beside them (`carryDynaFlowOn`,
  `readDynaFlowLogsBack`, `appendJudgementsThrough`). `runSuperTrack` reaches DynaFlow+ through the one branch it
  had; nothing of N4a's path reads any of it. `appendJudgementsThrough` spells for a second time what N4a's resume
  does with `lastJudgedIteration` (judge.csv kept through the saved round, a later judgement dropped and made
  again): one definition at the merge. (2) N3a's SERVO ROW FINISHED is that session's next N3 piece - the entry
  below, written before its first line; the tree passes follow it.

- Dec 18, 03:05 (12.5's map, its row of the servo - written here before its first line): N3a's FIFTH PIECE, BY THE
  DYNAFLOW+ SESSION - THE SERVO's ROW FINISHED. robot.zig (shared): three loops' bodies each become a function of ONE
  JOINT, the loops calling them in the joints' order, the arithmetic as it was:
    `servoErrorBackwardJoint`         `servoTorquesBackward`'s last loop - a joint's error cotangent to its pose's
                                      tangent (added) and to its target's (written): a hinge's or a slide's -1 and
                                      +1, a ball's through `ballErrorBackward`
    `applyActionBackwardJoint`        `applyActionBackward`'s - a joint's target cotangent to its action's numbers
    `poseCommandTargetBackwardJoint`  `poseCommandTargetsBackward`'s - a joint's target cotangent to its command's
                                      numbers, a lane its range holds stopped
  Each reads its own joint's lanes of what it is given and writes its own joint's lanes of what it fills - world x
  joint on the device, with nothing shared between two joints, so no order to keep. The three callers' numbers stay
  their own to the bit: N1b's servo test, N1d's offsets test and DF2's decision test stand as the oracles; one new
  test calls each function a joint at a time, first to last and last to first, against the whole loop's result.
  BUILT (03:15). The three whole passes' numbers ARE THEIR OWN TO THE BIT: on the adjoint's test chain - the servo's
  backward with two limbs, a tracker's offsets, a pose command with the ball boxed and lanes held - 56 output numbers
  printed as bits before the change and after it, the same (a test written for the comparison and removed after).
  The test kept ("the servo's row backwards, a joint at a time"): the joints' calls first to last and last to first
  on lanes that hold a pattern give the same numbers to the bit, the whole passes' where the pass is a function; one
  joint's calls leave every lane but its own as the pattern had it; the root's lanes are no joint's. MUTATED, red:
  the ball's offsets written a lane too many (the hinge's, which the first-to-last order hides and the other shows).
  `servoTorquesBackward`'s free-joint arm is `assertUnreachable` with the joint's number where it was a bare
  `unreachable`. With this the servo's row of 12.5's map is done; the tree passes are next.

- Dec 18, 12:30 (BY THE DYNAFLOW+ SESSION; dynaflow_plan.md's journal, "20 AT ROUND 192, UNDER THE LINE"). SHARED
  FILES TOUCHED, BY ADDITION. (1) robot_track.zig: `Fleet.Options.rotation_boxes` (null by default) - a fleet given
  boxes holds them in place of measuring its own clips'; `Fleet.init`'s one call to `rbt.rotationBoxes` is now the
  else of that branch, the only line moved. N4a's student's judge (`track.Judging.init`) can hand its training
  fleet's boxes the same way, which the review's R1 noted; nothing of N4a's path sets it. (2) robot_track.zig:
  `Fleet.explorationSpreadsInto(spread, out)` - an action's every number's exploration spread, a pose command's joint
  numbers at `rbt.poseCommandSpread` of their ranges: the CPU's spelling of robotgpu's `explorePoseCommand` rule,
  which robot_latent_kit_tests.zig spells again for its own check (one definition at the merge). (3)
  tools/geno_trainer.zig, `runDynaFlow` alone: its round line names the objective (`dynaflow.objective`).

- Dec 18, 12:35 (dynaflow_plan.md 12.5's map, its tree passes - written here before its first line): N3a's SIXTH
  PIECE, BY THE DYNAFLOW+ SESSION - THE TREE PASSES, A BODY's STEP EACH. robot.zig (shared): each tree pass's loop
  body that is a body's own becomes a function of that body - in the shape the forward's kernels take (world x body
  where a body's step is its own; one invocation a world, in robot.zig's order, where a pass sums into a parent):
    `bodyGeometryBackward`         `treeGeometryBackward`'s first loop - a body's joint axes' and placed inertia's
                                   cotangents left on it as a wrench about the frame's origin; returned, nothing written
    `bodyStateBackward`            `bodyStatesBackward`'s first loop - a body's pose as a wrench and its twist's
                                   cotangent as a force; returned, nothing written
    `channelBodyAcceleration`      `inverseDynamicsBackward`'s channel forward - a body's acceleration from its
                                   parent's (the shape the forward's `bias_accelerations_branch` walks)
    `projectionBackwardBody`       the projection backwards - its dofs' axis cotangents, its own force cotangent: the
                                   dofs' loop taken body by body, each body's sum in its dofs' order as before (a dof
                                   at a time, several dofs would add into one body's lane: the device's race)
    `accelerationBackwardBody`     the accelerations backwards - its dofs' rate, axis and velocity cotangents, its own
                                   lanes; the carry into the parent stays the world's loop
    `velocityPassBackward`         the velocity pass backwards, leaf to root - the one loop `inverseDynamicsBackward`
                                   and `bodyStatesBackward` each spelled, now one function of one world (its step,
                                   `velocityThroughJointBackward`, a joint's already)
  The sums up and down the tree stay the passes' own loops: one invocation a world, robot.zig's order (12.5: "no new
  shape"). The passes' numbers stay their own TO THE BIT - checked as the servo's row was, their outputs printed as
  bits before the change and after it on the adjoint's test chain, by a test written for the comparison and removed
  - and N1a's and N2's tests stand as the oracles. One test kept: the lane-writing steps (`projectionBackwardBody`,
  `accelerationBackwardBody`) called for the bodies first to last and last to first on lanes that hold a pattern -
  the same numbers, every lane not a body's own left as it was. N3b's first question, for every N3a piece alike:
  the forward's kernels call robot.zig's VALUE functions (`moveByJoint`, `bodyNewtonEulerForce`) on numbers they
  load; N3a's steps read `m` and `d` and a world's slices, so on the device each is called through a world's lanes
  as the kernels lay them out, or gains a value core - decided where the first backward kernel is written.
  BUILT (12:30), as written. THE PASSES' NUMBERS ARE THEIR OWN TO THE BIT: on the adjoint's test chain posed and
  moving at random, `inverseDynamicsBackward` in both channels and `bodyStatesBackward` - 66 output numbers printed as
  bits before the change and after it, the same (a test written for the comparison and removed). The projection's
  loop is taken body by body now; each body's force cotangent receives its dofs' terms in the same order as when it
  was taken dof by dof, which is why the bits hold. The test kept ("the tree passes backwards, a body's step at a
  time"): the two lane-writing steps called for the bodies first to last and last to first, on lanes that hold a
  pattern, give the same numbers to the bit, every body's lanes moved; one body's calls leave every other lane as
  they found it, the world body's among them. MUTATED, red: a body's projection added into its parent's force
  cotangent. With this, N3a is done but for the two solves (the damped factor's sweeps, Newton's Cholesky), which are
  a world's already: the next N3 work is N3b's record (dynaflow_plan.md 12.6, turn 3b).

- Dec 18, 13:10 (BY THE DYNAFLOW+ SESSION; dynaflow_plan.md's journal, "GENERATION JUDGED"). SHARED FILE TOUCHED, BY
  ADDITION. tools/geno_trainer.zig: two functions after `judgeDynaFlow` - `judgeDynaFlowGeneration` (generation
  judged after each judgement of a DynaFlow+ policy whose recipe asks for it: a line a clip and a mode, the folder's
  generation.csv) and `readGenerationsBack` (that file read back for a carried-on run, as the probe's lines are);
  `runDynaFlow` alone gains their buffer, its read-back and the two calls. Nothing of N4a's path changes.

- Dec 18: THE JOURNAL MOVES (`robotgpu_plan.md` v8's D19 - Simon: "One journal in v8"). From here every entry of this
  plan's work is written in `robotgpu_plan.md`'s section 10. This file keeps ∇Mimic's design and its decisions D1 to
  D6; N3b, N4's device learner and N5 are v8's phase C. The twelfth night's reading of N4a (v8's 2.1): under pushes the
  best recovery measured, then a decay after 9 hours - the rate's penalty is never differentiated (v8's D16: a switch
  in the fleet's SuperMimic objective, off by default); its scale half is tonight's first run.
