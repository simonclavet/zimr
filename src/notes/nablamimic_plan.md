# THE TRACKER TRAINED ON THE SIMULATOR's OWN GRADIENT - plan v1 (Dec 8), FINAL

STATUS: FINAL (Simon, Dec 8: "Agree, plan final" - all six decisions, D1-D6, section 5). STARTED Dec 8, 21:10
(Simon: "Go. Proceed carefully, review as you go. Take your time"; "focus on nablamimic for the next 2 hours"). N0,
N1a, N1b, N1c DONE; N1d under way (its two pure pieces done, the decision's composition next). Simon, Dec 8: "i think we should investigate nablamimic, maybe we dont need to learn a world
model after all? Look at what is missing from our physics engine to reproduce this"; then, of the study's three ways:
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
