# ∇Mimic: exact simulator gradients in place of a world model - a study (Dec 8)

Simon, Dec 8: "i think we should investigate nablamimic, maybe we dont need to learn a world model after all? Look at
what is missing from our physics engine to reproduce this". A study, not a plan: what the paper and its code say, what
our engine has, what it lacks, and the ways forward. Nothing is implemented from it.

SOURCES, each read as data:
- the paper, arXiv 2610.41654 v1 (Oct 30, 2026; Weyl Lu, Yubei Chen, UC Davis), read whole - main text, references,
  appendices A to H (107k characters);
- the archive Simon uploaded, `NablaMimic-main` 0.3.1 (Dec 2): no code of its own - configs pointing into the `nablapo`
  library, setup scripts, and reproduction tables of v1 and of the paper's v2 (Nov 27);
- NablaEngine's and NablaPO's public repositories (github.com/sailab-ai/NablaEngine, .../NablaPO), their READMEs and
  docs and the adjoint's source in part, read by a delegated agent;
- our own engine, surveyed by a delegated agent (section 3).

## 1. The claim, and why it is aimed at us

Our tracker is SuperMimic's (GOAL I of `robotgpu_plan.md`: beat SuperMimic): a world model learned online, the policy
trained by backpropagating its return through the model. ∇Mimic reads SuperMimic's result "not as evidence for world
models, but as evidence for derivatives": the gain comes from using the dynamics' derivatives at all, and the world
model is the price paid to make them bounded and cheap. It then pays for the two separately:

- BOUNDED, by the learner (∇Mimic): exact gradients of contact dynamics are heavy-tailed - near a few events they are
  unbounded - but the tail sits in single samples. Clipping each sample's action cotangent to 3 times the batch median,
  at every step of the backward pass, removes the tail and leaves the bulk exact.
- CHEAP, by the engine (NablaEngine): MuJoCo's dynamics and their analytic adjoint as fused GPU kernels, the gradient of
  a step costing less than a second forward step.

THE NUMBERS (LAFAN1, all 40 clips, the Unitree G1, one policy, one RTX PRO 6000):

| | v1 (paper) | v2 (the archive's reproduction tables) |
|---|---|---|
| SuperMimic's 0.82 | 20 min (SuperMimic states 1.2 h on an H100) | not stated; 0.866 - SuperMimic's 3-hour score, by the README - in 4.4 to 6 min |
| best | 0.874 at 1.8 h, no clip falling from 1.5 h | 0.93 at 24,000 updates (about 1.7 h at 0.25 s an update), no clip falling |
| PPO on the same engine | 0.64 at 3 h, 0.70 at 6 h | |
| SHAC, exact gradients | stops on exploding gradients within 0.06 h | |

Per update ∇Mimic costs 0.37 s against SuperMimic's estimated 0.1 s, but needs about a thirteenth of the updates
(3.2k against about 41k; a fifth under another reading of SuperMimic's iteration count).

THEIR MEASUREMENTS OF THE TWO GRADIENTS (section 4 of the paper), the part that matters most to us:
- along the same trajectory, the world model's action gradient agrees with the exact one on the bulk (Spearman 0.94
  of the norms, median cosine 0.90, 0.96-0.98 on the smallest tenth) and parts from it only in the tail: on the largest
  0.1% of exact gradients it has 0.35-0.43 of the norm and a median cosine of 0.39-0.67, sometimes the opposite sign;
- the world model never makes large gradients of its own; it damps the exact tail;
- both tails grow with the window: a long chain of Jacobians, not contact alone;
- ∇Mimic's two components (per-sample clipping, action targets) applied to a SuperMimic reproduction's world-model
  gradients gave no lasting gain (0.80 against 0.79 with clipping; collapse after 1.5 h with both; one seed each).
So: the learner's tricks are not what would help our world-model tracker. The exact gradient is.

## 2. What ∇Mimic and NablaEngine are, in detail

THE TASK (their Appendix A): the G1, 29 actuated hinges, the mjlab model; 50 Hz control, 4 physics substeps of 5 ms;
BeyondMimic's reward with SuperMimic's weights (body position, orientation, linear and angular velocity of 14 bodies,
anchor position and orientation; action-rate and joint-limit penalties; every term times 0.02 s); terminations at a root
height error of 0.25 m or a tilt error of 0.8. The actor sees 10 frames of noisy proprioception and 10 future reference
frames; the critic is privileged. Domain randomisation: foot friction, encoder bias, torso centre of mass.

THE LEARNER, one update (Algorithm 1; Table 10):
1. a collector steps the policy with action noise 0.1 (forward only), resets drawn by return-based bins, visited states
   into a replay of 1000 x 4096;
2. 4096 windows of H = 64 steps (1.28 s) start from replay states (continuing each window from the last one's end is
   better still, +0.02); each step: action with noise 0.05, the forward pass with its tape, the reward and a smooth
   termination penalty (Eq. 3), an episode's contribution ended at its fall;
3. the window return J = sum gamma^t r_t + gamma^H V(s_H) backpropagated through the analytic adjoint; at every step,
   each sample's action cotangent clipped to kappa = 3 times the batch median norm before it flows on (Eq. 4) - the
   cotangent through the dynamics from state to state is left to the engine's rules; the window's action gradients
   clipped again;
4. ACTION TARGETS (PODS): y_t = a_t + delta g_t / RMS(g), delta 0.03 rad decaying with the schedule - every target within
   2 kappa delta (0.13 rad) of its action whatever the gradients' scale; 8 regression steps of 16,384 samples under an
   Adam of its own (lr 6e-4);
5. a critic (256-128) fit by TD(lambda) on the states transitions start from.
Actor: SuperMimic's encoder-decoder (2048-1024-512-256, a 32-number latent); residual actions (an offset to the
reference pose: +0.009, faster); 0.37 s an update. Ablations: no per-sample clipping -0.293 (a seed diverged; residual:
all three diverged); one Adam step in place of the targets -0.049; H = 32 -0.036.
THE v2 RECIPE (the archive's CHANGELOG): a Polyak-averaged actor, Muon on the actor's hidden matrices, muP / SiLU /
LayerNorm networks with bf16 products, 2048 windows an update with action noise 0.1, the applied action in the
observation, domain randomisation, an early learning-rate boost, a held then cosine schedule, evaluation-guided resets
(from BlinkMimic and InstantTrack).

THE ENGINE (Section 6, Appendix B; the repositories):
- DYNAMICS, MuJoCo's: recursive Newton-Euler and the composite rigid-body algorithm; the soft-constraint contact model
  (solref/solimp) with pyramidal friction cones; joint limits, dof friction loss, actuator force limits; NEWTON's method
  with exact line search, 10 iterations, tolerance 1e-8; the implicitfast integrator, 4 substeps of 5 ms, the control
  held; PD position servos. 502 contact pairs among capsules, spheres and the floor, self-contact included. Float32.
- KERNELS: one world to one warp (32 threads), its state in shared memory and registers, the model in constant memory.
  Per substep two forward kernels (kinematics, bias and mass, actuators, collision, constraint rows; then the Newton
  solve and the integration) - 8 kernels a control step. The adjoint of a whole control step is ONE kernel: a warp per
  world reads the tape and runs all four substeps backwards, its state in shared memory.
- TAPE: 1,472 floats per world and substep (23.6 kB a control step; 96.5 MB at 4096 worlds): the state, the advanced
  acceleration, the Cholesky factors of Q (the integrator's matrix) and of H (the solve's Hessian), the contact table,
  each row's zone bits, the actuators' clamp mask, and the counts.
- THE ADJOINT, by hand, stage by stage (phases A0-A8 in their docs): the integrator (y = Q^-1 a_adv-bar on the stored
  factor, a*-bar = M y, plus M's dependence on q); THE CONSTRAINT SOLVE BY THE IMPLICIT FUNCTION THEOREM at the
  optimality conditions of the returned iterate, never through the iterations - with the contact set, the active rows
  and the actuator clamps held fixed: lambda = H^-1 a*-bar on the stored factor, then theta-bar is the gradient of three
  scalars: inverse dynamics contracted with lambda (one reverse pass of recursive Newton-Euler), the actuator law
  contracted with lambda, and the constraint term, through the rows' Jacobians, distances and contact frames - so
  through the collision geometry (contact point, normal, distance); then kinematics. The warm start gets no gradient.
- THE RULES WHERE THE DERIVATIVE IS UNBOUNDED: a self-contact normal's derivative grows as one over the distance between
  the two geoms' cores - frozen below 1 mm; two nearly parallel capsules' closest points are ill-conditioned as one over
  sin^2 - their segment parameters held below about 2 degrees; on force-clamped actuators the damping term kept (the
  exact derivative drops it; keeping it did not change learning). Elsewhere the training gradient is the exact one, bit
  for bit. Jumps (contact on or off, a row at the edge of its zone, the solver at its cap) are left as they are.
- CHECKED: the forward against MuJoCo C in float64 (median relative qvel error 8.5e-7); the gradient against float64
  central finite differences (median relative error 3.6e-5 / 1.0e-5 / 1.9e-6 for position / velocity / action, on
  16,384 held-out states in four corpora); bitwise deterministic - fixed lane assignment, warp-shuffle reductions in a
  fixed order, no float atomics, the replay rounded as the forward.
- SPEED: 4096 G1 worlds, one 20 ms control step: 1.21 ms forward, 1.78 ms with its gradient (RTX PRO 6000); 3.28 and
  5.26 ms on an RTX 3090. MuJoCo Warp: 5.84 ms forward, 20.5 ms with its adjoint (an open pull request).
- SINCE THE PAPER (NablaEngine 1.0): CUDA GENERATED FROM THE MJCF MODEL by Python, compiled by nvcc on first use; two
  generators - a "forest" engine, the default, for a wider class of models, and the G1 engine (one free tree; a floating
  base, one hinge per body, 7 to 64 dofs, a position servo per hinge, explicit contact pairs, Newton, pyramidal cones,
  implicitfast); a capability checker refuses other models. Validated: G1, H1, T1, Go1, Go2, A1, ANYmal C, Spot, OP3
  and others. Apache-2.0, as NablaPO (JAX: the learner, SHAC and PPO baselines, a world-model mode).

## 3. Our engine, as surveyed (Dec 8; a delegated agent, its key claims checked in the source)

- THE STEP, GENO's (`robot_geno.physicsOptions`, robot_geno.zig:1509): 1/60 s, NEWTON CAPPED AT 3 ROUNDS and 5
  line-search iterations, each row's softness from the reference pose's inertia, the WARM START ON; the integrator
  robot.zig's default, semi-implicit EULER with the joints' damping implicit (robot.zig:1243). No substeps; a decision
  every 2 steps (30 Hz). Not a pure function as configured: with 3 rounds the answer depends on the warm start, and the
  action filter and the reference clock live outside the physics.
- THE BODY: every joint a ball (robot_geno.zig:2014, D18) - 23 balls and the free root, 75 dofs; capsules, a sphere at
  the hips, boxes for the feet and toes.
- CONTACT: MuJoCo's soft constraints (`Softness` as solref, the `Impedance` sigmoid as solimp, 0.9 to 0.95 over 1 mm;
  robot.zig:600-673, 6488-6668), pyramidal cones of 4 rows, mu 2.0. ON THE DEVICE THE FLOOR ONLY: no body touches
  another (robotgpu.zig:2743), each geom against the plane by MuJoCo's plane functions, margin 0.
- THE SOLVER on the device: Newton alone, one workgroup per world, its Hessian in workgroup memory - at most 76 dofs and
  256 rows (robotgpu.zig:2733). The CPU has PGS as well.
- THE ACTION: 69 tangent-space joint offsets (0.6 rad a unit) and 6 limb stiffnesses (each limb's spring frequency times
  3^(s/4)), filtered at 0.25 and 0.5; the targets the reference one step ahead plus the offset, clamped into each ball's
  rotation box; a stable PD at 20 Hz, critically damped, its accelerations clamped to 3000 rad/s^2 and turned into
  torques by floating-base inverse dynamics that ignores contacts, held explicit through the step; no torque limit.
- DERIVATIVES TODAY: NONE THROUGH THE STEP, on the CPU or the device. What exists: d(force)/d(velocity) (MuJoCo's
  mjd_rne_vel, for the implicit integrators Geno does not use), the kinematic Jacobians, `constraintResidual` - the KKT
  residual, written as the groundwork of implicit differentiation (robot.zig:7495; robot_port_plan.md section 4d chose
  the soft constraints for exactly this, and planned "a GPU differentiable physics engine") - and robot_mpc's finite
  differences (f32, a step a column; foot_slip_plan.md:288 measured them meaningless through contact).
- THE WORLD MODEL's PLACE: `LatentKit.policyTrainStep` / `policyBackward` (robot_latent_kit.zig:3713, 4243): 20 decisions
  back through the frozen world model (`worldBackward`), then the action's scale, filter and penalties (`lat_act_bwd`)
  and the policy's layers; the imagined root through `zm.integratePoseBackward`. The world model, 3 x 1024 SiLU, is
  trained on 8-decision windows beside it. A differentiable step replaces `worldBackward` - and the world model's
  training with it.

## 4. What is missing

THE ENGINE, stage by stage as NablaEngine's adjoint runs:
1. A PURE STEP: the warm start an input that receives no gradient (NablaEngine's `warm`); the filter's state and the
   reference clock part of the state.
2. A TAPE, OR RECOMPUTATION: NablaEngine keeps the factors of Q and H, the contact set, each row's zone and the clamp
   masks, 1,472 floats a G1 substep. At Geno's 75 dofs the two packed factors alone are 5,700 floats; 1,024 windows of
   64 decisions (128 steps) would hold 3 to 4 GB - past what the laptop's 8 GB leaves. So: keep each step's state and
   its discrete decisions (about 330 floats), and recompute the factors in the backward from them - a second forward's
   work for a twentieth of the memory.
3. THE ADJOINTS, none of which exists:
   - the integrator: semi-implicit Euler with the implicit damping, and the balls' quaternion exponential map;
   - NEWTON BY THE IMPLICIT FUNCTION THEOREM at the returned iterate, the active rows held: lambda = H^-1 a-bar on H's
     factor, then the three terms - inverse dynamics contracted with lambda (a reverse recursive Newton-Euler pass), the
     actuator law contracted with lambda, and the rows' Jacobians, distances and reference accelerations through q and v;
   - the plane contacts' geometry: each contact point and distance through the geom's pose (the normal is the floor's,
     constant); a box's chosen corners held;
   - kinematics and recursive Newton-Euler in reverse, over ball joints; the mass matrix's dependence on q where the
     integrator needs it;
   - the servo: the stable PD and the inverse dynamics that turns it into torques, the 3000 rad/s^2 clamps held;
   - the action's path: the filter, the targets (the rotation boxes' clamps held), the stiffnesses' 3^(s/4).
4. CHECKS: each stage against finite differences of the CPU twin on smooth states (their group G0), with dot-product
   tests - in f32 a finite difference is good to 1e-3 at best, so the tests compare with that bar; then the device's
   adjoint against the CPU's, bit for bit, as the forward already is.
5. NOT NEEDED, UNLIKE THE G1: the rules for unbounded derivatives - both of NablaEngine's (a self-contact normal at
   vanishing distance, nearly parallel capsules) come from body-body contact, which our device does not simulate. The
   jumps remain: a row appearing at margin 0, a box's corners, the impedance's kinks, the 3-round cap.

THE LEARNER:
6. Windows on the simulator with their tape - H decisions of 2 steps - from replay starts, or each from the last one's
   end (better in their ablation).
7. The backward of a step: the simulator's adjoint, the observation's adjoint down to (q, v) through the kinematics, the
   policy's backward (the kit's).
8. Per-sample median-relative clipping at every step - a batch median of the action cotangents' norms per step, on the
   device.
9. PODS's action targets and the multistep regression under an Adam of its own.
10. A critic, TD(lambda), bootstrapping the window's end - our foundation has none (V10).
11. Their smooth termination penalty. Residual actions we have already: our offsets are the reference's.

THE BUDGET: their v2 configuration takes about 40 GB (2048 windows); the laptop's GPU has 8. Fewer windows (512 to
1,024), the factors recomputed (item 2).

## 5. The ways forward

A. MEASURE FIRST, ON THE CPU: the adjoint of Geno's step in robot.zig - the Zig the device runs, so the device's twin
   later - checked against finite differences; then their Section 4 on our own task, along recorded tracker
   trajectories: the world model's Jacobian against the exact one (norms, cosines, the tail), and the tail's growth over
   20 and 64 decisions. It says whether the exact gradient differs from ours where it matters before any kernel is
   written ("is it there to find?").
B. A CONTROL THAT COSTS ALMOST NOTHING NEW: real rollouts with the world model's backward (Amigo et al., in the paper's
   related work) - windows simulated on the device, the policy's gradient through the world model at the real states.
   It separates imagination's drift (the world model's states leaving the true ones over 20 decisions) from the
   Jacobian's bias (the paper's comparison holds the states fixed, so it measures only the latter). Our trainer has
   both halves.
C. THE DEVICE's ADJOINT: robotgpu's step backwards as kernels, one workgroup per world as its Newton is, checked bit for
   bit against A's; then ∇Mimic's learner in the resident trainer, and a night's A/B against the world-model tracker at
   equal hours.
D. NablaEngine ITSELF: no - CUDA, JAX, Linux, and a hinge per body in its G1 engine against our balls. It is the
   reference to read stage by stage while porting (Apache-2.0), not a dependency.
RECOMMENDED: A, with B beside it; C if A measures what the paper did.

## 6. Open questions, for a plan

- Their windows are 64 decisions of 4 substeps at 200 Hz; ours would be single 1/60 s steps. Does the chain of a
  16.7 ms step's Jacobians stay bounded over 128 steps, with impedance-stiff floor contacts? (A measures it.)
- The 3-round Newton cap: the implicit gradient at an unconverged iterate (NablaEngine differentiates at the returned
  iterate too, and counts the share at its cap).
- The world model's other uses - the skip model (parked, Track J) and planning through a model - kept apart, or
  dropped.
- Where it sits in the plan: the tracker is GOAL I's foundation (Track A); the flow (K), the hand-off (H) and the
  student (S) are untouched by the swap.
