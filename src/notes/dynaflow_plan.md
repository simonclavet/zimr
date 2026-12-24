# DynaFlow+ in zimr - one policy that tracks and generates, trained through Geno's own physics - plan v2 (Dec 17)

AS OF DEC 24: this is the design as decided on Dec 17; the work, its journal and its open items are in
`robotgpu_plan.md` (v10; 4.26 i). What has changed since, where the text below says otherwise:
  * G1 passed on Dec 19. The twelfth night was read with Simon on Dec 18.
  * The network is two layers of 1,024 (D9 had 680). A round is 11 chunks, 1.1 s (D4 had 4).
  * The critic (DF5, D8) is built. At a round's end alone it lost, on the fourteenth night; at every decision
    (`policy_lambda`) it has never run.
  * Never run: the first chunk alone learning (D6, 4.5 b), the gradient straight into the network (D7).
  * Since Dec 23 he follows a motion that THE IMAGINER writes, and makes his own only to save himself.

STATUS: FINAL, UNDER WAY (Simon, Dec 17: "Final. But you can tweak the plan as you go as you see fit, and maybe add
brainstorm ideas as you go. Review as you go, write understandable code. Make sure the whole system fits together
nicely. Proceed. Make me understand what you are doing as you go."). The work follows 12.3's phases; the journal
(section 13) says where it is, and each tweak made on the way is journaled with its reason. Written on Simon's ask (Dec
17: "Study this paper and zimrnum, zimrrl, our existing robot mocap system. Make a plan for implementing dynaflow+
within zimr"). The procedure is claude.md's "MAKE A PLAN": the decisions D1 to D10 (section 8) are asked one at a time,
the plan revised after each, then all listed back for Simon's agreement - and nothing is built before Simon's go. D1
DECIDED (Simon, Dec 17): A PLAN OF ITS OWN, worked BESIDE the current plan - "Another agent might continue working on
the main robot plan. But eventually we will merge all plans together." So `robotgpu_plan.md` v7 and `nablamimic_plan.md`
go on as they are, perhaps in another session at the same time, and this plan is built to merge into them later (5.13).
D2 DECIDED (Simon, Dec 17): the simulator's exact adjoint, the CPU fleet first, the device after N3. D3 DECIDED (Simon,
Dec 17): the flow's space is the tracker's goal a decision (396 numbers), the action the student's pose command. D4
DECIDED (Simon, Dec 17): chunks of H = 3 decisions, windows of n = 4 chunks, n revised after the twelfth night. D5
DECIDED (Simon, Dec 17): a squared error plus the paper's aux terms, inside N4a's survival objective. D6 DECIDED (Simon,
Dec 17): every chunk of a window learns; the paper's first chunk alone is DF9's ablation. D7 DECIDED (Simon, Dec 17):
PODS's targets and a regression; the paper's straight backpropagation is DF9's ablation. D8 DECIDED (Simon, Dec 17): a
critic of the policy's condition at t = 1 - which also answers nablamimic's D6 step 1. D9 DECIDED (Simon, Dec 17): the
kit's policy network, widened; the skip network if G1 shows the regimes short of room. D10 DECIDED (Simon, Dec 17): the
sampler rolls each Euler step's chunk on the true physics, on a saved copy. ALL TEN DECIDED, and listed back. v2 (Dec
17, evening): Simon answered the listing-back with a Gemini conversation on what follows DynaFlow+ ("I am thinking we
could immediately include some of these ideas in our plan. Maybe some decisions we take now will make this future work
easier?") and an ask for the best order of all the work, NablaEngine on the device (N3) included, with no GPU to test on
soon. Read in section 11; the order in section 12; three new decisions, D11 to D13 (section 8), asked one at a time. The
plan is final only after them and a second listing-back. D11 DECIDED (Simon, Dec 17): the foundations now - F1 to F6 in
the first Geno code (5.2, 5.3, 5.5, 5.8, 4.11), the ideas tried on the toy first (DF0b), their Geno stages (DF13, DF14)
only after G2. D12 DECIDED (Simon, Dec 17): 12.3's order - the toy, the critic and DF2; DynaFlow+ on the CPU fleet to
G1; N3 and N4 built in THIS session beside its runs, checked on lavapipe; the GPU's parts when the GPU is back. D13
DECIDED (Simon, Dec 17): DF8's rungs run in this container before the twelfth night is read, G1 counted in decisions; G0
gates DF9 and after. ALL THIRTEEN DECIDED, listed back, and the plan made final (above).
NOT READ HERE: the twelfth night's results. They are on the laptop and are read with Simon. This plan names what it
needs from them (G0, section 1) and does not guess them.

HOW TO READ THIS FILE
  1  the goal, and what counts as proof: the gates G0 to G5                             why
  2  the two papers, read: what DynaFlow+ does, what DynaFlow adds, what neither says     the method
  3  what we start from: each part of the method against the code as it stands           where everything is
  4  every way considered, axis by axis, the pick and why                                the brainstorm
  5  the design: the picks assembled                                                     what we build
  6  the stages, each ending in a check that can come out red                            in what order
  7  cost and room                                                                        what it takes
  8  decisions, asked one at a time, recommendation first                                what Simon decides
  9  risks;  10 not in this plan
  11 after DynaFlow+: the Gemini conversation's ideas, each judged; the foundations F1 to F6   what comes next
  12 the order of all the work, N3 included, without a GPU                                in what order, overall
  13 the journal

NAMES. Stages are DF0 to DF14 (and DF0b), gates G0 to G5, decisions D1 to D13, foundations F1 to F6. A B-number
is `robotgpu_plan.md`'s (v6's text in `archive/robotgpu_plan_v6.md`), N-numbers and D6-of-nablamimic are
`nablamimic_plan.md`'s. Flow time follows the paper and the kit (`zn_mlp.flow_path_points`): NOISE AT t = 0,
DATA AT t = 1, x_t = (1 - t) x_0 + t x_1. The zimrnum_flow page runs the other way (MeanFlow's convention,
`examples/zimrnum_flow/exact.zig`); nothing here uses it.

## 1. The goal, and what counts as proof

THE GOAL. One network on Geno - the policy - that reads the body's state, a NOISY REFERENCE (a chunk of future
reference states mixed with noise), the flow time t and a MASKED KEYPOINT CONDITION, and writes a chunk of actions:
PD targets and limb stiffnesses, through the action filter. Trained in ONE stage through the exact gradient of our
own simulator (∇Mimic's adjoint, `nablamimic_plan.md`). At deployment, two dials choose what it does:
  t0 near 1, every keypoint on         it TRACKS a clip (one evaluation a chunk)
  t0 = 0, some keypoints on            it GENERATES a whole-body motion that meets them (pelvis, head, hands, feet)
  t0 = 0, no keypoint                  it GENERATES freely: diverse motion of the takes' kind, from noise
No planner, no tracker under a generator, no teacher network and no student: DynaFlow+'s thesis is that those
seams ("fragmented learning") cost more than they give. Our current plan builds exactly such seams - Track K's
kinematic flow, Track H's hand-off, Track S's student. This plan tests the thesis on our own stack.

WHY NOW. Three things the code gained in the last ten days make it cheap:
  * The simulator's exact gradient on the CPU fleet (N4a, Dec 9) reached SuperMimic's success on the minute's four
    clips in 17 minutes. DynaFlow+'s differentiable dynamics is that adjoint.
  * nablamimic's D6 critic plumbing is built (`robot_track_gradient.pieceValueTargets`, `EndValues`). DynaFlow+'s
    value bootstrapping needs only the critic's network, which is that D6's open question (its step 1).
  * Simon's brainstorm of Dec 9 (B710 to B719) asked for this shape: chunks of targets (B711), a masked goal (B712),
    the gradient as the teacher at the student's own states (B716), no kinematic flow first. DynaFlow+ is those three
    in one network, with no teacher.

THE PROOF, IN GATES. Each has its bar written before its run.
  G0 THE GROUND HOLDS (read with Simon, before DF9 - D13). The twelfth night's gradient runs say whether the exact
     gradient scales (`gpu_b/04_gradient_database`, all 14 takes) and stays up under pushes (`cpu/02_gradient_pushes`).
     If it does neither, DynaFlow+ on the CPU fleet waits for N3 (the device's adjoint), or switches to the world
     model's gradient (D2).
  G1 THE TRACKING REGIME COSTS NOTHING (after DF8). Judged at t0 = 0.99 with every keypoint on, the DynaFlow+
     policy reaches SuperMimic's success on the minute's four clips - every whole clip completed from its first
     frame, normalised return at least 0.82 - in no more than 1.5 times the DECISIONS N4a needed (its 17 minutes
     were 288 rounds of 8,192 decisions, 2.36 million; the bar 432 rounds, 3.54 million - first written 3.1 and
     4.6 million, from the hour's pace; the rounds are the count, 12.4), on the same 256 characters and seeds,
     N4a's control run again on the same machine (D13). Its judged joints' error is within 1.5 times N4a's 1.7 to
     3.3 degrees.
  G2 IT GENERATES, AND STAYS UP (after DF9). From standing, unconditioned (no keypoint, t0 = 0, K = 5 Euler steps):
     at least 90% of 200 rollouts of 20 s never fall. Its poses' coverage against the takes' (Naeem et al., 12
     bodies in the heading frame, section 5.9) is at least twice the one-step sampler's: diversity is there, and it
     comes from the integration. Under a 3 m/s push at 4 s, at least 80% stay up (the paper: 99.8%).
  G3 SPARSE KEYPOINTS ARE MET (after DF9). With 5, 3 and 1 point(s) taken from held clips (pelvis, head, hands and
     feet; pelvis and hands; pelvis): success at least 95% on each, and the keypoints' world error (G-MPKPE) at most
     twice the dense tracker's on the same clips.
  G4 THE TWO SCALING TRICKS MATTER HERE TOO (after DF9). With the value tail removed, and separately with window
     continuation removed, the tracking success falls - the paper's Table I in our numbers; once the data ladder
     reaches the takes, on the held take too, where the paper's fall is steepest (67.5% to 17.5% and 0%). If neither
     matters on the minute, the plan says so, and the next stage keeps whichever costs less.
  G5 ON THE DEVICE, ON THE TAKES (after N3 and DF11): the 14 takes, 1,024 characters, G1 to G3 again on held clips.

## 2. The two papers, read

### 2.1 DynaFlow+ (arXiv 2612.22298v1, Dec 14 2026; KAIST and Georgia Tech) - the method exactly

  THE ROBOT AND TASK. Unitree G1, 29 DoF; MuJoCo MJX at 200 Hz; PD joint targets at 50 Hz with the robot's own gains.
  The state s is the base pose, joint positions and their velocities; dynamics s_(k+1) = f(s_k, a_k).
  THE CHUNK. Every H = 5 control steps (0.1 s), given s and a condition c, the policy generates the next motion
  S = (s_1 .. s_H): it outputs an action chunk A = (a_0 .. a_(H-1)), and X1-hat = F(s, A), F being the H-step
  composition of f. Training draws t ~ U(0, 1), X_0 ~ N(0, I), X_t = (1 - t) X_0 + t S_ref, and minimises
  E || X1-hat - X_1 ||^2_W (x-prediction, Li and He 2026). The velocity is u = (X1-hat - X_t) / (1 - t).
  TWO REGIMES OF ONE LOSS. t -> 1: X_t is the reference itself, so the loss trains a tracker. t -> 0: X_t is noise, so
  the policy infers the motion from s and c alone, and integrating u from t = 0 samples multimodal motion. Same
  supervision at every t, one stage.
  KEYPOINTS. c = (m * y, m): positions and velocities of pelvis, head, hands and feet, 0.14 s ahead, in the robot's
  egocentric frame; m a per-site binary mask, each site dropped with probability p_drop in training, so any subset
  (the empty one included) is a valid condition. This extends classifier-free guidance's condition dropout to sites.
  VALUE BOOTSTRAPPING. From s-hat_0 = s, n = 4 chunks are rolled, each from its predecessor's last state:
  (s-hat_(k+1) .. s-hat_(k+H)) = F(s-hat_k, pi(X_t, s-hat_k, c, t)), X_t and c from the matching reference segment,
  ONE t SHARED by the window. Over the N = nH = 20 states: per-step cost l_k = || s-hat_(k+1) - s_ref ||^2_W + l_aux,
  l_aux = body-position tracking plus regularisers on torque, foot slip and action smoothness. A value V(s-hat_k,
  S_ref_k) of the future cost given the upcoming reference; truncated lambda-return G_k = l_k + gamma ((1 - lambda)
  V_(k+1) + lambda G_(k+1)), G_N = V_N. The policy minimises G_0 through the differentiable dynamics; V fits the
  lambda-return. THE LATER CHUNKS' ACTIONS ARE DETACHED: their costs and values flow back through the dynamics to the
  FIRST chunk's actions only - long foresight, short execution, no differentiation through repeated policy calls.
  WINDOW CONTINUATION. Each rollout's final state is the next rollout's first, the reference window advanced. Resets
  only on termination, at a clip's end or after a maximum duration; restart points by return-based adaptive sampling
  (SuperMimic's). So training sees the states the policy itself visits, accumulated deviations included.
  DEPLOYMENT. Two inputs choose the mode: t0 and m. Tracking: t0 ~ 1, m = 1, keypoints by forward kinematics of
  S_ref; one evaluation, no dynamics model. Generation: t0 = 0, X_0 ~ N(0, I), the wanted sites in m (m = 0 is
  unconditional); integrate t0 -> 1 in a few Euler steps, each intermediate X1-hat made by a FORWARD DYNAMICS MODEL
  (it need not be differentiable), and execute only the last step's actions.
  TRAINING SCALE. BONES-SEED (264 h), LAFAN1 held out; 2 days on one RTX PRO 6000; one checkpoint for everything.
  RESULTS WORTH KEEPING AS BARS.
    Tracking (25% of BONES-SEED, 65.9 h): success 99.85%, MPJPE 14.0 mm, G-MPJPE 30.1 mm. Without the value tail
      97.58% / 19.0 / 449.7; without continuation 33.90% / 81.6 / 202.5. LAFAN1 unseen: 67.5%, 30.5 mm, 85.2 mm;
      without the value tail 17.5% / 37.1 / 563.3; without continuation 0.0% / 112.2 / 266.0 - on unseen motion
      the two tricks are the whole difference.
    Failure: base height or tilt more than 0.35 m or 60 degrees from the reference.
    Unconditional (1,000 rollouts of 20 s from standing, with and without a 3 m/s pelvis push at 4 s): survives 99.8%
      perturbed; coverage about 0.25 and density about 0.35 at 5 Euler steps; at 1 step coverage near 0, density
      about 1.1 - one step is the conditional MEAN, the integration is where the diversity comes from.
    Sparse (10% of BONES-SEED; 5, 3, 1 points): success 99.85, 99.85, 99.78%; MPKPE 33.2 and 29.0 mm; G-MPKPE 38.2,
      35.8, 25.2 mm - against hierarchical (planner + tracker) and distilled (MaskedMimic BC, DAgger) baselines on
      the same expert, which lose on the seams (Table II's planning-execution split).
    Real G1 via VR (6-point teleoperation) at 50 Hz with no fine-tuning; a separate policy with depth for terrain.

### 2.2 DynaFlow (arXiv 2509.19804v3, ICRA 2026) - what DynaFlow+ leaves unsaid

  The differentiable simulator IS MuJoCo MJX under JAX (autodiff through the solver). H = 16. State: generalised
  coordinates and velocities (37 numbers on the Go1). Action: residual joint targets from a nominal pose, normalised
  per joint. Network: a 1-D DiT, 3 transformer blocks, 10.3 M weights, sinusoidal positions over the horizon, an MLP
  time embedding, the task's attributes as its condition. Adam 2e-4, an EMA of 0.995, 25k steps, batch 1,024, about
  3 h on one RTX 4090. W weighs state dimensions and timesteps. ONE EULER STEP (dt = 1) was enough for control on
  hardware (velocity commands: the mean is what is wanted); receding horizon at 10 Hz executing the first 5 actions;
  open-loop chaining of segments for 9 s. Physically infeasible references (a retargeted gallop) come out feasible -
  the simulator inside the loss projects them. Robustness to pushes beat the state-action-flow baseline.

### 2.3 What neither paper says - each a decision of ours (section 8 or the design's defaults)

  p_drop; the network for a humanoid; W's weights; l_aux's weights and terms; gamma and lambda; t0 for tracking;
  whether training explores with action noise; how a fall is priced (a cost has no survival in it: dying early
  ends the cost); the critic's network; the frame X lives in; the forward model the sampler uses.

### 2.4 One property the design must keep: the loss is a SQUARED error

The sampler's velocity u = (X1-hat - X_t) / (1 - t) is the flow's only if X1-hat estimates E[X_1 | X_t, s, c]. For a
squared error, E || F - X_1 ||^2 = || F - E[X_1 | ...] ||^2 + Var, so the best reachable F is the reachable motion
NEAREST THE POSTERIOR MEAN - the physics projects the flow's own target, which is DynaFlow's whole idea. An
exponential reward (SuperMimic's tracking, which N4a maximises) has no such split: at small t it seeks one mode and
the integrated flow is no longer the data's. So the reconstruction term is a squared error in X's own normalised
space; SuperMimic's tracking may stay as an auxiliary term and as the judge's measure (D5).

## 3. What we start from (read in the code, Dec 17)

Each part of the method, what we have for it, and what is missing (each name searched for in the file given).

  DIFFERENTIABLE DYNAMICS F. Ours: ∇Mimic's adjoint on the CPU fleet - `Fleet.decideRecorded`,
    `Fleet.decisionBackward`, `Fleet.windowBackward` (robot_track.zig:5099, 5472); exact to f32 against differences,
    every first decision replayed to the bit (N1, N2). Missing: the device's adjoint (N3).
  THE GRADIENT's LEARNER. Ours: `robot_track_gradient.zig` (N4a) - windows of decisions in lockstep, pieces cut at
    episode ends, survival (SuperMimic's equation 1), NablaPO's per-sample clip at 3 medians, PODS targets from the
    policy alone; `resident.SimulatorGradient` (robot_track_resident.zig:401) regresses the kit's policy onto them.
    Missing: chunks, a t a window, a squared reconstruction term.
  WINDOW CONTINUATION. Ours: N4a's windows continue from the last window's end; restarts only where an episode ends.
    Missing: nothing.
  RETURN-BASED ADAPTIVE RESTARTS. Ours: SuperMimic's start bins, a first-class citizen (robotgpu_plan.md 1).
    Missing: nothing.
  VALUE BOOTSTRAPPING, THE LAMBDA-RETURN. Ours: `pieceValueTargets` (the lambda-return over a piece) and `EndValues`
    (a value and its gradient at the window's end), built and checked Dec 9; the kit's XMimic critic (`RewardCritic`,
    robot_latent_kit.zig:2935), made for imagined rollouts; `supertrackConditionBackward` takes a value's input
    gradient to the joints (robot_track_resident.zig:1571). Missing: the critic's network (nablamimic's D6, step 1).
  THE REFERENCE S_ref, H AHEAD. Ours: the reference clock (`rbt.ReferenceClock`, `Fleet.clockAhead`,
    robot_track.zig:6113) and its features (`referenceFeaturesOfClock`, :4796); the goal a decision ahead in the
    root's frame with the root target's 9 slots (`supertrackFeaturesInto`, robot_track_resident.zig:1516).
    Missing: a chunk of them.
  THE RECONSTRUCTION's GRADIENT. Ours: the features' backward (`track.localBackward`), the bodies' states to the
    joints (`rbt.bodyStatesBackward`, B5). Missing: the squared term's own gradient.
  THE NOISY INPUT, THE FLOW TIME. Ours: `KitFlow` (kit_mlp.zig:3450) - wide rows [condition | x | time],
    `flow_time_features` (sine-cosine pairs), `flow_path_points` (the straight path), an Euler sampler; FlowDPG takes a
    cost's gradient at each action; the mean flow (iMF) on the chunk flow. Missing: a noised GOAL - here the noise is
    on the policy's input, not on its action.
  AN ACTION CHUNK. Ours: the chunk code flow writes 8 frames (`ChunkCodeFlow`); the policy writes one decision.
    Missing: actions in chunks (B711, unbuilt).
  KEYPOINTS AND THEIR MASK. Ours: Geno's bodies by name (`robot_geno.body_names`, :904 - Hips, Head, LeftHand,
    RightHand, LeftFoot, RightFoot, the toes); the rise goal's row dropout and KL's labels as precedents (B712).
    Missing: the condition.
  A FORWARD MODEL FOR THE SAMPLER. Ours: `rbt.State.save` and `restore` (robot.zig:22675) - N0 made a decision replay
    to the bit; `copy_world_state` on the device; the world model (`NormedWorld`). Missing: the sampler.
  THE NETWORK. Ours: the kit's policy (2 x 680, Muon, slow average 0.995) and its skip network (`KitSkipNetwork`,
    kit_mlp.zig:2384, the reference's 10 x 1,024); zimrnum's `Attention` (zimrnum.zig:14789) on the CPU, one head.
    Missing: a DiT - no attention on the kit.
  THE MEASURES. Ours: the judge (`Judgement`, robot_track.zig:6960 - falls, clips completed, normalised return,
    BlinkMimic's quality), the push probe (`RecoveryProbe`, :7474, 0.5 to 2 m/s), the returns' probe,
    `--gradient-probe`. Missing: the paper's failure rule, MPJPE, MPKPE, coverage and density.
  THE DATA. Ours: the minute (dance, get-up, walk, run) and eight LAFAN1 takes in `assets/lafan1`; the 14 takes (95.7
    min mirrored) in `../lafan1` on the laptop. Missing: BONES-SEED (264 h), out of reach.
  A PAGE. Ours: `examples/geno_lab` (a run's policy on Geno, a push by hand, a get-up drawn from his lie).
    Missing: the modes' dials.

  WHERE THE NUMBERS SIT TODAY: Geno has 24 bodies; a state's features are 387 numbers (`robot_track.local`), the goal
  387 + 9; an action 75 numbers (69 joint offsets at 0.6 rad a unit, 6 limb stiffnesses); physics at 60 Hz, a
  decision every 2 steps (30 Hz); filter 0.25 on the offsets and 0.5 on the stiffnesses. N4a's hour (lt10): 256
  characters, windows of 32 decisions, 8 regression steps, about 3,000 decisions a second on the laptop's cores.

  zimrnum and zimrrl in this: zimrnum holds the generic pieces (tensors, the autograd `Graph`, layers, optimisers,
  statistics, and the GPU kit's kernels in src/gpu/zn_*); zimrrl holds what is about agents (environments, returns,
  value targets in R05, `FlowPolicy` - the CPU reference `KitFlow` is checked against). Neither knows Geno. The
  learner that will run lives where N4a's does (robot_track_gradient, the resident, the kit); the GENERIC parts of
  DynaFlow+ belong in the libraries (5.11).

## 4. Every way considered

Each axis lists its options, the pick, and why. A pick that is a decision for Simon names it.

4.1 THE DIFFERENTIABLE DYNAMICS (D2)
  a. The simulator's exact adjoint, CPU fleet now, the device after N3 - PICKED. Exact; its learner already beat the
     world model's on the minute (17 minutes to success); the paper's F is a differentiable simulator too.
  b. The world model's gradient - on the device today, 1,024 characters. But N2 measured its direction: median
     cosine with the exact gradient 0.59 at one decision and 0.15 at twenty. DynaFlow's premise is that the physics
     projects the flow's target; a model that gets the slope wrong projects onto something else.
  c. Both behind nablamimic's switch (`gradient = world_model | simulator | world_model_at_real_states`) - not
     chosen (D2); asked again only if G0 fails.
  d. A smoothed-contact surrogate - rejected, as in nablamimic's 2b.

4.2 THE FLOW's SPACE X (D3)
  a. The reference's goal as the policy reads it today, one per decision of the chunk: the 387 local features and the
     root target's 9 slots, normalised - PICKED. One definition with the tracker's goal; the gradient's road to the
     joints is built and checked (`localBackward`, B5, `supertrackConditionBackward`'s root target); the root target
     carries drift, which local features alone hide; N(0, I) noise is meaningful in normalised units.
  b. Generalised coordinates and velocities (DynaFlow's): 99 + 75 numbers for Geno, but quaternions (sign) and joint
     angles weigh a toe like a hip.
  c. Body positions and velocities only (144 + 72): leaner, but loses the axes the tracker's reward reads.
  d. A learned code of the chunk (our chunk autoencoder's 128): smaller, but the noise then lives in a code whose
     decoder diverged once (F13), and the squared error would be the code's, not the motion's.

4.3 THE CHUNK H AND THE WINDOW n (D4)
  a. H = 3 decisions (0.1 s, the paper's span at 30 Hz), n = 4 chunks (12 decisions, 0.4 s, the paper's window) -
     PICKED as the start; the twelfth night's ablations (windows of 16 and 64 against 32) say how long the gradient
     window may grow, and n follows them.
  b. H = 5 decisions (the paper's count, 0.167 s of open loop at 30 Hz).
  c. H = 1 - no chunk: a tracker reading a noised goal. The cheapest probe of the regimes; kept as DF8's first rung.
  d. H = 16 (DynaFlow's) - long open loops on a humanoid; rejected by DynaFlow+ itself.

4.4 THE OBJECTIVE (D5)
  a. Per decision, a squared error in X's normalised space (W per feature block) plus l_aux - the bodies' world
     positions squared (the paper's "body-position tracking"), the servo's torques, the feet's slip while in contact,
     the chunk's action rate - written as N4a's survival objective: each decision earns beta - l_k, counted as far as
     the character lived (`rbt.survivalOver`), the soft termination kept - PICKED. Squared, so 2.4 holds; inside
     survival, so a fall costs what it loses (the cost-only form would reward dying early).
  b. SuperMimic's tracking total, as N4a: proven to learn, but an exponential - it breaks 2.4 at small t.
  c. a plus SuperMimic's total as l_aux's tracking term, its weight small - not chosen (D5).

4.5 WHICH CHOICES LEARN (D6)
  a. Every chunk of the window, each from its own gradient to the window's end and the value there (N4a's form): four
     times the samples a simulated decision - PICKED to start; later chunks see shorter horizons, which the value
     tail covers.
  b. The paper's: only the first chunk learns, the other three give it foresight. A quarter of the samples, every
     one with the full horizon. An ablation line (DF9).
  c. Sliding windows advanced a chunk at a time: every chunk with full foresight, four times the simulation.

4.6 THE UPDATE (D7)
  a. PODS's targets and a regression (N4a's): the chunk's actions moved a step up the clipped gradient, the policy
     fit to them over 8 steps - PICKED. Measured on our stack; per-sample clipping bounds the tails N2 found.
  b. The gradient straight into the network (the paper's): the action cotangents into the kit's policy backward, Adam.
     The kit has the path (the world-model learner's policy backward). An ablation line.
  c. FlowDPG on a velocity network - rejected: DynaFlow+'s network predicts the endpoint's actions, not a velocity.

4.7 THE CRITIC (D8 - which also answers nablamimic's D6 step 1)
  a. A critic of the policy's own condition at t = 1: V(s, the clean reference chunk, every keypoint) - the paper's
     V(s-hat_k, S_ref_k), read as the policy reads; its input gradient to the joints is
     `supertrackConditionBackward`, built - PICKED.
  b. The kit's XMimic critic (`RewardCritic`) with its inputs made on the host as the device lays them: one critic
     for both learners, more layout.
  c. No critic: the constant alive value (N4a's) - the paper's "without value" line, our baseline.

4.8 THE NETWORK (D9)
  a. The kit's policy network, its input widened to [X_t | t | keypoints and mask | state | action before] and its
     output to a chunk - PICKED to start: the least new code; the regression, Muon, the slow average and the file
     format all exist.
  b. The kit's skip network (`KitSkipNetwork`), 4 to 10 x 1,024 - the step up if the regimes compete for capacity.
  c. A DiT (DynaFlow's 3 blocks): attention kernels on the kit, multi-head attention in zimrnum - weeks; only if (b)
     is shown short.

4.9 THE SAMPLER's FORWARD MODEL (D10)
  a. The true physics on a saved copy of the character: `rbt.State.save`, the chunk rolled K - 1 times, `restore`
     (on the device, `copy_world_state`, as the planners' worlds) - PICKED. Exact, and for one Geno on a page a few
     dozen extra physics steps a chunk.
  b. The world model: cheap and on the device, but N2's slope errors become position errors over a chunk.
  c. One Euler step only: no forward model - but that is the conditional mean (2.1's 1-step coverage near 0):
     fine for tracking and for a "most likely" mode, not for diversity.
  d. A state head beside the actions (B715's state-action flow): the policy predicts X1-hat itself - fast, but then
     the sampler's X1-hat is no longer physical; a later option.

4.10 THE CONDITION's SITES AND DROPOUT (decided in the design unless Simon objects: section 8's last paragraph)
  Six sites - Hips, Head, LeftHand, RightHand, LeftFoot, RightFoot - positions and velocities 4 decisions (0.133 s)
  ahead, in the character's heading frame (yawed root, world up), plus the mask: 42 numbers. Each site dropped with
  p = 0.5; with the six independent the empty set comes 1.6% of the time, so a tenth of the windows mask all six
  (classifier-free guidance's usual share). The paper's 0.14 s is 4.2 decisions; 4 is the nearest.

4.11 THE FLOW TIME's DRAW
  U(0, 1) (the paper's) - PICKED; tracking at t0 = 0.99 is then in-distribution (1% of draws above it). If G1 is
  missed with the generative regime learning, a share of windows drawn in [0.95, 1) (a "tracking share") is the
  first remedy, measured. The draw is a named distribution (F6, D11): uniform, the tracking share, logit-normal
  (11.2e) - the second and third are lines to measure, not defaults.

4.12 EXPLORATION
  The flow's noise is the generative regime's randomness; the gradient's measurement points come from the rollouts.
  N4a still adds its 0.1 exploration; the twelfth night's ablation 08 (half the exploration) says whether it matters.
  PICKED: N4a's exploration as it is, the night's reading to revise it.

4.13 WHERE IT RUNS FIRST
  The CPU fleet, as N4a (the device's adjoint is N3, days of work). G5 moves it to the device.

## 5. The design - the picks assembled

5.1 THE FLOW's SPACE. A chunk's target X_1 = [g_1 | g_2 | .. | g_H], g_j = the goal the policy reads today for the
  decision j decisions on: the reference's local features at `clockAhead(character, j x decision_steps)` and the
  root target there, both normalised as now (`supertrackFeaturesInto`'s goal, j = 1 being today's). H x 396 numbers
  (1,188 at H = 3). The policy's rolled outcome X1-hat = [x-hat_1 .. x-hat_H] is the same 396 numbers made from the
  SIMULATED character after each decision. THE ROOT TARGET's ONE VIEWER: in both, block j's root slots are a root
  seen from the character's root at the chunk's first decision (`poseSeenFrom`) - the reference's root at j in X_1,
  the simulated root at j in X1-hat - so their difference is how far the body's path left the reference's within
  the chunk. (Today's goal is block 1 of X_1 exactly: the viewer is the root the policy acts from.) The noise
  X_0 ~ N(0, I) in the normalised units; X_t = (1 - t) X_0 + t X_1. W: one weight per block - the bodies' offsets,
  axes, velocities, angular velocities, heights, the up vector, the root target - and a weight per chunk step; all
  ones to start, the root target's raised if the characters drift (measured, not guessed).

5.2 THE CONDITION. [the six sites' positions and velocities 4 decisions ahead in the heading frame, each zeroed where
  masked | the mask]: 42 numbers (4.10). In tracking it is made from the reference by forward kinematics, as the
  paper does; in the lab from the user's handles or from another clip. The times ahead are a list (F5, D11): [4]
  now; far times (8, 16) are a later line for anticipation in tracking (11.2g), each with the six sites and mask.

5.3 THE CHUNK POLICY. Input [X_t | H x 6 time features, a flow time per decision (F1) | 6 for the step size d (F2) |
  condition | state (387) | action before (75)], about 1,716 numbers at H = 3. While the window shares one t (5.4) the H
  times are equal; d is 0, the instantaneous flow, until DF13 (D11). Output H x 75 numbers - the H decisions' choices,
  each a pose command for the 69 joint numbers and the 6 limbs' stiffnesses (the action's form is 5.3a). The chunk plays
  open loop: decision j takes choice j through the action filter (`rbt.givenAtDecision`), as every decision does - the
  filter and stiffness-as-action stay first-class. The policy is called once every H decisions, at the chunk's first;
  the next chunk reads the state the chunk left.

5.3a THE ACTION's FORM - a design point that the paper's G1 never meets. Our tracker's action is an offset on the
  reference pose a step ahead (`applyAction`), so the servo aims at reference + offset. That needs a reference the
  servo can read, and the generative regime has none the policy sees: in training the world still plays a clip (the
  one whose chunk is X_1), but at deployment with m = 0 there is no clip at all. So the servo's targets must not
  depend on a reference. The papers' actions do not: DynaFlow's are residuals on a fixed nominal pose, DynaFlow+'s
  are PD targets. Three forms:
    (i) offsets on the world's reference, as now: training works; unconditional deployment has nothing to add the
        offsets to - REJECTED for the generative regime.
    (ii) offsets on the CHARACTER's OWN current pose (a residual on where it stands): defined in every mode, smooth,
        the filter's blend unchanged. The pose command's range question (B636) does not arise.
    (iii) the pose command (`rbt.PoseCommandRange`, the student's form, -1 to 1 in each joint's captured range):
        defined in every mode, already plumbed for the lane and its judge.
  PICKED: (iii), the student's pose command - it exists, it has a backward at its filter, and it is the form the
  current plan's student was always to end in. Its adjoint through `decisionBackward` is the one gap: N1d refused
  "a pose command" by name (nablamimic's journal, Dec 9). DF2 writes it. (ii) is the fallback if the pose
  command's clamps cut the gradient too often (measured in DF2's probe).
  (Dec 17, night.) THE CHUNK LEARNER COMMANDED BY POSE: the recipe's `dynaflow.command` (`track.CommandForm`, the
  tracker's by default) commands the run's fleet and the judge's; the learner's refusal of a pose-commanded fleet is
  lifted (DF2's adjoint walks it back), and an episode - the learner's first, or one begun again - begins from the
  action the fleet began it with (`Fleet.startEpisodeAt`): the start pose's command, not zero, which is the middle of
  every joint's range (in the check, a restart from zero took the window's T from 3.22 to 1.27).

5.4 THE WINDOW. N4a's window, cut into chunks. Each character draws ONE t (U(0, 1)) and one X_0 per chunk for the
  whole window (the paper's shared t), and its mask for the window. Windows continue from the last window's end; an
  episode ends at the judge's fall rule, at a clip's end or at the episode cap, and restarts from SuperMimic's
  bins, as now. A window is n chunks (n = 4 at H = 3, 12 decisions to start).
  (Dec 17, from DF0 - to weigh at DF4.) A window at a low t without keypoints plays the posterior MEAN of the
  motions; carried on, the windows after it are recoveries of large cost, and the critic's targets grow heavy
  tails. The toy needed a deviation end beside its take's end (15 cm) before its critic stopped hurting. The
  judge's fall rule may already be that end for Geno; if G0's runs show the critic's slope noisy, a deviation end
  (the root half a metre off its reference, tracking RL's usual) is the first remedy.

5.5 THE OBJECTIVE. Per decision k of a piece: T_k = beta - l_k, l_k = || x-hat_k - x_ref_k ||^2_W / |X| + l_aux_k;
  the piece's objective as N4a's - T_k discounted from the piece's first decision, weighted by survival - with the
  critic's V at the window's end in place of `aliveValue` (`EndValues`). beta: the value that makes a tracked
  decision earn what SuperMimic's total earns it today (about 4.5 of 5), so the survival's price is unchanged; set
  once from the first hour's l_k.
  l_aux: the bodies' world positions' squared error (weight 1 to start; this is what G-MPJPE measures), the servo's
  torques squared (a hundredth), the feet's speed while in contact squared (the toes' slip, as the flow's measures
  define contact), the chunk's choice rate squared (between consecutive decisions, and across a chunk's seam).
  Their gradients: the bodies' through B5 (built); the torques' through `servoTorquesBackward` (built); the feet's
  through the bodies' states (built); the rate's on the choices directly. (Dec 17, built - the journal's DF4 aux
  entry.) Starting weights: the world positions 1, the slip 0.1, the rate 0.1 on a MEAN over the action's numbers -
  SuperMimic's own rate is 0.1 x 1/30 s on their sum over 75, the same order. The torques wait: their value is the
  servo's at every physics step, their gradient a cotangent at every step inside `decisionBackward`. SuperMimic's
  total is kept in the judge and enters no loss (D5). THE TARGET IS A PARAMETER (F3, D11): x_ref_k comes from the
  reference's chunk X_1 by default, from any chunk given in its place otherwise - the shortcut's bootstrapped
  target (11.2a, DF13).

5.6 THE GRADIENT AND THE UPDATE. `Window.backward` walks each piece back as now. Each chunk's H choices get their
  gradient; per-sample clip at 3 medians, at each decision; PODS targets from the policy alone, the step's root mean
  square `target_step` (0.08 raw, N4a's); the regression's rows are [the chunk's input row (X_t, t, condition,
  state, action before) -> the chunk's H targets], 8 steps a round, in the choice's own space if the twelfth night's
  ablation 09 says it helps. The policy's slow average is what is judged.

5.7 THE CRITIC. V(state, X_1 clean, every keypoint on, t = 1) - the policy's condition with the noise gone - a
  256-128 normed SiLU network on the kit (∇Mimic's size, nablamimic's D6) with its own Adam, fit by TD(lambda) on
  `pieceValueTargets` after each round's walk (lambda 0.95, the objective's discount 0.983). Its value and input
  gradient at each piece still alive at the window's end feed `EndValues`; the input gradient reaches the joints by
  `supertrackConditionBackward` (the X_1 part is the reference's own, held still, as the goal is). One critic,
  whichever t the window drew: the value of a state under the policy is a property of the state and the reference -
  the paper's V(s, S_ref).
  (Dec 17, from DF0.) ITS VALUE BOUNDED ON THE SIDE THE POLICY PUSHES. The policy improves THROUGH V, so wherever
  the fit leaves V better than any motion can earn, the policy finds it: a hole, not a motion. The toy's costs are
  never negative and its V went below 0 - the mean lambda-return went negative twice, and tracking stalled at 4-9 cm
  until a softplus floored V at 0. Geno's mirror image: T_k = beta - l_k is maximised and survival can earn at
  most beta / (1 - gamma), so V = beta / (1 - gamma) - softplus(network).
  (Dec 17, DF5 BUILT - `robot_critic.zig`.) THREE CHANGES FROM THE TEXT ABOVE, each for a reason found in the
  building. (1) ON THE HOST, NOT THE KIT: zimrnum's `Mlp` (normed SiLU), its own Adam - the window, its targets and
  the road to the joints are host code, so the critic beside them costs no device round trip inside a round's walk,
  and its ceiling needs no new kernel. Behind three calls (`values`, `valuesAndGradients`, `fit`) that a kit version
  can fill for the device's learner (N4, DF11). (2) THE NETWORK READS THE SHORTFALL: V = ceiling x (1 -
  softplus(network)), the ceiling beta / (1 - gamma) - the share of the most a state could earn that it falls short
  of, a number of order one whatever beta is; in V's own units (Geno: a ceiling of 294) a fresh network spends its
  first thousands of steps reaching the targets' scale. (3) A FRESH CRITIC IS THE WINDOW's CONSTANT: its head's
  weights start at zero and, before its first round, its bias is set so that V is `Window.aliveValue` everywhere -
  the first window walks back exactly as with no critic. Left at the network's own start, V was 90 where the
  constant was 286 on Geno's test, and TD climbed 5 a round toward the truth: dozens of rounds in which a fall would
  cost a third of what it should.
  (Dec 17, night - the chunk learner's critic.) IT READS N4a's CONDITION, today's goal and the state, not the chunk's
  row at t = 1: DF5's road from V to the joints (`supertrackConditionBackward`) is checked, and the chunk's X_1 and
  sites are seen from the character - its root the viewer of their root slots and the heading frame - so V's
  gradient through them would be a new adjoint. Today's goal is X_1's first block; the blocks past it and the sites
  ahead are a later widening, measured if DF9 finds the critic short-sighted. Its ceiling: beta / (1 - gamma), the
  most a decision earns (T = beta - l, l never negative).

5.8 THE SAMPLER - THE THREE MODES. One function (F4, D11), `DynaFlowSampler.chunk(state, start, times, jumps,
  played, condition)` - the start (noise, the reference, or the last chunk shifted), a flow time per decision, the
  jumps (K equal steps, or one jump of a given size), the decisions played (H by default) - keeping the last
  X1-hat for warm starts and surprise (DF14). Section 5's three modes are three of its settings:
  TRACKING   t0 = 0.99, X_t0 = 0.99 X_1 + 0.01 X_0, K = 1: one policy call, the chunk played. No forward model.
  GENERATION t0 = 0, X_0 ~ N(0, I), K Euler steps (K = 5 by default) at t_i = i / K: the policy's chunk rolled on a
             saved copy of the character (`rbt.State.save`; the filter's state and the warm start with it, N0), its
             X1-hat read, the copy restored, X <- X + (1 / K) (X1-hat - X) / (1 - t_i); the LAST step's chunk is
             the one played. The condition says what is wanted (m = 0: nothing).
  THE NOISE ALONG A MOTION (B718): a fresh X_0 a chunk by default; an option drifts it slowly, chunk to chunk,
             so a gait chosen is a gait kept - measured in G2's coverage and the lab, not assumed.

5.9 THE MEASURES - beside the judge, never instead of it.
  * The paper's failure rule (root height or tilt more than 0.35 m or 60 degrees from the reference) as a second
    success column, so our numbers read beside the paper's;
  * MPJPE (root-relative, mm) and G-MPJPE (world, mm) over the 24 bodies, beside BlinkMimic's quality;
  * MPKPE and G-MPKPE over the conditioned sites (pelvis-relative MPKPE undefined at 1 point, as the paper);
  * coverage and density (Naeem et al. 2020): the generated poses' 12 bodies in the heading frame against the takes',
    k = 5 nearest neighbours - a generic statistic, so in zimrnum (5.11), brute force over subsamples of 10,000;
  * the push probe at 3 m/s on the pelvis at 4 s, from standing, generation on.

5.10 THE LAB AND THE PAGE. geno_lab gains the policy's three modes: TRACK a clip; GENERATE with handles on the six
  sites (drag a hand, the pelvis; each site on or off - the VR teleoperation's analogue); GENERATE FREE with a
  re-draw of the noise; a push by hand as now. The page's sampler is 5.8's, on the CPU twin of the page's own
  physics (one Geno). K and t0 as sliders.

5.11 WHERE EACH PIECE LIVES (one definition a rule; zimrnum never imports zimrrl)
  zimrnum   the x-prediction flow's arithmetic - X_t, u from X1-hat, an Euler step - as pure functions (the kit's
            `flow_path_points` and `flow_time_features` are the GPU half and already exist); coverage and density
  zimrrl    a TOY DynaFlow+ on its own environment (R01): a double integrator whose takes are two ways round an
            obstacle, F differentiated by zimrnum's `Graph` - the reference the robot's learner is checked against
            (DF0); the lambda-return over pieces and the per-sample clip move here if a second reader appears
  robot_dynaflow.zig (new)   the chunk's space (5.1), the condition (5.2), the window's draws (5.4), the objective's
            terms and their gradients (5.5), the sampler (5.8), the measures' robot half (5.9) - pure functions of the
            fleet's values, called by the learner, the judge and the lab. Below the resident (which calls it), so it
            does not import it; its Geno tests, which hold it against the resident's goal, are robot_dynaflow_tests.zig
            (DF1)
  robot_track_gradient / the resident / the kit   the chunked window, the critic, the regression rows - where N4a's are
  geno_trainer, geno_lab, robot-mocap tutorial    recipes, the page, a chapter (11.19)

5.12 THE FIVE FIRST-CLASS CITIZENS. The action filter: every decision of a chunk passes through it, differentiated
  through as N1d does. Stiffness as action: in every chunk's choice. SuperMimic's start bins: every restart, as now.
  Planning: none beside this learner (N4a's teacher already refuses planners); the sampler's look-ahead is not a
  planner - it chooses nothing, it evaluates the flow. The skip model: parked, untouched.

5.13 BESIDE ANOTHER AGENT, AND THE MERGE (D1). The current plan may move in another session while this one is built,
  on the same files. So:
  * NEW CODE IN NEW FILES: robot_dynaflow.zig (5.11) holds every piece this plan owns, and its tests; zimrrl's toy
    (DF0) and zimrnum's flow arithmetic and coverage are additions at the end of their layers.
  * A SHARED FILE IS TOUCHED BY ADDITION, BEHIND THIS PLAN's OWN SWITCH: robot_track.zig (the pose command's adjoint,
    DF2, beside `decisionBackward`), robot_track_gradient.zig (the chunked window, beside `Window`), the resident (one
    option struct, `DynaFlow`, beside `SimulatorGradient`), the kit (a chunk's rows), geno_trainer (a learner's
    name), geno_lab (a mode). With the switch off, nothing a night runs moves: every dry run's digits stay the same,
    as DF4's check, and the other session's work cannot be changed by this plan's.
  * NO RENAME, NO MOVE, NO REFORMAT of the shared files' existing code: those are where merges conflict.
  * ONE THING BOTH PLANS NEED, BUILT ONCE: the critic's network (nablamimic's D6, step 1; this plan's D8). Before DF5
    the journal of nablamimic_plan.md is read: if the other session built it, DF5 uses it; if not, DF5 builds it there,
    to that plan's D6, and says so in both journals. (Dec 17: not built there - main unchanged since 583fb52 - so
    built here, `robot_critic.zig`, and written in both journals.)
  * THE MERGE: this plan's gates say what moves into the current plan - its policy as the student if G1 to G3 pass,
    its sampler as the lab's - and what stays a branch if they fail. A merge is its own step, asked for by Simon.

## 6. The stages, each ending in a check that can come out red

  DF0 THE TOY, IN ZIMRRL. A double integrator on the plane, its "takes" two ways round a disc (left, right), 2 s
      each; DynaFlow+'s whole loop on zimrnum's `Graph`: chunks of 4, the squared reconstruction, the lambda-return
      with a small critic, continuation - and, tweaked Dec 17 (the journal says why): termination (the paper's
      resets; a slot 15 cm off its take restarts), the critic's value floored at 0, the slow average sampled.
      CHECK: at t0 = 0.99 it tracks either way (error under 2 cm); from noise with K = 5 both ways appear - each
      FOLLOWED, within 5 cm of its take on average over the take, by at least 30% of 200 samples; with K = 1 one
      blurred way through the middle (the mean - shown red against the disc). Trained in blocks of 2,000 steps,
      stopped at the first measurement that passes, within 24,000. MUTATIONS (run Dec 17): the squared term swapped
      for 1 - exp(-error) - GREEN at that width, the plan's claim refuted (the way is chosen in the first chunk,
      while the ways are within the kernel's quadratic reach); at DeepMimic's end-effector width, exp(-40 error),
      RED - by collapse, not by shares. The velocity's (1 - t) dropped - GREEN here (fewer follow at equal training,
      54/63 against 68/84 at 10,000 steps, but it passes by 16,000), RED in the sampler's fast check and zimrnum's,
      to the bit.
  DF0b THE IDEAS ON THE TOY (11.4, D11) - BUILT AND READ Dec 17 (the journal has the numbers). R11 grew the ramp
      (`ramp_share`, F1), the shortcut's rows (`shortcut_rows`, F2 and F3) and the sampler's rolling modes (F4: a warm
      start from the last chunk moved on and noised back, E decisions played, the surprise). CHECKS, each on seeds
      2612, 7 and 1234: THE SHORTCUT GREEN - one jump from noise follows each way in at least 60 of 200 motions, DF0's
      checks green beside it, by 25,000 steps - once its rows start where the sampler calls (first red: never past 29
      a way); THE ROLLING SAMPLER GREEN - warm-started (3 steps from 0.7, the ramp trained), a quarter or less of the
      switches of fresh noise at the same calls, and more motions follow a way; its first form, ONE warm step, RED.
      SURPRISE: the detector green to the bit (a fast test); the trigger RED (a call from fresh noise after a push
      recovers no more). THE DRAWS, read: logit-normal starves tracking.
  DF1 THE CHUNK's SPACE ON GENO (robot_dynaflow.zig). X_1 from the clock, X1-hat from the simulated states, the squared
      term and its gradient to the bodies, then the joints (B5). CHECK: X_1's first block equals today's goal to the
      bit; the term's gradient against central differences on Geno on the dance (D6's test form, 5e-3); a mutation
      (the root target's block dropped from the gradient) red. BUILT Dec 17 (night): robot_dynaflow.zig - `BlockRule`
      and `BlockScratch` (the resident's `FeatureRule` and `FeatureScratch` by their fields: this file is below the
      resident), `SpaceWeights` (a weight per kind of number), `targetBlock` (X_1's block j), `rolledBlock`
      (X1-hat's), `squaredTerm`, `rolledBlockBackward` and `squaredTermOfState` (the term and its gradient in the
      joints, in the slot N4a's tracking reward fills). Its tests in robot_dynaflow_tests.zig (above the resident).
      CHECKS GREEN: X_1's first block IS the policy's goal and X1-hat's features its state, to the bit; the term's
      gradient against differences, 1.9e-4 of the slope (bar 1e-3, the condition test's - tighter than 5e-3); the
      viewer turned 0.7 rad and shifted half a metre - the term unchanged in f32. MUTATED: the root target's block
      dropped from the gradient - red (2.5e-2).
  DF2 THE POSE COMMAND's ADJOINT (5.3a). `decisionBackward` taught the pose command: its range map and its ramp
      (`poseRampShare`) backwards. CHECK: N1d's decision test with pose commands, against differences, 5e-3; a
      probe on a trained student's states of how often a clamp holds a lane. BUILT Dec 17 (night): the map's backward
      `rbt.poseCommandTargetsBackward` beside its forward, and the probe's count `rbt.poseCommandHeldNumbers`; in the
      fleet, `commandTargets`, `commandTargetsBackward` and `jointsShareAt` beside the tracker's, and
      `decisionBackward` edited in four places (its refusal of the pose command lifted; the targets' call and the
      filter's share in the fleet's form; its doc) - the tracker's path is the same code. CHECK GREEN: N1d's form,
      commanded by pose at three physics steps (shares a third, a half, the rest), one boxed lane asked past its range
      - its cotangent zero, the one held number at every step; the record replays to the bit; the choice, the action
      before and the filter's state against differences within 1.1e-4 of the largest (bar 5e-3). MUTATED: the ramp's
      share a step late - red; the range's half width dropped - red. The probe ON A TRAINED STUDENT's commands waits
      for a trained one: DF4's learner reports the count each round (its applied commands, every physics step).
  DF3 THE CHUNK POLICY ON THE KIT. The policy's rows widened (5.3), its output a chunk; acting a chunk over H decisions
      through the filter; the slow average and the file format carried. CHECK on the twin: with H = 1 and t = 1 it
      acts as today's policy fed the same numbers (the goal in X's place) to the bit; a chunk of H acts as H
      decisions given the same choices. THE ROW's HOST HALF BUILT Dec 17 (night), robot_dynaflow.zig: `ChunkLayout`
      (where each part lies - 1,716 numbers at H = 3), `targetChunk` (X_1 whole), `flowPointInto` (X_t, a time a
      block), `flowTimesInto` (F1, F2), `chunkRowInto`, and the window's draws `WindowDraw` (t, the mask, a noise a
      chunk; counter-based). CHECK GREEN, this stage's first check on the host: at H = 1 and t = 1 the row's X_t is
      today's goal and its state today's state, to the bit, its action before the filter's state; blocks at times 0,
      1/2 and 1 the noise, their mean and X_1, each to the bit; the noise's moments and correlations within four
      deviations. MUTATED: every block at the first block's time - red. THE KIT's HALF BUILT Dec 17 (night),
      robot_dynaflow_learner.zig: `ChunkPolicy`, a `kit_mlp.KitMlp` whose rows are the chunk's and whose output is
      the chunk's H choices (5.11's widening, in a file of its own - the journal says why), acted by the host from a
      mirror of its weights, with the slow average beside it. CHECK GREEN on the kit's CPU twin: the host's forward
      against the kit's own, to the bit, before and after a regression step; the mirror the kit's after it, the
      average a tenth of the way. MUTATED: the hidden layers' bias dropped from the host's sum - red. The row's action
      before is now the caller's: the action given at the decision before (the filter's state at the decision's
      rate), not the physics-rate filter's. Left for DF8: the file format, and H = 1's equality with today's policy
      fed the same numbers (the resident's goal in X's place) - the first needs the learner in geno_trainer, the
      second an H = 1 run beside N4a's.
  DF4 THE WINDOW AND THE OBJECTIVE. Chunks, t and noise and masks drawn per character per window, beta - l_k with
      l_aux, survival, every chunk's gradient (D6), clip, PODS targets, the regression's chunk rows. CHECK: the
      window's objective's slope in random directions of every choice against its gradient on Geno (N4a's survival
      test, its form); each aux term alone against differences; mutations: the shared t unshared, a chunk's seam
      rate dropped, the survival weight dropped - each red on its line. THE OBJECTIVE's HOOK BUILT Dec 17 (night):
      `track.StepRecording.tracking_measure` (a `track.DecisionMeasure`, null by default) - the fleet's step measures
      a learner's own term where it measures SuperMimic's tracking, at the decision's end before any restart - and
      `robot_dynaflow.ChunkTerms`, T = beta - l against each character's chunk at its own place (a restart starts a
      fresh chunk). CHECK GREEN on Geno in flight: each row beta - l to the bit; the window's walk back against
      differences of the objective rolled again through the step, 5e-4 of the slope (bar 5e-3). MUTATED: the term's
      gradient not negated - red. THE CHUNKED LEARNER BUILT Dec 17 (night), robot_dynaflow_learner.zig: `Learner`,
      one round a window - acted in chunks (every character begins one at the window's start and after a restart),
      walked back by N4a's window, regressed onto PODS's targets, a decision its chunk did not play labelled with the
      policy's own output. CHECK GREEN on Geno (two characters, H = 3, two chunks): every decision played by one
      chunk, the window's kept choice that chunk's output at its place, to the bit; each played label the window's
      target; the policy regressed nearer its labels over every chunk (0.0768 to 0.0354). MUTATED: the place pinned
      at the chunk's first - red. THE AUX TERMS BUILT Dec 17 (night), three of the four (5.5): the world positions
      and the feet's slip in l, back to the joints in the squared term's own sweep (`auxTermsOfState`); the choice's
      rate in T, its gradient the choices' own, added after the walk back at each decision's survival and discount
      (`ChunkTerms.addRateGradients`, reading the window's new `tracking_weights`). CHECK GREEN on Geno: each state
      term alone against differences (the world positions 4.1e-4 of the slope, the slip 5.3e-4; bar 1e-3); the
      window's objective with survival - N4a's form, two chunks lifted 0.29 m, a choice before the window, every aux
      term on - against differences, 0.16827 against 0.16772 and -0.12500 against -0.12500 (bar 5e-3 of the larger);
      a character's chunks at the window's one t. MUTATED, each red on its line: the slip's gradient with the vertical
      speed; the rate's gradient without its survival weight (0.21956); a chunk's seam rate dropped (0.17342 against
      0.16910); a t drawn per chunk. Left: the torques (a cotangent at every physics step, in `decisionBackward`, the
      shared core) and the critic's end values (`EndValues`: null here).
  DF5 THE CRITIC (D8; nablamimic's D6 step 1 with it). The network, its TD(lambda) fit, `EndValues` fed. CHECK
      (D6's step 4 list): the fit reaches its targets on a fixed window; V's input gradient against differences;
      the window's objective with V, its slope against its gradient. BUILT Dec 17 (night), OFF BY DEFAULT
      (`SimulatorGradient.critic`; the journal has the numbers): `robot_critic.zig` (the critic, 5.7's three changes)
      and N4a's learner reading it (`SimulatorCritic`, `criticEndValues`, `fitCritic`). CHECKS GREEN: the fit reaches
      a known value function to a tenth of its variance; V's input gradient against differences; on Geno, a round
      with the critic - the first round's ends at the window's constant, each end's condition the policy's own, and
      the end value's gradient in the joints against differences (a hundredth; 4.0e-4 read). The window's objective
      with a value at its end was checked when `EndValues` was built (nablamimic, Dec 9: `LinearEndValue`); what is
      new is the road from the critic to `EndValues`, which the last check walks. Each check's mutation red on its
      own line. THE CHUNK LEARNER's END VALUED BY IT (Dec 17, night; `robot_dynaflow_learner.Options.critic`, on
      with the recipe's `simulator_gradient.critic`): the window keeps N4a's condition at each decision, the ends
      valued and fit as the resident's (`criticEndValues`, `fitCritic` - twins on the chunk learner's fleet, the
      resident's own untouched). CHECKED: two rounds, each window walked back with the critic's ends and again with
      the constant - fresh, every end the constant and the targets the same to the bit; fit once, its own values
      (261.49 against 261.56) and the targets 1.1e-2 apart. MUTATED, red: the walk given the constant regardless.
  DF6 THE CONDITION. The six sites from the clock by forward kinematics, the heading frame, the masks' draws. CHECK:
      by hand on a posed Geno; a masked site's numbers are zero and its mask bit is; the empty set's share in 10,000
      draws within its binomial bounds. BUILT Dec 17 (night), robot_dynaflow.zig: `ConditionSites` (by Geno's names),
      `headingFrame`, `conditionInto` (the times ahead a list, F5: [4]), `MaskDraw` (keep 0.5, a tenth giving none;
      counter-based on `zn.Rng`, so the device can draw the same masks). CHECKS GREEN: each site's height, distance
      across the floor and speed against the world's, by hand - 3.7e-9 at worst; the left hand dropped - its numbers
      and bit zero; the share giving none 0.1137 against 0.1141 (four deviations 0.013), each site's within its bound.
  DF7 THE SAMPLER AND THE MEASURES. 5.8 and 5.9. CHECK: the look-ahead leaves the character to the bit (save,
      roll, restore, step = step without the look-ahead); K = 1 at t0 = 0.99 is the acting path; coverage and
      density on two hand-made pose sets with known answers; MPJPE by hand. BUILT Dec 17 (night): the look-ahead on
      a COPY of the character (`track.CharacterApart`, robot_track.zig by addition) rather than on the character
      saved and restored - nothing to restore; `robot_dynaflow_learner.ChunkSampler` (5.8's one function: t0 and K
      its settings; X1-hat kept); `robot_dynaflow.PoseErrors` (MPJPE, G-MPJPE, and over the sites MPKPE, G-MPKPE);
      `zn.coverageDensity`. CHECKS GREEN: the copy is the character to the bit after each of three decisions of the
      fleet's own step, and leaves the character, its filter and its clock as they were (it moved 0.106); one step
      from t0 = 0.99 is the policy on the learner's row at t = 0.99, to the bit; five from the noise take four
      look-aheads; coverage and density on a line of ten points against two sets counted by hand (2 and 0.4; 1 and
      1), in one dimension and two; MPJPE 250 mm and G-MPJPE 1059.017 mm by hand, and over one site. MUTATED, each
      red: the copy's clock carried once a decision; a sample on a ball's edge counted inside; the reference's root
      not subtracted. Left: the paper's failure rule as a second success column, and the push probe - the judge's.
  DF8 THE HOUR (G1). The lt10 recipe's fleet and minute, in THIS CONTAINER (D13) - first a ten-minute probe of the
      learner's pace here (its regression on lavapipe), DF8 waiting for the laptop if it is too slow; then N4a's
      control run again here on the same seeds; then three rungs, each to G1's bar in decisions, that each change
      one thing: (1) N4a's learner with the pose command as its action and nothing else changed - what the action's
      form costs the tracker; (2) the DynaFlow+ learner at H = 1 - what the noised goal, t and the keypoints cost;
      (3) H = 3 - what the chunk costs. Each judged at t0 = 0.99. GATE G1 on rung (3).
      THE PROBE RUN AND THE JUDGE's ACTOR BUILT Dec 17, night: the pace useful (12.4: about 1,170 decisions a
      second, G1's bar some 50 minutes of training here); N4a's control run begun; `ChunkActor` - the chunk
      policy as a `track.Actor`, so the judge every policy gets judges it (`ChunkActor.judge`), the sampler now
      on any fleet of the model. CHECKED: on the judge's own fleet, two characters, the first action, the
      chunk's seam and an episode begun again, each the sampler's chunk through the filter to the bit; a whole
      judgement from two starts. MUTATED, red: the fresh episode's reset dropped.
      THE TRAINER's MODE BUILT Dec 17, night (robot_dynaflow_trainer.zig): a SuperTrack recipe's `dynaflow`
      switch trains the chunk learner on the run's own fleet - its clips, characters, task, restarts and threads
      made as SuperTrack's - every number the two learners share read from the recipe as N4a reads it
      (`Shared`: the policy's width, rate and average, sigma, the filter, the discount, the clip, PODS's step,
      the regression's steps, the root target, the seed), its window N4a's 32 decisions rounded up to whole
      chunks (33 at H = 3; D4's 4 chunks an ablation); judged as N4a is - each clip from a start every second and
      whole from frame 1, N4a's task, its lines and judge.csv in N4a's form, SuperMimic's success read from that
      file by N4a's rule - the chunk policy's slow average acting through `ChunkActor` at t0 = 0.99 on a fleet
      deciding as it trained. CHECKED by hand: a recipe's numbers reach the learner in N4a's places. RUNG (1)
      WAITS: N4a's teacher and the chunk learner both refuse a fleet commanded by pose (their asserts), though
      DF2's adjoint is in `decisionBackward` - lifting them, with a recipe field for the fleet's command, is rung
      (1)'s work; until then rungs (2) and (3) run as trackers, beside the control directly. (Dec 17, night: the
      chunk learner's half done - 5.3a's note; N4a's teacher's assert, in the resident, still stands.) Known differences
      beside the learner: the chunk policy is regressed by the kit's Adam alone (N4a's has Muon and its clips);
      its average follows once a round, without N4a's warm-up. (Dec 17, night: the first gone - the chunk policy now
      steps by N4a's optimiser, its numbers the recipe's; the journal's entry. The warm-up stays.) ITS DRY RUN found
      a readback only the twin had:
      `KitMlp.trainStep` reads its loss with `readLatest`, empty on a device until an earlier submission's copy
      lands - NoReadback at the first round on lavapipe, which the twin's tests never see. The regression now
      asks for its loss, and at the round's last step its weights, by request, and waits (`requestRange`).
  DF9 THE NIGHT (G2, G3, G4). From scratch on the minute, 8 hours: the run, and its ablations at equal rounds -
      no value tail, no continuation, the first chunk alone (the paper's), the update straight through the network
      (the paper's), H = 5. Read: generation from standing, the push at 3 m/s, the sparse points. GATES G2 to G4.
  DF10 THE LAB AND THE PAGE (5.10). CHECK: the lab's sampler and the judge's give the same chunk for the same
      inputs, to the bit; Simon drives it.
      (Dec 21: made concrete for the phone in robotgpu_plan.md 4.9 - the policy in a page, pushed.)
  DF11 THE DEVICE (after N3). The window rolled and walked back on the device, the critic and the regression already
      there. CHECK: device against twin, as every kernel. Then G5: the 14 takes, 1,024 characters, one held out.
  DF12 THE TUTORIAL. robot-mocap 11.19, "One policy that tracks and generates": the two regimes, the squared error's
      reason (2.4), the chunk, the window, the sampler's three modes, with the folds `doc_folds` checks.
  DF13 ONE STEP ON GENO (after G2; 11.2a). The trained policy fine-tuned with d drawn, the shortcut's target through
      F3, the sampler's one jump; the shortcut's rows started at every chunk's start of the windows, where the sampler
      calls, and its term's weight measured (DF0b: 3 to the return's 1; at 1 the jump hovered at the bar). CHECK:
      coverage at one jump at least 0.8 times the K = 5 sampler's, never below the one-step mean's; G2's push test
      passed again; the physics a chunk counted (a fifth of K = 5's).
  DF14 THE ROLLING SAMPLER (after G2; 11.2c, h, i). E < H decisions played a call, warm starts of a few steps (DF0b:
      one step fails), the ramp trained; the surprise a measure - a trigger only once recovery is trained (DF0b).
      CHECK: over 200 generated rollouts, the mode switches at seams counted against fresh noise each chunk (fewer,
      or the stage is dropped); a push's recovery as G2's; in the lab, Simon's eye.

## 7. Cost and room

  ON THE CPU FLEET (DF8, DF9): the window's forward and backward are N4a's, per decision; the chunk changes the
  number of policy calls (a third at H = 3) and widens the rows (about 1,716 inputs against 858: the policy's first
  layer about 1.17 million weights against 0.58). The look-ahead is not in training. N4a's hour ran about 3,000
  decisions a second, and its success came at round 288 - 2.36 million decisions: G1's bar (1.5 x 288 rounds) is
  3.54 million. Here (12.4) the same recipe runs about 1,170 decisions a second: the bar is some 50 minutes of
  acting and walking back, its judgements beside.
  THE CRITIC: 256-128 over 1,700 inputs - small; its fit after each round's walk, on the kit.
  ON A PAGE: one Geno, K = 5: 4 look-aheads of 3 decisions, 24 physics steps a chunk on top of the chunk's own 6 -
  five times the physics of tracking, for one character.
  ON THE DEVICE (G5): N3's record (330 floats a step) and the room's 94% (robotgpu_plan.md 2.11) are the binding
  numbers; the chunk's rows are the same order as today's.

## 8. Decisions - asked one at a time, recommendation first

  D1 WHERE THIS PLAN STANDS - DECIDED (Simon, Dec 17: "Own plan. Another agent might continue working on the main robot
     plan. But eventually we will merge all plans together."): a plan of its own, worked beside the current one,
     possibly at the same time by another agent; built to merge (5.13). G0 gates the night's runs (DF9 on, D13), not the
     building (DF0 to DF7) nor DF8's hours. What a merge would do, if G1 to G3 pass: its policy becomes the current
     plan's STUDENT (Tracks S and N), and Tracks K and H leave the critical path - B710 to B719's ladder in one step.
     Not chosen: replacing Tracks K, H and S now; a one-hour probe first with the plan decided after.
  D2 THE DIFFERENTIABLE DYNAMICS (4.1) - DECIDED (Simon, Dec 17: "Exact adjoint"): the simulator's exact adjoint,
     N4a's on the CPU fleet first, the device's once N3 exists. Not chosen: the world model's gradient; both behind
     nablamimic's switch. If G0 says the exact gradient does not scale, the question comes back to Simon.
  D3 THE FLOW's SPACE AND THE ACTION's FORM (4.2, 5.3a) - DECIDED (Simon, Dec 17: "Goal features + pose cmd"):
     X is the tracker's goal for each decision of the chunk (387 local features and the root target's 9 slots,
     normalised); the action is the student's pose command, its adjoint written in DF2. Not chosen: offsets on the
     character's own pose (kept as DF2's fallback if the clamps cut the gradient too often - which would come back
     to Simon); generalised coordinates.
  D4 THE CHUNK AND THE WINDOW (4.3) - DECIDED (Simon, Dec 17: "H=3, n=4, revisable"): H = 3 decisions (0.1 s),
     n = 4 chunks (12 decisions, 0.4 s) - the paper's times; n revised once the twelfth night's window ablations
     (16 and 64 against 32) are read. H = 1 stays DF8's middle rung; H = 5 stays DF9's ablation. Not chosen as the
     design: H = 5; H = 1 only.
  D5 THE OBJECTIVE (4.4) - DECIDED (Simon, Dec 17: "Squared + aux, in survival"): each decision earns beta - l_k,
     l_k the squared error in X's normalised space plus the paper's aux (the bodies' world positions squared, the
     torques, the feet's slip in contact, the action's rate), inside N4a's survival objective with its soft
     termination (5.5). SuperMimic's total stays the judge's measure and enters no loss. Not chosen: SuperMimic's
     total as the objective; the squared error with SuperMimic's total as an aux term.
  D6 WHICH CHOICES LEARN (4.5) - DECIDED (Simon, Dec 17: "Every chunk"): every chunk of the window learns, each
     from its open-loop gradient to the window's end and the critic's value there (N4a's form); the paper's first
     chunk alone is DF9's ablation line. Not chosen: the first chunk only; sliding windows.
  D7 THE UPDATE (4.6) - DECIDED (Simon, Dec 17: "PODS targets"): N4a's per-sample clip, PODS's targets from the
     policy alone, the regression on the chunk's rows (5.6); the gradient straight into the network is DF9's
     ablation line. Not chosen as the design: the straight gradient.
  D8 THE CRITIC (4.7, and nablamimic's D6 step 1) - DECIDED (Simon, Dec 17: "Policy's condition, t=1"; asked as
     settling nablamimic's D6 step 1 too, so one critic serves both plans): V(state, the clean reference chunk,
     every keypoint on), 256-128 normed SiLU on the kit, its own Adam, TD(lambda = 0.95) on `pieceValueTargets`, its
     input gradient to the joints by `supertrackConditionBackward` (5.7). For N4a's learner (H = 1, no keypoints)
     the same network reads the goal as it is today. Not chosen: the kit's XMimic critic with host-made inputs;
     no critic (kept as DF9's "no value tail" line). BUILT Dec 17 (DF5) with its arithmetic on the host, not the
     kit - 5.7 says why; a kit version fills the same three calls when the device's learner needs it.
  D9 THE NETWORK (4.8) - DECIDED (Simon, Dec 17: "Kit policy, widened"): today's kit policy (2 x 680, Muon, the
     slow average 0.995), its input widened to about 1,700 numbers and its output to a chunk (225); the skip
     network is the step up if G1 shows the two regimes competing for capacity - asked again then. Not chosen: the
     skip network from the start; a DiT.
  D10 THE SAMPLER's FORWARD MODEL (4.9) - DECIDED (Simon, Dec 17: "True physics on a copy"): each Euler step's
     chunk rolled on a saved copy of the character (`rbt.State.save` and `restore`, the filter's state and the warm
     start with it; `copy_world_state` on the device), K = 5 by default (5.8). Not chosen: the world model; one
     Euler step only (kept as the sampler's K = 1 setting, the conditional mean, and G2's comparison).
  D11 THE IDEAS AFTER DYNAFLOW+ (section 11) - DECIDED (Simon, Dec 17: "Foundations now"): the foundations F1 to
     F6 in the first Geno code (5.2, 5.3, 5.5, 5.8, 4.11), all off or equal at their defaults; the YES ideas tried on
     the toy first (DF0b); their Geno stages (DF13, DF14) after G2. Not chosen: the ideas noted only, section 5 as
     v1 wrote it (each idea would later cost a new file format and a policy retrained from nothing); the shortcut
     in the design from the start (untried even on the toy, and a second unknown beside G1's).
  D12 THE ORDER, AND WHO BUILDS N3 (12.3) - DECIDED (Simon, Dec 17: "DynaFlow+ to G1, N3 beside"): 12.3's phases -
     the toy, the critic and DF2; DynaFlow+ on the CPU fleet to G1; N3 and N4 written in this session while its
     runs go, checked on lavapipe; the GPU's parts when the GPU is back. Before N3's first line, nablamimic_plan.md's
     journal says this session builds N3 and N4, so another session does not. Not chosen: N3 first (no evidence of
     anything until the GPU is back); DynaFlow+ only here, N3 left to the main plan's session.
  D13 RUNS IN THIS CONTAINER BEFORE G0 (12.4) - DECIDED (Simon, Dec 17: "Run DF8 here"): G0 gates DF9 and after;
     DF8's rungs run here, G1 counted in decisions, N4a's control run again here - after a ten-minute probe of the
     pace (RUN Dec 17: about 1,170 decisions a second, useful - 12.4). Not chosen: DF8 waiting for the twelfth
     night's reading; DF8 on the laptop only.
  Decided in the design unless Simon objects (listed back with the rest): the six sites at 4 decisions ahead and
  their drops (4.10); t ~ U(0, 1) and t0 = 0.99 (4.11); N4a's exploration (4.12); the data ladder - the minute,
  then the eight takes in assets/lafan1, then the 14 with one held out (dance2 as the "unseen" clip, the paper's
  LAFAN1).

## 9. Risks

  * THE REGIMES COMPETE. One network learning to track (t near 1) and to generate (t near 0) on a minute of data: the
    tracker may get worse than N4a's. G1 measures it; the tracking share (4.11) and the skip network (D9) are the
    remedies, in that order.
  * THE DATA IS SMALL. The paper's 264 h against our 1 to 96 minutes. Generation from so little may replay the takes
    (high density, low coverage). Honest reading: G2 asks for diversity relative to the one-step mean, not the
    paper's numbers.
  * THE POSE COMMAND's CLAMPS cut the gradient where a joint sits at its range (5.3a). DF2's probe counts them; (ii)
    is the fallback.
  * THE SQUARED ERROR UNDER SURVIVAL. beta - l_k turns the cost into a reward; with l_k unbounded a far-off character
    earns below zero and "living" is worth less than falling. beta and a cap on l_k's share per decision (the
    paper's failure rule ends such episodes first) are the guard; DF4 tests a far-off character's sign.
  * THE CPU FLEET's PACE. 3,000 decisions a second; the generative regime may need nights, not hours. N3 is the
    exit, and DF11 is written for it.
  * GEN-MODE COST ON THE DEVICE: K look-aheads need world copies (the planners' slots); at 1,024 characters that is a
    fifth more worlds - judged on the CPU fleet first, so not needed for training.
  * THE TWELFTH NIGHT MAY SAY THE GRADIENT DOES NOT SCALE. Then G0 fails and D2's (b) or (c) is the road, with
    N2's warning about the world model's slope written beside it.

## 10. Not in this plan

  Terrain and depth (the paper's PARC policy); the real robot; a DiT (D9's (c), only if shown needed); BONES-SEED;
  get-ups from lies the takes do not hold (B717's question - DynaFlow+ generates what the data has; the get-up
  take's lies are all face up, B562); guidance at sampling time (classifier-free guidance's weight on the condition -
  a cheap later addition, since the condition already drops); the mean flow's one jump for the sampler (B719) -
  replaced by the shortcut (11.2a, DF13), whose loss needs no derivative through the physics. From section 11: a
  learned world model in the gradient or in the sampler (11.2b); a world model fitted to the exact gradient's
  vector-Jacobian products (11.2b' - nablamimic's world-model line, a brainstorm item there if Simon wants it);
  asynchronous chunks and a reflex network (11.2d); the Laguerre basis and a flow in action coefficients (11.2j) -
  and, if chunks ever reach 8 decisions or more, a uniform B-spline as the actions' basis.

## 11. After DynaFlow+ - Simon's Gemini conversation, read against our stack (v2, Dec 17)

11.1 WHAT IT IS. Simon's conversation with Gemini, Dec 15 to 17 ("Humanoid Control Papers", shared as
  gemini.google.com/share/9b9792ceb26a6c1d7817d6ea08d26ad8), read whole. Five turns: the month's papers; a tutorial
  of DynaFlow+ and ideas to make it faster; "DynaFlow++", a paper of those ideas; a multi-resolution version (a
  log-spaced horizon, exact physics near and a learned model far, a noise ramp along the horizon, a 25 Hz planner
  over a 250 Hz reflex network, a step count chosen by surprise); and a "simpler and more powerful" one (a Laguerre
  basis for the actions, the flow in its coefficients, 40 ms of physics), with four failure modes of its own. Its
  facts, checked on Dec 17: DIRECT (arXiv 2612.22772) and SHADOW (2612.18505) exist as cited; its ablation numbers
  (17.5% without the value tail, 0.0% without continuation) are the paper's LAFAN1 column, which 2.1 had left out -
  added there, and to G4. Its speed-ups are proposals: none is measured, and its "6.5x" and "1.1 evaluations" are
  guesses.

11.2 EACH IDEA, AND ITS VERDICT ON OUR STACK. Three facts about our stack decide most of them. Geno is SIMULATED:
  the true physics is at hand wherever he plays, and there is no motor latency. Our gradient is the EXACT adjoint,
  already measured against a learned model's on this task (N2: median cosine 0.59 at one decision, 0.15 at twenty;
  SHADOW reports the same shape, 0.48 to 0.12 over 16 steps). And Geno is an ANIMATION: a generated motion that
  changes its mind at every chunk's seam, every 0.1 s, is seen.
  a. ONE-STEP GENERATION BY A SHORTCUT (a step size d among the policy's inputs; a jump of 2d trained to land where
     two jumps of d of the slow average land) - YES, after G2; its input slot now (F2). In x-prediction through
     physics its loss is OUR squared term with another target: the student's chunk rolled, against X1* = X_t +
     (1 - t) (X'' - X_t) / (2d), X'' the end of the two half-jumps (each a chunk rolled on a saved copy, as D10's
     sampler rolls one). So it reuses the objective whole (F3). It takes the sampler from K = 5 look-aheads a chunk
     to none: a fifth of the physics, for every generated character on a page. NOT MEANFLOW: its identity needs
     X1-hat's derivative along t, which runs FORWARD through the physics - a tangent model we do not have (ours is
     the adjoint, reverse); the kit's directional derivative (KM1) covers the network alone. DIRECT gets its one
     step another way (distribution matching after training). ON THE TOY (DF0b): GREEN. Two facts for DF13. X1* =
     w A + (1 - w) B, A and B the slow average's two predictions (from X_t, then from the midpoint), w = (1 - t - 2d)
     / (2 (1 - t - d)) in [0, 1/2]: a mix of two rollouts from s - itself a rollout where the physics is linear in
     the actions (the toy's), so a target the student can reach; on Geno, nearly. And ITS ROWS MUST START WHERE THE
     SAMPLER CALLS: started at the windows' first states alone, no jump was taught at half the toy's calls.
  b. A LEARNED WORLD MODEL IN THE GRADIENT (85% of the steps, the exact physics in the rest) - NO: N2 measured that
     trade on our task, and the exact gradient won (N4a). In the sampler's middle steps - not needed: the true
     physics is there (D10), and (a) removes the middle steps.
  b'. A WORLD MODEL FITTED TO THE EXACT GRADIENT (its Jacobian matched along random directions) - a good idea that
     only an exact adjoint makes cheap: every window's backward already gives the vector-Jacobian products. It
     belongs to nablamimic's world-model line, not here (section 10).
  c. WARM-STARTED RE-NOISING (the last chunk's motion shifted, noised back to a t_warm, one jump) - YES as a sampler
     setting, after G2. Our chunk is played whole (5.3), so there is nothing to shift unless the call reaches past
     what is played: it needs E < H decisions played a call, then the next call (F4); training is unchanged. Its
     worth here is the seams: a gait chosen afresh every chunk is visible; a warm start keeps it. ON THE TOY (DF0b):
     ONE jump RED - from a half-clean chunk the policy answers a mean for the new decisions, and almost no motion
     follows a way; THREE steps from 0.7 with the ramp trained (h) GREEN, but less precise than whole chunks from
     fresh noise (within 2 cm: 25, 0, 0 of 200 against 121, 42, 77) - training still plays chunks whole (11.6).
  d. ASYNCHRONOUS CHUNKS, A 25 HZ PLANNER OVER A 250 HZ REFLEX NETWORK - NO: a real robot's latency. Geno's
     decisions are the physics' own; the filter and the servo are his reflexes.
  e. A LOGIT-NORMAL FLOW TIME (its mass in 0.3 to 0.85) - NO as the default. It rests on "tracking is nearly solved
     near t = 1"; the paper's ablations say tracking is where the hard part is (LAFAN1 unseen: 17.5% without the
     value tail, 0% without continuation). It would starve the regime G1 judges. The draw becomes a named
     distribution (F6) - uniform, a tracking share (4.11), logit-normal - and logit-normal one DF9 line at most.
  f. THE GRADIENT CUT AT EVERY CHUNK's SEAM, THE CRITIC CARRYING THE REST - we have it: it is n = 1 with D8's
     critic at every seam. A DF9 ablation line beside n = 4; the twelfth night's windows of 16 and 64 say the rest.
  g. A LOG-SPACED HORIZON (tokens from 20 to 640 ms) - half yes. Scoring far tokens needs physics to 640 ms under
     coarse actions, which is the learned model again (b). But our window already rolls 12 decisions on the true
     physics and the critic sees past them: the far FUTURE is in the objective. What the policy lacks is SIGHT of
     the far reference while it tracks. So the condition's keypoints take a list of times ahead (F5) - 4 decisions
     now; coarse far ones (8 and 16, say) later, under the same per-site mask: anticipation for tracking (a jump
     coming), nothing changed for generation.
  h. A NOISE RAMP ALONG THE CHUNK (each decision its own flow time, the near ones cleaner - Diffusion Forcing's) -
     YES, as a slot now (F1) and a trial on the toy. With a flow time per decision, the shared t is the case all
     equal, and three uses open: the ramp; rolling denoising when a call plays part of its chunk (c); inpainting (a
     decision held at t = 1 is a decision fixed). DF0b: the warm start needs it - untrained, 5 warm steps from 0.5
     left one way unfollowed (0 of 200). 2.4 survives: the squared error still makes X1-hat the reachable
     motion nearest E[X_1 | the noised chunk, its times, s, c].
  i. A STEP COUNT CHOSEN BY SURPRISE (how far the last call's predicted states missed the ones reached) - YES, later,
     and simpler here than on a robot: Geno's physics is deterministic and the look-ahead ran it exactly, so the
     surprise is zero unless something pushed him. A free push detector: fresh noise and K steps after a push, one
     warm jump otherwise. A sampler setting after (c), and a measure for the lab (F4 keeps the last X1-hat). ON THE
     TOY (DF0b): the detector exact (0 to the bit unpushed, the push's own size after one); the trigger RED - fresh
     noise after a push brings back no more motions than a warm start: no sampler finds a recovery the policy never
     learned (the toy's slots restart 15 cm off and are never pushed). The detector stays; the trigger waits.
  j. THE LAGUERRE BASIS, THE FLOW IN ITS COEFFICIENTS, 40 MS OF PHYSICS - NO: one fatal reason and three smaller.
     FATAL: tracking at t near 1 feeds the policy the clean X_1. Mocap gives STATES, so in state space X_1 is known;
     in coefficient space X_1 is the actions that would track - unknown without another tracker, which is the
     two-stage pipeline DynaFlow+ removes. The conversation's own fix for its failure mode 4 puts the states and the
     physics back in the loss: DynaFlow again, with a basis on its actions. SMALLER: (1) its shift matrix is right
     (checked: the generator -alpha [1 0 0 0; 2 1 0 0; 2 2 1 0; 2 2 2 1] to 1e-8, the shift exact), but the basis
     is nearly blind where it claims to be sharp - at alpha = 7 its evaluation matrix over the executed 40 ms (8
     substeps) has condition 10,700 (singular values 12.5, 3.5, 0.12, 0.0012), against 1.5 over 640 ms; that is its
     failure mode 1, and it contradicts its "high-frequency wiggle packed into 0 to 40 ms". (2) A curve evaluated at
     1,000 Hz is interpolation, not the feedback the reflex network gave. (3) Our action filter is already the
     first-class smoothing. If chunks ever grow long (H of 8 or more), the action basis to use is a uniform B-spline
     with knots a decision apart: local, nothing decaying to fix, and shifted exactly by dropping a coefficient
     (section 10).

11.3 THE FOUNDATIONS - CHEAP NOW, DEAR LATER (D11, DECIDED: all six). Each is a slot or a parameter in code that DF1 to
  DF7 write anyway. At its default the design is section 5's; without it, each idea above would later mean a new policy
  file format, a policy retrained from nothing, or a second sampler.
  F1 A FLOW TIME PER DECISION: the policy reads H time encodings (H x 6 numbers, 18 at H = 3, against 6), all equal
     while the window shares one t (5.4). Opens (h), (c) and inpainting.
  F2 A STEP SIZE d AMONG THE POLICY's INPUTS: its encoding (6 numbers), held at d = 0 - the instantaneous flow - until
     DF13. Opens (a) without a new file format.
  F3 THE SQUARED TERM's TARGET A PARAMETER: the reference's chunk X_1 by default, any chunk in its place (the
     shortcut's X1*). One argument of DF4's objective.
  F4 ONE SAMPLER FOR EVERY MODE: `chunk(state, start, times, jumps, played)` - the start (noise, the reference, or the
     last chunk shifted), a time per decision, the jumps (K equal steps, or one jump of a given size), the decisions
     played (E, H by default) - keeping the last X1-hat. Tracking, generation, warm starts, rolling and surprise are
     its settings, not new code.
  F5 THE CONDITION's TIMES AHEAD A LIST: [4 decisions] now (4.10).
  F6 THE FLOW TIME's DRAW A NAMED DISTRIBUTION: uniform now; the tracking share (4.11); logit-normal.
  THE COST: about 18 more policy inputs (1,698 to about 1,716), an argument, a signature. None changes what DF8
  trains: at their defaults the six are off or equal, and DF3's check (H = 1, t = 1 acts as today's policy, to the
  bit) holds with the new inputs' weights at zero.

11.4 THE TOY FIRST (DF0b). Every YES above is tried on DF0's toy before any Geno stage depends on it - minutes a
  trial, each with a claim that can come out red:
  * THE SHORTCUT: with d trained, ONE jump from noise reaches both ways round the disc, each in at least 30% of 200
    samples (K = 1 without it gives the blurred middle - DF0's own check).
  * THE RAMP AND THE ROLLING SAMPLER: chunks of 4 played 2 at a time and warm-started; over 200 rollouts of 4 s the
    chosen way switches mid-motion in fewer than half as many rollouts as with fresh noise each chunk.
  * SURPRISE: a push mid-rollout raises the surprise above every unpushed call's, and the K it then chooses brings the
    point back onto a take.
  * THE DRAW: uniform, tracking share and logit-normal at equal steps - tracking error at t0 = 0.99 and the two ways'
    shares. Read, not gated.
  A trial red on the toy keeps its slot (it costs nothing) and loses its Geno stage until it is understood.
  OUTCOMES (Dec 17; section 6's DF0b, the journal): the shortcut GREEN (with its rows at every chunk's start); the
  rolling sampler GREEN with 3 warm steps (one step RED); surprise half GREEN (the detector), half RED (the trigger's
  recovery); the draws read. The rollouts are the take's 2 s, not 4.

11.6 FROM THE TOY - IDEAS, NONE DECIDED (DF0b).
  * WINDOWS PLAYED AS THE ROLLING SAMPLER PLAYS: chunks overlapping by H - E, each started warm from the window's own
    last prediction - so training sees the half-clean chunks and the mid-chunk states a rolling sampler meets. What
    it would buy: the warm start's precision (11.2c).
  * PUSHES IN THE TRAINING WINDOWS: a slot's velocity kicked between windows, termination kept - the recovery a
    surprise trigger needs before it can help (11.2i). On Geno, G2's push test asks the same.
  * THE ONE JUMP DISTILLED FROM K STEPS: its target the K = 5 sampler's landing instead of two half-jumps, if the
    ladder's top loses too much on Geno (the toy's ladder: 191, 184, 184, 172, 156 motions following a way at K = 8,
    5, 4, 2, 1).

11.7 FROM THE CRITIC - IDEAS, NONE DECIDED (DF5).
  * A SLOW CRITIC FOR THE TARGETS: the lambda-returns bootstrapped from a slow average of the critic, not from the
    critic being fit - the usual guard against a critic chasing itself. The toy needed none; the hour will say.
  * THE FIT FROM MORE THAN ONE WINDOW: the last few windows' conditions kept and their targets made again with the
    critic of the day - a round's window is 16 decisions, and a critic fit to one window at a time forgets the last.
  * THE CRITIC AS THE SAMPLER's JUDGE: at generation, of N chunks drawn from noise, the one whose end the critic
    values most (best-of-N) - a planner of one step, for G2's motions that fall.

11.5 TWO STAGES AFTER G2 (section 6): DF13, one step on Geno (the shortcut); DF14, the rolling sampler (played E < H,
  warm starts, the ramp, K by surprise).

## 12. The order of all the work, without a GPU (v2, Dec 17 - D12, D13)

12.1 WHAT CAN BE DONE HERE. This container has 4 cores, 15 GB and lavapipe (Mesa's software Vulkan, `vk-host-test`'s
  target): every device kernel can be built here and checked against its CPU twin, as every kernel is - its
  correctness, not its speed. The CPU fleet runs here, at an unmeasured fraction of the laptop's 16 threads (a
  quarter, guessed - the first thing to measure). What cannot be done here: the device's speed and memory (N3's
  costs, nablamimic's G2), any night on the device, and the twelfth night's reading (on the laptop, with Simon: G0).

12.2 WHAT DEPENDS ON WHAT.
  * N3 ports the CPU adjoint to kernels, and should port the FINAL one: the pose command's adjoint (DF2) first, so
    the device's adjoint is written once.
  * The critic is one network for both plans (D8); N4a's learner can read it the day it exists, in place of the
    constant alive value.
  * DF1 to DF7 need nothing from N3; DF8 needs the CPU fleet only; DF9 needs hours the CPU fleet may not have (9's
    pace risk); DF11 and G5 need N3 and the GPU.
  * Every idea of section 11 needs G2 first (generation working at K = 5) - except its slots (F1 to F6), which go in
    as DF1 to DF7 are written, and its trials on the toy (DF0b).

12.3 THE ORDER (D12, DECIDED): evidence as soon as it can come; the device's foundation laid while the CPU runs;
  nothing waiting on the GPU that need not.
  PHASE 1 - THE REFERENCES AND THE SHARED PIECES (CPU, here)
    1. DF0 and DF0b: the toy, and section 11's ideas tried on it.
    2. The critic (DF5, nablamimic's D6 step 1), and N4a's learner reading its value at the window's end - BUILT
       Dec 17, behind its switch.
    3. DF2: the pose command's adjoint - the CPU adjoint's last piece before N3 ports it. BUILT Dec 17.
  PHASE 2 - DYNAFLOW+ ON GENO (the CPU fleet, here)
    4. DF1, DF3, DF4, DF6 and DF7 with F1 to F6; then DF8's three rungs, run here in the background (D13). DF1
       and DF6 BUILT Dec 17; DF3 (the row and the policy), DF4 (the measure's hook, the terms and three of the four
       aux terms - the torques wait - and the chunked learner) and DF7 (the sampler, the copy it looks ahead on, the
       measures) BUILT Dec 17, night.
  PHASE 3 - N3 WITHOUT A GPU (here, written while phase 2's runs go)
    5. N3a: the CPU adjoint recast in the device's shapes - per body, per row, per degree of freedom, the way
       robotgpu.zig's forward kernels call robot.zig - with `stepBackward` a loop over the pieces, bit for bit against
       today's N1 (the code as it stands is the oracle).
    6. N3b: the record written by the forward kernels (3.3's 330 floats a step), the backward kernels and their twin,
       in both forms (factors kept, recomputed): bit for bit against N3a on the twin, and run on lavapipe here.
    7. N4's device learner, checked the same way - with the chunked window and the critic in it from the start
       (DF11's code), so the two plans' device learners are one.
  PHASE 4 - WITH SIMON AND HIS GPU: the twelfth night read (G0); N3's cost and memory on the 5060 (nablamimic's G2);
    DF9's night; nablamimic's N5; DF11's speed and G5.
  PHASE 5 - AFTER G2: DF13 and DF14, DF10's dials for them; DF12's chapter as each part settles.
  WHY NOT N3 FIRST: N3's worth is speed, and speed cannot be read until the GPU is back; G1 (does one policy track as
  well as N4a?) can be answered on the CPU, here. In this order N3 is finished, checked and waiting when the GPU
  returns, and DF8's runs - hours on 4 cores - cost no time: N3 is written beside them. WHY THE TOY FIRST: it
  settles which slots the Geno code needs and gives every later check a reference.
  WHO: N3 and N4 are nablamimic's stages, in shared files (robot.zig, robotgpu.zig, robotgpu_host.zig), and D1
  expects another session on the main plan. If this session builds them, that is written in nablamimic_plan.md's
  journal before the first line, so the other does not; and 5.13's rules hold for them too - new kernels in new
  sections, nothing renamed, the device's digits unmoved with the adjoint off.

12.4 THE RUNS HERE BEFORE THE TWELFTH NIGHT IS READ (D13, DECIDED). As written, G0 gates DF8 on the twelfth night, which
  waits for the laptop. But G0 asks whether the exact gradient SCALES (the 14 takes) and HOLDS under pushes - DF9's
  questions, not those of an hour on the minute, where N4a already reached SuperMimic's success. Decided: G0 gates DF9
  and after; DF8's rungs run here, G1's bar counted in DECISIONS - N4a's 17 minutes were 288 rounds of 8,192, 2.36
  million, so the bar is 432 rounds, 3.54 million (first written 3.1 and 4.6 million, from the hour's pace; the
  rounds are the count) - with N4a's control run again here on the same seeds, so both share a machine. Minutes are not
  compared (a build beside a run moves them). First a ten-minute probe: does N4a's learner run here at a useful pace
  (the policy's forward on the host, the regression on the kit - lavapipe here)? If not, DF8 waits for the laptop, and
  the order loses only that.
  THE PROBE, RUN (Dec 17, night) - THE PACE IS USEFUL. The lt10 recipe on 4 physics threads, from the portable
  trainer (`zbuild geno-trainer -Dtrainer-portable=true`: the other asks for a 1.8 GB binding, and llvmpipe binds
  128 MB at most); the device's kernels checked against their twin first on lavapipe (23 sequences, the largest gap
  1.07e-6). 66 rounds in 10.4 training minutes. Rounds undisturbed took 6.8 to 7.3 s - about 1,170 decisions a
  second, 0.39 of the laptop's 3,000 - and 10 s with a build beside, 14 s with the fast tier: minutes here are not
  a measure. Lavapipe busy a fifth to a quarter of a round, the regression on the kit 2.9 to 4 s of it. It learns
  as the laptop's did: falls every 2.10 s at round 1, 3.65 s at round 66, none of its gradients not finite. Its
  judgement at round 66: the run completed (normalised return 0.954); the dance, the get-up and the walk not yet
  (0.48, 0.47, 0.17) - and the judgement took 7.3 minutes on its own thread. G1's bar is some 50 minutes of
  training here; a rung with its judgements, one to two hours. N4a's control run began at once, Dec 17 21:16
  (600 rounds at most, judged every 48 - at 288 and 432 among them; outside the repository, in the container's
  geno_runs/df8/01_n4a_control; its rows are copied into the journal).

12.5 N3a's MAP, READ IN THE CODE (Dec 17, night - a survey; no N3 code written yet). What the device's adjoint is made
  of, piece by piece, and the forward kernel each piece copies the shape of - so N3a's first line knows where it goes.
  THE RECORD IS ALREADY 3.3's RECOMPUTE FORM. The CPU window keeps, per physics step, `track.DecisionRecord.StepRecord`:
  q, v, Newton's warm start, the filter's state before and the action applied, the reference pose and the velocity fed
  forward, the rows' count and which of them pushed - 3.3's ALWAYS record but for a*, the contact table and the clamp
  masks, which the backward remakes by running the forward again from it (`Window.backward` -> `decisionBackward` ->
  `stepBackward`, `d` forward-current). The device's record: those arrays, world-major, written by two new kernels
  around the step program (the step's start, after `clear_overflow`; its end, after `newton_solve`) - the forward
  itself unchanged. 3.3's KEPT form adds the two factors, which the forward's own arrays hold at the step's end (the
  damped mass factor; Newton's Hessian in its workgroup's scratch).
  THE BACKWARD, the forward's order reversed (`stepBackward`'s sections, then `decisionBackward`'s), each piece's
  device shape the shape of the forward kernel it mirrors:
      the positions' step       `positionStepBackward`, joint by joint     world x joint     `next_positions`
      the velocity's bound      a bounded dof's cotangent stops            world x dof       `next_velocities`
      the damped solve          y = (M + hB)^-1 h dv-bar: the factor's     a world           `factor_mass_matrix`
                                sweeps (`factorMDamped`, `solveM`)
      M(q)'s channel            `inverseDynamicsBackward(.mass_product)`   world x branch,   `kinematics_branch`,
                                - a tree pass down, a sum up the tree       then a world      `subtree_bias_forces`
      Newton's optimum          lambda = H^-1 a*-bar, H factored           a workgroup per   `newton_solve`'s
                                (`choleskyFactor`)                          world             Cholesky phases
      the bias forces           `inverseDynamicsBackward` (lambda's)       as M(q)'s
      the passive forces        damping's -B v, a spring's -K q            world x joint     `passive_joint_forces`
      the rows                  `contactRowsBackward`, row by row; their   world x row,      `constraint_rows`,
                                geometry summed up the tree                then a world      the subtree sums
                                (`treeGeometryBackward`)
      the servo and the action  `servoTorquesBackward`,                    world x joint     `servo_torques`,
                                `applyActionBackward`,                                       `filter_actions`
                                `poseCommandTargetsBackward`
      the objective's bodies    `bodyStatesBackward`                       as M(q)'s
  NO NEW SHAPE: the sums up the tree - the one place a backward could race, children adding into a parent - have their
  forward precedent in `subtree_centres_of_mass` and `subtree_bias_forces`: one invocation per world, in robot.zig's
  own order (last body first), which keeps the twin robot.zig's to the bit where MuJoCo Warp's depth-first ranges
  would not; a tree of 25 bodies is little work for one invocation. So "the same pure functions as N1" (N3) holds
  piece by piece: N3a recasts each backward's loop body as a function of one element - a joint's lanes, a dof, a
  row, a body's step of a tree pass - which `stepBackward` then calls in its own loops, unchanged to the bit, and a
  kernel calls once an invocation. N3a's FIRST CODE: `positionStepBackward`'s joint (the shape with nothing shared);
  then the row (`contactRowsBackward`), the largest; the tree passes last, as the forward's branch and world shapes.

12.6 THE NEXT TURNS, PRECISELY (Dec 18, after the review - the journal's entry "THE REVIEW" has its findings, R1 to
  R7 below). A TURN is this session's work between two of Simon's messages. The container stops when a turn ends, so
  a turn ends pushed, and until turn 1's first piece a run lives one turn. Each turn holds ONE PIECE OF DYNAFLOW+'s
  ARCHITECTURE, built first; ONE PIECE OF N3; and RUNS beside them, each a question whose answer says what is done
  next. A piece is its code, one check that can come out red, one mutation (Simon, Dec 17: architecture before tests).

  THE INSTRUMENT (Dec 18, 02:10; the journal's entry of that name). Two runs are compared at equal rounds on a
  judgement's rows of MANY STARTS - 60 on this task (20 the dance, 18 the get-up, 11 the walk, 11 the run): the
  normalised return over every start, and the starts that fell (`scripts/geno_judge_table.py`, from judge.csv). The
  four WHOLE clips, one episode each, decide the bar alone - N4a's success is theirs - and compare nothing: a
  clip's whole number moves by tenths between two judgements of one run. Every number below is the starts'.

  WHERE G1 STANDS. The bar: N4a's success by round 432 (the control reached it at 288). At equal rounds, the
  starts' return and their falls of 60:
                                        round 48      96            144           192
      01  N4a's control                 0.519  38     0.581  23     0.751  11     0.898   3
      02  rung 2 (H = 1), plain Adam    0.291  46     0.417  38     0.486  29     0.563  21
      03  rung 3 (H = 3), plain Adam    0.308  50     0.357  45     0.366  43     0.418  37
      12  rung 3 on N4a's step          0.314  49     0.347  46
      14  12, half the times tracking   0.302  51     0.379  36
      15  12, half the exploration      0.304  46     0.407  36
      11  12, a flow time a chunk       0.286  46     0.349  48
      18  12, T's floor on              0.289  51     0.355  42
      19  12, every time tracking       0.383  44     0.420  35     0.532  25
      20  19 at H = 1                   0.358  43     0.592  20     0.593  21     0.696  12
  RUNG 2 LAGS THE CONTROL BY MORE THAN TWICE WHAT RUNG 3 LAGS RUNG 2 (0.898, 0.563, 0.418 at round 192): most of the
  lag is not the chunk's alone. THE LADDER (18, 19, 20; the journal's entry "THE LADDER READ") READS IT APART:
    THE FLOW TIME's SPREAD IS THE LARGEST COST FOUND. With every window drawn where the judge plays, the learner
      leads its U(0, 1) twin at every judgement past the first, at both chunk lengths: at H = 1, 0.592 and 0.593
      against 0.417 and 0.486 (20 against 02, rounds 96 and 144); at H = 3, 0.420 and 0.532 against 0.347 (12)
      and 0.366 (03). A share of one half (14) buys back half of it at H = 3 by round 96.
    THE CHUNK COSTS A TRACKER 0.17 AT ROUND 96 AND 0.06 AT 144 (19 against 20: 0.420 and 0.532 against 0.592 and
      0.593; level at round 48): a cost, of a size one judgement does not fix.
    EVEN AT H = 1 AND ONLY TRACKING, THE LEARNER IS NOT YET THE CONTROL: level with it at round 96 (0.592 against
      0.581 - the rule written before the run, within 0.05 there, is met) and 0.16 behind it at 48 and at 144.
      The control's curve is flat from 48 to 96 and then jumps a clip at a time (the dance by 144, the get-up by
      192); 20's is the same curve some 24 to 48 rounds late - a slower start, then the control's pace - or a
      plateau. ROUND 192 TELLS THEM APART, its rule written before it is read (the control: 0.898; its round 144:
      0.751): 0.848 or more, 20 keeps the pace; 0.70 to 0.848, it is the control a judgement late - 48 rounds,
      which G1's 432 can afford (the control's success came at 288), and the objective's switch is not built
      now; under 0.70, a plateau - the cost is in what still differs from N4a's, and
      `dynaflow.objective = .kernels` (the chunk's measure not installed, so the window earns the fleet's own
      SuperMimic term) is built first.
      READ (Dec 18, 03:20): 0.696, 12 falls - under 0.70 by 0.004, the line drawn before it was read: by the rule
      a plateau, and `.kernels` was built first (the journal's "THE OBJECTIVE SWITCH"). So close to the line, the
      verdict is the rule's, not the data's: run 23 (20 with `.kernels`) is the reading that counts, by its own
      rule (its recipe's head; below).
    T's FLOOR changes nothing these rounds measure (18: 0.025 behind 12 at round 48, 0.008 ahead at 96): by 1a's
      rule it stays on, the guard it is.
    THE CURVES JUMP A CLIP AT A TIME, so two runs' order at one round is not their order at the next (19 against
      20: level, 0.17 apart, 0.06 apart). A rule that reads ONE judgement within 0.05 - as 20's did - is read
      again at the next judgement before anything is built on it; 21's and 22's rules below read two.
  SO G1's ATTEMPT WAITS FOR TWO ANSWERS: whether DynaFlow+'s objective is what the H = 1 tracker lacks (23,
  below), and what in the chunk costs a tracker (21, 22 below). The spread is a dial (the tracking share); the
  chunk is not yet one. The play-time loop is not the cost (09: 0.251 against 10's 0.314 - a policy trained on
  whole chunks is not rescued by replanning; it says nothing of training).

  TURN 0 - THE REVIEW (done, Dec 18): its two refusals, the round's terms read apart, runs 14 and 15 (the journal).

  AS TURN 1 ENDED (Dec 18): 1a, 1b, 1c AND 1d BUILT, each checked, mutated and pushed; 1b and 1c run for real.
  So turn 2's N3 piece is 2c (the tree passes), as first written. The ladder's 18, 19 and 20 read (19 and 20
  through round 192); 17 not run (20 against 02 answers it nearly); 21 and 22 started at 03:00 on 1c's trainer;
  16 not begun - it waits for them.

  TURN 1 - T's FLOOR; A RUN THAT SURVIVES ITS CONTAINER; A FILE THAT SAYS WHAT IT IS (R3, R6, R4).
    1a T's FLOOR (section 9's guard, never built; turn 0's measure: 7 to 8% of a fresh run's decisions earn below
       zero, the largest l near 20 - the decisions before a fall). robot_dynaflow.zig `ChunkTerms.measureOf`: what
       survival counts at a decision is max(beta - l, 0), while l's own slope goes back whole, as now. Below the
       floor a decision's cost still counts as far as the character lived - it is pulled to its reference as hard
       as before, and the squared error (2.4) is untouched where l is largest, at low t - but living it earns
       nothing and an earlier fall saves nothing: the value to go is never negative, so the termination's slope
       never favours the fall. Where l is under beta - nine decisions in ten - nothing changes. A switch,
       `learner.Options.floor_terms` (on; a recipe's `dynaflow.floor_terms = false` is the objective as DF8 ran
       it); the raw l kept a row for the round's measures. CHECK - section 9's "a far-off character's sign": a
       character put far from its reference, l above beta - its T zero and its gradient the squared term's own to
       the bit; a window in which it falls - the termination's gradient at each of its decisions zero or
       survival's sign, where unfloored it favours the fall. MUTATION: the gradient zeroed with the value.
       BUILT Dec 18 (the journal). RUN 18: 12's recipe floored, beside 12 at rounds 48 and 96 on the starts. Ahead
       or within 0.05, the floor stays for every later run; behind by more at both, it is a switch left off and
       the journal says so.
    1b THE RUN CARRIED ON. robot_dynaflow_learner.zig: `ChunkPolicy.fileBlocks` - the two blocks `encodeFile` writes,
       so a caller adds its own. robot_dynaflow_trainer.zig: `Progress { rounds, training_minutes }`, a "progress"
       block; `Run.encodePolicy(gpa, training_minutes)` writes it; `Run.carryOn(gpa, bytes) !?Progress` - null for a
       file without the block (another run's start file), else the policy read (`readFile`), the run's rounds and
       decisions, and the learner's `window_number` set to the rounds: the draws' counter, so the next window
       draws what an uninterrupted run's would. tools/geno_trainer.zig `runDynaFlow`: where the folder's own
       `chunk_policy.znet` holds progress the run carries on - no judgement at its start (that round's is in
       judge.csv), judge.csv read back as N4a's (`lastJudgedIteration`) and its rows past the file's round dropped,
       the minutes counted on from the file's; `start_from` is read at a run's first start only (N4a's rule: never
       over a run's own state); a policy file there WITHOUT progress is refused by name - no silent start over.
       NOT CARRIED, and said in the run's first line: the optimiser's moments (`KitMlp.requestState` covers plain
       Adam's alone; the clipped Adam's and Muon's are kit_mlp's work, a shared file, later); the fleet's episodes
       and restart bins (every character starts on its reference, as a fresh run's); the critic (a run with the
       critic on is refused a carry-on until its weights are a block).
       CHECK: two rounds, the file's bytes, another `Run` on the same fleet carried on - its rounds, decisions and
       policy (trained and average) the first's to the bit; one more round of each, the window's flow times the
       same to the bit; a file without progress gives null and leaves the run as it was. MUTATION: the window's
       number not set.
       BUILT Dec 18 (the journal's "THE RUN CARRIED ON"), with two things the design above lacked: the average's
       updates and whether it began warm are progress too (`Progress.updates`, `average_is_warm`;
       `ChunkPolicy.carried_updates` - else a carried-on average warms up again from one), and a carried-on run
       whose rounds are already the recipe's says "finished already" and writes nothing.
    1c THE FILE's MEANING. Three more blocks: "normalizer" (the features' mean and spread), "rule" (the root
       target, the decision's steps, the two filter shares, the action's scale, the times ahead), and, commanded
       by pose, "boxes" (every ball's rotation box). On reading: the rule's numbers compared, a refusal naming the
       first that differs; the normaliser ADOPTED - copied into the run's own, N4a's rule for a resumed run - so a
       policy read under other clips reads its rows as it was trained to; the boxes compared, and refused where
       they differ. CHECK: a file read by a learner whose normaliser was drawn otherwise - the reader's becomes the
       file's to the bit, and its policy acts on one state as the writer's, to the bit; a file of another decision
       rate refused, the reader untouched. MUTATION: the normaliser left the reader's.
       BUILT Dec 18 (the journal's "THE FILE's MEANING"): `dynaflow_trainer.Meaning` - four blocks (the
       normaliser's mean and its spread apart), `Run.meaningProblem` the refusal's reason by name. THE CHECK AS
       RUN compares the reader's normaliser and its weights with the writer's, to the bit - not one state acted
       on by both; the refused reader is one of another FILTER SHARE (a decision rate changes the window's shape
       and is refused earlier, by the recipe).
    1d N3a: THE SERVO's ROW FINISHED (12.5's map; nablamimic's journal first). robot.zig: the errors backwards a
       joint at a time (`servoTorquesBackward`'s last loop, `ballErrorBackward` in it), `applyActionBackward`'s
       joint and `poseCommandTargetsBackward`'s - each a function of one joint's lanes, the loops calling them,
       arithmetic and order unchanged; N1b's and DF2's tests the oracle. CHECK: each joint's call leaves every
       other lane as it found it, last to first as first to last, to the bit. MUTATION: one lane too many.
       BUILT Dec 18 (the journal's "N3a's FIFTH PIECE"): `servoErrorBackwardJoint`, `applyActionBackwardJoint`,
       `poseCommandTargetBackwardJoint`; the three whole passes' numbers the same to the bit before and after.
    RUNS - THE LADDER, each to round 96 and read on the starts; all on N4a's step, unfloored but 18, as 12 ran:
       18  12 FLOORED (1a's run, its rule there).
       20  H = 1, EVERY FLOW TIME IN [0.95, 1) (`tracking_share` at a share of 1): DynaFlow+'s learner asked only
           to track, a decision at a time, as N4a's is. WITHIN 0.05 OF THE CONTROL at round 96 (0.581), the
           machinery keeps the control's pace and the lag is the spread's and the chunk's, read apart by 17 and 19.
           FARTHER BEHIND, the cost is in what still differs from N4a's, and it is found before anything else, one
           switch a run: the objective (`dynaflow.objective = .kernels` - the chunk's measure not installed, so
           the window earns the fleet's own SuperMimic term, N4a's; to build then), after it the row.
       19  H = 3, EVERY FLOW TIME IN [0.95, 1): against 20, what the chunk costs a pure tracker.
       17  H = 1 UNDER U(0, 1) (02's recipe on N4a's step): against 20, what the spread costs at H = 1; against
           12, what the chunk costs under the spread (02 ran on the plain Adam).
       16  G1's ATTEMPT, once the ladder is read, on 1b's trainer, carried on turn after turn to round 432: rung
           3 with every switch that the ladder and 14, 15 and 18 favour - as it stands, half the flow times
           tracking, the exploration halved, the floor on.
       READ (Dec 18; "WHERE G1 STANDS" above has the numbers): 18 - the floor stays. 20 - within 0.05 of the
       control at round 96, and 0.16 behind it at 48 and at 144: round 192 decides, by the rule above. 19 - the
       chunk costs a tracker 0.17 at round 96 and 0.06 at 144. 17 - not run.
       THE NEXT RUNGS, each ONE SWITCH FROM 19 (H = 3, every flow time tracking, unfloored as 19 ran), started
       Dec 18 at 03:00 on 1c's trainer, READ ON THE MEAN OF ROUNDS 96 AND 144 on the starts - 19's is 0.476, 20's
       0.593, HALFWAY 0.534 (round 144 by carrying the run on, if its turn ends first):
       21  THE EXPLORATION HALVED (sigma 0.05). A chunk's second and third choices are explored as its first is,
           and the policy reads the state again only when the chunk is over: what it regresses toward at those
           choices depends on noise it never sees. 15 was the largest one-switch gain under U(0, 1) (0.407 against
           12's 0.347). PAST HALFWAY (0.534 or more): the chunk's cost is mostly the exploration carried open
           loop, and the learner's exploration becomes a chunk's own - tried in this order, one switch a run:
           its first decision alone explored; one draw held over the chunk; sigma over the chunk's root H. SHORT
           OF HALFWAY: the exploration is not most of it, and 16 keeps N4a's sigma unless 21 leads 19 at both.
       22  H = 2. PAST HALFWAY: two decisions keep most of H = 1's pace, and G1 is attempted at H = 2 (D4's
           "revisable"; "WHAT ENDS THE WORK ON G1" names it first). SHORT OF IT: the first open-loop decision is
           what costs, whatever the chunk's length - then what is left is how a chunk is TRAINED (a chunk
           replanned at every decision in training, its first choice played: three times the look-ahead's
           physics, and D6's "every chunk" Simon's to change), not run without him.
       23  H = 1, EVERY FLOW TIME TRACKING, SCORED BY N4a's KERNELS (`dynaflow.objective = .kernels`): 20 with
           the one switch. Read on the mean of rounds 144 and 192 - the control's 0.825, 20's 0.645, HALFWAY
           0.735. PAST HALFWAY: DynaFlow+'s objective is most of what the H = 1 tracker lacks, and the chunk's
           terms are what to change (5.5: beta, the space's weights, the aux terms) - each a run beside 23. SHORT
           OF IT: the cost is in the row the policy reads (its flow-time features, X_t, the condition's sites),
           the next switch to build.
       16  AFTER THEM: rung 3 - or rung "2 decisions" if 22 says so - with half the flow times tracking, the floor
           on, the exploration 21 favours, and the objective 23 favours.
       READ (Dec 18, 12:40; the journal's "20 AT ROUND 192, UNDER THE LINE"): 21 past halfway (0.582) - the
       exploration carried open loop is most of the chunk's cost; 22 past it by 0.003 (0.537), which 21's reading
       outweighs - 16 stays at rung 3, sigma halved until the chunk's own exploration is built and run.
       BUILT AND RUNNING (Dec 18, 12:45): the chunk's own exploration (`dynaflow.chunk_exploration`); 25 is 19
       with its first mode, `.first_decision`.

  TURN 2 - THE POSE COMMAND MADE RIGHT (R1, R5): what generation stands on (5.3a). Its first turn (Dec 18, from
  noon): `.kernels` built (the ladder's rule), 2a, 2b and 2c built, 21 and 22 carried on from round 48, 23 started.
    2a THE JUDGE's RANGES. robot_track.zig (shared, by addition): `Fleet.Options.rotation_boxes`, another fleet's
       boxes in place of this fleet's clips' (`Fleet.init` copies them where given). robot_dynaflow_trainer.zig
       `Run.init`: commanded by pose, the judge's and the probe's fleets get the training fleet's. A tracker's
       judge keeps N4a's - a clip's own boxes, which only clamp - so rungs 2 and 3 stay comparable with the control.
       CHECK: on Geno, a judging fleet of one clip under the run's options - its boxes the training fleet's to the
       bit, and one command gives one target in both. MUTATION: the boxes not handed over.
       BUILT Dec 18: the training fleet's boxes are made no clip's own first (one widened after the fleet measured
       it), so the judging fleet can only hold them by being handed them; one command giving one target follows
       from the boxes and is not checked apart.
    2b THE EXPLORATION IN THE COMMAND's OWN MEASURE. robot_track.zig (shared, by addition):
       `Fleet.explorationSpreadsInto(spread, out)` - a tracker's every number at `spread`; commanded by pose, each
       joint's numbers at `rbt.poseCommandSpread` of its range, the limbs' stiffnesses at `spread` - the CPU's rule
       robotgpu's `explorePoseCommand` follows and robot_latent_kit_tests.zig spells for its own check (folded onto
       this one at the merge). The learner's `exploration_spreads`, made once, in `actWindow`'s draw. CHECK: one
       round commanded by pose beside one as a tracker on the same draws - each joint number's exploration the
       tracker's times the reach over its range's half width, a stiffness's the tracker's own. MUTATION: every
       number at sigma.
       BUILT Dec 18, as written: two learners, a tracker and one commanded by pose, one round each on the same
       seed - the draws are counted by character, decision and number, so the pose learner's exploration is the
       tracker's draw at its own spread for each number.
    2c N3a: THE TREE PASSES, each loop body a function of one body's step, the passes calling them in the model's
       order - `treeGeometryBackward`, `inverseDynamicsBackward`, `bodyStatesBackward` (12.5: one invocation a
       world, robot.zig's own order). With them N3a is done but for the two solves, which are a world's already.
       BUILT Dec 18 (nablamimic's journal has the steps and the check): the passes' numbers the same to the bit.
    RUNS: 21 and 22 carried on to round 144 (the ladder's next rungs, above); 16 after them, carried on turn after
       turn; 06 (rung 3 by pose) once 2a and 2b stand, to round 144 beside 12 carried as far - what the pose
       command costs the chunk learner. The container has 4 cores: three runs at once take 0.4 minutes a round
       each, four 0.5, so a turn holds two runs to round 144 beside its building, not four.
       AS RUN (Dec 18): 24 in 06's place - 14 (half the flow times tracking) commanded by pose, read against 14 on
       the mean of rounds 48 and 96 (its recipe's head has the rule): 12 cannot be carried on (its file predates
       the progress block), and 14's share is what G1's attempt keeps and gives a policy that generates, which 3a
       reads.

  TURN 3 - GENERATION READ, BEFORE ITS NIGHT (DF9's instrument; G2's first numbers).
    3a `dynaflow.judge_generation` (a recipe's switch; refused unless commanded by pose). At each judgement, after
       tracking's rows, the policy plays FROM NOISE - t0 = 0, K = 5 Euler steps, four look-aheads on
       `track.CharacterApart` - from each judged clip's first frame, 10 s, twice: every site masked (free), and
       every site given (the sparse points). robot_dynaflow_trainer.zig `Run.judgeGeneration`; its lines and its
       own csv: falls every s; `zn.coverageDensity` of its poses (12 bodies in the heading frame) against the
       clips' own; with the sites given, MPKPE. CHECK: every site masked, the row's condition zero at every chunk
       and the first chunk the same to the bit with the reference moved a metre aside - the clip reaches no number
       the policy reads. MUTATION: the mask not applied.
       BUILT (Dec 18, 13:10; the journal's "GENERATION JUDGED"), as written - the check's sampler at two steps (one
       look-ahead) to keep it short, the reference moved by its placement (`Fleet.placements`), and generation's
       poses read against their clip's own, a decision's frames apart. Recipe 26 is 24 with it on.
    3b N3b BEGINS (12.5): THE RECORD. robotgpu.zig, a new section: two kernels around the step program - the step's
       start, after `clear_overflow`; its end, after `newton_solve` - writing `track.DecisionRecord.StepRecord`'s
       arrays world-major, the forward's own kernels untouched. CHECK: on the twin against the CPU window's record
       of the same steps, to the bit; then run on lavapipe.
    RUNS: 06's policy judged so from then on - does generation learn at all, and how fast beside tracking: section
       9's first risk read from data, an hour here.

  TURN 4 - WHAT DF9's NIGHT NEEDS OF THE FLEET (R2, R7; 5.4's deviation end).
    4a THE DEVIATION END, if the floored runs still spend a tenth or more of their decisions above beta
       (`dynaflow.TermsRead`, each round's line): 5.4's first remedy - the paper's failure rule as the end of the
       chunk learner's episodes (the root 0.35 m or 60 degrees off its reference), so a low-t window's drift ends
       where the reference is lost and the next window starts on it. Not a cap on l: a cap stops the pull back to
       the reference just where it is wanted.
    4b THE FLEET's FEATURES WALKED THROUGH THE CHUNK LEARNER, each supported with a check or left refused in
       `fleetProblem`: the training told (`Fleet.tellTraining`, with N4a's recent rounds) - the pushes' take-off
       and line; a fresh chunk where the fleet skips or blends a character's reference; fallen starts, the
       aftermath, the returns, the reference's speed.
    4c N3b: the first backward kernels, in 12.5's order (the positions' step, the velocity's bound, the passive
       forces - the shapes with nothing shared), each against N3a's function on the twin, to the bit.

  WHAT ENDS THE WORK ON G1. Run 16 at round 432 is G1's reading. Missed, in this order and no further without
  Simon: H = 2 (13); the skip network (4.8b). Either way turns 2 to 4 go on: the plan's proof is one policy that
  tracks AND generates (G2), and a tracker somewhat behind N4a's that generates is G1 missed, not the plan.
  NOT IN THESE TURNS: rung 1's half in the resident (N4a's teacher's refusal of a pose-commanded fleet - the main
  plan's file); the torques' aux term; DF10's lab; anything on the device's speed. WITH SIMON, when he is back: the
  twelfth night (G0); DF9's night on the laptop; N3's cost on the 5060.

## 13. Journal

- Dec 17: written from the two papers (DynaFlow+, arXiv 2612.22298v1, read whole; DynaFlow, arXiv 2509.19804v3, read
  whole) and the code: nablamimic's plan and journal (N0 to N4a, D6's pieces), robotgpu_plan.md's sections 1 to 3 and
  its brainstorm B710 to B719, robot_track_gradient.zig, the resident's `SimulatorGradient` and
  `supertrackFeaturesInto`, robot_track.zig's state, clock, judge and probe, the kit's `KitFlow` and skip network,
  zimrnum's and zimrrl's maps, the robot-mocap tutorial's chapters, the twelfth night's layout (its results not
  read). D1 to D10 to be asked one at a time.
- Dec 17: D1 ASKED AND DECIDED (Simon: "Own plan. Another agent might continue working on the main robot plan. But
  eventually we will merge all plans together."). The plan stands beside the current one and may be built while
  another session works on it; 5.13 added - new code in new files, shared files touched by addition behind this
  plan's own switch, the critic built once for both plans, the merge a step of its own. G0 now gates the runs, not
  the building. D2 next.
- Dec 17: D2 ASKED AND DECIDED (Simon: "Exact adjoint"): the simulator's exact gradient - N4a's learner on the CPU
  fleet, then the device's after N3. The world model's gradient is not this plan's road; if G0 fails, D2 is asked
  again. D3 next.
- Dec 17: D3 ASKED AND DECIDED (Simon: "Goal features + pose cmd"): the flow's space is the goal the tracker reads,
  one block a decision of the chunk; the action is the pose command. DF2 (its adjoint) is now on the critical
  path, and a shared file's (robot_track.zig, beside `decisionBackward`) - written by addition, per 5.13. D4 next.
- Dec 17: D4 ASKED AND DECIDED (Simon: "H=3, n=4, revisable"): the paper's 0.1 s chunk and 0.4 s window, n to
  be revised after the twelfth night's window ablations. D5 next.
- Dec 17: D5 ASKED AND DECIDED (Simon: "Squared + aux, in survival"): the posterior-mean property (2.4) kept; a
  fall priced by survival. 5.5's last sentence made definite: SuperMimic's total enters no loss. D6 next.
- Dec 17: D6 ASKED AND DECIDED (Simon: "Every chunk"): N4a's every-choice gradient, four times the samples a
  simulated decision; the paper's form kept as an ablation. D7 next.
- Dec 17: D7 ASKED AND DECIDED (Simon: "PODS targets"): N4a's update, measured on our stack; the paper's
  backpropagation into the network stays DF9's ablation. D8 next.
- Dec 17: D8 ASKED AND DECIDED (Simon: "Policy's condition, t=1"), asked as nablamimic's D6 step 1 too: the critic
  reads what the policy reads with the noise gone. Recorded in nablamimic_plan.md's journal as that plan's answer,
  so a session working on it builds the same one (5.13's rule: built once). D9 next.
- Dec 17: D9 ASKED AND DECIDED (Simon: "Kit policy, widened"): the least new code; the skip network waits for G1's
  evidence. D10 next.
- Dec 17: D10 ASKED AND DECIDED (Simon: "True physics on a copy"): exact, and it already replays to the bit (N0).
  All ten decided; listed back for agreement with the four defaults section 8 names.
- Dec 17, evening: v2 - SIMON's GEMINI CONVERSATION READ, AND THE ORDER OF ALL THE WORK. Simon's answer to the
  listing-back: "Read this conversation about what we might want to do after dynaflow+. Discuss. I am thinking we
  could immediately include some of these ideas in our plan. Maybe some decisions we take now will make this future
  work easier?. Now my goal will be to also maybe do here some parts of the main plan, like nablaengine on gpu...
  lets find the best order for all this work. I will not be able to test on gpu soon. But i would like to prepare
  the foundations for all this". The share page needed four hosts allowed in the environment (Simon approved each)
  and a headless browser. Read whole; its two papers and its ablation numbers checked (11.1); each idea judged on
  our stack (11.2), the Laguerre basis's claims checked numerically; six foundations (11.3), toy trials first
  (DF0b), two stages after G2 (DF13, DF14); the order (section 12). The paper's LAFAN1 ablation column added to 2.1
  and G4. D11 to D13 to be asked one at a time; nothing built.
- Dec 17: D11 ASKED AND DECIDED (Simon: "Foundations now"): F1 to F6 enter the first Geno code - a flow time per
  decision and a step size among the policy's inputs (5.3, about 1,716 inputs), the squared term's target a
  parameter (5.5), one sampler with the modes as settings (5.8), the keypoints' times a list (5.2), the flow time's
  draw a named distribution (4.11). The ideas are tried on the toy first (DF0b); DF13 and DF14 wait for G2. D12
  next.
- Dec 17: D12 ASKED AND DECIDED (Simon: "DynaFlow+ to G1, N3 beside"): 12.3's five phases. This session builds N3
  and N4 (nablamimic's), its journal told before N3's first line; N3 ports the CPU adjoint after DF2, once. D13
  next.
- Dec 17: D13 ASKED AND DECIDED (Simon: "Run DF8 here"): G0 gates DF9 and after; DF8 runs in this container after
  a pace probe, G1 counted in decisions against N4a's control run again here. All thirteen decided: listed back
  for Simon's agreement before the plan is final.
- Dec 17, night: FINAL (Simon: "Final. But you can tweak the plan as you go as you see fit, and maybe add brainstorm
  ideas as you go. Review as you go, write understandable code. Make sure the whole system fits together nicely.
  Proceed. Make me understand what you are doing as you go."). Named in claude.md's ACTIVE list. Phase 1 begins (12.3):
  DF0, the toy, in zimrrl.
- Dec 17, late night: DF0 BUILT; ITS FIRST RUN RED; GREEN AFTER FIVE FINDINGS, EACH MEASURED. Built: zimrnum L17
  (`flowPathPoint`; `xPredictionStep`, the x-predicted step written as an interpolation so a step ending at t = 1
  lands on its prediction to the bit - the velocity form misses it in 35% of draws; `flowTimeFeatures`, now
  `FlowPolicy`'s too; `FlowTimeDraw`, F6); zimrrl R01 `DiscDetour` and R11 `DynaFlowToy` (the window on the
  graph through the physics, the lambda-return, the critic, continuation, termination, the slow average; one
  `Sampler`, F4, its inputs F1 to F3 and F5). Fast checks green: the window is `DiscDetour.step` to 1e-12; its G_0
  is GAE's return; its gradient is the central difference through physics and critic; the sampler plays exactly
  what it predicted and lands on it, bit for bit. As first specified, 3,000 steps: tracking 12/6 cm (bar 2),
  both ways from noise (67/94 of 200 by the midpoint's side), K = 1 through the disc 200/200. Then, in order:
  1. THE ACTION COST outweighed the tracking: 1e-4 x an acceleration's ~10 squared against a 1 cm error's 1e-4.
     Now 1e-6.
  2. THE CRITIC stalled tracking at 4-9 cm in every form tried (gamma 0.9; n = 4; a slower critic; 8 fits a
     step - worse; a rate decay - worse); without it 1.3-2.4 cm at 8,000 steps. With tracking windows alone it did
     no harm (1.7/1.8 against 1.9/0.9), nor with the keypoint always shown (1.2/1.5): the harm is the generative
     windows'. At the takes' start a low t without the keypoint predicts the posterior MEAN, straight into the
     disc; continuation carries the slot into recoveries of large cost; the critic fits those heavy tails and its
     slope near the takes is noise the policy follows. Twice the mean G_0 went NEGATIVE - a cost-to-go no motion
     can have: the policy had found holes below 0 in the critic. (`bootstraps_value`, the paper's "w/o value",
     kept as an option for exactly this question.)
  3. TERMINATION, which the paper has and the toy lacked ("Resets occur only upon termination, ..."): a slot
     whose window ends 15 cm off its take restarts. The ways' balance went from 2:1 to about 1:1, the motions
     within 5 cm of a take from ~100 to ~150 of 200, the critic's harm halved.
  4. THE CRITIC FLOORED AT 0 (a softplus): the holes gone, the loss positive, and the critic now beats no critic
     on generation. Geno's mirror image is in 5.7.
  5. THE SLOW AVERAGE sampled (EMA 0.999 - 5.6's "the policy's slow average is what is judged", and what
     diffusion models sample from): tracking falls steadily instead of jittering (4.0, 1.6, 1.3, 1.0 cm); motions
     within 2 cm of a take from 74 to 147 of 200.
  THE CHECK SHARPENED, not lowered: "both ways appear" now counts a motion for a way only if it FOLLOWS it (within
  5 cm on average); a switcher or a blur follows neither. (A bar I had added myself - 180 of 200 within 5 cm -
  went: it was set before any data, and it measured the sampler, below.) Seeds 2612, 7 and 1234 all pass at
  10,000 steps and at every later measurement to 24,000. The test: 41 s in the slow tier, stopping at 10,000.
  THE STRAGGLERS ARE THE FEW-STEP SAMPLER's, NOT THE TRAINING's - DF0b's baseline. One policy, 12,000 steps,
  sampled with K = 5, 10, 20, 40: within 5 cm 160, 177, 186, 193 of 200; within 2 cm 135, 167, 177, 184. The
  misses commit late (y near 0 through the first chunk) or switch at a chunk's seam (+0.22 then -0.13): every
  chunk's flow starts from fresh noise and decides the way again while the state is still ambiguous. Exactly
  what DF0b's warm-started rolling sampler and the shortcut are for.
  THE TWO MUTATIONS, as found (DF0's entry in section 6): 1 - exp(-error) green - the plan's claim refuted at that
  width, the way being chosen while the ways are within the kernel's quadratic reach; exp(-40 error) red by
  collapse (beyond ~16 cm the kernel's slope vanishes and the left way's tracking ran off by metres). (1 - t)
  dropped green here, red in the sampler's fast check and zimrnum's own. What the squared term buys on this toy is
  a slope at every distance, more than the shares.
  Also: zimrnum's tutorial embedded `eigh`'s source from before Dec 9; regenerated with the rest. Next: DF0b.
- Dec 17, night: DF0b BUILT AND READ. Built: zimrnum L17 `xPredictionTarget` (the clean point a jump needs to land
  where it is told - the x-predicted step's inverse); R11's ramp, shortcut rows and rolling sampler (Start: noise,
  the reference or the last chunk shifted; Settings: K steps, the jump told; Rollout: E played, warm starts, a
  surprise limit, a push). Fast checks, each with a mutation that turns it red: the warm start's points are the last
  prediction moved on by E and noised back, and it still lands exactly; the surprise is 0 to the bit until a push,
  then the push itself; the shortcut's target is where two half-jumps of the slow average land, from where its rows
  start; the ramp shows the first decisions at the larger of two times. Slow checks on seeds 2612, 7, 1234:
  1. THE SHORTCUT, FIRST RED: one jump from noise never passed 29 motions of 200 a way in 30,000 steps, whatever its
     rows (8 to 32) or levels (2 or 3). The cause, read in `continueSlots`: the rows started at the slots' states, at
     decisions 0, 8 and 16 - the sampler calls at 0, 4, 8, 12, 16. Started at every chunk's start of the window (the
     last window's seams, kept), 55/61 at 30,000 steps, weight 1; it hovered about 60 to 50,000 (66/67, 60/77,
     58/85). Weighed 3: 61/70 at 20,000, 79/77 at 50,000 - 85% of K = 5's 184 - with tracking less steady (2.3 cm at
     two of ten measurements). The test: weight 3, stopped at the first pass - 20,000, 25,000, 20,000 steps.
  2. ROLLING: one warm step (from 0.3, 0.5 or 0.8) RED on both policies - 22 to 53 switches, 0 to 10 follow a way.
     Five warm steps from 0.5 without the ramp: the left way lost (0 of 200). With the ramp (half the windows), 3
     steps from 0.7, E = 2: switches 1, 1, 4 against fresh noise's 16, 20, 32 at E = 2 and 10, 13, 21 at E = 4;
     following a way 139, 135, 112 against 95, 72, 21 at E = 2; 32 policy calls a motion against 50. But within 2 cm
     only 25, 0, 0 against E = 4's 121, 42, 77: playing half a chunk costs precision, fresh or warm - training plays
     chunks whole (11.6's first idea).
  3. SURPRISE (the measurement's table, -Dslow-tests -Dtest-report; every motion pushed sideways at decision 8, read
     back on a take's path over the last five decisions): unpushed 197, 197, 199 of 200 (warm; warm and fresh noise
     on any surprise; fresh noise at E = 4); at 0.3 m/s 106, 102, 79; at 0.6 m/s 0, 0, 2. The surprise reads 0 to
     the bit unpushed and 0.31 after the 0.3 m/s push: the detector works, the trigger recovers nothing more.
  4. THE DRAWS at 12,000 steps (the measurement's table): uniform 1.33/1.09 cm, following 73/87 of 200 at K = 5;
     the tracking share (a quarter in [0.95, 1)) 1.11/1.02 cm, 65/91; logit-normal 3.01/2.36 cm, 69/91 - it
     starves tracking (11.2e's verdict, measured), and the tracking share helps it at no cost to generation here.
  Tweaked: 11.4's rollouts are the take's 2 s; 11.6 opened. Next: DF5, the critic.
- Dec 17, late night: DF5 BUILT - THE CRITIC, AND N4a's LEARNER READING IT (nablamimic's D6 step 1; its journal
  says so too). Read first: nablamimic's journal - the critic not built there (main unchanged since 583fb52) - so
  built here. Simon, mid-turn: "avoid spending too much time testing and instead make progress on the foundational
  architecture code" - so the checks are the plan's list and no more, each with one mutation.
  BUILT. `robot_critic.zig`, new: `ConditionCritic` - V(condition) = ceiling x (1 - softplus(network)), the
  network zimrnum's `Mlp` (256-128 normed SiLU, a plain head), its own Adam, the gradient's norm clipped at 1; three
  passes recorded once each (the window's rows, the characters at the end with their input gradients, a
  minibatch); `fit` - 5 passes of 4 shuffled minibatches on the window's lambda-returns, rows not finite left out;
  `startAt` and `isFresh`. In the learner, by addition: `SimulatorGradient.critic` (off) and `.critic_options` -
  the state file's layout ZSTSTA37, an older file refused by its magic; `SimulatorCritic` (the critic and a round's
  numbers, beside the teacher); `criticEndValues` (each character's condition at the window's end, the critic's V
  and dV/dc, the goal's part and the state's taken to the bodies by `supertrackConditionBackward`, then to the
  joints by `rbt.bodyStatesBackward` - the window's `EndValues`; a character whose numbers are not finite gets the
  constant and no gradient); `fitCritic` (V of each decision's start, `Window.valueTargets` at lambda 0.95, the fit).
  `trainOnSimulatorGradient` passes the critic's `EndValues` where the switch is on and the constant's null where
  it is off or the critic failed: with the switch off nothing a run does moves. The lab refuses unusable critic
  settings by name; the trainer's log has a third simulator line (the ends' mean value beside the constant and the
  ceiling, the fit's first and last loss, rows left out, ends not finite, rounds failed).
  FOUND IN THE BUILDING, AND CHANGED (5.7's three changes). (1) The critic's arithmetic on the host, not the kit.
  (2) The network reads the shortfall, (ceiling - V) / ceiling, not V. (3) A FRESH CRITIC IS THE WINDOW's
  CONSTANT. First run of the Geno check: the fresh critic valued every end at 90 (softplus(0) of a ceiling of 294
  short), the window's constant was 286, and the targets climbed 93 to 103, 98 to 108, 106 to 115 over three
  rounds of four decisions - dozens of rounds in which a fall would cost a third of what it should. Now its head's
  bias is set before its first round so that V is the constant everywhere: that round walks back exactly as
  without a critic, and the fit gives V its shape from there.
  CHECKED (fast tier, Debug). robot_critic: the fit from the fresh constant to a known value function (256 rows of
  6 numbers, a 16-8 critic, 60 rounds) - its mean squared shortfall error under a tenth of the targets' variance,
  every V under the ceiling, rows not finite left out and counted; MUTATED (the shortfall's sign, 1 - V/c read as
  V/c): red. V's input gradient against central differences on 4 rows; MUTATED (the ceiling's minus dropped): red.
  robot_track_resident: the simulator's gradient with its critic - four of Geno on the dance, three rounds of four
  decisions, a 32-16 critic: no walk back or critic round failed, no end not finite, each fit on all 16 rows with
  finite losses; the first round's ends at the window's constant (to 1e-3); each end's condition the policy's own,
  to the bit; then the critic fit to values drawn at random (V nearly flat after three rounds, which differences
  cannot read) and character 0's end gradient in its joints against central differences along random directions:
  the smallest slope 13.6, the worst difference 4.0e-4 of it (bar 1e-2). MUTATED: the velocities' gradient zeroed -
  red on the slope's line; the start skipped - red on the start's line. Lint green; the course's quoted fold
  refreshed (`trainOnSimulatorGradient`); the whole fast tier green, and geno_trainer builds.
  NOT KNOWN: the critic's cost at the hour's size (256 characters x 16 decisions, 4,096 rows a fit, 20 steps a
  round on the host) - DF8's probe reads it; whether it helps - nablamimic's step 4 hour, beside N4a's control,
  is DF8's first rung's companion. Next: DF2, the pose command's adjoint.
- Dec 17, night: DF2 BUILT - THE POSE COMMAND's ADJOINT. A pose command places each joint's target in its range:
  value = middle + half width x held command, then a hinge's target = origin + value and a ball's = origin exp(value).
  Backwards, lane by lane: c-bar = half width x target-bar for a hinge or a slide, half width x J_r(value)' target-bar
  for a ball (the same right Jacobian a tracker's offset uses), and nothing for a number held at -1 or 1
  (`rbt.poseCommandTargetsBackward`). The ramp's backward is the filter's with the ramp's share at each physics step
  (`jointsShareAt`: a third, a half, the rest at three steps). In the fleet, three small functions beside the
  tracker's and four edits in `decisionBackward`; with the tracker, the same numbers as before (N1d's test green,
  unchanged). The check (robot_geno.zig, beside N1d's): commanded by pose, a boxed lane held past its range - zero
  cotangent; the replay to the bit; the choice, the action before and the filter's state against differences: exact
  -6.816 -13.897 1.373 against -6.815 -13.897 1.374 (the choice), the worst 1.1e-4 of the largest of any input, bar
  5e-3; 19 s for both decision tests. Mutations (a late ramp share; the half width dropped) red. The probe's count
  is written (`rbt.poseCommandHeldNumbers`); its reading on a trained student is DF4's report and DF8's night.
  PHASE 1 DONE. Next: phase 2 - DF1, the chunk's space on Geno (robot_dynaflow.zig).
- Dec 17, night: DF1 BUILT - THE CHUNK's SPACE ON GENO, robot_dynaflow.zig (a new file, below the resident). A block
  is the goal's 396 numbers: X_1's block j is the reference j decisions on (`targetBlock`), X1-hat's the character
  after the chunk's decision j (`rolledBlock`), both seen from the character's root at the chunk's first decision.
  FOUND IN THE BUILDING: THE VIEWER OWES THE TERM NOTHING. Seen from one viewer, two poses differ by R_v^-1 (p - p')
  and R_v^-1 (a - a'): a shift of the viewer moves neither and a turn turns both alike, so with one weight per kind
  of number (`SpaceWeights`) the root slots' squared distance is the same from every viewer. The term's gradient
  reaches only the state after decision j - N4a's tracking reward's slot, at the end of each decision - and nothing
  carries back to the chunk's start: DF4's window needs no new road for it, only `squaredTermOfState` where
  `trackingGradient` is called. Checked on Geno: the term unchanged in f32 with the viewer turned 0.7 rad and moved
  half a metre. THE CHECKS: X_1's first block and the policy's goal, X1-hat's features and its state - equal to the
  bit; the gradient in the joints against central differences along random directions, 1.9e-4 of the slope at worst
  (the term is a mean, 3.7e-3 here, its slopes about 1e-3: the bar on the smallest slope is its rounding, not 0.1);
  the root target's block dropped from the gradient - red, 2.5e-2. 23 s for the file's two tests.
  Next: DF3 and DF4's foundations - the chunk policy's rows and the chunked window - with F1 to F6.
- Dec 17, night: DF6 BUILT - THE CONDITION (robot_dynaflow.zig). Six sites of the reference at each time ahead (a
  list, F5: [4] decisions), each body's position less the character's root's and its velocity, in the character's
  heading frame (its root turned only about the up, as far as it faces: `track.rootHeadingRad`); then the mask's
  bits. The mask draw is counter-based on `zn.Rng` (one stream for "none given", one a site), so a window's masks are
  a function of (seed, index) and the device's learner can draw the same ones. Checked: the sites by hand (height,
  distance across the floor and speed are a turn about the up's invariants) - 3.7e-9; a dropped site zero; 10,000
  masks - none given 0.1137 (0.1141 expected). F6 (the flow time's named draw) was built in DF0b (zimrnum's
  `FlowTimeDraw`); F5 is this. Next: the chunk policy's input row (F1, F2) and the flow's point - the rows DF3's
  kit policy reads and DF4's window gathers.
- Dec 17, night: THE CHUNK POLICY's ROW, ITS HOST HALF (DF3's first half; F1, F2), robot_dynaflow.zig. `ChunkLayout`
  lays the row 5.3 names - [X_t | a flow time a decision | d | the condition | the state | the action before], 1,716
  numbers at H = 3 - and the H choices the policy writes. `targetChunk` makes X_1 whole at the chunk's first decision
  (H `targetBlock`s, one viewer); the learner keeps it, since its block j is also decision j's target in the squared
  term (F3's default). `flowPointInto` puts each block at its own decision's flow time (F1: equal while a window
  shares one t; the ramp's later); `flowTimesInto` reads the times and d as the toy does (d = 0, the instantaneous
  flow, reads [0, 1, 0, 1, 0, 1]). The action before is the filter's state (`Fleet.applied_actions`), the action the
  chunk's first choice is blended into - as the student flow reads it. `WindowDraw` draws a character's window: its
  flow time (`zn.FlowTimeDraw`), its mask (`MaskDraw`) and a noise for each chunk, each kind on its own stream of
  `zn.Rng`, split by the window, so the device can draw the same. `stateFeaturesInto` is now the one place the state
  is read (X1-hat's blocks and the row). Checked: at H = 1 and t = 1 the row holds today's goal and state, to the
  bit; blocks at flow times 0, 1/2 and 1 are the noise, their mean and X_1, to the bit; the noise's moments and its
  correlations (a character's two chunks; two characters) within four deviations. Mutated: every block at the first
  block's time - red. Next: DF4's foundation - the chunked window, its terms where N4a's tracking reward sits.
- Dec 17, night: DF4's FOUNDATION - THE OBJECTIVE WHERE THE STEP MEASURES. The window keeps each decision's tracking
  and its gradient at the decision's end, measured by the fleet's own step before an ended episode restarts
  (`Fleet.keepDecisionEnd`) - so the DynaFlow term cannot be written after the step: a fallen character is already
  somewhere else. THE HOOK: `track.StepRecording.tracking_measure`, an optional `track.DecisionMeasure` (a context
  and a function: a value, and its gradient in the positions along their tangents and in the velocities), which the
  step calls in SuperMimic's place; null leaves every night as it was (an addition to robot_track.zig, beside its
  journal note in nablamimic_plan.md). THE TERMS: `robot_dynaflow.ChunkTerms` holds each character's X_1, viewer and
  PLACE in its chunk - places per character, so a character restarted mid-chunk starts a fresh chunk at its next
  decision, its old chunk meaning nothing to the new episode - and measures T = beta - l, gradient -dl. N4a's
  survival, discount, end value, clip and targets then walk DynaFlow+'s objective unchanged. Checked on Geno lifted
  10 cm (in flight, three decisions, one chunk): each row is beta - l to the bit; the window's gradient against
  differences of the objective rolled again through the step, 0.013648 against 0.013654 and -0.000665 against
  -0.000672 (5e-4 of the slope; bar 5e-3) - beta 0 and no survival there, since in f32 a beta of 4.5 rounds the
  differences of l away (the survival's gradient is N4a's own check). Mutated: the gradient not negated - red.
  Next: the chunk policy as a `kit_mlp.KitMlp` - the kit's own MLP, its rows the chunk's, no edit to LatentKit - and
  the chunked learner that acts it and regresses it.
- Dec 17, night: DF3's KIT HALF AND THE CHUNKED LEARNER (robot_dynaflow_learner.zig, new). THE POLICY: `ChunkPolicy`
  is a `kit_mlp.KitMlp` - two tanh layers and a linear head, SuperTrack's shape - whose rows are the chunk's (1,716
  numbers at H = 3) and whose output is the chunk's H choices. D9 said "kit policy, widened": this is that network,
  but beside LatentKit rather than inside it. LatentKit is the resident's, in a file the nablamimic session shares,
  and widening it in place would move code both plans read; `KitMlp` already runs forward and trains on any kernel
  module (the CPU twin here, the device on the laptop), so nothing of the device path is lost. The host acts it from
  a mirror of its weights, as the resident's `HostPolicy` acts LatentKit - the same sums in the same order as the
  twin's dense layer, so the two agree to the bit (checked) - and the mirror comes back only with a round's last
  regression step, so acting never waits on the kit. A slow average sits beside the mirror (keep 0.9 a round),
  what the judge will read (5.6). A CORRECTION to the row's entry: the action before is not `Fleet.applied_actions`
  (the filter's state at the PHYSICS rate) but the action given at the decision before - the decision-rate filter's
  state, which `rbt.givenAtDecision` blends the next choice into; `chunkRowInto` takes it from its caller now. THE
  LEARNER: one round is a window of n chunks of H decisions. Every character begins a chunk at the window's start,
  so a chunk never spans two windows - its H choices are walked back together in the window that holds the row the
  policy read - and begins a fresh one after its episode ends (`ChunkTerms` restarts its place). At a decision, the
  chunks begun there are made (their X_1 and viewer, their noise - the character's k-th of the window - the
  window's t at every decision, the condition under the window's mask, the state and the action before) and acted in
  one call on the mirror; each character plays its chunk's output at its place plus N4a's exploration (sigma 0.1,
  each number on its own counter: the window, the character, the decision and the number), through the decision's
  filter, and the fleet's step measures beta - l through the hook. Then N4a's window walks it back, clips and makes
  PODS's targets, all in the choice's space, and the regression pulls each chunk's row toward its H labels: a
  played decision's target, or - where a restart cut the chunk short - the policy's own output, which asks nothing
  of the first step. `regression_steps` kit steps, each on rows drawn afresh, uniformly with replacement, from the
  window's chunks. Checked on Geno (two characters at 2 s and 5 s into the dance, H = 3, two chunks a window, a
  32-wide policy at a rate of 1e-3): T 4.448 a decision (l 0.052), four chunks, none ended; every decision played by
  one chunk, the window's kept choice that chunk's output at its place, to the bit; each played label the window's
  target; the regression's loss 8.0e-5 to 5.1e-5 over eight steps, and the gap to the labels over every chunk 0.0768
  to 0.0354. Mutated: the place pinned at the chunk's first decision - red at the kept choice. Not yet: the aux
  terms (world positions, torques, the feet's slip, the choice's rate), the critic's end values (`EndValues`: null
  here), geno_trainer's learner name and the judge. Next: DF7 - the sampler (F4: tracking from t0 = 0.99 at K = 1,
  generation by K Euler steps on a saved copy) and the measures.
- Dec 17, night: DF7 - THE SAMPLER, THE COPY IT LOOKS AHEAD ON, AND THE MEASURES. THE COPY: 5.8 said the look-ahead
  rolls a chunk "on a saved copy of the character", and DF7's check read "save, roll, restore". Built instead: a
  copy APART from the fleet (`track.CharacterApart`: its own data, collision world and bridge, made as the fleet
  makes a character's), into which a character's state is put (`take`: `rbt.State`, Newton's warm start with it, and
  both filters' states) and on which decisions run exactly as the fleet's step runs them (`decide`: the choice
  blended into the action given, `decide_every` calls of the fleet's own `driveOnce`, the clock carried by
  `Fleet.clockCarried` a step after each). Nothing of the fleet is written, so nothing needs restoring, and the
  fleet's bookkeeping - its replay, its counters, its episode's judgement, its pushes - never sees an imagined step.
  It is exact on the robot's floor (contacts made from the pose alone, the learner's): checked against the fleet's
  own step after each of three decisions, to the bit, the character having moved 0.106. On the collision world the
  copy's first step places the bodies where the fleet's own would sweep them from where they were. THE SAMPLER
  (`ChunkSampler`, F4's one function): K Euler steps from t0, step i reading X at t0 + (1 - t0) i / K in the policy's
  row - now made from any point (`chunkRowAtPointInto`; `chunkRowInto` is that with X_t made from the noise and
  X_1) - each but the last rolling its chunk on the copy, X1-hat read from the copy's data (`rolledBlockOfData`,
  which `rolledBlock` now calls) and X moved by `zn.xPredictionStep`; the last step's chunk played; the last X1-hat
  kept for DF14. A look-ahead whose physics broke ends the steps, the chunk last written played. Tracking is t0 =
  0.99 at K = 1 - one policy call, no copy, and checked to be the learner's own row at t = 0.99 to the bit;
  generation t0 = 0 at K = 5 - four look-aheads, checked to leave the character as it was. THE MEASURES:
  `PoseErrors` (MPJPE and G-MPJPE over every body but the world's - Geno's 24 - and over any list, the sites' for
  MPKPE), by hand 250 mm and 1059.017 mm; `zn.coverageDensity` (Naeem et al. 2020, strictly inside as their code
  counts; brute force), by hand on a line of ten points. Mutated, each red: the copy's clock carried once a decision,
  not once a physics step; a sample on a ball's edge counted inside (the real set's density 2.8, not 1); the
  reference's root not subtracted (MPJPE 408, not 250). In robot_track.zig, by addition: `CharacterApart` and
  `Fleet.aimAt`, with `aimOf` now `aimAt(clockOf(env))` - noted in nablamimic_plan.md's journal. Next: the aux terms
  of DF4 and its three mutations, then DF8's probe - the learner's pace here.

- Dec 17, night: DF4's AUX TERMS - THREE OF THE FOUR, AND DF4's THREE MUTATIONS. l = the squared term + l_aux (5.5).
  THE STATE's TWO (`AuxWeights`, `auxTermsOfState`): the bodies' world positions against the reference where the
  decision ended - the mean over Geno's 24 bodies of the squared distance, what G-MPJPE measures, squared - and the
  feet's slip: each of the task's floor-touching bodies under the judge's 12 mm, its horizontal speed squared. Their
  gradients are added into the bodies' cotangents beside the squared term's, so the three go back through the tree
  in one sweep (`squaredTermOfState` takes them as `StateAux`). The reference read is the fleet's own, which the step
  evaluates for each character just before its measure. Whether a foot touches is read, never differentiated.
  THE RATE: between the choice a step takes and the one before it in the episode - across a chunk's seam and a
  window's (`ChunkTerms.choose`, `forget` at an episode's end, `beginWindow` keeping the choice before the window).
  Its value is in T, where the step measures; its gradient is the choices' own, which no walk back through the
  state can carry: after the walk back and before the clip the learner adds it, each pair at the weight the walk
  back gave that decision's T - its survival times its discount. That weight was internal to the window's backward:
  it is now kept (`robot_track_gradient.Window.tracking_weights`, written where it is computed - an addition to the
  shared file, noted in nablamimic_plan.md's journal). THE TORQUES WAIT: their value is the servo's at every physics
  step and their gradient a cotangent at every step, inside `track.Fleet.decisionBackward` - the shared core's.
  Starting weights 1, 0.1 and 0.1 (5.5). THE CHECKS (robot_dynaflow_tests.zig): each state term alone against
  differences on Geno standing at the dance's frame 120 with his own task's feet, lowered 5 mm so that no foot is
  within 7 mm of the rule (4.1e-4 and 5.3e-4 of the slope); and the window's objective with survival, N4a's test's
  form, on two chunks lifted 0.29 m with every aux term on and a choice before the window, against central
  differences at N4a's step (0.16827 against 0.16772, -0.12500 against -0.12500). The learner's test now also holds
  every chunk of a character to the window's one t, and its numbers moved with the aux terms on by default (T 4.4451,
  l 0.0549; the gap to the labels 0.0768 to 0.0369). Mutated, each red: the slip's gradient with the vertical speed
  (1.66 of the slope off); the rate's gradient without its survival weight (0.21956 against 0.16772); a chunk's seam
  rate dropped (0.17342 against 0.16910); a t drawn per chunk.

- Dec 17, night: DF8's PROBE RUN, AND THE JUDGE's ACTOR. THE PROBE (12.4): the lt10 recipe on this container's 4
  cores, ten minutes - 66 rounds, about 1,170 decisions a second undisturbed, 0.39 of the laptop's pace; the
  regression on lavapipe works from the portable trainer (the other's 1.8 GB binding is past llvmpipe's 128 MB). At
  its judgement (round 66) the run completed (0.954), the dance, the get-up and the walk not yet (0.48, 0.47, 0.17);
  the judgement took 7.3 minutes on its own thread. THE PACE IS USEFUL: DF8 runs here. G1's BAR CORRECTED: N4a's
  success came at round 288 of 8,192 decisions - 2.36 million, not the 3.1 the hour's pace gave - so the bar is
  432 rounds, 3.54 million (section 1, 7, 12.4 and D13 corrected). N4a's CONTROL RUN began at 21:16: the lt10
  recipe, 4 physics threads, 600 rounds at most, judged every 48 (geno_runs/df8/01_n4a_control, outside the
  repository; its judgements are copied here when it ends). THE JUDGE's ACTOR (`ChunkActor`, robot_dynaflow_
  learner.zig): the chunk policy as a `track.Actor`, so G1's judgement is the one every policy gets
  (`track.Judging`): each character's chunk drawn by the sampler at its chunk's first decision under every site
  (the noise from its own counter, chunk by chunk), its H choices played through the learner's decision filter,
  a fresh chunk from a zero action where the fleet begins an episode (its `steps` at 0) - as the learner zeroes
  the action at an episode's end; a chunk whose sampling failed played as zeros and counted. `ChunkActor.judge` is
  `track.judge` with it. For it the sampler takes its fleet per call (`chunkFor`, `lookAhead`): one sampler serves
  the learner's fleet, the judge's and the lab's (DF10). CHECKED on the judge's own fleet (robot_dynaflow_tests.zig,
  each decision by `Judging.advance`): the first actions, the (H + 1)-th - each character's second chunk from the
  action it gave last - and, with character 0's episode begun again, its third chunk from a zero action while
  character 1 plays on in its second, each against the sampler called apart on the same noise and condition, to
  the bit; then a whole judgement from two starts near the clip's end, both reaching it. MUTATED, red: the fresh
  episode's reset dropped (the restart's actions differ). Next: DF8's rungs need the DynaFlow+ learner in the
  trainer, beside the resident learner N4a is a mode of.

- Dec 17, night: THE TRAINER's DYNAFLOW+ MODE, AND RUNG 3 BEGUN. `robot_dynaflow_trainer.zig` (new): a SuperTrack
  recipe's `dynaflow` switch (`Recipe`) hands the run - its fleet, clips, characters, restarts and threads made as
  SuperTrack's - to the chunk learner (`Run`), every number the two learners share read where N4a reads it
  (`Shared`, `learnerOptions`: the window N4a's 32 decisions rounded up to whole chunks, the average's keep the
  per-update decay to the power of the regression's steps); judged as N4a is (`judgeClip`: starts every second and
  the whole clip, N4a's lines and judge.csv rows, SuperMimic's success by N4a's rule from that file). geno_trainer
  gains `runDynaFlow` beside `runSuperTrack`, which calls it when the switch is on; robot_lab.zig gains the
  recipe's field and its refusal without the simulator's gradient - by addition, written in both journals.
  CHECKED: a recipe's numbers reach the learner in N4a's places (robot_dynaflow_tests.zig); MUTATED, red: the
  window's chunks rounded down. THE DRY RUN FOUND ONE THING: the regression read its loss with `readLatest`, which
  a device leaves empty until an earlier copy lands - NoReadback at the first round on lavapipe, which the twin
  never shows; the regression now requests and waits (`ChunkPolicy.regress`). Then the dry run's 8 rounds and its
  three judgements ran (64 characters: T 3.31 a decision at round 1, 732 chunks, 480 of 2,112 choices clipped).
  RUNG 3 BEGAN at 21:50 beside the control (geno_runs/df8/03_dynaflow_h3): the control's recipe with the switch on,
  432 rounds (the ninth judgement, just past G1's bar at 419) or three hours; the two share the 4 cores, so
  minutes are not compared - rounds and decisions are.

- Dec 17, night: RUNG 3's PACE, AND THE CHUNK LEARNER's CRITIC. RUNG 3 RAN AT 40 s A ROUND beside the control (about
  4.7 hours to G1's bar): gdb's samples of its main thread were all in `ChunkPolicy.act` - the host's forward,
  each sum a column of the weights read with a row's stride. The loops turned round (each output still its bias,
  then its inputs in order: the kit's order, the DF3 test still to the bit), the round 11 s, and its first rounds'
  numbers the slow run's exactly (round 5: T 3.1601, 158 episodes ended). Rung 3 began again at 22:03; the slow
  start's judge.csv and console are kept beside it (first_slow_start). THE CRITIC (5.7): the chunk learner's
  window end valued by DF5's critic where the recipe's `simulator_gradient.critic` is on - N4a's condition kept at
  each decision, the ends valued, the critic fit after the walk, the walk back factored out (`Learner.walkBack`)
  so a test walks one window both ways; the lab no longer refuses DynaFlow+ with the critic (robot_lab.zig, the
  check this plan added; written in both journals); the trainer says the critic's line as N4a's. CHECKED: fresh,
  the walk with the critic's ends is the constant's to the bit; fit once, the targets move 1.1e-2; mutated (the
  walk given the constant regardless), red. DF4's test now shares its setup with this one (`DanceLearning`), its
  numbers unchanged. ITS DRY RUN through the trainer (geno_runs/df8/05_dynaflow_h3_critic: rung 3's recipe with the
  critic, 64 characters, 8 rounds): round 1 the critic-free dry run's to the digit (T 3.3105, 480 clipped) - fresh,
  the constant; then its fit's loss 5.5e-2, 1.8e-2, 1.0e-2, 4.8e-3 at each round's last step, and the ends valued
  below the constant (152 against 194 at round 4: these characters fall every 1.8 s, which the constant does not
  know); judged at round 8, the dance fell every 6.3 s against 2.8 s without it (eight small rounds: noise until a
  run says otherwise). Its full run waits for the cores.

- Dec 17, night: THE CHUNK LEARNER COMMANDED BY POSE (5.3a). The recipe's `dynaflow.command` commands the run's fleet
  (geno_trainer's `runSuperTrack`, three lines by addition after `superTrackFleetOptions`) and the judge's
  (`Run.judge_options`); the learner's assert of a tracker lifted and the trainer's refusal with it; an episode
  begins from the fleet's own action - the learner's first window (`Fleet.appliedActionsInto`), an episode begun
  again in it, and the judge's actor at a fleet's fresh episode - zero for a tracker as before (the tracker's
  tests' numbers unchanged), the start pose's command for a pose. CHECKED (robot_dynaflow_tests.zig): DF4's learner
  on a fleet commanded by pose, episodes three decisions long - the first decision's action before its choice the
  commands of the poses the characters stood in, made apart from the learner (`rbt.poseCommandsOf`); after each
  restart a command, not zeros; the limbs' stiffnesses zero at both; four episodes ended, every gradient finite.
  MUTATED, red: an episode begun again from zero (the window's T fell from 3.22 to 1.27 with it). A recipe waits
  beside rung 3 (geno_runs/df8/06_dynaflow_h3_pose: rung 3 commanded by pose). N4a's half of rung (1) - its
  teacher's assert in the resident - is still to lift. ITS DRY RUN (64 characters, 8 rounds): T 1.94 to 2.04 a
  decision against the tracker's 3.3, falls every 0.9 to 1.1 s, some 750 chunks a round, the gradients' median
  norm 17 to 28 (the tracker's 3 to 4), none not finite. Judged before any round, the untrained policy - its
  actions near zero, each joint at its range's middle (`rbt.poseCommandTarget`) - stood through the dance and the
  run (completed, whole returns 0.395 and 0.649, against the tracker's 0.107 and 0.093, fallen); after one round
  every take fell (0.01 to 0.07), and stayed so at round 8: the targets now follow the reference's pull with no
  reference under the action. What it costs, and whether it pays back, is the full run's question.

- Dec 17, night: THE CHUNK POLICY's FILE. What a run learned now outlives it: `ChunkPolicy.encodeFile` writes the
  trained weights (the mirror, as the round's last regression step left them) and their slow average - the judged
  weights - as two blocks of a `kit_mlp.NetworkFile` ("chunk_policy", "chunk_policy_average"), each kept with the
  shape it is laid out for: the network's widths (row, hidden, chunk), the layout its rows were read in (H, the
  state's features, the condition's numbers, a choice's), and what a choice commands (0 a tracker's offsets, 1 a
  pose - the same widths under the other command would act wrong without a word). `readFile` takes both back where
  the shape is this policy's, every number checked finite before anything is written; the kit trains on from the
  trained weights, Adam's moments its own. The trainer writes the file at each judgement of the policy, into the
  run's folder (`robot_dynaflow_trainer.policy_file_name`, chunk_policy.znet - about 10 MB at rung 3's widths).
  CHECKED (robot_dynaflow_tests.zig): DF3's small policy after one regression step, written and read by a policy of
  another seed on its own pipe - the trained weights and the average each the writer's to the bit (2,186 of 2,186
  averaged numbers apart from the trained, so the two blocks are told apart), the kit's forward from the read
  weights the host's to the bit; read as a pose's, refused (BlockShapeDiffers); a NaN, refused whole and the reader
  left as it was. MUTATED, red: the average's block written from the trained weights. AND A RUN STARTS FROM ONE:
  the recipe's `dynaflow.start_from` (`robot_dynaflow_trainer.Recipe`), a path from the run's folder, settled as N4a's
  tracker's is (`resolveStartFile`: a dry run reads that run's own dry run's file, or starts from its seed) and read
  at the run's start (`Run.readPolicy`) - a refusal said and the run refused. CHECKED through the trainer, two dry
  runs: rung 3's tracker recipe from 06's pose policy - refused, "its policy was laid out for another shape, or
  commands otherwise"; 07 (geno_runs/df8/07_dynaflow_h3_pose_from_file: 06's recipe from 06's file) - "the chunk
  policy starts from ...", its round 1 carrying on from 06's eight (T 2.063 and a fall every 1.17 s, against 06's
  first round's 2.020 and 0.94 s). A cheap resume: a stopped run started again from its own file - its counters, its
  Adam moments, its judge.csv and its characters' episodes begun anew (no state save yet). Not yet: a player in the
  lab.

- Dec 17, night: THE CHUNK POLICY PUSHED - N4a's RECOVERY PROBE (5.9's push probe; DF9's reading). The probe
  (`track.probeRecovery`) makes a fleet of its own for each speed, four characters a start, and takes any
  `track.Actor`: `ChunkActor.initSized` makes the chunk actor for that many characters before the probe's fleets
  exist, on a fleet of the model made only to size it (the actor keeps no fleet: each act is handed one). The
  trainer's judgement then pushes the policy it just judged on each clip, from the judge's starts, where the
  recipe's controls ask for the probe (`lab.GenoControls.probe`: by default 1 to 5 m/s, returns followed 5 s - the
  control's own) - its lines in recovery.csv and said as N4a's are (geno_trainer's `probeAndRecord`, reused as it
  stands; `robot_dynaflow_trainer.Run.probeActor`). A recipe turns it off with `.probe = .{ .speeds = .{} }`; DF9
  asks for 3 m/s. CHECKED (the DF8 actor's test, extended): an actor sized for two starts' eight characters, pushed
  at 2 m/s - 8 pushes counted, every band's kept and recovered within its pushes, 97 chunks drawn by the policy
  inside the probe's own fleets. MUTATED, red: the actor sized for half the probe's characters. THROUGH THE
  TRAINER: the pose recipe's dry run (06) - the probe's lines said and recovery.csv written at both judgements, four
  clips in four directions each, 0 pushes: that policy falls about once a second, so it has lost the reference
  before the probe's 1 s settle ends, and such a start is not counted.

- Dec 17, night: THE CHUNK POLICY STEPPED AS N4a's - one of rung 3's known differences gone. What N4a's policy steps
  by, read in the recipe's defaults (`lab.SuperTrackLearner`, which the control's recipe leaves as they are): a
  clipped Adam - the gradient's whole length bounded to 1, then each number to 0.1 - its second moment's decay 0.95,
  not 0.999, and Muon in Adam's place on the 512 x 512 hidden-to-hidden matrix. The chunk policy stepped by the
  kit's plain Adam at 0.999: at 0.999 Adam's second moment remembers about the last thousand steps - 125 rounds at 8
  a round - so as the regression's gradients shrink, each step stays sized for the larger ones before; at 0.95 it
  remembers about twenty, under three rounds. (The clips hardly bite at these losses: N4a's logged gradient length is
  about 1e-4.) IT IS NOT WHAT HOLDS RUNG 3 BACK, rung 2 says: on the same old Adam, H = 1 falls in training as
  seldom as the control at equal rounds (every 3.55 s at round 60, the control 3.51 s, rung 3 2.68 s) - the chunk
  costs, not the optimiser. The two learners should still step alike: one confound fewer in every comparison.
  NOW: `kit_mlp.MlpOptimizer` has a third form,
  `clipped` (`kit_mlp.ClippedMlp`: the resident's policy's own `ClippedAdam`, and with `muon_hidden` a `Muon` on
  each square hidden-to-hidden matrix, its working matrices placed after every other region - the other two forms'
  networks laid out as before); the chunk policy takes it (`learner.PolicyStep`; plain Adam stays its default), and
  the trainer always gives it N4a's own four numbers, read from the recipe as N4a reads them
  (`robot_dynaflow_trainer.Shared`: `policy_gradient_clip`, `policy_element_clip`, `policy_beta2`, `policy_muon`).
  The Muon and clipped-Adam block moved, unchanged, above `KitMlp` in kit_mlp.zig: the lint's decl-order asks a
  dependency to sit above its dependents. CHECKED (robot_dynaflow_tests.zig): DF3's small policy stepped once - every
  weight of the first layer and the head moved by the rate itself (1,728 of 1,728 and 160 of 160: Adam's first step
  is the rate times g / |g|), none of the hidden matrix's 256, whose step is 0.89 of the rate x 0.2 sqrt(16) x
  sqrt(8) - Muon's length for its gradient's 8 directions (8 rows); and a recipe's four numbers reach the policy's
  step. MUTATED, red: Muon's switch read backwards (the hidden matrix stepped by Adam: the check of its weights).
  RUNS: rungs 2 and 3, begun before this, step by the old Adam to their ends; rung 3's recipe again on this trainer
  is written (geno_runs/df8/08_dynaflow_h3_n4a_step), to be run where rounds are cheap.

- Dec 17, night: THE CHUNK POLICY's AVERAGE WARMED UP AS N4a's - the other known difference gone. N4a's average
  follows after every update with the decay warmed (`zm.polyakWarmDecay`: min(0.995, (1 + n) / (10 + n)) at the
  n-th), so it forgets the untrained start within a few updates and trails the live weights by about a tenth of the
  updates so far; the chunk policy's followed once a round with 0.995^8 from the first round, so after 48 rounds it
  still held 15% of the untrained start and trailed by some 25 rounds - what the judge reads (5.6). Rung 2's first
  judgement shows it: 0.168 at round 48, where its training fell as seldom as the control's (the control judged
  0.507). NOW: `PolicySettings.average_warm_decay` - when above 0, a round's keep is the product of its updates' own
  warmed decays (`ChunkPolicy.averageKeep`), in place of `average_keep` - and the trainer gives it N4a's decay
  (`learnerOptions`). CHECKED: DF3's small policy - after one update the average is 2/11 of the start and 9/11 of the
  trained weights, to the bit; after a round of two more, 3/12 x 4/13 of the round's start. MUTATED, red: the warm
  decay ignored (the constant keep). (A policy started from a file warmed up again from its own first update - until
  THE POLICY STARTED FROM A FILE, below: its average warm already.)

- Dec 17, night: DF8's RUNGS READ AT EQUAL ROUNDS - G1 NOT MET BY RUNG 3's FIRST RUN. (The runs' folders,
  geno_runs/df8, live outside the repository and go with the container: their numbers are kept here.) Each row a
  judgement of the four clips whole - dance, get-up, walk, run - by normalised return, * completed, and their mean:
      round   N4a's control (01)          rung 3: H = 3 (03)          rung 2: H = 1 (02, begun 23:00)
         0                                0.11 0.05 0.22 0.09  0.118  0.11 0.05 0.22 0.09  0.118
        48    0.55 0.48 0.14 0.86  0.507  0.32 0.35 0.12 0.30  0.271  0.14 0.07 0.11 0.35  0.168
        96    0.48 0.49 0.30 0.97* 0.560  0.38 0.10 0.28 0.55  0.326  0.12 0.10 0.83* 0.74 0.448
       144    0.89* 0.12 0.97* 0.98* 0.740 0.30 0.37 0.24 0.67 0.395   0.32 0.16 0.88* 0.84* 0.549
       192    0.92* 0.92* 0.98* 0.98* 0.952 0.26 0.10 0.22 0.59 0.290   0.76* 0.41 0.80* 0.94* 0.726
       240    0.92* 0.94* 0.98* 0.98* 0.957 0.26 0.12 0.76* 0.85* 0.496 0.78* 0.43 0.24 0.94* 0.597
       288    0.94* 0.95* 0.98* 0.98* 0.964 0.36 0.10 0.84* 0.82* 0.530
       336    0.94* 0.94* 0.99* 0.99* 0.963 0.74 0.42 0.32 0.86* 0.585
       375                                0.55 0.12 0.80* 0.78* 0.560 (stopped)
  THE CONTROL here did what it did on the laptop: SuperMimic's success - every clip completed whole, their mean 0.82
  or more, three judgements running - at round 288, the laptop's own round; stopped at round 378 by its stop file
  (100 minutes of training) to give the rungs the cores. Its training's falls: every 3.21 s at round 48, 6.34 s at
  144, 10.1 s at 192, 17.4 s at 288, 22.1 s at 336. RUNG 3 lags far, and unevenly: half the control's mean at most
  rounds, two clips completed at 240 and 288 and one at 336, the walk 0.84 at 288 and 0.32 at 336; its training falls
  every 2.6 s at round 48, 3.3 s at 144, 3.9 s at 240, 4.1 s at 336. Both rungs step by the kit's plain Adam and an
  average with no warm-up - the two differences two stages of this night have since taken away.
  READ: (1) THE CHUNK COSTS. Rung 2, the same learner at H = 1, trains as the control does - its falls every 3.55 s
  at round 60 against the control's 3.51 s (rung 3: 2.68 s) - and judges 0.448 at round 96 against rung 3's 0.326:
  the noised goal, the flow time and the keypoints in the row cost little; the 3 choices of a chunk, each chosen
  before the state after the first is seen, cost. (2) THE JUDGED AVERAGE TRAILED: rung 2's judgement at round 48
  (0.168) is far below what its training shows; without N4a's warm-up the average still held 15% of the untrained
  start after 48 rounds and trailed some 25 rounds (now warmed as N4a's: that entry). (3) TRAINING's FALLS ARE NO
  MEASURE OF THE CHUNK POLICY: it acts in training from X_t at the window's random flow time, noisier than the judged
  policy at t0 = 0.99 - rung 3's training falls stay near 4 s while its judgements rise.
  NEXT RUNS, on this commit's trainer (N4a's step and average): 08_dynaflow_h3_n4a_step (rung 3's recipe, written and
  dry-run here: exit 0), and rung 2 again beside it - the pair that says what the chunk costs once nothing else
  differs. If H = 3 still lags: the chunk's open loop is the suspect - the paper's 0.1 s chunk played whole, where
  the tracker re-reads the state every decision. Measures to try, each one switch: the chunk replanned every decision
  with only its first choice played (H = 3's row and targets, H = 1's loop); and the flow time drawn per chunk, not
  per window.

- Dec 17, night: THE JUDGE REPLANNING EVERY DECISION - a switch to read what the chunk's open loop costs. A chunk's 3
  choices are chosen together, from the state at its first decision, and played whole: the second and the third
  never see the state they act in. The tracker re-reads it every decision. `learner.ActorSettings.replan`: the actor
  draws a fresh chunk at every decision and plays only its first choice - the policy's loop closed every decision, at
  H times the policy's calls; the recipe's `dynaflow.judge_replan` asks it of the judge (and of the recovery probe,
  whose actor plays as the judge's). Off by default: H choices a chunk, as it trains. Judging the same weights both
  ways - a run started from a policy's file, `judge_replan` on - says how much of rung 3's lag is the open loop at play
  time, and how much the policy itself. CHECKED (the DF8 actor's test, extended): on a judging of its own, the
  replanning actor's second action is the first choice of a chunk drawn at that decision from the action given first,
  to the bit, and H decisions draw H chunks a character; a recipe's switch reaches the actor. MUTATED, red: the switch
  ignored (the second action the first chunk's second choice).

- Dec 17, night: N3a's FIRST PIECE (12.3's phase 3; 12.5's map, its first row; nablamimic_plan.md's journal says so
  first). robot.zig: `positionStepBackward`'s loop body is now `positionStepBackwardJoint` - one joint's lanes, the
  shape a device invocation takes (world x joint, as the forward's `next_positions`) - and `positionStepBackward` that
  function over every joint, in the model's order: its arithmetic and its order unchanged, so N1's tests stand as the
  oracle (N1a's, against the exponential map's differences, green). CHECKED (robot.zig, beside N1a's): on the
  adjoint's test chain, every joint type at fast turns, each joint's call leaves every lane but its own dofs' as it
  found them, and the joints taken last to first give the step's numbers to the bit. MUTATED, red: every joint but the
  last writing one lane too many - the race a kernel would have. Next in 12.5's order: the row (`contactRowsBackward`).

- Dec 17, night: THE POLICY STARTED FROM A FILE - JUDGED FIRST, ITS AVERAGE WARM. Two faults the first run started
  from a file showed (09, below). (1) A run's first judgement is the servo alone, N4a's baseline - also when its
  policy starts from a file, so a run begun to judge a file's policy judged the servo. NOW: a run started from a file
  (`dynaflow.start_from`) judges that policy first (`runDynaFlow`'s `servo_first`). (2) N4a's warm-up began again at
  the reader's first update: 2/11 of the read average kept, 9/11 of the live weights taken - the file's average all
  but traded for them in a round. NOW: `ChunkPolicy.average_is_warm`, set by `readFile`: each update keeps the steady
  decay (0.995). CHECKED (the warm-up's test, extended): the file read by another policy, its first update keeps 0.995
  of the read average, to the bit. MUTATED, red: the read average not marked warm.

- Dec 18, past midnight: DF8 - THE OPEN LOOP IS NOT WHAT COSTS; CLOSING IT WITH FRESH DRAWS COSTS MORE. (The
  container restarted at 23:50 and ended rung 2 at round 261 - its last judgement at 240, in the table above - and
  08, rung 3 on N4a's step and average, at round 69: its one judgement, at round 48, 0.36 0.06 0.18 0.52, mean 0.279,
  where 03 had 0.271 - N4a's step and average change little this early.) 08's policy at that judgement - its file -
  judged again by this commit's trainer, two ways, each run judged at round 0, trained one round, judged again:
      run                                          round 0 (the file)           round 1
      10: each chunk played whole, as 08 judged    0.36 0.06 0.18 0.52  0.279   0.41 0.06 0.18 0.50  0.286
      09: replanned every decision (judge_replan)  0.08 0.05 0.17 0.16  0.114   0.08 0.05 0.22 0.16  0.126
  10's round 0 is 08's round-48 judgement to the third digit, clip by clip: a start from a file keeps the policy and
  its average, and the judge is deterministic; both runs' training round is the same to the digit (T 3.0642 a
  decision, 111 episodes ended) - the switch reaches the judge alone. READ: played whole, the chunk judges 0.279;
  replanned - a fresh chunk drawn each decision, its first choice played - it judges 0.114, its bodies 24 cm and 35
  degrees from the reference where whole chunks keep 17 cm and 19 degrees. So rung 3's lag is not the open loop at
  play time: the policy's chunks are plans whose first choice leans on the two after it, and fresh draws each
  decision - each from its own noise - jerk between plans. The lag is in what the chunk regime learns. NEXT, each one
  switch, in this order: (1) the flow time drawn per chunk, not per window (5.4) - each chunk of a window then
  trains at its own noise level, as each chunk is sampled; (2) H = 2, between the rungs; (3) a replanned judge whose
  draws carry their noise from one decision to the next (the chunk shifted one choice and its noise with it), to
  read a closed loop that does not jerk. Brainstorm, not planned: a chunk policy that plays H choices but is trained
  on the first alone - the open loop's credit taken off its later choices.
  (Dec 18, the review - THIS ENTRY's TITLE AND ITS "SO" CLAIM TOO MUCH.) What 09 shows: THIS policy, trained to
  play whole chunks, cannot be played a choice a call - its first choices are sized for three decisions, and the
  action before, which its row reads, moves under it. What it does not show: that the open loop costs nothing in
  TRAINING - there a chunk's second and third choices are explored and never answered - and rung 2 beside rung 3,
  one learner with H the one change, is itself the measure that the chunk costs. Read the title as: A POLICY TRAINED
  ON WHOLE CHUNKS IS NOT RESCUED BY REPLANNING AT PLAY TIME.

- Dec 18, past midnight: N3a's SECOND PIECE - THE FLOOR's ROWS BACKWARDS, ROW BY ROW (12.5's map, its row of the
  rows; nablamimic_plan.md's journal says so first). robot.zig: `contactRowsBackward`'s first loop split in two. A row's
  own share - u = J lambda, its weight's, residual's and reference's slopes, what it takes from its contact's distance
  cotangent, its velocity's reach, the coefficients of w = f lambda - D u (a* + b v), its edge as a wrench, and the
  point's and tangent's cotangents its w reaches up its chain - is `contactRowAdjoint` (a `RowAdjoint`), a function of
  the row alone that writes nothing: world x row, the forward's `constraint_rows`. What the rows share - their
  contact's three cotangents, the velocity's, the axes' up the chain - is then added in the rows' order, as before;
  w on a dof is recomputed where it is added (`RowAdjoint.reachOn`), so the scratch's per-dof reach is gone. The
  step's numbers are its own to the bit - checked once against the form before it, at rest and sliding, by a test
  dropped after (N1c's tests stand as the oracle, green). CHECKED: on N1c's floor chain, sliding, each active row's
  share taken again with every other row's numbers spoiled - its Jacobian, weight, force, residual, distance and
  inertia all NaN - is the share it had, to the bit. MUTATED, red: a row reading the next row's weight (red too in
  N1c's rows' test). Next in 12.5's order, the tree passes: the rows' geometry summed up the tree
  (`treeGeometryBackward`), then M(q)'s channel and the bias forces (`inverseDynamicsBackward`).

- Dec 18, past midnight: A FLOW TIME A CHUNK - the first of the NEXT switches above. 5.4 has each character draw one
  t for its whole window, the paper's, so a window's chunks all train at one noise level, while each chunk is
  sampled from noise of its own. `dynaflow.WindowDraw.time_per_chunk`: each chunk draws its own t
  (`WindowDraw.chunkFlowTime`: a stream of the character's own in the window's, its chunks' counters), the same at
  each of its decisions; the learner's `beginChunk` reads it in place of the window's. Off by default; a recipe sets
  it as `dynaflow.draws`. CHECKED (DF4's round test, extended): a second learner on the same fleet, the switch on -
  every pair of one character's chunks in its window at times of their own, each chunk's decisions at one. MUTATED,
  red: the chunk's draw ignoring its chunk (one time for all of a character's chunks). RUN: geno_runs/df8/
  11_dynaflow_h3_time_per_chunk, 08's recipe with the switch, beside 08's recipe again (12), from 00:20 here.

- Dec 18, past midnight: N3a's THIRD PIECE - THE VELOCITY's BOUND AND THE PASSIVE FORCES, ELEMENT BY ELEMENT (12.5's
  map, two of its rows; nablamimic_plan.md's journal says so first). robot.zig: `stepBackward`'s two smallest loops
  are now functions of one element - `velocityBoundBackwardDof` (a bounded dof's cotangent stops: world x dof, as the
  forward's `next_velocities`) and `passiveForcesBackwardJoint` (the damping's -B v and a hinge's or slide's spring's
  -K q, into its own dofs' lanes alone: world x joint, as `passive_joint_forces`) - each called by `stepBackward` in
  its loop, arithmetic and order unchanged; N1a's and N1c's step tests, the oracle, green. CHECKED (beside N3a's
  first): on N1a's damped, sprung tree, each joint's call leaves every lane but its own as it found them, and the
  joints last to first give what they give first to last, to the bit; the bound passes a cotangent inside it and
  stops it past it or not finite. MUTATED, red: a joint writing one lane too many (red too in N1a's and N1c's step
  tests). Left of 12.5's map: the damped solve (the factor's sweeps), Newton's Cholesky, and the tree passes - M(q)'s
  channel and the bias forces (`inverseDynamicsBackward`), the rows' geometry (`treeGeometryBackward`), the servo and
  the action, the objective's bodies.

- Dec 18, past midnight: DF8's RECIPES KEPT, AND 11 BESIDE 12 AT ROUND 48. The runs' folders go with the container;
  their recipes now live in examples/geno_lab/recipes/dynaflow_df8 (each run's `run.zon`, and a README: what each
  changes, where it got here). 12 - 08's recipe again on this trainer - judged 08's own numbers at round 48 to the
  digit (0.36 0.06 0.18 0.52, mean 0.279), as its first rounds were: the night's changes leave a fresh run as it was.
  11 - the same with a flow time a chunk - judged 0.27 0.08 0.23 0.14, mean 0.179: lower at its first judgement, the
  run's clip (0.14 against 0.52) the most. One judgement is noise this early (rung 2 judged 0.168 at round 48 and
  0.726 at 192); its rows at 96 and after say more - kept below as they come.

- Dec 18, past midnight: N3a's FOURTH PIECE - THE SERVO's LAW BACKWARDS, A DOF AT A TIME (12.5's map, its row of the
  servo; nablamimic_plan.md's journal says so first). robot.zig: `servoTorquesBackward`'s law loop is now
  `servoLawBackwardDof` - one free dof's error, velocity and target-velocity cotangents and its share of its limb's
  stiffness cotangent (`ServoLawCotangents`), from that dof's own numbers (world x dof, as the forward's
  `servo_torques`) - and the loop writes each dof's own lanes and adds the limbs' shares in the dofs' order, as
  before, expression for expression; N1b's servo test, the oracle, green. CHECKED (beside N1b's): a dof on limb 1 of
  two, taken again with every other dof put on limb 0 and limb 0's stiffness NaN, gives the share it had, to the
  bit. MUTATED, red: the dof's spring frequency read from its neighbour's limb (red too in N1b's). Left of the servo's
  row: the errors backwards joint by joint (`ballErrorBackward`'s loop) and `applyActionBackward`,
  `poseCommandTargetsBackward`.

- Dec 18, 00:42: 11 BESIDE 12 AT ROUND 96 - A FLOW TIME A CHUNK DOES NOT HELP, SO FAR.
      round   12: 08 again (the window's t)    11: a flow time a chunk
         48   0.36 0.06 0.18 0.52  0.279       0.27 0.08 0.23 0.14  0.179
         96   0.36 0.11 0.40 0.64  0.377       0.16 0.11 0.57 0.36  0.298
  Behind at both judgements, by about a third of the gap that separates rung 3 from rung 2. And 12 - rung 3 on N4a's
  step and warm average - judges 0.377 at round 96 where 03, on the kit's Adam, judged 0.326: N4a's parity a little
  ahead, nowhere near rung 2's 0.448 or the control's 0.560. Both runs go on (to round 432 or three hours) after this
  entry; their judge.csv holds the rest. READ, as far as it goes: per chunk or per window, the flow time is not what
  holds H = 3 back. NEXT: H = 2 (13, written) to see whether the cost grows with H or steps; then the carried-noise
  replan, and the brainstorm's chunk trained on its first choice alone.

- Dec 18, 01:30: THE REVIEW, AND THE NEXT TURNS (Simon: "Review recent code. Make the plan for the next few turns
  more precise." - the turns are 12.6). The night's commits (75adb98 to 2be2fab: some 7,300 lines, 15 files) read
  by a reviewer with no part in them, then each finding checked in the code by this session. SEVEN FINDINGS, ALL
  CONFIRMED. None moves a number of DF8's table - its recipes are trackers with no push, skip or blend, each run
  once in a folder of its own - and four would have moved the next runs'.
  R1 A POSE POLICY IS JUDGED IN OTHER RANGES THAN IT TRAINED IN. A fleet measures its balls' rotation boxes from its
     own clips (`track.Fleet.init`, `rbt.rotationBoxes`), a pose command is a place in those boxes
     (`rbt.poseCommandRange`), and the judge makes a fleet of the one judged clip (`track.Judging.init`): one
     command, another pose. 06 and 07 - not run - would have been judged so. N4a's student is judged through the
     same call (nablamimic's journal told). TURN 2.
  R2 A CHUNK's TARGET IS READ ONCE, at its first decision (`ChunkTerms.startChunk`): a reference that skips or
     blends inside the chunk leaves its later blocks behind, while the aux term's world positions follow the new
     reference. NOW REFUSED; a fresh chunk at the skip is turn 4's.
  R3 T HAS NO FLOOR. T = beta - l and l is not bounded; section 9 names "a cap on l_k's share per decision" as the
     guard and says "DF4 tests a far-off character's sign" - neither was built. Read in the code: every end of a
     window is valued at the window's constant, its mean T over 1 - gamma (some 180 at these runs' T), whichever
     character it is, so a piece's value to go turns negative - and survival's weight against living - only where
     its l averages past about 9 over the window, far from the rounds' mean of 1.4. But a piece that ends in a fall
     has no end to value, and a mean hides a tail: NOW MEASURED each round (below) - 7 to 8% of a fresh rung 3's
     decisions earn below zero, the largest l near 20: the decisions before a fall (140 episodes end a round),
     where the value to go is negative and the termination's slope favours an earlier fall. N4a's kernels never
     earn below zero. TURN 1's first piece: the floor.
  R4 THE POLICY's FILE DOES NOT SAY WHAT ITS ROWS MEAN: the widths, H and the command, but not the normaliser, the
     root target, the decision's rate, the filter, the times ahead or the boxes. Read by a run on other clips it
     would act on rows normalised otherwise, without a word. TURN 1.
  R5 UNDER THE POSE COMMAND THE EXPLORATION IS THE TRACKER's NUMBER IN THE COMMAND's UNITS (`actWindow`): sigma on
     every number, where the rule the device follows sizes each joint's by its range so the target moves a
     tracker's radians (`rbt.poseCommandSpread`) - a wide joint shaken more than its control's, a narrow one
     hardly. TURN 2.
  R6 A RUN STARTED AGAIN IN ITS FOLDER STARTS OVER, its judge.csv and its policy's file written over. TURN 1: the
     run carried on.
  R7 THE CHUNK LEARNER NEVER TELLS ITS FLEET THE TRAINING's HOURS (`Fleet.tellTraining`, N4a's trainer's): pushes
     that wait for their take-off or open along a line never would, and the skips and blends begin with them. NOW
     REFUSED; turn 4.
  THIS SESSION's OWN, beside them. (a) THE OPEN LOOP's ENTRY CLAIMED TOO MUCH - corrected in its place, above. (b)
  A ROUND's MEAN T IS GENERATION's: under U(0, 1) nineteen windows in twenty are far from the judge's t0, and the
  rounds' l did not fall while the judgements rose (12: l 1.29 at round 1, 1.42 at round 99) - so nothing said,
  between judgements, whether tracking learned. NOW SAID each round. (c) RUNG 2 WAS NEVER RUN AGAIN ON N4a's STEP:
  the chunk's cost is read against an H = 1 run on the kit's plain Adam - turn 1's run 17. (d) THE FLEET's OTHER
  FEATURES - fallen starts, the aftermath, the returns, the reference's speed - have not been walked through the
  chunk learner; DF8's recipes turn each off; turn 4. (e) R5's fix makes a third spelling of the exploration's
  spread a number, and the chunk learner's critic calls are twins of the resident's: one definition each, at the
  merge (5.13).
  DONE THIS TURN. `dynaflow_trainer.fleetProblem` - pushes that wait or open along a line, skips and blends, each
  refused by its field's name where `dynaflow` is on (robot_lab.zig's check, one call; pushes at a rate from the
  run's start pass). `dynaflow.TermsRead` - over a window's played decisions, those that earned below zero, the
  largest l, and apart the decisions at a flow time of 0.95 or more (`tracking_regime_from`, the tracking share's
  own bound) with their mean l; the learner keeps each chunk's flow time (`chunk_times`) and the round's line says
  them. CHECKED: five decisions by hand, one not finite; the round's test - every played decision counted once,
  tracking's count its chunks' own; each refusal by its field's name. MUTATED, red: a T that is not finite
  counted; blends let through.
  MEASURED WITH THEM (12's recipe for 24 rounds, the folder `probe_terms`): each round 6.0 to 8.6% of the played
  decisions earned below zero and the largest l lay between 16.9 and 23.6, from the first round to the last - the
  floor is not a fresh policy's matter only. Tracking's own l: 0.92 to 1.95 over 231 to 759 decisions a round - a
  twentieth of the chunks, a noisy number at this size (the tracking share's runs have half). The round's l did not
  fall over them (1.29 at round 1, 1.48 at round 24) while the falls grew rarer (every 2.0 s, then every 2.2 s):
  the longer a character lives, the farther its generated chunks carry it.
  14 AND 15, ONE SWITCH EACH FROM 12, whole clips (dance, get-up, walk, run; one episode a clip, so a clip's number
  moves by tenths between neighbours):
    round 48   12: 0.36 0.06 0.18 0.52 = 0.279   14 (tracking share): 0.29 0.10 0.74 0.21 = 0.337
               15 (half the exploration): 0.25 0.09 0.23 0.18 = 0.187
  14's lead is the walk's alone, 15's lag the run's; round 96 is the next entry's.
- Dec 18, 02:10: THE INSTRUMENT; DF8 READ AGAIN; T's FLOOR BUILT (12.6's turn 1a); THE LADDER.
  THE INSTRUMENT. 14 and 15 at round 96, whole clips: 0.333 and 0.364 against 12's 0.377 - where at round 48 14
  led (0.337) and 15 trailed (0.187). Between its two judgements 14's walk went 0.74 to 0.11 and its run 0.21 to
  0.75: FOUR EPISODES ARE NOT AN INSTRUMENT, and every comparison in this journal up to here was read on them. A
  judgement also plays 60 starts along the clips (20 the dance, 18 the get-up, 11 the walk, 11 the run) - in
  judge.csv, and in the console's "falls every ... of N starts" lines, which this session did not tabulate. Read on
  those (`scripts/geno_judge_table.py`: the normalised return over every start, the starts that fell of 60), DF8
  AGAIN, AT EQUAL ROUNDS:
      round   01 control   02 H=1 plain   03 H=3 plain   12 H=3 N4a's   11 t a chunk   14 half tracking   15 sigma/2
       48     0.519  38    0.291  46      0.308  50      0.314  49      0.286  46      0.302  51          0.304  46
       96     0.581  23    0.417  38      0.357  45      0.347  46      0.349  48      0.379  36          0.407  36
      144     0.751  11    0.486  29      0.366  43
      192     0.898   3    0.563  21      0.418  37
      240     0.907   2    0.575  21      0.460  26
      288     0.910   3                   0.492  25
      336     0.910   3                   0.535  27
  WHAT CHANGES IN THE READING. (1) The rungs keep their order - control, rung 2, rung 3 - but not their sizes: at
  round 192 the starts say 0.898, 0.563, 0.418. RUNG 2 LAGS THE CONTROL BY MORE THAN TWICE WHAT RUNG 3 LAGS RUNG
  2: most of the lag is not the chunk's, and the night's runs were all spent on the chunk. (2) N4a's step changed
  nothing at H = 3 by round 96 (03: 0.308, 0.357; 12: 0.314, 0.347); "a little ahead of 03" was the whole clips'.
  (3) A flow time a chunk (11) is level with 12 at round 96 and behind at 48: no help, as said, but not "behind at
  both". (4) 14 AND 15 BOTH LEAD 12 AT ROUND 96 - 0.379 and 0.407 against 0.347, 36 falls of 60 against 46 - and
  neither at 48; on whole clips both trailed. One run each on the same 60 starts (the judge's starts are the
  task's, not the run's): a lead of 0.03 to 0.06 is a lean, not a result. (5) The replanned judge (09 against 10,
  one policy): 0.251 against 0.314 on the starts, 49 falls each - behind still, by less than the whole clips' 0.114
  against 0.279. The correction to that entry stands.
  T's FLOOR, BUILT (R3; section 9's guard). robot_dynaflow.zig `ChunkTerms.floor_terms`: `measureOf` returns
  max(beta - l, 0) where it is on and writes l's slope whole either way; what the decision earned before the floor
  is kept (`earned`, a number a character), and the learner keeps it a row (`earned_rows`) so a round's l and its
  terms read apart (`TermsRead`, with `meanDistance` now) say the cost itself, floored or not. On in the learner
  (`Options.floor_terms`, the recipe's `dynaflow.floor_terms`); off in the bare terms, T = beta - l as written.
  Every recipe that ran before it now says `floor_terms = false`, so the table can be run again as it was.
  CHECKED: on Geno, beta put at half a decision's l - unfloored below zero, floored zero, the two slopes the same
  to the bit and not zero, the earned number kept; under beta the floored measure is the unfloored one; by hand
  through `rbt.survivalOver`, a piece that ends in a fall earning 3, -2, -6 has termination slopes 5, 5.4, 0 -
  above zero, the earlier fall favoured - and none above zero once floored; in the learner's round test every
  window row is its decision's earned number, at zero where that is below. MUTATED, red: the slope zeroed with the
  value. The round's first line under the floor (18): T 3.4273 counted where 12's is 3.2103, l 1.2897 in both.
  THE LADDER (12.6, turn 1's runs, written there with what each answer leads to): 18 (12 floored), 20 (H = 1,
  every flow time in [0.95, 1) - the learner asked only to track, as N4a's is), 19 (the same at H = 3) started
  together at 02:08 on the floored trainer; 17 (H = 1 under U(0, 1), on N4a's step) after them.
- Dec 18, 03:00: THE LADDER READ; THE RUN CARRIED ON; THE FILE's MEANING (12.6's turn 1: its runs, 1b, 1c).
  THE LADDER READ, on the 60 starts (the return, the falls), each run one process from its start:
      round   01 control   12 H=3 U(0,1)   18 12 floored   19 H=3 tracking   20 H=1 tracking   02 H=1 U(0,1)
       48     0.519  38    0.314  49       0.289  51       0.383  44         0.358  43         0.291  46
       96     0.581  23    0.347  46       0.355  42       0.420  35         0.592  20         0.417  38
      144     0.751  11                                    0.532  25         0.593  21         0.486  29
  (19 and 20 draw every window's flow time in [0.95, 1), where the judge plays: trackers only, diagnostics. 02 ran on
  the kit's plain Adam; N4a's step changed nothing at H = 3.)
  (1) 20 - DynaFlow+'s learner at H = 1, asked what N4a's is asked - STANDS AT ROUND 96 WHERE THE CONTROL DOES
  (0.592 against 0.581; 20 falls against 23), AND AT NO OTHER ROUND SO FAR: 0.16 behind at round 48 (0.358 against
  0.519) and at 144 (0.593 against 0.751, 21 falls against 11). 12.6's rule (within 0.05 at round 96) is met; this
  entry first read it as "the machinery keeps the control's pace", and round 144 does not bear that out. The
  control is flat from 48 to 96 and then jumps a clip at a time - the dance by 144 (0.467 to 0.848), the get-up by
  192 (0.462 to 0.874); 20's dance is at 0.622 at round 144 and its get-up at 0.316. Its curve is the control's
  some 24 to 48 rounds late, or a plateau: ROUND 192 says which, by a rule written in 12.6 before it is read.
  (2) THE CHUNK COSTS A TRACKER 0.17 AT ROUND 96 AND 0.06 AT 144: 19 against 20, 0.420 against 0.592 (35 falls
  against 20), then 0.532 against 0.593 (25 against 21) - and nothing at round 48 (0.383 against 0.358). From 48 to
  96 the chunked tracker gained 0.04 and the per-decision one 0.23; from 96 to 144, 0.11 and nothing. A cost, of a
  size one judgement does not fix.
  (3) THE SPREAD IS THE LARGEST COST FOUND, and the steadiest: every window tracking, the learner leads its U(0, 1)
  twin at rounds 96 and 144 at both chunk lengths - 0.592 and 0.593 against 0.417 and 0.486 at H = 1 (02), 0.420 and
  0.532 against 0.347 (12) and 0.366 (03) at H = 3. Half the times tracking (14: 0.379 at round 96) buys back half
  of it at H = 3.
  (5) THE CURVES JUMP A CLIP AT A TIME - the control's dance between 96 and 144, its get-up between 144 and 192 -
  so two runs' order at one round is not their order at the next, and a threshold of 0.05 read at ONE judgement
  decides less than 12.6 took it to: its rule for 20 was met at round 96 and not borne out at 144. The rules for
  21 and 22 read the mean of two judgements; 20's verdict waits for round 192, by a rule written before it.
  (4) T's FLOOR: 18 against 12, 0.025 behind at round 48 and 0.008 ahead at 96; 51 and 42 falls against 49 and 46.
  Within 0.05 at both: THE FLOOR STAYS ON (1a's rule) - it changes nothing these rounds measure, and it is the guard
  section 9 asks for. 18 was stopped at round 97, its question answered; 17 was not run.
  WHAT IT CHANGES. The night's runs before the ladder all looked for the lag in the chunk, and the larger part of
  it is the spread's - a dial, the tracking share. A part IS the chunk's, 0.06 to 0.17 so far, and no switch tried
  removes it; and the H = 1 tracker itself trails the control at two judgements of three. So G1's attempt (16)
  waits. THE NEXT RUNGS (12.6, written there with what each answer leads to; their recipes kept): 21 - 19 with
  the exploration halved (is the cost the noise of a chunk's later choices, which the policy never sees?) - and 22 -
  19 at H = 2 (does the cost grow with H, or fall off a step at the first open-loop decision?).
  THE RUN CARRIED ON (1b; R6). robot_dynaflow_learner.zig: `ChunkPolicy.fileBlocks` (the two blocks `encodeFile`
  writes, so a caller adds its own), `carried_updates` and `updatesFollowed` - the average's warm-up counts the
  updates of the run it carries on, not this process's. robot_dynaflow_trainer.zig: `Progress` (the rounds, the
  training minutes, the average's updates, whether it began warm - four numbers of a block "dynaflow_progress",
  each checked whole and in an f32's exact range on reading); `Run.encodePolicy(gpa, training_minutes)` writes it
  beside the policy; `Run.carryOn(gpa, bytes)` - null for a file without it, the run untouched; else the policy
  read, the rounds and decisions counted on, and the learner's `window_number` put at the rounds: the counter of
  every draw. A run with the critic on is refused (`error.CriticNotCarried`) until its weights are a block.
  `Run.round` is `Run.learnRound` now (the lint's reserved-math-names, once the file imports zm).
  tools/geno_trainer.zig, in DynaFlow+'s own functions (`runDynaFlow`, `judgeDynaFlow`, `startChunkPolicyFromFile`)
  and three new ones beside them (`carryDynaFlowOn`, `readDynaFlowLogsBack`, `appendJudgementsThrough`): a folder
  whose `chunk_policy.znet` holds progress is carried on - no judgement at its start, judge.csv read back through
  the file's round, the minutes counted on, `start_from` read at a first start only; a policy file there WITHOUT
  progress is refused by name ("Move it away to start this run over"); a run whose rounds are the recipe's already
  says "finished already" and writes nothing. NOT CARRIED, said in the run's first line: the optimiser's moments,
  the fleet's episodes - so a carried-on run is not, round for round, the run left alone.
  CHECKED: two `Run`s on one fleet, each on its own CPU pipe - a file without progress gives null; carried on, the
  second's rounds, decisions, weights and average are the first's to the bit, its average has followed 16 updates
  and then 24; one more round of each - the window's flow times and masks the same to the bit, and not the first
  window's. MUTATED, red: the window's number not set. FOR REAL (the folder `probe_carry`, 32 characters): 2
  rounds, judged at 0 and 2; the recipe's rounds raised to 4 - "carried on from round 2", rounds 3 and 4 with the
  decisions counted on, judged at 4, judge.csv's rows 0, 2, 4; started again - "finished already, at round 4 of 4";
  12's old policy file in a fresh folder - refused by name, exit 1, nothing written.
  A SKIPPED TEST IS NOT A CHECK: the first green of that test was a skip - the fixture's fleet had no body names,
  `Run.init` found no site and returned null, and the test returned `error.SkipZigTest` with nothing printed. The
  fixture's fleet has the names now, a null `Run.init` there is an error, and the test says a line.
  THE FILE's MEANING (1c; R4). `dynaflow_trainer.Meaning`: four more blocks in the policy's file - the features'
  normaliser (its mean, its spread), the rule's numbers (whether the root is a target, the physics steps a decision
  holds, the two filter shares, the action's scale, then the condition's times ahead; the block's shape says the
  layout's version) and every joint's rotation box. `Run.meaningProblem(gpa, bytes)` says why a file is not this
  run's to read - the first rule number that differs, by its name; a normaliser of another count; commanded by
  pose, boxes that are not the fleet's - and null for a file that says nothing of its rows (one written before
  today), which is read as the reader's own. `Run.readPolicy` refuses on it (`error.PolicyMeaningDiffers`) and
  ADOPTS THE FILE's NORMALISER: copied into the run's own slices, which the learner's rule, its terms and the
  judge's actors all hold - one copy reaches them all. Everything is read and checked before anything is written.
  The trainer says the reason at a start file and at a carry-on ("made under other settings than this recipe's -
  the decision filter's share for the joints").
  CHECKED: three `Run`s on one fleet - the second, its normaliser drawn otherwise, reads the first's file: its 387
  features' mean and spread become the file's to the bit, in the slices it was given, and its weights the file's;
  the third, its filter's share 0.3 where the file's is 0.25, is refused by that number's name and left as it was;
  a file of the policy's two blocks alone is read by it, its normaliser kept. MUTATED, red: the normaliser left
  the reader's. FOR REAL: `probe_carry` (its file written before the meaning) carried on from round 4 to 6 by the
  new trainer; then the recipe's `filter` put at 0.3 - refused by name, exit 1, the folder's files untouched.
  NOT CHECKED: one state acted on by reader and writer (12.6's check as first written) - the weights and the
  normaliser compared instead; and the boxes' comparison, which only a pose-commanded run reaches (turn 2).
  ALSO: the doc comment of `Run` had drifted above `policy_file_name` since the file's first commit - moved back.
  The whole DynaFlow+ root green, the lint clean; the fast tier green but for jobs.zig's "natively, jobs in lent
  globals run on a thread" - a timing test that fails under the runs' load (three trainers on 4 cores) and passes
  run alone, as it did before this change.

- Dec 18, 12:30: 20 AT ROUND 192, UNDER THE LINE; THE OBJECTIVE's SWITCH BUILT, AND 23; 21 AND 22 CARRIED ON AND
  READ - THE EXPLORATION IS THE CHUNK's COST; THE POSE COMMAND's JUDGE AND EXPLORATION MADE RIGHT (12.6's turn 2:
  2a, 2b); N3a's TREE PASSES (2c).
  20 AT ROUND 192: 0.696, 12 falls - the control 0.898, 3 falls; its dance 0.807 (the control's 0.865), its get-up
  0.380 (0.874). Under the 0.70 that 12.6 drew before the judgement, by 0.004: by the rule a plateau, and
  `.kernels` was built first. A verdict that close is the rule's, not the data's: 23 asks it again, on two
  judgements. 19 ended at round 183 with the container (its trainer predates the carry-on), round 144 its last.
  21 AND 22 CARRIED ON - the first ladder runs taken up in their folders (1b): each judged round 48 before the
  container went, and both were started again at noon, "carried on from round 48", their minutes counted on (24.2
  and 22.6). Not carried, as their first line says: the optimiser's moments, the fleet's episodes.
      round   19 H=3 tracking   20 H=1 tracking   21 19, sigma 0.05   22 19 at H=2
       48     0.383  44         0.358  43         0.437  38           0.433  41
       96     0.420  35         0.592  20         0.553  27           0.509  34
       144     0.532  25         0.593  21         0.611  23           0.565  20
  THEIR RULES READ (the mean of rounds 96 and 144 against HALFWAY 0.534, 19's 0.476 and 20's 0.593): 21, 0.582 -
  PAST HALFWAY, by 0.048: the chunk's cost is mostly the exploration carried open loop. At round 144 the H = 3
  tracker explored at half N4a's sigma is level with the H = 1 tracker at the whole (0.611 against 0.593; 23 falls
  against 21) - what halving sigma does at H = 1 was not asked, so "level" is H = 3's gain, not H's cost gone. By
  its rule the learner's exploration becomes a chunk's own, tried one switch a run: its first decision alone
  explored; one draw held over the chunk; sigma over the chunk's root H. 22, 0.537 - past halfway by 0.003, the
  rule's verdict and not the data's: G1 may be attempted at H = 2 - but 21 says the exploration, not H, is what
  costs, so 16 stays at rung 3 with 21's exploration and is not moved to H = 2 on so thin a margin. Read together:
  the H = 2 tracker sits between H = 1 and H = 3 at every judgement (0.433, 0.509, 0.565) - the cost grows with the
  decisions explored open loop, as 21 says it should. Both stopped at round 145 (their final judgements: 22 0.568,
  22 falls; 21's in its judge.csv), their cores to 24. Both carried on from round 48: not, round for round, the runs
  left alone.
  THE OBJECTIVE's SWITCH (the ladder's rule; 12.6, 23). robot_dynaflow_learner.zig: `Objective` - `.chunk_terms`,
  as before, or `.kernels` - the learner's `Options.objective`. Under `.kernels` the window's recording installs
  no `tracking_measure`, so robot_track.zig's `keepDecisionEnd` fills its tracking rows as it does N4a's - the
  fleet's own SuperMimic total - and the learner neither adds the choice rate's gradient nor measures a chunk term
  (`readTerms` is empty). All else stays DynaFlow+'s: the chunk, the flow time and its features, the survival, the
  soft terminations, the walk back, the targets. robot_dynaflow_trainer.zig: the recipe's `objective`, handed to
  the learner; tools/geno_trainer.zig's round line says "SuperMimic's tracking total - N4a's kernels" where it gave
  the terms. Recipe 23 is 20 with the one switch; started on its trainer, read on rounds 144 and 192 (12.6).
  CHECKED: one round under `.kernels` - a NaN written into the terms' earned rows before it is NaN after (the
  chunk's terms never asked), the measures count no term decision, and every tracking row is finite, in [0, the
  step's most]: "T 4.7866 over 12 rows (at most 5.0 a step)". MUTATED, red: the measure installed whatever the
  objective.
  2a THE JUDGE's RANGES (R1). robot_track.zig, by addition: `Fleet.Options.rotation_boxes` - a fleet given boxes
  holds them in place of measuring its own clips' (`Fleet.init`, one branch); `track.judgeOptions` copies the
  options whole, so a judging fleet gets them with the rest. robot_dynaflow_trainer.zig `Run.init`: commanded by
  pose, the judge's options carry the training fleet's boxes and its command; a tracker's judge keeps each clip's
  own, which only clamp, so the trackers stay comparable with the control. CHECKED: Geno commanded by pose, the
  training fleet's first ball box widened after the fleet measured it - boxes no clip's own - and the judge's fleet
  of one clip under the run's options holds them, box by box. MUTATED, red: the boxes not handed over.
  2b THE EXPLORATION IN THE COMMAND's MEASURE (R5). robot_track.zig, by addition: `Fleet.explorationSpreadsInto`
  - an action's every number's spread: a tracker's every number at the learner's sigma; commanded by pose, a
  joint's numbers at `rbt.poseCommandSpread` of its range (sigma times the reach over the range's half width - a
  target moved as many radians as a tracker's explored offset moves it), a limb's stiffness at sigma - the rule
  robotgpu's `explorePoseCommand` follows on the device. The learner fills `exploration_spreads` once, and the
  draw multiplies each number's own: a tracker's choices are what they were, to the bit (sigma times one draw).
  CHECKED: two learners on one seed, a tracker and one commanded by pose, one round each - the draws are counted by
  character, decision and number, so each pose number's exploration is the tracker's draw times its own spread:
  within 3e-8 over 12 rows, and 69 of 69 joint numbers off sigma ("explored in the command's measure"). MUTATED,
  red at that gap: the draw at sigma whatever the number. (So 06 and 07, rung 3 commanded by pose, are fit to run.)
  N3a's SIXTH PIECE (12.6's 2c; nablamimic's journal first, "THE TREE PASSES, A BODY's STEP EACH"): robot.zig's
  three tree passes drawn out into a body's steps - `bodyGeometryBackward`, `bodyStateBackward`,
  `channelBodyAcceleration`, `projectionBackwardBody`, `accelerationBackwardBody` - and the velocity pass, which two
  passes spelled alike, one function of a world (`velocityPassBackward`). The passes' numbers the same to the bit;
  one test kept. With it N3a is done but for the two solves, a world's already (12.5): N3b's record is next.

- Dec 18, 12:45: A CHUNK's OWN EXPLORATION (21's rule, built); 24 AND 25 STARTED.
  21's rule asks for the learner's exploration to become a chunk's own, one way a run. robot_dynaflow_learner.zig:
  `ChunkExploration` - `.every_decision` (as before: each choice its own draw at the full spread), `.first_decision`
  (the chunk's first choice explored, its later ones played as the policy chose them), `.held_draw` (one draw, the
  chunk's first decision's, held over its choices), `.root_h` (each its own draw at the spread over root H) - the
  learner's `Options.chunk_exploration`, the recipe's `chunk_exploration`. The draw is now one function of a choice,
  `exploreChoice(mode, the character's stream, decision, place, H, spreads, the policy's numbers, out)`: a draw is
  counted by its decision and its number, as before, so `.every_decision` plays the same numbers to the bit (the
  spread times one, times the same draw).
  CHECKED, on the function alone: one choice of six numbers at decision 7, place 2 of a chunk begun at 5, each
  number at its own spread - every decision, the stream's own draw at (7, number) to the bit; the first choice alone,
  place 2 the policy's numbers and place 0 explored as every decision is; one draw held, decision 5's draws at place
  2, which differ from decision 7's; root H, every decision's exploration over root 3. MUTATED, red: the held draw
  taken at the later decision.
  25 - 19 WITH A CHUNK's FIRST CHOICE ALONE EXPLORED, at N4a's sigma: read on the mean of rounds 96 and 144 against
  21's 0.582 - 0.532 or more and 16 explores so; short of it, one draw held, then root H (its recipe's head).
  24 - 14 COMMANDED BY POSE, on a trainer with 2a and 2b, started at 12:41; its rule in its recipe's head.

- Dec 18, 13:10: GENERATION JUDGED (12.6's 3a, built); 23, 24 AND 25 SO FAR; THE WORK HANDED TO SIMON's MACHINE.
  Simon: "Push to main as soon as the work is clean. I will continue this work on my windows machine." The chunk's
  own exploration was committed first (90935a2); this entry's work is the last of the container's.
  3a, AS 12.6 WROTE IT. robot_dynaflow.zig: `no_site` (every site dropped: the condition's numbers and bits all
  zero); `PoseBodies` and `pose_body_names` - the six sites and the shoulders, elbows and knees, twelve bodies by
  Geno's names, found as the sites are (one finder for both now, `bodiesNamed`); `posePointInto` - a state's twelve
  bodies seen from its root's heading frame, 36 numbers, the point coverage compares. robot_dynaflow_learner.zig:
  `ActorSettings.site_mask` (every site by default), which the actor's conditions now take. robot_dynaflow_trainer.zig:
  the recipe's `judge_generation`, REFUSED unless `command = .pose`; `Run.judgeGeneration` - the policy's slow average
  from noise (t0 = 0, five Euler steps, its chunks whole) from the clip's frame 1, every site masked or every site
  given, watched 10 s at most on the judge's own fleet and fall; each decision lived, its sites' pose errors against
  the reference (MPKPE, G-MPKPE) and its pose; its poses then against the clip's own (`zn.coverageDensity`, k = 5);
  `GenerationJudgement` and its row of the folder's generation.csv. tools/geno_trainer.zig (shared, by addition -
  nablamimic's journal says so): `judgeDynaFlowGeneration` after each judgement of the policy - a line a clip and a
  mode, the csv written whole - and `readGenerationsBack` for a carried-on run.
  CHECKED: on a judge's fleet commanded by pose, every site masked, the reference placed a metre aside after the
  start leaves the first chunk the same TO THE BIT (its largest choice 0.176), and every condition read - at the
  first chunk and the second - zero; every site given, the two first chunks 0.0058 apart, so the check can fail;
  the switch refused for a tracker and taken for a pose command; Geno's twelve pose bodies found. MUTATED, red at the
  chunk's comparison: the mask not applied (the actor's conditions under every site). NOT CHECKED by a test: the
  measures' arithmetic in `judgeGeneration` (its parts - `poseErrorsOver`, `coverageDensity` - have theirs); recipe
  26's dry run reads them end to end.
  THE RUNS SO FAR (60 starts; the return, then the falls):
    23 (20 scored by N4a's kernels): 0.484 33 at round 48, 0.599 23 at 96 (20's 0.592, the control's 0.581), and
       0.800 8 AT ROUND 144 - 20's 0.593 and the control's 0.751 11 there. Its rule reads the mean of 144 and 192
       against HALFWAY 0.735: unread without 192, but to fall short of it round 192 would have to drop below 0.670.
       If it holds, the rule's branch: the OBJECTIVE is most of what the H = 1 tracker lacked - the chunk's terms
       are what to change (5.5: beta, the space's weights, the aux terms), not the row the policy reads.
    24 (14 commanded by pose): 0.095 55 at round 48 - BELOW ITS OWN SERVO HOLDING THE START POSE (0.172 at round 0)
       and 0.21 below 14's 0.302 at the same round; its training line's tracking l 2.9 where 25's is 1.2. Its rule
       reads rounds 48 and 96 against 0.291: unread, but round 48 alone is 0.2 short. Not the exploration's size:
       2b draws it in equal radians to a tracker's (`rbt.poseCommandSpread`). The likelier reading: a pose command
       learns each joint's WHOLE pose, its zero the middle of the joint's box, where a tracker's zero is the
       reference's own pose - so rounds 96 and 144 say whether it closes, and how fast. Then, in order: the command's
       ramp, the ranges' margin. Before 16 commands by pose.
    25 (19, a chunk's first choice alone explored): started 12:48; nothing judged past round 0.
  NEXT, ON SIMON's MACHINE (12.6's order): 23's round 192 - if its rule holds, the chunk's terms are what G1's
  attempt changes before it runs (5.5: beta, the space's weights, the aux terms; N4a's kernels themselves as the
  objective are a tracker's, and a policy that generates still needs the chunk's terms); 24's rounds 96 and 144 -
  whether the pose command closes on the tracker's form; 25's rule at its rounds; 16 once they are read; 26 to read
  generation beside tracking; then 3b (N3b's record, its corrected place: the start before `filter_actions`, the end
  after the step program and before `advance_frames`).

- Dec 18, 14:15: THE RUNS' LAST NUMBERS, read after the handover's commit (Simon: "If all the learnings from the runs
  are pushed somehow as part of the plan we are good"). The container stopped the runs at about 13:15 - 23 at round
  179, 24 at 89, 25 at 62, none at its rule's round. Their folders stay in the container; their recipes are here.
    25 (19, a chunk's first choice alone explored): 0.403 39 at round 48 - between 19's 0.383 44 and 21's 0.437 38
       (sigma halved at every decision). Its window's l from 1.18 at round 1 to 0.89 at round 51. Its rule (rounds
       96 and 144 against 0.532) unread.
    24 (14 commanded by pose) TRAINS AWAY FROM ITS REFERENCE: its window's tracking l 2.43 at round 1, 2.58 at 21,
       2.78 at 41, 3.05 at 61, 3.00 at 81, where 14 - the same recipe with the tracker's offsets - held its window's
       l between 1.30 and 1.51 from round 1 to 101; and its gradients' median norm two to four times 14's at the same
       rounds (22.5 against 6.1 at round 1, 6.9 against 2.7 at 81). The pose command doubles the window's distance
       from the first round and the learner drifts it up, not down: 24's 0.095 at round 48 is no slow start. Before
       16 or 26 command by pose, the pose path is to be read, in this order: the command's zero (each joint's range's
       middle, where the tracker's is the reference's pose); the pose command's adjoint (DF2) on a whole window, its
       gradient against a finite difference of the window's T; the ramp; the ranges' margin.
    23 stopped at round 179: its rule's round 192 is to be run again from its recipe, as 24's and 25's rounds are.

- Dec 18: THE JOURNAL MOVES (`robotgpu_plan.md` v8's D19 - Simon: "One journal in v8"). From here every entry of this
  plan's work is written in `robotgpu_plan.md`'s section 10, by every session, the cloud's included. This file keeps
  DynaFlow+'s design (sections 2 to 11) and its decisions D1 to D13, all in force; its order of work (section 12) is
  merged into v8's section 4 (phases A to D: DF8 continued on the laptop by day, G1's attempt tonight). D14 made
  DynaFlow+ the critical path of the merged plan.
