# zimrnum_flow - draw a distribution, watch noise flow into it - the plan (v1, Dec 6 2026)

STATUS: FINAL (Dec 6) - every decision of section 6 agreed by Simon ("Agree with all"): D3 and D7-D10 his (D3 time
downward; D7 both pairings, a toggle; D8 the GPU and the CPU, a toggle; D9 the page's rows with the robot's mean flow
kernels; D10 the jump share and the floor c), D1, D2, D4-D6, D11 and D12 Claude's. Written under claude.md's "MAKE A
PLAN" procedure (claude.md:146). NOTHING IS IMPLEMENTED: a final plan is not permission to start - S1a, on Simon's go.
Every build and test is his to run. Every claim about the code was read and is cited `file:line` as of Dec 6: the kit
has another writer (the robot's Track K edits zn_mlp.zig and kit_mlp.zig daily), so the names are the anchors and the
line numbers drift.

REVISION 1 AGREED (Dec 8, section 8; Simon: "Agree. Proceed"): THE PAPERS' PICTURE, on Simon's ask - time to the
right, the drawing at t = 0 on the left growing leftward, the noise at t = 1 on the right, the convention MeanFlow's and
iMF's; and the velocity curves of his explainer on the board, the probe and the sampler's paths both. D13 and D15 his,
D14 Claude's. DONE Dec 8-9, every stage written and checked: R1 (the convention), R2 (R2a the board turned, R2b the
code's words and the averaged loss), R3a (the probe), R3b (the sampler's paths). S2c, THE CPU's JOB AND THE TOGGLE,
written and checked Dec 9: the job (kernels.zig, its checks, build.zig's two lines; the journal, 19:15) and S2c-ii,
the page's CPU machine and the seamless toggle - the page starts on the CPU (the journal, 19:35). G10, a breakpoint
in a kernel on the job's thread, is Simon's to try. Next: S3, the mean flow - Simon's go given Dec 9 ("Yes, S3
next"); it starts once the 30-hour run from 22:00 has freed the laptop (section 5, S3 AS IT STANDS).

REVISION 2 WRITTEN (Dec 19, section 9; Simon: "write it up as Revision 2, and take the decision" - so D17 to D32 are
Claude's, each with its options and reason): THE MEAN FLOW MADE VISIBLE, AND x-PREDICTION. Every line of iMF's
training step and every figure of Simon's explainer gets a picture on the board - from the exact field first, then
from the network beside it: the probe's chord to a dragged time r, its foot (x-prediction's picture), the area and
the identity's sliver in a strip under the board, the two wires (iMF's and MeanFlow's) at the probe; three methods
(flow matching, iMF, the original MeanFlow) and two outputs (a velocity, or a landing: DynaFlow+'s X1-hat, JiT's,
pMF's); learning shown by the field's gap and W1 instead of a flat loss. S3 is folded in (S3a is U5, S3b U6, S3c U2
and U6). Ten stages, U1 to U10, the first four in the page's own files. Simon's go Dec 19 ("Proceed"): U1 to U6 DONE
Dec 19, U7 (the journal, 09:30 to 14:55) and U8 (17:30 - the page Bob's from there, in the branch `zimr_bob`, on
Simon's word); the stages go on in order, each green before the next - U9, the jumps' triangle and the batch on the
board, DONE Dec 19 (22:10, seen headless and improved); U10, the tour, the panel's sections and S4, DONE Dec 20 (08:20,
the launcher with a build.zig change) - the phone's screenshots are Simon's. P-A's drift measured Dec 20 (08:55): iMF's
floor c loses the long jumps, the rate only sets the pace - the journal. Revision 2 is done but for the phone's look.
REVISION 3 FINAL Dec 20 (section 10; Simon: "Agree with all six, the plan is final. Don't implement yet."): the
sampler with noise, a training set, minibatch OT, the floor's lesson told; D33 to D38 decided; each stage on his go.

THE ASK (Simon, Dec 6): "Look at our zimrnum-fit example, that tests our mlp on cpu/gpu . I want to do something
similar for flow matching. I am thinking we should be able to draw the desired 1D distribution, and see samples move
from the normal, to the distribution, by moving through the velocity field, and go accumulate in bins that will show
that we are actually achieving optimal transport. Brainstorm ways to make this demo very interesting. Maybe we want a
version that will not use neural networks, and just run the algorithm for flowmatching directly by splatting the x0-x1
segments from noise to data into the velocity field? So we could have a nice visual proof that flow matching works? We
could also have a version with improved mean flow matching, to gather intuition about this math? Brainstorm, make a
good plan."

THE PAGE IN ONE PARAGRAPH. A Galton board you program by drawing the pile you want. At the top, the noise: a standard
normal. At the bottom, your drawing: a density you reshape by dragging, as zimrnum_fit's curve is reshaped. Between
them time runs downward from 0 to 1, and particles fall from the noise through the velocity field - each coloured by
its rank in the noise, blue at the left to red at the right - into bins under the drawing. The bins fill into your
shape and their colours stay in order: no particle ever passes another, which in one dimension is exactly what makes
the landing map the optimal transport map, and a small plot beside the board puts every landing on that map's curve.
The field comes from one of four places, a stage each: THE EXACT ANSWER (closed form, no learning - what everything
else is measured against); COUNTING (Simon's splat: the noise-to-data segments averaged into a grid, no network - flow
matching with a table, and the visual proof that it works); A NETWORK (the kit's MLP trained by flow matching, as
zimrnum_fit trains its curve - on the GPU, or at a toggle on the CPU, the GPU's own kernels through their twin in a
job); and A MEAN FLOW (the same network trained by Improved Mean Flows, as the robot's chunk flow is since Dec 5 -
robotgpu_plan.md, KM). A slider takes the sampler from 64 steps down to 1: one Euler step
lands every particle on the drawing's mean, in the gap between its bumps; one jump along the average velocity - the
chord of each curved path - lands them where 64 small steps do.

WHAT TO LOOK FOR (the page's head comment, later):
  - in the counting mode, the training segments crossing like hair - and the falling particles never crossing;
  - the bins' colours in order, left to right; every dot of the map plot on the optimal transport curve;
  - at one step, the whole cloud on the mean; at one jump, the drawing;
  - the Gaussian preset: the target IS the noise, and the cloud still breathes in and out on its way down;
  - (S3) whether iMF's adaptive weight bends the bins away from the drawing (1.6's prediction).

WHAT WAS READ: zimrnum_fit's plan whole and its page (`examples/zimrnum_fit`: the head, `gpu_kernel_names`,
`pageLayout`, `drawWithThePointer`, `drawLossChart`, `drawPlot`, the batch, job and toggle functions by name;
`sketch.zig` whole; `kernels.zig`'s declarations - the job, its header, its registry);
`src/kit_mlp.zig` (`DenseActivation`, `KitNetwork`'s applications, `MlpOptimizer`, `Spec`, `TrainingState`, `KitMlp`
from `place` to `putState`, `KitSkipNetwork.tangent`, `KitFlow` whole); `src/gpu/zn_mlp.zig` (`Params`' flow and
mean flow fields, `forwardInput` and `dense_along_direction`, `dense_fwd`, `act_bwd`, `mse_bwd`, `mse_value`,
`adamStep`, `adam`, `sgd`, the flow policy's kernels, `flowConditionWidth`, `flowTimeColumn`, `flowPathScale`, the
mean flow's row draw and its kernels, `code_flow_rows`, `code_sample_begin`, the shortcut's three);
`src/gpu/zn_mlp_kernels.zig` whole; `src/gpu/zn_mlp_sizes.zig`'s sizes; `src/character_flow_kit.zig`
(`recordMeanFlowGradient`, `trainStep`, the mean flow's settings); robotgpu_plan.md's KM (959-1040); `src/plot.zig`
(`HeatmapSpec`, `plotHeatmap`); `src/plot_ui.zig` (`SeriesKind`, `Series`, `PlotState`'s maps, `ShowOpts`); build.zig
(zimrnum_fit's entry, `test-zimrnum-fit`, `test-goban`, `checkGalleryCatalog`); zimrmath's `erfc`; claude.md's plan
procedure, its rules on checks and its frame rule ("NEVER DO A WHOLE UNIT OF WORK INSIDE ONE FRAME").


## 0. The goals, stated so they can fail

  G1 DRAW AND SEE IT FLOW. A stroke changes the target on the frame it is drawn; within a second the bins lean toward
     the new shape (the exact and the counting modes); 60 frames a second throughout - natively, no frame past 21 ms
     on the desktop, by the panel's frames line.
  G2 THE BINS ARE THE DRAWING. In the exact mode at 64 steps, the landings' distance to the drawing (W1, 4.7) sits at
     the noise floor of the ring's 4,096 landings; in the counting mode within twice that once the counts have filled
     (bars set on the first runs).
  G3 THE MAP IS THE OPTIMAL TRANSPORT MAP. In both modes at 64 steps every landing (x0, x1) lies on
     T(x0) = F_1^-1(Phi(x0)) - the RMS gap under a bar set at S1 - and the bins' mean ranks rise from left to right.
  G4 COUNTING BECOMES THE EXACT ANSWER. The counted field's gap to the exact one (RMS, weighted by p_t) falls as the
     pairs come in, to a floor the grid and the memory set; the counted density matches p_t.
  G5 ONE STEP IS THE MEAN, ONE JUMP IS THE DATA. At one Euler step every particle lands in the bin of E[x1]; at one
     exact jump the map's gap stays under G3's bar. The network's mean flow at one jump: its W1 measured beside flow
     matching's at every K from 1 to 64 (R8, S3c's chart) - measured, not promised.
  G6 THE NETWORK LEARNS THE FIELD (S2). Its flow matching loss falls to within a bar of its floor (1.7), its field's
     gap falls, and the bins fill the drawing within ten seconds on the GPU at the default size (bars at S2); on the
     CPU it learns the same, slower, and the readout says how much slower.
  G7 IT WORKS UNDER A FINGER on the S23 FE: draw, every control, the panel sized by `scaleToViewport`.
  G8 EVERY ADDITION HAS A HEADLESS CHECK whose expected value does not come from the code under test (claude.md: "A
     CHECK MUST NOT TAKE ITS ANSWER FROM THE VALUE IT CHECKS") - a closed form, a second derivation, central
     differences, the twin against a host reference in f64 - each seen to fail once by its own failure line.
  G9 THE TOGGLE IS SEAMLESS (zimrnum_fit's G2). Flipping CPU and GPU mid-run carries the weights, both moments and the
     step count across - the kit's one layout on both machines - and the loss chart shows no jump at a flip: the same
     kernels, the same sums, agreeing to rounding.
  G10 THE CPU IS WHERE THE KERNELS ARE READ (zimrnum_fit's G6). Toggled to the CPU, a breakpoint in `line_flow_rows`,
     `act_tangent` or `mean_flow_gradient` stops there - natively under LLDB, on the job's thread - in the code the GPU
     runs.


## 1. The mathematics the page shows

THE PAPERS' CONVENTION throughout since Revision 1 (section 8, D14) - MeanFlow's, iMF's and the page's code: x ~ p_data
(the drawing), e ~ N(0, 1), independent unless a pairing says otherwise (section 3, C2); the straight path
z_t = (1 - t) x + t e - the data at t = 0, the noise at t = 1 - and its velocity e - x; the sampler runs from t = 1
down to 0. The kit keeps its own (zn_mlp.zig:8383-8385): s = 0 the noise, s = 1 the data, the velocity x - e - the
same flow relabelled, s = 1 - t and every velocity the negative; network.zig crosses between them, and 1.6 is written
in the kit's.

### 1.1 Flow matching - and why counting proves it

The loss L(v) = E (v(z_t, t) - (e - x))^2, t uniform on [0, 1]. Its minimiser is the conditional mean, the MARGINAL
velocity v*(z, t) = E[e - x | z_t = z], and following dz/dt = v* from z_1 = e ~ N(0, 1) back to t = 0 gives z(t) the
law of z_t at every t - at t = 0, the drawing (Lipman, Chen, Ben-Hamu, Nickel and Le 2023; Liu, Gong and Liu,
rectified flow, 2023; Albergo and Vanden-Eijnden 2023).

THE PROOF IN ONE LINE, which the counting mode draws. Each straight segment carries its mass at its own constant
velocity, so it satisfies the continuity equation on its own; the equation is LINEAR in the density and the flux, so
the sum of all the segments - density p_t, flux J_t - satisfies it too: d_t p_t + d_z J_t = 0. The averaged velocity
v* = J_t / p_t therefore carries p_t exactly as the segments do - while its paths, unlike the segments, never cross.
Counting measures p_t (C, the mass in each cell) and J_t (S, the velocities summed in each cell), and S / C is v*.

### 1.2 In one dimension the flow is the quantile map - and the quantile map is optimal transport

Integrating the continuity equation from minus infinity (no mass there): d_t F_t(z) + p_t(z) v(z, t) = 0, F_t the CDF
of z_t. Three consequences:
  - v = -d_t F_t / p_t. In 1-D a path of densities has ONE velocity field (no flux at infinity): whatever gets p_t
    right gets v right.
  - Along a trajectory, d/dt F_t(z(t)) = d_t F_t + p_t v = 0: every particle keeps its rank. The trajectories are the
    iso-quantile lines z(t) = F_t^-1(q), q = Phi(e), and no two cross.
  - The landing map is T(e) = F_0^-1(Phi(e)), the monotone rearrangement - in 1-D the optimal transport map for
    every convex cost of x - e (Santambrogio, "Optimal Transport for Applied Mathematicians", 2015, chapter 2).
BUT THE ROAD IS NOT OPTIMAL TRANSPORT's. OT's displacement interpolation moves each particle straight at constant
speed, z_t = (1 - t) T(e) + t e; flow matching's particles curve, along the iso-quantile lines of another path of
densities. Same map, another road. A pairing that gives each noise its own landing in training, x = T(e) (C2),
straightens the road too - and then a single Euler step is exact.
THE GOTCHA the Gaussian preset shows: with the target the noise itself, the particles still move. z_t's variance is
t^2 + (1 - t)^2 - a half at t = 1/2 - so the cloud contracts and re-expands. The map is the identity; the road is not.

### 1.3 The exact answer for a drawing

The page makes the drawing a mixture of narrow Gaussians: an atom at each of the drawing's grid points mu_a, its weight
w_a its height over all the heights, its width sigma_d one grid spacing - the drawn curve, smoothed by one sample. Given
an atom, (x, e) is jointly Gaussian, so z_t | a ~ N((1 - t) mu_a, S_t^2) with S_t^2 = t^2 + (1 - t)^2 sigma_d^2, and
everything is closed form:

    p_t(z) = sum_a w_a N(z; (1 - t) mu_a, S_t^2)           F_t(z) = sum_a w_a Phi((z - (1 - t) mu_a) / S_t)
    v(z, t) = sum_a r_a(z) [(t - (1 - t) sigma_d^2) (z - (1 - t) mu_a) / S_t^2 - mu_a]
    r_a(z)  = w_a N(z; (1 - t) mu_a, S_t^2) / p_t(z)              each atom's share of the mass at z

The bracket is E[e - x | z_t = z, a]: Cov(e - x, z_t | a) = t - (1 - t) sigma_d^2, over Var(z_t | a) = S_t^2. With
sigma_d = 0 it is (z - mu_a) / t; at t = 1 it is z - mu_a, so v(z, 1) = z - E[x]; at t = 0, v(z, 0) = -z (the noise
is independent of where it lands, and its mean is 0). Smooth at every t, the last included (S_0 = sigma_d). From F
come the iso-quantile lines, T, and the exact average velocity over a jump (1.5). The posterior form above and
-d_t F / p (1.2) are two derivations of one field: their agreement is a check (4.11), not a choice.

### 1.4 Counting is flow matching with a table

A grid of 64 time rows by 256 columns. Each pair (e, x) visits every row t_j; its point there, z_tj, splits between
the two nearest columns (weights 1 - f and f): C += weight, S += weight (e - x). The table's velocity S / C is a
kernel regression of e - x on z_t, converging to v* as the pairs grow and the cells shrink; C, normalised, is p_t.
With a memory - C and S times lambda < 1 every frame - it is a running mean, and a running mean is SGD on the flow
matching loss for a table with one weight per cell, at a rate of one over the cell's count: THE SAME LOSS AS THE
NETWORK's, ANOTHER FUNCTION CLASS. The two modes sit side by side on the page to say exactly that.

### 1.5 One step, one jump

Euler with K steps reads v at t_k = 1 - k / K: z_(k+1) = z_k - v(z_k, t_k) / K. At K = 1, z = e - (e - E[x]) = E[x]
for every particle: the whole cloud lands on the mean - for two bumps, in the gap between them. The AVERAGE velocity
over a jump from t back to r = t - h, along the true path, is MeanFlow's u:

    u(z, r, t) = (z - Z_(t->r)(z)) / (t - r),          in 1-D   Z_(t->r)(z) = F_r^-1(F_t(z))

the slope of the CHORD of the curved trajectory. A sampler of K jumps, z_(k+1) = z_k - u(z_k, t_k - 1/K, t_k) / K,
lands exactly at every K; at K = 1, u(e, 0, 1) = e - T(e). The exact mode shows both samplers, so the reason for mean
flows is on the page before any network learns one: Euler along the tangent collapses, the chord does not.

### 1.6 Improved Mean Flows, in the kit's convention - and a prediction

MeanFlow (Geng, Deng, Bai, Kolter and He 2025) learns u through the identity v = u - h u', u' = du/dt along the path
with the landing held (derived at zn_mlp.zig:8784-8792). Improved Mean Flows (Geng, Lu, Wu, Shechtman, Kolter and He,
arXiv 2512.02012), as the kit has it (robotgpu_plan.md:959-1040): the network u(x, t, h); a share of the rows jump
(start and landing from logit-normal(0.4, 1), the earlier the start: `meanFlowRow`, zn_mlp.zig:8386), the rest jump
nothing - plain flow matching. For a jump row: the boundary pass v_hat = u(x_t, t, 0); the direction (v_hat, 1, -1) in
(x, t, h) - the network's own velocity, iMF's first finding, where MeanFlow took the data's x1 - x0; u' along it by a
tangent pass; the compound V = u - h sg(u') regressed onto x1 - x0, each row weighted 1 / sg(|e|^2 + c), c = 0.01
(`mean_flow_gradient`, zn_mlp.zig:8807).

A PREDICTION THE PAGE CAN TEST, at its starkest in 1-D. With that weight the expected gradient at a row's output is
E[e / (e^2 + c)] - the gradient of E[log(e^2 + c)] / 2, a Cauchy M-estimator - whose fixed point is not the conditional
mean once x1 - x0 given x_t spreads far wider than sqrt(c) = 0.1. Near t = 0 it spreads as the whole drawing does, and
the estimate leans to the conditional MODE: for two bumps of 0.3 and 0.7, toward the heavier. If so, the field is not
v*, the continuity equation no longer holds, and the bins should come out heavier on the big bump than drawn - against
the exact answer, a number. With c large the weight is a constant, which Adam's step ignores, and the bias should go.
In high dimension |e|^2 concentrates and the weight is nearly one constant across rows (iMF's images); the robot's
chunk code is 32 numbers, in between. Worth knowing before KM4 judges the mean flow on the robot.

### 1.7 The loss floor

Flow matching's loss never reaches zero: L(v*) = E (e - x)^2 - E_t E_(z ~ p_t) v*(z, t)^2 = E Var(e - x | z_t), the
spread of the targets the field averages. With e independent and of mean 0, E (e - x)^2 = 1 + E x^2; the second term
is the time average of sum p_t v^2 over the exact tables. The loss chart draws the floor; what learning removes is the
excess over it. The same number in the kit's convention: every target and every velocity there is the negative.


## 2. What exists - verified in the code

### 2.1 zimrnum_fit, the sibling

  - The page: the drawing's plot not interactive (no pan or zoom - dragging draws: `drawWithThePointer`,
    zimrnum_fit.zig:1410, anchored on the press frame), a loss chart under it (`drawLossChart`, 1425), the panel by
    `scaleToViewport` (`pageLayout`, 1381); the GPU as batches - one in flight, both landings polled every frame, the
    steps a batch steered by the frames (`steerStepsPerBatch` 835, `submitBatch` 852, `collectBatch` 880); the GPU's
    pipe made in the background from the page's kernel list (`gpu_kernel_names`, 70); the speed log.
  - The CPU machine (what D8 takes over): the job in `kernels.zig` - `TrainHeader` (42), `networkSpec` (86),
    `fitsTheKit` (111), `trainSteps` (126), the registry with `.globals = .lent_to_one_job` (202-205), so natively its
    jobs run on a thread one at a time; on the page, the chain (`steerStepsPerJob` 624, `takeResult` 668, `collectJob`
    700, `submitJob` 729), the inline contrast (`runJobHere` 714) and the toggle (`takeTheGpu` 914, `takeTheCpu` 942,
    `switchMachines` 977). In build.zig, the entry's `.job_kernels = true` (8463) and the job checks' module graph
    (`JobKernelModules`, 9903). Its measured speeds: the CPU 41-64 steps a second at 3 x 64 over 512 rows, the GPU
    about 1,000 (its plan's journal, Nov 22).
  - `sketch.zig`: 512 samples with a target each, `paintSegment` (sketch.zig:62) filling every sample between two
    pointer positions - the stroke this page needs, its heights at or above zero.
  - build.zig: the app's entry and its kernels (8461-8484); `test-zimrnum-fit` (9898-9916); `test-goban` (9918), the
    pattern for this page's pure files - a quick test root built from an example's own files with `zm` alone, Debug,
    recompiled incrementally under `--watch`; `checkGalleryCatalog` (3559), which stops the configure step for an app
    without a card - so the card comes with the first build.
  - Its journal's lessons, for S2 on the phone: barriers deep in `if`s, `~` once translated as `!`, the smoke
    harness's background pipelines.

### 2.2 The kit

  - `KitMlp` (kit_mlp.zig:1443): dense layers of relu, tanh or elu (`DenseActivation`, 326), one application of
    `rows`, Adam or SGD (`MlpOptimizer` 1391, `Spec` 1397), its training state out and in (`TrainingState` 1428,
    `requestState` 1820, `putState` 1847), `fits` (1504). Its step - forward, `mse_value`, `mse_bwd`, backward, the
    optimiser - is `recordStep` (1684) and `recordOptimizerStep` (1711), both private; its batch is uploaded
    (`setBatch`, 1659), and every step of a recording reads the same one.
  - `KitNetwork` (531): `application` (861), `forwardOnlyApplication` (872), an application's `forward` (1057),
    `forwardRows` (1068), `backward` (1181); `forwardHost` (703).
  - Sizes (zn_mlp_sizes.zig:12-21): activations 2^21 floats, their gradients 2^20, each parameter buffer 2^18. A
    forward over the field's whole grid - 16,384 rows through three hidden layers of 64 - is 3.2 million activations:
    THE GRID IS EVALUATED IN CHUNKS (4.8).
  - THE FLOW KERNELS: `flow_time_features`, `flow_euler_step`, `flow_path_points` (zn_mlp.zig:7431-7481); the hashed
    draws (`latGaussian` 6961, `latUniform` 6974, `latStepSeed` 6980); `KitFlow` (kit_mlp.zig:3382), the student's
    flow, on wide rows [condition | x | time features].
  - THE MEAN FLOW (Track K's KM2, built Dec 5, aligned with iMF's code Dec 6): `meanFlowRow` (zn_mlp.zig:8386),
    `mean_flow_boundary` (8664), `mean_flow_tangent_rows` (8747), `mean_flow_gradient` (8807), recorded by
    `ChunkCodeFlow.recordMeanFlowGradient` (character_flow_kit.zig:4358) over the chunk code's rows
    [z | condition | goal (2) | t | h] (`code_flow_rows` 8453; the time's column from `flowTimeColumn` 7577, used at 14
    places). Defaults: a jump share of 0.5, logit-normal(0.4, 1), the floor 0.01 (character_flow_kit.zig:1989-1992).
    robotgpu_plan.md:957 lists the chunk code's flow among what was "NEVER YET SEEN ON A REAL GPU". `Params` has free
    words beside the flow's fields (`_p43`, `_p44` to `_p46`, zn_mlp.zig:557-565).
  - THE TANGENT PASS (KM1): `KitSkipNetwork.tangent` (kit_mlp.zig:2853) and its f64 host twin (`tangentHost`, 3154),
    built from the blocked forward along a direction (`dense_along_direction`, zn_mlp.zig:562 and 720), `gelu_tangent`
    (2304) and `norm_tangent` (2521). For `KitNetwork`'s dense layers it was NOT built: "no reader"
    (robotgpu_plan.md:982-984). A dense activation's Jacobian is diagonal, so its tangent is the backward's own
    product - `act_bwd` (zn_mlp.zig:767) multiplies by `derivative(y, act)` (644) from the forward's outputs - but in
    the gradients' buffer, where a tangent cannot live (the forward along a direction writes the activations).

### 2.3 Plots and maths

  - plot_ui: a heatmap series (`SeriesKind.heatmap`, plot_ui.zig:279; `plot.HeatmapSpec`, plot.zig:481 - a colormap
    over [min, max] tiling a data rectangle, a filled rectangle per cell, plot.zig:2017), bars, shaded areas, scatter,
    a colour bar (`ShowOpts.colorbar`), ticks with labels of the caller's (`y_tick_values`, `y_tick_labels` - the time
    axis can read 0 at the top); `PlotState.plotToPixels` (216) and `getPlotMousePos` (231) for the particles, drawn
    in the plot's draw list with a colour each.
  - zimrmath: `erfc` (zimrmath.zig:2353), so Phi(z) = erfc(-z / sqrt 2) / 2, on the host and in a kernel. No inverse
    normal CDF - and nothing here needs one: x0 is drawn, then ranked by Phi.


## 3. The brainstorm - every idea, and what became of it

CORE: in the stage named. ASK: a decision of section 6. LATER: section 7, each on its own go. NO: rejected, and why.

THE PICTURE
  V1  time downward, a Galton board: the noise on top, the bins at the bottom under the drawing - CORE S1 (D3, Simon)
  V2  time to the right, the papers' figure: the densities as sideways profiles at both ends - NO (D3, Simon); CORE R2
      since Dec 8, with the papers' convention (D13, Simon)
  V3  time upward, bubbles rising - NO: the bins would hang from the top
  V4  one line of particles animated in time, no space-time plane - NO: it hides the paths, which are the story
  V5  a 3-D surface of p_t over (x, t), with plot3d - LATER
  V6  the background: the density p_t, the velocity v (a diverging map), or none - CORE S1
  V7  the exact paths - iso-quantile lines - faint under the particles - CORE S1
  V8  particles coloured by their rank in the noise - CORE S1 (the OT story in colour)
  V9  the training segments, x0 to x1, faint in the counting mode: they cross, the paths do not - CORE S1

WHERE THE FIELD COMES FROM
  F1  exact, closed form (1.3) - CORE S1
  F2  counting, Simon's splat (1.4) - CORE S1
  F3  the network, by flow matching - CORE S2
  F4  the mean flow, by iMF (1.6) - CORE S3
  F5  a kernel regression with a bandwidth knob instead of the grid - LATER (the cell is a bandwidth already)
  F6  a linear model on random Fourier features, between the table and the network - LATER
  F7  the shortcut model (the kit has it, zn_mlp.zig:8577) - LATER (KM4 weighs it against the mean flow)
  F8  consistency models; flow map matching (Boffi, Albergo and Vanden-Eijnden) - LATER
  F9  the exact field of a FINITE training set - LATER (X1)

PAIRINGS
  C1  independent - CORE S1
  C2  sorted, x1 = T(x0) - minibatch OT in 1-D is a sort: straight roads, one Euler step exact - CORE S1 (D7, Simon)
  C3  minibatch OT with a batch size slider, from independent (1) to sorted (many) - LATER
  C4  anti-sorted, the worst pairing: every segment through one point - LATER
  C5  reflow (rectified flow): retrain on the network's own landings - LATER (in 1-D it ends at C2)

PATHS
  P1  straight (rectified flow; the kit's) - CORE
  P2  variance-preserving, a diffusion's cosine path - LATER (another road, the same map)
  P3  Lipman's sigma_min path; stochastic interpolants with a noise bump - LATER

SAMPLERS
  S1  Euler, K steps, 64 down to 1 - CORE S1
  S2  K jumps along the average velocity - the chords - CORE S1 (exact), S3 (network)
  S3  Heun, RK4 - LATER
  S4  stochastic, Euler-Maruyama with the score from v: the colours mix in the bins, the distribution holds - LATER
      (strong: it shows that the ODE is what makes it OT)
  S5  time grids denser near the data - LATER

READOUTS
  R1  W1 between the landings and the drawing - CORE S1
  R2  the map plot, (x0, x1) on the OT curve, and its RMS gap - CORE S1
  R3  the field's gap to the exact field, weighted by p_t - CORE S1 (counting), S2 (network)
  R4  the loss against its floor - CORE S2
  R5  the frames line (zimrnum_fit's) - CORE S1
  R6  rank inversions: one long Euler step can make particles pass each other (1 + h d_x v < 0) - LATER
  R7  a probe line: the particles' histogram at any t against p_t - LATER
  R8  error against steps: W1 at K = 1 to 64, flow matching against the mean flow - S3c (Simon, Dec 9: "Add R8 to
      S3"; the one-step story in one chart)
  R9  the continuity equation's residual as a heatmap - NO (R7 says the same, legibly)
  R10 the loss by time: where in t the network struggles - LATER

INTERACTION
  I1  draw the target by dragging (sketch.zig's stroke) - CORE S1
  I2  presets: two bumps (the default) and the Gaussian (1.2's gotcha) - CORE S1; more shapes LATER
  I3  draw the noise too: transport between any two drawings - LATER
  I4  pick a particle and follow it, with its segment - LATER
  I5  the fall's speed, the particles' count, pausing and scrubbing time - LATER (fixed defaults)

THE NETWORK
  N1  trained while its mode is shown, its state kept across modes - CORE S2
  N2  zimrnum_fit's knobs: layers, width, relu or tanh, Adam or SGD, the rate - CORE S2
  N3  the CPU's twin in a job, a toggle, breakpoints in the kernels - CORE S2 (D8, Simon)
  N6  zimrnum_fit's inline contrast ("run on this thread") and its speed log - LATER (zimrnum_fit teaches both)
  N4  the time as sine-cosine features, as KitFlow reads it - NO (raw t serves in 1-D; one thing fewer)
  N5  the page's own rows kernel, the robot's three mean flow kernels - CORE S2, S3 (D9, Simon)

THE MEAN FLOW
  M1  the jump share: 0 is flow matching, the robot's 0.5 - CORE S3
  M2  the floor c: iMF's 0.01, or large - plain squared error (1.6) - CORE S3 (D10, Simon)
  M3  the direction: the network's own (iMF) or the data's (MeanFlow) - LATER (D10, Simon; free: a pointer, no kernel)
  M4  the times' law (logit-normal's location and scale) - LATER
  M5  a heatmap of u(x, t, h) at a chosen h - LATER

BEYOND
  X1  memorisation: a training set of N draws, whose exact field lands every particle on one of them - does the
      network? - LATER (strong)
  X2  a 2-D page: paint a density; the mixture's closed forms still hold, OT's map has none - LATER, a plan of its own
  X3  two drawn classes and guidance: CFG, and iMF's gain as a column (KM3) - LATER
  X4  sound - NO


## 4. The design

SINCE REVISION 1 (section 8, done Dec 9) the board is turned and the math is the papers': time across, the noise at
t = 1 on the right, the drawing's strip left of t = 0, one plot for the board where 4.2 has the fall over the bins, and
falling.zig is particles.zig (`Cloud` where it says the fall). What follows is the design as it was written on Dec 6,
kept for its reasons; section 8 and the code say what the page is now.

### 4.1 Files

    examples/zimrnum_flow/zimrnum_flow.zig   the page: layout, the board, the bins, the map, the panel, the frame
    examples/zimrnum_flow/target.zig         the drawing (heights over 512 samples, the presets) and its mixture:
                                             atoms, weights, the quantile table, the draws - pure, `zm` only (S1)
    examples/zimrnum_flow/exact.zig          the exact tables (1.3, 1.5, 1.7), in f64 - pure (S1)
    examples/zimrnum_flow/counting.zig       the counted table (1.4) - pure (S1)
    examples/zimrnum_flow/falling.zig        the particles, the sampler, the landings' ring, the readouts - pure (S1)
    examples/zimrnum_flow/tests.zig          the pure files' checks, step `test-zimrnum-flow` (S1)
    examples/zimrnum_flow/network.zig        the page's trainer on the kit: its steps and field chunks - one set of
                                             calls for both machines (S2-S3)
    examples/zimrnum_flow/kernels.zig        the CPU's job: header, payload, result, registry (S2, zimrnum_fit's shape)
    examples/zimrnum_flow/kernels_tests.zig  the job's checks, step `test-zimrnum-flow-job` (S2, `JobKernelModules`)
    src/kit_mlp.zig, src/gpu/zn_mlp.zig, src/gpu/zn_mlp_kernels.zig, src/kit_mlp_tests.zig, src/gpu_learn_tests.zig,
    tools/vk_host_test.zig                   the kit's additions (4.8, 4.9) and their checks (S2, S3)
    build.zig                                the app's entry (S1 without kernels; S2 adds them), `test-zimrnum-flow`
    src/web/manifest.json                    the card (S1, for `checkGalleryCatalog`; its final text at S4)
    src/notes/examples_catalog.md, src/web/readme.html, the launcher                                    (S4)

### 4.2 The picture

Wide (the desktop): the board on the left, about two thirds of the width; the panel at the right, as zimrnum_fit's. The
board is three plots over one x axis, [-4, 4]:

    THE NOISE   a short strip: N(0, 1) as a filled curve, coloured by rank along x
    THE FALL    the tall middle: x across, t down from 0 at the top to 1 at the bottom (the ticks relabelled); the
                background heatmap (density or velocity, 64 x 256 cells), the exact paths (21 iso-quantile lines),
                the counting mode's newest segments, and the particles (2,000 dots, each in its rank's colour)
    THE BINS    the drawing as a curve, and the landings as 64 bars, each bar the colour of its landings' mean rank;
                dragging here draws (not interactive - no pan or zoom - as zimrnum_fit's plot)

Beside the bins, a square plot: THE MAP, x0 across and x1 up - the ring's landings as dots in their rank's colour, and
T, the OT map, as a line. Under the panel's readout, from S2, the loss chart. Narrow (the phone): the board on top, the
map and the panel under it, the panel scrolling under a finger (ui.zig's touch-pan, as zimrnum_fit's).

### 4.3 The drawing and its mixture (target.zig)

  - Heights over 512 samples evenly on [-4, 4], drawn with sketch.zig's stroke, clamped to [0, the plot's top]. The
    bins' plot shows them in the drawing's own units, and the bars are scaled to the drawing's area, so nothing jumps
    when a stroke changes the total. A drawing with no height left keeps the last mixture, and the panel says so.
  - The mixture (1.3): an atom per sample above zero, weight height / sum of heights, width sigma_d one spacing (8/511).
  - THE QUANTILE TABLE: x1 = Q(u), 1,025 knots of the mixture's F_1^-1 (exact.zig's F_1 inverted on a fine grid),
    straight between them - what the counting mode draws from on the host, and what the network's rows kernel draws
    from on the device (S2): one table, one distribution. Q's straight pieces stray from the mixture by under a
    thousandth of a quantile, below the bins' noise.
  - Presets: TWO BUMPS, the default - 0.3 at -1.8 and 0.7 at 1.5, each of spread 0.3, its mean 0.51 in the gap (the
    drawing there under 1% of its tallest); and THE GAUSSIAN, the noise's own N(0, 1) (1.2's gotcha).
  - The sorted pairing reads the same table: T(x0) = Q(Phi(x0)) - no table of T of its own.
  - A version number moves on with every change (sketch.zig's), so the exact tables and the network see when their
    target is stale.

### 4.4 The exact tables (exact.zig)

On the host, in f64, from the mixture:
  - p_t and F_t on 65 time rows (t_j = j / 64, the last t = 1) by 256 columns; v on the first 64 rows, the steps' times;
  - T, read from the quantile table of 4.3 at Phi(x0) (F_1 and its inverse are target.zig's);
  - the 21 iso-quantile lines (q from 0.025 to 0.975), a point a row: F_t^-1(q), each row's F inverted;
  - the jumps for the sampler's K (1.5): u(x, t_k, 1/K) on K rows by 256 columns, from F's rows k (64 / K) and
    (k + 1)(64 / K) - every K the slider offers divides 64, so both rows are on the grid;
  - the loss floor (1.7); under the sorted pairing (D7), that pairing's field and paths instead (each row's straight
    lines inverted: x0 from (1 - t) x0 + t T(x0) = x, monotone in x0).
THE FRAME BUDGET (claude.md, "NEVER DO A WHOLE UNIT OF WORK INSIDE ONE FRAME"): 65 rows x 256 columns x up to 512
atoms is 8.5 million Gaussians, tens of milliseconds - so the tables are refreshed a few rows a frame, the stalest
first, within about 3 ms (each row stamped with the drawing's version); T and the quantile table first, as they are
cheap. While a stroke goes on, the exact field trails it by a fraction of a second, and the panel says how fresh it is
("exact 41/65"). Atoms past 6 S_t from a cell are skipped. The cost is measured at S1 (G1); if the phone needs it,
fewer atoms (the drawing pooled in pairs).

### 4.5 Counting (counting.zig)

  - The table: 64 rows (the steps' times, t_j = j / 64) by 256 columns, C and S in f32.
  - Each frame 2,048 pairs: x0 from N(0, 1) (the page's own seeded generator), x1 = Q(u) - or, under the sorted pairing,
    x1 = T(x0). Each pair splats into all 64 rows (1.4): 131,072 splats, about a millisecond.
  - The memory: C and S times lambda = exp(-frame seconds / 2) every frame, so a new stroke is counted in within
    seconds. "Count afresh" empties the table.
  - The newest 256 pairs kept, to draw as segments.
  - A cell with almost no count (under a hundredth of a pair) has no velocity: drawn empty, and read as its row's
    nearest counted cell by a particle that strays into it.

### 4.6 The particles and the sampler (falling.zig)

  - 2,000 particles, each with its own x0 (from N(0, 1)), its rank q = Phi(x0) (its colour) and its start; a fall lasts
    2.5 seconds, the starts spread so the stream is steady.
  - THE SAMPLER: K steps of 1/K, K in {1, 2, 4, 8, 16, 32, 64} (a slider over the powers of two). At step k a particle
    reads the field's row for t_k and moves to x_(k+1) - along the velocity (Euler: v's row k (64 / K)) or along the
    average velocity (a jump: row k of the jumps' table) where the field has one: the exact mode, and from S3 the
    network's mean flow. Between two steps it is drawn on the straight line from (t_k, x_k) to (t_(k+1), x_(k+1)): at
    64 steps a curve, at one a single straight jump. Along a row, linear interpolation over the 256 columns.
  - THE LANDINGS: at t = 1 the particle's (x0, x1) enters a ring of the last 4,096 landings, and the particle starts
    again at the top with a new x0. The ring is the one source of the bins (a histogram of x1 in 64 bins, each bar
    coloured by its landings' mean rank), of the map plot's dots, and of the readouts (4.7). A change of the field's
    source, of K or of the pairing empties it - its landings belong to another field; a stroke does not, so the bins
    visibly flow from the old shape to the new one.

### 4.7 The readouts

  - LANDED: W1 between the ring's x1 and the drawing - in 1-D the mean of |x_(i) - Q((i - 1/2) / n)| over the sorted
    landings - beside the noise floor: the same W1 of 4,096 exact draws, measured once per drawing.
  - THE MAP: the RMS of x1 - T(x0) over the ring.
  - THE FIELD (counting; the network from S2): the RMS gap to the exact v over the cells, each weighted by p_t.
  - THE NETWORK (S2): steps, the loss and its floor, steps a second.
  - THE FRAMES: zimrnum_fit's "frames N ms, worst M ms"; the exact tables' freshness.

### 4.8 The network (S2) - flow matching, on the GPU or the CPU

ONE NETWORK FOR S2 AND S3: u(x, t, h), the kit's dense MLP - inputs x, t and the jump h, one output. S2 trains it with
every h at 0, plain flow matching (the h column's weights take no gradient while it reads 0); S3 makes a share of the
rows jump. Default 3 x 64 tanh, Adam at 3e-3 (zimrnum_fit's knobs and panel), 1,024 rows a step.

THE STEP, K_steps of them in one recording - zimrnum_fit's batches: one in flight, `steerStepsPerBatch`'s steering:
    the rows    `line_flow_rows`, NEW, one thread per row: x0 = `latGaussian`, u = `latUniform`, x1 = Q(u) from the
                quantile table in the activations (or Q(Phi(x0)) = T(x0) under the sorted pairing), t uniform - S3:
                `meanFlowRow`'s start and jump - each under the step's own seed (`latStepSeed`); the inputs
                [x_t, t, h] into KitMlp's batch region, the target x1 - x0 into its targets' region. The table is
                uploaded when the drawing changes, before a recording, as `setBatch` uploads a batch
    the rest    KitMlp's own step: forward, `mse_value`, `mse_bwd`, backward, Adam or SGD
KIT CHANGES (kit_mlp.zig): `recordStep` public, so that a page records its own rows before each step; `Spec.field_rows`,
a forward-only application of that many rows beside the training one, with `recordFieldChunk(first_row)` and
`requestFieldChunk(gpa)`; `fits` counts it. Nothing changes for KitMlp's callers: zimrnum_fit and robot_world, and
their tests, read as before.
THE FIELD: the 64 x 256 grid of (x, t, 0), in chunks of the field application's rows - 4,096 at the default size,
fewer for a wider network, as `fits` decides - one chunk a batch in turn, each read back (a range request) into the
page's copy of the field; the particles read that copy as they read the exact or the counted table. S3 adds the jumps'
grid for the sampler's K, (x, t_k, 1/K) on K x 256 rows, the same way.
THE LOSS: `mse_value`'s loss each batch, read back with the chunk; the floor from the exact tables (1.7); the chart is
zimrnum_fit's - coloured by machine - the floor a line across it.
ONE TRAINER, TWO MACHINES (D8): network.zig's calls - the rows, the step, the field chunk - are the same on the GPU's
pipe and on a `.cpu` pipe over the twin's buffers, as zimrnum_fit's KitMlp is.
THE CPU's JOB (zimrnum_fit's shape, `kernels.zig`): `trainSteps` - its header the steps K, the shape, the optimiser,
rate and momentum, the steps taken (Adam's corrections), the pairing, a fresh start's seed, which field chunk to
evaluate (S3: the jump share and its knobs); its payload the state (unless fresh) and the quantile table (8 KB);
its result a head (steps, parameter count, loss), the state, the field chunk. The body: a `.cpu` pipe, the trainer
with the header's spec, `putState`, the tables uploaded, K steps, the chunk's forward, everything written out - a
breakpoint in any kernel stops here, on the job's thread (G10). The registry's globals `.lent_to_one_job`; one job in
flight, polled into a buffer owned once, K steered to about two frames (`steerStepsPerJob`). The twin is slow - 41-64
steps a second at 3 x 64 in zimrnum_fit, over half these rows - so the CPU's field chunks are smaller and the field
fills over more jobs: their size set at S2 from the job's measured time.
THE TOGGLE (zimrnum_fit's `switchMachines`): CPU to GPU once the job in flight has landed, the GPU's network taking the
page's state (`putState`); GPU to CPU once the batch has landed, its state asked back (`requestState`) for the next
job. Nothing is submitted while a switch is pending, so no step is lost. The page starts on the CPU - a job needs no
pipelines - and the GPU is offered once its pipelines are made (`initGpuInBackground`). The kit twin's static buffers
(about 21 MB) are in the page's main wasm and in each worker, as they are in zimrnum_fit's.

### 4.9 The mean flow (S3)

THE STEP, as `ChunkCodeFlow.recordMeanFlowGradient` records it (character_flow_kit.zig:4358), on the page's rows:
    the rows       `line_flow_rows` with the jump share: `meanFlowRow`'s start and jump (zn_mlp.zig:8386)
    the boundary   the jump rows' h set to 0 (`mean_flow_boundary`), the network's pass over them: v_hat
    the direction  (v_hat, 1, -1), h given back (`mean_flow_tangent_rows`)
    the pass       the forward over every row: u, its values kept
    the tangent    u' along the directions on the jump rows: `KitNetwork`'s tangent for dense layers, NEW - KM1's
                   deferred half: per layer the blocked forward along the direction (`dense_along_direction`), then
                   `act_tangent`, NEW: the move times derivative(y, act), in the activations
    the gradient   V = u - h u', its error against x1 - x0, each row weighted 1 / (|e|^2 + c) (`mean_flow_gradient`)
    the rest       the backward, and the optimiser's step (`recordOptimizerStep` public)
THE ROBOT's KERNELS ON THE PAGE's ROWS (D9): the three mean flow kernels find the time's column with `flowTimeColumn`,
in the chunk code's layout [z | condition | goal | t | h]. One new parameter, `flow_time_column` - one of `Params`'
free words, so the uniform's size is unchanged - where 0, the default, reads as today's layout (every call of the
robot's unchanged, bit for bit), lets them read the page's [x | t | h]. With the path's scaling off (its slope 0) and a
spread of 1, their arithmetic - the draws, the direction, the compound velocity, the weight - is the robot's own,
checked against an exact answer on real GPUs and on the phone. Two things the page owes them: the targets x1 - x0 in
the gradients' buffer, where `mean_flow_gradient` reads them (S2's flow matching keeps them in the activations, for
`mse_bwd`); and each row's x1 kept where `mean_flow_tangent_rows` reads the robot's codes (`codePathPoint`), because
the term the zero slope multiplies is still read - and zero times a NaN is a NaN.
THE SAMPLER: the jumps' grid (4.8) drives K jumps; the v grid (h = 0) drives Euler. The panel (D10): the jump share
(0 to 1; 0 is S2's flow matching) and the floor c (iMF's 0.01 up to 10^4, on a slider over its log10 - at the top the
weight is all but constant, and Adam's step ignores a constant: plain squared error), with 1.6's prediction to look
at between the two ends.

### 4.10 The panel

    Field       (o) exact  ( ) counted  ( ) network          S3: + the jump share
    Machine     (S2) (o) CPU  ( ) GPU                        the GPU offered once its pipelines are made (D8)
    Pairing     (o) independent  ( ) sorted                   (D7)
    Sampler     steps 64 .. 1 (powers of two)      along (o) the velocity  ( ) the average velocity
    Show        background: density | velocity | none      [x] exact paths      [x] segments (counting)
    Drawing     Two bumps    Gaussian                       drag across the bins to draw
    Counting    Count afresh
    Network     (S2) Train / Pause, Reset; hidden layers, width, relu | tanh; Adam | SGD, rate, momentum
    Mean flow   (S3) jump share; the floor c (D10)
    Readout     landed W1 (floor), map gap, field gap; step, loss and floor, steps a second; frames

### 4.11 The checks

S1, in `test-zimrnum-flow` (the pure files; seconds to build and run):
  - EXACT, TWO DERIVATIONS: for two bumps, v by the posterior (1.3) against -d_t F / p (1.2) by central differences in
    t, at random cells, within 1e-6 relative - two code paths to one field.
  - EXACT, A CLOSED FORM OF ITS OWN: for a one-atom target N(mu, s^2) every path is affine in its noise,
    x(t) = t mu + sigma_t x0 with sigma_t = sqrt((1 - t)^2 + t^2 s^2): the iso-quantile lines against it, and RK4
    through the table's v landing on T(x0) = mu + s x0.
  - THE FLOOR: for N(mu, s^2), the tables' floor against the quadrature of
    1 + s^2 - (t s^2 - (1 - t))^2 / sigma_t^2 over t - the conditional variance's own formula.
  - THE SAMPLER: one Euler step lands every particle at E[x1] (summed from the weights, not read from v); one exact
    jump lands on T within 1e-3; 64 Euler steps on two bumps within G3's bar.
  - COUNTING: on two bumps, a million pairs counted with no memory, its field's gap (weighted) and its density's gap
    to the exact ones under bars set on the first run (seeded, so the same every run).
  - THE DRAWING: 100,000 draws through the quantile table against F_1, by Kolmogorov-Smirnov's 1% bar for that count.
  - THE RING: bins, mean ranks and W1 of a ring built by hand.
  Each seen to fail once by its own failure line: x0 and x1 swapped in the splat; the (1 - t) dropped from S_t; Euler
  reading the next row.
S2: `line_flow_rows` on the twin against a host reference of its draws, bit for bit (gpu_learn_tests); KitMlp's
existing tests unchanged; the page's trainer on the twin learning a Gaussian target's field (a learning check - the
slow tier - its bar from the first run); vk-host-test: the rows kernel on the device against the twin. THE JOB
(`test-zimrnum-flow-job`, zimrnum_fit's two): the job called as a plain function equals the trainer on the twin, bit
for bit - state, field chunk, loss - and one job of K steps equals K jobs of one, the state carried in the bytes,
every twin buffer poisoned with NaN before each run (claude.md, two CPU pipes are one set of buffers). THE HAND-OVER
(vk-host-test, zimrnum_fit's `runFitHandOver` on the flow's step): the network handed device to twin and twin to
device, each going on as the twin's own uninterrupted run, from a warm start.
S3: the dense tangent against central differences of `forwardHost` in f64 (an independent derivative), and the twin
against the host; the robot's mean flow test ("the chunk code's mean flow - starts and jumps drawn, the boundary, the
direction, the gradient", gpu_learn_tests.zig:8653) unchanged with `flow_time_column` at 0; one page step on the twin
against a host f64 reference of the gradient at the outputs; the page's mean flow on a Gaussian target learning
u(x, 0, 1) toward T(x) - x (the slow tier); vk-host-test: `act_tangent` and the tangent pass on the device; the job's
mean flow step equal to the trainer's on the twin, bit for bit.


## 5. Stages - each one or two small turns, each on Simon's go

  S1  THE COUNTING PAGE - no network, no GPU (4.2-4.7, the panel's first rows, S1's checks). S1a target.zig, exact.zig
      and their checks; S1b the page in the exact mode: the board, the particles, the bins, the map, the sampler, the
      readouts; S1c counting, the segments, the presets, the sorted pairing. Simon runs it natively and in a browser:
      G1-G5, all but the network's.
  S2  THE NETWORK (4.8): S2a the kit's changes and `line_flow_rows`, with their checks; S2b the network on the GPU -
      its batches and field chunks, the loss chart and its floor (G6); S2c the CPU's job and the toggle (G9, G10).
  S3  THE MEAN FLOW (4.9), on both machines: S3a the dense tangent, `act_tangent`, `flow_time_column`, with their
      checks; S3b the jump share, the jumps' grid, D10's knobs, in the trainer and so in the job - and 1.6's
      prediction looked at (G5); S3c R8, W1 against the steps, flow matching against the mean flow (D16).
      S3 AS IT STANDS (read against the code Dec 9, 20:40; Simon, the same evening: "Yes, S3 next"). It starts once
      the 30-hour run that begins at 22:00 has freed the laptop - and its kit edits wait for that too: the run is
      built from this tree. Since 4.9 was written Track K built the robot's tangent (`KitSkipNetwork.tangent`,
      kit_mlp.zig:2921): a layer along a direction is `dense_fwd_tiled` with `dense_along_direction = 1`
      (kit_mlp.zig:2988), and GELU's and the norm's tangents are kernels (`gelu_tangent`, `norm_tangent`). So S3a
      needs one new kernel, not two:
      S3a-i THE KIT's PIECES (zn_mlp.zig, zn_mlp_kernels.zig, kit_mlp.zig - at a quiet moment, by the files'
        times): `act_tangent`, at the end of zn_mlp_kernels.zig - a tangent times the activation's slope at the
        forward's kept outputs y, in acts (relu: y > 0; tanh: 1 - y^2; linear: 1), the arithmetic `act_bwd` applies
        to a gradient in dacts; `flow_time_column`, a new `Params` word - 0, the default, the robot's layout bit for
        bit - for `flowTimeColumn` (zn_mlp.zig:7631) in the three mean flow kernels, so that they read the page's
        [x | t | h]; `line_flow_rows` (zn_mlp.zig:8923) laying a jump row's start and jump; `recordOptimizerStep`
        public (kit_mlp.zig:1746). Checks: `act_tangent` on the twin against a central difference of a layer's
        forward along a direction (relu away from its kink; tanh); the robot's mean flow checks unchanged with
        `flow_time_column` 0 ("gpu learn: the chunk code's mean flow ...", gpu_learn_tests.zig:8704, and the goal
        gain's, 8931); the three kernels on the page's layout against the same closed forms.
      S3a-ii THE PAGE's TANGENT (network.zig): `KitMlp`'s layers along a direction - each `dense_fwd_tiled` with
        `dense_along_direction`, then `act_tangent` - into regions of the page's. Check: u' against a central
        difference of the network's forward, on the twin.
      S3b THE MEAN FLOW STEP (network.zig, kernels.zig, the page): `recordMeanFlowGradient`'s recipe
        (character_flow_kit.zig:4598) on the page's rows - the boundary, the direction, the pass, the tangent, the
        gradient (V = u - h u' against x1 - x0, each row weighted 1 / (|e|^2 + c)), the backward, the optimiser's
        step; the jump share and c in `Settings`, so in the job's header (both machines); the jumps' grid read back
        beside the velocities; D10's knobs on the panel; the sampler's jumps from the network's grid; 1.6's
        prediction looked at (G5). ITS FIRST QUESTION (to ask when it starts): the rows' times - S2's rows draw t
        uniform on [0, 1) (`line_flow_rows`, its sub-seed 9), the robot's from iMF's logit-normal (`meanFlowRow`,
        zn_mlp.zig:8441). Proposed: a jump row takes `meanFlowRow`'s start and jump, a row of flow matching keeps
        S2's uniform time - so a share of 0 is S2 bit for bit and the loss floor (1.7, over a uniform t) still holds.
        Checks: a share of 0 against S2's step, bit for bit; the job against the trainer on the twin with the share
        on (kernels_tests.zig's two); the learned jumps against the exact ones (exact.zig's tables) within a bar set
        from a run; the toggle with the share on (G9).
      S3c R8, THE ONE-STEP STORY IN ONE CHART (D16; particles.zig, the page): W1 against the sampler's steps,
        K = 1, 2 .. 64, a line a field - Euler on the exact v (the best a flow matching network can do at K steps),
        Euler on the network's v (S2's grid), jumps on the network's mean flow (S3b's jumps' grid). The exact jumps
        land on the drawing's quantiles at every K (R3b's check): the measure's zero, so not drawn. THE MEASURE,
        deterministic - no ring, no wall clock: n = 512 starts at the noise's own quantiles, Phi^-1((i - 1/2) / n)
        (by bisection on `target.normalCumulative`, once), each carried K steps (`StepField.stepEnd`), sorted, then
        4.7's W1 (`distanceToDrawing`) - so a point moves only when its field does. A refresh is 127 steps a start
        (1 + 2 + .. + 64) for 512 starts and three fields, about 195,000 steps: when a field changes, at most twice a
        second, spread over frames if a frame would pass G1's 21 ms. THE CHART: log W1 against K on a log2 axis,
        in the sampler's section, the panel's K marked. ITS CHECKS: at K = 1 on the exact v every start lands on
        E[x] (R1's check), so W1 is the drawing's mean absolute deviation, E|x - E[x]| - worked out from the
        mixture's closed form, sum of w_a (2 s_a phi(d_a) + (m_a - E[x]) (2 Phi(d_a) - 1)) with d_a = (m_a - E[x]) /
        s_a, a second derivation; the exact jumps' W1 at every K within the grid's resolution (R3b's bar); Euler on
        the exact v falling from K = 1 to 64 on the two bumps (its numbers measured once, a bar). Seen to fail: the
        field's rows one step off. Its two flow matching lines need nothing of S3a or S3b, so S3c may go first if
        wanted; its mean flow line waits for S3b's grid.
      THE GATE: `zbuild --complete lint-check test-zimrnum-flow test-zimrnum-flow-network test-zimrnum-flow-learning
        test-zimrnum-flow-job zimrnum-flow -Dmode=release`; the kit's, for what S3a reaches: `zbuild
        test-gpu_learn_tests -Dtest-optimize=Debug -Dtest-llvm=true` (unfiltered, in a command of its own - a filter
        can hide compile errors) and `zbuild robotgpu-wgsl` (the new kernel through spv2wgsl); on the device, `zbuild
        vk-host-test`, filtered to the kit's check (its name looked up when S3 starts, not guessed); the web build,
        `zbuild zimrnum-flow -Dplatform=web -Dmode=release`.
  S4  POLISH: the phone (G7), the card's text, the catalog row, the readme, the launcher.
  REVISION 2 (section 9, Dec 19) takes S3 and S4 into its stages: S3a is U5 (with x-prediction's kernels), S3b is
      U6, S3c's flow matching half is U2 and its mean flow line U6; S4 is U10's second half. 9.10 is the order now.

The commands of each stage's gate are written into the stage when it starts (zimrnum_fit's rule), filtered to what
the stage reaches. S2 and S3 edit zn_mlp.zig and kit_mlp.zig, which Track K edits daily: each waits for a quiet moment
(the files' times), and new kernels go at the end of zn_mlp_kernels.zig, so that no kernel's index moves. The kit's
SPIR-V module once stopped its optimiser at the id bound (robotgpu_plan.md:985-989, since fixed by B689); the two new
kernels are small and elementwise.


## 6. Decisions - for Simon's agreement

| #   | Decision                  | Proposed                                                                     | Status |
|-----|---------------------------|------------------------------------------------------------------------------|--------|
| D1  | the page and its stages   | one page, four field sources, S1-S4 as section 5                             | Claude |
| D2  | name and place            | examples/zimrnum_flow, beside zimrnum_fit                                    | Claude |
| D3  | the picture               | time downward into bins (V1)                                                 | Simon  |
| D4  | the target's form         | the drawing as a mixture of narrow Gaussians: closed forms everywhere        | Claude |
| D5  | the exact tables          | on the host in f64, refreshed within about 3 ms a frame                      | Claude |
| D6  | counting                  | 64 x 256, a linear splat, 2,048 pairs a frame, a 2-second memory             | Claude |
| D7  | the pairing               | independent - and the sorted pairing in S1 too, a toggle                     | Simon  |
| D8  | where the network trains  | the GPU and the CPU (the twin in a job), a toggle - zimrnum_fit's design     | Simon  |
| D9  | the network's code        | KitMlp opened, the dense tangent; the robot's mean flow kernels via a column | Simon  |
| D10 | iMF's knobs               | the jump share and the floor c                                               | Simon  |
| D11 | the readouts              | W1 and its floor, the map's gap, the field's gap, loss and floor, frames     | Claude |
| D12 | the sampler               | Euler and jumps, K from 64 to 1 in powers of two                             | Claude |
| D13 | the picture, revised      | time to the right, the papers' convention, the drawing growing leftward      | Simon  |
| D14 | the convention in code    | the page's math in the papers' form, the kit's behind network.zig            | Claude |
| D15 | the velocity curves       | both: the probe (Figures 1, 2) and the sampler's paths (Figure 3)            | Simon  |
| D16 | R8, steps against error   | in S3 (S3c): W1 against K, Euler on the exact and the network's v, its jumps | Simon  |
| D17 | Revision 2: scope, order  | page stages first (U1-U4), S3 folded in as U5-U6, then x-pred, MeanFlow      | Claude |
| D18 | the rows' times (S3b)     | jump rows meanFlowRow's logit-normal pair; flow rows S2's uniform t          | Claude |
| D19 | where v_hat comes from    | the boundary pass (iMF's Algorithm 1); the auxiliary head later              | Claude |
| D20 | the probe's r             | a handle on the path, in 64ths, default 0; the chord's foot always drawn     | Claude |
| D21 | the area and the sliver   | a strip under the board, on its time axis                                    | Claude |
| D22 | the backgrounds           | seven, r clamped to each cell's t: u, the landing, the stretch, the error    | Claude |
| D23 | the two wires             | at the probe on the exact field (U4), and MeanFlow trained (U8)              | Claude |
| D24 | x-prediction              | an output switch for every method; loss on velocities, or on landings for FM | Claude |
| D25 | the learning chart        | the field's gap and W1 at K, log axes; the run before kept faint             | Claude |
| D26 | the panel                 | a fixed result area with the map on top; collapsing sections in iMF's order  | Claude |
| D27 | the start                 | CPU first, the GPU by itself once ready; CPU chunks of one step row          | Claude |
| D28 | the smooth background     | corner colours per cell, no texture                                          | Claude |
| D29 | the triangle's rows       | read back with the chunk, not drawn again on the host                        | Claude |
| D30 | the tour                  | nine stops in iMF's order, a pure function of the stop                       | Claude |
| D31 | the three bumps           | the explainer's toy as a preset, and a check against its numbers             | Claude |
| D32 | left for later            | 9.12: guidance, the auxiliary head, memorisation, SDE, minibatch OT          | Claude |

THE QUESTIONS, in the order they are asked (each also in the dialog):

D3 THE PICTURE.
  (a) TIME DOWNWARD - a Galton board: the bins at the bottom, where the particles land, read at once; the drawing is
      drawn as zimrnum_fit's is (y over x, dragging across); the map plot sits beside the bins. But the papers draw
      time to the right, so a reader of them turns the picture in their head. RECOMMENDED.
  (b) TIME TO THE RIGHT - the papers' figure (rectified flow's, MeanFlow's), both densities as profiles at the ends.
      But the drawing becomes a sideways profile, drawn by dragging up and down, and the bins stand on their side.
  DECIDED (Simon, Dec 6): (a), time downward. REVISED (Simon, Dec 8): (b), with the papers' convention - section 8,
  D13.

D7 THE SORTED PAIRING IN S1.
  (a) INDEPENDENT ONLY, sorted later: the smallest S1. But "achieving optimal transport" is then the map's alone; the
      road never straightens.
  (b) BOTH, A TOGGLE: OT's straight road against flow matching's curve, and one Euler step exact on the straight road -
      rectified flow's promise and minibatch OT (in 1-D, a sort) in one click. About 40 lines: x1 = T(x0) in the
      counting draws, and that pairing's exact field (4.4). One control more. RECOMMENDED - Simon's own words ask the
      bins to show optimal transport, and the toggle is what separates the OT MAP (both pairings) from the OT ROAD.
  DECIDED (Simon, Dec 6): (b), both, a toggle.

D8 WHERE THE NETWORK TRAINS.
  (a) THE GPU ONLY; the twin runs the same kernels in the headless checks; without a GPU the network's mode says so.
      S2 about half the size - no job, no state's round trip - and the page stays about flow matching (zimrnum_fit
      teaches the workers). But no breakpoint in the flow kernels from the page (the checks run them on the twin, under
      LLDB if wanted), and no network in the smoke runner or a browser without WebGPU. RECOMMENDED.
  (b) BOTH, zimrnum_fit's toggle - the CPU in a job: a breakpoint in `line_flow_rows` or the tangent stops on the job's
      thread (zimrnum_fit's G6), and the network trains anywhere. But the job, its registry and kernel wasm, the state
      each way, the toggle's hand-over: zimrnum_fit's S2-S3 again, and the kit twin's 21 MB in every worker.
  DECIDED (Simon, Dec 6): (b), the GPU and the CPU, a toggle - against the recommendation. 4.8 now holds the job and
  the toggle (zimrnum_fit's shape), the goals G9 and G10, S2 a third part (S2c), the checks the job's two and the
  hand-over.

D9 THE NETWORK's CODE.
  (a) THE PAGE's OWN 1-D KERNELS throughout - rows, boundary, direction, gradient - on KitMlp, with the dense tangent:
      reads as 1-D, no robot words, independent of Track K. But a second copy of iMF's arithmetic, free to drift from
      the robot's, and nothing of the robot's tested.
  (b) THE PAGE's ROWS ON KitMlp, THE ROBOT's THREE MEAN FLOW KERNELS through `flow_time_column` (4.9): the robot's iMF
      arithmetic - draws, direction, compound velocity, weight - run against an exact answer on real GPUs and on the
      phone, where KM2's kernels have not run yet; three small new things (the parameter, the dense tangent,
      `act_tangent`); a bug found is the robot's found; and with D8's CPU job, the robot's own mean flow kernels can be
      stepped through under LLDB on a one-number problem. But a parameter in kernels Track K is editing, their
      comments speaking of codes and goals, and the robot's changes reaching the page. RECOMMENDED.
  (c) THE ROBOT's WHOLE CHUNK-CODE TRAINER with a one-number code: `code_flow_rows`, the skip network and its tangent,
      AdamW, on rows [x | condition 0 | goal 0 0 | t | h]: the robot's whole mean flow, network included, and no new
      kernel but the target's draw. But the page reads as robot code, breaks whenever Track K changes the trainer, and
      is neither zimrnum_fit's MLP nor its knobs.
  DECIDED (Simon, Dec 6): (b), the page's rows on KitMlp and the robot's three mean flow kernels.

D10 iMF's KNOBS (S3).
  (a) THE JUMP SHARE ALONE (0 is flow matching; the robot's 0.5): the smallest panel; 1.6's prediction untested.
  (b) THE SHARE AND THE FLOOR c (iMF's 0.01, or large - plain squared error under Adam): 1.6's prediction on a slider,
      and no kernel change (c is a parameter already). One control more. RECOMMENDED.
  (c) (b) AND THE DIRECTION - the network's own v_hat (iMF) or the data's x1 - x0 (MeanFlow), by skipping the boundary
      pass and reading the direction from the targets: iMF's first finding seen, no kernel change. Two controls more.
  DECIDED (Simon, Dec 6): (b), the jump share and the floor c; the direction later (section 7).


## 7. Left out on purpose

Every LATER of section 3, the strongest first (R8 went into S3 as S3c, Dec 9): X1 (memorisation); S4 (the stochastic
sampler: the colours mix, the distribution holds); C3 (minibatch OT's batch size); X3 (guidance); F7 (the shortcut
beside the mean flow); X2 (the 2-D page). Also: the
fall's speed and the particles' count as sliders, more presets, drawing the noise, the probe line, Heun and RK4, other
paths, u's heatmap at a chosen h, the times' law, the exact tables in a job rather than within a frame budget, and a
texture for the heatmap (only if the phone needs it). From D10: the tangent's direction, iMF's or MeanFlow's (M3 -
free, the gradient's direction read from a packed copy of the targets in place of the boundary pass's outputs). From
D8: zimrnum_fit's inline contrast and speed log (N6);
and ONE TRAINING MACHINE FOR BOTH PAGES - the job chain, the batches and the toggle are zimrnum_fit's in shape, written
again for this page's header and result; folding the two into one module means reworking a page still being verified,
so it waits for its own go.
REVISION 2 (section 9, Dec 19) takes from this list: M3, the tangent's direction (U8, the original MeanFlow as a
method); M5, u's heatmap at a chosen jump (U3's "average velocity to r"); section 8's "LEFT OUT" Figure 4, the chord's
start r and the MeanFlow identity's readout row (U3); and R10's spirit, where in time the network struggles (U9's
triangle). What it leaves for later is 9.12.


## 8. Revision 1 - the papers' picture (Dec 8, AGREED: "Agree. Proceed" - DONE Dec 9: R1, R2a, R2b, R3a, R3b)

THE ASK (Simon, Dec 8): "To get in the normal math form with noise at t = 1 on the right side and data on the left, i
am thinking we should draw the distribution on the left in such a way that the distribution increases towards the
left side. And we should debug draw maybe the velocity curves? Like in this explainer. I want this to really help
explaining the maths" - the explainer his artifact "Improved Mean Flows explained": an exact 1-D toy flow in the
(t, z) plane. Its Figure 1 the curved paths and, at a dragged point, the tangent v and the chord u; Figure 2 the
straight pairs through a point and their average slope; Figure 3 Euler's paths at 1 to 32 steps.

WHY THE PICTURE TURNS. With time across, a path's slope on the board is its velocity, dz/dt: v is the tangent of the
drawn curve and the mean flow's u its chord - the explainer's picture and iMF's argument, read off the board. Time
downward shows v as a lean away from the vertical. And the convention becomes the papers' - MeanFlow's, iMF's, the
explainer's ("data at t = 0, noise at t = 1"): z_t = (1 - t) x + t e, v(z, t) = E[e - x | z_t = z], sampling from
t = 1 down to 0. D3's cost - the drawing sideways, the bars on their side - is Simon's choice now: the drawing grows
leftward.

THE CONVENTION, AND WHAT STAYS. The papers' time is the kit's run backward, t = 1 - t_kit, and every velocity is the
kit's negative: e - x against the kit's x1 - x0 = x - e. Row j of every table sits at t = 1 - j / 64 - row 0 the
noise, row 64 the data, the rows' order as today. So the tables hold today's densities and cumulatives and minus
today's velocities; a step x - v / K moves a dot where x + v_kit / K did; the counts split the same points; the
network sees the same inputs. EVERY NUMBER THE PAGE SHOWS STAYS - the landings, W1, the map's gap, the field's gap,
the loss and its floor - and the checks, rewritten in the papers' form, show it.

D13 THE PICTURE (Simon's, Dec 8): time to the right; the drawing at t = 0 on the left, its density growing leftward
and drawn there; the noise at t = 1 on the right. D3 revised from (a) to (b), V2 from NO to CORE.

D14 WHERE THE CONVENTION LIVES IN THE CODE (Claude's).
  (a) THE DRAWING ONLY: the files keep the kit's time, and the board draws 1 - t and -v - about 40 lines past the
      picture's. But the page then says one thing and its code another: exact.zig would still read
      x_t = (1 - t) x0 + t x1 with t = 0 the noise, and a reader translates at every formula.
  (b) THE PAGE's MATH IN THE PAPERS' FORM, THE KIT's BEHIND ONE DOOR: exact.zig, counting.zig, falling.zig, their
      checks, the guide and this plan's section 1 in the papers' convention; the network and its kernels keep the
      kit's - the robot's - and network.zig alone converts, twice: the time it lays in the grid's inputs (1 - t) and
      the velocity it reads back (minus the network's output). About 150 lines of checked code touched, and every
      check passes with the numbers it had. PROPOSED - the code is part of the lesson (G10), and it then reads as the
      page does.
  (c) EVERYTHING, THE ROWS KERNEL TOO: NO - S3 runs the robot's three mean flow kernels (D9), which jump forward in
      the kit's time; a network in the papers' time would need them mirrored.

D15 THE VELOCITY CURVES (Simon's, Dec 8: "Both" - (c)). The page draws the explainer's grey curves already - the
exact paths, 21 iso-quantile lines, on by default - and turned they read as its Figure 1.
  (a) THE PROBE - Figures 1 and 2 on the board: a point dragged across it, and through the point: its path (the exact
      flow's line through it); the tangent v of the field the dots read - exact, counted or learned, so a learned v
      is seen against the exact path - drawn on to t = 0, where one Euler step from the point lands; the chord u to
      where the path reaches t = 0, where one jump lands; and the pairs through the point - 13 straight lines from
      the drawing to the noise at the posterior's quantiles, one line under the sorted pairing - whose average slope
      is v: flow matching's definition on the screen. Its readout: v, the exact v, u. At its default, t = 1 on the
      noise, the tangent runs to the drawing's mean in the gap and the chord into a bump: the explainer's opening
      picture. About 150 lines. RECOMMENDED - the two pictures that explain v and u.
  (b) THE SAMPLER's PATHS - Figure 3: from 21 of the noise's quantiles, the polylines K steps make through the field
      the dots read, beside the exact paths - Euler cutting corners, one step collapsing onto the mean, a learned
      field's flow, held still. About 30 lines. But the dots draw the same paths, moving.
  (c) BOTH. CHOSEN.
  BOTH ON ONE BOARD (Claude's):
  - "Behind the dots" gains two boxes beside "exact paths" and "the pairs": "the probe", ticked at the start, and
    "the sampler's paths", not ticked - at 64 steps they lie on the exact paths and only hide them; the guide says
    to tick it and drop the steps to 1.
  - THE SAMPLER's PATHS start from the exact paths' 21 noise ranks, so each has its exact path beside it and the gap
    between the two is the sampler's error: thin lines in the ranks' colours under the dots, the exact paths staying
    grey. Vertex k of a path sits at t = 1 - k / K, and the path takes the dots' own step - one function of
    particles.zig, which `advance` calls too, so the drawn path is the road the dots take. They follow the sampler's
    choice and the field's source: under Euler at 1 step the 21 meet at the drawing's mean; under jumps their
    vertices sit on the exact paths at every K - chords of the curves.
  - THE PROBE follows the field's source: its tangent is v of the source the dots read - exact, counted or learned -
    the Euler line, whichever way the sampler steps; its chord u is the exact flow's until S3's network learns its
    own. Under the sorted pairing its 13 pairs fall into one line, the path itself, and the tangent, the chord and
    the path are one. Its default point: t = 1, x = 0.5 - the explainer's opening picture on the two bumps: the
    tangent almost flat, into the gap at the drawing's mean, 0.51; the chord up into the upper bump, at the drawing's
    69th percentile.

THE PICTURE (R2):
  - ONE PLOT FOR THE BOARD, as the explainer's one figure: time across from 0 to 1, x up from -4 to 4. Left of t = 0
    a strip, a fifth of the board's width (a quarter on a phone, for a finger), holding the drawing: its curve and the
    landings' 64 bars, both growing leftward, the bars in their mean rank's colour as now. Right of t = 1 a narrower
    strip: the noise, N(0, 1), growing rightward, filled in its ranks' colours - where each colour starts. Ticks 0,
    1/4, 1/2, 3/4, 1 (plot_ui takes them: `x_tick_values`); "your drawing" under t = 0, "the noise" under t = 1.
  - A PRESS IN THE LEFT STRIP DRAWS: the pointer's height on the board is x, its distance left of t = 0 the density.
    A press between t = 0 and 1 moves the probe (R3a). One press, one role, kept to its release.
  - THE DOTS TURNED: they start at the right on their noise e and run left to t = 0; the background's cells, the
    exact paths and the counted pairs (straight from (0, x) to (1, e)) turned with them; the velocity background warm
    where v > 0 - the paths rising to the right - and cool where they fall.
  - THE WORDS: the guide in the papers' words; "fall" and "down" gone from the page and the code (falling.zig
    becomes particles.zig); the map plot's axes e and x; and the loss readout averaged over the last batches - one
    batch's loss scatters by 0.08 and read under its floor (the journal, Dec 8).

THE STAGES - before S2c, each on Simon's go:
  R1 THE CONVENTION (D14): the page's math in the papers' form, and its checks in it - the one-atom path
     z(t) = (1 - t) mu + sigma_t e with sigma_t^2 = t^2 + (1 - t)^2 s^2; the floor's integrand
     1 + s^2 - (t - (1 - t) s^2)^2 / sigma_t^2; one Euler step from t = 1 landing on E[x]. Every number as before,
     the learning check's 0.129 included. Seen to fail: the step's sign put back (x + v / K).
  R2 THE PICTURE: run headless under validation and in the browser pane; Simon looks, on his screen and his phone.
     In two turns (Dec 8): R2a THE BOARD TURNED - one plot, the strips, the dots, the background, the paths, the pairs,
     the drawing by a press in its strip, and every word the page shows that describes the picture; R2b THE CODE's
     WORDS - "fall" and "down" out of the code (falling.zig becomes particles.zig) - and the loss readout averaged.
  R3a THE PROBE (D15 (a), Figures 1 and 2, about 150 lines). Its checks: a thousand pairs through a point average to
     the exact v there within 1e-3 - the pairs' slopes against the posterior's closed form; the chord's landing
     against RK4 through v.
  R3b THE SAMPLER's PATHS (D15 (b), Figure 3, about 30 lines). Its checks: under the exact Euler field at 1 step
     every path ends on the drawing's mean, E[x] - a closed form; under jumps at 4 steps every vertex sits on its
     exact path - the quantile tables' - within the field grid's resolution. Seen to fail: the vertices' times one
     step off.

LEFT OUT: Figure 4 (v along the path against time, its area the chord's rectangle); the chord's start r dragged apart
from t = 0; the MeanFlow identity's readout row (S3); Figure 7's stretch; the counted pairs near the probe in place of
the posterior's.


## 9. Revision 2 - the mean flow made visible, and x-prediction (Dec 19: WRITTEN, the decisions Claude's)

STATUS: WRITTEN Dec 19. Simon: "Yes, write it up as Revision 2, and take the decision. Make it complete and
understandable. The goal is to get the best improved mean flow algo visualisation possible. I am also considering
having a x1 prediction mode, like what we are doing with dynaflow+". So every decision of 9.11 (D17 to D32) is
Claude's, each written with its options and its reason, for Simon to overturn any of them. NOTHING IS IMPLEMENTED:
each stage of 9.10 starts on Simon's go. The first four touch the page's own files alone.

HOW TO READ THIS SECTION. 9.1 is the page after Revision 2 in one paragraph; 9.2 its goals; 9.3 maps every line of
iMF's training step, and every figure of Simon's explainer, to a picture on the page; 9.4 is the mathematics those
pictures need, section 1 continued; 9.5 to 9.9 are the design - the probe, the backgrounds, the network's methods and
outputs, the measures of learning, the panel; 9.10 the stages; 9.11 the decisions; 9.12 what is left out.

WHERE IT CAME FROM (the Dec 19 discussion, read against the code and the page's Dec 9 screenshots in
`zig-out/headless/zimrnum_flow/`). S1, S2 and Revision 1 are done; S3 - the learned mean flow - and S4 are not
started; nothing has changed since Dec 9. Today the page's mean flow is the exact one alone: jumps are offered only
for the exact field (`drawSampler`), and the probe's chord is always the exact chord, its end fixed at t = 0. Five
things weaken what is built: (1) the optimal transport map, the page's proof, is the panel's last item and gets the
height left (`drawPanel`) - 40 px wide in one screenshot, off the screen in the others; (2) the loss chart reads 1.937
over a floor of 1.907, a flat band of noise after the first second, while the page computes a deterministic measure
of learning, the field's gap (`network vs exact: 0.1153`), and does not chart it; (3) W1 and the map's gap sit under
eight sections of the panel; (4) the page starts on the CPU at 23 steps a second, one step a job, because every job
also reads a 4,096-row chunk of the field; (5) the background shows its 64 time rows as stripes.

### 9.1 The page in one paragraph, after Revision 2

iMF's training step is seven lines (its Algorithm 1, quoted in the explainer). After Revision 2 every line has a
picture on the board, drawn first from the exact field - what training aims at, in closed form - and then from the
network beside it - what training reached. The probe becomes the explainer's Figure 1 on the visitor's own drawing:
a point (t, z) with its tangent v, and a chord to a second handle at time r that slides from the data (r = 0, one
jump) up to the point itself (r = t, where the chord has shrunk into the tangent: the boundary from which iMF reads
its v). The chord, prolonged to t = 0, meets the data's axis at the landing the field predicts - x-prediction's
picture. Under the board, a strip on the same time axis plots v along the probe's path: the area under it between r
and t is the chord's rectangle (Figure 4), and moving t by dt shows the identity v = u + (t - r) du/dt as a sliver
of area (Figure 5). At the probe, the pairs through the point show why iMF differentiates along its own velocity and
not along each pair's e - x: MeanFlow's errors there scatter |A| times wider, A the stretch of the jump (Figures 7
and 8). The background can show the average velocity to r, the landing each point is headed for, or the stretch;
dragging r sweeps it from the denoiser's blur to the transport map. The network learns by flow matching, iMF or the
original MeanFlow, outputting a velocity or a landing (x-prediction: DynaFlow+'s X1-hat, JiT's x, pMF's denoised
field), and the page measures what each reached: W1 against the number of steps (R8), the one-jump W1 as training
goes, and where in the plane of (r, t) the learned average velocity is still wrong.

### 9.2 The goals Revision 2 adds (section 0's G1 to G10 stand)

  G11 EVERY LINE OF iMF's STEP HAS A PICTURE (9.3), from the exact field and - once the network learns - from the
      network beside it, their gap a number on the probe's readout.
  G12 THE IDENTITY CHECKS ITSELF ON THE SCREEN: on the exact field, the readout's v and u + (t - r) du/dt agree to
      1e-3 at any probe point, du/dt measured along the path and never derived from the identity; on the network,
      their difference - what iMF's loss drives to zero - is shown, and falls as it learns.
  G13 ONE JUMP LANDS: the learned mean flow's W1 at one jump, against the drawing, sits far under flow matching's at
      one Euler step (the drawing's mean absolute deviation, about 1.39 for two bumps - S3c's closed form) - its
      value measured on the first runs, then a bar.
  G14 LEARNING IS SEEN: the chart's two deterministic lines - the field's gap and W1 at the sampler's K - fall visibly
      over the first minutes on the GPU, on log axes; the loss is a number beside them.
  G15 x-PREDICTION IS ONE SWITCH: the same network, rows and sampler; the output read as a landing; a switch starts
      afresh and the chart keeps the previous run, faint, for the comparison.
  G16 STILL 60 FRAMES A SECOND (G1): no frame past 21 ms with the probe, the strip and every background on; the GPU's
      steps a second with iMF on measured at U6 and set as a bar there.

### 9.3 iMF's step, line by line - and the explainer's figures - on the page

    iMF's Algorithm 1 (the papers' convention)   its picture on the page                     exact    network
    t, r = sample_t_r()                          the batch on the board; the jumps' triangle   -        U9
    e = randn_like(x); z = (1 - t) x + t e       the pairs through the probe                   R3a      -
    v = fn(z, t, t)                              the tangent; r slid up to t (P1)               U3       U6
    u, dudt = jvp(fn, (z, r, t), (v, 0, 1))      the chord to r (P1), the area (P2), the
                                                 derivative's two legs (P4)                    U3       U6
    V = u + (t - r) * stopgrad(dudt)             the identity's row, the sliver (P3)            U3       U6
    error = V - (e - x)                          the two wires at the probe (P5); MeanFlow
                                                 trained beside iMF (U8)                        U4       U8
    loss = metric(error)                         the weight's lean (1.6): c, the cumulative gap  -       U6
    sample: x = e - u(e, 0, 1)                   the dots' jumps, the map, R8                   R3b      U6

    Simon's explainer ("Improved Mean Flows explained", his artifact, Dec 7)   on the page
    Figure 1   the tangent and the chord at a dragged point, r dragged too    the probe and its r handle (P1)
    Figure 2   the pairs through a point; the curved flow they average to     R3a's pairs, the exact paths (done)
    Figure 3   Euler at 1 to 32 steps beside one MeanFlow step                R3b's sampler's paths (done); R8
    Figure 4   the chord, and the area under v of the same size               the strip under the board (P2)
    Figure 5   the identity as equal areas: the sliver                        the sliver in the strip (P3)
    Figure 6   the JVP's two legs over u's level lines                        the legs at the probe (P4)
    Figure 7   the jump's stretch; MeanFlow's label noise A (e - x)           the stretch background; P5
    Figure 8   iMF's one changed wire                                         the method switch, iMF or MeanFlow (U8)
    Figures 9 to 13   guidance, condition tokens, ImageNet                    left out (9.12)

### 9.4 The mathematics added - section 1 continued, in the papers' convention

1.8 THE AVERAGE VELOCITY TO ANY r. A particle keeps its rank (1.2), so from (t, z) it reaches time r <= t at
    Z = Z_(t->r)(z) = F_r^-1(F_t(z)), and

        u(z, r, t) = (z - Z) / (t - r),       u(z, t, t) = v(z, t)   (the boundary: the chord shrinks to the tangent)

    A jump from (t, z) to r along -u lands on the path, exactly, for any r - 1.5's jumps had r = t - 1/K only.

1.9 THE AREA AND THE IDENTITY. Along the path, z_tau = F_tau^-1(F_t(z)):

        (t - r) u(z_t, r, t) = integral from r to t of v(z_tau, tau) d tau

    the rectangle of width t - r and height u has the area under v. Move t by dt along the path with r held: the area
    gains the sliver v dt; the rectangle gains u dt on its side and (t - r) du on its top. Equal areas:

        v = u + (t - r) du/dt,       du/dt = d_t u + v d_z u

    du/dt is the JVP: the Jacobian of u in (z, r, t) times the tangent (v, 0, 1). On the network's inputs (z, t, h),
    h = t - r, holding r means h grows with t: the tangent is (v, 1, 1). In the kit's convention (s = 1 - t, the
    velocity the negative) it is (v_kit, 1, -1) on (z, s, h) - 4.9's direction; network.zig crosses (D14).

1.10 THE JUMP's STRETCH. How much the jump from t to r magnifies a small move of its start:

        A = dZ / dz = p_t(z) / p_r(Z)   (rank kept: p_r(Z) dZ = p_t(z) dz),       A = 1 - (t - r) d_z u

    A is near 1 for short hops and inside a bump; it is large for long jumps whose start sits where paths fan out to
    different bumps - near the noise, over the gap (the explainer's Figure 7, left).

1.11 THE TWO WIRES. iMF differentiates u along the network's own velocity v_hat; the original MeanFlow along each
    pair's e - x. MeanFlow's compound is then V_MF = u + (t - r)(d_t u + (e - x) d_z u), and its error is

        V_MF - (e - x) = [u + (t - r) d_t u] - A (e - x)

    a part that depends on z alone, minus A times the label. Given z, iMF's error scatters as the label does,
    sd(e - x | z); MeanFlow's |A| times as much. The JVP is linear in its tangent, so the average of V_MF over the
    pairs through z is iMF's V with v_hat = v: both aim at the same field; MeanFlow aims through noise magnified by
    the stretch - and with u exact both errors average to zero (the identity). The label's spread, from the atoms'
    posterior (R3a's `pairsThrough`): e - x = (z - x) / t, so

        Var(e - x | z) = Var(x | z) / t^2
        Var(x | z)     = sum_a r_a (sigma_d^2 t^2 / S_t^2 + x_a^2) - (sum_a r_a x_a)^2

    r_a the atoms' shares at z and x_a their posterior means. Its average over the board, weighted by p_t and over t,
    is 1.7's loss floor: a second road to the floor, a check (U4).

1.12 x-PREDICTION.
  - FOR FLOW MATCHING. The network outputs a point on the data's axis, x_hat(z, t), and the velocity is read from it,
    v = (z - x_hat) / t (z - x = t (e - x) on every pair's line). Its optimum is x_hat = E[x | z_t = z], the
    denoiser, and one Euler step from (t, z) to t = 0 lands on x_hat exactly: x_hat is where the probe's tangent
    meets t = 0. JiT (Li and He, "Back to Basics: Let Denoising Generative Models Denoise") argues a network models
    clean data more easily than noisy velocities; DynaFlow+ trains its X1-hat this way (dynaflow_plan.md:111, in the
    kit's time: u = (X1-hat - X_t) / (1 - t)).
  - FOR A MEAN FLOW (pMF, "One-step Latent-free Image Generation with Pixel Mean Flows", arXiv 2601.22158, from
    iMF's group): the network outputs x_hat(z, r, t) and u = (z - x_hat) / t, that is

        x_hat(z, r, t) = z - t u(z, r, t):   the chord to r, prolonged to t = 0, meets the data's axis at x_hat

    At r = t it is the tangent's foot, the denoiser E[x | z_t]; at r = 0 it is the landing itself. Sliding r from t
    down to 0 slides the foot from the posterior mean to the landing. A jump to r lands at
    Z = (r / t) z + (1 - r / t) x_hat - an interpolation, no division: z at r = t, x_hat at r = 0.
  - THE COMPOUND UNDER x-PREDICTION. With x_hat' the network's own derivative along the tangent (v_hat, 1, 1):

        u = (z - x_hat) / t,     du/dt = (v_hat - x_hat' - u) / t,     V = u + (t - r) du/dt

    At r = 0, V = v_hat - x_hat': the loss asks that the landing the network predicts not move while the point rides
    its path - continuous-time consistency (Song, Dhariwal, Chen and Sutskever, consistency models, 2023). On the
    probe: the chord's foot standing still while the point slides along its path. For any r the quantity held is the
    jump's landing, (r / t) z + (1 - r / t) x_hat.
  - THE LOSS IN TWO SPACES. On landings, (x_hat - x)^2, the loss is the loss on velocities times t^2:
    x_hat - x = -t (v_hat - (e - x)), and for the compound (z - t V) - x = -t (V - (e - x)). So DynaFlow+'s landing
    loss is the velocity loss with the rows near the data weighted down by t^2; JiT and pMF keep the loss on
    velocities and change only what the network outputs.
  - THE DIVISION BY t. (z - x_hat) / t has no limit at t = 0. Nothing the page reads lies below t = 1/64 - the last
    step row of the grid, the start of the sampler's last step at K = 64 - so every conversion divides by
    max(t, 1/64): the training rows, the field's grid and the probe alike, one definition. Below 1/64 (1.6% of S2's
    uniform rows) the output is read as a velocity over 1/64, the same way in training and in use; at or above it,
    exactly. (JiT must keep its own denominator off zero too; how it does is read from its paper when U7 starts.)
  - IN THE KIT's CONVENTION (s = 1 - t, the data at s = 1, the velocity x - e), where the kernels run:
    u_kit = (x_hat - z) / max(1 - s, 1/64) - DynaFlow+'s formula. Its derivative along (v_hat_kit, 1, -1) is
    (x_hat' - v_hat_kit + u_kit) / (1 - s) above the floor and (x_hat' - v_hat_kit) / (1/64) below it; the output's
    gradient is dL/dx_hat = dL/du_kit / max(1 - s, 1/64).

1.13 TWO MORE PREDICTIONS THE PAGE CAN TEST (beside 1.6's - the weight's lean to the heavier bump).
  - P-A MEANFLOW's LOSS DOES NOT FALL. iMF's Figure 3 (in the explainer): original MeanFlow's loss stays flat and
    noisy while its one-step samples improve, because its noise, A^2 Var(e - x | z), grows as the network learns the
    sharp long jumps; iMF's loss falls toward a floor. The page trains both (U8) and charts each loss beside its
    one-jump W1.
  - P-B WHERE x-PREDICTION HELPS IN ONE DIMENSION. Near the data, the exact v in the gaps between bumps grows like
    1/t - the velocity background's extremes at the board's left edge: a velocity network must output those values,
    a landing network only a bounded step, which bump. If JiT's argument holds in 1-D, the landing network's field
    gap near t = 0 is smaller, and its bins at K = 64 strand less mass in the gaps. It may not hold: in 1-D nothing is
    high-dimensional, and little mass crosses the gaps near t = 0. Measured (U7), not promised.

### 9.5 The probe, grown (exact: U3 and U4; the network's half: U6)

  P1 THE CHORD's END r. A second handle - a disc in u's colour - on the probe's exact path at (r, Z): dragged across,
     its height follows the path; r snaps to the board's 64ths (D20), so that every exact and learned reading of it
     sits on a row of the tables and of the network's grid. Default r = 0: today's picture. The chord runs from the
     point to the handle, u its slope; the jump's marker moves to the handle - a jump to r lands on it. Three buttons
     under the readout, as the explainer's: "one jump" (r = 0), "half way" (r = t / 2), "the boundary" (r = t: the
     chord shrinks onto the tangent and u reads v).
  P1b THE CHORD's FOOT, x-prediction's picture, always drawn (D20): the chord prolonged, dashed, to t = 0, a small
     diamond where it lands - x_hat = z - t u. At the page's default probe (t = 1, z = 0.5, two bumps) the Dec 9
     readout gives v = -0.010 and u = -1.045: the tangent's foot is 0.51, the drawing's mean in the gap; the chord's
     foot 1.545, in the upper bump. When the network outputs landings (U7), the diamond is its raw output, and the
     readout says so: "the network outputs this point".
  P2 THE AREA (Figure 4) - THE STRIP under the board (D21): the board's own time axis to the pixel (the same plot
     range; under the drawing's and the noise's strips it is empty), a sixth of the board's height. In it v along the
     probe's path, tau from 0 to 1 (the path's place in each of the tables' 65 rows, as `drawExactPaths` places it);
     between r and t the area under it shaded in v's colour, and the rectangle of width t - r and height u outlined
     in u's colour - the same area; the readout: the area, the displacement z - Z, and (t - r) u, three roads to one
     number. The board's t and r lines run down through the strip.
  P3 THE SLIVER (Figure 5), in the strip, when "the identity" is ticked: t moved by dt = 1/32 - larger than life, and
     labelled so - the sliver v dt added to the area (v's colour); u dt on the rectangle's side (u's) and
     (t - r) du on its top (plum). The readout's identity row, its three terms in the three colours:
     v = u + (t - r) du/dt, du/dt measured along the path by central differences - never derived from the identity
     it is checking.
  P4 THE TWO LEGS (Figure 6) at the probe: a small right triangle on the tangent, its time leg dt and its place leg
     v dt, over the "average velocity to r" background, whose colour bands are u's level lines. The readout: d_t u,
     d_z u, and du/dt by two roads - along the path (P3's) and as d_t u + v d_z u (the JVP's form).
  P5 THE TWO WIRES (Figures 7 and 8), ticked under "the pairs": for the probe's 13 pairs (R3a's posterior quantiles),
     each pair's error under each method, as ticks on two short scales beside the probe - iMF's, v - (e - x), its
     spread sd(e - x | z); MeanFlow's, from 1.11, its spread |A| times wider - and the readout naming A and the ratio:
     "the jump's stretch here is A: MeanFlow's training noise is A times iMF's". Both scales centred on zero (1.11):
     the same aim, a wider scatter.
  THE READOUT, its rows in the field's colours: t, z, r; v (the source's, and the exact one, as today); u; x_hat;
     du/dt by its two roads; the identity, v beside u + (t - r) du/dt; A; the two spreads. With the network chosen
     (U6), its number beside each exact one - its v_hat, its u, its foot, its V = u + (t - r) du/dt read from its
     grids - and the identity's residual V - v: what its loss drives to zero, at this point.
  THE NETWORK ON THE BOARD (U6): its chord to r (dashed, beside the exact chord), its tangent, its foot; in the
     strip, its v along the exact path (dashed) and its rectangle (dashed): where its average misses the truth.

### 9.6 The backgrounds (D22)

"Behind the dots" grows from a radio of three into a list of seven, each a field over the board's 64 x 256 cells,
from the source the dots read where the source has it (counting keeps no average velocity: the exact one then):

    density p_t                     today's
    velocity v                      today's: warm where paths rise, cool where they sink
    average velocity u to r         u(z, min(r, t), t): right of the probe's r the average velocity to r, left of it
                                    v itself (r clamped to the cell's own t - the boundary). Its colour bands are u's
                                    level lines (P4). Exact: Z from the tables' row at r (`quantileOfRow`); the
                                    network: its u grid at r (9.7)
    where it lands, x_hat           x_hat(z, min(r, t), t) = z - t u, coloured by its rank in the drawing (`rankColor`
                                    of F_0(x_hat)): where each point is headed. At r = 0 every exact path is one
                                    colour from end to end - the background IS the transport; at r = 1 each cell is
                                    its own denoiser, E[x | z_t], blurring to the mean's colour at t = 1 - one Euler
                                    step's blur. Dragging r sweeps the board from one to the other
    the jump's stretch A            to min(r, t), on a log scale, plum above 3 as the explainer's Figure 7; 1 where
                                    r is clamped
    the network's error             |u_network - u_exact| to min(r, t), its brightness weighted by p_t: where the
                                    network is wrong where mass travels (U6)
    none

Every background is drawn smooth (D28): each cell with its four corners' colours.

### 9.7 The network - three methods, two outputs (U5 to U8)

THE PANEL's network section gains, under the machine and the shape:

    Training    (o) flow matching    ( ) improved mean flow (iMF)    ( ) original MeanFlow
    jump share  set by the method - 0, iMF's 0.5, MeanFlow's 0.25 (the papers' shares of r != t) - then free, 0 to 1
    floor c     log10 from -2 (iMF's code's 0.01) to 4 (the weight all but constant: Adam's step ignores it) - 1.6
    Output      (o) a velocity    ( ) a landing (x-prediction)
    loss on     (o) velocities    ( ) landings (DynaFlow+'s) - offered for flow matching with a landing output (D24)

Each is a field of `network.Settings`, so a job's header carries it (S2c); each change starts the network afresh (its
weights would mean something else), and the learning chart keeps the run before, faint (D25).

THE STEP, by method and output - network.zig recording the kit's step piece by piece (4.8 and 4.9 opened it):

    flow matching, velocity out      S2's step, bit for bit: the rows, the forward, the squared error, the backward,
                                     the optimiser
    flow matching, landing out,      DynaFlow+'s: the rows kernel lays the data x as the target, in place of e - x
      loss on landings               (a target kind, U5); then S2's step - the network's x_hat against x
    flow matching, landing out,      JiT's: the rows; the forward; `landing_to_velocity` on the output; the squared
      loss on velocities             error against e - x; `landing_gradient` on the output's gradient; the backward;
                                     the optimiser
    iMF (either output)              4.9's recipe (`recordMeanFlowGradient`'s): the rows with the jump share (D18);
                                     the boundary pass over the jump rows, h = 0 - v_hat (converted when the output
                                     is a landing); the directions (v_hat, 1, 1); the pass over every row (converted);
                                     the tangent pass over the jump rows (`dense_along_direction`, `act_tangent`;
                                     `landing_tangent_to_velocity` when landing); `mean_flow_gradient` - V, its error,
                                     the weight 1 / (err^2 + c); the output's gradient (converted); the backward; the
                                     optimiser. With a landing output this is pMF's recipe
    original MeanFlow                iMF's step with each jump row's direction taken from its own e - x - a packed
                                     copy of the targets - and no boundary pass. MeanFlow's loss as its paper writes
                                     it, (u - sg(u_tgt))^2, has the value and the gradient of the V-form loss with
                                     that direction (the explainer's Eq. 9 and 10): one kernel serves both, the
                                     direction's source a `Params` word (U5)

THE GRIDS READ BACK, each in chunks, in turn (4.8's way):

    the v grid           (z, t, 0) on the 64 step rows x 256 - today's, for every method
    the u grid at r      (z, t, t - r) on the rows right of the probe's r - when a mean flow trains and the probe or a
                         background reads it; left of r the v grid stands in (the clamp)
    the jumps' grid      (z, t_k, 1/K) on K rows x 256 - the sampler's K, for the dots' jumps (4.8)
    R8's jumps' grids    (z, t_k, 1/K) on K rows x 256 for every K: 127 x 256 rows, eight chunks - read at most
                         twice a second; R8's 512 quantile starts cross them on the host (S3c's `StepField`)
    the triangle's cells U9's: 136 cells x 64 places, three chunks

Every chunk is converted to velocities on the machine before it is read back (`landing_to_velocity` on the field
application's output when the network outputs landings), so the page's copies of the network's field hold velocities
whatever the output, and nothing behind network.zig's door changes. On the CPU the grids fill more slowly; the
workings line says how many chunks of each are fresh.

### 9.8 What learning shows

THE LEARNING CHART (U1, D25), against seconds, on log axes: the field's gap - the network's v against the exact v,
RMS weighted by p_t (`network.fieldGap`), deterministic - and W1 of 512 quantile starts carried K steps of the
sampler's choice through the network's field (S3c's measure: Euler on v, or jumps on u), the number the bins will
show without the ring's noise. The loss is a number under it, with its floor where it has one: 1.7's for flow
matching; under a mean flow, 1.11's average of Var(e - x | z) over the rows' time law when c is large; none when c is
small, where the weighted loss is another quantity. When a setting starts the network afresh, the previous run's
lines stay, faint, labelled with its method and output - a switch is a comparison.

R8 (S3c; its flow matching half in U2, its mean flow line in U6, U7's and U8's lines): W1 against K = 1 .. 64 on a
log2 axis, a line a field - Euler on the exact v; Euler on the network's v; jumps on the network's u (its method and
output in the legend); the previous run faint. Section 5's S3c text stands.

THE CUMULATIVE GAP (U2), under "How well they landed": F_landed(x) - F_drawn(x) across the board's x, from the ring's
4,096 landings - zero for a perfect field, its area W1. Mass in the wrong bump shows as a plateau between the bumps,
the misplaced share high: 1.6's lean in one line; one Euler step's pile at the mean shows as a step there.

THE JUMPS' TRIANGLE (U9): the plane of (r, t), r <= t, in 16ths - each cell the RMS of the network's u against the
exact u over 64 places at p_t's quantiles, z_i = F_t^-1((i - 1/2) / 64), so the error counts where mass is; over it,
as contours, the density of the rows' (r, t) - iMF's ordered logit-normal pair, the flow rows on the diagonal. Where
training draws its rows and where the network is still wrong, read together. The diagonal is flow matching (r = t);
the corner (r, t) = (0, 1) is the one jump from noise to data.
THE BATCH ON THE BOARD (U9): the last step's first 64 rows, read back with the chunk (D29), drawn faint - a flow row a
dot at (t, z_t), a jump row a short bracket from t to r at the height z_t: what the network was shown last.

### 9.9 The page's surfaces

THE PANEL (D26): a fixed RESULT AREA at its top, above the scrolling controls - the map (e across, x up, the ring's
dots and the transport curve), a square of half the panel's width, moved there from the panel's bottom, and beside it
W1 and its floor, the map's gap and, under a mean flow, the one-jump W1. On the phone it sits under the board. Under
it the sections, as collapsing headers in iMF's order: your drawing; the field; the network (machine, shape, method,
output); the sampler; the probe (its readout; its boxes: the pairs, the two wires, the identity); behind the dots;
how well they landed (R8, the cumulative gap); learning (the chart, the triangle); the workings.
THE STRIP (D21): under the board, a sixth of its height, while the probe is on.
THE SMOOTH BACKGROUND (D28): each cell drawn with its four corners' colours (`addRectFilledMultiColor`), the grid's
points at the corners, so the 64 rows shade into each other; the counted field's empty cells stay empty.
THE START (D27): the page trains on the CPU from its first frame, as now, and takes the GPU by itself the first time
its pipelines are made - unless the visitor has chosen a machine; the CPU's field chunks are one step row (256 grid
rows), so a job carries several steps. The GPU's speed is measured in U1 and its steps a batch raised where the
field's chunk is not the limit: zimrnum_fit's GPU trains about 1,000 steps a second; this page's read 152 at one step
a batch on Dec 9 (r2b_net_3600.png).
PRESETS (D31): the explainer's three bumps - weights 0.32, 0.22 and 0.46 at -1.7, -0.55 and 1.35, widths 0.22, 0.16
and 0.30 - beside two bumps and N(0, 1), so that the page's numbers can be laid beside the explainer's own.
THE TOUR (U10, D30): a "Tour" button at the guide's head - nine stops in iMF's order, each a paragraph and a "Next",
each setting the board (the probe, r, the background, the sampler, the method, the boxes): (1) the pairs and their
average; (2) one Euler step lands on the mean; (3) the chord: one jump lands; (4) the chord shrinks to the tangent:
the boundary; (5) an average is an area; (6) the identity is a sliver; (7) which way to differentiate: the two wires;
(8) train it - iMF against MeanFlow; (9) predict the landing - x-prediction, r swept from t to 0. The visitor may play
at any stop; "Next" sets the next stop's board. Each stop names the explainer's figure it draws.

### 9.10 Stages - each one or two turns, each ending green, each on Simon's go

  U1 THE PAGE MADE LEGIBLE (zimrnum_flow.zig, particles.zig, network.zig, kernels.zig - the page's own files): the
     result area with the map; S3c's deterministic W1 measure (particles.zig: 512 quantile starts through a
     `StepField`); the learning chart (the field's gap, W1 at the sampler's K, log axes, the run before faint); the
     smooth background; the CPU's 256-row chunks and the start's hand-over to the GPU; the GPU's speed measured.
     CHECKS: S3c's - at K = 1 on the exact v, W1 equal to the drawing's mean absolute deviation from the mixture's
     closed form (S3c's); seen to fail with the rows one step off. The job with 256-row chunks against the trainer on
     the twin, bit for bit (kernels_tests.zig's two, again). Headless: the CPU's first jobs, the GPU's first batch
     carrying the CPU's state - G9's chart with no jump at the hand-over.
  U2 R8 AND THE CUMULATIVE GAP (particles.zig, the page): R8 with its exact and network Euler lines; the cumulative
     gap. CHECKS: S3c's (the exact jumps' W1 at every K within the grid's resolution; Euler on the exact v falling
     from K = 1 to 64 on two bumps, its numbers measured once, a bar); the cumulative gap's integral, on a fine grid
     of 2^16 places, against 4.7's W1 from the sorted landings, two roads, 1e-3 (4.7 discretises at the landings'
     midpoints: an error of about one over the ring's 4,096).
  U3 THE PROBE GROWN, ON THE EXACT FIELD (exact.zig, target.zig, the page): P1 to P4; the backgrounds u to r, where
     it lands, and the stretch; the three bumps preset. exact.zig gains `averageVelocity(mixture, place, r, t)` (Z by
     bisection on F_r's closed form, any r), the path's place at any tau, `jumpStretch`, `labelSpread`.
     CHECKS: (a) u against RK4 through the exact v from (t, z) back to r, at 30 points across the board, 1e-4 - R3a's
     chord check with r freed; (b) the boundary: u at r = t - 1e-4 within 1e-3 of v; (c) the area: the trapezoid of v
     along the closed-form path, 2,000 points, against (t - r) u, 1e-4; (d) the identity: v against
     u + (t - r) du/dt, du/dt by central differences along the path, 1e-3 - and du/dt as d_t u + v d_z u (central
     differences in t and in z) against it, 1e-3; (e) the foot: at r = t, z - t v against `pairsThrough`'s posterior
     mean (the shares times the atoms' posterior means), 1e-9; at r = 0 against `landingOfRank`, 1e-6; (f) the
     stretch, p_t(z) / p_r(Z), against a central difference of Z in z, 1e-4; (g) the three bumps: v, u and
     (t - r) du/dt at the explainer's default point (t = 1, r = 0, z = 0.55) and at two more, against the
     explainer's own readout, read once in a browser and written into the check with its source - its RK4 on its own
     closed form - within 5e-3 (the page's atoms widen each bump's spread by under 0.5%: sigma_d = 8/511). SEEN TO
     FAIL: Z read from t's row in place of r's ((a) and (c) fail); du/dt's difference taken on one side only ((d)).
     The probe's bisections per frame (about ten, 50 halvings over 512 atoms) measured against G16; past 2 ms, the
     probe reads the tables' rows instead.
  U4 THE TWO WIRES, ON THE EXACT FIELD (exact.zig, the page): P5's scales and readout. CHECKS: Var(e - x | z) from
     the posterior, weighted by p_t and averaged over the rows, against `lossFloor` (1.7's other road), 1e-3; the
     mean of MeanFlow's errors over 10,000 pairs drawn from the posterior at a point (its d_t u and d_z u by central
     differences of `averageVelocity`) within three standard errors of zero - its aim unbiased, from drawn pairs, not
     from 1.11's algebra. (The two scales' spreads stand in the ratio |A| by construction: that is drawn, not
     checked.) SEEN TO FAIL: the stretch inverted, p_r(Z) / p_t(z) - U3's (f) and the readout's ratio both wrong.
  U5 THE KIT's PIECES (= S3a, with x-prediction's kernels; zn_mlp.zig, zn_mlp_kernels.zig, kit_mlp.zig). It waits
     for a quiet moment in the kit by the files' times - today they carry the numeric-conversion sweep's uncommitted
     edits (cast_helpers_plan.md) - and is told to the DynaFlow+ session first: its device learner will need the same
     conversions, and these are DynaFlow+'s own formula. S3a-i as section 5 has it (`act_tangent`, `flow_time_column`,
     `line_flow_rows`' jump rows, `recordOptimizerStep` public); three kernels more at the end of
     zn_mlp_kernels.zig, so that no kernel's index moves, in the kit's convention: `landing_to_velocity` (in place on
     an output region, u_kit = (x_hat - z) / max(1 - s, 1/64)), `landing_tangent_to_velocity` (u' from x_hat', v_hat
     and u, 1.12), `landing_gradient` (dL/dx_hat = dL/du_kit / max(1 - s, 1/64)); `line_flow_rows`' target kind
     (x - e, today's, or the data x); `mean_flow_tangent_rows`' direction source (the boundary pass's, today's, or
     the row's own x - e) - each a word of `Params`, 0 the robot's behaviour bit for bit. CHECKS: S3a's (section
     5); the three conversions on the twin against the host's formula in f64; `landing_tangent_to_velocity` against
     a central difference of the converted forward (`forwardHost` in f64 - an independent derivative);
     `landing_gradient` against a central difference of the converted loss; the robot's mean flow checks unchanged
     with every new word 0; vk-host-test, the three kernels on the device against the twin. Each seen to fail by its
     own line.
  U6 THE MEAN FLOW LEARNED (= S3b, with S3c's mean flow line; network.zig, kernels.zig, the page): iMF's step (9.7);
     the u grid at r and the jumps' grid; the method, the jump share and c on the panel; the network on the probe
     and in the strip; the network's error background; R8's jumps line; the one-jump W1 in the learning chart; 1.6's
     lean looked at with c and the cumulative gap. CHECKS: S3b's (section 5: a share of 0 against S2's step, bit for
     bit; the job against the trainer on the twin with the share on; the toggle with the share on; the learned jumps
     against the exact ones under a bar set from a run); the page's mean flow on a Gaussian target learning
     u(e, 0, 1) toward e - T(e) (the slow tier, its bar from the first run).
  U7 x-PREDICTION (network.zig, kernels.zig, the page): the output and the loss switches (9.7) for flow matching and
     iMF; the network's foot on the probe; the chart's and R8's lines labelled by output; P-B measured. CHECKS: a
     landing network on a Gaussian target N(mu, s^2) learning x_hat(z, t) toward its closed form,
     E[x | z_t] = mu + (1 - t) s^2 (z - (1 - t) mu) / ((1 - t)^2 s^2 + t^2) (the slow tier, a bar from a run); at the
     same weights, DynaFlow+'s loss per row (the data as the target, no conversion) against t^2 times JiT's (the
     converted rows), two code paths, 1e-5; the job against the trainer on the twin with each output.
  U8 THE ORIGINAL MEANFLOW (network.zig, the page): the third method; P-A measured - each method's loss beside its
     one-jump W1, the run before faint. CHECKS: with the targets as the direction's source, the jump rows' tangent
     directions on the twin equal each row's own x - e, read back, and no boundary pass recorded; MeanFlow's step
     against a host f64 reference of its loss's gradient at the outputs.
  U9 THE JUMPS' TRIANGLE AND THE BATCH ON THE BOARD (the page, network.zig): 9.8's two. CHECKS: the triangle's exact
     u at its cells against `averageVelocity`; the read-back rows' (r, t), gathered over many steps, against the
     closed-form density of two ordered logit-normal draws (`meanFlowRow`'s law) by chi-squared at 1%.
  U10 THE TOUR AND S4 (the page, the card, the docs): the nine stops; the guide rewritten for the mean flow; S4's
     polish - the phone (G7: the strip, the result area and the r handle under a finger), the card's text, the
     catalog row, the readme, the launcher. CHECKS: every stop's settings among the panel's own values (the tour a
     pure function, checked over its stops); the phone's screenshots, Simon's.

U1 to U4 touch the page's files alone and may go while the kit has other writers; U5 waits for the kit's quiet moment;
U6 needs U5; U7, U8 and U9 need U6; U10 comes last. Sizes, roughly, in lines with their checks: U1 300, U2 200,
U3 500, U4 200, U5 300, U6 600, U7 300, U8 120, U9 300, U10 300. THE GATE of each stage is written into it when it
starts (zimrnum_fit's rule), from S3 AS IT STANDS's (section 5); by day each check of new code is a minute or two, one
filtered test and its mutation; the learning checks (the slow tier) and the whole gate at commit time.

### 9.11 Decisions (Claude's, Dec 19, on Simon's "take the decision")

D17 SCOPE AND ORDER.
  (a) S3 as written first, then the pictures: the learned mean flow sooner. But the kit's files carry another
      session's edits today, and the pictures that explain the mean flow would wait behind kernel work.
  (b) THE PAGE's OWN STAGES FIRST (U1 to U4), S3 folded in as U5 and U6, then x-prediction, MeanFlow, the triangle,
      the tour. CHOSEN: every picture of the mean flow is drawn first from the exact field, where it is checked
      against closed forms, so the network's version arrives on a board that already shows what it should look like;
      and the first four stages need no kit edit.
D18 THE ROWS' TIMES (S3b's first question, open since Dec 9).
  (a) every row from iMF's law, as the robot's: faithful; but a share of 0 is then not S2's flow matching, and 1.7's
      floor no longer describes the chart.
  (b) THE JUMP ROWS FROM `meanFlowRow`'s ORDERED LOGIT-NORMAL PAIR, THE FLOW ROWS FROM S2's UNIFORM t. CHOSEN: a share
      of 0 is S2 bit for bit (a check, and the page's flow matching stays one thing), the flow rows keep 1.7's floor,
      and the jump rows are iMF's. The time law as a knob (section 3's M4) stays later.
D19 WHERE v_hat COMES FROM (robotgpu_plan.md's open "whether the page's network gets a v output of its own").
  (a) THE BOUNDARY PASS, u(z, t, t): iMF's Algorithm 1 and the robot's kernels as they are. CHOSEN.
  (b) iMF's auxiliary v head (5.68 against 5.97 FID in iMF's ablation; the robot's B691, not built): later, the
      robot's first, so that the page keeps running the robot's own mean flow (D9).
D20 THE PROBE's r: a handle on the path, snapped to the board's 64ths, default 0 - a continuous r would ask a row of
    the tables every frame and a grid of the network it cannot read in time; and the chord's foot always drawn, since
    x_hat = z - t u is a fact of every field, not of x-prediction alone.
D21 THE STRIP UNDER THE BOARD, on its time axis - against a plot in the panel: aligned, the r and t lines run through
    both and Figure 4's two plots become one picture; the panel has no room.
D22 THE BACKGROUNDS: one list of seven (9.6), r clamped to each cell's own t - so that the r handle sweeps the whole
    board between the denoiser (r = 1) and the transport (r = 0), and no cell is ever undefined.
D23 THE TWO WIRES twice: at the probe on the exact field (U4) and as a training method (U8) - section 7's M3
    promoted. iMF's first finding is the paper's core, and the page can show it both as noise at a point and as a
    loss that does not fall.
D24 x-PREDICTION (Simon's ask).
  (a) a landing output for flow matching alone, with DynaFlow+'s loss: the smallest; but pMF's x-prediction for a
      mean flow is left out, and the foot has no network to show.
  (b) THE OUTPUT A SWITCH FOR EVERY METHOD; THE LOSS ON VELOCITIES (JiT, pMF) OR, FOR FLOW MATCHING, ON LANDINGS
      (DynaFlow+). CHOSEN: three published recipes on one page - DynaFlow+ (a landing out, the loss on landings), JiT
      (a landing out, the loss on velocities), pMF (a mean flow, a landing out, the loss on velocities). The fourth
      combination, a velocity out with the loss on landings, is no published method and needs a weighted squared
      error the kit lacks. The division floored at 1/64 (1.12); the conversions as kit kernels in the kit's
      convention - DynaFlow+'s own formula - behind words that leave the robot's behaviour bit for bit; the field's
      chunks converted on the machine, so the page reads velocities as today.
  (c) also the loss on landings for a mean flow: one more word in `mean_flow_gradient` (the error scaled before the
      weight); no paper does it. Later.
D25 THE LEARNING CHART: the field's gap and W1 at the sampler's K on log axes, the loss a number, the run before
    faint - against keeping the loss chart, which reads 1.937 over 1.907 and shows nothing after a second.
D26 THE PANEL: a fixed result area holding the map at its top, the sections collapsing headers in iMF's order -
    against tabs, which hide the result while a control is used.
D27 THE START: the CPU first, the GPU by itself once its pipelines are made, unless the visitor chose; the CPU's
    chunks one step row. D8 stands - both machines and the toggle; only what a first visitor meets changes.
D28 THE SMOOTH BACKGROUND by corner colours - no texture; section 7's texture stays for the phone, if it needs one.
D29 THE TRIANGLE's ROWS read back with the chunk (64 rows of 3 numbers), not drawn again on the host: a host copy of
    the kernel's draws would be a second definition of them (claude.md: a transcription drifts).
D30 THE TOUR: nine stops in iMF's order, a pure function of the stop.
D31 THE EXPLAINER's THREE BUMPS, a preset and a check: two implementations of one toy - the explainer's RK4 on its
    closed form, the page's tables on its atoms - must agree.
D32 LEFT FOR LATER: 9.12's list.

### 9.12 Left out of Revision 2, and why

  - GUIDANCE (the explainer's Figures 9 to 11; section 3's X3): one drawing is one class. Guidance needs two drawn
    classes, a class column and iMF's columns for its gain and interval - a revision of its own, after the robot's
    KM3 has been measured.
  - iMF's auxiliary v head (D19); the loss on landings for a mean flow (D24 (c)); the rows' time law as a knob (M4);
    iMF's condition tokens and its ImageNet tables - nothing to see in one dimension.
  - THE SHORTCUT beside the mean flow (F7), and consistency training as a method of its own - 1.12 shows its
    principle at r = 0.
  - From the Dec 19 discussion, flow matching's own, strong but not about the mean flow: memorisation (X1 - a finite
    training set, whose exact field lands every dot on a training point: does the network?), the stochastic sampler
    (section 3's S4 - the score is -(z + (1 - t) v) / t, from v, so every source can run it), minibatch OT's batch
    size (C3) with a straightness number.


## 10. Revision 3 - what makes it the transport map, and what a network learns from what it is shown (Dec 20)

STATUS: FINAL Dec 20 - Simon: "Agree with all six, the plan is final. Don't implement yet." Written by the plan
procedure: studied, every idea brainstormed (10.2), Claude's preferences given with their reasons (10.3), the design
(10.4 to 10.7), the stages (10.8). D33 to D38 (10.9) decided by Simon one at a time, the plan revised after each -
each as Claude recommended. UNDER WAY since Simon's "continue with your plan" (Dec 20): V1 to V4 built, each green,
committed on his "(a) Commit and land" (Dec 20, relayed by the PM) and landed in main (c9c48440); V5 built, green,
committed on his "Yes land" (Dec 20) and landed (60ab5c42); V6 built Dec 21 and committed on his "Yes land" (96af57dc,
ready to land): REVISION 3 BUILT. (V1 had been built on his "Agree, and start V1", relayed through another session,
before "Don't implement yet".)

### 10.1 Where it starts

Revision 2 is done (U1 to U10, Dec 19-20), but for the phone's look (G7, Simon's screenshots). The page shows flow
matching, iMF and the original MeanFlow learning on a drawing, every line of iMF's step on the board, the triangle of
jumps, the tour. Three things are known since that it does not show:
  (1) P-A's DRIFT (the journal, Dec 20, 08:55): at iMF's floor c = 0.01 the long jumps are learned and then lost, as
      far as the training has gone and not as fast as it goes; with plain squares, not at all. The page has the c
      knob and says nothing of it.
  (2) WHY THE ODE IS THE MAP. The page proves the flow is the quantile map (1.2) by every dot keeping its colour's
      rank. It never shows the other side: a sampler with noise reaches the same drawing and loses the map - which
      is what makes the ODE the transport.
  (3) WHAT THE NETWORK IS SHOWN. Every row is a fresh draw of the drawing: the network never sees a finite training
      set, so the question every diffusion model raises - does it give back its training points, or the density they
      came from? - cannot arise.
Section 7 and 9.12's LATER list, strongest first: X1 (memorisation), S4 (the stochastic sampler), C3 (minibatch OT's
batch size), X3 (guidance), F7 (the shortcut), X2 (the 2-D page).

### 10.2 The brainstorm - every candidate, its cost and its worth

  T1  THE STOCHASTIC SAMPLER (S4): Euler-Maruyama with the score from v, a noise slider from the ODE (0) up. The dots'
      colours mix in the bins while the bins keep the drawing. Host-side only - `particles.zig` and the panel - and
      every source has v, so every source runs it. A readout of rank: the noises' and landings' Spearman correlation,
      1 for any monotone map. CHEAP, STRONG.
  T2  MEMORISATION (X1, F9): a training set of N draws of the drawing. Its exact field (1.3 with N atoms) lands every
      dot on a training point; the network trained on the N - does it? Page-side only: the training set is a drawing
      of spikes, and the rows kernel already draws from a drawing's quantile table. Readouts: the share of landings
      on a training point, W1 to the training set and to the drawing. CHEAP, STRONG - the generalisation question.
  T3  MINIBATCH OT's BATCH SIZE (C3): pairs sorted within minibatches of B, from independent (B = 1) to the map
      (B large). No closed form between: counting and the network show it, and R8's curve of W1 against steps
      measures how straight the paths came out. A change of the page's rows kernel (`line_flow_rows`, in the kit's
      file) and of counting. MEDIUM.
  T4  THE FLOOR's LESSON (P-A's drift): (a) said on the page - the tour's paragraph at c, the chart's one jump at
      c = 0.01 against c = 10^4; (b) tested further - the floor on the flow rows alone or on the jump rows alone, to
      learn which road the lean takes. (b) is a change of `mean_flow_gradient`, the robot's own kernel: the leader's
      file in spirit, and the robot's question more than the page's. (a) CHEAP; (b) MEDIUM, and not ours alone.
  T5  R6, RANK INVERSIONS: one long Euler step can carry dots past each other (1 + h dv/dz < 0). T1's rank readout
      measures it for free, at any K and any source. CHEAP - folded into T1.
  T6  R7, A PROBE LINE: the dots' histogram at any t against p_t. With T1 it is the check that noise keeps the
      marginals; on its own it repeats the background. CHEAP - folded into T1's checks, not the panel.
  T7  THE SHORTCUT (F7): a fourth method, the kit has its rows. Its principle is 1.12's at r = 0; the page would gain a
      method that looks like the mean flow's. MEDIUM-HIGH, WEAK here.
  T8  GUIDANCE (X3): two drawn classes, CFG and iMF's gain. A revision of its own, after the robot's KM3. HIGH.
  T9  THE 2-D PAGE (X2): a plan of its own. HIGH.
  T10 DRAW THE NOISE TOO (I3): transport between any two drawings. The closed forms rest on Gaussian noise (1.3); a
      drawn source needs other tables. HIGH, and it loses the score from v that T1 needs.
  T11 ONE TRAINING MACHINE FOR BOTH PAGES (section 7): a refactor of zimrnum_fit and this page. Nothing to see. LATER.
  T12 HEUN AND RK4 (S3): better ODE steps; R8 already shows steps against error. WEAK beside T1.

### 10.3 Claude's preference, and why

REVISION 3 IS T1, T2 AND T3, IN THAT ORDER, WITH T4 (a). One theme: what makes the flow the transport map - the ODE
(T1), the pairing (T3) - and what a network makes of what it is shown (T2). T1 first: host-side, every source, the
strongest picture for its cost, and its rank readout serves T2 and T3. T2 second: page-side, no kernel. T3 last: the
one kernel change. T4 (a) is a few lines in the tour's "train it" stop. Left out: T4 (b) - a question for the robot's
mean flow, proposed to the leader instead; T7, T8, T9, T10, T11, T12 (10.10).

### 10.4 The mathematics added

10.4.1 THE SCORE FROM v. With z = (1 - t) x + t e and v(z, t) = E[e - x | z]: x = (z - t e) / (1 - t), so
v = (E[e | z] - z) / (1 - t) and E[e | z] = z + (1 - t) v. Tweedie: the score of p_t is -E[e | z] / t:
    s(z, t) = -(z + (1 - t) v(z, t)) / t.
Every source has v on its time rows, so every source has s - the exact field's against its closed form (a check).

10.4.2 THE SAMPLER WITH NOISE. Forward in t, dz = (v + g^2 s / 2) dt + g dW has the marginals p_t for any g(t)
(Fokker-Planck: the s term's flux cancels the diffusion's). Its reverse, t from 1 down to 0, steps
    z <- z - h (v - g^2 s / 2) + g sqrt(h) xi,     xi ~ N(0, 1).
s grows as 1 / t near the data, so the noise is taken as g^2 = 2 eta t: the correction
h eta t s = -h eta (z + (1 - t) v) stays bounded, the noise sqrt(2 eta t h) xi dies at the data, and eta = 0 is the
page's Euler step bit for bit (D34).

10.4.3 RANK. The flow is the quantile map (1.2): a dot's noise and its landing keep their order, Spearman's rho = 1.
Noise mixes the order - rho falls with eta - while the landings' law stays the drawing's (W1 under the discretisation's
bar). One long Euler step can also break the order (1 + h dv/dz < 0, R6): rho < 1 at eta = 0 and small K is that.

10.4.4 A TRAINING SET's EXACT FIELD. N draws of the drawing, each snapped to the page's samples, are a mixture of N
atoms one sample wide - 1.3's closed form as it stands. Its field lands every dot within an atom of a training point:
the exact answer to "flow matching on N points" memorises. A network fitted to the same rows lands where its fit puts
them: on the points (memorised), on the drawing (generalised), or between. The share within two sample spacings of a
training point measures it.

10.4.5 MINIBATCH OT. Draw B noises and B data, sort both, pair by rank: B = 1 is the independent pairing, and as B
grows the pairs tend to the map's (D7's sorted pairing). Between, no closed form: counting estimates the field, the
network learns it. Straighter paths need fewer steps - R8's curve, W1 against K, falls faster.

### 10.5 T1, the sampler with noise

  - particles.zig: a step kind beside Euler and the jump - `Steps` unchanged, the noise a parameter of `Cloud.advance`
    (eta and the particle's own draws); the score read from the step's velocity row by 10.4.1. Jumps keep no noise
    (D35).
  - The panel, "How the dots cross": a slider "noise eta", 0 to 2, 0 by default; at eta > 0 a line of text says the
    dots now take random steps and the order is lost.
  - The readout: rho, the noises' and landings' rank correlation, beside W1 in the result area; it reads 1.000 for
    the exact field at eta = 0 and every K, and under 1 for Euler at K = 1 to 4 on two bumps (R6).
  - The tour: one stop after the sampler's, "Noise in the steps" - eta at 1, the colours mixing, rho falling, W1 kept.
  - Checks: eta = 0 is Euler bit for bit; the exact field's score against the closed form's; at eta = 1 and K = 64 on
    two bumps, W1 against the drawing within a bar measured first, rho under a bar; the dots' cumulative at t = 1/2
    against p_t's (the probe line's check, T6), its distance under a bar.

### 10.6 T2, memorisation

  - The panel, "Your drawing": a training set, off by default, N from 4 to 512 in powers of two, and "draw another
    set" (its seed). On: the bins show the training points as ticks; the exact field and counting read the set; the
    network trains on the set - its rows drawn from the set's quantile table - and starts afresh.
  - The readouts: the share of landings on a training point; W1 to the set and W1 to the drawing. The chart gains the
    share as a line, on the network's runs.
  - The tour: one stop, "A training set" - N = 16, the network learning; does it land on the sixteen?
  - Checks: the set's exact field lands 99% of the dots within two spacings of a point (N = 16); the set is the same
    for one seed and N; switching the set off gives the drawing's tables bit for bit.
  - What it costs: a second drawing (the set) beside the drawn one, and the readouts. No kernel.

### 10.7 T3, minibatch OT

  - `line_flow_rows` (src/gpu/zn_mlp.zig, the page's own rows kernel): pairing by rank within groups of B rows of a
    step, B = 1, 2, 4 ... 64 - each row ranks its noise and its data draw among its group's (2B comparisons a row,
    131,072 a step of 1,024 rows at B = 64); the CPU twin runs the same code. The sorted pairing stays as it is
    (B = the map).
  - counting.zig: its pairs made the same way, on the CPU, for the counted field.
  - The panel, "How the pairs are made": independent, minibatch OT of B (a slider), sorted. The exact source offered
    only for independent and sorted (no closed form between): with B set, the board says so.
  - The readout: R8's curve per run, the previous run's faint - straighter paths, fewer steps.
  - Checks: B = 1 is the independent pairing's rows bit for bit; the group's ranks a permutation; at B = 64, the pairs'
    rank correlation over 1,024 rows above a bar; counting at B large tends to the sorted field (gap under a bar).

### 10.8 Stages - each ending green, each on Simon's go

  V1  T1's sampler and score on the exact field; the slider, the rho readout; its checks. particles.zig, the page.
  V2  T1 for counting and the network - every source; the tour's stop; T4 (a)'s lines in the paragraph of the stop
      where iMF trains ("train it" - the tour has no stop of the floor's own).
  V3  T2's training set: the second drawing, its exact field, counting on it, the ticks; its checks.
  V4  T2's network on the set: the rows from the set, the readouts and the chart's share line; the tour's stop.
  V5  T3's kernel and its CPU twin; counting's minibatch pairs; its checks.
  V6  T3's panel and readout; the card, the catalog's row, the readme's paragraph for all of Revision 3.
Each stage's checks of a couple of minutes, nothing on the GPU but the page's headless look, and anything over ten
minutes of CPU posted on the board first (the leader's rule, Dec 20).

### 10.9 Decisions - Simon's, one at a time (all taken Dec 20)

D33 SCOPE AND ORDER - DECIDED Dec 20, (a) (Simon: "a"). (a) T1, T2, T3 with T4 (a) - Claude's (10.3); (b) T1 and T2
    only, T3 later - no kernel change at all; (c) T2 alone, first - the generalisation question before the sampler;
    (d) another set.
D34 THE NOISE's SCHEDULE - DECIDED Dec 20, (a) (Simon: "noise that fades to zero at the data"). (a) g^2 = 2 eta t -
    bounded at the data, eta = 0 the ODE (Claude's); (b) constant g - the textbook's, but the score's 1 / t makes the
    last steps blow up; (c) the DDPM-matched g, one setting, no slider. As 10.4.2 has it: the step
    z <- z - h (v + eta (z + (1 - t) v)) + sqrt(2 eta t h) xi, its noise gone at t = 0.
D35 JUMPS AND NOISE - DECIDED Dec 20, (a) (Simon: "keep jumps noiseless, noise only under Euler"). (a) jumps stay
    noiseless, the slider shown only under Euler (Claude's: 10.4.2's step is the instant field's, and does not carry
    over to a jump of length t - r); (b) a consistency model's stochastic sampler - each jump to the data, re-noised
    to the next time - a different sampler from eta's, and right only where the jump is exact. (b) is LATER (10.10).
D36 THE TRAINING SET's SIZES - DECIDED Dec 20, (a) (Simon: "powers of two from 4 to 512, off by default"). (a) 4 to
    512 in powers of two, off by default (Claude's: eight clicks cross the whole range, and memorisation changes over
    a factor of two, not over one point); (b) a free slider; (c) three presets, 8, 64, 512 - likely to skip the edge,
    somewhere between 16 and 128 for the page's 3 x 64 network. With each: "draw another set", the same N; a new
    drawing redraws the set from it.
D37 MINIBATCH OT's B - DECIDED Dec 20, (a) (Simon: "powers of two up to 64, ranked in the kernel"). (a) powers of two
    to 64, by rank within groups in the kernel (Claude's: 2B comparisons a row - ranked on the rows' uniform draws,
    which their quantile maps keep in order - and past 64 the sorted pairing already shows the limit); (b) up to the
    whole step, 1,024 - two million comparisons a step; (c) an approximation by stratified draws, no sort - a
    straighter coupling than minibatch OT's at the same B, so the slider would teach the wrong curve.
D38 THE FLOOR's LESSON - DECIDED Dec 20, (a) (Simon: "say it on the page, leave the split to Alex"). (a) T4 (a) only -
    the lines in the "train it" stop - and the split-floor question offered to the leader for the robot (Claude's:
    `mean_flow_gradient` is the robot's own kernel, and the answer matters most to its mean flow); (b) T4 (b) in this
    revision, the kit's kernel changed with the leader's agreement. Offered to the leader Dec 20.

### 10.10 Left out of Revision 3, and why

  - T7 the shortcut, T8 guidance, T9 the 2-D page, T10 a drawn noise: 10.2's costs, each a revision of its own.
  - T11 one training machine for both pages: a refactor, nothing to see.
  - T12 Heun and RK4: R8 already shows steps against error; T1 is the stronger use of the sampler's panel.
  - A STOCHASTIC JUMP SAMPLER (D35 (b)): a consistency model's multistep sampling - each jump to the data, the
    landing re-noised to the next time. Its own revision, if the mean flow's few-jump sampling wants a noisy form.


## 11. Journal

- Dec 6 - v1 draft, after what section "WHAT WAS READ" lists. Found: the kit already has iMF (Track K's KM2, its
  kernels and recording) and the tangent pass for the skip network (KM1); the tangent for the dense MLP was deferred
  for want of a reader - this page would be it. The 1-D facts that make the page a proof (1.2: the flow is the
  quantile map, hence the OT map; v = -d_t F / p; one Euler step lands on the mean) and a prediction to look at (1.6:
  iMF's weight bends a 1-D field toward conditional modes). Five decisions to ask, one at a time: D3, D7, D8, D9, D10.
- Dec 6 - D3 decided by Simon: time downward, the Galton board, as proposed (its first asking was lost when the session
  ended, and it was asked again). Next: D7.
- Dec 6 - D7 decided by Simon: both pairings in S1, a toggle - independent and sorted (x1 = T(x0)) - as proposed.
  Next: D8.
- Dec 6 - D8 decided by Simon: the GPU and the CPU, a toggle - zimrnum_fit's design, against the recommendation (GPU
  only). Revised: the page paragraph; G6, and G9 (the seamless toggle) and G10 (breakpoints on the job's thread) added;
  2.1's CPU machine (zimrnum_fit's job, chain and toggle, cited); N3 core, N6 left out; 4.1's kernels.zig and
  kernels_tests.zig; 4.8's one trainer for both machines, the job, the toggle; the panel's Machine row; S2's job
  checks and hand-over; S2c and S3 on both machines; section 7's inline contrast, speed log and shared machine.
  Next: D9.
- Dec 6 - D9 decided by Simon: the page's own rows kernel on KitMlp, and the robot's three mean flow kernels through
  `flow_time_column` (4.9), as proposed. Next: D10.
- Dec 6 - D10 decided by Simon: the jump share and the floor c, as proposed; the direction toggle left out (section
  7). 4.9's step lost its "or MeanFlow's direction"; its sampler paragraph says the floor's slider (log10, 0.01 to
  10^4). Every decision answered; the whole list (section 6) asked back for agreement.
- Dec 6 - Simon: "Agree with all" (D1-D12). The plan is FINAL. Nothing starts before his go; the first stage is S1a
  (target.zig, exact.zig and their checks).
- Dec 6 - Simon: "Start S1a". S1a split in four turns, each's new code about 150 lines (his rule): S1a-i target.zig;
  S1a-ii its checks and the step `test-zimrnum-flow`; S1a-iii exact.zig; S1a-iv its checks. S1a-i WRITTEN (NOT
  BUILT): `examples/zimrnum_flow/target.zig` - the board's range [-4, 4] and 512 samples; the standard normal's density
  and cumulative (zimrmath's `erfc`, 1.2e-7 relative, so the exact tables' checks take bars from that, not 1e-6);
  `Drawing` (heights in a density's units, version, `drawTwoBumps`, `twoBumps`, `drawGaussian`, `paintSegment`);
  `Mixture` (weights, `weights_below`, `of` - null for an empty drawing - `mean`, `cumulative` summing only the atoms
  within eight widths, the rest from the prefix of weights); `QuantileTable` (`of`: one sweep in eighths of an atom's
  width; `draw`). DEPARTURES: the two bumps moved apart and narrowed (-1.8 and 1.5, spread 0.3; mean 0.51) - at the
  plan's -1.5 and 1.2 the mean, 0.39, sat on the right bump's shoulder at a quarter of its peak, not in a gap; and no
  table of T: T(x0) = Q(Phi(x0)) (4.3, 4.4, 4.8 revised). zm's `lerp` takes an f32 weight, so the f64 interpolations
  are written out. fmt, ast-check and zimrlint (60 rules, a planted copy seen to fail) clean. build.zig untouched: it
  changed at 13:55 and zimrlint was rebuilt at 13:58 - someone was building - so the test step waits for S1a-ii.
- Dec 6 - Simon: "Go on with S1a-ii". WRITTEN (NOT BUILT): `examples/zimrnum_flow/tests.zig`, target.zig's six checks -
  the two bumps' mass 1 and mean 0.51 (by hand) in a gap under 1% of the tallest height; the windowed cumulative
  against the plain sum over all 512 atoms (1e-12); every quantile knot at its share of the mass (1e-5, where a knot one
  sweep step off misses by about 2e-3), the knots in order, the ends at 0 and 1; a draw read straight between two knots
  and clamped at the ends; a stroke's straight line between its ends, clamped, the samples outside untouched; no
  mixture for an empty drawing. build.zig (quiet since 13:55): the step `test-zimrnum-flow`, after test-goban's block
  and built as it is (the tests' file with `zm` alone, Debug, the quick tier). fmt, ast-check, zimrlint (60 rules; a
  planted copy of tests.zig seen to fail) clean on tests.zig, target.zig and build.zig. TO SEE EACH CHECK FAIL ONCE
  (G8), one mutation at a time: 0.7 -> 0.6 in `drawTwoBumps` (mass and mean); `reach_in_widths` 8 -> 2 (the
  windowed cumulative); `previous_x + sweep_step * along` -> `previous_x` (the knots); `@min(zm.floori(...) + 1, ...)`
  in `draw` (the draw); `largest_height` -> `2.0 * largest_height` in `paintSegment` (the stroke); `has_mass` always
  true (the empty drawing). Next: S1a-iii, exact.zig.
- Dec 6 - Simon: "Go on with S1a-iii". WRITTEN (NOT BUILT): `examples/zimrnum_flow/exact.zig` - the grid (65 time
  rows t = j/64, 256 columns over the board), `pathSpread` (S_t), `Row` (densities, cumulatives, velocities),
  `computeRow` (1.3's three sums over the atoms in one pass; an atom past eight spreads counts whole or not at all in
  the cumulative and nothing in the density; where no atom is in reach, the velocity is the nearest atom's bracket,
  the posterior's limit), `quantileOfRow` (a row's cumulative inverted between two columns: the iso-quantile lines),
  `Tables` (`reset`, `refreshStalestRow` - one stale row, in turn from where the round left off, so a drawing that
  keeps changing still has every row brought up to date - `freshRowCount`, `jumpLanding` F_to^-1(F_from(x)) and
  `lossFloor` by the trapezoid over the rows). A full refresh is about 65 x 256 x 512 exp-and-erfc pairs, estimated
  at a few hundred milliseconds natively: the page refreshes rows within a frame budget (S1b measures it). One of
  S1a-iv's checks came now, so that `test-zimrnum-flow` compiles exact.zig: "at t = 0 the exact row is the noise's
  own, and its velocity E[x1] - x" (E[x1] summed from the weights by hand; seen to fail by flipping `pull`'s sign).
  fmt, ast-check, zimrlint (60 rules: a 124-column doc line and `jumpLanding`'s four parameters on one line, both
  fixed) clean. Next: S1a-iv, the exact tables' checks.
- Dec 6 - Simon: "Go on with S1a-iv". WRITTEN (NOT BUILT), in tests.zig - helpers: the Gaussian target N(0.5, 0.3^2)
  drawn within six spreads (its mixture's spread s = sqrt(0.3^2 + sigma_d^2)), its path spread sigma_t written apart
  from exact.zig, `freshTables` (on the heap: 400 KB), `tableVelocity` (a row read straight between two columns) and
  `landingByRk4` (steps two rows long, so each middle is a row). Checks: (1) TWO DERIVATIONS - on the two bumps at
  t = 0.1 .. 0.9, the posterior velocity against -(F_(t+h) - F_(t-h)) / 2h / p wherever p > 0.05, within 1e-3 (the
  step's error under 1e-5; erfc's, smooth, about 2e-4 at most there); (2) THE GAUSSIAN's CLOSED FORMS - five
  iso-quantile lines at every row against t mu + sigma_t z (2e-3: the columns' straight lines cost up to 1e-3), RK4
  through the table's velocity landing on T(z) = mu + s z (1e-3), the whole jump 0 -> 1 on T and the jump 1/4 -> 3/4
  keeping its standardised place (2e-3); (3) THE FLOOR against Simpson's integral of 1 + s^2 - (t s^2 - (1 - t))^2 /
  sigma_t^2 (1e-3; the rows' trapezoid and the board's cut tails, about 2e-4). Two full tables of the Gaussian and
  fifteen rows of the bumps: about two seconds in Debug, estimated. TO SEE EACH FAIL ONCE: `/ spread` dropped from the
  densities (1); `pull`'s `- (1.0 - time)` made `+` (2's RK4); `(x - path_center)` made `(x - atom_x)` in
  `standardised` (2's lines and jumps); `quantileOfRow`'s `along` made 0 (2's jumps); `lossFloor`'s end rows weighed
  1.0, not 0.5 (3). fmt, ast-check, zimrlint (60 rules) clean. S1a IS WRITTEN: its gate is `zig build
  test-zimrnum-flow` passing and each of its checks seen to fail once (S1a-ii's and these). Next: S1b, the page in
  the exact mode.
- Dec 6 - Simon: "Go on with S1b". S1b split in four turns: S1b-i falling.zig - the particles, the sampler's field,
  the landings; S1b-ii the readouts (bins, W1 and its floor, the map's gap), the exact fields for Euler and for jumps,
  and their checks; S1b-iii the page's skeleton - the app's build entry and card, the state, the exact tables
  refreshed within a frame budget, the bins' plot and the stroke; S1b-iv the fall's plot, the map's plot, the panel.
  S1b-i WRITTEN (NOT BUILT): `examples/zimrnum_flow/falling.zig` - `StepField` (K rows of velocities over the exact
  tables' columns: the instant's v at each step's start for Euler, the average velocity over each step for jumps -
  one shape for every source of field, so the sampler never asks which; `velocityAt` reads a row straight between two
  columns), `Particle` (its noise, its rank Phi(x0) - its colour - its start, the step it is in from where to where;
  `boardPoint` for drawing, on the straight line between two steps), `Landings` (a ring of the newest 4,096 (noise,
  landing) pairs), `launch` and `Fall` (`restart` - every start spread over one fall, the landings emptied - and
  `advance` - each particle takes every step it has reached; past its last it lands and starts again from new noise
  one fall later; more than two falls behind the clock, it starts afresh instead of taking every missed step). A
  particle's first step is computed at its launch, up to a fall before it starts: a field that changes meanwhile
  moves that one step only. A change of K or of the field's source restarts the fall (4.6), so a particle's steps are
  always counted in the field's own K. fmt, ast-check, zimrlint (60 rules; four signatures put a parameter a line by
  its own autofix, fn-args-multiline alone) clean. Not compiled by any step yet: S1b-ii's checks import it.
- Dec 6 - Simon: "Go on with S1b-ii". WRITTEN (NOT BUILT), in falling.zig: `Steps` (K as the enum of 1, 2, 4 .. 64,
  so a K that does not divide the tables' 64 rows cannot be asked for), `readColumns` (one home for reading a row
  between columns; `StepField.velocityAt` calls it), `eulerFieldFromExact` (step k reads row k (64 / K)),
  `jumpFieldFromExact` (step k's average velocity (landing - x) K from the exact jump), the bins (`bin_count` 64,
  `binOf`), `Readout` and `readLandings` (each bin's count and summed rank; W1 against the exact t = 1 row's
  quantiles; the map's gap, the RMS of x1 - T(x0)). DEPARTURE: the readouts read T from the EXACT jump t = 0 -> 1,
  not from the quantile table at Phi(x0) as S1a-i's journal said - the table's first and last 1024ths of the mass
  are straight lines up to a whole unit of x long, which would put a floor of about 0.02 under the map's gap (0.2%
  of the landings off by up to 0.5); the quantile table stays the draws' (counting, the network's rows). The W1
  noise floor (4.7) is left for the page (S1b-iv): it is a draw through the quantile table read by `readLandings`'
  own `distanceToDrawing`. In tests.zig: `endRowsTables` (rows 0 and 64 alone: all one step, one jump and the
  readout read), `fallTwice` (two falls, every particle landed). Checks: "one Euler step of the exact field lands
  every particle on E[x1]" (the two bumps: every landing within 1e-9 of E[x1] summed from the weights, for the noise
  inside the board; the spike in one bin; its W1 against E|X - E[x1]| summed from the atoms, 3e-3) and "one exact
  jump lands every particle on the transport map, the landings' ranks in order across the bins" (the Gaussian: every
  landing of a noise within 2.5 on mu + s z within 2e-3; each bin's mean rank above the bin before's; the readout's
  map gap under 2e-3 - its T and the field are both the exact jump, so this holds its plumbing, not the map; W1 of
  2,000 true draws under 0.02). TO SEE EACH FAIL ONCE: Euler reading row (step_index + 1) (rows_per_step) - the
  first; the jump's landing row `from_row + rows_per_step - 1` - the second's map; `landings.add` given a fresh
  `random.floatNorm(f64)` for the noise - the ranks; `readColumns(&map_landings, landed_x)` - the gap; the sort
  dropped from `readLandings` - the second's W1. fmt, ast-check, zimrlint (60 rules; two signatures autofixed,
  `std.Random` bound once) clean. Next: S1b-iii, the page's skeleton.
- Dec 6 - Simon: "Go on with S1b-iii". S1b-iii WRITTEN (NOT BUILT), narrowed to what makes a page that runs (the rest
  of 4.2 moves on: S1b-iv the fall - the Euler field each frame, the particles in a fall plot over the bins, the
  landings' bars and the readouts; S1b-v the fall plot's background and exact paths, the map plot, the sampler's
  controls): `examples/zimrnum_flow/zimrnum_flow.zig` - `State` (the drawing and its mixture, the last with any mass;
  the exact tables; the bins' plot held still), `initState` (two bumps; the tables reset after the state's whole
  init), `keepExactFresh` (the mixture made again when the drawing has changed, unless nothing is left drawn; then the
  stalest rows refreshed until 3 ms of the frame are spent - `wgpu.nowMs`, which the smoke runner steps 16 ms a call,
  so there one row a frame), `pageLayout` (zimrnum_fit's: the board left and the panel right, or the board over the
  panel on a phone), `drawWithThePointer` (zimrnum_fit's stroke, a `PenPoint` in the plot's own f64), `drawBoard` (for
  now the bins' plot alone: the drawing's curve, not interactive, dragged across to draw), `drawPanel` (Two bumps,
  Gaussian; "nothing drawn: the last drawing stays"; the exact answer's fresh rows), `update`, and the `app` spec
  (1200 x 800, managed memory). build.zig: the app's entry after zimrnum_fit's, no kernels; src/web/manifest.json: its
  card ("compute", two stars), which `checkGalleryCatalog` requires from the first build. fmt, ast-check, zimrlint (60
  rules; one 122-column line, the panel's title named) clean; the manifest parses. TO SEE IT RUN: `zig build
  run-zimrnum-flow` natively - drag across the plot, the curve follows; Two bumps and Gaussian replace it; "rows
  fresh" climbs to 65 of 65 after each stroke (how fast is S1b's first measurement: 4.4's frame budget).
- Dec 6 - Simon: "Go on with S1b-iv". WRITTEN (NOT BUILT), in zimrnum_flow.zig: the fall in the State (its field, the
  particles and landings, `fall_has_started`, the noise's generator seeded 20261206, the readout and its sort room,
  the frames since the last reading, the fall plot's view, the frames' average and worst); `keepExactFresh` now says
  whether a row changed; `runTheFall` (starts once every exact row is computed for the drawing - before that, rows
  hold no numbers - the Euler field (K = 64) made again only on frames a row changed, every particle advanced to the
  clock, `readLandings` every 6 frames); `measureFrame`; `rankColor` (plot_core's `jet`: rank 0 blue, 1 red);
  `drawFall` (a plot of x across and -t up, its ticks relabelled 0 .. 1 downward, no series; each particle a dot in
  its rank's colour in the window's draw list); `drawLandingBars` (each bin's share of the landings as a density
  scaled by the drawing's own area, so a fall that lands as drawn fills the curve; mean rank's colour at alpha 150 so
  the curve shows through; cut at the plot's top); `drawBoard` now the fall (62%) over the bins; the panel's Landings
  rows (count and K, W1, the map's gap) and the frames line, green under 21 ms (G1's bar; first written 34, two
  frames' time, and fixed the same turn). fmt, ast-check, zimrlint (60 rules;
  `constructor-in-view` - the generator's `.init` given a typed declaration) clean. TO SEE IT RUN: `zig build
  run-zimrnum-flow` - once "rows fresh" first reaches 65, the dots fall from the top; the bars rise under the two bumps
  in a rainbow from blue to red, in order; W1 settles near the noise floor of 4,096 landings - by a rough estimate,
  sqrt(2/pi) times the integral of sqrt(F(1 - F)) over sqrt(4096), a hundredth or two for the two bumps (S1b-v
  measures the floor) - and the map's gap to a small number whose bar this first run sets (G2, G3); a stroke moves
  the bars within a fall or two; the Gaussian preset shows the cloud narrowing to the middle of the fall and widening
  again (1.2's gotcha). The frames line is G1's reading only from `-Dmode=release` (native ReleaseSafe): the default
  debug build computes the exact rows several times slower. Next: S1b-v.
- Dec 6 - SIMON RAN S1b-iv (a screenshot): it runs. His own drawing - a spike near -3, a bump at -1.8, a broad bump
  at 0 running into a plateau, a spike near 2.9, two empty stretches between the first three: rows fresh 65 of 65,
  4,096 landed, W1 0.0472, the map's gap 0.0823, frames 6.9 ms on average, worst 100 ms (red). The bars follow the
  drawing, their colours in order. Simon: "nice. Continue." READ: (1) THE MAP's GAP IN x WAS MOSTLY THE READOUT's
  OWN. T, read straight between columns, jumps across each empty stretch, and every landing whose noise falls in the
  column across a jump reads off by up to the whole stretch: worked by hand, about 0.08 for two bumps' one gap with a
  perfect fall, about 0.03 for Simon's two. The rest: landings near where a jump falls that went to the other side
  (each costs the whole stretch in x), or landings from before his last stroke (the ring turns over in about 5 s).
  (2) W1 0.047 against a floor worked out at about 0.03 for his drawing - but one reading strays from its mean by
  about 40% (the integral of a Brownian bridge's distance from zero), so no finding yet. (3) The worst frame is the
  worst since the fall started: one hitch - a window dragged, the screenshot, a debug build's stroke - holds it red.
- Dec 6 - S1b-v split in three: S1b-v-i THE MAP - its plot, its gap in rank, W1's floor; S1b-v-ii the sampler's
  controls - K, Euler or jumps; a change empties the ring and resets the worst frame (zimrnum_fit's worst resets when
  its box changes); S1b-v-iii the fall's background and exact paths. S1b-v-i WRITTEN (NOT BUILT). falling.zig:
  `Readout.map_rank_gap` (was `map_gap`), the RMS of F_1(x1) - Phi(x0), F_1 from the exact t = 1 row, Phi in closed
  form - x1 = T(x0) says exactly F_1(x1) = Phi(x0), and in rank a landing just past a jump is off by almost nothing.
  The readout no longer reads the jump (`jumpLanding`) the one-jump field is made from, so the one-jump check stops
  being its own plumbing. `noiseFloor` (W1 of 4,096 true draws, each the t = 1 row's quantile at a uniform share);
  `mapLine` (T at each column, for the plot). zimrnum_flow.zig: `measureTheFloor` (while every row is fresh, one set
  of draws a reading, 64 sets in all, afresh for a new drawing; the panel shows "a perfect fall: mean +- spread"
  under W1); the map's gap "in rank"; `drawMap` - DEPARTURE from 4.2: under the panel's readouts, not beside the
  bins, so the fall and the bins keep the board's whole width (the panel had the room) - square, the ring's landings
  as 2-pixel dots in their rank's colour, T as a line over them. tests.zig: the one-jump check's gap in rank (bar
  2e-3 kept); "the noise floor of W1 is the binomial's mean distance from F" (100 sets on the Gaussian target against
  sqrt(2 / (pi n)) s times the integral of sqrt(Phi (1 - Phi)), by Simpson over 16 spreads; bar 15%, as a set strays
  about 40% and a hundred sets' mean about 4%); "the map's line is the Gaussian's transport map in closed form"
  (|x0| <= 2.5, 2e-3). fmt, ast-check, zimrlint (60 rules: `floor` and `dot` are reserved words, renamed; a nested
  `@max(@min())` split) clean. TO SEE IT: `zig build test-zimrnum-flow` - mutations, each failing its own check:
  F_1 read from row 0 in `readLandings` (the one-jump check); `noiseFloor` without its sort (the floor's); Phi left
  out of `mapLine` (the line's). `zig build run-zimrnum-flow -Dmode=release`: the map's dots on T's line, which
  rises straight up at each empty stretch; the rank gap small - G3's bar from this run; W1 within "a perfect fall:
  mean +- spread" (G2). Next: S1b-v-ii, the sampler's controls.
- Dec 6 - Simon's `zig build run-zimrnum-flow -Dmode=release` stopped on 14 lint findings, none in zimrnum_flow:
  character_flow.zig, gpu_learn_tests.zig, c2js.zig and geno_trainer.zig, all four being changed by another session
  that minute (15:44 to 15:51); by 15:57 the four lint clean. Every app's step needs the whole tree's `lint-check`, so
  another session's unfinished file stops this page's run too. Simon: "Go on with S1b-v-ii".
- Dec 6 - S1b-v-ii WRITTEN (NOT BUILT). falling.zig: `Along` (the velocity, the average velocity) and
  `fieldFromExact`, the sampler's one way to its field (`eulerFieldFromExact` and `jumpFieldFromExact` now private).
  tests.zig: the one-step and one-jump checks reach their fields through `fieldFromExact`, so a swapped dispatch fails
  both. zimrnum_flow.zig: the State's sampler - K and along, the field's own and the panel's wish; `runTheFall` takes
  the wish up on the next frame - the field made for it, the fall restarted (the ring emptied: its landings belong to
  the old sampler, 4.6), the worst frame reset (zimrnum_fit's resets when its box changes); `drawSampler` -
  DEPARTURE from 4.10's slider: K from a combo of the powers of two (ui.zig does not honour `SliderOpts.fmt`, so a
  slider over the power would read 0 to 6, and seven radio buttons would not fit across the panel), then Euler
  (velocity) or jumps (average velocity) as two radio buttons; the Landings line says "Euler steps" or "jumps". fmt,
  ast-check, zimrlint (60 rules) clean. TO SEE IT: `zig build test-zimrnum-flow` (the same checks, through the new
  entry); `zig build run-zimrnum-flow -Dmode=release` - G5: at 1 step, Euler, every dot falls straight to E[x1], one
  bar at the mean, the map's dots a flat line; at 1 step, jumps, every dot falls straight from its noise to T(x0) -
  the OT map's own road, the displacement interpolation - and the bars are the drawing, the rank gap under G3's bar;
  at 64 Euler steps the flow's curved road to the same landings (1.2: the ends are OT's, the road is not); every
  change empties the bins and resets the worst frame. Next: S1b-v-iii, the fall's background and the exact paths.
- Dec 6 - Simon asked for the road to his goal - flow networks on the CPU and the GPU, and the intuition behind
  Improved Mean Flows - nothing skipped; explained (S1b-v-iii, S1c, S1's gate, S2a-c, S3a-b, S4). Read for it: the iMF
  reference repo (Downloads/imeanflow-main, JAX). `imf.py` matches 1.6 - two logit-normal times, the later the start,
  half the batch no jump (`data_proportion` 0.5); the tangent along the network's own velocity (imf.py:373, "Different
  from original MeanFlow"); V = u + (t - r) sg(du/dt) regressed onto the velocity target (imf.py:376-385); each row's
  loss over sg(loss + 0.01) - but for two things the kit has not: an AUXILIARY v OUTPUT (models/imfDiT.py u_heads and
  v_heads) trained on the same target with its own weighted loss (imf.py:389-390), whose prediction at h = 0 steers the
  tangent where the kit uses u(x, t, 0); and guidance as inputs (the scale and its interval: images' classes, not a
  1-D density). Its time runs the other way (t = 0 the data), so its P_mean -0.4 is the kit's +0.4. A QUESTION FOR
  S3's START: give the page's network a v output of its own, or keep the robot's u(x, t, 0).
- Dec 6 - Simon: "Go on with S1b-v-iii". WRITTEN (NOT BUILT), in zimrnum_flow.zig alone - no new maths: the paths are
  `quantileOfRow` down the rows, which the Gaussian check already holds to its closed form, and the background reads
  the tables as they are. The State's `Background` (density, velocity, none) and `shows_exact_paths` - density and
  the paths by default; `backgroundColor` (density: a slate-200 fog at alpha 120 sqrt(p / the tables' largest), so the
  noise's spread at the top still shows beside the drawing's peaks; velocity: amber rightward, sky leftward, alpha 120
  min(|v| / 4, 1)); `drawFallBackground` (a cell for each step row's span of time and each column, the cells' edges in
  pixels found once a frame, a cell of alpha 0 skipped: up to 16,384 rectangles a frame); `drawExactPaths` (21
  iso-quantile lines, q from 0.025 to 0.975, 65 points each, slate-200 at alpha 150, under the particles);
  `drawShow` (density | velocity | none, the velocity's two colours named, [x] exact paths). DEPARTURE from 4.2:
  plot_ui's heatmap series is not used - its colormaps are opaque, and an opaque background buries the particles' jet
  colours. No new headless check: nothing pure was added. fmt, ast-check, zimrlint (60 rules) clean. TO SEE IT:
  `zig build run-zimrnum-flow -Dmode=release` - density: the fog narrows from the noise's spread at the top into the
  drawing's shape at the bottom, the dots inside it; velocity: at the top amber left of E[x1] and sky right of it
  (all of it heads for the mean), lower down the colours split at each empty stretch - where the flow decides which
  bump a dot goes to; at 64 Euler steps the dots ride the paths, at one jump they take chords across them; the frames
  line with up to 16,384 more rectangles a frame (G1). Next: S1c, counting.
- Dec 6 - Simon: "Go on with S1c". S1c split in four: S1c-i counting.zig and its checks; S1c-ii the page's counted
  mode - the field's source (exact | counted), 2,048 pairs a frame faded by exp(-frame seconds / 2), the quantile
  table kept with the drawing, the counted field for the sampler (Euler alone: counting keeps no jumps), Count afresh,
  the field's gap, the background from the counts - with the counted density and its check, and the quantile
  table's draws against F_1 by Kolmogorov-Smirnov; S1c-iii the segments; S1c-iv the sorted pairing, its exact field
  and paths (4.4) and their checks. S1c-i WRITTEN (NOT BUILT): examples/zimrnum_flow/counting.zig - `Table` (64 x 256
  counts and sums in f32: `clear`; `fade`, a cell under a millionth of a pair emptied; `splatPair` - `splat` is a
  reserved word, zm's - each row's point split between its two columns, a point past the board not counted);
  `rowVelocities` (S / C where a cell has counted a hundredth of a pair or more, else the row's nearest counted
  cell's, the left one on a tie, found in two sweeps; a row counting nothing reads zero); `eulerFieldFromCounts`;
  `fieldGap` (the RMS over the step rows' cells, weighted by the exact density). tests.zig: a pair splatted by hand
  (shares 3/4 and 1/4 at t = 0, 7/8 and 1/8 at t = 1/2, every row one whole pair and its whole displacement); empty
  cells by hand (both sides, the tie, a count under a hundredth ignored, a row counting nothing); a million pairs of
  two bumps against the exact field, bar 0.05 against about 0.022 worked out by hand - a cell's sampling variance is
  Var(x1 - x0 | x_t) over its count N p h, so weighted by p a row's mean square is the sum of Var over its cells over
  N: 6e-4 at t = 0, about 5e-4 a row. fmt, ast-check, zimrlint (60 rules) clean. TO SEE IT: `zig build
  test-zimrnum-flow`, three new checks - mutations, each failing its own: x0 and x1 swapped in `splatPair` (the hand
  check, and the million pairs'); the tie given to the right in `nearerCounted` (the empty cells'). Next: S1c-ii, the
  page's counted mode.
- Dec 6 - Simon: "Go on with S1c-ii". WRITTEN (NOT BUILT). counting.zig: `rowDensities` (the counts over their sum
  times the spacing: each row integrates to one, as p_t does). tests.zig: the million pairs' check reads the counted
  density too - RMS over every step row's cell under 0.01, against 0.002 worked out (a count strays by its root: the
  density by sqrt(p / (N h)), over a row's cells sqrt(1 / (256 N h^2)); the split between two columns smooths p by
  h^2 p'' / 12, under 0.001 at the peaks); "a hundred thousand draws through the quantile table follow the drawing's
  cumulative, by Kolmogorov-Smirnov" - bar 1.949 / sqrt(n), KS's at 0.1% (not 4.11's 1%: one seed in a thousand
  fails a right table, not one in a hundred), plus a knot's 1024th of the mass, the table's smear across the gap.
  zimrnum_flow.zig: `FieldSource` (exact, counted) and its wish, taken up as the sampler's - a change restarts the
  fall; the counting table and the quantile table in the State, the table emptied after the State's whole init;
  `countPairs` every frame, whatever the source (a switch finds it counted): the quantile table made again when the
  mixture has, the fade exp(-frame seconds / 2), 2,048 pairs; `makeTheField` (exact: either way along; counted: Euler
  alone), made again every frame under counting; the counted field's gap read with the landings; `sourceRow` - the
  background reads the field's own rows, the counted density and velocity under counting, two passes rather than
  every row held at once; `drawFieldSource` (exact | counted, Count afresh while counted); the sampler's jumps
  greyed under counting and the wish put back on Euler; "the counted field off by" under the exact answer's rows.
  fmt, ast-check, zimrlint (60 rules) clean. TO SEE IT: `zig build test-zimrnum-flow` - the density's half and the
  KS check; a mutation each: the counts' sum left out of `rowDensities`' normalising (the density's), u squared in
  the KS check's draws (KS). `zig build run-zimrnum-flow -Dmode=release` - Field: counted: the fall restarts on the
  counted field, its background the counts' fog, ragged at first and smoothing within a second; "the counted field
  off by" falls to a few hundredths (G4); Count afresh: the dots drop straight down (an empty table carries nothing)
  and the bins show the noise itself for a moment, then the field forms again; a stroke: the counted field follows
  within a couple of seconds - the memory's two; the frames line with the counting's millisecond (G1). Next:
  S1c-iii, the segments.
- Dec 6 - Simon: "review our whole example. This is supposed to be a teaching tool for flow matching. Make sure it
  is as understandable as it can be". A fresh reviewer (an agent reading the six files and the plan's sections 1 and
  4 as two learners: one using the page, one reading the code) ranked 20 findings and 3 bugs; each checked against
  the code before acting on it. ALL DONE (NOT BUILT): THE BUGS - B1, "nothing drawn" showed through every stroke and
  on a preset's click (the version compared after the stroke had moved it): `keepExactFresh` sets
  `drawing_is_empty`, the panel reads that; B2, after a pause past two falls every particle restarted at one instant
  and fell in lockstep for good: it restarts whole falls later, at its old place in the stream - with a check,
  "particles far behind the clock start again at their old places in the stream, not all at once" (red on the old
  code: every start equal); B3, an empty ring read W1 0.0000, and a part-filled one read W1 high against a floor
  measured on 4,096: the readouts wait for a full ring ("landing: n of 4096"). THE PAGE - a "What you see" guide at
  the top, open until closed (the fall, the colours as the optimal transport map, flow matching as the average slope
  of the pairs' lines, what to try); sections in the order a learner meets them: your drawing, velocity field, how
  the dots cross, behind the dots, how well they landed, workings (dim), the map last; a tooltip on every control
  and readout; the labels in words - "exact (worked out)" and "counted (from pairs)", "Clear the counts", "counted vs
  exact", "Euler" and "jumps" with a dim line saying what a step does, "distance to your drawing (W1)", "true samples
  score", "off the optimal map", the fall's time axis "from the noise (0) down to your drawing (1)", the bins' "bars:
  where the dots landed, coloured by where they started", "N(0, 1)" for Gaussian, the title "Flow matching: noise
  into your drawing"; every dim line under the 40 characters the panel holds. THE CODE - the module doc as a list of
  what the page shows and what each file does; exact.zig: `pull` named `regression_slope`, and why the bracket is a
  straight line (given the atom, x1 - x0 and x_t are jointly Gaussian); `quantileOfRow` takes a `rank`, and says why a
  particle keeps its rank (paths cannot cross in 1-D); `jumpLanding` says why it lands where it does; a named
  `Tables.transportMap` (falling.zig's `mapLine` reads it); target.zig: why the atoms have a width (point atoms send
  v to infinity at t = 1), and no promise of the sorted pairing; counting.zig: why counting is flow matching (S / C
  minimises each cell's part of the loss exactly), `straight_path_velocity` for `displacement`, why counting has no
  jumps; tests.zig: why v = -d_t F / p (the continuity equation, integrated). Kept, against the review: the plots'
  "density" and "velocity" short, explained in tooltips (the panel's width); "share of the mass" inside the quantile
  table, which builds the table rather than following a particle. fmt, ast-check, zimrlint (60 rules) clean on all
  six files. Next: S1c-iii, the segments.
- Dec 6 - Simon: "Go on with S1c-iii"; mid-turn, his `zig build run-zimrnum-flow -Dmode=release` stopped on two
  compile errors - zm.float given an f64, zm.float64 given an f32: zimrmath's own @compileError, both take integers
  only. One error a wrong type, one instance of the generic, so ten uses sat behind the two lines: four in
  `splatPair` (f64 shares into the f32 table), three in `rowVelocities` and `rowDensities` (f32 counts read in f64),
  two in the splat check, one in `countPairs`' fade. FIXED: `@floatCast` to narrow (named f32 locals in `splatPair`),
  `@as(f64, ...)` or a typed declaration to widen; the unused `float` aliases dropped. Every other new line read again
  for its types - casts, enums, splats, optionals: nothing more found. S1c-iii WRITTEN (NOT BUILT), in
  zimrnum_flow.zig: THE PAIRS - the plan's "segments", named for the learner: the first 8 of each frame's 2,048
  counted pairs into a ring of 256, so a line stays about half a second rather than flickering away every frame;
  `drawPairs`, each a straight line from (x0, t = 0) to (x1, t = 1), faint (alpha 70) in its start's colour, over the
  background and the paths, under the dots; a "the pairs" checkbox beside "exact paths", off by default, with its
  tooltip; the guide's flow matching paragraph points to it, and says the lines cross while the flow never lets one
  dot pass another. No headless check: drawing only. fmt, ast-check, zimrlint (60 rules) clean on all six files. TO
  SEE IT: `zig build run-zimrnum-flow -Dmode=release` - tick "the pairs": a haze of crossing lines from the noise to
  the drawing, blue and red mixed everywhere - and the dots, carried by the field those lines average, never
  crossing. Next: S1c-iv, the sorted pairing.
- Dec 6 - Simon: "Go on with S1c-iv". WRITTEN (NOT BUILT). exact.zig: `computeSortedRows` - every noise x0 paired
  with its own landing T(x0) (minibatch OT, in 1-D a sort, the brainstorm's C2): T is increasing, so the pairs'
  straight lines never cross, each point of the board lies on one line, and its slope there is the velocity - no
  average - and its rank Phi(x0) the cumulative; the rows follow from 2,041 lines (eight to a column's spacing, x0
  evenly over the board, T from the independent answer's t = 1 row), `sortedRow` walking the columns and the lines up
  together, each column straight between its two lines, its density the mass between them over the room between them;
  every row stamped with the t = 1 row's version. Under 1 ms for all 65 rows, so made whole, not a few a frame - and
  every reader of `Tables` (Euler and jump fields, background, paths, field gap) reads them unchanged. tests.zig: "sorted
  pairs go straight" - a Gaussian target's sorted rows against x = t mu + ((1 - t) + t s) x0, the spread going
  straight from 1 to s: velocity mu + (s - 1) x0 within 4e-3 (T from the t = 1 row is good to 1e-3 at 2.5 spreads, and
  the velocity's error is that over the path's spread - at t = 1, over s), rank Phi(x0) within 2e-3; "sorted pairs leave
  the noise where it is" - N(0, 1) drawn, every velocity within two spreads under 2e-3 (the board's ends move T by 3e-5
  / phi(x)). zimrnum_flow.zig: `Pairing` and its wish in the State, taken up as the source's is - a change restarts the
  fall and empties the counts (the other pairing's would linger for the memory's seconds); `sorted_tables` and
  `keepSortedFresh` (made again whenever the independent t = 1 row is newer); `pairingTables` - what the field, the
  background, the paths and the field gap read; counting pairs a noise with Q(Phi(x0)) when sorted; the radios "pairs at
  random" | "sorted" under "Velocity field", with tooltips; the guide's what-to-try ends "Then sort the pairs: the paths
  go straight, and even 1 Euler step lands right"; the N(0, 1) tooltip, "Sort the pairs, and nothing moves". fmt,
  ast-check, zimrlint (60 rules) clean. TO SEE IT: `zig build test-zimrnum-flow` - two new checks; a mutation each: the
  slope taken as T(x0) alone (both fail); `zig build run-zimrnum-flow -Dmode=release` - sorted: the paths turn into
  straight lines, the dots ride them; 1 Euler step lands as well as 64 (W1 at its floor, the map's rank gap small);
  N(0, 1) with sorted pairs: the dots fall straight down; counted and sorted: "counted vs exact" falls far lower than
  with pairs at random - the sorted pairs agree, cell by cell, so there is no spread to average away. S1 is written
  whole; next: S1's gate - Simon's run of the checks and the page, natively and in a browser (G1-G5), before S2.
- Dec 6 - S1's GATE: Simon, "works. continue" - his run of S1 passed (his words; which commands, and whether the
  browser too, not said). S2 begins. Its files at 19:56: src/gpu/zn_mlp.zig changed 18:52 and src/gpu_learn_tests.zig
  19:18, both uncommitted - Track K's work in progress - and build.zig 19:52; src/kit_mlp.zig and
  src/gpu/zn_mlp_kernels.zig quiet since 11:42. As the plan says, nothing of S2 touches a busy file: the kit is mapped
  first, read only, to see what can go in quiet or new files.
- Dec 6 - THE KIT MAPPED (an agent, read only). Track K's uncommitted edits: zn_mlp.zig's `chunk_decode_frames` alone
  (8868-8892), gpu_learn_tests.zig 8050-8412 and 9800-10115, build.zig 27 lines. Every kit kernel must be a
  declaration of zn_mlp.zig (`installKernelLean` exports the registry's names from it; the twin calls
  `@field(M, name)(id)`), so `line_flow_rows` needs zn_mlp.zig whatever file holds its body - a new file would also
  need build.zig's three copies of zn_mlp.zig to copy it. Its place: after `mean_flow_gradient` (ends 8839), away from
  the busy lines; its registry line after zn_mlp_kernels.zig:216. Facts for it: kernels take `id: u32` and guard their
  own range; the uniform is `params`, the seed `lat_seed`; `latUniform(seed, row)` builds the same key as
  `latGaussian(seed, row, 0)`, so two draws need two sub-seeds (`latStepSeed(lat_seed, k)`; the robot's flow uses k
  0-6); KitMlp keeps no targets buffer - its targets are a region of acts (`t_off`), and it has no free region: a table
  must be reserved in `place`, after everything, so nothing moves. Checks can go in src/kit_mlp_tests.zig (quiet; it
  imports gpu/zn_mlp.zig and has the plain-Zig `Reference` forward); the device check in tools/vk_host_test.zig
  (quiet; `runFitDeviceCheck`'s pattern). S2a SPLIT IN THREE, the busy file last: S2a-i KitMlp (kit_mlp.zig, quiet) -
  `recordStep` public, `Spec.field_rows` with `setFieldInputs`, `recordFieldForward` and `requestFieldOutputs` (named
  for what they do: which chunk of the grid is the page's business, not the kit's), `Spec.table_floats` - and their
  checks; S2a-ii the `line_flow_rows` kernel, a free word of `Params` named for the sorted pairing, the registry's
  line, and its check on the twin against a host reference of its draws - once zn_mlp.zig is quiet, or on Simon's
  word; S2a-iii the kernel on the device against the twin (vk_host_test).
- Dec 6 - S2a-i WRITTEN (NOT BUILT), kit_mlp.zig and kit_mlp_tests.zig only (both untouched since 11:42 until
  now). `Spec.field_rows` and `Spec.table_floats`, both 0 by default; `place` reserves, after everything it reserved
  before, the field's inputs, its forward-only application (`forwardOnlyApplication`) when there are field rows, and
  the caller's table - so a spec without them is placed as before, and `fits` counts them; `KitMlp.field_application`
  (null without field rows), `field_inputs_offset`, `table_offset`; `recordStep` public (a caller laying its own rows
  records them before each step); `setFieldInputs` (an upload, before a recording, as `setBatch`),
  `recordFieldForward` (into the open recording, on the weights the steps before it leave), `requestFieldOutputs` (a
  range request, as `requestOutputs`), and `fieldApplication`, which asserts a field exists. Checks, in
  kit_mlp_tests.zig: "field rows and a caller's table come after everything else - no existing offset moves" (two
  networks of one shape, every region of the plain one in its place in the other, the extras from the plain one's end,
  the table last); "the field's forward, recorded after a step, is the network on paper on the stepped weights" (a
  step and the field's forward in one recording, the field's nine rows against the file's plain-Zig `Reference` on the
  weights after the step - within 1e-6 - and the step seen to move the weights). fmt, ast-check, zimrlint (60 rules)
  clean. kit_mlp_tests.zig runs in the robot family's binary (src/robot_tests.zig imports it): `zig build
  test-robot_tests -Dtest-filter="kit_mlp:"`. Mutations: the field's forward recorded before the step (the second
  check, its outputs then the weights before); the table reserved before the targets (the first). Next: S2a-ii, the
  rows kernel - zn_mlp.zig busy at 18:52 with Track K's `chunk_decode_frames`.
- Dec 6 - Simon, asked whether the kernel may go into zn_mlp.zig beside Track K's uncommitted edits: "Yes, add it
  now". S2a-ii WRITTEN (NOT BUILT). src/gpu/zn_mlp_kernels.zig: "line_flow_rows" after "goal_gain_free_target", the
  list's last (no index moves). src/gpu/zn_mlp.zig, three hunks clear of Track K's two (8918, 8936): `erfc` and
  `sqrt1_2` bound from zm (30); `Params._p44` named `line_flow_sorted`, its row's comment saying so (563); and, after
  `mean_flow_gradient` (8844), `line_flow_row_width` (3: [x_t | t | h]), `normalShare` (Phi through zm's erfc),
  `lineFlowQuantile` (`count` knots at acts `x_off`, read straight between the two around a share - the page's
  `QuantileTable.draw`, in f32), and `line_flow_rows`, one thread a row: x0 = latGaussian(sub-seed 7); the share a
  latUniform(8), or Phi(x0) when `line_flow_sorted`; x1 its quantile; t = latUniform(9) - sub-seeds clear of the robot
  flow's 0-6; the row [x_t, t, 0] at acts `y_off`, the target x1 - x0 at acts `t_off`. src/kit_mlp_tests.zig: "the
  line flow's rows are the pairs their draws say, at random or sorted, and no row past the last" - on the twin, 64
  rows and one thread more, a table of 1,025 knots evenly over [-1, 1] so that x1 = -1 + 2 share in closed form; every
  row's x_t and target within 1e-6, t exact, h 0, both pairings; the row past the last untouched (a sentinel). fmt,
  ast-check, zimrlint (60 rules) clean. TO SEE IT: `zig build test-robot_tests -Dtest-filter="kit_mlp:"` (S2a-i's two
  checks and this one); mutations: the noise drawn under sub-seed 8 (x_t and the target fail), the guard `id >
  params.rows` (the sentinel fails). The kernel joins every page that translates all the kit's kernels (build.zig's
  `zn_mlp_entries`) - its WGSL is a corpus note, and S2a-iii checks it on a device. Next: S2a-iii, the device check.
- Dec 6 - Simon: "Go on with S2a-iii". WRITTEN (NOT BUILT), tools/vk_host_test.zig alone (quiet since 11:42), beside
  zimrnum_fit's device check: `line_flow_knots` (65, coarse on purpose), `line_flow_rows_checked` (1,024, a page's
  batch), `line_flow_seed`; `lineFlowRowsOn` - on one pipe, a curved table (knots c^3 + c / 2 at c = 2 share - 1,
  rising), the kernel's rows, and its inputs and targets read back in one range (the targets follow the rows in acts,
  `reserveActs` pads nothing). Why curved and coarse: on a straight table every pair of knots, extended, is the same
  line, so a device reading the wrong pair would pass; on the curve the wrong pair is off by the second difference,
  6 c h^2 - at 1,025 knots at most 2e-5, twice the bar, so first written that way the check barely saw it; at 65
  knots (h = 1/32) up to 6e-3, hundreds of times the bar; `runLineFlowRowsCheck` - the device and the twin, at
  random and sorted, `latent_kit.largestRelativeGap` over every number laid, each pairing's gap printed; the test
  "zimrnum_flow's rows kernel lays on the device the rows it lays on the twin, at random and sorted", passing within
  `kitMatches`' bar, 1e-5 - the draws' logarithm and cosine, and the sorted pairing's erf, may round differently in a
  device's last bit; through the table's slope, at most 7, that is about 1e-6. fmt, ast-check, zimrlint (60 rules)
  clean. TO SEE IT:
  `zig build vk-host-test -Dtest-filter="rows kernel"` on a GPU; a mutation: the twin's run given another seed (the gap
  past the bar). S2a WRITTEN WHOLE. Next: S2b, the network on the GPU - the page's trainer (the table uploaded, each
  step's rows then the step in one recording, the field read back in chunks, the loss and its floor); build.zig's
  zimrnum_flow entry needs the kit's kernels then, and build.zig is another session's (changed 20:03).
- Dec 6 - Simon: "Go on with S2b". S2b SPLIT IN FOUR, a turn each on Simon's go: S2b-i THE TRAINER, network.zig,
  one set of calls for both machines; S2b-ii ITS CHECKS ON THE TWIN - a test root built as `test-zimrnum-fit`'s is
  (`JobKernelModules`), and its step in build.zig; S2b-iii THE PAGE ON THE GPU - build.zig's entry given the kit's
  kernels (the dense path, the loss, both optimisers, `line_flow_rows`), the pipe made in the background, batches
  steered as zimrnum_fit's, each batch's chunk into the page's copy of the field, the field source "network"; S2b-iv
  THE PANEL's NETWORK ROWS, the loss chart and its floor, the readouts (G6). build.zig, which S2b-ii and S2b-iii
  touch, is quiet since 20:03 (21:21 now). S2b-i WRITTEN (NOT BUILT): examples/zimrnum_flow/network.zig, new (244
  lines, half of them comments) - `Settings` (an extern struct, so S2c's job header carries it whole; 3 x 64 tanh,
  Adam at 3e-3, SGD's momentum, the seed); `networkSpec` (inputs [x_t, t, h], one output, 1,024 pairs a step, the
  grid rows a batch reads as `field_rows`, the quantile table's 1,025 floats as `table_floats`); `fieldChunkRows`
  (4,096 halved until `KitMlp.fits` says yes, down to one step row, 256, which fits or names its buffer; 1 to 4
  hidden layers offered); `mostStepsPerBatch` (a step dispatches 4 L + 4 kernels - the pairs one more than
  zimrnum_fit's step - and the grid's read L more, within the recording's 2,048 slots: 102 steps at 3 x 64);
  `Trainer` - `init` (a fresh network, its chunk as large as fits), `setTable` (the table in f32 at `table_offset`,
  its drawing's version kept, before a recording), `recordBatch` (the next chunk's inputs laid on the host - grid row
  g at step row g / 256, column g mod 256, h = 0 - and uploaded, then ONE RECORDING: K times [`line_flow_rows` into
  the batch's own regions, `KitMlp.recordStep`], then `recordFieldForward`; returns the chunk read), `requestLoss`.
  The pairs' seed is `latStepSeed(seed, adam_step)`, the step's number, which a training state carries
  (`TrainingState.step_count`): a network handed to the other machine draws on as it would have - what S2c's
  hand-over check compares. fmt, ast-check, zimrlint (60 rules) clean. Nothing imports it yet, so nothing compiles
  it: its first compile is S2b-ii's checks. Next: S2b-ii, the trainer's checks on the twin.
- Dec 6, 21:23 - THE NIGHT's LIMITS, relayed by Simon's coordinating session ("1, 2, 1, 2."), his choice there:
  S2b goes on tonight WRITTEN AND CHECKED ON THE CPU TWIN ONLY; EVERY GPU CHECK WAITS FOR THE MORNING, after the
  night's two four-hour runs (23:00 to about 07:00) - S2a-iii's `zig build vk-host-test -Dtest-filter="rows kernel"`
  and S2b's runs of the page on the GPU; no big build before 22:10, light ones after (RAM is tight: the night's trainer
  takes up to 4.5 GB). S2b-ii's twin check compiles the engine with no host and the kit, in Debug, as
  `test-zimrnum-fit` does - not a small compile: for the morning if RAM is short. build.zig: committed in ccdfb2ba
  with the night's flow_player and flow-pack lines (S1 and S2a with it - only network.zig is uncommitted now);
  zimrnum_flow's own lines only. S2b-ii waits for Simon's go here.
- Dec 6, 22:57 - Simon, here: "You can continue working on the program provided you dont disrupt too much the
  current training run" - S2b-ii and on, written tonight with light checks; the 22:45 window for a heavy compile had
  passed by the time it was written, so S2b-ii's first compile and run are the morning's. S2b-ii WRITTEN (NOT BUILT):
  network.zig gains `fieldGap` (the grid against the exact tables, density-weighted RMS, as counting's gap - the
  page's readout at S2b-iv) and a public `input_count`. examples/zimrnum_flow/network_tests.zig, new: (1) "each batch
  reads the grid's next chunk, and the chunks cover the grid once" - batches of no steps, each row's (x, t) inverted
  back to its cell, every cell read exactly once, h = 0, the round starting again at chunk 0; (2) "learning the
  Gaussian, its field nears c(t) x and its loss the floor, pi / 2" - 2 x 16 tanh, Adam at 1e-2, 32 batches of 16
  steps on the Gaussian preset: the field's density-weighted gap to the closed form v = (t s^2 - (1 - t)) x /
  ((1 - t)^2 + t^2 s^2) (s^2 the mixture's own variance, a little under 1) under a quarter of the untrained network's
  and under 0.2 (PROVISIONAL - the first run sets it); the last 16 batches' mean loss within 0.06 (three standard
  errors: a batch's loss scatters by 0.07) of pi / 2 + gap^2 - FOUND WHILE WRITING IT: for N(0, 1) to N(0, 1) the
  floor is exactly pi / 2, since E v^2 = integral of (2t - 1)^2 / ((1 - t)^2 + t^2) dt = 2 - pi / 2, and the loss's
  excess over it is the field's error squared, E (u - y)^2 = E Var(y | x_t) + E (u - v)^2; and `fieldGap` from the
  exact tables within 2e-3 of the closed form's gap. Their answers come from outside the trainer: the cells by
  inverting the inputs, the field and the floor in closed form. build.zig, zimrnum_flow's own lines only: the step
  `test-zimrnum-flow-network` after `test-zimrnum-flow`, built as `test-zimrnum-fit` is (`JobKernelModules`, Debug,
  the quick tier - one more Debug compile of the engine in `zig build test`, as test-zimrnum-fit's is). fmt,
  ast-check, zimrlint (60 rules) clean on the three files. FOR THE MORNING: `zig build test-zimrnum-flow-network`;
  then the learned gap's bar set from that run (its value printed by forcing the bar to 0 once).
- Dec 6, 23:05 - S2b-iii and S2b-iv WRITTEN (NOT BUILT), on Simon's "continue working", light checks only.
  S2b-iii, THE PAGE TRAINS THE NETWORK ON THE GPU: build.zig's zimrnum_flow entry gets `.compute_kernels` - zn_mlp,
  `wants_robot`, nine entries: zimrnum_fit's dense path, loss and optimisers, and `line_flow_rows` (its own lines
  only; nothing else of build.zig moved since ccdfb2ba). network.zig gains `eulerFieldFromGrid` (step k reads the
  grid's step row k (64 / K), as counting's field does; Euler alone until S3). The page: `gpu_kernel_names` and their
  embedded translations; the pipe made in the background in `initState` (`initGpuInBackground`; none, and no
  network, where the device makes none); `FieldSource.network`; `Batch` (its chunk, its two readbacks, steps, time);
  `trainTheNetwork` each frame after counting - `collectBatch` (the chunk straight into `network_grid`, the loss
  beside it), the trainer made once the pipelines are, `submitBatch` (the quantile table re-put when the drawing's
  version moved, the fall's pairing, then `recordBatch` and the two requests) - always under way, as counting is;
  `steerStepsPerBatch` (zimrnum_fit's: halved on a late frame or a slow return, grown natively while frames stay
  under 12.5 ms, in a browser while a batch comes back within two frames, capped by `mostStepsPerBatch`); the
  network's field remade every frame while it is the source, its gap to the exact field read with the landings
  (`network.fieldGap`), the background's density the exact one (a network learns no density); the panel's "network
  (learned)" offered once every chunk has landed, a status line under it (kernels being made, no GPU, step and loss,
  or the error that stopped it); jumps stay the exact field's. S2b-iv, THE NETWORK's SECTION (a collapsing header,
  open): Train / Pause, "Start afresh" (made once no batch is in flight: trainer released, grid emptied, steps, chart
  and batch steering reset); hidden layers (1-4), width (4-256), relu / tanh, Adam / SGD - any change a fresh network,
  if `fieldChunkRows` says the kit holds it, else refused by the buffer's name; the rate on a log10 slider and SGD's
  momentum, taken up before each batch (`Trainer.takeLiveSettings`); the readout - "loss L, its floor F" (pairs at
  random: the exact tables' floor once every row is fresh; sorted: 0), steps a second and a batch's steps - and the
  loss chart (zimrnum_fit's: a log axis, a point per kept batch, the stride doubling when the 1,024 points are full)
  with the floor's line across it (none when sorted: 0 is off a log axis). The guide's flow matching paragraph now
  names the network. fmt, ast-check, zimrlint (60 rules) clean; every State field set in `initState` (checked by
  script). S2b WRITTEN WHOLE. FOR THE MORNING, in order: (1) `zig build test-zimrnum-flow-network` (S2b-ii; set its
  bar); (2) `zig build run-zimrnum-flow -Dmode=release`, natively (S2b-iii/iv: the network trains, its loss falls
  to the floor, "network (learned)" offered, the bins fill under it - G6), then in a browser (`zig build
  zimrnum-flow -Dplatform=web -Dmode=release`); (3) `zig build vk-host-test -Dtest-filter="rows kernel"` (S2a-iii).
  Next after them: S2c, the CPU's job and the toggle.
- Dec 8, 08:35 - Simon: "Yes, run them" - the morning's checks, run here (no training run up; two orphaned `node`
  processes spinning on c2js's `float_format_u128` case since Dec 6, 17:41, their builds gone - not stopped: Simon's
  call). (1) `zig build test-zimrnum-flow-network`: COMPILED AND PASSED ON ITS FIRST BUILD (11 s, Debug, Zig's own
  backend; 21 s of tests). The learning check's numbers, printed once by a temporary line (gone): the untrained
  field's gap 0.781, the learned 0.129 - a sixth; the last 16 batches' loss 1.5876 against pi / 2 + 0.129^2 = 1.5876,
  agreeing to 6e-5 by luck - the batches ran 1.41 to 1.72, a scatter of 0.08 against the 0.07 worked out; the page's
  readout from the exact tables 0.1290 against the closed form's 0.1295. THREE CHANGES: the learned gap's bar 0.2 ->
  0.16 (the first run's 0.129 and a quarter; the twin is seeded, every run the same); the grid's check also asserts
  each row's place - inverted from its inputs - is where the page puts its velocity (`collectBatch`: the chunk's
  start plus the row), since a trainer laying a chunk's rows in another order still covers every cell once and
  passed the old check (renamed "... row by row in the grid's order, once a round"); and the learning check moved to
  the slow tier, as 4.11 has it - 13 s of the twin in Debug is past a quick test's second (test plan, 9c): build.zig
  makes two steps of the one file, each filtered to its check by name - `test-zimrnum-flow-network` (the grid's,
  0.27 s, quick) and `test-zimrnum-flow-learning` (`test-everything`). SEEN TO FAIL, each by its own line: the
  chunk's rows laid one column off (the new place line, "expected 0, found 1" - the cover-once count alone passed
  it); the pairs drawn sorted where the fall asks for random (the share bar: 0.837 - a field learned from the wrong
  pairs keeps most of its untrained gap); the same pairs drawn at every step (the learned gap's bar: 0.172 against
  0.16 - the old 0.2 passed it; with the bar at 0.2 for one run, the loss line fails instead: 1.503 against
  pi / 2 + 0.172^2 = 1.600, the network memorising its one batch); the readout without its density weights (the
  readout line: 0.510 against 0.129) - a first try of that one did not compile (an unused capture) and counted for
  nothing. `zig build lint-check` green.
  (2) THE PAGE. `zig build zimrnum-flow -Dmode=release` (natively): green, 233 steps, a minute. The windowed run is
  Simon's (G1's frames, G6's "within ten seconds" - only his screen times them); here it ran headless on the RTX
  5060 (`zig build zimrnum-flow-headless -Dmode=release -Dscript=<file>`, two scripts of 3,600 frames, pictures in
  zig-out/headless/zimrnum_flow/): validation 0 errors, 0 warnings both times. The network trains from the first
  frames ("step 119, loss 1.940" at frame 120); "network (learned)" offered once the chunks are in, and chosen by a
  click - the dots fall through its field into bins that fill the two bumps, its gap to the exact field 0.144 at
  step 1197 and 0.108 at step 3592; the network's section whole (shape, tanh, Adam, the rate at 1e-2.523 = 0.003,
  momentum greyed under Adam), "loss 1.832, its floor 1.907", the chart's loss falling onto the floor in its first
  few hundred steps. Training is deterministic: step 3592 read loss 2.096 in both runs, whichever field the fall
  read. Headless, a batch stays at one step (196 steps a second): the script's clock makes every frame 16.7 ms, over
  `quick_frame_ms`, so the native steering never grows it - a windowed frame is the real one. NOTED: a batch's loss
  scatters by about 0.08, so the readout can read under its floor (1.832 against 1.907) while the tooltip says no
  field gets under it - the readout and the chart show one batch's loss. `zig build zimrnum-flow -Dplatform=web
  -Dmode=release`: green, 359 steps; the wasm 1.5 -> 2.4 MB (the nine kernels' WGSL embedded), the single-file page
  4.8 MB. Served from zig-out/web (`.claude/launch.json`, git-ignored: the dev server on 8080) and opened in the
  desktop app's browser pane (Chromium, WebGPU): "preparing the GPU's kernels 8/9", then training - all nine
  kernels' WGSL compiled by the browser - "network (learned)" chosen, its gap 0.257 at step 293, the bins taking the
  drawing's shape; no error from the page in the console. The pane was a background page (the session open in no
  window), so its speed says nothing.
  (3) `zig build vk-host-test "-Dtest-filter=rows kernel"` (S2a-iii): passed, 6.2 s - on the RTX 5060 the rows
  kernel lays the rows its twin lays within 9.02e-7 at random and 8.94e-7 sorted, against the bar's 1e-5. S2b
  BUILT AND CHECKED (G6 on the page: its loss to its floor and its gap falling, seen; its "within ten seconds" timed
  only in Simon's window, as G1's frames). Next: S2c, the CPU's job and the toggle - on Simon's go.
- Dec 8, 19:18 - REVISION 1 PROPOSED, on Simon's ask: the papers' picture - noise at t = 1 on the right, the drawing
  at t = 0 on the left growing leftward - and the velocity curves of his explainer ("Improved Mean Flows explained").
  READ: the explainer whole - its toy (three Gaussians, the closed-form velocity, RK4 paths), Figures 1-4, 7 and 10;
  the page's drawing (`pageLayout`, `drawFall`, `drawFallBackground`, `drawExactPaths`, `drawPairs`, `drawBins`,
  `drawWithThePointer`, the plots' ranges in `initState`); exact.zig's `computeRow`; falling.zig's sampler
  (`advance`, the Euler and jump fields); the rows kernel (zn_mlp.zig, `line_flow_rows`); plot_ui's custom ticks
  (`x_tick_values`, plot_ui.zig:401). FOUND: the flip is a relabelling - t = 1 - t_kit, v = -v_kit, row j at
  t = 1 - j / 64 - so every table keeps its densities and cumulatives, every step moves a dot where it moved, and
  every number the page shows stays: the convention can move into the page's code at no risk to a number, the
  checks proving it (D14). The kit stays in its own time: S3's mean flow kernels jump forward in it (D9). WROTE
  section 8 (D13-D15, the picture, stages R1-R3 before S2c, what is left out) and D13-D15 in section 6's table; D3
  and V2 marked revised; the journal renumbered 9. The loss readout's average (this morning's finding) folded into
  R2. D15 asked: which velocity curves - the probe (Figures 1 and 2), the sampler's paths (Figure 3), or both.
- Dec 8, 21:10 - D15 ANSWERED, Simon: "Both". WROTE into section 8: (c) chosen, and how the two share the board
  (Claude's) - two boxes in "Behind the dots", the probe ticked at the start and the sampler's paths not (at 64
  steps they lie on the exact paths and hide them); the sampler's paths from the exact paths' 21 noise ranks, in the
  ranks' colours under the dots, taking the dots' own step (one function of particles.zig, `advance` calling it too);
  the probe at t = 1, x = 0.5 by default - on the two bumps (target.zig: 0.3 at -1.8, 0.7 at 1.5, mean 0.51) its
  tangent lands almost flat in the gap and its chord in the upper bump. R3 split in two turns: R3a the probe (about
  150 lines), R3b the sampler's paths (about 30), each with its checks; section 6's D15 marked Simon's. D13-D15
  listed back for Simon's agreement. Nothing implemented.
- Dec 8, 21:45 - REVISION 1 AGREED (Simon: "Agree. Proceed") and R1 THE CONVENTION WRITTEN: the page's files in the
  papers' convention. exact.zig - `rowTime` 1 - j / 64 (row 0 the noise, row 64 the data, the rows' order kept),
  `pathSpread` sqrt(t^2 + ((1 - t) sigma_d)^2), `computeRow`'s bracket c_t (z - (1 - t) mu_a) - mu_a with
  c_t = (t - (1 - t) sigma_d^2) / S_t^2, the sorted lines z_t = e - (1 - t) v with v = e - T(e). falling.zig -
  `StepField.stepEnd`, z - v / K, the one place a step is taken (`launch` and `advance` call it, and R3b's paths
  will); a particle's time 1 - progress; the jump field (z - landing) K. counting.zig - z_t = (1 - t) x + t e and
  S += share (e - x). network.zig, THE DOOR - `kitTime` (1 - t, laid in the grid's inputs) and `collectChunk` (a
  chunk collected and negated: the page's velocity e - x); the page and the checks collect through it. The page -
  `fallHeight` (y = t - 1: the picture unchanged until R2), the velocity's colour warm where v < 0 (a step down the
  board moves right there), the time ticks relabelled 1 at the top, the words' letters (e, x, z_t) and times;
  target.zig's three doc lines; this plan's section 1 in the papers' convention (1.6 stays in the kit's). Every
  velocity is the old one's exact negative - the same products, a - b = -(b - a), 1 - (1 - j / 64) = j / 64 exactly
  - so the tables' densities and cumulatives are bit for bit as before, every step lands where it did and the
  network sees the inputs it saw. CHECKED: `zig build lint-check test-zimrnum-flow test-zimrnum-flow-network
  test-zimrnum-flow-learning`, 23 of 23, the checks in the papers' form (the noise's row at t = 1 with v = z - E[x];
  the Gaussian's path (1 - t) mu + sigma_t e, sigma_t^2 = t^2 + (1 - t)^2 s^2; the floor's integrand
  1 + s^2 - (t - (1 - t) s^2)^2 / sigma_t^2; RK4 from t = 1 down to 0; the sorted field (1 - s) e - mu); the learning
  check's gaps, printed once and the print taken out: 0.7806 untrained, 0.1295 learned - S2b's 0.781 and 0.129. SEEN
  TO FAIL: the step's sign put back, z + v / K - "one Euler step of the exact field lands every particle on E[x]"
  and "one exact jump lands every particle on the transport map" failed, 19 of 21. The page headless on the RTX 5060
  under validation, S2b's two scripts (captures r1_*.png): 0 errors, 0 warnings both runs; the board as S2b's, the
  time read 1 at the top; the network's field chosen, "network vs exact: 0.1189" at step 3599 (S2b's 0.1084 at step
  3592), "its floor 1.907" as S2b's. Not frame for frame: the exact rows are refreshed within a time budget and the
  network's steps counted as their readbacks land, so the dots and the step at a frame vary from session to session
  (3590 and 3599 tonight, 3592 twice this morning). `zig build lint-check zimrnum-flow -Dplatform=web -Dmode=release`:
  green, the wasm 2.4 MB as before (a first try stopped at lint on src/robot.zig, another writer's two lines, gone a
  minute later; the page's eight files lint clean alone). Next: R2, the picture - on Simon's go.
- Dec 8, 22:15 - Simon: "Continue" - R2's go. R2 split in two turns (section 8's stages): R2a THE BOARD TURNED, then
  R2b the code's words and the loss readout's average. R2a WRITTEN (zimrnum_flow.zig alone): ONE PLOT for the board,
  `drawBoardPlot` - time across, z up; its time range set each frame from the strips (`boardStrips`: the drawing's a
  fifth of the board, a quarter on a phone, the noise's a tenth, the middle one unit of time); ticks 0 to 1 between
  the strips, "your drawing" and "the noise" as text overlays at the strips' feet. THE DRAWING's STRIP: its curve a
  series at (-height / tallest x the strip's width, z), the landings' bars reaching left from t = 0
  (`drawLandingBars`), both through `boardRectangle`. THE NOISE's STRIP (`drawNoiseStrip`): N(0, 1) a bar a bin in
  its ranks' colours, the peak 85% of the strip, bars under a pixel left out (the tails drew a hairline along t = 1).
  THE POINTER (`drawWithThePointer`): a press takes the role of the place it starts in to its release - in the strip
  it draws (the pointer's height the place, its reach left of t = 0 the density); elsewhere nothing yet (R3a's
  probe). The background's cells, the exact paths, the pairs and the dots turned (time the plot's x); the velocity's
  colour warm where v > 0, the paths rising to the right, its legend "v > 0: paths rise", "v < 0: paths sink". The
  words the page shows of the picture: the guide's first two paragraphs, the board's label, the drawing's hint, the
  velocity's tooltip. Gone: the bins' plot and `fall_share`, `fallHeight`. CHECKED: `zig build lint-check
  zimrnum-flow -Dmode=release` green; headless on the RTX 5060 under validation, 0 errors, 0 warnings in four runs
  (r2a_*.png): the dots start in the noise's strip at frame 120 and land in the drawing's bars by 600; a press
  between t = 0 and 1 dragged across the board left the drawing as it was; a stroke in the strip drew - the curve
  took its new stretch, the exact paths and the landings followed within frames; the velocity's colours read warm
  above the top bump and in the lower middle, where the paths rise to the right, cool between. The web build: first
  stopped by src/robot.zig, another writer's edit in progress at 22:11 (an unused constant at 9836, a long line at
  17436), green a minute later once they had finished. THE PHONE, in the browser pane at 375 x 812: the board on top,
  the drawing's strip a quarter of it, the noise's strip and the ticks as on the screen; the long axis label was cut
  at both ends, so a phone gets "time t - drag in the left strip to draw" - seen to fit. The pane was hidden, so its
  page ran as a background page and its dots never started there: the dots on a phone are Simon's to see. R2a's
  native run again after the label: 0 errors, 0 warnings. Next: R2b, the code's words and the loss readout - on
  Simon's go.
- Dec 9, 17:40 - Simon: "Go on with R2b". R2b WRITTEN. THE CODE's WORDS: falling.zig moved to particles.zig (a plain
  move: git sees falling.zig deleted and particles.zig new until Simon stages it); `Fall` is `Cloud` - the dots on
  the board, the guide's own word ("the cloud narrows and widens") - `fall_seconds` `crossing_seconds`,
  `falls_behind_to_skip` `crossings_behind_to_skip`, `fall_has_started` `cloud_has_started`, `runTheFall`
  `runTheCloud`, `guide_the_fall` `guide_the_dots`, tests.zig's `fallTwice` `crossTwice`; every doc and string that
  said fall or down says what the turned board shows (across, back in time, crossings, landings, "the dots go
  straight across until it fills again"). Left: "carried up or down by a velocity field" - z's up and down on the
  turned board, the picture's own. THE LOSS READOUT AVERAGED: a ring of the last 16 batches' losses (`keepLoss`,
  `averageLoss`, emptied with a fresh network); both readouts show their mean, the chart each batch's, and the
  tooltip says why. CHECKED: `zig build lint-check test-zimrnum-flow test-zimrnum-flow-network zimrnum-flow
  -Dmode=release` green; headless on the RTX 5060 under validation, 0 errors, 0 warnings, the network's field chosen:
  "loss 1.910, its floor 1.907" at step 3598, its gap 0.1153 - against floor + gap^2 = 1.920 within the mean's
  scatter of 0.02, where one batch's read anywhere from 1.766 to 2.096 (Dec 8). The web build's wasm compiled
  (17:38); its lint gate first stopped on build.zig's lines 11078-11081, another writer's comment being edited at
  17:38:06 (today's day plan works in a loop beside this page), and a retry at 17:38:38 was green. R2 DONE: R2a and
  R2b written and checked. Next: R3a, the probe - on Simon's go.
- Dec 9, 18:00 - GO RELAYED: session "1, 2, 1, 2." (the day plan's, which Simon put this session under) passed on
  Simon's "Continue working as much as possible until 22h. You can also continue working on the flow visualization by
  telling the other chat to continue": go on stage after stage without waiting, stop clean by 21:45 (a 30-hour
  training run takes the laptop at 22:00: no builds after 21:45), keep to this page's files, no commit. Taken as his
  go for R3a and R3b, the agreed plan's next stages. A slip on the way: a global `zig build lint-fix` also regenerated
  five code folds of robot-mocap-tutorial.html (the other session's sources had moved); told that session; this page's
  files are formatted alone from now on (`zig fmt` and zimrlint `--fix` on examples/zimrnum_flow).
  R3a THE PROBE WRITTEN. exact.zig: `answerAt` - the exact answer at one point, `computeRow`'s column body moved out
  (the tables bit for bit: the same arithmetic per column); `PairsThrough` and `pairsThrough` - the posterior of x
  given z_t = z atom by atom, each atom's share (its weight times its path's density at z) and its posterior mean
  x_a = mu_a + (1 - t) sigma_d^2 (z - (1 - t) mu_a) / S_t^2, the noise end (z - (1 - t) x) / t, the shares' average
  slope, the quantile data end; `Tables.landingOfRank` (transportMap reads it). The page: `PressRole` (draws, moves
  the probe, nothing - one press, one role, to its release); the probe's state (t = 1, z = 0.5 at the start, shown);
  `readTheProbe` - the rank and the exact velocity from the pairing's tables straight between the rows around t
  (`tablesAnswerAt`), v of the field the dots read the same way (`sourceVelocityAt`, the last step row standing alone
  on the last stretch, as for the dots), the landing of its rank and u = (z - landing) / t; `drawProbe` - 13 violet
  pairs at the posterior's quantiles (none apart under the sorted pairing: the path is the pair), the white path, the
  pink chord to the landing, the green tangent to t = 0 over it, the jump's marker ringing the step's; lines cut to
  the board's places (`drawBoardLine`); "the probe" box in "Behind the dots" and its readout under it; the guide's
  what-to-try names the probe. CHECKED: `zig build lint-check test-zimrnum-flow zimrnum-flow -Dmode=release` and the
  web build green; 24 of 24 checks, three new - the pairs' average slope against `answerAt`'s velocity within 1e-9 at
  30 points from t = 1 to 1/64, in the bumps, the gap and past the mass (the posterior's means against the
  regression's brackets: one quantity, two roads); at t = 1 the pairs' quantile data ends at the drawing's quantiles
  within 0.03, and rising with the share; a probe's chord landing where RK4 carries its point back from rows 0, 16
  and 32 within 1e-3. SEEN TO FAIL: the posterior gain on t instead of 1 - t - the pairs' check failed, 23 of 24.
  Headless on the RTX 5060 under validation, 0 errors, 0 warnings (r3a_*.png): at the start the explainer's opening
  picture - the green tangent flat into the gap at the mean, the pink chord up into the upper bump along the white
  path, the violet pairs fanning to both bumps; dragged to t = 0.48, z = 0.80 the readout says v -1.463 (exact
  -1.463), u -1.485, and the chord's slope from the picture, (0.80 - 1.51) / 0.48, agrees.
- Dec 9, 18:05 - R3b THE SAMPLER's PATHS WRITTEN. particles.zig: `samplerPath` - from a start at t = 1, the vertices
  the dots' own steps (`StepField.stepEnd`) reach, vertex k at t = 1 - k / K. The page: "the sampler's paths" box in
  "Behind the dots", not ticked at the start; `drawSamplerPaths` - from the exact paths' 21 ranks on the noise, thin,
  in the ranks' colours, under the dots; the guide's what-to-try says to tick it with the steps at 1. CHECKED: lint,
  26 of 26 checks, the native and the web builds green; two new checks - one Euler step runs every path from its
  start at t = 1 straight to the drawing's mean at t = 0 (within 1e-9 of the atoms' own mean), and under four jumps
  every vertex sits on the exact path of its rank, at its step's time (the Gaussian, within 2e-3). SEEN TO FAIL: the
  vertices' times one step late - both new checks failed, 24 of 26. Headless under validation, 0 errors, 0 warnings
  (r3b_*.png): at 1 Euler step the 21 paths run straight from their ranks to one point, the mean in the gap, while
  the grey exact paths curve into the bumps - the explainer's Figure 3; under jumps at 1 step each is the chord from
  its rank to its exact path's end. (A script's click needs a frame between its release and the next move: a release
  read after the move lands outside the button, and the first jumps click was lost that way.) REVISION 1 DONE: R1,
  R2a, R2b, R3a, R3b. Next: S2c, the CPU's job and the toggle.
- Dec 9, 18:10 - S2c LOOKED AT, NOT STARTED. Its first lines are build.zig's: zimrnum_flow's entry needs
  `.job_kernels = true` (the job's kernel wasm, as zimrnum_fit's entry has it), and the job's checks a test step of
  their own (zimrnum_fit's `test-zimrnum-fit` is the shape). Today another session ("Zimr test and build commands")
  edits build.zig in the same checkout, and the relayed instruction keeps this page to its own files: S2c waits for
  build.zig to be free, or for Simon to say otherwise - and nothing of it is written, so nothing is half done. The
  closing gate at 18:06: `zig build lint-check test-zimrnum-flow test-zimrnum-flow-network test-zimrnum-flow-learning`
  green, the native and the web builds green at 18:05. Section 4 now opens with a note that the board has turned.
- Dec 9, 19:15 - S2c's FIRST HALF, THE JOB, WRITTEN on the parent session's go (relayed: build.zig's other editor idle
  since 17:44, the two lines allowed - build.zig read again right before the edit, zimrnum_flow's own lines alone).
  kernels.zig (new): `trainSteps` - zimrnum_fit's job around the flow's own trainer on a `.cpu` pipe: its header the
  steps, the panel's `Settings` whole, a fresh start or the steps taken, the pairing, the chunk to read; its payload
  the state (unless fresh) and the quantile table's knots in f32; its result a head (steps taken, parameter count, the
  chunk and its rows, the loss), the state and the chunk's velocities through network.zig's door (`collectChunk`:
  the page's e - x); `registry` (`.lent_to_one_job`; its room the kit's largest state and `most_chunk_rows`, now pub).
  build.zig: zimrnum_flow's entry `.job_kernels = true` (its kernel wasm), and `test-zimrnum-flow-job` beside the
  network's two steps, from the same `JobKernelModules`. kernels_tests.zig (new): the job against the trainer run
  straight on the twin, bit for bit (steps taken, parameters, chunk, rows, loss, state, velocities), and one job of
  four steps against four chained jobs of one - each check over Adam/tanh at random and SGD/relu sorted, the twin's
  buffers poisoned with NaN before every run, copies compared. CHECKED: lint, `test-zimrnum-flow-job` 2 of 2 (510 ms),
  `test-zimrnum-flow` 26, `test-zimrnum-flow-network`, the native page; the web build green with the kernel wasm
  inlined (index.html 312 to 596 KB, so it imports nothing). SEEN TO FAIL: the steps taken dropped from the state
  put back (step count 0) - the chained check failed, 1 of 2. STOPPED HERE, a clean point: THE SECOND HALF, S2c-ii,
  is the page's CPU machine and the toggle together - two machines need the hand-over from their first frame - about
  250 lines: the page's `Machine` (cpu, gpu) and its radio; the job's buffers (payload, result, the state between
  jobs, `kernels.most_state_floats`); `submitJob` (the header from the settings, the steps taken, the pairing and the
  next chunk; the payload the state and the knots; `registry.submit`, or run here without workers) and its collection
  (the head checked, the state kept, the chunk into `network_grid` at its place, the loss through `keepLoss`);
  `steerStepsPerJob` (about two frames a job); `switchMachines` (CPU to GPU once the job in flight has landed: the GPU
  trainer takes the page's state with `putState`; GPU to CPU once the batch has landed: `requestState` for the next
  job; nothing submitted while a switch is pending); the page starting on the CPU and offering the GPU once its
  pipelines are made. Its checks: G9 - the loss chart shows no jump at a flip (the same kernels, the same sums); a
  headless run flipping both ways. Next: S2c-ii - on Simon's go (or the parent session's, as today).
- Dec 9, 19:35 - S2c-ii, THE PAGE's CPU MACHINE AND THE TOGGLE, WRITTEN on the parent session's go (relayed, 19:16:
  "keep going on S2c's second half, in steps that each end green"), in two steps, each built and run before the next.
  STEP 1, THE CPU MACHINE (zimrnum_flow.zig): `Machine` (cpu, gpu); the state - the machine and the one the panel
  wants, the job (`jobs.Job`), its steps and its time, the CPU's network between jobs (`cpu_state`, room for
  `kernels.most_state_floats`; its parameter count, none for a fresh start; its steps taken; its next chunk), the
  job's payload and result owned once (`registry.max_input`, `max_output`), a buffer for a job's error name, and
  `field_chunk_rows` (the rows the last chunk to land had: `networkFieldIsWhole` no longer needs the GPU's trainer).
  `submitJob` (the header from the panel's settings, the steps taken, the dots' pairing and the next chunk; the
  payload the state, unless fresh, and the knots in f32), `collectJob` (polled every frame; a failure's own name kept),
  `takeJobResult` (the head checked against the page's room; the state kept, the chunk into `network_grid` at its
  place, the loss through `keepLoss`, the chart, the speed), `steerStepsPerJob` (zimrnum_fit's: about two frames, at
  most 4,096 steps - a CPU pipe records nothing, so no submission bounds it); `releaseTheNetwork` empties the CPU's
  network too; `trainTheNetwork` collects both machines' work, then - nothing in flight - a fresh start, a switch,
  the next job or batch (`submitToTheGpu`: the GPU's old path). The panel: the machine's radio in the network section
  (`drawMachine`: the GPU offered once its pipelines are made, where the network trains, a switch waiting), the status
  line names the machine, the readout "N a batch" or "N a job". THE PAGE STARTS ON THE CPU, as 4.10's panel has it.
  CHECKED: lint, the native page; headless (s2c2_cpu_2400.png), the network trained on the CPU from the first frame,
  in jobs on a thread: 343 steps, 23 steps a second at one step a job, the loss 2.000 against its floor 1.907.
  STEP 2, THE HAND-OVER (G9): `takeTheGpu` (once the job has landed and the GPU is ready: the trainer made if there is
  none, `putState` with the CPU's state and steps taken, the GPU reading on from the CPU's next chunk; before any job
  has landed, a fresh start, as the CPU's would be), `takeTheCpu` (once the batch has landed: `requestState`, collected
  over frames into the CPU's state, the steps taken and the next chunk the GPU's), `switchMachines` (a toggle turned
  back gives a pending request up), nothing submitted while a switch is pending, `releaseTheNetwork` giving a pending
  request up first; the loss chart coloured by machine (zimrnum_fit's: a line each, the point before a flip on both),
  its legend in one row along the top so that the newest points stay in view. CHECKED headless, flipping CPU, GPU,
  CPU (s2c2_flip_*.png): step 194 on the CPU at loss 2.076 (the mean of the last 16); 60 frames after the flip, step
  251 on the GPU at 2.039; step 851 at 1.894 (129 steps a second); 60 frames after the flip back, step 863 on the CPU
  at 1.947; step 1,002 at 1.950 - the chart orange, violet, orange at one level, no jump at either flip (G9).
  SEEN TO FAIL: both hand-overs mutated into fresh starts (the GPU without `putState`, the CPU's parameter count 0),
  the same script (s2c2_mut_*.png) - the chart's line spikes to the untrained loss at each flip, and 60 frames after
  the flip back the CPU reads 2.647 where the hand-over read 1.947. Restored, checked by grep. THE CLOSING GATE, 19:34,
  green: lint, `test-zimrnum-flow`, `test-zimrnum-flow-network`, `test-zimrnum-flow-learning`, `test-zimrnum-flow-job`,
  the native page, the flip run again on the restored code (60 frames after the flip, step 257 on the GPU at 2.029;
  at the end, step 1,004 on the CPU at 1.937; validation 0 errors) and the web build (the page's wasm 2,394,720 to
  2,409,471 bytes; index.html, which carries the worker's kernel, unchanged). In the browser pane the page trains on
  the CPU "in a Web Worker, in jobs" and flips both ways: step 112 on the CPU at 2.060, 131 on the GPU at 2.065, 192
  on the CPU at 2.086 (the pane hidden, its frames throttled to about one a second). Left for later: the CPU's chunks
  smaller than the GPU's (4.8 - each job reads a 4,096-row chunk besides its step, so the twin trains at one step a
  job); G10, a breakpoint in a kernel on the job's thread under LLDB, Simon's to try. Next: S3, the mean flow - on
  Simon's go.
- Dec 9, 20:45 - SIMON: "Yes, S3 next" (to "go on with S3, the mean flow, once the laptop is free after the 30-hour
  run, or hold?"). S3 starts once that run has freed the laptop; nothing of it is written tonight, and no file of the
  kit is touched - the run, from 22:00, is built from this tree. READ AGAINST TODAY's CODE and written into section 5
  (S3 AS IT STANDS): Track K has built the robot's tangent since 4.9 (`KitSkipNetwork.tangent`; a layer along a
  direction is `dense_fwd_tiled` with `dense_along_direction`; `gelu_tangent`, `norm_tangent`), so S3a needs one
  new kernel, `act_tangent` for relu and tanh, besides `flow_time_column`, `line_flow_rows`' jump rows and
  `recordOptimizerStep` made public; the page's tangent over `KitMlp`'s layers is the page's own (network.zig).
  S3b's first question written down for when it starts - the rows' times: S2's uniform t or `meanFlowRow`'s
  logit-normal (proposed: the jump rows the latter, the flow rows S2's, so a share of 0 is S2 bit for bit). The gate
  written into the stage. Next: S3a-i, on the free laptop.
- Dec 9, 21:05 - D16, SIMON: "Add R8 to S3" (to "add R8, the steps-against-error chart, to S3?", after his question
  what remains and whether to work more on the mean flow - answered: S3 is that work, with 1.6's prediction its
  sharpest test, and R8 the strongest of section 7's mean flow extras). R8 becomes S3c: W1 against K = 1 to 64 for
  Euler on the exact v, Euler on the network's v and jumps on the network's mean flow, measured deterministically
  from 512 noise quantiles through each field - written into section 5 with its checks (K = 1 against the drawing's
  mean absolute deviation in closed form; the exact jumps at the grid's resolution). Revised: G5, R8 in section 3,
  S3's stage line and S3 AS IT STANDS, D16 in section 6, section 7's list. Nothing written in code: S3 starts once
  the 30-hour run has freed the laptop; S3c's flow matching lines need neither S3a nor S3b, so it may go first.
- Dec 19 - REVISION 2 WRITTEN (section 9), on Simon's ask after a discussion of the page ("Look at the flowmatching
  visualization example. I think the plan still has items to do, for improved mean flow visualisation and other
  things. Investigate, discuss how to make this demo better"; then "Yes, write it up as Revision 2, and take the
  decision. Make it complete and understandable. The goal is to get the best improved mean flow algo visualisation
  possible. I am also considering having a x1 prediction mode, like what we are doing with dynaflow+"). READ FOR IT:
  this plan whole; the page's code by its functions (`drawPanel`, `drawMap`, `drawSampler`, `drawLossChart`,
  `drawReadouts`), network.zig's head and `Settings`, exact.zig's `answerAt`, `Tables`' jumps and the pure files'
  declarations; the Dec 9 screenshots (r3a_start, r3b_euler_1, r2b_net_3600, r2a_velocity, s2c2_flip_5_cpu); the
  kit's iMF as built (robotgpu_plan_v7.md's KM, 1068-1160, and B690 to B693); DynaFlow+'s x-prediction
  (dynaflow_plan.md:111, `zn.xPredictionStep`); Simon's explainer "Improved Mean Flows explained" whole (its Figures 1
  to 13, its toy's numbers); pMF's definition of its denoised field, x = z - t u, confirmed against its arXiv page
  (2601.22158). The kit's mean flow kernels found where 4.9 and S3 AS IT STANDS cite them (`mean_flow_boundary`,
  `mean_flow_tangent_rows`, `mean_flow_gradient`, `line_flow_rows`, `recordOptimizerStep` still private). Nothing
  built or run: the thirteenth night's run held the laptop until about 8:35, and the numeric-conversion session's
  uncommitted edits sit in this page's files and in zn_mlp.zig and kit_mlp.zig - which is why U1 to U4 come first,
  and why U5 waits for the kit's quiet moment. Next: U1, on Simon's go.
- Dec 19, 09:30 - U1 WRITTEN AND CHECKED (Simon: "Proceed"; the conversion session told first, and its renames kept in
  this page's files). particles.zig: S3c's MEASURE - `measure_start_count` (512), `noiseQuantile` (Phi^-1 by
  bisection), `measureStarts`, `distanceAfterSteps` (the starts carried through a `StepField`'s K steps by the dots'
  own step, sorted, then 4.7's W1). zimrnum_flow.zig: THE LEARNING CHART in place of the loss chart -
  `NetworkMeasures`, `measureTheNetwork` (the field's gap and W1 at the sampler's K, Euler through the network's grid),
  `recordChartPoint` (once the field is whole and the exact rows fresh; zimrnum_fit's stride), `markSwitch`,
  `startTheChartAfresh` (the run before kept faint; each run's seconds from its own start), `drawLearningChart` (orange
  gap, sky W1, grey run before, violet switches; no legend inside - wherever it sat it covered a line - the readout's
  coloured numbers name the lines); the loss a number. THE RESULT AREA - `Layout.results_position`, `resultsHeight`,
  `drawResults`, `drawResultNumbers`, `atNumberColumn`, `drawResultsWindow`: a window of its own above the panel when
  wide, the panel's first rows on a phone. Not a child window: the ui's touch-pan lives in a window's begin and a
  child would not scroll under a finger; and the ui's group keeps no indent, so the numbers' column is placed by the
  cursor. THE SMOOTH BACKGROUND - `backgroundEdgeRow` (the t = 0 row the exact answer's own, the last step row's for
  the counts and the network), `drawBackgroundCells` by `addRectFilledMultiColor`. THE CPU's CHUNK -
  `network.cpu_chunk_rows` (one step row), `Trainer.init`'s `most_rows`, the job's trainer on it; the page counts the
  grid's rows landed (`grid_rows_landed`, either machine's chunks), and the hand-over maps the next chunk through its
  first grid row. THE START's HAND-OVER - `start_hand_over_is_due`, `takeTheGpuOnceReady`; a click on either machine
  stops it. FOUND AND FIXED: natively the GPU's batch never grew past one step - zimrnum_fit's native rule grows it
  only while every frame is under 12.5 ms, and a 60 Hz display's are 16.7 ms apart (the Dec 8 note blamed the
  script's clock; a window is the same). `steerStepsPerBatch` now grows on the batch's return within two frames on
  every platform; a late frame still halves it.
  CHECKED: lint on the page's seven files (each alone, `-Dlint-files`; no tree-wide lint-fix); `test-zimrnum-flow`,
  `-network`, `-learning`, `-job`: 29 of 29, two new - the measure at one Euler step against the drawing's mean
  absolute deviation from the atoms' closed form (two bumps, 4e-3: the gap's leap of 3.3 over one rank's cell; the
  Gaussian against s sqrt(2 / pi), 1e-3) and under four exact jumps under 4e-3. SEEN TO FAIL: the measure carrying one
  step fewer - 0 of 2. The job checks with the CPU's one-row chunk, bit for bit. The native page; headless on the RTX
  5060 under validation, 0 errors, 0 warnings (u1_*.png): the GPU taken by itself at the start, 635 steps a second at
  32 a batch (Dec 9: 152 to 196 at one); kept on the CPU by a click, 39 to 49 steps a second at 2 a job (22 at one);
  after a fresh start the run before faint under the new one; on the GPU the field's gap 0.096 and W1 at 64 steps
  0.027 (the exact field's dots 0.023, true samples 0.025); the velocity background smooth. The web build green
  (`zbuild zimrnum-flow -Dplatform=web -Dmode=release`); in the browser pane it loads, no console message, but the
  pane was hidden (this session in no window) and its frames did not run: the live web look is Simon's.
  Next: U2, R8 and the cumulative gap.
- Dec 19, 09:40 - U2 WRITTEN AND CHECKED. particles.zig: `Readout.cumulative_gaps` and `cumulativeGap` (F_landed -
  F_drawn at given places, a walk over the sorted landings), `step_choice_count`, `exactDistancesOverSteps` (R8 for
  the exact field - the field from the pairing's tables, the drawing from the independent ones, whose t = 0 row is the
  drawing's own; the sorted pairing's is made from lines). zimrnum_flow.zig: `LearnedSource`,
  `learnedDistancesOverSteps`, `refreshR8` (twice a second once the exact rows are fresh; its cost on the workings
  line), `drawR8` under the sampler (log W1 against K on a log2 axis: exact white on top, the counts green, the
  network orange once its field is whole; the sampler's K a grey line; the line's names in colour above it, no legend
  inside), `drawCumulativeGap` under the map in the result area (its height grows by the plot; the map's share 0.45).
  MEASURED ONCE (two bumps, the exact field, Dec 19): Euler's W1 at K = 1 .. 64 is 1.387, 0.523, 0.241, 0.121, 0.061,
  0.032, 0.017 - halved by each doubling past the first, as a first-order method's; the exact jumps' 0.0069 at most.
  CHECKED: lint on the page's files; `test-zimrnum-flow` and its siblings, 34 of 34, two new - R8 on the exact field
  (from K = 2 each K's W1 within [0.4, 0.6] of the one before; every exact jump's under 1e-2) and the cumulative gap of
  the drawing's quantiles moved up by d = 0.05 (never above one landing's share; its area d within 2e-3: W1 by a
  second road). SEEN TO FAIL: the gap's sign turned (1 of 1 failed), R8 ignoring the jump choice (1 of 1 failed).
  Headless under validation, 0 errors, 0 warnings (u2_r8.png): the counts' line lies on the exact one; the network's
  falls with it to K = 8, then levels at about 0.04 - the learned field's own error, which more steps cannot remove;
  the cumulative gap of the exact field's landings within the ring's scatter of zero. The native and web builds green.
  Next: U3, the probe grown on the exact field.
- Dec 19, 09:50 - U3's FIRST HALF, THE EXACT CHORD, WRITTEN AND CHECKED; then PAUSED at Simon's word ("put the code in a
  stable state and take a break"). exact.zig: `placeOfRank` (F_t^-1 by bisection on the closed form, any time),
  `pathPlace` (Z_(t->r)), `averageVelocity` (u, and v at the boundary), `labelSpread` (sd(e - x | z) from the atoms'
  posterior, 1.11), `ChordAnswer` and `chordAnswer` (v, Z, u, the foot x_hat = z - t u, du/dt along the path by
  difference quotients that never read before r or past 1 - `rateInTime`, central or one-sided second order - the
  JVP's two legs d_t u and d_z u, the stretch A, the label's spread), `rowLandings` (a row's landings on another in
  one walk, for the backgrounds). target.zig: `drawThreeBumps`, `threeBumps` (the explainer's toy, D31). CHECKED, five
  new: u against RK4 on the closed-form v (1e-4) and the chord shrinking to the tangent (1e-3); the rectangle's area
  against the trapezoid of v along the path (1e-4), the identity v = u + (t - r) du/dt (1e-3) and the two legs adding
  to du/dt; the foot at r = t against the pairs' posterior mean (1e-9) and the stretch against dZ/dz (1e-4); the three
  bumps against the explainer's own numbers - its closed form and RK4 run in node from its script (scratchpad
  explainer_numbers.js): at (t, r, z) = (1, 0, 0.55) v 0.594, u -0.698, (t - r) du/dt 1.292, and two more - within
  5e-3; `rowLandings` against `quantileOfRow` at every column (1e-12). FOUND: every failure of the first run lay on
  rank 0.3, the path that divides the two bumps (the left one holds 0.3): it lands in the gap, its stretch in the
  thousands - the checks keep off it, and the probe there will show it as it is. The first area check bisected 2,000
  places for each of 60 probes - minutes in Debug - so the checks take 12 probes and 200 places: 13 s with the
  compile. SEEN TO FAIL: the chord's landing taken at t instead of r - 2 of 4 failed (a first mutation did not compile
  and counted for nothing). The gate at the pause: lint on the page's nine files clean; `zbuild --complete
  test-zimrnum-flow test-zimrnum-flow-network test-zimrnum-flow-learning test-zimrnum-flow-job zimrnum-flow
  -Dmode=release` 246 of 246 steps, 35 of 35 tests; the web build green. The page itself is U2's: nothing of U3 is on
  it yet. NEXT, when work resumes: U3's second half, the page - the r handle and its press role, the chord's foot,
  the strip (the area, the sliver), the legs, the three backgrounds and the combo for them, the three bumps' button,
  the probe's readout cached on (t, z, r, the drawing's version); then U4.
- Dec 19, 10:22 - U3 DONE: THE PROBE GROWN, ON THE PAGE (Simon: "ok lets continue here"; the two other sessions asked
  first to stage only their own paths - the robot session's commit 6c3dad60 had taken U1, U2 and U3's first half in
  with its own work, green as it happened). zimrnum_flow.zig: P1 - `probe_landing_time` (r, 0 at the start),
  `ChordKey`, `keepTheChordFresh` (the chord's answer worked out again only when the point, r, the drawing or the
  pairing changes - about twenty bisections), `straightChord` (the sorted pairing's: the path is its own chord),
  `PressRole.moves_chord_end` and `chordEndPixel` (a press within 16 px of the handle drags r along the path,
  snapped to 64ths; checked before the drawing's strip - at r = 0 the handle sits on t = 0, and the first try
  painted a stroke into the drawing instead), `drawChordEndButtons` (one jump, half way, the boundary - r = t
  exactly); P1b - `drawDashedBoardLine`, `drawFootDiamond`; P4 - `drawDerivativeLegs`; the readout
  (`drawProbeReadout`): v against the exact, u and where it lands, the foot x-hat, du/dt = d_t u + v d_z u, the
  identity's two sides, the stretch - for sorted pairs, that the path is straight. P2 and P3 - THE STRIP under the
  board (`drawStrip`, `pathVelocities`, `pathVelocityAt`, `StripFrame`, `fillStripRectangle`, `strokeStripLine`,
  `areaUnderPath`, `drawSliver`, `drawStripWords`): drawn in the board's own pixels across - not a second plot,
  whose axis margin would not line up - v along the probe's path, the area r..t, the chord's rectangle, the sliver's
  three terms when "the identity" is ticked (the top strip at least 4 px tall: du is small beside u). 9.6 - THE
  BACKGROUNDS' LIST (`Background` grows to six, `background_names`, a combo): `flowColor`, `chordEndRow`,
  `chordRowColors` (the chord back to r's nearest row from every cell, by `exact.rowLandings`, r clamped to the cell's
  time), `edgeRowColors`. The three bumps' button. A REFINEMENT OF D20: the probe's r is exact wherever it stands -
  dragged it snaps to 64ths, "the boundary" puts it at t exactly - and the backgrounds read r's nearest row.
  CHECKED: lint on the page's nine files; the four check steps and the native page, 246 of 246 steps; the web build
  green; headless under validation, 0 errors, 0 warnings (u3_*.png): the handle dragged to r = 0.406 - the chord
  ends on the white path, the foot's diamond at x-hat 1.269, u + (t - r) du/dt = -0.010 = v; the probe at (0.70,
  0.75): the strip's area r..t -0.312 = (t - r) u, the identity -0.729 = v, the sliver's three strips; where it
  lands at r = 0 - the board split at the dividing path, the colours of each bump's ranks - and at the boundary,
  the denoiser's blur toward the mean's colour near the noise; the stretch at r = 0 squeezed nearly everywhere, a
  plum line along the dividing path. NOTED for later: at t = 1 with r = t the legs' line reads 0 = 0 + v d_z u (no
  difference quotient has room there; the chord has no length); the prolongation's dashes are faint beside the
  path; the dots cover the chord's backgrounds where the mass is - a box to hide the dots would let them show.
  Next: U4, the two wires at the probe.
- Dec 19, 10:32 - U4 DONE: THE TWO WIRES, ON THE EXACT FIELD. zimrnum_flow.zig: `shows_wires`, `drawTwoWires` - for the
  probe's 13 pairs (the posterior's quantiles, the violet lines) each one's error under iMF, v - (e - x), and under
  MeanFlow, [u + (t - r) d_t u] - A (e - x) with A = 1 - (t - r) d_z u; the two spreads in the readout and the errors
  as dots on two rows ("iMF", "MF"); the box beside "the identity", for pairs at random. tests.zig, two new: the
  label's spread, by the posterior, integrated with `lossFloor`'s own quadrature to the label's second moment
  1 + E x^2 (2e-3: 1.7's floor by a second road); MeanFlow's errors through three points, from 10,000 pairs drawn from
  the posterior itself, averaging to zero within three standard errors (its aim is iMF's). SEEN TO FAIL: the atoms'
  own posterior variance left out of the spread (1 of 1 failed); d_z u's sign turned in `chordAnswer` (1 of 1
  failed). SEEN ON THE PAGE (u4_wires.png): at the probe's start, t = 1, z = 0.5, r = 0 - a long jump, but one that
  squeezes, A = 0.38 - iMF's errors spread 1.542, MeanFlow's 0.590: MeanFlow's training noise is the larger only where
  the jump stretches, near the path that divides the bumps (the stretch background's plum line), where A runs to the
  thousands; the explainer's Figure 7 averages over the places, and its head number is that average. The tooltip says
  so. LATER: the average over the places at the probe's (t, r) - the explainer's "MeanFlow's squared label noise is N
  times iMF's" - a sweep of `chordAnswer` over p_t's quantiles. CHECKED: lint on the page's nine files; the four check
  steps and the native page, 246 of 246 steps, 41 of 41 tests; the web build green; headless under validation, 0
  errors, 0 warnings. THE PAGE-ONLY STAGES ARE DONE (U1 to U4). Next: U5, the kit's pieces - it waits for a quiet
  moment in zn_mlp.zig and kit_mlp.zig, and is told first to the DynaFlow+ session (its device learner will need the
  same x-prediction conversions) - on Simon's word.
- Dec 19, 11:14 - U5 DONE: THE KIT's PIECES (Simon: "yes, go ahead with U5"). Told first to both sessions; the robot
  session was building the fourteenth night's trainer from these files, so the changes were written as an anchored
  patch, dry-run on scratch copies, and applied once its build (geno_trainer_n14.exe) and its six dry runs were done.
  src/gpu/zn_mlp.zig: three free Params words named - `flow_time_column` (`_p43`: 0 the chunk code's time column, as
  before; zimrnum_flow sets 1), `line_flow_target` (`_p45`: 0 the pair's velocity, 1 its data x1, DynaFlow+'s
  X1-hat) and `mean_flow_direction_source` (`_p46`: 0 the boundary pass's velocity, iMF's; 1 each jump row's own
  target, the original MeanFlow's) - the uniform's layout unchanged; `flowTimeColumn` reading the first;
  `mean_flow_tangent_rows` reading the third; `lineFlowRow` and `line_flow_rows` - in a mean flow's batch
  (`flow_mean` 1) the jump rows from `meanFlowRow`, the rows of flow matching keeping S2's uniform time (D18), each
  row's velocity also at dacts `dy_off` and its data at acts `z_off`; the target's kind. Four kernels, appended at the
  end of zn_mlp_kernels.zig's list so that no index moves: `act_tangent` (the dense layers' twin of `gelu_tangent`,
  the slope read from the kept output as `act_bwd` reads it), `landing_to_velocity`, `landing_tangent_to_velocity`,
  `landing_gradient` (1.12 in the kit's convention - DynaFlow+'s formula - the time left floored at
  `landing_time_floor`, 1/64, through `rowTimeLeft`). src/kit_mlp.zig: `recordOptimizerStep` public.
  CHECKED: lint on the five files; in src/gpu_learn_tests.zig four new checks on the twin - `act_tangent` against
  central differences of tanh, ReLU and the identity in f64 (1e-5); the line flow's rows in a mean flow's batch, the
  jump rows against `meanFlowRow`'s draws made again, the targets of both kinds, the gradients' buffer untouched
  without the mean flow; the mean flow's three kernels on the page's rows with `flow_time_column` 1 (the boundary,
  both directions' sources, the jumps given back, the gradient against the host's compound and weight); the three
  landing conversions against their f64 formula, the central difference of the converted landing along
  (v^, 1, -1), and of the loss in x_hat, one row below the floor. SEEN TO FAIL, each by its own line: the slope left
  out of `act_tangent` (13 of 15 of that filter), the jump rows drawn on the wrong side of `flow_mean_jump_rows` (0 of
  1), the time left's term dropped from the tangent's conversion (with the first), the direction's source turned (0
  of 1), the time's column one off (0 of 1) - two first tries did not compile (unused locals) and counted for
  nothing. The robot's own mean flow check unchanged with every new word 0. `test-gpu_learn_tests` unfiltered: 209
  of 213, 4 skipped, none failed. tools/vk_host_test.zig: `landingKernelsOn`, `runLandingKernelsCheck` and its test -
  on the RTX 5060 the four kernels against the twin, 2.72e-7, and the line flow's rows kernel, its path unchanged,
  9.0e-7 at random, 8.9e-7 sorted. The page builds natively and for the web; the build's tree-wide lint stops at two
  findings in the robot session's own files (robot_critic.zig, robot_dynaflow_trainer.zig), told to it. Next: U6,
  the mean flow learned on the page.
- Dec 19, 12:24 - U6, FIRST HALF: THE MEAN FLOW LEARNED (Simon: "yes, go ahead with U6"). network.zig: `Method`
  (flow matching | iMF) in `Settings`, with `jump_share` (iMF's 0.5) and `loss_floor_log10` (iMF's -2); the trainer's
  `recordMeanFlowStep` - 4.9's recipe on the page's rows: `line_flow_rows` in a mean flow's batch, the boundary over the
  jump rows, the network over them, the directions (v^, 1, -1), the pass over every row, `recordTangent` (S3a-ii: each
  layer's `dense_fwd_tiled` with `dense_along_direction`, then `act_tangent` at the pass's kept outputs - two regions
  in turn), `mean_flow_gradient`, the backward, `recordOptimizerStep`. The page's own regions (`MeanFlowRegions`): in
  acts after the quantile table's knots, so the kit's `fits` counts them - the spread (1), the data, the directions,
  the tangent's two - and in dacts the caller's own: src/kit_mlp.zig gained `Spec.caller_dacts_floats` (default 0,
  every offset as before; told to the robot session first) and `KitMlp.caller_dacts_offset`. A step's rows are drawn
  under the steps taken before it, as flow matching's (`recordPairs`, then the kit counts the step) - found by the
  share-0 check below, which failed with the count taken first. THE FIELD's LINES (`fieldLine`): the grid's 64 at
  h = 0, then under a mean flow the jumps' block - step k of K from the kit's k / K jumping 1/K, K's lines from the
  block's line K - 1, 127 lines and one spare - 192 in all, so every chunk tiles them (12 chunks of 4,096 on the GPU,
  192 of one line on the CPU); `jumpFieldFromLines` feeds the sampler's K jumps from them. THE LOSS under a mean flow
  (`LossRequest`): each row's error V - (x - e), written by `mean_flow_gradient` into the caller's dacts, read back and
  squared on the host - the loss unweighted, 4 KB a batch, no new kernel. ITS FLOOR (1.11): exact.zig's
  `lossFloorOverTimes` - each row's floor weighted by the rows' time law (`network.rowTimeWeights`: flow matching's
  uniform, the jump rows' start the earlier of two logit-normal draws, 2 f (1 - F)) - shown while c >= 100, where the
  weight all but stops varying; under a smaller c the readout says the loss is weighted and has no floor. A REFINEMENT
  OF 9.7, Claude's: the jump share and c are LIVE, taken up before each batch (`takeLiveSettings`) - the network
  means u(z, t, h) under either - and only the method starts the network afresh, with its paper's share and c.
  THE PAGE: the network section's "flow matching | iMF" and, under iMF, the share and log10 c sliders and the rows
  that jump; the sampler's jumps offered for a mean flow's network ("each step: the network's average velocity over
  it"); the learning chart's one-jump line (rose) and number - W1 of the 512 quantile starts in one jump through
  u(z, 0, 1) - the run before's kept faint; R8's "its jumps" line. The GPU pipe's kernel list (`gpu_kernel_names`, and
  build.zig's entries) gained the four kernels - the headless run stopped at "kernel 'mean_flow_boundary' is not
  registered with this pipe", which the twin's checks cannot see.
  CHECKS (network_tests.zig; the quick step now runs every "zimrnum_flow network: ..." check, the slow step every
  "zimrnum_flow network learning: ..."): the field's lines counted out by nested loops, read once a round, and the
  sampler's K jumps reading K's lines; a share of 0 laying flow matching's rows and targets to the bit (D18); ONE STEP
  of iMF at a rate of 0 against the network's own forward (`KitMlp.forward`): each jump row's direction (v^, 1, -1)
  with v^ the forward at h = 0 (1e-6), every row's error V - (x - e) with u' the CENTRAL DIFFERENCE of the forward
  along the direction (2e-3), the gradient at the output from that error (1e-5), the loss the errors' mean square;
  the rows' time law against 200,000 draws of the earlier of two logit-normals (3e-3). kernels_tests.zig: two mean
  flow cases (tanh and Adam, relu and SGD with sorted pairs; a quarter jumping, c 0.1, reading a jumps' line) in the
  job-against-trainer and the chained checks, bit for bit, every buffer NaN-poisoned - and now every number a job
  sends back must be finite, since two runs alike prove nothing of a poison read by both. SEEN TO FAIL, each its own
  test's line: the activation's slope left out of the tangent; the boundary's zeros put on the field's rows; the
  spread never uploaded (the finiteness); the later draw's law, 2 f F; the tangent replaced by u (the learning check:
  3.77 against a bar of 0.2). One mutation (the boundary dispatched over 0 rows) crashed instead of failing - counted
  for nothing, replaced.
  THE LEARNING CHECK, and what it found. On the Gaussian preset the one jump says nothing: N(0, 1) onto N(0, 0.98) has
  T(z) = z all but exactly, so an untrained network already sits near it (0.26 untrained, 0.30 "learned"). On the two
  bumps at c = 0.01 the field at h = 0 stays near 0.82 from the exact one and the one jump wanders (0.28 at 512
  steps, back above 1 by 2,048) - 1.6's lean, measured: the weight's Cauchy estimator settles toward the posterior's
  mode. At c = 10^4 the field reaches 0.25 to 0.33 but the loss spikes (13 at 1,024 steps at a rate of 1e-2; 5.1 at
  3e-3) - the bootstrapped target through u' swings where the map is steep, at the separatrix: what iMF's weight
  calms. So the check trains on N(1, 0.5^2), drawn in the check: one mode, a smooth map T(z) = 1 + z / 2 that moves
  every particle. iMF as the panel sets it, at the page's 3e-3: the one jump 1.34 -> 0.18 (512 steps), 0.13 (2,048),
  0.057 (3,072), 0.057 (4,096); the field 1.52 -> 0.13; the loss steady near 0.85. Bars: the one jump under 0.2 and
  under 0.15 of the untrained, the field under 0.25, at 3,072 steps (about a minute of the twin in Debug).
  THE HEADLESS HARNESS runs every Vulkan call through the validation layer: about 3 frames a real second, flow
  matching and iMF alike (both read "2 to 3 steps a second" there), so the GPU's speed under iMF is read live, not
  headless. Gate green: lint-check, test-zimrnum-flow, -network, -learning, -job (all passing), the page native and
  for the web; test-gpu_learn_tests unfiltered 209/213 (4 skipped) after the kit_mlp change; zimrnum_fit's checks.
  STILL U6's: the u grid at the probe's r (the network on the probe and in the strip, its chord), the network's error
  background, 1.6's lean looked at on the board (c low and high, the cumulative gap), the toggle with the share on
  (G9, headless), and the readout's v next to the exact one for the network (the probe's network half).
- Dec 19, 12:50 - U6, SECOND HALF: THE NETWORK ON THE PROBE, IN THE STRIP AND BEHIND THE DOTS. THE CHORD's LINES: a
  third block of the field (`network.fieldLine`), 64 lines - step row j jumping to the probe's r, (e - j) / 64, none
  from the end's row e on - so the field is 256 lines under a mean flow (16 chunks on the GPU, 256 one-line jobs on the
  CPU). The chord's end rides with every batch (`Batch.chord_end_row`) and job (`TrainHeader.chord_end_row`, refused
  off the grid); the page marks which end each chord line was read for (`markChordLines`), and when the probe's r moves
  to another row the next batch or job reads the chord's block first (`chordEndHasMoved`). network.zig:
  `fieldValueAt` (the field read at any (t, z), the velocity or u to r, straight between rows and columns) and
  `chordAt` (`NetworkChord`: v^, u to r, its landing and foot, du/dt along the network's OWN path - moved along v^,
  r held, a row each way, one-sided at t = 1 and at r - V = u + (t - r) du/dt). THE PAGE: the readout's network rows
  under the exact ones - "network: u, lands at, foot", "its V = u + (t - r) du/dt, v-hat", "the identity's residual
  V - v-hat"; on the board its chord to r dashed orange, prolonged dashed to its foot, an orange diamond there; in the
  strip its v along the exact path, dashed a row on and off, and its rectangle's top at its u, dashed. THE
  BACKGROUNDS (9.6): with the dots on a mean flow's network, u to r, where it lands and the stretch are the network's
  (`networkChordRow`; A = 1 - (t - r) du/dz across the columns, the jump's landing's identity) - the exact field's
  otherwise (`exactChordRow`, U3's arithmetic moved into a function of its own); and the seventh background, "the
  network's error": |u_network - u_exact| to min(r, t) in rose, full at 1, dimmed by sqrt(p_t / its largest) - under
  flow matching, which learns no u, the velocity's error, r at each cell's own time, and the legend says so. While the
  chord's lines are being read for a new r, "the network's u to this r: being read".
  CHECKS: the lines' check counts the chord's block out (a chord ending on row 40) - seen to fail with the jump a row
  long; the probe's reading on a made-up field, each line known (v = 0.5 + 0.1 z; u = 0.3 t + 0.2 z on the chord's
  lines; the jumps' block NaN, never to be read), straight in t and z so the reading's interpolation and du/dt =
  0.3 + 0.2 v^ are exact: v^, u, the landing, the foot, du/dt, V; past r and between the end's row and the next, v;
  across the row before the end, half of each - seen to fail with the end's own row read as a chord line (a first
  version of the check, its "after r" point far from the end, let a rule a row off pass: the boundary point was
  added), and with the path's step not moved along v^.
  SEEN ON THE PAGE (headless, two bumps, iMF at c = 0.01, the dots taking ONE jump along the network's u): 1.6's
  lean, as predicted - the one-jump W1 0.45 at about 600 steps, 0.70 at 1,100 and climbing; the landings piled on the
  upper, heavier bump, the lower bump's bars nearly empty, the cumulative gap dipping deep between the bumps, the map's
  step from bump to bump too early; the field's gap flat at 0.85. And at the probe (t = 1, z = 0.5): the network's
  v -0.98 against the exact -0.01 - at t = 1 the posterior is the drawing itself, and the weight's estimate has gone
  to the heavier bump's x = 1.5. The network's u there was already -1.00 against the exact chord's -1.045.
  1.6's LEAN LOOKED AT WITH c (headless, the same network, c raised live): at c = 0.01 after about 550 steps, the
  probe's network v-hat -1.06 (exact -0.01), its u -1.195 against the exact chord's -1.045, the identity's residual
  V - v-hat -0.35; the error background rose between the bumps and along the lower one; the field's gap 0.88. Then
  log10 c to 3.9 and about 1,100 steps more: v-hat -0.67, the field's gap 0.74, the one jump 0.36 and steady where at
  c = 0.01 it swung between 0.3 and 0.7, the loss 3.90 against its floor 1.97 (shown from c = 100) - the lean going,
  slowly, as the plan said it would once the weight is a constant. A harness note: in that run the sampler stayed on
  Euler though its script clicked "jumps" as the first long run's did (which took); the chart's one-jump line does not
  depend on the sampler, so the numbers stand - the click to look at if it comes back.
  THE HAND-OVER WITH iMF ON (G9, headless): the CPU chosen, iMF trained in jobs for 900 frames - its field whole
  once 256 one-line jobs have landed, so the chart steps on the CPU - then the GPU: the chart's violet switch line,
  the field's gap straight through it, W1 and the one jump going on from their levels. (A first try clicked "Start
  afresh": the machine's row had moved down 20 px under the CPU's status line - the harness's coordinates, not the
  page.) ON THE CPU a mean flow's field is 256 lines, four times flow matching's: its round of one-line jobs is that
  much slower - a later refinement could read only the lines in use (the grid, the sampler's K, the chord's while the
  probe or a background reads them). U6 DONE; gate green - lint-check, test-zimrnum-flow, -network (now 8 checks),
  -learning, -job, the page native and for the web.
- Dec 19, 14:38 - U7: x-PREDICTION (Simon: "Yes proceed"; the U6 standalone sent for the phone). JiT's paper read as
  1.12 asked: it clips its conversion's denominator at 0.05 by default, in training and in sampling alike
  (arXiv 2511.13720); the page keeps 1/64, the sampler's finest step, alike in both - `network.landing_time_floor`,
  re-exported from the kernel's constant. network.zig: `Output` (velocity | landing) and `LossOn` (velocities |
  landings) in `Settings` (`lossIsOnLandings`: flow matching's landing network with DynaFlow+'s loss alone - D24);
  the trainer's output fixed for the network's life. THE STEPS: DynaFlow+'s - the rows' target the data
  (`line_flow_target`) and the kit's own step on the raw landing; JiT's (`recordLandingStep`) - the forward, its
  landings read as velocities in place (`recordLandingsAsVelocities`, `landing_to_velocity`), the kit's squared error
  and its gradient, that gradient made the landings' (`recordVelocityGradientAsLandings`, `landing_gradient`), the
  backward - the output layer is linear, so its backward reads nothing the conversion wrote over (checked in
  kit_mlp's backward: a plain layer takes the arriving gradient as it is); pMF's - the mean flow step with each pass's
  landings converted where they are made, each jump row's v^ kept packed from its direction (`copy_columns` into
  `MeanFlowRegions.boundary_velocities` - the pass over every row overwrites the boundary's outputs), the tangent
  converted (`landing_tangent_to_velocity`), the gradient made the landings'. The field is converted on the machine
  before it is read back, so the page's copies hold velocities whatever the output. `mostStepsPerBatch` counts the
  conversions; the floor of DynaFlow+'s loss weighs each row's velocity floor by its t^2 (`rowTimeWeights`;
  `lossFloorOverTimes` now sums each row's own floor, for weights that do not sum to 1). The page's GPU list and
  build.zig's entries gained the four kernels (told to the asset-pipeline session first, which edits build.zig too).
  THE PAGE: "velocity out | landing out" under the method, and for flow matching's landing network "loss on
  velocities | landings" - each a fresh network; the readout names the run and the run before (`networkName`), R8's
  legend the output; "near the data" - the field's gap from t = 1/4 on (`network.fieldGapNearTheData`, P-B) - in the
  readout; at the probe, what a landing network outputs: flow matching's, x-hat where its green tangent lands, its
  denoiser; pMF's, the orange diamond, its chord's foot.
  CHECKS (quick): the two losses row by row - two networks of one seed at a rate of 0, DynaFlow+'s squared landing
  error t^2 times JiT's squared velocity error wherever t is above the floor (x_hat - x = t (u - (x - e)) on every
  pair's line), each loss its rows' mean square; JiT's gradient at every output and its field's chunk against the
  host's conversion of the network's own forward (a CPU chunk, so its rows fit a forward); pMF's step - U6's step
  check made a function of the output (`checkMeanFlowStep`): the directions, every row's error with u' the central
  difference of the converted forward, the gradient divided by the time left, the loss - a jump row whose time left
  lies within a step of the floor not differenced (the corner would sit inside the difference), at least 90% of them
  differenced. The job against the trainer, bit for bit and chained, with JiT's, DynaFlow+'s and pMF's networks, every
  number sent back finite. SEEN TO FAIL, each its own check's line: the boundary's conversion skipped, the tangent's
  conversion skipped, the copy reading the time column, JiT's gradient left a velocity's, the field left unconverted,
  the rows' target kind ignored (one more crashed on a zero-size dispatch instead: counted for nothing, replaced).
  THE LEARNING CHECK (slow): a landing network on N(1, 0.5^2), 512 steps, the field read back as landings against
  the Gaussian's denoiser in closed form, m + (1 - t) s^2 (z - (1 - t) m) / ((1 - t)^2 s^2 + t^2): untrained 1.368;
  DynaFlow+'s loss 0.060, JiT's 0.565 (0.43 at 1,024 steps, 0.25 at 2,048) - bars a quarter over each.
  P-B MEASURED (the twin, the check's small network, 2,048 steps): x-prediction does NOT help in one dimension.
  Velocity network: field gap 0.076 on N(1, 0.5^2) and 0.125 on two bumps; near the data 0.083 and 0.132; W1 at
  K = 64 0.012 and 0.054. Landing network, JiT's loss: field 0.43 and 0.64; near the data 0.56 and 0.90; W1 at 64 0.14
  and 0.18. Landing network, DynaFlow+'s loss: its denoiser as good as the velocity network's (0.060 at 512 steps
  against 0.072) but its field near the data the worst of all (1.2 on the Gaussian, 1.1 on two bumps), W1 at 64 0.12.
  Why, in the page's own terms: reading a landing as a velocity divides its error by t - up to 64 times on the last
  step row - so near the data a landing network must be 1/t times more exact than a velocity network to give the
  same field; JiT's loss pays for that by weighting those rows up (and its training is the slower for it), DynaFlow+'s
  by weighting them down (and its field near the data shows it). JiT's argument is about high dimensions, where
  noise is off the data's manifold; in 1-D nothing is.
  SEEN ON THE PAGE (headless, two bumps, flow matching with a landing out and JiT's loss, about 450 steps): the panel's
  "velocity out | landing out" and "loss on velocities | landings"; the loss 2.50 against its floor 1.91; at the
  probe (t = 1, z = 0.5) "the network outputs x-hat 1.284" - its v -0.78 where the exact is -0.01, early in its slow
  learning; R8's "network (landing out)" line flat near 0.3 from K = 1 to 64, as the measurement said. Gate green:
  lint-check (the tree's, after the asset-pipeline session's build.zig settled), test-zimrnum-flow, -network
  (12 checks), -learning, -job, the page native and for the web. U7 DONE; U8, the original MeanFlow, next.
- Dec 19, 17:30 - U8: THE ORIGINAL MEANFLOW. THE PAGE CHANGES HANDS: Simon, Dec 19 - "take over the flow
  visualisation work in your branch" - so from here the page is Bob's (the agent named so), in the branch `zimr_bob`,
  worktree `C:\dev\zimr_bob` (claude.md, "ON SIMON'S MACHINE, EVERY AGENT WORKS IN ITS OWN BRANCH"); the session that
  did U1 to U7 stopped and handed over (its notes, all folded in here). MeanFlow's paper read for its constants
  (arXiv 2505.13447): 25% of rows with r != t (its Table 1a: 61.06 FID, 63.14 at 50%); the weight
  1 / (|d|^2 + c)^p under a stop-gradient, p = 1 (Table 4), c = 10^-3 (section 4.3's example; the only value it gives);
  (t, r) both logit-normal(-0.4, 1), the larger t - iMF's law, so the rows' law (D18) serves both; the tangent
  (v, 0, 1) with v = e - x, the whole target under the stop-gradient. network.zig: `Method.original_mean_flow`,
  `Method.isAMeanFlow` where "is a mean flow" was written `== .improved_mean_flow`, and `Method.papersKnobs` - each
  mean flow's share and c, its paper's (MeanFlow's 0.25 and 10^-3), which the panel sets when the method is chosen;
  the trainer's `direction_is_the_target` - the step skips the boundary pass and its forward over the jump rows (and
  a landing network's conversion of them) and sets `mean_flow_direction_source` (U5's word), so
  `mean_flow_tangent_rows` reads each jump row's direction from its target, x - e; a landing network's kept v^ is then
  x - e, the move the tangent was taken along. `mostStepsPerBatch` counts iMF's boundary apart (1 + a forward a layer,
  and its conversion): MeanFlow's batch holds more steps. A REFINEMENT OF 9.7, Bob's: the c slider goes down to
  log10 -3 (`network.lowest_loss_floor_log10`), MeanFlow's c, where 9.7 had iMF's -2.
  THE PAGE: "MeanFlow" beside "iMF" on a line of their own under "flow matching" (the three on one line pass the
  panel's 28 characters); its name on the chart and in R8's legend ("MeanFlow", "MeanFlow, landing out"); THE LOSS ON
  THE LEARNING CHART under a mean flow - each point the readout's loss, the last 16 batches' mean, in yellow
  (`loss_color`) beside the rose one jump, the run before's faint - P-A's two lines; the readout's loss in the same
  yellow; under MeanFlow "no floor (P-A)" and a tooltip saying why (1.11: the label's scatter times the stretch A).
  CHECKS (quick; `checkMeanFlowStep` made a function of the method): MeanFlow's step at a rate of 0 - each jump row's
  direction its own x - e to the bit (the target the rows' kernel laid), `mean_flow_boundary` dispatched 0 times and
  `mean_flow_tangent_rows` once (`Pipe.dispatchesOf`; iMF's check now asserts its 1), every row's error with u' the
  central difference of the network's own forward along that direction, the gradient at the outputs, the loss - with
  a velocity out and with a landing out. The job against the trainer, bit for bit and chained, with MeanFlow's
  networks (relu and SGD at random pairs; tanh and Adam, a landing out, sorted pairs). SEEN TO FAIL, each its own
  test's line: the direction's word left 0 ("expected 2.2555065, found 0"); the boundary pass kept ("expected 0,
  found 1"); a landing network's v^ copy skipped (its error -1.63 against 0.031).
  P-A MEASURED (the twin; the check's small network, 2 x 16 tanh, at the page's 3e-3; 3,072 steps; each loss the
  mean of 16 batches' last steps since the reading before, unweighted, the page's; the one jump W1 of the page's 512
  noises - `zimrnum_flow measurement: P-A`, outside both steps' filters: `zbuild test-zimrnum-flow-learning
  "-Dtest-filter=zimrnum_flow measurement"`, 7.5 minutes). ON N(1, 0.5^2), where the stretch A < 1 everywhere, every
  method learns the one jump - W1 1.25 untrained to 0.045 (iMF), 0.056 (MeanFlow, its knobs), 0.068 (MeanFlow at
  iMF's share and c: the direction alone changed) - while the losses barely move (0.98 -> 0.80, 0.97 -> 0.78,
  0.90 -> 0.71): flat as the samples improve, for all three, and MeanFlow's the LOWER, as 1.11 has it where A < 1
  squeezes the label's scatter. ON THE TWO BUMPS, where A is large over the gap, P-A's first half shows: MeanFlow's
  loss climbs as it learns, 3.79 -> 7.15 - and at iMF's knobs, the direction alone, 4.67 -> 13.43, three times
  iMF's 2.87 -> 4.48. Its second half does not: every method's one jump falls from 1.01 to 0.21 - 0.27 within 768
  steps, then drifts back up - iMF's to 0.33, MeanFlow's to 0.53 (0.53 at iMF's knobs too). In one dimension, at
  this size, MeanFlow is the worse of the two where the map has a cliff: the noise of its direction grows with the
  long jumps it learns. SEEN ON THE PAGE (headless, 1,260 frames in 51 s - the validation layer no longer the 3
  frames a second of U6: the page's 3 x 64 network on the GPU, two bumps, 600 frames of iMF and then 600 of
  MeanFlow, each at its paper's knobs): "256 of 1024 rows jump; c 0.001"; "loss 16.717, unweighted; no floor
  (P-A)" in yellow; "this run: MeanFlow", "grey, the run before: iMF"; the chart's yellow loss climbing from about
  5 to 15 - 30 beside the run before's, from 5 to 50 - 100 (iMF at c = 0.01 on two bumps: 1.6's lean, U6), the one
  jump 0.82; no validation error. The runtime UI check's warning, also on a phone (Simon's screenshot, Dec 19: the
  panel 221 px tall for 1,572 px of content): the panel's content is over three times its window here too (1,436
  against 411 px) - the phone's pass is U10's.
  GATE: lint-check, test-zimrnum-flow, -network (10 checks), -learning (3), -job (9 cases), the page native and for
  the web. U8 DONE; U9, the jumps' triangle and the batch on the board, next.
  ALSO: `zbuild lint-fix` regenerated seven code blocks of `src/notes/tutorials/robot-mocap-tutorial.html` that
  quote zn_mlp.zig as U5 to U7 left it - stale in main since U5.
- Dec 19, 19:10 - U9 BEGUN: ITS DESIGN AND ITS GATE. U8 committed on `zimr_bob`, main fast-forwarded to it and
  pushed (fc4d652d), on Simon's "Commit. Merge, push, continue". THE TRIANGLE's CELLS: every jump from t = k/16 back
  to r = m/16, m < k - 136 cells, the one jump (0, 1) at the corner and every jump the sampler takes for K up to 16
  among them; flow matching's diagonal r = t is a line over them, its error the field's gap's. Each cell read at the
  64 places F_t^-1((i + 1/2)/64) of the pairing's tables (`exact.quantileOfRow` on row 64 - 4k), its exact u the gap
  between place i at t and place i at r over t - r: a particle keeps its rank (1.2), so the two lie on one path - one
  road; `exact.averageVelocity`, a bisection of the closed form, the other (the check). In the field after the
  chord's lines: 8,704 rows, 34 lines, rounded up to 48 so that every chunk size tiles the field - 19 chunks of 4,096
  under a mean flow, from 16. The places reach the network as the quantile table does: the trainer lays them on the
  host, the CPU's job carries them in its payload. THE BATCH ON THE BOARD: the last step's inputs read back whole
  (3,072 floats), every 16th row kept - 64, the jump rows and the flow rows in their shares: a step lays its jump
  rows first, so 9.8's "first 64" would all jump - read through the door (t = 1 - s, r = t - h) by one function the
  job and the page share. THE CONTOURS: the jump rows' density 2 g(r) g(t), g the logit-normal(-0.4, 1)'s, at the
  levels holding a quarter, a half and three quarters of them - made once, the law never changes. GATE: the exact u's
  two roads at every cell; the read-back rows' (r, t) through G - each draw's cumulative, uniform on the triangle -
  binned in 16ths and held to chi-squared at 1% (135 degrees of freedom), the flow rows' t to the uniform (15),
  every row a jump row or a flow row where a step lays it; the shown rows every 16th; the job against the trainer bit
  for bit with the triangle's places in its payload and the shown rows in its result; each seen to fail on its own
  line. Then lint-check, test-zimrnum-flow, -network, -learning, -job, the page native and for the web, a headless
  look.
- Dec 19, 19:05 - U9 PAUSED, CLEAN (Simon: "Pause as soon as the state is clean"), uncommitted in `zimr_bob`.
  DONE: network.zig - the triangle's block of the field (`triangle_steps` .. `triangle_lines`, `triangleCell` and
  `triangleCellIndex`, `TrianglePlaces` with `of`, `exactVelocity` and `startPlaces`, `triangleErrors`), the
  trainer's `fieldRowInputs` and `setTriangleStartPlaces`, the batch on the board (`shown_batch_rows`, `BatchRow`,
  `batchRowOf`, `takeShownBatchRows`, `Trainer.requestStepRows`), the jump rows' law on the page (`jumpTimeShare`,
  `jumpTimeDensity`); kernels.zig - the payload carries the triangle's places, the result the shown rows; the page -
  the places kept fresh (`keepTrianglePlacesFresh`) and each triangle line's version (`markTriangleLines`,
  `triangleIsFresh`), the step's rows asked back with every batch, the triangle under the learning chart under a mean
  flow (its cells, the contours traced once by marching squares, the diagonal, the one jump's ring, a cell's
  tooltip), "the batch" beside "the probe". CHECKS: the field's lines counted out with the triangle's block; the
  triangle - its cells both ways, its places at their ranks (2.4e-4 at worst, the bar 5e-4), u by two roads (0.0082
  at worst, every gap past 0.004 a jump of 1/16, most at the tails' ranks: the tables' resolution over the shortest
  jump - the bar 0.016); the batch's rows - the jump rows first, (G(r), G(t)) in sixteenths under chi-squared at 1%
  (135 degrees of freedom), the flow rows' t (15), the shown rows every 16th - passed at the first run; the job
  against the trainer with a triangle chunk (10 cases). SEEN TO FAIL, each its own check's line: t read without the
  flip (the jump rows' chi-squared), the shown rows' stride, the step's rows read from the targets, u's sign (5.46
  against 0.016), the triangle's rows laid from the landing's places, the job's places dropped. GREEN: lint-check,
  test-zimrnum-flow, -network (12 checks), -learning (3), -job, the page for the web and natively.
  LEFT: the headless look - the triangle filling in under iMF, the batch on the board - and its numbers here; then
  U9's commit on Simon's word. Main moved on meanwhile (62a0bec1, F2b, with the tutorial's robot hunks a lint-fix here
  regenerates - left out of this branch's commits): rebase before the fast-forward.
- Dec 19, 19:15 - U9's CODE AND CHECKS COMMITTED, rebased on main and fast-forwarded into it, on Simon's "commit,
  merge, push, then continue to improve it": the headless look and the triangle's improvement next.
- Dec 19, 22:10 - U9's HEADLESS LOOK: A BUG FOUND, THE TRIANGLE MADE LEGIBLE. The look (iMF chosen as U8's script
  chose it, 900 frames on the GPU) panicked natively at the triangle's first chunk: `markChordLines` marked every line
  from the chord's first to the chunk's end - written when the chord's block was the field's last - and the
  triangle's lines, past it, indexed its 64 out of bounds (in the web's ReleaseSmall, unchecked: a write over the
  state after it). Fixed - the chord's block ends at its own 64 lines - and in main within the hour; 3e84769f had it.
  No check reaches the page's own bookkeeping: its headless run is that check, and goes before a merge. Then the
  triangle, seen: every cell full rose - at 900 frames iMF's errors pass 1 nearly everywhere, the scale's top. Now:
  plasma on log10 of the error from 0.01 to 10 with its colorbar; the contours white over a dark edge; a cell's
  numbers on two lines under it, the one jump's until the pointer picks another cell (a tooltip by the panel's right
  edge ran off the window, and a phone has no hover). Read at 900 frames: purple, 0.03 to 0.1, along the diagonal's
  short jumps near the data, where the rows gather; orange, about 1, toward the one jump - from t = 14/16 to 0 the
  error 1.25, 0.05% of the jump rows in its square. The batch on the board: its brackets in the chord's pink, the
  flow rows' dots white; drawn alone (the exact paths and the probe off) the brackets span t from about 0.05 to 0.9,
  as the logit-normal pairs do. 0 validation errors in every run.
- Dec 19, 22:30 - U10 BEGUN (Simon: "Go"): ITS DESIGN AND ITS GATE. THE TOUR as a pure function of its stop, in a file
  of its own (`tour.zig`): nine stops in iMF's order (9.10's list), each a title, a paragraph, the explainer's figure
  it draws and its board - the probe's point and r, the background, the sampler, the field's source, the boxes, and
  at stops 8 and 9 the method and the output. The panel's choices it sets move to a file both read (`choices.zig`:
  `Background`, `FieldSource`, `Pairing`, the probe's earliest time and r's 64ths, and the rule that offers jumps -
  the exact field, or a network learning a mean flow - which the sampler's radio and the tour's check share). THE
  PANEL (D26): collapsing sections in iMF's order - what you see (the guide, the Tour at its head), your drawing, the
  field, the network, how the dots cross (R8 with it), the probe (its readout, the chord's buttons, the identity, the
  two wires), behind the dots, learning (the readout, the chart, the triangle), the workings - the long ones shut at
  the start, so that the content stays within three of its window (the runtime check's warning, Simon's phone, Dec
  19). THE GUIDE rewritten for the mean flow, shorter: the tour carries the rest. S4: the card's text, the catalog's
  row, the readme's paragraph, the launcher's flagship. GATE: every stop's board among the panel's own values (its
  probe on the board, r at or before t on the 64ths, jumps only where the panel offers them), a pure function -
  each stop's board the same twice; a headless run through all nine stops on the desktop and at a phone's 412 x 915
  (the app's window set so for the run), no 3x warning, 0 validation errors; lint-check, the four test steps, the
  page native and for the web. The phone's screenshots, Simon's (G7).
- Dec 19, 23:40 - U10 DONE BUT THE LAUNCHER. THE TOUR (`tour.zig`): nine stops - the pairs and their average (the
  explainer's Figure 2), one Euler step lands on the mean (3), one jump lands where the path does (1), the chord
  shrinks to the tangent (1, r dragged), an average is an area (4), the identity is a sliver (5), which way to
  differentiate (7 and 8), train it: iMF against MeanFlow (8), predict the landing (pMF) - each a pure function of
  its stop; the panel's choices it sets in `choices.zig` (`Background`, `FieldSource`, `Pairing`, the probe's earliest
  time, r's 64ths, and `jumpsAreOffered`, which the sampler's radio now reads too); the method's paper's knobs one
  home, `Settings.withPapersKnobs` (the panel's switch and the tour). A "Tour" button at the guide's head; a CARD at
  the panel's head while it runs - "Stop k of 9", "Next" and "End" on its first line, where a finger finds them
  whatever the paragraph's length - then the title, and on a wide page the figure and the paragraph. THE PANEL (D26):
  sections in iMF's order - what you see, your drawing, the field, the network, how the dots cross, the probe,
  behind the dots, learning (the readout, the chart and the triangle, moved out of the network's), the workings -
  ONE OPEN AT A TIME (`keepOneSectionOpen`: a section opened shuts the others), what you see at the start; a stop
  opens the section it is about (the probe's, learning's at stop 8, the network's at 9). THE GUIDE shortened to two
  paragraphs. THE PHONE (G7, from Simon's screenshot of the 3x warning): the board half the height (0.55 before), the
  panel without a title bar, the result area a section of its own ("How well they landed", shut at the start), the
  chart 100 px and the triangle 180 at most; the stop's paragraph in what you see, which a stop opens there - the
  first try, the card holding it beside the probe's section, warned at 970 px against 312. S4: the card's text (3
  stars), the catalog's row, the readme's paragraph. THE LAUNCHER, LEFT: with zimrnum_flow on its roster the
  launcher's compile refuses `src/gpu/zn_mlp.zig` for belonging to `zn_mlp` and `zn_mlp0` - `wireComputeKernels`
  mints a module per app for each compute kernel, and zimrnum_fit's and this page's both take the kit's file: the
  twin of the `kompute0` fix (claude.md), for the kernels' own modules - memoize them in the app's context by their
  source. A change of build.zig's shared wiring, beside the other sessions' work there: left for Simon's word; the
  job renamed `trainFlowSteps` meanwhile, for the merged kernel wasm, which exports jobs by name (fit's is
  `trainSteps`). CHECKS: the tour's - each stop's board twice the same, the probe on the board, r at or before t on
  the 64ths, jumps only where offered, a method with its output - seen to pass; headless, the tour's nine stops on the
  desktop and at a phone's 412 x 740 (the window set so for the run, then back), 1,617 frames each, 0 validation
  errors, no 3x warning; lint-check, test-zimrnum-flow, -network (13 checks), -learning, -job, the page for the web.
  The phone's screenshots, Simon's.
- Dec 20, 08:20 - THE LAUNCHER, U10's LAST ITEM (Simon: "Continue the plan. You are allowed to compile now").
  build.zig's `wireComputeKernels` now takes one module per compute kernel's source in a context
  (`AppContext.compute_kernel_cache`, set beside every context's shader cache), keyed by the file and by what the kernel
  imports beside the context's own - as `kompute` is one module: made fresh for each app, zimrnum_fit's and this page's
  `src/gpu/zn_mlp.zig` stood in two modules on the launcher's page, `zn_mlp` and `zn_mlp0`, and its compile refused it.
  zimrnum_flow is a flagship: the build's flagship list and the launcher's job kernels' (its job `trainFlowSteps`,
  beside fit's `trainSteps`), the launcher's roster and kernel table; its catalog row a flagship's. CHECKS: the launcher
  for the web (809 steps); `flagships-check` - every flagship headless in the launcher, this page among them, 1,516
  frames, 0 validation errors - and `platforms-check` - the launcher for the web, Windows, Linux, macOS and Android
  - 2,387 steps green. U10 DONE; the phone's screenshots are Simon's.
- Dec 20, 08:55 - P-A's DRIFT MEASURED: iMF's FLOOR c LOSES THE LONG JUMPS, THE RATE ONLY SETS THE PACE.
  `zimrnum_flow measurement: P-A's drift` (network_tests.zig, outside every step's filter: `zbuild
  test-zimrnum-flow-learning "-Dtest-filter=zimrnum_flow measurement: P-A's drift"`, 9.7 minutes): iMF on the two
  bumps, P-A's network (2 x 16 tanh) and batches; every 256 steps the loss, the one jump's W1, and the triangle's
  error (`network.triangleErrors`) over the short jumps - one or two sixteenths - and the long ones - half the board
  and more (`triangleBandError`); at a run's end, the one-sixteenth jumps along t (`printOneSixteenthJumps`). Its
  first run is P-A's iMF to the digit (the loss 2.87 -> 4.48, the one jump ending at 0.33) - the drift U8 saw - and
  every run repeats exactly.
  AT iMF's KNOBS (c = 0.01, rate 3e-3): the one jump 0.25, then 0.23 at its best (1,536 steps), then 0.30 - 0.41; the
  long jumps 0.60 -> 0.46 (768) -> 0.66 - 0.89 from 1,792; the short jumps never learn, 0.77 - 0.82 throughout - not
  a trade, the short jumps gaining what the long ones lose. At c = 1 the same and worse: the one jump 0.15 - 0.16
  (256, 768) -> 0.41 - 0.48 from 1,792, the long jumps 0.42 -> 0.74 - 0.87 from 1,280, the short jumps 0.73 -> 0.62.
  NOT THE RATE: at a third of it (1e-3, c = 0.01), for three times the steps, the drift comes three times later - the
  long jumps reach 0.72 at 5,632 steps against 1,792, the same rate x steps (5.6 and 5.4) - and ends where the faster
  run ends at the same 9.2: the one jump 0.38 against 0.33, the long jumps 0.85 against 0.72. By thirds of its 9,216
  steps, the one jump 0.28, 0.27, 0.38, the long jumps 0.51, 0.63, 0.83. A property of where the training goes, not
  of its noise.
  THE FLOOR: with plain squares (c = 10^4) at 3e-3 for 9,216 steps - three times as far - no drift: by thirds, the one
  jump 0.27, 0.20, 0.17 (0.10 at its best, 3,328 steps), the long jumps 0.41, 0.36, 0.34, the short jumps 0.44 ->
  0.22 - 0.41, mostly under 0.3. A reading's noise is about +/- 0.07, and the loss spikes now and then (4.71 at 6,400
  steps, the one jump 0.15 beside it); one seed.
  1.6's LEAN, WHERE IT SITS - the one-sixteenth jumps at each run's end, t = 1/16 to 1:
    c = 0.01, 3e-3    0.53 0.33 0.16 0.09 0.12 0.13 0.23 0.45 0.66 0.84 0.97 1.06 1.13 1.20 1.26 1.34
    c = 1, 3e-3       0.44 0.24 0.08 0.08 0.12 0.22 0.16 0.40 0.65 0.82 0.87 0.86 0.85 0.88 0.93 0.97
    plain squares     0.54 0.34 0.18 0.11 0.14 0.21 0.15 0.15 0.23 0.29 0.31 0.30 0.30 0.32 0.35 0.40
  (c = 0.01 at 1e-3 within 0.05 of its row at 3e-3.) By the data, every c alike - most likely the small network's
  resolution of the narrow bumps; by the noise, three times the error and more at iMF's c: there x - e given x_t
  spreads as the whole drawing, and the weight 1 / (|e|^2 + c) leans the estimate to the heavier bump's mode, as 1.6
  predicted. (The page's look of Dec 19, the short jumps 0.03 - 0.1 by the data, was the page's 3 x 64 network.) The
  page's own run at log10 c = 3.9 (U6's look) agrees: the one jump steady at 0.36 where at c = 0.01 it swung between
  0.3 and 0.7.
  OPEN - WHICH ROAD THE LEAN TAKES INTO THE LONG JUMPS: the jump rows' own weights (each 1 / (|e|^2 + c), the hard
  long jumps given up as the easy rows are fit), or the network's own direction and tangent (v-hat and u' from the
  leaned flow) - but P-A's MeanFlow, the data's direction at its c = 0.001, drifted too. A knob to tell them apart -
  the floor on the flow rows alone, or on the jump rows alone - is a Revision 3's to weigh (M2, M3). FOR THE ROBOT
  (1.6's last line, before KM4 judges the mean flow): on a target of low dimension with modes, iMF's c = 0.01 learns
  long jumps and then loses them as training goes on, where plain squares keep them.
- Dec 20, 10:00 - REVISION 3 PROPOSED (section 10; Simon: "Start the Revision 3 plan"). Studied: section 7 and 9.12's
  LATER list, the drift's entry above, `particles.zig`'s sampler (a step field the host walks - noise fits there),
  `target.zig`'s mixture (atoms one sample wide at the page's samples - a training set is a drawing of spikes, the
  closed form unchanged), the rows kernel `line_flow_rows` (the pairing chosen there - minibatch OT is a kernel
  change), and the kit's shortcut (zn_mlp.zig's `flowShortcutLevels`, its rows in place). Twelve candidates (10.2);
  Claude's preference T1, T2, T3 with T4 (a) (10.3); D33 to D38 open. D33 asked first.
- Dec 20 - REVISION 3's DECISIONS, Simon's, one at a time, each as Claude recommended: D33 (a) T1, T2, T3 and T4 (a);
  D34 (a) the noise g^2 = 2 eta t, gone at the data; D35 (a) jumps noiseless, eta under Euler only - the consistency
  model's stochastic jump sampler LATER; D36 (a) the training set 4 to 512 in powers of two, off by default; D37 (a)
  minibatch OT's B in powers of two to 64, ranked in the kernel; D38 (a) the floor's lesson in the "train it" stop's
  lines - and the split-floor question sent to the leader, for the robot's mean flow (the drift's entry above, its
  experiment: the floor on the flow rows alone or the jump rows alone, in `mean_flow_gradient`). The plan's two lines
  naming a "floor's stop" corrected: the tour has none. Listed back to Simon for agreement; nothing implemented.
- Dec 20 - V1 DONE: THE NOISE IN THE STEPS, ON THE EXACT FIELD (Simon: "Agree, and start V1"). particles.zig:
  `scoreFromVelocity` (10.4.1); `noisyStepEnd` (10.4.2: z - h (v - eta t s) + sqrt(2 eta t h) xi, the score at the
  step's start); the cloud's `restart` and `advance` take eta, a step at eta = 0 being `StepField.stepEnd`'s own with no
  draw (`stepFrom`); `rankCorrelation` and its `RankRoom` (10.4.3: Spearman's rho of the landings' noises and places,
  ties at their mean rank, NaN for landings collapsed onto one place, as one Euler step leaves them). choices.zig:
  `noiseIsOffered` - under Euler (D35) and, until V2, through the exact field alone. The page: "noise eta", 0 to 2, in
  how the dots cross, with a line saying what it does; "order" under the map's gap in the results; a new eta starts the
  cloud afresh; a tour stop sets eta (0 at every stop until V2's). CHECKS (tests.zig): eta = 0 lands every particle to
  the bit where `samplerPath` ends from its noise; the score from the tables' v against the mixture's closed form, worst
  3.2e-12 over 10,812 places (bar 1e-9); dots carried to t = 1/2 against p_(1/2), Kolmogorov-Smirnov 0.0114 without
  noise and 0.0124 with eta 1 (20,000 dots, bar 0.02); the cloud at K = 64, eta 1: order under 0.6 and W1 under 0.08
  (ten seeds: order at most 0.48, exactly 1 without noise; W1 at most 0.0545 without noise and 0.0687 with); the rank
  correlation on hand-built landings (1, -1, ties 2 / sqrt(5), NaN collapsed); the tour's check - noise only where
  offered. SEEN TO FAIL, each on its own lines: the score's pull of the wrong sign (halfway 0.188, 16 steps' W1 1.24,
  the cloud's 1.39), no pull at all (0.090, 0.34, 0.41).
  FOUND: NOISE CORRECTS EULER's ERROR (20,000 dots, two bumps; true draws' W1 0.0059):
      K    eta 0    eta 0.5   eta 1    eta 2
      16   0.0748   0.0406    0.0214   0.0180
      32   0.0458   0.0169    0.0160   0.0106
      64   0.0321   0.0293    0.0226   0.0138
  - the score's pull draws back what each step overshoots, as stochastic samplers are known to; a check of it at K = 16
  (W1 with eta 1 under half the ODE's). A last step without noise (the ODE's, which lands on E[x | z]) helps at K = 64
  (0.0183 and 0.0063 at eta 1 and 2) but hurts at 16 and 32 (0.0328, 0.0195 at eta 1): D34's plain step kept.
  A LESSON PAID FOR: the cloud check's first W1 bar, 0.06, was a guess, and a seed read 0.0656 - W1 on 2,000 landings of
  two bumps far apart swings by about 0.02 with the share that lands on each side of the gap (32% against the drawing's
  30%, a 2-sigma draw); a loop at 20,000 dots, and the cloud advanced frame by frame, read 0.0127 and 0.0135. The bars
  are measured now, over ten seeds. SEEN HEADLESS (540 frames at eta 1 - a default set for the run, then put back - 0
  validation errors): the colours mix in the bins and the map scatters around its line; order 0.458, map 0.300, W1
  0.0135 against true draws' 0.0232. ALSO in zimrnum_flow.zig: the probe's path 4 px over a 7 px dark edge (Simon:
  "make the white curve thicker"). GATE: lint, test-zimrnum-flow, -network, -job, the page for the web. NEXT: V2.
- Dec 20 - V2 DONE (Simon: "continue with your plan"): THE NOISE FOR EVERY SOURCE, ITS TOUR STOP, THE FLOOR's LESSON.
  `choices.noiseIsOffered(along)`: under Euler, through any field - the score read from the counts' or the network's
  own velocity, its pull as good as that field. CHECKED: through a counted field of a million pairs, the dots at
  t = 1/2 against p_(1/2), Kolmogorov-Smirnov 0.0119 without noise and 0.0123 with eta 1 - the exact field's 0.0114 and
  0.0124 (bar 0.02). The network's has no check of its own: its step is the same function of its v. THE TOUR, ten
  stops: the fourth, "Noise in the steps: the order lost" - 64 Euler steps through the exact field at eta 1, how the
  dots cross opened (on a phone, what you see, as every stop). T4 (a) in "train it"'s paragraph: "iMF's floor c = 0.01
  leans u toward the heavier bump: the one jump swings, and in a long run climbs back as the long jumps are lost - set
  log10 of c to 4 under The network and it settles" - what the page's own network showed (U6's look) and P-A's drift.
  "Ten stops" in the page, its card, the readme and the catalog (V6 rewrites them for the whole revision). SEEN
  HEADLESS (the leader's OK; 807 frames on the desktop, 687 at a phone's 412 x 740 - the window set for the run, then
  back): 0 validation errors, no 3x warning; stop 4 of 10 whole on both, order 0.4597 and W1 0.0183 against true
  draws' 0.0213 on the desktop; "train it"'s longer paragraph fits the phone. GATE: lint, test-zimrnum-flow, -network
  (the tour's ten), -job, the page for the web - 395/395 steps, 57/57 tests. NEXT: V3, the training set.
- Dec 20 - V3 DONE: THE TRAINING SET. target.zig: `training_set_sizes` (4 to 512, D36) and `trainingSet` - N seeded
  draws of the drawing through its quantile table, each snapped to its sample, kept as a drawing of spikes (each
  sample's height its draws), so its mixture holds N atoms and every closed form gives the set's own field (10.4.4).
  The page: "a training set" under your drawing - off at the start; 16 draws when on, from 4 to 512; "Another set"
  - and white ticks at its points in the drawing's strip. The field's mixture is the set's when it is on
  (`fieldMixture`, the set drawn afresh from the drawing on every change of it); a change of the set moves the
  drawing's version (`fieldDrawingHasChanged`), so the exact tables, counting's quantile table and the network's pairs
  are made again - the network trains on the set from then (its own start afresh and readouts are V4's). CHECKS: the
  same set for one seed and size, another for another seed, all N draws counted, and 512 draws against the drawing's
  cumulative by Kolmogorov-Smirnov under 0.086 (the 0.1% level) - a reference from outside the set, seen to fail with
  the draws shifted by 0.3; the set's exact field lands 99% of 20,000 dots within four atom widths of its points
  (measured 99.9%; 94.6% within two), while the drawing's field lands 59.5% there (bar 75%). A PLAN's SLIP: 10.6 asked
  for "99% within two spacings" - but each point is a Gaussian atom one sample wide, which holds only 95.4% of itself
  within two of its widths; four is the right reach. And one exact jump lands 3% of the dots between points: the jump
  field is read between columns, and a start between two columns heading for two points lands between them (64 Euler
  steps: none past 0.12). GATE: lint, test-zimrnum-flow, -network, -job, the page for the web - 395/395, 61/61.
- Dec 20 - V4 DONE: THE NETWORK ON THE SET. The page: a change of the set - on or off, its size, another set -
  starts the network afresh (`fieldDrawingHasChanged`), so that its chart is a run on the set alone; the mixture keeps
  whether it is the set's (`field_is_training_set`, kept with it as a drawing wiped to nothing keeps it), and the set's
  readouts read only then. THE READOUTS, in the results: "W1 set" (the W1 there was, against the set's t = 0 row), "W1
  drawn" (the same landings against the drawing's own t = 0 row, worked out with the set: `exact.computeRow` at t = 0)
  and "on points" (`particles.shareOnPoints`: one walk over the sorted landings and the set's points, within four atom
  widths of one) - the labels padded to one column, six lines where the drawing has four. THE CHART's LINE: "off the
  points", one less the share, white as the set's ticks - on the log chart a share near 1 sits flat at the top, while
  the share off falls as the network learns the set, as the chart's other lines fall; the run before's kept faint. THE
  TOUR's ELEVENTH STOP, "A training set: sixteen points": 16 draws, seed 1, the dots crossing the network's field -
  flow matching, 64 Euler steps - and Learning opened; the board carries the set's size and seed, so that every visit
  draws the same points, and the page takes them only where they change the field's drawing
  (`takeTourTrainingSet`); the tour's check holds the size to the panel's. "Eleven stops" in the page, the manifest,
  the readme and the catalog. A FIX TO V3's SET: a draw through the quantile table could fall in the drawing's empty
  gap - the table runs straight between its knots, and the knot interval that straddles a gap spans it: V3's own look
  showed sixteen draws of two bumps with a point at 0.07, where the drawing weighs 1.7e-7. `trainingSet` draws atoms by
  their weights now (`Mixture.atomAt`, halving over the weights below), so a draw falls only where the drawing has
  mass; its check refuses a draw on an atom weighing under 1e-6, which the old draw failed. MEASURED: the set's
  quantile table - counting's data and the network's - puts 0.3% to 0.6% of a million draws over four atom widths from
  every point (sets of 4 to 512 draws), where the set's exact field lands 0.1% there: the floor of "off the points"
  for counting and the network, said in the table's doc. CHECKS: `shareOnPoints` equal to the count of every place
  against every point, on 20,000 landings of both fields; a set switched off gives the drawing's tables back bit for
  bit (drawing, set, drawing, through the page's `refreshStalestRow`, each switch a new version) - seen to fail with a
  row's freshness blind to the version; the tour's sizes. THE MEASUREMENT AS A TEST was stopped at 15 minutes of CPU:
  its step builds in Debug, and the page's network (3 x 64) is about thirty times P-A's (2 x 16, 9.7 minutes) - the
  question was answered where the page runs instead, below.
  THE LOOK (headless, the leader's OK; 2,583 frames, 0 validation errors): the tour's eleventh stop on two bumps -
  its set of 16 (seed 1) holds 7 draws in the smaller bump, where the drawing has 30% - and the page's network (flow
  matching, 3 x 64, on the CPU's job) lands 0.88 of the dots on the points after half a minute, 0.96 after a minute,
  0.97 after two: it learns to repeat the set. W1 to the set 0.03 to 0.05; W1 to the drawing 0.48 to 0.55, where the
  set's own exact field reads 0.53 - a few draws miss the drawing's shares, a draw too many in a bump moving W1 by
  tenths across the gap, and the network keeps the set's (sets of 16 under seeds 1 to 3: 0.50 to 0.85; of 64: 0.08 to
  0.40; of 512: 0.03 to 0.06). The paragraph and "W1 drawn"'s tooltip say so.
  Two more looks (the leader's OK): the chart scrolled into view - "off the points", white, falls from 1 to 0.04 in a
  minute beside the field's gap and W1 (1,343 frames); the phone at 412 x 740 - the stop's paragraph whole under What
  you see (903 frames); 0 validation errors in each. GATE: lint, test-zimrnum-flow, -network, -job, the page for the
  web - 396/396 steps, 62/62 tests. NEXT: V5, the minibatch pairing's kernel - in src/gpu/zn_mlp.zig, after a word to
  the leader.
- Dec 20 - V5 DONE: MINIBATCH OT's PAIRS, IN THE KERNEL AND IN COUNTING. THE KERNEL (src/gpu/zn_mlp.zig, the
  leader's OK: the page's own `line_flow_rows` and four helpers beside it, no shared helper or other entry point): one
  thread per group of B rows - B rides in the page's pairing word, `line_flow_sorted`, read past its first two values
  (`lineFlowGroupSize`: 0 at random and 1 sorted, as before; 2 to 64 the group's size), so the kit's Params keep their
  layout and only their comment moved. The group's draws wait in its own rows' places - each noise at h, each share at
  the target, which no other thread touches - the shares put in order by insertion (as `running_scale_update` sorts),
  and each row, keeping its own noise, takes the drawing at the share of its noise's rank: pairs sorted within the
  group. A row keeps its noise, so a mean flow's jump rows - the batch's first - draw no lower noises than the rest.
  No private array, no barrier: the twin runs a kernel's threads one after another, and the kit indexes private arrays
  only with numbers known at compile time. B = 1 is the same operations in the same order as the kernel before -
  the pairs at random, bit for bit. THE TRAINER (network.zig): `pair_group_size` beside `pairs_are_sorted`, sent as
  the word (`pairingWord`); the job's header carries it, refused off 1 to 64. COUNTING (counting.zig):
  `minibatchPairs` - a group's noises and shares drawn a pair at a time, each put in order, paired by rank; a group of
  one is the page's pair at random, draw for draw; the page counts in groups, and its pairs on show are one a group
  at ranks spread across it (a sorted group's first pairs are its lowest). The panel's B is V6's: the page's B is 1
  until then. MEASURED: a step's pairs keep Spearman's rho = (B - 1) / (B + 1) - within a group the ranks agree, and
  the k-th of B uniforms lies at k / (B + 1) on average: 12 (E[(k / (B + 1))^2] - 1/4) - 0.29, 0.59, 0.78, 0.88,
  0.94 and 0.97 at B = 2 to 64 (the formula: 0.33, 0.60, 0.78, 0.88, 0.94, 0.97); over 16 seeds its gap RMS 0.033 at
  B = 1, 0.014 at 16, 0.007 at 64. Counting a million pairs of two bumps by B, its field's gap to the sorted
  pairing's exact field 0.85, 0.39, 0.18 and 0.089 at B = 1, 4, 16 and 64 - about 1 / sqrt(B) - where the sorted pairs
  counted leave 0.025. CHECKS: the kernel on the twin against the pairs written out from each row's own draws - B = 1
  the independent pairing bit for bit; B = 16 and 64 each group's rows sorted by noise taking the group's own shares
  in order, every share once; a step of 1,000 rows pairing its last 40 among themselves; the row past the last left
  as it was - seen to fail with the pairs handed out reversed; the step's rho against its closed form within five of
  its measured spreads - seen to fail with the groups halved; counting's group of one draw for draw, a group's pairs by
  rank, and its gap to the sorted field shrinking at every B to under 0.15 at 64 - seen to fail with the draws left
  unsorted; the job's header with groups of 16 and of 64, a mean flow's. THE KIT's (the leader's list):
  test-gpu_learn_tests (209 passed, 4 skipped), vk-host-test's kit checks (3/3) and the page's two device checks (the
  rows kernel at random 9.0e-7 and sorted 8.9e-7 from the twin - and, the leader's OK in its file
  (`runLineFlowRowsCheck`, tools/vk_host_test.zig), in groups of 64: 9.1e-7, no pair of noises ranked otherwise on the
  device), zimrnum-fit and zimrnum-flow built, zimrnum-fit's job; the WGSL corpus holds graphics shaders only.
  Doc-sync regenerated the robot course's quotes of the Params' comment and the kernels' table
  (src/notes/tutorials/robot-mocap-tutorial.html). NEXT: V6, the panel's B, its readout and the card, catalog and
  readme for Revision 3.
- Dec 20, 19:55 - V5 LANDED (60ab5c42 in main; the leader merged it and checked the merged tree: lint, doc-sync, the
  page's tests, test-gpu_learn_tests, both kit pages for the web, vk-host-test's kit and rows checks). V6's STUDY -
  ONE OPEN QUESTION BEFORE IT IS BUILT (D39 below). The panel's third pairing - minibatch OT, B from 2 to 64 - has no
  closed form, and 10.7 settles only the exact source ("offered only for independent and sorted: with B set, the
  board says so"). But the board draws the pairing's exact answer in twenty places (`pairingTables`): the exact paths
  (`drawExactPaths`), the density and the other layers behind the dots (`sourceRow`), the probe's pairs, chord and
  readout (`drawProbe`, `readTheProbe`, `drawProbeReadout`, `chordRowColors`, `pathVelocities`), the strip under the
  board (`drawStrip`), the jumps' triangle's places and lines (`keepTrianglePlacesFresh`), R8's exact curve
  (`refreshR8`), the field's gap for counting and the network (the readout and the chart's line) and the loss's floor
  (`networkLossFloor`). Under minibatch each needs an answer:
  D39 THE BOARD UNDER MINIBATCH OT - DECIDED Dec 20, (a) (Simon: "A"). (a) Every exact layer off, a dim line where
      each was - "no closed form for minibatch pairs" - and the field's gap read against the SORTED pairing's exact
      field, said so ("vs sorted"): how
      near the map the pairs come, which falls with B (counting measured it: 0.85 at B = 1 to 0.089 at 64); no loss
      floor (Claude's: honest, and the one comparison that tells minibatch OT's story); (b) the independent pairing's
      exact layers kept as a reference, labelled - the board stays full, but its paths and density are another
      flow's; (c) the sorted pairing's, the limit B tends to - straight paths the dots only approach at large B;
      (d) the counted field standing in for the closed form - the density and velocity behind the dots from the counts
      (`counting.rowDensities`, `rowVelocities`), paths integrated through them, the pairs on show as the probe's -
      the minibatch flow itself, estimated and noisy, and most code.
- Dec 20, 20:25 - V6 UNDER WAY: THE PANEL's MINIBATCH OT, AND THE BOARD UNDER IT (D39 (a)). choices.zig: `Pairing`
  gains `minibatch`, `minibatch_sizes` 2 to 64 (D37) and `pairingHasClosedForm`. The page: under The field, "pairs at
  random", "minibatch OT" and "sorted", B as a list under minibatch OT (16 to start), and a dim line that the board's
  exact layers are off; the exact source and minibatch OT never offered together (each greyed while the other is
  wanted); B taken with the pairing (`minibatch_size_index`, wanted and taken) - a change counts afresh and restarts
  the dots; the pairs' group size read from both (`pairGroupSize`) by counting and the network. D39 (a): under minibatch
  `pairingTables` gives the sorted pairs' tables, read only by the field's gap, said "vs sorted" (readout and
  tooltip); off - the exact paths, the probe and its strip and readout ("no closed form for minibatch pairs"), the
  chord's backgrounds (u to r, the landing, the stretch, the network's error; density and velocity stay, the
  source's own - the network's over the counted density), R8's exact line and its legend, the jumps' triangle, the
  loss's floor. CHECK: the tour holds the exact field to pairs with a closed form. SEEN HEADLESS (the standing OK;
  0 validation errors): counted, minibatch OT, B = 16 - exact greyed, the board without its exact layers, "counted vs
  sorted: 0.1808", the counting check's 0.18 at 16; W1 0.0134 against true draws' 0.0237. GATE: lint, test-zimrnum-
  flow, -network (15), -job, the page for the web - 396/396. LEFT FOR V6: R8's curve per run, the run before faint
  (10.7's readout); the card, the catalog's row and the readme's paragraph for all of Revision 3.
- Dec 21, 08:50 - V6 DONE: R8's RUN BEFORE, THE TEXTS, THE PHONE. Checked first on the tree merged last night (main
  dbd4f1d8): green. R8 (10.7's readout): as the pairs change - their pairing or B - the counted line and the network's
  are kept with the pairs they were measured under (`keepR8AsTheRunBefore`) and drawn faint beneath the run's own,
  named under R8's legend ("grey, the pairs before: pairs at random", `pairingName`). SEEN HEADLESS (the standing OK):
  counted at random, then minibatch OT of 16 - at one step W1 about 1 at random, about 0.35 at 16, the network's
  likewise: straighter pairs, fewer steps. The pairing's three radios one to a line, so that a phone's panel holds
  them; SEEN at 412 x 740 - the field's section whole, minibatch OT at 16, "counted vs sorted: 0.1826"; 0 validation
  errors, no 3x warning. THE TEXTS for all of Revision 3: the card (manifest.json), the catalog's row (its lines,
  12,413) and the readme's paragraph - noise in the steps, the training set the network learns to repeat, minibatch
  OT between random and sorted pairs. GATE: lint, test-zimrnum-flow, -network, -job, the page for the web, doc-gate,
  doc-sync - 404/404. REVISION 3 BUILT, V1 to V6; V6 uncommitted until Simon's word.
