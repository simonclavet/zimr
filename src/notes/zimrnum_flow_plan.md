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


## 9. Journal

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
