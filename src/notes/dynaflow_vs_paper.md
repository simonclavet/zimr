# DynaFlow+ against the paper (Dec 20) - every difference, and whether it is justified

The paper: Kang, Lee, Dahioui, Oh, Ha, Park, "Unifying Humanoid Motion Tracking and Generation via Dynamics-Embedded
Flow Matching" (arXiv 2612.22298v1), read again whole on Dec 20 (Simon: "Study again dynaflow+ and find all
differences between our setup and theirs. Are they all justified? Improve the plan for today"). Its text has no
appendix of hyperparameters: what it does not say (network, p_drop, W, the aux weights, gamma, lambda, the learning
rate, the number of environments, the PD gains, exploration) is marked "not said". Our side is the fourteenth night's
generation recipe (`night14_gen/01_generation_own_pose`), the learner's defaults (`robot_dynaflow_learner.Options`)
and dynaflow_plan.md's decisions D1 to D13; robotgpu_plan.md v9 holds what is decided from here.

VERDICTS: JUSTIFIED (the project's goal, or measured), DECIDED (chosen on purpose, the paper's way kept as an ablation,
no evidence against it yet), SUSPECT (tonight's readings point at it), WRONG (a mistake of ours).

WHAT CAME OF IT, by Dec 24. The table below is as it was written on Dec 20, for the fourteenth night's recipe; the plan
in force is `robotgpu_plan.md` v10, and what is still open is in its 4.26 i.
  * B2, the filter: tried off on Dec 21 (N15-0): mixed, not the filter's cost. It stays.
  * B4, rounds of 1.1 s: Dec 18's short runs (read Dec 24) have rounds of 16 decisions worse and of 64 no better, in
    twice the time. They stay.
  * B5, every chunk learns: STILL OPEN, never tried the paper's way. A cheap middle way, the last three chunks left out
    of the lesson, is 4.26 i, B5.
  * B6 and B7, the value at every step: BUILT on Dec 20 (`policy_lambda`), never run: 4.26 i, B8.
  * B8, the flow times: since Dec 23 four chunks in five are drawn near 1, each with a time of its own. He makes no
    motion himself any more, the imaginer does (4.24): the question is now how he saves himself (4.26 b).
  * C2 and C3, both WRONG: mended on Dec 20, one standing pose for all and the clips pooled.

## A. The platform

| # | the paper | ours | verdict |
|---|---|---|---|
| A1 | Unitree G1, 29 hinge DoF | Geno, ball joints (standing armature) | JUSTIFIED - our robot |
| A2 | MuJoCo MJX, differentiated by autodiff | robot.zig, its exact adjoint (N4a), the CPU fleet | JUSTIFIED - the project's core (dynaflow D2) |
| A3 | physics 200 Hz, control 50 Hz (4 steps a decision) | physics 60 Hz, decisions 30 Hz (2 steps) | JUSTIFIED by compute; a chunk is 0.1 s either way. Contact fidelity at 60 Hz untested against 120 |
| A4 | BONES-SEED, 264 h (LAFAN1 held out) | one minute: dance, get-up, walk, run, mirrored | JUSTIFIED for now (A7 brings LAFAN1 whole); a prior from one minute is a narrower thing to learn |
| A5 | 2 days on one RTX PRO 6000 (MJX: thousands of envs) | 3 h on the CPU, 256 characters, 36 M decisions | JUSTIFIED by the machine - but it bounds what a night can show: likely a hundredth of their samples |

## B. The method

| # | the paper | ours | verdict |
|---|---|---|---|
| B1 | action: PD joint targets, the robot's own PD gains | D27: the pose from the ranges' middle (absolute targets) - and a stiffness a limb in the action | the pose JUSTIFIED (D27, the paper's kind); the stiffness DECIDED (our SuperTrack lineage), untested on the pose path |
| B2 | the targets applied as chosen (no filter is said) | the decision filter: a new command at 0.25, the one before at 0.75 (`filter`; the stiffness at 0.5), the policy shown the action before | SUSPECT - N4a's, for small offsets on a moving reference; on the pose path the whole motion lags through it. Tonight's order (own pose < ranges' middle < tracker) is what the lag predicts |
| B3 | chunk H = 5 at 50 Hz (0.1 s) | H = 3 at 30 Hz (0.1 s) | JUSTIFIED - the same time (dynaflow D4) |
| B4 | n = 4 chunks a rollout (20 states, 0.4 s) | 11 chunks a window (33 decisions, 1.1 s) | SUSPECT - D4 chose n = 4, "the paper's times"; the recipes took N4a's 32 decisions instead |
| B5 | only the rollout's FIRST chunk learns: the later chunks' actions detached, their costs and values backpropagated through the dynamics to the first - every trained chunk sees n chunks ahead and V | every chunk learns from the walk back to the window's end (dynaflow D6, N4a's form) - the last chunks see a few decisions and the end value | SUSPECT - with the end valued by a constant (B7), our late chunks have no foresight, which section IV-C names as what humanoids need |
| B6 | the objective: minimise the lambda-return of the cost, G_k = l_k + gamma ((1 - lambda) V_k+1 + lambda G_k+1), G_N = V_N - the value at every step | N4a's survival objective: each decision earns beta - l (beta 4.5), floored, soft terminations, the end valued (dynaflow D5) | ONE OBJECTIVE, TWO SPELLINGS, BUT FOR WHERE V ENTERS (D30, studied Dec 20): J = beta / (1 - gamma) - G, a fall priced at beta a decision ever after; ours is the lambda = 1 case, V at the window's end alone - SUSPECT, D30's (a) |
| B7 | V(s, S_ref) predicts the future COST, fit to the lambda-return | the critic predicts the survival-weighted sum of beta - l (dynaflow D8); used at the window's end only | THE SAME QUANTITY (D30's study): the critic's shortfall, 1 - V / ceiling, is G's value in ceiling units; its view is the reference a decision ahead (0.033 s) where the paper's V reads the chunk's segment (0.1 s). CORRECTED Dec 20: it learned - below the window's constant in 90% of N14-3's rounds (by 18.8 in the first 50, 1.7 in the last 400), its fit's loss halving within each round - yet the critic run lost at every equal round, its value entering at the window's end alone (B6). The paper's ablation: without the value, LAFAN1's SR 67.5% -> 17.5% |
| B8 | t ~ U(0, 1): the same supervision at every t | half the windows' t in [0.95, 1) (DF8's rung), and N4a's kernels score the tracking regime (D20) | SUSPECT for generation: a quarter of the paper's share of windows below 0.95; JUSTIFIED for G1 (passed) |
| B9 | the squared term in the state's space (base pose, joint positions, velocities), W | in the policy's features (local positions, axes, velocities, heights, up, the root target), normalised, W = 1 (dynaflow D3) | DECIDED - smooth for ball joints; the paper's is the ablation |
| B10 | l_aux: body positions, torque, foot slip, action smoothness | world positions 1, slip 0.1, the choice's rate 0.1 - no torque term | DECIDED - the torque waits for a cotangent at every physics step (dynaflow 5.5) |
| B11 | the policy trained by backpropagating through F | PODS targets from the walk, the policy regressed on them (8 steps, dynaflow D7) | DECIDED - equivalent to a step when the regression is exact |
| B12 | exploration: not said (a gradient through the dynamics needs none) | sigma 0.05 on each chunk's first choice | DECIDED - unmeasured on the pose path |
| B13 | condition: pelvis, head, hands, feet, positions and velocities 0.14 s ahead, egocentric; each masked with p_drop | the same six sites 4 decisions (0.133 s) ahead; each kept at 0.5, none given a tenth of the windows | JUSTIFIED - p_drop not said |
| B14 | window continuation; resets at termination, a clip's end or a cap; restarts by return-based adaptive sampling | the same (episodes continue across windows; SuperMimic's reset curriculum; cap 10 s) | JUSTIFIED |
| B15 | training's failure rule: not said; the judge's: base height or tilt off the reference's by 0.35 m or 60 degrees | SuperMimic's fall (0.262 m in Geno's metres, the lean) and the deviation end - the root 0.5 m from its reference's (B3) | the deviation end JUSTIFIED by measurement (+0.22 at round 432, Dec 20); WRONG in its doc, which calls 0.35 m "the paper's failure distance" - it is the paper's HEIGHT |
| B16 | deployment: tracking at t0 -> 1 in one evaluation, no dynamics model; generation from t0 = 0 in a few Euler steps on a forward model | the same: t0 = 0.99 in one step; K = 5 from t0 = 0 on a copy of the true physics (dynaflow D10) | JUSTIFIED |

## C. The measures

| # | the paper | ours | verdict |
|---|---|---|---|
| C1 | tracking: SR (failure 0.35 m / 60 degrees), MPJPE, G-MPJPE | SuperMimic's success (every whole clip completed, normalised return 0.82); MPJPE and G-MPJPE beside (DF7) | DECIDED - G1 is N4a's bar; our fall at 0.262 m is stricter, the get-up's judge stricter still (D29) |
| C2 | generation: 1,000 rollouts of 20 s from THE SAME standing pose, with and without a 3 m/s pelvis push at 4 s; 1 to 5 Euler steps | B4b: 50 a clip from standing frames spread across each clip, 20 s, the push at 4 s; 1 and 5 steps | WRONG - spread starts put the clip's own frames into the generated poses: coverage 0.25 to 0.83 with every rollout fallen (Dec 20) |
| C3 | coverage and density on 100,000 poses each, the generated against the WHOLE dataset; 12 body positions in the heading frame | per clip, against that clip's poses; the same 12 bodies, the heading frame | WRONG as built - pool the clips, as the paper pools BONES-SEED |
| C4 | the fall in generation: not said beyond tracking's | B4b: SuperMimic's fall against the standing frame the rollout began from (the reference held) | JUSTIFIED - a free generation follows no clip |

## What the night of Dec 19 says about the suspects

Tracking in the pose path learns (N14-2: 0.846 on the starts at round 2,592) but six times slower than the tracker;
generation from noise does not stay up (0 of 200 rollouts, 20 s, from standing, the fall against standing, on both
generation runs' last policies); best of N adds nothing (0 of the fallen starts got up at N = 1, 8 or 32 but the
get-up's single start). The suspects, cheapest first: B2 (a switch), B8 (a switch), B4 (a recipe number), B5 (the
labels of the last chunks), B6 and B7 (the objective's form - the largest piece).
