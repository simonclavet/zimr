//! robot_track_gradient - THE SIMULATOR's GRADIENT AS A TEACHER, ON THE CPU's FLEET (`nablamimic_plan.md`, N4a).
//!
//! NablaMimic's update with the simulator the CPU's. One update, in the order it happens:
//!
//!     the window      every character takes `Options.decisions` decisions in lockstep, each kept as the fleet steps
//!                     (`robot_track.StepRecording`): its physics steps' starts and aims, and at its end SuperMimic's
//!                     tracking and soft termination with their gradients. An episode that ends restarts as always;
//!                     the window goes on with the new one
//!     the objective   of each stretch of a character's decisions inside one episode (a PIECE): the tracking after
//!                     each decision, discounted from the piece's first, counted as far as the character lived to
//!                     earn it, and a constant value for a character still alive at the piece's end - SuperMimic's
//!                     equation 1 (`rbt.survivalOver`)
//!     the backward    each piece walked back through its decisions by the simulator's own adjoint
//!                     (`robot_track.Fleet.windowBackward`), on the fleet's threads: the objective's exact gradient in
//!                     each choice the policy made
//!     the clip        NablaPO's per-sample clip: at each decision, a choice's gradient past `clip_ratio` times the
//!                     median norm of that decision's choices is brought back onto it (`clipRowsToMedian`)
//!     the targets     PODS's, taken from the policy alone: the action the policy gave before its exploration,
//!                     moved a small step up the gradient measured at its choice (`Window.makeTargets`) - what the
//!                     policy is then regressed onto, by the resident learner's label step
//!
//! The gradient is the OPEN LOOP's: how a choice would change the policy's later choices is not followed. That is
//! PODS's own form - the actions improved as they were taken, the policy fit to them afterwards - and it needs no
//! backward of the policy or of its observation.
//!
//! THE EXPLORATION IS WHERE THE GRADIENT IS MEASURED, NEVER WHAT THE POLICY IS FIT TO. A choice is the policy's own
//! action plus its exploration (`Choice`). The window is rolled on the choices, so the gradients are measured where
//! the characters went; a target is taken from the policy alone, so that the policy fit to its targets moves by the
//! step and by nothing else. Taken from the choice, a target holds the exploration too, and a regression fits
//! whatever its labels hold: at the learner's spread of 0.1 a number the exploration is ten times the step, and the
//! first hour's labels' loss stood at the exploration's variance from its first round to its last (Dec 9, 7.8e-4;
//! the step's part of it 0.7%).
//!
//! Nothing here touches a device: the window is rolled, walked back and turned into targets on the CPU. The device's
//! adjoint (N3) replaces the rolling and the walk; the clip and the targets stay as they are written here.

const std = @import("std");
const zm = @import("zm");
const rbt = @import("robot");
const track = @import("robot_track.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const _f32 = zm._f32;
const _f64 = zm._f64;
const nan = zm.nan;
const inf = zm.inf;
const pow = zm.pow;
const isFinite = zm.isFinite;
const floatMax = zm.floatMax;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const sortSlice = std.mem.sort;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;

/// THE TEACHER's SETTINGS (this file's head).
pub const Options = struct {
    /// A window's decisions, each character's.
    decisions: u32 = 16,
    /// The objective's discount a decision (the resident learner's `policy_discount`).
    discount: f32 = 0.983,
    /// NablaPO's per-sample clip (`clipRowsToMedian`): how many times its decision's median norm a choice's gradient
    /// may be.
    clip_ratio: f32 = 3.0,
    /// PODS's step (`Window.makeTargets`): the root mean square, over the window's choices, of how far a target lies
    /// from the policy's own action, in the raw action's units. NablaMimic's 0.03 rad is the G1's, 29 joints at a
    /// radian a unit; Geno's action has 75 numbers at 0.6 rad a unit, so the same change a joint is
    /// 0.03 x sqrt(75 / 29) / 0.6 = 0.08.
    target_step: f32 = 0.08,
    /// Whether the objective counts survival (SuperMimic's equation 1): each decision's tracking weighted by how far
    /// the character lived to earn it, and a character alive at a piece's end credited the window's mean tracking for
    /// ever after (`Window.aliveValue`) - what a fall loses. Off, the objective is the discounted tracking alone, as
    /// the gradient probe measured it (N2).
    counts_survival: bool = true,
    /// THE REWARD's TWO PENALTIES IN THE OBJECTIVE (robotgpu_plan.md v8, D16): SuperMimic's reward charges the action's
    /// rate and the joints' excess past their soft limits, and N4a's objective had neither - so nothing in its gradient
    /// opposed a chattering action, and under pushes the twelfth night's 16 hours turned jittery after 9.
    /// `action_rate_weight`: the rate's weight in each decision's tracking (SuperMimic's -0.1 where a learner turns it
    /// on), its value added as a decision is kept (`keepEnds`), its slope after the walk back
    /// (`addActionRateGradients`); 0, no rate. `counts_joint_limit`: the joint-limit penalty in the tracking the fleet
    /// measures (`track.StepRecording.counts_joint_limit`), its slope through the walk back like the tracking's.
    action_rate_weight: f32 = 0,
    counts_joint_limit: bool = false,
    /// WHAT HIS JOINTS' WORK AND TORQUE COST (robotgpu_plan.md, 4.34): what a unit of each of a decision's two sums
    /// (`track.Fleet.effort_sums`) adds to its tracking, below zero for a cost. The value is in the tracking already,
    /// where a learner's own measure counts it (`robot_dynaflow.ChunkTerms`); this is its slope, which the walk back
    /// takes up at every physics step. 0: nothing.
    effort_price: rbt.EffortSums = .{},
    /// THE POLICY's OBJECTIVE A LAMBDA-RETURN (robotgpu_plan.md v9's D30, decided Dec 20: "a"; D30a): below 1, each
    /// piece's objective is the lambda-return of `lambdaPieceWeights` - the critic's value and its gradient at every
    /// decision's end, where a learner kept them for every decision of the window (`Window.keepStartValues`) - and
    /// each decision's gradient is then taken as its own return's (`Window.takeOutHorizonDecay`). 1: the objective as
    /// it was, the critic's value at the window's end alone (`rbt.pieceWeightsOver`) - and so it is below 1 for a
    /// window whose values were not kept.
    policy_lambda: f32 = 1,
};

/// A WINDOW's SIZES (`Window.init`): its characters, the fleet's; the action's numbers; what the policy read at a
/// decision, in numbers (its goal, then its state); a decision's physics steps; and the tasks its backward is split
/// into - at most the fleet's physics tasks, each walking back in that task's drive scratch.
pub const Sizes = struct {
    characters: usize,
    action_width: usize,
    condition_width: usize,
    physics_steps: u32,
    tasks: usize,
};

/// A sorted slice read as a row (`zm.requireRowAccess`), for zimrmath's one quantile.
const SortedRow = struct {
    values: []const f32,

    pub fn at(row: SortedRow, index: usize) f32 {
        return row.values[index];
    }
};

/// WHAT A DECISION's CLIP FOUND (`clipRowsToMedian`): the median norm of its rows, how many rows were brought back
/// onto the clip, and how many held a number that was not finite and were zeroed.
pub const ClipResult = struct {
    median_norm: f32,
    clipped: u32,
    nonfinite: u32,
};

/// NABLAPO's PER-SAMPLE CLIP, ONE DECISION's CHOICES (`clip_rows_to_median`). `gradients` holds a row of `width`
/// numbers a character - each choice's gradient at this decision. A row with a number that is not finite is zeroed:
/// no target is made from it. Then each row whose norm is past `clip_ratio` times the rows' median norm is scaled
/// back onto that bound, its direction kept - unless the median is zero, more than half the rows being zero: the
/// bulk then says nothing of the gradients' size, and nothing is clipped. `norms` and `sorted` are scratch, a
/// number a row.
///
/// Why per sample, against the median: the gradients' norms have a heavy tail - a contact made or lost inside the
/// window multiplies a row's gradient by tens (N2 measured 20% of the choices past 3 medians at 64 decisions) - and a
/// clip of the batch's total norm would let those few rows set every row's step. The median is what the bulk looks
/// like; no row may count for more than `clip_ratio` of it.
///
/// Worked: rows of norms 1, 2, 3, 40 have a median of 2.5; at a ratio of 3 the last is scaled to 7.5 and the others
/// stay.
pub fn clipRowsToMedian(
    gradients: []f32,
    width: usize,
    clip_ratio: f32,
    norms: []f32,
    sorted: []f32,
) ClipResult {
    const row_count: usize = norms.len;
    const sizes_match: bool = gradients.len == row_count * width and sorted.len == row_count and row_count > 0;
    assertf(sizes_match, @src(), "a clip of {d} rows of {d}: {d} numbers", .{ row_count, width, gradients.len });
    var nonfinite: u32 = 0;
    for (norms, 0..) |*norm, row_index| {
        const row: []f32 = gradients[row_index * width ..][0..width];
        var squares: f32 = 0;
        for (row) |number| {
            squares += number * number;
        }
        if (!isFinite(squares)) {
            @memset(row, 0);
            squares = 0;
            nonfinite += 1;
        }
        norm.* = @sqrt(squares);
    }
    @memcpy(sorted, norms);
    sortSlice(f32, sorted, {}, std.sort.asc(f32));
    const sorted_row: SortedRow = .{ .values = sorted };
    const median_norm: f32 = zm.quantileOfSorted(f32, SortedRow, sorted_row, row_count, 0.5);
    const bound: f32 = clip_ratio * median_norm;
    var clipped: u32 = 0;
    for (norms, 0..) |norm, row_index| {
        const row_needs_no_clip: bool = median_norm == 0 or norm <= bound;
        if (row_needs_no_clip) {
            continue;
        }
        const scale: f32 = bound / norm;
        for (gradients[row_index * width ..][0..width]) |*number| {
            number.* *= scale;
        }
        clipped += 1;
    }
    const result: ClipResult = .{ .median_norm = median_norm, .clipped = clipped, .nonfinite = nonfinite };
    return result;
}

/// WHAT `rbt.survivalOver` READS AND WRITES OF ONE PIECE (`rbt.requireSurvivalSteps`): its decisions' discounted
/// tracking and soft terminations, read; each one's survival and its termination's gradient, written.
const PieceSteps = struct {
    discounted: []const f32,
    terminations: []const f32,
    survivals: []f32,
    termination_gradients: []f32,
    tracking_weights: []f32,

    pub fn count(steps: PieceSteps) u32 {
        return @intCast(steps.discounted.len);
    }

    pub fn discountedReward(steps: PieceSteps, state: u32) f32 {
        return steps.discounted[state];
    }

    pub fn softTermination(steps: PieceSteps, state: u32) f32 {
        return steps.terminations[state];
    }

    pub fn survival(steps: PieceSteps, state: u32) f32 {
        return steps.survivals[state];
    }

    pub fn setSurvival(steps: PieceSteps, state: u32, alive: f32) void {
        steps.survivals[state] = alive;
    }

    pub fn setTerminationGradient(steps: PieceSteps, state: u32, gradient: f32) void {
        steps.termination_gradients[state] = gradient;
    }

    pub fn setTrackingWeight(steps: PieceSteps, state: u32, weight: f32) void {
        steps.tracking_weights[state] = weight;
    }
};

/// ONE TASK OF THE BACKWARD (`Window.backward`), its scratch: the window's adjoint scratch, working in this task's
/// drive scratch of the fleet's; where the character it walks back stood, to put it back; a piece's records, one
/// after another, and its decisions' weights and end cotangents; the piece's gradient in its choices and at its start.
const BackwardTask = struct {
    adjoint: track.WindowAdjointScratch,
    stood: rbt.State,
    records: []track.DecisionRecord,
    discounted: []f32,
    terminations: []f32,
    survivals: []f32,
    termination_gradients: []f32,
    tracking_weights: []f32,
    /// The lambda-return's (`lambdaPieceWeights`): the piece's tracking, the values after its decisions, its lambdas
    /// and the values' weights.
    tracking: []f32,
    values_after: []f32,
    lambdas: []f32,
    value_weights: []f32,
    end_positions: []f32,
    end_velocities: []f32,
    end_efforts: []rbt.EffortSums,
    choices: []f32,
    start_positions: []f32,
    start_velocities: []f32,
    start_given: []f32,
    start_applied: []f32,
    /// A piece of this task's whose backward failed (the floor's contacts refused): the window's backward reports it.
    failed: bool = false,
};

/// WHAT A WINDOW's BACKWARD AND TARGETS FOUND, for the log: the window's mean tracking and soft termination a
/// decision; the episodes that ended in it; the constant value a character alive at a piece's end was credited; the
/// mean, over the decisions, of each decision's median gradient norm, and the largest of them; the choices the clip
/// brought back and those zeroed for a number not finite; and PODS's rate - the step over the gradients' root mean
/// square - with that root mean square.
pub const Statistics = struct {
    mean_tracking: f32 = 0,
    mean_termination: f32 = 0,
    episodes_ended: u32 = 0,
    alive_value: f32 = 0,
    median_norm: f32 = 0,
    largest_median_norm: f32 = 0,
    clipped: u32 = 0,
    nonfinite: u32 = 0,
    target_rate: f32 = 0,
    gradient_rms: f32 = 0,
};

/// ONE CHARACTER's VALUE WHERE ITS PIECE ENDS WITH THE WINDOW (`EndValues.of`, `Window.backwardPiece`): the value, and
/// its gradient in the end state's positions, along their tangents, and velocities.
const PieceEnd = struct {
    value: f32,
    positions: []const f32,
    velocities: []const f32,
};

/// WHAT BEING ALIVE WHERE THE WINDOW ENDS IS WORTH, A CHARACTER AT A TIME (`Window.backward`): a critic's value of each
/// character's state where the window ends, V(s_L), and V's gradient in that state - its positions along their tangents
/// and its velocities, nv numbers a character each, [character][nv]. A character's piece that ends with the window,
/// its episode going on, is credited its own value in place of the constant (`Window.aliveValue`), and the value's
/// gradient flows back through the piece from its last decision's end, counted as the value is: at the survival past
/// the last decision and the discount past it. A piece whose episode ended inside the window keeps the constant.
pub const EndValues = struct {
    values: []const f32,
    positions: []const f32,
    velocities: []const f32,

    /// Character `character`'s value and gradient (`PieceEnd`).
    fn of(end_values: EndValues, character: usize) PieceEnd {
        const dof_count: usize = end_values.positions.len / end_values.values.len;
        const piece_end: PieceEnd = .{
            .value = end_values.values[character],
            .positions = end_values.positions[character * dof_count ..][0..dof_count],
            .velocities = end_values.velocities[character * dof_count ..][0..dof_count],
        };
        return piece_end;
    }
};

/// THE MEAN OF `values` OVER ITS FINITE NUMBERS, 0 where none is (`Window.aliveValue`, the log's means): a number that
/// is not finite - a character whose physics broke in that decision - is left out rather than let through.
pub fn finiteMeanOf(values: []const f32) f32 {
    var sum: f64 = 0;
    var count: usize = 0;
    for (values) |value| {
        if (isFinite(value)) {
            sum += value;
            count += 1;
        }
    }
    if (count == 0) {
        return 0;
    }
    const mean: f64 = sum / _f64(count);
    return @floatCast(mean);
}

/// THE WEIGHTS OF ONE PIECE UNDER THE LAMBDA-RETURN (robotgpu_plan.md v9's D30, D30a's piece 1;
/// `Options.policy_lambda`): the policy's objective over the piece is the lambda-return from its first decision, the
/// form of the critic's own targets (`pieceValueTargets`),
///
///     G_k = T_k + discount (1 - d_k) ((1 - lambda_k) V_(k+1) + lambda_k G_(k+1))        G past the last: `end_value`
///
/// so the critic's value and its gradient enter at every decision, the far tracking weighted down by the lambdas.
/// `lambdas[k]` is the lambda after decision k - the run's where V_(k+1) was taken, 1 where it was not (no value there
/// to mix in); the last decision's is not read. `values_after[k]` is V_(k+1), the critic's value of the state decision
/// k left - the next decision's start; the last decision's is not read either (`end_value` is its). With
/// a_k = prod_(i < k) discount lambda_i (1 - d_i), written:
///
///     out_tracking_weights      a_k                                      d G_0 / d T_k
///     out_value_weights         a_k discount (1 - d_k) (1 - lambda_k)    d G_0 / d V_(k+1); at the last decision
///                               a_(N-1) discount (1 - d_(N-1))           d G_0 / d end_value
///     out_termination_weights   -a_k discount ((1 - lambda_k) V_(k+1) + lambda_k G_(k+1)); at the last
///                               -a_(N-1) discount end_value              d G_0 / d d_k
///
/// At every lambda 1 they are `rbt.pieceWeightsOver`'s weights - the tracking at its survival and discount, the end at
/// the survival and discount past the last decision - rounded in another order: the window calls `pieceWeightsOver`
/// itself there. Returns G_0.
///
/// Worked, on `pieceValueTargets`' piece (tracking 1, 2, 3; terminations 0.1, 0.5, 0.2; discount 0.9; every lambda a
/// half; values after 20 and 30, an end of 40): tracking weights 1, 0.405 and 0.091125; value weights 0.405, 0.091125
/// and 0.06561; termination weights -16.15725, -11.26305 and -3.2805; G_0 15.541525 - which the tracking and the
/// values at their weights make again.
pub fn lambdaPieceWeights(
    tracking: []const f32,
    terminations: []const f32,
    values_after: []const f32,
    lambdas: []const f32,
    end_value: f32,
    discount: f32,
    out_tracking_weights: []f32,
    out_value_weights: []f32,
    out_termination_weights: []f32,
) f32 {
    const count: usize = tracking.len;
    const inputs_sized: bool = terminations.len == count and values_after.len == count and lambdas.len == count;
    const outputs_sized: bool = out_tracking_weights.len == count and out_value_weights.len == count and
        out_termination_weights.len == count;
    assertf(inputs_sized and outputs_sized, @src(), "a piece of {d} decisions, its other numbers sized otherwise", .{
        count,
    });
    // Forward: how much of decision k's tracking reaches G_0, and how much of the value after it.
    var reach: f32 = 1;
    for (0..count) |step| {
        out_tracking_weights[step] = reach;
        const alive_past: f32 = discount * (1 - terminations[step]);
        const is_last: bool = step + 1 == count;
        const mixed_share: f32 = if (is_last) 1 else 1 - lambdas[step];
        out_value_weights[step] = reach * alive_past * mixed_share;
        reach *= discount * lambdas[step] * (1 - terminations[step]);
    }
    // Back from the end: each decision's return still to come, and what a fall there loses of it.
    var still_to_come: f32 = end_value;
    var step: usize = count;
    while (step > 0) {
        step -= 1;
        const is_last: bool = step + 1 == count;
        const blended: f32 = if (is_last) end_value else (1 - lambdas[step]) * values_after[step] +
            lambdas[step] * still_to_come;
        out_termination_weights[step] = -out_tracking_weights[step] * discount * blended;
        still_to_come = tracking[step] + discount * (1 - terminations[step]) * blended;
    }
    return still_to_come;
}

/// THE CRITIC's TARGETS OVER ONE PIECE (`Window.valueTargets`): each decision's lambda-return, from the piece's end
/// back,
///
///     G_k = T_k + discount (1 - d_k) ((1 - lambda) V_(k+1) + lambda G_(k+1))        G past the last: `end_value`
///
/// T_k the tracking after decision k, d_k its soft termination, V_(k+1) a critic's value of the state the decision
/// left (`values_after`: the next decision's start, `end_value` for the last). The tracking is counted at the survival
/// up to it, as the objective counts it (SuperMimic's equation 1): what a state is worth is what the objective would
/// credit a window begun there. At a lambda of 0 a target is one step and the critic's next value; at 1, the piece's
/// whole discounted tracking and the end's value.
///
/// Worked, the piece's weights' test's piece (tracking 1, 2, 3; terminations 0.1, 0.5, 0.2) at a discount of 0.9 and
/// a lambda of a half, the values after 20, 30 and an end of 40: G_2 = 3 + 0.72 x 40 = 31.8, G_1 = 2 + 0.45 x
/// (15 + 15.9) = 15.905, G_0 = 1 + 0.81 x (10 + 7.9525) = 15.5415.
pub fn pieceValueTargets(
    tracking: []const f32,
    terminations: []const f32,
    values_after: []const f32,
    end_value: f32,
    discount: f32,
    lambda: f32,
    targets: []f32,
) void {
    const count: usize = tracking.len;
    const sized: bool = terminations.len == count and values_after.len == count and targets.len == count;
    assertf(sized, @src(), "a piece of {d} decisions, its other numbers {d}, {d} and {d}", .{
        count,
        terminations.len,
        values_after.len,
        targets.len,
    });
    var return_after: f32 = end_value;
    var step: usize = count;
    while (step > 0) {
        step -= 1;
        const looked_ahead: f32 = (1.0 - lambda) * values_after[step] + lambda * return_after;
        targets[step] = tracking[step] + discount * (1.0 - terminations[step]) * looked_ahead;
        return_after = targets[step];
    }
}

/// ONE DECISION OF THE REWARD's ACTION RATE, BACKWARDS (`Window.addActionRateGradients`, last decision first). The
/// rate is SuperMimic's: w x sum (given - given_before)^2 over the action's numbers (`rbt.superMimicActionRate`), at
/// `step_scale` = w x the weight the walk back gave this decision's tracking. A given number is its choice blended
/// into the number given before it at its share s (`rbt.givenAtDecision`):
///
///     given = s chosen + (1 - s) given_before
///
/// so the given number's cotangent - `given_bar` (from the decisions after this one, whose rate and blend read it
/// as THEIR given_before) plus the rate's own slope 2 x step_scale x (given - given_before) - goes s of it to the
/// choice, added into `out_choice`, and (1 - s) of it, less the rate's own slope, to the number given before: what
/// `given_bar` holds on return. At a share of 1 the choice is given as it is: the blend sends nothing back, but the
/// rate's own slope still reaches the number given before, which is then the choice before.
pub fn actionRateStepBackward(
    given: []const f32,
    given_before: []const f32,
    step_scale: f32,
    shares: track.DecisionShares,
    joint_numbers: usize,
    given_bar: []f32,
    out_choice: []f32,
) void {
    for (given, given_before, given_bar, out_choice, 0..) |number, number_before, *bar, *slope, index| {
        const share: f32 = shares.of(index, joint_numbers);
        const own_rate_slope: f32 = 2.0 * step_scale * (number - number_before);
        const given_cotangent: f32 = bar.* + own_rate_slope;
        slope.* += share * given_cotangent;
        bar.* = (1.0 - share) * given_cotangent - own_rate_slope;
    }
}

/// A WINDOW OF EVERY CHARACTER's DECISIONS, KEPT, WALKED BACK AND TURNED INTO TARGETS (this file's head). Every
/// number is laid [decision][character]: decision k's rows are one block, which is what the fleet's step fills
/// (`recordingOf`) and what a decision's clip reads.
///
/// A learner drives it, one update:
///
///     begin()                          a new window
///     for each decision k:
///         keepChoice(k, c, choice)     each character's choice, the policy alone, the action given before it,
///                                      what the policy read
///         fleet.recording = recordingOf(k);  fleet.step(given actions);  fleet.recording = null
///         keepEnds(k, fleet.dones)     whose episode ended there
///     backward(fleet, shares)          each choice's gradient
///     addActionRateGradients(shares)   the reward's action rate's, where the objective counts it (D16)
///     makeTargets()                    the clip, then each choice's target
///
/// and then reads `conditions`, `targets` and each record's `given_before` for its regression.
pub const Window = struct {
    options: Options,
    sizes: Sizes,
    dof_count: usize,
    /// Each decision's record: its physics steps as the fleet took them, the choice and the actions around it.
    records: []track.DecisionRecord,
    /// SuperMimic's tracking total and soft termination where each decision ended, and whether its character's
    /// episode ended there.
    tracking: []f32,
    termination: []f32,
    ended: []bool,
    /// Of those endings, the ones at a DEVIATION END kept as terminations (`keepDeviationEnds`): the piece ending there
    /// is valued 0, not the constant of being alive (`pieceEndValue`). False where no learner keeps them - N4a never
    /// does.
    deviated: []bool,
    /// Each row whose piece stops there though its character's episode goes on (`beginPieceAt`): what it earns after
    /// that decision is answered for by its later choices alone. False where no learner cuts.
    cut: []bool,
    /// Their gradients in the character's positions, along their tangents, and velocities: nv numbers each.
    tracking_positions: []f32,
    tracking_velocities: []f32,
    termination_positions: []f32,
    termination_velocities: []f32,
    /// What the policy read at each decision: `Sizes.condition_width` numbers.
    conditions: []f32,
    /// The policy alone at each decision - its raw action before the exploration its choice carries
    /// (`Choice.policy_alone`): the action's width. The targets are taken from it.
    policy_alone: []f32,
    /// The objective's gradient in each choice (`backward`, then clipped by `makeTargets`), and each choice's target:
    /// the action's width each.
    gradients: []f32,
    targets: []f32,
    /// THE WEIGHT EACH ROW's TRACKING TAKES IN ITS PIECE's OBJECTIVE (`backward`): its survival times the discount from
    /// the piece's first decision - what a learner weighs a term by whose value is in a row's tracking but whose
    /// gradient is in the choices themselves, never the state's, so that the walk back cannot carry it (the choice's
    /// rate, `robot_dynaflow.ChunkTerms.addRateGradients`). A number a row; zero until a backward writes it.
    tracking_weights: []f32,
    /// THE CRITIC's VALUE AT EACH DECISION's START, AND ITS GRADIENT THERE (D30a; `keepStartValues`): V of the state
    /// each row's decision began in - the state the decision before it left - and V's gradient in its positions, along
    /// their tangents, and velocities, nv numbers each: what the lambda-return reads after each decision
    /// (`Options.policy_lambda`). `valued` counts the window's decisions that have them, in order.
    start_values: []f32,
    start_value_positions: []f32,
    start_value_velocities: []f32,
    valued: u32 = 0,
    /// How many of the action's first numbers are the joints' offsets (`rbt.actionSize`), the rest the limbs'
    /// stiffnesses - what each number's blend share is read by (`track.DecisionShares.of`).
    joint_numbers: usize,
    /// The action rate's walk back (`addActionRateGradients`): the cotangent of the action given at the decision in
    /// hand, the action's width.
    rate_given_bar: []f32,
    /// The measuring loop's scratch (`track.StepRecording.scratch`), and the clip's, a number a character each.
    end_scratch: track.TrackingAdjointScratch,
    norms: []f32,
    sorted_norms: []f32,
    /// The critic's targets' scratch (`valueTargets`): one piece's tracking, terminations, values after each of its
    /// decisions and targets, `Options.decisions` numbers each.
    piece_numbers: []f32,
    tasks: []BackwardTask,
    /// The decisions kept since `begin`.
    kept: u32 = 0,
    /// Where everything above lives: freed together (`deinit`).
    arena_state: ArenaAllocator,

    /// ONE CHARACTER's CHOICE AT ONE DECISION, as a learner hands it over (`keepChoice`): the policy alone - its raw
    /// action before any exploration - the choice the fleet is given, which is that plus the exploration; the action
    /// given at the decision before, which the choice is blended into; and what the policy read - its goal, then its
    /// state.
    pub const Choice = struct {
        policy_alone: []const f32,
        chosen: []const f32,
        given_before: []const f32,
        goal: []const f32,
        state: []const f32,
    };

    /// A window for `model`. Memory: `gpa`'s, freed by `deinit`.
    pub fn init(
        gpa: Allocator,
        model: *const rbt.Model,
        sizes: Sizes,
        options: Options,
    ) !Window {
        const sizes_usable: bool = sizes.characters > 0 and sizes.tasks > 0 and options.decisions > 0;
        // A survival's value is the mean tracking over (1 - discount): at a discount of 1 it is infinite.
        const discount_usable: bool = options.discount >= 0 and
            (options.discount < 1 or !options.counts_survival);
        assertf(discount_usable, @src(), "a window's discount of {d} with survival counted: below 1", .{
            options.discount,
        });
        assertf(sizes_usable, @src(), "a window of {d} characters, {d} decisions, {d} tasks", .{
            sizes.characters,
            options.decisions,
            sizes.tasks,
        });
        var arena_state: ArenaAllocator = .init(gpa);
        errdefer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const decisions: usize = options.decisions;
        const row_count: usize = decisions * sizes.characters;
        const dof_count: usize = model.dof_count;
        const width: usize = sizes.action_width;
        const records: []track.DecisionRecord = try arena.alloc(track.DecisionRecord, row_count);
        for (records) |*record| {
            record.* = try track.DecisionRecord.init(arena, model, width, sizes.physics_steps);
        }
        const tasks: []BackwardTask = try arena.alloc(BackwardTask, sizes.tasks);
        for (tasks, 0..) |*task, task_index| {
            var adjoint: track.WindowAdjointScratch = try .init(arena, model, width);
            adjoint.decision.task = task_index;
            task.* = .{
                .adjoint = adjoint,
                .stood = try rbt.State.init(arena, model),
                .records = try arena.alloc(track.DecisionRecord, decisions),
                .discounted = try arena.alloc(f32, decisions),
                .terminations = try arena.alloc(f32, decisions),
                .survivals = try arena.alloc(f32, decisions),
                .termination_gradients = try arena.alloc(f32, decisions),
                .tracking_weights = try arena.alloc(f32, decisions),
                .tracking = try arena.alloc(f32, decisions),
                .values_after = try arena.alloc(f32, decisions),
                .lambdas = try arena.alloc(f32, decisions),
                .value_weights = try arena.alloc(f32, decisions),
                .end_positions = try arena.alloc(f32, decisions * dof_count),
                .end_velocities = try arena.alloc(f32, decisions * dof_count),
                .end_efforts = try arena.alloc(rbt.EffortSums, decisions),
                .choices = try arena.alloc(f32, decisions * width),
                .start_positions = try arena.alloc(f32, dof_count),
                .start_velocities = try arena.alloc(f32, dof_count),
                .start_given = try arena.alloc(f32, width),
                .start_applied = try arena.alloc(f32, width),
            };
        }
        const tracking_weights: []f32 = try arena.alloc(f32, row_count);
        @memset(tracking_weights, 0);
        const deviated: []bool = try arena.alloc(bool, row_count);
        @memset(deviated, false);
        const cut: []bool = try arena.alloc(bool, row_count);
        @memset(cut, false);
        const window: Window = .{
            .options = options,
            .sizes = sizes,
            .dof_count = dof_count,
            .records = records,
            .tracking = try arena.alloc(f32, row_count),
            .termination = try arena.alloc(f32, row_count),
            .ended = try arena.alloc(bool, row_count),
            .deviated = deviated,
            .cut = cut,
            .tracking_positions = try arena.alloc(f32, row_count * dof_count),
            .tracking_velocities = try arena.alloc(f32, row_count * dof_count),
            .termination_positions = try arena.alloc(f32, row_count * dof_count),
            .termination_velocities = try arena.alloc(f32, row_count * dof_count),
            .conditions = try arena.alloc(f32, row_count * sizes.condition_width),
            .policy_alone = try arena.alloc(f32, row_count * width),
            .gradients = try arena.alloc(f32, row_count * width),
            .targets = try arena.alloc(f32, row_count * width),
            .tracking_weights = tracking_weights,
            .start_values = try arena.alloc(f32, row_count),
            .start_value_positions = try arena.alloc(f32, row_count * dof_count),
            .start_value_velocities = try arena.alloc(f32, row_count * dof_count),
            .joint_numbers = rbt.actionSize(model),
            .rate_given_bar = try arena.alloc(f32, width),
            .end_scratch = try track.TrackingAdjointScratch.init(arena, model),
            .norms = try arena.alloc(f32, sizes.characters),
            .sorted_norms = try arena.alloc(f32, sizes.characters),
            .piece_numbers = try arena.alloc(f32, 4 * decisions),
            .tasks = tasks,
            .arena_state = arena_state,
        };
        return window;
    }

    pub fn deinit(window: *Window) void {
        window.arena_state.deinit();
        window.* = undefined;
    }

    /// Where decision `decision` of character `character` is among the window's rows.
    pub fn rowOf(window: *const Window, decision: usize, character: usize) usize {
        return decision * window.sizes.characters + character;
    }

    /// How many rows the window holds: its decisions' characters.
    pub fn rowCount(window: *const Window) usize {
        return window.records.len;
    }

    /// Row `row`'s numbers of `values`, `width` a row.
    fn rowNumbers(values: []f32, row: usize, width: usize) []f32 {
        return values[row * width ..][0..width];
    }

    /// A new window: no decision kept, none valued.
    pub fn begin(window: *Window) void {
        window.kept = 0;
        window.valued = 0;
    }

    /// THE CRITIC's VALUES AT DECISION `decision`'s START (D30a's piece 2), a learner's, every character's at once:
    /// `values` a number a character, `positions` and `velocities` V's gradient there, nv numbers a character - kept
    /// for the lambda-return (`Options.policy_lambda`), each decision in turn: the one after the last valued.
    pub fn keepStartValues(
        window: *Window,
        decision: usize,
        values: []const f32,
        positions: []const f32,
        velocities: []const f32,
    ) void {
        const characters: usize = window.sizes.characters;
        const dof_count: usize = window.dof_count;
        const numbers: usize = characters * dof_count;
        const in_turn: bool = decision == window.valued;
        const sized: bool = values.len == characters and positions.len == numbers and velocities.len == numbers;
        assertf(in_turn and sized, @src(), "decision {d}'s start values after {d} valued: {d} values, {d} numbers", .{
            decision,
            window.valued,
            values.len,
            positions.len,
        });
        const first: usize = window.rowOf(decision, 0);
        @memcpy(window.start_values[first..][0..characters], values);
        @memcpy(window.start_value_positions[first * dof_count ..][0..numbers], positions);
        @memcpy(window.start_value_velocities[first * dof_count ..][0..numbers], velocities);
        window.valued += 1;
    }

    /// WHETHER THE WINDOW WALKS THE LAMBDA-RETURN (D30a): `Options.policy_lambda` below 1, and a value kept at the
    /// start of every decision it kept (`keepStartValues`). Else the objective as it was.
    pub fn walksLambdaReturn(window: *const Window) bool {
        return window.options.policy_lambda < 1 and window.valued == window.kept;
    }

    /// WHERE THE FLEET's STEP KEEPS DECISION `decision` (`track.Fleet.recording`): the decision's block of every
    /// list, a row a character.
    pub fn recordingOf(window: *Window, decision: usize) track.StepRecording {
        const characters: usize = window.sizes.characters;
        const first: usize = window.rowOf(decision, 0);
        const dof_count: usize = window.dof_count;
        const numbers_first: usize = first * dof_count;
        const numbers: usize = characters * dof_count;
        const recording: track.StepRecording = .{
            .records = window.records[first..][0..characters],
            .tracking = window.tracking[first..][0..characters],
            .termination = window.termination[first..][0..characters],
            .tracking_positions = window.tracking_positions[numbers_first..][0..numbers],
            .tracking_velocities = window.tracking_velocities[numbers_first..][0..numbers],
            .termination_positions = window.termination_positions[numbers_first..][0..numbers],
            .termination_velocities = window.termination_velocities[numbers_first..][0..numbers],
            .scratch = &window.end_scratch,
            .counts_joint_limit = window.options.counts_joint_limit,
        };
        return recording;
    }

    /// CHARACTER `character`'s CHOICE AT DECISION `decision` (`Choice`), kept before the fleet steps. A number of the
    /// choice that is not finite is kept as zero, as it is given (`rbt.givenAtDecision`), and so is one of the policy
    /// alone.
    pub fn keepChoice(
        window: *Window,
        decision: usize,
        character: usize,
        choice: Choice,
    ) void {
        const row: usize = window.rowOf(decision, character);
        const record: *track.DecisionRecord = &window.records[row];
        for (record.chosen, choice.chosen) |*kept_number, number| {
            kept_number.* = if (isFinite(number)) number else 0;
        }
        const policy_alone: []f32 = rowNumbers(window.policy_alone, row, window.sizes.action_width);
        for (policy_alone, choice.policy_alone) |*kept_number, number| {
            kept_number.* = if (isFinite(number)) number else 0;
        }
        @memcpy(record.given_before, choice.given_before);
        const goal: []const f32 = choice.goal;
        const state: []const f32 = choice.state;
        const condition: []f32 = rowNumbers(window.conditions, row, window.sizes.condition_width);
        const condition_fits: bool = goal.len + state.len == condition.len;
        assertf(condition_fits, @src(), "a goal of {d} and a state of {d} for a condition of {d}", .{
            goal.len,
            state.len,
            condition.len,
        });
        @memcpy(condition[0..goal.len], goal);
        @memcpy(condition[goal.len..], state);
    }

    /// DECISION `decision` TAKEN: whose episode ended at it (`track.Fleet.dones`), kept - and the decision counted.
    /// Decisions are kept in order, each once. Where the objective counts the reward's action rate
    /// (`Options.action_rate_weight`), each row's tracking gains it: SuperMimic's rate of the action given at this
    /// decision against the one given before it (`rbt.superMimicActionRate`), as the reward measures it - the step's
    /// record holds both by now.
    pub fn keepEnds(
        window: *Window,
        decision: usize,
        ended: []const bool,
    ) void {
        assertf(decision == window.kept, @src(), "decision {d} kept after {d} decisions", .{ decision, window.kept });
        const first: usize = window.rowOf(decision, 0);
        @memcpy(window.ended[first..][0..window.sizes.characters], ended);
        @memset(window.deviated[first..][0..window.sizes.characters], false);
        @memset(window.cut[first..][0..window.sizes.characters], false);
        const rate_weight: f32 = window.options.action_rate_weight;
        if (rate_weight != 0) {
            for (window.records[first..][0..window.sizes.characters], first..) |record, row| {
                window.tracking[row] += rate_weight * rbt.superMimicActionRate(record.given, record.given_before);
            }
        }
        window.kept += 1;
    }

    /// THE DEVIATION ENDS AMONG DECISION `decision`'s ENDINGS, kept as terminations (robotgpu_plan.md v9's F1, a
    /// learner's switch: `robot_dynaflow_learner.Options.deviation_terminates`): each character's flag in `deviated` -
    /// its episode ended there with its root too far from its reference's (`track.Task.drift_end`), not fallen - once
    /// the decision's ends are kept (`keepEnds`, which clears them). A piece ending at one is valued 0
    /// (`pieceEndValue`): the paper's failure rule ends an episode, and nothing after it is earned.
    pub fn keepDeviationEnds(
        window: *Window,
        decision: usize,
        deviated: []const bool,
    ) void {
        const is_newest: bool = decision + 1 == window.kept;
        assertf(is_newest, @src(), "deviation ends of decision {d}, {d} kept", .{ decision, window.kept });
        const first: usize = window.rowOf(decision, 0);
        const characters: usize = window.sizes.characters;
        for (deviated, window.ended[first..][0..characters], 0..) |is_deviation, ended, character| {
            assertf(!is_deviation or ended, @src(), "character {d}'s deviation end, its episode going on", .{
                character,
            });
        }
        @memcpy(window.deviated[first..][0..characters], deviated);
    }

    /// A NEW PIECE BEGINS AT DECISION `decision`, THE NEXT ONE TAKEN, OF CHARACTER `character`, its episode going on:
    /// nothing from there on - what a decision earns, a fall - is answered for by a choice made before, and the piece
    /// that stops there is valued as one alive (`pieceEndValue`). For a learner that tells its policy something new
    /// there, which no earlier choice could know (`robot_dynaflow_learner.Options.cuts_at_new_input`). Returns whether
    /// anything was cut: not where the window begins, nor where the character's episode has just ended.
    pub fn beginPieceAt(window: *Window, decision: usize, character: usize) bool {
        assertf(decision == window.kept, @src(), "a piece begun at decision {d}, {d} kept", .{ decision, window.kept });
        const episode_goes_on: bool = decision > 0 and !window.ended[window.rowOf(decision - 1, character)];
        if (episode_goes_on) {
            window.cut[window.rowOf(decision - 1, character)] = true;
        }
        return episode_goes_on;
    }

    /// Whether what character `character` earns after decision `decision` is out of its choices' reach there: its
    /// episode ended at it, or its piece was cut after it (`beginPieceAt`).
    pub fn pieceStopsAt(window: *const Window, decision: usize, character: usize) bool {
        const row: usize = window.rowOf(decision, character);
        return window.ended[row] or window.cut[row];
    }

    /// Whether the window holds all its decisions.
    pub fn isFull(window: *const Window) bool {
        return window.kept == window.options.decisions;
    }

    /// THE VALUE A CHARACTER ALIVE AT A PIECE's END IS CREDITED, before the piece's discount (`backwardPiece`): the
    /// window's mean tracking a decision, earned for ever after at the objective's discount - mean / (1 - discount).
    /// A constant in place of a critic: it says only that being alive is worth what the characters now earn, which is
    /// what a fall loses. Zero where the objective does not count survival. The mean is over the finite rows alone
    /// (`finiteMeanOf`): a character whose physics broke leaves its decision's tracking not finite, and that one row
    /// must not make every piece of every character's value - and so every gradient of the round - not finite.
    pub fn aliveValue(window: *const Window) f32 {
        if (!window.options.counts_survival) {
            return 0;
        }
        return finiteMeanOf(window.tracking) / (1.0 - window.options.discount);
    }

    /// The last decision of the piece that begins at decision `first` of character `character`: the decision its
    /// episode ended at, or its piece was cut after, or the last the window holds.
    fn pieceLast(window: *const Window, character: usize, first: usize) usize {
        var last: usize = first;
        while (last + 1 < window.kept and !window.pieceStopsAt(last, character)) {
            last += 1;
        }
        return last;
    }

    /// Whether the piece that stops at decision `last` of character `character` stops there because the window does,
    /// its episode going on.
    fn pieceEndsWithWindow(window: *const Window, character: usize, last: usize) bool {
        const ends_with_window: bool = last + 1 == window.kept and !window.ended[window.rowOf(last, character)];
        return ends_with_window;
    }

    /// THE VALUE THE PIECE THAT STOPS AT DECISION `last` OF CHARACTER `character` ENDS ON: `window_end_value` - a
    /// critic's value of the state the window ends in - where the piece ends with the window and a critic values it;
    /// 0 where its episode ended at a deviation end kept as a termination (`keepDeviationEnds`); else `alive_value`,
    /// the constant of being alive - an episode cut by its cap or its clip goes on, and so does one whose piece was cut
    /// (`beginPieceAt`), and what a fall loses is its termination's (its survival). The walk's weights
    /// (`backwardPiece`) and the critic's targets (`valueTargets`) both read it.
    fn pieceEndValue(
        window: *const Window,
        character: usize,
        last: usize,
        window_end_value: ?f32,
        alive_value: f32,
    ) f32 {
        if (window_end_value) |value| {
            return value;
        }
        const ends_at_deviation: bool = window.deviated[window.rowOf(last, character)];
        return if (ends_at_deviation) 0 else alive_value;
    }

    /// ONE PIECE's BACKWARD: character `character`'s decisions [`first`, `first + count`), all of one episode, in
    /// task `task`'s scratch. In order:
    ///
    ///     the weights      each decision's tracking discounted from the piece's first, and SuperMimic's equation 1
    ///                      over them (`rbt.survivalOver`): each decision's survival, and the gradient of the
    ///                      piece's objective in its soft termination - what a fall there would lose, the value of
    ///                      being alive at the piece's end with it (`alive_value`, or `piece_end`'s own where the
    ///                      piece ends with the window and a critic values it; discounted to the piece's first)
    ///     the ends         each decision's end cotangents: its tracking's gradient at its discount and survival,
    ///                      plus its termination's gradient at that weight - and at the last decision, where a critic
    ///                      values the end, the value's own gradient at the discount past the last decision and the
    ///                      survival past it, which is what the value is counted at. And its effort's price
    ///                      (`Options.effort_price`) at the tracking's weight, being a part of it
    ///     the walk back    `track.Fleet.windowBackward` over the piece's records, the ends already weighted - so
    ///                      at no further discount - into the window's gradients, a row a decision
    ///
    /// Without survival the terminations are read as zero and their gradients take no weight: every survival is 1,
    /// nothing is lost by a fall, and the piece's objective is its discounted tracking alone.
    fn backwardPiece(
        window: *Window,
        fleet: *track.Fleet,
        character: usize,
        first: usize,
        count: usize,
        alive_value: f32,
        piece_end: ?PieceEnd,
        shares: track.DecisionShares,
        task: *BackwardTask,
    ) !void {
        const dof_count: usize = window.dof_count;
        const width: usize = window.sizes.action_width;
        const discount: f32 = window.options.discount;
        const counts_survival: bool = window.options.counts_survival;
        const lambda_return: bool = window.walksLambdaReturn();
        for (0..count) |step| {
            const row: usize = window.rowOf(first + step, character);
            task.records[step] = window.records[row];
            task.discounted[step] = pow(discount, _f32(step)) * window.tracking[row];
            task.terminations[step] = if (counts_survival) window.termination[row] else 0;
            if (lambda_return) {
                // The value after this decision: the next one's start, where the piece goes on; the last's is its end.
                const goes_on: bool = step + 1 < count;
                const next_row: usize = if (goes_on) window.rowOf(first + step + 1, character) else row;
                task.tracking[step] = window.tracking[row];
                task.values_after[step] = if (goes_on) window.start_values[next_row] else 0;
                task.lambdas[step] = window.options.policy_lambda;
            }
        }
        const steps: PieceSteps = .{
            .discounted = task.discounted[0..count],
            .terminations = task.terminations[0..count],
            .survivals = task.survivals[0..count],
            .termination_gradients = task.termination_gradients[0..count],
            .tracking_weights = task.tracking_weights[0..count],
        };
        const window_end_value: ?f32 = if (piece_end) |valued_end| valued_end.value else null;
        const end_value: f32 = window.pieceEndValue(character, first + count - 1, window_end_value, alive_value);
        const discount_past_end: f32 = pow(discount, _f32(count));
        if (lambda_return) {
            _ = lambdaPieceWeights(
                task.tracking[0..count],
                task.terminations[0..count],
                task.values_after[0..count],
                task.lambdas[0..count],
                end_value,
                discount,
                task.tracking_weights[0..count],
                task.value_weights[0..count],
                task.termination_gradients[0..count],
            );
            // Without survival a fall loses nothing: no termination's gradient joins the ends.
            if (!counts_survival) {
                @memset(task.termination_gradients[0..count], 0);
            }
        } else {
            _ = rbt.pieceWeightsOver(PieceSteps, steps, discount, end_value, counts_survival);
        }
        for (0..count) |step| {
            const row: usize = window.rowOf(first + step, character);
            const tracking_weight: f32 = task.tracking_weights[step];
            window.tracking_weights[row] = tracking_weight;
            const effort_price: rbt.EffortSums = window.options.effort_price;
            task.end_efforts[step] = .{
                .energy = tracking_weight * effort_price.energy,
                .torque_squares = tracking_weight * effort_price.torque_squares,
            };
            const termination_weight: f32 = task.termination_gradients[step];
            const tracking_positions: []const f32 = rowNumbers(window.tracking_positions, row, dof_count);
            const tracking_velocities: []const f32 = rowNumbers(window.tracking_velocities, row, dof_count);
            const termination_positions: []const f32 = rowNumbers(window.termination_positions, row, dof_count);
            const termination_velocities: []const f32 = rowNumbers(window.termination_velocities, row, dof_count);
            const end_positions: []f32 = rowNumbers(task.end_positions, step, dof_count);
            const end_velocities: []f32 = rowNumbers(task.end_velocities, step, dof_count);
            for (end_positions, tracking_positions, termination_positions) |*end, tracked, terminated| {
                end.* = tracking_weight * tracked + termination_weight * terminated;
            }
            for (end_velocities, tracking_velocities, termination_velocities) |*end, tracked, terminated| {
                end.* = tracking_weight * tracked + termination_weight * terminated;
            }
            // The lambda-return's value after the decision, where the piece goes on: its gradient in the state the
            // decision left - the next one's start - at its weight.
            const goes_on: bool = step + 1 < count;
            if (lambda_return and goes_on) {
                const next_row: usize = window.rowOf(first + step + 1, character);
                const value_weight: f32 = task.value_weights[step];
                const value_positions: []const f32 = rowNumbers(window.start_value_positions, next_row, dof_count);
                const value_velocities: []const f32 = rowNumbers(window.start_value_velocities, next_row, dof_count);
                for (end_positions, value_positions) |*end, slope| {
                    end.* += value_weight * slope;
                }
                for (end_velocities, value_velocities) |*end, slope| {
                    end.* += value_weight * slope;
                }
            }
        }
        // A critic's value where the piece ends with the window: counted at the survival past the last decision and
        // the discount past it - under the lambda-return, at the end's own weight - and so is its gradient in the state
        // the last decision ended in.
        if (piece_end) |valued_end| {
            const last: usize = count - 1;
            const value_weight: f32 = if (lambda_return) task.value_weights[last] else lived: {
                const alive_past_end: f32 = task.survivals[last] * (1.0 - task.terminations[last]);
                break :lived alive_past_end * discount_past_end;
            };
            const last_positions: []f32 = rowNumbers(task.end_positions, last, dof_count);
            const last_velocities: []f32 = rowNumbers(task.end_velocities, last, dof_count);
            for (last_positions, valued_end.positions) |*bar, slope| {
                bar.* += value_weight * slope;
            }
            for (last_velocities, valued_end.velocities) |*bar, slope| {
                bar.* += value_weight * slope;
            }
        }
        // The ends carry their weights already: the walk back adds none.
        const no_further_discount: f32 = 1.0;
        try fleet.windowBackward(
            character,
            task.records[0..count],
            task.end_positions[0 .. count * dof_count],
            task.end_velocities[0 .. count * dof_count],
            task.end_efforts[0..count],
            no_further_discount,
            shares,
            &task.adjoint,
            task.choices[0 .. count * width],
            .{
                .positions = task.start_positions,
                .velocities = task.start_velocities,
                .given_before = task.start_given,
                .applied_before = task.start_applied,
            },
        );
        for (0..count) |step| {
            const row: usize = window.rowOf(first + step, character);
            @memcpy(rowNumbers(window.gradients, row, width), rowNumbers(task.choices, step, width));
        }
    }

    /// ONE CHARACTER's BACKWARD, in task `task`'s scratch: its window cut into pieces where its episodes ended, and
    /// where a learner began a new one (`beginPieceAt`) - a piece ends with the decision its episode ended at, with the
    /// one before the next piece's first, or with the window - each walked back (`backwardPiece`). The piece that ends
    /// with the window, its episode going on, is valued by `end_values` where given; a piece whose episode ended - by a
    /// fall, the cap or the clip - or that was cut, by the constant. The walk leaves the character at a piece's start,
    /// so where it stood is kept first and it is put back after, forward-current as a decision leaves it
    /// (`track.Fleet.driveOnce`'s last four stages).
    fn backwardCharacter(
        window: *Window,
        fleet: *track.Fleet,
        character: usize,
        alive_value: f32,
        end_values: ?EndValues,
        shares: track.DecisionShares,
        task: *BackwardTask,
    ) !void {
        const model: *const rbt.Model = fleet.m;
        const data: *rbt.Data = &fleet.data[character];
        task.stood.save(data);
        defer {
            task.stood.restore(data);
            rbt.kinematics(model, data);
            rbt.comPos(model, data);
            rbt.crb(model, data);
            rbt.comVel(model, data);
        }
        const decisions: usize = window.kept;
        var first: usize = 0;
        while (first < decisions) {
            const last: usize = window.pieceLast(character, first);
            const count: usize = last + 1 - first;
            const ends_with_window: bool = window.pieceEndsWithWindow(character, last);
            var piece_end: ?PieceEnd = null;
            if (end_values) |values| {
                if (ends_with_window) {
                    piece_end = values.of(character);
                }
            }
            try window.backwardPiece(fleet, character, first, count, alive_value, piece_end, shares, task);
            first = last + 1;
        }
    }

    /// Characters [`first`, `end`)'s backwards, in task `task_index`'s scratch - one of `backward`'s tasks. A
    /// character whose walk back fails has its gradients zeroed - no target moves its choices - and the task flagged.
    fn backwardCharacters(
        window: *Window,
        fleet: *track.Fleet,
        first: usize,
        end: usize,
        alive_value: f32,
        end_values: ?EndValues,
        shares: track.DecisionShares,
        task_index: usize,
    ) void {
        const task: *BackwardTask = &window.tasks[task_index];
        const width: usize = window.sizes.action_width;
        for (first..end) |character| {
            window.backwardCharacter(fleet, character, alive_value, end_values, shares, task) catch {
                task.failed = true;
                for (0..window.kept) |decision| {
                    @memset(rowNumbers(window.gradients, window.rowOf(decision, character), width), 0);
                }
            };
        }
    }

    /// One of `backward`'s tasks: the queue's characters walked back in task `task_index`'s scratch until none is left.
    fn backwardFromQueue(
        window: *Window,
        fleet: *track.Fleet,
        queue: *track.CharacterQueue,
        alive_value: f32,
        end_values: ?EndValues,
        shares: track.DecisionShares,
        task_index: usize,
    ) void {
        while (queue.take()) |taken| {
            const first: usize = taken.first;
            backwardCharacters(window, fleet, first, taken.end, alive_value, end_values, shares, task_index);
        }
    }

    /// THE WINDOW's BACKWARD: the objective's gradient in every choice, into `gradients`. The characters taken from a
    /// queue (`track.CharacterQueue`) by the window's tasks, on the fleet's threads (`track.Fleet.physics_io`) and
    /// waited for - or, without threads, one loop here: a character's walk back touches its own data and its task's
    /// scratches alone (`track.Fleet.decisionBackward`). `shares` are the decision's blend's, as the learner gave the
    /// actions.
    /// `end_values`, a critic's (`EndValues`), value each character's piece that ends with the window; null, the
    /// constant values every piece (`aliveValue`). Every character is left where it stood. `error.BackwardFailed`
    /// when a character's walk back failed - its gradients are zero, the others' whole.
    pub fn backward(
        window: *Window,
        fleet: *track.Fleet,
        shares: track.DecisionShares,
        end_values: ?EndValues,
    ) !void {
        assertf(window.isFull(), @src(), "a window's backward after {d} of its decisions", .{window.kept});
        const characters: usize = window.sizes.characters;
        if (end_values) |values| {
            const numbers: usize = characters * window.dof_count;
            const sized: bool = values.values.len == characters and values.positions.len == numbers and
                values.velocities.len == numbers;
            assertf(sized, @src(), "end values for {d} characters of {d} numbers each", .{
                characters,
                window.dof_count,
            });
        }
        const task_count: usize = window.tasks.len;
        const tasks_fit: bool = task_count <= fleet.drive_scratches.len and characters == fleet.options.envs;
        assertf(tasks_fit, @src(), "{d} tasks for a fleet of {d} drive scratches; {d} characters for {d}", .{
            task_count,
            fleet.drive_scratches.len,
            characters,
            fleet.options.envs,
        });
        const alive_value: f32 = window.aliveValue();
        for (window.tasks) |*task| {
            task.failed = false;
        }
        const threads: ?Io = if (task_count > 1) fleet.physics_io else null;
        if (threads) |io| {
            var queue: track.CharacterQueue = .{ .count = characters };
            var group: Io.Group = .init;
            for (0..task_count) |task_index| {
                group.async(io, backwardFromQueue, .{
                    window,
                    fleet,
                    &queue,
                    alive_value,
                    end_values,
                    shares,
                    task_index,
                });
            }
            group.await(io) catch |err| {
                assertUnreachable(@src(), "the backward's tasks were canceled: {s}", .{@errorName(err)});
            };
        } else {
            backwardCharacters(window, fleet, 0, characters, alive_value, end_values, shares, 0);
        }
        for (window.tasks) |task| {
            if (task.failed) {
                return error.BackwardFailed;
            }
        }
    }

    /// THE REWARD's ACTION RATE IN THE WINDOW's GRADIENTS (robotgpu_plan.md v8, D16), after the walk back (`backward`,
    /// which wrote each row's weight) and before the clip (`makeTargets`), where `Options.action_rate_weight` asks
    /// for it. Each row's tracking holds the rate's value (`keepEnds`), but its slope is not the state's, so the walk
    /// back cannot carry it: it is the given actions', and a given action is the choice blended into the one given
    /// before it at each number's share (`rbt.givenAtDecision`). So each character is walked back once more, its last
    /// decision first (`actionRateStepBackward`), within each piece the window holds: the action given before an
    /// episode's first decision - the one it was begun from - and before the window's first is no choice of this
    /// window's, and takes nothing; nor does the one before a piece that was cut (`beginPieceAt`). `shares` are the
    /// decision's blend's, as the learner gave the actions.
    pub fn addActionRateGradients(window: *Window, shares: track.DecisionShares) void {
        const rate_weight: f32 = window.options.action_rate_weight;
        if (rate_weight == 0) {
            return;
        }
        const width: usize = window.sizes.action_width;
        for (0..window.sizes.characters) |character| {
            @memset(window.rate_given_bar, 0);
            var decision: usize = window.kept;
            while (decision > 0) {
                decision -= 1;
                const row: usize = window.rowOf(decision, character);
                const record: *const track.DecisionRecord = &window.records[row];
                const step_scale: f32 = rate_weight * window.tracking_weights[row];
                actionRateStepBackward(
                    record.given,
                    record.given_before,
                    step_scale,
                    shares,
                    window.joint_numbers,
                    window.rate_given_bar,
                    rowNumbers(window.gradients, row, width),
                );
                const piece_began_here: bool = decision == 0 or window.pieceStopsAt(decision - 1, character);
                if (piece_began_here) {
                    @memset(window.rate_given_bar, 0);
                }
            }
        }
    }

    /// EACH DECISION's GRADIENT ITS OWN RETURN's (robotgpu_plan.md v9's D30a, piece 4), where the window walked the
    /// lambda-return (`walksLambdaReturn`): after the walk back and every gradient a learner adds to the choices (the
    /// choice's rate), before the clip (`makeTargets`). In the lambda-return a choice at decision j moves G_0 by
    /// prod_(i < j) discount lambda (1 - d_i) times its own G_j's gradient, so each row's gradient is divided by
    /// (discount lambda)^j, j its place in its piece: its own return's at its survival - the horizon's decay taken out,
    /// the survival kept (divided by that too, a decision just before a likely fall would be blown up). Undivided, the
    /// window's last chunks would learn (0.95 x 0.983)^30 = 0.13 of its first's. Nothing where the window walked the
    /// objective as it was.
    pub fn takeOutHorizonDecay(window: *Window) void {
        if (!window.walksLambdaReturn()) {
            return;
        }
        const width: usize = window.sizes.action_width;
        const decay_a_place: f32 = window.options.discount * window.options.policy_lambda;
        assertf(decay_a_place > 0, @src(), "a decay of {d} a decision: the discount and lambda above 0", .{
            decay_a_place,
        });
        for (0..window.sizes.characters) |character| {
            var first: usize = 0;
            while (first < window.kept) {
                const last: usize = window.pieceLast(character, first);
                for (first..last + 1) |decision| {
                    const place: usize = decision - first;
                    const undecayed: f32 = 1 / pow(decay_a_place, _f32(place));
                    for (rowNumbers(window.gradients, window.rowOf(decision, character), width)) |*number| {
                        number.* *= undecayed;
                    }
                }
                first = last + 1;
            }
        }
    }

    /// THE CLIP, THEN PODS's ACTION TARGETS, into `targets`: each decision's gradients clipped against that decision's
    /// median (`clipRowsToMedian`), then the policy alone moved up the gradient measured at its choice,
    ///
    ///     target = policy alone + rate x gradient          rate = target_step / rms
    ///
    /// rms the root mean square of the clipped rows' norms over the whole window - so the targets lie, in root mean
    /// square, `target_step` from the policy's own actions whatever the gradients' scale. And none further than
    /// sqrt(2 x decisions) x clip_ratio x target_step: a row is at most clip_ratio of its own decision's median, and
    /// that decision's rows - half of them at the median or above - alone hold the window's mean square at
    /// median^2 / (2 x decisions) or more. Early decisions carry the window's whole future, their medians the largest:
    /// their targets lie further than the late ones'. Where every gradient is zero the targets are the policy's own
    /// actions: it is fit to what it already gives; so too where the rate would not be finite (a mean square of
    /// denormals). The exploration is in no target (this file's head). Returns what the log reads.
    pub fn makeTargets(window: *Window) Statistics {
        assertf(window.isFull(), @src(), "a window's targets after {d} of its decisions", .{window.kept});
        const characters: usize = window.sizes.characters;
        const width: usize = window.sizes.action_width;
        const decisions: usize = window.options.decisions;
        var statistics: Statistics = .{
            .mean_tracking = finiteMeanOf(window.tracking),
            .mean_termination = finiteMeanOf(window.termination),
            .alive_value = window.aliveValue(),
        };
        for (window.ended) |ended| {
            statistics.episodes_ended += @intFromBool(ended);
        }
        var squares: f64 = 0;
        var median_sum: f64 = 0;
        for (0..decisions) |decision| {
            const first: usize = window.rowOf(decision, 0);
            const rows: []f32 = window.gradients[first * width ..][0 .. characters * width];
            const clip: ClipResult =
                clipRowsToMedian(rows, width, window.options.clip_ratio, window.norms, window.sorted_norms);
            statistics.clipped += clip.clipped;
            statistics.nonfinite += clip.nonfinite;
            statistics.largest_median_norm = @max(statistics.largest_median_norm, clip.median_norm);
            median_sum += clip.median_norm;
            for (rows) |number| {
                squares += @as(f64, number) * number;
            }
        }
        statistics.median_norm = @floatCast(median_sum / _f64(decisions));
        const rms: f64 = @sqrt(squares / _f64(window.rowCount()));
        statistics.gradient_rms = @floatCast(rms);
        const gradients_nonzero: bool = rms > 0;
        const rate_wanted: f64 = if (gradients_nonzero) window.options.target_step / rms else 0;
        // Not finite, or past f32's reach (a mean square of denormals): no step at all. A NaN compares false.
        const rate_fits: bool = rate_wanted <= floatMax(f32);
        const rate: f32 = if (rate_fits) @floatCast(rate_wanted) else 0;
        statistics.target_rate = rate;
        for (0..window.rowCount()) |row| {
            const gradient: []const f32 = rowNumbers(window.gradients, row, width);
            const policy_alone: []const f32 = rowNumbers(window.policy_alone, row, width);
            const target: []f32 = rowNumbers(window.targets, row, width);
            for (target, policy_alone, gradient) |*number, alone, slope| {
                number.* = alone + rate * slope;
            }
        }
        return statistics;
    }

    /// THE CRITIC's TARGETS (nablamimic_plan.md D6, step 2), into `targets`, [decision][character]: each decision's
    /// lambda-return over its piece (`pieceValueTargets`), from the window's own tracking and soft terminations - the
    /// numbers the objective weighs - and a critic's values: `start_values` of each decision's start state,
    /// [decision][character], and `end_values` of each character's state where the window ends (null: the constant,
    /// `aliveValue`). A piece whose episode ended inside the window ends on the constant, as the objective's does;
    /// without survival the terminations are read as zero.
    pub fn valueTargets(
        window: *Window,
        start_values: []const f32,
        end_values: ?[]const f32,
        lambda: f32,
        targets: []f32,
    ) void {
        assertf(window.isFull(), @src(), "a window's value targets after {d} of its decisions", .{window.kept});
        const characters: usize = window.sizes.characters;
        const sized: bool = start_values.len == window.rowCount() and targets.len == window.rowCount();
        assertf(sized, @src(), "{d} start values and {d} targets for {d} decisions", .{
            start_values.len,
            targets.len,
            window.rowCount(),
        });
        const decisions: usize = window.kept;
        const alive_value: f32 = window.aliveValue();
        const counts_survival: bool = window.options.counts_survival;
        const piece_tracking: []f32 = window.piece_numbers[0..decisions];
        const piece_terminations: []f32 = window.piece_numbers[decisions..][0..decisions];
        const piece_values_after: []f32 = window.piece_numbers[2 * decisions ..][0..decisions];
        const piece_targets: []f32 = window.piece_numbers[3 * decisions ..][0..decisions];
        for (0..characters) |character| {
            var first: usize = 0;
            while (first < decisions) {
                const last: usize = window.pieceLast(character, first);
                const count: usize = last + 1 - first;
                const ends_with_window: bool = window.pieceEndsWithWindow(character, last);
                var window_end_value: ?f32 = null;
                if (end_values) |values| {
                    if (ends_with_window) {
                        window_end_value = values[character];
                    }
                }
                const end_value: f32 = window.pieceEndValue(character, last, window_end_value, alive_value);
                for (0..count) |step| {
                    const row: usize = window.rowOf(first + step, character);
                    piece_tracking[step] = window.tracking[row];
                    piece_terminations[step] = if (counts_survival) window.termination[row] else 0;
                    const is_last: bool = step + 1 == count;
                    if (is_last) {
                        piece_values_after[step] = end_value;
                    } else {
                        piece_values_after[step] = start_values[window.rowOf(first + step + 1, character)];
                    }
                }
                pieceValueTargets(
                    piece_tracking[0..count],
                    piece_terminations[0..count],
                    piece_values_after[0..count],
                    end_value,
                    window.options.discount,
                    lambda,
                    piece_targets[0..count],
                );
                for (0..count) |step| {
                    targets[window.rowOf(first + step, character)] = piece_targets[step];
                }
                first = last + 1;
            }
        }
    }
};

test "robot_track_gradient: the per-sample clip - a row past three medians brought back onto them, the rest kept" {
    // The doc's rows, of norms 1, 2, 3 and 40 along different numbers: the median is 2.5 (between 2 and 3), the bound
    // 7.5; the last row is scaled onto it, its direction kept, the others are not touched. A row with a NaN is zeroed
    // and counted, and counts as a zero in the median.
    const width: usize = 2;
    var gradients: [8]f32 = .{ 1, 0, 0, 2, 3, 0, 24, 32 };
    var norms: [4]f32 = undefined;
    var sorted: [4]f32 = undefined;
    const clip: ClipResult = clipRowsToMedian(&gradients, width, 3.0, &norms, &sorted);
    try expectEqual(@as(f32, 2.5), clip.median_norm);
    try expectEqual(@as(u32, 1), clip.clipped);
    try expectEqual(@as(u32, 0), clip.nonfinite);
    try expectEqual(@as(f32, 1), gradients[0]);
    try expectEqual(@as(f32, 2), gradients[3]);
    try expectEqual(@as(f32, 3), gradients[4]);
    try expectApproxEqRel(@as(f32, 4.5), gradients[6], 1.0e-6);
    try expectApproxEqRel(@as(f32, 6.0), gradients[7], 1.0e-6);
    var broken: [8]f32 = .{ 1, 0, nan(f32), 2, 3, 0, 5, 0 };
    const broken_clip: ClipResult = clipRowsToMedian(&broken, width, 3.0, &norms, &sorted);
    try expectEqual(@as(u32, 1), broken_clip.nonfinite);
    try expectEqual(@as(f32, 0), broken[2]);
    try expectEqual(@as(f32, 0), broken[3]);
    // Norms 1, 0, 3, 5: the median 2, the bound 6 - none past it.
    try expectEqual(@as(f32, 2), broken_clip.median_norm);
    try expectEqual(@as(u32, 0), broken_clip.clipped);
}

test "robot_track_gradient: a piece's weights - SuperMimic's survival over discounted tracking, by hand" {
    // `rbt.survivalOver`'s worked example read through a piece's steps: rewards 1, 2, 3 (already discounted),
    // terminations 0.1, 0.5, 0.2 and a value of 4 at the end give survivals 1, 0.9, 0.45 and termination gradients
    // -5.1, -5.58, -1.8; the survival at the end 0.36.
    const discounted: [3]f32 = .{ 1, 2, 3 };
    const terminations: [3]f32 = .{ 0.1, 0.5, 0.2 };
    var survivals: [3]f32 = undefined;
    var termination_gradients: [3]f32 = undefined;
    var tracking_weights: [3]f32 = undefined;
    const steps: PieceSteps = .{
        .discounted = &discounted,
        .terminations = &terminations,
        .survivals = &survivals,
        .termination_gradients = &termination_gradients,
        .tracking_weights = &tracking_weights,
    };
    const alive: f32 = rbt.survivalOver(PieceSteps, steps, 4.0);
    try expectApproxEqAbs(@as(f32, 0.36), alive, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 1.0), survivals[0], 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.9), survivals[1], 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.45), survivals[2], 1.0e-6);
    try expectApproxEqAbs(@as(f32, -5.1), termination_gradients[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, -5.58), termination_gradients[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, -1.8), termination_gradients[2], 1.0e-5);
    // THE PIECE's WEIGHTS (`rbt.pieceWeightsOver`, the CPU's and the device's one rule), the same steps at a discount
    // of 0.5 and an end value of 4: bootstrapped at 0.5^3 x 4 = 0.5, the walk back R = 3.7, 3.4, 0.5 gives termination
    // gradients -3.7, -3.06, -0.225; the tracking weights are the survivals at the discount from the piece's first: 1,
    // 0.45, 0.1125. Where a fall does not count, the termination weights are none.
    const discount: f32 = 0.5;
    const end_value: f32 = 4.0;
    const piece_alive: f32 = rbt.pieceWeightsOver(PieceSteps, steps, discount, end_value, true);
    try expectApproxEqAbs(@as(f32, 0.36), piece_alive, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 1.0), tracking_weights[0], 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.45), tracking_weights[1], 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.1125), tracking_weights[2], 1.0e-6);
    try expectApproxEqAbs(@as(f32, -3.7), termination_gradients[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, -3.06), termination_gradients[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, -0.225), termination_gradients[2], 1.0e-5);
    _ = rbt.pieceWeightsOver(PieceSteps, steps, discount, end_value, false);
    for (termination_gradients) |weight| {
        try expectEqual(@as(f32, 0), weight);
    }
}

test "robot_track_gradient: the reward's action rate through the blend - its walk back against differences (D16)" {
    // BY HAND first: one decision whose choice is given as it is (a share of 1), its rate's weight -0.1 at a tracking
    // weight of 1 - the choice's slope 2 x -0.1 x (given - before) on each number, and the action given before takes
    // the opposite.
    const lone_given: [2]f32 = .{ 0.5, -0.25 };
    const lone_before: [2]f32 = .{ 0.25, 0.5 };
    var lone_bar: [2]f32 = .{ 0, 0 };
    var lone_slope: [2]f32 = .{ 0, 0 };
    const as_given: track.DecisionShares = .{ .offsets = 1, .stiffnesses = 1 };
    actionRateStepBackward(&lone_given, &lone_before, -0.1, as_given, 1, &lone_bar, &lone_slope);
    try expectApproxEqAbs(@as(f32, -0.05), lone_slope[0], 1.0e-7);
    try expectApproxEqAbs(@as(f32, 0.15), lone_slope[1], 1.0e-7);
    try expectApproxEqAbs(@as(f32, 0.05), lone_bar[0], 1.0e-7);
    try expectApproxEqAbs(@as(f32, -0.15), lone_bar[1], 1.0e-7);
    // AGAINST DIFFERENCES: five decisions of four numbers - two joints' offsets blended at 0.25, two stiffnesses at
    // 0.5 - one character whose episode ends at decision 1, so decision 2 begins again from the action zero; the
    // window's first decision blends into an action given before the window. The objective
    //
    //     J = sum_k T_k w sum (given_k - given_before_k)^2,   given_k = s chosen_k + (1 - s) given_before_k
    //
    // is taken again in f64 with each choice moved both ways; its central difference is the walk back's slope.
    const decisions: usize = 5;
    const width: usize = 4;
    const joint_numbers: usize = 2;
    const shares: track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    const weight: f32 = -0.1;
    const tracking_weights: [decisions]f32 = .{ 1.0, 0.9, 0.8, 0.7, 0.6 };
    const episode_began: [decisions]bool = .{ true, false, true, false, false };
    const before_window: [width]f32 = .{ 0.3, -0.2, 0.6, 0.1 };
    var chosen: [decisions * width]f32 = undefined;
    for (&chosen, 0..) |*number, index| {
        number.* = 0.7 * @sin(1.3 * _f32(index) + 0.4);
    }
    const Objective = struct {
        fn blendedInto(
            choices: []const f32,
            start: []const f32,
            began: []const bool,
            blend: track.DecisionShares,
            offset_count: usize,
            out_given: []f64,
            out_before: []f64,
        ) void {
            const number_count: usize = start.len;
            for (0..began.len) |decision| {
                for (0..number_count) |number| {
                    const place: usize = decision * number_count + number;
                    const share: f64 = blend.of(number, offset_count);
                    const before: f64 = if (decision == 0)
                        start[number]
                    else if (began[decision])
                        0
                    else
                        out_given[place - number_count];
                    out_before[place] = before;
                    out_given[place] = share * choices[place] + (1.0 - share) * before;
                }
            }
        }

        fn of(
            choices: []const f32,
            start: []const f32,
            began: []const bool,
            blend: track.DecisionShares,
            offset_count: usize,
            weights: []const f32,
            rate_weight: f32,
        ) f64 {
            var given: [5 * 4]f64 = undefined;
            var given_before: [5 * 4]f64 = undefined;
            blendedInto(choices, start, began, blend, offset_count, &given, &given_before);
            var total: f64 = 0;
            for (given, given_before, 0..) |number, number_before, place| {
                const change: f64 = number - number_before;
                total += weights[place / start.len] * rate_weight * change * change;
            }
            return total;
        }
    };
    // The walk back, last decision first, the given actions those the blend gives.
    var given_f64: [decisions * width]f64 = undefined;
    var before_f64: [decisions * width]f64 = undefined;
    Objective.blendedInto(&chosen, &before_window, &episode_began, shares, joint_numbers, &given_f64, &before_f64);
    var given: [decisions * width]f32 = undefined;
    var given_before: [decisions * width]f32 = undefined;
    for (&given, &given_before, given_f64, before_f64) |*number, *number_before, wide, wide_before| {
        number.* = @floatCast(wide);
        number_before.* = @floatCast(wide_before);
    }
    var slopes: [decisions * width]f32 = @splat(0);
    var given_bar: [width]f32 = @splat(0);
    var decision: usize = decisions;
    while (decision > 0) {
        decision -= 1;
        const numbers_first: usize = decision * width;
        actionRateStepBackward(
            given[numbers_first..][0..width],
            given_before[numbers_first..][0..width],
            weight * tracking_weights[decision],
            shares,
            joint_numbers,
            &given_bar,
            slopes[numbers_first..][0..width],
        );
        if (episode_began[decision]) {
            given_bar = @splat(0);
        }
    }
    // The objective is quadratic in the choices, so a central difference is exact but for rounding - divided by the
    // step the f32 choice actually took, not the step asked for.
    const step_size: f32 = 1.0e-3;
    var moved: [decisions * width]f32 = chosen;
    var largest_slope: f32 = 0;
    for (0..decisions * width) |place| {
        const up_choice: f32 = chosen[place] + step_size;
        const down_choice: f32 = chosen[place] - step_size;
        moved[place] = up_choice;
        const up: f64 =
            Objective.of(&moved, &before_window, &episode_began, shares, joint_numbers, &tracking_weights, weight);
        moved[place] = down_choice;
        const down: f64 =
            Objective.of(&moved, &before_window, &episode_began, shares, joint_numbers, &tracking_weights, weight);
        moved[place] = chosen[place];
        const step_taken: f64 = @as(f64, up_choice) - @as(f64, down_choice);
        const difference: f64 = (up - down) / step_taken;
        try expectApproxEqAbs(_f32(difference), slopes[place], 2.0e-5);
        largest_slope = @max(largest_slope, @abs(slopes[place]));
    }
    // The slopes are not all near zero: the comparison above had something to find.
    try expect(largest_slope > 1.0e-2);
}

test "robot_track_gradient: the finite mean - a broken character's decision left out, not let through" {
    // A window's tracking with one character's decision broken (NaN) and one gone to infinity: the mean is the other
    // three's, 2; with none finite it is 0. A plain mean would be NaN, and so would every piece's value and gradient.
    const tracking: [5]f32 = .{ 1, nan(f32), 2, inf(f32), 3 };
    try expectEqual(@as(f32, 2), finiteMeanOf(&tracking));
    const broken: [2]f32 = .{ nan(f32), nan(f32) };
    try expectEqual(@as(f32, 0), finiteMeanOf(&broken));
}

test "robot_track_gradient: a piece's value targets - lambda-returns over tracking and survival, by hand" {
    // The piece's weights' test's piece - tracking 1, 2, 3, terminations 0.1, 0.5, 0.2 - at a discount of 0.9, the
    // critic's values after each decision 20, 30 and an end of 40 (`pieceValueTargets`' worked example), at three
    // lambdas: a half (the example), 0 (one step and the critic's next value: 17.2, 15.5, 31.8) and 1 (the piece's
    // discounted tracking at its survival, and the end's value: 14.2111, 16.31, 31.8).
    const tracking: [3]f32 = .{ 1, 2, 3 };
    const terminations: [3]f32 = .{ 0.1, 0.5, 0.2 };
    const values_after: [3]f32 = .{ 20, 30, 40 };
    var targets: [3]f32 = undefined;
    const expected = [3][3]f32{
        .{ 15.541525, 15.905, 31.8 },
        .{ 17.2, 15.5, 31.8 },
        .{ 14.2111, 16.31, 31.8 },
    };
    for ([3]f32{ 0.5, 0.0, 1.0 }, expected) |lambda, wanted| {
        pieceValueTargets(&tracking, &terminations, &values_after, 40, 0.9, lambda, &targets);
        for (wanted, targets) |want, got| {
            try expectApproxEqAbs(want, got, 1.0e-4);
        }
    }
}

test "robot_track_gradient: a piece's lambda-return weights - by hand, and pieceWeightsOver's at lambda 1 (D30a)" {
    // `pieceValueTargets`' piece - tracking 1, 2, 3, terminations 0.1, 0.5, 0.2, discount 0.9, the values after each
    // decision 20 and 30, an end of 40 - at every lambda a half: the weights worked by hand in `lambdaPieceWeights`'
    // doc, and G_0 made again from the tracking and the values at their weights.
    const tracking: [3]f32 = .{ 1, 2, 3 };
    const terminations: [3]f32 = .{ 0.1, 0.5, 0.2 };
    const values_after: [3]f32 = .{ 20, 30, 0 };
    const halves: [3]f32 = .{ 0.5, 0.5, 0.5 };
    const end_value: f32 = 40;
    const discount: f32 = 0.9;
    var tracking_weights: [3]f32 = undefined;
    var value_weights: [3]f32 = undefined;
    var termination_weights: [3]f32 = undefined;
    const first_return: f32 = lambdaPieceWeights(
        &tracking,
        &terminations,
        &values_after,
        &halves,
        end_value,
        discount,
        &tracking_weights,
        &value_weights,
        &termination_weights,
    );
    const tolerance: f32 = 1.0e-5;
    try expectApproxEqAbs(@as(f32, 15.541525), first_return, tolerance);
    const wanted_tracking: [3]f32 = .{ 1, 0.405, 0.091125 };
    const wanted_values: [3]f32 = .{ 0.405, 0.091125, 0.06561 };
    const wanted_terminations: [3]f32 = .{ -16.15725, -11.26305, -3.2805 };
    for (0..3) |step| {
        try expectApproxEqAbs(wanted_tracking[step], tracking_weights[step], tolerance);
        try expectApproxEqAbs(wanted_values[step], value_weights[step], tolerance);
        try expectApproxEqAbs(wanted_terminations[step], termination_weights[step], tolerance);
    }
    var made_again: f32 = 0;
    for (0..3) |step| {
        const is_last: bool = step == 2;
        const value_there: f32 = if (is_last) end_value else values_after[step];
        made_again += tracking_weights[step] * tracking[step] + value_weights[step] * value_there;
    }
    try expectApproxEqAbs(first_return, made_again, tolerance);
    // At every lambda 1: `rbt.pieceWeightsOver`'s weights on the same piece - the tracking at its survival and
    // discount, the terminations' gradients - and the end's value at the survival and discount past the last decision.
    const ones: [3]f32 = .{ 1, 1, 1 };
    _ = lambdaPieceWeights(
        &tracking,
        &terminations,
        &values_after,
        &ones,
        end_value,
        discount,
        &tracking_weights,
        &value_weights,
        &termination_weights,
    );
    var discounted: [3]f32 = undefined;
    for (&discounted, tracking, 0..) |*number, earned, step| {
        number.* = pow(discount, _f32(step)) * earned;
    }
    var survivals: [3]f32 = undefined;
    var survival_gradients: [3]f32 = undefined;
    var survival_weights: [3]f32 = undefined;
    const steps: PieceSteps = .{
        .discounted = &discounted,
        .terminations = &terminations,
        .survivals = &survivals,
        .termination_gradients = &survival_gradients,
        .tracking_weights = &survival_weights,
    };
    const alive_past_end: f32 = rbt.pieceWeightsOver(PieceSteps, steps, discount, end_value, true);
    for (0..3) |step| {
        try expectApproxEqAbs(survival_weights[step], tracking_weights[step], tolerance);
        try expectApproxEqAbs(survival_gradients[step], termination_weights[step], 1.0e-4);
    }
    try expectApproxEqAbs(alive_past_end * pow(discount, 3), value_weights[2], tolerance);
    try expectEqual(@as(f32, 0), value_weights[0]);
    try expectEqual(@as(f32, 0), value_weights[1]);
}
