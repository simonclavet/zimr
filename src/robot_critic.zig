//! robot_critic - THE CRITIC OF THE POLICY's CONDITION, ON THE HOST (dynaflow_plan.md 5.7, D8 and DF5;
//! nablamimic_plan.md D6, step 1): what a state is worth under the policy, read from what the policy reads.
//!
//! WHAT IT READS. The policy's condition: its goal - the reference a decision ahead, with the root target - and its
//! state, both as the policy reads them (`robot_track_resident.supertrackFeaturesInto`); the action given before is
//! left out. The value of a state under the policy is a property of the state and of the reference it tracks (the
//! paper's V(s, S_ref)), and the condition holds both.
//!
//! WHAT IT IS FOR. The simulator's gradient's window (`robot_track_gradient.Window`) values the end of each
//! character's piece that ends with the window, its episode going on. Without a critic that value is a constant, the
//! same for every state (`Window.aliveValue`). With one it is V of the state there, and V's gradient in that state -
//! its input gradient, taken to the joints by `supertrackConditionBackward` - steers the window's choices toward
//! states worth more after the window: the objective sees past its own end. A round of the learner
//! (`robot_track_resident.Resident.trainOnSimulatorGradient`):
//!
//!     the window rolled                                   the learner's acting
//!     each character's condition at the window's end      V and its input gradient (`valuesAndGradients`), then to
//!                                                         the joints: `robot_track_gradient.EndValues`
//!     the window walked back with them                    `Window.backward`
//!     each decision's start condition                     V (`values`)
//!     the lambda-returns                                  `Window.valueTargets`, from those values
//!     the critic fit to them                              `fit`
//!
//! ITS VALUE IS BOUNDED ON THE SIDE THE POLICY PUSHES (dynaflow_plan.md 5.7, learned on the toy, DF0). The policy
//! improves through V: wherever the fit leaves V above what any motion can earn, the gradient finds that hole, not a
//! motion. One decision's tracking is at most beta (`rbt.SuperMimicScales.maxStepTracking`: every term at 1), so a
//! state is worth at most the CEILING, beta / (1 - discount), and V is written below it:
//!
//!     V(c) = ceiling x (1 - softplus(network(c)))
//!
//! The softplus of the network's output is the state's SHORTFALL: the share of the ceiling it falls short of, never
//! below 0. It is a number of order one whatever the reward's scale - a character earning 60% of the most it could
//! falls short by 0.4 - and it is what the fit regresses. In V's own units the targets would be hundreds (SuperMimic's
//! beta of 5 at a discount of 0.983: a ceiling of 294), and a network whose output moves a few hundredths a step
//! would spend its first thousands of steps only reaching their scale.
//!
//! A FRESH CRITIC IS THE WINDOW's CONSTANT. Its head's weights start at zero (`Mlp.Spec.zero_last`), so V is the same
//! for every state and its gradient is zero; before its first round its head's bias is set so that this one value is
//! the window's own constant (`startAt`, `robot_track_gradient.Window.aliveValue`). The first window then walks back
//! exactly as with no critic, and the fit gives V its shape from there. Left at softplus(0) = ln 2, a fresh critic
//! values every state at 31% of the ceiling - 90 on Geno's test, where the constant is 286 (Dec 17) - and TD climbs
//! about 5 a round of four decisions toward the truth: dozens of rounds in which the window's end is worth a third of
//! what being alive is, and a fall costs a third of what it should.
//!
//! THE NETWORK. nablaMimic's size, 256 then 128 (`Options.hidden_widths`), each hidden layer normed - dense, layer
//! norm, SiLU (zimrnum's `NormedDense`) - then a plain head. Its own Adam, each step's gradient norm clipped over
//! every parameter at once (`zn.clipGradNorm`). The condition enters as the policy reads it, already normalised: the
//! critic has no normaliser of its own.
//!
//! THE FIT. TD(lambda): each round's window gives every decision's lambda-return (`Window.valueTargets`, lambda 0.95,
//! from the critic's own values before this round's fit). The critic is regressed onto them in shortfall units:
//! `Options.epochs` passes over the window's rows, each pass cut into `Options.minibatches` shuffled minibatches. A
//! row whose condition or target is not finite - a character whose physics broke - is left out.
//!
//! THREE PASSES, EACH RECORDED ONCE. zimrnum's tape fixes its shapes when it is recorded, and replays them with new
//! numbers (`Graph.recompute`). The critic records three: the window's rows (`values`), the characters at the window's
//! end (`valuesAndGradients`) and a minibatch (`fit`). All three read the same tensors - the fit's binds them as
//! trained, the other two as frozen, read live - so each replay sees the fit's latest step.
//!
//! ON THE HOST, FOR NOW (dynaflow_plan.md, DF5's journal). The window, its targets and the road to the joints are
//! host code; the critic beside them costs no device round trip in the middle of a round's walk back, and needs no
//! new kernel for its ceiling. A device's critic - the kit's, for the device's learner (N4, DF11) - would be these
//! three calls over the same rows.

const std = @import("std");
const zm = @import("zm");
const inf = zm.inf;
const ln2 = zm.ln2;
const nan = zm.nan;
const zn = @import("zn");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const Var = zn.Var;
const Graph = zn.Graph(f32);
const Tensor = zn.Tensor(f32);
const Mlp = zn.Mlp(f32);
const Optimizer = zn.Optimizer(f32);
const isFinite = zm.isFinite;
const floatMax = zm.floatMax;
const assertf = zm.assertf;
const _f64 = zm._f64;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

/// THE CRITIC's SETTINGS - numbers alone, so that a learner's state file can hold them
/// (`robot_track_resident.SimulatorGradient.critic_options`).
pub const Options = struct {
    /// The hidden layers' widths: nablaMimic's critic's.
    hidden_widths: [2]u32 = .{ 256, 128 },
    /// Adam's rate.
    learning_rate: f32 = 3.0e-4,
    /// Each round's fit: its passes over the window's rows, and the minibatches each pass is cut into.
    epochs: u32 = 5,
    minibatches: u32 = 4,
    /// The targets' lambda (`robot_track_gradient.Window.valueTargets`).
    lambda: f32 = 0.95,
    /// The gradient's norm, over every parameter at once, above which a step is scaled down onto it.
    gradient_clip: f32 = 1.0,
};

/// HOW MANY ROWS THE CRITIC READS AT ONCE, AND HOW WIDE THEY ARE: fixed when it is made, since each pass is recorded
/// once (this file's head).
pub const Sizes = struct {
    /// A condition's numbers (`robot_track_gradient.Sizes.condition_width`).
    condition_width: usize,
    /// The rows valued and fit each round: a window's decisions times its characters.
    window_rows: usize,
    /// The rows valued with their gradients: the characters, at the window's end.
    end_rows: usize,
};

/// WHAT A ROUND's FIT FOUND (`ConditionCritic.fit`), for the log. The losses are mean squared errors in shortfall
/// units, each its minibatch's before that minibatch's step: the first is where the round's fit started from, the last
/// where it ended.
pub const FitReport = struct {
    first_loss: f32 = 0,
    last_loss: f32 = 0,
    /// The rows learned from, and those left out (a condition or target not finite).
    rows_used: u32 = 0,
    rows_left_out: u32 = 0,
    /// The largest gradient norm over the fit's steps, before the clip.
    largest_gradient_norm: f32 = 0,
};

/// Whether every number of `numbers` is finite.
pub fn allFinite(numbers: []const f32) bool {
    for (numbers) |number| {
        if (!isFinite(number)) {
            return false;
        }
    }
    return true;
}

/// THE SHARE OF `targets`' SPREAD THAT `values` EXPLAIN (robotgpu_plan.md v9's D30a, piece 5): 1 less the values'
/// squared errors over the targets' squared spread about their mean, over the rows where both numbers are finite - 1 a
/// perfect fit, 0 no better than the targets' mean, below 0 worse than it. 0 where fewer than two rows are finite or
/// the targets do not spread. Worked: targets 1, 2, 3, 4 and values 1, 2, 3, 3 - squared errors 1, spread 5: 0.8.
pub fn explainedVariance(values: []const f32, targets: []const f32) f32 {
    assertf(values.len == targets.len, @src(), "{d} values for {d} targets", .{ values.len, targets.len });
    var count: usize = 0;
    var target_sum: f64 = 0;
    for (values, targets) |value, target| {
        const both_finite: bool = isFinite(value) and isFinite(target);
        if (both_finite) {
            count += 1;
            target_sum += target;
        }
    }
    if (count < 2) {
        return 0;
    }
    const target_mean: f64 = target_sum / _f64(count);
    var squared_errors: f64 = 0;
    var squared_spread: f64 = 0;
    for (values, targets) |value, target| {
        const both_finite: bool = isFinite(value) and isFinite(target);
        if (both_finite) {
            const miss: f64 = _f64(value) - _f64(target);
            const off_mean: f64 = _f64(target) - target_mean;
            squared_errors += miss * miss;
            squared_spread += off_mean * off_mean;
        }
    }
    if (squared_spread == 0) {
        return 0;
    }
    return @floatCast(1 - squared_errors / squared_spread);
}

/// ONE PASS OF THE NETWORK OVER A FIXED NUMBER OF ROWS, recorded once and replayed for each new set of rows: the
/// rows' conditions in, each row's shortfall out, and the shortfalls' sum. The network's tensors enter frozen - read
/// live, so a replay sees the fit's latest step - and the conditions as a parameter, so a backward of the sum leaves
/// each row's input gradient. No row reads another (each layer norm is its own row's), so the sum's gradient in a
/// row's condition is that row's own shortfall's.
const Pass = struct {
    graph: Graph,
    row_count: usize,
    conditions: Var,
    shortfalls: Var,
    shortfall_sum: Var,

    fn init(
        arena: Allocator,
        scratch_parent: Allocator,
        network: Mlp,
        row_count: usize,
    ) !Pass {
        var graph: Graph = .init(arena);
        graph.useScratchAllocator(scratch_parent);
        const frozen: []Var = try network.bind(&graph, .frozen, arena);
        const conditions_tensor: Tensor = try .alloc(arena, &.{ row_count, network.spec.input });
        conditions_tensor.fill(0);
        const conditions: Var = try graph.parameter(conditions_tensor);
        const raw: Var = try network.apply(&graph, frozen, conditions, null);
        const shortfalls: Var = try graph.softplus(raw);
        // The [rows, 1] column laid on its side, then summed across: one number, as a backward asks.
        const shortfalls_as_one_row: Var = try graph.transpose(shortfalls);
        const shortfall_sum: Var = try graph.reduceRows(shortfalls_as_one_row, .sum);
        const pass: Pass = .{
            .graph = graph,
            .row_count = row_count,
            .conditions = conditions,
            .shortfalls = shortfalls,
            .shortfall_sum = shortfall_sum,
        };
        return pass;
    }

    /// The network over `conditions`, `row_count` rows of the condition's width.
    fn evaluate(pass: *Pass, conditions: []const f32) !void {
        const inputs: []f32 = pass.graph.valueOf(pass.conditions).data;
        assertf(conditions.len == inputs.len, @src(), "the critic's pass reads {d} numbers, given {d}", .{
            inputs.len,
            conditions.len,
        });
        @memcpy(inputs, conditions);
        try pass.graph.recompute();
    }

    /// Each row's shortfall, from the last `evaluate`.
    fn shortfallsNow(pass: *const Pass) []const f32 {
        return pass.graph.valueOf(pass.shortfalls).data[0..pass.row_count];
    }
};

/// THE FIT's PASS (`ConditionCritic.fit`): a minibatch's conditions and target shortfalls in, the mean squared error
/// out, the network's tensors bound as trained, and the Adam that steps them.
const FitPass = struct {
    graph: Graph,
    row_count: usize,
    conditions: Var,
    target_shortfalls: Var,
    loss: Var,
    trained: []Var,
    optimizer: Optimizer,

    fn init(
        arena: Allocator,
        scratch_parent: Allocator,
        network: Mlp,
        row_count: usize,
        learning_rate: f32,
    ) !FitPass {
        var graph: Graph = .init(arena);
        graph.useScratchAllocator(scratch_parent);
        const trained: []Var = try network.bind(&graph, .trained, arena);
        const conditions_tensor: Tensor = try .alloc(arena, &.{ row_count, network.spec.input });
        conditions_tensor.fill(0);
        const targets_tensor: Tensor = try .alloc(arena, &.{ row_count, 1 });
        targets_tensor.fill(0);
        const conditions: Var = try graph.constant(conditions_tensor);
        const target_shortfalls: Var = try graph.constant(targets_tensor);
        const raw: Var = try network.apply(&graph, trained, conditions, null);
        const shortfalls: Var = try graph.softplus(raw);
        const loss: Var = try graph.mseLoss(shortfalls, target_shortfalls);
        const adam: zn.Adam = .{ .rate = learning_rate };
        const optimizer: Optimizer = try .init(arena, &graph, trained, .{ .adam = adam });
        const pass: FitPass = .{
            .graph = graph,
            .row_count = row_count,
            .conditions = conditions,
            .target_shortfalls = target_shortfalls,
            .loss = loss,
            .trained = trained,
            .optimizer = optimizer,
        };
        return pass;
    }
};

/// THE CRITIC (this file's head): the network, its three passes, and the rows a fit learns from.
pub const ConditionCritic = struct {
    gpa: Allocator,
    options: Options,
    sizes: Sizes,
    /// The most a state can be worth: one decision's most tracking, earned for ever at the discount.
    ceiling: f32,
    /// The widths the network's spec points at.
    hidden_widths: [2]usize,
    network: Mlp,
    /// The network's tensors, the passes' tapes and the optimiser's moments, freed together.
    arena: ArenaAllocator,
    window_pass: Pass,
    end_pass: Pass,
    fit_pass: FitPass,
    /// The window's rows a fit learns from, shuffled at each of its passes.
    usable_rows: []u32,
    /// The fits taken that learned from some row: none, the critic is fresh (`startAt`).
    fit_count: u64 = 0,

    /// A critic of conditions `sizes` wide, valuing at most `ceiling` (`ceilingOf`), its network drawn from `seed`.
    /// Memory: `gpa`'s, freed by `deinit`.
    pub fn init(
        gpa: Allocator,
        sizes: Sizes,
        options: Options,
        ceiling: f32,
        seed: u32,
    ) !*ConditionCritic {
        const ceiling_usable: bool = isFinite(ceiling) and ceiling > 0;
        assertf(ceiling_usable, @src(), "a critic's ceiling of {d}: finite and above 0", .{ceiling});
        const minibatches_fit: bool = options.epochs > 0 and options.minibatches > 0 and
            sizes.window_rows >= options.minibatches and sizes.end_rows > 0 and sizes.condition_width > 0;
        assertf(minibatches_fit, @src(), "a critic of {d} epochs and {d} minibatches over {d} rows, {d} end rows", .{
            options.epochs,
            options.minibatches,
            sizes.window_rows,
            sizes.end_rows,
        });
        const critic: *ConditionCritic = try gpa.create(ConditionCritic);
        errdefer gpa.destroy(critic);
        critic.* = .{
            .gpa = gpa,
            .options = options,
            .sizes = sizes,
            .ceiling = ceiling,
            .hidden_widths = .{ options.hidden_widths[0], options.hidden_widths[1] },
            .network = undefined,
            .arena = ArenaAllocator.init(gpa),
            .window_pass = undefined,
            .end_pass = undefined,
            .fit_pass = undefined,
            .usable_rows = &.{},
        };
        errdefer critic.arena.deinit();
        const arena: Allocator = critic.arena.allocator();
        const spec: Mlp.Spec = .{
            .input = sizes.condition_width,
            .hidden = &critic.hidden_widths,
            .output = 1,
            .hidden_activation = .silu,
            .zero_last = true,
        };
        const network_rng: zn.Rng = .init(seed);
        critic.network = try Mlp.init(arena, network_rng, spec);
        critic.window_pass = try Pass.init(arena, gpa, critic.network, sizes.window_rows);
        errdefer critic.window_pass.graph.deinitScratch();
        critic.end_pass = try Pass.init(arena, gpa, critic.network, sizes.end_rows);
        errdefer critic.end_pass.graph.deinitScratch();
        const minibatch_rows: usize = sizes.window_rows / options.minibatches;
        critic.fit_pass = try FitPass.init(arena, gpa, critic.network, minibatch_rows, options.learning_rate);
        errdefer critic.fit_pass.graph.deinitScratch();
        critic.usable_rows = try arena.alloc(u32, sizes.window_rows);
        return critic;
    }

    pub fn deinit(critic: *ConditionCritic) void {
        const gpa: Allocator = critic.gpa;
        critic.fit_pass.graph.deinitScratch();
        critic.end_pass.graph.deinitScratch();
        critic.window_pass.graph.deinitScratch();
        critic.arena.deinit();
        gpa.destroy(critic);
    }

    /// THE CEILING for a decision's tracking of at most `most_tracking` (`rbt.SuperMimicScales.maxStepTracking`)
    /// counted at `discount`: earned at every decision for ever, most_tracking / (1 - discount).
    pub fn ceilingOf(most_tracking: f32, discount: f32) f32 {
        const discount_usable: bool = discount >= 0 and discount < 1;
        assertf(discount_usable, @src(), "a critic's ceiling at a discount of {d}: in [0, 1)", .{discount});
        return most_tracking / (1.0 - discount);
    }

    /// Whether no fit has been taken: the head's weights still zero, V the same for every state.
    pub fn isFresh(critic: *const ConditionCritic) bool {
        return critic.fit_count == 0;
    }

    /// A FRESH CRITIC STARTED AT `value` FOR EVERY STATE (this file's head): its head's bias set so that the shortfall
    /// is (ceiling - value) / ceiling - the softplus's inverse, ln(e^s - 1) - its weights left at zero. A value at or
    /// past the ceiling is held just below it, where a softplus can still reach.
    pub fn startAt(critic: *ConditionCritic, value: f32) void {
        assertf(critic.isFresh(), @src(), "a critic started after {d} fits", .{critic.fit_count});
        assertf(isFinite(value), @src(), "a critic started at {d}", .{value});
        const smallest_shortfall: f64 = 1.0e-4;
        const shortfall: f64 = @max(1.0 - @as(f64, value) / @as(f64, critic.ceiling), smallest_shortfall);
        const head_bias: f64 = zm.ln(zm.expm1(shortfall));
        switch (critic.network.last) {
            .plain => |head| head.bias.fill(@floatCast(head_bias)),
            .normed => unreachable,
        }
    }

    /// How many tensors the network has: four in each of its two hidden layers, two in its head.
    const network_tensor_count: usize = 4 * 2 + 2;

    /// THE NETWORK's TENSORS in `Mlp.params`' order - each hidden layer's four, then the head's weight and bias - each
    /// dense from its store's start, as `Mlp.init` allocates them: what the critic's numbers are, end to end. The
    /// tensors share the network's storage: a number written through one is the network's.
    fn networkTensors(critic: *const ConditionCritic) [network_tensor_count]Tensor {
        const network: Mlp = critic.network;
        const counted: bool = network.hidden.len == 2 and network.tensorCount() == network_tensor_count;
        assertf(counted, @src(), "a critic of {d} hidden layers and {d} tensors", .{
            network.hidden.len,
            network.tensorCount(),
        });
        var tensors: [network_tensor_count]Tensor = undefined;
        for (network.hidden, 0..) |layer, layer_index| {
            tensors[layer_index * 4 ..][0..4].* = layer.tensors();
        }
        switch (network.last) {
            .plain => |head| tensors[8..10].* = .{ head.weight, head.bias },
            .normed => unreachable,
        }
        for (tensors) |tensor| {
            const is_dense: bool = tensor.base == 0 and tensor.isContiguous() and tensor.data.len == tensor.size();
            assertf(is_dense, @src(), "a critic's tensor of {d} numbers held as a view", .{tensor.size()});
        }
        return tensors;
    }

    /// HOW MANY NUMBERS THE NETWORK HOLDS: every tensor's (`copyNumbers`).
    pub fn numberCount(critic: *const ConditionCritic) usize {
        const tensors: [network_tensor_count]Tensor = critic.networkTensors();
        var count: usize = 0;
        for (tensors) |tensor| {
            count += tensor.data.len;
        }
        return count;
    }

    /// THE NETWORK's NUMBERS, every tensor's laid end to end in `Mlp.params`' order, into `out_numbers`
    /// (`numberCount` of them): what a run's file keeps of the critic, `setNumbers` reading them back.
    pub fn copyNumbers(critic: *const ConditionCritic, out_numbers: []f32) void {
        const count: usize = critic.numberCount();
        assertf(out_numbers.len == count, @src(), "a critic of {d} numbers copied into {d}", .{
            count,
            out_numbers.len,
        });
        const tensors: [network_tensor_count]Tensor = critic.networkTensors();
        var written: usize = 0;
        for (tensors) |tensor| {
            @memcpy(out_numbers[written..][0..tensor.data.len], tensor.data);
            written += tensor.data.len;
        }
    }

    /// A CRITIC CARRIED ON from a run's file: the network's numbers set from `numbers` (`copyNumbers`' layout, as
    /// many), and its fits counted `fit_count` - so a critic that had fit is not started again at the window's
    /// constant (`startAt`). The three passes read the network's own tensors, so each reads the numbers at once.
    /// Adam's moments are left as they are: in the fresh process a run is carried on in, zero, as a fresh critic's.
    pub fn setNumbers(
        critic: *ConditionCritic,
        numbers: []const f32,
        fit_count: u64,
    ) void {
        const count: usize = critic.numberCount();
        assertf(numbers.len == count, @src(), "a critic of {d} numbers set from {d}", .{ count, numbers.len });
        const tensors: [network_tensor_count]Tensor = critic.networkTensors();
        var read: usize = 0;
        for (tensors) |tensor| {
            @memcpy(tensor.data, numbers[read..][0..tensor.data.len]);
            read += tensor.data.len;
        }
        critic.fit_count = fit_count;
    }

    /// A value for a shortfall: V = ceiling x (1 - shortfall).
    fn valueOf(critic: *const ConditionCritic, shortfall: f32) f32 {
        return critic.ceiling * (1.0 - shortfall);
    }

    /// The shortfall a value is: (ceiling - V) / ceiling.
    fn shortfallOf(critic: *const ConditionCritic, value: f32) f32 {
        return 1.0 - value / critic.ceiling;
    }

    /// V of each of the window's rows of `conditions` ([row][condition], `Sizes.window_rows` rows) into `out_values`.
    pub fn values(
        critic: *ConditionCritic,
        conditions: []const f32,
        out_values: []f32,
    ) !void {
        const pass: *Pass = &critic.window_pass;
        assertf(out_values.len == pass.row_count, @src(), "{d} values for the window's {d} rows", .{
            out_values.len,
            pass.row_count,
        });
        try pass.evaluate(conditions);
        for (out_values, pass.shortfallsNow()) |*value, shortfall| {
            value.* = critic.valueOf(shortfall);
        }
    }

    /// V of each of the end's rows of `conditions` ([row][condition], `Sizes.end_rows` rows) into `out_values`, and
    /// V's gradient in each row's condition into `out_gradients`, laid as the conditions are. V is the ceiling less
    /// the ceiling's share the shortfall takes, so its gradient is the shortfall's times minus the ceiling.
    pub fn valuesAndGradients(
        critic: *ConditionCritic,
        conditions: []const f32,
        out_values: []f32,
        out_gradients: []f32,
    ) !void {
        const pass: *Pass = &critic.end_pass;
        const sized: bool = out_values.len == pass.row_count and out_gradients.len == conditions.len;
        assertf(sized, @src(), "{d} values and {d} gradients for the end's {d} rows of {d} numbers", .{
            out_values.len,
            out_gradients.len,
            pass.row_count,
            conditions.len,
        });
        try pass.evaluate(conditions);
        try pass.graph.backward(pass.shortfall_sum);
        const shortfall_gradients: Tensor = try pass.graph.gradOf(pass.conditions);
        for (out_gradients, shortfall_gradients.data[0..out_gradients.len]) |*value_slope, shortfall_slope| {
            value_slope.* = -critic.ceiling * shortfall_slope;
        }
        for (out_values, pass.shortfallsNow()) |*value, shortfall| {
            value.* = critic.valueOf(shortfall);
        }
    }

    /// THE CRITIC FIT TO `targets` (this file's head, THE FIT): `targets` of the window's rows of `conditions`, a value
    /// each, laid as `values` reads them. Each of `Options.epochs` passes shuffles the usable rows with `random` and
    /// cuts them into `Options.minibatches` minibatches of the fit's pass's rows - wrapping round where fewer rows are
    /// usable than the minibatches hold - and takes one Adam step on each: the mean squared error of the shortfalls,
    /// its gradient's norm clipped.
    pub fn fit(
        critic: *ConditionCritic,
        conditions: []const f32,
        targets: []const f32,
        random: Random,
    ) !FitReport {
        const width: usize = critic.sizes.condition_width;
        const window_rows: usize = critic.sizes.window_rows;
        const sized: bool = conditions.len == window_rows * width and targets.len == window_rows;
        assertf(sized, @src(), "a fit of {d} rows of {d} numbers, given {d} numbers and {d} targets", .{
            window_rows,
            width,
            conditions.len,
            targets.len,
        });
        var report: FitReport = .{};
        // A row whose target or condition is not finite would make every weight it reaches not finite.
        var usable_count: usize = 0;
        for (0..window_rows) |row| {
            const condition: []const f32 = conditions[row * width ..][0..width];
            const usable: bool = isFinite(targets[row]) and allFinite(condition);
            if (usable) {
                critic.usable_rows[usable_count] = @intCast(row);
                usable_count += 1;
            }
        }
        report.rows_used = @intCast(usable_count);
        report.rows_left_out = @intCast(window_rows - usable_count);
        if (usable_count == 0) {
            return report;
        }
        critic.fit_count += 1;
        const usable_rows: []u32 = critic.usable_rows[0..usable_count];
        const pass: *FitPass = &critic.fit_pass;
        const minibatch_rows: usize = pass.row_count;
        const pass_conditions: []f32 = pass.graph.valueOf(pass.conditions).data;
        const pass_targets: []f32 = pass.graph.valueOf(pass.target_shortfalls).data;
        var steps_taken: usize = 0;
        for (0..critic.options.epochs) |_| {
            random.shuffle(u32, usable_rows);
            for (0..critic.options.minibatches) |minibatch| {
                for (0..minibatch_rows) |slot| {
                    const drawn: usize = usable_rows[(minibatch * minibatch_rows + slot) % usable_count];
                    @memcpy(pass_conditions[slot * width ..][0..width], conditions[drawn * width ..][0..width]);
                    pass_targets[slot] = critic.shortfallOf(targets[drawn]);
                }
                try pass.graph.recompute();
                try pass.graph.backward(pass.loss);
                const gradient_norm: f32 =
                    try zn.clipGradNorm(f32, &pass.graph, pass.trained, critic.options.gradient_clip);
                try pass.optimizer.step(&pass.graph);
                const loss: f32 = pass.graph.valueOf(pass.loss).data[0];
                if (steps_taken == 0) {
                    report.first_loss = loss;
                }
                report.last_loss = loss;
                report.largest_gradient_norm = @max(report.largest_gradient_norm, gradient_norm);
                steps_taken += 1;
            }
        }
        return report;
    }
};

// ---- The checks (dynaflow_plan.md DF5; nablamimic_plan.md D6's step 4) ---------------------------------------------
// A small critic (16 then 8 wide) on made-up conditions: the fit reaches a known value function, and V's input gradient
// is its slope. The window's objective with the critic, through the learner, is robot_track_resident_tests'.

/// A KNOWN VALUE FUNCTION below the ceiling, for the fit to reach: a shortfall between 0.1 and 0.9, smooth in every
/// number of the condition.
fn knownShortfall(condition: []const f32) f32 {
    var pull: f32 = 0;
    for (condition, 0..) |number, index| {
        const weight: f32 = if (index % 2 == 0) 0.6 else -0.4;
        pull += weight * number;
    }
    return 0.5 + 0.4 * zm.tanh(pull / 2.0);
}

test "robot_critic: the fit reaches a known value function, below the ceiling, from a fresh critic's constant" {
    // 256 rows of 6 random numbers, each row's target the known function's value at a ceiling of 50. A fresh critic is
    // a constant (every shortfall ln 2); 60 rounds of the fit (5 passes of 4 minibatches each) bring the mean squared
    // error of the shortfalls under a tenth of the targets' own variance - the variance a constant can do no better
    // than - and every value under the ceiling.
    const gpa: Allocator = testing_allocator;
    const sizes: Sizes = .{ .condition_width = 6, .window_rows = 256, .end_rows = 4 };
    const options: Options = .{ .hidden_widths = .{ 16, 8 }, .learning_rate = 3.0e-3 };
    const ceiling: f32 = 50;
    const critic: *ConditionCritic = try .init(gpa, sizes, options, ceiling, 7);
    defer critic.deinit();
    var prng: Random.DefaultPrng = .init(11);
    const random: Random = prng.random();
    var conditions: [256 * 6]f32 = undefined;
    for (&conditions) |*number| {
        number.* = random.floatNorm(f32);
    }
    var targets: [256]f32 = undefined;
    var target_shortfalls: [256]f32 = undefined;
    var shortfall_mean: f64 = 0;
    for (&targets, &target_shortfalls, 0..) |*target, *target_shortfall, row| {
        target_shortfall.* = knownShortfall(conditions[row * 6 ..][0..6]);
        target.* = ceiling * (1.0 - target_shortfall.*);
        shortfall_mean += target_shortfall.* / 256.0;
    }
    var shortfall_variance: f64 = 0;
    for (target_shortfalls) |target_shortfall| {
        const gap: f64 = target_shortfall - shortfall_mean;
        shortfall_variance += gap * gap / 256.0;
    }
    var fresh_values: [256]f32 = undefined;
    try critic.values(&conditions, &fresh_values);
    const fresh_value: f32 = ceiling * (1.0 - ln2);
    for (fresh_values) |value| {
        try expect(@abs(value - fresh_value) < 1.0e-4);
    }
    var report: FitReport = .{};
    for (0..60) |_| {
        report = try critic.fit(&conditions, &targets, random);
    }
    try expect(report.rows_used == 256 and report.rows_left_out == 0);
    var values_after: [256]f32 = undefined;
    try critic.values(&conditions, &values_after);
    var squares: f64 = 0;
    for (values_after, target_shortfalls) |value, target_shortfall| {
        try expect(value <= ceiling);
        const gap: f64 = (1.0 - value / ceiling) - target_shortfall;
        squares += gap * gap / 256.0;
    }
    try expect(squares < 0.1 * shortfall_variance);
    // A row not finite is left out, and the fit goes on without it.
    targets[3] = nan(f32);
    conditions[5 * 6 + 2] = inf(f32);
    const report_with_holes: FitReport = try critic.fit(&conditions, &targets, random);
    try expect(report_with_holes.rows_used == 254 and report_with_holes.rows_left_out == 2);
    try expect(isFinite(report_with_holes.last_loss));
}

test "robot_critic: V's gradient in each condition is its slope - against central differences" {
    // A critic given a shape by a few rounds of the fit (a fresh one's gradient is zero), its end pass over 4 rows of
    // 6 numbers: each row's gradient against central differences of V along random directions, every row moved at
    // once - no row reads another. f32 through two normed layers: the bar is a hundredth of the slope.
    const gpa: Allocator = testing_allocator;
    const sizes: Sizes = .{ .condition_width = 6, .window_rows = 64, .end_rows = 4 };
    const options: Options = .{ .hidden_widths = .{ 16, 8 }, .learning_rate = 3.0e-3 };
    const ceiling: f32 = 50;
    const critic: *ConditionCritic = try .init(gpa, sizes, options, ceiling, 3);
    defer critic.deinit();
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    var window_conditions: [64 * 6]f32 = undefined;
    for (&window_conditions) |*number| {
        number.* = random.floatNorm(f32);
    }
    var targets: [64]f32 = undefined;
    for (&targets, 0..) |*target, row| {
        target.* = ceiling * (1.0 - knownShortfall(window_conditions[row * 6 ..][0..6]));
    }
    for (0..10) |_| {
        _ = try critic.fit(&window_conditions, &targets, random);
    }
    var conditions: [4 * 6]f32 = undefined;
    var direction: [4 * 6]f32 = undefined;
    for (&conditions, &direction) |*number, *along| {
        number.* = random.floatNorm(f32);
        along.* = random.floatNorm(f32);
    }
    var end_values: [4]f32 = undefined;
    var gradients: [4 * 6]f32 = undefined;
    try critic.valuesAndGradients(&conditions, &end_values, &gradients);
    const step: f32 = 1.0e-2;
    var moved: [4 * 6]f32 = undefined;
    var values_ahead: [4]f32 = undefined;
    var values_behind: [4]f32 = undefined;
    var scratch_gradients: [4 * 6]f32 = undefined;
    for (&moved, conditions, direction) |*number, at, along| {
        number.* = at + step * along;
    }
    try critic.valuesAndGradients(&moved, &values_ahead, &scratch_gradients);
    for (&moved, conditions, direction) |*number, at, along| {
        number.* = at - step * along;
    }
    try critic.valuesAndGradients(&moved, &values_behind, &scratch_gradients);
    var smallest_slope: f64 = floatMax(f64);
    for (0..4) |row| {
        var exact_slope: f64 = 0;
        for (gradients[row * 6 ..][0..6], direction[row * 6 ..][0..6]) |slope, along| {
            exact_slope += @as(f64, slope) * along;
        }
        const differenced_slope: f64 = (@as(f64, values_ahead[row]) - values_behind[row]) / (2.0 * step);
        smallest_slope = @min(smallest_slope, @abs(exact_slope));
        try expect(@abs(exact_slope - differenced_slope) <= 1.0e-2 * @abs(exact_slope) + 1.0e-3);
    }
    // The slopes are not all nothing: the fit gave V a shape.
    try expect(smallest_slope > 1.0e-2);
}

test "robot_critic: a critic carried on - another critic set from its numbers values every condition as it does" {
    // A critic given a shape by a few rounds of the fit; a second, of another seed and fresh - a constant, so the two
    // value the window's rows and the end's apart. The second set from the first's numbers and fits
    // (`copyNumbers`, `setNumbers`): every value and every gradient the first's to the bit, the fits counted on, and
    // the second no longer fresh - the window's constant would not start it again.
    const gpa: Allocator = testing_allocator;
    const sizes: Sizes = .{ .condition_width = 6, .window_rows = 64, .end_rows = 4 };
    const options: Options = .{ .hidden_widths = .{ 16, 8 }, .learning_rate = 3.0e-3 };
    const ceiling: f32 = 50;
    const shaped: *ConditionCritic = try .init(gpa, sizes, options, ceiling, 3);
    defer shaped.deinit();
    const carried: *ConditionCritic = try .init(gpa, sizes, options, ceiling, 9);
    defer carried.deinit();
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    var window_conditions: [64 * 6]f32 = undefined;
    for (&window_conditions) |*number| {
        number.* = random.floatNorm(f32);
    }
    var targets: [64]f32 = undefined;
    for (&targets, 0..) |*target, row| {
        target.* = ceiling * (1.0 - knownShortfall(window_conditions[row * 6 ..][0..6]));
    }
    for (0..10) |_| {
        _ = try shaped.fit(&window_conditions, &targets, random);
    }
    var end_conditions: [4 * 6]f32 = undefined;
    for (&end_conditions) |*number| {
        number.* = random.floatNorm(f32);
    }
    var shaped_values: [64]f32 = undefined;
    var carried_values: [64]f32 = undefined;
    var shaped_ends: [4]f32 = undefined;
    var carried_ends: [4]f32 = undefined;
    var shaped_gradients: [4 * 6]f32 = undefined;
    var carried_gradients: [4 * 6]f32 = undefined;
    try shaped.values(&window_conditions, &shaped_values);
    try shaped.valuesAndGradients(&end_conditions, &shaped_ends, &shaped_gradients);
    // Apart before: the fresh critic is a constant.
    try carried.values(&window_conditions, &carried_values);
    var values_apart: u32 = 0;
    for (shaped_values, carried_values) |shaped_value, carried_value| {
        values_apart += @intFromBool(@abs(shaped_value - carried_value) > 1.0e-3);
    }
    try expect(values_apart > 32 and carried.isFresh() and shaped.fit_count == 10);
    // Carried on.
    const numbers: []f32 = try gpa.alloc(f32, shaped.numberCount());
    defer gpa.free(numbers);
    shaped.copyNumbers(numbers);
    carried.setNumbers(numbers, shaped.fit_count);
    try carried.values(&window_conditions, &carried_values);
    try carried.valuesAndGradients(&end_conditions, &carried_ends, &carried_gradients);
    try expectEqualSlices(f32, &shaped_values, &carried_values);
    try expectEqualSlices(f32, &shaped_ends, &carried_ends);
    try expectEqualSlices(f32, &shaped_gradients, &carried_gradients);
    try expect(carried.fit_count == 10 and !carried.isFresh());
}

test "robot_critic: the explained variance of a critic's values, by hand (D30a)" {
    // Targets 1, 2, 3, 4 (mean 2.5, squared spread 5) and values 1, 2, 3, 3 (squared errors 1): 1 - 1 / 5 = 0.8. A
    // row not finite in either list is left out; the targets' mean alone explains nothing; two rows at most one finite
    // and targets that do not spread measure nothing: 0.
    const targets: [4]f32 = .{ 1, 2, 3, 4 };
    const values: [4]f32 = .{ 1, 2, 3, 3 };
    try expectApproxEqAbs(@as(f32, 0.8), explainedVariance(&values, &targets), 1.0e-6);
    const broken: f32 = nan(f32);
    const with_broken: [5]f32 = .{ 1, 2, 3, 3, broken };
    const targets_more: [5]f32 = .{ 1, 2, 3, 4, 100 };
    try expectApproxEqAbs(@as(f32, 0.8), explainedVariance(&with_broken, &targets_more), 1.0e-6);
    const means: [4]f32 = .{ 2.5, 2.5, 2.5, 2.5 };
    try expectApproxEqAbs(@as(f32, 0), explainedVariance(&means, &targets), 1.0e-6);
    const one_finite: [2]f32 = .{ 1, broken };
    try expect(explainedVariance(&one_finite, &.{ 1, 2 }) == 0);
    const flat: [3]f32 = .{ 2, 2, 2 };
    try expect(explainedVariance(&values[0..3].*, &flat) == 0);
}
