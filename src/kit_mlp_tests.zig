//! kit_mlp's checks: an ordinary network trained on the GPU learning kit's CPU twin against zimrnum's autodiff, and
//! what its output scale does to a first action. Kept apart from `kit_mlp.zig` so that the file reaches the kernel
//! module only as the type parameter its callers pass: a build that names `gpu/zn_mlp.zig` as a module of its own (the
//! headless trainer) can then use `kit_mlp` without the same file arriving a second time by its path.

const std = @import("std");
const report = @import("test_report.zig");
const zm = @import("zm");
const zn = @import("zn");
const gapInUnits = zm.gapInUnits;
const compute_host = @import("compute_host.zig");
const kit_mlp = @import("kit_mlp.zig");

const KitMlp = kit_mlp.KitMlp;
const KitLayer = kit_mlp.KitLayer;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const eql = std.mem.eql;
const nan = zm.nan;
const testing_allocator = std.testing.allocator;
const Random = std.Random;
const Spec = kit_mlp.Spec;
const erfc = zm.erfc;
const _f32 = zm._f32;
const sqrt1_2 = zm.sqrt1_2;
const pow = zm.pow;
const expect = std.testing.expect;

// -- The checks. A trainer is only worth building on if it computes what it claims. --

const zn_mlp = @import("gpu/zn_mlp.zig");
const Host = compute_host.Compute(zn_mlp);
const Mlp = KitMlp(zn_mlp);

/// The same network in plain Zig, so the kit's answer has something to be wrong against.
const Reference = struct {
    spec: Spec,
    params: []f32,

    fn forward(
        self: Reference,
        layers: []const KitLayer,
        input: []const f32,
        out: []f32,
    ) void {
        var buffer_a: [4096]f32 = undefined;
        var buffer_b: [4096]f32 = undefined;
        var from: []f32 = buffer_a[0..input.len];
        @memcpy(from, input);
        for (layers, 0..) |layer, i| {
            const to: []f32 = if (i % 2 == 0) buffer_b[0..layer.output_width] else buffer_a[0..layer.output_width];
            for (0..layer.output_width) |o| {
                var acc: f32 = self.params[layer.weights_offset + layer.input_width * layer.output_width + o];
                for (0..layer.input_width) |k| {
                    acc += from[k] * self.params[layer.weights_offset + k * layer.output_width + o];
                }
                to[o] = switch (layer.kind) {
                    .dense_tanh => zm.tanh(acc),
                    .dense_relu => @max(acc, 0.0),
                    .dense_elu => zm.elu(acc, 1.0),
                    .plain, .normed_mish, .normed_silu, .normed_simnorm => acc,
                };
            }
            from = to;
        }
        @memcpy(out, from);
    }
};

test "kit_mlp: a skip network widened by inserted inputs computes what it did, whatever they hold" {
    // A skip network of 5 inputs, three hidden layers of 8 and 4 outputs, its parameters drawn; widened by 2 inputs
    // inserted before its last (`KitSkipNetwork.widenInputs`). On the host, the wide network given the narrow one's
    // input with anything in the inserted columns writes exactly the narrow one's output: their weights are zero, and
    // every product of theirs adds zero to a sum. The widened count is the wide shape's; the inserted rows of every
    // layer's weights are zero, every other number the narrow network's.
    const gpa: Allocator = testing_allocator;
    const SkipNetwork = kit_mlp.KitSkipNetwork;
    const narrow_shape: SkipNetwork.Shape = .{ .input_width = 5, .hidden_width = 8, .depth = 3, .output_width = 4 };
    var wide_shape: SkipNetwork.Shape = narrow_shape;
    wide_shape.input_width += 2;
    var narrow_layout: kit_mlp.KitLayout = .{};
    const narrow: SkipNetwork = .reserve(&narrow_layout, narrow_shape, 1);
    var wide_layout: kit_mlp.KitLayout = .{};
    const wide: SkipNetwork = .reserve(&wide_layout, wide_shape, 1);
    try expectEqual(SkipNetwork.parameterCountOf(narrow_shape), narrow.parameter_count);
    // The first layer, the two later ones and the output each read 2 inputs more: 2 x (8 + 8 + 8 + 4).
    try expectEqual(narrow.parameter_count + 2 * (8 + 8 + 8 + 4), wide.parameter_count);
    const narrow_params: []f32 = try gpa.alloc(f32, narrow.parameter_count);
    defer gpa.free(narrow_params);
    var generator: Random.DefaultPrng = .init(23);
    const random: Random = generator.random();
    for (narrow_params) |*number| {
        number.* = random.floatNorm(f32) * 0.5;
    }
    const wide_params: []f32 = try gpa.alloc(f32, wide.parameter_count);
    defer gpa.free(wide_params);
    SkipNetwork.widenInputs(narrow_shape, 4, 2, narrow_params, wide_params);
    var narrow_scratch: SkipNetwork.HostScratch = try .init(gpa, narrow_shape);
    defer narrow_scratch.deinit(gpa);
    var wide_scratch: SkipNetwork.HostScratch = try .init(gpa, wide_shape);
    defer wide_scratch.deinit(gpa);
    const narrow_input = [5]f32{ 0.3, -1.2, 0.8, 2.0, 0.25 };
    var narrow_output: [4]f32 = undefined;
    narrow.forwardHost(narrow_params, &narrow_input, narrow_scratch, &narrow_output);
    // The inserted inputs hold anything: the output is the narrow network's, to the bit.
    const inserted_values = [3][2]f32{ .{ 0, 0 }, .{ 1, 1 }, .{ -7.5, 3.25 } };
    for (inserted_values) |inserted| {
        const wide_input = [7]f32{ 0.3, -1.2, 0.8, 2.0, inserted[0], inserted[1], 0.25 };
        var wide_output: [4]f32 = undefined;
        wide.forwardHost(wide_params, &wide_input, wide_scratch, &wide_output);
        try expectEqualSlices(f32, &narrow_output, &wide_output);
    }
    // The first layer's inserted rows - inputs 4 and 5, 8 weights each - are zero; its fourth input's row is the
    // narrow network's fourth, its last the narrow network's last.
    const first_inserted: []const f32 = wide_params[4 * 8 ..][0 .. 2 * 8];
    for (first_inserted) |weight| {
        try expectEqual(@as(f32, 0), weight);
    }
    try expectEqualSlices(f32, narrow_params[3 * 8 ..][0..8], wide_params[3 * 8 ..][0..8]);
    try expectEqualSlices(f32, narrow_params[4 * 8 ..][0..8], wide_params[6 * 8 ..][0..8]);
}

test "kit_mlp: the kit's forward pass is the one on paper" {
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{ .inputs = 5, .hidden = &.{ 7, 6 }, .outputs = 3, .rows = 4, .seed = 12 };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();

    var rng: Random.DefaultPrng = .init(5);
    const random: Random = rng.random();
    const inputs: []f32 = try gpa.alloc(f32, spec.rows * spec.inputs);
    defer gpa.free(inputs);
    for (inputs) |*x| {
        x.* = random.floatNorm(f32);
    }
    const got: []f32 = try gpa.alloc(f32, spec.rows * spec.outputs);
    defer gpa.free(got);
    try net.forward(inputs, got);

    const reference: Reference = .{ .spec = spec, .params = @constCast(net.parameters()) };
    var want: [3]f32 = undefined;
    var worst: f32 = 0.0;
    for (0..spec.rows) |r| {
        reference.forward(net.network.layers, inputs[r * spec.inputs ..][0..spec.inputs], &want);
        for (0..spec.outputs) |o| {
            worst = @max(worst, gapInUnits(got[r * spec.outputs + o], want[o], 1.0));
        }
    }
    try expect(worst < 1.0e-6);
}

test "kit_mlp: a dense ELU network - its outputs and its gradients as zimrnum's graph computes them" {
    // XMimic's critic's form in small - 5 inputs, two ELU layers of 8 and 7, one linear output - started as PyTorch
    // starts a linear layer (zimrnum's `fan_in_uniform`, written in by `writeDenseParams`), on 6 rows of inputs
    // spread over [-3, 3], so that the hidden layers' sums fall on both sides of ELU's bend. The kit's forward, the
    // squared error's gradient (`mse_bwd`) and its backward against zimrnum's graph of the same layers: the outputs,
    // every weight's and bias's gradient, and the inputs' gradient, within f32's rounding. Then a FIT over the same
    // rows (`fitApplication`): its regions those of an application less the inputs' gradient, and its backward the
    // same parameters' gradients, bit for bit, every one written.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const rows: u32 = 6;
    const inputs: u32 = 5;
    const hidden = [2]u32{ 8, 7 };
    const widths = [4]usize{ inputs, hidden[0], hidden[1], 1 };
    // The start, as zimrnum draws it.
    const rng: zn.Rng = .init(29);
    var dense_layers: [3]zn.Dense(f32) = undefined;
    for (&dense_layers, 0..) |*dense, index| {
        const layer_rng: zn.Rng = rng.split(@intCast(index));
        dense.* = try zn.Dense(f32).init(arena, layer_rng, widths[index], widths[index + 1], .fan_in_uniform);
    }
    // The data: inputs over [-3, 3], targets over [-1, 1].
    var data_rng: Random.DefaultPrng = .init(31);
    const random: Random = data_rng.random();
    const input_values: zn.Tensor(f32) = try .alloc(arena, &.{ rows, inputs });
    for (input_values.data) |*value| {
        value.* = 6 * random.float(f32) - 3;
    }
    const target_values: zn.Tensor(f32) = try .alloc(arena, &.{ rows, 1 });
    for (target_values.data) |*value| {
        value.* = 2 * random.float(f32) - 1;
    }
    // THE KIT: the network, its inputs, its application, its targets and the outputs' gradient.
    const Network: type = kit_mlp.KitNetwork(zn_mlp);
    var layout: kit_mlp.KitLayout = .{};
    const network: Network = try .initDense(arena, &layout, inputs, &hidden, 1, .elu);
    const inputs_at: u32 = layout.reserveActs(rows * inputs);
    const application_dacts_start: u32 = layout.dacts_floats;
    const application: Network.Application = try network.application(arena, &layout, rows);
    const fitting_dacts_start: u32 = layout.dacts_floats;
    const fitting: Network.Application = try network.fitApplication(arena, &layout, rows);
    const fitting_dacts_end: u32 = layout.dacts_floats;
    const targets_at: u32 = layout.reserveActs(rows);
    const outputs_gradient_at: u32 = layout.reserveDacts(rows);
    const params: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(params, 0);
    network.writeDenseParams(&dense_layers, params);
    const acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(acts, 0);
    @memcpy(acts[inputs_at..][0 .. rows * inputs], input_values.data);
    @memcpy(acts[targets_at..][0..rows], target_values.data);
    var host: Host = .initCpu();
    host.element_count = layout.largestBuffer();
    host.upload(.params, params);
    host.upload(.acts, acts);
    application.forward(&host, inputs_at, 0);
    host.params = .{
        .rows = rows,
        .out_dim = 1,
        .y_off = application.outputsOffset(),
        .t_off = targets_at,
        .dy_off = outputs_gradient_at,
        .loss_weight = 1,
    };
    host.run("mse_bwd", rows);
    application.backward(&host, rows, inputs_at, 0, outputs_gradient_at, .overwrite);
    // ZIMRNUM's GRAPH: the same layers through `elu` at alpha 1, the same mean squared error.
    var graph: zn.Graph(f32) = .init(arena);
    const input: zn.Var = try graph.parameter(input_values);
    var attached: [3]zn.Dense(f32).Attached = undefined;
    var layer_input: zn.Var = input;
    for (&dense_layers, &attached, 0..) |dense, *layer_attached, index| {
        layer_attached.* = try dense.attach(&graph, layer_input);
        const is_last: bool = index == dense_layers.len - 1;
        layer_input = if (is_last) layer_attached.out else try graph.elu(layer_attached.out, 1);
    }
    const loss: zn.Var = try graph.mseLoss(layer_input, try graph.constant(target_values));
    try graph.backward(loss);
    // THE COMPARISON, in units of each number's own size above 1.
    var checks: report.Checks = .{};
    const kit_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const outputs: []const f32 = kit_acts[application.outputsOffset()..][0..rows];
    for (outputs, graph.valueOf(layer_input).data, 0..) |kit_value, graph_value, row| {
        const gap: f32 = gapInUnits(kit_value, graph_value, 1);
        checks.holds(gap < 1e-6, "row {d}'s output {d}, the graph's {d}\n", .{ row, kit_value, graph_value });
    }
    const kit_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    for (network.layers, attached, 0..) |layer, layer_attached, index| {
        const weights_gradient: zn.Tensor(f32) = try graph.gradOf(layer_attached.weight);
        const bias_gradient: zn.Tensor(f32) = try graph.gradOf(layer_attached.bias);
        const weight_count: usize = weights_gradient.data.len;
        const kit_weights: []const f32 = kit_grads[layer.weights_offset..][0..weight_count];
        const kit_biases: []const f32 = kit_grads[layer.weights_offset + weight_count ..][0..bias_gradient.data.len];
        var worst: f32 = 0;
        for (kit_weights, weights_gradient.data) |kit_value, graph_value| {
            worst = @max(worst, gapInUnits(kit_value, graph_value, 1));
        }
        for (kit_biases, bias_gradient.data) |kit_value, graph_value| {
            worst = @max(worst, gapInUnits(kit_value, graph_value, 1));
        }
        checks.holds(worst < 1e-6, "layer {d}'s parameters' gradient: {e} off\n", .{ index, worst });
    }
    const kit_gradients: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const inputs_gradient: []const f32 = kit_gradients[application.inputsGradientOffset()..][0 .. rows * inputs];
    const graph_inputs_gradient: zn.Tensor(f32) = try graph.gradOf(input);
    var worst_input: f32 = 0;
    for (inputs_gradient, graph_inputs_gradient.data) |kit_value, graph_value| {
        worst_input = @max(worst_input, gapInUnits(kit_value, graph_value, 1));
    }
    checks.holds(worst_input < 1e-6, "the inputs' gradient: {e} off\n", .{worst_input});
    // Both of ELU's branches were taken: some hidden sums below zero, some above.
    const first_hidden: []const f32 = kit_acts[application.layer_regions[0].outputs..][0 .. rows * hidden[0]];
    var below: usize = 0;
    for (first_hidden) |value| {
        if (value < 0) {
            below += 1;
        }
    }
    checks.holds(below > 0 and below < first_hidden.len, "{d} of {d} first-layer outputs below zero\n", .{
        below,
        first_hidden.len,
    });
    // THE FIT: no region for the inputs' gradient, and every parameter's gradient as the full backward's - each
    // written over a marker.
    const application_dacts: u32 = fitting_dacts_start - application_dacts_start;
    const fitting_dacts: u32 = fitting_dacts_end - fitting_dacts_start;
    try expectEqual(application_dacts - rows * inputs, fitting_dacts);
    const application_grads: []const f32 = try arena.dupe(f32, kit_grads[0..layout.params_floats]);
    const markers: []f32 = try arena.alloc(f32, layout.params_floats);
    @memset(markers, nan(f32));
    host.upload(.grads, markers);
    fitting.forward(&host, inputs_at, 0);
    host.params = .{
        .rows = rows,
        .out_dim = 1,
        .y_off = fitting.outputsOffset(),
        .t_off = targets_at,
        .dy_off = outputs_gradient_at,
        .loss_weight = 1,
    };
    host.run("mse_bwd", rows);
    fitting.backward(&host, rows, inputs_at, 0, outputs_gradient_at, .overwrite);
    const fitted_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    checks.holds(eql(f32, fitted_grads[0..layout.params_floats], application_grads), "the fit's gradients are not " ++
        "the full backward's\n", .{});
    try checks.finish();
}

fn referenceLoss(
    reference: Reference,
    layers: []const KitLayer,
    spec: Spec,
    inputs: []const f32,
    targets: []const f32,
) f32 {
    var out: [64]f32 = undefined;
    var total: f32 = 0.0;
    for (0..spec.rows) |r| {
        reference.forward(layers, inputs[r * spec.inputs ..][0..spec.inputs], out[0..spec.outputs]);
        for (0..spec.outputs) |o| {
            const diff: f32 = out[o] - targets[r * spec.outputs + o];
            total += diff * diff;
        }
    }
    return total / _f32(spec.rows * spec.outputs);
}

test "kit_mlp: one training step moves every weight the way Adam says" {
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{ .inputs = 4, .hidden = &.{5}, .outputs = 2, .rows = 3, .rate = 0.01, .seed = 3 };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();
    const before: []f32 = try gpa.dupe(f32, net.parameters());
    defer gpa.free(before);
    net.requestParameters(); // this test compares them afterwards, so it pays for them

    var rng: Random.DefaultPrng = .init(8);
    const random: Random = rng.random();
    const inputs: []f32 = try gpa.alloc(f32, spec.rows * spec.inputs);
    defer gpa.free(inputs);
    const targets: []f32 = try gpa.alloc(f32, spec.rows * spec.outputs);
    defer gpa.free(targets);
    for (inputs) |*x| {
        x.* = random.floatNorm(f32);
    }
    for (targets) |*t| {
        t.* = random.floatNorm(f32);
    }
    const loss: f32 = try net.trainStep(inputs, targets);

    // The gradient by finite differences, on the reference network: nudge a weight, see how the
    // loss moves. Then Adam's first step, which for t = 1 is the learning rate times the sign of
    // the gradient (the corrections cancel the moments' bias exactly), so every weight must have
    // moved by one rate in the right direction.
    var reference: Reference = .{ .spec = spec, .params = try gpa.dupe(f32, before) };
    defer gpa.free(reference.params);
    const after: []const f32 = net.parameters();
    var worst_direction: usize = 0;
    var checked: usize = 0;
    for (0..net.param_count) |j| {
        const h: f32 = 1.0e-3;
        const original: f32 = reference.params[j];
        reference.params[j] = original + h;
        const up: f32 = referenceLoss(reference, net.network.layers, spec, inputs, targets);
        reference.params[j] = original - h;
        const down: f32 = referenceLoss(reference, net.network.layers, spec, inputs, targets);
        reference.params[j] = original;
        const slope: f32 = (up - down) / (2.0 * h);
        const moved: f32 = after[j] - before[j];
        if (@abs(slope) < 1.0e-4) {
            continue; // a weight the batch says nothing about; Adam's epsilon dominates
        }
        checked += 1;
        if (moved * slope > 0.0) {
            worst_direction += 1; // moved UPHILL: wrong
        }
        // Adam's first step is the rate, whichever way the gradient points.
        if (@abs(@abs(moved) - spec.rate) > 0.2 * spec.rate) {
            worst_direction += 1;
        }
    }
    report.print("\n  kit_mlp: loss {d:.4}, {d} of {d} parameters checked against finite " ++
        "differences, {d} wrong\n", .{
        loss,
        checked,
        net.param_count,
        worst_direction,
    });
    try expect(checked > net.param_count / 2);
    try expect(worst_direction == 0);
}

test "kit_mlp: a residual network starts by doing nothing" {
    // The point of a small output scale: whatever the observation says, the first actions are
    // near zero, so the open-loop controller underneath is what drives the character while the
    // policy learns. Without it a fresh network shouts over a controller that was already nearly
    // right - which is what DReCon's Fig 9 measures the cost of.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{ .inputs = 108, .hidden = &.{ 48, 48 }, .outputs = 27, .rows = 8, .seed = 6 };
    var rng: Random.DefaultPrng = .init(11);
    const random: Random = rng.random();
    const inputs: []f32 = try gpa.alloc(f32, spec.rows * spec.inputs);
    defer gpa.free(inputs);
    for (inputs) |*x| {
        x.* = random.floatNorm(f32);
    }
    const out: []f32 = try gpa.alloc(f32, spec.rows * spec.outputs);
    defer gpa.free(out);

    var quiet_spec: Spec = spec;
    quiet_spec.output_scale = 0.01;
    const quiet: *Mlp = try Mlp.init(gpa, &host, quiet_spec);
    defer quiet.deinit();
    try quiet.forward(inputs, out);
    var quiet_worst: f32 = 0.0;
    for (out) |y| {
        quiet_worst = @max(quiet_worst, gapInUnits(y, 0, 1.0));
    }

    const loud: *Mlp = try Mlp.init(gpa, &host, spec);
    defer loud.deinit();
    try loud.forward(inputs, out);
    var loud_worst: f32 = 0.0;
    for (out) |y| {
        loud_worst = @max(loud_worst, gapInUnits(y, 0, 1.0));
    }
    report.print("  kit_mlp: largest first action {d:.4} at output scale 0.01, {d:.4} left alone\n", .{
        quiet_worst,
        loud_worst,
    });
    // A tenth of the action range, before the controller's filter takes a fifth of it - so the
    // character feels about two hundredths of a radian on the first step, against a servo that is
    // already tracking the reference. That is the "nothing" being asked for; the untouched network
    // asks for thirty times more, which on a residual controller is noise over a working signal.
    try expect(quiet_worst < 0.2);
    try expect(loud_worst > 10.0 * quiet_worst);
}

test "kit_mlp: it learns something a network should find easy" {
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{ .inputs = 2, .hidden = &.{ 32, 32 }, .outputs = 1, .rows = 64, .rate = 0.01, .seed = 7 };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();
    const inputs: []f32 = try gpa.alloc(f32, spec.rows * spec.inputs);
    defer gpa.free(inputs);
    const targets: []f32 = try gpa.alloc(f32, spec.rows * spec.outputs);
    defer gpa.free(targets);
    var rng: Random.DefaultPrng = .init(21);
    const random: Random = rng.random();

    // f(x, y) = sin(3x) * y: smooth, nonlinear, and impossible for a linear model - so a falling
    // loss here means the hidden layers and their gradients are both doing something.
    var first: f32 = 0.0;
    var last: f32 = 0.0;
    for (0..400) |step| {
        for (0..spec.rows) |r| {
            const x: f32 = 2.0 * random.float(f32) - 1.0;
            const y: f32 = 2.0 * random.float(f32) - 1.0;
            inputs[r * 2] = x;
            inputs[r * 2 + 1] = y;
            targets[r] = @sin(3.0 * x) * y;
        }
        const loss: f32 = try net.trainStep(inputs, targets);
        if (step == 0) {
            first = loss;
        }
        last = loss;
    }
    report.print("  kit_mlp: sin(3x)*y over 400 steps, loss {d:.4} -> {d:.4}\n", .{ first, last });
    try expect(last < 0.1 * first);
}

test "kit_mlp: an SGD network steps every weight as zimrnum's sgdMomentum does, step after step" {
    // A network with `.optimizer = .sgd` trained three steps on the kit's CPU twin. Around each step, the weights
    // before it, the gradients its backward left (held to zimrnum elsewhere: "a whole Mlp on the kit is zimrnum's")
    // and a velocity kept here go through zimrnum's `sgdMomentum`: the weights after the step, and the velocity the kit
    // keeps in Adam's first moment, must be zimrnum's to the bit. So the step is the optimiser asked for, with its rate
    // and momentum, from a velocity that starts at zero and then does not.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const momentum: f32 = 0.9;
    const spec: Spec = .{
        .inputs = 3,
        .hidden = &.{ 5, 4 },
        .outputs = 2,
        .rows = 4,
        .rate = 0.02,
        .seed = 9,
        .optimizer = .{ .sgd = .{ .momentum = momentum } },
    };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const inputs: []f32 = try arena.alloc(f32, spec.rows * spec.inputs);
    const targets: []f32 = try arena.alloc(f32, spec.rows * spec.outputs);
    var rng: Random.DefaultPrng = .init(13);
    const random: Random = rng.random();
    for (inputs) |*input| {
        input.* = random.floatNorm(f32);
    }
    for (targets) |*target| {
        target.* = random.floatNorm(f32);
    }
    const shape: [1]usize = .{net.param_count};
    const weights: zn.Tensor(f32) = try .alloc(arena, &shape);
    const gradients: zn.Tensor(f32) = try .alloc(arena, &shape);
    const velocity: zn.Tensor(f32) = try .alloc(arena, &shape);
    velocity.fill(0);
    // The twin's buffers read back whole: every weight, gradient and velocity.
    host.element_count = net.param_count;
    for (0..3) |_| {
        const weights_before: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        @memcpy(weights.data, weights_before);
        _ = try net.trainStep(inputs, targets);
        const kit_gradients: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
        @memcpy(gradients.data, kit_gradients);
        try zn.sgdMomentum(f32, weights, weights, gradients, velocity, spec.rate, momentum);
        const kit_weights: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        const kit_velocity: []const f32 = host.readLatest(.adam_m) orelse return error.NoReadback;
        try expectEqualSlices(f32, weights.data, kit_weights);
        try expectEqualSlices(f32, velocity.data, kit_velocity);
    }
}

/// A network's training state COPIED off the kit's CPU twin - whose buffers the next run on any CPU pipe of the module
/// overwrites (claude.md:854) - the way a page takes it (`requestState`). Freed with `freeState`.
fn copiedState(gpa: Allocator, net: *Mlp) !kit_mlp.TrainingState {
    const weights: []f32 = try gpa.alloc(f32, net.param_count);
    errdefer gpa.free(weights);
    const first_moments: []f32 = try gpa.alloc(f32, net.param_count);
    errdefer gpa.free(first_moments);
    const second_moments: []f32 = try gpa.alloc(f32, net.param_count);
    errdefer gpa.free(second_moments);
    var state: kit_mlp.TrainingState = .{
        .weights = weights,
        .first_moments = first_moments,
        .second_moments = second_moments,
        .step_count = 0,
    };
    var request: Mlp.StateRequest = try net.requestState(gpa);
    // On the twin every buffer lands at once.
    const has_landed: bool = request.collect(&state);
    if (!has_landed) {
        request.discard();
        return error.NoReadback;
    }
    return state;
}

fn freeState(gpa: Allocator, state: kit_mlp.TrainingState) void {
    gpa.free(state.weights);
    gpa.free(state.first_moments);
    gpa.free(state.second_moments);
}

/// NaN over everything a step reads that it writes itself first - the activations, their gradients and the weights'
/// gradients, as an earlier run left them - so that a step reading any of it before writing it shows the poison.
fn poisonWorkingBuffers(gpa: Allocator, host: *Host, net: *const Mlp) !void {
    const acts_used: u32 = net.layout.acts_floats;
    const dacts_used: u32 = net.layout.dacts_floats;
    const poison_length: u32 = @max(acts_used, @max(dacts_used, net.param_count));
    const poison: []f32 = try gpa.alloc(f32, poison_length);
    defer gpa.free(poison);
    @memset(poison, nan(f32));
    host.upload(.acts, poison[0..acts_used]);
    host.upload(.dacts, poison[0..dacts_used]);
    host.upload(.grads, poison[0..net.param_count]);
}

test "kit_mlp: a training state taken out and put back goes on as if never interrupted, bit for bit" {
    // Two runs of six steps from one seed on the kit's CPU twin, one after the other (claude.md:854). One runs straight
    // through. The other stops after three: its state is taken out (`requestState`), a network from ANOTHER seed takes
    // it (`putState`), its working buffers are poisoned with NaN, and it steps three more. Had anything a step needs
    // lived outside the state - a moment, or the step count Adam's bias corrections read - the two runs would part, or
    // the poison would show. Adam, and SGD with momentum.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const optimizers = [_]kit_mlp.MlpOptimizer{ .adam, .{ .sgd = .{ .momentum = 0.9 } } };
    for (optimizers) |optimizer| {
        const spec: Spec = .{
            .inputs = 3,
            .hidden = &.{ 6, 5 },
            .outputs = 2,
            .rows = 4,
            .rate = 0.01,
            .seed = 5,
            .optimizer = optimizer,
        };
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const inputs: []f32 = try arena.alloc(f32, spec.rows * spec.inputs);
        const targets: []f32 = try arena.alloc(f32, spec.rows * spec.outputs);
        var rng: Random.DefaultPrng = .init(23);
        const random: Random = rng.random();
        for (inputs) |*input| {
            input.* = random.floatNorm(f32);
        }
        for (targets) |*target| {
            target.* = random.floatNorm(f32);
        }

        const straight: *Mlp = try Mlp.init(gpa, &host, spec);
        defer straight.deinit();
        straight.setBatch(inputs, targets);
        straight.trainSteps(6);
        const straight_state: kit_mlp.TrainingState = try copiedState(gpa, straight);
        defer freeState(gpa, straight_state);

        const first_half: *Mlp = try Mlp.init(gpa, &host, spec);
        defer first_half.deinit();
        first_half.setBatch(inputs, targets);
        first_half.trainSteps(3);
        const halfway_state: kit_mlp.TrainingState = try copiedState(gpa, first_half);
        defer freeState(gpa, halfway_state);

        var another_seed: Spec = spec;
        another_seed.seed = 99;
        const second_half: *Mlp = try Mlp.init(gpa, &host, another_seed);
        defer second_half.deinit();
        second_half.putState(halfway_state);
        try poisonWorkingBuffers(gpa, &host, second_half);
        second_half.setBatch(inputs, targets);
        second_half.trainSteps(3);
        const resumed_state: kit_mlp.TrainingState = try copiedState(gpa, second_half);
        defer freeState(gpa, resumed_state);

        try expectEqual(straight_state.step_count, resumed_state.step_count);
        try expectEqualSlices(f32, straight_state.weights, resumed_state.weights);
        try expectEqualSlices(f32, straight_state.first_moments, resumed_state.first_moments);
        try expectEqualSlices(f32, straight_state.second_moments, resumed_state.second_moments);
    }
}

test "kit_mlp: the outputs a step leaves are the network's on the weights before it" {
    // One step, then the curve as a page asks for it (`requestOutputs`): every row's outputs must be the plain-Zig
    // reference's on the weights BEFORE the step - a step's forward is its first work and its update its last - and the
    // step must have moved the weights, or before and after could not be told apart.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{
        .inputs = 2,
        .hidden = &.{ 7, 5 },
        .outputs = 3,
        .act = .tanh,
        .rows = 6,
        .rate = 0.05,
        .seed = 17,
    };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const inputs: []f32 = try arena.alloc(f32, spec.rows * spec.inputs);
    const targets: []f32 = try arena.alloc(f32, spec.rows * spec.outputs);
    var rng: Random.DefaultPrng = .init(29);
    const random: Random = rng.random();
    for (inputs) |*input| {
        input.* = random.floatNorm(f32);
    }
    for (targets) |*target| {
        target.* = random.floatNorm(f32);
    }
    const weights_before: []f32 = try arena.dupe(f32, net.parameters());
    net.setBatch(inputs, targets);
    net.trainSteps(1);
    var outputs_request: Host.RangeRequest(.acts) = try net.requestOutputs(gpa);
    const outputs: []f32 = try arena.alloc(f32, spec.rows * spec.outputs);
    try expect(outputs_request.collect(outputs));
    const reference: Reference = .{ .spec = spec, .params = weights_before };
    var want: [3]f32 = undefined;
    var worst: f32 = 0.0;
    for (0..spec.rows) |row| {
        reference.forward(net.network.layers, inputs[row * spec.inputs ..][0..spec.inputs], &want);
        for (0..spec.outputs) |output_index| {
            const gap: f32 = gapInUnits(outputs[row * spec.outputs + output_index], want[output_index], 1.0);
            worst = @max(worst, gap);
        }
    }
    try expect(worst < 1.0e-6);
    const after_step: kit_mlp.TrainingState = try copiedState(gpa, net);
    defer freeState(gpa, after_step);
    try expect(!eql(f32, weights_before, after_step.weights));
}

test "kit_mlp: field rows and a caller's table come after everything else - no existing offset moves" {
    // Two networks of one shape, one with a field and a table: every region of the plain one keeps its place in the
    // other, and the extras begin where the plain one's activations end, the table last.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const plain_spec: Spec = .{ .inputs = 3, .hidden = &.{ 8, 8 }, .outputs = 1, .act = .tanh, .rows = 16 };
    var extended_spec: Spec = plain_spec;
    extended_spec.field_rows = 32;
    extended_spec.table_floats = 1025;
    const plain: *Mlp = try Mlp.init(gpa, &host, plain_spec);
    defer plain.deinit();
    const extended: *Mlp = try Mlp.init(gpa, &host, extended_spec);
    defer extended.deinit();
    try expectEqual(plain.inputs_offset, extended.inputs_offset);
    try expectEqual(plain.targets_offset, extended.targets_offset);
    try expectEqual(plain.outputs_gradient_offset, extended.outputs_gradient_offset);
    try expectEqual(plain.application.outputsOffset(), extended.application.outputsOffset());
    try expectEqual(plain.param_count, extended.param_count);
    try expectEqual(plain.layout.acts_floats, extended.field_inputs_offset);
    try expectEqual(extended.layout.acts_floats, extended.table_offset + extended_spec.table_floats);
    try expect(plain.field_application == null);
    try expect(extended.field_application != null);
}

test "kit_mlp: the field's forward, recorded after a step, is the network on paper on the stepped weights" {
    // A step and the field's forward in one recording, as a page records them: the field's outputs must be the
    // plain-Zig reference's on the weights AFTER the step - its update comes before the field's forward - and the step
    // must have moved the weights, or before and after could not be told apart. The field's inputs are rows of their
    // own, not the batch's.
    const gpa: Allocator = testing_allocator;
    var host: Host = .initCpu();
    const spec: Spec = .{
        .inputs = 3,
        .hidden = &.{ 7, 5 },
        .outputs = 1,
        .act = .tanh,
        .rows = 6,
        .rate = 0.05,
        .seed = 23,
        .field_rows = 9,
    };
    const net: *Mlp = try Mlp.init(gpa, &host, spec);
    defer net.deinit();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const inputs: []f32 = try arena.alloc(f32, spec.rows * spec.inputs);
    const targets: []f32 = try arena.alloc(f32, spec.rows * spec.outputs);
    const field_inputs: []f32 = try arena.alloc(f32, spec.field_rows * spec.inputs);
    var rng: Random.DefaultPrng = .init(31);
    const random: Random = rng.random();
    for (inputs) |*input| {
        input.* = random.floatNorm(f32);
    }
    for (targets) |*target| {
        target.* = random.floatNorm(f32);
    }
    for (field_inputs) |*field_input| {
        field_input.* = random.floatNorm(f32);
    }
    const weights_before: []f32 = try arena.dupe(f32, net.parameters());
    net.setBatch(inputs, targets);
    net.setFieldInputs(field_inputs);
    host.beginRecording();
    net.recordStep();
    net.recordFieldForward();
    host.submitRecording();
    var field_request: Host.RangeRequest(.acts) = try net.requestFieldOutputs(gpa);
    const field_outputs: []f32 = try arena.alloc(f32, spec.field_rows * spec.outputs);
    try expect(field_request.collect(field_outputs));
    const after_step: kit_mlp.TrainingState = try copiedState(gpa, net);
    defer freeState(gpa, after_step);
    try expect(!eql(f32, weights_before, after_step.weights));
    const reference: Reference = .{ .spec = spec, .params = after_step.weights };
    var want: [1]f32 = undefined;
    var worst: f32 = 0.0;
    for (0..spec.field_rows) |row| {
        reference.forward(net.network.layers, field_inputs[row * spec.inputs ..][0..spec.inputs], &want);
        worst = @max(worst, gapInUnits(field_outputs[row], want[0], 1.0));
    }
    try expect(worst < 1.0e-6);
}

test "kit_mlp: the line flow's rows are the pairs their draws say, at random or sorted, and no row past the last" {
    // The rows kernel on the twin, against its draws made again here (`latStepSeed`, `latGaussian`, `latUniform`): a
    // noise x0 (sub-seed 7), a share - a draw of its own (8), or Phi(x0) sorted - and a time t (9). The drawing is a
    // table of 1,025 knots evenly over [-1, 1], so a share's partner is x1 = -1 + 2 share in closed form, to a rounding
    // or two of f32. Each row must hold x_t on the pair's straight path, then t and no jump, and its target x1 - x0;
    // one thread past the last row must leave its row as it found it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const row_count: u32 = 64;
    const knot_count: u32 = 1025;
    const row_width: u32 = zn_mlp.line_flow_row_width;
    var layout: kit_mlp.KitLayout = .{};
    const table_at: u32 = layout.reserveActs(knot_count);
    const rows_at: u32 = layout.reserveActs((row_count + 1) * row_width);
    const targets_at: u32 = layout.reserveActs(row_count + 1);
    layout.requireFitsKit(zn_mlp);
    var pipe: Host = .initCpu();
    defer pipe.deinit();
    pipe.element_count = layout.largestBuffer();
    const sentinel: f32 = 7.0;
    const host_acts: []f32 = try arena.alloc(f32, layout.acts_floats);
    @memset(host_acts, sentinel);
    for (host_acts[table_at..][0..knot_count], 0..) |*knot, knot_index| {
        knot.* = -1.0 + 2.0 * _f32(knot_index) / _f32(knot_count - 1);
    }
    pipe.upload(.acts, host_acts);
    const seed: u32 = 2026;
    for ([_]u32{ 0, 1 }) |sorted_flag| {
        pipe.params = .{
            .rows = row_count,
            .lat_seed = seed,
            .x_off = table_at,
            .count = knot_count,
            .y_off = rows_at,
            .t_off = targets_at,
            .line_flow_sorted = sorted_flag,
        };
        pipe.run("line_flow_rows", row_count + 1);
        const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const is_sorted: bool = sorted_flag == 1;
        for (0..row_count) |row_index| {
            const row: u32 = @intCast(row_index);
            const noise: f32 = zn_mlp.latGaussian(zn_mlp.latStepSeed(seed, 7), row, 0);
            const share: f32 = if (is_sorted)
                0.5 * erfc(-noise * sqrt1_2)
            else
                zn_mlp.latUniform(zn_mlp.latStepSeed(seed, 8), row);
            const partner: f32 = -1.0 + 2.0 * share;
            const time: f32 = zn_mlp.latUniform(zn_mlp.latStepSeed(seed, 9), row);
            const laid: []const f32 = acts[rows_at + row * row_width ..][0..row_width];
            try expect(@abs(laid[0] - ((1.0 - time) * noise + time * partner)) < 1.0e-6);
            try expectEqual(time, laid[1]);
            try expectEqual(@as(f32, 0.0), laid[2]);
            try expect(@abs(acts[targets_at + row] - (partner - noise)) < 1.0e-6);
        }
        const row_past_the_last: []const f32 = acts[rows_at + row_count * row_width ..][0..row_width];
        for (row_past_the_last) |number| {
            try expectEqual(sentinel, number);
        }
        try expectEqual(sentinel, acts[targets_at + row_count]);
    }
}

test "kit_mlp: fits names the buffer a network would overflow, where init would assert" {
    // At the pages' sizes (`gpu/zn_mlp_sizes.zig`). Two layers of 512 hold 264,193 weights against 262,144: the
    // parameters. Four layers of 256 over 512 rows - the largest network zimrnum_fit offers - need 1,050,112 floats of
    // activation gradients against 1,048,576: each dense layer reserves a gradient for its outputs and one for its
    // inputs. Three layers of 64 over the same rows fit.
    const gpa: Allocator = testing_allocator;
    try Mlp.fits(gpa, .{ .inputs = 1, .hidden = &.{ 64, 64, 64 }, .outputs = 1, .rows = 512 });
    const too_many_weights: Spec = .{ .inputs = 1, .hidden = &.{ 512, 512 }, .outputs = 1, .rows = 4 };
    try expectError(error.KitParametersTooSmall, Mlp.fits(gpa, too_many_weights));
    const too_many_gradients: Spec = .{ .inputs = 1, .hidden = &.{ 256, 256, 256, 256 }, .outputs = 1, .rows = 512 };
    try expectError(error.KitGradientsTooSmall, Mlp.fits(gpa, too_many_gradients));
}

test "kit: the latent model's two joins match plain Zig, and touch nothing else" {
    // lat_advance and lat_take are single additions, so the bar is BITWISE: the CPU twin runs the
    // very functions the GPU runs, and anything short of equal would be a wrong index. Also that
    // neither writes outside its block - the columns beside z in a wide row hold the reference and
    // the action, and a join that spilt into them would corrupt the next step silently.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    // The readback copies this many leading elements of every buffer; nothing asks by default.
    host.element_count = 128;
    const rows: u32 = 3;
    const count: u32 = 4;
    const stride: u32 = 7;
    var acts: [128]f32 = undefined;
    for (&acts, 0..) |*a, i| {
        a.* = _f32((i * 37) % 101) * 0.173 - 5.0;
    }
    host.upload(.acts, &acts);
    host.params = .{
        .rows = rows,
        .count = count,
        .stride = stride,
        .x_off = 0,
        .t_off = 32,
        .y_off = 64,
        .z_off = 96,
    };
    host.run("lat_advance", rows * count);
    const after: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |r| {
        for (0..stride) |c| {
            const at: usize = 64 + r * stride + c;
            if (c < count) {
                const expected: f32 = acts[r * stride + c] + acts[32 + r * count + c];
                try expectEqual(expected, after[at]);
                try expectEqual(expected, after[96 + r * count + c]);
            } else {
                // The next block's reference and action columns: untouched.
                try expectEqual(acts[at], after[at]);
            }
        }
    }

    var dacts: [64]f32 = undefined;
    for (&dacts, 0..) |*d, i| {
        d.* = _f32((i * 53) % 89) * 0.091 - 3.0;
    }
    host.upload(.dacts, &dacts);
    host.params = .{ .rows = rows, .count = count, .stride = stride, .dy_off = 0, .dx_off = 16 };
    host.run("lat_take", rows * count);
    const grads: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    for (0..rows * count) |i| {
        const r: usize = i / count;
        const c: usize = i % count;
        try expectEqual(dacts[i] + dacts[16 + r * stride + c], grads[i]);
    }
    // The source block is read, never written.
    for (16..16 + rows * stride) |i| {
        try expectEqual(dacts[i], grads[i]);
    }
}

test "kit_mlp: networks as a file - a block comes back by its name and shape, and no other way" {
    const NetworkFile = kit_mlp.NetworkFile;
    const first_numbers = [5]f32{ 1.5, -2.25, 0, 3.0e-7, -4.0e12 };
    const second_numbers = [3]f32{ 9, 8, 7 };
    const first_shape = [3]u32{ 2, 2, 1 };
    const second_shape = [1]u32{3};
    const blocks = [2]NetworkFile.Block{
        .{ .name = "policy", .shape = &first_shape, .numbers = &first_numbers },
        .{ .name = "means", .shape = &second_shape, .numbers = &second_numbers },
    };
    const bytes: []u8 = try NetworkFile.encode(testing_allocator, &blocks);
    defer testing_allocator.free(bytes);

    // Each block read back whole, whatever its place in the file - to the bit.
    var read_first: [5]f32 = undefined;
    var read_second: [3]f32 = undefined;
    try NetworkFile.readBlock(bytes, "means", &second_shape, &read_second);
    try NetworkFile.readBlock(bytes, "policy", &first_shape, &read_first);
    try expectEqualSlices(f32, &first_numbers, &read_first);
    try expectEqualSlices(f32, &second_numbers, &read_second);
    try expect(try NetworkFile.hasBlock(bytes, "policy"));
    try expect(!try NetworkFile.hasBlock(bytes, "critic"));

    // Refused by kind: a name the file lacks; another shape; another count of numbers - and then nothing is written.
    var untouched = [5]f32{ 11, 12, 13, 14, 15 };
    const other_shape = [3]u32{ 2, 2, 2 };
    try expectError(error.BlockMissing, NetworkFile.readBlock(bytes, "critic", &first_shape, &untouched));
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(bytes, "policy", &other_shape, &untouched));
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(bytes, "policy", &first_shape, untouched[0..4]));
    try expectEqualSlices(f32, &.{ 11, 12, 13, 14, 15 }, &untouched);

    // A SHAPE GROWS AT ITS END: a count the stored shape does not hold reads as zero. The block written with three
    // counts is read by a shape of five whose last two are zero - a reader with two later features off - and refused
    // by one that has either on; a stored shape with more counts than are asked for is another shape.
    const grown_shape = [5]u32{ 2, 2, 1, 0, 0 };
    var read_grown: [5]f32 = undefined;
    try NetworkFile.readBlock(bytes, "policy", &grown_shape, &read_grown);
    try expectEqualSlices(f32, &first_numbers, &read_grown);
    try expectEqual(@as(usize, 5), try NetworkFile.blockNumberCount(bytes, "policy", &grown_shape));
    const feature_on = [5]u32{ 2, 2, 1, 0, 3 };
    const first_feature_on = [4]u32{ 2, 2, 1, 1 };
    const shorter_shape = [2]u32{ 2, 2 };
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(bytes, "policy", &feature_on, &untouched));
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(bytes, "policy", &first_feature_on, &untouched));
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(bytes, "policy", &shorter_shape, &untouched));
    try expectEqualSlices(f32, &.{ 11, 12, 13, 14, 15 }, &untouched);

    // Not this file: bytes cut short, bytes with something after the last block, another magic.
    const cut_short: []const u8 = bytes[0 .. bytes.len - 4];
    try expectError(error.NotANetworkFile, NetworkFile.readBlock(cut_short, "policy", &first_shape, &read_first));
    const longer: []u8 = try testing_allocator.alloc(u8, bytes.len + 1);
    defer testing_allocator.free(longer);
    @memcpy(longer[0..bytes.len], bytes);
    longer[bytes.len] = 0;
    try expectError(error.NotANetworkFile, NetworkFile.readBlock(longer, "policy", &first_shape, &read_first));
    longer[0] = 'X';
    try expectError(error.NotANetworkFile, NetworkFile.hasBlock(longer[0..bytes.len], "policy"));
}

test "kit_mlp: a file with another block in the place of one of its own - and every other one as it was" {
    const NetworkFile = kit_mlp.NetworkFile;
    const Block = NetworkFile.Block;
    const blocks = [3]Block{
        .{ .name = "before", .shape = &.{2}, .numbers = &.{ 1.5, -2.25 } },
        .{ .name = "policy", .shape = &.{ 1, 1 }, .numbers = &.{3} },
        .{ .name = "after", .shape = &.{ 3, 7 }, .numbers = &.{ 4, 5, 6 } },
    };
    // Another shape, and more numbers than it had: what comes after it has to move.
    const other: Block = .{ .name = "policy", .shape = &.{ 2, 2, 9 }, .numbers = &.{ 10, 11, 12, 13 } };
    for (std.enums.values(NetworkFile.NumberFormat)) |format| {
        const bytes: []u8 = try NetworkFile.encodeAs(testing_allocator, &blocks, format);
        defer testing_allocator.free(bytes);
        const changed: []u8 = try NetworkFile.withBlock(testing_allocator, bytes, other);
        defer testing_allocator.free(changed);
        const written_so: [3]Block = .{ blocks[0], other, blocks[2] };
        const expected: []u8 = try NetworkFile.encodeAs(testing_allocator, &written_so, format);
        defer testing_allocator.free(expected);
        try expectEqualSlices(u8, expected, changed);
        // Its own block put back is the file as it was.
        const as_before: []u8 = try NetworkFile.withBlock(testing_allocator, changed, blocks[1]);
        defer testing_allocator.free(as_before);
        try expectEqualSlices(u8, bytes, as_before);
        const unknown: Block = .{ .name = "critic", .shape = &.{1}, .numbers = &.{1} };
        try expectError(error.BlockMissing, NetworkFile.withBlock(testing_allocator, bytes, unknown));
    }
}

test "kit_mlp: networks as a file in bfloat16 - half the numbers' bytes, each read back its nearest bfloat16" {
    // Numbers whose nearest bfloat16 is worked out by hand, each f32's top half rounded to the nearest and ties to the
    // even: 1 and -2.5 exact; pi (0x40490FDB) down to 3.140625 (0x4049); 1 + 3/512 (0x3F80C000) up to 1 + 1/128
    // (0x3F81); 1 + 1/256 (0x3F808000) a tie, to the even 1 (0x3F80); 0 itself.
    const NetworkFile = kit_mlp.NetworkFile;
    const numbers = [6]f32{ 1, -2.5, 3.14159274, 1.005859375, 1.00390625, 0 };
    const nearest = [6]f32{ 1, -2.5, 3.140625, 1.0078125, 1, 0 };
    const shape = [2]u32{ 2, 3 };
    const blocks = [1]NetworkFile.Block{.{ .name = "flow", .shape = &shape, .numbers = &numbers }};
    const whole: []u8 = try NetworkFile.encode(testing_allocator, &blocks);
    defer testing_allocator.free(whole);
    const halved: []u8 = try NetworkFile.encodeAs(testing_allocator, &blocks, .bfloat16);
    defer testing_allocator.free(halved);
    // Two bytes a number in place of four; the names, shapes and counts as they were.
    try expectEqual(whole.len - 2 * numbers.len, halved.len);
    var read: [6]f32 = undefined;
    try NetworkFile.readBlock(halved, "flow", &shape, &read);
    try expectEqualSlices(f32, &nearest, &read);
    try expectEqual(@as(usize, 6), try NetworkFile.blockNumberCount(halved, "flow", &shape));
    try expect(try NetworkFile.hasBlock(halved, "flow"));

    // Numbers of every size from a millionth to a million, each read back within half a bfloat16 step of itself:
    // 2^-8 of its size, bfloat16 keeping 8 bits of an f32's 24.
    var many: [600]f32 = undefined;
    var prng: Random.DefaultPrng = .init(5);
    const random: Random = prng.random();
    for (&many, 0..) |*number, place| {
        const power: f32 = _f32(place % 13) - 6;
        const sign: f32 = if (place % 2 == 0) 1 else -1;
        number.* = sign * (1 + 9 * random.float(f32)) * pow(@as(f32, 10), power);
    }
    const many_shape = [1]u32{many.len};
    const many_blocks = [1]NetworkFile.Block{.{ .name = "weights", .shape = &many_shape, .numbers = &many }};
    const many_halved: []u8 = try NetworkFile.encodeAs(testing_allocator, &many_blocks, .bfloat16);
    defer testing_allocator.free(many_halved);
    var many_read: [600]f32 = undefined;
    try NetworkFile.readBlock(many_halved, "weights", &many_shape, &many_read);
    const half_step_share: f32 = 1.0 / 256.0;
    var largest_share: f32 = 0;
    for (many, many_read) |written, read_number| {
        const share: f32 = @abs(read_number - written) / @abs(written);
        largest_share = @max(largest_share, share);
    }
    try expect(largest_share <= half_step_share);
    // Bfloat16 indeed, not the f32 under another name: some number moved.
    try expect(largest_share > 0);

    // Refused as an f32 file is: another shape, another count of numbers, bytes cut short.
    var untouched = [6]f32{ 11, 12, 13, 14, 15, 16 };
    const other_shape = [2]u32{ 3, 2 };
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(halved, "flow", &other_shape, &untouched));
    try expectError(error.BlockShapeDiffers, NetworkFile.readBlock(halved, "flow", &shape, untouched[0..5]));
    const cut_short: []const u8 = halved[0 .. halved.len - 1];
    try expectError(error.NotANetworkFile, NetworkFile.readBlock(cut_short, "flow", &shape, &untouched));
    try expectEqualSlices(f32, &.{ 11, 12, 13, 14, 15, 16 }, &untouched);
}
