//! robot_latent_kit_tests - the kit's and the resident data's tests, in a file of their own.
//!
//! WHY THEY LIVE HERE. A test needs a CONCRETE kernel module, which means importing
//! `gpu/zn_mlp.zig` by path - and every page builds that same file as its own module. A file that
//! imports it cannot also belong to the `zimr` module a page imports, or Zig rightly refuses: one
//! file, two modules. Kept apart, the kit itself can be part of the engine, which is how
//! `robot_ppo_track` and its tests are arranged too.
//!
//! Everything here is checked against a CPU twin on identical inputs - that is what lets the backend
//! underneath change (a native SPIR-V one, one day) without these tests changing at all.

const std = @import("std");
const report = @import("test_report.zig");
const zn = @import("zn");
const zrl = @import("zrl");
const kit_mlp = @import("kit_mlp.zig");
const bmpc_kit = @import("robot_bmpc_kit.zig");
const zm = @import("zm");
const gapInUnits = zm.gapInUnits;
const isFinite = zm.isFinite;
const vec = zm.vec;
const poseSeenFrom = zm.poseSeenFrom;
const integratePose = zm.integratePose;
const _f64 = zm._f64;
const nan = zm.nan;
const normalize3 = zm.normalize3;
const length3 = zm.length3;
const rotate = zm.rotate;
const splat = zm.splat;
const Quat = zm.Quat;
const pi = zm.pi;
const Vec = zm.Vec;
const dot3 = zm.dot3;
const inf = zm.inf;
const acosRad = zm.acosRad;
const dot4 = zm.dot4;
const _u32 = zm._u32;
const rbt = @import("robot");
const track = @import("robot_track.zig");
const track_resident = @import("robot_track_resident.zig");
const track_gradient = @import("robot_track_gradient.zig");
const robotgpu = @import("robotgpu.zig");
const dance = @import("robot_dance.zig");
const latent = @import("robot_latent.zig");
const compute_host = @import("compute_host.zig");
const kit_mod = @import("robot_latent_kit.zig");
const zn_mlp = @import("gpu/zn_mlp.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const Random = std.Random;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;
const indexOfScalar = std.mem.indexOfScalar;
const sliceAsBytes = std.mem.sliceAsBytes;
const Tensor = zn.Tensor(f32);
const Graph = zn.Graph(f32);
const Var = zn.Var;
const _f32 = zm._f32;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const LatentKit = kit_mod.LatentKit;
const NormedWorld = kit_mod.NormedWorld;
const WorldForm = kit_mod.WorldForm;
const WorldHeads = kit_mod.WorldHeads;
const ResidentData = kit_mod.ResidentData;
const Start = kit_mod.Start;

/// The model's eight parameter tensors, random at a sensible scale - in `packWeights`' order: the
/// first layer's three blocks (features, reference, action) and its bias, then layers two and three.
fn randomParams(
    owned: Allocator,
    random: Random,
    f: u32,
    r: u32,
    a: u32,
    h: u32,
) ![8]Tensor {
    const shapes = [8][2]usize{
        .{ f, h }, .{ r, h }, .{ a, h }, .{ 1, h }, // first layer
        .{ h, h }, .{ 1, h }, .{ h, f }, .{ 1, f }, // second and third
    };
    var params: [8]Tensor = undefined;
    for (&params, shapes) |*p, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        const deviation: f32 = @sqrt(1.0 / _f32(shape[0]));
        for (p.data) |*w| {
            w.* = deviation * random.floatNorm(f32);
        }
    }
    return params;
}

/// Random inputs where the caller stages them: block 0 in full, and every later block's reference
/// and action columns - the z columns of blocks 1 and on are the kit's to fill.
fn stageInputs(kit: anytype, staging: []f32, random: Random) void {
    @memset(staging, 0.0);
    for (0..kit.steps + 1) |step| {
        const base: usize = kit.blockX(@intCast(step));
        for (0..kit.rows) |row| {
            const start: usize = if (step == 0) 0 else kit.features;
            for (start..kit.width) |c| {
                staging[base + row * kit.width + c] = random.floatNorm(f32);
            }
        }
    }
}

test "robot_latent_kit: the kit's rollout matches the CPU model's own step" {
    // The CPU model's step (`robot_st.stepWith`, the very code it trains with) against the kit's
    // rollout, same weights, same inputs, the real feature sizes, 8 steps - each step feeding the
    // next, so a wrong offset anywhere compounds rather than hides.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(11);
    const random: Random = rng.random();

    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);

    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, 0, 0);
    host.element_count = kit.total + kit.param_count;
    const packed_weights: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(params, packed_weights);
    host.upload(.params, packed_weights);

    // Inputs: block 0 in full, and every block's reference and action columns.
    const staging: []f32 = try owned.alloc(f32, kit.total);
    stageInputs(kit, staging, random);
    host.upload(.acts, staging);
    kit.forward();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;

    // The CPU model, row by row, on the same inputs.
    const z: []f32 = try owned.alloc(f32, f);
    const hidden1: []f32 = try owned.alloc(f32, h);
    const hidden2: []f32 = try owned.alloc(f32, h);
    var worst: f32 = 0.0;
    for (0..rows) |row| {
        @memcpy(z, staging[kit.blockX(0) + row * kit.width ..][0..f]);
        for (0..steps) |step| {
            const block: usize = kit.blockX(@intCast(step)) + row * kit.width;
            latent.stepWith(params, hidden1, hidden2, z, staging[block + f ..][0..r], staging[block + f + r ..][0..a]);
            const kit_z: []const f32 = acts[kit.blockZ(@intCast(step + 1)) + row * f ..][0..f];
            for (z, kit_z) |cpu, gpu| {
                worst = @max(worst, gapInUnits(cpu, gpu, 1.0));
            }
        }
    }
    report.print("\n  kit rollout vs CPU step, 8 steps, 291 features: worst difference {e}\n", .{worst});
    try expect(worst <= 1.0e-5);
}

/// `count` columns from `first` of a strided block, as a rows x count tensor.
fn blockTensor(
    owned: Allocator,
    source: []const f32,
    base: u32,
    rows: u32,
    stride: u32,
    first: u32,
    count: u32,
) !Tensor {
    const t: Tensor = try .alloc(owned, &.{ rows, count });
    for (0..rows) |row| {
        @memcpy(t.data[row * count ..][0..count], source[base + row * stride + first ..][0..count]);
    }
    return t;
}

/// The kit's backward pass against zimrnum's graph of the CPU model, for rows with `lead` columns
/// in front of the world model's slice.
fn gradientsMatch(lead: u32) !void {
    // The kit's backward pass against zimrnum's graph of the CPU model - built from the model's own
    // `step`, with its own loss (the mean over steps of each step's MSE). The kit's loss is the SUM,
    // so kit = steps x CPU, weight for weight: the factor is part of what is checked, not waved off.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(23);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);

    // The kit: forward, then backward, on staged inputs and targets.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, lead, 0);
    host.element_count = @max(kit.total, @max(kit.dtotal, kit.param_count));
    const packed_weights: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(params, packed_weights);
    host.upload(.params, packed_weights);
    const staging: []f32 = try owned.alloc(f32, kit.total);
    stageInputs(kit, staging, random);
    for (1..steps + 1) |step| {
        for (staging[kit.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    host.upload(.acts, staging);
    kit.forward();
    kit.backward();
    const kit_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;

    // zimrnum: the CPU model's graph on the same batch.
    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    var vars: [8]Var = undefined;
    for (&vars, params) |*v, p| {
        v.* = try g.parameter(p);
    }
    const ones_t: Tensor = try .alloc(owned, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    const ones: Var = try g.constant(ones_t);
    var z: Var = try g.constant(try blockTensor(owned, staging, kit.blockX(0), rows, kit.width, kit.lead, f));
    var total: ?Var = null;
    for (0..steps) |step| {
        const k: u32 = @intCast(step);
        const block: u32 = kit.blockX(k);
        const ref: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f, r));
        const act: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f + r, a));
        const target: Var = try g.constant(try blockTensor(owned, staging, kit.blockT(k + 1), rows, f, 0, f));
        z = try latent.LatentWorld.step(g, vars, z, ref, act, ones);
        const term: Var = try g.mseLoss(z, target);
        total = if (total) |t| try g.add(t, term) else term;
    }
    const loss: Var = try g.scale(total.?, 1.0 / _f32(steps));
    try g.backward(loss);

    var worst: f32 = 0.0;
    var largest: f32 = 0.0;
    var at: usize = 0;
    for (vars) |v| {
        const cpu: Tensor = try g.gradOf(v);
        for (cpu.data) |grad| {
            const expected: f32 = _f32(steps) * grad;
            worst = @max(worst, gapInUnits(kit_grads[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    }
    try expect(at == kit.param_count);
    report.print("\n  kit gradients vs zimrnum (lead {d}), {d} weights: " ++
        "worst difference {e} (largest gradient {e})\n", .{
        lead,
        at,
        worst,
        largest,
    });
    try expect(worst <= 1.0e-4 * largest);
}

test "robot_latent_kit: every gradient of the rollout matches zimrnum's autodiff" {
    try gradientsMatch(0);
}

test "robot_latent_kit: and with goal columns in front, where the two widths differ" {
    // With a lead the row's stride and the world model's input width differ, and the backward
    // pass's input-gradient block is laid out by the narrower one - the mix-up that lead 0 (where
    // they are equal) cannot catch.
    try gradientsMatch(291);
}

/// One step of the world model in the normed form on zimrnum's graph: the change predicted from [z | reference |
/// action] by `mlp` over its bound handles (`zn.Mlp.bind`, once for every step), added to z - the kit's rollout step
/// with the change in its own units.
fn normedWorldStep(
    graph: *Graph,
    mlp: zn.Mlp(f32),
    bound: []const Var,
    z: Var,
    reference: Var,
    action: Var,
) !Var {
    const state_and_reference: Var = try graph.concat(z, reference, 1);
    const inputs: Var = try graph.concat(state_and_reference, action, 1);
    const change: Var = try mlp.apply(graph, bound, inputs, null);
    return graph.add(z, change);
}

/// the normed form of the world model with two hidden layers - the kit's tests' shape.
const two_layer_normed_world: WorldForm = .{ .normed_silu = .{ .hidden_layers = 2 } };

/// A zimrnum `Mlp` of `kit`'s world model in the normed form, its last layer NOT started at zero - a zero last layer
/// would leave every hidden layer's gradient zero, and the check with nothing to compare - and its numbers in params at
/// the kit's offsets (`NormedWorld.writeParams`), uploaded.
fn uploadNormedWorld(owned: Allocator, kit: LatentKit(zn_mlp), seed: u32) !zn.Mlp(f32) {
    const world: *const NormedWorld(zn_mlp) = &(kit.normed_world orelse return error.DenseWorldModel);
    var hidden_widths: [NormedWorld(zn_mlp).max_layers]usize = undefined;
    var spec: zn.Mlp(f32).Spec = world.mlpSpec(&hidden_widths);
    spec.hidden = try owned.dupe(usize, spec.hidden);
    spec.zero_last = false;
    const mlp: zn.Mlp(f32) = try .init(owned, zn.Rng.init(seed), spec);
    const packed_world: []f32 = try owned.alloc(f32, kit.param_count);
    world.writeParams(mlp, packed_world);
    kit.pipe.upload(.params, packed_world);
    return mlp;
}

/// One step of the normed world model with its output a projected state, on zimrnum's graph: the output read by the
/// three blocks of the kit's statistics (`LatentKit.anchor_at`), each tiled over the rows -
/// z' = keep x z + mean + spread x output, the mean and the spread the feature's share of its projection's.
fn projectedWorldStep(
    graph: *Graph,
    mlp: zn.Mlp(f32),
    bound: []const Var,
    z: Var,
    reference: Var,
    action: Var,
    statistics: [3]Var,
) !Var {
    const state_and_reference: Var = try graph.concat(z, reference, 1);
    const inputs: Var = try graph.concat(state_and_reference, action, 1);
    const output: Var = try mlp.apply(graph, bound, inputs, null);
    const share_of_projection: Var = try graph.add(statistics[0], try graph.mul(statistics[1], output));
    const kept_state: Var = try graph.mul(statistics[2], z);
    return graph.add(kept_state, share_of_projection);
}

/// What the normed world model's output is in a check against zimrnum (`normedWorldGradientsMatch`).
const CheckedOutput = enum { change, projected_state };

/// The kit's world model in the normed form against zimrnum's graph of the same `Mlp`, applied at every step of an
/// 8-step window: every state of the rollout, and every weight's gradient of the summed loss - each step's mean squared
/// error - for rows with `lead` columns in front of the world model's slice. With the output the change in its own
/// units, or a projected state, each feature at a share of its own between a tenth and nine tenths.
fn normedWorldGradientsMatch(lead: u32, checked_output: CheckedOutput) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(29);
    const random: Random = rng.random();

    // The kit: forward, then backward, on staged inputs and targets.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const one_head: WorldHeads = .{};
    var kit: LatentKit(zn_mlp) =
        try .initInForm(&host, f, r, a, h, rows, steps, lead, 0, two_layer_normed_world, one_head);
    // The projected state's statistics after the kit's blocks: three blocks of the features.
    const anchor_at: u32 = kit.total;
    const is_projected: bool = checked_output == .projected_state;
    if (is_projected) {
        kit.anchor_at = anchor_at;
    }
    const acts_floats: u32 = anchor_at + 3 * f;
    host.element_count = @max(acts_floats, @max(kit.dtotal, kit.param_count));
    const mlp: zn.Mlp(f32) = try uploadNormedWorld(owned, kit, 31);
    const staging: []f32 = try owned.alloc(f32, acts_floats);
    @memset(staging, 0);
    stageInputs(kit, staging, random);
    for (1..steps + 1) |step| {
        for (staging[kit.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    if (is_projected) {
        for (0..f) |feature| {
            const share: f32 = 0.1 + 0.8 * random.float(f32);
            const projection_mean: f32 = 0.3 * random.floatNorm(f32);
            const projection_spread: f32 = 0.5 + random.float(f32);
            staging[anchor_at + feature] = share * projection_mean;
            staging[anchor_at + f + feature] = share * projection_spread;
            staging[anchor_at + 2 * f + feature] = 1 - share;
        }
    }
    host.upload(.acts, staging);
    kit.forward();
    kit.backward();
    const kit_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;

    // zimrnum: the same network bound once and applied at every step, the summed loss.
    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    const bound: []Var = try mlp.bind(g, .trained, owned);
    // The projected state's three blocks, each a row tiled over the rows.
    var projection_statistics: [3]Var = undefined;
    if (is_projected) {
        const ones_column: Tensor = try .alloc(owned, &.{ rows, 1 });
        @memset(ones_column.data, 1.0);
        const ones: Var = try g.constant(ones_column);
        for (&projection_statistics, 0..) |*statistic, block_index| {
            const block_at: u32 = anchor_at + _u32(block_index) * f;
            const row: Var = try g.constant(try blockTensor(owned, staging, block_at, 1, f, 0, f));
            statistic.* = try g.matmul(ones, row);
        }
    }
    var z: Var = try g.constant(try blockTensor(owned, staging, kit.blockX(0), rows, kit.width, kit.lead, f));
    var states: [steps]Var = undefined;
    var total: ?Var = null;
    for (0..steps) |step| {
        const k: u32 = @intCast(step);
        const block: u32 = kit.blockX(k);
        const ref: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f, r));
        const act: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f + r, a));
        const target: Var = try g.constant(try blockTensor(owned, staging, kit.blockT(k + 1), rows, f, 0, f));
        z = if (is_projected)
            try projectedWorldStep(g, mlp, bound, z, ref, act, projection_statistics)
        else
            try normedWorldStep(g, mlp, bound, z, ref, act);
        states[step] = z;
        const term: Var = try g.mseLoss(z, target);
        total = if (total) |t| try g.add(t, term) else term;
    }
    try g.backward(total.?);

    // Every state, to rounding: each layer sums in its own order.
    var worst_state: f32 = 0.0;
    var largest_state: f32 = 0.0;
    for (states, 1..) |state, step| {
        const graph_state: []const f32 = g.valueOf(state).data;
        const kit_state: []const f32 = kit_acts[kit.blockZ(@intCast(step))..][0..graph_state.len];
        for (graph_state, kit_state) |expected, computed| {
            worst_state = @max(worst_state, gapInUnits(expected, computed, 1.0));
            largest_state = @max(largest_state, @abs(expected));
        }
    }
    // Every weight's gradient, in zimrnum's order - the kit's.
    var worst: f32 = 0.0;
    var largest: f32 = 0.0;
    var at: usize = 0;
    for (bound) |parameter| {
        const cpu: Tensor = try g.gradOf(parameter);
        for (cpu.data) |expected| {
            worst = @max(worst, gapInUnits(kit_grads[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    }
    try expect(at == kit.param_count);
    report.print("\n  the normed form vs zimrnum (lead {d}, its output the {s}), {d} weights: states within {e} " ++
        "(largest state {e}), worst gradient difference {e} (largest gradient {e})\n", .{
        lead,
        @tagName(checked_output),
        at,
        worst_state,
        largest_state,
        worst,
        largest,
    });
    // Measured, with the output the change: the states within 3.4e-7 of the largest, the gradients within 7.9e-7 of
    // the largest.
    try expect(worst_state <= 1.0e-6 * largest_state);
    try expect(worst <= 2.0e-6 * largest);
}

test "robot_latent_kit: the world model in the normed form - its rollout and every gradient are zimrnum's" {
    try normedWorldGradientsMatch(0, .change);
}

test "robot_latent_kit: the normed form with goal columns in front, where the two widths differ" {
    try normedWorldGradientsMatch(291, .change);
}

test "robot_latent_kit: the normed form's output a projected state - its rollout and every gradient are zimrnum's" {
    // The step is z' = keep x z + share x P: forward, each feature keeps its own share of itself; backward, the
    // output's gradient is the projection's spread at its share, and the state's gradient passes on at the kept
    // share alone - the residual path that carries all of it where the output is the change.
    try normedWorldGradientsMatch(0, .projected_state);
}

test "robot_latent_kit: a projected state with goal columns in front, where the two widths differ" {
    try normedWorldGradientsMatch(291, .projected_state);
}

test "robot_latent_kit: the normed form placed after another kit - only its own regions, and the same numbers" {
    // The tracking planner's kits roll their own rows through the training kit's weights, placed after other regions
    // (`LatentKit.placedAt`), and the world model's step regions must move with them. A kit placed after a first kit's
    // activations and gradients, both filled with a mark: its rollout and its world model's gradient are the unplaced
    // kit's on the same rows, bit for bit, and the first kit's regions keep their mark.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(37);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const one_head: WorldHeads = .{};
    const unplaced: LatentKit(zn_mlp) =
        try .initInForm(&host, f, r, a, h, rows, steps, 0, 0, two_layer_normed_world, one_head);
    const placed: LatentKit(zn_mlp) = unplaced.placedAt(unplaced.total, unplaced.dtotal);
    host.element_count = @max(placed.total, @max(placed.dtotal, placed.param_count));
    _ = try uploadNormedWorld(owned, unplaced, 41);
    // The rows: inputs and targets in the unplaced kit's layout.
    const staging: []f32 = try owned.alloc(f32, unplaced.total);
    stageInputs(unplaced, staging, random);
    for (1..steps + 1) |step| {
        for (staging[unplaced.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    // The unplaced kit on them.
    const acts: []f32 = try owned.alloc(f32, placed.total);
    @memset(acts, 0);
    @memcpy(acts[0..unplaced.total], staging);
    host.upload(.acts, acts);
    unplaced.forward();
    unplaced.backward();
    const unplaced_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const unplaced_states: []const f32 = try owned.dupe(f32, unplaced_acts[unplaced.z_at..][0 .. steps * rows * f]);
    const unplaced_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    const world_gradient: []const f32 = try owned.dupe(f32, unplaced_grads[0..unplaced.param_count]);
    // The placed kit on the same rows, behind the unplaced kit's regions filled with the mark.
    const mark: f32 = -12345.0;
    @memset(acts[0..unplaced.total], mark);
    @memcpy(acts[unplaced.total..][0..unplaced.total], staging);
    host.upload(.acts, acts);
    const dacts: []f32 = try owned.alloc(f32, placed.dtotal);
    @memset(dacts, 0);
    @memset(dacts[0..unplaced.dtotal], mark);
    host.upload(.dacts, dacts);
    placed.forward();
    placed.backward();
    const placed_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const placed_dacts: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const placed_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    for (placed_acts[0..unplaced.total]) |value| {
        try expectEqual(mark, value);
    }
    for (placed_dacts[0..unplaced.dtotal]) |value| {
        try expectEqual(mark, value);
    }
    try expectEqualSlices(f32, unplaced_states, placed_acts[placed.z_at..][0 .. steps * rows * f]);
    try expectEqualSlices(f32, world_gradient, placed_grads[0..placed.param_count]);
}

/// THE SKIP HEAD's weights, beside the CPU model's eight tensors: its last layer, hidden x features, and its bias.
fn randomSkipHead(owned: Allocator, random: Random, f: u32, h: u32) ![2]Tensor {
    const shapes = [2][2]usize{ .{ h, f }, .{ 1, f } };
    var head: [2]Tensor = undefined;
    for (&head, shapes) |*p, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        const deviation: f32 = @sqrt(1.0 / _f32(shape[0]));
        for (p.data) |*w| {
            w.* = deviation * random.floatNorm(f32);
        }
    }
    return head;
}

/// The two-head kit's weights: the CPU model's eight tensors in the kit's layout, then the skip head's two.
fn packTwoHeads(
    owned: Allocator,
    params: [8]Tensor,
    head: [2]Tensor,
    param_count: u32,
) ![]f32 {
    const packed_weights: []f32 = try owned.alloc(f32, param_count);
    var at: usize = 0;
    for (params ++ head) |tensor| {
        @memcpy(packed_weights[at..][0..tensor.data.len], tensor.data);
        at += tensor.data.len;
    }
    try expectEqual(@as(usize, param_count), at);
    return packed_weights;
}

/// The change in units of the typical change, for a test: `features` means then `features` spreads at `at` in
/// `staging` - means near 0, spreads from 0.5 to 1.5.
fn stageIncrements(staging: []f32, at: u32, features: u32, random: Random) void {
    for (staging[at..][0..features]) |*mean| {
        mean.* = 0.1 * random.floatNorm(f32);
    }
    for (staging[at + features ..][0..features]) |*spread| {
        spread.* = 0.5 + random.float(f32);
    }
}

/// A step of the TWO-HEADED world model on zimrnum's graph: the CPU model's trunk (`v[0..6]`), then the step's head -
/// the one-step head's last layer (`v[6..8]`) or the skip head's (`head`) - and the state the step reaches, the lerp
/// toward the projection: z + (k / K) x output; or, with the increments' `mean` and `spread` (rows x features each),
/// z + k x (mean + spread x output).
fn twoHeadStep(
    g: *Graph,
    v: [8]Var,
    head: [2]Var,
    z: Var,
    ref: Var,
    act: Var,
    ones: Var,
    skip: u32,
    projection_steps: u32,
    increments: ?[2]Var,
) !Var {
    const into: Var = try g.add(
        try g.add(try g.matmul(z, v[0]), try g.matmul(ref, v[1])),
        try g.add(try g.matmul(act, v[2]), try g.matmul(ones, v[3])),
    );
    const h1: Var = try g.tanh(into);
    const h2: Var = try g.tanh(try g.add(try g.matmul(h1, v[4]), try g.matmul(ones, v[5])));
    const last: [2]Var = if (skip == 1) .{ v[6], v[7] } else head;
    const output: Var = try g.add(try g.matmul(h2, last[0]), try g.matmul(ones, last[1]));
    if (increments) |mean_and_spread| {
        const change: Var = try g.add(mean_and_spread[0], try g.mul(mean_and_spread[1], output));
        return g.add(z, try g.scale(change, _f32(skip)));
    }
    const share: f32 = _f32(skip) / _f32(projection_steps);
    return g.add(z, try g.scale(output, share));
}

/// THE TWO-HEADED WORLD MODEL on the kit against zimrnum's graph: an 8-step rollout on a schedule of steps of 1 and 4
/// decisions, the heads' projection 6 on - every state, and every weight's gradient of the summed loss, both heads'
/// among them - with goal columns in front or not, the change in its own units or in units of the typical change.
fn twoHeadsMatch(lead: u32, with_increments: bool) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    const heads: WorldHeads = .{ .skip_steps = 4, .projection_steps = 6 };
    const schedule = [steps]u32{ 1, 4, 1, 1, 4, 4, 1, 4 };
    var rng: Random.DefaultPrng = .init(if (with_increments) 47 else 37);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const head: [2]Tensor = try randomSkipHead(owned, random, f, h);

    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const dense_tanh: WorldForm = .dense_tanh;
    var kit: LatentKit(zn_mlp) = try .initInForm(&host, f, r, a, h, rows, steps, lead, 0, dense_tanh, heads);
    kit.skips = &schedule;
    // The increments' statistics after the kit's blocks.
    const increments_at: u32 = kit.total;
    if (with_increments) {
        kit.increments_at = increments_at;
    }
    const acts_floats: u32 = increments_at + 2 * f;
    host.element_count = @max(acts_floats, @max(kit.dtotal, kit.param_count));
    host.upload(.params, try packTwoHeads(owned, params, head, kit.param_count));
    const staging: []f32 = try owned.alloc(f32, acts_floats);
    stageInputs(kit, staging, random);
    for (1..steps + 1) |step| {
        for (staging[kit.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    stageIncrements(staging, increments_at, f, random);
    host.upload(.acts, staging);
    kit.forward();
    kit.backward();
    const kit_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;

    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    var vars: [8]Var = undefined;
    for (&vars, params) |*v, p| {
        v.* = try g.parameter(p);
    }
    const head_vars = [2]Var{ try g.parameter(head[0]), try g.parameter(head[1]) };
    const ones_t: Tensor = try .alloc(owned, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    const ones: Var = try g.constant(ones_t);
    var increments: ?[2]Var = null;
    if (with_increments) {
        const mean: Var = try g.constant(try blockTensor(owned, staging, increments_at, 1, f, 0, f));
        const spread: Var = try g.constant(try blockTensor(owned, staging, increments_at + f, 1, f, 0, f));
        increments = .{ try g.matmul(ones, mean), try g.matmul(ones, spread) };
    }
    var z: Var = try g.constant(try blockTensor(owned, staging, kit.blockX(0), rows, kit.width, kit.lead, f));
    var states: [steps]Var = undefined;
    var total: ?Var = null;
    for (0..steps) |step| {
        const k: u32 = @intCast(step);
        const block: u32 = kit.blockX(k);
        const ref: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f, r));
        const act: Var = try g.constant(try blockTensor(owned, staging, block, rows, kit.width, kit.lead + f + r, a));
        const target: Var = try g.constant(try blockTensor(owned, staging, kit.blockT(k + 1), rows, f, 0, f));
        z = try twoHeadStep(g, vars, head_vars, z, ref, act, ones, schedule[step], heads.projection_steps, increments);
        states[step] = z;
        const term: Var = try g.mseLoss(z, target);
        total = if (total) |t| try g.add(t, term) else term;
    }
    try g.backward(total.?);

    var worst_state: f32 = 0.0;
    var largest_state: f32 = 0.0;
    for (states, 1..) |state, step| {
        const graph_state: []const f32 = g.valueOf(state).data;
        const kit_state: []const f32 = kit_acts[kit.blockZ(@intCast(step))..][0..graph_state.len];
        for (graph_state, kit_state) |expected, computed| {
            worst_state = @max(worst_state, gapInUnits(expected, computed, 1.0));
            largest_state = @max(largest_state, @abs(expected));
        }
    }
    var worst: f32 = 0.0;
    var largest: f32 = 0.0;
    var at: usize = 0;
    for (vars ++ head_vars) |parameter| {
        const cpu: Tensor = try g.gradOf(parameter);
        for (cpu.data) |expected| {
            worst = @max(worst, gapInUnits(kit_grads[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    }
    var checks: report.Checks = .{};
    checks.holds(at == kit.param_count, "{d} gradients for {d} weights\n", .{ at, kit.param_count });
    report.print("\n  two heads vs zimrnum (lead {d}, increments {}), {d} weights: states within {e} (largest {e}), " ++
        "worst gradient difference {e} (largest {e})\n", .{
        lead,
        with_increments,
        at,
        worst_state,
        largest_state,
        worst,
        largest,
    });
    // The dense model's bars against the CPU model's step and graph (the tests above).
    checks.holds(worst_state <= 1.0e-5 * largest_state, "the states differ by {e}\n", .{worst_state});
    checks.holds(worst <= 1.0e-4 * largest, "the gradients differ by {e}\n", .{worst});
    try checks.finish();
}

test "robot_latent_kit: two heads - steps of 1 and 4 toward a projection 6 on, and every gradient, are zimrnum's" {
    try twoHeadsMatch(0, false);
}

test "robot_latent_kit: two heads with goal columns in front, and in units of the typical change" {
    try twoHeadsMatch(291, false);
    try twoHeadsMatch(0, true);
}

test "robot_latent_kit: two heads taking single decisions in units of the typical change are one head, bit for bit" {
    // In units of the typical change a step of one decision takes 1 x (mean + spread x output) - the one-head
    // model's step exactly. A kit with the skip head and every step of 1 against the kit without it, the skip head's
    // weights random: every state, and every weight's gradient of the trunk and the one-step head, identical to the
    // bit; the skip head's gradient zero.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(43);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const head: [2]Tensor = try randomSkipHead(owned, random, f, h);

    var plain_host: compute_host.Compute(zn_mlp) = .initCpu();
    var plain: LatentKit(zn_mlp) = try .init(&plain_host, f, r, a, h, rows, steps, 0, 0);
    var heads_host: compute_host.Compute(zn_mlp) = .initCpu();
    const dense_tanh: WorldForm = .dense_tanh;
    const heads: WorldHeads = .{ .skip_steps = 4, .projection_steps = 6 };
    var two: LatentKit(zn_mlp) = try .initInForm(&heads_host, f, r, a, h, rows, steps, 0, 0, dense_tanh, heads);
    // The same blocks in both - the heads add weights, not activations - and the increments after them.
    try expectEqual(plain.total, two.total);
    const increments_at: u32 = plain.total;
    plain.increments_at = increments_at;
    two.increments_at = increments_at;
    const acts_floats: u32 = increments_at + 2 * f;
    plain_host.element_count = @max(acts_floats, @max(plain.dtotal, plain.param_count));
    heads_host.element_count = @max(acts_floats, @max(two.dtotal, two.param_count));
    const plain_weights: []f32 = try owned.alloc(f32, plain.param_count);
    plain.packWeights(params, plain_weights);
    const two_weights: []f32 = try packTwoHeads(owned, params, head, two.param_count);
    const staging: []f32 = try owned.alloc(f32, acts_floats);
    stageInputs(plain, staging, random);
    for (1..steps + 1) |step| {
        for (staging[plain.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    stageIncrements(staging, increments_at, f, random);
    // One kit after the other: the CPU pipes share the module's buffers, so each kit's numbers are copied out
    // before the other runs.
    plain_host.upload(.params, plain_weights);
    plain_host.upload(.acts, staging);
    plain.forward();
    plain.backward();
    const plain_acts: []const f32 = try owned.dupe(f32, plain_host.readLatest(.acts) orelse return error.NoReadback);
    const plain_grads: []const f32 = try owned.dupe(f32, plain_host.readLatest(.grads) orelse return error.NoReadback);
    heads_host.upload(.params, two_weights);
    heads_host.upload(.acts, staging);
    two.forward();
    two.backward();
    const two_acts: []const f32 = heads_host.readLatest(.acts) orelse return error.NoReadback;
    const two_grads: []const f32 = heads_host.readLatest(.grads) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    for (1..steps + 1) |step| {
        const k: u32 = @intCast(step);
        const plain_states: []const f32 = plain_acts[plain.blockZ(k)..][0 .. rows * f];
        const two_states: []const f32 = two_acts[two.blockZ(k)..][0 .. rows * f];
        checks.holds(eql(f32, plain_states, two_states), "step {d}'s states differ\n", .{step});
    }
    const shared: usize = plain.param_count;
    checks.holds(eql(f32, plain_grads[0..shared], two_grads[0..shared]), "the shared weights' gradients differ\n", .{});
    var skip_head_gradient_is_zero: bool = true;
    for (two_grads[shared..two.param_count]) |gradient| {
        skip_head_gradient_is_zero = skip_head_gradient_is_zero and gradient == 0;
    }
    checks.holds(skip_head_gradient_is_zero, "the unused skip head has a gradient\n", .{});
    try checks.finish();
}

test "robot_latent_kit: the gather on a schedule - each step from its record, the mean action over its jump" {
    // ONE WINDOW of three jumps - skips 1, 2 and 3, record offsets 0, 1, 3, 6 - gathered from a ring of one
    // character's 8 records, each record's numbers its own, by `lat_gather` itself: the start state is record 0's,
    // the targets records 1, 3 and 6's; each block's reference is the table row of the record its jump ends on; its
    // action the mean of the actions over the jump's records.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 2;
    const r: u32 = 1;
    const a: u32 = 2;
    const steps: u32 = 3;
    const capacity: u32 = 8;
    const record_width: u32 = zn_mlp.latRecordWidth(f, a);
    const table_width: u32 = zn_mlp.latTableWidth(f, r);
    const width: u32 = f + r + a;
    // The ring in the replay's own buffer, from 0. The acts: the wide blocks, the targets, the tables (a row per
    // record, its number the record's), the normaliser (means 0, spreads 1), the start, the schedule, and the
    // steps' clocks (`zn_mlp.lat_window_clocks`).
    const ring_at: u32 = 0;
    const blocks_at: u32 = 0;
    const targets_at: u32 = blocks_at + (steps + 1) * width;
    const table_at: u32 = targets_at + steps * f;
    const norm_at: u32 = table_at + capacity * table_width;
    const starts_at: u32 = norm_at + 2 * f;
    const schedule_at: u32 = starts_at + 2;
    const clocks_at: u32 = schedule_at + steps + 1;
    const total: u32 = clocks_at + (steps + 2) * zn_mlp.lat_record_clock_numbers;
    const acts: []f32 = try owned.alloc(f32, total);
    @memset(acts, 0.0);
    const ring: []f32 = try owned.alloc(f32, capacity * record_width);
    @memset(ring, 0.0);
    for (0..capacity) |record| {
        const at: usize = ring_at + record * record_width;
        const number: f32 = _f32(_u32(record));
        ring[at] = 10 * number;
        ring[at + 1] = 10 * number + 1;
        ring[at + f] = number;
        ring[at + f + 1] = number * number;
        // Each record's playhead: its own row as the origin, no steps, the clips' own speed.
        const playhead_at: u32 = zn_mlp.latRecordClock(f, a);
        ring[at + playhead_at] = number;
        ring[at + playhead_at + 2] = 1;
        acts[table_at + record * table_width + f] = 100 + number;
    }
    acts[norm_at + f] = 1;
    acts[norm_at + f + 1] = 1;
    const offsets = [steps + 1]f32{ 0, 1, 3, 6 };
    @memcpy(acts[schedule_at..][0 .. steps + 1], &offsets);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = total;
    host.upload(.acts, acts);
    host.uploadAt(.ring, ring_at, ring);
    host.params = .{
        .rows = 1,
        .lat_features = f,
        .lat_references = r,
        .lat_actions = a,
        .lat_steps = steps,
        .lat_envs = 1,
        .lat_capacity = capacity,
        .ring_off = ring_at,
        .table_off = table_at,
        .norm_off = norm_at,
        .starts_off = starts_at,
        .blocks_off = blocks_at,
        .targets_off = targets_at,
        .lat_schedule_on = 1,
        .lat_schedule_at = schedule_at,
        .lat_clocks_off = clocks_at,
    };
    host.run("lat_window_clocks", steps + 2);
    host.run("lat_gather", (steps + 1) * width);
    const gathered: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    checks.holds(gathered[blocks_at] == 0 and gathered[blocks_at + 1] == 1, "the start is not record 0's\n", .{});
    const ends = [steps]u32{ 1, 3, 6 };
    const firsts = [steps]u32{ 0, 1, 3 };
    for (0..steps) |step| {
        const end: f32 = _f32(ends[step]);
        const target: []const f32 = gathered[targets_at + step * f ..][0..f];
        checks.holds(target[0] == 10 * end and target[1] == 10 * end + 1, "jump {d}'s target is not record {d}'s\n", .{
            step,
            ends[step],
        });
        const block: []const f32 = gathered[blocks_at + step * width ..][0..width];
        checks.holds(block[f] == 100 + end, "jump {d}'s reference {d}, not record {d}'s frame\n", .{
            step,
            block[f],
            ends[step],
        });
        var first_sum: f32 = 0;
        var second_sum: f32 = 0;
        for (firsts[step]..ends[step]) |record| {
            const number: f32 = _f32(_u32(record));
            first_sum += number;
            second_sum += number * number;
        }
        const skip: f32 = _f32(ends[step] - firsts[step]);
        const action: []const f32 = block[f + r ..][0..a];
        checks.holds(action[0] == first_sum / skip and action[1] == second_sum / skip, "jump {d}'s action {d}, {d}: " ++
            "not the mean over its records\n", .{ step, action[0], action[1] });
    }
    try checks.finish();
}

test "robot_latent_kit: the change in units of the typical change - the same model as its last layer scaled" {
    // A world model predicting each feature's change in units of its typical change (mean + spread x output) is the
    // world model whose last layer is that scaling folded in: each output column of W3 times the feature's spread, its
    // bias times the spread plus the mean. Kit A runs with planted statistics; kit B, without them, with the folded
    // weights. Their rollouts must predict the same states; their gradients must be the same in layers 1 and 2, and in
    // layer 3 A's must be B's times each feature's spread - the chain rule through the scaling, which `changeGradient`
    // applies.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(29);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, 0, 0);
    // The statistics after the kit's own activations.
    const increments_at: u32 = kit.total;
    host.element_count = @max(kit.total + 2 * f, @max(kit.dtotal, kit.param_count));
    const weights: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(params, weights);
    const staging: []f32 = try owned.alloc(f32, kit.total + 2 * f);
    stageInputs(kit, staging[0..kit.total], random);
    for (1..steps + 1) |step| {
        for (staging[kit.blockT(@intCast(step))..][0 .. rows * f]) |*t| {
            t.* = random.floatNorm(f32);
        }
    }
    const change_means: []f32 = staging[increments_at..][0..f];
    const change_spreads: []f32 = staging[increments_at + f ..][0..f];
    for (change_means, change_spreads) |*mean, *spread| {
        mean.* = 0.05 * random.floatNorm(f32);
        spread.* = 0.1 + random.float(f32);
    }
    // Kit A: the statistics on, the weights as they are.
    kit.increments_at = increments_at;
    host.upload(.params, weights);
    host.upload(.acts, staging);
    kit.forward();
    kit.backward();
    const state_floats: usize = steps * rows * f;
    const scaled_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const scaled_states: []f32 = try owned.dupe(f32, scaled_acts[kit.z_at..][0..state_floats]);
    const scaled_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    const scaled_gradients: []f32 = try owned.dupe(f32, scaled_grads[0..kit.param_count]);
    // Kit B: no statistics, the scaling folded into the last layer - W3 [hidden][feature], then b3.
    kit.increments_at = null;
    const folded: []f32 = try owned.dupe(f32, weights);
    for (0..h) |unit| {
        for (0..f) |feature| {
            folded[kit.w3 + unit * f + feature] *= change_spreads[feature];
        }
    }
    for (0..f) |feature| {
        const bias_at: usize = kit.w3 + h * f + feature;
        folded[bias_at] = folded[bias_at] * change_spreads[feature] + change_means[feature];
    }
    host.upload(.params, folded);
    host.upload(.acts, staging);
    kit.forward();
    kit.backward();
    const folded_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const folded_states: []const f32 = folded_acts[kit.z_at..][0..state_floats];
    const folded_grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    const folded_gradients: []const f32 = folded_grads[0..kit.param_count];
    for (scaled_states, folded_states) |scaled, plain| {
        try expectApproxEqAbs(plain, scaled, 1e-4 * @max(1.0, @abs(plain)));
    }
    for (0..kit.param_count) |at| {
        const in_last_layer: bool = at >= kit.w3;
        const feature: usize = if (in_last_layer) (at - kit.w3) % f else 0;
        const scale: f32 = if (in_last_layer) change_spreads[feature] else 1.0;
        const expected: f32 = folded_gradients[at] * scale;
        try expectApproxEqAbs(expected, scaled_gradients[at], 1e-3 * @max(1.0, @abs(expected)));
    }
}

test "robot_latent_kit: every region is checked against its own buffer - the phone fits, eight times it does not" {
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    // The plan's phone configuration - 32 rows, width 256, 8 steps, ~470k floats of activations -
    // fits the enlarged activation buffer.
    const phone: LatentKit(zn_mlp) = try .init(&host, 291, 70, 35, 256, 32, 8, 0, 0);
    try expect(phone.total <= zn_mlp.acts_len);
    // Eight times the rows overflows it - about 3.8M floats of activations, past the activation
    // buffer's 2.1M - and is refused by name.
    const too_big = LatentKit(zn_mlp).init(&host, 291, 70, 35, 256, 256, 8, 0, 0);
    try expectError(error.KitActivationsTooSmall, too_big);
}

fn randomTensor(owned: Allocator, random: Random, rows: u32, cols: u32) !Tensor {
    const t: Tensor = try .alloc(owned, &.{ rows, cols });
    for (t.data) |*x| {
        x.* = random.floatNorm(f32);
    }
    return t;
}

test "robot_latent_kit: Adam on the kit takes the CPU model's step" {
    // The optimiser alone: the kit and the CPU model's AdamSet given IDENTICAL gradients (the real
    // gradients of the rollout's loss, from zimrnum) for three steps, so the moments and the bias
    // corrections at t = 1, 2, 3 are all exercised. Identical gradients because the gradients are
    // already checked, and because rounding-level differences in them can flip the SIGN of Adam's
    // first step for a weight whose gradient is near zero - which would test the gradients again,
    // badly, rather than the optimiser.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 4;
    var rng: Random.DefaultPrng = .init(31);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, 0, 0);
    host.element_count = kit.param_count;
    const packed_weights: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(params, packed_weights);
    host.upload(.params, packed_weights);
    const zeros: []f32 = try owned.alloc(f32, kit.param_count);
    @memset(zeros, 0.0);
    host.upload(.adam_m, zeros);
    host.upload(.adam_v, zeros);

    // Realistic gradients: the CPU model's loss on a random batch, through zimrnum.
    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    var vars: [8]Var = undefined;
    for (&vars, params) |*v, p| {
        v.* = try g.parameter(p);
    }
    const ones_t: Tensor = try .alloc(owned, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    const ones: Var = try g.constant(ones_t);
    var z: Var = try g.constant(try randomTensor(owned, random, rows, f));
    var total: ?Var = null;
    for (0..steps) |_| {
        const ref: Var = try g.constant(try randomTensor(owned, random, rows, r));
        const act: Var = try g.constant(try randomTensor(owned, random, rows, a));
        z = try latent.LatentWorld.step(g, vars, z, ref, act, ones);
        const term: Var = try g.mseLoss(z, try g.constant(try randomTensor(owned, random, rows, f)));
        total = if (total) |t| try g.add(t, term) else term;
    }
    try g.backward(try g.scale(total.?, 1.0 / _f32(steps)));
    const packed_grads: []f32 = try owned.alloc(f32, kit.param_count);
    var at: usize = 0;
    for (vars) |v| {
        const grad: Tensor = try g.gradOf(v);
        @memcpy(packed_grads[at..][0..grad.data.len], grad.data);
        at += grad.data.len;
    }
    host.upload(.grads, packed_grads);

    // Three steps each: the kit's Adam, and zimrnum's `adamStep` - the very call the CPU model's
    // AdamSet makes per tensor (called directly, so this file need not import robot_gym and run its
    // tests too).
    var moments: [8]Tensor = undefined;
    var velocities: [8]Tensor = undefined;
    for (&moments, &velocities, params) |*m, *v, p| {
        m.* = try Tensor.alloc(owned, p.shape[0..p.rank]);
        v.* = try Tensor.alloc(owned, p.shape[0..p.rank]);
        @memset(m.data, 0.0);
        @memset(v.data, 0.0);
    }
    for (1..4) |t| {
        kit.adamStep(1.0e-3, @intCast(t), 1.0);
        for (params, vars, moments, velocities) |p, v, m, vel| {
            try zn.adamStep(f32, p, p, try g.gradOf(v), m, vel, .{ .rate = 1.0e-3 }, t);
        }
    }
    const kit_weights: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    kit.packWeights(params, packed_weights);
    var worst: f32 = 0.0;
    for (kit_weights[0..kit.param_count], packed_weights) |gpu, cpu| {
        worst = @max(worst, gapInUnits(gpu, cpu, 1.0));
    }
    report.print("\n  kit Adam vs AdamSet, 3 steps, {d} weights: worst difference {e}\n", .{
        kit.param_count,
        worst,
    });
    // Three steps of rate 1e-3 move a weight up to ~3e-3; a wrong beta or bias correction would be
    // off by ~1e-4. Different rounding of the corrections is ~1e-9.
    try expect(worst <= 1.0e-6);
}

test "robot_latent_kit: a ring record is its live floats padded to four, as a simulator's block is" {
    // Geno's record: 387 features, 75 actions, the clock's 15 and the root's pose of 7 are 484 live floats - a record
    // of 484, no padding.
    try expectEqual(@as(u32, 484), zn_mlp.latRecordWidth(387, 75));
    // Live floats that are a multiple of four already take no padding: 2 features, the clock and the pose are 24;
    // 3 features are 25, padded to 28.
    try expectEqual(@as(u32, 24), zn_mlp.latRecordWidth(2, 0));
    try expectEqual(@as(u32, 28), zn_mlp.latRecordWidth(3, 0));
    // For every size: a multiple of four, never fewer than the live floats, never four or more above them - and the
    // root pose, the last live floats, inside the record, right after the clock.
    var features: u32 = 1;
    while (features <= 9) : (features += 1) {
        var actions: u32 = 0;
        while (actions <= 5) : (actions += 1) {
            const record_numbers: u32 = zn_mlp.lat_record_clock_numbers + zn_mlp.lat_root_pose_numbers;
            const live_floats: u32 = features + actions + record_numbers;
            const width: u32 = zn_mlp.latRecordWidth(features, actions);
            try expectEqual(@as(u32, 0), width % 4);
            try expect(width >= live_floats);
            try expect(width - live_floats < 4);
            const pose_at: u32 = zn_mlp.latRecordRootPose(features, actions);
            const clock_at: u32 = zn_mlp.latRecordClock(features, actions);
            try expectEqual(clock_at + zn_mlp.lat_record_clock_numbers, pose_at);
            try expect(pose_at + zn_mlp.lat_root_pose_numbers <= width);
        }
    }
}

test "robot_latent_kit: the resident tables and ring hold exactly what the CPU would compute" {
    // A real fleet on the baked get-up clip (no retargeting: fast), stepped 40 times with the ring
    // appended after every step; then the kit's buffer read back and held against features computed
    // independently, by the same functions, for records and frames across the live range. BITWISE:
    // the same code on the same numbers - what this checks is the ADDRESSING (slots, rows, lockstep),
    // which is where a bug in resident data would hide.
    const gpa: Allocator = testing_allocator;
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const io: Io = threaded.io();
    const codecs = @import("codecs.zig");
    const mjcf = @import("mjcf.zig");
    const robot_mjcf = @import("robot_mjcf.zig");
    const xml: []const u8 = @embedFile("tests/fixtures/robot/humanoid_flex2.xml");
    var doc: codecs.xml.Document = try codecs.xml.parse(gpa, xml, null);
    defer doc.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &doc);
    defer robot.deinit();
    var options: rbt.Options = .{
        .timestep = 1.0 / 60.0,
        .gravity = vec(0, 0, -9.81),
        .max_contacts = 256,
    };
    options.solver.algorithm = .newton;
    var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &robot, options);
    defer imported.deinit();
    const m: *rbt.Model = &imported.model;
    const baked: []u8 = blk: {
        var file: Io.File = Io.Dir.cwd().openFile(io, "examples/getup_train/getup.zclip", .{}) catch
            return error.SkipZigTest;
        defer file.close(io);
        const info: Io.File.Stat = try file.stat(io);
        const bytes: []u8 = try gpa.alloc(u8, info.size);
        _ = try file.readPositionalAll(io, bytes, 0);
        break :blk bytes;
    };
    defer gpa.free(baked);
    var clip: dance.Clip = try .fromBytes(gpa, baked);
    defer clip.deinit();
    const fleet: *track.Fleet = try .init(gpa, m, &.{&clip}, .{ .envs = 4, .capacity = 32 });
    defer fleet.deinit();

    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, 1000, 4, 2, 4);
    defer resident.deinit();
    // A readback reaches the tables in the activations and the ring in its own buffer.
    host.element_count = @max(resident.end, resident.ring_end);
    _ = try resident.uploadTables(fleet);
    const actions: []f32 = try gpa.alloc(f32, 4 * track.actionSize(m));
    defer gpa.free(actions);
    for (actions, 0..) |*action, i| {
        action.* = 0.01 * _f32(i % 7);
    }
    for (0..40) |_| {
        _ = fleet.step(actions);
        resident.appendLatest(fleet);
    }
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;

    var state: track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const expected: []f32 = try gpa.alloc(f32, resident.row);
    defer gpa.free(expected);
    // The ring, in the replay's own buffer: every character, every index still live (the last 32 of 40).
    const records: []const f32 = host.readLatest(.ring) orelse return error.NoReadback;
    var checked: usize = 0;
    for (0..4) |env| {
        var index: u64 = 8;
        while (index < 40) : (index += 1) {
            const at: u32 = resident.ring.recordAt(env, index);
            fleet.stateAt(env, index, &data, &state);
            track.local(state, fleet.root, expected[0..resident.features]);
            try expect(eql(f32, expected[0..resident.features], records[at..][0..resident.features]));
            const action: []const f32 = records[at + resident.features ..][0..resident.actions];
            try expect(eql(f32, fleet.replay.actionAt(env, index), action));
            // The reference's playhead: the origin's row among the tables' (the one clip's rows start at 0), the
            // steps played since, the speed.
            const head: rbt.ReferencePlayhead = fleet.replay.playheadAt(env, index);
            const playhead_at: u32 = at + zn_mlp.latRecordClock(resident.features, resident.actions);
            try expect(records[playhead_at] == _f32(head.origin));
            try expect(records[playhead_at + 1] == _f32(head.steps));
            try expect(records[playhead_at + 2] == head.speed);
            // The root's world pose: the state's root, as a pose writes itself down (`Pose.numbers`).
            const root_pose: rbt.Pose = .{
                .pos = state.positions[fleet.root],
                .rot = state.rotations[fleet.root],
            };
            const pose_numbers: [zn_mlp.lat_root_pose_numbers]f32 = root_pose.numbers();
            const pose_at: u32 = at + zn_mlp.latRecordRootPose(resident.features, resident.actions);
            try expect(eql(f32, &pose_numbers, records[pose_at..][0..zn_mlp.lat_root_pose_numbers]));
            checked += 1;
        }
    }
    // The table: frames across the clip - the reference's features, its encoded targets, its root's world pose; that
    // pose the very numbers the device's judgement and policy inputs read for the root (`clipReferenceBodies`).
    const body_numbers: usize = rbt.reference_body_numbers;
    const reference_bodies: []f32 = try gpa.alloc(f32, clip.frame_count * m.body_count * body_numbers);
    defer gpa.free(reference_bodies);
    fleet.clipReferenceBodies(&clip, &data, &state, reference_bodies);
    for ([_]usize{ 0, 1, 150, 299 }) |frame| {
        const at: u32 = resident.rowAt(0, frame);
        fleet.referenceStateInto(&clip, @intCast(frame), &data, &state);
        track.local(state, fleet.root, expected[0..resident.features]);
        const clip_pose: []const f32 = clip.pose(frame)[clip.nq - m.coordinate_count ..];
        track.encodeTargets(m, clip_pose, expected[resident.features..][0..resident.references]);
        const root_pose: rbt.Pose = .{
            .pos = state.positions[fleet.root],
            .rot = state.rotations[fleet.root],
        };
        const pose_numbers: [zn_mlp.lat_root_pose_numbers]f32 = root_pose.numbers();
        const pose_at: u32 = zn_mlp.latTableRootPose(resident.features, resident.references);
        @memcpy(expected[pose_at..][0..zn_mlp.lat_root_pose_numbers], &pose_numbers);
        const root_velocity: Vec = state.velocities[fleet.root];
        const root_angular: Vec = state.angular[fleet.root];
        const motion_numbers: [zn_mlp.lat_root_motion_numbers]f32 = .{
            root_velocity[0],
            root_velocity[1],
            root_velocity[2],
            root_angular[0],
            root_angular[1],
            root_angular[2],
        };
        const motion_at: u32 = zn_mlp.latTableRootMotion(resident.features, resident.references);
        @memcpy(expected[motion_at..][0..zn_mlp.lat_root_motion_numbers], &motion_numbers);
        // The feet's contacts: zeros, as the fleet's task names no feet.
        const contacts_at: u32 = zn_mlp.latTableContacts(resident.features, resident.references);
        @memset(expected[contacts_at..][0..zn_mlp.lat_table_contacts], 0);
        try expect(eql(f32, expected, acts[at..][0..resident.row]));
        const root_entry: []const f32 = reference_bodies[(frame * m.body_count + fleet.root) * body_numbers ..];
        try expect(eql(f32, root_entry[0..3], acts[at + pose_at ..][0..3]));
        try expect(eql(f32, root_entry[4..8], acts[at + pose_at + 3 ..][0..4]));
        // The root's motion: the device's reference state's velocity and angular velocity, to the bit.
        try expect(eql(f32, root_entry[8..11], acts[at + motion_at ..][0..3]));
        try expect(eql(f32, root_entry[12..15], acts[at + motion_at + 3 ..][0..3]));
    }
    try expect(checked == 4 * 32);
}

/// A real fleet on the baked get-up clip, for the resident-data tests: no retargeting, so fast.
pub const FleetSetup = struct {
    gpa: Allocator,
    doc: @import("codecs.zig").xml.Document,
    robot: @import("mjcf.zig").Robot,
    imported: @import("robot_mjcf.zig").Imported,
    clip: dance.Clip,
    /// A second clip, for a fleet of two (`initTwoClips`).
    second_clip: ?dance.Clip = null,
    fleet: *track.Fleet,
    features: u32,
    references: u32,
    actions: u32,
    actions_buffer: []f32,

    pub fn init(self: *FleetSetup, gpa: Allocator) !void {
        return self.initFrom(gpa, "examples/getup_train/getup.zclip");
    }

    /// The same robot on TWO clips - the get-up pages' get-up and their dance - each character keeping one
    /// (`track.ClipAssignment.by_character`): character i on clip i mod 2.
    pub fn initTwoClips(self: *FleetSetup, gpa: Allocator) !void {
        try self.initFrom(gpa, "examples/getup_train/getup.zclip");
        errdefer self.deinit();
        var threaded: Io.Threaded = .init(gpa, .{});
        defer threaded.deinit();
        const io: Io = threaded.io();
        var file: Io.File = Io.Dir.cwd().openFile(io, "examples/getup_train/dance.zclip", .{}) catch
            return error.SkipZigTest;
        defer file.close(io);
        const info: Io.File.Stat = try file.stat(io);
        const baked: []u8 = try gpa.alloc(u8, info.size);
        defer gpa.free(baked);
        _ = try file.readPositionalAll(io, baked, 0);
        self.second_clip = try dance.Clip.fromBytes(gpa, baked);
        // A fleet of both, replacing the one-clip fleet.
        self.fleet.deinit();
        const m: *rbt.Model = &self.imported.model;
        self.fleet = try track.Fleet.init(gpa, m, &.{ &self.clip, &self.second_clip.? }, .{
            .envs = 4,
            .capacity = 32,
            .clip_assignment = .by_character,
        });
    }

    /// Everything built here is released again if a later step fails - including the skip when the
    /// baked clip is missing, which would otherwise leak the robot and fail the test on leaks
    /// instead of skipping it.
    fn initFrom(self: *FleetSetup, gpa: Allocator, clip_path: []const u8) !void {
        const codecs = @import("codecs.zig");
        const mjcf = @import("mjcf.zig");
        const robot_mjcf = @import("robot_mjcf.zig");
        var threaded: Io.Threaded = .init(gpa, .{});
        defer threaded.deinit();
        const io: Io = threaded.io();
        // whole-init-first: the whole struct first - defaults applied, every field named.
        self.* = .{
            .gpa = undefined,
            .doc = undefined,
            .robot = undefined,
            .imported = undefined,
            .clip = undefined,
            .second_clip = null,
            .fleet = undefined,
            .features = undefined,
            .references = undefined,
            .actions = undefined,
            .actions_buffer = undefined,
        };
        self.gpa = gpa;
        self.doc = try codecs.xml.parse(gpa, @embedFile("tests/fixtures/robot/humanoid_flex2.xml"), null);
        errdefer self.doc.deinit();
        self.robot = try mjcf.readRobot(gpa, &self.doc);
        errdefer self.robot.deinit();
        var options: rbt.Options = .{
            .timestep = 1.0 / 60.0,
            .gravity = vec(0, 0, -9.81),
            .max_contacts = 256,
        };
        options.solver.algorithm = .newton;
        self.imported = try robot_mjcf.build(gpa, &self.robot, options);
        errdefer self.imported.deinit();
        const m: *rbt.Model = &self.imported.model;
        var file: Io.File = Io.Dir.cwd().openFile(io, clip_path, .{}) catch
            return error.SkipZigTest;
        defer file.close(io);
        const info: Io.File.Stat = try file.stat(io);
        const baked: []u8 = try gpa.alloc(u8, info.size);
        defer gpa.free(baked);
        _ = try file.readPositionalAll(io, baked, 0);
        self.clip = try dance.Clip.fromBytes(gpa, baked);
        errdefer self.clip.deinit();
        self.fleet = try track.Fleet.init(gpa, m, &.{&self.clip}, .{ .envs = 4, .capacity = 32 });
        errdefer self.fleet.deinit();
        self.features = @intCast(track.localSize(m.body_count));
        self.references = @intCast(track.targetSize(m));
        self.actions = @intCast(track.actionSize(m));
        self.actions_buffer = try gpa.alloc(f32, 4 * self.actions);
        for (self.actions_buffer, 0..) |*action, i| {
            action.* = 0.01 * _f32(i % 7);
        }
    }

    /// The fleet built again with `task` in place of the default one - on the same clips, with the robot's body names,
    /// so that the task can name the robot's bodies.
    pub fn useTask(self: *FleetSetup, task: track.Task) !void {
        const m: *rbt.Model = &self.imported.model;
        var fleet_options: track.Fleet.Options = .{
            .envs = 4,
            .capacity = 32,
            .task = task,
            .body_names = self.imported.names,
        };
        // The clips as `initTwoClips` assigns them, when there are two: character i on clip i mod 2.
        var clips: [2]*const dance.Clip = .{ &self.clip, &self.clip };
        var clip_count: usize = 1;
        if (self.second_clip) |*second| {
            clips[1] = second;
            clip_count = 2;
            fleet_options.clip_assignment = .by_character;
        }
        const fleet: *track.Fleet = try .init(self.gpa, m, clips[0..clip_count], fleet_options);
        self.fleet.deinit();
        self.fleet = fleet;
    }

    pub fn deinit(self: *FleetSetup) void {
        self.gpa.free(self.actions_buffer);
        self.fleet.deinit();
        if (self.second_clip) |*second| {
            second.deinit();
        }
        self.clip.deinit();
        self.imported.deinit();
        self.robot.deinit();
        self.doc.deinit();
    }
};

test "a reference at a speed: the fleet's between two frames is the clip resampled at that speed, within the line" {
    // The baked get-up played at 0.8 from frame 8 against the same clip resampled at 0.8 (`dance.Clip.atSpeed`) and
    // played as captured from its frame 10 - the same time, 8 / 0.8 - step by step for 40 physics steps. The two
    // evaluations differ in what they interpolate: the fleet the two frames' states (each body's vectors on the line,
    // the velocities times the speed), the resampled clip the coordinates, posed by the tree. Between frames a
    // sixtieth of a second apart they agree within a millimetre and a degree, and their velocities within a few
    // centimetres a second; at whole frames - every fifth step - the positions to the float's rounding.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    var resampled: dance.Clip = try setup.clip.atSpeed(m, 0.8);
    defer resampled.deinit();
    const resampled_fleet: *track.Fleet = try .init(gpa, m, &.{&resampled}, .{ .envs = 1, .capacity = 32 });
    defer resampled_fleet.deinit();
    const fleet: *track.Fleet = setup.fleet;
    resampled_fleet.startAt(0, 0, 10);
    fleet.startAt(0, 0, 8);
    var largest_position_gap: f32 = 0;
    var largest_rotation_gap: f32 = 0;
    var largest_velocity_gap: f32 = 0;
    var largest_whole_frame_gap: f32 = 0;
    for (0..40) |step_index| {
        const step: u32 = @intCast(step_index);
        fleet.placePlayhead(0, .{ .origin = 8, .steps = step, .speed = 0.8 });
        fleet.referenceAt(&setup.clip, 0);
        resampled_fleet.placeReferenceAt(0, 10 + step);
        resampled_fleet.referenceAt(&resampled, 0);
        const between: track.State = fleet.reference.state;
        const plain: track.State = resampled_fleet.reference.state;
        const at_whole_frame: bool = step % 5 == 0;
        for (1..m.body_count) |body| {
            const position_gap: f32 = length3(between.positions[body] - plain.positions[body]);
            const alignment: f32 = @abs(dot4(between.rotations[body], plain.rotations[body]));
            const rotation_gap: f32 = 2 * acosRad(@min(alignment, 1));
            const velocity_gap: f32 = length3(between.velocities[body] - plain.velocities[body]);
            largest_position_gap = @max(largest_position_gap, position_gap);
            largest_rotation_gap = @max(largest_rotation_gap, rotation_gap);
            largest_velocity_gap = @max(largest_velocity_gap, velocity_gap);
            if (at_whole_frame) {
                largest_whole_frame_gap = @max(largest_whole_frame_gap, position_gap);
            }
        }
    }
    try expect(largest_position_gap < 1e-3);
    try expect(largest_rotation_gap < 0.0175);
    try expect(largest_velocity_gap < 0.05);
    try expect(largest_whole_frame_gap < 1e-5);
}

test "a blend in the fleet: the reference moved by its own velocities through it, the leaving motion where it begins" {
    // Character 1 on the dance, its reference blended at frame 60 into the dance's frame 200 over 18 physics steps
    // (0.3 s) at 0.9 of its speed, the reference read (`Fleet.referenceAt`) as each physics step moves it on
    // (`Fleet.advanceReferenceFrame`). Where the blend begins the reference is still the motion it leaves, to the bit.
    // From each step to the next, through the blend and past its end - the dance then placed on the blend's last
    // trajectory frame - every body moves as its velocities say (the trapezoid of the two steps' velocities, within a
    // millimetre: 0.2 mm measured), so nothing jumps and the blend's velocities are its motion's.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const fleet: *track.Fleet = setup.fleet;
    const env: usize = 1;
    fleet.startAt(env, 1, 60);
    const dance_clip: *const dance.Clip = fleet.clips[1];
    fleet.referenceAt(dance_clip, env);
    var previous: track.State = try .init(gpa, m.body_count);
    defer previous.deinit(gpa);
    previous.copyFrom(fleet.reference.state);
    const blend_steps: u32 = 18;
    fleet.startBlend(env, 1, 200, 0.9, blend_steps);
    fleet.referenceAt(dance_clip, env);
    for (1..m.body_count) |body| {
        inline for (0..3) |k| {
            try expectEqual(previous.positions[body][k], fleet.reference.state.positions[body][k]);
        }
    }
    const step_seconds: f32 = m.opt.timestep;
    var largest_gap: f32 = 0;
    for (0..blend_steps + 3) |_| {
        fleet.advanceReferenceFrame(env);
        fleet.referenceAt(dance_clip, env);
        const now: track.State = fleet.reference.state;
        for (1..m.body_count) |body| {
            const moved: Vec = now.positions[body] - previous.positions[body];
            const expected: Vec = splat(0.5 * step_seconds) * (now.velocities[body] + previous.velocities[body]);
            largest_gap = @max(largest_gap, length3(moved - expected));
        }
        previous.copyFrom(now);
    }
    report.print("\n  a blend in the fleet: the largest gap between a body's step and its velocities' {d:.5} m\n", .{
        largest_gap,
    });
    try expect(!fleet.blends[env].isBlending());
    try expect(!fleet.placements[env].isNone());
    try expect(largest_gap < 1e-3);
}

test "a way in the fleet: the reference cut to it and placed, home playing on, judged against home, the cut back" {
    // Character 1 on the dance at frame 60 - its home - given a way: the get-up's frame 30 at 0.9 of its speed,
    // placed on the character's own trajectory frame. Its reference is then the way, its root over the character's
    // on the floor and turned to its heading; its home is the dance where it stood, and plays on at its own speed
    // beside the way - where character 0, started on the same moment and never given a way, has its reference. A
    // decision stepped, the gap from home and the task's own limits are home's, not the way's. Cut back, the
    // reference is home where home has got to.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const fleet: *track.Fleet = setup.fleet;
    const get_up_clip_index: usize = 0;
    const dance_clip_index: usize = 1;
    const env: usize = 1;
    const twin_on_home: usize = 0;
    fleet.startAt(env, dance_clip_index, 60);
    fleet.startAt(twin_on_home, dance_clip_index, 60);
    try expect(!fleet.follows_way[env]);
    try expectEqual(dance_clip_index, fleet.homeClipOf(env));
    const home_clock_at_the_start: rbt.ReferenceClock = fleet.clockOf(env);

    const character_trajectory: rbt.Pose = fleet.characterTrajectory(env);
    const way: rbt.Way = .{ .clip = 0, .frame = 30, .speed = 0.9, .trajectory = .ofFloorPose(character_trajectory) };
    fleet.beginWay(env, way);
    try expect(fleet.follows_way[env]);
    try expectEqual(get_up_clip_index, fleet.clip_of[env]);
    try expectEqual(@as(u32, 30), fleet.frame[env]);
    try expectEqual(@as(f32, 0.9), fleet.playheads[env].speed);
    try expect(!fleet.blends[env].isBlending());
    // The way's root stands over the character's root on the floor, turned to the character's heading.
    fleet.referenceAt(fleet.clips[get_up_clip_index], env);
    const way_root: rbt.Pose = .{
        .pos = fleet.reference.state.positions[fleet.root],
        .rot = fleet.reference.state.rotations[fleet.root],
    };
    const way_trajectory: rbt.Pose = rbt.trajectoryOf(way_root);
    try expectApproxEqAbs(character_trajectory.pos[0], way_trajectory.pos[0], 1.0e-4);
    try expectApproxEqAbs(character_trajectory.pos[1], way_trajectory.pos[1], 1.0e-4);
    const heading_gap: f32 = rbt.angleBetween(character_trajectory.rot, way_trajectory.rot);
    try expect(heading_gap < 1.0e-3);
    // Home is the dance where it stood.
    try expectEqual(dance_clip_index, fleet.homeClipOf(env));
    const home_clock_kept: rbt.ReferenceClock = fleet.homeClockOf(env);
    try expectEqual(home_clock_at_the_start.head.origin, home_clock_kept.head.origin);
    try expectEqual(home_clock_at_the_start.head.steps, home_clock_kept.head.steps);
    try expectEqual(home_clock_at_the_start.head.speed, home_clock_kept.head.speed);

    // A decision stepped with no action: both clocks moved on by its physics steps, each at its own speed, and home
    // is to the bit the reference of the character that stayed on it.
    const actions: []f32 = try gpa.alloc(f32, fleet.options.envs * fleet.action_width);
    defer gpa.free(actions);
    @memset(actions, 0);
    const way_steps_before: u32 = fleet.playheads[env].steps;
    const home_steps_before: u32 = home_clock_kept.head.steps;
    _ = fleet.step(actions);
    const steps_moved_by_the_way: u32 = fleet.playheads[env].steps - way_steps_before;
    const steps_moved_by_home: u32 = fleet.homeClockOf(env).head.steps - home_steps_before;
    try expect(steps_moved_by_the_way >= 1);
    try expectEqual(steps_moved_by_the_way, steps_moved_by_home);
    try expectEqual(fleet.playheads[twin_on_home].steps, fleet.homeClockOf(env).head.steps);
    fleet.homeReferenceAt(env);
    fleet.referenceAt(fleet.clips[dance_clip_index], twin_on_home);
    for (1..m.body_count) |body| {
        inline for (0..3) |axis| {
            const home_number: f32 = fleet.home_reference.state.positions[body][axis];
            const twin_number: f32 = fleet.reference.state.positions[body][axis];
            try expectEqual(twin_number, home_number);
        }
    }
    // The gap the step kept is the gap from HOME - a decision's drift from the dance it started on - and by the task's
    // own limits the character still holds its home, whatever the get-up's frame it now follows looks like.
    var character_state: track.State = try .init(gpa, m.body_count);
    defer character_state.deinit(gpa);
    track.stateOf(m, &fleet.data[env], &character_state);
    const gap_from_home: rbt.ReturnGap = fleet.gapFromHome(character_state, fleet.home_reference.state);
    const gap_kept: rbt.ReturnGap = fleet.return_gaps[env];
    try expectEqual(gap_from_home.floor_distance, gap_kept.floor_distance);
    try expectEqual(gap_from_home.head_height_gap, gap_kept.head_height_gap);
    try expect(gap_kept.floor_distance < 0.2);
    try expect(!fleet.outside_own_limits[env]);
    report.print("\n  a way in the fleet: a decision on the way, {d:.3} m and {d:.3} m of head height from home\n", .{
        gap_kept.floor_distance,
        gap_kept.head_height_gap,
    });

    // Cut back: the reference is home again, where home has got to.
    const home_clock_before_the_cut: rbt.ReferenceClock = fleet.homeClockOf(env);
    fleet.returnHome(env);
    try expect(!fleet.follows_way[env]);
    try expectEqual(dance_clip_index, fleet.clip_of[env]);
    const clock_after_the_cut: rbt.ReferenceClock = fleet.clockOf(env);
    try expectEqual(home_clock_before_the_cut.head.origin, clock_after_the_cut.head.origin);
    try expectEqual(home_clock_before_the_cut.head.steps, clock_after_the_cut.head.steps);
    try expectEqual(home_clock_before_the_cut.head.speed, clock_after_the_cut.head.speed);
    try expect(clock_after_the_cut.placement.isNone());
}

test "robot_latent_kit: the ring lies in its own buffer - the activations hold the tables and the starts alone" {
    // The resident data of a real fleet (the baked get-up) laid out from float 1,000 of the activations: the ring from
    // the replay buffer's start, as long as its records (`RecordRing.floats`), and in the activations the tables
    // followed at once by the normaliser, the starts, their flags, their counted steps, their flags inside returns and
    // the bodies' limits - no record among them. And a replay too long for the pages' ring - 2,000 decisions of 4
    // characters - refused by the ring's name.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const start: u32 = 1000;
    const rows: u32 = 4;
    const slots: u32 = 2;
    const steps: u32 = 4;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, setup.fleet, start, rows, slots, steps);
    defer resident.deinit();
    try expectEqual(@as(u32, 0), resident.ring.at);
    try expectEqual(resident.ring.floats(), resident.ring_end);
    try expect(resident.ring_end <= zn_mlp.ring_len);
    const table_rows: u32 = @intCast(setup.clip.frame_count);
    try expectEqual(start + table_rows * resident.row, resident.norm_at);
    const normaliser_floats: u32 = 2 * setup.features;
    const starts_floats: u32 = slots * 2 * rows;
    const flags_floats: u32 = slots * rows;
    const counted_floats: u32 = slots * rows;
    const returns_floats: u32 = slots * rows;
    const limit_floats: u32 = setup.imported.model.body_count * zn_mlp.lat_limit_numbers;
    const before_limits: u32 = normaliser_floats + starts_floats + flags_floats + counted_floats + returns_floats;
    try expectEqual(resident.limits_at, resident.norm_at + before_limits);
    try expectEqual(resident.returns_at, resident.limits_at - returns_floats);
    try expectEqual(resident.counted_at, resident.returns_at - counted_floats);
    try expectEqual(resident.limits_at + limit_floats, resident.parents_at);
    // The parents, then the clocks of every row's gathered steps and one past them, then their kept bodies; then the
    // end.
    const body_count: u32 = @intCast(setup.imported.model.body_count);
    const clock_slots: u32 = rows * (steps + 2);
    try expectEqual(resident.parents_at + body_count, resident.clocks_at);
    try expectEqual(resident.clocks_at + clock_slots * zn_mlp.lat_record_clock_numbers, resident.kept_bodies_at);
    const kept_floats: u32 = clock_slots * body_count * zn_mlp.lat_kept_body_numbers;
    try expectEqual(resident.kept_bodies_at + kept_floats, resident.end);
    // THE RING TOO LONG for the pages' buffer.
    const long_replay: *track.Fleet = try .init(gpa, &setup.imported.model, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 2000,
    });
    defer long_replay.deinit();
    const record: u32 = zn_mlp.latRecordWidth(setup.features, setup.actions);
    try expect(4 * 2000 * record > zn_mlp.ring_len);
    try expectError(
        error.KitRingTooSmall,
        ResidentData(zn_mlp).init(gpa, &host, long_replay, start, rows, slots, steps),
    );
}

test "robot_latent_kit: a slot's table written again - as a whole upload would write it, the other clip's untouched" {
    // A SLOT (`ResidentData.uploadClipTable`): a clip whose frames the host rewrites in place while the run goes on.
    // The robot on its two clips; the dance's frames overwritten by the get-up's, frame after frame - the get-up's
    // round again where the dance is longer - and its table written again alone. Its rows are then what a whole upload
    // of the clips as they now are writes, to the bit; they are not what they were; the get-up's rows are as before.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, 1000, 4, 2, 4);
    defer resident.deinit();
    host.element_count = @max(resident.end, resident.ring_end);
    _ = try resident.uploadTables(fleet);
    const getup_numbers: usize = fleet.clips[0].frame_count * resident.row;
    const slot_numbers: usize = fleet.clips[1].frame_count * resident.row;
    const getup_at: u32 = resident.rowAt(0, 0);
    const slot_at: u32 = resident.rowAt(1, 0);
    const Rows = struct {
        getup: []f32,
        slot: []f32,

        fn read(
            rows_gpa: Allocator,
            acts: []const f32,
            at: [2]u32,
            numbers: [2]usize,
        ) !@This() {
            const getup: []f32 = try rows_gpa.dupe(f32, acts[at[0]..][0..numbers[0]]);
            errdefer rows_gpa.free(getup);
            const slot: []f32 = try rows_gpa.dupe(f32, acts[at[1]..][0..numbers[1]]);
            return .{ .getup = getup, .slot = slot };
        }

        fn free(rows: @This(), rows_gpa: Allocator) void {
            rows_gpa.free(rows.getup);
            rows_gpa.free(rows.slot);
        }
    };
    const places = [2]u32{ getup_at, slot_at };
    const sizes = [2]usize{ getup_numbers, slot_numbers };
    const before: Rows = try .read(gpa, host.readLatest(.acts) orelse return error.NoReadback, places, sizes);
    defer before.free(gpa);
    // The dance overwritten by the get-up, in place: the fleet's own clip, its frame count kept.
    const slot_clip: *dance.Clip = &setup.second_clip.?;
    const getup_clip: *const dance.Clip = &setup.clip;
    const numbers_a_frame: usize = slot_clip.nq;
    for (0..slot_clip.frame_count) |frame| {
        const source_frame: usize = frame % getup_clip.frame_count;
        const slot_pose: []f32 = slot_clip.targets[frame * numbers_a_frame ..][0..numbers_a_frame];
        @memcpy(slot_pose, getup_clip.pose(source_frame));
    }
    try resident.uploadClipTable(fleet, 1);
    const written: Rows = try .read(gpa, host.readLatest(.acts) orelse return error.NoReadback, places, sizes);
    defer written.free(gpa);
    _ = try resident.uploadTables(fleet);
    const whole: Rows = try .read(gpa, host.readLatest(.acts) orelse return error.NoReadback, places, sizes);
    defer whole.free(gpa);
    var checks: report.Checks = .{};
    checks.holds(eql(f32, written.slot, whole.slot), "the slot's rows written alone are not a whole upload's\n", .{});
    checks.holds(!eql(f32, written.slot, before.slot), "the slot's rows are what they were\n", .{});
    checks.holds(eql(f32, written.getup, before.getup), "the get-up's rows changed with the slot's\n", .{});
    report.print("a slot's table written again: {d} rows of {d} numbers, as a whole upload writes them\n", .{
        fleet.clips[1].frame_count,
        resident.row,
    });
    try checks.finish();
}

test "robot_latent_kit: the reference's feet in the tables - each clip's own contacts, and its own contact heights" {
    // The robot on its two clips, its task naming its feet, the left's then the right's. Every table row's two contacts
    // are what BlinkMimic's rule finds in its clip (`rbt.referenceFootContacts`) from the feet's heights and speeds
    // across the floor in the clip's reference states - each clip against its own floor; each foot is down at some
    // frames and up at others; every row's two contact heights are its clip's two floors plus the rule's margin, the
    // clips' differing; and the contact term's feet are the task's.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const task: track.Task = .{ .contact_feet = .{ "foot_left", "foot_right" } };
    try setup.useTask(task);
    const fleet: *track.Fleet = setup.fleet;
    const m: *rbt.Model = &setup.imported.model;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, 1000, 4, 2, 4);
    defer resident.deinit();
    host.element_count = @max(resident.end, resident.ring_end);
    const feet: [2]usize = try resident.uploadTables(fleet) orelse return error.NoContactFeet;
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    const named: [2]usize = (try track.contactFeet(task.contact_feet, setup.imported.names)).?;
    checks.holds(eql(usize, &feet, &named), "the feet {any}, the task's {any}\n", .{ feet, named });
    // Each clip's feet read by hand from its reference states, against its rows.
    var state: track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const rule: rbt.ReferenceContactRule = task.reference_contacts;
    const contacts_at: u32 = zn_mlp.latTableContacts(resident.features, resident.references);
    var floors: [4]f32 = undefined;
    var down_counts: [2]usize = .{ 0, 0 };
    var frame_total: usize = 0;
    for (fleet.clips, 0..) |clip, clip_index| {
        const frames: usize = clip.frame_count;
        const heights: []f32 = try gpa.alloc(f32, 2 * frames);
        defer gpa.free(heights);
        const speeds: []f32 = try gpa.alloc(f32, 2 * frames);
        defer gpa.free(speeds);
        for (0..frames) |frame| {
            fleet.referenceStateInto(clip, @intCast(frame), &data, &state);
            for (named, 0..) |foot, side| {
                const velocity: Vec = state.velocities[foot];
                heights[side * frames + frame] = state.positions[foot][2];
                speeds[side * frames + frame] = @sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
            }
        }
        const sorted: []f32 = try gpa.alloc(f32, frames);
        defer gpa.free(sorted);
        const expected: []f32 = try gpa.alloc(f32, frames);
        defer gpa.free(expected);
        for (0..2) |side| {
            const foot_heights: []const f32 = heights[side * frames ..][0..frames];
            const foot_speeds: []const f32 = speeds[side * frames ..][0..frames];
            const clip_floor: f32 = rbt.referenceFootContacts(foot_heights, foot_speeds, rule, sorted, expected);
            floors[2 * clip_index + side] = clip_floor;
            const contact_height: f32 = clip_floor + rule.margin;
            var rows_agree: bool = true;
            var heights_agree: bool = true;
            for (expected, 0..) |contact, frame| {
                const feet_at: u32 = resident.rowAt(clip_index, frame) + contacts_at;
                rows_agree = rows_agree and acts[feet_at + side] == contact;
                heights_agree = heights_agree and acts[feet_at + 2 + side] == contact_height;
                const down: usize = @trunc(contact);
                down_counts[side] += down;
            }
            checks.holds(rows_agree, "clip {d}, foot {d}: the table's contacts are not the rule's\n", .{
                clip_index,
                side,
            });
            checks.holds(heights_agree, "clip {d}, foot {d}: the table's heights are not the floor's {d} + margin\n", .{
                clip_index,
                side,
                clip_floor,
            });
        }
        frame_total += frames;
    }
    for (down_counts, 0..) |down_count, side| {
        checks.holds(down_count > 0 and down_count < frame_total, "foot {d} down at {d} of {d} frames\n", .{
            side,
            down_count,
            frame_total,
        });
    }
    // The clips' own heights differ: one height for both would misread a clip's feet.
    const clips_differ: bool = floors[0] != floors[2] or floors[1] != floors[3];
    checks.holds(clips_differ, "the two clips' floors are the same: {any}\n", .{floors});
    report.print("the reference's contacts: the left foot down at {d} of {d} frames, the right at {d}; floors " ++
        "{any} m, each foot down below its clip's floor plus {d:.3} m\n", .{
        down_counts[0],
        frame_total,
        down_counts[1],
        floors,
        rule.margin,
    });
    try checks.finish();
}

test "robot_latent_kit: the gather assembles on the GPU exactly the windows the CPU would" {
    // The resident ring and tables of a real fleet (the baked get-up), a normaliser, and windows the
    // CPU replay sampled; the kit's blocks read back and held against the CPU's own code - features
    // by `local`, normalised by `Normalizer.toNormal`, references by `encodeTargets`, actions from the
    // replay. BITWISE: the kernel normalises with the CPU's operations in the CPU's order.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const m: *const rbt.Model = fleet.m;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    const kit: LatentKit(zn_mlp) =
        try .init(&host, setup.features, setup.references, setup.actions, 16, rows, steps, 0, 0);
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    host.element_count = resident.end;
    _ = try resident.uploadTables(fleet);
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    // A normaliser with a different mean and spread for every feature, so a wrong index shows.
    const mean: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(spread);
    for (mean, spread, 0..) |*mu, *sigma, c| {
        mu.* = 0.01 * _f32(c % 13) - 0.05;
        sigma.* = 0.5 + 0.03 * _f32(c % 17);
    }
    const norm: latent.Normalizer = .{ .mean = mean, .spread = spread };
    resident.uploadNormalizer(norm);
    var rng: Random.DefaultPrng = .init(3);
    var starts: [4]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    resident.stageStarts(&starts, 0, steps);
    resident.gather(kit, 0);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;

    var state: track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const raw: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(raw);
    const expected: []f32 = try gpa.alloc(f32, @max(setup.features, setup.references));
    defer gpa.free(expected);
    for (starts, 0..) |start, row| {
        for (0..steps + 1) |step| {
            const index: u64 = start.index + step;
            fleet.stateAt(start.env, index, &data, &state);
            track.local(state, fleet.root, raw);
            norm.toNormal(raw, expected[0..setup.features]);
            const z_at: usize = if (step == 0)
                kit.blockX(0) + row * kit.width
            else
                kit.blockT(@intCast(step)) + row * setup.features;
            try expect(eql(f32, expected[0..setup.features], acts[z_at..][0..setup.features]));
            if (step < steps) {
                const block: usize = kit.blockX(@intCast(step)) + row * kit.width;
                // The pose the servo aimed at during this step: the next frame, clamped.
                const next: usize = @as(usize, fleet.replay.frameAt(start.env, index)) + 1;
                const frame: usize = @min(next, setup.clip.frame_count - 1);
                const pose: []const f32 = setup.clip.pose(frame)[setup.clip.nq - m.coordinate_count ..];
                track.encodeTargets(m, pose, expected[0..setup.references]);
                const ref: []const f32 = acts[block + setup.features ..][0..setup.references];
                try expect(eql(f32, expected[0..setup.references], ref));
                const action: []const f32 = acts[block + setup.features + setup.references ..][0..setup.actions];
                try expect(eql(f32, fleet.replay.actionAt(start.env, index), action));
            }
        }
    }
}

test "robot_latent_kit: windows staged from a second ring are gathered from that ring" {
    // The gather test's fleet, ring and tables; then a SECOND RING laid out after the resident's data, of one env:
    // the characters' env 2, copied in record by record. The same windows staged twice - env 2 from the characters'
    // ring, env 0 from the second - gather the same batch, to the bit. And the characters' own env 0 gathers another:
    // a gather that read the characters' ring for the second ring's windows would be seen.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    const kit: LatentKit(zn_mlp) =
        try .init(&host, setup.features, setup.references, setup.actions, 16, rows, steps, 0, 0);
    const slots: u32 = 2;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, slots, kit.steps);
    defer resident.deinit();
    // After the characters' ring in the replay's buffer, as a planner's candidates' ring is placed.
    var second_ring: kit_mod.RecordRing = .{
        .at = resident.ring_end,
        .envs = 1,
        .capacity = resident.ring.capacity,
        .record = resident.ring.record,
    };
    host.element_count = @max(resident.end, second_ring.at + second_ring.floats());
    _ = try resident.uploadTables(fleet);
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    // A normaliser with a different mean and spread for every feature, as the gather test's.
    const mean: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(spread);
    for (mean, spread, 0..) |*mu, *sigma, c| {
        mu.* = 0.01 * _f32(c % 13) - 0.05;
        sigma.* = 0.5 + 0.03 * _f32(c % 17);
    }
    resident.uploadNormalizer(.{ .mean = mean, .spread = spread });
    // THE SECOND RING: the characters' env `copied_env`, every record the characters' ring holds.
    const characters_ring: kit_mod.RecordRing = resident.ring;
    const held: kit_mod.RecordRing.HeldSteps = characters_ring.held().?;
    const copied_env: u32 = 2;
    const record: []f32 = try gpa.alloc(f32, characters_ring.record);
    defer gpa.free(record);
    var index: u64 = held.first;
    while (index <= held.last) : (index += 1) {
        const records_now: []const f32 = host.readLatest(.ring) orelse return error.NoReadback;
        @memcpy(record, records_now[characters_ring.recordAt(copied_env, index)..][0..record.len]);
        host.uploadAt(.ring, second_ring.recordAt(0, index), record);
        second_ring.markAppended(index);
    }
    // The windows: the ring's oldest record, two inside, the newest that fits. Each continues its episode where the
    // ring holds the record before it - all but the oldest, which is staged as opening: a window may continue only
    // from a record the ring still holds (`stageStartsFrom`).
    const first_indices = [4]u64{ held.first, held.first + 7, held.first + 14, held.last - steps };
    var from_characters: [4]Start = undefined;
    var from_second_ring: [4]Start = undefined;
    for (first_indices, &from_characters, &from_second_ring) |first_index, *characters_start, *second_start| {
        const record_before_held: bool = first_index > held.first;
        characters_start.* = .{ .env = copied_env, .index = first_index, .continues_episode = record_before_held };
        second_start.* = .{ .env = 0, .index = first_index, .continues_episode = record_before_held };
    }
    const batch_of_characters: []f32 = try gpa.alloc(f32, kit.total);
    defer gpa.free(batch_of_characters);
    resident.stageStarts(&from_characters, 0, steps);
    resident.gather(kit, 0);
    @memcpy(batch_of_characters, (host.readLatest(.acts) orelse return error.NoReadback)[0..kit.total]);
    const batch_of_second_ring: []f32 = try gpa.alloc(f32, kit.total);
    defer gpa.free(batch_of_second_ring);
    resident.stageStartsFrom(second_ring, &from_second_ring, 1, steps);
    resident.gather(kit, 1);
    @memcpy(batch_of_second_ring, (host.readLatest(.acts) orelse return error.NoReadback)[0..kit.total]);
    try expect(eql(u8, sliceAsBytes(batch_of_characters), sliceAsBytes(batch_of_second_ring)));
    // The characters' env 0 at the same indices: another batch.
    resident.stageStarts(&from_second_ring, 0, steps);
    resident.gather(kit, 0);
    const acts_after: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const batch_of_characters_env_0: []const f32 = acts_after[0..kit.total];
    try expect(!eql(f32, batch_of_characters_env_0, batch_of_second_ring));
}

/// A SUM AS THE STATISTICS' KERNELS ADD IT (`zn_mlp.statisticPartials`, `zn_mlp.statisticTotal`), on the host, in
/// f32: `terms` in chunks of `chunk_length`, each chunk added in order from 0, then the chunks' sums in order.
fn sumAsTheStatistics(terms: []const f32, chunk_length: usize) f32 {
    var total: f32 = 0;
    var chunk_start: usize = 0;
    while (chunk_start < terms.len) : (chunk_start += chunk_length) {
        const chunk_end: usize = @min(chunk_start + chunk_length, terms.len);
        var chunk_sum: f32 = 0;
        for (terms[chunk_start..chunk_end]) |term| {
            chunk_sum += term;
        }
        total += chunk_sum;
    }
    return total;
}

/// The chunks' length the kit gives a statistic of `terms` terms and `sum_count` sums, in a stats block's room for
/// its chunks' sums (`kit_mlp.runStatistic`).
fn statisticChunkLength(terms: usize, sum_count: u32) usize {
    const most_chunks: u32 = kit_mod.DeviceStats.partials_floats / sum_count;
    return zn_mlp.statisticChunkLength(@intCast(terms), most_chunks);
}

/// A RESPONSE AS `stat_pair_response` WORKS IT, on the host - its terms in their order, summed in its chunks, in f32:
/// the pairs' changes at one step's packed block, the predictions' at `predictions` and the recorded states' at
/// `targets`, pooled into the cosine and the length ratio. Memory: its terms in `gpa`, freed before it returns.
fn pairResponseOnTheHost(
    gpa: Allocator,
    predictions: []const f32,
    targets: []const f32,
    rows: usize,
    count: usize,
) ![2]f32 {
    const pair_terms: usize = rows / 2 * count;
    const products: []f32 = try gpa.alloc(f32, 3 * pair_terms);
    defer gpa.free(products);
    const dot_terms: []f32 = products[0..pair_terms];
    const physics_terms: []f32 = products[pair_terms..][0..pair_terms];
    const model_terms: []f32 = products[2 * pair_terms ..][0..pair_terms];
    for (0..rows / 2) |pair| {
        const first_row: usize = 2 * pair;
        const second_row: usize = first_row + 1;
        for (0..count) |number| {
            const term: usize = pair * count + number;
            const physics_change: f32 = targets[first_row * count + number] - targets[second_row * count + number];
            const model_change: f32 =
                predictions[first_row * count + number] - predictions[second_row * count + number];
            dot_terms[term] = physics_change * model_change;
            physics_terms[term] = physics_change * physics_change;
            model_terms[term] = model_change * model_change;
        }
    }
    const chunk_length: usize = statisticChunkLength(pair_terms, 3);
    const physics_dot_model: f32 = sumAsTheStatistics(dot_terms, chunk_length);
    const physics_squares: f32 = sumAsTheStatistics(physics_terms, chunk_length);
    const model_squares: f32 = sumAsTheStatistics(model_terms, chunk_length);
    const lengths_product: f32 = @sqrt(physics_squares * model_squares);
    const cosine: f32 = if (lengths_product > 0) physics_dot_model / lengths_product else 0;
    const length_ratio: f32 = if (physics_squares > 0) @sqrt(model_squares / physics_squares) else 0;
    return .{ cosine, length_ratio };
}

test "robot_latent_kit: the world model's gate numbers - its error, the no-change error, its answer to an action" {
    // A world model's measurement for its gate (`LatentKit.recordWorldModelGate`) on real windows of a fleet - four
    // rows, two pairs - rolled open loop on their recorded actions by a world model of fixed, varied weights. Each of
    // the six numbers against the same arithmetic on the host, on the very blocks read back - the kernels' terms in
    // their order, summed in their chunks, in f32 - to the bit. And none trivial: the errors above 0, each response's
    // cosine between -1 and 1 and not 0, its ratio above 0.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    var kit: LatentKit(zn_mlp) =
        try .init(&host, setup.features, setup.references, setup.actions, 16, rows, steps, 0, 0);
    kit.stats_at = kit.param_count + kit.policy_count;
    const stats_end: u32 = kit.stats_at.? + kit_mod.DeviceStats.floats;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 1, kit.steps);
    defer resident.deinit();
    host.element_count = @max(resident.end, stats_end);
    _ = try resident.uploadTables(fleet);
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    const mean: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, setup.features);
    defer gpa.free(spread);
    for (mean, spread, 0..) |*mu, *sigma, c| {
        mu.* = 0.01 * _f32(c % 13) - 0.05;
        sigma.* = 0.5 + 0.03 * _f32(c % 17);
    }
    resident.uploadNormalizer(.{ .mean = mean, .spread = spread });
    // The world model's weights: fixed and varied, so its predictions move from the first state, and differently for
    // different actions.
    const weights: []f32 = try gpa.alloc(f32, stats_end);
    defer gpa.free(weights);
    for (weights, 0..) |*weight, index| {
        weight.* = 0.05 * @sin(1.7 * _f32(index));
    }
    host.upload(.params, weights);
    var rng: Random.DefaultPrng = .init(5);
    var starts: [4]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    resident.stageStarts(&starts, 0, steps);
    resident.gather(kit, 0);
    kit.forwardRecorded();
    kit.recordWorldModelGate();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const found: []const f32 = (host.readLatest(.params) orelse return error.NoReadback)[kit.stats_at.?..stats_end];
    const Stats = kit_mod.DeviceStats;
    // THE HOST's NUMBERS, from the same blocks.
    const f: usize = setup.features;
    const window_numbers: usize = steps * rows * f;
    const predictions: []const f32 = acts[kit.z_at..][0..window_numbers];
    const targets: []const f32 = acts[kit.t_at..][0..window_numbers];
    // Each error's terms in the kernels' order - steps, rows, numbers - then summed in their chunks.
    const terms: []f32 = try gpa.alloc(f32, window_numbers);
    defer gpa.free(terms);
    const window_chunk: usize = statisticChunkLength(window_numbers, 1);
    for (predictions, targets, terms) |prediction, target, *term| {
        const difference: f32 = prediction - target;
        term.* = difference * difference;
    }
    const world_error: f32 = sumAsTheStatistics(terms, window_chunk) / _f32(window_numbers);
    for (0..steps) |step| {
        for (0..rows) |row| {
            const first_state: []const f32 = acts[kit.blockX(0) + kit.lead + row * kit.width ..][0..f];
            const row_at: usize = (step * rows + row) * f;
            const target_row: []const f32 = targets[row_at..][0..f];
            for (target_row, first_state, terms[row_at..][0..f]) |target, first, *term| {
                const difference: f32 = target - first;
                term.* = difference * difference;
            }
        }
    }
    const no_change_error: f32 = sumAsTheStatistics(terms, window_chunk) / _f32(window_numbers);
    const step_numbers: usize = rows * f;
    const first_response: [2]f32 =
        try pairResponseOnTheHost(gpa, predictions[0..step_numbers], targets[0..step_numbers], rows, f);
    const last_block_at: usize = (steps - 1) * step_numbers;
    const last_response: [2]f32 = try pairResponseOnTheHost(
        gpa,
        predictions[last_block_at..][0..step_numbers],
        targets[last_block_at..][0..step_numbers],
        rows,
        f,
    );
    // TO THE BIT.
    try expectEqual(world_error, found[Stats.slot("gate_world_error")]);
    try expectEqual(no_change_error, found[Stats.slot("gate_no_change_error")]);
    try expectEqual(first_response[0], found[Stats.slot("gate_first_response_cosine")]);
    try expectEqual(first_response[1], found[Stats.slot("gate_first_response_ratio")]);
    try expectEqual(last_response[0], found[Stats.slot("gate_last_response_cosine")]);
    try expectEqual(last_response[1], found[Stats.slot("gate_last_response_ratio")]);
    // NONE TRIVIAL.
    try expect(world_error > 0 and no_change_error > 0);
    for ([_][2]f32{ first_response, last_response }) |response| {
        try expect(response[0] != 0 and @abs(response[0]) <= 1);
        try expect(response[1] > 0);
    }
    report.print("\n  gate on four windows: error {e:.3} against no change {e:.3}; response cosine {d:.3} then " ++
        "{d:.3}, ratio {d:.3} then {d:.3}\n", .{
        world_error,
        no_change_error,
        first_response[0],
        last_response[0],
        first_response[1],
        last_response[1],
    });
}

test "robot_latent_kit: the world model's loss in its own units and its gate weighed - the host's sums, to the bit" {
    // The same windows as the gate's test, with the loss weights and the kinds' table a learner keeps
    // (`LatentKit.loss_weights_at`, `feature_kinds_at`): the log's eight numbers in the loss's own units
    // (`recordWorldModelLoss`) and the gate's two errors weighed (`recordWorldModelGate`), each against the host's
    // arithmetic on the very blocks read back - the terms in the kernels' order, summed in their chunks, in f32 - to
    // the bit. A kind's sum is the window's terms with every other kind's set to 0, which adds nothing exactly. And
    // none trivial: every kind holds features, and every number of the eight is above 0.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    var kit: LatentKit(zn_mlp) =
        try .init(&host, setup.features, setup.references, setup.actions, 16, rows, steps, 0, 0);
    kit.stats_at = kit.param_count + kit.policy_count;
    const stats_end: u32 = kit.stats_at.? + kit_mod.DeviceStats.reserved_floats;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 1, kit.steps);
    defer resident.deinit();
    const f: u32 = setup.features;
    // The weights and the kinds after the resident data, as a learner places them.
    const weights_at: u32 = resident.end;
    const kinds_at: u32 = weights_at + f;
    kit.loss_weights_at = weights_at;
    kit.feature_kinds_at = kinds_at;
    host.element_count = @max(kinds_at + f, stats_end);
    _ = try resident.uploadTables(fleet);
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    const mean: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(spread);
    for (mean, spread, 0..) |*mu, *sigma, c| {
        mu.* = 0.01 * _f32(c % 13) - 0.05;
        sigma.* = 0.5 + 0.03 * _f32(c % 17);
    }
    resident.uploadNormalizer(.{ .mean = mean, .spread = spread });
    const loss_weights: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(loss_weights);
    for (loss_weights, 0..) |*weight, c| {
        weight.* = 0.25 + 0.5 * _f32(c % 5);
    }
    host.uploadAt(.acts, weights_at, loss_weights);
    const kinds: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(kinds);
    const body_count: u32 = @intCast(fleet.m.body_count);
    const local_layout: rbt.LocalLayout = .of(body_count);
    kit_mod.writeFeatureKinds(local_layout, kinds);
    host.uploadAt(.acts, kinds_at, kinds);
    const weights: []f32 = try gpa.alloc(f32, kit.stats_at.?);
    defer gpa.free(weights);
    for (weights, 0..) |*weight, index| {
        weight.* = 0.05 * @sin(1.7 * _f32(index));
    }
    host.uploadAt(.params, 0, weights);
    var rng: Random.DefaultPrng = .init(5);
    var starts: [4]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    resident.stageStarts(&starts, 0, steps);
    resident.gather(kit, 0);
    kit.forwardRecorded();
    kit.recordWorldModelLoss();
    kit.recordWorldModelGate();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const params: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const found: []const f32 = params[kit.stats_at.?..][0..kit_mod.DeviceStats.floats];
    const Stats = kit_mod.DeviceStats;
    // THE HOST's NUMBERS, from the same blocks.
    const window_numbers: usize = steps * rows * f;
    const step_numbers: usize = rows * f;
    const predictions: []const f32 = acts[kit.z_at..][0..window_numbers];
    const targets: []const f32 = acts[kit.t_at..][0..window_numbers];
    const terms: []f32 = try gpa.alloc(f32, window_numbers);
    defer gpa.free(terms);
    const chosen_terms: []f32 = try gpa.alloc(f32, window_numbers);
    defer gpa.free(chosen_terms);
    for (predictions, targets, terms, 0..) |prediction, target, *term, at| {
        const difference: f32 = prediction - target;
        term.* = loss_weights[at % f] * difference * difference;
    }
    // The world loss's eight sums in its chunks; the gate's world error is the same terms in a one-sum statistic's.
    const loss_chunk: usize = statisticChunkLength(window_numbers, 2 + zn_mlp.world_loss_kinds);
    const window_mean: f32 = sumAsTheStatistics(terms, loss_chunk) / _f32(window_numbers);
    for (terms, chosen_terms, 0..) |term, *chosen, at| {
        chosen.* = if (at >= window_numbers - step_numbers) term else 0;
    }
    const last_step_mean: f32 = sumAsTheStatistics(chosen_terms, loss_chunk) / _f32(step_numbers);
    try expectEqual(window_mean, found[Stats.slot("world_loss")]);
    try expectEqual(last_step_mean, found[Stats.slot("world_loss_last_step")]);
    for (0..zn_mlp.world_loss_kinds) |kind| {
        var kind_features: u32 = 0;
        for (0..f) |feature| {
            const feature_kind: u32 = kit_mod.worldLossKind(local_layout.kindOf(@intCast(feature)));
            if (feature_kind == kind) {
                kind_features += 1;
            }
        }
        try expect(kind_features > 0);
        for (terms, chosen_terms, 0..) |term, *chosen, at| {
            const feature_kind: u32 = kit_mod.worldLossKind(local_layout.kindOf(@intCast(at % f)));
            chosen.* = if (feature_kind == kind) term else 0;
        }
        const kind_mean: f32 = sumAsTheStatistics(chosen_terms, loss_chunk) / _f32(steps * rows * kind_features);
        const kind_found: f32 = found[Stats.slot("world_loss") + 2 + _u32(kind)];
        try expectEqual(kind_mean, kind_found);
        try expect(kind_found > 0);
    }
    try expect(window_mean > 0 and last_step_mean > 0);
    const gate_chunk: usize = statisticChunkLength(window_numbers, 1);
    const world_error: f32 = sumAsTheStatistics(terms, gate_chunk) / _f32(window_numbers);
    for (0..steps) |step| {
        for (0..rows) |row| {
            const first_state: []const f32 = acts[kit.blockX(0) + kit.lead + row * kit.width ..][0..f];
            const row_at: usize = (step * rows + row) * f;
            const target_row: []const f32 = targets[row_at..][0..f];
            for (target_row, first_state, terms[row_at..][0..f], 0..) |target, first, *term, feature| {
                const difference: f32 = target - first;
                term.* = loss_weights[feature] * difference * difference;
            }
        }
    }
    const no_change_error: f32 = sumAsTheStatistics(terms, gate_chunk) / _f32(window_numbers);
    try expectEqual(world_error, found[Stats.slot("gate_world_error")]);
    try expectEqual(no_change_error, found[Stats.slot("gate_no_change_error")]);
    report.print("\n  the loss in its own units on four windows: {d:.4} a step, {d:.4} at the last; the gate " ++
        "weighed: {e:.3} against no change {e:.3}\n", .{ window_mean, last_step_mean, world_error, no_change_error });
}

test "robot_latent_kit: trained on gathered windows, the kit follows the CPU model step for step" {
    // The whole resident training step - gather, rollout, backward, Adam - against the CPU model's
    // own `trainOn`, from the same starting weights and normaliser, on the SAME windows every step,
    // for 60 steps. Compared by the LOSS each reports before its update: weights compared after an
    // Adam step would flag the rare weight whose near-zero gradient rounds to the other sign, which
    // tests rounding, not training. Both must also descend - judged by the mean of the last ten
    // steps against the first ten, because each step's loss is on a different batch of only eight
    // windows, and because a model that starts as "nothing changes" (a near-zero output layer, which
    // Adam's first steps move by more than its own size) rises before it falls.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 8;
    const steps: u32 = 8;
    const hidden: u32 = 32;
    // WITH a policy in the kit (it has goal columns, and weights beside the world model's): the world
    // model must still train on the RECORDED actions. Trained through the acting rollout instead, it
    // would learn the simulator's outcomes for actions the simulator never took, and these losses would
    // part company with the CPU model's at once.
    var kit: LatentKit(zn_mlp) = try .init(
        &host,
        setup.features,
        setup.references,
        setup.actions,
        hidden,
        rows,
        steps,
        setup.features,
        16,
    );
    // A stats block just past the networks' weights: the world model's loss for the log beside the page's.
    kit.stats_at = kit.param_count + kit.policy_count;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    host.element_count = resident.end;
    _ = try resident.uploadTables(fleet);
    for (0..60) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    // The CPU model on the same data; its normaliser and its starting weights go to the kit.
    const world: *latent.LatentWorld = try .init(gpa, fleet, .{ .hidden = hidden, .steps = steps, .batch = rows });
    defer world.deinit(gpa);
    resident.uploadNormalizer(world.norm);
    const packed_weights: []f32 = try gpa.alloc(f32, kit.param_count);
    defer gpa.free(packed_weights);
    kit.packWeights(world.params, packed_weights);
    host.upload(.params, packed_weights);
    @memset(packed_weights, 0.0);
    host.upload(.adam_m, packed_weights);
    host.upload(.adam_v, packed_weights);

    var rng: Random.DefaultPrng = .init(17);
    var windows: [rows]track.Replay.Window = undefined;
    var starts: [rows]Start = undefined;
    var worst: f32 = 0.0;
    var first: [2]f32 = .{ 0.0, 0.0 };
    var last: [2]f32 = .{ 0.0, 0.0 };
    for (1..61) |t| {
        for (&windows, &starts) |*window, *start| {
            window.* = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
            start.* = .{ .env = @intCast(window.env), .index = window.first };
        }
        const cpu: f32 = try world.trainOn(fleet, &windows);
        resident.stageStarts(&starts, 0, steps);
        resident.gather(kit, 0);
        kit.forwardRecorded();
        if (t == 1) {
            // The recorded rollout leaves every row's action columns as the gather wrote them: the
            // action the simulator took at that step.
            const staged: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
            const at: usize = kit.blockX(0) + kit.lead + kit.features + kit.references;
            const taken: []const f32 = fleet.replay.actionAt(starts[0].env, starts[0].index);
            try expect(eql(f32, taken, staged[at..][0..kit.actions]));
        }
        kit.loss();
        const gpu: f32 = (host.readLatest(.loss) orelse return error.NoReadback)[0];
        // The log's number is the page's: the same mean on the same predictions and targets - the log's summed in
        // chunks (`zn_mlp.ChunkedStatistic`), the page's in one running total, so equal to rounding.
        kit.recordWorldModelLoss();
        const stats_params: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        const logged: f32 = stats_params[kit.stats_at.? + kit_mod.DeviceStats.slot("world_model_loss")];
        try expectApproxEqRel(gpu, logged, 1e-5);
        kit.backward();
        kit.adamStep(1.0e-3, @intCast(t), _f32(steps));
        worst = @max(worst, gapInUnits(gpu, cpu, cpu));
        if (t <= 10) {
            first[0] += cpu / 10.0;
            first[1] += gpu / 10.0;
        } else if (t > 50) {
            last[0] += cpu / 10.0;
            last[1] += gpu / 10.0;
        }
    }
    report.print("\n  gathered training, 60 steps (means of the first and last ten): CPU {d:.4} -> {d:.4}, " ++
        "kit {d:.4} -> {d:.4}, worst relative gap {e}\n", .{
        first[0],
        last[0],
        first[1],
        last[1],
        worst,
    });
    try expect(worst < 1.0e-3);
    try expect(last[0] < first[0] and last[1] < first[1]);
}

test "robot_latent_kit: goal columns in front of every row, and the world model still reads only its slice" {
    // Rows of `[goal | z | reference | action]`, the goal columns full of random numbers the world
    // model must never see. Its rollout must still match the CPU model's step BITWISE - which it can
    // only do if every layer reads exactly its slice of the strided row. (The backward pass, whose
    // input-gradient block is narrower than the row, is checked with a lead in `gradientsMatch`.)
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(41);
    const random: Random = rng.random();
    const params: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, f, 0);
    try expect(kit.width == f + kit.inputs);
    host.element_count = kit.total + kit.param_count;
    const packed_weights: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(params, packed_weights);
    host.upload(.params, packed_weights);
    // Every row's goal columns random; block 0's state; every block's reference and action.
    const staging: []f32 = try owned.alloc(f32, kit.total);
    @memset(staging, 0.0);
    for (0..steps + 1) |step| {
        const base: usize = kit.blockX(@intCast(step));
        for (0..rows) |row| {
            for (0..kit.width) |c| {
                const state_column: bool = c >= kit.lead and c < kit.lead + f;
                if (step == 0 or !state_column) {
                    staging[base + row * kit.width + c] = random.floatNorm(f32);
                }
            }
        }
    }
    host.upload(.acts, staging);
    kit.forward();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const z: []f32 = try owned.alloc(f32, f);
    const hidden1: []f32 = try owned.alloc(f32, h);
    const hidden2: []f32 = try owned.alloc(f32, h);
    var worst: f32 = 0.0;
    for (0..rows) |row| {
        @memcpy(z, staging[kit.blockX(0) + row * kit.width + kit.lead ..][0..f]);
        for (0..steps) |step| {
            const slice: usize = kit.blockX(@intCast(step)) + row * kit.width + kit.lead;
            latent.stepWith(params, hidden1, hidden2, z, staging[slice + f ..][0..r], staging[slice + f + r ..][0..a]);
            const kit_z: []const f32 = acts[kit.blockZ(@intCast(step + 1)) + row * f ..][0..f];
            for (z, kit_z) |cpu, gpu| {
                worst = @max(worst, gapInUnits(cpu, gpu, 1.0));
            }
            // And the join wrote the next row's state columns, not its goal columns.
            const next_goal: []const f32 = acts[kit.blockX(@intCast(step + 1)) + row * kit.width ..][0..kit.lead];
            const staged_goal: []const f32 = staging[kit.blockX(@intCast(step + 1)) + row * kit.width ..][0..kit.lead];
            try expect(eql(f32, staged_goal, next_goal));
        }
    }
    try expect(worst == 0.0);
}

/// What a gathered goal carries past its features (`expectGatherFillsGoals`): nothing; the root target's slots, left
/// zero; or the root target - a root imagined (`LatentKit.imagined_root`): the first row's slots its exact target, the
/// root's blocks filled, every later row's slots zero.
const GoalSlots = enum { none, zeros, root_target };

/// THE GATHER's GOALS: with a lead, every row starts with the reference's features at its step's frame, normalised,
/// and the contiguous goal block holds the same for steps 1..steps - against the CPU learner's own recipe
/// (`referenceStateInto`, `local`, `toNormal`), BITWISE. And the world model's slice must be exactly what it is
/// without a lead. With the root target's slots after the goal's features (`GoalSlots`), the gather writes them as
/// zeros - or, with a root imagined, the first row's as its root target, and into the root's blocks the root where the
/// window starts and, at each later step, the root its record holds - a window of records is judged against where the
/// character went - all bitwise: the kit's rows and the root's blocks hold a marker before it, so a number it left
/// alone shows.
fn expectGatherFillsGoals(gpa: Allocator, slots: GoalSlots) !void {
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const m: *const rbt.Model = fleet.m;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    const f: u32 = setup.features;
    const root_target_size: u32 = @intCast(rbt.root_target_size);
    const goal_width: u32 = if (slots == .none) f else f + root_target_size;
    var kit: LatentKit(zn_mlp) =
        try .init(&host, f, setup.references, setup.actions, 16, rows, steps, goal_width, 0);
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    // The root's blocks after the resident data, with a root imagined.
    const root_floats: u32 = LatentKit(zn_mlp).ImaginedRoot.rootBlockFloats(steps, rows);
    const goal_root_floats: u32 = LatentKit(zn_mlp).ImaginedRoot.goalRootBlockFloats(steps, rows);
    host.element_count = resident.end;
    if (slots == .root_target) {
        // The gather reads none of what moves the root: the rollout does.
        kit.imagined_root = .{
            .roots_at = resident.end,
            .goal_roots_at = resident.end + root_floats,
            .velocity_column = 0,
            .angular_column = 0,
            .decision_seconds = 0,
            .feeds_policy = true,
            .gradient_at = 0,
        };
        host.element_count = resident.end + root_floats + goal_root_floats;
    }
    _ = try resident.uploadTables(fleet);
    // A marker in every number of the kit's own activations and of the root's blocks, which the gather writes over
    // where it writes.
    const marker: f32 = 7.0;
    const marked: []f32 = try gpa.alloc(f32, kit.total);
    defer gpa.free(marked);
    @memset(marked, marker);
    host.uploadAt(.acts, 0, marked);
    if (kit.imagined_root) |root| {
        const marked_roots: []f32 = try gpa.alloc(f32, root_floats + goal_root_floats);
        defer gpa.free(marked_roots);
        @memset(marked_roots, marker);
        host.uploadAt(.acts, root.roots_at, marked_roots);
    }
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    const mean: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(spread);
    for (mean, spread, 0..) |*mu, *sigma, c| {
        mu.* = 0.02 * _f32(c % 11) - 0.1;
        sigma.* = 0.7 + 0.05 * _f32(c % 19);
    }
    const norm: latent.Normalizer = .{ .mean = mean, .spread = spread };
    resident.uploadNormalizer(norm);
    var rng: Random.DefaultPrng = .init(9);
    var starts: [4]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    resident.stageStarts(&starts, 0, steps);
    resident.gather(kit, 0);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;

    var state: track.State = try .init(gpa, m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const raw: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(raw);
    const expected: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(expected);
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    for (starts, 0..) |start, row| {
        // The window's first root, as its first record holds it: where the root target's first row is seen from.
        var first_root: rbt.Pose = .identity;
        for (0..steps + 1) |step| {
            const index: u64 = start.index + step;
            // The goal: the reference at this record's frame, as the CPU learner computes it - and its root, where
            // the first row's root target aims.
            fleet.referenceStateInto(&setup.clip, fleet.replay.frameAt(start.env, index), &data, &state);
            const goal_root: rbt.Pose = .{ .pos = state.positions[fleet.root], .rot = state.rotations[fleet.root] };
            track.local(state, fleet.root, raw);
            norm.toNormal(raw, expected);
            // A record's goal is where the PREVIOUS step was going: that step's row, and its target.
            if (step > 0) {
                const in_row: []const f32 = acts[kit.blockX(@intCast(step - 1)) + row * kit.width ..][0..f];
                try expect(eql(f32, expected, in_row));
                const in_block: []const f32 = acts[kit.blockG(@intCast(step)) + row * f ..][0..f];
                try expect(eql(f32, expected, in_block));
            }
            // The world model's slice is unmoved by the lead: its state (step 0) and its target.
            fleet.stateAt(start.env, index, &data, &state);
            track.local(state, fleet.root, raw);
            norm.toNormal(raw, expected);
            const z_at: usize = if (step == 0)
                kit.blockX(0) + row * kit.width + kit.lead
            else
                kit.blockT(@intCast(step)) + row * f;
            try expect(eql(f32, expected, acts[z_at..][0..f]));
            const character_root: rbt.Pose = .{
                .pos = state.positions[fleet.root],
                .rot = state.rotations[fleet.root],
            };
            // The root's blocks, with a root imagined: the window's first root, and at each later step the root its
            // record holds - as a pose writes itself down.
            if (kit.imagined_root) |root| {
                if (step == 0) {
                    first_root = character_root;
                    const root_at: usize = root.roots_at + row * pose_numbers;
                    try expect(eql(f32, &character_root.numbers(), acts[root_at..][0..pose_numbers]));
                } else {
                    const recorded_root_at: usize = root.goal_roots_at + ((step - 1) * rows + row) * pose_numbers;
                    try expect(eql(f32, &character_root.numbers(), acts[recorded_root_at..][0..pose_numbers]));
                }
            }
            // The root target's slots, past the goal's features: the first row's its exact target with a root
            // imagined, every other row's zeros - the marker gone.
            if (step > 0 and slots != .none) {
                const row_at: usize = kit.blockX(@intCast(step - 1)) + row * kit.width;
                const slots_in_row: []const f32 = acts[row_at + f ..][0..root_target_size];
                const holds_target: bool = slots == .root_target and step == 1;
                const target: [rbt.root_target_size]f32 = poseSeenFrom(first_root, goal_root);
                for (slots_in_row, target) |slot, target_number| {
                    const expected_slot: f32 = if (holds_target) target_number else 0;
                    try expectEqual(expected_slot, slot);
                }
            }
        }
    }
}

test "robot_latent_kit: the gather fills each row's goal and the goal block from the tables - and the root target's" {
    const gpa: Allocator = testing_allocator;
    try expectGatherFillsGoals(gpa, .none);
    try expectGatherFillsGoals(gpa, .zeros);
    try expectGatherFillsGoals(gpa, .root_target);
}

/// A random pose for the root's blocks: a position near the origin, a rotation of every kind.
fn randomPose(random: Random) rbt.Pose {
    const position: rbt.Vec = vec(random.floatNorm(f32), random.floatNorm(f32), 1 + 0.1 * random.floatNorm(f32));
    var turn_numbers: [4]f32 = undefined;
    for (&turn_numbers) |*number| {
        number.* = random.floatNorm(f32);
    }
    const turn: rbt.Quat = turn_numbers;
    const pose: rbt.Pose = .{ .pos = position, .rot = rbt.normalizeQuat(turn) };
    return pose;
}

/// A random pose standing upright: a random place, a random heading about the vertical - as a character's root stands,
/// where its heading is never undefined.
fn randomUprightPose(random: Random) rbt.Pose {
    const position: rbt.Vec = vec(random.floatNorm(f32), random.floatNorm(f32), 1 + 0.1 * random.floatNorm(f32));
    const heading: f32 = pi * (2 * random.float(f32) - 1);
    const pose: rbt.Pose = .{ .pos = position, .rot = zm.quatFromAxisAngle(vec(0, 0, 1), heading) };
    return pose;
}

/// THE REWARD's CRITIC IN A STAGED KIT (`stageImaginedRootKit`): its hidden widths, the factor its last layer's
/// weights and bias are drawn at past PyTorch's start - a value large enough that its share of the policy's gradient
/// is plain - and whether its first layer reads the view alone, its weights on the state's own features and on the
/// goal at 0, so that the state reaches the value only through the view's backward.
const StagedCriticShape = struct {
    hidden: [2]u32 = .{ 16, 8 },
    output_scale: f32 = 1.0,
    view_only: bool = false,
};

/// The reward as a staged kit's loss (`ImaginedRootShape.reward`): its discount a decision, SuperMimic's scales, the
/// fall each state's soft termination is read at, and where the contact term is charged, its feet - the reference's
/// contacts drawn 0 or 1 at random, each foot's contact height its own at every state.
const ImaginedRewardShape = struct {
    discount: f32,
    scales: rbt.SuperMimicScales,
    fall: rbt.SoftFall,
    contact_feet: ?rbt.ContactFeet = null,
    /// The reward's critic, its value past the horizon in the loss (`ImaginedRoot.RewardCritic`); null, none.
    critic: ?StagedCriticShape = null,
};

/// The shape of a kit whose policy reads its root target (`stageImaginedRootKit`): its sizes, where the root's
/// velocities sit among the features, a decision's seconds, the scale of the policy's first-layer weights on the root
/// target's slots (every other weight of the policy at 0.1), and the root's cost's two weights (`ImaginedRoot`).
const ImaginedRootShape = struct {
    features: u32 = 291,
    references: u32 = 70,
    actions: u32 = 35,
    hidden: u32 = 16,
    policy_hidden: u32 = 16,
    rows: u32 = 3,
    steps: u32 = 5,
    velocity_column: u32 = 40,
    angular_column: u32 = 100,
    decision_seconds: f32 = 1.0 / 30.0,
    slot_weight_scale: f32 = 0.1,
    root_position_weight: f32 = 0,
    root_rotation_weight: f32 = 0,
    /// SuperMimic's reward as the policy's loss (`ImaginedRoot.RewardLoss`), the features read as a character's
    /// (`rbt.LocalLayout`: 16 a body and the up's 3); null, SuperTrack's distance.
    reward: ?ImaginedRewardShape = null,
    /// The window's first roots and every goal's root upright (`randomUprightPose`), rather than turned at random.
    upright_roots: bool = false,
    /// The scale from the policy's raw action to the action given (`LatentKit.action_scale`).
    action_scale: f32 = 1.0,
    /// The world model's output a projected state (`LatentKit.anchor_at`), each feature at a share of its own
    /// between three and seven tenths: every step keeps part of the state, and the gradient with it.
    projected_state: bool = false,
};

/// A KIT WHOSE POLICY READS ITS ROOT TARGET (`LatentKit.imagined_root`), staged as a gather leaves one: a world model
/// and a policy of random weights, every wide row random, a normaliser, the window's first roots and every goal's
/// root random poses, a marker where the later roots go. The normaliser and the root's blocks after the kit's own
/// activations; the root's carried gradient after its gradients.
const ImaginedRootKit = struct {
    kit: LatentKit(zn_mlp),
    shape: ImaginedRootShape,
    /// The world model's weights, then the policy's.
    weights: []f32,
    /// The activations a rollout starts from.
    staging: []f32,
    means: []const f32,
    spreads: []const f32,

    fn imaginedRoot(self: ImaginedRootKit) LatentKit(zn_mlp).ImaginedRoot {
        return self.kit.imagined_root.?;
    }

    /// The weights and the staged activations, uploaded: what a rollout starts from.
    fn upload(self: ImaginedRootKit, host: *compute_host.Compute(zn_mlp)) void {
        host.upload(.params, self.weights);
        host.upload(.acts, self.staging);
    }

    /// THE POLICY's LOSS as the kit's tracking terms charge it (`mse_bwd`, a weight of 1 a step): every state's
    /// squared distance from its goal, over the rows and the features, summed over the window - from a rollout's
    /// activations, in f64.
    fn trackingLoss(self: ImaginedRootKit, acts: []const f32) f64 {
        const kit: LatentKit(zn_mlp) = self.kit;
        const state_floats: usize = kit.rows * kit.features;
        var loss: f64 = 0;
        for (1..kit.steps + 1) |step| {
            const states: []const f32 = acts[kit.blockZ(@intCast(step))..][0..state_floats];
            const goals: []const f32 = acts[kit.blockG(@intCast(step))..][0..state_floats];
            var step_sum: f64 = 0;
            for (states, goals) |state, goal| {
                const gap: f64 = @as(f64, state) - @as(f64, goal);
                step_sum += gap * gap;
            }
            loss += step_sum / _f64(state_floats);
        }
        return loss;
    }

    /// THE ROOT's COST as the kit charges it (`LatentKit.ImaginedRoot`): at every rolled state k, the drift - where the
    /// reference's root at state k's frame (goal root k - 1) is, seen from the root imagined there - its position's
    /// squared length and its two axes' at the shape's weights, a mean over the rows, summed over the window. In f64,
    /// from a rollout's activations.
    fn rootCost(self: ImaginedRootKit, acts: []const f32) f64 {
        const kit: LatentKit(zn_mlp) = self.kit;
        const root: LatentKit(zn_mlp).ImaginedRoot = self.imaginedRoot();
        const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
        var cost: f64 = 0;
        for (1..kit.steps + 1) |step| {
            var step_sum: f64 = 0;
            for (0..kit.rows) |row| {
                const root_at: usize = root.roots_at + (step * kit.rows + row) * pose_numbers;
                const goal_root_at: usize = root.goal_roots_at + ((step - 1) * kit.rows + row) * pose_numbers;
                const imagined: rbt.Pose = .fromNumbers(acts[root_at..][0..pose_numbers].*);
                const reference: rbt.Pose = .fromNumbers(acts[goal_root_at..][0..pose_numbers].*);
                const drift: [rbt.root_target_size]f32 = poseSeenFrom(imagined, reference);
                for (drift, 0..) |number, index| {
                    const weight: f32 = if (index < 3) root.position_weight else root.rotation_weight;
                    step_sum += @as(f64, weight) * @as(f64, number) * @as(f64, number);
                }
            }
            cost += step_sum / _f64(kit.rows);
        }
        return cost;
    }

    /// The policy's whole loss: the tracking terms and the root's cost.
    fn policyLoss(self: ImaginedRootKit, acts: []const f32) f64 {
        return self.trackingLoss(acts) + self.rootCost(acts);
    }
};

/// The reward's critic's starting numbers in a staged kit (`stageImaginedRootKit`): its network as the learner starts
/// it (`RewardCritic.writeStartingParams`), its last layer scaled by the shape's factor and - for a view alone - its
/// first layer's weights on the state's features and the goal at 0; an affine of its own, each column's shift and
/// scale at random, so that the input's gradient goes through a scale that is not 1; and the start's root upright,
/// a pose as the gather leaves one.
fn stageRewardCritic(
    owned: Allocator,
    random: Random,
    critic: LatentKit(zn_mlp).ImaginedRoot.RewardCritic,
    staged_critic: StagedCriticShape,
    features: u32,
    weights: []f32,
    staging: []f32,
) !void {
    const critic_rng: zn.Rng = .init(random.int(u32));
    try critic.writeStartingParams(owned, critic_rng, weights);
    const layers: []const kit_mlp.KitLayer = critic.network.layers;
    const last_layer: kit_mlp.KitLayer = layers[layers.len - 1];
    const last_floats: u32 = last_layer.input_width * last_layer.output_width + last_layer.output_width;
    for (weights[last_layer.weights_offset..][0..last_floats]) |*weight| {
        weight.* *= staged_critic.output_scale;
    }
    // The input is [the state's features | the goal | the view]: W's first 2 f rows, [input][unit], read the first two.
    if (staged_critic.view_only) {
        const first_layer: kit_mlp.KitLayer = layers[0];
        const state_and_goal: u32 = 2 * features;
        @memset(weights[first_layer.weights_offset..][0 .. state_and_goal * first_layer.output_width], 0);
    }
    const width: u32 = critic.width;
    for (weights[critic.affine_at..][0..width], weights[critic.affine_at + width ..][0..width]) |*shift, *scale| {
        shift.* = 0.2 * random.floatNorm(f32);
        scale.* = 0.5 + random.float(f32);
    }
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    for (0..critic.rows) |row| {
        const start_root: rbt.Pose = randomUprightPose(random);
        const start_numbers: [zn_mlp.lat_root_pose_numbers]f32 = start_root.numbers();
        @memcpy(staging[critic.start_root_at + row * pose_numbers ..][0..pose_numbers], &start_numbers);
    }
}

fn stageImaginedRootKit(
    owned: Allocator,
    host: *compute_host.Compute(zn_mlp),
    random: Random,
    shape: ImaginedRootShape,
) !ImaginedRootKit {
    const f: u32 = shape.features;
    const rows: u32 = shape.rows;
    const steps: u32 = shape.steps;
    const lead: u32 = f + @as(u32, rbt.root_target_size);
    const world: [8]Tensor = try randomParams(owned, random, f, shape.references, shape.actions, shape.hidden);
    var kit: LatentKit(zn_mlp) = try .init(
        host,
        f,
        shape.references,
        shape.actions,
        shape.hidden,
        rows,
        steps,
        lead,
        shape.policy_hidden,
    );
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const Root = LatentKit(zn_mlp).ImaginedRoot;
    const root_floats: u32 = Root.rootBlockFloats(steps, rows);
    const goal_root_floats: u32 = Root.goalRootBlockFloats(steps, rows);
    const norm_at: u32 = kit.total;
    const roots_at: u32 = norm_at + 2 * f;
    const goal_roots_at: u32 = roots_at + root_floats;
    // With the reward as the loss: its numbers' block for the forward kernel the test scores the rollout by, after the
    // roots, and the reward's pose gradients after the root's carried gradient.
    const has_reward: bool = shape.reward != null;
    const reward_at: u32 = goal_roots_at + goal_root_floats;
    const reward_floats: u32 = if (has_reward) Root.rewardBlockFloats(steps, rows) else 0;
    const contacts_at: u32 = reward_at + reward_floats;
    const has_contacts: bool = if (shape.reward) |reward| reward.contact_feet != null else false;
    const contact_floats: u32 = if (has_contacts) Root.contactBlockFloats(steps, rows) else 0;
    // The survival's block after the contacts, and its terminations' gradients after the pose gradients.
    const survival_at: u32 = contacts_at + contact_floats;
    const survival_floats: u32 = if (has_reward) Root.survivalBlockFloats(steps, rows) else 0;
    // A projected state's statistics, where the shape asks for one: three blocks of the features after the survival's.
    const anchor_at: u32 = survival_at + survival_floats;
    const anchor_floats: u32 = if (shape.projected_state) 3 * f else 0;
    const acts_end: u32 = anchor_at + anchor_floats;
    const carried_end: u32 = kit.dtotal + rows * zn_mlp.lat_root_gradient_numbers;
    const pose_gradient_floats: u32 = if (has_reward) Root.rewardPoseGradientFloats(steps, rows) else 0;
    const termination_gradient_at: u32 = carried_end + pose_gradient_floats;
    const termination_gradient_floats: u32 = if (has_reward) Root.terminationGradientFloats(steps, rows) else 0;
    const gradients_end: u32 = termination_gradient_at + termination_gradient_floats;
    kit.norm_at = norm_at;
    kit.action_scale = shape.action_scale;
    if (shape.projected_state) {
        kit.anchor_at = anchor_at;
    }
    kit.imagined_root = .{
        .roots_at = roots_at,
        .goal_roots_at = goal_roots_at,
        .velocity_column = shape.velocity_column,
        .angular_column = shape.angular_column,
        .decision_seconds = shape.decision_seconds,
        .feeds_policy = true,
        .gradient_at = kit.dtotal,
        .position_weight = shape.root_position_weight,
        .rotation_weight = shape.root_rotation_weight,
    };
    if (shape.reward) |reward| {
        const character_bodies: u32 = (f - 3) / 16;
        const is_character: bool = 16 * character_bodies + 3 == f;
        try expect(is_character);
        const bodies: u32 = character_bodies + 1;
        const local_layout: rbt.LocalLayout = .of(bodies);
        const contacts: ?Root.ImaginedContacts = if (reward.contact_feet) |feet| .{
            .at = contacts_at,
            .feet = feet.bodies,
        } else null;
        kit.imagined_root.?.reward = .{
            .at = reward_at,
            .bodies = bodies,
            .root_body = 1,
            .up_column = local_layout.up_at,
            .scales = reward.scales,
            .fall = reward.fall,
            .contacts = contacts,
        };
        kit.imagined_root.?.reward_loss = .{
            .pose_gradient_at = carried_end,
            .discount = reward.discount,
            .survival_at = survival_at,
            .termination_gradient_at = termination_gradient_at,
        };
    }
    // The reward's critic, where staged: its regions after everything else, its network's parameters and its
    // normaliser's after the policy's.
    var layout: kit_mlp.KitLayout = .{
        .params_floats = kit.param_count + kit.policy_count,
        .acts_floats = acts_end,
        .dacts_floats = gradients_end,
    };
    const critic_shape: ?StagedCriticShape = if (shape.reward) |reward| reward.critic else null;
    if (critic_shape) |staged_critic| {
        const bodies: u32 = (f - 3) / 16 + 1;
        const network_shape: Root.RewardCritic.Shape = .{ .hidden = staged_critic.hidden };
        const critic: Root.RewardCritic = try .init(owned, &layout, steps, rows, f, bodies, network_shape, .{});
        kit.imagined_root.?.reward_loss.?.critic = critic;
    }
    host.element_count = @max(@max(layout.acts_floats, layout.dacts_floats), layout.params_floats);
    const weights: []f32 = try owned.alloc(f32, layout.params_floats);
    kit.packWeights(world, weights[0..kit.param_count]);
    const policy_weights: []f32 = weights[kit.p_at..][0..kit.policy_count];
    for (policy_weights) |*weight| {
        weight.* = 0.1 * random.floatNorm(f32);
    }
    // The first layer's rows for the root target's slots - [input][unit], the slots the inputs after the goal's
    // features - at their own scale.
    const hp: u32 = shape.policy_hidden;
    const first_layer: u32 = kit.policyWeights().first - kit.p_at;
    for (policy_weights[first_layer + f * hp ..][0 .. rbt.root_target_size * hp]) |*weight| {
        weight.* = shape.slot_weight_scale * random.floatNorm(f32);
    }
    // The block reading the action applied before a decision: zero, as a policy that does not see it holds it
    // (`packPolicy`) - its rollout adds it, its backward does not look for it.
    const applied_block: u32 = kit.policyWeights().applied - kit.p_at;
    @memset(policy_weights[applied_block..][0 .. shape.actions * hp], 0);
    // Every wide row random - the rollout writes over its state, action and slot columns - then the normaliser, the
    // first roots, every goal's root, and a marker where the later roots go.
    const staging: []f32 = try owned.alloc(f32, layout.acts_floats);
    for (staging) |*number| {
        number.* = random.floatNorm(f32);
    }
    const means: []f32 = staging[norm_at..][0..f];
    const spreads: []f32 = staging[norm_at + f ..][0..f];
    for (means, spreads) |*mean, *spread| {
        mean.* = 0.1 * random.floatNorm(f32);
        spread.* = 0.5 + random.float(f32);
    }
    for (0..steps) |step| {
        for (0..rows) |row| {
            const in_block: usize = (step * rows + row) * pose_numbers;
            const root_pose: rbt.Pose = if (shape.upright_roots) randomUprightPose(random) else randomPose(random);
            const goal_pose: rbt.Pose = if (shape.upright_roots) randomUprightPose(random) else randomPose(random);
            const root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = root_pose.numbers();
            const goal_numbers: [zn_mlp.lat_root_pose_numbers]f32 = goal_pose.numbers();
            if (step == 0) {
                @memcpy(staging[roots_at + in_block ..][0..pose_numbers], &root_numbers);
            } else {
                @memset(staging[roots_at + in_block ..][0..pose_numbers], 7.0);
            }
            @memcpy(staging[goal_roots_at + in_block ..][0..pose_numbers], &goal_numbers);
        }
    }
    // The last state's roots, which only the rollout writes.
    @memset(staging[roots_at + steps * rows * pose_numbers ..][0 .. rows * pose_numbers], 7.0);
    // The projected state's statistics: each feature's share, its share of its projection's mean and spread, and what
    // it keeps of itself.
    if (shape.projected_state) {
        for (0..f) |feature| {
            const share: f32 = 0.3 + 0.4 * random.float(f32);
            const projection_mean: f32 = 0.2 * random.floatNorm(f32);
            const projection_spread: f32 = 0.5 + random.float(f32);
            staging[anchor_at + feature] = share * projection_mean;
            staging[anchor_at + f + feature] = share * projection_spread;
            staging[anchor_at + 2 * f + feature] = 1 - share;
        }
    }
    // The reference's feet at every state: each foot down or up at random, then each foot's own contact height.
    const feet_floats: u32 = zn_mlp.lat_table_contacts;
    const state_count: u32 = contact_floats / feet_floats;
    for (0..state_count) |state| {
        const feet_at: u32 = contacts_at + _u32(state) * feet_floats;
        const feet: rbt.ContactFeet = shape.reward.?.contact_feet.?;
        for (0..2) |foot| {
            staging[feet_at + foot] = if (random.boolean()) 1 else 0;
            staging[feet_at + 2 + foot] = feet.heights[foot];
        }
    }
    if (critic_shape) |staged_critic| {
        const critic: LatentKit(zn_mlp).ImaginedRoot.RewardCritic = kit.imagined_root.?.reward_loss.?.critic.?;
        try stageRewardCritic(owned, random, critic, staged_critic, f, weights, staging);
    }
    const staged: ImaginedRootKit = .{
        .kit = kit,
        .shape = shape,
        .weights = weights,
        .staging = staging,
        .means = means,
        .spreads = spreads,
    };
    return staged;
}

test "robot_latent_kit: the root moves through the acting rollout by the velocities predicted, its target in each row" {
    // A kit whose policy acts, its goal with the root target's slots, a root imagined: the window's first root and
    // every goal's root staged as the gather would leave them. After the rollout, every later decision's root must be
    // the one before moved by state k's root velocity and angular velocity - taken out of the normaliser's units - over
    // a decision (`zm.integratePose`), and row k's slots its target toward the goal's root (`zm.poseSeenFrom`), both
    // BITWISE, each root from the CPU's own chain, not the kit's. The states are whatever the world model predicted:
    // the kit's own, read back.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var rng: Random.DefaultPrng = .init(83);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const staged: ImaginedRootKit = try stageImaginedRootKit(owned, &host, random, .{});
    const kit: LatentKit(zn_mlp) = staged.kit;
    const shape: ImaginedRootShape = staged.shape;
    const imagined_root: LatentKit(zn_mlp).ImaginedRoot = staged.imaginedRoot();
    const f: u32 = shape.features;
    const rows: u32 = shape.rows;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    staged.upload(&host);
    kit.forward();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        const first_root_at: usize = imagined_root.roots_at + row * pose_numbers;
        var root: rbt.Pose = .fromNumbers(staged.staging[first_root_at..][0..pose_numbers].*);
        for (1..shape.steps + 1) |step| {
            // State k's root velocities, as the world model predicted them, in the world's units.
            const state_at: usize = kit.blockX(@intCast(step)) + row * kit.width + kit.lead;
            var raw: [6]f32 = undefined;
            for (&raw, 0..) |*number, index| {
                const column: usize = if (index < 3)
                    shape.velocity_column + index
                else
                    shape.angular_column + index - 3;
                number.* = acts[state_at + column] * staged.spreads[column] + staged.means[column];
            }
            const local_velocity: rbt.Vec = vec(raw[0], raw[1], raw[2]);
            const local_angular: rbt.Vec = vec(raw[3], raw[4], raw[5]);
            root = integratePose(root, local_velocity, local_angular, shape.decision_seconds);
            const in_block: usize = (step * rows + row) * pose_numbers;
            try expect(eql(f32, &root.numbers(), acts[imagined_root.roots_at + in_block ..][0..pose_numbers]));
            // The last state's root is moved, for its cost: no policy step reads a target there.
            if (step == shape.steps) {
                continue;
            }
            const goal_root_at: usize = imagined_root.goal_roots_at + in_block;
            const goal_root: rbt.Pose = .fromNumbers(staged.staging[goal_root_at..][0..pose_numbers].*);
            const target: [rbt.root_target_size]f32 = poseSeenFrom(root, goal_root);
            const slots_at: usize = kit.blockX(@intCast(step)) + row * kit.width + f;
            try expect(eql(f32, &target, acts[slots_at..][0..rbt.root_target_size]));
        }
    }
    // And the policy reads its target after it is written: a second rollout with decision 2's goal roots moved acts
    // as the first did at decision 1, and otherwise at decision 2.
    const a: u32 = shape.actions;
    const first_actions: []f32 = try owned.alloc(f32, 2 * rows * a);
    const actions_at: usize = kit.lead + f + shape.references;
    for (0..2) |decision_index| {
        for (0..rows) |row| {
            const row_at: usize = kit.blockX(@intCast(decision_index + 1)) + row * kit.width;
            @memcpy(first_actions[(decision_index * rows + row) * a ..][0..a], acts[row_at + actions_at ..][0..a]);
        }
    }
    for (0..rows) |row| {
        const in_block: usize = (2 * rows + row) * pose_numbers;
        const moved_goal: [zn_mlp.lat_root_pose_numbers]f32 = randomPose(random).numbers();
        @memcpy(staged.staging[imagined_root.goal_roots_at + in_block ..][0..pose_numbers], &moved_goal);
    }
    staged.upload(&host);
    kit.forward();
    const moved_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        const first_row_at: usize = kit.blockX(1) + row * kit.width;
        const second_row_at: usize = kit.blockX(2) + row * kit.width;
        const before_change: []const f32 = first_actions[row * a ..][0..a];
        const at_change: []const f32 = first_actions[(rows + row) * a ..][0..a];
        try expect(eql(f32, before_change, moved_acts[first_row_at + actions_at ..][0..a]));
        try expect(!eql(f32, at_change, moved_acts[second_row_at + actions_at ..][0..a]));
    }
}

/// THE ROOT's BACKWARD END TO END (`lat_root_bwd`, `imaginedRootBackward`): the policy's weight gradients after
/// `policyBackward` against central differences of the loss itself (`ImaginedRootKit.policyLoss`), the rollout run
/// again for each nudge, at `shape` - its root's cost's weights included. Weights from the slots, from the goal's
/// features and from the state, and the second layer's, each within `tolerance`.
fn expectRootGradientsAreSlopes(shape: ImaginedRootShape, tolerance: f64) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var rng: Random.DefaultPrng = .init(97);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const staged: ImaginedRootKit = try stageImaginedRootKit(owned, &host, random, shape);
    const kit: LatentKit(zn_mlp) = staged.kit;
    staged.upload(&host);
    kit.forward();
    kit.policyBackward();
    const gradients: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    const f: u32 = shape.features;
    const hp: u32 = shape.policy_hidden;
    const first: u32 = kit.policyWeights().first;
    const second: u32 = kit.policyWeights().second;
    const checked = [_]u32{
        first + (f + 0) * hp + 3,
        first + (f + 4) * hp + 9,
        first + (f + 7) * hp + 14,
        first + 11 * hp + 5,
        first + (kit.lead + 40) * hp + 2,
        second + 6 * hp + 1,
    };
    const nudge: f32 = 1e-2;
    for (checked) |weight_at| {
        const weight: f32 = staged.weights[weight_at];
        staged.weights[weight_at] = weight + nudge;
        staged.upload(&host);
        kit.forward();
        const loss_up: f64 = staged.policyLoss(host.readLatest(.acts) orelse return error.NoReadback);
        staged.weights[weight_at] = weight - nudge;
        staged.upload(&host);
        kit.forward();
        const loss_down: f64 = staged.policyLoss(host.readLatest(.acts) orelse return error.NoReadback);
        staged.weights[weight_at] = weight;
        const slope: f64 = (loss_up - loss_down) / (2 * @as(f64, nudge));
        const gradient: f64 = gradients[weight_at];
        try expectApproxEqAbs(slope, gradient, tolerance);
    }
}

test "robot_latent_kit: the policy's gradient through the imagined root is its loss's slope" {
    // The policy's weights on the slots large and a decision long, so a good share of each gradient travels through
    // the root - an action moving a later state's root velocities, the root they move, and the later targets the
    // policy reads from it. A nudge of 1e-2 measures each slope to about 1e-4 here (the rollout's own rounding is
    // f32's); the gaps with the root's backward are a few 1e-5, without it three of them 1.6e-3 to 4.1e-3 - the root's
    // share of the gradient.
    const shape: ImaginedRootShape = .{ .decision_seconds = 0.4, .slot_weight_scale = 1.5 };
    try expectRootGradientsAreSlopes(shape, 5e-4);
}

test "robot_latent_kit: the policy's gradient through a world model that says a projected state is its loss's slope" {
    // The same kit and the same loss with the world model's output a projected state: each step keeps three to seven
    // tenths of every feature. The policy's backward sends a state's gradient back to the state before at the kept
    // share alone, and to the output at the projection's - a carry of the whole gradient, the change's, would
    // overstate every earlier decision's part by the inverse of what was kept.
    const shape: ImaginedRootShape = .{ .decision_seconds = 0.4, .slot_weight_scale = 1.5, .projected_state = true };
    try expectRootGradientsAreSlopes(shape, 5e-4);
}

test "robot_latent_kit: the policy's gradient through the root's cost is its loss's slope" {
    // The same kit with the root's drift charged at every rolled state, the last included: the cost's gradient at the
    // drift, back through the root to the velocities that moved it, and on to the actions. The random roots are metres
    // apart, so the loss is about ten and its f32 rounding measures each slope to about 2e-4. SEEN TO FAIL: every
    // state's reference root read from the first frame (a gap of 4e-3), the last state's cost left out (1e-3).
    const shape: ImaginedRootShape = .{
        .decision_seconds = 0.4,
        .slot_weight_scale = 1.5,
        .root_position_weight = 0.2,
        .root_rotation_weight = 0.1,
    };
    try expectRootGradientsAreSlopes(shape, 5e-4);
}

test "robot_latent_kit: a missing baked clip skips the resident tests cleanly, leaking nothing" {
    // The error path the setup had no errdefers for: the robot is built, then the clip is not
    // found. It must come back as a skip with everything released - the testing allocator fails
    // this test on any leak.
    var setup: FleetSetup = undefined;
    try expectError(error.SkipZigTest, setup.initFrom(testing_allocator, "no/such/clip.zclip"));
}

test "robot_latent_kit: the exploration noise is centred, has unit spread, and is not correlated" {
    // 40,000 draws over rows, columns and steps: mean near 0, variance near 1, neighbouring columns
    // uncorrelated, and bounded where Irwin-Hall says (+-2 sqrt 3). A hash that mixed badly would show
    // up here as a biased mean or a correlation between neighbours.
    var sum: f64 = 0.0;
    var squares: f64 = 0.0;
    var neighbours: f64 = 0.0;
    var largest: f32 = 0.0;
    var count: usize = 0;
    for (0..40) |step| {
        const seed: u32 = zn_mlp.latStepSeed(7, @intCast(step));
        for (0..50) |row| {
            var previous: f32 = zn_mlp.latNoise(seed, @intCast(row), 0);
            for (1..21) |column| {
                const x: f32 = zn_mlp.latNoise(seed, @intCast(row), @intCast(column));
                sum += x;
                squares += @as(f64, x) * x;
                neighbours += @as(f64, x) * previous;
                largest = @max(largest, @abs(x));
                previous = x;
                count += 1;
            }
        }
    }
    const n: f64 = @floatFromInt(count);
    const mean: f64 = sum / n;
    const variance: f64 = squares / n - mean * mean;
    const correlation: f64 = neighbours / n;
    try expect(@abs(mean) < 0.03 and @abs(variance - 1.0) < 0.05 and @abs(correlation) < 0.03);
    try expect(largest <= 3.4641017);
}

/// MINUS THE DISCOUNTED REWARD of a staged kit's rollout, a mean over the rows, each state's counted as far as the
/// character lived to reach it (`ImaginedRoot.RewardLoss`): at every rolled state, SuperMimic's tracking total and
/// contact term by the reward's forward kernel (`lat_super_mimic_reward`, into the reward's block) and the action rate
/// of the raw action that led there - the first against the action given before the window, over the action scale -
/// each times a decision's seconds, its discount and its survival, summed in f64. The survival is the running product
/// of 1 - d over the row's earlier states, d each state's soft termination as the kernel wrote it. The rate is the
/// host's own, and the kernel's rate numbers - given the raw actions - must be it, each row's, to rounding. With
/// `survivals` given, each row's survival past the horizon is written there.
fn stagedRewardLoss(
    staged: ImaginedRootKit,
    host: *compute_host.Compute(zn_mlp),
    survivals: ?[]f64,
) !f64 {
    const kit: LatentKit(zn_mlp) = staged.kit;
    const root: LatentKit(zn_mlp).ImaginedRoot = staged.imaginedRoot();
    const reward: LatentKit(zn_mlp).ImaginedRoot.ImaginedReward = root.reward.?;
    const reward_loss: LatentKit(zn_mlp).ImaginedRoot.RewardLoss = root.reward_loss.?;
    const count: u32 = kit.steps * kit.rows;
    const reward_inputs: zn_mlp.Params = .{
        .rows = kit.rows,
        .lat_steps = kit.steps,
        .lat_features = kit.features,
        .norm_off = kit.norm_at.?,
        .x_off = kit.z_at,
        .t_off = kit.g_at,
        .y_off = reward.at,
        .lat_roots_off = root.roots_at,
        .lat_goal_roots_off = root.goal_roots_at,
        .count = kit.actions,
        .lat_scale = kit.action_scale,
        .lat_rate_raw_off = kit.raw_at,
        .lat_rate_start_off = kit.start_actions_at,
    };
    const with_reward: zn_mlp.Params =
        zn_mlp.withSuperMimicReward(reward_inputs, reward.bodies, reward.root_body, reward.scales, reward.fall);
    host.params = if (reward.contacts) |contacts|
        zn_mlp.withSuperMimicContacts(with_reward, contacts.at, contacts.feet)
    else
        with_reward;
    host.run("lat_super_mimic_reward", count);
    // The reward's critic's value of each row's last state, where it has one: its inputs from the rollout, then the
    // network over the last state's.
    const critic: ?LatentKit(zn_mlp).ImaginedRoot.RewardCritic = reward_loss.critic;
    if (critic) |reward_critic| {
        kit.recordCriticInputs();
        const packed_rows: u32 = 0;
        reward_critic.bootstrap.forward(host, reward_critic.bootstrapInputsAt(), packed_rows);
    }
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const totals_at: u32 = reward.at + @backingInt(zn_mlp.LatRewardNumber.total) * count;
    const contacts_at: u32 = reward.at + @backingInt(zn_mlp.LatRewardNumber.contact) * count;
    const rates_at: u32 = reward.at + @backingInt(zn_mlp.LatRewardNumber.action_rate) * count;
    const terminations_at: u32 = reward.at + @backingInt(zn_mlp.LatRewardNumber.termination) * count;
    const step_actions: u32 = kit.rows * kit.actions;
    var discounted_sum: f64 = 0;
    var bootstrap_sum: f64 = 0;
    for (0..kit.rows) |row| {
        var discount: f64 = 1;
        var survival: f64 = 1;
        for (0..kit.steps) |step| {
            const in_block: usize = step * kit.rows + row;
            const tracking: f64 = acts[totals_at + in_block];
            const contact: f64 = @as(f64, reward.scales.contact_weight) * @as(f64, acts[contacts_at + in_block]);
            // The action rate of decision `step`'s raw action, whose state this is.
            const row_at: usize = step * step_actions + row * kit.actions;
            const raw: []const f32 = acts[kit.raw_at + row_at ..][0..kit.actions];
            var change_sum: f64 = 0;
            for (raw, 0..) |number, index| {
                const before: f64 = if (step == 0)
                    @as(f64, acts[kit.start_actions_at + row * kit.actions + index]) / @as(f64, kit.action_scale)
                else
                    acts[kit.raw_at + row_at - step_actions + index];
                const change: f64 = @as(f64, number) - before;
                change_sum += change * change;
            }
            const kernel_rate: f64 = acts[rates_at + in_block];
            try expectApproxEqRel(change_sum, kernel_rate, 1e-5);
            const rate: f64 = @as(f64, reward.scales.action_rate_weight) * change_sum;
            const state_reward: f64 = tracking + contact + rate;
            discounted_sum += discount * survival * state_reward;
            survival *= 1.0 - @as(f64, acts[terminations_at + in_block]);
            discount *= reward_loss.discount;
        }
        if (survivals) |row_survivals| {
            row_survivals[row] = survival;
        }
        // Past the horizon: the critic's value at the survival and the discount the walk has reached, gamma^H.
        if (critic) |reward_critic| {
            const value: f64 = acts[reward_critic.bootstrap.outputsOffset() + row];
            bootstrap_sum += discount * survival * value;
        }
    }
    const seconds_per_row: f64 = @as(f64, root.decision_seconds) / _f64(kit.rows);
    return -discounted_sum * seconds_per_row - bootstrap_sum / _f64(kit.rows);
}

/// THE REWARD AS THE POLICY's LOSS, END TO END (`LatentKit.rewardGrad`; `lat_root_bwd` reading the reward's pose
/// gradient): the policy's weight gradients after `policyBackward` against central differences of the loss itself
/// (`stagedRewardLoss`), the rollout run again for each move of the weights, at `shape`.
///
/// The loss is a sum of rewards near 1 each, rounded in f32: two rollouts' losses differ by about 1e-7 of the loss for
/// no reason but their rounding, so a slope measured over a move of 1e-2 carries about 1e-5 of the loss in noise - as
/// much as many single weights' gradients. So the slopes are taken along directions where the signal is the gradient's
/// whole length: along the backpropagated gradient itself, where the slope must be the gradient's length, and along
/// the weights with the three largest gradients, each alone.
fn expectRewardGradientsAreSlopes(shape: ImaginedRootShape) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var rng: Random.DefaultPrng = .init(101);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const staged: ImaginedRootKit = try stageImaginedRootKit(owned, &host, random, shape);
    const kit: LatentKit(zn_mlp) = staged.kit;
    staged.upload(&host);
    kit.forward();
    kit.recordCriticInputs();
    kit.policyBackward();
    const gradients_read: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    // The trained layers' weights: the three layers, not the block reading the applied action (never trained here).
    const first: u32 = kit.policyWeights().first;
    const trained_end: u32 = kit.policyWeights().applied;
    const gradient: []f32 = try owned.dupe(f32, gradients_read[first..trained_end]);
    var length_squared: f64 = 0;
    for (gradient) |number| {
        length_squared += @as(f64, number) * @as(f64, number);
    }
    const gradient_length: f64 = @sqrt(length_squared);
    try expect(gradient_length > 0);
    var checks: report.Checks = .{};
    // With the reward's critic: its bootstrap's share of the gradient - the part a backward without it lacks - which
    // must be plain, or the slopes would not test it.
    if (kit.rewardCritic() != null) {
        var without_critic: LatentKit(zn_mlp) = kit;
        without_critic.imagined_root.?.reward_loss.?.critic = null;
        without_critic.policyBackward();
        const without_read: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
        var gap_squared: f64 = 0;
        for (gradient, without_read[first..trained_end]) |with, without| {
            const gap: f64 = @as(f64, with) - @as(f64, without);
            gap_squared += gap * gap;
        }
        const bootstrap_share: f64 = @sqrt(gap_squared) / gradient_length;
        report.print("\n  the bootstrap's share of the policy's gradient: {d:.3}\n", .{bootstrap_share});
        checks.holds(bootstrap_share > 0.1, "the bootstrap's share of the gradient {d}, too small to test\n", .{
            bootstrap_share,
        });
    }
    // The survival past the horizon at the staged weights: each row's, which the shape's fall sets between the ends,
    // so that the terminations' gradients and the survival's weights are part of what the slopes measure.
    const survivals: []f64 = try owned.alloc(f64, kit.rows);
    _ = try stagedRewardLoss(staged, &host, survivals);
    report.print("\n  the survival past the horizon, by row: {any}\n", .{survivals});
    for (survivals, 0..) |survival, row| {
        checks.holds(survival > 0.02 and survival < 0.98, "row {d}'s survival past the horizon {d}, not between " ++
            "the ends\n", .{ row, survival });
    }
    // The directions: the gradient's own, then each of the three largest numbers' weight alone.
    const direction_count: usize = 4;
    const directions: [][]f32 = try owned.alloc([]f32, direction_count);
    for (directions) |*direction| {
        direction.* = try owned.alloc(f32, gradient.len);
        @memset(direction.*, 0);
    }
    for (directions[0], gradient) |*number, gradient_number| {
        number.* = @floatCast(@as(f64, gradient_number) / gradient_length);
    }
    var largest_taken: [3]usize = @splat(gradient.len);
    for (&largest_taken, 1..) |*taken, direction_index| {
        var best: usize = 0;
        var best_size: f32 = -1;
        for (gradient, 0..) |number, index| {
            const is_taken: bool = indexOfScalar(usize, &largest_taken, index) != null;
            if (!is_taken and @abs(number) > best_size) {
                best = index;
                best_size = @abs(number);
            }
        }
        taken.* = best;
        directions[direction_index][best] = 1;
    }
    const move: f32 = 1e-2;
    const original: []f32 = try owned.dupe(f32, staged.weights[first..trained_end]);
    for (directions, 0..) |direction, direction_index| {
        var losses: [2]f64 = undefined;
        for ([_]f32{ move, -move }, &losses) |signed_move, *loss| {
            for (staged.weights[first..trained_end], original, direction) |*weight, before, along| {
                weight.* = before + signed_move * along;
            }
            staged.upload(&host);
            kit.forward();
            loss.* = try stagedRewardLoss(staged, &host, null);
        }
        @memcpy(staged.weights[first..trained_end], original);
        const slope: f64 = (losses[0] - losses[1]) / (2 * @as(f64, move));
        var predicted: f64 = 0;
        for (gradient, direction) |gradient_number, along| {
            predicted += @as(f64, gradient_number) * @as(f64, along);
        }
        const gap: f64 = @abs(slope - predicted);
        const allowed_gap: f64 = 2e-2 * @abs(predicted) + 1e-5 * gradient_length;
        report.print("\n  the reward's loss, direction {d}: {e} by differences, {e} backpropagated\n", .{
            direction_index,
            slope,
            predicted,
        });
        checks.holds(gap <= allowed_gap, "direction {d}: {d} by differences, {d} backpropagated (the gradient's " ++
            "length {d})\n", .{ direction_index, slope, predicted, gradient_length });
    }
    try checks.finish();
}

/// THE REWARD's SHAPE ITS GRADIENT IS CHECKED AT (`expectRewardGradientsAreSlopes`), its critic as `critic` says. The
/// reward as the policy's loss (`ImaginedRoot.RewardLoss`), its whole step - its tracking terms, its action rate and
/// its contact term - the first decision's rate against the actions given before the window, at an action scale of
/// 0.6. Two bodies are the feet, the reference's contacts drawn at random, the sigmoid a metre wide and the term
/// weighed at 2: at its own 0.25 its share of the gradient is a few hundredths - with its backward skipped, the test
/// failed by 3% on one weight alone - and at 2 eight times that. The features read as a character of 18 bodies, the
/// root's velocities at its own columns; the reward's scales wide beside the random states' gaps, so every term has a
/// slope; the policy reads its root target, so the root's chain carries both its target's gradient and the reward's.
/// The roots stand upright, as a character's do: a root turned at random can face straight up or down, where its
/// heading - and the anchored reference turned by it - moves by radians for a turn of milliradians. A fall past most
/// of the random states' gaps - their heights a metre or so apart, their roots' uprightness half of one - by two or
/// three of its sigmoids' widths, so that each state's soft termination is a tenth or two and a rollout's five states
/// leave a survival well between the ends: the terminations' gradients and the survival's weights are both in what
/// the slopes measure.
fn rewardGradientShape(critic: ?StagedCriticShape) ImaginedRootShape {
    const local_layout: rbt.LocalLayout = .of(19);
    const scales: rbt.SuperMimicScales = .{
        .body_position = 3.0,
        .body_rotation = 2.0,
        .body_velocity = 4.0,
        .body_angular = 6.0,
        .root_position = 3.0,
        .root_rotation = 2.0,
        .contact_weight = 2.0,
        .contact_width = 1.0,
    };
    const contact_feet: rbt.ContactFeet = .{ .bodies = .{ 5, 9 }, .heights = .{ 1.0, 0.8 } };
    const fall: rbt.SoftFall = .{
        .height = 4.0,
        .height_width = 1.0,
        .tilt = 1.7,
        .tilt_width = 0.4,
        .root_up = vec(0, 0, 1),
    };
    const shape: ImaginedRootShape = .{
        .velocity_column = local_layout.velocities_at,
        .angular_column = local_layout.angular_at,
        .decision_seconds = 0.1,
        .slot_weight_scale = 1.5,
        .reward = .{
            .discount = 0.8,
            .scales = scales,
            .fall = fall,
            .contact_feet = contact_feet,
            .critic = critic,
        },
        .upright_roots = true,
        .action_scale = 0.6,
    };
    return shape;
}

test "robot_latent_kit: the policy's gradient under SuperMimic's reward is its loss's slope" {
    // The weight gradients against central differences of minus the discounted reward over whole rollouts, the reward
    // scored again by its forward kernel and the rate from the raw actions after each moved rollout
    // (`rewardGradientShape`).
    const no_critic: ?StagedCriticShape = null;
    try expectRewardGradientsAreSlopes(rewardGradientShape(no_critic));
}

test "robot_latent_kit: the policy's gradient with the reward critic's bootstrap is its loss's slope" {
    // The reward's loss as above with its critic's value past the horizon (`ImaginedRoot.RewardCritic`, XMimic's
    // bootstrap): minus gamma^H times each row's survival past the horizon times the critic's value of its last state,
    // over the rows, the value read again from each moved rollout's critic inputs. The critic reads its whole input -
    // the state's features directly, the goal, and the view through the bodies posed from the features and the
    // imagined root - its last layer five times PyTorch's start, so that its share of the gradient is plain.
    const critic: StagedCriticShape = .{ .output_scale = 5.0 };
    try expectRewardGradientsAreSlopes(rewardGradientShape(critic));
}

test "robot_latent_kit: the reward critic's bootstrap through its view alone is its loss's slope" {
    // As the bootstrap's test, the critic's first layer reading the view alone: the last state reaches the value only
    // through the view's backward (`robot.superMimicCriticErrorsBackward`, `zn_mlp.lat_critic_bootstrap_bwd`) - into
    // the features each body is posed from and into the imagined root, whose chain carries it back through the
    // rollout.
    const critic: StagedCriticShape = .{ .output_scale = 5.0, .view_only = true };
    try expectRewardGradientsAreSlopes(rewardGradientShape(critic));
}

/// THE HELD OBJECTIVE of a staged kit's held rollout of `steps` decisions (`LatentKit.heldBackward`): SuperMimic's
/// tracking total at each of its rolled states (`LatentKit.heldTotals`), discounted a decision - the first state's
/// counted whole - and summed over the rows and the states in f64. No survival, rate, contact or limits: the objective
/// the held backward differentiates.
fn heldObjective(
    kit: LatentKit(zn_mlp),
    host: *compute_host.Compute(zn_mlp),
    steps: u32,
) !f64 {
    const totals_at: u32 = kit.heldTotals(steps);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const discount_a_decision: f64 = kit.imagined_root.?.reward_loss.?.discount;
    var objective: f64 = 0;
    var discount: f64 = 1;
    for (0..steps) |step| {
        for (acts[totals_at + step * kit.rows ..][0..kit.rows]) |total| {
            objective += discount * total;
        }
        discount *= discount_a_decision;
    }
    return objective;
}

/// The first `steps` decisions' `choices`, [decision][row][action], staged where a held rollout reads them.
fn stageHeldChoices(
    kit: LatentKit(zn_mlp),
    staging: []f32,
    choices: []const f32,
    steps: u32,
) void {
    const step_actions: u32 = kit.rows * kit.actions;
    for (0..steps) |step| {
        const at: u32 = kit.heldChoicesAt(@intCast(step));
        @memcpy(staging[at..][0..step_actions], choices[step * step_actions ..][0..step_actions]);
    }
}

/// THE HELD GRADIENT OF `steps` DECISIONS AGAINST ITS SLOPES (the test below): `choices` staged, the held rollout and
/// its backward run, the gradient read decision after decision; then the held objective's slopes (`heldObjective`),
/// the rollout run again for each move - along the gradient's own direction, where the slope must be the gradient's
/// length, and along each of its three largest numbers alone.
fn expectHeldGradientIsSlope(
    owned: Allocator,
    host: *compute_host.Compute(zn_mlp),
    staged: ImaginedRootKit,
    kit: LatentKit(zn_mlp),
    choices: []const f32,
    steps: u32,
) !void {
    const step_actions: u32 = kit.rows * kit.actions;
    const choice_count: usize = steps * step_actions;
    const held_choices: []const f32 = choices[0..choice_count];
    stageHeldChoices(kit, staged.staging, held_choices, steps);
    staged.upload(host);
    kit.heldRollout(steps);
    kit.heldBackward(steps);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const gradient: []f32 = try owned.alloc(f32, choice_count);
    for (0..steps) |step| {
        const kept: []const f32 = acts[kit.heldGradientAt(@intCast(step))..][0..step_actions];
        @memcpy(gradient[step * step_actions ..][0..step_actions], kept);
    }
    var length_squared: f64 = 0;
    for (gradient) |number| {
        length_squared += @as(f64, number) * @as(f64, number);
    }
    const gradient_length: f64 = @sqrt(length_squared);
    var checks: report.Checks = .{};
    checks.holds(gradient_length > 0 and isFinite(gradient_length), "{d} decisions: the gradient's length {d}\n", .{
        steps,
        gradient_length,
    });
    // The directions: the gradient's own, then each of its three largest numbers alone.
    const direction_count: usize = 4;
    const directions: [][]f32 = try owned.alloc([]f32, direction_count);
    for (directions) |*direction| {
        direction.* = try owned.alloc(f32, choice_count);
        @memset(direction.*, 0);
    }
    for (directions[0], gradient) |*number, gradient_number| {
        number.* = @floatCast(@as(f64, gradient_number) / gradient_length);
    }
    var largest_taken: [3]usize = @splat(choice_count);
    for (&largest_taken, 1..) |*taken, direction_index| {
        var best: usize = 0;
        var best_size: f32 = -1;
        for (gradient, 0..) |number, index| {
            const is_taken: bool = indexOfScalar(usize, &largest_taken, index) != null;
            if (!is_taken and @abs(number) > best_size) {
                best = index;
                best_size = @abs(number);
            }
        }
        taken.* = best;
        directions[direction_index][best] = 1;
    }
    // Each slope Richardson's (9 D(h) - D(3h)) / 8 of two central differences, their curvature's error cancelled, at
    // h = 5e-2. The rolled states' f32 rounding moves the objective by some 1e-5 however a choice moves, and a slope
    // carries that over 2h: at h = 1e-2 the second row's choices at its second decision came out 2-4% off, at 5e-2
    // within 1.1% and the gradient's own direction within 1e-4 (Dec 9).
    const move: f32 = 5e-2;
    const moved: []f32 = try owned.alloc(f32, choice_count);
    for (directions, 0..) |direction, direction_index| {
        var differences: [2]f64 = undefined;
        for ([_]f32{ move, 3 * move }, &differences) |step_size, *difference| {
            var objectives: [2]f64 = undefined;
            for ([_]f32{ step_size, -step_size }, &objectives) |signed_move, *objective| {
                for (moved, held_choices, direction) |*number, choice, along| {
                    number.* = choice + signed_move * along;
                }
                stageHeldChoices(kit, staged.staging, moved, steps);
                staged.upload(host);
                kit.heldRollout(steps);
                objective.* = try heldObjective(kit, host, steps);
            }
            difference.* = (objectives[0] - objectives[1]) / (2 * @as(f64, step_size));
        }
        const slope: f64 = (9 * differences[0] - differences[1]) / 8;
        var predicted: f64 = 0;
        for (gradient, direction) |gradient_number, along| {
            predicted += @as(f64, gradient_number) * @as(f64, along);
        }
        const gap: f64 = @abs(slope - predicted);
        const allowed_gap: f64 = 2e-2 * @abs(predicted) + 1e-5 * gradient_length;
        report.print("\n  the held objective over {d} decisions, direction {d}: {e} by differences, {e} " ++
            "backpropagated\n", .{ steps, direction_index, slope, predicted });
        checks.holds(gap <= allowed_gap, "{d} decisions, direction {d}: {d} by differences, {d} backpropagated (the " ++
            "gradient's length {d})\n", .{ steps, direction_index, slope, predicted, gradient_length });
    }
    try checks.finish();
}

test "robot_latent_kit: a rollout on held actions - its discounted tracking's slope in every choice is its gradient" {
    // THE KIT ON HELD ACTIONS (`LatentKit.heldRollout`, `heldBackward`; nablamimic_plan.md, C4.1), on the reward's
    // staged kit (`rewardGradientShape`) with the action filter on - 0.6 for the offsets, 0.8 for the last five
    // numbers, the stiffnesses - so that the filter's carry is in what is measured: each decision's choice given at
    // random where the policy's raw action lies, the world model rolled on them from the window's first state, the
    // root imagined beneath. The objective - SuperMimic's tracking total at every rolled state, discounted a decision,
    // summed over the rows - scored again by the reward's forward kernel; its gradient against its slopes
    // (`expectHeldGradientIsSlope`), as the reward's policy gradient is checked and for the same reason: a sum of
    // totals near 1 each, rounded in f32, carries too much noise for a slope along one small number. Over the kit's
    // whole horizon of five decisions, and over its first two alone - a window shorter than the horizon.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var rng: Random.DefaultPrng = .init(211);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const no_critic: ?StagedCriticShape = null;
    const staged: ImaginedRootKit = try stageImaginedRootKit(owned, &host, random, rewardGradientShape(no_critic));
    var kit: LatentKit(zn_mlp) = staged.kit;
    kit.filter = 0.6;
    kit.stiffness_filter = 0.8;
    kit.stiffness_count = 5;
    // The choices: each decision's raw action at random.
    const choices: []f32 = try owned.alloc(f32, kit.steps * kit.rows * kit.actions);
    for (choices) |*choice| {
        choice.* = random.floatNorm(f32);
    }
    try expectHeldGradientIsSlope(owned, &host, staged, kit, choices, kit.steps);
    const shorter: u32 = 2;
    try expectHeldGradientIsSlope(owned, &host, staged, kit, choices, shorter);
}

/// The variant of a rollout the kit is checked under (`expectPolicyRolloutFollowsCpu`): the action filter - the joints'
/// offsets' share, the stiffnesses' share for an action's last `stiffness_count` numbers - whether each row's window
/// starts from staged actions rather than from rest, and whether the policy reads the action applied before its
/// decision through a block of random weights (zero otherwise). The defaults: no filter, no block.
const RolloutVariant = struct {
    offsets: f32 = 1.0,
    stiffness: f32 = 1.0,
    stiffness_count: u32 = 0,
    starting_actions: bool = false,
    applied_block: bool = false,
    /// The world model with a skip head (4 decisions, a projection 6 on) and the rollout on a schedule of 1s and 4s,
    /// each step's tracking cost weighted by its decisions.
    skips: bool = false,
};

/// A policy choosing every step's action, the world model predicting the consequence, 8 steps - against the CPU
/// learner's own `policyWith` feeding the CPU model's `stepWith`, with the action filter as `rollout_variant` sets it:
/// each action blended into the one before at its number's share, from the window's starting actions. Not bitwise: the
/// CPU learner's policy sums its state and goal terms interleaved, the kit goal block then state block.
fn expectPolicyRolloutFollowsCpu(rollout_variant: RolloutVariant) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const hp: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    var rng: Random.DefaultPrng = .init(53);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const policy_shapes = [7][2]usize{
        .{ f, hp }, .{ f, hp }, .{ 1, hp }, // first layer: state, goal, bias
        .{ hp, hp }, .{ 1, hp }, .{ hp, a }, .{ 1, a }, // second layer, and the raw action
    };
    var policy: [7]Tensor = undefined;
    for (&policy, policy_shapes) |*p, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        const deviation: f32 = @sqrt(1.0 / _f32(shape[0]));
        for (p.data) |*w| {
            w.* = deviation * random.floatNorm(f32);
        }
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, f, hp);
    kit.action_scale = 0.3;
    kit.sigma = 0.3;
    kit.filter = rollout_variant.offsets;
    kit.stiffness_filter = rollout_variant.stiffness;
    kit.stiffness_count = rollout_variant.stiffness_count;
    kit.seed = 1234;
    host.element_count = kit.total + kit.param_count + kit.policy_count;
    const packed_world: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(world, packed_world);
    host.upload(.params, packed_world);
    const packed_policy: []f32 = try owned.alloc(f32, kit.policy_count);
    // The applied action's block: random weights when the variant reads it, so its terms are really summed.
    const applied_block_t: Tensor = try .alloc(owned, &.{ a, hp });
    for (applied_block_t.data) |*weight| {
        weight.* = if (rollout_variant.applied_block) 0.2 * random.floatNorm(f32) else 0.0;
    }
    kit.packPolicyWithApplied(policy, applied_block_t.data, packed_policy);
    host.uploadAt(.params, kit.p_at, packed_policy);
    // Every row's goal and reference; block 0's state. (Actions: the policy's to write.)
    const staging: []f32 = try owned.alloc(f32, kit.total);
    @memset(staging, 0.0);
    for (0..steps + 1) |step| {
        const base: usize = kit.blockX(@intCast(step));
        for (0..rows) |row| {
            for (0..f + f + r) |c| {
                const state_column: bool = c >= f and c < 2 * f;
                if (step == 0 or !state_column) {
                    staging[base + row * kit.width + c] = random.floatNorm(f32);
                }
            }
        }
    }
    // Each row's window from staged actions - what the trainer will hand it from the replay - or from rest.
    const starting_actions: []f32 = staging[kit.start_actions_at..][0 .. rows * a];
    if (rollout_variant.starting_actions) {
        for (starting_actions) |*number| {
            number.* = 0.5 * random.floatNorm(f32);
        }
    }
    host.upload(.acts, staging);
    kit.forward();
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;

    const z: []f32 = try owned.alloc(f32, f);
    const action: []f32 = try owned.alloc(f32, a);
    const applied: []f32 = try owned.alloc(f32, a);
    const world_hidden: [2][]f32 = .{ try owned.alloc(f32, h), try owned.alloc(f32, h) };
    const policy_hidden: [2][]f32 = .{ try owned.alloc(f32, hp), try owned.alloc(f32, hp) };
    var worst_state: f32 = 0.0;
    var worst_action: f32 = 0.0;
    for (0..rows) |row| {
        @memcpy(z, staging[kit.blockX(0) + row * kit.width + f ..][0..f]);
        @memcpy(applied, starting_actions[row * a ..][0..a]);
        for (0..steps) |step| {
            const at: usize = kit.blockX(@intCast(step)) + row * kit.width;
            const goal: []const f32 = staging[at..][0..f];
            // The action applied before this decision, through the block, when the variant reads it - as the kit's
            // policy reads it; without the block, neither side sees what it applies.
            const applied_row: latent.AppliedRow = .{ .weights = applied_block_t, .action = applied };
            const seen: ?latent.AppliedRow = if (rollout_variant.applied_block) applied_row else null;
            latent.policyWith(policy, policy_hidden[0], policy_hidden[1], z, goal, seen, action);
            // The noise, from the kit's own function (the kernel's), then the scale.
            const step_seed: u32 = zn_mlp.latStepSeed(1234, @intCast(step));
            for (action, 0..) |*x, j| {
                x.* = 0.3 * (x.* + 0.3 * zn_mlp.latNoise(step_seed, @intCast(row), @intCast(j)));
            }
            // The action filter: each number blended into what was applied before, at its own share (the joints'
            // offsets first, the stiffnesses last), as `lat_act` writes it.
            const offset_count: usize = a - rollout_variant.stiffness_count;
            for (action, applied, 0..) |*x, *before, j| {
                const share: f32 = if (j < offset_count) rollout_variant.offsets else rollout_variant.stiffness;
                if (share != 1.0) {
                    const kept_share: f32 = 1.0 - share;
                    const new_part: f32 = share * x.*;
                    const kept_part: f32 = kept_share * before.*;
                    x.* = new_part + kept_part;
                }
                before.* = x.*;
            }
            for (action, acts[at + 2 * f + r ..][0..a]) |cpu, gpu| {
                worst_action = @max(worst_action, gapInUnits(cpu, gpu, 1.0));
            }
            latent.stepWith(world, world_hidden[0], world_hidden[1], z, staging[at + 2 * f ..][0..r], action);
            for (z, acts[kit.blockZ(@intCast(step + 1)) + row * f ..][0..f]) |cpu, gpu| {
                worst_state = @max(worst_state, gapInUnits(cpu, gpu, 1.0));
            }
        }
    }
    report.print("\n  policy in the rollout, 8 steps: worst action difference {e}, worst state {e}\n", .{
        worst_action,
        worst_state,
    });
    try expect(worst_action <= 1.0e-5 and worst_state <= 1.0e-4);
}

test "robot_latent_kit: the policy acts in the rollout, and the kit follows the CPU learner" {
    try expectPolicyRolloutFollowsCpu(.{});
}

test "robot_latent_kit: the policy reads the action applied before its decision, as the CPU learner's does" {
    // A random block for the applied action, the action filter on (so what was applied differs from what was asked),
    // each row's window from staged actions: the kit's first layer adds the block's terms after the goal's and the
    // state's, as `policyWith` does.
    try expectPolicyRolloutFollowsCpu(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
        .applied_block = true,
    });
}

test "robot_latent_kit: the action filter in the rollout, offsets and stiffnesses at their own shares" {
    // The kit follows the CPU learner with the filter on: offsets at 0.25, an action's last two numbers at 0.5, each
    // row's window starting from staged actions.
    try expectPolicyRolloutFollowsCpu(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
    });
}

/// The policy's loss - distance from the goal at every step, plus the action price - backpropagated through a FIXED
/// world model, against zimrnum's graph built from the CPU learner's own `policyOnGraph` and the CPU model's own
/// `step`, the same noise drawn from the kit's hash. The kit's loss is the SUM over steps: every policy gradient must
/// be `steps` times the CPU's. With the action filter as `rollout_variant` sets it, each scaled action is blended into
/// the one before at its number's share, from the window's starting actions - the kit's carry against the graph's own
/// differentiation of the blend.
fn expectPolicyGradientsMatchZimrnum(rollout_variant: RolloutVariant, world_form: WorldForm) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const hp: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    const scale: f32 = 0.3;
    const sigma: f32 = 0.3;
    const price: f32 = 0.1;
    // And the smoothness price (CAPS), so its kernel path - each step's action pulled toward its neighbours -
    // is checked against autodiff too.
    const smooth: f32 = 0.3;
    const seed: u32 = 99;
    var rng: Random.DefaultPrng = .init(61);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const policy_shapes = [7][2]usize{
        .{ f, hp }, .{ f, hp }, .{ 1, hp }, // first layer: state, goal, bias
        .{ hp, hp }, .{ 1, hp }, .{ hp, a }, .{ 1, a }, // second layer, and the raw action
    };
    var policy: [7]Tensor = undefined;
    for (&policy, policy_shapes) |*p, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        const deviation: f32 = @sqrt(1.0 / _f32(shape[0]));
        for (p.data) |*w| {
            w.* = deviation * random.floatNorm(f32);
        }
    }
    // Goals for steps 0..steps, a start, references: the same numbers for the kit and the graph.
    var goals: [steps + 1]Tensor = undefined;
    for (&goals) |*goal| {
        goal.* = try randomTensor(owned, random, rows, f);
    }
    const start: Tensor = try randomTensor(owned, random, rows, f);
    var refs: [steps]Tensor = undefined;
    for (&refs) |*ref| {
        ref.* = try randomTensor(owned, random, rows, r);
    }

    // The kit.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const skip_heads: WorldHeads = .{ .skip_steps = 4, .projection_steps = 6 };
    const heads: WorldHeads = if (rollout_variant.skips) skip_heads else .{};
    const schedule = [steps]u32{ 1, 4, 1, 1, 4, 4, 1, 4 };
    var kit: LatentKit(zn_mlp) = try .initInForm(&host, f, r, a, h, rows, steps, f, hp, world_form, heads);
    if (rollout_variant.skips) {
        kit.skips = &schedule;
    }
    const skip_head: [2]Tensor = try randomSkipHead(owned, random, f, h);
    kit.action_scale = scale;
    kit.sigma = sigma;
    kit.seed = seed;
    kit.filter = rollout_variant.offsets;
    kit.stiffness_filter = rollout_variant.stiffness;
    kit.stiffness_count = rollout_variant.stiffness_count;
    kit.sees_applied = rollout_variant.applied_block;
    kit.w_action = price;
    kit.w_smooth = smooth;
    host.element_count = @max(kit.total, @max(kit.dtotal, kit.param_count + kit.policy_count));
    // The world model's weights: the CPU model's eight tensors for the dense form, a zimrnum `Mlp` for SuperMimic's.
    var normed_mlp: ?zn.Mlp(f32) = null;
    switch (world_form) {
        .dense_tanh => {
            if (rollout_variant.skips) {
                host.upload(.params, try packTwoHeads(owned, world, skip_head, kit.param_count));
            } else {
                const packed_world: []f32 = try owned.alloc(f32, kit.param_count);
                kit.packWeights(world, packed_world);
                host.upload(.params, packed_world);
            }
        },
        .normed_silu => normed_mlp = try uploadNormedWorld(owned, kit, 67),
    }
    // The block reading the action applied before each decision: random weights when the variant has one, zero
    // otherwise - packed after the layers, as the kit holds it.
    const applied_block_t: Tensor = try .alloc(owned, &.{ a, hp });
    for (applied_block_t.data) |*weight| {
        weight.* = if (rollout_variant.applied_block) 0.2 * random.floatNorm(f32) else 0.0;
    }
    const packed_policy: []f32 = try owned.alloc(f32, kit.policy_count);
    kit.packPolicyWithApplied(policy, applied_block_t.data, packed_policy);
    host.uploadAt(.params, kit.p_at, packed_policy);
    const staging: []f32 = try owned.alloc(f32, kit.total);
    @memset(staging, 0.0);
    for (0..steps) |step| {
        for (0..rows) |row| {
            const at: usize = kit.blockX(@intCast(step)) + row * kit.width;
            @memcpy(staging[at..][0..f], goals[step].data[row * f ..][0..f]);
            @memcpy(staging[at + 2 * f ..][0..r], refs[step].data[row * r ..][0..r]);
            if (step == 0) {
                @memcpy(staging[at + f ..][0..f], start.data[row * f ..][0..f]);
            }
        }
    }
    for (1..steps + 1) |step| {
        @memcpy(staging[kit.blockG(@intCast(step))..][0 .. rows * f], goals[step].data);
    }
    // Each row's window from staged actions, or from rest - the same on the graph's side below.
    const starting_actions: []f32 = staging[kit.start_actions_at..][0 .. rows * a];
    if (rollout_variant.starting_actions) {
        for (starting_actions) |*number| {
            number.* = 0.5 * random.floatNorm(f32);
        }
    }
    host.upload(.acts, staging);
    kit.forward();
    kit.policyBackward();
    const grads: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;

    // zimrnum: the CPU learner's loss on the same numbers.
    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    var policy_vars: [7]Var = undefined;
    for (&policy_vars, policy) |*v, p| {
        v.* = try g.parameter(p);
    }
    var world_vars: [8]Var = undefined;
    for (&world_vars, world) |*v, p| {
        v.* = try g.parameter(p);
    }
    // the normed form held fixed on the graph too: its tensors constants, bound once for every step.
    const normed_bound: ?[]Var = if (normed_mlp) |mlp| try mlp.bind(g, .frozen, owned) else null;
    const applied_block_var: Var = try g.parameter(applied_block_t);
    const ones_t: Tensor = try .alloc(owned, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    const ones: Var = try g.constant(ones_t);
    // The skip head held fixed on the graph, as the world model is.
    const skip_head_vars = [2]Var{ try g.constant(skip_head[0]), try g.constant(skip_head[1]) };
    const zeros_t: Tensor = try .alloc(owned, &.{ rows, a });
    @memset(zeros_t.data, 0.0);
    const no_action: Var = try g.constant(zeros_t);
    var z: Var = try g.constant(start);
    var total: ?Var = null;
    var previous: ?Var = null;
    // The action filter on the graph: every number's share and the rest, per row, and the action applied before -
    // the window's starting actions. With no filter, no filter ops at all.
    const filtering: bool = rollout_variant.offsets != 1.0 or rollout_variant.stiffness != 1.0;
    const shares_t: Tensor = try .alloc(owned, &.{ rows, a });
    const kept_t: Tensor = try .alloc(owned, &.{ rows, a });
    const offset_count: usize = a - rollout_variant.stiffness_count;
    for (0..rows) |row| {
        for (0..a) |j| {
            const share: f32 = if (j < offset_count) rollout_variant.offsets else rollout_variant.stiffness;
            shares_t.data[row * a + j] = share;
            kept_t.data[row * a + j] = 1.0 - share;
        }
    }
    const shares: Var = try g.constant(shares_t);
    const kept: Var = try g.constant(kept_t);
    const starting_t: Tensor = try .alloc(owned, &.{ rows, a });
    @memcpy(starting_t.data, starting_actions);
    var applied: Var = try g.constant(starting_t);
    for (0..steps) |step| {
        const noise_t: Tensor = try .alloc(owned, &.{ rows, a });
        const step_seed: u32 = zn_mlp.latStepSeed(seed, @intCast(step));
        for (0..rows) |row| {
            for (0..a) |j| {
                noise_t.data[row * a + j] = zn_mlp.latNoise(step_seed, @intCast(row), @intCast(j));
            }
        }
        const goal: Var = try g.constant(goals[step]);
        // The policy reading the action applied before this decision through its block, when the variant has one: the
        // graph then carries the reading's gradient back into that earlier action, as the kit's backward does.
        const applied_input: ?latent.Learner.AppliedInput = if (rollout_variant.applied_block)
            .{ .weights = applied_block_var, .action = applied }
        else
            null;
        const raw: Var = try latent.Learner.policyOnGraph(g, policy_vars, z, goal, applied_input, ones);
        const noisy: Var = try g.add(raw, try g.scale(try g.constant(noise_t), sigma));
        const chosen: Var = try g.scale(noisy, scale);
        // The action filter: each number's share of the new action plus the rest of the one applied before.
        const action: Var = if (filtering) blended: {
            const new_part: Var = try g.mul(chosen, shares);
            const kept_part: Var = try g.mul(applied, kept);
            break :blended try g.add(new_part, kept_part);
        } else chosen;
        applied = action;
        const reference: Var = try g.constant(refs[step]);
        const decisions: u32 = if (rollout_variant.skips) schedule[step] else 1;
        z = if (normed_mlp) |mlp|
            try normedWorldStep(g, mlp, normed_bound.?, z, reference, action)
        else if (rollout_variant.skips)
            try twoHeadStep(g, world_vars, skip_head_vars, z, reference, action, ones, decisions, 6, null)
        else
            try latent.LatentWorld.step(g, world_vars, z, reference, action, ones);
        var term: Var = try g.scale(try g.mseLoss(z, try g.constant(goals[step + 1])), _f32(decisions));
        term = try g.add(term, try g.scale(try g.mseLoss(raw, no_action), price));
        if (previous) |before| {
            const jump: Var = try g.add(raw, try g.scale(before, -1.0));
            term = try g.add(term, try g.scale(try g.mseLoss(jump, no_action), smooth));
        }
        previous = raw;
        total = if (total) |t| try g.add(t, term) else term;
    }
    try g.backward(try g.scale(total.?, 1.0 / _f32(steps)));

    // Compare in the kit's packing order: goal block, state block, then the rest.
    var worst: f32 = 0.0;
    var largest: f32 = 0.0;
    var at: usize = kit.p_at;
    for ([_]usize{ 1, 0, 2, 3, 4, 5, 6 }) |i| {
        const cpu: Tensor = try g.gradOf(policy_vars[i]);
        for (cpu.data) |grad| {
            const expected: f32 = _f32(steps) * grad;
            worst = @max(worst, gapInUnits(grads[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    }
    // The applied action's block, last, in the same order (a row per action number, a column per hidden unit).
    const applied_block_size: usize = kit.actions * kit.policy_hidden;
    if (rollout_variant.applied_block) {
        const cpu_block: Tensor = try g.gradOf(applied_block_var);
        for (cpu_block.data) |grad| {
            const expected: f32 = _f32(steps) * grad;
            worst = @max(worst, gapInUnits(grads[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    } else {
        at += applied_block_size;
    }
    try expect(at == kit.p_at + kit.policy_count);
    report.print("\n  policy gradients vs zimrnum, {d} weights: worst difference {e} (largest {e})\n", .{
        kit.policy_count,
        worst,
        largest,
    });
    try expect(worst <= 1.0e-4 * largest);
}

test "robot_latent_kit: the policy's gradients through the frozen world model match zimrnum" {
    try expectPolicyGradientsMatchZimrnum(.{}, .dense_tanh);
}

test "robot_latent_kit: the policy's gradients through skips of the frozen world model match zimrnum" {
    // A schedule of 1s and 4s through the two-headed world model, each step's cost weighted by its decisions, the
    // action filter on: the policy's every gradient against the graph's.
    try expectPolicyGradientsMatchZimrnum(.{ .offsets = 0.25, .skips = true }, .dense_tanh);
}

test "robot_latent_kit: the policy's gradients through the frozen world model in the normed form match zimrnum" {
    // The world model held fixed (`kit_mlp.ParameterGradients.none`): only the gradient at its inputs is carried back,
    // the action columns' into the policy, the state columns' into the state before - with the action filter on, so
    // the gradient also reaches earlier decisions through the actions applied before.
    try expectPolicyGradientsMatchZimrnum(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
        .applied_block = true,
    }, two_layer_normed_world);
}

test "robot_latent_kit: the policy's gradients through its reading of the applied action match zimrnum" {
    // The policy reads the action applied before each decision through a random block, with the action filter on and
    // windows from staged actions: the block's own gradient, and the reading's gradient carried back into the earlier
    // decision's action (`lat_act_bwd`'s `lat_applied_gradient`).
    try expectPolicyGradientsMatchZimrnum(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
        .applied_block = true,
    }, .dense_tanh);
}

test "robot_latent_kit: the policy's gradients through the action filter match zimrnum" {
    // Offsets at 0.25, an action's last two numbers at 0.5, each row's window from staged actions.
    try expectPolicyGradientsMatchZimrnum(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
    }, .dense_tanh);
}

/// THE LABELS' LOSS - the mean squared distance between the action the policy would give at each row's first decision
/// and the row's label, times its weight (`LatentKit.labelBackward`) - against zimrnum's graph built from the CPU
/// learner's own `policyOnGraph`: every policy gradient; the loss's value for the log against the graph's; and,
/// trained on the same batch, the loss falling while the world model's weights stay as they were. With the action
/// filter as `rollout_variant` sets it, the policy's scaled output is blended into each row's starting action at its
/// number's share before it is compared; with the applied block, the policy also reads that starting action. The
/// kit's exploration is on and must play no part: a label is compared with the action the policy means to give.
fn expectLabelGradientsMatchZimrnum(rollout_variant: RolloutVariant) !void {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    const hp: u32 = 32;
    const rows: u32 = 4;
    const steps: u32 = 8;
    const scale: f32 = 0.3;
    const label_weight: f32 = 2.5;
    var rng: Random.DefaultPrng = .init(67);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const policy_shapes = [7][2]usize{
        .{ f, hp }, .{ f, hp }, .{ 1, hp }, // first layer: state, goal, bias
        .{ hp, hp }, .{ 1, hp }, .{ hp, a }, .{ 1, a }, // second layer, and the raw action
    };
    var policy: [7]Tensor = undefined;
    for (&policy, policy_shapes) |*p, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        const deviation: f32 = @sqrt(1.0 / _f32(shape[0]));
        for (p.data) |*w| {
            w.* = deviation * random.floatNorm(f32);
        }
    }
    // Each row's first decision: the goal it aims at, the state it is in, the reference (which no label reads), and
    // the label - the action recorded there.
    const goal: Tensor = try randomTensor(owned, random, rows, f);
    const start: Tensor = try randomTensor(owned, random, rows, f);
    const reference: Tensor = try randomTensor(owned, random, rows, r);
    const labels: Tensor = try randomTensor(owned, random, rows, a);

    // The kit, with a stats block after its weights as a learner keeps one - and its exploration on.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, rows, steps, f, hp);
    kit.action_scale = scale;
    kit.sigma = 0.3;
    kit.seed = 99;
    kit.filter = rollout_variant.offsets;
    kit.stiffness_filter = rollout_variant.stiffness;
    kit.stiffness_count = rollout_variant.stiffness_count;
    kit.sees_applied = rollout_variant.applied_block;
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = kit.total,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    kit.stats_at = layout.reserveParams(kit_mod.DeviceStats.reserved_floats);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const packed_world: []f32 = try owned.alloc(f32, kit.param_count);
    kit.packWeights(world, packed_world);
    host.upload(.params, packed_world);
    const applied_block_t: Tensor = try .alloc(owned, &.{ a, hp });
    for (applied_block_t.data) |*weight| {
        weight.* = if (rollout_variant.applied_block) 0.2 * random.floatNorm(f32) else 0.0;
    }
    const packed_policy: []f32 = try owned.alloc(f32, kit.policy_count);
    kit.packPolicyWithApplied(policy, applied_block_t.data, packed_policy);
    host.uploadAt(.params, kit.p_at, packed_policy);
    // The first wide row of every window, as a gather of one-step windows leaves it: [goal | state | reference |
    // the recorded action]. Every other number of the kit's blocks is zero.
    const staging: []f32 = try owned.alloc(f32, kit.total);
    @memset(staging, 0.0);
    for (0..rows) |row| {
        const row_at: usize = kit.blockX(0) + row * kit.width;
        @memcpy(staging[row_at..][0..f], goal.data[row * f ..][0..f]);
        @memcpy(staging[row_at + f ..][0..f], start.data[row * f ..][0..f]);
        @memcpy(staging[row_at + 2 * f ..][0..r], reference.data[row * r ..][0..r]);
        @memcpy(staging[row_at + 2 * f + r ..][0..a], labels.data[row * a ..][0..a]);
    }
    // Each row's window from a staged action, or from rest - the same on the graph's side below.
    const starting_actions: []f32 = staging[kit.start_actions_at..][0 .. rows * a];
    if (rollout_variant.starting_actions) {
        for (starting_actions) |*number| {
            number.* = 0.5 * random.floatNorm(f32);
        }
    }
    host.upload(.acts, staging);
    // The gradients filled with a number no gradient here is: the pass writes the policy's afresh, and nothing else.
    const untouched: f32 = 12345.0;
    const filled_gradients: []f32 = try owned.alloc(f32, kit.p_at + kit.policy_count);
    @memset(filled_gradients, untouched);
    host.upload(.grads, filled_gradients);
    kit.labelBackward(label_weight);
    const gradients: []f32 = try owned.dupe(f32, host.readLatest(.grads) orelse return error.NoReadback);

    // zimrnum: the same loss on the same numbers.
    var graph: Graph = .init(owned);
    const g: *Graph = &graph;
    var policy_vars: [7]Var = undefined;
    for (&policy_vars, policy) |*v, p| {
        v.* = try g.parameter(p);
    }
    const applied_block_var: Var = try g.parameter(applied_block_t);
    const ones_t: Tensor = try .alloc(owned, &.{ rows, 1 });
    @memset(ones_t.data, 1.0);
    const ones: Var = try g.constant(ones_t);
    const starting_t: Tensor = try .alloc(owned, &.{ rows, a });
    @memcpy(starting_t.data, starting_actions);
    const applied_before: Var = try g.constant(starting_t);
    const applied_input: ?latent.Learner.AppliedInput = if (rollout_variant.applied_block)
        .{ .weights = applied_block_var, .action = applied_before }
    else
        null;
    const state: Var = try g.constant(start);
    const raw: Var = try latent.Learner.policyOnGraph(g, policy_vars, state, try g.constant(goal), applied_input, ones);
    const chosen: Var = try g.scale(raw, scale);
    // The action filter on the graph: every number's share of the choice and the rest of the action given before.
    const filtering: bool = rollout_variant.offsets != 1.0 or rollout_variant.stiffness != 1.0;
    const shares_t: Tensor = try .alloc(owned, &.{ rows, a });
    const kept_t: Tensor = try .alloc(owned, &.{ rows, a });
    const offset_count: usize = a - rollout_variant.stiffness_count;
    for (0..rows) |row| {
        for (0..a) |number| {
            const share: f32 = if (number < offset_count) rollout_variant.offsets else rollout_variant.stiffness;
            shares_t.data[row * a + number] = share;
            kept_t.data[row * a + number] = 1.0 - share;
        }
    }
    const given: Var = if (filtering) blended: {
        const new_part: Var = try g.mul(chosen, try g.constant(shares_t));
        const kept_part: Var = try g.mul(applied_before, try g.constant(kept_t));
        break :blended try g.add(new_part, kept_part);
    } else chosen;
    const loss: Var = try g.mseLoss(given, try g.constant(labels));
    try g.backward(try g.scale(loss, label_weight));

    // Nothing before the policy's gradients was written.
    for (gradients[0..kit.p_at]) |gradient_before_the_policy| {
        try expectEqual(untouched, gradient_before_the_policy);
    }
    // The policy's, in the kit's packing order: goal block, state block, then the rest.
    var worst: f32 = 0.0;
    var largest: f32 = 0.0;
    var at: usize = kit.p_at;
    for ([_]usize{ 1, 0, 2, 3, 4, 5, 6 }) |i| {
        const cpu: Tensor = try g.gradOf(policy_vars[i]);
        for (cpu.data) |expected| {
            worst = @max(worst, gapInUnits(gradients[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    }
    // The applied action's block, last: its gradient where it is trained; where it is not, none written.
    const applied_block_size: usize = kit.actions * kit.policy_hidden;
    if (rollout_variant.applied_block) {
        const cpu_block: Tensor = try g.gradOf(applied_block_var);
        for (cpu_block.data) |expected| {
            worst = @max(worst, gapInUnits(gradients[at], expected, 1.0));
            largest = @max(largest, @abs(expected));
            at += 1;
        }
    } else {
        for (gradients[at..][0..applied_block_size]) |block_gradient| {
            try expectEqual(untouched, block_gradient);
        }
        at += applied_block_size;
    }
    try expect(at == kit.p_at + kit.policy_count);
    report.print("\n  label gradients vs zimrnum, {d} weights: worst difference {e} (largest {e})\n", .{
        kit.policy_count,
        worst,
        largest,
    });
    try expect(largest > 0);
    try expect(worst <= 1.0e-4 * largest);

    // THE LOSS FOR THE LOG, AND TRAINING: a first step's loss is the graph's, unweighted; sixty steps on the same
    // batch bring it down; and the world model's weights are as they were, to the bit.
    const no_moments: []f32 = try owned.alloc(f32, kit.p_at + kit.policy_count);
    @memset(no_moments, 0.0);
    host.upload(.adam_m, no_moments);
    host.upload(.adam_v, no_moments);
    const rate: f32 = 1.0e-2;
    const label_slot: u32 = kit.stats_at.? + kit_mod.DeviceStats.slot("policy_label_loss");
    kit.policyLabelTrainStep(rate, 1, label_weight);
    const first_loss: f32 = (host.readLatest(.params) orelse return error.NoReadback)[label_slot];
    const graph_loss: f32 = g.valueOf(loss).data[0];
    try expect(@abs(first_loss - graph_loss) <= 1.0e-4 * graph_loss);
    var update: u32 = 2;
    while (update <= 60) : (update += 1) {
        kit.policyLabelTrainStep(rate, update, label_weight);
    }
    const trained: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const last_loss: f32 = trained[label_slot];
    report.print("  label loss over 60 steps on one batch: {d:.4} -> {d:.4}\n", .{ first_loss, last_loss });
    try expect(isFinite(last_loss));
    try expect(last_loss < 0.5 * first_loss);
    try expectEqualSlices(f32, packed_world, trained[0..kit.param_count]);
}

test "robot_latent_kit: the labels' gradients match zimrnum, and steps on them move only the policy to its labels" {
    try expectLabelGradientsMatchZimrnum(.{});
}

test "robot_latent_kit: the labels' gradients through the action filter and the applied action match zimrnum" {
    // Offsets at 0.25, an action's last two numbers at 0.5, each row's window from a staged action the policy reads
    // through a random block: the raw output's share of the given action is its number's, and the block is trained.
    try expectLabelGradientsMatchZimrnum(.{
        .offsets = 0.25,
        .stiffness = 0.5,
        .stiffness_count = 2,
        .starting_actions = true,
        .applied_block = true,
    });
}

test "robot_latent_kit: Adam moves only the policy's weights, and takes zimrnum's step" {
    // The policy's weights against zimrnum's `adamStep` on identical gradients, three steps (moments
    // and bias corrections at t = 1, 2, 3). And the world model's weights and optimiser state must not
    // move by a bit - its gradient region is filled with NON-zero numbers, so a step that strayed out
    // of the policy's region would change them.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 16;
    const hp: u32 = 16;
    var rng: Random.DefaultPrng = .init(71);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    const policy_shapes = [7][2]usize{
        .{ f, hp }, .{ f, hp }, .{ 1, hp }, // first layer: state, goal, bias
        .{ hp, hp }, .{ 1, hp }, .{ hp, a }, .{ 1, a }, // second layer, and the raw action
    };
    var policy: [7]Tensor = undefined;
    var grads: [7]Tensor = undefined;
    for (&policy, &grads, policy_shapes) |*p, *g, shape| {
        p.* = try Tensor.alloc(owned, &shape);
        g.* = try Tensor.alloc(owned, &shape);
        for (p.data, g.data) |*w, *d| {
            w.* = 0.1 * random.floatNorm(f32);
            d.* = random.floatNorm(f32);
        }
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 2, 2, f, hp);
    const total: u32 = kit.param_count + kit.policy_count;
    host.element_count = total;
    const buffer: []f32 = try owned.alloc(f32, total);
    kit.packWeights(world, buffer[0..kit.param_count]);
    kit.packPolicy(policy, buffer[kit.p_at..]);
    host.upload(.params, buffer);
    const world_before: []f32 = try owned.dupe(f32, buffer[0..kit.param_count]);
    // Gradients: non-zero in the world model's region too, as bait; the policy's in its own order.
    for (buffer[0..kit.param_count]) |*d| {
        d.* = random.floatNorm(f32);
    }
    kit.packPolicy(grads, buffer[kit.p_at..]);
    host.upload(.grads, buffer);
    @memset(buffer, 0.0);
    host.upload(.adam_m, buffer);
    host.upload(.adam_v, buffer);

    var moments: [7]Tensor = undefined;
    var velocities: [7]Tensor = undefined;
    for (&moments, &velocities, policy) |*m, *v, p| {
        m.* = try Tensor.alloc(owned, p.shape[0..p.rank]);
        v.* = try Tensor.alloc(owned, p.shape[0..p.rank]);
        @memset(m.data, 0.0);
        @memset(v.data, 0.0);
    }
    for (1..4) |t| {
        kit.adamPolicy(1.0e-3, @intCast(t), 1.0);
        for (policy, grads, moments, velocities) |p, g, m, v| {
            try zn.adamStep(f32, p, p, g, m, v, .{ .rate = 1.0e-3 }, t);
        }
    }
    const after: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    try expect(eql(f32, world_before, after[0..kit.param_count]));
    const first_moment: []const f32 = host.readLatest(.adam_m) orelse return error.NoReadback;
    const second_moment: []const f32 = host.readLatest(.adam_v) orelse return error.NoReadback;
    for (first_moment[0..kit.param_count], second_moment[0..kit.param_count]) |m, v| {
        try expect(m == 0.0 and v == 0.0);
    }
    const expected: []f32 = try owned.alloc(f32, kit.policy_count);
    kit.packPolicy(policy, expected);
    var worst: f32 = 0.0;
    for (expected, after[kit.p_at..][0..kit.policy_count]) |cpu, gpu| {
        worst = @max(worst, gapInUnits(cpu, gpu, 1.0));
    }
    report.print("\n  policy Adam vs zimrnum, 3 steps, {d} weights: worst {e}; world model untouched\n", .{
        kit.policy_count,
        worst,
    });
    try expect(worst <= 1.0e-6);
}

/// The kit's noise, as a function the CPU learner can be handed: step seeds from the update, exactly
/// as the kit's `policyStep` mixes them.
fn hashedNoise(update: u32, step: u32, row: u32, action: u32) f32 {
    return zn_mlp.latNoise(zn_mlp.latStepSeed(update, step), row, action);
}

test "robot_latent_kit: the policy trained on gathered windows follows the CPU learner step for step" {
    // The whole resident policy update - gather, rollout with the policy acting, backward through the
    // fixed world model, Adam on the policy alone - against the CPU learner's own `trainPolicyOn`: the
    // same weights, normaliser and world model, the SAME windows and the SAME noise (the kit's hash,
    // handed to the learner), 30 updates, compared by the loss each sees before updating. The world
    // model is not trained here, so a mismatch in the policy cannot hide behind the world model's.
    const options = @import("build_options");
    const slow: bool = comptime @hasDecl(options, "slow_tests") and options.slow_tests;
    if (!slow) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const f: u32 = setup.features;
    const a: u32 = setup.actions;
    const rows: u32 = 8;
    const steps: u32 = 8;
    const h: u32 = 32;
    const hp: u32 = 32;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, setup.references, a, h, rows, steps, f, hp);
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    host.element_count = @max(resident.end, @max(kit.dtotal, kit.param_count + kit.policy_count));
    _ = try resident.uploadTables(fleet);
    for (0..60) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    const learner: *latent.Learner = try .init(gpa, fleet, .{
        .hidden = hp,
        .window = steps,
        .batch = rows,
        .noise = hashedNoise,
        .world = .{ .hidden = h, .steps = steps, .batch = rows },
    });
    defer learner.deinit();
    kit.sigma = learner.options.sigma;
    kit.w_action = learner.options.w_action;
    resident.uploadNormalizer(learner.world.norm);
    const weights: []f32 = try gpa.alloc(f32, kit.param_count + kit.policy_count);
    defer gpa.free(weights);
    kit.packWeights(learner.world.params, weights[0..kit.param_count]);
    kit.packPolicy(learner.params, weights[kit.p_at..]);
    host.upload(.params, weights);
    @memset(weights, 0.0);
    host.upload(.adam_m, weights);
    host.upload(.adam_v, weights);

    var rng: Random.DefaultPrng = .init(29);
    var windows: [rows]track.Replay.Window = undefined;
    var starts: [rows]Start = undefined;
    var worst: f32 = 0.0;
    var first: f32 = 0.0;
    var last: f32 = 0.0;
    for (1..31) |t| {
        for (&windows, &starts) |*window, *start| {
            window.* = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
            start.* = .{ .env = @intCast(window.env), .index = window.first };
        }
        // The kit's noise seed is the learner's update count before this update.
        kit.seed = learner.updates;
        const cpu: f32 = try learner.trainPolicyOn(&windows);
        resident.stageStarts(&starts, 0, steps);
        resident.gather(kit, 0);
        kit.forward();
        // The loss the kit is about to descend, as the learner defines it: distance from the goal,
        // plus the price times the mean squared raw action - both means over every step.
        const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
        const tracked: []const f32 = acts[kit.z_at..][0 .. steps * rows * f];
        const goals: []const f32 = acts[kit.g_at..][0 .. steps * rows * f];
        var tracking: f64 = 0.0;
        for (tracked, goals) |z, g| {
            tracking += @as(f64, z - g) * (z - g);
        }
        var price: f64 = 0.0;
        for (acts[kit.raw_at..][0 .. steps * rows * a]) |x| {
            price += @as(f64, x) * x;
        }
        const tracking_mean: f64 = tracking / _f32(steps * rows * f);
        const gpu_loss: f64 = tracking_mean + learner.options.w_action * price / _f32(steps * rows * a);
        const gpu: f32 = @floatCast(gpu_loss);
        kit.policyBackward();
        kit.adamPolicy(learner.options.rate, @intCast(t), _f32(steps));
        worst = @max(worst, gapInUnits(gpu, cpu, cpu));
        if (t == 1) {
            first = cpu;
        }
        last = cpu;
    }
    report.print("\n  policy on gathered windows, 30 updates: CPU loss {d:.4} -> {d:.4}, " ++
        "worst relative gap to the kit {e}\n", .{
        first,
        last,
        worst,
    });
    try expect(worst < 1.0e-3);
}

test "robot_latent_kit: two updates in one frame keep their own windows" {
    // What the start slots are for. In a frame every upload lands before any of the frame's work runs,
    // so two updates staging their windows to the same place would both gather the second one's. Staged
    // to their own slots - both uploads first, as a frame would - each gather finds its own.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 4;
    const steps: u32 = 4;
    const f: u32 = setup.features;
    const kit: LatentKit(zn_mlp) =
        try .init(&host, f, setup.references, setup.actions, 16, rows, steps, 0, 0);
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    host.element_count = resident.end;
    _ = try resident.uploadTables(fleet);
    for (0..40) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    const mean: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(mean);
    const spread: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(spread);
    @memset(mean, 0.0);
    @memset(spread, 1.0);
    resident.uploadNormalizer(.{ .mean = mean, .spread = spread });
    var rng: Random.DefaultPrng = .init(4);
    var first_batch: [rows]Start = undefined;
    var second_batch: [rows]Start = undefined;
    for (&first_batch, &second_batch) |*a, *b| {
        const one: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        const two: track.Replay.Window = fleet.replay.sampleWindow(rng.random(), steps) orelse return error.NoData;
        a.* = .{ .env = @intCast(one.env), .index = one.first };
        b.* = .{ .env = @intCast(two.env), .index = two.first };
    }
    // Both updates' starts staged first - a frame's uploads all land before its work.
    resident.stageStarts(&first_batch, 0, steps);
    resident.stageStarts(&second_batch, 1, steps);

    var state: track.State = try .init(gpa, fleet.m.body_count);
    defer state.deinit(gpa);
    var data: rbt.Data = try .init(gpa, fleet.m);
    defer data.deinit();
    const expected: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(expected);
    for ([_]u32{ 0, 1 }, [_][]const Start{ &first_batch, &second_batch }) |slot, batch| {
        resident.gather(kit, slot);
        const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
        for (batch, 0..) |start, row| {
            fleet.stateAt(start.env, start.index, &data, &state);
            track.local(state, fleet.root, expected);
            const staged: []const f32 = acts[kit.blockX(0) + row * kit.width ..][0..f];
            try expect(eql(f32, expected, staged));
        }
    }
}

/// The flow tests' small rollout: 8 features, 4 references, 3 actions, 2 rows, 3 steps, the goals in front; a world
/// model and a policy (8 hidden units) of random weights; and a flow actor (8 hidden units, 4 Euler steps) correcting
/// the policy in `synergy_count` synergies - fitted to random actions - from a noise of `noise_scale`. The host's copy
/// of every parameter and of the rollout's inputs is kept, so a test can upload them again and run the same rollout
/// another way. The kit's `flow_actor` is left unset: each test chooses whether the flow acts.
const FlowRollout = struct {
    const features: u32 = 8;
    const references: u32 = 4;
    const actions: u32 = 3;
    const hidden: u32 = 8;
    const policy_hidden: u32 = 8;
    const rows: u32 = 2;
    const steps: u32 = 3;

    kit: LatentKit(zn_mlp),
    actor: kit_mod.FlowActor(zn_mlp),
    flow: zrl.FlowPolicy(f32),
    /// The host's copy of every parameter - the world model's, the policy's, the flow's, the synergies - and of the
    /// rollout's inputs: every row's goal and reference, block 0's state, the goal blocks.
    params: []f32,
    zero_moments: []f32,
    staging: []f32,

    fn init(
        owned: Allocator,
        host: *compute_host.Compute(zn_mlp),
        seed: u64,
        synergy_count: u32,
        noise_scale: f32,
        flow_at_rest: bool,
        distillation_rows: u32,
        fpo_settings: kit_mod.FlowActor(zn_mlp).FpoSettings,
    ) !FlowRollout {
        var generator: Random.DefaultPrng = .init(seed);
        const random: Random = generator.random();
        const f: u32 = features;
        const world: [8]Tensor = try randomParams(owned, random, f, references, actions, hidden);
        var kit: LatentKit(zn_mlp) = try .init(host, f, references, actions, hidden, rows, steps, f, policy_hidden);
        kit.sigma = 0.3;
        kit.seed = 9;
        const flow_options: zrl.FlowPolicy(f32).Options = .{
            .euler_steps = 4,
            .noise_scale = noise_scale,
            .starts_at_zero_velocity = flow_at_rest,
        };
        const flow_hidden: []const usize = &.{8};
        const flow: zrl.FlowPolicy(f32) =
            try .init(owned, zn.Rng.init(@intCast(seed + 1)), 2 * f, synergy_count, flow_hidden, flow_options);
        var layout: kit_mlp.KitLayout = .{
            .acts_floats = kit.total,
            .params_floats = kit.p_at + kit.policy_count,
            .dacts_floats = kit.dtotal,
        };
        const actor: kit_mod.FlowActor(zn_mlp) = try .init(
            owned,
            &layout,
            flow.velocity,
            .{ .goal_width = f, .state_width = f },
            actions,
            synergy_count,
            noise_scale,
            rows,
            steps,
            .{ .euler_steps = 4 },
            .{},
            distillation_rows,
            1,
            fpo_settings,
        );
        // A stats block after everything, as a learner keeps one (`kit_mod.DeviceStats`).
        kit.stats_at = layout.reserveParams(kit_mod.DeviceStats.reserved_floats);
        layout.requireFitsKit(zn_mlp);
        host.element_count = layout.largestBuffer();
        // Every parameter: the world model's, the policy's (random, scaled to its widths), the flow's, the synergies
        // (fitted to twenty random actions).
        const params: []f32 = try owned.alloc(f32, layout.params_floats);
        @memset(params, 0);
        kit.packWeights(world, params[0..kit.param_count]);
        for (params[kit.p_at..][0..kit.policy_count]) |*weight| {
            weight.* = 0.3 * random.floatNorm(f32);
        }
        actor.flow.network.writeParams(flow.velocity, params);
        var fitted_actions: [20 * actions]f32 = undefined;
        for (&fitted_actions) |*value| {
            value.* = random.floatNorm(f32);
        }
        const fitted: Tensor = try .fromSlice(&fitted_actions, &.{ 20, actions });
        const synergies: zrl.ActionSynergies(f32) = try .fit(owned, fitted, synergy_count);
        const synergies_at: u32 = actor.correction.synergies_at;
        @memcpy(params[synergies_at..][0 .. synergy_count * actions], synergies.directions.data);
        const zero_moments: []f32 = try owned.alloc(f32, layout.params_floats);
        @memset(zero_moments, 0);
        // The rollout's inputs.
        const staging: []f32 = try owned.alloc(f32, layout.acts_floats);
        @memset(staging, 0.0);
        for (0..steps + 1) |step| {
            const base: usize = kit.blockX(@intCast(step));
            for (0..rows) |row| {
                for (0..f + f + references) |c| {
                    const state_column: bool = c >= f and c < 2 * f;
                    if (step == 0 or !state_column) {
                        staging[base + row * kit.width + c] = random.floatNorm(f32);
                    }
                }
            }
            if (step > 0) {
                for (staging[kit.blockG(@intCast(step))..][0 .. rows * f]) |*goal_value| {
                    goal_value.* = random.floatNorm(f32);
                }
            }
        }
        const rollout: FlowRollout = .{
            .kit = kit,
            .actor = actor,
            .flow = flow,
            .params = params,
            .zero_moments = zero_moments,
            .staging = staging,
        };
        return rollout;
    }

    /// Every parameter, zero moments and the rollout's inputs onto `host` - the same start for every run.
    fn upload(rollout: FlowRollout, host: *compute_host.Compute(zn_mlp)) void {
        host.upload(.params, rollout.params);
        host.upload(.adam_m, rollout.zero_moments);
        host.upload(.adam_v, rollout.zero_moments);
        host.upload(.acts, rollout.staging);
    }

    /// Step k's action columns of every row, from `acts`.
    fn stepActions(
        rollout: FlowRollout,
        acts: []const f32,
        k: u32,
        row: usize,
    ) []const f32 {
        const kit: LatentKit(zn_mlp) = rollout.kit;
        const action_column: usize = kit.lead + kit.features + kit.references;
        return acts[kit.blockX(k) + row * kit.width + action_column ..][0..actions];
    }
};

test "robot_latent_kit: a flow corrects the policy - at rest it adds nothing, moving it adds its decoded choice" {
    // The flow tests' rollout (`FlowRollout`), its policy random, its flow correcting it in two synergies of the three
    // actions. A flow at rest with no noise adds nothing: every action and every rolled state is the policy's alone. A
    // flow that moves, from a noise of 0.3, adds at the first step exactly its coefficients decoded through the
    // synergies, B^T c - and those coefficients are zimrrl's sampler's for that step's condition and noise.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var rollout: FlowRollout = try .init(owned, &host, 61, 2, 0, true, 0, .{});
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    // 1. The policy alone.
    rollout.upload(&host);
    kit.forward();
    const acts_alone: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const policy_alone: []const f32 = try owned.dupe(f32, acts_alone[0..kit.total]);
    // 2. A flow at rest, no noise: nothing added.
    kit.flow_actor = rollout.actor;
    rollout.upload(&host);
    kit.forward();
    const acts_at_rest: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..FlowRollout.steps) |step| {
        for (0..FlowRollout.rows) |row| {
            const k: u32 = @intCast(step);
            const action_alone: []const f32 = rollout.stepActions(policy_alone, k, row);
            try expectEqualSlices(f32, action_alone, rollout.stepActions(acts_at_rest, k, row));
        }
        const state_start: usize = kit.blockZ(@intCast(step + 1));
        const states_alone: []const f32 = policy_alone[state_start..][0 .. FlowRollout.rows * FlowRollout.features];
        const states_at_rest: []const f32 = acts_at_rest[state_start..][0 .. FlowRollout.rows * FlowRollout.features];
        try expectEqualSlices(f32, states_alone, states_at_rest);
    }
    // 3. A moving flow, a noise of 0.3: at the first step, the policy's action plus B^T c.
    const noise_scale: f32 = 0.3;
    const moving_options: zrl.FlowPolicy(f32).Options = .{
        .euler_steps = 4,
        .noise_scale = noise_scale,
        .starts_at_zero_velocity = false,
    };
    const condition_width: usize = 2 * FlowRollout.features;
    const moving: zrl.FlowPolicy(f32) = try .init(owned, zn.Rng.init(77), condition_width, 2, &.{8}, moving_options);
    rollout.actor.flow.network.writeParams(moving.velocity, rollout.params);
    kit.flow_actor.?.correction.noise_scale = noise_scale;
    rollout.upload(&host);
    kit.forward();
    const acts_moving: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    // The flow's noise at step 0: its own stream (`LatentKit.flowNoiseSeed`).
    const flow_stream_seed: u32 = zn_mlp.latStepSeed(kit.seed, FlowRollout.steps + 3);
    const step_seed: u32 = zn_mlp.latStepSeed(flow_stream_seed, 0);
    var graph: zn.Graph(f32) = .init(owned);
    const parameters: []const zn.Var = try moving.velocity.bind(&graph, .frozen, owned);
    const conditions: zn.Tensor(f32) = try .alloc(owned, &.{ FlowRollout.rows, condition_width });
    const noise: zn.Tensor(f32) = try .alloc(owned, &.{ FlowRollout.rows, 2 });
    for (0..FlowRollout.rows) |row| {
        const wide_row: []const f32 = acts_moving[kit.blockX(0) + row * kit.width ..][0..condition_width];
        @memcpy(conditions.data[row * condition_width ..][0..condition_width], wide_row);
        for (0..2) |synergy| {
            noise.data[row * 2 + synergy] = noise_scale * zn_mlp.latNoise(step_seed, @intCast(row), @intCast(synergy));
        }
    }
    const sampled: zn.Var = try moving.sample(owned, &graph, parameters, conditions, noise);
    const coefficients: []const f32 = graph.valueOf(sampled).data;
    const synergies_at: u32 = rollout.actor.correction.synergies_at;
    const synergies: []const f32 = rollout.params[synergies_at..][0 .. 2 * FlowRollout.actions];
    for (0..FlowRollout.rows) |row| {
        const with_flow: []const f32 = rollout.stepActions(acts_moving, 0, row);
        const without_flow: []const f32 = rollout.stepActions(policy_alone, 0, row);
        for (0..FlowRollout.actions) |action| {
            var decoded: f32 = 0;
            for (0..2) |synergy| {
                decoded += coefficients[row * 2 + synergy] * synergies[synergy * FlowRollout.actions + action];
            }
            try expectApproxEqAbs(decoded, with_flow[action] - without_flow[action], 1e-5);
        }
    }
}

test "robot_latent_kit: the flow takes the policy's gradient projected onto its synergies, and the policy its own" {
    // The flow tests' rollout, its flow at rest with no noise - so it rolls exactly as the policy alone. The backward
    // then gives the policy the very weight gradients it gets alone, and keeps, for the flow, step 0's raw-action
    // gradient projected onto the synergies, B g. One train step - the flow given a noise of its own - then moves both
    // the policy's weights and the flow's.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var rollout: FlowRollout = try .init(owned, &host, 71, 2, 0, true, 0, .{});
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    const action_count: usize = FlowRollout.actions;
    const rows: usize = FlowRollout.rows;
    // 1. The policy alone: its weight gradients, and step 0's raw-action gradient.
    rollout.upload(&host);
    kit.forward();
    kit.policyBackward();
    const grads_alone: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    const policy_gradients_alone: []const f32 = try owned.dupe(f32, grads_alone[kit.p_at..][0..kit.policy_count]);
    const dacts_alone: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const raw_gradient: []const f32 = try owned.dupe(f32, dacts_alone[kit.draw_at..][0 .. rows * action_count]);
    // 2. With the flow at rest: the same policy gradients; the flow's share projected.
    kit.flow_actor = rollout.actor;
    rollout.upload(&host);
    kit.forward();
    kit.policyBackward();
    const grads_with_flow: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
    try expectEqualSlices(f32, policy_gradients_alone, grads_with_flow[kit.p_at..][0..kit.policy_count]);
    const acts_with_flow: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const trainer: kit_mlp.KitFlow(zn_mlp).Trainer = rollout.actor.learning.?.trainer;
    const kept: []const f32 = acts_with_flow[trainer.cost_gradients_at..][0 .. rows * 2];
    const synergies_at: u32 = rollout.actor.correction.synergies_at;
    const synergies: []const f32 = rollout.params[synergies_at..][0 .. 2 * action_count];
    for (0..rows) |row| {
        for (0..2) |synergy| {
            var projected: f32 = 0;
            for (0..action_count) |action| {
                projected += synergies[synergy * action_count + action] * raw_gradient[row * action_count + action];
            }
            try expectApproxEqAbs(projected, kept[row * 2 + synergy], 1e-6);
        }
    }
    // 3. One train step: both the policy and the flow move, finite. With a noise of its own - FlowDPG's step floor
    // is the noise's length, so a flow at rest with none would have nothing to step by.
    kit.flow_actor.?.correction.noise_scale = 0.3;
    rollout.upload(&host);
    kit.policyTrainStep(3e-4, 1);
    const params_after: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const network = rollout.actor.flow.network;
    var policy_moved: usize = 0;
    var flow_moved: usize = 0;
    const policy_before: []const f32 = rollout.params[kit.p_at..][0..kit.policy_count];
    for (policy_before, params_after[kit.p_at..][0..kit.policy_count]) |before, after| {
        try expect(after == after and @abs(after) < 1e6);
        policy_moved += @intFromBool(before != after);
    }
    const flow_before: []const f32 = rollout.params[network.paramsStart()..network.paramsEnd()];
    for (flow_before, params_after[network.paramsStart()..network.paramsEnd()]) |before, after| {
        try expect(after == after and @abs(after) < 1e6);
        flow_moved += @intFromBool(before != after);
    }
    try expect(policy_moved > 0 and flow_moved > 0);
    // 4. FlowDPG off, and no other teacher with examples: the rollout is the policy's own - the flow's noise, which
    //    moved every action above, adds nothing to it - and one train step moves the policy alone, the flow's weights
    //    as they were.
    kit.flow_actor.?.learning.?.teacher.flow_dpg = false;
    rollout.upload(&host);
    kit.forward();
    const acts_without_dpg: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const rolled_without_dpg: []const f32 = try owned.dupe(f32, acts_without_dpg[0..kit.total]);
    const flow_actor_kept: kit_mod.FlowActor(zn_mlp) = kit.flow_actor.?;
    kit.flow_actor = null;
    rollout.upload(&host);
    kit.forward();
    const acts_policy_alone: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..FlowRollout.steps) |step| {
        const k: u32 = @intCast(step);
        for (0..FlowRollout.rows) |row| {
            const alone: []const f32 = rollout.stepActions(acts_policy_alone, k, row);
            try expectEqualSlices(f32, alone, rollout.stepActions(rolled_without_dpg, k, row));
        }
    }
    kit.flow_actor = flow_actor_kept;
    rollout.upload(&host);
    kit.policyTrainStep(3e-4, 1);
    const params_without_dpg: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    var policy_moved_alone: usize = 0;
    for (policy_before, params_without_dpg[kit.p_at..][0..kit.policy_count]) |before, after| {
        policy_moved_alone += @intFromBool(before != after);
    }
    const flow_kept: []const f32 = params_without_dpg[network.paramsStart()..network.paramsEnd()];
    try expect(policy_moved_alone > 0);
    try expectEqualSlices(f32, flow_before, flow_kept);
}

test "robot_latent_kit: a whole plan's action kept as the raw choice the action filter would have made it" {
    // Two acting rows of five actions - three offsets, two stiffnesses - at a stride of 8, a condition of 4: each a
    // follower of a whole-action plan, the plan's action the one given. Its example's choice is the raw action whose
    // filtered value it is, the filter undone at its kind's share and the scale - so filtering the kept choice gives
    // the plan's action back; its condition and applied action are copied as they are.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 2;
    const count: u32 = 5;
    const stride: u32 = 8;
    const condition_width: u32 = 4;
    const inputs_at: u32 = 0;
    const applied_at: u32 = 16;
    const given_at: u32 = 32;
    const table_at: u32 = 48;
    const ring_at: u32 = 52;
    const example_width: u32 = condition_width + 2 * count;
    const total: u32 = ring_at + rows * example_width;
    host.element_count = total;
    var acts: [total]f32 = @splat(0);
    for (0..rows) |row| {
        for (0..condition_width) |column| {
            acts[inputs_at + row * stride + column] = 0.1 * _f32(row * 7 + column) - 0.2;
        }
        for (0..count) |number| {
            const position: f32 = @floatFromInt(row * count + number);
            acts[applied_at + row * stride + number] = 0.05 * position + 0.2;
            acts[given_at + row * stride + number] = 0.3 - 0.07 * position;
        }
    }
    // Row 0 into slot 1, row 1 into slot 0.
    acts[table_at + 0] = 0;
    acts[table_at + 1] = 1;
    acts[table_at + 2] = 1;
    acts[table_at + 3] = 0;
    host.upload(.acts, &acts);
    const scale: f32 = 0.7;
    host.params = .{
        .rows = rows,
        .in_dim = condition_width,
        .count = count,
        .x_off = inputs_at,
        .stride = stride,
        .v_off = applied_at,
        .z_off = given_at,
        .destination_stride = stride,
        .y_off = ring_at,
        .t_off = table_at,
        .lat_scale = scale,
        .lat_filter = 0.25,
        .lat_stiffness_filter = 0.5,
        .lat_stiffness_count = 2,
    };
    host.run("gather_flow_examples_given", rows * example_width);
    const written: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    for (0..rows) |row| {
        const slot: usize = 1 - row;
        const example: []const f32 = written[ring_at + slot * example_width ..][0..example_width];
        const condition: []const f32 = acts[inputs_at + row * stride ..][0..condition_width];
        checks.holds(eql(f32, condition, example[0..condition_width]), "row {d}: its condition\n", .{row});
        const applied: []const f32 = acts[applied_at + row * stride ..][0..count];
        checks.holds(eql(f32, applied, example[condition_width..][0..count]), "row {d}: its applied action\n", .{row});
        for (0..count) |number| {
            const share: f32 = if (number < 3) 0.25 else 0.5;
            const choice: f32 = example[condition_width + count + number];
            const filtered_again: f32 = share * scale * choice + (1.0 - share) * applied[number];
            const given: f32 = acts[given_at + row * stride + number];
            checks.holds(@abs(filtered_again - given) <= 1e-6, "row {d} action {d}: {d} filtered, {d} given\n", .{
                row,
                number,
                filtered_again,
                given,
            });
        }
    }
    try checks.finish();
}

test "robot_latent_kit: the policy learns the flow's main mode - the base's answer plus the flow from noise's centre" {
    // The flow tests' rollout, its flow moving (a random velocity network), the base the policy itself. One mode step
    // on the rollout's first rows: its targets are each row's raw action plus the flow's sample from the centre of its
    // noise, decoded - zimrrl's sampler from a noise of zeros - and the policy's weights move; the flow, with no plans
    // to learn, keeps its own.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var rollout: FlowRollout = try .init(owned, &host, 83, 2, 0, true, 0, .{});
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    kit.flow_actor = rollout.actor;
    const moving_options: zrl.FlowPolicy(f32).Options = .{
        .euler_steps = 4,
        .noise_scale = 0.3,
        .starts_at_zero_velocity = false,
    };
    const condition_width: usize = 2 * FlowRollout.features;
    const moving: zrl.FlowPolicy(f32) = try .init(owned, zn.Rng.init(91), condition_width, 2, &.{8}, moving_options);
    rollout.actor.flow.network.writeParams(moving.velocity, rollout.params);
    rollout.upload(&host);
    // The targets where nothing of this step reads: the world model's targets.
    const targets_at: u32 = kit.t_at;
    const base: LatentKit(zn_mlp) = kit.*;
    kit.policyModeTrainStep(base, targets_at, 3e-4, 1, 1.0);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const params_after: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    // The flow from the noise's centre, as zimrrl samples it.
    var graph: zn.Graph(f32) = .init(owned);
    const parameters: []const zn.Var = try moving.velocity.bind(&graph, .frozen, owned);
    const conditions: zn.Tensor(f32) = try .alloc(owned, &.{ FlowRollout.rows, condition_width });
    const noise: zn.Tensor(f32) = try .alloc(owned, &.{ FlowRollout.rows, 2 });
    @memset(noise.data, 0);
    for (0..FlowRollout.rows) |row| {
        const wide_row: []const f32 = acts[kit.blockX(0) + row * kit.width ..][0..condition_width];
        @memcpy(conditions.data[row * condition_width ..][0..condition_width], wide_row);
    }
    const sampled: zn.Var = try moving.sample(owned, &graph, parameters, conditions, noise);
    const coefficients: []const f32 = graph.valueOf(sampled).data;
    const synergies_at: u32 = rollout.actor.correction.synergies_at;
    const synergies: []const f32 = rollout.params[synergies_at..][0 .. 2 * FlowRollout.actions];
    var checks: report.Checks = .{};
    for (0..FlowRollout.rows) |row| {
        for (0..FlowRollout.actions) |action| {
            var decoded: f32 = 0;
            for (0..2) |synergy| {
                decoded += coefficients[row * 2 + synergy] * synergies[synergy * FlowRollout.actions + action];
            }
            // The base's answer: the policy's raw action at the first decision, its weights then the same.
            const answer: f32 = acts[kit.raw_at + row * FlowRollout.actions + action];
            const target: f32 = acts[targets_at + row * FlowRollout.actions + action];
            const gap: f32 = @abs(target - (answer + decoded));
            checks.holds(gap <= 1e-5, "row {d} action {d}: target {d}, answer {d} + mode {d}\n", .{
                row,
                action,
                target,
                answer,
                decoded,
            });
        }
    }
    const policy_before: []const f32 = rollout.params[kit.p_at..][0..kit.policy_count];
    const policy_now: []const f32 = params_after[kit.p_at..][0..kit.policy_count];
    checks.holds(!eql(f32, policy_before, policy_now), "the policy's weights moved\n", .{});
    const network = rollout.actor.flow.network;
    const flow_before: []const f32 = rollout.params[network.paramsStart()..network.paramsEnd()];
    const flow_now: []const f32 = params_after[network.paramsStart()..network.paramsEnd()];
    checks.holds(eql(f32, flow_before, flow_now), "the flow, with no plans, kept its weights\n", .{});
    try checks.finish();
}

test "robot_latent_kit: the action filter in the action kernels, offsets and stiffnesses each at their own share" {
    // Two rows of five numbers - three joints' offsets, then two limbs' stiffnesses - written by `lat_act` at shares
    // 0.25 and 0.5 from known previous actions, then carried back by `lat_act_bwd`: every number's action is its
    // share of the scaled raw output plus the rest of its previous action, and its raw output's gradient its share of
    // the scaled whole gradient (its own plus the kept share of the carry), the carry left holding that whole.
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const rows: u32 = 2;
    const count: u32 = 5;
    const raw_at: u32 = 0;
    const action_at: u32 = 16;
    const previous_at: u32 = 32;
    const carry_at: u32 = 48;
    const gradient_at: u32 = 64;
    const raw_gradient_at: u32 = 80;
    const total: u32 = 96;
    host.element_count = total;
    var acts: [total]f32 = @splat(0);
    var dacts: [total]f32 = @splat(0);
    for (0..rows * count) |index| {
        const position: f32 = @floatFromInt(index);
        acts[raw_at + index] = 0.1 * position - 0.3;
        acts[previous_at + index] = 0.05 * position + 0.2;
        dacts[gradient_at + index] = 0.03 * position - 0.1;
        dacts[carry_at + index] = 0.02 * position + 0.01;
    }
    host.upload(.acts, &acts);
    host.upload(.dacts, &dacts);
    const scale: f32 = 0.7;
    host.params = .{
        .rows = rows,
        .count = count,
        .stride = count,
        .x_off = raw_at,
        .y_off = action_at,
        .lat_scale = scale,
        .lat_filter = 0.25,
        .lat_stiffness_filter = 0.5,
        .lat_stiffness_count = 2,
        .lat_prev_action = previous_at,
        .lat_prev_action_stride = count,
    };
    host.run("lat_act", rows * count);
    const written: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows * count) |index| {
        const number: usize = index % count;
        const share: f32 = if (number < 3) 0.25 else 0.5;
        const chosen: f32 = scale * acts[raw_at + index];
        const expected: f32 = share * chosen + (1.0 - share) * acts[previous_at + index];
        try expectEqual(expected, written[action_at + index]);
    }
    // The backward: the smoothness's neighbours the raw output itself (no pull), no action price.
    host.params = .{
        .rows = rows,
        .count = count,
        .stride = count,
        .x_off = raw_at,
        .dx_off = gradient_at,
        .dy_off = raw_gradient_at,
        .lat_scale = scale,
        .lat_filter = 0.25,
        .lat_stiffness_filter = 0.5,
        .lat_stiffness_count = 2,
        .lat_prev = raw_at,
        .lat_next = raw_at,
        .lat_carry = carry_at,
    };
    host.run("lat_act_bwd", rows * count);
    const gradients: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    for (0..rows * count) |index| {
        const number: usize = index % count;
        const share: f32 = if (number < 3) 0.25 else 0.5;
        const whole: f32 = dacts[gradient_at + index] + (1.0 - share) * dacts[carry_at + index];
        try expectEqual(whole, gradients[carry_at + index]);
        const expected_raw_gradient: f32 = share * scale * whole;
        try expectEqual(expected_raw_gradient, gradients[raw_gradient_at + index]);
    }
}

/// ACTING ON THE TWIN - one decision for every world of the device's CPU twin, as the device acts on the GPU: the
/// twin writes each world's policy inputs and its action before as a tracker's (`robotgpu.policy_inputs_program`);
/// the kit's CPU pipe acts on them (the inputs and each world's previous action - its `policy_actions_before`, the
/// action given at the decision before as the policy reads one - uploaded into the acting rows, `actOnRows`, the raw
/// actions read back into the twin's choices); then the twin makes the choices the decision's actions
/// (`giveActions`: the exploration at `clock`, the action filter). The twin's own composition of the device's
/// acting, against which the device and the trainer are both checked.
fn actOnTwin(
    kit: LatentKit(zn_mlp),
    host: *compute_host.Compute(zn_mlp),
    acting: LatentKit(zn_mlp).PolicyRows,
    twin: robotgpu.CpuTwin,
    clock: robotgpu.DecisionClock,
) void {
    // The policy's inputs from the state as it is now (the program observes first).
    twin.runProgram(&robotgpu.policy_inputs_program);
    // The twin's world arrays, one block world after world, as the device lays them out.
    const world_f: []f32 = robotgpu.wholeArena(.world_f, &robotgpu.g.B);
    const arrays: robotgpu.WorldStateLayout = robotgpu.g.P.layout.world_f;
    const world_count: u32 = twin.counts.world_count;
    const input_numbers: u32 = world_count * acting.input_stride;
    const action_numbers: u32 = world_count * acting.raw_stride;
    const inputs: []const f32 = world_f[arrays.policy_inputs.at(0, 0)..][0..input_numbers];
    const given: []const f32 = world_f[arrays.policy_actions_before.at(0, 0)..][0..action_numbers];
    host.uploadAt(.acts, acting.inputs_at, inputs);
    host.uploadAt(.acts, acting.applied_at, given);
    kit.actOnRows(acting);
    // The CPU pipe's buffers are always readable; the raw actions go into the twin's choices.
    const kit_acts: []const f32 = host.readLatest(.acts) orelse unreachable;
    const raw: []const f32 = kit_acts[acting.raw_at..][0..action_numbers];
    const chosen: []f32 = world_f[arrays.chosen_actions.at(0, 0)..][0..action_numbers];
    @memcpy(chosen, raw);
    twin.giveActions(clock);
}

/// One dense layer on the CPU in `dense_fwd`'s order: each output its bias, then every input times its weight in
/// order, activated - the weights at `w` with their bias after them, `x.len x y.len`.
fn denseOnCpu(
    params: []const f32,
    w: u32,
    x: []const f32,
    y: []f32,
    act: u32,
) void {
    for (y, 0..) |*out, o| {
        var sum: f32 = params[w + x.len * y.len + o];
        for (x, 0..) |value, i| {
            sum += value * params[w + i * y.len + o];
        }
        out.* = zn_mlp.activate(sum, act);
    }
}

test "robot_latent_kit: the flow corrects rows of their own - each row's drifting noise, sample and correction" {
    // A kit with a small policy and a flow actor correcting its three actions in two synergies, acting on five rows
    // of its own whose inputs are 2 numbers wider than a row's [goal | state] and whose actions are one wider than the
    // policy's - the simulator's padding. Four decisions of the flow's correction (`correctOnRows`), each set against
    // the host: the drifting noise one decision on (rho kept + sqrt(1 - rho^2) fresh, the fresh `latNoise` of the
    // decision's seed), its sample from that start at the acting's scale times the flow's (`sampleHost`), the
    // coefficients decoded through the synergies; the padding number zero. The third decision is the policy alone
    // (a scale of 0): the flow starts from zero, and the noise is left where it was - the fourth goes on from the
    // second's.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 6;
    const r: u32 = 2;
    const a: u32 = 3;
    const h: u32 = 4;
    const policy_hidden: u32 = 5;
    const synergy_count: u32 = 2;
    const flow_noise_scale: f32 = 0.5;
    var rng: Random.DefaultPrng = .init(23);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 4, 1, f, policy_hidden);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = kit.total,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    const Flow: type = zrl.FlowPolicy(f32);
    const flow_options: Flow.Options = .{ .starts_at_zero_velocity = false, .noise_scale = flow_noise_scale };
    const flow: Flow = try .init(owned, zn.Rng.init(31), 2 * f, synergy_count, &.{8}, flow_options);
    const flow_actor: kit_mod.FlowActor(zn_mlp) = try .init(
        owned,
        &layout,
        flow.velocity,
        .{ .goal_width = f, .state_width = f },
        a,
        synergy_count,
        flow_noise_scale,
        kit.rows,
        1,
        .{ .euler_steps = 4 },
        .{},
        0,
        0,
        .{},
    );
    kit.flow_actor = flow_actor;
    const acting_rows: u32 = 5;
    const input_stride: u32 = 2 * f + 2;
    const raw_stride: u32 = a + 1;
    const acting: LatentKit(zn_mlp).PolicyRows = kit.reservePolicyRows(&layout, acting_rows, input_stride, raw_stride);
    const flow_rows: LatentKit(zn_mlp).FlowRows = try kit.reserveFlowRows(owned, &layout, acting);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    // The weights: the flow's own, its synergies random, the rest random too.
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    for (params) |*number| {
        number.* = random.float(f32) - 0.5;
    }
    const kit_flow: kit_mlp.KitFlow(zn_mlp) = flow_rows.actor.flow;
    kit_flow.network.writeParams(flow.velocity, params);
    host.upload(.params, params);
    // Each row's [goal | state], and its padding, which the flow must not read.
    const staging: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(staging, 0);
    const inputs: []f32 = staging[acting.inputs_at..][0 .. acting_rows * input_stride];
    for (inputs) |*number| {
        number.* = 2.0 * random.float(f32) - 1.0;
    }
    host.upload(.acts, staging);
    // The host's side: each row's kept noise, and the scratch of its sampler.
    const kept: []f32 = try owned.alloc(f32, acting_rows * synergy_count);
    @memset(kept, 0);
    const start: []f32 = try owned.alloc(f32, synergy_count);
    const coefficients: []f32 = try owned.alloc(f32, synergy_count);
    const input_scratch: []f32 = try owned.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try owned.alloc(f32, 2 * kit_flow.network.widestOutput());
    const velocity_scratch: []f32 = try owned.alloc(f32, synergy_count);
    const synergies_at: u32 = flow_rows.actor.correction.synergies_at;
    const correlation: f32 = 0.8;
    const fresh_share: f32 = @sqrt(1.0 - correlation * correlation);
    var checks: report.Checks = .{};
    var largest_gap: f32 = 0;
    const scales = [_]f32{ 1, 1, 0, 1 };
    for (scales, 0..) |scale, decision| {
        const noise: LatentKit(zn_mlp).FlowNoise = .{
            .seed = 101 + _u32(decision),
            .correlation = correlation,
            .scale = scale,
        };
        kit.correctOnRows(acting, flow_rows, noise);
        const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
        for (0..acting_rows) |row| {
            const row_kept: []f32 = kept[row * synergy_count ..][0..synergy_count];
            for (start, row_kept, 0..) |*start_value, *kept_value, synergy| {
                if (scale == 0) {
                    start_value.* = 0;
                    continue;
                }
                const fresh: f32 = zn_mlp.latNoise(noise.seed, @intCast(row), @intCast(synergy));
                kept_value.* = correlation * kept_value.* + fresh_share * fresh;
                start_value.* = scale * flow_noise_scale * kept_value.*;
            }
            const condition: []const f32 = inputs[row * input_stride ..][0 .. 2 * f];
            kit_flow.sampleHost(params, condition, start, input_scratch, layer_scratch, velocity_scratch, coefficients);
            const kit_row: []const f32 = acts[flow_rows.corrections_at + row * raw_stride ..][0..raw_stride];
            for (0..a) |action| {
                var correction: f32 = 0;
                for (coefficients, 0..) |coefficient, synergy| {
                    correction += coefficient * params[synergies_at + synergy * a + action];
                }
                const unit: f32 = 0x1p-23 * @max(1.0, @abs(correction));
                const gap: f32 = gapInUnits(kit_row[action], correction, unit);
                largest_gap = @max(largest_gap, gap);
            }
            checks.holds(kit_row[a] == 0, "decision {d}, row {d}: the padding number is {d}\n", .{
                decision,
                row,
                kit_row[a],
            });
        }
        // The kit's kept noise is the host's.
        const kit_kept: []const f32 = acts[flow_rows.noise_at..][0 .. acting_rows * synergy_count];
        for (kit_kept, kept) |kit_value, host_value| {
            const unit: f32 = 0x1p-23 * @max(1.0, @abs(host_value));
            largest_gap = @max(largest_gap, gapInUnits(kit_value, host_value, unit));
        }
    }
    checks.holds(largest_gap <= 64, "the corrections and the noise {d} epsilons from the host's\n", .{largest_gap});
    try checks.finish();
}

test "robot_latent_kit: the student acts alone on its lane - its whole action in the policy's place, no other row" {
    // A kit with a small policy and a student flow (whole actions, its condition [goal | state | applied]), acting on
    // five rows of its own whose inputs and actions are wider than a row's - the simulator's padding - the first
    // three of them its lane (`reserveStudentLane`). Four decisions of the student's lane (`studentLaneOnRows`), each
    // set against the host: on each lane row, the student's action sampled on the host (`sampleHost`) from the row's
    // goal, state and action applied before - the lane's own rows of it, a pose command, not the policy's rows of a
    // tracker's offsets - and from its drifting noise one decision on - less the policy's raw action there; zero on
    // the two other rows, and in every row's padding. The third decision is the policy alone (a scale of 0): the
    // student starts from zero, and the noise is left where it was.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 6;
    const r: u32 = 2;
    const a: u32 = 3;
    const h: u32 = 4;
    const policy_hidden: u32 = 5;
    const flow_noise_scale: f32 = 0.5;
    var rng: Random.DefaultPrng = .init(29);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 4, 1, f, policy_hidden);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = kit.total,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    // The student's condition: the goal, the state, the action applied before - its coefficients the actions.
    const condition_width: u32 = 2 * f + a;
    const Flow: type = zrl.FlowPolicy(f32);
    const flow_options: Flow.Options = .{ .starts_at_zero_velocity = false, .noise_scale = flow_noise_scale };
    const flow: Flow = try .init(owned, zn.Rng.init(37), condition_width, a, &.{8}, flow_options);
    const student: kit_mod.FlowActor(zn_mlp) = try .init(
        owned,
        &layout,
        flow.velocity,
        .{ .goal_width = f, .state_width = f, .applied_width = a },
        a,
        a,
        flow_noise_scale,
        kit.rows,
        1,
        .{ .euler_steps = 4 },
        .{ .student = true },
        0,
        0,
        .{},
    );
    try expect(student.rolloutPart() == .studies);
    kit.flow_actor = student;
    const acting_rows: u32 = 5;
    const lane_rows: u32 = 3;
    const input_stride: u32 = 2 * f + 2;
    const raw_stride: u32 = a + 1;
    const acting: LatentKit(zn_mlp).PolicyRows = kit.reservePolicyRows(&layout, acting_rows, input_stride, raw_stride);
    const lane: LatentKit(zn_mlp).StudentLane = try kit.reserveStudentLane(owned, &layout, acting, lane_rows);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    for (params) |*number| {
        number.* = random.float(f32) - 0.5;
    }
    const kit_flow: kit_mlp.KitFlow(zn_mlp) = lane.actor.flow;
    kit_flow.network.writeParams(flow.velocity, params);
    host.upload(.params, params);
    // Each row's [goal | state] and its padding, and the policy's raw action there. The action applied before, twice:
    // as the policy reads it - a tracker's offsets, the acting rows' own - and, on the lane's rows, as the student
    // reads it - a pose command, the lane's own rows. Different numbers, so each reader is seen to take its own.
    const staging: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(staging, 0);
    const inputs: []f32 = staging[acting.inputs_at..][0 .. acting_rows * input_stride];
    const policy_applied: []f32 = staging[acting.applied_at..][0 .. acting_rows * raw_stride];
    const applied: []f32 = staging[lane.applied_at..][0 .. lane_rows * raw_stride];
    const raw: []f32 = staging[acting.raw_at..][0 .. acting_rows * raw_stride];
    for (inputs) |*input| {
        input.* = 2.0 * random.float(f32) - 1.0;
    }
    for (policy_applied, raw) |*applied_number, *raw_number| {
        applied_number.* = random.float(f32) - 0.5;
        raw_number.* = random.float(f32) - 0.5;
    }
    for (applied) |*command_number| {
        command_number.* = random.float(f32) - 0.5;
    }
    host.upload(.acts, staging);
    const kept: []f32 = try owned.alloc(f32, lane_rows * a);
    @memset(kept, 0);
    const start: []f32 = try owned.alloc(f32, a);
    const action: []f32 = try owned.alloc(f32, a);
    const condition: []f32 = try owned.alloc(f32, condition_width);
    const input_scratch: []f32 = try owned.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try owned.alloc(f32, 2 * kit_flow.network.widestOutput());
    const velocity_scratch: []f32 = try owned.alloc(f32, a);
    const correlation: f32 = 0.8;
    const fresh_share: f32 = @sqrt(1.0 - correlation * correlation);
    var checks: report.Checks = .{};
    var largest_gap: f32 = 0;
    const scales = [_]f32{ 1, 1, 0, 1 };
    for (scales, 0..) |scale, decision| {
        const noise: LatentKit(zn_mlp).FlowNoise = .{
            .seed = 211 + _u32(decision),
            .correlation = correlation,
            .scale = scale,
        };
        kit.studentLaneOnRows(acting, lane, noise);
        const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
        for (0..acting_rows) |row| {
            const kit_row: []const f32 = acts[lane.corrections_at + row * raw_stride ..][0..raw_stride];
            checks.holds(kit_row[a] == 0, "decision {d}, row {d}: the padding number is {d}\n", .{
                decision,
                row,
                kit_row[a],
            });
            if (row >= lane_rows) {
                for (kit_row[0..a]) |number| {
                    checks.holds(number == 0, "decision {d}, row {d}: off the lane, a correction {d}\n", .{
                        decision,
                        row,
                        number,
                    });
                }
                continue;
            }
            const row_kept: []f32 = kept[row * a ..][0..a];
            for (start, row_kept, 0..) |*start_value, *kept_value, number| {
                if (scale == 0) {
                    start_value.* = 0;
                    continue;
                }
                const fresh: f32 = zn_mlp.latNoise(noise.seed, @intCast(row), @intCast(number));
                kept_value.* = correlation * kept_value.* + fresh_share * fresh;
                start_value.* = scale * flow_noise_scale * kept_value.*;
            }
            @memcpy(condition[0 .. 2 * f], inputs[row * input_stride ..][0 .. 2 * f]);
            @memcpy(condition[2 * f ..], applied[row * raw_stride ..][0..a]);
            kit_flow.sampleHost(params, condition, start, input_scratch, layer_scratch, velocity_scratch, action);
            for (0..a) |number| {
                const expected: f32 = action[number] - raw[row * raw_stride + number];
                const unit: f32 = 0x1p-23 * @max(1.0, @abs(expected));
                largest_gap = @max(largest_gap, gapInUnits(kit_row[number], expected, unit));
            }
        }
    }
    checks.holds(largest_gap <= 64, "the lane's corrections {d} epsilons from the host's\n", .{largest_gap});
    try checks.finish();
}

test "robot_latent_kit: the policy acts on rows of its own as a CPU forward pass in the kernel's order" {
    // A kit with a small policy, acting on five rows of its own (`reservePolicyRows`, `actOnRows`), random weights
    // and inputs: every raw action must be the CPU's three layers - bias first, the inputs in order, tanh, tanh,
    // linear - computed in `dense_fwd`'s own order, so the rows, strides and weight offsets are checked exactly.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 6;
    const r: u32 = 2;
    const a: u32 = 3;
    const h: u32 = 4;
    const policy_hidden: u32 = 5;
    var rng: Random.DefaultPrng = .init(17);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 4, 1, f, policy_hidden);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = kit.total,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    const acting_rows: u32 = 5;
    const acting: LatentKit(zn_mlp).PolicyRows = kit.reservePolicyRows(&layout, acting_rows, 2 * f, a);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    for (params) |*number| {
        number.* = random.float(f32) - 0.5;
    }
    host.upload(.params, params);
    const staging: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(staging, 0);
    const width: u32 = 2 * f;
    const inputs: []f32 = staging[acting.inputs_at..][0 .. acting_rows * width];
    for (inputs) |*number| {
        number.* = 2.0 * random.float(f32) - 1.0;
    }
    // Each row's action applied before its decision, which the policy's block (random, as every weight here) reads.
    const applied_actions: []f32 = staging[acting.applied_at..][0 .. acting_rows * a];
    for (applied_actions) |*number| {
        number.* = 2.0 * random.float(f32) - 1.0;
    }
    host.upload(.acts, staging);
    kit.actOnRows(acting);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const weights: LatentKit(zn_mlp).PolicyWeights = kit.policyWeights();
    const tanh: u32 = @backingInt(zn_mlp.Act.tanh);
    const linear: u32 = @backingInt(zn_mlp.Act.linear);
    const first_linear: []f32 = try owned.alloc(f32, policy_hidden);
    const hidden1: []f32 = try owned.alloc(f32, policy_hidden);
    const hidden2: []f32 = try owned.alloc(f32, policy_hidden);
    for (0..acting_rows) |row| {
        const x: []const f32 = inputs[row * width ..][0..width];
        const applied_row: []const f32 = applied_actions[row * a ..][0..a];
        // The first layer linear over the goal and the state, then the applied action's terms through the block,
        // in order, then the tanh - `applied_add_activate`'s order.
        denseOnCpu(params, weights.first, x, first_linear, linear);
        for (hidden1, first_linear, 0..) |*unit, linear_sum, o| {
            var sum: f32 = linear_sum;
            for (applied_row, 0..) |applied_number, i| {
                const weight: f32 = params[weights.applied + i * policy_hidden + o];
                sum += applied_number * weight;
            }
            unit.* = zn_mlp.activate(sum, tanh);
        }
        denseOnCpu(params, weights.second, hidden1, hidden2, tanh);
        for (0..a) |action| {
            const bias_at: usize = weights.third + policy_hidden * a + action;
            var sum: f32 = params[bias_at];
            for (hidden2, 0..) |value, i| {
                sum += value * params[weights.third + i * a + action];
            }
            const expected: f32 = zn_mlp.activate(sum, linear);
            try expectEqual(expected, acts[acting.raw_at + row * a + action]);
        }
    }
    // And the trainer's own CPU policy (`HostPolicy.policyRow`, on the same packed weights) - the same raw actions to
    // the bit, so a trainer on the CPU and a simulator acting through the kit choose the very same actions.
    var host_policy: track_resident.HostPolicy(zn_mlp) = .{
        .mirror = params[kit.p_at..][0..kit.policy_count],
        .hidden1 = try owned.alloc(f32, policy_hidden),
        .hidden2 = try owned.alloc(f32, policy_hidden),
        .goal = try owned.alloc(f32, f),
        .z = try owned.alloc(f32, f),
        .raw = try owned.alloc(f32, a),
    };
    for (0..acting_rows) |row| {
        const x: []const f32 = inputs[row * width ..][0..width];
        @memcpy(host_policy.goal, x[0..f]);
        @memcpy(host_policy.z, x[f..]);
        host_policy.applied = applied_actions[row * a ..][0..a];
        host_policy.policyRow();
        const kit_raw: []const f32 = acts[acting.raw_at + row * a ..][0..a];
        try expectEqualSlices(f32, kit_raw, host_policy.raw);
    }
}

test "robot_latent_kit: the tracking planner scores a plan as the CPU model rolls and charges it" {
    // `TrackingScorer` at the real sizes - 291 features, 70 references, 35 actions - 2 states x 3 candidates, 4
    // steps, its kit placed after a training kit whose weights it reads (uploaded once, through the training kit).
    // Every candidate's score must be minus the sum of its steps' costs, the CPU model rolling the same start through
    // its own step (`latent.stepWith`) with the same references and actions, each step charged the mean squared
    // distance from that step's goal (the barrier off, no critic: the scorer's tail adds nothing).
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 291;
    const r: u32 = 70;
    const a: u32 = 35;
    const h: u32 = 32;
    var rng: Random.DefaultPrng = .init(91);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    // A policy of zero weights - its raw action exactly 0 - corrected in the identity basis: each candidate's
    // correction is exactly its action, so the CPU model's rollout on the candidates is the reference.
    const training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 4, 8, f, 8);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const synergies_at: u32 = layout.reserveParams(a * a);
    const Scorer: type = kit_mod.TrackingScorer(zn_mlp);
    const states: u32 = 2;
    const candidates: u32 = 3;
    const horizon: u32 = 4;
    const scorer: Scorer = try .init(owned, &layout, training_kit, null, synergies_at, .{
        .states = states,
        .candidates = candidates,
        .horizon = horizon,
    });
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    @memset(params, 0);
    training_kit.packWeights(world, params[0..training_kit.param_count]);
    for (0..a) |action| {
        params[synergies_at + action * a + action] = 1;
    }
    host.upload(.params, params);
    // The plans: two start states, the references and goals of four steps, six candidates' actions.
    const rows: u32 = states * candidates;
    const start_states: []f32 = try owned.alloc(f32, states * f);
    const references: []f32 = try owned.alloc(f32, horizon * states * r);
    const goals: []f32 = try owned.alloc(f32, horizon * states * f);
    const actions: []f32 = try owned.alloc(f32, horizon * rows * a);
    for (start_states) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (references) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (goals) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (actions) |*value| {
        value.* = 0.5 * random.floatNorm(f32);
    }
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    scorer.writeInputs(host_acts, start_states, references, goals, actions);
    host.upload(.acts, host_acts);
    scorer.score(&host);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit_scores: []const f32 = acts[scorer.scores_at..][0..rows];
    // The CPU model, candidate by candidate.
    const z: []f32 = try owned.alloc(f32, f);
    const hidden1: []f32 = try owned.alloc(f32, h);
    const hidden2: []f32 = try owned.alloc(f32, h);
    var largest_relative_gap: f32 = 0;
    for (0..rows) |row| {
        const state: usize = row / candidates;
        @memcpy(z, start_states[state * f ..][0..f]);
        var plan_cost: f32 = 0;
        for (0..horizon) |step| {
            const reference: []const f32 = references[(step * states + state) * r ..][0..r];
            const action: []const f32 = actions[(step * rows + row) * a ..][0..a];
            latent.stepWith(world, hidden1, hidden2, z, reference, action);
            const goal: []const f32 = goals[(step * states + state) * f ..][0..f];
            var square_sum: f32 = 0;
            for (z, goal) |state_value, goal_value| {
                square_sum += (state_value - goal_value) * (state_value - goal_value);
            }
            plan_cost += square_sum / _f32(f);
        }
        const expected_score: f32 = -plan_cost;
        const relative_gap: f32 = @abs(kit_scores[row] - expected_score) / @max(@abs(expected_score), 1e-6);
        largest_relative_gap = @max(largest_relative_gap, relative_gap);
    }
    report.print("\n  tracking planner's scores vs the CPU model, 6 plans of 4 steps: largest relative gap {e}\n", .{
        largest_relative_gap,
    });
    try expect(largest_relative_gap <= 1e-5);
}

/// The cost the tracking planner charges, by the CPU model: `plan` [horizon][actions] rolled from `start` through the
/// model's own step, each step's mean squared distance from its goal summed.
fn cpuPlanCost(
    world: [8]Tensor,
    hidden1: []f32,
    hidden2: []f32,
    z: []f32,
    start: []const f32,
    references: []const f32,
    goals: []const f32,
    plan: []const f32,
    horizon: usize,
) f32 {
    const features: usize = start.len;
    const reference_width: usize = references.len / horizon;
    const action_width: usize = plan.len / horizon;
    @memcpy(z, start);
    var plan_cost: f32 = 0;
    for (0..horizon) |step| {
        const reference: []const f32 = references[step * reference_width ..][0..reference_width];
        const action: []const f32 = plan[step * action_width ..][0..action_width];
        latent.stepWith(world, hidden1, hidden2, z, reference, action);
        var square_sum: f32 = 0;
        for (z, goals[step * features ..][0..features]) |state_value, goal_value| {
            square_sum += (state_value - goal_value) * (state_value - goal_value);
        }
        plan_cost += square_sum / _f32(features);
    }
    return plan_cost;
}

test "robot_latent_kit: the tracking planner finds a plan whose cost is known to be zero" {
    // A known best plan: a hidden plan a* of 3 steps, and goals set to the states the CPU model reaches by it - so a*
    // costs exactly zero, and any plan reaching other states more. The planner, cold, 10 rounds of 256 candidates,
    // 32 elites: the plan it settles on (its Gaussian's mean after the last round) must cost a small share of what
    // doing nothing costs, and its first action must lie near a*'s - both measured by the CPU model.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 8;
    const r: u32 = 4;
    const a: u32 = 3;
    const h: u32 = 16;
    const horizon: u32 = 3;
    var rng: Random.DefaultPrng = .init(101);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 2, horizon, f, 8);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const Planner: type = kit_mod.TrackingPlanner(zn_mlp);
    const planner: Planner = try .init(owned, &layout, training_kit, null, null, .{
        .states = 1,
        .candidates = 256,
        .horizon = horizon,
    }, .{
        .policy_candidates = 0,
        .elites = 32,
        .temperature = 0.5,
        .min_spread = 0.05,
        .max_spread = 1.0,
        .rounds = 10,
    });
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    // The world model's weights; the policy's stay zero, so a candidate's correction is exactly its action.
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    @memset(params, 0);
    training_kit.packWeights(world, params[0..training_kit.param_count]);
    planner.writeOwnSynergies(params);
    host.upload(.params, params);
    // The hidden plan, the start, the references, and the goals the hidden plan reaches.
    const hidden_plan: []f32 = try owned.alloc(f32, horizon * a);
    for (hidden_plan) |*value| {
        value.* = random.float(f32) - 0.5;
    }
    const start: []f32 = try owned.alloc(f32, f);
    for (start) |*value| {
        value.* = random.floatNorm(f32);
    }
    const references: []f32 = try owned.alloc(f32, horizon * r);
    for (references) |*value| {
        value.* = random.floatNorm(f32);
    }
    const goals: []f32 = try owned.alloc(f32, horizon * f);
    const z: []f32 = try owned.alloc(f32, f);
    const hidden1: []f32 = try owned.alloc(f32, h);
    const hidden2: []f32 = try owned.alloc(f32, h);
    @memcpy(z, start);
    for (0..horizon) |step| {
        latent.stepWith(world, hidden1, hidden2, z, references[step * r ..][0..r], hidden_plan[step * a ..][0..a]);
        @memcpy(goals[step * f ..][0..f], z);
    }
    // The planner's inputs: the start, references and goals; the candidates' actions are the search's to write.
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const no_actions: []f32 = try owned.alloc(f32, horizon * planner.scorer.rowCount() * a);
    @memset(no_actions, 0);
    planner.scorer.writeInputs(host_acts, start, references, goals, no_actions);
    host.upload(.acts, host_acts);
    planner.decide(&host, 5, 1);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const settled_plan: []const f32 = acts[planner.mppi.mean_offset..][0 .. horizon * a];
    const doing_nothing: []f32 = try owned.alloc(f32, horizon * a);
    @memset(doing_nothing, 0);
    const settled_cost: f32 = cpuPlanCost(world, hidden1, hidden2, z, start, references, goals, settled_plan, horizon);
    const nothing_cost: f32 = cpuPlanCost(world, hidden1, hidden2, z, start, references, goals, doing_nothing, horizon);
    const hidden_cost: f32 = cpuPlanCost(world, hidden1, hidden2, z, start, references, goals, hidden_plan, horizon);
    var first_action_gap: f32 = 0;
    for (settled_plan[0..a], hidden_plan[0..a]) |settled, hidden| {
        first_action_gap = @max(first_action_gap, gapInUnits(settled, hidden, 1.0));
    }
    report.print("\n  tracking planner, a plan known to cost 0 ({e}): settled on {e}, doing nothing {e}; " ++
        "first action within {d:.3} of the hidden plan's\n", .{
        hidden_cost,
        settled_cost,
        nothing_cost,
        first_action_gap,
    });
    try expect(hidden_cost < 1e-10);
    try expect(settled_cost < 0.05 * nothing_cost);
    try expect(first_action_gap < 0.15);
}

test "robot_latent_kit: the tracking planner keeps the flow's own plan when it is the best there is" {
    // A flow whose first layer ignores its goal inputs, so its plan depends only on the start, the references and its
    // noise - correcting a policy of zero weights in synergies that are the actions themselves, so a plan's action is
    // exactly the flow's choice - and the goals set to the states its first plan reaches, computed on the host (the
    // flow's host sampler from the plan's own noise stream, the CPU model's step). That plan costs exactly zero. The
    // planner - 2 flow plans and 62 sampled candidates, 6 rounds - must keep it: its candidate holds the host's plan
    // (placed, never resampled), its score is the best of the last round and about zero, and it is the first elite.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 8;
    const r: u32 = 4;
    const a: u32 = 3;
    const h: u32 = 16;
    const horizon: u32 = 3;
    const plan_noise: f32 = 0.3;
    var rng: Random.DefaultPrng = .init(111);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const policy_hidden: u32 = 8;
    const training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 2, horizon, f, policy_hidden);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    // The flow, its first layer blind to the goal: the first `f` rows of its weights are zero.
    const Flow: type = zrl.FlowPolicy(f32);
    const hidden: []const usize = &.{8};
    const flow_options: Flow.Options = .{ .starts_at_zero_velocity = false, .noise_scale = plan_noise };
    const flow: Flow = try .init(owned, zn.Rng.init(29), 2 * f, a, hidden, flow_options);
    const flow_tensors: []const Tensor = (try flow.velocity.params(owned)).tensors;
    const first_hidden: usize = hidden[0];
    @memset(flow_tensors[0].data[0 .. f * first_hidden], 0);
    const KitFlow: type = kit_mlp.KitFlow(zn_mlp);
    const flow_condition: kit_mod.FlowActor(zn_mlp).Condition = .{ .goal_width = f, .state_width = f };
    const flow_actor: kit_mod.FlowActor(zn_mlp) =
        try .init(owned, &layout, flow.velocity, flow_condition, a, a, plan_noise, 2, horizon, .{}, .{}, 0, 0, .{});
    const kit_flow: KitFlow = flow_actor.flow;
    const Planner: type = kit_mod.TrackingPlanner(zn_mlp);
    const search_rounds: u32 = 6;
    const planner: Planner = try .init(owned, &layout, training_kit, null, flow_actor, .{
        .states = 1,
        .candidates = 64,
        .horizon = horizon,
    }, .{
        .policy_candidates = 2,
        .elites = 8,
        .temperature = 0.5,
        .min_spread = 0.05,
        .max_spread = 1.0,
        .rounds = search_rounds,
    });
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    @memset(params, 0);
    training_kit.packWeights(world, params[0..training_kit.param_count]);
    kit_flow.network.writeParams(flow.velocity, params);
    // The synergies: the actions themselves (the policy's weights stay zero).
    const synergies_at: u32 = flow_actor.correction.synergies_at;
    for (0..a) |synergy| {
        params[synergies_at + synergy * a + synergy] = 1;
    }
    host.upload(.params, params);
    // The flow's first plan on the host - plan row 0, its noise the plans' own stream (`LatentKit.flowNoiseSeed`,
    // under the plans' seed) - and the goals: where it leads.
    const decision_seed: u32 = 5;
    const plan_seed: u32 = zn_mlp.latStepSeed(decision_seed, search_rounds + 1);
    const flow_stream_seed: u32 = zn_mlp.latStepSeed(plan_seed, horizon + 3);
    const start: []f32 = try owned.alloc(f32, f);
    for (start) |*value| {
        value.* = random.floatNorm(f32);
    }
    const references: []f32 = try owned.alloc(f32, horizon * r);
    for (references) |*value| {
        value.* = random.floatNorm(f32);
    }
    const goals: []f32 = try owned.alloc(f32, horizon * f);
    const host_plan: []f32 = try owned.alloc(f32, horizon * a);
    const z: []f32 = try owned.alloc(f32, f);
    const hidden1: []f32 = try owned.alloc(f32, h);
    const hidden2: []f32 = try owned.alloc(f32, h);
    const condition: []f32 = try owned.alloc(f32, 2 * f);
    const step_noise: []f32 = try owned.alloc(f32, a);
    const input_scratch: []f32 = try owned.alloc(f32, kit_flow.wideRowWidth());
    const layer_scratch: []f32 = try owned.alloc(f32, 2 * kit_flow.network.widestOutput());
    const velocity_scratch: []f32 = try owned.alloc(f32, a);
    @memcpy(z, start);
    for (0..horizon) |step| {
        const step_seed: u32 = zn_mlp.latStepSeed(flow_stream_seed, @intCast(step));
        for (step_noise, 0..) |*noise_value, dimension| {
            noise_value.* = plan_noise * zn_mlp.latNoise(step_seed, 0, @intCast(dimension));
        }
        // The goal columns are ignored by this flow; the state is where the plan has reached.
        @memset(condition[0..f], 0);
        @memcpy(condition[f..], z);
        const step_action: []f32 = host_plan[step * a ..][0..a];
        kit_flow.sampleHost(params, condition, step_noise, input_scratch, layer_scratch, velocity_scratch, step_action);
        latent.stepWith(world, hidden1, hidden2, z, references[step * r ..][0..r], step_action);
        @memcpy(goals[step * f ..][0..f], z);
    }
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    try planner.writeInputs(owned, host_acts, start, references, goals);
    host.upload(.acts, host_acts);
    planner.decide(&host, decision_seed, 1);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    // The plan was placed - the first candidate holds it, step by step.
    const shape: bmpc_kit.SearchShape = planner.scorer.searchShape();
    for (0..horizon) |step| {
        const candidate_action: []const f32 = acts[shape.candidateActionAt(@intCast(step), 0)..][0..a];
        for (candidate_action, host_plan[step * a ..][0..a]) |kit_value, host_value| {
            try expectApproxEqAbs(host_value, kit_value, 1e-5);
        }
    }
    // It was kept: the best score of the last round, about zero - and the first elite.
    const scores: []const f32 = acts[shape.scores_at..][0..shape.candidates];
    for (scores) |score| {
        try expect(scores[0] >= score);
    }
    try expect(scores[0] > -1e-4);
    const first_elite: f32 = acts[planner.mppi.elites_offset];
    try expectEqual(@as(f32, 0), first_elite);
}

test "robot_latent_kit: the tracking planner gathers every candidate's inputs from the reference table" {
    // A planner of 2 states x 3 candidates over 3 steps, and a reference table of 6 rows written into acts with a
    // normaliser. State 0 starts at row 1, state 1 at row 4 - its rows run past its clip's last row, 5, and must hold
    // there. Every candidate row's start state, references, goals (in its goal columns and its goal blocks) must be
    // the host's, to the bit.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 5;
    const r: u32 = 3;
    const a: u32 = 2;
    const h: u32 = 8;
    const horizon: u32 = 3;
    const states: u32 = 2;
    const candidates: u32 = 3;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 2, horizon, f, 8);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const Planner: type = kit_mod.TrackingPlanner(zn_mlp);
    const planner: Planner = try .init(owned, &layout, training_kit, null, null, .{
        .states = states,
        .candidates = candidates,
        .horizon = horizon,
    }, .{ .policy_candidates = 0, .elites = 2, .rounds = 1 });
    const table_rows: u32 = 6;
    const table_width: u32 = zn_mlp.latTableWidth(f, r);
    const table_at: u32 = layout.reserveActs(table_rows * table_width);
    const normaliser_at: u32 = layout.reserveActs(2 * f);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..table_rows * table_width) |index| {
        host_acts[table_at + index] = @sin(0.37 * _f32(index) + 0.2);
    }
    for (0..f) |column| {
        host_acts[normaliser_at + column] = 0.1 * _f32(column);
        host_acts[normaliser_at + f + column] = 0.5 + 0.1 * _f32(column);
    }
    const start_rows = [states]u32{ 1, 4 };
    const last_row: u32 = table_rows - 1;
    for (0..states) |state| {
        const inputs_at: usize = planner.stateInputsAt(@intCast(state));
        for (0..f) |column| {
            host_acts[inputs_at + column] = 0.3 * _f32(state + 1) - 0.05 * _f32(column);
        }
        host_acts[inputs_at + f] = @floatFromInt(start_rows[state]);
        host_acts[inputs_at + f + 1] = @floatFromInt(last_row);
    }
    host.upload(.acts, host_acts);
    planner.gather(&host, table_at, normaliser_at);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit: LatentKit(zn_mlp) = planner.scorer.kit;
    for (0..states * candidates) |row| {
        const state: usize = row / candidates;
        const inputs_at: usize = planner.stateInputsAt(@intCast(state));
        // The start state, in step 0's state columns.
        const start_columns: []const f32 = acts[kit.blockX(0) + row * kit.width + kit.lead ..][0..f];
        try expectEqualSlices(f32, host_acts[inputs_at..][0..f], start_columns);
        for (0..horizon) |step| {
            // The reference of step k: table row (start + k), held at the last row.
            const reference_row: usize = @min(start_rows[state] + step, last_row);
            const expected_reference: []const f32 = host_acts[table_at + reference_row * table_width + f ..][0..r];
            const wide_row_at: usize = kit.blockX(@intCast(step)) + row * kit.width;
            const reference_columns: []const f32 = acts[wide_row_at + kit.lead + f ..][0..r];
            try expectEqualSlices(f32, expected_reference, reference_columns);
            // The goal after step k: table row (start + k + 1), normalised - in the goal columns and goal block.
            const goal_row: usize = @min(start_rows[state] + step + 1, last_row);
            for (0..f) |column| {
                const raw_goal: f32 = host_acts[table_at + goal_row * table_width + column];
                const mean: f32 = host_acts[normaliser_at + column];
                const spread: f32 = host_acts[normaliser_at + f + column];
                const expected_goal: f32 = (raw_goal - mean) / spread;
                try expectEqual(expected_goal, acts[kit.blockX(@intCast(step)) + row * kit.width + column]);
                try expectEqual(expected_goal, acts[kit.blockG(@intCast(step + 1)) + row * f + column]);
            }
        }
    }
}

test "robot_latent_kit: the tracking planner imagines the root in the character's frame, from its root target" {
    // A planner beside a training kit that imagines the root: 2 states x 2 candidates over 3 steps, a table of 6 rows
    // whose roots are random poses. Each state's inputs carry its root target - where the reference's root at its first
    // goal is, seen from a character's root at random. Its gather places every root in the frame of that character's
    // root: step 0's the identity, the goal's roots the reference's as the character sees them - to f32's rounding,
    // through the target's two axes - and the first row's slots the target itself, the later rows' zeros.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var rng: Random.DefaultPrng = .init(61);
    const random: Random = rng.random();
    const f: u32 = 8;
    const r: u32 = 3;
    const a: u32 = 2;
    const horizon: u32 = 3;
    const states: u32 = 2;
    const candidates: u32 = 2;
    const slots: u32 = rbt.root_target_size;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, 8, 2, horizon, f + slots, 8);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const Root: type = LatentKit(zn_mlp).ImaginedRoot;
    training_kit.imagined_root = .{
        .roots_at = layout.reserveActs(Root.rootBlockFloats(horizon, 2)),
        .goal_roots_at = layout.reserveActs(Root.goalRootBlockFloats(horizon, 2)),
        .velocity_column = 0,
        .angular_column = 3,
        .decision_seconds = 1.0 / 30.0,
        .feeds_policy = true,
        .gradient_at = layout.reserveDacts(2 * zn_mlp.lat_root_gradient_numbers),
        .position_weight = 0.5,
        .rotation_weight = 0.25,
    };
    const Planner: type = kit_mod.TrackingPlanner(zn_mlp);
    const planner: Planner = try .init(owned, &layout, training_kit, null, null, .{
        .states = states,
        .candidates = candidates,
        .horizon = horizon,
    }, .{ .policy_candidates = 0, .elites = 2, .rounds = 1 });
    try expect(planner.imaginesRoot());
    const table_rows: u32 = 6;
    const table_width: u32 = zn_mlp.latTableWidth(f, r);
    const table_at: u32 = layout.reserveActs(table_rows * table_width);
    const normaliser_at: u32 = layout.reserveActs(2 * f);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const root_column: u32 = zn_mlp.latTableRootPose(f, r);
    for (0..table_rows) |table_row| {
        const row_at: usize = table_at + table_row * table_width;
        for (host_acts[row_at..][0..table_width], 0..) |*number, column| {
            number.* = @sin(0.37 * _f32(table_row * table_width + column) + 0.2);
        }
        const reference_root: [pose_numbers]f32 = randomPose(random).numbers();
        @memcpy(host_acts[row_at + root_column ..][0..pose_numbers], &reference_root);
    }
    for (0..f) |column| {
        host_acts[normaliser_at + f + column] = 1.0;
    }
    const start_rows = [states]u32{ 1, 4 };
    const last_row: u32 = table_rows - 1;
    var character_roots: [states]rbt.Pose = undefined;
    for (0..states) |state| {
        const inputs_at: usize = planner.stateInputsAt(@intCast(state));
        host_acts[inputs_at + f] = @floatFromInt(start_rows[state]);
        host_acts[inputs_at + f + 1] = @floatFromInt(last_row);
        character_roots[state] = randomPose(random);
        const first_goal_row: usize = start_rows[state] + 1;
        const first_goal_at: usize = table_at + first_goal_row * table_width + root_column;
        const first_goal_root: rbt.Pose = .fromNumbers(host_acts[first_goal_at..][0..pose_numbers].*);
        const target: [rbt.root_target_size]f32 = poseSeenFrom(character_roots[state], first_goal_root);
        @memcpy(host_acts[inputs_at + f + 2 ..][0..slots], &target);
    }
    host.upload(.acts, host_acts);
    planner.gather(&host, table_at, normaliser_at);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit: LatentKit(zn_mlp) = planner.scorer.kit;
    const plans_root: Root = kit.imagined_root.?;
    const rows: u32 = states * candidates;
    for (0..rows) |row| {
        const state: usize = row / candidates;
        const inputs_at: usize = planner.stateInputsAt(@intCast(state));
        const start_root_at: usize = plans_root.roots_at + row * pose_numbers;
        const identity_numbers: [pose_numbers]f32 = rbt.Pose.identity.numbers();
        try expectEqualSlices(f32, &identity_numbers, acts[start_root_at..][0..pose_numbers]);
        for (1..horizon + 1) |step| {
            // The reference's root at row k - 1's goal, table row (start + k) held at the last, as the character's
            // root sees it.
            const goal_row: usize = @min(start_rows[state] + step, last_row);
            const goal_at: usize = table_at + goal_row * table_width + root_column;
            const goal_root: rbt.Pose = .fromNumbers(host_acts[goal_at..][0..pose_numbers].*);
            const expected: rbt.Pose = character_roots[state].inverse().compose(goal_root);
            const block_at: usize = plans_root.goal_roots_at + ((step - 1) * rows + row) * pose_numbers;
            const gathered: rbt.Pose = .fromNumbers(acts[block_at..][0..pose_numbers].*);
            try expectApproxEqAbs(0, length3(gathered.pos - expected.pos), 1e-4);
            try expectApproxEqAbs(0, rbt.angleBetween(gathered.rot, expected.rot), 1e-3);
            // The slots: the state's own target in the first row, zeros after.
            const slots_at: usize = kit.blockX(@intCast(step - 1)) + row * kit.width + f;
            const in_row: []const f32 = acts[slots_at..][0..slots];
            if (step == 1) {
                try expectEqualSlices(f32, host_acts[inputs_at + f + 2 ..][0..slots], in_row);
            } else {
                for (in_row) |slot| {
                    try expectEqual(@as(f32, 0), slot);
                }
            }
        }
    }
}

test "robot_latent_kit: the per-step cost charges the root's drift as the policy's loss does" {
    // Two rows of states and goals and their roots: the cost is the mean squared distance from the goal plus, with the
    // root's step, the drift's two weighted terms - the drift the reference's root seen from the row's (`poseSeenFrom`)
    // - and without it, the distance alone.
    const gpa: Allocator = testing_allocator;
    var rng: Random.DefaultPrng = .init(67);
    const random: Random = rng.random();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const f: u32 = 4;
    const rows: u32 = 2;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const states_at: u32 = 0;
    const goals_at: u32 = states_at + rows * f;
    const roots_at: u32 = goals_at + rows * f;
    const reference_roots_at: u32 = roots_at + rows * pose_numbers;
    const costs_at: u32 = reference_roots_at + rows * pose_numbers;
    const plain_costs_at: u32 = costs_at + rows;
    const acts_end: u32 = plain_costs_at + rows;
    host.element_count = acts_end;
    const staged: []f32 = try gpa.alloc(f32, acts_end);
    defer gpa.free(staged);
    @memset(staged, 0);
    for (staged[states_at..roots_at]) |*number| {
        number.* = random.floatNorm(f32);
    }
    for (0..rows) |row| {
        const root: [pose_numbers]f32 = randomPose(random).numbers();
        const reference_root: [pose_numbers]f32 = randomPose(random).numbers();
        @memcpy(staged[roots_at + row * pose_numbers ..][0..pose_numbers], &root);
        @memcpy(staged[reference_roots_at + row * pose_numbers ..][0..pose_numbers], &reference_root);
    }
    host.upload(.acts, staged);
    const plain: kit_mod.TrackingCost = .{
        .features = f,
        .barrier = .{},
        .barrier_head_column = 0,
        .barrier_up_column = 0,
        .norm_at = 0,
    };
    var with_root: kit_mod.TrackingCost = plain;
    with_root.root = .{
        .roots_at = roots_at,
        .reference_roots_at = reference_roots_at,
        .position_weight = 0.5,
        .rotation_weight = 0.25,
    };
    kit_mod.runTrackingCost(zn_mlp, &host, with_root, rows, states_at, goals_at, costs_at);
    kit_mod.runTrackingCost(zn_mlp, &host, plain, rows, states_at, goals_at, plain_costs_at);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    for (0..rows) |row| {
        var squares: f32 = 0;
        for (0..f) |column| {
            const gap: f32 = staged[states_at + row * f + column] - staged[goals_at + row * f + column];
            squares += gap * gap;
        }
        const distance_cost: f32 = squares / _f32(f);
        const root: rbt.Pose = .fromNumbers(staged[roots_at + row * pose_numbers ..][0..pose_numbers].*);
        const reference_root: rbt.Pose =
            .fromNumbers(staged[reference_roots_at + row * pose_numbers ..][0..pose_numbers].*);
        const drift: [rbt.root_target_size]f32 = poseSeenFrom(root, reference_root);
        var root_cost: f32 = 0;
        for (drift, 0..) |number, index| {
            const weight: f32 = if (index < 3) 0.5 else 0.25;
            root_cost += weight * number * number;
        }
        try expectApproxEqRel(distance_cost + root_cost, acts[costs_at + row], 1e-5);
        try expectApproxEqRel(distance_cost, acts[plain_costs_at + row], 1e-6);
    }
}

test "robot_latent_kit: the planner's gather on a schedule - each step's goal and reference from its decisions" {
    // A planner of 2 states x 2 candidates over 3 steps, its last step the skip head's (4 decisions): spans 1, 1, 4,
    // offsets 0, 1, 2, 6. Over a table of 12 rows, state 0 from row 1, state 1 from row 4 with its clip's last row 7.
    // Step k's reference is row (start + off(k + 1) - 1) - the servo's target during the step's last decision - and
    // the goal after it row (start + off(k + 1)), each held at the last row: the skip head's step sees the reference at
    // its fourth decision and is charged against the goal four decisions on.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 5;
    const r: u32 = 3;
    const a: u32 = 2;
    const h: u32 = 8;
    const horizon: u32 = 3;
    const states: u32 = 2;
    const candidates: u32 = 2;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const heads: kit_mod.WorldHeads = .{ .skip_steps = 4, .projection_steps = 6 };
    const training_kit: LatentKit(zn_mlp) =
        try .initInForm(&host, f, r, a, h, 2, horizon, f, 8, .dense_tanh, heads);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const Planner: type = kit_mod.TrackingPlanner(zn_mlp);
    const planner: Planner = try .init(owned, &layout, training_kit, null, null, .{
        .states = states,
        .candidates = candidates,
        .horizon = horizon,
        .skip_steps = 1,
        .discount = 0.9,
    }, .{ .policy_candidates = 0, .elites = 2, .rounds = 1 });
    var checks: report.Checks = .{};
    const spans_as_planned: bool = eql(u32, &.{ 1, 1, 4 }, planner.scorer.spans);
    checks.holds(spans_as_planned, "the spans are {any}\n", .{planner.scorer.spans});
    // The scorer's costs weighed over the spans: each step's discount summed over its decisions, negated.
    var weights: [2 * horizon]f32 = undefined;
    planner.scorer.objectiveWeights(&weights);
    var span_rewards: [horizon]f32 = undefined;
    var span_values: [horizon]f32 = undefined;
    const scorer_options: kit_mod.TrackingScorer(zn_mlp).Options = planner.scorer.options;
    try zrl.planObjectiveWeightsOver(
        f32,
        scorer_options.objective,
        scorer_options.discount,
        planner.scorer.spans,
        &span_rewards,
        &span_values,
    );
    for (weights[0..horizon], span_rewards) |weight, span_reward| {
        checks.holds(weight == -span_reward, "a cost weight {d}, the spans' {d}\n", .{ weight, -span_reward });
    }
    const table_rows: u32 = 12;
    const table_width: u32 = zn_mlp.latTableWidth(f, r);
    const table_at: u32 = layout.reserveActs(table_rows * table_width);
    const normaliser_at: u32 = layout.reserveActs(2 * f);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    for (0..table_rows * table_width) |index| {
        host_acts[table_at + index] = @sin(0.37 * _f32(index) + 0.2);
    }
    for (0..f) |column| {
        host_acts[normaliser_at + column] = 0.1 * _f32(column);
        host_acts[normaliser_at + f + column] = 0.5 + 0.1 * _f32(column);
    }
    // The schedule's offsets, where the scorer uploads them with its objective.
    @memcpy(host_acts[planner.scorer.schedule_at..][0 .. horizon + 1], planner.scorer.schedule);
    const start_rows = [states]u32{ 1, 4 };
    const last_rows = [states]u32{ table_rows - 1, 7 };
    for (0..states) |state| {
        const inputs_at: usize = planner.stateInputsAt(@intCast(state));
        for (0..f) |column| {
            host_acts[inputs_at + column] = 0.3 * _f32(state + 1) - 0.05 * _f32(column);
        }
        host_acts[inputs_at + f] = _f32(start_rows[state]);
        host_acts[inputs_at + f + 1] = _f32(last_rows[state]);
    }
    host.upload(.acts, host_acts);
    planner.gather(&host, table_at, normaliser_at);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const kit: LatentKit(zn_mlp) = planner.scorer.kit;
    const offsets = [_]usize{ 0, 1, 2, 6 };
    for (0..states * candidates) |row| {
        const state: usize = row / candidates;
        for (0..horizon) |step| {
            const reference_row: usize = @min(start_rows[state] + offsets[step + 1] - 1, last_rows[state]);
            const expected_reference: []const f32 = host_acts[table_at + reference_row * table_width + f ..][0..r];
            const wide_row_at: usize = kit.blockX(@intCast(step)) + row * kit.width;
            const reference_columns: []const f32 = acts[wide_row_at + kit.lead + f ..][0..r];
            const same_reference: bool = eql(f32, expected_reference, reference_columns);
            checks.holds(same_reference, "row {d}, step {d}: the reference not row {d}'s\n", .{
                row,
                step,
                reference_row,
            });
            const goal_row: usize = @min(start_rows[state] + offsets[step + 1], last_rows[state]);
            for (0..f) |column| {
                const raw_goal: f32 = host_acts[table_at + goal_row * table_width + column];
                const mean: f32 = host_acts[normaliser_at + column];
                const spread: f32 = host_acts[normaliser_at + f + column];
                const expected_goal: f32 = (raw_goal - mean) / spread;
                const goal_block: f32 = acts[kit.blockG(@intCast(step + 1)) + row * f + column];
                checks.holds(goal_block == expected_goal, "row {d}, step {d}: the goal not row {d}'s\n", .{
                    row,
                    step,
                    goal_row,
                });
            }
        }
    }
    try checks.finish();
}

test "robot_latent_kit: teacher 2 adds its gradient - nothing at weight 0, bit for bit, and a step at weight 1" {
    // The flow tests' rollout (`FlowRollout`) with a distillation batch of 8 rows: one policy update from the same
    // state, three ways. With no batch, and with a batch at weight 0, the flow's weights come out the same to the bit -
    // teacher 2 at weight 0 changes nothing. With the batch at weight 1 they come out different, and finite.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const synergy_count: u32 = 2;
    const distillation_rows: u32 = 8;
    var rollout: FlowRollout = try .init(owned, &host, 131, synergy_count, 0.3, false, distillation_rows, .{});
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    kit.flow_actor = rollout.actor;
    // The batch, in the rollout's inputs: its conditions and the coefficients the plans chose.
    var generator: Random.DefaultPrng = .init(132);
    const random: Random = generator.random();
    const distillation: kit_mod.FlowActor(zn_mlp).Distillation = rollout.actor.learning.?.distillation.?;
    const condition_floats: usize = distillation_rows * 2 * FlowRollout.features;
    for (rollout.staging[distillation.conditions_at..][0..condition_floats]) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (rollout.staging[distillation.trainer.actions_at..][0 .. distillation_rows * synergy_count]) |*value| {
        value.* = 0.5 * random.floatNorm(f32);
    }
    const network = rollout.actor.flow.network;
    const Case = struct { has_batch: bool, weight: f32 };
    const cases = [3]Case{
        .{ .has_batch = false, .weight = 1 },
        .{ .has_batch = true, .weight = 0 },
        .{ .has_batch = true, .weight = 1 },
    };
    var trained: [3][]f32 = undefined;
    for (cases, &trained) |case, *case_params| {
        rollout.upload(&host);
        kit.flow_actor.?.learning.?.distillation.?.has_batch = case.has_batch;
        kit.flow_actor.?.learning.?.distillation.?.weight = case.weight;
        kit.policyTrainStep(3e-4, 1);
        const read: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        case_params.* = try owned.dupe(f32, read[network.paramsStart()..network.paramsEnd()]);
    }
    try expectEqualSlices(f32, trained[0], trained[1]);
    var moved: usize = 0;
    for (trained[0], trained[2]) |without, with| {
        try expect(with == with and @abs(with) < 1e6);
        moved += @intFromBool(without != with);
    }
    try expect(moved > 0);
}

test "robot_latent_kit: given corrections roll as a flow's - zero is the policy alone, a flow's are its rollout" {
    // The flow tests' rollout (`FlowRollout`), its flow moving, from a noise of 0.3. Given corrections of all zeros
    // roll exactly as the policy alone. The coefficients the flow chose, given back to the kit in the flow's place,
    // roll exactly as the flow's own rollout did - every activation, action and state, to the bit: a plan made of a
    // flow's corrections is scored as the very rollout the flow made.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const synergy_count: u32 = 2;
    var rollout: FlowRollout = try .init(owned, &host, 81, synergy_count, 0.3, false, 0, .{});
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    const coefficients_at: u32 = rollout.actor.coefficients_at;
    const coefficient_floats: usize = FlowRollout.steps * FlowRollout.rows * synergy_count;
    const given: kit_mod.GivenCorrections = .{
        .coefficients_at = coefficients_at,
        .synergies_at = rollout.actor.correction.synergies_at,
        .synergy_count = synergy_count,
    };
    // 1. The policy alone.
    rollout.upload(&host);
    kit.forward();
    const acts_alone: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const policy_alone: []const f32 = try owned.dupe(f32, acts_alone[0..kit.total]);
    // 2. Given corrections of all zeros (the staged inputs hold zeros there).
    kit.given_corrections = given;
    rollout.upload(&host);
    kit.forward();
    const acts_zero: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    try expectEqualSlices(f32, policy_alone, acts_zero[0..kit.total]);
    // 3. The flow's own rollout, and the coefficients it chose.
    kit.given_corrections = null;
    kit.flow_actor = rollout.actor;
    rollout.upload(&host);
    kit.forward();
    const flow_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const flow_rollout: []const f32 = try owned.dupe(f32, flow_acts[0..kit.total]);
    const chosen: []const f32 = try owned.dupe(f32, flow_acts[coefficients_at..][0..coefficient_floats]);
    try expect(!eql(f32, flow_rollout, policy_alone));
    // 4. Those coefficients given back, the flow set aside: the same rollout.
    kit.flow_actor = null;
    kit.given_corrections = given;
    rollout.upload(&host);
    host.uploadAt(.acts, coefficients_at, chosen);
    kit.forward();
    const acts_given: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    try expectEqualSlices(f32, flow_rollout, acts_given[0..kit.total]);
}

test "robot_latent_kit: the scorer rolls the policy closed loop - a candidate of zeros scores as the policy itself" {
    // A scorer over a policy of random weights: two states, three candidates each, four steps. The first candidate of
    // each state is all zeros, the others random corrections. Scored with its candidates, then again with the
    // corrections set aside - the policy alone - the zero candidates' scores are the same to the bit, and the others'
    // are not: a candidate is a correction around the policy, and zero is the policy itself.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 8;
    const r: u32 = 4;
    const a: u32 = 3;
    const h: u32 = 16;
    const policy_hidden: u32 = 8;
    var rng: Random.DefaultPrng = .init(151);
    const random: Random = rng.random();
    const world: [8]Tensor = try randomParams(owned, random, f, r, a, h);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const training_kit: LatentKit(zn_mlp) = try .init(&host, f, r, a, h, 2, 4, f, policy_hidden);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = training_kit.total,
        .params_floats = training_kit.p_at + training_kit.policy_count,
        .dacts_floats = training_kit.dtotal,
    };
    const synergies_at: u32 = layout.reserveParams(a * a);
    const states: u32 = 2;
    const candidates: u32 = 3;
    const horizon: u32 = 4;
    var scorer: kit_mod.TrackingScorer(zn_mlp) = try .init(owned, &layout, training_kit, null, synergies_at, .{
        .states = states,
        .candidates = candidates,
        .horizon = horizon,
    });
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    // The world model's weights, the policy's random, the identity basis.
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    @memset(params, 0);
    training_kit.packWeights(world, params[0..training_kit.param_count]);
    for (params[training_kit.p_at..][0..training_kit.policy_count]) |*weight| {
        weight.* = 0.3 * random.floatNorm(f32);
    }
    for (0..a) |action| {
        params[synergies_at + action * a + action] = 1;
    }
    host.upload(.params, params);
    // The inputs: starts, references, goals; the candidates - each state's first all zeros.
    const rows: u32 = states * candidates;
    const start_states: []f32 = try owned.alloc(f32, states * f);
    const references: []f32 = try owned.alloc(f32, horizon * states * r);
    const goals: []f32 = try owned.alloc(f32, horizon * states * f);
    const corrections: []f32 = try owned.alloc(f32, horizon * rows * a);
    for (start_states) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (references) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (goals) |*value| {
        value.* = random.floatNorm(f32);
    }
    for (0..horizon) |step| {
        for (0..rows) |row| {
            const is_zero_candidate: bool = row % candidates == 0;
            for (corrections[(step * rows + row) * a ..][0..a]) |*value| {
                value.* = if (is_zero_candidate) 0 else 0.5 * random.floatNorm(f32);
            }
        }
    }
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    scorer.writeInputs(host_acts, start_states, references, goals, corrections);
    // Scored with the candidates.
    host.upload(.acts, host_acts);
    scorer.score(&host);
    const with_candidates: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const scores: []const f32 = try owned.dupe(f32, with_candidates[scorer.scores_at..][0..rows]);
    // Scored as the policy alone.
    scorer.kit.given_corrections = null;
    host.upload(.acts, host_acts);
    scorer.score(&host);
    const alone: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const policy_scores: []const f32 = alone[scorer.scores_at..][0..rows];
    for (0..rows) |row| {
        if (row % candidates == 0) {
            try expectEqual(policy_scores[row], scores[row]);
        } else {
            try expect(policy_scores[row] != scores[row]);
        }
    }
}

test "robot_latent_kit: teacher 3's advantage - each example's parts where the critic reads them, then A" {
    // Three examples of random features and coefficients, a critic of two heads with random weights. The packed goals
    // must hold exactly each example's own goal, then its goal; the packed states its state, then its next state.
    // Each advantage must be -c - gamma x (the heads' mean where the step led) + (their mean where it started),
    // recomputed on the host from the device's own costs and head values - and those means must differ, so that a
    // step's start and where it led cannot be mixed up unseen.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const f: u32 = 8;
    const synergy_count: u32 = 3;
    const batch_rows: u32 = 3;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const kit: LatentKit(zn_mlp) = try .init(&host, f, 4, synergy_count, 8, 2, 3, f, 8);
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = kit.total,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    const Critic: type = kit_mod.LatentCritic(zn_mlp);
    const source: Critic.Source = .{
        .features = f,
        .rows = 2,
        .steps = 3,
        .states_at = 0,
        .goals_at = 0,
        .norm_at = 0,
        .barrier = .{},
        .barrier_head_column = 0,
        .barrier_up_column = 0,
    };
    const critic_params_start: u32 = layout.params_floats;
    const critic: Critic = try .init(owned, &layout, source, .{ .heads = 2, .hidden = 8 });
    var fpo: kit_mod.FlowActor(zn_mlp).Fpo = .init(&layout, batch_rows, f, f, synergy_count);
    try fpo.reserveAdvantage(owned, &layout, critic);
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.largestBuffer();
    var generator: Random.DefaultPrng = .init(171);
    const random: Random = generator.random();
    // The critic's weights, random.
    const params: []f32 = try owned.alloc(f32, layout.params_floats);
    @memset(params, 0);
    critic.writeParams(params);
    for (params[critic_params_start..]) |*weight| {
        weight.* = 0.3 * random.floatNorm(f32);
    }
    host.upload(.params, params);
    // The batch: [own goal | goal | state | coefficients | next state], random.
    const example_width: u32 = 4 * f + synergy_count;
    const host_acts: []f32 = try owned.alloc(f32, layout.acts_floats);
    @memset(host_acts, 0);
    const examples: []f32 = host_acts[fpo.examples_at..][0 .. batch_rows * example_width];
    for (examples) |*value| {
        value.* = random.floatNorm(f32);
    }
    const staged: []const f32 = try owned.dupe(f32, examples);
    host.upload(.acts, host_acts);
    kit.fpoAdvantages(fpo);
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const advantage: kit_mod.FlowActor(zn_mlp).Fpo.Advantage = fpo.advantage.?;
    // The parts, where the critic and the cost read them.
    const half_floats: usize = batch_rows * f;
    for (0..batch_rows) |row| {
        const example: []const f32 = staged[row * example_width ..][0..example_width];
        const goals: []const f32 = acts[advantage.goals_at..][0 .. 2 * half_floats];
        const states: []const f32 = acts[advantage.states_at..][0 .. 2 * half_floats];
        try expectEqualSlices(f32, example[0..f], goals[row * f ..][0..f]);
        try expectEqualSlices(f32, example[f..][0..f], goals[half_floats + row * f ..][0..f]);
        try expectEqualSlices(f32, example[2 * f ..][0..f], states[row * f ..][0..f]);
        try expectEqualSlices(f32, example[3 * f + synergy_count ..][0..f], states[half_floats + row * f ..][0..f]);
    }
    // A, from the device's own costs and head values.
    const heads: usize = advantage.heads;
    const costs: []const f32 = acts[advantage.costs_at..][0..batch_rows];
    const values: []const f32 = acts[advantage.values_at..][0 .. heads * 2 * batch_rows];
    const advantages: []const f32 = acts[advantage.advantages_at..][0..batch_rows];
    var means_differ: bool = false;
    for (0..batch_rows) |row| {
        var this_sum: f32 = 0;
        var next_sum: f32 = 0;
        for (0..heads) |head| {
            this_sum += values[head * 2 * batch_rows + row];
            next_sum += values[head * 2 * batch_rows + batch_rows + row];
        }
        const this_mean: f32 = this_sum / _f32(heads);
        const next_mean: f32 = next_sum / _f32(heads);
        means_differ = means_differ or this_mean != next_mean;
        const expected: f32 = -costs[row] - advantage.discount * next_mean + this_mean;
        try expectApproxEqAbs(expected, advantages[row], 1e-5 * @max(1, @abs(expected)));
    }
    try expect(means_differ);
}

test "robot_latent_kit: teacher 3 adds its gradient - nothing at weight 0, bit for bit, and a step at its weight" {
    // The flow tests' rollout (`FlowRollout`) with teacher 3's batch of three examples of two draws, staged by hand:
    // each example's condition and coefficients in its draws' rows, their noise and times, old losses, normalised
    // advantages of both signs - so whatever the ratios, some example is on the active side of the clip. One policy
    // update from the same state, three ways: no batch, the batch at weight 0, the batch at weight 0.5. The first two
    // leave the flow's weights the same to the bit; the third moves them, finite.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const synergy_count: u32 = 2;
    const fpo_settings: kit_mod.FlowActor(zn_mlp).FpoSettings = .{ .rows = 3, .draws = 2, .weight = 0 };
    var rollout: FlowRollout = try .init(owned, &host, 141, synergy_count, 0.3, false, 0, fpo_settings);
    const kit: *LatentKit(zn_mlp) = &rollout.kit;
    kit.flow_actor = rollout.actor;
    const fpo: kit_mod.FlowActor(zn_mlp).Fpo = rollout.actor.learning.?.fpo.?;
    const update: kit_mod.FlowActor(zn_mlp).Fpo.Update = fpo.update.?;
    const trainer = update.trainer;
    // The batch, in the rollout's inputs.
    var generator: Random.DefaultPrng = .init(142);
    const random: Random = generator.random();
    const condition_width: usize = 2 * FlowRollout.features;
    const wide_width: usize = rollout.actor.flow.wideRowWidth();
    for (0..fpo.rows) |example| {
        var condition: [2 * FlowRollout.features]f32 = undefined;
        for (&condition) |*value| {
            value.* = random.floatNorm(f32);
        }
        var coefficients: [synergy_count]f32 = undefined;
        for (&coefficients) |*value| {
            value.* = 0.5 * random.floatNorm(f32);
        }
        for (0..update.draws) |draw| {
            const row: usize = example * update.draws + draw;
            @memcpy(rollout.staging[trainer.wide_rows_at + row * wide_width ..][0..condition_width], &condition);
            @memcpy(rollout.staging[trainer.actions_at + row * synergy_count ..][0..synergy_count], &coefficients);
        }
    }
    for (rollout.staging[trainer.noise_at..][0 .. trainer.rows * synergy_count]) |*value| {
        value.* = 0.3 * random.floatNorm(f32);
    }
    for (rollout.staging[trainer.times_at..][0..trainer.rows]) |*value| {
        value.* = random.float(f32);
    }
    const old_losses = [3]f32{ 0.4, 0.9, 0.2 };
    const advantages = [3]f32{ 1.2, -0.8, 0.3 };
    @memcpy(rollout.staging[update.old_losses_at..][0..3], &old_losses);
    @memcpy(rollout.staging[update.advantages_at..][0..3], &advantages);
    const network = rollout.actor.flow.network;
    const Case = struct { has_batch: bool, weight: f32 };
    const cases = [3]Case{
        .{ .has_batch = false, .weight = 0.5 },
        .{ .has_batch = true, .weight = 0 },
        .{ .has_batch = true, .weight = 0.5 },
    };
    var trained: [3][]f32 = undefined;
    for (cases, &trained) |case, *case_params| {
        rollout.upload(&host);
        kit.flow_actor.?.learning.?.fpo.?.has_batch = case.has_batch;
        kit.flow_actor.?.learning.?.fpo.?.weight = case.weight;
        kit.policyTrainStep(3e-4, 1);
        const read: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        case_params.* = try owned.dupe(f32, read[network.paramsStart()..network.paramsEnd()]);
    }
    try expectEqualSlices(f32, trained[0], trained[1]);
    var moved: usize = 0;
    for (trained[0], trained[2]) |without, with| {
        try expect(with == with and @abs(with) < 1e6);
        moved += @intFromBool(without != with);
    }
    try expect(moved > 0);
    // The policy's tracking term for the log, from the last update: the rollout's states against the goals, as the
    // host works it out from the same buffers.
    const acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const numbers: usize = kit.steps * kit.rows * kit.features;
    const squares: []f32 = try owned.alloc(f32, numbers);
    for (acts[kit.z_at..][0..numbers], acts[kit.g_at..][0..numbers], squares) |state, goal, *square| {
        square.* = (state - goal) * (state - goal);
    }
    const difference_squares: f32 = sumAsTheStatistics(squares, statisticChunkLength(numbers, 1));
    const params_now: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const tracking_slot: u32 = kit.stats_at.? + kit_mod.DeviceStats.slot("policy_tracking_loss");
    try expectEqual(difference_squares / _f32(numbers), params_now[tracking_slot]);
}

test "robot_track: the pushes' ramp - the rate full from the first hour told, the speeds' top along the clock" {
    // A fleet whose pushes' top opens along a line full at hour 2: 20 pushes a second from the start, speeds from 0.5
    // to 2.0 m/s. Told hour 0 it pushes at the full rate, every push at 0.5 m/s; told hour 1, at the same rate, every
    // push inside [0.5, 1.25]; told hour 3, at the same rate, some faster than hour 1 allowed.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const speed_min: f32 = 0.5;
    const speed_max: f32 = 2.0;
    const pushes: track.Pushes = .{
        .rate_per_second = 20,
        .speed_min = speed_min,
        .speed_max = speed_max,
        .full_hours = 2,
    };
    setup.fleet.deinit();
    const m: *rbt.Model = &setup.imported.model;
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{ .envs = 4, .capacity = 32, .pushes = pushes });
    const fleet: *track.Fleet = setup.fleet;
    const steps: usize = 200;
    // The rate's expected count over the steps: rate x dt per step per character.
    const expected_count: f32 = 20 * fleet.m.opt.timestep * _f32(steps * 4);
    const hours_told = [3]f32{ 0, 1, 3 };
    const tops = [3]f32{ 0.5, 1.25, 2.0 };
    var fastest: [3]f32 = undefined;
    for (hours_told, tops, &fastest) |hours, top, *fastest_mean| {
        fleet.tellTraining(hours, .{});
        try expectApproxEqAbs(top, fleet.pushTopSpeed(), 1e-6);
        const pushes_before: u64 = fleet.pushes_given;
        fastest_mean.* = 0;
        for (0..steps) |_| {
            const step_pushes_before: u64 = fleet.pushes_given;
            const speeds_before: f64 = fleet.push_speed_sum;
            _ = fleet.step(setup.actions_buffer);
            const step_pushes: u64 = fleet.pushes_given - step_pushes_before;
            if (step_pushes == 0) {
                continue;
            }
            const mean_speed: f32 = @floatCast((fleet.push_speed_sum - speeds_before) / _f64(step_pushes));
            try expect(mean_speed >= speed_min - 1e-5 and mean_speed <= top + 1e-5);
            fastest_mean.* = @max(fastest_mean.*, mean_speed);
        }
        // THE RATE IS THE SAME at every hour: within a quarter of the count expected.
        const count: f32 = @floatFromInt(fleet.pushes_given - pushes_before);
        try expect(count > 0.75 * expected_count and count < 1.25 * expected_count);
    }
    try expectApproxEqAbs(speed_min, fastest[0], 1e-5);
    try expect(fastest[2] > speed_min + 0.5 * (speed_max - speed_min));
}

test "robot_track: pushes that wait for the take-off - none until the training's failures pass the bar, then the ramp" {
    // A fleet pushed 20 times a second once its training fails less often than once every 20 s, speeds from 0.5 to
    // 2.0 m/s along a line full 2 hours after the beginning. Told hour 1 with a failure every 5 s it gives no push;
    // told hour 1.5 with one every 40 s the pushes begin - all at 0.5 m/s, the top's line starting there; told hour
    // 2.5 with a failure every second again, they go on, the top half open.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const speed_min: f32 = 0.5;
    const speed_max: f32 = 2.0;
    const pushes: track.Pushes = .{
        .rate_per_second = 20,
        .speed_min = speed_min,
        .speed_max = speed_max,
        .full_hours = 2,
        .take_off_seconds = 20,
    };
    setup.fleet.deinit();
    const m: *rbt.Model = &setup.imported.model;
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{ .envs = 4, .capacity = 32, .pushes = pushes });
    const fleet: *track.Fleet = setup.fleet;
    const steps: usize = 200;
    const Telling = struct { hours: f32, recent: rbt.RecentFailures, has_begun: bool, top_speed: f32 };
    const tellings = [3]Telling{
        .{ .hours = 1.0, .recent = .{ .watched_seconds = 500, .failures = 100 }, .has_begun = false, .top_speed = 0 },
        .{ .hours = 1.5, .recent = .{ .watched_seconds = 4000, .failures = 100 }, .has_begun = true, .top_speed = 0.5 },
        .{ .hours = 2.5, .recent = .{ .watched_seconds = 100, .failures = 100 }, .has_begun = true, .top_speed = 1.25 },
    };
    for (tellings) |telling| {
        fleet.tellTraining(telling.hours, telling.recent);
        try expectEqual(telling.has_begun, fleet.pushesHaveBegun());
        try expectApproxEqAbs(telling.top_speed, fleet.pushTopSpeed(), 1e-6);
        const pushes_before: u64 = fleet.pushes_given;
        for (0..steps) |_| {
            _ = fleet.step(setup.actions_buffer);
        }
        const pushes_given: u64 = fleet.pushes_given - pushes_before;
        try expectEqual(telling.has_begun, pushes_given > 0);
    }
}

/// What a fleet's watched pushes came to over a run of steps (`expectWatchedPushes`).
const WatchedPushesSeen = struct {
    settled: u64,
    came_back: u64,
    /// The steps a character spent with a watch that went on through the step, and how many of them pushed it.
    watched_steps: u32,
    pushed_while_watched: u32,
};

/// A FLEET's WATCHED PUSHES over 400 steps of four characters at rest in their reference, pushed 20 times a second
/// at `speed` m/s with the brake on - a watch of 10 decisions on half the pushes: what the watches came to, and
/// whether any character was pushed during a watch (its segment changed while its episode went on).
fn watchedPushesAt(
    gpa: Allocator,
    setup: *FleetSetup,
    speed: f32,
) !WatchedPushesSeen {
    const m: *rbt.Model = &setup.imported.model;
    const decision_seconds: f32 = m.opt.timestep;
    const pushes: track.Pushes = .{
        .rate_per_second = 20,
        .speed_min = speed,
        .speed_max = speed,
        .brake = .{ .come_back_bar = 0.6, .watched_share = 0.5, .watch_seconds = 10 * decision_seconds },
    };
    const envs: usize = 4;
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = envs,
        .capacity = 32,
        .pushes = pushes,
    });
    defer fleet.deinit();
    var seen: WatchedPushesSeen = .{ .settled = 0, .came_back = 0, .watched_steps = 0, .pushed_while_watched = 0 };
    var watched_before: [envs]u32 = undefined;
    var segments_before: [envs]u32 = undefined;
    for (0..400) |_| {
        @memcpy(&watched_before, fleet.watched_push_left[0..envs]);
        @memcpy(&segments_before, fleet.segment[0..envs]);
        _ = fleet.step(setup.actions_buffer);
        for (0..envs) |env| {
            // A watch with more than this step left went on through it - unless the step ended it early.
            const watch_went_on: bool = watched_before[env] > 1 and fleet.watched_push_left[env] > 0;
            if (!watch_went_on) {
                continue;
            }
            seen.watched_steps += 1;
            const was_pushed: bool = fleet.segment[env] != segments_before[env] and !fleet.dones[env];
            seen.pushed_while_watched += @intFromBool(was_pushed);
        }
    }
    seen.settled = fleet.watched_pushes_settled;
    seen.came_back = fleet.watched_pushes_came_back;
    return seen;
}

test "robot_track: a watched push is the only push until it ends - kept where it is gentle, failed where it fells" {
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    // GENTLE PUSHES, a millimetre a second: a watch runs its ten decisions and ends kept - but for the characters
    // that lose their reference unpushed, as this fleet's do now and then. With 20 pushes a second drawn for each
    // character, most of a watch's steps would have pushed it again - none does.
    const gentle: WatchedPushesSeen = try watchedPushesAt(gpa, &setup, 0.001);
    report.print("gentle: {d} settled, {d} came back, {d} watched steps, {d} pushed while watched\n", .{
        gentle.settled,
        gentle.came_back,
        gentle.watched_steps,
        gentle.pushed_while_watched,
    });
    var checks: report.Checks = .{};
    checks.holds(gentle.settled >= 20, "gentle: {d} watches ended, fewer than 20\n", .{gentle.settled});
    const gentle_mostly_kept: bool = gentle.came_back * 4 >= gentle.settled * 3;
    checks.holds(gentle_mostly_kept, "gentle: {d} of {d} watches came back, fewer than three in four\n", .{
        gentle.came_back,
        gentle.settled,
    });
    checks.holds(gentle.watched_steps >= 100, "gentle: {d} steps under a watch, fewer than 100\n", .{
        gentle.watched_steps,
    });
    checks.holds(gentle.pushed_while_watched == 0, "gentle: {d} pushes given during a watch\n", .{
        gentle.pushed_while_watched,
    });
    // PUSHES THAT FELL, 50 m/s: the reference is lost inside the watch and - this fleet keeps no aftermath - the
    // episode ends there: every watch ends failed.
    const felling: WatchedPushesSeen = try watchedPushesAt(gpa, &setup, 50);
    report.print("felling: {d} settled, {d} came back, {d} watched steps, {d} pushed while watched\n", .{
        felling.settled,
        felling.came_back,
        felling.watched_steps,
        felling.pushed_while_watched,
    });
    checks.holds(felling.settled >= 20, "felling: {d} watches ended, fewer than 20\n", .{felling.settled});
    checks.holds(felling.came_back == 0, "felling: {d} watches came back\n", .{felling.came_back});
    try checks.finish();
}

/// The shape of one run of `worldUpdateInARunOfItsOwn`: a kit `kit_steps` long whose world model learns from its first
/// `world_steps`, its windows staged - and so gathered - for `staged_steps` (`ResidentData.stageStarts`), and each
/// window's steps counted to `counted_steps` (`LatentKit.world_counted_at`; null: every step).
const KitRunShape = struct {
    kit_steps: u32,
    world_steps: u32,
    staged_steps: u32,
    counted_steps: ?u32 = null,
};

/// The setup's fleet made afresh, with the replay a run of `worldUpdateInARunOfItsOwn` needs: four characters, room for
/// 128 steps. Made the same way every time, it steps the same way every time.
fn remakeFleet(gpa: Allocator, setup: *FleetSetup) !void {
    const model: *rbt.Model = &setup.imported.model;
    const fresh: *track.Fleet = try track.Fleet.init(gpa, model, &.{&setup.clip}, .{ .envs = 4, .capacity = 128 });
    setup.fleet.deinit();
    setup.fleet = fresh;
}

/// ONE WORLD-MODEL UPDATE ON GATHERED WINDOWS, IN A RUN OF ITS OWN, for comparing kits of different shapes (`shape`).
/// CPU pipes of one module share the module's buffers - the CPU twin's arrays are static - so two kits on two pipes
/// would read each other's numbers. A run therefore re-establishes everything it reads: the fleet made afresh and
/// stepped 80 times (the same steps in every run), its tables and ring, the normaliser, the weights, and the gradients
/// and Adam's moments at zero - over activations filled with NaN first, so a number the run did not write itself
/// poisons its loss. Returns the loss; leaves the world model's weights after the update in `out_weights`, from the
/// world model's first weight, and - given `out_gradients` - its gradients before the update, from the same place.
fn worldUpdateInARunOfItsOwn(
    gpa: Allocator,
    setup: *FleetSetup,
    shape: KitRunShape,
    world: *const latent.LatentWorld,
    starts: []const Start,
    out_weights: []f32,
    out_gradients: ?[]f32,
) !f32 {
    const rows: u32 = @intCast(starts.len);
    const hidden: u32 = 16;
    const f: u32 = setup.features;
    try remakeFleet(gpa, setup);
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) =
        try .init(&host, f, setup.references, setup.actions, hidden, rows, shape.kit_steps, f, 16);
    kit.world_steps = shape.world_steps;
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    host.element_count = resident.end;
    // Every buffer the run reads, set by the run: NaN in the activations, zeros in the gradients and moments.
    const poison: []f32 = try gpa.alloc(f32, @max(resident.end, kit.dtotal));
    defer gpa.free(poison);
    @memset(poison, nan(f32));
    host.uploadAt(.acts, 0, poison[0..resident.end]);
    @memset(poison, 0.0);
    host.uploadAt(.dacts, 0, poison[0..kit.dtotal]);
    const packed_weights: []f32 = try gpa.alloc(f32, kit.param_count);
    defer gpa.free(packed_weights);
    @memset(packed_weights, 0.0);
    host.upload(.grads, packed_weights);
    host.upload(.adam_m, packed_weights);
    host.upload(.adam_v, packed_weights);
    kit.packWeights(world.params, packed_weights);
    host.upload(.params, packed_weights);
    _ = try resident.uploadTables(fleet);
    resident.uploadNormalizer(world.norm);
    for (0..80) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    // Each window's steps counted as the shape says, staged beside its start.
    const counted_starts: []Start = try gpa.dupe(Start, starts);
    defer gpa.free(counted_starts);
    for (counted_starts) |*start| {
        start.counted_steps = shape.counted_steps;
    }
    resident.stageStarts(counted_starts, 0, shape.staged_steps);
    resident.gather(kit, 0);
    if (shape.counted_steps != null) {
        kit.world_counted_at = resident.countedAt(0);
    }
    kit.forwardRecorded();
    kit.cutWindows();
    kit.loss();
    const loss: f32 = (host.readLatest(.loss) orelse return error.NoReadback)[0];
    kit.backward();
    if (out_gradients) |gradients_out| {
        const gradients: []const f32 = host.readLatest(.grads) orelse return error.NoReadback;
        @memcpy(gradients_out, gradients[kit.w1..][0..gradients_out.len]);
    }
    kit.adamStep(1.0e-3, 1, _f32(kit.world_steps));
    const weights: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    @memcpy(out_weights, weights[kit.w1..][0..out_weights.len]);
    return loss;
}

test "robot_latent_kit: the world model's window inside a longer kit - its update is the short kit's, to the bit" {
    // Three runs on the same fleet's data, from the same weights and the same starts, one world model update each:
    //
    //     short            a kit 8 steps long, its windows staged at 8
    //     long             a kit 32 long - the policy's horizon - its world model's window 8, its windows staged at 32
    //     long, staged 8   the same long kit, its windows staged for the world model's 8 alone: its gather reads 8
    //
    // The same loss, and the same weights after the update, number for number, in all three: the world model's update
    // in the long kit is the short kit's, and needs no more of a window than its own. Each run is a run of its own
    // (`worldUpdateInARunOfItsOwn`): the CPU twin's buffers are shared.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const rows: u32 = 4;
    const world_window: u32 = 8;
    const horizon: u32 = 32;
    // The fleet's 80 steps once more, for the world model's starting weights and the windows' starts: every run makes
    // its own fleet, stepped the same way.
    try remakeFleet(gpa, &setup);
    for (0..80) |_| {
        _ = setup.fleet.step(setup.actions_buffer);
    }
    const world: *latent.LatentWorld = try .init(gpa, setup.fleet, .{
        .hidden = 16,
        .steps = world_window,
        .batch = rows,
    });
    defer world.deinit(gpa);
    var generator: Random.DefaultPrng = .init(23);
    var starts: [rows]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = setup.fleet.replay.sampleWindow(generator.random(), horizon) orelse
            return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    const shapes = [3]KitRunShape{
        .{ .kit_steps = world_window, .world_steps = world_window, .staged_steps = world_window },
        .{ .kit_steps = horizon, .world_steps = world_window, .staged_steps = horizon },
        .{ .kit_steps = horizon, .world_steps = world_window, .staged_steps = world_window },
    };
    // The world model's weights - the same layout in every kit - and where they start (`packWeights`).
    var probe_host: compute_host.Compute(zn_mlp) = .initCpu();
    const f: u32 = setup.features;
    const probe_kit: LatentKit(zn_mlp) =
        try .init(&probe_host, f, setup.references, setup.actions, 16, rows, world_window, f, 16);
    const weights_per_run: usize = probe_kit.param_count;
    const starting_weights: []f32 = try gpa.alloc(f32, weights_per_run);
    defer gpa.free(starting_weights);
    probe_kit.packWeights(world.params, starting_weights);
    const all_weights: []f32 = try gpa.alloc(f32, shapes.len * weights_per_run);
    defer gpa.free(all_weights);
    var losses: [shapes.len]f32 = undefined;
    for (shapes, &losses, 0..) |shape, *loss, run| {
        const run_weights: []f32 = all_weights[run * weights_per_run ..][0..weights_per_run];
        loss.* = try worldUpdateInARunOfItsOwn(gpa, &setup, shape, world, &starts, run_weights, null);
    }
    const short_weights: []const f32 = all_weights[0..weights_per_run];
    try expect(isFinite(losses[0]));
    for (1..shapes.len) |run| {
        try expectEqual(losses[0], losses[run]);
        const run_weights: []const f32 = all_weights[run * weights_per_run ..][0..weights_per_run];
        try expectEqualSlices(f32, short_weights, run_weights);
    }
    // And the update moved them: the comparison is not of untouched copies.
    var moved: usize = 0;
    for (short_weights, starting_weights) |weight, starting_weight| {
        moved += @intFromBool(weight != starting_weight);
    }
    try expect(moved > 0);
}

test "robot_latent_kit: windows cut after 5 counted steps learn as windows of 5 do - the gradient, to the bit" {
    // Two runs on the same fleet's data, from the same weights and the same starts, one world model update each
    // (`worldUpdateInARunOfItsOwn`):
    //
    //     cut     a kit of 8 steps, every window's steps counted to 5 (`LatentKit.world_counted_at`): the rollout
    //             runs on through steps 6 to 8, and `cutWindows` gives those steps their records
    //     short   the same kit, its world model's window 5
    //
    // The world model's gradients are the same, number for number: the cut steps add exactly nothing to the loss's
    // gradient, through themselves or back through the steps before them. And the loss over the cut kit's 8 steps is
    // the short kit's over 5 times 5 / 8 - the same squared errors, the cut ones 0, over more steps.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const rows: u32 = 4;
    const window: u32 = 8;
    const counted: u32 = 5;
    try remakeFleet(gpa, &setup);
    for (0..80) |_| {
        _ = setup.fleet.step(setup.actions_buffer);
    }
    const world: *latent.LatentWorld = try .init(gpa, setup.fleet, .{ .hidden = 16, .steps = window, .batch = rows });
    defer world.deinit(gpa);
    var generator: Random.DefaultPrng = .init(29);
    var starts: [rows]Start = undefined;
    for (&starts) |*start| {
        const drawn: track.Replay.Window = setup.fleet.replay.sampleWindow(generator.random(), window) orelse
            return error.NoData;
        start.* = .{ .env = @intCast(drawn.env), .index = drawn.first };
    }
    const shapes = [2]KitRunShape{
        .{ .kit_steps = window, .world_steps = window, .staged_steps = window, .counted_steps = counted },
        .{ .kit_steps = window, .world_steps = counted, .staged_steps = window },
    };
    var probe_host: compute_host.Compute(zn_mlp) = .initCpu();
    const f: u32 = setup.features;
    const probe_kit: LatentKit(zn_mlp) =
        try .init(&probe_host, f, setup.references, setup.actions, 16, rows, window, f, 16);
    const numbers_per_run: usize = probe_kit.param_count;
    const numbers: []f32 = try gpa.alloc(f32, 2 * shapes.len * numbers_per_run);
    defer gpa.free(numbers);
    var losses: [shapes.len]f32 = undefined;
    for (shapes, &losses, 0..) |shape, *loss, run| {
        const run_weights: []f32 = numbers[2 * run * numbers_per_run ..][0..numbers_per_run];
        const run_gradients: []f32 = numbers[(2 * run + 1) * numbers_per_run ..][0..numbers_per_run];
        loss.* = try worldUpdateInARunOfItsOwn(gpa, &setup, shape, world, &starts, run_weights, run_gradients);
    }
    const cut_gradients: []const f32 = numbers[numbers_per_run..][0..numbers_per_run];
    const short_gradients: []const f32 = numbers[3 * numbers_per_run ..][0..numbers_per_run];
    var checks: report.Checks = .{};
    checks.holds(isFinite(losses[0]) and losses[1] > 0, "the losses {d} and {d}\n", .{ losses[0], losses[1] });
    var differing: usize = 0;
    var moving: usize = 0;
    for (cut_gradients, short_gradients) |cut_gradient, short_gradient| {
        differing += @intFromBool(cut_gradient != short_gradient);
        moving += @intFromBool(short_gradient != 0);
    }
    checks.holds(differing == 0, "{d} of {d} gradients differ between the cut windows and the short\n", .{
        differing,
        numbers_per_run,
    });
    checks.holds(moving > 0, "no gradient at all: nothing was compared\n", .{});
    const step_share: f32 = _f32(counted) / _f32(window);
    const loss_ratio_holds: bool = @abs(losses[0] - losses[1] * step_share) <= 1e-6 * losses[1];
    checks.holds(loss_ratio_holds, "the cut loss {d}, the short loss {d} times 5 / 8 is {d}\n", .{
        losses[0],
        losses[1],
        losses[1] * step_share,
    });
    try checks.finish();
}

/// ONE POLICY UPDATE ON GATHERED WINDOWS, IN A RUN OF ITS OWN, for the reasons and in the way of
/// `worldUpdateInARunOfItsOwn`: the policy stepped with the kit's own Adam, or (`clipped`) through the clipped
/// optimiser with the learner's default settings - no length bound (the largest float, so the factor is exactly 1), no
/// element bound, Adam's 0.999. The run makes its fleet afresh and steps it 24 times, and starts from
/// `starting_weights` - the world model's, then the policy's - with zero gradients and moments, over activations
/// filled with NaN. Leaves the policy's weights after the update in `out_policy_weights`.
fn policyUpdateInARunOfItsOwn(
    gpa: Allocator,
    setup: *FleetSetup,
    clipped: bool,
    world: *const latent.LatentWorld,
    starting_weights: []const f32,
    starts: []const Start,
    out_policy_weights: []f32,
) !void {
    const rows: u32 = @intCast(starts.len);
    const hidden: u32 = 16;
    const steps: u32 = 8;
    const f: u32 = setup.features;
    try remakeFleet(gpa, setup);
    const fleet: *track.Fleet = setup.fleet;
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    var kit: LatentKit(zn_mlp) = try .init(&host, f, setup.references, setup.actions, hidden, rows, steps, f, 16);
    var resident: ResidentData(zn_mlp) = try .init(gpa, &host, fleet, kit.total, rows, 2, kit.steps);
    defer resident.deinit();
    var layout: kit_mlp.KitLayout = .{
        .acts_floats = resident.end,
        .params_floats = kit.p_at + kit.policy_count,
        .dacts_floats = kit.dtotal,
    };
    if (clipped) {
        kit.policy_optimizer = kit_mlp.ClippedAdam.reserve(&layout, kit.p_at, kit.policy_count);
        kit.policy_optimizer_settings = .{
            .gradient_clip = zm.floatMax(f32),
            .element_clip = 0,
            .beta1 = LatentKit(zn_mlp).beta1,
            .beta2 = 0.999,
        };
    }
    layout.requireFitsKit(zn_mlp);
    host.element_count = layout.acts_floats;
    // Every buffer the run reads, set by the run: NaN in the activations, zeros in the gradients and moments.
    const poison: []f32 = try gpa.alloc(f32, @max(layout.acts_floats, layout.dacts_floats, layout.params_floats));
    defer gpa.free(poison);
    @memset(poison, nan(f32));
    host.uploadAt(.acts, 0, poison[0..layout.acts_floats]);
    @memset(poison, 0.0);
    host.uploadAt(.dacts, 0, poison[0..layout.dacts_floats]);
    host.upload(.grads, poison[0..layout.params_floats]);
    host.upload(.adam_m, poison[0..layout.params_floats]);
    host.upload(.adam_v, poison[0..layout.params_floats]);
    host.upload(.params, starting_weights);
    _ = try resident.uploadTables(fleet);
    resident.uploadNormalizer(world.norm);
    for (0..24) |_| {
        _ = fleet.step(setup.actions_buffer);
        resident.appendLatest(fleet);
    }
    resident.stageStarts(starts, 0, steps);
    resident.gather(kit, 0);
    kit.policyTrainStep(3.0e-4, 1);
    const weights: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    @memcpy(out_policy_weights, weights[kit.p_at..][0..out_policy_weights.len]);
}

test "robot_latent_kit: the policy's clipped optimiser with nothing to bound - the plain Adam's weights, to the bit" {
    // Two runs on the same fleet's data, from the same weights, on windows from the same starts, each a run of its own
    // (`policyUpdateInARunOfItsOwn`): one steps its policy with the kit's own Adam; the other through the clipped
    // optimiser with the learner's default settings, which bound nothing. After one policy update, every policy
    // weight the same: the clipped path is the plain one when it bounds nothing.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const rows: u32 = 4;
    const hidden: u32 = 16;
    const steps: u32 = 8;
    // The fleet's 24 steps once more, for the world model's weights and the windows' starts: every run makes its own
    // fleet, stepped the same way.
    try remakeFleet(gpa, &setup);
    for (0..24) |_| {
        _ = setup.fleet.step(setup.actions_buffer);
    }
    const world: *latent.LatentWorld = try .init(gpa, setup.fleet, .{
        .hidden = hidden,
        .steps = steps,
        .batch = rows,
    });
    defer world.deinit(gpa);
    // The same weights in both: the world model's, and a policy's from a fixed stream - laid out as a kit of the runs'
    // shape lays them out.
    var probe_host: compute_host.Compute(zn_mlp) = .initCpu();
    const f: u32 = setup.features;
    const probe_kit: LatentKit(zn_mlp) =
        try .init(&probe_host, f, setup.references, setup.actions, hidden, rows, steps, f, 16);
    const starting_weights: []f32 = try gpa.alloc(f32, probe_kit.p_at + probe_kit.policy_count);
    defer gpa.free(starting_weights);
    @memset(starting_weights, 0);
    probe_kit.packWeights(world.params, starting_weights[0..probe_kit.param_count]);
    var generator: Random.DefaultPrng = .init(41);
    for (starting_weights[probe_kit.p_at..]) |*weight| {
        weight.* = 0.1 * generator.random().floatNorm(f32);
    }
    var starts: [rows]Start = undefined;
    for (&starts) |*start| {
        const window: track.Replay.Window = setup.fleet.replay.sampleWindow(generator.random(), steps) orelse
            return error.NoData;
        start.* = .{ .env = @intCast(window.env), .index = window.first };
    }
    const plain_weights: []f32 = try gpa.alloc(f32, probe_kit.policy_count);
    defer gpa.free(plain_weights);
    const clipped_weights: []f32 = try gpa.alloc(f32, probe_kit.policy_count);
    defer gpa.free(clipped_weights);
    try policyUpdateInARunOfItsOwn(gpa, &setup, false, world, starting_weights, &starts, plain_weights);
    try policyUpdateInARunOfItsOwn(gpa, &setup, true, world, starting_weights, &starts, clipped_weights);
    for (plain_weights) |weight| {
        try expect(isFinite(weight));
    }
    try expectEqualSlices(f32, plain_weights, clipped_weights);
    var moved: usize = 0;
    for (plain_weights, starting_weights[probe_kit.p_at..]) |after, before| {
        moved += @intFromBool(after != before);
    }
    try expect(moved > 0);
}

test "robot_track: the reset curriculum - starts toward low-return bins by SuperMimic's mixture, uniform without" {
    // The get-up pages' 5 s clip in bins of a second, at 60 Hz. One bin losing its reference once a second (a rate of
    // 1/60 per step), the others never: of 20,000 starts the uniform half lands in it 60 / 298 of the time, the hard
    // draws e^5 / (e^5 + 4) = 0.974 of theirs, and the long-run draws - weights accumulated from the hard draws'
    // shares, so the same shape - 0.974 of theirs: 0.5 x 0.201 + 0.4 x 0.974 + 0.1 x 0.974 = 0.588; each other bin
    // about a quarter of the rest. On the absolute scale, bins that differ by noise weigh nearly the same: the others
    // losing it once in a hundred seconds changes the share by under a hundredth. Without a curriculum the starts are
    // the old ones, draw for draw. And stepping a falling fleet gives its visited bins running failure rates, every
    // one within [0, 1].
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    // Without a curriculum: a frame uniform below the last start, one counter-based draw (`rbt.drawBelow`) for the
    // character's episode - the same draw however often it is asked, and a new one for each new episode.
    const plain_fleet: *track.Fleet = setup.fleet;
    const last_start: u32 = @intCast(setup.clip.frame_count - 2);
    for (0..50) |episode_step| {
        plain_fleet.episode_numbers[0] = @intCast(episode_step + 1);
        const episode: u32 = plain_fleet.episode_numbers[0];
        const expected: usize = 1 + rbt.drawBelow(plain_fleet.draw_seed, 0, episode, .start_frame, 0, last_start);
        try expectEqual(expected, plain_fleet.drawStartFrame(0, 0));
        try expectEqual(expected, plain_fleet.drawStartFrame(0, 0));
    }
    // With one.
    setup.fleet.deinit();
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 32,
        .curriculum = .{ .bin_seconds = 1.0 },
    });
    const fleet: *track.Fleet = setup.fleet;
    try expectEqual(@as(usize, 2), fleet.bins_start.len);
    const bin_count: usize = fleet.bins_start[1];
    try expectEqual(@as(usize, 5), bin_count);
    const frames_per_bin: usize = 60;
    // Every bin's return estimate high but bin 2's: SuperMimic's mixture draws bin 2 with 0.1 (its uniform half) plus
    // 0.5 times its softmax share, exp(0) over exp(0) + 4 exp(-25 * 100 / 500) - 0.587 - and each other bin 0.103. The
    // long-run average follows the softmax exactly here (the returns never change), so its tenth is the softmax's.
    @memset(fleet.bin_returns, 100.0);
    fleet.bin_returns[2] = 0.0;
    @memset(fleet.bin_history_weights, 0);
    // One round of the curriculum, as a step with starts makes it: the softmax of these returns, folded into an empty
    // history - which then follows the softmax exactly.
    fleet.refreshStartBins();
    var counts: [5]u32 = @splat(0);
    const draws: u32 = 20000;
    for (0..draws) |draw| {
        // A new episode for each draw: its own counter-based numbers.
        fleet.episode_numbers[0] = @intCast(draw + 1);
        const frame: usize = fleet.drawStartFrame(0, 0);
        counts[@min(frame / frames_per_bin, 4)] += 1;
    }
    const hard_bin_share: f32 = _f32(counts[2]) / _f32(draws);
    try expectApproxEqAbs(@as(f32, 0.587), hard_bin_share, 0.02);
    for (counts, 0..) |count, bin| {
        if (bin == 2) {
            continue;
        }
        try expectApproxEqAbs(@as(f32, 0.103), _f32(count) / _f32(draws), 0.02);
    }
    // Stepping a fleet that falls: its finished episodes fold their returns into their start bins - finite, some moved.
    @memset(fleet.bin_returns, 0);
    for (0..300) |_| {
        _ = fleet.step(setup.actions_buffer);
    }
    var updated_bins: usize = 0;
    for (fleet.bin_returns) |bin_return| {
        const is_finite: bool = bin_return == bin_return and @abs(bin_return) < 1.0e30;
        try expect(is_finite);
        updated_bins += @intFromBool(bin_return != 0);
    }
    try expect(updated_bins > 0);
}

test "robot_track: the physics on four threads - the same characters as on one, to the bit" {
    // Two fleets of eight characters on the same clip and seed, stepped with the same random actions: one steps every
    // character's physics in one loop, the other in four tasks on a pool of threads. Every random draw stays on the
    // calling thread in the characters' order, and a character's step touches only its own data, world and bridge
    // and its task's scratch - so after 120 steps, restarts among them, every character's position and velocity and
    // every episode's end are the same in both, to the bit.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    setup.fleet.deinit();
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{ .envs = 8, .capacity = 32 });
    const one_thread: *track.Fleet = setup.fleet;
    const four_threads: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 8,
        .capacity = 32,
        .physics_threads = 4,
    });
    defer four_threads.deinit();
    var threaded: Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    four_threads.physics_io = threaded.io();
    const action_count: usize = track.actionSize(m) * 8;
    const actions: []f32 = try gpa.alloc(f32, action_count);
    defer gpa.free(actions);
    var generator: Random.DefaultPrng = .init(77);
    var restarts: usize = 0;
    // And what makes the threads safe, checked on any machine: no step allocates from the fleet's shared arena, which
    // is not safe on two threads - each character's world, data and bridge allocate from an arena of their own.
    const shared_capacity_before: usize = four_threads.arena.queryCapacity();
    for (0..120) |_| {
        for (actions) |*action| {
            action.* = generator.random().float(f32) * 2 - 1;
        }
        _ = one_thread.step(actions);
        _ = four_threads.step(actions);
        for (0..8) |env| {
            try expectEqualSlices(f32, one_thread.data[env].joint_positions, four_threads.data[env].joint_positions);
            try expectEqualSlices(f32, one_thread.data[env].joint_velocities, four_threads.data[env].joint_velocities);
            try expectEqual(one_thread.dones[env], four_threads.dones[env]);
            try expectEqual(one_thread.failures[env], four_threads.failures[env]);
            restarts += @intFromBool(one_thread.dones[env]);
        }
    }
    try expect(restarts > 0);
    try expectEqual(shared_capacity_before, four_threads.arena.queryCapacity());
}

test "robot_track: a return - back on the reference, the episode goes on; never back, it ends with its aftermath" {
    // Two characters tracking with the servo, an aftermath of 60 steps and returns after 8 steps holding the
    // reference again. Both roots are moved a metre sideways - past the failure rule's 0.6 m - and both lose the
    // reference: two failures, two aftermaths, no episode ended. Then, before each step, character 0 is put back on its
    // reference: it holds it 8 steps in a row and has RETURNED - its episode goes on, the fleet counts one return of 8
    // steps. Character 1 is moved a metre off before each step: it never returns, and its episode ends on the step its
    // aftermath runs out, with no second failure counted. Character 0 is held on its reference to the end - after its
    // return too - so the test reads the rule, never how long the servo alone keeps a character up, which the physics
    // decides and which can be shorter than the aftermath that remains.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    setup.fleet.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const aftermath_steps: u32 = 60;
    const return_steps: u32 = 8;
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 2,
        .capacity = 64,
        .max_steps = 10_000,
        .aftermath_steps = aftermath_steps,
        .return_steps = return_steps,
    });
    const fleet: *track.Fleet = setup.fleet;
    const actions: []f32 = setup.actions_buffer[0 .. track.actionSize(m) * 2];
    @memset(actions, 0);
    for (0..4) |_| {
        _ = fleet.step(actions);
    }
    try expect(!fleet.failures[0] and !fleet.failures[1]);
    const root_len: usize = setup.clip.nq - m.coordinate_count;
    // Both off by a metre: lost.
    for (0..2) |env| {
        fleet.data[env].joint_positions[0] += 1.0;
        fleet.data[env].stage = .stale;
    }
    _ = fleet.step(actions);
    try expect(fleet.failures[0] and fleet.failures[1]);
    try expect(!fleet.dones[0] and !fleet.dones[1]);
    var returned_at: ?u32 = null;
    var ended_at: ?u32 = null;
    var step_after_loss: u32 = 1;
    while (step_after_loss <= aftermath_steps) : (step_after_loss += 1) {
        // Character 0 onto its reference, character 1 a metre off it.
        const frame_of_0: usize = fleet.frame[0];
        @memcpy(fleet.data[0].joint_positions, setup.clip.pose(frame_of_0)[root_len..]);
        @memset(fleet.data[0].joint_velocities, 0);
        fleet.data[0].stage = .stale;
        const frame_of_1: usize = fleet.frame[1];
        @memcpy(fleet.data[1].joint_positions, setup.clip.pose(frame_of_1)[root_len..]);
        fleet.data[1].joint_positions[0] += 1.0;
        @memset(fleet.data[1].joint_velocities, 0);
        fleet.data[1].stage = .stale;
        _ = fleet.step(actions);
        try expect(!fleet.failures[0] and !fleet.failures[1]);
        if (fleet.returned[0]) {
            try expect(returned_at == null);
            returned_at = step_after_loss;
            try expect(!fleet.dones[0]);
        }
        try expect(!fleet.returned[1]);
        if (fleet.dones[1]) {
            ended_at = step_after_loss;
            break;
        }
    }
    try expectEqual(@as(?u32, return_steps), returned_at);
    try expectEqual(@as(?u32, aftermath_steps), ended_at);
    try expectEqual(@as(u64, 1), fleet.returns);
    try expectEqual(@as(u64, return_steps), fleet.return_steps_sum);
}

test "robot_track: windows inside returns, and starts in trouble" {
    // A fleet of falling characters (no actions) with an aftermath: windows drawn `after_loss` all start on a record
    // after a loss, those drawn `before_loss` never do. Then STARTS IN TROUBLE: with every start pushed and no
    // schedule, each of the fleet's first starts is pushed; with a schedule that has not begun, none is.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    setup.fleet.deinit();
    const m: *rbt.Model = &setup.imported.model;
    setup.fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 256,
        .aftermath_steps = 40,
        .return_steps = 8,
    });
    const fleet: *track.Fleet = setup.fleet;
    for (0..240) |_| {
        _ = fleet.step(setup.actions_buffer);
    }
    var generator: Random.DefaultPrng = .init(11);
    var after_loss_drawn: usize = 0;
    for (0..64) |_| {
        if (fleet.replay.sampleWindowStarting(generator.random(), 8, .after_loss)) |window| {
            try expect(fleet.replay.afterLossAt(window.env, window.first));
            after_loss_drawn += 1;
        }
        if (fleet.replay.sampleWindowStarting(generator.random(), 8, .before_loss)) |window| {
            try expect(!fleet.replay.afterLossAt(window.env, window.first));
        }
    }
    try expect(after_loss_drawn > 0);
    // Starts in trouble: every start pushed, no schedule - the fleet's four first starts are four pushes.
    const in_trouble: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 32,
        .pushes = .{ .speed_min = 0.5, .speed_max = 2.0, .start_share = 1 },
    });
    defer in_trouble.deinit();
    try expectEqual(@as(u64, 4), in_trouble.pushes_given);
    try expectApproxEqAbs(@as(f64, 4 * 2.0), in_trouble.push_speed_sum, 1e-6);
    // A top still closed - a line full at hour 3, the fleet told no hours: no start in trouble.
    const not_yet: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 32,
        .pushes = .{ .speed_min = 0.5, .speed_max = 2.0, .start_share = 1, .full_hours = 3 },
    });
    defer not_yet.deinit();
    try expectEqual(@as(u64, 0), not_yet.pushes_given);
}

/// THE FLEET's CURRICULUM GIVEN TO THE TWIN, as a trainer's host gives a device its bins before a run's first decision
/// (`robotgpu.CpuTwin.setStartBins`): every bin's return, softmax share, long-run weight and failure rate as the fleet
/// holds them now, and each clip's mixture as running sums (`Fleet.startBinRunningSums`), which a reset's start draw
/// reads (`begin_reset`). From then on the twin folds its own episodes and refreshes its bins itself
/// (`curriculum_round`). `running_sums` is scratch, one number per bin of the fleet.
fn giveTwinStartBins(
    fleet: *const track.Fleet,
    twin: robotgpu.CpuTwin,
    running_sums: []f32,
) void {
    fleet.startBinRunningSums(running_sums);
    const bins: robotgpu.StartBins = .{
        .returns = fleet.bin_returns,
        .softmax = fleet.bin_softmax,
        .long_run_weights = fleet.bin_history_weights,
        .failure_rates = fleet.bin_failure_rates,
        .running_sums = running_sums,
    };
    twin.setStartBins(bins);
}

/// WHERE A FLEET AND THE DEVICE's TWIN FIRST DIFFER, named: one quantity of one world, compared number by number by
/// bit pattern (a negative zero is not a positive one), the first difference printed with the decision, the world, the
/// quantity's name, the index and both values - so a mismatch says what it is the moment it appears.
pub fn expectWorldNumbersAlike(
    name: []const u8,
    decision: usize,
    env: usize,
    fleet_numbers: []const f32,
    twin_numbers: []const f32,
) !void {
    for (fleet_numbers, twin_numbers, 0..) |fleet_number, twin_number, index| {
        const fleet_bits: u32 = @bitCast(fleet_number);
        const twin_bits: u32 = @bitCast(twin_number);
        if (fleet_bits != twin_bits) {
            report.failure("\nworlds differ at decision {d}, world {d}: {s}[{d}] fleet {d} twin {d}\n", .{
                decision,
                env,
                name,
                index,
                fleet_number,
                twin_number,
            });
            return error.WorldsDiffer;
        }
    }
}

/// `expectWorldNumbersAlike` for one count.
fn expectWorldCountAlike(
    name: []const u8,
    decision: usize,
    env: usize,
    fleet_count: u32,
    twin_count: u32,
) !void {
    if (fleet_count != twin_count) {
        report.failure("\nworlds differ at decision {d}, world {d}: {s} fleet {d} twin {d}\n", .{
            decision,
            env,
            name,
            fleet_count,
            twin_count,
        });
        return error.WorldsDiffer;
    }
}

/// EVERY WORLD ARRAY OF THE DEVICE, CLASSIFIED against the CPU fleet - so none is forgotten by `adoptFleet` and
/// `expectWorldsAlike`. Each array of `robotgpu.WorldStateLayout` and `robotgpu.WorldIntegersLayout` is named in
/// exactly one list below; an array in no list, or a name in a list that no layout has, is a compile error - a new
/// array must be classified when it is added.
const WorldArrayClasses = struct {
    /// What a character carries from one decision to the next: copied by `adoptFleet`, compared by
    /// `expectWorldsAlike`.
    const carried = [_][]const u8{
        "joint_positions",
        "warmstart_accelerations",
        "activations",
        "joint_velocities",
        "applied_actions",
        "previous_actions",
        "world_clip",
        "world_frame",
        "reference_origin",
        "reference_steps",
        "reference_speed",
        "reference_phase",
        "reference_placement",
        "blend_trajectory",
        "blend_leaving_speed",
        "blend_steps",
        "blend_leaving_clip",
        "blend_leaving_origin",
        "blend_leaving_steps",
        "follows_way",
        "home_clip",
        "home_origin",
        "home_steps",
        "home_speed",
        "home_placement",
        "episode_numbers",
        "episode_steps",
        "episode_decisions",
        "aftermath_steps_left",
        "return_streaks",
        "steps_since_loss",
        "watched_push_left",
        "start_bins",
        "episode_discounted_returns",
        "episode_discount_powers",
        "episode_reward_sums",
    };
    /// Compared, composed: the episode's flags, which the fleet keeps in several fields of its own (failed,
    /// returned, in an aftermath, done, how it ended) - `expectWorldsAlike` composes them as the device's judgement
    /// sets its bits and compares every flag but the aftermath's beginning, which the fleet does not keep.
    const compared_composed = [_][]const u8{"episode_flags"};
    /// A decision's results: compared after a whole decision, never copied (`ComparedMoment.after_a_decision`).
    const decision_results = [_][]const u8{
        "rewards",              "super_mimic_rewards",  "observations",  "tracking_errors",
        "super_mimic_tracking", "termination_rule",     "effort_energy", "effort_torque_squares",
        "return_gaps",          "home_tracking_errors",
    };
    /// The decision's given action: the fleet keeps no asked action, so its caller compares it (the closed loop,
    /// against the trainer's slots).
    const compared_by_caller = [_][]const u8{"actions"};
    /// The device's own scratch, with no counterpart in the fleet - the return's length among it: the fleet only adds
    /// each length into a sum for its log, keeping none per character; the loss fractions the teacher's planners
    /// are chosen by; the flow's corrections, which the fleet folds into its raw action at once; and the decision's
    /// physics steps taken, which the fleet's step counts in a local of its own (`decision_steps`). The learner's
    /// records are here too, with each decision re-expressed as a pose command for its pose record, as it was taken
    /// and without its exploration's noise (`aimed_pose_commands`, `clean_chosen_actions`, `clean_actions`,
    /// `clean_pose_commands`, `pose_records`): the fleet keeps a record's source in
    /// its replay, and the rows are compared where they are packed (`expectTwinRecordRowsAreTheHosts`). And the
    /// action before each decision as the policy reads one (`tracker_actions`), made again from `actions` with the
    /// policy's inputs: the fleet's host makes it where its judge asks (`Fleet.trackerOffsetsOfCommands`).
    const twin_scratch = [_][]const u8{
        "policy_inputs",   "chosen_actions",         "body_lowest_points",      "return_lengths",
        "records",         "copy_source",            "candidate_scores",        "candidate_discount_powers",
        "candidate_lost",  "plan_knots",             "candidate_potentials",    "plan_following",
        "loss_fraction",   "previous_loss_fraction", "flow_corrections",        "plan_offsets",
        "trouble_errors",  "blended_reference_now",  "blended_reference_ahead", "way_command",
        "way_clip",        "way_frame",              "way_speed",               "way_trajectory",
        "decision_steps",  "aimed_pose_commands",    "clean_pose_commands",     "pose_records",
        "tracker_actions", "clean_chosen_actions",   "clean_actions",           "policy_actions_before",
    };
    /// Recomputed within every step from the carried state: the physics' intermediates, and the solver's integers.
    const recomputed_each_step = [_][]const u8{
        "joint_accelerations",                 "velocity_changes",           "damped_mass_factor",
        "damped_mass_factor_inverse_diagonal", "smooth_joint_accelerations", "applied_joint_forces",
        "servo_targets",                       "servo_target_velocities",    "servo_errors",
        "servo_accelerations",                 "bias_joint_forces",          "passive_joint_forces",
        "actuator_joint_forces",               "smooth_joint_forces",        "controls",
        "activation_rates",                    "actuator_forces",            "actuator_lengths",
        "actuator_velocities",                 "body_positions",             "body_orientations",
        "body_centres_of_mass",                "joint_anchors",              "joint_axes",
        "subtree_centres_of_mass",             "body_inertias",              "composite_inertias",
        "body_velocities",                     "body_bias_accelerations",    "subtree_bias_forces",
        "dof_axes",                            "dof_axis_rates",             "geom_positions",
        "geom_orientations",                   "floor_slot_positions",       "floor_slot_distances",
        "floor_slot_first_tangents",           "floor_slot_second_tangents", "site_positions",
        "site_orientations",                   "mass_matrix",                "mass_factor",
        "mass_factor_inverse_diagonal",        "constraint_joint_forces",    "overflow",
        "limit_candidate_active",              "floor_slot_filled",          "constraint_row_kind",
        "constraint_row_source",               "constraint_row_count",       "constraint_jacobian_dofs",
        "constraint_jacobian_nonzero_count",   "newton_iterations",          "newton_line_evaluations",
        "constraint_row_active",
    };
    /// THE STEP RECORD (nablamimic's N3b): each recorded physics step's start and aim, kept for its backward - compared
    /// with the CPU fleet's window record, step by step, where a recorded decision keeps them
    /// (`expectTwinStepRecordIsTheFleets`); never copied, and nothing a world carries. And Newton's answers it keeps
    /// where the simulator asks (robotgpu_plan.md v9's A5) - the CPU fleet's record keeps none, its walk solving
    /// again: they are checked by the walk itself, the twin's window to the bit with the fleet's
    /// (robot_track_resident_tests' `expectTwinWindowBackwardIsTheFleets`).
    const step_record = [_][]const u8{
        "step_record_positions",      "step_record_velocities",  "step_record_warm_accelerations",
        "step_record_applied_before", "step_record_applied",     "step_record_reference_poses",
        "step_record_row_counts",     "step_record_active_rows", "step_record_accelerations",
        "step_record_joint_forces",   "step_record_row_forces",  "step_record_row_residuals",
        "step_record_row_weights",
    };
    /// THE STEP's BACKWARD (nablamimic's N3b): its own numbers, a dof each - checked against robot.zig's functions
    /// where its kernels are (robotgpu_tests); nothing a world carries, and never copied.
    const step_backward = [_][]const u8{
        "adjoint_velocity_changes",              "adjoint_next_velocities",
        "adjoint_next_position_cotangents",      "adjoint_next_velocity_cotangents",
        "adjoint_position_cotangents",           "adjoint_velocity_cotangents",
        "adjoint_multipliers",                   "adjoint_contact_distance_bars",
        "adjoint_contact_point_bars",            "adjoint_contact_first_tangent_bars",
        "adjoint_contact_second_tangent_bars",   "adjoint_channel_velocities",
        "adjoint_axis_cotangents",               "adjoint_body_wrenches",
        "adjoint_inertia_cotangents",            "adjoint_channel_positions",
        "adjoint_tree_accelerations",            "adjoint_tree_forces",
        "adjoint_force_cotangents",              "adjoint_acceleration_cotangents",
        "adjoint_body_velocity_cotangents",      "adjoint_axis_rate_cotangents",
        "adjoint_damped_solutions",              "adjoint_answer_cotangents",
        "adjoint_mass_accelerations",            "adjoint_hessian",
        "adjoint_servo_multipliers",             "adjoint_servo_mass_multipliers",
        "adjoint_error_cotangents",              "adjoint_target_cotangents",
        "adjoint_target_velocity_cotangents",    "adjoint_stiffness_cotangents",
        "adjoint_applied_cotangents",            "adjoint_given_cotangents",
        "adjoint_chosen_cotangents",             "adjoint_given_before_cotangents",
        "adjoint_body_state_poses",              "adjoint_body_state_motions",
        "decision_record_tracking",              "decision_record_tracking_positions",
        "decision_record_tracking_velocities",   "decision_record_termination",
        "decision_record_termination_positions", "decision_record_termination_velocities",
        "decision_record_ended",                 "decision_record_survivals",
        "decision_record_tracking_weights",      "decision_record_termination_weights",
        "window_choice_gradients",               "stood_positions",
        "stood_velocities",                      "stood_warm_accelerations",
        "stood_applied_actions",                 "decision_record_conditions",
        "decision_record_policy_alone",          "decision_record_chosen",
        "decision_record_given_before",          "decision_record_given",
    };
    const all = carried ++ compared_composed ++ decision_results ++ compared_by_caller ++ twin_scratch ++
        recomputed_each_step ++ step_record ++ step_backward;

    /// How many lists name `name`.
    fn timesNamed(comptime name: []const u8) usize {
        var count: usize = 0;
        for (all) |listed| {
            if (eql(u8, listed, name)) {
                count += 1;
            }
        }
        return count;
    }

    /// Whether either world layout has an array called `name`.
    fn isWorldArray(comptime name: []const u8) bool {
        return @hasField(robotgpu.WorldStateLayout, name) or @hasField(robotgpu.WorldIntegersLayout, name);
    }
};

comptime {
    @setEvalBranchQuota(200_000);
    const layouts = [_]type{ robotgpu.WorldStateLayout, robotgpu.WorldIntegersLayout };
    for (layouts) |Layout| {
        for (@typeInfo(Layout).@"struct".field_names) |field_name| {
            const times: usize = WorldArrayClasses.timesNamed(field_name);
            if (times != 1) {
                @compileError("world array `" ++ field_name ++ "` must be classified exactly once (WorldArrayClasses)");
            }
        }
    }
    for (WorldArrayClasses.all) |listed| {
        if (!WorldArrayClasses.isWorldArray(listed)) {
            @compileError("WorldArrayClasses names `" ++ listed ++ "`, which no world layout has");
        }
    }
}

/// A placement's four numbers, as the device's arrays hold them (robotgpu's `reference_placement`).
fn placementVec(placement: rbt.ReferencePlacement) Vec {
    return .{ placement.turn_z, placement.turn_w, placement.offset_x, placement.offset_y };
}

/// THE FLEET's CARRIED STATE INTO THE TWIN: what each character carries from one decision to the next - its pose and
/// velocities, its filters' actions (over the fleet's action width; the twin's room for the limbs left as it is), its
/// clip, its playhead and the clip time read from it, its placement and its blend, and every counter of its episode,
/// whose numbers key each draw a restart makes.
fn adoptFleet(fleet: *const track.Fleet, twin: robotgpu.CpuTwin) void {
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const width: usize = fleet.action_width;
    for (0..fleet.options.envs) |env| {
        const world: u32 = @intCast(env);
        state.joint_positions.storeAll(world, fleet.data[env].joint_positions);
        state.joint_velocities.storeAll(world, fleet.data[env].joint_velocities);
        state.warmstart_accelerations.storeAll(world, fleet.data[env].warmstart_accelerations);
        state.activations.storeAll(world, fleet.data[env].activations);
        for (0..width) |number| {
            const at: u32 = @intCast(number);
            state.applied_actions.store(world, at, fleet.applied_actions[env * width + number]);
            state.previous_actions.store(world, at, fleet.previous_actions[env * width + number]);
        }
        integers.world_clip.store(world, 0, @intCast(fleet.clip_of[env]));
        integers.world_frame.store(world, 0, fleet.frame[env]);
        const head: rbt.ReferencePlayhead = fleet.playheads[env];
        integers.reference_origin.store(world, 0, head.origin);
        integers.reference_steps.store(world, 0, head.steps);
        state.reference_speed.store(world, 0, head.speed);
        state.reference_phase.store(world, 0, fleet.phase[env]);
        const placement: rbt.ReferencePlacement = fleet.placements[env];
        state.reference_placement.storeVec(world, 0, placementVec(placement));
        const blend: rbt.ReferenceBlend = fleet.blends[env];
        state.blend_trajectory.storeVec(world, 0, placementVec(blend.trajectory));
        state.blend_leaving_speed.store(world, 0, blend.leaving.speed);
        integers.blend_steps.store(world, 0, blend.steps);
        integers.blend_leaving_clip.store(world, 0, blend.leaving_clip);
        integers.blend_leaving_origin.store(world, 0, blend.leaving.origin);
        integers.blend_leaving_steps.store(world, 0, blend.leaving.steps);
        // Home, kept beside a way: its clip and playhead, its placement - never a blend.
        const home_clock: rbt.ReferenceClock = fleet.home_clocks[env];
        integers.follows_way.store(world, 0, @intFromBool(fleet.follows_way[env]));
        integers.home_clip.store(world, 0, @intCast(fleet.home_clips[env]));
        integers.home_origin.store(world, 0, home_clock.head.origin);
        integers.home_steps.store(world, 0, home_clock.head.steps);
        state.home_speed.store(world, 0, home_clock.head.speed);
        state.home_placement.storeVec(world, 0, placementVec(home_clock.placement));
        integers.episode_numbers.store(world, 0, fleet.episode_numbers[env]);
        integers.episode_steps.store(world, 0, fleet.steps[env]);
        integers.episode_decisions.store(world, 0, fleet.episode_decisions[env]);
        integers.aftermath_steps_left.store(world, 0, fleet.aftermath_steps_left[env]);
        integers.return_streaks.store(world, 0, fleet.return_streaks[env]);
        integers.steps_since_loss.store(world, 0, fleet.steps_since_loss[env]);
        integers.watched_push_left.store(world, 0, fleet.watched_push_left[env]);
        integers.start_bins.store(world, 0, @intCast(fleet.start_bins[env]));
        state.episode_discounted_returns.store(world, 0, fleet.episode_discounted_returns[env]);
        state.episode_discount_powers.store(world, 0, fleet.episode_discount_powers[env]);
        state.episode_reward_sums.store(world, 0, fleet.episode_reward_sums[env]);
    }
}

/// When the fleet and the twin are compared: before any decision only what each character carries means anything; after
/// a decision, its results - the rewards - too.
const ComparedMoment = enum { before_any_decision, after_a_decision };

/// THE FLEET AND THE TWIN ALIKE, BETWEEN WHOLE DECISIONS: every carried quantity `adoptFleet` copies, and after a
/// decision its rewards, compared world by world - the first difference named (`expectWorldNumbersAlike`). `decision`
/// labels the report; `scratch` holds one world's longest row.
fn expectWorldsAlike(
    fleet: *const track.Fleet,
    twin: robotgpu.CpuTwin,
    moment: ComparedMoment,
    decision: usize,
    scratch: []f32,
) !void {
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const width: usize = fleet.action_width;
    for (0..fleet.options.envs) |env| {
        const world: u32 = @intCast(env);
        const data: *const rbt.Data = &fleet.data[env];
        const positions: []f32 = scratch[0..data.joint_positions.len];
        state.joint_positions.loadAll(world, positions);
        try expectWorldNumbersAlike("joint_positions", decision, env, data.joint_positions, positions);
        const velocities: []f32 = scratch[0..data.joint_velocities.len];
        state.joint_velocities.loadAll(world, velocities);
        try expectWorldNumbersAlike("joint_velocities", decision, env, data.joint_velocities, velocities);
        const warm_start: []f32 = scratch[0..data.warmstart_accelerations.len];
        state.warmstart_accelerations.loadAll(world, warm_start);
        try expectWorldNumbersAlike("warmstart_accelerations", decision, env, data.warmstart_accelerations, warm_start);
        const activations: []f32 = scratch[0..data.activations.len];
        state.activations.loadAll(world, activations);
        try expectWorldNumbersAlike("activations", decision, env, data.activations, activations);
        const fleet_applied: []const f32 = fleet.applied_actions[env * width ..][0..width];
        const fleet_previous: []const f32 = fleet.previous_actions[env * width ..][0..width];
        for (0..width) |number| {
            const at: u32 = @intCast(number);
            scratch[number] = state.applied_actions.load(world, at);
        }
        try expectWorldNumbersAlike("applied_actions", decision, env, fleet_applied, scratch[0..width]);
        for (0..width) |number| {
            const at: u32 = @intCast(number);
            scratch[number] = state.previous_actions.load(world, at);
        }
        try expectWorldNumbersAlike("previous_actions", decision, env, fleet_previous, scratch[0..width]);
        // Every counter of the character's episode, by name.
        const count_names = [_][]const u8{
            "world_clip",
            "world_frame",
            "reference_origin",
            "reference_steps",
            "blend_steps",
            "blend_leaving_clip",
            "blend_leaving_origin",
            "blend_leaving_steps",
            "episode_numbers",
            "episode_steps",
            "episode_decisions",
            "aftermath_steps_left",
            "return_streaks",
            "steps_since_loss",
            "watched_push_left",
            "start_bins",
        };
        const fleet_blend: rbt.ReferenceBlend = fleet.blends[env];
        const fleet_counts = [_]u32{
            @intCast(fleet.clip_of[env]),
            fleet.frame[env],
            fleet.playheads[env].origin,
            fleet.playheads[env].steps,
            fleet_blend.steps,
            fleet_blend.leaving_clip,
            fleet_blend.leaving.origin,
            fleet_blend.leaving.steps,
            fleet.episode_numbers[env],
            fleet.steps[env],
            fleet.episode_decisions[env],
            fleet.aftermath_steps_left[env],
            fleet.return_streaks[env],
            fleet.steps_since_loss[env],
            fleet.watched_push_left[env],
            @intCast(fleet.start_bins[env]),
        };
        const twin_counts = [_]u32{
            integers.world_clip.load(world, 0),
            integers.world_frame.load(world, 0),
            integers.reference_origin.load(world, 0),
            integers.reference_steps.load(world, 0),
            integers.blend_steps.load(world, 0),
            integers.blend_leaving_clip.load(world, 0),
            integers.blend_leaving_origin.load(world, 0),
            integers.blend_leaving_steps.load(world, 0),
            integers.episode_numbers.load(world, 0),
            integers.episode_steps.load(world, 0),
            integers.episode_decisions.load(world, 0),
            integers.aftermath_steps_left.load(world, 0),
            integers.return_streaks.load(world, 0),
            integers.steps_since_loss.load(world, 0),
            integers.watched_push_left.load(world, 0),
            integers.start_bins.load(world, 0),
        };
        for (count_names, fleet_counts, twin_counts) |name, fleet_count, twin_count| {
            try expectWorldCountAlike(name, decision, env, fleet_count, twin_count);
        }
        // The episode's flags, composed from the fleet's fields as the device's judgement sets them
        // (`judge_episode`): lost, returned, in an aftermath, finished, and ending at the loss - every flag but the
        // aftermath's beginning, the push, a watched push's end and a reference's skip, which the fleet does not keep
        // by character (the push and the watches' ends are compared by `expectTwinPushesAreTheFleets`, from the
        // fleet's segments and its counts; the skips by `expectTwinSkipsAreTheFleets`, from its frames and counts).
        var fleet_flags: u32 = 0;
        if (fleet.failures[env]) {
            fleet_flags |= robotgpu.episodeFlagBit(.lost);
        }
        if (fleet.returned[env]) {
            fleet_flags |= robotgpu.episodeFlagBit(.returned);
        }
        if (fleet.in_aftermath[env]) {
            fleet_flags |= robotgpu.episodeFlagBit(.in_aftermath);
        }
        if (fleet.dones[env]) {
            fleet_flags |= robotgpu.episodeFlagBit(.finished);
            if (fleet.ends[env] == .lost) {
                fleet_flags |= robotgpu.episodeFlagBit(.ends_at_loss);
            }
        }
        const unkept_flags: u32 = robotgpu.episodeFlagBit(.aftermath_begins) | robotgpu.episodeFlagBit(.pushed) |
            robotgpu.episodeFlagBit(.watched_push_settled) | robotgpu.episodeFlagBit(.watched_push_came_back) |
            robotgpu.episodeFlagBit(.reference_skipped) | robotgpu.episodeFlagBit(.reference_blended);
        const twin_flags: u32 = integers.episode_flags.load(world, 0) & ~unkept_flags;
        const flags_name: []const u8 =
            "episode_flags (but the aftermath's beginning, the push, a watch's end, a skip, a blend)";
        try expectWorldCountAlike(flags_name, decision, env, fleet_flags, twin_flags);
        const fleet_episode = [_]f32{
            fleet.episode_discounted_returns[env],
            fleet.episode_discount_powers[env],
            fleet.episode_reward_sums[env],
        };
        const twin_episode = [_]f32{
            state.episode_discounted_returns.load(world, 0),
            state.episode_discount_powers.load(world, 0),
            state.episode_reward_sums.load(world, 0),
        };
        const episode_names: []const u8 = "the episode's discounted return, discount power, reward sum";
        try expectWorldNumbersAlike(episode_names, decision, env, &fleet_episode, &twin_episode);
        const fleet_playhead = [_]f32{ fleet.playheads[env].speed, fleet.phase[env] };
        const twin_playhead = [_]f32{ state.reference_speed.load(world, 0), state.reference_phase.load(world, 0) };
        const playhead_names: []const u8 = "the reference's speed, its phase";
        try expectWorldNumbersAlike(playhead_names, decision, env, &fleet_playhead, &twin_playhead);
        // The placement, the blend's trajectory frame and its leaving motion's speed.
        const fleet_placement: Vec = placementVec(fleet.placements[env]);
        const fleet_trajectory: Vec = placementVec(fleet_blend.trajectory);
        const twin_placement: Vec = state.reference_placement.loadVec(world, 0);
        const twin_trajectory: Vec = state.blend_trajectory.loadVec(world, 0);
        const fleet_motion = [9]f32{
            fleet_placement[0],        fleet_placement[1],  fleet_placement[2],  fleet_placement[3],
            fleet_trajectory[0],       fleet_trajectory[1], fleet_trajectory[2], fleet_trajectory[3],
            fleet_blend.leaving.speed,
        };
        const twin_motion = [9]f32{
            twin_placement[0],                        twin_placement[1],  twin_placement[2],  twin_placement[3],
            twin_trajectory[0],                       twin_trajectory[1], twin_trajectory[2], twin_trajectory[3],
            state.blend_leaving_speed.load(world, 0),
        };
        const motion_names: []const u8 = "the placement, the blend's trajectory frame, its leaving motion's speed";
        try expectWorldNumbersAlike(motion_names, decision, env, &fleet_motion, &twin_motion);
        // HOME, beside a way: whether the character follows one, and while it does home's clip, playhead and
        // placement - which hold nothing a world reads while it follows none.
        const fleet_follows_way: u32 = @intFromBool(fleet.follows_way[env]);
        try expectWorldCountAlike("follows_way", decision, env, fleet_follows_way, integers.follows_way.load(world, 0));
        if (fleet.follows_way[env]) {
            const fleet_home: rbt.ReferenceClock = fleet.home_clocks[env];
            const fleet_home_counts = [_]u32{
                @intCast(fleet.home_clips[env]),
                fleet_home.head.origin,
                fleet_home.head.steps,
            };
            const twin_home_counts = [_]u32{
                integers.home_clip.load(world, 0),
                integers.home_origin.load(world, 0),
                integers.home_steps.load(world, 0),
            };
            const home_count_names = [_][]const u8{ "home_clip", "home_origin", "home_steps" };
            for (home_count_names, fleet_home_counts, twin_home_counts) |name, fleet_count, twin_count| {
                try expectWorldCountAlike(name, decision, env, fleet_count, twin_count);
            }
            const fleet_home_placement: Vec = placementVec(fleet_home.placement);
            const twin_home_placement: Vec = state.home_placement.loadVec(world, 0);
            const fleet_home_numbers = [5]f32{
                fleet_home.head.speed,   fleet_home_placement[0], fleet_home_placement[1],
                fleet_home_placement[2], fleet_home_placement[3],
            };
            const twin_home_numbers = [5]f32{
                state.home_speed.load(world, 0), twin_home_placement[0], twin_home_placement[1],
                twin_home_placement[2],          twin_home_placement[3],
            };
            const home_names: []const u8 = "home's speed and placement";
            try expectWorldNumbersAlike(home_names, decision, env, &fleet_home_numbers, &twin_home_numbers);
        }
        if (moment == .before_any_decision) {
            continue;
        }
        const fleet_rewards = [_]f32{ fleet.rewards[env], fleet.super_mimic_rewards[env] };
        const twin_rewards = [_]f32{ state.rewards.load(world, 0), state.super_mimic_rewards.load(world, 0) };
        const reward_names: []const u8 = "the decision's reward, SuperMimic reward";
        try expectWorldNumbersAlike(reward_names, decision, env, &fleet_rewards, &twin_rewards);
        // The decision's effort, summed over its physics steps - for a character whose episode goes on: the fleet's
        // restart clears an ended episode's effort at once, the device at the next decision's start, and the
        // decision's reward has counted it on both sides before either.
        const restarted: bool = fleet.dones[env];
        if (restarted) {
            continue;
        }
        const effort: rbt.EffortSums = fleet.effort_sums[env];
        const fleet_effort = [_]f32{ effort.energy, effort.torque_squares };
        const twin_effort = [_]f32{ state.effort_energy.load(world, 0), state.effort_torque_squares.load(world, 0) };
        const effort_names: []const u8 = "the decision's effort: energy, torque squares";
        try expectWorldNumbersAlike(effort_names, decision, env, &fleet_effort, &twin_effort);
    }
}

/// THE DECISION's TRACKING TERMS ALIKE, for a character whose episode goes on: the fleet's own measures at its state
/// and frame - the tracking error by term (`trackingErrorWithHead`), the error from home and the gap from home
/// (`Fleet.gapFromHome`), SuperMimic's tracking, and whether the termination rule fires on the error from home -
/// against the device's (`tracking_errors`, `home_tracking_errors`, `return_gaps`, `super_mimic_tracking`,
/// `termination_rule`), each difference named. `judged_state` is scratch.
fn expectTrackingAlike(
    fleet: *track.Fleet,
    twin: robotgpu.CpuTwin,
    env: usize,
    decision: usize,
    judged_state: *track.State,
) !void {
    const world: u32 = @intCast(env);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const task: track.Task = fleet.options.task;
    const clip: *const dance.Clip = fleet.clips[fleet.clip_of[env]];
    track.stateOf(fleet.m, &fleet.data[env], judged_state);
    // The fleet's reference where the character's playhead stands - between two frames at its speed.
    fleet.referenceAt(clip, env);
    const reference_state: *const track.State = &fleet.reference.state;
    const fleet_error: track.TrackingError = track.trackingErrorWithHead(
        judged_state.*,
        reference_state.*,
        fleet.root,
        fleet.head,
        fleet.root_up,
    );
    inline for (@typeInfo(track.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        const fleet_term = [_]f32{@field(fleet_error, field_name)};
        const twin_term = [_]f32{state.tracking_errors.load(world, term)};
        try expectWorldNumbersAlike("tracking error: " ++ field_name, decision, env, &fleet_term, &twin_term);
    }
    // HOME: the reference itself for a character on no way; for one on a way, the reference it left, where home
    // stands (`Fleet.homeReferenceAt`). The error from home and the gap from home are measured to it - the head's
    // height the root's where the robot is judged without a head - as the device's judgement takes them.
    const follows_way: bool = fleet.follows_way[env];
    if (follows_way) {
        fleet.homeReferenceAt(env);
    }
    const home_state: *const track.State = if (follows_way) &fleet.home_reference.state else reference_state;
    const fleet_error_from_home: track.TrackingError = track.trackingErrorWithHead(
        judged_state.*,
        home_state.*,
        fleet.root,
        fleet.head,
        fleet.root_up,
    );
    inline for (@typeInfo(track.TrackingError).@"struct".field_names, 0..) |field_name, term| {
        const fleet_term = [_]f32{@field(fleet_error_from_home, field_name)};
        const twin_term = [_]f32{state.home_tracking_errors.load(world, term)};
        const term_name: []const u8 = "tracking error from home: " ++ field_name;
        try expectWorldNumbersAlike(term_name, decision, env, &fleet_term, &twin_term);
    }
    const fleet_gap: rbt.ReturnGap = fleet.gapFromHome(judged_state.*, home_state.*);
    inline for (@typeInfo(rbt.ReturnGap).@"struct".field_names, 0..) |field_name, number| {
        const fleet_number = [_]f32{@field(fleet_gap, field_name)};
        const twin_number = [_]f32{state.return_gaps.load(world, number)};
        try expectWorldNumbersAlike("gap from home: " ++ field_name, decision, env, &fleet_number, &twin_number);
    }
    const super_mimic: track.SuperMimicTracking = track.superMimicTracking(
        judged_state.*,
        reference_state.*,
        fleet.root,
        task.super_mimic,
    );
    // The rule is home's: a character on a way has its reference back only within the limits of home.
    const rule_fires: bool = track.terminated(fleet_error_from_home, task.termination);
    const fleet_terms = [_]f32{ super_mimic.total, if (rule_fires) 1.0 else 0.0 };
    const twin_terms = [_]f32{ state.super_mimic_tracking.load(world, 0), state.termination_rule.load(world, 0) };
    try expectWorldNumbersAlike("SuperMimic tracking, termination rule", decision, env, &fleet_terms, &twin_terms);
}

/// A CPU FLEET AND THE DEVICE's TWIN MADE ALIKE - the world of every check that compares the two: two characters of
/// the test clip from frames 10 and 30, two physics steps a decision, the action filter at the physics rate (0.5, the
/// limbs' stiffnesses at 0.25), aftermaths of 30 decisions returning after 2, restarts in trouble with pushes of 0.3 to
/// 0.6 m/s and noise at every start, SuperMimic's curriculum over half-second bins; and the twin given the same clip,
/// the same reference features and bodies, and every setting the fleet's options and task say - with `command` the
/// fleet's command form (`track.CommandForm`), every world of the twin commanded by pose with a fleet commanded so.
/// `init` works in place, as the fleet holds pointers into `setup`; `deinit` frees everything it made.
pub const MatchedFleetAndTwin = struct {
    /// The test humanoid and its clip, when `init` or `initShaped` loaded them (`owns_setup`); left as it was when the
    /// caller gave its own model and clip (`initOn`).
    setup: FleetSetup,
    owns_setup: bool,
    fleet: *track.Fleet,
    poses: []f32,
    features: []f32,
    reference_bodies: []f32,
    twin: robotgpu.CpuTwin,
    world_count: u32,
    physics_steps: u32,

    /// THE TWIN's TABLE OF LYING FRAMES: eight frames of the one clip, from frame 1 - any frames serve, the fallen
    /// starts' check being that both sides begin on the same one. A fleet with fallen starts is given the same table
    /// (`expectTwinRestartsAreTheFleets`); with none, the table is never drawn from.
    const lying_frame_numbers = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    /// The physics steps of each decision, on both sides (`physics_steps`): what a step record's window is sized by.
    pub const decision_physics_steps: u32 = 2;

    fn init(
        matched: *MatchedFleetAndTwin,
        gpa: Allocator,
        limb_stiffness: bool,
        command: track.CommandForm,
    ) !void {
        const default_shape: robotgpu.SimShape = .{};
        try matched.initShaped(gpa, limb_stiffness, command, default_shape);
    }

    /// `init`, the twin made with `shape` (`robotgpu.SimShape`) - a step record's physics steps among it.
    fn initShaped(
        matched: *MatchedFleetAndTwin,
        gpa: Allocator,
        limb_stiffness: bool,
        command: track.CommandForm,
        shape: robotgpu.SimShape,
    ) !void {
        try matched.setup.init(gpa);
        errdefer matched.setup.deinit();
        const m: *rbt.Model = &matched.setup.imported.model;
        try matched.initOn(gpa, m, &matched.setup.clip, limb_stiffness, command, shape);
        matched.owns_setup = true;
    }

    /// `initShaped` on the caller's model and clip - Geno's (`robot_geno.GenoTask`), say - which outlive the pair;
    /// `setup` is left as it was, not owned.
    pub fn initOn(
        matched: *MatchedFleetAndTwin,
        gpa: Allocator,
        m: *rbt.Model,
        clip: *dance.Clip,
        limb_stiffness: bool,
        command: track.CommandForm,
        shape: robotgpu.SimShape,
    ) !void {
        // The device's servo steps at the model's timestep, the fleet's at its clip's frame time: the two made one.
        clip.frame_time = m.opt.timestep;
        const world_count: u32 = 2;
        const physics_steps: u32 = decision_physics_steps;
        const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &.{clip}, .{
            .envs = world_count,
            .capacity = 32,
            .decide_every = physics_steps,
            .action_filter = 0.5,
            // The limbs' stiffness at a share of its own: both parts of the filter checked.
            .stiffness_filter = 0.25,
            .limb_stiffness = limb_stiffness,
            .command = command,
            // Every character lives on through a loss, 30 decisions, and returns after holding its reference 2.
            .aftermath_steps = 30,
            .return_steps = 2,
            .aftermath_share = 1.0,
            // Every restart in trouble (pushes at the top speed of 0.3 to 0.6 m/s, none during episodes until the
            // pushes' own decisions below) and noise at every start: the device's resets checked against the fleet's.
            .pushes = .{ .speed_min = 0.3, .speed_max = 0.6, .start_share = 1.0 },
            .start_noise = .{ .pose = 0.05, .velocity = 0.2 },
            // SuperMimic's curriculum over half-second bins: its accumulators compared at every decision, its draw at
            // the forced resets.
            .curriculum = .{ .bin_seconds = 0.5 },
        });
        errdefer fleet.deinit();
        const task: track.Task = fleet.options.task;
        try expect(task.contacts == .robot_floor);
        try expect(!task.gains.velocity_feedforward and task.gains.assist == 0.0);
        const start_frames = [_]usize{ 10, 30 };
        for (start_frames, 0..) |frame, env| {
            fleet.startAt(env, 0, frame);
        }
        // The clip as the device takes it: each frame the model's coordinates (the pose `applyAction` reads).
        const root_len: usize = clip.nq - m.coordinate_count;
        const poses: []f32 = try gpa.alloc(f32, clip.frame_count * m.coordinate_count);
        errdefer gpa.free(poses);
        for (0..clip.frame_count) |frame| {
            @memcpy(poses[frame * m.coordinate_count ..][0..m.coordinate_count], clip.pose(frame)[root_len..]);
        }
        // The reference's half of the observation at every frame, as the fleet computes it.
        const features: []f32 = try gpa.alloc(f32, clip.frame_count * track.localSize(m.body_count));
        errdefer gpa.free(features);
        var scratch_data: rbt.Data = try .init(gpa, m);
        defer scratch_data.deinit();
        var scratch_state: track.State = try .init(gpa, m.body_count);
        defer scratch_state.deinit(gpa);
        fleet.clipReferenceFeatures(clip, &scratch_data, &scratch_state, features);
        // And the reference's bodies at every frame, the judgement's reference.
        const reference_body_count: usize = clip.frame_count * m.body_count * rbt.reference_body_numbers;
        const reference_bodies: []f32 = try gpa.alloc(f32, reference_body_count);
        errdefer gpa.free(reference_bodies);
        fleet.clipReferenceBodies(clip, &scratch_data, &scratch_state, reference_bodies);
        const clips = [_]robotgpu.ClipPoses{.{
            .poses = poses,
            .frame_count = @intCast(clip.frame_count),
            .frame_time = clip.frame_time,
            .curriculum_bins = @intCast(fleet.bins_start[1] - fleet.bins_start[0]),
            .bin_frames = @intCast(track.binFrames(clip, fleet.options.curriculum)),
            .reference_features = features,
            .reference_bodies = reference_bodies,
            .lying_frames = &lying_frame_numbers,
        }};
        const twin: robotgpu.CpuTwin = try .initTrackingShaped(m, world_count, &clips, shape);
        // Every setting the fleet's options and task say, mirrored in one call.
        try twin.setTracking(fleet.trackingSettings(.{}));
        // The twin's worlds where the fleet's characters start, everything they carry, and checked so at once - nothing
        // hidden starts a comparison.
        adoptFleet(fleet, twin);
        const scratch: []f32 = try gpa.alloc(f32, @max(m.coordinate_count + 7, fleet.action_width) + 64);
        defer gpa.free(scratch);
        try expectWorldsAlike(fleet, twin, .before_any_decision, 0, scratch);
        matched.* = .{
            .setup = matched.setup,
            .owns_setup = false,
            .fleet = fleet,
            .poses = poses,
            .features = features,
            .reference_bodies = reference_bodies,
            .twin = twin,
            .world_count = world_count,
            .physics_steps = physics_steps,
        };
    }

    pub fn deinit(matched: *MatchedFleetAndTwin, gpa: Allocator) void {
        gpa.free(matched.reference_bodies);
        gpa.free(matched.features);
        gpa.free(matched.poses);
        matched.fleet.deinit();
        if (matched.owns_setup) {
            matched.setup.deinit();
        }
    }
};

/// THE SCRATCH OF A COMPARISON: the rows the checks load the two sides into.
const ComparisonScratch = struct {
    /// One world's longest carried array, with room to spare (`expectWorldsAlike`).
    carried_row: []f32,
    /// Every world's observation as the fleet makes it, one row after another (`Fleet.observe`).
    fleet_observations: []f32,
    /// One world's observation as the twin holds it.
    twin_observation: []f32,
    /// The fleet's start-bin mixture as running sums, one per bin (`giveTwinStartBins`).
    start_bin_sums: []f32,

    fn init(gpa: Allocator, matched: *const MatchedFleetAndTwin) !ComparisonScratch {
        const m: *rbt.Model = matched.fleet.m;
        const observation_size: usize = track.observationSize(m);
        const bin_count: usize = matched.fleet.bins_start[1];
        const carried_row: []f32 = try gpa.alloc(f32, m.coordinate_count + m.dof_count + 64);
        errdefer gpa.free(carried_row);
        const fleet_observations: []f32 = try gpa.alloc(f32, matched.world_count * observation_size);
        errdefer gpa.free(fleet_observations);
        const twin_observation: []f32 = try gpa.alloc(f32, observation_size);
        errdefer gpa.free(twin_observation);
        const start_bin_sums: []f32 = try gpa.alloc(f32, bin_count);
        return .{
            .carried_row = carried_row,
            .fleet_observations = fleet_observations,
            .twin_observation = twin_observation,
            .start_bin_sums = start_bin_sums,
        };
    }

    fn deinit(scratch: ComparisonScratch, gpa: Allocator) void {
        gpa.free(scratch.start_bin_sums);
        gpa.free(scratch.twin_observation);
        gpa.free(scratch.fleet_observations);
        gpa.free(scratch.carried_row);
    }
};

/// A character's pose and velocities, as the fleet's data holds them, stored into its world of the twin.
fn storeCharacterIntoTwin(
    fleet: *const track.Fleet,
    twin: robotgpu.CpuTwin,
    character: usize,
) void {
    const world: u32 = @intCast(character);
    const data: *const rbt.Data = &fleet.data[character];
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    state.joint_positions.storeAll(world, data.joint_positions);
    state.joint_velocities.storeAll(world, data.joint_velocities);
}

/// ONE CHARACTER KNOCKED ASIDE, on both sides alike: its root's first coordinate moved by `distance` metres in the
/// fleet's data - marked stale, so the fleet's next step recomputes what derives from the pose - and the same pose
/// and velocities stored into the twin's world. A metre is far past the termination rule: the next judgement finds
/// the reference lost.
fn knockCharacterAside(
    fleet: *track.Fleet,
    twin: robotgpu.CpuTwin,
    character: usize,
    distance: f32,
) void {
    const data: *rbt.Data = &fleet.data[character];
    data.joint_positions[0] += distance;
    data.stage = .stale;
    storeCharacterIntoTwin(fleet, twin, character);
}

/// ONE CHARACTER PUT BACK ON ITS REFERENCE, on both sides alike: the clip's pose at the character's frame, at rest.
/// Held there for the return's decisions (`Fleet.Options.return_steps`), it counts as back.
fn holdCharacterOnItsReference(
    fleet: *track.Fleet,
    twin: robotgpu.CpuTwin,
    clip: *const dance.Clip,
    character: usize,
) void {
    const data: *rbt.Data = &fleet.data[character];
    const root_len: usize = clip.nq - fleet.m.coordinate_count;
    const reference_pose: []const f32 = clip.pose(fleet.frame[character])[root_len..];
    @memcpy(data.joint_positions, reference_pose);
    @memset(data.joint_velocities, 0);
    data.stage = .stale;
    storeCharacterIntoTwin(fleet, twin, character);
}

/// ONE CHARACTER's ACTION FOR A CHECK, the same on both sides: its numbers from one sine - in [-size, size], different
/// in every character, number and decision - written into its row of `actions` (the fleet's step reads it) and stored
/// into the twin's world. `actions` holds the fleet's width per character: with the limbs' stiffness off, the twin's
/// room for the limbs is left as it is.
pub fn giveBothTheSameAction(
    fleet: *const track.Fleet,
    twin: robotgpu.CpuTwin,
    character: usize,
    decision: usize,
    size: f32,
    actions: []f32,
) void {
    const action_size: usize = fleet.action_width;
    const world: u32 = @intCast(character);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const row: []f32 = actions[character * action_size ..][0..action_size];
    for (row, 0..) |*action, number_in_row| {
        const number_in_fleet: usize = character * action_size + number_in_row;
        const phase: f32 = 0.7 * _f32(number_in_fleet + 1) + _f32(decision);
        action.* = size * @sin(phase);
        state.actions.store(world, @intCast(number_in_row), action.*);
    }
}

/// ONE WHOLE DECISION ON BOTH SIDES, with the actions each side already holds: the fleet's step, then the twin's
/// (`stepDecision`) at the fleet's decision number and push-schedule share - the clock its pushes and restarts draw
/// at. Only after it may the two be compared: within a decision one side may have pushed or restarted and the other
/// not yet.
fn stepBothOneDecision(matched: *const MatchedFleetAndTwin, actions: []const f32) void {
    const fleet: *track.Fleet = matched.fleet;
    _ = fleet.step(actions);
    const decided_clock: robotgpu.DecisionClock = .{
        .number = fleet.decision_number,
        .push_top_share = fleet.pushTopShare(),
    };
    matched.twin.stepDecision(matched.physics_steps, decided_clock);
}

/// WHAT EACH POLICY SEES NEXT, ALIKE: every world's observation - its character's half, then its reference's - as the
/// fleet makes it (`Fleet.observe`) against the twin's row (`observe_program`), the first difference named. After a
/// decision in which a character started again, its row is its NEW episode's: the twin observes once more after its
/// resets, as the fleet observes after its restarts.
fn expectObservationsAlike(
    fleet: *track.Fleet,
    twin: robotgpu.CpuTwin,
    decision: usize,
    scratch: ComparisonScratch,
) !void {
    const observation_size: usize = scratch.twin_observation.len;
    fleet.observe(scratch.fleet_observations);
    for (0..fleet.options.envs) |env| {
        const world: u32 = @intCast(env);
        twin.layout.world_f.observations.loadAll(world, scratch.twin_observation);
        const fleet_row: []const f32 = scratch.fleet_observations[env * observation_size ..][0..observation_size];
        try expectWorldNumbersAlike("observations", decision, env, fleet_row, scratch.twin_observation);
    }
}

/// THE FORCED CLAMP ACTED: the character's last physics step aimed its targets with its final applied action on the
/// reference at its frame - rebuilt here by robot.zig's own `applyAction` - and `clampBalls` must change some ball's
/// target, or the decision forced nothing and the comparison after it compared unclamped worlds.
fn expectLastTargetsWereClamped(
    gpa: Allocator,
    fleet: *const track.Fleet,
    clip: *const dance.Clip,
    character: usize,
) !void {
    const m: *rbt.Model = fleet.m;
    const root_len: usize = clip.nq - m.coordinate_count;
    const joint_numbers: usize = track.actionSize(m);
    const applied: []const f32 = fleet.applied_actions[character * fleet.action_width ..][0..joint_numbers];
    const aimed_frame: usize = @min(@as(usize, fleet.frame[character]), clip.frame_count - 1);
    const reference_pose: []const f32 = clip.pose(aimed_frame)[root_len..];
    const targets: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(targets);
    const clamped_targets: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(clamped_targets);
    const turns_scratch: []f32 = try gpa.alloc(f32, m.dof_count);
    defer gpa.free(turns_scratch);
    rbt.applyAction(m, reference_pose, applied, fleet.options.action_scale, turns_scratch, targets);
    @memcpy(clamped_targets, targets);
    rbt.clampBalls(m, fleet.rotation_boxes, clamped_targets);
    const clamp_changed_a_target: bool = !eql(f32, targets, clamped_targets);
    try expect(clamp_changed_a_target);
}

/// A known choice for a check of how the device gives its actions: a different number for every world and action.
fn knownChoice(world: u32, action: u32) f32 {
    return 0.01 * _f32(action + 7 * world);
}

/// THE TWIN's DECISIONS AGAINST THE CPU FLEET's: a fleet of two characters on the robot and clip, deciding every second
/// physics step, its filter at 0.5; the device's CPU twin given the fleet's world - its floor, its servo, its action's
/// scale and filter, each character's started state and frame (`MatchedFleetAndTwin`). SIX WHOLE DECISIONS on both
/// with the same actions - one character knocked a metre off (a loss, its aftermath), held on its reference again (a
/// return), then asking an action large enough that its balls' targets are clamped - and after each, everything a
/// world carries and the decision's results equal to the bit (`expectWorldsAlike`), what each policy sees next
/// (`expectObservationsAlike`) and each character's tracking terms (`expectTrackingAlike`). The restarts, the pushes,
/// the policy's inputs, the exploration and the filter at each decision have checks of their own, each on worlds of
/// its own. With `limb_stiffness` on both, each action carries a stiffness per limb after its offsets, every one its
/// own.
fn expectTwinDecisionsAreTheFleets(
    gpa: Allocator,
    limb_stiffness: bool,
    command: track.CommandForm,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, command);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const clip: *const dance.Clip = &matched.setup.clip;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    // The fleet's action, the device's layout: the offsets, then - with the limbs' stiffness on - one number per limb.
    if (limb_stiffness) {
        try expectEqual(@as(usize, twin.counts.action_count), fleet.action_width);
    }
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    // Scratch for the fleet's own tracking measures (`expectTrackingAlike`).
    var judged_state: track.State = try .init(gpa, m.body_count);
    defer judged_state.deinit(gpa);
    // THE EPISODE's EVENTS, on the fleet and the twin alike: character 1 knocked a metre off before decision 1 - a
    // loss, its aftermath - then held on its reference before decisions 2 and 3, so it returns; at decision 5 it asks
    // an action large enough that its balls' targets leave their boxes, which both engines clamp - or, commanded by
    // pose, that its numbers run past every range's ends, where both hold them. Character 0 is left alone.
    const knocked: usize = 1;
    for (0..6) |decision| {
        const is_knocked_now: bool = decision == 1;
        const is_held_now: bool = decision == 2 or decision == 3;
        if (is_knocked_now) {
            knockCharacterAside(fleet, twin, knocked, 1.0);
        } else if (is_held_now) {
            holdCharacterOnItsReference(fleet, twin, clip, knocked);
        }
        const clamps_now: bool = decision == 5;
        for (0..world_count) |character| {
            const asks_past_its_boxes: bool = clamps_now and character == knocked;
            const size: f32 = if (asks_past_its_boxes) 6.0 else 0.5;
            giveBothTheSameAction(fleet, twin, character, decision, size, actions);
        }
        stepBothOneDecision(&matched, actions);
        if (clamps_now and command == .tracker) {
            try expectLastTargetsWereClamped(gpa, fleet, clip, knocked);
        }
        // No episode ends in these decisions: every comparison below is of a character in its own episode.
        for (fleet.dones[0..world_count]) |done| {
            try expect(!done);
        }
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectObservationsAlike(fleet, twin, decision, scratch);
        for (0..world_count) |env| {
            try expectTrackingAlike(fleet, twin, env, decision, &judged_state);
        }
    }
    // The events happened: the knocked character lost its reference and came back.
    try expect(fleet.returns >= 1);
}

test "the twin's decision is the CPU fleet's, bit for bit - six decisions through a loss, a return and a clamp" {
    const gpa: Allocator = testing_allocator;
    // The offsets alone, and the offsets with a stiffness per limb.
    try expectTwinDecisionsAreTheFleets(gpa, false, .tracker);
    try expectTwinDecisionsAreTheFleets(gpa, true, .tracker);
}

test "the twin's decision commanded by pose is the CPU fleet's, bit for bit - begun at the start pose, on the ramp" {
    // A fleet commanded by pose (`track.CommandForm.pose`) and its twin, every world commanded so: each character
    // begun with its start pose's command applied, then the same six decisions as a tracker's - the ramp through each,
    // a loss and a return, numbers past every range's ends held - with and without a stiffness per limb.
    const gpa: Allocator = testing_allocator;
    try expectTwinDecisionsAreTheFleets(gpa, false, .pose);
    try expectTwinDecisionsAreTheFleets(gpa, true, .pose);
}

/// ONE WHOLE RECORDED DECISION ON BOTH SIDES (`stepBothOneDecision`, recorded): the fleet's step keeping its
/// recording, which the caller set (`track.Fleet.recording`), and the twin's at the window's decision
/// `recorded_decision` (`CpuTwin.stepRecordedDecision`).
pub fn stepBothOneRecordedDecision(
    matched: *const MatchedFleetAndTwin,
    actions: []const f32,
    recorded_decision: u32,
) void {
    const fleet: *track.Fleet = matched.fleet;
    _ = fleet.step(actions);
    const decided_clock: robotgpu.DecisionClock = .{
        .number = fleet.decision_number,
        .push_top_share = fleet.pushTopShare(),
    };
    matched.twin.stepRecordedDecision(matched.physics_steps, decided_clock, recorded_decision);
}

/// World `world`'s step `place` of the twin's step record `record`, `step_numbers` numbers a step, its first
/// `out.len` into `out` - an action's, where the twin keeps room for the limbs' stiffnesses the fleet's action has not.
fn loadRecordedStep(
    comptime record_kind: robotgpu.ItemKind,
    record: robotgpu.WorldArray(.world_f, record_kind),
    world: u32,
    place: u32,
    step_numbers: u32,
    out: []f32,
) void {
    for (out, 0..) |*number, offset| {
        const item: u32 = place * step_numbers + _u32(offset);
        number.* = record.load(world, item);
    }
}

/// THE ROWS THAT PUSHED, ALIKE: a recorded step's flags as the fleet keeps them (`StepRecord.active_rows`, its count's
/// worth) against the twin's (`step_record_active_rows`, from `first_kept_row`), the first difference named. Returns
/// how many pushed.
fn expectPushingRowsAlike(
    decision: usize,
    env: usize,
    fleet_flags: []const bool,
    twin_flags: robotgpu.WorldArray(.world_u, .step_record_rows),
    first_kept_row: u32,
) !usize {
    var pushing: usize = 0;
    for (fleet_flags, 0..) |fleet_pushes, row| {
        const twin_flag: u32 = twin_flags.load(@intCast(env), first_kept_row + _u32(row));
        const twin_pushes: bool = twin_flag != 0;
        if (fleet_pushes != twin_pushes) {
            report.failure("\nrecords differ at decision {d}, world {d}: row {d} pushes, fleet {} twin {}\n", .{
                decision,
                env,
                row,
                fleet_pushes,
                twin_pushes,
            });
            return error.WorldsDiffer;
        }
        pushing += @intFromBool(fleet_pushes);
    }
    return pushing;
}

/// THE TWIN's STEP RECORD AGAINST THE CPU FLEET's (nablamimic's N3b; robotgpu_plan.md v8, C1): the matched fleet and
/// twin of `expectTwinDecisionsAreTheFleets` (`MatchedFleetAndTwin`), the twin made with a record of a window of three
/// decisions, the fleet keeping each into a window of the CPU learner's (`track_gradient.Window.recordingOf`). Each
/// decision given the same actions on both - the last large enough for one character's targets to be clamped in their
/// boxes, or, commanded by pose, to run past every range's ends - and after each, every physics step's record alike to
/// the bit: where it began (the coordinates and velocities, Newton's warm start, the filter's state before it) and what
/// it aimed at and met (the action applied, the reference a step ahead, the rows' count and which of them pushed). And
/// the record holds what the comparison needs, or it compared nothing: rows in some step, some row pushing, and the
/// filter moving some number between a step's start and its end.
fn expectTwinStepRecordIsTheFleets(
    gpa: Allocator,
    limb_stiffness: bool,
    command: track.CommandForm,
) !void {
    const recorded_decisions: u32 = 3;
    const shape: robotgpu.SimShape = .{
        .recorded_steps = recorded_decisions * MatchedFleetAndTwin.decision_physics_steps,
    };
    var matched: MatchedFleetAndTwin = undefined;
    try matched.initShaped(gpa, limb_stiffness, command, shape);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const physics_steps: u32 = matched.physics_steps;
    const width: usize = fleet.action_width;
    var window: track_gradient.Window = try .init(gpa, m, .{
        .characters = world_count,
        .action_width = width,
        .condition_width = 1,
        .physics_steps = physics_steps,
        .tasks = 1,
    }, .{ .decisions = recorded_decisions });
    defer window.deinit();
    const actions: []f32 = try gpa.alloc(f32, world_count * width);
    defer gpa.free(actions);
    // One step of one of the twin's record arrays at a time: the longest, an action or a pose's coordinates.
    const twin_numbers: []f32 = try gpa.alloc(f32, @max(m.coordinate_count, width));
    defer gpa.free(twin_numbers);
    const positions: []f32 = twin_numbers[0..m.coordinate_count];
    const dof_numbers: []f32 = twin_numbers[0..m.dof_count];
    const action_numbers: []f32 = twin_numbers[0..width];
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    // The twin's record, each array's numbers a step: an action's with the limbs' room, whatever the fleet's width.
    const coordinate_step: u32 = twin.counts.coordinate_count;
    const dof_step: u32 = twin.counts.dof_count;
    const action_step: u32 = twin.counts.action_count;
    const row_capacity: u32 = twin.counts.constraint_capacity;
    var rows_kept: usize = 0;
    var pushing_rows_kept: usize = 0;
    var numbers_filtered: usize = 0;
    const clamped_character: usize = 1;
    for (0..recorded_decisions) |decision| {
        const clamps_now: bool = decision + 1 == recorded_decisions;
        for (0..world_count) |character| {
            const asks_past_its_boxes: bool = clamps_now and character == clamped_character;
            const size: f32 = if (asks_past_its_boxes) 6.0 else 0.5;
            giveBothTheSameAction(fleet, twin, character, decision, size, actions);
        }
        // The decision's record alone: the humanoid's bodies hold several joints each, where the decision end's
        // measures do not go (`track.StepRecording.measures_decision_end`).
        var recording: track.StepRecording = window.recordingOf(decision);
        recording.measures_decision_end = false;
        fleet.recording = recording;
        stepBothOneRecordedDecision(&matched, actions, @intCast(decision));
        fleet.recording = null;
        // No episode ends in these decisions: every record is of a character in its own episode.
        for (fleet.dones[0..world_count]) |done| {
            try expect(!done);
        }
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const record: *const track.DecisionRecord = &window.records[window.rowOf(decision, env)];
            for (record.steps, 0..) |kept, step| {
                const place: u32 = _u32(decision) * physics_steps + _u32(step);
                const positions_record = state.step_record_positions;
                loadRecordedStep(.step_record_coordinates, positions_record, world, place, coordinate_step, positions);
                try expectWorldNumbersAlike("step_record_positions", decision, env, kept.positions, positions);
                const velocities_record = state.step_record_velocities;
                loadRecordedStep(.step_record_dofs, velocities_record, world, place, dof_step, dof_numbers);
                try expectWorldNumbersAlike("step_record_velocities", decision, env, kept.velocities, dof_numbers);
                const warm_record = state.step_record_warm_accelerations;
                loadRecordedStep(.step_record_dofs, warm_record, world, place, dof_step, dof_numbers);
                try expectWorldNumbersAlike(
                    "step_record_warm_accelerations",
                    decision,
                    env,
                    kept.warm_accelerations,
                    dof_numbers,
                );
                const before_record = state.step_record_applied_before;
                loadRecordedStep(.step_record_actions, before_record, world, place, action_step, action_numbers);
                try expectWorldNumbersAlike(
                    "step_record_applied_before",
                    decision,
                    env,
                    kept.applied_before,
                    action_numbers,
                );
                const applied_record = state.step_record_applied;
                loadRecordedStep(.step_record_actions, applied_record, world, place, action_step, action_numbers);
                try expectWorldNumbersAlike("step_record_applied", decision, env, kept.applied, action_numbers);
                const reference_record = state.step_record_reference_poses;
                loadRecordedStep(.step_record_coordinates, reference_record, world, place, coordinate_step, positions);
                try expectWorldNumbersAlike(
                    "step_record_reference_poses",
                    decision,
                    env,
                    kept.reference_pose,
                    positions,
                );
                const row_count: u32 = integers.step_record_row_counts.load(world, place);
                try expectWorldCountAlike("step_record_row_counts", decision, env, kept.row_count, row_count);
                const fleet_flags: []const bool = kept.active_rows[0..row_count];
                const twin_flags = integers.step_record_active_rows;
                const first_kept_row: u32 = place * row_capacity;
                pushing_rows_kept += try expectPushingRowsAlike(decision, env, fleet_flags, twin_flags, first_kept_row);
                rows_kept += row_count;
                for (kept.applied_before, kept.applied) |before, applied| {
                    numbers_filtered += @intFromBool(before != applied);
                }
            }
        }
    }
    // What the comparisons compared: rows, a row that pushed, a filter that moved.
    try expect(rows_kept > 0);
    try expect(pushing_rows_kept > 0);
    try expect(numbers_filtered > 0);
}

test "the twin's step record is the CPU fleet's, bit for bit - three decisions of a window, each step's start and aim" {
    // nablamimic's N3b record: each physics step kept on the device as the CPU learner's window keeps it - the offsets
    // alone, the offsets with a stiffness per limb, and commanded by pose, along its ramp.
    const gpa: Allocator = testing_allocator;
    try expectTwinStepRecordIsTheFleets(gpa, false, .tracker);
    try expectTwinStepRecordIsTheFleets(gpa, true, .tracker);
    try expectTwinStepRecordIsTheFleets(gpa, true, .pose);
}

test "the twin's action before, as a tracker's: a tracker's own action; a pose world's, the host's offsets for it" {
    // THE ACTION BEFORE AS THE POLICY READS ONE (`robotgpu.tracker_actions`, with the policy's inputs), after each of
    // three decisions of a fleet and its twin given the same actions, a stiffness per limb in each. Trackers first:
    // each world's is the action it was given, to the bit. Then a fleet commanded by pose: each world's joints'
    // numbers are the offsets its fleet makes on the host for the command it was given
    // (`Fleet.trackerOffsetsOfCommands`, the rule the judge reads a student's teacher by) - and not the command's own
    // numbers - its limbs' stiffnesses the given ones.
    const gpa: Allocator = testing_allocator;
    const command_forms = [_]track.CommandForm{ .tracker, .pose };
    for (command_forms) |command| {
        var matched: MatchedFleetAndTwin = undefined;
        try matched.init(gpa, true, command);
        defer matched.deinit(gpa);
        const fleet: *track.Fleet = matched.fleet;
        const twin: robotgpu.CpuTwin = matched.twin;
        const world_count: u32 = matched.world_count;
        const offset_count: usize = track.actionSize(&matched.setup.imported.model);
        const action_count: usize = twin.counts.action_count;
        try expectEqual(action_count, fleet.action_width);
        const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
        defer gpa.free(actions);
        const given: []f32 = try gpa.alloc(f32, action_count);
        defer gpa.free(given);
        const before: []f32 = try gpa.alloc(f32, action_count);
        defer gpa.free(before);
        const host_offsets: []f32 = try gpa.alloc(f32, offset_count);
        defer gpa.free(host_offsets);
        var numbers_re_expressed: usize = 0;
        for (0..3) |decision| {
            for (0..world_count) |character| {
                giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
            }
            stepBothOneDecision(&matched, actions);
            twin.runProgram(&robotgpu.policy_inputs_program);
            for (0..world_count) |env| {
                const world: u32 = @intCast(env);
                twin.layout.world_f.actions.loadAll(world, given);
                twin.layout.world_f.tracker_actions.loadAll(world, before);
                if (command == .tracker) {
                    try expectEqualSlices(f32, given, before);
                    continue;
                }
                fleet.trackerOffsetsOfCommands(env, given[0..offset_count], host_offsets);
                for (host_offsets, before[0..offset_count], given[0..offset_count]) |host_offset, offset, number| {
                    try expectApproxEqAbs(host_offset, offset, 1.0e-4);
                    numbers_re_expressed += @intFromBool(@abs(offset - number) > 1.0e-3);
                }
                try expectEqualSlices(f32, given[offset_count..], before[offset_count..]);
            }
        }
        // A command and its offsets are different numbers: the comparison above was of a re-expression.
        if (command == .pose) {
            try expect(numbers_re_expressed > offset_count);
        }
    }
}

/// The index of the tracking error's term `term_name` among `TrackingError`'s fields, as the device stores them.
fn termIndex(comptime term_name: []const u8) usize {
    return std.meta.fieldIndex(track.TrackingError, term_name).?;
}

test "the twin's way is the CPU fleet's, bit for bit - a way begun after a loss, home played beside it, home again" {
    // Two characters on the test clip (`MatchedFleetAndTwin`). Character 1 is knocked a metre off before decision 1 -
    // it loses its reference - and before decision 2 both engines give it the same way: the clip's frame 60 at 0.9 of
    // its speed, placed on the character where it stands (`Fleet.beginWay`, `CpuTwin.giveWays`). For five decisions
    // it follows the way while its home plays on beside it; before decision 7 both send it home again
    // (`returnHome`), and two decisions more are stepped. After every decision, everything a world carries - home
    // among it - its observation and its tracking terms are equal to the bit, the error from home and the rule's
    // verdict included (`expectWorldsAlike`, `expectObservationsAlike`, `expectTrackingAlike`). THE SPLIT IS
    // ASSERTED: on the way the character is near its reference - the way, placed on it - and far from its home.
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    var judged_state: track.State = try .init(gpa, m.body_count);
    defer judged_state.deinit(gpa);
    const knocked: usize = 1;
    const knocked_world: u32 = @intCast(knocked);
    const way_begins_at: usize = 2;
    const home_again_at: usize = 7;
    var decisions_on_the_way: u32 = 0;
    for (0..9) |decision| {
        if (decision == 1) {
            knockCharacterAside(fleet, twin, knocked, 1.0);
        }
        if (decision == way_begins_at) {
            try expect(fleet.canBeginWay(knocked));
            const where_it_stands: rbt.Pose = fleet.characterTrajectory(knocked);
            const way: rbt.Way = .{ .clip = 0, .frame = 60, .speed = 0.9, .trajectory = .ofFloorPose(where_it_stands) };
            fleet.beginWay(knocked, way);
            const orders = [_]robotgpu.WorldWayOrder{.{ .world = knocked_world, .order = .{ .begin_way = way } }};
            twin.giveWays(&orders);
        }
        if (decision == home_again_at) {
            fleet.returnHome(knocked);
            const orders = [_]robotgpu.WorldWayOrder{.{ .world = knocked_world, .order = .return_home }};
            twin.giveWays(&orders);
        }
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        stepBothOneDecision(&matched, actions);
        for (fleet.dones[0..world_count]) |done| {
            try expect(!done);
        }
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectObservationsAlike(fleet, twin, decision, scratch);
        for (0..world_count) |env| {
            try expectTrackingAlike(fleet, twin, env, decision, &judged_state);
        }
        // On the way: near its reference, the way placed on it; far from home, the metre it was knocked.
        if (fleet.follows_way[knocked]) {
            decisions_on_the_way += 1;
            const root_term: usize = comptime termIndex("root_position");
            const error_from_the_way: f32 = twin.layout.world_f.tracking_errors.load(knocked_world, root_term);
            const error_from_home: f32 = twin.layout.world_f.home_tracking_errors.load(knocked_world, root_term);
            try expect(error_from_the_way < 0.3);
            try expect(error_from_home > 0.5);
        }
    }
    try expectEqual(@as(u32, home_again_at - way_begins_at), decisions_on_the_way);
    try expect(!fleet.follows_way[knocked]);
    try expectEqual(@as(u32, 0), twin.layout.world_u.follows_way.load(knocked_world, 0));
}

/// THE BOOKS KEPT FROM THE TWIN's FLAGS AGAINST THE CPU FLEET's REPLAY, on worlds of their own - what a learner whose
/// records stay on the device keeps on the host (`track.KeptBooks`). One character knocked a metre off: it loses its
/// reference, lives a short aftermath (4 decisions) and starts again; pushes every third decision. Before each
/// decision, each world's moment is read from the twin as the decision before left it (`robotgpu.recordMomentOf`) and
/// the books advance by one record a world - where the fleet's `step` appends its own. Afterwards, record for record:
/// the same count, the same step in the episode, the same rows after the loss, and the stretches of unbroken motion
/// cut in the same places. Then the same random stream draws the same windows from both, by every kind of start. THE
/// EVENTS ARE ASSERTED: rows after the loss, and stretches started by an episode's end and by a push.
fn expectKeptBooksAreTheReplays(gpa: Allocator, limb_stiffness: bool) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.task.rest_on_floor = true;
    fleet.options.aftermath_steps = 4;
    fleet.options.pushes.every = 3;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    const knocked: usize = 1;
    knockCharacterAside(fleet, twin, knocked, 1.0);
    // The fleet's replay is empty before its first decision, so the books and the replay come to hold the same
    // records, numbered alike, in rings of one capacity - and draw their windows from the same candidates.
    for (fleet.replay.written[0..world_count]) |records_so_far| {
        try expectEqual(@as(u64, 0), records_so_far);
    }
    var books: track.KeptBooks = try .init(gpa, world_count, fleet.replay.capacity);
    defer books.deinit(gpa);
    const moments: []rbt.RecordMoment = try gpa.alloc(rbt.RecordMoment, world_count);
    defer gpa.free(moments);
    const counters: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const decision_count: usize = 20;
    for (0..decision_count) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        giveTwinStartBins(fleet, twin, scratch.start_bin_sums);
        // Each world's next record, as the twin's decision before left it.
        for (moments, 0..) |*moment, env| {
            const world: u32 = @intCast(env);
            const flags: u32 = counters.episode_flags.load(world, 0);
            const episode_steps: u32 = counters.episode_steps.load(world, 0);
            const aftermath_steps_left: u32 = counters.aftermath_steps_left.load(world, 0);
            moment.* = robotgpu.recordMomentOf(flags, episode_steps, aftermath_steps_left);
        }
        books.appendStep(moments);
        stepBothOneDecision(&matched, actions);
    }
    // RECORD FOR RECORD.
    const replay: track.Replay = fleet.replay;
    var rows_after_loss: u32 = 0;
    var stretches_started: u32 = 0;
    for (0..world_count) |env| {
        try expectEqual(replay.written[env], books.written[env]);
        for (0..books.written[env]) |record| {
            const index: u64 = record;
            const replay_step: ?u32 = replay.episodeStepAt(env, index);
            try expectEqual(replay_step, books.episodeStepAt(env, index));
            const replay_after_loss: bool = replay.afterLossAt(env, index);
            try expectEqual(replay_after_loss, books.view().afterLossAt(env, index));
            if (replay_after_loss) {
                rows_after_loss += 1;
            }
            if (record == 0) {
                continue;
            }
            const replay_starts: bool = replay.segmentAt(env, index) != replay.segmentAt(env, index - 1);
            const books_starts: bool = books.view().segmentAt(env, index) != books.view().segmentAt(env, index - 1);
            if (replay_starts != books_starts) {
                report.failure("\nstretches differ at world {d}, record {d}: replay starts one {}, the books {}\n", .{
                    env,
                    record,
                    replay_starts,
                    books_starts,
                });
                return error.WorldsDiffer;
            }
            if (books_starts) {
                stretches_started += 1;
            }
        }
    }
    try expect(rows_after_loss > 0);
    // At least the knocked character's restart and one push.
    try expect(stretches_started >= 2);
    // THE SAME WINDOWS, from the same random stream, by every kind of start.
    const starts = [_]track.WindowStart{ .anywhere, .before_loss, .after_loss };
    const window_steps: usize = 2;
    for (starts) |start| {
        var replay_stream: Random.DefaultPrng = .init(7);
        var books_stream: Random.DefaultPrng = .init(7);
        for (0..64) |_| {
            const from_replay: ?track.Replay.Window = replay.books().sampleWindowStarting(
                replay_stream.random(),
                window_steps,
                start,
            );
            const from_books: ?track.Replay.Window = books.view().sampleWindowStarting(
                books_stream.random(),
                window_steps,
                start,
            );
            try expectEqual(from_replay == null, from_books == null);
            if (from_replay) |window| {
                const books_window: track.Replay.Window = from_books.?;
                try expectEqual(window.env, books_window.env);
                try expectEqual(window.first, books_window.first);
            }
        }
    }
}

test "the books kept from the twin's flags are the CPU fleet's replay: its stretches, its steps, its windows" {
    const gpa: Allocator = testing_allocator;
    try expectKeptBooksAreTheReplays(gpa, false);
    try expectKeptBooksAreTheReplays(gpa, true);
}

/// How the twin's restarts check begins its new episodes (`expectTwinRestartsAreTheFleets`): in trouble and drifted,
/// or fallen.
const TwinRestart = enum { in_trouble_and_drifted, fallen };

/// THE TWIN's RESTARTS AGAINST THE CPU FLEET's, BY WHOLE DECISIONS, on worlds of their own: starts resting on the floor
/// and a short aftermath (4 decisions), set in the fleet's options and mirrored; one character knocked a metre off -
/// it loses its reference, lives its aftermath without returning, and its episode ends. Both sides then start it
/// again: the curriculum's draw of its start (the host's round uploaded before each step, as a trainer driving the
/// device uploads it), the pose at that frame, the rest on the floor, the start's noise, the start in trouble. After
/// every decision everything each world carries, the decision's results and what each policy sees next are alike to
/// the bit - through the restart and three decisions past it, so the new episode steps alike and its first judgement
/// has cleared the ended one's flags. THE EVENTS ARE ASSERTED: the episode ended when its aftermath ran out
/// (`track.End.aftermath`), one new episode began, and it began as `restart` asks - in trouble and drifted, or fallen.
/// Commanded by pose (`command`), the new episode begins with its start pose's command applied on both sides, the
/// fleet's start (`track.Fleet.startAt`) and the device's (`start_pose_commands`) alike to the bit.
fn expectTwinRestartsAreTheFleets(
    gpa: Allocator,
    limb_stiffness: bool,
    restart: TwinRestart,
    command: track.CommandForm,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, command);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.task.rest_on_floor = true;
    fleet.options.aftermath_steps = 4;
    // The twin's table of lying frames as the fleet's (`MatchedFleetAndTwin.lying_frame_numbers`).
    var lying_table: [MatchedFleetAndTwin.lying_frame_numbers.len]rbt.LyingFrame = undefined;
    for (MatchedFleetAndTwin.lying_frame_numbers, &lying_table) |frame, *lying| {
        lying.* = .{ .clip = 0, .frame = frame };
    }
    switch (restart) {
        // Every new episode drifted too (`rbt.drawStartDrift`): its reference moved 1 to 3 m along the floor.
        .in_trouble_and_drifted => fleet.options.drift_starts = .{ .share = 1, .metres_min = 1, .metres_max = 3 },
        // Every new episode fallen (`rbt.drawStartFallen`), on one of the eight lying frames of the table: both sides
        // begin on the same one and place the drawn moment on it alike.
        .fallen => {
            fleet.options.fallen_starts = .{ .share = 1 };
            fleet.lying_frames = &lying_table;
        },
    }
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    const knocked: usize = 1;
    knockCharacterAside(fleet, twin, knocked, 1.0);
    const episode_before: u32 = fleet.episode_numbers[knocked];
    const pushes_before: u64 = fleet.pushes_given;
    const drifts_before: u64 = fleet.drifted_starts;
    const fallen_before: u64 = fleet.fallen_starts;
    const decisions_past_the_restart: usize = 3;
    const decision_limit: usize = 24;
    var first_episode_end: ?track.End = null;
    var restart_decision: usize = 0;
    for (0..decision_limit) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        // The curriculum's round on the host, before the step: a restart inside it draws its start from the mixture
        // as it stands now, on both sides.
        giveTwinStartBins(fleet, twin, scratch.start_bin_sums);
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectObservationsAlike(fleet, twin, decision, scratch);
        const first_episode_goes_on: bool = first_episode_end == null;
        if (first_episode_goes_on) {
            // Note the decision the knocked character's episode ends at, and how it ended.
            const ended_now: bool = fleet.dones[knocked];
            if (ended_now) {
                first_episode_end = fleet.ends[knocked];
                restart_decision = decision;
            }
            continue;
        }
        const decisions_since_the_restart: usize = decision - restart_decision;
        const went_far_enough_past: bool = decisions_since_the_restart >= decisions_past_the_restart;
        if (went_far_enough_past) {
            break;
        }
    }
    // The events happened: the knocked character's episode ended when its aftermath ran out (an episode still going
    // on at the limit reads as null here), and one new episode began.
    const aftermath_over: ?track.End = .aftermath;
    try expectEqual(aftermath_over, first_episode_end);
    try expectEqual(episode_before + 1, fleet.episode_numbers[knocked]);
    const starts_in_trouble: u64 = fleet.pushes_given - pushes_before;
    // The kind of the new start, as a host counting the device's episodes draws it again from the device's own
    // settings (`robotgpu.returnLaneStartsOf`), is the fleet's.
    const expected_kind: rbt.StartKind = switch (restart) {
        .in_trouble_and_drifted => .drifted,
        .fallen => .fallen,
    };
    const device_starts: rbt.ReturnLaneStarts = robotgpu.returnLaneStartsOf(robotgpu.g.P.options, robotgpu.g.P.counts);
    const new_episode: u32 = fleet.episode_numbers[knocked];
    const knocked_world: u32 = @intCast(knocked);
    const host_kind: rbt.StartKind = rbt.drawStartKind(fleet.draw_seed, knocked_world, new_episode, device_starts);
    try expectEqual(expected_kind, fleet.start_kinds[knocked]);
    try expectEqual(expected_kind, host_kind);
    // Its returns' half (`rbt.ReturnGroup`), as the host draws it again, is the fleet's too.
    const host_group: rbt.ReturnGroup = rbt.drawReturnGroup(fleet.draw_seed, knocked_world, new_episode);
    try expectEqual(host_group, fleet.start_groups[knocked]);
    switch (restart) {
        // It began in trouble - the only pushes of this check are starts in trouble - and drifted: its reference
        // placed between 1 and 3 m along the floor from where its clip was captured, the twin's placement alike to
        // the bit with the rest of what the world carries.
        .in_trouble_and_drifted => {
            try expect(starts_in_trouble >= 1);
            try expect(fleet.drifted_starts - drifts_before >= 1);
            const placement: rbt.ReferencePlacement = fleet.placements[knocked];
            const drift: f32 = @sqrt(placement.offset_x * placement.offset_x + placement.offset_y * placement.offset_y);
            try expect(drift >= 1 and drift <= 3);
        },
        // It began fallen, and nothing more: every start fallen, none is pushed.
        .fallen => {
            try expect(fleet.fallen_starts - fallen_before >= 1);
            try expectEqual(@as(u64, 0), starts_in_trouble);
        },
    }
}

/// THE TWIN's REFERENCE AT A SPEED AGAINST THE CPU FLEET's, on worlds of their own: the two characters' playheads set
/// at 0.8 and 1.2 and carried into the twin with everything else (`adoptFleet`), a speed range of 0.2 on both, the
/// second character knocked a metre off with an aftermath of 4 decisions, so that its episode ends and the next draws
/// its speed. Twelve decisions of the same actions: every carried number alike - the playhead, its frame and its
/// phase among them - every observation, whose reference half lies between two rows, and every tracking term of a
/// character in its episode, against the reference between two frames - bit for bit. THE EVENTS ARE ASSERTED: phases
/// between frames on both sides, and a restart whose speed is neither end's.
fn expectTwinSpeedsAreTheFleets(gpa: Allocator) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.reference_speed_range = 0.2;
    fleet.options.aftermath_steps = 4;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const speeds = [2]f32{ 0.8, 1.2 };
    for (0..world_count) |character| {
        const head: rbt.ReferencePlayhead = .{ .origin = fleet.frame[character], .speed = speeds[character % 2] };
        fleet.placePlayhead(character, head);
    }
    adoptFleet(fleet, twin);
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    var judged_state: track.State = try .init(gpa, m.body_count);
    defer judged_state.deinit(gpa);
    const knocked: usize = 1;
    knockCharacterAside(fleet, twin, knocked, 1.0);
    const episode_before: u32 = fleet.episode_numbers[knocked];
    var phases_between_frames: u32 = 0;
    for (0..12) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        giveTwinStartBins(fleet, twin, scratch.start_bin_sums);
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectObservationsAlike(fleet, twin, decision, scratch);
        for (0..world_count) |env| {
            phases_between_frames += @intFromBool(fleet.phase[env] > 0);
            // A character that started again is judged against its new episode's reference: its last decision's
            // terms were the ended episode's.
            if (fleet.dones[env]) {
                continue;
            }
            try expectTrackingAlike(fleet, twin, env, decision, &judged_state);
        }
    }
    try expect(phases_between_frames > 0);
    try expect(fleet.episode_numbers[knocked] > episode_before);
    const new_speed: f32 = fleet.playheads[knocked].speed;
    try expect(new_speed >= 0.8 and new_speed <= 1.2 and new_speed != speeds[knocked]);
}

test "the twin's reference at a speed is the CPU fleet's, bit for bit - between two frames, a new episode's speed" {
    try expectTwinSpeedsAreTheFleets(testing_allocator);
}

test "the twin's restarts are the CPU fleet's, bit for bit - a loss, its aftermath run out, a start in trouble" {
    const gpa: Allocator = testing_allocator;
    // The offsets alone, and the offsets with a stiffness per limb.
    try expectTwinRestartsAreTheFleets(gpa, false, .in_trouble_and_drifted, .tracker);
    try expectTwinRestartsAreTheFleets(gpa, true, .in_trouble_and_drifted, .tracker);
}

test "the twin's fallen restarts are the CPU fleet's, bit for bit - begun lying, the drawn moment placed on it" {
    try expectTwinRestartsAreTheFleets(testing_allocator, false, .fallen, .tracker);
}

test "the twin's restarts commanded by pose are the CPU fleet's, bit for bit - each begun at its start pose's command" {
    // In trouble and drifted, its limbs' stiffnesses with it; and fallen, its start pose a lying frame's.
    const gpa: Allocator = testing_allocator;
    try expectTwinRestartsAreTheFleets(gpa, true, .in_trouble_and_drifted, .pose);
    try expectTwinRestartsAreTheFleets(gpa, false, .fallen, .pose);
}

/// The twin's curriculum bins - its returns, softmax shares, long-run weights, failure rates and the mixture's running
/// sums, as its own rounds left them (`robotgpu.curriculum_round`) - against the CPU fleet's, by bit pattern: the
/// first difference named with its decision, its array and its bin. `fleet_sums` is scratch, one number per bin.
fn expectStartBinsAlike(
    decision: usize,
    fleet: *const track.Fleet,
    twin: robotgpu.CpuTwin,
    fleet_sums: []f32,
) !void {
    fleet.startBinRunningSums(fleet_sums);
    const bins: robotgpu.HostWindowLayout = twin.layout.io;
    const array_names = [5][]const u8{
        "bin_returns",
        "bin_softmax",
        "bin_history_weights",
        "bin_failure_rates",
        "bin_running_sums",
    };
    const fleet_arrays = [5][]const f32{
        fleet.bin_returns,
        fleet.bin_softmax,
        fleet.bin_history_weights,
        fleet.bin_failure_rates,
        fleet_sums,
    };
    for (0..fleet_sums.len) |bin_index| {
        const bin: u32 = @intCast(bin_index);
        const twin_numbers = [5]f32{
            bins.bin_returns.load(bin),
            bins.bin_softmax.load(bin),
            bins.bin_history_weights.load(bin),
            bins.bin_failure_rates.load(bin),
            bins.bin_running_sums.load(bin),
        };
        for (array_names, fleet_arrays, twin_numbers) |array_name, fleet_array, twin_number| {
            const fleet_number: f32 = fleet_array[bin_index];
            const fleet_bits: u32 = @bitCast(fleet_number);
            const twin_bits: u32 = @bitCast(twin_number);
            if (fleet_bits != twin_bits) {
                report.failure("\n{s} differ at decision {d}, bin {d}: fleet {d} twin {d}\n", .{
                    array_name,
                    decision,
                    bin,
                    fleet_number,
                    twin_number,
                });
                return error.StartBinsDiffer;
            }
        }
    }
}

/// The two scenes of `expectTwinCurriculumIsTheFleets`.
const CurriculumScene = enum {
    /// Both characters started on one frame, so in one bin, and knocked a metre off: their episodes end together, by
    /// failure, and fold into that bin one after the other - its return depends on their order.
    failures_in_one_bin,
    /// One character started four decisions before its clip's last start: its episode is cut short at the clip's
    /// end, and the return it would have earned is estimated from its mean reward and its length.
    cut_short_at_the_clip_end,
};

/// THE TWIN's CURRICULUM AGAINST THE CPU FLEET's OWN, with no host between them: the twin is given the fleet's bins
/// once, before the first decision (`giveTwinStartBins`), and from then on each side keeps its own - the fleet in its
/// step, the twin in its kernel (`robotgpu.curriculum_round`), each folding the episodes a decision ends into their
/// start bins, counting them where they ended, refreshing its bins and drawing the starts that follow from them.
/// After every decision the worlds must be alike to the bit, and the five arrays of bins too
/// (`expectStartBinsAlike`). The mixture is SuperMimic's (half uniform, the rest by the softmax and its history) with
/// BlinkMimic's starts before recent failures over it, so a start drawn from bins a decision stale, or from returns
/// folded in another order, lands on another frame. THE EVENTS ARE ASSERTED: the scene's ends happened, as the scene
/// says (`CurriculumScene`) - and after them a bin's return and a softmax share have moved from their start, and
/// where two failed together, a bin's failure rate.
fn expectTwinCurriculumIsTheFleets(gpa: Allocator, scene: CurriculumScene) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    // Episodes a few decisions long: a short aftermath, and no push at a start.
    fleet.options.aftermath_steps = 4;
    fleet.options.pushes.start_share = 0;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const clip: *const dance.Clip = &matched.setup.clip;
    const decide_every: usize = fleet.options.decide_every;
    switch (scene) {
        .failures_in_one_bin => {
            const shared_frame: usize = 12;
            for (0..world_count) |env| {
                fleet.startAt(env, 0, shared_frame);
            }
            adoptFleet(fleet, twin);
            for (0..world_count) |env| {
                knockCharacterAside(fleet, twin, env, 1.0);
            }
        },
        .cut_short_at_the_clip_end => {
            const last_start: usize = clip.frame_count - 1 - decide_every;
            const four_decisions_before: usize = last_start - 3 * decide_every;
            fleet.startAt(0, 0, four_decisions_before);
            adoptFleet(fleet, twin);
        },
    }
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    // The bins given once: the twin's own from here on.
    giveTwinStartBins(fleet, twin, scratch.start_bin_sums);
    const first_return_at_start: f32 = fleet.bin_returns[0];
    const first_share_at_start: f32 = fleet.bin_softmax[0];
    var failures_together_in_one_bin: u32 = 0;
    var cut_short_at_the_end: u32 = 0;
    var returns_moved: bool = false;
    var shares_moved: bool = false;
    var failure_rates_moved: bool = false;
    const decision_count: usize = 10;
    for (0..decision_count) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.05, actions);
        }
        // What each character's episode holds before the decision, for the scene's events.
        const first_start_bin: usize = fleet.start_bins[0];
        const second_start_bin: usize = fleet.start_bins[1];
        const first_decisions_before: u32 = fleet.episode_decisions[0];
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectStartBinsAlike(decision, fleet, twin, scratch.start_bin_sums);
        // The scene's ends: two failures in one bin in one decision...
        const first_failed: bool = fleet.ends[0] == .lost or fleet.ends[0] == .aftermath;
        const second_failed: bool = fleet.ends[1] == .lost or fleet.ends[1] == .aftermath;
        const both_ended: bool = fleet.dones[0] and fleet.dones[1];
        if (both_ended and first_failed and second_failed and first_start_bin == second_start_bin) {
            failures_together_in_one_bin += 1;
        }
        // ...or an episode cut short at the clip's end, longer than a decision, so its tail counts its length.
        const ended_at_the_clip_end: bool = fleet.dones[0] and fleet.ends[0] == .clip_end;
        if (ended_at_the_clip_end and first_decisions_before >= 1) {
            cut_short_at_the_end += 1;
        }
        for (fleet.bin_returns, fleet.bin_softmax, fleet.bin_failure_rates) |bin_return, share, failure_rate| {
            returns_moved = returns_moved or bin_return != first_return_at_start;
            shares_moved = shares_moved or share != first_share_at_start;
            failure_rates_moved = failure_rates_moved or failure_rate != 0;
        }
    }
    // The failures counted where they ended, both in one decision: the bin's rate moved toward their share.
    switch (scene) {
        .failures_in_one_bin => {
            try expect(failures_together_in_one_bin >= 1);
            try expect(failure_rates_moved);
        },
        .cut_short_at_the_clip_end => try expect(cut_short_at_the_end >= 1),
    }
    try expect(returns_moved);
    try expect(shares_moved);
}

test "the twin's curriculum is the CPU fleet's, bit for bit, with no host between - failures in a bin, a clip's end" {
    const gpa: Allocator = testing_allocator;
    try expectTwinCurriculumIsTheFleets(gpa, .failures_in_one_bin);
    try expectTwinCurriculumIsTheFleets(gpa, .cut_short_at_the_clip_end);
}

/// Whether `expectTwinPushesAreTheFleets` runs with the brake's watch: none, as a fleet without a brake pushes; or
/// half the pushes watched for two decisions each.
const TwinPushesWatch = enum { unwatched, watched };

/// THE TWIN's PUSHES AGAINST THE CPU FLEET's, on worlds of their own: pushes switched on in the fleet's options and
/// mirrored - every second decision by the schedule, and at random at 4 a second - then whole decisions on each with
/// the same actions: three, or twelve with the brake's watch on (`TwinPushesWatch`), a watch of two decisions on
/// half the pushes and the schedule's push at every decision. After every one, everything each
/// world carries and the decision's results are alike to the bit (`expectWorldsAlike`): the fleet's step pushes after
/// it judges, so the positions and velocities compared are pushed ones, and the curriculum's sums and counters ride
/// along - a watched push's decisions left among them. THE PUSH's FLAG: after every decision the twin's `pushed` bit
/// is set exactly where the fleet pushed - a world whose segment the decision changed while its episode went on. THE
/// WATCHES' ENDS: after every decision as many of the twin's worlds are flagged with a watched push ended, and with
/// one come back from, as the fleet counted in its step. THE EVENTS ARE ASSERTED: by the end the fleet has given at
/// least one push per character, so the worlds compared were pushed worlds; and with the watch on, watches ended, and
/// no world was pushed in a decision its watch went on through - there were such decisions.
fn expectTwinPushesAreTheFleets(
    gpa: Allocator,
    limb_stiffness: bool,
    watch: TwinPushesWatch,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.pushes.every = 2;
    fleet.options.pushes.rate_per_second = 4.0;
    const is_watched: bool = watch == .watched;
    if (is_watched) {
        // A push scheduled at every decision: only its watch keeps a watched world from the next one.
        fleet.options.pushes.every = 1;
        fleet.options.pushes.brake = .{
            .come_back_bar = 0.6,
            .watched_share = 0.5,
            .watch_seconds = 2 * fleet.decisionSeconds(),
        };
    }
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    const pushes_before: u64 = fleet.pushes_given;
    // Each world's segment before a decision, to tell after it which the fleet pushed - and what was left of its
    // watched push, to tell whether the watch went on through the decision.
    const segments_before: []u32 = try gpa.alloc(u32, world_count);
    defer gpa.free(segments_before);
    const watched_before: []u32 = try gpa.alloc(u32, world_count);
    defer gpa.free(watched_before);
    var flags_set: u32 = 0;
    var decisions_under_a_watch: u32 = 0;
    // The watches' checks are all looked at before the test fails, so one run names each that does not hold.
    var checks: report.Checks = .{};
    const decisions: usize = if (is_watched) 12 else 3;
    for (0..decisions) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        @memcpy(segments_before, fleet.segment[0..world_count]);
        @memcpy(watched_before, fleet.watched_push_left[0..world_count]);
        const settled_before: u64 = fleet.watched_pushes_settled;
        const came_back_before: u64 = fleet.watched_pushes_came_back;
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        var twin_settled: u64 = 0;
        var twin_came_back: u64 = 0;
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const segment_changed: bool = fleet.segment[env] != segments_before[env];
            const fleet_pushed: bool = segment_changed and !fleet.dones[env];
            const twin_flags: u32 = twin.layout.world_u.episode_flags.load(world, 0);
            const twin_pushed: bool = twin_flags & robotgpu.episodeFlagBit(.pushed) != 0;
            if (twin_pushed != fleet_pushed) {
                report.failure("\npush's flag at decision {d}, world {d}: fleet pushed {}, twin's flag {}\n", .{
                    decision,
                    env,
                    fleet_pushed,
                    twin_pushed,
                });
                return error.WorldsDiffer;
            }
            if (twin_pushed) {
                flags_set += 1;
            }
            // A watch with more than this decision left went on through it: the world takes no push.
            const watch_went_on: bool = watched_before[env] > 1 and fleet.watched_push_left[env] > 0;
            if (watch_went_on) {
                decisions_under_a_watch += 1;
                checks.holds(!fleet_pushed, "decision {d}, world {d}: pushed while its watch goes on\n", .{
                    decision,
                    env,
                });
            }
            twin_settled += @intFromBool(twin_flags & robotgpu.episodeFlagBit(.watched_push_settled) != 0);
            twin_came_back += @intFromBool(twin_flags & robotgpu.episodeFlagBit(.watched_push_came_back) != 0);
        }
        const fleet_settled: u64 = fleet.watched_pushes_settled - settled_before;
        const fleet_came_back: u64 = fleet.watched_pushes_came_back - came_back_before;
        checks.holds(twin_settled == fleet_settled, "decision {d}: {d} watches ended in the fleet, {d} flagged\n", .{
            decision,
            fleet_settled,
            twin_settled,
        });
        checks.holds(twin_came_back == fleet_came_back, "decision {d}: {d} came back in the fleet, {d} flagged\n", .{
            decision,
            fleet_came_back,
            twin_came_back,
        });
    }
    // The flag was not vacuous: set at least once a character.
    try expect(flags_set >= world_count);
    // The pushes were not vacuous: the schedule alone pushes every character once in three decisions.
    const pushes_given_here: u64 = fleet.pushes_given - pushes_before;
    try expect(pushes_given_here >= world_count);
    if (is_watched) {
        // The watches were not vacuous: some ended, and some went on through a decision.
        const watches_ended: u64 = fleet.watched_pushes_settled;
        checks.holds(watches_ended >= world_count, "{d} watches ended, fewer than one a world\n", .{watches_ended});
        checks.holds(decisions_under_a_watch >= world_count, "{d} decisions under a watch, fewer than one a world\n", .{
            decisions_under_a_watch,
        });
    }
    try checks.finish();
}

test "the twin's decision from its second world: the first untouched, the second the fleet's, bit for bit" {
    // THE CANDIDATES LEFT OUT OF A TRAINER's DECISIONS (`Counts.first_world`), on the twin: two worlds and the fleet's
    // two characters given the same actions, then one decision of the twin from world 1 - its every dispatch sized to
    // the worlds from 1 on, every kernel's first invocation world 1. World 0's coordinates and velocities are as
    // before the decision, to the bit; world 1's are the fleet's character 1's after its decision, to the bit.
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    for (0..world_count) |character| {
        giveBothTheSameAction(fleet, twin, character, 0, 0.5, actions);
    }
    const coordinates = twin.layout.world_f.joint_positions;
    const velocities = twin.layout.world_f.joint_velocities;
    const first_before: []f32 = try gpa.alloc(f32, coordinates.stride + velocities.stride);
    defer gpa.free(first_before);
    coordinates.loadAll(0, first_before[0..coordinates.stride]);
    velocities.loadAll(0, first_before[coordinates.stride..]);
    _ = fleet.step(actions);
    var from_the_second: robotgpu.CpuTwin = twin;
    from_the_second.counts.first_world = 1;
    robotgpu.g.P.counts.first_world = 1;
    defer robotgpu.g.P.counts.first_world = 0;
    const clock: robotgpu.DecisionClock = .{ .number = fleet.decision_number, .push_top_share = fleet.pushTopShare() };
    from_the_second.stepDecision(matched.physics_steps, clock);
    var checks: report.Checks = .{};
    const first_after: []f32 = try gpa.alloc(f32, first_before.len);
    defer gpa.free(first_after);
    coordinates.loadAll(0, first_after[0..coordinates.stride]);
    velocities.loadAll(0, first_after[coordinates.stride..]);
    checks.holds(eql(f32, first_before, first_after), "world 0 moved, though the decision began at 1\n", .{});
    const coordinate_count: usize = fleet.m.coordinate_count;
    const dof_count: usize = fleet.m.dof_count;
    const second: []f32 = try gpa.alloc(f32, coordinates.stride + velocities.stride);
    defer gpa.free(second);
    coordinates.loadAll(1, second[0..coordinates.stride]);
    velocities.loadAll(1, second[coordinates.stride..]);
    const second_coordinates: []const f32 = second[0..coordinate_count];
    const second_velocities: []const f32 = second[coordinates.stride..][0..dof_count];
    const coordinates_alike: bool = eql(f32, second_coordinates, fleet.data[1].joint_positions);
    const velocities_alike: bool = eql(f32, second_velocities, fleet.data[1].joint_velocities);
    checks.holds(coordinates_alike, "world 1's coordinates are not the fleet's character 1's\n", .{});
    checks.holds(velocities_alike, "world 1's velocities are not the fleet's character 1's\n", .{});
    try checks.finish();
}

test "the twin's pushes are the CPU fleet's, bit for bit - three decisions, on a schedule and at random" {
    const gpa: Allocator = testing_allocator;
    // The offsets alone, and the offsets with a stiffness per limb.
    try expectTwinPushesAreTheFleets(gpa, false, .unwatched);
    try expectTwinPushesAreTheFleets(gpa, true, .unwatched);
}

test "the twin's watched pushes are the CPU fleet's - twelve decisions, each watch's left and end alike" {
    const gpa: Allocator = testing_allocator;
    try expectTwinPushesAreTheFleets(gpa, false, .watched);
}

/// THE TWIN's REFERENCE SKIPS ARE THE CPU FLEET's (`skip_references`, `rbt.drawSkip`): skips at eight a second, 0.05
/// to 0.2 s long, half of them back, no grace, with pushes every third decision beside them - so a world pushed takes
/// no skip on either side - over twelve decisions: after each, every world alike, its frame among them
/// (`expectWorldsAlike`), and the twin's skip flags as many as the skips the fleet gave.
fn expectTwinSkipsAreTheFleets(gpa: Allocator) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.skips = .{ .rate_per_second = 8, .seconds_min = 0.05, .seconds_max = 0.2, .backward_share = 0.5 };
    fleet.options.pushes.every = 3;
    fleet.options.task.termination.grace_steps = 0;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    var skips_seen: u64 = 0;
    for (0..12) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        const skips_before: u64 = fleet.skips_given;
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        var twin_skips: u64 = 0;
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const flags: u32 = twin.layout.world_u.episode_flags.load(world, 0);
            const skipped: bool = flags & robotgpu.episodeFlagBit(.reference_skipped) != 0;
            const pushed: bool = flags & robotgpu.episodeFlagBit(.pushed) != 0;
            try expect(!(skipped and pushed));
            twin_skips += @intFromBool(skipped);
        }
        try expectEqual(fleet.skips_given - skips_before, twin_skips);
        skips_seen += twin_skips;
    }
    // Skips were met, and the fleet counted their lengths in the settings' range.
    try expect(skips_seen > 0);
    const settings: rbt.SkipSettings = fleet.skipSettings();
    try expect(fleet.skip_frames_sum >= skips_seen * settings.frames_min);
    try expect(fleet.skip_frames_sum <= skips_seen * settings.frames_max);
}

/// THE TWIN's BLENDS ARE THE CPU FLEET's (`skip_references`' `blendWorld`, `advance_frames`, the readers through
/// `DeviceReference`): blends at twelve a second, 0.15 s long, no grace, over sixteen decisions - after each, every
/// world alike, its placement, its blend's frame and its leaving motion among them (`expectWorldsAlike`), the
/// observations alike (`expectObservationsAlike`), every world's tracking alike (`expectTrackingAlike`), and the twin's
/// blend flags as many as the blends the fleet began. Blends are met, and decisions read through one.
fn expectTwinBlendsAreTheFleets(gpa: Allocator) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.blends = .{ .rate_per_second = 12, .seconds = 0.15 };
    fleet.options.task.termination.grace_steps = 0;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const scratch: ComparisonScratch = try .init(gpa, &matched);
    defer scratch.deinit(gpa);
    var judged_state: track.State = try .init(gpa, m.body_count);
    defer judged_state.deinit(gpa);
    var blends_seen: u64 = 0;
    var decisions_blending: u32 = 0;
    for (0..16) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        const blends_before: u64 = fleet.blends_given;
        stepBothOneDecision(&matched, actions);
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision, scratch.carried_row);
        try expectObservationsAlike(fleet, twin, decision, scratch);
        var twin_blends: u64 = 0;
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const flags: u32 = twin.layout.world_u.episode_flags.load(world, 0);
            twin_blends += @intFromBool(flags & robotgpu.episodeFlagBit(.reference_blended) != 0);
            decisions_blending += @intFromBool(fleet.blends[env].isBlending());
            if (fleet.dones[env]) {
                continue;
            }
            try expectTrackingAlike(fleet, twin, env, decision, &judged_state);
        }
        try expectEqual(fleet.blends_given - blends_before, twin_blends);
        blends_seen += twin_blends;
    }
    try expect(blends_seen > 0);
    try expect(decisions_blending > 0);
}

test "the twin's blends are the CPU fleet's, bit for bit - its worlds, observations and tracking through blends" {
    try expectTwinBlendsAreTheFleets(testing_allocator);
}

test "the twin's reference skips are the CPU fleet's - the same worlds to the same frames, never a pushed one" {
    try expectTwinSkipsAreTheFleets(testing_allocator);
}

/// A PUSH ENDS A PLAN's FOLLOWING, AS A NEW EPISODE DOES (`push_worlds`, `begin_reset`): every world of the twin made
/// a planner following its plan at every decision before each of three decisions with pushes on a schedule and at
/// random - the twin and the fleet pushing alike (`expectTwinPushesAreTheFleets`) - and after each decision each
/// world's following read: none where the decision pushed the world or ended its episode, every decision still where
/// it did neither. The decision's own actions are the given ones: the plans are given by the host after the policy
/// acts (`Sim.followPlans`), which these decisions do not call.
fn expectPushEndsPlanFollowing(gpa: Allocator) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    fleet.options.pushes.every = 2;
    fleet.options.pushes.rate_per_second = 4.0;
    try twin.setTracking(fleet.trackingSettings(.{}));
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    const counters: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const every_decision: u32 = @backingInt(robotgpu.PlanFollowing.every_decision);
    const none: u32 = @backingInt(robotgpu.PlanFollowing.none);
    var stopped_by_a_push: u32 = 0;
    var kept_following: u32 = 0;
    for (0..3) |decision| {
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
            counters.plan_following.store(@intCast(character), 0, every_decision);
        }
        stepBothOneDecision(&matched, actions);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const flags: u32 = counters.episode_flags.load(world, 0);
            const pushed: bool = flags & robotgpu.episodeFlagBit(.pushed) != 0;
            const episode_ended: bool = flags & robotgpu.episodeFlagBit(.finished) != 0;
            const following: u32 = counters.plan_following.load(world, 0);
            const expected: u32 = if (pushed or episode_ended) none else every_decision;
            try expectEqual(expected, following);
            if (pushed) {
                stopped_by_a_push += 1;
            } else if (!episode_ended) {
                kept_following += 1;
            }
        }
    }
    // Both ways were met: pushed planners stopped, and planners neither pushed nor restarted kept to their plans.
    try expect(stopped_by_a_push > 0);
    try expect(kept_following > 0);
}

test "the twin: a push ends a plan's following, as a new episode does - a planner left alone keeps to its plan" {
    try expectPushEndsPlanFollowing(testing_allocator);
}

/// THE POLICY's INPUTS ON THE TWIN AGAINST THE TRAINER's, on worlds of their own: one whole decision, so every
/// character has left its start; then every world's row - the goal's features and the root target's slots, the
/// state's features, normalised (`policy_inputs_program`) - against the learner's own
/// (`track_resident.supertrackFeaturesInto`), with the root target on or off - and a normaliser of distinct numbers
/// for every feature, so a mean or a spread read at the wrong feature shows.
fn expectTwinPolicyInputsAreTheTrainers(
    gpa: Allocator,
    limb_stiffness: bool,
    root_target: bool,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet.action_width);
    defer gpa.free(actions);
    for (0..world_count) |character| {
        giveBothTheSameAction(fleet, twin, character, 0, 0.5, actions);
    }
    stepBothOneDecision(&matched, actions);
    // The normaliser, distinct numbers for every feature, given to the twin; then the twin's inputs.
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    for (means, spreads, 0..) |*mean, *spread, feature| {
        const position: f32 = @floatFromInt(feature);
        mean.* = 0.01 * position;
        spread.* = 0.5 + 0.001 * position;
    }
    twin.setFeatureNormalizer(means, spreads);
    robotgpu.g.P.options.setRootTarget(root_target);
    defer robotgpu.g.P.options.setRootTarget(false);
    twin.runProgram(&robotgpu.policy_inputs_program);
    // The trainer's own features of the same characters, with the same normaliser.
    var simulated_state: track.State = try .init(gpa, m.body_count);
    defer simulated_state.deinit(gpa);
    var reference_scratch: track.ReferenceScratch = try .init(gpa, m);
    defer reference_scratch.deinit(gpa);
    const raw_features: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(raw_features);
    const feature_scratch: track_resident.FeatureScratch = .{
        .simulated = &simulated_state,
        .reference = &reference_scratch,
        .raw_features = raw_features,
    };
    // The trainer's rule for the fleet: its normaliser, the root target as switched, a decision the fleet's own clock.
    const rule: track_resident.FeatureRule = .{
        .normalizer = .{ .mean = means, .spread = spreads },
        .root_target = root_target,
        .decision_steps = fleet.options.decide_every,
    };
    const goal_width: usize = feature_count + rbt.root_target_size;
    const input_width: usize = goal_width + feature_count;
    const trainer_row: []f32 = try gpa.alloc(f32, input_width);
    defer gpa.free(trainer_row);
    const twin_row: []f32 = try gpa.alloc(f32, input_width);
    defer gpa.free(twin_row);
    var targets_away: usize = 0;
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        const goal: []f32 = trainer_row[0..goal_width];
        const state: []f32 = trainer_row[goal_width..];
        track_resident.supertrackFeaturesInto(fleet, env, rule, feature_scratch, goal, state);
        twin.layout.world_f.policy_inputs.loadAll(world, twin_row);
        try expectWorldNumbersAlike("policy_inputs (the trainer's as the fleet's)", 0, env, trainer_row, twin_row);
        // With the target on, a character a decision into its clip is somewhere other than its next reference frame:
        // the slots are not all zero. Off, they are.
        const slots: []const f32 = goal[feature_count..];
        const slots_are_zero: bool = for (slots) |slot| {
            if (slot != 0) {
                break false;
            }
        } else true;
        if (!slots_are_zero) {
            targets_away += 1;
        }
    }
    const slots_as_switched: bool = if (root_target) targets_away == world_count else targets_away == 0;
    try expect(slots_as_switched);
}

test "the twin's policy inputs are the trainer's, bit for bit - goal and state features, normalised, the root target" {
    const gpa: Allocator = testing_allocator;
    try expectTwinPolicyInputsAreTheTrainers(gpa, false, false);
    try expectTwinPolicyInputsAreTheTrainers(gpa, true, false);
    try expectTwinPolicyInputsAreTheTrainers(gpa, false, true);
}

/// How many of a step's record clocks were in a blend, and how many placed (`expectRecordRowsAlike`).
const RecordClocksCounted = struct { blending: u32, placed: u32 };

/// ONE STEP's RECORD ROWS, the host's against the twin's (`expectTwinRecordRowsAreTheHosts`), part for part the same
/// bits - and how many of their clocks were blending or placed.
fn expectRecordRowsAlike(
    host_rows: []const f32,
    twin_rows: []const f32,
    world_count: u32,
    feature_count: u32,
    fleet_action_width: u32,
    device_action_count: u32,
) !RecordClocksCounted {
    const host_record: u32 = zn_mlp.latRecordWidth(feature_count, fleet_action_width);
    const record_numbers: u32 = zn_mlp.lat_record_clock_numbers + zn_mlp.lat_root_pose_numbers;
    const device_live_floats: u32 = feature_count + device_action_count + record_numbers;
    const host_action_at: u32 = zn_mlp.latRecordAction(feature_count);
    const host_clock_at: u32 = zn_mlp.latRecordClock(feature_count, fleet_action_width);
    const device_clock_at: u32 = zn_mlp.latRecordClock(feature_count, device_action_count);
    var counted: RecordClocksCounted = .{ .blending = 0, .placed = 0 };
    for (0..world_count) |env| {
        const host_row: []const f32 = host_rows[env * host_record ..][0..host_record];
        const twin_row: []const f32 = twin_rows[env * device_live_floats ..][0..device_live_floats];
        const host_features: []const f32 = host_row[0..feature_count];
        const twin_features: []const f32 = twin_row[0..feature_count];
        try expectWorldNumbersAlike("a record's features", 1, env, host_features, twin_features);
        const host_action: []const f32 = host_row[host_action_at..][0..fleet_action_width];
        const twin_action: []const f32 = twin_row[host_action_at..][0..fleet_action_width];
        try expectWorldNumbersAlike("a record's action", 1, env, host_action, twin_action);
        // The limbs' numbers the fleet's action does not have: zeros on the device.
        const limb_numbers: []const f32 = twin_row[host_action_at + fleet_action_width .. device_clock_at];
        for (limb_numbers) |limb_number| {
            try expectEqual(@as(f32, 0), limb_number);
        }
        const clock_numbers: u32 = zn_mlp.lat_record_clock_numbers;
        const host_clock: []const f32 = host_row[host_clock_at..][0..clock_numbers];
        const twin_clock: []const f32 = twin_row[device_clock_at..][0..clock_numbers];
        try expectWorldNumbersAlike("a record's clock", 1, env, host_clock, twin_clock);
        const clock: rbt.ReferenceClock = .ofNumbers(host_clock[0..clock_numbers].*);
        counted.blending += @intFromBool(clock.blend.isBlending());
        counted.placed += @intFromBool(!clock.placement.isNone());
        // The root's world pose after the clock: where the character stood, the same bits.
        const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
        const host_pose_at: u32 = zn_mlp.latRecordRootPose(feature_count, fleet_action_width);
        const device_pose_at: u32 = zn_mlp.latRecordRootPose(feature_count, device_action_count);
        const host_pose: []const f32 = host_row[host_pose_at..][0..pose_numbers];
        const twin_pose: []const f32 = twin_row[device_pose_at..][0..pose_numbers];
        try expectWorldNumbersAlike("a record's root pose", 1, env, host_pose, twin_pose);
        // Not the numbers of no pose at all: the root has a place in the world.
        const has_a_rotation: bool = host_pose[3] != 0 or host_pose[4] != 0 or host_pose[5] != 0 or host_pose[6] != 0;
        try expect(has_a_rotation);
    }
    return counted;
}

test "the trainer learns a fleet's whole action - the joints' offsets, then each limb's stiffness" {
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, true, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const m: *rbt.Model = &matched.setup.imported.model;
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    @memset(means, 0.0);
    @memset(spreads, 1.0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
    const learner: *track_resident.Resident(zn_mlp) = try .init(gpa, &host, fleet, normalizer, .{
        .rows = 4,
        .window = 4,
        .hidden = 16,
        .policy_hidden = 16,
        .collect = 4,
    });
    defer learner.deinit();
    // The fleet's action holds a stiffness a limb after the offsets; the kit and the ring are that wide.
    const offset_count: u32 = @intCast(track.actionSize(m));
    const action_width: u32 = @intCast(fleet.action_width);
    try expect(action_width > offset_count);
    try expectEqual(action_width, learner.kit.actions);
    try expectEqual(action_width - offset_count, learner.kit.stiffness_count);
    const feature_width: u32 = @intCast(feature_count);
    try expectEqual(zn_mlp.latRecordWidth(feature_width, action_width), learner.data.ring.record);
    // A round of acting: the policy chooses every number of the action, and every one given is finite.
    learner.act(4, 1.0);
    try expectEqual(@as(u64, 0), learner.nonfinite_actions);
    for (fleet.applied_actions) |given| {
        try expect(isFinite(given));
    }
}

test "a trainer made to act through a simulator: its rows placed after its buffers, its windows from kept books" {
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, true, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const m: *rbt.Model = &matched.setup.imported.model;
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    @memset(means, 0.0);
    @memset(spreads, 1.0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
    const learner: *track_resident.Resident(zn_mlp) = try .init(gpa, &host, fleet, normalizer, .{
        .rows = 4,
        .window = 4,
        .hidden = 16,
        .policy_hidden = 16,
        .collect = 4,
    });
    defer learner.deinit();
    // Acting on the fleet first, for long enough that its replay - and the ring - hold whole windows.
    learner.act(48, 1.0);
    try expect(learner.drawWindows(0));
    const used_before: u32 = learner.buffers_used.acts_floats;
    const input_stride: u32 = twin.layout.world_f.policy_inputs.stride;
    const action_stride: u32 = twin.layout.world_f.actions.stride;
    try learner.acceptDeviceActing(0, matched.world_count, input_stride, action_stride);
    const acting: track_resident.Resident(zn_mlp).DeviceActing = learner.device_acting.?;
    // The rows follow everything the learner used, at the simulator's strides, and the report counts them.
    try expect(acting.rows.inputs_at >= used_before);
    try expectEqual(input_stride, acting.rows.input_stride);
    try expectEqual(action_stride, acting.rows.raw_stride);
    try expect(learner.buffers_used.acts_floats > used_before);
    // The windows are drawn from the kept books now: empty, so none - where the fleet's replay gave one.
    try expect(!learner.drawWindows(0));
}

test "a student's lane's size: a share of the fleet, one character at least, none without a student" {
    const student: kit_mod.FlowSettings = .{ .student = true, .lane_share = 0.0625 };
    try expectEqual(@as(u32, 64), student.laneCharacters(1024));
    try expectEqual(@as(u32, 4), student.laneCharacters(64));
    try expectEqual(@as(u32, 1), student.laneCharacters(8));
    try expectEqual(@as(u32, 1), student.laneCharacters(2));
    // Every character at most; none where the student only watches, or where there is no student.
    const whole_fleet: kit_mod.FlowSettings = .{ .student = true, .lane_share = 1 };
    try expectEqual(@as(u32, 16), whole_fleet.laneCharacters(16));
    const watching: kit_mod.FlowSettings = .{ .student = true };
    try expectEqual(@as(u32, 0), watching.laneCharacters(1024));
    const no_student: kit_mod.FlowSettings = .{ .lane_share = 0.25 };
    try expectEqual(@as(u32, 0), no_student.laneCharacters(1024));
}

test "a trainer with a student's lane: its first characters, their rows reserved when it is made to act on a device" {
    // A learner with a student flow and a lane of half the characters, on the matched fleet's two: one character in
    // the lane, the first. Made to act through a simulator, it reserves the student's lane over the acting rows - a
    // lane of one row, its corrections a row for every world - in the place a correcting flow's rows would take.
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const m: *rbt.Model = &matched.setup.imported.model;
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    @memset(means, 0.0);
    @memset(spreads, 1.0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
    const learner: *track_resident.Resident(zn_mlp) = try .init(gpa, &host, fleet, normalizer, .{
        .rows = 4,
        .window = 4,
        .hidden = 16,
        .policy_hidden = 16,
        .collect = 4,
        .flow = .{ .student = true, .fpo_rows = 0, .hidden_width = 16, .step_share = 0, .lane_share = 0.5 },
    });
    defer learner.deinit();
    try expectEqual(@as(u32, 1), learner.studentLaneCount());
    try expect(learner.inStudentLane(0));
    try expect(!learner.inStudentLane(1));
    try expect(!learner.flowActs());
    const input_stride: u32 = twin.layout.world_f.policy_inputs.stride;
    const action_stride: u32 = twin.layout.world_f.actions.stride;
    try learner.acceptDeviceActing(0, matched.world_count, input_stride, action_stride);
    const acting: track_resident.Resident(zn_mlp).DeviceActing = learner.device_acting.?;
    const part: LatentKit(zn_mlp).FlowActingPart = acting.flow orelse return error.NoLane;
    try expect(part == .student_lane);
    const lane: LatentKit(zn_mlp).StudentLane = part.student_lane;
    try expectEqual(@as(u32, 1), lane.lane_rows);
    try expectEqual(@as(u32, 1), lane.actor.sampler.rows);
    try expect(lane.corrections_at >= acting.rows.inputs_at);
    try expectEqual(lane.corrections_at, part.correctionsAt());
    try expect(learner.data.pose_ring != null);
}

test "a judged student in one Euler step: the judging's own sampler, the learner's left at its five" {
    // A learner with a student flow, its weights made distinct numbers so that its velocity changes with the flow's
    // time. A judging lent from it samples the student in the flow's own five steps; set to one step it samples
    // another action, the learner's student still at five; set back, its five-step action again, bit for bit.
    const gpa: Allocator = testing_allocator;
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    @memset(means, 0.0);
    @memset(spreads, 1.0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
    const learner: *track_resident.Resident(zn_mlp) = try .init(gpa, &host, matched.fleet, normalizer, .{
        .rows = 4,
        .window = 4,
        .hidden = 16,
        .policy_hidden = 16,
        .collect = 4,
        .flow = .{ .student = true, .fpo_rows = 0, .hidden_width = 16, .step_share = 0 },
    });
    defer learner.deinit();
    for (learner.host.flow_mirror, 0..) |*weight, index| {
        weight.* = 0.2 * @sin(0.37 * _f32(index));
    }
    var judging: track_resident.Resident(zn_mlp).Judging = learner.lendJudging();
    const own_steps: u32 = learner.options.flow.euler_steps;
    try expectEqual(@as(u32, 5), own_steps);
    try expectEqual(own_steps, judging.studentEulerSteps());
    // One condition for every sample: a goal and a state of distinct numbers, an action before, no noise.
    for (judging.host.goal, 0..) |*number, index| {
        number.* = 0.1 * @cos(0.5 * _f32(index));
    }
    for (judging.host.z, 0..) |*number, index| {
        number.* = 0.1 * @sin(0.3 * _f32(index));
    }
    const action_width: usize = judging.host.raw.len;
    const applied: []f32 = try gpa.alloc(f32, action_width);
    defer gpa.free(applied);
    @memset(applied, 0.05);
    judging.host.applied = applied;
    const no_noise: []f32 = try gpa.alloc(f32, action_width);
    defer gpa.free(no_noise);
    @memset(no_noise, 0);
    const in_five: []f32 = try gpa.alloc(f32, action_width);
    defer gpa.free(in_five);
    judging.host.studentRow(no_noise);
    @memcpy(in_five, judging.host.raw);
    // In one step: another action; the learner's student still at its own steps.
    judging.setStudentEulerSteps(1);
    try expectEqual(@as(u32, 1), judging.studentEulerSteps());
    try expectEqual(own_steps, learner.host.student.?.flow.options.euler_steps);
    judging.host.studentRow(no_noise);
    try expect(!eql(f32, in_five, judging.host.raw));
    // Back at five, the same action as before.
    judging.setStudentEulerSteps(own_steps);
    judging.host.studentRow(no_noise);
    try expectEqualSlices(f32, in_five, judging.host.raw);
}

test "a pose student's examples: the command before from the record before, the clean label, the row not drawn" {
    // A POSE STUDENT's EXAMPLES, gathered (`zn_mlp.lat_gather_pose_student`) on the CPU backend from a ring of three
    // worlds and five slots and a pose ring of three slots beside it - a span of its own - with an action of three
    // joints' numbers and two limbs' stiffnesses, every number of the rings its own. Three rows:
    //
    //     row 0   world 0, the first world - a student's lane's, were there one: gathered and weighed as any other
    //     row 1   world 2, its record at the ring's slot 0 - the record before it at the ring's LAST slot, the ring
    //             wrapping - and at the pose ring's slot 0, the record before it at the pose ring's last
    //     row 2   no record drawn: its condition and its label zeros, weighed 0
    //
    // A joint's condition is the pose record before's ACTED aim, its label the filter undone from it toward the
    // record's CLEAN aim (`rbt.askedActionNumber`); a limb's condition is the stiffness the ring's record before
    // gave, its label the stiffness the pose record holds as asked. Bit for bit: the same arithmetic.
    const features: u32 = 5;
    const actions: u32 = 5;
    const limbs: u32 = 2;
    const joints: u32 = actions - limbs;
    const envs: u32 = 3;
    const capacity: u32 = 5;
    const pose_capacity: u32 = 3;
    const rows: u32 = 3;
    const record_width: u32 = comptime zn_mlp.latRecordWidth(features, actions);
    const pose_width: u32 = comptime zn_mlp.latPoseRecordWidth(joints, limbs);
    const pose_layout: rbt.PoseRecordLayout = .{ .joint_numbers = joints, .limb_count = limbs };
    try expectEqual(@as(u32, 8), pose_width);
    const pose_ring_at: u32 = capacity * envs * record_width;
    const ring_floats: u32 = pose_ring_at + pose_capacity * envs * pose_width;
    var ring: [ring_floats]f32 = undefined;
    for (&ring, 0..) |*number, index| {
        number.* = 0.013 * _f32(index % 89) - 0.4;
    }
    const starts_at: u32 = 0;
    const pose_slots_at: u32 = starts_at + rows * 2;
    const applied_at: u32 = pose_slots_at + rows * 2;
    const labels_at: u32 = applied_at + rows * actions;
    const weights_at: u32 = labels_at + rows * actions;
    const acts_floats: u32 = weights_at + rows;
    // Every number a row's threads write starts as a value none of them writes.
    var acts: [acts_floats]f32 = @splat(7);
    const start_worlds = [rows]u32{ 0, 2, 1 };
    const start_slots = [rows]u32{ 3, 0, 4 };
    const pose_slots = [rows]f32{ 1, 0, -1 };
    const pose_slots_before = [rows]f32{ 0, 2, -1 };
    for (0..rows) |row| {
        acts[starts_at + row * 2] = _f32(start_worlds[row]);
        acts[starts_at + row * 2 + 1] = _f32(start_slots[row]);
        acts[pose_slots_at + row * 2] = pose_slots[row];
        acts[pose_slots_at + row * 2 + 1] = pose_slots_before[row];
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = acts_floats;
    host.upload(.acts, &acts);
    host.uploadAt(.ring, 0, &ring);
    const offsets_share: f32 = 0.25;
    host.params = .{
        .rows = rows,
        .lat_features = features,
        .lat_actions = actions,
        .lat_stiffness_count = limbs,
        .lat_filter = offsets_share,
        .lat_envs = envs,
        .lat_capacity = capacity,
        .ring_off = 0,
        .u_off = pose_ring_at,
        .starts_off = starts_at,
        .t_off = pose_slots_at,
        .y_off = applied_at,
        .z_off = labels_at,
        .v_off = weights_at,
    };
    host.run("lat_gather_pose_student", rows * actions);
    const gathered: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const drawn_rows: u32 = 2;
    for (0..drawn_rows) |row| {
        const world: u32 = start_worlds[row];
        const pose_slot: u32 = @trunc(pose_slots[row]);
        const pose_slot_before: u32 = @trunc(pose_slots_before[row]);
        const pose_at: u32 = pose_ring_at + (pose_slot * envs + world) * pose_width;
        const pose_before_at: u32 = pose_ring_at + (pose_slot_before * envs + world) * pose_width;
        // The ring's record before: a slot back, the first slot's the last.
        const slot_before: u32 = (start_slots[row] + capacity - 1) % capacity;
        const record_before_at: u32 = (slot_before * envs + world) * record_width;
        const row_at: usize = row * actions;
        for (0..joints) |number| {
            const before: f32 = ring[pose_before_at + pose_layout.actedAimAt() + number];
            const clean_aim: f32 = ring[pose_at + pose_layout.cleanAimAt() + number];
            const label: f32 = rbt.askedActionNumber(offsets_share, clean_aim, before);
            try expectEqual(before, gathered[applied_at + row_at + number]);
            try expectEqual(label, gathered[labels_at + row_at + number]);
        }
        for (joints..actions) |number| {
            const limb: usize = number - joints;
            const given_before: f32 = ring[record_before_at + zn_mlp.latRecordAction(features) + number];
            const asked: f32 = ring[pose_at + pose_layout.cleanStiffnessesAt() + limb];
            try expectEqual(given_before, gathered[applied_at + row_at + number]);
            try expectEqual(asked, gathered[labels_at + row_at + number]);
        }
    }
    // The row no record was drawn for: zeros, where the seven stood.
    const undrawn_at: usize = drawn_rows * actions;
    for (0..actions) |number| {
        try expectEqual(@as(f32, 0), gathered[applied_at + undrawn_at + number]);
        try expectEqual(@as(f32, 0), gathered[labels_at + undrawn_at + number]);
    }
    // Every drawn row is taught, whatever its world; the undrawn row weighs nothing.
    try expectEqualSlices(f32, &.{ 1, 1, 0 }, gathered[weights_at..][0..rows]);
}

/// THE TWIN's RECORD ROWS AGAINST THE HOST's, on worlds of their own. One whole decision first, so every character has
/// left its start. Then, decision after decision, both are given the decision's action, and the twin packs every
/// world's record where the fleet's `step` records - after the action, before the physics (`observe_program` for the
/// state as it is, then `record_program`). Both step; the fleet's replay then holds that decision's record, and the
/// host packs its own rows from it (`ResidentData.buildStepRecords`). Part for part the two rows must be the same bits:
///
///     the host's row     [ features | the fleet's action                    | clock | root pose ]
///     the device's row   [ features | the fleet's action | limbs, as zeros  | clock | root pose ]
///
/// The device's action is always `counts.action_count` wide: a world keeps room for the limbs' stiffnesses whether
/// the task uses them or not, and with the limbs' stiffness off those numbers are zero. With it on, the two rows
/// have one layout. With `blends`, the references blend often (`track.ReferenceBlends`): the clocks compared then
/// include records in the middle of a blend - its leaving playhead and trajectory frame - and records placed by a
/// blend that has ended, each seen at least once.
fn expectTwinRecordRowsAreTheHosts(
    gpa: Allocator,
    limb_stiffness: bool,
    blends: bool,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    if (blends) {
        fleet.options.blends = .{ .rate_per_second = 12, .seconds = 0.15 };
        fleet.options.task.termination.grace_steps = 0;
        try twin.setTracking(fleet.trackingSettings(.{}));
    }
    const fleet_action_width: u32 = @intCast(fleet.action_width);
    const device_action_count: u32 = twin.counts.action_count;
    try expect(device_action_count >= fleet_action_width);
    const actions: []f32 = try gpa.alloc(f32, world_count * fleet_action_width);
    defer gpa.free(actions);
    for (0..world_count) |character| {
        giveBothTheSameAction(fleet, twin, character, 0, 0.5, actions);
    }
    stepBothOneDecision(&matched, actions);
    const feature_count: u32 = @intCast(rbt.localSize(m.body_count));
    const record_numbers: u32 = zn_mlp.lat_record_clock_numbers + zn_mlp.lat_root_pose_numbers;
    const device_live_floats: u32 = feature_count + device_action_count + record_numbers;
    const twin_rows: []f32 = try gpa.alloc(f32, world_count * device_live_floats);
    defer gpa.free(twin_rows);
    // A world's block on the device is the length of a record in a ring made for the device's action.
    const device_record: u32 = zn_mlp.latRecordWidth(feature_count, device_action_count);
    try expectEqual(device_record, twin.layout.world_f.records.stride);
    const host_record: u32 = zn_mlp.latRecordWidth(feature_count, fleet_action_width);
    const host_rows: []f32 = try gpa.alloc(f32, world_count * host_record);
    defer gpa.free(host_rows);
    // Each clip's first row among the tables' rows: the frames of the clips before it.
    const clip_rows: []u32 = try gpa.alloc(u32, fleet.clips.len);
    defer gpa.free(clip_rows);
    var rows_so_far: u32 = 0;
    for (fleet.clips, clip_rows) |clip, *first_row| {
        first_row.* = rows_so_far;
        rows_so_far += @intCast(clip.frame_count);
    }
    var scratch_data: rbt.Data = try .init(gpa, m);
    defer scratch_data.deinit();
    var scratch_state: track.State = try .init(gpa, m.body_count);
    defer scratch_state.deinit(gpa);
    const decisions: usize = if (blends) 16 else 1;
    var clocks_blending: u32 = 0;
    var clocks_placed: u32 = 0;
    for (1..decisions + 1) |decision| {
        // The decision's action on both, then the twin's rows - before the physics.
        for (0..world_count) |character| {
            giveBothTheSameAction(fleet, twin, character, decision, 0.5, actions);
        }
        twin.runProgram(&robotgpu.observe_program);
        twin.runProgram(&robotgpu.record_program);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const twin_row: []f32 = twin_rows[env * device_live_floats ..][0..device_live_floats];
            twin.layout.world_f.records.loadAll(world, twin_row);
        }
        stepBothOneDecision(&matched, actions);
        // The host's rows of the same decision, from the fleet's replay: the record it has just appended.
        const index: u64 = fleet.replay.written[0] - 1;
        ResidentData(zn_mlp).buildStepRecords(
            fleet,
            index,
            feature_count,
            fleet_action_width,
            clip_rows,
            &scratch_data,
            &scratch_state,
            host_rows,
        );
        const counted: RecordClocksCounted = try expectRecordRowsAlike(
            host_rows,
            twin_rows,
            world_count,
            feature_count,
            fleet_action_width,
            device_action_count,
        );
        clocks_blending += counted.blending;
        clocks_placed += counted.placed;
    }
    if (blends) {
        try expect(clocks_blending > 0);
        try expect(clocks_placed > 0);
    }
}

test "the twin's record rows are the host's, bit for bit - features, action, clock and root pose" {
    const gpa: Allocator = testing_allocator;
    // The offsets alone, and the offsets with a stiffness per limb.
    try expectTwinRecordRowsAreTheHosts(gpa, false, false);
    try expectTwinRecordRowsAreTheHosts(gpa, true, false);
}

test "the twin's record clocks are the host's through blends - the leaving playhead, the frame, the placement" {
    try expectTwinRecordRowsAreTheHosts(testing_allocator, false, true);
}

/// THE SPREAD OF EACH NUMBER OF A WORLD's EXPLORATION, as the CPU's rule gives it from the fleet's model, into `out`
/// (a number per number of the action): `spread` for a tracker's every number; for a world commanded by pose
/// (`commands_pose`), each joint's numbers at the spread that moves its target a tracker's radians
/// (`rbt.poseCommandSpread` of the joint's range, `rbt.poseCommandRange`), and its limbs' stiffnesses, after them, at
/// `spread`.
fn explorationSpreadsInto(
    fleet: *const track.Fleet,
    commands_pose: bool,
    spread: f32,
    out: []f32,
) void {
    @memset(out, spread);
    if (!commands_pose) {
        return;
    }
    const m: *const rbt.Model = fleet.m;
    const reach: f32 = fleet.options.action_scale;
    const root_dofs: usize = rbt.rootDofCount(m);
    for (0..m.joint_count) |joint| {
        const joint_type: rbt.JointType = m.joint_type[joint];
        if (joint_type == .free) {
            continue;
        }
        const range: rbt.PoseCommandRange = rbt.poseCommandRange(m, fleet.rotation_boxes, joint, reach);
        const lane_spreads: [4]f32 = rbt.poseCommandSpread(range, reach, spread);
        const first_number: usize = m.joint_first_dof[joint] - root_dofs;
        const dof_count: usize = joint_type.dofCount();
        @memcpy(out[first_number..][0..dof_count], lane_spreads[0..dof_count]);
    }
}

/// THE EXPLORATION ON THE TWIN AGAINST ITS DRAWS, on worlds of their own: every world's choices set to known numbers,
/// then given at a spread of 0.3 with no action filter (`giveActions`): each explored number is its choice plus
/// `rbt.explorationNoise` at this seed, world, decision and number, exactly - white at decision 11; then through the
/// trainer's noise filter at a share of 0.25 (`rbt.NoiseFilter`) at decision 40, its sum of 25 draws whole; then
/// white again with the spread grown by each world's trouble (`rbt.troubledSpread` at a gain of 1), the worlds'
/// troubles set apart - world w's bodies 4 w cm off; last, the same gain before the pushes have begun - the spread
/// alone, at every world's trouble. Only the numbers that are the action are explored: without the limbs' stiffness,
/// the limbs' numbers pass as they were chosen.
///
/// WITH A LANE (`lane`, worlds commanded by pose beside the trackers): a lane world's joints' numbers are explored at
/// the spread that moves their targets a tracker's radians, as the CPU's rule gives it from the fleet's model
/// (`explorationSpreadsInto`) - the same draws at another size - and its limbs' stiffnesses as a tracker's.
fn expectTwinExplorationIsItsDraws(
    gpa: Allocator,
    limb_stiffness: bool,
    lane: rbt.PoseCommandWorlds,
) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const action_count: u32 = twin.counts.action_count;
    const explored_width: u32 = if (limb_stiffness) action_count else action_count - twin.counts.limb_count;
    const spread: f32 = 0.3;
    // A lane's records read as a tracker's only with the physics-rate filter at 1 (`Fleet.trackingSettings`).
    if (lane.count > 0) {
        fleet.options.action_filter = 1;
    }
    const number_spreads: []f32 = try gpa.alloc(f32, action_count);
    defer gpa.free(number_spreads);
    var lane_spreads_scaled: u32 = 0;
    const noise_shares = [4]f32{ 1, 0.25, 1, 1 };
    const explored_decisions = [4]u32{ 11, 40, 12, 13 };
    const trouble_gains = [4]f32{ 0, 0, 1, 1 };
    const pushes_begun = [4]bool{ true, true, true, false };
    for (
        noise_shares,
        explored_decisions,
        trouble_gains,
        pushes_begun,
    ) |noise_share, explored_decision, trouble_gain, pushes_have_begun| {
        const trouble: rbt.ExplorationTrouble = .{ .gain = trouble_gain };
        const acting: rbt.TrainerActing = .{ .noise = noise_share, .trouble = trouble, .pose_lane = lane };
        try twin.setTracking(fleet.trackingSettings(acting));
        const noise_filter: rbt.NoiseFilter = .ofShare(noise_share);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            for (0..action_count) |index| {
                const action: u32 = @intCast(index);
                state.chosen_actions.store(world, action, knownChoice(world, action));
            }
            // World w's bodies 4 w cm off the re-anchored reference, as a judgement left them.
            const metres_off: f32 = 0.04 * _f32(env);
            state.trouble_errors.store(world, 0, metres_off * metres_off);
        }
        const exploring_clock: robotgpu.DecisionClock = .{
            .number = explored_decision,
            .push_top_share = 0,
            .pushes_have_begun = pushes_have_begun,
            .exploration_spread = spread,
        };
        twin.giveActions(exploring_clock);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const trouble_share: f32 = rbt.troubleShare(state.trouble_errors.load(world, 0), trouble.scale);
            const troubled_spread: f32 = rbt.troubledSpread(spread, trouble, trouble_share);
            const world_spread: f32 = if (pushes_have_begun) troubled_spread else spread;
            const in_lane: bool = lane.holds(world);
            explorationSpreadsInto(fleet, in_lane, world_spread, number_spreads);
            for (0..action_count) |index| {
                const action: u32 = @intCast(index);
                const choice: f32 = knownChoice(world, action);
                const seed: u32 = fleet.draw_seed;
                const decision: u32 = explored_decision;
                const number_spread: f32 = number_spreads[index];
                const noise: f32 = rbt.explorationNoise(seed, world, decision, action, number_spread, noise_filter);
                const is_explored: bool = action < explored_width;
                const expected: f32 = if (is_explored) choice + noise else choice;
                try expectEqual(expected, state.actions.load(world, action));
                lane_spreads_scaled += @intFromBool(in_lane and number_spread != world_spread);
            }
        }
    }
    // A lane was explored at other spreads than its trackers': the check read the scaling, not its absence.
    if (lane.count > 0) {
        try expect(lane_spreads_scaled > 0);
    }
}

test "the twin's exploration is its draws, exactly - only the numbers that are the action" {
    const gpa: Allocator = testing_allocator;
    const no_lane: rbt.PoseCommandWorlds = .{};
    try expectTwinExplorationIsItsDraws(gpa, false, no_lane);
    try expectTwinExplorationIsItsDraws(gpa, true, no_lane);
}

test "the twin's exploration in a lane: a pose world's joints at the spreads of a tracker's radians, its limbs alike" {
    const gpa: Allocator = testing_allocator;
    // The second of the two worlds commanded by pose, beside a tracker - with the limbs' stiffness and without.
    const lane: rbt.PoseCommandWorlds = .{ .first = 1, .count = 1 };
    try expectTwinExplorationIsItsDraws(gpa, false, lane);
    try expectTwinExplorationIsItsDraws(gpa, true, lane);
}

/// THE ACTION FILTER AT EACH DECISION ON THE TWIN AGAINST THE TRAINER's RULE, on worlds of their own: first every world
/// given known actions with no filter - the actions "given before"; then the filter's shares mirrored (0.25 for the
/// joints' offsets, 0.5 for the limbs' stiffnesses) and new choices given with no exploration, the first of each
/// world's not finite (`filter_decision`). Against the trainer's rule (`giveAction`): a choice that is not finite asks
/// for nothing, and every number is `rbt.filteredActionNumber` at its own share.
fn expectTwinDecisionFilterIsTheTrainers(gpa: Allocator, limb_stiffness: bool) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, limb_stiffness, .tracker);
    defer matched.deinit(gpa);
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const action_count: u32 = twin.counts.action_count;
    const offset_count: u32 = action_count - twin.counts.limb_count;
    const quiet_clock: robotgpu.DecisionClock = .{
        .number = 11,
        .push_top_share = 0,
        .exploration_spread = 0,
    };
    // The actions given before: known choices, given with no filter, then read back.
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        for (0..action_count) |index| {
            const action: u32 = @intCast(index);
            state.chosen_actions.store(world, action, knownChoice(world, action));
        }
    }
    twin.giveActions(quiet_clock);
    const given_before: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(given_before);
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        state.actions.loadAll(world, given_before[env * action_count ..][0..action_count]);
    }
    // The trainer's shares, mirrored with the fleet's settings; then new choices, the first of each world's not finite.
    const shares: rbt.TrainerActing = .{ .offsets = 0.25, .stiffness = 0.5 };
    try twin.setTracking(fleet.trackingSettings(shares));
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        for (0..action_count) |index| {
            const action: u32 = @intCast(index);
            const is_first: bool = action == 0;
            const finite_choice: f32 = -0.02 * _f32(action + 3 * world);
            const choice: f32 = if (is_first) nan(f32) else finite_choice;
            state.chosen_actions.store(world, action, choice);
        }
    }
    twin.giveActions(quiet_clock);
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        for (0..action_count) |index| {
            const action: u32 = @intCast(index);
            const is_first: bool = action == 0;
            const finite_choice: f32 = -0.02 * _f32(action + 3 * world);
            // A choice that is not finite asks for nothing.
            const asked: f32 = if (is_first) 0.0 else finite_choice;
            const is_offset: bool = action < offset_count;
            const share: f32 = if (is_offset) shares.offsets else shares.stiffness;
            const previous: f32 = given_before[env * action_count + index];
            const expected: f32 = rbt.filteredActionNumber(share, asked, previous);
            try expectEqual(expected, state.actions.load(world, action));
        }
    }
}

test "the twin's decision filter is the trainer's rule, exactly - offsets at 0.25, stiffnesses at 0.5" {
    const gpa: Allocator = testing_allocator;
    try expectTwinDecisionFilterIsTheTrainers(gpa, false);
    try expectTwinDecisionFilterIsTheTrainers(gpa, true);
}

/// THE CLOSED LOOP ON THE TWIN, AGAINST THE TRAINER: a trainer on a fleet made alike with the device's twin
/// (`MatchedFleetAndTwin`, built fresh, so no earlier check's steps lie on either side) - one deterministic decision,
/// then sixty with exploration, the trainer acting on its fleet and the twin acting through the trainer's own kit
/// (`actOnTwin`): every decision's actions, everything each world carries and its rewards alike to the bit, through
/// episodes ending and starting again. The trainer
/// learns the joints' offsets alone, so the fleet has no limb stiffness.
fn expectClosedLoopIsTheTrainers(gpa: Allocator) !void {
    var matched: MatchedFleetAndTwin = undefined;
    try matched.init(gpa, false, .tracker);
    defer matched.deinit(gpa);
    const m: *rbt.Model = &matched.setup.imported.model;
    const fleet: *track.Fleet = matched.fleet;
    const twin: robotgpu.CpuTwin = matched.twin;
    const world_count: u32 = matched.world_count;
    const physics_steps: u32 = matched.physics_steps;
    const twin_positions: []f32 = try gpa.alloc(f32, fleet.data[0].joint_positions.len);
    defer gpa.free(twin_positions);
    const twin_velocities: []f32 = try gpa.alloc(f32, fleet.data[0].joint_velocities.len);
    defer gpa.free(twin_velocities);
    // The policy's normaliser - distinct numbers for every feature - given to the twin and the trainer alike.
    const feature_count: usize = rbt.localSize(m.body_count);
    const means: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(means);
    const spreads: []f32 = try gpa.alloc(f32, feature_count);
    defer gpa.free(spreads);
    for (means, spreads, 0..) |*mean, *spread_of_feature, feature| {
        const position: f32 = @floatFromInt(feature);
        mean.* = 0.01 * position;
        spread_of_feature.* = 0.5 + 0.001 * position;
    }
    twin.setFeatureNormalizer(means, spreads);
    const normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
    // ONE DECISION FIRST: the trainer acts deterministically (the judge's actor - the policy's mean action, through
    // the action filter, reading each character's last given action) and the twin acts through the trainer's own kit
    // (`actOnTwin`), both from the same previous actions and with no exploration; every world's actions alike.
    var learner_host: compute_host.Compute(zn_mlp) = .initCpu();
    const learner_options: track_resident.Options = .{ .rows = 8, .window = 8, .hidden = 32, .policy_hidden = 32 };
    const learner: *track_resident.Resident(zn_mlp) = try .init(gpa, &learner_host, fleet, normalizer, learner_options);
    defer learner.deinit();
    const learner_kit: LatentKit(zn_mlp) = learner.kit;
    // The acting rows after everything the trainer's kit and its data path hold.
    var acting_layout: kit_mlp.KitLayout = .{
        .acts_floats = learner.data.end,
        .params_floats = learner_kit.p_at + learner_kit.policy_count,
        .dacts_floats = learner_kit.dtotal,
    };
    const world_arrays: robotgpu.WorldStateLayout = robotgpu.g.P.layout.world_f;
    const input_stride: u32 = world_arrays.policy_inputs.stride;
    const action_stride: u32 = world_arrays.actions.stride;
    const acting: LatentKit(zn_mlp).PolicyRows = learner_kit.reservePolicyRows(
        &acting_layout,
        world_count,
        input_stride,
        action_stride,
    );
    learner_host.element_count = @max(learner_host.element_count, acting_layout.acts_floats);
    learner.syncMirror();
    // The twin gives its actions through the trainer's filter: its shares, mirrored with the fleet's settings.
    const trainer_filter: rbt.TrainerActing = .{
        .offsets = learner.options.filter,
        .stiffness = learner.options.stiffness_filter,
    };
    try twin.setTracking(fleet.trackingSettings(trainer_filter));
    // The twin's goals as the trainer's: the root target's slots filled where the trainer's are, as the host sets them
    // from the trainer's options (`Sim.setRootTarget`).
    robotgpu.g.P.options.setRootTarget(learner.options.root_target);
    defer robotgpu.g.P.options.setRootTarget(false);
    // Both sides from the same previous actions: the judge's slots start as the twin's. The twin's rows have room
    // for each limb's stiffness after the joints' offsets; the trainer's slots hold the offsets alone.
    const world_f: []f32 = robotgpu.wholeArena(.world_f, &robotgpu.g.B);
    const trainer_width: usize = learner.host.raw.len;
    const trainer_actions: []f32 = try gpa.alloc(f32, world_count * trainer_width);
    defer gpa.free(trainer_actions);
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        const twin_offsets: []const f32 = world_f[world_arrays.actions.at(world, 0)..][0..trainer_width];
        @memcpy(trainer_actions[env * trainer_width ..][0..trainer_width], twin_offsets);
    }
    var judging: track_resident.Resident(zn_mlp).Judging = learner.lendJudging();
    const judge: track.Actor = judging.actor(.policy);
    judge.act(judge.context, fleet, trainer_actions);
    const closed_loop_clock: robotgpu.DecisionClock = .{
        .number = 1,
        .push_top_share = 0,
        .exploration_spread = 0,
    };
    actOnTwin(learner_kit, &learner_host, acting, twin, closed_loop_clock);
    for (0..world_count) |env| {
        const world: u32 = @intCast(env);
        const twin_offsets: []const f32 = world_f[world_arrays.actions.at(world, 0)..][0..trainer_width];
        const trainer_offsets: []const f32 = trainer_actions[env * trainer_width ..][0..trainer_width];
        try expectEqualSlices(f32, trainer_offsets, twin_offsets);
    }
    // THEN 160 DECISIONS WITH EXPLORATION, through episodes ending and starting again: the trainer acting and
    // stepping its fleet (`act`), the twin acting through the trainer's kit at the same decision's number and spread,
    // then one whole decision (`stepDecision`); the trainer's slots begin where the twin's actions are.
    @memcpy(learner.actions, trainer_actions);
    const noise_scale: f32 = 1.0;
    const spread: f32 = noise_scale * learner.options.sigma;
    const decision_count: usize = 160;
    const mixture: []f32 = try gpa.alloc(f32, fleet.bins_start[1]);
    defer gpa.free(mixture);
    var ended_episodes: usize = 0;
    // Every world's observation as the fleet makes it, one row after another (`Fleet.observe`), and the twin's row.
    const observation_size: usize = track.observationSize(m);
    const fleet_observations: []f32 = try gpa.alloc(f32, world_count * observation_size);
    defer gpa.free(fleet_observations);
    const twin_observation: []f32 = try gpa.alloc(f32, observation_size);
    defer gpa.free(twin_observation);
    // Scratch for the fleet's own tracking measures.
    var judged_state: track.State = try .init(gpa, m.body_count);
    defer judged_state.deinit(gpa);
    const compared_scratch: []f32 = try gpa.alloc(f32, twin_positions.len + twin_velocities.len + 64);
    defer gpa.free(compared_scratch);
    for (0..decision_count) |decision_index| {
        const decision_number: u32 = @intCast(fleet.decision_number + 1);
        const acting_clock: robotgpu.DecisionClock = .{
            .number = decision_number,
            .push_top_share = fleet.pushTopShare(),
            .exploration_spread = spread,
        };
        // The curriculum's round on the host, before the fleet's step: a restart inside it draws its start from the
        // mixture as it stands then, as the twin's resets draw from what is uploaded now.
        giveTwinStartBins(fleet, twin, mixture);
        learner.act(1, noise_scale);
        actOnTwin(learner_kit, &learner_host, acting, twin, acting_clock);
        // One whole decision, as the fleet's step is one: both sides have judged, restarted their ended episodes and
        // given their pushes when it returns, so everything is compared after it.
        const decided_clock: robotgpu.DecisionClock = .{
            .number = fleet.decision_number,
            .push_top_share = fleet.pushTopShare(),
        };
        twin.stepDecision(physics_steps, decided_clock);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            const twin_offsets: []const f32 = world_f[world_arrays.actions.at(world, 0)..][0..trainer_width];
            const trainer_offsets: []const f32 = learner.actions[env * trainer_width ..][0..trainer_width];
            try expectEqualSlices(f32, trainer_offsets, twin_offsets);
        }
        // Everything else each world carries, and the decision's rewards: the first difference named.
        try expectWorldsAlike(fleet, twin, .after_a_decision, decision_index, compared_scratch);
        // What each policy will see of its character and its reference: the twin's observation, the fleet's.
        fleet.observe(fleet_observations);
        for (0..world_count) |env| {
            const world: u32 = @intCast(env);
            twin.layout.world_f.observations.loadAll(world, twin_observation);
            const fleet_row: []const f32 = fleet_observations[env * observation_size ..][0..observation_size];
            try expectWorldNumbersAlike("observations", decision_index, env, fleet_row, twin_observation);
            // The tracking terms of the decision just judged, for a character whose episode goes on (a restarted
            // one's frame and state are its new episode's).
            if (!fleet.dones[env]) {
                const judged_at: usize = decision_index;
                try expectTrackingAlike(fleet, twin, env, judged_at, &judged_state);
            }
        }
        for (fleet.dones[0..world_count]) |done| {
            if (done) {
                ended_episodes += 1;
            }
        }
    }
    // Episodes ended and began again within the loop: the restarts were crossed, not only continuing worlds.
    try expect(ended_episodes > 0);
    // The twin's filter back to none, for whatever uses the twin next in this process.
    try twin.setTracking(fleet.trackingSettings(.{}));
}

test "robot_latent_kit: acting through the trainer's kit, the twin follows the trainer through restarts, to the bit" {
    try expectClosedLoopIsTheTrainers(testing_allocator);
}

test "the mocap passes Geno's rotation boxes unchanged; a ball bent past its box is clamped and charged" {
    // Every frame of the clip: no ball outside its box (no SuperMimic excess from a ball) and every ball's target left
    // to the bit by the clamp - the boxes are drawn from these very frames. Then one ball turned 0.3 rad past its box's
    // high on one component: excess, and a target clamped back inside.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{ .envs = 1, .capacity = 8 });
    defer fleet.deinit();
    const clip: *const dance.Clip = &setup.clip;
    const root_len: usize = clip.nq - m.coordinate_count;
    const pose: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(pose);
    const clamped: []f32 = try gpa.alloc(f32, m.coordinate_count);
    defer gpa.free(clamped);
    const no_ranges_share: f32 = 0.9;
    for (0..clip.frame_count) |frame| {
        @memcpy(pose, clip.pose(frame)[root_len..]);
        try expectEqual(@as(f32, 0.0), rbt.superMimicJointLimitExcess(m, fleet.rotation_boxes, pose, no_ranges_share));
        @memcpy(clamped, pose);
        rbt.clampBalls(m, fleet.rotation_boxes, clamped);
        try expectEqualSlices(f32, pose, clamped);
    }
    // A ball bent past its box: the first boxed joint's rotation vector pushed 0.3 rad past its high on x.
    @memcpy(pose, clip.pose(0)[root_len..]);
    const joint: usize = for (fleet.rotation_boxes, 0..) |maybe_box, index| {
        if (maybe_box != null) {
            break index;
        }
    } else unreachable;
    const box: rbt.RotationBox = fleet.rotation_boxes[joint].?;
    const middle_y: f32 = 0.5 * (box.low[1] + box.high[1]);
    const middle_z: f32 = 0.5 * (box.low[2] + box.high[2]);
    // Measured from the box's center: the turn past its high edge, composed with the center.
    const bent: rbt.Quat = rbt.qmul(box.center, rbt.rotationOfVector(vec(box.high[0] + 0.3, middle_y, middle_z)));
    const first: u32 = m.joint_first_coordinate[joint];
    pose[first..][0..4].* = bent;
    try expect(rbt.superMimicJointLimitExcess(m, fleet.rotation_boxes, pose, no_ranges_share) > 0.29);
    @memcpy(clamped, pose);
    rbt.clampBalls(m, fleet.rotation_boxes, clamped);
    try expect(rbt.superMimicJointLimitExcess(m, fleet.rotation_boxes, clamped, no_ranges_share) < 1.0e-4);
}

test "a fleet's limbs at stiffness zero are the fleet without limbs, bit for bit" {
    // Two fleets of two characters on the robot and clip, one with a stiffness per limb in its action and one without,
    // started alike and given the same offsets - the first's every limb at zero - stepped four times: every position
    // and velocity equal to the bit. Zero is the law's own spring, 3^0 being 1.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const world_count: usize = 2;
    const without: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = world_count,
        .capacity = 32,
    });
    defer without.deinit();
    const with: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = world_count,
        .capacity = 32,
        .limb_stiffness = true,
    });
    defer with.deinit();
    try expectEqual(without.action_width + m.limb_count, with.action_width);
    for (0..world_count) |env| {
        without.startAt(env, 0, 10 + 20 * env);
        with.startAt(env, 0, 10 + 20 * env);
    }
    const offsets: []f32 = try gpa.alloc(f32, world_count * without.action_width);
    defer gpa.free(offsets);
    const offsets_and_limbs: []f32 = try gpa.alloc(f32, world_count * with.action_width);
    defer gpa.free(offsets_and_limbs);
    for (0..4) |step| {
        @memset(offsets_and_limbs, 0);
        for (0..world_count) |env| {
            const env_offsets: []f32 = offsets[env * without.action_width ..][0..without.action_width];
            for (env_offsets, 0..) |*offset, number| {
                const phase: f32 = 0.9 * _f32(number + 1) + _f32(step + env);
                offset.* = 0.5 * @sin(phase);
            }
            @memcpy(offsets_and_limbs[env * with.action_width ..][0..without.action_width], env_offsets);
        }
        _ = without.step(offsets);
        _ = with.step(offsets_and_limbs);
        for (0..world_count) |env| {
            try expectEqualSlices(f32, without.data[env].joint_positions, with.data[env].joint_positions);
            try expectEqualSlices(f32, without.data[env].joint_velocities, with.data[env].joint_velocities);
        }
    }
}

/// An actor for a fleet whose action carries the limbs' stiffness (`track.Actor`): it notes whether each call's
/// actions were of the fleet's own width a character, and asks every limb of every character for one stiffness, the
/// joints' offsets left at zero.
const LimbStiffnessActor = struct {
    limb_stiffness: f32,
    calls: usize = 0,
    calls_of_another_width: usize = 0,

    fn act(context: *anyopaque, fleet: *track.Fleet, actions: []f32) void {
        const actor: *LimbStiffnessActor = @ptrCast(@alignCast(context));
        actor.calls += 1;
        const width: usize = fleet.action_width;
        const character_count: usize = fleet.options.envs;
        if (actions.len != character_count * width) {
            actor.calls_of_another_width += 1;
            return;
        }
        const offset_count: usize = track.actionSize(fleet.m);
        for (0..character_count) |character| {
            const action: []f32 = actions[character * width ..][0..width];
            @memset(action[0..offset_count], 0);
            @memset(action[offset_count..], actor.limb_stiffness);
        }
    }
};

test "a fleet whose action carries the limbs' stiffness is judged and probed at its own action width" {
    // The judge and the recovery probe on the robot and clip, their fleets with a stiffness per limb in the action.
    // An actor that asks every limb for one stiffness is given actions of the fleet's width at every call. At
    // stiffness zero it is the servo, to the bit. Asking for the softest springs and asking for the stiffest are the
    // same size of action - the reward's prices on the action cannot tell them apart - so their judgements differ
    // only because the stiffnesses reached the servo. The probe runs the same actor through a push.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    try expect(m.limb_count > 0);
    const with_limbs: track.Fleet.Options = .{ .limb_stiffness = true };
    const starts = [_]usize{ 10, 40 };
    const servo: track.Judgement = try track.judge(gpa, m, &setup.clip, with_limbs, &starts, null);
    // Stiffness zero: the servo, exactly - 3^0 is 1.
    var at_zero: LimbStiffnessActor = .{ .limb_stiffness = 0 };
    const zero_actor: track.Actor = .{ .context = &at_zero, .act = LimbStiffnessActor.act };
    const judged_at_zero: track.Judgement = try track.judge(gpa, m, &setup.clip, with_limbs, &starts, zero_actor);
    try expect(at_zero.calls > 0);
    try expectEqual(@as(usize, 0), at_zero.calls_of_another_width);
    try expect(std.meta.eql(judged_at_zero, servo));
    // Every limb at its softest, then at its stiffest: two judgements.
    var softest: LimbStiffnessActor = .{ .limb_stiffness = -1 };
    const soft_actor: track.Actor = .{ .context = &softest, .act = LimbStiffnessActor.act };
    const judged_soft: track.Judgement = try track.judge(gpa, m, &setup.clip, with_limbs, &starts, soft_actor);
    try expectEqual(@as(usize, 0), softest.calls_of_another_width);
    var stiffest: LimbStiffnessActor = .{ .limb_stiffness = 1 };
    const stiff_actor: track.Actor = .{ .context = &stiffest, .act = LimbStiffnessActor.act };
    const judged_stiff: track.Judgement = try track.judge(gpa, m, &setup.clip, with_limbs, &starts, stiff_actor);
    try expectEqual(@as(usize, 0), stiffest.calls_of_another_width);
    if (std.meta.eql(judged_soft, judged_stiff)) {
        report.failure("the softest and the stiffest limbs are judged alike: the stiffness reached no servo\n", .{});
        return error.StiffnessReachedNoServo;
    }
    // The probe: one speed, its four directions, the same actor through its pushes.
    var probed: LimbStiffnessActor = .{ .limb_stiffness = -1 };
    const probed_actor: track.Actor = .{ .context = &probed, .act = LimbStiffnessActor.act };
    const probe: track.RecoveryProbe = .{ .speeds = &.{1.0} };
    var bands: [track.PushDirection.count]track.RecoveryBand = undefined;
    try track.probeRecovery(gpa, m, &setup.clip, with_limbs, &starts, probed_actor, probe, &bands);
    try expect(probed.calls > 0);
    try expectEqual(@as(usize, 0), probed.calls_of_another_width);
    for (bands) |band| {
        try expectEqual(band.pushes, band.kept + band.lost);
    }
}

/// An actor whose every offset flips between +`size` and -`size` each decision: the action's rate of change is then
/// 2 x `size` over a decision's seconds at every decision (`track.actionChangeRate`).
const FlippingActor = struct {
    size: f32,
    sign: f32 = 1,

    fn act(context: *anyopaque, fleet: *track.Fleet, actions: []f32) void {
        const actor: *FlippingActor = @ptrCast(@alignCast(context));
        actor.sign = -actor.sign;
        @memset(actions, actor.sign * actor.size);
        _ = fleet;
    }
};

test "the recovery probe's returns: how they moved - the action's rate as given, the root's jerk measured" {
    // The probe with returns followed for two seconds on the robot and clip, pushed hard enough to lose the
    // reference, under an actor that flips its offsets by 0.02 each decision: every decision of every return then
    // changes its action by 0.04 in every number, so the returns' mean action rate is 0.04 over a decision's seconds,
    // to rounding. The root's jerk is measured on every such decision, and is finite and above zero - a falling
    // body's acceleration changes. And by hand: a held action has rate 0; a root accelerating steadily has no jerk.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    var flipping: FlippingActor = .{ .size = 0.02 };
    const flipping_actor: track.Actor = .{ .context = &flipping, .act = FlippingActor.act };
    // A start every sixth of a second through the clip's first second, pushed at 2 m/s in the four directions: 24
    // pushes, every one lost, of which the servo comes back from one (pushed left, Dec 6 and Dec 9) - returns are rare
    // where the servo cannot walk back to its reference's place. T2b (Dec 6): at 3 and 4 m/s too, 144 pushes took
    // 71.0 s on Zig's own backend in Debug - their physics followed two seconds each - and none of the 96 faster ones
    // was returned from (`-Dtest-report` prints every band). T2b (Dec 9): a start every twelfth of a second, 48
    // pushes, took 22 s under the quick tier's load; the six starts between these (5, 15 ... 55) return from none.
    const starts = [_]usize{ 10, 20, 30, 40, 50, 60 };
    const probe: track.RecoveryProbe = .{ .speeds = &.{2.0}, .return_seconds = 2, .settle_seconds = 0.25 };
    var bands: [track.PushDirection.count]track.RecoveryBand = undefined;
    const options: track.Fleet.Options = .{};
    try track.probeRecovery(gpa, m, &setup.clip, options, &starts, flipping_actor, probe, &bands);
    var checks: report.Checks = .{};
    var returned: usize = 0;
    for (bands) |band| {
        report.print("returns at {d} m/s {t}: {d} pushes, {d} lost, {d} returned, {d} not, over {d} decisions, " ++
            "action rate {d}, jerk {d}\n", .{
            band.speed,
            band.direction,
            band.pushes,
            band.lost,
            band.returned,
            band.not_returned,
            band.return_fluid_steps,
            band.meanReturnActionRate(),
            band.meanReturnJerk(),
        });
        returned += band.returned;
        if (band.returned == 0) {
            continue;
        }
        const expected_rate: f32 = 0.04 / band.step_seconds;
        const rate_as_given: bool = @abs(band.meanReturnActionRate() - expected_rate) <= 1e-3 * expected_rate;
        checks.holds(rate_as_given, "{d} m/s: an action rate of {d}, {d} expected\n", .{
            band.speed,
            band.meanReturnActionRate(),
            expected_rate,
        });
        checks.holds(band.return_fluid_steps >= band.returned, "{d} m/s: {d} decisions measured for {d} returns\n", .{
            band.speed,
            band.return_fluid_steps,
            band.returned,
        });
        const jerk: f32 = band.meanReturnJerk();
        checks.holds(jerk > 0 and isFinite(jerk), "{d} m/s: a jerk of {d}\n", .{ band.speed, jerk });
    }
    checks.holds(returned > 0, "no push was returned from: nothing measured\n", .{});
    // The helpers by hand.
    const held = [_]f32{ 0.3, -0.2 };
    checks.holds(track.actionChangeRate(&held, &held, 1.0 / 30.0) == 0, "a held action changes\n", .{});
    const one_step: f32 = 0.1;
    // A return's motion noted decision by decision, measured from the third: a root accelerating steadily for four
    // decisions has no jerk at the two measured; held, then yanked by 0.02 m/s, a jerk of 0.02 / 0.1^2 = 2.
    const accelerating = [_]rbt.Vec{ vec(1.0, 0, 0), vec(1.5, 0, 0), vec(2.0, 0, 0), vec(2.5, 0, 0) };
    var steady: track.ReturnMotion = .{};
    for (accelerating, 0..) |velocity, decision| {
        steady.note(velocity, &held, &held, one_step, decision >= 2);
    }
    checks.holds(steady.measured_steps == 2, "{d} decisions measured, 2 expected\n", .{steady.measured_steps});
    checks.holds(steady.jerk_sum == 0, "a steady acceleration has a jerk of {d}\n", .{steady.jerk_sum});
    const yanked = [_]rbt.Vec{ vec(1.0, 0, 0), vec(1.0, 0, 0), vec(1.0, 0.02, 0) };
    var yanking: track.ReturnMotion = .{};
    for (yanked, 0..) |velocity, decision| {
        yanking.note(velocity, &held, &held, one_step, decision >= 2);
    }
    const yanked_jerk: f32 = yanking.jerk_sum;
    // A push at the first decision - from rest to 2 m/s - then steady: lost from the push on, but the push's jump lies
    // in no measured jerk.
    const pushed = [_]rbt.Vec{ vec(2.0, 0, 0), vec(2.0, 0, 0), vec(2.0, 0, 0), vec(2.0, 0, 0) };
    var after_push: track.ReturnMotion = .{};
    for (pushed, 1..) |velocity, decisions_since_push| {
        const is_measured: bool = track.ReturnMotion.isMeasured(true, decisions_since_push);
        after_push.note(velocity, &held, &held, one_step, is_measured);
    }
    checks.holds(after_push.measured_steps == 2, "{d} decisions after the push measured, 2 expected\n", .{
        after_push.measured_steps,
    });
    checks.holds(after_push.jerk_sum == 0, "the push's jump in a measured jerk: {d}\n", .{after_push.jerk_sum});
    checks.holds(!track.ReturnMotion.isMeasured(false, 10), "a decision measured with the reference held\n", .{});
    checks.holds(@abs(yanked_jerk - 2.0) <= 1e-5, "a velocity change of 0.02 in 0.1 s: a jerk of {d}, 2 expected\n", .{
        yanked_jerk,
    });
    try checks.finish();
}

test "the recovery probe counts each push once: kept at its watch's end, every loss resolved or not, the fall apart" {
    // THE FOUR DIRECTIONS (`track.PushDirection`): a quarter turn apart, counterclockwise from the heading - and the
    // heading is the root's facing turned by its rotation: a root turned 0.7 rad about the vertical, facing x at rest,
    // faces 0.7 rad from x.
    //
    // THE COUNTS. The probe on the robot and clip with the servo alone, a settle of a quarter second and a watch of
    // half a second, a loss followed two seconds: every start has room for its watch and none for the follow after it.
    // A start kept through its watch is kept there, whatever its clip does after - so unpushed starts are kept, every
    // band's pushes are its kept and its lost, and its losses are returned, not returned or unresolved. At 0 m/s
    // nothing is pushed, and the four directions' bands are one band four times over. At 3 m/s the fall is counted
    // beside the loss, and never more often than the pushes.
    //
    // THE FALL AS THE RULE (`track.Fleet.fallen`): a fleet whose episodes end at SuperMimic's fall, pushed hard and
    // often, loses its reference at exactly the decisions it reads fallen at.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    var checks: report.Checks = .{};
    const turn_rad: f32 = 0.7;
    const turned: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), turn_rad);
    const heading_rad: f32 = track.rootHeadingRad(turned, vec(1, 0, 0));
    checks.holds(@abs(heading_rad - turn_rad) <= 1e-6, "a root turned 0.7 rad heads {d} rad\n", .{heading_rad});
    const quarter_turn: f32 = 0.5 * pi;
    const turns = [track.PushDirection.count]f32{ 0, quarter_turn, 2 * quarter_turn, 3 * quarter_turn };
    for (turns, 0..) |expected_turn, direction_index| {
        const direction: track.PushDirection = @fromBackingInt(@intCast(direction_index));
        checks.holds(direction.turnRad() == expected_turn, "{t} turns {d} rad from the heading\n", .{
            direction,
            direction.turnRad(),
        });
    }
    // The starts: four, every one nearer the clip's end than its whole follow - room for the settle and the watch, a
    // decision at each of the fleet's 60 a second, and not for the follow after them - so every kept start is one whose
    // clip ends before its probe would. (Seven until T2b, Dec 9: 15.5 s in Debug under the quick tier's load.)
    const probe: track.RecoveryProbe = .{
        .speeds = &.{ 0.0, 3.0 },
        .settle_seconds = 0.25,
        .watch_seconds = 0.5,
        .return_seconds = 2,
    };
    const frame_count: usize = setup.clip.frame_count;
    const starts = [_]usize{
        frame_count - 160,
        frame_count - 120,
        frame_count - 80,
        frame_count - 48,
    };
    const decision_seconds: f32 = track.secondsPerDecision(setup.clip.frame_time, 1);
    const probe_steps: track.ProbeSteps = probe.stepsAt(decision_seconds);
    const follow_decisions: usize = probe_steps.settle + probe_steps.watch + probe_steps.return_limit;
    for (starts) |start| {
        const room_for_watch: bool = start + probe_steps.settle + probe_steps.watch + 1 < frame_count;
        const room_for_follow: bool = start + follow_decisions < frame_count;
        checks.holds(room_for_watch and !room_for_follow, "a start at {d} of {d} frames: watch {}, follow {}\n", .{
            start,
            frame_count,
            room_for_watch,
            room_for_follow,
        });
    }
    var bands: [2 * track.PushDirection.count]track.RecoveryBand = undefined;
    try track.probeRecovery(gpa, m, &setup.clip, .{}, &starts, null, probe, &bands);
    for (bands) |band| {
        const counts_format: []const u8 = "{d} m/s {t}: {d} pushes, {d} kept, {d} fell, {d} lost - {d} returned, " ++
            "{d} not, {d} unresolved\n";
        report.print(counts_format, .{
            band.speed,
            band.direction,
            band.pushes,
            band.kept,
            band.fell,
            band.lost,
            band.returned,
            band.not_returned,
            band.unresolved(),
        });
        checks.holds(band.pushes == band.kept + band.lost, "{d} m/s {t}: {d} pushes, {d} kept and {d} lost\n", .{
            band.speed,
            band.direction,
            band.pushes,
            band.kept,
            band.lost,
        });
        checks.holds(band.returned + band.not_returned <= band.lost, "{d} m/s {t}: {d} returned, {d} not, of {d}\n", .{
            band.speed,
            band.direction,
            band.returned,
            band.not_returned,
            band.lost,
        });
        checks.holds(band.fell <= band.pushes, "{d} m/s {t}: {d} fell of {d}\n", .{
            band.speed,
            band.direction,
            band.fell,
            band.pushes,
        });
    }
    // Unpushed, the four directions are one band four times over - some of its starts kept, counted at their watch's
    // end though their clip ends before their follow would.
    const unpushed: []track.RecoveryBand = track.RecoveryProbe.speedBands(&bands, 0);
    checks.holds(unpushed[0].kept > 0, "no unpushed start kept: nothing for the watch's end to count\n", .{});
    const ahead: track.RecoveryBand = unpushed[0];
    for (unpushed[1..]) |band| {
        const same_counts: bool = band.pushes == ahead.pushes and band.kept == ahead.kept and
            band.lost == ahead.lost and band.fell == ahead.fell and band.returned == ahead.returned and
            band.not_returned == ahead.not_returned and band.recovered == ahead.recovered;
        checks.holds(same_counts, "unpushed, {t} counts otherwise than ahead\n", .{band.direction});
    }
    // THE FALL AS THE RULE: losses exactly where the fleet reads fallen, and some of each.
    const falling_task: track.Task = .{ .termination_rule = .super_mimic_fall };
    const shoves: track.Pushes = .{ .rate_per_second = 4, .speed_min = 4, .speed_max = 4 };
    const falling_fleet: *track.Fleet = try .init(gpa, m, &.{&setup.clip}, .{
        .envs = 4,
        .capacity = 32,
        .task = falling_task,
        .pushes = shoves,
    });
    defer falling_fleet.deinit();
    const actions: []f32 = try gpa.alloc(f32, falling_fleet.options.envs * falling_fleet.action_width);
    defer gpa.free(actions);
    @memset(actions, 0);
    var falls: usize = 0;
    var disagreements: usize = 0;
    for (0..300) |_| {
        _ = falling_fleet.step(actions);
        for (falling_fleet.failures, falling_fleet.fallen) |lost, fallen| {
            falls += @intFromBool(lost);
            disagreements += @intFromBool(lost != fallen);
        }
    }
    checks.holds(falls > 0, "no fall in 300 decisions of shoves at 4 m/s\n", .{});
    checks.holds(disagreements == 0, "{d} decisions lost and fallen apart, under the fall as the rule\n", .{
        disagreements,
    });
    try checks.finish();
}

test "the ways back from the clips: the plainest rule rises from the floor, walks toward home, and goes home" {
    // The robot's two clips as a menu of ways (`track.wayMenu`): the get-up, whose lying frames a rise begins at, and
    // the dance standing in for a walk. Three characters, each asked the rule once (`track.ruledWay`):
    //   0  lying as the get-up lies, under a standing dance: it RISES, the get-up placed on its own trajectory frame;
    //   1  on the dance, its reference drifted 3 m ahead: it WALKS, and the walk is turned so that its next second
    //      carries it straight toward home;
    //   2  on the dance itself: at home, nothing to do - and, said to be on a walk, sent HOME.
    // Then the ways' probe runs on the same clips, the servo alone: every start's variants, as the plain probe's.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip };
    const options: track.Fleet.Options = .{
        .envs = 3,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    // A dance travels less than a walk: frames that move 0.2 m in a second can begin its ways.
    const rule: track.WayRule = .{ .least_travel_metres = 0.2 };
    const way_clips: track.WayClips = .{ .get_up = 0, .walk = 1 };
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, lying_share);
    defer menu.deinit(gpa);
    try expect(menu.hasKind(.rise) and menu.hasKind(.walk) and !menu.hasKind(.run));
    const rise_frames: []const track.WayFrame = menu.rises[0].?.frames;
    const walk_frames: []const track.WayFrame = menu.walks[0].?.frames;
    try expect(rise_frames.len > 0 and walk_frames.len > 0);
    const dance_frame: usize = dance_clip.frame_count / 3;
    fleet.startFallen(0, 0, rise_frames[0].frame, 1, dance_frame);
    fleet.startDrifted(1, 1, dance_frame, 3.0, .ahead);
    fleet.startAt(2, 1, dance_frame);

    // 0: down, so it rises - the get-up, placed where the body lies, at one of its lying frames.
    const lying_rule: track.RuledWay = track.ruledWay(fleet, 0, &menu, null);
    try expect(lying_rule == .begin);
    try expectEqual(track.WayKind.rise, lying_rule.begin.kind);
    try expectEqual(@as(u32, 0), lying_rule.begin.way.clip);
    const where_it_lies: rbt.Pose = fleet.characterTrajectory(0);
    const rise_placed_on: rbt.Pose = lying_rule.begin.way.trajectory.floorPose();
    try expect(length3(rise_placed_on.pos - where_it_lies.pos) < 1.0e-5);

    // 1: far, so it walks - turned so that the walk's next second points straight at home.
    const drifted_rule: track.RuledWay = track.ruledWay(fleet, 1, &menu, null);
    try expect(drifted_rule == .begin);
    try expectEqual(track.WayKind.walk, drifted_rule.begin.kind);
    const walk: rbt.Way = drifted_rule.begin.way;
    const chosen_frame: track.WayFrame = for (walk_frames) |frame| {
        if (frame.frame == walk.frame) {
            break frame;
        }
    } else return error.WalkFrameNotInTheMenu;
    const travel_in_the_world: Vec = rotate(walk.trajectory.turn(), chosen_frame.travel);
    fleet.homeReferenceAt(1);
    const home_root: Vec = fleet.home_reference.state.positions[fleet.root];
    const character_root: Vec = fleet.data[1].body_positions[fleet.root];
    const toward_home: Vec = vec(home_root[0] - character_root[0], home_root[1] - character_root[1], 0);
    const cosine: f32 = dot3(travel_in_the_world, toward_home) / (length3(travel_in_the_world) * length3(toward_home));
    try expect(cosine > 0.9999);
    fleet.beginWay(1, walk);
    try expect(fleet.follows_way[1]);

    // 2: at home there is nothing to do; on a way, near home, it goes home.
    try expect(track.ruledWay(fleet, 2, &menu, null) == .keep);
    try expect(track.ruledWay(fleet, 2, &menu, .walk) == .home);

    // The ways' probe: the plain probe's lines, the fallen and drifted starts shown their ways.
    const probe_options: track.Fleet.Options = .{
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    var ways_probe: track.ReturnProbe = .{
        .follow_seconds = 2,
        .blend_settle_seconds = 0.5,
        .blend_follow_seconds = 1,
    };
    ways_probe.ways = way_clips;
    ways_probe.way_rule = rule;
    const starts = [_]usize{ dance_clip.frame_count / 5, dance_clip.frame_count / 3 };
    var lines: ArrayList(track.ReturnLine) = .empty;
    defer lines.deinit(gpa);
    try track.probeReturns(gpa, m, &clips, 1, 0, probe_options, &starts, null, ways_probe, &lines);
    const variant_count: usize = ways_probe.variantCount(true);
    try expect(lines.items.len > 0 and lines.items.len % variant_count == 0);
}

/// A SOURCE OF LIVE GET-UPS FOR THE PROBE's TEST (`track.LiveRises`): it gives - the get-up clip from its first frame,
/// written into each asking body's slot - or refuses every ask. It keeps how many times it was asked and the first
/// call's asks: how many, and each body's root height.
const TestLiveRises = struct {
    getup: *const dance.Clip,
    gives: bool,
    calls: usize = 0,
    asks: usize = 0,
    first_call_asks: usize = 0,
    first_call_root_heights: [8]f32 = @splat(0),
    coordinate_count: usize,

    fn interface(source: *TestLiveRises, slot_frames: u32) track.LiveRises {
        return .{
            .context = source,
            .slot_frames = slot_frames,
            .frame_seconds = source.getup.frame_time,
            .give = give,
        };
    }

    fn give(
        context: *anyopaque,
        gpa: Allocator,
        asks: []track.LiveRiseAsk,
    ) anyerror!void {
        _ = gpa;
        const source: *TestLiveRises = @ptrCast(@alignCast(context));
        if (source.calls == 0) {
            source.first_call_asks = asks.len;
            for (asks[0..@min(asks.len, 8)], 0..) |ask, index| {
                source.first_call_root_heights[index] = ask.coordinates[2];
            }
        }
        source.calls += 1;
        source.asks += asks.len;
        for (asks) |*ask| {
            try expectEqual(source.coordinate_count, ask.coordinates.len);
            if (!source.gives) {
                ask.outcome = .refused;
                continue;
            }
            track.writeSlotClip(ask.slot, source.getup);
            ask.outcome = .given;
            ask.frames = @intCast(@min(source.getup.frame_count, ask.slot.frame_count));
        }
    }
};

test "the live probe: every fallen start asks for its own lie at once; given, it rises by it; refused, asks again" {
    // The get-up and the dance; two starts on the dance, each a twin and a fallen variant - the live probe follows
    // nothing else - for 2 s, the servo alone. A source that gives the get-up clip itself: the first call holds both
    // fallen starts, asked at their first decision, each body low on the floor; every fallen line asked once and given
    // once, the twins never. A source that refuses: each fallen start asked again a second later, never given.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip };
    const probe_options: track.Fleet.Options = .{
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    const starts = [_]usize{ dance_clip.frame_count / 5, dance_clip.frame_count / 3 };
    const standing_root_height: f32 = dance_clip.pose(starts[0])[2];
    for ([2]bool{ true, false }) |gives| {
        var source: TestLiveRises = .{ .getup = &setup.clip, .gives = gives, .coordinate_count = m.coordinate_count };
        var live_probe: track.ReturnProbe = .{ .follow_seconds = 2 };
        live_probe.ways = .{ .get_up = 0, .walk = 1 };
        live_probe.way_rule = .{ .least_travel_metres = 0.2 };
        const slot_frames: u32 = @intCast(setup.clip.frame_count);
        live_probe.live_rises = source.interface(slot_frames);
        try expectEqual(@as(usize, 2), live_probe.variantCount(true));
        var lines: ArrayList(track.ReturnLine) = .empty;
        defer lines.deinit(gpa);
        try track.probeReturns(gpa, m, &clips, 1, 0, probe_options, &starts, null, live_probe, &lines);
        try expectEqual(@as(usize, 4), lines.items.len);
        // Both fallen starts asked together at their first decision, lying low.
        try expectEqual(@as(usize, 2), source.first_call_asks);
        for (source.first_call_root_heights[0..2]) |root_height| {
            try expect(root_height < 0.6 * standing_root_height);
        }
        for (lines.items) |line| {
            if (line.kind == .on_reference) {
                try expectEqual(@as(u32, 0), line.live_asked);
                continue;
            }
            try expectEqual(track.ReturnKind.fallen, line.kind);
            if (gives) {
                try expect(line.live_asked >= 1 and line.live_given >= 1);
            } else {
                try expect(line.live_asked >= 2);
                try expectEqual(@as(u32, 0), line.live_given);
            }
        }
    }
}

test "a flow's get-ups as ways: never started on, never a fallen start's, and the rule rises by them when told" {
    // Three clips: the get-up, the dance, and the get-up again standing in for a flow's get-up baked as a way - a clip
    // past the trained ones (`Fleet.Options.trained_clip_end` 2). Four hundred restarts never land on it, and the
    // fallen starts' lying frames are the trained get-up's. Then a character lying as the get-up lies, under a
    // standing dance, asked the rule's rise three ways (`track.WayRule.rise_from`): from the motion's get-up it rises
    // by clip 0; from the flow's, by clip 2; from both, by the nearer - here a tie, which the motion's keeps.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip, &setup.clip };
    const options: track.Fleet.Options = .{
        .envs = 4,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
        .trained_clip_end = 2,
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    try expectEqual(@as(usize, 2), fleet.trainedClipEnd());
    var started_on = [3]usize{ 0, 0, 0 };
    for (0..100) |_| {
        for (0..options.envs) |env| {
            fleet.restart(env);
            started_on[fleet.clip_of[env]] += 1;
        }
    }
    try expect(started_on[0] > 0 and started_on[1] > 0);
    try expectEqual(@as(usize, 0), started_on[2]);
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    // Every lying frame on the trained get-up: none on the walk, which stands, nor on the way's own clip.
    const lying: []rbt.LyingFrame = try fleet.findLyingFrames(gpa, lying_share);
    defer gpa.free(lying);
    try expect(lying.len > 0);
    for (lying) |lying_frame| {
        try expectEqual(@as(u32, 0), lying_frame.clip);
    }
    // The rule's rise, from each source.
    const way_clips: track.WayClips = .{ .get_up = 0, .walk = 1, .flow_rises = &.{2} };
    const sources = [3]track.RiseSource{ .mocap, .flow, .both };
    const expected_clips = [3]u32{ 0, 2, 0 };
    for (sources, expected_clips) |source, expected_clip| {
        const rule: track.WayRule = .{ .least_travel_metres = 0.2, .rise_from = source };
        var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, lying_share);
        defer menu.deinit(gpa);
        try expectEqual(@as(usize, 1), menu.flow_rises.len);
        const flow_frames: []const track.WayFrame = menu.flow_rises[0].?.frames;
        try expect(flow_frames.len == menu.rises[0].?.frames.len);
        const dance_frame: usize = dance_clip.frame_count / 3;
        fleet.startFallen(0, 0, flow_frames[0].frame, 1, dance_frame);
        const rise: track.RuledWay = track.ruledWay(fleet, 0, &menu, null);
        try expect(rise == .begin);
        try expectEqual(track.WayKind.rise, rise.begin.kind);
        try expectEqual(expected_clip, rise.begin.way.clip);
        try expectEqual(expected_clip == 2, track.isFlowRise(&menu, rise));
    }
}

test "every lie a fallen start's: the table holds every lying frame of every trained clip, in clip order" {
    // Three trained clips: the get-up, the dance, and the get-up again - two clips that lie, one that stands. The
    // table of lying frames (`Fleet.findLyingFrames`) holds every frame a start may take (frame 1 to a decision
    // before the last) whose root is at most the share of its clip's highest: the same frames of clip 0 and of clip
    // 2, in clip order then frame order, none of the dance's. The fleet made with fallen starts holds that table, and
    // with the pushes begun every start is fallen and begins on one of its frames, each clip's reached.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip, &setup.clip };
    const lying_share: f32 = 0.3;
    const options: track.Fleet.Options = .{
        .envs = 4,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
        .fallen_starts = .{ .share = 1, .lying_share = lying_share },
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    // The get-up's lying frames, found here from its roots alone.
    const getup: *const dance.Clip = &setup.clip;
    const roots: []const rbt.Pose = fleet.clip_roots[fleet.clip_root_starts[0]..][0..getup.frame_count];
    var highest_root: f32 = 0;
    for (roots) |root| {
        highest_root = @max(highest_root, root.pos[2]);
    }
    const last_start: usize = getup.frame_count - 1 - options.decide_every;
    var getup_lying: ArrayList(u32) = .empty;
    defer getup_lying.deinit(gpa);
    for (1..last_start + 1) |frame| {
        if (roots[frame].pos[2] <= lying_share * highest_root) {
            try getup_lying.append(gpa, @intCast(frame));
        }
    }
    try expect(getup_lying.items.len > 0);
    // The table: the get-up's frames on clip 0, then the same on clip 2 - and the fleet's own, the same entries.
    const table: []rbt.LyingFrame = try fleet.findLyingFrames(gpa, lying_share);
    defer gpa.free(table);
    const lying_count: usize = getup_lying.items.len;
    try expectEqual(2 * lying_count, table.len);
    for (getup_lying.items, 0..) |frame, place| {
        try expectEqual(rbt.LyingFrame{ .clip = 0, .frame = frame }, table[place]);
        try expectEqual(rbt.LyingFrame{ .clip = 2, .frame = frame }, table[lying_count + place]);
    }
    try expectEqualSlices(rbt.LyingFrame, table, fleet.lying_frames);
    // Every start fallen once the pushes have begun, on an entry of the table, each lying clip's entries drawn.
    fleet.push_top.began_hours = 0;
    var drawn_on = [3]bool{ false, false, false };
    for (0..100) |_| {
        for (0..options.envs) |env| {
            fleet.restart(env);
            try expectEqual(rbt.StartKind.fallen, fleet.start_kinds[env]);
            const world: u32 = @intCast(env);
            const episode: u32 = fleet.episode_numbers[env];
            const entry: u32 = rbt.drawLyingFrame(fleet.draw_seed, world, episode, @intCast(table.len));
            drawn_on[table[entry].clip] = true;
        }
    }
    try expect(drawn_on[0] and drawn_on[2] and !drawn_on[1]);
}

test "database takes and kept rises as ways: the rule rises by them as by the motion's get-up, a tie the motion's" {
    // Four clips, all trained: the get-up, the dance, and the get-up twice more - standing in for a take of a get-up
    // database the run tracks (`track.WayClips.database_rises`, clip 2) and for a rise a body made in an earlier run,
    // kept (`track.WayClips.kept_rises`, clip 3). Their lying frames are the get-up's. A character lying as the get-up
    // lies, under a standing dance: with no get-up of the motion's, the rule rises by the database's take from the
    // motion capture, and from the flow too, which offers none; with the motion's get-up beside it, the two tie and
    // the motion's keeps it (clip 0). A kept rise alone is risen by as the database's take is, and counted as kept
    // (`track.isKeptRise`); beside the database's take it ties, and the take keeps it. None is a flow's rise.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip, &setup.clip, &setup.clip };
    const options: track.Fleet.Options = .{
        .envs = 4,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    const Case = struct { way_clips: track.WayClips, source: track.RiseSource, expected_clip: u32 };
    const database_alone: track.WayClips = .{ .walk = 1, .database_rises = &.{2} };
    const both_get_ups: track.WayClips = .{ .get_up = 0, .walk = 1, .database_rises = &.{2} };
    const kept_alone: track.WayClips = .{ .walk = 1, .kept_rises = &.{3} };
    const database_and_kept: track.WayClips = .{ .walk = 1, .database_rises = &.{2}, .kept_rises = &.{3} };
    const cases = [_]Case{
        .{ .way_clips = database_alone, .source = .mocap, .expected_clip = 2 },
        .{ .way_clips = database_alone, .source = .flow, .expected_clip = 2 },
        .{ .way_clips = both_get_ups, .source = .mocap, .expected_clip = 0 },
        .{ .way_clips = both_get_ups, .source = .both, .expected_clip = 0 },
        .{ .way_clips = kept_alone, .source = .mocap, .expected_clip = 3 },
        .{ .way_clips = kept_alone, .source = .flow, .expected_clip = 3 },
        .{ .way_clips = database_and_kept, .source = .mocap, .expected_clip = 2 },
    };
    const kept_clip: u32 = 3;
    for (cases) |case| {
        const rule: track.WayRule = .{ .least_travel_metres = 0.2, .rise_from = case.source };
        var menu: track.WayMenu = try track.wayMenu(gpa, fleet, case.way_clips, rule, lying_share);
        defer menu.deinit(gpa);
        try expectEqual(case.way_clips.database_rises.len, menu.database_rises.len);
        try expectEqual(case.way_clips.kept_rises.len, menu.kept_rises.len);
        // The start lies on the first lying frame of the take or the kept rise - the get-up's own, in either.
        const listed: []const ?track.WayClipFrames =
            if (menu.database_rises.len > 0) menu.database_rises else menu.kept_rises;
        const lying_frames: []const track.WayFrame = listed[0].?.frames;
        try expect(lying_frames.len > 0);
        const dance_frame: usize = dance_clip.frame_count / 3;
        fleet.startFallen(0, 0, lying_frames[0].frame, 1, dance_frame);
        const rise: track.RuledWay = track.ruledWay(fleet, 0, &menu, null);
        try expect(rise == .begin);
        try expectEqual(track.WayKind.rise, rise.begin.kind);
        try expectEqual(case.expected_clip, rise.begin.way.clip);
        try expect(!track.isFlowRise(&menu, rise));
        try expectEqual(case.expected_clip == kept_clip, track.isKeptRise(&menu, rise));
    }
}

test "the action's mirror, for the ways' code: twice is nothing, and M a moves the body as the mirror image" {
    // THE ACTION's MIRROR (`rbt.ActionMirror`) on the robot, which faces x at rest: its left-right axis is y, and the
    // mirror's plane is the vertical plane through its root along x. What must hold:
    //   - M M a = a, and M keeps an action's length: mirroring twice is nothing, and a mirror keeps lengths;
    //   - THE BODY MOVES AS THE MIRROR IMAGE. An action a applied to the rest pose puts every body somewhere; M a
    //     puts a body at the mirror image of each of those places - exactly, a ball's three numbers and a hinge's one;
    //   - CONTROL: a itself does not - or the check above would pass for a map that did nothing;
    //   - with the limbs' stiffness in the action, a limb's stiffness goes to another limb's or stays, and back.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *const rbt.Model = &setup.imported.model;
    const rest_facing: Vec = (track.Task{}).rest_facing;
    var mirror: rbt.ActionMirror = try .init(gpa, m, .{ .rest_facing = rest_facing });
    defer mirror.deinit(gpa);
    const width: usize = rbt.actionSize(m);
    try expectEqual(width, mirror.width);
    var generator: Random.DefaultPrng = .init(11);
    const random: Random = generator.random();
    const action: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(action);
    for (action) |*number| {
        number.* = 0.5 * random.floatNorm(f32);
    }
    const mirrored_action: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(mirrored_action);
    const mirrored_twice: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(mirrored_twice);
    mirror.apply(action, mirrored_action);
    mirror.apply(mirrored_action, mirrored_twice);
    var length_squared: f32 = 0;
    var mirrored_length_squared: f32 = 0;
    for (action, mirrored_action, mirrored_twice) |number, mirrored_number, twice_number| {
        try expectApproxEqAbs(number, twice_number, 1.0e-5);
        length_squared += number * number;
        mirrored_length_squared += mirrored_number * mirrored_number;
    }
    try expectApproxEqRel(length_squared, mirrored_length_squared, 1.0e-4);

    // The body under a seen in the mirror, against the body under M a - and, the control, against the body under a.
    // The robot is drawn symmetric: its frames and its places both agree.
    const action_scale: f32 = 0.6;
    const mirrored_gap: rbt.ActionMirror.ImageGap = try mirror.imageGap(gpa, m, action, mirrored_action, action_scale);
    const unmirrored_gap: rbt.ActionMirror.ImageGap = try mirror.imageGap(gpa, m, action, action, action_scale);
    try expect(mirrored_gap.turn < 1.0e-4 and mirrored_gap.place < 1.0e-4);
    try expect(unmirrored_gap.turn > 0.05 and unmirrored_gap.place > 0.01);

    // With a stiffness per limb after the joints: one limb's stiffness alone becomes one limb's stiffness alone.
    var limb_mirror: rbt.ActionMirror = try .init(gpa, m, .{ .rest_facing = rest_facing, .limb_stiffness = true });
    defer limb_mirror.deinit(gpa);
    const limb_width: usize = width + m.limb_count;
    try expectEqual(limb_width, limb_mirror.width);
    const limb_action: []f32 = try gpa.alloc(f32, limb_width);
    defer gpa.free(limb_action);
    const limb_image: []f32 = try gpa.alloc(f32, limb_width);
    defer gpa.free(limb_image);
    const limb_back: []f32 = try gpa.alloc(f32, limb_width);
    defer gpa.free(limb_back);
    var limbs_that_change_sides: usize = 0;
    for (0..m.limb_count) |limb| {
        @memset(limb_action, 0);
        limb_action[width + limb] = 1;
        limb_mirror.apply(limb_action, limb_image);
        limb_mirror.apply(limb_image, limb_back);
        var image_sum: f32 = 0;
        for (limb_image[0..width]) |joint_number| {
            try expectEqual(@as(f32, 0), joint_number);
        }
        for (limb_image[width..]) |limb_number| {
            try expect(limb_number == 0 or limb_number == 1);
            image_sum += limb_number;
        }
        try expectEqual(@as(f32, 1), image_sum);
        try expectEqualSlices(f32, limb_action, limb_back);
        limbs_that_change_sides += @intFromBool(limb_image[width + limb] == 0);
    }
    // Two arms and two legs at least change sides.
    try expect(limbs_that_change_sides >= 4);
}

test "the ways' code: four numbers of a noise, held through a drift; the mirrored noise reads the other side" {
    // THE WAY's CODE (`track.WayCode`, `track.WayCodeDirections`) on the robot's action:
    //   - the four directions are of length 1 and at right angles, so a drawn noise's code is four independent
    //     standard normals;
    //   - THE MIRROR: the mirror image of a noise reads the opposite side and the same kind, frame and speed;
    //   - HELD: a second noise, made to read as the first one's code, reads as it - and is unchanged along a fifth
    //     direction at right angles to the four: only the code's part of the noise was touched;
    //   - a normal read as a share and as a choice: the table of `WayCode`'s notes.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *const rbt.Model = &setup.imported.model;
    var mirror: rbt.ActionMirror = try .init(gpa, m, .{ .rest_facing = (track.Task{}).rest_facing });
    defer mirror.deinit(gpa);
    const coded: track.CodedWays = .{};
    var directions: track.WayCodeDirections = try .init(gpa, mirror, coded.directions_seed);
    defer directions.deinit(gpa);
    const width: usize = directions.width;
    const code_count: usize = track.WayCode.number_count;
    for (0..code_count) |first| {
        for (0..code_count) |second| {
            var product: f32 = 0;
            for (directions.rowOf(first), directions.rowOf(second)) |first_number, second_number| {
                product += first_number * second_number;
            }
            const expected: f32 = if (first == second) 1 else 0;
            try expectApproxEqAbs(expected, product, 1.0e-5);
        }
    }
    var generator: Random.DefaultPrng = .init(23);
    const random: Random = generator.random();
    const noise: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(noise);
    const mirrored_noise: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(mirrored_noise);
    for (noise) |*number| {
        number.* = random.floatNorm(f32);
    }
    mirror.apply(noise, mirrored_noise);
    const code: track.WayCode = directions.read(noise);
    const mirrored_code: track.WayCode = directions.read(mirrored_noise);
    try expect(@abs(code.side) > 1.0e-3);
    try expectApproxEqAbs(-code.side, mirrored_code.side, 1.0e-4);
    try expectApproxEqAbs(code.kind, mirrored_code.kind, 1.0e-4);
    try expectApproxEqAbs(code.frame, mirrored_code.frame, 1.0e-4);
    try expectApproxEqAbs(code.speed, mirrored_code.speed, 1.0e-4);

    // A second noise - the first, drifted - and a fifth direction at right angles to the code's four.
    const drifted: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(drifted);
    const fifth: []f32 = try gpa.alloc(f32, width);
    defer gpa.free(fifth);
    for (drifted, fifth) |*drifted_number, *fifth_number| {
        drifted_number.* = random.floatNorm(f32);
        fifth_number.* = random.floatNorm(f32);
    }
    for (0..code_count) |index| {
        const row: []const f32 = directions.rowOf(index);
        var along_row: f32 = 0;
        for (fifth, row) |fifth_number, row_number| {
            along_row += fifth_number * row_number;
        }
        for (fifth, row) |*fifth_number, row_number| {
            fifth_number.* -= along_row * row_number;
        }
    }
    var along_fifth_before: f32 = 0;
    for (drifted, fifth) |drifted_number, fifth_number| {
        along_fifth_before += drifted_number * fifth_number;
    }
    const drifted_code: track.WayCode = directions.read(drifted);
    try expect(@abs(drifted_code.side - code.side) > 1.0e-3);
    directions.hold(code, drifted);
    const held_code: track.WayCode = directions.read(drifted);
    for (code.numbers(), held_code.numbers()) |wanted, held| {
        try expectApproxEqAbs(wanted, held, 1.0e-4);
    }
    var along_fifth_after: f32 = 0;
    for (drifted, fifth) |drifted_number, fifth_number| {
        along_fifth_after += drifted_number * fifth_number;
    }
    try expectApproxEqAbs(along_fifth_before, along_fifth_after, 1.0e-4);

    // A normal as a share, and as one of three.
    try expectApproxEqAbs(@as(f32, 0.5), track.WayCode.shareOf(0), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.8413447), track.WayCode.shareOf(1), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0668072), track.WayCode.shareOf(-1.5), 1.0e-5);
    try expectEqual(@as(usize, 0), track.WayCode.choiceOf(-1.5, 3));
    try expectEqual(@as(usize, 0), track.WayCode.choiceOf(-0.5, 3));
    try expectEqual(@as(usize, 1), track.WayCode.choiceOf(0, 3));
    try expectEqual(@as(usize, 2), track.WayCode.choiceOf(0.5, 3));
    try expectEqual(@as(usize, 2), track.WayCode.choiceOf(40, 3));
    try expectEqual(@as(usize, 0), track.WayCode.choiceOf(-40, 1));
}

test "coded ways: a code chooses the side, the kind, the frame and the speed; a way's promise; the clips' rates" {
    // The robot's two clips as a menu of ways, the dance standing in for a walk AND, under a third index, for the
    // walk's mirror image - two sides to tell apart. Four characters, each given codes (`track.codedWays`):
    //   0  lying as the get-up lies: every code RISES; the lowest frame number takes the rule's own frame, others
    //      other lying moments, none within the spacing of another; the speed's number sets the speed;
    //   1  on the dance, home 3 m ahead: every code WALKS (the menu has no run, and home is not yet offered); the
    //      side's sign takes the clip or its image; the lowest frame number on the clip's side is the rule's frame;
    //   2  on the dance itself: every code is HOME;
    //   3  on the dance, home 1.5 m ahead - past the rule's distance, within the coded ways': the kind's number
    //      chooses between a WALK and HOME.
    // THE PROMISE (`track.wayPromise`), a second on: home itself, 3 m off, carries the body nowhere - about 3 m are
    // left, as for a reference kept off any way; a walk begun there leaves less; a body at home is left near it.
    // THE RATES (`track.wayRatesOf`): the get-up's rise in seconds and the walk's speed, read from the clips.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip, dance_clip };
    const options: track.Fleet.Options = .{
        .envs = 4,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    const rule: track.WayRule = .{ .least_travel_metres = 0.2 };
    const way_clips: track.WayClips = .{ .get_up = 0, .walk = 1, .walk_mirrored = 2 };
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, lying_share);
    defer menu.deinit(gpa);
    const coded: track.CodedWays = .{};
    const rise_frames: []const track.WayFrame = menu.rises[0].?.frames;
    const dance_frame: usize = dance_clip.frame_count / 3;
    fleet.startFallen(0, 0, rise_frames[0].frame, 1, dance_frame);
    fleet.startDrifted(1, 1, dance_frame, 3.0, .ahead);
    fleet.startAt(2, 1, dance_frame);
    fleet.startDrifted(3, 1, dance_frame, 1.5, .ahead);

    // 0: every code rises. The frame's number from the lowest up: the rule's own frame first.
    const ruled_rise: track.RuledWay = track.ruledWay(fleet, 0, &menu, null);
    const frame_numbers = [_]f32{ -40, -0.6, 0, 0.6, 40 };
    var rise_codes: [frame_numbers.len]track.WayCode = undefined;
    for (&rise_codes, frame_numbers) |*rise_code, frame_number| {
        rise_code.* = .{ .side = -1, .kind = 1, .frame = frame_number, .speed = 40 };
    }
    var rises: [frame_numbers.len]track.RuledWay = undefined;
    track.codedWays(fleet, 0, &menu, coded, &rise_codes, &rises);
    const get_up: *const dance.Clip = clips[0];
    const spacing_frames: u32 = @round(coded.frame_spacing_seconds / get_up.frame_time);
    for (rises, 0..) |rise, index| {
        try expect(rise == .begin);
        try expectEqual(track.WayKind.rise, rise.begin.kind);
        try expectEqual(@as(u32, 0), rise.begin.way.clip);
        try expectApproxEqAbs(coded.fastest_speed, rise.begin.way.speed, 1.0e-4);
        for (rises[0..index]) |earlier| {
            const frame: u32 = rise.begin.way.frame;
            const earlier_frame: u32 = earlier.begin.way.frame;
            const apart: u32 = if (frame > earlier_frame) frame - earlier_frame else earlier_frame - frame;
            try expect(apart == 0 or apart >= spacing_frames);
        }
    }
    try expectEqual(ruled_rise.begin.way.frame, rises[0].begin.way.frame);

    // 1: every code walks; the side's sign takes the clip (1) or its image (2); the lowest frame number on the
    // clip's side is the rule's frame; the speed's number spans the clock's range.
    const ruled_walk: track.RuledWay = track.ruledWay(fleet, 1, &menu, null);
    const walk_codes = [_]track.WayCode{
        .{ .side = -0.3, .kind = -40, .frame = -40, .speed = -40 },
        .{ .side = 0.3, .kind = 40, .frame = -40, .speed = 0 },
        .{ .side = -2, .kind = 0, .frame = 40, .speed = 40 },
    };
    var walks: [walk_codes.len]track.RuledWay = undefined;
    track.codedWays(fleet, 1, &menu, coded, &walk_codes, &walks);
    for (walks) |walk| {
        try expect(walk == .begin);
        try expectEqual(track.WayKind.walk, walk.begin.kind);
    }
    try expectEqual(@as(u32, 1), walks[0].begin.way.clip);
    try expectEqual(@as(u32, 2), walks[1].begin.way.clip);
    try expectEqual(@as(u32, 1), walks[2].begin.way.clip);
    try expectEqual(ruled_walk.begin.way.clip, walks[0].begin.way.clip);
    try expectEqual(ruled_walk.begin.way.frame, walks[0].begin.way.frame);
    try expectEqual(walks[0].begin.way.frame, walks[1].begin.way.frame);
    try expect(walks[2].begin.way.frame != walks[0].begin.way.frame);
    try expectApproxEqAbs(coded.slowest_speed, walks[0].begin.way.speed, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 1), walks[1].begin.way.speed, 1.0e-4);
    try expectApproxEqAbs(coded.fastest_speed, walks[2].begin.way.speed, 1.0e-4);

    // 2: at home, home whatever the code. 3: between the rule's distance and the coded ways', the kind's number
    // chooses a walk or home.
    try expect(track.codedWay(fleet, 2, &menu, coded, walk_codes[0]) == .home);
    try expect(track.codedWay(fleet, 2, &menu, coded, walk_codes[1]) == .home);
    try expect(track.codedWay(fleet, 3, &menu, coded, .{ .kind = -1 }) == .begin);
    try expect(track.codedWay(fleet, 3, &menu, coded, .{ .kind = 1 }) == .home);

    // THE PROMISE, a second on. Home, 3 m off, carries the body nowhere: the body where it is against home then,
    // about the 3 m there are - and a reference kept off any way promises the same. The walk leaves less. A body at
    // home is left as far as home moves in its second.
    var scratch: track.ReferenceScratch = try .init(gpa, m);
    defer scratch.deinit(gpa);
    const second_of_steps: u32 = @round(1.0 / m.opt.timestep);
    const walk_promise: rbt.ReturnGap = track.wayPromise(fleet, &scratch, 1, walks[1], second_of_steps);
    const kept_far_promise: rbt.ReturnGap = track.wayPromise(fleet, &scratch, 1, .keep, second_of_steps);
    const home_promise: rbt.ReturnGap = track.wayPromise(fleet, &scratch, 1, .home, second_of_steps);
    const kept_home_promise: rbt.ReturnGap = track.wayPromise(fleet, &scratch, 2, .keep, second_of_steps);
    try expect(@abs(home_promise.floor_distance - 3.0) < 0.75);
    try expectEqual(home_promise.floor_distance, kept_far_promise.floor_distance);
    try expect(walk_promise.floor_distance < home_promise.floor_distance - 0.1);
    try expect(kept_home_promise.floor_distance < 0.75);
    const potential: rbt.ReturnPotential = .{};

    // THE RATES: the get-up rises in a time of its own, the walk's frames travel at least the menu's least.
    const rates: track.WayRates = try track.wayRatesOf(gpa, fleet, way_clips, &menu, .{});
    const rise_seconds: f32 = rates.rise_seconds orelse return error.NoRiseTimed;
    const walk_speed: f32 = rates.walk_speed orelse return error.NoWalkTimed;
    try expect(rise_seconds > 0.2 and rise_seconds < 10);
    try expect(walk_speed >= rule.least_travel_metres / rule.travel_seconds and walk_speed < 4);
    const applied: rbt.ReturnPotential = rates.appliedTo(potential);
    try expectEqual(rise_seconds, applied.rise_seconds);
    try expectEqual(walk_speed, applied.walk_speed);
    try expectEqual(potential.turn_rate, applied.turn_rate);
}

test "a return's replans: the rule read for a body, the code that reads the rule's way, a wide draw over the kinds" {
    // The coded ways' fleet and menu again (the dance a walk and, under a third index, its mirror image):
    //   - A SHARE's NUMBER (`WayCode.normalOfShare`) is the share's own: Phi of it gives the share back.
    //   - THE RULE FOR A BODY (`track.ruledWayFor`) - its body where it is, its home's state - is the fleet's rule
    //     (`track.ruledWay`) where no way is under way: a rise for the lying character, a walk for the far one.
    //   - THE RULE's CODE (`track.wayCodeOfAsked`) reads as the rule's way: the same clip, frame and speed.
    //   - A WIDE DRAW (`track.drawWideCodes`) of fourteen codes: pairs on both sides, alike but for the side; the far
    //     character walks on both clips, seven each; at 1.5 m - a walk or home - both kinds on both sides.
    //   - Kept by the rule: on a rise already, a lying body keeps it; on a walk already, a far one keeps it.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip, dance_clip };
    const options: track.Fleet.Options = .{
        .envs = 4,
        .capacity = 32,
        .task = .{ .head_body = "head" },
        .body_names = setup.imported.names,
    };
    const fleet: *track.Fleet = try track.Fleet.init(gpa, m, &clips, options);
    defer fleet.deinit();
    const rule: track.WayRule = .{ .least_travel_metres = 0.2 };
    const way_clips: track.WayClips = .{ .get_up = 0, .walk = 1, .walk_mirrored = 2 };
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, lying_share);
    defer menu.deinit(gpa);
    const coded: track.CodedWays = .{};
    const rise_frames: []const track.WayFrame = menu.rises[0].?.frames;
    const dance_frame: usize = dance_clip.frame_count / 3;
    fleet.startFallen(0, 0, rise_frames[0].frame, 1, dance_frame);
    fleet.startDrifted(1, 1, dance_frame, 3.0, .ahead);
    fleet.startDrifted(3, 1, dance_frame, 1.5, .ahead);

    // A share's number.
    const shares = [_]f32{ 0.001, 0.1, 0.25, 0.5, 0.75, 0.97 };
    for (shares) |share| {
        const number: f32 = track.WayCode.normalOfShare(share);
        try expectApproxEqAbs(share, track.WayCode.shareOf(number), 1.0e-5);
    }
    try expectApproxEqAbs(@as(f32, 0), track.WayCode.normalOfShare(0.5), 1.0e-5);

    // The rule for a body, and the code that reads the rule's way, for the lying character and the far one.
    for ([_]usize{ 0, 1 }) |env| {
        const fleets_rule: track.RuledWay = track.ruledWay(fleet, env, &menu, null);
        fleet.homeReferenceAt(env);
        const body: track.WayBody = track.wayBodyOf(fleet, env);
        const home: track.State = fleet.home_reference.state;
        const bodys_rule: track.RuledWay = track.ruledWayFor(fleet, body, home, &menu, null);
        try expect(fleets_rule == .begin and bodys_rule == .begin);
        try expectEqual(fleets_rule.begin.kind, bodys_rule.begin.kind);
        try expectEqual(fleets_rule.begin.way, bodys_rule.begin.way);
        const rules_code: track.WayCode = track.wayCodeOfAsked(fleet, body, home, &menu, coded, bodys_rule);
        var read_back: [1]track.RuledWay = undefined;
        track.codedWaysFor(fleet, body, home, &menu, coded, &.{rules_code}, &read_back);
        try expect(read_back[0] == .begin);
        try expectEqual(bodys_rule.begin.kind, read_back[0].begin.kind);
        try expectEqual(bodys_rule.begin.way.clip, read_back[0].begin.way.clip);
        try expectEqual(bodys_rule.begin.way.frame, read_back[0].begin.way.frame);
        try expectApproxEqAbs(bodys_rule.begin.way.speed, read_back[0].begin.way.speed, 1.0e-4);
        // Kept by the rule: the kind it would begin is the kind under way.
        const kept: track.RuledWay = track.ruledWayFor(fleet, body, home, &menu, bodys_rule.begin.kind);
        try expect(kept == .keep);
    }

    // A wide draw of fourteen: seven pairs, alike but for the side, each side once a pair; the pairs' kinds spread.
    var stream: Random.DefaultPrng = .init(5);
    const random: Random = stream.random();
    var wide: [14]track.WayCode = undefined;
    track.drawWideCodes(random, &wide);
    for (0..7) |pair| {
        const first: track.WayCode = wide[2 * pair];
        const mirror: track.WayCode = wide[2 * pair + 1];
        try expect(first.side < 0 and mirror.side >= 0);
        try expectEqual(first.kind, mirror.kind);
        try expectEqual(first.frame, mirror.frame);
        try expectEqual(first.speed, mirror.speed);
        const kind_share: f32 = track.WayCode.shareOf(first.kind);
        const pair_start: f32 = _f32(pair) / 7;
        try expect(kind_share >= pair_start - 1.0e-5 and kind_share <= pair_start + 1.0 / 7.0 + 1.0e-5);
    }
    // The far character walks, on both clips alike; at 1.5 m, a walk and home, each on both sides.
    var far_ways: [14]track.RuledWay = undefined;
    track.codedWays(fleet, 1, &menu, coded, &wide, &far_ways);
    var walks_by_clip: [3]usize = .{ 0, 0, 0 };
    for (far_ways) |way| {
        try expect(way == .begin and way.begin.kind == .walk);
        walks_by_clip[way.begin.way.clip] += 1;
    }
    try expectEqual(@as(usize, 7), walks_by_clip[1]);
    try expectEqual(@as(usize, 7), walks_by_clip[2]);
    var near_ways: [14]track.RuledWay = undefined;
    track.codedWays(fleet, 3, &menu, coded, &wide, &near_ways);
    var near_walks: usize = 0;
    var near_homes: usize = 0;
    for (near_ways) |way| {
        near_walks += @intFromBool(way == .begin and way.begin.kind == .walk);
        near_homes += @intFromBool(way == .home);
    }
    try expect(near_walks >= 6 and near_homes >= 6);

    // THE HALVES OF THE RETURNS (`rbt.drawReturnGroup`): of 4,096 episodes - 64 worlds, 64 episodes each - half
    // planned, half ruled, within five spreads of a coin's count (32); the same draw again the same.
    var planned_count: u32 = 0;
    for (0..64) |world| {
        for (0..64) |episode| {
            const group: rbt.ReturnGroup = rbt.drawReturnGroup(fleet.draw_seed, @intCast(world), @intCast(episode));
            planned_count += @intFromBool(group == .planned);
            try expectEqual(group, rbt.drawReturnGroup(fleet.draw_seed, @intCast(world), @intCast(episode)));
        }
    }
    try expect(planned_count >= 2048 - 160 and planned_count <= 2048 + 160);
    // The lane's counts by half: a ruled fallen start and its return counted in the totals and the ruled half's; a
    // planned drifted start in the totals alone.
    const fallen_starts_before: u64 = fleet.fallen_starts;
    const fallen_returns_before: u64 = fleet.fallen_returns;
    const drifted_starts_before: u64 = fleet.drifted_starts;
    const ruled_before: track.LaneCounts = fleet.ruled_lane;
    fleet.noteDeviceStart(2, .fallen, .ruled);
    fleet.noteReturnOf(2);
    fleet.noteDeviceStart(2, .drifted, .planned);
    try expectEqual(fallen_starts_before + 1, fleet.fallen_starts);
    try expectEqual(fallen_returns_before + 1, fleet.fallen_returns);
    try expectEqual(drifted_starts_before + 1, fleet.drifted_starts);
    try expectEqual(ruled_before.fallen_starts + 1, fleet.ruled_lane.fallen_starts);
    try expectEqual(ruled_before.fallen_returns + 1, fleet.ruled_lane.fallen_returns);
    try expectEqual(ruled_before.drifted_starts, fleet.ruled_lane.drifted_starts);
    // THE STUDENT's CHARACTERS, in neither half: the fleet told its first character is a pose student's, that
    // character's episodes are the student's group whatever half is drawn for them - the one under way and those a
    // host tells from then on. A fallen start told ruled and its return are counted in the totals and the student's
    // counts; the ruled half's and the planned half's do not move. Another character's are counted as before.
    const planned_before: track.LaneCounts = fleet.plannedLane();
    const ruled_before_student: track.LaneCounts = fleet.ruled_lane;
    const fallen_starts_before_student: u64 = fleet.fallen_starts;
    try expectEqual(@as(u64, 0), fleet.student_lane.fallen_starts);
    fleet.setStudentCharacters(1);
    try expectEqual(rbt.ReturnGroup.student, fleet.start_groups[0]);
    fleet.noteDeviceStart(0, .fallen, .ruled);
    fleet.noteReturnOf(0);
    fleet.noteDeviceStart(0, .drifted, .planned);
    try expectEqual(rbt.ReturnGroup.student, fleet.start_groups[0]);
    try expectEqual(fallen_starts_before_student + 1, fleet.fallen_starts);
    try expectEqual(@as(u64, 1), fleet.student_lane.fallen_starts);
    try expectEqual(@as(u64, 1), fleet.student_lane.fallen_returns);
    try expectEqual(@as(u64, 1), fleet.student_lane.drifted_starts);
    try expectEqual(ruled_before_student, fleet.ruled_lane);
    try expectEqual(planned_before, fleet.plannedLane());
    fleet.noteDeviceStart(2, .fallen, .planned);
    try expectEqual(rbt.ReturnGroup.planned, fleet.start_groups[2]);
    try expectEqual(planned_before.fallen_starts + 1, fleet.plannedLane().fallen_starts);
    try expectEqual(@as(u64, 1), fleet.student_lane.fallen_starts);
}

test "robot_latent_kit: the returns' probe on the robot and clips - each start's variants once, the servo never up" {
    // THE RETURNS' PROBE (`track.probeReturns`) on the robot with its two clips - the get-up, whose lying frames the
    // fallen starts begin as, and the dance, judged - with the servo alone, each start followed two seconds, a blended
    // one a second after its blend:
    //   - every kept start has each of the probe's variants once, in the probe's order, followed its kind's decisions;
    //   - no fallen start gets up: the servo holds the reference's joints, and standing up from the floor takes more;
    //   - a blended start's arriving moment leaves its follow room in its clip.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.initTwoClips(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    var checks: report.Checks = .{};
    const dance_clip: *const dance.Clip = if (setup.second_clip) |*second| second else return error.NoSecondClip;
    const clips = [_]*const dance.Clip{ &setup.clip, dance_clip };
    const options: track.Fleet.Options = .{ .task = .{ .head_body = "head" }, .body_names = setup.imported.names };
    const probe: track.ReturnProbe = .{ .follow_seconds = 2, .blend_settle_seconds = 0.5, .blend_follow_seconds = 1 };
    const starts = [_]usize{ dance_clip.frame_count / 5, dance_clip.frame_count / 3 };
    var lines: ArrayList(track.ReturnLine) = .empty;
    defer lines.deinit(gpa);
    try track.probeReturns(gpa, m, &clips, 1, 0, options, &starts, null, probe, &lines);
    const variant_count: usize = probe.variantCount(true);
    const line_count: usize = lines.items.len;
    checks.holds(line_count > 0 and line_count % variant_count == 0, "{d} lines for {d} variants a start\n", .{
        line_count,
        variant_count,
    });
    const kept_count: usize = line_count / variant_count;
    const decision_seconds: f32 = track.secondsPerDecision(dance_clip.frame_time, options.decide_every);
    const steps: track.ReturnSteps = probe.stepsAt(decision_seconds);
    var kinds_seen: [4]usize = @splat(0);
    for (lines.items, 0..) |line, index| {
        const variant: track.ReturnVariant = probe.variantAt(true, index / kept_count);
        const twin: track.ReturnLine = lines.items[index % kept_count];
        const is_variant: bool = line.kind == variant.kind and line.drift_metres == variant.drift_metres and
            line.direction == variant.direction;
        const is_same_start: bool = line.start_frame == twin.start_frame;
        const followed_all: bool = line.followed_steps == steps.lengthOf(line.kind);
        checks.holds(is_variant and is_same_start and followed_all, "line {d}: {t} at {d}, followed {d}\n", .{
            index,
            line.kind,
            line.start_frame,
            line.followed_steps,
        });
        kinds_seen[@backingInt(line.kind)] += 1;
        report.print("{t} at {d}: {d} m {t}, stayed up {}, back {d}, up {d}, pose {d}, place {d}, path {d:.2}/" ++
            "{d:.2} m, excess jerk {d:.2}\n", .{
            line.kind,
            line.start_frame,
            line.drift_metres,
            line.direction,
            line.stayed_up,
            line.back_steps,
            line.got_up_steps,
            line.pose_back_steps,
            line.place_back_steps,
            line.path_metres,
            line.straight_metres,
            line.excessJerk(),
        });
        if (line.kind == .fallen) {
            checks.holds(!line.gotUp() and !line.isBack(), "a fallen start at {d} got up under the servo, at {d}\n", .{
                line.start_frame,
                line.got_up_steps,
            });
        }
        if (line.kind == .blended) {
            const arriving: *const dance.Clip = clips[line.arriving_clip];
            const follow_frames: usize = steps.blend_follow * options.decide_every;
            const has_room: bool = line.arriving_frame + follow_frames + options.decide_every < arriving.frame_count;
            checks.holds(has_room, "a blend arriving at {d} of clip {d}'s {d} frames\n", .{
                line.arriving_frame,
                line.arriving_clip,
                arriving.frame_count,
            });
        }
    }
    const per_start = [4]usize{ 1, 1, probe.drift_metres.len * track.PushDirection.count, 1 };
    for (kinds_seen, per_start, 0..) |seen, each, kind_index| {
        checks.holds(seen == each * kept_count, "{d} lines of kind {d} for {d} starts\n", .{
            seen,
            kind_index,
            kept_count,
        });
    }
    try checks.finish();
}

/// A whole-body state moved as one: every body turned by `turn` about the point `pivot`, then shifted by `shift` - its
/// velocities turned with it. Seen from its own root, nothing changed.
fn turnAndShiftState(
    state: *track.State,
    pivot: Vec,
    turn: Quat,
    shift: Vec,
) void {
    for (state.positions, state.rotations, state.velocities, state.angular) |*position, *rotation, *velocity, *spin| {
        position.* = pivot + zm.rotate(turn, position.* - pivot) + shift;
        rotation.* = zm.qmul(turn, rotation.*);
        velocity.* = zm.rotate(turn, velocity.*);
        spin.* = zm.rotate(turn, spin.*);
    }
}

/// One state's copy into another of the same model.
fn copyState(from: track.State, into: *track.State) void {
    @memcpy(into.positions, from.positions);
    @memcpy(into.rotations, from.rotations);
    @memcpy(into.velocities, from.velocities);
    @memcpy(into.angular, from.angular);
    @memcpy(into.lowest, from.lowest);
}

test "robot_latent_kit: the reward in imagination is robot.zig's, on states posed back from their features and roots" {
    // THE REWARD IN IMAGINATION (`zn_mlp.lat_super_mimic_reward`) reads a character from its local features - in the
    // normaliser's units - and its root's pose, as the world model imagines both. Here they are real states: each
    // encoded as the fleet encodes them (`track.local`, normalised by an uneven normaliser), its root's pose as the
    // ring records it. Posed back on the device, every term must be robot.zig's on the host's own bodies
    // (`track.superMimicTracking`), to rounding. Six (row, state) pairs in one dispatch:
    //   - a character exactly on its reference: every term 1, the total SuperMimic's most;
    //   - the same character turned 30 degrees about the vertical and moved 0.2 m across the floor: the bodies'
    //     positions and rotations re-anchored, so still 1; the root's two terms its distance's and its turn's;
    //   - four of the fleet's recorded states, each against the reference at its record's frame.
    // The joint limits charged as well, every ball's box narrowed to its middle so that every ball is past it: the
    // excess read off the posed bodies is the host's on its own (`rbt.superMimicBodiesLimitExcess`), and the turned
    // character's the one on the reference's - a turn of the whole character turns no joint.
    // Each state's soft termination is the host's on its own bodies (`rbt.superMimicSoftTermination`), at a fall of
    // 0.3 m, 0.3 m wide, and a tilt of 0.5, 0.5 wide, along the fleet's root's up axis - wide enough that every pair,
    // on its reference or a record falling without a policy, reads well inside (0, 1); no raw actions are given, so
    // no action rate is written.
    // A second dispatch with every imagined root raised 0.5 m: the same numbers, bit for bit - the root's height is its
    // height feature, not its pose's.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = fleet.root;
    const f: u32 = setup.features;
    const rows: u32 = 3;
    const steps: u32 = 2;
    const pairs: u32 = rows * steps;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const scales: track.SuperMimicScales = .{};
    // Records to judge: 40 steps of a small action.
    const actions: []f32 = try gpa.alloc(f32, fleet.options.envs * track.actionSize(m));
    defer gpa.free(actions);
    for (actions, 0..) |*action, i| {
        action.* = 0.02 * _f32(i % 5) - 0.04;
    }
    for (0..40) |_| {
        _ = fleet.step(actions);
    }
    // The activations: the normaliser, the imagined states, their goals, the two root blocks, the reward's numbers.
    const norm_at: u32 = 0;
    const states_at: u32 = norm_at + 2 * f;
    const goals_at: u32 = states_at + pairs * f;
    const roots_at: u32 = goals_at + pairs * f;
    const goal_roots_at: u32 = roots_at + (steps + 1) * rows * pose_numbers;
    const reward_at: u32 = goal_roots_at + steps * rows * pose_numbers;
    const limits_at: u32 = reward_at + zn_mlp.lat_reward_numbers * pairs;
    const total: u32 = limits_at + m.body_count * zn_mlp.lat_limit_numbers;
    const acts: []f32 = try gpa.alloc(f32, total);
    defer gpa.free(acts);
    @memset(acts, 0);
    // The joint limits: the fleet's boxes, each narrowed to its middle, as the limits table holds them.
    const narrowed: []?rbt.RotationBox = try gpa.dupe(?rbt.RotationBox, fleet.rotation_boxes);
    defer gpa.free(narrowed);
    for (narrowed) |*maybe_box| {
        if (maybe_box.*) |*box| {
            const middle: Vec = (box.low + box.high) * splat(0.5);
            box.low = middle;
            box.high = middle;
        }
    }
    const limits: rbt.ModelBallLimits = .{ .m = m, .boxes = narrowed };
    for (0..m.body_count) |body| {
        if (limits.boxed(body)) {
            const parent: u32 = @intCast(limits.parent(body));
            const rest: Quat = limits.rest(body);
            const row_numbers: [zn_mlp.lat_limit_numbers]f32 = zn_mlp.latLimitRow(parent, rest, limits.box(body));
            const row_at: usize = limits_at + body * zn_mlp.lat_limit_numbers;
            @memcpy(acts[row_at..][0..zn_mlp.lat_limit_numbers], &row_numbers);
        }
    }
    // An uneven normaliser, so every feature is taken out of units of its own.
    for (0..f) |feature| {
        const phase: f32 = _f32(feature);
        acts[norm_at + feature] = 0.05 * @sin(phase);
        acts[norm_at + f + feature] = 0.5 + 0.01 * _f32(feature % 13);
    }
    var sim: track.State = try .init(gpa, m.body_count);
    defer sim.deinit(gpa);
    var reference: track.State = try .init(gpa, m.body_count);
    defer reference.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const raw: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(raw);
    var expected: [pairs]rbt.SuperMimicTracking = undefined;
    var expected_limits: [pairs]f32 = undefined;
    var expected_terminations: [pairs]f32 = undefined;
    const fall: rbt.SoftFall = .{
        .height = 0.3,
        .height_width = 0.3,
        .tilt = 0.5,
        .tilt_width = 0.5,
        .root_up = fleet.root_up,
    };
    const turn_angle: f32 = pi / 6.0;
    const turn: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), turn_angle);
    const shift: Vec = vec(0.2, 0, 0);
    for (0..pairs) |pair_index| {
        const pair: u32 = @intCast(pair_index);
        const row: u32 = pair % rows;
        const state: u32 = pair / rows + 1;
        // The pair: on the reference, turned and moved, or a record against its frame.
        if (pair < 2) {
            fleet.referenceStateInto(&setup.clip, 150, &data, &reference);
            copyState(reference, &sim);
            if (pair == 1) {
                // About the root itself, so the root moves by the shift alone.
                turnAndShiftState(&sim, reference.positions[root], turn, shift);
            }
        } else {
            const env: usize = pair - 2;
            const index: u64 = 20 + 3 * @as(u64, pair);
            fleet.stateAt(env, index, &data, &sim);
            const frame: u32 = fleet.replay.frameAt(env, index);
            fleet.referenceStateInto(&setup.clip, frame, &data, &reference);
        }
        expected[pair] = track.superMimicTracking(sim, reference, root, scales);
        expected_limits[pair] =
            rbt.superMimicBodiesLimitExcess(rbt.BodySlices, rbt.ModelBallLimits, track.bodiesOf(sim), limits);
        expected_terminations[pair] = rbt.superMimicSoftTermination(
            rbt.BodySlices,
            track.bodiesOf(sim),
            track.bodiesOf(reference),
            root,
            fall,
        );
        // Each encoded as the fleet encodes a state, normalised; its root's pose as the ring records it.
        const encoded = [_]struct { state: *const track.State, at: u32 }{
            .{ .state = &sim, .at = states_at + pair * f },
            .{ .state = &reference, .at = goals_at + pair * f },
        };
        for (encoded) |one| {
            track.local(one.state.*, root, raw);
            for (raw, 0..) |value, feature| {
                const mean: f32 = acts[norm_at + feature];
                const spread: f32 = acts[norm_at + f + feature];
                acts[one.at + feature] = (value - mean) / spread;
            }
        }
        const sim_root: rbt.Pose = .{ .pos = sim.positions[root], .rot = sim.rotations[root] };
        const reference_root: rbt.Pose = .{ .pos = reference.positions[root], .rot = reference.rotations[root] };
        const in_block: u32 = row * pose_numbers;
        const block_floats: u32 = rows * pose_numbers;
        const root_at: u32 = roots_at + state * block_floats + in_block;
        const goal_root_at: u32 = goal_roots_at + (state - 1) * block_floats + in_block;
        const sim_root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = sim_root.numbers();
        const reference_root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = reference_root.numbers();
        @memcpy(acts[root_at..][0..pose_numbers], &sim_root_numbers);
        @memcpy(acts[goal_root_at..][0..pose_numbers], &reference_root_numbers);
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = total;
    host.upload(.acts, acts);
    const base: zn_mlp.Params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .norm_off = norm_at,
        .x_off = states_at,
        .t_off = goals_at,
        .y_off = reward_at,
        .lat_roots_off = roots_at,
        .lat_goal_roots_off = goal_roots_at,
    };
    const with_reward: zn_mlp.Params =
        zn_mlp.withSuperMimicReward(base, @intCast(m.body_count), @intCast(root), scales, fall);
    host.params = zn_mlp.withSuperMimicLimits(with_reward, limits_at);
    host.run("lat_super_mimic_reward", pairs);
    const rewarded: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const numbers: []f32 = try gpa.dupe(f32, rewarded[reward_at..][0 .. zn_mlp.lat_reward_numbers * pairs]);
    defer gpa.free(numbers);
    var checks: report.Checks = .{};
    for (0..pairs) |pair| {
        const tracking: rbt.SuperMimicTracking = expected[pair];
        const host_numbers = [zn_mlp.lat_reward_numbers]f32{
            tracking.body_position,
            tracking.body_rotation,
            tracking.body_velocity,
            tracking.body_angular,
            tracking.root_position,
            tracking.root_rotation,
            tracking.total,
            0,
            expected_limits[pair],
            0,
            expected_terminations[pair],
        };
        for (host_numbers, 0..) |host_number, number| {
            const device_number: f32 = numbers[number * pairs + pair];
            const term_name: []const u8 = @tagName(@as(zn_mlp.LatRewardNumber, @fromBackingInt(@intCast(number))));
            checks.holds(@abs(device_number - host_number) <= 1e-4, "pair {d}'s {s}: {d} in imagination, {d} on " ++
                "the host's bodies\n", .{ pair, term_name, device_number, host_number });
        }
    }
    // On the reference: every term 1. Turned and moved: the bodies re-anchored, the root's two terms by their errors.
    const most: f32 = scales.maxStepTracking();
    const total_number: u32 = @backingInt(zn_mlp.LatRewardNumber.total);
    checks.holds(@abs(numbers[total_number * pairs] - most) <= 1e-4, "on the reference, a total of {d}, not {d}\n", .{
        numbers[total_number * pairs],
        most,
    });
    const turned_position: f32 = numbers[@backingInt(zn_mlp.LatRewardNumber.body_position) * pairs + 1];
    const turned_rotation: f32 = numbers[@backingInt(zn_mlp.LatRewardNumber.body_rotation) * pairs + 1];
    checks.holds(@abs(turned_position - 1) <= 1e-4 and @abs(turned_rotation - 1) <= 1e-4, "turned and moved, the " ++
        "bodies' re-anchored terms {d} and {d}, not 1\n", .{ turned_position, turned_rotation });
    const shift_squared: f32 = dot3(shift, shift);
    const turn_squared: f32 = turn_angle * turn_angle;
    const expected_root_position: f32 = @exp(-shift_squared / (scales.root_position * scales.root_position));
    const expected_root_rotation: f32 = @exp(-turn_squared / (scales.root_rotation * scales.root_rotation));
    const turned_root_position: f32 = numbers[@backingInt(zn_mlp.LatRewardNumber.root_position) * pairs + 1];
    const turned_root_rotation: f32 = numbers[@backingInt(zn_mlp.LatRewardNumber.root_rotation) * pairs + 1];
    checks.holds(@abs(turned_root_position - expected_root_position) <= 1e-4, "turned and moved, the root's " ++
        "position term {d}, not {d}\n", .{ turned_root_position, expected_root_position });
    checks.holds(@abs(turned_root_rotation - expected_root_rotation) <= 1e-4, "turned and moved, the root's " ++
        "rotation term {d}, not {d}\n", .{ turned_root_rotation, expected_root_rotation });
    // The joint limits: every narrowed ball past its box, and the turned character's excess the reference's own.
    const limit_number: u32 = @backingInt(zn_mlp.LatRewardNumber.joint_limit);
    const on_reference_excess: f32 = numbers[limit_number * pairs];
    const turned_excess: f32 = numbers[limit_number * pairs + 1];
    checks.holds(on_reference_excess > 0.1, "on the reference, the narrowed boxes' excess {d}\n", .{
        on_reference_excess,
    });
    checks.holds(@abs(turned_excess - on_reference_excess) <= 1e-4, "turned and moved, an excess of {d}, not the " ++
        "reference's {d}\n", .{ turned_excess, on_reference_excess });
    // The terminations: each inside (0, 1), so that the comparison above measured a sigmoid on its slope.
    const termination_number: u32 = @backingInt(zn_mlp.LatRewardNumber.termination);
    for (numbers[termination_number * pairs ..][0..pairs], 0..) |termination, pair| {
        checks.holds(termination > 0.01 and termination < 0.99, "pair {d}'s soft termination {d}, not on the " ++
            "sigmoids' slopes\n", .{ pair, termination });
    }
    // THE ROOT's HEIGHT IS ITS HEIGHT FEATURE: every imagined root raised 0.5 m, the same numbers.
    for (1..steps + 1) |state| {
        for (0..rows) |row| {
            const root_at: usize = roots_at + (state * rows + row) * pose_numbers;
            acts[root_at + 2] += 0.5;
        }
    }
    host.upload(.acts, acts);
    host.run("lat_super_mimic_reward", pairs);
    const raised: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const raised_numbers: []const f32 = raised[reward_at..][0 .. zn_mlp.lat_reward_numbers * pairs];
    checks.holds(eql(f32, numbers, raised_numbers), "the imagined roots raised 0.5 m changed the reward: its height " ++
        "is not its height feature\n", .{});
    try checks.finish();
}

/// One row's values of the reward's number `number` at every state, into the reward's blocks at the start of `acts`
/// (`zn_mlp.LatRewardNumber`'s order, each block [state][row]).
fn setRewardNumbers(
    acts: []f32,
    rows: u32,
    number: zn_mlp.LatRewardNumber,
    row: u32,
    values: []const f32,
) void {
    const count: u32 = rows * _u32(values.len);
    const block_at: u32 = @backingInt(number) * count;
    for (values, 0..) |value, state| {
        acts[block_at + _u32(state) * rows + row] = value;
    }
}

test "robot_latent_kit: the survival along the rollout - the reward's numbers walked a row at a time, by hand" {
    // THE SURVIVAL (`zn_mlp.lat_survival`): a thread a row walks the reward's numbers (`lat_super_mimic_reward`'s
    // blocks) by `rbt.survivalOver`. Two rows of three states, at a discount of 0.5 a decision, a loss's weight of
    // -0.25 and SuperMimic's weights - the contact term's 0.25, the joint limits' -2, the action rate's -0.1:
    //   - row 0, its tracking totals alone, 1, 4 and 12 - discounted, 1, 2 and 3 - its terminations 0.1, 0.5 and 0.2:
    //     `rbt.survivalOver`'s worked example without its bootstrap - survivals 1, 0.9 and 0.45, 0.36 past the
    //     horizon; nothing to come after the last state, so the walk back's returns 3.5, 3 and 0, and the
    //     terminations' gradients -3.5, -2.7 and 0, times the loss's weight;
    //   - row 1, every term charged and a certain fall at its second state: survivals 1, 1 and 0, nothing past the
    //     horizon; its discounted rewards 1.05, 0.95 and 0.1, so the gradients -0.95, -0.1 and 0 - the third state lies
    //     past a certain fall, and its termination changes nothing.
    // Then THE SAME WALK WITH A RETURN PAST THE HORIZON and no critic (`lat_horizon_value` 32, so B = 0.5^3 x 32 = 4
    // for both rows): the survivals unchanged; row 0 is `rbt.survivalOver`'s worked example whole, its gradients
    // -5.1, -5.58 and -1.8; row 1's certain fall at its second state now costs the third state's reward and the
    // return past the horizon, 0.1 + 0.7 x 4 = 2.9 - its gradients -0.95, -2.9 and 0.
    const rows: u32 = 2;
    const steps: u32 = 3;
    const count: u32 = rows * steps;
    const survival_at: u32 = zn_mlp.lat_reward_numbers * count;
    const acts_total: u32 = survival_at + (steps + 1) * rows;
    const gradient_at: u32 = 0;
    const dacts_total: u32 = gradient_at + count;
    var acts: [acts_total]f32 = @splat(0);
    setRewardNumbers(&acts, rows, .total, 0, &.{ 1, 4, 12 });
    setRewardNumbers(&acts, rows, .termination, 0, &.{ 0.1, 0.5, 0.2 });
    setRewardNumbers(&acts, rows, .total, 1, &.{ 1.0, 2.0, 0.5 });
    setRewardNumbers(&acts, rows, .contact, 1, &.{ 1.2, 0.4, 2.0 });
    setRewardNumbers(&acts, rows, .joint_limit, 1, &.{ 0.1, 0, 0.3 });
    setRewardNumbers(&acts, rows, .action_rate, 1, &.{ 0.5, 2.0, 0 });
    setRewardNumbers(&acts, rows, .termination, 1, &.{ 0, 1, 0.3 });
    const dacts: [dacts_total]f32 = @splat(0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(acts_total, dacts_total);
    host.upload(.acts, &acts);
    host.upload(.dacts, &dacts);
    const scales: rbt.SuperMimicScales = .{};
    const fall: rbt.SoftFall = .of(scales, 1, vec(0, 0, 1));
    const loss_weight: f32 = -0.25;
    const survival_inputs: zn_mlp.Params = .{
        .rows = rows,
        .lat_steps = steps,
        .x_off = 0,
        .lat_survival_off = survival_at,
        .lat_termination_gradient_off = gradient_at,
        .loss_weight = loss_weight,
        .gamma = 0.5,
    };
    const no_bodies: u32 = 0;
    const no_root: u32 = 0;
    host.params = zn_mlp.withSuperMimicReward(survival_inputs, no_bodies, no_root, scales, fall);
    host.run("lat_survival", rows);
    const acts_read: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var survivals: [(steps + 1) * rows]f32 = undefined;
    @memcpy(&survivals, acts_read[survival_at..][0 .. (steps + 1) * rows]);
    const dacts_read: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    var gradients: [count]f32 = undefined;
    @memcpy(&gradients, dacts_read[gradient_at..][0..count]);
    // [state][row]: each state's two rows, then the two past the horizon.
    const expected_survivals = [(steps + 1) * rows]f32{ 1, 1, 0.9, 1, 0.45, 0, 0.36, 0 };
    const expected_returns_gradients = [count]f32{ -3.5, -0.95, -2.7, -0.1, 0, 0 };
    var checks: report.Checks = .{};
    for (survivals, expected_survivals, 0..) |found, expected, index| {
        checks.holds(@abs(found - expected) <= 1e-6, "survival {d} ([state][row]): {d}, not {d}\n", .{
            index,
            found,
            expected,
        });
    }
    for (gradients, expected_returns_gradients, 0..) |found, return_gradient, index| {
        const expected: f32 = loss_weight * return_gradient;
        checks.holds(@abs(found - expected) <= 1e-6, "termination gradient {d} ([state][row]): {d}, not {d}\n", .{
            index,
            found,
            expected,
        });
    }
    // The same walk, a return past the horizon every row shares.
    var valued_inputs: zn_mlp.Params = survival_inputs;
    valued_inputs.lat_horizon_value = 32;
    host.upload(.dacts, &dacts);
    host.params = zn_mlp.withSuperMimicReward(valued_inputs, no_bodies, no_root, scales, fall);
    host.run("lat_survival", rows);
    const valued_acts: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const valued_survivals: []const f32 = valued_acts[survival_at..][0 .. (steps + 1) * rows];
    const survivals_unchanged: bool = eql(f32, valued_survivals, &survivals);
    checks.holds(survivals_unchanged, "a return past the horizon changed the survivals\n", .{});
    const valued_dacts: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const valued_gradients: []const f32 = valued_dacts[gradient_at..][0..count];
    const expected_valued_returns_gradients = [count]f32{ -5.1, -0.95, -5.58, -2.9, -1.8, 0 };
    for (valued_gradients, expected_valued_returns_gradients, 0..) |found, return_gradient, index| {
        const expected: f32 = loss_weight * return_gradient;
        checks.holds(@abs(found - expected) <= 1e-5, "valued termination gradient {d} ([state][row]): {d}, not " ++
            "{d}\n", .{ index, found, expected });
    }
    try checks.finish();
}

test "robot_latent_kit: windows cut at their counts - the predictions, the loss's last step and the means, by hand" {
    // Three rows of a world model's window of 4 steps, 2 numbers a state, counted to 4, 2 and 0 steps
    // (`LatentKit.world_counted_at`). Every prediction the value 10 + its index, every target its index:
    //   - THE CUT (`lat_world_cut`): row 0 keeps its four steps' predictions, row 1 its first two, row 2 none - every
    //     other prediction made its target;
    //   - THE LOSS IN ITS OWN UNITS (`stat_world_loss_in_units`, loss weights 1, both numbers of one kind): the counted
    //     predictions each 10 off, so 100 a number. The mean step over every number counts the cut ones at 0: 6 steps
    //     of rows counted of 12, 50; the last step is row 0's alone, 100, as XMimic's `wm8` takes its mean over the
    //     windows that reach it;
    //   - THE MEANS OVER THE COUNTED STEPS (`stat_counted_mean_and_deviation`): a number a step and row, step x 10 +
    //     row, over the six counted (steps 0 to 3 of row 0, 0 and 1 of row 1) - 0, 10, 20, 30, 1 and 11: their mean
    //     12 and sample deviation sqrt(658 / 5), where all twelve would read 16;
    //   - THE CUT BY JUMPS (the skip model's, `SkipModel.Windows.counted_at`): the same kernel over blocks of 2 steps,
    //     2 jumps of the 3 rows counted to 4, 3 and 1 steps. A jump counts when its last step does: row 0 keeps both,
    //     row 1 its first - its third step is counted, the second jump's last is not - and row 2 none.
    const rows: u32 = 3;
    const steps: u32 = 4;
    const numbers: u32 = 2;
    const value_count: u32 = steps * rows * numbers;
    const predictions_at: u32 = 0;
    const targets_at: u32 = value_count;
    const counted_at: u32 = 2 * value_count;
    const weights_at: u32 = counted_at + rows;
    const kinds_at: u32 = weights_at + numbers;
    const per_step_at: u32 = kinds_at + numbers;
    const acts_total: u32 = per_step_at + steps * rows;
    var acts: [acts_total]f32 = @splat(0);
    for (0..value_count) |index| {
        acts[predictions_at + index] = 10 + _f32(index);
        acts[targets_at + index] = _f32(index);
    }
    const counts = [rows]f32{ 4, 2, 0 };
    @memcpy(acts[counted_at..][0..rows], &counts);
    @memset(acts[weights_at..][0..numbers], 1);
    @memset(acts[kinds_at..][0..numbers], 0);
    for (0..steps) |step| {
        for (0..rows) |row| {
            acts[per_step_at + step * rows + row] = _f32(step * 10 + row);
        }
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    const params_total: u32 = 256;
    host.element_count = @max(acts_total, params_total);
    host.upload(.acts, &acts);
    const params_start: [params_total]f32 = @splat(0);
    host.upload(.params, &params_start);
    const steps_per_block: u32 = 1;
    host.params = .{
        .rows = rows,
        .count = numbers,
        .lat_steps = steps,
        .col = steps_per_block,
        .x_off = predictions_at,
        .t_off = targets_at,
        .mask_off = counted_at,
    };
    host.run("lat_world_cut", value_count);
    const acts_read: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    for (0..steps) |step| {
        for (0..rows) |row| {
            const is_counted: bool = _f32(step) < counts[row];
            for (0..numbers) |number| {
                const index: usize = (step * rows + row) * numbers + number;
                const expected: f32 = if (is_counted) 10 + _f32(index) else _f32(index);
                checks.holds(acts_read[predictions_at + index] == expected, "step {d} row {d}: {d}, not {d}\n", .{
                    step,
                    row,
                    acts_read[predictions_at + index],
                    expected,
                });
            }
        }
    }
    // The loss in its own units, its two passes (`kit_mlp.runStatistic`), its numbers from params 0.
    const partials: kit_mlp.StatisticPartials = .{ .at = 64, .floats = 128 };
    const loss_inputs: zn_mlp.Params = .{
        .rows = rows,
        .count = numbers,
        .lat_steps = steps,
        .x_off = predictions_at,
        .t_off = targets_at,
        .u_off = weights_at,
        .z_off = kinds_at,
        .row_mask = @backingInt(zn_mlp.RowMask.counting_column),
        .mask_off = counted_at,
        .stat_off = 0,
    };
    kit_mlp.runStatistic(zn_mlp, &host, "stat_world_loss_in_units", loss_inputs, partials);
    // The mean and deviation over the counted steps, at params 32.
    kit_mlp.runStatistic(zn_mlp, &host, "stat_counted_mean_and_deviation", .{
        .rows = rows,
        .lat_steps = steps,
        .x_off = per_step_at,
        .mask_off = counted_at,
        .stat_off = 32,
    }, partials);
    const params_read: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const mean_step: f32 = params_read[0];
    const last_step: f32 = params_read[1];
    checks.holds(@abs(mean_step - 50) <= 1e-4, "the mean step {d}, not 50\n", .{mean_step});
    checks.holds(@abs(last_step - 100) <= 1e-4, "the last step {d}, not row 0's 100\n", .{last_step});
    const counted_mean: f32 = params_read[32];
    const counted_deviation: f32 = params_read[33];
    const expected_deviation: f32 = @sqrt(658.0 / 5.0);
    checks.holds(@abs(counted_mean - 12) <= 1e-5, "the counted mean {d}, not 12\n", .{counted_mean});
    checks.holds(@abs(counted_deviation - expected_deviation) <= 1e-4, "the counted deviation {d}, not {d}\n", .{
        counted_deviation,
        expected_deviation,
    });
    // THE CUT BY JUMPS: fresh predictions and targets, the counts 4, 3 and 1.
    const steps_per_jump: u32 = 2;
    const jumps: u32 = steps / steps_per_jump;
    const jump_value_count: u32 = jumps * rows * numbers;
    var jump_acts: [acts_total]f32 = @splat(0);
    for (0..jump_value_count) |index| {
        jump_acts[predictions_at + index] = 10 + _f32(index);
        jump_acts[targets_at + index] = _f32(index);
    }
    const jump_counts = [rows]f32{ 4, 3, 1 };
    @memcpy(jump_acts[counted_at..][0..rows], &jump_counts);
    host.upload(.acts, &jump_acts);
    host.params = .{
        .rows = rows,
        .count = numbers,
        .lat_steps = jumps,
        .col = steps_per_jump,
        .x_off = predictions_at,
        .t_off = targets_at,
        .mask_off = counted_at,
    };
    host.run("lat_world_cut", jump_value_count);
    const jumps_read: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const jumps_kept = [rows]u32{ 2, 1, 0 };
    for (0..jumps) |jump| {
        for (0..rows) |row| {
            const is_counted: bool = jump < jumps_kept[row];
            for (0..numbers) |number| {
                const index: usize = (jump * rows + row) * numbers + number;
                const expected: f32 = if (is_counted) 10 + _f32(index) else _f32(index);
                checks.holds(jumps_read[predictions_at + index] == expected, "jump {d} row {d}: {d}, not {d}\n", .{
                    jump,
                    row,
                    jumps_read[predictions_at + index],
                    expected,
                });
            }
        }
    }
    try checks.finish();
}

/// REAL STATES FOR THE REWARD's KERNELS, staged in a CPU twin's activations: the fleet's records after 40 steps of a
/// small action, `rows` x `steps` (row, state) pairs - pair p the record 20 + 3p of character p - each against the
/// reference at its record's frame, both encoded as the fleet encodes them (`track.local`) under an uneven normaliser,
/// the record's root as the ring records it in the roots' block and the reference's in the goals'. After the reward's
/// numbers, `extra` floats of zeros for a block of the caller's own. The activations are the caller's to free
/// (`deinit`).
const RewardStates = struct {
    acts: []f32,
    norm_at: u32,
    states_at: u32,
    goals_at: u32,
    roots_at: u32,
    goal_roots_at: u32,
    reward_at: u32,
    extra_at: u32,
    total: u32,

    fn deinit(staged: RewardStates, gpa: Allocator) void {
        gpa.free(staged.acts);
    }
};

fn stageRewardStates(
    gpa: Allocator,
    setup: *FleetSetup,
    rows: u32,
    steps: u32,
    extra: u32,
) !RewardStates {
    const fleet: *track.Fleet = setup.fleet;
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = fleet.root;
    const f: u32 = setup.features;
    const pairs: u32 = rows * steps;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const actions: []f32 = try gpa.alloc(f32, fleet.options.envs * track.actionSize(m));
    defer gpa.free(actions);
    for (actions, 0..) |*action, i| {
        action.* = 0.02 * _f32(i % 5) - 0.04;
    }
    for (0..40) |_| {
        _ = fleet.step(actions);
    }
    const norm_at: u32 = 0;
    const states_at: u32 = norm_at + 2 * f;
    const goals_at: u32 = states_at + pairs * f;
    const roots_at: u32 = goals_at + pairs * f;
    const goal_roots_at: u32 = roots_at + (steps + 1) * rows * pose_numbers;
    const reward_at: u32 = goal_roots_at + steps * rows * pose_numbers;
    const extra_at: u32 = reward_at + zn_mlp.lat_reward_numbers * pairs;
    const total: u32 = extra_at + extra;
    const acts: []f32 = try gpa.alloc(f32, total);
    errdefer gpa.free(acts);
    @memset(acts, 0);
    for (0..f) |feature| {
        const phase: f32 = _f32(feature);
        acts[norm_at + feature] = 0.05 * @sin(phase);
        acts[norm_at + f + feature] = 0.5 + 0.01 * _f32(feature % 13);
    }
    var sim: track.State = try .init(gpa, m.body_count);
    defer sim.deinit(gpa);
    var reference: track.State = try .init(gpa, m.body_count);
    defer reference.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const raw: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(raw);
    for (0..pairs) |pair_index| {
        const pair: u32 = @intCast(pair_index);
        const row: u32 = pair % rows;
        const state: u32 = pair / rows + 1;
        const index: u64 = 20 + 3 * @as(u64, pair);
        fleet.stateAt(pair, index, &data, &sim);
        const frame: u32 = fleet.replay.frameAt(pair, index);
        fleet.referenceStateInto(&setup.clip, frame, &data, &reference);
        const encoded = [_]struct { state: *const track.State, at: u32 }{
            .{ .state = &sim, .at = states_at + pair * f },
            .{ .state = &reference, .at = goals_at + pair * f },
        };
        for (encoded) |one| {
            track.local(one.state.*, root, raw);
            for (raw, 0..) |value, feature| {
                const mean: f32 = acts[norm_at + feature];
                const spread: f32 = acts[norm_at + f + feature];
                acts[one.at + feature] = (value - mean) / spread;
            }
        }
        const sim_root: rbt.Pose = .{ .pos = sim.positions[root], .rot = sim.rotations[root] };
        const reference_root: rbt.Pose = .{ .pos = reference.positions[root], .rot = reference.rotations[root] };
        const block_floats: u32 = rows * pose_numbers;
        const root_at: u32 = roots_at + state * block_floats + row * pose_numbers;
        const goal_root_at: u32 = goal_roots_at + (state - 1) * block_floats + row * pose_numbers;
        const sim_root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = sim_root.numbers();
        const reference_root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = reference_root.numbers();
        @memcpy(acts[root_at..][0..pose_numbers], &sim_root_numbers);
        @memcpy(acts[goal_root_at..][0..pose_numbers], &reference_root_numbers);
    }
    const staged: RewardStates = .{
        .acts = acts,
        .norm_at = norm_at,
        .states_at = states_at,
        .goals_at = goals_at,
        .roots_at = roots_at,
        .goal_roots_at = goal_roots_at,
        .reward_at = reward_at,
        .extra_at = extra_at,
        .total = total,
    };
    return staged;
}

test "robot_latent_kit: the reward's gradient in imagination - every feature and the root's pose, by differences" {
    // THE REWARD's GRADIENT (`zn_mlp.lat_super_mimic_reward_bwd`): the gradient of SuperMimic's total through the
    // bodies posed from a state's features and its imagined root. Real states - four of the fleet's records, each
    // against the reference at its frame, encoded as the fleet encodes them under an uneven normaliser - and each of
    // their numbers moved by plus and minus h on the CPU twin: every feature, in the normaliser's units, and the root's
    // pose - its place along each world axis, its rotation turned in its own frame about each of its axes. The total's
    // central difference over 2h (`lat_super_mimic_reward`, run on the moved numbers), times each state's discount,
    // must be the gradient, to the differences' own error; the pose's height has none - the root's height is its height
    // feature's. The discount a decision is 0.5, so the second state's gradient is half the first's.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = setup.fleet.root;
    const f: u32 = setup.features;
    const rows: u32 = 2;
    const steps: u32 = 2;
    const pairs: u32 = rows * steps;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const gradient_numbers: u32 = zn_mlp.lat_root_gradient_numbers;
    const scales: track.SuperMimicScales = .{};
    const discount_a_decision: f32 = 0.5;
    const staged: RewardStates = try stageRewardStates(gpa, &setup, rows, steps, 0);
    defer staged.deinit(gpa);
    const acts: []f32 = staged.acts;
    const norm_at: u32 = staged.norm_at;
    const states_at: u32 = staged.states_at;
    const goals_at: u32 = staged.goals_at;
    const roots_at: u32 = staged.roots_at;
    const goal_roots_at: u32 = staged.goal_roots_at;
    const reward_at: u32 = staged.reward_at;
    const total: u32 = staged.total;
    // The gradient, once: the features' into a block of zeros, the pose's after it.
    const features_gradient_at: u32 = 0;
    const pose_gradient_at: u32 = features_gradient_at + pairs * f;
    const dacts_total: u32 = pose_gradient_at + pairs * gradient_numbers;
    const dacts: []f32 = try gpa.alloc(f32, dacts_total);
    defer gpa.free(dacts);
    @memset(dacts, 0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(total, dacts_total);
    host.upload(.acts, acts);
    host.upload(.dacts, dacts);
    const base: zn_mlp.Params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .norm_off = norm_at,
        .x_off = states_at,
        .t_off = goals_at,
        .y_off = reward_at,
        .dx_off = features_gradient_at,
        .dy_off = pose_gradient_at,
        .lat_roots_off = roots_at,
        .lat_goal_roots_off = goal_roots_at,
        .loss_weight = 1.0,
        .gamma = discount_a_decision,
    };
    const fall: rbt.SoftFall = .of(scales, setup.fleet.metres_scale, setup.fleet.root_up);
    host.params = zn_mlp.withSuperMimicReward(base, @intCast(m.body_count), @intCast(root), scales, fall);
    host.run("lat_super_mimic_reward_bwd", pairs);
    const gradients_read: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const gradients: []f32 = try gpa.dupe(f32, gradients_read[0..dacts_total]);
    defer gpa.free(gradients);
    // The totals of every pair, with `moved` in the activations in place of `acts`.
    const moved: []f32 = try gpa.dupe(f32, acts);
    defer gpa.free(moved);
    const totals_plus: []f32 = try gpa.alloc(f32, pairs);
    defer gpa.free(totals_plus);
    const totals_minus: []f32 = try gpa.alloc(f32, pairs);
    defer gpa.free(totals_minus);
    const total_block: u32 = reward_at + @backingInt(zn_mlp.LatRewardNumber.total) * pairs;
    const h: f32 = 1.0e-3;
    var checks: report.Checks = .{};
    // Every feature of every pair at once: the pairs' states are apart, so each total moves with its own alone.
    for (0..f) |feature| {
        for ([_]f32{ h, -h }, [_][]f32{ totals_plus, totals_minus }) |offset, totals| {
            @memcpy(moved, acts);
            for (0..pairs) |pair| {
                moved[states_at + pair * f + feature] += offset;
            }
            host.upload(.acts, moved);
            host.run("lat_super_mimic_reward", pairs);
            const rewarded: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
            @memcpy(totals, rewarded[total_block..][0..pairs]);
        }
        for (0..pairs) |pair| {
            const discount: f32 = if (pair < rows) 1.0 else discount_a_decision;
            const difference: f32 = discount * (totals_plus[pair] - totals_minus[pair]) / (2.0 * h);
            const analytic: f32 = gradients[features_gradient_at + pair * f + feature];
            const gap: f32 = @abs(analytic - difference);
            checks.holds(gap <= 2.0e-3 + 2.0e-2 * @abs(difference), "pair {d} feature {d}: {d} analytic, {d} by " ++
                "differences\n", .{ pair, feature, analytic, difference });
        }
    }
    // The root's pose: its place along each world axis, its rotation turned in its own frame about each of its axes.
    const units = [3]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1) };
    for (0..2) |part| {
        for (units, 0..) |unit, axis_index| {
            for ([_]f32{ h, -h }, [_][]f32{ totals_plus, totals_minus }) |offset, totals| {
                @memcpy(moved, acts);
                for (0..pairs) |pair_index| {
                    const pair: u32 = @intCast(pair_index);
                    const state: u32 = pair / rows + 1;
                    const root_at: u32 = roots_at + (state * rows + pair % rows) * pose_numbers;
                    var numbers: [zn_mlp.lat_root_pose_numbers]f32 = undefined;
                    @memcpy(&numbers, moved[root_at..][0..pose_numbers]);
                    var pose: rbt.Pose = .fromNumbers(numbers);
                    if (part == 0) {
                        pose.pos += unit * splat(offset);
                    } else {
                        pose.rot = zm.qmul(pose.rot, zm.quatFromAxisAngle(unit, offset));
                    }
                    const moved_numbers: [zn_mlp.lat_root_pose_numbers]f32 = pose.numbers();
                    @memcpy(moved[root_at..][0..pose_numbers], &moved_numbers);
                }
                host.upload(.acts, moved);
                host.run("lat_super_mimic_reward", pairs);
                const rewarded: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
                @memcpy(totals, rewarded[total_block..][0..pairs]);
            }
            for (0..pairs) |pair| {
                const discount: f32 = if (pair < rows) 1.0 else discount_a_decision;
                const difference: f32 = discount * (totals_plus[pair] - totals_minus[pair]) / (2.0 * h);
                const at: u32 = pose_gradient_at + _u32(pair) * gradient_numbers;
                const analytic: f32 = gradients[at + 3 * _u32(part) + _u32(axis_index)];
                const gap: f32 = @abs(analytic - difference);
                checks.holds(gap <= 2.0e-3 + 2.0e-2 * @abs(difference), "pair {d}, the root's {s} along axis {d}: " ++
                    "{d} analytic, {d} by differences\n", .{
                    pair,
                    if (part == 0) "place" else "turn",
                    axis_index,
                    analytic,
                    difference,
                });
            }
        }
    }
    try checks.finish();
}

test "robot_latent_kit: a row inside a return takes the bounded distance's gradient, the others the reward's bits" {
    // THE WAY BACK UNDER THE DISTANCE (`zn_mlp.lat_super_mimic_reward_bwd`, `latBoundedDistanceBackward`): four of the
    // fleet's records as the reward's gradient test stages them, two rows of two states, the reward's gradient taken
    // once without flags and once with the second row flagged inside a return. The first row's gradient is the
    // reward's to the bit; the second row's root pose takes none, and its features take the bounded distance's,
    // w 2 d / ((rows f) sqrt(1 + |d|^2 / s^2)) - checked against the formula, and the formula against central
    // differences of the cost it is the gradient of, w 2 s^2 (sqrt(1 + |d|^2 / s^2) - 1) / (rows f).
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = setup.fleet.root;
    const f: u32 = setup.features;
    const rows: u32 = 2;
    const steps: u32 = 2;
    const pairs: u32 = rows * steps;
    const gradient_numbers: u32 = zn_mlp.lat_root_gradient_numbers;
    const scales: track.SuperMimicScales = .{};
    // The rows' flags after the staged numbers: the second row inside a return.
    const staged: RewardStates = try stageRewardStates(gpa, &setup, rows, steps, rows);
    defer staged.deinit(gpa);
    const acts: []f32 = staged.acts;
    const flags_at: u32 = staged.extra_at;
    acts[flags_at] = 0;
    acts[flags_at + 1] = 1;
    const features_gradient_at: u32 = 0;
    const pose_gradient_at: u32 = features_gradient_at + pairs * f;
    const dacts_total: u32 = pose_gradient_at + pairs * gradient_numbers;
    const zeros: []f32 = try gpa.alloc(f32, dacts_total);
    defer gpa.free(zeros);
    @memset(zeros, 0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(staged.total, dacts_total);
    host.upload(.acts, acts);
    const base: zn_mlp.Params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .norm_off = staged.norm_at,
        .x_off = staged.states_at,
        .t_off = staged.goals_at,
        .y_off = staged.reward_at,
        .dx_off = features_gradient_at,
        .dy_off = pose_gradient_at,
        .lat_roots_off = staged.roots_at,
        .lat_goal_roots_off = staged.goal_roots_at,
        .loss_weight = 1.0,
        .gamma = 0.5,
    };
    const fall: rbt.SoftFall = .of(scales, setup.fleet.metres_scale, setup.fleet.root_up);
    const body_count: u32 = @intCast(m.body_count);
    const root_body: u32 = @intCast(root);
    const rewarded: zn_mlp.Params = zn_mlp.withSuperMimicReward(base, body_count, root_body, scales, fall);
    // The reward's gradient over every row.
    host.upload(.dacts, zeros);
    host.params = rewarded;
    host.run("lat_super_mimic_reward_bwd", pairs);
    const every_row_read: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const every_row: []f32 = try gpa.dupe(f32, every_row_read[0..dacts_total]);
    defer gpa.free(every_row);
    // And with the second row inside a return, under the bounded distance - its scale half the smaller of the row's
    // two distances, so that both states are in the cost's linear part, where the bound is what is tested.
    var smallest_distance: f32 = inf(f32);
    for (0..steps) |step| {
        const pair: u32 = _u32(step) * rows + 1;
        const states: []const f32 = acts[staged.states_at + pair * f ..][0..f];
        const goals: []const f32 = acts[staged.goals_at + pair * f ..][0..f];
        var square_sum: f32 = 0;
        for (states, goals) |state_number, goal_number| {
            square_sum += (state_number - goal_number) * (state_number - goal_number);
        }
        smallest_distance = @min(smallest_distance, @sqrt(square_sum));
    }
    try expect(smallest_distance > 0);
    const weight: f32 = 0.5;
    const scale: f32 = 0.5 * smallest_distance;
    host.upload(.dacts, zeros);
    host.params = rewarded;
    host.params.lat_distance_rows_off = flags_at;
    host.params.lat_distance_weight = weight;
    host.params.lat_distance_scale = scale;
    host.run("lat_super_mimic_reward_bwd", pairs);
    const flagged_read: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const flagged: []const f32 = flagged_read[0..dacts_total];
    var checks: report.Checks = .{};
    const value_count: f32 = _f32(rows * f);
    for (0..pairs) |pair_index| {
        const pair: u32 = @intCast(pair_index);
        const features_at: u32 = pair * f;
        const pose_at: u32 = pose_gradient_at + pair * gradient_numbers;
        const is_inside_return: bool = pair % rows == 1;
        if (!is_inside_return) {
            // THE REWARD's ROWS, untouched: the same bits.
            const same_features: bool = eql(f32, every_row[features_at..][0..f], flagged[features_at..][0..f]);
            const pose_before: []const f32 = every_row[pose_at..][0..gradient_numbers];
            const same_pose: bool = eql(f32, pose_before, flagged[pose_at..][0..gradient_numbers]);
            checks.holds(same_features and same_pose, "pair {d}: the reward's gradient changed\n", .{pair});
            continue;
        }
        // THE ROW INSIDE A RETURN: no pose gradient, and the formula's features.
        for (flagged[pose_at..][0..gradient_numbers]) |pose_gradient| {
            checks.holds(pose_gradient == 0, "pair {d}: a pose gradient of {d}\n", .{ pair, pose_gradient });
        }
        const states: []const f32 = acts[staged.states_at + features_at ..][0..f];
        const goals: []const f32 = acts[staged.goals_at + features_at ..][0..f];
        var square_sum: f32 = 0;
        for (states, goals) |state_number, goal_number| {
            square_sum += (state_number - goal_number) * (state_number - goal_number);
        }
        const growth: f32 = @sqrt(1.0 + square_sum / (scale * scale));
        for (states, goals, 0..) |state_number, goal_number, feature| {
            const expected: f32 = weight * 2.0 * (state_number - goal_number) / (value_count * growth);
            const analytic: f32 = flagged[features_at + feature];
            const gap: f32 = @abs(analytic - expected);
            checks.holds(gap <= 1.0e-6 * @abs(expected) + 1.0e-12, "pair {d} feature {d}: {d}, the formula's {d}\n", .{
                pair,
                feature,
                analytic,
                expected,
            });
        }
        // The formula is the cost's gradient: central differences of the cost, in f64, feature by feature.
        const h: f64 = 1.0e-4;
        for (0..f) |feature| {
            var costs: [2]f64 = undefined;
            for ([2]f64{ h, -h }, &costs) |offset, *cost| {
                var moved_square_sum: f64 = 0;
                for (states, goals, 0..) |state_number, goal_number, other| {
                    const moved_offset: f64 = if (other == feature) offset else 0;
                    const difference: f64 = @as(f64, state_number) - @as(f64, goal_number) + moved_offset;
                    moved_square_sum += difference * difference;
                }
                const scale_square: f64 = @as(f64, scale) * @as(f64, scale);
                const growth_moved: f64 = @sqrt(1.0 + moved_square_sum / scale_square);
                cost.* = @as(f64, weight) * 2.0 * scale_square * (growth_moved - 1.0) / @as(f64, value_count);
            }
            const by_differences: f64 = (costs[0] - costs[1]) / (2.0 * h);
            const analytic: f64 = flagged[features_at + feature];
            const gap: f64 = @abs(analytic - by_differences);
            checks.holds(gap <= 1.0e-5 * @abs(by_differences) + 1.0e-9, "pair {d} feature {d}: {d}, by differences " ++
                "{d}\n", .{ pair, feature, analytic, by_differences });
        }
    }
    try checks.finish();
}

test "robot_latent_kit: the action rate's pairs weigh each state's survival - a row inside a return's are whole" {
    // `lat_act_bwd` alone, its rate's two pairs and nothing else: two rows of one action, both rows' next states at a
    // survival of 0.25 and the states after them at 0.5, the second row flagged inside a return. The first row's pulls
    // are weighed by its survivals, the second's charged whole.
    const gpa: Allocator = testing_allocator;
    const rows: u32 = 2;
    // acts: raw, the actions before and after, the survival block's two states, the flags.
    const raw_at: u32 = 0;
    const before_at: u32 = raw_at + rows;
    const after_at: u32 = before_at + rows;
    const survival_at: u32 = after_at + rows;
    const flags_at: u32 = survival_at + 2 * rows;
    const acts_total: u32 = flags_at + rows;
    const acts = [_]f32{ 0.4, 0.4, 0.1, 0.1, 1.0, 1.0, 0.25, 0.25, 0.5, 0.5, 0, 1 };
    try expectEqual(@as(usize, acts_total), acts.len);
    // dacts: the action's gradient from the world model (zero), then the raw output's gradient.
    const action_gradient_at: u32 = 0;
    const raw_gradient_at: u32 = action_gradient_at + rows;
    const dacts_total: u32 = raw_gradient_at + rows;
    const zeros: []f32 = try gpa.alloc(f32, dacts_total);
    defer gpa.free(zeros);
    @memset(zeros, 0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(acts_total, dacts_total);
    host.upload(.acts, &acts);
    host.upload(.dacts, zeros);
    const previous_weight: f32 = 2.0;
    const next_weight: f32 = 3.0;
    host.params = .{
        .rows = rows,
        .count = 1,
        .stride = 1,
        .dx_off = action_gradient_at,
        .x_off = raw_at,
        .dy_off = raw_gradient_at,
        .lat_scale = 1,
        .lat_prev = before_at,
        .lat_next = after_at,
        .lat_filter = 1,
        .lat_stiffness_filter = 1,
        .lat_rate_previous = previous_weight,
        .lat_rate_next = next_weight,
        .lat_rate_survival_off = survival_at,
        .lat_distance_rows_off = flags_at,
    };
    host.run("lat_act_bwd", rows);
    const gradients: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    // raw 0.4, before 0.1, after 1.0: the pulls 0.3 and -0.6.
    const weighed: f32 = previous_weight * 0.25 * 0.3 + next_weight * 0.5 * -0.6;
    const whole: f32 = previous_weight * 0.3 + next_weight * -0.6;
    try expectApproxEqAbs(weighed, gradients[raw_gradient_at], 1.0e-6);
    try expectApproxEqAbs(whole, gradients[raw_gradient_at + 1], 1.0e-6);
}

test "robot_latent_kit: the joint limits' gradient in imagination - every feature and the root's pose, by differences" {
    // THE JOINT LIMITS' GRADIENT (`zn_mlp.lat_super_mimic_reward_bwd`, the limits charged and the tracking's weights 0,
    // so that the limits' alone remains): the gradient of -2 x the joints' excess through the bodies posed from a
    // state's features - each ball's rotation read off its body's two axes and its parent's - against central
    // differences of the excess the forward writes (`LatRewardNumber.joint_limit`), times -2 and each state's discount.
    // Real states, every ball's box narrowed to its middle so that every ball is past it. The excess is piecewise
    // linear in the balls' rotation vectors: where a move of h crosses a component's middle, the two one-sided
    // differences part, and the feature is not checked there; the rest must agree to the differences' own error, and
    // nearly all are checked. The root's pose has no part in a joint's turn: its gradient, place and turn, is 0.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = setup.fleet.root;
    const f: u32 = setup.features;
    const rows: u32 = 2;
    const steps: u32 = 2;
    const pairs: u32 = rows * steps;
    const gradient_numbers: u32 = zn_mlp.lat_root_gradient_numbers;
    const scales: track.SuperMimicScales = .{ .body_weight = 0, .root_weight = 0 };
    const discount_a_decision: f32 = 0.5;
    const limit_floats: u32 = m.body_count * zn_mlp.lat_limit_numbers;
    const staged: RewardStates = try stageRewardStates(gpa, &setup, rows, steps, limit_floats);
    defer staged.deinit(gpa);
    const acts: []f32 = staged.acts;
    // The limits table: the fleet's boxes, each narrowed to its middle.
    const narrowed: []?rbt.RotationBox = try gpa.dupe(?rbt.RotationBox, setup.fleet.rotation_boxes);
    defer gpa.free(narrowed);
    for (narrowed) |*maybe_box| {
        if (maybe_box.*) |*box| {
            const middle: Vec = (box.low + box.high) * splat(0.5);
            box.low = middle;
            box.high = middle;
        }
    }
    const limits: rbt.ModelBallLimits = .{ .m = m, .boxes = narrowed };
    for (0..m.body_count) |body| {
        if (limits.boxed(body)) {
            const parent: u32 = @intCast(limits.parent(body));
            const rest: Quat = limits.rest(body);
            const row_numbers: [zn_mlp.lat_limit_numbers]f32 = zn_mlp.latLimitRow(parent, rest, limits.box(body));
            const row_at: usize = staged.extra_at + body * zn_mlp.lat_limit_numbers;
            @memcpy(acts[row_at..][0..zn_mlp.lat_limit_numbers], &row_numbers);
        }
    }
    // The gradient, once: the features' into a block of zeros, the pose's after it.
    const features_gradient_at: u32 = 0;
    const pose_gradient_at: u32 = features_gradient_at + pairs * f;
    const dacts_total: u32 = pose_gradient_at + pairs * gradient_numbers;
    const dacts: []f32 = try gpa.alloc(f32, dacts_total);
    defer gpa.free(dacts);
    @memset(dacts, 0);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(staged.total, dacts_total);
    host.upload(.acts, acts);
    host.upload(.dacts, dacts);
    const base: zn_mlp.Params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .norm_off = staged.norm_at,
        .x_off = staged.states_at,
        .t_off = staged.goals_at,
        .y_off = staged.reward_at,
        .dx_off = features_gradient_at,
        .dy_off = pose_gradient_at,
        .lat_roots_off = staged.roots_at,
        .lat_goal_roots_off = staged.goal_roots_at,
        .loss_weight = 1.0,
        .gamma = discount_a_decision,
    };
    const fall: rbt.SoftFall = .of(scales, setup.fleet.metres_scale, setup.fleet.root_up);
    const with_reward: zn_mlp.Params =
        zn_mlp.withSuperMimicReward(base, @intCast(m.body_count), @intCast(root), scales, fall);
    host.params = zn_mlp.withSuperMimicLimits(with_reward, staged.extra_at);
    host.run("lat_super_mimic_reward_bwd", pairs);
    const gradients_read: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const gradients: []f32 = try gpa.dupe(f32, gradients_read[0..dacts_total]);
    defer gpa.free(gradients);
    // The excess of every pair, as it stands and with `moved` in the activations in place of `acts`.
    const limit_block: u32 = staged.reward_at + @backingInt(zn_mlp.LatRewardNumber.joint_limit) * pairs;
    host.run("lat_super_mimic_reward", pairs);
    const standing_read: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const standing: []f32 = try gpa.dupe(f32, standing_read[limit_block..][0..pairs]);
    defer gpa.free(standing);
    const moved: []f32 = try gpa.dupe(f32, acts);
    defer gpa.free(moved);
    const excess_plus: []f32 = try gpa.alloc(f32, pairs);
    defer gpa.free(excess_plus);
    const excess_minus: []f32 = try gpa.alloc(f32, pairs);
    defer gpa.free(excess_minus);
    const h: f32 = 1.0e-3;
    var checks: report.Checks = .{};
    var checked: usize = 0;
    var at_a_crease: usize = 0;
    var largest: f32 = 0;
    for (0..f) |feature| {
        for ([_]f32{ h, -h }, [_][]f32{ excess_plus, excess_minus }) |offset, excess| {
            @memcpy(moved, acts);
            for (0..pairs) |pair| {
                moved[staged.states_at + pair * f + feature] += offset;
            }
            host.upload(.acts, moved);
            host.run("lat_super_mimic_reward", pairs);
            const rewarded: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
            @memcpy(excess, rewarded[limit_block..][0..pairs]);
        }
        for (0..pairs) |pair| {
            const discount: f32 = if (pair < rows) 1.0 else discount_a_decision;
            const weight: f32 = discount * scales.joint_limit_weight;
            const ahead: f32 = weight * (excess_plus[pair] - standing[pair]) / h;
            const behind: f32 = weight * (standing[pair] - excess_minus[pair]) / h;
            const difference: f32 = weight * (excess_plus[pair] - excess_minus[pair]) / (2.0 * h);
            const analytic: f32 = gradients[features_gradient_at + pair * f + feature];
            largest = @max(largest, @abs(analytic));
            const creased: bool = @abs(ahead - behind) > 1.0e-2 + 2.0e-2 * @abs(difference);
            if (creased) {
                at_a_crease += 1;
                continue;
            }
            checked += 1;
            const gap: f32 = @abs(analytic - difference);
            checks.holds(gap <= 2.0e-3 + 2.0e-2 * @abs(difference), "pair {d} feature {d}: {d} analytic, {d} by " ++
                "differences\n", .{ pair, feature, analytic, difference });
        }
    }
    // The root's pose: nothing.
    for (0..pairs) |pair| {
        const pose_at: usize = pose_gradient_at + pair * gradient_numbers;
        const pose_gradient: []const f32 = gradients[pose_at..][0..gradient_numbers];
        var pose_size: f32 = 0;
        for (pose_gradient) |number| {
            pose_size = @max(pose_size, @abs(number));
        }
        checks.holds(pose_size <= 1.0e-4, "pair {d}: the root's pose takes {d} of the joints' gradient\n", .{
            pair,
            pose_size,
        });
    }
    checks.holds(largest > 0.1, "the joints' gradient is {d} at most\n", .{largest});
    checks.holds(at_a_crease * 50 < checked, "{d} features at a crease, {d} checked\n", .{ at_a_crease, checked });
    report.print("  the joint limits' gradient: {d} features checked, {d} at a crease; the largest {d:.4}\n", .{
        checked,
        at_a_crease,
        largest,
    });
    try checks.finish();
}

/// The critic's view of a state as a test keeps it (`rbt.superMimicCriticErrors`'s sink): its numbers in a slice.
const CriticViewNumbers = struct {
    numbers: []f32,

    pub fn put(view: CriticViewNumbers, index: usize, value: f32) void {
        view.numbers[index] = value;
    }
};

/// A record's features, as the fleet encodes them (`track.local`), written under the normaliser at acts `norm_at` -
/// (raw - mean) / spread - into acts from `at`.
fn writeEncodedFeatures(
    acts: []f32,
    norm_at: u32,
    state: track.State,
    root: usize,
    raw: []f32,
    at: u32,
) void {
    const f: usize = raw.len;
    track.local(state, root, raw);
    for (raw, 0..) |value, feature| {
        const mean: f32 = acts[norm_at + feature];
        const spread: f32 = acts[norm_at + f + feature];
        acts[at + feature] = (value - mean) / spread;
    }
}

/// A record's root pose (`rbt.Pose.numbers`) into acts from `at`.
fn writeRootPose(acts: []f32, state: track.State, root: usize, at: u32) void {
    const pose: rbt.Pose = .{ .pos = state.positions[root], .rot = state.rotations[root] };
    const numbers: [zn_mlp.lat_root_pose_numbers]f32 = pose.numbers();
    @memcpy(acts[at..][0..numbers.len], &numbers);
}

test "robot_latent_kit: the critic's inputs along a rollout - each state's features, goal and view from its blocks" {
    // THE CRITIC's INPUTS (`zn_mlp.lat_critic_inputs`) along a rollout of 2 decisions for 2 rows: three states a row,
    // each one of the fleet's records encoded as the fleet encodes them under an uneven normaliser - the start in its
    // wide row (a row every 7 floats past its features), the two imagined ones in their blocks, each hung from its own
    // root - and other records as the references at decisions 0 to 3: decision 0's in the start's own block and root,
    // 1 and 2 in the goal blocks and the goal roots, 3, past the horizon, in its own block. Each state's input against
    //   - its features, and its goal - the reference a decision on - copied exactly from where they lie;
    //   - the critic's view of its tracking as the host computes it from the records' own bodies
    //     (`rbt.superMimicCriticErrors` over `track.bodiesOf`): the kernel reading the same bodies back out of the
    //     features and the roots, to rounding.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = fleet.root;
    const f: u32 = setup.features;
    const bodies: u32 = @intCast(m.body_count);
    const rows: u32 = 2;
    const steps: u32 = 2;
    const states: u32 = steps + 1;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const width: u32 = zn_mlp.latCriticWidth(f, bodies);
    const view_numbers: usize = rbt.superMimicCriticErrorCount(bodies);
    const stride: u32 = f + 7;
    const actions: []f32 = try arena.alloc(f32, fleet.options.envs * track.actionSize(m));
    for (actions, 0..) |*action, i| {
        action.* = 0.02 * _f32(i % 5) - 0.04;
    }
    for (0..40) |_| {
        _ = fleet.step(actions);
    }
    // The activations: the normaliser, the start's wide rows, the imagined states, the goals, the start's reference
    // and its root, the reference past the horizon, the states' roots, the goals' roots, and the inputs written.
    const norm_at: u32 = 0;
    const start_rows_at: u32 = norm_at + 2 * f;
    const imagined_at: u32 = start_rows_at + rows * stride;
    const goals_at: u32 = imagined_at + steps * rows * f;
    const start_reference_at: u32 = goals_at + steps * rows * f;
    const start_root_at: u32 = start_reference_at + rows * f;
    const last_goal_at: u32 = start_root_at + rows * pose_numbers;
    const roots_at: u32 = last_goal_at + rows * f;
    const goal_roots_at: u32 = roots_at + states * rows * pose_numbers;
    const inputs_at: u32 = goal_roots_at + steps * rows * pose_numbers;
    const total: u32 = inputs_at + states * rows * width;
    const acts: []f32 = try arena.alloc(f32, total);
    @memset(acts, 0);
    for (0..f) |feature| {
        const phase: f32 = _f32(feature);
        acts[norm_at + feature] = 0.05 * @sin(phase);
        acts[norm_at + f + feature] = 0.5 + 0.01 * _f32(feature % 13);
    }
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const raw: []f32 = try arena.alloc(f32, f);
    // Each row's states from character 0, its references at decisions 0 .. steps + 1 from character 1.
    const sim_states: []track.State = try arena.alloc(track.State, states * rows);
    const references: []track.State = try arena.alloc(track.State, (states + 1) * rows);
    for (0..rows) |row_index| {
        const row: u32 = @intCast(row_index);
        for (0..states) |state_index| {
            const state: u32 = @intCast(state_index);
            const sim: *track.State = &sim_states[state * rows + row];
            sim.* = try track.State.init(arena, m.body_count);
            fleet.stateAt(0, 20 + 3 * @as(u64, state) + row, &data, sim);
            const features_at: u32 = if (state == 0)
                start_rows_at + row * stride
            else
                imagined_at + ((state - 1) * rows + row) * f;
            writeEncodedFeatures(acts, norm_at, sim.*, root, raw, features_at);
            writeRootPose(acts, sim.*, root, roots_at + (state * rows + row) * pose_numbers);
        }
        for (0..states + 1) |decision_index| {
            const decision: u32 = @intCast(decision_index);
            const reference: *track.State = &references[decision * rows + row];
            reference.* = try track.State.init(arena, m.body_count);
            fleet.stateAt(1, 24 + 2 * @as(u64, decision) + row, &data, reference);
            if (decision == 0) {
                writeEncodedFeatures(acts, norm_at, reference.*, root, raw, start_reference_at + row * f);
                writeRootPose(acts, reference.*, root, start_root_at + row * pose_numbers);
            } else if (decision <= steps) {
                const goal_at: u32 = goals_at + ((decision - 1) * rows + row) * f;
                const goal_root_at: u32 = goal_roots_at + ((decision - 1) * rows + row) * pose_numbers;
                writeEncodedFeatures(acts, norm_at, reference.*, root, raw, goal_at);
                writeRootPose(acts, reference.*, root, goal_root_at);
            } else {
                writeEncodedFeatures(acts, norm_at, reference.*, root, raw, last_goal_at + row * f);
            }
        }
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = total;
    host.upload(.acts, acts);
    host.params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .lat_bodies = bodies,
        .lat_reward_root = @intCast(root),
        .norm_off = norm_at,
        .x_off = start_rows_at,
        .stride = stride,
        .z_off = imagined_at,
        .goals_off = goals_at,
        .y_off = inputs_at,
        .lat_roots_off = roots_at,
        .lat_goal_roots_off = goal_roots_at,
        .lat_critic_start_reference_off = start_reference_at,
        .lat_critic_start_root_off = start_root_at,
        .lat_critic_last_goal_off = last_goal_at,
    };
    host.run("lat_critic_inputs", states * rows);
    const written: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    var checks: report.Checks = .{};
    const expected_view: []f32 = try arena.alloc(f32, view_numbers);
    for (0..states) |state_index| {
        const state: u32 = @intCast(state_index);
        for (0..rows) |row_index| {
            const row: u32 = @intCast(row_index);
            const input: []const f32 = written[inputs_at + (state * rows + row) * width ..][0..width];
            // The features and the goal, exactly where they lie.
            const features_at: u32 = if (state == 0)
                start_rows_at + row * stride
            else
                imagined_at + ((state - 1) * rows + row) * f;
            const goal_at: u32 = if (state == steps) last_goal_at + row * f else goals_at + (state * rows + row) * f;
            const same_features: bool = eql(f32, input[0..f], acts[features_at..][0..f]);
            const same_goal: bool = eql(f32, input[f .. 2 * f], acts[goal_at..][0..f]);
            checks.holds(same_features, "state {d} row {d}: its features not its own\n", .{ state, row });
            checks.holds(same_goal, "state {d} row {d}: its goal not the reference a decision on\n", .{ state, row });
            // The view, as the host computes it from the records' bodies.
            const sim: track.State = sim_states[state * rows + row];
            const reference: track.State = references[state * rows + row];
            const sink: CriticViewNumbers = .{ .numbers = expected_view };
            rbt.superMimicCriticErrors(
                rbt.BodySlices,
                CriticViewNumbers,
                track.bodiesOf(sim),
                track.bodiesOf(reference),
                root,
                sink,
            );
            var worst: f32 = 0;
            for (input[2 * f ..], expected_view) |found, expected| {
                worst = @max(worst, @abs(found - expected));
            }
            checks.holds(worst < 2e-5, "state {d} row {d}: its view {e} from the host's\n", .{ state, row, worst });
        }
    }
    try checks.finish();
}

/// A column's mean and population variance over `values`, in f64 - the reference a running normaliser is held to.
fn columnMomentsForTest(values: []const f64) [2]f64 {
    var sum: f64 = 0;
    for (values) |value| {
        sum += value;
    }
    const count: f64 = _f64(values.len);
    const mean: f64 = sum / count;
    var square_sum: f64 = 0;
    for (values) |value| {
        const deviation: f64 = value - mean;
        square_sum += deviation * deviation;
    }
    return .{ mean, square_sum / count };
}

test "robot_latent_kit: the critic's running normaliser - pooled batch by batch, read at its epsilon, stopped" {
    // THE REWARD CRITIC's NORMALISER (`zn_mlp.lat_critic_moments`) on the CPU twin: rows of 5 inputs - four columns on
    // scales from 1 to 16 and one that never moves - folded in two batches, 7 rows then 4, from XMimic's start (no
    // count, a mean of 0, a variance of 1). After each, every column's count, mean and variance are those of all the
    // rows so far, computed in f64 at once; the affine its first layer reads is (mean, 1 / sqrt(var + eps^2)), the
    // column that never moves read at a spread of eps, 1e-2. Past the limit - 10 rows - a third batch leaves the
    // moments as they were; a fold of no rows writes the affine from the moments alone.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const width: u32 = 5;
    const batch_rows = [3]u32{ 7, 4, 3 };
    const most_rows: u32 = 7;
    const epsilon: f32 = 1.0e-2;
    const limit: f32 = 10;
    // The params: the moments [count | mean | variance], then the affine [shift | scale]. The acts: one batch's rows.
    const moments_at: u32 = 0;
    const affine_at: u32 = moments_at + 3 * width;
    const params_floats: u32 = affine_at + 2 * width;
    const params: []f32 = try arena.alloc(f32, params_floats);
    @memset(params, 0);
    @memset(params[moments_at + 2 * width ..][0..width], 1);
    const acts: []f32 = try arena.alloc(f32, most_rows * width);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(params_floats, most_rows * width);
    host.upload(.params, params);
    var all_values: [width][]f64 = undefined;
    for (&all_values) |*column_values| {
        column_values.* = try arena.alloc(f64, batch_rows[0] + batch_rows[1]);
    }
    var rows_so_far: u32 = 0;
    var checks: report.Checks = .{};
    for (batch_rows, 0..) |rows, batch_index| {
        for (0..rows) |row| {
            for (0..width) |column| {
                const row_number: f32 = _f32(rows_so_far + _u32(row));
                const scale: f32 = _f32((column + 1) * (column + 1));
                const value: f32 = if (column == width - 1)
                    3.0
                else
                    scale * @sin(0.7 * row_number + 1.3 * _f32(column)) + 0.5 * _f32(column);
                acts[row * width + column] = value;
                const is_folded: bool = batch_index < 2;
                if (is_folded) {
                    all_values[column][rows_so_far + row] = value;
                }
            }
        }
        host.upload(.acts, acts);
        host.params = .{
            .rows = rows,
            .in_dim = width,
            .x_off = 0,
            .y_off = moments_at,
            .z_off = affine_at,
            .lat_norm_epsilon = epsilon,
            .lat_moments_limit = limit,
        };
        const before: []f32 = try arena.dupe(f32, host.readLatest(.params) orelse return error.NoReadback);
        host.run("lat_critic_moments", width);
        const after: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
        if (batch_index == 2) {
            // Past the limit: the moments as they were.
            const moments_kept: bool = eql(f32, before[0 .. 3 * width], after[0 .. 3 * width]);
            checks.holds(moments_kept, "the third batch moved the moments\n", .{});
            continue;
        }
        rows_so_far += rows;
        for (0..width) |column| {
            const expected: [2]f64 = columnMomentsForTest(all_values[column][0..rows_so_far]);
            const count: f32 = after[moments_at + column];
            const mean: f32 = after[moments_at + width + column];
            const variance: f32 = after[moments_at + 2 * width + column];
            const shift: f32 = after[affine_at + column];
            const scale: f32 = after[affine_at + width + column];
            const tolerance: f64 = 1e-5 * (1 + @abs(expected[0]) + expected[1]);
            checks.holds(count == _f32(rows_so_far), "batch {d} column {d}: a count of {d}\n", .{
                batch_index,
                column,
                count,
            });
            checks.holds(@abs(@as(f64, mean) - expected[0]) < tolerance and
                @abs(@as(f64, variance) - expected[1]) < tolerance, "batch {d} column {d}: {d} and {d}, not {d} and " ++
                "{d}\n", .{ batch_index, column, mean, variance, expected[0], expected[1] });
            const expected_scale: f32 = 1.0 / @sqrt(variance + epsilon * epsilon);
            checks.holds(shift == mean and @abs(scale - expected_scale) < 1e-6 * expected_scale, "batch {d} column " ++
                "{d}: the affine {d}, {d}\n", .{ batch_index, column, shift, scale });
        }
        // The column that never moves: read at a spread of eps.
        const still_scale: f32 = after[affine_at + 2 * width - 1];
        checks.holds(@abs(still_scale - 1.0 / epsilon) < 1e-3, "the still column's scale {d}\n", .{still_scale});
    }
    // A fold of no rows: the affine from the moments alone.
    const planted = [3]f32{ 3, 2, 4 };
    var planted_params: []f32 = try arena.dupe(f32, params);
    for (0..width) |column| {
        planted_params[moments_at + column] = planted[0];
        planted_params[moments_at + width + column] = planted[1];
        planted_params[moments_at + 2 * width + column] = planted[2];
    }
    host.upload(.params, planted_params);
    host.params.rows = 0;
    host.params.lat_moments_limit = 2.0e8;
    host.run("lat_critic_moments", width);
    const refreshed: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const planted_scale: f32 = 1.0 / @sqrt(planted[2] + epsilon * epsilon);
    for (0..width) |column| {
        const unchanged: bool = refreshed[moments_at + column] == planted[0] and
            refreshed[moments_at + 2 * width + column] == planted[2];
        checks.holds(unchanged and refreshed[affine_at + column] == planted[1] and
            refreshed[affine_at + width + column] == planted_scale, "column {d}: a fold of no rows\n", .{column});
    }
    try checks.finish();
}

test "robot_latent_kit: the tilt's two sources against what happened - the predicted up, the integrated root's" {
    // THE TILT's TWO SOURCES (`zn_mlp.lat_world_tilt`): for a predicted state and the recorded one, both in the
    // normaliser's units, the world's up as the predicted `up` feature says and as the integrated root's rotation says,
    // each against the recorded `up`. Real states - the fleet's records, encoded as the fleet encodes them under an
    // uneven normaliser - in four (row, state) pairs:
    //   - a prediction exactly its record, its root the record's: both errors 0, to rounding;
    //   - the same, its root tilted 0.3 rad about a horizontal axis: the feature's error 0, the root's the chord
    //     between two directions 0.3 rad apart, 2 sin(0.15);
    //   - another record's features in its place, its root the record's: the feature's error the distance between the
    //     two records' up, the root's 0;
    //   - another record's features and the tilted root.
    // Every number against the host's own arithmetic on the raw vectors, to rounding.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const fleet: *track.Fleet = setup.fleet;
    const m: *rbt.Model = &setup.imported.model;
    const root: usize = fleet.root;
    const f: u32 = setup.features;
    const rows: u32 = 2;
    const steps: u32 = 2;
    const pairs: u32 = rows * steps;
    const pose_numbers: u32 = zn_mlp.lat_root_pose_numbers;
    const up_column: u32 = rbt.LocalLayout.of(@intCast(m.body_count)).up_at;
    const actions: []f32 = try gpa.alloc(f32, fleet.options.envs * track.actionSize(m));
    defer gpa.free(actions);
    for (actions, 0..) |*action, i| {
        action.* = 0.02 * _f32(i % 5) - 0.04;
    }
    for (0..40) |_| {
        _ = fleet.step(actions);
    }
    // The activations: the normaliser, the predicted states, the recorded ones, the roots, the two errors' blocks.
    const norm_at: u32 = 0;
    const predicted_at: u32 = norm_at + 2 * f;
    const recorded_at: u32 = predicted_at + pairs * f;
    const roots_at: u32 = recorded_at + pairs * f;
    const errors_at: u32 = roots_at + (steps + 1) * rows * pose_numbers;
    const total: u32 = errors_at + 2 * pairs;
    const acts: []f32 = try gpa.alloc(f32, total);
    defer gpa.free(acts);
    @memset(acts, 0);
    for (0..f) |feature| {
        const phase: f32 = _f32(feature);
        acts[norm_at + feature] = 0.05 * @sin(phase);
        acts[norm_at + f + feature] = 0.5 + 0.01 * _f32(feature % 13);
    }
    var recorded: track.State = try .init(gpa, m.body_count);
    defer recorded.deinit(gpa);
    var other: track.State = try .init(gpa, m.body_count);
    defer other.deinit(gpa);
    var data: rbt.Data = try .init(gpa, m);
    defer data.deinit();
    const recorded_raw: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(recorded_raw);
    const predicted_raw: []f32 = try gpa.alloc(f32, f);
    defer gpa.free(predicted_raw);
    const tilt_angle: f32 = 0.3;
    const tilt: Quat = zm.quatFromAxisAngle(vec(1, 0, 0), tilt_angle);
    const world_up: Vec = vec(0, 0, 1);
    var expected_feature: [pairs]f32 = undefined;
    var expected_root: [pairs]f32 = undefined;
    for (0..pairs) |pair_index| {
        const pair: u32 = @intCast(pair_index);
        const row: u32 = pair % rows;
        const state: u32 = pair / rows + 1;
        const index: u64 = 20 + 3 * @as(u64, pair);
        fleet.stateAt(0, index, &data, &recorded);
        fleet.stateAt(1, index + 7, &data, &other);
        const predicts_other: bool = pair >= 2;
        const tilts_root: bool = pair % 2 == 1;
        track.local(recorded, root, recorded_raw);
        track.local(if (predicts_other) other else recorded, root, predicted_raw);
        const encoded = [_]struct { raw: []const f32, at: u32 }{
            .{ .raw = predicted_raw, .at = predicted_at + pair * f },
            .{ .raw = recorded_raw, .at = recorded_at + pair * f },
        };
        for (encoded) |one| {
            for (one.raw, 0..) |value, feature| {
                const mean: f32 = acts[norm_at + feature];
                const spread: f32 = acts[norm_at + f + feature];
                acts[one.at + feature] = (value - mean) / spread;
            }
        }
        const recorded_rotation: Quat = recorded.rotations[root];
        const root_rotation: Quat = if (tilts_root) zm.qmul(tilt, recorded_rotation) else recorded_rotation;
        const integrated_root: rbt.Pose = .{ .pos = recorded.positions[root], .rot = root_rotation };
        const root_at: u32 = roots_at + (state * rows + row) * pose_numbers;
        const root_numbers: [zn_mlp.lat_root_pose_numbers]f32 = integrated_root.numbers();
        @memcpy(acts[root_at..][0..pose_numbers], &root_numbers);
        // The host's own: each up from its raw numbers, the integrated root's turned into its frame.
        const recorded_up: Vec = vec(recorded_raw[up_column], recorded_raw[up_column + 1], recorded_raw[up_column + 2]);
        const predicted_up: Vec =
            vec(predicted_raw[up_column], predicted_raw[up_column + 1], predicted_raw[up_column + 2]);
        const integrated_up: Vec = zm.rotate(zm.conjugate(root_rotation), world_up);
        expected_feature[pair] = length3(predicted_up - recorded_up);
        expected_root[pair] = length3(integrated_up - recorded_up);
    }
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = total;
    host.upload(.acts, acts);
    host.params = .{
        .rows = rows,
        .lat_steps = steps,
        .lat_features = f,
        .norm_off = norm_at,
        .x_off = predicted_at,
        .t_off = recorded_at,
        .y_off = errors_at,
        .lat_roots_off = roots_at,
        .lat_up_column = up_column,
    };
    host.run("lat_world_tilt", pairs);
    const measured: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const feature_errors: []const f32 = measured[errors_at..][0..pairs];
    const root_errors: []const f32 = measured[errors_at + pairs ..][0..pairs];
    var checks: report.Checks = .{};
    for (0..pairs) |pair| {
        checks.holds(@abs(feature_errors[pair] - expected_feature[pair]) <= 1e-5, "pair {d}: the feature's error " ++
            "{d}, the host's {d}\n", .{ pair, feature_errors[pair], expected_feature[pair] });
        checks.holds(@abs(root_errors[pair] - expected_root[pair]) <= 1e-5, "pair {d}: the root's error {d}, the " ++
            "host's {d}\n", .{ pair, root_errors[pair], expected_root[pair] });
    }
    // Exactly the record: both 0. Tilted 0.3 rad: the chord 2 sin(0.15). Another record's up: a distance there is.
    const chord: f32 = 2 * @sin(tilt_angle / 2);
    checks.holds(feature_errors[0] <= 1e-5 and root_errors[0] <= 1e-5, "the record itself: errors {d} and {d}\n", .{
        feature_errors[0],
        root_errors[0],
    });
    checks.holds(feature_errors[1] <= 1e-5 and @abs(root_errors[1] - chord) <= 1e-5, "the root tilted 0.3 rad: " ++
        "errors {d} and {d}, not 0 and {d}\n", .{ feature_errors[1], root_errors[1], chord });
    checks.holds(feature_errors[2] > 1e-3 and root_errors[2] <= 1e-5, "another record's features: errors {d} and " ++
        "{d}\n", .{ feature_errors[2], root_errors[2] });
    try checks.finish();
}

test "robot_latent_kit: the kernel check's reward is a character tracking well - every term near 1, none trivial" {
    // THE START CHECK's DATA FOR THE REWARD (`KernelCheck.fillRewardData`) claims a character near its goals, where
    // the device's portable atan2 and asin move no term past its rounding: on the CPU twin, every term of every pair
    // between 0.9 and 1, and below 1 - each term computed from errors that are there, not from a goal equal to its
    // state - every total between 4.5 and SuperMimic's most, the contact term inside (0, 2), the joints' excess
    // inside (0, 1) rad: every pair's balls past their narrow boxes, but not far - the action rate some change, and
    // the soft termination on both sigmoids' slopes, inside (0.05, 0.95), at the check's own fall.
    const Check: type = kit_mod.KernelCheck(zn_mlp);
    const gpa: Allocator = testing_allocator;
    const parameters: []f32 = try gpa.alloc(f32, Check.params_end);
    defer gpa.free(parameters);
    const acts: []f32 = try gpa.alloc(f32, Check.acts_end);
    defer gpa.free(acts);
    const ring: []f32 = try gpa.alloc(f32, Check.ring_end);
    defer gpa.free(ring);
    Check.fillData(parameters, acts, ring);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = Check.acts_end;
    host.upload(.params, parameters);
    host.upload(.acts, acts);
    host.upload(.ring, ring);
    inline for (Check.sequences) |sequence| {
        if (comptime eql(u8, sequence.name, "the reward in imagination")) {
            Check.runSteps(&host, sequence.steps);
        }
    }
    const rewarded: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const pairs: u32 = Check.reward_pairs;
    const most: f32 = (rbt.SuperMimicScales{}).maxStepTracking();
    var checks: report.Checks = .{};
    for (0..zn_mlp.lat_reward_numbers) |number| {
        const number_tag: zn_mlp.LatRewardNumber = @fromBackingInt(@intCast(number));
        const name: []const u8 = @tagName(number_tag);
        const bounds: [2]f32 = switch (number_tag) {
            // The total: past 4.5, below SuperMimic's most.
            .total => .{ 4.5, most },
            // The contact term, its sigmoid wide: neither foot all the way down or up, so strictly inside (0, 2).
            .contact => .{ 0.01, 2 },
            // The joints' excess and the action rate: some, at every pair.
            .joint_limit => .{ 0.01, 1 },
            .action_rate => .{ 0.01, 10 },
            // The soft termination, on both sigmoids' slopes.
            .termination => .{ 0.05, 0.95 },
            // SuperMimic's six terms: near 1, below it.
            else => .{ 0.9, 1 },
        };
        const low: f32 = bounds[0];
        const high: f32 = bounds[1];
        for (0..pairs) |pair| {
            const value: f32 = rewarded[Check.reward_numbers + number * pairs + pair];
            checks.holds(value >= low and value < high, "pair {d}'s {s}: {d}, not in [{d}, {d})\n", .{
                pair,
                name,
                value,
                low,
                high,
            });
        }
    }
    try checks.finish();
}

test "the judge's whole clip: the steps a start can earn from its frame to the clip's end, and the return over them" {
    // SuperMimic's evaluation judges a clip whole, one start at its first frame, and divides what it earned by what
    // every step it had could have earned (`Judgement.superMimicNormalisedReturn`): the steps are the frames AFTER
    // the start - the last frame is the episode's end - a decision's frames at a time. The servo on the robot and
    // clip, at one decision a frame and at two: the steps counted so, and a return between 0 and 1.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const first_frame = [_]usize{1};
    const clocks = [_]u32{ 1, 2 };
    const scales: track.SuperMimicScales = .{};
    var checks: report.Checks = .{};
    // The robot's feet and toes are the bodies that touch the floor - its task's, named as a robot's task names them.
    const feet = [_][]const u8{ "foot_right", "toe_right", "foot_left", "toe_left" };
    const task: track.Task = .{ .contact_exempt = &feet };
    for (clocks) |decide_every| {
        const options: track.Fleet.Options = .{
            .decide_every = decide_every,
            .task = task,
            .body_names = setup.imported.names,
        };
        const whole: track.Judgement = try track.judge(gpa, m, &setup.clip, options, &first_frame, null);
        const frames_after_start: usize = setup.clip.frame_count - 1 - first_frame[0];
        const expected_steps: usize = frames_after_start / decide_every;
        checks.holds(whole.super_mimic_available_steps == expected_steps, "{d} steps available at a decision of {d}" ++
            " frames, {d} expected\n", .{ whole.super_mimic_available_steps, decide_every, expected_steps });
        const normalised: f32 = whole.superMimicNormalisedReturn(scales);
        checks.holds(normalised > 0 and normalised <= 1, "a normalised return of {d}\n", .{normalised});
        // THE QUALITY, measured at every decision watched: in its ranges, and the reference's own foot slip found -
        // the clip's feet do touch the floor.
        const quality: track.QualitySums = whole.quality;
        report.print("the servo, whole clip at {d} frames a decision: body {d:.2} cm, {d:.2} deg, joints {d:.2} " ++
            "deg, root {d:.1} cm, slip {d:.2} cm/s (the reference's {d:.2}), contact {d:.3}, depth {d:.3} mm\n", .{
            decide_every,
            quality.bodyPositionCm(),
            quality.bodyRotationDegrees(),
            quality.jointDegrees(),
            quality.rootDistanceCm(),
            quality.footSlipCmPerSecond(),
            quality.referenceFootSlipCmPerSecond(),
            quality.contactAgreement(),
            quality.penetrationMm(),
        });
        checks.holds(quality.steps == whole.watched_steps, "{d} decisions measured of {d} watched\n", .{
            quality.steps,
            whole.watched_steps,
        });
        checks.holds(quality.reference_contacts > 0, "the reference's feet never touch the floor\n", .{});
        const agreement: f32 = quality.contactAgreement();
        checks.holds(agreement > 0 and agreement <= 1, "a contact agreement of {d}\n", .{agreement});
        checks.holds(quality.bodyPositionCm() > 0, "no body position error at all\n", .{});
    }
    // THE JOINTS' ERROR by hand: the clip's pose against itself with its first ball joint turned 0.3 rad - 0.3 over
    // the joints but the root.
    const reference_pose: []const f32 = setup.clip.pose(20)[setup.clip.nq - m.coordinate_count ..];
    const turned_pose: []f32 = try gpa.dupe(f32, reference_pose);
    defer gpa.free(turned_pose);
    var joints_but_the_root: u32 = 0;
    var turned_joint: ?usize = null;
    for (0..m.joint_count) |joint| {
        if (m.joint_type[joint] == .free) {
            continue;
        }
        joints_but_the_root += 1;
        if (turned_joint == null and m.joint_type[joint] == .ball) {
            turned_joint = joint;
        }
    }
    const first_ball: usize = turned_joint orelse return error.NoBallJoint;
    const first_coordinate: usize = m.joint_first_coordinate[first_ball];
    const wanted: rbt.Quat = reference_pose[first_coordinate..][0..4].*;
    const turn: rbt.Quat = zm.quatFromAxisAngle(normalize3(vec(1, 2, 3)), 0.3);
    const turned: [4]f32 = zm.qmul(turn, wanted);
    @memcpy(turned_pose[first_coordinate..][0..4], &turned);
    const joint_error: f32 = track.jointError(m, turned_pose, reference_pose);
    const expected_joint_error: f32 = 0.3 / _f32(joints_but_the_root);
    checks.holds(@abs(joint_error - expected_joint_error) <= 1e-5, "a joint error of {d}, {d} expected\n", .{
        joint_error,
        expected_joint_error,
    });
    // By hand: every step at its maximum is 1, half of them 0.5.
    const step_maximum: f64 = scales.maxStepTracking();
    const every_step: track.Judgement = .{
        .starts = 1,
        .failures = 0,
        .reached_end = 1,
        .watched_steps = 40,
        .reward_sum = 0,
        .frame_time = 1.0 / 30.0,
        .super_mimic_return_sum = 40 * step_maximum,
        .super_mimic_available_steps = 40,
    };
    var half_the_steps: track.Judgement = every_step;
    half_the_steps.super_mimic_return_sum = 20 * step_maximum;
    const at_every_step: f32 = every_step.superMimicNormalisedReturn(scales);
    const at_half: f32 = half_the_steps.superMimicNormalisedReturn(scales);
    checks.holds(@abs(at_every_step - 1) <= 1e-6, "every step at its maximum: {d}\n", .{at_every_step});
    checks.holds(@abs(at_half - 0.5) <= 1e-6, "half the steps: {d}\n", .{at_half});
    try checks.finish();
}

test "the fleet's clock: one decision at two physics steps is two steps at one, the action held" {
    // Two fleets of one character on the same robot and clip, started alike: one deciding every second physics step,
    // one every step. One decision of the first and two steps of the second, both given the same action, leave the
    // character in the same state to the bit, at the same frame, earning the same reward.
    const gpa: Allocator = testing_allocator;
    var setup: FleetSetup = undefined;
    try setup.init(gpa);
    defer setup.deinit();
    const m: *rbt.Model = &setup.imported.model;
    const deciding_fleet: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{
        .envs = 1,
        .capacity = 32,
        .decide_every = 2,
    });
    defer deciding_fleet.deinit();
    const stepping_fleet: *track.Fleet = try track.Fleet.init(gpa, m, &.{&setup.clip}, .{ .envs = 1, .capacity = 32 });
    defer stepping_fleet.deinit();
    const start_frame: usize = 10;
    deciding_fleet.startAt(0, 0, start_frame);
    stepping_fleet.startAt(0, 0, start_frame);
    const action: []f32 = try gpa.alloc(f32, track.actionSize(m));
    defer gpa.free(action);
    for (action, 0..) |*component, index| {
        const index_float: f32 = @floatFromInt(index % 5);
        component.* = 0.1 * index_float - 0.2;
    }
    _ = deciding_fleet.step(action);
    _ = stepping_fleet.step(action);
    _ = stepping_fleet.step(action);
    try expectEqual(stepping_fleet.frame[0], deciding_fleet.frame[0]);
    try expectEqual(_u32(start_frame + 2), deciding_fleet.frame[0]);
    try expectEqualSlices(f32, stepping_fleet.data[0].joint_positions, deciding_fleet.data[0].joint_positions);
    try expectEqualSlices(f32, stepping_fleet.data[0].joint_velocities, deciding_fleet.data[0].joint_velocities);
    try expectEqual(stepping_fleet.rewards[0], deciding_fleet.rewards[0]);
}

/// MUON's step in f64 on the host, as `torch.optim.Muon` takes it, for the kernels' test: the momentum `buffer`
/// updated in place from `gradient`, the weights `weights` stepped - a square matrix of `side`.
fn muonStepByHand(
    owned: Allocator,
    side: usize,
    settings: kit_mlp.MuonSettings,
    rate: f64,
    gradient: []const f64,
    buffer: []f64,
    weights: []f64,
) !void {
    const count: usize = side * side;
    const momentum: f64 = settings.momentum;
    const iterate: []f64 = try owned.alloc(f64, count);
    for (gradient, buffer, iterate) |g, *kept, *x| {
        kept.* = kept.* + (1.0 - momentum) * (g - kept.*);
        x.* = g + momentum * (kept.* - g);
    }
    var squares: f64 = 0;
    for (iterate) |x| {
        squares += x * x;
    }
    const inverse_length: f64 = 1.0 / @max(@sqrt(squares), settings.epsilon);
    for (iterate) |*x| {
        x.* *= inverse_length;
    }
    const a: f64 = settings.coefficients[0];
    const b: f64 = settings.coefficients[1];
    const c: f64 = settings.coefficients[2];
    const gram: []f64 = try owned.alloc(f64, count);
    const polynomial: []f64 = try owned.alloc(f64, count);
    const next: []f64 = try owned.alloc(f64, count);
    for (0..settings.rounds) |_| {
        for (0..side) |row| {
            for (0..side) |column| {
                var sum: f64 = 0;
                for (0..side) |i| {
                    sum += iterate[row * side + i] * iterate[column * side + i];
                }
                gram[row * side + column] = sum;
            }
        }
        for (0..side) |row| {
            for (0..side) |column| {
                var sum: f64 = 0;
                for (0..side) |i| {
                    sum += gram[row * side + i] * gram[i * side + column];
                }
                polynomial[row * side + column] = c * sum + b * gram[row * side + column];
            }
        }
        for (0..side) |row| {
            for (0..side) |column| {
                var sum: f64 = 0;
                for (0..side) |i| {
                    sum += polynomial[row * side + i] * iterate[i * side + column];
                }
                next[row * side + column] = sum + a * iterate[row * side + column];
            }
        }
        @memcpy(iterate, next);
    }
    const longer_side: f64 = @floatFromInt(side);
    const step_length: f64 = rate * 0.2 * @sqrt(longer_side);
    for (weights, iterate) |*w, x| {
        w.* = w.* * (1.0 - rate * settings.weight_decay) - step_length * x;
    }
}

test "kit_mlp: Muon - two steps on two matrices inside Adam's range, against torch's algorithm in f64" {
    // Two 12 x 12 matrices (tiles of 8: a partial tile in each direction) among three runs of Adam's weights - the
    // second matrix sharing the first's working matrices - two steps with different gradients, nothing clipped, and
    // torch's weight decay of 0.1 so the decay's arithmetic is checked too. Each matrix's weights and momentum against
    // the host's f64 computation of `torch.optim.Muon`'s step; the weights around them to the bit against the clipped
    // Adam without Muon on the same gradients; and each orthogonalised update's singular values near 1, as the quintic
    // leaves them.
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const owned: Allocator = arena.allocator();
    const side: u32 = 12;
    const matrix_count: u32 = side * side;
    // [Adam | the first matrix | Adam | the second matrix | Adam], a matrix's size each.
    const count: u32 = 5 * matrix_count;
    const matrix_starts = [2]u32{ matrix_count, 3 * matrix_count };
    const rate: f32 = 2e-3;
    const settings: kit_mlp.MuonSettings = .{ .weight_decay = 0.1 };
    var rng: Random.DefaultPrng = .init(71);
    const random: Random = rng.random();
    const starting_weights: []f32 = try owned.alloc(f32, count);
    for (starting_weights) |*w| {
        w.* = 0.3 * random.floatNorm(f32);
    }
    var gradients: [2][]f32 = undefined;
    for (&gradients) |*gradient| {
        gradient.* = try owned.alloc(f32, count);
        for (gradient.*) |*g| {
            g.* = random.floatNorm(f32);
        }
    }
    const adam_settings: kit_mlp.ClippedAdam.Settings = .{ .learning_rate = rate, .gradient_clip = zm.floatMax(f32) };
    const zeros: []f32 = try owned.alloc(f32, count);
    @memset(zeros, 0);
    // Two runs, one after the other (the CPU pipes share the module's buffers): with Muon, and Adam alone.
    var results: [2][]f32 = undefined;
    var muon_buffer: []f32 = undefined;
    for (0..2) |run| {
        const with_muon: bool = run == 0;
        var host: compute_host.Compute(zn_mlp) = .initCpu();
        var layout: kit_mlp.KitLayout = .{ .acts_floats = 0, .params_floats = count, .dacts_floats = 0 };
        var adam: kit_mlp.ClippedAdam = .reserve(&layout, 0, count);
        if (with_muon) {
            const first_muon: kit_mlp.Muon = .reserve(&layout, matrix_starts[0], side, settings);
            adam.addMuon(first_muon);
            adam.addMuon(first_muon.reserveSharing(matrix_starts[1]));
        }
        host.element_count = @max(layout.acts_floats, count);
        host.upload(.params, starting_weights);
        host.upload(.adam_m, zeros);
        host.upload(.adam_v, zeros);
        for (gradients, 1..) |gradient, update| {
            host.upload(.grads, gradient);
            adam.step(zn_mlp, &host, adam_settings, @intCast(update));
        }
        results[run] = try owned.dupe(f32, (host.readLatest(.params) orelse return error.NoReadback)[0..count]);
        if (with_muon) {
            const moments: []const f32 = host.readLatest(.adam_m) orelse return error.NoReadback;
            muon_buffer = try owned.dupe(f32, moments[0..count]);
        }
    }
    var checks: report.Checks = .{};
    const adam_blocks = [3]u32{ 0, 2 * matrix_count, 4 * matrix_count };
    for (adam_blocks) |block_start| {
        const block_alike: bool = eql(
            f32,
            results[0][block_start..][0..matrix_count],
            results[1][block_start..][0..matrix_count],
        );
        checks.holds(block_alike, "the weights from {d} are not Adam's\n", .{block_start});
    }
    const step_length: f64 = rate * 0.2 * @sqrt(_f64(side));
    for (matrix_starts) |matrix_start| {
        // By hand, in f64.
        const weights_by_hand: []f64 = try owned.alloc(f64, matrix_count);
        const buffer_by_hand: []f64 = try owned.alloc(f64, matrix_count);
        @memset(buffer_by_hand, 0);
        for (weights_by_hand, starting_weights[matrix_start..][0..matrix_count]) |*w, start| {
            w.* = start;
        }
        for (gradients) |gradient| {
            const gradient_by_hand: []f64 = try owned.alloc(f64, matrix_count);
            for (gradient_by_hand, gradient[matrix_start..][0..matrix_count]) |*g, value| {
                g.* = value;
            }
            try muonStepByHand(owned, side, settings, rate, gradient_by_hand, buffer_by_hand, weights_by_hand);
        }
        var worst_weight: f64 = 0;
        var worst_buffer: f64 = 0;
        for (0..matrix_count) |at| {
            worst_weight = @max(worst_weight, @abs(results[0][matrix_start + at] - weights_by_hand[at]));
            worst_buffer = @max(worst_buffer, @abs(muon_buffer[matrix_start + at] - buffer_by_hand[at]));
        }
        // The update moves a weight by about rate x 0.2 sqrt(12) x |X| ~ 1e-3 x its entries; f32's rounding over two
        // steps of sums of 12 and the weights' own size leave about 1e-7 of difference.
        checks.holds(worst_weight < 1.0e-6, "the matrix from {d}: its weights differ from torch's algorithm by " ++
            "{e}\n", .{ matrix_start, worst_weight });
        checks.holds(worst_buffer < 1.0e-6, "the matrix from {d}: its momentum differs by {e}\n", .{
            matrix_start,
            worst_buffer,
        });
        // The update the second step applied, from the two weight sets: its singular values near 1 (the quintic
        // leaves them in about [0.7, 1.2]), through the eigenvalues of X X^T by the power method's bounds:
        // |X|_F^2 / side, the mean of the squares, must lie between 0.5 and 1.5.
        var update_squares: f64 = 0;
        const after_first: []f64 = try owned.alloc(f64, matrix_count);
        for (after_first, starting_weights[matrix_start..][0..matrix_count]) |*w, start| {
            w.* = start;
        }
        const replay_buffer: []f64 = try owned.alloc(f64, matrix_count);
        @memset(replay_buffer, 0);
        const first_gradient: []f64 = try owned.alloc(f64, matrix_count);
        for (first_gradient, gradients[0][matrix_start..][0..matrix_count]) |*g, value| {
            g.* = value;
        }
        try muonStepByHand(owned, side, settings, rate, first_gradient, replay_buffer, after_first);
        for (0..matrix_count) |at| {
            const decayed: f64 = after_first[at] * (1.0 - rate * settings.weight_decay);
            const update: f64 = (decayed - results[0][matrix_start + at]) / step_length;
            update_squares += update * update;
        }
        const mean_square_singular: f64 = update_squares / _f64(side);
        checks.holds(mean_square_singular > 0.5 and mean_square_singular < 1.5, "the matrix from {d}: the update's " ++
            "singular values, a mean square of {d}\n", .{ matrix_start, mean_square_singular });
    }
    try checks.finish();
}

test "robot_latent_kit: the kernel check's reward gradient and tilt - every kind of feature reached, no tilt zero" {
    // THE START CHECK's SEQUENCE FOR THE REWARD's BACKWARD (`KernelCheck`, "the reward's gradient and the tilt in
    // imagination"), on its data - a character tracking well: the gradient reaches every kind of feature of every
    // pair but the world's up, which the reward does not read, and every number of each root's pose but its height,
    // which is the root's height feature's; and no tilt is zero (the data's up numbers are small, not a direction, so
    // the integrated root's reads near 1 - a distance between two directions is at most 2). So a device that drops a
    // term, a block or a pair differs from its twin by more than rounding. The forward sequence first, as the check
    // runs them: its survival weighs each pair's gradient, and its terminations' gradients reach each root.
    const Check: type = kit_mod.KernelCheck(zn_mlp);
    const gpa: Allocator = testing_allocator;
    const parameters: []f32 = try gpa.alloc(f32, Check.params_end);
    defer gpa.free(parameters);
    const acts: []f32 = try gpa.alloc(f32, Check.acts_end);
    defer gpa.free(acts);
    const ring: []f32 = try gpa.alloc(f32, Check.ring_end);
    defer gpa.free(ring);
    Check.fillData(parameters, acts, ring);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = @max(Check.acts_end, Check.dacts_end);
    host.upload(.params, parameters);
    host.upload(.acts, acts);
    host.upload(.ring, ring);
    inline for (Check.sequences) |sequence| {
        const is_forward: bool = comptime eql(u8, sequence.name, "the reward in imagination");
        const is_backward: bool = comptime eql(u8, sequence.name, "the reward's gradient and the tilt in imagination");
        if (is_forward or is_backward) {
            Check.runSteps(&host, sequence.steps);
        }
    }
    const gradients: []const f32 = host.readLatest(.dacts) orelse return error.NoReadback;
    const tilted: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const features: u32 = Check.reward_features;
    const layout: rbt.LocalLayout = .of(Check.reward_bodies);
    const kinds = [_]rbt.LocalFeatureKind{ .position, .rotation_axis, .velocity, .angular_velocity, .height, .up };
    var checks: report.Checks = .{};
    for (0..Check.reward_pairs) |pair| {
        const pair_gradient: []const f32 = gradients[Check.reward_state_gradient + pair * features ..][0..features];
        for (kinds) |kind| {
            var largest: f32 = 0;
            for (pair_gradient, 0..) |number, feature| {
                if (layout.kindOf(@intCast(feature)) == kind) {
                    largest = @max(largest, @abs(number));
                }
            }
            const is_read: bool = kind != .up;
            const as_read: bool = if (is_read) largest > 1e-4 else largest == 0;
            checks.holds(as_read, "pair {d}, its {s}: the largest gradient {d}\n", .{ pair, @tagName(kind), largest });
        }
        const pose_at: u32 = Check.reward_pose_gradient + _u32(pair) * zn_mlp.lat_root_gradient_numbers;
        const pose: []const f32 = gradients[pose_at..][0..zn_mlp.lat_root_gradient_numbers];
        for (pose, 0..) |number, index| {
            const is_height: bool = index == 2;
            const as_read: bool = if (is_height) number == 0 else @abs(number) > 1e-5;
            checks.holds(as_read, "pair {d}, its root pose's number {d}: {d}\n", .{ pair, index, number });
        }
        for (0..2) |source| {
            const tilt: f32 = tilted[Check.reward_tilts + source * Check.reward_pairs + pair];
            checks.holds(tilt > 1e-3 and tilt < 2, "pair {d}, tilt {d}: {d}\n", .{ pair, source, tilt });
        }
    }
    try checks.finish();
}

test "robot_latent_kit: the kernel check's cut - on the CPU twin, the rows cut at their counts and the counted mean" {
    // THE START CHECK's CUT (`KernelCheck`'s "the windows' cut") on the CPU twin, its 4 windows of 2 steps counted to
    // 2, 1, 0 and 2: cut by steps, row 1 keeps its first step's prediction and row 2 none, each other number of
    // theirs its target; cut by jumps of 2 steps, rows 1 and 2 lose their one jump; rows 0 and 3 keep everything;
    // and the counted mean and sample deviation are those of the five numbers the counts reach - steps 0 and 1 of
    // rows 0 and 3, step 0 of row 1.
    const Check: type = kit_mod.KernelCheck(zn_mlp);
    const gpa: Allocator = testing_allocator;
    const parameters: []f32 = try gpa.alloc(f32, Check.params_end);
    defer gpa.free(parameters);
    const acts: []f32 = try gpa.alloc(f32, Check.acts_end);
    defer gpa.free(acts);
    const ring: []f32 = try gpa.alloc(f32, Check.ring_end);
    defer gpa.free(ring);
    Check.fillData(parameters, acts, ring);
    var host: compute_host.Compute(zn_mlp) = .initCpu();
    host.element_count = Check.acts_end;
    host.upload(.params, parameters);
    host.upload(.acts, acts);
    host.upload(.ring, ring);
    inline for (Check.sequences) |sequence| {
        if (comptime eql(u8, sequence.name, "the windows' cut")) {
            Check.runSteps(&host, sequence.steps);
        }
    }
    const cut: []const f32 = host.readLatest(.acts) orelse return error.NoReadback;
    const rows: u32 = Check.gate_rows;
    const features: u32 = Check.gate_features;
    const block_numbers: u32 = Check.gate_block_numbers;
    const counts = [4]u32{ 2, 1, 0, 2 };
    var checks: report.Checks = .{};
    for (0..Check.gate_window_steps) |step| {
        for (0..rows) |row| {
            const step_counted: bool = step < counts[row];
            const jump_counted: bool = counts[row] >= 2;
            for (0..features) |feature| {
                const index: usize = step * block_numbers + row * features + feature;
                const predicted: f32 = acts[Check.gate_predictions + index];
                const recorded: f32 = acts[Check.gate_targets + index];
                const by_steps: f32 = if (step_counted) predicted else recorded;
                // The jump's cut reaches its one block, the window's first step's numbers.
                const in_the_jump: bool = step == 0;
                const by_jumps: f32 = if (jump_counted or !in_the_jump) predicted else recorded;
                checks.holds(cut[Check.cut_step_predictions + index] == by_steps, "by steps, step {d} row {d}\n", .{
                    step,
                    row,
                });
                checks.holds(cut[Check.cut_jump_predictions + index] == by_jumps, "by jumps, step {d} row {d}\n", .{
                    step,
                    row,
                });
            }
        }
    }
    // The counted mean and deviation, by hand over the five counted numbers.
    var counted_values: [5]f32 = undefined;
    var counted: usize = 0;
    for (0..Check.gate_window_steps) |step| {
        for (0..rows) |row| {
            if (step < counts[row]) {
                counted_values[counted] = acts[Check.cut_numbers + step * rows + row];
                counted += 1;
            }
        }
    }
    try expectEqual(@as(usize, 5), counted);
    var sum: f32 = 0;
    for (counted_values) |value| {
        sum += value;
    }
    const mean: f32 = sum / 5;
    var squares: f32 = 0;
    for (counted_values) |value| {
        squares += (value - mean) * (value - mean);
    }
    const deviation: f32 = @sqrt(squares / 4);
    const statistics: []const f32 = host.readLatest(.params) orelse return error.NoReadback;
    const found_mean: f32 = statistics[Check.cut_counted_statistics];
    const found_deviation: f32 = statistics[Check.cut_counted_statistics + 1];
    checks.holds(@abs(found_mean - mean) <= 1e-6, "the counted mean {d}, not {d}\n", .{ found_mean, mean });
    checks.holds(@abs(found_deviation - deviation) <= 1e-6, "the counted deviation {d}, not {d}\n", .{
        found_deviation,
        deviation,
    });
    try checks.finish();
}

test "a kernel check's comparison: rounding within the bar, a value past it found and named, a NaN never a pass" {
    const bar: f32 = 1.0e-5;
    const twin = [4]f32{ 1.0, -2.0, 300.0, 0.5 };
    // Rounding: relative to the twin's magnitude above 1, absolute below it - within the bar.
    const rounded = [4]f32{ 1.0000001, -2.0, 300.0006, 0.5 };
    try expect(kit_mod.largestRelativeGap(&rounded, &twin) <= bar);
    // Two values past the bar: the second's gap, 5e-4 of the twin's 2, smaller than the fourth's, 1e-2 of 1.
    const disturbed = [4]f32{ 1.0, -1.999, 300.0, 0.51 };
    const worst: kit_mod.KernelCheckReport.WorstValue = kit_mod.worstValueOf("acts", &disturbed, &twin, bar);
    try expectEqual(2, worst.values_past_bar);
    try expectEqual(3, worst.index);
    try expectEqual(0.51, worst.device_value);
    try expectEqual(0.5, worst.twin_value);
    try expectApproxEqRel(0.01, worst.gap, 1e-4);
    // A NaN on the device is an infinite gap - `@max` would pass it as none - and the value named.
    const not_finite = [4]f32{ 1.0, nan(f32), 300.0, 0.5 };
    try expect(!isFinite(kit_mod.largestRelativeGap(&not_finite, &twin)));
    const worst_not_finite: kit_mod.KernelCheckReport.WorstValue =
        kit_mod.worstValueOf("acts", &not_finite, &twin, bar);
    try expectEqual(1, worst_not_finite.values_past_bar);
    try expectEqual(1, worst_not_finite.index);
    // A report passes only complete, every sequence within the bar.
    var check_report: kit_mod.KernelCheckReport = .{};
    check_report.sequences[0] = .{ .name = "tiled layer", .largest_gap = 3e-7, .worst = null };
    check_report.sequences[1] = .{ .name = "gate", .largest_gap = worst.gap, .worst = worst };
    check_report.sequence_count = 1;
    try expect(check_report.passes(bar));
    check_report.sequence_count = 2;
    try expect(!check_report.passes(bar));
    try expectEqual(worst.gap, check_report.largestGap());
    check_report.sequence_count = 1;
    check_report.complete = false;
    try expect(!check_report.passes(bar));
}
