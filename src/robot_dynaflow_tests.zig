//! robot_dynaflow_tests - robot_dynaflow's tests on Geno, in a file of their own.
//!
//! WHY THEY LIVE HERE. robot_dynaflow.zig sits below the resident learner, which calls it, so it does not import it;
//! its first check holds its blocks against the resident's own goal (`supertrackFeaturesInto`), to the bit. A file
//! that imports both is a test file, above them.

const std = @import("std");
const zm = @import("zm");
const rbt = @import("robot");
const report = @import("test_report.zig");
const track = @import("robot_track.zig");
const resident = @import("robot_track_resident.zig");
const robot_geno = @import("robot_geno.zig");
const dynaflow = @import("robot_dynaflow.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const Random = std.Random;
const expect = std.testing.expect;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const floatMax = zm.floatMax;
const qmul = zm.qmul;
const vec = zm.vec;
const normalize3 = zm.normalize3;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const Quat = zm.Quat;

/// GENO ON THE DANCE, READY FOR A BLOCK: character 0 two seconds into the dance's 5-15 s stretch, two physics steps a
/// decision; a normaliser drawn at random (means a tenth, spreads 0.5 to 1.5) with the root target on, as the
/// condition's backward test draws one; and the scratch both the resident's features and this file's blocks are made
/// in. Memory: the arena's.
const GenoBlocks = struct {
    task: *robot_geno.GenoTask,
    fleet: *track.Fleet,
    feature_count: usize,
    feature_rule: resident.FeatureRule,
    feature_scratch: resident.FeatureScratch,
    block_rule: dynaflow.BlockRule,
    block_scratch: dynaflow.BlockScratch,

    fn init(arena: Allocator, io: Io, random: Random) !?GenoBlocks {
        const task: *robot_geno.GenoTask = (try robot_geno.GenoTask.init(arena, io, .dance_5_15)) orelse return null;
        const m: *rbt.Model = &task.imported.model;
        const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, .{
            .envs = 1,
            .capacity = 16,
            .decide_every = 2,
            .limb_stiffness = true,
        });
        fleet.startAt(0, 0, 120);
        const feature_count: usize = track.localSize(m.body_count);
        const mean: []f32 = try arena.alloc(f32, feature_count);
        const spread: []f32 = try arena.alloc(f32, feature_count);
        for (mean, spread) |*middle, *width| {
            middle.* = 0.1 * random.floatNorm(f32);
            width.* = 0.5 + random.float(f32);
        }
        const simulated: *track.State = try arena.create(track.State);
        simulated.* = try track.State.init(arena, m.body_count);
        const reference: *track.ReferenceScratch = try arena.create(track.ReferenceScratch);
        reference.* = try track.ReferenceScratch.init(arena, m);
        const raw: []f32 = try arena.alloc(f32, feature_count);
        const normalizer: @FieldType(resident.FeatureRule, "normalizer") = .{ .mean = mean, .spread = spread };
        const blocks: GenoBlocks = .{
            .task = task,
            .fleet = fleet,
            .feature_count = feature_count,
            .feature_rule = .{ .normalizer = normalizer, .root_target = true, .decision_steps = 2 },
            .feature_scratch = .{ .simulated = simulated, .reference = reference, .raw_features = raw },
            .block_rule = .{ .normalizer = normalizer, .root_target = true, .decision_steps = 2 },
            .block_scratch = .{ .simulated = simulated, .reference = reference, .raw_features = raw },
        };
        return blocks;
    }

    fn deinit(blocks: *GenoBlocks) void {
        blocks.fleet.deinit();
        blocks.task.deinit();
    }

    /// Character 0's root where it stands.
    fn rootNow(blocks: *const GenoBlocks) rbt.Pose {
        const fleet: *const track.Fleet = blocks.fleet;
        track.stateOf(fleet.m, &fleet.data[0], blocks.block_scratch.simulated);
        return dynaflow.bodyPose(blocks.block_scratch.simulated.*, fleet.root);
    }

    /// The squared term of character 0's block where it stands, seen from `viewer`, against `target`.
    fn termNow(
        blocks: *const GenoBlocks,
        viewer: rbt.Pose,
        number_weights: []const f32,
        target: []const f32,
        rolled: []f32,
        slope: []f32,
    ) f32 {
        dynaflow.rolledBlock(blocks.fleet, 0, blocks.block_rule, blocks.block_scratch, viewer, rolled);
        return dynaflow.squaredTerm(number_weights, rolled, target, slope);
    }
};

test "robot_dynaflow: X_1's first block is the policy's goal, and X1-hat's features its state - to the bit (DF1)" {
    // The chunk's space and the policy's condition are one definition (dynaflow_plan.md 5.1): a block one decision on,
    // seen from the character's own root, is the goal `supertrackFeaturesInto` gives the policy, number for number; a
    // block of the character where it stands has the state's features.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var threaded: Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    var prng: Random.DefaultPrng = .init(61);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, threaded.io(), prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const feature_count: usize = blocks.feature_count;
    const width: usize = dynaflow.blockWidth(feature_count);
    const goal: []f32 = try arena.alloc(f32, width);
    const state: []f32 = try arena.alloc(f32, feature_count);
    const target: []f32 = try arena.alloc(f32, width);
    const rolled: []f32 = try arena.alloc(f32, width);
    resident.supertrackFeaturesInto(blocks.fleet, 0, blocks.feature_rule, blocks.feature_scratch, goal, state);
    const viewer: rbt.Pose = blocks.rootNow();
    dynaflow.targetBlock(blocks.fleet, 0, blocks.block_rule, blocks.block_scratch, viewer, 1, target);
    try expectEqualSlices(f32, goal, target);
    dynaflow.rolledBlock(blocks.fleet, 0, blocks.block_rule, blocks.block_scratch, viewer, rolled);
    try expectEqualSlices(f32, state, rolled[0..feature_count]);
}

test "robot_dynaflow: the squared term's gradient in the joints against differences, and the viewer owes it nothing" {
    // Character 0's block against X_1's block two decisions on, both seen from a viewer - the root where the character
    // stood before its positions were moved along a random tangent, so the root seen is not the viewer - with a
    // weight of its own on each kind of number (`SpaceWeights`). `squaredTermOfState`'s gradient in the positions,
    // along their tangents, and in the velocities, against central differences of the term along random directions
    // (the condition's backward test's form: a step of 1e-3, a thousandth of the slope). And the viewer moved - turned
    // and shifted - with both blocks seen from it again: the term the same to f32 rounding, as the file's header
    // argues and the gradient assumes.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var threaded: Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    var prng: Random.DefaultPrng = .init(67);
    const random: Random = prng.random();
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, threaded.io(), random)) orelse return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const m: *const rbt.Model = fleet.m;
    const d: *rbt.Data = &fleet.data[0];
    const dof_count: usize = m.dof_count;
    const width: usize = dynaflow.blockWidth(blocks.feature_count);
    const weights: dynaflow.SpaceWeights = .{
        .offsets = 1.0,
        .axes = 0.5,
        .velocities = 0.2,
        .angular_velocities = 0.1,
        .heights = 2.0,
        .up = 1.0,
        .root_position = 3.0,
        .root_axes = 1.5,
    };
    const number_weights: []f32 = try arena.alloc(f32, width);
    weights.perNumber(m.body_count, number_weights);
    const target: []f32 = try arena.alloc(f32, width);
    const rolled: []f32 = try arena.alloc(f32, width);
    const slope: []f32 = try arena.alloc(f32, width);
    const viewer: rbt.Pose = blocks.rootNow();
    dynaflow.targetBlock(fleet, 0, blocks.block_rule, blocks.block_scratch, viewer, 2, target);
    // The character moved off the viewer's pose: its positions along a random tangent.
    const direction: []f32 = try arena.alloc(f32, dof_count);
    for (direction) |*component| {
        component.* = random.floatNorm(f32);
    }
    rbt.integratePos(m, d.joint_positions, direction, 0.02);
    d.stage = .stale;
    rbt.forward(m, d);
    // The exact gradient.
    var adjoint: track.TrackingAdjointScratch = try .init(arena, m);
    const term_scratch: dynaflow.TermScratch = .{
        .block = blocks.block_scratch,
        .adjoint = &adjoint,
        .rolled = rolled,
        .rolled_gradient = slope,
    };
    const position_bar: []f32 = try arena.alloc(f32, dof_count);
    const velocity_bar: []f32 = try arena.alloc(f32, dof_count);
    const term: f32 = dynaflow.squaredTermOfState(
        fleet,
        0,
        blocks.block_rule,
        term_scratch,
        viewer,
        number_weights,
        target,
        position_bar,
        velocity_bar,
    );
    try expect(term > 0);
    // Central differences along random directions.
    const kept_positions: []const f32 = try arena.dupe(f32, d.joint_positions);
    const kept_velocities: []const f32 = try arena.dupe(f32, d.joint_velocities);
    const position_direction: []f32 = try arena.alloc(f32, dof_count);
    const velocity_direction: []f32 = try arena.alloc(f32, dof_count);
    const step: f32 = 1.0e-3;
    var worst_share: f64 = 0;
    var smallest_slope: f64 = floatMax(f64);
    for (0..3) |_| {
        for (position_direction, velocity_direction) |*along_positions, *along_velocities| {
            along_positions.* = random.floatNorm(f32);
            along_velocities.* = random.floatNorm(f32);
        }
        var exact_positions: f64 = 0;
        var exact_velocities: f64 = 0;
        for (position_bar, velocity_bar, position_direction, velocity_direction) |p_bar, v_bar, p_along, v_along| {
            exact_positions += @as(f64, p_bar) * p_along;
            exact_velocities += @as(f64, v_bar) * v_along;
        }
        var terms: [4]f64 = undefined;
        for ([_]f32{ step, -step }, 0..) |signed_step, side| {
            rbt.integratePos(m, d.joint_positions, position_direction, signed_step);
            d.stage = .stale;
            rbt.forward(m, d);
            terms[side] = blocks.termNow(viewer, number_weights, target, rolled, slope);
            @memcpy(d.joint_positions, kept_positions);
            for (d.joint_velocities, kept_velocities, velocity_direction) |*velocity, kept, along| {
                velocity.* = kept + signed_step * along;
            }
            d.stage = .stale;
            rbt.forward(m, d);
            terms[2 + side] = blocks.termNow(viewer, number_weights, target, rolled, slope);
            @memcpy(d.joint_velocities, kept_velocities);
        }
        d.stage = .stale;
        rbt.forward(m, d);
        const positions_slope: f64 = (terms[0] - terms[1]) / (2.0 * step);
        const velocities_slope: f64 = (terms[2] - terms[3]) / (2.0 * step);
        for ([_][2]f64{ .{ positions_slope, exact_positions }, .{ velocities_slope, exact_velocities } }) |pair| {
            const scale: f64 = @max(@abs(pair[0]), @abs(pair[1]));
            smallest_slope = @min(smallest_slope, scale);
            worst_share = @max(worst_share, @abs(pair[0] - pair[1]) / scale);
        }
    }
    // The viewer turned and shifted, both blocks seen from it again.
    const turn: Quat = quatFromNormAxisAngle(normalize3(vec(0.3, -0.8, 0.5)), 0.7);
    const moved_viewer: rbt.Pose = .{ .pos = viewer.pos + vec(0.4, -0.25, 0.1), .rot = qmul(viewer.rot, turn) };
    dynaflow.targetBlock(fleet, 0, blocks.block_rule, blocks.block_scratch, moved_viewer, 2, target);
    const moved_term: f32 = blocks.termNow(moved_viewer, number_weights, target, rolled, slope);
    const viewer_share: f32 = @abs(moved_term - term) / term;
    report.print("\n  DF1's term {d:.4}: the smallest slope {d:.3}, the worst difference {e:.2} of it; " ++
        "the viewer moved, {e:.2} of the term\n", .{ term, smallest_slope, worst_share, viewer_share });
    // The term is a mean over the block's numbers - some 4e-3 here - so its slopes are small; the f32 rounding of a
    // term over the step is some 2e-7 of slope, which the smallest slope must stand far above.
    try expect(smallest_slope > 1.0e-4);
    try expect(worst_share < 1.0e-3);
    try expect(viewer_share < 1.0e-5);
}
