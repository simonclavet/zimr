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
const dance = @import("robot_dance.zig");
const resident = @import("robot_track_resident.zig");
const robot_geno = @import("robot_geno.zig");
const dynaflow = @import("robot_dynaflow.zig");
const character_input = @import("character_input.zig");
const gradient = @import("robot_track_gradient.zig");
const learner = @import("robot_dynaflow_learner.zig");
const robot_critic = @import("robot_critic.zig");
const dynaflow_trainer = @import("robot_dynaflow_trainer.zig");
const robot_course = @import("robot_course.zig");
const robot_imaginer = @import("robot_imaginer.zig");
const robot_stream = @import("robot_stream.zig");
const compute_host = @import("compute_host.zig");
const kit_mlp = @import("kit_mlp.zig");
const zn_mlp = @import("gpu/zn_mlp.zig");
const zn = @import("zn");
const lab = @import("robot_lab.zig");
const codecs = @import("codecs.zig");
const mjcf = @import("mjcf.zig");
const robot_mjcf = @import("robot_mjcf.zig");
/// The asset table's files, the tests' (`test_assets` in build.zig): the night's DynaFlow+ players among them.
const assets = @import("assets");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Random = std.Random;
const Io = std.Io;
const CharacterInput = character_input.CharacterInput;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualDeep = std.testing.expectEqualDeep;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectError = std.testing.expectError;
const startsWith = std.mem.startsWith;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;
const testing_allocator = std.testing.allocator;
const indexOf = std.mem.indexOf;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;
const floatMax = zm.floatMax;
const qmul = zm.qmul;
const length3 = zm.length3;
const vec = zm.vec;
const normalize3 = zm.normalize3;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const Quat = zm.Quat;
const Vec = zm.Vec;
const dot3 = zm.dot3;
const _f64 = zm._f64;
const isFinite = zm.isFinite;
const nan = zm.nan;
const isNan = zm.isNan;
const inf = zm.inf;
const atan2Rad = zm.atan2Rad;
const splat = zm.splat;
const _f32 = zm._f32;
const _u32 = zm._u32;
const pow = zm.pow;
const pi = zm.pi;
const dot4 = zm.dot4;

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

    fn init(arena: Allocator, random: Random) !?GenoBlocks {
        const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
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
    var prng: Random.DefaultPrng = .init(61);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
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
    var prng: Random.DefaultPrng = .init(67);
    const random: Random = prng.random();
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, random)) orelse return error.SkipZigTest;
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
        null,
        position_bar,
        velocity_bar,
    ).total();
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

test "robot_dynaflow: the condition - the sites by hand, a dropped site zero, the empty mask's share (DF6)" {
    // Geno where the dance starts it, its condition now (0 decisions ahead) with every site given. By hand: each site's
    // height in the heading frame is its world height less the root's, and its distance across the floor and its speed
    // are the world's - a turn about the up moves none of them. The left hand dropped: its six numbers and its bit
    // zero, the others' bits 1. The default condition (4 decisions ahead) finite. And 10,000 masks (`MaskDraw`): the
    // share that gives no site within four standard deviations of 0.1 + 0.9 / 64, each site's within four of 0.45.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(71);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(blocks.task.imported.names) orelse
        return error.SkipZigTest;
    const condition: []f32 = try arena.alloc(f32, dynaflow.numbers_per_time);
    const now = [_]u32{0};
    const rule: dynaflow.BlockRule = blocks.block_rule;
    const scratch: dynaflow.BlockScratch = blocks.block_scratch;
    dynaflow.conditionInto(fleet, 0, rule, sites, scratch, &now, &.{dynaflow.every_site}, condition);
    const root: rbt.Pose = blocks.rootNow();
    const reference: track.State = blocks.block_scratch.reference.state;
    var worst_gap: f32 = 0;
    for (sites.bodies, 0..) |body, site| {
        const numbers: []const f32 = condition[6 * site ..][0..6];
        const offset: Vec = reference.positions[body] - root.pos;
        const velocity: Vec = reference.velocities[body];
        const across: f32 = @sqrt(numbers[0] * numbers[0] + numbers[1] * numbers[1]);
        const world_across: f32 = @sqrt(offset[0] * offset[0] + offset[1] * offset[1]);
        const speed: f32 = @sqrt(numbers[3] * numbers[3] + numbers[4] * numbers[4] + numbers[5] * numbers[5]);
        const world_speed: f32 = @sqrt(dot3(velocity, velocity));
        worst_gap = @max(worst_gap, @abs(numbers[2] - offset[2]));
        worst_gap = @max(worst_gap, @abs(across - world_across));
        worst_gap = @max(worst_gap, @abs(speed - world_speed));
        try expect(condition[6 * dynaflow.site_count + site] == 1);
    }
    try expect(worst_gap < 1.0e-5);
    var left_hand_dropped: dynaflow.SiteMask = dynaflow.every_site;
    left_hand_dropped[2] = false;
    dynaflow.conditionInto(fleet, 0, rule, sites, scratch, &now, &.{left_hand_dropped}, condition);
    for (condition[12..18]) |number| {
        try expect(number == 0);
    }
    for (left_hand_dropped, condition[6 * dynaflow.site_count ..]) |is_given, bit| {
        try expect(bit == @as(f32, if (is_given) 1 else 0));
    }
    const four_ahead = [_]u32{4};
    dynaflow.conditionInto(fleet, 0, rule, sites, scratch, &four_ahead, &.{dynaflow.every_site}, condition);
    for (condition) |number| {
        try expect(zm.isFinite(number));
    }
    // The masks.
    const draws: u32 = 10_000;
    const mask_rng: zn.Rng = .init(73);
    var none_given: u32 = 0;
    var given_counts: [dynaflow.site_count]u32 = @splat(0);
    for (0..draws) |index| {
        const mask: dynaflow.SiteMask = (dynaflow.MaskDraw{}).draw(mask_rng, @intCast(index));
        var any_given: bool = false;
        for (mask, &given_counts) |is_given, *count| {
            count.* += @intFromBool(is_given);
            any_given = any_given or is_given;
        }
        none_given += @intFromBool(!any_given);
    }
    const draw_count: f64 = @floatFromInt(draws);
    const none_share_expected: f64 = 0.1 + 0.9 / 64.0;
    const none_bound: f64 = 4.0 * @sqrt(none_share_expected * (1.0 - none_share_expected) / draw_count);
    const none_share: f64 = _f64(none_given) / draw_count;
    try expect(@abs(none_share - none_share_expected) < none_bound);
    const site_share_expected: f64 = 0.9 * 0.5;
    const site_bound: f64 = 4.0 * @sqrt(site_share_expected * (1.0 - site_share_expected) / draw_count);
    for (given_counts) |count| {
        const site_share: f64 = _f64(count) / draw_count;
        try expect(@abs(site_share - site_share_expected) < site_bound);
    }
    report.print("\n  DF6: the worst gap by hand {e:.2}; no site given in {d:.4} of the masks (expected {d:.4})\n", .{
        worst_gap,
        none_share,
        none_share_expected,
    });
}

test "robot_dynaflow: the chunk policy's row - at H = 1 and t = 1 today's goal and state, to the bit; its draws" {
    // The chunk policy's row (dynaflow_plan.md 5.3) holds today's policy's: a chunk of one decision at flow time 1 has
    // X_t = X_1 = the goal, number for number, and the state's features; its condition and its action before are the
    // ones given. By hand: t = 1 reads [sin pi, cos pi, sin 2 pi, ..] = [0, -1, 0, 1, 0, 1] and d = 0 reads
    // [0, 1, 0, 1, 0, 1]. Three decisions at flow times 0, 1/2 and 1: the first block the noise, the last X_1's,
    // the middle their mean - each to the bit. And the window's noise over 64 characters' first two chunks: its mean
    // and variance within four deviations of N(0, 1)'s, and the correlations of a character's two chunks, and of two
    // characters' first, within four of 0.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(79);
    const random: Random = prng.random();
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, random)) orelse return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const rule: dynaflow.BlockRule = blocks.block_rule;
    const scratch: dynaflow.BlockScratch = blocks.block_scratch;
    const feature_count: usize = blocks.feature_count;
    const action_before: []f32 = try arena.alloc(f32, fleet.action_width);
    for (action_before) |*number| {
        number.* = random.floatNorm(f32);
    }
    const condition: []f32 = try arena.alloc(f32, dynaflow.numbers_per_time);
    for (condition) |*number| {
        number.* = random.float(f32);
    }
    const one: dynaflow.ChunkLayout = .{
        .decisions = 1,
        .feature_count = feature_count,
        .condition_width = dynaflow.numbers_per_time,
        .action_width = fleet.action_width,
    };
    const goal: []f32 = try arena.alloc(f32, dynaflow.blockWidth(feature_count));
    const state: []f32 = try arena.alloc(f32, feature_count);
    resident.supertrackFeaturesInto(fleet, 0, blocks.feature_rule, blocks.feature_scratch, goal, state);
    const viewer: rbt.Pose = blocks.rootNow();
    const clean: []f32 = try arena.alloc(f32, one.chunkWidth());
    const noise: []f32 = try arena.alloc(f32, one.chunkWidth());
    dynaflow.targetChunk(fleet, 0, rule, scratch, viewer, clean);
    const noise_rng: zn.Rng = .init(83);
    dynaflow.WindowDraw.noiseInto(noise_rng, 0, 0, 0, noise);
    const row: []f32 = try arena.alloc(f32, one.inputWidth());
    const flow: dynaflow.FlowPart = .{ .noise = noise, .clean = clean, .times = &.{1} };
    dynaflow.chunkRowInto(fleet, 0, rule, scratch, one, flow, condition, action_before, row);
    try expectEqualSlices(f32, goal, row[0..one.chunkWidth()]);
    try expectEqualSlices(f32, condition, row[one.conditionAt()..one.stateAt()]);
    try expectEqualSlices(f32, state, row[one.stateAt()..one.actionBeforeAt()]);
    try expectEqualSlices(f32, action_before, row[one.actionBeforeAt()..]);
    const times_by_hand = [_]f32{ 0, -1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 };
    for (times_by_hand, row[one.timesAt()..one.conditionAt()]) |by_hand, number| {
        try expect(@abs(number - by_hand) < 1.0e-6);
    }
    // Three decisions, each block at its own flow time.
    const block_width: usize = dynaflow.blockWidth(feature_count);
    const chunk_width: usize = 3 * block_width;
    const chunk: []f32 = try arena.alloc(f32, chunk_width);
    const chunk_noise: []f32 = try arena.alloc(f32, chunk_width);
    const point: []f32 = try arena.alloc(f32, chunk_width);
    dynaflow.targetChunk(fleet, 0, rule, scratch, viewer, chunk);
    dynaflow.WindowDraw.noiseInto(noise_rng, 0, 0, 1, chunk_noise);
    dynaflow.flowPointInto(chunk_noise, chunk, &.{ 0, 0.5, 1 }, point);
    try expectEqualSlices(f32, chunk_noise[0..block_width], point[0..block_width]);
    try expectEqualSlices(f32, chunk[2 * block_width ..], point[2 * block_width ..]);
    const middle: []const f32 = point[block_width .. 2 * block_width];
    for (middle, chunk_noise[block_width .. 2 * block_width], chunk[block_width .. 2 * block_width]) |at, n, c| {
        try expect(at == (n + c) / 2);
    }
    // The window's noise.
    const rng: zn.Rng = .init(89);
    const first_chunk: []f32 = try arena.alloc(f32, chunk_width);
    const second_chunk: []f32 = try arena.alloc(f32, chunk_width);
    const neighbour_chunk: []f32 = try arena.alloc(f32, chunk_width);
    var sum: f64 = 0;
    var sum_squares: f64 = 0;
    var chunks_products: f64 = 0;
    var neighbours_products: f64 = 0;
    const characters: u32 = 64;
    for (0..characters) |character| {
        const drawn: u32 = @intCast(character);
        dynaflow.WindowDraw.noiseInto(rng, 7, drawn, 0, first_chunk);
        dynaflow.WindowDraw.noiseInto(rng, 7, drawn, 1, second_chunk);
        dynaflow.WindowDraw.noiseInto(rng, 7, drawn + characters, 0, neighbour_chunk);
        for (first_chunk, second_chunk, neighbour_chunk) |first_number, second_number, neighbour_number| {
            const first: f64 = first_number;
            const second: f64 = second_number;
            const neighbour: f64 = neighbour_number;
            sum += first + second;
            sum_squares += first * first + second * second;
            chunks_products += first * second;
            neighbours_products += first * neighbour;
        }
    }
    const pairs: f64 = _f64(characters) * _f64(chunk_width);
    const mean: f64 = sum / (2 * pairs);
    const variance: f64 = sum_squares / (2 * pairs) - mean * mean;
    try expect(@abs(mean) < 4 / @sqrt(2 * pairs));
    try expect(@abs(variance - 1) < 4 * @sqrt(2 / (2 * pairs)));
    try expect(@abs(chunks_products / pairs) < 4 / @sqrt(pairs));
    try expect(@abs(neighbours_products / pairs) < 4 / @sqrt(pairs));
}

/// ONE CHUNK ROLLED THROUGH THE FLEET's OWN STEP with the chunk's terms measuring each decision's end
/// (`dynaflow.ChunkTerms`, `track.StepRecording.tracking_measure`), from a saved start: the choices blended into the
/// action before at `shares` (`rbt.givenAtDecision`), each decision's term kept in `window`'s row. Returns the
/// objective, the terms discounted from the chunk's first decision - no survival - in f64.
const ChunkRoll = struct {
    fleet: *track.Fleet,
    terms: *dynaflow.ChunkTerms,
    window: *gradient.Window,
    start: *const rbt.State,
    start_clock: rbt.ReferenceClock,
    start_applied: []const f32,
    shares: track.DecisionShares,
    discount: f32,
    given: []f32,

    fn objective(roll: ChunkRoll, choices: []const f32) !f64 {
        const fleet: *track.Fleet = roll.fleet;
        const width: usize = fleet.action_width;
        const joint_numbers: usize = rbt.actionSize(fleet.m);
        const d: *rbt.Data = &fleet.data[0];
        roll.start.restore(d);
        d.stage = .stale;
        rbt.forward(fleet.m, d);
        @memcpy(fleet.applied_actions[0..width], roll.start_applied);
        fleet.placePlayhead(0, roll.start_clock.head);
        fleet.placements[0] = roll.start_clock.placement;
        fleet.blends[0] = roll.start_clock.blend;
        @memset(roll.given, 0);
        roll.window.begin();
        roll.terms.startChunk(0);
        var total: f64 = 0;
        var weight: f64 = 1;
        for (0..roll.terms.decisions) |decision| {
            const chosen: []const f32 = choices[decision * width ..][0..width];
            roll.window.keepChoice(decision, 0, .{
                .policy_alone = chosen,
                .chosen = chosen,
                .given_before = roll.given,
                .goal = &.{},
                .state = &.{},
            });
            for (roll.given, chosen, 0..) |*given, choice, number| {
                given.* = rbt.givenAtDecision(choice, given.*, roll.shares.of(number, joint_numbers));
            }
            var recording: track.StepRecording = roll.window.recordingOf(decision);
            recording.tracking_measure = roll.terms.measure();
            fleet.recording = recording;
            _ = fleet.step(roll.given);
            fleet.recording = null;
            roll.terms.advance();
            try expect(!fleet.dones[0]);
            roll.window.keepEnds(decision, fleet.dones);
            total += weight * roll.window.tracking[roll.window.rowOf(decision, 0)];
            weight *= roll.discount;
        }
        return total;
    }
};

/// ONE CHUNK ROLLED AS `ChunkRoll` ROLLS IT, A KNOWN VALUE OF THE STATE STANDING IN FOR THE CRITIC (robotgpu_plan.md
/// v9's D30a): V = sum_i w_i qvel_i^2 / 2, w `value_slope` - its gradient w_i qvel_i in the velocities, none in the
/// positions, another at every state, so a walk that read another decision's would be seen - read at each decision's
/// start and kept in the window (`gradient.Window.keepStartValues`, the gradient through `value_gradient`), and read
/// at the window's end (`end_value`, its gradient in `end_gradient`). Returns the lambda-return over the chunk - no
/// survival - in f64:
///
///     G_(N-1) = T_(N-1) + discount V_N        G_k = T_k + discount ((1 - lambda) V_(k+1) + lambda G_(k+1))
const ValuedChunkRoll = struct {
    roll: ChunkRoll,
    value_slope: []const f32,
    no_slope: []const f32,
    value_gradient: []f32,
    end_gradient: []f32,
    lambda: f32,
    end_value: *f32,

    fn valueOf(slope: []const f32, d: *const rbt.Data, out_gradient: []f32) f32 {
        var value: f32 = 0;
        for (slope, d.joint_velocities[0..slope.len], out_gradient) |weight, velocity, *slope_there| {
            value += 0.5 * weight * velocity * velocity;
            slope_there.* = weight * velocity;
        }
        return value;
    }

    fn lambdaReturn(valued: ValuedChunkRoll, choices: []const f32) !f64 {
        const roll: ChunkRoll = valued.roll;
        const fleet: *track.Fleet = roll.fleet;
        const width: usize = fleet.action_width;
        const joint_numbers: usize = rbt.actionSize(fleet.m);
        const d: *rbt.Data = &fleet.data[0];
        roll.start.restore(d);
        d.stage = .stale;
        rbt.forward(fleet.m, d);
        @memcpy(fleet.applied_actions[0..width], roll.start_applied);
        fleet.placePlayhead(0, roll.start_clock.head);
        fleet.placements[0] = roll.start_clock.placement;
        fleet.blends[0] = roll.start_clock.blend;
        @memset(roll.given, 0);
        roll.window.begin();
        roll.terms.startChunk(0);
        const decisions: usize = roll.terms.decisions;
        var start_values: [8]f32 = undefined;
        for (0..decisions) |decision| {
            const start_value: f32 = valueOf(valued.value_slope, d, valued.value_gradient);
            start_values[decision] = start_value;
            roll.window.keepStartValues(decision, &[_]f32{start_value}, valued.no_slope, valued.value_gradient);
            const chosen: []const f32 = choices[decision * width ..][0..width];
            roll.window.keepChoice(decision, 0, .{
                .policy_alone = chosen,
                .chosen = chosen,
                .given_before = roll.given,
                .goal = &.{},
                .state = &.{},
            });
            for (roll.given, chosen, 0..) |*given, choice, number| {
                given.* = rbt.givenAtDecision(choice, given.*, roll.shares.of(number, joint_numbers));
            }
            var recording: track.StepRecording = roll.window.recordingOf(decision);
            recording.tracking_measure = roll.terms.measure();
            fleet.recording = recording;
            _ = fleet.step(roll.given);
            fleet.recording = null;
            roll.terms.advance();
            try expect(!fleet.dones[0]);
            roll.window.keepEnds(decision, fleet.dones);
        }
        const end_value: f32 = valueOf(valued.value_slope, d, valued.end_gradient);
        valued.end_value.* = end_value;
        const discount: f64 = roll.discount;
        const lambda: f64 = valued.lambda;
        var still_to_come: f64 = end_value;
        var decision: usize = decisions;
        while (decision > 0) {
            decision -= 1;
            const tracking: f64 = roll.window.tracking[roll.window.rowOf(decision, 0)];
            const is_last: bool = decision + 1 == decisions;
            const value_after: f64 = if (is_last) end_value else start_values[decision + 1];
            const blended: f64 = if (is_last) value_after else (1 - lambda) * value_after + lambda * still_to_come;
            still_to_come = tracking + discount * blended;
        }
        return still_to_come;
    }
};

test "robot_dynaflow: the chunk's terms where the step measures - T = beta - l, its slope in the choices (DF4)" {
    // Geno lifted 10 cm off the dance's floor - in flight for the chunk's three decisions, so no contact row appears or
    // leaves and the differences are of a smooth function, and under SuperMimic's fall height, so nothing ends. One
    // chunk of random choices rolled through the fleet's own step with the chunk's terms measuring (`ChunkRoll`).
    // THE PLUMBING, to the bit: each decision's row holds beta - l, l the squared term of the character where the step
    // left it, against its X_1 block for that decision, seen from the chunk's viewer. THE GRADIENT: the window's walk
    // back (`Window.backward`) against central differences of the objective rolled again, along random directions in
    // every choice at once, extrapolated from h and 3h - beta 0 and no survival there, so the objective is the terms
    // alone, -sum gamma^k l_k, which f32 resolves (beta 4.5 would round the differences away).
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    d.joint_positions[2] += 0.1;
    d.stage = .stale;
    rbt.forward(m, d);
    var prng: Random.DefaultPrng = .init(103);
    const random: Random = prng.random();
    const feature_count: usize = track.localSize(m.body_count);
    const mean: []f32 = try arena.alloc(f32, feature_count);
    const spread: []f32 = try arena.alloc(f32, feature_count);
    for (mean, spread) |*middle, *width| {
        middle.* = 0.1 * random.floatNorm(f32);
        width.* = 0.5 + random.float(f32);
    }
    const rule: dynaflow.BlockRule = .{
        .normalizer = .{ .mean = mean, .spread = spread },
        .root_target = true,
        .decision_steps = 2,
    };
    const decisions: usize = 3;
    const root_weights: dynaflow.SpaceWeights = .{ .root_position = 2 };
    var terms: dynaflow.ChunkTerms = try .init(arena, fleet, rule, root_weights, dynaflow.no_aux, 4.5, decisions);
    const width: usize = fleet.action_width;
    const window_sizes: gradient.Sizes = .{
        .characters = 1,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = 1,
    };
    const discount: f32 = 0.983;
    const window_options: gradient.Options = .{
        .decisions = decisions,
        .discount = discount,
        .counts_survival = false,
    };
    var window: gradient.Window = try .init(arena, m, window_sizes, window_options);
    defer window.deinit();
    var start: rbt.State = try .init(arena, m);
    start.save(d);
    const roll: ChunkRoll = .{
        .fleet = fleet,
        .terms = &terms,
        .window = &window,
        .start = &start,
        .start_clock = fleet.clockOf(0),
        .start_applied = try arena.dupe(f32, fleet.applied_actions[0..width]),
        .shares = .{ .offsets = 0.25, .stiffnesses = 0.5 },
        .discount = discount,
        .given = try arena.alloc(f32, width),
    };
    const choice_count: usize = decisions * width;
    const choices: []f32 = try arena.alloc(f32, choice_count);
    for (choices, 0..) |*number, index| {
        const is_offset: bool = index % width < rbt.actionSize(m);
        number.* = (if (is_offset) @as(f32, 0.5) else 0.3) * random.floatNorm(f32);
    }
    // The plumbing: each row against its term measured again where the step left the character - the last decision's
    // here, the earlier ones' in the roll's own checks below.
    _ = try roll.objective(choices);
    const block_width: usize = dynaflow.blockWidth(feature_count);
    const rolled: []f32 = try arena.alloc(f32, block_width);
    const slope: []f32 = try arena.alloc(f32, block_width);
    const last_target: []const f32 = terms.chunkOf(0)[(decisions - 1) * block_width ..][0..block_width];
    dynaflow.rolledBlock(fleet, 0, rule, terms.scratch.block, terms.viewers[0], rolled);
    const last_term: f32 = dynaflow.squaredTerm(terms.number_weights, rolled, last_target, slope);
    try expect(window.tracking[window.rowOf(decisions - 1, 0)] == 4.5 - last_term);
    try expect(last_term > 0);
    // The gradient, beta at 0.
    terms.beta = 0;
    const unperturbed: f64 = try roll.objective(choices);
    try window.backward(fleet, roll.shares, null);
    const exact_gradient: []f32 = try arena.dupe(f32, window.gradients);
    const direction: []f32 = try arena.alloc(f32, choice_count);
    const moved: []f32 = try arena.alloc(f32, choice_count);
    const step_size: f32 = 1.0e-2;
    var worst_gap: f64 = 0;
    var largest_slope: f64 = 0;
    for (0..2) |_| {
        var square_sum: f64 = 0;
        for (direction) |*component| {
            component.* = random.floatNorm(f32);
            square_sum += component.* * component.*;
        }
        var exact: f64 = 0;
        for (direction, exact_gradient) |*component, gradient_number| {
            component.* /= @floatCast(@sqrt(square_sum));
            exact += component.* * gradient_number;
        }
        var central: [2]f64 = undefined;
        for (&central, [2]f32{ step_size, 3 * step_size }) |*one, size| {
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice + size * component;
            }
            const ahead: f64 = try roll.objective(moved);
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice - size * component;
            }
            const behind: f64 = try roll.objective(moved);
            one.* = (ahead - behind) / (2 * size);
        }
        const difference: f64 = (9 * central[0] - central[1]) / 8;
        worst_gap = @max(worst_gap, @abs(difference - exact));
        largest_slope = @max(largest_slope, @abs(difference));
        report.print("\n  DF4: exact {d:.6}, difference {d:.6}; objective {d:.6}", .{ exact, difference, unperturbed });
    }
    try expect(largest_slope > 1.0e-5);
    try expect(worst_gap <= 5.0e-3 * largest_slope);
}

test "robot_dynaflow: the lambda-return's walk - against differences of G_0, V read again where it moved (D30a)" {
    // DF4's chunk - Geno 10 cm off the dance's floor, in flight for its three decisions, beta 0, no survival - with the
    // critic stood in for by a known value of the state, V = sum_i w_i qvel_i^2 / 2 (`ValuedChunkRoll`): read at each
    // decision's start and at the window's end, its gradient another at each. THE WALK at lambda a half
    // (`gradient.Options.policy_lambda`), the value's gradient joining each decision's end (`Window.backwardPiece`),
    // against central differences of the lambda-return G_0 rolled again - V read again where the choices moved the
    // character - along random directions in every choice at once, extrapolated from h and 3h. THEN EACH DECISION's OWN
    // RETURN: the walk's row k times 1 / (discount lambda)^k (`Window.takeOutHorizonDecay`), to the bit.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    d.joint_positions[2] += 0.1;
    d.stage = .stale;
    rbt.forward(m, d);
    var prng: Random.DefaultPrng = .init(107);
    const random: Random = prng.random();
    const feature_count: usize = track.localSize(m.body_count);
    const mean: []f32 = try arena.alloc(f32, feature_count);
    const spread: []f32 = try arena.alloc(f32, feature_count);
    for (mean, spread) |*middle, *width| {
        middle.* = 0.1 * random.floatNorm(f32);
        width.* = 0.5 + random.float(f32);
    }
    const rule: dynaflow.BlockRule = .{
        .normalizer = .{ .mean = mean, .spread = spread },
        .root_target = true,
        .decision_steps = 2,
    };
    const decisions: usize = 3;
    const root_weights: dynaflow.SpaceWeights = .{ .root_position = 2 };
    var terms: dynaflow.ChunkTerms = try .init(arena, fleet, rule, root_weights, dynaflow.no_aux, 0, decisions);
    const width: usize = fleet.action_width;
    const window_sizes: gradient.Sizes = .{
        .characters = 1,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = 1,
    };
    const discount: f32 = 0.983;
    const lambda: f32 = 0.5;
    const window_options: gradient.Options = .{
        .decisions = decisions,
        .discount = discount,
        .counts_survival = false,
        .policy_lambda = lambda,
    };
    var window: gradient.Window = try .init(arena, m, window_sizes, window_options);
    defer window.deinit();
    var start: rbt.State = try .init(arena, m);
    start.save(d);
    const dof_count: usize = m.dof_count;
    const value_slope: []f32 = try arena.alloc(f32, dof_count);
    for (value_slope) |*slope| {
        slope.* = 0.05 * random.floatNorm(f32);
    }
    const no_slope: []f32 = try arena.alloc(f32, dof_count);
    @memset(no_slope, 0);
    var end_value: f32 = 0;
    const valued: ValuedChunkRoll = .{
        .roll = .{
            .fleet = fleet,
            .terms = &terms,
            .window = &window,
            .start = &start,
            .start_clock = fleet.clockOf(0),
            .start_applied = try arena.dupe(f32, fleet.applied_actions[0..width]),
            .shares = .{ .offsets = 0.25, .stiffnesses = 0.5 },
            .discount = discount,
            .given = try arena.alloc(f32, width),
        },
        .value_slope = value_slope,
        .no_slope = no_slope,
        .value_gradient = try arena.alloc(f32, dof_count),
        .end_gradient = try arena.alloc(f32, dof_count),
        .lambda = lambda,
        .end_value = &end_value,
    };
    const choice_count: usize = decisions * width;
    const choices: []f32 = try arena.alloc(f32, choice_count);
    for (choices, 0..) |*number, index| {
        const is_offset: bool = index % width < rbt.actionSize(m);
        number.* = (if (is_offset) @as(f32, 0.5) else 0.3) * random.floatNorm(f32);
    }
    const unperturbed: f64 = try valued.lambdaReturn(choices);
    try expect(window.walksLambdaReturn());
    const end_values: gradient.EndValues = .{
        .values = &[_]f32{end_value},
        .positions = no_slope,
        .velocities = valued.end_gradient,
    };
    try window.backward(fleet, valued.roll.shares, end_values);
    const exact_gradient: []f32 = try arena.dupe(f32, window.gradients);
    const direction: []f32 = try arena.alloc(f32, choice_count);
    const moved: []f32 = try arena.alloc(f32, choice_count);
    const step_size: f32 = 1.0e-2;
    var worst_gap: f64 = 0;
    var largest_slope: f64 = 0;
    for (0..2) |_| {
        var square_sum: f64 = 0;
        for (direction) |*component| {
            component.* = random.floatNorm(f32);
            square_sum += component.* * component.*;
        }
        var exact: f64 = 0;
        for (direction, exact_gradient) |*component, gradient_number| {
            component.* /= @floatCast(@sqrt(square_sum));
            exact += component.* * gradient_number;
        }
        var central: [2]f64 = undefined;
        for (&central, [2]f32{ step_size, 3 * step_size }) |*one, size| {
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice + size * component;
            }
            const ahead: f64 = try valued.lambdaReturn(moved);
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice - size * component;
            }
            const behind: f64 = try valued.lambdaReturn(moved);
            one.* = (ahead - behind) / (2 * size);
        }
        const difference: f64 = (9 * central[0] - central[1]) / 8;
        worst_gap = @max(worst_gap, @abs(difference - exact));
        largest_slope = @max(largest_slope, @abs(difference));
        report.print("\n  D30a: exact {d:.6}, difference {d:.6}; G_0 {d:.6}", .{ exact, difference, unperturbed });
    }
    try expect(largest_slope > 1.0e-5);
    try expect(worst_gap <= 5.0e-3 * largest_slope);
    // Each decision's own return: the walk's rows, rolled and walked again as they were, then divided.
    _ = try valued.lambdaReturn(choices);
    try window.backward(fleet, valued.roll.shares, end_values);
    const walked: []f32 = try arena.dupe(f32, window.gradients);
    window.takeOutHorizonDecay();
    var moved_rows: usize = 0;
    for (0..decisions) |decision| {
        const undecayed: f32 = 1 / pow(discount * lambda, _f32(decision));
        const row: usize = window.rowOf(decision, 0);
        const was: []const f32 = walked[row * width ..][0..width];
        const now: []const f32 = window.gradients[row * width ..][0..width];
        for (was, now) |before, after| {
            try expect(after == before * undecayed);
            if (after != 0) {
                moved_rows += 1;
            }
        }
    }
    try expect(moved_rows > 0);
}

test "robot_dynaflow: the aux terms alone - world positions, hips' velocity, feet's slip, against differences (DF4)" {
    // Geno where the dance's frame 120 stands him, his own task's feet named (`robot_geno.tracking_task`), moved along
    // a random tangent and given random joint velocities: the bodies off the reference's, the feet that touch the
    // floor sliding. Each term alone (`AuxWeights`, the others at 0): its gradient - added into the bodies' cotangents
    // (`auxTermsOfState`) and walked through the tree (`rbt.bodyStatesBackward`) - against central differences of the
    // term along random directions in the positions, along their tangents, and in the velocities (the squared term's
    // test's form). Which feet touch is read, never differentiated: no foot's lowest point stands within 5 mm of the
    // 12 mm rule, out of the steps' reach, so the same feet touch at every point the differences take.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .task = robot_geno.tracking_task,
        .body_names = task.imported.names,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    fleet.referenceAt(&task.clip, 0);
    // What the world positions term aims at: the reference's bodies.
    const aimed_at: []const Vec = fleet.reference.state.positions;
    const feet: []const bool = fleet.contact_exempt;
    const d: *rbt.Data = &fleet.data[0];
    const dof_count: usize = m.dof_count;
    var prng: Random.DefaultPrng = .init(131);
    const random: Random = prng.random();
    const moved_along: []f32 = try arena.alloc(f32, dof_count);
    for (moved_along, d.joint_velocities) |*component, *velocity| {
        component.* = random.floatNorm(f32);
        velocity.* += 0.5 * random.floatNorm(f32);
    }
    rbt.integratePos(m, d.joint_positions, moved_along, 0.01);
    // Lowered 5 mm: the left foot's two bodies at 2 and 5 mm, well under the rule; the right's at 21 and 26, over it.
    d.joint_positions[2] -= 0.005;
    d.stage = .stale;
    rbt.forward(m, d);
    var simulated: track.State = try .init(arena, m.body_count);
    track.stateOf(m, d, &simulated);
    // The feet that touch, and the nearest any foot stands to the rule.
    const contact_rule: track.QualityRule = .{};
    var touching: u32 = 0;
    var nearest_to_rule: f32 = floatMax(f32);
    for (feet, simulated.lowest) |is_foot, lowest| {
        if (!is_foot) {
            continue;
        }
        touching += @intFromBool(lowest < contact_rule.contact_height);
        nearest_to_rule = @min(nearest_to_rule, @abs(lowest - contact_rule.contact_height));
    }
    try expect(touching >= 1);
    try expect(nearest_to_rule > 0.005);
    var adjoint: track.TrackingAdjointScratch = try .init(arena, m);
    const thrown_away: rbt.BodyStateCotangents = try .init(arena, m.body_count);
    const position_bar: []f32 = try arena.alloc(f32, dof_count);
    const velocity_bar: []f32 = try arena.alloc(f32, dof_count);
    const kept_positions: []const f32 = try arena.dupe(f32, d.joint_positions);
    const kept_velocities: []const f32 = try arena.dupe(f32, d.joint_velocities);
    const position_direction: []f32 = try arena.alloc(f32, dof_count);
    const velocity_direction: []f32 = try arena.alloc(f32, dof_count);
    const alone = [_]dynaflow.AuxWeights{
        .{ .world_positions = 1, .root_velocity = 0, .feet_slip = 0, .choice_rate = 0 },
        .{ .world_positions = 0, .root_velocity = 1, .feet_slip = 0, .choice_rate = 0 },
        .{ .world_positions = 0, .root_velocity = 1, .root_velocity_bound = 0.5, .feet_slip = 0, .choice_rate = 0 },
        .{ .world_positions = 0, .root_velocity = 0, .feet_slip = 1, .choice_rate = 0 },
    };
    const names = [_][]const u8{ "world positions", "hips' velocity", "hips' velocity, eased", "feet's slip" };
    const step: f32 = 1.0e-3;
    for (alone, names) |weights, name| {
        const aux: dynaflow.StateAux = .{
            .aimed_positions = aimed_at,
            .root = fleet.root,
            .aimed_root_velocity = fleet.reference.state.velocities[fleet.root],
            .feet = feet,
            .weights = weights,
        };
        adjoint.bodies.clear();
        const value: f32 = dynaflow.auxTermsOfState(simulated, aux, adjoint.bodies).total();
        rbt.bodyStatesBackward(m, d, adjoint.bodies, &adjoint.tree, position_bar, velocity_bar);
        try expect(value > 0);
        var worst_share: f64 = 0;
        var smallest_slope: f64 = floatMax(f64);
        var slopes_compared: u32 = 0;
        for (0..2) |_| {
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
            var sides: [4]f64 = undefined;
            for ([_]f32{ step, -step }, 0..) |signed_step, side| {
                rbt.integratePos(m, d.joint_positions, position_direction, signed_step);
                d.stage = .stale;
                rbt.forward(m, d);
                track.stateOf(m, d, &simulated);
                sides[side] = dynaflow.auxTermsOfState(simulated, aux, thrown_away).total();
                @memcpy(d.joint_positions, kept_positions);
                for (d.joint_velocities, kept_velocities, velocity_direction) |*velocity, kept, along| {
                    velocity.* = kept + signed_step * along;
                }
                d.stage = .stale;
                rbt.forward(m, d);
                track.stateOf(m, d, &simulated);
                sides[2 + side] = dynaflow.auxTermsOfState(simulated, aux, thrown_away).total();
                @memcpy(d.joint_velocities, kept_velocities);
            }
            d.stage = .stale;
            rbt.forward(m, d);
            track.stateOf(m, d, &simulated);
            const positions_slope: f64 = (sides[0] - sides[1]) / (2.0 * step);
            const velocities_slope: f64 = (sides[2] - sides[3]) / (2.0 * step);
            for ([_][2]f64{ .{ positions_slope, exact_positions }, .{ velocities_slope, exact_velocities } }) |pair| {
                // A term the direction cannot move - the world positions along the velocities, the hips' velocity along
                // the positions - is 0 both ways, to the f32 rounding of the term over the step (3e-6 and 5e-6 seen).
                const scale: f64 = @max(@abs(pair[0]), @abs(pair[1]));
                if (scale < 1.0e-5) {
                    continue;
                }
                slopes_compared += 1;
                smallest_slope = @min(smallest_slope, scale);
                worst_share = @max(worst_share, @abs(pair[0] - pair[1]) / scale);
            }
        }
        report.print("\n  DF4 aux, the {s} alone: {d:.5} ({d} foot bodies touching, the nearest {d:.1} mm from the " ++
            "rule); the smallest slope {d:.4}, the worst difference {e:.2} of it", .{
            name,
            value,
            touching,
            1000 * nearest_to_rule,
            smallest_slope,
            worst_share,
        });
        // Both draws moved each term, along the positions or the velocities.
        try expect(slopes_compared >= 2);
        try expect(smallest_slope > 1.0e-3);
        try expect(worst_share < 1.0e-3);
    }
}

/// A WINDOW OF TWO CHUNKS TAKEN AGAIN FROM ONE START (the DF4 aux test's): the chunk's terms measuring where the
/// fleet's step does, a chunk begun every H decisions, the rate's choice before the window given - and the window's
/// objective with survival, N4a's (robot_geno.zig's `SurvivalProbe`): J = sum_k c_k gamma^k T_k + c_n gamma^n V, c_k
/// the survival before decision k and V the value a character alive at the end is credited, held at the unperturbed
/// window's (`gradient.Window.aliveValue`).
const SurvivalChunkRoll = struct {
    fleet: *track.Fleet,
    terms: *dynaflow.ChunkTerms,
    window: *gradient.Window,
    start: *const rbt.State,
    start_clock: rbt.ReferenceClock,
    start_applied: []const f32,
    shares: track.DecisionShares,
    discount: f32,
    given: []f32,
    choice_before: []const f32,
    alive_value: f32,

    fn objective(roll: SurvivalChunkRoll, choices: []const f32) !f64 {
        const fleet: *track.Fleet = roll.fleet;
        const width: usize = fleet.action_width;
        const joint_numbers: usize = rbt.actionSize(fleet.m);
        const d: *rbt.Data = &fleet.data[0];
        roll.start.restore(d);
        d.stage = .stale;
        rbt.forward(fleet.m, d);
        @memcpy(fleet.applied_actions[0..width], roll.start_applied);
        fleet.placePlayhead(0, roll.start_clock.head);
        fleet.placements[0] = roll.start_clock.placement;
        fleet.blends[0] = roll.start_clock.blend;
        @memset(roll.given, 0);
        // The choice before the window, which the window's first rate pairs with.
        roll.terms.forget(0);
        roll.terms.choose(0, roll.choice_before);
        roll.terms.beginWindow();
        roll.window.begin();
        var total: f64 = 0;
        var alive: f64 = 1;
        var discounted: f64 = 1;
        for (0..roll.window.options.decisions) |decision| {
            if (decision % roll.terms.decisions == 0) {
                roll.terms.startChunk(0);
            }
            const chosen: []const f32 = choices[decision * width ..][0..width];
            roll.terms.choose(0, chosen);
            roll.window.keepChoice(decision, 0, .{
                .policy_alone = chosen,
                .chosen = chosen,
                .given_before = roll.given,
                .goal = &.{},
                .state = &.{},
            });
            for (roll.given, chosen, 0..) |*given, choice, number| {
                given.* = rbt.givenAtDecision(choice, given.*, roll.shares.of(number, joint_numbers));
            }
            var recording: track.StepRecording = roll.window.recordingOf(decision);
            recording.tracking_measure = roll.terms.measure();
            fleet.recording = recording;
            _ = fleet.step(roll.given);
            fleet.recording = null;
            roll.terms.advance();
            try expect(!fleet.dones[0]);
            roll.window.keepEnds(decision, fleet.dones);
            const row: usize = roll.window.rowOf(decision, 0);
            total += alive * discounted * roll.window.tracking[row];
            alive *= 1 - roll.window.termination[row];
            discounted *= roll.discount;
        }
        total += alive * discounted * roll.alive_value;
        return total;
    }
};

test "robot_dynaflow: the chunk's objective with the aux terms and survival - its slope is its gradient (DF4)" {
    // N4a's survival test's form (robot_geno.zig) on the chunk's terms. Geno lifted 0.29 m off the dance's floor - past
    // SuperMimic's fall height, so the soft termination is at work and every survival weight with it - and in flight,
    // where no contact row appears or leaves. Two chunks of three decisions of random choices; the aux terms on, the
    // rate and his body's effort weighed so that their slopes are of the others' order; a choice before the window, so
    // that the rate counts at both seams - the window's first decision and the second chunk's. The window's walk back,
    // what his body spends walked with it (`ChunkTerms.effortPrice`) and the rate's own gradient added at each
    // decision's survival and discount (`ChunkTerms.addRateGradients`), against central differences of the objective
    // taken again (`SurvivalChunkRoll`) along random directions in every choice at once, extrapolated from h and 3h -
    // at N4a's step and bar.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    m.opt.constraint_inertia = .reference_pose;
    m.opt.solver.max_iterations = 100;
    m.opt.solver.line_search_iterations = 50;
    m.opt.solver.tolerance = 1.0e-10;
    var task_options: track.Task = .{};
    task_options.gains.max_acceleration = 1.0e6;
    const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .action_filter = 0.8,
        .stiffness_filter = 0.6,
        .task = task_options,
    });
    defer fleet.deinit();
    fleet.startAt(0, 0, 120);
    const d: *rbt.Data = &fleet.data[0];
    d.joint_positions[2] += 0.29;
    d.stage = .stale;
    rbt.forward(m, d);
    var prng: Random.DefaultPrng = .init(137);
    const random: Random = prng.random();
    const feature_count: usize = track.localSize(m.body_count);
    const mean: []f32 = try arena.alloc(f32, feature_count);
    const spread: []f32 = try arena.alloc(f32, feature_count);
    for (mean, spread) |*middle, *width| {
        middle.* = 0.1 * random.floatNorm(f32);
        width.* = 0.5 + random.float(f32);
    }
    const rule: dynaflow.BlockRule = .{
        .normalizer = .{ .mean = mean, .spread = spread },
        .root_target = true,
        .decision_steps = 2,
    };
    const chunk_decisions: usize = 3;
    const aux: dynaflow.AuxWeights = .{
        .world_positions = 1,
        .root_velocity = 1,
        .feet_slip = 1,
        .choice_rate = 1,
        .torque = 0.1,
        .power = 0.01,
        .acceleration = 1.0e-4,
    };
    const root_weights: dynaflow.SpaceWeights = .{ .root_position = 2 };
    var terms: dynaflow.ChunkTerms = try .init(arena, fleet, rule, root_weights, aux, 4.5, chunk_decisions);
    const width: usize = fleet.action_width;
    const decisions: usize = 2 * chunk_decisions;
    const window_sizes: gradient.Sizes = .{
        .characters = 1,
        .action_width = width,
        .condition_width = 0,
        .physics_steps = fleet.options.decide_every,
        .tasks = 1,
    };
    const discount: f32 = 0.983;
    const window_options: gradient.Options = .{
        .decisions = decisions,
        .discount = discount,
        .effort_price = terms.effortPrice(),
    };
    var window: gradient.Window = try .init(arena, m, window_sizes, window_options);
    defer window.deinit();
    var start: rbt.State = try .init(arena, m);
    start.save(d);
    const choice_count: usize = decisions * width;
    const choices: []f32 = try arena.alloc(f32, choice_count);
    const choice_before: []f32 = try arena.alloc(f32, width);
    for (choices, 0..) |*number, index| {
        const is_offset: bool = index % width < rbt.actionSize(m);
        number.* = (if (is_offset) @as(f32, 0.5) else 0.3) * random.floatNorm(f32);
    }
    for (choice_before) |*number| {
        number.* = 0.3 * random.floatNorm(f32);
    }
    var roll: SurvivalChunkRoll = .{
        .fleet = fleet,
        .terms = &terms,
        .window = &window,
        .start = &start,
        .start_clock = fleet.clockOf(0),
        .start_applied = try arena.dupe(f32, fleet.applied_actions[0..width]),
        .shares = .{ .offsets = 0.25, .stiffnesses = 0.5 },
        .discount = discount,
        .given = try arena.alloc(f32, width),
        .choice_before = choice_before,
        .alive_value = 0,
    };
    // The window taken, walked back, the rate's gradient added; then V held at its alive value.
    _ = try roll.objective(choices);
    var terminations_at_work: u32 = 0;
    for (window.termination[0..decisions]) |fallen| {
        terminations_at_work += @intFromBool(fallen > 0.02 and fallen < 0.98);
    }
    try expect(terminations_at_work >= 2);
    try window.backward(fleet, roll.shares, null);
    terms.addRateGradients(&window);
    const exact_gradient: []const f32 = try arena.dupe(f32, window.gradients);
    roll.alive_value = window.aliveValue();
    const unperturbed: f64 = try roll.objective(choices);
    const last_parts: dynaflow.TermParts = terms.parts[0];
    try expect(last_parts.torque > 0.01 and last_parts.power > 0.01 and last_parts.acceleration > 0.01);
    const direction: []f32 = try arena.alloc(f32, choice_count);
    const moved: []f32 = try arena.alloc(f32, choice_count);
    const step_size: f32 = 1.0e-1;
    var exacts: [2]f64 = undefined;
    var differences: [2]f64 = undefined;
    for (&exacts, &differences) |*exact, *difference| {
        var square_sum: f64 = 0;
        for (direction) |*component| {
            component.* = random.floatNorm(f32);
            square_sum += component.* * component.*;
        }
        exact.* = 0;
        for (direction, exact_gradient) |*component, gradient_number| {
            component.* /= @floatCast(@sqrt(square_sum));
            exact.* += component.* * gradient_number;
        }
        var central: [2]f64 = undefined;
        for (&central, [2]f32{ step_size, 3 * step_size }) |*one, size| {
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice + size * component;
            }
            const ahead: f64 = try roll.objective(moved);
            for (moved, choices, direction) |*number, choice, component| {
                number.* = choice - size * component;
            }
            const behind: f64 = try roll.objective(moved);
            one.* = (ahead - behind) / (2 * size);
        }
        difference.* = (9 * central[0] - central[1]) / 8;
    }
    report.print("\n  DF4 aux and survival: exact {d:.5} {d:.5}, differences {d:.5} {d:.5}; objective {d:.4}, " ++
        "alive {d:.3}, {d} terminations at work; the last decision's rate {d:.4}, torque {d:.4}, power {d:.4}, " ++
        "acceleration {d:.4}, of l {d:.4}", .{
        exacts[0],
        exacts[1],
        differences[0],
        differences[1],
        unperturbed,
        roll.alive_value,
        terminations_at_work,
        last_parts.choice_rate,
        last_parts.torque,
        last_parts.power,
        last_parts.acceleration,
        last_parts.total(),
    });
    var largest: f64 = 0;
    for (differences) |value| {
        largest = @max(largest, @abs(value));
    }
    try expect(largest > 1.0e-3);
    for (exacts, differences) |exact, difference| {
        try expect(@abs(difference - exact) <= 5.0e-3 * largest);
    }
}

test "robot_dynaflow_learner: the chunk policy on the host is the kit's - its forward against the twin's (DF3)" {
    // A small chunk policy (two decisions of 20 features, a condition of 7, actions of 5: rows of 108 numbers, 10 out)
    // with random weights and biases, on the kit's CPU twin. The host's forward from the mirror (`ChunkPolicy.act`)
    // against the kit's own (`KitMlp.forward`) on eight random rows, to the bit - the same sums in the same order; then
    // one regression step brings the weights back -
    // the mirror the kit's again, the two forwards equal again, and the average a tenth of the way to them.
    const gpa: Allocator = testing_allocator;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 2,
        .feature_count = 20,
        .condition_width = 7,
        .action_width = 5,
    };
    const rows: u32 = 8;
    var policy: Policy = try .init(gpa, &pipe, layout, .{ .hidden = 16, .rows = rows });
    defer policy.deinit();
    var prng: Random.DefaultPrng = .init(107);
    const random: Random = prng.random();
    const weights: []f32 = try gpa.alloc(f32, policy.mirror.len);
    defer gpa.free(weights);
    for (weights) |*number| {
        number.* = 0.3 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    const input_width: usize = layout.inputWidth();
    const output_width: usize = layout.outputWidth();
    const numbers: []f32 = try gpa.alloc(f32, rows * (input_width + 3 * output_width));
    defer gpa.free(numbers);
    const inputs: []f32 = numbers[0 .. rows * input_width];
    const host_out: []f32 = numbers[rows * input_width ..][0 .. rows * output_width];
    const kit_out: []f32 = numbers[rows * (input_width + output_width) ..][0 .. rows * output_width];
    const targets: []f32 = numbers[rows * (input_width + 2 * output_width) ..][0 .. rows * output_width];
    for (inputs) |*number| {
        number.* = random.floatNorm(f32);
    }
    for (targets) |*number| {
        number.* = random.floatNorm(f32);
    }
    for (0..2) |pass| {
        policy.act(policy.mirror, inputs, host_out);
        try policy.network.forward(inputs, kit_out);
        var worst_gap: f32 = 0;
        var largest: f32 = 0;
        for (host_out, kit_out) |host_number, kit_number| {
            worst_gap = @max(worst_gap, @abs(host_number - kit_number));
            largest = @max(largest, @abs(kit_number));
        }
        report.print("\n  DF3 policy, pass {d}: worst gap {e:.2} of {d:.4}", .{ pass, worst_gap, largest });
        try expect(largest > 0.1);
        try expect(worst_gap == 0);
        if (pass == 0) {
            _ = try policy.regress(inputs, targets, true, true);
            for (policy.mirror, policy.network.parameters()) |mirrored, trained| {
                try expect(mirrored == trained);
            }
            var moved: bool = false;
            for (policy.average, weights, policy.mirror) |averaged, before, after| {
                const expected: f32 = 0.9 * before + 0.1 * after;
                try expect(@abs(averaged - expected) <= 1.0e-6 * (1 + @abs(expected)));
                moved = moved or before != after;
            }
            try expect(moved);
        }
    }
}

test "robot_dynaflow_learner: the chunk policy's file - read back to the bit; another command's, or a NaN, refused" {
    // DF3's small chunk policy on the kit's CPU twin, its weights moved by one regression step so that its trained
    // weights and their slow average differ, written as a file (`ChunkPolicy.encodeFile`) and read by a policy of
    // another seed on a pipe of its own (`readFile`): its trained weights and its average each the writer's, to the
    // bit, and the kit given the trained ones - its forward the host's from them, to the bit. The same file read as a
    // pose's policy is refused for its shape; a file with a number that is not finite is refused whole, and the
    // reader left as it was.
    const gpa: Allocator = testing_allocator;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 2,
        .feature_count = 20,
        .condition_width = 7,
        .action_width = 5,
    };
    const rows: u32 = 8;
    var writer_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var writer: Policy = try .init(gpa, &writer_pipe, layout, .{ .hidden = 16, .rows = rows });
    defer writer.deinit();
    var reader_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var reader: Policy = try .init(gpa, &reader_pipe, layout, .{ .hidden = 16, .rows = rows, .seed = 7 });
    defer reader.deinit();
    var prng: Random.DefaultPrng = .init(211);
    const random: Random = prng.random();
    const input_width: usize = layout.inputWidth();
    const output_width: usize = layout.outputWidth();
    const numbers: []f32 = try gpa.alloc(f32, rows * (input_width + 3 * output_width));
    defer gpa.free(numbers);
    for (numbers) |*number| {
        number.* = random.floatNorm(f32);
    }
    const inputs: []f32 = numbers[0 .. rows * input_width];
    const targets: []f32 = numbers[rows * input_width ..][0 .. rows * output_width];
    const host_out: []f32 = numbers[rows * (input_width + output_width) ..][0 .. rows * output_width];
    const kit_out: []f32 = numbers[rows * (input_width + 2 * output_width) ..][0 .. rows * output_width];
    // Weights as large as DF3's, so the forward compared is no fresh head's whisper.
    const weights: []f32 = try gpa.alloc(f32, writer.mirror.len);
    defer gpa.free(weights);
    for (weights) |*number| {
        number.* = 0.3 * random.floatNorm(f32);
    }
    writer.setWeights(weights);
    _ = try writer.regress(inputs, targets, true, true);
    const bytes: []u8 = try writer.encodeFile(gpa, .tracker);
    defer gpa.free(bytes);
    var reader_was_other: bool = false;
    for (reader.mirror, writer.mirror) |own, written| {
        reader_was_other = reader_was_other or own != written;
    }
    try expect(reader_was_other);
    try reader.readFile(gpa, bytes, .tracker);
    var trained_gaps: u32 = 0;
    var average_gaps: u32 = 0;
    var average_apart: u32 = 0;
    for (reader.mirror, writer.mirror, reader.average, writer.average) |read, written, read_average, written_average| {
        trained_gaps += @intFromBool(read != written);
        average_gaps += @intFromBool(read_average != written_average);
        average_apart += @intFromBool(written_average != written);
    }
    reader.act(reader.mirror, inputs, host_out);
    try reader.network.forward(inputs, kit_out);
    var worst_gap: f32 = 0;
    var largest: f32 = 0;
    for (host_out, kit_out) |host_number, kit_number| {
        worst_gap = @max(worst_gap, @abs(host_number - kit_number));
        largest = @max(largest, @abs(kit_number));
    }
    report.print("\n  policy file: {d} bytes; {d} of {d} averaged numbers apart from the trained; the kit's forward " ++
        "{e:.2} from the host's, of {d:.4}", .{ bytes.len, average_apart, writer.average.len, worst_gap, largest });
    try expect(trained_gaps == 0 and average_gaps == 0);
    try expect(average_apart > writer.average.len / 2);
    try expect(largest > 0.1 and worst_gap == 0);
    // Another command's policy: the same widths, another shape.
    try expectError(error.BlockShapeDiffers, reader.readFile(gpa, bytes, .pose));
    // A number not finite: refused whole, the reader's weights and average as they were.
    writer.average[3] = nan(f32);
    const spoiled: []u8 = try writer.encodeFile(gpa, .tracker);
    defer gpa.free(spoiled);
    const trained_before: f32 = reader.mirror[0];
    const average_before: f32 = reader.average[3];
    try expectError(error.ChunkPolicyNotFinite, reader.readFile(gpa, spoiled, .tracker));
    try expect(reader.mirror[0] == trained_before and reader.average[3] == average_before);
}

test "robot_dynaflow_learner: rows that go through the layers together come out as each by itself, to the bit" {
    // Two whole groups of `rows_at_once` rows and three more, through layers whose widths no four divides.
    const gpa: Allocator = testing_allocator;
    const input_width: u32 = 23;
    const output_width: u32 = 7;
    const rows: usize = 2 * learner.HostForward.rows_at_once + 3;
    var forward: learner.HostForward = try .init(gpa, input_width, 18, output_width);
    defer forward.deinit(gpa);
    const weight_count: usize = forward.weightCount();
    const numbers: []f32 = try gpa.alloc(f32, weight_count + rows * input_width);
    defer gpa.free(numbers);
    var prng: Random.DefaultPrng = .init(1228);
    for (numbers) |*number| {
        number.* = 0.3 * prng.random().floatNorm(f32);
    }
    const weights: []const f32 = numbers[0..weight_count];
    const inputs: []const f32 = numbers[weight_count..];
    var together: [rows * output_width]f32 = undefined;
    forward.act(weights, inputs, &together);
    for (0..rows) |row| {
        var alone: [output_width]f32 = undefined;
        forward.act(weights, inputs[row * input_width ..][0..input_width], &alone);
        try expectEqualSlices(f32, &alone, together[row * output_width ..][0..output_width]);
    }
}

test "robot_dynaflow_learner: a policy told more than the file's was begins as the file's, whatever it is told" {
    // A small policy's file, read by one whose condition is three numbers longer (`readFileToldMore`). Rows of the
    // file's kind, and the same rows with three numbers more at the condition's end, large ones: both policies choose
    // the same from them, by the trained weights and by their average, on the host and on the kit. Asked for without
    // saying that it is told more, the file is refused as ever.
    const gpa: Allocator = testing_allocator;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const more: usize = 3;
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 2,
        .feature_count = 20,
        .condition_width = 7,
        .action_width = 5,
    };
    var longer_layout: dynaflow.ChunkLayout = layout;
    longer_layout.condition_width += more;
    const rows: u32 = 8;
    var blind_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var blind: Policy = try .init(gpa, &blind_pipe, layout, .{ .hidden = 16, .rows = rows });
    defer blind.deinit();
    var seeing_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var seeing: Policy = try .init(gpa, &seeing_pipe, longer_layout, .{ .hidden = 16, .rows = rows, .seed = 7 });
    defer seeing.deinit();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(212);
    const random: Random = prng.random();
    for (blind.mirror, blind.average) |*trained, *averaged| {
        trained.* = 0.3 * random.floatNorm(f32);
        averaged.* = 0.3 * random.floatNorm(f32);
    }
    const bytes: []u8 = try blind.encodeFile(arena, .pose);
    try expectError(error.BlockShapeDiffers, seeing.readFile(gpa, bytes, .pose));
    try seeing.readFileToldMore(gpa, bytes, .pose, more);

    const input_width: usize = layout.inputWidth();
    const longer_width: usize = longer_layout.inputWidth();
    const inputs: []f32 = try arena.alloc(f32, rows * input_width);
    const longer_inputs: []f32 = try arena.alloc(f32, rows * longer_width);
    for (inputs) |*number| {
        number.* = random.floatNorm(f32);
    }
    const told_until: usize = layout.stateAt();
    for (0..rows) |row| {
        const own: []const f32 = inputs[row * input_width ..][0..input_width];
        const longer: []f32 = longer_inputs[row * longer_width ..][0..longer_width];
        @memcpy(longer[0..told_until], own[0..told_until]);
        for (longer[told_until..][0..more]) |*number| {
            number.* = 100 * random.floatNorm(f32);
        }
        @memcpy(longer[told_until + more ..], own[told_until..]);
    }
    const chosen: []f32 = try arena.alloc(f32, rows * layout.outputWidth());
    const chosen_seeing: []f32 = try arena.alloc(f32, chosen.len);
    for ([2][]f32{ blind.mirror, blind.average }, [2][]f32{ seeing.mirror, seeing.average }) |own, taken| {
        blind.act(own, inputs, chosen);
        seeing.act(taken, longer_inputs, chosen_seeing);
        try expectEqualSlices(f32, chosen, chosen_seeing);
    }
    blind.act(blind.mirror, inputs, chosen);
    try seeing.network.forward(longer_inputs, chosen_seeing);
    try expectEqualSlices(f32, chosen, chosen_seeing);
}

test "robot_dynaflow_learner: the chunk policy's average warmed up as N4a's - update n keeps (1 + n) / (10 + n)" {
    // DF3's small chunk policy, its average warmed up (`PolicySettings.average_warm_decay` at 0.995). One regression
    // step, averaged: the first update's keep is 2 / 11, so the average is 2/11 of the start and 9/11 of the trained
    // weights - where the constant keep (0.9, the default) would keep nine tenths of the start. Then two steps,
    // averaged once at the second: the round's keep is the product of the two updates' own, 3/12 x 4/13. Then the
    // policy's file read by another policy (`readFile`): its average warm already, its first update keeps the steady
    // decay, 0.995 - not the 2/11 of a warm-up begun again, which would trade the file's average for live weights.
    const gpa: Allocator = testing_allocator;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 2,
        .feature_count = 20,
        .condition_width = 7,
        .action_width = 5,
    };
    const rows: u32 = 8;
    var policy: Policy = try .init(gpa, &pipe, layout, .{ .hidden = 16, .rows = rows, .average_warm_decay = 0.995 });
    defer policy.deinit();
    var prng: Random.DefaultPrng = .init(419);
    const random: Random = prng.random();
    const input_width: usize = layout.inputWidth();
    const output_width: usize = layout.outputWidth();
    const numbers: []f32 = try gpa.alloc(f32, rows * (input_width + output_width) + 2 * policy.mirror.len);
    defer gpa.free(numbers);
    for (numbers) |*number| {
        number.* = random.floatNorm(f32);
    }
    const inputs: []f32 = numbers[0 .. rows * input_width];
    const targets: []f32 = numbers[rows * input_width ..][0 .. rows * output_width];
    const weights: []f32 = numbers[rows * (input_width + output_width) ..][0..policy.mirror.len];
    const before: []f32 = numbers[rows * (input_width + output_width) + policy.mirror.len ..][0..policy.mirror.len];
    for (weights) |*number| {
        number.* *= 0.3;
    }
    policy.setWeights(weights);
    const round_keeps = [2]f32{ 2.0 / 11.0, (3.0 / 12.0) * (4.0 / 13.0) };
    const steps_in_round = [2]u32{ 1, 2 };
    var worst_gaps: [2]f32 = .{ 0, 0 };
    for (round_keeps, steps_in_round, 0..) |keep, steps, round| {
        @memcpy(before, policy.average);
        for (0..steps) |step| {
            _ = try policy.regress(inputs, targets, true, step + 1 == steps);
        }
        for (policy.average, before, policy.mirror) |averaged, start, trained| {
            const expected: f32 = keep * start + (1 - keep) * trained;
            worst_gaps[round] = @max(worst_gaps[round], @abs(averaged - expected) / (1 + @abs(expected)));
        }
    }
    const bytes: []u8 = try policy.encodeFile(gpa, .tracker);
    defer gpa.free(bytes);
    var reader_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const reader_settings: learner.PolicySettings = .{ .hidden = 16, .rows = rows, .average_warm_decay = 0.995 };
    var reader: Policy = try .init(gpa, &reader_pipe, layout, reader_settings);
    defer reader.deinit();
    try reader.readFile(gpa, bytes, .tracker);
    @memcpy(before, reader.average);
    _ = try reader.regress(inputs, targets, true, true);
    const steady: f32 = 0.995;
    var read_gap: f32 = 0;
    var moved: f32 = 0;
    for (reader.average, before, reader.mirror) |averaged, start, trained| {
        const expected: f32 = steady * start + (1 - steady) * trained;
        read_gap = @max(read_gap, @abs(averaged - expected) / (1 + @abs(expected)));
        moved = @max(moved, @abs(trained - start));
    }
    report.print("\n  the warmed average: {e:.2} from 2/11 of the start after one update, {e:.2} from 3/12 x 4/13 " ++
        "after two more; read from a file, {e:.2} from the steady 0.995 (the live weights up to {e:.2} away)", .{
        worst_gaps[0],
        worst_gaps[1],
        read_gap,
        moved,
    });
    try expect(worst_gaps[0] < 1.0e-6 and worst_gaps[1] < 1.0e-6);
    try expect(read_gap < 1.0e-6 and moved > 1.0e-4);
}

test "robot_dynaflow_learner: the chunk policy stepped as N4a's - Muon on its hidden matrix, Adam's step elsewhere" {
    // DF3's small chunk policy on the kit's CPU twin, stepped once by N4a's optimiser (`learner.PolicyStep`, the
    // clipped form with Muon). Adam's first step moves each weight by the rate times g / (|g| + epsilon) - the rate
    // itself, to its sign, whatever the gradient's size: every weight of the first layer and the head moves by the
    // rate. Muon's step on the 16 x 16 hidden matrix is the rate times 0.2 sqrt(16) times the orthogonalised momentum,
    // whose singular values the Newton-Schulz rounds bring near 1 - one for each of the gradient's 8 directions (8 rows
    // a step) - so its length is about the rate x 0.8 x sqrt(8), spread over all 256 weights: hardly any moves by the
    // rate itself.
    const gpa: Allocator = testing_allocator;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 2,
        .feature_count = 20,
        .condition_width = 7,
        .action_width = 5,
    };
    const rows: u32 = 8;
    const hidden: u32 = 16;
    const rate: f32 = 3.0e-4;
    const step: learner.PolicyStep = .{
        .beta2 = 0.95,
        .clipped = .{ .gradient_clip = 1, .element_clip = 0.1, .muon_hidden = true },
    };
    var policy: Policy = try .init(gpa, &pipe, layout, .{ .hidden = hidden, .rows = rows, .rate = rate, .step = step });
    defer policy.deinit();
    var prng: Random.DefaultPrng = .init(313);
    const random: Random = prng.random();
    const input_width: usize = layout.inputWidth();
    const output_width: usize = layout.outputWidth();
    const numbers: []f32 = try gpa.alloc(f32, rows * (input_width + output_width) + 2 * policy.mirror.len);
    defer gpa.free(numbers);
    for (numbers) |*number| {
        number.* = random.floatNorm(f32);
    }
    const inputs: []f32 = numbers[0 .. rows * input_width];
    const targets: []f32 = numbers[rows * input_width ..][0 .. rows * output_width];
    const weights: []f32 = numbers[rows * (input_width + output_width) ..][0..policy.mirror.len];
    const before: []f32 = numbers[rows * (input_width + output_width) + policy.mirror.len ..][0..policy.mirror.len];
    for (weights) |*number| {
        number.* *= 0.3;
    }
    policy.setWeights(weights);
    @memcpy(before, policy.mirror);
    _ = try policy.regress(inputs, targets, true, true);
    // Each layer's W, [in][out], then its bias: the first layer's, the hidden matrix's, the head's.
    const first_weights: usize = input_width * hidden;
    const hidden_at: usize = first_weights + hidden;
    const hidden_weights: usize = hidden * hidden;
    const head_at: usize = hidden_at + hidden_weights + hidden;
    const head_weights: usize = hidden * output_width;
    const spans = [3][2]usize{ .{ 0, first_weights }, .{ hidden_at, hidden_weights }, .{ head_at, head_weights } };
    var at_the_rate: [3]usize = .{ 0, 0, 0 };
    var squared_moves: [3]f64 = .{ 0, 0, 0 };
    for (spans, 0..) |span, layer| {
        const moved_before: []const f32 = before[span[0]..][0..span[1]];
        const moved_after: []const f32 = policy.mirror[span[0]..][0..span[1]];
        for (moved_before, moved_after) |old, new| {
            const move: f32 = @abs(new - old);
            at_the_rate[layer] += @intFromBool(@abs(move - rate) < 0.01 * rate);
            const wide_move: f64 = move;
            squared_moves[layer] += wide_move * wide_move;
        }
    }
    const wide_rate: f64 = rate;
    const muon_scale: f64 = wide_rate * 0.2 * @sqrt(_f64(hidden)) * @sqrt(_f64(rows));
    const muon_length: f64 = @sqrt(squared_moves[1]) / muon_scale;
    report.print("\n  N4a's step: the rate's own move in {d} of {d} first-layer weights, {d} of {d} hidden, " ++
        "{d} of {d} head; the hidden matrix's step {d:.3} of the rate x 0.2 sqrt(16) x sqrt(8)", .{
        at_the_rate[0],
        first_weights,
        at_the_rate[1],
        hidden_weights,
        at_the_rate[2],
        head_weights,
        muon_length,
    });
    try expect(at_the_rate[0] * 100 >= first_weights * 95 and at_the_rate[2] * 100 >= head_weights * 95);
    try expect(at_the_rate[1] * 100 <= hidden_weights * 5);
    try expect(muon_length > 0.5 and muon_length < 1.3);
}

/// GENO's TWO CHARACTERS ON THE DANCE FOR A LEARNER (DF4's test, the critic's, the pose command's): 2 s and 5 s into
/// the dance's 5-15 s stretch, two physics steps a decision, the limbs' stiffness in the action, each row's inertia the
/// reference pose's (the window is walked back), the fleet commanded by `command` and its episodes `max_steps`
/// decisions at most, its bodies named (a trainer's run finds the condition's sites by them); a normaliser drawn at
/// random, the root target on; the condition's sites. And the learner's options the tests start from: chunks of three
/// decisions, two chunks a window, a small policy. Memory: the arena's.
const DanceLearning = struct {
    task: *robot_geno.GenoTask,
    fleet: *track.Fleet,
    rule: dynaflow.BlockRule,
    sites: dynaflow.ConditionSites,

    const options: learner.Options = .{
        .chunk_decisions = 3,
        .window_chunks = 2,
        .regression_steps = 8,
        .policy = .{ .hidden = 32, .rows = 16, .rate = 1.0e-3 },
    };

    fn init(
        arena: Allocator,
        command: track.CommandForm,
        max_steps: u32,
    ) !?DanceLearning {
        return initThreaded(arena, command, max_steps, 1);
    }

    /// `init`, its fleet made for `threads` threads: who asks for more than one gives it them (`Fleet.physics_io`).
    fn initThreaded(
        arena: Allocator,
        command: track.CommandForm,
        max_steps: u32,
        threads: u32,
    ) !?DanceLearning {
        return initTold(arena, command, max_steps, threads, .nothing);
    }

    /// `initThreaded`, its fleet made for a policy told `told` after its sites (`dynaflow.AfterSites.fleetOptions`).
    fn initTold(
        arena: Allocator,
        command: track.CommandForm,
        max_steps: u32,
        threads: u32,
        told: dynaflow.AfterSites,
    ) !?DanceLearning {
        const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
        const m: *rbt.Model = &task.imported.model;
        m.opt.constraint_inertia = .reference_pose;
        const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(task.imported.names) orelse return null;
        const fleet_options: track.Fleet.Options = told.fleetOptions(.{
            .envs = 2,
            .capacity = 16,
            .decide_every = 2,
            .limb_stiffness = true,
            .command = command,
            .max_steps = max_steps,
            .body_names = task.imported.names,
            .physics_threads = threads,
        });
        const fleet: *track.Fleet = try .init(arena, m, &.{&task.clip}, fleet_options);
        fleet.startAt(0, 0, 120);
        fleet.startAt(1, 0, 300);
        var prng: Random.DefaultPrng = .init(109);
        const random: Random = prng.random();
        const feature_count: usize = track.localSize(m.body_count);
        const mean: []f32 = try arena.alloc(f32, feature_count);
        const spread: []f32 = try arena.alloc(f32, feature_count);
        for (mean, spread) |*middle, *width| {
            middle.* = 0.1 * random.floatNorm(f32);
            width.* = 0.5 + random.float(f32);
        }
        const learning: DanceLearning = .{
            .task = task,
            .fleet = fleet,
            .rule = .{ .normalizer = .{ .mean = mean, .spread = spread }, .root_target = true, .decision_steps = 2 },
            .sites = sites,
        };
        return learning;
    }

    fn deinit(learning: *DanceLearning) void {
        learning.fleet.deinit();
        learning.task.deinit();
    }
};

/// THE NUMBERS A SMALL RUN SHARES WITH N4a's: two chunks a window, a policy a few dozen wide, for the twin.
const small_shared: dynaflow_trainer.Shared = .{
    .collect = 6,
    .policy_hidden = 32,
    .rows = 16,
    .policy_rate = 1.0e-3,
    .policy_average_decay = 0.995,
    .policy_gradient_clip = 1,
    .policy_element_clip = 0.1,
    .policy_beta2 = 0.95,
    .policy_muon = true,
    .sigma = 0.1,
    .filter = 0.25,
    .stiffness_filter = 0.5,
    .policy_discount = 0.983,
    .clip_ratio = 3,
    .target_step = 0.05,
    .counts_survival = true,
    .regression_steps = 8,
    .root_target = true,
    .seed = 2612,
    .critic = false,
    .critic_options = .{},
};

test "robot_dynaflow_learner: a round plays each decision from its chunk, and regresses toward its targets (DF4)" {
    // Two characters on Geno's dance, chunks of three decisions, two chunks a window, a small policy on the kit's CPU
    // twin. One round, then its books: every decision of every character played by one chunk, at its place in it -
    // the choice the window kept is the chunk's output there; each played decision's label the window's target, an
    // unplayed one's the policy's own output; every chunk of a character at the window's one flow time; and the
    // policy, regressed, nearer its labels over the round's chunks than it acted. The aux terms at their defaults.
    // Then a learner whose chunks draw their own flow times (`WindowDraw.time_per_chunk`): every chunk of a character
    // in a window at a time of its own, the same at each of its decisions.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const characters: usize = learning.fleet.options.envs;
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner =
        try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, DanceLearning.options);
    defer own.deinit();
    const measures: learner.RoundMeasures = try own.learnRound();
    report.print("\n  DF4 learner: T {d:.4}, l {d:.4}, {d} chunks, {d} ended, loss {e:.3} -> {e:.3}", .{
        measures.mean_term,
        measures.mean_distance,
        measures.chunks,
        measures.ended,
        measures.first_loss,
        measures.last_loss,
    });
    const width: usize = own.layout.action_width;
    const chunk_decisions: usize = own.layout.decisions;
    const output_width: usize = own.layout.outputWidth();
    const input_width: usize = own.layout.inputWidth();
    const decisions: usize = own.window.options.decisions;
    try expect(own.window.isFull());
    // THE PLAY: each (decision, character) once, from the chunk begun at or before it - its output at the place.
    const played_by: []u32 = try arena.alloc(u32, decisions * characters);
    @memset(played_by, 0);
    for (0..measures.chunks) |chunk| {
        const character: usize = own.chunk_characters[chunk];
        const played: usize = own.chunk_played[chunk];
        try expect(played >= 1 and played <= chunk_decisions);
        for (0..played) |place| {
            const row: usize = own.window.rowOf(own.chunk_firsts[chunk] + place, character);
            played_by[row] += 1;
            const output: []const f32 = own.outputs[chunk * output_width + place * width ..][0..width];
            const label: []const f32 = own.labels[chunk * output_width + place * width ..][0..width];
            try expectEqualSlices(f32, output, own.window.policy_alone[row * width ..][0..width]);
            try expectEqualSlices(f32, own.window.targets[row * width ..][0..width], label);
        }
        for (played..chunk_decisions) |place| {
            const at: usize = chunk * output_width + place * width;
            try expectEqualSlices(f32, own.outputs[at..][0..width], own.labels[at..][0..width]);
        }
    }
    for (played_by) |count| {
        try expect(count == 1);
    }
    // THE TERMS READ APART (`dynaflow.TermsRead`): every played decision counted once - none here is broken - and
    // tracking's count the decisions of the chunks at a flow time of 0.95 or more.
    var tracking_played: u32 = 0;
    for (0..measures.chunks) |chunk| {
        if (own.chunk_times[chunk] >= dynaflow.tracking_regime_from) {
            tracking_played += own.chunk_played[chunk];
        }
    }
    try expect(measures.terms.decisions == decisions * characters);
    try expect(measures.terms.tracking_decisions == tracking_played);
    // THE FLOOR (`Options.floor_terms`, on): what survival counts at a decision - the window's row - is what the
    // decision earned, at zero where that is below.
    for (own.window.tracking, own.earned_rows) |counted, earned| {
        try expect(counted == @max(earned, 0));
    }
    // THE WINDOW's ONE t (5.4): every chunk a character begins in a window reads the window's flow times and step size.
    const times_at: usize = own.layout.timesAt();
    const times_width: usize = own.layout.conditionAt() - times_at;
    var chunks_compared: u32 = 0;
    for (0..measures.chunks) |chunk| {
        for (0..chunk) |earlier| {
            if (own.chunk_characters[earlier] != own.chunk_characters[chunk]) {
                continue;
            }
            const times_earlier: []const f32 = own.rows[earlier * input_width + times_at ..][0..times_width];
            const times_later: []const f32 = own.rows[chunk * input_width + times_at ..][0..times_width];
            try expectEqualSlices(f32, times_earlier, times_later);
            chunks_compared += 1;
        }
    }
    try expect(chunks_compared >= 1);
    // A FLOW TIME A CHUNK: another learner on the same fleet, the switch on, one round.
    var per_chunk_options: learner.Options = DanceLearning.options;
    per_chunk_options.draws.time_per_chunk = true;
    var per_chunk_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const per_chunk: *Learner = try .init(
        testing_allocator,
        &per_chunk_pipe,
        learning.fleet,
        learning.rule,
        learning.sites,
        per_chunk_options,
    );
    defer per_chunk.deinit();
    const per_chunk_measures: learner.RoundMeasures = try per_chunk.learnRound();
    const feature_width: usize = dynaflow.time_feature_width;
    var chunks_apart: u32 = 0;
    for (0..per_chunk_measures.chunks) |chunk| {
        const block: []const f32 = per_chunk.rows[chunk * input_width + times_at ..][0..times_width];
        for (1..chunk_decisions) |place| {
            try expectEqualSlices(f32, block[0..feature_width], block[place * feature_width ..][0..feature_width]);
        }
        for (0..chunk) |earlier| {
            if (per_chunk.chunk_characters[earlier] != per_chunk.chunk_characters[chunk]) {
                continue;
            }
            const earlier_time: []const f32 = per_chunk.rows[earlier * input_width + times_at ..][0..feature_width];
            var differing: u32 = 0;
            for (earlier_time, block[0..feature_width]) |earlier_number, number| {
                differing += @intFromBool(earlier_number != number);
            }
            try expect(differing > 0);
            chunks_apart += 1;
        }
    }
    report.print("\n  DF4 learner, a flow time a chunk: {d} pairs of one character's chunks, each at its own", .{
        chunks_apart,
    });
    try expect(chunks_apart >= 1);
    // THE REGRESSION: the mean squared gap to the labels over every chunk, as the policy acted and as it is now.
    const now: []f32 = try arena.alloc(f32, measures.chunks * output_width);
    own.policy.act(own.policy.mirror, own.rows[0 .. measures.chunks * input_width], now);
    var gap_before: f64 = 0;
    var gap_after: f64 = 0;
    for (own.labels[0..now.len], own.outputs[0..now.len], now) |label, acted, regressed| {
        const before: f64 = acted - label;
        const after: f64 = regressed - label;
        gap_before += before * before;
        gap_after += after * after;
    }
    report.print("\n  DF4 learner: the gap to the labels {e:.3} -> {e:.3}", .{ gap_before, gap_after });
    try expect(gap_before > 0);
    try expect(gap_after < 0.9 * gap_before);
}

test "robot_dynaflow_learner: scored by N4a's kernels - the fleet's own tracking fills the window, no chunk term" {
    // The round test's learner with one switch, `Options.objective = .kernels`: the chunk's terms are never asked -
    // their `earned` keeps the NaN written before the round - the round's terms read nothing, and every finite row of
    // the window is SuperMimic's tracking total, as N4a's learner reads it: between 0 and the most a step earns.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.objective = .kernels;
    const own: *Learner = try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    @memset(own.terms.earned, nan(f32));
    const measures: learner.RoundMeasures = try own.learnRound();
    for (own.terms.earned) |earned| {
        try expect(isNan(earned));
    }
    try expect(measures.terms.decisions == 0);
    const most: f32 = (rbt.SuperMimicScales{}).maxStepTracking();
    var finite_rows: u32 = 0;
    for (own.window.tracking) |row| {
        if (!isFinite(row)) {
            continue;
        }
        finite_rows += 1;
        try expect(row >= 0 and row <= most);
    }
    try expect(finite_rows > 0);
    report.print("\n  N4a's kernels: T {d:.4} over {d} rows (at most {d:.1} a step), the chunk's terms not asked", .{
        measures.mean_term,
        finite_rows,
        most,
    });
}

test "robot_dynaflow_learner: the objective by regime - each row the kernels' when tracking, the terms' below (D20)" {
    // Three learners, one round each, each on a fixture of its own and made after the one before is gone (the kit's
    // CPU twin keeps one set of buffers for every pipe): scored by N4a's kernels, by the chunk's terms, and by regime -
    // every chunk at a flow time of its own, half of them drawn in the tracking regime, the choice's rate off (the
    // kernels carry none). In its first round a learner acts from its untrained policy on its draws, the same for
    // the three, so the three windows hold the same decisions; and by regime each row of the window must be the
    // kernels' row where its chunk's flow time is the tracking regime's and the chunk terms' row below, to the bit.
    // And the round's l in its parts (`RoundMeasures.reference_parts`): the decisions the chunk's terms scored and no
    // other, counted here from the flow times, the parts adding up to what those decisions earned less than beta -
    // his hips' velocity among them, weighed here.
    const RoundRows = struct {
        fn of(
            objective: learner.Objective,
            out_rows: []f32,
            out_kernel_rows: []bool,
        ) !bool {
            var arena_state: ArenaAllocator = .init(testing_allocator);
            defer arena_state.deinit();
            const arena: Allocator = arena_state.allocator();
            var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse return false;
            defer learning.deinit();
            const Learner: type = learner.Learner(zn_mlp);
            var pipe: compute_host.Compute(zn_mlp) = .initCpu();
            // Six chunks a window, so the round's twelve flow times hold both regimes.
            var options: learner.Options = DanceLearning.options;
            options.window_chunks = 6;
            options.objective = objective;
            options.aux.choice_rate = 0;
            options.aux.root_velocity = 0.5;
            options.draws = .{ .time_draw = .{ .tracking_share = .{ .share = 0.5 } }, .time_per_chunk = true };
            const own: *Learner =
                try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
            defer own.deinit();
            const measures: learner.RoundMeasures = try own.learnRound();
            @memcpy(out_rows, own.window.tracking);
            @memset(out_kernel_rows, false);
            for (0..own.chunk_count) |chunk| {
                const in_tracking_regime: bool = own.chunk_times[chunk] >= dynaflow.tracking_regime_from;
                for (0..own.chunk_played[chunk]) |place| {
                    const decision: usize = own.chunk_firsts[chunk] + place;
                    out_kernel_rows[own.window.rowOf(decision, own.chunk_characters[chunk])] = in_tracking_regime;
                }
            }
            var scored_by_terms: u32 = 0;
            var distance_sum: f64 = 0;
            for (out_kernel_rows, own.earned_rows) |in_tracking_regime, earned| {
                const kernels_score: bool = switch (objective) {
                    .chunk_terms => false,
                    .kernels => true,
                    .by_regime => in_tracking_regime,
                };
                if (!kernels_score) {
                    scored_by_terms += 1;
                    distance_sum += options.beta - earned;
                }
            }
            const reference_parts: dynaflow.PartsRead = measures.reference_parts;
            const parts_l: dynaflow.TermParts = reference_parts.mean();
            try expect(reference_parts.decisions == scored_by_terms);
            try expectApproxEqAbs(distance_sum, @as(f64, parts_l.total()) * _f64(scored_by_terms), 1.0e-3);
            try expect((parts_l.root_velocity > 0) == (scored_by_terms > 0));
            return true;
        }
    };
    const row_count: usize = 2 * 6 * 3;
    var kernels_rows: [row_count]f32 = undefined;
    var terms_rows: [row_count]f32 = undefined;
    var regime_rows: [row_count]f32 = undefined;
    var kernel_rows: [row_count]bool = undefined;
    var unused_flags: [row_count]bool = undefined;
    if (!try RoundRows.of(.kernels, &kernels_rows, &unused_flags)) {
        return error.SkipZigTest;
    }
    _ = try RoundRows.of(.chunk_terms, &terms_rows, &unused_flags);
    _ = try RoundRows.of(.by_regime, &regime_rows, &kernel_rows);
    var kernels_scored: u32 = 0;
    var terms_scored: u32 = 0;
    for (regime_rows, kernels_rows, terms_rows, kernel_rows) |by_regime, by_kernels, by_terms, is_kernel_row| {
        const wanted: f32 = if (is_kernel_row) by_kernels else by_terms;
        try expectEqual(@as(u32, @bitCast(wanted)), @as(u32, @bitCast(by_regime)));
        kernels_scored += @intFromBool(is_kernel_row);
        terms_scored += @intFromBool(!is_kernel_row);
    }
    // Both regimes were in the round: the comparison had both kinds of row to find.
    try expect(kernels_scored > 0 and terms_scored > 0);
    report.print("\n  D20 by regime: {d} rows scored by N4a's kernels, {d} by the chunk's terms, each to the bit", .{
        kernels_scored,
        terms_scored,
    });
}

test "robot_dynaflow_learner: who is off his reference draws his chunk from the whole range, as he plays it" {
    // Two characters on Geno's dance, every chunk's flow time tracking's (0.95 and up), six chunks a round. FAR OFF, a
    // kilometre, nobody saves himself, and every chunk is tracking's. As that round ends the two poses are apart from
    // their references' by different amounts, and he is to save himself from HALFWAY between them on: the farther one's
    // next chunk draws from the whole range, the nearer one's is tracking's. ANY DISTANCE AT ALL, and every chunk is
    // drawn so, but those that begin an episode: a pose just put on its reference is not apart from it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    fleet.options.measures_quality = true;
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.window_chunks = 6;
    options.draws = .{
        .time_draw = .{ .tracking_share = .{ .share = 1 } },
        .time_per_chunk = true,
        .saves_himself_apart_metres = 1000,
    };
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const Drawn = struct {
        /// How many of the round's chunks were drawn below tracking's regime.
        fn belowTracking(round_of: *const Learner) u32 {
            var count: u32 = 0;
            for (round_of.chunk_times[0..round_of.chunk_count]) |flow_time| {
                count += @intFromBool(flow_time < dynaflow.tracking_regime_from);
            }
            return count;
        }
    };
    const far_off: learner.RoundMeasures = try own.learnRound();
    try expectEqual(0, far_off.saving_chunks);
    try expectEqual(0, Drawn.belowTracking(own));

    const apart = [2]f32{ fleet.poseApart(0), fleet.poseApart(1) };
    report.print("\n  the two poses {d:.4} and {d:.4} m from their references'", .{ apart[0], apart[1] });
    const farther: u32 = @intFromBool(apart[1] > apart[0]);
    try expect(@min(apart[0], apart[1]) > 0 and apart[0] != apart[1]);
    own.options.draws.saves_himself_apart_metres = 0.5 * (apart[0] + apart[1]);
    const halfway: learner.RoundMeasures = try own.learnRound();
    var first_times: [2]f32 = @splat(-1);
    for (own.chunk_characters[0..own.chunk_count], own.chunk_times[0..own.chunk_count]) |character, flow_time| {
        const is_first: bool = first_times[character] < 0;
        if (is_first) {
            first_times[character] = flow_time;
        }
    }
    report.print("\n  their next chunks' flow times {d:.4} and {d:.4}; {d} of {d} chunks saved in", .{
        first_times[0],
        first_times[1],
        halfway.saving_chunks,
        halfway.chunks,
    });
    try expect(first_times[farther] < dynaflow.tracking_regime_from);
    try expect(first_times[1 - farther] >= dynaflow.tracking_regime_from);
    try expect(halfway.saving_chunks >= 1);

    fleet.startAt(0, 0, 120);
    fleet.startAt(1, 0, 300);
    own.options.draws.saves_himself_apart_metres = 1.0e-6;
    const any_distance: learner.RoundMeasures = try own.learnRound();
    const begun: u32 = 2 + any_distance.ended;
    report.print("\n  at any distance {d} of {d} chunks saved in, {d} of them drawn below tracking's; {d} ended", .{
        any_distance.saving_chunks,
        any_distance.chunks,
        Drawn.belowTracking(own),
        any_distance.ended,
    });
    try expectEqual(any_distance.chunks - begun, any_distance.saving_chunks);
    try expect(Drawn.belowTracking(own) > any_distance.saving_chunks / 2);
}

test "robot_dynaflow_learner: an episode begun between two rounds begins from its own command, and pays no rate" {
    // Two characters commanded by pose. After a round the first is begun anew elsewhere on the dance, as a stream
    // begins an episode on a fallen body: in the next round its first choice is blended into the command of the pose it
    // was put in, and has none before it. The second goes on from the last it gave.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner =
        try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, DanceLearning.options);
    defer own.deinit();
    const first: learner.RoundMeasures = try own.learnRound();
    try expectEqual(0, first.ended);
    fleet.startAt(0, 0, 300);
    const of_its_pose: []const f32 = try arena.dupe(f32, fleet.actionBefore(0));
    const last_given: []const f32 = try arena.dupe(f32, fleet.actionBefore(1));
    var most_apart: f32 = 0;
    for (of_its_pose, own.given[0..of_its_pose.len]) |wanted, was| {
        most_apart = @max(most_apart, @abs(wanted - was));
    }
    try expect(most_apart > 0.01);
    _ = try own.learnRound();
    const records: []const track.DecisionRecord = own.window.records;
    try expectEqualSlices(f32, of_its_pose, records[own.window.rowOf(0, 0)].given_before);
    try expectEqualSlices(f32, last_given, records[own.window.rowOf(0, 1)].given_before);
    try expectEqualSlices(bool, &.{ false, true }, own.terms.has_window_before);
}

test "robot_dynaflow_learner: a chunk's own exploration - its first choice alone, one draw held, root H (12.6)" {
    // One choice of six numbers, each at its own spread, on one character's stream, at decision 7 - place 2 of a
    // chunk of three begun at decision 5. Each draw is counted by its decision and its number, so the expected numbers
    // are the stream's own: at every decision, the policy's number plus its spread times the draw at (7, number); the
    // chunk's first choice alone explored - place 2 played as chosen, place 0 explored as at every decision; one draw
    // held - decision 5's draws at place 2; the spread over root H - every decision's exploration over root 3.
    const width: usize = 6;
    const spreads = [width]f32{ 0.1, 0.1, 0.2, 0.05, 0.1, 0.3 };
    const alone = [width]f32{ 0.5, -0.25, 0.0, 1.0, -1.0, 0.125 };
    const rng: zn.Rng = .init(97);
    const character_rng: zn.Rng = rng.split(3);
    var chosen: [width]f32 = undefined;
    learner.exploreChoice(.every_decision, character_rng, 7, 2, 3, &spreads, &alone, &chosen);
    for (chosen, alone, spreads, 0..) |choice, own, spread, number| {
        const draw: f32 = character_rng.normal(f32, @intCast(7 * width + number));
        try expectEqual(own + spread * draw, choice);
    }
    learner.exploreChoice(.first_decision, character_rng, 7, 2, 3, &spreads, &alone, &chosen);
    try expectEqualSlices(f32, &alone, &chosen);
    learner.exploreChoice(.first_decision, character_rng, 5, 0, 3, &spreads, &alone, &chosen);
    for (chosen, alone, spreads, 0..) |choice, own, spread, number| {
        const draw: f32 = character_rng.normal(f32, @intCast(5 * width + number));
        try expectEqual(own + spread * draw, choice);
    }
    learner.exploreChoice(.held_draw, character_rng, 7, 2, 3, &spreads, &alone, &chosen);
    var largest_gap: f32 = 0;
    for (chosen, alone, spreads, 0..) |choice, own, spread, number| {
        const draw: f32 = character_rng.normal(f32, @intCast(5 * width + number));
        try expectEqual(own + spread * draw, choice);
        const later_draw: f32 = character_rng.normal(f32, @intCast(7 * width + number));
        largest_gap = @max(largest_gap, @abs(draw - later_draw));
    }
    try expect(largest_gap > 0.1);
    learner.exploreChoice(.root_h, character_rng, 7, 2, 3, &spreads, &alone, &chosen);
    for (chosen, alone, spreads, 0..) |choice, own, spread, number| {
        const draw: f32 = character_rng.normal(f32, @intCast(7 * width + number));
        try expectApproxEqAbs(spread * draw / 1.7320508, choice - own, 1.0e-6);
    }
}

test "robot_dynaflow_learner: commanded by pose, explored in the command's measure - a tracker's draws (12.6, 2b)" {
    // Two learners on the fixture's fleets, one a tracker, one commanded by pose, the same seed: one round each. The
    // draws are counted by character, decision and number, not by the fleet, so each number's exploration is the
    // tracker's draw at the pose fleet's spread for it (`track.Fleet.explorationSpreadsInto`) - for a joint's number
    // the spread that moves its target as many radians as the tracker's (`rbt.poseCommandSpread`), for a limb's
    // stiffness N4a's sigma - and the spreads are not all sigma.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var tracking: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer tracking.deinit();
    var posing: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse
        return error.SkipZigTest;
    defer posing.deinit();
    const Learner: type = learner.Learner(zn_mlp);
    var tracker_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var pose_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const options: learner.Options = DanceLearning.options;
    const tracker: *Learner =
        try .init(testing_allocator, &tracker_pipe, tracking.fleet, tracking.rule, tracking.sites, options);
    defer tracker.deinit();
    const poser: *Learner =
        try .init(testing_allocator, &pose_pipe, posing.fleet, posing.rule, posing.sites, options);
    defer poser.deinit();
    _ = try tracker.learnRound();
    _ = try poser.learnRound();
    const width: usize = tracker.layout.action_width;
    const joint_numbers: usize = rbt.actionSize(&posing.task.imported.model);
    for (tracker.exploration_spreads) |spread| {
        try expect(spread == options.exploration);
    }
    var differs_from_sigma: u32 = 0;
    for (poser.exploration_spreads[0..joint_numbers]) |spread| {
        differs_from_sigma += @intFromBool(@abs(spread - options.exploration) > 1.0e-4);
    }
    for (poser.exploration_spreads[joint_numbers..]) |spread| {
        try expect(spread == options.exploration);
    }
    try expect(differs_from_sigma > 0);
    const rows: usize = tracker.window.kept * tracking.fleet.options.envs;
    var largest_gap: f32 = 0;
    for (0..rows) |row| {
        const tracker_chosen: []const f32 = tracker.window.records[row].chosen;
        const tracker_alone: []const f32 = tracker.window.policy_alone[row * width ..][0..width];
        const pose_chosen: []const f32 = poser.window.records[row].chosen;
        const pose_alone: []const f32 = poser.window.policy_alone[row * width ..][0..width];
        for (0..width) |number| {
            const draw: f32 = (tracker_chosen[number] - tracker_alone[number]) / options.exploration;
            const explored: f32 = pose_chosen[number] - pose_alone[number];
            const gap: f32 = @abs(explored - poser.exploration_spreads[number] * draw);
            largest_gap = @max(largest_gap, gap);
        }
    }
    try expect(largest_gap < 1.0e-4);
    report.print("\n  explored in the command's measure: {d} of {d} joint numbers off sigma, {d} rows, gap {e:.2}", .{
        differs_from_sigma,
        joint_numbers,
        rows,
        largest_gap,
    });
}

test "robot_dynaflow_learner: the critic at the window's end - fresh, the window's constant; fit, its own (5.7)" {
    // DF4's learner with the critic on (`Options.critic`), two rounds. Each round's window is walked back as the
    // learner walks it - its ends valued by the critic - and then again with the window's constant
    // (`Learner.walkBack(null)`), and the two walks' targets compared. A FRESH critic is the constant (DF5: its head's
    // weights zero, its bias set to it): every end valued as the constant but for V's f32 rounding, no gradient, the
    // targets the same as the constant's. FIT ONCE, it values the ends itself: the targets move away from the
    // constant's. Each round's fit takes every row of the window.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.critic = true;
    options.critic_options.hidden_widths = .{ 32, 16 };
    const own: *Learner = try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const window_critic: *resident.SimulatorCritic = own.critic orelse return error.TestUnexpectedResult;
    const critic_targets: []f32 = try arena.alloc(f32, own.window.targets.len);
    var target_gaps: [2]f32 = undefined;
    var end_values: [2]f32 = undefined;
    var alive_values: [2]f32 = undefined;
    for (&target_gaps, &end_values, &alive_values, 0..) |*target_gap, *end_value, *alive_value, round| {
        const measures: learner.RoundMeasures = try own.learnRound();
        @memcpy(critic_targets, own.window.targets);
        end_value.* = measures.critic_end_value;
        alive_value.* = own.window.aliveValue();
        if (round == 0) {
            for (window_critic.end_values) |value| {
                try expect(@abs(value - alive_value.*) <= 1.0e-5 * alive_value.*);
            }
            for (window_critic.end_positions, window_critic.end_velocities) |position_slope, velocity_slope| {
                try expect(position_slope == 0 and velocity_slope == 0);
            }
        }
        const fit: robot_critic.FitReport = measures.critic_fit;
        try expect(fit.rows_used == own.window.rowCount() and isFinite(fit.first_loss) and isFinite(fit.last_loss));
        _ = try own.walkBack(null);
        var largest_gap: f32 = 0;
        for (critic_targets, own.window.targets) |critic_target, constant_target| {
            largest_gap = @max(largest_gap, @abs(critic_target - constant_target));
        }
        target_gap.* = largest_gap;
    }
    report.print("\n  critic: ends {d:.4} and {d:.4} (the constant {d:.4} and {d:.4}); the targets moved {e:.3}, " ++
        "then {e:.3}", .{
        end_values[0],
        end_values[1],
        alive_values[0],
        alive_values[1],
        target_gaps[0],
        target_gaps[1],
    });
    try expect(window_critic.failed_rounds == 0 and window_critic.nonfinite_ends == 0);
    try expect(target_gaps[0] <= 1.0e-6);
    try expect(target_gaps[1] > 100.0 * @max(target_gaps[0], 1.0e-6));
}

/// DF4's learner on a fleet commanded by pose in form `command` (`track.CommandForm.pose` or `.own_pose`: the student's
/// form, its servo's targets on no reference, as the generative regime needs), its episodes three decisions long, so
/// that each character begins a second episode inside the six-decision window. An episode's first choice is blended
/// into the action before the fleet began it with (`Fleet.actionBefore`): commanded from the ranges' middle, its start
/// pose's command - not zero, the middle of every joint's range, a pose no start is in; commanded from the body's own
/// pose, zero - a move of nothing, which holds the pose it starts in - and its limbs' stiffnesses at zero in both. The
/// window's first decision gave, before its choice, the commands of the poses the characters stood in - made here apart
/// from the learner (`rbt.poseCommandsOf`) - or zeros from the own pose; the decision after each restart gave a command
/// too, not zeros - or zeros again from the own pose; the round walks back with every gradient finite.
fn expectEpisodesBeginAsTheirFormSays(command: track.CommandForm) !void {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, command, 3)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const m: *const rbt.Model = fleet.m;
    const characters: usize = fleet.options.envs;
    const width: usize = fleet.action_width;
    const joint_numbers: usize = rbt.actionSize(m);
    const start_commands: []f32 = try arena.alloc(f32, characters * joint_numbers);
    for (0..characters) |character| {
        const pose_command: []f32 = start_commands[character * joint_numbers ..][0..joint_numbers];
        const pose: []const f32 = fleet.data[character].joint_positions;
        rbt.poseCommandsOf(m, fleet.rotation_boxes, fleet.options.action_scale, pose, pose_command);
    }
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner =
        try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, DanceLearning.options);
    defer own.deinit();
    const measures: learner.RoundMeasures = try own.learnRound();
    report.print("\n  {t}: T {d:.4}, {d} episodes ended, {d} chunks; gradients' median norm {d:.3}", .{
        command,
        measures.mean_term,
        measures.ended,
        measures.chunks,
        measures.statistics.median_norm,
    });
    try expect(measures.ended == 2 * characters);
    try expect(measures.statistics.nonfinite == 0 and isFinite(measures.statistics.median_norm));
    const starts_from_own_pose: bool = command == .own_pose;
    for (0..characters) |character| {
        const first: []const f32 = own.window.records[own.window.rowOf(0, character)].given_before;
        const start_command: []const f32 = start_commands[character * joint_numbers ..][0..joint_numbers];
        const after_restart: []const f32 = own.window.records[own.window.rowOf(3, character)].given_before;
        var largest_command: f32 = 0;
        for (after_restart[0..joint_numbers]) |number| {
            largest_command = @max(largest_command, @abs(number));
        }
        if (starts_from_own_pose) {
            for (first[0..joint_numbers]) |number| {
                try expect(number == 0);
            }
            try expect(largest_command == 0);
        } else {
            try expectEqualSlices(f32, start_command, first[0..joint_numbers]);
            try expect(largest_command > 0);
        }
        for (first[joint_numbers..width], after_restart[joint_numbers..width]) |first_stiffness, later_stiffness| {
            try expect(first_stiffness == 0 and later_stiffness == 0);
        }
    }
}

test "robot_dynaflow_learner: commanded by pose - each episode begins from its start pose's command (5.3a)" {
    try expectEpisodesBeginAsTheirFormSays(.pose);
}

test "robot_dynaflow_learner: commanded from the body's own pose - each episode begins from a move of nothing (D21)" {
    try expectEpisodesBeginAsTheirFormSays(.own_pose);
}

/// GENO ON THE DANCE FOR THE SAMPLER: one character 2 s into the dance's 5-15 s stretch, two physics steps a decision,
/// the limbs' stiffness in its action; a normaliser drawn at random, the root target on; the condition's sites.
/// Memory: the arena's.
const GenoSampling = struct {
    task: *robot_geno.GenoTask,
    fleet: *track.Fleet,
    rule: dynaflow.BlockRule,
    sites: dynaflow.ConditionSites,

    fn init(arena: Allocator, random: Random) !?GenoSampling {
        const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
        const m: *rbt.Model = &task.imported.model;
        const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(task.imported.names) orelse return null;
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
        const sampling: GenoSampling = .{
            .task = task,
            .fleet = fleet,
            .rule = .{ .normalizer = .{ .mean = mean, .spread = spread }, .root_target = true, .decision_steps = 2 },
            .sites = sites,
        };
        return sampling;
    }

    fn deinit(sampling: *GenoSampling) void {
        sampling.fleet.deinit();
        sampling.task.deinit();
    }
};

test "robot_track: a look-ahead's copy steps as the character does, and leaves it as it was (DF7)" {
    // Three decisions of random choices played on a copy of character 0 (`track.CharacterApart`), then the same
    // choices given to the fleet's own step: on the robot's floor the copy's state after each decision is the
    // character's, to the bit - the look-ahead is the true physics - and the look-ahead before them left the
    // character, its filter and its clock as they were, to the bit.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(113);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const fleet: *track.Fleet = sampling.fleet;
    const m: *const rbt.Model = fleet.m;
    const d: *rbt.Data = &fleet.data[0];
    const width: usize = fleet.action_width;
    const decisions: usize = 3;
    const shares: track.DecisionShares = .{ .offsets = 0.25, .stiffnesses = 0.5 };
    const chosen: []f32 = try arena.alloc(f32, decisions * width);
    for (chosen) |*number| {
        number.* = 0.3 * random.floatNorm(f32);
    }
    const given: []f32 = try arena.alloc(f32, width);
    @memset(given, 0);
    const positions_before: []f32 = try arena.dupe(f32, d.joint_positions);
    const velocities_before: []f32 = try arena.dupe(f32, d.joint_velocities);
    const applied_before: []f32 = try arena.dupe(f32, fleet.applied_actions[0..width]);
    const clock_before: rbt.ReferenceClock = fleet.clockOf(0);
    // THE LOOK-AHEAD, each decision's state kept.
    var apart: track.CharacterApart = try .init(arena, fleet);
    apart.take(fleet, 0, given);
    var clock: rbt.ReferenceClock = fleet.clockOf(0);
    const copy_positions: []f32 = try arena.alloc(f32, decisions * m.coordinate_count);
    const copy_velocities: []f32 = try arena.alloc(f32, decisions * m.dof_count);
    for (0..decisions) |decision| {
        const choice: []const f32 = chosen[decision * width ..][0..width];
        clock = try apart.decide(fleet, fleet.clip_of[0], clock, choice, shares);
        @memcpy(copy_positions[decision * m.coordinate_count ..][0..m.coordinate_count], apart.data.joint_positions);
        @memcpy(copy_velocities[decision * m.dof_count ..][0..m.dof_count], apart.data.joint_velocities);
    }
    try expectEqualSlices(f32, positions_before, d.joint_positions);
    try expectEqualSlices(f32, velocities_before, d.joint_velocities);
    try expectEqualSlices(f32, applied_before, fleet.applied_actions[0..width]);
    try expect(std.meta.eql(clock_before, fleet.clockOf(0)));
    // THE FLEET's OWN STEPS, the same choices through the same filter.
    const joint_numbers: usize = rbt.actionSize(m);
    var largest_move: f32 = 0;
    for (0..decisions) |decision| {
        const choice: []const f32 = chosen[decision * width ..][0..width];
        for (given, choice, 0..) |*given_number, choice_number, number| {
            given_number.* = rbt.givenAtDecision(choice_number, given_number.*, shares.of(number, joint_numbers));
        }
        _ = fleet.step(given);
        try expect(!fleet.dones[0]);
        const copy_at: []const f32 = copy_positions[decision * m.coordinate_count ..][0..m.coordinate_count];
        try expectEqualSlices(f32, copy_at, d.joint_positions);
        try expectEqualSlices(f32, copy_velocities[decision * m.dof_count ..][0..m.dof_count], d.joint_velocities);
        for (copy_at, positions_before) |now, before| {
            largest_move = @max(largest_move, @abs(now - before));
        }
    }
    report.print("\n  DF7 look-ahead: the copy is the character to the bit, {d:.4} moved at most", .{largest_move});
    try expect(largest_move > 1.0e-3);
}

test "robot_dynaflow_learner: the sampler - a step from t0 = 0.99 is the policy on today's row; five look ahead (DF7)" {
    // TRACKING (one step from t0 = 0.99): the sampler's chunk is the policy's output on the row the learner makes -
    // X_t a hundredth of the way from X_1 to the noise, every decision at t = 0.99 - to the bit. GENERATION (five steps
    // from the noise): four look-aheads, a finite chunk, and the fleet's character where it was.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(127);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const fleet: *track.Fleet = sampling.fleet;
    const m: *const rbt.Model = fleet.m;
    const times_ahead = [_]u32{4};
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = fleet.action_width,
    };
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, layout, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    for (weights) |*number| {
        number.* = 0.05 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    var tracking: Sampler = try .init(arena, fleet, sampling.rule, layout, .{});
    var generation: Sampler = try .init(arena, fleet, sampling.rule, layout, .{ .start_time = 0, .steps = 5 });
    const noise: []f32 = try arena.alloc(f32, layout.chunkWidth());
    for (noise) |*number| {
        number.* = random.floatNorm(f32);
    }
    const condition: []f32 = try arena.alloc(f32, layout.condition_width);
    const masks = [_]dynaflow.SiteMask{dynaflow.every_site};
    const scratch: dynaflow.BlockScratch = tracking.scratch;
    dynaflow.conditionInto(fleet, 0, sampling.rule, sampling.sites, scratch, &times_ahead, &masks, condition);
    const given: []f32 = try arena.alloc(f32, layout.action_width);
    for (given) |*number| {
        number.* = 0.1 * random.floatNorm(f32);
    }
    const chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    try tracking.chunkFor(fleet, &policy.host, policy.mirror, 0, noise, condition, given, chunk);
    try expect(tracking.look_aheads == 0);
    // Today's row: the learner's, at t = 0.99 every decision.
    track.stateOf(m, &fleet.data[0], scratch.simulated);
    const viewer: rbt.Pose = dynaflow.bodyPose(scratch.simulated.*, fleet.root);
    const clean: []f32 = try arena.alloc(f32, layout.chunkWidth());
    dynaflow.targetChunk(fleet, 0, sampling.rule, scratch, viewer, clean);
    const times = [_]f32{ 0.99, 0.99, 0.99 };
    const flow: dynaflow.FlowPart = .{ .noise = noise, .clean = clean, .times = &times };
    const row: []f32 = try arena.alloc(f32, layout.inputWidth());
    dynaflow.chunkRowInto(fleet, 0, sampling.rule, scratch, layout, flow, condition, given, row);
    const expected: []f32 = try arena.alloc(f32, layout.outputWidth());
    policy.act(policy.mirror, row, expected);
    try expectEqualSlices(f32, expected, chunk);
    // Generation: four look-aheads, the character untouched.
    const positions_before: []f32 = try arena.dupe(f32, fleet.data[0].joint_positions);
    try generation.chunkFor(fleet, &policy.host, policy.mirror, 0, noise, condition, given, chunk);
    try expect(generation.look_aheads == 4);
    try expectEqualSlices(f32, positions_before, fleet.data[0].joint_positions);
    var largest: f32 = 0;
    for (chunk) |number| {
        try expect(isFinite(number));
        largest = @max(largest, @abs(number));
    }
    report.print("\n  DF7 sampler: tracking equals today's row's to the bit; generation's largest choice {d:.4}", .{
        largest,
    });
}

test "robot_dynaflow: how much of his leader's pose is under his choice, by the flow time (v10's 4.26)" {
    const lean: dynaflow.Lean = .while_following;
    try expect(lean.isOn() and lean.isUsable());
    // Nothing at any of the five looks of a motion made from noise, nor at 0.9; half of it halfway; then all of it.
    for ([_]f32{ 0, 0.2, 0.4, 0.6, 0.8, 0.9 }) |time| {
        try expect(lean.weightAt(time) == 0);
    }
    const halfway: f32 = 0.925;
    try expect(@abs(lean.weightAt(halfway) - 0.5) < 1.0e-4);
    for ([_]f32{ dynaflow.tracking_regime_from, 0.99, 1 }) |time| {
        try expect(lean.weightAt(time) == 1);
    }
    // By default never, and two times in the wrong order are no lean.
    const never: dynaflow.Lean = .{};
    try expect(!never.isOn() and never.isUsable() and never.weightAt(1) == 0);
    const backwards: dynaflow.Lean = .{ .from = 0.95, .whole_from = 0.9 };
    try expect(!backwards.isUsable());
}

/// THE CLIP's POSE AT FRAME `frame` AS A COMMAND, read from the clip itself: what a leader playing it frame by frame
/// is at that moment (`rbt.poseCommandsOf`).
fn clipCommands(learning: *const DanceLearning, frame: u32, out_commands: []f32) void {
    const fleet: *const track.Fleet = learning.fleet;
    const clip: *const dance.Clip = &learning.task.clip;
    const root_len: usize = clip.nq - fleet.m.coordinate_count;
    const pose: []const f32 = clip.pose(frame)[root_len..];
    rbt.poseCommandsOf(fleet.m, fleet.rotation_boxes, fleet.options.action_scale, pose, out_commands);
}

test "robot_dynaflow_learner: leaning, a policy that answers nothing gives his leader's pose, on time (v10's 4.26)" {
    // A policy of zero weights answers zeros to every row. LED (one look at 0.99) and leaning, what it gives through
    // the decision's filter, a quarter of the way to each choice, is the leader's own pose one, two and three
    // decisions on, read here from the clip: whole and on time, where a quarter of the way to that pose itself would
    // come late. The stiffnesses get nothing. FROM THE NOISE (five looks) nothing is under his choice, and nothing
    // where the layout does not lean: the zeros that were answered.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const m: *const rbt.Model = fleet.m;
    const times_ahead = [_]u32{4};
    const upright: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = fleet.action_width,
    };
    var leaning: dynaflow.ChunkLayout = upright;
    leaning.lean = .while_following;
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, leaning, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    @memset(weights, 0);
    policy.setWeights(weights);
    const noise: []f32 = try arena.alloc(f32, leaning.chunkWidth());
    @memset(noise, 0.5);
    const condition: []f32 = try arena.alloc(f32, leaning.condition_width);
    @memset(condition, 0);
    // Character 0 stands at frame 120 and a decision is two frames: the clip's poses there, and at the three
    // decisions' ends.
    const joint_numbers: usize = rbt.actionSize(m);
    const led: []f32 = try arena.alloc(f32, 4 * joint_numbers);
    for (0..4) |decision| {
        const frame: u32 = 120 + 2 * _u32(decision);
        clipCommands(&learning, frame, led[decision * joint_numbers ..][0..joint_numbers]);
    }
    const given: []f32 = try arena.alloc(f32, leaning.action_width);
    @memset(given, 0);
    @memcpy(given[0..joint_numbers], led[0..joint_numbers]);
    const chunk: []f32 = try arena.alloc(f32, leaning.outputWidth());
    var follower: Sampler = try .init(arena, fleet, learning.rule, leaning, .{});
    try follower.chunkFor(fleet, &policy.host, policy.mirror, 0, noise, condition, given, chunk);
    const filter: f32 = follower.settings.shares.offsets;
    try expect(filter == 0.25);
    var farthest: f32 = 0;
    var farthest_moved: f32 = 0;
    for (0..3) |decision| {
        const choices: []const f32 = chunk[decision * leaning.action_width ..][0..leaning.action_width];
        const pose: []const f32 = led[(decision + 1) * joint_numbers ..][0..joint_numbers];
        for (given[0..joint_numbers], choices[0..joint_numbers], pose, 0..) |*number, choice, command, joint_number| {
            number.* = rbt.givenAtDecision(choice, number.*, filter);
            farthest = @max(farthest, @abs(number.* - command));
            farthest_moved = @max(farthest_moved, @abs(command - led[joint_number]));
        }
        for (choices[joint_numbers..]) |stiffness| {
            try expect(stiffness == 0);
        }
    }
    report.print("\n  a policy that answers nothing: {e:.2} from his leader's pose, which moved {d:.3}", .{
        farthest,
        farthest_moved,
    });
    try expect(farthest_moved > 1.0e-2);
    try expect(farthest < 1.0e-4);
    // From the noise, and without a lean.
    var from_noise: Sampler = try .init(arena, fleet, learning.rule, leaning, .{ .start_time = 0, .steps = 5 });
    var alone: Sampler = try .init(arena, fleet, learning.rule, upright, .{});
    for ([_]*Sampler{ &from_noise, &alone }) |sampler| {
        @memset(chunk, 1);
        try sampler.chunkFor(fleet, &policy.host, policy.mirror, 0, noise, condition, given, chunk);
        for (chunk) |choice| {
            try expect(choice == 0);
        }
    }
}

test "robot_dynaflow_learner: leaning, his choices hold his leader's pose and his lesson does not (v10's 4.26)" {
    // One round of two characters, every chunk at a flow time of its own, half of them tracking's. EACH CHUNK's
    // CHOICES less what the network answers its row, made again with the weights the round acted with, are what the
    // clip says is under them: P + 3 (P - the P before), a quarter being the filter's share, in the tracking regime;
    // nothing below 0.9. THE LESSON: every row of the last batch aims at its chunk's label less that.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.window_chunks = 3;
    options.lean = .while_following;
    options.draws = .{ .time_draw = .{ .tracking_share = .{ .share = 0.5 } }, .time_per_chunk = true };
    const own: *Learner = try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const acting: []f32 = try arena.dupe(f32, own.policy.mirror);
    _ = try own.learnRound();
    const layout: dynaflow.ChunkLayout = own.layout;
    const width: usize = layout.action_width;
    const input_width: usize = layout.inputWidth();
    const output_width: usize = layout.outputWidth();
    const joint_numbers: usize = rbt.actionSize(learning.fleet.m);
    const answer: []f32 = try arena.alloc(f32, output_width);
    const before: []f32 = try arena.alloc(f32, joint_numbers);
    const after: []f32 = try arena.alloc(f32, joint_numbers);
    const under: []f32 = try arena.alloc(f32, own.chunk_count * output_width);
    @memset(under, 0);
    var following: u32 = 0;
    var from_noise: u32 = 0;
    var farthest: f32 = 0;
    for (0..own.chunk_count) |chunk| {
        const time: f32 = own.chunk_times[chunk];
        const is_following: bool = time >= dynaflow.tracking_regime_from;
        const is_from_noise: bool = time <= 0.9;
        if (!is_following and !is_from_noise) {
            // Between the two, a share of it: the first test's.
            continue;
        }
        following += @intFromBool(is_following);
        from_noise += @intFromBool(is_from_noise);
        const start_frame: u32 = if (own.chunk_characters[chunk] == 0) 120 else 300;
        const first_frame: u32 = start_frame + 2 * own.chunk_firsts[chunk];
        const chunk_under: []f32 = under[chunk * output_width ..][0..output_width];
        if (is_following) {
            for (0..layout.decisions) |place| {
                const frame: u32 = first_frame + 2 * _u32(place);
                clipCommands(&learning, frame, before);
                clipCommands(&learning, frame + 2, after);
                for (chunk_under[place * width ..][0..joint_numbers], before, after) |*number, pose_before, pose| {
                    number.* = pose + 3 * (pose - pose_before);
                }
            }
        }
        own.policy.act(acting, own.rows[chunk * input_width ..][0..input_width], answer);
        const choices: []const f32 = own.outputs[chunk * output_width ..][0..output_width];
        for (choices, answer, chunk_under) |choice, answered, expected| {
            farthest = @max(farthest, @abs(choice - answered - expected));
        }
    }
    try expect(following > 0 and from_noise > 0);
    try expect(farthest < 1.0e-4);
    var taught_rows: u32 = 0;
    var farthest_target: f32 = 0;
    for (0..options.policy.rows) |batch_row| {
        const inputs: []const f32 = own.batch_inputs[batch_row * input_width ..][0..input_width];
        const chunk: usize = for (0..own.chunk_count) |candidate| {
            if (eql(f32, inputs, own.rows[candidate * input_width ..][0..input_width])) {
                break candidate;
            }
        } else return error.TestUnexpectedResult;
        const time: f32 = own.chunk_times[chunk];
        const is_checked: bool = time >= dynaflow.tracking_regime_from or time <= 0.9;
        if (!is_checked) {
            continue;
        }
        taught_rows += 1;
        const targets: []const f32 = own.batch_targets[batch_row * output_width ..][0..output_width];
        const labels: []const f32 = own.labels[chunk * output_width ..][0..output_width];
        for (targets, labels, under[chunk * output_width ..][0..output_width]) |target, label, expected| {
            farthest_target = @max(farthest_target, @abs(target - (label - expected)));
        }
    }
    report.print("\n  leaning: {d} chunks following and {d} from noise, {e:.2} from the clip's; {d} rows taught, " ++
        "{e:.2} from theirs", .{
        following,
        from_noise,
        farthest,
        taught_rows,
        farthest_target,
    });
    try expect(taught_rows > 0);
    try expect(farthest_target < 1.0e-4);
}

/// A CHUNK ROLLED BY HAND on a copy of its own of character `character` of `fleet` (`track.CharacterApart`), as a
/// look-ahead rolls one: `choices` through the decision's filter (`shares`) from `given_before`, each decision's block
/// read from `viewer` (`dynaflow.rolledBlockOfData`), into `out_rolled` - and where given, the copy's bodies in the
/// world after each decision into `out_positions` (the body count a decision). Memory: the copy in `arena`.
fn rollChunkByHand(
    arena: Allocator,
    fleet: *track.Fleet,
    character: usize,
    rule: dynaflow.BlockRule,
    scratch: dynaflow.BlockScratch,
    layout: dynaflow.ChunkLayout,
    shares: track.DecisionShares,
    viewer: rbt.Pose,
    given_before: []const f32,
    choices: []const f32,
    out_rolled: []f32,
    out_positions: ?[]Vec,
) !void {
    var apart: track.CharacterApart = try .init(arena, fleet);
    apart.take(fleet, character, given_before);
    var clock: rbt.ReferenceClock = fleet.clockOf(character);
    const clip_index: usize = fleet.clip_of[character];
    const width: usize = layout.action_width;
    const block_width: usize = dynaflow.blockWidth(layout.feature_count);
    const body_count: usize = fleet.m.body_count;
    var state: track.State = try .init(arena, body_count);
    for (0..layout.decisions) |decision| {
        const chosen: []const f32 = choices[decision * width ..][0..width];
        clock = try apart.decide(fleet, clip_index, clock, chosen, shares);
        const block: []f32 = out_rolled[decision * block_width ..][0..block_width];
        dynaflow.rolledBlockOfData(fleet, character, apart.data, rule, scratch, viewer, block);
        if (out_positions) |positions| {
            track.stateOf(fleet.m, apart.data, &state);
            @memcpy(positions[decision * body_count ..][0..body_count], state.positions);
        }
    }
}

test "robot_dynaflow_learner: the shortcut's target - two half jumps rolled, X1* aimed where they land (DF13)" {
    // Character 0 of the sampling fleet, a small policy of random weights, a point X_t of random numbers at t = 0.25:
    // the target of one jump of D = 0.5, its halves told 0.25 (`ChunkSampler.shortcutTarget`), against the same made
    // by hand - each half the policy's chunk on the row at the point, told 0.25, rolled on a copy of its own
    // (`rollChunkByHand`) and read from the character's root, the point moved half a jump toward it; then
    // X1* = X_t + (1 - t) (X'' - X_t) / D - to the bit. X1* is neither X_t nor the first half's landing, and the
    // fleet's character stands where it stood. X1* is the two halves' X1-hats weighed by `ShortcutWeights` - a
    // quarter and three quarters here, X_t's part gone - to f32's rounding; and where X1*'s decisions put the bodies
    // in the world (F2b) is the halves' rolled bodies weighed so, to the bit.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(151);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const fleet: *track.Fleet = sampling.fleet;
    const m: *const rbt.Model = fleet.m;
    const times_ahead = [_]u32{4};
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = fleet.action_width,
    };
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, layout, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    for (weights) |*number| {
        number.* = 0.05 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    var sampler: Sampler = try .init(arena, fleet, sampling.rule, layout, .{});
    const hand: Sampler = try .init(arena, fleet, sampling.rule, layout, .{});
    const point: []f32 = try arena.alloc(f32, layout.chunkWidth());
    for (point) |*number| {
        number.* = random.floatNorm(f32);
    }
    const condition: []f32 = try arena.alloc(f32, layout.condition_width);
    const masks = [_]dynaflow.SiteMask{dynaflow.every_site};
    const scratch: dynaflow.BlockScratch = hand.scratch;
    dynaflow.conditionInto(fleet, 0, sampling.rule, sampling.sites, scratch, &times_ahead, &masks, condition);
    const given: []f32 = try arena.alloc(f32, layout.action_width);
    for (given) |*number| {
        number.* = 0.1 * random.floatNorm(f32);
    }
    const time: f32 = 0.25;
    const jump: f32 = 0.5;
    const half: f32 = 0.25;
    const positions_before: []f32 = try arena.dupe(f32, fleet.data[0].joint_positions);
    const target: []f32 = try arena.alloc(f32, layout.chunkWidth());
    const position_count: usize = layout.decisions * m.body_count;
    const target_positions: []Vec = try arena.alloc(Vec, position_count);
    const made: bool = try sampler.shortcutTarget(
        fleet,
        &policy.host,
        policy.mirror,
        0,
        point,
        time,
        jump,
        half,
        condition,
        given,
        target,
        target_positions,
    );
    try expect(made);
    try expectEqualSlices(f32, positions_before, fleet.data[0].joint_positions);
    // By hand.
    track.stateOf(m, &fleet.data[0], scratch.simulated);
    const viewer: rbt.Pose = dynaflow.bodyPose(scratch.simulated.*, fleet.root);
    const shares: track.DecisionShares = (learner.SamplerSettings{}).shares;
    const moving: []f32 = try arena.dupe(f32, point);
    const row: []f32 = try arena.alloc(f32, layout.inputWidth());
    const chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    const rolled: []f32 = try arena.alloc(f32, layout.chunkWidth());
    const first_landing: []f32 = try arena.alloc(f32, layout.chunkWidth());
    const times: []f32 = try arena.alloc(f32, layout.decisions);
    const rolled_positions: []Vec = try arena.alloc(Vec, position_count);
    const first_positions: []Vec = try arena.alloc(Vec, position_count);
    const half_starts = [2]f32{ time, time + half };
    for (half_starts, 0..) |time_from, half_index| {
        @memset(times, time_from);
        const rule: dynaflow.BlockRule = sampling.rule;
        dynaflow.chunkRowAtPointInto(fleet, 0, rule, scratch, layout, moving, times, half, condition, given, row);
        policy.act(policy.mirror, row, chunk);
        try rollChunkByHand(
            arena,
            fleet,
            0,
            rule,
            scratch,
            layout,
            shares,
            viewer,
            given,
            chunk,
            rolled,
            rolled_positions,
        );
        if (half_index == 0) {
            @memcpy(first_landing, rolled);
            @memcpy(first_positions, rolled_positions);
        }
        for (moving, rolled) |*number, landed| {
            number.* = zn.xPredictionStep(f32, number.*, landed, time_from, time_from + half);
        }
    }
    const scale: f32 = (1 - time) / jump;
    const expected: []f32 = try arena.alloc(f32, layout.chunkWidth());
    for (expected, point, moving) |*aimed, start, landed| {
        aimed.* = start + scale * (landed - start);
    }
    try expectEqualSlices(f32, expected, target);
    var from_point: f32 = 0;
    var from_first: f32 = 0;
    for (target, point, first_landing) |aimed, start, landing| {
        from_point = @max(from_point, @abs(aimed - start));
        from_first = @max(from_first, @abs(aimed - landing));
    }
    try expect(from_point > 1.0e-2 and from_first > 1.0e-2);
    // X1* in the two halves' X1-hats alone, A the first's landing and B the second's (`rolled`, the last roll).
    const halves: learner.ShortcutWeights = .of(time, jump);
    try expect(halves.first_half == 0.25 and halves.second_half == 0.75);
    var worst_gap: f32 = 0;
    for (target, first_landing, rolled) |aimed, first, second| {
        const weighed: f32 = halves.first_half * first + halves.second_half * second;
        worst_gap = @max(worst_gap, @abs(weighed - aimed) / @max(1, @abs(aimed)));
    }
    try expect(worst_gap < 1.0e-5);
    // Where its decisions put the bodies in the world: the halves' rolled bodies, weighed so.
    const first_weight: Vec = splat(halves.first_half);
    const second_weight: Vec = splat(halves.second_half);
    for (target_positions, first_positions, rolled_positions) |aimed, first, second| {
        try expectEqual(first_weight * first + second_weight * second, aimed);
    }
    report.print("\n  DF13 target: the hand's to the bit; X1* at most {d:.3} from X_t, {d:.3} from A; the " ++
        "weighed mean of A and B within {e:.2} of it", .{
        from_point,
        from_first,
        worst_gap,
    });
}

test "robot_dynaflow_learner: the shortcut and self-teaching from a window on - none before it, the same draws after" {
    // F3 (robotgpu_plan.md v9): a night's run starts from scratch and is taught to jump, or by its own generation,
    // from a window on. Before it no character jumps or self-teaches, every share at 1; from it, each window draws
    // what a run on from its first window draws - at a share of a half, character by character.
    const rng: zn.Rng = .init(5);
    const jumping_later: learner.Shortcut = .{ .share = 1, .from_window = 144 };
    const teaching_later: learner.SelfTeaching = .{ .share = 1, .from_window = 144 };
    const half_later: learner.Shortcut = .{ .share = 0.5, .from_window = 144 };
    const half_from_start: learner.Shortcut = .{ .share = 0.5 };
    const half_teaching_later: learner.SelfTeaching = .{ .share = 0.5, .from_window = 144 };
    const half_teaching_from_start: learner.SelfTeaching = .{ .share = 0.5 };
    var jumps_after: u32 = 0;
    for (0..16) |character_index| {
        const character: u32 = @intCast(character_index);
        try expect(!jumping_later.isJumping(rng, 143, character));
        try expect(jumping_later.isJumping(rng, 144, character));
        try expect(!teaching_later.isTeaching(rng, 143, character));
        try expect(teaching_later.isTeaching(rng, 144, character));
        const jumps: bool = half_later.isJumping(rng, 200, character);
        try expect(jumps == half_from_start.isJumping(rng, 200, character));
        const teaches: bool = half_teaching_later.isTeaching(rng, 200, character);
        try expect(teaches == half_teaching_from_start.isTeaching(rng, 200, character));
        jumps_after += @intFromBool(jumps);
    }
    // A half drawn, not all or none: the comparison above is not one of two constants.
    try expect(jumps_after > 0 and jumps_after < 16);
}

test "robot_dynaflow_learner: the critic leaves out the chunks aimed at their own targets - every one jumping (F2)" {
    // Two characters on Geno's dance, the critic on and every character jumping (`Shortcut.share` 1): each chunk's
    // terms are earned against X1*, not the reference whose value the critic learns. One round: every chunk jumped,
    // and the critic's fit learned from no row - each target not a number - leaving out the window's every row
    // (`Learner.ownTargetRowsLeftOut`). The critic's own test, without the shortcut, takes every row.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.window_chunks = 1;
    options.critic = true;
    options.critic_options.hidden_widths = .{ 32, 16 };
    options.shortcut = .{ .share = 1, .levels = 3, .weight = 3 };
    const own: *Learner = try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const measures: learner.RoundMeasures = try own.learnRound();
    try expect(measures.jumped_chunks == measures.chunks and measures.failed_jumps == 0);
    const fit: robot_critic.FitReport = measures.critic_fit;
    try expect(fit.rows_used == 0 and fit.rows_left_out == own.window.rowCount());
}

/// How many of a window's rows flag a deviation end kept as a termination (`gradient.Window.deviated`).
fn deviatedRows(window: *const gradient.Window) u32 {
    var flagged: u32 = 0;
    for (window.deviated[0..window.rowCount()]) |is_deviation| {
        flagged += @intFromBool(is_deviation);
    }
    return flagged;
}

test "robot_dynaflow_learner: the deviation end kept as a termination - its rows flagged, its ends lost and up (F1)" {
    // Two characters on Geno's dance, their episodes ending under SuperMimic's fall with a deviation end of a
    // millimetre and no grace (`track.taskTermination`): a root a millimetre off its reference's ends an episode within
    // a decision or two, the character up. One round with the deviation end kept as a termination
    // (`Options.deviation_terminates`): its ends lost the reference and did not fall (`RoundMeasures.lost`, `.fell`),
    // and the window flags a deviation end in as many rows (`gradient.Window.deviated`) - each lost with the
    // character up, no other. A round after it without the switch flags none, its ends lost all the same.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    var drifting_task: track.Task = fleet.options.task;
    drifting_task.termination_rule = .super_mimic_fall;
    drifting_task.drift_end = 0.001;
    drifting_task.termination.grace_steps = 0;
    fleet.options.task.termination = track.taskTermination(drifting_task, fleet.metres_scale);
    var options: learner.Options = DanceLearning.options;
    options.deviation_terminates = true;
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const kept: learner.RoundMeasures = try own.learnRound();
    const kept_flags: u32 = deviatedRows(&own.window);
    try expect(kept.lost > 0);
    try expectEqual(kept.lost - kept.fell, kept_flags);
    own.options.deviation_terminates = false;
    const unkept: learner.RoundMeasures = try own.learnRound();
    try expect(unkept.lost > 0);
    try expectEqual(@as(u32, 0), deviatedRows(&own.window));
    report.print("\n  F1 deviation end: {d} ends lost, {d} fell, {d} rows flagged; without the switch {d} lost, " ++
        "none flagged", .{ kept.lost, kept.fell, kept_flags, unkept.lost });
}

test "robot_dynaflow_learner: who strays and goes on is where he was, and is answered; the share opens (4.10)" {
    // Two characters on Geno's dance, a deviation end of a millimetre and no grace. Every one put back: nobody is
    // answered. Every one going on: each episode that ends with him up begins again where he is, more than the
    // millimetre off his reference still, and whoever writes his motions is told of it.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    var drifting_task: track.Task = fleet.options.task;
    drifting_task.termination_rule = .super_mimic_fall;
    drifting_task.drift_end = 0.001;
    drifting_task.termination.grace_steps = 0;
    fleet.options.task.termination = track.taskTermination(drifting_task, fleet.metres_scale);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *learner.Learner(zn_mlp) =
        try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, DanceLearning.options);
    defer own.deinit();
    const Seen = struct {
        answered: u32 = 0,
        nearest: f32 = 1.0e30,
        all_begun: bool = true,

        fn answer(context: *anyopaque, seen_fleet: *track.Fleet) void {
            const seen: *@This() = @ptrCast(@alignCast(context));
            for (seen_fleet.went_on, 0..) |went_on, character| {
                if (!went_on) {
                    continue;
                }
                const clip: *const dance.Clip = seen_fleet.clips[seen_fleet.clip_of[character]];
                const reference: [3]f32 = clip.pose(seen_fleet.frame[character])[0..3].*;
                const body: [3]f32 = seen_fleet.data[character].joint_positions[0..3].*;
                const between: Vec = vec(body[0] - reference[0], body[1] - reference[1], body[2] - reference[2]);
                const has_begun: bool = seen_fleet.dones[character] and seen_fleet.steps[character] == 0;
                seen.answered += 1;
                seen.nearest = @min(seen.nearest, length3(between));
                seen.all_begun = seen.all_begun and has_begun;
            }
        }
    };
    var seen: Seen = .{};
    own.answerer = .{ .context = &seen, .answerFn = Seen.answer };
    const put_back: learner.RoundMeasures = try own.learnRound();
    try expect(put_back.lost > put_back.fell);
    try expectEqual(@as(u32, 0), seen.answered);
    own.options.going_on = .{ .share = 1 };
    const went_on: learner.RoundMeasures = try own.learnRound();
    try expect(seen.answered > 0);
    try expectEqual(went_on.lost - went_on.fell, seen.answered);
    try expect(seen.all_begun and seen.nearest > drifting_task.drift_end);
    // Half of them once the share is open, two hours in: nobody as the training begins, a quarter after one hour, and
    // whoever went on then goes on still.
    const going_on: learner.GoingOn = .{ .share = 0.5, .full_hours = 2 };
    const rng: zn.Rng = .init(7);
    const windows: u32 = 40;
    const characters: u32 = 50;
    var counts: [3]u32 = @splat(0);
    for (0..windows) |window_index| {
        const window: u32 = @intCast(window_index);
        for (0..characters) |character_index| {
            const character: u32 = @intCast(character_index);
            var went_before: bool = false;
            for (&counts, [_]f32{ 0, 1, 5 }) |*count, hours| {
                const goes: bool = going_on.isGoingOn(rng, window, character, hours);
                try expect(goes or !went_before);
                count.* += @intFromBool(goes);
                went_before = goes;
            }
        }
    }
    // Within four standard deviations of 2,000 draws.
    const draws: f32 = _f32(windows * characters);
    try expectEqual(@as(u32, 0), counts[0]);
    try expectApproxEqAbs(@as(f32, 0.25), _f32(counts[1]) / draws, 0.039);
    try expectApproxEqAbs(@as(f32, 0.5), _f32(counts[2]) / draws, 0.045);
}

test "robot_dynaflow_learner: nobody goes on before the share opens, then all of it at once or along its line (4.10)" {
    const rng: zn.Rng = .init(11);
    const at_once: learner.GoingOn = .{ .share = 1, .from_hours = 0.8 };
    for ([_]f32{ 0, 0.4, 0.79 }) |before| {
        try expect(!at_once.isGoingOn(rng, 3, 5, before));
    }
    for ([_]f32{ 0.8, 0.81, 7 }) |after| {
        try expect(at_once.isGoingOn(rng, 3, 5, after));
    }
    // Along a line from one hour to three: none, a quarter, half, all - and nothing is owed for the hours before it.
    const along_a_line: learner.GoingOn = .{ .share = 0.6, .from_hours = 1, .full_hours = 3 };
    for ([_]f32{ 0, 1, 1.5, 2, 3, 9 }, [_]f32{ 0, 0, 0.25, 0.5, 1, 1 }) |hours, open| {
        try expectApproxEqAbs(open, along_a_line.openAt(hours), 1.0e-6);
    }
    // From the first round on, where no hour is said.
    const from_the_first: learner.GoingOn = .{ .share = 1 };
    try expect(from_the_first.isGoingOn(rng, 0, 0, 0));
}

test "robot_dynaflow_learner: the shortcut in the learner - every chunk jumps, told its jump, aimed at X1* (DF13)" {
    // Two characters on Geno's dance, ONE chunk a window, every character jumping (`Shortcut.share` 1, three levels,
    // weight 3). One round: every chunk jumped, none failed; each chunk's jump one of the ladder's (1, 1/2, 1/4) and
    // its flow time on that jump's grid; its row says its time at each decision and its jump after them
    // (`zn.flowTimeFeatures`), to the bit; the regression draws each chunk three times; and the squared term's target
    // each character played is no longer its reference's chunk X_1 at the window's start (`dynaflow.targetChunk`,
    // made here before the round) - it is X1*. Its world positions term aims where X1* puts the bodies (F2b): X1*'s
    // root, as its blocks see it from where the character stood, back in the world, is the aimed root at every
    // decision - X1*'s blocks and the aimed positions made two ways (`ChunkSampler.shortcutTarget`). And the round
    // reads the jumps' l in its parts over every decision they played, none as self-taught.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const characters: usize = fleet.options.envs;
    var options: learner.Options = DanceLearning.options;
    options.window_chunks = 1;
    options.shortcut = .{ .share = 1, .levels = 3, .weight = 3 };
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    // Each character's X_1 where the window begins, as its chunk's terms will make it, and the root it is seen from.
    const chunk_width: usize = own.layout.chunkWidth();
    const references: []f32 = try arena.alloc(f32, characters * chunk_width);
    const viewers: []rbt.Pose = try arena.alloc(rbt.Pose, characters);
    for (0..characters) |character| {
        track.stateOf(fleet.m, &fleet.data[character], own.scratch.simulated);
        const viewer: rbt.Pose = dynaflow.bodyPose(own.scratch.simulated.*, fleet.root);
        viewers[character] = viewer;
        const reference: []f32 = references[character * chunk_width ..][0..chunk_width];
        dynaflow.targetChunk(fleet, character, learning.rule, own.scratch, viewer, reference);
    }
    const measures: learner.RoundMeasures = try own.learnRound();
    try expect(measures.ended == 0 and measures.chunks == characters);
    try expect(measures.jumped_chunks == characters and measures.failed_jumps == 0);
    // The window's terms left without them: a jumping chunk measured its distance to X1*, not to the reference, and is
    // no part of the round's l (`dynaflow.TermsRead`).
    try expect(measures.terms.decisions == 0);
    const input_width: usize = own.layout.inputWidth();
    const width: usize = dynaflow.time_feature_width;
    const decisions: usize = own.layout.decisions;
    var features: [dynaflow.time_feature_width]f32 = undefined;
    for (0..measures.chunks) |chunk| {
        const jump: f32 = own.chunk_jumps[chunk];
        const time: f32 = own.chunk_times[chunk];
        const on_the_ladder: bool = jump == 1 or jump == 0.5 or jump == 0.25;
        const grid_steps: f32 = time / jump;
        const on_the_grid: bool = grid_steps == @floor(grid_steps) and time + jump <= 1;
        try expect(on_the_ladder and on_the_grid);
        const row: []const f32 = own.rows[chunk * input_width ..][0..input_width];
        const row_times: []const f32 = row[own.layout.timesAt()..own.layout.conditionAt()];
        zn.flowTimeFeatures(f32, time, &features);
        for (0..decisions) |decision| {
            try expectEqualSlices(f32, &features, row_times[decision * width ..][0..width]);
        }
        zn.flowTimeFeatures(f32, jump, &features);
        try expectEqualSlices(f32, &features, row_times[decisions * width ..][0..width]);
    }
    try expect(own.draw_count == 3 * measures.chunks);
    var largest_move: f32 = 0;
    var largest_root_gap: f32 = 0;
    const block_width: usize = dynaflow.blockWidth(own.layout.feature_count);
    const body_count: usize = fleet.m.body_count;
    for (0..characters) |character| {
        const aimed: []const f32 = own.terms.chunkOf(character);
        const reference: []const f32 = references[character * chunk_width ..][0..chunk_width];
        var moved: f32 = 0;
        for (aimed, reference) |aimed_number, reference_number| {
            moved = @max(moved, @abs(aimed_number - reference_number));
        }
        try expect(moved > 1.0e-3);
        largest_move = @max(largest_move, moved);
        // X1*'s root in the world, from its blocks' root slots, against the aimed positions' root.
        try expect(own.terms.aims_own_positions[character]);
        const aimed_positions: []const Vec = own.terms.aimedPositionsOf(character);
        const viewer: rbt.Pose = viewers[character];
        for (0..decisions) |decision| {
            const root_slots: []const f32 = aimed[decision * block_width + own.layout.feature_count ..][0..3];
            const root_seen: Vec = vec(root_slots[0], root_slots[1], root_slots[2]);
            const root_in_world: Vec = viewer.pos + zm.rotate(viewer.rot, root_seen);
            const gap: Vec = root_in_world - aimed_positions[decision * body_count + fleet.root];
            largest_root_gap = @max(largest_root_gap, @sqrt(dot3(gap, gap)));
        }
    }
    try expect(largest_root_gap < 1.0e-4);
    // The jumps' l, read in its parts over every decision they played.
    const jumps: dynaflow.PartsRead = measures.jump_parts;
    try expect(jumps.decisions == characters * decisions and measures.self_taught_parts.decisions == 0);
    const jumps_l: dynaflow.TermParts = jumps.mean();
    try expect(jumps_l.squared > 0 and isFinite(jumps_l.total()));
    report.print("\n  DF13 learner: {d} chunks jumped (jumps {d:.2} and {d:.2} from t = {d:.2} and {d:.2}); X1* " ++
        "at most {d:.3} from X_1, its root {e:.2} m from the aimed root; l {d:.4} a decision - squared {d:.4}, " ++
        "world positions {d:.5}, slip {d:.5}, rate {d:.5}", .{
        measures.jumped_chunks,
        own.chunk_jumps[0],
        own.chunk_jumps[1],
        own.chunk_times[0],
        own.chunk_times[1],
        largest_move,
        largest_root_gap,
        jumps_l.total(),
        jumps_l.squared,
        jumps_l.world_positions,
        jumps_l.feet_slip,
        jumps_l.choice_rate,
    });
}

test "robot_dynaflow_learner: self-teaching - a chunk's X_1 the policy's own best generation, made apart (D3)" {
    // Two characters on Geno's dance, ONE chunk a window, every character self-teaching (`SelfTeaching`: share 1,
    // three candidates of two Euler steps), every site given. Made apart before the round, for each character: its
    // three candidates - each its noise (`Learner.selfTeachingNoise`), generated by a sampler of its own from the
    // slow average under the condition, rolled by hand on a copy of its own (`rollChunkByHand`) and scored
    // (`ChunkSampler.chunkScore`) - and the best's rolled states, with where it put the bodies in the world. After the
    // round, the squared term's target each character played is that, to the bit, and not its reference's chunk; its
    // world positions term aims where the best put the bodies, to the bit (F2b); and the round reads the self-taught
    // chunks' l in its parts over every decision they played, none as a jump's.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const characters: usize = fleet.options.envs;
    var options: learner.Options = DanceLearning.options;
    options.window_chunks = 1;
    options.draws.mask_draw = .{ .keep = 1, .none_given = 0 };
    options.self_teaching = .{ .share = 1, .candidates = 3, .steps = 2 };
    const Learner: type = learner.Learner(zn_mlp);
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const layout: dynaflow.ChunkLayout = own.layout;
    const chunk_width: usize = layout.chunkWidth();
    const shares: track.DecisionShares = .{ .offsets = options.filter, .stiffnesses = options.stiffness_filter };
    const generator_settings: learner.SamplerSettings = .{ .start_time = 0, .steps = 2, .shares = shares };
    var generator: Sampler = try .init(arena, fleet, learning.rule, layout, generator_settings);
    const hand: Sampler = try .init(arena, fleet, learning.rule, layout, .{});
    const scratch: dynaflow.BlockScratch = hand.scratch;
    const masks = [_]dynaflow.SiteMask{dynaflow.every_site};
    const condition: []f32 = try arena.alloc(f32, layout.condition_width);
    const noise: []f32 = try arena.alloc(f32, chunk_width);
    const chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    const rolled: []f32 = try arena.alloc(f32, chunk_width);
    const expected: []f32 = try arena.alloc(f32, characters * chunk_width);
    const references: []f32 = try arena.alloc(f32, characters * chunk_width);
    const width: usize = layout.action_width;
    const position_count: usize = layout.decisions * fleet.m.body_count;
    const rolled_positions: []Vec = try arena.alloc(Vec, position_count);
    const expected_positions: []Vec = try arena.alloc(Vec, characters * position_count);
    var chosen = [_]u32{ 0, 0 };
    for (0..characters) |character| {
        track.stateOf(fleet.m, &fleet.data[character], scratch.simulated);
        const viewer: rbt.Pose = dynaflow.bodyPose(scratch.simulated.*, fleet.root);
        const reference: []f32 = references[character * chunk_width ..][0..chunk_width];
        dynaflow.targetChunk(fleet, character, learning.rule, scratch, viewer, reference);
        const times_ahead: []const u32 = options.times_ahead;
        const sites: dynaflow.ConditionSites = learning.sites;
        dynaflow.conditionInto(fleet, character, learning.rule, sites, scratch, times_ahead, &masks, condition);
        const given: []const f32 = own.given[character * width ..][0..width];
        const best: []f32 = expected[character * chunk_width ..][0..chunk_width];
        const best_positions: []Vec = expected_positions[character * position_count ..][0..position_count];
        var best_score: f32 = 0;
        for (0..options.self_teaching.candidates) |candidate| {
            const counter: u32 = @intCast(candidate);
            own.selfTeachingNoise(character, 0, counter, noise);
            const weights: []const f32 = own.policy.average;
            try generator.chunkFor(fleet, &own.policy.host, weights, character, noise, condition, given, chunk);
            try rollChunkByHand(
                arena,
                fleet,
                character,
                learning.rule,
                scratch,
                layout,
                shares,
                viewer,
                given,
                chunk,
                rolled,
                rolled_positions,
            );
            const score: f32 = try generator.chunkScore(fleet, character, given, chunk);
            const is_best: bool = candidate == 0 or score > best_score;
            if (is_best) {
                best_score = score;
                chosen[character] = counter;
                @memcpy(best, rolled);
                @memcpy(best_positions, rolled_positions);
            }
        }
    }
    const measures: learner.RoundMeasures = try own.learnRound();
    try expect(measures.ended == 0 and measures.chunks == characters);
    try expect(measures.self_taught_chunks == characters and measures.failed_self_teaching == 0);
    var largest_move: f32 = 0;
    for (0..characters) |character| {
        const aimed: []const f32 = own.terms.chunkOf(character);
        try expectEqualSlices(f32, expected[character * chunk_width ..][0..chunk_width], aimed);
        const reference: []const f32 = references[character * chunk_width ..][0..chunk_width];
        for (aimed, reference) |aimed_number, reference_number| {
            largest_move = @max(largest_move, @abs(aimed_number - reference_number));
        }
        try expect(own.terms.aims_own_positions[character]);
        const best_positions: []const Vec = expected_positions[character * position_count ..][0..position_count];
        try expectEqualSlices(Vec, best_positions, own.terms.aimedPositionsOf(character));
    }
    try expect(largest_move > 1.0e-3);
    // The self-taught chunks' l, read in its parts over every decision they played.
    const taught: dynaflow.PartsRead = measures.self_taught_parts;
    try expect(taught.decisions == characters * layout.decisions and measures.jump_parts.decisions == 0);
    const taught_l: dynaflow.TermParts = taught.mean();
    try expect(taught_l.squared > 0 and isFinite(taught_l.total()));
    report.print("\n  D3 self-teaching: candidates {d} and {d} chosen, X_1 at most {d:.3} from the reference's; " ++
        "l {d:.4} a decision - squared {d:.4}, world positions {d:.5}, slip {d:.5}, rate {d:.5}", .{
        chosen[0],
        chosen[1],
        largest_move,
        taught_l.total(),
        taught_l.squared,
        taught_l.world_positions,
        taught_l.feet_slip,
        taught_l.choice_rate,
    });
}

/// WHAT A CHUNK ACTOR PLAYS AT A CHUNK's FIRST DECISION, made apart: character `character`'s chunk number `chunk` -
/// the sampler on its noise (window 0, its own stream; best of N's candidate `candidate`, the first on the actor's
/// stream and each other on a split of its own) and its condition under every site - and the first choice blended
/// into `given_before` by the actor's filter, into `out_given`. The whole chunk into `out_chunk`.
fn chunkActorFirstChoice(
    arena: Allocator,
    sampler: *learner.ChunkSampler,
    fleet: *track.Fleet,
    played: learner.ChunkActor.Played,
    settings: learner.ActorSettings,
    character: usize,
    chunk: u32,
    candidate: u32,
    given_before: []const f32,
    out_chunk: []f32,
    out_given: []f32,
) !void {
    const layout: dynaflow.ChunkLayout = played.layout;
    const noise: []f32 = try arena.alloc(f32, layout.chunkWidth());
    const actor_rng: zn.Rng = .init(settings.seed);
    const rng: zn.Rng = if (candidate == 0) actor_rng else actor_rng.split(candidate);
    dynaflow.WindowDraw.noiseInto(rng, 0, @intCast(character), chunk, noise);
    const masks: []dynaflow.SiteMask = try arena.alloc(dynaflow.SiteMask, settings.times_ahead.len);
    @memset(masks, dynaflow.every_site);
    const condition: []f32 = try arena.alloc(f32, layout.condition_width);
    const scratch: dynaflow.BlockScratch = sampler.scratch;
    const times_ahead: []const u32 = settings.times_ahead;
    dynaflow.conditionInto(fleet, character, played.rule, played.sites, scratch, times_ahead, masks, condition);
    try sampler.chunkFor(fleet, played.forward, played.weights, character, noise, condition, given_before, out_chunk);
    const joint_numbers: usize = rbt.actionSize(fleet.m);
    const shares: track.DecisionShares = settings.sampler.shares;
    for (out_given, out_chunk[0..layout.action_width], given_before, 0..) |*given, choice, before, number| {
        given.* = rbt.givenAtDecision(choice, before, shares.of(number, joint_numbers));
    }
}

test "robot_dynaflow_learner: the chunk actor - the sampler's chunks through the filter, judged (DF8)" {
    // THE JUDGE's OWN FLEET, two characters, the actor playing (`ChunkActor`), each decision by the judging's own
    // step (`track.Judging.advance`). Its first actions: the sampler's chunk's first choice - the sampler called here,
    // apart, on the same noise and condition - through the decision's filter from a zero action, to the bit. Its
    // (H + 1)-th: each character's second chunk's first choice, from the action it gave last. Character 0's episode
    // begun again: its third chunk's first choice from a zero action, character 1 playing on in its second chunk.
    // Then a whole judgement (`ChunkActor.judge`) from two starts near the clip's end: every start's episode ended.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(139);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const m: *rbt.Model = &sampling.task.imported.model;
    const clip: *const dance.Clip = &sampling.task.clip;
    const options: track.Fleet.Options = sampling.fleet.options;
    const times_ahead = [_]u32{4};
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = sampling.fleet.action_width,
    };
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Actor: type = learner.ChunkActor;
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, layout, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    for (weights) |*number| {
        number.* = 0.05 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    const played: Actor.Played = .{
        .forward = &policy.host,
        .weights = policy.mirror,
        .rule = sampling.rule,
        .layout = layout,
        .sites = sampling.sites,
    };
    const settings: learner.ActorSettings = .{ .times_ahead = &times_ahead };
    const starts = [_]usize{ 120, 200 };
    var judging: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
    defer judging.deinit();
    const fleet: *track.Fleet = judging.fleet;
    var chunk_actor: Actor = try .init(arena, fleet, played, settings);
    var sampler: Sampler = try .init(arena, fleet, sampling.rule, layout, settings.sampler);
    const width: usize = layout.action_width;
    const chunk_decisions: u32 = @intCast(layout.decisions);
    const zeros: []f32 = try arena.alloc(f32, width);
    @memset(zeros, 0);
    const expected: []f32 = try arena.alloc(f32, starts.len * width);
    const chunks: []f32 = try arena.alloc(f32, starts.len * layout.outputWidth());
    const given_last: []f32 = try arena.alloc(f32, starts.len * width);
    // The first decision: each character's first chunk, from a zero action.
    for (0..starts.len) |character| {
        const chunk: []f32 = chunks[character * layout.outputWidth() ..][0..layout.outputWidth()];
        const given: []f32 = expected[character * width ..][0..width];
        try chunkActorFirstChoice(arena, &sampler, fleet, played, settings, character, 0, 0, zeros, chunk, given);
    }
    try expect(!judging.advance(chunk_actor.actor(), 1));
    try expectEqualSlices(f32, expected, judging.actions);
    var largest_first: f32 = 0;
    for (expected) |number| {
        largest_first = @max(largest_first, @abs(number));
    }
    try expect(largest_first > 1.0e-3);
    // The chunk's other decisions, then the (H + 1)-th: each character's second chunk, from the action it gave last.
    try expect(!judging.advance(chunk_actor.actor(), chunk_decisions - 1));
    @memcpy(given_last, judging.actions);
    for (0..starts.len) |character| {
        try expect(fleet.steps[character] == layout.decisions);
        try expect(chunk_actor.chunks_drawn[character] == 1);
        const chunk: []f32 = chunks[character * layout.outputWidth() ..][0..layout.outputWidth()];
        const before: []const f32 = given_last[character * width ..][0..width];
        const given: []f32 = expected[character * width ..][0..width];
        try chunkActorFirstChoice(arena, &sampler, fleet, played, settings, character, 1, 0, before, chunk, given);
    }
    try expect(!judging.advance(chunk_actor.actor(), 1));
    try expectEqualSlices(f32, expected, judging.actions);
    // Character 0's episode begun again: its third chunk from a zero action; character 1 plays its second chunk's
    // second choice, blended into its last action.
    @memcpy(given_last, judging.actions);
    fleet.startAt(0, 0, 160);
    const restarted_chunk: []f32 = chunks[0..layout.outputWidth()];
    const restarted_given: []f32 = expected[0..width];
    try chunkActorFirstChoice(
        arena,
        &sampler,
        fleet,
        played,
        settings,
        0,
        2,
        0,
        zeros,
        restarted_chunk,
        restarted_given,
    );
    const playing_chunk: []const f32 = chunks[layout.outputWidth()..][0..layout.outputWidth()];
    const joint_numbers: usize = rbt.actionSize(m);
    const playing_given: []f32 = expected[width..][0..width];
    const playing_before: []const f32 = given_last[width..][0..width];
    for (playing_given, playing_chunk[width..][0..width], playing_before, 0..) |*given, choice, before, number| {
        given.* = rbt.givenAtDecision(choice, before, settings.sampler.shares.of(number, joint_numbers));
    }
    try expect(!judging.advance(chunk_actor.actor(), 1));
    try expectEqualSlices(f32, expected, judging.actions);
    try expect(chunk_actor.chunks_drawn[0] == 3 and chunk_actor.chunks_drawn[1] == 2);
    try expect(chunk_actor.failed_chunks == 0);
    // REPLANNED EVERY DECISION (`ActorSettings.replan`), on a judging of its own from the same starts: the second
    // decision's action is the first choice of a chunk drawn at that decision - its noise the character's second -
    // from the action given first; and H decisions draw H chunks a character, where the plain actor drew one.
    var replanning_settings: learner.ActorSettings = settings;
    replanning_settings.replan = true;
    var replanned: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
    defer replanned.deinit();
    var replanning_actor: Actor = try .init(arena, replanned.fleet, played, replanning_settings);
    try expect(!replanned.advance(replanning_actor.actor(), 1));
    @memcpy(given_last, replanned.actions);
    for (0..starts.len) |character| {
        const chunk: []f32 = chunks[character * layout.outputWidth() ..][0..layout.outputWidth()];
        const before: []const f32 = given_last[character * width ..][0..width];
        const given: []f32 = expected[character * width ..][0..width];
        const at: *track.Fleet = replanned.fleet;
        try chunkActorFirstChoice(arena, &sampler, at, played, settings, character, 1, 0, before, chunk, given);
    }
    try expect(!replanned.advance(replanning_actor.actor(), 1));
    try expectEqualSlices(f32, expected, replanned.actions);
    try expect(!replanned.advance(replanning_actor.actor(), chunk_decisions - 2));
    for (replanning_actor.chunks_drawn) |drawn| {
        try expect(drawn == chunk_decisions);
    }
    // A whole judgement, from two starts near the clip's end.
    const end_starts = [_]usize{ clip.frame_count - 41, clip.frame_count - 25 };
    const judgement: track.Judgement = try Actor.judge(
        testing_allocator,
        arena,
        m,
        clip,
        options,
        &end_starts,
        played,
        settings,
    );
    try expect(judgement.starts == end_starts.len);
    try expect(judgement.failures + judgement.reached_end == end_starts.len);
    try expect(judgement.watched_steps > 0);
    // The recovery probe (`track.probeRecovery`), which makes a fleet of its own for each speed: an actor sized
    // beforehand for four characters a start (`ChunkActor.initSized`), pushed at 2 m/s from the two starts above -
    // every start pushed in its four directions, the chunk policy drawing the chunks.
    const recovery_probe: track.RecoveryProbe = .{ .speeds = &.{2.0}, .settle_seconds = 0.5, .watch_seconds = 1.0 };
    const probe_characters: usize = track.RecoveryProbe.charactersFor(starts.len);
    var probe_actor: Actor =
        try .initSized(testing_allocator, arena, m, clip, options, probe_characters, played, settings);
    try expect(probe_actor.places.len == probe_characters);
    const bands: []track.RecoveryBand = try arena.alloc(track.RecoveryBand, recovery_probe.bandCount());
    try track.probeRecovery(testing_allocator, m, clip, options, &starts, probe_actor.actor(), recovery_probe, bands);
    var pushes: usize = 0;
    for (bands) |band| {
        pushes += band.pushes;
        try expect(band.kept <= band.pushes and band.recovered <= band.kept);
    }
    var probe_chunks: u32 = 0;
    for (probe_actor.chunks_drawn) |drawn| {
        probe_chunks += drawn;
    }
    try expect(pushes > 0 and probe_chunks > probe_characters);
    report.print("\n  DF8 actor: the sampler's chunks to the bit, {d:.4} at most; judged: {d} of {d} at the end, " ++
        "{d} steps; probed: {d} pushes, {d} kept, {d} chunks drawn", .{
        largest_first,
        judgement.reached_end,
        judgement.starts,
        judgement.watched_steps,
        pushes,
        bands[0].kept + bands[1].kept + bands[2].kept + bands[3].kept,
        probe_chunks,
    });
}

test "robot_dynaflow_learner: the chunk actor, best of N - the chunk played is the one kept furthest from a fall (D1)" {
    // The DF8 actor's fleet and policy, generation's sampler (t0 = 0, two steps), FOUR CANDIDATES a chunk
    // (`ActorSettings.candidates`). Each character's first action is made apart here: its four noises (counters 0 to
    // 3), each candidate's chunk by the sampler and its score on the copy (`ChunkSampler.chunkScore`), the best's
    // first choice through the filter from a zero action - and the actor's is that, to the bit, four noises counted a
    // character. Each character's four scores are not one: the actor chose. Its fleet's characters stand where they
    // stood - the scores were taken on the copy.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(139);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const m: *rbt.Model = &sampling.task.imported.model;
    const clip: *const dance.Clip = &sampling.task.clip;
    const options: track.Fleet.Options = sampling.fleet.options;
    const times_ahead = [_]u32{4};
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = sampling.fleet.action_width,
    };
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Actor: type = learner.ChunkActor;
    const Sampler: type = learner.ChunkSampler;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, layout, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    for (weights) |*number| {
        number.* = 0.05 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    const played: Actor.Played = .{
        .forward = &policy.host,
        .weights = policy.mirror,
        .rule = sampling.rule,
        .layout = layout,
        .sites = sampling.sites,
    };
    const candidates: u32 = 4;
    const settings: learner.ActorSettings = .{
        .sampler = .{ .start_time = 0, .steps = 2 },
        .times_ahead = &times_ahead,
        .candidates = candidates,
    };
    const starts = [_]usize{ 120, 200 };
    var judging: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
    defer judging.deinit();
    const fleet: *track.Fleet = judging.fleet;
    var chunk_actor: Actor = try .init(arena, fleet, played, settings);
    var sampler: Sampler = try .init(arena, fleet, sampling.rule, layout, settings.sampler);
    const width: usize = layout.action_width;
    const zeros: []f32 = try arena.alloc(f32, width);
    @memset(zeros, 0);
    const expected: []f32 = try arena.alloc(f32, starts.len * width);
    const candidate_chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    const candidate_given: []f32 = try arena.alloc(f32, width);
    const positions_before: []f32 = try arena.dupe(f32, fleet.data[0].joint_positions);
    var chosen = [_]u32{ 0, 0 };
    var score_spans = [_]f32{ 0, 0 };
    for (0..starts.len) |character| {
        var best_score: f32 = 0;
        var lowest_score: f32 = 0;
        for (0..candidates) |candidate| {
            const candidate_number: u32 = @intCast(candidate);
            try chunkActorFirstChoice(
                arena,
                &sampler,
                fleet,
                played,
                settings,
                character,
                0,
                candidate_number,
                zeros,
                candidate_chunk,
                candidate_given,
            );
            const score: f32 = try sampler.chunkScore(fleet, character, zeros, candidate_chunk);
            try expect(isFinite(score) and score <= 0);
            const is_best: bool = candidate == 0 or score > best_score;
            if (is_best) {
                best_score = score;
                chosen[character] = candidate_number;
                @memcpy(expected[character * width ..][0..width], candidate_given);
            }
            lowest_score = if (candidate == 0) score else @min(lowest_score, score);
        }
        score_spans[character] = best_score - lowest_score;
        try expect(score_spans[character] > 0);
    }
    try expectEqualSlices(f32, positions_before, fleet.data[0].joint_positions);
    try expect(!judging.advance(chunk_actor.actor(), 1));
    try expectEqualSlices(f32, expected, judging.actions);
    // One chunk drawn for each character, however many candidates it chose among.
    for (chunk_actor.chunks_drawn) |drawn| {
        try expect(drawn == 1);
    }
    try expect(chunk_actor.failed_chunks == 0);
    report.print("\n  D1 best of {d}: candidates {d} and {d} chosen, the scores {d:.4} and {d:.4} apart", .{
        candidates,
        chosen[0],
        chosen[1],
        score_spans[0],
        score_spans[1],
    });
}

/// A FIRST CHUNK, AND THE CONDITIONS IT WAS READ UNDER (`firstChunkPlaced`).
const PlacedChunk = struct {
    chunk: []const f32,
    /// Whether every number of the conditions read at the first chunk and the second was zero.
    conditions_zero: bool,
};

/// Whether every number of `numbers` is zero.
fn everyNumberZero(numbers: []const f32) bool {
    for (numbers) |number| {
        if (number != 0) {
            return false;
        }
    }
    return true;
}

/// THE FIRST CHUNK A CHUNK ACTOR PLAYS from frame `start` on a judge's fleet made with `options`, its character's
/// reference placed `metres_aside` metres along the world's x after the start - the character where it was
/// (`Fleet.placements`) - the actor playing with `settings`: its chunk (`ChunkActor.chunks`, copied into `arena`), and
/// whether the conditions it read at that chunk and at the next, H decisions on, were zero. Memory: the judge's fleet
/// in the testing allocator, freed; the actor and the chunk in `arena`.
fn firstChunkPlaced(
    arena: Allocator,
    m: *rbt.Model,
    clip: *const dance.Clip,
    options: track.Fleet.Options,
    start: usize,
    played: learner.ChunkActor.Played,
    settings: learner.ActorSettings,
    metres_aside: f32,
) !PlacedChunk {
    const starts = [_]usize{start};
    var judging: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
    defer judging.deinit();
    judging.fleet.placements[0].offset_x += metres_aside;
    var chunk_actor: learner.ChunkActor = try .init(arena, judging.fleet, played, settings);
    try expect(!judging.advance(chunk_actor.actor(), 1));
    const chunk: []const f32 = try arena.dupe(f32, chunk_actor.chunks);
    const first_zero: bool = everyNumberZero(chunk_actor.condition);
    _ = judging.advance(chunk_actor.actor(), played.layout.decisions);
    try expect(chunk_actor.chunks_drawn[0] == 2 and chunk_actor.failed_chunks == 0);
    const placed: PlacedChunk = .{
        .chunk = chunk,
        .conditions_zero = first_zero and everyNumberZero(chunk_actor.condition),
    };
    return placed;
}

test "robot_dynaflow_learner: generation free - every site masked, the reference a metre aside, the same chunk (3a)" {
    // GENERATION FREE (`ActorSettings.site_mask` at `dynaflow.no_site`; dynaflow_plan.md 12.6's 3a) on a judge's fleet
    // commanded by pose, from noise: t0 = 0, two Euler steps - one look-ahead. Two judgings from the same start, one
    // with its character's reference placed a metre aside after the start (`firstChunkPlaced`): the first chunk each
    // plays is the same to the bit, and every condition read zero - no number of the clip reaches the policy. Every
    // site given instead, the two first chunks differ: the reference moved is read through the condition, so the
    // check above can fail. Beside it, what `Run.judgeGeneration` stands on: the recipe's switch refused but for a
    // fleet commanded by pose, and the pose's twelve bodies found in Geno.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(311);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const m: *rbt.Model = &sampling.task.imported.model;
    const clip: *const dance.Clip = &sampling.task.clip;
    var options: track.Fleet.Options = sampling.fleet.options;
    options.command = .pose;
    const times_ahead = [_]u32{4};
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(&times_ahead),
        .action_width = sampling.fleet.action_width,
    };
    const Policy: type = learner.ChunkPolicy(zn_mlp);
    const Actor: type = learner.ChunkActor;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var policy: Policy = try .init(testing_allocator, &pipe, layout, .{ .hidden = 16, .rows = 8 });
    defer policy.deinit();
    const weights: []f32 = try arena.alloc(f32, policy.mirror.len);
    for (weights) |*number| {
        number.* = 0.05 * random.floatNorm(f32);
    }
    policy.setWeights(weights);
    const played: Actor.Played = .{
        .forward = &policy.host,
        .weights = policy.mirror,
        .rule = sampling.rule,
        .layout = layout,
        .sites = sampling.sites,
    };
    const free: learner.ActorSettings = .{
        .sampler = .{ .start_time = 0, .steps = 2 },
        .times_ahead = &times_ahead,
        .site_mask = dynaflow.no_site,
    };
    const start: usize = 120;
    const free_here: PlacedChunk = try firstChunkPlaced(arena, m, clip, options, start, played, free, 0);
    const free_aside: PlacedChunk = try firstChunkPlaced(arena, m, clip, options, start, played, free, 1);
    try expectEqualSlices(f32, free_here.chunk, free_aside.chunk);
    try expect(free_here.conditions_zero and free_aside.conditions_zero);
    var largest_choice: f32 = 0;
    for (free_here.chunk) |number| {
        largest_choice = @max(largest_choice, @abs(number));
    }
    try expect(largest_choice > 1.0e-3);
    var given: learner.ActorSettings = free;
    given.site_mask = dynaflow.every_site;
    const given_here: PlacedChunk = try firstChunkPlaced(arena, m, clip, options, start, played, given, 0);
    const given_aside: PlacedChunk = try firstChunkPlaced(arena, m, clip, options, start, played, given, 1);
    var largest_gap: f32 = 0;
    for (given_here.chunk, given_aside.chunk) |here, aside| {
        largest_gap = @max(largest_gap, @abs(here - aside));
    }
    try expect(largest_gap > 1.0e-4 and !given_here.conditions_zero);
    // What the trainer's judgement stands on.
    const tracker_judged: dynaflow_trainer.Recipe = .{ .enabled = true, .judge_generation = true };
    try expect(tracker_judged.problem() != null);
    var pose_judged: dynaflow_trainer.Recipe = tracker_judged;
    pose_judged.command = .pose;
    try expect(pose_judged.problem() == null);
    try expect(dynaflow.PoseBodies.find(sampling.task.imported.names) != null);
    report.print("\n  3a generation free: the reference a metre aside, the first chunk the same to the bit (its " ++
        "largest choice {d:.4}); every site given, {d:.4} apart", .{ largest_choice, largest_gap });
}

test "robot_track: a held reference - each episode's start frame always, no clip's end; standing starts (B4b)" {
    // Geno on the dance under his own task (`robot_geno.tracking_task`, his head named), three starts where the
    // reference stands (`track.standingStarts`): each at 0.8 of the clip's highest head or more, by the heights read
    // apart (`track.referenceHeadHeights`). Judged with the servo alone and the reference HELD
    // (`Fleet.Options.reference_held`), a fourth start beside them as near the clip's end as a start may be (a decision
    // before it, `Fleet.startAt`), for three decisions: no episode ends - the fourth would have reached the clip's end
    // at its second decision, as the same judge with the reference playing shows - and every reference is still at its
    // start's frame, its bodies where the clip's frame puts them (`track.resetToFrame`, read apart), at rest: what
    // SuperMimic's fall is judged against. Every start leaves a decision before the clip's end - the dance stands to
    // its end, so asked for a start at every frame, the last is the last that may be one. And held, a judge keeps its
    // caller's cap (`track.judgeOptions`): capped at two decisions, every episode ends at the third, at the cap.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .dance_5_15);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const clip: *const dance.Clip = &task.clip;
    const options: track.Fleet.Options = .{
        .envs = 1,
        .capacity = 16,
        .decide_every = 2,
        .limb_stiffness = true,
        .task = robot_geno.tracking_task,
        .body_names = task.imported.names,
        .reference_held = true,
        .max_steps = 1000,
    };
    const standing_share: f32 = 0.8;
    const standing: []usize = try track.standingStarts(arena, m, clip, options, standing_share, 3) orelse
        return error.TestUnexpectedResult;
    const heights: []f32 = try track.referenceHeadHeights(arena, m, clip, options) orelse
        return error.TestUnexpectedResult;
    var highest_head: f32 = 0;
    for (heights) |height| {
        highest_head = @max(highest_head, height);
    }
    for (standing) |frame| {
        const leaves_a_decision: bool = frame + options.decide_every < clip.frame_count;
        try expect(frame >= 1 and leaves_a_decision and heights[frame] >= standing_share * highest_head);
    }
    // The dance stands to its end: asked for a start at every frame, the last is the last that leaves a decision.
    const near_end: usize = clip.frame_count - 1 - options.decide_every;
    const frame_count: usize = clip.frame_count;
    const every_frame: []usize = try track.standingStarts(arena, m, clip, options, standing_share, frame_count) orelse
        return error.TestUnexpectedResult;
    try expect(every_frame[every_frame.len - 1] == near_end);
    const starts = [_]usize{ standing[0], standing[1], standing[2], near_end };
    // The reference playing: the fourth start reaches its clip's end at once.
    var playing_options: track.Fleet.Options = options;
    playing_options.reference_held = false;
    var playing: track.Judging = try .init(testing_allocator, m, clip, playing_options, &.{near_end});
    defer playing.deinit();
    _ = playing.advance(null, 3);
    try expect(playing.result.reached_end == 1);
    // Held: none ends, and each reference is still its start's frame, at rest.
    var held: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
    defer held.deinit();
    const all_over: bool = held.advance(null, 3);
    try expect(!all_over and held.remaining == starts.len and held.result.reached_end == 0);
    const fleet: *track.Fleet = held.fleet;
    var reference: track.ReferenceScratch = try .init(arena, m);
    var frame_data: rbt.Data = try .init(arena, m);
    var frame_state: track.State = try .init(arena, m.body_count);
    for (starts, 0..) |frame, env| {
        try expect(fleet.frame[env] == frame and fleet.clockOf(env).head.steps > 0);
        fleet.referenceOfClock(clip, fleet.clockOf(env), &reference);
        track.resetToFrame(m, &frame_data, clip, frame);
        track.stateOf(m, &frame_data, &frame_state);
        try expectEqualSlices(Vec, frame_state.positions, reference.state.positions);
        for (reference.state.velocities) |velocity| {
            try expect(dot3(velocity, velocity) == 0);
        }
    }
    var capped_options: track.Fleet.Options = options;
    capped_options.max_steps = 2;
    var capped: track.Judging = try .init(testing_allocator, m, clip, capped_options, &starts);
    defer capped.deinit();
    const capped_over: bool = capped.advance(null, 3);
    const every_end_the_cap: bool = capped.result.reached_end == 0 and capped.result.failures == 0;
    try expect(capped_over and every_end_the_cap);
    report.print("\n  B4b held: standing starts {d}, {d}, {d} of {d} frames; the clip's end reached unheld, " ++
        "not held", .{
        standing[0],
        standing[1],
        standing[2],
        clip.frame_count,
    });
}

test "robot_track: a free generation's starts - where the get-up's reference stands, a decision before its end (B4b)" {
    // Geno's fall and get-up under his own task: frames where the reference stands, every frame a start may be asked
    // for (`track.standingStarts`). Each start's head at 0.8 of the clip's highest or more, by the heights read apart -
    // and the clip lies below that at frames of its own, so the rule kept some out; none is the clip's last two, which
    // leave no decision (`Fleet.startAt`); and every standing frame is among them, in order.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .getup);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const clip: *const dance.Clip = &task.clip;
    const options: track.Fleet.Options = .{
        .decide_every = 2,
        .task = robot_geno.tracking_task,
        .body_names = task.imported.names,
    };
    const standing_share: f32 = 0.8;
    const asked: usize = clip.frame_count;
    const starts: []usize = try track.standingStarts(arena, m, clip, options, standing_share, asked) orelse
        return error.TestUnexpectedResult;
    const heights: []f32 = try track.referenceHeadHeights(arena, m, clip, options) orelse
        return error.TestUnexpectedResult;
    var highest_head: f32 = 0;
    for (heights) |height| {
        highest_head = @max(highest_head, height);
    }
    var standing_frames: usize = 0;
    var lying_frames: usize = 0;
    for (heights[1 .. clip.frame_count - options.decide_every]) |height| {
        const stands: bool = height >= standing_share * highest_head;
        standing_frames += @intFromBool(stands);
        lying_frames += @intFromBool(!stands);
    }
    try expect(lying_frames > 0 and standing_frames > 0);
    var frame_before: usize = 0;
    var distinct: usize = 0;
    for (starts) |frame| {
        const leaves_a_decision: bool = frame + options.decide_every < clip.frame_count;
        try expect(frame >= 1 and leaves_a_decision and heights[frame] >= standing_share * highest_head);
        try expect(frame >= frame_before);
        distinct += @intFromBool(frame != frame_before);
        frame_before = frame;
    }
    try expect(distinct == standing_frames);
    report.print("\n  B4b standing starts: {d} of the get-up's {d} frames stand, {d} lie", .{
        standing_frames,
        clip.frame_count,
        lying_frames,
    });
}

test "robot_dynaflow_trainer: G2's three numbers read over the clips - each play where it counts, by hand (B4b)" {
    // Two clips' rollouts, 50 each, every play (`RolloutPlay`): in five steps 45 and 47 never fell - 92 of 100 - with
    // coverage 0.6 and 0.4; in one step coverage 0.25 and 0.25 - the ratio 0.5 / 0.25 = 2; pushed, 41 and 39 stayed up
    // - 80 of 100; and the shortcut's jumps, which count in none. Nothing read yet: every number null.
    var reading: dynaflow_trainer.G2Reading = .{};
    const nothing_read: bool = reading.neverFellShare() == null and reading.coverageRatio() == null and
        reading.stayedUpShare() == null;
    try expect(nothing_read);
    const RolloutPlay = dynaflow_trainer.RolloutPlay;
    const in_jumps: RolloutPlay = .{ .steps = 1, .tells_jump = true };
    const pushed: RolloutPlay = .pushedIn(1);
    const plays = [_]RolloutPlay{ .five_steps, .five_steps, .one_step, .one_step, pushed, pushed, in_jumps };
    const falls = [_]u32{ 5, 3, 40, 40, 9, 11, 50 };
    const coverages = [_]?f64{ 0.6, 0.4, 0.25, 0.25, null, null, 0.9 };
    for (plays, falls, coverages) |play, fell, coverage| {
        var judged: dynaflow_trainer.GenerationRollouts = .{
            .rollouts = 50,
            .fell = fell,
            .start_frame = 1,
            .kept = &.{},
            .frame_seconds = 1.0 / 30.0,
            .coordinate_count = 0,
            .watched_seconds = if (play.pushed) 8 else 20,
            .watched_decisions = 1,
            .coverage = null,
        };
        if (coverage) |reached| {
            judged.coverage = .{ .coverage = reached, .density = 1 };
        }
        reading.add(play, judged);
    }
    try expect(reading.rollouts == 100 and reading.never_fell == 92);
    try expect(reading.pushed == 100 and reading.stayed_up == 80);
    const never_fell: f32 = reading.neverFellShare() orelse return error.TestUnexpectedResult;
    const stayed_up: f32 = reading.stayedUpShare() orelse return error.TestUnexpectedResult;
    const ratio: f32 = reading.coverageRatio() orelse return error.TestUnexpectedResult;
    try expect(never_fell == 0.92 and stayed_up == 0.8 and ratio == 2);
}

test "robot_dynaflow_trainer: the metres a judge's fleet falls in - each clip's own, against the clips' together" {
    // A MEASUREMENT (-Dtest-report; the review of Dec 19): a fleet measures its metres from the median root height of
    // its own clips (`rbt.metresScale`), and SuperMimic's fall - the judge's fall - in them. A judge's fleet holds the
    // one clip it judges; the training fleet all of them. Geno's whole dance and whole fall-and-get-up, each alone and
    // the two together: the metres and the fall's root height in each - the gap the judge of the get-up clip may have.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const dancing: *robot_geno.GenoTask =
        try robot_geno.GenoTask.init(testing_allocator, .dance);
    defer dancing.deinit();
    const rising: *robot_geno.GenoTask =
        try robot_geno.GenoTask.init(testing_allocator, .getup);
    defer rising.deinit();
    const m: *rbt.Model = &dancing.imported.model;
    var falling_task: track.Task = .{};
    falling_task.termination_rule = .super_mimic_fall;
    const clip_sets = [_][]const *const dance.Clip{
        &.{&dancing.clip},
        &.{&rising.clip},
        &.{ &dancing.clip, &rising.clip },
    };
    const set_names = [_][]const u8{ "the dance alone", "the get-up alone", "both" };
    for (clip_sets, set_names) |clips, set_name| {
        const fleet: *track.Fleet = try .init(testing_allocator, m, clips, .{
            .envs = 1,
            .capacity = 4,
            .task = falling_task,
            .body_names = dancing.imported.names,
        });
        defer fleet.deinit();
        try expect(fleet.metres_scale > 0);
        report.print("\n  metres of {s}: {d:.4}, the fall at a root {d:.3} m off its reference's", .{
            set_name,
            fleet.metres_scale,
            fleet.fall_limits.root_height,
        });
    }
}

test "robot_dynaflow_trainer: a fleet's metres from its standing frames - a get-up's stand is the dance's" {
    // Geno stands as tall whatever clip shows him standing. The dance stands in every frame: its metres are the same
    // from every frame and from its standing frames alone, to the bit. The fall-and-get-up take lies for much of its
    // 18 s: from every frame its median root is a lying one - under 0.6 of the dance's metres, the fifteenth night's
    // short leash - while from its standing frames alone (`track.MetresFrom.standing_frames`) it measures the dance's
    // within 5%.
    const dancing: *robot_geno.GenoTask = try robot_geno.GenoTask.init(testing_allocator, .dance);
    defer dancing.deinit();
    const rising: *robot_geno.GenoTask = try robot_geno.GenoTask.init(testing_allocator, .getup);
    defer rising.deinit();
    const m: *rbt.Model = &dancing.imported.model;
    var falling_task: track.Task = .{};
    falling_task.termination_rule = .super_mimic_fall;
    const ways = [_]track.MetresFrom{ .every_frame, .standing_frames };
    var dance_metres: [2]f32 = undefined;
    var getup_metres: [2]f32 = undefined;
    for (ways, 0..) |way, index| {
        const clip_sets = [_]*const dance.Clip{ &dancing.clip, &rising.clip };
        for (clip_sets, 0..) |clip, set| {
            const fleet: *track.Fleet = try .init(testing_allocator, m, &.{clip}, .{
                .envs = 1,
                .capacity = 4,
                .task = falling_task,
                .body_names = dancing.imported.names,
                .metres_from = way,
            });
            defer fleet.deinit();
            const metres: *[2]f32 = if (set == 0) &dance_metres else &getup_metres;
            metres[index] = fleet.metres_scale;
        }
    }
    report.print("\n  metres: the dance {d:.4} (every frame) {d:.4} (standing); the get-up {d:.4} {d:.4}", .{
        dance_metres[0],
        dance_metres[1],
        getup_metres[0],
        getup_metres[1],
    });
    try expectEqual(dance_metres[0], dance_metres[1]);
    try expect(getup_metres[0] < 0.6 * dance_metres[0]);
    try expectApproxEqAbs(dance_metres[1], getup_metres[1], 0.05 * dance_metres[1]);
}

test "robot_dynaflow_trainer: a recipe's numbers reach the chunk learner in N4a's places (DF8)" {
    // Every shared number distinct from the others, so that one in another's place shows. The window: N4a's 32
    // decisions at H = 3 are 11 chunks (33 decisions), at H = 1 32 chunks, and a recipe's own count wins. The slow
    // average's keep a round: the decay an update to the power of the 8 regression steps, 0.995^8 = 0.9606930. The
    // critic: the simulator's gradient's switch and settings. The judge's actor: the recipe's t0 and steps, the
    // learner's filter, times ahead and seed. The policy's optimiser: N4a's, in the clipped form.
    const shared: dynaflow_trainer.Shared = .{
        .collect = 32,
        .policy_hidden = 512,
        .rows = 1024,
        .policy_rate = 2.8e-4,
        .policy_average_decay = 0.995,
        .policy_gradient_clip = 1.5,
        .policy_element_clip = 0.12,
        .policy_beta2 = 0.95,
        .policy_muon = true,
        .sigma = 0.11,
        .filter = 0.25,
        .stiffness_filter = 0.5,
        .policy_discount = 0.983,
        .clip_ratio = 3.5,
        .target_step = 0.08,
        .counts_survival = true,
        .regression_steps = 8,
        .root_target = true,
        .seed = 77,
        .critic = true,
        .critic_options = .{ .hidden_widths = .{ 64, 32 }, .lambda = 0.9 },
    };
    const chunked: learner.Options = dynaflow_trainer.learnerOptions(.{ .enabled = true }, shared);
    try expect(chunked.chunk_decisions == 3 and chunked.window_chunks == 11);
    const single: learner.Options = dynaflow_trainer.learnerOptions(.{ .enabled = true, .chunk_decisions = 1 }, shared);
    try expect(single.chunk_decisions == 1 and single.window_chunks == 32);
    const papers: learner.Options = dynaflow_trainer.learnerOptions(.{ .enabled = true, .window_chunks = 4 }, shared);
    try expect(papers.chunk_decisions == 3 and papers.window_chunks == 4);
    try expect(@abs(chunked.policy.average_keep - 0.9606930) < 1.0e-6);
    try expect(chunked.policy.average_warm_decay == 0.995);
    try expect(chunked.policy.hidden == 512 and chunked.policy.rows == 1024 and chunked.policy.rate == 2.8e-4);
    try expect(chunked.policy.seed == 77 and chunked.seed == 77);
    const clipped: kit_mlp.ClippedMlp = chunked.policy.step.clipped orelse return error.TestUnexpectedResult;
    try expect(chunked.policy.step.beta2 == 0.95 and clipped.gradient_clip == 1.5 and clipped.element_clip == 0.12);
    try expect(clipped.muon_hidden);
    try expect(chunked.exploration == 0.11 and chunked.filter == 0.25 and chunked.stiffness_filter == 0.5);
    try expect(chunked.discount == 0.983 and chunked.clip_ratio == 3.5 and chunked.target_step == 0.08);
    try expect(chunked.counts_survival and chunked.regression_steps == 8);
    const unfloored_recipe: dynaflow_trainer.Recipe = .{ .enabled = true, .floor_terms = false };
    try expect(chunked.floor_terms and !dynaflow_trainer.learnerOptions(unfloored_recipe, shared).floor_terms);
    const critic_options: robot_critic.Options = chunked.critic_options;
    try expect(chunked.critic and critic_options.lambda == 0.9 and critic_options.hidden_widths[0] == 64);
    const recipe: dynaflow_trainer.Recipe = .{
        .enabled = true,
        .judge_start_time = 0.9,
        .judge_steps = 2,
        .judge_replan = true,
    };
    const settings: learner.ActorSettings = dynaflow_trainer.actorSettings(recipe, chunked);
    try expect(settings.sampler.start_time == 0.9 and settings.sampler.steps == 2 and settings.replan);
    try expect(settings.sampler.shares.offsets == 0.25 and settings.sampler.shares.stiffnesses == 0.5);
    try expectEqualSlices(u32, chunked.times_ahead, settings.times_ahead);
    try expect(settings.seed == 77);
    try expect(recipe.problem() == null);
    const no_chunk: dynaflow_trainer.Recipe = .{ .enabled = true, .chunk_decisions = 0 };
    try expect(no_chunk.problem() != null);
    // F1: the deviation end kept as a termination wants a deviation end.
    var terminating: dynaflow_trainer.Recipe = .{ .enabled = true, .deviation_terminates = true };
    const without_end: []const u8 = terminating.problem() orelse return error.TestUnexpectedResult;
    try expect(startsWith(u8, without_end, "learner.supertrack.dynaflow.deviation_terminates:"));
    var falls_counted: dynaflow_trainer.Recipe = .{ .enabled = true, .brake_counts_falls = true };
    const no_drift_to_forgive: []const u8 = falls_counted.problem().?;
    try expect(startsWith(u8, no_drift_to_forgive, "learner.supertrack.dynaflow.brake_counts_falls:"));
    falls_counted.deviation_end = 0.5;
    try expect(falls_counted.problem() == null);
    // Characters who go on (4.10): a share of them, where the others are put back.
    var all_go_on: dynaflow_trainer.Recipe = .{ .enabled = true, .going_on = .{ .share = 1, .full_hours = 1 } };
    try expect(startsWith(u8, all_go_on.problem().?, "learner.supertrack.dynaflow.going_on: with a deviation end"));
    all_go_on.deviation_end = 0.5;
    try expect(all_go_on.problem() == null);
    // Nobody before 48 minutes, then all of them at once; a line that would end before it begins is refused, and hours
    // that are none.
    all_go_on.going_on = .{ .share = 1, .from_hours = 0.8 };
    try expect(all_go_on.problem() == null);
    const refused = [_]learner.GoingOn{
        .{ .share = 1, .from_hours = 0.8, .full_hours = 0.5 },
        .{ .share = 1, .from_hours = -0.1 },
        .{ .share = 1, .from_hours = nan(f32) },
        .{ .share = 1, .full_hours = -1 },
        .{ .share = 1.5 },
    };
    for (refused) |going_on| {
        all_go_on.going_on = going_on;
        try expect(startsWith(u8, all_go_on.problem().?, "learner.supertrack.dynaflow.going_on: a share"));
    }
    // The learning rate falls, once it has begun to, and not to nothing.
    var falling: dynaflow_trainer.Recipe = .{ .enabled = true, .policy_rate_fall = .{ .to_hours = 10 } };
    try expect(falling.problem() == null);
    const refused_falls = [_]learner.RateFall{
        .{ .from_hours = 2, .to_hours = 1 },
        .{ .from_hours = -1, .to_hours = 1 },
        .{ .to_hours = nan(f32) },
        .{ .to_hours = 10, .to_share = 0 },
        .{ .to_hours = 10, .to_share = 1.5 },
    };
    for (refused_falls) |rate_fall| {
        falling.policy_rate_fall = rate_fall;
        const named: []const u8 = "learner.supertrack.dynaflow.policy_rate_fall:";
        try expect(startsWith(u8, falling.problem().?, named));
    }
    // Whoever has to save himself rehearses it: with a distance from which he has to.
    var saving: dynaflow_trainer.Recipe = .{ .enabled = true, .rehearsal = .{ .saving_steps = 5 } };
    try expect(startsWith(u8, saving.problem().?, "learner.supertrack.dynaflow.rehearsal.saving_steps:"));
    saving.draws.time_per_chunk = true;
    saving.draws.saves_himself_apart_metres = 0.12;
    try expect(saving.problem() == null);
    saving.rehearsal.following_steps = 0;
    try expect(startsWith(u8, saving.problem().?, "learner.supertrack.dynaflow.rehearsal.following_steps:"));
    // Of those who rehearse, a share that follows.
    var some_follow: dynaflow_trainer.Recipe = .{ .enabled = true, .rehearsal = .{ .share = 0.5 } };
    some_follow.rehearsal.following_share = 1;
    try expect(some_follow.problem() == null);
    for ([_]f32{ -0.1, 1.1, nan(f32) }) |following_share| {
        some_follow.rehearsal.following_share = following_share;
        const named: []const u8 = "learner.supertrack.dynaflow.rehearsal.following_share:";
        try expect(startsWith(u8, some_follow.problem().?, named));
    }
    terminating.deviation_end = 0.5;
    try expect(terminating.problem() == null);
    // Episodes carried on (4.11): a share of the starts, and somewhere near enough to go on.
    const over_share: dynaflow_trainer.Recipe = .{ .enabled = true, .carry_on = .{ .share = 1.5 } };
    const refused_share: []const u8 = over_share.problem() orelse return error.TestUnexpectedResult;
    try expect(startsWith(u8, refused_share, "learner.supertrack.dynaflow.carry_on.share:"));
    const nowhere_near: dynaflow_trainer.Recipe = .{ .enabled = true, .carry_on = .{ .share = 0.5, .farthest = 0 } };
    try expect(nowhere_near.problem() != null);
    // A TARGET OF ITS OWN WANTS THE CHUNK's TERMS (the review of Dec 19): the shortcut under N4a's kernels, which would
    // score every chunk against the reference, is refused by the objective's name. And each step of the jumps judged
    // is one of the ladder's jumps - a power of two, at most 2^(levels - 1): 1, 2 and 4 at three levels; not 3 or 8.
    var jumping: dynaflow_trainer.Recipe = .{ .enabled = true, .command = .pose, .shortcut = .{ .share = 0.25 } };
    try expect(jumping.problem() == null);
    jumping.objective = .kernels;
    const under_kernels: []const u8 = jumping.problem() orelse return error.TestUnexpectedResult;
    try expect(startsWith(u8, under_kernels, "learner.supertrack.dynaflow.objective:"));
    jumping.objective = .chunk_terms;
    jumping.generation_rollouts = 8;
    for ([_]u32{ 1, 2, 4 }) |jumps| {
        jumping.generation_jumps = jumps;
        try expect(jumping.problem() == null);
    }
    for ([_]u32{ 3, 8 }) |jumps| {
        jumping.generation_jumps = jumps;
        const off_the_ladder: []const u8 = jumping.problem() orelse return error.TestUnexpectedResult;
        try expect(startsWith(u8, off_the_ladder, "learner.supertrack.dynaflow.generation_jumps:"));
    }
    // WHAT THE FLEET MAY NOT HAVE YET (`fleetProblem`): DF8's fleet - no skip or blend - passes; skips and blends are
    // each refused by their own field's name. Pushes are no longer its question (the trainer tells the fleet the
    // training before each round, B5).
    const fleetProblem = dynaflow_trainer.fleetProblem;
    try expect(fleetProblem(.{}, .{}) == null);
    const skips: []const u8 = fleetProblem(.{ .rate_per_second = 0.2 }, .{}) orelse
        return error.TestUnexpectedResult;
    const blends: []const u8 = fleetProblem(.{}, .{ .rate_per_second = 0.333 }) orelse
        return error.TestUnexpectedResult;
    try expect(startsWith(u8, skips, "learner.supertrack.skips:"));
    try expect(startsWith(u8, blends, "learner.supertrack.blends:"));
}

/// ONE PIECE's STEPS FOR `rbt.survivalOver`, by hand: its decisions' discounted terms and soft terminations, read;
/// each one's survival and its termination's gradient, written.
const HandPiece = struct {
    discounted: []const f32,
    terminations: []const f32,
    survivals: []f32,
    termination_gradients: []f32,

    pub fn count(piece: HandPiece) u32 {
        return @intCast(piece.discounted.len);
    }

    pub fn discountedReward(piece: HandPiece, state: u32) f32 {
        return piece.discounted[state];
    }

    pub fn softTermination(piece: HandPiece, state: u32) f32 {
        return piece.terminations[state];
    }

    pub fn survival(piece: HandPiece, state: u32) f32 {
        return piece.survivals[state];
    }

    pub fn setSurvival(piece: HandPiece, state: u32, alive: f32) void {
        piece.survivals[state] = alive;
    }

    pub fn setTerminationGradient(piece: HandPiece, state: u32, slope: f32) void {
        piece.termination_gradients[state] = slope;
    }
};

test "robot_dynaflow_trainer: a run carried on from its file - its rounds, its policy, its next window's draws" {
    // Two characters on Geno's dance, a small run: chunks of three, two a window, under U(0, 1). TWO ROUNDS, then the
    // policy's file with where the run stands. ANOTHER RUN on the same fleet carries on from the bytes: its rounds,
    // its decisions and its policy - trained and average - are the first's to the bit, and so is the count its
    // average's warm-up goes on from. ONE MORE ROUND OF EACH: the window's flow times and masks are the same to the
    // bit - the draws' counter was carried - and the times are not the first window's. Before it, a file WITHOUT
    // progress - the policy's own two blocks, what another run's start file is - gives null and leaves the run as it
    // was.
    //
    // THE PUSHES (`KeptPushes`): two fifths open, begun a quarter of an hour in, as the first run's file says - and
    // still waiting for their take-off, where it says so. A file with progress and no word of them, as they were
    // written to Dec 24, leaves them as the fleet has them.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const shared: dynaflow_trainer.Shared = .{
        .collect = 6,
        .policy_hidden = 32,
        .rows = 16,
        .policy_rate = 1.0e-3,
        .policy_average_decay = 0.995,
        .policy_gradient_clip = 1,
        .policy_element_clip = 0.1,
        .policy_beta2 = 0.95,
        .policy_muon = true,
        .sigma = 0.1,
        .filter = 0.25,
        .stiffness_filter = 0.5,
        .policy_discount = 0.983,
        .clip_ratio = 3,
        .target_step = 0.05,
        .counts_survival = true,
        .regression_steps = 8,
        .root_target = true,
        .seed = 2612,
        .critic = false,
        .critic_options = .{},
    };
    const recipe: dynaflow_trainer.Recipe = .{ .enabled = true };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const judge_task: track.Task = robot_geno.tracking_task;
    var first_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var second_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var first: Run = (try Run.init(
        testing_allocator,
        &first_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer first.deinit();
    _ = try first.learnRound();
    const characters: usize = learning.fleet.options.envs;
    const first_window_times: []f32 = try arena.dupe(f32, first.chunk_learner.flow_times);
    try expect(first_window_times.len == characters);
    _ = try first.learnRound();
    const started_top: rbt.PushTop = learning.fleet.push_top;
    learning.fleet.push_top = .startingWith(4, 20);
    const waiting_bytes: []u8 = try first.encodePolicy(testing_allocator, 1.5);
    defer testing_allocator.free(waiting_bytes);
    learning.fleet.push_top = .resumedAt(0.4, 0.25);
    const file_bytes: []u8 = try first.encodePolicy(testing_allocator, 1.5);
    defer testing_allocator.free(file_bytes);
    learning.fleet.push_top = started_top;
    var second: Run = (try Run.init(
        testing_allocator,
        &second_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer second.deinit();
    // A FILE WITHOUT PROGRESS: null, the run as it was.
    const plain_bytes: []u8 = try first.chunk_learner.policy.encodeFile(testing_allocator, .tracker);
    defer testing_allocator.free(plain_bytes);
    const fresh_weights: []f32 = try arena.dupe(f32, second.chunk_learner.policy.mirror);
    const without_progress: ?dynaflow_trainer.Progress = try second.carryOn(testing_allocator, plain_bytes);
    try expect(without_progress == null);
    try expect(second.rounds == 0 and second.decisions == 0 and second.chunk_learner.window_number == 0);
    try expectEqualSlices(f32, fresh_weights, second.chunk_learner.policy.mirror);
    // A FILE OF BEFORE THE PUSHES WERE KEPT, and one of a run whose pushes wait.
    const file_shape: [8]u32 = first.chunk_learner.policy.fileShape(.tracker);
    const policy_blocks: [2]kit_mlp.NetworkFile.Block = first.chunk_learner.policy.fileBlocks(&file_shape);
    const older_progress = [4]f32{ 2, 1.5, 16, 0 };
    const older_bytes: []u8 = try kit_mlp.NetworkFile.encode(testing_allocator, &.{
        policy_blocks[0],
        policy_blocks[1],
        .{
            .name = dynaflow_trainer.Progress.block_name,
            .shape = &dynaflow_trainer.Progress.shape,
            .numbers = &older_progress,
        },
    });
    defer testing_allocator.free(older_bytes);
    const older: ?dynaflow_trainer.Progress = try second.carryOn(testing_allocator, older_bytes);
    try expect(older != null and std.meta.eql(started_top, learning.fleet.push_top));
    _ = try second.carryOn(testing_allocator, waiting_bytes);
    try expect(!learning.fleet.pushesHaveBegun() and learning.fleet.pushTopShare() == 0);
    // THE RUN's OWN FILE: carried on.
    const carried: ?dynaflow_trainer.Progress = try second.carryOn(testing_allocator, file_bytes);
    try expectEqual(rbt.PushTop.resumedAt(0.4, 0.25), learning.fleet.push_top);
    learning.fleet.push_top = started_top;
    const progress: dynaflow_trainer.Progress = carried orelse return error.TestUnexpectedResult;
    try expect(progress.rounds == 2 and progress.training_minutes == 1.5);
    try expect(second.rounds == first.rounds and second.decisions == first.decisions and first.rounds == 2);
    const first_policy: *const learner.ChunkPolicy(zn_mlp) = &first.chunk_learner.policy;
    const second_policy: *const learner.ChunkPolicy(zn_mlp) = &second.chunk_learner.policy;
    try expectEqualSlices(f32, first_policy.mirror, second_policy.mirror);
    try expectEqualSlices(f32, first_policy.average, second_policy.average);
    try expect(first_policy.updatesFollowed() == 16 and second_policy.updatesFollowed() == 16);
    try expect(second_policy.average_is_warm == first_policy.average_is_warm);
    // ONE MORE ROUND OF EACH: the same window, drawn the same.
    _ = try first.learnRound();
    _ = try second.learnRound();
    try expect(second.rounds == 3 and second.chunk_learner.window_number == first.chunk_learner.window_number);
    try expectEqualSlices(f32, first.chunk_learner.flow_times, second.chunk_learner.flow_times);
    try expectEqualSlices(dynaflow.SiteMask, first.chunk_learner.masks, second.chunk_learner.masks);
    var times_moved: u32 = 0;
    for (first_window_times, first.chunk_learner.flow_times) |first_window, third_window| {
        times_moved += @intFromBool(first_window != third_window);
    }
    try expect(times_moved == characters);
    try expect(second_policy.updatesFollowed() == 24);
    report.print("\n  carried on: {d} rounds, {d} decisions, {d} updates; the third window's times {d:.4} {d:.4}", .{
        second.rounds,
        second.decisions,
        second_policy.updatesFollowed(),
        second.chunk_learner.flow_times[0],
        second.chunk_learner.flow_times[1],
    });
}

test "robot_dynaflow_trainer: a run with the critic on carried on - its critic's network and fits the file's (B2)" {
    // Two characters on Geno's dance, a small run with the chunk learner's critic on (`Shared.critic`), its network
    // small. TWO ROUNDS, then the run's file: it keeps the critic (`KeptCritic`). ANOTHER RUN on the same fleet, its
    // critic fresh - drawn from the same seed, never fit - carries on from the bytes: its critic's numbers are the
    // first's to the bit, its fits counted on. Before it, the same run's file WITHOUT the critic's block - what a run
    // with the critic off writes - is refused (`error.CriticNotCarried`) and leaves the run as it was.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const shared: dynaflow_trainer.Shared = .{
        .collect = 6,
        .policy_hidden = 32,
        .rows = 16,
        .policy_rate = 1.0e-3,
        .policy_average_decay = 0.995,
        .policy_gradient_clip = 1,
        .policy_element_clip = 0.1,
        .policy_beta2 = 0.95,
        .policy_muon = true,
        .sigma = 0.1,
        .filter = 0.25,
        .stiffness_filter = 0.5,
        .policy_discount = 0.983,
        .clip_ratio = 3,
        .target_step = 0.05,
        .counts_survival = true,
        .regression_steps = 8,
        .root_target = true,
        .seed = 2612,
        .critic = true,
        .critic_options = .{ .hidden_widths = .{ 16, 8 } },
    };
    const recipe: dynaflow_trainer.Recipe = .{ .enabled = true };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const judge_task: track.Task = robot_geno.tracking_task;
    var first_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var second_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var first: Run = (try Run.init(
        testing_allocator,
        &first_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer first.deinit();
    _ = try first.learnRound();
    _ = try first.learnRound();
    const first_window_critic: *resident.SimulatorCritic = first.chunk_learner.critic orelse
        return error.TestUnexpectedResult;
    const first_critic: *robot_critic.ConditionCritic = first_window_critic.critic;
    try expect(first_critic.fit_count == 2);
    const file_bytes: []u8 = try first.encodePolicy(testing_allocator, 1.5);
    defer testing_allocator.free(file_bytes);
    // The same run's file as a run with the critic off writes it: no critic's block.
    const without_critic: []u8 = without: {
        first.chunk_learner.critic = null;
        defer first.chunk_learner.critic = first_window_critic;
        break :without try first.encodePolicy(testing_allocator, 1.5);
    };
    defer testing_allocator.free(without_critic);
    var second: Run = (try Run.init(
        testing_allocator,
        &second_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer second.deinit();
    const second_window_critic: *resident.SimulatorCritic = second.chunk_learner.critic orelse
        return error.TestUnexpectedResult;
    const second_critic: *robot_critic.ConditionCritic = second_window_critic.critic;
    const first_numbers: []f32 = try arena.alloc(f32, first_critic.numberCount());
    first_critic.copyNumbers(first_numbers);
    const fresh_numbers: []f32 = try arena.alloc(f32, second_critic.numberCount());
    second_critic.copyNumbers(fresh_numbers);
    try expect(!eql(f32, first_numbers, fresh_numbers) and second_critic.isFresh());
    // WITHOUT THE CRITIC's BLOCK: refused, the run as it was.
    try expectError(error.CriticNotCarried, second.carryOn(testing_allocator, without_critic));
    const numbers_after_refusal: []f32 = try arena.alloc(f32, second_critic.numberCount());
    second_critic.copyNumbers(numbers_after_refusal);
    try expectEqualSlices(f32, fresh_numbers, numbers_after_refusal);
    try expect(second.rounds == 0 and second_critic.isFresh());
    // THE RUN's OWN FILE: the critic carried on with the policy.
    const carried: ?dynaflow_trainer.Progress = try second.carryOn(testing_allocator, file_bytes);
    try expect(carried != null and second.rounds == 2);
    const carried_numbers: []f32 = try arena.alloc(f32, second_critic.numberCount());
    second_critic.copyNumbers(carried_numbers);
    try expectEqualSlices(f32, first_numbers, carried_numbers);
    try expect(second_critic.fit_count == 2 and !second_critic.isFresh());
    try expectEqualSlices(f32, first.chunk_learner.policy.mirror, second.chunk_learner.policy.mirror);
}

test "robot_dynaflow_trainer: a policy's file says what its rows mean - its normaliser adopted, another rule refused" {
    // Two characters on Geno's dance, a small run; one round, its file. A SECOND RUN whose normaliser was drawn
    // otherwise reads it: its normaliser - the very numbers its learner's rule reads - becomes the file's to the bit,
    // and its policy the file's. A THIRD RUN, its decision filter's share another, is refused by that number's name
    // and left as it was. And a file that does NOT say what its rows mean - the policy's own two blocks, an older
    // file's - is read by it, its normaliser kept its own.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const shared: dynaflow_trainer.Shared = .{
        .collect = 6,
        .policy_hidden = 32,
        .rows = 16,
        .policy_rate = 1.0e-3,
        .policy_average_decay = 0.995,
        .policy_gradient_clip = 1,
        .policy_element_clip = 0.1,
        .policy_beta2 = 0.95,
        .policy_muon = true,
        .sigma = 0.1,
        .filter = 0.25,
        .stiffness_filter = 0.5,
        .policy_discount = 0.983,
        .clip_ratio = 3,
        .target_step = 0.05,
        .counts_survival = true,
        .regression_steps = 8,
        .root_target = true,
        .seed = 2612,
        .critic = false,
        .critic_options = .{},
    };
    var other_filter: dynaflow_trainer.Shared = shared;
    other_filter.filter = 0.3;
    const recipe: dynaflow_trainer.Recipe = .{ .enabled = true };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const judge_task: track.Task = robot_geno.tracking_task;
    // The second and third runs' normalisers, drawn otherwise than the fixture's.
    const feature_count: usize = learning.rule.normalizer.mean.len;
    var prng: Random.DefaultPrng = .init(4071);
    const random: Random = prng.random();
    const other_numbers: []f32 = try arena.alloc(f32, 4 * feature_count);
    for (other_numbers) |*number| {
        number.* = 1 + random.float(f32);
    }
    const second_mean: []f32 = other_numbers[0..feature_count];
    const second_spread: []f32 = other_numbers[feature_count..][0..feature_count];
    const third_mean: []f32 = other_numbers[2 * feature_count ..][0..feature_count];
    const third_spread: []f32 = other_numbers[3 * feature_count ..][0..feature_count];
    const third_mean_before: []f32 = try arena.dupe(f32, third_mean);
    var first_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var second_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var third_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var first: Run = (try Run.init(
        testing_allocator,
        &first_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer first.deinit();
    _ = try first.learnRound();
    const file_bytes: []u8 = try first.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(file_bytes);
    try expect(try dynaflow_trainer.Meaning.isSaidBy(file_bytes));
    // THE SECOND RUN: nothing differs in the rule; the file's normaliser adopted, in place.
    var second: Run = (try Run.init(
        testing_allocator,
        &second_pipe,
        model,
        learning.fleet,
        .{ .mean = second_mean, .spread = second_spread },
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer second.deinit();
    try expect(try second.meaningProblem(testing_allocator, file_bytes) == null);
    try second.readPolicy(testing_allocator, file_bytes);
    try expect(second.chunk_learner.rule.normalizer.mean.ptr == second_mean.ptr);
    try expectEqualSlices(f32, learning.rule.normalizer.mean, second_mean);
    try expectEqualSlices(f32, learning.rule.normalizer.spread, second_spread);
    try expectEqualSlices(f32, first.chunk_learner.policy.mirror, second.chunk_learner.policy.mirror);
    // THE THIRD RUN, its filter's share another: refused by the number's name, and left as it was.
    var third: Run = (try Run.init(
        testing_allocator,
        &third_pipe,
        model,
        learning.fleet,
        .{ .mean = third_mean, .spread = third_spread },
        judge_task,
        recipe,
        other_filter,
    )) orelse return error.TestUnexpectedResult;
    defer third.deinit();
    const third_weights_before: []f32 = try arena.dupe(f32, third.chunk_learner.policy.mirror);
    const difference: ?[]const u8 = try third.meaningProblem(testing_allocator, file_bytes);
    try expect(difference != null);
    try expect(startsWith(u8, difference.?, "the decision filter's share for the joints"));
    try expectError(error.PolicyMeaningDiffers, third.readPolicy(testing_allocator, file_bytes));
    try expectEqualSlices(f32, third_weights_before, third.chunk_learner.policy.mirror);
    try expectEqualSlices(f32, third_mean_before, third_mean);
    // A FILE THAT DOES NOT SAY: read, the reader's normaliser its own still.
    const plain_bytes: []u8 = try first.chunk_learner.policy.encodeFile(testing_allocator, .tracker);
    defer testing_allocator.free(plain_bytes);
    try expect(!try dynaflow_trainer.Meaning.isSaidBy(plain_bytes));
    try third.readPolicy(testing_allocator, plain_bytes);
    try expectEqualSlices(f32, first.chunk_learner.policy.mirror, third.chunk_learner.policy.mirror);
    try expectEqualSlices(f32, third_mean_before, third_mean);
    report.print("\n  the file's meaning: {d} features' normaliser adopted; another run refused: {s}", .{
        feature_count,
        difference.?,
    });
}

test "robot_dynaflow_trainer: a policy keeps its springs in a run whose stiffnesses reach further (4.34)" {
    // A run whose limbs' stiffnesses reach as far as the servo's law has them, and one where they reach three octaves
    // (`Recipe.stiffness_octaves`). The second begins from the first's file: told the same - the stiffnesses it chose
    // before in the measure of each - both ask every limb for the same springs and every joint for the same place. The
    // second's file says how far they reach, in a layout that a build from before this refuses, and so its player's
    // servo is the run's; the first's file is what it always was. A reach of nothing, and a cost below nothing or of
    // what is not counted, the recipe refuses.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const narrow_recipe: dynaflow_trainer.Recipe = .{ .enabled = true, .command = .pose };
    var wide_recipe: dynaflow_trainer.Recipe = narrow_recipe;
    wide_recipe.stiffness_octaves = 3;
    const narrow_octaves: f32 = narrow_recipe.stiffness_octaves;
    try expectEqual(narrow_octaves, fleet.options.task.gains.stiffness_octaves);
    var narrow_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var narrow: Run = (try Run.init(
        testing_allocator,
        &narrow_pipe,
        model,
        fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        narrow_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer narrow.deinit();
    // Weights that choose something: a fresh policy's head is all but nothing.
    var prng: Random.DefaultPrng = .init(434);
    const random: Random = prng.random();
    const drawn: []f32 = try arena.alloc(f32, narrow.chunk_learner.policy.mirror.len);
    for (drawn) |*weight| {
        weight.* = 0.05 * random.floatNorm(f32);
    }
    narrow.chunk_learner.policy.setWeights(drawn);
    const narrow_file: []u8 = try narrow.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(narrow_file);
    // The second run, on a fleet whose servo is its recipe's.
    fleet.options.task.gains.stiffness_octaves = wide_recipe.stiffness_octaves;
    var wide_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var wide: Run = (try Run.init(
        testing_allocator,
        &wide_pipe,
        model,
        fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        wide_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer wide.deinit();
    try expect(try wide.meaningProblem(testing_allocator, narrow_file) == null);
    try wide.readPolicy(testing_allocator, narrow_file);
    const layout: dynaflow.ChunkLayout = wide.chunk_learner.policy.layout;
    const joint_numbers: usize = rbt.actionSize(model);
    const narrow_row: []f32 = try arena.alloc(f32, layout.inputWidth());
    for (narrow_row) |*number| {
        number.* = random.floatNorm(f32);
    }
    const wide_row: []f32 = try arena.dupe(f32, narrow_row);
    for (wide_row[layout.actionBeforeAt() + joint_numbers ..]) |*stiffness| {
        stiffness.* *= narrow_octaves / wide_recipe.stiffness_octaves;
    }
    const narrow_law: rbt.ServoLaw = narrow.judge_options.task.gains.law();
    const wide_law: rbt.ServoLaw = wide.judge_options.task.gains.law();
    const narrow_chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    const wide_chunk: []f32 = try arena.alloc(f32, layout.outputWidth());
    var softest: f32 = inf(f32);
    var stiffest: f32 = 0;
    var farthest_apart: f32 = 0;
    // The trained weights, then their average.
    const narrow_policy: *const learner.ChunkPolicy(zn_mlp) = &narrow.chunk_learner.policy;
    const wide_policy: *const learner.ChunkPolicy(zn_mlp) = &wide.chunk_learner.policy;
    for ([_][2][]const f32{
        .{ narrow_policy.mirror, wide_policy.mirror },
        .{ narrow_policy.average, wide_policy.average },
    }) |weights| {
        narrow_policy.act(weights[0], narrow_row, narrow_chunk);
        wide_policy.act(weights[1], wide_row, wide_chunk);
        for (narrow_chunk, wide_chunk, 0..) |narrow_number, wide_number, index| {
            const is_stiffness: bool = index % layout.action_width >= joint_numbers;
            if (!is_stiffness) {
                farthest_apart = @max(farthest_apart, @abs(wide_number - narrow_number));
                continue;
            }
            const frequency: f32 = rbt.limbSpringFrequency(narrow_law, narrow_number);
            const same_frequency: f32 = rbt.limbSpringFrequency(wide_law, wide_number);
            farthest_apart = @max(farthest_apart, @abs(same_frequency / frequency - 1));
            softest = @min(softest, frequency);
            stiffest = @max(stiffest, frequency);
        }
    }
    report.print("\n  the same springs by other numbers: from {d:.1} to {d:.1} Hz, {e:.1} apart at most", .{
        softest,
        stiffest,
        farthest_apart,
    });
    try expect(stiffest > 1.05 * softest);
    try expect(farthest_apart < 1.0e-5);
    // Told the stiffnesses before in the first's measure, the second would choose otherwise: it reads them.
    const misread_chunk: []f32 = narrow_chunk;
    wide_policy.act(wide_policy.average, narrow_row, misread_chunk);
    var farthest_misread: f32 = 0;
    for (wide_chunk, misread_chunk) |chosen, misread| {
        farthest_misread = @max(farthest_misread, @abs(misread - chosen));
    }
    try expect(farthest_misread > 0.01);
    // The files: the first's layout is the one from before there was a reach, the second's another.
    const wide_file: []u8 = try wide.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(wide_file);
    try expectEqual(wide_recipe.stiffness_octaves, try dynaflow_trainer.Meaning.reachIn(testing_allocator, wide_file));
    for ([_][]const u8{ narrow_file, wide_file }, [_]u32{ 1, 3 }) |file, layout_version| {
        var rule_shape: [2]u32 = undefined;
        try kit_mlp.NetworkFile.readShape(file, dynaflow_trainer.Meaning.rule_block, &rule_shape);
        try expectEqual(layout_version, rule_shape[0]);
    }
    const player_file: []u8 = try wide.encodePlayer(testing_allocator);
    defer testing_allocator.free(player_file);
    var player: dynaflow_trainer.Player = try .read(testing_allocator, player_file);
    defer player.deinit(testing_allocator);
    const base: track.Fleet.Options = .{ .task = robot_geno.tracking_task };
    try expectEqualDeep(wide_law, player.fleetOptions(base).task.gains.law());
    try expectEqualSlices(u32, wide.chunk_learner.options.times_ahead, player.times_ahead);
    // What the recipe refuses.
    try expect(wide_recipe.problem() == null);
    var rigid: dynaflow_trainer.Recipe = narrow_recipe;
    rigid.stiffness_octaves = 0;
    try expect(startsWith(u8, rigid.problem().?, "learner.supertrack.dynaflow.stiffness_octaves"));
    var paid: dynaflow_trainer.Recipe = narrow_recipe;
    paid.aux.power = -1;
    const names_the_three: []const u8 = "learner.supertrack.dynaflow.aux: torque, power and acceleration";
    try expect(startsWith(u8, paid.problem().?, names_the_three));
    var uncounted: dynaflow_trainer.Recipe = narrow_recipe;
    uncounted.aux.torque = 1;
    uncounted.objective = .kernels;
    try expect(startsWith(u8, uncounted.problem().?, names_the_three));
}

test "robot_dynaflow_trainer: a policy's file says how the joints of the body it learned with are driven (4.36)" {
    // A run whose body has light flywheels in its joints and quick springs (`Recipe.drive`), beside one that has them
    // as they always were. The first's file says both numbers, behind the reach of its stiffnesses, in a layout that a
    // build from before this refuses; its player has them, and its servo is the run's. The second's file is what it
    // always was, and the first can begin from it: the same policy, in a new body. No body is driven by nothing.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const usual_recipe: dynaflow_trainer.Recipe = .{ .enabled = true, .command = .pose };
    var light_recipe: dynaflow_trainer.Recipe = usual_recipe;
    light_recipe.stiffness_octaves = 1.5;
    light_recipe.drive = .{ .flywheels = 0.5, .hertz = 36.4 };
    try expect(light_recipe.problem() == null);
    var usual_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var usual: Run = (try Run.init(
        testing_allocator,
        &usual_pipe,
        model,
        fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        usual_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer usual.deinit();
    const usual_file: []u8 = try usual.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(usual_file);
    // The light run, on a fleet whose servo is its recipe's.
    fleet.options.task.gains.stiffness_octaves = light_recipe.stiffness_octaves;
    fleet.options.task.gains.frequency = light_recipe.drive.hertz;
    var light_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var light: Run = (try Run.init(
        testing_allocator,
        &light_pipe,
        model,
        fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        light_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer light.deinit();
    const light_file: []u8 = try light.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(light_file);
    const Meaning = dynaflow_trainer.Meaning;
    for ([_][]const u8{ usual_file, light_file }, [_]u32{ 1, 7 }) |file, layout_version| {
        var rule_shape: [2]u32 = undefined;
        try kit_mlp.NetworkFile.readShape(file, Meaning.rule_block, &rule_shape);
        try expectEqual(layout_version, rule_shape[0]);
    }
    try expectEqual(robot_geno.Drive{}, try Meaning.driveIn(testing_allocator, usual_file));
    try expectEqual(light_recipe.drive, try Meaning.driveIn(testing_allocator, light_file));
    try expectEqual(light_recipe.stiffness_octaves, try Meaning.reachIn(testing_allocator, light_file));
    const player_file: []u8 = try light.encodePlayer(testing_allocator);
    defer testing_allocator.free(player_file);
    var player: dynaflow_trainer.Player = try .read(testing_allocator, player_file);
    defer player.deinit(testing_allocator);
    try expectEqual(light_recipe.drive, player.drive);
    try expectEqualSlices(u32, light.chunk_learner.options.times_ahead, player.times_ahead);
    const base: track.Fleet.Options = .{ .task = robot_geno.tracking_task };
    const light_law: rbt.ServoLaw = light.judge_options.task.gains.law();
    try expectEqual(light_recipe.drive.hertz, light_law.frequency);
    try expectEqualDeep(light_law, player.fleetOptions(base).task.gains.law());
    // The one goes on from the other's file, either way.
    try light.readPolicy(testing_allocator, usual_file);
    try usual.readPolicy(testing_allocator, light_file);
    // What the recipe refuses.
    for ([_]robot_geno.Drive{ .{ .flywheels = 0 }, .{ .hertz = 0 } }) |drive| {
        var undriven: dynaflow_trainer.Recipe = usual_recipe;
        undriven.drive = drive;
        try expect(startsWith(u8, undriven.problem().?, "learner.supertrack.dynaflow.drive"));
    }
}

test "robot_dynaflow_trainer: a policy that leans on its leader's pose says so, in its file and its player's (4.26)" {
    // Two runs of one recipe, one of them leaning (`Recipe.leans_on_leader`): each reads its own file, and neither
    // the other's, refused by the rule's layout - the same weights would be played with a pose under them, or
    // without. A player made from the leaning run's file leans as it did; one from the other's does not. And the
    // recipe refuses what a lean cannot be put under.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const judge_task: track.Task = robot_geno.tracking_task;
    const upright_recipe: dynaflow_trainer.Recipe = .{ .enabled = true, .command = .pose };
    var leaning_recipe: dynaflow_trainer.Recipe = upright_recipe;
    leaning_recipe.leans_on_leader = true;
    try expect(leaning_recipe.problem() == null);
    var upright_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var leaning_pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var upright: Run = (try Run.init(
        testing_allocator,
        &upright_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        upright_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer upright.deinit();
    var leaning: Run = (try Run.init(
        testing_allocator,
        &leaning_pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        leaning_recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer leaning.deinit();
    const upright_file: []u8 = try upright.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(upright_file);
    const leaning_file: []u8 = try leaning.encodePolicy(testing_allocator, 0.5);
    defer testing_allocator.free(leaning_file);
    const Side = struct { run: *Run, own_file: []const u8, other_file: []const u8, lean: dynaflow.Lean };
    const sides = [2]Side{
        .{ .run = &upright, .own_file = upright_file, .other_file = leaning_file, .lean = .{} },
        .{ .run = &leaning, .own_file = leaning_file, .other_file = upright_file, .lean = .while_following },
    };
    for (sides) |side| {
        const run: *Run = side.run;
        try run.readPolicy(testing_allocator, side.own_file);
        const difference: ?[]const u8 = try run.meaningProblem(testing_allocator, side.other_file);
        try expect(startsWith(u8, difference.?, "the rule's layout: whether he leans"));
        try expectError(error.PolicyMeaningDiffers, run.readPolicy(testing_allocator, side.other_file));
        const player_file: []u8 = try run.encodePlayer(testing_allocator);
        defer testing_allocator.free(player_file);
        var player: dynaflow_trainer.Player = try .read(testing_allocator, player_file);
        defer player.deinit(testing_allocator);
        const played: dynaflow.Lean = player.layout.lean;
        try expect(played.from == side.lean.from and played.whole_from == side.lean.whole_from);
        // The lean's two numbers stand before the times ahead in the file: those are read past them.
        try expectEqualSlices(u32, run.chunk_learner.options.times_ahead, player.times_ahead);
    }
    var tracker: dynaflow_trainer.Recipe = leaning_recipe;
    tracker.command = .tracker;
    const by_offsets: []const u8 = "learner.supertrack.dynaflow.leans_on_leader: commanded by pose";
    try expect(startsWith(u8, tracker.problem().?, by_offsets));
    var jumping: dynaflow_trainer.Recipe = leaning_recipe;
    jumping.shortcut.share = 0.5;
    const with_own_targets: []const u8 = "learner.supertrack.dynaflow.leans_on_leader: with no chunk aimed";
    try expect(startsWith(u8, jumping.problem().?, with_own_targets));
}

test "robot_dynaflow_trainer: a player's file plays the judge's chunks, to the bit, and so does a page that rises" {
    // A small run commanded by pose on Geno's dance, the limbs' stiffness commanded, its judge's t0 and steps not the
    // defaults; one round, so that its slow average is not its trained weights. ITS PLAYER's FILE, read with no kit:
    // its fleet's options the judge's - the action's scale, the decision's length, the command, the limbs, every box
    // to the bit - and its settings the judge's. Then the judge's actor and the player's, each on a judge's fleet
    // made from its own options at the same two starts, nine decisions - three chunks: every action and every joint
    // the same, to the bit, and no chunk failed. THE PAGE's SHOW (`lab.ChunkShow`, PH2) from the first start: the same
    // first second as a judge's actor plays from it alone, every joint to the bit. The player's weights read from the
    // file alone: moved by a thousandth, the actions differ.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const shared: dynaflow_trainer.Shared = small_shared;
    const recipe: dynaflow_trainer.Recipe = .{ .enabled = true, .judge_start_time = 0.9, .judge_steps = 2 };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    const judge_task: track.Task = robot_geno.tracking_task;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var run: Run = (try Run.init(
        testing_allocator,
        &pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        judge_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer run.deinit();
    _ = try run.learnRound();
    const policy_weights: []const f32 = run.chunk_learner.policy.mirror;
    const average: []const f32 = run.chunk_learner.policy.average;
    try expect(!eql(u8, sliceAsBytes(policy_weights), sliceAsBytes(average)));
    const bytes: []u8 = try run.encodePlayer(testing_allocator);
    defer testing_allocator.free(bytes);
    var player: dynaflow_trainer.Player = try .read(testing_allocator, bytes);
    defer player.deinit(testing_allocator);
    try expect(player.weights.ptr != average.ptr);
    // ITS FLEET's OPTIONS AND ITS SETTINGS, the judge's.
    const judge_options: track.Fleet.Options = run.judge_options;
    const base: track.Fleet.Options = .{ .task = judge_task, .body_names = judge_options.body_names };
    const player_options: track.Fleet.Options = player.fleetOptions(base);
    try expectEqual(judge_options.action_scale, player_options.action_scale);
    try expectEqual(judge_options.decide_every, player_options.decide_every);
    try expectEqual(judge_options.command, player_options.command);
    try expect(judge_options.limb_stiffness and player_options.limb_stiffness);
    const judge_boxes: []const ?rbt.RotationBox = judge_options.rotation_boxes.?;
    const player_boxes: []const ?rbt.RotationBox = player_options.rotation_boxes.?;
    try expectEqual(judge_boxes.len, player_boxes.len);
    var boxed_joints: usize = 0;
    for (judge_boxes, player_boxes) |judge_box, player_box| {
        try expectEqual(judge_box == null, player_box == null);
        const box: rbt.RotationBox = judge_box orelse continue;
        const read_box: rbt.RotationBox = player_box.?;
        // The center whole; the corners' three numbers, all a box's corner holds.
        const center: [4]f32 = box.center;
        const read_center: [4]f32 = read_box.center;
        const corners: [2][4]f32 = .{ box.low, box.high };
        const read_corners: [2][4]f32 = .{ read_box.low, read_box.high };
        try expect(eql(u8, sliceAsBytes(&center), sliceAsBytes(&read_center)));
        for (corners, read_corners) |corner, read_corner| {
            try expect(eql(u8, sliceAsBytes(corner[0..3]), sliceAsBytes(read_corner[0..3])));
        }
        boxed_joints += 1;
    }
    try expect(boxed_joints > 0);
    var judge_settings: learner.ActorSettings = dynaflow_trainer.actorSettings(recipe, run.chunk_learner.options);
    var player_settings: learner.ActorSettings = player.trackingSettings();
    try expectEqual(@as(f32, 0.9), player_settings.sampler.start_time);
    try expectEqual(@as(u32, 2), player_settings.sampler.steps);
    try expectEqual(judge_settings.sampler.shares, player_settings.sampler.shares);
    try expectEqual(judge_settings.replan, player_settings.replan);
    try expectEqualSlices(u32, judge_settings.times_ahead, player_settings.times_ahead);
    // A seed of the test's own for both: a page draws its own noise.
    judge_settings.seed = 77;
    player_settings.seed = 77;
    // THE TWO ACTORS, each on a judge's fleet of its own options, at the same starts.
    const clip: *const dance.Clip = learning.fleet.clips[0];
    const starts = [_]usize{ 1, 240 };
    var judge_play: track.Judging = try .init(testing_allocator, model, clip, judge_options, &starts);
    defer judge_play.deinit();
    var player_play: track.Judging = try .init(testing_allocator, model, clip, player_options, &starts);
    defer player_play.deinit();
    var judge_actor: learner.ChunkActor = try .init(arena, judge_play.fleet, run.playedPolicy(), judge_settings);
    const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(player_options.body_names).?;
    var player_actor: learner.ChunkActor = try .init(arena, player_play.fleet, player.played(sites), player_settings);
    const decisions: usize = 3 * player.layout.decisions;
    for (0..decisions) |_| {
        _ = judge_play.advance(judge_actor.actor(), 1);
        _ = player_play.advance(player_actor.actor(), 1);
        try expect(eql(u8, sliceAsBytes(judge_play.actions), sliceAsBytes(player_play.actions)));
        for (judge_play.fleet.data, player_play.fleet.data) |judge_data, player_data| {
            const judge_joints: []const f32 = judge_data.joint_positions;
            try expect(eql(u8, sliceAsBytes(judge_joints), sliceAsBytes(player_data.joint_positions)));
        }
    }
    try expectEqual(@as(u32, 0), judge_actor.failed_chunks);
    try expectEqual(@as(u32, 0), player_actor.failed_chunks);
    var any_action: bool = false;
    for (player_play.actions) |action| {
        any_action = any_action or action != 0;
    }
    try expect(any_action);
    // THE PAGE's SHOW: the player on the page's own fleet (`lab.ChunkShow`: the run's options made the judge's), from
    // the first start alone - against a judge's actor from that start alone, a second of decisions.
    const first_start = [_]usize{starts[0]};
    var alone_play: track.Judging = try .init(testing_allocator, model, clip, judge_options, &first_start);
    defer alone_play.deinit();
    var alone_actor: learner.ChunkActor = try .init(arena, alone_play.fleet, run.playedPolicy(), judge_settings);
    const base_one: track.Fleet.Options = .{ .envs = 1, .task = judge_task, .body_names = judge_options.body_names };
    var show: lab.ChunkShow = try .start(arena, model, clip, starts[0], &player, base_one, player_settings, .judged);
    defer show.end();
    const second_decisions: usize = 30;
    for (0..second_decisions) |_| {
        _ = alone_play.advance(alone_actor.actor(), 1);
        show.decide();
        try expect(eql(u8, sliceAsBytes(alone_play.actions), sliceAsBytes(show.actions)));
        const alone_joints: []const f32 = alone_play.fleet.data[0].joint_positions;
        try expect(eql(u8, sliceAsBytes(alone_joints), sliceAsBytes(show.fleet.data[0].joint_positions)));
    }
    try expectEqual(@as(u32, 0), show.chunk_actor.failed_chunks);
    // THE POSE DRAWN (`lab.ChunkShow.drawnPoseInto`): with nothing owed, the joints before the last decision, to the
    // bit; with a whole decision owed, the joints now, to rounding - the arc between them is each joint's own.
    const coordinate_count: usize = model.coordinate_count;
    const drawn: []f32 = try arena.alloc(f32, coordinate_count);
    const before: []const f32 = show.previous_joints[0..coordinate_count];
    const now: []const f32 = show.fleet.data[0].joint_positions[0..coordinate_count];
    try expect(!eql(u8, sliceAsBytes(before), sliceAsBytes(now)));
    show.owed_seconds = 0;
    show.drawnPoseInto(0, drawn);
    try expect(eql(u8, sliceAsBytes(drawn), sliceAsBytes(before)));
    show.owed_seconds = show.decision_seconds;
    show.drawnPoseInto(0, drawn);
    for (drawn, now) |drawn_number, now_number| {
        try expectApproxEqAbs(now_number, drawn_number, 1.0e-4);
    }
    // A SHOW THAT RISES (`lab.ChunkShow.Episodes.rises`; Simon, Dec 21): knocked down while tracking, it plays free -
    // no site, from noise, a fresh chunk - and nothing ends; tracking again (`resumeTracking`), its reference is placed
    // on it, the reference's root over the character's to the millimetre, and the actor tracks from a fresh chunk.
    var rising_show: lab.ChunkShow = try .start(
        arena,
        model,
        clip,
        starts[0],
        &player,
        base_one,
        player_settings,
        .rises,
    );
    defer rising_show.end();
    try expect(!rising_show.is_rising);
    rising_show.fleet.push(0, 6.0, 0.3);
    var decisions_to_fall: usize = 0;
    while (!rising_show.is_rising and decisions_to_fall < 90) : (decisions_to_fall += 1) {
        rising_show.decide();
    }
    try expect(rising_show.is_rising);
    try expect(rising_show.fleet.steps[0] > 0 and !rising_show.fleet.dones[0]);
    const free_settings: learner.ActorSettings = rising_show.chunk_actor.settings;
    try expectEqual(dynaflow.no_site, free_settings.site_mask);
    try expectEqual(@as(f32, 0), free_settings.sampler.start_time);
    try expectEqual(dynaflow_trainer.generation_sampler_steps, free_settings.sampler.steps);
    try expect(rising_show.drawsChunkNext(0));
    rising_show.decide();
    try expect(rising_show.fleet.steps[0] > 0);
    rising_show.resumeTracking();
    try expect(!rising_show.is_rising);
    try expectEqual(player_settings.site_mask, rising_show.chunk_actor.settings.site_mask);
    try expectEqual(player_settings.sampler.start_time, rising_show.chunk_actor.settings.sampler.start_time);
    try expect(rising_show.drawsChunkNext(0));
    const rising_fleet: *track.Fleet = rising_show.fleet;
    rising_fleet.referenceAt(rising_fleet.clips[rising_fleet.clip_of[0]], 0);
    const reference_root: Vec = rising_fleet.reference.state.positions[rising_fleet.root];
    const character_root: Vec = rising_fleet.data[0].body_positions[rising_fleet.root];
    try expectApproxEqAbs(character_root[0], reference_root[0], 1.0e-3);
    try expectApproxEqAbs(character_root[1], reference_root[1], 1.0e-3);
    // THE FRAME IT RESUMES AT (`lab.ChunkShow.nearestResumeFrame`): a character put on a resume frame's own pose
    // resumes at that frame - its row the table's to the rounding of its velocities, every other frame's farther.
    const stored_frame: usize = rising_show.resume_frames[rising_show.resume_frames.len / 2];
    rising_fleet.startAt(0, 0, stored_frame);
    try expectEqual(stored_frame, rising_show.nearestResumeFrame(0));
    // THE PAGE's HAND (`lab.grabbedPointMass`; Dec 21, the page's grab on Simon's phone: "stateOf needs the velocity
    // stage, but this Data is only at .position"): the point mass a grab measures on him leaves his state whole - every
    // stage current, as the chunk his next decision draws reads it - where `rbt.pointMass` alone leaves the position
    // stage.
    const grabbed: *rbt.Data = &rising_fleet.data[0];
    rbt.forward(model, grabbed);
    const hand_jacobian: []Vec = try arena.alloc(Vec, model.dof_count);
    const hand_column: []f32 = try arena.alloc(f32, model.dof_count);
    const grabbed_body: u32 = _u32(rising_fleet.root);
    const grabbed_point: Vec = grabbed.body_positions[grabbed_body];
    const grabbed_mass: f32 =
        lab.grabbedPointMass(model, grabbed, grabbed_body, grabbed_point, hand_jacobian, hand_column);
    try expect(grabbed_mass > 0);
    try expect(grabbed.stage.atLeast(.velocity));
    try expect(rising_show.drawsChunkNext(0));
    rising_show.decide();
    // THE GIVE-UP (`Rising.give_up_decisions`): knocked down again and down a whole watch without standing, its
    // episode begins again, tracking, and the give-up is counted.
    rising_show.fleet.push(0, 6.0, 0.3);
    var decisions_to_fall_again: usize = 0;
    while (!rising_show.is_rising and decisions_to_fall_again < 90) : (decisions_to_fall_again += 1) {
        rising_show.decide();
    }
    try expect(rising_show.is_rising);
    rising_show.down_decisions = rising_show.rising.?.give_up_decisions - 1;
    rising_show.decide();
    try expectEqual(@as(u32, 1), rising_show.given_up);
    try expect(!rising_show.is_rising);
    try expectEqual(player_settings.site_mask, rising_show.chunk_actor.settings.site_mask);
    try expectEqual(@as(u32, 0), rising_show.fleet.steps[0]);
    // THE PLAYER's WEIGHTS MOVED, each by a thousandth: the next chunk differs - its actions are the file's weights'.
    for (player.weights) |*weight| {
        weight.* *= 1.001;
    }
    for (0..player.layout.decisions) |_| {
        _ = judge_play.advance(judge_actor.actor(), 1);
        _ = player_play.advance(player_actor.actor(), 1);
    }
    try expect(!eql(u8, sliceAsBytes(judge_play.actions), sliceAsBytes(player_play.actions)));
}

test "robot_dynaflow: the order - its numbers by hand, a take's styles, a stick's path (4.11)" {
    // A character at (1, 2) that faces +y, ordered to dance and to be at (1, 3) facing -x: one metre ahead of it, its
    // facing a quarter turn to its left. Then what is not given: zeros.
    const quarter_turn: f32 = 0.5 * pi;
    const frame: rbt.Pose = .{ .pos = vec(1, 2, 0.9), .rot = zm.quatFromAxisAngle(vec(0, 0, 1), quarter_turn) };
    const ahead: dynaflow.PathPoint = .{ .place = vec(1, 3, 0), .heading_rad = pi };
    var numbers: [dynaflow.order_width]f32 = undefined;
    dynaflow.orderInto(.{ .style = .dance, .path = @splat(ahead) }, frame, &numbers);
    for (0..dynaflow.path_times.len) |point| {
        const wanted = [4]f32{ 1, 0, 0, 1 };
        for (wanted, numbers[4 * point ..][0..4]) |want, number| {
            try expectApproxEqAbs(want, number, 1.0e-6);
        }
    }
    try expectEqualSlices(f32, &.{ 1, 1, 0, 0, 0 }, numbers[12..]);
    dynaflow.orderInto(.{ .style = .rise }, frame, &numbers);
    try expectEqualSlices(f32, &(@as([13]f32, @splat(0)) ++ [4]f32{ 0, 0, 1, 0 }), &numbers);
    // A TAKE's STYLES, a tenth of a second a frame: up, a crouch, up, down for 2 s with its lowest at the sixth frame
    // down, up again, and down to its end.
    const heads = [_]f32{ 1.5, 1.5, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.9, 0.4, 0.2, 0.2, 0.2, 0.1 } ++
        [_]f32{ 0.3, 0.4, 0.6, 0.8, 1.0, 1.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.3 };
    var styles: [heads.len]dynaflow.Style = undefined;
    dynaflow.floorStylesInto(.{ .rise_lead_seconds = 0.3, .fall_lead_seconds = 0.2 }, &heads, 0.1, &styles);
    // The crouch is travel; the floor from two frames before the first down (the ninth frame); the rise from three
    // before the last low (the fourteenth), to standing (the twenty-first); the last fall the floor's.
    for (styles, 0..) |style, index| {
        const wanted: dynaflow.Style = if (index < 7 or (index >= 21 and index < 25))
            .travel
        else if (index >= 11 and index < 21)
            .rise
        else
            .floor;
        try expectEqual(wanted, style);
    }
    // A STICK's PATH from rest: 2 m/s asked along +x, taken up over a quarter of a second - a second on, 2 (1 - 0.25
    // (1 - e^-4)) m; facing +y at first, turned toward +x. Held a second, the path is the velocity's whole.
    var stick: dynaflow.Steering = .{};
    const asked: Vec = vec(2, 0, 0);
    const third_of_a_decision: f32 = 1.0 / 30.0;
    const led: dynaflow.Path = stick.path(vec(5, 5, 0.9), quarter_turn, asked, third_of_a_decision);
    try expectApproxEqAbs(@as(f32, 5 + 2 * (1 - 0.25 * (1 - 0.0183156))), led[2].place[0], 1.0e-4);
    try expectApproxEqAbs(@as(f32, 5), led[2].place[1], 1.0e-5);
    try expect(led[0].heading_rad < quarter_turn and led[2].heading_rad < 0.1 and led[2].heading_rad > 0);
    stick.advance(asked, 3);
    const held: dynaflow.Path = stick.path(vec(0, 0, 0), 0, asked, third_of_a_decision);
    try expectApproxEqAbs(@as(f32, 2), held[2].place[0], 1.0e-4);
    // Nobody asking: he stays, facing where he faced.
    const at_rest: dynaflow.Steering = .{};
    const stayed: dynaflow.Path = at_rest.path(vec(1, 1, 0), 2.5, splat(0), third_of_a_decision);
    try expectApproxEqAbs(@as(f32, 1), stayed[2].place[0], 1.0e-6);
    try expectApproxEqAbs(@as(f32, 2.5), stayed[2].heading_rad, 1.0e-6);
}

test "robot_dynaflow_learner: the order in training - the reference's own future, and a reference pushed too (4.11)" {
    // Two characters commanded by pose on the dance, its clip labelled a dance, a window that gives no site and the
    // whole order. THE REFERENCE's ROOT ALONE (`Fleet.referenceRootAt`) is its body's in `referenceOfClock`, placed.
    // THE ROWS: each character's first chunk reads its order - the path its reference's root takes, worked here from
    // the whole body's forward kinematics, the dance's bit - and nothing of any site. THE REFERENCE TAKES ITS
    // CHARACTER's PUSH (`Fleet.slideWithPush`): by hand.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const m: *const rbt.Model = fleet.m;
    const clip: *const dance.Clip = fleet.clips[0];
    fleet.placements[1] = .{ .turn_z = @sin(0.35), .turn_w = @cos(0.35), .offset_x = 0.4, .offset_y = -0.2 };
    var scratch: track.ReferenceScratch = try .init(arena, m);
    const labels: []dynaflow.Style = try arena.alloc(dynaflow.Style, clip.frame_count);
    @memset(labels, .dance);
    const book: dynaflow.OrderBook = .{ .clips = &.{clip}, .styles = &.{labels} };
    // What each first chunk must read, before the round moves anyone.
    var wanted: [2][dynaflow.order_width]f32 = undefined;
    for (&wanted, 0..) |*order_numbers, character| {
        const data: *const rbt.Data = &fleet.data[character];
        const root: rbt.Pose = .{
            .pos = data.body_positions[fleet.root],
            .rot = data.body_orientations[fleet.root],
        };
        // An order's fleet reads a heading as it always did: the facing flattened, to the bit.
        try expectEqual(track.rootHeadingRad(root.rot, fleet.root_facing), fleet.headingRad(root.rot));
        const frame: rbt.Pose = dynaflow.headingFrame(fleet, root);
        var path: dynaflow.Path = undefined;
        for (&path, dynaflow.path_times) |*point, decisions_ahead| {
            const clock: rbt.ReferenceClock = fleet.clockAhead(character, 2 * decisions_ahead);
            fleet.referenceOfClock(clip, clock, &scratch);
            const body: rbt.Pose = dynaflow.bodyPose(scratch.state, fleet.root);
            const alone: rbt.Pose = fleet.referenceRootAt(0, clock);
            inline for (0..3) |axis| {
                try expectApproxEqAbs(body.pos[axis], alone.pos[axis], 1.0e-5);
            }
            try expectApproxEqAbs(@as(f32, 1), @abs(dot4(body.rot, alone.rot)), 1.0e-5);
            const heading_rad: f32 = track.rootHeadingRad(body.rot, fleet.root_facing);
            point.* = .{ .place = vec(body.pos[0], body.pos[1], 0), .heading_rad = heading_rad };
        }
        dynaflow.orderInto(.{ .style = .dance, .path = path }, frame, order_numbers);
    }
    var options: learner.Options = DanceLearning.options;
    options.order_book = book;
    options.draws = .{
        .mask_draw = .{ .none_given = 1 },
        .order_draw = .{ .enabled = true, .style = 1, .path = 1 },
    };
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    _ = try own.learnRound();
    const input_width: usize = own.layout.inputWidth();
    const condition_at: usize = own.layout.conditionAt();
    const sites_width: usize = dynaflow.conditionWidth(options.times_ahead);
    try expectEqual(sites_width + dynaflow.order_width, own.layout.condition_width);
    for (0..2) |chunk| {
        const character: usize = own.chunk_characters[chunk];
        const condition: []const f32 = own.rows[chunk * input_width + condition_at ..][0..own.layout.condition_width];
        for (condition[0..sites_width]) |number| {
            try expectEqual(@as(f32, 0), number);
        }
        for (wanted[character], condition[sites_width..]) |want, number| {
            try expectApproxEqAbs(want, number, 1.0e-4);
        }
        // The path is the dance's, not nothing: some point of it is off the character.
        try expect(@abs(condition[sites_width + 8]) + @abs(condition[sites_width + 9]) > 1.0e-3);
    }
    // THE REFERENCE TAKES THE PUSH TOO, over a third of a second: nothing before any push; at once, half a tenth of a
    // second ahead, 2 m/s x (1/3 s) x (1 - e^-0.15) along the push; after a second and a half all of it, 2/3 m but for
    // a hundredth; then no more. Its heading and its clock its own.
    const third: f32 = 1.0 / 3.0;
    try expect(!fleet.slideWithPush(0, third, 0.05));
    fleet.push(0, 2, 0.5 * pi);
    const clock_before: rbt.ReferenceClock = fleet.clockOf(0);
    const root_before: rbt.Pose = fleet.referenceRootAt(0, clock_before);
    try expect(fleet.slideWithPush(0, third, 0.05));
    const root_soon: rbt.Pose = fleet.referenceRootAt(0, fleet.clockOf(0));
    try expectApproxEqAbs(root_before.pos[1] + 2 * third * (1 - 0.8607080), root_soon.pos[1], 1.0e-4);
    try expectApproxEqAbs(root_before.pos[0], root_soon.pos[0], 1.0e-4);
    fleet.decisions_since_push[0] = 45;
    try expect(fleet.slideWithPush(0, third, 0.05));
    const root_after: rbt.Pose = fleet.referenceRootAt(0, fleet.clockOf(0));
    try expectApproxEqAbs(root_before.pos[1] + 2 * third * (1 - 0.0095617), root_after.pos[1], 1.0e-4);
    try expectEqual(root_before.pos[2], root_after.pos[2]);
    try expectApproxEqAbs(@as(f32, 1), @abs(dot4(root_before.rot, root_after.rot)), 1.0e-6);
    try expectEqual(clock_before.head, fleet.clockOf(0).head);
    fleet.decisions_since_push[0] = 60;
    try expect(fleet.slideWithPush(0, third, 0.05));
    try expect(!fleet.slideWithPush(0, third, 0.05));
}

test "robot_dynaflow_learner: the policy's rate falls over the training's hours, and the regression takes it" {
    // THE SHARE LEFT, from 1 to a fifth between the hours 2 and 10: whole before, halfway at 6, a fifth from 10 on; and
    // as the cosine has it at 4, 0.2 + 0.8 (1 + cos(pi/4)) / 2. With no hours given, whole always.
    const fall: learner.RateFall = .{ .from_hours = 2, .to_hours = 10, .to_share = 0.2 };
    const hours = [_]f32{ 0, 2, 4, 6, 10, 50 };
    const wanted_shares = [_]f32{ 1, 1, 0.8828427, 0.6, 0.2, 0.2 };
    for (hours, wanted_shares) |at, wanted| {
        try expectApproxEqAbs(wanted, fall.at(at), 1.0e-6);
        try expectEqual(1, (learner.RateFall{}).at(at));
    }
    // A LEARNER ON THE DANCE, its rate 1e-3: its network's own, the one its steps are taken at, once the round is over.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    var learning: DanceLearning = (try DanceLearning.init(arena_state.allocator(), .tracker, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var options: learner.Options = DanceLearning.options;
    options.policy.rate = 1.0e-3;
    options.rate_fall = fall;
    const Learner: type = learner.Learner(zn_mlp);
    const own: *Learner = try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    for (hours, wanted_shares) |at, wanted| {
        learning.fleet.training_hours = at;
        _ = try own.learnRound();
        try expectApproxEqAbs(1.0e-3 * wanted, own.policy.network.spec.rate, 1.0e-9);
    }
}

test "robot_dynaflow_learner: the round's last chunks are played, and left out of its lesson (v10's D31)" {
    // The same round of three chunks of two characters: every chunk taught, the last left out, the last two. Six
    // chunks are played each time and aimed at the same targets, to the bit: what the last ones caused is still
    // answered for by those before. The lesson draws from the six, from the four begun before the seventh decision,
    // from the two begun with the round.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var targets: [3][]f32 = undefined;
    for ([_]u32{ 6, 4, 2 }, [_]u32{ 9, 6, 3 }, 0..) |taught_count, taught_before, untaught_chunks| {
        var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
        defer learning.deinit();
        var options: learner.Options = DanceLearning.options;
        options.window_chunks = 3;
        options.untaught_chunks = _u32(untaught_chunks);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        const own: *learner.Learner(zn_mlp) =
            try .init(testing_allocator, &pipe, learning.fleet, learning.rule, learning.sites, options);
        defer own.deinit();
        const measures: learner.RoundMeasures = try own.learnRound();
        try expectEqual(@as(u32, 6), measures.chunks);
        try expectEqual(taught_count, own.draw_count);
        for (own.draw_order[0..own.draw_count]) |chunk| {
            try expect(own.chunk_firsts[chunk] < taught_before);
        }
        targets[untaught_chunks] = try arena.dupe(f32, own.window.targets);
    }
    try expect(eql(u8, sliceAsBytes(targets[0]), sliceAsBytes(targets[1])));
    try expect(eql(u8, sliceAsBytes(targets[0]), sliceAsBytes(targets[2])));
}

test "robot_dynaflow_learner: a rehearsed chunk is a player's - his sampler's row, his order, on two threads (4.11)" {
    // THE DRAW: of 4,000 characters at a share of 0.4, half of it in one step, 60% do not rehearse, a fifth play in
    // one step and a fifth in five. THE ORDER A PLAYER GIVES: a path with travel alone.
    const drawn_rule: learner.Rehearsal = .{ .share = 0.4, .one_step_share = 0.5, .steps = 5 };
    const drawn_rng: zn.Rng = .init(411);
    var drawn_counts: [6]u32 = @splat(0);
    for (0..4000) |character| {
        drawn_counts[drawn_rule.stepsOf(drawn_rng, 7, @intCast(character))] += 1;
    }
    try expectApproxEqAbs(@as(f32, 0.6), _f32(drawn_counts[0]) / 4000, 0.03);
    try expectApproxEqAbs(@as(f32, 0.2), _f32(drawn_counts[1]) / 4000, 0.03);
    try expectApproxEqAbs(@as(f32, 0.2), _f32(drawn_counts[5]) / 4000, 0.03);
    // A quarter of them following: as many rehearse, and a tenth follow, in one step each; of the others, half.
    var with_followers: learner.Rehearsal = drawn_rule;
    with_followers.following_share = 0.25;
    var followers: u32 = 0;
    var alone_in_one: u32 = 0;
    for (0..4000) |index| {
        const character: u32 = @intCast(index);
        const steps: u32 = with_followers.stepsOf(drawn_rng, 7, character);
        const rehearses: bool = steps > 0;
        try expectEqual(drawn_rule.stepsOf(drawn_rng, 7, character) > 0, rehearses);
        const follows: bool = rehearses and with_followers.isFollowing(drawn_rng, 7, character);
        try expect(!follows or steps == 1);
        followers += @intFromBool(follows);
        alone_in_one += @intFromBool(steps == 1 and !follows);
    }
    try expectApproxEqAbs(@as(f32, 0.1), _f32(followers) / 4000, 0.02);
    try expectApproxEqAbs(@as(f32, 0.15), _f32(alone_in_one) / 4000, 0.02);
    const somewhere: dynaflow.Path = @splat(.{ .place = vec(1, 2, 0), .heading_rad = 0.5 });
    const danced: dynaflow.Order = .{ .style = .dance, .path = somewhere };
    const travelled: dynaflow.Order = .{ .style = .travel, .path = somewhere };
    try expect(danced.asPlayed().path == null and danced.asPlayed().style == .dance);
    try expect(travelled.asPlayed().path != null and travelled.asPlayed().style == .travel);
    // THE CHUNKS: two characters commanded by pose on the dance, its frames from 200 on labelled travel, on two
    // threads, every one of them rehearsing - in three steps; with another learner, in one; with a third all of them
    // following, in one; and with a fourth, in three. A fifth's rehearse nothing but saving themselves, in three steps,
    // told every site and the whole order, any distance at all being one to do it at.
    // After a round, so that the acting weights are no longer the slow average's, each
    // character's next chunk is made apart as the judge's actor makes a player's: a sampler of the test's own from the
    // window's noise - a quarter of it in one step - no site given, or every site where he follows, the order a player
    // would give. The round's row, choices and flow time are those, to the bit.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initThreaded(arena, .pose, 600, 2)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    var threaded: Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    fleet.physics_io = threaded.io();
    const clip: *const dance.Clip = fleet.clips[0];
    const labels: []dynaflow.Style = try arena.alloc(dynaflow.Style, clip.frame_count);
    for (labels, 0..) |*label, frame| {
        label.* = if (frame < 200) .dance else .travel;
    }
    var options: learner.Options = DanceLearning.options;
    options.order_book = .{ .clips = &.{clip}, .styles = &.{labels} };
    options.draws.order_draw = .{ .enabled = true, .style = 0, .path = 0 };
    const Learner: type = learner.Learner(zn_mlp);
    var ordered_to: std.EnumArray(dynaflow.Style, u32) = .initFill(0);
    const site_masks: []dynaflow.SiteMask = try arena.alloc(dynaflow.SiteMask, options.times_ahead.len);
    @memset(site_masks, dynaflow.every_site);
    const Case = struct { one_step_share: f32, following_share: f32, steps: u32, is_saving: bool = false };
    const cases = [_]Case{
        .{ .one_step_share = 0, .following_share = 0, .steps = 3 },
        .{ .one_step_share = 1, .following_share = 0, .steps = 1 },
        .{ .one_step_share = 0, .following_share = 1, .steps = 1 },
        .{ .one_step_share = 0, .following_share = 1, .steps = 3 },
        .{ .one_step_share = 0, .following_share = 1, .steps = 3, .is_saving = true },
    };
    for (cases) |case| {
        options.rehearsal = .{
            .share = if (case.is_saving) 0 else 1,
            .one_step_share = case.one_step_share,
            .steps = 3,
            .one_step_noise = 0.25,
            .following_share = case.following_share,
            .following_steps = case.steps,
            .saving_steps = if (case.is_saving) case.steps else 0,
        };
        if (case.is_saving) {
            fleet.options.measures_quality = true;
            options.draws.time_per_chunk = true;
            options.draws.saves_himself_apart_metres = 1.0e-6;
            options.draws.mask_draw = .{ .none_given = 0, .every_given = 1 };
            options.draws.order_draw = .{ .enabled = true, .style = 1, .path = 1 };
            // One of them among the frames he dances in, the other among those he travels in.
            fleet.startAt(0, 0, 120);
            fleet.startAt(1, 0, 300);
        }
        const steps: u32 = case.steps;
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
        defer own.deinit();
        _ = try own.learnRound();
        const layout: dynaflow.ChunkLayout = own.layout;
        const sites_width: usize = dynaflow.conditionWidth(options.times_ahead);
        const player: learner.SamplerSettings = .{
            .start_time = 0,
            .steps = steps,
            .shares = .{ .offsets = options.filter, .stiffnesses = options.stiffness_filter },
        };
        var sampler: learner.ChunkSampler = try .init(arena, fleet, learning.rule, layout, player);
        const noise: []f32 = try arena.alloc(f32, layout.chunkWidth());
        const condition: []f32 = try arena.alloc(f32, layout.condition_width);
        const wanted_rows: []f32 = try arena.alloc(f32, 2 * layout.inputWidth());
        const wanted_choices: []f32 = try arena.alloc(f32, 2 * layout.outputWidth());
        const window_rng: zn.Rng = own.rng.split(0);
        for (0..2) |character| {
            try expect(!case.is_saving or fleet.poseApart(character) > options.draws.saves_himself_apart_metres);
            dynaflow.WindowDraw.noiseInto(window_rng, own.window_number, @intCast(character), 0, noise);
            for (noise) |*number| {
                number.* *= if (steps == 1) 0.25 else 1;
            }
            const style: dynaflow.Style = labels[@min(fleet.frame[character], labels.len - 1)];
            ordered_to.getPtr(style).* += 1;
            const order: dynaflow.Order = switch (style) {
                .travel => .{ .style = .travel, .path = dynaflow.referencePath(fleet, character, learning.rule) },
                else => .{ .style = style },
            };
            const data: *const rbt.Data = &fleet.data[character];
            const root: rbt.Pose = .{
                .pos = data.body_positions[fleet.root],
                .rot = data.body_orientations[fleet.root],
            };
            @memset(condition, 0);
            if (case.following_share > 0) {
                dynaflow.conditionInto(
                    fleet,
                    character,
                    learning.rule,
                    learning.sites,
                    sampler.scratch,
                    options.times_ahead,
                    site_masks,
                    condition[0..sites_width],
                );
            }
            dynaflow.orderInto(order, dynaflow.headingFrame(fleet, root), condition[sites_width..]);
            const given: []const f32 = own.given[character * layout.action_width ..][0..layout.action_width];
            const choices: []f32 = wanted_choices[character * layout.outputWidth() ..][0..layout.outputWidth()];
            const weights: []const f32 = own.policy.mirror;
            try sampler.chunkFor(fleet, &own.policy.host, weights, character, noise, condition, given, choices);
            try expectEqual(steps - 1, sampler.look_aheads);
            @memcpy(wanted_rows[character * layout.inputWidth() ..][0..layout.inputWidth()], sampler.row);
        }
        const measures: learner.RoundMeasures = try own.learnRound();
        // Whole windows are rehearsed, or his saving himself alone.
        try expectEqual(if (case.is_saving) 0 else measures.chunks, measures.rehearsed_chunks);
        try expect(measures.saving_chunks >= @as(u32, if (case.is_saving) 2 else 0));
        try expectEqual(0, measures.failed_rehearsals);
        for (0..2) |chunk| {
            const character: usize = own.chunk_characters[chunk];
            try expectEqual(_f32(steps - 1) / _f32(steps), own.chunk_times[chunk]);
            const row: []const f32 = own.rows[chunk * layout.inputWidth() ..][0..layout.inputWidth()];
            const wanted_row: []const f32 = wanted_rows[character * layout.inputWidth() ..][0..layout.inputWidth()];
            try expectEqualSlices(f32, wanted_row, row);
            const choices: []const f32 = own.outputs[chunk * layout.outputWidth() ..][0..layout.outputWidth()];
            const wanted: []const f32 = wanted_choices[character * layout.outputWidth() ..][0..layout.outputWidth()];
            try expectEqualSlices(f32, wanted, choices);
        }
    }
    try expect(ordered_to.get(.dance) > 0 and ordered_to.get(.travel) > 0);
}

test "robot_dynaflow_trainer: a body fallen in physics rises by the clip's get-up nearest its pose (4.11)" {
    // The dance's clip, 60 of its frames labelled a rise, and one "fall" that lies exactly as frame 241 of them does:
    // the nearest rise is that frame. An episode begun on it: the joints the fall's, the reference that frame, its root
    // over the character's, and the filter holding the pose it lies in.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const clip: *const dance.Clip = fleet.clips[0];
    const labels: []dynaflow.Style = try arena.alloc(dynaflow.Style, clip.frame_count);
    @memset(labels, .dance);
    @memset(labels[210..270], .rise);
    const book: dynaflow.OrderBook = .{ .clips = &.{clip}, .styles = &.{labels} };
    const lying_frame: usize = 241;
    var starts = [_]usize{lying_frame};
    const falls: dynaflow_trainer.LimpFalls = .{ .clip = clip.*, .starts = &starts, .highest_head = 1.5 };
    const poses: []track.FallenPose = (try dynaflow_trainer.fallenPoses(arena, fleet, falls, book)).?;
    try expectEqual(@as(usize, 1), poses.len);
    try expectEqual(lying_frame, poses[0].frame);
    // A metre off and turned, the fall the same body: the same rise.
    fleet.startOnFallenPose(1, poses[0]);
    const data: *const rbt.Data = &fleet.data[1];
    try expectEqualSlices(f32, poses[0].positions, data.joint_positions);
    try expectEqual(@as(u32, lying_frame), fleet.frame[1]);
    const reference_root: rbt.Pose = fleet.referenceRootAt(0, fleet.clockOf(1));
    try expectApproxEqAbs(data.body_positions[fleet.root][0], reference_root.pos[0], 1.0e-4);
    try expectApproxEqAbs(data.body_positions[fleet.root][1], reference_root.pos[1], 1.0e-4);
    // No clip that rises: no falls to begin on.
    @memset(labels, .dance);
    try expect(try dynaflow_trainer.fallenPoses(arena, fleet, falls, book) == null);
}

/// A ROTATION's TURN ABOUT THE VERTICAL (its twist), in radians, from its quaternion's own numbers.
fn turnAboutVerticalRad(rotation: Quat) f32 {
    return 2 * atan2Rad(rotation[2], rotation[3]);
}

/// HOW FAR THE CHARACTER IN `own` IS FROM THE ONE IN `other`, each seen from under its own root and turned as it is
/// (`turnAboutVerticalRad`) - the root mean square over the bodies of their places' distance and, a velocity counted
/// for 0.15 s, their velocities': `track.MatchingTable`'s distance, worked another way.
fn seenApart(own: track.State, other: track.State, root: usize) f32 {
    var squares: f32 = 0;
    for (1..own.positions.len) |body| {
        var places: [2]Vec = undefined;
        var velocities: [2]Vec = undefined;
        for ([_]track.State{ own, other }, &places, &velocities) |state, *place, *velocity| {
            const turn_rad: f32 = turnAboutVerticalRad(state.rotations[root]);
            const across: f32 = @sin(-turn_rad);
            const along: f32 = @cos(-turn_rad);
            const offset: Vec = state.positions[body] - state.positions[root];
            const moving: Vec = state.velocities[body];
            place.* = vec(
                along * offset[0] - across * offset[1],
                across * offset[0] + along * offset[1],
                state.positions[body][2],
            );
            velocity.* = vec(along * moving[0] - across * moving[1], across * moving[0] + along * moving[1], moving[2]);
        }
        const place_apart: Vec = places[0] - places[1];
        const velocity_apart: Vec = velocities[0] - velocities[1];
        squares += dot3(place_apart, place_apart) + 0.15 * 0.15 * dot3(velocity_apart, velocity_apart);
    }
    return @sqrt(squares / _f32(own.positions.len - 1));
}

test "robot_track: an episode carried on - the body another left, its clip's nearest moment placed on it (4.11)" {
    // THE TABLE (`track.MatchingTable`): the dance's frame 241, moved off and turned, is found again, at no distance.
    // THE FLEET (`track.CarryOn`): two characters whose episodes end after a few decisions, every start carried on -
    // and a twin given the same actions whose episodes go on, which still holds the bodies those left. Each new
    // episode begins on one of them, moving as it moved, its filters holding what they held; its reference stands under
    // its root, turned as it is, at the moment nearest it - every moment tried here, the distance worked another way
    // (`seenApart`). With nothing near enough, each start is an ordinary one.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const twin: *track.Fleet = learning.fleet;
    const m: *rbt.Model = &learning.task.imported.model;
    const clip: *const dance.Clip = twin.clips[0];
    var options: track.Fleet.Options = twin.options;
    options.max_steps = 4;
    options.carry_on = .{ .share = 1, .farthest = inf(f32), .tries = 1, .kept_bodies = 2 };
    const carrying: *track.Fleet = try .init(arena, m, twin.clips, options);
    defer carrying.deinit();
    options.carry_on.farthest = 1.0e-6;
    const strict: *track.Fleet = try .init(arena, m, twin.clips, options);
    defer strict.deinit();
    var data: rbt.Data = try .init(arena, m);
    var moment_state: track.State = try .init(arena, m.body_count);
    const seen_frame: u32 = 241;
    twin.referenceStateInto(clip, seen_frame, &data, &moment_state);
    const turn: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), 0.7);
    for (moment_state.positions, moment_state.rotations, moment_state.velocities) |*place, *rotation, *velocity| {
        place.* = zm.rotate(turn, place.*) + vec(1, -0.5, 0);
        rotation.* = qmul(turn, rotation.*);
        velocity.* = zm.rotate(turn, velocity.*);
    }
    const look: []Vec = try arena.alloc(Vec, track.MatchingTable.vectorsALook(m.body_count));
    track.MatchingTable.lookInto(moment_state, twin.root, look);
    const seen_again: track.MatchingTable.Moment = carrying.matching.nearest(0, look).?;
    try expectEqual(@as(usize, seen_frame), seen_again.frame);
    try expect(seen_again.distance < 1.0e-3);
    // The episodes run to their end, the twin's beside them.
    for ([_]*track.Fleet{ carrying, strict }) |fleet| {
        fleet.startAt(0, 0, 120);
        fleet.startAt(1, 0, 300);
    }
    const width: usize = twin.action_width;
    const actions: []f32 = try arena.alloc(f32, 2 * width);
    var prng: Random.DefaultPrng = .init(411);
    for (actions) |*action| {
        action.* = 0.4 * (prng.random().float(f32) - 0.5);
    }
    for (0..8) |_| {
        _ = twin.step(actions);
        _ = carrying.step(actions);
        _ = strict.step(actions);
        if (carrying.dones[0]) {
            break;
        }
    }
    try expect(carrying.dones[0] and carrying.dones[1] and strict.dones[0] and !twin.dones[0] and !twin.dones[1]);
    try expectEqual(@as(u64, 2), carrying.carried_starts);
    var body_state: track.State = try .init(arena, m.body_count);
    for (0..2) |character| {
        const body: *const rbt.Data = &carrying.data[character];
        const left: usize = for (0..2) |other| {
            if (eql(f32, twin.data[other].joint_positions, body.joint_positions)) {
                break other;
            }
        } else return error.TestUnexpectedResult;
        try expectEqualSlices(f32, twin.data[left].joint_velocities, body.joint_velocities);
        const applied: []const f32 = carrying.applied_actions[character * width ..][0..width];
        const previous: []const f32 = carrying.previous_actions[character * width ..][0..width];
        try expectEqualSlices(f32, twin.applied_actions[left * width ..][0..width], applied);
        try expectEqualSlices(f32, twin.previous_actions[left * width ..][0..width], previous);
        const reference_root: rbt.Pose = carrying.referenceRootAt(0, carrying.clockOf(character));
        try expectApproxEqAbs(body.body_positions[twin.root][0], reference_root.pos[0], 1.0e-4);
        try expectApproxEqAbs(body.body_positions[twin.root][1], reference_root.pos[1], 1.0e-4);
        const turned_apart_rad: f32 = turnAboutVerticalRad(body.body_orientations[twin.root]) -
            turnAboutVerticalRad(reference_root.rot);
        try expectApproxEqAbs(@as(f32, 0), zm.wrapAngleRad(turned_apart_rad), 1.0e-3);
        // Every moment tried.
        track.stateOf(m, body, &body_state);
        var least: f32 = inf(f32);
        var most: f32 = 0;
        var frame: u32 = 1;
        while (frame < clip.frame_count - 64) : (frame += 4) {
            twin.referenceStateInto(clip, frame, &data, &moment_state);
            const apart: f32 = seenApart(body_state, moment_state, twin.root);
            least = @min(least, apart);
            most = @max(most, apart);
        }
        twin.referenceStateInto(clip, carrying.frame[character], &data, &moment_state);
        const chosen: f32 = seenApart(body_state, moment_state, twin.root);
        try expectApproxEqAbs(least, chosen, 1.0e-4);
        try expect(most > least + 0.1);
    }
    _ = carrying.step(actions);
    // Nothing near enough: the two bodies kept, neither gone on with.
    try expectEqual(@as(u64, 0), strict.carried_starts);
    try expectEqual(@as(usize, 2), strict.bodies_left);
    for (0..2) |character| {
        for (0..2) |other| {
            try expect(!eql(f32, twin.data[other].joint_positions, strict.data[character].joint_positions));
        }
    }
}

test "robot_track: a fleet on slots - written again under its characters, who live on; its losses told (v10, 4.4)" {
    // TWO CHARACTERS, each on a slot: 24 frames of the dance, the first's from its frame 120, the second's from 300.
    // Five decisions of two frames take the clocks from the present, frame 1, to frame 11. The slots are written again
    // ten frames later in the dance, and turned over: each clock is back on frame 1, each body where it was, still in
    // its episode - and the reference it follows the one it followed, its root read from the frames just written.
    // THE SECOND THROWN a metre aside loses its reference at the next decision, at the slot's frame 3: that is told,
    // the body it leaves is kept, and it begins again on its slot's motion where that has got to, not at another
    // moment. THE FIRST PUT ON THAT BODY by its owner lies where it lay, moving as it moved, at the present.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const m: *rbt.Model = &learning.task.imported.model;
    const danced: *const dance.Clip = learning.fleet.clips[0];
    const width: usize = danced.nq;
    const slot_frames: usize = 24;
    const first_frames = [2]usize{ 120, 300 };
    var slots: [2]dance.Clip = undefined;
    for (&slots, first_frames) |*slot, first| {
        slot.* = .{
            .gpa = arena,
            .frame_count = slot_frames,
            .frame_time = danced.frame_time,
            .nq = width,
            .targets = try arena.dupe(f32, danced.targets[first * width ..][0 .. slot_frames * width]),
            .residual = try arena.alloc(f32, slot_frames),
            .residual_body = try arena.alloc(u32, slot_frames),
        };
    }
    var options: track.Fleet.Options = learning.fleet.options;
    options.slots = true;
    options.clip_assignment = .by_character;
    options.first_trained_clip = 1;
    options.task.termination_rule = .super_mimic_fall;
    options.task.drift_end = 0.5;
    options.task.termination.grace_steps = 0;
    const fleet: *track.Fleet = try .init(arena, m, &.{ danced, &slots[0], &slots[1] }, options);
    defer fleet.deinit();
    const present: u32 = track.Fleet.slot_present;
    try expectEqualSlices(usize, &.{ 1, 2 }, fleet.clip_of);
    try expectEqualSlices(u32, &.{ present, present }, fleet.frame);
    // Driven toward the pose they are to be in, so that they stay near it.
    const actions: []f32 = try arena.alloc(f32, 2 * fleet.action_width);
    @memset(actions, 0);
    for (0..5) |_| {
        _ = fleet.step(actions);
    }
    try expectEqualSlices(bool, &.{ false, false }, fleet.failures);
    try expectEqualSlices(u32, &.{ 11, 11 }, fleet.frame);
    var roots_before: [2]rbt.Pose = undefined;
    var bodies_before: [2][]f32 = undefined;
    for (&roots_before, &bodies_before, 0..) |*root, *body, character| {
        root.* = fleet.referenceRootAt(1 + character, fleet.clockOf(character));
        body.* = try arena.dupe(f32, fleet.data[character].joint_positions);
    }
    for (&slots, first_frames) |*slot, first| {
        @memcpy(slot.targets, danced.targets[(first + 10) * width ..][0 .. slot_frames * width]);
    }
    fleet.turnSlotsOver();
    try expectEqualSlices(u32, &.{ present, present }, fleet.frame);
    try expectEqualSlices(u32, &.{ 5, 5 }, fleet.steps);
    for (roots_before, bodies_before, 0..) |root_before, body_before, character| {
        const root: rbt.Pose = fleet.referenceRootAt(1 + character, fleet.clockOf(character));
        try expect(std.meta.eql(root_before, root));
        try expectEqualSlices(f32, body_before, fleet.data[character].joint_positions);
    }
    // The second lost.
    try expectEqual(@as(usize, 0), fleet.slotLosses().len);
    fleet.data[1].joint_positions[0] += 1;
    rbt.forward(m, &fleet.data[1]);
    _ = fleet.step(actions);
    try expectEqualSlices(bool, &.{ false, true }, fleet.failures);
    const losses: []const track.SlotLoss = fleet.slotLosses();
    try expectEqual(@as(usize, 1), losses.len);
    try expect(std.meta.eql(track.SlotLoss{ .character = 1, .frame = present + 2 }, losses[0]));
    try expectEqualSlices(u32, &.{ present + 2, present + 2 }, fleet.frame);
    try expectEqualSlices(u32, &.{ 6, 0 }, fleet.steps);
    // Its body begun again on its slot's frame, but for the lift that rests it on the floor.
    const begun: []const f32 = fleet.data[1].joint_positions;
    const its_frame: []const f32 = slots[1].pose(present + 2);
    for (begun, its_frame, 0..) |own, wanted, coordinate| {
        const is_height: bool = coordinate == 2;
        const tolerance: f32 = if (is_height) 0.05 else 1.0e-5;
        try expectApproxEqAbs(wanted, own, tolerance);
    }
    // The body it left, thrown aside; and the first put on it.
    try expectEqual(@as(usize, 1), fleet.leftBodyCount());
    const left: track.BodyState = fleet.leftBody(0);
    try expect(left.positions[0] > its_frame[0] + 0.8);
    fleet.startOnSlotBody(0, left.positions, left.velocities);
    try expectEqualSlices(f32, left.positions, fleet.data[0].joint_positions);
    try expectEqualSlices(f32, left.velocities, fleet.data[0].joint_velocities);
    try expectEqualSlices(u32, &.{ present, present + 2 }, fleet.frame);
    try expectEqualSlices(rbt.StartKind, &.{ .fallen, .ordinary }, fleet.start_kinds);
    try expectEqual(@as(u64, 1), fleet.fallen_starts);
    // The losses are forgotten with the next turn.
    fleet.turnSlotsOver();
    try expectEqual(@as(usize, 0), fleet.slotLosses().len);
}

test "robot_track: the pushes' brake counts falls alone - a character lost on its feet says nothing (4.11)" {
    // Four characters set on their clip, then moved by hand: one a metre aside, upright - past the half metre off its
    // reference an episode ends at; one 0.4 m up - past SuperMimic's fall, which reads how far the hips are from the
    // reference's height, either way (put down instead, the floor throws it back up within the decision); one left
    // where it is, its watched push at its last decision - kept; one left where it is, no push watched. One decision.
    // The brake as its rule has it counts three pushes, one come back from; counting falls alone, two - the one aside
    // says nothing.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const m: *rbt.Model = &learning.task.imported.model;
    var options: track.Fleet.Options = learning.fleet.options;
    options.envs = 4;
    options.task.termination_rule = .super_mimic_fall;
    options.task.drift_end = 0.5;
    options.task.termination.grace_steps = 0;
    const actions: []f32 = try arena.alloc(f32, 4 * learning.fleet.action_width);
    @memset(actions, 0);
    for ([_]bool{ false, true }) |counts_falls| {
        options.brake_counts_falls = counts_falls;
        const fleet: *track.Fleet = try .init(arena, m, learning.fleet.clips, options);
        defer fleet.deinit();
        for (0..4) |character| {
            fleet.startAt(character, 0, 120);
        }
        fleet.data[0].joint_positions[0] += 1;
        fleet.data[1].joint_positions[2] += 0.4;
        for (fleet.data[0..2]) |*body| {
            rbt.forward(m, body);
        }
        @memcpy(fleet.watched_push_left, &[_]u32{ 5, 5, 1, 0 });
        _ = fleet.step(actions);
        try expectEqualSlices(bool, &.{ true, true, false, false }, fleet.failures);
        try expectEqualSlices(bool, &.{ false, true, false, false }, fleet.fallen);
        const settled: u64 = if (counts_falls) 2 else 3;
        try expectEqual(settled, fleet.watched_pushes_settled);
        try expectEqual(@as(u64, 1), fleet.watched_pushes_came_back);
    }
}

test "robot_lab: a character that obeys - sent, dancing, down - is ordered so, whatever state he is in (4.11)" {
    // A policy that reads orders, a round trained, written as a player and shown obeying (`lab.ChunkShow.Episodes.
    // ordered`): sent along +x, his order is to travel and its path leads there; nobody sending him, the box ticked, to
    // dance; knocked down, to rise, whoever sends him - and nothing ends his episode. Two orders, two chunks: the
    // actor reads them.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse return error.SkipZigTest;
    defer learning.deinit();
    const recipe: dynaflow_trainer.Recipe = .{
        .enabled = true,
        .command = .pose,
        .draws = .{ .order_draw = .{ .enabled = true } },
    };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    const model: *rbt.Model = &learning.task.imported.model;
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var run: Run = (try Run.init(
        testing_allocator,
        &pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        recipe,
        small_shared,
    )) orelse return error.TestUnexpectedResult;
    defer run.deinit();
    _ = try run.learnRound();
    const bytes: []u8 = try run.encodePlayer(testing_allocator);
    defer testing_allocator.free(bytes);
    var player: dynaflow_trainer.Player = try .read(testing_allocator, bytes);
    defer player.deinit(testing_allocator);
    try expect(player.readsOrders() and !player.readsInput());
    // An order's file says nothing of an input, and its play block is the first version's: the file it was before
    // there was one.
    try expect(!try kit_mlp.NetworkFile.hasBlock(bytes, "dynaflow_input"));
    var play_shape: [2]u32 = undefined;
    try kit_mlp.NetworkFile.readShape(bytes, "dynaflow_play", &play_shape);
    try expectEqual([2]u32{ 1, 4 }, play_shape);
    const base: track.Fleet.Options = .{
        .envs = 1,
        .task = robot_geno.tracking_task,
        .body_names = learning.fleet.options.body_names,
    };
    const clip: *const dance.Clip = learning.fleet.clips[0];
    var show: lab.ChunkShow =
        try .start(arena, model, clip, 120, &player, base, player.trackingSettings(), .ordered);
    defer show.end();
    show.wish = .{ .input = .{ .velocity = vec(1.2, 0, 0), .action = .dance } };
    show.decide();
    const sent: dynaflow.Order = show.orders[0];
    try expectEqual(dynaflow.Style.travel, sent.style.?);
    const root: usize = show.fleet.root;
    try expect(sent.path.?[2].place[0] > sent.path.?[0].place[0] + 0.3);
    const sent_chunk: []f32 = try arena.dupe(f32, show.chunk_actor.chunks);
    // His looks are his user's: G2's five by default, each but the last rolled; asked for one, none rolled.
    try expectEqual(dynaflow_trainer.generation_sampler_steps - 1, show.chunk_actor.sampler.look_aheads);
    var once: lab.ChunkShow =
        try .start(arena, model, clip, 120, &player, base, player.trackingSettings(), .ordered);
    defer once.end();
    once.wish = .{ .input = .{ .velocity = vec(1.2, 0, 0) }, .steps = 1 };
    once.decide();
    try expectEqual(@as(u32, 0), once.chunk_actor.sampler.look_aheads);
    show.wish = .{ .input = .{ .action = .dance } };
    show.decide();
    try expectEqual(dynaflow.Style.dance, show.orders[0].style.?);
    try expect(show.orders[0].path == null);
    // Two characters that stand alike, one sent and one dancing, draw unlike chunks.
    var dancing: lab.ChunkShow =
        try .start(arena, model, clip, 120, &player, base, player.trackingSettings(), .ordered);
    defer dancing.end();
    dancing.wish = .{ .input = .{ .action = .dance } };
    dancing.decide();
    try expect(!eql(u8, sliceAsBytes(sent_chunk), sliceAsBytes(dancing.chunk_actor.chunks)));
    // Knocked down: sent on in one look, he rises in his rise's own five.
    show.wish = .{ .input = .{ .velocity = vec(1.2, 0, 0) }, .steps = 1 };
    show.fleet.push(0, 6, 0.3);
    var decisions_to_fall: usize = 0;
    while (!show.is_rising and decisions_to_fall < 120) : (decisions_to_fall += 1) {
        show.decide();
    }
    try expect(show.is_rising);
    try expectEqual(dynaflow.Style.rise, show.orders[0].style.?);
    try expect(show.fleet.steps[0] > 1 and !show.fleet.dones[0]);
    try expect(show.fleet.data[0].body_positions[root][2] < show.obeying.?.up_height);
    try expectEqual(@as(u32, 0), show.chunk_actor.sampler.look_aheads);
    for (0..player.layout.decisions) |_| {
        show.decide();
    }
    try expect(show.is_rising);
    try expectEqual(dynaflow_trainer.generation_sampler_steps - 1, show.chunk_actor.sampler.look_aheads);
}

test "robot_dynaflow_trainer: a run's own policy file makes the player its player's file makes, no export between" {
    // A policy told an order and one told the input, as their runs begin; the judge's numbers, which the policy's file
    // does not hold, unlike every default. A player's file is no run's policy, nor the other way round.
    for ([_]dynaflow.AfterSites{ .order, .input }) |told| {
        var arena_state: ArenaAllocator = .init(testing_allocator);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, told)) orelse
            return error.SkipZigTest;
        defer learning.deinit();
        const clip: *const dance.Clip = learning.fleet.clips[0];
        const inputs: []CharacterInput = try dynaflow.inputsOfClip(arena, learning.fleet, clip, .dance);
        var shared: dynaflow_trainer.Shared = small_shared;
        shared.input_book = .{ .clips = &.{clip}, .inputs = &.{inputs} };
        shared.seed = 7;
        const recipe: dynaflow_trainer.Recipe = .{
            .enabled = true,
            .command = .pose,
            .judge_start_time = 0.75,
            .judge_steps = 3,
            .judge_replan = true,
            .judge_noise_share = 0.6,
            .play_steps = 1,
            .rehearsal = .{ .share = 0.4, .one_step_share = 0.5, .one_step_noise = 0.3 },
            .draws = .{
                .order_draw = .{ .enabled = told == .order },
                .input_draw = .{ .enabled = told == .input },
            },
        };
        const Run: type = dynaflow_trainer.Run(zn_mlp);
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        var run: Run = (try Run.init(
            testing_allocator,
            &pipe,
            &learning.task.imported.model,
            learning.fleet,
            learning.rule.normalizer,
            robot_geno.tracking_task,
            recipe,
            shared,
        )) orelse return error.TestUnexpectedResult;
        defer run.deinit();
        const player_bytes: []u8 = try run.encodePlayer(testing_allocator);
        defer testing_allocator.free(player_bytes);
        const policy_bytes: []u8 = try run.encodePolicy(testing_allocator, 1.5);
        defer testing_allocator.free(policy_bytes);
        var exported: dynaflow_trainer.Player = try .read(testing_allocator, player_bytes);
        defer exported.deinit(testing_allocator);
        const limb_stiffness: bool = learning.fleet.options.limb_stiffness;
        var own: dynaflow_trainer.Player =
            try .readPolicy(testing_allocator, policy_bytes, recipe, limb_stiffness);
        defer own.deinit(testing_allocator);
        try expectEqual(told, own.told);
        try expectEqual(@as(f32, 0.75), own.tracking_start_time);
        try expectEqual(@as(u32, 3), own.tracking_steps);
        try expect(own.replans and own.limb_stiffness == limb_stiffness);
        // All else from the file itself; only the forward's scratch is each one's own.
        try expectEqual(exported.forward.widths, own.forward.widths);
        inline for (.{
            "weights",
            "rule",
            "layout",
            "command",
            "shares",
            "action_scale",
            "times_ahead",
            "told",
            "boxes",
            "tracking_start_time",
            "tracking_steps",
            "replans",
            "limb_stiffness",
        }) |name| {
            try expectEqualDeep(@field(exported, name), @field(own, name));
        }
        // Judged from its file as its run judges it, by the course, which itself tells each character what he is
        // asked: on the same fleets, and playing the same way, each number that no file holds among them.
        const base: track.Fleet.Options = .{
            .task = robot_geno.tracking_task,
            .body_names = learning.fleet.options.body_names,
        };
        const judged: robot_course.Judged = try .ofPlayer(run.model, &own, recipe, 7, base);
        for (run.judge_options.rotation_boxes.?, judged.options.rotation_boxes.?) |trained_box, read_box| {
            const trained: rbt.RotationBox = trained_box orelse {
                try expect(read_box == null);
                continue;
            };
            // A corner's fourth number is no part of it, and in no file.
            const read: rbt.RotationBox = read_box.?;
            try expectEqual(trained.center, read.center);
            inline for (0..3) |axis| {
                try expectEqual(trained.low[axis], read.low[axis]);
                try expectEqual(trained.high[axis], read.high[axis]);
            }
        }
        var fleets: track.Fleet.Options = judged.options;
        fleets.rotation_boxes = run.judge_options.rotation_boxes;
        try expectEqualDeep(run.judge_options, fleets);
        var followed: learner.ActorSettings = dynaflow_trainer.actorSettings(recipe, run.chunk_learner.options);
        var alone: learner.ActorSettings = run.playedSettings(recipe.play_steps);
        for ([_]*learner.ActorSettings{ &followed, &alone }) |settings| {
            settings.inputs = .none;
            settings.orders = .none;
        }
        try expectEqualDeep(followed, judged.following);
        try expectEqualDeep(alone, judged.alone);
        try expectEqual(@as(f32, 0.6), judged.following.noise_share);
        try expectEqual(@as(f32, 0.3), judged.alone.noise_share);
        alone.site_mask = dynaflow.every_site;
        try expectEqualDeep(alone, judged.from_noise);
        // Handed most of its motion by its recipe's draws, it is said to be only where it reads the input: one told an
        // order tracks behind a leader anyway.
        var handed_recipe: dynaflow_trainer.Recipe = recipe;
        handed_recipe.draws.time_draw = .{ .tracking_share = .{ .share = 0.8 } };
        handed_recipe.draws.mask_draw = .{ .none_given = 0.1, .every_given = 0.8 };
        var handed: dynaflow_trainer.Player =
            try .readPolicy(testing_allocator, policy_bytes, handed_recipe, limb_stiffness);
        defer handed.deinit(testing_allocator);
        try expectEqual(told == .input, handed.is_handed_its_motion);
        // The other stiffness, where the run's fleet had none: only the recipe's side knows.
        var stiffened: dynaflow_trainer.Player =
            try .readPolicy(testing_allocator, policy_bytes, recipe, !limb_stiffness);
        defer stiffened.deinit(testing_allocator);
        try expect(stiffened.limb_stiffness == !limb_stiffness);
        try expectError(error.BlockMissing, dynaflow_trainer.Player.read(testing_allocator, policy_bytes));
        // A player's file whose play block has the other version's number, the first of its shape, is refused.
        const play_block: []const u8 = dynaflow_trainer.Player.play_block;
        const block_place: usize = indexOf(u8, player_bytes, play_block) orelse return error.TestUnexpectedResult;
        const version_place: usize = block_place + play_block.len + @sizeOf(u32);
        const version: u32 = if (told == .input) 2 else 1;
        try expectEqual(version, readInt(u32, player_bytes[version_place..][0..4], .little));
        writeInt(u32, player_bytes[version_place..][0..4], 3 - version, .little);
        try expectError(error.PlayerRefused, dynaflow_trainer.Player.read(testing_allocator, player_bytes));
    }
}

test "robot_dynaflow_trainer: the page's shove probe - the night's control shoved while it tracks, and its get-ups" {
    // REPORTED, NOT ASSERTED (a measurement, `-Dtest-report`; Simon, Dec 21: "get up smoothly and reliably after
    // getting shoved on the ground, and have him stumble realistically and keep standing when pushed just a bit"):
    // the page's own show (`lab.ChunkShow`, its episodes `rises`) on the night's control as the page plays it (its
    // player in the asset table, Geno built as the page builds him) - Geno tracking the dance, 5 s settled, then
    // shoved at 1, 2, 4 and 6 m/s (and not at all, first) in eight directions, each from a start of its own, watched
    // 25 s: how many kept standing; of those that went down, how soon and how far from their reference, and how many
    // rose and tracked on (and how soon), how many the page gave up on (stuck the probe's 20 s), how many were still
    // down at the end. READ Dec 21 on the night's control (N15-1): unshoved 8 of 8 stood; shoved at 1 m/s 1 of 8
    // kept standing, at 2 to 6 none - down 0.4 to 1.6 s after, 1.3 to 1.9 m off the reference: it does not brake,
    // and its reference placed on it at once changes nothing - but all 39 that went down rose and tracked on, in 8 to
    // 11 s. Nor does its reference following it: re-placed on it every decision for 2 s after the shove, the reference
    // within 8 cm of it, 2 of 8 kept standing at 1 m/s and none above, down as soon - the policy does not absorb the
    // momentum at all, wherever its reference is; free play does worse still (unshoved, down within 7 s, 8 of 8).
    // Tomorrow's players read beside it.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    // GENO AS THE PAGE AND THE TRAINER BUILD HIM - his ball joints' standing armature, his physics options (the
    // capped Newton solve, the reference pose's inertia: what the policy trained in) - and the page's dance clip.
    var document: codecs.xml.Document = try codecs.xml.parse(testing_allocator, assets.geno_xml.bytes(), null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(testing_allocator, &document);
    defer robot.deinit();
    for (robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = robot_geno.standing_armature;
        }
    }
    var imported: robot_mjcf.Imported = try robot_mjcf.build(testing_allocator, &robot, robot_geno.physicsOptions());
    defer imported.deinit();
    var dance_clip: dance.Clip = try .fromBytes(testing_allocator, assets.geno_dance.bytes());
    defer dance_clip.deinit();
    const m: *rbt.Model = &imported.model;
    var player: dynaflow_trainer.Player = try .read(testing_allocator, assets.geno_policy_control.bytes());
    defer player.deinit(testing_allocator);
    const base: track.Fleet.Options = .{
        .envs = 1,
        .task = robot_geno.tracking_task,
        .body_names = imported.names,
    };
    // The clip's head, lowest to highest: where the dance itself takes it.
    const head_heights: []f32 = (try track.referenceHeadHeights(testing_allocator, m, &dance_clip, base)).?;
    defer testing_allocator.free(head_heights);
    var lowest_head: f32 = head_heights[0];
    var highest_head: f32 = head_heights[0];
    for (head_heights) |height| {
        lowest_head = @min(lowest_head, height);
        highest_head = @max(highest_head, height);
    }
    report.print("\n  the dance's head: {d:.2} m at its lowest, {d:.2} m at its highest", .{
        lowest_head,
        highest_head,
    });
    // No shove first: what the show does unpushed.
    const speeds = [_]f32{ 0, 1, 2, 4, 6 };
    const directions: usize = 8;
    const settle_decisions: usize = 150;
    const watch_decisions: usize = 750;
    const decisions_a_second: f64 = 30;
    for (speeds) |speed| {
        var kept_standing: u32 = 0;
        var rose: u32 = 0;
        var given_up: u32 = 0;
        var still_down: u32 = 0;
        var rise_seconds_sum: f64 = 0;
        var down_seconds_sum: f64 = 0;
        var apart_sum: f64 = 0;
        for (0..directions) |direction| {
            _ = arena_state.reset(.retain_capacity);
            const arena: Allocator = arena_state.allocator();
            var settings: learner.ActorSettings = player.trackingSettings();
            settings.seed = @intCast(1000 + direction);
            const start_frame: usize = 61 + 37 * direction;
            var show: lab.ChunkShow = try .start(arena, m, &dance_clip, start_frame, &player, base, settings, .rises);
            defer show.end();
            for (0..settle_decisions) |_| {
                show.decide();
            }
            const angle: f32 = 2 * pi * _f32(direction) / _f32(directions);
            show.fleet.push(0, speed, angle);
            var went_down: bool = false;
            var down_at: usize = 0;
            var has_risen: bool = false;
            var gave_up: bool = false;
            var farthest_apart: f32 = 0;
            for (0..watch_decisions) |decision| {
                const was_rising: bool = show.is_rising;
                const given_up_before: u32 = show.given_up;
                show.decide();
                // How far along the floor the character's root is from its reference's, while it tracks.
                if (!show.is_rising) {
                    const fleet: *track.Fleet = show.fleet;
                    fleet.referenceAt(fleet.clips[fleet.clip_of[0]], 0);
                    const root_now: Vec = fleet.data[0].body_positions[fleet.root];
                    const apart: Vec = root_now - fleet.reference.state.positions[fleet.root];
                    farthest_apart = @max(farthest_apart, @sqrt(apart[0] * apart[0] + apart[1] * apart[1]));
                }
                const goes_down: bool = !was_rising and show.is_rising;
                if (goes_down) {
                    went_down = true;
                    down_at = decision;
                    down_seconds_sum += _f64(decision) / decisions_a_second;
                    apart_sum += farthest_apart;
                }
                if (show.given_up > given_up_before) {
                    gave_up = true;
                    break;
                }
                const rises_now: bool = was_rising and !show.is_rising;
                if (rises_now) {
                    has_risen = true;
                    rise_seconds_sum += _f64(decision - down_at) / decisions_a_second;
                    break;
                }
            }
            if (!went_down) {
                kept_standing += 1;
            } else if (has_risen) {
                rose += 1;
            } else if (gave_up) {
                given_up += 1;
            } else {
                still_down += 1;
            }
        }
        const mean_rise: f64 = rise_seconds_sum / _f64(@max(rose, 1));
        const went_down_count: u32 = @intCast(directions - kept_standing);
        const mean_down: f64 = down_seconds_sum / _f64(@max(went_down_count, 1));
        const mean_apart: f64 = apart_sum / _f64(@max(went_down_count, 1));
        report.print("\n  shoved {d:.0} m/s, {d} ways: kept standing {d}; went down {d} ({d:.1} s after the shove, " ++
            "{d:.2} m from the reference at the most) - rose and tracked on {d} (in {d:.1} s on average), stuck and " ++
            "restarted {d}, still down {d}", .{
            speed,
            directions,
            kept_standing,
            went_down_count,
            mean_down,
            mean_apart,
            rose,
            mean_rise,
            given_up,
            still_down,
        });
    }
}

test "robot_dynaflow_trainer: commanded by pose, the judge's fleets are in the training fleet's boxes (12.6, 2a)" {
    // A run commanded by pose on the fixture's fleet, one ball's box there widened after the fleet measured it - so the
    // training fleet's boxes are no clip's own. A fleet made from the run's judge options as the judge makes its own
    // (`track.judgeOptions`, one clip) holds the training fleet's boxes to the bit, the widened one with them.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.init(arena, .pose, 600)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const boxes: []?rbt.RotationBox = learning.fleet.rotation_boxes;
    var widened_joint: ?usize = null;
    for (boxes, 0..) |*maybe_box, joint| {
        if (maybe_box.*) |*box| {
            const widening: Vec = @splat(0.3);
            box.high += widening;
            widened_joint = joint;
            break;
        }
    }
    try expect(widened_joint != null);
    const shared: dynaflow_trainer.Shared = .{
        .collect = 6,
        .policy_hidden = 32,
        .rows = 16,
        .policy_rate = 1.0e-3,
        .policy_average_decay = 0.995,
        .policy_gradient_clip = 1,
        .policy_element_clip = 0.1,
        .policy_beta2 = 0.95,
        .policy_muon = true,
        .sigma = 0.1,
        .filter = 0.25,
        .stiffness_filter = 0.5,
        .policy_discount = 0.983,
        .clip_ratio = 3,
        .target_step = 0.05,
        .counts_survival = true,
        .regression_steps = 8,
        .root_target = true,
        .seed = 2612,
        .critic = false,
        .critic_options = .{},
    };
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var run: Run = (try Run.init(
        testing_allocator,
        &pipe,
        &learning.task.imported.model,
        learning.fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        .{ .enabled = true, .command = .pose },
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer run.deinit();
    const clip: *const dance.Clip = &learning.task.clip;
    const judging: *track.Fleet = try .init(
        testing_allocator,
        &learning.task.imported.model,
        &.{clip},
        track.judgeOptions(run.judge_options, 1, clip),
    );
    defer judging.deinit();
    for (boxes, judging.rotation_boxes) |training_box, judging_box| {
        try expectEqual(training_box, judging_box);
    }
}

test "robot_dynaflow: T's floor - far off, a decision earns zero and its slope goes back whole (section 9)" {
    // THE TERMS. Geno on the dance, a chunk begun where it stands: its first decision's l is its distance to the
    // reference a decision on. With beta at half that l the character is far off - beta - l below zero. Unfloored, the
    // measure gives beta - l. Floored, it gives zero and the same gradient to the bit, not zero - the pull to the
    // reference whole - and what the decision earned before the floor is kept (`earned`).
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(2612);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const dof_count: usize = fleet.m.dof_count;
    var terms: dynaflow.ChunkTerms = try .init(arena, fleet, blocks.block_rule, .{}, dynaflow.no_aux, 4.5, 3);
    terms.startChunk(0);
    const measure: track.DecisionMeasure = terms.measure();
    const whole_positions: []f32 = try arena.alloc(f32, dof_count);
    const whole_velocities: []f32 = try arena.alloc(f32, dof_count);
    const floored_positions: []f32 = try arena.alloc(f32, dof_count);
    const floored_velocities: []f32 = try arena.alloc(f32, dof_count);
    const distance: f32 = 4.5 - measure.measure(0, whole_positions, whole_velocities);
    try expect(distance > 0);
    terms.beta = 0.5 * distance;
    const unfloored: f32 = measure.measure(0, whole_positions, whole_velocities);
    try expect(unfloored < 0);
    terms.floor_terms = true;
    const floored: f32 = measure.measure(0, floored_positions, floored_velocities);
    try expect(floored == 0);
    try expect(terms.earned[0] == unfloored);
    try expectEqualSlices(f32, whole_positions, floored_positions);
    try expectEqualSlices(f32, whole_velocities, floored_velocities);
    var slope_size: f64 = 0;
    for (floored_positions, floored_velocities) |position_slope, velocity_slope| {
        slope_size += @abs(position_slope) + @abs(velocity_slope);
    }
    try expect(slope_size > 0);
    // Under beta nothing changes: the floored measure is the unfloored one, to the bit.
    terms.beta = 4.5;
    const under_beta: f32 = measure.measure(0, floored_positions, floored_velocities);
    try expect(under_beta == 4.5 - distance);
    // THE SIGN, by hand (`rbt.survivalOver`). A piece that ends in a fall - its last decision certain to end, nothing
    // valued after it - earning 3, -2, -6 (discounted) at soft terminations 0.1, 0.5, 1. Unfloored, the termination's
    // gradients are 5, 5.4, 0: above zero, the objective grows with an earlier fall. Floored - 3, 0, 0 - they are
    // 0, 0, 0: no fall is favoured. The survivals are 1, 0.9, 0.45 either way.
    const terminations: [3]f32 = .{ 0.1, 0.5, 1.0 };
    var survivals: [3]f32 = undefined;
    var slopes: [3]f32 = undefined;
    const earned: [3]f32 = .{ 3, -2, -6 };
    const fall: HandPiece = .{
        .discounted = &earned,
        .terminations = &terminations,
        .survivals = &survivals,
        .termination_gradients = &slopes,
    };
    _ = rbt.survivalOver(HandPiece, fall, 0);
    try expect(@abs(slopes[0] - 5.0) < 1.0e-5 and @abs(slopes[1] - 5.4) < 1.0e-5 and slopes[2] == 0);
    var counted: [3]f32 = undefined;
    for (&counted, earned) |*kept, term| {
        kept.* = @max(term, 0);
    }
    const floored_fall: HandPiece = .{
        .discounted = &counted,
        .terminations = &terminations,
        .survivals = &survivals,
        .termination_gradients = &slopes,
    };
    _ = rbt.survivalOver(HandPiece, floored_fall, 0);
    for (slopes) |slope| {
        try expect(slope <= 0);
    }
    report.print("\n  T's floor: l {d:.4}, beta {d:.4} - unfloored {d:.4}, floored 0; slope's size {d:.4}", .{
        distance,
        0.5 * distance,
        unfloored,
        slope_size,
    });
}

test "robot_dynaflow: a window's terms read apart - below zero, the largest l, tracking's own - by hand" {
    // Five decisions at beta 4.5: l 0.5 at t = 0.2, 5 at 0.96, 9.5 at 0.5, 1.5 at 0.95, and one whose T is not finite
    // at 0.99. Counted: the four finite. Below zero: the two whose l is above beta. The largest l: 9.5. Tracking's:
    // the two finite ones at 0.95 or more, l 5 and 1.5 - their mean 3.25. Every number here is exact in f32.
    const beta: f32 = 4.5;
    var read: dynaflow.TermsRead = .{};
    try expect(read.belowZeroShare() == 0 and read.trackingDistance() == null);
    read.add(beta - 0.5, beta, 0.2);
    read.add(beta - 5.0, beta, 0.96);
    read.add(beta - 9.5, beta, 0.5);
    read.add(beta - 1.5, beta, 0.95);
    read.add(nan(f32), beta, 0.99);
    try expect(read.decisions == 4 and read.below_zero == 2 and read.tracking_decisions == 2);
    try expect(read.belowZeroShare() == 0.5);
    try expect(read.largest_distance == 9.5);
    const tracking: f32 = read.trackingDistance() orelse return error.TestUnexpectedResult;
    try expect(tracking == 3.25);
}

test "robot_dynaflow: l's parts read apart - each part's mean, a decision not finite counted nowhere - by hand" {
    // Three decisions' parts and a fourth whose world positions are not a number (`PartsRead`): counted, the three;
    // each part's mean theirs. Every number here is exact in f32.
    var read: dynaflow.PartsRead = .{};
    const none_read: dynaflow.TermParts = read.mean();
    try expect(none_read.total() == 0);
    read.add(.{ .squared = 1, .world_positions = 0.5, .feet_slip = 0.25, .choice_rate = 0 });
    read.add(.{ .squared = 2, .world_positions = 1.5, .feet_slip = 0, .choice_rate = 0.75 });
    read.add(.{ .squared = 3, .world_positions = 1, .feet_slip = 0.5, .choice_rate = 0 });
    read.add(.{ .squared = 1, .world_positions = nan(f32), .feet_slip = 0, .choice_rate = 0 });
    try expect(read.decisions == 3);
    const means: dynaflow.TermParts = read.mean();
    try expect(means.squared == 2 and means.world_positions == 1 and means.feet_slip == 0.25);
    try expect(means.choice_rate == 0.25 and means.total() == 3.5);
}

test "robot_dynaflow: a chunk aimed at its own target - its world positions term aims at the target's bodies (F2b)" {
    // Geno on the dance, a chunk begun where he stands, the world positions alone beside the squared term
    // (`AuxWeights`). Aimed at a target of its own (`ChunkTerms.aimAtOwnTarget`) whose blocks are its X_1 as made and
    // whose bodies are his own moved by delta at the chunk's first decision and by 2 delta at its second: the world
    // positions part is |delta|^2 at the first and 4 |delta|^2 at the second - each body the same gap, the mean of its
    // square - where against the reference it was neither; the squared term the same to the bit, its blocks
    // unchanged. A chunk begun again aims at the reference again, its part as at first to the bit.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(2614);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const m: *const rbt.Model = fleet.m;
    const body_count: usize = m.body_count;
    const decisions: usize = 3;
    const positions_alone: dynaflow.AuxWeights = .{ .world_positions = 1, .feet_slip = 0, .choice_rate = 0 };
    var terms: dynaflow.ChunkTerms = try .init(arena, fleet, blocks.block_rule, .{}, positions_alone, 4.5, decisions);
    terms.startChunk(0);
    // The reference the fleet's measure reads, evaluated where he stands, as a step evaluates it before measuring.
    fleet.referenceAt(&blocks.task.clip, 0);
    const measure: track.DecisionMeasure = terms.measure();
    const position_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    const velocity_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    _ = measure.measure(0, position_slopes, velocity_slopes);
    const against_reference: dynaflow.TermParts = terms.parts[0];
    // His own bodies where he stands, moved by delta a decision: |delta|^2 = 0.0009 + 0.0016 + 0.0144 = 0.0169.
    var own_state: track.State = try .init(arena, body_count);
    track.stateOf(m, &fleet.data[0], &own_state);
    const delta: Vec = vec(0.03, -0.04, 0.12);
    const target_positions: []Vec = try arena.alloc(Vec, decisions * body_count);
    for (0..decisions) |decision| {
        const moved_by: Vec = delta * splat(_f32(decision + 1));
        const decision_positions: []Vec = target_positions[decision * body_count ..][0..body_count];
        for (decision_positions, own_state.positions) |*target, position| {
            target.* = position + moved_by;
        }
    }
    const blocks_as_made: []const f32 = try arena.dupe(f32, terms.chunkOf(0));
    terms.aimAtOwnTarget(0, blocks_as_made, target_positions);
    try expect(terms.aims_own_positions[0]);
    const delta_squared: f32 = dot3(delta, delta);
    for (0..2) |decision| {
        _ = measure.measure(0, position_slopes, velocity_slopes);
        const aimed: dynaflow.TermParts = terms.parts[0];
        const gap_squared: f32 = _f32((decision + 1) * (decision + 1)) * delta_squared;
        try expectApproxEqAbs(gap_squared, aimed.world_positions, 1.0e-6);
        if (decision == 0) {
            try expect(aimed.squared == against_reference.squared);
            try expect(@abs(against_reference.world_positions - gap_squared) > 1.0e-3);
        }
        terms.advance();
    }
    terms.startChunk(0);
    try expect(!terms.aims_own_positions[0]);
    _ = measure.measure(0, position_slopes, velocity_slopes);
    try expect(terms.parts[0].world_positions == against_reference.world_positions);
    report.print("\n  F2b aim: |delta|^2 {d:.4}; against the reference {d:.5}, aimed {d:.5} at the first decision", .{
        delta_squared,
        against_reference.world_positions,
        delta_squared,
    });
}

test "robot_dynaflow: his hips' velocity weighs against the reference's alone, by hand (4.13)" {
    // Geno on the dance, a chunk begun where he stands, his hips' velocity off the reference's by (0.3, -0.4, 0.7) m/s:
    // over the floor 0.5, 0.25 squared, and what is up and down counts for nothing. Weighed 2 the term is 0.5, and what
    // the decision earns is less by just that; weighed nothing it is 0, and so is it where the chunk aims at a target
    // of its own, which says no velocity. Its square eased past 0.5 (4.22), 2 x 0.207107 (`easedSquare`'s own test).
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(4131);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const m: *rbt.Model = &blocks.task.imported.model;
    const d: *rbt.Data = &fleet.data[0];
    fleet.referenceAt(&blocks.task.clip, 0);
    var simulated: track.State = try .init(arena, m.body_count);
    track.stateOf(m, d, &simulated);
    // The free joint's first three velocities are the root's in the world: set so that the hips are off by `off`.
    const off: Vec = vec(0.3, -0.4, 0.7);
    const change: Vec = fleet.reference.state.velocities[fleet.root] + off - simulated.velocities[fleet.root];
    d.joint_velocities[0] += change[0];
    d.joint_velocities[1] += change[1];
    d.joint_velocities[2] += change[2];
    d.stage = .stale;
    rbt.forward(m, d);

    const position_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    const velocity_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    const costs = [_]f32{ 0, 0.5, 0.414214 };
    var earned: [costs.len]f32 = undefined;
    for ([_]f32{ 0, 2, 2 }, [_]f32{ 0, 0, 0.5 }, costs, &earned) |weight, bound, expected, *out_earned| {
        const weights: dynaflow.AuxWeights = .{
            .world_positions = 0,
            .root_velocity = weight,
            .root_velocity_bound = bound,
            .feet_slip = 0,
            .choice_rate = 0,
        };
        var terms: dynaflow.ChunkTerms = try .init(arena, fleet, blocks.block_rule, .{}, weights, 4.5, 3);
        terms.startChunk(0);
        const measure: track.DecisionMeasure = terms.measure();
        out_earned.* = measure.measure(0, position_slopes, velocity_slopes);
        try expectApproxEqAbs(expected, terms.parts[0].root_velocity, 1.0e-5);

        const own_blocks: []const f32 = try arena.dupe(f32, terms.chunkOf(0));
        const own_positions: []const Vec = try arena.dupe(Vec, terms.aimedPositionsOf(0));
        terms.aimAtOwnTarget(0, own_blocks, own_positions);
        _ = measure.measure(0, position_slopes, velocity_slopes);
        try expect(terms.parts[0].root_velocity == 0);
    }
    for (costs, earned) |cost, earned_so| {
        try expectApproxEqAbs(cost, earned[0] - earned_so, 1.0e-5);
    }
}

test "robot_dynaflow: his hips are pulled to the speed that his player asks for, by the share the weights say (4.36)" {
    // Geno on the dance, asked for another velocity at every frame: at frame f, f / 100 m/s along the game's x and 2
    // against its z, which are the robot's x and y. The term, weighed 1, is the square of what his hips are off, over
    // the floor, the point that lies `share` of the way from his reference's velocity to the one asked where his
    // reference stands. Asked to lie down, it is off his reference's, whatever the share. With a free play the way ends
    // that far before what is asked; a free play longer than the way leaves him his reference's.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(4361);
    var blocks: GenoBlocks = (try GenoBlocks.init(arena, prng.random())) orelse
        return error.SkipZigTest;
    defer blocks.deinit();
    const fleet: *track.Fleet = blocks.fleet;
    const m: *const rbt.Model = fleet.m;
    const clip: *const dance.Clip = &blocks.task.clip;
    fleet.referenceAt(clip, 0);
    var simulated: track.State = try .init(arena, m.body_count);
    track.stateOf(m, &fleet.data[0], &simulated);
    const hips: Vec = simulated.velocities[fleet.root];
    const reference: Vec = fleet.reference.state.velocities[fleet.root];
    const clock: rbt.ReferenceClock = fleet.clockOf(0);
    const frame: u32 = clock.head.clipTime(@intCast(clip.frame_count - 1)).frame;
    const asked: Vec = clock.placement.placeDirection(vec(0.01 * _f32(frame), 2, 0));
    const position_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    const velocity_slopes: []f32 = try arena.alloc(f32, m.dof_count);
    const inputs: []CharacterInput = try arena.alloc(CharacterInput, clip.frame_count);
    for ([_]CharacterInput.Action{ .move, .lie_on_back }) |action| {
        for (inputs, 0..) |*input, at_frame| {
            input.* = .{ .velocity = vec(0.01 * _f32(at_frame), 0, -2), .action = action };
        }
        for ([_]f32{ 0, 0.25, 1, 1, 1 }, [_]f32{ 0, 0, 0, 0.5, 50 }) |share, free| {
            const weights: dynaflow.AuxWeights = .{
                .world_positions = 0,
                .root_velocity = 1,
                .root_velocity_asked = share,
                .root_velocity_free = free,
                .feet_slip = 0,
                .choice_rate = 0,
            };
            var terms: dynaflow.ChunkTerms = try .init(arena, fleet, blocks.block_rule, .{}, weights, 4.5, 3);
            terms.input_book = .{ .clips = &.{clip}, .inputs = &.{inputs} };
            terms.startChunk(0);
            _ = terms.measure().measure(0, position_slopes, velocity_slopes);
            const way: Vec = asked - reference;
            const way_speed: f32 = @sqrt(way[0] * way[0] + way[1] * way[1]);
            const share_here: f32 = if (action == .move) share * @max(way_speed - free, 0) / way_speed else 0;
            const gap: Vec = hips - (reference + way * splat(share_here));
            const expected: f32 = gap[0] * gap[0] + gap[1] * gap[1];
            try expectApproxEqAbs(expected, terms.parts[0].root_velocity, 1.0e-4);
        }
    }
}

test "robot_dynaflow: a gap's square eased past a bound, by hand (4.22)" {
    // Nothing eased: the square, and twice the gap to pull with, to the bit. Eased past 0.5: a gap of 0.5 costs
    // 2 x 0.25 / (1 + sqrt(2)) = 0.207107 and pulls with 0.5 x 2 / sqrt(2) = 0.707107; a gap of 6 costs
    // 0.5 x (sqrt(145) - 1) = 5.520797 where its square is 36, and pulls with 12 / sqrt(145) = 0.996546, not 12.
    for ([_]f32{ 0, 0.25, 0.3, 36 }) |squared_gap| {
        try expectEqual(
            dynaflow.EasedSquare{ .cost = squared_gap, .pull = 2 },
            dynaflow.easedSquare(squared_gap, 0),
        );
    }
    const drift: dynaflow.EasedSquare = dynaflow.easedSquare(0.25, 0.5);
    try expectApproxEqAbs(@as(f32, 0.207107), drift.cost, 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.707107), 0.5 * drift.pull, 1.0e-6);
    const turn_about: dynaflow.EasedSquare = dynaflow.easedSquare(36, 0.5);
    try expectApproxEqAbs(@as(f32, 5.520797), turn_about.cost, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.996546), 6 * turn_about.pull, 1.0e-6);
}

test "robot_dynaflow: MPJPE and G-MPJPE by hand, and over one site (DF7)" {
    // Three bodies: the world's (not counted), the root, one more. The simulated root 1 m along x from the reference's
    // (0, 0, 0.5); the other body (0, 0, 1) from its root, where the reference's is (0, 0.3, 0.6) from its own. In the
    // world the gaps are 1 m and |(1, -0.3, 0.4)| = sqrt(1.25) m: G-MPJPE (1 + sqrt(1.25)) / 2 m = 1059.017 mm. From
    // the roots, 0 and |(0, -0.3, 0.4)| = 0.5 m: MPJPE 250 mm. Over the second body alone, a site: 500 and 1118.034.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const simulated: track.State = try .init(arena, 3);
    const reference: track.State = try .init(arena, 3);
    simulated.positions[0] = vec(0, 0, 0);
    reference.positions[0] = vec(0, 0, 0);
    simulated.positions[1] = vec(1, 0, 0.5);
    reference.positions[1] = vec(0, 0, 0.5);
    simulated.positions[2] = vec(1, 0, 1.5);
    reference.positions[2] = vec(0, 0.3, 1.1);
    var scratch: [3]usize = undefined;
    const errors: dynaflow.PoseErrors = dynaflow.poseErrors(simulated, reference, 1, &scratch);
    try expect(@abs(errors.relative_mm - 250.0) < 1.0e-2);
    try expect(@abs(errors.world_mm - 1059.017) < 1.0e-2);
    const site = [_]usize{2};
    const site_errors: dynaflow.PoseErrors = dynaflow.poseErrorsOver(simulated, reference, 1, &site);
    try expect(@abs(site_errors.relative_mm - 500.0) < 1.0e-2);
    try expect(@abs(site_errors.world_mm - 1118.034) < 1.0e-2);
}

test "robot_dynaflow_trainer: limp falls lie down, each its own way, in the boxes - no start stands (GU3)" {
    // Geno's fall and get-up under his own task: four limp falls off its standing frames (`limpFallsClip`), kept as
    // they fall in the boxes the clip's own rotations make (`rbt.rotationBoxes`, the fleet's margin). The falls' clip
    // holds four frames a fall - its last two, its last twice more - fall k starting at frame 4k + 1, the frame after
    // each start its start again: a reference held there stands still. Each start's head - read by forward kinematics,
    // apart from the physics that made the fall - is under half the clip's highest: no start already stands; no ball of
    // a start lies outside its box (a pose command, a place inside the boxes, would snap it back); and no two starts
    // are one pose: each fall's draws are its own.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const task: *robot_geno.GenoTask = try robot_geno.GenoTask.init(arena, .getup);
    defer task.deinit();
    const m: *rbt.Model = &task.imported.model;
    const options: track.Fleet.Options = .{
        .decide_every = 2,
        .task = robot_geno.tracking_task,
        .body_names = task.imported.names,
    };
    const count: usize = 4;
    const probe: dynaflow_trainer.GetUpProbe = dynaflow_trainer.getup_probe;
    const boxes: []?rbt.RotationBox = try arena.alloc(?rbt.RotationBox, m.joint_count);
    rbt.rotationBoxes(m, task.clip.targets, task.clip.frame_count, options.rotation_box_margin, boxes);
    const falls: dynaflow_trainer.LimpFalls =
        try dynaflow_trainer.limpFallsClip(testing_allocator, arena, m, &task.clip, options, probe, boxes, count) orelse
        return error.TestUnexpectedResult;
    const frames_a_fall: usize = 2 + options.decide_every;
    try expectEqual(frames_a_fall * count, falls.clip.frame_count);
    const heights: []f32 = try track.referenceHeadHeights(arena, m, &falls.clip, options) orelse
        return error.TestUnexpectedResult;
    const coordinate_count: usize = m.coordinate_count;
    for (falls.starts, 0..) |start, fall| {
        try expectEqual(frames_a_fall * fall + 1, start);
        const reference_still: bool = eql(f32, falls.clip.pose(start), falls.clip.pose(start + 1));
        try expect(reference_still);
        const start_lies: bool = heights[start] < 0.5 * falls.highest_head;
        report.print("\n  GU3 limp fall {d}: head {d:.2} m (the clip's highest {d:.2} m), root {d:.2} m", .{
            fall,
            heights[start],
            falls.highest_head,
            falls.clip.pose(start)[2],
        });
        try expect(start_lies);
    }
    // Every start RESTS ON THE FLOOR, not through it, and nearly still: no body's lowest point more than 2 cm under the
    // floor (a pose turned into its boxes after the fall had a head 0.24 m under it), read by forward kinematics apart
    // from the physics that made the fall; and its root slower than 1 m/s (its velocity the backward difference a
    // start reads).
    var pose_data: rbt.Data = try .init(testing_allocator, m);
    defer pose_data.deinit();
    const pose_state: *track.State = try arena.create(track.State);
    pose_state.* = try track.State.init(arena, m.body_count);
    const velocities: []f32 = try arena.alloc(f32, m.dof_count);
    for (falls.starts, 0..) |start, fall| {
        pose_data.reset(m);
        @memcpy(pose_data.joint_positions, falls.clip.pose(start));
        pose_data.stage = .stale;
        rbt.forward(m, &pose_data);
        track.stateOf(m, &pose_data, pose_state);
        var lowest_point: f32 = floatMax(f32);
        for (pose_state.lowest) |height| {
            lowest_point = @min(lowest_point, height);
        }
        rbt.differentiatePos(m, velocities, falls.clip.pose(start - 1), falls.clip.pose(start), falls.clip.frame_time);
        const root_speed: f32 = @sqrt(velocities[0] * velocities[0] + velocities[1] * velocities[1] +
            velocities[2] * velocities[2]);
        report.print("\n  GU3 limp fall {d}: its lowest point {d:.3} m, its root at {d:.3} m/s", .{
            fall,
            lowest_point,
            root_speed,
        });
        const rests_on_floor: bool = lowest_point > -0.02;
        try expect(rests_on_floor);
        const nearly_still: bool = root_speed < 1.0;
        try expect(nearly_still);
    }
    // No ball of a start outside its box - a pose command is a place inside its box, so a ball outside is pulled in
    // by any command (left free as it fell, 20 to 23 balls a fall, the worst 3.5 rad out).
    for (falls.starts, 0..) |start, fall| {
        var widest_excess: f32 = 0;
        var excess_sum: f32 = 0;
        var balls_outside: usize = 0;
        for (boxes, 0..) |maybe_box, joint| {
            const box: rbt.RotationBox = maybe_box orelse continue;
            const rotation: Quat = rbt.readJointCoordinates(m, joint, falls.clip.pose(start)).ballOrientation();
            const excess: f32 = rbt.ballBoxExcess(rotation, box);
            widest_excess = @max(widest_excess, excess);
            excess_sum += excess;
            balls_outside += @intFromBool(excess > 0);
        }
        report.print("\n  GU3 limp fall {d}: {d} balls outside the clip's boxes, by {d:.4} rad at most, {d:.4} all", .{
            fall,
            balls_outside,
            widest_excess,
            excess_sum,
        });
        const balls_inside: bool = widest_excess < 1.0e-3;
        try expect(balls_inside);
    }
    // No two starts one pose: every pair apart by more than a tenth somewhere past the root's seven numbers.
    for (falls.starts, 0..) |first_start, first| {
        for (falls.starts[first + 1 ..]) |second_start| {
            const first_pose: []const f32 = falls.clip.pose(first_start)[7..coordinate_count];
            const second_pose: []const f32 = falls.clip.pose(second_start)[7..coordinate_count];
            var widest: f32 = 0;
            for (first_pose, second_pose) |first_number, second_number| {
                widest = @max(widest, @abs(first_number - second_number));
            }
            const poses_differ: bool = widest > 0.1;
            try expect(poses_differ);
        }
    }
}

test "robot_dynaflow_learner: the chunk actor's speed on the host, at the trained size (4.9 PH0)" {
    // REPORTED, NOT ASSERTED (a measurement, `-Dtest-report`): one Geno on the judge's own fleet, the chunk actor
    // playing a policy of the trained size - two layers of 512, H = 3, the actor's own look-ahead - through the host's
    // forward alone, as a page runs it. Each decision timed; the decisions that begin a chunk (the sampler's passes
    // besides the physics) apart from the others (the decision's physics alone). Twice: tracking (t0 0.99, one Euler
    // step, the judge's default) and generating (t0 0, five steps - `generationSettingsOf`, the page's FREE). Its
    // limits put past reach, so that a fall ends nothing and every decision is timed.
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var prng: Random.DefaultPrng = .init(4917);
    const random: Random = prng.random();
    var sampling: GenoSampling = (try GenoSampling.init(arena, random)) orelse return error.SkipZigTest;
    defer sampling.deinit();
    const m: *rbt.Model = &sampling.task.imported.model;
    const clip: *const dance.Clip = &sampling.task.clip;
    const options: track.Fleet.Options = sampling.fleet.options;
    const times_ahead: []const u32 = (learner.ActorSettings{}).times_ahead;
    const layout: dynaflow.ChunkLayout = .{
        .decisions = 3,
        .feature_count = track.localSize(m.body_count),
        .condition_width = dynaflow.conditionWidth(times_ahead),
        .action_width = sampling.fleet.action_width,
    };
    const Actor: type = learner.ChunkActor;
    // The forward alone, as a page holds it: no kit, no pipe - its weights drawn.
    const input_width: u32 = @intCast(layout.inputWidth());
    const output_width: u32 = @intCast(layout.outputWidth());
    var forward: learner.HostForward = try .init(testing_allocator, input_width, 512, output_width);
    defer forward.deinit(testing_allocator);
    const weights: []f32 = try arena.alloc(f32, forward.weightCount());
    for (weights) |*number| {
        number.* = 0.02 * random.floatNorm(f32);
    }
    const played: Actor.Played = .{
        .forward = &forward,
        .weights = weights,
        .rule = sampling.rule,
        .layout = layout,
        .sites = sampling.sites,
    };
    const tracking: learner.ActorSettings = .{ .times_ahead = times_ahead };
    const plays = [_]learner.ActorSettings{
        tracking,
        dynaflow_trainer.generationSettingsOf(tracking, dynaflow.no_site),
    };
    const play_names = [_][]const u8{ "tracking (1 step)", "generating (5 steps)" };
    var threaded: Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    const io: Io = threaded.io();
    for (plays, play_names) |settings, play_name| {
        const starts = [_]usize{120};
        var judging: track.Judging = try .init(testing_allocator, m, clip, options, &starts);
        defer judging.deinit();
        const limits_info = @typeInfo(rbt.Termination).@"struct";
        inline for (limits_info.field_names, limits_info.field_types) |name, field_type| {
            if (field_type == f32) {
                @field(judging.fleet.options.task.termination, name) = 1.0e30;
            }
        }
        var chunk_actor: Actor = try .init(arena, judging.fleet, played, settings);
        // Ten seconds of motion at 30 decisions a second.
        const decisions: usize = 300;
        var chunk_nanoseconds: i96 = 0;
        var chunk_count: usize = 0;
        var plain_nanoseconds: i96 = 0;
        var plain_count: usize = 0;
        for (0..decisions) |decision| {
            const started: Io.Timestamp = Io.Clock.now(.awake, io);
            const every_episode_over: bool = judging.advance(chunk_actor.actor(), 1);
            const took: i96 = Io.Clock.now(.awake, io).nanoseconds - started.nanoseconds;
            const begins_chunk: bool = decision % layout.decisions == 0;
            if (begins_chunk) {
                chunk_nanoseconds += took;
                chunk_count += 1;
            } else {
                plain_nanoseconds += took;
                plain_count += 1;
            }
            if (every_episode_over) {
                break;
            }
        }
        const chunk_milliseconds: f64 = _f64(chunk_nanoseconds) / 1.0e6 / _f64(@max(chunk_count, 1));
        const plain_milliseconds: f64 = _f64(plain_nanoseconds) / 1.0e6 / _f64(@max(plain_count, 1));
        const second_milliseconds: f64 = 10 * chunk_milliseconds + 20 * plain_milliseconds;
        report.print("\n  PH0 the chunk actor on the host, {s}: {d} decisions ({d} began a chunk); a chunk's " ++
            "decision {d:.3} ms, any other {d:.3} ms - the chunk's own sampling {d:.3} ms; a second of motion " ++
            "{d:.1} ms; the policy's {d} weights", .{
            play_name,
            chunk_count + plain_count,
            chunk_count,
            chunk_milliseconds,
            plain_milliseconds,
            chunk_milliseconds - plain_milliseconds,
            second_milliseconds,
            weights.len,
        });
    }
}

/// EVERY CHARACTER OF `fleet` CARRIED BY HAND for `decisions` decisions: before each, its root moved four centimetres
/// and turned four degrees, its own way, and where it then stands kept - `decisions` places a character, in order: what
/// the path behind it must be. Nothing a servo does moves it so far. Memory: `arena`'s.
fn carriedByHand(
    arena: Allocator,
    fleet: *track.Fleet,
    decisions: usize,
) ![]track.PlaceBehind {
    const characters: usize = fleet.options.envs;
    const places: []track.PlaceBehind = try arena.alloc(track.PlaceBehind, characters * decisions);
    const actions: []f32 = try arena.alloc(f32, characters * fleet.action_width);
    @memset(actions, 0);
    for (0..decisions) |decision| {
        for (0..characters) |character| {
            const data: *rbt.Data = &fleet.data[character];
            const root_numbers: []f32 = data.joint_positions[0..7];
            const way_rad: f32 = 0.2 * _f32(decision) + _f32(character);
            root_numbers[0] += 0.04 * @cos(way_rad);
            root_numbers[1] += 0.04 * @sin(way_rad);
            const stood: Quat = .{ root_numbers[3], root_numbers[4], root_numbers[5], root_numbers[6] };
            const turned: [4]f32 = qmul(quatFromNormAxisAngle(vec(0, 0, 1), 0.07), stood);
            @memcpy(root_numbers[3..7], &turned);
            data.stage = .stale;
            rbt.forward(fleet.m, data);
            const rotation: Quat = data.body_orientations[fleet.root];
            places[character * decisions + decision] = .{
                .place = data.body_positions[fleet.root],
                .heading_rad = track.untiltedHeadingRad(rotation, fleet.root_facing, fleet.root_up),
            };
        }
        _ = fleet.step(actions);
    }
    return places;
}

test "robot_track: the path behind a character is its own body's, and none as its episode begins (v10's 4.5)" {
    // Two characters carried by hand for 35 decisions, whatever their reference does, the test writing down where each
    // stood at every one (`carriedByHand`): the fleet's last thirty are those, one by one - the ring has gone round -
    // and 0 is where the body is. A second is behind each only at its thirtieth decision (`dynaflow.pathBehind`). One
    // of them set down elsewhere: nothing behind it, then the three decisions it has taken; the other's path its own
    // all along.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .tracker, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    fleet.options.restarts_episodes = false;
    for (0..2) |character| {
        try expect(fleet.placeBehind(character, 1) == null);
        try expectEqual(fleet.data[character].body_positions[fleet.root], fleet.placeBehind(character, 0).?.place);
    }
    const young: usize = 29;
    const first_places: []const track.PlaceBehind = try carriedByHand(arena, fleet, young);
    try expect(fleet.placeBehind(0, 29) != null and fleet.placeBehind(0, 30) == null);
    try expect(dynaflow.pathBehind(fleet, 0) == null);
    const later: usize = 6;
    const later_places: []const track.PlaceBehind = try carriedByHand(arena, fleet, later);
    for (0..2) |character| {
        try expectEqual(@as(u32, young + later), fleet.steps[character]);
        for (1..track.decisions_kept_behind + 1) |decisions_ago| {
            const decision: usize = young + later - decisions_ago;
            const stood: track.PlaceBehind = if (decision < young)
                first_places[character * young + decision]
            else
                later_places[character * later + decision - young];
            const behind: track.PlaceBehind = fleet.placeBehind(character, @intCast(decisions_ago)).?;
            try expectEqual(stood.place, behind.place);
            try expectEqual(stood.heading_rad, behind.heading_rad);
        }
        const path: dynaflow.Path = dynaflow.pathBehind(fleet, character).?;
        for (path, [_]usize{ 10, 20, 30 }) |point, decisions_ago| {
            const behind: track.PlaceBehind = fleet.placeBehind(character, @intCast(decisions_ago)).?;
            try expectEqual(behind.place, point.place);
            try expectEqual(behind.heading_rad, point.heading_rad);
        }
    }
    const kept_behind: track.PlaceBehind = fleet.placeBehind(1, 12).?;
    fleet.startAt(0, 0, 200);
    for (1..track.decisions_kept_behind + 1) |decisions_ago| {
        try expect(fleet.placeBehind(0, @intCast(decisions_ago)) == null);
    }
    try expect(dynaflow.pathBehind(fleet, 0) == null);
    try expectEqual(kept_behind.place, fleet.placeBehind(1, 12).?.place);
    const new_places: []const track.PlaceBehind = try carriedByHand(arena, fleet, 3);
    try expectEqual(new_places[0].place, fleet.placeBehind(0, 3).?.place);
    try expect(fleet.placeBehind(0, 4) == null);
    try expectEqual(kept_behind.place, fleet.placeBehind(1, 15).?.place);
}

test "robot_dynaflow: the input - its numbers by hand, left as the path's left, a plain clip's inputs (v10's 4.5)" {
    // THE TWO WORLDS: a direction of the game's, y up, stood up as Geno's captures are (`robot_geno.y_up_to_z_up`), is
    // the robot's; and back.
    const directions = [_]Vec{ vec(1, 0, 0), vec(0, 1, 0), vec(0, 0, 1), vec(0.3, -0.8, 0.5) };
    for (directions) |direction| {
        const stood_up: Vec = zm.rotate(robot_geno.y_up_to_z_up, direction);
        const there: Vec = dynaflow.toRobotWorld(direction);
        const back: Vec = dynaflow.toGameWorld(there);
        inline for (0..3) |axis| {
            try expectApproxEqAbs(stood_up[axis], there[axis], 1.0e-6);
            try expectEqual(direction[axis], back[axis]);
        }
    }
    // WHAT IS ASKED, by hand: a character at (1, 2) facing +y, asked for 2 m/s straight ahead and half a metre a
    // second to its left, which is -x, facing its left, to dance: 2, 0.5; a quarter turn left; the dance's bit. No
    // path: zeros, and no bit.
    const quarter_turn: f32 = 0.5 * pi;
    const frame: rbt.Pose = .{ .pos = vec(1, 2, 0.9), .rot = zm.quatFromAxisAngle(vec(0, 0, 1), quarter_turn) };
    const asked: CharacterInput = .{
        .velocity = dynaflow.toGameWorld(vec(-0.5, 2, 0)),
        .aim_direction = dynaflow.toGameWorld(vec(-1, 0, 0)),
        .action = .dance,
    };
    var numbers: [dynaflow.input_width]f32 = undefined;
    dynaflow.inputInto(asked, null, frame, &numbers);
    const wanted_asked = [character_input.number_count]f32{ 2, 0.5, 0, 1, 0, 0, 0, 0, 1 };
    for (wanted_asked, numbers[0..character_input.number_count]) |want, number| {
        try expectApproxEqAbs(want, number, 1.0e-6);
    }
    try expectEqualSlices(f32, &@as([13]f32, @splat(0)), numbers[character_input.number_count..]);
    // LEFT IS LEFT: a second at the velocity asked leads to a place, and the path that place is on - seen through the
    // sites' frame - reads the two numbers what is asked reads through the game's; its facing the same two too.
    const reached: dynaflow.PathPoint = .{ .place = frame.pos + vec(-0.5, 2, 0), .heading_rad = pi };
    dynaflow.inputInto(asked, @splat(reached), frame, &numbers);
    for (0..dynaflow.path_times.len) |point| {
        const point_numbers: []const f32 = numbers[character_input.number_count + 4 * point ..][0..4];
        for (numbers[0..4], point_numbers) |asked_number, point_number| {
            try expectApproxEqAbs(asked_number, point_number, 1.0e-6);
        }
    }
    try expectEqual(@as(f32, 1), numbers[dynaflow.input_width - 1]);
    // WHAT A CONDITION TELLS, by its width alone: 42 numbers a time ahead, then nothing, an order's 17, an input's 22.
    const one_time = [_]u32{4};
    try expectEqual(@as(usize, 64), dynaflow.toldConditionWidth(&one_time, .input));
    try expectEqual(dynaflow.AfterSites.nothing, dynaflow.afterSitesOf(42, &one_time).?);
    try expectEqual(dynaflow.AfterSites.order, dynaflow.afterSitesOf(59, &one_time).?);
    try expectEqual(dynaflow.AfterSites.input, dynaflow.afterSitesOf(64, &one_time).?);
    try expect(dynaflow.afterSitesOf(63, &one_time) == null);
    // THE FLEET IT IS TOLD ON: the input's reads the heading untilted and keeps the path; every other policy's is the
    // default one, and neither fits the other's.
    const default_options: track.Fleet.Options = .{};
    const input_options: track.Fleet.Options = dynaflow.AfterSites.input.fleetOptions(default_options);
    try expect(input_options.heading == .untilted and input_options.keeps_path);
    try expect(dynaflow.AfterSites.input.fitsFleet(input_options));
    try expect(!dynaflow.AfterSites.input.fitsFleet(default_options));
    for ([_]dynaflow.AfterSites{ .nothing, .order }) |told| {
        const options: track.Fleet.Options = told.fleetOptions(default_options);
        try expect(options.heading == .flattened and !options.keeps_path);
        try expect(told.fitsFleet(default_options) and !told.fitsFleet(input_options));
    }
    // A PLAIN CLIP's INPUTS: one pose of the dance carried along a line at 1.5 m/s, 0.4 rad from x, turned by 0.3 rad
    // from the way the pose stands: that velocity and that facing at every frame, its ends included, and the action.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .tracker, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *const track.Fleet = learning.fleet;
    const pose: []const f32 = fleet.clips[0].pose(120);
    const frame_count: usize = 40;
    const targets: []f32 = try arena.alloc(f32, frame_count * pose.len);
    const line: Vec = vec(@cos(0.4), @sin(0.4), 0);
    const turn: Quat = quatFromNormAxisAngle(vec(0, 0, 1), 0.3);
    const stood: Quat = .{ pose[3], pose[4], pose[5], pose[6] };
    const turned: [4]f32 = qmul(turn, stood);
    const frame_time: f32 = 1.0 / 60.0;
    for (0..frame_count) |index| {
        const moved: []f32 = targets[index * pose.len ..][0..pose.len];
        @memcpy(moved, pose);
        moved[0] += 1.5 * _f32(index) * frame_time * line[0];
        moved[1] += 1.5 * _f32(index) * frame_time * line[1];
        @memcpy(moved[3..7], &turned);
    }
    const carried: dance.Clip = .{
        .gpa = arena,
        .frame_count = frame_count,
        .frame_time = frame_time,
        .nq = pose.len,
        .targets = targets,
        .residual = &.{},
        .residual_body = &.{},
    };
    const inputs: []const CharacterInput = try dynaflow.inputsOfClip(arena, fleet, &carried, .lie_on_side);
    try expectEqual(frame_count, inputs.len);
    const stood_rotation: Quat = fleet.referenceRootAt(0, .{ .head = .{ .origin = 120 } }).rot;
    const stood_rad: f32 = track.untiltedHeadingRad(stood_rotation, fleet.root_facing, fleet.root_up);
    const facing: Vec = dynaflow.toGameWorld(vec(@cos(stood_rad + 0.3), @sin(stood_rad + 0.3), 0));
    const velocity: Vec = dynaflow.toGameWorld(splat(1.5) * line);
    for (inputs) |input| {
        inline for (0..3) |axis| {
            try expectApproxEqAbs(velocity[axis], input.velocity[axis], 2.0e-3);
            try expectApproxEqAbs(facing[axis], input.aim_direction.?[axis], 1.0e-4);
        }
        try expectEqual(CharacterInput.Action.lie_on_side, input.action);
    }
}

/// `direction`, along the game's ground, turned by `turn_rad` counterclockwise seen from above: y up, x goes to -z.
fn turnedInTheGame(direction: Vec, turn_rad: f32) Vec {
    const cosine: f32 = @cos(turn_rad);
    const sine: f32 = @sin(turn_rad);
    return vec(cosine * direction[0] + sine * direction[2], 0, cosine * direction[2] - sine * direction[0]);
}

test "robot_dynaflow_learner: the input in training is the input at play, to the bit (v10's 4.5)" {
    // Two characters carried by hand for 33 decisions, so that each has a path behind it, the second's reference turned
    // 0.7 rad and moved; a book of inputs, every frame's its own. A window whose characters are given every site, or
    // none, and the path behind, or not. Before it is acted, what a player's actor reads for each character where it
    // stands: its inputs its reference's - what the judge plays - and then given by hand, the one that plays the frame
    // the policy is to answer, the next where no site shows one and the sites' eighth where they do, turned with its
    // reference. The window's rows hold the first to the bit, and the second: to the bit for the character whose
    // reference is where its clip has it, and within a rounding for the one that turns.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    fleet.options.restarts_episodes = false;
    const clip: *const dance.Clip = fleet.clips[0];
    const inputs: []CharacterInput = try arena.alloc(CharacterInput, clip.frame_count);
    for (inputs, 0..) |*input, frame| {
        const way_rad: f32 = 0.37 * _f32(frame);
        const faces_its_way: bool = frame % 3 == 0;
        const action_index: u8 = @intCast(frame % 5);
        input.* = .{
            .velocity = vec(2 * @cos(way_rad), 0, 2 * @sin(way_rad)),
            .aim_direction = if (faces_its_way) null else vec(@sin(way_rad), 0, @cos(way_rad)),
            .action = @fromBackingInt(@intCast(action_index)),
        };
    }
    const book: dynaflow.InputBook = .{ .clips = &.{clip}, .inputs = &.{inputs} };
    _ = try carriedByHand(arena, fleet, 33);
    const turn_rad: f32 = 0.7;
    fleet.placements[1] = .{
        .turn_z = @sin(0.5 * turn_rad),
        .turn_w = @cos(0.5 * turn_rad),
        .offset_x = 0.4,
        .offset_y = -0.2,
    };
    const Learner: type = learner.Learner(zn_mlp);
    const actions: []f32 = try arena.alloc(f32, 2 * fleet.action_width);
    for ([_]bool{ false, true }) |gives_sites| {
        for ([_]bool{ false, true }) |gives_path| {
            var options: learner.Options = DanceLearning.options;
            options.input_book = book;
            options.draws = .{
                .mask_draw = if (gives_sites) .{ .none_given = 0, .every_given = 1 } else .{ .none_given = 1 },
                .input_draw = .{ .enabled = true, .path_behind = if (gives_path) 1 else 0 },
            };
            var pipe: compute_host.Compute(zn_mlp) = .initCpu();
            const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
            defer own.deinit();
            const width: usize = own.layout.condition_width;
            const sites_width: usize = dynaflow.conditionWidth(options.times_ahead);
            try expectEqual(sites_width + 22, width);
            const played: learner.ChunkActor.Played = .{
                .forward = &own.policy.host,
                .weights = own.policy.average,
                .rule = own.rule,
                .layout = own.layout,
                .sites = own.sites,
            };
            const frames_on: usize = if (gives_sites) 8 else 1;
            var asked: [2]CharacterInput = undefined;
            for (&asked, 0..) |*input, character| {
                input.* = inputs[fleet.frame[character] + frames_on];
            }
            asked[1].velocity = turnedInTheGame(asked[1].velocity, turn_rad);
            if (asked[1].aim_direction) |aim| {
                asked[1].aim_direction = turnedInTheGame(aim, turn_rad);
            }
            const sources = [_]learner.Inputs{ .{ .reference = book }, .{ .given = &asked } };
            const conditions: []f32 = try arena.alloc(f32, sources.len * 2 * width);
            for (sources, 0..) |source, source_index| {
                var player: learner.ChunkActor = try .init(arena, fleet, played, .{
                    .times_ahead = options.times_ahead,
                    .site_mask = if (gives_sites) dynaflow.every_site else dynaflow.no_site,
                    .inputs = source,
                    .path_behind = gives_path,
                });
                @memset(player.chunks, 0);
                for (0..2) |character| {
                    // This character alone draws a chunk: its condition is the actor's last.
                    @memset(player.places, 0);
                    player.places[character] = @intCast(own.layout.decisions);
                    const play: track.Actor = player.actor();
                    play.act(play.context, fleet, actions);
                    @memcpy(conditions[(2 * source_index + character) * width ..][0..width], player.condition);
                }
            }
            _ = try own.learnRound();
            const input_width: usize = own.layout.inputWidth();
            const condition_at: usize = own.layout.conditionAt();
            for (0..2) |chunk| {
                const character: usize = own.chunk_characters[chunk];
                const condition: []const f32 = own.rows[chunk * input_width + condition_at ..][0..width];
                try expectEqualSlices(f32, conditions[character * width ..][0..width], condition);
                const by_hand: []const f32 = conditions[(2 + character) * width ..][0..width];
                if (character == 0) {
                    try expectEqualSlices(f32, by_hand, condition);
                }
                for (by_hand, condition) |want, number| {
                    try expectApproxEqAbs(want, number, 1.0e-5);
                }
                // What was given, and nothing else.
                var any_site: bool = false;
                for (condition[0..sites_width]) |number| {
                    any_site = any_site or number != 0;
                }
                try expectEqual(gives_sites, any_site);
                const behind_numbers: []const f32 = condition[sites_width + character_input.number_count ..];
                const path_bit: f32 = if (gives_path) 1 else 0;
                try expectEqual(path_bit, behind_numbers[behind_numbers.len - 1]);
                try expectEqual(gives_path, @abs(behind_numbers[8]) + @abs(behind_numbers[9]) > 0.05);
            }
        }
    }
}

test "robot_dynaflow_learner: who will be told no site is known before the round, whoever rehearses too (v10's 4.5)" {
    // A learner that masks every site of two windows in five and rehearses three in five, half of those following:
    // before each of seven rounds it says which of its characters the window will tell no site; after it, the masks it
    // acted under and the rows it made say the same. Both answers come, and each at least once from a rehearsal, its
    // window's own draw saying otherwise.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const clip: *const dance.Clip = fleet.clips[0];
    var options: learner.Options = DanceLearning.options;
    options.regression_steps = 1;
    const inputs: []CharacterInput = try dynaflow.inputsOfClip(arena, fleet, clip, .dance);
    options.input_book = .{ .clips = &.{clip}, .inputs = &.{inputs} };
    options.draws = .{
        .mask_draw = .{ .none_given = 0.4, .every_given = 0.6 },
        .input_draw = .{ .enabled = true },
    };
    options.rehearsal = .{ .share = 0.6, .one_step_share = 1, .following_share = 0.5 };
    const Learner: type = learner.Learner(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *Learner = try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const sites_width: usize = dynaflow.conditionWidth(options.times_ahead);
    var counts: [2]u32 = @splat(0);
    var by_rehearsal: u32 = 0;
    var by_following: u32 = 0;
    for (0..7) |_| {
        const window_rng: zn.Rng = own.rng.split(0);
        var told_none: [2]bool = undefined;
        for (&told_none, 0..) |*is_told_none, character| {
            is_told_none.* = own.toldNoSite(character);
            const drawn: dynaflow.SiteMask =
                options.draws.siteMask(window_rng, own.window_number, @intCast(character));
            counts[@intFromBool(is_told_none.*)] += 1;
            by_rehearsal += @intFromBool(is_told_none.* and dynaflow.givesASite(drawn));
            by_following += @intFromBool(!is_told_none.* and !dynaflow.givesASite(drawn));
        }
        _ = try own.learnRound();
        for (0..2) |chunk| {
            const character: usize = own.chunk_characters[chunk];
            const mask: dynaflow.SiteMask = own.masks[character];
            try expectEqual(told_none[character], eql(bool, &mask, &dynaflow.no_site));
            const row: []const f32 = own.rows[chunk * own.layout.inputWidth() ..][0..own.layout.inputWidth()];
            var any_site: bool = false;
            for (row[own.layout.conditionAt()..][0..sites_width]) |number| {
                any_site = any_site or number != 0;
            }
            try expectEqual(!told_none[character], any_site);
        }
    }
    try expect(counts[0] > 0 and counts[1] > 0 and by_rehearsal > 0 and by_following > 0);
}

/// A ROUND WHOSE TWO CHARACTERS ARE ASKED TO STAND, THEN TO GO (the test below), told no site: what its walk back
/// found, each list a number or a row a decision and a character (`gradient.Window.rowOf`).
const AskedToGo = struct {
    const window_chunks: u32 = 4;
    const decision_count: usize = 3 * window_chunks;

    gradients: []const f32,
    /// Each row's share of its piece's objective: 1 at a piece's first decision.
    weights: []const f32,
    cut: []const bool,
    /// The decision each character was first told to go at, read from its chunks' rows.
    first_told: [2]usize,
    pieces_cut: u32,
    /// The action's numbers, a row's.
    width: usize,

    /// One round from the same start, the same policy and the same draws whatever is asked: a stand, then to go ahead
    /// at `speed`, from the second chunk of the first character (frame 127 of the dance; its episode begins at 120) and
    /// from the third of the second (313, of 300). Survival is not counted and nothing is clipped: either would mix
    /// what comes after into what came before. Memory: the arena's.
    fn learnOnce(
        arena: Allocator,
        objective: learner.Objective,
        speed: f32,
        cuts_at_new_input: bool,
    ) !?AskedToGo {
        var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, .input)) orelse return null;
        defer learning.deinit();
        const fleet: *track.Fleet = learning.fleet;
        const clip: *const dance.Clip = fleet.clips[0];
        const inputs: []CharacterInput = try arena.alloc(CharacterInput, clip.frame_count);
        for (inputs, 0..) |*input, frame| {
            const asks_to_go: bool = (frame > 126 and frame < 200) or frame > 312;
            input.* = .{ .velocity = if (asks_to_go) vec(0, 0, speed) else splat(0) };
        }
        var options: learner.Options = DanceLearning.options;
        options.window_chunks = window_chunks;
        options.regression_steps = 1;
        options.objective = objective;
        options.differentiates_penalties = objective == .kernels;
        options.counts_survival = false;
        options.clip_ratio = 1.0e9;
        options.input_book = .{ .clips = &.{clip}, .inputs = &.{inputs} };
        options.draws = .{
            .mask_draw = .{ .none_given = 1, .every_given = 0 },
            .input_draw = .{ .enabled = true },
        };
        options.cuts_at_new_input = cuts_at_new_input;
        var pipe: compute_host.Compute(zn_mlp) = .initCpu();
        const own: *learner.Learner(zn_mlp) =
            try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
        defer own.deinit();
        const measures: learner.RoundMeasures = try own.learnRound();
        try expectEqual(@as(u32, 2 * window_chunks), measures.chunks);
        const asked_at: usize = own.layout.conditionAt() + dynaflow.conditionWidth(options.times_ahead);
        var first_told: [2]usize = @splat(decision_count);
        for (0..measures.chunks) |chunk| {
            const row: []const f32 = own.rows[chunk * own.layout.inputWidth() ..][0..own.layout.inputWidth()];
            const is_told_to_go: bool = @abs(row[asked_at]) + @abs(row[asked_at + 1]) > 0.5;
            const first: *usize = &first_told[own.chunk_characters[chunk]];
            if (is_told_to_go) {
                first.* = @min(first.*, own.chunk_firsts[chunk]);
            }
        }
        return .{
            .gradients = try arena.dupe(f32, own.window.gradients),
            .weights = try arena.dupe(f32, own.window.tracking_weights),
            .cut = try arena.dupe(bool, own.window.cut),
            .first_told = first_told,
            .pieces_cut = measures.pieces_cut,
            .width = own.layout.action_width,
        };
    }

    /// The gradient in the choices of `character` at `decision`.
    fn gradientAt(
        asked: *const AskedToGo,
        decision: usize,
        character: usize,
    ) []const f32 {
        return asked.gradients[(decision * 2 + character) * asked.width ..][0..asked.width];
    }
};

test "robot_dynaflow_learner: told something new, he answers for it by no choice he made before (v10's 4.21)" {
    // The same round asked to go at 1 m/s and at 3, its walk back cut where he is told and not, scored by the chunk's
    // terms and by N4a's kernels: each has a choice's rate, which asks something of the choice before it. Cut, what his
    // earlier choices are taught is the same to the bit whichever comes; uncut, it is not: each was moved by what was
    // asked after it. The later choices differ either way. A cut stands before the chunk first told to go, and nowhere
    // else; the piece it begins counts from there.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    for ([2]learner.Objective{ .chunk_terms, .kernels }) |objective| {
        for ([2]bool{ true, false }) |cuts| {
            const walk: AskedToGo = (try AskedToGo.learnOnce(arena, objective, 1, cuts)) orelse
                return error.SkipZigTest;
            const run: AskedToGo = (try AskedToGo.learnOnce(arena, objective, 3, cuts)) orelse
                return error.SkipZigTest;
            try expectEqualDeep([2]usize{ 3, 6 }, walk.first_told);
            try expectEqualDeep(walk.first_told, run.first_told);
            try expectEqual(@as(u32, if (cuts) 2 else 0), walk.pieces_cut);
            for (walk.first_told, 0..) |first_told, character| {
                for (0..AskedToGo.decision_count) |decision| {
                    const is_before: bool = decision < first_told;
                    const is_taught_the_same: bool =
                        eql(f32, walk.gradientAt(decision, character), run.gradientAt(decision, character));
                    try expectEqual(cuts and is_before, is_taught_the_same);
                    const is_cut_here: bool = walk.cut[decision * 2 + character];
                    try expectEqual(cuts and decision + 1 == first_told, is_cut_here);
                }
                const weight_when_told: f32 = walk.weights[first_told * 2 + character];
                try expectEqual(cuts, weight_when_told == 1);
            }
        }
    }
}

test "robot_dynaflow_trainer: a policy told the input - its file says how it reads it, its player does (v10's 4.5)" {
    // A run whose recipe tells the input, one round of it, its judge playing a clip under its book's inputs. ITS
    // PLAYER's FILE, read with no kit: it reads the input and no order, on a fleet as the judge's - the heading
    // untilted, the path kept. The judge's actor and the player's, each on a judge's fleet of its own options, one
    // character asked to go and one to lie down: a second and a third of decisions, every action the same, to the bit -
    // and a player asked nothing acts otherwise from the first. A FILE THAT READS THE INPUT OTHERWISE - its heading
    // flattened, or silent about it - is no player's and no policy to start from. THE RECIPE: an order and an input at
    // once, or a share past 1, refused; steering judged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const model: *rbt.Model = &learning.task.imported.model;
    const clip: *const dance.Clip = learning.fleet.clips[0];
    const inputs: []CharacterInput = try dynaflow.inputsOfClip(arena, learning.fleet, clip, .dance);
    var shared: dynaflow_trainer.Shared = small_shared;
    shared.input_book = .{ .clips = &.{clip}, .inputs = &.{inputs} };
    const recipe: dynaflow_trainer.Recipe = .{
        .enabled = true,
        .command = .pose,
        .draws = .{ .input_draw = .{ .enabled = true } },
        .steering_rollouts = 2,
    };
    try expect(recipe.problem() == null);
    var told_twice: dynaflow_trainer.Recipe = recipe;
    told_twice.draws.order_draw.enabled = true;
    const not_both: []const u8 = told_twice.problem() orelse return error.TestUnexpectedResult;
    try expect(startsWith(u8, not_both, "learner.supertrack.dynaflow.draws: order_draw or input_draw"));
    var over_share: dynaflow_trainer.Recipe = recipe;
    over_share.draws.input_draw.path_behind = 1.5;
    const refused_share: []const u8 = over_share.problem() orelse return error.TestUnexpectedResult;
    try expect(startsWith(u8, refused_share, "learner.supertrack.dynaflow.draws.input_draw.path_behind:"));
    const Run: type = dynaflow_trainer.Run(zn_mlp);
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    var run: Run = (try Run.init(
        testing_allocator,
        &pipe,
        model,
        learning.fleet,
        learning.rule.normalizer,
        robot_geno.tracking_task,
        recipe,
        shared,
    )) orelse return error.TestUnexpectedResult;
    defer run.deinit();
    _ = try run.learnRound();
    const judged: dynaflow_trainer.ClipJudgement = try run.judgeClip(testing_allocator, arena, clip, 300);
    try expect(judged.whole.starts == 1 and judged.starts.starts > 1);
    const bytes: []u8 = try run.encodePlayer(testing_allocator);
    defer testing_allocator.free(bytes);
    var player: dynaflow_trainer.Player = try .read(testing_allocator, bytes);
    defer player.deinit(testing_allocator);
    try expect(player.readsInput() and !player.readsOrders());
    // Its play block is the second version's: a page built before there was an input refuses the file by it, rather
    // than play it as an order's.
    var play_shape: [2]u32 = undefined;
    try kit_mlp.NetworkFile.readShape(bytes, "dynaflow_play", &play_shape);
    try expectEqual([2]u32{ 2, 4 }, play_shape);
    try expect(!player.is_handed_its_motion);
    // HANDED MOST OF ITS MOTION, its flow times tracking's and every site told, it says so, from its player's file, a
    // third version, and from its run's own: a page follows with it as its judge does.
    const own_draws: dynaflow.WindowDraw = run.chunk_learner.options.draws;
    var handed_recipe: dynaflow_trainer.Recipe = recipe;
    handed_recipe.draws.time_draw = .{ .tracking_share = .{ .share = 0.8 } };
    handed_recipe.draws.mask_draw = .{ .none_given = 0.1, .every_given = 0.8 };
    run.chunk_learner.options.draws = handed_recipe.draws;
    const handed_bytes: []u8 = try run.encodePlayer(arena);
    run.chunk_learner.options.draws = own_draws;
    try kit_mlp.NetworkFile.readShape(handed_bytes, "dynaflow_play", &play_shape);
    try expectEqual([2]u32{ 3, 4 }, play_shape);
    const read_handed: dynaflow_trainer.Player = try .read(arena, handed_bytes);
    try expect(read_handed.is_handed_its_motion);
    const saved_bytes: []u8 = try run.encodePolicy(arena, 1.5);
    for ([_]dynaflow_trainer.Recipe{ recipe, handed_recipe }, [_]bool{ false, true }) |own_recipe, is_handed| {
        const saved: dynaflow_trainer.Player = try .readPolicy(arena, saved_bytes, own_recipe, false);
        try expectEqual(is_handed, saved.is_handed_its_motion);
    }
    // Half of its flow times tracking's, or half of its windows told every site, is not most.
    var half_handed: dynaflow.WindowDraw = handed_recipe.draws;
    half_handed.time_draw.tracking_share.share = 0.5;
    try expect(!half_handed.isHandedItsMotion());
    half_handed = handed_recipe.draws;
    half_handed.mask_draw.every_given = 0.5;
    try expect(!half_handed.isHandedItsMotion());
    const judge_options: track.Fleet.Options = run.judge_options;
    const player_options: track.Fleet.Options =
        player.fleetOptions(.{ .task = robot_geno.tracking_task, .body_names = judge_options.body_names });
    for ([_]track.Fleet.Options{ judge_options, player_options }) |options| {
        try expect(options.heading == .untilted and options.keeps_path);
    }
    // THE TWO ACTORS, and one asked nothing.
    const asked = [_]CharacterInput{ .{ .velocity = vec(1.2, 0, -0.5) }, .{ .action = .lie_on_back } };
    var judge_settings: learner.ActorSettings = dynaflow_trainer.actorSettings(recipe, run.chunk_learner.options);
    judge_settings.inputs = .{ .given = &asked };
    var player_settings: learner.ActorSettings = player.trackingSettings();
    player_settings.inputs = .{ .given = &asked };
    judge_settings.seed = 77;
    player_settings.seed = 77;
    var idle_settings: learner.ActorSettings = player_settings;
    idle_settings.inputs = .none;
    const starts = [_]usize{ 120, 240 };
    var judge_play: track.Judging = try .init(testing_allocator, model, clip, judge_options, &starts);
    defer judge_play.deinit();
    var player_play: track.Judging = try .init(testing_allocator, model, clip, player_options, &starts);
    defer player_play.deinit();
    var idle_play: track.Judging = try .init(testing_allocator, model, clip, player_options, &starts);
    defer idle_play.deinit();
    const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(player_options.body_names).?;
    var judge_actor: learner.ChunkActor = try .init(arena, judge_play.fleet, run.playedPolicy(), judge_settings);
    var player_actor: learner.ChunkActor = try .init(arena, player_play.fleet, player.played(sites), player_settings);
    var idle_actor: learner.ChunkActor = try .init(arena, idle_play.fleet, player.played(sites), idle_settings);
    _ = idle_play.advance(idle_actor.actor(), 1);
    for (0..40) |decision| {
        _ = judge_play.advance(judge_actor.actor(), 1);
        _ = player_play.advance(player_actor.actor(), 1);
        try expect(eql(u8, sliceAsBytes(judge_play.actions), sliceAsBytes(player_play.actions)));
        if (decision == 0) {
            const width: usize = player.layout.action_width;
            for (0..2) |character| {
                const acted: []const f32 = player_play.actions[character * width ..][0..width];
                try expect(!eql(f32, acted, idle_play.actions[character * width ..][0..width]));
            }
        }
    }
    // THE STEERING reaches it as its input: from the same pose and the same noises, a character sent at five speeds,
    // forward and back, none of them one a round's policy stays up at - and not every one of them falls alike.
    var fell_alike: bool = true;
    var first_seconds_up: ?f32 = null;
    for ([_]f32{ 1.2, -1.2, 10, -10, 40 }) |speed| {
        const steered: dynaflow_trainer.SteeringReading =
            (try run.judgeSteering(testing_allocator, arena, &.{clip}, 1, speed)).?;
        try expect(steered.seconds_up > 0);
        const seconds_up: f32 = first_seconds_up orelse steered.seconds_up;
        fell_alike = fell_alike and steered.seconds_up == seconds_up;
        first_seconds_up = seconds_up;
    }
    try expect(!fell_alike);
    // THE FILE's MEANING: the block's last number says the heading is read untilted.
    const policy_bytes: []u8 = try run.encodePolicy(testing_allocator, 1.5);
    defer testing_allocator.free(policy_bytes);
    try expect(try run.meaningProblem(testing_allocator, policy_bytes) == null);
    try run.readPolicy(testing_allocator, policy_bytes);
    const block_name: []const u8 = "dynaflow_input";
    for ([_]bool{ false, true }) |says_nothing| {
        for ([_][]const u8{ bytes, policy_bytes }, 0..) |written, file| {
            const altered: []u8 = try arena.dupe(u8, written);
            const name_at: usize = std.mem.find(u8, altered, block_name).?;
            const heading_at: usize = name_at + block_name.len + 4 * (1 + 2 + 1 + 4);
            const heading_bits: u32 = readInt(u32, altered[heading_at..][0..4], .little);
            try expectEqual(@as(f32, 1), @as(f32, @bitCast(heading_bits)));
            if (says_nothing) {
                altered[name_at] = 'x';
            } else {
                @memset(altered[heading_at..][0..4], 0);
            }
            const is_a_player: bool = file == 0;
            if (is_a_player) {
                try expectError(error.PlayerRefused, dynaflow_trainer.Player.read(testing_allocator, altered));
            } else {
                const difference: []const u8 = (try run.meaningProblem(testing_allocator, altered)).?;
                try expect(startsWith(u8, difference, "what it is told after its sites"));
                try expectError(error.PolicyMeaningDiffers, run.readPolicy(testing_allocator, altered));
            }
        }
    }
}

test "robot_course: a policy is read the same on one thread and on four, whoever leads (v10's section 7)" {
    // Four pieces of the dance, three seconds each, as minutes a player asked: what he asked is a wild stick's. A
    // policy nobody trained falls in them, so each way reads falls, and each character is watched to his fall or the
    // end.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var learning: DanceLearning = (try DanceLearning.initTold(arena, .pose, 600, 1, .input)) orelse
        return error.SkipZigTest;
    defer learning.deinit();
    const fleet: *track.Fleet = learning.fleet;
    const dance_clip: *const dance.Clip = fleet.clips[0];
    const count: usize = 4;
    const frame_count: usize = 182;
    var clips: [count]dance.Clip = undefined;
    var pointers: [count]*const dance.Clip = undefined;
    var inputs: [count][]CharacterInput = undefined;
    for (&clips, &pointers, &inputs, 0..) |*clip, *pointer, *asked, character| {
        clip.* = dance_clip.*;
        clip.frame_count = frame_count;
        clip.targets = dance_clip.targets[(60 + 100 * character) * dance_clip.nq ..][0 .. frame_count * dance_clip.nq];
        pointer.* = clip;
        asked.* = try arena.alloc(CharacterInput, frame_count);
        robot_course.Stick.wild.askInto(@intCast(character), 6, asked.*);
    }
    // What a leader who begins again from him goes on with: motion matching on the repository's captures, or an
    // imaginer nobody taught, who goes on as his body went.
    const leaders: *robot_stream.TestStage = try .init(testing_allocator);
    defer leaders.deinit(testing_allocator);
    var imaginer: robot_imaginer.Imaginer = try .initUntaught(testing_allocator, &leaders.stage);
    defer imaginer.deinit();
    const minutes: robot_course.Minutes = .{
        .gpa = arena,
        .stage = &leaders.stage,
        .stick = .wild,
        .clips = &clips,
        .pointers = &pointers,
        .inputs = &inputs,
    };
    var options: learner.Options = DanceLearning.options;
    options.input_book = .{ .clips = &.{dance_clip}, .inputs = &.{
        try dynaflow.inputsOfClip(arena, fleet, dance_clip, .dance),
    } };
    options.draws = .{ .input_draw = .{ .enabled = true } };
    var pipe: compute_host.Compute(zn_mlp) = .initCpu();
    const own: *learner.Learner(zn_mlp) =
        try .init(testing_allocator, &pipe, fleet, learning.rule, learning.sites, options);
    defer own.deinit();
    const judged: robot_course.Judged = .{
        .model = fleet.m,
        .options = dynaflow.AfterSites.fleetOptions(.input, .{
            .task = robot_geno.tracking_task,
            .body_names = fleet.options.body_names,
            .limb_stiffness = true,
            .decide_every = 2,
            .command = .pose,
            .rotation_boxes = fleet.rotation_boxes,
        }),
        .played = .{
            .forward = &own.policy.host,
            .weights = own.policy.average,
            .rule = own.rule,
            .layout = own.layout,
            .sites = own.sites,
        },
        .following = .{ .times_ahead = options.times_ahead },
        .from_noise = .{ .times_ahead = options.times_ahead, .sampler = .{ .start_time = 0 } },
        .alone = .{ .times_ahead = options.times_ahead, .site_mask = dynaflow.no_site },
        .imaginer = &imaginer,
        // By his place alone, to begin with: each other rule by itself, below.
        .together = .{ .begins_again_apart_metres = inf(f32), .saves_himself_apart_metres = inf(f32) },
    };
    var threaded: Io.Threaded = .init(testing_allocator, .{});
    defer threaded.deinit();
    const gpa: Allocator = testing_allocator;
    const four: robot_course.Threads = .{ .count = 4, .io = threaded.io() };
    for (std.enums.values(robot_course.Way)) |way| {
        const by_one: robot_course.Reading = try robot_course.judge(gpa, judged, &minutes, way, null, .{}, null);
        const by_four: robot_course.Reading = try robot_course.judge(gpa, judged, &minutes, way, null, four, null);
        try expectEqualDeep(by_one, by_four);
        try expectEqual(@as(u32, count), by_one.characters);
        try expect(by_one.fell > 0);
        try expect(by_one.seconds_watched > 0.5 and by_one.seconds_watched < 12.1);
        // How he goes is read of him and of motion matching, whoever leads him.
        try expect(by_one.gait.seconds_on_toes > 0 and by_one.matched_gait.seconds_on_toes > 0);
        try expect(by_one.matched_gait.metres_slid != by_one.gait.metres_slid);
        // Shoved, he reads otherwise.
        const shove: robot_course.Shove = .{ .at_seconds = 0.1, .up_again_seconds = 0.1 };
        const shoved: robot_course.Reading = try robot_course.judge(gpa, judged, &minutes, way, shove, four, null);
        try expect(shoved.seconds_watched != by_one.seconds_watched);

        // Kept to be watched, he reads the same; and what is kept is his: up as he begins, down or bent over where his
        // fall was read in. Behind a leader who goes on without him his minute ends there; the others are seen to its
        // end.
        const body_count: usize = fleet.m.body_count;
        const decide_every: usize = judged.options.decide_every;
        const recording: robot_course.Recording = try .init(arena, &minutes, body_count, decide_every);
        const watched: robot_course.Reading =
            try robot_course.judge(gpa, judged, &minutes, way, null, four, &recording);
        try expectEqualDeep(by_one, watched);
        const head: usize = (try track.headBody(judged.options.task.head_body, judged.options.body_names)).?;
        var fell: u32 = 0;
        for (recording.characters, &clips, 0..) |recorded, *clip, character| {
            const fell_at: usize = recorded.fell_at orelse continue;
            fell += 1;
            const standing_height: f32 = recorded.own[head][2];
            const height_as_he_fell: f32 = recorded.own[fell_at * body_count + head][2];
            try expect(standing_height > 1);
            try expect(height_as_he_fell < 0.9 * standing_height);
            // The decision that ends a minute is read by nobody, and kept by nobody.
            const whole_minute: usize = (frame_count - 1 - robot_stream.SlotShape.present) / decide_every;
            const kept: usize = if (way == .following) fell_at + 1 else whole_minute - 1;
            try expectEqual(kept, recorded.moment_count);
            // Motion matching's bodies are its own frame's, and what was asked is asked there.
            const is_the_minutes_own: bool = way == .following or way == .alone;
            if (is_the_minutes_own) {
                const frame: usize = robot_stream.SlotShape.present + decide_every * (fell_at + 1);
                const root: Vec = recorded.matched[fell_at * body_count + fleet.root];
                const place: []const f32 = clip.targets[frame * clip.nq ..][0..3];
                try expectEqualDeep([3]f32{ place[0], place[1], place[2] }, [3]f32{ root[0], root[1], root[2] });
                try expectEqualDeep(inputs[character][frame], recorded.inputs[fell_at]);
            }
        }
        try expectEqual(by_one.fell, fell);

        // A leader begins again from him whenever he is half a metre off - and from one who follows from noise after 33
        // decisions at the latest - and is where he is a decision later; nobody else does. What is read of it ends with
        // his fall.
        const begins_on_the_clock: bool = way == .from_noise;
        if (way == .answered or way == .imagined or begins_on_the_clock) {
            var times_off: u32 = 0;
            var times_due: u32 = 0;
            var times_read: u32 = 0;
            for (recording.characters) |recorded| {
                var begins_again: bool = false;
                var led_for: u32 = 0;
                const read_moments: usize = recorded.fell_at orelse recorded.moment_count;
                for (0..recorded.moment_count) |moment| {
                    const root: usize = moment * body_count + fleet.root;
                    const apart: Vec = recorded.own[root] - recorded.matched[root];
                    const metres_apart: f32 = length3(vec(apart[0], apart[1], 0));
                    if (begins_again) {
                        // On his feet, his very place; from the floor, the way up that fits him may begin beside it. An
                        // imaginer of zeros goes on as his chest does, whatever his hips do as he falls.
                        const is_his_very_place: bool = moment <= read_moments and way != .imagined;
                        const farthest: f32 = if (is_his_very_place) 0.005 else 0.05;
                        try expect(metres_apart < farthest);
                        led_for = 0;
                    }
                    led_for += 1;
                    const is_off: bool = metres_apart > 0.5;
                    const is_due: bool = begins_on_the_clock and !is_off and led_for == 33;
                    times_off += @intFromBool(is_off);
                    times_due += @intFromBool(is_due);
                    begins_again = is_off or is_due;
                    times_read += @intFromBool(begins_again and moment < read_moments);
                }
            }
            try expect(times_off > 0 and (times_due > 0) == begins_on_the_clock);
            try expectEqual(times_read, by_one.answers);
        } else {
            try expectEqual(@as(u32, 0), by_one.answers);
        }
    }

    // NEARER, WHERE THE JUDGEMENT ASKS SO: a leader who begins again a fifth of a metre off does it more often.
    var nearer: robot_course.Judged = judged;
    nearer.together.begins_again_metres = 0.2;
    const seldom: robot_course.Reading = try robot_course.judge(gpa, judged, &minutes, .answered, null, four, null);
    const often: robot_course.Reading = try robot_course.judge(gpa, nearer, &minutes, .answered, null, four, null);
    try expect(often.answers > seldom.answers);

    // OR WHERE HIS POSE HAS LEFT ITS, at whatever place: once a third of a second is over, for one whose pose is never
    // quite the same. And there he may save himself instead: he does from his second decision on, and falls otherwise.
    var apart: robot_course.Judged = judged;
    apart.together.begins_again_apart_metres = 1.0e-4;
    const at_every_chance: robot_course.Reading =
        try robot_course.judge(gpa, apart, &minutes, .answered, null, four, null);
    try expect(at_every_chance.answers > 2 * seldom.answers);
    try expectEqual(@as(f64, 0), seldom.seconds_saving_himself);
    var careful: robot_course.Judged = judged;
    careful.together.saves_himself_apart_metres = 1.0e-4;
    const saved: robot_course.Reading = try robot_course.judge(gpa, careful, &minutes, .answered, null, four, null);
    try expect(saved.seconds_saving_himself > 0.8 * saved.seconds_watched);
    try expect(!std.meta.eql(saved.bodies_apart, seldom.bodies_apart));
    // How he does it is the judgement's to say; where it says nothing, as he follows from noise.
    var told_how: robot_course.Judged = careful;
    told_how.saving = judged.following;
    var told_nothing: robot_course.Judged = careful;
    told_nothing.from_noise = judged.following;
    const as_told: robot_course.Reading = try robot_course.judge(gpa, told_how, &minutes, .answered, null, four, null);
    const by_default: robot_course.Reading =
        try robot_course.judge(gpa, told_nothing, &minutes, .answered, null, four, null);
    try expect(as_told.seconds_saving_himself > 0.8 * as_told.seconds_watched);
    try expect(!std.meta.eql(as_told.bodies_apart, saved.bodies_apart));
    try expect(std.meta.eql(as_told.bodies_apart, by_default.bodies_apart));
    const from_noise_anyway: robot_course.Reading =
        try robot_course.judge(gpa, careful, &minutes, .from_noise, null, four, null);
    try expectEqual(@as(f64, 0), from_noise_anyway.seconds_saving_himself);

    // A LEADER WHO GIVES WAY TO HIM is nearer him all along: one that goes over to him at once is never half a metre
    // off, and begins again for nobody. (Measured: 8 and 9 cm of the 17 and 15, the falling body's own way a decision.)
    var gives_way: robot_course.Judged = judged;
    gives_way.together.gives_way_seconds = 0.02;
    for ([_]robot_course.Way{ .answered, .imagined }) |way| {
        const kept_place: robot_course.Reading = try robot_course.judge(gpa, judged, &minutes, way, null, four, null);
        const gave_way: robot_course.Reading = try robot_course.judge(gpa, gives_way, &minutes, way, null, four, null);
        try expect(kept_place.answers > 0);
        try expectEqual(@as(u32, 0), gave_way.answers);
        try expect(gave_way.root_apart.median() < 0.7 * kept_place.root_apart.median());
    }

    // SHOVED TO THE FLOOR HE IS LED UP, by a leader who would never begin again for having lost him: from where he lies
    // once he does, and four seconds later once more - nobody taught him to stand. Six seconds and a half of the dance.
    const long_count: usize = robot_stream.SlotShape.present + 1 + 13 * 30;
    var long_clip: [1]dance.Clip = .{dance_clip.*};
    long_clip[0].frame_count = long_count;
    long_clip[0].targets = dance_clip.targets[60 * dance_clip.nq ..][0 .. long_count * dance_clip.nq];
    var long_pointer: [1]*const dance.Clip = .{&long_clip[0]};
    var long_inputs: [1][]CharacterInput = .{try arena.alloc(CharacterInput, long_count)};
    @memset(long_inputs[0], .{});
    const long_minute: robot_course.Minutes = .{
        .gpa = arena,
        .stage = &leaders.stage,
        .stick = .standing,
        .clips = &long_clip,
        .pointers = &long_pointer,
        .inputs = &long_inputs,
    };
    var never_lost: robot_course.Judged = judged;
    never_lost.together.begins_again_metres = 100;
    var to_the_floor: robot_course.Shove = .to_the_floor;
    to_the_floor.at_seconds = 0.1;
    to_the_floor.up_again_seconds = 60;
    const led_up: robot_course.Reading =
        try robot_course.judge(gpa, never_lost, &long_minute, .answered, to_the_floor, .{}, null);
    try expectEqual([4]u32{ 1, 0, 0, 2 }, [4]u32{ led_up.floored, led_up.got_up, led_up.fell, led_up.answers });
    try expectEqual([2]u32{ 1, 0 }, [2]u32{ led_up.shoved, led_up.came_back });
    const unshoved: robot_course.Reading =
        try robot_course.judge(gpa, never_lost, &long_minute, .answered, null, .{}, null);
    try expectEqual([2]u32{ 0, 0 }, [2]u32{ unshoved.floored, unshoved.answers });
    try expectEqual(@as(u32, 0), unshoved.shoved);
}
