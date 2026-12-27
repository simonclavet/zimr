//! robotgpu_tests.zig - the tests of robotgpu.zig, a test-fast root importing it by path. Every test takes its counts
//! from three real robots (`Fixtures`), and packing is checked through the accessors the kernels use, on the CPU
//! twin's own arenas.

const std = @import("std");
const Random = std.Random;
const robot = @import("robot");
const zm = @import("zm");
/// The MJCF importer, as a module: its own tests stay in its own roots.
const robot_import = @import("robot_import");
const robotgpu = @import("robotgpu.zig");
const report = robot_import.report;
const kuka = @import("tests/fixtures/robot/kuka_iiwa.zig");
const sites_and_activations_arm = @import("tests/fixtures/robot/sites_and_activations_arm.zig");
/// The three robots the counts come from: MuJoCo's humanoid, Geno and the Go1 (`test_assets` in build.zig).
const assets = @import("assets");

const Allocator = std.mem.Allocator;
const Wyhash = std.hash.Wyhash;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const sliceAsBytes = std.mem.sliceAsBytes;
const sortSlice = std.mem.sort;
const vec = zm.vec;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _f64 = zm._f64;
const DefaultPrng = Random.DefaultPrng;
const pi = zm.pi;
const sinTurns = zm.sinTurns;
const length3 = zm.length3;
const _i32 = zm._i32;
const _u32 = zm._u32;

/// THE SIMPLE MODELS, each isolating one mechanism of the step: a single pendulum (one hinge), a double pendulum (a
/// hinge whose axis the first one's motion carries), a free body (a box with a free joint, an asymmetric inertia
/// tumbling under gravity - the quaternion turned by its angular velocity), and a ball chain (three ball joints).
const single_pendulum_xml =
    \\<mujoco><worldbody>
    \\  <body pos="0 0 1">
    \\    <joint type="hinge" axis="0 1 0"/>
    \\    <geom type="sphere" size=".1" pos="0 0 -.5"/>
    \\  </body>
    \\</worldbody></mujoco>
;
const double_pendulum_xml =
    \\<mujoco><worldbody>
    \\  <body pos="0 0 2">
    \\    <joint type="hinge" axis="0 1 0"/>
    \\    <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".05"/>
    \\    <body pos="0 0 -.5">
    \\      <joint type="hinge" axis="1 0 0"/>
    \\      <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".05"/>
    \\    </body>
    \\  </body>
    \\</worldbody></mujoco>
;
const free_body_xml =
    \\<mujoco><worldbody>
    \\  <body pos="0 0 1">
    \\    <joint type="free"/>
    \\    <geom type="box" size=".1 .2 .3"/>
    \\  </body>
    \\</worldbody></mujoco>
;
const ball_chain_xml =
    \\<mujoco><worldbody>
    \\  <body pos="0 0 2">
    \\    <joint type="ball"/>
    \\    <geom type="capsule" fromto="0 0 0 .3 0 -.3" size=".05"/>
    \\    <body pos=".3 0 -.3">
    \\      <joint type="ball"/>
    \\      <geom type="capsule" fromto="0 0 0 0 .3 -.3" size=".05"/>
    \\      <body pos="0 .3 -.3">
    \\        <joint type="ball"/>
    \\        <geom type="box" size=".05 .1 .15"/>
    \\      </body>
    \\    </body>
    \\  </body>
    \\</worldbody></mujoco>
;

/// A SPRUNG CHAIN, for the passive forces' backward (nablamimic's N3b): a slide and a hinge, each with a spring and a
/// damper, then a damped ball - every branch of `robot.passiveForcesBackwardLanes`, which Geno's balls never reach.
const sprung_chain_xml =
    \\<mujoco><worldbody>
    \\  <body pos="0 0 1">
    \\    <joint type="slide" axis="1 0 0" stiffness="30" damping="0.7"/>
    \\    <geom type="box" size=".1 .1 .1"/>
    \\    <body pos="0 0 .2">
    \\      <joint type="hinge" axis="0 1 0" stiffness="12" damping="0.3"/>
    \\      <geom type="capsule" fromto="0 0 0 0 0 .5" size=".05"/>
    \\      <body pos="0 0 .5">
    \\        <joint type="ball" damping="0.2"/>
    \\        <geom type="sphere" size=".05"/>
    \\      </body>
    \\    </body>
    \\  </body>
    \\</worldbody></mujoco>
;

/// A robot from an MJCF fixture, through the importer the robot family uses.
fn modelFromMjcf(gpa: Allocator, source: []const u8) !robot_import.Imported {
    const options: robot.Options = .{
        .max_contacts = 128,
        .timestep = 1.0 / 500.0,
        .gravity = vec(0, 0, -9.81),
    };
    return robot_import.importSource(gpa, source, options);
}

/// THE TWIN, RUN DIRECTLY (`robotgpu.CpuTwin`): a model's worlds in the twin's own arenas, each kernel called once per
/// invocation, in order.
const Twin = robotgpu.CpuTwin;

/// THE THREE ROBOTS every test takes its counts from, each built from its own file: the KUKA iiwa (its spec, seven
/// hinges on one chain), a MuJoCo humanoid and Geno (their MJCF, through the importer).
const Fixtures = struct {
    kuka: robot.Model,
    humanoid: robot_import.Imported,
    geno: robot_import.Imported,

    fn load(gpa: Allocator) !Fixtures {
        var kuka_model: robot.Model = try kuka.Model.build(gpa);
        errdefer kuka_model.deinit();
        var humanoid: robot_import.Imported = try modelFromMjcf(gpa, assets.humanoid_xml.bytes());
        errdefer humanoid.deinit();
        const geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
        const fixtures: Fixtures = .{ .kuka = kuka_model, .humanoid = humanoid, .geno = geno };
        return fixtures;
    }

    fn deinit(fixtures: *Fixtures) void {
        fixtures.kuka.deinit();
        fixtures.humanoid.deinit();
        fixtures.geno.deinit();
    }

    /// The three models, the KUKA first.
    fn models(fixtures: *const Fixtures) [3]*const robot.Model {
        const all: [3]*const robot.Model = .{ &fixtures.kuka, &fixtures.humanoid.model, &fixtures.geno.model };
        return all;
    }
};

/// One array's numbers in its arena, from `start` up to `end`, for the overlap checks.
const Span = struct {
    start: u64,
    end: u64,

    fn before(_: void, left: Span, right: Span) bool {
        return left.start < right.start;
    }
};

/// Every span 4-float aligned, inside `capacity`, and clear of the others.
fn expectSpansFit(spans: []Span, capacity: u64) !void {
    for (spans) |span| {
        try expect(span.start % 4 == 0);
        try expect(span.end <= capacity);
    }
    sortSlice(Span, spans, {}, Span.before);
    for (spans[0 .. spans.len - 1], spans[1..]) |earlier, later| {
        try expect(earlier.end <= later.start);
    }
}

/// ONE ARENA'S LAYOUT: every array's stride a multiple of four holding its live numbers, and every array's blocks -
/// one per world for a per-world array, one for a model table - aligned, inside the arena's `capacity` and clear of
/// the other arrays' blocks.
fn expectArenaLayout(
    comptime ArenaLayout: type,
    arena_layout: ArenaLayout,
    nworld: u32,
    capacity: u64,
) !void {
    const array_names: []const [:0]const u8 = @typeInfo(ArenaLayout).@"struct".field_names;
    var spans: [array_names.len]Span = undefined;
    inline for (array_names, 0..) |array_name, index| {
        const ArrayType: type = @FieldType(ArenaLayout, array_name);
        const array: ArrayType = @field(arena_layout, array_name);
        try expect(array.stride % 4 == 0);
        try expect(array.stride >= array.count);
        const copies: u64 = if (ArrayType.per_world) nworld else 1;
        const end: u64 = @as(u64, array.offset) + @as(u64, array.stride) * copies;
        spans[index] = .{ .start = array.offset, .end = end };
    }
    try expectSpansFit(&spans, capacity);
}

test "robotgpu: every array is aligned, inside its arena and clear of the others" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const capacities: robotgpu.Capacities = .{};
    for (fixtures.models()) |model| {
        const counts: robotgpu.Counts = robotgpu.countsOf(model, 64);
        const layout: robotgpu.Layout = try robotgpu.layoutFor(counts, capacities);
        try expectArenaLayout(robotgpu.WorldStateLayout, layout.world_f, counts.world_count, capacities.world_f);
        try expectArenaLayout(robotgpu.WorldIntegersLayout, layout.world_u, counts.world_count, capacities.world_u);
        try expectArenaLayout(robotgpu.ModelTablesLayout, layout.model_u, counts.world_count, capacities.model_u);
        try expectArenaLayout(robotgpu.ModelConstantsLayout, layout.model_f, counts.world_count, capacities.model_f);
    }
}

test "robotgpu: an arena too small for its arrays is refused by the arena's name" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const geno: robotgpu.Counts = robotgpu.countsOf(&fixtures.geno.model, 64);
    try expectError(robotgpu.LayoutError.WorldStateTooSmall, robotgpu.layoutFor(geno, .{ .world_f = 1000 }));
    try expectError(robotgpu.LayoutError.WorldIntegersTooSmall, robotgpu.layoutFor(geno, .{ .world_u = 10 }));
    // Geno has no limited joint, so no limit rows: the KUKA, whose seven joints all have ranges, fills `efc_f`.
    const kuka_counts: robotgpu.Counts = robotgpu.countsOf(&fixtures.kuka, 64);
    try expectError(robotgpu.LayoutError.ConstraintRowsTooSmall, robotgpu.layoutFor(kuka_counts, .{ .efc_f = 10 }));
    try expectError(robotgpu.LayoutError.ModelTablesTooSmall, robotgpu.layoutFor(geno, .{ .model_u = 10 }));
    try expectError(robotgpu.LayoutError.ModelConstantsTooSmall, robotgpu.layoutFor(geno, .{ .model_f = 10 }));
}

/// THE TRAINER's ARENA LENGTHS, in its two builds (build.zig's `addGenoTrainer`): a desktop GPU's, and the portable
/// ones every device binds - imported by path beside the tests' own lengths, which this module names `robotgpu_sizes`.
/// Only their numbers are read here, as a layout's capacities.
const desktop_trainer_sizes = @import("robotgpu_sizes.zig");
const portable_trainer_sizes = @import("robotgpu_sizes_portable.zig");

/// A file of arena lengths as the capacities a layout is checked against (`robotgpu.layoutFor`).
fn capacitiesOf(comptime sizes_file: type) robotgpu.Capacities {
    const capacities: robotgpu.Capacities = .{
        .world_f = sizes_file.world_f,
        .world_u = sizes_file.world_u,
        .efc_f = sizes_file.efc_f,
        .model_u = sizes_file.model_u,
        .model_f = sizes_file.model_f,
        .io = sizes_file.io,
    };
    return capacities;
}

/// THE TRAINER's RUN as its simulator counts it: `worlds` worlds of Geno and the run's clips - the minute of motion
/// with every variant a run takes (`robot_lab.ClipVariants`: each clip's mirror image, and two speeds beside each),
/// 24 clips of 22,192 frames as the trainer's start line counts them - every frame observed and judged, and the most
/// curriculum bins a curriculum can cut, one a frame. The counts are set from those totals, as `countsWithClips` sets
/// them: a layout reads nothing else of a clip.
fn trainerRunCounts(geno: *const robot.Model, worlds: u32) robotgpu.Counts {
    const run_clip_count: u32 = 24;
    const run_frame_count: u32 = 22_192;
    var counts: robotgpu.Counts = robotgpu.countsOf(geno, worlds);
    counts.clip_count = run_clip_count;
    counts.clip_frame_total = run_frame_count;
    counts.reference_feature_frames = run_frame_count;
    counts.curriculum_bin_total = run_frame_count;
    return counts;
}

/// That every arena of `build`'s capacities holds `counts` - or, said with the build's name, the arena that refuses
/// them.
fn expectArenasHold(
    build: []const u8,
    counts: robotgpu.Counts,
    capacities: robotgpu.Capacities,
) !void {
    _ = robotgpu.layoutFor(counts, capacities) catch |refusal| {
        std.log.warn("the {s} trainer's arenas refuse its run: {s}", .{ build, @errorName(refusal) });
        return refusal;
    };
}

test "robotgpu: the trainer's arenas hold its run - Geno and the minute with every variant, in either build" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const geno: *const robot.Model = &fixtures.geno.model;
    // A desktop GPU's build: 2,048 worlds - the first night's 1,536 (1,024 characters, the teacher's 512 candidates)
    // with room.
    const desktop_counts: robotgpu.Counts = trainerRunCounts(geno, 2048);
    try expectArenasHold("desktop", desktop_counts, capacitiesOf(desktop_trainer_sizes));
    // The portable build: 1,024 worlds, every arena within the 128 MB one storage binding holds on every device.
    const portable_counts: robotgpu.Counts = trainerRunCounts(geno, 1024);
    try expectArenasHold("portable", portable_counts, capacitiesOf(portable_trainer_sizes));
    const binding_bytes: u64 = 128 << 20;
    inline for (@typeInfo(robotgpu.Buffers).@"struct".field_names) |arena_name| {
        const arena_length: u64 = @field(portable_trainer_sizes, arena_name);
        const element_bytes: u64 = @sizeOf(std.meta.Elem(@FieldType(robotgpu.Buffers, arena_name)));
        const arena_bytes: u64 = arena_length * element_bytes;
        const within_binding: bool = arena_bytes <= binding_bytes;
        if (!within_binding) {
            std.log.warn("the portable trainer's {s} is {d} bytes; one binding holds {d}", .{
                arena_name,
                arena_bytes,
                binding_bytes,
            });
        }
        try expect(within_binding);
    }
}

test "robotgpu: the actuators are packed as robot.zig has them, each dof's actuators in actuator order" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    // The arm's actuators carry every activation kind, one of them none.
    var arm_model: robot.Model = try sites_and_activations_arm.Model.build(testing_allocator);
    defer arm_model.deinit();
    const models = [_]*const robot.Model{ &fixtures.kuka, &fixtures.humanoid.model, &fixtures.geno.model, &arm_model };
    var actuators_seen: u32 = 0;
    for (models) |model| {
        const twin: Twin = try .init(model, 4);
        const tables: robotgpu.ModelTablesLayout = twin.layout.model_u;
        const constants: robotgpu.ModelConstantsLayout = twin.layout.model_f;
        var actuator: u32 = 0;
        while (actuator < model.actuator_count) : (actuator += 1) {
            try expectEqual(model.actuator_target[actuator], tables.actuator_target.load(actuator));
            try expectEqual(model.actuator_activation_index[actuator], tables.actuator_activation_index.load(actuator));
            const dynamics: robot.Activation = model.actuator_activation_dynamics[actuator];
            const dynamics_number: u32 = @backingInt(robotgpu.activationDynamicsOf(dynamics));
            try expectEqual(dynamics_number, tables.actuator_dynamics.load(actuator));
            try expectEqual(model.actuator_gain[actuator], constants.actuator_gain.load(actuator));
            const control_limited: u32 = @intFromBool(model.actuator_control_range[actuator] != null);
            try expectEqual(control_limited, tables.actuator_control_limited.load(actuator));
            actuators_seen += 1;
        }
        // Every joint actuator listed exactly once, under its dof, in actuator order.
        var listed: u32 = 0;
        var dof: u32 = 0;
        while (dof < model.dof_count) : (dof += 1) {
            const first: u32 = tables.dof_first_actuator.load(dof);
            const count: u32 = tables.dof_actuator_count.load(dof);
            try expectEqual(listed, first);
            var previous: ?u32 = null;
            var entry: u32 = first;
            while (entry < first + count) : (entry += 1) {
                const listed_actuator: u32 = tables.dof_actuators.load(entry);
                try expectEqual(dof, model.actuator_dof[listed_actuator]);
                if (previous) |earlier| {
                    try expect(earlier < listed_actuator);
                }
                previous = listed_actuator;
            }
            listed += count;
        }
    }
    // The fixtures between them have actuators, or this test would pass on nothing.
    try expect(actuators_seen > 0);
}

test "robotgpu: the limited joints are packed in joint order, two candidate ends each, a row for each end" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const models = [_]*const robot.Model{ &fixtures.kuka, &fixtures.humanoid.model, &fixtures.geno.model };
    var limited_joints_seen: u32 = 0;
    for (models) |model| {
        const twin: Twin = try .init(model, 4);
        const tables: robotgpu.ModelTablesLayout = twin.layout.model_u;
        // Every joint with a range listed once, in joint order, and no other joint: candidate c is then the lower end
        // (c even) or the upper end (c odd) of the joint listed at c / 2, robot.zig's own order for its limit rows.
        var listed_count: u32 = 0;
        for (model.joint_range, 0..) |range, joint| {
            if (range == null) {
                continue;
            }
            const joint_index: u32 = @intCast(joint);
            try expectEqual(joint_index, tables.limited_joints.load(listed_count));
            listed_count += 1;
        }
        try expectEqual(listed_count, twin.counts.limited_joint_count);
        try expectEqual(2 * listed_count, twin.counts.limit_candidate_count);
        // The device's rows hold both ends of every limited joint - every limit row a world can need.
        // A row for each candidate end, and four for each floor slot - a contact's friction pyramid.
        try expectEqual(2 * listed_count + 4 * twin.counts.floor_slot_count, twin.counts.constraint_capacity);
        limited_joints_seen += listed_count;
    }
    // The fixtures between them have limited joints, or this test would pass on nothing.
    try expect(limited_joints_seen > 0);
}

/// THE LIMIT TESTS' POSE of world `world`, into `joint_positions_out` (one number per coordinate): the reference pose,
/// then every limited joint placed at one of five places along its range - chosen by world and joint, so that across
/// five worlds every joint visits every place, and every kind of candidate occurs at both ends:
///
///     past the lower end         a lower row, its violation below minus the margin
///     inside the lower margin    a lower row, its violation between minus the margin and zero
///     free, mid-range            no row
///     inside the upper margin    an upper row
///     past the upper end         an upper row, past the end
fn limitTestPose(model: *const robot.Model, world: u32, joint_positions_out: []f32) void {
    @memcpy(joint_positions_out, model.reference_joint_positions);
    for (model.joint_range, 0..) |range_or_none, joint| {
        const range: [2]f32 = range_or_none orelse continue;
        const lower_end: f32 = range[0];
        const upper_end: f32 = range[1];
        const margin: f32 = model.joint_limit_margin[joint];
        const places = [_]f32{
            lower_end - 0.02,
            lower_end + 0.5 * margin,
            0.5 * (lower_end + upper_end),
            upper_end - 0.5 * margin,
            upper_end + 0.03,
        };
        const place_index: usize = (world + joint) % places.len;
        const coordinate: u32 = model.joint_first_coordinate[joint];
        joint_positions_out[coordinate] = places[place_index];
    }
}

test "robotgpu: the limit rows on the twin are robot.zig's, bit for bit - which ends, in what order, how far inside" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // The KUKA's seven joints all have ranges. A margin on each, so an end inside its margin but not yet passed occurs
    // too - with a margin of zero, an end becomes a row only once the joint is past it.
    const model: *robot.Model = &fixtures.kuka;
    for (model.joint_range, model.joint_limit_margin) |range, *margin| {
        if (range != null) {
            margin.* = 0.05;
        }
    }
    const world_count: u32 = 5;
    const twin: Twin = try .init(model, world_count);
    const pose: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(pose);
    const positions: robotgpu.WorldArray(.world_f, .coordinates) = twin.layout.world_f.joint_positions;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        limitTestPose(model, world, pose);
        for (pose, 0..) |joint_position, coordinate| {
            positions.store(world, @intCast(coordinate), joint_position);
        }
    }
    Twin.run("limit_candidates", world_count * twin.counts.limit_candidate_count);
    Twin.run("constraint_rows", world_count);
    // robot.zig, posed as each world is, makes its rows; the twin's must be the same rows in the same order.
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    var lower_rows: u32 = 0;
    var upper_rows: u32 = 0;
    world = 0;
    while (world < world_count) : (world += 1) {
        limitTestPose(model, world, data.joint_positions);
        robot.kinematics(model, &data);
        robot.makeConstraints(model, &data);
        const row_count: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
        try expectEqual(data.constraint_count, row_count);
        var row: u32 = 0;
        while (row < row_count) : (row += 1) {
            const candidate: u32 = twin.layout.world_u.constraint_row_source.load(world, row);
            const joint: u32 = twin.layout.model_u.limited_joints.load(candidate / 2);
            const is_upper_end: bool = candidate % 2 == 1;
            try expectEqual(robot.ConstraintKind.limit, data.constraint_kind[row]);
            try expectEqual(joint, data.constraint_source[row]);
            // The row's sparse Jacobian, spread out over every dof, equal to robot.zig's dense row: +1 or -1 at the
            // joint's dof, zero everywhere else.
            const nonzero_count: u32 = twin.layout.world_u.constraint_jacobian_nonzero_count.load(world, row);
            const first_slot: u32 = row * twin.counts.row_nonzero_capacity;
            const nonzero_dof: u32 = twin.layout.world_u.constraint_jacobian_dofs.load(world, first_slot);
            const nonzero_value: f32 = twin.layout.efc_f.constraint_jacobian_values.load(world, first_slot);
            try expectEqual(@as(u32, 1), nonzero_count);
            var dof: u32 = 0;
            while (dof < model.dof_count) : (dof += 1) {
                const twin_entry: f32 = if (dof == nonzero_dof) nonzero_value else 0.0;
                try expectEqual(data.constraint_jacobian[row * model.dof_count + dof], twin_entry);
            }
            const expected_entry: f32 = if (is_upper_end) -1.0 else 1.0;
            try expectEqual(expected_entry, nonzero_value);
            // How far inside its margin, to the bit.
            const twin_violation: f32 = twin.layout.efc_f.constraint_violation.load(world, row);
            try expectEqual(data.constraint_violation[row], twin_violation);
            if (is_upper_end) {
                upper_rows += 1;
            } else {
                lower_rows += 1;
            }
        }
    }
    // Rows at both ends, or the test would pass on half of what it checks.
    try expect(lower_rows > 0 and upper_rows > 0);
}

test "robotgpu: a model with what the device does not simulate is refused by name" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    // Geno - geoms that a floor's contacts reach, no equality - is simulated, his constraints on or off.
    try robotgpu.refuseUnsimulatedFeatures(&fixtures.geno.model);
    var without_constraints: robot.Model = fixtures.geno.model;
    without_constraints.opt.disable_constraints = true;
    try robotgpu.refuseUnsimulatedFeatures(&without_constraints);
    // A copy wider than Newton's working set - the check reads only the count - is refused, constraints or not.
    var too_wide: robot.Model = without_constraints;
    too_wide.dof_count = robotgpu.max_newton_dofs + 1;
    try expectError(robotgpu.ModelError.TooManyDofs, robotgpu.refuseUnsimulatedFeatures(&too_wide));
    // A copy of seventy boxes on one body: 280 floor slots, 1,120 rows a world could need - more than Newton holds.
    const box_count: usize = 70;
    var boxes: [box_count]robot.GeomShape = undefined;
    var box_bodies: [box_count]u32 = undefined;
    for (&boxes, &box_bodies) |*shape, *body| {
        shape.* = .{ .box = .{ .half_extent = vec(0.1, 0.1, 0.1) } };
        body.* = 1;
    }
    var too_many_rows: robot.Model = fixtures.geno.model;
    too_many_rows.geom_shape = &boxes;
    too_many_rows.geom_body = &box_bodies;
    too_many_rows.geom_count = box_count;
    try expectError(robotgpu.ModelError.TooManyRows, robotgpu.refuseUnsimulatedFeatures(&too_many_rows));
    // A copy given a tendon - the check reads only the count - is refused before anything is made, constraints or not.
    var with_a_tendon: robot.Model = without_constraints;
    with_a_tendon.tendon_count = 1;
    const refused: robotgpu.ModelError!void = robotgpu.refuseUnsimulatedFeatures(&with_a_tendon);
    try expectError(robotgpu.ModelError.TendonsNotSimulated, refused);
}

test "robotgpu: world-major indexing - a world's items together, the worlds one after another" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const geno: robotgpu.Counts = robotgpu.countsOf(&fixtures.geno.model, 64);
    const layout: robotgpu.Layout = try robotgpu.layoutFor(geno, .{});
    // xpos: Geno's 25 bodies, a vector of four floats each - a stride of 100.
    const xpos: robotgpu.WorldArray(.world_f, .body_vectors) = layout.world_f.body_positions;
    try expectEqual(@as(u32, 25), geno.body_count);
    try expectEqual(@as(u32, 100), xpos.stride);
    const third_body_of_second_world: u32 = xpos.at(1, 2);
    try expectEqual(xpos.offset + 100 + 2 * 4, third_body_of_second_world);
}

test "robotgpu: the accessors read and write an array's own arena, at its own place" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    const geno: robotgpu.Counts = robotgpu.countsOf(&fixtures.geno.model, 64);
    const layout: robotgpu.Layout = try robotgpu.layoutFor(geno, .{});
    // The CPU twin's arenas are the module's static arrays - what its kernels index.
    const twin: *robotgpu.Buffers = &robotgpu.g.B;
    @memset(&twin.world_f, 0);
    @memset(&twin.world_u, 0);
    // A vector, body 7 of world 3: world 3's block, then body 7's four floats.
    const xpos: robotgpu.WorldArray(.world_f, .body_vectors) = layout.world_f.body_positions;
    const position: Vec = vec(0.25, -1.5, 2.0);
    xpos.storeVec(3, 7, position);
    const body_7_of_world_3: u32 = xpos.offset + 3 * xpos.stride + 7 * 4;
    const stored: Vec = twin.world_f[body_7_of_world_3..][0..4].*;
    try expect(@reduce(.And, stored == position));
    try expect(@reduce(.And, xpos.loadVec(3, 7) == position));
    // Its neighbours untouched: body 6 of world 3, and body 7 of worlds 2 and 4.
    const untouched: Vec = @splat(0);
    try expect(@reduce(.And, xpos.loadVec(3, 6) == untouched));
    try expect(@reduce(.And, xpos.loadVec(2, 7) == untouched));
    try expect(@reduce(.And, xpos.loadVec(4, 7) == untouched));
    // A word, world 5's overflow word, in world_u.
    const overflow: robotgpu.WorldArray(.world_u, .single) = layout.world_u.overflow;
    overflow.store(5, 0, 0xbad);
    try expectEqual(@as(u32, 0xbad), twin.world_u[overflow.offset + 5 * overflow.stride]);
    try expectEqual(@as(u32, 0xbad), overflow.load(5, 0));
    try expectEqual(@as(u32, 0), overflow.load(4, 0));
}

/// The tables `pack` copies from robot.zig's model, each equal to the model's table of the same name, and each
/// joint's type packed as robot.zig's tag - MuJoCo's numbering.
fn expectPackedTables(model: *const robot.Model, tables: robotgpu.ModelTablesLayout) !void {
    const model_u: []const u32 = robotgpu.wholeArena(.model_u, &robotgpu.g.B);
    const copied_table_names = [_][:0]const u8{
        "body_parent",
        "body_subtree_count",
        "body_root",
        "body_first_joint",
        "body_joint_count",
        "body_first_dof",
        "body_dof_count",
        "joint_body",
        "joint_first_coordinate",
        "joint_first_dof",
        "dof_parent",
        "dof_body",
        "dof_joint",
        "mass_row_entry_count",
        "mass_row_start",
        "mass_entry_column",
        "geom_body",
        "site_body",
    };
    inline for (copied_table_names) |table_name| {
        const Table: type = @FieldType(robotgpu.ModelTablesLayout, table_name);
        const table: Table = @field(tables, table_name);
        const model_table: []const u32 = @field(model, table_name);
        try expect(eql(u32, table.within(model_u), model_table));
    }
    for (model.joint_type, 0..) |joint_type, joint| {
        try expectEqual(@as(u32, @backingInt(joint_type)), tables.joint_type.load(@intCast(joint)));
    }
}

/// Every packed constant equal to the model's own, read back through the kernels' accessors: the vector tables lane by
/// lane, the scalar tables and the inertias field by field, the ranges with their limited flags, the limits' softness
/// and impedance, and each geom's type - MuJoCo's numbers, written out here - and size.
fn expectPackedConstants(model: *const robot.Model, layout: robotgpu.Layout) !void {
    const constants: robotgpu.ModelConstantsLayout = layout.model_f;
    const tables: robotgpu.ModelTablesLayout = layout.model_u;
    const model_f: []const f32 = robotgpu.wholeArena(.model_f, &robotgpu.g.B);
    const vector_table_names = [_][:0]const u8{
        "body_rest_position",
        "body_rest_rotation",
        "body_centre_of_mass_offset",
        "joint_local_axis",
        "joint_local_anchor",
        "geom_local_position",
        "geom_local_rotation",
        "site_local_position",
        "site_local_rotation",
    };
    inline for (vector_table_names) |table_name| {
        const Table: type = @FieldType(robotgpu.ModelConstantsLayout, table_name);
        const table: Table = @field(constants, table_name);
        const model_vectors: []const Vec = @field(model, table_name);
        for (model_vectors, 0..) |model_vector, item| {
            const packed_vector: Vec = table.loadVec(@intCast(item));
            try expect(@reduce(.And, packed_vector == model_vector));
        }
    }
    const scalar_table_names = [_][:0]const u8{
        "reference_joint_positions",
        "body_mass",
        "body_subtree_mass",
        "joint_limit_margin",
        "joint_damping",
        "joint_stiffness",
        "joint_reference_position",
        "dof_armature",
        "geom_friction",
    };
    inline for (scalar_table_names) |table_name| {
        const Table: type = @FieldType(robotgpu.ModelConstantsLayout, table_name);
        const table: Table = @field(constants, table_name);
        const model_scalars: []const f32 = @field(model, table_name);
        for (model_scalars, 0..) |model_scalar, item| {
            try expectEqual(model_scalar, table.load(@intCast(item)));
        }
    }
    for (model.body_local_inertia, 0..) |inertia, body| {
        const packed_inertia: robot.Inertia = constants.body_local_inertia.loadInertia(@intCast(body));
        try expect(@reduce(.And, packed_inertia.diag == inertia.diag));
        try expect(@reduce(.And, packed_inertia.off == inertia.off));
        try expect(@reduce(.And, packed_inertia.h == inertia.h));
        try expectEqual(inertia.mass, packed_inertia.mass);
    }
    const ranges: []const ?[2]f32 = model.joint_range;
    for (ranges, model.joint_limit_softness, model.joint_limit_impedance, 0..) |range, softness, impedance, joint| {
        const joint_index: u32 = @intCast(joint);
        const limited: bool = tables.jnt_limited.load(joint_index) == 1;
        try expectEqual(range != null, limited);
        const expected_range: [2]f32 = range orelse .{ 0, 0 };
        const packed_range: []const f32 = model_f[constants.joint_range.at(joint_index)..][0..2];
        try expect(eql(f32, packed_range, &expected_range));
        const expected_softness: [2]f32 = .{ softness.time_const_s, softness.damp_ratio };
        const packed_softness: []const f32 = model_f[constants.joint_limit_softness.at(joint_index)..][0..2];
        try expect(eql(f32, packed_softness, &expected_softness));
        const expected_impedance: [5]f32 = .{
            impedance.min,
            impedance.max,
            impedance.width,
            impedance.midpoint,
            impedance.power,
        };
        const packed_impedance: []const f32 = model_f[constants.joint_limit_impedance.at(joint_index)..][0..5];
        try expect(eql(f32, packed_impedance, &expected_impedance));
    }
    for (model.geom_shape, 0..) |shape, geom| {
        const geom_index: u32 = @intCast(geom);
        // MuJoCo's numbers for its geom types (`mjtGeom`), written out rather than read from `robotgpu.GeomType`.
        const mujoco_type: u32 = switch (shape) {
            .sphere => 2,
            .capsule => 3,
            .cylinder => 5,
            .box => 6,
            .hull => 7,
        };
        try expectEqual(mujoco_type, tables.geom_type.load(geom_index));
        const expected_size: Vec = switch (shape) {
            .sphere => |sphere| .{ sphere.radius, 0, 0, 0 },
            .box => |box| .{ box.half_extent[0], box.half_extent[1], box.half_extent[2], 0 },
            .capsule => |capsule| .{ capsule.radius, capsule.half_height, 0, 0 },
            .cylinder => |cylinder| .{ cylinder.radius, cylinder.half_height, 0, 0 },
            .hull => @splat(0),
        };
        try expect(@reduce(.And, constants.geom_size.loadVec(geom_index) == expected_size));
    }
}

/// Every body's dof chain and mask, checked by a second route: up `dof_parent` from the body's last dof, which reaches
/// the same dofs, in reverse, as the body walk `pack` made - and the mask holds those dofs' bits and no others.
fn expectPackedChains(model: *const robot.Model, tables: robotgpu.ModelTablesLayout) !void {
    const words_per_mask: u32 = robotgpu.maskWords(model.dof_count);
    var body: u32 = 1;
    while (body < model.body_count) : (body += 1) {
        const chain_start: u32 = tables.body_chain_start.load(body);
        const chain_length: u32 = tables.body_chain_length.load(body);
        // The body's last dof: its own last, or else its nearest ancestor's with any.
        var last_dof: u32 = robot.no_dof;
        var ancestor: u32 = body;
        while (ancestor != 0 and last_dof == robot.no_dof) {
            if (model.body_dof_count[ancestor] > 0) {
                last_dof = model.body_first_dof[ancestor] + model.body_dof_count[ancestor] - 1;
            }
            ancestor = model.body_parent[ancestor];
        }
        var position: u32 = chain_length;
        var dof: u32 = last_dof;
        while (dof != robot.no_dof) {
            try expect(position > 0);
            position -= 1;
            try expectEqual(dof, tables.chain_dofs.load(chain_start + position));
            const mask_word: u32 = tables.body_ancestor_mask.load(body * words_per_mask + dof / 32);
            const dof_bit: u32 = @as(u32, 1) << @intCast(dof % 32);
            try expect(mask_word & dof_bit != 0);
            dof = model.dof_parent[dof];
        }
        try expectEqual(@as(u32, 0), position);
        var mask_bits: u32 = 0;
        var word: u32 = 0;
        while (word < words_per_mask) : (word += 1) {
            mask_bits += @popCount(tables.body_ancestor_mask.load(body * words_per_mask + word));
        }
        try expectEqual(chain_length, mask_bits);
    }
}

/// The branches: each starts at a body on the world and steps from parent to child; and the leaves, found a second
/// way - bodies that are nobody's parent - end the branches one each, in body order (MJW's).
fn expectPackedBranches(
    model: *const robot.Model,
    counts: robotgpu.Counts,
    tables: robotgpu.ModelTablesLayout,
) !void {
    var branch: u32 = 0;
    while (branch < counts.branch_count) : (branch += 1) {
        const start: u32 = tables.body_branch_start.load(branch);
        const end: u32 = tables.body_branch_start.load(branch + 1);
        try expect(start < end);
        try expectEqual(@as(u32, 0), model.body_parent[tables.body_branches.load(start)]);
        var entry: u32 = start + 1;
        while (entry < end) : (entry += 1) {
            const parent: u32 = tables.body_branches.load(entry - 1);
            const child: u32 = tables.body_branches.load(entry);
            try expectEqual(parent, model.body_parent[child]);
        }
    }
    var next_branch: u32 = 0;
    var candidate: u32 = 1;
    while (candidate < model.body_count) : (candidate += 1) {
        const has_child: bool = for (model.body_parent[1..]) |parent| {
            if (parent == candidate) {
                break true;
            }
        } else false;
        if (!has_child) {
            try expect(next_branch < counts.branch_count);
            const branch_end: u32 = tables.body_branch_start.load(next_branch + 1);
            try expectEqual(candidate, tables.body_branches.load(branch_end - 1));
            next_branch += 1;
        }
    }
    try expectEqual(counts.branch_count, next_branch);
    try expectEqual(counts.branch_body_count, tables.body_branch_start.load(counts.branch_count));
}

/// Pack `model` into the CPU twin's model arenas, and check every table against the model's own, read back through
/// the accessors the kernels use, and the chains and branches against a second derivation.
fn expectPacked(model: *const robot.Model) !void {
    const counts: robotgpu.Counts = robotgpu.countsOf(model, 4);
    const layout: robotgpu.Layout = try robotgpu.layoutFor(counts, .{});
    const twin: *robotgpu.Buffers = &robotgpu.g.B;
    robotgpu.pack(model, layout, robotgpu.wholeArena(.model_u, twin), robotgpu.wholeArena(.model_f, twin));
    try expectPackedTables(model, layout.model_u);
    try expectPackedConstants(model, layout);
    try expectPackedChains(model, layout.model_u);
    try expectPackedBranches(model, counts, layout.model_u);
}

test "robotgpu: the KUKA, packed and read back through the accessors, is the model's own" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    try expectPacked(&fixtures.kuka);
}

test "robotgpu: the humanoid, packed and read back through the accessors, is the model's own" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    try expectPacked(&fixtures.humanoid.model);
}

test "robotgpu: Geno, packed and read back through the accessors, is the model's own" {
    var fixtures: Fixtures = try .load(testing_allocator);
    defer fixtures.deinit();
    try expectPacked(&fixtures.geno.model);
}

/// THE R1 GATE - TEMPORARY, the check of the Nov 1 tidy of robot.zig's `kinematics`, removed once it has run:
/// robot.zig's state after 200 steps, hashed. The expected values are the ones recorded on Oct 31, when `moveByJoint`
/// was extracted under the same gate: the same steps and the same hash, so equal values mean not one bit moved. Geno's
/// was recorded again on Nov 16, when its model was made symmetric (`robot_geno.writeSymmetricModel`): the model
/// moved and robot.zig did not - the humanoid's value is still Oct 31's. And again on Dec 6: the Zig update (0.18
/// dev.1452) wrote the symmetric model's numbers with other last digits, robot_geno's R8a rewrote the fixture
/// (`src/tests/fixtures/robot/geno.xml`, eight lines), and the model moved by those digits alone.
fn fingerprintOf200Steps(gpa: Allocator, source: []const u8) !u64 {
    var imported: robot_import.Imported = try modelFromMjcf(gpa, source);
    defer imported.deinit();
    var data: robot.Data = try .init(gpa, &imported.model);
    defer data.deinit();
    for (0..200) |_| {
        robot.step(&imported.model, &data);
    }
    var hasher: Wyhash = .init(0);
    hasher.update(sliceAsBytes(data.joint_positions));
    hasher.update(sliceAsBytes(data.joint_velocities));
    hasher.update(sliceAsBytes(data.body_positions));
    hasher.update(sliceAsBytes(data.body_orientations));
    return hasher.final();
}

test "R1 gate: robot.zig's 200-step fingerprints are unchanged" {
    const humanoid_fingerprint: u64 = try fingerprintOf200Steps(testing_allocator, assets.humanoid_xml.bytes());
    const geno_fingerprint: u64 = try fingerprintOf200Steps(testing_allocator, assets.geno_xml.bytes());
    try expectEqual(@as(u64, 0x2acacc17d2834891), humanoid_fingerprint);
    try expectEqual(@as(u64, 0x0471b96c1df13d73), geno_fingerprint);
}

test "robotgpu: the twin, run directly - clear_overflow clears every world's word and writes nothing else" {
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const twin: Twin = try .init(&geno.model, 64);
    const poison: u32 = 0xdead_beef;
    @memset(&robotgpu.g.B.world_u, poison);
    Twin.run("clear_overflow", twin.counts.world_count);
    var world: u32 = 0;
    while (world < twin.counts.world_count) : (world += 1) {
        try expectEqual(@as(u32, 0), twin.layout.world_u.overflow.load(world, 0));
    }
    // Every other word of the arena still the poison: the kernel wrote one word a world and no more.
    var cleared_words: u32 = 0;
    for (robotgpu.g.B.world_u) |word| {
        cleared_words += @intFromBool(word != poison);
    }
    try expectEqual(twin.counts.world_count, cleared_words);
}

/// One coordinate of world `world`'s test pose: the reference pose moved by an amount that differs per coordinate and
/// per world, so every world is posed differently and every joint turned.
fn testCoordinate(model: *const robot.Model, world: u32, coordinate: u32) f32 {
    const turn: f32 = 0.05 * _f32(coordinate % 7 + 1) * _f32(world + 1);
    return model.reference_joint_positions[coordinate] + turn;
}

/// Every world of the twin posed in its own way (`testCoordinate`).
fn poseTwinWorlds(model: *const robot.Model, twin: Twin, world_count: u32) void {
    const positions: robotgpu.WorldArray(.world_f, .coordinates) = twin.layout.world_f.joint_positions;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        var coordinate: u32 = 0;
        while (coordinate < model.coordinate_count) : (coordinate += 1) {
            positions.store(world, coordinate, testCoordinate(model, world, coordinate));
        }
    }
}

/// robot.zig's `data` posed as the twin's world `world` is.
fn poseLikeTwinWorld(model: *const robot.Model, data: *robot.Data, world: u32) void {
    var coordinate: u32 = 0;
    while (coordinate < model.coordinate_count) : (coordinate += 1) {
        data.joint_positions[coordinate] = testCoordinate(model, world, coordinate);
    }
}

/// Kinematics on the twin against robot.zig's own, world by world: the same pose given to both, every body's position,
/// orientation and centre of mass, and every joint's anchor and axis, compared bit for bit.
fn expectTwinKinematics(gpa: Allocator, model: *const robot.Model) !void {
    const world_count: u32 = 4;
    const twin: Twin = try .init(model, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    poseTwinWorlds(model, twin, world_count);
    Twin.run("kinematics_branch", world_count * twin.counts.branch_count);
    Twin.run("geom_poses", world_count * twin.counts.geom_count);
    Twin.run("site_poses", world_count * twin.counts.site_count);
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        poseLikeTwinWorld(model, &data, world);
        robot.kinematics(model, &data);
        var body: u32 = 0;
        while (body < model.body_count) : (body += 1) {
            try expect(@reduce(.And, state.body_positions.loadVec(world, body) == data.body_positions[body]));
            try expect(@reduce(.And, state.body_orientations.loadVec(world, body) == data.body_orientations[body]));
            const twin_centre: Vec = state.body_centres_of_mass.loadVec(world, body);
            const robot_centre: Vec = data.body_centres_of_mass[body];
            try expect(@reduce(.And, twin_centre == robot_centre));
        }
        var joint: u32 = 0;
        while (joint < model.joint_count) : (joint += 1) {
            try expect(@reduce(.And, state.joint_anchors.loadVec(world, joint) == data.joint_anchors[joint]));
            try expect(@reduce(.And, state.joint_axes.loadVec(world, joint) == data.joint_axes[joint]));
        }
        // Geoms, against their body's pose composed on the CPU with the same function; sites, against robot.zig's.
        var geom: u32 = 0;
        while (geom < model.geom_count) : (geom += 1) {
            const geom_body: u32 = model.geom_body[geom];
            const body_pose: robot.Pose = .{
                .pos = data.body_positions[geom_body],
                .rot = data.body_orientations[geom_body],
            };
            const offset_from_body: robot.Pose = .{
                .pos = model.geom_local_position[geom],
                .rot = model.geom_local_rotation[geom],
            };
            const placed: robot.Pose = body_pose.compose(offset_from_body);
            try expect(@reduce(.And, state.geom_positions.loadVec(world, geom) == placed.pos));
            try expect(@reduce(.And, state.geom_orientations.loadVec(world, geom) == placed.rot));
        }
        var site: u32 = 0;
        while (site < model.site_count) : (site += 1) {
            try expect(@reduce(.And, state.site_positions.loadVec(world, site) == data.site_positions[site]));
            try expect(@reduce(.And, state.site_orientations.loadVec(world, site) == data.site_orientations[site]));
        }
    }
}

test "robotgpu: kinematics on the twin poses every body, geom and site as robot.zig does, bit for bit" {
    const gpa: Allocator = testing_allocator;
    var kuka_model: robot.Model = try kuka.Model.build(gpa);
    defer kuka_model.deinit();
    try expectTwinKinematics(gpa, &kuka_model);
    var humanoid: robot_import.Imported = try modelFromMjcf(gpa, assets.humanoid_xml.bytes());
    defer humanoid.deinit();
    try expectTwinKinematics(gpa, &humanoid.model);
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expectTwinKinematics(gpa, &geno.model);
    // The only robot here with sites, one of them turned on its body.
    var arm_model: robot.Model = try sites_and_activations_arm.Model.build(gpa);
    defer arm_model.deinit();
    try expectEqual(@as(u32, 3), arm_model.site_count);
    try expectTwinKinematics(gpa, &arm_model);
}

/// Actuator `actuator`'s control in world `world`, for actuation's check: it changes sign and size with the actuator
/// and grows with the world - and is large enough, for some, that a control range clamps it.
fn testControl(world: u32, actuator: u32) f32 {
    const world_factor: f32 = @floatFromInt(world % 5 + 1);
    const actuator_factor: f32 = @floatFromInt(_i32(actuator % 7) - 3);
    return 0.4 * actuator_factor * world_factor;
}

/// Activation `index`'s value in world `world`, for actuation's check.
fn testActivation(world: u32, index: u32) f32 {
    const world_factor: f32 = @floatFromInt(world % 3 + 1);
    const activation_factor: f32 = @floatFromInt(index % 4 + 1);
    return 0.1 * activation_factor * world_factor;
}

/// Dof `dof`'s joint velocity in world `world`, for the velocity pass's check: an amount that cycles with the dof and
/// grows with the world.
fn testRate(world: u32, dof: u32) f32 {
    const dof_factor: f32 = @floatFromInt(dof % 7 + 1);
    const world_factor: f32 = @floatFromInt(world % 4 + 1);
    return 0.05 * dof_factor * world_factor;
}

/// The index of the step program's dispatch of `kernel_name`, found at compile time: a kernel renamed or removed is a
/// compile error here, not a test that silently runs too little.
fn dispatchIndex(comptime kernel_name: []const u8) usize {
    for (robotgpu.step_program, 0..) |dispatch, index| {
        if (eql(u8, dispatch.kernel, kernel_name)) {
            return index;
        }
    }
    @compileError("the step program has no dispatch of `" ++ kernel_name ++ "`");
}

/// The step program on the twin up to and including the dispatch of `last_kernel` - through `factor_mass_matrix`,
/// everything a constraint row's projection reads but the rows themselves; through `solve_smooth_acceleration`, the
/// free acceleration Newton starts from too.
fn runTwinStepThrough(twin: Twin, comptime last_kernel: []const u8) void {
    const last_dispatch: usize = comptime dispatchIndex(last_kernel);
    inline for (robotgpu.step_program[0 .. last_dispatch + 1]) |dispatch| {
        Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
    }
}

/// The constraint program on the twin, every dispatch in its order.
fn runTwinConstraintProgram(twin: Twin) void {
    inline for (robotgpu.constraint_program) |dispatch| {
        Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
    }
}

test "robotgpu: limit rows projected on the twin as robot.zig projects them, bit for bit - at either inertia" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // The KUKA with a margin on every limited joint, posed around its limits (`limitTestPose`) and moving - every dof
    // given a velocity, so each row's velocity and its damping term are not zero.
    const model: *robot.Model = &fixtures.kuka;
    for (model.joint_range, model.joint_limit_margin) |range, *margin| {
        if (range != null) {
            margin.* = 0.05;
        }
    }
    // Three joints made to take the projection's other branches. Joint 0: a time constant shorter than two steps, so
    // the floor of two steps decides. Joint 1: an impedance curve wide enough (0.2) for the rows' violations, 0.025 to
    // 0.07, to fall inside it, on both sides of its midpoint - at the default width of 0.001 every row would sit at
    // the curve's maximum. Joint 2: a linear curve, power 1, robot.zig's separate branch for it.
    model.joint_limit_softness[0].time_const_s = 0.25 * model.opt.timestep;
    model.joint_limit_impedance[1].width = 0.2;
    model.joint_limit_impedance[1].midpoint = 0.3;
    model.joint_limit_impedance[1].power = 3.0;
    model.joint_limit_impedance[2].width = 0.2;
    model.joint_limit_impedance[2].power = 1.0;
    // Both inertias: MuJoCo's default - the reference pose's, the rows kernel setting it, no solve - and the exact one,
    // MuJoCo's DIAGEXACT. Each pass on a twin of its own, which starts from cleared arrays.
    for ([_]robot.ConstraintInertia{ .exact, .reference_pose }) |inertia| {
        model.opt.constraint_inertia = inertia;
        const world_count: u32 = 5;
        const twin: Twin = try .init(model, world_count);
        const state: robotgpu.WorldStateLayout = twin.layout.world_f;
        const rows: robotgpu.ConstraintRowsLayout = twin.layout.efc_f;
        const pose: []f32 = try gpa.alloc(f32, model.coordinate_count);
        defer gpa.free(pose);
        var world: u32 = 0;
        while (world < world_count) : (world += 1) {
            limitTestPose(model, world, pose);
            for (pose, 0..) |joint_position, coordinate| {
                state.joint_positions.store(world, @intCast(coordinate), joint_position);
            }
            var dof: u32 = 0;
            while (dof < model.dof_count) : (dof += 1) {
                state.joint_velocities.store(world, dof, testRate(world, dof));
            }
        }
        runTwinStepThrough(twin, "factor_mass_matrix");
        runTwinConstraintProgram(twin);
        // robot.zig, given the same pose and velocities, factors its mass matrix, makes its rows and projects them.
        var data: robot.Data = try .init(gpa, model);
        defer data.deinit();
        var rows_compared: u32 = 0;
        world = 0;
        while (world < world_count) : (world += 1) {
            limitTestPose(model, world, data.joint_positions);
            var dof: u32 = 0;
            while (dof < model.dof_count) : (dof += 1) {
                data.joint_velocities[dof] = testRate(world, dof);
            }
            robot.kinematics(model, &data);
            robot.comPos(model, &data);
            robot.crb(model, &data);
            robot.factorM(model, &data);
            robot.makeConstraints(model, &data);
            robot.projectConstraints(model, &data);
            const row_count: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
            try expectEqual(data.constraint_count, row_count);
            var row: u32 = 0;
            while (row < row_count) : (row += 1) {
                // M^-1 J^T, every dof of it - made only for the exact inertia: under the reference pose's the device
                // solves nothing.
                if (inertia == .exact) {
                    const solution_first: u32 = row * model.dof_count;
                    dof = 0;
                    while (dof < model.dof_count) : (dof += 1) {
                        const robot_entry: f32 = data.constraint_inv_inertia_jacobian[solution_first + dof];
                        const entry_index: u32 = solution_first + dof;
                        const twin_entry: f32 = rows.constraint_inverse_inertia_jacobian.load(world, entry_index);
                        try expectEqual(robot_entry, twin_entry);
                    }
                }
                try expectEqual(data.constraint_inertia[row], rows.constraint_inertia.load(world, row));
                try expectEqual(data.constraint_velocity[row], rows.constraint_velocity.load(world, row));
                try expectEqual(data.constraint_regularizer[row], rows.constraint_regularizer.load(world, row));
                try expectEqual(data.constraint_target_acc[row], rows.constraint_target_acceleration.load(world, row));
                rows_compared += 1;
            }
        }
        try expect(rows_compared > 0);
    }
}

/// Dof `dof`'s applied force in world `world`, for the smooth forces' and the solve's check: an amount that cycles with
/// the dof and grows with the world.
fn testForce(world: u32, dof: u32) f32 {
    const dof_factor: f32 = @floatFromInt(dof % 5 + 1);
    const world_factor: f32 = @floatFromInt(world + 1);
    return 0.05 * dof_factor * world_factor;
}

/// robot.zig's `data` given the twin's world `world`'s state and inputs: its positions, velocities, controls,
/// activations and applied forces - the test values every check uses.
fn giveRobotWorldInputs(model: *const robot.Model, data: *robot.Data, world: u32) void {
    poseLikeTwinWorld(model, data, world);
    for (data.joint_velocities, 0..) |*rate, dof| {
        rate.* = testRate(world, @intCast(dof));
    }
    for (data.controls, 0..) |*control, actuator| {
        control.* = testControl(world, @intCast(actuator));
    }
    for (data.activations, 0..) |*activation, index| {
        activation.* = testActivation(world, @intCast(index));
    }
    for (data.applied_joint_forces, 0..) |*applied_force, dof| {
        applied_force.* = testForce(world, @intCast(dof));
    }
}

/// The twin's worlds given their state and inputs - every world its own positions (`poseTwinWorlds`), velocities,
/// controls, activations and applied forces, as `giveRobotWorldInputs` gives them to robot.zig.
fn giveTwinWorldsInputs(model: *const robot.Model, twin: Twin, world_count: u32) void {
    poseTwinWorlds(model, twin, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        var dof: u32 = 0;
        while (dof < model.dof_count) : (dof += 1) {
            state.joint_velocities.store(world, dof, testRate(world, dof));
            state.applied_joint_forces.store(world, dof, testForce(world, dof));
        }
        var actuator: u32 = 0;
        while (actuator < model.actuator_count) : (actuator += 1) {
            state.controls.store(world, actuator, testControl(world, actuator));
        }
        var activation: u32 = 0;
        while (activation < model.activation_count) : (activation += 1) {
            state.activations.store(world, activation, testActivation(world, activation));
        }
    }
}

/// How much a Newton check solved: the rows over every world, and the rounds.
const NewtonSeen = struct {
    rows: u32,
    rounds: u32,
};

/// Newton on the twin against robot.zig's whole forward pass, for `model`: its worlds moving under controls, applied
/// forces and gravity, posed around their limits with a margin on every one, solved by Newton - every world's
/// accelerations and joint forces, every row's force and the rounds, to the bit. Returns the rows and rounds seen.
fn expectTwinNewton(gpa: Allocator, model: *robot.Model) !NewtonSeen {
    // Newton chosen before robot.zig's Data is built, which sizes Newton's working set.
    for (model.joint_range, model.joint_limit_margin) |range, *margin| {
        if (range != null) {
            margin.* = 0.05;
        }
    }
    model.opt.solver.algorithm = .newton;
    // The device's Newton starts cold, from the free acceleration (its warm start comes with the constraint step).
    model.opt.warm_start = false;
    const world_count: u32 = 5;
    const twin: Twin = try .init(model, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    giveTwinWorldsInputs(model, twin, world_count);
    const pose: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(pose);
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        limitTestPose(model, world, pose);
        for (pose, 0..) |joint_position, coordinate| {
            state.joint_positions.store(world, @intCast(coordinate), joint_position);
        }
    }
    runTwinStepThrough(twin, "solve_smooth_acceleration");
    runTwinConstraintProgram(twin);
    // robot.zig's whole forward pass, given the same inputs: its rows, their projection, the free acceleration and
    // Newton's answer.
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    var rows_seen: u32 = 0;
    var rounds_seen: u32 = 0;
    world = 0;
    while (world < world_count) : (world += 1) {
        giveRobotWorldInputs(model, &data, world);
        limitTestPose(model, world, data.joint_positions);
        robot.forward(model, &data);
        var dof: u32 = 0;
        while (dof < model.dof_count) : (dof += 1) {
            try expectEqual(data.joint_accelerations[dof], state.joint_accelerations.load(world, dof));
            try expectEqual(data.constraint_joint_forces[dof], state.constraint_joint_forces.load(world, dof));
        }
        const row_count: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
        try expectEqual(data.constraint_count, row_count);
        var row: u32 = 0;
        while (row < row_count) : (row += 1) {
            try expectEqual(data.constraint_force[row], twin.layout.efc_f.constraint_force.load(world, row));
        }
        const twin_rounds: u32 = twin.layout.world_u.newton_iterations.load(world, 0);
        try expectEqual(data.solver_iterations, twin_rounds);
        const twin_evaluations: u32 = twin.layout.world_u.newton_line_evaluations.load(world, 0);
        try expectEqual(data.solver_line_evaluations, twin_evaluations);
        rows_seen += row_count;
        rounds_seen += twin_rounds;
    }
    const seen: NewtonSeen = .{ .rows = rows_seen, .rounds = rounds_seen };
    return seen;
}

test "robotgpu: Newton on the twin is robot.zig's, bit for bit - accelerations, row forces, joint forces, rounds" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // The KUKA (seven ranged hinges) and MuJoCo's humanoid (27 dofs, many of its hinges ranged).
    const models = [_]*robot.Model{ &fixtures.kuka, &fixtures.humanoid.model };
    for (models) |model| {
        const seen: NewtonSeen = try expectTwinNewton(gpa, model);
        // Rows were solved, over more than one round a world, or the test would pass on a solver that never ran.
        try expect(seen.rows > 0 and seen.rounds > 5);
    }
}

/// robot.zig's `data` taken through a step's forward dynamics as the twin's world `world` is: posed, given the
/// world's velocities, controls, activations and applied forces, and every stage up to the smooth acceleration
/// computed. Each stage's results stay in `data` - no later stage writes an earlier one's - so the twin's can be
/// compared with them afterwards, in any order.
fn robotThroughForwardDynamics(
    model: *const robot.Model,
    data: *robot.Data,
    world: u32,
) void {
    giveRobotWorldInputs(model, data, world);
    robot.kinematics(model, data);
    robot.comPos(model, data);
    robot.crb(model, data);
    robot.factorM(model, data);
    robot.comVel(model, data);
    robot.biasForce(model, data);
    robot.passive(model, data);
    robot.actuation(model, data, model.opt.timestep);
    robot.forwardDynamics(model, data);
}

/// Whether two vectors' three components are equal to the bit - the fourth, which no contact uses, aside.
fn sameThreeComponents(expected: Vec, actual: Vec) bool {
    return expected[0] == actual[0] and expected[1] == actual[1] and expected[2] == actual[2];
}

/// How many floor contacts a comparison compared, and how many of them a cylinder's.
const FloorContactsCompared = struct {
    contacts: u32 = 0,
    of_cylinders: u32 = 0,
};

/// THE FLOOR'S CONTACTS ON THE TWIN AGAINST robot.zig's: four worlds of `model` given their inputs, the floor at the
/// first world's root height - so the legs and much else reach under it - the twin's step up to the geoms' poses and
/// its floor kernel, and robot.zig's `pushFloorContacts` on each world: every filled slot, in slot order, the next
/// contact robot.zig pushed - its position, distance and frame equal to the bit - and no contact left over. Returns
/// how many contacts were compared, and how many of them a cylinder's.
fn expectTwinFloorContacts(gpa: Allocator, simulated: *const robot.Model) !FloorContactsCompared {
    const model: *const robot.Model = simulated;
    const world_count: u32 = 4;
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    giveRobotWorldInputs(model, &data, 0);
    robot.kinematics(model, &data);
    const root_body: u32 = 1;
    const floor_height: f32 = data.body_positions[root_body][2];
    const ground: robot.Floor = .{
        .plane = .{ .point = vec(0, 0, floor_height), .normal = vec(0, 0, 1) },
        .friction = 1.0,
    };
    const twin: Twin = try .init(model, world_count);
    robotgpu.g.P.options.floor_contacts = .enabled;
    robotgpu.g.P.options.floor_height = floor_height;
    robotgpu.g.P.options.floor_friction = ground.friction;
    robotgpu.g.P.options.floor_margin = ground.margin;
    giveTwinWorldsInputs(model, twin, world_count);
    runTwinStepThrough(twin, "geom_poses");
    Twin.run("floor_contacts", world_count * twin.counts.geom_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const filled: robotgpu.WorldArray(.world_u, .floor_slots) = twin.layout.world_u.floor_slot_filled;
    const tables: robotgpu.ModelTablesLayout = twin.layout.model_u;
    var compared: FloorContactsCompared = .{};
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        giveRobotWorldInputs(model, &data, world);
        robot.kinematics(model, &data);
        data.clearContacts();
        try robot.pushFloorContacts(model, &data, ground);
        var pushed: u32 = 0;
        var slot: u32 = 0;
        while (slot < twin.counts.floor_slot_count) : (slot += 1) {
            if (filled.load(world, slot) == 0) {
                continue;
            }
            try expect(pushed < data.contact_count);
            const contact: robot.Contact = data.contacts[pushed];
            pushed += 1;
            try expect(sameThreeComponents(contact.position, state.floor_slot_positions.loadVec(world, slot)));
            try expectEqual(contact.distance, state.floor_slot_distances.load(world, slot));
            try expect(sameThreeComponents(contact.tangent[0], state.floor_slot_first_tangents.loadVec(world, slot)));
            try expect(sameThreeComponents(contact.tangent[1], state.floor_slot_second_tangents.loadVec(world, slot)));
            const geom: u32 = tables.floor_slot_geom.load(slot);
            if (model.geom_shape[geom] == .cylinder) {
                compared.of_cylinders += 1;
            }
        }
        try expectEqual(data.contact_count, pushed);
        compared.contacts += pushed;
    }
    return compared;
}

/// A CLIP FOR THE TESTS: `frame_count` frames of `model`'s coordinates, its reference pose carried along a fixed
/// velocity a little further each frame - valid poses (unit quaternions), each frame different. Owned by the caller.
fn testClipPoses(gpa: Allocator, model: *const robot.Model, frame_count: u32) ![]f32 {
    const coordinate_count: usize = model.coordinate_count;
    const poses: []f32 = try gpa.alloc(f32, frame_count * coordinate_count);
    errdefer gpa.free(poses);
    const velocity: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocity);
    for (velocity, 0..) |*rate, dof| {
        const dof_factor: f32 = @floatFromInt(_i32(dof % 7) - 3);
        rate.* = 0.3 * dof_factor;
    }
    for (0..frame_count) |frame| {
        const pose: []f32 = poses[frame * coordinate_count ..][0..coordinate_count];
        @memcpy(pose, model.reference_joint_positions);
        const elapsed: f32 = 0.1 * _f32(frame);
        robot.integratePos(model, pose, velocity, elapsed);
    }
    return poses;
}

/// THE TWIN's SERVO TARGETS FROM THE REFERENCE AGAINST robot_track's: four worlds of `model` following one clip, each
/// at its own frame - the last at the clip's last frame, where the aim is held - with its own action; the twin's
/// `reference_targets`, and robot.zig's `applyAction` then `clampHinges` on each world's aimed pose and action, as
/// `Fleet.driveOnce` forms its targets. Every coordinate equal to the bit. Returns how many coordinates the clamp
/// changed, so a test can see the clamp's path was taken.
fn expectTwinReferenceTargets(gpa: Allocator, model: *const robot.Model) !u32 {
    const world_count: u32 = 4;
    const frame_count: u32 = 5;
    const poses: []f32 = try testClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const clips = [_]robotgpu.ClipPoses{.{ .poses = poses, .frame_count = frame_count, .frame_time = 0.1 }};
    const twin: Twin = try .initTracking(model, world_count, &clips);
    // Large enough to carry many hinges past their ranges.
    const scale: f32 = 2.0;
    robotgpu.g.P.options.action_scale = scale;
    const coordinate_count: usize = model.coordinate_count;
    const action_count: usize = robot.actionSize(model);
    const actions: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(actions);
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        const frame: u32 = if (world == world_count - 1) frame_count - 1 else world;
        twin.setWorldClip(world, 0, frame);
        const world_actions: []f32 = actions[world * action_count ..][0..action_count];
        for (world_actions, 0..) |*action, index| {
            // In [-1, 1], as a squashed policy's, different in every world and number.
            const phase: f32 = 1.7 * _f32(index + 1) + _f32(world);
            action.* = @sin(phase);
            state.actions.store(world, @intCast(index), action.*);
        }
    }
    // The filter at its default, 1 - no filter: each world's applied action becomes its action exactly.
    Twin.run("filter_actions", world_count * twin.counts.action_count);
    Twin.run("reference_targets", world_count * twin.counts.joint_count);
    const scratch: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(scratch);
    const unclamped: []f32 = try gpa.alloc(f32, coordinate_count);
    defer gpa.free(unclamped);
    const targets: []f32 = try gpa.alloc(f32, coordinate_count);
    defer gpa.free(targets);
    var clamped_coordinates: u32 = 0;
    world = 0;
    while (world < world_count) : (world += 1) {
        const frame: u32 = integers.world_frame.load(world, 0);
        const aimed_frame: usize = @min(frame + 1, frame_count - 1);
        const reference: []const f32 = poses[aimed_frame * coordinate_count ..][0..coordinate_count];
        const world_actions: []const f32 = actions[world * action_count ..][0..action_count];
        robot.applyAction(model, reference, world_actions, scale, scratch, unclamped);
        @memcpy(targets, unclamped);
        robot.clampHinges(model, targets);
        for (targets, unclamped, 0..) |target, before_clamp, coordinate| {
            try expectEqual(target, state.servo_targets.load(world, @intCast(coordinate)));
            if (target != before_clamp) {
                clamped_coordinates += 1;
            }
        }
    }
    return clamped_coordinates;
}

test "robotgpu: the twin's servo targets from the reference are robot.zig's, bit for bit - Geno and the humanoid" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // Geno's balls turned by their actions; the humanoid's hinges, many carried past their ranges and clamped.
    _ = try expectTwinReferenceTargets(gpa, &fixtures.geno.model);
    const humanoid_clamped: u32 = try expectTwinReferenceTargets(gpa, &fixtures.humanoid.model);
    try expect(humanoid_clamped > 0);
}

test "robotgpu: the twin's lowest points are robot.zig's, bit for bit - Geno and the humanoid" {
    // Four posed worlds of each model; the observation program on the twin (its kinematics) and the judgement program
    // (each body's lowest point), and robot.zig's `bodyLowestPoints` after `forward` on each world: every body's
    // height equal to the bit.
    // The KUKA's links are hulls, whose points the device does not pack - as its floor contacts take no hulls - so it
    // is left out: on the device a hull has no lowest point.
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const models = [_]*const robot.Model{ &fixtures.geno.model, &fixtures.humanoid.model };
    for (models) |model| {
        const world_count: u32 = 4;
        const twin: Twin = try .init(model, world_count);
        giveTwinWorldsInputs(model, twin, world_count);
        twin.runProgram(&robotgpu.observe_program);
        twin.runProgram(&robotgpu.judge_program);
        var data: robot.Data = try .init(gpa, model);
        defer data.deinit();
        const heights: []f32 = try gpa.alloc(f32, model.body_count);
        defer gpa.free(heights);
        var world: u32 = 0;
        while (world < world_count) : (world += 1) {
            giveRobotWorldInputs(model, &data, world);
            robot.forward(model, &data);
            robot.bodyLowestPoints(model, &data, heights);
            for (heights, 0..) |height, body| {
                try expectEqual(height, twin.layout.world_f.body_lowest_points.load(world, @intCast(body)));
            }
        }
    }
}

test "robotgpu: the limbs from the tree - Geno six, the humanoid's, the KUKA one; the free root's dofs none" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const Expected = struct { model: *const robot.Model, limb_count: u32, dofs_in_limbs: []const u32 };
    const cases = [_]Expected{
        // Geno, in the order his model's dofs come: the spine (Spine to Spine3), the neck with the head, the right
        // arm, the left arm, the right leg, the left leg.
        .{ .model = &fixtures.geno.model, .limb_count = 6, .dofs_in_limbs = &.{ 12, 9, 12, 12, 12, 12 } },
        .{ .model = &fixtures.kuka, .limb_count = 1, .dofs_in_limbs = &.{7} },
    };
    for (cases) |case| {
        const model: *const robot.Model = case.model;
        const limb_of_dof: []u32 = try gpa.alloc(u32, model.dof_count);
        defer gpa.free(limb_of_dof);
        const limb_starting_at: []u32 = try gpa.alloc(u32, model.body_count);
        defer gpa.free(limb_starting_at);
        const limb_count: u32 = robot.dofLimbs(model, limb_of_dof, limb_starting_at);
        try expectEqual(case.limb_count, limb_count);
        for (case.dofs_in_limbs, 0..) |dofs_wanted, limb| {
            var dofs_found: u32 = 0;
            for (limb_of_dof) |dof_limb| {
                if (dof_limb == limb) {
                    dofs_found += 1;
                }
            }
            try expectEqual(dofs_wanted, dofs_found);
        }
        // The free root's dofs belong to no limb.
        for (limb_of_dof[0..robot.rootDofCount(model)]) |dof_limb| {
            try expectEqual(robot.no_limb, dof_limb);
        }
    }
    // The humanoid: every dof below its free root in some limb.
    const humanoid: *const robot.Model = &fixtures.humanoid.model;
    const humanoid_limbs: []u32 = try gpa.alloc(u32, humanoid.dof_count);
    defer gpa.free(humanoid_limbs);
    const humanoid_starts: []u32 = try gpa.alloc(u32, humanoid.body_count);
    defer gpa.free(humanoid_starts);
    const humanoid_limb_count: u32 = robot.dofLimbs(humanoid, humanoid_limbs, humanoid_starts);
    try expect(humanoid_limb_count >= 4);
    for (humanoid_limbs[robot.rootDofCount(humanoid)..]) |dof_limb| {
        try expect(dof_limb < humanoid_limb_count);
    }
}

test "robotgpu: a limb's stiffness of zero is the servo without it, to the bit; s spans a factor of 3 in stiffness" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const model: *const robot.Model = &fixtures.geno.model;
    // The spring's frequency: exactly the law's at 0; its square - the stiffness - three times as large at 1 as at -1.
    const tuned: robot.ServoLaw = .{ .frequency = 20.0 };
    try expectEqual(tuned.frequency, robot.limbSpringFrequency(tuned, 0.0));
    const stiffest: f32 = robot.limbSpringFrequency(tuned, 1.0);
    const softest: f32 = robot.limbSpringFrequency(tuned, -1.0);
    try expectApproxEqAbs(@as(f32, 3.0), (stiffest * stiffest) / (softest * softest), 1.0e-5);
    // Geno's servo with every limb at zero against the servo with no limbs: the same torques, to the bit.
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    @memcpy(data.joint_positions, model.reference_joint_positions);
    for (data.joint_velocities, 0..) |*rate, dof| {
        rate.* = 0.1 * _f32(dof % 5);
    }
    robot.forward(model, &data);
    const targets: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(targets);
    @memcpy(targets, model.reference_joint_positions);
    const offsets: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(offsets);
    for (offsets, 0..) |*offset, dof| {
        offset.* = if (dof < robot.rootDofCount(model)) 0 else 0.05 * _f32(_i32(dof % 7) - 3);
    }
    robot.integratePos(model, targets, offsets, 1.0);
    const limb_of_dof: []u32 = try gpa.alloc(u32, model.dof_count);
    defer gpa.free(limb_of_dof);
    const limb_starting_at: []u32 = try gpa.alloc(u32, model.body_count);
    defer gpa.free(limb_starting_at);
    const limb_count: u32 = robot.dofLimbs(model, limb_of_dof, limb_starting_at);
    const relaxed: []f32 = try gpa.alloc(f32, limb_count);
    defer gpa.free(relaxed);
    @memset(relaxed, 0);
    const scratches: [5][]f32 = .{
        try gpa.alloc(f32, model.dof_count),
        try gpa.alloc(f32, model.dof_count),
        try gpa.alloc(f32, model.dof_count * model.dof_count),
        try gpa.alloc(f32, model.dof_count),
        try gpa.alloc(f32, model.dof_count),
    };
    defer for (scratches) |scratch| gpa.free(scratch);
    const without_limbs: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(without_limbs);
    const law: robot.ServoLaw = .{ .frequency = tuned.frequency, .damping = 1.0, .max_acceleration = 3000.0 };
    const dt: f32 = model.opt.timestep;
    robot.servoTorques(
        model,
        &data,
        targets,
        null,
        law,
        null,
        dt,
        scratches[0],
        scratches[1],
        scratches[2],
        scratches[3],
        without_limbs,
    );
    const at_zero: robot.LimbStiffness = .{ .limb_of_dof = limb_of_dof, .stiffness = relaxed };
    robot.servoTorques(
        model,
        &data,
        targets,
        null,
        law,
        at_zero,
        dt,
        scratches[0],
        scratches[1],
        scratches[2],
        scratches[3],
        scratches[4],
    );
    try expectEqualSlices(f32, without_limbs, scratches[4]);
}

test "robotgpu: the twin's action filter is robot.zig's, bit for bit - three physics steps at 0.5, from rest" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const model: *const robot.Model = &fixtures.geno.model;
    const frame_count: u32 = 2;
    const poses: []f32 = try testClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const clips = [_]robotgpu.ClipPoses{.{ .poses = poses, .frame_count = frame_count, .frame_time = 0.1 }};
    const world_count: u32 = 3;
    const twin: Twin = try .initTracking(model, world_count, &clips);
    const factor: f32 = 0.5;
    robotgpu.g.P.options.action_filter = factor;
    const action_count: usize = robot.actionSize(model);
    const asked: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(asked);
    const applied: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(applied);
    @memset(applied, 0);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    for (asked, 0..) |*action, number| {
        const phase: f32 = 0.9 * _f32(number + 1);
        action.* = @sin(phase);
        const world: u32 = @intCast(number / action_count);
        state.actions.store(world, @intCast(number % action_count), action.*);
    }
    const physics_steps: u32 = 3;
    var physics_step: u32 = 0;
    while (physics_step < physics_steps) : (physics_step += 1) {
        Twin.run("filter_actions", world_count * twin.counts.action_count);
        robot.filterAction(factor, asked, applied);
    }
    for (applied, 0..) |expected, number| {
        const world: u32 = @intCast(number / action_count);
        try expectEqual(expected, state.applied_actions.load(world, @intCast(number % action_count)));
    }
    // From rest, three halvings: seven eighths of the way.
    try expectApproxEqAbs(0.875 * asked[0], applied[0], 1.0e-6);
}

test "robotgpu: each world's frame advanced a frame by the twin's clock - its clip's last frame held" {
    // Three worlds on a clip of three frames, at its frames 0, 1 and 2: a step on, each playhead's steps one more, its
    // frame the next - the last world's held at the clip's last frame, with no phase.
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const model: *const robot.Model = &fixtures.geno.model;
    const frame_count: u32 = 3;
    const poses: []f32 = try testClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const clips = [_]robotgpu.ClipPoses{.{ .poses = poses, .frame_count = frame_count, .frame_time = 0.1 }};
    const world_count: u32 = 3;
    const twin: Twin = try .initTracking(model, world_count, &clips);
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        twin.setWorldClip(world, 0, world);
    }
    Twin.run("advance_frames", world_count);
    world = 0;
    while (world < world_count) : (world += 1) {
        const expected_frame: u32 = @min(world + 1, frame_count - 1);
        try expectEqual(expected_frame, integers.world_frame.load(world, 0));
        try expectEqual(@as(u32, 1), integers.reference_steps.load(world, 0));
        try expectEqual(@as(f32, 0), state.reference_phase.load(world, 0));
    }
}

test "robotgpu: the floor's contacts on the twin are robot.zig's, bit for bit - Geno, the humanoid and the Go1" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // The Go1 for its cylinders: its hip guards, at its trunk's height, cut the floor there.
    var go1: robot_import.Imported = try modelFromMjcf(gpa, assets.go1_xml.bytes());
    defer go1.deinit();
    const models = [_]*const robot.Model{ &fixtures.geno.model, &fixtures.humanoid.model, &go1.model };
    for (models) |model| {
        const compared: FloorContactsCompared = try expectTwinFloorContacts(gpa, model);
        // Contacts were made and compared - or the test would pass on a floor that touched nothing.
        try expect(compared.contacts > 0);
    }
    const go1_compared: FloorContactsCompared = try expectTwinFloorContacts(gpa, &go1.model);
    try expect(go1_compared.of_cylinders > 0);
}

/// THE TWIN's SERVO AGAINST robot.zig's: four worlds of `model` given their inputs, each its own target - the reference
/// pose moved a little, otherwise in each world - and, toward motion, its own target velocities; the twin's step run up
/// to its servo's torques, and robot.zig's `servoTorques` on each world after `forward` (its mass matrix and bias
/// forces at the world's state). Every torque equal to the bit, a free root's six zero on both. With `limb_stiffness`
/// on, each world's limbs at their own stiffness - after the joints' numbers in its applied action, and given to
/// robot.zig's servo as a `LimbStiffness`.
fn expectTwinServo(
    gpa: Allocator,
    model: *const robot.Model,
    mode: robotgpu.ServoMode,
    limb_stiffness: robotgpu.Switch,
) !void {
    const world_count: u32 = 4;
    const law: robot.ServoLaw = .{ .frequency = 20.0, .damping = 1.0, .max_acceleration = 3000.0 };
    const twin: Twin = try .init(model, world_count);
    robotgpu.g.P.options.setServo(law, mode);
    robotgpu.g.P.options.setLimbStiffness(limb_stiffness);
    giveTwinWorldsInputs(model, twin, world_count);
    // Each world's limbs at their own stiffness, in [-1, 1], after the joints' numbers in its applied action.
    const joint_numbers: u32 = twin.counts.action_count - twin.counts.limb_count;
    const stiffness: []f32 = try gpa.alloc(f32, world_count * model.limb_count);
    defer gpa.free(stiffness);
    for (stiffness, 0..) |*limb_stiffness_number, number| {
        const phase: f32 = 1.3 * _f32(number + 1);
        limb_stiffness_number.* = @sin(phase);
        const world: u32 = @intCast(number / model.limb_count);
        const limb: u32 = @intCast(number % model.limb_count);
        twin.layout.world_f.applied_actions.store(world, joint_numbers + limb, limb_stiffness_number.*);
    }
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const targets: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(targets);
    const target_velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(target_velocities);
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    const dof_count: usize = model.dof_count;
    const accel_scratch: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(accel_scratch);
    const scratch: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(scratch);
    const dense: []f32 = try gpa.alloc(f32, dof_count * dof_count);
    defer gpa.free(dense);
    const full: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(full);
    const torques: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(torques);
    // Each world's target and target velocities, the same numbers given to both engines.
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        const world_factor: f32 = @floatFromInt(world + 1);
        for (targets, model.reference_joint_positions, 0..) |*target, reference, coordinate| {
            const coordinate_factor: f32 = @floatFromInt(_i32(coordinate % 5) - 2);
            target.* = reference + 0.05 * coordinate_factor * world_factor;
            state.servo_targets.store(world, @intCast(coordinate), target.*);
        }
        for (target_velocities, 0..) |*target_velocity, dof| {
            const dof_factor: f32 = @floatFromInt(_i32(dof % 3) - 1);
            target_velocity.* = 0.1 * dof_factor * world_factor;
            state.servo_target_velocities.store(world, @intCast(dof), target_velocity.*);
        }
    }
    runTwinStepThrough(twin, "servo_torques");
    world = 0;
    while (world < world_count) : (world += 1) {
        const world_factor: f32 = @floatFromInt(world + 1);
        for (targets, model.reference_joint_positions, 0..) |*target, reference, coordinate| {
            const coordinate_factor: f32 = @floatFromInt(_i32(coordinate % 5) - 2);
            target.* = reference + 0.05 * coordinate_factor * world_factor;
        }
        for (target_velocities, 0..) |*target_velocity, dof| {
            const dof_factor: f32 = @floatFromInt(_i32(dof % 3) - 1);
            target_velocity.* = 0.1 * dof_factor * world_factor;
        }
        giveRobotWorldInputs(model, &data, world);
        robot.forward(model, &data);
        const moving: ?[]const f32 = if (mode == .toward_motion) target_velocities else null;
        const dt: f32 = model.opt.timestep;
        const world_limbs: robot.LimbStiffness = .{
            .limb_of_dof = model.dof_limb,
            .stiffness = stiffness[world * model.limb_count ..][0..model.limb_count],
        };
        const limbs: ?robot.LimbStiffness = if (limb_stiffness == .enabled) world_limbs else null;
        robot.servoTorques(model, &data, targets, moving, law, limbs, dt, accel_scratch, scratch, dense, full, torques);
        for (torques, 0..) |robot_torque, dof| {
            try expectEqual(robot_torque, state.applied_joint_forces.load(world, @intCast(dof)));
        }
    }
}

test "robotgpu: the twin's servo is robot.zig's, bit for bit - Geno, humanoid and KUKA, rest and motion, limbs too" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const models = [_]*const robot.Model{ &fixtures.geno.model, &fixtures.humanoid.model, &fixtures.kuka };
    for (models) |model| {
        for ([_]robotgpu.ServoMode{ .toward_rest, .toward_motion }) |mode| {
            // The law's one frequency, and each limb at its own stiffness.
            try expectTwinServo(gpa, model, mode, .disabled);
            try expectTwinServo(gpa, model, mode, .enabled);
        }
    }
}

/// What a stepped comparison exercised: the rows the twin's last step made and the rounds Newton took for them, summed
/// over the worlds - so a test can require that the constraints were met, not merely that nothing differed.
const ConstrainedStepsSeen = struct {
    rows: u32 = 0,
    rounds: u32 = 0,
};

/// THE TWIN STEPPED ONTO ITS LIMITS AGAINST robot.zig, STEP AFTER STEP: four worlds of `model`, each given its inputs
/// and posed around its joint limits (`limitTestPose`), a 0.05 margin on every ranged joint, the constraints on - the
/// contacts off, as the device makes no contact row yet, and Newton cold or warm (`warm_start`, MuJoCo's warm start:
/// each step's answer the next one's candidate start) - stepped `step_count` times by the whole step program on the
/// twin and by robot.zig's own `step`: every coordinate and velocity equal to the bit at the end. The rows, their
/// projection and Newton's answer are in every step, so any difference in any of them, at any step, would grow and
/// show.
fn expectTwinStepsOnLimits(
    gpa: Allocator,
    simulated: *const robot.Model,
    step_count: u32,
    warm_start: bool,
) !ConstrainedStepsSeen {
    var model: robot.Model = simulated.*;
    for (model.joint_range, model.joint_limit_margin) |range, *margin| {
        if (range != null) {
            margin.* = 0.05;
        }
    }
    model.opt.disable_constraints = false;
    model.opt.max_contacts = 0;
    model.opt.solver.algorithm = .newton;
    model.opt.warm_start = warm_start;
    const world_count: u32 = 4;
    const twin: Twin = try .init(&model, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    giveTwinWorldsInputs(&model, twin, world_count);
    const pose: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(pose);
    var posed_world: u32 = 0;
    while (posed_world < world_count) : (posed_world += 1) {
        limitTestPose(&model, posed_world, pose);
        for (pose, 0..) |coordinate_value, coordinate| {
            state.joint_positions.store(posed_world, @intCast(coordinate), coordinate_value);
        }
    }
    var twin_step: u32 = 0;
    while (twin_step < step_count) : (twin_step += 1) {
        inline for (robotgpu.step_program) |dispatch| {
            Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
        }
    }
    var seen: ConstrainedStepsSeen = .{};
    var data: robot.Data = try .init(gpa, &model);
    defer data.deinit();
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        giveRobotWorldInputs(&model, &data, world);
        limitTestPose(&model, world, data.joint_positions);
        // Each world from no warm start, as each of the twin's begins: one `Data` serves every world here, and would
        // hand the next world the last one's answer.
        data.forgetWarmStart();
        var robot_step: u32 = 0;
        while (robot_step < step_count) : (robot_step += 1) {
            robot.step(&model, &data);
        }
        for (data.joint_positions, 0..) |robot_position, coordinate| {
            try expectEqual(robot_position, state.joint_positions.load(world, @intCast(coordinate)));
        }
        for (data.joint_velocities, 0..) |robot_velocity, dof| {
            try expectEqual(robot_velocity, state.joint_velocities.load(world, @intCast(dof)));
        }
        // The last step's rows and rounds, the same on both - then counted.
        const twin_rows: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
        const twin_rounds: u32 = twin.layout.world_u.newton_iterations.load(world, 0);
        try expectEqual(data.constraint_count, twin_rows);
        try expectEqual(data.solver_iterations, twin_rounds);
        seen.rows += twin_rows;
        seen.rounds += twin_rounds;
    }
    return seen;
}

/// A FLOOR `floor_depth` ABOVE THE FIRST WORLD's LOWEST POINT (world 0 as `giveRobotWorldInputs` poses it), found under
/// a floor high above everything - where every geom's contact distance is how far its lowest point lies below that
/// floor - with a friction of 1: the robot stands in it from the first step. `data` is left posed as world 0, no
/// contact kept.
fn floorUnderFirstWorld(
    model: *const robot.Model,
    data: *robot.Data,
    floor_depth: f32,
) !robot.Floor {
    giveRobotWorldInputs(model, data, 0);
    robot.kinematics(model, data);
    const probe_height: f32 = 10.0;
    const probe: robot.Floor = .{ .plane = .{ .point = vec(0, 0, probe_height), .normal = vec(0, 0, 1) } };
    data.clearContacts();
    try robot.pushFloorContacts(model, data, probe);
    var lowest_distance: f32 = 0;
    for (data.contacts[0..data.contact_count]) |contact| {
        lowest_distance = @min(lowest_distance, contact.distance);
    }
    data.clearContacts();
    const floor_height: f32 = probe_height + lowest_distance + floor_depth;
    const ground: robot.Floor = .{
        .plane = .{ .point = vec(0, 0, floor_height), .normal = vec(0, 0, 1) },
        .friction = 1.0,
    };
    return ground;
}

/// The twin's worlds given the floor `ground` - its height, friction and margin - for the steps after.
fn giveTwinFloor(ground: robot.Floor) void {
    robotgpu.g.P.options.floor_contacts = .enabled;
    robotgpu.g.P.options.floor_height = ground.plane.point[2];
    robotgpu.g.P.options.floor_friction = ground.friction;
    robotgpu.g.P.options.floor_margin = ground.margin;
}

/// THE TWIN STEPPED ON THE FLOOR AGAINST robot.zig, STEP AFTER STEP: four worlds of `model` given their inputs, a
/// floor `floor_depth` above the first world's lowest point - so the robot stands in it from the first step - the
/// constraints on or off (`constraints`: off, robot.zig makes no row, its floor's included) and Newton cold or warm
/// (`warm_start`), stepped `step_count` times: the twin by the whole step
/// program with its floor, robot.zig by posing its bodies, pushing its floor's contacts (`pushFloorContacts`) and
/// stepping. Every coordinate and velocity equal to the bit at the end, and the last step's rows and rounds; returns
/// robot.zig's rows and rounds over every step of every world. The contacts' rows, their projection and Newton's
/// answer with them are in the steps, so a difference in any would grow and show.
fn expectTwinStepsOnFloor(
    gpa: Allocator,
    simulated: *const robot.Model,
    step_count: u32,
    warm_start: bool,
    constraints: robotgpu.Switch,
    floor_depth: f32,
) !ConstrainedStepsSeen {
    var model: robot.Model = simulated.*;
    model.opt.disable_constraints = constraints == .disabled;
    model.opt.solver.algorithm = .newton;
    model.opt.warm_start = warm_start;
    const world_count: u32 = 4;
    var data: robot.Data = try .init(gpa, &model);
    defer data.deinit();
    const ground: robot.Floor = try floorUnderFirstWorld(&model, &data, floor_depth);
    const twin: Twin = try .init(&model, world_count);
    giveTwinFloor(ground);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    giveTwinWorldsInputs(&model, twin, world_count);
    var twin_step: u32 = 0;
    while (twin_step < step_count) : (twin_step += 1) {
        inline for (robotgpu.step_program) |dispatch| {
            Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
        }
    }
    var seen: ConstrainedStepsSeen = .{};
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        giveRobotWorldInputs(&model, &data, world);
        // Each world from no warm start, as each of the twin's begins.
        data.forgetWarmStart();
        var robot_step: u32 = 0;
        while (robot_step < step_count) : (robot_step += 1) {
            // The bodies posed where the step begins - the twin's step poses them first too - then the floor's
            // contacts, then the step.
            robot.kinematics(&model, &data);
            data.clearContacts();
            try robot.pushFloorContacts(&model, &data, ground);
            robot.step(&model, &data);
            seen.rows += data.constraint_count;
            seen.rounds += data.solver_iterations;
        }
        for (data.joint_positions, 0..) |robot_position, coordinate| {
            try expectEqual(robot_position, state.joint_positions.load(world, @intCast(coordinate)));
        }
        for (data.joint_velocities, 0..) |robot_velocity, dof| {
            try expectEqual(robot_velocity, state.joint_velocities.load(world, @intCast(dof)));
        }
        // The last step's rows and rounds, the same on both.
        const twin_rows: u32 = twin.layout.world_u.constraint_row_count.load(world, 0);
        const twin_rounds: u32 = twin.layout.world_u.newton_iterations.load(world, 0);
        try expectEqual(data.constraint_count, twin_rows);
        try expectEqual(data.solver_iterations, twin_rounds);
    }
    return seen;
}

test "robotgpu: the twin's step on the floor is robot.zig's, step after step - Geno and the humanoid, warm and cold" {
    const gpa: Allocator = testing_allocator;
    const one_centimetre: f32 = 0.01;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const models = [_]*const robot.Model{ &fixtures.geno.model, &fixtures.humanoid.model };
    for (models) |model| {
        for ([_]bool{ false, true }) |warm_start| {
            const seen: ConstrainedStepsSeen =
                try expectTwinStepsOnFloor(gpa, model, 10, warm_start, .enabled, one_centimetre);
            // Contact rows were made and solved along the way, over rounds of Newton's - on robot.zig, step by step;
            // the twin's trajectory equal to its own says it solved the same.
            try expect(seen.rows > 0 and seen.rounds > 0);
        }
        // The model's constraints disabled: a floor makes no row, on either.
        const unconstrained: ConstrainedStepsSeen =
            try expectTwinStepsOnFloor(gpa, model, 10, true, .disabled, one_centimetre);
        try expectEqual(@as(u32, 0), unconstrained.rows);
    }
}

test "robotgpu: the twin's contacts buried deep are held at robot.zig's recovery cap - Geno half a metre down" {
    // A floor half a metre above Geno's lowest point buries his legs: his contacts' stiffness terms ask more than
    // `max_recovery_velocity` of separation per step (2 m/s, 1,000 m/s^2 at his 500 Hz), and robot.zig holds each
    // at that cap (`contactRecoveryCap`); the twin's projection holds it the same (`StepOptions.contact_recovery_cap`),
    // or its steps part from robot.zig's at once.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const half_a_metre: f32 = 0.5;
    const seen: ConstrainedStepsSeen = try expectTwinStepsOnFloor(gpa, &geno.model, 3, true, .enabled, half_a_metre);
    try expect(seen.rows > 0);
}

test "robotgpu: the twin's constrained step is robot.zig's, step after step - the KUKA and humanoid at limits" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const models = [_]*robot.Model{ &fixtures.kuka, &fixtures.humanoid.model };
    for (models) |model| {
        for ([_]bool{ false, true }) |warm_start| {
            const seen: ConstrainedStepsSeen = try expectTwinStepsOnLimits(gpa, model, 20, warm_start);
            // Rows were solved at the last step, over rounds of Newton's - or the test would pass on a step without
            // them.
            try expect(seen.rows > 0 and seen.rounds > 0);
        }
    }
}

/// THE TWIN STEPPED AGAINST robot.zig, STEP AFTER STEP: four worlds of `model`, each with its own state and inputs,
/// stepped `step_count` times by the whole step program (`robotgpu.step_program`, the list the device runs), and each
/// world stepped as many times by robot.zig's own `step` - the model's constraints disabled on both, as the device
/// does not simulate them - every coordinate, velocity and activation equal to the bit at the end. Any difference
/// in any kernel, at any step, would grow and show.
fn expectTwinSteps(gpa: Allocator, simulated: *const robot.Model, step_count: u32) !void {
    var model: robot.Model = simulated.*;
    model.opt.disable_constraints = true;
    const world_count: u32 = 4;
    const twin: Twin = try .init(&model, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    giveTwinWorldsInputs(&model, twin, world_count);
    var twin_step: u32 = 0;
    while (twin_step < step_count) : (twin_step += 1) {
        inline for (robotgpu.step_program) |dispatch| {
            Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
        }
    }
    var data: robot.Data = try .init(gpa, &model);
    defer data.deinit();
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        giveRobotWorldInputs(&model, &data, world);
        var robot_step: u32 = 0;
        while (robot_step < step_count) : (robot_step += 1) {
            robot.step(&model, &data);
        }
        for (data.joint_positions, 0..) |robot_position, coordinate| {
            try expectEqual(robot_position, state.joint_positions.load(world, @intCast(coordinate)));
        }
        for (data.joint_velocities, 0..) |robot_velocity, dof| {
            try expectEqual(robot_velocity, state.joint_velocities.load(world, @intCast(dof)));
        }
        for (data.activations, 0..) |robot_activation, index| {
            try expectEqual(robot_activation, state.activations.load(world, @intCast(index)));
        }
    }
}

/// The centre-of-mass stage on the twin against robot.zig's `comPos`, world by world: the same pose given to both,
/// every subtree's centre of mass, every body's inertia in its frame and every dof's motion axis, compared bit for bit.
fn expectTwinComPos(gpa: Allocator, simulated: *const robot.Model) !void {
    // The smooth dynamics, stage by stage: the model's constraints disabled, so the step's constraint program makes no
    // row and the step's acceleration is the free one, as robot.zig's stages below compute it.
    var model_value: robot.Model = simulated.*;
    model_value.opt.disable_constraints = true;
    const model: *const robot.Model = &model_value;
    const world_count: u32 = 4;
    const twin: Twin = try .init(model, world_count);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    poseTwinWorlds(model, twin, world_count);
    Twin.run("kinematics_branch", world_count * twin.counts.branch_count);
    Twin.run("subtree_centres_of_mass", world_count);
    Twin.run("body_inertias", world_count * twin.counts.body_count);
    Twin.run("dof_axes", world_count * twin.counts.dof_count);
    Twin.run("composite_inertias", world_count);
    Twin.run("mass_matrix_rows", world_count * twin.counts.dof_count);
    Twin.run("factor_mass_matrix", world_count);
    // Each world's joint velocities, then the velocity pass.
    var rate_world: u32 = 0;
    while (rate_world < world_count) : (rate_world += 1) {
        var rate_dof: u32 = 0;
        while (rate_dof < model.dof_count) : (rate_dof += 1) {
            state.joint_velocities.store(rate_world, rate_dof, testRate(rate_world, rate_dof));
        }
    }
    Twin.run("body_velocities_branch", world_count * twin.counts.branch_count);
    Twin.run("bias_accelerations_branch", world_count * twin.counts.branch_count);
    Twin.run("body_bias_forces", world_count * twin.counts.body_count);
    Twin.run("subtree_bias_forces", world_count);
    Twin.run("bias_joint_forces", world_count * twin.counts.dof_count);
    Twin.run("passive_joint_forces", world_count * twin.counts.dof_count);
    // Each world's controls and activations, then actuation.
    var control_world: u32 = 0;
    while (control_world < world_count) : (control_world += 1) {
        var actuator: u32 = 0;
        while (actuator < model.actuator_count) : (actuator += 1) {
            state.controls.store(control_world, actuator, testControl(control_world, actuator));
        }
        var activation: u32 = 0;
        while (activation < model.activation_count) : (activation += 1) {
            state.activations.store(control_world, activation, testActivation(control_world, activation));
        }
    }
    Twin.run("actuator_forces", world_count * twin.counts.actuator_count);
    Twin.run("actuator_joint_forces", world_count * twin.counts.dof_count);
    // Each world's applied forces, then the smooth forces and the smooth acceleration.
    var force_world: u32 = 0;
    while (force_world < world_count) : (force_world += 1) {
        var force_dof: u32 = 0;
        while (force_dof < model.dof_count) : (force_dof += 1) {
            state.applied_joint_forces.store(force_world, force_dof, testForce(force_world, force_dof));
        }
    }
    Twin.run("smooth_joint_forces", world_count * twin.counts.dof_count);
    Twin.run("solve_smooth_acceleration", world_count);
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        robotThroughForwardDynamics(model, &data, world);
        // Every actuator's length, velocity and force, every activation's rate, every dof's actuator force (robot.zig's
        // `actuation`).
        for (data.actuator_lengths, data.actuator_velocities, data.actuator_forces, 0..) |
            robot_length,
            robot_velocity,
            robot_force,
            actuator,
        | {
            const actuator_index: u32 = @intCast(actuator);
            try expectEqual(robot_length, state.actuator_lengths.load(world, actuator_index));
            try expectEqual(robot_velocity, state.actuator_velocities.load(world, actuator_index));
            try expectEqual(robot_force, state.actuator_forces.load(world, actuator_index));
        }
        for (data.activation_rates, 0..) |robot_rate, index| {
            try expectEqual(robot_rate, state.activation_rates.load(world, @intCast(index)));
        }
        for (data.actuator_joint_forces, 0..) |robot_joint_force, dof| {
            try expectEqual(robot_joint_force, state.actuator_joint_forces.load(world, @intCast(dof)));
        }
        // Every dof's smooth force, in robot.zig's order, and the smooth acceleration (robot.zig's `forwardDynamics`).
        var dof_index: u32 = 0;
        while (dof_index < model.dof_count) : (dof_index += 1) {
            const applied_force: f32 = data.applied_joint_forces[dof_index];
            const actuator_force: f32 = data.actuator_joint_forces[dof_index];
            const passive_force: f32 = data.passive_joint_forces[dof_index];
            const bias_force: f32 = data.bias_joint_forces[dof_index];
            const robot_smooth_force: f32 = applied_force + actuator_force + passive_force - bias_force;
            try expectEqual(robot_smooth_force, state.smooth_joint_forces.load(world, dof_index));
        }
        for (data.joint_accelerations, 0..) |robot_acceleration, dof| {
            try expectEqual(robot_acceleration, state.smooth_joint_accelerations.load(world, @intCast(dof)));
        }
        // Every dof's passive force (robot.zig's `passive`).
        for (data.passive_joint_forces, 0..) |robot_passive, dof| {
            try expectEqual(robot_passive, state.passive_joint_forces.load(world, @intCast(dof)));
        }
        // Every body's acceleration, every subtree's force, every dof's bias force (robot.zig's `rne`).
        var force_body: u32 = 0;
        while (force_body < model.body_count) : (force_body += 1) {
            const twin_acceleration: robot.Motion = state.body_bias_accelerations.loadMotion(world, force_body);
            const robot_acceleration: robot.Motion = data.body_bias_accelerations[force_body];
            try expect(@reduce(.And, twin_acceleration.ang == robot_acceleration.ang));
            try expect(@reduce(.And, twin_acceleration.lin == robot_acceleration.lin));
            const twin_force: robot.Force = state.subtree_bias_forces.loadForce(world, force_body);
            const robot_force: robot.Force = data.subtree_bias_forces[force_body];
            try expect(@reduce(.And, twin_force.ang == robot_force.ang));
            try expect(@reduce(.And, twin_force.lin == robot_force.lin));
        }
        for (data.bias_joint_forces, 0..) |robot_bias, dof| {
            try expectEqual(robot_bias, state.bias_joint_forces.load(world, @intCast(dof)));
        }
        // Every body's velocity and every dof's axis rate (robot.zig's `comVel`).
        var velocity_body: u32 = 0;
        while (velocity_body < model.body_count) : (velocity_body += 1) {
            const twin_velocity: robot.Motion = state.body_velocities.loadMotion(world, velocity_body);
            const robot_velocity: robot.Motion = data.body_velocities[velocity_body];
            try expect(@reduce(.And, twin_velocity.ang == robot_velocity.ang));
            try expect(@reduce(.And, twin_velocity.lin == robot_velocity.lin));
        }
        var rate_dof: u32 = 0;
        while (rate_dof < model.dof_count) : (rate_dof += 1) {
            const twin_axis_rate: robot.Motion = state.dof_axis_rates.loadMotion(world, rate_dof);
            const robot_axis_rate: robot.Motion = data.dof_axis_rates[rate_dof];
            try expect(@reduce(.And, twin_axis_rate.ang == robot_axis_rate.ang));
            try expect(@reduce(.And, twin_axis_rate.lin == robot_axis_rate.lin));
        }
        // The factor, its inverse pivots, and the smooth acceleration (robot.zig's `factorM` and `solveM`).
        for (data.mass_factor, 0..) |robot_factor, entry| {
            try expectEqual(robot_factor, state.mass_factor.load(world, @intCast(entry)));
        }
        for (data.mass_factor_inverse_diagonal, 0..) |robot_inverse_pivot, dof| {
            try expectEqual(robot_inverse_pivot, state.mass_factor_inverse_diagonal.load(world, @intCast(dof)));
        }
        var body: u32 = 0;
        while (body < model.body_count) : (body += 1) {
            const twin_centre: Vec = state.subtree_centres_of_mass.loadVec(world, body);
            const robot_centre: Vec = data.subtree_centres_of_mass[body];
            try expect(@reduce(.And, twin_centre == robot_centre));
            const twin_inertia: robot.Inertia = state.body_inertias.loadInertia(world, body);
            const robot_inertia: robot.Inertia = data.body_inertias[body];
            try expect(@reduce(.And, twin_inertia.diag == robot_inertia.diag));
            try expect(@reduce(.And, twin_inertia.off == robot_inertia.off));
            try expect(@reduce(.And, twin_inertia.h == robot_inertia.h));
            try expectEqual(robot_inertia.mass, twin_inertia.mass);
        }
        // The composite inertias and the mass matrix's stored entries (robot.zig's `crb`).
        body = 0;
        while (body < model.body_count) : (body += 1) {
            const twin_composite: robot.Inertia = state.composite_inertias.loadInertia(world, body);
            const robot_composite: robot.Inertia = data.composite_inertias[body];
            try expect(@reduce(.And, twin_composite.diag == robot_composite.diag));
            try expect(@reduce(.And, twin_composite.off == robot_composite.off));
            try expect(@reduce(.And, twin_composite.h == robot_composite.h));
            try expectEqual(robot_composite.mass, twin_composite.mass);
        }
        for (data.mass_matrix, 0..) |robot_entry, entry_index| {
            try expectEqual(robot_entry, state.mass_matrix.load(world, @intCast(entry_index)));
        }
        var dof: u32 = 0;
        while (dof < model.dof_count) : (dof += 1) {
            const twin_axis: robot.Motion = state.dof_axes.loadMotion(world, dof);
            try expect(@reduce(.And, twin_axis.ang == data.dof_axes[dof].ang));
            try expect(@reduce(.And, twin_axis.lin == data.dof_axes[dof].lin));
        }
    }
    // The constraint program, as the step runs it - no row, so Newton keeps each world's free acceleration - then the
    // velocity update and the advance, compared last, once every earlier stage has been.
    inline for (robotgpu.constraint_program) |dispatch| {
        Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
    }
    Twin.run("damped_velocity_changes", world_count);
    Twin.run("next_velocities", world_count * twin.counts.dof_count);
    Twin.run("next_activations", world_count * twin.counts.activation_count);
    Twin.run("bound_velocities", world_count * twin.counts.dof_count);
    Twin.run("next_positions", world_count * twin.counts.joint_count);
    var velocity_world: u32 = 0;
    while (velocity_world < world_count) : (velocity_world += 1) {
        robotThroughForwardDynamics(model, &data, velocity_world);
        robot.advanceEuler(model, &data, model.opt.timestep);
        if (model.has_dof_damping) {
            for (data.implicit_rhs, 0..) |robot_change, dof| {
                try expectEqual(robot_change, state.velocity_changes.load(velocity_world, @intCast(dof)));
            }
            // M's own factor, untouched on the twin - robot.zig refactors M to restore it.
            for (data.mass_factor, 0..) |robot_factor, entry| {
                try expectEqual(robot_factor, state.mass_factor.load(velocity_world, @intCast(entry)));
            }
        }
        for (data.joint_velocities, 0..) |robot_velocity, dof| {
            try expectEqual(robot_velocity, state.joint_velocities.load(velocity_world, @intCast(dof)));
        }
        // The rest of the advance (robot.zig's `advanceEuler`): the activations and every coordinate.
        for (data.activations, 0..) |robot_activation, index| {
            try expectEqual(robot_activation, state.activations.load(velocity_world, @intCast(index)));
        }
        for (data.joint_positions, 0..) |robot_position, coordinate| {
            try expectEqual(robot_position, state.joint_positions.load(velocity_world, @intCast(coordinate)));
        }
    }
}

test "robotgpu: on the twin, the dynamics after kinematics match robot.zig, bit for bit" {
    const gpa: Allocator = testing_allocator;
    var kuka_model: robot.Model = try kuka.Model.build(gpa);
    defer kuka_model.deinit();
    try expectTwinComPos(gpa, &kuka_model);
    // The same arm without damping - every fixture has damping, so this is what takes the velocity update's explicit
    // path, `velocity + dt * acceleration`. A shallow copy: only the damping and its flag change.
    const no_damping: []f32 = try gpa.alloc(f32, kuka_model.joint_count);
    defer gpa.free(no_damping);
    @memset(no_damping, 0);
    var undamped_kuka: robot.Model = kuka_model;
    undamped_kuka.joint_damping = no_damping;
    undamped_kuka.has_dof_damping = false;
    try expectTwinComPos(gpa, &undamped_kuka);
    var humanoid: robot_import.Imported = try modelFromMjcf(gpa, assets.humanoid_xml.bytes());
    defer humanoid.deinit();
    try expectTwinComPos(gpa, &humanoid.model);
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expectTwinComPos(gpa, &geno.model);
}

/// The two worlds' whole blocks, every array of both layouts but the copy table, compared to the bit - read from the
/// twin's arenas, which are the module's own arrays (`robotgpu.g.B`). The first difference is printed when `difference`
/// is `.reported`; a test that expects the worlds to differ passes `.quiet`, its error alone telling.
fn expectWorldsIdentical(
    twin: Twin,
    first: u32,
    second: u32,
    difference: enum { reported, quiet },
) !void {
    const numbers: robotgpu.WorldStateLayout = twin.layout.world_f;
    inline for (@typeInfo(robotgpu.WorldStateLayout).@"struct".field_names) |field_name| {
        const array: @FieldType(robotgpu.WorldStateLayout, field_name) = @field(numbers, field_name);
        var number: u32 = 0;
        while (number < array.stride) : (number += 1) {
            const first_value: f32 = robotgpu.g.B.world_f[array.offset + first * array.stride + number];
            const second_value: f32 = robotgpu.g.B.world_f[array.offset + second * array.stride + number];
            const first_bits: u32 = @bitCast(first_value);
            const second_bits: u32 = @bitCast(second_value);
            if (first_bits != second_bits) {
                if (difference == .reported) {
                    report.failure("\n{s}[{d}]: world {d} {d}, world {d} {d}\n", .{
                        field_name,
                        number,
                        first,
                        first_value,
                        second,
                        second_value,
                    });
                }
                return error.WorldsDiffer;
            }
        }
    }
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    inline for (@typeInfo(robotgpu.WorldIntegersLayout).@"struct".field_names) |field_name| {
        const is_copy_table: bool = comptime eql(u8, field_name, "copy_source");
        if (!is_copy_table) {
            const array: @FieldType(robotgpu.WorldIntegersLayout, field_name) = @field(integers, field_name);
            var number: u32 = 0;
            while (number < array.stride) : (number += 1) {
                const first_value: u32 = robotgpu.g.B.world_u[array.offset + first * array.stride + number];
                const second_value: u32 = robotgpu.g.B.world_u[array.offset + second * array.stride + number];
                if (first_value != second_value) {
                    if (difference == .reported) {
                        report.failure("\n{s}[{d}]: world {d} {d}, world {d} {d}\n", .{
                            field_name,
                            number,
                            first,
                            first_value,
                            second,
                            second_value,
                        });
                    }
                    return error.WorldsDiffer;
                }
            }
        }
    }
}

test "robotgpu: a world made a copy of another steps as its source does, every number to the bit" {
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const world_count: u32 = 4;
    const twin: Twin = try .init(&geno.model, world_count);
    // Every world its own pose and inputs, three steps in: the copy is taken mid-motion, its warm start set.
    giveTwinWorldsInputs(&geno.model, twin, world_count);
    const steps_before: u32 = 3;
    const steps_after: u32 = 10;
    var step: u32 = 0;
    while (step < steps_before) : (step += 1) {
        inline for (robotgpu.step_program) |dispatch| {
            Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
        }
    }
    // World 3 made a copy of world 1; the others keep their own.
    const source: u32 = 1;
    const copy: u32 = 3;
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        const entry: u32 = if (world == copy) robotgpu.copySourceEntry(source) else robotgpu.no_copy_source;
        integers.copy_source.store(world, 0, entry);
    }
    inline for (robotgpu.copy_program) |dispatch| {
        Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
    }
    try expectWorldsIdentical(twin, source, copy, .reported);
    // Ten more steps of every world: the copy and its source stay the same to the bit.
    step = 0;
    while (step < steps_after) : (step += 1) {
        inline for (robotgpu.step_program) |dispatch| {
            Twin.run(dispatch.kernel, robotgpu.invocationCount(dispatch.invocations, twin.counts));
        }
    }
    try expectWorldsIdentical(twin, source, copy, .reported);
    // And it was a real copy: world 3 had differed from world 1 before it.
    try expectError(error.WorldsDiffer, expectWorldsIdentical(twin, source, 2, .quiet));
}

test "robotgpu: the twin steps as robot.zig does, every world to the bit after twenty steps" {
    const gpa: Allocator = testing_allocator;
    const step_count: u32 = 20;
    // The simple models, one mechanism each.
    const simple_models = [_][]const u8{ single_pendulum_xml, double_pendulum_xml, free_body_xml, ball_chain_xml };
    for (simple_models) |source| {
        var simple: robot_import.Imported = try modelFromMjcf(gpa, source);
        defer simple.deinit();
        try expectTwinSteps(gpa, &simple.model, step_count);
    }
    var kuka_model: robot.Model = try kuka.Model.build(gpa);
    defer kuka_model.deinit();
    try expectTwinSteps(gpa, &kuka_model, step_count);
    // The same arm without damping: the velocity update's explicit path, step after step.
    const no_damping: []f32 = try gpa.alloc(f32, kuka_model.joint_count);
    defer gpa.free(no_damping);
    @memset(no_damping, 0);
    var undamped_kuka: robot.Model = kuka_model;
    undamped_kuka.joint_damping = no_damping;
    undamped_kuka.has_dof_damping = false;
    try expectTwinSteps(gpa, &undamped_kuka, step_count);
    var humanoid: robot_import.Imported = try modelFromMjcf(gpa, assets.humanoid_xml.bytes());
    defer humanoid.deinit();
    try expectTwinSteps(gpa, &humanoid.model, step_count);
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expectTwinSteps(gpa, &geno.model, step_count);
    // The only robot here whose actuators carry a state: an integrator and two filters, beside a servo with none.
    var arm_model: robot.Model = try sites_and_activations_arm.Model.build(gpa);
    defer arm_model.deinit();
    try expectEqual(@as(u32, 3), arm_model.activation_count);
    try expectTwinSteps(gpa, &arm_model, step_count);
}

test "Newton's warm start: the humanoid stepping into its limits - each state's answer the same either way" {
    // Each state solved twice, from the free acceleration and from the last step's, then stepped on the warm answer:
    // the same lowest point either way, to f32's convergence. (`forward` keeps no warm start - only `step` does - so
    // the cold solve leaves the warm one's start alone.) NOT fewer rounds: here the warm start costs them - 181 against
    // 166, measured Nov 3 - for the reason under `solveNewton`'s THE START; the Go1's test is where it saves them.
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    const model: *robot.Model = &fixtures.humanoid.model;
    for (model.joint_range, model.joint_limit_margin) |range, *margin| {
        if (range != null) {
            margin.* = 0.05;
        }
    }
    model.opt.solver.algorithm = .newton;
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    giveRobotWorldInputs(model, &data, 0);
    limitTestPose(model, 0, data.joint_positions);
    const cold_answer: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(cold_answer);
    var cold_rounds: u32 = 0;
    var warm_rounds: u32 = 0;
    var largest_gap: f32 = 0;
    var steps_with_rows: u32 = 0;
    for (0..100) |_| {
        model.opt.warm_start = false;
        robot.forward(model, &data);
        @memcpy(cold_answer, data.joint_accelerations);
        cold_rounds += data.solver_iterations;
        model.opt.warm_start = true;
        robot.step(model, &data);
        warm_rounds += data.solver_iterations;
        steps_with_rows += @intFromBool(data.constraint_count > 0);
        var largest: f32 = 0;
        var gap: f32 = 0;
        for (cold_answer, data.warmstart_accelerations) |cold, warm| {
            largest = @max(largest, @abs(cold));
            gap = @max(gap, @abs(warm - cold));
        }
        largest_gap = @max(largest_gap, gap / @max(largest, 1.0));
    }
    // The run had rows to solve, both starts were solved, and the answers agree.
    try expect(steps_with_rows > 50);
    try expect(cold_rounds > 0 and warm_rounds > 0);
    try expect(largest_gap < 1.0e-4);
}

test "robotgpu: a record's moment says the decision before it failed where it lost or ended at a loss, and only there" {
    // Each decision's flags as the judgement and the pushes leave them, and the moment of the next record
    // (`recordMomentOf`): its stretch broken by an episode's end or a push, and the decision before FAILED where it
    // lost the reference or ended its episode at a loss - a loss, a loss without an aftermath, an aftermath run out.
    // A return, an episode capped and a push are no failures.
    const Flag = robotgpu.EpisodeFlag;
    const Case = struct { flags: []const Flag, breaks_stretch: bool, failed: bool };
    const cases = [_]Case{
        .{ .flags = &.{}, .breaks_stretch = false, .failed = false },
        .{ .flags = &.{ .lost, .aftermath_begins }, .breaks_stretch = false, .failed = true },
        .{ .flags = &.{ .lost, .finished, .ends_at_loss }, .breaks_stretch = true, .failed = true },
        .{ .flags = &.{ .in_aftermath, .finished, .ends_at_loss }, .breaks_stretch = true, .failed = true },
        .{ .flags = &.{ .in_aftermath, .returned }, .breaks_stretch = false, .failed = false },
        .{ .flags = &.{ .finished, .capped }, .breaks_stretch = true, .failed = false },
        .{ .flags = &.{.pushed}, .breaks_stretch = true, .failed = false },
    };
    for (cases) |case| {
        var flags: u32 = 0;
        for (case.flags) |flag| {
            flags |= robotgpu.episodeFlagBit(flag);
        }
        const episode_steps: u32 = 7;
        const aftermath_steps_left: u32 = 0;
        const moment: robot.RecordMoment = robotgpu.recordMomentOf(flags, episode_steps, aftermath_steps_left);
        try expectEqual(case.breaks_stretch, moment.starts_segment);
        try expectEqual(case.failed, moment.previous_decision_failed);
        try expectEqual(episode_steps, moment.episode_step);
        // A label is the host's to say, from the world's plan.
        try expect(!moment.labelled);
    }
}

/// The balls' rotation boxes `boxes` written into the twin's table, as the tracking settings write them
/// (`CpuTwin.setTracking`) - every joint's twelve numbers, a joint with no box all zero.
fn setTwinBoxes(twin: Twin, boxes: []const ?robot.RotationBox) void {
    const boxes_at: u32 = twin.layout.model_f.ball_boxes.at(0);
    const box_numbers: []f32 = robotgpu.g.B.model_f[boxes_at..][0 .. 12 * twin.counts.joint_count];
    robotgpu.rotationBoxNumbers(boxes, box_numbers);
}

/// The twin's table of boxes cleared: the model's constants are not cleared by a new twin (`CpuTwin.initTracking`
/// packs the model over them), and a box left behind would hold the next test's targets.
fn clearTwinBoxes(twin: Twin) void {
    const boxes_at: u32 = twin.layout.model_f.ball_boxes.at(0);
    @memset(robotgpu.g.B.model_f[boxes_at..][0 .. 12 * twin.counts.joint_count], 0);
}

/// THE TWIN's TARGETS FOR WORLDS COMMANDED BY POSE AGAINST robot.zig's: four worlds of `model`, every one commanded by
/// pose, each its own command with numbers past -1 and 1 among them - so a box's and a limit's holds are met - and the
/// balls' boxes drawn from a clip as a fleet draws them, or none (`draws_boxes`: the balls then on the tracker's
/// reach); the twin's `reference_targets`, and robot.zig's `poseCommandTargets` on each world's command with the same
/// boxes and reach. Every coordinate of every joint but a free root equal to the bit; a free root's aim stays the
/// reference's, which no servo drives.
fn expectTwinPoseCommandTargets(
    gpa: Allocator,
    model: *const robot.Model,
    draws_boxes: bool,
) !void {
    const world_count: u32 = 4;
    const frame_count: u32 = 5;
    const poses: []f32 = try testClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const clips = [_]robotgpu.ClipPoses{.{ .poses = poses, .frame_count = frame_count, .frame_time = 0.1 }};
    const twin: Twin = try .initTracking(model, world_count, &clips);
    defer clearTwinBoxes(twin);
    const boxes: []?robot.RotationBox = try gpa.alloc(?robot.RotationBox, model.joint_count);
    defer gpa.free(boxes);
    @memset(boxes, null);
    if (draws_boxes) {
        const box_margin: f32 = 0.1745;
        robot.rotationBoxes(model, poses, frame_count, box_margin, boxes);
    }
    setTwinBoxes(twin, boxes);
    const reach: f32 = 0.6;
    robotgpu.g.P.options.action_scale = reach;
    // World 0 a tracker, the worlds after it commanded by pose: a lane after a planner's candidates.
    const first_pose_world: u32 = 1;
    const pose_world_count: u32 = world_count - first_pose_world;
    const pose_worlds: robot.PoseCommandWorlds = .{ .first = first_pose_world, .count = pose_world_count };
    robotgpu.g.P.options.setPoseCommandWorlds(pose_worlds);
    const action_count: usize = robot.actionSize(model);
    const commands: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(commands);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        twin.setWorldClip(world, 0, world);
        const world_commands: []f32 = commands[world * action_count ..][0..action_count];
        for (world_commands, 0..) |*command, index| {
            // In [-1.4, 1.4]: a share of every world's numbers past a box's corner or a limit.
            const phase: f32 = 1.3 * _f32(index + 1) + 0.7 * _f32(world);
            command.* = 1.4 * @sin(phase);
            state.actions.store(world, @intCast(index), command.*);
        }
    }
    // The filter at its default, 1: each world's applied command becomes its command exactly.
    Twin.run("filter_actions", world_count * twin.counts.action_count);
    Twin.run("reference_targets", world_count * twin.counts.joint_count);
    const targets: []f32 = try gpa.alloc(f32, model.coordinate_count);
    defer gpa.free(targets);
    world = first_pose_world;
    while (world < world_count) : (world += 1) {
        const world_commands: []const f32 = commands[world * action_count ..][0..action_count];
        robot.poseCommandTargets(model, boxes, reach, world_commands, model.reference_joint_positions, targets);
        for (0..model.joint_count) |joint| {
            if (model.joint_type[joint] == .free) {
                continue;
            }
            const first: usize = model.joint_first_coordinate[joint];
            const count: usize = model.joint_type[joint].posCount();
            for (first..first + count) |coordinate| {
                try expectEqual(targets[coordinate], state.servo_targets.load(world, @intCast(coordinate)));
            }
        }
    }
}

test "robotgpu: the twin's targets for worlds commanded by pose are robot.zig's, bit for bit - Geno and the humanoid" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    // Each of the three ranges: Geno's balls in their boxes, then without boxes, on the tracker's reach; the humanoid's
    // hinges, each between its limits.
    try expectTwinPoseCommandTargets(gpa, &fixtures.geno.model, true);
    try expectTwinPoseCommandTargets(gpa, &fixtures.geno.model, false);
    try expectTwinPoseCommandTargets(gpa, &fixtures.humanoid.model, true);
}

/// A CLIP OF SMOOTH MOTION AT THE PHYSICS RATE for the checks of pose commands: `frame_count` frames of `model`'s
/// coordinates, a frame a physics step, the model's reference pose with every actuated dof swinging on a sine of its
/// own - a fifth to a half of a radian, a third of a turn to a turn and a half a second, so a joint moves at up to
/// about five radians a second, a limb's pace in a quick motion - and the free root held. Owned by the caller.
fn swingingClipPoses(gpa: Allocator, model: *const robot.Model, frame_count: u32) ![]f32 {
    const coordinate_count: usize = model.coordinate_count;
    const poses: []f32 = try gpa.alloc(f32, frame_count * coordinate_count);
    errdefer gpa.free(poses);
    const offsets: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(offsets);
    const root_dofs: usize = robot.rootDofCount(model);
    const frame_seconds: f32 = model.opt.timestep;
    for (0..frame_count) |frame| {
        const seconds: f32 = frame_seconds * _f32(frame);
        @memset(offsets, 0);
        for (offsets[root_dofs..], 0..) |*offset, number| {
            const amplitude: f32 = 0.2 + 0.15 * _f32(number % 3);
            const turns_a_second: f32 = 0.33 + 0.4 * _f32(number % 4);
            const phase_turns: f32 = 0.11 * _f32(number);
            offset.* = amplitude * sinTurns(turns_a_second * seconds + phase_turns);
        }
        const pose: []f32 = poses[frame * coordinate_count ..][0..coordinate_count];
        @memcpy(pose, model.reference_joint_positions);
        robot.integratePos(model, pose, offsets, 1.0);
    }
    return poses;
}

/// THE POSE RECORDS, AND A POSE WORLD's ACTION IN A TRACKER's FORM, on `model` with its balls' boxes drawn from a
/// swinging clip: three worlds at the same frame of it - world 0 commanded by pose, worlds 1 and 2 trackers begun
/// alike - on a twin made with pose records (`robotgpu.SimShape.records_pose_commands`), the clip carrying reference
/// features of zeros so its records are packed.
///
///     a pose world begins        every world flagged as begun: `start_pose_commands` gives world 0 the pose command
///     holding its start pose     of its pose as its action given, applied and before (`robot.poseCommandsOf`), bit
///                                for bit, and leaves the trackers at rest
///     the choice before its      every world given a choice and explored (`explore_actions`): the choice as it
///     noise                      was is kept (`clean_chosen_actions`), bit for bit, and the noise is in what is given
///     the two aims               world 2's choice put back as it was before the noise - world 1 without its
///                                exploration. Given and aimed (`filter_decision`, `aim_pose_commands`): world 2's
///                                two aims are one number; world 1's clean aim is world 2's aim, bit for bit, and
///                                not its own acted one
///     a decision's pose record   each world's (`record_rows`, `robot.PoseRecordLayout`): its aim as taken, its aim
///                                without its noise, its limbs' stiffnesses as asked before the noise, bit for bit
///     a tracker's form           world 1 given world 0's recorded action, as the tracker it is, aims where world
///                                0's command aims: its decision re-expressed is world 0's to a ten-thousandth
fn expectTwinPoseRecords(gpa: Allocator, model: *const robot.Model) !void {
    const world_count: u32 = 3;
    const frame_count: u32 = 8;
    const poses: []f32 = try swingingClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const feature_count: usize = robot.localSize(model.body_count);
    const features: []f32 = try gpa.alloc(f32, frame_count * feature_count);
    defer gpa.free(features);
    @memset(features, 0);
    const body_numbers: usize = frame_count * model.body_count * robot.reference_body_numbers;
    const bodies: []f32 = try gpa.alloc(f32, body_numbers);
    defer gpa.free(bodies);
    @memset(bodies, 0);
    const clips = [_]robotgpu.ClipPoses{.{
        .poses = poses,
        .frame_count = frame_count,
        .frame_time = model.opt.timestep,
        .reference_features = features,
        .reference_bodies = bodies,
    }};
    const shape: robotgpu.SimShape = .{ .records_pose_commands = true };
    const twin: Twin = try .initTrackingShaped(model, world_count, &clips, shape);
    defer clearTwinBoxes(twin);
    const boxes: []?robot.RotationBox = try gpa.alloc(?robot.RotationBox, model.joint_count);
    defer gpa.free(boxes);
    const box_margin: f32 = 0.1745;
    robot.rotationBoxes(model, poses, frame_count, box_margin, boxes);
    setTwinBoxes(twin, boxes);
    const reach: f32 = 0.6;
    const options: *robotgpu.StepOptions = &robotgpu.g.P.options;
    options.setActionScale(reach);
    options.decision_physics_steps = 2;
    options.setPoseCommandWorlds(.{ .first = 0, .count = 1 });
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const start_frame: u32 = 2;
    const start_pose: []const f32 = poses[start_frame * model.coordinate_count ..][0..model.coordinate_count];
    const began: u32 = robotgpu.episodeFlagBit(.finished);
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        twin.setWorldClip(world, 0, start_frame);
        state.joint_positions.storeAll(world, start_pose);
        integers.episode_flags.store(world, 0, began);
    }
    // A POSE WORLD BEGINS HOLDING ITS START POSE; the trackers are left at rest.
    const joint_invocations: u32 = world_count * twin.counts.joint_count;
    Twin.run("start_pose_commands", joint_invocations);
    const joint_numbers: usize = robot.actionSize(model);
    const start_commands: []f32 = try gpa.alloc(f32, joint_numbers);
    defer gpa.free(start_commands);
    robot.poseCommandsOf(model, boxes, reach, start_pose, start_commands);
    for (start_commands, 0..) |command, joint_number| {
        const command_at: u32 = @intCast(joint_number);
        try expectEqual(command, state.actions.load(0, command_at));
        try expectEqual(command, state.applied_actions.load(0, command_at));
        try expectEqual(command, state.previous_actions.load(0, command_at));
        try expectEqual(@as(f32, 0), state.actions.load(1, command_at));
    }
    // THE DECISION: the pose world chooses a command inside its ranges, from its start's; the two trackers the same
    // offsets, from the same action given before. Every limb's stiffness is chosen too.
    const action_count: u32 = twin.counts.action_count;
    const choices: []f32 = try gpa.alloc(f32, world_count * action_count);
    defer gpa.free(choices);
    var number: u32 = 0;
    while (number < action_count) : (number += 1) {
        const phase_turns: f32 = 0.21 * _f32(number + 1);
        const pose_choice: f32 = 0.8 * sinTurns(phase_turns);
        const tracker_choice: f32 = 0.5 * sinTurns(phase_turns + 0.1);
        const tracker_before: f32 = 0.2 * sinTurns(0.13 * _f32(number + 1));
        choices[number] = pose_choice;
        state.chosen_actions.store(0, number, pose_choice);
        var tracker: u32 = 1;
        while (tracker < world_count) : (tracker += 1) {
            choices[tracker * action_count + number] = tracker_choice;
            state.chosen_actions.store(tracker, number, tracker_choice);
            state.actions.store(tracker, number, tracker_before);
            state.applied_actions.store(tracker, number, tracker_before);
        }
    }
    options.decision_filter = 0.25;
    options.decision_stiffness_filter = 0.5;
    options.exploration_spread = 0.3;
    options.decision_number = 7;
    // THE CHOICE BEFORE ITS NOISE: kept as it was, for every world; the noise is in what is given.
    Twin.run("explore_actions", world_count);
    var numbers_explored: u32 = 0;
    world = 0;
    while (world < world_count) : (world += 1) {
        number = 0;
        while (number < action_count) : (number += 1) {
            const choice: f32 = choices[world * action_count + number];
            try expectEqual(choice, state.clean_chosen_actions.load(world, number));
            numbers_explored += @intFromBool(state.chosen_actions.load(world, number) != choice);
        }
    }
    try expect(numbers_explored >= world_count * joint_numbers / 2);
    // World 2 is world 1 without its exploration: its choice as it was before the noise.
    number = 0;
    while (number < action_count) : (number += 1) {
        state.chosen_actions.store(2, number, state.clean_chosen_actions.load(2, number));
    }
    // THE TWO AIMS: given, then aimed.
    Twin.run("filter_decision", world_count);
    number = 0;
    while (number < action_count) : (number += 1) {
        const given_without_noise: f32 = state.actions.load(2, number);
        try expectEqual(given_without_noise, state.clean_actions.load(2, number));
        try expectEqual(given_without_noise, state.clean_actions.load(1, number));
    }
    Twin.run("aim_pose_commands", joint_invocations);
    Twin.run("record_rows", world_count);
    const command_numbers: u32 = twin.counts.record_pose_command_numbers;
    try expectEqual(_u32(joint_numbers), command_numbers);
    var aims_moved_by_noise: u32 = 0;
    var command_number: u32 = 0;
    while (command_number < command_numbers) : (command_number += 1) {
        const aim_without_noise: f32 = state.aimed_pose_commands.load(2, command_number);
        try expectEqual(aim_without_noise, state.clean_pose_commands.load(2, command_number));
        try expectEqual(aim_without_noise, state.clean_pose_commands.load(1, command_number));
        const acted: f32 = state.aimed_pose_commands.load(1, command_number);
        aims_moved_by_noise += @intFromBool(acted != aim_without_noise);
    }
    // Some joints' targets are held at their boxes with or without the noise; the others' aims moved.
    try expect(aims_moved_by_noise > 0);
    // A DECISION's POSE RECORD: the aim as taken, the aim without its noise, the limbs' stiffnesses as asked.
    const pose_layout: robot.PoseRecordLayout = .{
        .joint_numbers = command_numbers,
        .limb_count = twin.counts.limb_count,
    };
    world = 0;
    while (world < world_count) : (world += 1) {
        command_number = 0;
        while (command_number < command_numbers) : (command_number += 1) {
            const acted: f32 = state.aimed_pose_commands.load(world, command_number);
            const clean: f32 = state.clean_pose_commands.load(world, command_number);
            try expectEqual(acted, state.pose_records.load(world, pose_layout.actedAimAt() + command_number));
            try expectEqual(clean, state.pose_records.load(world, pose_layout.cleanAimAt() + command_number));
        }
        var limb: u32 = 0;
        while (limb < pose_layout.limb_count) : (limb += 1) {
            const asked: f32 = choices[world * action_count + command_numbers + limb];
            try expectEqual(asked, state.pose_records.load(world, pose_layout.cleanStiffnessesAt() + limb));
        }
    }
    // A TRACKER's FORM: world 0's recorded joints' numbers given to world 1, applied whole, and its decision aimed.
    const action_at: u32 = @intCast(feature_count);
    number = 0;
    while (number < joint_numbers) : (number += 1) {
        const offset: f32 = state.records.load(0, action_at + number);
        state.actions.store(1, number, offset);
        state.applied_actions.store(1, number, offset);
    }
    Twin.run("aim_pose_commands", joint_invocations);
    number = 0;
    while (number < joint_numbers) : (number += 1) {
        const commanded: f32 = state.aimed_pose_commands.load(0, number);
        const tracked: f32 = state.aimed_pose_commands.load(1, number);
        try expectApproxEqAbs(commanded, tracked, 1e-4);
    }
}

test "robotgpu: a pose record - a decision's aim as taken and without its noise; a pose world's as a tracker's" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    try expectTwinPoseRecords(gpa, &fixtures.geno.model);
    try expectTwinPoseRecords(gpa, &fixtures.humanoid.model);
}

/// A STUDENT's LANE TAUGHT BY ITS TEACHER, on `model` with its balls' boxes drawn from a swinging clip: three worlds at
/// the same frame of it, the physics-rate filter at 1 as a lane asks. World 0 is commanded by pose and a student acts
/// in it (`StepOptions.lane_student_acts`); world 1 is a tracker beside it; world 2 is A TRACKER IN WORLD 0's PLACE -
/// the same pose, the same reference, its action before world 0's own in a tracker's form (`tracker_actions`).
///
///     the policy's reading       world 0's action before in a tracker's form, each joint's number held inside a
///                                bound for the policy to read (`policy_actions_before`); a tracker's own is not
///                                held; and world 2 is given the TRUE one, which the label's filter must use
///     the policy's choice kept   world 0's choice is the policy's, a tracker's offsets; its correction is a student's
///                                action less that choice. After the corrections are added the world's choice is the
///                                student's action, and its clean choice the policy's, bit for bit; the exploration
///                                leaves the clean choice as it is
///     the teacher's decision     world 2 is given the same choice with no correction and no noise. Its action is the
///                                decision a tracker takes in world 0's place: world 0's clean action, bit for bit
///     the teacher's aim          world 0's clean aim is world 2's aim, bit for bit - and is not world 0's own acted
///                                aim, the student's decision
///     the lane's pose record     the student's aim as taken, the teacher's aim, and the limbs' stiffnesses the
///                                policy asked
fn expectTwinLaneTeacher(gpa: Allocator, model: *const robot.Model) !void {
    const world_count: u32 = 3;
    const frame_count: u32 = 8;
    const poses: []f32 = try swingingClipPoses(gpa, model, frame_count);
    defer gpa.free(poses);
    const feature_count: usize = robot.localSize(model.body_count);
    const features: []f32 = try gpa.alloc(f32, frame_count * feature_count);
    defer gpa.free(features);
    @memset(features, 0);
    const body_numbers: usize = frame_count * model.body_count * robot.reference_body_numbers;
    const bodies: []f32 = try gpa.alloc(f32, body_numbers);
    defer gpa.free(bodies);
    @memset(bodies, 0);
    const clips = [_]robotgpu.ClipPoses{.{
        .poses = poses,
        .frame_count = frame_count,
        .frame_time = model.opt.timestep,
        .reference_features = features,
        .reference_bodies = bodies,
    }};
    const shape: robotgpu.SimShape = .{ .records_pose_commands = true };
    const twin: Twin = try .initTrackingShaped(model, world_count, &clips, shape);
    defer clearTwinBoxes(twin);
    const boxes: []?robot.RotationBox = try gpa.alloc(?robot.RotationBox, model.joint_count);
    defer gpa.free(boxes);
    const box_margin: f32 = 0.1745;
    robot.rotationBoxes(model, poses, frame_count, box_margin, boxes);
    setTwinBoxes(twin, boxes);
    const reach: f32 = 0.6;
    const options: *robotgpu.StepOptions = &robotgpu.g.P.options;
    options.setActionScale(reach);
    options.setActionFilter(1.0, 1.0);
    options.decision_physics_steps = 2;
    options.setPoseCommandWorlds(.{ .first = 0, .count = 1 });
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const start_frame: u32 = 2;
    const start_pose: []const f32 = poses[start_frame * model.coordinate_count ..][0..model.coordinate_count];
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        twin.setWorldClip(world, 0, start_frame);
        state.joint_positions.storeAll(world, start_pose);
    }
    // WORLD 0's COMMAND BEFORE: the pose command of its pose moved a little, inside its ranges; a stiffness a limb.
    const joint_numbers: u32 = @intCast(robot.actionSize(model));
    const action_count: u32 = twin.counts.action_count;
    const start_commands: []f32 = try gpa.alloc(f32, joint_numbers);
    defer gpa.free(start_commands);
    robot.poseCommandsOf(model, boxes, reach, start_pose, start_commands);
    var number: u32 = 0;
    while (number < action_count) : (number += 1) {
        const is_joint: bool = number < joint_numbers;
        const moved: f32 = 0.1 * sinTurns(0.17 * _f32(number + 1));
        const command_before: f32 = if (is_joint) start_commands[number] + moved else 0.3 + moved;
        state.actions.store(0, number, command_before);
        state.applied_actions.store(0, number, command_before);
    }
    // The action before in a tracker's form: world 0's own - and world 2 holds exactly that, as the tracker in world
    // 0's place it is. THE POLICY's READING OF IT is held inside a bound (`StepOptions.lane_action_hold`), small
    // enough here that some of world 0's joints are past it: those read at the bound, the others and the limbs'
    // stiffnesses as they are; a tracker's world reads its own action whatever its size.
    const hold: f32 = 0.02;
    options.setLaneActionHold(hold);
    number = 0;
    while (number < action_count) : (number += 1) {
        state.actions.store(1, number, 0.9 * sinTurns(0.11 * _f32(number + 1)));
    }
    Twin.run("tracker_actions", world_count);
    var offsets_not_zero: u32 = 0;
    var numbers_held: u32 = 0;
    number = 0;
    while (number < action_count) : (number += 1) {
        const before_as_tracker: f32 = state.tracker_actions.load(0, number);
        const is_joint: bool = number < joint_numbers;
        const read: f32 = if (is_joint) robot.heldActionBefore(before_as_tracker, hold) else before_as_tracker;
        try expectEqual(read, state.policy_actions_before.load(0, number));
        try expectEqual(state.actions.load(1, number), state.policy_actions_before.load(1, number));
        numbers_held += @intFromBool(read != before_as_tracker);
        state.actions.store(2, number, before_as_tracker);
        state.applied_actions.store(2, number, before_as_tracker);
        offsets_not_zero += @intFromBool(before_as_tracker != 0);
    }
    try expect(offsets_not_zero >= joint_numbers / 2);
    try expect(numbers_held > 0);
    // THE CHOICES: the policy's at every world, a tracker's offsets; world 0's correction a student's action less it.
    const policy_choices: []f32 = try gpa.alloc(f32, action_count);
    defer gpa.free(policy_choices);
    const student_actions: []f32 = try gpa.alloc(f32, action_count);
    defer gpa.free(student_actions);
    number = 0;
    while (number < action_count) : (number += 1) {
        const phase_turns: f32 = 0.21 * _f32(number + 1);
        policy_choices[number] = 0.5 * sinTurns(phase_turns + 0.1);
        student_actions[number] = 0.7 * sinTurns(phase_turns + 0.4);
        world = 0;
        while (world < world_count) : (world += 1) {
            state.chosen_actions.store(world, number, policy_choices[number]);
            state.flow_corrections.store(world, number, 0);
        }
        state.flow_corrections.store(0, number, student_actions[number] - policy_choices[number]);
    }
    options.flow_corrections = .enabled;
    options.lane_student_acts = .enabled;
    options.decision_filter = 0.25;
    options.decision_stiffness_filter = 0.5;
    options.exploration_spread = 0.3;
    options.decision_number = 7;
    // THE POLICY's CHOICE KEPT, the student's action given in its place.
    Twin.run("add_flow_corrections", world_count);
    number = 0;
    while (number < action_count) : (number += 1) {
        const correction: f32 = student_actions[number] - policy_choices[number];
        try expectEqual(policy_choices[number], state.clean_chosen_actions.load(0, number));
        try expectEqual(policy_choices[number] + correction, state.chosen_actions.load(0, number));
        try expectEqual(policy_choices[number], state.chosen_actions.load(2, number));
    }
    Twin.run("explore_actions", world_count);
    number = 0;
    while (number < action_count) : (number += 1) {
        // The exploration keeps a tracker's own choice, and leaves the lane world's teacher's where it is.
        try expectEqual(policy_choices[number], state.clean_chosen_actions.load(0, number));
        try expectEqual(policy_choices[number], state.clean_chosen_actions.load(1, number));
        // World 2 takes the choice without its noise.
        state.chosen_actions.store(2, number, policy_choices[number]);
    }
    // THE TEACHER's DECISION: world 0's clean action is the action of the tracker in its place.
    Twin.run("filter_decision", world_count);
    number = 0;
    while (number < action_count) : (number += 1) {
        try expectEqual(state.actions.load(2, number), state.clean_actions.load(0, number));
    }
    // THE TEACHER's AIM: world 0's clean aim is that tracker's aim, and not the student's own.
    const joint_invocations: u32 = world_count * twin.counts.joint_count;
    Twin.run("aim_pose_commands", joint_invocations);
    var aims_apart: u32 = 0;
    number = 0;
    while (number < joint_numbers) : (number += 1) {
        const teachers_aim: f32 = state.aimed_pose_commands.load(2, number);
        try expectEqual(teachers_aim, state.clean_pose_commands.load(0, number));
        aims_apart += @intFromBool(state.aimed_pose_commands.load(0, number) != teachers_aim);
    }
    try expect(aims_apart >= joint_numbers / 2);
    // THE LANE's POSE RECORD: the student's aim as taken, the teacher's aim, the stiffnesses the policy asked.
    Twin.run("record_rows", world_count);
    const pose_layout: robot.PoseRecordLayout = .{
        .joint_numbers = joint_numbers,
        .limb_count = twin.counts.limb_count,
    };
    number = 0;
    while (number < joint_numbers) : (number += 1) {
        const students_aim: f32 = state.aimed_pose_commands.load(0, number);
        const teachers_aim: f32 = state.clean_pose_commands.load(0, number);
        try expectEqual(students_aim, state.pose_records.load(0, pose_layout.actedAimAt() + number));
        try expectEqual(teachers_aim, state.pose_records.load(0, pose_layout.cleanAimAt() + number));
    }
    var limb: u32 = 0;
    while (limb < pose_layout.limb_count) : (limb += 1) {
        const asked: f32 = policy_choices[joint_numbers + limb];
        try expectEqual(asked, state.pose_records.load(0, pose_layout.cleanStiffnessesAt() + limb));
    }
}

test "robotgpu: a student's lane taught by its teacher - the policy's choice kept, aimed as a tracker in its place" {
    const gpa: Allocator = testing_allocator;
    var fixtures: Fixtures = try .load(gpa);
    defer fixtures.deinit();
    try expectTwinLaneTeacher(gpa, &fixtures.geno.model);
    try expectTwinLaneTeacher(gpa, &fixtures.humanoid.model);
}

/// HOW FAR A WORLD LANDS FROM ANOTHER after a decision, as the pose-command check measures it: the largest gap of a
/// joint over the actuated dofs (radians, `robot.differentiatePos` from the one to the other), the largest gap of a
/// joint's velocity (radians a second), and the largest distance between a body and the same body of the other
/// (metres).
const LandingGap = struct {
    joint: f32,
    velocity: f32,
    body: f32,
};

/// World `world`'s landing gap from world `other` on the twin (`LandingGap`). The twin's kinematics must have been run
/// since the last step, so the bodies are where the coordinates put them.
fn landingGapOf(
    gpa: Allocator,
    model: *const robot.Model,
    twin: Twin,
    world: u32,
    other: u32,
) !LandingGap {
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const coordinates: []f32 = try gpa.alloc(f32, 2 * model.coordinate_count);
    defer gpa.free(coordinates);
    const world_coordinates: []f32 = coordinates[0..model.coordinate_count];
    const other_coordinates: []f32 = coordinates[model.coordinate_count..];
    for (world_coordinates, other_coordinates, 0..) |*mine, *theirs, coordinate| {
        mine.* = state.joint_positions.load(world, @intCast(coordinate));
        theirs.* = state.joint_positions.load(other, @intCast(coordinate));
    }
    const differences: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(differences);
    robot.differentiatePos(model, differences, other_coordinates, world_coordinates, 1.0);
    var gap: LandingGap = .{ .joint = 0, .velocity = 0, .body = 0 };
    const root_dofs: usize = robot.rootDofCount(model);
    for (root_dofs..model.dof_count) |dof| {
        gap.joint = @max(gap.joint, @abs(differences[dof]));
        const world_velocity: f32 = state.joint_velocities.load(world, @intCast(dof));
        const other_velocity: f32 = state.joint_velocities.load(other, @intCast(dof));
        gap.velocity = @max(gap.velocity, @abs(world_velocity - other_velocity));
    }
    var body: u32 = 1;
    while (body < model.body_count) : (body += 1) {
        const apart: Vec = state.body_positions.loadVec(world, body) - state.body_positions.loadVec(other, body);
        gap.body = @max(gap.body, length3(apart));
    }
    return gap;
}

/// THE LANDING GAPS OF ONE WAY OF HOLDING A DECISION's AIMS, over many decisions: each measure summed, for its mean,
/// and kept at its largest, and the gaps after the last decision.
const LandingGaps = struct {
    joint_sum: f64 = 0,
    joint_most: f32 = 0,
    velocity_sum: f64 = 0,
    velocity_most: f32 = 0,
    body_sum: f64 = 0,
    body_most: f32 = 0,
    count: u32 = 0,
    last: LandingGap = .{ .joint = 0, .velocity = 0, .body = 0 },

    fn add(gaps: *LandingGaps, gap: LandingGap) void {
        gaps.joint_sum += gap.joint;
        gaps.joint_most = @max(gaps.joint_most, gap.joint);
        gaps.velocity_sum += gap.velocity;
        gaps.velocity_most = @max(gaps.velocity_most, gap.velocity);
        gaps.body_sum += gap.body;
        gaps.body_most = @max(gaps.body_most, gap.body);
        gaps.count += 1;
        gaps.last = gap;
    }

    fn meanBody(gaps: LandingGaps) f64 {
        return gaps.body_sum / _f64(gaps.count);
    }

    fn meanJoint(gaps: LandingGaps) f64 {
        return gaps.joint_sum / _f64(gaps.count);
    }

    fn meanVelocity(gaps: LandingGaps) f64 {
        return gaps.velocity_sum / _f64(gaps.count);
    }
};

/// Where the pose-command check's Geno is: floating, with no contact anywhere - the servo alone - or on the floor.
const PoseCheckGround = enum { floating, on_floor };

/// THE POSE-COMMAND CHECK's SCENE: Geno on the twin as the trainer steps it - sixty physics steps a second, two a
/// decision, its servo damped toward rest at the trainer's law and reach - floating or on the floor (`ground`),
/// `world_count` worlds at the first frame of `poses`, the first `pose_worlds` of them commanded by pose and every
/// decision's aims re-expressed; the balls' boxes, drawn from the clip, into `boxes`. Clear the boxes after
/// (`clearTwinBoxes`).
fn poseCheckTwin(
    gpa: Allocator,
    model: *const robot.Model,
    clips: []const robotgpu.ClipPoses,
    ground_kind: PoseCheckGround,
    world_count: u32,
    pose_worlds: u32,
    boxes: []?robot.RotationBox,
) !Twin {
    const poses: []const f32 = clips[0].poses;
    const twin: Twin = try .initTracking(model, world_count, clips);
    const box_margin: f32 = 0.1745;
    robot.rotationBoxes(model, poses, clips[0].frame_count, box_margin, boxes);
    setTwinBoxes(twin, boxes);
    // The floor a millimetre below the first frame's lowest point, found under a floor high above everything.
    var data: robot.Data = try .init(gpa, model);
    defer data.deinit();
    @memcpy(data.joint_positions, poses[0..model.coordinate_count]);
    robot.kinematics(model, &data);
    const probe_height: f32 = 10.0;
    const probe: robot.Floor = .{ .plane = .{ .point = vec(0, 0, probe_height), .normal = vec(0, 0, 1) } };
    data.clearContacts();
    try robot.pushFloorContacts(model, &data, probe);
    var lowest_distance: f32 = 0;
    for (data.contacts[0..data.contact_count]) |contact| {
        lowest_distance = @min(lowest_distance, contact.distance);
    }
    const clearance: f32 = 0.001;
    const floor_height: f32 = probe_height + lowest_distance - clearance;
    const ground: robot.Floor = .{
        .plane = .{ .point = vec(0, 0, floor_height), .normal = vec(0, 0, 1) },
        .friction = 1.0,
    };
    const options: *robotgpu.StepOptions = &robotgpu.g.P.options;
    if (ground_kind == .on_floor) {
        try options.setFloor(ground);
    }
    options.setServo(.{}, .toward_rest);
    options.setActionScale(0.6);
    options.decision_physics_steps = 2;
    options.setPoseCommandWorlds(.{ .first = 0, .count = pose_worlds });
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        twin.setWorldClip(world, 0, 0);
        for (poses[0..model.coordinate_count], 0..) |coordinate_value, coordinate| {
            state.joint_positions.store(world, @intCast(coordinate), coordinate_value);
        }
    }
    return twin;
}

/// THE TRACKER's DECISIONS as a trainer gives them: each a policy's raw choice - a mean of up to 0.4 that drifts from
/// one decision to the next, each number on a sine of its own, and white exploration at the trainer's sigma of 0.1 -
/// blended into the action given before through the action filter at each decision, at the trainer's 0.25
/// (`robot.filteredActionNumber`). The same draws for every measurement, from one seed.
const TrackerDecisions = struct {
    random: DefaultPrng,
    given: []f32,

    const sigma: f32 = 0.1;
    const filter_share: f32 = 0.25;

    fn init(gpa: Allocator, action_count: usize) !TrackerDecisions {
        const given: []f32 = try gpa.alloc(f32, action_count);
        @memset(given, 0);
        const seed: u64 = 17;
        const random: DefaultPrng = .init(seed);
        const decisions: TrackerDecisions = .{ .random = random, .given = given };
        return decisions;
    }

    fn deinit(decisions: *TrackerDecisions, gpa: Allocator) void {
        gpa.free(decisions.given);
    }

    /// Decision `decision`'s given action, into `given` and returned.
    fn next(decisions: *TrackerDecisions, decision: u32) []const f32 {
        const random: Random = decisions.random.random();
        for (decisions.given, 0..) |*given_number, index| {
            const phase: f32 = 0.9 * _f32(index) + 0.35 * _f32(decision);
            const raw: f32 = 0.4 * @sin(phase) + sigma * random.floatNorm(f32);
            given_number.* = robot.filteredActionNumber(filter_share, raw, given_number.*);
        }
        return decisions.given;
    }
};

/// One decision of the twin's worlds, as the host submits one (`Sim.submitDecision`): its start, then its physics
/// steps, each with its filter and targets before it and its clocks after; then the kinematics, so every world's bodies
/// are where its coordinates put them.
fn stepTwinDecision(twin: Twin, physics_steps: u32) void {
    twin.runProgram(&robotgpu.decision_start_program);
    var physics_step: u32 = 0;
    while (physics_step < physics_steps) : (physics_step += 1) {
        twin.runProgram(&robotgpu.before_step_program);
        twin.runProgram(&robotgpu.step_program);
        twin.runProgram(&robotgpu.after_step_program);
    }
    Twin.run("kinematics_branch", twin.counts.world_count * twin.counts.branch_count);
}

/// THE TRACKER's AIM `steps_ahead` physics steps into a decision, as robot_track forms a target (`Fleet.driveOnce`) -
/// the reference that many steps past the decision's first frame `first_frame` of `poses`, `action` on it, the balls
/// held in their boxes and the hinges in their limits - re-expressed as a pose command into `out`
/// (`robot.poseCommandsOf`). `dof_scratch` holds the model's dofs, `aim` its coordinates.
fn trackerAimCommands(
    model: *const robot.Model,
    poses: []const f32,
    boxes: []const ?robot.RotationBox,
    reach: f32,
    first_frame: usize,
    steps_ahead: usize,
    action: []const f32,
    dof_scratch: []f32,
    aim: []f32,
    out: []f32,
) void {
    const coordinate_count: usize = model.coordinate_count;
    const reference: []const f32 = poses[(first_frame + steps_ahead) * coordinate_count ..][0..coordinate_count];
    robot.applyAction(model, reference, action, reach, dof_scratch, aim);
    robot.clampBalls(model, boxes, aim);
    robot.clampHinges(model, aim);
    robot.poseCommandsOf(model, boxes, reach, aim, out);
}

/// THE WAYS OF HOLDING A DECISION's AIMS the pose-command check measures, in the order of their worlds: the ramp from
/// the decision before's last aim to this one's (`filter_actions`, `aim_pose_commands`), the mean of the two aims
/// held, and the last aim held.
const aim_ways = [_][]const u8{ "the ramp", "mean held", "last held" };

/// HOW THE CHECK's POSE WORLDS ARE KEPT BESIDE THE TRACKER: each made a copy of it before every decision - the gaps a
/// single decision opens from the same state - or only at the start, so the gaps the decisions add up to.
const PoseCheckCopies = enum { every_decision, start_only };

/// THE LANDING GAPS OF EACH WAY OF HOLDING A DECISION's AIMS (`aim_ways`), over `decision_count` decisions of Geno
/// following the clip `clips`, floating or on the floor: worlds 0, 1 and 2 commanded by pose, one a way, beside the
/// tracker, world 3 - made copies of it before every decision or only at the start (`copies`) - each given the
/// tracker's decision its way. The twin's re-expression is checked against the tracker's last aim's command to the bit
/// on the way.
fn measureAimWays(
    gpa: Allocator,
    model: *const robot.Model,
    clips: []const robotgpu.ClipPoses,
    ground_kind: PoseCheckGround,
    copies: PoseCheckCopies,
    decision_count: u32,
    boxes: []?robot.RotationBox,
) ![aim_ways.len]LandingGaps {
    const poses: []const f32 = clips[0].poses;
    const physics_steps: u32 = 2;
    const world_count: u32 = 4;
    const tracker: u32 = 3;
    const twin: Twin = try poseCheckTwin(gpa, model, clips, ground_kind, world_count, aim_ways.len, boxes);
    defer clearTwinBoxes(twin);
    const reach: f32 = robotgpu.g.P.options.action_scale;
    const action_count: usize = robot.actionSize(model);
    const scratch: []f32 = try gpa.alloc(f32, 3 * action_count + model.dof_count + model.coordinate_count);
    defer gpa.free(scratch);
    const first_aim_commands: []f32 = scratch[0..action_count];
    const last_aim_commands: []f32 = scratch[action_count..][0..action_count];
    const commands_before: []f32 = scratch[2 * action_count ..][0..action_count];
    const dof_scratch: []f32 = scratch[3 * action_count ..][0..model.dof_count];
    const aim: []f32 = scratch[3 * action_count + model.dof_count ..][0..model.coordinate_count];
    var decisions: TrackerDecisions = try .init(gpa, action_count);
    defer decisions.deinit(gpa);
    const integers: robotgpu.WorldIntegersLayout = twin.layout.world_u;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    // Before the first decision the tracker aimed at its reference's first frame, no action on it.
    robot.poseCommandsOf(model, boxes, reach, poses[0..model.coordinate_count], commands_before);
    var gaps: [aim_ways.len]LandingGaps = @splat(.{});
    var decision: u32 = 0;
    while (decision < decision_count) : (decision += 1) {
        // Each world commanded by pose made a copy of the tracker where the decision begins - at every decision, or
        // where the first begins (every world starts at the clip's first frame, at rest: `poseCheckTwin`).
        const copies_now: bool = copies == .every_decision;
        if (copies_now) {
            var world: u32 = 0;
            while (world < world_count) : (world += 1) {
                const is_tracker: bool = world == tracker;
                const entry: u32 = if (is_tracker) robotgpu.no_copy_source else robotgpu.copySourceEntry(tracker);
                integers.copy_source.store(world, 0, entry);
            }
            twin.runProgram(&robotgpu.copy_program);
        }
        // The tracker's decision, and its first and last aims re-expressed.
        const tracker_action: []const f32 = decisions.next(decision);
        for (tracker_action, 0..) |number, index| {
            state.actions.store(tracker, @intCast(index), number);
        }
        const first_frame: usize = decision * physics_steps;
        const first_steps_ahead: usize = 1;
        trackerAimCommands(
            model,
            poses,
            boxes,
            reach,
            first_frame,
            first_steps_ahead,
            tracker_action,
            dof_scratch,
            aim,
            first_aim_commands,
        );
        trackerAimCommands(
            model,
            poses,
            boxes,
            reach,
            first_frame,
            physics_steps,
            tracker_action,
            dof_scratch,
            aim,
            last_aim_commands,
        );
        // The twin's re-expression is the last aim's command, to the bit. The ramp begins where the decision before
        // ended - its last aim; the two held ways begin where they end.
        twin.runProgram(&robotgpu.pose_aims_program);
        for (first_aim_commands, last_aim_commands, commands_before, 0..) |first, last, before, index| {
            const number: u32 = @intCast(index);
            try expectEqual(last, state.aimed_pose_commands.load(tracker, number));
            const mean: f32 = (first + last) * 0.5;
            const given = [aim_ways.len]f32{ last, mean, last };
            const begun = [aim_ways.len]f32{ before, mean, last };
            for (given, begun, 0..) |given_number, begun_number, way| {
                state.actions.store(@intCast(way), number, given_number);
                state.applied_actions.store(@intCast(way), number, begun_number);
            }
        }
        @memcpy(commands_before, last_aim_commands);
        stepTwinDecision(twin, physics_steps);
        for (&gaps, 0..) |*way_gaps, way| {
            way_gaps.add(try landingGapOf(gpa, model, twin, @intCast(way), tracker));
        }
    }
    return gaps;
}

test "robotgpu: a world commanded by pose, given a tracker's decisions re-expressed, lands where the tracker lands" {
    // THE CHECK OF THE POSE COMMAND: a tracker's decision, re-expressed, given to a world commanded by pose from the
    // same state, lands where the tracker lands - to the tolerance a decision's two aims leave. Through a decision of
    // two physics steps a tracker's servo aims at two targets, the reference moving on beneath its action. A world
    // commanded by pose ramps from its command before to the decision's last aim (`filter_actions`,
    // `aim_pose_commands`); two ways of holding one target instead are measured beside it (`aim_ways`). Then the three
    // follow the tracker's decisions from the same start without being copied again: how far apart they drift. Geno
    // as the trainer steps it, its joints swinging at up to five radians a second - floating, where the servo alone
    // decides the gaps, and on the floor, where a contact made or missed by a hair can open them past any servo's.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try robot_import.importSource(gpa, assets.geno_xml.bytes(), .{
        .max_contacts = 256,
        .timestep = 1.0 / 60.0,
        .gravity = vec(0, 0, -9.81),
    });
    defer geno.deinit();
    var model: robot.Model = geno.model;
    model.opt.solver.algorithm = .newton;
    // Forty decisions, though they take 19 s in Debug under the quick tier's load: at 20 (T2b, Dec 9) the floor's
    // order turned - the ramp's bodies 9.08 mm from the tracker's, a held mean's 7.41; its joints 2.4 degrees, 2.0.
    const decision_count: u32 = 40;
    const physics_steps: u32 = 2;
    const frame_count: u32 = (decision_count + 1) * physics_steps + 1;
    const poses: []f32 = try swingingClipPoses(gpa, &model, frame_count);
    defer gpa.free(poses);
    const frame_time: f32 = model.opt.timestep;
    const clips = [_]robotgpu.ClipPoses{.{ .poses = poses, .frame_count = frame_count, .frame_time = frame_time }};
    const boxes: []?robot.RotationBox = try gpa.alloc(?robot.RotationBox, model.joint_count);
    defer gpa.free(boxes);
    const degrees: f64 = 180.0 / pi;
    const grounds = [_]PoseCheckGround{ .floating, .on_floor };
    var gaps_by_ground: [grounds.len][aim_ways.len]LandingGaps = undefined;
    var drifts_by_ground: [grounds.len][aim_ways.len]LandingGaps = undefined;
    for (grounds, &gaps_by_ground, &drifts_by_ground) |ground_kind, *ground_gaps, *ground_drifts| {
        ground_gaps.* = try measureAimWays(gpa, &model, &clips, ground_kind, .every_decision, decision_count, boxes);
        ground_drifts.* = try measureAimWays(gpa, &model, &clips, ground_kind, .start_only, decision_count, boxes);
        report.print("\nGeno {s}, {d} decisions of two physics steps:\n", .{ @tagName(ground_kind), decision_count });
        for (aim_ways, ground_gaps.*, ground_drifts.*) |way, way_gaps, drift| {
            report.print("  {s:<10} copied each decision: joints {d:.3} deg mean, {d:.3} most; velocities {d:.3}" ++
                " rad/s mean, {d:.3} most; bodies {d:.2} mm mean, {d:.2} most\n", .{
                way,
                way_gaps.meanJoint() * degrees,
                way_gaps.joint_most * degrees,
                way_gaps.meanVelocity(),
                way_gaps.velocity_most,
                way_gaps.meanBody() * 1000.0,
                way_gaps.body_most * 1000.0,
            });
            report.print("  {s:<10} copied once: joints {d:.3} deg, bodies {d:.2} mm at the end; the most {d:.3}" ++
                " deg, {d:.2} mm\n", .{
                "",
                drift.last.joint * degrees,
                drift.last.body * 1000.0,
                drift.joint_most * degrees,
                drift.body_most * 1000.0,
            });
        }
    }
    // WHAT DECIDED THE RAMP. Floating, where the servo alone opens the gaps: on the ramp a world's joint velocities
    // land closest to the tracker's - a held target stops while the tracker's goes on, and its joints leave the
    // decision moving at another speed - and over the 40 decisions it drifts least. Its joints land within a degree,
    // its bodies within a centimetre and a half, after every decision. On the floor, where a velocity a little off
    // makes or misses a contact, it lands closest in joints and in bodies too. (Measured: floating, joint velocities
    // 0.32 rad/s from the tracker's on the ramp, 1.4 held at the mean, 0.70 at the last aim; drift after 40 decisions
    // 10 mm, 14 and 46. On the floor, bodies 8.1 mm on the ramp, 8.7 and 25; joints 1.7 degrees, 1.9 and 3.5.)
    const floating_gaps: [aim_ways.len]LandingGaps = gaps_by_ground[0];
    const floating_drifts: [aim_ways.len]LandingGaps = drifts_by_ground[0];
    const floor_gaps: [aim_ways.len]LandingGaps = gaps_by_ground[1];
    const ramp: LandingGaps = floating_gaps[0];
    try expect(ramp.meanVelocity() < floating_gaps[1].meanVelocity());
    try expect(ramp.meanVelocity() < floating_gaps[2].meanVelocity());
    try expect(floating_drifts[0].last.body < floating_drifts[1].last.body);
    try expect(floating_drifts[0].last.body < floating_drifts[2].last.body);
    const one_degree: f32 = pi / 180.0;
    try expect(ramp.joint_most < one_degree);
    try expect(ramp.body_most < 0.015);
    const floor_ramp: LandingGaps = floor_gaps[0];
    try expect(floor_ramp.meanBody() < floor_gaps[1].meanBody());
    try expect(floor_ramp.meanBody() < floor_gaps[2].meanBody());
    try expect(floor_ramp.meanJoint() < floor_gaps[1].meanJoint());
    try expect(floor_ramp.meanJoint() < floor_gaps[2].meanJoint());
}

/// THE STEP's BACKWARD SECTIONS' INPUTS FOR ONE WORLD, drawn from sines - different in every world, dof and array,
/// each a few units: the step's new velocities and its starting ones, the change between, the cotangents of the new
/// positions and velocities, and lambda. Every third dof's change is pushed past the model's velocity bound, so the
/// bound's backward stops it.
const StepBackwardInputs = struct {
    /// Every array below, in one block - what `deinit` frees.
    numbers: []f32,
    next_velocities: []f32,
    velocities: []f32,
    changes: []f32,
    next_position_cotangents: []f32,
    next_velocity_cotangents: []f32,
    multipliers: []f32,

    const array_count: usize = 6;

    fn init(gpa: Allocator, model: *const robot.Model, world: u32) !StepBackwardInputs {
        const dof_count: usize = model.dof_count;
        const numbers: []f32 = try gpa.alloc(f32, array_count * dof_count);
        for (numbers, 0..) |*number, index| {
            const phase: f32 = 0.37 * _f32(index + 1) + 1.3 * _f32(world);
            number.* = 2.0 * @sin(phase);
        }
        const inputs: StepBackwardInputs = .{
            .numbers = numbers,
            .next_velocities = numbers[0 * dof_count ..][0..dof_count],
            .velocities = numbers[1 * dof_count ..][0..dof_count],
            .changes = numbers[2 * dof_count ..][0..dof_count],
            .next_position_cotangents = numbers[3 * dof_count ..][0..dof_count],
            .next_velocity_cotangents = numbers[4 * dof_count ..][0..dof_count],
            .multipliers = numbers[5 * dof_count ..][0..dof_count],
        };
        const bound: f32 = model.opt.max_velocity;
        var dof: usize = 0;
        while (dof < dof_count) : (dof += 3) {
            inputs.changes[dof] = 3.0 * bound;
        }
        return inputs;
    }

    fn deinit(inputs: StepBackwardInputs, gpa: Allocator) void {
        gpa.free(inputs.numbers);
    }
};

/// `got` against `expected`, number by number by bit pattern, the first difference named with its world and index.
fn expectBitwiseAlike(
    name: []const u8,
    world: u32,
    expected: []const f32,
    got: []const f32,
) !void {
    for (expected, got, 0..) |expected_number, got_number, index| {
        const expected_bits: u32 = @bitCast(expected_number);
        const got_bits: u32 = @bitCast(got_number);
        if (expected_bits != got_bits) {
            report.failure("\n{s} differs in world {d} at {d}: robot.zig {d}, twin {d}\n", .{
                name,
                world,
                index,
                expected_number,
                got_number,
            });
            return error.TwinDiffers;
        }
    }
}

/// THE STEP's BACKWARD SECTIONS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; robotgpu_plan.md v8, C2): `model`'s
/// worlds made with a record - which sizes the backward's arrays - each given its own inputs (`StepBackwardInputs`),
/// then each section run alone on the twin and its numbers held to robot.zig's whole-model function on the same
/// inputs, to the bit: the positions' step (`robot.positionStepBackward`), the bound (`robot.velocityBoundBackwardDof`,
/// dof by dof, as `stepBackward` takes it), the passive forces' reach (`robot.passiveForcesBackwardJoint` over the
/// joints). Each section reads what the one before it left, as `stepBackward` hands it on. Returns how many dofs the
/// bound stopped, over the worlds - a check that never stops one has not reached the bound's branch.
fn expectTwinStepBackwardSections(gpa: Allocator, model: *const robot.Model) !usize {
    const world_count: u32 = 3;
    const shape: robotgpu.SimShape = .{ .recorded_steps = 1 };
    const twin: Twin = try .initTrackingShaped(model, world_count, &.{}, shape);
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const dof_count: usize = model.dof_count;
    const timestep: f32 = model.opt.timestep;
    const bound: f32 = model.opt.max_velocity;
    // Robot.zig's numbers, a world's at a time, and the twin's read back into `got`.
    const position_cotangents: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(position_cotangents);
    const velocity_cotangents: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(velocity_cotangents);
    const got: []f32 = try gpa.alloc(f32, dof_count);
    defer gpa.free(got);
    var stopped: usize = 0;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        const inputs: StepBackwardInputs = try .init(gpa, model, world);
        defer inputs.deinit(gpa);
        state.adjoint_next_velocities.storeAll(world, inputs.next_velocities);
        state.joint_velocities.storeAll(world, inputs.velocities);
        state.adjoint_velocity_changes.storeAll(world, inputs.changes);
        state.adjoint_next_position_cotangents.storeAll(world, inputs.next_position_cotangents);
        state.adjoint_next_velocity_cotangents.storeAll(world, inputs.next_velocity_cotangents);
        state.adjoint_multipliers.storeAll(world, inputs.multipliers);
        // THE POSITIONS' STEP: the old positions' cotangent, and the step's reach added into the new velocities'.
        twin.runProgram(&robotgpu.position_step_backward_program);
        @memcpy(velocity_cotangents, inputs.next_velocity_cotangents);
        robot.positionStepBackward(
            model,
            inputs.next_velocities,
            timestep,
            inputs.next_position_cotangents,
            position_cotangents,
            velocity_cotangents,
        );
        state.adjoint_position_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the positions' step: old positions' cotangent", world, position_cotangents, got);
        state.adjoint_next_velocity_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the positions' step: new velocities' cotangent", world, velocity_cotangents, got);
        // THE BOUND: the new velocities' cotangent passed where the step left v + dv as it was, stopped elsewhere.
        twin.runProgram(&robotgpu.velocity_bound_backward_program);
        for (velocity_cotangents, inputs.velocities, inputs.changes) |*bar, velocity, change| {
            const passed: f32 = robot.velocityBoundBackwardDof(velocity, change, bound, bar.*);
            const was_stopped: bool = passed == 0 and bar.* != 0;
            stopped += @intFromBool(was_stopped);
            bar.* = passed;
        }
        state.adjoint_next_velocity_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the bound: new velocities' cotangent", world, velocity_cotangents, got);
        state.adjoint_velocity_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the bound: old velocities' cotangent", world, velocity_cotangents, got);
        // THE PASSIVE FORCES: lambda's damping and springs taken from what the sections before left.
        twin.runProgram(&robotgpu.passive_forces_backward_program);
        for (0..model.joint_count) |joint| {
            const multipliers: []const f32 = inputs.multipliers;
            robot.passiveForcesBackwardJoint(model, joint, multipliers, position_cotangents, velocity_cotangents);
        }
        state.adjoint_position_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the passive forces: positions' cotangent", world, position_cotangents, got);
        state.adjoint_velocity_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the passive forces: velocities' cotangent", world, velocity_cotangents, got);
    }
    return stopped;
}

test "robotgpu: the step's backward sections on the twin are robot.zig's, bit for bit - Geno and a sprung chain" {
    // nablamimic's N3b, robotgpu_plan.md v8's C2: the positions' step, the velocity's bound and the passive forces'
    // reach, each section alone. Geno: his free root and his balls, the turns' lanes; the sprung chain: a slide's and a
    // hinge's springs and dampers, and a damped ball.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const geno_stopped: usize = try expectTwinStepBackwardSections(gpa, &geno.model);
    try expect(geno_stopped > 0);
    var sprung: robot_import.Imported = try modelFromMjcf(gpa, sprung_chain_xml);
    defer sprung.deinit();
    const sprung_stopped: usize = try expectTwinStepBackwardSections(gpa, &sprung.model);
    try expect(sprung_stopped > 0);
    const has_springs: bool = sprung.model.joint_stiffness[0] != 0 and sprung.model.joint_stiffness[1] != 0;
    try expect(has_springs);
}

/// A WORLD's LAMBDA FOR A CHECK of the step's backward: a number a dof from a sine, different in every world and dof.
fn testMultiplier(world: u32, dof: u32) f32 {
    const phase: f32 = 0.53 * _f32(dof + 1) + 1.7 * _f32(world);
    return 2.0 * @sin(phase);
}

/// `got` against `expected`, a wrench's six numbers by bit pattern - its torque's, then its force's - the first
/// difference named with its world and index.
fn expectForcesAlike(
    name: []const u8,
    world: u32,
    index: usize,
    expected: robot.Force,
    got: robot.Force,
) !void {
    const expected_numbers = [6]f32{
        expected.ang[0], expected.ang[1], expected.ang[2],
        expected.lin[0], expected.lin[1], expected.lin[2],
    };
    const got_numbers = [6]f32{ got.ang[0], got.ang[1], got.ang[2], got.lin[0], got.lin[1], got.lin[2] };
    for (expected_numbers, got_numbers, 0..) |expected_number, got_number, lane| {
        const expected_bits: u32 = @bitCast(expected_number);
        const got_bits: u32 = @bitCast(got_number);
        if (expected_bits != got_bits) {
            report.failure("\n{s} differs in world {d} at {d}, lane {d}: robot.zig {d}, twin {d}\n", .{
                name,
                world,
                index,
                lane,
                expected_number,
                got_number,
            });
            return error.TwinDiffers;
        }
    }
}

/// GENO's WORLDS AT NEWTON's ANSWER, ON THE TWIN AND ON ROBOT.ZIG - where the step's backward sections read a world
/// (nablamimic's N3b): `model` under Newton and the reference pose's inertia, which the rows' backward holds; three
/// worlds of the floor checks' inputs standing a centimetre in the floor (`floorUnderFirstWorld`); the twin made with a
/// record - which sizes the backward's arrays - and taken forward to Newton's answer (`forward_again_program`);
/// robot.zig's world taken there a world at a time (`forwardAt`).
const WorldsAtNewton = struct {
    model: robot.Model,
    data: robot.Data,
    ground: robot.Floor,
    twin: Twin,

    const world_count: u32 = 3;

    fn init(gpa: Allocator, simulated: *const robot.Model) !WorldsAtNewton {
        var model: robot.Model = simulated.*;
        model.opt.solver.algorithm = .newton;
        model.opt.constraint_inertia = .reference_pose;
        var data: robot.Data = try .init(gpa, &model);
        errdefer data.deinit();
        const ground: robot.Floor = try floorUnderFirstWorld(&model, &data, 0.01);
        const shape: robotgpu.SimShape = .{ .recorded_steps = 1 };
        const twin: Twin = try .initTrackingShaped(&model, world_count, &.{}, shape);
        giveTwinFloor(ground);
        giveTwinWorldsInputs(&model, twin, world_count);
        twin.runProgram(&robotgpu.forward_again_program);
        const worlds: WorldsAtNewton = .{ .model = model, .data = data, .ground = ground, .twin = twin };
        return worlds;
    }

    fn deinit(worlds: *WorldsAtNewton) void {
        worlds.data.deinit();
    }

    /// robot.zig's world `world` taken to Newton's answer, from no warm start as each of the twin's begins: given its
    /// inputs, posed, its floor's contacts pushed, forward (`robot.forward`).
    fn forwardAt(worlds: *WorldsAtNewton, world: u32) !void {
        giveRobotWorldInputs(&worlds.model, &worlds.data, world);
        worlds.data.forgetWarmStart();
        robot.kinematics(&worlds.model, &worlds.data);
        worlds.data.clearContacts();
        try robot.pushFloorContacts(&worlds.model, &worlds.data, worlds.ground);
        robot.forward(&worlds.model, &worlds.data);
    }
};

/// Every world's lambda (`testMultiplier`) given to the twin (`adjoint_multipliers`).
fn giveTwinMultipliers(twin: Twin, dof_count: usize) void {
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    var world: u32 = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        for (0..dof_count) |dof| {
            state.adjoint_multipliers.store(world, @intCast(dof), testMultiplier(world, @intCast(dof)));
        }
    }
}

/// THE FLOOR's ROWS BACKWARDS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; robotgpu_plan.md v8, C2): `model`'s
/// worlds standing in the floor checks' floor, a centimetre above the first world's lowest point, each with its own
/// lambda (`testMultiplier`). The twin taken forward to Newton's answer (`forward_again_program`), then its
/// rows backwards into the tree (`contact_rows_backward_program`); robot.zig's world posed, its contacts pushed, taken
/// forward (`robot.forward`) from no warm start - as each twin's world begins - and its rows into the tree
/// (`robot.contactRowsIntoTree`). The rows' velocity channel, every axis's cotangent and every body's wrench alike, to
/// the bit. Under the reference pose's inertia, which the rows' backward holds. Returns the active rows taken back,
/// over the worlds - a check over none compared nothing.
fn expectTwinContactRowsBackward(gpa: Allocator, simulated: *const robot.Model) !u32 {
    var worlds: WorldsAtNewton = try .init(gpa, simulated);
    defer worlds.deinit();
    const model: *const robot.Model = &worlds.model;
    const dof_count: usize = model.dof_count;
    const state: robotgpu.WorldStateLayout = worlds.twin.layout.world_f;
    giveTwinMultipliers(worlds.twin, dof_count);
    worlds.twin.runProgram(&robotgpu.contact_rows_backward_program);
    var contacts: robot.ContactAdjointScratch = try .init(gpa, model);
    defer contacts.deinit(gpa);
    var tree: robot.TreeAdjointScratch = try .init(gpa, model);
    defer tree.deinit(gpa);
    const numbers: []f32 = try gpa.alloc(f32, 3 * dof_count);
    defer gpa.free(numbers);
    const multipliers: []f32 = numbers[0..dof_count];
    const velocity_channel: []f32 = numbers[dof_count..][0..dof_count];
    const got: []f32 = numbers[2 * dof_count ..][0..dof_count];
    var active_rows: u32 = 0;
    var world: u32 = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        for (multipliers, 0..) |*multiplier, dof| {
            multiplier.* = testMultiplier(world, @intCast(dof));
        }
        try worlds.forwardAt(world);
        const data: *const robot.Data = &worlds.data;
        robot.contactRowsIntoTree(model, data, multipliers, &contacts, &tree, velocity_channel);
        for (data.newton_active[0..data.constraint_count]) |is_active| {
            active_rows += @intFromBool(is_active);
        }
        state.adjoint_channel_velocities.loadAll(world, got);
        try expectBitwiseAlike("the rows: the velocities' channel", world, velocity_channel, got);
        for (tree.axis_cotangents, 0..) |axis_bar, dof| {
            const twin_bar: robot.Force = state.adjoint_axis_cotangents.loadForce(world, @intCast(dof));
            try expectForcesAlike("the rows: an axis's cotangent", world, dof, axis_bar, twin_bar);
        }
        for (tree.wrenches, 0..) |wrench, body| {
            const twin_wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, @intCast(body));
            try expectForcesAlike("the rows: a body's wrench", world, body, wrench, twin_wrench);
        }
    }
    return active_rows;
}

test "robotgpu: the floor's rows backwards on the twin are robot.zig's, bit for bit - Geno standing in the floor" {
    // nablamimic's N3b, robotgpu_plan.md v8's C2: each active floor row's share, what the rows share and each contact's
    // geometry - Geno's sixteen capsules turn their frames to their axes, his boxes' corners and his sphere do not.
    // Geno alone: his joints are balls, with no limit rows, which robot.zig's rows' backward refuses (the humanoid's
    // hinges have them).
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const active_rows: u32 = try expectTwinContactRowsBackward(gpa, &geno.model);
    try expect(active_rows > 0);
}

/// A NUMBER FOR A CHECK of the tree's backward, from a sine - different in every world, item, lane and array (`salt`).
fn testTreeNumber(world: u32, item: usize, lane: u32, salt: f32) f32 {
    const phase: f32 = 0.41 * _f32(item + 1) + 0.29 * _f32(lane + 1) + 1.3 * _f32(world) + salt;
    return @sin(phase);
}

/// Three numbers for a check of the tree's backward (`testTreeNumber`), lanes `first_lane` on, as a vector.
fn testTreeVector(world: u32, item: usize, first_lane: u32, salt: f32) Vec {
    const x: f32 = testTreeNumber(world, item, first_lane, salt);
    const y: f32 = testTreeNumber(world, item, first_lane + 1, salt);
    const z: f32 = testTreeNumber(world, item, first_lane + 2, salt);
    return vec(x, y, z);
}

/// A WRENCH FOR A CHECK of the tree's backward (`testTreeNumber`): its torque's three numbers, then its force's.
fn testWrench(world: u32, item: usize, salt: f32) robot.Force {
    const wrench: robot.Force = .{
        .ang = testTreeVector(world, item, 0, salt),
        .lin = testTreeVector(world, item, 3, salt),
    };
    return wrench;
}

/// A PLACED INERTIA's COTANGENT FOR A CHECK of the tree's backward (`testTreeNumber`): its diagonal's, its
/// off-diagonal's and its first moment's numbers; its mass takes none.
fn testInertiaCotangent(world: u32, body: usize) robot.Inertia {
    const salt: f32 = 0.7;
    const cotangent: robot.Inertia = .{
        .diag = testTreeVector(world, body, 0, salt),
        .off = testTreeVector(world, body, 3, salt),
        .h = testTreeVector(world, body, 6, salt),
    };
    return cotangent;
}

/// THE TREE's GEOMETRY BACKWARDS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; robotgpu_plan.md v8, C2): Geno's
/// worlds standing in the floor, taken forward to Newton's answer on both, as the rows' check takes them; then each
/// side given the same tree cotangents of its own - every dof axis's and every body's held wrench (`testWrench`), every
/// body's placed inertia's (`testInertiaCotangent`) - and its tree pass run: the twin's
/// (`tree_geometry_backward_program`) against robot.zig's (`robot.treeGeometryBackward`). The positions' channel and
/// every body's wrench summed up the tree, to the bit.
fn expectTwinTreeGeometryBackward(gpa: Allocator, simulated: *const robot.Model) !void {
    var worlds: WorldsAtNewton = try .init(gpa, simulated);
    defer worlds.deinit();
    const model: *const robot.Model = &worlds.model;
    const world_count: u32 = WorldsAtNewton.world_count;
    const dof_count: usize = model.dof_count;
    const twin: Twin = worlds.twin;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const axis_salt: f32 = 0.3;
    const wrench_salt: f32 = 1.9;
    var world: u32 = 0;
    while (world < world_count) : (world += 1) {
        for (0..dof_count) |dof| {
            state.adjoint_axis_cotangents.storeForce(world, @intCast(dof), testWrench(world, dof, axis_salt));
        }
        for (0..model.body_count) |body| {
            state.adjoint_inertia_cotangents.storeInertia(world, @intCast(body), testInertiaCotangent(world, body));
            state.adjoint_body_wrenches.storeForce(world, @intCast(body), testWrench(world, body, wrench_salt));
        }
    }
    twin.runProgram(&robotgpu.tree_geometry_backward_program);
    var tree: robot.TreeAdjointScratch = try .init(gpa, model);
    defer tree.deinit(gpa);
    const numbers: []f32 = try gpa.alloc(f32, 2 * dof_count);
    defer gpa.free(numbers);
    const positions_channel: []f32 = numbers[0..dof_count];
    const got: []f32 = numbers[dof_count..][0..dof_count];
    world = 0;
    while (world < world_count) : (world += 1) {
        try worlds.forwardAt(world);
        for (tree.axis_cotangents, 0..) |*axis_bar, dof| {
            axis_bar.* = testWrench(world, dof, axis_salt);
        }
        for (tree.inertia_cotangents, tree.wrenches, 0..) |*inertia_bar, *wrench, body| {
            inertia_bar.* = testInertiaCotangent(world, body);
            wrench.* = testWrench(world, body, wrench_salt);
        }
        robot.treeGeometryBackward(model, &worlds.data, &tree, positions_channel);
        state.adjoint_channel_positions.loadAll(world, got);
        try expectBitwiseAlike("the tree's geometry: the positions' channel", world, positions_channel, got);
        for (tree.wrenches, 0..) |wrench, body| {
            const twin_wrench: robot.Force = state.adjoint_body_wrenches.loadForce(world, @intCast(body));
            try expectForcesAlike("the tree's geometry: a body's wrench", world, body, wrench, twin_wrench);
        }
    }
}

test "robotgpu: the tree's geometry backwards on the twin is robot.zig's, bit for bit - axes, inertias, wrenches" {
    // nablamimic's N3b, robotgpu_plan.md v8's C2: each body's axes and placed inertia as a wrench, the wrenches summed
    // up the tree, each dof reading its body's - Geno's free root and his balls, each body of one joint.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expectTwinTreeGeometryBackward(gpa, &geno.model);
}

/// THE INVERSE DYNAMICS' TREE BACKWARDS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; robotgpu_plan.md v8, C2):
/// Geno's worlds at Newton's answer (`WorldsAtNewton`), each with its own lambda (`testMultiplier`); the twin's pass
/// (`inverse_dynamics_backward_program`) against robot.zig's (`robot.inverseDynamicsBackward` in its `inverse_dynamics`
/// channel, at Newton's answer): the positions' and the velocities' channels, to the bit.
fn expectTwinInverseDynamicsBackward(gpa: Allocator, simulated: *const robot.Model) !void {
    var worlds: WorldsAtNewton = try .init(gpa, simulated);
    defer worlds.deinit();
    const model: *const robot.Model = &worlds.model;
    const dof_count: usize = model.dof_count;
    const state: robotgpu.WorldStateLayout = worlds.twin.layout.world_f;
    giveTwinMultipliers(worlds.twin, dof_count);
    worlds.twin.runProgram(&robotgpu.inverse_dynamics_backward_program);
    var tree: robot.TreeAdjointScratch = try .init(gpa, model);
    defer tree.deinit(gpa);
    const numbers: []f32 = try gpa.alloc(f32, 4 * dof_count);
    defer gpa.free(numbers);
    const multipliers: []f32 = numbers[0..dof_count];
    const positions_channel: []f32 = numbers[dof_count..][0..dof_count];
    const velocities_channel: []f32 = numbers[2 * dof_count ..][0..dof_count];
    const got: []f32 = numbers[3 * dof_count ..][0..dof_count];
    var world: u32 = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        for (multipliers, 0..) |*multiplier, dof| {
            multiplier.* = testMultiplier(world, @intCast(dof));
        }
        try worlds.forwardAt(world);
        const data: *const robot.Data = &worlds.data;
        const channel: robot.DynamicsChannel = .inverse_dynamics;
        const accelerations: []const f32 = data.joint_accelerations;
        robot.inverseDynamicsBackward(
            model,
            data,
            channel,
            accelerations,
            multipliers,
            &tree,
            positions_channel,
            velocities_channel,
        );
        state.adjoint_channel_positions.loadAll(world, got);
        try expectBitwiseAlike("the inverse dynamics: the positions' channel", world, positions_channel, got);
        state.adjoint_channel_velocities.loadAll(world, got);
        try expectBitwiseAlike("the inverse dynamics: the velocities' channel", world, velocities_channel, got);
    }
}

test "robotgpu: the inverse dynamics' tree backwards on the twin is robot.zig's, bit for bit - Geno at Newton's" {
    // nablamimic's N3b, robotgpu_plan.md v8's C2: lambda' ID(q, v, a*)'s gradient - the channel forward, the
    // projection, the forces down the tree, each body's force, the accelerations up, the velocity pass, the tree's
    // geometry.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expectTwinInverseDynamicsBackward(gpa, &geno.model);
}

/// THE STEP BACKWARDS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; robotgpu_plan.md v8, C2): Geno's worlds at
/// a step's start (`WorldsAtNewton`), each given new positions' and new velocities' cotangents of its own
/// (`testTreeNumber`), its warm start forgotten as robot.zig's is; the twin's whole step backwards
/// (`step_backward_program`: the forward again, then every section in robot.zig's order) against robot.zig's
/// (`robot.stepBackward`, `d` forward-current at the step's start): the old positions', the old velocities' and the
/// applied forces' cotangents, to the bit.
fn expectTwinStepBackward(gpa: Allocator, simulated: *const robot.Model) !void {
    var worlds: WorldsAtNewton = try .init(gpa, simulated);
    defer worlds.deinit();
    const model: *const robot.Model = &worlds.model;
    const dof_count: usize = model.dof_count;
    const state: robotgpu.WorldStateLayout = worlds.twin.layout.world_f;
    const position_salt: f32 = 2.3;
    const velocity_salt: f32 = 0.9;
    var world: u32 = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        for (0..dof_count) |dof| {
            const position_bar: f32 = testTreeNumber(world, dof, 0, position_salt);
            const velocity_bar: f32 = testTreeNumber(world, dof, 0, velocity_salt);
            state.adjoint_next_position_cotangents.store(world, @intCast(dof), position_bar);
            state.adjoint_next_velocity_cotangents.store(world, @intCast(dof), velocity_bar);
            // Newton begins where robot.zig's does: from no warm start (`forwardAt`).
            state.warmstart_accelerations.store(world, @intCast(dof), 0);
        }
    }
    worlds.twin.runProgram(&robotgpu.step_backward_program);
    var scratch: robot.StepAdjointScratch = try .init(gpa, model);
    defer scratch.deinit(gpa);
    const numbers: []f32 = try gpa.alloc(f32, 6 * dof_count);
    defer gpa.free(numbers);
    const next_positions_bar: []f32 = numbers[0..dof_count];
    const next_velocities_bar: []f32 = numbers[dof_count..][0..dof_count];
    const positions_bar: []f32 = numbers[2 * dof_count ..][0..dof_count];
    const velocities_bar: []f32 = numbers[3 * dof_count ..][0..dof_count];
    const applied_bar: []f32 = numbers[4 * dof_count ..][0..dof_count];
    const got: []f32 = numbers[5 * dof_count ..][0..dof_count];
    world = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        for (next_positions_bar, next_velocities_bar, 0..) |*position_bar, *velocity_bar, dof| {
            position_bar.* = testTreeNumber(world, dof, 0, position_salt);
            velocity_bar.* = testTreeNumber(world, dof, 0, velocity_salt);
        }
        try worlds.forwardAt(world);
        robot.stepBackward(
            model,
            &worlds.data,
            next_positions_bar,
            next_velocities_bar,
            &scratch,
            positions_bar,
            velocities_bar,
            applied_bar,
        );
        state.adjoint_position_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the step backwards: the old positions' cotangent", world, positions_bar, got);
        state.adjoint_velocity_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the step backwards: the old velocities' cotangent", world, velocities_bar, got);
        state.adjoint_multipliers.loadAll(world, got);
        try expectBitwiseAlike("the step backwards: the applied forces' cotangent", world, applied_bar, got);
    }
}

test "robotgpu: the step backwards on the twin is robot.zig's, bit for bit - Geno standing in the floor, damped" {
    // nablamimic's N3b, robotgpu_plan.md v8's C2, whole: the step's every section in robot.zig's order, Geno's damped
    // joints through the damped solve and its mass channel, his floor's rows through Newton's Hessian.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    try expect(geno.model.has_dof_damping);
    try expectTwinStepBackward(gpa, &geno.model);
}

/// THE SERVO's TARGET FOR A CHECK of its backward: world `world`'s pose as the floor checks give it
/// (`giveRobotWorldInputs`), its joints turned a little - a displacement in velocity space of a tenth of a radian at
/// most, none on a free root - into `out_target` (the model's coordinates).
fn servoTargetFor(
    model: *const robot.Model,
    data: *robot.Data,
    world: u32,
    displacement: []f32,
    out_target: []f32,
) void {
    giveRobotWorldInputs(model, data, world);
    @memcpy(out_target, data.joint_positions);
    const root_dofs: usize = robot.rootDofCount(model);
    for (displacement, 0..) |*number, dof| {
        const phase: f32 = 0.61 * _f32(dof + 1) + 2.1 * _f32(world);
        number.* = if (dof < root_dofs) 0 else 0.1 * @sin(phase);
    }
    robot.integratePos(model, out_target, displacement, 1.0);
}

/// THE SERVO BACKWARDS ON THE TWIN, AGAINST ROBOT.ZIG's (nablamimic's N3b; the decision's backward after the step's):
/// Geno's worlds at a step's start (`WorldsAtNewton`), the servo on toward each world's own target (`servoTargetFor`)
/// at a bound low enough that some dofs' requests are clamped, the twin taken forward again with it (its errors, its
/// accelerations, the root's solved), each world given its torques' cotangent (`testMultiplier`). The twin's servo
/// backward (`servo_backward_program`) against robot.zig's (`robot.servoTorquesBackward`, `d` forward-current at the
/// step's start, the same targets): the servo's reach to the positions and velocities (the channels) and the target's
/// cotangent, to the bit. Returns the dofs clamped and those left free, over the worlds - both branches met, or the
/// check compared one.
fn expectTwinServoBackward(gpa: Allocator, simulated: *const robot.Model) ![2]usize {
    var worlds: WorldsAtNewton = try .init(gpa, simulated);
    defer worlds.deinit();
    const model: *const robot.Model = &worlds.model;
    const dof_count: usize = model.dof_count;
    const twin: Twin = worlds.twin;
    const state: robotgpu.WorldStateLayout = twin.layout.world_f;
    const law: robot.ServoLaw = .{ .frequency = 20.0, .damping = 1.0, .max_acceleration = 150.0 };
    robotgpu.g.P.options.servo = .toward_rest;
    robotgpu.g.P.options.servo_frequency = law.frequency;
    robotgpu.g.P.options.servo_damping = law.damping;
    robotgpu.g.P.options.servo_max_acceleration = law.max_acceleration;
    const numbers: []f32 = try gpa.alloc(f32, 7 * dof_count + model.coordinate_count);
    defer gpa.free(numbers);
    const displacement: []f32 = numbers[0..dof_count];
    const torque_bar: []f32 = numbers[dof_count..][0..dof_count];
    const positions_bar: []f32 = numbers[2 * dof_count ..][0..dof_count];
    const velocities_bar: []f32 = numbers[3 * dof_count ..][0..dof_count];
    const target_bar: []f32 = numbers[4 * dof_count ..][0..dof_count];
    const target_velocity_bar: []f32 = numbers[5 * dof_count ..][0..dof_count];
    const got: []f32 = numbers[6 * dof_count ..][0..dof_count];
    const target: []f32 = numbers[7 * dof_count ..][0..model.coordinate_count];
    var world: u32 = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        servoTargetFor(model, &worlds.data, world, displacement, target);
        state.servo_targets.storeAll(world, target);
    }
    twin.runProgram(&robotgpu.forward_again_program);
    giveTwinMultipliers(twin, dof_count);
    twin.runProgram(&robotgpu.servo_backward_program);
    var scratch: robot.ServoAdjointScratch = try .init(gpa, model);
    defer scratch.deinit(gpa);
    var branches: [2]usize = .{ 0, 0 };
    world = 0;
    while (world < WorldsAtNewton.world_count) : (world += 1) {
        servoTargetFor(model, &worlds.data, world, displacement, target);
        for (torque_bar, 0..) |*bar, dof| {
            bar.* = testMultiplier(world, @intCast(dof));
        }
        try worlds.forwardAt(world);
        const outputs: robot.ServoCotangents = .{
            .positions = positions_bar,
            .velocities = velocities_bar,
            .target = target_bar,
            .target_velocity = target_velocity_bar,
            .stiffness = &.{},
        };
        const timestep: f32 = model.opt.timestep;
        robot.servoTorquesBackward(
            model,
            &worlds.data,
            target,
            null,
            law,
            null,
            timestep,
            torque_bar,
            &scratch,
            outputs,
        );
        for (scratch.clamped[robot.rootDofCount(model)..]) |is_clamped| {
            branches[@intFromBool(!is_clamped)] += 1;
        }
        state.adjoint_channel_positions.loadAll(world, got);
        try expectBitwiseAlike("the servo: its reach to the positions", world, positions_bar, got);
        state.adjoint_channel_velocities.loadAll(world, got);
        try expectBitwiseAlike("the servo: its reach to the velocities", world, velocities_bar, got);
        state.adjoint_target_cotangents.loadAll(world, got);
        try expectBitwiseAlike("the servo: the target's cotangent", world, target_bar, got);
    }
    return branches;
}

test "robotgpu: the servo backwards on the twin is robot.zig's, bit for bit - Geno, some dofs clamped, most free" {
    // nablamimic's N3b, the decision's backward: the root's multipliers, nu' ID's gradient, M nu, the law dof by dof
    // where its clamp left it free, the errors joint by joint.
    const gpa: Allocator = testing_allocator;
    var geno: robot_import.Imported = try modelFromMjcf(gpa, assets.geno_xml.bytes());
    defer geno.deinit();
    const branches: [2]usize = try expectTwinServoBackward(gpa, &geno.model);
    const clamped_dofs: usize = branches[0];
    const free_dofs: usize = branches[1];
    try expect(clamped_dofs > 0 and free_dofs > 0);
}
