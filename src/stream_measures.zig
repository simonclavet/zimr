//! HOW GOOD A MOTION IS ON GENO, BEFORE ANY TRAINING (`src/notes/robotgpu_plan.md` 4.7): what a stream of poses asks of
//! his body that no body can do. `measureClip` reads a clip in his joint coordinates (`robot_dance.Clip`: what
//! `robot_geno.copyClip` returns, or the motion matching stream recorded) and answers in one `Measures`:
//!
//!   * THE FEET: how fast a standing toe slides, and for how long in a minute a toe slides over the floor;
//!   * THE FLOOR: how deep his body reaches into it, which is how far each frame has to be lifted;
//!   * THE JOINTS: how often one is out of its range and by how much, and the fastest;
//!   * THE JOLTS: the sharpest acceleration of a body, frame by frame.
//!
//! Each is a number to compare, not a verdict: a clip is measured beside the takes it is made from. The accelerations
//! compare only between clips of one frame time - a jump of one frame is four times sharper at twice the rate.
//!
//! COORDINATES are the robot's: metres, z up, the floor at 0. Measure a stream BEFORE its frames are lifted out of the
//! floor to know the lift; after it, the depth reads 0.

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const rbt = @import("robot");
const dance = @import("robot_dance.zig");
const robot_mjcf = @import("robot_mjcf.zig");
const robot_track = @import("robot_track.zig");
const report = @import("test_report.zig");

const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const sortSlice = std.mem.sort;
const asc = std.sort.asc;
const swap = std.mem.swap;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const splat = zm.splat;
const length3 = zm.length3;
const qmul = zm.qmul;
const quatFromNormAxisAngle = zm.quatFromNormAxisAngle;
const pi = zm.pi;
const isFinite = zm.isFinite;
const nan = zm.nan;
const assertf = zm.assertf;
const _f32 = zm._f32;
const _f64 = zm._f64;

/// What counts as standing, and as sliding.
pub const Settings = struct {
    /// A toe is down while its lowest point is under this height, in m: the rule the tracking's own slip is judged by.
    contact_height: f32 = quality_rule.contact_height,
    /// A toe that is down and faster than this over the floor, in m/s, slides.
    sliding_speed: f32 = 0.3,
    /// His toes stand only while his head is higher than this, in m: a deep squat keeps it, hands and knees do not.
    standing_head_height: f32 = 0.8,
    /// A joint is out of its range past this excess, in radians: what rounding alone makes stays under it.
    range_tolerance: f32 = 1.0e-3,

    const quality_rule: robot_track.QualityRule = .{};
};

/// What `measureClip` reads of a clip. Its names are the model's own (`robot_mjcf.Imported.names`), so it lives as long
/// as the model does.
pub const Measures = struct {
    frame_count: usize,
    /// The clip's length: from its first frame to its last.
    seconds: f32,
    /// How many times a toe was seen standing, over the clip's steps and both feet. Every slip below is of these.
    standing_toe_steps: usize = 0,
    /// A standing toe's speed over the floor, in m/s: the mean, and what half of the steps stay under.
    toe_slip_mean: f32 = 0,
    toe_slip_median: f32 = 0,
    /// For how many seconds of a minute at least one standing toe slides.
    toe_slide_seconds_a_minute: f32 = 0,
    /// How far under the floor his lowest point is, in m: the mean over every frame, those above it 0; and the deepest.
    floor_depth_mean: f32 = 0,
    floor_depth_worst: f32 = 0,
    floor_depth_worst_frame: usize = 0,
    /// The share of the frames with a joint out of its range, and the farthest one's excess, in radians.
    out_of_range_share: f32 = 0,
    out_of_range_worst: f32 = 0,
    out_of_range_worst_joint: []const u8 = "none",
    /// The fastest joint, in rad/s, and the frame it arrives at.
    joint_speed_worst: f32 = 0,
    joint_speed_worst_joint: []const u8 = "none",
    joint_speed_worst_frame: usize = 0,
    /// The sharpest acceleration of any body, frame by frame, in m/s^2: what 99 frames in 100 stay at or under, and the
    /// worst, its body and its frame.
    acceleration_99: f32 = 0,
    acceleration_worst: f32 = 0,
    acceleration_worst_body: []const u8 = "none",
    acceleration_worst_frame: usize = 0,

    /// One line of text, for a log: `{f}`.
    pub fn format(self: Measures, writer: *Writer) Writer.Error!void {
        try writer.print("{d:.1} s: a standing toe slides {d:.3} m/s (half the time under {d:.3}), one slides " ++
            "for {d:.1} s a minute; ", .{
            self.seconds,
            self.toe_slip_mean,
            self.toe_slip_median,
            self.toe_slide_seconds_a_minute,
        });
        try writer.print("{d:.1} mm into the floor, {d:.1} at worst (frame {d}); ", .{
            self.floor_depth_mean * 1000,
            self.floor_depth_worst * 1000,
            self.floor_depth_worst_frame,
        });
        try writer.print("a joint out of range in {d:.2}% of the frames, by {d:.3} rad at worst ({s}); ", .{
            self.out_of_range_share * 100,
            self.out_of_range_worst,
            self.out_of_range_worst_joint,
        });
        try writer.print("the fastest joint {d:.1} rad/s ({s}, frame {d}); ", .{
            self.joint_speed_worst,
            self.joint_speed_worst_joint,
            self.joint_speed_worst_frame,
        });
        try writer.print("the sharpest acceleration {d:.0} m/s2 in 99 frames of 100, {d:.0} at worst ({s}, " ++
            "frame {d})", .{
            self.acceleration_99,
            self.acceleration_worst,
            self.acceleration_worst_body,
            self.acceleration_worst_frame,
        });
    }
};

/// His toes and his head, by their bodies' names in Geno's model.
const toe_names = [2][]const u8{ "LeftToeBase", "RightToeBase" };
const head_name: []const u8 = "Head";

/// Where his bodies are in one frame.
const Placed = struct {
    positions: []Vec,
    toe_is_standing: [2]bool = .{ false, false },
};

/// How far one joint of `pose` is out of its range, in radians (a slide's in metres): past the model's range for a
/// hinge or a slide, out of `box` for a ball. 0 inside, and for a joint that has no range.
fn rangeExcess(
    model: *const rbt.Model,
    joint: usize,
    pose: []const f32,
    box: ?rbt.RotationBox,
) f32 {
    const coordinates: rbt.JointCoordinates = rbt.readJointCoordinates(model, joint, pose);
    return switch (model.joint_type[joint]) {
        .hinge, .slide => |joint_type| excess: {
            const range: [2]f32 = model.joint_range[joint] orelse break :excess 0;
            break :excess rbt.jointLimitExcess(coordinates, joint_type, range, 1);
        },
        .ball => if (box) |limits| rbt.ballBoxExcess(coordinates.ballOrientation(), limits) else 0,
        .free => 0,
    };
}

/// How fast one joint turns, in rad/s. The root's own motion is no joint's, and a slide does not turn: 0.
fn jointSpeed(model: *const rbt.Model, joint: usize, joint_velocities: []const f32) f32 {
    const dof: usize = model.joint_first_dof[joint];
    return switch (model.joint_type[joint]) {
        .hinge => @abs(joint_velocities[dof]),
        .ball => length3(vec(joint_velocities[dof], joint_velocities[dof + 1], joint_velocities[dof + 2])),
        .free, .slide => 0,
    };
}

/// The least of `values` that `share` of them stay at or under, 0 where there are none. Sorts them.
fn shareStaysUnder(values: []f32, share: f32) f32 {
    if (values.len == 0) {
        return 0;
    }
    sortSlice(f32, values, {}, asc(f32));
    const count_under: usize = @ceil(share * _f32(values.len));
    return values[@max(count_under, 1) - 1];
}

/// Measures `clip`, a motion in the joint coordinates of `imported`. `boxes` is each ball joint's range
/// (`robot.rotationBoxes`: a fleet's, or the takes'), null for a joint that has none; a hinge's or a slide's range is
/// the model's. A clip of one frame has no speed, one of two no acceleration: those read 0. A pose with a number that
/// is not finite is an error: every comparison with it is false, and the clip would measure as flawless.
pub fn measureClip(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    clip: dance.Clip,
    boxes: []const ?rbt.RotationBox,
    settings: Settings,
) !Measures {
    const model: *const rbt.Model = &imported.model;
    assertf(clip.nq == model.coordinate_count and boxes.len == model.joint_count, @src(), "a clip of {d} numbers a " ++
        "frame and {d} boxes, for a model of {d} and {d} joints", .{
        clip.nq,
        boxes.len,
        model.coordinate_count,
        model.joint_count,
    });
    var measures: Measures = .{
        .frame_count = clip.frame_count,
        .seconds = _f32(clip.frame_count -| 1) * clip.frame_time,
    };
    if (clip.frame_count == 0) {
        return measures;
    }
    var toes: [2]usize = undefined;
    for (toe_names, &toes) |name, *toe| {
        toe.* = imported.bodyIndex(name) orelse return error.BodyMissingFromModel;
    }
    const head: usize = imported.bodyIndex(head_name) orelse return error.BodyMissingFromModel;

    var data: rbt.Data = try .init(gpa, model);
    defer data.deinit();
    const lowest_points: []f32 = try gpa.alloc(f32, model.body_count);
    defer gpa.free(lowest_points);
    const joint_velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(joint_velocities);
    const place_storage: []Vec = try gpa.alloc(Vec, 3 * model.body_count);
    defer gpa.free(place_storage);
    var before_last: Placed = .{ .positions = place_storage[0..model.body_count] };
    var last: Placed = .{ .positions = place_storage[model.body_count..][0..model.body_count] };
    var now: Placed = .{ .positions = place_storage[2 * model.body_count ..] };
    const slips: []f32 = try gpa.alloc(f32, 2 * clip.frame_count);
    defer gpa.free(slips);
    const accelerations: []f32 = try gpa.alloc(f32, clip.frame_count);
    defer gpa.free(accelerations);

    var slip_sum: f64 = 0;
    var sliding_steps: usize = 0;
    var depth_sum: f64 = 0;
    var frames_out_of_range: usize = 0;
    var acceleration_count: usize = 0;
    for (0..clip.frame_count) |frame| {
        for (clip.pose(frame)) |coordinate| {
            if (!isFinite(coordinate)) {
                return error.PoseNotFinite;
            }
        }
        // Where he is.
        @memcpy(data.joint_positions, clip.pose(frame));
        data.stage = .stale;
        rbt.kinematics(model, &data);
        rbt.bodyLowestPoints(model, &data, lowest_points);
        swap(Placed, &before_last, &last);
        swap(Placed, &last, &now);
        @memcpy(now.positions, data.body_positions[0..model.body_count]);
        const is_upright: bool = now.positions[head][2] > settings.standing_head_height;
        for (toes, &now.toe_is_standing) |toe, *is_standing| {
            is_standing.* = is_upright and lowest_points[toe] < settings.contact_height;
        }

        // The floor.
        const depth: f32 = @max(0, -rbt.lowestPoint(model, &data));
        depth_sum += depth;
        if (depth > measures.floor_depth_worst) {
            measures.floor_depth_worst = depth;
            measures.floor_depth_worst_frame = frame;
        }

        // The joints' ranges.
        var is_out_of_range: bool = false;
        for (0..model.joint_count) |joint| {
            const excess: f32 = rangeExcess(model, joint, clip.pose(frame), boxes[joint]);
            is_out_of_range = is_out_of_range or excess > settings.range_tolerance;
            if (excess > @max(measures.out_of_range_worst, settings.range_tolerance)) {
                measures.out_of_range_worst = excess;
                measures.out_of_range_worst_joint = imported.names[model.joint_body[joint]];
            }
        }
        frames_out_of_range += @intFromBool(is_out_of_range);

        const has_a_frame_before: bool = frame >= 1;
        if (!has_a_frame_before) {
            continue;
        }
        // The toes: a step from one standing frame to the next, so that a foot landing or leaving is no slip.
        var is_sliding: bool = false;
        for (toes, last.toe_is_standing, now.toe_is_standing) |toe, stood, stands| {
            if (stood and stands) {
                const step: Vec = now.positions[toe] - last.positions[toe];
                const speed: f32 = length3(vec(step[0], step[1], 0)) / clip.frame_time;
                slips[measures.standing_toe_steps] = speed;
                measures.standing_toe_steps += 1;
                slip_sum += speed;
                is_sliding = is_sliding or speed > settings.sliding_speed;
            }
        }
        sliding_steps += @intFromBool(is_sliding);

        // The joints' speeds.
        rbt.differentiatePos(model, joint_velocities, clip.pose(frame - 1), clip.pose(frame), clip.frame_time);
        for (0..model.joint_count) |joint| {
            const speed: f32 = jointSpeed(model, joint, joint_velocities);
            if (speed > measures.joint_speed_worst) {
                measures.joint_speed_worst = speed;
                measures.joint_speed_worst_joint = imported.names[model.joint_body[joint]];
                measures.joint_speed_worst_frame = frame;
            }
        }

        const has_two_frames_before: bool = frame >= 2;
        if (!has_two_frames_before) {
            continue;
        }
        // The jolts: each body's change of velocity over the two steps around the frame before this one.
        var sharpest: f32 = 0;
        for (1..model.body_count) |body| {
            const step_in: Vec = last.positions[body] - before_last.positions[body];
            const step_out: Vec = now.positions[body] - last.positions[body];
            const acceleration: f32 = length3(step_out - step_in) / (clip.frame_time * clip.frame_time);
            sharpest = @max(sharpest, acceleration);
            if (acceleration > measures.acceleration_worst) {
                measures.acceleration_worst = acceleration;
                measures.acceleration_worst_body = imported.names[body];
                measures.acceleration_worst_frame = frame - 1;
            }
        }
        accelerations[acceleration_count] = sharpest;
        acceleration_count += 1;
    }

    const standing_slips: []f32 = slips[0..measures.standing_toe_steps];
    measures.toe_slip_mean = _f32(slip_sum / _f64(@max(standing_slips.len, 1)));
    measures.toe_slip_median = shareStaysUnder(standing_slips, 0.5);
    measures.toe_slide_seconds_a_minute = 60 * _f32(sliding_steps) / _f32(@max(clip.frame_count - 1, 1));
    measures.floor_depth_mean = _f32(depth_sum / _f64(clip.frame_count));
    measures.out_of_range_share = _f32(frames_out_of_range) / _f32(clip.frame_count);
    measures.acceleration_99 = shareStaysUnder(accelerations[0..acceleration_count], 0.99);
    return measures;
}

// -------- Tests --------

const assets = @import("assets");
const codecs = @import("codecs.zig");
const mjcf = @import("mjcf.zig");

/// Geno's model, and clips made of his pose at rest, standing on the floor.
const TestGeno = struct {
    imported: robot_mjcf.Imported,
    /// His pose at rest, his toes 1 mm over the floor.
    standing: []f32,
    /// No range for any joint.
    no_boxes: []?rbt.RotationBox,

    const frame_time: f32 = 1.0 / 60.0;

    fn init(gpa: Allocator) !TestGeno {
        var document: codecs.xml.Document = try codecs.xml.parse(gpa, assets.geno_xml.bytes(), null);
        defer document.deinit();
        var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
        defer described.deinit();
        var imported: robot_mjcf.Imported = try robot_mjcf.build(gpa, &described, .{
            .gravity = vec(0, 0, -9.81),
            .timestep = frame_time,
            .max_contacts = 256,
        });
        errdefer imported.deinit();
        const standing: []f32 = try gpa.dupe(f32, imported.model.reference_joint_positions);
        errdefer gpa.free(standing);
        const no_boxes: []?rbt.RotationBox = try gpa.alloc(?rbt.RotationBox, imported.model.joint_count);
        errdefer gpa.free(no_boxes);
        @memset(no_boxes, null);
        var geno: TestGeno = .{ .imported = imported, .standing = standing, .no_boxes = no_boxes };
        try geno.restToesOnFloor(gpa, geno.standing);
        return geno;
    }

    fn deinit(geno: *TestGeno, gpa: Allocator) void {
        gpa.free(geno.standing);
        gpa.free(geno.no_boxes);
        geno.imported.deinit();
    }

    /// Moves `pose` up or down until its lower toe is 1 mm over the floor, wherever that puts the rest of him.
    fn restToesOnFloor(geno: *const TestGeno, gpa: Allocator, pose: []f32) !void {
        const model: *const rbt.Model = &geno.imported.model;
        var data: rbt.Data = try .init(gpa, model);
        defer data.deinit();
        const lowest_points: []f32 = try gpa.alloc(f32, model.body_count);
        defer gpa.free(lowest_points);
        @memcpy(data.joint_positions, pose);
        data.stage = .stale;
        rbt.kinematics(model, &data);
        rbt.bodyLowestPoints(model, &data, lowest_points);
        const left: usize = geno.imported.bodyIndex("LeftToeBase").?;
        const right: usize = geno.imported.bodyIndex("RightToeBase").?;
        pose[2] += 0.001 - @min(lowest_points[left], lowest_points[right]);
    }

    /// A clip of `pose`, `frame_count` times over. The caller frees it.
    fn held(
        geno: *const TestGeno,
        gpa: Allocator,
        pose: []const f32,
        frame_count: usize,
    ) !dance.Clip {
        const coordinate_count: usize = geno.imported.model.coordinate_count;
        const targets: []f32 = try gpa.alloc(f32, frame_count * coordinate_count);
        for (0..frame_count) |frame| {
            @memcpy(targets[frame * coordinate_count ..][0..coordinate_count], pose);
        }
        return .{
            .gpa = gpa,
            .frame_count = frame_count,
            .frame_time = frame_time,
            .nq = coordinate_count,
            .targets = targets,
            .residual = &.{},
            .residual_body = &.{},
        };
    }

    /// Which joint hangs `body` from its parent.
    fn jointOf(geno: *const TestGeno, body: []const u8) usize {
        const body_index: u32 = geno.imported.bodyIndex(body).?;
        return for (geno.imported.model.joint_body, 0..) |joint_body, joint| {
            if (joint_body == body_index) {
                break joint;
            }
        } else unreachable;
    }

    /// The coordinates of `body`'s joint in one frame of `clip`: a ball's quaternion.
    fn ballOf(
        geno: *const TestGeno,
        clip: dance.Clip,
        frame: usize,
        body: []const u8,
    ) *[4]f32 {
        const first: usize = geno.imported.model.joint_first_coordinate[geno.jointOf(body)];
        return clip.targets[frame * clip.nq + first ..][0..4];
    }
};

test "measureClip: what a share of the values stay under" {
    var five = [_]f32{ 5, 1, 4, 2, 3 };
    try expectEqual(@as(f32, 3), shareStaysUnder(&five, 0.5));
    try expectEqual(@as(f32, 1), shareStaysUnder(&five, 0.2));
    try expectEqual(@as(f32, 5), shareStaysUnder(&five, 1));
    var hundred: [100]f32 = undefined;
    for (&hundred, 0..) |*value, index| {
        value.* = _f32(100 - index);
    }
    try expectEqual(@as(f32, 99), shareStaysUnder(&hundred, 0.99));
    try expectEqual(@as(f32, 5), shareStaysUnder(five[4..], 0.5));
    try expectEqual(@as(f32, 0), shareStaysUnder(&.{}, 0.5));
}

test "measureClip: a pose held still on the floor asks for nothing" {
    const gpa: Allocator = testing_allocator;
    var geno: TestGeno = try .init(gpa);
    defer geno.deinit(gpa);
    var clip: dance.Clip = try geno.held(gpa, geno.standing, 61);
    defer clip.deinit();
    const measures: Measures = try measureClip(gpa, &geno.imported, clip, geno.no_boxes, .{});
    try expectEqual(@as(usize, 61), measures.frame_count);
    try expectApproxEqAbs(@as(f32, 1), measures.seconds, 1.0e-5);
    // Both toes stand through all sixty steps, or none of what follows says anything of them.
    try expectEqual(@as(usize, 120), measures.standing_toe_steps);
    try expectEqual(@as(f32, 0), measures.toe_slip_mean);
    try expectEqual(@as(f32, 0), measures.toe_slide_seconds_a_minute);
    try expectEqual(@as(f32, 0), measures.floor_depth_worst);
    try expectEqual(@as(f32, 0), measures.out_of_range_share);
    try expectEqual(@as(f32, 0), measures.joint_speed_worst);
    try expectEqual(@as(f32, 0), measures.acceleration_worst);
    // One number of one frame lost: an error, not a clip that asks for nothing.
    clip.targets[33 * clip.nq + 20] = nan(f32);
    try expectError(error.PoseNotFinite, measureClip(gpa, &geno.imported, clip, geno.no_boxes, .{}));
}

test "measureClip: a standing toe that slides - its speed, how long, and what does not count as one" {
    const gpa: Allocator = testing_allocator;
    var geno: TestGeno = try .init(gpa);
    defer geno.deinit(gpa);
    // All of him slides 0.5 m/s, 0.3 along x and 0.4 along y, over the first thirty of ninety steps.
    var clip: dance.Clip = try geno.held(gpa, geno.standing, 91);
    defer clip.deinit();
    for (0..clip.frame_count) |frame| {
        const seconds_sliding: f32 = _f32(@min(frame, 30)) * clip.frame_time;
        clip.targets[frame * clip.nq + 0] += 0.3 * seconds_sliding;
        clip.targets[frame * clip.nq + 1] += 0.4 * seconds_sliding;
    }
    const sliding: Measures = try measureClip(gpa, &geno.imported, clip, geno.no_boxes, .{});
    try expectEqual(@as(usize, 180), sliding.standing_toe_steps);
    try expectApproxEqAbs(@as(f32, 0.5 / 3.0), sliding.toe_slip_mean, 1.0e-3);
    try expectApproxEqAbs(@as(f32, 0), sliding.toe_slip_median, 1.0e-3);
    // A third of the time: 20 s of a minute, two toes sliding at once counted once.
    try expectApproxEqAbs(@as(f32, 20), sliding.toe_slide_seconds_a_minute, 1.0e-3);
    // Slower than the speed asked for, it slips but does not slide.
    const slow: Measures = try measureClip(gpa, &geno.imported, clip, geno.no_boxes, .{ .sliding_speed = 0.6 });
    try expectApproxEqAbs(@as(f32, 0.5 / 3.0), slow.toe_slip_mean, 1.0e-3);
    try expectEqual(@as(f32, 0), slow.toe_slide_seconds_a_minute);

    // 5 cm up, the same motion is a flight: no toe stands.
    for (0..clip.frame_count) |frame| {
        clip.targets[frame * clip.nq + 2] += 0.05;
    }
    const flying: Measures = try measureClip(gpa, &geno.imported, clip, geno.no_boxes, .{});
    try expectEqual(@as(usize, 0), flying.standing_toe_steps);
    try expectEqual(@as(f32, 0), flying.toe_slide_seconds_a_minute);

    // A foot that lands comes down 5 cm and 10 cm ahead in one step, 6 m/s, and stands: no slip in that.
    var landing: dance.Clip = try geno.held(gpa, geno.standing, 41);
    defer landing.deinit();
    for (0..20) |frame| {
        landing.targets[frame * landing.nq + 0] -= 0.1;
        landing.targets[frame * landing.nq + 2] += 0.05;
    }
    const landed: Measures = try measureClip(gpa, &geno.imported, landing, geno.no_boxes, .{});
    try expectEqual(@as(usize, 40), landed.standing_toe_steps);
    try expectEqual(@as(f32, 0), landed.toe_slip_mean);

    // Lying, a toe on the floor does not stand.
    const lying: []f32 = try gpa.dupe(f32, geno.standing);
    defer gpa.free(lying);
    const upright: Quat = lying[3..7].*;
    lying[3..7].* = qmul(quatFromNormAxisAngle(vec(1, 0, 0), 0.5 * pi), upright);
    try geno.restToesOnFloor(gpa, lying);
    var on_the_floor: dance.Clip = try geno.held(gpa, lying, 31);
    defer on_the_floor.deinit();
    const lies: Measures = try measureClip(gpa, &geno.imported, on_the_floor, geno.no_boxes, .{});
    try expectEqual(@as(usize, 0), lies.standing_toe_steps);
    // Only his head's height told them apart.
    const by_height: Measures = try measureClip(gpa, &geno.imported, on_the_floor, geno.no_boxes, .{
        .standing_head_height = -10,
    });
    try expect(by_height.standing_toe_steps >= 30);
}

test "measureClip: how deep he is in the floor, and how sharp a jolt of one frame is" {
    const gpa: Allocator = testing_allocator;
    var geno: TestGeno = try .init(gpa);
    defer geno.deinit(gpa);
    // In twenty-five frames of a hundred he sinks 21 mm: from 1 mm over the floor to 20 mm under it.
    var sunk: dance.Clip = try geno.held(gpa, geno.standing, 100);
    defer sunk.deinit();
    for (40..65) |frame| {
        sunk.targets[frame * sunk.nq + 2] -= 0.021;
    }
    sunk.targets[50 * sunk.nq + 2] -= 0.004;
    const depth: Measures = try measureClip(gpa, &geno.imported, sunk, geno.no_boxes, .{});
    try expectApproxEqAbs(@as(f32, (25 * 0.020 + 0.004) / 100.0), depth.floor_depth_mean, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.024), depth.floor_depth_worst, 1.0e-5);
    try expectEqual(@as(usize, 50), depth.floor_depth_worst_frame);
    // Going down and up is no slip: his toes stood all along.
    try expectEqual(@as(usize, 198), depth.standing_toe_steps);
    try expectEqual(@as(f32, 0), depth.toe_slip_mean);

    // One frame of a hundred and two is 5 mm up: twice 5 mm over a step squared, 36 m/s2, and half that on each side.
    var jolted: dance.Clip = try geno.held(gpa, geno.standing, 102);
    defer jolted.deinit();
    jolted.targets[70 * jolted.nq + 2] += 0.005;
    const jolt: Measures = try measureClip(gpa, &geno.imported, jolted, geno.no_boxes, .{});
    try expectApproxEqAbs(@as(f32, 36), jolt.acceleration_worst, 0.05);
    try expectEqual(@as(usize, 70), jolt.acceleration_worst_frame);
    // The hundred frames that have a neighbour on each side: one at 36, two at 18, the rest still.
    try expectApproxEqAbs(@as(f32, 18), jolt.acceleration_99, 0.05);
}

test "measureClip: the fastest joint and the one farthest out of its range, by name" {
    const gpa: Allocator = testing_allocator;
    var geno: TestGeno = try .init(gpa);
    defer geno.deinit(gpa);
    const axis: Vec = vec(0, 0, 1);
    // The left forearm turns at 3 rad/s all along; the right one is thrown 0.1 rad in one step, 6 rad/s, and stays. All
    // of him is turned 0.2 rad in one step, 12 rad/s: that is no joint's speed.
    var clip: dance.Clip = try geno.held(gpa, geno.standing, 41);
    defer clip.deinit();
    for (0..clip.frame_count) |frame| {
        const left: *[4]f32 = geno.ballOf(clip, frame, "LeftForeArm");
        left.* = qmul(left.*, quatFromNormAxisAngle(axis, 3 * _f32(frame) * clip.frame_time));
        if (frame >= 10) {
            const root: *[4]f32 = clip.targets[frame * clip.nq + 3 ..][0..4];
            root.* = qmul(quatFromNormAxisAngle(axis, 0.2), root.*);
        }
        if (frame >= 25) {
            const right: *[4]f32 = geno.ballOf(clip, frame, "RightForeArm");
            right.* = qmul(right.*, quatFromNormAxisAngle(axis, 0.1));
        }
    }
    const boxes: []?rbt.RotationBox = try gpa.dupe(?rbt.RotationBox, geno.no_boxes);
    defer gpa.free(boxes);
    // The left one may turn 1.51 rad: it ends at 2, past it by 0.49.
    const at_rest: Quat = geno.ballOf(clip, 0, "LeftForeArm").*;
    boxes[geno.jointOf("LeftForeArm")] = .{ .center = at_rest, .low = splat(-0.01), .high = vec(0.01, 0.01, 1.51) };
    const measures: Measures = try measureClip(gpa, &geno.imported, clip, boxes, .{});
    try expectApproxEqAbs(@as(f32, 6), measures.joint_speed_worst, 1.0e-2);
    try expectEqualStrings("RightForeArm", measures.joint_speed_worst_joint);
    try expectEqual(@as(usize, 25), measures.joint_speed_worst_frame);
    try expectApproxEqAbs(@as(f32, 0.49), measures.out_of_range_worst, 1.0e-3);
    try expectEqualStrings("LeftForeArm", measures.out_of_range_worst_joint);
    // At 0.05 rad a frame it is past 1.51 from frame 31 to frame 40: ten of forty-one.
    try expectApproxEqAbs(@as(f32, 10.0 / 41.0), measures.out_of_range_share, 1.0e-6);
}

test "measureClip: LAFAN1's own walk, run, dance and get-up on Geno" {
    const gpa: Allocator = testing_allocator;
    var geno: TestGeno = try .init(gpa);
    defer geno.deinit(gpa);
    const takes = [_]struct { name: []const u8, asset: assets.Asset }{
        .{ .name = "walk", .asset = assets.geno_walk },
        .{ .name = "run", .asset = assets.geno_run },
        .{ .name = "dance", .asset = assets.geno_dance },
        .{ .name = "get-up", .asset = assets.geno_getup },
    };
    const model: *const rbt.Model = &geno.imported.model;
    const boxes: []?rbt.RotationBox = try gpa.alloc(?rbt.RotationBox, model.joint_count);
    defer gpa.free(boxes);
    for (takes) |take| {
        var clip: dance.Clip = try .fromBytes(gpa, take.asset.bytes());
        defer clip.deinit();
        // The take's own box, with no margin: it holds every pose of the take.
        rbt.rotationBoxes(model, clip.targets, clip.frame_count, 0, boxes);
        const measures: Measures = try measureClip(gpa, &geno.imported, clip, boxes, .{});
        report.print("  {s: <7} {f}\n", .{ take.name, measures });
        try expectEqual(@as(f32, 0), measures.out_of_range_share);
        // Baked at rest on the floor (`robot_geno.restClipOnFloor`).
        try expect(measures.floor_depth_worst < 1.0e-4);
        // An actor's foot that stands, stands: at least half of the time it is still.
        try expect(measures.standing_toe_steps > 100);
        try expect(measures.toe_slip_median < measures.toe_slip_mean);
    }
}
