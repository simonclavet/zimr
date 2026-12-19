//! robot_bake_clip - a motion capture baked as a robot's clip (ZCLIP001), for the asset pipeline
//! (src/asset_pipeline.zig; src/notes/asset_pipeline_plan.md, S3).
//!
//!     robot_bake_clip <capture.bvh> <robot.xml> <pose.bvh> <out.zclip> <options>
//!
//! The two ways a capture became a clip before the pipeline, each as it was done:
//!   * `method=copy` - onto Geno, whose model is made from his own skeleton: each frame written straight into his
//!     joints (`robot_geno.copyClip`, or `copyMirroredClip` with `mirrored=1`), cut, and each frame rested on the floor
//!     (`robot_geno.restClipOnFloor`) - robot_geno's baking test, cut for cut. `pose` is his bind pose.
//!   * `method=retarget` - onto humanoid_flex2 by inverse kinematics (`robot_dance.retargetClip` over the capture's
//!     first `seconds`), smoothed at 5 Hz, cut, and lifted frame by frame clear of the floor (`robot_track.
//!     liftPerFrame`) - robot_clip_bake's jobs. `pose` is the stance the retarget starts from.
//!
//! The options, the row's as the asset table gives them: `method=copy|retarget mirrored=0|1 seconds=<s>
//! first=<frame> count=<frames>`, `count=0` for every frame from `first` on.
//!
//! Every input is an argument: robot_clip_bake read its stance from the working directory, which no cache sees. The
//! clip is read back (`Clip.fromBytes`) and must bake to the same bytes again before it is written.

const std = @import("std");
const cli = @import("cli");
const zm = @import("zm");
const rbt = @import("robot");
const dance = @import("robot_dance.zig");
const track = @import("robot_track.zig");
const geno = @import("robot_geno.zig");
const codecs = @import("codecs.zig");
const mjcf = @import("mjcf.zig");
const robot_mjcf = @import("robot_mjcf.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const tokenizeScalar = std.mem.tokenizeScalar;
const TokenIterator = std.mem.TokenIterator;
const parseInt = std.fmt.parseInt;
const parseFloat = std.fmt.parseFloat;
const vec = zm.vec;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

const Method = enum { copy, retarget };

/// A row's options, read from its text.
const ClipOptions = struct {
    method: Method = .copy,
    mirrored: bool = false,
    /// How much of the capture the retarget sees; unused by a copy.
    seconds: f32 = 0,
    first: usize = 0,
    count: usize = 0,
};

fn parseOptions(text: []const u8) !ClipOptions {
    var options: ClipOptions = .{};
    var tokens: TokenIterator(u8, .scalar) = tokenizeScalar(u8, text, ' ');
    while (tokens.next()) |token| {
        if (startsWith(u8, token, "method=")) {
            options.method = std.meta.stringToEnum(Method, token["method=".len..]) orelse
                return error.UnknownClipMethod;
        } else if (startsWith(u8, token, "mirrored=")) {
            options.mirrored = eql(u8, token["mirrored=".len..], "1");
        } else if (startsWith(u8, token, "seconds=")) {
            options.seconds = try parseFloat(f32, token["seconds=".len..]);
        } else if (startsWith(u8, token, "first=")) {
            options.first = try parseInt(usize, token["first=".len..], 10);
        } else if (startsWith(u8, token, "count=")) {
            options.count = try parseInt(usize, token["count=".len..], 10);
        } else {
            return error.UnknownClipOption;
        }
    }
    return options;
}

/// The model of the robot in `robot_xml`, built with the physics each method's clips were made with: 60 Hz, z up,
/// 256 contacts, and Newton's solver for the retarget (robot_clip_bake's robot, as the tracking stack builds it).
fn importRobot(
    gpa: Allocator,
    robot_xml: []const u8,
    method: Method,
) !robot_mjcf.Imported {
    var document: codecs.xml.Document = try codecs.xml.parse(gpa, robot_xml, null);
    defer document.deinit();
    var robot: mjcf.Robot = try mjcf.readRobot(gpa, &document);
    defer robot.deinit();
    var physics: rbt.Options = .{ .gravity = vec(0, 0, -9.81), .timestep = 1.0 / 60.0, .max_contacts = 256 };
    if (method == .retarget) {
        physics.solver.algorithm = .newton;
    }
    return robot_mjcf.build(gpa, &robot, physics);
}

/// The cut's frame count: `count`, or the rest of the clip from `first` when `count` is 0.
fn cutCount(options: ClipOptions, frame_count: usize) !usize {
    if (options.first >= frame_count) {
        return error.WindowPastTheClip;
    }
    const kept: usize = if (options.count == 0) frame_count - options.first else options.count;
    if (options.first + kept > frame_count) {
        return error.WindowPastTheClip;
    }
    return kept;
}

/// The capture copied onto Geno, cut and rested on the floor.
fn copyOntoGeno(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    pose_bvh: []const u8,
    capture: codecs.bvh.Data,
    options: ClipOptions,
) !dance.Clip {
    var bind: geno.Posed = try geno.readPose(gpa, pose_bvh);
    defer bind.deinit(gpa);
    var whole: dance.Clip = if (options.mirrored)
        try geno.copyMirroredClip(gpa, imported, bind, capture)
    else
        try geno.copyClip(gpa, imported, bind, capture);
    defer whole.deinit();
    var cut: dance.Clip = try whole.window(options.first, try cutCount(options, whole.frame_count));
    errdefer cut.deinit();
    var probe: rbt.Data = try .init(gpa, &imported.model);
    defer probe.deinit();
    _ = geno.restClipOnFloor(&imported.model, &probe, &cut, 0.001);
    return cut;
}

/// The capture retargeted onto the robot by inverse kinematics, smoothed, cut and lifted.
fn retargetOntoRobot(
    gpa: Allocator,
    imported: *const robot_mjcf.Imported,
    pose_bvh: []const u8,
    capture: codecs.bvh.Data,
    options: ClipOptions,
) !dance.Clip {
    var rest: codecs.bvh.Data = try codecs.bvh.parse(gpa, pose_bvh, null);
    defer rest.deinit();
    const model: *const rbt.Model = &imported.model;
    var raw: dance.Clip =
        try dance.retargetClip(gpa, model, imported.names, &capture, &rest, .{ .seconds = options.seconds });
    defer raw.deinit();
    var smooth: dance.Clip = try raw.smoothed(model, 5.0);
    defer smooth.deinit();
    var cut: dance.Clip = try smooth.window(options.first, try cutCount(options, smooth.frame_count));
    errdefer cut.deinit();
    var scratch: rbt.Data = try .init(gpa, model);
    defer scratch.deinit();
    _ = try track.liftPerFrame(gpa, model, &cut, &scratch, 3.0);
    return cut;
}

/// The command line (`src/command_line.zig`).
const BakeArgs = struct {
    capture: []const u8,
    robot: []const u8,
    pose: []const u8,
    output: []const u8,
    options: []const u8,
};

const bake_cli: cli.Config(BakeArgs) = .{
    .prog = "robot_bake_clip",
    .description = "Bakes a motion capture as a robot's clip (ZCLIP001) for the asset pipeline.",
    .args = .{
        .capture = .{ .description = "the .bvh capture" },
        .robot = .{ .description = "the robot's MJCF .xml" },
        .pose = .{ .description = "Geno's bind pose (copy), or the stance the retarget starts from (retarget)" },
        .output = .{ .description = "the .zclip to write" },
        .options = .{ .description = "method=copy|retarget mirrored=0|1 seconds=<s> first=<frame> count=<frames>" },
    },
};

pub fn main(init: std.process.Init) !void {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;
    const args: BakeArgs = cli.args(&init, BakeArgs, bake_cli);
    const cwd: Io.Dir = .cwd();

    const options: ClipOptions = try parseOptions(args.options);
    const capture_text: []const u8 = try cwd.readFileAlloc(io, args.capture, arena, .unlimited);
    const robot_xml: []const u8 = try cwd.readFileAlloc(io, args.robot, arena, .unlimited);
    const pose_bvh: []const u8 = try cwd.readFileAlloc(io, args.pose, arena, .unlimited);

    var imported: robot_mjcf.Imported = try importRobot(gpa, robot_xml, options.method);
    defer imported.deinit();
    var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, capture_text, null);
    defer capture.deinit();
    var clip: dance.Clip = switch (options.method) {
        .copy => try copyOntoGeno(gpa, &imported, pose_bvh, capture, options),
        .retarget => try retargetOntoRobot(gpa, &imported, pose_bvh, capture, options),
    };
    defer clip.deinit();

    const baked: []u8 = try clip.toBytes(gpa);
    defer gpa.free(baked);
    var read_back: dance.Clip = try .fromBytes(gpa, baked);
    defer read_back.deinit();
    const baked_again: []u8 = try read_back.toBytes(gpa);
    defer gpa.free(baked_again);
    if (!eql(u8, baked, baked_again)) {
        return error.ClipDoesNotReadBack;
    }
    try cwd.writeFile(io, .{ .sub_path = args.output, .data = baked });
}

test "parseOptions: every option, the defaults, and an unknown one refused" {
    const copy: ClipOptions = try parseOptions("method=copy mirrored=1 first=300 count=1200");
    try expectEqual(Method.copy, copy.method);
    try expectEqual(true, copy.mirrored);
    try expectEqual(@as(usize, 300), copy.first);
    try expectEqual(@as(usize, 1200), copy.count);
    const retarget: ClipOptions = try parseOptions("method=retarget seconds=14.5 first=540 count=300");
    try expectEqual(Method.retarget, retarget.method);
    try expectEqual(@as(f32, 14.5), retarget.seconds);
    try expectEqual(false, retarget.mirrored);
    try expectError(error.UnknownClipOption, parseOptions("method=copy speed=2"));
    try expectError(error.UnknownClipMethod, parseOptions("method=teleport"));
}

test "cutCount: count 0 keeps the rest, and a window past the clip is refused" {
    try expectEqual(@as(usize, 700), try cutCount(.{ .first = 300 }, 1000));
    try expectEqual(@as(usize, 50), try cutCount(.{ .first = 0, .count = 50 }, 1000));
    try expectError(error.WindowPastTheClip, cutCount(.{ .first = 990, .count = 20 }, 1000));
    try expectError(error.WindowPastTheClip, cutCount(.{ .first = 1000 }, 1000));
}
