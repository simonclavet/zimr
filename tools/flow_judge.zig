//! tools/flow_judge - A FLOW's ROLLOUTS, JUDGED AGAINST ITS TAKES: the tests of
//! src/notes/flowmatching_kinematic_character_plan.md, section 0.1, that no trainer file holds - T3's floor and
//! drift, T4 (the distribution by category) and T5 (the changes from one motion to another, and the copies) - beside
//! T3's slip and jitter, read from the run's own `flow_measures.csv`.
//!
//!     flow_judge --run=<run folder> [--takes-zon=<run.zon>] [--takes-folder=<folder>] [--stride=<frames>]
//!
//! THE TAKES are a recipe's get-up database (`.getup_database` in a run's `run.zon`: its folder, and each take's name,
//! first frame and count) - by default the judged run's own; `--takes-zon=` judges a run against another run's takes,
//! as LT6's rollouts against the ninth night's, the control that must fail. A take's category is its name's: walk,
//! run (and sprint), dance, get-up (fallAndGetUp). The minute's four embedded clips are not read: 60 s beside 50
//! minutes.
//!
//! EVERY FRAME IS A POSE VECTOR, a take's as a rollout's: twelve joints - the chest, the head, the hands, elbows,
//! knees, feet and toes - placed from the hips in the hips' heading frame (the line from the right hip to the left,
//! flattened onto the floor), each with its height above the floor as it is, so that lying and standing differ; the
//! hips' height; and the hips' velocity in the same frame over a quarter second, all in metres. Every `stride`-th
//! frame of the takes (4: fifteen a second), and of the takes mirrored - left and right swapped, the sideways axis
//! turned over, since the flow learned the mirror images too - is a point of the database; every `stride`-th frame of
//! a rollout finds its nearest point by the plain Euclidean distance, and takes that point's category.
//!
//! WHAT IT SAYS, per rollout and in all, each test against its bar (the plan's, PROVISIONAL):
//!   T3 floor   no rollout's lowest hips under -0.02 m; five in six stand at some moment (hips over 0.85 m)
//!   T3 drift   five in six keep the hips' mean height within 0.15 m, and the standing share (hips over 0.75 m)
//!              within 20 points, from their first third to their last
//!   T3 slip    the rollouts' raw foot slip and jitter as multiples of the takes' (`flow_measures.csv`): USABLE at
//!              most 5 and 2, GOOD at most 2 and 2
//!   T4         each category's share of the rollouts' frames within 10 points of the takes'; the standing share too
//!   T5         at least one change of category a minute (the labels held by a majority over a second, a change
//!              counted only into a category then held 2 s); the longest stretch that follows one take frame after
//!              frame under 4 s
//! and how far the rollouts' poses are from the nearest pose an actor held.
const std = @import("std");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const eqlIgnoreCase = std.ascii.eqlIgnoreCase;
const startsWith = std.mem.startsWith;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const tokenizeAny = std.mem.tokenizeAny;
const splitScalar = std.mem.splitScalar;
const trimEnd = std.mem.trimEnd;
const sortSlice = std.mem.sort;
const ascending = std.sort.asc;
const parseInt = std.fmt.parseInt;
const parseFloat = std.fmt.parseFloat;
const allocPrint = std.fmt.allocPrint;
const pathJoin = std.fs.path.join;
const dirname = std.fs.path.dirname;
const page_allocator = std.heap.page_allocator;

const Vec3 = @Vector(3, f32); // lint:off prefer-vec: this tool is std alone, with no zm to take Vec3 from
/// A rotation as x, y, z, w - Hamilton's convention, `chained(a, b)` applying b first, as zm's `qmul`.
const Quat = @Vector(4, f32); // lint:off prefer-vec: this tool is std alone, with no zm to take Vec from
const Chunk = @Vector(8, f32);

/// `value` in every lane.
fn spread(value: f32) Vec3 {
    return @splat(value);
}

/// Captures are in centimetres, angles in degrees; everything judged is in metres.
const centimetre: f32 = 0.01;
const radians_a_degree: f32 = 0.017453292519943295;
/// The velocity's weight in the pose vector: its metres a second over this many seconds.
const velocity_seconds: f32 = 0.25;
/// Frames on each side of a frame its velocity is taken over.
const velocity_reach: usize = 2;
const beyond_any: f32 = 3.0e38;

/// THE BARS (the plan's section 0.1, provisional).
const floor_hips_m: f32 = -0.02;
const stood_hips_m: f32 = 0.85;
const standing_hips_m: f32 = 0.75;
const drift_height_m: f32 = 0.15;
const drift_share: f32 = 0.20;
const share_points: f32 = 0.10;
const least_switches_a_minute: f32 = 1.0;
const longest_copy_seconds: f32 = 4.0;
const usable_slip_times: f32 = 5.0;
const good_slip_times: f32 = 2.0;
const usable_jitter_times: f32 = 2.0;
const good_jitter_times: f32 = 2.0;
/// Five in six of the rollouts must pass a per-rollout test.
const passing_share: f32 = 5.0 / 6.0;
/// A category label is held by the majority over this many seconds around it.
const label_window_seconds: f32 = 1.0;
/// A change of category counts only into a category held this long: a shorter stretch is the one before it, lingering
/// - LT6's lying rollouts flickered between get-up and walk on crouched poses, 8.9 "changes" a minute of no change.
const least_segment_seconds: f32 = 2.0;

/// `count` as a float.
fn floatOf(count: usize) f32 {
    return @floatFromInt(count);
}

fn innerProduct(a: Vec3, b: Vec3) f32 {
    return @reduce(.Add, a * b);
}

fn crossProduct(a: Vec3, b: Vec3) Vec3 {
    const result: Vec3 = .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
    return result;
}

/// The rotation that applies `b`, then `a`.
fn chained(a: Quat, b: Quat) Quat {
    const a_axis: Vec3 = .{ a[0], a[1], a[2] };
    const b_axis: Vec3 = .{ b[0], b[1], b[2] };
    const a_real: Vec3 = @splat(a[3]);
    const b_real: Vec3 = @splat(b[3]);
    const axis: Vec3 = a_real * b_axis + b_real * a_axis + crossProduct(a_axis, b_axis);
    const real: f32 = a[3] * b[3] - innerProduct(a_axis, b_axis);
    const result: Quat = .{ axis[0], axis[1], axis[2], real };
    return result;
}

/// `v` turned by `q`.
fn turned(q: Quat, v: Vec3) Vec3 {
    const axis: Vec3 = .{ q[0], q[1], q[2] };
    const two: Vec3 = @splat(2.0);
    const real: Vec3 = @splat(q[3]);
    const twice_cross: Vec3 = two * crossProduct(axis, v);
    return v + real * twice_cross + crossProduct(axis, twice_cross);
}

/// The rotation by `radians` about the unit vector `axis`.
fn turnAbout(axis: Vec3, radians: f32) Quat {
    const half: f32 = 0.5 * radians;
    const sine: f32 = @sin(half);
    const result: Quat = .{ axis[0] * sine, axis[1] * sine, axis[2] * sine, @cos(half) };
    return result;
}

/// A motion's category, by its take's name - or `nowhere`, a rollout pose farther than `nowhere_distance_m` from every
/// pose of the takes, which no category describes.
const Category = enum(u8) {
    walk,
    run,
    dance,
    getup,
    nowhere,
    other,

    const count: usize = 6;

    fn ofTake(name: []const u8) Category {
        const is_walk: bool = startsWith(u8, name, "walk");
        const is_run: bool = startsWith(u8, name, "run") or startsWith(u8, name, "sprint");
        const is_dance: bool = startsWith(u8, name, "dance");
        const is_getup: bool = startsWith(u8, name, "fallAndGetUp");
        if (is_walk) {
            return .walk;
        }
        if (is_run) {
            return .run;
        }
        if (is_dance) {
            return .dance;
        }
        if (is_getup) {
            return .getup;
        }
        return .other;
    }

    fn place(category: Category) usize {
        return @backingInt(category);
    }
};

const all_categories = [Category.count]Category{ .walk, .run, .dance, .getup, .nowhere, .other };

/// A rollout pose farther than this from every pose of the takes - the root mean square of the pose vector's numbers,
/// metres - is `nowhere`: its nearest take pose names no motion it resembles. The check run's median was 0.05 m.
const nowhere_distance_m: f32 = 0.15;

const Channel = enum { x_position, y_position, z_position, x_rotation, y_rotation, z_rotation };

const channel_names = [_][]const u8{ "Xposition", "Yposition", "Zposition", "Xrotation", "Yrotation", "Zrotation" };
const all_channels = [_]Channel{ .x_position, .y_position, .z_position, .x_rotation, .y_rotation, .z_rotation };

fn channelOf(name: []const u8) !Channel {
    for (channel_names, all_channels) |known, channel| {
        const names_match: bool = eqlIgnoreCase(name, known);
        if (names_match) {
            return channel;
        }
    }
    return error.UnknownChannel;
}

/// One joint of a capture's hierarchy.
const Joint = struct {
    name: []const u8,
    /// -1 for the root; always below the joint's own place, as a BVH lists its joints depth first.
    parent: i32,
    offset: Vec3,
    channels: []const Channel,
    /// Where its channels start in a frame's row.
    first_channel: usize,
};

/// A BVH, read: its joints, and its frames' values, a row a frame.
const Capture = struct {
    joints: []const Joint,
    channel_count: usize,
    frame_count: usize,
    frame_seconds: f32,
    values: []const f32,

    fn row(capture: Capture, frame: usize) []const f32 {
        return capture.values[frame * capture.channel_count ..][0..capture.channel_count];
    }
};

/// A BVH's text, read whole. Memory: with `arena`; the joints' names point into `text`.
fn readCapture(arena: Allocator, text: []const u8) !Capture {
    var joints: ArrayList(Joint) = .empty;
    // The joints whose braces are open, innermost last.
    var open: ArrayList(i32) = .empty;
    var channel_total: usize = 0;
    var tokens = tokenizeAny(u8, text, " \t\r\n");
    while (tokens.next()) |token| {
        const starts_joint: bool = eql(u8, token, "ROOT") or eql(u8, token, "JOINT");
        const starts_end_site: bool = eql(u8, token, "End");
        const gives_offset: bool = eql(u8, token, "OFFSET");
        const gives_channels: bool = eql(u8, token, "CHANNELS");
        const closes: bool = eql(u8, token, "}");
        const reaches_motion: bool = eql(u8, token, "MOTION");
        if (starts_joint) {
            const name: []const u8 = tokens.next() orelse return error.JointWithoutName;
            const has_parent: bool = open.items.len > 0;
            const parent: i32 = if (has_parent) open.items[open.items.len - 1] else -1;
            const joint: Joint = .{
                .name = name,
                .parent = parent,
                .offset = @splat(0.0),
                .channels = &.{},
                .first_channel = 0,
            };
            try joints.append(arena, joint);
            const brace: []const u8 = tokens.next() orelse return error.JointWithoutBrace;
            if (!eql(u8, brace, "{")) {
                return error.JointWithoutBrace;
            }
            try open.append(arena, @intCast(joints.items.len - 1));
        } else if (starts_end_site) {
            // "Site", "{", "OFFSET", three numbers, "}": no joint, no channels.
            for (0..7) |_| {
                _ = tokens.next() orelse return error.EndSiteCut;
            }
        } else if (gives_offset) {
            const current: usize = @intCast(open.items[open.items.len - 1]);
            var offset: [3]f32 = undefined;
            for (&offset) |*along_axis| {
                along_axis.* = try parseFloat(f32, tokens.next() orelse return error.OffsetCut);
            }
            joints.items[current].offset = offset;
        } else if (gives_channels) {
            const current: usize = @intCast(open.items[open.items.len - 1]);
            const declared: usize = try parseInt(usize, tokens.next() orelse return error.ChannelsCut, 10);
            const channels: []Channel = try arena.alloc(Channel, declared);
            for (channels) |*channel| {
                channel.* = try channelOf(tokens.next() orelse return error.ChannelsCut);
            }
            joints.items[current].channels = channels;
            joints.items[current].first_channel = channel_total;
            channel_total += declared;
        } else if (closes) {
            _ = open.pop();
        } else if (reaches_motion) {
            break;
        }
    }
    const frames_label: []const u8 = tokens.next() orelse return error.NoFrames;
    if (!eql(u8, frames_label, "Frames:")) {
        return error.NoFrames;
    }
    const frame_count: usize = try parseInt(usize, tokens.next() orelse return error.NoFrames, 10);
    const frame_word: []const u8 = tokens.next() orelse return error.NoFrameTime;
    const time_word: []const u8 = tokens.next() orelse return error.NoFrameTime;
    const says_frame_time: bool = eql(u8, frame_word, "Frame") and eql(u8, time_word, "Time:");
    if (!says_frame_time) {
        return error.NoFrameTime;
    }
    const frame_seconds: f32 = try parseFloat(f32, tokens.next() orelse return error.NoFrameTime);
    const values: []f32 = try arena.alloc(f32, frame_count * channel_total);
    for (values) |*value| {
        value.* = try parseFloat(f32, tokens.next() orelse return error.MotionCut);
    }
    const capture: Capture = .{
        .joints = joints.items,
        .channel_count = channel_total,
        .frame_count = frame_count,
        .frame_seconds = frame_seconds,
        .values = values,
    };
    return capture;
}

/// Every joint's place (centimetres) and turn at `frame`, by the BVH's own rule: a joint's position channels, or its
/// offset, from its parent, in its parent's turn; its rotation channels composed in their order.
fn placeJoints(
    capture: Capture,
    frame: usize,
    out_places: []Vec3,
    out_turns: []Quat,
) void {
    const values: []const f32 = capture.row(frame);
    for (capture.joints, 0..) |joint, index| {
        var translation: Vec3 = joint.offset;
        var turn: Quat = .{ 0.0, 0.0, 0.0, 1.0 };
        for (joint.channels, 0..) |channel, within| {
            const value: f32 = values[joint.first_channel + within];
            const radians: f32 = value * radians_a_degree;
            switch (channel) {
                .x_position => translation[0] = value,
                .y_position => translation[1] = value,
                .z_position => translation[2] = value,
                .x_rotation => turn = chained(turn, turnAbout(.{ 1.0, 0.0, 0.0 }, radians)),
                .y_rotation => turn = chained(turn, turnAbout(.{ 0.0, 1.0, 0.0 }, radians)),
                .z_rotation => turn = chained(turn, turnAbout(.{ 0.0, 0.0, 1.0 }, radians)),
            }
        }
        const is_root: bool = joint.parent < 0;
        if (is_root) {
            out_places[index] = translation;
            out_turns[index] = turn;
        } else {
            const parent: usize = @intCast(joint.parent);
            out_places[index] = out_places[parent] + turned(out_turns[parent], translation);
            out_turns[index] = chained(out_turns[parent], turn);
        }
    }
}

/// The joints the pose vector reads, in its order; a left joint's right twin comes next.
const feature_joint_names = [_][]const u8{
    "Spine2",
    "Head",
    "LeftHand",
    "RightHand",
    "LeftForeArm",
    "RightForeArm",
    "LeftLeg",
    "RightLeg",
    "LeftFoot",
    "RightFoot",
    "LeftToeBase",
    "RightToeBase",
};
/// The places in `feature_joint_names` of the left joints; each one's right twin is the next.
const left_places = [_]usize{ 2, 4, 6, 8, 10 };
const feature_joint_count: usize = feature_joint_names.len;
/// Three numbers a joint, then the hips' height, then their velocity: sideways, up, forward.
const feature_width: usize = 3 * feature_joint_count + 4;
const hips_height_place: usize = 3 * feature_joint_count;
const velocity_place: usize = hips_height_place + 1;

fn jointNamed(joints: []const Joint, name: []const u8) !usize {
    for (joints, 0..) |joint, index| {
        const names_match: bool = eql(u8, joint.name, name);
        if (names_match) {
            return index;
        }
    }
    return error.JointMissing;
}

/// Where a capture holds the joints the pose vector reads.
const KeyJoints = struct {
    hips: usize,
    left_hip: usize,
    right_hip: usize,
    features: [feature_joint_count]usize,

    fn of(joints: []const Joint) !KeyJoints {
        var keys: KeyJoints = .{
            .hips = try jointNamed(joints, "Hips"),
            .left_hip = try jointNamed(joints, "LeftUpLeg"),
            .right_hip = try jointNamed(joints, "RightUpLeg"),
            .features = undefined,
        };
        for (&keys.features, feature_joint_names) |*feature, name| {
            feature.* = try jointNamed(joints, name);
        }
        const hips_is_root: bool = joints[keys.hips].parent < 0;
        if (!hips_is_root) {
            return error.HipsNotTheRoot;
        }
        return keys;
    }
};

/// The hips' place at `frame` (centimetres): the root's translation, its position channels or its offset.
fn hipsPlace(capture: Capture, keys: KeyJoints, frame: usize) Vec3 {
    const hips: Joint = capture.joints[keys.hips];
    const values: []const f32 = capture.row(frame);
    var place: Vec3 = hips.offset;
    for (hips.channels, 0..) |channel, within| {
        const value: f32 = values[hips.first_channel + within];
        switch (channel) {
            .x_position => place[0] = value,
            .y_position => place[1] = value,
            .z_position => place[2] = value,
            else => {},
        }
    }
    return place;
}

/// The pose vector of `frame` (the file's doc), into `out_features`. `places` and `turns` are scratch, a joint each.
fn poseVector(
    capture: Capture,
    keys: KeyJoints,
    frame: usize,
    places: []Vec3,
    turns: []Quat,
    out_features: []f32,
) void {
    placeJoints(capture, frame, places, turns);
    const hips: Vec3 = places[keys.hips];
    const hip_line: Vec3 = places[keys.left_hip] - places[keys.right_hip];
    const flat_line: Vec3 = .{ hip_line[0], 0.0, hip_line[2] };
    const flat_length: f32 = @sqrt(innerProduct(flat_line, flat_line));
    const has_heading: bool = flat_length > 1.0e-4;
    const sideways: Vec3 = if (has_heading) flat_line / spread(flat_length) else .{ 1.0, 0.0, 0.0 };
    const forward: Vec3 = .{ -sideways[2], 0.0, sideways[0] };
    for (keys.features, 0..) |joint, slot| {
        const from_hips: Vec3 = (places[joint] - hips) * spread(centimetre);
        out_features[3 * slot] = innerProduct(from_hips, sideways);
        out_features[3 * slot + 1] = places[joint][1] * centimetre;
        out_features[3 * slot + 2] = innerProduct(from_hips, forward);
    }
    out_features[hips_height_place] = hips[1] * centimetre;
    const earlier: usize = frame -| velocity_reach;
    const later: usize = @min(frame + velocity_reach, capture.frame_count - 1);
    const span_seconds: f32 = floatOf(later - earlier) * capture.frame_seconds;
    const has_span: bool = span_seconds > 0.0;
    const travel_cm: Vec3 = hipsPlace(capture, keys, later) - hipsPlace(capture, keys, earlier);
    const travel: Vec3 = travel_cm * spread(centimetre);
    const velocity: Vec3 = if (has_span) travel / spread(span_seconds) else spread(0.0);
    out_features[velocity_place] = innerProduct(velocity, sideways) * velocity_seconds;
    out_features[velocity_place + 1] = velocity[1] * velocity_seconds;
    out_features[velocity_place + 2] = innerProduct(velocity, forward) * velocity_seconds;
}

/// A point is STILL when nothing moves, against the point `seconds` before it: the twelve joints, placed from the hips,
/// at a root mean square of under this many metres a second, and the hips themselves under it too. The check run's
/// rollout 03 sat on the floor for 56 s; the takes' actors are still for seconds at a time.
const still_speed_m_s: f32 = 0.15;

/// How fast a pose moves against the one `seconds` before it: its twelve joints from the hips (their root mean
/// square, metres a second) and the hips themselves (metres a second).
const Speeds = struct {
    joints: f32,
    hips: f32,
};

fn speedsOf(previous: []const f32, current: []const f32, seconds: f32) Speeds {
    var squared: f32 = 0.0;
    for (0..3 * feature_joint_count) |place| {
        const moved: f32 = current[place] - previous[place];
        squared += moved * moved;
    }
    var hips_squared: f32 = 0.0;
    for (0..3) |axis| {
        const component: f32 = current[velocity_place + axis] / velocity_seconds;
        hips_squared += component * component;
    }
    const speeds: Speeds = .{
        .joints = @sqrt(squared / floatOf(feature_joint_count)) / seconds,
        .hips = @sqrt(hips_squared),
    };
    return speeds;
}

/// Whether the pose vector `current` is still after `previous`, `seconds` before it (`still_speed_m_s`).
fn isStill(previous: []const f32, current: []const f32, seconds: f32) bool {
    const speeds: Speeds = speedsOf(previous, current, seconds);
    return speeds.joints < still_speed_m_s and speeds.hips < still_speed_m_s;
}

/// `features` mirrored: left and right swapped, and every sideways number turned over.
fn mirrorVector(features: []const f32, out_mirrored: []f32) void {
    @memcpy(out_mirrored, features);
    for (left_places) |left| {
        for (0..3) |axis| {
            const left_value: f32 = out_mirrored[3 * left + axis];
            out_mirrored[3 * left + axis] = out_mirrored[3 * (left + 1) + axis];
            out_mirrored[3 * (left + 1) + axis] = left_value;
        }
    }
    for (0..feature_joint_count) |slot| {
        out_mirrored[3 * slot] = -out_mirrored[3 * slot];
    }
    out_mirrored[velocity_place] = -out_mirrored[velocity_place];
}

/// One cut of a take, as a recipe names it.
const TakeCut = struct {
    name: []const u8,
    first: usize,
    count: usize,
};

/// A recipe's get-up database: the folder its takes are read from, relative to the run's folder, and its cuts.
const Recipe = struct {
    folder: []const u8,
    cuts: []TakeCut,
};

/// The number after `key`, the first `key` from `from` on.
fn numberAfter(zon: []const u8, from: usize, key: []const u8) !usize {
    const key_at: usize = indexOfPos(u8, zon, from, key) orelse return error.NumberMissing;
    const start: usize = key_at + key.len;
    var end: usize = start;
    while (end < zon.len and zon[end] >= '0' and zon[end] <= '9') : (end += 1) {}
    return parseInt(usize, zon[start..end], 10);
}

/// A run's `run.zon`, read for its get-up database only: its folder, then every take's name, first frame and count.
fn readRecipe(arena: Allocator, zon: []const u8) !Recipe {
    const database_at: usize = indexOf(u8, zon, ".getup_database") orelse return error.NoGetupDatabase;
    const folder_key: []const u8 = ".folder = \"";
    const folder_at: usize = indexOfPos(u8, zon, database_at, folder_key) orelse return error.NoFolder;
    const folder_start: usize = folder_at + folder_key.len;
    const folder_end: usize = indexOfPos(u8, zon, folder_start, "\"") orelse return error.NoFolder;
    var cuts: ArrayList(TakeCut) = .empty;
    const name_key: []const u8 = ".name = \"";
    var cursor: usize = folder_end;
    while (indexOfPos(u8, zon, cursor, name_key)) |name_at| {
        const name_start: usize = name_at + name_key.len;
        const name_end: usize = indexOfPos(u8, zon, name_start, "\"") orelse return error.NameCut;
        const cut: TakeCut = .{
            .name = zon[name_start..name_end],
            .first = try numberAfter(zon, name_end, ".first = "),
            .count = try numberAfter(zon, name_end, ".count = "),
        };
        try cuts.append(arena, cut);
        cursor = name_end;
    }
    const recipe: Recipe = .{ .folder = zon[folder_start..folder_end], .cuts = cuts.items };
    return recipe;
}

/// What a point of the database is: its take, its frame there, mirrored or not, and the take's category.
const Entry = struct {
    take: u16,
    frame: u32,
    mirrored: bool,
    category: Category,
};

/// The takes' points: their pose vectors, a row each, and what each is; and the takes' own shares, from their
/// unmirrored points - frames by category, and how many stand.
const Database = struct {
    rows: ArrayList(f32) = .empty,
    entries: ArrayList(Entry) = .empty,
    take_names: ArrayList([]const u8) = .empty,
    points_by_category: [Category.count]usize = @splat(0),
    standing_points: usize = 0,
    own_points: usize = 0,
    /// The takes' own stillness: their still points (`isStill`, unmirrored), and their longest still stretch, seconds.
    still_points: usize = 0,
    longest_still_seconds: f32 = 0.0,

    fn rowOf(database: *const Database, index: usize) []const f32 {
        return database.rows.items[index * feature_width ..][0..feature_width];
    }
};

/// What the command line asks for.
const Request = struct {
    run_folder: []const u8,
    takes_zon: ?[]const u8 = null,
    takes_folder: ?[]const u8 = null,
    stride: usize = 4,
    /// The rollout whose points are said one a second (`--trace=<index>`), or none.
    trace: ?usize = null,
};

fn readRequest(arguments: []const [:0]const u8) !Request {
    var run_folder: ?[]const u8 = null;
    var request: Request = .{ .run_folder = "" };
    for (arguments[1..]) |argument| {
        if (startsWith(u8, argument, "--run=")) {
            run_folder = argument["--run=".len..];
        } else if (startsWith(u8, argument, "--takes-zon=")) {
            request.takes_zon = argument["--takes-zon=".len..];
        } else if (startsWith(u8, argument, "--takes-folder=")) {
            request.takes_folder = argument["--takes-folder=".len..];
        } else if (startsWith(u8, argument, "--stride=")) {
            request.stride = try parseInt(usize, argument["--stride=".len..], 10);
        } else if (startsWith(u8, argument, "--trace=")) {
            request.trace = try parseInt(usize, argument["--trace=".len..], 10);
        } else {
            return error.UnknownArgument;
        }
    }
    request.run_folder = run_folder orelse return error.WantsRunFolder;
    const stride_is_sane: bool = request.stride > 0;
    if (!stride_is_sane) {
        return error.WantsPositiveStride;
    }
    return request;
}

/// The takes read and sampled into `database`: each cut's every `stride`-th frame, and its mirror image. Each take is
/// read in an arena of its own, freed before the next. Says each take as it goes.
fn fillDatabase(
    gpa: Allocator,
    io: Io,
    out: *Io.Writer,
    takes_folder: []const u8,
    recipe: Recipe,
    stride: usize,
    database: *Database,
) !void {
    var row: [feature_width]f32 = undefined;
    var mirrored_row: [feature_width]f32 = undefined;
    for (recipe.cuts, 0..) |cut, take_index| {
        var take_arena: ArenaAllocator = .init(page_allocator);
        defer take_arena.deinit();
        const arena: Allocator = take_arena.allocator();
        const file_name: []const u8 = try allocPrint(arena, "{s}.bvh", .{cut.name});
        const path: []const u8 = try pathJoin(arena, &.{ takes_folder, file_name });
        const text: []const u8 = try Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
        const capture: Capture = try readCapture(arena, text);
        const keys: KeyJoints = try .of(capture.joints);
        const places: []Vec3 = try arena.alloc(Vec3, capture.joints.len);
        const turns: []Quat = try arena.alloc(Quat, capture.joints.len);
        const category: Category = .ofTake(cut.name);
        const last: usize = @min(cut.first + cut.count, capture.frame_count);
        const name_copy: []const u8 = try gpa.dupe(u8, cut.name);
        try database.take_names.append(gpa, name_copy);
        var frame: usize = cut.first;
        var sampled: usize = 0;
        const point_seconds: f32 = capture.frame_seconds * floatOf(stride);
        var previous_row: [feature_width]f32 = undefined;
        var still_run: usize = 0;
        while (frame < last) : (frame += stride) {
            poseVector(capture, keys, frame, places, turns, &row);
            const is_still: bool = sampled > 0 and isStill(&previous_row, &row, point_seconds);
            still_run = if (is_still) still_run + 1 else 0;
            if (is_still) {
                database.still_points += 1;
            }
            const still_seconds: f32 = floatOf(still_run) * point_seconds;
            database.longest_still_seconds = @max(database.longest_still_seconds, still_seconds);
            previous_row = row;
            mirrorVector(&row, &mirrored_row);
            try database.rows.appendSlice(gpa, &row);
            try database.rows.appendSlice(gpa, &mirrored_row);
            const entry: Entry = .{
                .take = @intCast(take_index),
                .frame = @intCast(frame),
                .mirrored = false,
                .category = category,
            };
            var mirrored_entry: Entry = entry;
            mirrored_entry.mirrored = true;
            try database.entries.append(gpa, entry);
            try database.entries.append(gpa, mirrored_entry);
            database.points_by_category[category.place()] += 1;
            const stands: bool = row[hips_height_place] > standing_hips_m;
            if (stands) {
                database.standing_points += 1;
            }
            database.own_points += 1;
            sampled += 1;
        }
        try out.print("flow_judge: take {s} ({s}) - frames {d} to {d} of {d}, {d} points and their mirror images\n", .{
            cut.name,
            @tagName(category),
            cut.first,
            last,
            capture.frame_count,
            sampled,
        });
        try out.flush();
    }
}

/// A rollout point's nearest database point, and the squared distance to it.
const Nearest = struct {
    index: usize,
    squared: f32,
};

/// The database point nearest `query`, by the Euclidean distance - each candidate given up as soon as its partial sum
/// passes the best so far.
fn nearestPoint(database: *const Database, query: []const f32) Nearest {
    var best: Nearest = .{ .index = 0, .squared = beyond_any };
    const point_count: usize = database.entries.items.len;
    for (0..point_count) |index| {
        const candidate: []const f32 = database.rowOf(index);
        var squared: f32 = 0.0;
        var at: usize = 0;
        while (at < feature_width) : (at += 8) {
            const query_chunk: Chunk = query[at..][0..8].*;
            const candidate_chunk: Chunk = candidate[at..][0..8].*;
            const gap: Chunk = query_chunk - candidate_chunk;
            squared += @reduce(.Add, gap * gap);
            const is_beaten: bool = squared >= best.squared;
            if (is_beaten) {
                break;
            }
        }
        const is_nearer: bool = squared < best.squared;
        if (is_nearer) {
            best = .{ .index = index, .squared = squared };
        }
    }
    return best;
}

/// One rollout, judged.
const RolloutJudgement = struct {
    seconds: f32,
    lowest_hips_m: f32,
    highest_hips_m: f32,
    first_third_hips_m: f32,
    last_third_hips_m: f32,
    first_third_standing: f32,
    last_third_standing: f32,
    points_by_category: [Category.count]usize,
    standing_points: usize,
    point_count: usize,
    switches: usize,
    longest_copy_seconds: f32,
    median_distance_m: f32,
    /// Its still points (`isStill`), and its longest stretch of them, seconds.
    still_points: usize,
    longest_still_seconds: f32,

    fn keepsItsHeight(judgement: RolloutJudgement) bool {
        const height_moved: f32 = @abs(judgement.last_third_hips_m - judgement.first_third_hips_m);
        const share_moved: f32 = @abs(judgement.last_third_standing - judgement.first_third_standing);
        return height_moved <= drift_height_m and share_moved <= drift_share;
    }
};

/// The majority category over `window` points on each side of every point, into `out_held`.
fn holdLabels(labels: []const Category, window: usize, out_held: []Category) void {
    for (out_held, 0..) |*held, at| {
        var votes: [Category.count]usize = @splat(0);
        const from: usize = at -| window;
        const to: usize = @min(labels.len, at + window + 1);
        for (labels[from..to]) |label| {
            votes[label.place()] += 1;
        }
        var winner: Category = labels[at];
        for (all_categories) |category| {
            const has_more: bool = votes[category.place()] > votes[winner.place()];
            if (has_more) {
                winner = category;
            }
        }
        held.* = winner;
    }
}

fn meanOf(values: []const f32) f32 {
    var sum: f32 = 0.0;
    for (values) |value| {
        sum += value;
    }
    return sum / floatOf(@max(values.len, 1));
}

/// The share of `values` over `bar`.
fn shareAbove(values: []const f32, bar: f32) f32 {
    var above: usize = 0;
    for (values) |value| {
        const is_above: bool = value > bar;
        if (is_above) {
            above += 1;
        }
    }
    return floatOf(above) / floatOf(@max(values.len, 1));
}

/// The changes of category in `held`, counting only segments of at least `least_points`: a shorter segment is given
/// to the segment before it (or, at the start, to the one after), so a flicker is no change.
fn countChanges(held: []const Category, least_points: usize) usize {
    var changes: usize = 0;
    var kept_label: ?Category = null;
    var at: usize = 0;
    while (at < held.len) {
        const label: Category = held[at];
        var end: usize = at + 1;
        while (end < held.len and held[end] == label) : (end += 1) {}
        const is_long_enough: bool = end - at >= least_points;
        if (is_long_enough) {
            const is_first: bool = kept_label == null;
            const is_new: bool = !is_first and kept_label.? != label;
            if (is_new) {
                changes += 1;
            }
            kept_label = label;
        }
        at = end;
    }
    return changes;
}

/// Rollout `capture`, judged point by point against `database`. Scratch with `arena`.
fn judgeRollout(
    arena: Allocator,
    database: *const Database,
    capture: Capture,
    stride: usize,
    trace_out: ?*Io.Writer,
) !RolloutJudgement {
    const keys: KeyJoints = try .of(capture.joints);
    const places: []Vec3 = try arena.alloc(Vec3, capture.joints.len);
    const turns: []Quat = try arena.alloc(Quat, capture.joints.len);
    var lowest: f32 = beyond_any;
    var highest: f32 = -beyond_any;
    for (0..capture.frame_count) |frame| {
        const height: f32 = hipsPlace(capture, keys, frame)[1] * centimetre;
        lowest = @min(lowest, height);
        highest = @max(highest, height);
    }
    const point_count: usize = (capture.frame_count + stride - 1) / stride;
    const point_seconds: f32 = capture.frame_seconds * floatOf(stride);
    const labels: []Category = try arena.alloc(Category, point_count);
    const heights: []f32 = try arena.alloc(f32, point_count);
    const distances: []f32 = try arena.alloc(f32, point_count);
    const nearest_entries: []Entry = try arena.alloc(Entry, point_count);
    var row: [feature_width]f32 = undefined;
    var previous_row: [feature_width]f32 = undefined;
    var still_run: usize = 0;
    var still_points: usize = 0;
    var longest_still: usize = 0;
    const rounded_points_a_second: usize = @round(1.0 / point_seconds);
    const points_a_second: usize = @max(rounded_points_a_second, 1);
    for (0..point_count) |point| {
        const frame: usize = point * stride;
        poseVector(capture, keys, frame, places, turns, &row);
        const nearest: Nearest = nearestPoint(database, &row);
        const entry: Entry = database.entries.items[nearest.index];
        const distance: f32 = @sqrt(nearest.squared / floatOf(feature_width));
        const is_nowhere: bool = distance > nowhere_distance_m;
        labels[point] = if (is_nowhere) .nowhere else entry.category;
        nearest_entries[point] = entry;
        heights[point] = row[hips_height_place];
        distances[point] = distance;
        const has_previous: bool = point > 0;
        const speeds: Speeds = if (has_previous) speedsOf(&previous_row, &row, point_seconds) else .{
            .joints = 0.0,
            .hips = 0.0,
        };
        const is_still: bool = has_previous and isStill(&previous_row, &row, point_seconds);
        still_run = if (is_still) still_run + 1 else 0;
        if (is_still) {
            still_points += 1;
        }
        longest_still = @max(longest_still, still_run);
        previous_row = row;
        // The trace: a line a second - the heights, the speeds, the nearest take pose and how far it is.
        const traces_here: bool = trace_out != null and point % points_a_second == 0;
        if (traces_here) {
            const lowest_foot: f32 = @min(row[3 * 8 + 1], row[3 * 9 + 1]);
            try trace_out.?.print("  {d:5.1} s: hips {d:.2} m, head {d:.2} m, lowest foot {d:.2} m; joints " ++
                "{d:.2} m/s, hips {d:.2} m/s - nearest {s}{s} frame {d}, {d:.3} m away: {s}{s}\n", .{
                floatOf(frame) * capture.frame_seconds,
                row[hips_height_place],
                row[3 * 1 + 1],
                lowest_foot,
                speeds.joints,
                speeds.hips,
                database.take_names.items[entry.take],
                if (entry.mirrored) " (mirrored)" else "",
                entry.frame,
                distance,
                @tagName(labels[point]),
                if (is_still) ", still" else "",
            });
        }
    }
    const rounded_window: usize = @round(0.5 * label_window_seconds / point_seconds);
    const window: usize = @max(rounded_window, 1);
    const held: []Category = try arena.alloc(Category, point_count);
    holdLabels(labels, window, held);
    var judgement: RolloutJudgement = .{
        .seconds = floatOf(capture.frame_count) * capture.frame_seconds,
        .lowest_hips_m = lowest,
        .highest_hips_m = highest,
        .first_third_hips_m = 0.0,
        .last_third_hips_m = 0.0,
        .first_third_standing = 0.0,
        .last_third_standing = 0.0,
        .points_by_category = @splat(0),
        .standing_points = 0,
        .point_count = point_count,
        .switches = 0,
        .longest_copy_seconds = 0.0,
        .median_distance_m = 0.0,
        .still_points = still_points,
        .longest_still_seconds = floatOf(longest_still) * point_seconds,
    };
    for (held, heights) |label, height| {
        judgement.points_by_category[label.place()] += 1;
        const stands: bool = height > standing_hips_m;
        if (stands) {
            judgement.standing_points += 1;
        }
    }
    const rounded_least: usize = @round(least_segment_seconds / point_seconds);
    judgement.switches = countChanges(held, @max(rounded_least, 1));
    const third: usize = @max(point_count / 3, 1);
    const first_third: []const f32 = heights[0..third];
    const last_third: []const f32 = heights[point_count - third ..];
    judgement.first_third_hips_m = meanOf(first_third);
    judgement.last_third_hips_m = meanOf(last_third);
    judgement.first_third_standing = shareAbove(first_third, standing_hips_m);
    judgement.last_third_standing = shareAbove(last_third, standing_hips_m);
    // A copy: points whose nearest take frames come from one take, mirrored alike, each advancing by between half
    // and twice the rollout's own stride - the take played on at about its pace.
    var run_points: usize = 1;
    var longest_points: usize = 1;
    for (1..point_count) |point| {
        const before: Entry = nearest_entries[point - 1];
        const now: Entry = nearest_entries[point];
        const same_take: bool = before.take == now.take and before.mirrored == now.mirrored;
        const advance: i64 = @as(i64, now.frame) - @as(i64, before.frame);
        const half_stride: i64 = @intCast(stride / 2);
        const twice_stride: i64 = @intCast(2 * stride);
        const at_its_pace: bool = advance >= half_stride and advance <= twice_stride;
        const follows: bool = same_take and at_its_pace;
        run_points = if (follows) run_points + 1 else 1;
        longest_points = @max(longest_points, run_points);
    }
    judgement.longest_copy_seconds = floatOf(longest_points) * point_seconds;
    sortSlice(f32, distances, {}, ascending(f32));
    judgement.median_distance_m = distances[point_count / 2];
    return judgement;
}

/// The takes' and the rollouts' raw foot slip and jitter, from a run's `flow_measures.csv`: rows `takes` and
/// `rollouts` with no smoothing, columns 4 (slip, cm a frame) and 6 (jitter, cm).
const Measures = struct {
    takes_slip: f32,
    takes_jitter: f32,
    rollouts_slip: f32,
    rollouts_jitter: f32,
};

fn readMeasures(csv: []const u8) !Measures {
    var measures: Measures = .{ .takes_slip = 0, .takes_jitter = 0, .rollouts_slip = 0, .rollouts_jitter = 0 };
    var found_takes: bool = false;
    var found_rollouts: bool = false;
    var lines = splitScalar(u8, csv, '\n');
    while (lines.next()) |line| {
        var columns: [9][]const u8 = undefined;
        var fields = splitScalar(u8, trimEnd(u8, line, "\r"), ',');
        var column_count: usize = 0;
        while (fields.next()) |field| {
            if (column_count < columns.len) {
                columns[column_count] = field;
            }
            column_count += 1;
        }
        const is_row: bool = column_count >= 7;
        if (!is_row) {
            continue;
        }
        const is_raw: bool = eql(u8, columns[1], "0.00");
        const is_takes: bool = eql(u8, columns[0], "takes") and is_raw;
        const is_rollouts: bool = eql(u8, columns[0], "rollouts") and is_raw;
        if (is_takes) {
            measures.takes_slip = try parseFloat(f32, columns[4]);
            measures.takes_jitter = try parseFloat(f32, columns[6]);
            found_takes = true;
        }
        if (is_rollouts) {
            measures.rollouts_slip = try parseFloat(f32, columns[4]);
            measures.rollouts_jitter = try parseFloat(f32, columns[6]);
            found_rollouts = true;
        }
    }
    const found_both: bool = found_takes and found_rollouts;
    if (!found_both) {
        return error.MeasuresMissing;
    }
    return measures;
}

fn verdict(passes: bool) []const u8 {
    return if (passes) "PASS" else "FAIL";
}

/// T6's bars: the share of the get-ups from the takes' lying poses that rise as their bars ask - USABLE half,
/// GOOD five in six (the plan's 12 and 20 of 24).
const usable_getup_share: f32 = 0.5;
const good_getup_share: f32 = 5.0 / 6.0;

/// A get-up probe's count, as the trainer says it: so many of so many rollouts rose as their bars ask.
const RiseCount = struct {
    risen: usize,
    rollouts: usize,
};

/// The count in the trainer's line "... free - <risen> of <rollouts> rollouts rose as their bars ask ...", or null for
/// a line that does not say it.
fn riseCountOf(line: []const u8) ?RiseCount {
    const marker: []const u8 = "free - ";
    const marker_at: usize = indexOf(u8, line, marker) orelse return null;
    var words = tokenizeAny(u8, line[marker_at + marker.len ..], " ");
    const risen_word: []const u8 = words.next() orelse return null;
    const of_word: []const u8 = words.next() orelse return null;
    const rollouts_word: []const u8 = words.next() orelse return null;
    const says_of: bool = eql(u8, of_word, "of");
    if (!says_of) {
        return null;
    }
    const risen: usize = parseInt(usize, risen_word, 10) catch return null;
    const rollouts: usize = parseInt(usize, rollouts_word, 10) catch return null;
    const count: RiseCount = .{ .risen = risen, .rollouts = rollouts };
    return count;
}

/// T1 and T6 from the trainer's own lines in the run's `console.txt`: the takes it read, and how many of its get-ups
/// from the takes' lying poses rose as their bars ask (its first such line, the free one). Says so when there is none.
fn sayTrainerLines(
    io: Io,
    arena: Allocator,
    out: *Io.Writer,
    run_folder: []const u8,
) !void {
    const console_path: []const u8 = try pathJoin(arena, &.{ run_folder, "console.txt" });
    const console: []const u8 = Io.Dir.cwd().readFileAlloc(io, console_path, arena, .unlimited) catch {
        try out.print("T1, T6: no console.txt in {s} - the trainer's own lines are not there to read\n", .{run_folder});
        return;
    };
    var said_takes: bool = false;
    var said_getups: bool = false;
    var lines = splitScalar(u8, console, '\n');
    while (lines.next()) |raw_line| {
        const line: []const u8 = trimEnd(u8, raw_line, "\r");
        const names_the_takes: bool = indexOf(u8, line, "the get-up database - ") != null;
        if (names_the_takes and !said_takes) {
            try out.print("T1: {s}\n", .{line});
            said_takes = true;
        }
        const says_free_getups: bool = indexOf(u8, line, "get-ups from lying poses, free - ") != null;
        if (says_free_getups and !said_getups) {
            if (riseCountOf(line)) |count| {
                const share: f32 = floatOf(count.risen) / floatOf(@max(count.rollouts, 1));
                try out.print("T6: {d} of {d} get-ups from the takes' lying poses rose as their bars ask - " ++
                    "USABLE {s}, GOOD {s}\n", .{
                    count.risen,
                    count.rollouts,
                    verdict(share >= usable_getup_share),
                    verdict(share >= good_getup_share),
                });
                said_getups = true;
            }
        }
    }
    if (!said_getups) {
        try out.print("T6: no get-up line from the takes' lying poses in {s}\n", .{console_path});
    }
}

pub fn main(init: std.process.Init) !void {
    const io: Io = init.io;
    const arena: Allocator = init.arena.allocator();
    const arguments: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    const request: Request = try readRequest(arguments);
    var out_buffer: [4096]u8 = undefined;
    var out_writer: Io.File.Writer = Io.File.stdout().writer(io, &out_buffer);
    const out: *Io.Writer = &out_writer.interface;
    const cwd: Io.Dir = .cwd();

    // The takes: the recipe's database, its folder relative to the zon's own folder unless given.
    const own_zon: []const u8 = try pathJoin(arena, &.{ request.run_folder, "run.zon" });
    const zon_path: []const u8 = request.takes_zon orelse own_zon;
    const zon: []const u8 = try cwd.readFileAlloc(io, zon_path, arena, .unlimited);
    const recipe: Recipe = try readRecipe(arena, zon);
    const zon_folder: []const u8 = dirname(zon_path) orelse ".";
    const recipe_folder: []const u8 = try pathJoin(arena, &.{ zon_folder, recipe.folder });
    const takes_folder: []const u8 = request.takes_folder orelse recipe_folder;
    try out.print("flow_judge: the takes of {s} - {d} cuts, from {s}\n", .{ zon_path, recipe.cuts.len, takes_folder });
    try out.flush();
    var database: Database = .{};
    try fillDatabase(arena, io, out, takes_folder, recipe, request.stride, &database);
    const own_points: f32 = floatOf(database.own_points);
    try out.print("flow_judge: {d} points, {d} with their mirror images\n", .{
        database.own_points,
        database.entries.items.len,
    });

    // The rollouts, each judged in an arena of its own.
    var judgements: ArrayList(RolloutJudgement) = .empty;
    for (0..100) |index| {
        var rollout_arena: ArenaAllocator = .init(page_allocator);
        defer rollout_arena.deinit();
        const scratch: Allocator = rollout_arena.allocator();
        const name: []const u8 = try allocPrint(scratch, "flow_rollout_{d:0>2}.bvh", .{index});
        const path: []const u8 = try pathJoin(scratch, &.{ request.run_folder, name });
        const text: []const u8 = cwd.readFileAlloc(io, path, scratch, .unlimited) catch |err| switch (err) {
            error.FileNotFound => break,
            else => return err,
        };
        const capture: Capture = try readCapture(scratch, text);
        const is_traced: bool = request.trace == index;
        if (is_traced) {
            try out.print("rollout {d:0>2}, point by point:\n", .{index});
        }
        const trace_out: ?*Io.Writer = if (is_traced) out else null;
        const judgement: RolloutJudgement = try judgeRollout(scratch, &database, capture, request.stride, trace_out);
        try judgements.append(arena, judgement);
        const points: f32 = floatOf(judgement.point_count);
        try out.print("rollout {d:0>2}: {d:.0} s, hips {d:.2} to {d:.2} m, thirds {d:.2} -> {d:.2} m and {d:.0}% -> " ++
            "{d:.0}% standing ({s}); walk {d:.0}% run {d:.0}% dance {d:.0}% get-up {d:.0}% nowhere {d:.0}%; " ++
            "{d} changes; longest copy {d:.1} s; median distance {d:.3} m; still {d:.0}%, longest {d:.1} s\n", .{
            index,
            judgement.seconds,
            judgement.lowest_hips_m,
            judgement.highest_hips_m,
            judgement.first_third_hips_m,
            judgement.last_third_hips_m,
            100.0 * judgement.first_third_standing,
            100.0 * judgement.last_third_standing,
            if (judgement.keepsItsHeight()) "holds" else "drifts",
            100.0 * floatOf(judgement.points_by_category[Category.walk.place()]) / points,
            100.0 * floatOf(judgement.points_by_category[Category.run.place()]) / points,
            100.0 * floatOf(judgement.points_by_category[Category.dance.place()]) / points,
            100.0 * floatOf(judgement.points_by_category[Category.getup.place()]) / points,
            100.0 * floatOf(judgement.points_by_category[Category.nowhere.place()]) / points,
            judgement.switches,
            judgement.longest_copy_seconds,
            judgement.median_distance_m,
            100.0 * floatOf(judgement.still_points) / points,
            judgement.longest_still_seconds,
        });
        try out.flush();
    }
    const rollout_count: usize = judgements.items.len;
    if (rollout_count == 0) {
        try out.print("flow_judge: no flow_rollout_00.bvh in {s}\n", .{request.run_folder});
        try out.flush();
        return error.NoRollouts;
    }

    // In all.
    var floor_holds: bool = true;
    var stood: usize = 0;
    var kept_height: usize = 0;
    var points_by_category: [Category.count]usize = @splat(0);
    var standing_points: usize = 0;
    var point_count: usize = 0;
    var switches: usize = 0;
    var seconds: f32 = 0.0;
    var longest_copy: f32 = 0.0;
    var still_points: usize = 0;
    var longest_still: f32 = 0.0;
    for (judgements.items) |judgement| {
        still_points += judgement.still_points;
        longest_still = @max(longest_still, judgement.longest_still_seconds);
        const sinks: bool = judgement.lowest_hips_m < floor_hips_m;
        if (sinks) {
            floor_holds = false;
        }
        const stands_up: bool = judgement.highest_hips_m > stood_hips_m;
        if (stands_up) {
            stood += 1;
        }
        if (judgement.keepsItsHeight()) {
            kept_height += 1;
        }
        for (&points_by_category, judgement.points_by_category) |*total, count| {
            total.* += count;
        }
        standing_points += judgement.standing_points;
        point_count += judgement.point_count;
        switches += judgement.switches;
        seconds += judgement.seconds;
        longest_copy = @max(longest_copy, judgement.longest_copy_seconds);
    }
    const needed: f32 = passing_share * floatOf(rollout_count);
    const enough_stood: bool = floatOf(stood) >= needed;
    const enough_kept: bool = floatOf(kept_height) >= needed;
    try out.print("\nT3 floor: lowest hips {s} -0.02 m in every rollout; " ++
        "{d} of {d} stand (hips over 0.85 m) - {s}\n", .{
        if (floor_holds) "above" else "NOT above",
        stood,
        rollout_count,
        verdict(floor_holds and enough_stood),
    });
    try out.print("T3 drift: {d} of {d} keep their height from their first third to their last - {s}\n", .{
        kept_height,
        rollout_count,
        verdict(enough_kept),
    });
    const measures_path: []const u8 = try pathJoin(arena, &.{ request.run_folder, "flow_measures.csv" });
    const has_measures: bool = if (cwd.readFileAlloc(io, measures_path, arena, .unlimited)) |csv| blk: {
        const measures: Measures = readMeasures(csv) catch break :blk false;
        const slip_times: f32 = measures.rollouts_slip / measures.takes_slip;
        const jitter_times: f32 = measures.rollouts_jitter / measures.takes_jitter;
        const usable: bool = slip_times <= usable_slip_times and jitter_times <= usable_jitter_times;
        const good: bool = slip_times <= good_slip_times and jitter_times <= good_jitter_times;
        try out.print("T3 slip: foot slip {d:.1} x the takes', jitter {d:.1} x - USABLE {s}, GOOD {s}\n", .{
            slip_times,
            jitter_times,
            verdict(usable),
            verdict(good),
        });
        break :blk true;
    } else |_| false;
    if (!has_measures) {
        try out.print("T3 slip: no flow_measures.csv with takes and rollouts rows in {s}\n", .{request.run_folder});
    }
    var shares_hold: bool = true;
    const points: f32 = floatOf(point_count);
    try out.print("T4 shares, rollouts against takes:", .{});
    for (all_categories) |category| {
        const rollout_share: f32 = floatOf(points_by_category[category.place()]) / points;
        const takes_share: f32 = floatOf(database.points_by_category[category.place()]) / own_points;
        const is_present: bool = rollout_share > 0.0 or takes_share > 0.0;
        if (!is_present) {
            continue;
        }
        const share_holds: bool = @abs(rollout_share - takes_share) <= share_points;
        if (!share_holds) {
            shares_hold = false;
        }
        try out.print(" {s} {d:.0}% / {d:.0}%;", .{ @tagName(category), 100.0 * rollout_share, 100.0 * takes_share });
    }
    const rollouts_standing: f32 = floatOf(standing_points) / points;
    const takes_standing: f32 = floatOf(database.standing_points) / own_points;
    const standing_holds: bool = @abs(rollouts_standing - takes_standing) <= share_points;
    try out.print(" standing {d:.0}% / {d:.0}% - {s}\n", .{
        100.0 * rollouts_standing,
        100.0 * takes_standing,
        verdict(shares_hold and standing_holds),
    });
    const minutes: f32 = seconds / 60.0;
    const switches_a_minute: f32 = floatOf(switches) / minutes;
    const changes_enough: bool = switches_a_minute >= least_switches_a_minute;
    const copies_short: bool = longest_copy < longest_copy_seconds;
    try out.print("T5: {d:.1} changes of category a minute; longest copy of one take {d:.1} s - {s}\n", .{
        switches_a_minute,
        longest_copy,
        verdict(changes_enough and copies_short),
    });
    const rollouts_still: f32 = floatOf(still_points) / points;
    const takes_still: f32 = floatOf(database.still_points) / own_points;
    const still_share_holds: bool = @abs(rollouts_still - takes_still) <= share_points;
    const still_stretch_holds: bool = longest_still <= database.longest_still_seconds;
    try out.print("T5 moving: still {d:.0}% of the time, the takes {d:.0}%; the longest still stretch {d:.1} s, " ++
        "the takes' {d:.1} s - {s}\n", .{
        100.0 * rollouts_still,
        100.0 * takes_still,
        longest_still,
        database.longest_still_seconds,
        verdict(still_share_holds and still_stretch_holds),
    });
    try sayTrainerLines(io, arena, out, request.run_folder);
    try out.flush();
}
