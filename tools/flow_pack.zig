//! tools/flow_pack - A FLOW's ROLLOUTS, PACKED FOR THE PHONE: `zig build flow-pack -- --run=<folder> --out=<file>`.
//!
//! A night's flow writes each rollout as a BVH on Geno's skeleton (`flow_rollout_00.bvh`, `_01`, ... in its run's
//! folder): sixty frames a second, every channel as text - about 11 MB a minute. A page on a phone wants a twentieth
//! of that. This reads the rollouts in order until one is missing, keeps one frame in `step` (`--fps`, 30 by default),
//! and stores every channel as a 16-bit step between that rollout's lowest and highest value of the channel - under a
//! centimetre for a root that travels 300 m, a hundredth of a degree for an angle. The player
//! (examples/flow_player/flow_player.zig) embeds the file, `flow_rollouts` in the asset table, and rebuilds each
//! rollout's BVH data from it.
//!
//!     flow_pack --run=<run folder> --out=<file> [--fps=<frames a second>] [--most=<rollouts>]
//!
//! THE FILE, little-endian:
//!   "ZFLOWRL1"
//!   u32 the header's length, then the header: the first rollout's HIERARCHY, closed by a one-frame MOTION of zeros,
//!       so that a BVH parser reads the skeleton from it as it is
//!   u32 channels a frame, u32 rollouts, f32 seconds a kept frame
//!   for each rollout: u32 frames; then per channel an f32 lowest value; then per channel an f32 step; then per frame,
//!       per channel, a u16 - the value is lowest + step * stored
//! Every rollout must have the first one's hierarchy, byte for byte: a rollout of another skeleton is refused.
const std = @import("std");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const indexOf = std.mem.indexOf;
const tokenizeAny = std.mem.tokenizeAny;
const parseInt = std.fmt.parseInt;
const parseFloat = std.fmt.parseFloat;
const allocPrint = std.fmt.allocPrint;
const writeInt = std.mem.writeInt;

/// The file's first eight bytes; the player refuses a file without them.
const magic: []const u8 = "ZFLOWRL1";
/// The largest stored value: a channel's highest value is stored as this.
const largest_stored: f32 = 65535.0;
/// Beyond any channel's value: where a channel's lowest and highest start before its frames are read.
const beyond_any: f32 = 3.0e38;

/// `count` as a float.
fn floatOf(count: usize) f32 {
    return @floatFromInt(count);
}

/// What the packing is asked for.
const Request = struct {
    run_folder: []const u8,
    out_path: []const u8,
    frames_a_second: f32 = 30.0,
    most_rollouts: usize = 99,
};

/// One rollout read from its BVH: its header (the text before MOTION), its channels a frame, its frames and their
/// seconds, and its values - a row a frame.
const Rollout = struct {
    header: []const u8,
    channel_count: usize,
    frame_count: usize,
    frame_seconds: f32,
    values: []f32,
};

/// The request from the command line: `--run=` and `--out=` are needed, `--fps=` and `--most=` optional.
fn readRequest(arguments: []const [:0]const u8) !Request {
    var run_folder: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var request: Request = .{ .run_folder = "", .out_path = "" };
    for (arguments[1..]) |argument| {
        if (startsWith(u8, argument, "--run=")) {
            run_folder = argument["--run=".len..];
        } else if (startsWith(u8, argument, "--out=")) {
            out_path = argument["--out=".len..];
        } else if (startsWith(u8, argument, "--fps=")) {
            request.frames_a_second = try parseFloat(f32, argument["--fps=".len..]);
        } else if (startsWith(u8, argument, "--most=")) {
            request.most_rollouts = try parseInt(usize, argument["--most=".len..], 10);
        } else {
            return error.UnknownArgument;
        }
    }
    request.run_folder = run_folder orelse return error.WantsRunFolder;
    request.out_path = out_path orelse return error.WantsOutPath;
    const fps_is_sane: bool = request.frames_a_second > 0.0;
    if (!fps_is_sane) {
        return error.WantsPositiveFps;
    }
    return request;
}

/// The channels a frame its HIERARCHY declares: the sum of every CHANNELS line's count.
fn channelsOfHeader(header: []const u8) !usize {
    var count: usize = 0;
    var tokens = tokenizeAny(u8, header, " \t\r\n");
    while (tokens.next()) |token| {
        const declares_channels: bool = eql(u8, token, "CHANNELS");
        if (declares_channels) {
            const declared: []const u8 = tokens.next() orelse return error.ChannelsWithoutCount;
            count += try parseInt(usize, declared, 10);
        }
    }
    return count;
}

/// One rollout's BVH text, read: its header kept as it is, its motion parsed into rows. Memory: with `arena`.
fn readRollout(arena: Allocator, text: []const u8) !Rollout {
    const motion_at: usize = indexOf(u8, text, "MOTION") orelse return error.NoMotion;
    const header: []const u8 = text[0..motion_at];
    const channel_count: usize = try channelsOfHeader(header);
    var tokens = tokenizeAny(u8, text[motion_at + "MOTION".len ..], " \t\r\n");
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
    const values: []f32 = try arena.alloc(f32, frame_count * channel_count);
    for (values) |*value| {
        const token: []const u8 = tokens.next() orelse return error.MotionTooShort;
        value.* = try parseFloat(f32, token);
    }
    const rollout: Rollout = .{
        .header = header,
        .channel_count = channel_count,
        .frame_count = frame_count,
        .frame_seconds = frame_seconds,
        .values = values,
    };
    return rollout;
}

/// Append `value` as four little-endian bytes.
fn putU32(bytes: *ArrayList(u8), arena: Allocator, value: u32) !void {
    var four: [4]u8 = undefined;
    writeInt(u32, &four, value, .little);
    try bytes.appendSlice(arena, &four);
}

/// Append `value` as its four little-endian bytes.
fn putF32(bytes: *ArrayList(u8), arena: Allocator, value: f32) !void {
    const bits: u32 = @bitCast(value);
    try putU32(bytes, arena, bits);
}

/// Append one rollout: its kept frames' count, each channel's lowest value and step, then its kept frames' values -
/// one frame in `step`, from the first.
fn putRollout(
    bytes: *ArrayList(u8),
    arena: Allocator,
    rollout: Rollout,
    step: usize,
) !void {
    const channels: usize = rollout.channel_count;
    const kept_count: usize = (rollout.frame_count + step - 1) / step;
    try putU32(bytes, arena, @intCast(kept_count));
    const lowest: []f32 = try arena.alloc(f32, channels);
    const highest: []f32 = try arena.alloc(f32, channels);
    @memset(lowest, beyond_any);
    @memset(highest, -beyond_any);
    var frame: usize = 0;
    while (frame < rollout.frame_count) : (frame += step) {
        const row: []const f32 = rollout.values[frame * channels ..][0..channels];
        for (row, lowest, highest) |value, *low, *high| {
            low.* = @min(low.*, value);
            high.* = @max(high.*, value);
        }
    }
    const steps: []f32 = try arena.alloc(f32, channels);
    for (steps, lowest, highest) |*channel_step, low, high| {
        channel_step.* = (high - low) / largest_stored;
    }
    for (lowest) |low| {
        try putF32(bytes, arena, low);
    }
    for (steps) |channel_step| {
        try putF32(bytes, arena, channel_step);
    }
    frame = 0;
    while (frame < rollout.frame_count) : (frame += step) {
        const row: []const f32 = rollout.values[frame * channels ..][0..channels];
        for (row, lowest, steps) |value, low, channel_step| {
            const is_constant: bool = channel_step == 0.0;
            const scaled: f32 = if (is_constant) 0.0 else (value - low) / channel_step;
            // Rounding can carry a channel's extremes a hair past its range; this tool has std alone, no zm.clamp.
            const not_below: f32 = @max(scaled, 0.0);
            const stored: u16 = @round(@min(not_below, largest_stored));
            var two: [2]u8 = undefined;
            writeInt(u16, &two, stored, .little);
            try bytes.appendSlice(arena, &two);
        }
    }
}

/// The header the player parses: `rollout`'s hierarchy, closed by a one-frame MOTION of zeros at the kept frames'
/// seconds. Memory: with `arena`.
fn playerHeader(arena: Allocator, rollout: Rollout, kept_seconds: f32) ![]const u8 {
    var text: ArrayList(u8) = .empty;
    try text.appendSlice(arena, rollout.header);
    const motion_lines: []const u8 = try allocPrint(arena, "MOTION\nFrames: 1\nFrame Time: {d}\n", .{kept_seconds});
    try text.appendSlice(arena, motion_lines);
    for (0..rollout.channel_count) |_| {
        try text.appendSlice(arena, "0 ");
    }
    try text.appendSlice(arena, "\n");
    return text.items;
}

pub fn main(init: std.process.Init) !void {
    const io: Io = init.io;
    const arena: Allocator = init.arena.allocator();
    const arguments: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    const request: Request = try readRequest(arguments);
    var out_buffer: [1024]u8 = undefined;
    // Streaming: written at positions counted from 0, a report appended to a file (`>>`) would cover what it holds.
    var out_writer: Io.File.Writer = Io.File.stdout().writerStreaming(io, &out_buffer);
    const out: *Io.Writer = &out_writer.interface;
    const cwd: Io.Dir = .cwd();
    var rollouts: ArrayList(Rollout) = .empty;
    for (0..request.most_rollouts) |index| {
        const path: []const u8 = try allocPrint(arena, "{s}/flow_rollout_{d:0>2}.bvh", .{ request.run_folder, index });
        const text: []const u8 = cwd.readFileAlloc(io, path, arena, .unlimited) catch |err| switch (err) {
            error.FileNotFound => break,
            else => return err,
        };
        const rollout: Rollout = try readRollout(arena, text);
        const has_rollouts: bool = rollouts.items.len > 0;
        if (has_rollouts) {
            const first: Rollout = rollouts.items[0];
            const same_skeleton: bool = eql(u8, rollout.header, first.header);
            const same_clock: bool = @abs(rollout.frame_seconds - first.frame_seconds) < 1.0e-6;
            if (!same_skeleton or !same_clock) {
                try out.print("flow_pack: {s} has another skeleton or clock than the first rollout's - left out\n", .{
                    path,
                });
                continue;
            }
        }
        try rollouts.append(arena, rollout);
    }
    const has_any: bool = rollouts.items.len > 0;
    if (!has_any) {
        try out.print("flow_pack: no flow_rollout_00.bvh in {s}\n", .{request.run_folder});
        try out.flush();
        return error.NoRollouts;
    }
    const first: Rollout = rollouts.items[0];
    const wanted_seconds: f32 = 1.0 / request.frames_a_second;
    const rounded_step: usize = @round(wanted_seconds / first.frame_seconds);
    const step: usize = @max(rounded_step, 1);
    const kept_seconds: f32 = first.frame_seconds * floatOf(step);
    var bytes: ArrayList(u8) = .empty;
    try bytes.appendSlice(arena, magic);
    const header: []const u8 = try playerHeader(arena, first, kept_seconds);
    try putU32(&bytes, arena, @intCast(header.len));
    try bytes.appendSlice(arena, header);
    try putU32(&bytes, arena, @intCast(first.channel_count));
    try putU32(&bytes, arena, @intCast(rollouts.items.len));
    try putF32(&bytes, arena, kept_seconds);
    var seconds_in_all: f32 = 0.0;
    for (rollouts.items) |rollout| {
        try putRollout(&bytes, arena, rollout, step);
        seconds_in_all += floatOf(rollout.frame_count) * rollout.frame_seconds;
    }
    const file: Io.File = try cwd.createFile(io, request.out_path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes.items);
    try out.print("flow_pack: {d} rollouts, {d:.0} s in all, {d} channels, one frame in {d} kept ({d:.1} a second) " ++
        "- {d:.2} MB into {s}\n", .{
        rollouts.items.len,
        seconds_in_all,
        first.channel_count,
        step,
        1.0 / kept_seconds,
        floatOf(bytes.items.len) / (1024.0 * 1024.0),
        request.out_path,
    });
    try out.flush();
}
