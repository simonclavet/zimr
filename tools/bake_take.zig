//! bake_take - a motion capture baked as a take (ZTAKE001), for the asset pipeline (src/asset_pipeline.zig).
//!
//!     bake_take <capture.bvh> <out.ztake> <options>
//!
//! The options are the row's, as the asset table gives them - `first=<frame> count=<frames>`, `count=0` for every
//! frame from `first` on - and the same text the asset corpus hashes. The capture is parsed as every page parses it
//! (`codecs.bvh.parse`), its window kept, and the window baked (`codecs.bvh.bakeTake`): the skeleton as text, the
//! frames as the very floats the parse made of them, each still channel once. The header carries the MD5 of the options
//! - which the generated `assets` module checks as the program compiles - and of the capture, taken as the corpus takes
//! an input: its length, then its bytes.
//!
//! Before writing, the take is read back (`codecs.bvh.loadBakedTake`) and held to the window, joint for joint and
//! float for float, bit for bit: a take this writes is the capture's window, or it is not written.

const std = @import("std");
const cli = @import("cli");
const codecs = @import("codecs");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const Md5 = std.crypto.hash.Md5;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const tokenizeScalar = std.mem.tokenizeScalar;
const TokenIterator = std.mem.TokenIterator;
const parseInt = std.fmt.parseInt;
const bytesToHex = std.fmt.bytesToHex;
const writeInt = std.mem.writeInt;
const bvh = codecs.bvh;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectEqualSlices = std.testing.expectEqualSlices;

/// The frames a row keeps: `count` from `first`, or every one from `first` on when `count` is 0.
const Window = struct {
    first: usize = 0,
    count: usize = 0,
};

/// The row's options, `first=<frame> count=<frames>`, in any order, each at most once.
fn parseWindow(options: []const u8) !Window {
    var window: Window = .{};
    var tokens: TokenIterator(u8, .scalar) = tokenizeScalar(u8, options, ' ');
    while (tokens.next()) |token| {
        if (startsWith(u8, token, "first=")) {
            window.first = try parseInt(usize, token["first=".len..], 10);
        } else if (startsWith(u8, token, "count=")) {
            window.count = try parseInt(usize, token["count=".len..], 10);
        } else {
            return error.UnknownTakeOption;
        }
    }
    return window;
}

fn hexOf(hash: *Md5) [32]u8 {
    var digest: [Md5.digest_length]u8 = undefined;
    hash.final(&digest);
    return bytesToHex(digest, .lower);
}

/// The MD5 of the options' text.
fn optionsMd5(options: []const u8) [32]u8 {
    var hash: Md5 = .init(.{});
    hash.update(options);
    return hexOf(&hash);
}

/// The MD5 of one input as the asset corpus takes it (tools/asset_corpus.zig, `md5OfInputs`): its length as eight
/// little-endian bytes, then its bytes.
fn inputMd5(bytes: []const u8) [32]u8 {
    var hash: Md5 = .init(.{});
    var length: [8]u8 = undefined;
    writeInt(u64, &length, bytes.len, .little);
    hash.update(&length);
    hash.update(bytes);
    return hexOf(&hash);
}

/// Whether `loaded` is `expected`: every joint's name, parent, offset and channels, and every frame's floats, bit for
/// bit.
fn isSameCapture(expected: bvh.Data, loaded: bvh.Data) bool {
    const same_shape: bool = expected.joints.len == loaded.joints.len and
        expected.channel_count == loaded.channel_count and expected.frame_count == loaded.frame_count;
    if (!same_shape) {
        return false;
    }
    for (expected.joints, loaded.joints) |expected_joint, loaded_joint| {
        const same_joint: bool = eql(u8, expected_joint.name, loaded_joint.name) and
            expected_joint.parent == loaded_joint.parent and expected_joint.end_site == loaded_joint.end_site and
            eql(f32, &expected_joint.offset, &loaded_joint.offset) and
            eql(bvh.Channel, expected_joint.channels, loaded_joint.channels);
        if (!same_joint) {
            return false;
        }
    }
    const expected_frame_time_bits: u32 = @bitCast(expected.frame_time);
    const loaded_frame_time_bits: u32 = @bitCast(loaded.frame_time);
    const expected_bits: []const u32 = @ptrCast(expected.motion);
    const loaded_bits: []const u32 = @ptrCast(loaded.motion);
    return expected_frame_time_bits == loaded_frame_time_bits and eql(u32, expected_bits, loaded_bits);
}

/// The command line (`src/command_line.zig`).
const BakeArgs = struct {
    input: []const u8,
    output: []const u8,
    options: []const u8,
};

const bake_cli: cli.Config(BakeArgs) = .{
    .prog = "bake_take",
    .description = "Bakes a motion capture's window as a take (ZTAKE001) for the asset pipeline.",
    .args = .{
        .input = .{ .description = "the .bvh capture" },
        .output = .{ .description = "the .ztake to write" },
        .options = .{ .description = "the row's options: first=<frame> count=<frames>" },
    },
};

pub fn main(init: std.process.Init) !void {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const gpa: Allocator = arena_state.allocator();
    const io: Io = init.io;
    const args: BakeArgs = cli.args(&init, BakeArgs, bake_cli);
    const cwd: Io.Dir = .cwd();

    const window_wanted: Window = try parseWindow(args.options);
    const capture_bytes: []const u8 = try cwd.readFileAlloc(io, args.input, gpa, .unlimited);
    const capture: bvh.Data = try bvh.parse(gpa, capture_bytes, null);
    const window_fits: bool = window_wanted.first < capture.frame_count and
        window_wanted.first + window_wanted.count <= capture.frame_count;
    if (!window_fits) {
        return error.WindowPastTheCapture;
    }
    const kept_count: usize = if (window_wanted.count == 0)
        capture.frame_count - window_wanted.first
    else
        window_wanted.count;
    var window: bvh.Data = capture;
    window.frame_count = kept_count;
    const first_value: usize = window_wanted.first * capture.channel_count;
    const kept_values: usize = kept_count * capture.channel_count;
    window.motion = capture.motion[first_value..][0..kept_values];

    const md5s: bvh.BakedMd5s = .{
        .options_hex = optionsMd5(args.options),
        .inputs_hex = inputMd5(capture_bytes),
    };
    const baked: []u8 = try bvh.bakeTake(gpa, window, md5s);
    const loaded: bvh.Data = try bvh.loadBakedTake(gpa, baked);
    if (!isSameCapture(window, loaded)) {
        return error.TakeDoesNotReadBack;
    }
    try cwd.writeFile(io, .{ .sub_path = args.output, .data = baked });
}

test "parseWindow: first and count in either order, and nothing else" {
    const both: Window = try parseWindow("first=1200 count=600");
    try expectEqual(@as(usize, 1200), both.first);
    try expectEqual(@as(usize, 600), both.count);
    const reversed: Window = try parseWindow("count=5 first=2");
    try expectEqual(@as(usize, 2), reversed.first);
    const empty: Window = try parseWindow("");
    try expectEqual(@as(usize, 0), empty.count);
    try expectError(error.UnknownTakeOption, parseWindow("first=1 mirrored=true"));
}

test "inputMd5: the corpus's form - the length, then the bytes" {
    const direct: [32]u8 = inputMd5("ab");
    var hash: Md5 = .init(.{});
    hash.update(&[_]u8{ 2, 0, 0, 0, 0, 0, 0, 0 });
    hash.update("ab");
    const by_hand: [32]u8 = hexOf(&hash);
    try expectEqualSlices(u8, &by_hand, &direct);
}
