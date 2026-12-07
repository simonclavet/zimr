//! native_wgsl_check - the build's check that a native program embeds no WGSL.
//!
//! The native host runs SPIR-V only. Given a shader module in WGSL it refuses it, by name - but at run time, when the
//! program first builds that shader, on a machine that may be far from this one. A WGSL shader inside a native program
//! means some build path embedded the browser's form of a shader where the native one belonged, as the engine's
//! shaders embedded for apps once were.
//!
//! WGSL marks each shader stage's entry point with an attribute - `@vertex`, `@fragment` or `@compute` - and goes on as
//! WGSL does: blank space, then another attribute (`@compute @workgroup_size(64)`) or the entry point's `fn`. No SPIR-V
//! module contains that, and no engine code compiled into a native program does, so a native program that does embeds
//! WGSL somewhere. The marker's text alone is not enough: it turns up by chance. The launcher once held the log message
//! `compute: timestamps ...` right after machine code whose last byte was 0x40, an `@`. So a marker counts only when
//! what follows it goes on as WGSL (`continuesAsWgsl`). This check reads each program after it links, and fails the
//! build at the first marker, printing the text that follows it: usually the shader's own first lines, which name it.
//!
//! Usage: `native_wgsl_check <program>...` (build.zig runs it on every Windows program it builds).

const std = @import("std");
const cli = @import("cli");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Writer = Io.Writer;
const File = Io.File;
const findPos = std.mem.findPos;
const startsWith = std.mem.startsWith;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// The attributes that mark a WGSL shader stage's entry point.
const wgsl_entry_markers = [_][]const u8{ "@vertex", "@fragment", "@compute" };

/// How many bytes after a marker are printed: enough for a WGSL entry point's signature.
const excerpt_length: usize = 120;

const CheckArgs = struct {
    programs: []const []const u8 = &.{},
};

const check_cli: cli.Config(CheckArgs) = .{
    .prog = "native_wgsl_check",
    .description = "Fails when a native program embeds WGSL: the native host runs SPIR-V only.",
    .args = .{ .programs = .{ .description = "the native programs to check" } },
};

/// Where a WGSL entry marker was found.
const Found = struct {
    marker: []const u8,
    offset: usize,
};

/// Whether `byte` is blank space between WGSL tokens: a space, a tab or a line break.
fn isBlank(byte: u8) bool {
    return byte == ' ' or byte == '\t' or byte == '\r' or byte == '\n';
}

/// Whether `rest`, the bytes right after an entry marker, go on as WGSL does: blank space, then another attribute
/// (`@compute @workgroup_size(64, 1, 1)`, the blank optional) or the entry point's `fn` (`@fragment`, then
/// `fn entry(...)` on the next line). The marker's text going on otherwise - `@compute: timestamps ...` - is no marker.
fn continuesAsWgsl(rest: []const u8) bool {
    var index: usize = 0;
    while (index < rest.len and isBlank(rest[index])) {
        index += 1;
    }
    const next: []const u8 = rest[index..];
    if (startsWith(u8, next, "@")) {
        return true;
    }
    const has_blank_before: bool = index > 0;
    const is_fn: bool = startsWith(u8, next, "fn") and next.len > 2 and isBlank(next[2]);
    return has_blank_before and is_fn;
}

/// The earliest WGSL entry marker in `bytes` that goes on as WGSL (`continuesAsWgsl`), or null when it holds none.
fn firstMarker(bytes: []const u8) ?Found {
    var earliest: ?Found = null;
    for (wgsl_entry_markers) |marker| {
        var search_from: usize = 0;
        while (findPos(u8, bytes, search_from, marker)) |offset| {
            if (continuesAsWgsl(bytes[offset + marker.len ..])) {
                const is_earlier: bool = if (earliest) |found| offset < found.offset else true;
                if (is_earlier) {
                    earliest = .{ .marker = marker, .offset = offset };
                }
                break;
            }
            search_from = offset + 1;
        }
    }
    return earliest;
}

/// Writes `bytes` with every byte outside printable ASCII shown as `.`, so a binary's surroundings print on one line.
fn writePrintable(w: *Writer, bytes: []const u8) Writer.Error!void {
    for (bytes) |byte| {
        const is_printable: bool = byte >= ' ' and byte <= '~';
        try w.writeByte(if (is_printable) byte else '.');
    }
}

pub fn main(init: std.process.Init) !void {
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const io: Io = init.io;
    const cwd: Io.Dir = .cwd();
    const args: CheckArgs = cli.args(&init, CheckArgs, check_cli);
    var aw: Writer.Allocating = .init(gpa);
    const w: *Writer = &aw.writer;
    var failures: usize = 0;
    for (args.programs) |path| {
        const bytes: []const u8 = cwd.readFileAlloc(io, path, gpa, .unlimited) catch {
            try w.print("native-wgsl-check: cannot read {s}\n", .{path});
            failures += 1;
            continue;
        };
        const found: Found = firstMarker(bytes) orelse continue;
        const excerpt_end: usize = @min(bytes.len, found.offset + excerpt_length);
        try w.print("native-wgsl-check: {s} embeds WGSL - a native program must embed SPIR-V only. At byte {d}: ", .{
            path,
            found.offset,
        });
        try writePrintable(w, bytes[found.offset..excerpt_end]);
        try w.writeByte('\n');
        failures += 1;
    }
    if (failures == 0) {
        return;
    }
    try File.stderr().writeStreamingAll(io, aw.written());
    std.process.exit(1);
}

test "native-wgsl-check: finds the earliest entry marker, and none in SPIR-V-like bytes" {
    const shader_text: []const u8 = "struct Out { x: f32 }\n@fragment fn main() {}\n@vertex fn other() {}\n";
    const found: Found = firstMarker(shader_text) orelse return error.MarkerMissed;
    try expectEqualStrings("@fragment", found.marker);
    try expectEqual(@as(usize, 22), found.offset);
    const spirv_like = [_]u8{ 0x03, 0x02, 0x23, 0x07, 0x00, 0x00, 0x01, 0x00, '@', 'x' };
    try expect(firstMarker(&spirv_like) == null);
}

test "native-wgsl-check: a marker's text that does not go on as WGSL is no marker" {
    // The bytes the launcher held on 2026-12-06: the 0x40 that ends `mov rbx, [rbp+0x40]`, then a log message.
    const machine_code_then_log: []const u8 = "\x48\x8b\x5d\x40compute: timestamps {s}, a tick every {d} ns";
    try expect(firstMarker(machine_code_then_log) == null);
    try expect(firstMarker("@computed @vertexes @fragment") == null);
    // A chance marker before a shader does not hide the shader.
    const chance_then_shader: []const u8 = "@compute: log text\x00@vertex\r\nfn entry() {}\n";
    const found: Found = firstMarker(chance_then_shader) orelse return error.MarkerMissed;
    try expectEqualStrings("@vertex", found.marker);
    try expectEqual(@as(usize, 19), found.offset);
}

test "native-wgsl-check: finds the forms the shaders take" {
    // spv2wgsl writes `@compute @workgroup_size(...)`; the engine's .wgsl files put the `fn` on the next line.
    const generated: []const u8 = "@compute @workgroup_size(64, 1, 1)\nfn fwd_out(inputs: fwd_outInputs) {}\n";
    try expect(firstMarker(generated) != null);
    const handwritten: []const u8 = "@fragment\nfn entry(inputs: entryInputs) -> entryOutputs {}\n";
    try expect(firstMarker(handwritten) != null);
}
