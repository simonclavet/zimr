//! lint:alias timings
//! timings_file.zig - what the profiler's tape holds, as a text file with the machine in front.
//!
//! Whoever makes a program faster is not always where it runs: an agent in the cloud has neither the processor nor the
//! graphics card. So one runs the program where it matters and sends this file:
//!
//!     try z.timings.start();                                          // every frame is kept from here on
//!     ...                                                             // play, or let a script play
//!     try z.timings.write(&out, gpa, "Level 3, quality high\n", inf); // what was on the tape, in words
//!     const path: []const u8 = try z.timings.save(out.buffered(), &room);
//!
//! The program has to have the profiler: `debug` and `release` do, and for true times `-Dmode=ship -Dprofile`, which
//! differs from the players' program by the timers alone. A step takes the time of two looks at the clock, some 60
//! billionths of a second.
//!
//! BEFORE AND AFTER A CHANGE compare only where everything else is the same: the same walk by a script, the same size
//! of the picture, a laptop that is plugged in, and nobody else at work. The file says all of these, so far as the
//! engine knows them; `app_lines` is for what the program knows.

const builtin = @import("builtin");
const std = @import("std");
const host = @import("host.zig");
const native_os = @import("native_os.zig");
const profiler = @import("profiler");
const wgpu = @import("wgpu.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const bufPrint = std.fmt.bufPrint;

/// How much the processor had worked when the tape was started, to see who else was at work meanwhile.
var used_before: ?native_os.ProcessorUse = null; // lint:off module-var: belongs to the profiler's one tape

/// Starts the tape with the next frame (`profiler.startTape`); one that runs starts over. Nothing in a program without
/// the profiler.
pub fn start() Allocator.Error!void {
    if (profiler.enabled) {
        if (comptime !host.is_browser) {
            // Windows may slow down a program without a window, and the times would tell of that.
            _ = native_os.optOutOfPowerThrottling();
            used_before = native_os.processorUse(native_os.servicesIo());
        }
        try profiler.startTape(host.heap, .{});
    }
}

/// The processor, the graphics card and the program: a line each, and one that says who else was at work.
fn writeMachine(out: *Io.Writer) Io.Writer.Error!void {
    if (comptime !host.is_browser) {
        var name_room: [48]u8 = undefined;
        const power: []const u8 = if (native_os.isOnBattery()) |on_battery|
            if (on_battery) ", ON ITS BATTERY: slower than when plugged in" else ", plugged in"
        else
            "";
        try out.print("processor: {s}, {d} threads{s}\n", .{
            native_os.processorName(&name_room) orelse "unknown",
            std.Thread.getCpuCount() catch 0,
            power,
        });
        const now: ?native_os.ProcessorUse = native_os.processorUse(native_os.servicesIo());
        if (used_before != null and now != null) {
            const shares: native_os.ProcessorUse.Shares = now.?.since(used_before.?);
            try out.print("  this program kept {d:.0}% of it busy meanwhile, and all others {d:.0}%\n", .{
                100 * shares.own,
                100 * shares.others,
            });
        }
    }
    var card_room: [320]u8 = undefined;
    try out.print("graphics card: {s}\n", .{wgpu.adapterInfo(&card_room)});
    const where: []const u8 = switch (host.kind) {
        .native => "in a window: a frame may wait for the screen",
        .headless => "without a window: a frame waits for no screen",
        .web => "in a browser",
        .none => "without a graphics card",
    };
    const made: []const u8 = switch (builtin.mode) {
        .debug => "to find faults (Debug), far slower than a player's",
        .safe => "with Zig's checks (ReleaseSafe), slower than a player's",
        .fast => "for speed (ReleaseFast)",
        .small => "to be small (ReleaseSmall)",
    };
    try out.print("program: made for {s}, {s}, {s}\n", .{ @tagName(builtin.os.tag), made, where });
    if (comptime host.drives_own_frames) {
        if (wgpu.vulkan_host.isValidating()) {
            try out.writeAll("  VULKAN'S VALIDATION LAYER IS ON: the main thread takes longer than a player's\n");
        }
        var time_room: [native_os.DateAndTime.most_text_bytes]u8 = undefined;
        try out.print("made on {s}\n", .{native_os.dateAndTimeNow(native_os.servicesIo()).text(&time_room)});
    }
}

/// The whole text: the program's own lines first, then the machine, then the times of the tape's last `last_s` seconds
/// (`inf` for all of it).
pub fn write(
    out: *Io.Writer,
    gpa: Allocator,
    app_lines: []const u8,
    last_s: f64,
) profiler.TimingsError!void {
    try out.writeAll(app_lines);
    try writeMachine(out);
    try out.writeByte('\n');
    try profiler.writeTimings(out, gpa, last_s);
}

/// The text as a file of its own, `timings_2026-12-28_17-20-11.txt`: where a script's run leaves its pictures
/// (`ZIMR_CAPTURE_DIR`), or beside the program. Returns its path, written into `path_room`. Not in a browser, which
/// has no files: there `write` can fill the clipboard.
pub fn save(text: []const u8, path_room: []u8) ![]const u8 {
    const io: Io = native_os.servicesIo();
    var folder_room: [512]u8 = undefined;
    const folder: []const u8 = native_os.environmentVariable("ZIMR_CAPTURE_DIR", &folder_room) orelse
        native_os.executableFolder(io, &folder_room) orelse ".";
    const now: native_os.DateAndTime = native_os.dateAndTimeNow(io);
    const path: []const u8 = try bufPrint(
        path_room,
        "{s}/timings_{d}-{d:0>2}-{d:0>2}_{d:0>2}-{d:0>2}-{d:0>2}.txt",
        .{ folder, now.year, now.month, now.day, now.hour, now.minute, now.second },
    );
    try native_os.makeFolder(io, folder);
    try native_os.writeWhole(host.heap, io, path, text);
    return path;
}
