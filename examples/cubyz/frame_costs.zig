//! examples/cubyz/frame_costs.zig - what the parts of a frame cost on a device, measured by the game itself.
//!
//! A frame rate does not say where a phone's time goes. The GPU's own time, which not every browser gives, is one sum
//! for all passes, and a frame that waits for the GPU looks like one that waits for the screen. So the game draws one
//! and the same view for half a minute and changes something else about it every few seconds: a quarter of the pixels,
//! the hidden faces too, no shadows. What a frame then takes longer or shorter is what the thing costs.
//!
//! A button in the settings starts it (`game_ui.zig`). `ClientApp.updateFrame` in `cubyz.zig` calls `step` once a frame
//! and hands `changes()` on to `WorldRenderer.renderWorld`.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const _f32 = zm._f32;

const Writer = Io.Writer;
const containsAtLeast = std.mem.containsAtLeast;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

/// How a frame differs from the game's own.
pub const Changes = struct {
    /// Times the width and the height of the picture.
    resolution: f32 = 1.0,
    /// Also the faces that point away are drawn: the same pixels from about twice the faces.
    draws_hidden_faces: bool = false,
    /// Each draw of the land is cut into so many: the same faces from more calls.
    parts_a_draw: u32 = 1,
    draws_shadows_every_frame: bool = false,
    has_shadows: bool = true,
    has_bloom: bool = true,
    has_land: bool = true,
};

/// What is changed while one line of the table is measured.
const Trial = enum(u8) {
    as_it_is,
    quarter_of_pixels,
    hidden_faces_too,
    draws_in_four_parts,
    shadows_every_frame,
    no_shadows,
    no_bloom,
    no_land,
    /// The first one once more: a phone that gets hot slows down.
    as_it_is_again,

    fn label(self: Trial) []const u8 {
        return switch (self) {
            .as_it_is => "as it is",
            .quarter_of_pixels => "1/4 of the pixels",
            .hidden_faces_too => "hidden faces too",
            .draws_in_four_parts => "draws in 4 parts",
            .shadows_every_frame => "shadows every frame",
            .no_shadows => "no shadows",
            .no_bloom => "no bloom",
            .no_land => "no land",
            .as_it_is_again => "as it is, again",
        };
    }

    fn changes(self: Trial) Changes {
        return switch (self) {
            .as_it_is, .as_it_is_again => .{},
            .quarter_of_pixels => .{ .resolution = 0.5 },
            .hidden_faces_too => .{ .draws_hidden_faces = true },
            .draws_in_four_parts => .{ .parts_a_draw = 4 },
            .shadows_every_frame => .{ .draws_shadows_every_frame = true },
            .no_shadows => .{ .has_shadows = false },
            .no_bloom => .{ .has_bloom = false },
            .no_land => .{ .has_land = false },
        };
    }
};

const trials: []const Trial = std.enums.values(Trial);
pub const trial_count: usize = trials.len;

/// A trial runs so long before it counts: the picture gets its new size, and the GPU finishes what was drawn before.
const settling_s: f32 = 0.8;
/// Then it counts for so long.
const counting_s: f32 = 2.5;

/// The longest text that says what the table was measured on, and the longest table with it.
pub const most_device_text: usize = 240;
pub const most_text: usize = 1000;

/// What one frame took, in milliseconds, and what it drew.
pub const Frame = struct {
    /// From its start to the start of the next.
    whole_ms: f32 = 0.0,
    /// What the GPU worked in a frame shortly before, or 0 where nobody says (`wgpu.gpuMs`).
    gpu_ms: f32 = 0.0,
    /// What the game's own thread worked in that time, ...
    cpu_ms: f32 = 0.0,
    /// ... and how much of it on drawing the world and on the menus and signs. The rest is the simulation.
    drawing_ms: f32 = 0.0,
    menus_ms: f32 = 0.0,
    /// Of the land.
    faces: u64 = 0,
    draw_count: u32 = 0,
};

/// The frames of one trial.
const Row = struct {
    frame_count: u32 = 0,
    /// The sums of their times, and what the last of them drew.
    sum: Frame = .{},
    longest_ms: f32 = 0.0,

    fn add(self: *Row, frame: Frame) void {
        self.frame_count += 1;
        self.sum = .{
            .whole_ms = self.sum.whole_ms + frame.whole_ms,
            .gpu_ms = self.sum.gpu_ms + frame.gpu_ms,
            .cpu_ms = self.sum.cpu_ms + frame.cpu_ms,
            .drawing_ms = self.sum.drawing_ms + frame.drawing_ms,
            .menus_ms = self.sum.menus_ms + frame.menus_ms,
            .faces = frame.faces,
            .draw_count = frame.draw_count,
        };
        self.longest_ms = @max(self.longest_ms, frame.whole_ms);
    }

    /// The mean of a sum over the frames.
    fn mean(self: Row, sum_ms: f32) f32 {
        return sum_ms / _f32(@max(self.frame_count, 1));
    }
};

pub const FrameCosts = struct {
    rows: [trial_count]Row = @splat(.{}),
    /// The trial that runs, while one does.
    running: ?usize = null,
    /// How long it has been running.
    trial_s: f32 = 0.0,
    device_buf: [most_device_text]u8 = @splat(0),
    device_len: usize = 0,

    /// `device` says what it is measured on: the GPU and the size of the picture.
    pub fn begin(self: *FrameCosts, device: []const u8) void {
        self.* = .{ .running = 0, .device_len = @min(device.len, most_device_text) };
        @memcpy(self.device_buf[0..self.device_len], device[0..self.device_len]);
    }

    /// Ends it before there is a table.
    pub fn stop(self: *FrameCosts) void {
        self.running = null;
    }

    /// What is being changed now, in words.
    pub fn label(self: *const FrameCosts) []const u8 {
        const index: usize = self.running orelse return "";
        return trials[index].label();
    }

    /// How the next frame is to be drawn.
    pub fn changes(self: *const FrameCosts) Changes {
        const index: usize = self.running orelse return .{};
        return trials[index].changes();
    }

    /// Takes note of the last frame, once a frame, before `changes()` is asked for the next one. After the last trial
    /// nothing is `running`, and the table is complete.
    pub fn step(self: *FrameCosts, frame: Frame) void {
        const index: usize = self.running orelse return;
        self.trial_s += frame.whole_ms / 1000.0;
        if (self.trial_s < settling_s) {
            return;
        }
        self.rows[index].add(frame);
        if (self.trial_s >= settling_s + counting_s) {
            self.trial_s = 0.0;
            self.running = if (index + 1 < trial_count) index + 1 else null;
        }
    }

    fn write(self: *const FrameCosts, out: *Writer) Writer.Error!void {
        try out.print("{s}\nms a frame, gpu, cpu, faces, draw calls:\n", .{self.device_buf[0..self.device_len]});
        for (trials, self.rows) |trial, row| {
            try out.print("{s}: {d:.1}, {d:.1}, {d:.1}, {d}k, {d}\n", .{
                trial.label(),
                row.mean(row.sum.whole_ms),
                row.mean(row.sum.gpu_ms),
                row.mean(row.sum.cpu_ms),
                row.sum.faces / 1000,
                row.sum.draw_count,
            });
        }
        const first: Row = self.rows[0];
        const drawing_ms: f32 = first.mean(first.sum.drawing_ms);
        const menus_ms: f32 = first.mean(first.sum.menus_ms);
        try out.print("cpu, as it is: {d:.1} simulation, {d:.1} drawing, {d:.1} menus\n", .{
            first.mean(first.sum.cpu_ms) - drawing_ms - menus_ms,
            drawing_ms,
            menus_ms,
        });
        try out.print("longest frame, as it is: {d:.0} ms", .{first.longest_ms});
    }

    /// The table as text in `room`, which is `most_text` long: what it was measured on, a line for each trial, and what
    /// the game's own thread did.
    pub fn text(self: *const FrameCosts, room: []u8) []const u8 {
        var writer: Writer = .fixed(room);
        self.write(&writer) catch return "The table is too long for its room.";
        return writer.buffered();
    }
};

/// A device that needs 4 ms for a frame, and 10 ms more for the pixels of a whole picture.
fn frameOnTestDevice(changes: Changes) Frame {
    return .{
        .whole_ms = 4.0 + 10.0 * changes.resolution * changes.resolution,
        .gpu_ms = 10.0 * changes.resolution * changes.resolution,
        .cpu_ms = 3.0,
        .drawing_ms = 1.5,
        .menus_ms = 0.5,
        .faces = if (changes.draws_hidden_faces) 200_000 else 100_000,
        .draw_count = 100 * changes.parts_a_draw,
    };
}

test "each trial gets its own frames, and the first ones after a change do not count" {
    const unchanged: Changes = .{};
    var costs: FrameCosts = .{};
    costs.step(frameOnTestDevice(unchanged));
    try expectEqual(unchanged, costs.changes());
    try expectEqual(0, costs.rows[0].frame_count);

    costs.begin("a test device");
    // The menu closes, which takes a while.
    var last: Frame = .{ .whole_ms = 250.0 };
    var passed_s: f32 = 0.0;
    while (costs.running != null) {
        costs.step(last);
        last = frameOnTestDevice(costs.changes());
        passed_s += last.whole_ms / 1000.0;
        try expect(passed_s < 40.0);
    }
    try expect(passed_s > 25.0);
    try expectEqual(unchanged, costs.changes());

    for (trials, costs.rows) |trial, row| {
        const expected: Frame = frameOnTestDevice(trial.changes());
        try expect(row.frame_count > 100);
        try expectApproxEqAbs(expected.whole_ms, row.mean(row.sum.whole_ms), 0.01);
        try expectApproxEqAbs(expected.whole_ms, row.longest_ms, 0.01);
        try expectApproxEqAbs(expected.gpu_ms, row.mean(row.sum.gpu_ms), 0.01);
        try expectApproxEqAbs(expected.cpu_ms, row.mean(row.sum.cpu_ms), 0.01);
        try expectEqual(expected.faces, row.sum.faces);
        try expectEqual(expected.draw_count, row.sum.draw_count);
    }
    // By hand: 4 ms and a quarter of 10.
    try expectApproxEqAbs(6.5, costs.rows[@backingInt(Trial.quarter_of_pixels)].longest_ms, 0.01);
    try expectApproxEqAbs(14.0, costs.rows[@backingInt(Trial.as_it_is_again)].longest_ms, 0.01);
}

test "a slow device with a long name gets its whole table" {
    var costs: FrameCosts = .{};
    const long_name: [300]u8 = @splat('g');
    costs.begin(&long_name);
    while (costs.running != null) {
        costs.step(.{
            .whole_ms = 250.0,
            .gpu_ms = 48.5,
            .cpu_ms = 199.9,
            .drawing_ms = 99.9,
            .menus_ms = 20.0,
            .faces = 1_999_999,
            .draw_count = 3999,
        });
    }
    var room: [most_text]u8 = undefined;
    const table: []const u8 = costs.text(&room);
    for (trials) |trial| {
        try expect(containsAtLeast(u8, table, 1, trial.label()));
    }
    try expect(containsAtLeast(u8, table, trial_count, ": 250.0, 48.5, 199.9, 1999k, 3999\n"));
    try expect(containsAtLeast(u8, table, 1, ": 80.0 simulation, 99.9 drawing, 20.0 menus\n"));
    try expect(containsAtLeast(u8, table, 1, "longest frame, as it is: 250 ms"));
}
