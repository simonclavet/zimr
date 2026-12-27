//! lint:alias profiler_ui
//! profiler_ui.zig - the profiler's window: one frame as a flamegraph, the last seconds as a strip of frames, and a
//! table of what every named place costs.
//!
//! A program keeps a `ProfilerView` in its state, and draws it among its other windows:
//!
//!     profiler: z.ProfilerView = .{},     // in the state
//!
//!     s.profiler.button(u);               // inside a window of the program's: opens the profiler's, and closes it
//!     s.profiler.window(u, .{});          // beside it: nothing while it is closed
//!
//! THE FLAMEGRAPH has one time axis for everyone, so what stands above and below one another happened at the same time:
//!
//!     0         2         4         6         8 ms
//!     main thread 5.2 ms
//!     [simulate   ][draw the world       ]
//!     [move ][hit ][shadow][land ][glow  ]           under a bar: what was done inside it
//!     GPU 5.6 ms in 3 passes
//!                    [shadow][land           ][glow]   a pass has the name and the colour of the zone that began it
//!     workers
//!     [build a chunk               ]                 a row for each worker
//!        [build a chunk                       ]
//!
//! WHICH FRAME is `Shown`'s question. An average frame would be no picture: it has no order. So it is one real frame:
//! the worst of the last two seconds, for that is the hitch one looks for; a typical one, to see where the time goes
//! when nothing is wrong; or the one whose bar was clicked in the strip. That click also holds the picture, since the
//! profiler remembers a frame for a few seconds only.
//!
//! A CLOSER LOOK (`Look`): the wheel makes the moment under the mouse larger, and a drag moves along the frame. Where
//! the card takes thirty milliseconds and the main thread three, that thread's rows are only then to be read.
//!
//! THE MOUSE may be busy with something else - a game turns its camera with it. The window then lets it through and
//! says how to get it back, in the place of its buttons (`Options.hands_off`).
//!
//! What a zone, a pass and a job are, and who records them, is profiler.zig's: this file reads it and draws.

const profiler = @import("profiler");
const std = @import("std");
const bufPrint = std.fmt.bufPrint;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const GlyphInfo = @import("types.zig").GlyphInfo;
const ui = @import("ui.zig");
const zm = @import("zm");
const _f64 = zm._f64;
const _f32 = zm._f32;
const _i32 = zm._i32;
const assertUnreachable = zm.assertUnreachable;
const clamp = zm.clamp;
const inf = zm.inf;
const pow = zm.pow;

const Ui = ui.Ui;
const Rectangle = ui.Rectangle;
const DrawList = ui.DrawList;
const DrawListHandle = ui.DrawListHandle;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const Frame = profiler.Frame;
const SourceLoc = profiler.SourceLoc;
const Span = profiler.Span;
const SpanIter = profiler.SpanIter;
const SrcStat = profiler.SrcStat;
const WindowMeans = profiler.WindowMeans;
const ZoneEvent = profiler.ZoneEvent;
const ZoneIter = profiler.ZoneIter;

const main_color: Color = .{ .r = 91, .g = 155, .b = 213, .a = 255 };
const gpu_color: Color = .{ .r = 237, .g = 125, .b = 49, .a = 255 };
const waiting_color: Color = .{ .r = 78, .g = 84, .b = 97, .a = 255 };
const backdrop_color: Color = .{ .r = 14, .g = 16, .b = 22, .a = 215 };
/// In the strip: from the frame's start to the next one's, whoever worked in it.
const whole_frame_color: Color = .{ .r = 46, .g = 51, .b = 62, .a = 255 };
const guide_color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 34 };
/// What the reader has chosen: the frame that is shown, and the place that is marked.
const chosen_color: Color = .{ .r = 255, .g = 235, .b = 120, .a = 255 };
const label_color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 235 };
const quiet_color: Color = .{ .r = 186, .g = 193, .b = 206, .a = 255 };

const name_palette = [_]Color{
    .{ .r = 74, .g = 134, .b = 190, .a = 255 },
    .{ .r = 92, .g = 146, .b = 60, .a = 255 },
    .{ .r = 199, .g = 101, .b = 38, .a = 255 },
    .{ .r = 150, .g = 92, .b = 175, .a = 255 },
    .{ .r = 52, .g = 146, .b = 149, .a = 255 },
    .{ .r = 196, .g = 76, .b = 108, .a = 255 },
    .{ .r = 129, .g = 146, .b = 50, .a = 255 },
    .{ .r = 92, .g = 110, .b = 196, .a = 255 },
    .{ .r = 178, .g = 130, .b = 40, .a = 255 },
    .{ .r = 84, .g = 140, .b = 98, .a = 255 },
    .{ .r = 172, .g = 80, .b = 80, .a = 255 },
    .{ .r = 104, .g = 122, .b = 150, .a = 255 },
    .{ .r = 48, .g = 136, .b = 188, .a = 255 },
    .{ .r = 176, .g = 100, .b = 172, .a = 255 },
};

/// A name's colour: the same for its zones, its passes and its jobs.
fn colorOfName(src: u32) Color {
    return name_palette[src % name_palette.len];
}

/// The colour a zone asked for (`profiler.Zone.setColor`), 0xRRGGBB.
fn colorOfWord(word: u32) Color {
    return .{ .r = @truncate(word >> 16), .g = @truncate(word >> 8), .b = @truncate(word), .a = 255 };
}

/// The shortest round length - 1, 2 or 5 and zeros - that is at least `least`, in milliseconds.
fn roundStep(least: f64) f64 {
    var decade: f64 = 0.001;
    while (decade < 1.0e6) : (decade *= 10) {
        for ([_]f64{ 1, 2, 5 }) |digit| {
            if (digit * decade >= least) {
                return digit * decade;
            }
        }
    }
    return decade;
}

/// How many of `text`'s letters fit into `room` pixels.
fn lettersThatFit(u: Ui, text: []const u8, room: f32) usize {
    const whole: f32 = u.calcTextSize(text)[0];
    if (whole <= room) {
        return text.len;
    }
    const share: f32 = @max(0, room) / whole;
    const about: usize = @trunc(_f32(text.len) * share);
    var count: usize = @min(text.len, about + 2); // two more than their share: narrow ones may fit
    while (count > 0 and u.calcTextSize(text[0..count])[0] > room) {
        count -= 1;
    }
    return count;
}

/// Writes `text` in the window's own font, its letters as far apart as `calcTextSize` measured them. (`addText` takes
/// the default font and a pixel more between two letters: a name that was to fit its bar would run into the next one.)
fn write(
    u: Ui,
    into: DrawListHandle,
    text: []const u8,
    at: Vec2,
    size: f32,
    color: Color,
) void {
    const style: *const ui.Style = u.style();
    into.text(at, text, .{ .size = size, .color = color, .font = style.font, .spacing = style.font_spacing });
}

/// The part of a frame that the flamegraph shows. `whole_ms` is always the length of all there is to show of it.
const Look = struct {
    /// How many times as large as the whole frame it is drawn, and where it begins, after the frame's start.
    zoom: f64 = 1,
    from_ms: f64 = 0,

    /// The shortest time the picture's width may stand for.
    const shortest_ms: f64 = 0.02;
    /// What one tick of the wheel does.
    const per_tick: f64 = 1.25;

    /// Closer by `ticks` of the wheel, or farther when they are negative. The moment `share` of the way across the
    /// picture stays where it is.
    fn closer(self: Look, whole_ms: f64, share: f64, ticks: f64) Look {
        const most_zoom: f64 = @max(1, whole_ms / shortest_ms);
        const zoom: f64 = clamp(self.zoom * pow(per_tick, ticks), 1, most_zoom);
        const moment: f64 = self.from_ms + share * whole_ms / self.zoom;
        return self.at(whole_ms, zoom, moment - share * whole_ms / zoom);
    }

    /// The same, drawn `zoom` times as large, from `from_ms` on: or as near to that as the frame goes.
    fn at(_: Look, whole_ms: f64, zoom: f64, from_ms: f64) Look {
        return .{ .zoom = zoom, .from_ms = clamp(from_ms, 0, whole_ms - whole_ms / zoom) };
    }
};

/// One flamegraph being drawn: where a moment is, and what the mouse is on.
const Picture = struct {
    u: Ui,
    draws: DrawListHandle,
    /// All that is written, to be drawn after `draws`. The graphics card gets one call for the bars and one for their
    /// names: bar, name, bar, name would be two for each, for letters are drawn with another texture than bars.
    writing: DrawListHandle,
    left: f32,
    width: f32,
    from: f64, // the moment at `left`, in milliseconds
    to: f64, // and the one at `left + width`
    row_height: f32,
    mouse: ?Vec2, // null while it is elsewhere

    /// Bars narrower than this, in pixels, share one with their neighbours.
    const sliver: f32 = 1.5;

    fn xOf(self: *const Picture, moment: f64) f32 {
        const share: f64 = (moment - self.from) / (self.to - self.from);
        return self.left + _f32(clamp(share, 0, 1)) * self.width;
    }

    const Bar = struct {
        t0: f64,
        t1: f64,
        name: []const u8,
        color: Color,
        is_marked: bool = false,
    };

    /// Draws one bar in the row whose top is at `top`, with its name and time where there is room, and says whether the
    /// mouse is on it. `painted_to` is the row's own, from bar to bar: how far it is painted. A thousand calls in a row
    /// that are each too short to see fill it as one block, with one rectangle for a pixel and not one for a call.
    fn bar(self: *const Picture, top: f32, painted_to: *f32, shown: Bar) bool {
        if (shown.t1 < self.from or shown.t0 > self.to) {
            return false; // beside the part one looks at
        }
        const x0: f32 = self.xOf(shown.t0);
        const x1: f32 = self.xOf(shown.t1);
        var has_mouse: bool = false;
        if (self.mouse) |mouse| {
            const is_in_the_row: bool = mouse[1] >= top and mouse[1] < top + self.row_height;
            has_mouse = is_in_the_row and mouse[0] >= x0 and mouse[0] < @max(x1, x0 + sliver);
        }
        const height: f32 = self.row_height - 1;
        if (x1 - x0 < sliver) {
            const pixel: f32 = @floor(x0);
            if (pixel >= painted_to.*) {
                const place: Rectangle = .{ .x = pixel, .y = top, .width = 1, .height = height };
                self.draws.addRectFilled(place, if (shown.is_marked) chosen_color else shown.color);
                painted_to.* = pixel + 1;
            }
            return has_mouse;
        }
        // A gap of one pixel between neighbours.
        const place: Rectangle = .{ .x = x0, .y = top, .width = x1 - x0 - 1, .height = height };
        self.draws.addRectFilled(place, shown.color);
        if (has_mouse or shown.is_marked) {
            self.draws.addRectOutline(place, if (shown.is_marked) chosen_color else label_color);
        }
        painted_to.* = x1;
        self.label(place, shown);
        return has_mouse;
    }

    /// The bar's name and time, or as much of the name as fits.
    fn label(self: *const Picture, place: Rectangle, shown: Bar) void {
        const font_size: f32 = self.u.style().font_size;
        const margin: f32 = font_size * 0.25;
        const room: f32 = place.width - 2 * margin;
        if (room < font_size) {
            return;
        }
        const at: Vec2 = .{ place.x + margin, place.y + (place.height - font_size) / 2 };
        const name: []const u8 = shown.name;
        var buffer: [96]u8 = undefined;
        const whole: []const u8 = bufPrint(&buffer, "{s} {d:.2} ms", .{ name, shown.t1 - shown.t0 }) catch name;
        const has_room_for_all: bool = lettersThatFit(self.u, whole, room) == whole.len;
        const text: []const u8 = if (has_room_for_all) whole else name[0..lettersThatFit(self.u, name, room)];
        const faded: Color = .{ .r = 255, .g = 255, .b = 255, .a = @min(label_color.a, shown.color.a) };
        write(self.u, self.writing, text, at, font_size, faded);
    }
};

/// The profiler's window, and what its reader has chosen to see. The program owns it, as it owns its other windows'
/// state.
pub const ProfilerView = struct {
    /// Whether the window is there: `show` opens and closes it.
    is_open: bool = false,
    shown: Shown = .worst,
    page: Page = .flamegraph,
    /// The name that was clicked, marked wherever it stands; 0 for none.
    marked: u32 = 0,
    /// The part of the frame that is shown, and the mouse button's hold on it.
    look: Look = .{},
    grab: ?Grab = null,
    /// Where the window was drawn last, for a program that asks whether a click was meant for it. Empty while it is
    /// closed.
    place: Rectangle = nowhere,

    /// The frame `Shown.typical` stands for: looked for again only every now and then, for a picture that is another
    /// one in every frame cannot be read.
    typical_index: u64 = 0,
    typical_since_ms: f64 = 0,
    /// The workers seen so far: their rows stay, so that the picture does not jump as jobs come and go.
    workers_seen: u16 = 0,
    /// The table's rows, the costliest first; made again every now and then as well.
    stats: [most_stats]SrcStat = undefined,
    stat_count: usize = 0,
    stats_since_ms: f64 = 0,

    pub const Shown = union(enum) {
        /// The frame of the last two seconds that cost the most.
        worst,
        /// The one in the middle: half of the others cost more, and half less.
        typical,
        /// The one with this number (`profiler.Frame.index`), clicked in the strip.
        picked: u64,
    };

    pub const Page = enum { flamegraph, table };

    /// What the mouse is on.
    const Pointed = union(enum) { nothing, zone: ZoneEvent, span: Span };

    /// The button went down on the picture at `mouse_x`, which began at `from_ms` then. A click that moves is a drag.
    const Grab = struct { mouse_x: f32, from_ms: f64, is_a_drag: bool = false };

    pub const Options = struct {
        /// Where the window opens, and how large it is then.
        place: Vec2 = .{ 8, 8 },
        size: Vec2 = .{ 720, 420 },
        /// Set while the mouse is not the window's: it goes through the window, which shows this line instead of its
        /// buttons.
        hands_off: ?[]const u8 = null,
    };

    const nowhere: Rectangle = .{ .x = 0, .y = 0, .width = 0, .height = 0 };
    const most_stats: usize = 48;
    const most_rows: usize = 40;
    /// How long a choice that the profiler makes by itself stands.
    const look_again_ms: f64 = 1000;

    /// Opens the window, or closes it. From then on the profiler records only while the window is open, so that a
    /// program pays for it only then.
    pub fn show(self: *ProfilerView, on: bool) void {
        self.is_open = on;
        self.shown = .worst;
        self.look = .{};
        self.typical_index = 0;
        self.stat_count = 0;
        profiler.disarmAutoFreeze();
        profiler.unfreeze();
        profiler.setRecording(on);
    }

    /// Holds the picture, for a closer look, or lets it go on. A program whose mouse is busy holds it when the mouse
    /// comes free.
    pub fn hold(self: *ProfilerView, on: bool) void {
        if (on) {
            profiler.freeze();
            return;
        }
        profiler.unfreeze();
        self.look = .{};
        if (self.shown == .picked) {
            self.shown = .worst; // what was picked is soon forgotten
        }
    }

    /// A button for one of the program's own windows, which opens the profiler's and closes it.
    pub fn button(self: *ProfilerView, u: Ui) void {
        if (!profiler.enabled) {
            return;
        }
        if (u.button(if (self.is_open) "Close the profiler" else "Profiler", .{})) {
            self.show(!self.is_open);
        }
    }

    /// The window, while it is open.
    pub fn window(self: *ProfilerView, u: Ui, options: Options) void {
        self.place = nowhere;
        if (!profiler.enabled or !self.is_open) {
            return;
        }
        if (u.window("Profiler", .{
            .initial_pos = options.place,
            .initial_size = options.size,
            .flags = .{ .no_inputs = options.hands_off != null },
        })) |w| {
            defer w.close();
            const corner: Vec2 = u.getWindowPos();
            const size: Vec2 = u.getWindowSize();
            self.place = .{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] };
            self.contents(u, options.hands_off);
        }
    }

    /// What is in the window, for a program that has one of its own to put it in. `hands_off` as in `Options`.
    pub fn contents(self: *ProfilerView, u: Ui, hands_off: ?[]const u8) void {
        if (!profiler.enabled) {
            return;
        }
        // It names itself in its own picture: what it costs to look.
        const zone: profiler.Zone = profiler.zoneNamed(@src(), "the profiler's window");
        defer zone.end();

        const frame: Frame = self.shownFrame() orelse {
            u.text("no frame has been recorded yet", .{});
            return;
        };
        averages(u);
        self.strip(u, frame);
        if (hands_off) |hint| {
            u.textDisabled("{s}", .{hint});
        } else {
            self.buttons(u);
        }
        switch (self.page) {
            .flamegraph => self.flamegraph(u, frame),
            .table => self.table(u),
        }
    }

    fn shownFrame(self: *ProfilerView) ?Frame {
        const newest: Frame = profiler.frameAt(0) orelse return null;
        switch (self.shown) {
            .worst => return profiler.worstFrame(),
            .typical => {
                const stands: bool = @abs(newest.t1 - self.typical_since_ms) < look_again_ms;
                if (stands) {
                    if (profiler.frameWithIndex(self.typical_index)) |frame| {
                        return frame;
                    }
                }
                const frame: Frame = profiler.typicalFrame() orelse return null;
                self.typical_index = frame.index;
                self.typical_since_ms = newest.t1;
                return frame;
            },
            .picked => |index| return profiler.frameWithIndex(index) orelse profiler.worstFrame(),
        }
    }

    /// The mean frame of the last two seconds, in the colours of the strip under it.
    fn averages(u: Ui) void {
        const means: WindowMeans = profiler.windowMeans();
        u.textColored(main_color, "main thread {d:.1} ms", .{means.work_ms});
        u.sameLine(.{});
        if (means.gpu_ms > 0) {
            u.textColored(gpu_color, "GPU {d:.1} ms", .{means.gpu_ms});
        } else {
            u.textDisabled("GPU not timed", .{});
        }
        u.sameLine(.{});
        const per_second: f64 = 1000.0 / @max(means.frame_ms, 0.001);
        u.textDisabled("of {d:.1} ms a frame, {d:.0} a second", .{ means.frame_ms, per_second });
    }

    /// THE LAST FRAMES, the newest at the right. Behind: how long each was, from its start to the next one's. Before
    /// it: what the main thread and the graphics card worked in that time, the shorter bar in front of the longer one.
    fn strip(self: *ProfilerView, u: Ui, shown: Frame) void {
        const most_bars: usize = 180;
        const font_size: f32 = u.style().font_size;
        const corner: Vec2 = u.getCursorScreenPos();
        const size: Vec2 = .{ @max(u.getContentRegionAvail()[0], 1), @round(font_size * 3.4) };
        const is_clicked: bool = u.invisibleButton("frames", size);
        const has_mouse: bool = u.isItemHovered(.{});
        const draws: DrawListHandle = u.getWindowDrawList();
        draws.addRectFilled(.{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] }, backdrop_color);

        // The highest bar fills the strip, but one frame that took a second must not flatten all others: the scale
        // stops at three times the mean, and bars that go past it are cut.
        const means: WindowMeans = profiler.windowMeans();
        const at_60_a_second: f64 = 1000.0 / 60.0;
        const bars: usize = @min(profiler.frameCount(), most_bars);
        var highest: f64 = at_60_a_second * 1.25;
        for (0..bars) |back| {
            const frame: Frame = profiler.frameAt(back) orelse break;
            highest = @max(highest, @max(frame.dur, frame.cost()));
        }
        const most_scale: f64 = @max(at_60_a_second * 2.1, 3 * means.frame_ms);
        const full_scale: f64 = @min(highest, most_scale);

        const step: f32 = size[0] / _f32(most_bars);
        const bottom: f32 = corner[1] + size[1];
        for (0..bars) |back| {
            const frame: Frame = profiler.frameAt(back) orelse break;
            const x: f32 = corner[0] + size[0] - _f32(back + 1) * step;
            const Column = struct { ms: f64, color: Color };
            const main: Column = .{ .ms = frame.work_ms, .color = main_color };
            const card: Column = .{ .ms = frame.gpu_ms, .color = gpu_color };
            const card_is_longer: bool = card.ms > main.ms;
            const columns = [_]Column{
                .{ .ms = frame.dur, .color = whole_frame_color },
                if (card_is_longer) card else main,
                if (card_is_longer) main else card,
            };
            for (columns) |column| {
                const height: f32 = @min(_f32(column.ms / full_scale), 1.0) * size[1];
                draws.addRectFilled(
                    .{ .x = x, .y = bottom - height, .width = @max(step - 1, 1), .height = height },
                    column.color,
                );
            }
            const mouse_x: f32 = u.getMousePos()[0];
            const is_under_mouse: bool = has_mouse and mouse_x >= x and mouse_x < x + step;
            if (frame.index == shown.index or is_under_mouse) {
                const width: f32 = @max(step + 1, 3);
                const column: Rectangle = .{ .x = x - 1, .y = corner[1], .width = width, .height = size[1] };
                draws.addRectOutline(column, if (frame.index == shown.index) chosen_color else label_color);
            }
            if (is_under_mouse) {
                u.beginTooltip();
                u.text("frame {d}, {d:.1} ms from its start to the next one's", .{ frame.index, frame.dur });
                u.textColored(main_color, "main thread {d:.2} ms", .{frame.work_ms});
                u.textColored(gpu_color, "GPU {d:.2} ms", .{frame.gpu_ms});
                u.textDisabled("click to hold it", .{});
                u.endTooltip();
                if (is_clicked) {
                    self.shown = .{ .picked = frame.index };
                    profiler.freeze();
                }
            }
        }

        // What the heights mean: a frame at 30, 60 and 120 a second, as far as there is room between them.
        var last_y: f32 = corner[1] - font_size * 0.5;
        for ([_]f64{ 30, 60, 120 }) |rate| {
            const y: f32 = bottom - _f32(1000.0 / rate / full_scale) * size[1];
            const is_apart: bool = y - last_y > font_size and bottom - y > font_size * 0.6;
            if (is_apart) {
                last_y = y;
                draws.addLine(.{ corner[0], y }, .{ corner[0] + size[0], y }, guide_color, 1);
                var buffer: [32]u8 = undefined;
                const text: []const u8 = bufPrint(&buffer, "{d:.0}/s", .{rate}) catch "";
                write(u, draws, text, .{ corner[0] + 3, y - font_size * 0.4 }, font_size * 0.8, quiet_color);
            }
        }
    }

    /// Which frame is shown, whether the picture is held, and which page.
    fn buttons(self: *ProfilerView, u: Ui) void {
        const is_held: bool = profiler.isFrozen();
        if (u.button(if (is_held) "Go on" else "Hold", .{})) {
            self.hold(!is_held);
        }
        u.sameLine(.{});
        var choice: i32 = switch (self.shown) {
            .worst => 0,
            .typical => 1,
            .picked => 2,
        };
        if (u.radioButton("Worst", &choice, 0)) {
            self.shown = .worst;
        }
        u.sameLine(.{});
        if (u.radioButton("Typical", &choice, 1)) {
            self.shown = .typical;
            self.typical_index = 0;
        }
        u.sameLine(.{});
        if (u.button(if (self.page == .table) "Flamegraph" else "Table", .{})) {
            self.page = if (self.page == .table) .flamegraph else .table;
            self.stat_count = 0;
        }
        if (self.page == .flamegraph) {
            u.sameLine(.{});
            u.beginDisabled(self.look.zoom <= 1);
            if (u.button("Whole frame", .{})) {
                self.look = .{};
            }
            u.endDisabled();
            u.setItemTooltip("the wheel looks closer, a drag moves along", .{});
        }
        const has_room: bool = u.getContentRegionAvail()[0] > u.style().font_size * 38;
        if (!has_room) {
            return;
        }
        u.sameLine(.{});
        // The next frame that takes more than twice the usual time, and at least 4 ms, holds the picture by itself.
        var stops_at_a_hitch: bool = profiler.isAutoArmed();
        if (u.checkbox("Hold at a hitch", &stops_at_a_hitch)) {
            if (stops_at_a_hitch) {
                profiler.armAutoFreeze(2.0, 4.0);
            } else {
                profiler.disarmAutoFreeze();
            }
        }
    }

    /// ONE FRAME, everyone's rows under one ruler (this file's head).
    fn flamegraph(self: *ProfilerView, u: Ui, frame: Frame) void {
        const font_size: f32 = u.style().font_size;

        // ---- how long the picture is, and how many rows it needs ----
        // It ends with the frame's last work, not at the next frame's start: the pause between would take most of it.
        var to: f64 = frame.t0;
        var main_rows: usize = 1;
        var bars_at_depth: [3]u32 = @splat(0);
        var zones: ZoneIter = profiler.frameZones(frame);
        while (zones.next()) |event| {
            to = @max(to, event.t1);
            main_rows = @max(main_rows, @as(usize, event.depth) + 1);
            bars_at_depth[@min(event.depth, 2)] += 1;
        }
        // The engine wraps every frame in "frame" and "update". A single bar over all that is below says no more than
        // the caption: the picture begins with the first row that is divided.
        const first_row: usize = if (bars_at_depth[0] != 1 or main_rows < 2)
            0
        else if (bars_at_depth[1] != 1 or main_rows < 3)
            1
        else
            2;
        const end_of_time: f64 = inf(f64);
        var gpu_rows: usize = 0;
        var pass_count: u32 = 0;
        var spans: SpanIter = profiler.spansFrom(frame, end_of_time);
        while (spans.next()) |span| {
            const is_a_job: bool = span.lane != profiler.gpu_lane;
            const is_its_own_pass: bool = !is_a_job and span.frame == frame.index;
            if (is_a_job) {
                self.workers_seen = @max(self.workers_seen, span.lane);
            } else if (is_its_own_pass) {
                to = @max(to, span.t1);
                gpu_rows = @max(gpu_rows, @as(usize, span.depth) + 1);
                pass_count += @intFromBool(span.depth == 0);
            }
        }
        main_rows = @min(main_rows - first_row, most_rows);
        gpu_rows = @min(gpu_rows, 2);
        const worker_rows: usize = @min(self.workers_seen, most_rows);
        if (to <= frame.t0) {
            u.text("nothing was recorded in this frame", .{});
            return;
        }

        // ---- where everything goes ----
        const row_height: f32 = @round(font_size * 1.35);
        const caption_height: f32 = @round(font_size * 1.35);
        const ruler_height: f32 = @round(font_size * 1.2);
        const corner: Vec2 = u.getCursorScreenPos();
        const main_top: f32 = corner[1] + ruler_height + caption_height;
        const gpu_top: f32 = main_top + _f32(main_rows) * row_height + caption_height;
        const after_gpu: f32 = if (gpu_rows > 0) gpu_top + _f32(gpu_rows) * row_height else gpu_top - caption_height;
        const workers_top: f32 = after_gpu + caption_height;
        const bottom: f32 = if (worker_rows > 0) workers_top + _f32(worker_rows) * row_height else after_gpu;
        const size: Vec2 = .{ @max(u.getContentRegionAvail()[0], 1), bottom - corner[1] + 2 };
        const is_released: bool = u.invisibleButton("flamegraph", size);
        const has_dragged: bool = self.lookAround(u, corner[0], size[0], to - frame.t0);
        const from: f64 = frame.t0 + self.look.from_ms;
        to = from + (to - frame.t0) / self.look.zoom;
        const draws: DrawListHandle = u.getWindowDrawList();
        var written: DrawList = .{};
        const writing: DrawListHandle = .{ .list = &written, .gpa = draws.gpa };
        const picture: Picture = .{
            .u = u,
            .draws = draws,
            .writing = writing,
            .left = corner[0],
            .width = size[0],
            .from = from,
            .to = to,
            .row_height = row_height,
            .mouse = if (u.isItemHovered(.{})) u.getMousePos() else null,
        };
        draws.addRectFilled(.{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] }, backdrop_color);

        // ---- the ruler ----
        const step: f64 = roundStep((to - from) * font_size * 5 / size[0]);
        const decimals: usize = if (step >= 1) 0 else if (step >= 0.1) 1 else if (step >= 0.01) 2 else 3;
        var mark: u32 = @trunc(@ceil(self.look.from_ms / step));
        while (_f64(mark) * step < to - frame.t0) : (mark += 1) {
            const moment: f64 = _f64(mark) * step;
            const x: f32 = picture.xOf(frame.t0 + moment);
            draws.addLine(.{ x, corner[1] }, .{ x, bottom }, guide_color, 1);
            var buffer: [32]u8 = undefined;
            const text: []const u8 = bufPrint(&buffer, "{d:.[1]} ms", .{ moment, decimals }) catch "";
            const has_room: bool = x + u.calcTextSize(text)[0] < corner[0] + size[0];
            if (has_room) {
                write(u, writing, text, .{ x + 3, corner[1] + 1 }, font_size, quiet_color);
            }
        }

        // ---- the main thread ----
        var pointed: Pointed = .nothing;
        var caption: [128]u8 = undefined;
        const has_waited: bool = frame.wait_ms >= 0.05;
        const main_caption: []const u8 = if (has_waited)
            bufPrint(&caption, "main thread {d:.2} ms, and waited {d:.2}", .{ frame.work_ms, frame.wait_ms }) catch ""
        else
            bufPrint(&caption, "main thread {d:.2} ms", .{frame.work_ms}) catch "";
        write(u, writing, main_caption, .{ corner[0] + 2, main_top - font_size - 1 }, font_size, main_color);
        var painted_to: [most_rows]f32 = @splat(corner[0]);
        zones = profiler.frameZones(frame);
        while (zones.next()) |event| {
            if (event.depth < first_row) {
                continue;
            }
            const row: usize = @min(event.depth - first_row, most_rows - 1);
            const plain: Color = if (event.color != 0) colorOfWord(event.color) else colorOfName(event.src);
            const is_under_mouse: bool = picture.bar(main_top + _f32(row) * row_height, &painted_to[row], .{
                .t0 = event.t0,
                .t1 = event.t1,
                .name = profiler.srcOf(event.src).name,
                .color = if (event.waits) waiting_color else plain,
                .is_marked = self.marked != 0 and event.src == self.marked,
            });
            if (is_under_mouse) {
                pointed = .{ .zone = event };
            }
        }

        // ---- the graphics card and the workers ----
        if (gpu_rows > 0) {
            const text: []const u8 = bufPrint(&caption, "GPU {d:.2} ms in {d} {s}", .{
                frame.gpu_ms,
                pass_count,
                if (pass_count == 1) "pass" else "passes",
            }) catch "";
            write(u, writing, text, .{ corner[0] + 2, gpu_top - font_size - 1 }, font_size, gpu_color);
        }
        if (worker_rows > 0) {
            write(u, writing, "workers", .{ corner[0] + 2, workers_top - font_size - 1 }, font_size, quiet_color);
        }
        painted_to = @splat(corner[0]);
        var worker_painted_to: [most_rows]f32 = @splat(corner[0]);
        spans = profiler.spansFrom(frame, to);
        while (spans.next()) |span| {
            const is_a_job: bool = span.lane != profiler.gpu_lane;
            const row: usize = if (is_a_job) span.lane - 1 else span.depth;
            if (row >= if (is_a_job) worker_rows else gpu_rows) {
                continue;
            }
            var color: Color = colorOfName(span.src);
            const is_of_another_frame: bool = !is_a_job and span.frame != frame.index;
            if (is_of_another_frame) {
                color.a = 80; // the card was still busy with an earlier frame
            }
            const top: f32 = (if (is_a_job) workers_top else gpu_top) + _f32(row) * row_height;
            const row_painted_to: *f32 = if (is_a_job) &worker_painted_to[row] else &painted_to[row];
            const is_under_mouse: bool = picture.bar(top, row_painted_to, .{
                .t0 = span.t0,
                .t1 = span.t1,
                .name = profiler.srcOf(span.src).name,
                .color = color,
                .is_marked = self.marked != 0 and span.src == self.marked,
            });
            if (is_under_mouse) {
                pointed = .{ .span = span };
            }
        }

        // The next frame's start, when this one's work goes on past it.
        if (frame.t1 >= from and frame.t1 < to) {
            const x: f32 = picture.xOf(frame.t1);
            draws.addLine(.{ x, corner[1] }, .{ x, bottom }, chosen_color, 1);
            const text: []const u8 = "the next frame";
            const width: f32 = u.calcTextSize(text)[0];
            const is_left_of_it: bool = x + width + 4 > corner[0] + size[0];
            const text_x: f32 = if (is_left_of_it) x - width - 4 else x + 4;
            write(u, writing, text, .{ text_x, main_top - font_size - 1 }, font_size, chosen_color);
        }
        draws.list.cmds.appendSlice(draws.gpa, written.cmds.items) catch assertUnreachable(@src(), "OOM", .{});

        // ---- what the mouse is on ----
        const src: u32 = switch (pointed) {
            .nothing => return,
            .zone => |event| event.src,
            .span => |span| span.src,
        };
        switch (pointed) {
            .nothing => {},
            .zone => |event| zoneTooltip(u, frame, event),
            .span => |span| spanTooltip(u, frame, span),
        }
        if (is_released and !has_dragged) {
            self.marked = if (self.marked == src) 0 else src;
        }
    }

    /// The wheel and a drag over the picture, which lies from `left` on, `width` pixels wide (`Look`). Says whether the
    /// button that comes up now has dragged it along: then it was no click.
    fn lookAround(
        self: *ProfilerView,
        u: Ui,
        left: f32,
        width: f32,
        whole_ms: f64,
    ) bool {
        const mouse_x: f32 = u.getMousePos()[0];
        const ticks: f32 = u.getMouseWheel();
        if (ticks != 0 and u.isItemHovered(.{})) {
            u.ctx.mouse_wheel_consumed = true; // it does not scroll the window as well
            self.look = self.look.closer(whole_ms, _f64(clamp((mouse_x - left) / width, 0, 1)), _f64(ticks));
        }
        const has_dragged: bool = if (self.grab) |grab| grab.is_a_drag else false;
        if (!u.isItemActive()) {
            self.grab = null;
            // Another frame may be shorter than the one that was looked at.
            self.look = self.look.at(whole_ms, self.look.zoom, self.look.from_ms);
            return has_dragged;
        }
        var grab: Grab = self.grab orelse .{ .mouse_x = mouse_x, .from_ms = self.look.from_ms };
        const moved: f32 = mouse_x - grab.mouse_x;
        grab.is_a_drag = grab.is_a_drag or @abs(moved) > 3;
        if (grab.is_a_drag) {
            const moved_ms: f64 = _f64(moved / width) * whole_ms / self.look.zoom;
            self.look = self.look.at(whole_ms, self.look.zoom, grab.from_ms - moved_ms);
        }
        self.grab = grab;
        return false;
    }

    /// Where in the program a name comes from, for whoever wants to read the code behind a bar.
    fn whereItIs(u: Ui, loc: SourceLoc) void {
        if (loc.line > 0) {
            u.textDisabled("{s}, {s}:{d}", .{ loc.function, loc.file, loc.line });
        }
    }

    fn zoneTooltip(u: Ui, frame: Frame, event: ZoneEvent) void {
        const duration: f64 = event.t1 - event.t0;
        var own: f64 = duration;
        var waited: f64 = 0;
        var waited_until: f64 = event.t0;
        var zones: ZoneIter = profiler.frameZones(frame);
        while (zones.next()) |other| {
            const is_inside: bool = other.depth > event.depth and other.t0 >= event.t0 and other.t1 <= event.t1;
            if (!is_inside) {
                continue;
            }
            if (other.depth == event.depth + 1) {
                own -= other.t1 - other.t0;
            }
            // What waits inside another wait is the same wait: the outer one comes first here.
            if (other.waits and other.t0 >= waited_until) {
                waited += other.t1 - other.t0;
                waited_until = other.t1;
            }
        }
        const loc: SourceLoc = profiler.srcOf(event.src);
        u.beginTooltip();
        defer u.endTooltip();
        u.text("{s}", .{loc.name});
        whereItIs(u, loc);
        if (event.waits) {
            u.text("{d:.3} ms in which the program only waited", .{duration});
        } else {
            const share: f64 = 100 * (duration - waited) / @max(frame.work_ms, 0.001);
            u.text("{d:.3} ms, {d:.0}% of the frame's work", .{ duration - waited, share });
        }
        if (waited > 0.0005 and !event.waits) {
            u.text("and {d:.3} ms in which it waited", .{waited});
        }
        const has_others_inside: bool = duration - own > 0.0005;
        if (has_others_inside) {
            u.text("{d:.3} ms of it outside the bars below", .{own});
        }
        if (event.text_len > 0) {
            u.text("{s}", .{event.annotation()});
        }
        if (event.has_value) {
            u.text("{d}", .{event.value});
        }
    }

    fn spanTooltip(u: Ui, frame: Frame, span: Span) void {
        const duration: f64 = span.t1 - span.t0;
        const loc: SourceLoc = profiler.srcOf(span.src);
        u.beginTooltip();
        defer u.endTooltip();
        u.text("{s}", .{loc.name});
        whereItIs(u, loc);
        if (span.lane != profiler.gpu_lane) {
            u.text("{d:.2} ms on worker {d}", .{ duration, span.lane });
            const is_older: bool = span.t0 < frame.t0;
            const apart: f64 = @abs(span.t0 - frame.t0);
            u.text("begun {d:.2} ms {s} this frame's start", .{ apart, if (is_older) "before" else "after" });
            return;
        }
        const what: []const u8 = if (span.depth == 0) "a pass on the GPU" else "a part of the pass above";
        u.text("{d:.3} ms, {s}", .{ duration, what });
        if (span.frame != frame.index) {
            u.textDisabled("of frame {d}, not of this one", .{span.frame});
            return;
        }
        u.text("{d:.0}% of the frame's time on the GPU", .{100 * duration / @max(frame.gpu_ms, 0.001)});
    }

    fn refreshStats(self: *ProfilerView, u: Ui) void {
        const newest: Frame = profiler.frameAt(0) orelse return;
        const stands: bool = self.stat_count > 0 and @abs(newest.t1 - self.stats_since_ms) < look_again_ms;
        if (stands) {
            return;
        }
        const room: []SrcStat = u.ctx.frame_arena.allocator().alloc(SrcStat, profiler.src_cap) catch return;
        const costs: []const SrcStat = profiler.costliest(room);
        self.stat_count = @min(costs.len, most_stats);
        self.stats_since_ms = newest.t1;
        @memcpy(self.stats[0..self.stat_count], costs[0..self.stat_count]);
    }

    /// WHAT EVERY NAMED PLACE COSTS, in an average frame of the last two seconds: steadier than one frame, and it adds
    /// up the calls that are each too short to see.
    fn table(self: *ProfilerView, u: Ui) void {
        self.refreshStats(u);
        const means: WindowMeans = profiler.windowMeans();
        u.textDisabled("work in an average frame of the last 2 s, in ms; it waited {d:.1} besides", .{means.wait_ms});
        u.pushStyle("frame_padding", Vec2{ 4, 0 }); // rows as high as their letters
        defer u.popStyle();
        if (u.beginTable("profiler_table", 1 + SrcStat.headings.len, .{ .borders_inner_v = false })) {
            defer u.endTable();
            u.tableSetupColumn("name", .{ .weight = 2.6 });
            for (SrcStat.headings) |heading| {
                u.tableSetupColumn(heading, .{});
            }
            u.tableHeadersRow();
            for (self.stats[0..self.stat_count]) |stat| {
                u.tableNextRow();
                _ = u.tableNextColumn();
                if (u.selectable(profiler.srcOf(stat.src).name, stat.src == self.marked, .{})) {
                    self.marked = if (stat.src == self.marked) 0 else stat.src;
                }
                for (stat.row(means.frame_count)) |figure| {
                    _ = u.tableNextColumn();
                    if (figure) |value| {
                        u.text("{d:.2}", .{value});
                    }
                }
            }
        }
        if (self.marked != 0) {
            spread(u, self.marked);
        }
    }

    /// How one place's time is spread over the frames: one high bar says that it is steady, a long tail that it spikes.
    fn spread(u: Ui, src: u32) void {
        const bins: usize = 24;
        var series: [256]f64 = undefined;
        const count: usize = profiler.frameSeriesFor(src, &series);
        if (count == 0) {
            return;
        }
        var least: f64 = series[0];
        var most: f64 = series[0];
        for (series[0..count]) |ms| {
            least = @min(least, ms);
            most = @max(most, ms);
        }
        if (most <= 0) {
            return; // it opened no zone: a job's name
        }
        const width_ms: f64 = @max(most - least, 0.001);
        var counts: [bins]u32 = @splat(0);
        var highest: u32 = 1;
        for (series[0..count]) |ms| {
            const bin_and_part: f64 = clamp((ms - least) / width_ms * _f64(bins), 0, _f64(bins - 1));
            const bin: usize = @trunc(bin_and_part);
            counts[bin] += 1;
            highest = @max(highest, counts[bin]);
        }
        const name: []const u8 = profiler.srcOf(src).name;
        u.text("{s}: from {d:.3} to {d:.3} ms a frame, in {d} frames", .{ name, least, most, count });

        const corner: Vec2 = u.getCursorScreenPos();
        const size: Vec2 = .{ @max(u.getContentRegionAvail()[0], 1), @round(u.style().font_size * 4) };
        u.dummy(size);
        const draws: DrawListHandle = u.getWindowDrawList();
        draws.addRectFilled(.{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] }, backdrop_color);
        const bin_width: f32 = size[0] / _f32(bins);
        for (counts, 0..) |in_bin, bin| {
            const height: f32 = _f32(in_bin) / _f32(highest) * (size[1] - 2);
            draws.addRectFilled(.{
                .x = corner[0] + _f32(bin) * bin_width,
                .y = corner[1] + size[1] - height,
                .width = @max(bin_width - 1, 1),
                .height = height,
            }, colorOfName(src));
        }
    }
};

test "a name is as wide on its bar as it was measured, so it never runs into the next one" {
    // At its own size, 10, this font's letters are 6 wide. They stand 3 apart, so `n` of them take 9 n - 3.
    var glyphs: [95]GlyphInfo = undefined;
    var places: [glyphs.len]Rectangle = @splat(.{ .x = 0, .y = 0, .width = 6, .height = 10 });
    for (&glyphs, 0..) |*glyph, index| {
        glyph.* = .{ .value = 32 + _i32(index), .offsetX = 0, .offsetY = 0, .advanceX = 6, .image = .{} };
    }
    const font: ui.Font = .{
        .baseSize = 10,
        .glyphCount = glyphs.len,
        .texture = .{ .id = 1 },
        .recs = &places,
        .glyphs = &glyphs,
    };
    var ctx: ui.UiContext = .init(testing_allocator);
    defer ctx.deinit();
    ctx.style.font = &font;
    ctx.style.font_size = 10;
    ctx.style.font_spacing = 3;
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    var drawn: DrawList = .{};
    const into: DrawListHandle = .{ .list = &drawn, .gpa = arena.allocator() };
    const picture: Picture = .{
        .u = .{ .ctx = &ctx },
        .draws = into,
        .writing = into,
        .left = 0,
        .width = 100,
        .from = 0,
        .to = 100,
        .row_height = 14,
        .mouse = null,
    };
    // A quarter of a letter's height stays free at either end: 45 of 50. Five letters take 42, six would take 51.
    const place: Rectangle = .{ .x = 10, .y = 0, .width = 50, .height = 13 };
    picture.label(place, .{ .t0 = 0, .t1 = 50, .name = "shadow of the sun", .color = main_color });
    try expectEqual(@as(usize, 1), drawn.cmds.items.len);
    try expectEqualStrings("shado", drawn.cmds.items[0].text.s);
    try expectEqual(@as(?*const ui.Font, &font), drawn.cmds.items[0].text.font);
    try expectEqual(@as(f32, 3), drawn.cmds.items[0].text.spacing);
    try expectEqual(@as(f32, 10), drawn.cmds.items[0].text.size);
}

test "a closer look keeps the moment under the mouse, and never leaves the frame" {
    const whole_ms: f64 = 100;
    const quarter: Look = (Look{}).closer(whole_ms, 0.25, 6);
    // 25 ms stood a quarter of the way across, and stands there still.
    try expect(quarter.zoom > 3);
    try expectApproxEqAbs(@as(f64, 25), quarter.from_ms + 0.25 * whole_ms / quarter.zoom, 1e-9);
    // Another place, from where one is: the moment there stays as well.
    const moment: f64 = quarter.from_ms + 0.9 * whole_ms / quarter.zoom;
    const nearer: Look = quarter.closer(whole_ms, 0.9, 4);
    try expectApproxEqAbs(moment, nearer.from_ms + 0.9 * whole_ms / nearer.zoom, 1e-9);
    // Away again, farther than the whole: it is the whole.
    const away: Look = nearer.closer(whole_ms, 0.5, -100);
    try expectEqual(@as(f64, 1), away.zoom);
    try expectEqual(@as(f64, 0), away.from_ms);
    // A drag past either end stops there: four times as large, the last quarter begins at 75 ms.
    try expectEqual(@as(f64, 75), (Look{}).at(whole_ms, 4, 1000).from_ms);
    try expectEqual(@as(f64, 0), (Look{}).at(whole_ms, 4, -1000).from_ms);
    // No closer than a fiftieth of a millisecond across the whole picture.
    try expectApproxEqAbs(@as(f64, 5000), (Look{}).closer(whole_ms, 0.5, 1000).zoom, 1e-6);
}
