//! life_panel - what the panels of both worlds have, the flat one's and the room's: the bar, the rules, who goes after
//! whom, and the line of text one sends to a friend.
//!
//! Each part changes the settings it is given, whatever else is in them, and says with a `Change` what has to follow.
const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const Ui = z.ui_real.Ui;
const zm = @import("zm");
const _f32 = zm._f32;
const Color = zm.Color;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const splat2 = zm.splat2;
const life_rules = @import("life_rules.zig");
const Pair = life_rules.Pair;
const Range = life_rules.Range;
const Table = life_rules.Table;
const livelySeed = life_rules.livelySeed;
const life_settings = @import("life_settings.zig");

/// What has to follow from what was changed, the more the later.
pub const Change = enum {
    nothing,
    /// The kernels need the pairs again.
    pairs,
    /// A new life has to begin, in the world the settings have.
    life,
    /// A new life in a new world: one of the window's shape.
    world,
    /// All has to be as it was at first.
    all,

    /// What has to follow from both.
    pub fn also(change: Change, other: Change) Change {
        return @fromBackingInt(@intCast(@max(@backingInt(change), @backingInt(other))));
    }
};

/// The parts a panel can have.
pub const Part = enum { rules, table, brush, look, physics, sharing, times };

/// A window higher than wide, as a phone's.
fn isHigh(f: *const z.Frame) bool {
    return f.window.heightf() > f.window.widthf();
}

fn windowOf(f: *const z.Frame) Vec2 {
    return .{ f.window.widthf(), f.window.heightf() };
}

/// The height of a button and of a slider: enough for a finger.
pub fn rowHeight(u: Ui) f32 {
    return u.style().font_size + 2 * u.style().frame_padding[1];
}

fn barHeight(u: Ui) f32 {
    return u.style().font_size * 2.8;
}

/// Letters and rows as large as the window asks for. Before everything else.
pub fn setStyle(f: *const z.Frame, u: Ui) void {
    const text_size: f32 = if (isHigh(f)) 17 else 15;
    u.style().font_size = text_size;
    u.style().frame_padding = .{ text_size * 0.4, text_size * 0.45 };
    u.style().item_spacing = .{ text_size * 0.4, text_size * 0.45 };
    u.style().window_padding = .{ text_size * 0.6, text_size * 0.4 };
}

/// A slider for one number, between the two ends of its range. Its label is the number's own name.
pub fn slide(u: Ui, values: anytype, comptime name: []const u8) bool {
    const range: Range = @field(std.meta.Child(@TypeOf(values)).ranges, name);
    const label: []const u8 = comptime blk: {
        var words: [name.len]u8 = name[0..name.len].*;
        std.mem.replaceScalar(u8, &words, '_', ' ');
        const spelled: [name.len]u8 = words;
        break :blk &spelled;
    };
    return u.slider(label, &@field(values, name), .{ .min = range[0], .max = range[1] });
}

/// The rules of another seed. Everybody stays where they are, and finds other friends.
pub fn changeSeed(settings: anytype, seed: u32) Change {
    settings.rules.seed = seed;
    settings.changes = @splat(@splat(null));
    return .pairs;
}

/// A button for each of a few numbers of particles: a slider from a thousand to a quarter of a million cannot be
/// dragged to a number with a finger.
pub fn showCounts(u: Ui, count: *u32, comptime counts: []const u32) Change {
    var change: Change = .nothing;
    inline for (counts) |offered| {
        if (u.button(std.fmt.comptimePrint("{d}k", .{offered / 1000}), .{})) {
            count.* = offered;
            change = .life;
        }
        u.sameLine(.{});
    }
    u.newLine();
    u.text("{d} particles", .{count.*});
    return change;
}

/// How long each kernel runs, where the machine tells it.
pub fn Times(comptime kernels: []const [:0]const u8) type {
    return struct {
        /// The GPU's time for one run of each kernel, in microseconds.
        microseconds: [kernels.len]f64 = @splat(0),
        are_told: bool = false,

        pub fn show(times: *@This(), u: Ui, pipe: anytype, pace: z.Pace) void {
            if (pace.is_fresh) {
                times.are_told = pipe.kernelMicroseconds(&times.microseconds);
            }
            if (times.are_told) {
                for (kernels, times.microseconds) |name, microseconds| {
                    u.text("{s} {d:.0} us", .{ name, microseconds });
                }
            }
        }
    };
}

/// What is open in the panel, and what was picked in it.
pub const Panel = struct {
    /// A kind's colour, among so many kinds: as the picture has it.
    colorOf: *const fn (kind: f32, kinds: f32) Vec,
    /// The seeds "new rules" goes through.
    lively_seeds: []const u32,
    /// Closed at first: the life has the window to itself.
    is_open: bool = false,
    open_parts: std.EnumSet(Part) = .initMany(&.{ .rules, .table, .brush }),
    /// The pair the sliders under the table change: who feels, and for whom.
    chosen: [2]u32 = .{ 0, 1 },
    /// The chosen pair's pull when the pointer went down on it, and where that was.
    pull_at_press: f32 = 0,
    press: Vec2 = .{ 0, 0 },
    /// What became of the last text.
    says: []const u8 = "",

    /// The rules of the next lively seed, or of the one before for a `by` of -1.
    pub fn newRules(panel: *const Panel, settings: anytype, by: i32) Change {
        return changeSeed(settings, livelySeed(panel.lively_seeds, settings.rules.seed, by));
    }

    /// A small bar that is always there: the panel's own button, new rules, and how fast it all goes.
    pub fn showBar(
        panel: *Panel,
        f: *const z.Frame,
        u: Ui,
        settings: anytype,
        pace: z.Pace,
        steps: u32,
    ) Change {
        u.setNextWindowPos(.{ 0, 0 }, .{});
        u.setNextWindowSize(.{ @min(f.window.widthf(), 360), barHeight(u) }, .{});
        const flags: z.ui_real.WindowFlags = .{ .no_move = true, .no_resize = true, .no_title_bar = true };
        const bar: z.ui_real.WindowHandle = u.window("bar", .{ .flags = flags }) orelse return .nothing;
        defer bar.close();
        var change: Change = .nothing;
        if (u.button(if (panel.is_open) "X" else "=", .{ .size = splat2(rowHeight(u)) })) {
            panel.is_open = !panel.is_open;
        }
        u.sameLine(.{});
        if (u.button("new rules", .{})) {
            change = panel.newRules(settings, 1);
        }
        u.sameLine(.{});
        if (u.button("back", .{})) {
            change = panel.newRules(settings, -1);
        }
        u.sameLine(.{});
        u.alignTextToFramePadding();
        u.text("{d:.0} fps x {d}", .{ pace.frames_per_second, steps });
        return change;
    }

    /// Opens a part of the panel. In a high window the panel is low, and has room for one.
    pub fn openPart(panel: *Panel, f: *const z.Frame, part: Part) void {
        if (isHigh(f)) {
            panel.open_parts = .empty;
        }
        panel.open_parts.insert(part);
    }

    /// The panel's window, if it is open: beside the life in a wide window, under it in a high one.
    pub fn openWindow(panel: *Panel, f: *const z.Frame, u: Ui) ?z.ui_real.WindowHandle {
        if (!panel.is_open) {
            return null;
        }
        const is_high: bool = isHigh(f);
        // At first, and when a phone is turned.
        if (is_high and panel.open_parts.count() > 1) {
            panel.openPart(f, .table);
        }
        const window: Vec2 = windowOf(f);
        const top: f32 = if (is_high) window[1] * 0.55 else barHeight(u);
        const width: f32 = if (is_high) window[0] else @min(340, window[0] / 2);
        u.setNextWindowPos(.{ 0, top }, .{});
        u.setNextWindowSize(.{ width, window[1] - top }, .{});
        const flags: z.ui_real.WindowFlags = .{ .no_move = true, .no_resize = true, .no_title_bar = true };
        return u.window("life", .{ .flags = flags });
    }

    /// The head of a part of the panel, to open and to close it. Whether it is open.
    pub fn showHead(
        panel: *Panel,
        f: *const z.Frame,
        u: Ui,
        part: Part,
        title: []const u8,
    ) bool {
        const was_open: bool = panel.open_parts.contains(part);
        var is_open: bool = was_open;
        _ = u.collapsingHeader(title, &is_open);
        if (is_open and !was_open) {
            panel.openPart(f, part);
        } else if (!is_open) {
            panel.open_parts.remove(part);
        }
        return is_open;
    }

    /// Keeps the chosen pair among the kinds there are.
    pub fn keepChosen(panel: *Panel, kinds: u32) void {
        panel.chosen = .{ @min(panel.chosen[0], kinds - 1), @min(panel.chosen[1], kinds - 1) };
    }

    pub fn kindColor(panel: *const Panel, kind: u32, kinds: u32) Color {
        return .fromVec(panel.colorOf(_f32(kind), _f32(kinds)));
    }

    /// Changes what the chosen kind feels for the other.
    fn changePair(panel: *const Panel, settings: anytype, pair: Pair) Change {
        var kept: Pair = pair;
        life_settings.keepPairInRange(&kept);
        settings.changes[panel.chosen[0]][panel.chosen[1]] = kept;
        return .pairs;
    }

    /// Who goes after whom. A row is a kind, and each cell of it what the kind feels for its column's: a disc if it
    /// goes after it, a ring if it flees it, larger for more. A press picks a pair, and a drag changes it.
    pub fn showTable(panel: *Panel, f: *z.Frame, u: Ui, settings: anytype) Change {
        const kinds: u32 = settings.rules.kinds;
        const cells_across: f32 = _f32(kinds + 1);
        const cell: f32 = @min(u.getContentRegionAvail()[0] / cells_across, 38);
        const corner: Vec2 = u.cursorScreenPos();
        const pointer: Vec2 = z.getMousePosition(f.input);
        var change: Change = .nothing;
        _ = u.invisibleButton("who goes after whom", splat2(cell * cells_across));
        if (u.isItemActivated()) {
            const pressed: Vec2 =
                clamp((pointer - corner) / splat2(cell) - splat2(1), splat2(0), splat2(_f32(kinds - 1)));
            panel.chosen = .{ @trunc(pressed[1]), @trunc(pressed[0]) };
            panel.press = pointer;
            panel.pull_at_press = settings.table()[panel.chosen[0]][panel.chosen[1]].pull;
        } else if (u.isItemActive()) {
            const moved: Vec2 = pointer - panel.press;
            const pull: f32 = clamp(panel.pull_at_press + (moved[0] - moved[1]) / 100, -1, 1);
            var pair: Pair = settings.table()[panel.chosen[0]][panel.chosen[1]];
            // A press alone changes nothing.
            if (pull != panel.pull_at_press) {
                pair.pull = @round(pull * 100) / 100;
                change = panel.changePair(settings, pair);
            }
        }

        const list: z.ui_real.DrawListHandle = u.getWindowDrawList();
        const table: Table = settings.table();
        const middle: Vec2 = corner + splat2(cell / 2);
        for (0..kinds) |index| {
            const kind: u32 = @intCast(index);
            const along: f32 = _f32(kind + 1) * cell;
            const color: Color = panel.kindColor(kind, kinds);
            list.circle(middle + Vec2{ along, 0 }, cell * 0.22, .{ .color = color });
            list.circle(middle + Vec2{ 0, along }, cell * 0.22, .{ .color = color });
        }
        for (table[0..kinds], 1..) |row, down| {
            for (row[0..kinds], 1..) |pair, across| {
                const at: Vec2 = Vec2{ _f32(across), _f32(down) } * splat2(cell);
                const is_chosen: bool = panel.chosen[0] + 1 == down and panel.chosen[1] + 1 == across;
                list.rect(.{
                    .x = corner[0] + at[0] + 1,
                    .y = corner[1] + at[1] + 1,
                    .width = cell - 2,
                    .height = cell - 2,
                }, .{ .color = if (is_chosen) .rgbHex(0x475569) else .rgbHex(0x1e293b) });
                const goes_after: bool = pair.pull > 0;
                list.circle(middle + at, @max(1, 0.4 * cell * @abs(pair.pull)), .{
                    .color = if (goes_after) .rgbHex(0xfde68a) else .rgbHex(0x7dd3fc),
                    .outline = if (goes_after) 0 else 1.5,
                });
            }
        }
        return change;
    }

    /// A disc of a kind's colour, in a line of text.
    fn showKind(panel: *const Panel, u: Ui, kind: u32, kinds: u32) void {
        const size: f32 = u.style().font_size;
        const at: Vec2 = u.cursorScreenPos();
        u.getWindowDrawList().circle(at + splat2(size / 2), size / 2, .{ .color = panel.kindColor(kind, kinds) });
        u.dummy(splat2(size));
        u.sameLine(.{});
    }

    /// The chosen pair, number by number.
    pub fn showPair(panel: *const Panel, u: Ui, settings: anytype) Change {
        const kinds: u32 = settings.rules.kinds;
        const mine: u32, const other: u32 = panel.chosen;
        var pair: Pair = settings.table()[mine][other];
        panel.showKind(u, mine, kinds);
        u.text("{s}", .{if (pair.pull > 0) "goes after" else "flees"});
        u.sameLine(.{});
        panel.showKind(u, other, kinds);
        u.newLine();
        var change: Change = .nothing;
        var is_changed: bool = false;
        inline for (.{ "pull", "core", "reach" }) |name| {
            is_changed = slide(u, &pair, name) or is_changed;
        }
        if (is_changed) {
            change = panel.changePair(settings, pair);
        }
        if (u.button("as the seed has it", .{})) {
            settings.changes = @splat(@splat(null));
            change = .pairs;
        }
        return change;
    }

    /// The settings as a line of text, to and from the clipboard.
    pub fn showSharing(panel: *Panel, u: Ui, settings: anytype) Change {
        var change: Change = .nothing;
        if (u.button("copy", .{})) {
            var buffer: [16 * 1024]u8 = undefined;
            if (life_settings.writeText(settings, &buffer)) |text| {
                u.setClipboardText(text);
                panel.says = "copied: send it to a friend";
            } else |_| {
                panel.says = "too long to copy";
            }
        }
        u.sameLine(.{});
        if (u.button("paste", .{})) {
            z.requestPaste();
        }
        u.sameLine(.{});
        if (u.button("as at first", .{})) {
            change = .all;
        }
        u.text("{s}", .{panel.says});
        return change;
    }

    /// Takes the life a pasted text tells.
    pub fn readPaste(
        panel: *Panel,
        f: *z.Frame,
        gpa: Allocator,
        settings: anytype,
    ) Change {
        const text: []const u8 = z.getPastedText(f.input) orelse return .nothing;
        panel.openPart(f, .sharing);
        settings.* = life_settings.readText(std.meta.Child(@TypeOf(settings)), gpa, text) catch {
            panel.says = "that text is not a life";
            return .nothing;
        };
        panel.says = "pasted";
        return .life;
    }
};

/// The seed, and what is made of it.
pub fn showRules(
    u: Ui,
    settings: anytype,
    clock: *z.FastestClock,
    is_paused: *bool,
) Change {
    var change: Change = .nothing;
    if (u.button("start over", .{})) {
        change = .world;
    }
    u.sameLine(.{});
    _ = u.checkbox("pause", is_paused);
    // One by one through all the seeds there are, the lively ones and the others.
    const seed: u32 = settings.rules.seed;
    if (u.button("<", .{ .size = splat2(rowHeight(u)) })) {
        change = change.also(changeSeed(settings, seed -% 1));
    }
    u.sameLine(.{});
    if (u.button(">", .{ .size = splat2(rowHeight(u)) })) {
        change = change.also(changeSeed(settings, seed +% 1));
    }
    u.sameLine(.{});
    u.alignTextToFramePadding();
    u.text("seed {d}", .{seed});
    // The steps of a frame are as many as the machine can take, but never more than this: with one, life is calm.
    _ = u.slider("most steps", &clock.most_steps, .{ .min = 1, .max = 64 });
    if (slide(u, &settings.rules, "kinds")) {
        change = change.also(.life);
    }
    inline for (.{ "chase", "kinship", "variety" }) |name| {
        if (slide(u, &settings.rules, name)) {
            change = change.also(.pairs);
        }
    }
    return change;
}
