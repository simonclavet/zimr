//! life_panel - what one has in hand in both worlds, the flat one and the room: a bar with what one wants at any
//! moment, and a panel with all the rest, the most useful first. A line in it says what the thing one touches does.
//!
//! Each part changes the settings it is given, whatever else is in them, and says with a `Change` what has to follow.
const std = @import("std");
const Allocator = std.mem.Allocator;
const EnumArray = std.enums.EnumArray;
const indexOfScalar = std.mem.indexOfScalar;
const bufPrint = std.fmt.bufPrint;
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

/// The parts of the panel, in the order one wants them.
pub const Part = enum { play, likes, look, laws, more };

/// What the table of kinds is for: choosing which pairs of kinds make molecules, or how strongly one kind feels
/// another.
pub const TableMode = enum { molecules, strength };

/// The bar lies on the picture itself: its buttons let little of it through, and so does what is behind its words.
const bar_color: Color = .{ .r = 38, .g = 52, .b = 78, .a = 230 };
const plate_color: Color = .{ .r = 8, .g = 10, .b = 16, .a = 170 };
/// A page keeps its lower right corner for a button of its own: fullscreen, as wide and as high as this with its room.
const page_button_room: f32 = 66;
/// More than this the panel never takes from the picture, in a high window and in a wide one.
const most_height_below: f32 = 345;
const most_height: f32 = 460;
/// No line the panel says has more letters: a narrow phone has no room for them.
const most_letters: usize = 34;
const about_table: []const u8 = "discs like, rings flee: drag one";
/// What the panel says of the molecules' table, where a tap turns a molecule on or off.
const about_molecules: []const u8 = "tap a pair: a molecule, or not";
/// What the panel says of a part before anything in it was touched.
const says_first: EnumArray(Part, []const u8) = .initDefault("touch a name to read what it does", .{
    .likes = about_molecules,
    .more = "copy it, and a friend can paste it",
});
const says_color: Color = .rgbHex(0xb6c2d6);
/// The button everybody presses again and again is the bright one.
const bright_color: Color = .{ .r = 37, .g = 99, .b = 235, .a = 240 };

/// A window higher than wide, as a phone's.
fn isHigh(f: *const z.Frame) bool {
    return f.window.heightf() > f.window.widthf();
}

fn windowOf(f: *const z.Frame) Vec2 {
    return .{ f.window.widthf(), f.window.heightf() };
}

/// The height of a button and of a slider in the panel: enough for a finger.
pub fn rowHeight(u: Ui) f32 {
    return u.style().font_size + 2 * u.style().frame_padding[1];
}

/// The height of the line in which the panel says something. In the launcher, its pill lies over just this line of a
/// phone's window, and over no slider.
fn saysHeight(u: Ui) f32 {
    return 1.3 * u.style().font_size;
}

/// The height of the bar's buttons: on a phone, a fingertip's.
fn barButtonHeight(f: *const z.Frame) f32 {
    return if (isHigh(f)) 44 else 34;
}

fn barHeight(f: *const z.Frame, u: Ui) f32 {
    return barButtonHeight(f) + 2 * u.style().window_padding[1];
}

/// Letters and rows as large as the window asks for. Before everything else.
pub fn setStyle(f: *const z.Frame, u: Ui) void {
    const text_size: f32 = if (isHigh(f)) 17 else 15;
    u.style().font_size = text_size;
    u.style().frame_padding = .{ text_size * 0.4, text_size * 0.45 };
    u.style().item_spacing = .{ text_size * 0.4, text_size * 0.45 };
    u.style().window_padding = .{ text_size * 0.5, text_size * 0.4 };
}

const Sign = enum { lines, cross, before, pause, play };

/// A button with a sign on it in place of a word. `name` is its own, and is not shown.
fn signButton(u: Ui, name: []const u8, sign: Sign, size: Vec2) bool {
    u.pushId(name);
    const is_pressed: bool = u.button("", .{ .size = size });
    u.popId();
    const list: z.ui_real.DrawListHandle = u.getWindowDrawList();
    const color: Color = u.style().text;
    const middle: Vec2 = u.getItemRectMin() + size * splat2(0.5);
    const half: f32 = size[1] * 0.18;
    switch (sign) {
        .lines => for ([_]f32{ -1, 0, 1 }) |line| {
            const left: Vec2 = middle + Vec2{ -1.2 * half, line * half };
            list.line(left, left + Vec2{ 2.4 * half, 0 }, .{ .color = color, .thickness = 2 });
        },
        .cross => for ([_]f32{ -1, 1 }) |way| {
            const corner: Vec2 = .{ half, way * half };
            list.line(middle - corner, middle + corner, .{ .color = color, .thickness = 2 });
        },
        .before => for ([_]f32{ -1, 1 }) |way| {
            const point: Vec2 = middle - Vec2{ 0.5 * half, 0 };
            list.line(point, point + Vec2{ half, way * half }, .{ .color = color, .thickness = 3 });
        },
        .pause => for ([_]f32{ -1, 1 }) |way| {
            const top: Vec2 = middle + Vec2{ way * 0.5 * half, -half };
            list.line(top, top + Vec2{ 0, 2 * half }, .{ .color = color, .thickness = 0.5 * half });
        },
        .play => {
            const back: Vec2 = middle - Vec2{ 0.7 * half, 0 };
            const tip: Vec2 = middle + Vec2{ half, 0 };
            list.triangle(back - Vec2{ 0, half }, back + Vec2{ 0, half }, tip, .{ .color = color });
        },
    }
    return is_pressed;
}

/// How wide a slider is, or a row of buttons in its place: what the longest name beside one of them leaves.
fn controlWidth(u: Ui) f32 {
    return u.getContentRegionAvail()[0] - u.calcTextSize("brightness")[0] - u.style().item_spacing[0];
}

/// A row of buttons as large as `size`, one for each name and all alike, the chosen one lit. Which one was pressed.
fn chooseName(u: Ui, names: []const [:0]const u8, chosen: ?usize, size: Vec2) ?usize {
    const gap: f32 = 2;
    const each: Vec2 = .{ (size[0] + gap) / _f32(names.len) - gap, size[1] };
    u.pushStyle("item_spacing", Vec2{ gap, u.style().item_spacing[1] });
    defer u.popStyle();
    // In a narrow window a name needs all of its button.
    u.pushStyle("frame_padding", Vec2{ 1, u.style().frame_padding[1] });
    defer u.popStyle();
    var pressed: ?usize = null;
    for (names, 0..) |name, nth| {
        if (nth > 0) {
            u.sameLine(.{});
        }
        u.pushStyle("button", if (chosen == nth) u.style().tab_active else u.style().frame_bg);
        defer u.popStyle();
        if (u.button(name, .{ .size = each })) {
            pressed = nth;
        }
    }
    return pressed;
}

/// The name beside the button just shown, where a slider has its own.
fn nameRow(u: Ui, name: []const u8) void {
    const at: Vec2 = .{
        u.getItemRectMax()[0] + u.style().item_spacing[0],
        u.getItemRectMin()[1] + u.style().frame_padding[1],
    };
    u.getWindowDrawList().text(at, name, .{ .size = u.style().font_size, .color = u.style().text });
}

/// A button for each thing an enum can be. Whether another one was chosen.
fn choose(u: Ui, choice: anytype, size: Vec2) bool {
    const Choice: type = std.meta.Child(@TypeOf(choice));
    const names: []const [:0]const u8 = @typeInfo(Choice).@"enum".field_names;
    const nth: usize = chooseName(u, names, @backingInt(choice.*), size) orelse return false;
    const chosen: Choice = @fromBackingInt(@intCast(nth));
    defer choice.* = chosen;
    return chosen != choice.*;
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
    /// What a finger does with the picture. It is told until one has tried it.
    hint: []const u8,
    /// Closed at first: the life has the window to itself.
    is_open: bool = false,
    part: Part = .play,
    /// Whether a press on the table of kinds chooses the molecules, or how strongly one kind feels another.
    table_mode: TableMode = .molecules,
    /// Whether time stands still.
    is_paused: bool = false,
    /// How high what each part shows was when it was last shown: the panel is no higher than that asks for.
    heights: EnumArray(Part, f32) = .initFill(most_height),
    /// The pair one has picked in the table: who feels, and for whom.
    chosen: [2]u32 = .{ 0, 1 },
    /// The chosen pair's pull when the pointer went down on it, and where that was.
    pull_at_press: f32 = 0,
    press: Vec2 = .{ 0, 0 },
    /// What it says under what it shows: what the thing just touched does, or what became of a text.
    says: []const u8 = says_first.get(.play),
    /// How far down in the window somebody asks what a thing does, if anybody does.
    asked_at: ?f32 = null,

    /// The open panel, until it is closed.
    pub const Opened = struct {
        panel: *Panel,
        window: z.ui_real.WindowHandle,
        /// How high the names of the parts are, under what the part shows. 0 if they are above it.
        names_height: f32,
        /// Where what the part shows begins.
        top: f32,

        pub fn close(opened: Opened) void {
            const u: Ui = opened.window.ui;
            // A pixel more than it is: a rounding must not bring a scrollbar.
            const height: f32 = u.cursorScreenPos()[1] - u.style().item_spacing[1] - opened.top + 1;
            opened.panel.heights.set(opened.panel.part, height);
            u.endChild();
            const list: z.ui_real.DrawListHandle = u.getWindowDrawList();
            list.text(u.cursorScreenPos(), opened.panel.says, .{ .size = u.style().font_size, .color = says_color });
            u.dummy(.{ 0, saysHeight(u) });
            if (opened.names_height > 0) {
                const width: f32 = u.getContentRegionAvail()[0] - page_button_room;
                opened.panel.choosePart(u, .{ width, opened.names_height });
            }
            opened.window.close();
        }
    };

    fn choosePart(panel: *Panel, u: Ui, size: Vec2) void {
        if (choose(u, &panel.part, size)) {
            panel.says = says_first.get(panel.part);
        }
    }

    /// What was just shown says what it does, if somebody asks about its row.
    fn explain(panel: *Panel, u: Ui, comptime words: []const u8) void {
        if (words.len > most_letters) {
            @compileError("the panel has no room for: " ++ words);
        }
        const asked_at: f32 = panel.asked_at orelse return;
        if (asked_at >= u.getItemRectMin()[1] and asked_at < u.getItemRectMax()[1]) {
            panel.says = words;
        }
    }

    /// A slider for one number, between the two ends of its range. Its label is the number's own name.
    pub fn slide(panel: *Panel, u: Ui, values: anytype, comptime name: []const u8) bool {
        const range: Range = comptime @field(std.meta.Child(@TypeOf(values)).ranges, name);
        const label: []const u8 = comptime blk: {
            var words: [name.len]u8 = name[0..name.len].*;
            std.mem.replaceScalar(u8, &words, '_', ' ');
            const spelled: [name.len]u8 = words;
            break :blk &spelled;
        };
        u.setNextItemWidth(controlWidth(u));
        const is_changed: bool = u.slider(label, &@field(values, name), .{ .min = range[0], .max = range[1] });
        panel.explain(u, range[2]);
        return is_changed;
    }

    /// A button for each thing an enum can be, and a name beside them, in a row like a slider's.
    pub fn chooseOf(
        panel: *Panel,
        u: Ui,
        name: []const u8,
        choice: anytype,
        comptime words: []const u8,
    ) void {
        _ = choose(u, choice, .{ controlWidth(u), rowHeight(u) });
        nameRow(u, name);
        panel.explain(u, words);
    }

    /// A button for each of a few numbers, `label` with the number in units of `unit`. Over a range so wide, a finger
    /// cannot drag a slider to a number. Whether one was pressed.
    fn chooseNumber(
        panel: *Panel,
        u: Ui,
        name: []const u8,
        number: *u32,
        comptime offered: []const u32,
        comptime label: []const u8,
        comptime unit: u32,
        comptime words: []const u8,
    ) bool {
        const labels: [offered.len][:0]const u8 = comptime blk: {
            var spelled: [offered.len][:0]const u8 = undefined;
            for (offered, &spelled) |value, *text| {
                text.* = std.fmt.comptimePrint(label, .{value / unit});
            }
            break :blk spelled;
        };
        const size: Vec2 = .{ controlWidth(u), rowHeight(u) };
        const pressed: ?usize = chooseName(u, &labels, indexOfScalar(u32, offered, number.*), size);
        nameRow(u, name);
        panel.explain(u, words);
        const nth: usize = pressed orelse return false;
        number.* = offered[nth];
        return true;
    }

    /// What one plays with most: how fast the life goes, how many live it, and how their likes are rolled.
    pub fn showPlay(
        panel: *Panel,
        u: Ui,
        settings: anytype,
        clock: *z.FastestClock,
        comptime counts: []const u32,
    ) Change {
        var change: Change = .nothing;
        // A frame has as many steps as the machine can take, but never more than this: with one, life is calm.
        const speeds: []const u32 = &.{ 1, 3, 8, 64 };
        _ = panel.chooseNumber(u, "speed", &clock.most_steps, speeds, "x{d}", 1, "the most steps in one picture");
        const about_count: []const u8 = @TypeOf(settings.physics).ranges.count[2];
        if (panel.chooseNumber(u, "particles", &settings.physics.count, counts, "{d}k", 1024, about_count)) {
            change = .life;
        }
        if (panel.slide(u, &settings.rules, "kinds")) {
            change = change.also(.life);
        }
        if (panel.slide(u, settings, "bond_length")) {
            change = change.also(.life);
        }
        inline for (.{ "chase", "kinship" }) |name| {
            if (panel.slide(u, &settings.rules, name)) {
                change = change.also(.pairs);
            }
        }
        return change;
    }

    /// The rules of another seed. Everybody stays where they are, and finds other friends. If time stood still, it goes
    /// on, or one would see nothing of it.
    fn changeSeed(panel: *Panel, settings: anytype, seed: u32) Change {
        settings.rules.seed = seed;
        settings.changes = @splat(@splat(null));
        panel.is_paused = false;
        return .pairs;
    }

    /// The rules of the next lively seed, or of the one before for a `by` of -1.
    pub fn newRules(panel: *Panel, settings: anytype, by: i32) Change {
        return panel.changeSeed(settings, livelySeed(panel.lively_seeds, settings.rules.seed, by));
    }

    /// Which world this is, how fast it goes, and what a finger does here: words on the picture itself, beside the bar
    /// or under it. They are no window, so one can touch the world through them.
    fn tellWorld(
        panel: *const Panel,
        u: Ui,
        at: Vec2,
        seed: u32,
        pace: z.Pace,
        steps: u32,
    ) void {
        const list: z.ui_real.DrawListHandle = u.getBackgroundDrawList();
        const size: f32 = u.style().font_size;
        const around: Vec2 = .{ size * 0.3, size * 0.12 };
        var buffer: [64]u8 = undefined;
        const told: []const u8 = bufPrint(&buffer, "world {d}   {d:.0} fps x {d}", .{
            seed,
            pace.frames_per_second,
            steps,
        }) catch "";
        var corner: Vec2 = at;
        for ([_][]const u8{ told, panel.hint }) |line| {
            if (line.len == 0) {
                continue;
            }
            const extent: Vec2 = Vec2{ u.calcTextSize(line)[0], size } + splat2(2) * around;
            const plate: z.Rectangle = .{ .x = corner[0], .y = corner[1], .width = extent[0], .height = extent[1] };
            list.rect(plate, .{ .color = plate_color });
            list.text(corner + around, line, .{ .size = size, .color = u.style().text });
            corner[1] += extent[1];
        }
    }

    /// What one wants at any moment, always there: the panel, the rules before these and the next ones, a new start,
    /// and a pause.
    pub fn showBar(
        panel: *Panel,
        f: *const z.Frame,
        u: Ui,
        settings: anytype,
        pace: z.Pace,
        steps: u32,
    ) Change {
        const window: Vec2 = windowOf(f);
        const height: f32 = barButtonHeight(f);
        const padding: Vec2 = u.style().window_padding;
        const around: f32 = 2 * padding[0] + 4 * u.style().item_spacing[0];
        // Three signs and two words, as wide as so many signs. In a narrow window all of them are narrower.
        const new_rules: f32 = 2.7;
        const reset: f32 = 1.7;
        const across: f32 = 3 + new_rules + reset;
        const side: f32 = @min(height, (window[0] - around) / across);
        const sign: Vec2 = .{ side, height };
        const bar_size: Vec2 = .{ around + side * across, barHeight(f, u) };
        panel.tellWorld(
            u,
            if (Ui.isNarrow(window[0])) .{ padding[0], bar_size[1] } else .{ bar_size[0], padding[1] },
            settings.rules.seed,
            pace,
            steps,
        );

        u.pushStyle("border", Color{ .r = 0, .g = 0, .b = 0, .a = 0 });
        defer u.popStyle();
        u.setNextWindowPos(.{ 0, 0 }, .{});
        u.setNextWindowSize(bar_size, .{});
        const flags: z.ui_real.WindowFlags =
            .{ .no_move = true, .no_resize = true, .no_title_bar = true, .no_background = true };
        const bar: z.ui_real.WindowHandle = u.window("bar", .{ .flags = flags }) orelse return .nothing;
        defer bar.close();
        u.pushStyle("button", bar_color);
        defer u.popStyle();
        var change: Change = .nothing;
        if (signButton(u, "panel", if (panel.is_open) .cross else .lines, sign)) {
            panel.is_open = !panel.is_open;
        }
        u.sameLine(.{});
        if (signButton(u, "the rules before", .before, sign)) {
            change = panel.newRules(settings, -1);
        }
        u.sameLine(.{});
        u.pushStyle("button", bright_color);
        if (u.button("new rules", .{ .size = .{ side * new_rules, height } })) {
            change = panel.newRules(settings, 1);
        }
        u.popStyle();
        u.sameLine(.{});
        if (u.button("reset", .{ .size = .{ side * reset, height } })) {
            change = .world;
        }
        u.sameLine(.{});
        if (signButton(u, "pause", if (panel.is_paused) .play else .pause, sign)) {
            panel.is_paused = !panel.is_paused;
        }
        return change;
    }

    /// The panel, if it is open: beside the life in a wide window, and under it in a high one, with the names of its
    /// parts at the very bottom, where the thumbs are. What the chosen part shows comes after this, and then `close`.
    pub fn open(panel: *Panel, f: *const z.Frame, u: Ui) ?Opened {
        if (!panel.is_open) {
            return null;
        }
        const window: Vec2 = windowOf(f);
        const is_high: bool = isHigh(f);
        const bar_height: f32 = barHeight(f, u);
        const names_height: f32 = if (is_high) barButtonHeight(f) else rowHeight(u);
        const padding: f32 = u.style().window_padding[1];
        const spacing: f32 = u.style().item_spacing[1];
        // Under what the part shows, the names stand beside the page's own button, in the middle of its height.
        const names_margin: f32 = if (is_high) (page_button_room - names_height) / 2 else padding;
        const around: f32 = padding + saysHeight(u) + spacing + names_height + spacing + names_margin;
        const wanted: f32 = panel.heights.get(panel.part) + around;
        const most: f32 =
            if (is_high) @min(0.55 * window[1], most_height_below) else @min(window[1] - bar_height, most_height);
        const height: f32 = @min(wanted, most);
        const width: f32 = if (Ui.isNarrow(window[0])) window[0] else 340;
        u.setNextWindowPos(.{ 0, if (is_high) window[1] - height else bar_height }, .{});
        u.setNextWindowSize(.{ width, height }, .{});
        const flags: z.ui_real.WindowFlags =
            .{ .no_move = true, .no_resize = true, .no_title_bar = true, .no_scrollbar = true };
        const handle: z.ui_real.WindowHandle = u.window("life", .{ .flags = flags }) orelse return null;
        if (!is_high) {
            panel.choosePart(u, .{ u.getContentRegionAvail()[0], names_height });
        }
        // A press asks what a thing does, and so does a mouse on its way over it. A finger that is dragged somewhere
        // else does not ask what is there.
        const top: f32 = u.cursorScreenPos()[1];
        const pointer: Vec2 = z.getMousePosition(f.input);
        const is_on_its_way: bool =
            !z.isMouseButtonDown(f.input, .left) and @reduce(.Or, z.getMouseDelta(f.input) != splat2(0));
        const asks: bool = z.isMouseButtonPressed(f.input, .left) or is_on_its_way;
        const is_inside: bool = pointer[0] < width and pointer[1] >= top and pointer[1] < top + height - around;
        panel.asked_at = if (asks and is_inside) pointer[1] else null;
        // Each part scrolls by itself, and the names stay.
        // lint:off scope-balance: `close` ends it
        if (!u.beginChild(@tagName(panel.part), .{ u.getContentRegionAvail()[0], height - around }, .{})) {
            handle.close();
            return null;
        }
        return .{
            .panel = panel,
            .window = handle,
            .names_height = if (is_high) names_height else 0,
            .top = u.cursorScreenPos()[1],
        };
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

    /// The choice of what the table is for: choosing the molecules, or their strengths. One button for each, the
    /// chosen one lit.
    fn showTableMode(panel: *Panel, u: Ui) void {
        const names: [2][:0]const u8 = .{ "choose molecules", "choose strength" };
        const pressed: ?usize = chooseName(
            u,
            &names,
            @backingInt(panel.table_mode),
            .{ u.getContentRegionAvail()[0], rowHeight(u) },
        );
        if (pressed) |nth| {
            panel.table_mode = @fromBackingInt(@intCast(nth));
            panel.says = switch (panel.table_mode) {
                .molecules => about_molecules,
                .strength => about_table,
            };
        }
        panel.explain(u, "the table below chooses these");
    }

    /// Which molecules there are. A row is a kind, and each cell the pair of its row's kind and its column's: only
    /// the lower triangle, its diagonal too, names a molecule, since a pair of kinds is the same either way round.
    /// A cell that is on shows its two kinds joined; a tap turns it off or on, and the world begins again.
    fn showMolecules(
        panel: *Panel,
        f: *const z.Frame,
        u: Ui,
        settings: anytype,
        room: Vec2,
    ) Change {
        const kinds: u32 = settings.rules.kinds;
        const cells_across: f32 = _f32(kinds + 1);
        // All of it is to be seen at once, as long as a finger still finds a cell.
        const cell: f32 = @min(room[0] / cells_across, clamp(room[1] / cells_across, 28, 38));
        const corner: Vec2 = u.cursorScreenPos();
        const pointer: Vec2 = z.getMousePosition(f.input);
        var change: Change = .nothing;
        _ = u.invisibleButton("which molecules there are", splat2(cell * cells_across));
        panel.explain(u, about_molecules);
        if (u.isItemActivated()) {
            const at: Vec2 = (pointer - corner) / splat2(cell) - splat2(1);
            const is_inside: bool = at[0] >= 0 and at[0] < _f32(kinds) and at[1] >= 0 and at[1] < _f32(kinds);
            if (is_inside) {
                const mine: u32 = @trunc(at[1]);
                const other: u32 = @trunc(at[0]);
                if (other <= mine) {
                    settings.toggleMolecule(other, mine);
                    change = .life;
                }
            }
        }

        const list: z.ui_real.DrawListHandle = u.getWindowDrawList();
        const middle: Vec2 = corner + splat2(cell / 2);
        for (0..kinds) |index| {
            const kind: u32 = @intCast(index);
            const along: f32 = _f32(kind + 1) * cell;
            const color: Color = panel.kindColor(kind, kinds);
            list.circle(middle + Vec2{ along, 0 }, cell * 0.22, .{ .color = color });
            list.circle(middle + Vec2{ 0, along }, cell * 0.22, .{ .color = color });
        }
        for (0..kinds) |mine_index| {
            const mine: u32 = @intCast(mine_index);
            for (0..mine + 1) |other_index| {
                const other: u32 = @intCast(other_index);
                const at: Vec2 = Vec2{ _f32(other + 1), _f32(mine + 1) } * splat2(cell);
                const is_present: bool = settings.molecules[mine][other];
                list.rect(.{
                    .x = corner[0] + at[0] + 1,
                    .y = corner[1] + at[1] + 1,
                    .width = cell - 2,
                    .height = cell - 2,
                }, .{ .color = if (is_present) .rgbHex(0x334155) else .rgbHex(0x1e293b) });
                if (is_present) {
                    // Its two kinds, side by side and joined.
                    const first: Vec2 = middle + at + Vec2{ -0.14 * cell, 0 };
                    const second: Vec2 = middle + at + Vec2{ 0.14 * cell, 0 };
                    list.line(first, second, .{ .color = .rgbHex(0x94a3b8), .thickness = 2 });
                    list.circle(first, 0.12 * cell, .{ .color = panel.kindColor(other, kinds) });
                    list.circle(second, 0.12 * cell, .{ .color = panel.kindColor(mine, kinds) });
                }
            }
        }
        return change;
    }

    /// Who likes whom. A row is a kind, and each cell of it what the kind feels for its column's: a disc if it likes it
    /// and goes after it, a ring if it flees it, larger for more. A press picks a pair, and a drag changes it.
    fn showTable(
        panel: *Panel,
        f: *z.Frame,
        u: Ui,
        settings: anytype,
        room: Vec2,
    ) Change {
        const kinds: u32 = settings.rules.kinds;
        const cells_across: f32 = _f32(kinds + 1);
        // All of it is to be seen at once, as long as a finger still finds a cell.
        const cell: f32 = @min(room[0] / cells_across, clamp(room[1] / cells_across, 28, 38));
        const corner: Vec2 = u.cursorScreenPos();
        const pointer: Vec2 = z.getMousePosition(f.input);
        var change: Change = .nothing;
        _ = u.invisibleButton("who likes whom", splat2(cell * cells_across));
        panel.explain(u, about_table);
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
                const likes: bool = pair.pull > 0;
                list.circle(middle + at, @max(1, 0.4 * cell * @abs(pair.pull)), .{
                    .color = if (likes) .rgbHex(0xfde68a) else .rgbHex(0x7dd3fc),
                    .outline = if (likes) 0 else 1.5,
                });
            }
        }
        return change;
    }

    /// A disc of a kind's colour, as a line of its own.
    fn showKind(panel: *const Panel, u: Ui, kind: u32, kinds: u32) void {
        const size: f32 = u.style().font_size;
        const at: Vec2 = u.cursorScreenPos();
        u.getWindowDrawList().circle(at + splat2(size / 2), size / 2, .{ .color = panel.kindColor(kind, kinds) });
        u.dummy(splat2(size));
    }

    /// The table of kinds, under the choice of what it is for. In the molecules' mode a tap turns a molecule on or
    /// off, and the world begins again; below it are how many there are and how long their bond is. In the strength
    /// mode, beside the table is what the chosen pair feels, in words, and under it in numbers.
    pub fn showLikes(panel: *Panel, f: *z.Frame, u: Ui, settings: anytype) Change {
        panel.showTableMode(u);
        const kinds: u32 = settings.rules.kinds;
        if (panel.table_mode == .molecules) {
            var change: Change = panel.showMolecules(f, u, settings, u.getContentRegionAvail());
            u.text("{d} molecule kinds, {d} molecules", .{ settings.moleculeKindCount(), settings.moleculeCount() });
            if (panel.slide(u, settings, "bond_length")) {
                change = change.also(.life);
            }
            return change;
        }
        const undo_width: f32 = u.calcTextSize("undo")[0] + 2 * u.style().frame_padding[0];
        const room: Vec2 = u.getContentRegionAvail() - Vec2{ undo_width + u.style().item_spacing[0], 0 };
        var change: Change = panel.showTable(f, u, settings, room);
        u.sameLine(.{});
        u.beginGroup();
        const mine: u32, const other: u32 = panel.chosen;
        var pair: Pair = settings.table()[mine][other];
        panel.showKind(u, mine, kinds);
        u.text("{s}", .{if (pair.pull > 0) "likes" else "flees"});
        panel.showKind(u, other, kinds);
        u.text("{d:.2}", .{@abs(pair.pull)});
        const is_as_rolled: bool = std.meta.eql(settings.changes, @splat(@splat(null)));
        if (!is_as_rolled and u.button("undo", .{})) {
            settings.changes = @splat(@splat(null));
            change = .pairs;
        }
        u.endGroup();
        var is_changed: bool = false;
        inline for (.{ "pull", "core", "reach" }) |name| {
            is_changed = panel.slide(u, &pair, name) or is_changed;
        }
        if (is_changed) {
            change = panel.changePair(settings, pair);
        }
        return change;
    }

    /// What one wants now and then: the life as a line of text, to and from the clipboard, all of it as it was at
    /// first, and every seed there is, one by one.
    pub fn showMore(panel: *Panel, u: Ui, settings: anytype) Change {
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
        if (u.button("all as at first", .{})) {
            change = .all;
        }
        const seed: u32 = settings.rules.seed;
        const sign: Vec2 = splat2(rowHeight(u));
        if (u.button("<", .{ .size = sign })) {
            change = panel.changeSeed(settings, seed -% 1);
        }
        u.sameLine(.{});
        if (u.button(">", .{ .size = sign })) {
            change = panel.changeSeed(settings, seed +% 1);
        }
        nameRow(u, "the world's seed");
        panel.explain(u, "every number is another world");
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
        panel.part = .more;
        settings.* = life_settings.readText(std.meta.Child(@TypeOf(settings)), gpa, text) catch {
            panel.says = "that text is not a life";
            return .nothing;
        };
        panel.says = "pasted";
        return .life;
    }
};
