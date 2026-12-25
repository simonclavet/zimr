//! particle_life - a few kinds of particles, and for each pair of kinds one number: how much the first goes after the
//! second. Nothing else is written down, and out of it come worms, cells with a nucleus, and packs of hunters.
//!
//! Tens of thousands of particles live on the GPU (`life_kernels.zig`), by rules drawn from a seed (`life_rules.zig`),
//! and are drawn straight from the GPU's buffers (`z.DrawStorage`): a position never visits the processor. What makes a
//! life what it is fits in one line of text (`life_settings.zig`).
//!
//! The left button, or one finger, is the brush: it pulls, pushes, stirs or paints. The wheel zooms, the right button
//! drags the view, and two fingers do both. Space stops the time, N brings new rules, R starts over. New rules are the
//! next of `life_rules.lively_seeds`: worlds that a search found, `life_search.zig`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const Ui = z.ui_real.Ui;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Camera2D = zm.Camera2D;
const Color = zm.Color;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp2 = zm.exp2;
const log2 = zm.log2;
const pi = zm.pi;
const splat2 = zm.splat2;
const life = @import("life_kernels.zig");
const life_rules = @import("life_rules.zig");
const Pair = life_rules.Pair;
const Range = life_rules.Range;
const Table = life_rules.Table;
const livelySeed = life_rules.livelySeed;
const life_settings = @import("life_settings.zig");
const Settings = life_settings.Settings;
const step_seconds = life_settings.step_seconds;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const Pipe = z.Compute(life);
/// Each kernel's program, as the build made it from `life_kernels.zig`.
const kernel_programs: [life.kernels.len]Pipe.KernelWgsl = blk: {
    var programs: [life.kernels.len]Pipe.KernelWgsl = undefined;
    for (life.kernels, &programs) |name, *program| {
        program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk programs;
};

const light_io = @import("life_light_vs_io.zig");
const Lights = z.DrawStorage(light_io);

const Tool = enum { pull, push, stir, paint };

/// What the pointer does to the particles under it.
const Brush = struct {
    tool: Tool = .pull,
    /// In the window's pixels: as wide as a finger, however close one looks.
    radius: f32 = 80,
    strength: f32 = 200,
    /// The kind it paints.
    kind: u32 = 0,
    /// Where it touches the world, if it does.
    touch: ?Vec2 = null,

    pub const ranges = struct {
        pub const radius: Range = .{ 20, 300 };
        pub const strength: Range = .{ 0, 600 };
    };
};

/// The parts of the panel.
const Part = enum { rules, table, brush, look, physics, sharing, times };

/// What is open in the panel, and what was picked in it.
const Panel = struct {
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
    /// The GPU's time for one run of each kernel, in microseconds, where the machine tells it.
    kernel_microseconds: [life.kernels.len]f64 = @splat(0),
    tells_time: bool = false,
};

const State = struct {
    /// To read a pasted text with.
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    lights: Lights,
    canvas: z.LightCanvas,
    /// Room for every particle, to fill before an upload.
    scratch: []Vec,
    settings: Settings = .{},
    /// The world's size, in reaches, and the grid over it.
    world: Vec2 = .{ 1, 1 },
    layout: k.grid.Layout = undefined,
    /// A life has no right speed: a frame has as many steps as the machine can take.
    clock: z.FastestClock = .{},
    pace: z.Pace = .{},
    is_paused: bool = false,
    /// What the window shows of the world.
    view: Camera2D = .{},
    gestures: z.GesturesState = .{},
    /// Two fingers were down, and one still is: it does nothing until it has left.
    has_pinched: bool = false,
    brush: Brush = .{},
    panel: Panel = .{},
};

fn deinit(gpa: Allocator, s: *State) void {
    s.canvas.deinit();
    s.lights.deinit();
    s.pipe.deinit();
    s.ui_host.deinit();
    gpa.free(s.scratch);
    z.unloadFont(gpa, s.font);
}

fn windowOf(f: *const z.Frame) Vec2 {
    return .{ f.window.widthf(), f.window.heightf() };
}

// ---- The world ----

/// The zoom at which the world just covers the window: farther out, one would see its end.
fn farthestZoom(world: Vec2, window: Vec2) f32 {
    const covering: Vec2 = window / world;
    return @max(covering[0], covering[1]);
}

/// Gives the kernels the feelings of every kind.
fn uploadPairs(s: *State) void {
    s.pipe.upload(.pairs, &life.packTable(s.settings.table()));
}

/// Starts the life of the settings.
fn spawn(f: *const z.Frame, s: *State) void {
    const count: u32 = s.settings.physics.count;
    const kinds: u32 = s.settings.rules.kinds;
    s.world = s.settings.world();
    s.layout = life.layoutOf(count, s.world);
    const bodies: []Vec = s.scratch[0..count];
    s.settings.scatter(bodies);
    s.pipe.upload(.bodies, bodies);
    const at_rest: []Vec2 = @ptrCast(s.scratch);
    @memset(at_rest[0..count], .{ 0, 0 });
    s.pipe.upload(.velocity, at_rest[0..count]);
    uploadPairs(s);
    s.clock.startOver();
    s.brush.kind = @min(s.brush.kind, kinds - 1);
    s.panel.chosen = .{ @min(s.panel.chosen[0], kinds - 1), @min(s.panel.chosen[1], kinds - 1) };
    // All of the world, or as much as the window's shape lets one see without an end of it.
    const window: Vec2 = windowOf(f);
    s.view = .{
        .target = s.world * splat2(0.5),
        .offset = window * splat2(0.5),
        .zoom = farthestZoom(s.world, window),
    };
}

/// As many particles as make a window of this size a good sight: 16,384 on a phone, 65,536 on a large screen.
fn usualCount(window: Vec2) u32 {
    // A creature is one or two reaches wide.
    const pixels_a_reach: f32 = 45;
    const area: f32 = window[0] * window[1] / (pixels_a_reach * pixels_a_reach);
    const usual: life_settings.Physics = .{};
    const wanted: f32 = area * usual.neighbours / pi;
    return @trunc(clamp(exp2(@round(log2(wanted))), 4_096, 65_536));
}

/// Starts over, in a world of the window's shape.
fn startOver(f: *const z.Frame, s: *State) void {
    const window: Vec2 = windowOf(f);
    s.settings.shape = window[0] / window[1];
    life_settings.keepInRange(&s.settings);
    spawn(f, s);
}

/// The life one sees first, in as many particles as the window shows well.
fn beginAsAtFirst(f: *const z.Frame, s: *State) void {
    s.settings = .{};
    s.settings.physics.count = usualCount(windowOf(f));
    startOver(f, s);
}

/// The rules of another seed. Everybody stays where they are, and finds other friends.
fn changeSeed(s: *State, seed: u32) void {
    s.settings.rules.seed = seed;
    s.settings.changes = @splat(@splat(null));
    uploadPairs(s);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const pipe: Pipe = try .initGpu(gpa, f.gpu.device, f.gpu.queue, &kernel_programs);
    const lights: Lights = try .init(gpa, f.gpu, .{
        .vertex = @embedFile("life_light_vs.wgsl"),
        .fragment = @embedFile("life_light_fs.wgsl"),
        .blend = .additive,
        .color_format = z.LightCanvas.format,
    }, .{ .bodies = pipe.deviceField(.bodies) });
    const canvas: z.LightCanvas = try .init(gpa, f);
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .pipe = pipe,
        .lights = lights,
        .canvas = canvas,
        .scratch = try gpa.alloc(Vec, life.most_particles),
    };
    beginAsAtFirst(f, s);
}

/// Lets the world live for as many steps as the machine has time for.
fn advance(f: *z.Frame, s: *State) void {
    const steps: u32 = if (s.is_paused) 0 else s.clock.stepsFor(f.time.raw_delta_time);
    s.pace.count(f.time.raw_delta_time, steps);
    if (steps == 0) {
        return;
    }
    const brush: Brush = s.brush;
    var params: life.Params = s.settings.params(s.layout);
    if (brush.touch) |touch| {
        params.brush_x = touch[0];
        params.brush_y = touch[1];
        params.brush_radius = brush.radius / s.view.zoom;
        switch (brush.tool) {
            .pull => params.brush_pull = brush.strength,
            .push => params.brush_pull = -brush.strength,
            .stir => params.brush_stir = brush.strength,
            .paint => params.brush_kind = brush.kind,
        }
    }
    const count: u32 = params.count;
    s.pipe.beginBatch(params);
    for (0..steps) |_| {
        s.pipe.run("countCells", count);
        s.pipe.run("sumCells", 1);
        s.pipe.run("placeInCells", count);
        s.pipe.run("gather", count);
        s.pipe.run("live", count);
    }
    s.pipe.endBatch();
}

// ---- The view and the brush ----

fn zoomView(s: *State, window: Vec2, fixed: Vec2, factor: f32) void {
    const farthest: f32 = farthestZoom(s.world, window);
    // So close that a reach is half the window.
    const closest: f32 = @max(farthest, @min(window[0], window[1]) / 2);
    s.view.zoomAbout(fixed, clamp(s.view.zoom * factor, farthest, closest) / s.view.zoom);
}

/// The wheel, the other buttons and two fingers move the view. The left button and one finger are the brush.
fn readPointer(f: *z.Frame, s: *State, is_on_panel: bool) void {
    const window: Vec2 = windowOf(f);
    const pointer: Vec2 = z.getMousePosition(f.input);
    const is_down: bool = z.isMouseButtonDown(f.input, .left);
    const is_pinching: bool = z.getTouchPointCount(f.input) >= 2;
    z.updateGestures(&s.gestures, f.input, f.time);
    s.view.offset = window * splat2(0.5);
    s.has_pinched = is_pinching or (s.has_pinched and is_down);
    s.brush.touch = null;
    if (is_pinching) {
        zoomView(s, window, z.getGesturePinchMid(&s.gestures), z.getGesturePinchScale(&s.gestures));
        s.view.slide(z.getGesturePinchMidDelta(&s.gestures));
    } else if (!is_on_panel) {
        const wheel: f32 = clamp(z.getMouseWheelMove(f.input), -4, 4);
        zoomView(s, window, pointer, exp2(wheel / 4));
        if (z.isMouseButtonDown(f.input, .right) or z.isMouseButtonDown(f.input, .middle)) {
            s.view.slide(z.getMouseDelta(f.input));
        }
        if (is_down and !s.has_pinched) {
            s.brush.touch = s.view.screenToWorld(pointer);
        }
    }
    // The window may have grown.
    zoomView(s, window, s.view.offset, 1);
    // One can go on for ever, and the numbers stay small.
    s.view.target -= s.world * @floor(s.view.target / s.world);
}

fn readKeys(f: *z.Frame, s: *State) void {
    if (z.isKeyPressed(f.input, .space)) {
        s.is_paused = !s.is_paused;
    }
    if (z.isKeyPressed(f.input, .n)) {
        changeSeed(s, livelySeed(s.settings.rules.seed, 1));
    }
    if (z.isKeyPressed(f.input, .r)) {
        startOver(f, s);
    }
}

// ---- The picture ----

/// Adds up the light of every particle.
fn drawLife(f: *z.Frame, s: *State) void {
    const window: Vec2 = windowOf(f);
    const settings: *const Settings = &s.settings;
    const look: life_settings.Look = settings.look;
    // The lights nearly touch, whatever the crowd.
    const distance: f32 = @sqrt(pi / settings.physics.neighbours);
    const radius: f32 = 0.5 * distance * look.size * s.view.zoom;
    // Seen from too far, a light would fall between the pixels. It is drawn larger then, and as much weaker.
    const drawn_radius: f32 = @max(radius, 1);
    const share: f32 = radius / drawn_radius;
    s.canvas.open(f, .{
        .exposure = look.brightness,
        .glow = look.glow,
        .trail = look.trail,
        // In the world's time: the life looks the same, however fast it goes.
        .seconds = if (s.is_paused) f.time.delta_time else _f32(s.clock.steps) * step_seconds,
    });
    s.lights.draw(f.gl, .{
        .center = s.view.target,
        .world = s.world,
        .scale = splat2(2 * s.view.zoom) / window,
        .half_light = splat2(2 * drawn_radius) / window,
        .brightness = share * share,
        .kinds = _f32(settings.rules.kinds),
    }, .{ .corners = 6, .shapes = settings.physics.count });
    s.canvas.close(f);
}

/// A kind's colour, in the panel and under the brush.
fn kindColor(s: *const State, kind: u32) Color {
    return .fromVec(light_io.colorOf(_f32(kind), _f32(s.settings.rules.kinds)));
}

/// A ring where the brush is, or would be.
fn drawBrush(f: *z.Frame, s: *const State, is_on_panel: bool) void {
    const is_touching: bool = s.brush.touch != null;
    const is_hovering: bool = z.pointerKind(f.input) == .mouse and !is_on_panel;
    if (!is_touching and !is_hovering) {
        return;
    }
    var color: Color = if (s.brush.tool == .paint)
        kindColor(s, s.brush.kind)
    else
        .{ .r = 255, .g = 255, .b = 255, .a = 255 };
    color.a = if (is_touching) 200 else 60;
    f.gl.circle(z.getMousePosition(f.input), s.brush.radius, .{ .color = color, .outline = 1.5, .segments = 96 });
}

// ---- The panel ----

/// The height of a button and of a slider: enough for a finger.
fn rowHeight(u: Ui) f32 {
    return u.style().font_size + 2 * u.style().frame_padding[1];
}

/// A slider for one number, between the two ends of its range. Its label is the number's own name.
fn slide(u: Ui, values: anytype, comptime name: []const u8) bool {
    const range: Range = @field(std.meta.Child(@TypeOf(values)).ranges, name);
    const label: []const u8 = comptime blk: {
        var words: [name.len]u8 = name[0..name.len].*;
        std.mem.replaceScalar(u8, &words, '_', ' ');
        const spelled: [name.len]u8 = words;
        break :blk &spelled;
    };
    return u.slider(label, &@field(values, name), .{ .min = range[0], .max = range[1] });
}

fn showRules(f: *z.Frame, u: Ui, s: *State) void {
    if (u.button("start over", .{})) {
        startOver(f, s);
    }
    u.sameLine(.{});
    _ = u.checkbox("pause", &s.is_paused);
    // One by one through all the seeds there are, the lively ones and the others.
    const seed: u32 = s.settings.rules.seed;
    if (u.button("<", .{ .size = splat2(rowHeight(u)) })) {
        changeSeed(s, seed -% 1);
    }
    u.sameLine(.{});
    if (u.button(">", .{ .size = splat2(rowHeight(u)) })) {
        changeSeed(s, seed +% 1);
    }
    u.sameLine(.{});
    u.alignTextToFramePadding();
    u.text("seed {d}", .{seed});
    // The steps of a frame are as many as the machine can take, but never more than this: with one, life is calm.
    _ = u.slider("most steps", &s.clock.most_steps, .{ .min = 1, .max = 64 });
    if (slide(u, &s.settings.rules, "kinds")) {
        spawn(f, s);
    }
    var is_changed: bool = false;
    inline for (.{ "chase", "kinship", "variety" }) |name| {
        is_changed = slide(u, &s.settings.rules, name) or is_changed;
    }
    if (is_changed) {
        uploadPairs(s);
    }
}

/// Changes what the chosen kind feels for the other.
fn changePair(s: *State, pair: Pair) void {
    var kept: Pair = pair;
    life_settings.keepPairInRange(&kept);
    s.settings.changes[s.panel.chosen[0]][s.panel.chosen[1]] = kept;
    uploadPairs(s);
}

/// Who goes after whom. A row is a kind, and each cell of it what the kind feels for its column's: a disc if it goes
/// after it, a ring if it flees it, larger for more. A press picks a pair, and a drag changes it.
fn showTable(f: *z.Frame, u: Ui, s: *State) void {
    const kinds: u32 = s.settings.rules.kinds;
    const cells_across: f32 = _f32(kinds + 1);
    const cell: f32 = @min(u.getContentRegionAvail()[0] / cells_across, 38);
    const corner: Vec2 = u.cursorScreenPos();
    const pointer: Vec2 = z.getMousePosition(f.input);
    const panel: *Panel = &s.panel;
    _ = u.invisibleButton("who goes after whom", splat2(cell * cells_across));
    if (u.isItemActivated()) {
        const pressed: Vec2 = clamp((pointer - corner) / splat2(cell) - splat2(1), splat2(0), splat2(_f32(kinds - 1)));
        panel.chosen = .{ @trunc(pressed[1]), @trunc(pressed[0]) };
        panel.press = pointer;
        panel.pull_at_press = s.settings.table()[panel.chosen[0]][panel.chosen[1]].pull;
    } else if (u.isItemActive()) {
        const moved: Vec2 = pointer - panel.press;
        const pull: f32 = clamp(panel.pull_at_press + (moved[0] - moved[1]) / 100, -1, 1);
        var pair: Pair = s.settings.table()[panel.chosen[0]][panel.chosen[1]];
        // A press alone changes nothing.
        if (pull != panel.pull_at_press) {
            pair.pull = @round(pull * 100) / 100;
            changePair(s, pair);
        }
    }

    const list: z.ui_real.DrawListHandle = u.getWindowDrawList();
    const table: Table = s.settings.table();
    const middle: Vec2 = corner + splat2(cell / 2);
    for (0..kinds) |index| {
        const kind: u32 = @intCast(index);
        const along: f32 = _f32(kind + 1) * cell;
        list.circle(middle + Vec2{ along, 0 }, cell * 0.22, .{ .color = kindColor(s, kind) });
        list.circle(middle + Vec2{ 0, along }, cell * 0.22, .{ .color = kindColor(s, kind) });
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
}

/// A disc of a kind's colour, in a line of text.
fn showKind(u: Ui, s: *const State, kind: u32) void {
    const size: f32 = u.style().font_size;
    const at: Vec2 = u.cursorScreenPos();
    u.getWindowDrawList().circle(at + splat2(size / 2), size / 2, .{ .color = kindColor(s, kind) });
    u.dummy(splat2(size));
    u.sameLine(.{});
}

/// The chosen pair, number by number.
fn showPair(u: Ui, s: *State) void {
    const mine: u32, const other: u32 = s.panel.chosen;
    var pair: Pair = s.settings.table()[mine][other];
    showKind(u, s, mine);
    u.text("{s}", .{if (pair.pull > 0) "goes after" else "flees"});
    u.sameLine(.{});
    showKind(u, s, other);
    u.newLine();
    var is_changed: bool = false;
    inline for (.{ "pull", "core", "reach" }) |name| {
        is_changed = slide(u, &pair, name) or is_changed;
    }
    if (is_changed) {
        changePair(s, pair);
    }
    if (u.button("as the seed has it", .{})) {
        s.settings.changes = @splat(@splat(null));
        uploadPairs(s);
    }
}

fn showBrush(u: Ui, s: *State) void {
    inline for (@typeInfo(Tool).@"enum".field_names) |name| {
        const tool: Tool = @field(Tool, name);
        const label: []const u8 = if (s.brush.tool == tool) "[" ++ name ++ "]" else " " ++ name ++ " ";
        u.pushId(name);
        if (u.button(label, .{})) {
            s.brush.tool = tool;
        }
        u.popId();
        u.sameLine(.{});
    }
    u.newLine();
    _ = slide(u, &s.brush, "radius");
    if (s.brush.tool != .paint) {
        _ = slide(u, &s.brush, "strength");
        return;
    }
    for (0..s.settings.rules.kinds) |index| {
        const kind: u32 = @intCast(index);
        const color: Vec = light_io.colorOf(_f32(kind), _f32(s.settings.rules.kinds));
        u.pushIdInt(kind);
        const swatch: [3]f32 = .{ color[0], color[1], color[2] };
        if (u.colorButton("kind", &swatch, splat2(rowHeight(u)))) {
            s.brush.kind = kind;
        }
        if (s.brush.kind == kind) {
            const corner: Vec2 = u.getItemRectMin();
            const size: Vec2 = u.getItemRectSize();
            const frame: z.Rectangle = .{ .x = corner[0], .y = corner[1], .width = size[0], .height = size[1] };
            u.getWindowDrawList().rect(frame, .{ .color = .rgbHex(0xffffff), .outline = 2 });
        }
        u.popId();
        u.sameLine(.{});
    }
    u.newLine();
}

fn showLook(u: Ui, s: *State) void {
    inline for (.{ "brightness", "size", "glow", "trail" }) |name| {
        _ = slide(u, &s.settings.look, name);
    }
}

fn showPhysics(f: *z.Frame, u: Ui, s: *State) void {
    // A slider from a thousand to a quarter of a million cannot be dragged to a number with a finger.
    inline for (.{ 4_096, 16_384, 65_536, 262_144 }, .{ "4k", "16k", "65k", "262k" }) |count, label| {
        if (u.button(label, .{})) {
            s.settings.physics.count = count;
            spawn(f, s);
        }
        u.sameLine(.{});
    }
    u.newLine();
    u.text("{d} particles", .{s.settings.physics.count});
    if (slide(u, &s.settings.physics, "neighbours")) {
        spawn(f, s);
    }
    inline for (.{ "strength", "core_push", "glide" }) |name| {
        _ = slide(u, &s.settings.physics, name);
    }
}

/// The settings as a line of text, to and from the clipboard.
fn showSharing(f: *z.Frame, u: Ui, s: *State) void {
    if (u.button("copy", .{})) {
        var buffer: [16 * 1024]u8 = undefined;
        if (s.settings.writeText(&buffer)) |text| {
            u.setClipboardText(text);
            s.panel.says = "copied: send it to a friend";
        } else |_| {
            s.panel.says = "too long to copy";
        }
    }
    u.sameLine(.{});
    if (u.button("paste", .{})) {
        z.requestPaste();
    }
    u.sameLine(.{});
    if (u.button("as at first", .{})) {
        beginAsAtFirst(f, s);
    }
    u.text("{s}", .{s.panel.says});
}

/// A window higher than wide, as a phone's.
fn isHigh(f: *const z.Frame) bool {
    return f.window.heightf() > f.window.widthf();
}

/// Opens a part of the panel. In a high window the panel is low, and has room for one.
fn openPart(f: *const z.Frame, s: *State, part: Part) void {
    if (isHigh(f)) {
        s.panel.open_parts = .empty;
    }
    s.panel.open_parts.insert(part);
}

/// Lives the life a pasted text tells.
fn readPaste(f: *z.Frame, s: *State) void {
    const text: []const u8 = z.getPastedText(f.input) orelse return;
    openPart(f, s, .sharing);
    s.settings = Settings.readText(s.gpa, text) catch {
        s.panel.says = "that text is not a life";
        return;
    };
    s.panel.says = "pasted";
    spawn(f, s);
}

fn showTimes(u: Ui, s: *State) void {
    u.text("{d} steps a frame, {d:.0} a second", .{ s.clock.steps, s.pace.steps_per_second });
    u.text("{d} x {d} cells", .{ s.layout.columns, s.layout.rows });
    if (s.pace.is_fresh) {
        s.panel.tells_time = s.pipe.kernelMicroseconds(&s.panel.kernel_microseconds);
    }
    if (s.panel.tells_time) {
        for (life.kernels, s.panel.kernel_microseconds) |name, microseconds| {
            u.text("{s} {d:.0} us", .{ name, microseconds });
        }
    }
}

/// The head of a part of the panel, to open and to close it. Whether it is open.
fn showHead(
    f: *const z.Frame,
    u: Ui,
    s: *State,
    part: Part,
    title: []const u8,
) bool {
    const was_open: bool = s.panel.open_parts.contains(part);
    var is_open: bool = was_open;
    _ = u.collapsingHeader(title, &is_open);
    if (is_open and !was_open) {
        openPart(f, s, part);
    } else if (!is_open) {
        s.panel.open_parts.remove(part);
    }
    return is_open;
}

/// A small bar that is always there, and the panel: beside the life in a wide window, under it in a high one.
fn showInterface(f: *z.Frame, u: Ui, s: *State) void {
    const window: Vec2 = windowOf(f);
    const is_high: bool = isHigh(f);
    const text_size: f32 = if (is_high) 17 else 15;
    const bar_height: f32 = text_size * 2.8;
    const width: f32 = if (is_high) window[0] else @min(340, window[0] / 2);
    u.style().font_size = text_size;
    u.style().frame_padding = .{ text_size * 0.4, text_size * 0.45 };
    u.style().item_spacing = .{ text_size * 0.4, text_size * 0.45 };
    u.style().window_padding = .{ text_size * 0.6, text_size * 0.4 };

    u.setNextWindowPos(.{ 0, 0 }, .{});
    u.setNextWindowSize(.{ @min(window[0], 360), bar_height }, .{});
    if (u.window("bar", .{ .flags = .{ .no_move = true, .no_resize = true, .no_title_bar = true } })) |bar| {
        defer bar.close();
        if (u.button(if (s.panel.is_open) "X" else "=", .{ .size = splat2(rowHeight(u)) })) {
            s.panel.is_open = !s.panel.is_open;
        }
        u.sameLine(.{});
        if (u.button("new rules", .{})) {
            changeSeed(s, livelySeed(s.settings.rules.seed, 1));
        }
        u.sameLine(.{});
        if (u.button("back", .{})) {
            changeSeed(s, livelySeed(s.settings.rules.seed, -1));
        }
        u.sameLine(.{});
        u.alignTextToFramePadding();
        u.text("{d:.0} fps x {d}", .{ s.pace.frames_per_second, s.clock.steps });
    }
    if (!s.panel.is_open) {
        return;
    }
    // At first, and when a phone is turned.
    if (is_high and s.panel.open_parts.count() > 1) {
        openPart(f, s, .table);
    }
    const top: f32 = if (is_high) window[1] * 0.55 else bar_height;
    u.setNextWindowPos(.{ 0, top }, .{});
    u.setNextWindowSize(.{ width, window[1] - top }, .{});
    const flags: z.ui_real.WindowFlags = .{ .no_move = true, .no_resize = true, .no_title_bar = true };
    const panel: z.ui_real.WindowHandle = u.window("life", .{ .flags = flags }) orelse return;
    defer panel.close();
    if (showHead(f, u, s, .rules, "rules")) {
        showRules(f, u, s);
    }
    if (showHead(f, u, s, .table, "who goes after whom")) {
        showTable(f, u, s);
        showPair(u, s);
    }
    if (showHead(f, u, s, .brush, "brush")) {
        showBrush(u, s);
    }
    if (showHead(f, u, s, .look, "look")) {
        showLook(u, s);
    }
    if (showHead(f, u, s, .physics, "physics")) {
        showPhysics(f, u, s);
    }
    if (showHead(f, u, s, .sharing, "copy and paste")) {
        showSharing(f, u, s);
    }
    if (showHead(f, u, s, .times, "times")) {
        showTimes(u, s);
    }
}

fn update(f: *z.Frame, s: *State) void {
    const u: Ui = s.ui_host.begin(f);
    const is_on_panel: bool = u.wantCaptureMouse();
    readKeys(f, s);
    readPaste(f, s);
    readPointer(f, s, is_on_panel);
    showInterface(f, u, s);
    advance(f, s);
    drawLife(f, s);

    z.beginDrawing(f.gl);
    defer z.endDrawing(f.gl);
    s.canvas.draw(f);
    drawBrush(f, s, is_on_panel);
    s.ui_host.render(f);
}

pub const app: z.AppSpec(State) = .{
    .memory = .managed,
    .manages_own_frame = true,
    .config = .{
        .window = .{
            .title = "zimr - particle life",
            .width = 960,
            .height = 600,
            .scale_mode = .responsive,
        },
        // On a faster display too: the time goes to the steps, not to more pictures.
        .max_frames_per_second = z.FastestClock.frames_per_second,
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
};
