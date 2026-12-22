//! import_map - zimr's source, drawn by zimr: every module of `src/` a box, as large as its code, set above what it
//! imports. The colours go from the foundations, blue, to what is built on everything else, red.
//!
//! Drag to pan, scroll or pinch to zoom. The module under the pointer - or the last one tapped - lights up what it
//! imports in blue and what imports it in orange, brighter where the import is its own, dimmer where it goes through
//! others; the panel says what the module is. Its main symbols appear in its box once the box is large enough.
//!
//! The graph is `graph.zon`, written with the readme's pictures by `zig build dag-png` (`tools/dag_png.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const splitScalar = std.mem.splitScalar;
const z = @import("zimr");
const zm = @import("zm");

const Color = zm.Color;
const Rectangle = z.Rectangle;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const clamp = zm.clamp;
const floori = zm.floori;
const length = zm.length;
const lerp = zm.lerp;
const splat2 = zm.splat2;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// One module, as `tools/dag_png.zig` writes it: its place in the map, and its imports as places in the list.
const Module = struct {
    name: []const u8,
    lines: usize,
    /// How many layers of imports it stands on: 0 for a foundation.
    level: u32,
    center: Vec2,
    size: Vec2,
    /// Everything it imports, and the part of it drawn as lines: an import that another import brings is left out.
    imports: []const u32,
    drawn: []const u32,
    /// Its main symbols, '|' between lines.
    holds: []const u8,
    about: []const u8,
};

const Graph = struct { extent: Vec2, modules: []const Module };

const graph: Graph = @import("graph.zon");
const module_count: usize = graph.modules.len;
const highest_level: f32 = highest: {
    var highest: u32 = 0;
    for (graph.modules) |module| {
        highest = @max(highest, module.level);
    }
    break :highest _f32(highest);
};

const background: Color = .{ .r = 10, .g = 10, .b = 10, .a = 255 };
const ink: Color = .{ .r = 232, .g = 232, .b = 232, .a = 255 };
const imported_color: Color = .{ .r = 96, .g = 165, .b = 250, .a = 255 };
const importer_color: Color = .{ .r = 251, .g = 146, .b = 60, .a = 255 };

/// The most and the least the map is magnified, in logical pixels to one of its units.
const largest_zoom: f32 = 2.0;
const smallest_zoom: f32 = 0.02;
/// How much one notch of the wheel zooms.
const wheel_step: f32 = 1.15;
/// A press that moves less than this, in logical pixels, is a tap: it picks a module.
const tap_distance: f32 = 6.0;
/// Text is drawn from this size up, in logical pixels.
const smallest_text: f32 = 6.5;

/// What the module in focus has to do with another: whether that one is imported, or imports it, and whether by itself
/// or through others.
const Tie = enum { none, imports_it, imports_it_through_others, imported, imported_through_others };

const State = struct {
    font: z.Font,
    ui_host: z.UiHost,
    gestures: z.GesturesState = .{},
    /// The map's point at the window's centre, and logical pixels to one of its units.
    center: Vec2 = graph.extent / splat2(2.0),
    zoom: f32 = 0.2,
    /// False until the reader moves the map: until then it is kept fitted to the window.
    has_moved: bool = false,
    /// Where the pointer went down, and the map's point under it then; null while it is up.
    press: ?struct { at: Vec2, grabbed: Vec2 } = null,
    /// The module tapped last, which stays in focus while the pointer is over none.
    picked: ?usize = null,
    focus: ?usize = null,
    /// Each module's tie to the one in focus.
    ties: [module_count]Tie = @splat(.none),
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 40);
    s.* = .{ .font = font, .ui_host = z.UiHost.init(gpa, font) };
}

fn deinit(gpa: Allocator, s: *State) void {
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

// ---- The graph ----

/// Marks every module reached from `from` along its imports, `from` left out.
fn markImported(from: usize, reached: *[module_count]bool) void {
    for (graph.modules[from].imports) |imported| {
        if (!reached[imported]) {
            reached[imported] = true;
            markImported(imported, reached);
        }
    }
}

fn importsDirectly(importer: usize, imported: usize) bool {
    for (graph.modules[importer].imports) |candidate| {
        if (candidate == imported) {
            return true;
        }
    }
    return false;
}

/// Every module's tie to `focus`.
fn tiesTo(focus: usize) [module_count]Tie {
    var is_below: [module_count]bool = @splat(false);
    markImported(focus, &is_below);
    var ties: [module_count]Tie = @splat(.none);
    for (&ties, 0..) |*tie, index| {
        if (is_below[index]) {
            tie.* = if (importsDirectly(focus, index)) .imported else .imported_through_others;
            continue;
        }
        var is_below_other: [module_count]bool = @splat(false);
        markImported(index, &is_below_other);
        if (is_below_other[focus]) {
            tie.* = if (importsDirectly(index, focus)) .imports_it else .imports_it_through_others;
        }
    }
    return ties;
}

// ---- The view ----

fn toScreen(f: *const z.Frame, s: *const State, point: Vec2) Vec2 {
    const middle: Vec2 = .{ f.window.widthf() / 2.0, f.window.heightf() / 2.0 };
    return middle + (point - s.center) * splat2(s.zoom);
}

fn toMap(f: *const z.Frame, s: *const State, point: Vec2) Vec2 {
    const middle: Vec2 = .{ f.window.widthf() / 2.0, f.window.heightf() / 2.0 };
    return s.center + (point - middle) / splat2(s.zoom);
}

/// Zooms by `factor` about `fixed`, a point of the window that stays over the same point of the map.
fn zoomAbout(f: *const z.Frame, s: *State, fixed: Vec2, factor: f32) void {
    const held: Vec2 = toMap(f, s, fixed);
    s.zoom = clamp(s.zoom * factor, smallest_zoom, largest_zoom);
    s.center += held - toMap(f, s, fixed);
    s.has_moved = true;
}

/// The module whose box holds `point` of the window.
fn moduleAt(f: *const z.Frame, s: *const State, point: Vec2) ?usize {
    const on_map: Vec2 = toMap(f, s, point);
    for (graph.modules, 0..) |module, index| {
        const away: Vec2 = @abs(on_map - module.center);
        const is_inside: bool = away[0] <= module.size[0] / 2.0 and away[1] <= module.size[1] / 2.0;
        if (is_inside) {
            return index;
        }
    }
    return null;
}

fn readPointer(f: *z.Frame, s: *State) void {
    z.updateGestures(&s.gestures, f.input, f.time);
    const is_pinching: bool = z.getTouchPointCount(f.input) >= 2;
    if (is_pinching) {
        s.press = null;
        const factor: f32 = z.getGesturePinchScale(&s.gestures);
        if (factor > 0) {
            zoomAbout(f, s, z.getGesturePinchMid(&s.gestures), factor);
        }
        s.center -= z.getGesturePinchMidDelta(&s.gestures) / splat2(s.zoom);
        return;
    }
    const pointer: Vec2 = z.getMousePosition(f.input);
    const wheel: f32 = z.getMouseWheelMove(f.input);
    if (wheel != 0) {
        zoomAbout(f, s, pointer, if (wheel > 0) wheel_step else 1.0 / wheel_step);
    }

    // A press begins on its edge, so that a tap that came and went between two frames counts too.
    if (z.isMouseButtonPressed(f.input, .left)) {
        s.press = .{ .at = pointer, .grabbed = toMap(f, s, pointer) };
    }
    const is_down: bool = z.isMouseButtonDown(f.input, .left);
    if (s.press) |press| {
        const has_dragged: bool = length(pointer - press.at) > tap_distance;
        if (!is_down) {
            if (!has_dragged) {
                s.picked = moduleAt(f, s, press.at);
            }
            s.press = null;
        } else if (has_dragged or s.has_moved) {
            s.center += press.grabbed - toMap(f, s, pointer);
            s.has_moved = true;
        }
    }

    const is_hovering: bool = z.pointerKind(f.input) == .mouse;
    const hovered: ?usize = if (is_hovering) moduleAt(f, s, pointer) else null;
    const focus: ?usize = hovered orelse s.picked;
    if (focus != s.focus) {
        s.focus = focus;
        s.ties = if (focus) |index| tiesTo(index) else @splat(.none);
    }
}

// ---- The picture ----

fn mixed(from: Color, to: Color, share: f32) Color {
    return .{
        .r = @round(lerp(_f32(from.r), _f32(to.r), share)),
        .g = @round(lerp(_f32(from.g), _f32(to.g), share)),
        .b = @round(lerp(_f32(from.b), _f32(to.b), share)),
        .a = 255,
    };
}

/// The pictures' ramp: indigo for a foundation, through blue, green and yellow, to red at the top.
fn levelColor(level: u32) Color {
    const stops = [_]Color{
        .{ .r = 74, .g = 80, .b = 190, .a = 255 },   .{ .r = 69, .g = 117, .b = 180, .a = 255 },
        .{ .r = 116, .g = 173, .b = 209, .a = 255 }, .{ .r = 150, .g = 191, .b = 150, .a = 255 },
        .{ .r = 224, .g = 221, .b = 128, .a = 255 }, .{ .r = 253, .g = 174, .b = 97, .a = 255 },
        .{ .r = 240, .g = 110, .b = 70, .a = 255 },
    };
    const along: f32 = _f32(level) / highest_level * _f32(stops.len - 1);
    const stop: usize = @min(floori(usize, along), stops.len - 2);
    return mixed(stops[stop], stops[stop + 1], along - _f32(stop));
}

fn boxColor(s: *const State, index: usize) Color {
    const own: Color = levelColor(graph.modules[index].level);
    const focus: usize = s.focus orelse return own;
    if (index == focus) {
        return ink;
    }
    return switch (s.ties[index]) {
        .none => mixed(own, background, 0.82),
        .imported => imported_color,
        .imported_through_others => mixed(imported_color, background, 0.55),
        .imports_it => importer_color,
        .imports_it_through_others => mixed(importer_color, background, 0.55),
    };
}

fn drawEdge(
    f: *z.Frame,
    s: *const State,
    importer: usize,
    imported: usize,
    color: Color,
    thickness: f32,
) void {
    const above: Module = graph.modules[importer];
    const below: Module = graph.modules[imported];
    const from: Vec2 = toScreen(f, s, above.center + Vec2{ 0, above.size[1] / 2.0 });
    const to: Vec2 = toScreen(f, s, below.center - Vec2{ 0, below.size[1] / 2.0 });
    f.gl.line(from, to, .{ .color = color, .thickness = thickness });
}

fn drawEdges(f: *z.Frame, s: *const State) void {
    for (graph.modules, 0..) |module, importer| {
        const own: Color = levelColor(module.level);
        for (module.drawn) |imported| {
            const share: f32 = if (s.focus == null) 0.45 else 0.86;
            drawEdge(f, s, importer, imported, mixed(own, background, share), 1.0);
        }
    }
    // The focus's own imports and importers on top, whether or not the picture draws those lines.
    const focus: usize = s.focus orelse return;
    for (graph.modules[focus].imports) |imported| {
        drawEdge(f, s, focus, imported, imported_color, 1.5);
    }
    for (s.ties, 0..) |tie, index| {
        if (tie == .imports_it) {
            drawEdge(f, s, index, focus, importer_color, 1.5);
        }
    }
}

fn drawCentered(
    f: *z.Frame,
    s: *const State,
    middle: Vec2,
    words: []const u8,
    size: f32,
    color: Color,
) void {
    const extent: Vec2 = z.measureText(s.font, words, size);
    f.gl.text(middle - extent / splat2(2.0), words, .{ .size = size, .color = color, .font = &s.font });
}

/// A module's name in its box, on one line or a word to a line, whichever is larger; under it, once there is room, its
/// main symbols.
fn drawWords(
    f: *z.Frame,
    s: *const State,
    module: Module,
    box: Rectangle,
    color: Color,
) void {
    var word_count: f32 = 0;
    var widest_word: f32 = 0;
    var words: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, module.name, '_');
    while (words.next()) |word| {
        word_count += 1;
        widest_word = @max(widest_word, z.measureText(s.font, word, 1.0)[0]);
    }
    const shows_symbols: bool = module.holds.len > 0 and box.height > 110.0;
    const name_height: f32 = if (shows_symbols) box.height * 0.34 else box.height * 0.86;
    const name_width: f32 = z.measureText(s.font, module.name, 1.0)[0];
    const on_one_line: f32 = @min(box.width * 0.9 / name_width, name_height);
    const by_word: f32 = @min(box.width * 0.9 / widest_word, name_height / word_count);
    const largest_text: f32 = 40.0;
    const larger: f32 = @max(on_one_line, by_word);
    const size: f32 = @min(larger, largest_text);
    if (size < smallest_text) {
        return;
    }
    const is_by_word: bool = by_word > on_one_line;
    const line_count: f32 = if (is_by_word) word_count else 1.0;
    const middle: f32 = box.x + box.width / 2.0;
    var y: f32 = box.y + size / 2.0;
    y += if (shows_symbols) box.height * 0.06 else (box.height - line_count * size) / 2.0;
    // No name holds a zero byte: split at one, it stays whole.
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, module.name, if (is_by_word) '_' else 0);
    while (lines.next()) |line| : (y += size) {
        drawCentered(f, s, .{ middle, y }, line, size, color);
    }
    if (!shows_symbols) {
        return;
    }
    const symbol_size: f32 = clamp(box.height * 0.075, 9.0, 18.0);
    y += symbol_size * 0.5;
    var symbols: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, module.holds, '|');
    while (symbols.next()) |line| : (y += symbol_size * 1.3) {
        const is_past_the_box: bool = y + symbol_size > box.y + box.height;
        if (is_past_the_box) {
            return;
        }
        const fitted: f32 = @min(symbol_size, box.width * 0.94 / @max(z.measureText(s.font, line, 1.0)[0], 0.01));
        if (fitted >= smallest_text) {
            drawCentered(f, s, .{ middle, y }, line, fitted, color);
        }
    }
}

fn drawBoxes(f: *z.Frame, s: *const State) void {
    for (graph.modules, 0..) |module, index| {
        const corner: Vec2 = toScreen(f, s, module.center - module.size / splat2(2.0));
        const box: Rectangle = .{
            .x = corner[0],
            .y = corner[1],
            .width = module.size[0] * s.zoom,
            .height = module.size[1] * s.zoom,
        };
        const is_on_screen: bool = box.x < f.window.widthf() and box.x + box.width > 0 and
            box.y < f.window.heightf() and box.y + box.height > 0;
        if (!is_on_screen) {
            continue;
        }
        const color: Color = boxColor(s, index);
        f.gl.rect(box, .{ .color = color });
        const brightness: f32 = 0.299 * _f32(color.r) + 0.587 * _f32(color.g) + 0.114 * _f32(color.b);
        const is_faint: bool = s.focus != null and s.focus != index and s.ties[index] == .none;
        const words_color: Color = if (is_faint)
            mixed(ink, background, 0.7)
        else if (brightness > 140.0)
            background
        else
            ink;
        drawWords(f, s, module, box, words_color);
    }
}

/// How many modules have either of these ties to the focus.
fn countOf(s: *const State, direct: Tie, indirect: Tie) usize {
    var count: usize = 0;
    for (s.ties) |tie| {
        count += if (tie == direct or tie == indirect) 1 else 0;
    }
    return count;
}

/// The top right corner, which the map leaves empty: what the module in focus is, or how to put one there. Nothing in
/// it can be clicked, so it takes no pointer from the map.
fn drawPanel(f: *z.Frame, s: *State) void {
    const u: z.ui.Ui = s.ui_host.begin(f);
    const window_width: f32 = f.window.widthf();
    const is_narrow: bool = z.ui.Ui.isNarrow(window_width);
    const panel_width: f32 = if (is_narrow) window_width - 16.0 else @min(400.0, window_width * 0.44);
    const font_size: f32 = u.scaleToViewport(panel_width, if (is_narrow) 42.0 else 40.0);
    u.setNextWindowPos(.{ window_width - panel_width - 8.0, 8.0 }, .{});
    u.setNextWindowSize(.{ panel_width, font_size * 12.5 }, .{});
    const flags: z.ui.WindowFlags = .{ .no_move = true, .no_resize = true, .no_title_bar = true };
    if (s.focus) |index| {
        if (u.window("module", .{ .flags = flags })) |window| {
            defer window.close();
            const module: Module = graph.modules[index];
            u.text("{s} - {d} lines", .{ module.name, module.lines });
            const imported: usize = countOf(s, .imported, .imported_through_others);
            const importers: usize = countOf(s, .imports_it, .imports_it_through_others);
            u.textColored(imported_color, "imports {d}, {d} in all", .{ module.imports.len, imported });
            const own_importers: usize = countOf(s, .imports_it, .imports_it);
            u.textColored(importer_color, "imported by {d}, {d} in all", .{ own_importers, importers });
            u.separator();
            u.textWrapped("{s}", .{module.about});
        }
    }
    s.ui_host.render(f);
    if (s.focus == null) {
        const hints = [_][]const u8{ "point at a module, or tap it", "drag to pan, scroll or pinch to zoom" };
        for (hints, 0..) |hint, line| {
            const width: f32 = z.measureText(s.font, hint, font_size)[0];
            f.gl.text(.{ window_width - width - 14.0, 14.0 + _f32(line) * font_size * 1.5 }, hint, .{
                .size = font_size,
                .color = mixed(ink, background, 0.35),
                .font = &s.font,
            });
        }
    }
}

fn update(f: *z.Frame, s: *State) void {
    if (!s.has_moved) {
        const window: Vec2 = .{ f.window.widthf(), f.window.heightf() };
        const fitting: Vec2 = window / graph.extent;
        s.zoom = @min(fitting[0], fitting[1]);
        s.center = graph.extent / splat2(2.0);
    }
    readPointer(f, s);

    z.clearViewport(f, background);
    drawEdges(f, s);
    drawBoxes(f, s);
    drawPanel(f, s);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - the import map",
            .width = 1100,
            .height = 760,
            .scale_mode = .responsive,
            .depth_format = null,
        },
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
    .memory = .managed,
};
