//! molecule_life - particle_life where the atoms are little pairs: a molecule is two particles of kinds a and b (the
//! same kind twice when a is b), placed `bond_length` apart when the world begins, and the two never feel each other.
//! The kind rules hold between particles of different molecules as they always did.
//!
//! There is one molecule for each pair of kinds turned on in the panel's table (its lower triangle, the diagonal
//! included): a tap there adds a molecule or takes one away, and the world begins again. Every molecule lives on the
//! GPU (`molecule_life_kernels.zig`), by rules drawn from a seed (`life_rules.zig`), and is drawn straight from its
//! buffers (`z.DrawStorage`): a position never visits the processor. What makes a life what it is fits in one line of
//! text (`life_settings.zig`).
//!
//! The left button, or one finger, is the brush: it pulls, pushes, stirs or paints. The wheel zooms, the right button
//! drags the view, and two fingers do both. Space stops the time, N brings new rules, R starts over. New rules are the
//! next of `life_rules.lively_seeds`.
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
const life = @import("molecule_life_kernels.zig");
pub const life_panel = @import("life_panel.zig");
const Change = life_panel.Change;
pub const life_rules = @import("life_rules.zig");
const Range = life_rules.Range;
pub const life_settings = @import("life_settings.zig");
const Settings = life_settings.Settings;
const step_seconds = life_settings.step_seconds;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const Pipe = z.Compute(life);
/// Each kernel's program, as the build made it from `molecule_life_kernels.zig`.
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
        pub const radius: Range = .{ 20, 300, "how wide your finger is" };
        pub const strength: Range = .{ 0, 600, "how hard your finger pulls" };
    };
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
    /// What the window shows of the world.
    view: Camera2D = .{},
    gestures: z.GesturesState = .{},
    /// Two fingers were down, and one still is: it does nothing until it has left.
    has_pinched: bool = false,
    brush: Brush = .{},
    panel: life_panel.Panel = .{
        .colorOf = light_io.colorOf,
        .lively_seeds = &life_rules.lively_seeds,
        .hint = "drag to pull, pinch to go nearer",
    },
    times: life_panel.Times(&life.kernels) = .{},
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
    s.pipe.upload(.pairs, &life_rules.packTable(s.settings.table()));
}

/// Starts the life of the settings: many molecules of each pair of kinds it has on, two particles each.
fn spawn(f: *const z.Frame, s: *State) void {
    const count: u32 = s.settings.particleCount();
    const kinds: u32 = s.settings.rules.kinds;
    s.world = s.settings.world();
    s.layout = life.layoutOf(count, s.world);
    const bodies: []Vec = s.scratch[0..count];
    s.settings.scatter(bodies);
    // With every molecule turned off there is nobody to put in the world; the kernels are not run for nobody.
    if (count > 0) {
        s.pipe.upload(.bodies, bodies);
        const at_rest: []Vec2 = @ptrCast(s.scratch);
        @memset(at_rest[0..count], .{ 0, 0 });
        s.pipe.upload(.velocity, at_rest[0..count]);
    }
    uploadPairs(s);
    s.clock.startOver();
    // Nobody starts a life to see it stand still.
    s.panel.is_paused = false;
    s.brush.kind = @min(s.brush.kind, kinds - 1);
    s.panel.keepChosen(kinds);
    // All of the world, or as much as the window's shape lets one see without an end of it.
    const window: Vec2 = windowOf(f);
    s.view = .{
        .target = s.world * splat2(0.5),
        .offset = window * splat2(0.5),
        .zoom = farthestZoom(s.world, window),
    };
}

/// Starts over, in a world of the window's shape.
fn startOver(f: *const z.Frame, s: *State) void {
    const window: Vec2 = windowOf(f);
    s.settings.shape = window[0] / window[1];
    life_settings.keepInRange(&s.settings);
    spawn(f, s);
}

/// How many of the pairs of kinds make molecules at first, chosen at random out of the lower triangle.
const first_molecule_kinds: u32 = 10;

/// As many particles as make a window of this size a good sight: 16,384 on a phone, 65,536 on a large screen.
fn usualCount(window: Vec2) u32 {
    // A creature is one or two reaches wide.
    const pixels_a_reach: f32 = 45;
    const area: f32 = window[0] * window[1] / (pixels_a_reach * pixels_a_reach);
    const usual: life_settings.Physics = .{};
    const wanted: f32 = area * usual.neighbours / pi;
    return @trunc(clamp(exp2(@round(log2(wanted))), 4_096, 65_536));
}

/// The life one sees first: ten of the pairs of the six kinds it begins with, chosen at random from the seed, make
/// many molecules each, in as many particles as the window shows well.
fn beginAsAtFirst(f: *const z.Frame, s: *State) void {
    s.settings = .{};
    s.settings.physics.count = usualCount(windowOf(f));
    s.settings.chooseMolecules(first_molecule_kinds, @as(u64, s.settings.rules.seed) + 1);
    startOver(f, s);
}

/// Does what has to follow from what was changed.
fn follow(f: *const z.Frame, s: *State, change: Change) void {
    switch (change) {
        .nothing => {},
        .pairs => uploadPairs(s),
        .life => spawn(f, s),
        .world => startOver(f, s),
        .all => beginAsAtFirst(f, s),
    }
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
    const steps: u32 = if (s.panel.is_paused) 0 else s.clock.stepsFor(f.time.raw_delta_time);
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
    // No molecule, no particle: there is nothing to run the kernels over (and a run of none is no run at all).
    if (count == 0) {
        return;
    }
    s.pipe.beginBatch(params);
    for (0..steps) |_| {
        s.pipe.run("countCells", count);
        s.pipe.run("sumCells", 1);
        s.pipe.run("placeInCells", count);
        s.pipe.run("gather", count);
        s.pipe.run("link", count);
        s.pipe.run("live", count);
        // One thread for each molecule, so each reads and writes only its own two bodies.
        s.pipe.run("bond", count / 2);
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
            s.panel.hint = "";
        }
    }
    // The window may have grown.
    zoomView(s, window, s.view.offset, 1);
    // One can go on for ever, and the numbers stay small.
    s.view.target -= s.world * @floor(s.view.target / s.world);
}

fn readKeys(f: *z.Frame, s: *State) Change {
    if (z.isKeyPressed(f.input, .space)) {
        s.panel.is_paused = !s.panel.is_paused;
    }
    if (z.isKeyPressed(f.input, .r)) {
        return .world;
    }
    if (z.isKeyPressed(f.input, .n)) {
        return s.panel.newRules(&s.settings, 1);
    }
    return .nothing;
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
        .seconds = if (s.panel.is_paused) f.time.delta_time else _f32(s.clock.steps) * step_seconds,
    });
    s.lights.draw(f.gl, .{
        .center = s.view.target,
        .world = s.world,
        .scale = splat2(2 * s.view.zoom) / window,
        .half_light = splat2(2 * drawn_radius) / window,
        .brightness = share * share,
        .kinds = _f32(settings.rules.kinds),
    }, .{ .corners = 6, .shapes = settings.particleCount() });
    s.canvas.close(f);
}

/// A ring where the brush is, or would be.
fn drawBrush(f: *z.Frame, s: *const State, is_on_panel: bool) void {
    const is_touching: bool = s.brush.touch != null;
    const is_hovering: bool = z.pointerKind(f.input) == .mouse and !is_on_panel;
    if (!is_touching and !is_hovering) {
        return;
    }
    var color: Color = if (s.brush.tool == .paint)
        s.panel.kindColor(s.brush.kind, s.settings.rules.kinds)
    else
        .{ .r = 255, .g = 255, .b = 255, .a = 255 };
    color.a = if (is_touching) 200 else 60;
    f.gl.circle(z.getMousePosition(f.input), s.brush.radius, .{ .color = color, .outline = 1.5, .segments = 96 });
}

// ---- The panel ----

/// A button for each kind the brush can paint with, in its colour, and a frame around the chosen one.
fn showPaints(u: Ui, s: *State) void {
    for (0..s.settings.rules.kinds) |index| {
        const kind: u32 = @intCast(index);
        const color: Vec = light_io.colorOf(_f32(kind), _f32(s.settings.rules.kinds));
        u.pushIdInt(kind);
        const swatch: [3]f32 = .{ color[0], color[1], color[2] };
        if (u.colorButton("kind", &swatch, splat2(life_panel.rowHeight(u)))) {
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

/// What one plays with most, and first of all what a finger does.
fn showPlay(u: Ui, s: *State) Change {
    s.panel.chooseOf(u, "brush", &s.brush.tool, "what your finger does to them");
    if (s.brush.tool == .paint) {
        showPaints(u, s);
    }
    return s.panel.showPlay(u, &s.settings, &s.clock, &.{ 4_096, 16_384, 32_768, 65_536, 262_144 });
}

fn showLook(u: Ui, s: *State) Change {
    inline for (.{ "brightness", "size", "glow", "trail" }) |name| {
        _ = s.panel.slide(u, &s.settings.look, name);
    }
    return .nothing;
}

fn showLaws(u: Ui, s: *State) Change {
    const physics: *life_settings.Physics = &s.settings.physics;
    inline for (.{ "strength", "core_push", "glide" }) |name| {
        _ = s.panel.slide(u, physics, name);
    }
    var change: Change = if (s.panel.slide(u, physics, "neighbours")) .life else .nothing;
    if (s.panel.slide(u, &s.settings.rules, "variety")) {
        change = change.also(.pairs);
    }
    u.separatorText("the brush");
    u.pushId("brush");
    defer u.popId();
    inline for (.{ "radius", "strength" }) |name| {
        _ = s.panel.slide(u, &s.brush, name);
    }
    return change;
}

/// What is wanted now and then, and at last what the machine has to do for all this.
fn showMore(u: Ui, s: *State) Change {
    const change: Change = s.panel.showMore(u, &s.settings);
    u.text("{d:.0} steps a second, {d} a frame", .{ s.pace.steps_per_second, s.clock.steps });
    u.text("{d} x {d} cells", .{ s.layout.columns, s.layout.rows });
    s.times.show(u, &s.pipe, s.pace);
    return change;
}

/// The bar, and the panel if it is open. What has to follow from what was changed in them.
fn showInterface(f: *z.Frame, u: Ui, s: *State) Change {
    const panel: *life_panel.Panel = &s.panel;
    life_panel.setStyle(f, u);
    const change: Change = panel.showBar(f, u, &s.settings, s.pace, s.clock.steps);
    const opened: life_panel.Panel.Opened = panel.open(f, u) orelse return change;
    defer opened.close();
    return change.also(switch (panel.part) {
        .play => showPlay(u, s),
        .likes => panel.showLikes(f, u, &s.settings),
        .look => showLook(u, s),
        .laws => showLaws(u, s),
        .more => showMore(u, s),
    });
}

fn update(f: *z.Frame, s: *State) void {
    const u: Ui = s.ui_host.begin(f);
    const is_on_panel: bool = u.wantCaptureMouse();
    follow(f, s, readKeys(f, s));
    follow(f, s, s.panel.readPaste(f, s.gpa, &s.settings));
    readPointer(f, s, is_on_panel);
    follow(f, s, showInterface(f, u, s));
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
            .title = "zimr - molecule life",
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
