//! particle_life_3d - particle life in a room: the kinds, the rules and the law of the flat world, felt from all sides.
//!
//! It is drawn as space is. Who hardly moves is dust, a faint light one looks through. Who goes somewhere is solid and
//! lit by a sun, and where it pushes from behind, it burns. So what one sees first is what travels: the ships.
//!
//! The particles live on the GPU (`life_kernels_3d.zig`), which also puts them in order for every picture, from the
//! back to the front. The rules, their panel and the text one sends to a friend are `particle_life`'s own.
//!
//! One finger, or the left button, turns the view. Two fingers, or the wheel, go nearer and farther. Two fingers, or
//! the right button, move it. Space stops the time and not the view, N brings new rules, R starts over.
const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const Ui = z.ui_real.Ui;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cross = zm.cross;
const dot3 = zm.dot3;
const exp2 = zm.exp2;
const log2 = zm.log2;
const normalize3 = zm.normalize3;
const pi = zm.pi;
const splat = zm.splat;
const tanTurns = zm.tanTurns;
const flat = @import("particle_life");
const life = flat.life_kernels_3d;
const life_panel = flat.life_panel;
const Change = life_panel.Change;
const life_rules = flat.life_rules;
const life_settings = flat.life_settings;
const life_settings_3d = flat.life_settings_3d;
const Settings = life_settings_3d.Settings;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const Pipe = z.Compute(life);
/// Each kernel's program, as the build made it from `life_kernels_3d.zig`.
const kernel_programs: [life.kernels.len]Pipe.KernelWgsl = blk: {
    var programs: [life.kernels.len]Pipe.KernelWgsl = undefined;
    for (life.kernels, &programs) |name, *program| {
        program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk programs;
};

const ball_io = @import("life_ball_vs_io.zig");
const Balls = z.DrawStorage(ball_io);

const star_count: u32 = 6000;
/// The way to the sun: from above, and a little from the side.
const sun: Vec = .{ 0.50, 0.75, 0.43, 0 };
/// How much of the space one sees from top to bottom, in degrees.
const view_angle: f32 = 50;
/// How large a particle is drawn, in reaches: two that touch are about as close as a creature packs them.
const usual_radius: f32 = 0.075;

const State = struct {
    /// To read a pasted text with.
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    balls: Balls,
    canvas: z.LightCanvas,
    /// Room for every particle, to fill before an upload.
    scratch: []Vec,
    settings: Settings = .{},
    /// The room's size, in reaches, and the grid over it.
    room: Vec = .{ 1, 1, 1, 1 },
    layout: k.room_grid.Layout = undefined,
    /// A life has no right speed: a frame has as many steps as the machine can take. But no more than three, unless
    /// one asks for more: the ships would cross the picture before one sees them.
    clock: z.FastestClock = .{ .most_steps = 3 },
    pace: z.Pace = .{},
    camera: z.OrbitCamera = .{},
    panel: life_panel.Panel = .{
        .colorOf = ball_io.colorOf,
        .lively_seeds = &life_rules.lively_seeds_3d,
        .hint = "drag to turn, pinch to go nearer",
    },
    times: life_panel.Times(&life.kernels) = .{},
};

fn deinit(gpa: Allocator, s: *State) void {
    s.canvas.deinit();
    s.balls.deinit();
    s.pipe.deinit();
    s.ui_host.deinit();
    gpa.free(s.scratch);
    z.unloadFont(gpa, s.font);
}

fn windowOf(f: *const z.Frame) Vec2 {
    return .{ f.window.widthf(), f.window.heightf() };
}

/// Half the picture's height, at a distance of 1 from the eye.
fn halfHeight() f32 {
    return tanTurns(view_angle / 2 / 360);
}

// ---- The room ----

/// Gives the kernels the feelings of every kind.
fn uploadPairs(s: *State) void {
    s.pipe.upload(.pairs, &life_rules.packTable(s.settings.table()));
}

/// Starts the life of the settings.
fn spawn(s: *State) void {
    const count: u32 = s.settings.physics.count;
    s.room = s.settings.room();
    s.layout = life.layoutOf(count, s.room);
    const list: []Vec = s.scratch[0..count];
    s.settings.scatter(list);
    s.pipe.upload(.bodies, list);
    @memset(list, splat(0));
    s.pipe.upload(.velocity, list);
    s.pipe.upload(.facing, list);
    uploadPairs(s);
    s.clock.startOver();
    // Nobody starts a life to see it stand still.
    s.panel.is_paused = false;
    s.panel.keepChosen(s.settings.rules.kinds);
    // A little nearer than where all of the room would just be seen: one is in it, not before it.
    const whole: f32 = s.room[1] / 2 / halfHeight();
    s.camera = z.OrbitCamera.init(s.room * Vec{ 0.5, 0.5, 0.5, 0 }, 0.8 * whole);
}

/// As many particles as make a window of this size a good sight: 16,384 on a phone, 65,536 on a large screen.
fn usualCount(window: Vec2) u32 {
    // A ship is a reach or two long.
    const pixels_a_reach: f32 = 45;
    const across: f32 = window[0] / pixels_a_reach;
    const up: f32 = window[1] / pixels_a_reach;
    const usual: life_settings_3d.Physics = .{};
    const wanted: f32 = across * up * across * usual.neighbours / (4.0 / 3.0 * pi);
    return @trunc(clamp(exp2(@round(log2(wanted))), 8_192, 65_536));
}

/// Starts over, in a room of about the window's shape.
fn startOver(f: *const z.Frame, s: *State) void {
    const window: Vec2 = windowOf(f);
    s.settings.shape = window[0] / window[1];
    life_settings.keepInRange(&s.settings);
    spawn(s);
}

/// The life one sees first, in as many particles as the window shows well.
fn beginAsAtFirst(f: *const z.Frame, s: *State) void {
    s.settings = .{};
    s.settings.physics.count = usualCount(windowOf(f));
    startOver(f, s);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const pipe: Pipe = try .initGpu(gpa, f.gpu.device, f.gpu.queue, &kernel_programs);
    const balls: Balls = try .init(gpa, f.gpu, .{
        .vertex = @embedFile("life_ball_vs.wgsl"),
        .fragment = @embedFile("life_ball_fs.wgsl"),
        .blend = .premultiplied,
        .color_format = z.LightCanvas.format,
    }, .{
        .bodies = pipe.deviceField(.bodies),
        .velocity = pipe.deviceField(.velocity),
        .facing = pipe.deviceField(.facing),
        .drawn = pipe.deviceField(.places),
    });
    const canvas: z.LightCanvas = try .init(gpa, f);
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .pipe = pipe,
        .balls = balls,
        .canvas = canvas,
        .scratch = try gpa.alloc(Vec, life.most_particles),
    };
    beginAsAtFirst(f, s);
}

/// Does what has to follow from what was changed.
fn follow(f: *const z.Frame, s: *State, change: Change) void {
    switch (change) {
        .nothing => {},
        .pairs => uploadPairs(s),
        .life => spawn(s),
        .world => startOver(f, s),
        .all => beginAsAtFirst(f, s),
    }
}

/// Lets the room live for as many steps as the machine has time for, and puts everybody in order for the picture.
fn advance(f: *z.Frame, s: *State) void {
    const steps: u32 = if (s.panel.is_paused) 0 else s.clock.stepsFor(f.time.raw_delta_time);
    s.pace.count(f.time.raw_delta_time, steps);
    const center: Vec = s.camera.target;
    const look: Vec = normalize3(center - s.camera.eye());
    var params: life.Params = s.settings.params(s.layout);
    params.center_x = center[0];
    params.center_y = center[1];
    params.center_z = center[2];
    params.look_x = look[0];
    params.look_y = look[1];
    params.look_z = look[2];
    const count: u32 = params.count;
    s.pipe.beginBatch(params);
    for (0..steps) |_| {
        s.pipe.run("countCells", count);
        s.pipe.run("sumCells", 1);
        s.pipe.run("placeInCells", count);
        s.pipe.run("gather", count);
        s.pipe.run("live", count);
    }
    s.pipe.run("countSlices", count);
    s.pipe.run("sumSlices", 1);
    s.pipe.run("placeInSlices", count);
    s.pipe.endBatch();
}

// ---- The view ----

/// One finger turns, two go nearer or farther and move. Nobody's hand: the view turns by itself, slowly.
fn moveView(f: *z.Frame, s: *State, is_on_panel: bool) void {
    const farthest: f32 = s.room[1] / 2 / halfHeight() * 1.5;
    _ = s.camera.update(f, is_on_panel, .{ .fovy_deg = view_angle, .min_distance = 2, .max_distance = farthest });
    if (z.isMouseButtonDown(f.input, .left)) {
        if (!is_on_panel) {
            s.panel.hint = "";
        }
    } else {
        s.camera.yaw += s.settings.look.turning / 60 * 2 * pi * f.time.delta_time;
    }
    // One can go on for ever, and the numbers stay small.
    s.camera.target -= s.room * @floor(s.camera.target / s.room);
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

fn drawSpace(f: *z.Frame, s: *State) void {
    const window: Vec2 = windowOf(f);
    const look: life_settings_3d.Look = s.settings.look;
    const camera: z.OrbitCamera = s.camera;
    const toward_eye: Vec = normalize3(camera.eye() - camera.target);
    const right: Vec = normalize3(cross(camera.up, toward_eye));
    const up: Vec = cross(toward_eye, right);
    s.canvas.open(f, .{ .exposure = look.brightness, .glow = look.glow });
    s.balls.draw(f.gl, .{
        .center = camera.target,
        .room = s.room,
        .right = right,
        .up = up,
        .toward_eye = toward_eye,
        .sun = .{ dot3(sun, right), dot3(sun, up), dot3(sun, toward_eye), 0 },
        .zoom = .{ window[1] / window[0] / halfHeight(), 1 / halfHeight() },
        .distance = camera.distance,
        .pixel = 2 * halfHeight() / window[1],
        .kinds = _f32(s.settings.rules.kinds),
        .radius = usual_radius * look.size,
        .slow = look.ship_speed * 0.3,
        .fast = look.ship_speed,
        .dust = look.dust,
        .engine = look.engines,
        .stars = star_count,
        .first_drawn = life.first_drawn,
    }, .{ .corners = 6, .shapes = star_count + s.settings.physics.count });
    s.canvas.close(f);
}

// ---- The panel ----

/// What one plays with most, and first of all how much of the dust one sees.
fn showPlay(u: Ui, s: *State) Change {
    _ = s.panel.slide(u, &s.settings.look, "dust");
    return s.panel.showPlay(u, &s.settings, &s.clock, &.{ 8_192, 16_384, 32_768, 65_536, 131_072 });
}

fn showLook(u: Ui, s: *State) Change {
    inline for (.{ "ship_speed", "engines", "brightness", "glow", "size", "turning" }) |name| {
        _ = s.panel.slide(u, &s.settings.look, name);
    }
    return .nothing;
}

fn showLaws(u: Ui, s: *State) Change {
    const physics: *life_settings_3d.Physics = &s.settings.physics;
    inline for (.{ "strength", "core_push", "glide", "top_speed" }) |name| {
        _ = s.panel.slide(u, physics, name);
    }
    const change: Change = if (s.panel.slide(u, physics, "neighbours")) .life else .nothing;
    return change.also(if (s.panel.slide(u, &s.settings.rules, "variety")) .pairs else .nothing);
}

/// What is wanted now and then, and at last what the machine has to do for all this.
fn showMore(u: Ui, s: *State) Change {
    const change: Change = s.panel.showMore(u, &s.settings);
    u.text("{d:.0} steps a second, {d} a frame", .{ s.pace.steps_per_second, s.clock.steps });
    u.text("{d} x {d} x {d} cells", .{ s.layout.columns, s.layout.rows, s.layout.layers });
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
    moveView(f, s, is_on_panel);
    follow(f, s, showInterface(f, u, s));
    advance(f, s);
    drawSpace(f, s);

    z.beginDrawing(f.gl);
    defer z.endDrawing(f.gl);
    s.canvas.draw(f);
    s.ui_host.render(f);
}

pub const app: z.AppSpec(State) = .{
    .memory = .managed,
    .manages_own_frame = true,
    .config = .{
        .window = .{
            .title = "zimr - particle life 3D",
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
