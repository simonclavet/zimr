//! fluid_sort - a fluid of 20,000 particles on the GPU. The kernels are in `sort_kernels.zig`, which explains the step;
//! here are its clock, the pointer, the panel and the picture. The discs are drawn straight from the kernels' buffers
//! (`z.FluidDiscs`): a position never visits the processor.
//!
//! Drag to push the fluid; hold shift, or tick "attract", to pull it. On a phone, "phone gravity" makes the fluid feel
//! how the phone is held.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const z = @import("zimr");
const Ui = z.ui_real.Ui;
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const length = zm.length;
const splat2 = zm.splat2;
const cosTurns = zm.cosTurns;
const sinTurns = zm.sinTurns;
const _f64 = zm._f64;
const fk = @import("sort_kernels.zig");

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

const Pipe = z.Compute(fk);
/// Each kernel's program, as the build made it from `sort_kernels.zig`.
const kernel_programs: [fk.kernels.len]Pipe.KernelWgsl = blk: {
    var programs: [fk.kernels.len]Pipe.KernelWgsl = undefined;
    for (fk.kernels, &programs) |name, *program| {
        program.* = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk programs;
};

/// Everything the panel can turn. The defaults are what `DEFAULTS` brings back.
const Knobs = struct {
    count: u32 = fk.num_particles,
    speed: f32 = 1,
    /// From meters per second squared, as a phone measures them, to pixels per step squared.
    gravity: f32 = 0.0099,
    phone_gravity: bool = false,
    viscosity: f32 = 0.017,
    rest_density: f32 = 15.39,
    far_stiffness: f32 = 0.009,
    near_stiffness: f32 = 0.028,
    wall_stop: f32 = 1,
    wall_friction: f32 = 0,
    attract: bool = false,
};

/// How fast the frames and the steps come, over the last half second: numbers one can read, not the flicker of each
/// frame.
const Pace = struct {
    frames_per_second: f32 = 0,
    steps_per_second: f32 = 0,
    seconds: f32 = 0,
    frames: u32 = 0,
    steps: u32 = 0,

    fn count(pace: *Pace, delta_time: f32, steps: u32) void {
        pace.seconds += delta_time;
        pace.frames += 1;
        pace.steps += steps;
        if (pace.seconds >= 0.5) {
            pace.frames_per_second = _f32(pace.frames) / pace.seconds;
            pace.steps_per_second = _f32(pace.steps) / pace.seconds;
            pace.seconds = 0;
            pace.frames = 0;
            pace.steps = 0;
        }
    }
};

/// What the diagnostics show, measured twice a second while they are open.
const Report = struct {
    mean_density: Vec2 = .{ 0, 0 },
    mean_speed: f32 = 0,
    lowest: Vec2 = .{ 0, 0 },
    highest: Vec2 = .{ 0, 0 },
    /// Particles whose position is no longer a number.
    lost: u32 = 0,
    fullest_cell: u32 = 0,
    /// The GPU's time for one run of each kernel, in microseconds, where the machine tells it.
    kernel_microseconds: [fk.kernels.len]f64 = @splat(0),
};

const State = struct {
    font: z.Font,
    pipe: Pipe,
    /// The same kernels, run as plain Zig on the processor: one source for both.
    twin: Pipe,
    runs_on_twin: bool = false,
    discs: z.FluidDiscs,
    ui_host: z.UiHost,
    /// Room for one buffer's worth of particles, to fill before an upload.
    scratch: []Vec2,
    /// 180 steps a second. A machine too slow for four of them a frame shows the fluid slower, not the page.
    clock: z.FixedClock = .{ .step_seconds = 1.0 / 180.0, .most_steps = 4 },
    knobs: Knobs = .{},
    is_paused: bool = false,
    pace: Pace = .{},
    report: Report = .{},
    gravity: Vec2 = .{ 0, 0 },
    frame_count: u32 = 0,
    // What is open. The panel starts closed: the fluid has the screen to itself.
    shows_panel: bool = false,
    shows_advanced: bool = false,
    shows_diagnostics: bool = false,

    /// The kernels in use: the GPU's or the processor's.
    fn activePipe(s: *State) *Pipe {
        return if (s.runs_on_twin) &s.twin else &s.pipe;
    }
};

fn deinit(gpa: Allocator, s: *State) void {
    s.pipe.deinit();
    s.twin.deinit();
    s.discs.deinit();
    s.ui_host.deinit();
    gpa.free(s.scratch);
    z.unloadFont(gpa, s.font);
}

fn onCircle(turn: f32) Vec2 {
    return .{ cosTurns(turn), sinTurns(turn) };
}

/// Starts over: a disk of particles in the middle of the box, each with a little speed of its own.
fn spawn(s: *State) void {
    const pipe: *Pipe = s.activePipe();
    var dice: Random.DefaultPrng = .init(0xf1a1d);
    const random: Random = dice.random();
    for (s.scratch) |*position| {
        const turn: f32 = random.float(f32);
        const radius: f32 = 220 * @sqrt(random.float(f32));
        position.* = fk.domain * splat2(0.5) + onCircle(turn) * splat2(radius);
    }
    pipe.upload(.position, s.scratch);
    for (s.scratch, 0..) |*velocity, particle| {
        velocity.* = onCircle(_f32(particle % 628) / 628) * Vec2{ 2, 1 };
    }
    pipe.upload(.velocity, s.scratch);
    // Bright, until the first step says how crowded each one is.
    @memset(s.scratch, .{ 600, 1 });
    pipe.upload(.density, s.scratch);
    // Nobody in the grid, so nobody has a neighbour before the first sort.
    const nobody: []const u32 = @ptrCast(s.scratch);
    @memset(s.scratch, .{ 0, 0 });
    pipe.upload(.places, nobody[0..@min(nobody.len, pipe.lengthOf(.places))]);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    var pipe: Pipe = try .initGpu(gpa, f.gpu.device, f.gpu.queue, &kernel_programs);
    pipe.element_count = fk.num_particles;
    var twin: Pipe = .initCpu();
    twin.element_count = fk.num_particles;
    const bytes: u64 = fk.num_particles * @sizeOf(Vec2);
    const discs: z.FluidDiscs = try .init(
        f.gpu,
        gpa,
        f.gpu.device,
        f.gpu.queue,
        f.gpu.backbuffer_format,
        f.gpu.depth_format orelse .undefined_,
        .{ .handle = pipe.fieldBuffer(.position).?, .size = bytes },
        .{ .handle = pipe.fieldBuffer(.density).?, .size = bytes },
        fk.domain[0],
        fk.domain[1],
    );
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    s.* = .{
        .font = font,
        .pipe = pipe,
        .twin = twin,
        .discs = discs,
        .ui_host = z.UiHost.init(gpa, font),
        .scratch = try gpa.alloc(Vec2, fk.num_particles),
    };
    spawn(s);
}

/// One step of the fluid: `sort_kernels.zig` says what each kernel does.
fn step(pipe: *Pipe, count: u32) void {
    pipe.run("accelerate", count);
    pipe.run("viscosity", count);
    pipe.run("countCells", count);
    pipe.run("sumCells", 1);
    pipe.run("placeInCells", count);
    pipe.run("gather", count);
    pipe.run("density", count);
    pipe.run("pressure", count);
}

/// Where the pointer is, in the box's own pixels, and how hard it pushes; below zero, it pulls.
const Pointer = struct { position: Vec2, force: f32 };

fn pointerOf(f: *z.Frame, s: *const State, is_on_panel: bool) Pointer {
    const position: Vec2 = s.discs.simFromLogical(
        f.window.widthf(),
        f.window.heightf(),
        z.getMousePosition(f.input),
    );
    if (is_on_panel or !z.isMouseButtonDown(f.input, .left)) {
        return .{ .position = position, .force = 0 };
    }
    const is_pulling: bool = s.knobs.attract or
        z.isKeyDown(f.input, .left_shift) or z.isKeyDown(f.input, .right_shift);
    return .{ .position = position, .force = if (is_pulling) -3 else 3 };
}

/// Moves the fluid on by as many steps as the time since the last frame asks for.
fn advance(f: *z.Frame, s: *State, is_on_panel: bool) void {
    const steps: u32 = if (s.is_paused) 0 else s.clock.stepsFor(f.time.delta_time * s.knobs.speed);
    s.pace.count(f.time.delta_time, steps);
    // A phone's accelerometer has all there is to feel in one vector: tilted, it points to the lower side; shaken, it
    // sloshes; lying flat or falling, it is nearly zero, and the fluid floats.
    const felt: Vec2 = if (s.knobs.phone_gravity) z.getDeviceGravity(f.input) else .{ 0, 9.8 };
    s.gravity = felt * splat2(s.knobs.gravity);
    if (steps == 0) {
        return;
    }
    const pointer: Pointer = pointerOf(f, s, is_on_panel);
    const count: u32 = s.knobs.count;
    const pipe: *Pipe = s.activePipe();
    pipe.beginBatch(.{
        .count = count,
        .rest_density = s.knobs.rest_density,
        .far_stiffness = s.knobs.far_stiffness,
        .near_stiffness = s.knobs.near_stiffness,
        .gravity_x = s.gravity[0],
        .gravity_y = s.gravity[1],
        .viscosity = s.knobs.viscosity,
        .pointer_x = pointer.position[0],
        .pointer_y = pointer.position[1],
        .pointer_force = pointer.force,
        .wall_stop = s.knobs.wall_stop,
        .wall_friction = s.knobs.wall_friction,
    });
    for (0..steps) |_| {
        step(pipe, count);
    }
    pipe.endBatch();
    if (s.runs_on_twin) {
        // The discs are drawn from the GPU's buffers.
        s.pipe.upload(.position, s.twin.readLatest(.position).?);
        s.pipe.upload(.density, s.twin.readLatest(.density).?);
    }
}

/// Reads the particles back for the diagnostics. The numbers are those of a few frames ago: the copy travels while the
/// fluid goes on.
fn measure(s: *State) void {
    const pipe: *Pipe = s.activePipe();
    if (comptime !z.host.is_browser) {
        const tells_time: bool = pipe.enableTimings(.{ .per_dispatch = true }) catch false;
        if (tells_time) {
            var phase_microseconds: [1]f64 = .{0};
            var phase_segments: [1]u32 = .{0};
            var microseconds: [fk.kernels.len]f64 = @splat(0);
            var runs: [fk.kernels.len]u64 = @splat(0);
            _ = pipe.readTimings(&phase_microseconds, &phase_segments, &microseconds, &runs);
            for (&s.report.kernel_microseconds, microseconds, runs) |*mean, sum, count| {
                mean.* = if (count > 0) sum / _f64(count) else mean.*;
            }
        }
    }
    const count: u32 = s.knobs.count;
    const positions: []const Vec2 = (pipe.readLatest(.position) orelse return)[0..count];
    const velocities: []const Vec2 = (pipe.readLatest(.velocity) orelse return)[0..count];
    const densities: []const Vec2 = (pipe.readLatest(.density) orelse return)[0..count];
    const starts: []const u32 = pipe.readLatest(.places) orelse return;
    var report: Report = .{
        .lowest = fk.domain,
        .kernel_microseconds = s.report.kernel_microseconds,
    };
    for (positions, velocities, densities) |position, velocity, density| {
        if (zm.isNan(position[0] + position[1])) {
            report.lost += 1;
            continue;
        }
        report.lowest = @min(report.lowest, position);
        report.highest = @max(report.highest, position);
        report.mean_speed += length(velocity) / _f32(count);
        report.mean_density += density / splat2(_f32(count));
    }
    const cell_count: u32 = fk.box_grid.columns * fk.box_grid.rows;
    for (starts[0..cell_count], starts[1 .. cell_count + 1]) |start, end| {
        report.fullest_cell = @max(report.fullest_cell, end -| start);
    }
    s.report = report;
}

/// The names of the knobs that are not at their default. A panel scrolls under the finger that turns its sliders, so a
/// knob is easily turned without noticing, and this fluid is sensitive to all of them.
fn showTurnedKnobs(u: Ui, knobs: Knobs) void {
    const defaults: Knobs = .{};
    var is_any_turned: bool = false;
    inline for (@typeInfo(Knobs).@"struct".field_names) |name| {
        if (@field(knobs, name) != @field(defaults, name)) {
            u.text("turned: {s}", .{name});
            is_any_turned = true;
        }
    }
    if (!is_any_turned) {
        u.text("every knob at its default", .{});
    }
}

fn showDiagnostics(u: Ui, s: *State) void {
    const report: *const Report = &s.report;
    showTurnedKnobs(u, s.knobs);
    u.text("density {d:.1}  nearest {d:.1}", .{ report.mean_density[0], report.mean_density[1] });
    // Below zero the particles pull together, above it they push apart.
    u.text("push: far {d:.3}  near {d:.3}", .{
        s.knobs.far_stiffness * (report.mean_density[0] - s.knobs.rest_density),
        s.knobs.near_stiffness * report.mean_density[1],
    });
    u.text("speed {d:.2} px a step", .{report.mean_speed});
    u.text("gravity ({d:.3}, {d:.3})", .{ s.gravity[0], s.gravity[1] });
    u.text("x {d:.0} to {d:.0}, y {d:.0} to {d:.0}", .{
        report.lowest[0], report.highest[0], report.lowest[1], report.highest[1],
    });
    u.text("fullest cell {d}, lost {d}", .{ report.fullest_cell, report.lost });
    if (comptime !z.host.is_browser) {
        for (fk.kernels, report.kernel_microseconds) |name, microseconds| {
            u.text("{s} {d:.0} us", .{ name, microseconds });
        }
    }
}

/// The panel's controls, sized for a finger. Some start the fluid over.
fn showControls(f: *z.Frame, u: Ui, s: *State, text_size: f32) void {
    const row_height: f32 = text_size * 2;
    var starts_over: bool = false;
    _ = u.checkbox("pause", &s.is_paused);
    u.sameLine(.{});
    if (u.button("reset", .{ .size = .{ 0, row_height } })) {
        starts_over = true;
    }
    u.sameLine(.{});
    if (u.button("DEFAULTS", .{ .size = .{ 0, row_height } })) {
        s.knobs = .{};
        starts_over = true;
    }
    // A slider from 1 to 20,000 cannot be dragged to 100 with a finger.
    u.text("count:", .{});
    inline for (.{ 100, 1000, 5000, 20000 }) |count| {
        if (u.button(std.fmt.comptimePrint("{d}", .{count}), .{ .size = .{ text_size * 3.2, row_height } })) {
            s.knobs.count = count;
            starts_over = true;
        }
        u.sameLine(.{});
    }
    u.text("", .{});
    if (u.slider("count", &s.knobs.count, .{ .min = 1, .max = fk.num_particles, .fmt = "{d}" })) {
        starts_over = true;
    }
    if (u.checkbox("on the processor", &s.runs_on_twin)) {
        starts_over = true;
    }
    _ = u.slider("speed", &s.knobs.speed, .{ .min = 0.1, .max = 1.3, .fmt = "{d:.2}" });
    _ = u.slider("gravity", &s.knobs.gravity, .{ .min = 0, .max = 0.06, .fmt = "{d:.3}" });
    _ = u.checkbox("phone gravity", &s.knobs.phone_gravity);
    const felt: Vec2 = z.getDeviceGravity(f.input);
    u.text("the phone feels ({d:.1}, {d:.1})", .{ felt[0], felt[1] });
    _ = u.slider("wall stop", &s.knobs.wall_stop, .{ .min = 0, .max = 1, .fmt = "{d:.2}" });
    _ = u.slider("wall friction", &s.knobs.wall_friction, .{ .min = 0, .max = 1, .fmt = "{d:.2}" });
    _ = u.slider("viscosity", &s.knobs.viscosity, .{ .min = 0, .max = 0.5 });
    _ = u.slider("rest density", &s.knobs.rest_density, .{ .min = 0, .max = 30, .fmt = "{d:.1}" });
    _ = u.checkbox("attract", &s.knobs.attract);
    if (u.collapsingHeader("advanced", &s.shows_advanced)) {
        _ = u.slider("stiffness", &s.knobs.far_stiffness, .{ .min = 0, .max = 0.02, .fmt = "{d:.4}" });
        _ = u.slider("near stiffness", &s.knobs.near_stiffness, .{ .min = 0, .max = 0.06, .fmt = "{d:.4}" });
    }
    if (u.collapsingHeader("diagnostics", &s.shows_diagnostics)) {
        showDiagnostics(u, s);
    }
    if (starts_over) {
        spawn(s);
    }
}

/// A small bar that is always there, with the button that opens the panel under it.
fn showInterface(f: *z.Frame, u: Ui, s: *State) void {
    const width: f32 = f.window.widthf() * 0.5;
    const text_size: f32 = clamp(width / 16, 12, 24);
    const bar_height: f32 = text_size * 2.8;
    u.style().font_size = text_size;
    u.style().frame_padding = .{ text_size * 0.35, text_size * 0.3 };
    u.style().item_spacing = .{ text_size * 0.4, text_size * 0.4 };
    u.style().window_padding = .{ text_size * 0.5, text_size * 0.5 };
    u.style().title_bar_height = text_size * 1.6;

    u.setNextWindowPos(.{ 0, 0 }, .{});
    u.setNextWindowSize(.{ width, bar_height }, .{});
    if (u.window("bar", .{ .flags = .{ .no_move = true, .no_resize = true, .no_title_bar = true } })) |window| {
        defer window.close();
        if (u.button(if (s.shows_panel) "X" else "=", .{ .size = .{ text_size * 1.8, text_size * 1.8 } })) {
            s.shows_panel = !s.shows_panel;
        }
        u.sameLine(.{});
        u.text("{d:.0} fps  {d:.0} steps/s", .{ s.pace.frames_per_second, s.pace.steps_per_second });
    }
    if (!s.shows_panel) {
        return;
    }
    u.setNextWindowPos(.{ 0, bar_height }, .{});
    u.setNextWindowSize(.{ width, f.window.heightf() - bar_height }, .{});
    if (u.window("fluid", .{ .flags = .{ .no_move = true, .no_resize = true } })) |window| {
        defer window.close();
        showControls(f, u, s, text_size);
    }
}

fn update(f: *z.Frame, s: *State) void {
    const u: Ui = s.ui_host.begin(f);
    advance(f, s, u.wantCaptureMouse());
    s.frame_count += 1;
    const is_measuring: bool = s.shows_panel and s.shows_diagnostics and s.frame_count % 30 == 0;
    if (is_measuring) {
        measure(s);
    }

    z.clearViewport(f, .{ .r = 1, .g = 3, .b = 8, .a = 255 });
    const width: f32 = f.window.widthf();
    const height: f32 = f.window.heightf();
    s.discs.draw(f.gl, s.knobs.count, width, height, .{ .radius_px = 8, .density_scale = 1.0 / 24.0 });
    // The discs had a pass of their own: what comes over them needs a new one.
    z.reopenOverlayPass(f.gl);
    const scale: Vec2, const offset: Vec2 = s.discs.fitScaleOffset(width, height);
    const box: Vec2 = fk.domain * scale;
    f.gl.rect(
        .{ .x = offset[0], .y = offset[1], .width = box[0], .height = box[1] },
        .{ .color = .{ .r = 90, .g = 200, .b = 90, .a = 255 }, .outline = 2 },
    );
    showInterface(f, u, s);
    s.ui_host.render(f);
}

pub const app: z.AppSpec(State) = .{
    .memory = .managed,
    .config = .{
        .window = .{
            .title = "zimr - WebGPU - 20k GPU fluid (sorted)",
            .width = 900,
            .height = 600,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
};
