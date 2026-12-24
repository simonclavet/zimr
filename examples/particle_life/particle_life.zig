//! particle_life - a few kinds of particles, and for each pair of kinds one number: how much the first goes after the
//! second. Nothing else is written down, and out of it come worms, cells with a nucleus, and packs of hunters.
//!
//! Tens of thousands of particles live on the GPU (`life_kernels.zig`), by rules drawn from a seed (`life_rules.zig`),
//! and are drawn straight from the GPU's buffer (`z.DrawStorage`): a position never visits the processor.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const z = @import("zimr");
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const cosTurns = zm.cosTurns;
const exp2 = zm.exp2;
const pi = zm.pi;
const splat2 = zm.splat2;
const life = @import("life_kernels.zig");
const life_rules = @import("life_rules.zig");
const Rules = life_rules.Rules;
const Table = life_rules.Table;
const most_kinds = life_rules.most_kinds;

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

const Lights = z.DrawStorage(@import("life_light_vs_io.zig"));

/// The laws of the world, beside its rules.
const Physics = struct {
    count: u32 = 65_536,
    /// How many others a particle feels, in a world spread evenly: the world is as large as that asks for.
    neighbours: f32 = 250,
    /// What the whole pull of all of them does to a speed, in reaches per second, in a second.
    strength: f32 = 250,
    /// How hard the cores push, beside a pull of 1.
    core_push: f32 = 12,
    /// The time in which a particle left alone loses half its speed, in seconds.
    half_life: f32 = 0.032,
};

const State = struct {
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    lights: Lights,
    /// Room for every particle, to fill before an upload.
    scratch: []Vec,
    clock: z.FixedClock = .{ .step_seconds = 1.0 / 60.0, .most_steps = 2 },
    rules: Rules = .{},
    physics: Physics = .{},
    /// The world's size, in reaches, and the grid over it.
    world: Vec2 = .{ 1, 1 },
    layout: k.grid.Layout = undefined,
};

fn deinit(gpa: Allocator, s: *State) void {
    s.lights.deinit();
    s.pipe.deinit();
    s.ui_host.deinit();
    gpa.free(s.scratch);
    z.unloadFont(gpa, s.font);
}

/// A colour for each kind, evenly around the wheel.
fn colorOf(kind: u32, kinds: u32) Vec {
    const turn: f32 = _f32(kind) / _f32(kinds) + 0.02;
    var color: Vec = .{ 0, 0, 0, 1 };
    inline for (0..3) |channel| {
        const lit: f32 = 0.5 + 0.5 * cosTurns(turn - _f32(channel) / 3.0);
        color[channel] = lit * @sqrt(lit) + 0.05;
    }
    return color;
}

/// Gives the kernels the feelings of every kind.
fn uploadPairs(s: *State) void {
    const table: Table = life_rules.tableOf(s.rules);
    var pairs: [most_kinds * most_kinds]Vec = undefined;
    for (table, 0..) |row, mine| {
        for (row, 0..) |pair, other| {
            pairs[mine * most_kinds + other] = life.packPair(pair);
        }
    }
    s.pipe.upload(.pairs, &pairs);
}

/// Starts over: a world of the window's shape, as large as its particles ask for, and everybody anywhere in it.
fn spawn(f: *const z.Frame, s: *State) void {
    const shape: f32 = f.window.widthf() / f.window.heightf();
    const area: f32 = _f32(s.physics.count) * pi / s.physics.neighbours;
    const height: f32 = @sqrt(area / shape);
    s.world = .{ area / height, height };
    s.layout = life.layoutOf(s.physics.count, s.world);
    var dice: Random.DefaultPrng = .init(s.rules.seed);
    const random: Random = dice.random();
    const bodies: []Vec = s.scratch[0..s.physics.count];
    for (bodies, 0..) |*body, particle| {
        const place: Vec2 = s.world * Vec2{ random.float(f32), random.float(f32) };
        body.* = .{ place[0], place[1], _f32(particle % s.rules.kinds), 0 };
    }
    s.pipe.upload(.bodies, bodies);
    const at_rest: []Vec2 = @ptrCast(s.scratch);
    @memset(at_rest[0..s.physics.count], .{ 0, 0 });
    s.pipe.upload(.velocity, at_rest[0..s.physics.count]);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const pipe: Pipe = try .initGpu(gpa, f.gpu.device, f.gpu.queue, &kernel_programs);
    const lights: Lights = try .init(gpa, f.gpu, .{
        .vertex = @embedFile("life_light_vs.wgsl"),
        .fragment = @embedFile("life_light_fs.wgsl"),
        .blend = .premultiplied,
    }, .{ .bodies = pipe.deviceField(.bodies) });
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    s.* = .{
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .pipe = pipe,
        .lights = lights,
        .scratch = try gpa.alloc(Vec, life.most_particles),
    };
    uploadPairs(s);
    spawn(f, s);
}

/// Lets the world live for as many steps as the time since the last frame asks for.
fn advance(f: *z.Frame, s: *State) void {
    const steps: u32 = s.clock.stepsFor(f.time.delta_time);
    if (steps == 0) {
        return;
    }
    const count: u32 = s.physics.count;
    s.pipe.beginBatch(.{
        .count = count,
        .columns = s.layout.columns,
        .rows = s.layout.rows,
        .cell_width = s.layout.cell_size[0],
        .cell_height = s.layout.cell_size[1],
        .step_seconds = s.clock.step_seconds,
        .keep = exp2(-s.clock.step_seconds / s.physics.half_life),
        .strength = s.physics.strength / s.physics.neighbours,
        .core_push = s.physics.core_push,
        .brush_x = 0,
        .brush_y = 0,
        .brush_radius = 1,
        .brush_pull = 0,
        .brush_stir = 0,
        .brush_kind = life.no_kind,
    });
    for (0..steps) |_| {
        s.pipe.run("countCells", count);
        s.pipe.run("sumCells", 1);
        s.pipe.run("placeInCells", count);
        s.pipe.run("gather", count);
        s.pipe.run("live", count);
    }
    s.pipe.endBatch();
}

fn update(f: *z.Frame, s: *State) void {
    advance(f, s);
    z.clearViewport(f, .{ .r = 4, .g = 5, .b = 9, .a = 255 });
    const window: Vec2 = .{ f.window.widthf(), f.window.heightf() };
    const covering: Vec2 = window / s.world;
    const pixels_a_reach: f32 = @max(covering[0], covering[1]);
    var colors: [most_kinds]Vec = undefined;
    for (&colors, 0..) |*color, kind| {
        color.* = colorOf(@intCast(kind), s.rules.kinds);
    }
    s.lights.draw(f.gl, .{
        .center = s.world * splat2(0.5),
        .world = s.world,
        .scale = splat2(2 * pixels_a_reach) / window,
        .half_light = splat2(2 * 3) / window,
        .colors = colors,
    }, .{ .corners = 6, .shapes = s.physics.count });
}

pub const app: z.AppSpec(State) = .{
    .memory = .managed,
    .config = .{
        .window = .{
            .title = "zimr - particle life",
            .width = 960,
            .height = 600,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
};
