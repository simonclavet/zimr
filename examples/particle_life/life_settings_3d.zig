//! life_settings_3d - everything that makes a life in a room what it is. The rules, and how a life is told as text, are
//! those of the flat world: `life_settings.zig`.
const std = @import("std");
const Random = std.Random;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqualDeep = std.testing.expectEqualDeep;
const testing_allocator = std.testing.allocator;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const cbrt = zm.cbrt;
const exp2 = zm.exp2;
const pi = zm.pi;
const life = @import("life_kernels_3d.zig");
const life_rules = @import("life_rules.zig");
const Range = life_rules.Range;
const Rules = life_rules.Rules;
const Table = life_rules.Table;
const life_settings = @import("life_settings.zig");
const Changes = life_settings.Changes;
const step_seconds = life_settings.step_seconds;

/// The laws of a room, beside its rules.
pub const Physics = struct {
    count: u32 = 16_384,
    /// How many others a particle feels, in a room filled evenly: the room is as large as that asks for. A ball has
    /// more room than a disc, and most of it is near its skin, where the pull is weak: a quarter of the flat world's
    /// do.
    neighbours: f32 = 60,
    /// What the whole pull of all of them does to a speed, in reaches per second, in a second.
    strength: f32 = 140,
    /// How hard the cores push, beside a pull of 1. Twice as hard as in the flat world: the others come from all
    /// sides, and would crush a creature to a point.
    core_push: f32 = 28,
    /// The time in which a particle left alone loses half its speed, in seconds.
    glide: f32 = 0.04,
    /// The room's speed of light, in reaches a second. All in a creature are pulled the same way, and they are many
    /// more here than in the flat world: without it, one could not follow a ship with the eye.
    top_speed: f32 = 5,

    pub const ranges = struct {
        pub const count: Range = .{ 4096, 1 << 17, "more of them want a faster card" };
        pub const neighbours: Range = .{ 20, 200, "how many others each one feels" };
        pub const strength: Range = .{ 0, 500, "how hard all of them pull" };
        pub const core_push: Range = .{ 5, 80, "how hard they keep their distance" };
        pub const glide: Range = .{ 0.005, 0.3, "how long they go on by themselves" };
        pub const top_speed: Range = .{ 0.5, 12, "nobody is ever faster than this" };
    };
};

/// How a room is shown.
pub const Look = struct {
    /// How bright everything is.
    brightness: f32 = 1.3,
    /// How much is seen of those who hardly move.
    dust: f32 = 0.05,
    /// How fast one has to go to be seen whole, in reaches a second.
    ship_speed: f32 = 1.2,
    /// How brightly the engines burn.
    engines: f32 = 1,
    /// How large a particle is drawn, beside the usual.
    size: f32 = 1,
    /// The share of the light that is seen around its place, and not at it.
    glow: f32 = 0.3,
    /// How fast the view turns while nobody touches it, in turns a minute.
    turning: f32 = 0.5,

    pub const ranges = struct {
        pub const brightness: Range = .{ 0.2, 5, "how bright everything is" };
        pub const dust: Range = .{ 0, 1, "how much you see of the slow ones" };
        pub const ship_speed: Range = .{ 0.05, 5, "who is faster than this is a ship" };
        pub const engines: Range = .{ 0, 4, "how bright the engines burn" };
        pub const size: Range = .{ 0.3, 3, "how large each of them is" };
        pub const glow: Range = .{ 0, 1, "how much light is around them" };
        pub const turning: Range = .{ 0, 5, "how fast the view turns by itself" };
    };
};

/// All that a life in a room is.
pub const Settings = struct {
    rules: Rules = .{ .seed = life_rules.lively_seeds_3d[0] },
    physics: Physics = .{},
    look: Look = .{},
    /// The room's width over its height: near the shape of the window it was made for.
    shape: f32 = 1,
    changes: Changes = @splat(@splat(null)),

    pub const ranges = struct {
        pub const shape: Range = .{ 0.5, 2, "its width over its height" };
    };

    pub fn table(settings: *const Settings) Table {
        return life_settings.tableWith(settings.rules, settings.changes);
    }

    /// The room's size, in reaches: as large as its particles ask for, to have as many neighbours as they should. It
    /// is as deep as it is wide, since one can go around it. The fourth number is 1, so that one can divide by it.
    pub fn room(settings: *const Settings) Vec {
        const felt: f32 = 4.0 / 3.0 * pi;
        const volume: f32 = _f32(settings.physics.count) * felt / settings.physics.neighbours;
        const shape: f32 = settings.shape;
        const height: f32 = cbrt(volume / (shape * shape));
        return .{ height * shape, height, height * shape, 1 };
    }

    /// What a step of this life is to the kernels. Where one looks is still to be added.
    pub fn params(settings: *const Settings, layout: k.room_grid.Layout) life.Params {
        const physics: Physics = settings.physics;
        const memory_seconds: f32 = 0.25;
        return .{
            .count = physics.count,
            .columns = layout.columns,
            .rows = layout.rows,
            .cell_width = layout.cell_size[0],
            .cell_height = layout.cell_size[1],
            .step_seconds = step_seconds,
            .keep = exp2(-step_seconds / physics.glide),
            .remember = exp2(-step_seconds / memory_seconds),
            .strength = physics.strength / physics.neighbours,
            .core_push = physics.core_push,
            .top_speed = physics.top_speed,
        };
    }

    /// Puts everybody anywhere in the room, and always the same way for the same settings.
    pub fn scatter(settings: *const Settings, bodies: []Vec) void {
        const size: Vec = settings.room();
        var dice: Random.DefaultPrng = .init(settings.rules.seed);
        const random: Random = dice.random();
        for (bodies, 0..) |*body, particle| {
            const place: Vec = size * Vec{ random.float(f32), random.float(f32), random.float(f32), 0 };
            body.* = .{ place[0], place[1], place[2], _f32(particle % settings.rules.kinds) };
        }
    }
};

test "life_settings_3d: the room is as large as its particles ask for, and as deep as it is wide" {
    const settings: Settings = .{ .shape = 0.5, .physics = .{ .count = 20_000, .neighbours = 80 } };
    const room: Vec = settings.room();
    // A ball of one reach around a particle holds its share of the room, and so many others.
    const ball: f32 = 4.0 / 3.0 * pi;
    try expectApproxEqRel(80, 20_000 * ball / (room[0] * room[1] * room[2]), 1e-4);
    try expectApproxEqRel(0.5, room[0] / room[1], 1e-5);
    try expectApproxEqRel(room[0], room[2], 1e-5);
}

test "life_settings_3d: a life in a room is told and read as one in the flat world is" {
    var told: Settings = .{ .rules = .{ .seed = 1234 }, .look = .{ .dust = 0.25 }, .shape = 0.6 };
    told.changes[1][4] = .{ .pull = 0.5, .core = 0.2, .reach = 0.75 };
    var buffer: [1024]u8 = undefined;
    const text: []const u8 = try life_settings.writeText(&told, &buffer);
    try expectEqualDeep(told, try life_settings.readText(Settings, testing_allocator, text));

    // The first seed here is another than in the flat world. That one's rules do not get lost on the way.
    told = .{ .rules = .{} };
    const usual: []const u8 = try life_settings.writeText(&told, &buffer);
    try expectEqualDeep(told, try life_settings.readText(Settings, testing_allocator, usual));
}
