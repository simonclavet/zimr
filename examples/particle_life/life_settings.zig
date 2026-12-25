//! life_settings - everything that makes a life what it is, and the line of text it can be told in: paste it on another
//! machine, and there is the same kind of life.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const expectEqualDeep = std.testing.expectEqualDeep;
const testing_allocator = std.testing.allocator;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp2 = zm.exp2;
const pi = zm.pi;
const life = @import("life_kernels.zig");
const life_rules = @import("life_rules.zig");
const Pair = life_rules.Pair;
const Range = life_rules.Range;
const Rules = life_rules.Rules;
const Table = life_rules.Table;
const most_kinds = life_rules.most_kinds;

/// How long a step is, in the world's own seconds.
pub const step_seconds: f32 = 1.0 / 60.0;

/// The laws of a world, beside its rules.
pub const Physics = struct {
    count: u32 = 65_536,
    /// How many others a particle feels, in a world spread evenly: the world is as large as that asks for.
    neighbours: f32 = 250,
    /// What the whole pull of all of them does to a speed, in reaches per second, in a second.
    strength: f32 = 250,
    /// How hard the cores push, beside a pull of 1.
    core_push: f32 = 12,
    /// The time in which a particle left alone loses half its speed, in seconds.
    glide: f32 = 0.032,

    pub const ranges = struct {
        pub const count: Range = .{ 1000, 1 << 18, "more of them want a faster card" };
        pub const neighbours: Range = .{ 30, 600, "how many others each one feels" };
        pub const strength: Range = .{ 0, 1000, "how hard all of them pull" };
        pub const core_push: Range = .{ 2, 40, "how hard they keep their distance" };
        pub const glide: Range = .{ 0.005, 0.3, "how long they go on by themselves" };
    };
};

/// How a life is shown.
pub const Look = struct {
    /// How bright its lights are.
    brightness: f32 = 2,
    /// How large a light is, beside the mean distance between two particles.
    size: f32 = 1,
    /// The share of the light that is seen around a particle, and not at it.
    glow: f32 = 0.3,
    /// The time in which the light a particle leaves behind fades by half, in seconds.
    trail: f32 = 0.1,

    pub const ranges = struct {
        pub const brightness: Range = .{ 0.2, 10, "how bright their lights are" };
        pub const size: Range = .{ 0.3, 3, "how large each of them is" };
        pub const glow: Range = .{ 0, 1, "how much light is around them" };
        pub const trail: Range = .{ 0, 2, "how long their light stays behind" };
    };
};

/// Keeps every number of `values` that has a range within it. A text may hold a `nan`: it becomes the lowest there is.
pub fn keepInRange(values: anytype) void {
    const Values: type = std.meta.Child(@TypeOf(values));
    inline for (@typeInfo(Values.ranges).@"struct".decl_names) |name| {
        const range: Range = @field(Values.ranges, name);
        const value: *@FieldType(Values, name) = &@field(values, name);
        if (@TypeOf(value.*) == u32) {
            const lowest: u32 = @trunc(range[0]);
            const highest: u32 = @trunc(range[1]);
            value.* = clamp(value.*, lowest, highest);
        } else {
            value.* = clamp(value.*, range[0], range[1]);
        }
    }
}

/// A pair as it may be: each number within its range, and the core inside the reach.
pub fn keepPairInRange(pair: *Pair) void {
    keepInRange(pair);
    pair.core = @min(pair.core, 0.9 * pair.reach);
}

/// The pairs that were changed by hand; null where the pair is as the seed has it.
pub const Changes = [most_kinds][most_kinds]?Pair;

/// What every kind feels for every other: the seed's table, and over it what was changed by hand.
pub fn tableWith(rules: Rules, changes: Changes) Table {
    var result: Table = life_rules.tableOf(rules);
    for (&result, changes) |*row, changed_row| {
        for (row, changed_row) |*pair, changed| {
            pair.* = changed orelse pair.*;
        }
    }
    return result;
}

/// Settings as one line of text, with only what is not as usual in it. `settings` points to a world's own.
pub fn writeText(settings: anytype, buffer: []u8) error{WriteFailed}![]const u8 {
    var writer: Io.Writer = .fixed(buffer);
    try std.zon.stringify.serialize(settings.*, .{
        .whitespace = false,
        .emit_default_optional_fields = false,
    }, &writer);
    return writer.buffered();
}

/// The settings a text tells, each number kept within its range: a text can come from anywhere. `World` is the
/// `Settings` of the world it is read for.
pub fn readText(
    comptime World: type,
    gpa: Allocator,
    text: []const u8,
) error{ OutOfMemory, NotALife }!World {
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    var settings: World = std.zon.parse.fromSlice(World, .{
        .gpa = gpa,
        .arena = arena.allocator(),
        .source = try arena.allocator().dupeSentinel(u8, text, 0),
        .diagnostics = &diagnostics,
    }) catch |reason| switch (reason) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseZon => return error.NotALife,
    };
    keepInRange(&settings);
    keepInRange(&settings.rules);
    keepInRange(&settings.physics);
    keepInRange(&settings.look);
    for (&settings.changes) |*row| {
        for (row) |*changed| {
            if (changed.*) |*pair| {
                keepPairInRange(pair);
            }
        }
    }
    return settings;
}

/// All that a life is. As text, it is what one sends to a friend.
pub const Settings = struct {
    rules: Rules = .{},
    physics: Physics = .{},
    look: Look = .{},
    /// The world's width over its height: the shape of the window it was made for.
    shape: f32 = 1.6,
    changes: Changes = @splat(@splat(null)),

    pub const ranges = struct {
        pub const shape: Range = .{ 0.25, 4, "its width over its height" };
    };

    /// The least a world measures each way, in reaches: a little more than five cells of the grid, each half a reach.
    /// In a smaller one, a particle would meet another from both sides at once.
    const least_side: f32 = 2.6;

    pub fn table(settings: *const Settings) Table {
        return tableWith(settings.rules, settings.changes);
    }

    /// The world's size, in reaches: as large as its particles ask for, to have as many neighbours as they should.
    pub fn world(settings: *const Settings) Vec2 {
        const area: f32 = _f32(settings.physics.count) * pi / settings.physics.neighbours;
        const height: f32 = @max(@sqrt(area / settings.shape), least_side / @min(settings.shape, 1));
        return .{ height * settings.shape, height };
    }

    /// What a step of this life is to the kernels, with no brush in it.
    pub fn params(settings: *const Settings, layout: k.grid.Layout) life.Params {
        const physics: Physics = settings.physics;
        return .{
            .count = physics.count,
            .columns = layout.columns,
            .rows = layout.rows,
            .cell_width = layout.cell_size[0],
            .cell_height = layout.cell_size[1],
            .step_seconds = step_seconds,
            .keep = exp2(-step_seconds / physics.glide),
            .strength = physics.strength / physics.neighbours,
            .core_push = physics.core_push,
        };
    }

    /// Puts everybody anywhere, and always the same way for the same settings. The kinds are dealt out one after
    /// another, like cards.
    pub fn scatter(settings: *const Settings, bodies: []Vec) void {
        const size: Vec2 = settings.world();
        var dice: Random.DefaultPrng = .init(settings.rules.seed);
        const random: Random = dice.random();
        for (bodies, 0..) |*body, particle| {
            const place: Vec2 = size * Vec2{ random.float(f32), random.float(f32) };
            body.* = .{ place[0], place[1], _f32(particle % settings.rules.kinds), _f32(particle) };
        }
    }
};

test "life_settings: a life told and read again is the same life, and the usual one takes three characters" {
    const usual: Settings = .{};
    var buffer: [16 * 1024]u8 = undefined;
    try expectEqualStrings(".{}", try writeText(&usual, &buffer));

    var told: Settings = .{ .rules = .{ .seed = 1234, .chase = 0.61 }, .physics = .{ .count = 16_384 } };
    told.changes[2][5] = .{ .pull = -0.25, .core = 0.2, .reach = 0.75 };
    const text: []const u8 = try writeText(&told, &buffer);
    const read: Settings = try readText(Settings, testing_allocator, text);
    try expectEqualDeep(told, read);
    try expectEqual(told.changes[2][5].?, read.table()[2][5]);
    try expectEqual(usual.table()[0].len, read.table()[0].len);

    // The longest there is: every pair changed, with numbers of nine digits.
    for (&told.changes, 0..) |*row, mine| {
        for (row, 0..) |*changed, other| {
            const share: f32 = _f32(mine * most_kinds + other + 1) / 77.7;
            changed.* = .{ .pull = -share, .core = share / 7, .reach = share };
        }
    }
    _ = try writeText(&told, &buffer);
}

test "life_settings: a text from anywhere makes a life that can be lived, or none" {
    const gpa: Allocator = testing_allocator;
    const wild: Settings = try readText(Settings, gpa,
        \\.{
        \\    .rules = .{ .kinds = 99, .chase = nan, .variety = -3 },
        \\    .physics = .{ .count = 4000000000, .neighbours = 0, .glide = inf },
        \\    .shape = 0,
        \\    .changes = .{
        \\        .{
        \\            .{ .pull = 7, .core = 3, .reach = 2 },
        \\            .{ .pull = -7, .core = -1, .reach = 0.5 },
        \\            null, null, null, null, null, null,
        \\        },
        \\        .{ .{ .pull = 0, .core = 0.8, .reach = 0.5 }, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\        .{ null, null, null, null, null, null, null, null },
        \\    },
        \\}
    );
    try expectEqual(most_kinds, wild.rules.kinds);
    try expectEqual(0, wild.rules.chase);
    try expectEqual(0, wild.rules.variety);
    try expectEqual(1 << 18, wild.physics.count);
    try expectEqual(30, wild.physics.neighbours);
    try expectEqual(0.3, wild.physics.glide);
    try expectEqual(Pair{ .pull = 1, .core = 0.9, .reach = 1 }, wild.table()[0][0]);
    try expectEqual(Pair{ .pull = -1, .core = 0.02, .reach = 0.5 }, wild.table()[0][1]);
    // A core ends inside the reach.
    try expectEqual(Pair{ .pull = 0, .core = 0.45, .reach = 0.5 }, wild.table()[1][0]);
    const world: Vec2 = wild.world();
    try expectApproxEqRel(0.25, world[0] / world[1], 1e-5);

    try expectError(error.NotALife, readText(Settings, gpa, "https://ziglang.org"));
    try expectError(error.NotALife, readText(Settings, gpa, ".{ .rulez = 3 }"));
    try expectError(error.NotALife, readText(Settings, gpa, ""));
}

test "life_settings: the world is as large as its particles ask for" {
    const settings: Settings = .{ .shape = 2, .physics = .{ .count = 20_000, .neighbours = 100 } };
    const world: Vec2 = settings.world();
    // A disc of one reach around a particle holds pi of the world's area, and so many others.
    try expectApproxEqRel(100, 20_000 * pi / (world[0] * world[1]), 1e-4);
    try expectApproxEqRel(2, world[0] / world[1], 1e-5);
}
