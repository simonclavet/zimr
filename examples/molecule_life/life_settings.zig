//! life_settings - everything that makes a life what it is, and the line of text it can be told in: paste it on another
//! machine, and there is the same kind of life.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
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
const assert = zm.assert;
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp2 = zm.exp2;
const pi = zm.pi;
const life = @import("molecule_life_kernels.zig");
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
    /// How many particles there are: two in each molecule, so the pairs are `count / 2`, split as evenly as can be
    /// among the kinds of molecule there are.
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

/// Which pairs of kinds are molecules: `molecules[a][b]` (the same as `[b][a]`) says whether kinds `a` and `b` make
/// one, as long as both are kinds in use. Each molecule is two particles, one of each kind (two of the one kind when
/// they are the same).
pub const Molecules = [most_kinds][most_kinds]bool;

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
    // A molecule is the same pair of kinds either way round.
    for (0..most_kinds) |mine| {
        for (0..most_kinds) |other| {
            settings.molecules[mine][other] = settings.molecules[mine][other] or settings.molecules[other][mine];
        }
    }
    for (&settings.changes) |*row| {
        for (row) |*changed| {
            if (changed.*) |*pair| {
                keepPairInRange(pair);
            }
        }
    }
    return settings;
}

/// `x` brought back into `[0, size)`, as the world wraps.
fn wrapAround(x: f32, size: f32) f32 {
    return x - size * @floor(x / size);
}

/// All that a life is. As text, it is what one sends to a friend.
pub const Settings = struct {
    rules: Rules = .{},
    physics: Physics = .{},
    look: Look = .{},
    /// The world's width over its height: the shape of the window it was made for.
    shape: f32 = 1.6,
    /// The distance between the two particles of a molecule, in reaches: they are put this far apart when they are put
    /// in the world, and every step the bond keeps them there.
    bond_length: f32 = 0.2 / 3.0,
    /// Which pairs of kinds are molecules. A molecule of kinds `a` and `b` is two particles, one of each kind; many
    /// molecules are made of each pair that is on, and of no other pair.
    molecules: Molecules = @splat(@splat(true)),
    changes: Changes = @splat(@splat(null)),

    pub const ranges = struct {
        pub const shape: Range = .{ 0.25, 4, "its width over its height" };
        pub const bond_length: Range = .{ 0.005, 0.5, "the distance across a molecule" };
    };

    /// The least a world measures each way, in reaches: a little more than five cells of the grid, each half a reach.
    /// In a smaller one, a particle would meet another from both sides at once.
    const least_side: f32 = 2.6;

    pub fn table(settings: *const Settings) Table {
        return tableWith(settings.rules, settings.changes);
    }

    /// Whether the kinds `a` and `b` make a molecule: both in use, and their pair not turned off.
    pub fn hasMolecule(settings: *const Settings, a: u32, b: u32) bool {
        return a < settings.rules.kinds and b < settings.rules.kinds and settings.molecules[a][b];
    }

    /// How many kinds of molecule there are: one for each pair of kinds of particles that makes one.
    pub fn moleculeKindCount(settings: *const Settings) u32 {
        var count: u32 = 0;
        for (0..settings.rules.kinds) |mine| {
            for (0..mine + 1) |other| {
                count += @intFromBool(settings.molecules[mine][other]);
            }
        }
        return count;
    }

    /// How many particles there are. With no kind of molecule there are none; otherwise there are the world's count,
    /// rounded down to an even number, for the two halves of a molecule come in pairs.
    pub fn particleCount(settings: *const Settings) u32 {
        if (settings.moleculeKindCount() == 0) {
            return 0;
        }
        return settings.physics.count & ~@as(u32, 1);
    }

    /// How many molecules there are: two particles in each.
    pub fn moleculeCount(settings: *const Settings) u32 {
        return settings.particleCount() / 2;
    }

    /// Turns the molecule of the kinds `a` and `b` on or off.
    pub fn toggleMolecule(settings: *Settings, a: u32, b: u32) void {
        const is_present: bool = !settings.molecules[a][b];
        settings.molecules[a][b] = is_present;
        settings.molecules[b][a] = is_present;
    }

    /// Turns on `how_many` of the pairs of kinds in use, chosen at random by `seed`, and turns every other pair off;
    /// fewer if there are fewer pairs than `how_many`. The same seed always chooses the same pairs.
    pub fn chooseMolecules(settings: *Settings, how_many: u32, seed: u64) void {
        const kinds: u32 = settings.rules.kinds;
        const most_pairs: usize = most_kinds * (most_kinds + 1) / 2;
        var pairs: [most_pairs][2]u32 = undefined;
        var count: usize = 0;
        for (0..kinds) |mine| {
            for (0..mine + 1) |other| {
                pairs[count] = .{ @intCast(mine), @intCast(other) };
                count += 1;
            }
        }
        var dice: Random.DefaultPrng = .init(seed);
        const random: Random = dice.random();
        var chosen: Molecules = @splat(@splat(false));
        const take: usize = @min(@as(usize, how_many), count);
        for (0..take) |mine| {
            const other: usize = mine + random.uintLessThan(usize, count - mine);
            const swap: [2]u32 = pairs[mine];
            pairs[mine] = pairs[other];
            pairs[other] = swap;
            const a: u32 = pairs[mine][0];
            const b: u32 = pairs[mine][1];
            chosen[a][b] = true;
            chosen[b][a] = true;
        }
        settings.molecules = chosen;
    }

    /// The world's size, in reaches: as large as its particles ask for, to have as many neighbours as they should.
    pub fn world(settings: *const Settings) Vec2 {
        const area: f32 = _f32(settings.particleCount()) * pi / settings.physics.neighbours;
        const height: f32 = @max(@sqrt(area / settings.shape), least_side / @min(settings.shape, 1));
        return .{ height * settings.shape, height };
    }

    /// What a step of this life is to the kernels, with no brush in it.
    pub fn params(settings: *const Settings, layout: k.grid.Layout) life.Params {
        const physics: Physics = settings.physics;
        return .{
            .count = settings.particleCount(),
            .columns = layout.columns,
            .rows = layout.rows,
            .cell_width = layout.cell_size[0],
            .cell_height = layout.cell_size[1],
            .step_seconds = step_seconds,
            .keep = exp2(-step_seconds / physics.glide),
            .strength = physics.strength / physics.neighbours,
            .core_push = physics.core_push,
            .bond_length = settings.bond_length,
        };
    }

    /// Puts everybody anywhere, and always the same way for the same settings. The molecules go round the pairs of
    /// kinds that make one, one molecule after another, so all are as many as each other; each molecule's first
    /// particle is anywhere and its second `bond_length` away, in a direction of its own. Their numbers are twice the
    /// molecule's, and one more: each one's partner is the particle whose number is the other of those two.
    pub fn scatter(settings: *const Settings, bodies: []Vec) void {
        const size: Vec2 = settings.world();
        var dice: Random.DefaultPrng = .init(settings.rules.seed);
        const random: Random = dice.random();
        const kinds: u32 = settings.rules.kinds;
        const particles: u32 = settings.particleCount();
        assert(bodies.len >= particles, @src());
        if (particles == 0) {
            return;
        }
        const most_pairs: usize = most_kinds * (most_kinds + 1) / 2;
        var pairs: [most_pairs][2]u32 = undefined;
        var pair_count: u32 = 0;
        for (0..kinds) |mine| {
            for (0..mine + 1) |other| {
                if (settings.molecules[mine][other]) {
                    pairs[pair_count] = .{ @intCast(mine), @intCast(other) };
                    pair_count += 1;
                }
            }
        }
        assert(pair_count > 0, @src());
        var particle: u32 = 0;
        while (particle < particles) : (particle += 2) {
            // A pair is kept as its higher kind and its lower, so its first particle is the lower kind.
            const pair: [2]u32 = pairs[(particle / 2) % pair_count];
            const mine: u32 = pair[0];
            const other: u32 = pair[1];
            const place: Vec2 = size * Vec2{ random.float(f32), random.float(f32) };
            const angle: f32 = random.float(f32) * 2 * pi;
            const way: Vec2 = .{ @cos(angle) * settings.bond_length, @sin(angle) * settings.bond_length };
            const partner: Vec2 = .{
                wrapAround(place[0] + way[0], size[0]),
                wrapAround(place[1] + way[1], size[1]),
            };
            bodies[particle] = .{ place[0], place[1], _f32(other), _f32(particle) };
            bodies[particle + 1] = .{ partner[0], partner[1], _f32(mine), _f32(particle + 1) };
        }
        assert(particle == particles, @src());
    }
};

test "life_settings: a life told and read again is the same life, and the usual one takes three characters" {
    const usual: Settings = .{};
    var buffer: [16 * 1024]u8 = undefined;
    try expectEqualStrings(".{}", try writeText(&usual, &buffer));

    var told: Settings = .{
        .rules = .{ .seed = 1234, .chase = 0.61 },
        .physics = .{ .glide = 0.1 },
        .bond_length = 0.3,
    };
    told.changes[2][5] = .{ .pull = -0.25, .core = 0.2, .reach = 0.75 };
    told.toggleMolecule(0, 1);
    told.toggleMolecule(2, 2);
    const text: []const u8 = try writeText(&told, &buffer);
    const read: Settings = try readText(Settings, testing_allocator, text);
    try expectEqualDeep(told, read);
    try expectEqual(told.changes[2][5].?, read.table()[2][5]);
    try expectEqual(usual.table()[0].len, read.table()[0].len);
    // The molecules turned off stay off, and those left stay on.
    try expect(!read.hasMolecule(0, 1) and !read.hasMolecule(1, 0));
    try expect(!read.hasMolecule(2, 2));
    try expect(read.hasMolecule(0, 0) and read.hasMolecule(1, 2));
    try expectEqual(told.moleculeCount(), read.moleculeCount());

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
        \\    .physics = .{ .neighbours = 0, .glide = inf },
        \\    .shape = 0,
        \\    .bond_length = 9,
        \\    .molecules = .{
        \\        .{ true, true, false, false, false, false, false, false },
        \\        .{ false, true, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\        .{ false, false, false, false, false, false, false, false },
        \\    },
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
    try expectEqual(30, wild.physics.neighbours);
    try expectEqual(0.3, wild.physics.glide);
    try expectEqual(0.5, wild.bond_length);
    try expectEqual(Pair{ .pull = 1, .core = 0.9, .reach = 1 }, wild.table()[0][0]);
    try expectEqual(Pair{ .pull = -1, .core = 0.02, .reach = 0.5 }, wild.table()[0][1]);
    // A core ends inside the reach.
    try expectEqual(Pair{ .pull = 0, .core = 0.45, .reach = 0.5 }, wild.table()[1][0]);
    // A molecule named in the upper half is the same molecule as in the lower: the pair 0 and 1 is there, with 0
    // with itself and 1 with itself.
    try expectEqual(@as(u32, 3), wild.moleculeKindCount());
    try expectEqual(@as(u32, 65_536), wild.particleCount());
    try expectEqual(@as(u32, 32_768), wild.moleculeCount());
    try expect(wild.hasMolecule(0, 1) and wild.hasMolecule(1, 0) and wild.hasMolecule(0, 0) and wild.hasMolecule(1, 1));
    try expect(!wild.hasMolecule(0, 2));
    const world: Vec2 = wild.world();
    try expectApproxEqRel(0.25, world[0] / world[1], 1e-5);

    try expectError(error.NotALife, readText(Settings, gpa, "https://ziglang.org"));
    try expectError(error.NotALife, readText(Settings, gpa, ".{ .rulez = 3 }"));
    try expectError(error.NotALife, readText(Settings, gpa, ""));
}

test "life_settings: the world has the window's shape, and no more neighbours than were asked for" {
    for ([_]f32{ 0.25, 1, 1.6, 2 }) |shape| {
        for ([_]f32{ 30, 250, 600 }) |neighbours| {
            const settings: Settings = .{ .shape = shape, .physics = .{ .neighbours = neighbours } };
            const world: Vec2 = settings.world();
            try expectApproxEqRel(shape, world[0] / world[1], 1e-5);
            // Five cells each way, or a particle would meet the same cell twice. The grid insists on it.
            try expect(@min(world[0], world[1]) >= 2.6 - 1e-5);
            // A disc of one reach around a particle holds pi of the world's area, and at most that many others.
            const crowd: f32 = _f32(settings.particleCount()) * pi / (world[0] * world[1]);
            try expect(crowd <= neighbours * (1 + 1e-5));
        }
    }
}

test "life_settings: many molecules of each pair of kinds turned on, its two particles a bond length apart" {
    var settings: Settings = .{ .rules = .{ .kinds = 3 }, .physics = .{ .count = 20 }, .bond_length = 0.15 };
    // Three kinds make six pairs of molecules, the diagonal's three among them, and every one begins on.
    try expectEqual(@as(u32, 6), settings.moleculeKindCount());
    try expectEqual(@as(u32, 10), settings.moleculeCount());
    try expectEqual(@as(u32, 20), settings.particleCount());
    settings.toggleMolecule(0, 2);
    try expectEqual(@as(u32, 5), settings.moleculeKindCount());
    try expectEqual(@as(u32, 10), settings.moleculeCount());
    // A kind that is not in use makes no molecule, whatever its squares say.
    settings.rules.kinds = 1;
    try expectEqual(@as(u32, 1), settings.moleculeKindCount());
    try expect(settings.molecules[1][1] and !settings.hasMolecule(1, 1));
    // With every kind of molecule turned off there is no particle, however large the count.
    settings.molecules = @splat(@splat(false));
    try expectEqual(@as(u32, 0), settings.particleCount());
    try expectEqual(@as(u32, 0), settings.moleculeCount());
    // A pair turned on again brings the whole crowd back.
    settings.toggleMolecule(0, 0);
    try expectEqual(@as(u32, 20), settings.particleCount());

    settings.rules.kinds = 3;
    settings.molecules = @splat(@splat(true));
    settings.toggleMolecule(0, 2);
    var bodies: [20]Vec = undefined;
    settings.scatter(&bodies);
    const size: Vec2 = settings.world();
    var seen: [3][3]u32 = @splat(@splat(0));
    for (0..10) |molecule| {
        const first: Vec = bodies[2 * molecule];
        const second: Vec = bodies[2 * molecule + 1];
        // Each one's partner is the particle whose number is the other of the two, and their kinds are its molecule's.
        try expectEqual(_f32(2 * molecule), first[3]);
        try expectEqual(_f32(2 * molecule + 1), second[3]);
        const low: u32 = @trunc(first[2]);
        const high: u32 = @trunc(second[2]);
        try expect(low <= high);
        try expect(settings.hasMolecule(low, high));
        seen[high][low] += 1;
        // The two are bond_length apart, the short way around the world.
        const straight: Vec2 = .{ second[0] - first[0], second[1] - first[1] };
        const way: Vec2 = straight - size * @round(straight / size);
        try expectApproxEqAbs(settings.bond_length, @sqrt(way[0] * way[0] + way[1] * way[1]), 1e-4);
    }
    // Molecule (0, 2) was turned off and (1, 1) is there; the other five kinds are there, two molecules each.
    try expectEqual(@as(u32, 0), seen[2][0]);
    for (0..3) |mine| {
        for (0..mine + 1) |other| {
            const wanted: u32 = if (settings.hasMolecule(@intCast(other), @intCast(mine))) 2 else 0;
            try expectEqual(wanted, seen[mine][other]);
        }
    }
}

test "life_settings: ten pair kinds are chosen at random out of the lower triangle" {
    var settings: Settings = .{ .rules = .{ .kinds = 6 } };
    try expectEqual(@as(u32, 21), settings.moleculeKindCount());
    settings.chooseMolecules(10, 5);
    try expectEqual(@as(u32, 10), settings.moleculeKindCount());
    for (0..6) |mine| {
        for (0..6) |other| {
            // The pair is the same either way round; the lower triangle, the diagonal too, is what counts.
            try expectEqual(settings.molecules[mine][other], settings.molecules[other][mine]);
        }
    }
    // A pair beyond the kinds in use is never chosen: all of the six kinds are in use, and nothing past them is on.
    for (6..most_kinds) |kind| {
        for (0..most_kinds) |other| {
            try expect(!settings.molecules[kind][other] and !settings.molecules[other][kind]);
        }
    }
    // The same seed chooses the same ten; another seed chooses another ten.
    var repeated: Settings = .{ .rules = .{ .kinds = 6 } };
    repeated.chooseMolecules(10, 5);
    try expectEqualDeep(settings.molecules, repeated.molecules);
    var other: Settings = .{ .rules = .{ .kinds = 6 } };
    other.chooseMolecules(10, 6);
    try expectEqual(@as(u32, 10), other.moleculeKindCount());
    try expect(!std.meta.eql(settings.molecules, other.molecules));
    // Fewer pairs than asked for: all of them are on.
    var few: Settings = .{ .rules = .{ .kinds = 2 } };
    few.chooseMolecules(10, 9);
    try expectEqual(@as(u32, 3), few.moleculeKindCount());
    // The ten kinds share the whole crowd between them: still the world's count of particles, in pairs.
    try expectEqual(@as(u32, 32_768), settings.moleculeCount());
    try expectEqual(@as(u32, 65_536), settings.particleCount());
}

test "life_settings: the same settings put the same molecules in the same places, a shorter bond moves them" {
    const first: Settings = .{ .rules = .{ .kinds = 3, .seed = 77 }, .physics = .{ .count = 12 }, .bond_length = 0.2 };
    const closer: Settings = .{ .rules = .{ .kinds = 3, .seed = 77 }, .physics = .{ .count = 12 }, .bond_length = 0.1 };
    var one: [12]Vec = undefined;
    var again: [12]Vec = undefined;
    var near: [12]Vec = undefined;
    first.scatter(&one);
    first.scatter(&again);
    closer.scatter(&near);
    try expectEqualDeep(one, again);
    try expect(!std.meta.eql(one, near));
    // The first particle of a molecule is anywhere, and the second is the bond away from it.
    for (0..6) |molecule| {
        const a: Vec = one[2 * molecule];
        const b: Vec = one[2 * molecule + 1];
        const short: Vec = near[2 * molecule + 1];
        const size: Vec2 = first.world();
        const straight: Vec2 = .{ b[0] - a[0], b[1] - a[1] };
        const way: Vec2 = straight - size * @round(straight / size);
        try expectApproxEqAbs(@as(f32, 0.2), @sqrt(way[0] * way[0] + way[1] * way[1]), 1e-4);
        const close_straight: Vec2 = .{ short[0] - a[0], short[1] - a[1] };
        const close_way: Vec2 = close_straight - size * @round(close_straight / size);
        try expectApproxEqAbs(@as(f32, 0.1), @sqrt(close_way[0] * close_way[0] + close_way[1] * close_way[1]), 1e-4);
    }
}
