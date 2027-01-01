//! molecule_life_kernels_tests - molecule life's kernels and settings, run as plain Zig on the processor
//! (`zig build test-molecule-life`). In a file of their own, so that a change of a test makes no GPU program again.
const std = @import("std");
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const length = zm.length;
const splat2 = zm.splat2;
const life_rules = @import("life_rules.zig");
const Pair = life_rules.Pair;
const Table = life_rules.Table;
const most_kinds = life_rules.most_kinds;
const life_settings = @import("life_settings.zig");
const Physics = life_settings.Physics;
const Settings = life_settings.Settings;
const life = @import("molecule_life_kernels.zig");
const g = life.g;
const kindOf = life.kindOf;
const placeOf = life.placeOf;

const particle_count: u32 = 1200;
const world: Vec2 = .{ 5.5, 4 };
const kind_count: u32 = 5;

const Kernel = fn (u32) void;

/// Runs a kernel over `count` particles, from the first to the last or the other way round, as a GPU's threads
/// might.
fn runOver(count: u32, comptime kernel: Kernel, goes_backwards: bool) void {
    for (0..count) |turn| {
        const particle: usize = if (goes_backwards) count - 1 - turn else turn;
        kernel(@intCast(particle));
    }
}

fn sortParticles(count: u32, goes_backwards: bool) void {
    runOver(count, life.countCells, goes_backwards);
    life.sumCells(0);
    runOver(count, life.placeInCells, goes_backwards);
    runOver(count, life.gather, goes_backwards);
}

fn step(count: u32, goes_backwards: bool) void {
    sortParticles(count, goes_backwards);
    runOver(count, life.link, goes_backwards);
    runOver(count, life.live, goes_backwards);
    runOver(count / 2, life.bond, goes_backwards);
}

/// A world of `count` particles in a square world of `size`, with nothing in the grid yet.
fn startWorld(count: u32, size: Vec2, bond_length: f32) void {
    const layout: k.grid.Layout = life.layoutOf(count, size);
    g.P = .{
        .count = count,
        .columns = layout.columns,
        .rows = layout.rows,
        .cell_width = layout.cell_size[0],
        .cell_height = layout.cell_size[1],
        .step_seconds = 1.0 / 60.0,
        .keep = 0.7,
        .strength = 1,
        .core_push = 12,
        .bond_length = bond_length,
    };
    @memset(&g.B.counts, 0);
    @memset(g.B.velocity[0..count], .{ 0, 0 });
}

/// The body whose number is `id`, wherever the sort has put it.
fn bodyWithId(count: u32, id: u32) Vec {
    for (g.B.bodies[0..count]) |body| {
        const body_id: u32 = @trunc(body[3]);
        if (body_id == id) {
            return body;
        }
    }
    unreachable;
}

/// Particles all over a small world, a crowd of them on one spot across its corner, and what `table` says of them.
/// Their numbers are their places in the order they were made, so each one's partner is the particle whose number is
/// one bit away, as in a world of molecules.
fn startForTest(seed: u64, table: Table) void {
    const layout: k.grid.Layout = life.layoutOf(particle_count, world);
    g.P = .{
        .count = particle_count,
        .columns = layout.columns,
        .rows = layout.rows,
        .cell_width = layout.cell_size[0],
        .cell_height = layout.cell_size[1],
        .step_seconds = 1.0 / 60.0,
        .keep = 0.7,
        .strength = 1,
        .core_push = 12,
    };
    g.B.pairs = life_rules.packTable(table);
    var dice: Random.DefaultPrng = .init(seed);
    const random: Random = dice.random();
    @memset(&g.B.counts, 0);
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count], 0..) |*body, *velocity, particle| {
        var place: Vec2 = world * Vec2{ random.float(f32), random.float(f32) };
        if (particle % 6 == 0) {
            const near_corner: Vec2 = Vec2{ random.float(f32), random.float(f32) } * splat2(0.2) - splat2(0.1);
            place = near_corner - world * @floor(near_corner / world);
        }
        body.* = .{ place[0], place[1], _f32(random.uintLessThan(u32, kind_count)), _f32(particle) };
        velocity.* = .{ random.float(f32) - 0.5, random.float(f32) - 0.5 };
    }
}

/// The way from `from` to `to`, the short one around a world of `size`.
fn shortWayIn(size: Vec2, from: Vec2, to: Vec2) Vec2 {
    const straight: Vec2 = to - from;
    return straight - size * @round(straight / size);
}

/// The same around the usual small world of the tests.
fn shortWay(from: Vec2, to: Vec2) Vec2 {
    return shortWayIn(world, from, to);
}

test "molecule life: the law pushes in the core, is whole half-way to the reach, and nothing past it" {
    const pair: Vec = life_rules.packPair(.{ .pull = -0.8, .core = 0.2, .reach = 0.7 });
    try expectApproxEqAbs(@as(f32, -12), life_rules.pullAt(0, pair, 12), 1e-5);
    try expectApproxEqAbs(@as(f32, -6), life_rules.pullAt(0.1, pair, 12), 1e-5);
    try expectApproxEqAbs(@as(f32, 0), life_rules.pullAt(0.2, pair, 12), 1e-5);
    try expectApproxEqAbs(@as(f32, -0.4), life_rules.pullAt(0.325, pair, 12), 1e-5);
    try expectApproxEqAbs(@as(f32, -0.8), life_rules.pullAt(0.45, pair, 12), 1e-5);
    try expectApproxEqAbs(@as(f32, 0), life_rules.pullAt(0.7, pair, 12), 1e-5);
    try expectEqual(@as(f32, 0), life_rules.pullAt(0.71, pair, 12));
    try expectEqual(@as(f32, 0), life_rules.pullAt(1.4, pair, 12));
}

/// What the law says at `distance`, written the long way: a branch for each part.
fn lawInWords(distance: f32, pair: Pair, core_push: f32) f32 {
    if (distance >= pair.reach) {
        return 0;
    }
    if (distance < pair.core) {
        return -core_push * (pair.core - distance) / pair.core;
    }
    const half_way: f32 = (pair.core + pair.reach) / 2;
    const rises: bool = distance < half_way;
    const share: f32 = if (rises)
        (distance - pair.core) / (half_way - pair.core)
    else
        (pair.reach - distance) / (pair.reach - half_way);
    return share * pair.pull;
}

test "molecule life: every particle feels all its neighbours but its partner, across the seams too" {
    const table: Table = life_rules.tableOf(.{ .seed = 3, .kinds = kind_count, .variety = 1 });
    startForTest(1, table);
    sortParticles(particle_count, false);
    const bodies: []const Vec = g.B.sorted[0..particle_count];
    for (bodies, 0..) |mine, particle| {
        const my_id: u32 = @trunc(mine[3]);
        var right: Vec2 = .{ 0, 0 };
        for (bodies) |theirs| {
            const their_id: u32 = @trunc(theirs[3]);
            // The particle itself is nothing, and so is its partner, the particle whose number is one bit away.
            if (their_id == my_id or their_id == (my_id ^ 1)) {
                continue;
            }
            const way: Vec2 = shortWay(placeOf(mine), placeOf(theirs));
            const distance: f32 = length(way);
            if (distance > 0) {
                const pair: Pair = table[kindOf(mine)][kindOf(theirs)];
                right += way * splat2(lawInWords(distance, pair, g.P.core_push) / distance);
            }
        }
        const found: Vec2 = life.pullOn(@intCast(particle));
        // The crowd at the corner adds up hundreds of pushes, whole ones.
        try expectApproxEqAbs(right[0], found[0], 0.02);
        try expectApproxEqAbs(right[1], found[1], 0.02);
    }
}

test "molecule life: a molecule's two particles do not feel each other, though both feel another" {
    // Three particles: a molecule of kinds 0 and 1 deep in each other's cores, and a stranger of kind 2 a little away.
    // A partner felt would push a particle of the molecule away far harder than the stranger pulls.
    const table: Table = @splat(@splat(.{ .pull = 0.5, .core = 0.4, .reach = 1 }));
    const tiny: Vec2 = .{ 4, 4 };
    const layout: k.grid.Layout = life.layoutOf(3, tiny);
    g.P = .{
        .count = 3,
        .columns = layout.columns,
        .rows = layout.rows,
        .cell_width = layout.cell_size[0],
        .cell_height = layout.cell_size[1],
        .step_seconds = 1.0 / 60.0,
        .keep = 0.7,
        .strength = 1,
        .core_push = 12,
    };
    g.B.pairs = life_rules.packTable(table);
    @memset(&g.B.counts, 0);
    g.B.bodies[0] = .{ 2, 2, 0, 0 };
    g.B.bodies[1] = .{ 2.05, 2, 1, 1 };
    g.B.bodies[2] = .{ 2.5, 2, 2, 2 };
    @memset(g.B.velocity[0..3], .{ 0, 0 });
    sortParticles(3, false);
    for (0..3) |particle| {
        const mine: Vec = g.B.sorted[particle];
        const my_id: u32 = @trunc(mine[3]);
        var right: Vec2 = .{ 0, 0 };
        for (g.B.sorted[0..3]) |theirs| {
            const their_id: u32 = @trunc(theirs[3]);
            if (their_id == my_id or their_id == (my_id ^ 1)) {
                continue;
            }
            const way: Vec2 = shortWayIn(tiny, placeOf(mine), placeOf(theirs));
            const distance: f32 = length(way);
            if (distance > 0) {
                const pair: Pair = table[kindOf(mine)][kindOf(theirs)];
                right += way * splat2(lawInWords(distance, pair, g.P.core_push) / distance);
            }
        }
        const found: Vec2 = life.pullOn(@intCast(particle));
        try expectApproxEqAbs(right[0], found[0], 1e-4);
        try expectApproxEqAbs(right[1], found[1], 1e-4);
        // The two halves of the molecule go toward the stranger, not away from each other: a partner felt at that
        // distance would push its other half out at ten and more.
        if (my_id < 2) {
            try expect(right[0] > 0.05 and @abs(right[1]) < 1e-5);
        }
    }
}

test "molecule life: where all feel the same for each other, their pulls add up to nothing" {
    startForTest(2, life_rules.tableOf(.{ .seed = 5, .chase = 0, .variety = 1 }));
    sortParticles(particle_count, false);
    var sum: Vec2 = .{ 0, 0 };
    var strongest: f32 = 0;
    for (0..particle_count) |particle| {
        const pull: Vec2 = life.pullOn(@intCast(particle));
        sum += pull;
        strongest = @max(strongest, length(pull));
    }
    try expect(strongest > 10);
    try expect(length(sum) < 0.05);
}

test "molecule life: the same start gives the same life, whatever the order of the threads" {
    const table: Table = life_rules.tableOf(.{ .seed = 4 });
    startForTest(3, table);
    for (0..12) |_| {
        step(particle_count, false);
    }
    const bodies: [particle_count]Vec = g.B.bodies[0..particle_count].*;
    const velocity: [particle_count]Vec2 = g.B.velocity[0..particle_count].*;
    startForTest(3, table);
    for (0..12) |_| {
        step(particle_count, true);
    }
    try expectEqualSlices(Vec, &bodies, g.B.bodies[0..particle_count]);
    try expectEqualSlices(Vec2, &velocity, g.B.velocity[0..particle_count]);
}

test "molecule life: a particle that feels nothing goes straight on, at its own speed" {
    startForTest(6, @splat(@splat(.{ .pull = 0, .core = 0.2, .reach = 1 })));
    g.P.core_push = 0;
    // Each one's speed can be told from its place, so that a speed given to another would show.
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, *velocity| {
        velocity.* = .{ body[1] - 1, 2 - body[0] };
    }
    // The bond is left out here: it would pull each molecule back to its bond length.
    sortParticles(particle_count, false);
    runOver(particle_count, life.live, false);
    for (g.B.sorted[0..particle_count], g.B.bodies[0..particle_count]) |old, new| {
        const velocity: Vec2 = Vec2{ old[1] - 1, 2 - old[0] } * splat2(g.P.keep);
        const way: Vec2 = shortWay(placeOf(old), placeOf(new));
        try expectApproxEqAbs(velocity[0] * g.P.step_seconds, way[0], 1e-5);
        try expectApproxEqAbs(velocity[1] * g.P.step_seconds, way[1], 1e-5);
        try expectEqual(old[2], new[2]);
        try expectEqual(old[3], new[3]);
    }
}

test "molecule life: the bond puts the two halves of a molecule a bond length apart, across the seams too" {
    const count: u32 = 4;
    const size: Vec2 = .{ 4, 4 };
    startWorld(count, size, 0.2);
    // Molecule 0 is too far apart, along a line between them. Molecule 1 is too close, across the seam.
    g.B.bodies[0] = .{ 1.0, 1.0, 0, 0 };
    g.B.bodies[1] = .{ 2.0, 1.0, 1, 1 };
    g.B.bodies[2] = .{ 0.05, 3.0, 2, 2 };
    g.B.bodies[3] = .{ 3.95, 3.0, 3, 3 };
    // The sort puts the bodies in the order of their slots, as `live` does before the bond runs.
    sortParticles(count, false);
    for (0..count) |slot| {
        g.B.bodies[slot] = g.B.sorted[slot];
    }
    runOver(count, life.link, false);
    runOver(count / 2, life.bond, false);
    // The middle of each pair stays where it was, the kinds stay, and the bond holds them bond_length apart.
    const middles: [2]Vec2 = .{ .{ 1.5, 1.0 }, .{ 0.0, 3.0 } };
    for (0..2) |molecule| {
        const one: Vec = bodyWithId(count, @intCast(2 * molecule));
        const two: Vec = bodyWithId(count, @intCast(2 * molecule + 1));
        const way: Vec2 = shortWayIn(size, placeOf(one), placeOf(two));
        try expectApproxEqAbs(@as(f32, 0.2), length(way), 1e-4);
        try expectEqual(_f32(2 * molecule), one[2]);
        try expectEqual(_f32(2 * molecule + 1), two[2]);
        const middle: Vec2 = placeOf(one) + way * splat2(0.5);
        const wrapped: Vec2 = middle - size * @floor(middle / size);
        try expectApproxEqAbs(middles[molecule][0], wrapped[0], 1e-4);
        try expectApproxEqAbs(middles[molecule][1], wrapped[1], 1e-4);
    }

    // Two halves that sit on one spot still part, to the bond length, their middle where they were.
    startWorld(count, size, 0.3);
    g.B.bodies[0] = .{ 2.0, 2.0, 0, 0 };
    g.B.bodies[1] = .{ 2.0, 2.0, 1, 1 };
    g.B.bodies[2] = .{ 0.5, 0.5, 2, 2 };
    g.B.bodies[3] = .{ 0.8, 0.5, 3, 3 };
    sortParticles(count, false);
    for (0..count) |slot| {
        g.B.bodies[slot] = g.B.sorted[slot];
    }
    runOver(count, life.link, false);
    runOver(count / 2, life.bond, false);
    const first: Vec = bodyWithId(count, 0);
    const second: Vec = bodyWithId(count, 1);
    const apart: Vec2 = shortWayIn(size, placeOf(first), placeOf(second));
    try expectApproxEqAbs(@as(f32, 0.3), length(apart), 1e-4);
    const middle: Vec2 = placeOf(first) + apart * splat2(0.5);
    try expectApproxEqAbs(@as(f32, 2.0), middle[0], 1e-4);
    try expectApproxEqAbs(@as(f32, 2.0), middle[1], 1e-4);
    // A pair already at its bond length is left alone.
    const before: Vec = bodyWithId(count, 2);
    const after: Vec = bodyWithId(count, 3);
    try expectEqual(_f32(0.5), before[0]);
    try expectEqual(_f32(0.8), after[0]);
}

/// How many particles there are of each kind.
fn census() [most_kinds]u32 {
    var found: [most_kinds]u32 = @splat(0);
    for (g.B.bodies[0..particle_count]) |body| {
        found[kindOf(body)] += 1;
    }
    return found;
}

test "molecule life: nobody is lost, nobody changes kind, and nobody goes too fast, however hard they are pulled" {
    startForTest(4, life_rules.tableOf(.{ .seed = 6, .chase = 1, .variety = 1 }));
    g.P.strength = 40;
    const before: [most_kinds]u32 = census();
    for (0..40) |_| {
        step(particle_count, false);
    }
    try expectEqual(before, census());
    var fastest: f32 = 0;
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, velocity| {
        try expect(body[0] >= 0 and body[0] <= world[0] and body[1] >= 0 and body[1] <= world[1]);
        fastest = @max(fastest, length(velocity));
    }
    try expect(fastest > 0.9 * life.most_speed and fastest <= life.most_speed + 1e-3);
}

test "molecule life: the brush draws in, turns and paints whoever is under it, across the seams, and nobody else" {
    const no_feelings: Table = @splat(@splat(.{ .pull = 0, .core = 0.2, .reach = 1 }));
    startForTest(5, no_feelings);
    g.P.core_push = 0;
    g.P.keep = 1;
    @memset(g.B.velocity[0..particle_count], .{ 0, 0 });
    // Its middle is beside a corner: it reaches over two seams.
    const brush: Vec2 = .{ 0.1, world[1] - 0.2 };
    g.P.brush_x = brush[0];
    g.P.brush_y = brush[1];
    g.P.brush_radius = 0.8;
    g.P.brush_pull = 5;
    g.P.brush_kind = 6;
    sortParticles(particle_count, false);
    runOver(particle_count, life.live, false);
    var touched: u32 = 0;
    for (g.B.sorted[0..particle_count], g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |old, new, v| {
        const way: Vec2 = shortWay(placeOf(old), brush);
        const is_under: bool = length(way) < 0.8;
        try expectEqual(if (is_under) @as(f32, 6) else old[2], new[2]);
        if (is_under and length(way) > 0.01) {
            // Straight to the middle.
            try expect(v[0] * way[0] + v[1] * way[1] > 0);
            try expectApproxEqAbs(@as(f32, 0), v[0] * way[1] - v[1] * way[0], 1e-6);
            touched += 1;
        }
        if (!is_under) {
            try expectEqual(Vec2{ 0, 0 }, v);
        }
    }
    try expect(touched > 100);

    // Stirring goes around the middle, neither in nor out.
    startForTest(5, no_feelings);
    g.P.core_push = 0;
    @memset(g.B.velocity[0..particle_count], .{ 0, 0 });
    g.P.brush_x = brush[0];
    g.P.brush_y = brush[1];
    g.P.brush_radius = 0.8;
    g.P.brush_stir = 5;
    sortParticles(particle_count, false);
    runOver(particle_count, life.live, false);
    for (g.B.sorted[0..particle_count], g.B.velocity[0..particle_count]) |old, v| {
        const way: Vec2 = shortWay(placeOf(old), brush);
        try expectApproxEqAbs(@as(f32, 0), v[0] * way[0] + v[1] * way[1], 1e-6);
    }
}

test "molecule life: the particles of a scattered world feel other molecules and never their own other half" {
    const settings: Settings = .{
        .rules = .{ .seed = 11, .kinds = 4 },
        .bond_length = 0.2,
        .physics = .{ .count = 200, .neighbours = 100 },
    };
    // Four kinds make ten kinds of molecule, and a hundred molecules of two particles each, ten of each kind.
    try expectEqual(@as(u32, 10), settings.moleculeKindCount());
    try expectEqual(@as(u32, 100), settings.moleculeCount());
    const count: u32 = settings.particleCount();
    try expectEqual(@as(u32, 200), count);
    const size: Vec2 = settings.world();
    const layout: k.grid.Layout = life.layoutOf(count, size);
    g.P = .{
        .count = count,
        .columns = layout.columns,
        .rows = layout.rows,
        .cell_width = layout.cell_size[0],
        .cell_height = layout.cell_size[1],
        .step_seconds = 1.0 / 60.0,
        .keep = 0.7,
        .strength = 1,
        .core_push = 12,
    };
    const table: Table = settings.table();
    g.B.pairs = life_rules.packTable(table);
    @memset(&g.B.counts, 0);
    settings.scatter(g.B.bodies[0..count]);
    @memset(g.B.velocity[0..count], .{ 0, 0 });
    sortParticles(count, false);
    const bodies: []const Vec = g.B.sorted[0..count];
    for (bodies, 0..) |mine, particle| {
        const my_id: u32 = @trunc(mine[3]);
        var right: Vec2 = .{ 0, 0 };
        for (bodies) |theirs| {
            const their_id: u32 = @trunc(theirs[3]);
            if (their_id == my_id or their_id == (my_id ^ 1)) {
                continue;
            }
            const way: Vec2 = shortWayIn(size, placeOf(mine), placeOf(theirs));
            const distance: f32 = length(way);
            if (distance > 0) {
                const pair: Pair = table[kindOf(mine)][kindOf(theirs)];
                right += way * splat2(lawInWords(distance, pair, g.P.core_push) / distance);
            }
        }
        const found: Vec2 = life.pullOn(@intCast(particle));
        try expectApproxEqAbs(right[0], found[0], 0.02);
        try expectApproxEqAbs(right[1], found[1], 0.02);
    }
    // Each molecule is a pair of kinds, its two particles bond_length apart, and every pair of kinds that makes one
    // makes ten molecules.
    var made: [most_kinds][most_kinds]u32 = @splat(@splat(0));
    for (0..count / 2) |molecule| {
        var first: ?Vec = null;
        var second: ?Vec = null;
        for (bodies) |body| {
            const id: u32 = @trunc(body[3]);
            if (id == 2 * molecule) {
                first = body;
            }
            if (id == 2 * molecule + 1) {
                second = body;
            }
        }
        const one: Vec = first.?;
        const two: Vec = second.?;
        const way: Vec2 = shortWayIn(size, placeOf(one), placeOf(two));
        try expectApproxEqAbs(settings.bond_length, length(way), 1e-4);
        const low: u32 = @min(kindOf(one), kindOf(two));
        const high: u32 = @max(kindOf(one), kindOf(two));
        try expect(settings.hasMolecule(low, high));
        made[high][low] += 1;
    }
    for (0..4) |mine| {
        for (0..mine + 1) |other| {
            const wanted: u32 = if (settings.hasMolecule(@intCast(other), @intCast(mine))) 10 else 0;
            try expectEqual(wanted, made[mine][other]);
        }
    }
}

test "molecule life: the smallest world one can ask for has room for its grid, in a window of any shape" {
    for ([_]f32{ Physics.ranges.neighbours[0], Physics.ranges.neighbours[1] }) |neighbours| {
        for ([_]f32{ 0.25, 0.3, 0.46, 1, 1.6, 2.17, 4 }) |shape| {
            const settings: Settings = .{
                .shape = shape,
                .physics = .{ .neighbours = neighbours },
            };
            // Five cells each way, or a particle would meet the same cell twice. The grid insists on it.
            const layout: k.grid.Layout = life.layoutOf(settings.particleCount(), settings.world());
            try expect(@min(layout.columns, layout.rows) >= 5);
        }
    }
    // Nobody at all is a world as well, of the same least size.
    const empty: Settings = .{ .shape = 1.6, .molecules = @splat(@splat(false)) };
    try expectEqual(@as(u32, 0), empty.particleCount());
    const layout: k.grid.Layout = life.layoutOf(0, empty.world());
    try expect(@min(layout.columns, layout.rows) >= 5);
}

test {
    _ = life_rules;
    _ = life_settings;
}
