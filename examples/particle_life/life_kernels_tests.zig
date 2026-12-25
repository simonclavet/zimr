//! life_kernels_tests - particle life's kernels, run as plain Zig on the processor (`zig build test-particle-life`).
//! In a file of their own, so that a change of a test makes no GPU program again.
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
const life_search = @import("life_search.zig");
const life_settings = @import("life_settings.zig");
const Physics = life_settings.Physics;
const Settings = life_settings.Settings;
const life_kernels_3d_tests = @import("life_kernels_3d_tests.zig");
const life = @import("life_kernels.zig");
const g = life.g;
const kindOf = life.kindOf;
const placeOf = life.placeOf;

const particle_count: u32 = 1200;
const world: Vec2 = .{ 5.5, 4 };
const kind_count: u32 = 5;

const Kernel = fn (u32) void;

/// Runs a kernel over the particles, from the first to the last or the other way round, as a GPU's threads might.
fn runOver(comptime kernel: Kernel, goes_backwards: bool) void {
    for (0..particle_count) |turn| {
        const particle: usize = if (goes_backwards) particle_count - 1 - turn else turn;
        kernel(@intCast(particle));
    }
}

fn sortParticles(goes_backwards: bool) void {
    runOver(life.countCells, goes_backwards);
    life.sumCells(0);
    runOver(life.placeInCells, goes_backwards);
    runOver(life.gather, goes_backwards);
}

fn step(goes_backwards: bool) void {
    sortParticles(goes_backwards);
    runOver(life.live, goes_backwards);
}

/// Particles all over a small world, a crowd of them on one spot across its corner, and what `table` says of them.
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

/// The way from `from` to `to`, the short one around the world.
fn shortWay(from: Vec2, to: Vec2) Vec2 {
    const straight: Vec2 = to - from;
    return straight - world * @round(straight / world);
}

test "particle life: the law pushes in the core, is whole half-way to the reach, and nothing past it" {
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

test "particle life: every particle feels all its neighbours, across the seams too" {
    const table: Table = life_rules.tableOf(.{ .seed = 3, .kinds = kind_count, .variety = 1 });
    startForTest(1, table);
    sortParticles(false);
    const bodies: []const Vec = g.B.sorted[0..particle_count];
    for (bodies, 0..) |mine, particle| {
        var right: Vec2 = .{ 0, 0 };
        for (bodies, 0..) |theirs, other| {
            const way: Vec2 = shortWay(placeOf(mine), placeOf(theirs));
            const distance: f32 = length(way);
            if (other != particle and distance > 0) {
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

test "particle life: where all feel the same for each other, their pulls add up to nothing" {
    startForTest(2, life_rules.tableOf(.{ .seed = 5, .chase = 0, .variety = 1 }));
    sortParticles(false);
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

test "particle life: the same start gives the same life, whatever the order of the threads" {
    const table: Table = life_rules.tableOf(.{ .seed = 4 });
    startForTest(3, table);
    for (0..12) |_| {
        step(false);
    }
    const bodies: [particle_count]Vec = g.B.bodies[0..particle_count].*;
    const velocity: [particle_count]Vec2 = g.B.velocity[0..particle_count].*;
    startForTest(3, table);
    for (0..12) |_| {
        step(true);
    }
    try expectEqualSlices(Vec, &bodies, g.B.bodies[0..particle_count]);
    try expectEqualSlices(Vec2, &velocity, g.B.velocity[0..particle_count]);
}

test "particle life: a particle that feels nothing goes straight on, at its own speed" {
    startForTest(6, @splat(@splat(.{ .pull = 0, .core = 0.2, .reach = 1 })));
    g.P.core_push = 0;
    // Each one's speed can be told from its place, so that a speed given to another would show.
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, *velocity| {
        velocity.* = .{ body[1] - 1, 2 - body[0] };
    }
    step(false);
    for (g.B.sorted[0..particle_count], g.B.bodies[0..particle_count]) |old, new| {
        const velocity: Vec2 = Vec2{ old[1] - 1, 2 - old[0] } * splat2(g.P.keep);
        const way: Vec2 = shortWay(placeOf(old), placeOf(new));
        try expectApproxEqAbs(velocity[0] * g.P.step_seconds, way[0], 1e-5);
        try expectApproxEqAbs(velocity[1] * g.P.step_seconds, way[1], 1e-5);
        try expectEqual(old[2], new[2]);
        try expectEqual(old[3], new[3]);
    }
}

/// How many particles there are of each kind.
fn census() [most_kinds]u32 {
    var found: [most_kinds]u32 = @splat(0);
    for (g.B.bodies[0..particle_count]) |body| {
        found[kindOf(body)] += 1;
    }
    return found;
}

test "particle life: nobody is lost, nobody changes kind, and nobody goes too fast, however hard they are pulled" {
    startForTest(4, life_rules.tableOf(.{ .seed = 6, .chase = 1, .variety = 1 }));
    g.P.strength = 40;
    const before: [most_kinds]u32 = census();
    for (0..40) |_| {
        step(false);
    }
    try expectEqual(before, census());
    var fastest: f32 = 0;
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, velocity| {
        try expect(body[0] >= 0 and body[0] <= world[0] and body[1] >= 0 and body[1] <= world[1]);
        fastest = @max(fastest, length(velocity));
    }
    try expect(fastest > 0.9 * life.most_speed and fastest <= life.most_speed + 1e-3);
}

test "particle life: the brush draws in, turns and paints whoever is under it, across the seams, and nobody else" {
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
    sortParticles(false);
    runOver(life.live, false);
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
    sortParticles(false);
    runOver(life.live, false);
    for (g.B.sorted[0..particle_count], g.B.velocity[0..particle_count]) |old, v| {
        const way: Vec2 = shortWay(placeOf(old), brush);
        try expectApproxEqAbs(@as(f32, 0), v[0] * way[0] + v[1] * way[1], 1e-6);
    }
}

test "particle life: the smallest world one can ask for has room for its grid, in a window of any shape" {
    const fewest: u32 = @trunc(Physics.ranges.count[0]);
    for ([_]f32{ 250, Physics.ranges.neighbours[1] }) |neighbours| {
        for ([_]f32{ 0.25, 0.3, 0.46, 1, 1.6, 2.17, 4 }) |shape| {
            const settings: Settings = .{
                .shape = shape,
                .physics = .{ .count = fewest, .neighbours = neighbours },
            };
            // Five cells each way, or a particle would meet the same cell twice. The grid insists on it.
            const layout: k.grid.Layout = life.layoutOf(fewest, settings.world());
            try expect(@min(layout.columns, layout.rows) >= 5);
        }
    }
}

test {
    _ = life_kernels_3d_tests;
    _ = life_rules;
    _ = life_search;
    _ = life_settings;
}
