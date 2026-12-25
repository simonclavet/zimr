//! life_kernels_3d_tests - the kernels of the room, run as plain Zig on the processor (`zig build test-particle-life`).
//! In a file of their own, so that a change of a test makes no GPU program again.
const std = @import("std");
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;
const dot3 = zm.dot3;
const inf = zm.inf;
const length3 = zm.length3;
const splat = zm.splat;
const life_rules = @import("life_rules.zig");
const Table = life_rules.Table;
const most_kinds = life_rules.most_kinds;
const pullAt = life_rules.pullAt;
const life_settings_3d = @import("life_settings_3d.zig");
const Physics = life_settings_3d.Physics;
const Settings = life_settings_3d.Settings;
const life = @import("life_kernels_3d.zig");
const g = life.g;
const kindOf = life.kindOf;

const particle_count: u32 = 1500;
/// A room five reaches high, where the short way to another is often the one across a seam.
const small: Settings = .{ .shape = 0.8, .physics = .{ .count = particle_count } };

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

/// The place inside the room that is the same as `place`.
fn inRoom(place: Vec) Vec {
    const room: Vec = small.room();
    return place - room * @floor(place / room);
}

/// The way from `from` to `to`, the short one through the seams.
fn shortWay(from: Vec, to: Vec) Vec {
    const room: Vec = small.room();
    const straight: Vec = to - from;
    const way: Vec = straight - room * @round(straight / room);
    return .{ way[0], way[1], way[2], 0 };
}

/// Anywhere in a cube from -1 to 1.
fn anywhere(random: Random) Vec {
    return .{ 2 * random.float(f32) - 1, 2 * random.float(f32) - 1, 2 * random.float(f32) - 1, 0 };
}

/// Particles all over the small room, a crowd of them around its corner, and what `table` says of them.
fn startForTest(seed: u32, table: Table) void {
    const bodies: []Vec = g.B.bodies[0..particle_count];
    g.P = small.params(life.layoutOf(particle_count, small.room()));
    g.B.pairs = life_rules.packTable(table);
    @memset(&g.B.counts, 0);
    small.scatter(bodies);
    var dice: Random.DefaultPrng = .init(seed);
    const random: Random = dice.random();
    for (bodies, g.B.velocity[0..particle_count], 0..) |*body, *velocity, particle| {
        if (particle % 6 == 0) {
            const place: Vec = inRoom(anywhere(random) * splat(0.2));
            body.* = .{ place[0], place[1], place[2], body[3] };
        }
        velocity.* = anywhere(random);
    }
}

test "particle life 3D: every particle feels all its neighbours, across the seams too" {
    const table: Table = life_rules.tableOf(.{ .seed = 3, .variety = 1 });
    startForTest(1, table);
    sortParticles(false);
    const bodies: []const Vec = g.B.sorted[0..particle_count];
    for (bodies, 0..) |mine, particle| {
        var pull: Vec = splat(0);
        var toward_nearest: Vec = splat(0);
        // One is in one's own crowd.
        var crowd: f32 = 1;
        for (bodies, 0..) |theirs, other| {
            const way: Vec = shortWay(mine, theirs);
            const distance: f32 = length3(way);
            if (other == particle or distance == 0) {
                continue;
            }
            const pair: Vec = life_rules.packPair(table[kindOf(mine)][kindOf(theirs)]);
            pull += way * splat(pullAt(distance, pair, g.P.core_push) / distance);
            if (distance < 0.5) {
                toward_nearest += way * splat(1 - distance / 0.5);
                crowd += 1 - distance / 0.5;
            }
        }
        const felt: life.Felt = life.feel(@intCast(particle));
        // The crowd at the corner adds up hundreds of pushes, whole ones.
        try expect(length3(pull - felt.pull) < 0.05);
        try expect(length3(toward_nearest - felt.toward_nearest) < 1e-3);
        try expectApproxEqAbs(crowd, felt.crowd, 1e-3);
    }
}

test "particle life 3D: the same start gives the same life, whatever the order of the threads" {
    const table: Table = life_rules.tableOf(.{ .seed = 4 });
    startForTest(3, table);
    for (0..12) |_| {
        step(false);
    }
    const bodies: [particle_count]Vec = g.B.bodies[0..particle_count].*;
    const velocity: [particle_count]Vec = g.B.velocity[0..particle_count].*;
    const facing: [particle_count]Vec = g.B.facing[0..particle_count].*;
    startForTest(3, table);
    for (0..12) |_| {
        step(true);
    }
    try expectEqualSlices(Vec, &bodies, g.B.bodies[0..particle_count]);
    try expectEqualSlices(Vec, &velocity, g.B.velocity[0..particle_count]);
    try expectEqualSlices(Vec, &facing, g.B.facing[0..particle_count]);
}

test "particle life 3D: a particle that feels nothing goes straight on, and is as lively as it was fast" {
    startForTest(6, @splat(@splat(.{ .pull = 0, .core = 0.2, .reach = 1 })));
    g.P.core_push = 0;
    // Each one's speed can be told from its place, so that a speed given to another would show.
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, *velocity| {
        velocity.* = .{ body[1] - 1, 2 - body[2], body[0] - 2, body[1] };
    }
    step(false);
    const after: []const Vec = g.B.velocity[0..particle_count];
    for (g.B.sorted[0..particle_count], g.B.bodies[0..particle_count], after) |old, new, velocity| {
        const kept: Vec = Vec{ old[1] - 1, 2 - old[2], old[0] - 2, 0 } * splat(g.P.keep);
        const share_of_top: f32 = length3(kept) / g.P.top_speed;
        const expected: Vec = kept / splat(@sqrt(1 + share_of_top * share_of_top));
        try expect(length3(velocity - expected) < 1e-5);
        try expect(length3(shortWay(old, new) - expected * splat(g.P.step_seconds)) < 1e-5);
        try expectEqual(old[3], new[3]);
        const speed: f32 = length3(expected);
        try expectApproxEqAbs(speed + (old[1] - speed) * g.P.remember, velocity[3], 1e-5);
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

test "particle life 3D: nobody is lost, nobody changes kind, and nobody goes too fast, however hard they are pulled" {
    startForTest(4, life_rules.tableOf(.{ .seed = 6, .chase = 1, .variety = 1 }));
    g.P.strength = 40;
    const before: [most_kinds]u32 = census();
    for (0..40) |_| {
        step(false);
    }
    try expectEqual(before, census());
    const room: Vec = small.room();
    var fastest: f32 = 0;
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |body, velocity| {
        const place: Vec = .{ body[0], body[1], body[2], 0 };
        try expect(@reduce(.And, place >= splat(0)) and @reduce(.And, place <= room));
        fastest = @max(fastest, length3(velocity));
    }
    try expect(fastest > 0.9 * g.P.top_speed and fastest <= g.P.top_speed);
}

test "particle life 3D: on a ball's skin one faces outward, and in its middle nowhere" {
    startForTest(5, @splat(@splat(.{ .pull = 0, .core = 0.2, .reach = 1 })));
    g.P.core_push = 0;
    // A ball around the room's corner, one reach to its skin, and as full everywhere.
    var dice: Random.DefaultPrng = .init(5);
    for (g.B.bodies[0..particle_count], g.B.velocity[0..particle_count]) |*body, *velocity| {
        var from_middle: Vec = anywhere(dice.random());
        while (length3(from_middle) > 1) {
            from_middle = anywhere(dice.random());
        }
        const place: Vec = inRoom(from_middle);
        body.* = .{ place[0], place[1], place[2], 0 };
        velocity.* = splat(0);
    }
    step(false);
    // It is full by chance, so nobody looks out quite straight.
    var on_skin: f32 = 0;
    var in_middle: f32 = 0;
    var outward_sum: f32 = 0;
    var middle_sum: f32 = 0;
    for (g.B.bodies[0..particle_count], g.B.facing[0..particle_count]) |body, facing| {
        const from_middle: Vec = shortWay(splat(0), body);
        const height: f32 = length3(from_middle);
        try expect(length3(facing) <= 1.0001);
        if (height > 0.95) {
            const outward: f32 = dot3(facing, from_middle) / height;
            try expect(outward > 0.5);
            outward_sum += outward;
            on_skin += 1;
        } else if (height < 0.4) {
            middle_sum += length3(facing);
            in_middle += 1;
        }
    }
    try expect(on_skin > 100 and in_middle > 50);
    try expect(outward_sum / on_skin > 0.9);
    try expect(middle_sum / in_middle < 0.35);
}

test "particle life 3D: a picture has everybody once, the farthest first, and leaves nothing behind for the next step" {
    startForTest(7, life_rules.tableOf(.{ .seed = 8 }));
    step(false);
    const center: Vec = small.room() * Vec{ 0.9, 0.2, 0.5, 0 };
    g.P.center_x = center[0];
    g.P.center_y = center[1];
    g.P.center_z = center[2];
    for ([_]Vec{ .{ 0, 0, -1, 0 }, .{ 0.6, -0.48, 0.64, 0 } }) |look| {
        g.P.look_x = look[0];
        g.P.look_y = look[1];
        g.P.look_z = look[2];
        runOver(life.countSlices, false);
        life.sumSlices(0);
        runOver(life.placeInSlices, true);
        var is_drawn: [particle_count]bool = @splat(false);
        var farthest_left: f32 = inf(f32);
        for (g.B.places[life.first_drawn..][0..particle_count]) |particle| {
            try expect(!is_drawn[particle]);
            is_drawn[particle] = true;
            const ahead: f32 = dot3(shortWay(center, g.B.bodies[particle]), look);
            // Within one slice, who comes first is chance.
            try expect(ahead < farthest_left + 2e-3);
            farthest_left = @min(farthest_left, ahead);
        }
        for (g.B.counts) |count| {
            try expectEqual(0, count);
        }
    }
}

test "particle life 3D: the smallest room has room for its grid, and the largest is within the buffers" {
    const fewest: u32 = @trunc(Physics.ranges.count[0]);
    const most: u32 = @trunc(Physics.ranges.count[1]);
    try expectEqual(life.most_particles, most);
    for ([_]f32{ 0.5, 0.7, 1, 1.6, 2 }) |shape| {
        const crowded: Settings = .{
            .shape = shape,
            .physics = .{ .count = fewest, .neighbours = Physics.ranges.neighbours[1] },
        };
        // Five cells each way, or a particle would meet the same cell twice. The grid insists on it.
        const low: k.room_grid.Layout = life.layoutOf(fewest, crowded.room());
        try expect(@min(low.columns, low.rows) >= 5);
        const lonely: Settings = .{
            .shape = shape,
            .physics = .{ .count = most, .neighbours = Physics.ranges.neighbours[0] },
        };
        const high: k.room_grid.Layout = life.layoutOf(most, lonely.room());
        try expect(high.columns * high.rows * high.layers <= life.most_cells);
        // As deep as it is wide: the kernels count on it.
        try expectEqual(high.columns, high.layers);
    }
}

test {
    _ = life_settings_3d;
}
