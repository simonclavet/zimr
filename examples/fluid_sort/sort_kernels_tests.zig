//! sort_kernels_tests - the fluid's kernels, run as plain Zig on the processor (`zig build test-fluid-sort`). In a file
//! of their own, so that a change of a test makes no GPU program again.
const std = @import("std");
const Random = std.Random;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const dot = zm.dot;
const length = zm.length;
const splat2 = zm.splat2;
const fluid = @import("sort_kernels.zig");
const g = fluid.g;
const reach = fluid.reach;

const particle_count: u32 = 1500;

/// The panel's defaults, and a pointer that pulls.
const test_params: fluid.Params = .{
    .count = particle_count,
    .rest_density = 15.39,
    .far_stiffness = 0.009,
    .near_stiffness = 0.028,
    .gravity_x = 0.01,
    .gravity_y = 0.097,
    .viscosity = 0.017,
    .pointer_x = 400,
    .pointer_y = 300,
    .pointer_force = -3,
    .wall_stop = 1,
    .wall_friction = 0.25,
};

const Kernel = fn (u32) void;

/// Runs a kernel over the particles, from the first to the last or the other way round, as a GPU's threads might.
fn runOver(comptime kernel: Kernel, goes_backwards: bool) void {
    for (0..particle_count) |turn| {
        const particle: usize = if (goes_backwards) particle_count - 1 - turn else turn;
        kernel(@intCast(particle));
    }
}

fn sortParticles(goes_backwards: bool) void {
    runOver(fluid.countCells, goes_backwards);
    fluid.sumCells(0);
    runOver(fluid.placeInCells, goes_backwards);
    runOver(fluid.gather, goes_backwards);
}

fn step(goes_backwards: bool) void {
    runOver(fluid.accelerate, goes_backwards);
    runOver(fluid.viscosity, goes_backwards);
    sortParticles(goes_backwards);
    runOver(fluid.density, goes_backwards);
    runOver(fluid.pressure, goes_backwards);
}

/// Particles all over the box, some against its walls, and a crowd of 200 on two pixels: more in one cell than any
/// fluid at rest has. Sorted, so that `viscosity` finds the neighbours it would find in the middle of a run.
fn startForTest(seed: u64) void {
    g.P = test_params;
    var dice: Random.DefaultPrng = .init(seed);
    const random: Random = dice.random();
    @memset(&g.B.counts, 0);
    @memset(&g.B.density, .{ 0, 0 });
    for (g.B.ahead[0..particle_count], 0..) |*position, particle| {
        const anywhere: Vec2 = .{ random.float(f32), random.float(f32) };
        const is_in_crowd: bool = particle % 7 == 0;
        position.* = if (is_in_crowd) Vec2{ 410, 310 } + anywhere * splat2(2) else fluid.domain * anywhere;
    }
    sortParticles(false);
    g.B.position = g.B.sorted;
    for (g.B.velocity[0..particle_count]) |*velocity| {
        velocity.* = Vec2{ random.float(f32) - 0.5, random.float(f32) - 0.5 } * splat2(12);
    }
}

/// How close two places are: 1 at the same place, 0 at a reach or more from each other.
fn closenessOf(one: Vec2, other: Vec2) f32 {
    return @max(0, 1 - length(other - one) / reach);
}

test "fluid: two particles that come together slow down, and everybody's neighbours are found" {
    startForTest(1);
    // As strong as the panel goes: many pairs would bounce without the limit.
    g.P.viscosity = 0.5;
    runOver(fluid.accelerate, false);
    const position: []const Vec2 = g.B.position[0..particle_count];
    const velocity: []const Vec2 = g.B.velocity[0..particle_count];
    runOver(fluid.viscosity, false);
    for (position, velocity, g.B.ahead[0..particle_count]) |mine, start_velocity, ahead| {
        // Everybody, in the order of the cells: the kernel's own order.
        var right: Vec2 = start_velocity;
        for (position, velocity) |theirs, their_velocity| {
            const closeness: f32 = closenessOf(mine, theirs);
            const distance: f32 = length(theirs - mine);
            if (closeness == 0 or distance < 0.1) {
                continue;
            }
            const direction: Vec2 = (theirs - mine) / splat2(distance);
            const closing: f32 = dot(right - their_velocity, direction);
            if (closing > 0) {
                const wanted: f32 = g.P.viscosity * @min(1, 2 * closeness) * closing * closing;
                right -= direction * splat2(@min(wanted, closing) / 2);
            }
        }
        try expectApproxEqAbs(mine[0] + right[0], ahead[0], 1e-2);
        try expectApproxEqAbs(mine[1] + right[1], ahead[1], 1e-2);
    }
}

test "fluid: the sort moves whole particles, and the densities are those of a look at everybody" {
    startForTest(2);
    runOver(fluid.accelerate, false);
    runOver(fluid.viscosity, false);
    sortParticles(false);
    // Every particle is there once, with the place it comes from.
    var is_found: [particle_count]bool = @splat(false);
    for (g.B.before[0..particle_count], g.B.sorted[0..particle_count]) |before, sorted| {
        const particle: usize = for (g.B.position[0..particle_count], 0..) |position, index| {
            if (position[0] == before[0] and position[1] == before[1] and !is_found[index]) {
                break index;
            }
        } else return error.ParticleLost;
        is_found[particle] = true;
        try expectEqual(g.B.ahead[particle], sorted);
    }
    runOver(fluid.density, false);
    var most_crowded: f32 = 0;
    for (g.B.sorted[0..particle_count], g.B.density[0..particle_count], 0..) |mine, density, particle| {
        var right: Vec2 = .{ 0, 0 };
        for (g.B.sorted[0..particle_count], 0..) |theirs, other| {
            const closeness: f32 = if (other == particle) 0 else closenessOf(mine, theirs);
            right += Vec2{ closeness * closeness, closeness * closeness * closeness };
        }
        try expectApproxEqAbs(right[0], density[0], 1e-2);
        try expectApproxEqAbs(right[1], density[1], 1e-2);
        most_crowded = @max(most_crowded, right[0]);
    }
    // The crowd is there: a particle of it feels more than 64 others.
    try expect(most_crowded > 64);
}

test "fluid: the push is the paper's, summed over everybody" {
    startForTest(6);
    sortParticles(false);
    runOver(fluid.density, false);
    const sorted: []const Vec2 = g.B.sorted[0..particle_count];
    const densities: []const Vec2 = g.B.density[0..particle_count];
    var checked: u32 = 0;
    for (sorted, densities, 0..) |mine, my_density, particle| {
        var right: Vec2 = .{ 0, 0 };
        var is_on_another: bool = false;
        for (sorted, densities, 0..) |theirs, their_density, other| {
            const distance: f32 = length(theirs - mine);
            if (other == particle or distance >= reach) {
                continue;
            }
            // Two at the same place are pushed in a direction of the kernel's own choice.
            is_on_another = is_on_another or distance <= 0.5;
            const q: f32 = 1 - distance / reach;
            const my_pressure: f32 = test_params.far_stiffness * (my_density[0] - test_params.rest_density);
            const their_pressure: f32 = test_params.far_stiffness * (their_density[0] - test_params.rest_density);
            const nearest: f32 = test_params.near_stiffness * (my_density[1] + their_density[1]);
            const displacement: f32 = (my_pressure + their_pressure) * q + nearest * q * q;
            right -= (theirs - mine) / splat2(@max(distance, 0.01)) * splat2(displacement / 2);
        }
        if (!is_on_another) {
            const push: Vec2 = fluid.pushOf(@intCast(particle));
            try expectApproxEqAbs(right[0], push[0], 1e-2);
            try expectApproxEqAbs(right[1], push[1], 1e-2);
            checked += 1;
        }
    }
    try expect(checked > 1000);
}

test "fluid: what one particle pushes, it is pushed back" {
    startForTest(3);
    sortParticles(false);
    runOver(fluid.density, false);
    var sum: Vec2 = .{ 0, 0 };
    var strength: f32 = 0;
    for (0..particle_count) |particle| {
        const push: Vec2 = fluid.pushOf(@intCast(particle));
        sum += push;
        strength += length(push);
    }
    try expect(strength > 100);
    try expect(length(sum) < 1e-5 * strength);
}

test "fluid: the luck of the threads changes nothing" {
    var results: [2][3][particle_count]Vec2 = undefined;
    for (&results, [_]bool{ false, true }) |*result, goes_backwards| {
        startForTest(4);
        for (0..5) |_| {
            step(goes_backwards);
        }
        result.* = .{
            g.B.position[0..particle_count].*,
            g.B.velocity[0..particle_count].*,
            g.B.density[0..particle_count].*,
        };
    }
    for (results[0], results[1]) |forwards, backwards| {
        try expectEqualSlices(Vec2, &forwards, &backwards);
    }
}

test "fluid: pulled as hard as the pointer can, everybody stays in the box" {
    startForTest(5);
    for (0..60) |_| {
        step(false);
    }
    var is_any_at_the_floor: bool = false;
    for (g.B.position[0..particle_count], g.B.velocity[0..particle_count]) |position, velocity| {
        // Comparisons with a number that is not one are false, so a lost particle fails here too.
        try expect(position[0] >= 1.5 and position[0] <= fluid.domain[0] - 1.5);
        try expect(position[1] >= 1.5 and position[1] <= fluid.domain[1] - 1.5);
        try expect(length(velocity) <= 40.001);
        is_any_at_the_floor = is_any_at_the_floor or position[1] > fluid.domain[1] - reach;
    }
    try expect(is_any_at_the_floor);
    for (g.B.counts) |count| {
        try expectEqual(@as(u32, 0), count);
    }
}

test "fluid: a wall takes what goes into it, and rubs what goes along it" {
    // One particle alone, thrown at the floor.
    g.P = test_params;
    g.P.count = 1;
    g.B.sorted[0] = .{ 450, 700 };
    g.B.before[0] = .{ 440, 590 };
    @memset(&g.B.places, 0);
    fluid.pressure(0);
    try expectApproxEqAbs(fluid.domain[1] - 1.5, g.B.position[0][1], 1e-4);
    try expectEqual(@as(f32, 0), g.B.velocity[0][1]);
    try expectApproxEqAbs(10 * (1 - test_params.wall_friction), g.B.velocity[0][0], 1e-4);
    try expectApproxEqAbs(_f32(450), g.B.position[0][0], 1e-4);
}
