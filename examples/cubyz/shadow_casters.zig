//! examples/cubyz/shadow_casters.zig - which of the boxes in the picture throw a shadow into the light of the sun or
//! the moon (`shaders/thing_shadow.zig`): animals, hikers, firewood, falling trees, but no flames, no smoke, no rain
//! and no snow.
//!
//! Nothing here asks the GPU, so the tests run without one.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

const zm = @import("zm");
const max = zm.max;
const min = zm.min;

const entities_fx = @import("entities_fx.zig");
const land_draws = @import("land_draws.zig");

const OrientedBoxInstance = entities_fx.OrientedBoxInstance;
const Run = land_draws.Run;

/// More would be more draws than the shadows are worth.
pub const most_runs: usize = 16;

/// In meters. A snowflake is shorter (0.042 at most), and the pieces of a broken block are longer until they shrink.
const least_half_length: f32 = 0.045;
/// In meters. A twig is thicker, and a drop of rain is thinner.
const least_half_thickness: f32 = 0.015;
/// The crust of a log that has burned down glows by 0.91 and still throws a shadow; the faintest flame glows by 2.6.
const brightest_glow: f32 = 1.0;

fn castsShadow(box: OrientedBoxInstance) bool {
    const lets_light_through: bool = box.center_pad[3] > 0.0;
    const is_flame: bool = box.half_pad[3] > brightest_glow;
    if (lets_light_through or is_flame) {
        return false;
    }
    const a: f32 = box.half_pad[0];
    const b: f32 = box.half_pad[1];
    const c: f32 = box.half_pad[2];
    const longest: f32 = max(a, max(b, c));
    // The middle one of the three: a board is as wide as that, however thin it is.
    const thickness: f32 = max(min(a, b), min(max(a, b), c));
    return longest >= least_half_length and thickness >= least_half_thickness;
}

/// Puts the boxes that throw a shadow into runs of neighbors, and returns how many runs those are. Where there is room
/// for no more, the last run goes on over what lies between.
pub fn runsOf(boxes: []const OrientedBoxInstance, out_runs: *[most_runs]Run) usize {
    var count: usize = 0;
    var goes_on: bool = false;
    for (boxes, 0..) |box, index| {
        if (!castsShadow(box)) {
            goes_on = false;
            continue;
        }
        const place: u32 = @intCast(index);
        if (!goes_on and count < most_runs) {
            out_runs[count] = .{ .first = place, .count = 0 };
            count += 1;
        }
        goes_on = true;
        const run: *Run = &out_runs[count - 1];
        run.count = place + 1 - run.first;
    }
    return count;
}

fn boxOf(half: [3]f32, glow: f32) OrientedBoxInstance {
    return .fromQuatEmissive(.{ 0.0, 0.0, 0.0 }, half, .{ 0.0, 0.0, 0.0, 1.0 }, .{ 1.0, 1.0, 1.0 }, -1.0, glow);
}

test "firewood, animals and trees throw a shadow; flames, smoke, sparks, rain and snow do not" {
    const twig: OrientedBoxInstance = boxOf(.{ 0.27, 0.028, 0.028 }, 0.0);
    const board: OrientedBoxInstance = boxOf(.{ 0.39, 0.012, 0.18 }, 0.0);
    const block_of_a_tree: OrientedBoxInstance = boxOf(.{ 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0 }, 0.0);
    const ember: OrientedBoxInstance = boxOf(.{ 0.3, 0.06, 0.06 }, 0.91);
    const piece_of_a_block: OrientedBoxInstance = boxOf(.{ 0.046, 0.046, 0.046 }, 0.0);
    const flame: OrientedBoxInstance = boxOf(.{ 0.1, 0.1, 0.3 }, 2.6);
    const spark: OrientedBoxInstance = boxOf(.{ 0.016, 0.016, 0.026 }, 1.0);
    const rain: OrientedBoxInstance = boxOf(.{ 0.008, 0.008, 0.24 }, 0.0);
    const snow: OrientedBoxInstance = boxOf(.{ 0.042, 0.042, 0.0273 }, 0.0);
    const crumb: OrientedBoxInstance = boxOf(.{ 0.02, 0.02, 0.02 }, 0.0);
    var smoke: OrientedBoxInstance = boxOf(.{ 0.2, 0.2, 0.2 }, 0.0);
    smoke.center_pad[3] = 0.6;

    var runs: [most_runs]Run = undefined;
    for ([_]OrientedBoxInstance{ twig, board, block_of_a_tree, ember, piece_of_a_block }) |box| {
        try expectEqual(1, runsOf(&.{box}, &runs));
        try expectEqual(Run{ .first = 0, .count = 1 }, runs[0]);
    }
    for ([_]OrientedBoxInstance{ flame, spark, rain, snow, crumb, smoke }) |box| {
        try expectEqual(0, runsOf(&.{box}, &runs));
    }
    try expectEqual(0, runsOf(&.{}, &runs));

    // Neighbors go together, whatever lies between splits them.
    const boxes = [_]OrientedBoxInstance{ flame, twig, board, flame, rain, block_of_a_tree, ember, smoke };
    try expectEqual(2, runsOf(&boxes, &runs));
    try expectEqual(Run{ .first = 1, .count = 2 }, runs[0]);
    try expectEqual(Run{ .first = 5, .count = 2 }, runs[1]);
}

test "with more runs than there is room for, no box loses its shadow" {
    var boxes: [4 * most_runs]OrientedBoxInstance = undefined;
    for (&boxes, 0..) |*box, index| {
        const glow: f32 = if (index % 2 == 0) 0.0 else 3.0;
        box.* = boxOf(.{ 0.2, 0.2, 0.2 }, glow);
    }
    var runs: [most_runs]Run = undefined;
    try expectEqual(most_runs, runsOf(&boxes, &runs));
    for (0..boxes.len) |index| {
        if (index % 2 == 0) {
            const has_shadow: bool = for (runs) |run| {
                if (index >= run.first and index < run.first + run.count) {
                    break true;
                }
            } else false;
            try expect(has_shadow);
        }
    }
    // The last box shines, and nothing after the last shadow is drawn.
    try expectEqual(boxes.len - 1, runs[most_runs - 1].first + runs[most_runs - 1].count);
}
