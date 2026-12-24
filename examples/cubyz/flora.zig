//! What grows on the ground, as shapes in meters (`examples/cubyz/flora.zig`).
//!
//! A tree, a thicket or a fallen log is a rule that tells for any place around its foot what is there: wood, leaves or
//! nothing. The generator (`terrain.zig`) asks the rule for the middle of every voxel near the plant, in every chunk
//! the plant touches and at every level of detail. So a tree on the corner of four chunks is whole, and a tree far away
//! is the same tree in coarser cubes. The rules are pure: they read the plant and nothing else.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _usize = zm._usize;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;

const expect = std.testing.expect;

pub const Kind = enum {
    spruce,
    birch,
    oak,
    /// One with berries. Whoever walks into it walks through.
    bush,
    /// A shrub as high as a person, with leaves down to the ground. Nobody gets through without cutting it.
    thicket,
    /// A spruce that is no taller than a thicket yet: all of it is branches.
    young_spruce,
    fallen_log,

    /// Whether it has a trunk that stands.
    pub fn isTree(kind: Kind) bool {
        return switch (kind) {
            .spruce, .birch, .oak => true,
            .bush, .thicket, .young_spruce, .fallen_log => false,
        };
    }
};

pub const Part = enum {
    nothing,
    wood,
    leaves,
};

/// One plant in the world.
pub const Plant = struct {
    kind: Kind,
    /// The block in the middle of its foot, the first one above the ground. A fallen log has its foot at one end.
    foot: [3]i32,
    /// How high the trunk, the thicket or the young spruce stands or how long the log lies, in meters.
    length_m: f32,
    /// From 0 to 1: gives every plant a shape of its own.
    form: f32,
    /// A fallen log lies along x, or else along y, and the ground at its far end is this much higher than at its foot.
    lies_along_x: bool = false,
    rise_m: f32 = 0.0,
    /// A thicket has the leaves of the trees around it: birches, or else oaks.
    is_among_birches: bool = false,
};

/// A box around a plant, in meters from the middle of its foot's lower side.
pub const Box = struct {
    low: Vec3,
    high: Vec3,
};

/// How far to each side a tree reaches from its trunk at most.
pub const widest_crown_m: f32 = 3.0;
/// The longest a log lies.
pub const longest_log_m: f32 = 4.0;
/// How far to each side a thicket, a young spruce or a bush reaches at most.
pub const widest_growth_m: f32 = 1.5;
/// How far a trunk goes on below its foot, so that no light shows under it on a slope.
const root_m: f32 = 0.7;
/// Below this height a spruce has no branches: one walks under them.
const spruce_bare_m: f32 = 2.0;
/// How far the tip of a spruce stands above its trunk.
const spruce_tip_m: f32 = 1.3;
/// Voxels from this size on hide a trunk in the leaves around it.
const coarse_voxel_m: f32 = 1.0;
/// From this size on a bare trunk would be as wide as the whole tree: it has leaves down to the ground.
const coarsest_wood_m: f32 = 2.0;

/// The box that holds the middles of all voxels of side `voxel_m` in which the plant has a part.
pub fn boxOf(plant: Plant, voxel_m: f32) Box {
    return switch (plant.kind) {
        // The ground under coarse voxels is drawn up to a voxel lower, and the trunk goes down to it.
        .spruce, .birch, .oak => .{
            .low = .{ -widest_crown_m, -widest_crown_m, -root_m - voxel_m },
            .high = .{ widest_crown_m, widest_crown_m, plant.length_m + 2.0 },
        },
        .bush => .{ .low = .{ -0.9, -0.9, 0.0 }, .high = .{ 0.9, 0.9, 1.2 } },
        // On a slope they reach down to the ground below their foot.
        .thicket, .young_spruce => .{
            .low = .{ -widest_growth_m, -widest_growth_m, -0.5 * plant.length_m },
            .high = .{ widest_growth_m, widest_growth_m, 1.1 * plant.length_m },
        },
        .fallen_log => .{
            .low = .{ -0.5, -0.5, @min(plant.rise_m, 0.0) },
            .high = .{
                if (plant.lies_along_x) plant.length_m else 0.5,
                if (plant.lies_along_x) 0.5 else plant.length_m,
                @max(plant.rise_m, 0.0) + 1.0,
            },
        },
    };
}

/// The box around what of a plant is in the way of somebody who walks: the trunk of a tree, and all of anything lower.
pub fn boxInTheWay(plant: Plant) Box {
    if (plant.kind.isTree()) {
        return .{ .low = .{ -0.5, -0.5, 0.0 }, .high = .{ 0.5, 0.5, plant.length_m } };
    }
    return boxOf(plant, 0.0);
}

/// How thick a trunk is at this height: thinner toward the top, where only the voxels around its axis are left.
fn trunkRadius(plant: Plant, up_m: f32) f32 {
    const part_of_length: f32 = up_m / plant.length_m;
    return switch (plant.kind) {
        .spruce => if (part_of_length < 0.3) 0.5 else if (part_of_length < 0.65) 0.36 else 0.0,
        .birch => if (part_of_length < 0.5) 0.36 else 0.0,
        .oak => if (part_of_length < 0.6) 0.5 else 0.36,
        .bush, .thicket, .young_spruce, .fallen_log => 0.0,
    };
}

/// Bulges on a round crown, from -1 to 1, each about a meter wide.
fn bulgeAt(place: Vec3, form: f32) f32 {
    return sinRad(place[0] * 2.7 + form * 21.0) *
        sinRad(place[1] * 2.7 + form * 37.0) *
        sinRad(place[2] * 2.7 + form * 53.0);
}

/// Whether a spruce has branches at `place`: rings of them lie one above the other, each widest at its lower end, and
/// wider the farther below the tip.
fn isInSpruceCrown(plant: Plant, place: Vec3) bool {
    const tip_m: f32 = plant.length_m + spruce_tip_m;
    const from_tip_m: f32 = tip_m - place[2];
    if (place[2] < spruce_bare_m or from_tip_m < 0.0) {
        return false;
    }
    const ring: f32 = from_tip_m / (1.05 + 0.25 * plant.form);
    const ring_number: f32 = @trunc(ring);
    const down_the_ring: f32 = ring - ring_number;
    const widest_m: f32 = 0.2 + 2.4 * from_tip_m / (tip_m - spruce_bare_m);
    var reach_m: f32 = widest_m * (0.58 + 0.42 * down_the_ring);
    const from_axis_squared: f32 = place[0] * place[0] + place[1] * place[1];
    if (from_axis_squared > 0.05) {
        // The branches of one ring are longest along x and y, those of the next along the diagonals.
        const between_axes: f32 = place[0] * place[1] / from_axis_squared;
        const along_axes: f32 = 1.0 - 8.0 * between_axes * between_axes;
        const is_even: bool = ring_number * 0.5 == @trunc(ring_number * 0.5);
        reach_m += widest_m * 0.1 * (if (is_even) along_axes else -along_axes);
    }
    return from_axis_squared < reach_m * reach_m;
}

/// A young spruce is a cone of two or three rings of branches, the lowest of which lies on the ground.
fn isInYoungSpruce(plant: Plant, place: Vec3) bool {
    const from_tip_m: f32 = plant.length_m - place[2];
    if (from_tip_m < 0.0) {
        return false;
    }
    const ring: f32 = from_tip_m / (0.7 + 0.2 * plant.form);
    const down_the_ring: f32 = ring - @trunc(ring);
    const widest_m: f32 = 0.6 + 0.2 * plant.length_m;
    const reach_m: f32 = widest_m * @min(from_tip_m / plant.length_m, 1.0) * (0.7 + 0.35 * down_the_ring);
    return place[0] * place[0] + place[1] * place[1] < reach_m * reach_m;
}

/// Whether `place` lies in an egg around the trunk's axis: `middle_m` up, `across_m` to every side, `above_m` and
/// `below_m` from its middle to its ends.
fn isInRoundCrown(
    plant: Plant,
    place: Vec3,
    middle_m: f32,
    across_m: f32,
    above_m: f32,
    below_m: f32,
) bool {
    const from_middle_m: f32 = place[2] - middle_m;
    const x: f32 = place[0] / across_m;
    const y: f32 = place[1] / across_m;
    const z: f32 = from_middle_m / (if (from_middle_m > 0.0) above_m else below_m);
    const from_middle: f32 = sqrt(x * x + y * y + z * z);
    if (from_middle < 0.78 or from_middle > 1.12) {
        return from_middle < 0.78;
    }
    return from_middle < 0.95 + 0.17 * bulgeAt(place, plant.form);
}

fn isInCrown(plant: Plant, place: Vec3) bool {
    return switch (plant.kind) {
        .spruce => isInSpruceCrown(plant, place),
        .birch => isInRoundCrown(plant, place, plant.length_m - 0.7, 1.9 + 0.4 * plant.form, 2.3, 2.0),
        .oak => isInRoundCrown(plant, place, plant.length_m - 0.4, 2.4 + 0.2 * plant.form, 2.1, 1.0),
        .thicket => isInRoundCrown(
            plant,
            place,
            0.45 * plant.length_m,
            0.9 + 0.4 * plant.form,
            0.55 * plant.length_m,
            0.9 * plant.length_m,
        ),
        .young_spruce => isInYoungSpruce(plant, place),
        .bush, .fallen_log => false,
    };
}

fn treePartAt(plant: Plant, place: Vec3, voxel_m: f32) Part {
    const x: f32 = place[0];
    const y: f32 = place[1];
    const up_m: f32 = place[2];
    const half_m: f32 = voxel_m * 0.5;
    // The voxel the trunk's axis runs through always belongs to the tree, so that no tree is lost between voxels.
    const holds_axis: bool = x > -half_m and x <= half_m and y > -half_m and y <= half_m;
    if (voxel_m >= coarse_voxel_m) {
        if (!holds_axis) {
            return if (isInCrown(plant, place)) .leaves else .nothing;
        }
        // The tip of a spruce is much thinner than such a voxel, which stays below it.
        const highest_m: f32 = plant.length_m + (if (plant.kind == .spruce) spruce_tip_m - half_m else 2.0);
        if (up_m < highest_m and isInCrown(plant, .{ 0.0, 0.0, up_m })) {
            return .leaves;
        }
        if (up_m >= @min(plant.length_m, highest_m)) {
            return .nothing;
        }
        return if (voxel_m < coarsest_wood_m) .wood else .leaves;
    }
    const radius_m: f32 = trunkRadius(plant, up_m);
    if (up_m < plant.length_m and (holds_axis or x * x + y * y < radius_m * radius_m)) {
        return .wood;
    }
    return if (isInCrown(plant, place)) .leaves else .nothing;
}

/// A log is round above and flat below, where it lies.
fn logPartAt(plant: Plant, place: Vec3) Part {
    const along_m: f32 = if (plant.lies_along_x) place[0] else place[1];
    const across_m: f32 = if (plant.lies_along_x) place[1] else place[0];
    if (along_m < -0.5 or along_m > plant.length_m - 0.5) {
        return .nothing;
    }
    const ground_m: f32 = plant.rise_m * (along_m + 0.5) / plant.length_m;
    const above_axis_m: f32 = place[2] - ground_m - 0.5;
    if (above_axis_m < 0.0) {
        return if (above_axis_m > -0.5 and @abs(across_m) < 0.5) .wood else .nothing;
    }
    const radius_m: f32 = 0.47;
    return if (across_m * across_m + above_axis_m * above_axis_m < radius_m * radius_m) .wood else .nothing;
}

/// What the plant has at `place`, in meters from the middle of its foot's lower side: the middle of a voxel of side
/// `voxel_m`.
pub fn partAt(plant: Plant, place: Vec3, voxel_m: f32) Part {
    switch (plant.kind) {
        .spruce, .birch, .oak => return treePartAt(plant, place, voxel_m),
        .bush => {
            const x: f32 = place[0];
            const y: f32 = place[1];
            const z: f32 = place[2] - 0.35;
            const radius_m: f32 = 0.55 + 0.2 * plant.form + 0.08 * bulgeAt(place, plant.form);
            const is_leaves: bool = place[2] > 0.0 and x * x + y * y + z * z < radius_m * radius_m;
            return if (is_leaves) .leaves else .nothing;
        },
        .thicket, .young_spruce => {
            const half_m: f32 = voxel_m * 0.5;
            const holds_axis: bool = place[0] > -half_m and
                place[0] <= half_m and
                place[1] > -half_m and
                place[1] <= half_m;
            const is_on_axis: bool = holds_axis and place[2] > 0.0 and place[2] < plant.length_m;
            return if (is_on_axis or isInCrown(plant, place)) .leaves else .nothing;
        },
        .fallen_log => return logPartAt(plant, place),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

/// How many voxels of wood and of leaves something has.
const PartCount = struct { wood: u32, leaves: u32 };

/// A plant in voxels of side `voxel_m`, on a grid that lies `shift_m` off the plant's axis: 8 m to every side and
/// 13 m up.
const Model = struct {
    const side: usize = 48;
    parts: [side][side][side]Part = undefined,
    wood: u32 = 0,
    leaves: u32 = 0,

    /// Where the middle of voxel (`x`, `y`, `z`) lies.
    fn placeOf(
        voxel_m: f32,
        shift_m: Vec3,
        x: usize,
        y: usize,
        z: usize,
    ) Vec3 {
        const middle: i32 = side / 2;
        return .{
            (_f32(_i32(x) - middle)) * voxel_m + shift_m[0],
            (_f32(_i32(y) - middle)) * voxel_m + shift_m[1],
            (_f32(_i32(z)) - 9.5) * voxel_m + shift_m[2],
        };
    }

    fn fill(self: *Model, plant: Plant, voxel_m: f32, shift_m: Vec3) !void {
        self.wood = 0;
        self.leaves = 0;
        const box: Box = boxOf(plant, voxel_m);
        for (0..side) |x| {
            for (0..side) |y| {
                for (0..side) |z| {
                    const place: Vec3 = placeOf(voxel_m, shift_m, x, y, z);
                    const part: Part = partAt(plant, place, voxel_m);
                    self.parts[x][y][z] = part;
                    self.wood += @intFromBool(part == .wood);
                    self.leaves += @intFromBool(part == .leaves);
                    const is_boxed: bool = @reduce(.And, place >= box.low) and @reduce(.And, place <= box.high);
                    // The trunk below the ground is cut off by the box alone.
                    if (part != .nothing and place[2] > box.low[2]) {
                        try expect(is_boxed);
                    }
                }
            }
        }
    }

    /// How many voxels of wood and of leaves have their middles above the ground.
    fn countAboveGround(
        self: *const Model,
        voxel_m: f32,
        shift_m: Vec3,
    ) PartCount {
        var wood: u32 = 0;
        var leaves: u32 = 0;
        for (self.parts, 0..) |slice, x| {
            for (slice, 0..) |row, y| {
                for (row, 0..) |part, z| {
                    if (placeOf(voxel_m, shift_m, x, y, z)[2] > 0.0) {
                        wood += @intFromBool(part == .wood);
                        leaves += @intFromBool(part == .leaves);
                    }
                }
            }
        }
        return .{ .wood = wood, .leaves = leaves };
    }

    /// How many voxels above the ground hang together with the one at the plant's foot, side by side.
    fn countTogether(self: *const Model, foot: [3]usize) u32 {
        var seen: [side][side][side]bool = @splat(@splat(@splat(false)));
        var queue: [side * side * side][3]u8 = undefined;
        var queued: usize = 1;
        queue[0] = .{ @intCast(foot[0]), @intCast(foot[1]), @intCast(foot[2]) };
        seen[foot[0]][foot[1]][foot[2]] = true;
        var done: usize = 0;
        while (done < queued) : (done += 1) {
            for (0..6) |way| {
                var at: [3]i32 = .{ queue[done][0], queue[done][1], queue[done][2] };
                at[way / 2] += if (way % 2 == 0) 1 else -1;
                if (at[0] < 0 or at[1] < 0 or at[2] < _i32(foot[2]) or
                    at[0] >= side or at[1] >= side or at[2] >= side)
                {
                    continue;
                }
                const x: usize = _usize(at[0]);
                const y: usize = _usize(at[1]);
                const z: usize = _usize(at[2]);
                if (!seen[x][y][z] and self.parts[x][y][z] != .nothing) {
                    seen[x][y][z] = true;
                    queue[queued] = .{ @intCast(x), @intCast(y), @intCast(z) };
                    queued += 1;
                }
            }
        }
        return @intCast(queued);
    }
};

const block_m: f32 = 1.0 / 3.0;

test "every plant hangs together in small cubes, and nothing of it floats" {
    var model: Model = .{};
    for ([_]Kind{ .spruce, .birch, .oak, .bush, .thicket, .young_spruce, .fallen_log }) |kind| {
        for (0..24) |which| {
            const form: f32 = _f32(which) / 23.0;
            const plant: Plant = .{
                .kind = kind,
                .foot = .{ 0, 0, 0 },
                .length_m = switch (kind) {
                    .spruce => 6.0 + 2.0 * form,
                    .birch => 5.0 + 2.0 * form,
                    .oak => 4.0 + 2.0 * form,
                    .bush => 0.0,
                    .thicket => 1.2 + 1.1 * form,
                    .young_spruce => 1.4 + 2.0 * form,
                    .fallen_log => 3.0 + form,
                },
                .form = _f32((which * 7) % 24) / 23.0,
                .lies_along_x = which % 2 == 0,
                .rise_m = if (kind == .fallen_log) -1.0 + _f32(which % 7) / 3.0 else 0.0,
            };
            try model.fill(plant, block_m, .{ 0.0, 0.0, 0.0 });
            var above_ground: u32 = 0;
            for (0..Model.side) |x| {
                for (0..Model.side) |y| {
                    for (10..Model.side) |z| {
                        above_ground += @intFromBool(model.parts[x][y][z] != .nothing);
                    }
                }
            }
            // A log that lies downhill reaches below its foot: there the whole of it counts.
            const lowest: usize = if (plant.rise_m < 0.0) 0 else 10;
            const all: u32 = if (plant.rise_m < 0.0) model.wood else above_ground;
            const middle: usize = Model.side / 2;
            try expect(model.parts[middle][middle][10] != .nothing);
            const together: u32 = if (lowest == 10) model.countTogether(.{ middle, middle, 10 }) else blk: {
                // From the far end's lowest voxel upward, everything can be reached.
                for (0..Model.side) |z| {
                    for (0..Model.side) |x| {
                        for (0..Model.side) |y| {
                            if (model.parts[x][y][z] != .nothing) {
                                break :blk model.countTogether(.{ x, y, z });
                            }
                        }
                    }
                }
                unreachable;
            };
            try expect(together == all);
            switch (kind) {
                .spruce, .birch, .oak => try expect(model.wood >= 20 and model.leaves >= 600 and model.leaves <= 2600),
                .bush => try expect(model.wood == 0 and model.leaves >= 12 and model.leaves <= 70),
                .thicket => try expect(model.wood == 0 and above_ground >= 50 and above_ground <= 240),
                .young_spruce => try expect(model.wood == 0 and above_ground >= 25 and above_ground <= 160),
                .fallen_log => try expect(model.leaves == 0 and model.wood >= 55 and model.wood <= 100),
            }
        }
    }
}

test "a tree is the same tree in coarser cubes" {
    var model: Model = .{};
    for ([_]Kind{ .spruce, .birch, .oak }) |kind| {
        const plant: Plant = .{
            .kind = kind,
            .foot = .{ 0, 0, 0 },
            .length_m = if (kind == .oak) 5.0 else 7.0,
            .form = 0.4,
        };
        try model.fill(plant, block_m, .{ 0.0, 0.0, 0.0 });
        const real: PartCount = model.countAboveGround(block_m, .{ 0.0, 0.0, 0.0 });
        const real_m3: f32 = _f32(real.wood + real.leaves) * block_m * block_m * block_m;
        for ([_]f32{ 2.0, 4.0, 8.0 }) |blocks_across| {
            const voxel_m: f32 = blocks_across * block_m;
            // The grid of the coarse cubes lies differently under every tree.
            var sum_m3: f32 = 0.0;
            var fewest: u32 = 1_000_000;
            const tries: usize = 64;
            for (0..tries) |which| {
                const shift_m: Vec3 = .{
                    (_f32(which % 4) - 1.5) * 0.25 * voxel_m,
                    (_f32((which / 4) % 4) - 1.5) * 0.25 * voxel_m,
                    _f32(which / 16) * 0.25 * voxel_m,
                };
                try model.fill(plant, voxel_m, shift_m);
                const coarse: PartCount = model.countAboveGround(voxel_m, shift_m);
                sum_m3 += _f32(coarse.wood + coarse.leaves) * voxel_m * voxel_m * voxel_m;
                fewest = @min(fewest, coarse.leaves);
            }
            const mean_m3: f32 = sum_m3 / _f32(tries);
            // A bare trunk is as wide as one cube: the coarser the cubes, the more it fills.
            const most: f32 = if (blocks_across == 8.0) 2.1 else 1.25;
            try expect(mean_m3 > real_m3 * 0.9 and mean_m3 < real_m3 * most);
            try expect(fewest >= 2);
        }
    }
}
