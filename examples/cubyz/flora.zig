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
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const trunci = zm.trunci;
const voxel = @import("voxel.zig");
const block_m = voxel.block_m;

const expect = std.testing.expect;

pub const Kind = enum {
    spruce,
    /// Tall and slender: a long bare trunk, and a few flat clumps of needles at the top.
    pine,
    birch,
    oak,
    /// Smaller and rounder than an oak, with red leaves.
    maple,
    /// Stands by the water. Its branches hang down around it like a curtain.
    willow,
    /// Only its trunk and the stubs of its branches are left.
    dead_tree,
    /// One with berries. Whoever walks into it walks through.
    bush,
    /// A shrub as high as a person, with leaves down to the ground. One walks around it, or cuts a way.
    thicket,
    /// A spruce that is no taller than a thicket yet: all of it is branches.
    young_spruce,
    fallen_log,
    /// A rock that lies half in the ground.
    boulder,

    /// Whether it has a trunk that stands.
    pub fn isTree(kind: Kind) bool {
        return switch (kind) {
            .spruce, .pine, .birch, .oak, .maple, .willow, .dead_tree => true,
            .bush, .thicket, .young_spruce, .fallen_log, .boulder => false,
        };
    }
};

/// A boulder is all wood here, and rock where it is built.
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
    /// How high the trunk, the thicket, the young spruce or the boulder stands or how long the log lies, in meters.
    length_m: f32,
    /// From 0 to 1: gives every plant a shape of its own.
    form: f32,
    /// How far up a tree has no branches, in meters: one walks under them.
    bare_m: f32 = 0.0,
    /// A trunk is one block wide, or two by two up to some height, the others on the +x and +y side of the foot. A log
    /// that lies is one block thick, or two by two.
    is_thick: bool = false,
    /// A fallen log lies along x, or else along y, and the ground at its far end is this much higher than at its foot.
    lies_along_x: bool = false,
    rise_m: f32 = 0.0,
    /// The trees around a thicket or a log: the one has their leaves, the other their wood.
    among: Kind = .oak,
    /// A boulder in the shade of the woods has moss on it.
    is_mossy: bool = false,
};

/// A box around a plant, in meters from the middle of its foot's lower side.
pub const Box = struct {
    low: Vec3,
    high: Vec3,
};

/// How far to each side a tree reaches from its trunk at most.
pub const widest_crown_m: f32 = 3.4;
/// The longest a log lies.
pub const longest_log_m: f32 = 4.0;
/// How far to each side a thicket, a young spruce, a bush or a boulder reaches at most.
pub const widest_growth_m: f32 = 1.5;
/// How far a trunk goes on below its foot, so that no light shows under it on a slope.
const root_m: f32 = 0.7;
/// How far the tip of a spruce stands above its trunk.
const spruce_tip_m: f32 = 1.3;
/// The clumps of needles that a pine carries one above the other, and how thick each is.
const pine_clumps: f32 = 4.0;
const pine_clump_m: f32 = 0.85;
/// Voxels from this size on hide a trunk in the leaves around it.
const coarse_voxel_m: f32 = 1.0;
/// From this size on a bare trunk would be as wide as the whole tree: only the crown is drawn.
const coarsest_wood_m: f32 = 2.0;

/// The box that holds the middles of all voxels of side `voxel_m` in which the plant has a part.
pub fn boxOf(plant: Plant, voxel_m: f32) Box {
    return switch (plant.kind) {
        // The ground under coarse voxels is drawn up to a voxel lower, and the trunk goes down to it.
        .spruce, .pine, .birch, .oak, .maple, .willow, .dead_tree => .{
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
        .boulder => .{
            .low = .{ -widest_growth_m, -widest_growth_m, -plant.length_m },
            .high = .{ widest_growth_m, widest_growth_m, 1.2 * plant.length_m },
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

/// Whether the trunk is two blocks wide at this height, and not one.
pub fn isThickAt(plant: Plant, up_m: f32) bool {
    const share_of_length: f32 = switch (plant.kind) {
        .spruce => 0.45,
        .pine => 0.60,
        .oak => 0.50,
        .maple, .birch => 0.35,
        .willow => 0.80,
        .dead_tree => 0.30,
        .bush, .thicket, .young_spruce, .fallen_log, .boulder => 0.0,
    };
    return plant.is_thick and up_m < share_of_length * plant.length_m;
}

/// Bulges on something round that reaches `across_m` to every side, from -1 to 1. The larger it is, the wider they are.
fn bulgeAt(place: Vec3, across_m: f32, form: f32) f32 {
    const waves: f32 = 4.5 / across_m;
    return sinRad(place[0] * waves + form * 21.0) *
        sinRad(place[1] * waves + form * 37.0) *
        sinRad(place[2] * waves + form * 53.0);
}

/// Whether a spruce has branches at `place`: rings of them lie one above the other, each widest at its lower end, and
/// wider the farther below the tip.
fn isInSpruceCrown(plant: Plant, place: Vec3) bool {
    const tip_m: f32 = plant.length_m + spruce_tip_m;
    const from_tip_m: f32 = tip_m - place[2];
    if (place[2] < plant.bare_m or from_tip_m < 0.0) {
        return false;
    }
    const ring: f32 = from_tip_m / (1.05 + 0.25 * plant.form);
    const ring_number: f32 = @trunc(ring);
    const down_the_ring: f32 = ring - ring_number;
    const widest_m: f32 = 0.2 + (1.9 + 0.5 * plant.form) * from_tip_m / (tip_m - plant.bare_m);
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

/// Eight ways around a trunk, a turn of an eighth apart.
const ways_around = [8][2]f32{
    .{ 1.0, 0.0 },
    .{ 0.7, 0.7 },
    .{ 0.0, 1.0 },
    .{ -0.7, 0.7 },
    .{ -1.0, 0.0 },
    .{ -0.7, -0.7 },
    .{ 0.0, -1.0 },
    .{ 0.7, -0.7 },
};

/// Whether a pine has needles at `place`: flat clumps, each on another side of the trunk than the one below, and
/// smaller toward the top.
fn isInPineCrown(plant: Plant, place: Vec3) bool {
    const from_bare_m: f32 = place[2] - plant.bare_m;
    const crown_m: f32 = plant.length_m + 0.6 - plant.bare_m;
    if (from_bare_m < 0.0 or from_bare_m > crown_m) {
        return false;
    }
    const apart_m: f32 = (crown_m - pine_clump_m) / (pine_clumps - 1.0);
    const nearest: f32 = @round(@max(from_bare_m - 0.5 * pine_clump_m, 0.0) / apart_m);
    const above_middle_m: f32 = from_bare_m - 0.5 * pine_clump_m - nearest * apart_m;
    const share: f32 = nearest / (pine_clumps - 1.0);
    // The golden angle comes to three of the eight ways, or nearly so.
    const way: [2]f32 = ways_around[trunci(usize, plant.form * 7.99 + 3.0 * nearest) % ways_around.len];
    const across_m: f32 = 2.0 - 0.9 * share;
    const aside_m: f32 = 0.5 * across_m * (1.0 - share);
    const x: f32 = (place[0] - way[0] * aside_m) / across_m;
    const y: f32 = (place[1] - way[1] * aside_m) / across_m;
    // Flat below and round above.
    const z: f32 = above_middle_m / (if (above_middle_m > 0.0) 0.62 * pine_clump_m else 0.52 * pine_clump_m);
    return x * x + y * y + z * z < 1.0 + 0.16 * bulgeAt(place, across_m, plant.form);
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
    // Bulges twice as high as wide: none of them hangs in the air by itself.
    const slower: Vec3 = .{ place[0], place[1], 0.5 * place[2] };
    return from_middle < 0.95 + 0.17 * bulgeAt(slower, across_m, plant.form);
}

/// The crown of a tree with leaves: an egg that begins where the bare trunk ends.
fn isInLeafyCrown(
    plant: Plant,
    place: Vec3,
    across_m: f32,
    above_trunk_m: f32,
) bool {
    const top_m: f32 = plant.length_m + above_trunk_m;
    const middle_m: f32 = lerp(plant.bare_m, top_m, 0.42);
    return place[2] >= plant.bare_m and
        isInRoundCrown(plant, place, middle_m, across_m, top_m - middle_m, 1.12 * (middle_m - plant.bare_m));
}

/// The top of a willow is a dome. From its rim the branches hang down like a curtain, here lower and there higher.
fn isInWillowCrown(plant: Plant, place: Vec3) bool {
    const across_m: f32 = 2.6 + 0.4 * plant.form;
    const rim_m: f32 = plant.length_m - 0.4;
    if (isInRoundCrown(plant, place, rim_m, across_m, 1.7, 0.9)) {
        return true;
    }
    const part_of_way: f32 = sqrt(place[0] * place[0] + place[1] * place[1]) / across_m;
    if (part_of_way < 0.66 or part_of_way > 0.98) {
        return false;
    }
    const wave: f32 = sinRad(5.3 * place[0] + 20.0 * plant.form) * sinRad(4.7 * place[1] + 31.0 * plant.form);
    return place[2] < rim_m and place[2] > lerp(rim_m, plant.bare_m, 0.55 + 0.45 * wave);
}

/// Whether a voxel of a tree's crown, a thicket or a young spruce has its middle at `place`.
fn isInCrown(plant: Plant, place: Vec3, voxel_m: f32) bool {
    return switch (plant.kind) {
        .spruce => isInSpruceCrown(plant, place),
        // Coarse voxels would miss the flat clumps: there they are one slender egg with as many needles.
        .pine => if (voxel_m < coarse_voxel_m)
            isInPineCrown(plant, place)
        else
            isInLeafyCrown(plant, place, 1.25, 0.6),
        .birch => isInLeafyCrown(plant, place, 1.45 + 0.4 * plant.form, 1.5),
        .oak => isInLeafyCrown(plant, place, 2.3 + 0.6 * plant.form, 1.5),
        .maple => isInLeafyCrown(plant, place, 1.9 + 0.4 * plant.form, 1.4),
        .willow => isInWillowCrown(plant, place),
        .thicket => isInRoundCrown(
            plant,
            place,
            0.45 * plant.length_m,
            0.9 + 0.4 * plant.form,
            0.55 * plant.length_m,
            0.9 * plant.length_m,
        ),
        .young_spruce => isInYoungSpruce(plant, place),
        .dead_tree, .bush, .fallen_log, .boulder => false,
    };
}

/// Whether `place` lies on one of the stubs that are left of a dead tree's branches: each a row of blocks away from
/// the trunk.
fn isOnStub(plant: Plant, place: Vec3) bool {
    const layer: f32 = @floor(place[2] / block_m);
    const lowest_layer: f32 = @floor(0.42 * plant.length_m / block_m);
    const which: f32 = (layer - lowest_layer) / 4.0;
    if (which < 0.0 or which != @trunc(which) or place[2] > plant.length_m - 0.5) {
        return false;
    }
    const way: [2]f32 = ways_around[2 * (trunci(usize, plant.form * 3.99 + 3.0 * which) % 4)];
    const along_m: f32 = place[0] * way[0] + place[1] * way[1];
    const across_m: f32 = place[0] * way[1] - place[1] * way[0];
    const reach_m: f32 = block_m * (1.6 + 2.0 * plant.form / (1.0 + which));
    return along_m > 0.0 and along_m < reach_m and @abs(across_m) < 0.5 * block_m;
}

fn treePartAt(plant: Plant, place: Vec3, voxel_m: f32) Part {
    const x: f32 = place[0];
    const y: f32 = place[1];
    const up_m: f32 = place[2];
    const half_m: f32 = voxel_m * 0.5;
    // The voxel the trunk's axis runs through always belongs to the tree, so that no tree is lost between voxels.
    const holds_axis: bool = x > -half_m and x <= half_m and y > -half_m and y <= half_m;
    if (voxel_m >= coarse_voxel_m) {
        if (plant.kind == .dead_tree) {
            return .nothing;
        }
        if (!holds_axis) {
            return if (isInCrown(plant, place, voxel_m)) .leaves else .nothing;
        }
        // The tip of a spruce is much thinner than such a voxel, which stays below it.
        const highest_m: f32 = plant.length_m + (if (plant.kind == .spruce) spruce_tip_m - half_m else 2.0);
        if (up_m < highest_m and isInCrown(plant, .{ 0.0, 0.0, up_m }, voxel_m)) {
            return .leaves;
        }
        return if (up_m < @min(plant.length_m, highest_m) and voxel_m < coarsest_wood_m) .wood else .nothing;
    }
    // The crown lies around the middle of the trunk.
    const aside_m: f32 = if (plant.is_thick) 0.5 * block_m else 0.0;
    const around: Vec3 = .{ x - aside_m, y - aside_m, up_m };
    const is_beside_axis: bool = isThickAt(plant, up_m) and
        @abs(around[0]) < 0.75 * block_m and
        @abs(around[1]) < 0.75 * block_m;
    if (up_m < plant.length_m and (holds_axis or is_beside_axis)) {
        return .wood;
    }
    if (plant.kind == .dead_tree) {
        return if (isOnStub(plant, place)) .wood else .nothing;
    }
    return if (isInCrown(plant, around, voxel_m)) .leaves else .nothing;
}

/// A log follows the ground it lies on, block by block.
fn logPartAt(plant: Plant, place: Vec3, voxel_m: f32) Part {
    const along_m: f32 = if (plant.lies_along_x) place[0] else place[1];
    const across_m: f32 = if (plant.lies_along_x) place[1] else place[0];
    if (along_m < -0.5 or along_m > plant.length_m - 0.5) {
        return .nothing;
    }
    const thickness_m: f32 = if (plant.is_thick) 2.0 * block_m else block_m;
    if (across_m < -0.5 * block_m or across_m > thickness_m - 0.5 * block_m) {
        return .nothing;
    }
    // The ground in blocks, at the two ends of this block. A log one block thick stands on end where that changes.
    const rise: f32 = plant.rise_m / block_m;
    const from: f32 = @round(rise * clamp01((along_m + 0.5 - 0.5 * block_m) / plant.length_m));
    const to: f32 = @round(rise * clamp01((along_m + 0.5 + 0.5 * block_m) / plant.length_m));
    const top: f32 = @max(from, to) + (if (plant.is_thick) @as(f32, 1.0) else 0.0);
    // The highest block that this voxel holds, and how many it holds below that.
    const highest: f32 = @floor(place[2] / block_m + 0.01);
    const more_below: f32 = @round(voxel_m / block_m) - 1.0;
    return if (highest >= @min(from, to) and highest - more_below <= top) .wood else .nothing;
}

/// A boulder is a lump with a flat side here and there. A quarter of it lies below its foot, and more on a slope.
fn boulderPartAt(plant: Plant, place: Vec3) Part {
    const high_m: f32 = plant.length_m;
    const x: f32 = place[0] / (high_m * (0.78 + 0.22 * plant.form));
    const y: f32 = place[1] / (high_m * (1.00 - 0.22 * plant.form));
    const z: f32 = (place[2] - 0.25 * high_m) / (0.80 * high_m);
    const squares: f32 = x * x * x * x + y * y * y * y + z * z;
    return if (squares < 1.0 + 0.22 * bulgeAt(place, 1.5, plant.form)) .wood else .nothing;
}

/// What the plant has at `place`, in meters from the middle of its foot's lower side: the middle of a voxel of side
/// `voxel_m`.
pub fn partAt(plant: Plant, place: Vec3, voxel_m: f32) Part {
    switch (plant.kind) {
        .spruce, .pine, .birch, .oak, .maple, .willow, .dead_tree => return treePartAt(plant, place, voxel_m),
        .bush => {
            const x: f32 = place[0];
            const y: f32 = place[1];
            const z: f32 = place[2] - 0.35;
            const radius_m: f32 = 0.55 + 0.2 * plant.form + 0.08 * bulgeAt(place, 1.5, plant.form);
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
            return if (is_on_axis or isInCrown(plant, place, voxel_m)) .leaves else .nothing;
        },
        .fallen_log => return logPartAt(plant, place, voxel_m),
        .boulder => return boulderPartAt(plant, place),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

/// How many voxels of wood and of leaves something has.
const PartCount = struct { wood: u32, leaves: u32 };

/// A plant in voxels of side `voxel_m`, on a grid that lies `shift_m` off the plant's axis: in small cubes, 5 m to
/// every side and 18 m up.
const Model = struct {
    const side: usize = 32;
    const height: usize = 64;
    /// The lowest voxel above the ground.
    const lowest: usize = 10;
    parts: [side][side][height]Part = undefined,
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
                for (0..height) |z| {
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
        var seen: [side][side][height]bool = @splat(@splat(@splat(false)));
        var queue: [side * side * height][3]u8 = undefined;
        var queued: usize = 1;
        queue[0] = .{ @intCast(foot[0]), @intCast(foot[1]), @intCast(foot[2]) };
        seen[foot[0]][foot[1]][foot[2]] = true;
        var done: usize = 0;
        while (done < queued) : (done += 1) {
            for (0..6) |way| {
                var at: [3]i32 = .{ queue[done][0], queue[done][1], queue[done][2] };
                at[way / 2] += if (way % 2 == 0) 1 else -1;
                if (at[0] < 0 or at[1] < 0 or at[2] < _i32(foot[2]) or
                    at[0] >= side or at[1] >= side or at[2] >= height)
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

/// One plant of each kind in `count` sizes and shapes, about as they grow.
fn sampleOf(kind: Kind, which: usize, count: usize) Plant {
    const size: f32 = _f32(which) / _f32(count - 1);
    const length_m: f32 = switch (kind) {
        .spruce => 8.0 + 6.0 * size,
        .pine => 9.0 + 5.4 * size,
        .birch => 7.0 + 4.0 * size,
        .oak => 6.5 + 4.0 * size,
        .maple => 6.0 + 3.0 * size,
        .willow => 4.0 + 1.2 * size,
        .dead_tree => 4.0 + 5.0 * size,
        .bush => 0.0,
        .thicket => 1.2 + 1.1 * size,
        .young_spruce => 1.4 + 2.0 * size,
        .fallen_log => 3.0 + size,
        .boulder => 0.6 + 0.8 * size,
    };
    return .{
        .kind = kind,
        .foot = .{ 0, 0, 0 },
        .length_m = length_m,
        .form = _f32((which * 7) % count) / _f32(count - 1),
        .bare_m = switch (kind) {
            .spruce => 2.2 + 1.2 * size,
            .pine => 0.6 * length_m,
            .birch => 0.4 * length_m,
            .oak, .maple => 2.8 + size,
            .willow => 1.2 + 0.5 * size,
            else => 0.0,
        },
        .is_thick = which % 3 == 0,
        .lies_along_x = which % 2 == 0,
        .rise_m = if (kind == .fallen_log) -1.0 + _f32(which % 7) / 3.0 else 0.0,
    };
}

const all_kinds = std.enums.values(Kind);

test "every plant hangs together in small cubes, and nothing of it floats" {
    var model: Model = .{};
    for (all_kinds) |kind| {
        for (0..24) |which| {
            const plant: Plant = sampleOf(kind, which, 24);
            try model.fill(plant, block_m, .{ 0.0, 0.0, 0.0 });
            var above_ground: u32 = 0;
            for (model.parts) |slice| {
                for (slice) |row| {
                    for (row[Model.lowest..]) |part| {
                        above_ground += @intFromBool(part != .nothing);
                    }
                }
            }
            // A log that lies downhill reaches below its foot: there the whole of it counts.
            const all: u32 = if (plant.rise_m < 0.0) model.wood else above_ground;
            const middle: usize = Model.side / 2;
            try expect(model.parts[middle][middle][Model.lowest] != .nothing);
            const together: u32 = blk: {
                if (plant.rise_m >= 0.0) {
                    break :blk model.countTogether(.{ middle, middle, Model.lowest });
                }
                // From the far end's lowest voxel upward, everything can be reached.
                for (0..Model.height) |z| {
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
            const wood: u32 = model.wood;
            const leaves: u32 = model.leaves;
            const fits: bool = switch (kind) {
                .spruce, .pine, .birch, .oak, .maple, .willow => wood >= 12 and leaves >= 180 and leaves <= 3600,
                .dead_tree => leaves == 0 and wood >= 14 and wood <= 110,
                .bush => wood == 0 and leaves >= 12 and leaves <= 70,
                .thicket => wood == 0 and above_ground >= 50 and above_ground <= 240,
                .young_spruce => wood == 0 and above_ground >= 25 and above_ground <= 160,
                .fallen_log => leaves == 0 and wood >= 9 and wood <= 60,
                .boulder => leaves == 0 and above_ground >= 12 and above_ground <= 420,
            };
            try expect(fits);
        }
    }
}

test "a trunk is one block wide or two, and one walks under the branches" {
    var model: Model = .{};
    var thick: u32 = 0;
    for (all_kinds) |kind| {
        if (!kind.isTree()) {
            continue;
        }
        for (0..24) |which| {
            const plant: Plant = sampleOf(kind, which, 24);
            try model.fill(plant, block_m, .{ 0.0, 0.0, 0.0 });
            const is_stubby: bool = kind == .dead_tree;
            for (Model.lowest..Model.height) |z| {
                var wood: u32 = 0;
                var leaves: u32 = 0;
                for (model.parts) |slice| {
                    for (slice) |row| {
                        wood += @intFromBool(row[z] == .wood);
                        leaves += @intFromBool(row[z] == .leaves);
                    }
                }
                const up_m: f32 = (_f32(z - Model.lowest) + 0.5) * block_m;
                if (up_m < plant.length_m) {
                    const is_square: bool = wood == 1 or (plant.is_thick and wood == 4);
                    try expect(is_square or (is_stubby and up_m > 1.6));
                    thick += @intFromBool(wood == 4);
                } else {
                    try expect(wood == 0);
                }
                if (up_m < plant.bare_m) {
                    try expect(leaves == 0);
                }
            }
        }
    }
    try expect(thick > 100);
}

test "a tree is the same tree in coarser cubes" {
    var model: Model = .{};
    for (all_kinds) |kind| {
        if (!kind.isTree() or kind == .dead_tree) {
            continue;
        }
        const plant: Plant = sampleOf(kind, 9, 24);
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
            const most: f32 = if (blocks_across == 8.0) 1.5 else 1.25;
            try expect(mean_m3 > real_m3 * 0.9 and mean_m3 < real_m3 * most);
            try expect(fewest >= @as(u32, if (blocks_across == 8.0) 1 else 3));
        }
    }
}
