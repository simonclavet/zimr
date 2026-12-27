//! Deterministic procedural terrain generator (`examples/cubyz/terrain.zig`).
//!
//! Adapted from PixelGuys/Cubyz (`src/random.zig` and `src/server/terrain/**`), licensed under
//! GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Instead of spreading worldgen across dozens of files and global noise caches, everything lives
//! in one flat, pure-function module. Every entry point takes `*const TerrainGenerator` and touches
//! zero global or thread-local state. What lies in a voxel depends on the world's seed, the voxel's place and its
//! size, and on nothing else, so the same code runs on the dedicated server, on the main thread and inside
//! `zimr.jobs` Web Workers (no `SharedArrayBuffer` or COOP/COEP needed).
//!
//! How it stays fast:
//!   1. The chunks of a column stand on the same ground: `ColumnPlan` works out its heights, its biomes and its
//!      plants once for all of them.
//!   2. The noise is hashed once for each corner of its lattices that a box of voxels touches, not once a voxel.
//!   3. Voxels are written into flat arrays, and a chunk is bit-packed once at the end.

const std = @import("std");
const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _i32 = zm._i32;
const ceili = zm.ceili;
const clamp01 = zm.clamp01;
const floori = zm.floori;
const _usize = zm._usize;
const smoothStep = zm.smoothStep;
const splat3 = zm.splat3;
const caves = @import("caves.zig");
const flora = @import("flora.zig");
const landmarks = @import("landmarks.zig");
const noise = @import("noise.zig");
const ChunkNoiseLattice3D = noise.ChunkNoiseLattice3D;
const ColumnMap = noise.ColumnMap;
const SpatialRng = noise.SpatialRng;
const fillColumnMap = noise.fillColumnMap;
const lerpF32 = noise.lerpF32;
const map_side = noise.map_side;
const metersAt = noise.metersAt;
const sampleFbm2D = noise.sampleFbm2D;
const sampleRidged2D = noise.sampleRidged2D;
const sampleSmoothNoise2D = noise.sampleSmoothNoise2D;
const stream_chute = @import("stream_chute.zig");
const voxel = @import("voxel.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// `count` meters in blocks.
fn inBlocks(comptime count: comptime_int) comptime_int {
    return count * voxel.blocks_per_m;
}

/// The same for a number that is not known before the program runs.
fn inBlocksAt(count: i32) i32 {
    return count * voxel.blocks_per_m;
}

/// Five continuous climate axes evaluated per `(x, y)` column to pick a biome smoothly.
pub const ClimateSample = struct {
    temperature: f32, // 0 = polar cold, 1 = desert hot
    continentality: f32, // 0 = deep ocean, 1 = high inland
    humidity: f32, // 0 = arid dry, 1 = lush wet
    vegetation: f32, // 0 = barren, 1 = dense forest
    mountainness: f32, // 0 = flat plain, 1 = alpine peak
};

/// Seven surface biomes rendered in the HUD (`game_ui.zig`) and used to pick surface blocks and trees.
pub const BiomeKind = enum(u8) {
    ocean = 0,
    beach = 1,
    plains = 2,
    forest = 3,
    desert = 4,
    snow_tundra = 5,
    alpine_peaks = 6,
};

/// What covers the land of one `BiomeKind`.
pub const BiomeParameters = struct {
    kind: BiomeKind,
    top_block_type: u16,
    subsoil_block_type: u16,
    /// In blocks.
    subsoil_depth: i32,
    /// How likely a tree is to sprout in a square meter outside of thick woods (`TerrainGenerator.woodsAt`).
    tree_chance: f32,
};

/// How a country rises and falls: its height without any noise, and how far each noise moves it, in meters.
const LandShape = struct {
    base_m: f32,
    hills_m: f32,
    mountains_m: f32,
    bumps_m: f32,

    /// This shape where `share` is 0, the other one where it is 1.
    fn toward(self: LandShape, other: LandShape, share: f32) LandShape {
        return .{
            .base_m = lerpF32(self.base_m, other.base_m, share),
            .hills_m = lerpF32(self.hills_m, other.hills_m, share),
            .mountains_m = lerpF32(self.mountains_m, other.mountains_m, share),
            .bumps_m = lerpF32(self.bumps_m, other.bumps_m, share),
        };
    }
};
const ocean_shape: LandShape = .{ .base_m = -9.0, .hills_m = 8.0, .mountains_m = 4.0, .bumps_m = 2.0 };
const beach_shape: LandShape = .{ .base_m = 0.9, .hills_m = 3.0, .mountains_m = 2.0, .bumps_m = 1.5 };
const plains_shape: LandShape = .{ .base_m = 4.5, .hills_m = 10.0, .mountains_m = 12.0, .bumps_m = 2.5 };
const forest_shape: LandShape = .{ .base_m = 7.2, .hills_m = 16.0, .mountains_m = 22.0, .bumps_m = 3.5 };
const desert_shape: LandShape = .{ .base_m = 5.4, .hills_m = 14.0, .mountains_m = 12.0, .bumps_m = 2.5 };
const tundra_shape: LandShape = .{ .base_m = 6.3, .hills_m = 12.0, .mountains_m = 18.0, .bumps_m = 3.0 };
const alpine_shape: LandShape = .{ .base_m = 21.6, .hills_m = 22.0, .mountains_m = 76.0, .bumps_m = 6.0 };

/// How the land is shaped where the climate is `climate`. One country passes into the next over a few dozen meters, so
/// no wall stands along their border.
fn shapeOf(climate: ClimateSample) LandShape {
    const is_wooded: f32 = smoothStep(0.42, 0.58, climate.vegetation);
    const is_dry: f32 = smoothStep(0.61, 0.69, climate.temperature) * (1.0 - smoothStep(0.41, 0.49, climate.humidity));
    const is_cold: f32 = 1.0 - smoothStep(0.29, 0.37, climate.temperature);
    const inland: LandShape = plains_shape
        .toward(forest_shape, is_wooded)
        .toward(desert_shape, is_dry)
        .toward(tundra_shape, is_cold)
        .toward(alpine_shape, smoothStep(0.48, 0.86, climate.mountainness));
    const land: LandShape = beach_shape.toward(inland, smoothStep(0.40, 0.48, climate.continentality));
    return ocean_shape.toward(land, smoothStep(0.33, 0.39, climate.continentality));
}

/// The noises at one column of blocks, each from 0 to 1. A level that is too coarse for one of them leaves it out.
const ColumnNoise = struct {
    hill: f32,
    rough: f32 = 0.5,
    stream: f32 = 0.0,
    outline: f32 = 0.5,
    ridge: f32 = 0.36,
};

/// Result of evaluating a single `(world_x, world_y)` column of blocks via `TerrainGenerator.sampleColumn`.
/// The heights are blocks: the highest one of the ground, and the highest one of the water where it stands higher.
pub const ColumnSample = struct {
    climate: ClimateSample,
    biome: BiomeParameters,
    surface_height: i32,
    water_level_z: i32 = 0,
    is_stream: bool = false,
    /// What a lake or a mountain near by makes of the column (`landmarks.zig`).
    imprint: landmarks.Imprint = .{},

    /// Whether water stands over the ground.
    pub fn isWet(self: *const ColumnSample) bool {
        return self.is_stream or self.surface_height <= self.water_level_z;
    }
};

/// Whether the trees of a place keep their needles: in cold lands and on high ground.
fn isNeedleLand(biome: BiomeKind, temperature: f32, surface_m: f32) bool {
    return biome == .snow_tundra or biome == .alpine_peaks or surface_m >= 26.0 or temperature < 0.46;
}

/// How large the trees of one kind grow.
const TreeSizes = struct {
    /// The trunks of the lowest and of the highest of them, in meters.
    lowest_m: f32,
    highest_m: f32,
    /// How far up they have no branches: so many meters, and this share of the trunk. One walks under all of them.
    bare_m: f32,
    bare_share: f32,
    /// Trunks longer than this are two blocks wide.
    thick_from_m: f32,

    fn of(kind: flora.Kind) TreeSizes {
        return switch (kind) {
            .spruce => .{
                .lowest_m = 7.5,
                .highest_m = 14.0,
                .bare_m = 1.7,
                .bare_share = 0.11,
                .thick_from_m = 11.2,
            },
            .pine => .{
                .lowest_m = 9.0,
                .highest_m = 14.4,
                .bare_m = 0.0,
                .bare_share = 0.58,
                .thick_from_m = 11.0,
            },
            .birch => .{
                .lowest_m = 7.0,
                .highest_m = 10.6,
                .bare_m = 0.0,
                .bare_share = 0.38,
                .thick_from_m = 10.0,
            },
            .oak => .{
                .lowest_m = 6.5,
                .highest_m = 10.5,
                .bare_m = 1.5,
                .bare_share = 0.18,
                .thick_from_m = 8.2,
            },
            .maple => .{
                .lowest_m = 6.0,
                .highest_m = 9.0,
                .bare_m = 1.5,
                .bare_share = 0.17,
                .thick_from_m = 8.0,
            },
            .willow => .{
                .lowest_m = 4.0,
                .highest_m = 5.2,
                .bare_m = 0.9,
                .bare_share = 0.20,
                .thick_from_m = 0.0,
            },
            .dead_tree, .bush, .thicket, .young_spruce, .fallen_log, .boulder => .{
                .lowest_m = 4.0,
                .highest_m = 9.0,
                .bare_m = 0.0,
                .bare_share = 0.0,
                .thick_from_m = 7.0,
            },
        };
    }
};

/// What there is in a voxel of untouched land: a place in `TerrainGenerator.palette`.
pub const TerrainSlot = enum(u8) {
    air = 0,
    stone = 1,
    dirt = 2,
    grass = 3,
    sand = 4,
    snow = 5,
    water = 6,
    oak_log = 7,
    oak_leaves = 8,
    coal_ore = 9,
    iron_ore = 10,
    gold_ore = 11,
    bedrock = 12,
    spruce_log = 13,
    spruce_leaves = 14,
    birch_log = 15,
    birch_leaves = 16,
    scree_gravel = 17,
    river_pebbles = 18,
    berry_bush = 19,
    oak_log_along_x = 20,
    oak_log_along_y = 21,
    spruce_log_along_x = 22,
    spruce_log_along_y = 23,
    pine_log = 24,
    pine_leaves = 25,
    maple_leaves = 26,
    dead_log = 27,
    mossy_stone = 28,
    flower_meadow = 29,
    fern = 30,
    reed = 31,
    birch_log_along_x = 32,
    birch_log_along_y = 33,
    pine_log_along_x = 34,
    pine_log_along_y = 35,

    /// Whether every plant may take its place.
    fn isFree(slot: TerrainSlot) bool {
        return slot == .air or slot == .fern or slot == .reed;
    }

    /// Whether only wood may take its place.
    fn isLeaves(slot: TerrainSlot) bool {
        return switch (slot) {
            .oak_leaves, .spruce_leaves, .birch_leaves, .pine_leaves, .maple_leaves, .berry_bush => true,
            else => false,
        };
    }
};

pub const terrain_palette_len: usize = 36;

/// The coarsest voxels that trees are built from, in blocks: 2.7 m. Farther away the ground of the woods is dark.
const coarsest_trees: u31 = 8;
/// The coarsest voxels that bushes and fallen logs are built from.
const coarsest_undergrowth: u31 = 2;
/// How likely a tree is to sprout in a square meter of the thickest woods while they are young. A third of them give
/// way to one that stands closer than two meters: one tree to thirteen square meters is left, and the crowns touch. In
/// old woods the trees are taller, and half as many.
const thickest_trees: f32 = 0.13;
/// How likely a thicket or a young spruce is in a square meter of the woods: in the middle of a clump, where nobody
/// gets through without cutting a way, and between the clumps, where one walks.
const thickest_undergrowth: f32 = 0.30;
const scattered_undergrowth: f32 = 0.010;
/// How likely a fallen log is in a square meter of forest, and a bush with berries there and in the meadows.
const log_chance: f32 = 0.0030;
const bush_chance: f32 = 0.0070;
/// How likely a boulder is where they lie thickest.
const boulder_chance: f32 = 0.0140;
/// How likely ferns are to cover a third of a meter of ground where they grow in the woods, and flowers in a meadow.
const fern_chance: f32 = 0.42;
const flower_chance: f32 = 0.25;
/// Tells the numbers that place plants from those of every noise.
const plant_seed: u64 = 0x733E_733E;

/// An ore lies in the stone below `top_z`, wherever its own noise is above `least`.
const Ore = struct {
    slot: TerrainSlot,
    seed: u64,
    wavelength_m: f32,
    least: f32,
    top_z: i32,
};
/// Where two of them want one place, the first has it.
const ores = [3]Ore{
    .{ .slot = .coal_ore, .seed = 0xC1C1_0001, .wavelength_m = 14.0, .least = 0.84, .top_z = inBlocks(1000) },
    .{ .slot = .iron_ore, .seed = 0xC1C1_0002, .wavelength_m = 12.0, .least = 0.87, .top_z = inBlocks(32) },
    .{ .slot = .gold_ore, .seed = 0xC1C1_0003, .wavelength_m = 10.0, .least = 0.90, .top_z = -inBlocks(16) },
};

/// Two noises carve the caves: long winding tubes where both are near the middle of their range, wider than high, and
/// covered by three meters of ground or more.
const cave_seeds = [2]u64{ 0xA1A1_A1A1, 0xB2B2_B2B2 };
const cave_wavelength_m: f32 = 36.0;
const cave_z_scale: f32 = 1.35;
const cave_half_width: f32 = 0.13;
const cave_cover: i32 = inBlocks(3);
/// Caves deeper than this under the sea are full of water.
const flooded_below_sea: i32 = inBlocks(16);

/// A box of voxels of one level, in whole voxels from the world's corner: from `first` up to but not including `past`.
pub const VoxelRange = struct {
    first: [3]i32,
    past: [3]i32,

    /// The part of the range that lies in `other` too. Where there is none, `past` is not above `first`.
    fn within(self: VoxelRange, other: VoxelRange) VoxelRange {
        var shared: VoxelRange = undefined;
        for (0..3) |axis| {
            shared.first[axis] = @max(self.first[axis], other.first[axis]);
            shared.past[axis] = @min(self.past[axis], other.past[axis]);
        }
        return shared;
    }
};

/// Where the middle of the voxel at `index` along one axis is drawn, in meters from the middle of the block `foot`, or
/// from its lower side along z. The sums are of whole and half blocks, so every box of voxels comes to the same number.
fn middleFromFoot(
    foot: i32,
    index: i32,
    voxel_size: u31,
    is_height: bool,
) f32 {
    const step: i32 = voxel_size;
    const half: f32 = _f32(step) * 0.5;
    const corner: i32 = index * step - foot;
    // Coarse voxels are drawn lower than their blocks (`voxel.ChunkPosition.drawnLowerBy`).
    const from_foot: f32 = if (is_height) _f32(corner - (step - 1)) + half else _f32(corner) + half - 0.5;
    return from_foot * voxel.block_m;
}

/// The voxels whose middles lie in the box around `plant`.
fn voxelsAround(plant: flora.Plant, voxel_size: u31) VoxelRange {
    const voxel_m: f32 = metersAt(voxel_size);
    const box: flora.Box = flora.boxOf(plant, voxel_m);
    const box_low: [3]f32 = box.low;
    const box_high: [3]f32 = box.high;
    var range: VoxelRange = undefined;
    for (0..3) |axis| {
        const nearest: i32 = @divFloor(plant.foot[axis], voxel_size);
        const nearest_m: f32 = middleFromFoot(plant.foot[axis], nearest, voxel_size, axis == 2);
        const to_first: i32 = @ceil((box_low[axis] - nearest_m) / voxel_m);
        const to_last: i32 = @floor((box_high[axis] - nearest_m) / voxel_m);
        range.first[axis] = nearest + to_first;
        range.past[axis] = nearest + to_last + 1;
    }
    return range;
}

/// The box of blocks that holds all of `plant`.
pub fn blocksAround(plant: flora.Plant) voxel.BlockBox {
    const range: VoxelRange = voxelsAround(plant, 1);
    return .{ .low = range.first, .high = .{ range.past[0] - 1, range.past[1] - 1, range.past[2] - 1 } };
}

/// What `plant` has in the place of `block`, one of those in the box around it.
pub fn partAt(plant: flora.Plant, block: [3]i32) flora.Part {
    const middle: Vec3 = .{
        middleFromFoot(plant.foot[0], block[0], 1, false),
        middleFromFoot(plant.foot[1], block[1], 1, false),
        middleFromFoot(plant.foot[2], block[2], 1, true),
    };
    return flora.partAt(plant, middle, voxel.block_m);
}

/// The highest block of a tree's trunk.
pub fn topOfTrunk(tree: flora.Plant) [3]i32 {
    const count: i32 = @ceil(tree.length_m * voxel.blocks_per_m - 0.5);
    return .{ tree.foot[0], tree.foot[1], tree.foot[2] + count - 1 };
}

/// What the wood of a plant is made of.
fn woodOf(plant: flora.Plant) TerrainSlot {
    const along_x: bool = plant.lies_along_x;
    return switch (plant.kind) {
        .spruce => .spruce_log,
        .pine => .pine_log,
        .birch => .birch_log,
        .dead_tree => .dead_log,
        .oak, .maple, .willow, .bush, .thicket, .young_spruce => .oak_log,
        .boulder => if (plant.is_mossy) .mossy_stone else .stone,
        .fallen_log => switch (plant.among) {
            .spruce => if (along_x) .spruce_log_along_x else .spruce_log_along_y,
            .pine => if (along_x) .pine_log_along_x else .pine_log_along_y,
            .birch => if (along_x) .birch_log_along_x else .birch_log_along_y,
            else => if (along_x) .oak_log_along_x else .oak_log_along_y,
        },
    };
}

/// What the leaves of a plant are.
fn leavesOf(plant: flora.Plant) TerrainSlot {
    return switch (plant.kind) {
        .spruce, .young_spruce => .spruce_leaves,
        .pine => .pine_leaves,
        // A willow's leaves are as light as those of a birch.
        .birch, .willow => .birch_leaves,
        .maple => .maple_leaves,
        .bush => .berry_bush,
        .thicket => switch (plant.among) {
            .birch, .willow => .birch_leaves,
            .maple => .maple_leaves,
            else => .oak_leaves,
        },
        .oak, .dead_tree, .fallen_log, .boulder => .oak_leaves,
    };
}

/// Writes the parts of `plant` that lie in `box` to its voxels `out_slots`. Wood takes the place of leaves, both take
/// that of ferns and reeds, and neither that of anything else: where two plants meet, every box comes to the same
/// blocks.
fn stampPlant(
    plant: flora.Plant,
    voxel_size: u31,
    box: VoxelRange,
    out_slots: []TerrainSlot,
) void {
    const wood: TerrainSlot = woodOf(plant);
    const leaves: TerrainSlot = leavesOf(plant);
    const voxel_m: f32 = metersAt(voxel_size);
    const range: VoxelRange = voxelsAround(plant, voxel_size).within(box);
    const size_y: usize = @intCast(box.past[1] - box.first[1]);
    const size_z: usize = @intCast(box.past[2] - box.first[2]);

    var x: i32 = range.first[0];
    while (x < range.past[0]) : (x += 1) {
        const x_m: f32 = middleFromFoot(plant.foot[0], x, voxel_size, false);
        var y: i32 = range.first[1];
        while (y < range.past[1]) : (y += 1) {
            const y_m: f32 = middleFromFoot(plant.foot[1], y, voxel_size, false);
            const column_start: usize = (_usize(x - box.first[0]) * size_y + _usize(y - box.first[1])) * size_z;
            var z: i32 = range.first[2];
            while (z < range.past[2]) : (z += 1) {
                const slot: *TerrainSlot = &out_slots[column_start + _usize(z - box.first[2])];
                const is_free: bool = slot.isFree();
                if (!is_free and !slot.isLeaves()) {
                    continue;
                }
                const middle: Vec3 = .{ x_m, y_m, middleFromFoot(plant.foot[2], z, voxel_size, true) };
                switch (flora.partAt(plant, middle, voxel_m)) {
                    .nothing => {},
                    .wood => slot.* = wood,
                    .leaves => if (is_free) {
                        slot.* = leaves;
                    },
                }
            }
        }
    }
}

/// The noises inside the ground over one box of voxels.
const InsideNoise = struct {
    world_seed: u64,
    sea_level_z: i32,
    bedrock_z: i32,
    caves: [cave_seeds.len]ChunkNoiseLattice3D,
    ore_veins: [ores.len]ChunkNoiseLattice3D,

    fn init(
        world_seed: u64,
        sea_level_z: i32,
        bedrock_z: i32,
        box: VoxelRange,
        voxel_size: u31,
    ) InsideNoise {
        const step: i32 = voxel_size;
        var low_m: [3]f32 = undefined;
        var high_m: [3]f32 = undefined;
        for (0..3) |axis| {
            low_m[axis] = metersAt(box.first[axis] * step);
            high_m[axis] = metersAt((box.past[axis] - 1) * step);
        }
        var cave_low_m: [3]f32 = low_m;
        var cave_high_m: [3]f32 = high_m;
        cave_low_m[2] -= caves.speleothem_pad_m;
        cave_high_m[2] += caves.speleothem_pad_m;

        var inside: InsideNoise = .{
            .world_seed = world_seed,
            .sea_level_z = sea_level_z,
            .bedrock_z = bedrock_z,
            .caves = undefined,
            .ore_veins = undefined,
        };
        for (cave_seeds, &inside.caves) |seed, *lattice| {
            lattice.* = ChunkNoiseLattice3D.init(
                world_seed ^ seed,
                cave_low_m,
                cave_high_m,
                cave_z_scale,
                cave_wavelength_m,
            );
        }
        for (ores, &inside.ore_veins) |ore, *lattice| {
            lattice.* = ChunkNoiseLattice3D.init(world_seed ^ ore.seed, low_m, high_m, 1.0, ore.wavelength_m);
        }
        return inside;
    }

    /// Carves the caves out of one column of voxels, decorates dry cave ceilings/floors with
    /// deterministic stalactites and stalagmites, and lays ores into stone. `column_slots` holds
    /// the column from `bottom_z` up.
    fn workColumn(
        self: *const InsideNoise,
        world_x: i32,
        world_y: i32,
        x_m: f32,
        y_m: f32,
        surface_z: i32,
        allows_cave_mouth: bool,
        bottom_z: i32,
        voxel_size: u31,
        column_slots: []TerrainSlot,
    ) void {
        const CaveQuery = struct {
            first: ChunkNoiseLattice3D.ColumnZSlice,
            second: ChunkNoiseLattice3D.ColumnZSlice,
            max_cave_z: i32,
            min_cave_z: i32,

            pub fn isCaveAt(query: @This(), z: i32) bool {
                if (z > query.max_cave_z or z <= query.min_cave_z) {
                    return false;
                }
                const sample_z_m: f32 = metersAt(z);
                return @abs(query.first.sampleZ(sample_z_m) * 2.0 - 1.0) < cave_half_width and
                    @abs(query.second.sampleZ(sample_z_m) * 2.0 - 1.0) < cave_half_width;
            }
        };
        const cave_query: CaveQuery = .{
            .first = self.caves[0].sliceForColumn(x_m, y_m),
            .second = self.caves[1].sliceForColumn(x_m, y_m),
            .max_cave_z = if (allows_cave_mouth) surface_z else surface_z - cave_cover - 1,
            .min_cave_z = self.bedrock_z + inBlocks(2),
        };
        var veins: [ores.len]?ChunkNoiseLattice3D.ColumnZSlice = @splat(null);
        for (ores, &self.ore_veins, &veins) |ore, *lattice, *vein| {
            if (lattice.max_corner_value > ore.least and bottom_z < ore.top_z) {
                vein.* = lattice.sliceForColumn(x_m, y_m);
            }
        }
        for (column_slots, 0..) |*slot, up| {
            const world_z: i32 = bottom_z + _i32(up) * voxel_size;
            if (cave_query.isCaveAt(world_z)) {
                if (world_z < self.sea_level_z - flooded_below_sea) {
                    slot.* = .water;
                } else if (voxel_size == 1 and
                    world_z >= self.sea_level_z and
                    world_z < surface_z - cave_cover and
                    caves.isSpeleothemAt(self.world_seed, world_x, world_y, world_z, cave_query))
                {
                    slot.* = .stone;
                } else {
                    slot.* = .air;
                }
                continue;
            }
            if (slot.* != .stone) {
                continue;
            }
            const z_m: f32 = metersAt(world_z);
            for (ores, &veins) |ore, *maybe_vein| {
                const vein: *const ChunkNoiseLattice3D.ColumnZSlice = if (maybe_vein.*) |*slice| slice else continue;
                if (world_z < ore.top_z and vein.sampleZ(z_m) > ore.least) {
                    slot.* = ore.slot;
                    break;
                }
            }
        }
    }
};

/// One column of voxels: how high its ground and its water stand, and what lies on top.
const GroundColumn = struct {
    surface_z: i32,
    /// The highest block of the water over it, where that is above the ground.
    water_z: i32,
    /// What stands on it, and the highest block of that: ferns and reeds at the finest levels, and the roof of the
    /// woods at those that are too coarse for single trees. The ground's own height where nothing does.
    cover_z: i32,
    cover: TerrainSlot,
    subsoil_depth: i32,
    top: TerrainSlot,
    subsoil: TerrainSlot,
    /// Shelter from the rain in a steep slope: a slot three meters high under a roof of two.
    has_overhang: bool,
    /// Steep dry mountain flank where an existing 3D cave tunnel may break out to the surface.
    allows_cave_mouth: bool,
};
const overhang_roof: i32 = inBlocks(2);
const overhang_floor: i32 = inBlocks(5);

/// Immutable, explicit-state procedural world generator owned by `ServerWorld` (`world_sim.zig`)
/// and instantiated on the stack inside worker kernels (`column_kernel.buildColumn`).
/// Holds zero mutable state so any number of threads or workers can call it simultaneously.
pub const TerrainGenerator = struct {
    world_seed: u64,
    /// The sea fills the lowest third of a meter above the world's zero.
    sea_level_z: i32 = 0,
    bedrock_z: i32 = -inBlocks(128),
    max_terrain_height_z: i32 = inBlocks(192),
    min_terrain_height_z: i32 = -inBlocks(64),
    blocks: voxel.BuiltInBlocks,

    /// Finds the landmark near a column, and remembers it for the columns that follow.
    const LandmarkFinder = struct {
        generator: *const TerrainGenerator,
        cell: ?[2]i32 = null,
        landmark: ?landmarks.Landmark = null,

        /// The only landmark that may reach `place`, in meters.
        fn near(self: *LandmarkFinder, place: Vec2) ?*const landmarks.Landmark {
            const cell: [2]i32 = landmarks.cellOf(place);
            const is_same: bool = if (self.cell) |old| old[0] == cell[0] and old[1] == cell[1] else false;
            if (!is_same) {
                self.cell = cell;
                self.landmark = self.generator.landmarkIn(cell[0], cell[1]);
            }
            return if (self.landmark) |*landmark| landmark else null;
        }
    };

    /// Bind a generator to `world_seed` and snapshot the built-in block IDs from `registry`.
    pub fn init(world_seed: u64, registry: *const voxel.BlockRegistry) TerrainGenerator {
        return .{
            .world_seed = world_seed,
            .blocks = registry.built_ins,
        };
    }

    /// Evaluate the 5 climate fields at a single `(world_x, world_y)` column of blocks.
    /// Called by `sampleColumn` (and indirectly by the HUD biome badge in `game_ui.zig`).
    pub fn sampleClimate(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ClimateSample {
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);
        return .{
            .temperature = sampleFbm2D(self.world_seed ^ 0x1010_1010, x_m, y_m, 768.0, 3),
            .continentality = sampleFbm2D(self.world_seed ^ 0x2020_2020, x_m, y_m, 960.0, 4),
            .humidity = sampleFbm2D(self.world_seed ^ 0x3030_3030, x_m, y_m, 640.0, 3),
            .vegetation = sampleFbm2D(self.world_seed ^ 0x4040_4040, x_m, y_m, 512.0, 3),
            .mountainness = sampleRidged2D(self.world_seed ^ 0x5050_5050, x_m, y_m, 420.0, 4),
        };
    }

    /// Map a `ClimateSample` onto one of the 7 biomes and what covers it.
    /// Called both per-column in `sampleColumn` and for every column of a `ColumnPlan`.
    pub fn classifyBiome(self: *const TerrainGenerator, climate: ClimateSample) BiomeParameters {
        const is_ocean: bool = climate.continentality < 0.36;
        if (is_ocean) {
            return .{
                .kind = .ocean,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(3),
                .tree_chance = 0.0,
            };
        }
        const is_beach: bool = climate.continentality < 0.42;
        if (is_beach) {
            return .{
                .kind = .beach,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(4),
                .tree_chance = 0.0,
            };
        }
        const is_alpine: bool = climate.mountainness > 0.68;
        if (is_alpine) {
            return .{
                .kind = .alpine_peaks,
                .top_block_type = self.blocks.snow,
                .subsoil_block_type = self.blocks.stone,
                .subsoil_depth = inBlocks(2),
                .tree_chance = 0.0012,
            };
        }
        const is_cold: bool = climate.temperature < 0.33;
        if (is_cold) {
            return .{
                .kind = .snow_tundra,
                .top_block_type = self.blocks.snow,
                .subsoil_block_type = self.blocks.dirt,
                .subsoil_depth = inBlocks(3),
                .tree_chance = 0.0037,
            };
        }
        const is_desert: bool = climate.temperature > 0.65 and climate.humidity < 0.45;
        if (is_desert) {
            return .{
                .kind = .desert,
                .top_block_type = self.blocks.sand,
                .subsoil_block_type = self.blocks.sand,
                .subsoil_depth = inBlocks(5),
                .tree_chance = 0.0,
            };
        }
        const is_forest: bool = climate.vegetation > 0.50;
        if (is_forest) {
            return .{
                .kind = .forest,
                .top_block_type = self.blocks.grass,
                .subsoil_block_type = self.blocks.dirt,
                .subsoil_depth = inBlocks(4),
                .tree_chance = 0.016,
            };
        }
        return .{
            .kind = .plains,
            .top_block_type = self.blocks.grass,
            .subsoil_block_type = self.blocks.dirt,
            .subsoil_depth = inBlocks(4),
            .tree_chance = 0.0031,
        };
    }

    /// The climate in the valley of a landmark: green and wooded wherever it lies, with no other mountains in it, and
    /// as cold or warm as the country around. `valley` is `landmarks.Imprint`'s.
    fn climateInValley(climate: ClimateSample, valley: f32) ClimateSample {
        var changed: ClimateSample = climate;
        changed.continentality = lerpF32(climate.continentality, @max(climate.continentality, 0.56), valley);
        changed.humidity = lerpF32(climate.humidity, @max(climate.humidity, 0.60), valley);
        changed.vegetation = lerpF32(climate.vegetation, @max(climate.vegetation, 0.60), valley);
        changed.mountainness = lerpF32(climate.mountainness, @min(climate.mountainness, 0.45), valley);
        return changed;
    }

    /// How high the land lies where its hills are neither high nor low, in meters.
    fn meanHeight(climate: ClimateSample, shape: LandShape) f32 {
        // Smooth continental rise so coastlines transition naturally across sea level.
        const continent_lift_m: f32 = (climate.continentality - 0.38) * 65.0;
        return shape.base_m + continent_lift_m + climate.mountainness * climate.mountainness * shape.mountains_m;
    }

    /// The landmark of a cell of the world (`landmarks.zig`), or null where there is none. Its water lies as high as
    /// the land around it on average.
    pub fn landmarkIn(
        self: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
    ) ?landmarks.Landmark {
        var landmark: landmarks.Landmark = landmarks.inCell(self.world_seed, cell_x, cell_y) orelse return null;
        const lake_x: i32 = @floor(landmark.lake[0] * voxel.blocks_per_m);
        const lake_y: i32 = @floor(landmark.lake[1] * voxel.blocks_per_m);
        const climate: ClimateSample = climateInValley(self.sampleClimate(lake_x, lake_y), 1.0);
        landmark.attachWaterLevel(landmarks.waterLevelIn(meanHeight(climate, shapeOf(climate))));
        return landmark;
    }

    /// Nearest active waterfall/rapids `StreamSource` to `player_pos` (world meters, Z-up).
    /// Checks the landmark chute of the enclosing cell first; Phase S3b plugs steep backcountry `is_stream`
    /// cascades into this exact same `StreamSource` return type.
    pub fn nearestStreamSource(
        self: *const TerrainGenerator,
        player_pos: Vec3,
        box_half_xy_m: f32,
    ) stream_chute.StreamSource {
        const cell: [2]i32 = landmarks.cellOf(.{ player_pos[0], player_pos[1] });
        if (self.landmarkIn(cell[0], cell[1])) |landmark| {
            if (landmark.chute.active) {
                return landmark.chute.buildStreamSource(player_pos, box_half_xy_m);
            }
        }
        return .{};
    }

    /// Unified `WaterSample` query for active stream chutes at `world_pos` (world meters, Z-up).
    /// Returns `.{}` (dry) outside any active waterfall/stream chute in O(1) via the chute AABB guard.
    pub fn streamFlowAt(
        self: *const TerrainGenerator,
        world_pos: Vec3,
    ) stream_chute.WaterSample {
        const cell: [2]i32 = landmarks.cellOf(.{ world_pos[0], world_pos[1] });
        if (self.landmarkIn(cell[0], cell[1])) |landmark| {
            if (landmark.chute.active) {
                return landmark.chute.flowAt(world_pos);
            }
        }
        return .{};
    }

    /// Works out one column of blocks from its climate and its noises. `sampleColumn` and `ColumnPlan` both ask here,
    /// so a single question (where to start, what grows here) and a whole chunk agree on every block.
    fn columnFrom(
        self: *const TerrainGenerator,
        natural_climate: ClimateSample,
        noises: ColumnNoise,
        landmark: ?*const landmarks.Landmark,
        world_x: i32,
        world_y: i32,
        include_streams: bool,
    ) ColumnSample {
        const place: Vec2 = .{ metersAt(world_x), metersAt(world_y) };
        const waves: landmarks.Waves = .{
            .hill = noises.hill * 2.0 - 1.0,
            .rough = noises.rough * 2.0 - 1.0,
            .outline = noises.outline * 2.0 - 1.0,
            .ridge = noises.ridge,
        };
        const imprint: landmarks.Imprint = if (landmark) |found| found.imprintAt(place, waves) else .{};
        const climate: ClimateSample = if (imprint.valley > 0.0)
            climateInValley(natural_climate, imprint.valley)
        else
            natural_climate;
        const shape: LandShape = shapeOf(climate);
        const natural_m: f32 = meanHeight(climate, shape) + waves.hill * shape.hills_m + waves.rough * shape.bumps_m;
        const ground_m: f32 = if (landmark) |found|
            found.groundAt(place, imprint, waves, natural_m)
        else
            natural_m;
        const ground_z: i32 = @floor(ground_m * voxel.blocks_per_m);

        // The border between two countries is no line: here and there a few blocks of one lie in the other.
        var rng: SpatialRng = .fromSeed2D(self.world_seed ^ 0x9A17_0B0E, world_x, world_y);
        var at_border: ClimateSample = climate;
        at_border.temperature += 0.012 * rng.nextFloatSigned();
        at_border.continentality += 0.006 * rng.nextFloatSigned();
        var column: ColumnSample = .{
            .climate = climate,
            .biome = self.classifyBiome(at_border),
            .surface_height = ground_z,
            .water_level_z = self.sea_level_z,
            .imprint = imprint,
        };
        if (imprint.from_shore_m <= 0.0) {
            if (landmark) |found| {
                column.water_level_z = found.water_z;
            }
            return column;
        }

        // Carve meandering mountain streams across inland valleys and mid-mountain benches: a rim of pebbles one block
        // below the banks, and water between, up to a meter deep in the middle. The water steps down with the ground,
        // in terraces and natural cascades. None runs up the mountain of a landmark or through its clearing.
        const is_kept_dry: bool = imprint.way_up > 0.04 or imprint.openness > 0.0;
        if (include_streams and
            !is_kept_dry and
            climate.continentality >= 0.42 and
            ground_z >= self.sea_level_z + inBlocks(2) and
            ground_z <= inBlocks(66))
        {
            const half_width: f32 = 0.048;
            const stream_ridge: f32 = @abs(noises.stream * 2.0 - 1.0);
            if (stream_ridge < half_width) {
                const toward_middle: f32 = 1.0 - stream_ridge / half_width;
                const water_depth: i32 = @floor(@min(toward_middle * 4.0, 3.0));
                // Where a stream meets a lake, the two are level.
                const lake_z: i32 = if (imprint.from_shore_m < 10.0) landmark.?.water_z else ground_z - 1;
                column.water_level_z = @max(ground_z - 1, lake_z);
                column.surface_height = column.water_level_z - water_depth;
                column.is_stream = true;
            }
        }
        return column;
    }

    /// Evaluate climate, biome, and exact surface Z for one `(world_x, world_y)` column of blocks without
    /// generating a whole chunk. Called by `trailhead.findStart`, `ServerWorld.addPlayer` (`world_sim.zig`),
    /// `runReleaseBenchmarks`, the light above chunks that are not loaded (`meshing.zig`), and the cached HUD
    /// biome readout in `game_ui.zig`.
    pub fn sampleColumn(
        self: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) ColumnSample {
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);
        const seed: u64 = self.world_seed;
        var finder: LandmarkFinder = .{ .generator = self };
        const landmark: ?*const landmarks.Landmark = finder.near(.{ x_m, y_m });
        var noises: ColumnNoise = .{
            .hill = sampleFbm2D(seed ^ 0x6060_6060, x_m, y_m, 128.0, 3),
            .rough = sampleFbm2D(seed ^ 0x7070_7070, x_m, y_m, 32.0, 2),
            .stream = sampleFbm2D(seed ^ 0x8822_4466, x_m, y_m, 220.0, 3),
        };
        if (landmark != null) {
            noises.outline = sampleFbm2D(
                seed ^ landmarks.outline_seed,
                x_m,
                y_m,
                landmarks.outline_wavelength_m,
                landmarks.outline_octaves,
            );
            noises.ridge = sampleRidged2D(
                seed ^ landmarks.ridge_seed,
                x_m,
                y_m,
                landmarks.ridge_wavelength_m,
                landmarks.ridge_octaves,
            );
        }
        return self.columnFrom(self.sampleClimate(world_x, world_y), noises, landmark, world_x, world_y, true);
    }

    /// Map a biome's surface or subsoil block type into our compact `TerrainSlot` index.
    fn slotForBlockType(self: *const TerrainGenerator, block_type: u16) TerrainSlot {
        if (block_type == self.blocks.grass) {
            return .grass;
        }
        if (block_type == self.blocks.dirt) {
            return .dirt;
        }
        if (block_type == self.blocks.sand) {
            return .sand;
        }
        if (block_type == self.blocks.snow) {
            return .snow;
        }
        return .stone;
    }

    /// The block that each `TerrainSlot` stands for.
    pub fn palette(self: *const TerrainGenerator) [terrain_palette_len]voxel.Block {
        return .{
            voxel.Block.air,
            voxel.Block.fromType(self.blocks.stone),
            voxel.Block.fromType(self.blocks.dirt),
            voxel.Block.fromType(self.blocks.grass),
            voxel.Block.fromType(self.blocks.sand),
            voxel.Block.fromType(self.blocks.snow),
            voxel.Block.fromType(self.blocks.water),
            voxel.Block.fromType(self.blocks.oak_log),
            voxel.Block.fromType(self.blocks.oak_leaves),
            voxel.Block.fromType(self.blocks.coal_ore),
            voxel.Block.fromType(self.blocks.iron_ore),
            voxel.Block.fromType(self.blocks.gold_ore),
            voxel.Block.fromType(self.blocks.bedrock),
            voxel.Block.fromType(self.blocks.spruce_log),
            voxel.Block.fromType(self.blocks.spruce_leaves),
            voxel.Block.fromType(self.blocks.birch_log),
            voxel.Block.fromType(self.blocks.birch_leaves),
            voxel.Block.fromType(self.blocks.scree_gravel),
            voxel.Block.fromType(self.blocks.river_pebbles),
            voxel.Block.fromType(self.blocks.berry_bush),
            .{ .typ = self.blocks.oak_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.oak_log, .data = @backingInt(voxel.Neighbor.pos_y) },
            .{ .typ = self.blocks.spruce_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.spruce_log, .data = @backingInt(voxel.Neighbor.pos_y) },
            voxel.Block.fromType(self.blocks.pine_log),
            voxel.Block.fromType(self.blocks.pine_leaves),
            voxel.Block.fromType(self.blocks.maple_leaves),
            voxel.Block.fromType(self.blocks.dead_log),
            voxel.Block.fromType(self.blocks.mossy_stone),
            voxel.Block.fromType(self.blocks.flower_meadow),
            voxel.Block.fromType(self.blocks.fern),
            voxel.Block.fromType(self.blocks.reed),
            .{ .typ = self.blocks.birch_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.birch_log, .data = @backingInt(voxel.Neighbor.pos_y) },
            .{ .typ = self.blocks.pine_log, .data = @backingInt(voxel.Neighbor.pos_x) },
            .{ .typ = self.blocks.pine_log, .data = @backingInt(voxel.Neighbor.pos_y) },
        };
    }

    /// Above this height the snow stays all year, in meters: the colder the country, the lower.
    fn snowLine(climate: ClimateSample) f32 {
        return 66.0 + 110.0 * (climate.temperature - 0.33);
    }

    /// No tree stands above this height, in meters.
    fn treeLine(climate: ClimateSample) f32 {
        return @min(snowLine(climate) - 14.0, 74.0);
    }

    /// From 0 to 1: how well trees grow at the height of a column.
    fn belowTreeLine(column: *const ColumnSample) f32 {
        return clamp01((treeLine(column.climate) - metersAt(column.surface_height)) / 16.0);
    }

    /// What lies on a mountain about the tree line and higher: rock and scree in patches, most of them where the snow
    /// begins, and null between them.
    fn bareRock(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
    ) ?TerrainSlot {
        const height_m: f32 = metersAt(column.surface_height);
        const over_m: f32 = height_m - treeLine(column.climate) + 12.0;
        if (over_m <= 0.0) {
            return null;
        }
        const in_snow: f32 = clamp01((height_m - snowLine(column.climate)) / 18.0);
        const share: f32 = 0.60 * clamp01(over_m / 24.0) - 0.26 * in_snow;
        // Turned against the axes, along which the blocks lie and the hills run.
        const along_m: f32 = 0.8 * x_m + 0.6 * y_m;
        const across_m: f32 = 0.8 * y_m - 0.6 * x_m;
        const patch: f32 = sampleFbm2D(self.world_seed ^ 0x20C4_BA2E, along_m, across_m, 21.0, 2);
        if (patch < share) {
            return if (patch < share - 0.10) .stone else .scree_gravel;
        }
        return null;
    }

    /// What lies on top of a column of ground whose height is known, and under that. `slope` is how much the ground
    /// rises or falls over the two voxels around it, along x and y together.
    fn coverGround(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        slope: i32,
        world_x: i32,
        world_y: i32,
        voxel_size: u31,
    ) GroundColumn {
        const surface_z: i32 = column.surface_height;
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);
        const biome: *const BiomeParameters = &column.biome;
        const from_shore_m: f32 = column.imprint.from_shore_m;
        const step: i32 = voxel_size;
        const is_high: bool = surface_z >= inBlocks(24);
        const is_wall: bool = is_high and slope >= 5 * step;
        const is_loose: bool = surface_z >= inBlocks(22) and slope >= 4 * step;

        var rng: SpatialRng = .fromSeed2D(self.world_seed ^ 0x5C0F_FE21, world_x, world_y);
        const grain: f32 = rng.nextFloatSigned();
        const has_snow: bool = metersAt(surface_z) > snowLine(column.climate) + 3.0 * grain;
        // A strip of sand and pebbles runs along the shore of a lake, here wider, there not at all.
        const patches: f32 = if (from_shore_m < 8.0)
            sampleSmoothNoise2D(self.world_seed ^ 0x57A2_D001, x_m, y_m, 19.0)
        else
            0.0;
        const is_strand: bool = from_shore_m > 0.0 and from_shore_m < 7.0 * patches - 2.2 + 0.5 * grain;

        const in_chute: bool = column.imprint.chute_bed > 0.05 or column.imprint.chute_cliff > 0.05;
        const top: TerrainSlot = if (column.imprint.chute_cliff > 0.35)
            .stone
        else if (column.is_stream or column.imprint.chute_bed > 0.30)
            .river_pebbles
        else if (from_shore_m <= 0.0 and surface_z <= column.water_level_z)
            (if (patches + 0.1 * grain > 0.5) .river_pebbles else .sand)
        else if (surface_z < self.sea_level_z)
            .sand
        else if (is_wall)
            .stone
        else if (is_loose)
            .scree_gravel
        else if (is_strand)
            (if (patches + 0.1 * grain > 0.62) .river_pebbles else .sand)
        else if (self.bareRock(column, x_m, y_m)) |rock|
            rock
        else if (has_snow)
            .snow
        else if (voxel_size == 1 and self.isFlowery(column, x_m, y_m, rng.nextFloat01()))
            .flower_meadow
        else
            self.slotForBlockType(biome.top_block_type);
        const subsoil: TerrainSlot = switch (top) {
            .river_pebbles, .scree_gravel, .stone => top,
            else => self.slotForBlockType(biome.subsoil_block_type),
        };
        const has_overhang: bool = voxel_size == 1 and
            !column.is_stream and
            !in_chute and
            from_shore_m > 6.0 and
            slope >= 6 and
            surface_z >= inBlocks(10) and
            surface_z <= inBlocks(84) and
            sampleSmoothNoise2D(self.world_seed ^ 0x54E1_7E20, x_m, y_m, 44.0) > 0.77;

        const allows_cave_mouth: bool = !in_chute and caves.allowsCaveMouth(
            column.isWet(),
            column.is_stream,
            from_shore_m,
            slope,
            surface_z,
            self.sea_level_z,
            voxel_size,
        );

        var ground: GroundColumn = .{
            .surface_z = surface_z,
            .water_z = column.water_level_z,
            .cover_z = surface_z,
            .cover = .air,
            .subsoil_depth = biome.subsoil_depth,
            .top = top,
            .subsoil = subsoil,
            .has_overhang = has_overhang,
            .allows_cave_mouth = allows_cave_mouth,
        };
        if (voxel_size > coarsest_trees) {
            self.coverWithCrowns(column, x_m, y_m, voxel_size, &rng, &ground);
        } else if (voxel_size == 1) {
            self.coverWithLowGrowth(column, x_m, y_m, &rng, &ground);
        }
        return ground;
    }

    /// Too far away for single trees, the woods are one roof of crowns, as high, as uneven and as mixed as the trees
    /// near by.
    fn coverWithCrowns(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
        voxel_size: u31,
        rng: *SpatialRng,
        out_ground: *GroundColumn,
    ) void {
        if (column.isWet() or column.biome.tree_chance <= 0.0) {
            return;
        }
        const woods: f32 = self.woodsAt(column, x_m, y_m);
        if (woods * woods <= rng.nextFloat01()) {
            return;
        }
        const crown: flora.Plant = .{
            .kind = self.treeKindAt(column, x_m, y_m, 0.05 + 0.9 * rng.nextFloat01()),
            .foot = .{ 0, 0, 0 },
            .length_m = 0.0,
            .form = 0.0,
        };
        // A voxel is drawn if its lower side is under this height: half a voxel evens out what that takes away.
        const height_m: f32 = 7.5 + 3.0 * self.ageAt(x_m, y_m) + 3.0 * rng.nextFloat01();
        out_ground.cover = leavesOf(crown);
        out_ground.cover_z += floori(i32, height_m * voxel.blocks_per_m) + voxel_size / 2;
    }

    /// Ferns grow in patches in the shade of the woods, and reeds along the shores of the lakes.
    fn coverWithLowGrowth(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
        rng: *SpatialRng,
        out_ground: *GroundColumn,
    ) void {
        const imprint: landmarks.Imprint = column.imprint;
        if (imprint.from_shore_m > -1.5 and imprint.from_shore_m < 0.7 and imprint.openness <= 0.0) {
            const reeds: f32 = sampleSmoothNoise2D(self.world_seed ^ 0x2EED_0001, x_m, y_m, 12.0);
            if (reeds > 0.5 and rng.nextFloat01() < 0.5) {
                out_ground.cover = .reed;
                const foot_z: i32 = @max(column.surface_height, column.water_level_z);
                out_ground.cover_z = foot_z + 2 + _i32(rng.nextIntBounded(4));
            }
            return;
        }
        if (out_ground.top != .grass or column.isWet()) {
            return;
        }
        const ferns: f32 = sampleSmoothNoise2D(self.world_seed ^ 0xFE2A_0001, x_m, y_m, 6.5);
        if (ferns > 0.62 and rng.nextFloat01() < fern_chance * self.woodsAt(column, x_m, y_m)) {
            out_ground.cover = .fern;
            out_ground.cover_z = column.surface_height + 1;
        }
    }

    /// Whether flowers grow between the grass at a place: here and there in the open. `roll` is a number from 0 to 1.
    fn isFlowery(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
        roll: f32,
    ) bool {
        if (roll >= flower_chance or column.biome.top_block_type != self.blocks.grass) {
            return false;
        }
        const patch: f32 = sampleFbm2D(self.world_seed ^ 0xF10E_E201, x_m, y_m, 17.0, 2);
        return roll < flower_chance * clamp01((patch - 0.46) / 0.24) and self.woodsAt(column, x_m, y_m) < 0.35;
    }

    /// Packs a chunk's voxels, in the order of `voxel.LocalBlockPos`, into `out_chunk`.
    pub fn packChunk(
        self: *const TerrainGenerator,
        allocator: Allocator,
        slots: *const [voxel.chunk_volume]TerrainSlot,
        out_chunk: *voxel.Chunk,
    ) Allocator.Error!void {
        var occupancies: [terrain_palette_len]u32 = @splat(0);
        for (slots) |slot| {
            occupancies[@backingInt(slot)] += 1;
        }
        const blocks: [terrain_palette_len]voxel.Block = self.palette();
        try out_chunk.voxels.assignFromDenseIndices(allocator, &blocks, @ptrCast(slots), &occupancies);
        out_chunk.is_natural = true;
    }

    /// Whether a tree that would grow less than two meters from this one takes its place: the one with the lower roll
    /// stays.
    fn isCrowdedOut(
        self: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
        roll: f32,
    ) bool {
        for (0..9) |which| {
            const other_x: i32 = cell_x + _i32(which % 3) - 1;
            const other_y: i32 = cell_y + _i32(which / 3) - 1;
            var rng: SpatialRng = .fromSeed2D(self.world_seed ^ plant_seed, other_x, other_y);
            if (rng.nextFloat01() < roll) {
                return true;
            }
        }
        return false;
    }

    /// How thick the woods are at a place, from 0 in the open to 1 where the crowns touch. They cover most of the land
    /// that is neither desert nor beach: from the edge of a meadow they thicken over a few dozen meters, glades lie
    /// open in them, and they are thinner in the cold and high in the mountains.
    pub fn woodsAt(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
    ) f32 {
        const thickest: f32 = switch (column.biome.kind) {
            .forest, .plains => 1.0,
            .snow_tundra => 0.75,
            .alpine_peaks => 0.60,
            .ocean, .beach, .desert => return 0.0,
        };
        const from_edge: f32 = clamp01((column.climate.vegetation - 0.31) / 0.05);
        const glade: f32 = sampleSmoothNoise2D(self.world_seed ^ 0x61AD_E001, x_m, y_m, 46.0);
        // No glade opens beside a lake: the clearing there is enough.
        const outside_glade: f32 = @max(clamp01((0.78 - glade) / 0.08), column.imprint.valley);
        return thickest * from_edge * belowTreeLine(column) * outside_glade * (1.0 - column.imprint.openness);
    }

    /// How old the woods are around a place, from 0 to 1. Old trees are tall and stand far apart.
    fn ageAt(self: *const TerrainGenerator, x_m: f32, y_m: f32) f32 {
        return smoothStep(0.30, 0.70, sampleSmoothNoise2D(self.world_seed ^ 0xA6E0_0F01, x_m, y_m, 84.0));
    }

    /// Which kind of tree grows at a place. Every kind has groves of its own, and a few trees stray into those of
    /// another. `stray` is a number from 0 to 1 that each tree has for itself.
    fn treeKindAt(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        x_m: f32,
        y_m: f32,
        stray: f32,
    ) flora.Kind {
        if (stray < 0.025) {
            return .dead_tree;
        }
        const off_middle: f32 = stray - 0.5;
        const grove: f32 = sampleSmoothNoise2D(self.world_seed ^ 0xB12C_4001, x_m, y_m, 64.0) + 0.16 * off_middle;
        const has_needles: bool = isNeedleLand(
            column.biome.kind,
            column.climate.temperature + 0.03 * off_middle,
            metersAt(column.surface_height) + 7.0 * off_middle,
        );
        if (has_needles) {
            if (stray > 0.965) {
                return .birch;
            }
            return if (grove > 0.62) .pine else .spruce;
        }
        if (column.imprint.from_shore_m < 9.0 and stray > 0.35) {
            return .willow;
        }
        if (stray > 0.95) {
            return .spruce;
        }
        if (grove > 0.58) {
            return .birch;
        }
        if (grove < 0.36) {
            return .pine;
        }
        const is_red: bool = sampleSmoothNoise2D(self.world_seed ^ 0x3A91_E001, x_m, y_m, 26.0) > 0.60;
        return if (is_red) .maple else .oak;
    }

    /// How likely a thicket or a young spruce is in a square meter around here, were it in the thickest woods. They
    /// grow in clumps a few meters wide, and one walks around those.
    fn undergrowthChance(self: *const TerrainGenerator, x_m: f32, y_m: f32) f32 {
        const clump: f32 = sampleSmoothNoise2D(self.world_seed ^ 0x7B1C_4E75, x_m, y_m, 9.0);
        return lerpF32(scattered_undergrowth, thickest_undergrowth, clamp01((clump - 0.66) / 0.10));
    }

    /// Whether the ground around this column rises or falls by four meters or more over two, along x and y together.
    fn isSteep(self: *const TerrainGenerator, world_x: i32, world_y: i32) bool {
        const along_x: i32 = self.sampleColumn(world_x + inBlocks(1), world_y).surface_height -
            self.sampleColumn(world_x - inBlocks(1), world_y).surface_height;
        const along_y: i32 = self.sampleColumn(world_x, world_y + inBlocks(1)).surface_height -
            self.sampleColumn(world_x, world_y - inBlocks(1)).surface_height;
        return @abs(along_x) + @abs(along_y) >= inBlocks(4);
    }

    /// What may grow low in a square meter, as far as its roll from 0 to 1 tells: the highest rolls are for what stands
    /// alone, the lowest for the clumps.
    fn lowKindFor(
        self: *const TerrainGenerator,
        x_m: f32,
        y_m: f32,
        roll: f32,
    ) ?flora.Kind {
        const from_top: f32 = 1.0 - roll;
        if (from_top <= bush_chance) {
            return .bush;
        }
        const from_bushes: f32 = from_top - bush_chance;
        if (from_bushes <= log_chance) {
            return .fallen_log;
        }
        const from_logs: f32 = from_bushes - log_chance;
        if (from_logs <= boulder_chance) {
            // Most boulders lie in groups.
            const rocks: f32 = sampleSmoothNoise2D(self.world_seed ^ 0xB0D1_DE21, x_m, y_m, 23.0);
            const share: f32 = lerpF32(0.08, 1.0, clamp01((rocks - 0.64) / 0.12));
            return if (from_logs <= boulder_chance * share) .boulder else null;
        }
        const is_in_clump: bool = roll < thickest_undergrowth and roll < self.undergrowthChance(x_m, y_m);
        return if (is_in_clump) .thicket else null;
    }

    /// What grows in the square meter (`cell_x`, `cell_y`), if anything does. Without `undergrowth` only trees count.
    /// Pure: every chunk and every level that asks gets the same answer, so all of them build the same plant.
    pub fn plantAt(
        self: *const TerrainGenerator,
        cell_x: i32,
        cell_y: i32,
        undergrowth: bool,
    ) ?flora.Plant {
        var rng: SpatialRng = .fromSeed2D(self.world_seed ^ plant_seed, cell_x, cell_y);
        const tree_roll: f32 = rng.nextFloat01();
        const low_roll: f32 = rng.nextFloat01();
        const world_x: i32 = cell_x * voxel.blocks_per_m + voxel.blocks_per_m / 2;
        const world_y: i32 = cell_y * voxel.blocks_per_m + voxel.blocks_per_m / 2;
        const x_m: f32 = metersAt(world_x);
        const y_m: f32 = metersAt(world_y);

        // Most square meters are settled here, before their climate is worked out.
        const may_be_tree: bool = tree_roll < thickest_trees and !self.isCrowdedOut(cell_x, cell_y, tree_roll);
        const low_kind: ?flora.Kind = if (undergrowth) self.lowKindFor(x_m, y_m, low_roll) else null;
        if (!may_be_tree and low_kind == null) {
            return null;
        }

        const column: ColumnSample = self.sampleColumn(world_x, world_y);
        const surface_z: i32 = column.surface_height;
        // Nothing grows in the water, nor on the first step out of a lake.
        const is_strand: bool = column.imprint.from_shore_m > 0.0 and column.imprint.from_shore_m < 1.6;
        if (column.isWet() or is_strand or column.biome.tree_chance <= 0.0) {
            return null;
        }
        // Steep slopes of scree stay bare and open.
        if (surface_z >= inBlocks(22) and self.isSteep(world_x, world_y)) {
            return null;
        }
        const foot: [3]i32 = .{ world_x, world_y, surface_z + 1 };
        const woods: f32 = self.woodsAt(&column, x_m, y_m);
        if (may_be_tree) {
            if (self.treeIn(&column, foot, woods, tree_roll, &rng)) |tree| {
                return tree;
            }
        }
        const is_low_chosen: bool = switch (low_kind orelse return null) {
            .thicket => low_roll < self.undergrowthChance(x_m, y_m) * woods,
            .bush => surface_z < inBlocks(36) and (column.biome.kind == .forest or column.biome.kind == .plains),
            .fallen_log => column.biome.kind == .forest and
                column.imprint.openness <= 0.0 and
                belowTreeLine(&column) > 0.2,
            .boulder => column.imprint.openness <= 0.0,
            else => false,
        };
        return if (is_low_chosen) self.lowPlantIn(&column, foot, woods, low_kind.?, &rng) else null;
    }

    /// The tree whose roll came to `roll`, if the woods are thick enough for it there.
    fn treeIn(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        foot: [3]i32,
        woods: f32,
        roll: f32,
        rng: *SpatialRng,
    ) ?flora.Plant {
        const x_m: f32 = metersAt(foot[0]);
        const y_m: f32 = metersAt(foot[1]);
        const age: f32 = self.ageAt(x_m, y_m);
        const scattered: f32 = column.biome.tree_chance * belowTreeLine(column) * (1.0 - column.imprint.openness);
        const chance: f32 = lerpF32(scattered, thickest_trees * lerpF32(1.0, 0.5, age), woods * woods);
        if (roll >= chance) {
            return null;
        }
        const size: f32 = rng.nextFloat01();
        const form: f32 = rng.nextFloat01();
        const kind: flora.Kind = self.treeKindAt(column, x_m, y_m, rng.nextFloat01());
        const sizes: TreeSizes = .of(kind);
        const tallness: f32 = clamp01(0.10 + 0.62 * age + 0.5 * (size - 0.5));
        const length_m: f32 = lerpF32(sizes.lowest_m, sizes.highest_m, tallness);
        const bare_m: f32 = sizes.bare_m + sizes.bare_share * length_m;
        // The branches of one tree in ten hang in the way.
        const hangs_low: bool = rng.nextFloat01() < 0.1;
        return .{
            .kind = kind,
            .foot = foot,
            .length_m = length_m,
            .form = form,
            .bare_m = if (hangs_low) 0.35 * bare_m else bare_m,
            .is_thick = length_m > sizes.thick_from_m,
        };
    }

    /// A plant without a trunk that stands: a bush, a boulder, a fallen log, or for `.thicket` a thicket or a young
    /// spruce. Null where the ground does not take a log.
    fn lowPlantIn(
        self: *const TerrainGenerator,
        column: *const ColumnSample,
        foot: [3]i32,
        woods: f32,
        low_kind: flora.Kind,
        rng: *SpatialRng,
    ) ?flora.Plant {
        const size: f32 = rng.nextFloat01();
        const form: f32 = rng.nextFloat01();
        const x_m: f32 = metersAt(foot[0]);
        const y_m: f32 = metersAt(foot[1]);
        const among: flora.Kind = self.treeKindAt(column, x_m, y_m, 0.5);
        switch (low_kind) {
            .bush => return .{ .kind = .bush, .foot = foot, .length_m = 0.0, .form = form },
            .boulder => return .{
                .kind = .boulder,
                .foot = foot,
                // Most of them are small.
                .length_m = 0.45 + 1.0 * size * size,
                .form = form,
                .is_mossy = woods > 0.45,
            },
            .fallen_log => {
                const lies_along_x: bool = rng.nextBits(1) == 0;
                const length_m: f32 = 3.0 + size;
                return self.logOn(foot, length_m, lies_along_x, form, among);
            },
            else => {
                // Under spruces grow young ones, and here and there one stands among other trees too.
                const is_young_spruce: bool = form > (if (among == .spruce) @as(f32, 0.30) else 0.88);
                return .{
                    .kind = if (is_young_spruce) .young_spruce else .thicket,
                    .foot = foot,
                    .length_m = if (is_young_spruce) 1.4 + 2.0 * size else 1.2 + 1.1 * size,
                    .form = form,
                    .among = among,
                };
            },
        }
    }

    /// The log that lies with one end on `foot`, or null where the ground falls or rises too much along it or is wet.
    fn logOn(
        self: *const TerrainGenerator,
        foot: [3]i32,
        length_m: f32,
        lies_along_x: bool,
        form: f32,
        among: flora.Kind,
    ) ?flora.Plant {
        const to_far_end: i32 = @floor((length_m - 1.0) * voxel.blocks_per_m);
        const far_end: ColumnSample = self.sampleColumn(
            foot[0] + (if (lies_along_x) to_far_end else 0),
            foot[1] + (if (lies_along_x) 0 else to_far_end),
        );
        const rise: i32 = far_end.surface_height + 1 - foot[2];
        if (far_end.isWet() or @abs(rise) > inBlocks(1)) {
            return null;
        }
        return .{
            .kind = .fallen_log,
            .foot = foot,
            .length_m = length_m,
            .form = form,
            .is_thick = form > 0.5,
            .lies_along_x = lies_along_x,
            .rise_m = metersAt(rise),
            .among = among,
        };
    }

    /// The log to sit on in a landmark's clearing, of a tree that grows near by.
    pub fn logInClearing(self: *const TerrainGenerator, landmark: *const landmarks.Landmark) ?flora.Plant {
        if (!landmark.hasLake()) {
            return null;
        }
        const x: i32 = @floor(landmark.seat[0] * voxel.blocks_per_m);
        const y: i32 = @floor(landmark.seat[1] * voxel.blocks_per_m);
        const column: ColumnSample = self.sampleColumn(x, y);
        const foot: [3]i32 = .{ x, y, column.surface_height + 1 };
        const among: flora.Kind = self.treeKindAt(&column, landmark.seat[0], landmark.seat[1], 0.5);
        return self.logOn(foot, landmarks.seat_length_m, landmark.seat_along_x, 1.0, among);
    }

    /// The tree in whose trunk `block` grew, whether it still stands or not; null for any other place.
    pub fn treeAt(self: *const TerrainGenerator, block: [3]i32) ?flora.Plant {
        // No trunk is wider than the square meter it stands in.
        const cell_x: i32 = @divFloor(block[0], voxel.blocks_per_m);
        const cell_y: i32 = @divFloor(block[1], voxel.blocks_per_m);
        const tree: flora.Plant = self.plantAt(cell_x, cell_y, false) orelse return null;
        return if (blocksAround(tree).holds(block) and partAt(tree, block) == .wood) tree else null;
    }

    /// The other trees that grew within `reach_m` meters of `tree` along x and along y, whether they still stand or
    /// not, as many as `out_trees` takes.
    pub fn treesAround(
        self: *const TerrainGenerator,
        tree: flora.Plant,
        reach_m: i32,
        out_trees: []flora.Plant,
    ) []const flora.Plant {
        const cell_x: i32 = @divFloor(tree.foot[0], voxel.blocks_per_m);
        const cell_y: i32 = @divFloor(tree.foot[1], voxel.blocks_per_m);
        var count: usize = 0;
        var x: i32 = cell_x - reach_m;
        while (x <= cell_x + reach_m) : (x += 1) {
            var y: i32 = cell_y - reach_m;
            while (y <= cell_y + reach_m) : (y += 1) {
                const is_itself: bool = x == cell_x and y == cell_y;
                if (is_itself or count == out_trees.len) {
                    continue;
                }
                out_trees[count] = self.plantAt(x, y, false) orelse continue;
                count += 1;
            }
        }
        return out_trees[0..count];
    }

    /// Collects the plants that reach into a column or into the voxels just beyond its walls, in an order that is the
    /// same for every column. The log of a clearing comes last.
    fn gatherPlants(
        self: *const TerrainGenerator,
        allocator: Allocator,
        column_pos: voxel.ChunkPosition,
        out_plants: *ArrayList(flora.Plant),
    ) Allocator.Error!void {
        if (column_pos.voxel_size > coarsest_trees) {
            return;
        }
        const undergrowth: bool = column_pos.voxel_size <= coarsest_undergrowth;
        const step: i32 = column_pos.voxel_size;
        const first_voxel_x: i32 = @divExact(column_pos.world_x, step) - 1;
        const first_voxel_y: i32 = @divExact(column_pos.world_y, step) - 1;
        const past_voxel_x: i32 = first_voxel_x + voxel.chunk_size + 2;
        const past_voxel_y: i32 = first_voxel_y + voxel.chunk_size + 2;
        // Trees reach out to every side; a log lies toward higher x or y.
        const reach_ahead: i32 = @ceil(flora.widest_crown_m);
        const reach_back: i32 = @ceil(@max(flora.widest_crown_m, flora.longest_log_m));
        const first_x: i32 = @divFloor(first_voxel_x * step, voxel.blocks_per_m) - reach_back;
        const first_y: i32 = @divFloor(first_voxel_y * step, voxel.blocks_per_m) - reach_back;
        const last_x: i32 = @divFloor(past_voxel_x * step - 1, voxel.blocks_per_m) + reach_ahead;
        const last_y: i32 = @divFloor(past_voxel_y * step - 1, voxel.blocks_per_m) + reach_ahead;
        var cell_x: i32 = first_x;
        while (cell_x <= last_x) : (cell_x += 1) {
            var cell_y: i32 = first_y;
            while (cell_y <= last_y) : (cell_y += 1) {
                const plant: flora.Plant = self.plantAt(cell_x, cell_y, undergrowth) orelse continue;
                if (reachesInto(plant, column_pos)) {
                    try out_plants.append(allocator, plant);
                }
            }
        }
        if (undergrowth) {
            // A landmark lies far inside its cell, and a column this fine is narrow: no other cell's comes near it.
            const cell: [2]i32 = landmarks.cellOf(.{ metersAt(column_pos.world_x), metersAt(column_pos.world_y) });
            const landmark: landmarks.Landmark = self.landmarkIn(cell[0], cell[1]) orelse return;
            const log: flora.Plant = self.logInClearing(&landmark) orelse return;
            if (reachesInto(log, column_pos)) {
                try out_plants.append(allocator, log);
            }
        }
    }

    /// Whether a plant may have a part in a column or in the voxels just beyond its walls.
    fn reachesInto(plant: flora.Plant, column_pos: voxel.ChunkPosition) bool {
        const step: i32 = column_pos.voxel_size;
        const first_x: i32 = @divExact(column_pos.world_x, step) - 1;
        const first_y: i32 = @divExact(column_pos.world_y, step) - 1;
        const range: VoxelRange = voxelsAround(plant, column_pos.voxel_size);
        return range.first[0] < first_x + voxel.chunk_size + 2 and
            range.past[0] > first_x and
            range.first[1] < first_y + voxel.chunk_size + 2 and
            range.past[1] > first_y;
    }
};

/// What the chunks of one column share: its ground, one voxel beyond its walls too, the plants that reach into it, and
/// what there is to see of it. Worked out once by `init`, then `fillSlots` builds the blocks of any part of it.
pub const ColumnPlan = struct {
    const side: usize = voxel.chunk_size + 2;

    generator: *const TerrainGenerator,
    /// The column's chunk at height 0.
    pos: voxel.ChunkPosition,
    /// The column's own (x, y) at [x + 1][y + 1].
    ground: [side][side]GroundColumn,
    highest_ground: i32,
    plants: ArrayList(flora.Plant),
    /// From the lowest ground, or that of a column beside this one at the foot of a cliff, up to the highest ground,
    /// water or treetop: everything these columns show from above.
    span: voxel.GroundSpan,

    /// Works out the column that `chunk_pos` lies in. Afterwards `deinit` has to free its plants, also when it fails.
    pub fn init(
        self: *ColumnPlan,
        allocator: Allocator,
        generator: *const TerrainGenerator,
        chunk_pos: voxel.ChunkPosition,
    ) Allocator.Error!void {
        self.* = .{
            .generator = generator,
            .pos = chunk_pos.column(),
            .ground = undefined,
            .highest_ground = -1_000_000,
            .plants = .empty,
            .span = .{ .low = 1_000_000, .high = generator.sea_level_z },
        };
        self.layGround();
        try generator.gatherPlants(allocator, self.pos, &self.plants);
        const step: i32 = chunk_pos.voxel_size;
        const corner_x: i32 = @divExact(chunk_pos.world_x, step);
        const corner_y: i32 = @divExact(chunk_pos.world_y, step);
        for (self.plants.items) |plant| {
            const range: VoxelRange = voxelsAround(plant, chunk_pos.voxel_size);
            const stands_in_column: bool = range.first[0] < corner_x + voxel.chunk_size and
                range.past[0] > corner_x and
                range.first[1] < corner_y + voxel.chunk_size and
                range.past[1] > corner_y;
            if (stands_in_column) {
                self.span.high = @max(self.span.high, (range.past[2] - 1) * step);
            }
        }
    }

    pub fn deinit(self: *ColumnPlan, allocator: Allocator) void {
        self.plants.deinit(allocator);
    }

    /// Fills `ground`, `highest_ground` and `span` from the climate, the hills and the streams.
    fn layGround(self: *ColumnPlan) void {
        const generator: *const TerrainGenerator = self.generator;
        const seed: u64 = generator.world_seed;
        const step: i32 = self.pos.voxel_size;
        // The coarsest levels leave out what is narrower than two of their voxels: bumps of 16 m, and the streams.
        const include_rough: bool = step <= 16;
        const include_streams: bool = step <= 8;

        var temp_map: ColumnMap = undefined;
        var cont_map: ColumnMap = undefined;
        var humid_map: ColumnMap = undefined;
        var veg_map: ColumnMap = undefined;
        var mtn_map: ColumnMap = undefined;
        var hill_map: ColumnMap = undefined;
        var rough_map: ColumnMap = undefined;
        var stream_map: ColumnMap = undefined;
        fillColumnMap(.round, 3, seed ^ 0x1010_1010, 768.0, self.pos, &temp_map);
        fillColumnMap(.round, 4, seed ^ 0x2020_2020, 960.0, self.pos, &cont_map);
        fillColumnMap(.round, 3, seed ^ 0x3030_3030, 640.0, self.pos, &humid_map);
        fillColumnMap(.round, 3, seed ^ 0x4040_4040, 512.0, self.pos, &veg_map);
        fillColumnMap(.ridged, 4, seed ^ 0x5050_5050, 420.0, self.pos, &mtn_map);
        fillColumnMap(.round, 3, seed ^ 0x6060_6060, 128.0, self.pos, &hill_map);
        if (include_rough) {
            fillColumnMap(.round, 2, seed ^ 0x7070_7070, 32.0, self.pos, &rough_map);
        }
        if (include_streams) {
            fillColumnMap(.round, 3, seed ^ 0x8822_4466, 220.0, self.pos, &stream_map);
        }

        // Only a chunk near a landmark asks for the noises that shape it.
        var finder: TerrainGenerator.LandmarkFinder = .{ .generator = generator };
        const last: i32 = (_i32(map_side) - 3) * step;
        var is_near_landmark: bool = false;
        for (0..4) |corner| {
            const corner_x: i32 = self.pos.world_x + (if (corner % 2 == 0) -2 * step else last);
            const corner_y: i32 = self.pos.world_y + (if (corner / 2 == 0) -2 * step else last);
            is_near_landmark = is_near_landmark or finder.near(.{ metersAt(corner_x), metersAt(corner_y) }) != null;
        }
        var outline_map: ColumnMap = @splat(@splat(0.5));
        var ridge_map: ColumnMap = @splat(@splat(0.36));
        if (is_near_landmark) {
            fillColumnMap(
                .round,
                landmarks.outline_octaves,
                seed ^ landmarks.outline_seed,
                landmarks.outline_wavelength_m,
                self.pos,
                &outline_map,
            );
            fillColumnMap(
                .ridged,
                landmarks.ridge_octaves,
                seed ^ landmarks.ridge_seed,
                landmarks.ridge_wavelength_m,
                self.pos,
                &ridge_map,
            );
        }

        var columns: [map_side][map_side]ColumnSample = undefined;
        for (0..map_side) |map_x| {
            const world_x: i32 = self.pos.world_x + (_i32(map_x) - 2) * step;
            for (0..map_side) |map_y| {
                const world_y: i32 = self.pos.world_y + (_i32(map_y) - 2) * step;
                const landmark: ?*const landmarks.Landmark = finder.near(.{ metersAt(world_x), metersAt(world_y) });
                columns[map_x][map_y] = generator.columnFrom(
                    .{
                        .temperature = temp_map[map_x][map_y],
                        .continentality = cont_map[map_x][map_y],
                        .humidity = humid_map[map_x][map_y],
                        .vegetation = veg_map[map_x][map_y],
                        .mountainness = mtn_map[map_x][map_y],
                    },
                    .{
                        .hill = hill_map[map_x][map_y],
                        .rough = if (include_rough) rough_map[map_x][map_y] else 0.5,
                        .stream = if (include_streams) stream_map[map_x][map_y] else 0.0,
                        .outline = if (landmark != null) outline_map[map_x][map_y] else 0.5,
                        .ridge = if (landmark != null) ridge_map[map_x][map_y] else 0.36,
                    },
                    landmark,
                    world_x,
                    world_y,
                    include_streams,
                );
            }
        }

        for (0..side) |x| {
            for (0..side) |y| {
                const sample: *const ColumnSample = &columns[x + 1][y + 1];
                const surface_z: i32 = sample.surface_height;
                // How much the ground rises or falls over the two voxels around this one, along x and y together.
                const slope_x: i32 = columns[x + 2][y + 1].surface_height - columns[x][y + 1].surface_height;
                const slope_y: i32 = columns[x + 1][y + 2].surface_height - columns[x + 1][y].surface_height;
                const slope: i32 = _i32(@abs(slope_x)) + _i32(@abs(slope_y));
                const world_x: i32 = self.pos.world_x + (_i32(x) - 1) * step;
                const world_y: i32 = self.pos.world_y + (_i32(y) - 1) * step;
                const column: GroundColumn =
                    generator.coverGround(sample, slope, world_x, world_y, self.pos.voxel_size);
                self.ground[x][y] = column;
                self.highest_ground = @max(self.highest_ground, surface_z);
                self.span.low = @min(self.span.low, surface_z);
                const is_own_column: bool = x > 0 and x < side - 1 and y > 0 and y < side - 1;
                if (is_own_column) {
                    self.span.high = @max(self.span.high, column.cover_z, column.water_z);
                    if (column.has_overhang) {
                        self.span.low = @min(self.span.low, surface_z - overhang_floor - 1);
                    }
                }
            }
        }
    }

    /// Writes what lies in the voxels of `box` to `out_slots`, z fastest, then y, then x. The box may be of any height
    /// at any depth, and reach one voxel beyond the column's walls.
    pub fn fillSlots(
        self: *const ColumnPlan,
        box: VoxelRange,
        out_slots: []TerrainSlot,
    ) void {
        const step: i32 = self.pos.voxel_size;
        const size_x: usize = @intCast(box.past[0] - box.first[0]);
        const size_y: usize = @intCast(box.past[1] - box.first[1]);
        const size_z: usize = @intCast(box.past[2] - box.first[2]);
        zm.assert(out_slots.len == size_x * size_y * size_z, @src());
        const first_x: usize = @intCast(box.first[0] - @divExact(self.pos.world_x, step) + 1);
        const first_y: usize = @intCast(box.first[1] - @divExact(self.pos.world_y, step) + 1);
        const bottom_z: i32 = box.first[2] * step;
        @memset(out_slots, .air);

        // Caves and ores are finer than the coarser levels show.
        const shows_inside: bool = step <= 2 and bottom_z < self.highest_ground;
        const gen: *const TerrainGenerator = self.generator;
        const inside: ?InsideNoise = if (shows_inside)
            InsideNoise.init(gen.world_seed, gen.sea_level_z, gen.bedrock_z, box, self.pos.voxel_size)
        else
            null;

        for (0..size_x) |x| {
            const x_m: f32 = metersAt((box.first[0] + _i32(x)) * step);
            for (0..size_y) |y| {
                const ground: *const GroundColumn = &self.ground[first_x + x][first_y + y];
                const highest_z: i32 = @max(ground.cover_z, ground.water_z);
                if (bottom_z > highest_z) {
                    continue;
                }
                const column_start: usize = (x * size_y + y) * size_z;
                const filled: usize = @min(_usize(@divFloor(highest_z - bottom_z, step)) + 1, size_z);
                for (out_slots[column_start..][0..filled], 0..) |*slot, up| {
                    const world_z: i32 = bottom_z + _i32(up) * step;
                    slot.* = if (world_z > ground.surface_z)
                        (if (world_z <= ground.water_z) .water else ground.cover)
                    else if (world_z + step > ground.surface_z)
                        ground.top
                    else if (world_z >= ground.surface_z - ground.subsoil_depth)
                        ground.subsoil
                    else if (world_z <= gen.bedrock_z)
                        .bedrock
                    else
                        .stone;
                }

                // Neither stone nor caves lie above this height.
                const inside_top_z: i32 = if (ground.allows_cave_mouth)
                    ground.surface_z
                else
                    ground.surface_z - @min(ground.subsoil_depth, cave_cover) - 1;
                if (inside) |*known| {
                    if (bottom_z <= inside_top_z) {
                        const worked: usize = @min(_usize(@divFloor(inside_top_z - bottom_z, step)) + 1, size_z);
                        const world_x: i32 = (box.first[0] + _i32(x)) * step;
                        const world_y: i32 = (box.first[1] + _i32(y)) * step;
                        known.workColumn(
                            world_x,
                            world_y,
                            x_m,
                            metersAt(world_y),
                            ground.surface_z,
                            ground.allows_cave_mouth,
                            bottom_z,
                            self.pos.voxel_size,
                            out_slots[column_start..][0..worked],
                        );
                    }
                }
                if (ground.has_overhang) {
                    const floor_z: i32 = ground.surface_z - overhang_floor;
                    const roof_z: i32 = ground.surface_z - overhang_roof;
                    for (out_slots[column_start..][0..size_z], 0..) |*slot, up| {
                        const world_z: i32 = bottom_z + _i32(up);
                        if (world_z >= floor_z and world_z < roof_z) {
                            slot.* = .air;
                        }
                    }
                }
            }
        }

        for (self.plants.items) |plant| {
            stampPlant(plant, self.pos.voxel_size, box, out_slots);
        }
    }
};

/// Fills `out_chunk` with the untouched land at its place and level (`voxel_size` 1..32), and tells between which
/// heights the column it lies in has something to show. Called by `ServerWorld.getOrGenerateChunk` (`world_sim.zig`)
/// and `runReleaseBenchmarks`; the workers build a whole column at once (`column_kernel.buildColumn`).
pub fn generateChunk(
    generator: *const TerrainGenerator,
    allocator: Allocator,
    out_chunk: *voxel.Chunk,
) Allocator.Error!voxel.GroundSpan {
    var plan: ColumnPlan = undefined;
    defer plan.deinit(allocator);
    try plan.init(allocator, generator, out_chunk.pos);
    if (out_chunk.pos.world_z > plan.span.high) {
        try out_chunk.voxels.fillUniform(allocator, voxel.Block.air);
        out_chunk.is_natural = true;
        return plan.span;
    }
    const step: i32 = out_chunk.pos.voxel_size;
    const corner: [3]i32 = .{
        @divExact(out_chunk.pos.world_x, step),
        @divExact(out_chunk.pos.world_y, step),
        @divExact(out_chunk.pos.world_z, step),
    };
    var slots: [voxel.chunk_volume]TerrainSlot = undefined;
    plan.fillSlots(.{
        .first = corner,
        .past = .{ corner[0] + voxel.chunk_size, corner[1] + voxel.chunk_size, corner[2] + voxel.chunk_size },
    }, &slots);
    try generator.packChunk(allocator, &slots, out_chunk);
    return plan.span;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "TerrainGenerator: pure determinism across runs and uniform sky early-out" {
    var registry: voxel.BlockRegistry = .init(testing_allocator);
    defer registry.deinit();
    try registry.registerBuiltInBlocks();

    const gen: TerrainGenerator = .init(0xC0B12_5EED, &registry);

    // High sky chunk early-outs to uniform air (0 bytes of packed voxel indices).
    var sky_chunk: voxel.Chunk = try .init(testing_allocator, .{ .world_x = 0, .world_y = 0, .world_z = 768 });
    defer sky_chunk.deinit(testing_allocator);
    const sky_span: voxel.GroundSpan = try generateChunk(&gen, testing_allocator, &sky_chunk);
    try expect(sky_chunk.is_natural);
    try expect(sky_chunk.voxels.isUniform());
    try expectEqual(voxel.Block.air, sky_chunk.getBlock(10, 10, 10));

    // Surface chunk generated twice yields bit-for-bit identical voxels.
    const surface_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    var chunk_a: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_a.deinit(testing_allocator);
    var chunk_b: voxel.Chunk = try .init(testing_allocator, surface_pos);
    defer chunk_b.deinit(testing_allocator);

    // Every chunk of a column tells the same span.
    try expectEqual(sky_span, try generateChunk(&gen, testing_allocator, &chunk_a));
    try expectEqual(sky_span, try generateChunk(&gen, testing_allocator, &chunk_b));

    var non_air_count: usize = 0;
    var x: usize = 0;
    while (x < voxel.chunk_size) : (x += 1) {
        var y: usize = 0;
        while (y < voxel.chunk_size) : (y += 1) {
            var z: usize = 0;
            while (z < voxel.chunk_size) : (z += 1) {
                const a: voxel.Block = chunk_a.getBlock(@intCast(x), @intCast(y), @intCast(z));
                const b: voxel.Block = chunk_b.getBlock(@intCast(x), @intCast(y), @intCast(z));
                try expectEqual(a, b);
                if (!a.isAir()) {
                    non_air_count += 1;
                }
            }
        }
    }
    try expect(non_air_count > 0);
}

fn isPlantBlock(gen: *const TerrainGenerator, typ: u16) bool {
    return gen.blocks.isTrunk(typ) or gen.blocks.isGrowth(typ);
}

/// Every plant whose foot stands on the columns from `first` up to but not including `past`, or `reach_m` meters
/// outside.
fn plantsAround(
    gen: *const TerrainGenerator,
    first: [3]i32,
    past: [3]i32,
    reach_m: i32,
    out_plants: *ArrayList(flora.Plant),
) !void {
    var cell_x: i32 = @divFloor(first[0], voxel.blocks_per_m) - reach_m;
    while ((cell_x - reach_m) * voxel.blocks_per_m < past[0]) : (cell_x += 1) {
        var cell_y: i32 = @divFloor(first[1], voxel.blocks_per_m) - reach_m;
        while ((cell_y - reach_m) * voxel.blocks_per_m < past[1]) : (cell_y += 1) {
            if (gen.plantAt(cell_x, cell_y, true)) |plant| {
                try out_plants.append(testing_allocator, plant);
            }
        }
    }
}

/// The chunks of one level over a square of columns, as high as their ground span asks for: what the tests below look
/// at. Blocks outside it read as air.
const TestLand = struct {
    chunks: ArrayList(voxel.Chunk) = .empty,
    /// The boulders on it: their blocks are those of the ground.
    boulders: ArrayList(flora.Plant) = .empty,
    first: [3]i32,
    past: [3]i32,
    voxel_size: u31,

    /// Generates `chunks_across` by `chunks_across` columns of chunks from the one that holds (`world_x`, `world_y`).
    fn init(
        gen: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
        chunks_across: i32,
        voxel_size: u31,
    ) !TestLand {
        const width: i32 = voxel.chunk_size * @as(i32, voxel_size);
        const first_x: i32 = @divFloor(world_x, width) * width;
        const first_y: i32 = @divFloor(world_y, width) * width;
        var land: TestLand = .{
            .first = .{ first_x, first_y, 1_000_000 },
            .past = .{ first_x + chunks_across * width, first_y + chunks_across * width, -1_000_000 },
            .voxel_size = voxel_size,
        };
        errdefer land.deinit();
        for (0.._usize(chunks_across * chunks_across)) |which| {
            const chunk_x: i32 = first_x + @rem(_i32(which), chunks_across) * width;
            const chunk_y: i32 = first_y + @divFloor(_i32(which), chunks_across) * width;
            // Any chunk of the column knows how high the others go.
            var layer_z: i32 = 0;
            var past_z: i32 = width;
            var is_first: bool = true;
            while (layer_z < past_z) : (layer_z += width) {
                var chunk: voxel.Chunk = try .init(testing_allocator, .{
                    .world_x = chunk_x,
                    .world_y = chunk_y,
                    .world_z = layer_z,
                    .voxel_size = voxel_size,
                });
                errdefer chunk.deinit(testing_allocator);
                const span: voxel.GroundSpan = try generateChunk(gen, testing_allocator, &chunk);
                if (is_first) {
                    is_first = false;
                    past_z = (@divFloor(span.high, width) + 1) * width;
                    const low_z: i32 = @divFloor(span.low, width) * width;
                    if (low_z != layer_z) {
                        chunk.deinit(testing_allocator);
                        layer_z = low_z - width;
                        continue;
                    }
                }
                land.first[2] = @min(land.first[2], layer_z);
                land.past[2] = @max(land.past[2], layer_z + width);
                try land.chunks.append(testing_allocator, chunk);
            }
        }
        if (voxel_size <= coarsest_undergrowth) {
            var plants: ArrayList(flora.Plant) = .empty;
            defer plants.deinit(testing_allocator);
            try plantsAround(gen, land.first, land.past, 3, &plants);
            for (plants.items) |plant| {
                if (plant.kind == .boulder) {
                    try land.boulders.append(testing_allocator, plant);
                }
            }
        }
        return land;
    }

    fn deinit(self: *TestLand) void {
        for (self.chunks.items) |*chunk| {
            chunk.deinit(testing_allocator);
        }
        self.chunks.deinit(testing_allocator);
        self.boulders.deinit(testing_allocator);
    }

    /// Whether a boulder may lie on a column of blocks.
    fn mayHoldBoulder(self: *const TestLand, world_x: i32, world_y: i32) bool {
        const reach: f32 = (flora.widest_growth_m + 0.5) * voxel.blocks_per_m + _f32(self.voxel_size);
        return for (self.boulders.items) |boulder| {
            if (@max(_f32(@abs(boulder.foot[0] - world_x)), _f32(@abs(boulder.foot[1] - world_y))) < reach) {
                break true;
            }
        } else false;
    }

    /// The voxel that holds a block.
    fn voxelAt(self: *const TestLand, block: [3]i32) voxel.Block {
        const step: i32 = self.voxel_size;
        const width: i32 = voxel.chunk_size * step;
        for (self.chunks.items) |*chunk| {
            const from_corner: [3]i32 = .{
                block[0] - chunk.pos.world_x,
                block[1] - chunk.pos.world_y,
                block[2] - chunk.pos.world_z,
            };
            const is_inside: bool = @min(from_corner[0], from_corner[1], from_corner[2]) >= 0 and
                @max(from_corner[0], from_corner[1], from_corner[2]) < width;
            if (is_inside) {
                return chunk.getBlock(
                    @intCast(@divFloor(from_corner[0], step)),
                    @intCast(@divFloor(from_corner[1], step)),
                    @intCast(@divFloor(from_corner[2], step)),
                );
            }
        }
        return .air;
    }

    /// Whether a block lies deeper than the lowest chunk of its column: inside the ground, where nothing was made.
    fn isTooDeep(self: *const TestLand, block: [3]i32) bool {
        const width: i32 = voxel.chunk_size * @as(i32, self.voxel_size);
        var lowest_z: i32 = 1_000_000;
        for (self.chunks.items) |*chunk| {
            const is_same_column: bool = @divFloor(block[0], width) * width == chunk.pos.world_x and
                @divFloor(block[1], width) * width == chunk.pos.world_y;
            if (is_same_column) {
                lowest_z = @min(lowest_z, chunk.pos.world_z);
            }
        }
        return block[2] < lowest_z;
    }

    /// Its type; 0 is air.
    fn typeAt(self: *const TestLand, block: [3]i32) u16 {
        return self.voxelAt(block).typ;
    }

    /// The top of the ground or the water in a column of voxels, as the player sees it, in blocks. Plants do not count.
    fn drawnTop(
        self: *const TestLand,
        gen: *const TerrainGenerator,
        world_x: i32,
        world_y: i32,
    ) i32 {
        const step: i32 = self.voxel_size;
        var z: i32 = self.past[2] - step;
        while (z >= self.first[2]) : (z -= step) {
            const typ: u16 = self.typeAt(.{ world_x, world_y, z });
            if (typ != 0 and !isPlantBlock(gen, typ)) {
                return z + step - (step - 1);
            }
        }
        return self.first[2];
    }
};

test "a column knows the blocks just beyond its walls as the columns there do, and a box of any height the same" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const padded: usize = voxel.chunk_size + 2;
    const slots: []TerrainSlot = try testing_allocator.alloc(TerrainSlot, padded * padded * padded);
    defer testing_allocator.free(slots);
    const other_slots: []TerrainSlot = try testing_allocator.alloc(TerrainSlot, voxel.chunk_volume);
    defer testing_allocator.free(other_slots);

    // A mountain, a shore thirty kilometers out, and woods; the coarser levels look at the first three.
    const places_m = [_][2]i32{
        .{ -479, 519 },  .{ -30_011, 29_987 }, .{ -680, -152 }, .{ 200, 848 },   .{ -840, -112 }, .{ -660, -140 },
        .{ -470, 540 },  .{ -510, 560 },       .{ -440, 580 },  .{ -420, 520 },  .{ -500, 500 },  .{ -530, 530 },
        .{ -640, -112 }, .{ 240, 848 },        .{ 200, 648 },   .{ -700, -160 }, .{ -690, -120 }, .{ -650, -170 },
    };
    var found: [terrain_palette_len]u32 = @splat(0);
    for ([_]u31{ 1, 2, 4, 8, 16, 32 }) |voxel_size| {
        const step: i32 = voxel_size;
        const lod_level: voxel.LodLevel = @fromBackingInt(@intCast(@ctz(voxel_size)));
        for (places_m[0..(if (voxel_size == 1) places_m.len else 3)]) |place_m| {
            const place_x: i32 = inBlocksAt(place_m[0]);
            const place_y: i32 = inBlocksAt(place_m[1]);
            const surface_z: i32 = gen.sampleColumn(place_x, place_y).surface_height;
            const pos: voxel.ChunkPosition = .fromWorldPos(.{ place_x, place_y, surface_z }, lod_level);
            // The layer the ground lies in, and the one under it.
            for (0..2) |layers_down| {
                var plan: ColumnPlan = undefined;
                defer plan.deinit(testing_allocator);
                try plan.init(testing_allocator, &gen, pos);
                const first: [3]i32 = .{
                    @divExact(pos.world_x, step) - 1,
                    @divExact(pos.world_y, step) - 1,
                    @divExact(pos.world_z, step) - _i32(layers_down) * voxel.chunk_size - 1,
                };
                const past_x: i32 = first[0] + _i32(padded);
                const past_y: i32 = first[1] + _i32(padded);
                plan.fillSlots(.{ .first = first, .past = .{ past_x, past_y, first[2] + _i32(padded) } }, slots);

                for (0..padded) |up| {
                    const slice: []TerrainSlot = other_slots[0 .. padded * padded];
                    const z: i32 = first[2] + _i32(up);
                    plan.fillSlots(.{
                        .first = .{ first[0], first[1], z },
                        .past = .{ past_x, past_y, z + 1 },
                    }, slice);
                    for (slice, 0..) |slot, column| {
                        try expectEqual(slot, slots[column * padded + up]);
                    }
                }

                for (0..9) |which| {
                    const aside_x: i32 = _i32(which / 3) - 1;
                    const aside_y: i32 = _i32(which % 3) - 1;
                    var other: ColumnPlan = undefined;
                    defer other.deinit(testing_allocator);
                    try other.init(testing_allocator, &gen, .{
                        .world_x = pos.world_x + aside_x * pos.chunkWidthBlocks(),
                        .world_y = pos.world_y + aside_y * pos.chunkWidthBlocks(),
                        .world_z = 0,
                        .voxel_size = voxel_size,
                    });
                    const corner: [3]i32 = .{
                        first[0] + 1 + aside_x * voxel.chunk_size,
                        first[1] + 1 + aside_y * voxel.chunk_size,
                        first[2] + 1,
                    };
                    other.fillSlots(.{
                        .first = corner,
                        .past = .{
                            corner[0] + voxel.chunk_size,
                            corner[1] + voxel.chunk_size,
                            corner[2] + voxel.chunk_size,
                        },
                    }, other_slots);
                    for (other_slots, 0..) |slot, index| {
                        const x: i32 = corner[0] + _i32(index >> 10) - first[0];
                        const y: i32 = corner[1] + _i32((index >> 5) & 31) - first[1];
                        if (@min(x, y) < 0 or @max(x, y) >= padded) {
                            continue;
                        }
                        const up: usize = (index & 31) + 1;
                        try expectEqual(slot, slots[(_usize(x) * padded + _usize(y)) * padded + up]);
                        found[@backingInt(slot)] += 1;
                    }
                }
            }
        }
    }
    // It looked at trees and bushes, at water, at caves' ores and at scree.
    for ([_]TerrainSlot{ .spruce_leaves, .spruce_log, .berry_bush, .water, .coal_ore, .stone, .scree_gravel }) |slot| {
        try expect(found[@backingInt(slot)] > 20);
    }
}

test "a column gathers every plant that reaches into it or into the voxels just beyond its walls" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    for ([_]u31{ 1, 2, 4, 8 }) |voxel_size| {
        const width: i32 = voxel.chunk_size * @as(i32, voxel_size);
        var expected: u32 = 0;
        var gathered: usize = 0;
        for (0..@divExact(64, voxel_size)) |which| {
            // A row of columns through deep woods.
            const world_x: i32 = (@divFloor(inBlocks(-690), width) + _i32(which % 8)) * width;
            const world_y: i32 = (@divFloor(inBlocks(-150), width) + _i32(which / 8)) * width;
            var plants: ArrayList(flora.Plant) = .empty;
            defer plants.deinit(testing_allocator);
            try gen.gatherPlants(
                testing_allocator,
                .{ .world_x = world_x, .world_y = world_y, .world_z = 0, .voxel_size = voxel_size },
                &plants,
            );
            gathered += plants.items.len;
            // Every square meter from ten meters before the column to ten meters behind it.
            const cells: i32 = @divFloor(width, voxel.blocks_per_m) + 21;
            for (0.._usize(cells * cells)) |cell| {
                const plant: flora.Plant = gen.plantAt(
                    @divFloor(world_x, voxel.blocks_per_m) - 10 + @rem(_i32(cell), cells),
                    @divFloor(world_y, voxel.blocks_per_m) - 10 + @divFloor(_i32(cell), cells),
                    voxel_size <= coarsest_undergrowth,
                ) orelse continue;
                const range: VoxelRange = voxelsAround(plant, voxel_size);
                const reaches_it: bool = range.past[0] * voxel_size > world_x - voxel_size and
                    range.past[1] * voxel_size > world_y - voxel_size and
                    range.first[0] * voxel_size <= world_x + width and
                    range.first[1] * voxel_size <= world_y + width;
                expected += @intFromBool(reaches_it);
            }
        }
        try expect(expected > 40);
        try expectEqual(expected, gathered);
    }
}

test "every level draws the sea at one height, and no ground above the ground it was sampled from" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(24_184_097_554, &registry);

    // A bay near the trailhead, at every level: the water's top is a third of a meter above the world's zero.
    for ([_]u31{ 1, 2, 4, 8, 16, 32 }) |voxel_size| {
        const step: i32 = voxel_size;
        var bay: TestLand = try .init(&gen, inBlocks(-200), inBlocks(288), 1, voxel_size);
        defer bay.deinit();
        var sea_columns: u32 = 0;
        for (0..voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = bay.first[0] + _i32(column / voxel.chunk_size) * step;
            const world_y: i32 = bay.first[1] + _i32(column % voxel.chunk_size) * step;
            if (bay.typeAt(.{ world_x, world_y, 0 }) == registry.built_ins.water) {
                try expectEqual(gen.sea_level_z + 1, bay.drawnTop(&gen, world_x, world_y));
                sea_columns += 1;
            }
        }
        try expect(sea_columns > 100);
    }

    // The meadow of the trailhead, against the real ground, or the stream over it, at the same places. Full detail
    // draws it exactly.
    for ([_]u31{ 1, 2, 4 }) |voxel_size| {
        const step: i32 = voxel_size;
        var meadow: TestLand = try .init(&gen, inBlocks(-320), inBlocks(256), 2, voxel_size);
        defer meadow.deinit();
        for (0..4 * voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = meadow.first[0] + _i32(column / (2 * voxel.chunk_size)) * step;
            const world_y: i32 = meadow.first[1] + _i32(column % (2 * voxel.chunk_size)) * step;
            if (meadow.mayHoldBoulder(world_x, world_y)) {
                continue;
            }
            const real: ColumnSample = gen.sampleColumn(world_x, world_y);
            const real_top: i32 = @max(real.surface_height, real.water_level_z) + 1;
            const drawn_top: i32 = meadow.drawnTop(&gen, world_x, world_y);
            try expect(drawn_top <= real_top and drawn_top > real_top - step);
        }
    }
}

test "a chunk knows its columns bit for bit as a single look at the ground does, high up and far out" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // The shore of a lake and the mountain beside it, across the world's zero, and thirty kilometers out, where a sixth
    // digit is a block.
    const places_m = [_][2]i32{
        .{ -320, 288 }, .{ -5, -5 }, .{ -435, -372 }, .{ -644, -497 }, .{ 30_011, -29_987 },
    };
    for (places_m) |place_m| {
        var land: TestLand = try .init(
            &gen,
            place_m[0] * voxel.blocks_per_m,
            place_m[1] * voxel.blocks_per_m,
            1,
            1,
        );
        defer land.deinit();
        for (0..voxel.chunk_size * voxel.chunk_size) |column| {
            const world_x: i32 = land.first[0] + _i32(column / voxel.chunk_size);
            const world_y: i32 = land.first[1] + _i32(column % voxel.chunk_size);
            if (land.mayHoldBoulder(world_x, world_y)) {
                continue;
            }
            const real: ColumnSample = gen.sampleColumn(world_x, world_y);
            const real_top: i32 = @max(real.surface_height, real.water_level_z) + 1;
            try expectEqual(real_top, land.drawnTop(&gen, world_x, world_y));
        }
    }
}

/// Every plant whose foot stands in `land`, bushes and logs too.
fn plantsOf(
    gen: *const TerrainGenerator,
    land: *const TestLand,
    out_plants: *ArrayList(flora.Plant),
) !void {
    try plantsAround(gen, land.first, land.past, 0, out_plants);
}

test "plants stand whole across the walls between chunks" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // The south shore of a lake, six chunks across: there every kind of them grows.
    var land: TestLand = try .init(&gen, inBlocks(-440), inBlocks(-500), 6, 1);
    defer land.deinit();
    var plants: ArrayList(flora.Plant) = .empty;
    defer plants.deinit(testing_allocator);
    try plantsOf(&gen, &land, &plants);

    var found: [std.enums.values(flora.Kind).len]u32 = @splat(0);
    var across_walls: u32 = 0;
    for (plants.items) |plant| {
        const box: flora.Box = flora.boxOf(plant, voxel.block_m);
        const box_low: [3]f32 = box.low;
        const box_high: [3]f32 = box.high;
        var low: [3]i32 = undefined;
        var high: [3]i32 = undefined;
        for (0..3) |axis| {
            low[axis] = plant.foot[axis] + floori(i32, box_low[axis] / voxel.block_m);
            high[axis] = plant.foot[axis] + ceili(i32, box_high[axis] / voxel.block_m);
        }
        const is_whole_in_land: bool = low[0] >= land.first[0] and
            low[1] >= land.first[1] and
            high[0] < land.past[0] and
            high[1] < land.past[1];
        if (!is_whole_in_land) {
            continue;
        }
        found[@backingInt(plant.kind)] += 1;
        const crosses_x: bool = @divFloor(low[0], voxel.chunk_size) != @divFloor(high[0], voxel.chunk_size);
        const crosses_y: bool = @divFloor(low[1], voxel.chunk_size) != @divFloor(high[1], voxel.chunk_size);
        if (crosses_x and crosses_y) {
            across_walls += 1;
        }
        var x: i32 = low[0];
        while (x <= high[0]) : (x += 1) {
            var y: i32 = low[1];
            while (y <= high[1]) : (y += 1) {
                var z: i32 = low[2];
                while (z <= high[2]) : (z += 1) {
                    // The middle of the block, from the middle of the lower side of the foot.
                    const middle: Vec3 = .{
                        _f32(x - plant.foot[0]) * voxel.block_m,
                        _f32(y - plant.foot[1]) * voxel.block_m,
                        (_f32(z - plant.foot[2]) + 0.5) * voxel.block_m,
                    };
                    if (land.isTooDeep(.{ x, y, z })) {
                        continue;
                    }
                    const typ: u16 = land.typeAt(.{ x, y, z });
                    const is_ground: bool = typ != 0 and !isPlantBlock(&gen, typ);
                    switch (flora.partAt(plant, middle, voxel.block_m)) {
                        .nothing => {},
                        .leaves => try expect(typ != 0),
                        // The rock of a boulder counts as ground.
                        .wood => try expect(is_ground or gen.blocks.isTrunk(typ)),
                    }
                }
            }
        }
    }
    for (std.enums.values(flora.Kind), found) |kind, count| {
        const least: u32 = switch (kind) {
            .pine, .thicket => 50,
            .birch, .oak, .maple, .bush, .young_spruce, .boulder => 8,
            .spruce, .willow, .fallen_log => 4,
            .dead_tree => 1,
        };
        try expect(count >= least);
    }
    // Some of them stand on the corner of four chunks.
    try expect(across_walls >= 4);
}

test "the grain of a fallen log runs along it" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    var land: TestLand = try .init(&gen, inBlocks(-400), inBlocks(-420), 6, 1);
    defer land.deinit();
    var plants: ArrayList(flora.Plant) = .empty;
    defer plants.deinit(testing_allocator);
    try plantsOf(&gen, &land, &plants);

    var along: [2]u32 = @splat(0);
    for (plants.items) |plant| {
        if (plant.kind != .fallen_log) {
            continue;
        }
        const box: flora.Box = flora.boxOf(plant, voxel.block_m);
        const is_long_in_x: bool = box.high[0] - box.low[0] > box.high[1] - box.low[1];
        const grain: voxel.Neighbor = if (is_long_in_x) .pos_x else .pos_y;
        // Its wood lies somewhere above the ground at its foot.
        const wood: voxel.Block = for (0..4) |up| {
            const found: voxel.Block =
                land.voxelAt(.{ plant.foot[0], plant.foot[1], plant.foot[2] + _i32(up) });
            if (gen.blocks.isTrunk(found.typ)) {
                break found;
            }
        } else continue;
        try expectEqual(@as(u16, @backingInt(grain)), wood.data);
        along[if (is_long_in_x) 0 else 1] += 1;
    }
    try expect(@min(along[0], along[1]) >= 2);
}

/// The plants on a square of land and a few meters around it, by the square meter each stands on.
const PlantGrid = struct {
    /// The farthest one of them reaches.
    const reach_m: i32 = 4;
    first_m: [2]i32,
    side_m: i32,
    plants: []?flora.Plant,

    fn init(gen: *const TerrainGenerator, land: *const TestLand) !PlantGrid {
        const first_m: [2]i32 = .{
            @divFloor(land.first[0], voxel.blocks_per_m) - reach_m,
            @divFloor(land.first[1], voxel.blocks_per_m) - reach_m,
        };
        const side_m: i32 = @divFloor(land.past[0], voxel.blocks_per_m) + reach_m + 1 - first_m[0];
        const plants: []?flora.Plant = try testing_allocator.alloc(?flora.Plant, @intCast(side_m * side_m));
        for (plants, 0..) |*plant, which| {
            const from_first: i32 = _i32(which);
            plant.* = gen.plantAt(
                first_m[0] + @divFloor(from_first, side_m),
                first_m[1] + @rem(from_first, side_m),
                true,
            );
        }
        return .{ .first_m = first_m, .side_m = side_m, .plants = plants };
    }

    fn deinit(self: *PlantGrid) void {
        testing_allocator.free(self.plants);
    }

    fn at(self: *const PlantGrid, x_m: i32, y_m: i32) ?flora.Plant {
        const x: i32 = x_m - self.first_m[0];
        const y: i32 = y_m - self.first_m[1];
        const is_inside: bool = @min(x, y) >= 0 and @max(x, y) < self.side_m;
        return if (is_inside) self.plants[@intCast(x * self.side_m + y)] else null;
    }
};

test "a wood is the same wood at every level that has trees" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    var real_m3: f32 = 0.0;
    var real_middle_m: f32 = 0.0;
    for ([_]u31{ 1, 2, 4, 8 }) |voxel_size| {
        // The same 85 m by 85 m of ground at each level.
        var land: TestLand = try .init(
            &gen,
            inBlocks(-680),
            inBlocks(-152),
            @divExact(coarsest_trees, voxel_size),
            voxel_size,
        );
        defer land.deinit();
        var grid: PlantGrid = try .init(&gen, &land);
        defer grid.deinit();

        const step: i32 = voxel_size;
        const half: f32 = _f32(step) * 0.5;
        const voxel_m: f32 = metersAt(step);
        // The leaves of the trees alone: a bare trunk is not drawn in the coarsest cubes (`flora.zig`), and what grows
        // under the trees only in the fine ones.
        var crown_voxels: u32 = 0;
        // Where the middles of the crowns' voxels are drawn, in blocks from the foot of the tree next to each.
        var from_foot_sum: Vec3 = .{ 0.0, 0.0, 0.0 };
        for (land.chunks.items) |*chunk| {
            for (0..voxel.chunk_volume) |index| {
                const local: [3]i32 = .{ _i32(index >> 10), _i32((index >> 5) & 31), _i32(index & 31) };
                const block: voxel.Block = chunk.getBlock(@intCast(local[0]), @intCast(local[1]), @intCast(local[2]));
                if (!gen.blocks.isLeaves(block.typ)) {
                    continue;
                }
                const middle: Vec3 = .{
                    _f32(chunk.pos.world_x + local[0] * step) + half - 0.5,
                    _f32(chunk.pos.world_y + local[1] * step) + half - 0.5,
                    // Every coarse voxel is drawn a voxel lower but for one block.
                    _f32(chunk.pos.world_z + (local[2] - 1) * step + 1) + half,
                };
                const x_m: i32 = @divFloor(chunk.pos.world_x + local[0] * step, voxel.blocks_per_m);
                const y_m: i32 = @divFloor(chunk.pos.world_y + local[1] * step, voxel.blocks_per_m);
                var nearest: Vec3 = .{ 1000.0, 1000.0, 0.0 };
                var is_low_growth: bool = false;
                const side: i32 = 2 * PlantGrid.reach_m + 1;
                for (0..@intCast(side * side)) |around| {
                    const plant: flora.Plant = grid.at(
                        x_m - PlantGrid.reach_m + @divFloor(_i32(around), side),
                        y_m - PlantGrid.reach_m + @rem(_i32(around), side),
                    ) orelse continue;
                    const foot: Vec3 = .{ _f32(plant.foot[0]), _f32(plant.foot[1]), _f32(plant.foot[2]) };
                    const from_foot: Vec3 = middle - foot;
                    if (!plant.kind.isTree()) {
                        const is_its_own: bool = voxel_size <= coarsest_undergrowth and
                            flora.partAt(plant, from_foot * splat3(voxel.block_m), voxel_m) != .nothing;
                        is_low_growth = is_low_growth or is_its_own;
                        continue;
                    }
                    const is_nearer: bool = from_foot[0] * from_foot[0] + from_foot[1] * from_foot[1] <
                        nearest[0] * nearest[0] + nearest[1] * nearest[1];
                    if (is_nearer) {
                        nearest = from_foot;
                    }
                }
                if (!is_low_growth) {
                    crown_voxels += 1;
                    from_foot_sum += nearest;
                }
            }
        }
        const middle_m: Vec3 = from_foot_sum * splat3(voxel.block_m / _f32(crown_voxels));
        const crowns_m3: f32 = _f32(crown_voxels) * voxel_m * voxel_m * voxel_m;
        if (voxel_size == 1) {
            real_m3 = crowns_m3;
            real_middle_m = middle_m[2];
            try expect(real_m3 > 4000.0 and real_middle_m > 4.0);
        }
        // In the coarsest cubes a pine is a row of single ones: as wide as its needles, but with corners.
        const is_coarsest: bool = voxel_size == coarsest_trees;
        const most: f32 = if (is_coarsest) 1.6 else 1.1;
        const farthest_up_m: f32 = if (is_coarsest) 0.7 else 0.2;
        try expect(crowns_m3 > real_m3 * 0.88 and crowns_m3 < real_m3 * most);
        try expect(@max(@abs(middle_m[0]), @abs(middle_m[1])) < 0.1);
        try expect(@abs(middle_m[2] - real_middle_m) < farthest_up_m);
    }
}

test "one walks through the woods: the ground is free, nearly all of it can be reached, and few turns are needed" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // A body fills one column of blocks and is five of them high, and climbs one at a time (`physics.zig`).
    const body_height: i32 = 5;
    const highest_step: i32 = 1;
    // 64 m to every side: a gentle wood of pines, the steep one below the mountain, one of spruces, and the land around
    // the start, with the lake in it.
    const side: usize = 6 * voxel.chunk_size;
    for ([_][2]i32{ .{ -680, -152 }, .{ -720, -420 }, .{ 200, 848 }, .{ -451, -392 } }) |place_m| {
        var land: TestLand = try .init(&gen, inBlocksAt(place_m[0]), inBlocksAt(place_m[1]), 6, 1);
        defer land.deinit();
        const high: usize = @intCast(land.past[2] - land.first[2]);
        // Whether each block lets a body through, by columns, and room above the highest one.
        const is_open: []bool = try testing_allocator.alloc(bool, side * side * (high + 8));
        defer testing_allocator.free(is_open);
        @memset(is_open, true);
        for (land.chunks.items) |*chunk| {
            for (0..voxel.chunk_volume) |index| {
                const block: voxel.Block =
                    chunk.getBlock(@intCast(index >> 10), @intCast((index >> 5) & 31), @intCast(index & 31));
                const x: usize = @intCast(chunk.pos.world_x - land.first[0] + _i32(index >> 10));
                const y: usize = @intCast(chunk.pos.world_y - land.first[1] + _i32((index >> 5) & 31));
                const z: usize = @intCast(chunk.pos.world_z - land.first[2] + _i32(index & 31));
                const is_block_open: bool = block.isAir() or !registry.blockSpec(block.typ).collides;
                is_open[(x * side + y) * (high + 8) + z] = is_block_open;
            }
        }
        const Walk = struct {
            fn hasRoom(open: []const bool, layers: usize, column: usize, feet: i32) bool {
                return for (0..body_height) |up| {
                    if (!open[column * layers + _usize(feet) + up]) {
                        break false;
                    }
                } else true;
            }
        };
        const layers: usize = high + 8;

        // How high the feet are on every column, and whether that is on the ground and not on what lies there.
        const feet: []i32 = try testing_allocator.alloc(i32, side * side);
        defer testing_allocator.free(feet);
        const is_free: []bool = try testing_allocator.alloc(bool, side * side);
        defer testing_allocator.free(is_free);
        var dry_count: u32 = 0;
        var free_count: u32 = 0;
        for (feet, is_free, 0..) |*foot, *free, column| {
            const ground: ColumnSample = gen.sampleColumn(
                land.first[0] + _i32(column / side),
                land.first[1] + _i32(column % side),
            );
            foot.* = ground.surface_height + 1 - land.first[2];
            free.* = !ground.isWet() and Walk.hasRoom(is_open, layers, column, foot.*);
            dry_count += @intFromBool(!ground.isWet());
            free_count += @intFromBool(free.*);
            // Nobody walks through the water: a wall stands there.
            while (ground.isWet() or !Walk.hasRoom(is_open, layers, column, foot.*)) {
                foot.* += 1;
                if (foot.* + body_height >= layers) {
                    break;
                }
            }
        }

        // Outward from the first free column by the middle.
        const is_reached: []bool = try testing_allocator.alloc(bool, side * side);
        defer testing_allocator.free(is_reached);
        @memset(is_reached, false);
        var queue: ArrayList(u32) = .empty;
        defer queue.deinit(testing_allocator);
        var first: usize = side * side / 2 + side / 2;
        while (!is_free[first]) {
            first += 1;
        }
        is_reached[first] = true;
        try queue.append(testing_allocator, @intCast(first));
        const ways = [4][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } };
        var reached_count: u32 = 0;
        // Blocks walked straight ahead until something is in the way, from every reached column.
        var straight: u64 = 0;
        var next_in_queue: usize = 0;
        while (next_in_queue < queue.items.len) : (next_in_queue += 1) {
            const from: usize = queue.items[next_in_queue];
            reached_count += @intFromBool(is_free[from]);
            for (ways) |way| {
                var column: usize = from;
                while (true) : (straight += 1) {
                    const x: i32 = _i32(column / side) + way[0];
                    const y: i32 = _i32(column % side) + way[1];
                    if (@min(x, y) < 0 or @max(x, y) >= side) {
                        break;
                    }
                    const next: usize = @intCast(x * _i32(side) + y);
                    const higher: i32 = @max(feet[column], feet[next]);
                    const can_go: bool = feet[next] <= feet[column] + highest_step and
                        Walk.hasRoom(is_open, layers, column, higher) and
                        Walk.hasRoom(is_open, layers, next, higher);
                    if (!can_go) {
                        break;
                    }
                    if (!is_reached[next]) {
                        is_reached[next] = true;
                        try queue.append(testing_allocator, @intCast(next));
                    }
                    column = next;
                }
            }
        }
        const free_share: f32 = _f32(free_count) / _f32(dry_count);
        const reached_share: f32 = _f32(reached_count) / _f32(free_count);
        const straight_m: f32 = _f32(straight) / _f32(queue.items.len * ways.len) * voxel.block_m;
        try expect(free_share > 0.70);
        try expect(reached_share > 0.95);
        try expect(straight_m > 5.0);
    }
}

test "under nine trees in ten somebody finds room to stand" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    const body_height: i32 = 5;
    const reach: i32 = 14;
    const side: i32 = 2 * reach + 1;
    var tree_count: u32 = 0;
    var roomy_count: u32 = 0;
    // The same pieces of land, 64 m wide, as in the walk above.
    for ([_][2]i32{ .{ -680, -152 }, .{ -720, -420 }, .{ 200, 848 }, .{ -451, -392 } }) |place_m| {
        for (0..64 * 64) |cell| {
            const x_m: i32 = place_m[0] - 32 + _i32(cell % 64);
            const y_m: i32 = place_m[1] - 32 + _i32(cell / 64);
            const tree: flora.Plant = gen.plantAt(x_m, y_m, false) orelse continue;
            tree_count += 1;
            const has_room: bool = for (0..@intCast(side * side * body_height)) |which| {
                const block: [3]i32 = .{
                    tree.foot[0] - reach + @rem(_i32(which), side),
                    tree.foot[1] - reach + @rem(@divFloor(_i32(which), side), side),
                    tree.foot[2] + @divFloor(_i32(which), side * side),
                };
                if (partAt(tree, block) == .leaves) {
                    break false;
                }
            } else true;
            roomy_count += @intFromBool(has_room);
        }
    }
    try expect(tree_count > 400);
    try expect(10 * roomy_count >= 9 * tree_count);
}

test "a lake stays in its bed, and one wades out of it all around by steps of one block" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    for ([_]u64{ 0x5A17_C0B12, 7 }) |seed| {
        const gen: TerrainGenerator = .init(seed, &registry);
        const mark: landmarks.Landmark = for (0..81) |which| {
            const found: landmarks.Landmark =
                gen.landmarkIn(_i32(which % 9) - 4, _i32(which / 9) - 4) orelse continue;
            if (found.hasLake()) {
                break found;
            }
        } else unreachable;
        // Whatever hollow the noises make beside it, no ground there is lower than its water.
        const hollow: landmarks.Waves = .{ .hill = -1.0, .rough = -1.0, .outline = -1.0 };
        for (1..20) |meters| {
            const by_the_lake: landmarks.Imprint = .{ .valley = 1.0, .from_shore_m = _f32(meters) };
            const ground_m: f32 = mark.groundAt(mark.clearing, by_the_lake, hollow, -50.0);
            try expect(ground_m * voxel.blocks_per_m >= _f32(mark.water_z));
        }

        const reach_m: f32 = 1.25 * mark.lake_radius_m + 4.0;
        const across: usize = @floor(2.0 * reach_m * voxel.blocks_per_m);
        const low: [2]i32 = .{
            @floor((mark.lake[0] - reach_m) * voxel.blocks_per_m),
            @floor((mark.lake[1] - reach_m) * voxel.blocks_per_m),
        };
        var shores: u32 = 0;
        var steep_shores: u32 = 0;
        // Along lines a meter apart, from west to east and from south to north.
        for (0..2) |axis| {
            for (0..across / 3) |line| {
                var last: ?ColumnSample = null;
                for (0..across) |along| {
                    var place: [2]i32 = low;
                    place[axis] += _i32(along);
                    place[1 - axis] += _i32(3 * line);
                    const column: ColumnSample = gen.sampleColumn(place[0], place[1]);
                    defer last = column;
                    const beside: ColumnSample = last orelse continue;
                    const is_lake: bool = column.imprint.from_shore_m <= 0.0 and column.isWet();
                    const was_lake: bool = beside.imprint.from_shore_m <= 0.0 and beside.isWet();
                    if (is_lake == was_lake) {
                        continue;
                    }
                    const bed: ColumnSample = if (is_lake) column else beside;
                    const bank: ColumnSample = if (is_lake) beside else column;
                    try expectEqual(mark.water_z, bed.water_level_z);
                    if (bank.is_stream) {
                        // The two run into each other.
                        try expectEqual(mark.water_z, bank.water_level_z);
                        continue;
                    }
                    try expect(bank.surface_height >= mark.water_z);
                    shores += 1;
                    steep_shores += @intFromBool(bank.surface_height > bed.surface_height + 1);
                }
            }
        }
        try expect(shores > 100);
        try expect(20 * steep_shores < shores);
    }
}

test "the ground span holds all there is to see of a column" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    const gen: TerrainGenerator = .init(0x5A17_C0B12, &registry);
    // Woods, the sea, and the highest mountain within a kilometer of the trailhead.
    var peak_m: [2]i32 = .{ 0, 0 };
    var peak: i32 = 0;
    for (0..80 * 80) |which| {
        const x_m: i32 = -1300 + _i32(which % 80) * 25;
        const y_m: i32 = -700 + _i32(which / 80) * 25;
        const surface: i32 = gen.sampleColumn(inBlocksAt(x_m), inBlocksAt(y_m)).surface_height;
        if (surface > peak) {
            peak = surface;
            peak_m = .{ x_m, y_m };
        }
    }
    try expect(peak > inBlocks(40));
    for ([_][2]i32{ .{ -680, -152 }, .{ -200, 288 }, peak_m }) |place_m| {
        for ([_]u31{ 1, 4, 16, 32 }) |voxel_size| {
            var land: TestLand = try .init(&gen, inBlocksAt(place_m[0]), inBlocksAt(place_m[1]), 1, voxel_size);
            defer land.deinit();
            // Nothing is above the highest chunk.
            var above: voxel.Chunk = try .init(testing_allocator, .{
                .world_x = land.first[0],
                .world_y = land.first[1],
                .world_z = land.past[2],
                .voxel_size = voxel_size,
            });
            defer above.deinit(testing_allocator);
            const span: voxel.GroundSpan = try generateChunk(&gen, testing_allocator, &above);
            try expect(above.voxels.isUniform() and above.getBlock(0, 0, 0).isAir());
            try expect(span.low <= span.high and span.high < land.past[2] and span.low >= land.first[2]);
            // Under every column there is ground, down to where the lowest one ends, and beside it too.
            const step: i32 = voxel_size;
            for (0..34 * 34) |which| {
                const world_x: i32 = land.first[0] + (_i32(which % 34) - 1) * step;
                const world_y: i32 = land.first[1] + (_i32(which / 34) - 1) * step;
                // The levels leave out what is too narrow for them, so only the finest agrees with a single look.
                if (voxel_size == 1) {
                    const column: ColumnSample = gen.sampleColumn(world_x, world_y);
                    try expect(column.surface_height >= span.low);
                }
                const is_inside: bool = world_x >= land.first[0] and
                    world_y >= land.first[1] and
                    world_x < land.past[0] and
                    world_y < land.past[1];
                if (is_inside and voxel_size >= 4) {
                    try expect(land.typeAt(.{ world_x, world_y, land.first[2] }) != 0);
                }
            }
        }
    }
}

test {
    _ = caves;
}
