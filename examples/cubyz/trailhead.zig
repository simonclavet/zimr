//! Where a new trail starts, and what lies ready there (`examples/cubyz/trailhead.zig`): a dry spot in the thick of the
//! woods, with no more room than a body needs, and a spring and a fallen log where there is a place for them near by.
//! `ClientApp.launchSessionWithWorld` in `cubyz.zig` opens every fresh world with it.
//!
//! The generator (`terrain.zig`) tells the height of the ground and the plants of any place without a chunk being
//! there. So the spring lies where the ground is nearly level and nothing grows, and no tree is left hanging over it.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;
const pi = zm.pi;
const sqrt = zm.sqrt;
const Vec3 = zm.Vec3;
const flora = @import("flora.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;

/// How far the water of the spring reaches from its middle, and how far the pebbles around it, in meters.
const water_m: f32 = 2.65;
const rim_m: f32 = 3.4;
/// Beyond the pebbles the land is cut back this far at most, so that it rises a block with every block outward.
const bank_m: f32 = 4.0;
/// How deep the water is in the middle, in blocks. At its edge it is one block deep, and the bed falls about a block
/// with every two toward the middle.
const deepest: i32 = 4;
const bed_slope: f32 = 0.55;
const log_length_m: f32 = 4.0;

/// Where the spring and the log lie best, in meters from the start: before the hiker, who looks along y.
const best_spring_m = [2]i32{ -2, 9 };
const best_log_m = [2]i32{ 3, 6 };
/// How far from its best place each of them is looked for.
const search_m: i32 = 12;

/// The blocks that were changed, for the meshes to be built again.
pub const MadeReady = struct {
    spring: ?voxel.BlockBox = null,
    log: ?voxel.BlockBox = null,
};

fn inBlocks(comptime count: comptime_int) comptime_int {
    return count * voxel.blocks_per_m;
}

/// Whether nothing on the square meters from `low_m` to `high_m` is in the way of a body: no trunk stands there, and no
/// log, thicket or bush reaches in from outside.
fn isBare(
    generator: *const terrain.TerrainGenerator,
    low_m: [2]i32,
    high_m: [2]i32,
) bool {
    // A log lies from its foot toward higher x or y, all else reaches out to every side.
    const reach_back: i32 = @ceil(flora.widest_growth_m);
    const reach_ahead: i32 = @ceil(flora.longest_log_m);
    var x_m: i32 = low_m[0] - reach_ahead;
    while (x_m <= high_m[0] + reach_back) : (x_m += 1) {
        var y_m: i32 = low_m[1] - reach_ahead;
        while (y_m <= high_m[1] + reach_back) : (y_m += 1) {
            const plant: flora.Plant = generator.plantAt(x_m, y_m, true) orelse continue;
            const box: flora.Box = flora.boxInTheWay(plant);
            // Every plant stands in the middle of its square meter.
            const is_in_the_way: bool = _f32(x_m) + 0.5 + box.high[0] > _f32(low_m[0]) and
                _f32(y_m) + 0.5 + box.high[1] > _f32(low_m[1]) and
                _f32(x_m) + 0.5 + box.low[0] < _f32(high_m[0] + 1) and
                _f32(y_m) + 0.5 + box.low[1] < _f32(high_m[1] + 1);
            if (is_in_the_way) {
                return false;
            }
        }
    }
    return true;
}

/// What a plant has in a block of the world.
fn partIn(plant: flora.Plant, block: [3]i32) flora.Part {
    // In meters from the middle of the foot's lower side.
    const middle: Vec3 = .{
        _f32(block[0] - plant.foot[0]) * voxel.block_m,
        _f32(block[1] - plant.foot[1]) * voxel.block_m,
        (_f32(block[2] - plant.foot[2]) + 0.5) * voxel.block_m,
    };
    return flora.partAt(plant, middle, voxel.block_m);
}

/// Whether no branch hangs lower than two meters over the middle of a bare place: a tree beside it may stand lower.
fn hasHeadroom(generator: *const terrain.TerrainGenerator, place: [2]i32) bool {
    const ground_z: i32 = generator.sampleColumn(place[0], place[1]).surface_height;
    const reach_m: i32 = @ceil(flora.widest_crown_m + 1.0);
    const side: i32 = 2 * reach_m + 1;
    var which: i32 = 0;
    while (which < side * side) : (which += 1) {
        const x_m: i32 = @divFloor(place[0], voxel.blocks_per_m) - reach_m + @rem(which, side);
        const y_m: i32 = @divFloor(place[1], voxel.blocks_per_m) - reach_m + @divFloor(which, side);
        const plant: flora.Plant = generator.plantAt(x_m, y_m, false) orelse continue;
        for (0..5 * 5 * inBlocks(2)) |block| {
            const at: [3]i32 = .{
                place[0] + _i32(block % 5) - 2,
                place[1] + _i32((block / 5) % 5) - 2,
                ground_z + 1 + _i32(block / 25),
            };
            if (partIn(plant, at) != .nothing) {
                return false;
            }
        }
    }
    return true;
}

/// How many thickets and young spruces grow at most `reach_m` meters along x and y from a place.
fn undergrowthAround(
    generator: *const terrain.TerrainGenerator,
    middle_m: [2]i32,
    reach_m: i32,
) u32 {
    var count: u32 = 0;
    const side: i32 = 2 * reach_m + 1;
    var which: i32 = 0;
    while (which < side * side) : (which += 1) {
        const x_m: i32 = middle_m[0] - reach_m + @rem(which, side);
        const y_m: i32 = middle_m[1] - reach_m + @divFloor(which, side);
        const plant: flora.Plant = generator.plantAt(x_m, y_m, true) orelse continue;
        count += @intFromBool(plant.kind == .thicket or plant.kind == .young_spruce);
    }
    return count;
}

/// What a trail can start on: a spot in the thick of the woods, where a place for a fire has to be cleared first, one
/// where less grows under the trees, or open country.
const StartKind = enum {
    in_the_thick,
    under_trees,
    in_the_open,
};

/// The nearest such place to the middle of the world, as a column of blocks, or null where there is none for half a
/// kilometer.
fn findStartOf(generator: *const terrain.TerrainGenerator, kind: StartKind) ?[2]i32 {
    const step_m: i32 = 8;
    const most_rings: i32 = 64;
    var ring: i32 = 0;
    while (ring <= most_rings) : (ring += 1) {
        const side: i32 = 2 * ring + 1;
        var which: i32 = 0;
        while (which < side * side) : (which += 1) {
            const ring_x: i32 = @rem(which, side) - ring;
            const ring_y: i32 = @divFloor(which, side) - ring;
            if (@max(@abs(ring_x), @abs(ring_y)) != ring) {
                continue;
            }
            const x_m: i32 = ring_x * step_m;
            const y_m: i32 = ring_y * step_m;
            const start: [2]i32 = .{ x_m * voxel.blocks_per_m, y_m * voxel.blocks_per_m };
            const column: terrain.ColumnSample = generator.sampleColumn(start[0], start[1]);
            const above_sea: i32 = column.surface_height - generator.sea_level_z;
            const is_green: bool = column.biome.kind == .forest or column.biome.kind == .plains;
            if (!is_green or column.is_stream or above_sea < inBlocks(6)) {
                continue;
            }
            const woods: f32 = generator.woodsAt(&column, _f32(x_m), _f32(y_m));
            const is_right_country: bool = if (kind == .in_the_open) woods <= 0.05 else woods >= 0.95;
            // Two meters a side in the thick of the woods, else four.
            const room_m: i32 = if (kind == .in_the_thick) 1 else 2;
            const is_bare: bool = is_right_country and
                isBare(generator, .{ x_m - room_m, y_m - room_m }, .{ x_m + room_m - 1, y_m + room_m - 1 });
            if (!is_bare) {
                continue;
            }
            const least_undergrowth: u32 = switch (kind) {
                .in_the_thick => 32,
                .under_trees => 8,
                .in_the_open => 0,
            };
            const is_grown_in: bool = undergrowthAround(generator, .{ x_m, y_m }, 7) >= least_undergrowth;
            if (is_grown_in and hasHeadroom(generator, start)) {
                return start;
            }
        }
    }
    return null;
}

/// The column of blocks a new trail starts on.
pub fn findStart(generator: *const terrain.TerrainGenerator) [2]i32 {
    for ([_]StartKind{ .in_the_thick, .under_trees, .in_the_open }) |kind| {
        if (findStartOf(generator, kind)) |start| {
            return start;
        }
    }
    return .{ 0, 0 };
}

/// Which way a hiker at `start` looks first, as the yaw of the view: along the line on which the nearest trunk stands
/// farthest away. What the machete clears does not count.
pub fn findFirstLook(generator: *const terrain.TerrainGenerator, start: [2]i32) f32 {
    const look_count: usize = 24;
    const reach_m: i32 = 10;
    var free_m: [look_count]f32 = @splat(reach_m);
    const side: i32 = 2 * reach_m + 1;
    var which: i32 = 0;
    while (which < side * side) : (which += 1) {
        const x_m: i32 = @divFloor(start[0], voxel.blocks_per_m) - reach_m + @rem(which, side);
        const y_m: i32 = @divFloor(start[1], voxel.blocks_per_m) - reach_m + @divFloor(which, side);
        const plant: flora.Plant = generator.plantAt(x_m, y_m, true) orelse continue;
        if (!plant.kind.isTree() and plant.kind != .fallen_log) {
            continue;
        }
        const east_m: f32 = _f32(plant.foot[0] - start[0]) * voxel.block_m;
        const north_m: f32 = _f32(plant.foot[1] - start[1]) * voxel.block_m;
        for (&free_m, 0..) |*free, look| {
            const yaw: f32 = _f32(look) * 2.0 * pi / look_count;
            const ahead_m: f32 = east_m * @sin(yaw) + north_m * @cos(yaw);
            const aside_m: f32 = @abs(east_m * @cos(yaw) - north_m * @sin(yaw));
            if (ahead_m > 0.0 and aside_m < 1.2) {
                free.* = @min(free.*, ahead_m);
            }
        }
    }
    var best: usize = 0;
    for (free_m, 0..) |free, look| {
        if (free > free_m[best]) {
            best = look;
        }
    }
    return _f32(best) * 2.0 * pi / look_count;
}

/// How far apart two columns of blocks are, in meters.
fn metersBetween(a: [2]i32, b: [2]i32) f32 {
    const x: i32 = a[0] - b[0];
    const y: i32 = a[1] - b[1];
    return sqrt(_f32(x * x + y * y)) * voxel.block_m;
}

const Spring = struct {
    middle: [2]i32,
    /// The highest layer of its water: that of the lowest ground around it, so the water stands nowhere above the land.
    level: i32,

    /// The highest layer that is left of the land beyond the pebbles, `away_m` from the middle.
    fn bankAt(self: Spring, away_m: f32) i32 {
        const blocks_out: i32 = @ceil((away_m - rim_m) * voxel.blocks_per_m);
        return self.level + blocks_out;
    }

    /// Whether a plant is in the way, or would lose the ground under its foot.
    fn harmsPlant(self: Spring, generator: *const terrain.TerrainGenerator) bool {
        const x_m: i32 = @divFloor(self.middle[0], voxel.blocks_per_m);
        const y_m: i32 = @divFloor(self.middle[1], voxel.blocks_per_m);
        const reach_m: i32 = @ceil(rim_m + bank_m);
        var y: i32 = -reach_m;
        while (y <= reach_m) : (y += 1) {
            var x: i32 = -reach_m;
            while (x <= reach_m) : (x += 1) {
                const plant: flora.Plant = generator.plantAt(x_m + x, y_m + y, true) orelse continue;
                const away_m: f32 = metersBetween(plant.foot[0..2].*, self.middle);
                // As far as a log lies from its foot, or a bush spreads.
                const room_m: f32 = switch (plant.kind) {
                    .fallen_log => flora.longest_log_m,
                    .bush, .thicket, .young_spruce => flora.widest_growth_m,
                    .spruce, .birch, .oak => 1.0,
                };
                if (away_m < rim_m + room_m or plant.foot[2] - 1 > self.bankAt(away_m)) {
                    return true;
                }
            }
        }
        return false;
    }

    /// The spring that would lie around `middle`, or null where the ground around it rises more than `most_rise`
    /// blocks, where there is water already or where something grows.
    fn around(
        generator: *const terrain.TerrainGenerator,
        middle: [2]i32,
        most_rise: i32,
    ) ?Spring {
        const first: terrain.ColumnSample = generator.sampleColumn(middle[0], middle[1]);
        var lowest: i32 = first.surface_height;
        var highest: i32 = first.surface_height;
        const reach: i32 = @ceil(rim_m * voxel.blocks_per_m);
        var y: i32 = -reach;
        while (y <= reach) : (y += 1) {
            var x: i32 = -reach;
            while (x <= reach) : (x += 1) {
                const place: [2]i32 = .{ middle[0] + x, middle[1] + y };
                const away_m: f32 = metersBetween(place, middle);
                if (away_m < water_m or away_m >= rim_m) {
                    continue;
                }
                const column: terrain.ColumnSample = generator.sampleColumn(place[0], place[1]);
                if (column.is_stream or column.surface_height <= column.water_level_z) {
                    return null;
                }
                lowest = @min(lowest, column.surface_height);
                highest = @max(highest, column.surface_height);
                if (highest - lowest > most_rise) {
                    return null;
                }
            }
        }
        const spring: Spring = .{ .middle = middle, .level = lowest };
        return if (spring.harmsPlant(generator)) null else spring;
    }

    /// Digs it: a round bed, sand in the middle and pebbles around it, water in it, and a bank to walk out on.
    fn dig(
        self: Spring,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
    ) !voxel.BlockBox {
        const built_ins: *const voxel.BuiltInBlocks = &world.block_registry.built_ins;
        const reach: i32 = @ceil((rim_m + bank_m) * voxel.blocks_per_m);
        var highest: i32 = self.level;
        var y: i32 = -reach;
        while (y <= reach) : (y += 1) {
            var x: i32 = -reach;
            while (x <= reach) : (x += 1) {
                const world_x: i32 = self.middle[0] + x;
                const world_y: i32 = self.middle[1] + y;
                const away_m: f32 = metersBetween(.{ world_x, world_y }, self.middle);
                if (away_m >= rim_m + bank_m) {
                    continue;
                }
                const natural: terrain.ColumnSample = world.terrain_generator.sampleColumn(world_x, world_y);
                const is_water: bool = away_m < water_m;

                // The highest block of the ground from now on, and what it is.
                var top_z: i32 = self.level;
                var top_type: u16 = built_ins.river_pebbles;
                if (is_water) {
                    const from_edge: f32 = (water_m - away_m) * voxel.blocks_per_m;
                    const deeper: i32 = @floor(from_edge * bed_slope);
                    top_z = self.level - @min(1 + deeper, deepest);
                    top_type = if (away_m < 0.5 * water_m) built_ins.sand else built_ins.river_pebbles;
                } else if (away_m >= rim_m) {
                    top_z = self.bankAt(away_m);
                    top_type = natural.biome.top_block_type;
                    if (natural.surface_height <= top_z) {
                        continue;
                    }
                }
                // Up from the ground below, should that lie deeper than the bed.
                var world_z: i32 = @min(natural.surface_height + 1, top_z);
                while (world_z <= @max(natural.surface_height, self.level)) : (world_z += 1) {
                    const block_type: u16 = if (world_z <= top_z)
                        top_type
                    else if (is_water and world_z <= self.level)
                        built_ins.water
                    else
                        voxel.Block.air.typ;
                    try world.setBlock(virtual_fs, world_x, world_y, world_z, .fromType(block_type));
                }
                highest = @max(highest, natural.surface_height);
            }
        }
        return .{
            .low = .{ self.middle[0] - reach, self.middle[1] - reach, self.level - 1 - deepest },
            .high = .{ self.middle[0] + reach, self.middle[1] + reach, highest },
        };
    }
};

/// The highest block of the ground on a column once `maybe_spring` is dug, or null where it is wet.
fn dryGroundAt(
    generator: *const terrain.TerrainGenerator,
    maybe_spring: ?Spring,
    place: [2]i32,
) ?i32 {
    const natural: terrain.ColumnSample = generator.sampleColumn(place[0], place[1]);
    if (natural.is_stream or natural.surface_height <= natural.water_level_z) {
        return null;
    }
    const spring: Spring = maybe_spring orelse return natural.surface_height;
    const away_m: f32 = metersBetween(place, spring.middle);
    if (away_m < rim_m) {
        return null;
    }
    const is_on_bank: bool = away_m < rim_m + bank_m;
    return if (is_on_bank) @min(natural.surface_height, spring.bankAt(away_m)) else natural.surface_height;
}

const Log = struct {
    plant: flora.Plant,

    /// The blocks it may have a part in.
    fn boxAround(self: Log) voxel.BlockBox {
        const around: flora.Box = flora.boxOf(self.plant, voxel.block_m);
        const low_m: [3]f32 = around.low;
        const high_m: [3]f32 = around.high;
        var box: voxel.BlockBox = undefined;
        for (self.plant.foot, low_m, high_m, &box.low, &box.high) |foot, from_m, to_m, *low, *high| {
            const down: i32 = @floor(from_m * voxel.blocks_per_m);
            const up: i32 = @ceil(to_m * voxel.blocks_per_m);
            low.* = foot + down;
            high.* = foot + up;
        }
        return box;
    }

    fn isWoodAt(self: Log, world_x: i32, world_y: i32, world_z: i32) bool {
        return partIn(self.plant, .{ world_x, world_y, world_z }) == .wood;
    }

    /// The log that would lie along x with its foot on this column, or null where it would hang more than a block over
    /// the ground or lie deeper than a block in it, where the ground is wet or where something grows.
    fn on(
        generator: *const terrain.TerrainGenerator,
        maybe_spring: ?Spring,
        foot: [2]i32,
    ) ?Log {
        const x_m: i32 = @divFloor(foot[0], voxel.blocks_per_m);
        const y_m: i32 = @divFloor(foot[1], voxel.blocks_per_m);
        const length_m: i32 = @ceil(log_length_m);
        if (!isBare(generator, .{ x_m - 2, y_m - 2 }, .{ x_m + length_m + 1, y_m + 2 })) {
            return null;
        }
        const to_far_end: i32 = @floor((log_length_m - 1.0) * voxel.blocks_per_m);
        const near: i32 = dryGroundAt(generator, maybe_spring, foot) orelse return null;
        const far: i32 = dryGroundAt(generator, maybe_spring, .{ foot[0] + to_far_end, foot[1] }) orelse return null;
        const log: Log = .{ .plant = .{
            .kind = .fallen_log,
            .foot = .{ foot[0], foot[1], near + 1 },
            .length_m = log_length_m,
            .form = 0.5,
            .lies_along_x = true,
            .rise_m = _f32(far - near) * voxel.block_m,
        } };
        const box: voxel.BlockBox = log.boxAround();
        var world_x: i32 = box.low[0];
        while (world_x <= box.high[0]) : (world_x += 1) {
            var world_y: i32 = box.low[1];
            while (world_y <= box.high[1]) : (world_y += 1) {
                var lowest: i32 = box.low[2];
                while (lowest <= box.high[2] and !log.isWoodAt(world_x, world_y, lowest)) {
                    lowest += 1;
                }
                if (lowest > box.high[2]) {
                    continue;
                }
                const ground_z: i32 = dryGroundAt(generator, maybe_spring, .{ world_x, world_y }) orelse return null;
                if (ground_z < lowest - 2 or ground_z > lowest) {
                    return null;
                }
            }
        }
        return log;
    }

    /// Lays it down on the ground.
    fn lay(
        self: Log,
        world: *world_sim.ServerWorld,
        virtual_fs: *const world_sim.VirtualFs,
        maybe_spring: ?Spring,
    ) !voxel.BlockBox {
        const palette: [terrain.terrain_palette_len]voxel.Block = world.terrain_generator.palette();
        const wood: voxel.Block = palette[@backingInt(terrain.TerrainSlot.spruce_log_along_x)];
        const box: voxel.BlockBox = self.boxAround();
        var world_x: i32 = box.low[0];
        while (world_x <= box.high[0]) : (world_x += 1) {
            var world_y: i32 = box.low[1];
            while (world_y <= box.high[1]) : (world_y += 1) {
                const place: [2]i32 = .{ world_x, world_y };
                const ground_z: i32 = dryGroundAt(&world.terrain_generator, maybe_spring, place) orelse continue;
                var world_z: i32 = @max(box.low[2], ground_z + 1);
                while (world_z <= box.high[2]) : (world_z += 1) {
                    if (self.isWoodAt(world_x, world_y, world_z)) {
                        try world.setBlock(virtual_fs, world_x, world_y, world_z, wood);
                    }
                }
            }
        }
        return box;
    }
};

/// The places around `best`, a column of blocks, in steps of a meter: that one first, then ring by ring.
const Search = struct {
    best: [2]i32,
    ring: i32 = 0,
    next_in_ring: i32 = 0,

    fn next(self: *Search) ?[2]i32 {
        while (self.ring <= search_m) {
            const side: i32 = 2 * self.ring + 1;
            while (self.next_in_ring < side * side) {
                const x: i32 = @rem(self.next_in_ring, side) - self.ring;
                const y: i32 = @divFloor(self.next_in_ring, side) - self.ring;
                self.next_in_ring += 1;
                if (@max(@abs(x), @abs(y)) == self.ring) {
                    return .{ self.best[0] + x * voxel.blocks_per_m, self.best[1] + y * voxel.blocks_per_m };
                }
            }
            self.ring += 1;
            self.next_in_ring = 0;
        }
        return null;
    }
};

/// Digs a spring and lays a fallen log near `start`, each on the first place that has room for it. Called for a world
/// that nobody has been in yet; the blocks it changes are saved like those a player changes.
pub fn makeReady(
    world: *world_sim.ServerWorld,
    virtual_fs: *const world_sim.VirtualFs,
    start: [2]i32,
) !MadeReady {
    const generator: *const terrain.TerrainGenerator = &world.terrain_generator;
    var made: MadeReady = .{};
    // Room to stand between the water and the start.
    const from_start_m: f32 = rim_m + 2.0;
    const maybe_spring: ?Spring = search: {
        for ([_]i32{ inBlocks(1), inBlocks(2) }) |most_rise| {
            var search: Search = .{ .best = .{
                start[0] + best_spring_m[0] * voxel.blocks_per_m,
                start[1] + best_spring_m[1] * voxel.blocks_per_m,
            } };
            while (search.next()) |middle| {
                if (metersBetween(middle, start) < from_start_m) {
                    continue;
                }
                if (Spring.around(generator, middle, most_rise)) |spring| {
                    break :search spring;
                }
            }
        }
        break :search null;
    };
    if (maybe_spring) |spring| {
        made.spring = try spring.dig(world, virtual_fs);
    }

    var search: Search = .{ .best = .{
        start[0] + best_log_m[0] * voxel.blocks_per_m,
        start[1] + best_log_m[1] * voxel.blocks_per_m,
    } };
    const half_log: i32 = @round(log_length_m * 0.5 * voxel.blocks_per_m);
    while (search.next()) |foot| {
        const middle: [2]i32 = .{ foot[0] + half_log, foot[1] };
        const is_beside_spring: bool = if (maybe_spring) |spring|
            metersBetween(middle, spring.middle) >= rim_m + log_length_m * 0.5 + 0.5
        else
            true;
        const is_beside_start: bool = metersBetween(middle, start) >= log_length_m * 0.5 + 1.5;
        if (!is_beside_spring or !is_beside_start) {
            continue;
        }
        if (Log.on(generator, maybe_spring, foot)) |log| {
            made.log = try log.lay(world, virtual_fs, maybe_spring);
            break;
        }
    }
    return made;
}

// ============================================================================
// Unit Tests
// ============================================================================

/// A world of its own for a test.
const TestWorld = struct {
    world: world_sim.ServerWorld,
    vfs: world_sim.VirtualFs,

    fn blockAt(self: *TestWorld, world_x: i32, world_y: i32, world_z: i32) !voxel.Block {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ world_x, world_y, world_z }, .lod_1);
        _ = try self.world.getOrGenerateChunk(&self.vfs, chunk_pos);
        return self.world.getLoadedBlock(world_x, world_y, world_z).?;
    }

    /// The highest block of the column, from `high_z` down, that one can stand on.
    fn topOf(self: *TestWorld, world_x: i32, world_y: i32, high_z: i32) !i32 {
        var world_z: i32 = high_z;
        while (true) : (world_z -= 1) {
            const block: voxel.Block = try self.blockAt(world_x, world_y, world_z);
            if (!block.isAir() and block.typ != self.world.block_registry.built_ins.water) {
                return world_z;
            }
        }
    }
};

test "a trail starts in the thick of the woods, on dry land with just the room to stand" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var grown_in: u32 = 0;
    var in_the_thick: u32 = 0;
    const seed_count: u32 = 24;
    for (0..seed_count) |which| {
        const seed: u64 = if (which == 0) 0x5A17_C0B12 else 0x51AB + which * 7919;
        const generator: terrain.TerrainGenerator = .init(seed, &block_reg);
        const start: [2]i32 = findStart(&generator);
        const column: terrain.ColumnSample = generator.sampleColumn(start[0], start[1]);
        try expect(!column.is_stream and column.surface_height >= generator.sea_level_z + inBlocks(6));

        // Every block that stands within three quarters of a meter of the start, up to a hiker's height, is air; and of
        // the ground at three to eight meters around it, so much is overgrown.
        var land: TestWorld = undefined;
        var item_reg: items.ItemRegistry = .init(testing_allocator);
        defer item_reg.deinit();
        land.world = world_sim.ServerWorld.init(testing_allocator, seed, &block_reg, &item_reg);
        land.vfs = world_sim.VirtualFs.initMemory(testing_allocator);
        defer land.vfs.deinit();
        defer land.world.deinit();
        var columns_around: u32 = 0;
        var overgrown: u32 = 0;
        const reach: i32 = inBlocks(8);
        var y: i32 = -reach;
        while (y <= reach) : (y += 1) {
            var x: i32 = -reach;
            while (x <= reach) : (x += 1) {
                const place: [2]i32 = .{ start[0] + x, start[1] + y };
                const away_m: f32 = metersBetween(place, start);
                const is_beside: bool = away_m < 0.75;
                if (!is_beside and (away_m < 3.0 or away_m > 8.0)) {
                    continue;
                }
                const ground_z: i32 = generator.sampleColumn(place[0], place[1]).surface_height;
                var is_overgrown: bool = false;
                for (1..6) |up| {
                    is_overgrown = is_overgrown or !(try land.blockAt(place[0], place[1], ground_z + _i32(up))).isAir();
                }
                try expect(!is_beside or !is_overgrown);
                columns_around += @intFromBool(!is_beside);
                overgrown += @intFromBool(!is_beside and is_overgrown);
            }
        }
        grown_in += @intFromBool(overgrown * 6 > columns_around);
        in_the_thick += @intFromBool(overgrown * 10 > columns_around * 3);
    }
    // Hardly any seed has no woods near the middle of its world, and most have such as nobody gets through.
    try expect(grown_in >= seed_count - 2 and in_the_thick >= seed_count / 2);
}

test "the first look goes past the trunks" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    const built_ins: *const voxel.BuiltInBlocks = &block_reg.built_ins;
    const seed_count: u32 = 12;
    var is_open: u32 = 0;
    for (0..seed_count) |which| {
        const seed: u64 = if (which == 0) 0x5A17_C0B12 else 0x51AB + which * 7919;
        const generator: terrain.TerrainGenerator = .init(seed, &block_reg);
        const start: [2]i32 = findStart(&generator);
        var land: TestWorld = undefined;
        var item_reg: items.ItemRegistry = .init(testing_allocator);
        defer item_reg.deinit();
        land.world = world_sim.ServerWorld.init(testing_allocator, seed, &block_reg, &item_reg);
        land.vfs = world_sim.VirtualFs.initMemory(testing_allocator);
        defer land.vfs.deinit();
        defer land.world.deinit();

        // Straight ahead at the height of the chest, a tenth of a meter at a time, to the first wood that stands there.
        const yaw: f32 = findFirstLook(&generator, start);
        const most_m: f32 = 8.0;
        var ahead_m: f32 = 0.0;
        while (ahead_m < most_m) : (ahead_m += 0.1) {
            const ahead: f32 = ahead_m * voxel.blocks_per_m;
            const place: [2]i32 = .{
                start[0] + zm.floori(i32, 0.5 + ahead * @sin(yaw)),
                start[1] + zm.floori(i32, 0.5 + ahead * @cos(yaw)),
            };
            const ground_z: i32 = generator.sampleColumn(place[0], place[1]).surface_height;
            const block: voxel.Block = try land.blockAt(place[0], place[1], ground_z + inBlocks(1));
            const is_wood: bool = block.typ == built_ins.oak_log or
                block.typ == built_ins.spruce_log or
                block.typ == built_ins.birch_log;
            if (is_wood) {
                break;
            }
        }
        is_open += @intFromBool(ahead_m >= 5.0);
    }
    try expect(is_open >= seed_count - 1);
}

test "the spring holds its water, one can walk out of it all around, and the log lies on the ground" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    const built_ins: *const voxel.BuiltInBlocks = &block_reg.built_ins;
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var springs: usize = 0;
    var logs: usize = 0;
    const world_count: usize = 16;
    for (0..world_count) |which| {
        const seed: u64 = if (which == 0) 0x5A17_C0B12 else 0x51AB + which * 7919;
        var land: TestWorld = .{
            .world = world_sim.ServerWorld.init(testing_allocator, seed, &block_reg, &item_reg),
            .vfs = world_sim.VirtualFs.initMemory(testing_allocator),
        };
        defer land.vfs.deinit();
        defer land.world.deinit();
        // In the thick of the woods there is seldom a place for them.
        const start: [2]i32 = findStartOf(&land.world.terrain_generator, .in_the_open) orelse continue;
        const made: MadeReady = try makeReady(&land.world, &land.vfs, start);

        if (made.spring) |box| {
            springs += 1;
            const middle: [2]i32 = .{
                @divExact(box.low[0] + box.high[0], 2),
                @divExact(box.low[1] + box.high[1], 2),
            };
            var water: usize = 0;
            var world_x: i32 = box.low[0] + 1;
            while (world_x < box.high[0]) : (world_x += 1) {
                var world_y: i32 = box.low[1] + 1;
                while (world_y < box.high[1]) : (world_y += 1) {
                    // A stream may run by, just outside.
                    if (metersBetween(.{ world_x, world_y }, middle) >= rim_m) {
                        continue;
                    }
                    var maybe_level: ?i32 = null;
                    var world_z: i32 = box.low[2] + 1;
                    while (world_z <= box.high[2]) : (world_z += 1) {
                        if ((try land.blockAt(world_x, world_y, world_z)).typ != built_ins.water) {
                            continue;
                        }
                        water += 1;
                        maybe_level = world_z;
                        const below_and_beside = [_][3]i32{
                            .{ 0, 0, -1 }, .{ 1, 0, 0 }, .{ -1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, -1, 0 },
                        };
                        for (below_and_beside) |step| {
                            const beside: voxel.Block = try land.blockAt(
                                world_x + step[0],
                                world_y + step[1],
                                world_z + step[2],
                            );
                            try expect(!beside.isAir());
                        }
                    }
                    // Two meters over the water there may be branches.
                    const high_z: i32 = (maybe_level orelse continue) + 4;
                    const top: i32 = try land.topOf(world_x, world_y, high_z);
                    for ([_][2]i32{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } }) |step| {
                        const next: i32 = try land.topOf(world_x + step[0], world_y + step[1], high_z);
                        try expect(@abs(next - top) <= 1);
                    }
                }
            }
            // 199 columns of water, of which 118 are two blocks deep or more, 58 three and 20 four.
            try expect(water >= 385 and water <= 405);
        }
        if (made.log) |box| {
            logs += 1;
            var wood: usize = 0;
            var world_x: i32 = box.low[0];
            while (world_x <= box.high[0]) : (world_x += 1) {
                var world_y: i32 = box.low[1];
                while (world_y <= box.high[1]) : (world_y += 1) {
                    var world_z: i32 = box.low[2];
                    while (world_z <= box.high[2]) : (world_z += 1) {
                        if ((try land.blockAt(world_x, world_y, world_z)).typ != built_ins.spruce_log) {
                            continue;
                        }
                        wood += 1;
                        // Nowhere more than a block over the ground.
                        const below: voxel.Block = try land.blockAt(world_x, world_y, world_z - 1);
                        const lower: voxel.Block = try land.blockAt(world_x, world_y, world_z - 2);
                        try expect(!below.isAir() or built_ins.isGround(lower.typ));
                    }
                }
            }
            // Twelve blocks long, and seven to nine in every slice of it.
            try expect(wood >= 60 and wood <= 12 * 9);
        }
    }
    // Hardly any start in the open has no room for them.
    try expect(springs >= world_count - 2 and logs >= world_count - 2);
}
