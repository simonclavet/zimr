//! Where a new trail starts (`examples/cubyz/trailhead.zig`): in a clearing on the shore of a lake, with the woods
//! behind and a mountain across the water.
//!
//! All of that is one landmark of the land (`landmarks.zig`), so there is only a place to find and nothing to build.
//! The generator (`terrain.zig`) tells the height of the ground and the plants of any place without a chunk being
//! there: the place is known before any land is made, and it is the same for everybody who opens the same world.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const _i32 = zm._i32;
const atan2Rad = zm.atan2Rad;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const dot = zm.dot;
const inf = zm.inf;
const splat2 = zm.splat2;
const flora = @import("flora.zig");
const landmarks = @import("landmarks.zig");
const terrain = @import("terrain.zig");
const voxel = @import("voxel.zig");

const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;

pub const Start = struct {
    /// The block one's feet are in: the first one over the ground, or over the water should there be any.
    feet: [3]i32,
    /// Which way one looks first, as the yaw of the view: 0 is along y, and a quarter turn is along x.
    look_yaw: f32 = 0.0,
};

/// How far from the middle of the world a landmark is looked for, in cells of `landmarks.zig`.
const most_rings: i32 = 6;
/// Where it is neither colder nor warmer than this, every kind of tree grows.
const coldest: f32 = 0.38;
const warmest: f32 = 0.62;
/// How much room there is around the start, in meters to each side.
const room_m: f32 = 1.5;

/// The column of blocks at a place in meters.
fn blockAt(place: Vec2) [2]i32 {
    return .{ @floor(place[0] * voxel.blocks_per_m), @floor(place[1] * voxel.blocks_per_m) };
}

/// The middle of a column of blocks, in meters.
fn middleOf(column: [2]i32) Vec2 {
    return .{ (_f32(column[0]) + 0.5) * voxel.block_m, (_f32(column[1]) + 0.5) * voxel.block_m };
}

/// The nearest landmark to the middle of the world that has all there is to see: a lake, a mountain and a clearing, in
/// a mild country.
fn nearestPlace(generator: *const terrain.TerrainGenerator) ?landmarks.Landmark {
    var ring: i32 = 0;
    while (ring <= most_rings) : (ring += 1) {
        var nearest: ?landmarks.Landmark = null;
        var nearest_m: f32 = inf(f32);
        // The cells around the corner at (0, 0): four in ring 0, twelve in ring 1.
        const side: i32 = 2 * ring + 2;
        for (0..@intCast(side * side)) |which| {
            const cell_x: i32 = @divFloor(_i32(which), side) - ring - 1;
            const cell_y: i32 = @rem(_i32(which), side) - ring - 1;
            const is_in_ring: bool = cell_x == -ring - 1 or cell_x == ring or cell_y == -ring - 1 or cell_y == ring;
            if (!is_in_ring) {
                continue;
            }
            const landmark: landmarks.Landmark = generator.landmarkIn(cell_x, cell_y) orelse continue;
            const place: [2]i32 = blockAt(landmark.clearing);
            const temperature: f32 = generator.sampleClimate(place[0], place[1]).temperature;
            const is_mild: bool = temperature >= coldest and temperature <= warmest;
            const away_m: f32 = zm.distance(landmark.clearing, .{ 0.0, 0.0 });
            if (landmark.hasLake() and landmark.hasMountain() and is_mild and away_m < nearest_m) {
                nearest = landmark;
                nearest_m = away_m;
            }
        }
        if (nearest) |landmark| {
            return landmark;
        }
    }
    return null;
}

/// Whether a plant, its crown too, reaches within `room_m` of somebody who stands on a column.
fn isInTheWay(plant: flora.Plant, place: [2]i32) bool {
    const box: flora.Box = flora.boxOf(plant, voxel.block_m);
    const from_foot: Vec2 = middleOf(place) - middleOf(plant.foot[0..2].*);
    return from_foot[0] > box.low[0] - room_m and
        from_foot[0] < box.high[0] + room_m and
        from_foot[1] > box.low[1] - room_m and
        from_foot[1] < box.high[1] + room_m;
}

/// Whether nothing is in the way of somebody who stands on a column: it is dry, and neither `log` nor any other plant
/// reaches within `room_m`.
fn isRoomy(
    generator: *const terrain.TerrainGenerator,
    place: [2]i32,
    log: ?flora.Plant,
) bool {
    const is_on_log: bool = if (log) |plant| isInTheWay(plant, place) else false;
    if (is_on_log or generator.sampleColumn(place[0], place[1]).isWet()) {
        return false;
    }
    const reach: i32 = @ceil(room_m + @max(flora.widest_crown_m, flora.longest_log_m));
    const side: i32 = 2 * reach + 1;
    return for (0..@intCast(side * side)) |which| {
        const x_m: i32 = @divFloor(place[0], voxel.blocks_per_m) - reach + @divFloor(_i32(which), side);
        const y_m: i32 = @divFloor(place[1], voxel.blocks_per_m) - reach + @rem(_i32(which), side);
        const plant: flora.Plant = generator.plantAt(x_m, y_m, true) orelse continue;
        if (isInTheWay(plant, place)) {
            break false;
        }
    } else true;
}

/// The first roomy column around `middle`, meter by meter outward, or null where there is none within `farthest_m`.
fn standNear(
    generator: *const terrain.TerrainGenerator,
    middle: [2]i32,
    log: ?flora.Plant,
    farthest_m: i32,
) ?[2]i32 {
    var ring: i32 = 0;
    while (ring <= farthest_m) : (ring += 1) {
        const side: i32 = 2 * ring + 1;
        for (0..@intCast(side * side)) |which| {
            const x_m: i32 = @divFloor(_i32(which), side) - ring;
            const y_m: i32 = @rem(_i32(which), side) - ring;
            const place: [2]i32 = .{
                middle[0] + x_m * voxel.blocks_per_m,
                middle[1] + y_m * voxel.blocks_per_m,
            };
            if (@max(@abs(x_m), @abs(y_m)) == ring and isRoomy(generator, place, log)) {
                return place;
            }
        }
    }
    return null;
}

/// The block over the ground, or over the water, on a column.
fn feetOn(generator: *const terrain.TerrainGenerator, column: [2]i32) [3]i32 {
    const ground: terrain.ColumnSample = generator.sampleColumn(column[0], column[1]);
    return .{ column[0], column[1], @max(ground.surface_height, ground.water_level_z) + 1 };
}

/// Where a new trail starts, and which way the hiker looks: over the lake to the mountain.
pub fn findStart(generator: *const terrain.TerrainGenerator) Start {
    const landmark: landmarks.Landmark = nearestPlace(generator) orelse {
        // No landmark for miles, which hardly ever happens: any dry place then.
        return .{ .feet = feetOn(generator, standNear(generator, .{ 0, 0 }, null, 200) orelse .{ 0, 0 }) };
    };
    const middle: [2]i32 = blockAt(landmark.clearing);
    const column: [2]i32 = standNear(generator, middle, generator.logInClearing(&landmark), 8) orelse middle;
    const to_peak: Vec2 = landmark.peak - middleOf(column);
    return .{ .feet = feetOn(generator, column), .look_yaw = atan2Rad(to_peak[0], to_peak[1]) };
}

/// Scripted Stage 0 forest start: spawns back in the timber behind the trailhead clearing so trees hide the
/// mountain until the hiker walks through the woods into the clearing.
pub const ForestOpening = struct {
    spawn: Start,
    clearing_xy: [2]f64,
    clearing_z: f32,
    clearing_radius_m: f32,
    peak_xy: [2]f64,
    peak_z: f32,
};

/// A far mountain landmark chosen as a long-horizon expedition destination (`GoalAnchor`).
pub const DistantPeak = struct {
    pos_xy: [2]f64,
    summit_z: f32,
    distance_m: f32,
};

/// Count nearby trees around a meter coordinate so Stage 0 picks a genuinely wooded opening behind the clearing.
fn countTreesAround(
    generator: *const terrain.TerrainGenerator,
    center: Vec2,
    radius_m: i32,
) u32 {
    const base_x: i32 = @floor(center[0]);
    const base_y: i32 = @floor(center[1]);
    var count: u32 = 0;
    var dy: i32 = -radius_m;
    while (dy <= radius_m) : (dy += 1) {
        var dx: i32 = -radius_m;
        while (dx <= radius_m) : (dx += 1) {
            if (dx * dx + dy * dy > radius_m * radius_m) {
                continue;
            }
            if (generator.plantAt(base_x + dx, base_y + dy, false) != null) {
                count += 1;
            }
        }
    }
    return count;
}

/// Find a dry wooded pocket 36..64 m behind the trailhead clearing (opposite the lake and peak) facing straight
/// toward the clearing. Falls back to `findStart` if no landmark exists nearby.
pub fn findForestOpening(generator: *const terrain.TerrainGenerator) ForestOpening {
    const landmark: landmarks.Landmark = nearestPlace(generator) orelse {
        const fallback_start: Start = findStart(generator);
        const fallback_xy: Vec2 = middleOf(fallback_start.feet[0..2].*);
        const fallback_z: f32 = _f32(fallback_start.feet[2]) * voxel.block_m;
        return .{
            .spawn = fallback_start,
            .clearing_xy = .{ @floatCast(fallback_xy[0]), @floatCast(fallback_xy[1]) },
            .clearing_z = fallback_z,
            .clearing_radius_m = 16.0,
            .peak_xy = .{ @floatCast(fallback_xy[0]), @floatCast(fallback_xy[1] - 200.0) },
            .peak_z = fallback_z + 100.0,
        };
    };

    const clearing_mid_block: [2]i32 = blockAt(landmark.clearing);
    const clearing_col: [2]i32 = standNear(
        generator,
        clearing_mid_block,
        generator.logInClearing(&landmark),
        8,
    ) orelse clearing_mid_block;
    const clearing_feet: [3]i32 = feetOn(generator, clearing_col);
    const clearing_pos: Vec2 = middleOf(clearing_col);
    const clearing_z: f32 = _f32(clearing_feet[2]) * voxel.block_m;

    const peak_col: [2]i32 = blockAt(landmark.peak);
    const peak_ground: terrain.ColumnSample = generator.sampleColumn(peak_col[0], peak_col[1]);
    const peak_z: f32 = _f32(peak_ground.surface_height + 1) * voxel.block_m;

    // Step behind the clearing away from the lake and mountain so the forest initially frames the walk.
    const back_dir: Vec2 = .{ -landmark.toward_peak[0], -landmark.toward_peak[1] };
    const base_angle: f32 = atan2Rad(back_dir[0], back_dir[1]);
    const distances_m = [_]f32{ 44.0, 52.0, 38.0, 60.0, 32.0 };
    const angle_offsets_rad = [_]f32{ 0.0, 0.35, -0.35, 0.70, -0.70, 1.15, -1.15, 1.65, -1.65 };

    var best_col: ?[2]i32 = null;
    var best_trees: u32 = 0;
    const min_dist_m: f32 = @max(landmark.clearing_radius_m + 10.0, 28.0);
    for (distances_m) |dist_m| {
        for (angle_offsets_rad) |ang_off| {
            const ang: f32 = base_angle + ang_off;
            const dir: Vec2 = .{ sinRad(ang), cosRad(ang) };
            const candidate_pos: Vec2 = clearing_pos + dir * splat2(dist_m);
            const candidate_block: [2]i32 = blockAt(candidate_pos);
            const found_col: [2]i32 = standNear(generator, candidate_block, null, 7) orelse continue;
            const found_pos: Vec2 = middleOf(found_col);
            const dist_from_clearing: f32 = zm.distance(found_pos, clearing_pos);
            if (dist_from_clearing < min_dist_m or dist_from_clearing > 72.0) {
                continue;
            }
            const sample: terrain.ColumnSample = generator.sampleColumn(found_col[0], found_col[1]);
            if (sample.isWet() or sample.is_stream) {
                continue;
            }
            const mid_trees: u32 = countTreesAround(generator, (found_pos + clearing_pos) * splat2(0.5), 14);
            const local_trees: u32 = countTreesAround(generator, found_pos, 12);
            const score: u32 = mid_trees + local_trees;
            if (best_col == null or score > best_trees) {
                best_col = found_col;
                best_trees = score;
                if (score >= 8) {
                    break;
                }
            }
        }
        if (best_col != null and best_trees >= 8) {
            break;
        }
    }

    // Fallback under dense unbroken canopy: pick any dry trunk-free column 36..58 m behind the clearing.
    if (best_col == null) {
        for (distances_m) |dist_m| {
            for (angle_offsets_rad) |ang_off| {
                const ang: f32 = base_angle + ang_off;
                const dir: Vec2 = .{ sinRad(ang), cosRad(ang) };
                const candidate_pos: Vec2 = clearing_pos + dir * splat2(dist_m);
                const col: [2]i32 = blockAt(candidate_pos);
                const sample: terrain.ColumnSample = generator.sampleColumn(col[0], col[1]);
                if (sample.isWet() or sample.is_stream) {
                    continue;
                }
                const col_m_x: i32 = @divFloor(col[0], voxel.blocks_per_m);
                const col_m_y: i32 = @divFloor(col[1], voxel.blocks_per_m);
                if (generator.plantAt(col_m_x, col_m_y, true) != null) {
                    continue;
                }
                best_col = col;
                break;
            }
            if (best_col != null) {
                break;
            }
        }
    }

    const spawn_col: [2]i32 = best_col orelse clearing_col;
    const spawn_pos: Vec2 = middleOf(spawn_col);
    const to_clearing: Vec2 = clearing_pos - spawn_pos;
    const look_yaw: f32 = if (zm.distance(spawn_pos, clearing_pos) > 1.0)
        atan2Rad(to_clearing[0], to_clearing[1])
    else
        atan2Rad(landmark.peak[0] - spawn_pos[0], landmark.peak[1] - spawn_pos[1]);

    return .{
        .spawn = .{ .feet = feetOn(generator, spawn_col), .look_yaw = look_yaw },
        .clearing_xy = .{ @floatCast(clearing_pos[0]), @floatCast(clearing_pos[1]) },
        .clearing_z = clearing_z,
        .clearing_radius_m = landmark.clearing_radius_m,
        .peak_xy = .{ @floatCast(landmark.peak[0]), @floatCast(landmark.peak[1]) },
        .peak_z = peak_z,
    };
}

/// Find a prominent far mountain peak 1.2..3.6 km away from `origin_xy` as the expedition `GoalAnchor`.
pub fn findDistantPeak(generator: *const terrain.TerrainGenerator, origin_xy: [2]f64) ?DistantPeak {
    const origin_f32: Vec2 = .{ @floatCast(origin_xy[0]), @floatCast(origin_xy[1]) };
    const origin_cell: [2]i32 = .{
        @floor(origin_f32[0] / landmarks.cell_m),
        @floor(origin_f32[1] / landmarks.cell_m),
    };
    var best: ?DistantPeak = null;
    const search_rings: i32 = 3;
    var dy: i32 = -search_rings;
    while (dy <= search_rings) : (dy += 1) {
        var dx: i32 = -search_rings;
        while (dx <= search_rings) : (dx += 1) {
            if (dx == 0 and dy == 0) {
                continue;
            }
            const landmark: landmarks.Landmark = generator.landmarkIn(origin_cell[0] + dx, origin_cell[1] + dy) orelse
                continue;
            if (!landmark.hasMountain()) {
                continue;
            }
            const dist_m: f32 = zm.distance(landmark.peak, origin_f32);
            if (dist_m < 1200.0 or dist_m > 3600.0) {
                continue;
            }
            const peak_col: [2]i32 = blockAt(landmark.peak);
            const summit_z: f32 = _f32(generator.sampleColumn(peak_col[0], peak_col[1]).surface_height + 1) *
                voxel.block_m;
            const is_higher: bool = if (best) |prev| summit_z > prev.summit_z else true;
            if (is_higher) {
                best = .{
                    .pos_xy = .{ @floatCast(landmark.peak[0]), @floatCast(landmark.peak[1]) },
                    .summit_z = summit_z,
                    .distance_m = dist_m,
                };
            }
        }
    }
    return best;
}

// ============================================================================
// Unit Tests
// ============================================================================

/// The worlds the tests below look at: the one everybody starts with, and some more.
fn seedOf(which: usize) u64 {
    return if (which == 0) 0x5A17_C0B12 else 0x51AB + which * 7919;
}

/// The blocks of one column from `low_z` up.
fn columnOf(
    generator: *const terrain.TerrainGenerator,
    place: [2]i32,
    low_z: i32,
    out_slots: []terrain.TerrainSlot,
) !void {
    var plan: terrain.ColumnPlan = undefined;
    defer plan.deinit(testing_allocator);
    try plan.init(testing_allocator, generator, .fromWorldPos(.{ place[0], place[1], low_z }, .lod_1));
    plan.fillSlots(.{
        .first = .{ place[0], place[1], low_z },
        .past = .{ place[0] + 1, place[1] + 1, low_z + _i32(out_slots.len) },
    }, out_slots);
}

test "a trail starts in a clearing by a lake, with the woods behind and a mountain across the water" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    for (0..24) |which| {
        const generator: terrain.TerrainGenerator = .init(seedOf(which), &registry);
        const start: Start = findStart(&generator);
        const here: terrain.ColumnSample = generator.sampleColumn(start.feet[0], start.feet[1]);
        try expect(!here.isWet() and here.biome.kind == .forest);

        // On the ground, and nothing but sky over it for 20 m, and for a meter to every side.
        for (0..9) |around| {
            const place: [2]i32 = .{
                start.feet[0] + 3 * (_i32(around / 3) - 1),
                start.feet[1] + 3 * (_i32(around % 3) - 1),
            };
            const ground_z: i32 = generator.sampleColumn(place[0], place[1]).surface_height;
            var slots: [61]terrain.TerrainSlot = undefined;
            try columnOf(&generator, place, ground_z, &slots);
            try expect(slots[0] != .air);
            for (slots[1..]) |slot| {
                try expect(slot == .air);
            }
        }

        // Ahead lies the water, and beyond it the mountain, which nothing hides.
        const eye_m: f32 = _f32(start.feet[2]) * voxel.block_m + 1.5;
        const ahead: Vec2 = .{ sinRad(start.look_yaw), cosRad(start.look_yaw) };
        var to_water_m: f32 = 0.0;
        // The tangents of how high the land and the trees stand over the horizon.
        var highest_ground: f32 = 0.0;
        var highest_tree: f32 = 0.0;
        for (2..500) |meters| {
            const away_m: f32 = _f32(meters);
            const place: Vec2 = middleOf(start.feet[0..2].*) + ahead * splat2(away_m);
            const block: [2]i32 = blockAt(place);
            const column: terrain.ColumnSample = generator.sampleColumn(block[0], block[1]);
            if (column.isWet() and !column.is_stream and to_water_m == 0.0) {
                to_water_m = away_m;
            }
            const ground_m: f32 = _f32(column.surface_height + 1) * voxel.block_m;
            highest_ground = @max(highest_ground, (ground_m - eye_m) / away_m);
            for (0..5) |aside| {
                const beside: f32 = _f32(aside) - 2.0;
                const tree: flora.Plant = generator.plantAt(
                    @floor(place[0] + beside * ahead[1]),
                    @floor(place[1] - beside * ahead[0]),
                    false,
                ) orelse continue;
                const top_m: f32 = _f32(tree.foot[2]) * voxel.block_m + tree.length_m + 1.3;
                highest_tree = @max(highest_tree, (top_m - eye_m) / away_m);
            }
        }
        try expect(to_water_m >= 6.0 and to_water_m <= 40.0);
        try expect(highest_ground > 0.20 and highest_tree < highest_ground);

        // Behind stand the woods; in an old grove the trees are few and far apart.
        var trees_behind: u32 = 0;
        for (0..51 * 51) |cell| {
            const aside: Vec2 = .{ _f32(cell / 51) - 25.0, _f32(cell % 51) - 25.0 };
            const place: Vec2 = middleOf(start.feet[0..2].*) + aside;
            const is_behind: bool = dot(aside, ahead) < 0.0 and zm.distance(aside, .{ 0.0, 0.0 }) <= 25.0;
            const has_tree: bool = generator.plantAt(@floor(place[0]), @floor(place[1]), false) != null;
            trees_behind += @intFromBool(is_behind and has_tree);
        }
        try expect(trees_behind >= 5);
    }
}

test "in the clearing lies a log to sit on, whole and on the ground, a few steps from the start" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    for (0..12) |which| {
        const generator: terrain.TerrainGenerator = .init(seedOf(which), &registry);
        const start: Start = findStart(&generator);
        const landmark: landmarks.Landmark = nearestPlace(&generator).?;
        const log: flora.Plant = generator.logInClearing(&landmark).?;
        const box: voxel.BlockBox = terrain.blocksAround(log);
        var nearest_m: f32 = inf(f32);
        var wood: u32 = 0;
        var x: i32 = box.low[0];
        while (x <= box.high[0]) : (x += 1) {
            var y: i32 = box.low[1];
            while (y <= box.high[1]) : (y += 1) {
                const ground_z: i32 = generator.sampleColumn(x, y).surface_height;
                var slots: [8]terrain.TerrainSlot = undefined;
                try columnOf(&generator, .{ x, y }, ground_z, &slots);
                var lowest_wood: ?usize = null;
                for (slots[1..], 1..) |slot, up| {
                    const is_log: bool = terrain.partAt(log, .{ x, y, ground_z + _i32(up) }) == .wood;
                    try expect(!is_log or slot != .air);
                    wood += @intFromBool(is_log);
                    if (is_log and lowest_wood == null) {
                        lowest_wood = up;
                    }
                }
                if (lowest_wood) |up| {
                    // At most a block over the ground.
                    try expect(up <= 2);
                    nearest_m = @min(nearest_m, zm.distance(middleOf(.{ x, y }), middleOf(start.feet[0..2].*)));
                }
            }
        }
        // Eleven blocks long, and two by two but for what the ground hides of them.
        try expect(wood >= 28 and wood <= 60);
        try expect(nearest_m >= room_m and nearest_m <= 10.0);
    }
}

test "Stage 0 forest opening spawns dry in the woods behind the clearing and distant peak resolves 1.2..3.6 km away" {
    var registry: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer registry.deinit();
    for (0..8) |which| {
        const generator: terrain.TerrainGenerator = .init(seedOf(which), &registry);
        const opening: ForestOpening = findForestOpening(&generator);
        const ground: terrain.ColumnSample = generator.sampleColumn(opening.spawn.feet[0], opening.spawn.feet[1]);
        try expect(!ground.isWet());
        const spawn_xy: Vec2 = middleOf(opening.spawn.feet[0..2].*);
        const clear_xy: Vec2 = .{ @floatCast(opening.clearing_xy[0]), @floatCast(opening.clearing_xy[1]) };
        const dist_to_clearing: f32 = zm.distance(spawn_xy, clear_xy);
        try expect(dist_to_clearing >= 25.0 and dist_to_clearing <= 75.0);

        const far_peak: DistantPeak = findDistantPeak(&generator, opening.clearing_xy) orelse
            return error.NoDistantPeak;
        try expect(far_peak.distance_m >= 1200.0 and far_peak.distance_m <= 3600.0);
        try expect(far_peak.summit_z > opening.clearing_z + 40.0);
    }
}
