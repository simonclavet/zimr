//! The tests of the light in the forest, and the root of `zbuild test-forest-light`: the walk through the cubes
//! (`gpu/voxel_ray.zig`), the copy it reads (`forest_light_land.zig`), and the kernels run on the processor
//! (`gpu/forest_light_kernels.zig`).
//!
//! The walk's referee visits every cube one by one, in double precision, and asks the function the land was made from:
//! it never reads the packed copy.

const std = @import("std");
const Random = std.Random;
const DefaultPrng = Random.DefaultPrng;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;
const refAllDecls = std.testing.refAllDecls;

const zm = @import("zm");
const kernels = @import("forest_light_kernels");
const vr = kernels.voxel_ray;
const lp = kernels.light_points;
const fires_file = @import("forest_light_fires.zig");
const land_file = @import("forest_light_land.zig");
const past_file = @import("forest_light_past.zig");

const Kind = vr.Kind;
const CubeBox = land_file.CubeBox;
const Land = land_file.Land;
const Meeting = vr.Meeting;
const Past = past_file.Past;
const Place = vr.Place;
const CubeRay = vr.CubeRay;
const Fire = fires_file.Fire;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const _u32 = zm._u32;
const dot3 = zm.dot3;
const normalize3 = zm.normalize3;
const splat = zm.splat;
const vec = zm.vec;
const clamp = zm.clamp;
const max = zm.max;
const min = zm.min;
const cosTurns = zm.cosTurns;
const sinTurns = zm.sinTurns;
const sqrt = zm.sqrt;

test {
    refAllDecls(fires_file);
    refAllDecls(land_file);
    refAllDecls(past_file);
}

/// The words the walk under test reads.
// lint:off module-var: a walk reaches its copy through functions alone, so a test can only leave it here
var read_words: []const u32 = &.{};

const TestWorld = struct {
    pub inline fn word(index: u32) u32 {
        return read_words[index];
    }
};

const TestWalk = vr.Walk(TestWorld);

/// A colour for each block, to be found again in its record.
fn testColors() [vr.blocks_per_chunk]u32 {
    var colors: [vr.blocks_per_chunk]u32 = undefined;
    for (&colors, 0..) |*color, block| {
        color.* = 0xAB00_0000 + _u32(block);
    }
    return colors;
}

/// Fills chunks of a ring from a function that says what a cube of the ring is.
fn fill(
    land: *Land,
    ring: u32,
    first: Place,
    last: Place,
    comptime kindAt: fn (Place) Kind,
) !void {
    const colors: [vr.blocks_per_chunk]u32 = testColors();
    const kinds: *[vr.cubes_per_chunk]Kind = try testing_allocator.create([vr.cubes_per_chunk]Kind);
    defer testing_allocator.destroy(kinds);
    var chunk_z: i32 = first.z;
    while (chunk_z <= last.z) : (chunk_z += 1) {
        var chunk_y: i32 = first.y;
        while (chunk_y <= last.y) : (chunk_y += 1) {
            var chunk_x: i32 = first.x;
            while (chunk_x <= last.x) : (chunk_x += 1) {
                for (0..vr.chunk_side) |z| {
                    for (0..vr.chunk_side) |y| {
                        for (0..vr.chunk_side) |x| {
                            kinds[vr.kindIndex(x, y, z)] = kindAt(.{
                                .x = chunk_x * _i32(vr.chunk_side) + _i32(x),
                                .y = chunk_y * _i32(vr.chunk_side) + _i32(y),
                                .z = chunk_z * _i32(vr.chunk_side) + _i32(z),
                            });
                        }
                    }
                }
                _ = try land.setChunk(ring, .{ .x = chunk_x, .y = chunk_y, .z = chunk_z }, kinds, &colors);
            }
        }
    }
}

/// A number from 0 to 255 that a cell of a grid keeps.
fn cellNumber(x: i32, y: i32, z: i32, seed: u32) u32 {
    const a: u32 = zm.hash32(@as(u32, @bitCast(x)) *% 0x8DA6_B343 +% seed);
    const b: u32 = zm.hash32(a +% @as(u32, @bitCast(y)) *% 0xD816_3841);
    return zm.hash32(b +% @as(u32, @bitCast(z)) *% 0xCB1A_B31F) >> 24;
}

/// The random land's chunks, on both sides of 0: whole ones, open and solid, and ones with every kind of hole in them.
const maze_first: Place = .{ .x = -2, .y = -1, .z = -1 };
const maze_last: Place = .{ .x = 1, .y = 1, .z = 1 };

fn mazeKind(cube: Place) Kind {
    const chunk: u32 = cellNumber(cube.x >> 5, cube.y >> 5, cube.z >> 5, 1);
    if (chunk < 60) {
        return .open;
    }
    if (chunk < 70) {
        return .solid;
    }
    if (cellNumber(cube.x >> 4, cube.y >> 4, cube.z >> 4, 2) < 120) {
        return .open;
    }
    const block: u32 = cellNumber(cube.x >> 2, cube.y >> 2, cube.z >> 2, 3);
    if (block < 190) {
        return .open;
    }
    if (block < 200) {
        return .leaves;
    }
    const at_cube: u32 = cellNumber(cube.x, cube.y, cube.z, 4);
    return if (at_cube < 30) .solid else if (at_cube < 90) .leaves else .open;
}

/// A land under test: what each cube is, and the first and the last chunk of it that the copy was given.
const TestLand = struct {
    kindAt: fn (Place) Kind,
    first: Place,
    last: Place,
};

const maze_land: TestLand = .{ .kindAt = mazeKind, .first = maze_first, .last = maze_last };

fn wideChunkNumber(chunk: Place) u32 {
    const region: u32 = cellNumber(chunk.x >> 2, chunk.y >> 2, chunk.z >> 2, 11);
    return if (region < 130) 0 else cellNumber(chunk.x, chunk.y, chunk.z, 12);
}

fn wideKind(cube: Place) Kind {
    const chunk: Place = .{ .x = cube.x >> 5, .y = cube.y >> 5, .z = cube.z >> 5 };
    const number: u32 = wideChunkNumber(chunk);
    if (number < 225) {
        return .open;
    }
    if (number < 230) {
        return .solid;
    }
    if (number < 240) {
        return if ((cube.z & 31) == 11) .leaves else .open;
    }
    const is_trunk: bool = (cube.x & 31) == 5 and (cube.y & 31) == 30;
    return if (is_trunk) .solid else .open;
}

/// Wide open land: most of its regions are empty, and in the others stand slim trunks, plates of leaves and rocks as
/// big as a chunk. Its table's edge cuts through regions.
const wide_window: Place = .{ .x = -7, .y = -6, .z = -5 };
const wide_land: TestLand = .{
    .kindAt = wideKind,
    .first = .{ .x = -7, .y = -6, .z = -2 },
    .last = .{ .x = 8, .y = 9, .z = 9 },
};

/// What the referee found: the ray's way, cube by cube.
const Refereed = struct {
    /// Where it first came into a cube that stops light and is more than touched.
    solid_at: f64 = 1.0e30,
    /// The same for leaves.
    leaves_at: f64 = 1.0e30,
    /// How far it went through leaves before `until`.
    leaf_length: f64 = 0.0,
};

/// A crossing shorter than this is an edge or a corner that was touched: whether a ray that touches one comes into the
/// cube is a matter of rounding.
const touch: f64 = 1.0e-3;

/// Goes from cube to cube, in double precision, up to `until`.
fn referee(
    origin: [3]f64,
    direction: [3]f64,
    start: Place,
    until: f64,
    comptime kindAt: fn (Place) Kind,
) Refereed {
    var out: Refereed = .{};
    var cube: [3]i32 = .{ start.x, start.y, start.z };
    var along: f64 = 0.0;
    while (along < until) {
        var nearest: f64 = 1.0e30;
        var axis: usize = 0;
        for (0..3) |a| {
            if (direction[a] == 0.0) {
                continue;
            }
            const plane: f64 = _f64(cube[a] + @as(i32, if (direction[a] > 0.0) 1 else 0));
            const at: f64 = (plane - origin[a]) / direction[a];
            if (at < nearest) {
                nearest = at;
                axis = a;
            }
        }
        const leaves_cube: f64 = @max(nearest, along);
        const crossed: f64 = @min(leaves_cube, until) - along;
        switch (kindAt(.{ .x = cube[0], .y = cube[1], .z = cube[2] })) {
            .open => {},
            .solid => if (crossed > touch) {
                out.solid_at = @min(out.solid_at, along);
            },
            .leaves => {
                if (crossed > touch) {
                    out.leaves_at = @min(out.leaves_at, along);
                }
                out.leaf_length += crossed;
            },
        }
        along = leaves_cube;
        cube[axis] += if (direction[axis] > 0.0) 1 else -1;
    }
    return out;
}

/// The least and the greatest distance at which a ray is in a cube made wider by `touch`; the least is above the
/// greatest when it never is. `corner` is the cube's lowest.
fn throughCube(
    origin: [3]f64,
    direction: [3]f64,
    corner: [3]f64,
    width: f64,
) [2]f64 {
    const low: [3]f64 = .{ corner[0] - touch, corner[1] - touch, corner[2] - touch };
    var enters: f64 = -1.0e30;
    var leaves: f64 = 1.0e30;
    for (0..3) |a| {
        const wide: f64 = width + 2.0 * touch;
        if (direction[a] == 0.0) {
            if (origin[a] < low[a] or origin[a] > low[a] + wide) {
                return .{ 1.0, 0.0 };
            }
            continue;
        }
        const at_low: f64 = (low[a] - origin[a]) / direction[a];
        const at_high: f64 = (low[a] + wide - origin[a]) / direction[a];
        const is_upward: bool = direction[a] > 0.0;
        enters = @max(enters, if (is_upward) at_low else at_high);
        leaves = @min(leaves, if (is_upward) at_high else at_low);
    }
    return .{ enters, leaves };
}

fn asF64(v: Vec) [3]f64 {
    return .{ _f64(v[0]), _f64(v[1]), _f64(v[2]) };
}

/// How far a land's ends are along a ray: outside, it is open or solid by the table's rules only.
fn insideLand(comptime land: TestLand, origin: [3]f64, direction: [3]f64) f64 {
    const low: [3]f64 = .{ _f64(land.first.x) * 32.0, _f64(land.first.y) * 32.0, _f64(land.first.z) * 32.0 };
    const high: [3]f64 = .{ _f64(land.last.x + 1) * 32.0, _f64(land.last.y + 1) * 32.0, _f64(land.last.z + 1) * 32.0 };
    var leaves: f64 = 1.0e30;
    for (0..3) |a| {
        if (direction[a] != 0.0) {
            const plane: f64 = if (direction[a] > 0.0) high[a] else low[a];
            leaves = @min(leaves, (plane - origin[a]) / direction[a]);
        }
    }
    return leaves;
}

fn randomDirection(random: Random) Vec {
    while (true) {
        const v: Vec = .{
            random.float(f32) * 2.0 - 1.0,
            random.float(f32) * 2.0 - 1.0,
            random.float(f32) * 2.0 - 1.0,
            0.0,
        };
        const length_squared: f32 = dot3(v, v);
        if (length_squared > 0.01 and length_squared < 1.0) {
            return normalize3(v);
        }
    }
}

/// Every ray of the walk is right, as the referee sees it.
fn checkRay(
    comptime land: TestLand,
    comptime leaf_rule: vr.LeafRule,
    ray: CubeRay,
) !Meeting {
    const met: Meeting = TestWalk.trace(leaf_rule, ray);
    const origin: [3]f64 = asF64(ray.origin);
    const direction: [3]f64 = asF64(ray.direction);
    try expect(met.outcome != .lost);
    const land_ends: f64 = insideLand(land, origin, direction);
    // A ray that met nothing says so of its whole way, however early it stopped looking.
    const until: f64 = if (met.outcome == .nothing) land_ends else @min(_f64(met.distance), land_ends);
    const way: Refereed = referee(origin, direction, ray.cube, until - touch, land.kindAt);
    // It went through nothing that stops it.
    try expect(way.solid_at > until);
    if (leaf_rule == .stop) {
        try expect(way.leaves_at > until);
    } else {
        const light: f64 = @exp(-_f64(ray.leaf_loss) * way.leaf_length);
        try expectApproxEqAbs(light, _f64(met.light), 2.0e-3);
    }
    // What it met in the land is there, and where it says. Below the land all is solid, beside it there is nothing.
    const is_met: bool = met.outcome == .solid or met.outcome == .leaves;
    if (is_met and _f64(met.distance) < land_ends - touch) {
        const kind: Kind = if (met.outcome == .solid) .solid else .leaves;
        try expectEqual(kind, land.kindAt(met.cube));
        const corner: [3]f64 = .{ _f64(met.cube.x), _f64(met.cube.y), _f64(met.cube.z) };
        const through: [2]f64 = throughCube(origin, direction, corner, 1.0);
        try expect(through[0] <= through[1]);
        // `throughCube`'s cube is wider by `touch` on each side, which a slanted ray meets a good deal earlier.
        const plane_axis: usize = met.side >> 1;
        const plane: f64 = switch (plane_axis) {
            0 => _f64(met.cube.x),
            1 => _f64(met.cube.y),
            else => _f64(met.cube.z),
        } + @as(f64, if ((met.side & 1) == 0) 1.0 else 0.0);
        try expectApproxEqAbs(plane, origin[plane_axis] + direction[plane_axis] * _f64(met.distance), touch);
        try expect(dot3(vr.sideNormal(met.side), ray.direction) < 0.0);
    }
    return met;
}

/// An open place in a land.
fn openPlace(comptime land: TestLand, random: Random) Vec {
    while (true) {
        const at: Vec = .{
            _f32(land.first.x * 32) + random.float(f32) * _f32((land.last.x + 1 - land.first.x) * 32),
            _f32(land.first.y * 32) + random.float(f32) * _f32((land.last.y + 1 - land.first.y) * 32),
            _f32(land.first.z * 32) + random.float(f32) * _f32((land.last.z + 1 - land.first.z) * 32),
            0.0,
        };
        if (land.kindAt(vr.fineCubeAt(at)) == .open) {
            return at;
        }
    }
}

fn mazeLand() !Land {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 48 });
    errdefer land.deinit();
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = -1 });
    try fill(&land, 0, maze_first, maze_last, mazeKind);
    return land;
}

test "a chunk's record gives back every cube, and its colours" {
    var land: Land = try mazeLand();
    defer land.deinit();
    try expect(land.recordCount() > 12);
    read_words = land.words;
    var cube_z: i32 = maze_first.z * 32;
    while (cube_z < (maze_last.z + 1) * 32) : (cube_z += 1) {
        var cube_y: i32 = maze_first.y * 32;
        while (cube_y < (maze_last.y + 1) * 32) : (cube_y += 1) {
            var cube_x: i32 = maze_first.x * 32;
            while (cube_x < (maze_last.x + 1) * 32) : (cube_x += 1) {
                const cube: Place = .{ .x = cube_x, .y = cube_y, .z = cube_z };
                try expectEqual(mazeKind(cube), land.kindAt(0, cube).?);
                try expectEqual(mazeKind(cube), TestWalk.kindAt(0, cube));
            }
        }
    }
    try expectEqual(null, land.kindAt(0, .{ .x = 200, .y = 0, .z = 0 }));
    const entry: u32 = land.entry(0, for (0..vr.table_width) |i| {
        const chunk: Place = .{ .x = maze_first.x + _i32(i), .y = 0, .z = 0 };
        if (land.entry(0, chunk) >= vr.entry_first_record) {
            break chunk;
        }
    } else unreachable);
    for (0..vr.blocks_per_chunk) |block| {
        try expectEqual(0xAB00_0000 + _u32(block), land.words[entry + vr.record_colors + block]);
    }
}

test "a ray meets what the referee meets, through every kind of chunk" {
    var land: Land = try mazeLand();
    defer land.deinit();
    read_words = land.words;
    var prng: DefaultPrng = .init(7);
    const random: Random = prng.random();
    var solids: u32 = 0;
    var leaves: u32 = 0;
    var nothings: u32 = 0;
    var steps: u32 = 0;
    for (0..6000) |_| {
        const origin: Vec = openPlace(maze_land, random);
        const ray: CubeRay = .{
            .origin = origin,
            .direction = randomDirection(random),
            .farthest = 1.0e6,
            .leaf_loss = 0.2,
            .ring = 0,
            .cube = vr.fineCubeAt(origin),
        };
        const seen: Meeting = try checkRay(maze_land, .stop, ray);
        const lit: Meeting = try checkRay(maze_land, .dim, ray);
        solids += @intFromBool(seen.outcome == .solid);
        leaves += @intFromBool(seen.outcome == .leaves);
        nothings += @intFromBool(seen.outcome == .nothing);
        steps += seen.steps + lit.steps;
    }
    // Every way of ending was seen, often.
    try expect(solids > 500 and leaves > 500 and nothings > 200);
}

test "rays leap over wide open land, whatever its table's edge cuts" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 400 });
    defer land.deinit();
    try land.moveWindow(0, wide_window);
    var chunk_z: i32 = wide_window.z;
    while (chunk_z < wide_window.z + _i32(vr.table_height)) : (chunk_z += 1) {
        var chunk_y: i32 = wide_land.first.y;
        while (chunk_y <= wide_land.last.y) : (chunk_y += 1) {
            var chunk_x: i32 = wide_land.first.x;
            while (chunk_x <= wide_land.last.x) : (chunk_x += 1) {
                const chunk: Place = .{ .x = chunk_x, .y = chunk_y, .z = chunk_z };
                const number: u32 = wideChunkNumber(chunk);
                if (chunk_z < wide_land.first.z) {
                    try land.setWhole(0, chunk, vr.entry_solid);
                } else if (chunk_z > wide_land.last.z or number < 225) {
                    try land.setWhole(0, chunk, vr.entry_open);
                } else {
                    try fill(&land, 0, chunk, chunk, wideKind);
                }
            }
        }
    }
    read_words = land.words;
    // The table's edge cuts the regions of its first and its last chunks along x, which are the same ones: they are
    // never leapt over, however open they are. High up, those between are.
    for (0..vr.table_width) |x| {
        const chunk: Place = .{ .x = wide_window.x + _i32(x), .y = 0, .z = 16 };
        const region: u32 = vr.regionIndex(chunk);
        const word: u32 = land.words[vr.ringRegions(0) + (region >> 5)];
        const is_cut: bool = chunk.x < -4 or chunk.x >= 8;
        try expectEqual(is_cut, ((word >> @intCast(region & 31)) & 1) != 0);
    }
    var prng: DefaultPrng = .init(21);
    const random: Random = prng.random();
    var nothings: u32 = 0;
    var ups: u32 = 0;
    var farthest_leap: f32 = 0.0;
    for (0..3000) |_| {
        const origin: Vec = openPlace(wide_land, random);
        const ray: CubeRay = .{
            .origin = origin,
            .direction = randomDirection(random),
            .farthest = 1.0e6,
            .leaf_loss = 0.2,
            .ring = 0,
            .cube = vr.fineCubeAt(origin),
        };
        const seen: Meeting = try checkRay(wide_land, .stop, ray);
        _ = try checkRay(wide_land, .dim, ray);
        nothings += @intFromBool(seen.outcome == .nothing);
        ups += @intFromBool(seen.outcome == .nothing and ray.direction[2] > 0.0);
        farthest_leap = @max(farthest_leap, seen.distance / _f32(seen.steps));
    }
    // Regions were leapt over, and there were rays of each kind.
    try expect(farthest_leap > 60.0);
    try expect(ups > 300 and nothings > ups and nothings < 2700);
}

test "a ray that goes up ends above the highest thing in any ring, which may come and go" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 2, .most_records = 4 });
    defer land.deinit();
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = -4 });
    try land.moveWindow(1, .{ .x = -8, .y = -8, .z = -4 });
    var number: i32 = 0;
    while (number < 16 * 16 * 32) : (number += 1) {
        const chunk: Place = .{ .x = (number & 15) - 8, .y = ((number >> 4) & 15) - 8, .z = (number >> 8) - 4 };
        const whole: u32 = if (chunk.z < 0) vr.entry_solid else vr.entry_open;
        const is_fine: bool = chunk.x >= -4 and chunk.x < 4 and chunk.y >= -4 and chunk.y < 4;
        try land.setWhole(0, chunk, if (is_fine) whole else vr.entry_absent);
        const is_coarse: bool = chunk.x < -2 or chunk.x >= 2 or chunk.y < -2 or chunk.y >= 2;
        try land.setWhole(1, chunk, if (is_coarse) whole else vr.entry_absent);
    }
    read_words = land.words;
    const origin: Vec = vec(3.5, 4.5, 2.5);
    const toward_tower: CubeRay = .{
        .origin = origin,
        .direction = normalize3(vec(1.0, 0.0, 1.0)),
        .farthest = 1.0e6,
        .ring = 0,
        .cube = vr.fineCubeAt(origin),
    };
    // Flat land: the ray is above everything at once.
    const over_flat: Meeting = TestWalk.trace(.stop, toward_tower);
    try expectEqual(.nothing, over_flat.outcome);
    try expect(over_flat.steps <= 2);
    // A tower far away, in the coarse ring only: chunk 5 is from 320 to 383, and as high as the ray is there.
    const tower: Place = .{ .x = 5, .y = 0, .z = 5 };
    try land.setWhole(1, tower, vr.entry_solid);
    const at_tower: Meeting = TestWalk.trace(.stop, toward_tower);
    try expectEqual(.solid, at_tower.outcome);
    try expectEqual(1, at_tower.ring);
    try expectApproxEqAbs(@sqrt(2.0) * (320.0 - 3.5), at_tower.distance, 0.01);
    // It is gone, and its table moves away over it: the roof comes down again.
    try land.setWhole(1, tower, vr.entry_open);
    try expect(TestWalk.trace(.stop, toward_tower).steps <= 2);
    try land.setWhole(1, tower, vr.entry_solid);
    try land.moveWindow(1, .{ .x = 6, .y = -8, .z = -4 });
    try expect(TestWalk.trace(.stop, toward_tower).outcome == .nothing);
    try expect(TestWalk.trace(.stop, toward_tower).steps <= 2);
}

test "rays along the axes, through edges and through corners" {
    var land: Land = try mazeLand();
    defer land.deinit();
    read_words = land.words;
    var prng: DefaultPrng = .init(8);
    const random: Random = prng.random();
    for (0..3000) |i| {
        // From a corner of a cube, or its middle, along one, two or three axes at once.
        const place: Vec = @floor(openPlace(maze_land, random)) + splat(if (i % 2 == 0) 0.5 else 0.0);
        if (mazeKind(vr.fineCubeAt(place)) != .open) {
            continue;
        }
        const direction: Vec = vec(
            _f32(random.intRangeAtMost(i32, -1, 1)),
            _f32(random.intRangeAtMost(i32, -1, 1)),
            _f32(random.intRangeAtMost(i32, -1, 1)),
        );
        if (dot3(direction, direction) == 0.0) {
            continue;
        }
        const ray: CubeRay = .{
            .origin = place,
            .direction = normalize3(direction),
            .farthest = 1.0e6,
            .leaf_loss = 0.2,
            .ring = 0,
            .cube = vr.fineCubeAt(place),
        };
        _ = TestWalk.trace(.stop, ray);
        const met: Meeting = TestWalk.trace(.dim, ray);
        try expect(met.outcome != .lost);
        if (i % 2 == 0) {
            _ = try checkRay(maze_land, .stop, ray);
            _ = try checkRay(maze_land, .dim, ray);
        }
    }
}

/// A room 21 cubes wide whose walls are one cube thick.
fn roomKind(cube: Place) Kind {
    const farthest: u32 = @max(@abs(cube.x), @max(@abs(cube.y), @abs(cube.z)));
    return if (farthest == 11) .solid else .open;
}

test "no ray leaves a closed room" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 8 });
    defer land.deinit();
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = -16 });
    try fill(&land, 0, .{ .x = -1, .y = -1, .z = -1 }, .{ .x = 0, .y = 0, .z = 0 }, roomKind);
    read_words = land.words;
    // Through the corners and the edges of the cubes, exactly and almost, from the corner of a cube.
    var x: i32 = -8;
    while (x <= 8) : (x += 1) {
        var y: i32 = -8;
        while (y <= 8) : (y += 1) {
            var z: i32 = -8;
            while (z <= 8) : (z += 1) {
                if (x == 0 and y == 0 and z == 0) {
                    continue;
                }
                for ([_]f32{ 0.0, 1.0e-7, -1.0e-7, 1.0e-4 }) |off| {
                    const origin: Vec = vec(off, -off, 0.5 * off);
                    const met: Meeting = TestWalk.trace(.stop, .{
                        .origin = origin,
                        .direction = normalize3(.{ _f32(x), _f32(y), _f32(z), 0.0 }),
                        .farthest = 1.0e6,
                        .ring = 0,
                        .cube = vr.fineCubeAt(origin),
                    });
                    try expectEqual(.solid, met.outcome);
                    try expect(met.distance < 20.0);
                }
            }
        }
    }
}

test "a ray goes no farther than it is to go, and gives up when leaves have its light" {
    var land: Land = try mazeLand();
    defer land.deinit();
    read_words = land.words;
    var prng: DefaultPrng = .init(9);
    const random: Random = prng.random();
    var spent: u32 = 0;
    for (0..2000) |_| {
        const origin: Vec = openPlace(maze_land, random);
        var ray: CubeRay = .{
            .origin = origin,
            .direction = randomDirection(random),
            .farthest = 1.0e6,
            .leaf_loss = 1.0,
            .ring = 0,
            .cube = vr.fineCubeAt(origin),
        };
        const whole: Meeting = TestWalk.trace(.stop, ray);
        if (whole.outcome != .nothing) {
            ray.farthest = whole.distance * 0.99;
            try expectEqual(.nothing, TestWalk.trace(.stop, ray).outcome);
            ray.farthest = whole.distance * 1.01 + 0.01;
            try expectEqual(whole.outcome, TestWalk.trace(.stop, ray).outcome);
        }
        ray.farthest = 1.0e6;
        const dimmed: Meeting = TestWalk.trace(.dim, ray);
        try expectEqual(dimmed.light < ray.least_light, dimmed.outcome == .spent);
        spent += @intFromBool(dimmed.outcome == .spent);
    }
    try expect(spent > 100);
}

/// Flat land, and a wall across it at x = 200: solid below 40, in cubes of the finest ring.
fn flatFine(cube: Place) Kind {
    const is_wall: bool = cube.x >= 200 and cube.x < 208 and cube.z < 80;
    return if (cube.z < 40 or is_wall) .solid else .open;
}

/// The same land in cubes twice as wide. What a cube knows is of the place it has by its number; it lies one lower.
fn flatCoarse(cube: Place) Kind {
    return flatFine(.{ .x = 2 * cube.x, .y = 2 * cube.y, .z = 2 * cube.z });
}

test "a ray goes on from one ring to the next" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 2, .most_records = 512 });
    defer land.deinit();
    // The finest ring from -64 to 63 along x and y; the coarse one around it, from -256 to 255.
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = -2 });
    try land.moveWindow(1, .{ .x = -8, .y = -8, .z = -2 });
    try fill(&land, 0, .{ .x = -2, .y = -2, .z = -2 }, .{ .x = 1, .y = 1, .z = 3 }, flatFine);
    var y: i32 = -4;
    while (y < 4) : (y += 1) {
        var x: i32 = -4;
        while (x < 4) : (x += 1) {
            const is_inside: bool = x >= -1 and x < 1 and y >= -1 and y < 1;
            if (!is_inside) {
                try fill(&land, 1, .{ .x = x, .y = y, .z = -2 }, .{ .x = x, .y = y, .z = 3 }, flatCoarse);
            }
        }
    }
    read_words = land.words;
    // Level, a little above the ground, from the finest ring to the wall in the coarse one.
    const from_middle: Vec = vec(3.2, 5.7, 40.3);
    const level: Meeting = TestWalk.trace(.stop, .{
        .origin = from_middle,
        .direction = vec(1.0, 0.0, 0.0),
        .farthest = 1.0e6,
        .ring = 0,
        .cube = vr.fineCubeAt(from_middle),
    });
    try expectEqual(.solid, level.outcome);
    try expectEqual(1, level.ring);
    try expectApproxEqAbs(200.0 - 3.2, level.distance, 0.01);
    try expectEqual(1, level.side);
    // Down across the seam, it meets the ground where the coarse ring has it: one lower.
    const near_seam: Vec = vec(50.0, 5.7, 40.3);
    const down: Meeting = TestWalk.trace(.stop, .{
        .origin = near_seam,
        .direction = normalize3(vec(1.0, 0.0, -0.01)),
        .farthest = 1.0e6,
        .ring = 0,
        .cube = vr.fineCubeAt(near_seam),
    });
    try expectEqual(.solid, down.outcome);
    try expectEqual(1, down.ring);
    try expectEqual(vr.side_up, down.side);
    try expectApproxEqAbs(100.0 * 1.3, down.distance, 0.1);
    // From the coarse ring, on whose ground one is lower than the finest ring's, up over the finest one to the sun.
    for ([_]f32{ 0.3, 0.5, 1.0, 3.0 }) |slope| {
        for ([_]f32{ -70.0, -66.0, -64.5 }) |x| {
            const low: Vec = vec(x, 0.4, 39.0);
            const fine: Place = .{ .x = @floor(low[0]), .y = 0, .z = 39 };
            const up: Meeting = TestWalk.trace(.dim, .{
                .origin = low,
                .direction = normalize3(vec(1.0, 0.0, slope)),
                .farthest = 1.0e6,
                .ring = 1,
                .cube = TestWalk.cubeAt(1, fine),
            });
            try expectEqual(.nothing, up.outcome);
        }
    }
}

/// THREE RINGS of one land, by hand: the ring that has it at a place of the finest one. The finest goes from -64 to 63,
/// the next from -128 to 127, the last from -256 to 255. In a corner of the finest, from 0 to 63, a column of the next
/// one stands in for four that have not come yet.
fn ringOfPlace(x: i32, y: i32) ?u32 {
    const farthest: i32 = @max(@max(x, -1 - x), @max(y, -1 - y));
    const is_missing: bool = x >= 0 and x < 64 and y >= 0 and y < 64;
    if (farthest < 64 and !is_missing) {
        return 0;
    }
    if (farthest < 128) {
        return 1;
    }
    return if (farthest < 256) 2 else null;
}

/// Rocks and leaves in the air over solid ground, other ones in each ring, up to a height of 32 of the ring's cubes.
fn driftKind(ring: u32, cube: Place) Kind {
    if (cube.z < 0) {
        return .solid;
    }
    if (cube.z >= 32) {
        return .open;
    }
    const block: u32 = cellNumber(cube.x >> 2, cube.y >> 2, cube.z >> 2, 50 + ring);
    if (block < 24) {
        return if (block < 6) .solid else .leaves;
    }
    const at_cube: u32 = cellNumber(cube.x, cube.y, cube.z, 60 + ring);
    return if (at_cube < 3) .solid else if (at_cube < 8) .leaves else .open;
}

fn DriftRing(comptime ring: u32) type {
    return struct {
        fn kindAt(cube: Place) Kind {
            return driftKind(ring, cube);
        }
    };
}

/// The cube of a ring that a cube of the finest one lies in: a coarse ring's cubes lie lower by their width less one.
fn cubeOfRing(ring: u32, fine: Place) Place {
    const width: i32 = @as(i32, 1) << @intCast(ring);
    return .{
        .x = @divFloor(fine.x, width),
        .y = @divFloor(fine.y, width),
        .z = @divFloor(fine.z + width - 1, width),
    };
}

fn driftAt(fine: Place) Kind {
    const ring: u32 = ringOfPlace(fine.x, fine.y) orelse return .open;
    return driftKind(ring, cubeOfRing(ring, fine));
}

fn driftLand() !Land {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 3, .most_records = 48 });
    errdefer land.deinit();
    inline for (.{ 0, 1, 2 }) |ring| {
        // Each table's edge lies elsewhere.
        try land.moveWindow(ring, .{ .x = ring - 7, .y = -6 - ring, .z = 0 });
        for (0..16) |number| {
            const x: i32 = _i32(number & 3) - 2;
            const y: i32 = _i32(number >> 2) - 2;
            const width: i32 = 32 << ring;
            if (ringOfPlace(x * width, y * width) != ring) {
                continue;
            }
            const lowest: Place = .{ .x = x, .y = y, .z = 0 };
            try fill(&land, ring, lowest, lowest, DriftRing(ring).kindAt);
            for (1..vr.table_height) |z| {
                try land.setWhole(ring, .{ .x = x, .y = y, .z = _i32(z) }, vr.entry_open);
            }
        }
    }
    return land;
}

test "through three rings a ray meets what the referee meets, and its light is dimmed by the same leaves" {
    var land: Land = try driftLand();
    defer land.deinit();
    read_words = land.words;
    var prng: DefaultPrng = .init(41);
    const random: Random = prng.random();
    // How many rays ended in each ring, and in how many another ring's land was met than the one they began in.
    var ends: [3]u32 = @splat(0);
    var crossings: u32 = 0;
    var tries: u32 = 0;
    while (tries < 6000) : (tries += 1) {
        const origin: Vec = vec(
            random.float(f32) * 480.0 - 240.0,
            random.float(f32) * 480.0 - 240.0,
            random.float(f32) * 30.0,
        );
        const start: Place = vr.fineCubeAt(origin);
        if (driftAt(start) != .open) {
            continue;
        }
        const ring: u32 = ringOfPlace(start.x, start.y).?;
        try expectEqual(ring, TestWalk.ringAt(start));
        var direction: Vec = randomDirection(random);
        // Seldom steep: a steep one stays in its ring. And never up: such a ray may pass through ground at a seam.
        direction = normalize3(vec(direction[0], direction[1], -0.2 * @abs(direction[2])));
        const ray: CubeRay = .{
            .origin = origin,
            .direction = direction,
            .farthest = 1.0e6,
            .leaf_loss = 0.05,
            .ring = ring,
            .cube = cubeOfRing(ring, start),
        };
        const from: [3]f64 = asF64(origin);
        const along: [3]f64 = asF64(direction);
        inline for (.{ vr.LeafRule.stop, vr.LeafRule.dim }) |leaf_rule| {
            const met: Meeting = TestWalk.trace(leaf_rule, ray);
            try expect(met.outcome != .lost);
            // Past the last ring there is nothing.
            const until: f64 = if (met.outcome == .nothing) 800.0 else _f64(met.distance);
            const way: Refereed = referee(from, along, start, until - touch, driftAt);
            try expect(way.solid_at > until);
            if (leaf_rule == .stop) {
                try expect(way.leaves_at > until);
            } else if (met.outcome != .spent) {
                try expectApproxEqAbs(@exp(-0.05 * way.leaf_length), _f64(met.light), 2.0e-3);
            }
            const is_met: bool = met.outcome == .solid or met.outcome == .leaves;
            if (is_met) {
                const kind: Kind = if (met.outcome == .solid) .solid else .leaves;
                try expectEqual(kind, driftKind(met.ring, met.cube));
                const width: f64 = _f64(@as(i32, 1) << @intCast(met.ring));
                const low: [3]f64 = .{
                    _f64(met.cube.x) * width,
                    _f64(met.cube.y) * width,
                    _f64(met.cube.z) * width - (width - 1.0),
                };
                const through: [2]f64 = throughCube(from, along, low, width);
                try expect(through[0] <= through[1]);
                try expect(_f64(met.distance) >= through[0] - touch and _f64(met.distance) <= through[1] + touch);
                ends[met.ring] += 1;
                crossings += @intFromBool(met.ring != ring);
            }
        }
    }
    try expect(ends[0] > 300 and ends[1] > 300 and ends[2] > 300 and crossings > 500);
    // While both rings have a column, the finer one counts.
    const both: Place = .{ .x = -40, .y = -40, .z = 70 };
    try expectEqual(0, TestWalk.ringAt(both));
    try land.setWhole(1, .{ .x = -1, .y = -1, .z = 1 }, vr.entry_open);
    try expectEqual(0, TestWalk.ringAt(both));
}

test "a word that changed several times is sent once" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 2 });
    defer land.deinit();
    const Write = land_file.Write;
    land.writes.clearRetainingCapacity();
    // Word 5 twice and 6 to 7 beside it; 20 to 23 and 22 to 27, which share two words, then one inside them; 40 alone.
    try land.writes.appendSlice(testing_allocator, &.{
        .{ .first = 5, .count = 1 },  .{ .first = 20, .count = 4 }, .{ .first = 5, .count = 1 },
        .{ .first = 40, .count = 1 }, .{ .first = 6, .count = 2 },  .{ .first = 22, .count = 6 },
        .{ .first = 24, .count = 1 },
    });
    land.joinWrites();
    try expectEqualSlices(Write, &.{
        .{ .first = 5, .count = 3 }, .{ .first = 20, .count = 8 }, .{ .first = 40, .count = 1 },
    }, land.writes.items);
    land.writes.clearRetainingCapacity();
    land.joinWrites();
    try expectEqual(0, land.writes.items.len);
}

test "the copy sends what changed, gives records back, and says when it is full" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 2 });
    defer land.deinit();
    const colors: [vr.blocks_per_chunk]u32 = testColors();
    const kinds: *[vr.cubes_per_chunk]Kind = try testing_allocator.create([vr.cubes_per_chunk]Kind);
    defer testing_allocator.destroy(kinds);
    @memset(kinds, .open);
    land.writes.clearRetainingCapacity();
    // All open: a word in the table, no record.
    try expectEqual(null, try land.setChunk(0, .{ .x = 1, .y = 2, .z = 3 }, kinds, &colors));
    try expectEqual(1, land.writes.items.len);
    try expectEqual(0, land.recordCount());
    // Two with a cube in them, and no room for a third.
    kinds[5] = .solid;
    land.writes.clearRetainingCapacity();
    _ = try land.setChunk(0, .{ .x = 1, .y = 2, .z = 3 }, kinds, &colors);
    // The record, the chunk's word, and the roof, which is higher now.
    try expectEqual(3, land.writes.items.len);
    try expectEqual(vr.record_words, land.writes.items[0].count);
    try expectEqual(vr.header_roof, land.writes.items[2].first);
    try expectEqual(4 * 32, @as(i32, @bitCast(land.words[vr.header_roof])));
    // The same once more: nothing to send.
    land.writes.clearRetainingCapacity();
    try expectEqual(null, try land.setChunk(0, .{ .x = 1, .y = 2, .z = 3 }, kinds, &colors));
    try expectEqual(0, land.writes.items.len);
    _ = try land.setChunk(0, .{ .x = 2, .y = 2, .z = 3 }, kinds, &colors);
    try expectError(error.LandFull, land.setChunk(0, .{ .x = 3, .y = 2, .z = 3 }, kinds, &colors));
    try expectEqual(vr.entry_absent, land.entry(0, .{ .x = 3, .y = 2, .z = 3 }));
    // One that changes keeps its record; one that becomes solid gives it back; one that goes gives it back too.
    const record: u32 = land.entry(0, .{ .x = 1, .y = 2, .z = 3 });
    kinds[6] = .leaves;
    _ = try land.setChunk(0, .{ .x = 1, .y = 2, .z = 3 }, kinds, &colors);
    try expectEqual(record, land.entry(0, .{ .x = 1, .y = 2, .z = 3 }));
    @memset(kinds, .solid);
    _ = try land.setChunk(0, .{ .x = 1, .y = 2, .z = 3 }, kinds, &colors);
    try expectEqual(1, land.recordCount());
    try land.moveWindow(0, .{ .x = 4, .y = 0, .z = 0 });
    try expectEqual(0, land.recordCount());
    try expectEqual(vr.entry_absent, land.entry(0, .{ .x = 17, .y = 2, .z = 3 }));
}

/// The cube at a place in a chunk's list of kinds (`vr.kindIndex`), where `corner` is the chunk's lowest cube.
fn cubeAtIndex(corner: Place, index: usize) Place {
    const row: usize = index / vr.chunk_side;
    return .{
        .x = corner.x + _i32(index % vr.chunk_side),
        .y = corner.y + _i32(row % vr.chunk_side),
        .z = corner.z + _i32(row / vr.chunk_side),
    };
}

test "a chunk that changes says where, whatever it was before and is now" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 1 });
    defer land.deinit();
    const colors: [vr.blocks_per_chunk]u32 = testColors();
    const kinds: *[vr.cubes_per_chunk]Kind = try testing_allocator.create([vr.cubes_per_chunk]Kind);
    defer testing_allocator.destroy(kinds);
    const chunk: Place = .{ .x = 1, .y = 2, .z = 3 };
    const corner: Place = .{ .x = 32, .y = 64, .z = 96 };
    var random_state: Random.DefaultPrng = .init(0xB0C5);
    const random: Random = random_state.random();

    // It comes: nobody has seen it otherwise.
    @memset(kinds, .solid);
    try expectEqual(null, try land.setChunk(0, chunk, kinds, &colors));
    var rounds_alike: u32 = 0;
    for (0..60) |round| {
        // Some cubes become something else; now and then all of them do.
        const old: [vr.cubes_per_chunk]Kind = kinds.*;
        if (round % 10 == 9) {
            @memset(kinds, if (round % 20 == 9) .open else .solid);
        } else {
            for (0..1 + round % 4) |_| {
                kinds[random.uintLessThan(usize, vr.cubes_per_chunk)] = random.enumValue(Kind);
            }
        }
        var expected: ?CubeBox = null;
        for (old, kinds, 0..) |was, is, index| {
            if (was != is) {
                const cube: Place = cubeAtIndex(corner, index);
                const alone: CubeBox = .{ .low = cube, .high = cube };
                expected = if (expected) |box| box.with(alone) else alone;
            }
        }
        rounds_alike += @intFromBool(expected == null);
        try expectEqual(expected, try land.setChunk(0, chunk, kinds, &colors));
        for (kinds, 0..) |kind, index| {
            try expectEqual(kind, land.kindAt(0, cubeAtIndex(corner, index)).?);
        }
    }
    try expect(rounds_alike > 0 and rounds_alike < 30);
    // Gone, and back: a chunk that comes.
    try land.forgetChunk(0, chunk);
    try expectEqual(null, try land.setChunk(0, chunk, kinds, &colors));
}

// ---- The points of light, on the processor ----

/// Gives the kernels a land, and points that know nothing yet: one level of them, one for each cube.
fn useLand(land: *const Land, eye: Vec) void {
    @memcpy(kernels.g.B.land[0..land.words.len], land.words);
    @memset(&kernels.g.B.points, 0);
    @memset(kernels.g.B.work[0..kernels.work_list], 0);
    @memset(&kernels.g.B.looks, vr.packColor(splat(0.5)));
    kernels.g.P = .{
        .eye_x = eye[0],
        .eye_y = eye[1],
        .eye_z = eye[2],
        .first_level = 0,
        .level_count = 1,
        .frames_a_round = 1,
        .most_turns = 255,
        .sun_z = -1.0,
        .zenith_red = 1.0,
        .zenith_green = 1.0,
        .zenith_blue = 1.0,
        .horizon_red = 1.0,
        .horizon_green = 1.0,
        .horizon_blue = 1.0,
    };
}

fn eyeOfKernels() Vec {
    return vec(kernels.g.P.eye_x, kernels.g.P.eye_y, kernels.g.P.eye_z);
}

/// Lets the kernel list every point of the level that has something to light, and returns how many there are.
fn listAllPoints() u32 {
    kernels.g.B.work[kernels.work_list_count] = 0;
    kernels.g.B.work[kernels.work_wanting + (kernels.g.P.frame & 1)] = 0;
    for (0..lp.points_per_level) |id| {
        kernels.listPoints(_u32(id));
    }
    return kernels.g.B.work[kernels.work_list_count];
}

/// Lets every point on the list cast its rays, a number of times.
fn turnPoints(turns: u32) void {
    const count: u32 = kernels.g.B.work[kernels.work_list_count];
    for (0..turns) |_| {
        kernels.g.P.frame += 1;
        for (0..count) |id| {
            kernels.updatePoints(_u32(id));
        }
    }
}

const TestPointReader = struct {
    pub inline fn pointWord(_: TestPointReader, index: u32) u32 {
        return kernels.g.B.points[index];
    }

    pub inline fn eye(_: TestPointReader) Vec {
        return eyeOfKernels();
    }

    pub inline fn firstLevel(_: TestPointReader) u32 {
        return kernels.g.P.first_level;
    }

    pub inline fn levelCount(_: TestPointReader) u32 {
        return kernels.g.P.level_count;
    }
};

const TestPoints = lp.Points(TestPointReader);

test "light in a word keeps its colour, and its mean when it is rounded by chance" {
    var prng: DefaultPrng = .init(31);
    const random: Random = prng.random();
    for (0..4000) |_| {
        const strength: f32 = @exp2(random.float(f32) * 30.0 - 15.0);
        const light: Vec = vec(random.float(f32), random.float(f32), random.float(f32)) * splat(strength);
        const largest: f32 = @max(light[0], @max(light[1], light[2]));
        const back: Vec = lp.unpackLight(lp.packLight(light, 0.5));
        // 9 bits for the largest, of which the highest is set: a step is at most a 256th of it.
        const off: Vec = @abs(light - back);
        try expect(@max(off[0], @max(off[1], off[2])) <= largest / 256.0 + 2.0e-7);
    }
    try expectEqual(0, lp.packLight(splat(0.0), 0.999));
    try expectEqual(lp.most_light, lp.unpackLight(lp.packLight(splat(1.0e9), 0.0))[0]);
    var sum: f64 = 0.0;
    const between: f32 = 1.0 + 0.3 / 256.0;
    for (0..20000) |_| {
        sum += lp.unpackLight(lp.packLight(splat(between), random.float(f32)))[1];
    }
    try expectApproxEqAbs(_f64(between), sum / 20000.0, 1.0e-4);
}

test "every block of a window has its own point, on both sides of 0" {
    for ([_]Vec{ vec(3.0, 5.0, 40.0), vec(-900.3, 77.0, -13.5), vec(16000.2, -16000.9, 300.0) }) |eye| {
        for (0..lp.most_levels) |level| {
            const first: Place = lp.firstBlock(_u32(level), eye);
            var point: u32 = 0;
            while (point < lp.points_per_level) : (point += 211) {
                const block: Place = lp.blockOf(point, first);
                try expectEqual(point, lp.pointOf(block));
                try expect(block.x >= first.x and block.x < first.x + _i32(lp.level_width));
                try expect(block.y >= first.y and block.y < first.y + _i32(lp.level_width));
                try expect(block.z >= first.z and block.z < first.z + _i32(lp.level_height));
            }
            // The eye is well inside, with more of the window above it than below.
            const around: lp.Around = lp.pointsAround(_u32(level), eye, eye);
            try expectEqual(1.0, around.level_share);
            const spacing: f32 = _f32(lp.spacingOf(_u32(level)));
            try expectEqual(0.0, lp.pointsAround(_u32(level), eye + vec(32.0 * spacing, 0.0, 0.0), eye).level_share);
            try expectEqual(0.0, lp.pointsAround(_u32(level), eye - vec(0.0, 0.0, 11.0 * spacing), eye).level_share);
            try expect(lp.pointsAround(_u32(level), eye + vec(0.0, 0.0, 12.0 * spacing), eye).level_share == 1.0);
        }
    }
}

/// Points that a test fills by hand, and how much of the sun comes to the faces along x, y and z at each of them.
const hand_sun_shares: Vec = vec(0.25, 0.5, 1.0);
const HandPoints = struct {
    words: []u32,
    level_count: u32,
    eye_at: Vec,

    fn init(level_count: u32, eye_at: Vec) !HandPoints {
        const words: []u32 =
            try testing_allocator.alloc(u32, level_count * lp.points_per_level * lp.point_words);
        @memset(words, 0);
        return .{ .words = words, .level_count = level_count, .eye_at = eye_at };
    }

    fn deinit(points: HandPoints) void {
        testing_allocator.free(points.words);
    }

    pub inline fn pointWord(points: HandPoints, index: u32) u32 {
        return points.words[index];
    }

    pub inline fn eye(points: HandPoints) Vec {
        return points.eye_at;
    }

    pub inline fn firstLevel(_: HandPoints) u32 {
        return 0;
    }

    pub inline fn levelCount(points: HandPoints) u32 {
        return points.level_count;
    }

    /// Lets all points of a level whose blocks lie `z` high know the light on the faces that look along `side`.
    fn setLayer(
        points: HandPoints,
        level: u32,
        z: i32,
        side: u32,
        light: f32,
    ) void {
        const first: Place = lp.firstBlock(level, points.eye_at);
        for (0..lp.points_per_level) |point| {
            const block: Place = lp.blockOf(_u32(point), first);
            if (block.z == z) {
                const start: usize = lp.Points(HandPoints).startOf(points, level, block);
                points.words[start + lp.word_identity] = lp.identityOf(block);
                points.words[start + lp.word_sky + side] = lp.packLight(splat(light), 0.5);
                points.words[start + lp.word_sun_shares] = lp.packShares(hand_sun_shares, 0.5);
            }
        }
    }
};

test "a thing in the grass has the ground's light, and none it meets on its way up through the air is a step" {
    const level_count: u32 = 4;
    const points: HandPoints = try .init(level_count, vec(0.5, 0.5, 4.0));
    defer points.deinit();
    // Over a plain only the lowest points know something. Each level has another light, which shows whose it is.
    for (0..level_count) |level| {
        points.setLayer(_u32(level), 0, vr.side_up, 1.0 + _f32(level));
    }
    const Reader = lp.Points(HandPoints);
    const up: Vec = vec(0.0, 0.0, 1.0);
    const on_ground: Vec = vec(0.2, 0.7, 0.0);
    try expectEqual(1.0, Reader.gather(points, on_ground, vr.side_up).sky[1]);
    var before: lp.Gathered = Reader.gatherTurned(points, on_ground, up);
    try expectEqual(1.0, before.sky[1]);
    try expectEqual(0.0, before.far_share);
    // It goes up a hundredth of a cube at a time. From a block's height on, no point of a level knows the ground.
    var height: f32 = 0.0;
    while (height < 8.5) : (height += 0.01) {
        const now: lp.Gathered = Reader.gatherTurned(points, on_ground + up * splat(height), up);
        if (now.weight > 0.0) {
            try expect(now.sky[1] >= before.sky[1] - 1.0e-4 and now.sky[1] <= before.sky[1] + 0.03);
            // A level's points know the ground's light as long as half of them are the lowest: half a block high.
            const finest: f32 = @floor(@log2(max(2.0 * height, 1.0)));
            try expect(now.sky[1] >= min(1.0 + finest, 4.0) - 1.0e-3);
        }
        try expect(now.far_share >= before.far_share - 1.0e-4 and now.far_share <= before.far_share + 0.01);
        before = now;
    }
    try expectEqual(1.0, before.far_share);
    try expectEqual(0.0, before.weight);
    // Nothing looks down there.
    try expectEqual(1.0, Reader.gatherTurned(points, on_ground, -up).far_share);
}

/// Between two places a hand's breadth apart the light changes by a little at most. Farther away it is only more.
fn expectNoStep(before: lp.Gathered, now: lp.Gathered) !void {
    const most_change: f32 = 0.06;
    if (before.weight > 0.0 and now.weight > 0.0) {
        try expect(now.sky[1] >= before.sky[1] - 1.0e-4 and now.sky[1] <= before.sky[1] + most_change);
    }
    // Below a thousandth no coarser level is asked for the rest.
    try expect(now.far_share >= before.far_share - 0.0011 and now.far_share <= before.far_share + most_change);
}

test "away from the eye the light goes over from level to level without a step, on the land and on a thing" {
    const level_count: u32 = 4;
    const points: HandPoints = try .init(level_count, vec(0.5, 0.5, 4.0));
    defer points.deinit();
    for (0..level_count) |level| {
        points.setLayer(_u32(level), 0, vr.side_up, 1.0 + _f32(level));
    }
    const Reader = lp.Points(HandPoints);
    const up: Vec = vec(0.0, 0.0, 1.0);
    const nearest: Vec = vec(0.5, 0.7, 0.0);
    var land_before: lp.Gathered = Reader.gather(points, nearest, vr.side_up);
    var thing_before: lp.Gathered = Reader.gatherTurned(points, nearest, up);
    try expectEqual(1.0, land_before.sky[1]);
    try expectEqual(1.0, thing_before.sky[1]);
    // Where the points have found no surface that looks down, the place is not far away for that.
    try expectEqual(0.0, Reader.gather(points, nearest, vr.side_down).far_share);
    var away: f32 = 0.05;
    while (away < 260.0) : (away += 0.05) {
        const place: Vec = nearest + vec(away, 0.0, 0.0);
        const land: lp.Gathered = Reader.gather(points, place, vr.side_up);
        const thing: lp.Gathered = Reader.gatherTurned(points, place, up);
        try expectNoStep(land_before, land);
        try expectNoStep(thing_before, thing);
        land_before = land;
        thing_before = thing;
    }
    try expectEqual(1.0, land_before.far_share);
    try expectEqual(1.0, thing_before.far_share);
}

test "a thing that lies any way has of each side it looks to the square of its part" {
    const points: HandPoints = try .init(1, vec(0.5, 0.5, 4.0));
    defer points.deinit();
    const lights: [6]f32 = .{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    for (0..lp.level_height) |layer| {
        for (lights, 0..) |light, side| {
            points.setLayer(0, _i32(layer) - 7, _u32(side), light);
        }
    }
    var prng: DefaultPrng = .init(77);
    const random: Random = prng.random();
    for (0..300) |_| {
        const normal: Vec = normalize3(vec(
            random.float(f32) * 2.0 - 1.0,
            random.float(f32) * 2.0 - 1.0,
            random.float(f32) * 2.0 - 1.0,
        ));
        var light: f32 = 0.0;
        var sun_share: f32 = 0.0;
        inline for (0..3) |axis| {
            const part: f32 = normal[axis] * normal[axis];
            light += part * lights[2 * axis + @as(usize, @intFromBool(normal[axis] < 0.0))];
            sun_share += part * hand_sun_shares[axis];
        }
        const near: lp.Gathered = lp.Points(HandPoints).gatherTurned(points, vec(1.3, -2.2, 3.9), normal);
        try expectApproxEqRel(light, near.sky[1], 0.006);
        try expectApproxEqAbs(sun_share, near.sun_share, 0.003);
        try expect(near.far_share < 0.003);
    }
}

/// A land of air: its table is open everywhere, below the ground too, until a chunk gets a record.
fn airLand(most_records: u32) !Land {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = most_records });
    errdefer land.deinit();
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = -16 });
    for (0..16 * 16 * 32) |number| {
        const x: i32 = _i32(number & 15) - 8;
        const y: i32 = _i32((number >> 4) & 15) - 8;
        try land.setWhole(0, .{ .x = x, .y = y, .z = _i32(number >> 8) - 16 }, vr.entry_open);
    }
    return land;
}

fn oneCubeKind(cube: Place) Kind {
    return if (cube.eql(.{ .x = 3, .y = 2, .z = 1 })) .solid else .open;
}

/// The sky's light (white: 1 above the horizon, a quarter below, and quickly there) on a surface that looks along
/// `normal`, by adding up directions.
fn skyByHand(normal: [3]f64) f64 {
    var sum: f64 = 0.0;
    var all: f64 = 0.0;
    const steps: usize = 200;
    for (0..steps) |i| {
        for (0..steps) |j| {
            const z: f64 = 1.0 - 2.0 * (_f64(i) + 0.5) / _f64(steps);
            const turn: f64 = 2.0 * 3.14159265358979 * (_f64(j) + 0.5) / _f64(steps);
            const flat: f64 = @sqrt(1.0 - z * z);
            const facing: f64 = normal[0] * flat * @cos(turn) + normal[1] * flat * @sin(turn) + normal[2] * z;
            const light: f64 = 1.0 - 0.75 * clamp(-z * 4.0, 0.0, 1.0);
            sum += @max(facing, 0.0) * light;
            all += @max(facing, 0.0);
        }
    }
    return sum / all;
}

test "a cube alone in the air gets the sky's light on each of its sides" {
    var land: Land = try airLand(1);
    defer land.deinit();
    try fill(&land, 0, .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, oneCubeKind);
    useLand(&land, vec(3.5, 2.5, 1.5));
    // Its six neighbours, and nothing else.
    try expectEqual(6, listAllPoints());
    kernels.g.P.most_turns = 64;
    turnPoints(64);
    for (0..6) |side| {
        const normal: Vec = vr.sideNormal(_u32(side));
        const on_face: Vec = vec(3.5, 2.5, 1.5) + normal * splat(0.5);
        const near: lp.Gathered = TestPoints.gatherNearest(.{}, on_face, _u32(side));
        try expectEqual(1.0, near.weight);
        // Each turn rounds the mean by chance to a 256th or a 512th: a few of those add up.
        try expectApproxEqAbs(skyByHand(asF64(normal)), _f64(near.sky[1]), 0.02);
        try expect(near.fire[0] < 1.0e-6);
        // The smooth reading is the same: only one of the points around the face's middle knows anything.
        try expectApproxEqAbs(near.sky[1], TestPoints.gather(.{}, on_face, _u32(side)).sky[1], 0.005);
    }
}

/// A wall that a point of 4 x 4 x 4 cubes sees from each of its places, and a cube that few of them are straight above.
fn wallAndCubeKind(cube: Place) Kind {
    const is_wall: bool = cube.x == 0 and cube.y < 4 and cube.z < 4;
    return if (is_wall or cube.eql(.{ .x = 3, .y = 2, .z = 0 })) .solid else .open;
}

test "a point of a coarse level keeps what it knows of a face through the turns that do not find it" {
    var land: Land = try airLand(1);
    defer land.deinit();
    try fill(&land, 0, .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, wallAndCubeKind);
    const on_top: Vec = vec(3.5, 2.5, 1.0);
    // What the cube's top gets: all of the sun straight above, and the light that a point of its own finds there.
    useLand(&land, vec(3.5, 2.5, 1.5));
    kernels.g.P.sun_z = 1.0;
    _ = listAllPoints();
    turnPoints(64);
    const fine: lp.Gathered = TestPoints.gatherNearest(.{}, on_top, vr.side_up);
    try expectEqual(1.0, fine.sun_share);
    useLand(&land, vec(3.5, 2.5, 1.5));
    kernels.g.P.sun_z = 1.0;
    kernels.g.P.first_level = 2;
    _ = listAllPoints();
    turnPoints(256);
    const coarse: lp.Gathered = TestPoints.gatherNearest(.{}, on_top, vr.side_up);
    try expectEqual(1.0, coarse.weight);
    try expectEqual(1.0, coarse.sun_share);
    try expectApproxEqRel(fine.sky[1], coarse.sky[1], 0.12);
}

/// A room 7 cubes wide inside, in the air, with a window in the wall that looks along x, and a pillar in the room.
fn windowRoomKind(cube: Place) Kind {
    const farthest: u32 = @max(@abs(cube.x), @max(@abs(cube.y), @abs(cube.z)));
    const is_wall: bool = farthest == 4;
    const is_window: bool = cube.x == 4 and @abs(cube.y) <= 1 and cube.z >= 0 and cube.z <= 2;
    const is_pillar: bool = cube.x == -1 and cube.y == 1 and cube.z <= 1 and farthest < 4;
    return if ((is_wall and !is_window) or is_pillar) .solid else .open;
}

test "a room with a window has the light that whole light paths find there" {
    var land: Land = try airLand(8);
    defer land.deinit();
    try fill(&land, 0, .{ .x = -1, .y = -1, .z = -1 }, .{ .x = 0, .y = 0, .z = 0 }, windowRoomKind);
    // The land's colours are 0.5, as the light paths' palette is.
    const half: u32 = vr.packColor(splat(0.5));
    for (0..8) |record| {
        const at: usize = vr.header_words + vr.table_words + record * vr.record_words + vr.record_colors;
        @memset(land.words[at..][0..vr.blocks_per_chunk], half);
    }
    // The eye is in a corner of the room and looks at the far walls; a fire burns on the floor, the sun comes in.
    useLand(&land, vec(-2.6, -2.6, 1.0));
    const width: u32 = 32;
    kernels.g.P.width = width;
    kernels.g.P.height = width;
    const forward: Vec = normalize3(vec(1.0, 1.0, -0.2));
    kernels.g.P.forward_x = forward[0];
    kernels.g.P.forward_y = forward[1];
    kernels.g.P.forward_z = forward[2];
    kernels.g.P.right_x = 0.7;
    kernels.g.P.right_y = -0.7;
    kernels.g.P.up_z = 0.9;
    const sun: Vec = normalize3(vec(1.0, 0.1, 0.4));
    kernels.g.P.sun_x = sun[0];
    kernels.g.P.sun_y = sun[1];
    kernels.g.P.sun_z = sun[2];
    kernels.g.P.fire_count = 1;
    kernels.g.B.around[0..kernels.fire_words].* = .{ 1.5, -2.0, -2.0, 0.4, 6.0, 3.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0 };
    // What comes straight from the sun and the fire is each pixel's own business.
    kernels.g.P.straight_light = kernels.straight_none;
    kernels.g.P.most_bounces = 24;
    const pixels: u32 = width * width;
    for (0..pixels) |pixel| {
        kernels.castEye(_u32(pixel));
    }
    const paths: u32 = 120;
    for (0..paths) |path| {
        kernels.g.P.frame = 5000 + _u32(path);
        kernels.g.P.path_count = _u32(path);
        for (0..pixels) |pixel| {
            kernels.tracePaths(_u32(pixel));
        }
    }
    var by_paths: Vec = splat(0.0);
    for (kernels.g.B.light[0..pixels]) |light| {
        by_paths += light / splat(light[3]);
    }
    kernels.g.P.frame = 0;
    try expect(listAllPoints() > 300);
    turnPoints(48);
    for (0..pixels) |pixel| {
        kernels.g.B.light[pixel] = splat(0.0);
        kernels.lightPixels(_u32(pixel));
    }
    var by_points: Vec = splat(0.0);
    for (kernels.g.B.light[0..pixels]) |light| {
        by_points += light;
    }
    // The fire is red and the sky white: each channel by itself.
    const paths_light: [4]f32 = by_paths / splat(_f32(pixels));
    const points_light: [4]f32 = by_points / splat(_f32(pixels));
    for (paths_light[0..3], points_light[0..3]) |wanted, found| {
        try expect(wanted > 0.05);
        try expectApproxEqAbs(1.0, found / wanted, 0.06);
    }
}

fn roofKind(cube: Place) Kind {
    // Three plates in the air: of leaves one cube thick, of leaves two cubes thick, and a solid one.
    if (cube.z >= 10 and cube.z < 12 and cube.y >= 0 and cube.y < 8) {
        if (cube.x >= 0 and cube.x < 8 and cube.z == 10) {
            return .leaves;
        }
        if (cube.x >= 10 and cube.x < 18) {
            return .leaves;
        }
        if (cube.x >= 20 and cube.x < 28) {
            return .solid;
        }
    }
    return if (cube.z == 0) .solid else .open;
}

test "a point knows the share of the sun that leaves let through" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 1 });
    defer land.deinit();
    try land.moveWindow(0, .{ .x = 0, .y = 0, .z = 0 });
    try fill(&land, 0, .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, roofKind);
    useLand(&land, vec(14.5, 4.5, 4.5));
    kernels.g.P.sun_z = 1.0;
    kernels.g.P.leaf_loss = 0.3;
    _ = listAllPoints();
    turnPoints(8);
    const shares = [_]struct { x: f32, share: f32 }{
        .{ .x = 4.5, .share = @exp(-0.3) },
        .{ .x = 9.0, .share = 1.0 },
        .{ .x = 14.5, .share = @exp(-0.6) },
        .{ .x = 24.5, .share = 0.0 },
    };
    for (shares) |wanted| {
        const near: lp.Gathered = TestPoints.gatherNearest(.{}, vec(wanted.x, 4.5, 1.0), vr.side_up);
        try expectEqual(1.0, near.weight);
        try expectApproxEqAbs(wanted.share, near.sun_share, 0.002);
    }
}

/// Whether a block of the maze's land has an open cube, and whether it has one that is not.
fn holdsOpenAndNot(block: Place, width: i32) [2]bool {
    var out: [2]bool = .{ false, false };
    var number: i32 = 0;
    while (number < width * width * width) : (number += 1) {
        const cube: Place = .{
            .x = block.x * width + @mod(number, width),
            .y = block.y * width + @mod(@divFloor(number, width), width),
            .z = block.z * width + @divFloor(number, width * width),
        };
        const chunk: Place = .{ .x = cube.x >> 5, .y = cube.y >> 5, .z = cube.z >> 5 };
        const is_beside: bool = chunk.x < maze_first.x or chunk.x > maze_last.x or
            chunk.y < maze_first.y or chunk.y > maze_last.y or chunk.z > maze_last.z;
        // Below the table all is solid; beside the maze the copy has nothing.
        const kind: Kind = if (chunk.z < maze_first.z) .solid else if (is_beside) .open else mazeKind(cube);
        out[@intFromBool(kind != .open)] = true;
    }
    return out;
}

test "only points with something to light are listed, and none in a wall" {
    var land: Land = try mazeLand();
    defer land.deinit();
    useLand(&land, vec(1.5, 0.5, 5.5));
    const wanted: []bool = try testing_allocator.alloc(bool, lp.points_per_level);
    defer testing_allocator.free(wanted);
    for ([_]u32{ 0, 1, 2 }) |level| {
        kernels.g.P.first_level = level;
        // By hand: a block with an open cube, in which or in one of whose six neighbours not all is open.
        const first: Place = lp.firstBlock(level, eyeOfKernels());
        const width: i32 = lp.spacingOf(level);
        var is_seen: [2]u32 = .{ 0, 0 };
        for (wanted, 0..) |*is_wanted, point| {
            const block: Place = lp.blockOf(_u32(point), first);
            const inside: [2]bool = holdsOpenAndNot(block, width);
            var has_near: bool = inside[1];
            for (0..6) |side| {
                has_near = has_near or holdsOpenAndNot(vr.beyondSide(block, _u32(side)), width)[1];
            }
            is_wanted.* = inside[0] and has_near;
            is_seen[@intFromBool(is_wanted.*)] += 1;
        }
        try expect(is_seen[0] > 1000 and is_seen[1] > 1000);
        const count: u32 = listAllPoints();
        try expectEqual(is_seen[1], count);
        for (kernels.g.B.work[kernels.work_list..][0..@min(count, kernels.most_points_a_frame)]) |point| {
            try expect(wanted[point]);
        }
    }
}

test "when the eye moves on, points keep the light of the blocks that stay, and know nothing of the new ones" {
    var land: Land = try mazeLand();
    defer land.deinit();
    const eye: Vec = vec(1.5, 0.5, 5.5);
    useLand(&land, eye);
    _ = listAllPoints();
    turnPoints(1);
    var known: [3]u32 = .{ 0, 0, 0 };
    const step: i32 = 5;
    const old_first: Place = lp.firstBlock(0, eye);
    kernels.g.P.eye_x += _f32(step);
    const first: Place = lp.firstBlock(0, eyeOfKernels());
    try expectEqual(old_first.x + step, first.x);
    var point: u32 = 0;
    while (point < lp.points_per_level) : (point += 1) {
        const block: Place = lp.blockOf(point, first);
        const at: Vec = vec(_f32(block.x) + 0.5, _f32(block.y) + 0.5, _f32(block.z));
        const near: lp.Gathered = TestPoints.gatherNearest(.{}, at, vr.side_up);
        const is_new: bool = block.x >= old_first.x + _i32(lp.level_width);
        if (is_new) {
            try expectEqual(0.0, near.weight);
            known[2] += 1;
        } else {
            known[if (near.weight > 0.0) 1 else 0] += 1;
        }
    }
    try expect(known[0] > 1000 and known[1] > 1000 and known[2] == 5 * 64 * 32);
}

test "three shares in a word keep their mean when they are rounded by chance" {
    var prng: DefaultPrng = .init(32);
    const random: Random = prng.random();
    const shares: Vec = vec(0.0, 0.33337, 1.0);
    var sums: [3]f64 = @splat(0.0);
    for (0..20000) |_| {
        const word: u32 = lp.packShares(shares, random.float(f32));
        for (&sums, 0..) |*sum, axis| {
            const back: f32 = lp.unpackShare(word, _u32(axis));
            try expect(back >= 0.0 and back <= 1.0);
            sum.* += _f64(back) / 20000.0;
        }
    }
    try expectEqual(0.0, sums[0]);
    try expectApproxEqAbs(0.33337, sums[1], 2.0e-5);
    try expectApproxEqAbs(1.0, sums[2], 1.0e-9);
}

test "calm points take turns, each in one round of four, until something changes" {
    var land: Land = try mazeLand();
    defer land.deinit();
    useLand(&land, vec(1.5, 0.5, 5.5));
    const all: u32 = listAllPoints();
    kernels.g.P.calm_turns = 2;
    kernels.g.P.calm_rounds = 4;
    turnPoints(1);
    try expectEqual(all, listAllPoints());
    turnPoints(1);
    const is_listed: []bool = try testing_allocator.alloc(bool, lp.points_per_level);
    defer testing_allocator.free(is_listed);
    @memset(is_listed, false);
    var listed: u32 = 0;
    for (0..4) |_| {
        kernels.g.P.frame += 1;
        const count: u32 = listAllPoints();
        try expect(count > all / 5 and count < all * 3 / 10);
        for (kernels.g.B.work[kernels.work_list..][0..count]) |point| {
            try expect(!is_listed[point]);
            is_listed[point] = true;
        }
        listed += count;
    }
    try expectEqual(all, listed);
    kernels.g.P.calm_rounds = 1;
    try expectEqual(all, listAllPoints());
}

test "after a change the light lets go of its past, and then settles" {
    var params: kernels.Params = .{ .frames_a_round = 4, .width = 64, .height = 48, .eye_x = 7.0 };
    var past: Past = .{};
    past.step(&params);
    try expectEqual(0, params.has_past);
    try expectEqual(4, params.most_turns);
    try expectEqual(1, params.calm_rounds);
    try expectEqual(Past.least_rays, params.kept_sun_rays);
    try expectEqual(Past.least_rays / 3, params.kept_flame_rays);
    const settled: u32 = Past.busy_frames + Past.most_rays * Past.settled_period;
    for (0..settled) |_| {
        const before: kernels.Params = params;
        params.eye_x += 0.5;
        past.step(&params);
        try expectEqual(1, params.has_past);
        try expectEqual(before.eye_x, params.old_eye_x);
        try expect(params.most_turns >= before.most_turns and params.calm_rounds >= before.calm_rounds);
        try expect(params.kept_flame_rays >= before.kept_flame_rays and params.kept_period >= before.kept_period);
    }
    // Then a point's mean is over as many turns as make it calm, and no more.
    try expectEqual(params.calm_turns, params.most_turns);
    try expectEqual(4, params.calm_rounds);
    try expectEqual(Past.most_rays, params.kept_sun_rays);
    try expectEqual(Past.most_rays / 3, params.kept_flame_rays);
    // A sun that goes on slowly shortens its own mean, a sixth of its width in 8 frames to 6 rays, and no other.
    params.sun_x += params.sun_spread / 24.0;
    past.step(&params);
    try expectEqual(6, params.kept_sun_rays);
    try expectEqual(Past.most_rays / 3, params.kept_flame_rays);
    // When it jumps, or the whole land changes, all begins again.
    const Change = enum { sun, land };
    for ([_]Change{ .sun, .land }) |change| {
        for (0..settled) |_| {
            past.step(&params);
        }
        try expectEqual(4, params.calm_rounds);
        switch (change) {
            .sun => params.sun_y += 0.1,
            .land => past.disturb(),
        }
        past.step(&params);
        try expectEqual(1, params.calm_rounds);
        try expectEqual(Past.least_rays, params.kept_sun_rays);
        try expectEqual(1, params.has_past);
    }
    // A frame of another size, or one that kept nothing, is no past.
    params.width = 32;
    past.step(&params);
    try expectEqual(0, params.has_past);
    past.step(&params);
    try expectEqual(1, params.has_past);
    past.forget();
    past.step(&params);
    try expectEqual(0, params.has_past);
}

test "a change is on the list for one round of the points, and none is lost when the list is full" {
    var params: kernels.Params = .{ .frames_a_round = 4 };
    var past: Past = .{};
    var words: [kernels.most_changes * kernels.change_words]f32 = undefined;
    past.changed(vec(1.0, 2.0, 3.0), vec(4.0, 6.0, 8.0));
    for (0..4) |_| {
        past.step(&params);
        try expectEqual(1, params.change_count);
        try expectEqualSlices(f32, &.{ 1.0, 2.0, 3.0, 0.0, 4.0, 6.0, 8.0, 0.0 }, past.changeWords(&words));
    }
    past.step(&params);
    try expectEqual(0, params.change_count);
    // One a frame: there are never more than a round has frames.
    for (0..9) |number| {
        past.changed(splat(_f32(number)), splat(_f32(number) + 1.0));
        past.step(&params);
        try expectEqual(@min(number + 1, 4), params.change_count);
    }
    // Far too many in one frame: the boxes on the list hold every one of them, and one that comes later begins its
    // round with the last of them.
    past = .{};
    const many: u32 = kernels.most_changes + 20;
    for (0..many) |number| {
        past.changed(vec(_f32(number), 0.0, -_f32(number)), vec(_f32(number) + 1.0, 1.0, 1.0));
    }
    past.step(&params);
    try expectEqual(kernels.most_changes, params.change_count);
    const listed: []const f32 = past.changeWords(&words);
    for (0..many) |number| {
        var is_held: bool = false;
        for (0..kernels.most_changes) |place| {
            const box: []const f32 = listed[place * kernels.change_words ..][0..kernels.change_words];
            const at: f32 = _f32(number);
            const holds_low: bool = box[0] <= at and box[1] <= 0.0 and box[2] <= -at;
            const holds_high: bool = box[4] >= at + 1.0 and box[5] >= 1.0 and box[6] >= 1.0;
            is_held = is_held or (holds_low and holds_high);
        }
        try expect(is_held);
    }
    past.step(&params);
    past.changed(splat(500.0), splat(501.0));
    for ([_]u32{ kernels.most_changes, kernels.most_changes, 1, 1, 0 }) |count| {
        past.step(&params);
        try expectEqual(count, params.change_count);
    }
    // A fire that is lit is a change too, a place without a width.
    past.seeFires(&.{.{ .place = vec(5.0, 6.0, 7.0), .size = 1.0, .light = vec(50.0, 20.0, 5.0) }});
    past.step(&params);
    try expectEqual(1, params.change_count);
    try expectEqualSlices(f32, &.{ 5.0, 6.0, 7.0, 75.0, 5.0, 6.0, 7.0, 0.0 }, past.changeWords(&words));
}

test "the light is told of a fire that is lit, moves, burns up or goes out, and not of one that flickers" {
    var watch: fires_file.FireWatch = .{};
    var room: [2 * kernels.most_fires]fires_file.FireChange = undefined;
    const hearth: Fire = .{ .place = vec(1.0, 2.0, 3.0), .size = 1.0, .light = vec(60.0, 30.0, 10.0) };
    var torch: Fire = .{ .place = vec(20.0, 2.0, 5.0), .size = 0.3, .light = vec(6.0, 3.0, 1.0) };
    try expectEqual(1, watch.look(&.{hearth}, &room).len);
    try expectEqual(100.0, room[0].light);
    try expectEqual(0, watch.look(&.{hearth}, &room).len);
    // Another fire is lit, and stands before the old one in the list from now on.
    const lit: []const fires_file.FireChange = watch.look(&.{ torch, hearth }, &room);
    try expectEqual(1, lit.len);
    try expectEqual(torch.place, lit[0].place);
    // It is carried 9 cubes a second for a second: the light hears of it once for each cube or so.
    var told: usize = 0;
    for (0..60) |_| {
        torch.place[0] -= 0.15;
        torch.flames = fires_file.flamesAt(torch.place[0], 0.0);
        told += watch.look(&.{ torch, hearth }, &room).len;
    }
    try expectEqual(10, told);
    // It burns down slowly: each quarter less counts, however small the steps are.
    told = 0;
    for (0..100) |_| {
        torch.light *= splat(0.99);
        told += watch.look(&.{ hearth, torch }, &room).len;
    }
    try expectEqual(3, told);
    const out: []const fires_file.FireChange = watch.look(&.{torch}, &room);
    try expectEqual(1, out.len);
    try expectEqual(hearth.place, out[0].place);
    try expectEqual(100.0, out[0].light);
    try expectEqual(1, watch.look(&.{}, &room).len);
    try expectEqual(0, watch.look(&.{}, &room).len);
}

/// Tells the kernels of one more change, as `Past` does. `useLand` begins a new list.
fn tellOfChange(low: Vec, high: Vec, fire_light: f32) void {
    const at: u32 = kernels.around_changes + kernels.g.P.change_count * kernels.change_words;
    kernels.g.B.around[at..][0..kernels.change_words].* = .{
        low[0],  low[1],  low[2],  fire_light,
        high[0], high[1], high[2], 0.0,
    };
    kernels.g.P.change_count += 1;
}

/// Fills every point of the level with something it could have learnt in so many turns.
fn settleAllPoints(turns: u32, light: Vec) void {
    const first: Place = lp.firstBlock(kernels.g.P.first_level, eyeOfKernels());
    for (0..lp.points_per_level) |point| {
        const words: *[lp.point_words]u32 = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words];
        words.* = @splat(lp.packLight(light, 0.5));
        words[lp.word_identity] = lp.identityOf(lp.blockOf(_u32(point), first));
        words[lp.word_turns] = turns;
    }
}

/// How much of the light on a small face that looks at the middle of a box comes from where the box is, when as much
/// light comes from everywhere: by directions spread evenly, each by how straight it falls on the face.
fn shareOfViewByRays(from: Vec, low: Vec, high: Vec) f64 {
    const directions: u32 = 40000;
    var met: f64 = 0.0;
    const towards: [3]f64 = asF64(normalize3((low + high) * splat(0.5) - from));
    for (0..directions) |number| {
        const up: f64 = 1.0 - 2.0 * (_f64(number) + 0.5) / _f64(directions);
        const turns: f64 = @mod(_f64(number) * 0.6180339887498949, 1.0);
        const flat: f64 = sqrt(1.0 - up * up);
        const way = [3]f64{ flat * _f64(cosTurns(_f32(turns))), flat * _f64(sinTurns(_f32(turns))), up };
        const straightness: f64 = way[0] * towards[0] + way[1] * towards[1] + way[2] * towards[2];
        if (straightness <= 0.0) {
            continue;
        }
        var enters: f64 = 0.0;
        var leaves: f64 = 1.0e9;
        for (way, asF64(from), asF64(low), asF64(high)) |along, begin, near, far| {
            const to_near: f64 = (near - begin) / along;
            const to_far: f64 = (far - begin) / along;
            const is_forward: bool = along > 0.0;
            enters = @max(enters, if (is_forward) to_near else to_far);
            leaves = @min(leaves, if (is_forward) to_far else to_near);
        }
        met += if (enters <= leaves) straightness else 0.0;
    }
    return 4.0 * met / _f64(directions);
}

test "a change is forgotten where it matters, by how much of a point's view it fills, and nowhere else" {
    var land: Land = try airLand(1);
    defer land.deinit();
    useLand(&land, vec(0.5, 0.5, 0.5));
    kernels.g.P.calm_turns = 32;
    kernels.g.P.calm_rounds = 4;
    const light: Vec = vec(0.5, 0.4, 0.3);
    const low: Vec = vec(4.0, -2.0, 0.0);
    const high: Vec = vec(7.0, 1.0, 9.0);
    settleAllPoints(40, light);
    tellOfChange(low, high, 0.0);
    _ = listAllPoints();
    var emptied: u32 = 0;
    var compared: u32 = 0;
    const first: Place = lp.firstBlock(0, eyeOfKernels());
    for (0..lp.points_per_level) |point| {
        const words: []const u32 = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words];
        const block: Place = lp.blockOf(_u32(point), first);
        const middle: Vec = vec(_f32(block.x) + 0.5, _f32(block.y) + 0.5, _f32(block.z) + 0.5);
        // How far the box is, along the axis on which it is farthest.
        const beyond: Vec = @max(low - middle, middle - high);
        const off: f32 = @max(beyond[0], @max(beyond[1], beyond[2]));
        if (off <= 0.5) {
            // In it, or right beside it.
            try expectEqual(lp.memoryOf(lp.identityOf(block)), words[lp.word_identity]);
            emptied += 1;
            continue;
        }
        if (off >= 2.0) {
            try expectEqual(lp.identityOf(block), words[lp.word_identity]);
        }
        if (off >= 6.0 and point % 97 == 0) {
            const share: f64 = shareOfViewByRays(middle, low, high);
            const wanted: f64 = @min(0.2 / share, 40.0);
            // Turns are whole numbers, and the box is taken to be as near as its nearest place: rather too few turns
            // than too many.
            const found: f64 = _f64(words[lp.word_turns]);
            try expect(found <= wanted + 0.5 and found >= 0.35 * wanted - 2.0);
            compared += 1;
        }
    }
    try expectEqual(5 * 5 * 11, emptied);
    try expect(compared > 500);
    // A single cube matters to its neighbours, and to nobody 12 cubes away. Another change, told after it, takes
    // nothing from it.
    settleAllPoints(40, light);
    kernels.g.P.change_count = 0;
    tellOfChange(vec(4.0, 4.0, 4.0), vec(5.0, 5.0, 5.0), 0.0);
    tellOfChange(splat(9000.0), splat(9001.0), 0.0);
    _ = listAllPoints();
    for (0..lp.points_per_level) |point| {
        const words: []const u32 = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words];
        const block: Place = lp.blockOf(_u32(point), first);
        const off: f32 = zm.distance(vec(_f32(block.x), _f32(block.y), _f32(block.z)), splat(4.0) * vec(1.0, 1.0, 1.0));
        if (off > 12.0) {
            try expectEqual(40, words[lp.word_turns]);
        } else if (off > 1.9 and off < 4.0) {
            try expect(words[lp.word_turns] < 16);
        }
    }
    // Beside points that answer for blocks of 4 x 4 x 4 cubes a single cube changes little: they keep their faces. A
    // tree's trunk is as wide as half a block, and what they lit may be gone.
    kernels.g.P.first_level = 2;
    for ([_]f32{ 1.0, 2.0 }) |width| {
        settleAllPoints(40, light);
        kernels.g.P.change_count = 0;
        tellOfChange(vec(4.0, 4.0, 4.0), splat(4.0 + width), 0.0);
        _ = listAllPoints();
        const block: Place = .{ .x = 1, .y = 1, .z = 1 };
        const beside: u32 = lp.pointOf(block) * lp.point_words;
        const is_kept: bool = kernels.g.B.points[beside + lp.word_identity] == lp.identityOf(block);
        try expectEqual(width < 2.0, is_kept);
        try expect(kernels.g.B.points[beside + lp.word_turns] < 16);
    }
}

const tree_height: i32 = 16;

/// A tree in the air, in the chunk at 0: a trunk one cube thick, and leaves with gaps between them.
fn treeKind(cube: Place) Kind {
    const across: u32 = @max(@abs(cube.x - 8), @abs(cube.y - 8));
    const is_leaf: bool = cube.z >= 6 and across <= 3 and @mod(cube.x * 7 + cube.y * 13 + cube.z * 5, 4) != 0;
    if (cube.z < 0 or cube.z >= tree_height) {
        return .open;
    }
    return if (across == 0) .solid else if (is_leaf) .leaves else .open;
}

const most_tree_places: usize = 4096;

fn airKind(_: Place) Kind {
    return .open;
}

const TreeFace = struct { at: Vec, side: u32 };

/// Places on all the open faces of that tree, four on each. Returns how many there are.
fn placesOnTree(out: *[most_tree_places]TreeFace) usize {
    var count: usize = 0;
    for (0..tree_height * 16 * 16) |number| {
        const cube: Place = .{ .x = _i32(number % 16), .y = _i32((number / 16) % 16), .z = _i32(number / 256) };
        const middle: Vec = vec(_f32(cube.x), _f32(cube.y), _f32(cube.z)) + splat(0.5);
        for (0..6) |side| {
            const away: Vec = vr.sideNormal(_u32(side));
            if (treeKind(cube) == .open or treeKind(vr.fineCubeAt(middle + away)) != .open) {
                continue;
            }
            for ([4]Vec{ vec(0.1, 0.2, 0.3), vec(0.8, 0.9, 0.6), vec(0.3, 0.8, 0.9), vec(0.6, 0.1, 0.1) }) |place| {
                const on_face: Vec = (place - splat(0.5)) * (splat(1.0) - @abs(away)) + away * splat(0.5);
                out[count] = .{ .at = middle + on_face, .side = _u32(side) };
                count += 1;
            }
        }
    }
    return count;
}

test "a tree that comes loose has the light it had as a part of the land, and what it leaves behind begins anew" {
    var land: Land = try airLand(1);
    defer land.deinit();
    const tree_chunk: Place = .{ .x = 0, .y = 0, .z = 0 };
    try fill(&land, 0, tree_chunk, tree_chunk, treeKind);
    useLand(&land, vec(8.5, 8.5, 8.5));
    _ = listAllPoints();
    turnPoints(2);
    const places: *[most_tree_places]TreeFace = try testing_allocator.create([most_tree_places]TreeFace);
    defer testing_allocator.destroy(places);
    const before: *[most_tree_places]lp.Gathered = try testing_allocator.create([most_tree_places]lp.Gathered);
    defer testing_allocator.destroy(before);
    const place_count: usize = placesOnTree(places);
    var land_light: f32 = 0.0;
    var off: f32 = 0.0;
    var unknown: f32 = 0.0;
    for (places[0..place_count], before[0..place_count]) |place, *as_thing| {
        const as_land: lp.Gathered = TestPoints.gather(.{}, place.at, place.side);
        as_thing.* = TestPoints.gatherTurned(.{}, place.at, vr.sideNormal(place.side));
        land_light += as_land.sky[1];
        off += @abs(as_thing.sky[1] - as_land.sky[1]);
        unknown += as_thing.far_share;
    }
    try expect(place_count > 3000);
    try expect(off < 0.001 * land_light);
    try expect(unknown < 0.05 * _f32(place_count));

    // The tree is gone from the land. There nobody finds its light any more, but the tree does.
    try fill(&land, 0, tree_chunk, tree_chunk, airKind);
    @memcpy(kernels.g.B.land[0..land.words.len], land.words);
    tellOfChange(vec(4.0, 4.0, 0.0), vec(12.0, 12.0, 16.0), 0.0);
    _ = listAllPoints();
    kernels.g.P.change_count = 0;
    for (places[0..place_count], before[0..place_count]) |place, as_thing| {
        const now: lp.Gathered = TestPoints.gatherTurned(.{}, place.at, vr.sideNormal(place.side));
        try expectEqual(as_thing, now);
        try expectEqual(0.0, TestPoints.gather(.{}, place.at, place.side).weight);
        try expectEqual(0.0, TestPoints.gatherNearest(.{}, place.at, place.side).weight);
    }
    // Nothing is left there to light, so no point takes a turn, and the memory fades without a step.
    // Right before the middle of a face stands one point, and it alone is asked.
    const on_trunk: Vec = vec(8.5, 8.0, 5.5);
    var known: f32 = 1.0;
    for (1..lp.memory_rounds + 1) |round| {
        try expectEqual(0, listAllPoints());
        const now: lp.Gathered = TestPoints.gatherTurned(.{}, on_trunk, vec(0.0, -1.0, 0.0));
        if (round <= lp.memory_rounds / 2) {
            try expect(now.far_share < 1.0e-5);
        }
        try expect(1.0 - now.far_share < known + 1.0e-5 and 1.0 - now.far_share > known - 0.14);
        known = 1.0 - now.far_share;
    }
    try expectEqual(0.0, known);
    const trunk_point: u32 = TestPoints.startOf(.{}, 0, lp.blockAt(0, on_trunk + vec(0.0, -0.5, 0.0)));
    try expectEqual(0, kernels.g.B.points[trunk_point + lp.word_identity]);
}

test "a point with a face to light begins anew at once, and keeps nothing of what it remembers" {
    var land: Land = try airLand(1);
    defer land.deinit();
    try fill(&land, 0, .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, oneCubeKind);
    // The six points around the cube after a turn: first they were empty before it, then they were memories.
    var after_a_turn: [2][6][lp.point_words]u32 = undefined;
    for (&after_a_turn, [_]bool{ false, true }) |*points, are_memories| {
        useLand(&land, vec(3.5, 2.5, 1.5));
        if (are_memories) {
            settleAllPoints(3, vec(90.0, 80.0, 70.0));
            for (0..lp.points_per_level) |point| {
                const identity: *u32 = &kernels.g.B.points[point * lp.point_words + lp.word_identity];
                identity.* = lp.memoryOf(identity.*);
            }
        }
        try expectEqual(6, listAllPoints());
        turnPoints(1);
        for (points, kernels.g.B.work[kernels.work_list..][0..6]) |*words, point| {
            words.* = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words].*;
        }
    }
    try expectEqual(after_a_turn[0], after_a_turn[1]);
}

test "when more points have something to do than there is time for, they take turns, and none is left out" {
    var land: Land = try airLand(8);
    defer land.deinit();
    try fill(&land, 0, .{ .x = -1, .y = -1, .z = -1 }, .{ .x = 0, .y = 0, .z = 0 }, windowRoomKind);
    useLand(&land, vec(0.5, 0.5, 0.5));
    // Those that know nothing yet do not wait.
    kernels.g.P.points_a_frame = 50;
    const all: u32 = listAllPoints();
    try expect(all > 500);
    kernels.g.P.frame += 1;
    try expectEqual(all, listAllPoints());
    turnPoints(1);
    const listed: []const u32 = kernels.g.B.work[kernels.work_list..];
    var turn_counts: [lp.points_per_level]u32 = @splat(0);
    const rounds: u32 = 400;
    for (0..rounds) |_| {
        kernels.g.P.frame += 1;
        const count: u32 = listAllPoints();
        // Each point throws a coin of its own: as many as wanted, more or less.
        try expect(count > 15 and count < 100);
        for (listed[0..count]) |point| {
            turn_counts[point] += 1;
        }
    }
    var had_turns: u32 = 0;
    for (turn_counts) |count| {
        had_turns += @intFromBool(count > 0);
        try expect(_f32(count) < 3.5 * _f32(rounds) * 50.0 / _f32(all));
    }
    try expectEqual(all, had_turns);
    // With enough time for all, nobody waits.
    kernels.g.P.points_a_frame = all;
    kernels.g.P.frame += 1;
    try expectEqual(all, listAllPoints());
}

/// Whether a straight way from a place, `how_far` cubes long, goes through a box: looked for in small steps.
fn goesThroughBox(
    from: Vec,
    way: Vec,
    how_far: f32,
    low: Vec,
    high: Vec,
) bool {
    const nearest: f32 = dot3((low + high) * splat(0.5) - from, way);
    for (0..240) |step| {
        const along: f32 = nearest + (_f32(step) - 120.0) * 0.05;
        const at: Vec = from + way * splat(along);
        const is_inside: bool = @reduce(.And, at >= low) and @reduce(.And, at <= high);
        if (is_inside and along >= 0.0 and along <= how_far) {
            return true;
        }
    }
    return false;
}

test "a fire that is lit or goes out is noticed by how much of a point's light it makes" {
    var land: Land = try airLand(1);
    defer land.deinit();
    useLand(&land, vec(0.5, 0.5, 0.5));
    kernels.g.P.calm_turns = 32;
    kernels.g.P.calm_rounds = 4;
    // The sun is low, and to many points the fire stands before it: a fire hides no light.
    kernels.g.P.sun_x = 1.0;
    kernels.g.P.sun_z = 0.02;
    const place: Vec = vec(2.5, 3.5, 4.5);
    const fire_light: f32 = 90.0;
    // The points know this light twice, as the sky's and as the fires'.
    const light: Vec = vec(0.5, 0.4, 0.3);
    const known: f32 = 2.4;
    settleAllPoints(200, light);
    tellOfChange(place, place, fire_light);
    _ = listAllPoints();
    const first: Place = lp.firstBlock(0, eyeOfKernels());
    for (0..lp.points_per_level) |point| {
        const words: []const u32 = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words];
        const block: Place = lp.blockOf(_u32(point), first);
        const at: Vec = vec(_f32(block.x) + 0.5, _f32(block.y) + 0.5, _f32(block.z) + 0.5);
        const off: f32 = zm.distance(at, place);
        const comes: f32 = fire_light / @max(off * off, 1.0);
        const wanted: f32 = @min(0.2 * (comes + known) / comes, 200.0);
        // Nobody loses all it knows: no face is gone.
        try expectEqual(lp.identityOf(block), words[lp.word_identity]);
        try expectApproxEqAbs(@floor(wanted), _f32(words[lp.word_turns]), 1.0);
    }
}

test "a point behind a change begins anew: the sun and the fires come to it another way now" {
    var land: Land = try airLand(1);
    defer land.deinit();
    useLand(&land, vec(0.5, 0.5, 0.5));
    const light: Vec = vec(0.5, 0.4, 0.3);
    const low: Vec = vec(-1.0, -1.0, 6.0);
    const high: Vec = vec(1.0, 1.0, 8.0);
    const middle: Vec = (low + high) * splat(0.5);
    // Once with a sun, once with a fire beyond the box, in the same direction.
    for ([_]bool{ true, false }) |is_sun| {
        const towards_light: Vec = normalize3(vec(1.0, 0.0, 1.0));
        const fire_place: Vec = middle + towards_light * splat(9.0);
        kernels.g.P.sun_x = towards_light[0];
        kernels.g.P.sun_y = towards_light[1];
        kernels.g.P.sun_z = if (is_sun) towards_light[2] else -1.0;
        // The fire burns between two others, high above, whose light no point here gets through the box.
        kernels.g.P.fire_count = if (is_sun) 0 else 3;
        for ([3]Vec{ vec(0.0, 0.0, 300.0), fire_place, vec(9.0, 0.0, 300.0) }, 0..) |burns_at, number| {
            kernels.g.B.around[number * kernels.fire_words ..][0..kernels.fire_words].* = .{
                burns_at[0], burns_at[1], burns_at[2], 0.4,
                6.0,         3.0,         1.0,         0.0,
                1.0,         1.0,         1.0,         0.0,
            };
        }
        settleAllPoints(40, light);
        kernels.g.P.change_count = 0;
        tellOfChange(low, high, 0.0);
        _ = listAllPoints();
        var begun: u32 = 0;
        var spared: u32 = 0;
        const first: Place = lp.firstBlock(0, eyeOfKernels());
        for (0..lp.points_per_level) |point| {
            const words: []const u32 = kernels.g.B.points[point * lp.point_words ..][0..lp.point_words];
            const block: Place = lp.blockOf(_u32(point), first);
            const at: Vec = vec(_f32(block.x) + 0.5, _f32(block.y) + 0.5, _f32(block.z) + 0.5);
            const way: Vec = if (is_sun) towards_light else normalize3(fire_place - at);
            const how_far: f32 = if (is_sun) 1000.0 else zm.distance(fire_place, at);
            // A point answers for the faces around it, which lie up to one and a half cubes away from it: if the box,
            // as much wider all around, is in the way, one of them may have lost or won the light.
            const near_all: Vec = splat(1.45);
            const past_all: Vec = splat(1.55);
            if (goesThroughBox(at, way, how_far, low - near_all, high + near_all)) {
                try expectEqual(0, words[lp.word_turns]);
                begun += 1;
            } else if (!goesThroughBox(at, way, how_far, low - past_all, high + past_all)) {
                const is_above_fires: bool = !is_sun and @abs(at[0] - 4.5) < 8.0 and @abs(at[1]) < 4.0;
                if (zm.distance(at, middle) > 12.0 and !is_above_fires) {
                    try expect(words[lp.word_turns] > 0);
                    spared += 1;
                }
            }
        }
        try expect(begun > 500);
        try expect(spared > 50000);
    }
}

fn roomWithPillarKind(cube: Place) Kind {
    const is_in_window: bool = cube.x == 4 and @abs(cube.y) <= 1 and cube.z >= 0 and cube.z <= 2;
    return if (is_in_window) .solid else windowRoomKind(cube);
}

/// The mean light that the points know on the room's floor, its ceiling and its walls.
fn lightInRoom() Vec {
    var sum: Vec = splat(0.0);
    var count: f32 = 0.0;
    for (0..49) |number| {
        const a: f32 = _f32(number % 7) - 2.5;
        const b: f32 = _f32(number / 7) - 2.5;
        const places = [6]Vec{
            vec(-3.0, a, b), vec(4.0, a, b),
            vec(a, -3.0, b), vec(a, 4.0, b),
            vec(a, b, -3.0), vec(a, b, 4.0),
        };
        for (places, [6]u32{ 0, 1, 2, 3, 4, 5 }) |place, side| {
            const near: lp.Gathered = TestPoints.gatherNearest(.{}, place, side);
            sum += near.sky * splat(near.weight);
            count += near.weight;
        }
    }
    return sum / splat(count);
}

test "a room whose wall is taken away has the light of one that never had it" {
    var land: Land = try airLand(8);
    defer land.deinit();
    const low_chunk: Place = .{ .x = -1, .y = -1, .z = -1 };
    const high_chunk: Place = .{ .x = 0, .y = 0, .z = 0 };
    // Settled in the closed room, the window's wall goes, and the room has two seconds, 15 rounds of 8 frames.
    try fill(&land, 0, low_chunk, high_chunk, roomWithPillarKind);
    useLand(&land, vec(-2.6, -2.6, 1.0));
    kernels.g.P.most_turns = 32;
    const sun: Vec = normalize3(vec(1.0, 0.1, 0.4));
    kernels.g.P.sun_x = sun[0];
    kernels.g.P.sun_y = sun[1];
    kernels.g.P.sun_z = sun[2];
    _ = listAllPoints();
    turnPoints(48);
    const dark: Vec = lightInRoom();
    try fill(&land, 0, low_chunk, high_chunk, windowRoomKind);
    @memcpy(kernels.g.B.land[0..land.words.len], land.words);
    tellOfChange(vec(4.0, -1.0, 0.0), vec(5.0, 2.0, 3.0), 0.0);
    _ = listAllPoints();
    kernels.g.P.change_count = 0;
    turnPoints(15);
    const after: Vec = lightInRoom();
    // The same room, whose wall always had the window.
    useLand(&land, vec(-2.6, -2.6, 1.0));
    kernels.g.P.most_turns = 32;
    kernels.g.P.sun_x = sun[0];
    kernels.g.P.sun_y = sun[1];
    kernels.g.P.sun_z = sun[2];
    _ = listAllPoints();
    turnPoints(120);
    const always: Vec = lightInRoom();
    try expect(dark[1] < 0.02 * always[1]);
    try expectApproxEqRel(always[1], after[1], 0.03);
}

// ---- What the texels keep of the sun and of a fire, on the processor ----

/// An eye that looks straight down on a floor, in a square picture: x to its right, y up; `half` is how far the
/// picture's edge is from its middle, a cube below the eye.
fn lookDown(width: u32, half: f32) void {
    kernels.g.P.width = width;
    kernels.g.P.height = width;
    kernels.g.P.forward_x = 0.0;
    kernels.g.P.forward_y = 0.0;
    kernels.g.P.forward_z = -1.0;
    kernels.g.P.right_x = half;
    kernels.g.P.right_y = 0.0;
    kernels.g.P.up_x = 0.0;
    kernels.g.P.up_y = half;
    kernels.g.P.up_z = 0.0;
}

/// The place on the floor, 1 above 0, that a pixel of `lookDown` shows.
fn floorPlaceOf(pixel: u32) Vec {
    const width: u32 = kernels.g.P.width;
    const x: f32 = 2.0 * (_f32(pixel % width) + 0.5) / _f32(width) - 1.0;
    const y: f32 = 1.0 - 2.0 * (_f32(pixel / width) + 0.5) / _f32(width);
    const eye: Vec = eyeOfKernels();
    const reach: f32 = eye[2] - 1.0;
    return vec(eye[0] + x * kernels.g.P.right_x * reach, eye[1] + y * kernels.g.P.up_y * reach, 1.0);
}

/// A frame of what comes straight from the sun and the fires, as a GPU goes about it: what each pixel shows, what was
/// known of its texel, the rays that are due, the light. Returns how many pixels cast rays.
fn stepStraightLight(past: *Past) u32 {
    kernels.g.P.frame += 1;
    past.step(&kernels.g.P);
    const pixels: u32 = kernels.g.P.width * kernels.g.P.height;
    for (0..pixels) |pixel| {
        kernels.castEye(_u32(pixel));
    }
    kernels.g.B.work[kernels.work_ray_count] = 0;
    for (0..pixels) |pixel| {
        kernels.recallShares(_u32(pixel));
    }
    const ray_count: u32 = kernels.g.B.work[kernels.work_ray_count];
    for (0..ray_count) |id| {
        kernels.castStraight(_u32(id));
    }
    for (0..pixels) |pixel| {
        kernels.lightPixels(_u32(pixel));
    }
    return ray_count;
}

/// How far the shares that a picture shows are from the exact ones.
const ShareErrors = struct {
    mean: f64 = 0.0,
    mean_size: f64 = 0.0,
    worst: f64 = 0.0,
    count: f64 = 0.0,

    fn add(errors: *ShareErrors, wanted: f64, found: f64) void {
        const off: f64 = found - wanted;
        errors.count += 1.0;
        errors.mean += (off - errors.mean) / errors.count;
        errors.mean_size += (@abs(off) - errors.mean_size) / errors.count;
        errors.worst = @max(errors.worst, @abs(off));
    }
};

/// The share of a round sun, 1 wide to each side, that lies on the low side of a straight line at `line`.
fn discBelow(line: f64) f64 {
    var below: f64 = 0.0;
    var all: f64 = 0.0;
    for (0..2000) |number| {
        const x: f64 = (_f64(number) + 0.5) / 1000.0 - 1.0;
        const strip: f64 = @sqrt(1.0 - x * x);
        all += strip;
        below += if (x < line) strip else 0.0;
    }
    return below / all;
}

/// A floor, and half a roof from x = 20 on, from 9 to 11 cubes above it.
fn halfRoofKind(cube: Place) Kind {
    const is_roof: bool = cube.x >= 20 and cube.z >= 10 and cube.z < 12;
    return if (cube.z <= 0 or is_roof) .solid else .open;
}

/// The share of the sun, straight above, that a place on the floor sees past the half roof.
fn sunPastEdge(x: f64, spread: f64) f64 {
    return if (x < 20.0) discBelow((20.0 - x) / (11.0 * spread)) else discBelow((20.0 - x) / (9.0 * spread));
}

fn checkSunPastEdge(spread: f64) ShareErrors {
    var errors: ShareErrors = .{};
    for (0..kernels.g.P.width * kernels.g.P.height) |pixel| {
        const found: f64 = _f64(kernels.g.B.light[pixel][0]) / _f64(kernels.g.P.sun_red);
        errors.add(sunPastEdge(_f64(floorPlaceOf(_u32(pixel))[0]), spread), found);
    }
    return errors;
}

test "a texel learns what share of the sun it sees, and keeps it while the eye walks on" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 1 });
    defer land.deinit();
    try land.moveWindow(0, .{ .x = 0, .y = 0, .z = 0 });
    try fill(&land, 0, .{ .x = 0, .y = 0, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, halfRoofKind);
    useLand(&land, vec(19.7, 9.1, 6.0));
    lookDown(64, 0.4);
    kernels.g.P.sun_z = 1.0;
    kernels.g.P.sun_spread = 0.1;
    kernels.g.P.has_bounces = 0;
    const pixels: u32 = 64 * 64;
    var past: Past = .{};
    try expectEqual(pixels, stepStraightLight(&past));
    var rays: u32 = 0;
    for (0..160) |_| {
        rays = stepStraightLight(&past);
    }
    const standing: ShareErrors = checkSunPastEdge(0.1);
    // One pixel casts for all that show the texel, in one frame of eight at most, where a shadow's edge is.
    const standing_rays: u32 = rays;
    var most_rays: u32 = 0;
    for (0..60) |_| {
        kernels.g.P.eye_x += 0.011;
        kernels.g.P.eye_y -= 0.007;
        kernels.g.P.eye_z += 0.002;
        rays = stepStraightLight(&past);
        most_rays = @max(most_rays, rays);
    }
    const walking: ShareErrors = checkSunPastEdge(0.1);
    // Sharp edges: all of the sun or nothing, at once.
    kernels.g.P.edges = kernels.edges_sharp;
    past.forget();
    _ = stepStraightLight(&past);
    for (0..pixels) |pixel| {
        // The pixels are a little wider than a sixteenth of a cube, so the texels are an eighth.
        const middle: f32 = (@floor(floorPlaceOf(_u32(pixel))[0] * 8.0) + 0.5) / 8.0;
        const wanted: f32 = if (middle < 20.0) kernels.g.P.sun_red else 0.0;
        try expectEqual(wanted, kernels.g.B.light[pixel][0]);
    }
    try expect(@abs(standing.mean) < 0.015 and standing.mean_size < 0.02 and standing.worst < 0.15);
    // Texels that have just come into the picture have cast few rays, and may be farther off.
    try expect(@abs(walking.mean) < 0.015 and walking.mean_size < 0.02 and walking.worst < 0.4);
    try expect(standing_rays < pixels / 32 and most_rays < pixels / 10);
}

fn hearthKind(cube: Place) Kind {
    // A floor, and a low wall between a fire and half of it.
    const is_wall: bool = cube.x >= 6 and cube.x < 8 and cube.y >= -4 and cube.y < 12 and cube.z == 1;
    return if (cube.z <= 0 or is_wall) .solid else .open;
}

test "a texel learns what share of the flames it sees past a wall" {
    var land: Land = try .init(testing_allocator, .{ .ring_count = 1, .most_records = 4 });
    defer land.deinit();
    try land.moveWindow(0, .{ .x = -8, .y = -8, .z = 0 });
    try fill(&land, 0, .{ .x = -1, .y = -1, .z = 0 }, .{ .x = 0, .y = 0, .z = 0 }, hearthKind);
    useLand(&land, vec(3.6, 4.1, 6.0));
    lookDown(64, 0.4);
    kernels.g.P.has_bounces = 0;
    kernels.g.P.fire_count = 1;
    const fire: Vec = vec(10.5, 4.0, 2.7);
    const size: f32 = 0.8;
    // Each flame burns as bright as it likes: a texel must know the share of each.
    const flames: [3]f32 = .{ 1.5, 0.3, 0.9 };
    kernels.g.B.around[0..4].* = .{ fire[0], fire[1], fire[2], size };
    kernels.g.B.around[4..8].* = .{ 20.0, 10.0, 4.0, 0.0 };
    kernels.g.B.around[8..12].* = .{ flames[0], flames[1], flames[2], 0.0 };
    var past: Past = .{};
    for (0..160) |_| {
        _ = stepStraightLight(&past);
    }
    var prng: DefaultPrng = .init(33);
    const random: Random = prng.random();
    var errors: ShareErrors = .{};
    var pixel: u32 = 0;
    while (pixel < 64 * 64) : (pixel += 53) {
        const place: Vec = floorPlaceOf(pixel);
        // By hand: ways to places anywhere in the three flames, which end a cube and a half before them. A flame is
        // a round post, half as wide as the fire and 1.8 times as tall; they stand around the middle, each 0.6 of
        // the fire's width higher than the one before.
        const tries: u32 = 1500;
        var arriving: f64 = 0.0;
        for (0..tries) |number| {
            const flame: usize = number % 3;
            const turn: f32 = random.float(f32);
            const off: f32 = 0.5 * @sqrt(random.float(f32));
            const up: f32 = 1.8 * (random.float(f32) - 0.5) + 0.6 * (_f32(flame) - 1.0);
            const stand: f32 = _f32(flame) / 3.0;
            const middle: Vec = vec(0.5 * cosTurns(stand), 0.5 * sinTurns(stand), 0.0);
            const in_flame: Vec = middle + vec(off * cosTurns(turn), off * sinTurns(turn), up);
            const way: Vec = fire + in_flame * splat(size) - place;
            const distance: f32 = @sqrt(dot3(way, way));
            const start: Place = .{ .x = @floor(place[0]), .y = @floor(place[1]), .z = 1 };
            const direction: [3]f64 = asF64(way / splat(distance));
            const until: f64 = _f64(distance) - 1.5;
            const met: Refereed = referee(asF64(place), direction, start, until, hearthKind);
            arriving += if (met.solid_at >= until) _f64(flames[flame]) / _f64(tries) else 0.0;
        }
        const straight: Vec = fire - place;
        const square: f32 = dot3(straight, straight);
        const unhindered: f32 = 20.0 * straight[2] / (square * @sqrt(square));
        errors.add(arriving, _f64(kernels.g.B.light[pixel][0] / unhindered));
    }
    try expect(@abs(errors.mean) < 0.015 and errors.mean_size < 0.02 and errors.worst < 0.12);
}
