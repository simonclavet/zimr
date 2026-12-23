//! examples/cubyz/fire_occupancy.zig - the blocks around a campfire, as the picture its shadows are read from.
//!
//! The box has 32 blocks a side and the fire in its middle, so it holds all that the largest fire reaches (14 m). One
//! texel tells how much of the fire's light a metre of one block takes; the box's 32 layers lie in rows of eight. A
//! fragment near the fire walks through that picture (`shaders/fire_shadow.zig`); `renderer.zig` keeps it on the GPU.
//!
//! Nothing here asks the engine, so the tests run without a GPU.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const splat3 = zm.splat3;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const _i32 = zm._i32;
const Allocator = std.mem.Allocator;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const fire_shadow = @import("shaders/fire_shadow.zig");
const items = @import("items.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

/// The box, in blocks a side.
pub const box_side: i32 = 32;
/// The picture holds the box's layers in rows of this many.
pub const layers_across: u32 = 8;
pub const picture_width: u32 = 256;
pub const picture_height: u32 = 128;
pub const Picture = [picture_width * picture_height]u8;

/// The lowest corner of the box around a fire in block `fire`.
pub fn cornerFor(fire: [3]i32) [3]i32 {
    const to_middle: i32 = box_side / 2;
    return .{ fire[0] - to_middle, fire[1] - to_middle, fire[2] - to_middle };
}

/// Whether the box at `corner` will do for a fire in block `fire`. The fire may stand one block off the middle, and the
/// box still holds its reach: so a flame that dances over the side of a block does not ask for a new picture each time.
pub fn holdsReachOf(corner: [3]i32, fire: [3]i32) bool {
    const wanted: [3]i32 = cornerFor(fire);
    return @abs(wanted[0] - corner[0]) <= 1 and
        @abs(wanted[1] - corner[1]) <= 1 and
        @abs(wanted[2] - corner[2]) <= 1;
}

/// The texel of the block at `x`, `y`, `z` from the box's lowest corner.
pub fn texelOf(x: usize, y: usize, z: usize) usize {
    const side: usize = box_side;
    const column: usize = z % layers_across;
    const row: usize = z / layers_across;
    return (row * side + y) * picture_width + column * side + x;
}

/// How much of a fire's light a metre of a block takes: 255 is a solid block.
fn lightTaken(spec: voxel.BlockSpec) u8 {
    if (!spec.transparent) {
        return 255;
    }
    return switch (spec.rotation_kind) {
        // Leaves, a bush, a fence: a metre of them lets a twentieth of the light through.
        .decayable, .fence => 96,
        // Air, water, glass, a torch.
        else => 0,
    };
}

/// Paints what lies in the box of the chunk whose lowest corner is at `at` from the box's own.
fn paintChunk(
    out_picture: *Picture,
    chunk: *const voxel.Chunk,
    at: [3]i32,
    taken_by_type: *const [256]u8,
) void {
    if (chunk.voxels.isUniform() and taken_by_type[@min(chunk.getBlock(0, 0, 0).typ, 255)] == 0) {
        return;
    }
    const from: [3]usize = .{ @max(at[0], 0), @max(at[1], 0), @max(at[2], 0) };
    const to: [3]usize = .{
        @intCast(@min(at[0] + voxel.chunk_size, box_side)),
        @intCast(@min(at[1] + voxel.chunk_size, box_side)),
        @intCast(@min(at[2] + voxel.chunk_size, box_side)),
    };
    for (from[2]..to[2]) |z| {
        for (from[1]..to[1]) |y| {
            for (from[0]..to[0]) |x| {
                const block: voxel.Block = chunk.getBlock(
                    @intCast(_i32(x) - at[0]),
                    @intCast(_i32(y) - at[1]),
                    @intCast(_i32(z) - at[2]),
                );
                out_picture[texelOf(x, y, z)] = taken_by_type[@min(block.typ, 255)];
            }
        }
    }
}

/// Paints the box at `corner`, a place in the world. Where no chunk is loaded, the light passes.
pub fn paint(
    out_picture: *Picture,
    world: *const world_sim.ServerWorld,
    corner: [3]i32,
) void {
    @memset(out_picture, 0);
    var taken_by_type: [256]u8 = @splat(255);
    for (world.block_registry.specs.items, 0..) |spec, block_type| {
        if (block_type < taken_by_type.len) {
            taken_by_type[block_type] = lightTaken(spec);
        }
    }

    // The box is as wide as a chunk, so it lies in two of them along each axis, or by chance in one.
    const first: voxel.ChunkPosition = .fromWorldPos(corner, .lod_1);
    for (0..8) |which| {
        const chunk_corner: [3]i32 = .{
            first.world_x + if (which & 1 != 0) voxel.chunk_size else 0,
            first.world_y + if (which & 2 != 0) voxel.chunk_size else 0,
            first.world_z + if (which & 4 != 0) voxel.chunk_size else 0,
        };
        const chunk: *const voxel.Chunk = world.loaded_chunks.get(.{
            .world_x = chunk_corner[0],
            .world_y = chunk_corner[1],
            .world_z = chunk_corner[2],
            .voxel_size = 1,
        }) orelse continue;
        paintChunk(out_picture, chunk, .{
            chunk_corner[0] - corner[0],
            chunk_corner[1] - corner[1],
            chunk_corner[2] - corner[2],
        }, &taken_by_type);
    }
}

// ============================================================================
// Tests
// ============================================================================

/// The three lowest whole numbers at `place`: the block it lies in.
fn blockAt(place: Vec3) [3]i32 {
    return .{ @floor(place[0]), @floor(place[1]), @floor(place[2]) };
}

test "the shader reads every block where the picture holds it" {
    try expectEqual(@as(f32, box_side), fire_shadow.box_side);
    for (0..box_side) |z| {
        for (0..box_side) |y| {
            for (0..box_side) |x| {
                const uv: Vec2 = fire_shadow.pictureUv(vec3(_f32(x), _f32(y), _f32(z)));
                const column: usize = @floor(uv[0] * _f32(picture_width));
                const row: usize = @floor(uv[1] * _f32(picture_height));
                try expectEqual(texelOf(x, y, z), row * picture_width + column);
                // In the texel's middle, far from where a GPU's own rounding could reach the next one.
                try expectApproxEqAbs(_f32(column) + 0.5, uv[0] * _f32(picture_width), 0.01);
                try expectApproxEqAbs(_f32(row) + 0.5, uv[1] * _f32(picture_height), 0.01);
            }
        }
    }
}

test "the way to a fire adds up the blocks that lie on it" {
    // Every other block takes some of the light, each a different part of it.
    const takenAt = struct {
        fn taken(block: [3]i32) f32 {
            const mixed: u32 = @bitCast(
                (block[0] *% 73_856_093) ^ (block[1] *% 19_349_663) ^ (block[2] *% 83_492_791),
            );
            const scrambled: u32 = (mixed ^ (mixed >> 13)) *% 0x5BD1_E995;
            return if (scrambled & 0x100 == 0) 0.0 else _f32(scrambled >> 24) / 255.0;
        }
    }.taken;

    const reach_m: f32 = 14.0;
    var most_walked: u32 = 0;
    for (0..600) |try_index| {
        // Points all around a fire in the box's middle, near and far, some straight along an axis.
        const turn: f32 = _f32(try_index) * 2.399963;
        const height: f32 = 1.0 - 2.0 * (_f32(try_index) + 0.5) / 600.0;
        const flat: f32 = sqrt(1.0 - height * height);
        const distance: f32 = reach_m * (0.05 + 0.95 * _f32((try_index * 7) % 600) / 600.0);
        // The fire's own block would take light, but it does not count.
        const fire: Vec3 = vec3(16.37, 16.81, 17.14);
        try expect(takenAt(blockAt(fire)) > 0.5);
        var away: Vec3 = vec3(cosRad(turn) * flat, sinRad(turn) * flat, height);
        if (try_index % 50 == 0) {
            away = vec3(0.0, if (try_index % 100 == 0) 1.0 else -1.0, 0.0);
        }
        const point: Vec3 = fire + away * splat3(distance);

        var walk: fire_shadow.Walk = fire_shadow.begin(point, fire);
        var walked: u32 = 0;
        var added_up: f32 = 0.0;
        while (walk.goes_out_at < 1.0) : (walked += 1) {
            walk = fire_shadow.next(walk);
            added_up += takenAt(blockAt(walk.block)) * fire_shadow.partInside(walk);
        }
        most_walked = @max(most_walked, walked);
        try expectEqual(blockAt(fire), blockAt(walk.block));

        // The same sum by many small steps, which know nothing of the blocks' sides.
        const steps: u32 = 8000;
        var in_steps: f32 = 0.0;
        for (0..steps) |step| {
            const part: f32 = (_f32(step) + 0.5) / _f32(steps);
            const block: [3]i32 = blockAt(point + (fire - point) * splat3(part));
            const counts: bool = !eql(i32, &block, &blockAt(point)) and !eql(i32, &block, &blockAt(fire));
            in_steps += if (counts) takenAt(block) else 0.0;
        }
        try expectApproxEqAbs(in_steps / _f32(steps), added_up, 0.003);
    }
    // The shader stops after `most_blocks`: no way in a fire's reach is longer. The longest one runs along a diagonal
    // and comes to nine sides along each axis, never to two at once.
    const near_the_fire: Vec3 = vec3(17.02, 17.04, 17.06);
    var longest: fire_shadow.Walk = fire_shadow.begin(near_the_fire - splat3(reach_m / sqrt(3.0)), near_the_fire);
    var longest_walked: u32 = 0;
    while (longest.goes_out_at < 1.0) : (longest_walked += 1) {
        longest = fire_shadow.next(longest);
    }
    try expectEqual(@as(u32, 27), longest_walked);
    try expect(most_walked >= 20 and most_walked <= longest_walked);
    try expect(longest_walked <= fire_shadow.most_blocks);
}

test "light passes the open, dims in leaves and ends in a solid block" {
    try expectEqual(@as(f32, 1.0), fire_shadow.lightLeft(0.0));
    const behind_leaves: f32 = fire_shadow.lightLeft(96.0 / 255.0);
    try expect(behind_leaves > 0.15 and behind_leaves < 0.2);
    try expect(fire_shadow.lightLeft(0.5) < 0.15);
    try expect(fire_shadow.lightLeft(10.0) > 0.1);
}

test "the box holds the whole reach of any fire it will do for" {
    const fire: [3]i32 = .{ -404, 403, 18 };
    const reach: i32 = 14;
    var will_do: u32 = 0;
    for (0..125) |which| {
        const corner: [3]i32 = cornerFor(.{
            fire[0] + _i32(which % 5) - 2,
            fire[1] + _i32((which / 5) % 5) - 2,
            fire[2] + _i32(which / 25) - 2,
        });
        if (holdsReachOf(corner, fire)) {
            will_do += 1;
            for (corner, fire) |lowest, at| {
                try expect(at - reach >= lowest and at + 1 + reach <= lowest + box_side);
            }
        }
    }
    // One block to each side of the middle.
    try expectEqual(@as(u32, 27), will_do);
}

test "the picture shows the world's blocks, below zero and across chunks" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = .init(gpa);
    defer item_reg.deinit();
    var world: world_sim.ServerWorld = .init(gpa, 1, &blocks, &item_reg);
    defer world.deinit();

    // The eight chunks around the world's middle, but for one that is not loaded: one all air, one all stone, and the
    // others with a block of every kind strewn about.
    for (0..7) |which| {
        const pos: voxel.ChunkPosition = .{
            .world_x = if (which & 1 != 0) 0 else -32,
            .world_y = if (which & 2 != 0) 0 else -32,
            .world_z = if (which & 4 != 0) 0 else -32,
            .voxel_size = 1,
        };
        var chunk: voxel.Chunk = try .init(gpa, pos);
        defer chunk.deinit(gpa);
        if (which == 1) {
            try chunk.voxels.fillUniform(gpa, .fromType(blocks.built_ins.stone));
        } else if (which != 0) {
            for (0..3000) |step| {
                const cell: usize = (step * 7919 + which * 131) % 32768;
                try chunk.setBlock(
                    gpa,
                    @intCast(cell & 31),
                    @intCast((cell >> 5) & 31),
                    @intCast(cell >> 10),
                    .fromType(@intCast(step % blocks.count())),
                );
            }
        }
        const blob: []u8 = try chunk.voxels.serializeCompressed(gpa);
        defer gpa.free(blob);
        _ = try world.insertCompressedChunk(pos, blob, false);
    }

    const picture: *Picture = try gpa.create(Picture);
    defer gpa.destroy(picture);
    const corners = [_][3]i32{
        .{ -16, -16, -16 },
        .{ -32, -32, -32 },
        .{ 0, 0, -32 },
        .{ -5, -27, -9 },
        .{ -31, -1, 3 },
    };
    for (corners) |corner| {
        paint(picture, &world, corner);
        for (0..picture.len) |cell| {
            const x: usize = cell & 31;
            const y: usize = (cell >> 5) & 31;
            const z: usize = cell >> 10;
            const block: voxel.Block = world.getLoadedBlock(
                corner[0] + _i32(x),
                corner[1] + _i32(y),
                corner[2] + _i32(z),
            ) orelse .air;
            const id: []const u8 = blocks.blockSpec(block.typ).id;
            const lets_all_through: bool = eql(u8, id, "cubyz:air") or eql(u8, id, "cubyz:water") or
                eql(u8, id, "cubyz:glass") or eql(u8, id, "cubyz:torch");
            const lets_some_through: bool = endsWith(u8, id, "_leaves") or eql(u8, id, "cubyz:berry_bush") or
                eql(u8, id, "cubyz:oak_fence");
            const expected: u8 = if (lets_all_through) 0 else if (lets_some_through) 96 else 255;
            try expectEqual(expected, picture[texelOf(x, y, z)]);
        }
    }
}
