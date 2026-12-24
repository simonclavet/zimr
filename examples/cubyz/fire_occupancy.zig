//! examples/cubyz/fire_occupancy.zig - the blocks around a campfire, as the picture its shadows are read from.
//!
//! The box is 32 m a side and has the fire in its middle, so it holds all that the largest fire reaches (14 m). It is
//! made of cells, two blocks wide and one high. One texel tells how much of the fire's light a metre of one cell takes;
//! the box's 96 layers lie in rows of twelve. A fragment near the fire walks through that picture
//! (`shaders/fire_shadow.zig`); `renderer.zig` keeps it on the GPU.
//!
//! Nothing here asks the engine, so the tests run without a GPU.

const std = @import("std");
const zm = @import("zm");
const _f32 = zm._f32;
const cosRad = zm.cosRad;
const exp = zm.exp;
const ln = zm.ln;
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

/// The box, in cells and in blocks. A cell is two blocks wide and one high.
const cells_wide: usize = 48;
const cells_high: usize = 96;
const box_side: i32 = 96;
/// No fire reaches farther: 14 m, in blocks.
const farthest_reach: i32 = 14 * voxel.blocks_per_m;
/// The picture holds the box's layers in rows of this many.
const layers_across: usize = 12;
pub const picture_width: u32 = 576;
pub const picture_height: u32 = 384;
pub const Picture = [picture_width * picture_height]u8;

/// A metre of leaves, of a bush or of a fence lets a twentieth of the light through.
const leaves_take: f32 = 3.0;

/// What a block counts for in the sum over a cell's four blocks: `takenBySum`. Four leaves count less than one solid.
const weight_open: u8 = 0;
const weight_leaves: u8 = 1;
const weight_solid: u8 = 5;
const highest_sum: usize = 4 * weight_solid;

/// The lowest corner of the box around a fire in block `fire`, in blocks. The cells lie where they always lie in the
/// world, however the fire moves: from one even block to the next.
pub fn cornerFor(fire: [3]i32) [3]i32 {
    const to_middle: i32 = box_side / 2;
    return .{
        2 * @divFloor(fire[0] - to_middle, 2),
        2 * @divFloor(fire[1] - to_middle, 2),
        fire[2] - to_middle,
    };
}

/// Whether the box at `corner` will do for a fire in block `fire`. The fire may stand four blocks off the middle, and
/// the box still holds its reach: so somebody who walks with a torch does not ask for a new picture at each step.
pub fn holdsReachOf(corner: [3]i32, fire: [3]i32) bool {
    const most_off: i32 = 4;
    const to_middle: i32 = box_side / 2;
    return @abs(fire[0] - corner[0] - to_middle) <= most_off and
        @abs(fire[1] - corner[1] - to_middle) <= most_off and
        @abs(fire[2] - corner[2] - to_middle) <= most_off;
}

/// The chunks that the box at `corner` cuts, as whole chunks from the first of them on.
pub const ChunksInBox = struct {
    first: voxel.ChunkPosition,
    /// Three or four along each axis.
    count: [3]i32,

    pub fn of(corner: [3]i32) ChunksInBox {
        const first: voxel.ChunkPosition = .fromWorldPos(corner, .lod_1);
        const last: voxel.ChunkPosition = .fromWorldPos(
            .{ corner[0] + box_side - 1, corner[1] + box_side - 1, corner[2] + box_side - 1 },
            .lod_1,
        );
        return .{ .first = first, .count = .{
            @divExact(last.world_x - first.world_x, voxel.chunk_size) + 1,
            @divExact(last.world_y - first.world_y, voxel.chunk_size) + 1,
            @divExact(last.world_z - first.world_z, voxel.chunk_size) + 1,
        } };
    }

    pub fn total(self: ChunksInBox) usize {
        return @intCast(self.count[0] * self.count[1] * self.count[2]);
    }

    /// The chunk with this number, below `total`.
    pub fn at(self: ChunksInBox, number: usize) voxel.ChunkPosition {
        const which: i32 = _i32(number);
        return self.first.beside(.{
            @mod(which, self.count[0]),
            @mod(@divFloor(which, self.count[0]), self.count[1]),
            @divFloor(which, self.count[0] * self.count[1]),
        });
    }
};

/// The texel of a cell, counted from the box's lowest corner.
fn texelOf(cell_x: usize, cell_y: usize, cell_z: usize) usize {
    const column: usize = cell_z % layers_across;
    const row: usize = cell_z / layers_across;
    return (row * cells_wide + cell_y) * picture_width + column * cells_wide + cell_x;
}

/// How a block stands in the light of a fire.
fn weightOf(spec: voxel.BlockSpec) u8 {
    if (!spec.transparent) {
        return weight_solid;
    }
    return switch (spec.rotation_kind) {
        .decayable, .fence => weight_leaves,
        // Air, water, glass, a torch.
        else => weight_open,
    };
}

/// For the sum of the weights of a cell's four blocks, how much of the light a metre of the cell takes: 255 is as much
/// as solid block does. The light goes through the four side by side. So if one of them is solid and three are open,
/// three quarters of the light come through, and a trunk's shadow is no wider than the trunk, wherever it stands.
fn takenBySum() [highest_sum + 1]u8 {
    const cell_m: f32 = 1.0 / fire_shadow.cells_per_m[0];
    const through_solid: f32 = exp(-fire_shadow.solid_takes * cell_m);
    const through_leaves: f32 = exp(-leaves_take * cell_m);
    var taken: [highest_sum + 1]u8 = @splat(255);
    for (0..5) |solid| {
        for (0..5 - solid) |leaves| {
            const open: usize = 4 - solid - leaves;
            const through: f32 =
                (_f32(open) + _f32(leaves) * through_leaves + _f32(solid) * through_solid) / 4.0;
            const part_of_solid: f32 = -ln(through) / (fire_shadow.solid_takes * cell_m);
            taken[solid * weight_solid + leaves * weight_leaves] = @round(255.0 * part_of_solid);
        }
    }
    return taken;
}

/// Paints what lies in the box of the chunk whose lowest corner is at `at` from the box's own, in blocks.
fn paintChunk(
    out_picture: *Picture,
    chunk: *const voxel.Chunk,
    at: [3]i32,
    weight_of_type: *const [256]u8,
    taken_by_sum: *const [highest_sum + 1]u8,
) void {
    const palette: []const voxel.Block = chunk.voxels.palette_blocks.items;
    var weight_of_entry: [256]u8 = @splat(weight_open);
    var is_all_open: bool = true;
    if (palette.len > weight_of_entry.len) {
        return;
    }
    for (palette, weight_of_entry[0..palette.len]) |block, *weight| {
        weight.* = weight_of_type[@min(block.typ, 255)];
        is_all_open = is_all_open and weight.* == weight_open;
    }
    if (is_all_open) {
        return;
    }
    var weights: [voxel.chunk_volume]u8 = undefined;
    chunk.voxels.unpackBytes(&weight_of_entry, &weights);

    const side: i32 = voxel.chunk_size;
    const first: [3]usize = .{ @max(-at[0], 0), @max(-at[1], 0), @max(-at[2], 0) };
    const past: [3]usize = .{
        @intCast(@min(box_side - at[0], side)),
        @intCast(@min(box_side - at[1], side)),
        @intCast(@min(box_side - at[2], side)),
    };
    const Column = @Vector(voxel.chunk_size, u8);
    var x: usize = first[0];
    while (x < past[0]) : (x += 2) {
        const cell_x: usize = @intCast(@divExact(at[0] + _i32(x), 2));
        var y: usize = first[1];
        while (y < past[1]) : (y += 2) {
            const cell_y: usize = @intCast(@divExact(at[1] + _i32(y), 2));
            // The four columns of blocks that stand in this column of cells, from the bottom to the top.
            const at_x: usize = (x << 10) | (y << 5);
            const beside_x: usize = at_x + (1 << 10);
            const sums: Column = @as(Column, weights[at_x..][0..voxel.chunk_size].*) +
                @as(Column, weights[at_x + 32 ..][0..voxel.chunk_size].*) +
                @as(Column, weights[beside_x..][0..voxel.chunk_size].*) +
                @as(Column, weights[beside_x + 32 ..][0..voxel.chunk_size].*);
            const sum_of_layer: [voxel.chunk_size]u8 = sums;
            for (first[2]..past[2]) |z| {
                const cell_z: usize = @intCast(at[2] + _i32(z));
                out_picture[texelOf(cell_x, cell_y, cell_z)] = taken_by_sum[sum_of_layer[z]];
            }
        }
    }
}

/// Paints the box at `corner`, a place in the world, in blocks. Where no chunk is loaded, the light passes.
pub fn paint(
    out_picture: *Picture,
    world: *const world_sim.ServerWorld,
    corner: [3]i32,
) void {
    @memset(out_picture, 0);
    var weight_of_type: [256]u8 = @splat(weight_solid);
    for (world.block_registry.specs.items, 0..) |spec, block_type| {
        if (block_type < weight_of_type.len) {
            weight_of_type[block_type] = weightOf(spec);
        }
    }
    const taken_by_sum: [highest_sum + 1]u8 = takenBySum();
    const chunks: ChunksInBox = .of(corner);
    for (0..chunks.total()) |number| {
        const pos: voxel.ChunkPosition = chunks.at(number);
        const chunk: *const voxel.Chunk = world.loaded_chunks.get(pos) orelse continue;
        paintChunk(
            out_picture,
            chunk,
            .{ pos.world_x - corner[0], pos.world_y - corner[1], pos.world_z - corner[2] },
            &weight_of_type,
            &taken_by_sum,
        );
    }
}

// ============================================================================
// Tests
// ============================================================================

/// The cell that `place` lies in, in metres from the box's lowest corner.
fn cellAt(place: Vec3) [3]i32 {
    const in_cells: Vec3 = place * fire_shadow.cells_per_m;
    return .{ @floor(in_cells[0]), @floor(in_cells[1]), @floor(in_cells[2]) };
}

/// The cell a walk has come to.
fn cellOf(walk: fire_shadow.Walk) [3]i32 {
    return .{ @floor(walk.cell[0]), @floor(walk.cell[1]), @floor(walk.cell[2]) };
}

test "the shader reads every cell where the picture holds it" {
    try expectEqual(@as(f32, 2.0 * voxel.block_m), 1.0 / fire_shadow.cells_per_m[0]);
    try expectEqual(@as(f32, 2.0 * voxel.block_m), 1.0 / fire_shadow.cells_per_m[1]);
    try expectEqual(@as(f32, voxel.block_m), 1.0 / fire_shadow.cells_per_m[2]);
    try expectEqual(_f32(box_side) * voxel.block_m, _f32(cells_wide) / fire_shadow.cells_per_m[0]);
    try expectEqual(_f32(box_side) * voxel.block_m, _f32(cells_high) / fire_shadow.cells_per_m[2]);
    for (0..cells_high) |z| {
        for (0..cells_wide) |y| {
            for (0..cells_wide) |x| {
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

test "the way to a fire adds up the cells that lie on it" {
    // Every other cell takes some of the light, each a different part of it.
    const takenAt = struct {
        fn taken(cell: [3]i32) f32 {
            const mixed: u32 = @bitCast(
                (cell[0] *% 73_856_093) ^ (cell[1] *% 19_349_663) ^ (cell[2] *% 83_492_791),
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
        // The fire's own cell would take light, but it does not count.
        const fire: Vec3 = vec3(17.71, 16.81, 17.14);
        try expect(takenAt(cellAt(fire)) > 0.5);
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
            added_up += takenAt(cellOf(walk)) * fire_shadow.partInside(walk);
        }
        most_walked = @max(most_walked, walked);
        try expectEqual(cellAt(fire), cellOf(walk));

        // The same sum by many small steps, which know nothing of the cells' sides.
        const steps: u32 = 8000;
        var in_steps: f32 = 0.0;
        for (0..steps) |step| {
            const part: f32 = (_f32(step) + 0.5) / _f32(steps);
            const cell: [3]i32 = cellAt(point + (fire - point) * splat3(part));
            const counts: bool = !eql(i32, &cell, &cellAt(point)) and !eql(i32, &cell, &cellAt(fire));
            in_steps += if (counts) takenAt(cell) else 0.0;
        }
        try expectApproxEqAbs(in_steps / _f32(steps), added_up, 0.003);
    }
    // The shader stops after `most_cells`: no way in a fire's reach is longer. The longest one goes along each axis in
    // proportion to how close the cells' sides lie there, and never comes to two sides at once.
    const near_the_fire: Vec3 = vec3(16.01, 16.02, 16.015);
    const slant: Vec3 = fire_shadow.cells_per_m;
    const slant_length: f32 = sqrt(slant[0] * slant[0] + slant[1] * slant[1] + slant[2] * slant[2]);
    var longest: fire_shadow.Walk =
        fire_shadow.begin(near_the_fire - slant * splat3(reach_m / slant_length), near_the_fire);
    var longest_walked: u32 = 0;
    while (longest.goes_out_at < 1.0) : (longest_walked += 1) {
        longest = fire_shadow.next(longest);
    }
    try expectEqual(@as(u32, 53), longest_walked);
    try expect(most_walked >= 40 and most_walked <= longest_walked);
    try expect(longest_walked < fire_shadow.most_cells);
}

test "light passes the open, dims in leaves, ends in a solid block, and passes beside one" {
    const taken: [highest_sum + 1]u8 = takenBySum();
    const cell_m: f32 = 1.0 / fire_shadow.cells_per_m[0];
    // What is left behind one cell, but for what the ground throws back.
    const behind = struct {
        fn left(taken_a_metre: u8, way_m: f32) f32 {
            const shadow: f32 = fire_shadow.lightLeft(_f32(taken_a_metre) / 255.0 * way_m);
            const deepest: f32 = fire_shadow.lightLeft(1000.0);
            return (shadow - deepest) / (1.0 - deepest);
        }
    }.left;
    try expectEqual(@as(f32, 1.0), fire_shadow.lightLeft(0.0));
    try expectEqual(@as(u8, 0), taken[0]);
    try expectEqual(@as(u8, 255), taken[4 * weight_solid]);
    try expectApproxEqAbs(0.05, behind(taken[4 * weight_leaves], 1.0), 0.005);
    for (1..4) |solid| {
        try expectApproxEqAbs(1.0 - 0.25 * _f32(solid), behind(taken[solid * weight_solid], cell_m), 0.01);
    }
    try expect(behind(taken[4 * weight_solid], cell_m) < 0.01);
}

test "the box holds the whole reach of any fire it will do for" {
    const fire: [3]i32 = .{ -404, 403, 18 };
    var will_do: u32 = 0;
    for (0..13 * 13 * 13) |which| {
        const corner: [3]i32 = cornerFor(.{
            fire[0] + _i32(which % 13) - 6,
            fire[1] + _i32((which / 13) % 13) - 6,
            fire[2] + _i32(which / 169) - 6,
        });
        try expectEqual(0, @mod(corner[0], 2));
        try expectEqual(0, @mod(corner[1], 2));
        if (holdsReachOf(corner, fire)) {
            will_do += 1;
            for (corner, fire) |lowest, at| {
                try expect(at - farthest_reach >= lowest and at + 1 + farthest_reach <= lowest + box_side);
            }
        }
        try expect(holdsReachOf(cornerFor(fire), fire));
    }
    try expect(will_do > 500);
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
            var mixed: u32 = @intCast(which);
            for (0..20000) |_| {
                mixed = (mixed ^ (mixed >> 15)) *% 0x2C1B_3C6D +% 0x9E37_79B9;
                try chunk.setBlock(
                    gpa,
                    @intCast(mixed & 31),
                    @intCast((mixed >> 5) & 31),
                    @intCast((mixed >> 10) & 31),
                    .fromType(@intCast((mixed >> 16) % blocks.count())),
                );
            }
        }
        const blob: []u8 = try chunk.voxels.serializeCompressed(gpa);
        defer gpa.free(blob);
        _ = try world.insertCompressedChunk(pos, blob, false);
    }

    const picture: *Picture = try gpa.create(Picture);
    defer gpa.destroy(picture);
    const taken_by_sum: [highest_sum + 1]u8 = takenBySum();
    const corners = [_][3]i32{
        .{ -48, -48, -48 },
        .{ -96, -32, -32 },
        .{ 0, -64, -97 },
        .{ -34, -86, -9 },
        .{ -94, 30, -63 },
        .{ 4, -30, -25 },
    };
    var sums_seen: [highest_sum + 1]u32 = @splat(0);
    for (corners) |corner| {
        paint(picture, &world, corner);
        var cell: usize = 0;
        while (cell < picture.len) : (cell += 7) {
            const x: usize = cell % cells_wide;
            const y: usize = (cell / cells_wide) % cells_wide;
            const z: usize = cell / (cells_wide * cells_wide);
            var sum: usize = 0;
            for (0..4) |beside| {
                const block: voxel.Block = world.getLoadedBlock(
                    corner[0] + _i32(2 * x + beside % 2),
                    corner[1] + _i32(2 * y + beside / 2),
                    corner[2] + _i32(z),
                ) orelse .air;
                const id: []const u8 = blocks.blockSpec(block.typ).id;
                const lets_all_through: bool = eql(u8, id, "cubyz:air") or eql(u8, id, "cubyz:water") or
                    eql(u8, id, "cubyz:glass") or eql(u8, id, "cubyz:torch");
                const lets_some_through: bool = endsWith(u8, id, "_leaves") or eql(u8, id, "cubyz:berry_bush") or
                    eql(u8, id, "cubyz:fern") or eql(u8, id, "cubyz:reed") or eql(u8, id, "cubyz:oak_fence");
                sum += if (lets_all_through) 0 else if (lets_some_through) 1 else 5;
            }
            sums_seen[sum] += 1;
            try expectEqual(taken_by_sum[sum], picture[texelOf(x, y, z)]);
        }
    }
    // Open cells, all solid ones, and most mixtures.
    var kinds_seen: usize = 0;
    for (sums_seen) |count| {
        kinds_seen += @intFromBool(count > 0);
    }
    try expect(kinds_seen >= 12);
}
