//! A column of untouched land on its way from the seed to the world (`examples/cubyz/column_kernel.zig`).
//!
//! `buildColumn` makes the chunks of a column with their light, their faces and their blocks, and writes them down as
//! one run of bytes; `ColumnReader` reads them. The jobs of `kernels.zig` run it off the main thread, in a web worker's
//! own memory or on a thread, so it is pure: bytes in, bytes out. `land.zig` puts what comes back where it belongs.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Io = std.Io;
const zm = @import("zm");
const voxel = @import("voxel.zig");
const terrain = @import("terrain.zig");
const meshing = @import("meshing.zig");
const items = @import("items.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Writer = Io.Writer;
const _i32 = zm._i32;
const asBytes = std.mem.asBytes;
const bytesAsSlice = std.mem.bytesAsSlice;
const bytesToValue = std.mem.bytesToValue;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const ArenaAllocator = std.heap.ArenaAllocator;

/// Which chunks of a column `buildColumn` is to make. Must remain an `extern struct` so it crosses the
/// Web Worker boundary verbatim.
pub const ColumnHeader = extern struct {
    world_seed: u64,
    world_x: i32,
    world_y: i32,
    /// Layers of chunks that are wanted in any case, in chunks of the column's size from the world's zero: from
    /// `first_layer` up to but not including `past_layer`. The two are equal where none is.
    first_layer: i32 = 0,
    past_layer: i32 = 0,
    voxel_size: u16,
    /// 1 where the layers that show the ground are wanted, too, and all between them and the others. Else 0: then the
    /// ones asked for lie under the ground, where no sun falls.
    with_ground: u16 = 1,
};

/// What `buildColumn` writes first, then for each chunk, from the highest to the lowest, a `ChunkRecord`, its packed
/// blocks, its opaque and its transparent faces. All our targets keep numbers in memory the same way round.
const ColumnRecord = extern struct {
    ground_low: i32,
    ground_high: i32,
};

const ChunkRecord = extern struct {
    world_z: i32,
    packed_len: u32,
    opaque_count: u32,
    transparent_count: u32,
    has_geometry: u32,
    min_local: [3]f32,
    max_local: [3]f32,
    solid_cover: [meshing.cover_cell_count]u8,
};

/// One chunk of a column. The slices point into the bytes that `ColumnReader` reads.
pub const BuiltChunk = struct {
    world_z: i32,
    /// Its blocks as `ServerWorld.insertCompressedChunk` takes them; empty at the coarser levels, whose chunks are only
    /// looked at.
    packed_blocks: []const u8,
    opaque_faces: []align(1) const meshing.FaceData,
    transparent_faces: []align(1) const meshing.FaceData,
    bounds: meshing.MeshBounds,
};

/// Goes through what `buildColumn` wrote, chunk by chunk from the highest to the lowest.
pub const ColumnReader = struct {
    pub const Error = error{InvalidWorkerOutput};

    ground: voxel.GroundSpan,
    rest: []const u8,

    pub fn init(bytes: []const u8) Error!ColumnReader {
        var self: ColumnReader = .{ .ground = undefined, .rest = bytes };
        const record: ColumnRecord = bytesToValue(ColumnRecord, try self.take(@sizeOf(ColumnRecord)));
        self.ground = .{ .low = record.ground_low, .high = record.ground_high };
        return self;
    }

    fn take(self: *ColumnReader, count: usize) Error![]const u8 {
        if (count > self.rest.len) {
            return error.InvalidWorkerOutput;
        }
        defer self.rest = self.rest[count..];
        return self.rest[0..count];
    }

    fn takeFaces(self: *ColumnReader, count: usize) Error![]align(1) const meshing.FaceData {
        // A count that no output can hold must not wrap around on its way to bytes.
        if (count > self.rest.len) {
            return error.InvalidWorkerOutput;
        }
        return bytesAsSlice(meshing.FaceData, try self.take(count * @sizeOf(meshing.FaceData)));
    }

    /// The next chunk below, or null after the last.
    pub fn next(self: *ColumnReader) Error!?BuiltChunk {
        if (self.rest.len == 0) {
            return null;
        }
        const record: ChunkRecord = bytesToValue(ChunkRecord, try self.take(@sizeOf(ChunkRecord)));
        const packed_blocks: []const u8 = try self.take(record.packed_len);
        const opaque_faces: []align(1) const meshing.FaceData = try self.takeFaces(record.opaque_count);
        const transparent_faces: []align(1) const meshing.FaceData = try self.takeFaces(record.transparent_count);
        return .{
            .world_z = record.world_z,
            .packed_blocks = packed_blocks,
            .opaque_faces = opaque_faces,
            .transparent_faces = transparent_faces,
            .bounds = .{
                .min_local = record.min_local,
                .max_local = record.max_local,
                .has_geometry = record.has_geometry != 0,
                .solid_cover = record.solid_cover,
            },
        };
    }
};

/// The most bytes that `buildColumn` writes: they hold the fullest column more than twice over (a test below looks for
/// it).
pub const most_output: usize = 1 << 20;

/// How many layers more than the ground's a column gets where daylight goes on down, into the mouth of a cave.
const most_cave_layers: i32 = 3;

/// Builds a column of untouched land from the seed: the layers of chunks that show its ground, or the ones asked for,
/// each with its light and its faces, as `MeshStorage.rebuildChunk` would make them, and at full detail its blocks.
///
/// Called by `ClientApp.streamLand` (`cubyz.zig`) through `kernels.registry.submit` whenever the player comes near
/// columns that are not there yet, and by `Land.buildAtOnce` where a world opens. A column knows its neighbors' blocks
/// from the seed, so it lands finished, and the main thread has nothing left to do but to copy it.
pub fn buildColumn(
    gpa: Allocator,
    header: ColumnHeader,
    payload: []const u8,
    out: *Writer,
) !void {
    _ = payload;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    const generator: terrain.TerrainGenerator = .init(header.world_seed, &blocks);
    const looks: meshing.BlockLooks = .init(&blocks);
    var look_of_slot: [terrain.terrain_palette_len]u8 = undefined;
    for (generator.palette(), &look_of_slot) |block, *look| {
        look.* = looks.of(block);
    }

    const column_pos: voxel.ChunkPosition =
        .{ .world_x = header.world_x, .world_y = header.world_y, .world_z = 0, .voxel_size = header.voxel_size };
    const plan: *terrain.ColumnPlan = try gpa.create(terrain.ColumnPlan);
    defer gpa.destroy(plan);
    defer plan.deinit(gpa);
    try plan.init(gpa, &generator, column_pos);
    const around: *meshing.ChunkSurroundings = try gpa.create(meshing.ChunkSurroundings);
    defer gpa.destroy(around);
    around.init();
    defer around.deinit(gpa);
    const light: *meshing.ChunkLight = try gpa.create(meshing.ChunkLight);
    defer gpa.destroy(light);
    light.init();
    defer light.deinit(gpa);
    const slots: *[meshing.known_volume]terrain.TerrainSlot =
        try gpa.create([meshing.known_volume]terrain.TerrainSlot);
    defer gpa.destroy(slots);
    const own_slots: *[voxel.chunk_volume]terrain.TerrainSlot =
        try gpa.create([voxel.chunk_volume]terrain.TerrainSlot);
    defer gpa.destroy(own_slots);
    var chunk: voxel.Chunk = try .init(gpa, column_pos);
    defer chunk.deinit(gpa);
    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(gpa);
    try opaque_faces.ensureTotalCapacity(gpa, 4096);
    var transparent_faces: ArrayList(meshing.FaceData) = .empty;
    defer transparent_faces.deinit(gpa);

    const chunk_width: i32 = column_pos.chunkWidthBlocks();
    var first_layer: i32 = header.first_layer;
    var past_layer: i32 = header.past_layer;
    if (header.with_ground != 0) {
        const lowest: i32 = @divFloor(plan.span.low, chunk_width);
        const highest: i32 = @divFloor(plan.span.high, chunk_width);
        const is_more_wanted: bool = first_layer != past_layer;
        first_layer = if (is_more_wanted) @min(first_layer, lowest) else lowest;
        past_layer = if (is_more_wanted) @max(past_layer, highest + 1) else highest + 1;
        // Nothing stands over the highest layer.
        @memset(&around.sun_above, @splat(meshing.whole_light));
    }
    const ground: ColumnRecord = .{ .ground_low = plan.span.low, .ground_high = plan.span.high };
    try out.writeAll(asBytes(&ground));

    const beyond: i32 = meshing.beyond_walls;
    const step: i32 = header.voxel_size;
    const first_x: i32 = @divExact(header.world_x, step) - beyond;
    const first_y: i32 = @divExact(header.world_y, step) - beyond;
    var layer: i32 = past_layer;
    while (layer > first_layer - most_cave_layers) {
        layer -= 1;
        const first_z: i32 = layer * voxel.chunk_size - beyond;
        plan.fillSlots(.{
            .first = .{ first_x, first_y, first_z },
            .past = .{
                first_x + _i32(meshing.known_side),
                first_y + _i32(meshing.known_side),
                first_z + _i32(meshing.known_side),
            },
        }, slots);
        around.takePlanned(header.voxel_size, slots, &look_of_slot);
        try light.solve(gpa, around, &looks);
        const bounds: meshing.MeshBounds =
            try meshing.meshChunk(gpa, around, &looks, light, &opaque_faces, &transparent_faces);

        var packed_blocks: []u8 = &.{};
        defer gpa.free(packed_blocks);
        if (header.voxel_size == 1) {
            const inner: usize = meshing.beyond_walls;
            for (0..voxel.chunk_size) |x| {
                for (0..voxel.chunk_size) |y| {
                    const from: usize = ((x + inner) * meshing.known_side + y + inner) * meshing.known_side + inner;
                    own_slots[(x << 10) | (y << 5) ..][0..voxel.chunk_size].* =
                        slots[from..][0..voxel.chunk_size].*;
                }
            }
            try generator.packChunk(gpa, own_slots, &chunk);
            packed_blocks = try chunk.voxels.serializeCompressed(gpa);
        }

        const record: ChunkRecord = .{
            .world_z = layer * chunk_width,
            .packed_len = @intCast(packed_blocks.len),
            .opaque_count = @intCast(opaque_faces.items.len),
            .transparent_count = @intCast(transparent_faces.items.len),
            .has_geometry = @intFromBool(bounds.has_geometry),
            .min_local = bounds.min_local,
            .max_local = bounds.max_local,
            .solid_cover = bounds.solid_cover,
        };
        try out.writeAll(asBytes(&record));
        try out.writeAll(packed_blocks);
        try out.writeAll(sliceAsBytes(opaque_faces.items));
        try out.writeAll(sliceAsBytes(transparent_faces.items));

        around.sun_above = light.sun_below;
        if (layer <= first_layer and !light.goesOnDown()) {
            break;
        }
    }
}

/// Builds a column on the spot.
fn buildHere(header: ColumnHeader, buffer: []u8) ![]const u8 {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    var writer: Writer = .fixed(buffer);
    try buildColumn(arena_state.allocator(), header, &.{}, &writer);
    return writer.buffered();
}

/// The column of chunks that holds a place in meters.
fn columnAt(place_m: [2]i32, voxel_size: u16) voxel.ChunkPosition {
    return voxel.ChunkPosition.fromWorldPos(
        .{ place_m[0] * voxel.blocks_per_m, place_m[1] * voxel.blocks_per_m, 0 },
        @fromBackingInt(@intCast(@ctz(voxel_size))),
    );
}

const test_seed: u64 = 0x5A17_C0B12;
/// Woods of pines, high land with caves, two of its cliffs, woods of spruces, the shore of the lake at the trailhead,
/// the peak behind it, and a shore thirty kilometers out.
const test_places_m = [_][2]i32{
    .{ -680, -152 },
    .{ -479, 519 },
    .{ -500, 560 },
    .{ -320, 288 },
    .{ 200, 848 },
    .{ -435, -372 },
    .{ -644, -497 },
    .{ -30_011, 29_987 },
};

test "untouched land has the same blocks and faces from the workers as from the main thread" {
    const buffer: []u8 = try testing_allocator.alloc(u8, most_output);
    defer testing_allocator.free(buffer);
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var compared_faces: usize = 0;
    for (test_places_m) |place_m| {
        var world: world_sim.ServerWorld = .init(testing_allocator, test_seed, &blocks, &item_reg);
        defer world.deinit();
        var landed: meshing.MeshStorage = try .init(testing_allocator);
        defer landed.deinit();
        var remade: meshing.MeshStorage = try .init(testing_allocator);
        defer remade.deinit();

        // Three by three columns, all with the layers that any of them has, and one more under them.
        const middle: voxel.ChunkPosition = columnAt(place_m, 1);
        var first_layer: i32 = 1000;
        var past_layer: i32 = -1000;
        for (0..2) |pass| {
            for (0..9) |which| {
                const pos: voxel.ChunkPosition = middle.beside(.{ _i32(which / 3) - 1, _i32(which % 3) - 1, 0 });
                const bytes: []const u8 = try buildHere(.{
                    .world_seed = test_seed,
                    .world_x = pos.world_x,
                    .world_y = pos.world_y,
                    .first_layer = if (pass == 0) 0 else first_layer - 1,
                    .past_layer = if (pass == 0) 0 else past_layer,
                    .voxel_size = 1,
                }, buffer);
                var reader: ColumnReader = try .init(bytes);
                if (pass == 0) {
                    first_layer = @min(first_layer, @divFloor(reader.ground.low, voxel.chunk_size));
                    past_layer = @max(past_layer, @divFloor(reader.ground.high, voxel.chunk_size) + 1);
                    continue;
                }
                try world.grounds.put(testing_allocator, pos, reader.ground);
                while (try reader.next()) |built| {
                    const chunk_pos: voxel.ChunkPosition =
                        .{ .world_x = pos.world_x, .world_y = pos.world_y, .world_z = built.world_z };
                    const chunk: *voxel.Chunk =
                        try world.insertCompressedChunk(chunk_pos, built.packed_blocks, true);
                    _ = try landed.installPrebuiltMesh(
                        chunk_pos,
                        built.bounds,
                        built.opaque_faces,
                        built.transparent_faces,
                    );
                    try landed.noteArrival(&world, chunk);
                }
            }
        }
        // Where nothing was built, no mesh is made twice.
        try expectEqual(0, landed.stale.items.len);

        var layer: i32 = first_layer;
        while (layer < past_layer) : (layer += 1) {
            const pos: voxel.ChunkPosition = middle.beside(.{ 0, 0, layer });
            const expected: *const meshing.ChunkMeshEntry = (try remade.rebuildChunk(&world, pos)).?;
            const found: *const meshing.ChunkMeshEntry = landed.entries.get(pos).?;
            try expect(!expected.waits_for_neighbors);
            try expectEqual(expected.bounds, found.bounds);
            try expectEqualSlices(meshing.FaceData, expected.opaque_faces.items, found.opaque_faces.items);
            try expectEqualSlices(meshing.FaceData, expected.transparent_faces.items, found.transparent_faces.items);
            compared_faces += expected.opaque_faces.items.len;

            var generated: voxel.Chunk = try .init(testing_allocator, pos);
            defer generated.deinit(testing_allocator);
            const ground: voxel.GroundSpan =
                try terrain.generateChunk(&world.terrain_generator, testing_allocator, &generated);
            try expectEqual(ground, world.groundOf(pos).?);
            const landed_chunk: *const voxel.Chunk = world.loaded_chunks.get(pos).?;
            for (0..voxel.chunk_volume) |index| {
                const local: voxel.LocalBlockPos = .fromIndex(@intCast(index));
                try expectEqual(generated.voxels.getBlock(local), landed_chunk.voxels.getBlock(local));
            }
        }
    }
    try expect(compared_faces > 15_000);
}

test "at every level a column covers all of its ground, and no layer is missing" {
    const buffer: []u8 = try testing_allocator.alloc(u8, most_output);
    defer testing_allocator.free(buffer);
    var fullest: usize = 0;
    for ([_]u16{ 1, 2, 4, 8, 16, 32 }) |voxel_size| {
        for (test_places_m) |place_m| {
            for (0..4) |which| {
                const pos: voxel.ChunkPosition =
                    columnAt(place_m, voxel_size).beside(.{ _i32(which / 2), _i32(which % 2), 0 });
                const bytes: []const u8 = try buildHere(.{
                    .world_seed = test_seed,
                    .world_x = pos.world_x,
                    .world_y = pos.world_y,
                    .voxel_size = voxel_size,
                }, buffer);
                fullest = @max(fullest, bytes.len);
                var reader: ColumnReader = try .init(bytes);
                const width: i32 = pos.chunkWidthBlocks();
                var is_covered: [voxel.chunk_size][voxel.chunk_size]bool = @splat(@splat(false));
                var above_z: ?i32 = null;
                while (try reader.next()) |built| {
                    if (above_z) |last_z| {
                        try expectEqual(last_z - width, built.world_z);
                    } else {
                        try expect(built.world_z + width > reader.ground.high);
                    }
                    above_z = built.world_z;
                    try expectEqual(voxel_size == 1, built.packed_blocks.len > 0);
                    for ([_][]align(1) const meshing.FaceData{ built.opaque_faces, built.transparent_faces }) |faces| {
                        for (faces) |face| {
                            if (face.unpackDir() != .up) {
                                continue;
                            }
                            const corner: [3]u5 = face.unpackLocalPos();
                            const size: [2]u5 = face.unpackQuadSize();
                            for (is_covered[corner[0]..][0..size[0]]) |*row| {
                                @memset(row[corner[1]..][0..size[1]], true);
                            }
                        }
                    }
                }
                try expect(above_z.? <= reader.ground.low);
                for (is_covered) |row| {
                    for (row) |covered| {
                        try expect(covered);
                    }
                }
            }
        }
    }
    try expect(2 * fullest < most_output);
}

test "layers under the ground come alone when asked for, and dark" {
    const buffer: []u8 = try testing_allocator.alloc(u8, most_output);
    defer testing_allocator.free(buffer);
    const pos: voxel.ChunkPosition = columnAt(.{ -479, 519 }, 1);
    const whole: ColumnReader = try .init(try buildHere(.{
        .world_seed = test_seed,
        .world_x = pos.world_x,
        .world_y = pos.world_y,
        .voxel_size = 1,
    }, buffer));
    const lowest: i32 = @divFloor(whole.ground.low, voxel.chunk_size);
    var reader: ColumnReader = try .init(try buildHere(.{
        .world_seed = test_seed,
        .world_x = pos.world_x,
        .world_y = pos.world_y,
        .first_layer = lowest - 6,
        .past_layer = lowest - 3,
        .voxel_size = 1,
        .with_ground = 0,
    }, buffer));
    var faces: usize = 0;
    for ([_]i32{ 4, 5, 6 }) |layers_down| {
        const built: BuiltChunk = (try reader.next()).?;
        try expectEqual((lowest - layers_down) * voxel.chunk_size, built.world_z);
        for (built.opaque_faces) |face| {
            try expectEqual(0, face.unpackSkyLight());
        }
        faces += built.opaque_faces.len;
    }
    try expectEqual(null, try reader.next());
    try expect(faces > 0);
}

test "a column that was cut short is refused" {
    const buffer: []u8 = try testing_allocator.alloc(u8, most_output);
    defer testing_allocator.free(buffer);
    const pos: voxel.ChunkPosition = columnAt(.{ -320, 288 }, 4);
    const bytes: []const u8 = try buildHere(.{
        .world_seed = test_seed,
        .world_x = pos.world_x,
        .world_y = pos.world_y,
        .voxel_size = 4,
    }, buffer);
    for ([_]usize{ 0, 7, 8 + 20, 8 + @sizeOf(ChunkRecord) + 3, bytes.len - 1 }) |len| {
        var reader: ColumnReader = ColumnReader.init(bytes[0..len]) catch {
            try expect(len < 8);
            continue;
        };
        var is_refused: bool = false;
        while (!is_refused) {
            const chunk: ?BuiltChunk = reader.next() catch |err| {
                try expectEqual(error.InvalidWorkerOutput, err);
                is_refused = true;
                continue;
            };
            try expect(chunk != null);
        }
    }
}
