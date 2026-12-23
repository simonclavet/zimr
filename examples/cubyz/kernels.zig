//! Pure off-main-thread chunk worker kernels (`examples/cubyz/kernels.zig`).
//!
//! This file is a bit special: `zimr`'s build graph compiles it twice when `.job_kernels = true`:
//!   1. Directly into the main Cubyz app, so `registry.submit` checks header types at compile time.
//!   2. Into a tiny, freestanding, zero-import `cubyz_kernels.wasm` module that browser Web Workers
//!      instantiate with `{}` -- no `SharedArrayBuffer` and no COOP/COEP headers required.
//!
//! On desktop builds, `zimr.jobs` runs the exact same functions on its background thread pool
//! (`std.Io.Threaded`). If a browser environment blocks Web Workers (for example a sandboxed
//! iframe), `zimr.jobs` quietly falls back to running them inline so the game still works.
//!
//! Because these kernels run inside an isolated worker memory space, they stay completely pure:
//! no mutable globals, no DOM/GPU/WASI imports, just bytes in and bytes out.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const z = @import("zimr");
const voxel = @import("voxel.zig");
const terrain = @import("terrain.zig");
const meshing = @import("meshing.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Writer = Io.Writer;
const bytesAsSlice = std.mem.bytesAsSlice;
const readInt = std.mem.readInt;
const sliceAsBytes = std.mem.sliceAsBytes;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Fixed 40-byte little-endian header placed at the start of `generateAndMeshChunk`'s output stream:
/// `[chunk_len, opaque_count, transparent_count, has_geometry, min_xyz (3x f32), max_xyz (3x f32)]`.
pub const gen_mesh_output_header_bytes: usize = 40;

/// Fixed 36-byte little-endian header placed at the start of `meshChunkWithNeighbors`'s output stream:
/// same layout as `gen_mesh_output_header_bytes`, minus `chunk_len` since no voxel grid is returned.
pub const mesh_only_output_header_bytes: usize = 36;

/// Plain-old-data job header sent to `generateAndMeshChunk` by `ClientApp.pumpChunkWorkers` in
/// `cubyz.zig`. Must remain an `extern struct` so it crosses the Web Worker boundary verbatim.
pub const ChunkGenMeshHeader = extern struct {
    world_seed: u64,
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u16,
    pad: u16 = 0,
};

/// Plain-old-data job header sent to `meshChunkWithNeighbors` when remeshing a chunk whose
/// compressed voxel data and up to 6 face neighbors are packed into the job payload.
pub const ChunkMeshHeader = extern struct {
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u16,
    pad: u16 = 0,
};

/// Zero-copy slices pointing straight into the caller's worker result buffer after
/// `decodeGenMeshOutput` validates the wire layout. Valid until the caller reuses that buffer.
pub const DecodedGenMesh = struct {
    compressed_chunk: []const u8,
    opaque_faces: []align(1) const meshing.FaceData,
    transparent_faces: []align(1) const meshing.FaceData,
    bounds: meshing.MeshBounds,
};

/// Zero-copy slices pointing into the worker result buffer for `meshChunkWithNeighbors`.
pub const DecodedMesh = struct {
    opaque_faces: []align(1) const meshing.FaceData,
    transparent_faces: []align(1) const meshing.FaceData,
    bounds: meshing.MeshBounds,
};

/// Little-endian u32 wire helper shared by both worker kernels when writing result headers.
fn writeLeU32(out: *Writer, value: u32) !void {
    var encoded_bytes: [4]u8 = undefined;
    writeInt(u32, &encoded_bytes, value, .little);
    try out.writeAll(&encoded_bytes);
}

/// Little-endian f32 wire helper used for serializing `MeshBounds` coordinates into job outputs.
fn writeLeF32(out: *Writer, value: f32) !void {
    try writeLeU32(out, @bitCast(value));
}

/// Companion to `writeLeF32`, called by `decodeGenMeshOutput` and `decodeMeshOutput` on the main thread.
fn readLeF32(bytes: []const u8) f32 {
    return @bitCast(readInt(u32, bytes[0..4], .little));
}

/// Off-main-thread chunk streaming kernel: builds one 32x32x32 terrain chunk from `world_seed`,
/// compresses its palette with pure-Zig DEFLATE, solves sky + torch BFS light, and emits packed
/// 8-byte `FaceData` arrays for both opaque and transparent passes.
///
/// Called by `ClientApp.pumpChunkWorkers` (in `cubyz.zig`) via `kernels.registry.submit` whenever
/// the player moves into range of unloaded chunks. Doing generation, compression, and initial
/// meshing in a single background trip keeps the main render loop stutter-free; once the chunk
/// lands, the main thread simply inserts the compressed grid, installs the mesh, and re-meshes
/// any already-loaded face neighbors to stitch border seams.
pub fn generateAndMeshChunk(
    gpa: Allocator,
    header: ChunkGenMeshHeader,
    payload: []const u8,
    out: *Writer,
) !void {
    _ = payload;

    var blocks: voxel.BlockRegistry = .init(gpa);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();

    const chunk_pos: voxel.ChunkPosition = .{
        .world_x = header.world_x,
        .world_y = header.world_y,
        .world_z = header.world_z,
        .voxel_size = header.voxel_size,
    };
    const terrain_generator: terrain.TerrainGenerator = .init(header.world_seed, &blocks);

    var chunk: voxel.Chunk = try .init(gpa, chunk_pos);
    defer chunk.deinit(gpa);
    try terrain_generator.generateChunkPure(gpa, &chunk);

    const compressed_chunk: []u8 = try chunk.voxels.serializeCompressed(gpa);
    defer gpa.free(compressed_chunk);

    var light_grid: meshing.ChunkLightGrid = try .init(gpa);
    defer light_grid.deinit(gpa);
    var bfs_queue: ArrayList(u15) = .empty;
    defer bfs_queue.deinit(gpa);
    try bfs_queue.ensureTotalCapacity(gpa, 2048);

    const no_neighbors: meshing.NeighborChunks = .{ .generator = &terrain_generator };
    try light_grid.solveForChunk(gpa, &chunk, no_neighbors, &blocks, &bfs_queue);

    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(gpa);
    try opaque_faces.ensureTotalCapacity(gpa, 4096);
    var transparent_faces: ArrayList(meshing.FaceData) = .empty;
    defer transparent_faces.deinit(gpa);
    try transparent_faces.ensureTotalCapacity(gpa, 512);

    const bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        gpa,
        &chunk,
        no_neighbors,
        &blocks,
        &light_grid,
        &opaque_faces,
        &transparent_faces,
    );

    try writeLeU32(out, @intCast(compressed_chunk.len));
    try writeLeU32(out, @intCast(opaque_faces.items.len));
    try writeLeU32(out, @intCast(transparent_faces.items.len));
    try writeLeU32(out, if (bounds.has_geometry) 1 else 0);
    try writeLeF32(out, bounds.min_local[0]);
    try writeLeF32(out, bounds.min_local[1]);
    try writeLeF32(out, bounds.min_local[2]);
    try writeLeF32(out, bounds.max_local[0]);
    try writeLeF32(out, bounds.max_local[1]);
    try writeLeF32(out, bounds.max_local[2]);
    try out.writeAll(compressed_chunk);
    try out.writeAll(sliceAsBytes(opaque_faces.items));
    try out.writeAll(sliceAsBytes(transparent_faces.items));
}

/// Off-main-thread neighbor-aware remeshing kernel: unpacks a center chunk plus up to 6 optional
/// face neighbors from a length-prefixed payload (`[7 x u32 byte lengths][DEFLATE blobs...]`),
/// runs full cross-border lighting + AO meshing, and streams out the resulting face arrays.
///
/// Useful when a chunk arrives from a multiplayer server or gets edited and we want a worker
/// thread to rebuild its border-culled mesh without touching `ServerWorld` directly.
pub fn meshChunkWithNeighbors(
    gpa: Allocator,
    header: ChunkMeshHeader,
    payload: []const u8,
    out: *Writer,
) !void {
    if (payload.len < 28) {
        return error.ShortPayload;
    }

    var blocks: voxel.BlockRegistry = .init(gpa);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();

    var blob_lengths: [7]usize = undefined;
    var blob_index: usize = 0;
    while (blob_index < 7) : (blob_index += 1) {
        blob_lengths[blob_index] = readInt(u32, payload[blob_index * 4 ..][0..4], .little);
    }

    var cursor: usize = 28;
    var decoded_chunks: [7]?voxel.Chunk = @splat(null);
    defer {
        for (&decoded_chunks) |*slot| {
            if (slot.*) |*chunk| {
                chunk.deinit(gpa);
            }
        }
    }

    const center_pos: voxel.ChunkPosition = .{
        .world_x = header.world_x,
        .world_y = header.world_y,
        .world_z = header.world_z,
        .voxel_size = header.voxel_size,
    };
    const chunk_span: i32 = voxel.chunk_size * @as(i32, header.voxel_size);

    var slot_index: usize = 0;
    while (slot_index < 7) : (slot_index += 1) {
        const blob_byte_len: usize = blob_lengths[slot_index];
        if (blob_byte_len == 0) {
            continue;
        }
        if (blob_byte_len > payload.len - cursor) {
            return error.ShortPayload;
        }
        const blob: []const u8 = payload[cursor .. cursor + blob_byte_len];
        cursor += blob_byte_len;
        const grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(gpa, blob);
        const chunk_pos: voxel.ChunkPosition = if (slot_index == 0) center_pos else blk: {
            const step_delta: [3]i32 = voxel.Neighbor.all[slot_index - 1].delta();
            break :blk .{
                .world_x = center_pos.world_x + step_delta[0] * chunk_span,
                .world_y = center_pos.world_y + step_delta[1] * chunk_span,
                .world_z = center_pos.world_z + step_delta[2] * chunk_span,
                .voxel_size = center_pos.voxel_size,
            };
        };
        decoded_chunks[slot_index] = .{
            .pos = chunk_pos,
            .voxels = grid,
            .is_generated = true,
            .is_modified = false,
        };
    }

    const center_chunk: *const voxel.Chunk = if (decoded_chunks[0]) |*chunk| chunk else return error.MissingCenterChunk;
    var neighbors: meshing.NeighborChunks = .{};
    for (voxel.Neighbor.all, 0..) |direction, neighbor_index| {
        if (decoded_chunks[neighbor_index + 1]) |*neighbor_chunk| {
            neighbors.set(direction, neighbor_chunk);
        }
    }

    var light_grid: meshing.ChunkLightGrid = try .init(gpa);
    defer light_grid.deinit(gpa);
    var bfs_queue: ArrayList(u15) = .empty;
    defer bfs_queue.deinit(gpa);
    try bfs_queue.ensureTotalCapacity(gpa, 2048);
    try light_grid.solveForChunk(gpa, center_chunk, neighbors, &blocks, &bfs_queue);

    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(gpa);
    try opaque_faces.ensureTotalCapacity(gpa, 4096);
    var transparent_faces: ArrayList(meshing.FaceData) = .empty;
    defer transparent_faces.deinit(gpa);
    try transparent_faces.ensureTotalCapacity(gpa, 512);

    const bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        gpa,
        center_chunk,
        neighbors,
        &blocks,
        &light_grid,
        &opaque_faces,
        &transparent_faces,
    );

    try writeLeU32(out, @intCast(opaque_faces.items.len));
    try writeLeU32(out, @intCast(transparent_faces.items.len));
    try writeLeU32(out, if (bounds.has_geometry) 1 else 0);
    try writeLeF32(out, bounds.min_local[0]);
    try writeLeF32(out, bounds.min_local[1]);
    try writeLeF32(out, bounds.min_local[2]);
    try writeLeF32(out, bounds.max_local[0]);
    try writeLeF32(out, bounds.max_local[1]);
    try writeLeF32(out, bounds.max_local[2]);
    try out.writeAll(sliceAsBytes(opaque_faces.items));
    try out.writeAll(sliceAsBytes(transparent_faces.items));
}

/// Overflow-checked helper turning a wire face count into a byte count for the two decoders below.
/// Guards 32-bit wasm32 builds where a bogus count in a corrupt buffer could otherwise wrap `usize`.
fn checkedFaceByteCount(face_count: usize) error{InvalidWorkerOutput}!usize {
    const face_size: usize = @sizeOf(meshing.FaceData);
    const mul_result: struct { usize, u1 } = @mulWithOverflow(face_count, face_size);
    if (mul_result[1] != 0) {
        return error.InvalidWorkerOutput;
    }
    return mul_result[0];
}

/// Overflow-checked offset addition used by `decodeGenMeshOutput` and `decodeMeshOutput`.
fn checkedAddSize(a: usize, b: usize) error{InvalidWorkerOutput}!usize {
    const add_result: struct { usize, u1 } = @addWithOverflow(a, b);
    if (add_result[1] != 0) {
        return error.InvalidWorkerOutput;
    }
    return add_result[0];
}

/// Validate and slice the raw output buffer produced by `generateAndMeshChunk`.
/// Called on the main thread by `ClientApp.pumpChunkWorkers` (in `cubyz.zig`) right after
/// `slot.job.pollInto` reports a completed chunk. Allocates nothing; returns slices directly
/// into `bytes` so the main thread can hand them straight to `ServerWorld` and `MeshStorage`.
pub fn decodeGenMeshOutput(bytes: []const u8) error{InvalidWorkerOutput}!DecodedGenMesh {
    if (bytes.len < gen_mesh_output_header_bytes) {
        return error.InvalidWorkerOutput;
    }
    const chunk_len: usize = readInt(u32, bytes[0..4], .little);
    const opaque_count: usize = readInt(u32, bytes[4..8], .little);
    const transparent_count: usize = readInt(u32, bytes[8..12], .little);
    const has_geometry: bool = readInt(u32, bytes[12..16], .little) != 0;
    const bounds: meshing.MeshBounds = .{
        .min_local = .{ readLeF32(bytes[16..20]), readLeF32(bytes[20..24]), readLeF32(bytes[24..28]) },
        .max_local = .{ readLeF32(bytes[28..32]), readLeF32(bytes[32..36]), readLeF32(bytes[36..40]) },
        .has_geometry = has_geometry,
    };

    const opaque_bytes: usize = try checkedFaceByteCount(opaque_count);
    const transparent_bytes: usize = try checkedFaceByteCount(transparent_count);
    const chunk_data_start: usize = gen_mesh_output_header_bytes;
    const opaque_faces_start: usize = try checkedAddSize(chunk_data_start, chunk_len);
    const transparent_faces_start: usize = try checkedAddSize(opaque_faces_start, opaque_bytes);
    const expected_total: usize = try checkedAddSize(transparent_faces_start, transparent_bytes);
    if (bytes.len != expected_total) {
        return error.InvalidWorkerOutput;
    }
    return .{
        .compressed_chunk = bytes[chunk_data_start..opaque_faces_start],
        .opaque_faces = bytesAsSlice(meshing.FaceData, bytes[opaque_faces_start..transparent_faces_start]),
        .transparent_faces = bytesAsSlice(meshing.FaceData, bytes[transparent_faces_start..expected_total]),
        .bounds = bounds,
    };
}

/// Validate and slice the raw output buffer produced by `meshChunkWithNeighbors`.
/// Zero-copy companion to `decodeGenMeshOutput` for mesh-only worker jobs.
pub fn decodeMeshOutput(bytes: []const u8) error{InvalidWorkerOutput}!DecodedMesh {
    if (bytes.len < mesh_only_output_header_bytes) {
        return error.InvalidWorkerOutput;
    }
    const opaque_count: usize = readInt(u32, bytes[0..4], .little);
    const transparent_count: usize = readInt(u32, bytes[4..8], .little);
    const has_geometry: bool = readInt(u32, bytes[8..12], .little) != 0;
    const bounds: meshing.MeshBounds = .{
        .min_local = .{ readLeF32(bytes[12..16]), readLeF32(bytes[16..20]), readLeF32(bytes[20..24]) },
        .max_local = .{ readLeF32(bytes[24..28]), readLeF32(bytes[28..32]), readLeF32(bytes[32..36]) },
        .has_geometry = has_geometry,
    };
    const opaque_bytes: usize = try checkedFaceByteCount(opaque_count);
    const transparent_bytes: usize = try checkedFaceByteCount(transparent_count);
    const opaque_faces_start: usize = mesh_only_output_header_bytes;
    const transparent_faces_start: usize = try checkedAddSize(opaque_faces_start, opaque_bytes);
    const expected_total: usize = try checkedAddSize(transparent_faces_start, transparent_bytes);
    if (bytes.len != expected_total) {
        return error.InvalidWorkerOutput;
    }
    return .{
        .opaque_faces = bytesAsSlice(meshing.FaceData, bytes[opaque_faces_start..transparent_faces_start]),
        .transparent_faces = bytesAsSlice(meshing.FaceData, bytes[transparent_faces_start..expected_total]),
        .bounds = bounds,
    };
}

/// Export table read by `zimr.jobs.Registry` to generate worker dispatch IDs and WASM exports.
pub const job_kernels = .{
    .{ "generateAndMeshChunk", generateAndMeshChunk },
    .{ "meshChunkWithNeighbors", meshChunkWithNeighbors },
};

/// Compile-time job registry used by `ClientApp.pumpChunkWorkers` to submit chunk jobs.
/// Buffer caps stay intentionally tight so each Web Worker stays lightweight:
///   - `max_input = 192 KiB` easily holds 7 DEFLATE-compressed chunks (usually 1..6 KiB each).
///   - `max_output = 512 KiB` fits even a very noisy 32^3 chunk (~60k 8-byte faces + voxel grid).
pub const registry = z.jobs.Registry(job_kernels, .{
    .max_input = 192 << 10,
    .max_output = 512 << 10,
});

test "kernels: generateAndMeshChunk matches synchronous terrain and meshing bit-for-bit" {
    const hdr: ChunkGenMeshHeader = .{
        .world_seed = 424242,
        .world_x = 0,
        .world_y = 0,
        .world_z = 0,
        .voxel_size = 1,
    };
    var out_buf: [256 << 10]u8 = undefined;
    var writer: Writer = .fixed(&out_buf);
    try generateAndMeshChunk(testing_allocator, hdr, &.{}, &writer);
    const decoded: DecodedGenMesh = try decodeGenMeshOutput(writer.buffered());
    try expect(decoded.compressed_chunk.len > 0);
    try expect(decoded.opaque_faces.len > 0);

    // Compare against direct synchronous generation + meshing.
    var blocks: voxel.BlockRegistry = .init(testing_allocator);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();
    const pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const gen: terrain.TerrainGenerator = .init(424242, &blocks);
    var sync_chunk: voxel.Chunk = try .init(testing_allocator, pos);
    defer sync_chunk.deinit(testing_allocator);
    try gen.generateChunkPure(testing_allocator, &sync_chunk);

    var light: meshing.ChunkLightGrid = try .init(testing_allocator);
    defer light.deinit(testing_allocator);
    var bfs: ArrayList(u15) = .empty;
    defer bfs.deinit(testing_allocator);
    const no_neighbors: meshing.NeighborChunks = .{ .generator = &gen };
    try light.solveForChunk(testing_allocator, &sync_chunk, no_neighbors, &blocks, &bfs);

    var sync_opaque: ArrayList(meshing.FaceData) = .empty;
    defer sync_opaque.deinit(testing_allocator);
    var sync_trans: ArrayList(meshing.FaceData) = .empty;
    defer sync_trans.deinit(testing_allocator);
    const sync_bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        testing_allocator,
        &sync_chunk,
        no_neighbors,
        &blocks,
        &light,
        &sync_opaque,
        &sync_trans,
    );

    try expectEqual(sync_opaque.items.len, decoded.opaque_faces.len);
    try expectEqual(sync_trans.items.len, decoded.transparent_faces.len);
    try expectEqual(sync_bounds.has_geometry, decoded.bounds.has_geometry);
    if (sync_opaque.items.len > 0) {
        try expectEqual(sync_opaque.items[0].word0, decoded.opaque_faces[0].word0);
        try expectEqual(sync_opaque.items[0].word1, decoded.opaque_faces[0].word1);
    }

    // Verify compressed chunk decompresses cleanly and round-trips through meshChunkWithNeighbors.
    var payload_buf: ArrayList(u8) = .empty;
    defer payload_buf.deinit(testing_allocator);
    var len_header: [28]u8 = @splat(0);
    writeInt(u32, len_header[0..4], @intCast(decoded.compressed_chunk.len), .little);
    try payload_buf.appendSlice(testing_allocator, &len_header);
    try payload_buf.appendSlice(testing_allocator, decoded.compressed_chunk);

    var mesh_out_buf: [256 << 10]u8 = undefined;
    var mesh_writer: Writer = .fixed(&mesh_out_buf);
    try meshChunkWithNeighbors(testing_allocator, .{
        .world_x = 0,
        .world_y = 0,
        .world_z = 0,
        .voxel_size = 1,
    }, payload_buf.items, &mesh_writer);
    const mesh_decoded: DecodedMesh = try decodeMeshOutput(mesh_writer.buffered());
    try expectEqual(sync_opaque.items.len, mesh_decoded.opaque_faces.len);
    try expectEqual(sync_trans.items.len, mesh_decoded.transparent_faces.len);
}
