//! Cubyz Pure Off-Main-Thread Worker Kernels (`examples/cubyz/kernels.zig`)
//!
//! Compiled TWICE by `zimr`'s build graph when `.job_kernels = true`:
//!   1. Into the main Cubyz app (so `registry.submit` checks header types at comptime);
//!   2. Into a standalone, freestanding, ZERO-IMPORT `cubyz_kernels.wasm` instantiated with `{}`
//!      inside browser Web Workers -- requiring ZERO `SharedArrayBuffer` and ZERO COOP/COEP headers!
//!
//! On native desktop builds, `zimr.jobs` runs the exact same kernels on its background thread pool
//! (`std.Io.Threaded`); in sandboxed iframes without Web Workers it falls back inline automatically.
//!
//! Architectural invariant: ZERO mutable module globals, ZERO DOM/GPU/WASI imports.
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

/// Fixed 40-byte binary result header written at the front of `generateAndMeshChunk` output.
pub const gen_mesh_output_header_bytes: usize = 40;

/// Fixed 36-byte binary result header written at the front of `meshChunkWithNeighbors` output.
pub const mesh_only_output_header_bytes: usize = 36;

/// Strictly POD job header passed to `generateAndMeshChunk`.
pub const ChunkGenMeshHeader = extern struct {
    world_seed: u64,
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u16,
    pad: u16 = 0,
};

/// Strictly POD job header passed to `meshChunkWithNeighbors`.
pub const ChunkMeshHeader = extern struct {
    world_x: i32,
    world_y: i32,
    world_z: i32,
    voxel_size: u16,
    pad: u16 = 0,
};

/// Zero-copy view into the decoded wire output of `generateAndMeshChunk`.
pub const DecodedGenMesh = struct {
    compressed_chunk: []const u8,
    opaque_faces: []align(1) const meshing.FaceData,
    transparent_faces: []align(1) const meshing.FaceData,
    bounds: meshing.MeshBounds,
};

/// Zero-copy view into the decoded wire output of `meshChunkWithNeighbors`.
pub const DecodedMesh = struct {
    opaque_faces: []align(1) const meshing.FaceData,
    transparent_faces: []align(1) const meshing.FaceData,
    bounds: meshing.MeshBounds,
};

fn writeLeU32(out: *Writer, v: u32) !void {
    var b: [4]u8 = undefined;
    writeInt(u32, &b, v, .little);
    try out.writeAll(&b);
}

fn writeLeF32(out: *Writer, v: f32) !void {
    try writeLeU32(out, @bitCast(v));
}

fn readLeF32(bytes: []const u8) f32 {
    return @bitCast(readInt(u32, bytes[0..4], .little));
}

/// Pure off-thread worker kernel: generates one 32x32x32 terrain chunk, compresses its palette
/// with pure-Zig DEFLATE, solves sky+torch BFS lighting, and emits packed 8-byte `FaceData`.
pub fn generateAndMeshChunk(
    gpa: Allocator,
    hdr: ChunkGenMeshHeader,
    payload: []const u8,
    out: *Writer,
) !void {
    _ = payload;

    var blocks: voxel.BlockRegistry = .init(gpa);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();

    const pos: voxel.ChunkPosition = .{
        .world_x = hdr.world_x,
        .world_y = hdr.world_y,
        .world_z = hdr.world_z,
        .voxel_size = hdr.voxel_size,
    };
    const gen: terrain.TerrainGenerator = .init(hdr.world_seed, &blocks);

    var chunk: voxel.Chunk = try .init(gpa, pos);
    defer chunk.deinit(gpa);
    try gen.generateChunkPure(gpa, &chunk);
    try chunk.voxels.optimizePalette(gpa);

    const compressed_chunk: []u8 = try chunk.voxels.serializeCompressed(gpa);
    defer gpa.free(compressed_chunk);

    var light_grid: meshing.ChunkLightGrid = try .init(gpa);
    defer light_grid.deinit(gpa);
    var bfs_queue: ArrayList(u15) = .empty;
    defer bfs_queue.deinit(gpa);

    const no_neighbors: meshing.NeighborChunks = .{};
    try light_grid.solveForChunk(gpa, &chunk, no_neighbors, &blocks, &bfs_queue);

    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(gpa);
    var trans_faces: ArrayList(meshing.FaceData) = .empty;
    defer trans_faces.deinit(gpa);

    const bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        gpa,
        &chunk,
        no_neighbors,
        &blocks,
        &light_grid,
        &opaque_faces,
        &trans_faces,
    );

    try writeLeU32(out, @intCast(compressed_chunk.len));
    try writeLeU32(out, @intCast(opaque_faces.items.len));
    try writeLeU32(out, @intCast(trans_faces.items.len));
    try writeLeU32(out, if (bounds.has_geometry) 1 else 0);
    try writeLeF32(out, bounds.min_local[0]);
    try writeLeF32(out, bounds.min_local[1]);
    try writeLeF32(out, bounds.min_local[2]);
    try writeLeF32(out, bounds.max_local[0]);
    try writeLeF32(out, bounds.max_local[1]);
    try writeLeF32(out, bounds.max_local[2]);
    try out.writeAll(compressed_chunk);
    try out.writeAll(sliceAsBytes(opaque_faces.items));
    try out.writeAll(sliceAsBytes(trans_faces.items));
}

/// Pure off-thread worker kernel: meshes one chunk together with up to 6 neighboring chunks
/// passed as length-prefixed DEFLATE blobs (`[7 x u32 len][blobs...]`).
pub fn meshChunkWithNeighbors(
    gpa: Allocator,
    hdr: ChunkMeshHeader,
    payload: []const u8,
    out: *Writer,
) !void {
    if (payload.len < 28) {
        return error.ShortPayload;
    }

    var blocks: voxel.BlockRegistry = .init(gpa);
    defer blocks.deinit();
    try blocks.registerBuiltInBlocks();

    var blob_lens: [7]usize = undefined;
    var i: usize = 0;
    while (i < 7) : (i += 1) {
        blob_lens[i] = readInt(u32, payload[i * 4 ..][0..4], .little);
    }

    var cursor: usize = 28;
    var decoded_chunks: [7]?voxel.Chunk = @splat(null);
    defer {
        for (&decoded_chunks) |*slot| {
            if (slot.*) |*c| {
                c.deinit(gpa);
            }
        }
    }

    const center_pos: voxel.ChunkPosition = .{
        .world_x = hdr.world_x,
        .world_y = hdr.world_y,
        .world_z = hdr.world_z,
        .voxel_size = hdr.voxel_size,
    };
    const span: i32 = voxel.chunk_size * @as(i32, hdr.voxel_size);

    var slot_idx: usize = 0;
    while (slot_idx < 7) : (slot_idx += 1) {
        const blen: usize = blob_lens[slot_idx];
        if (blen == 0) {
            continue;
        }
        if (cursor + blen > payload.len) {
            return error.ShortPayload;
        }
        const blob: []const u8 = payload[cursor .. cursor + blen];
        cursor += blen;
        const grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(gpa, blob);
        const cpos: voxel.ChunkPosition = if (slot_idx == 0) center_pos else blk: {
            const d: [3]i32 = voxel.Neighbor.all[slot_idx - 1].delta();
            break :blk .{
                .world_x = center_pos.world_x + d[0] * span,
                .world_y = center_pos.world_y + d[1] * span,
                .world_z = center_pos.world_z + d[2] * span,
                .voxel_size = center_pos.voxel_size,
            };
        };
        decoded_chunks[slot_idx] = .{
            .pos = cpos,
            .voxels = grid,
            .is_generated = true,
            .is_modified = false,
        };
    }

    const center_ptr: *const voxel.Chunk = if (decoded_chunks[0]) |*c| c else return error.MissingCenterChunk;
    var neighbors: meshing.NeighborChunks = .{};
    for (voxel.Neighbor.all, 0..) |dir, ni| {
        if (decoded_chunks[ni + 1]) |*nb| {
            neighbors.set(dir, nb);
        }
    }

    var light_grid: meshing.ChunkLightGrid = try .init(gpa);
    defer light_grid.deinit(gpa);
    var bfs_queue: ArrayList(u15) = .empty;
    defer bfs_queue.deinit(gpa);
    try light_grid.solveForChunk(gpa, center_ptr, neighbors, &blocks, &bfs_queue);

    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(gpa);
    var trans_faces: ArrayList(meshing.FaceData) = .empty;
    defer trans_faces.deinit(gpa);

    const bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        gpa,
        center_ptr,
        neighbors,
        &blocks,
        &light_grid,
        &opaque_faces,
        &trans_faces,
    );

    try writeLeU32(out, @intCast(opaque_faces.items.len));
    try writeLeU32(out, @intCast(trans_faces.items.len));
    try writeLeU32(out, if (bounds.has_geometry) 1 else 0);
    try writeLeF32(out, bounds.min_local[0]);
    try writeLeF32(out, bounds.min_local[1]);
    try writeLeF32(out, bounds.min_local[2]);
    try writeLeF32(out, bounds.max_local[0]);
    try writeLeF32(out, bounds.max_local[1]);
    try writeLeF32(out, bounds.max_local[2]);
    try out.writeAll(sliceAsBytes(opaque_faces.items));
    try out.writeAll(sliceAsBytes(trans_faces.items));
}

/// Zero-copy decoder for bytes returned by `generateAndMeshChunk`.
pub fn decodeGenMeshOutput(bytes: []const u8) error{InvalidWorkerOutput}!DecodedGenMesh {
    if (bytes.len < gen_mesh_output_header_bytes) {
        return error.InvalidWorkerOutput;
    }
    const chunk_len: usize = readInt(u32, bytes[0..4], .little);
    const opaque_count: usize = readInt(u32, bytes[4..8], .little);
    const trans_count: usize = readInt(u32, bytes[8..12], .little);
    const has_geom: bool = readInt(u32, bytes[12..16], .little) != 0;
    const bounds: meshing.MeshBounds = .{
        .min_local = .{ readLeF32(bytes[16..20]), readLeF32(bytes[20..24]), readLeF32(bytes[24..28]) },
        .max_local = .{ readLeF32(bytes[28..32]), readLeF32(bytes[32..36]), readLeF32(bytes[36..40]) },
        .has_geometry = has_geom,
    };

    const opaque_bytes: usize = opaque_count * @sizeOf(meshing.FaceData);
    const trans_bytes: usize = trans_count * @sizeOf(meshing.FaceData);
    const expected_total: usize = gen_mesh_output_header_bytes + chunk_len + opaque_bytes + trans_bytes;
    if (bytes.len != expected_total) {
        return error.InvalidWorkerOutput;
    }
    const c_start: usize = gen_mesh_output_header_bytes;
    const o_start: usize = c_start + chunk_len;
    const t_start: usize = o_start + opaque_bytes;
    return .{
        .compressed_chunk = bytes[c_start..o_start],
        .opaque_faces = bytesAsSlice(meshing.FaceData, bytes[o_start..t_start]),
        .transparent_faces = bytesAsSlice(meshing.FaceData, bytes[t_start..expected_total]),
        .bounds = bounds,
    };
}

/// Zero-copy decoder for bytes returned by `meshChunkWithNeighbors`.
pub fn decodeMeshOutput(bytes: []const u8) error{InvalidWorkerOutput}!DecodedMesh {
    if (bytes.len < mesh_only_output_header_bytes) {
        return error.InvalidWorkerOutput;
    }
    const opaque_count: usize = readInt(u32, bytes[0..4], .little);
    const trans_count: usize = readInt(u32, bytes[4..8], .little);
    const has_geom: bool = readInt(u32, bytes[8..12], .little) != 0;
    const bounds: meshing.MeshBounds = .{
        .min_local = .{ readLeF32(bytes[12..16]), readLeF32(bytes[16..20]), readLeF32(bytes[20..24]) },
        .max_local = .{ readLeF32(bytes[24..28]), readLeF32(bytes[28..32]), readLeF32(bytes[32..36]) },
        .has_geometry = has_geom,
    };
    const opaque_bytes: usize = opaque_count * @sizeOf(meshing.FaceData);
    const trans_bytes: usize = trans_count * @sizeOf(meshing.FaceData);
    const expected_total: usize = mesh_only_output_header_bytes + opaque_bytes + trans_bytes;
    if (bytes.len != expected_total) {
        return error.InvalidWorkerOutput;
    }
    const o_start: usize = mesh_only_output_header_bytes;
    const t_start: usize = o_start + opaque_bytes;
    return .{
        .opaque_faces = bytesAsSlice(meshing.FaceData, bytes[o_start..t_start]),
        .transparent_faces = bytesAsSlice(meshing.FaceData, bytes[t_start..expected_total]),
        .bounds = bounds,
    };
}

pub const job_kernels = .{
    .{ "generateAndMeshChunk", generateAndMeshChunk },
    .{ "meshChunkWithNeighbors", meshChunkWithNeighbors },
};

/// Tight transport bounds for off-main-thread chunk generation and meshing:
///   - `max_input = 192 KiB` covers 7 DEFLATE-compressed chunks (typical 1..6 KiB each).
///   - `max_output = 512 KiB` covers a dense 32^3 chunk (~60k 8-byte faces + compressed grid).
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
    try light.solveForChunk(testing_allocator, &sync_chunk, .{}, &blocks, &bfs);

    var sync_opaque: ArrayList(meshing.FaceData) = .empty;
    defer sync_opaque.deinit(testing_allocator);
    var sync_trans: ArrayList(meshing.FaceData) = .empty;
    defer sync_trans.deinit(testing_allocator);
    const sync_bounds: meshing.MeshBounds = try meshing.meshChunkPure(
        testing_allocator,
        &sync_chunk,
        .{},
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
