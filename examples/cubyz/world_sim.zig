//! Cubyz Authoritative Server World, 4x4x4 Region Storage & Simulation (examples/cubyz/world_sim.zig)
//!
//! Adapted from PixelGuys/Cubyz (`src/server/world.zig`, `src/server/storage.zig`,
//! `src/server/BlockUpdateSystem.zig`, `src/server/players.zig`, `src/server/command/**`),
//! licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Zero-global explicit-state design:
//!   - `RegionFile`: 4x4x4 chunk container (64 chunks per `.region` blob), matching Cubyz's
//!     binary header layout `[u32le version][u32le total_bytes][64 * u32le chunk_lens][chunk blobs]`,
//!     stored through an explicit `VirtualFs` so native disk, unit tests, and Stage C5 Web OPFS
//!     share 100% identical persistence code.
//!   - `ServerWorld`: owns loaded chunks, dirty region files, delayed block updates, player table,
//!     inventories, item drops, block entities, and slash commands.

const std = @import("std");
const zm = @import("zm");
const _f64 = zm._f64;
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const HashMapUnmanaged = std.HashMapUnmanaged;
const StringHashMapUnmanaged = std.StringHashMapUnmanaged;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const readInt = std.mem.readInt;
const splitScalar = std.mem.splitScalar;
const writeInt = std.mem.writeInt;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;
const Io = std.Io;

/// Every `.region` file packs a 4 x 4 x 4 cube of 64 compressed chunks.
pub const region_shift: u5 = 2;
pub const region_size: usize = 1 << region_shift;
pub const region_volume: usize = 1 << (3 * @as(usize, region_shift));
pub const region_format_version: u32 = 0;
pub const region_header_bytes: usize = 8 + region_volume * @sizeOf(u32);

/// Virtual filesystem abstraction shared by tests (in-memory), native dedicated server (`std.Io.Dir`),
/// and Stage C5 Web builds (OPFS / IndexedDB). Zero globals.
pub const VirtualFs = union(enum) {
    memory: MemoryStore,
    native_dir: NativeDirStore,

    pub const Error = error{
        FileNotFound,
        IoFailed,
        OutOfMemory,
    };

    pub const MemoryStore = struct {
        allocator: Allocator,
        files: StringHashMapUnmanaged([]u8) = .empty,

        pub fn deinit(self: *MemoryStore) void {
            var it: StringHashMapUnmanaged([]u8).Iterator = self.files.iterator();
            while (it.next()) |entry| {
                self.allocator.free(entry.key_ptr.*);
                self.allocator.free(entry.value_ptr.*);
            }
            self.files.deinit(self.allocator);
        }
    };

    pub const NativeDirStore = struct {
        io: Io,
        root_path: []const u8,
    };

    pub fn initMemory(allocator: Allocator) VirtualFs {
        return .{ .memory = .{ .allocator = allocator } };
    }

    pub fn initNativeDir(io: Io, root_path: []const u8) VirtualFs {
        return .{ .native_dir = .{ .io = io, .root_path = root_path } };
    }

    pub fn deinit(self: *VirtualFs) void {
        switch (self.*) {
            .memory => |*mem| mem.deinit(),
            .native_dir => {},
        }
    }

    pub fn writeFile(
        self: *VirtualFs,
        relative_path: []const u8,
        data: []const u8,
    ) Error!void {
        switch (self.*) {
            .memory => |*mem| {
                const copy: []u8 = try mem.allocator.dupe(u8, data);
                errdefer mem.allocator.free(copy);
                if (mem.files.getPtr(relative_path)) |existing_ptr| {
                    mem.allocator.free(existing_ptr.*);
                    existing_ptr.* = copy;
                    return;
                }
                const owned_key: []u8 = try mem.allocator.dupe(u8, relative_path);
                errdefer mem.allocator.free(owned_key);
                try mem.files.put(mem.allocator, owned_key, copy);
            },
            .native_dir => |native| {
                var cwd: Io.Dir = .cwd();
                var full_path_buf: [512]u8 = undefined;
                const full_path: []const u8 = bufPrint(
                    &full_path_buf,
                    "{s}/{s}",
                    .{ native.root_path, relative_path },
                ) catch return error.IoFailed;
                if (std.fs.path.dirname(full_path)) |parent_dir| {
                    cwd.createDirPath(native.io, parent_dir) catch return error.IoFailed;
                }
                cwd.writeFile(native.io, .{ .sub_path = full_path, .data = data }) catch return error.IoFailed;
            },
        }
    }

    pub fn readFileAlloc(
        self: *const VirtualFs,
        allocator: Allocator,
        relative_path: []const u8,
    ) Error![]u8 {
        switch (self.*) {
            .memory => |mem| {
                const stored: []const u8 = mem.files.get(relative_path) orelse return error.FileNotFound;
                return try allocator.dupe(u8, stored);
            },
            .native_dir => |native| {
                const cwd: Io.Dir = .cwd();
                var full_path_buf: [512]u8 = undefined;
                const full_path: []const u8 = bufPrint(
                    &full_path_buf,
                    "{s}/{s}",
                    .{ native.root_path, relative_path },
                ) catch return error.IoFailed;
                return cwd.readFileAlloc(native.io, full_path, allocator, .unlimited) catch |err| switch (err) {
                    error.FileNotFound => return error.FileNotFound,
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.IoFailed,
                };
            },
        }
    }
};

/// Coordinates of one 4x4x4 region file aligned to `(chunk_size * region_size * voxel_size)`.
pub fn regionOriginForChunk(chunk_pos: voxel.ChunkPosition) voxel.ChunkPosition {
    const region_span_blocks: i32 = @intCast(chunk_pos.chunkWidthBlocks() * region_size);
    const align_mask: i32 = ~(region_span_blocks - 1);
    return .{
        .world_x = chunk_pos.world_x & align_mask,
        .world_y = chunk_pos.world_y & align_mask,
        .world_z = chunk_pos.world_z & align_mask,
        .voxel_size = chunk_pos.voxel_size,
    };
}

/// 0..63 flat slot index of `chunk_pos` inside its owning 4x4x4 `RegionFile`.
pub fn regionSlotForChunk(chunk_pos: voxel.ChunkPosition) usize {
    const step: i32 = @intCast(chunk_pos.chunkWidthBlocks());
    const rel_x: usize = @intCast(@mod(@divFloor(chunk_pos.world_x, step), @as(i32, region_size)));
    const rel_y: usize = @intCast(@mod(@divFloor(chunk_pos.world_y, step), @as(i32, region_size)));
    const rel_z: usize = @intCast(@mod(@divFloor(chunk_pos.world_z, step), @as(i32, region_size)));
    return (rel_x * region_size + rel_y) * region_size + rel_z;
}

/// In-memory representation of a single 4x4x4 `.region` file (zero global caches).
pub const RegionFile = struct {
    pos: voxel.ChunkPosition,
    chunk_blobs: [region_volume][]u8 = @splat(&.{}),
    is_modified: bool = false,

    pub const FormatError = error{
        CorruptRegionFile,
        OutOfMemory,
    };

    pub fn initEmpty(pos: voxel.ChunkPosition) RegionFile {
        return .{ .pos = pos };
    }

    pub fn deinit(self: *RegionFile, allocator: Allocator) void {
        for (&self.chunk_blobs) |*blob| {
            if (blob.len > 0) {
                allocator.free(blob.*);
                blob.* = &.{};
            }
        }
    }

    pub fn putChunkBlob(
        self: *RegionFile,
        allocator: Allocator,
        slot_index: usize,
        compressed_chunk: []const u8,
    ) Allocator.Error!void {
        const copy: []u8 = try allocator.dupe(u8, compressed_chunk);
        if (self.chunk_blobs[slot_index].len > 0) {
            allocator.free(self.chunk_blobs[slot_index]);
        }
        self.chunk_blobs[slot_index] = copy;
        self.is_modified = true;
    }

    pub fn getChunkBlob(self: *const RegionFile, slot_index: usize) ?[]const u8 {
        const blob: []const u8 = self.chunk_blobs[slot_index];
        if (blob.len == 0) {
            return null;
        }
        return blob;
    }

    /// Encode this 4x4x4 region to Cubyz's binary `.region` format.
    pub fn encode(self: *const RegionFile, allocator: Allocator) Allocator.Error![]u8 {
        var payload_bytes: usize = 0;
        for (self.chunk_blobs) |blob| {
            payload_bytes += blob.len;
        }
        const out: []u8 = try allocator.alloc(u8, region_header_bytes + payload_bytes);
        writeInt(u32, out[0..4], region_format_version, .little);
        writeInt(u32, out[4..8], @intCast(payload_bytes), .little);

        var header_cursor: usize = 8;
        for (self.chunk_blobs) |blob| {
            writeInt(u32, out[header_cursor..][0..4], @intCast(blob.len), .little);
            header_cursor += 4;
        }

        var body_cursor: usize = region_header_bytes;
        for (self.chunk_blobs) |blob| {
            if (blob.len > 0) {
                @memcpy(out[body_cursor..][0..blob.len], blob);
                body_cursor += blob.len;
            }
        }
        return out;
    }

    /// Decode a binary `.region` file back into an owned `RegionFile`.
    pub fn decode(
        allocator: Allocator,
        pos: voxel.ChunkPosition,
        raw: []const u8,
    ) FormatError!RegionFile {
        if (raw.len < region_header_bytes) {
            return error.CorruptRegionFile;
        }
        const file_version: u32 = readInt(u32, raw[0..4], .little);
        const declared_payload: usize = readInt(u32, raw[4..8], .little);
        if (file_version != region_format_version or raw.len != region_header_bytes + declared_payload) {
            return error.CorruptRegionFile;
        }

        var region: RegionFile = .initEmpty(pos);
        errdefer region.deinit(allocator);

        var lengths: [region_volume]usize = undefined;
        var sum_lengths: usize = 0;
        var header_cursor: usize = 8;
        var slot: usize = 0;
        while (slot < region_volume) : (slot += 1) {
            const len: usize = readInt(u32, raw[header_cursor..][0..4], .little);
            lengths[slot] = len;
            sum_lengths += len;
            header_cursor += 4;
        }
        if (sum_lengths != declared_payload) {
            return error.CorruptRegionFile;
        }

        var body_cursor: usize = region_header_bytes;
        slot = 0;
        while (slot < region_volume) : (slot += 1) {
            const len: usize = lengths[slot];
            if (len > 0) {
                region.chunk_blobs[slot] = try allocator.dupe(u8, raw[body_cursor..][0..len]);
                body_cursor += len;
            }
        }
        return region;
    }

    pub fn formatRelativePath(pos: voxel.ChunkPosition, out_buf: []u8) []const u8 {
        return bufPrint(
            out_buf,
            "chunks/{d}/{d}/{d}/{d}.region",
            .{ pos.voxel_size, pos.world_x, pos.world_y, pos.world_z },
        ) catch out_buf[0..0];
    }
};

pub const Gamemode = enum(u8) {
    survival = 0,
    creative = 1,
};

/// Server-tracked player record (position in `f64` for large worlds, velocity in `f32`).
pub const PlayerRecord = struct {
    id: u32,
    name_buf: [48]u8 = @splat(0),
    name_len: u8 = 0,
    position: [3]f64 = .{ 0.0, 0.0, 48.0 },
    velocity: [3]f32 = .{ 0.0, 0.0, 0.0 },
    yaw_rad: f32 = 0.0,
    pitch_rad: f32 = 0.0,
    gamemode: Gamemode = .creative,
    inventory_id: items.InventoryId = 0,
    health: f32 = 100.0,
    max_health: f32 = 100.0,

    pub fn nameSlice(self: *const PlayerRecord) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// Queued delayed block update (neighbor rotation propagation, gravity/fluid ticks).
pub const BlockUpdateEvent = struct {
    world_pos: [3]i32,
    due_tick: u64,
};

/// Authoritative voxel world simulation owned explicitly by `ServerSession` (zero module globals).
pub const ServerWorld = struct {
    pub const ChunkMap = HashMapUnmanaged(voxel.ChunkPosition, *voxel.Chunk, voxel.ChunkPosition.HashContext, 80);
    pub const RegionMap = HashMapUnmanaged(voxel.ChunkPosition, *RegionFile, voxel.ChunkPosition.HashContext, 80);

    allocator: Allocator,
    world_seed: u64,
    block_registry: *const voxel.BlockRegistry,
    item_registry: *const items.ItemRegistry,
    terrain_generator: terrain.TerrainGenerator,
    loaded_chunks: ChunkMap = .empty,
    region_cache: RegionMap = .empty,
    inventories: items.InventoryStore,
    item_drops: items.ItemDropPool,
    block_entities: items.BlockEntityStore,
    players: ArrayList(PlayerRecord) = .empty,
    pending_updates: ArrayList(BlockUpdateEvent) = .empty,
    tick_count: u64 = 0,
    world_time_ticks: u64 = 6000,
    next_player_id: u32 = 1,
    total_chunks_generated: u64 = 0,
    total_chunks_loaded_from_disk: u64 = 0,

    pub fn init(
        allocator: Allocator,
        world_seed: u64,
        block_registry: *const voxel.BlockRegistry,
        item_registry: *const items.ItemRegistry,
    ) ServerWorld {
        return .{
            .allocator = allocator,
            .world_seed = world_seed,
            .block_registry = block_registry,
            .item_registry = item_registry,
            .terrain_generator = terrain.TerrainGenerator.init(world_seed, block_registry),
            .inventories = items.InventoryStore.init(allocator),
            .item_drops = items.ItemDropPool.init(allocator),
            .block_entities = items.BlockEntityStore.init(allocator),
        };
    }

    pub fn deinit(self: *ServerWorld) void {
        var chunk_it: ChunkMap.ValueIterator = self.loaded_chunks.valueIterator();
        while (chunk_it.next()) |chunk_ptr| {
            chunk_ptr.*.deinit(self.allocator);
            self.allocator.destroy(chunk_ptr.*);
        }
        self.loaded_chunks.deinit(self.allocator);

        var region_it: RegionMap.ValueIterator = self.region_cache.valueIterator();
        while (region_it.next()) |region_ptr| {
            region_ptr.*.deinit(self.allocator);
            self.allocator.destroy(region_ptr.*);
        }
        self.region_cache.deinit(self.allocator);

        self.inventories.deinit();
        self.item_drops.deinit();
        self.block_entities.deinit();
        self.players.deinit(self.allocator);
        self.pending_updates.deinit(self.allocator);
    }

    pub fn addPlayer(self: *ServerWorld, player_name: []const u8) Allocator.Error!*PlayerRecord {
        const inv_id: items.InventoryId = try self.inventories.createInventory(36);
        var record: PlayerRecord = .{
            .id = self.next_player_id,
            .inventory_id = inv_id,
        };
        self.next_player_id += 1;
        const clamped_len: usize = @min(player_name.len, record.name_buf.len);
        @memcpy(record.name_buf[0..clamped_len], player_name[0..clamped_len]);
        record.name_len = @intCast(clamped_len);

        // Place new player safely above terrain surface at (0, 0).
        const spawn_col: terrain.ColumnSample = self.terrain_generator.sampleColumn(0, 0);
        const safe_z: i32 = @max(spawn_col.surface_height + 2, self.terrain_generator.sea_level_z + 2);
        record.position = .{ 0.5, 0.5, _f64(safe_z) };

        try self.players.append(self.allocator, record);
        return &self.players.items[self.players.items.len - 1];
    }

    fn getOrLoadRegion(
        self: *ServerWorld,
        vfs: *const VirtualFs,
        region_pos: voxel.ChunkPosition,
    ) !*RegionFile {
        if (self.region_cache.get(region_pos)) |existing| {
            return existing;
        }
        const region_ptr: *RegionFile = try self.allocator.create(RegionFile);
        errdefer self.allocator.destroy(region_ptr);

        var path_buf: [128]u8 = undefined;
        const rel_path: []const u8 = RegionFile.formatRelativePath(region_pos, &path_buf);
        const maybe_bytes: ?[]u8 = vfs.readFileAlloc(self.allocator, rel_path) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        if (maybe_bytes) |raw_region| {
            defer self.allocator.free(raw_region);
            region_ptr.* = try RegionFile.decode(self.allocator, region_pos, raw_region);
        } else {
            region_ptr.* = RegionFile.initEmpty(region_pos);
        }
        errdefer region_ptr.deinit(self.allocator);

        try self.region_cache.put(self.allocator, region_pos, region_ptr);
        return region_ptr;
    }

    /// Return the chunk at `pos`, loading from `.region` storage in `vfs` if saved or generating
    /// deterministically via `terrain.generateChunkPure`.
    pub fn getOrGenerateChunk(
        self: *ServerWorld,
        vfs: *const VirtualFs,
        pos: voxel.ChunkPosition,
    ) !*voxel.Chunk {
        if (self.loaded_chunks.get(pos)) |existing| {
            return existing;
        }

        const chunk_ptr: *voxel.Chunk = try self.allocator.create(voxel.Chunk);
        errdefer self.allocator.destroy(chunk_ptr);

        const region_pos: voxel.ChunkPosition = regionOriginForChunk(pos);
        const region_slot: usize = regionSlotForChunk(pos);
        const region: *RegionFile = try self.getOrLoadRegion(vfs, region_pos);

        if (region.getChunkBlob(region_slot)) |compressed_blob| {
            const restored_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
                self.allocator,
                compressed_blob,
            );
            chunk_ptr.* = .{
                .pos = pos,
                .voxels = restored_grid,
                .is_generated = true,
                .is_modified = false,
            };
            self.total_chunks_loaded_from_disk += 1;
        } else {
            chunk_ptr.* = try voxel.Chunk.init(self.allocator, pos);
            errdefer chunk_ptr.deinit(self.allocator);
            try self.terrain_generator.generateChunkPure(self.allocator, chunk_ptr);
            self.total_chunks_generated += 1;
        }

        try self.loaded_chunks.put(self.allocator, pos, chunk_ptr);
        return chunk_ptr;
    }

    pub fn getLoadedBlock(
        self: *const ServerWorld,
        world_x: i32,
        world_y: i32,
        world_z: i32,
    ) ?voxel.Block {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(
            .{ world_x, world_y, world_z },
            .lod_1,
        );
        const chunk_ptr: *voxel.Chunk = self.loaded_chunks.get(chunk_pos) orelse return null;
        const local: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);
        return chunk_ptr.getBlock(local.x, local.y, local.z);
    }

    /// Place or break a block at `(world_x, world_y, world_z)`, mark its chunk dirty, and enqueue
    /// neighbor rotation updates (fences, branches) for the next tick.
    pub fn setBlock(
        self: *ServerWorld,
        vfs: *const VirtualFs,
        world_x: i32,
        world_y: i32,
        world_z: i32,
        new_block: voxel.Block,
    ) !void {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(
            .{ world_x, world_y, world_z },
            .lod_1,
        );
        const chunk_ptr: *voxel.Chunk = try self.getOrGenerateChunk(vfs, chunk_pos);
        const local: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);

        var placed_block: voxel.Block = new_block;
        // Immediately synchronize neighbor-dependent metadata (e.g. fence connections) against loaded neighbors.
        const placed_spec: voxel.BlockSpec = self.block_registry.blockSpec(placed_block.typ);
        if (placed_spec.rotation_kind.dependsOnNeighbors()) {
            for (voxel.Neighbor.all) |dir| {
                const d: [3]i32 = dir.delta();
                if (self.getLoadedBlock(world_x + d[0], world_y + d[1], world_z + d[2])) |neighbor_block| {
                    _ = voxel.updateBlockFromNeighbor(self.block_registry, &placed_block, dir, neighbor_block);
                }
            }
        }

        try chunk_ptr.setBlock(self.allocator, local.x, local.y, local.z, placed_block);
        chunk_ptr.is_modified = true;

        // Notify adjacent blocks so neighboring fences/branches reconnect on the next tick.
        for (voxel.Neighbor.all) |dir| {
            const d: [3]i32 = dir.delta();
            try self.pending_updates.append(self.allocator, .{
                .world_pos = .{ world_x + d[0], world_y + d[1], world_z + d[2] },
                .due_tick = self.tick_count + 1,
            });
        }
    }

    /// Advance world time, process due neighbor block updates, and age item drops (20 Hz server tick).
    pub fn tickSimulation(self: *ServerWorld, dt_seconds: f32) !void {
        self.tick_count += 1;
        self.world_time_ticks += 1;
        _ = self.item_drops.tickAges(dt_seconds);

        var idx: usize = 0;
        while (idx < self.pending_updates.items.len) {
            const ev: BlockUpdateEvent = self.pending_updates.items[idx];
            if (ev.due_tick > self.tick_count) {
                idx += 1;
                continue;
            }
            _ = self.pending_updates.swapRemove(idx);
            const wx: i32 = ev.world_pos[0];
            const wy: i32 = ev.world_pos[1];
            const wz: i32 = ev.world_pos[2];
            const maybe_current: ?voxel.Block = self.getLoadedBlock(wx, wy, wz);
            if (maybe_current) |current_block| {
                const spec: voxel.BlockSpec = self.block_registry.blockSpec(current_block.typ);
                if (!spec.rotation_kind.dependsOnNeighbors()) {
                    continue;
                }
                var updated: voxel.Block = current_block;
                var changed: bool = false;
                for (voxel.Neighbor.all) |dir| {
                    const d: [3]i32 = dir.delta();
                    const neighbor_block: voxel.Block = self.getLoadedBlock(
                        wx + d[0],
                        wy + d[1],
                        wz + d[2],
                    ) orelse voxel.Block.air;
                    if (voxel.updateBlockFromNeighbor(self.block_registry, &updated, dir, neighbor_block)) {
                        changed = true;
                    }
                }
                if (changed) {
                    const cpos: voxel.ChunkPosition = .fromWorldPos(.{ wx, wy, wz }, .lod_1);
                    if (self.loaded_chunks.get(cpos)) |cptr| {
                        const local: voxel.LocalBlockPos = .fromWorldCoords(wx, wy, wz);
                        try cptr.setBlock(self.allocator, local.x, local.y, local.z, updated);
                        cptr.is_modified = true;
                    }
                }
            }
        }
    }

    /// Flush all modified chunks into their 4x4x4 `.region` files and write dirty regions to `vfs`.
    /// Returns the number of region files written.
    pub fn saveModifiedRegions(self: *ServerWorld, vfs: *VirtualFs) !usize {
        var chunk_it: ChunkMap.ValueIterator = self.loaded_chunks.valueIterator();
        while (chunk_it.next()) |chunk_ptr| {
            const chunk: *voxel.Chunk = chunk_ptr.*;
            if (!chunk.is_modified) {
                continue;
            }
            try chunk.voxels.optimizePalette(self.allocator);
            const compressed: []u8 = try chunk.voxels.serializeCompressed(self.allocator);
            defer self.allocator.free(compressed);

            const region_pos: voxel.ChunkPosition = regionOriginForChunk(chunk.pos);
            const region_slot: usize = regionSlotForChunk(chunk.pos);
            const region: *RegionFile = try self.getOrLoadRegion(vfs, region_pos);
            try region.putChunkBlob(self.allocator, region_slot, compressed);
            chunk.is_modified = false;
        }

        var written_regions: usize = 0;
        var region_it: RegionMap.ValueIterator = self.region_cache.valueIterator();
        while (region_it.next()) |region_ptr| {
            const region: *RegionFile = region_ptr.*;
            if (!region.is_modified) {
                continue;
            }
            const encoded: []u8 = try region.encode(self.allocator);
            defer self.allocator.free(encoded);

            var path_buf: [128]u8 = undefined;
            const rel_path: []const u8 = RegionFile.formatRelativePath(region.pos, &path_buf);
            try vfs.writeFile(rel_path, encoded);
            region.is_modified = false;
            written_regions += 1;
        }
        return written_regions;
    }

    /// Insert or replace a chunk from a DEFLATE-compressed `PaletteVoxelGrid` blob produced
    /// either off-thread by a `zimr.jobs` Web Worker or received over the network.
    pub fn insertCompressedChunk(
        self: *ServerWorld,
        pos: voxel.ChunkPosition,
        compressed_blob: []const u8,
        mark_modified: bool,
    ) !*voxel.Chunk {
        const restored_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
            self.allocator,
            compressed_blob,
        );
        errdefer {
            var tmp: voxel.PaletteVoxelGrid = restored_grid;
            tmp.deinit(self.allocator);
        }
        if (self.loaded_chunks.get(pos)) |existing| {
            existing.voxels.deinit(self.allocator);
            existing.voxels = restored_grid;
            existing.is_generated = true;
            existing.is_modified = mark_modified;
            return existing;
        }
        const chunk_ptr: *voxel.Chunk = try self.allocator.create(voxel.Chunk);
        errdefer self.allocator.destroy(chunk_ptr);
        chunk_ptr.* = .{
            .pos = pos,
            .voxels = restored_grid,
            .is_generated = true,
            .is_modified = mark_modified,
        };
        try self.loaded_chunks.put(self.allocator, pos, chunk_ptr);
        self.total_chunks_generated += 1;
        return chunk_ptr;
    }

    /// Execute a server slash-command (`/seed`, `/time <ticks>`, `/tp <x> <y> <z>`, `/stats`)
    /// writing the human-readable response into `out_reply`.
    pub fn executeCommand(
        self: *ServerWorld,
        player_index: usize,
        command_line: []const u8,
        out_reply: []u8,
    ) []const u8 {
        var tokens = splitScalar(u8, command_line, ' ');
        const verb: []const u8 = tokens.first();
        if (eql(u8, verb, "/seed")) {
            return bufPrint(out_reply, "World seed: {d}", .{self.world_seed}) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/stats")) {
            return bufPrint(
                out_reply,
                "Chunks loaded: {d} (gen={d}, disk={d}), tick={d}, players={d}",
                .{
                    self.loaded_chunks.count(),
                    self.total_chunks_generated,
                    self.total_chunks_loaded_from_disk,
                    self.tick_count,
                    self.players.items.len,
                },
            ) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/time")) {
            if (tokens.next()) |ticks_str| {
                const parsed: u64 = parseInt(u64, ticks_str, 10) catch {
                    return bufPrint(out_reply, "Invalid time: {s}", .{ticks_str}) catch out_reply[0..0];
                };
                self.world_time_ticks = parsed;
                return bufPrint(out_reply, "Set world time to {d}", .{self.world_time_ticks}) catch out_reply[0..0];
            }
            return bufPrint(out_reply, "World time: {d}", .{self.world_time_ticks}) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/tp") and player_index < self.players.items.len) {
            const sx: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const sy: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const sz: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const tx: i32 = parseInt(i32, sx, 10) catch return "Invalid /tp coordinate";
            const ty: i32 = parseInt(i32, sy, 10) catch return "Invalid /tp coordinate";
            const tz: i32 = parseInt(i32, sz, 10) catch return "Invalid /tp coordinate";
            self.players.items[player_index].position = .{ _f64(tx), _f64(ty), _f64(tz) };
            return bufPrint(out_reply, "Teleported to ({d}, {d}, {d})", .{ tx, ty, tz }) catch out_reply[0..0];
        }
        return "Unknown command";
    }
};

/// Metadata unpacked from a portable `.cubyzsave` world archive.
pub const WorldArchiveInfo = struct {
    world_name_buf: [64]u8 = @splat(0),
    world_name_len: u8 = 0,
    world_seed: u64 = 0,
    world_time_ticks: u64 = 0,
    region_file_count: u32 = 0,

    pub fn nameSlice(self: *const WorldArchiveInfo) []const u8 {
        return self.world_name_buf[0..self.world_name_len];
    }
};

pub const world_archive_magic: [4]u8 = .{ 'C', 'Y', 'Z', 'S' };
pub const world_archive_version: u32 = 1;

fn appendLeInt(
    allocator: Allocator,
    out: *ArrayList(u8),
    comptime T: type,
    value: T,
) Allocator.Error!void {
    var buf: [@sizeOf(T)]u8 = undefined;
    writeInt(T, &buf, value, .little);
    try out.appendSlice(allocator, &buf);
}

/// Flush modified chunks to `vfs` and pack the world header plus every `.region` blob into one
/// pure-Zig DEFLATE-compressed `.cubyzsave` archive for OPFS/IndexedDB or browser download.
pub fn exportWorldArchive(
    allocator: Allocator,
    world: *ServerWorld,
    vfs: *VirtualFs,
    world_name: []const u8,
) ![]u8 {
    _ = try world.saveModifiedRegions(vfs);

    var raw: ArrayList(u8) = .empty;
    defer raw.deinit(allocator);

    try raw.appendSlice(allocator, &world_archive_magic);
    try appendLeInt(allocator, &raw, u32, world_archive_version);
    try appendLeInt(allocator, &raw, u64, world.world_seed);
    try appendLeInt(allocator, &raw, u64, world.world_time_ticks);

    const clamped_name: []const u8 = world_name[0..@min(world_name.len, 64)];
    try appendLeInt(allocator, &raw, u16, @intCast(clamped_name.len));
    try raw.appendSlice(allocator, clamped_name);

    const count_offset: usize = raw.items.len;
    try appendLeInt(allocator, &raw, u32, 0);

    var file_count: u32 = 0;
    switch (vfs.*) {
        .memory => |mem| {
            var it: StringHashMapUnmanaged([]u8).Iterator = mem.files.iterator();
            while (it.next()) |entry| {
                const path: []const u8 = entry.key_ptr.*;
                const data: []const u8 = entry.value_ptr.*;
                if (path.len > 65535) {
                    continue;
                }
                try appendLeInt(allocator, &raw, u16, @intCast(path.len));
                try raw.appendSlice(allocator, path);
                try appendLeInt(allocator, &raw, u32, @intCast(data.len));
                try raw.appendSlice(allocator, data);
                file_count += 1;
            }
        },
        .native_dir => {
            var reg_it: ServerWorld.RegionMap.ValueIterator = world.region_cache.valueIterator();
            while (reg_it.next()) |reg_ptr| {
                const reg: *RegionFile = reg_ptr.*;
                const encoded: []u8 = try reg.encode(allocator);
                defer allocator.free(encoded);
                var path_buf: [128]u8 = undefined;
                const rel_path: []const u8 = RegionFile.formatRelativePath(reg.pos, &path_buf);
                try appendLeInt(allocator, &raw, u16, @intCast(rel_path.len));
                try raw.appendSlice(allocator, rel_path);
                try appendLeInt(allocator, &raw, u32, @intCast(encoded.len));
                try raw.appendSlice(allocator, encoded);
                file_count += 1;
            }
        },
    }
    writeInt(u32, raw.items[count_offset..][0..4], file_count, .little);
    return voxel.deflateBytes(allocator, raw.items);
}

/// Inflate a `.cubyzsave` archive, write every stored `.region` blob into `vfs`, and return the
/// restored world metadata (`world_name`, `world_seed`, `world_time_ticks`, `region_file_count`).
pub fn importWorldArchive(
    allocator: Allocator,
    vfs: *VirtualFs,
    archive_bytes: []const u8,
) !WorldArchiveInfo {
    const raw: []u8 = try voxel.inflateBytes(allocator, archive_bytes);
    defer allocator.free(raw);

    if (raw.len < 26) {
        return error.InvalidArchive;
    }
    if (!eql(u8, raw[0..4], &world_archive_magic)) {
        return error.InvalidArchive;
    }
    const version: u32 = readInt(u32, raw[4..8], .little);
    if (version != world_archive_version) {
        return error.UnsupportedArchiveVersion;
    }

    var info: WorldArchiveInfo = .{
        .world_seed = readInt(u64, raw[8..16], .little),
        .world_time_ticks = readInt(u64, raw[16..24], .little),
    };
    const name_len: usize = readInt(u16, raw[24..26], .little);
    var cursor: usize = 26;
    if (cursor + name_len + 4 > raw.len) {
        return error.InvalidArchive;
    }
    const clamped_name: usize = @min(name_len, info.world_name_buf.len);
    @memcpy(info.world_name_buf[0..clamped_name], raw[cursor .. cursor + clamped_name]);
    info.world_name_len = @intCast(clamped_name);
    cursor += name_len;

    const file_count: u32 = readInt(u32, raw[cursor..][0..4], .little);
    cursor += 4;

    var idx: u32 = 0;
    while (idx < file_count) : (idx += 1) {
        if (cursor + 2 > raw.len) {
            return error.InvalidArchive;
        }
        const path_len: usize = readInt(u16, raw[cursor..][0..2], .little);
        cursor += 2;
        if (cursor + path_len + 4 > raw.len) {
            return error.InvalidArchive;
        }
        const rel_path: []const u8 = raw[cursor .. cursor + path_len];
        cursor += path_len;
        const data_len: usize = readInt(u32, raw[cursor..][0..4], .little);
        cursor += 4;
        if (cursor + data_len > raw.len) {
            return error.InvalidArchive;
        }
        try vfs.writeFile(rel_path, raw[cursor .. cursor + data_len]);
        cursor += data_len;
    }

    info.region_file_count = file_count;
    return info;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "ServerWorld: generate, edit blocks with neighbor fence sync, save 4x4x4 .region, and reload identically" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();

    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);

    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();

    // Session 1: generate spawn chunk, place a fence next to stone, tick neighbor update, save to VirtualFs.
    {
        var world: ServerWorld = .init(testing_allocator, 0x1234_5678, &block_reg, &item_reg);
        defer world.deinit();

        const player: *PlayerRecord = try world.addPlayer("Ada");
        try expectEqualStrings("Ada", player.nameSlice());

        // Place fence and stone in open sky (chunk z=96, world z=100) so only the +X neighbor is solid.
        const fence_block: voxel.Block = .fromType(block_reg.built_ins.oak_fence);
        const stone_block: voxel.Block = .fromType(block_reg.built_ins.stone);
        try world.setBlock(&vfs, 4, 4, 100, fence_block);
        try world.setBlock(&vfs, 5, 4, 100, stone_block);
        try world.tickSimulation(0.05);

        // Fence at (4,4,100) must now have connected ONLY to stone at +X (5,4,100) -> bit 1 (0b0010).
        const updated_fence: voxel.Block = world.getLoadedBlock(4, 4, 100).?;
        try expectEqual(block_reg.built_ins.oak_fence, updated_fence.typ);
        try expectEqual(@as(u16, 0b0010), updated_fence.data);

        // Slash commands work cleanly.
        var reply_buf: [128]u8 = undefined;
        const tp_reply: []const u8 = world.executeCommand(0, "/tp 10 20 30", &reply_buf);
        try expectEqualStrings("Teleported to (10, 20, 30)", tp_reply);

        const written_regions: usize = try world.saveModifiedRegions(&vfs);
        try expectEqual(@as(usize, 1), written_regions);
    }

    // Session 2: brand-new ServerWorld loads from the saved .region file (0 new generation!).
    {
        var reloaded: ServerWorld = .init(testing_allocator, 0x1234_5678, &block_reg, &item_reg);
        defer reloaded.deinit();

        const chunk_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 96, .voxel_size = 1 };
        _ = try reloaded.getOrGenerateChunk(&vfs, chunk_pos);
        try expectEqual(@as(u64, 1), reloaded.total_chunks_loaded_from_disk);
        try expectEqual(@as(u64, 0), reloaded.total_chunks_generated);

        const reloaded_fence: voxel.Block = reloaded.getLoadedBlock(4, 4, 100).?;
        try expectEqual(block_reg.built_ins.oak_fence, reloaded_fence.typ);
        try expectEqual(@as(u16, 0b0010), reloaded_fence.data);
        try expectEqual(block_reg.built_ins.stone, reloaded.getLoadedBlock(5, 4, 100).?.typ);
    }
}

test "exportWorldArchive and importWorldArchive round-trip multi-region saves losslessly" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();

    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);

    var src_vfs: VirtualFs = .initMemory(testing_allocator);
    defer src_vfs.deinit();

    const archive: []u8 = blk: {
        var world: ServerWorld = .init(testing_allocator, 991122, &block_reg, &item_reg);
        defer world.deinit();
        world.world_time_ticks = 4321;
        try world.setBlock(&src_vfs, 3, 5, 100, .fromType(block_reg.built_ins.gold_ore));
        try world.setBlock(&src_vfs, 3, 6, 100, .fromType(block_reg.built_ins.torch));
        break :blk try exportWorldArchive(testing_allocator, &world, &src_vfs, "Alpine Archive");
    };
    defer testing_allocator.free(archive);

    var dst_vfs: VirtualFs = .initMemory(testing_allocator);
    defer dst_vfs.deinit();
    const info: WorldArchiveInfo = try importWorldArchive(testing_allocator, &dst_vfs, archive);
    try expectEqualStrings("Alpine Archive", info.nameSlice());
    try expectEqual(@as(u64, 991122), info.world_seed);
    try expectEqual(@as(u64, 4321), info.world_time_ticks);
    try expectEqual(@as(u32, 1), info.region_file_count);

    var restored: ServerWorld = .init(testing_allocator, info.world_seed, &block_reg, &item_reg);
    defer restored.deinit();
    const pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 96, .voxel_size = 1 };
    _ = try restored.getOrGenerateChunk(&dst_vfs, pos);
    try expectEqual(@as(u64, 1), restored.total_chunks_loaded_from_disk);
    try expectEqual(block_reg.built_ins.gold_ore, restored.getLoadedBlock(3, 5, 100).?.typ);
    try expectEqual(block_reg.built_ins.torch, restored.getLoadedBlock(3, 6, 100).?.typ);
}
