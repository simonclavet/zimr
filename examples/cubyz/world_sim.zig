//! Authoritative voxel world state, 4x4x4 region storage, and simulation (`examples/cubyz/world_sim.zig`).
//!
//! Adapted from PixelGuys/Cubyz (`src/server/world.zig`, `src/server/storage.zig`,
//! `src/server/BlockUpdateSystem.zig`, `src/server/players.zig`, `src/server/command/**`),
//! licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//!
//! Think of this file as the single source of truth for a running world -- both inside the
//! headless `cubyz-server` executable and inside single-player / local sessions hosted by
//! `cubyz.zig`. Everything lives in explicit structs owned by `ServerSession`, with zero
//! module-level mutable globals:
//!   - `VirtualFs` hides whether saves live in RAM (tests and Web sessions), on local disk
//!     (`cubyz-server --save-dir`), or packed into `.cubyzsave` archives for browser OPFS.
//!   - `RegionFile` bundles a 4x4x4 cube of 64 compressed chunks into one `.region` blob using
//!     Cubyz's header layout `[u32le version][u32le total_bytes][64 * u32le lens][chunk blobs]`.
//!   - `ServerWorld` owns the loaded chunk map, region cache, delayed neighbor block updates,
//!     player list, inventories, item drops, block entities, and slash commands.

const std = @import("std");
const zm = @import("zm");
const _f64 = zm._f64;
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const readInt = std.mem.readInt;
const tokenizeAny = std.mem.tokenizeAny;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;
const Io = std.Io;

/// Every `.region` file packs a 4 x 4 x 4 cube of 64 compressed chunks so disk and archive
/// saves stay compact instead of creating thousands of tiny per-chunk files.
pub const region_shift: u5 = 2;
pub const region_size: usize = 1 << region_shift;
pub const region_volume: usize = 1 << (3 * @as(usize, region_shift));
pub const region_format_version: u32 = 0;
pub const region_header_bytes: usize = 8 + region_volume * @sizeOf(u32);

/// Minimal virtual filesystem passed into `ServerWorld` persistence calls.
/// Unit tests and WebAssembly client sessions use `.memory` (later serialized to browser OPFS or
/// downloaded as a `.cubyzsave`), while `cubyz-server --save-dir` uses `.native_dir` on real disk.
pub const VirtualFs = union(enum) {
    memory: MemoryStore,
    native_dir: NativeDirStore,

    pub const Error = error{
        FileNotFound,
        IoFailed,
        OutOfMemory,
    };

    /// Heap-backed in-memory key/value file map used by unit tests and browser sessions.
    pub const MemoryStore = struct {
        allocator: Allocator,
        files: std.hash_map.String([]u8) = .empty,

        pub fn deinit(self: *MemoryStore) void {
            var it: std.hash_map.String([]u8).Iterator = self.files.iterator();
            while (it.next()) |entry| {
                self.allocator.free(entry.key_ptr.*);
                self.allocator.free(entry.value_ptr.*);
            }
            self.files.deinit(self.allocator);
        }
    };

    /// Thin handle to a real host directory used by the dedicated server when `--save-dir` is given.
    pub const NativeDirStore = struct {
        io: Io,
        root_path: []const u8,
    };

    /// Create an empty in-memory VFS. Called by `ServerSession.init` (`cubyz.zig`) when no disk
    /// save directory is provided, and by `pollOpfsAndUserfileImports` when importing a save archive.
    pub fn initMemory(allocator: Allocator) VirtualFs {
        return .{ .memory = .{ .allocator = allocator } };
    }

    /// Point the VFS at a real filesystem folder on disk. Called by `ServerSession.init` (`cubyz.zig`)
    /// when `cubyz-server` is launched with `--save-dir`.
    pub fn initNativeDir(io: Io, root_path: []const u8) VirtualFs {
        return .{ .native_dir = .{ .io = io, .root_path = root_path } };
    }

    /// Release all in-memory file buffers (no-op for `.native_dir`). Called by `ServerSession.deinit`.
    pub fn deinit(self: *VirtualFs) void {
        switch (self.*) {
            .memory => |*mem| mem.deinit(),
            .native_dir => {},
        }
    }

    /// Create or overwrite a file at `relative_path` (creating parent directories on disk if needed).
    /// Called by `ServerWorld.saveModifiedRegions` and `importWorldArchive`.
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

    /// Read a whole file into a caller-owned slice, returning `error.FileNotFound` if absent.
    /// Called by `ServerWorld.loadExistingRegion` when checking whether a chunk was previously saved.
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

/// Snap a chunk's world origin down to the corner of its enclosing 4x4x4 `.region` file
/// (aligned to `chunk_size * region_size * voxel_size` blocks).
/// Called by `ServerWorld.getOrGenerateChunk` and `ServerWorld.saveModifiedRegions`.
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

/// Map a chunk position to its `0..63` flat slot index inside its owning 4x4x4 `RegionFile`.
/// Uses `@divFloor` + `@mod` so negative world coordinates land cleanly in `0..3` along each axis.
pub fn regionSlotForChunk(chunk_pos: voxel.ChunkPosition) usize {
    const step: i32 = @intCast(chunk_pos.chunkWidthBlocks());
    const rel_x: usize = @intCast(@mod(@divFloor(chunk_pos.world_x, step), @as(i32, region_size)));
    const rel_y: usize = @intCast(@mod(@divFloor(chunk_pos.world_y, step), @as(i32, region_size)));
    const rel_z: usize = @intCast(@mod(@divFloor(chunk_pos.world_z, step), @as(i32, region_size)));
    return (rel_x * region_size + rel_y) * region_size + rel_z;
}

/// In-memory view of one 4x4x4 `.region` file holding up to 64 DEFLATE-compressed chunks.
/// Cached inside `ServerWorld.region_cache` whenever a region is read from disk or written to.
pub const RegionFile = struct {
    pos: voxel.ChunkPosition,
    chunk_blobs: [region_volume][]u8 = @splat(&.{}),
    is_modified: bool = false,

    pub const FormatError = error{
        CorruptRegionFile,
        OutOfMemory,
    };

    /// Create an empty region container with no populated chunk slots yet.
    pub fn initEmpty(pos: voxel.ChunkPosition) RegionFile {
        return .{ .pos = pos };
    }

    /// Free every stored compressed chunk blob inside this region.
    pub fn deinit(self: *RegionFile, allocator: Allocator) void {
        for (&self.chunk_blobs) |*blob| {
            if (blob.len > 0) {
                allocator.free(blob.*);
                blob.* = &.{};
            }
        }
    }

    /// Store or replace one compressed chunk blob at `slot_index` (`0..63`) and flag the region dirty.
    /// Called by `ServerWorld.saveModifiedRegions` while flushing edited chunks.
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

    /// Return the stored compressed chunk bytes for `slot_index`, or null if that slot was never saved.
    /// Called by `ServerWorld.getOrGenerateChunk` before falling back to procedural terrain generation.
    pub fn getChunkBlob(self: *const RegionFile, slot_index: usize) ?[]const u8 {
        const blob: []const u8 = self.chunk_blobs[slot_index];
        if (blob.len == 0) {
            return null;
        }
        return blob;
    }

    /// Serialize this 4x4x4 region into Cubyz's binary `.region` format for `VirtualFs.writeFile`.
    /// Called by `ServerWorld.saveModifiedRegions` and `exportWorldArchive`.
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

    /// Validate and unpack a raw `.region` byte buffer back into an owned `RegionFile`.
    /// Rejects truncated files, mismatched format versions, or slot lengths that do not sum
    /// cleanly to the declared payload size. Called by `ServerWorld.loadExistingRegion`.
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

    /// Format the canonical relative path `chunks/<voxel_size>/<x>/<y>/<z>.region` for VFS lookup.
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

/// Server-tracked state for one connected (or local) player.
/// Position stays in `f64` so worlds millions of blocks wide never suffer float32 jitter.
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

    /// Return the player's UTF-8 display name as a slice into `name_buf`.
    pub fn nameSlice(self: *const PlayerRecord) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// One delayed block update scheduled for a future simulation tick (for example, re-evaluating
/// fence arm connections after an adjacent block is placed or mined).
pub const BlockUpdateEvent = struct {
    world_pos: [3]i32,
    due_tick: u64,
};

/// Authoritative voxel world state owned by `ServerSession` (`cubyz.zig`).
/// Shared directly between the dedicated server, local single-player sessions, the physics
/// voxel-grid callback (`physics.zig`), chunk meshing (`meshing.zig`), and UI (`game_ui.zig`).
pub const ServerWorld = struct {
    pub const ChunkMap = std.hash_map.Custom(voxel.ChunkPosition, *voxel.Chunk, voxel.ChunkPosition.HashContext, 80);
    pub const RegionMap = std.hash_map.Custom(voxel.ChunkPosition, *RegionFile, voxel.ChunkPosition.HashContext, 80);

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

    /// Initialize an empty world bound to immutable `block_registry` and `item_registry` pointers.
    /// Called by `ServerSession.init` in `cubyz.zig` and across unit tests.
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

    /// Destroy every loaded chunk, cached region file, inventory, drop, block entity, and player list.
    /// Called by `ServerSession.deinit` when returning to title or exiting the server.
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

    /// Create a 36-slot inventory, spawn a player above the surface at `(0, 0)`, and append them.
    /// Called by `ClientApp.launchSessionWithWorld` (`cubyz.zig`) for local play and by
    /// `AuthenticatedSession.processClientAuthAndBuildWelcome` (`net_protocol.zig`) when a remote
    /// client finishes the cryptographic handshake.
    pub fn addPlayer(self: *ServerWorld, player_name: []const u8) Allocator.Error!*PlayerRecord {
        const inventory_id: items.InventoryId = try self.inventories.createInventory(36);
        errdefer self.inventories.destroyInventory(inventory_id);

        var record: PlayerRecord = .{
            .id = self.next_player_id,
            .inventory_id = inventory_id,
        };
        const clamped_len: usize = @min(player_name.len, record.name_buf.len);
        @memcpy(record.name_buf[0..clamped_len], player_name[0..clamped_len]);
        record.name_len = @intCast(clamped_len);

        // Place new player safely above terrain surface at (0, 0).
        const spawn_column: terrain.ColumnSample = self.terrain_generator.sampleColumn(0, 0);
        const safe_z: i32 = @max(spawn_column.surface_height + 2, self.terrain_generator.sea_level_z + 2);
        record.position = .{ 0.5, 0.5, _f64(safe_z) };

        try self.players.append(self.allocator, record);
        self.next_player_id += 1;
        return &self.players.items[self.players.items.len - 1];
    }

    /// Remove a player by ID and recycle their inventory slots.
    /// Called via `defer` inside `net_protocol.serveWebSocketPeer` whenever a network peer disconnects
    /// so long-running dedicated servers never leak player slots or inventories.
    pub fn removePlayer(self: *ServerWorld, player_id: u32) void {
        var player_index: usize = 0;
        while (player_index < self.players.items.len) : (player_index += 1) {
            if (self.players.items[player_index].id == player_id) {
                const removed: PlayerRecord = self.players.swapRemove(player_index);
                self.inventories.destroyInventory(removed.inventory_id);
                return;
            }
        }
    }

    /// Load an already-saved `.region` file into `region_cache` if it exists in `virtual_fs`.
    /// Unlike `getOrCreateRegion`, returns `null` on `FileNotFound` without caching an empty shell,
    /// so exploring fresh terrain never bloats `region_cache` with untouched regions.
    fn loadExistingRegion(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        region_pos: voxel.ChunkPosition,
    ) !?*RegionFile {
        if (self.region_cache.get(region_pos)) |existing| {
            return existing;
        }
        var path_buf: [128]u8 = undefined;
        const relative_path: []const u8 = RegionFile.formatRelativePath(region_pos, &path_buf);
        const raw_region: []u8 = virtual_fs.readFileAlloc(self.allocator, relative_path) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
        defer self.allocator.free(raw_region);

        const region_ptr: *RegionFile = try self.allocator.create(RegionFile);
        errdefer self.allocator.destroy(region_ptr);
        region_ptr.* = try RegionFile.decode(self.allocator, region_pos, raw_region);
        errdefer region_ptr.deinit(self.allocator);

        try self.region_cache.put(self.allocator, region_pos, region_ptr);
        return region_ptr;
    }

    /// Load an existing `.region` file or create a fresh empty one in `region_cache` ready for writes.
    /// Called exclusively by `saveModifiedRegions` when we actually have modified chunks to flush.
    fn getOrCreateRegion(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        region_pos: voxel.ChunkPosition,
    ) !*RegionFile {
        if (try self.loadExistingRegion(virtual_fs, region_pos)) |existing| {
            return existing;
        }
        const region_ptr: *RegionFile = try self.allocator.create(RegionFile);
        errdefer self.allocator.destroy(region_ptr);
        region_ptr.* = RegionFile.initEmpty(region_pos);
        errdefer region_ptr.deinit(self.allocator);

        try self.region_cache.put(self.allocator, region_pos, region_ptr);
        return region_ptr;
    }

    /// Return the chunk at `chunk_pos`: hit RAM cache first, then check saved `.region` storage in
    /// `virtual_fs`, and finally generate deterministically from `world_seed` via `terrain_generator`.
    /// Called by `ClientApp.generateSpawnRing` (`cubyz.zig`), `setBlock`, and `handleServerGameplayFrame`
    /// (`net_protocol.zig`) whenever a remote client requests a chunk.
    pub fn getOrGenerateChunk(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        chunk_pos: voxel.ChunkPosition,
    ) !*voxel.Chunk {
        if (self.loaded_chunks.get(chunk_pos)) |existing| {
            return existing;
        }

        const chunk_ptr: *voxel.Chunk = try self.allocator.create(voxel.Chunk);
        errdefer self.allocator.destroy(chunk_ptr);

        const region_pos: voxel.ChunkPosition = regionOriginForChunk(chunk_pos);
        const region_slot: usize = regionSlotForChunk(chunk_pos);
        const maybe_region: ?*RegionFile = try self.loadExistingRegion(virtual_fs, region_pos);

        var loaded_from_disk: bool = false;
        if (maybe_region) |region| {
            if (region.getChunkBlob(region_slot)) |compressed_blob| {
                const restored_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
                    self.allocator,
                    compressed_blob,
                );
                chunk_ptr.* = .{
                    .pos = chunk_pos,
                    .voxels = restored_grid,
                    .is_generated = true,
                    .is_modified = false,
                };
                loaded_from_disk = true;
            }
        }
        if (!loaded_from_disk) {
            chunk_ptr.* = try voxel.Chunk.init(self.allocator, chunk_pos);
            errdefer chunk_ptr.deinit(self.allocator);
            try self.terrain_generator.generateChunkPure(self.allocator, chunk_ptr);
        }
        errdefer chunk_ptr.deinit(self.allocator);

        try self.loaded_chunks.put(self.allocator, chunk_pos, chunk_ptr);
        if (loaded_from_disk) {
            self.total_chunks_loaded_from_disk += 1;
        } else {
            self.total_chunks_generated += 1;
        }
        return chunk_ptr;
    }

    /// Fast read-only lookup of one block at full-detail (`lod_1`), returning null if its chunk is
    /// not currently loaded in RAM. Used everywhere by physics (`physics.zig`), mob/particle ground
    /// probes (`entities_fx.zig`), raycasting, and neighbor update checks.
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
        const local_pos: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);
        return chunk_ptr.getBlock(local_pos.x, local_pos.y, local_pos.z);
    }

    /// Place or break a block at `(world_x, world_y, world_z)`.
    /// Called by player mining/placing (`cubyz.zig`), `buildSpawnShowcase`, and incoming multiplayer
    /// `.block_update` packets (`net_protocol.zig`). Beyond writing the voxel, this also:
    ///   1. Clears any orphaned block entity (like a sign) if the block type changed.
    ///   2. Immediately computes neighbor-dependent rotation bits (like fence rails) on the new block.
    ///   3. Schedules a next-tick update only for adjacent blocks that actually care about neighbors.
    pub fn setBlock(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        world_x: i32,
        world_y: i32,
        world_z: i32,
        new_block: voxel.Block,
    ) !void {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(
            .{ world_x, world_y, world_z },
            .lod_1,
        );
        const chunk_ptr: *voxel.Chunk = try self.getOrGenerateChunk(virtual_fs, chunk_pos);
        const local_pos: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);

        const previous_block: voxel.Block = chunk_ptr.getBlock(local_pos.x, local_pos.y, local_pos.z);
        if (previous_block.typ != new_block.typ) {
            _ = self.block_entities.remove(.{ world_x, world_y, world_z });
        }

        var placed_block: voxel.Block = new_block;
        // Immediately synchronize neighbor-dependent metadata (e.g. fence connections) against loaded neighbors.
        const placed_spec: voxel.BlockSpec = self.block_registry.blockSpec(placed_block.typ);
        if (placed_spec.rotation_kind.dependsOnNeighbors()) {
            for (voxel.Neighbor.all) |neighbor_direction| {
                const neighbor_delta: [3]i32 = neighbor_direction.delta();
                const maybe_neighbor: ?voxel.Block = self.getLoadedBlock(
                    world_x + neighbor_delta[0],
                    world_y + neighbor_delta[1],
                    world_z + neighbor_delta[2],
                );
                if (maybe_neighbor) |neighbor_block| {
                    _ = voxel.updateBlockFromNeighbor(
                        self.block_registry,
                        &placed_block,
                        neighbor_direction,
                        neighbor_block,
                    );
                }
            }
        }

        try chunk_ptr.setBlock(self.allocator, local_pos.x, local_pos.y, local_pos.z, placed_block);
        chunk_ptr.is_modified = true;

        // Notify only adjacent blocks whose rotation actually depends on neighbors.
        for (voxel.Neighbor.all) |neighbor_direction| {
            const neighbor_delta: [3]i32 = neighbor_direction.delta();
            const nx: i32 = world_x + neighbor_delta[0];
            const ny: i32 = world_y + neighbor_delta[1];
            const nz: i32 = world_z + neighbor_delta[2];
            if (self.getLoadedBlock(nx, ny, nz)) |neighbor_block| {
                if (self.block_registry.blockSpec(neighbor_block.typ).rotation_kind.dependsOnNeighbors()) {
                    try self.pending_updates.append(self.allocator, .{
                        .world_pos = .{ nx, ny, nz },
                        .due_tick = self.tick_count + 1,
                    });
                }
            }
        }
    }

    /// Run one 20 Hz world simulation step: advance world time, expire old item drops, and resolve
    /// queued neighbor updates (like fences snapping onto newly placed walls).
    /// Called on a fixed 50 ms accumulator by `ClientApp.updateFrame` (`cubyz.zig`) and by the
    /// headless smoke harness (`runHeadlessSmoke`).
    pub fn tickSimulation(self: *ServerWorld, dt_seconds: f32) !void {
        self.tick_count += 1;
        self.world_time_ticks += 1;
        _ = self.item_drops.tickAges(dt_seconds);

        var update_index: usize = 0;
        while (update_index < self.pending_updates.items.len) {
            const update_event: BlockUpdateEvent = self.pending_updates.items[update_index];
            if (update_event.due_tick > self.tick_count) {
                update_index += 1;
                continue;
            }
            _ = self.pending_updates.swapRemove(update_index);
            const world_x: i32 = update_event.world_pos[0];
            const world_y: i32 = update_event.world_pos[1];
            const world_z: i32 = update_event.world_pos[2];
            const chunk_pos: voxel.ChunkPosition = .fromWorldPos(.{ world_x, world_y, world_z }, .lod_1);
            const chunk_ptr: *voxel.Chunk = self.loaded_chunks.get(chunk_pos) orelse continue;
            const local_pos: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);
            const current_block: voxel.Block = chunk_ptr.getBlock(local_pos.x, local_pos.y, local_pos.z);
            const block_spec: voxel.BlockSpec = self.block_registry.blockSpec(current_block.typ);
            if (!block_spec.rotation_kind.dependsOnNeighbors()) {
                continue;
            }

            var updated_block: voxel.Block = current_block;
            var changed: bool = false;
            for (voxel.Neighbor.all) |neighbor_direction| {
                const step: voxel.LocalBlockPos.NeighborStep = local_pos.neighbor(neighbor_direction);
                const maybe_neighbor: ?voxel.Block = if (!step.crossed_chunk_border)
                    chunk_ptr.getBlock(step.pos.x, step.pos.y, step.pos.z)
                else blk: {
                    const neighbor_delta: [3]i32 = neighbor_direction.delta();
                    break :blk self.getLoadedBlock(
                        world_x + neighbor_delta[0],
                        world_y + neighbor_delta[1],
                        world_z + neighbor_delta[2],
                    );
                };
                // Skip unloaded neighbor chunks so fence arms never break along unloaded borders.
                if (maybe_neighbor) |neighbor_block| {
                    if (voxel.updateBlockFromNeighbor(
                        self.block_registry,
                        &updated_block,
                        neighbor_direction,
                        neighbor_block,
                    )) {
                        changed = true;
                    }
                }
            }
            if (changed) {
                try chunk_ptr.setBlock(self.allocator, local_pos.x, local_pos.y, local_pos.z, updated_block);
                chunk_ptr.is_modified = true;
            }
        }
    }

    /// Compact and compress every modified chunk into its owning 4x4x4 `.region` file and flush
    /// all dirty regions to `virtual_fs`. Returns how many `.region` files were written.
    /// Called by `exportWorldArchive` (on manual Save/Export in `cubyz.zig`) and on server shutdown.
    pub fn saveModifiedRegions(self: *ServerWorld, virtual_fs: *VirtualFs) !usize {
        var chunk_iterator: ChunkMap.ValueIterator = self.loaded_chunks.valueIterator();
        while (chunk_iterator.next()) |chunk_ptr| {
            const chunk: *voxel.Chunk = chunk_ptr.*;
            if (!chunk.is_modified) {
                continue;
            }
            try chunk.voxels.optimizePalette(self.allocator);
            const compressed: []u8 = try chunk.voxels.serializeCompressed(self.allocator);
            defer self.allocator.free(compressed);

            const region_pos: voxel.ChunkPosition = regionOriginForChunk(chunk.pos);
            const region_slot: usize = regionSlotForChunk(chunk.pos);
            const region: *RegionFile = try self.getOrCreateRegion(virtual_fs, region_pos);
            try region.putChunkBlob(self.allocator, region_slot, compressed);
            chunk.is_modified = false;
        }

        var written_regions: usize = 0;
        var region_iterator: RegionMap.ValueIterator = self.region_cache.valueIterator();
        while (region_iterator.next()) |region_ptr| {
            const region: *RegionFile = region_ptr.*;
            if (!region.is_modified) {
                continue;
            }
            const encoded: []u8 = try region.encode(self.allocator);
            defer self.allocator.free(encoded);

            var path_buf: [128]u8 = undefined;
            const relative_path: []const u8 = RegionFile.formatRelativePath(region.pos, &path_buf);
            try virtual_fs.writeFile(relative_path, encoded);
            region.is_modified = false;
            written_regions += 1;
        }
        return written_regions;
    }

    /// Flush `chunk_pos` into its `.region` cache if modified, then remove and free it from RAM.
    /// Called by `ClientApp.evictDistantChunks` (`cubyz.zig`) as the player hikes across 5-LOD
    /// streaming rings so RAM stays bounded even over multi-kilometer trips while never losing edits.
    pub fn evictChunk(
        self: *ServerWorld,
        virtual_fs: *VirtualFs,
        chunk_pos: voxel.ChunkPosition,
    ) !bool {
        const removed: ChunkMap.KV = self.loaded_chunks.fetchRemove(chunk_pos) orelse return false;
        const chunk: *voxel.Chunk = removed.value;
        defer {
            chunk.deinit(self.allocator);
            self.allocator.destroy(chunk);
        }
        if (chunk.is_modified) {
            try chunk.voxels.optimizePalette(self.allocator);
            const compressed: []u8 = try chunk.voxels.serializeCompressed(self.allocator);
            defer self.allocator.free(compressed);

            const region_pos: voxel.ChunkPosition = regionOriginForChunk(chunk.pos);
            const region_slot: usize = regionSlotForChunk(chunk.pos);
            const region: *RegionFile = try self.getOrCreateRegion(virtual_fs, region_pos);
            try region.putChunkBlob(self.allocator, region_slot, compressed);

            const encoded: []u8 = try region.encode(self.allocator);
            defer self.allocator.free(encoded);
            var path_buf: [128]u8 = undefined;
            const relative_path: []const u8 = RegionFile.formatRelativePath(region.pos, &path_buf);
            try virtual_fs.writeFile(relative_path, encoded);
            region.is_modified = false;
        }
        return true;
    }

    /// Decompress and install a chunk produced outside the main thread -- either landed from a
    /// `zimr.jobs` chunk worker (`ClientApp.pumpChunkWorkers` in `cubyz.zig`) or received from a
    /// multiplayer server (`ClientApp.pollRemoteServerLink`). Replaces any existing chunk in place.
    pub fn insertCompressedChunk(
        self: *ServerWorld,
        chunk_pos: voxel.ChunkPosition,
        compressed_blob: []const u8,
        mark_modified: bool,
    ) !*voxel.Chunk {
        const restored_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
            self.allocator,
            compressed_blob,
        );
        errdefer {
            var grid_to_free: voxel.PaletteVoxelGrid = restored_grid;
            grid_to_free.deinit(self.allocator);
        }
        if (self.loaded_chunks.get(chunk_pos)) |existing| {
            existing.voxels.deinit(self.allocator);
            existing.voxels = restored_grid;
            existing.is_generated = true;
            existing.is_modified = mark_modified;
            return existing;
        }
        const chunk_ptr: *voxel.Chunk = try self.allocator.create(voxel.Chunk);
        errdefer self.allocator.destroy(chunk_ptr);
        chunk_ptr.* = .{
            .pos = chunk_pos,
            .voxels = restored_grid,
            .is_generated = true,
            .is_modified = mark_modified,
        };
        try self.loaded_chunks.put(self.allocator, chunk_pos, chunk_ptr);
        self.total_chunks_generated += 1;
        return chunk_ptr;
    }

    /// Run a slash command (`/seed`, `/time <ticks>`, `/tp <x> <y> <z>`, `/stats`) and format a
    /// reply into `out_reply`. Called from the in-game chat box (`game_ui.zig`) for local play and
    /// from `net_protocol.handleServerGameplayFrame` for remote chat packets.
    /// Note: on the client, `ClientApp.updateFrame` watches for `/time` and `/tp` mutations and
    /// immediately mirrors them into the sky dome and `VoxelPhysicsWorld`.
    pub fn executeCommand(
        self: *ServerWorld,
        player_index: usize,
        command_line: []const u8,
        out_reply: []u8,
    ) []const u8 {
        var tokens = tokenizeAny(u8, command_line, " \t\r\n");
        const verb: []const u8 = tokens.next() orelse return "Empty command";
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
            if (tokens.next()) |ticks_text| {
                const parsed_ticks: u64 = parseInt(u64, ticks_text, 10) catch {
                    return bufPrint(out_reply, "Invalid time: {s}", .{ticks_text}) catch out_reply[0..0];
                };
                self.world_time_ticks = parsed_ticks;
                return bufPrint(out_reply, "Set world time to {d}", .{self.world_time_ticks}) catch out_reply[0..0];
            }
            return bufPrint(out_reply, "World time: {d}", .{self.world_time_ticks}) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/tp") and player_index < self.players.items.len) {
            const x_text: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const y_text: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const z_text: []const u8 = tokens.next() orelse return "Usage: /tp <x> <y> <z>";
            const target_x: i32 = parseInt(i32, x_text, 10) catch return "Invalid /tp coordinate";
            const target_y: i32 = parseInt(i32, y_text, 10) catch return "Invalid /tp coordinate";
            const target_z: i32 = parseInt(i32, z_text, 10) catch return "Invalid /tp coordinate";
            self.players.items[player_index].position = .{ _f64(target_x), _f64(target_y), _f64(target_z) };
            return bufPrint(
                out_reply,
                "Teleported to ({d}, {d}, {d})",
                .{ target_x, target_y, target_z },
            ) catch out_reply[0..0];
        }
        return "Unknown command";
    }
};

/// Header fields restored when unpacking a portable `.cubyzsave` archive via `importWorldArchive`.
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

/// Tiny little-endian integer appender used by `exportWorldArchive`.
fn appendLeInt(
    allocator: Allocator,
    out_bytes: *ArrayList(u8),
    comptime T: type,
    value: T,
) Allocator.Error!void {
    var int_bytes: [@sizeOf(T)]u8 = undefined;
    writeInt(T, &int_bytes, value, .little);
    try out_bytes.appendSlice(allocator, &int_bytes);
}

/// Path-traversal sanitizer called by `importWorldArchive` before writing any entry from an
/// untrusted `.cubyzsave` file. Rejects absolute paths, backslashes, NUL bytes, empty segments,
/// and `.` / `..` components so a crafted save file can never escape the save directory.
fn isSafeArchiveRelativePath(relative_path: []const u8) bool {
    if (relative_path.len == 0 or relative_path.len > 256) {
        return false;
    }
    if (relative_path[0] == '/' or relative_path[0] == '\\') {
        return false;
    }
    var seg_start: usize = 0;
    for (relative_path, 0..) |byte, byte_index| {
        if (byte == '\\' or byte == 0) {
            return false;
        }
        if (byte == '/') {
            const segment: []const u8 = relative_path[seg_start..byte_index];
            if (segment.len == 0 or eql(u8, segment, ".") or eql(u8, segment, "..")) {
                return false;
            }
            seg_start = byte_index + 1;
        }
    }
    const tail: []const u8 = relative_path[seg_start..];
    return tail.len > 0 and !eql(u8, tail, ".") and !eql(u8, tail, "..");
}

/// Flush modified chunks into `virtual_fs`, then bundle the world metadata plus every `.region`
/// blob into a single DEFLATE-compressed `.cubyzsave` byte slice.
/// Called by `ClientApp.saveOrExportActiveWorld` (`cubyz.zig`) when the player saves to browser
/// OPFS/IndexedDB or triggers a `.cubyzsave` file download.
pub fn exportWorldArchive(
    allocator: Allocator,
    world: *ServerWorld,
    virtual_fs: *VirtualFs,
    world_name: []const u8,
) ![]u8 {
    _ = try world.saveModifiedRegions(virtual_fs);

    var uncompressed_archive: ArrayList(u8) = .empty;
    defer uncompressed_archive.deinit(allocator);

    try uncompressed_archive.appendSlice(allocator, &world_archive_magic);
    try appendLeInt(allocator, &uncompressed_archive, u32, world_archive_version);
    try appendLeInt(allocator, &uncompressed_archive, u64, world.world_seed);
    try appendLeInt(allocator, &uncompressed_archive, u64, world.world_time_ticks);

    const clamped_name: []const u8 = world_name[0..@min(world_name.len, 64)];
    try appendLeInt(allocator, &uncompressed_archive, u16, @intCast(clamped_name.len));
    try uncompressed_archive.appendSlice(allocator, clamped_name);

    const count_offset: usize = uncompressed_archive.items.len;
    try appendLeInt(allocator, &uncompressed_archive, u32, 0);

    var file_count: u32 = 0;
    switch (virtual_fs.*) {
        .memory => |memory_store| {
            var file_iterator: std.hash_map.String([]u8).Iterator = memory_store.files.iterator();
            while (file_iterator.next()) |entry| {
                const relative_path: []const u8 = entry.key_ptr.*;
                const file_data: []const u8 = entry.value_ptr.*;
                if (relative_path.len > 65535) {
                    continue;
                }
                try appendLeInt(allocator, &uncompressed_archive, u16, @intCast(relative_path.len));
                try uncompressed_archive.appendSlice(allocator, relative_path);
                try appendLeInt(allocator, &uncompressed_archive, u32, @intCast(file_data.len));
                try uncompressed_archive.appendSlice(allocator, file_data);
                file_count += 1;
            }
        },
        .native_dir => {
            var region_iterator: ServerWorld.RegionMap.ValueIterator = world.region_cache.valueIterator();
            while (region_iterator.next()) |region_entry_ptr| {
                const region: *RegionFile = region_entry_ptr.*;
                const encoded: []u8 = try region.encode(allocator);
                defer allocator.free(encoded);
                var path_buf: [128]u8 = undefined;
                const relative_path: []const u8 = RegionFile.formatRelativePath(region.pos, &path_buf);
                try appendLeInt(allocator, &uncompressed_archive, u16, @intCast(relative_path.len));
                try uncompressed_archive.appendSlice(allocator, relative_path);
                try appendLeInt(allocator, &uncompressed_archive, u32, @intCast(encoded.len));
                try uncompressed_archive.appendSlice(allocator, encoded);
                file_count += 1;
            }
            const sidecar_files = [_][]const u8{ "backcountry.bin", "block_entities.bin" };
            for (sidecar_files) |sidecar_path| {
                const sidecar_bytes: []u8 = virtual_fs.readFileAlloc(allocator, sidecar_path) catch |err| switch (err) {
                    error.FileNotFound => continue,
                    else => return err,
                };
                defer allocator.free(sidecar_bytes);
                try appendLeInt(allocator, &uncompressed_archive, u16, @intCast(sidecar_path.len));
                try uncompressed_archive.appendSlice(allocator, sidecar_path);
                try appendLeInt(allocator, &uncompressed_archive, u32, @intCast(sidecar_bytes.len));
                try uncompressed_archive.appendSlice(allocator, sidecar_bytes);
                file_count += 1;
            }
        },
    }
    writeInt(u32, uncompressed_archive.items[count_offset..][0..4], file_count, .little);
    return voxel.deflateBytes(allocator, uncompressed_archive.items);
}

/// Inflate and verify a `.cubyzsave` archive, write every validated `.region` blob into
/// `virtual_fs`, and return the restored world header (`name`, `seed`, `time`, `region_file_count`).
/// Called by `ClientApp.pollOpfsAndUserfileImports` (`cubyz.zig`) when a player drags and drops
/// a saved world file onto the window or loads one from disk.
pub fn importWorldArchive(
    allocator: Allocator,
    virtual_fs: *VirtualFs,
    archive_bytes: []const u8,
) !WorldArchiveInfo {
    const uncompressed_archive: []u8 = try voxel.inflateBytes(allocator, archive_bytes);
    defer allocator.free(uncompressed_archive);

    if (uncompressed_archive.len < 26) {
        return error.InvalidArchive;
    }
    if (!eql(u8, uncompressed_archive[0..4], &world_archive_magic)) {
        return error.InvalidArchive;
    }
    const version: u32 = readInt(u32, uncompressed_archive[4..8], .little);
    if (version != world_archive_version) {
        return error.UnsupportedArchiveVersion;
    }

    var info: WorldArchiveInfo = .{
        .world_seed = readInt(u64, uncompressed_archive[8..16], .little),
        .world_time_ticks = readInt(u64, uncompressed_archive[16..24], .little),
    };
    const name_len: usize = readInt(u16, uncompressed_archive[24..26], .little);
    var cursor: usize = 26;
    if (name_len > uncompressed_archive.len - cursor or uncompressed_archive.len - cursor - name_len < 4) {
        return error.InvalidArchive;
    }
    const clamped_name: usize = @min(name_len, info.world_name_buf.len);
    @memcpy(info.world_name_buf[0..clamped_name], uncompressed_archive[cursor .. cursor + clamped_name]);
    info.world_name_len = @intCast(clamped_name);
    cursor += name_len;

    const file_count: u32 = readInt(u32, uncompressed_archive[cursor..][0..4], .little);
    cursor += 4;

    var file_index: u32 = 0;
    while (file_index < file_count) : (file_index += 1) {
        if (uncompressed_archive.len - cursor < 2) {
            return error.InvalidArchive;
        }
        const path_len: usize = readInt(u16, uncompressed_archive[cursor..][0..2], .little);
        cursor += 2;
        if (path_len > uncompressed_archive.len - cursor or uncompressed_archive.len - cursor - path_len < 4) {
            return error.InvalidArchive;
        }
        const relative_path: []const u8 = uncompressed_archive[cursor .. cursor + path_len];
        cursor += path_len;
        if (!isSafeArchiveRelativePath(relative_path)) {
            return error.InvalidArchive;
        }
        const data_len: usize = readInt(u32, uncompressed_archive[cursor..][0..4], .little);
        cursor += 4;
        if (data_len > uncompressed_archive.len - cursor) {
            return error.InvalidArchive;
        }
        try virtual_fs.writeFile(relative_path, uncompressed_archive[cursor .. cursor + data_len]);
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

test "ServerWorld.evictChunk flushes dirty edits into region storage, frees RAM, and reloads identically" {
    var block_reg: voxel.BlockRegistry = .init(testing_allocator);
    defer block_reg.deinit();
    try block_reg.registerBuiltInBlocks();

    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    try item_reg.registerBuiltInItems(&block_reg);

    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();

    var world: ServerWorld = .init(testing_allocator, 774411, &block_reg, &item_reg);
    defer world.deinit();

    const pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 96, .voxel_size = 1 };
    try world.setBlock(&vfs, 5, 6, 102, .fromType(block_reg.built_ins.birch_log));
    try expect(world.loaded_chunks.contains(pos));

    const evicted: bool = try world.evictChunk(&vfs, pos);
    try expect(evicted);
    try expect(!world.loaded_chunks.contains(pos));

    _ = try world.getOrGenerateChunk(&vfs, pos);
    try expectEqual(block_reg.built_ins.birch_log, world.getLoadedBlock(5, 6, 102).?.typ);
}
