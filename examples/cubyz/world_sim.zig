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
const _f32 = zm._f32;
const _i32 = zm._i32;
const _usize = zm._usize;
const atan2Rad = zm.atan2Rad;
const floori = zm.floori;
const pi = zm.pi;
const trunci = zm.trunci;
const clamp = zm.clamp;
const flora = @import("flora.zig");
const landmarks = @import("landmarks.zig");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const stream_chute = @import("stream_chute.zig");
const terrain = @import("terrain.zig");
const trailhead = @import("trailhead.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Crc32 = std.hash.Crc32;
const bufPrint = std.fmt.bufPrint;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const parseFloat = std.fmt.parseFloat;
const parseInt = std.fmt.parseInt;
const readInt = std.mem.readInt;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const tokenizeAny = std.mem.tokenizeAny;
const writeInt = std.mem.writeInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;
const Io = std.Io;

/// Every `.region` file packs a 4 x 4 x 4 cube of 64 compressed chunks so disk and archive
/// saves stay compact instead of creating thousands of tiny per-chunk files.
pub const region_shift: u5 = 2;
pub const region_size: usize = 1 << region_shift;
pub const region_volume: usize = 1 << (3 * @as(usize, region_shift));
/// What the numbers in a file mean, raised when an older file would be read wrongly. 1: blocks a third of a meter high.
/// 2: land with lakes and thin trunks, into which the chunks of an older file would not fit.
/// An older number is refused whole, and what people built with it. So it stays where the land's rule changes only in
/// places: a chunk that somebody has changed is saved whole and opens as it was (the cave mouths, `caves.zig`).
pub const region_format_version: u32 = 2;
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

    /// Parse a canonical `chunks/<voxel_size>/<x>/<y>/<z>.region` path back into a `ChunkPosition`.
    pub fn parseRelativePath(relative_path: []const u8) ?voxel.ChunkPosition {
        const prefix: []const u8 = "chunks/";
        const suffix: []const u8 = ".region";
        if (relative_path.len <= prefix.len + suffix.len or
            !startsWith(u8, relative_path, prefix) or
            !endsWith(u8, relative_path, suffix))
        {
            return null;
        }
        const middle: []const u8 = relative_path[prefix.len .. relative_path.len - suffix.len];
        var parts = splitScalar(u8, middle, '/');
        const vs_str: []const u8 = parts.next() orelse return null;
        const x_str: []const u8 = parts.next() orelse return null;
        const y_str: []const u8 = parts.next() orelse return null;
        const z_str: []const u8 = parts.next() orelse return null;
        if (parts.next() != null) {
            return null;
        }
        const voxel_size: u31 = parseInt(u31, vs_str, 10) catch return null;
        if (voxel_size == 0 or (voxel_size & (voxel_size - 1)) != 0) {
            return null;
        }
        const wx: i32 = parseInt(i32, x_str, 10) catch return null;
        const wy: i32 = parseInt(i32, y_str, 10) catch return null;
        const wz: i32 = parseInt(i32, z_str, 10) catch return null;
        return .{ .world_x = wx, .world_y = wy, .world_z = wz, .voxel_size = voxel_size };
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

    /// Return the player's UTF-8 display name as a slice into `name_buf`.
    pub fn nameSlice(self: *const PlayerRecord) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// How many blocks a blade clears to each side of the one it hits: a ball of five, 1.7 m across.
pub const swath_reach: i32 = 2;

/// What a player does to the blocks in one go. Made on the same land, it comes to the same everywhere, so it is what
/// goes over the network, too.
pub const Edit = struct {
    pub const Kind = enum(u8) {
        /// A stroke of the pickaxe, or a hand in a bush: of the blocks in the box it takes those that go with `block`,
        /// the one that was hit.
        take = 0,
        /// A hand sets `block` down, wherever there is room in the box.
        put = 1,
        /// A blade swung through what grows takes all leaves and bushes in the ball that fills the box, and nothing
        /// else. `block` is the one that was hit.
        clear = 2,
        /// A trunk was cut through at the one block of the box: all of its tree from there up falls, and leaves the
        /// world. `block` is the wood, and its data the way the tree falls.
        fell = 3,
    };
    /// No edit is wider, in blocks.
    pub const widest: i32 = 12;
    /// No edit is farther from the middle of the world, in blocks.
    pub const farthest: i32 = 1 << 30;

    kind: Kind,
    box: voxel.BlockBox,
    block: voxel.Block,

    /// What a hand does that sets `block` down at `at`.
    pub fn setDown(at: [3]i32, block: voxel.Block) Edit {
        return .{ .kind = .put, .box = .around(at, 0), .block = block };
    }

    /// The fall of the tree that came loose at `cut` (`ServerWorld.looseTreeAt`), toward where a view of this yaw
    /// looks.
    pub fn fell(cut: [3]i32, wood: u16, yaw_rad: f32) Edit {
        const turns: f32 = yaw_rad / (2.0 * pi);
        const part_of_turn: f32 = turns - @floor(turns);
        const way: voxel.Block = .{ .typ = wood, .data = trunci(u16, part_of_turn * 65535.0) };
        return .{ .kind = .fell, .box = .around(cut, 0), .block = way };
    }

    /// The way a tree falls, as the yaw of a view that looks there.
    pub fn fallYaw(self: Edit) f32 {
        return _f32(self.block.data) / 65535.0 * 2.0 * pi;
    }

    /// Whether the middle of `at` lies in the ball that fills the box.
    fn isInBall(self: Edit, at: [3]i32) bool {
        var from_middle_squared: f32 = 0.0;
        for (at, self.box.low, self.box.high) |place, low, high| {
            const from_middle: f32 = _f32(2 * place - low - high) / _f32(high - low + 1);
            from_middle_squared += from_middle * from_middle;
        }
        return from_middle_squared < 1.0;
    }

    /// Whether the box can be a player's: what comes over the network may be anything.
    pub fn hasSoundBox(self: Edit) bool {
        return for (self.box.low, self.box.high) |low, high| {
            if (low < -farthest or high > farthest or high < low or high -| low >= widest) {
                break false;
            }
        } else true;
    }
};

/// A block of a tree that came loose.
pub const TreeBlock = struct {
    at: [3]i32,
    typ: u16,
    /// Leaves that a tree beside it has in the same place, one that still stands: they stay in the world.
    stays: bool,
};

/// Two trees farther apart than this have no leaves in the same place, in meters, and no more trees than this stand
/// so near to one.
const crowns_meet_m: i32 = @ceil(2.0 * flora.widest_crown_m);
const most_near_trees: usize = 96;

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
    pub const RegionSet = std.hash_map.Custom(voxel.ChunkPosition, void, voxel.ChunkPosition.HashContext, 80);
    pub const GroundMap =
        std.hash_map.Custom(voxel.ChunkPosition, voxel.GroundSpan, voxel.ChunkPosition.HashContext, 80);

    /// Client-side alpine weather override set by `/weather clear|mist|rain|storm|snow|auto`.
    /// Purely visual (physics, blocks, and saves stay 100% pure cubes and deterministic).
    pub const WeatherPreset = enum(u8) {
        auto,
        clear,
        mist,
        rain,
        storm,
        snow,

        pub fn label(self: WeatherPreset) []const u8 {
            return switch (self) {
                .auto => "auto",
                .clear => "clear",
                .mist => "mist",
                .rain => "rain",
                .storm => "storm",
                .snow => "snow",
            };
        }
    };

    /// Client-side dynamic quality scaler mode set by `/quality auto|ultra|high|balanced|perf|min`.
    pub const QualityMode = enum(u8) {
        auto,
        ultra,
        high,
        balanced,
        performance,
        minimal,

        pub fn label(self: QualityMode) []const u8 {
            return switch (self) {
                .auto => "auto",
                .ultra => "ultra",
                .high => "high",
                .balanced => "balanced",
                .performance => "perf",
                .minimal => "min",
            };
        }
    };

    /// Photochemical film-emulsion stock set by `/film <alpine70mm|kodak2383|cinestill|velvia|kodachrome|bleach>`.
    /// Enum integer values match `shaders/film_look.zig` `profileFor(stock_id)` `0..6`.
    pub const FilmStock = enum(u8) {
        alpine70mm = 0,
        kodak2383 = 1,
        cinestill = 2,
        velvia = 3,
        kodachrome = 4,
        bleach = 5,
        digital = 6,

        pub fn label(self: FilmStock) []const u8 {
            return switch (self) {
                .alpine70mm => "alpine70mm",
                .kodak2383 => "kodak2383",
                .cinestill => "cinestill",
                .velvia => "velvia",
                .kodachrome => "kodachrome",
                .bleach => "bleach",
                .digital => "digital",
            };
        }
    };

    allocator: Allocator,
    world_seed: u64,
    block_registry: *const voxel.BlockRegistry,
    item_registry: *const items.ItemRegistry,
    terrain_generator: terrain.TerrainGenerator,
    loaded_chunks: ChunkMap = .empty,
    region_cache: RegionMap = .empty,
    /// The region files that were looked for and are not there, so that each is looked for once.
    absent_regions: RegionSet = .empty,
    /// What there is to see of each column of chunks one of which was made since the column came in sight, by
    /// `ChunkPosition.column`. The streaming (`streaming.zig`) loads the layers that hold it.
    grounds: GroundMap = .empty,
    inventories: items.InventoryStore,
    item_drops: items.ItemDropPool,
    block_entities: items.BlockEntityStore,
    players: ArrayList(PlayerRecord) = .empty,
    pending_updates: ArrayList(BlockUpdateEvent) = .empty,
    tick_count: u64 = 0,
    world_time_ticks: u64 = 6000,
    weather_preset: WeatherPreset = .auto,
    weather_command_seq: u32 = 0,
    quality_mode: QualityMode = .auto,
    quality_command_seq: u32 = 0,
    film_stock: FilmStock = .alpine70mm,
    film_strength: f32 = 1.0,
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
        self.absent_regions.deinit(self.allocator);
        self.grounds.deinit(self.allocator);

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

        // Two meters above the ground where every trail starts.
        const feet_m: [3]f64 = voxel.floorOf(trailhead.findStart(&self.terrain_generator).feet);
        record.position = .{ feet_m[0], feet_m[1], feet_m[2] + 2.0 };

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
        if (self.absent_regions.contains(region_pos)) {
            return null;
        }
        var path_buf: [128]u8 = undefined;
        const relative_path: []const u8 = RegionFile.formatRelativePath(region_pos, &path_buf);
        const raw_region: []u8 = virtual_fs.readFileAlloc(self.allocator, relative_path) catch |err| switch (err) {
            error.FileNotFound => {
                try self.absent_regions.put(self.allocator, region_pos, {});
                return null;
            },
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
        _ = self.absent_regions.remove(region_pos);
        return region_ptr;
    }

    /// Return the chunk at `chunk_pos`: hit RAM cache first, then check saved `.region` storage in
    /// `virtual_fs`, and finally generate deterministically from `world_seed` via `terrain_generator`.
    /// Called by `setBlock` and `apply`, and by `handleServerGameplayFrame` (`net_protocol.zig`) whenever a remote
    /// client requests a chunk. The land around the player comes in whole columns instead (`land.zig`).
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
                };
                loaded_from_disk = true;
            }
        }
        if (!loaded_from_disk) {
            chunk_ptr.* = try voxel.Chunk.init(self.allocator, chunk_pos);
            errdefer chunk_ptr.deinit(self.allocator);
            const ground: voxel.GroundSpan =
                try terrain.generateChunk(&self.terrain_generator, self.allocator, chunk_ptr);
            try self.grounds.put(self.allocator, chunk_pos.column(), ground);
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

    /// Brings the chunks of a column of full detail that were saved back into the world, those that are not in it.
    /// Called when the column lands (`Land.settle` in `land.zig`): the worker that built it from the seed knows nothing
    /// of what was dug and built there.
    pub fn restoreSavedChunks(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        column_pos: voxel.ChunkPosition,
    ) !void {
        // No tower is taller.
        const highest_tower_m: i32 = 256;
        const highest_z: i32 =
            self.terrain_generator.max_terrain_height_z + highest_tower_m * voxel.blocks_per_m;
        var region_pos: voxel.ChunkPosition = regionOriginForChunk(.{
            .world_x = column_pos.world_x,
            .world_y = column_pos.world_y,
            .world_z = self.terrain_generator.bedrock_z,
        });
        const region_height: i32 = _i32(region_size) * voxel.chunk_size;
        while (region_pos.world_z < highest_z) : (region_pos.world_z += region_height) {
            const region: *const RegionFile = (try self.loadExistingRegion(virtual_fs, region_pos)) orelse continue;
            for (0..region_size) |layer| {
                const chunk_pos: voxel.ChunkPosition = .{
                    .world_x = column_pos.world_x,
                    .world_y = column_pos.world_y,
                    .world_z = region_pos.world_z + _i32(layer) * voxel.chunk_size,
                };
                const blob: []const u8 = region.getChunkBlob(regionSlotForChunk(chunk_pos)) orelse continue;
                if (self.loaded_chunks.contains(chunk_pos)) {
                    continue;
                }
                _ = try self.insertCompressedChunk(chunk_pos, blob, false);
                self.total_chunks_loaded_from_disk += 1;
            }
        }
    }

    /// What there is to see of the column of chunks that `chunk_pos` lies in, if one of them was made here. A chunk
    /// read from a file, or sent by a server, does not tell.
    pub fn groundOf(self: *const ServerWorld, chunk_pos: voxel.ChunkPosition) ?voxel.GroundSpan {
        return self.grounds.get(chunk_pos.column());
    }

    /// Whether it is known here what `block` of full detail is: its chunk is loaded, or it lies in the open air above
    /// all that stands in its column.
    pub fn isKnown(self: *const ServerWorld, block: [3]i32) bool {
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(block, .lod_1);
        if (self.loaded_chunks.contains(chunk_pos)) {
            return true;
        }
        const ground: voxel.GroundSpan = self.groundOf(chunk_pos) orelse return false;
        return block[2] > ground.high;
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
    /// Called for each block that an edit meets (`apply`), and by `setBlocks`. Beyond writing the voxel, this also:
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
        chunk_ptr.is_natural = false;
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

    /// Puts `new_block` in every place of `box`, as `setBlock` does.
    pub fn setBlocks(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        box: voxel.BlockBox,
        new_block: voxel.Block,
    ) !void {
        var world_x: i32 = box.low[0];
        while (world_x <= box.high[0]) : (world_x += 1) {
            var world_y: i32 = box.low[1];
            while (world_y <= box.high[1]) : (world_y += 1) {
                var world_z: i32 = box.low[2];
                while (world_z <= box.high[2]) : (world_z += 1) {
                    try self.setBlock(virtual_fs, world_x, world_y, world_z, new_block);
                }
            }
        }
    }

    /// Ensure every full-detail chunk overlapping `box` is loaded (from RAM, saved regions, or seed
    /// generation) so remote host-side validations (flags, cairns, fish traps) never fail simply
    /// because the host player is standing far away. Callers mark `land.may_have_strays = true` so
    /// temporary chunks outside the host's view are evicted cleanly on the next frame.
    pub fn ensureLoadedBox(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        box: voxel.BlockBox,
    ) !void {
        const first: voxel.ChunkPosition = .fromWorldPos(box.low, .lod_1);
        const last: voxel.ChunkPosition = .fromWorldPos(box.high, .lod_1);
        var chunk_pos: voxel.ChunkPosition = first;
        while (chunk_pos.world_x <= last.world_x) : (chunk_pos.world_x += voxel.chunk_size) {
            chunk_pos.world_y = first.world_y;
            while (chunk_pos.world_y <= last.world_y) : (chunk_pos.world_y += voxel.chunk_size) {
                chunk_pos.world_z = first.world_z;
                while (chunk_pos.world_z <= last.world_z) : (chunk_pos.world_z += voxel.chunk_size) {
                    _ = try self.getOrGenerateChunk(virtual_fs, chunk_pos);
                }
            }
        }
    }

    /// Unconditionally install a host-authoritative `(typ, data)` block at `pos` (used by P2P
    /// conflict convergence). Returns `false` with zero work if the block already matches verbatim.
    pub fn setBlockOverride(
        self: *ServerWorld,
        virtual_fs: *const VirtualFs,
        pos: [3]i32,
        authoritative: voxel.Block,
    ) !bool {
        if (authoritative.typ >= self.block_registry.specs.items.len) {
            return error.InvalidEdit;
        }
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(pos, .lod_1);
        const chunk_ptr: *voxel.Chunk = try self.getOrGenerateChunk(virtual_fs, chunk_pos);
        const local_pos: voxel.LocalBlockPos = .fromWorldCoords(pos[0], pos[1], pos[2]);
        const previous_block: voxel.Block = chunk_ptr.getBlock(local_pos.x, local_pos.y, local_pos.z);
        if (previous_block.typ == authoritative.typ and previous_block.data == authoritative.data) {
            return false;
        }
        if (previous_block.typ != authoritative.typ) {
            _ = self.block_entities.remove(pos);
        }
        try chunk_ptr.setBlock(self.allocator, local_pos.x, local_pos.y, local_pos.z, authoritative);
        chunk_ptr.is_natural = false;
        chunk_ptr.is_modified = true;

        for (voxel.Neighbor.all) |neighbor_direction| {
            const neighbor_delta: [3]i32 = neighbor_direction.delta();
            const nx: i32 = pos[0] + neighbor_delta[0];
            const ny: i32 = pos[1] + neighbor_delta[1];
            const nz: i32 = pos[2] + neighbor_delta[2];
            if (self.getLoadedBlock(nx, ny, nz)) |neighbor_block| {
                if (self.block_registry.blockSpec(neighbor_block.typ).rotation_kind.dependsOnNeighbors()) {
                    try self.pending_updates.append(self.allocator, .{
                        .world_pos = .{ nx, ny, nz },
                        .due_tick = self.tick_count + 1,
                    });
                }
            }
        }
        return true;
    }

    /// What a stroke of the pickaxe does that hits `hit`: it takes that one block. Null where there is nothing to take.
    pub fn strokeAt(self: *const ServerWorld, hit: [3]i32) ?Edit {
        const block: voxel.Block = self.getLoadedBlock(hit[0], hit[1], hit[2]) orelse return null;
        const spec: voxel.BlockSpec = self.block_registry.blockSpec(block.typ);
        if (block.isAir() or spec.is_fluid or block.typ == self.block_registry.built_ins.bedrock) {
            return null;
        }
        return .{ .kind = .take, .box = .around(hit, 0), .block = block };
    }

    /// What a blade does that is swung at `hit`: it opens a way as wide as a body through leaves and bushes. Null where
    /// nothing of that kind is hit.
    pub fn swathAt(self: *const ServerWorld, hit: [3]i32) ?Edit {
        const block: voxel.Block = self.getLoadedBlock(hit[0], hit[1], hit[2]) orelse return null;
        if (!self.block_registry.built_ins.isGrowth(block.typ)) {
            return null;
        }
        return .{ .kind = .clear, .box = .around(hit, swath_reach), .block = block };
    }

    /// What a hand does that strips the bush `hit` belongs to, or null where there is none.
    pub fn bushAt(self: *const ServerWorld, hit: [3]i32) ?Edit {
        const bush: u16 = self.block_registry.built_ins.berry_bush;
        const block: voxel.Block = self.getLoadedBlock(hit[0], hit[1], hit[2]) orelse return null;
        if (block.typ != bush) {
            return null;
        }
        // From block to block of the same bush, as far as an edit goes.
        const most_blocks: usize = 1024;
        var box: voxel.BlockBox = .{ .low = hit, .high = hit };
        var found: [most_blocks][3]i32 = undefined;
        found[0] = hit;
        var found_count: usize = 1;
        var next: usize = 0;
        while (next < found_count) : (next += 1) {
            for (voxel.Neighbor.all) |side| {
                const step: [3]i32 = side.delta();
                const at: [3]i32 = .{ found[next][0] + step[0], found[next][1] + step[1], found[next][2] + step[2] };
                const beside: voxel.Block = self.getLoadedBlock(at[0], at[1], at[2]) orelse continue;
                if (beside.typ != bush or found_count == most_blocks) {
                    continue;
                }
                var grown: Edit = .{ .kind = .take, .box = box, .block = block };
                for (at, &grown.box.low, &grown.box.high) |place, *low, *high| {
                    low.* = @min(low.*, place);
                    high.* = @max(high.*, place);
                }
                const is_known: bool = for (found[0..found_count]) |known| {
                    if (eql(i32, &known, &at)) {
                        break true;
                    }
                } else false;
                if (!is_known and grown.hasSoundBox()) {
                    box = grown.box;
                    found[found_count] = at;
                    found_count += 1;
                }
            }
        }
        return .{ .kind = .take, .box = box, .block = block };
    }

    /// Whether a trunk holds on to `block` that stands on it or leans against it: on to the ground and to what
    /// somebody built, but neither to growth nor to another trunk. What is not loaded here holds.
    pub fn isFirm(self: *const ServerWorld, block: [3]i32) bool {
        const registry: *const voxel.BlockRegistry = self.block_registry;
        const there: voxel.Block = self.getLoadedBlock(block[0], block[1], block[2]) orelse
            return !self.isKnown(block);
        return registry.blockSpec(there.typ).collides and
            !registry.built_ins.isGrowth(there.typ) and
            !registry.built_ins.isTrunk(there.typ);
    }

    /// Where a tree has come loose whose trunk lost the block `hit`: the block of the trunk's axis just above all of
    /// the trunk that still holds on to the ground, or at the tree's foot where no stump is left. Null where no trunk
    /// grew, and where nothing has come loose.
    pub fn looseTreeAt(self: *const ServerWorld, hit: [3]i32) ?[3]i32 {
        const tree: flora.Plant = self.terrain_generator.treeAt(hit) orelse return null;
        const lowest: i32 = terrain.blocksAround(tree).low[2];
        const top: i32 = terrain.topOfTrunk(tree)[2];

        // A trunk is two blocks wide at most, its foot in the corner, and none is as tall as this.
        const most_layers: usize = 48;
        const Wood = enum { none, loose, held };
        var trunk: [most_layers][9]Wood = @splat(@splat(.none));
        const layers: [][9]Wood = trunk[0..@min(_usize(top + 1 - lowest), most_layers)];
        for (layers, 0..) |*layer, up| {
            for (layer, 0..) |*wood, which| {
                const at: [3]i32 = .{
                    tree.foot[0] + _i32(which % 3) - 1,
                    tree.foot[1] + _i32(which / 3) - 1,
                    lowest + _i32(up),
                };
                const block: voxel.Block = self.getLoadedBlock(at[0], at[1], at[2]) orelse continue;
                if (!self.block_registry.built_ins.isTrunk(block.typ)) {
                    continue;
                }
                const is_held: bool = for (voxel.Neighbor.all) |side| {
                    const step: [3]i32 = side.delta();
                    if (side != .up and self.isFirm(.{ at[0] + step[0], at[1] + step[1], at[2] + step[2] })) {
                        break true;
                    }
                } else false;
                wood.* = if (is_held) .held else .loose;
            }
        }

        // What is beside, over or under wood that is held is held as well.
        var has_changed: bool = true;
        while (has_changed) {
            has_changed = false;
            for (layers, 0..) |*layer, up| {
                for (layer, 0..) |*wood, which| {
                    const is_held: bool = wood.* == .loose and
                        ((up > 0 and layers[up - 1][which] == .held) or
                            (up + 1 < layers.len and layers[up + 1][which] == .held) or
                            (which % 3 > 0 and layer[which - 1] == .held) or
                            (which % 3 < 2 and layer[which + 1] == .held) or
                            (which >= 3 and layer[which - 3] == .held) or
                            (which < 6 and layer[which + 3] == .held));
                    if (is_held) {
                        wood.* = .held;
                        has_changed = true;
                    }
                }
            }
        }
        var past_held: usize = 0;
        for (layers, 0..) |layer, up| {
            for (layer) |wood| {
                if (wood == .held) {
                    past_held = up + 1;
                }
            }
        }
        for (layers[past_held..], past_held..) |layer, up| {
            for (layer) |wood| {
                if (wood == .loose) {
                    const bottom: i32 = @min(lowest + _i32(up), tree.foot[2]);
                    return .{ tree.foot[0], tree.foot[1], @max(bottom, lowest + _i32(past_held)) };
                }
            }
        }
        return null;
    }

    /// Adds to `out_blocks` all that is loaded here of the tree whose trunk has its axis at `cut`, from `cut` up: wood
    /// where it has wood, leaves where it has leaves. Nothing where no tree grew, or none of it is left.
    pub fn gatherTree(
        self: *const ServerWorld,
        allocator: Allocator,
        cut: [3]i32,
        out_blocks: *ArrayList(TreeBlock),
    ) Allocator.Error!void {
        const generator: *const terrain.TerrainGenerator = &self.terrain_generator;
        const built_ins: *const voxel.BuiltInBlocks = &self.block_registry.built_ins;
        const tree: flora.Plant = generator.treeAt(cut) orelse return;

        // The trees around it that still stand, up to the top of their trunks.
        var near: [most_near_trees]flora.Plant = undefined;
        var standing: [most_near_trees]flora.Plant = undefined;
        var standing_count: usize = 0;
        for (generator.treesAround(tree, crowns_meet_m, &near)) |other| {
            const top: [3]i32 = terrain.topOfTrunk(other);
            const crown: voxel.Block = self.getLoadedBlock(top[0], top[1], top[2]) orelse continue;
            if (built_ins.isTrunk(crown.typ)) {
                standing[standing_count] = other;
                standing_count += 1;
            }
        }

        const box: voxel.BlockBox = terrain.blocksAround(tree);
        var world_x: i32 = box.low[0];
        while (world_x <= box.high[0]) : (world_x += 1) {
            var world_y: i32 = box.low[1];
            while (world_y <= box.high[1]) : (world_y += 1) {
                var world_z: i32 = @max(box.low[2], cut[2]);
                while (world_z <= box.high[2]) : (world_z += 1) {
                    const at: [3]i32 = .{ world_x, world_y, world_z };
                    const part: flora.Part = terrain.partAt(tree, at);
                    if (part == .nothing) {
                        continue;
                    }
                    const block: voxel.Block = self.getLoadedBlock(world_x, world_y, world_z) orelse continue;
                    const is_of_tree: bool = switch (part) {
                        .wood => built_ins.isTrunk(block.typ),
                        .leaves => built_ins.isLeaves(block.typ),
                        .nothing => false,
                    };
                    if (!is_of_tree) {
                        continue;
                    }
                    const stays: bool = part == .leaves and for (standing[0..standing_count]) |other| {
                        if (terrain.partAt(other, at) == .leaves) {
                            break true;
                        }
                    } else false;
                    try out_blocks.append(allocator, .{ .at = at, .typ = block.typ, .stays = stays });
                }
            }
        }
    }

    /// Takes the tree that came loose at `cut` out of the world, all of it from there up, and returns how many blocks
    /// that were. The land around it comes in first, so that the same is taken here as where it was cut.
    fn takeTree(self: *ServerWorld, virtual_fs: *const VirtualFs, cut: [3]i32) !u32 {
        const tree: flora.Plant = self.terrain_generator.treeAt(cut) orelse return 0;
        var near: [most_near_trees]flora.Plant = undefined;
        for (self.terrain_generator.treesAround(tree, crowns_meet_m, &near)) |other| {
            const top: [3]i32 = terrain.topOfTrunk(other);
            _ = try self.getOrGenerateChunk(virtual_fs, .fromWorldPos(top, .lod_1));
        }
        const box: voxel.BlockBox = terrain.blocksAround(tree);
        const first: voxel.ChunkPosition = .fromWorldPos(box.low, .lod_1);
        const last: voxel.ChunkPosition = .fromWorldPos(box.high, .lod_1);
        var chunk_pos: voxel.ChunkPosition = first;
        while (chunk_pos.world_x <= last.world_x) : (chunk_pos.world_x += voxel.chunk_size) {
            chunk_pos.world_y = first.world_y;
            while (chunk_pos.world_y <= last.world_y) : (chunk_pos.world_y += voxel.chunk_size) {
                chunk_pos.world_z = first.world_z;
                while (chunk_pos.world_z <= last.world_z) : (chunk_pos.world_z += voxel.chunk_size) {
                    _ = try self.getOrGenerateChunk(virtual_fs, chunk_pos);
                }
            }
        }

        var blocks: ArrayList(TreeBlock) = .empty;
        defer blocks.deinit(self.allocator);
        try self.gatherTree(self.allocator, cut, &blocks);
        var taken_count: u32 = 0;
        for (blocks.items) |block| {
            if (!block.stays) {
                try self.setBlock(virtual_fs, block.at[0], block.at[1], block.at[2], .air);
                taken_count += 1;
            }
        }
        return taken_count;
    }

    /// The box around all blocks that `edit` can change.
    pub fn reachOf(self: *const ServerWorld, edit: Edit) voxel.BlockBox {
        if (edit.kind != .fell) {
            return edit.box;
        }
        const tree: flora.Plant = self.terrain_generator.treeAt(edit.box.low) orelse return edit.box;
        return terrain.blocksAround(tree);
    }

    /// Does what `edit` says to the blocks of its box, and returns how many it changed. Refuses, with nothing changed,
    /// what no player can have done.
    pub fn apply(self: *ServerWorld, virtual_fs: *const VirtualFs, edit: Edit) !u32 {
        if (!edit.hasSoundBox() or edit.block.typ >= self.block_registry.specs.items.len) {
            return error.InvalidEdit;
        }
        if (edit.kind == .fell) {
            return self.takeTree(virtual_fs, edit.box.low);
        }
        const built_ins: *const voxel.BuiltInBlocks = &self.block_registry.built_ins;
        const is_ground_hit: bool = built_ins.isGround(edit.block.typ);
        const box: voxel.BlockBox = edit.box;
        var changed_count: u32 = 0;
        var world_x: i32 = box.low[0];
        while (world_x <= box.high[0]) : (world_x += 1) {
            var world_y: i32 = box.low[1];
            while (world_y <= box.high[1]) : (world_y += 1) {
                var world_z: i32 = box.low[2];
                while (world_z <= box.high[2]) : (world_z += 1) {
                    const chunk: *const voxel.Chunk = try self.getOrGenerateChunk(
                        virtual_fs,
                        .fromWorldPos(.{ world_x, world_y, world_z }, .lod_1),
                    );
                    const now: voxel.Block = chunk.voxels.getBlock(.fromWorldCoords(world_x, world_y, world_z));
                    const is_met: bool = switch (edit.kind) {
                        // All kinds of ground go together. A trunk goes without the ground it stands on.
                        .take => now.typ == edit.block.typ or (is_ground_hit and built_ins.isGround(now.typ)),
                        .put => now.isAir() or self.block_registry.blockSpec(now.typ).is_fluid,
                        .clear => built_ins.isGrowth(now.typ) and edit.isInBall(.{ world_x, world_y, world_z }),
                        .fell => false,
                    };
                    if (is_met) {
                        const becomes: voxel.Block = if (edit.kind == .put) edit.block else .air;
                        try self.setBlock(virtual_fs, world_x, world_y, world_z, becomes);
                        changed_count += 1;
                    }
                }
            }
        }
        return changed_count;
    }

    /// Load every full-detail `.region` saved in `virtual_fs` into `region_cache` so `listChangedChunks`
    /// and `packedChunk` include edits from previous play sessions even outside the host's current
    /// loaded area (eliminates saved-world split-brain for joining guests).
    pub fn loadAllSavedRegions(self: *ServerWorld, virtual_fs: *const VirtualFs) !void {
        switch (virtual_fs.*) {
            .memory => |mem| {
                var key_it: std.hash_map.String([]u8).KeyIterator = mem.files.keyIterator();
                while (key_it.next()) |path_ptr| {
                    const region_pos: voxel.ChunkPosition = RegionFile.parseRelativePath(path_ptr.*) orelse continue;
                    if (region_pos.voxel_size != 1 or self.region_cache.contains(region_pos)) {
                        continue;
                    }
                    _ = try self.loadExistingRegion(virtual_fs, region_pos);
                }
            },
            .native_dir => {},
        }
    }

    /// Adds to `out_changed` the chunks that are not as the seed makes them, and that were seen since the world was
    /// opened (or loaded via `loadAllSavedRegions`): what somebody who joins has to be told.
    pub fn listChangedChunks(
        self: *const ServerWorld,
        allocator: Allocator,
        out_changed: *ArrayList(voxel.ChunkPosition),
    ) Allocator.Error!void {
        var chunk_iter: ChunkMap.ValueIterator = self.loaded_chunks.valueIterator();
        while (chunk_iter.next()) |chunk_ptr| {
            if (!chunk_ptr.*.is_natural) {
                try out_changed.append(allocator, chunk_ptr.*.pos);
            }
        }
        var region_iter: RegionMap.ValueIterator = self.region_cache.valueIterator();
        while (region_iter.next()) |region_ptr| {
            const region: *const RegionFile = region_ptr.*;
            for (region.chunk_blobs, 0..) |blob, slot| {
                const steps: [3]i32 = .{
                    _i32(slot / (region_size * region_size)),
                    _i32((slot / region_size) % region_size),
                    _i32(slot % region_size),
                };
                const chunk_pos: voxel.ChunkPosition = region.pos.beside(steps);
                if (blob.len > 0 and !self.loaded_chunks.contains(chunk_pos)) {
                    try out_changed.append(allocator, chunk_pos);
                }
            }
        }
    }

    /// The packed blocks of a chunk that is loaded or was saved, for the caller to free; null for any other.
    pub fn packedChunk(
        self: *const ServerWorld,
        allocator: Allocator,
        chunk_pos: voxel.ChunkPosition,
    ) !?[]u8 {
        if (self.loaded_chunks.get(chunk_pos)) |chunk| {
            return try chunk.voxels.serializeCompressed(allocator);
        }
        const region: *const RegionFile = self.region_cache.get(regionOriginForChunk(chunk_pos)) orelse return null;
        const blob: []const u8 = region.getChunkBlob(regionSlotForChunk(chunk_pos)) orelse return null;
        return try allocator.dupe(u8, blob);
    }

    /// Resolve one queued neighbor-dependent rotation update (e.g. fence arms) at `world_pos`.
    fn applyPendingUpdateAt(self: *ServerWorld, world_pos: [3]i32) !void {
        const world_x: i32 = world_pos[0];
        const world_y: i32 = world_pos[1];
        const world_z: i32 = world_pos[2];
        const chunk_pos: voxel.ChunkPosition = .fromWorldPos(world_pos, .lod_1);
        const chunk_ptr: *voxel.Chunk = self.loaded_chunks.get(chunk_pos) orelse return;
        const local_pos: voxel.LocalBlockPos = .fromWorldCoords(world_x, world_y, world_z);
        const current_block: voxel.Block = chunk_ptr.getBlock(local_pos.x, local_pos.y, local_pos.z);
        const block_spec: voxel.BlockSpec = self.block_registry.blockSpec(current_block.typ);
        if (!block_spec.rotation_kind.dependsOnNeighbors()) {
            return;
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
            chunk_ptr.is_natural = false;
            chunk_ptr.is_modified = true;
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
            try self.applyPendingUpdateAt(update_event.world_pos);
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
    /// Called by `Land.tidy` (`land.zig`) for the columns that the player has left behind, so RAM stays bounded even
    /// over multi-kilometer trips while never losing edits.
    pub fn evictChunk(
        self: *ServerWorld,
        virtual_fs: *VirtualFs,
        chunk_pos: voxel.ChunkPosition,
    ) !bool {
        if (!self.loaded_chunks.contains(chunk_pos)) {
            return false;
        }
        // Flush any queued neighbor updates inside this chunk before serializing & evicting it, so
        // remote edits on unloaded host chunks never lose fence-arm updates.
        var update_index: usize = 0;
        while (update_index < self.pending_updates.items.len) {
            const ev: BlockUpdateEvent = self.pending_updates.items[update_index];
            const ev_chunk: voxel.ChunkPosition = .fromWorldPos(ev.world_pos, .lod_1);
            if (ev_chunk.eqlPos(chunk_pos)) {
                _ = self.pending_updates.swapRemove(update_index);
                try self.applyPendingUpdateAt(ev.world_pos);
            } else {
                update_index += 1;
            }
        }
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

    /// Decompress and install a chunk that was not made here: one that a worker built (`Land.settle` in `land.zig`),
    /// one from the world's files (`restoreSavedChunks`), or one that somebody else in the same world has changed
    /// (`Land.takeChunk`). Replaces any existing chunk in place.
    /// `is_natural` says that it comes from the generator as it is.
    pub fn insertCompressedChunk(
        self: *ServerWorld,
        chunk_pos: voxel.ChunkPosition,
        compressed_blob: []const u8,
        is_natural: bool,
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
            existing.is_natural = is_natural;
            existing.is_modified = false;
            return existing;
        }
        const chunk_ptr: *voxel.Chunk = try self.allocator.create(voxel.Chunk);
        errdefer self.allocator.destroy(chunk_ptr);
        chunk_ptr.* = .{
            .pos = chunk_pos,
            .voxels = restored_grid,
            .is_natural = is_natural,
        };
        try self.loaded_chunks.put(self.allocator, chunk_pos, chunk_ptr);
        if (is_natural) {
            self.total_chunks_generated += 1;
        }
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
        if (eql(u8, verb, "/weather")) {
            if (tokens.next()) |mode_text| {
                const next_preset: WeatherPreset = if (eql(u8, mode_text, "auto"))
                    .auto
                else if (eql(u8, mode_text, "clear"))
                    .clear
                else if (eql(u8, mode_text, "mist") or eql(u8, mode_text, "fog"))
                    .mist
                else if (eql(u8, mode_text, "rain"))
                    .rain
                else if (eql(u8, mode_text, "storm") or eql(u8, mode_text, "thunder"))
                    .storm
                else if (eql(u8, mode_text, "snow"))
                    .snow
                else {
                    return "Usage: /weather <auto|clear|mist|rain|storm|snow>";
                };
                self.weather_preset = next_preset;
                self.weather_command_seq +%= 1;
                return bufPrint(out_reply, "Weather set to {s}", .{next_preset.label()}) catch out_reply[0..0];
            }
            return bufPrint(out_reply, "Weather: {s}", .{self.weather_preset.label()}) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/quality")) {
            if (tokens.next()) |mode_text| {
                const next_mode: QualityMode = if (eql(u8, mode_text, "auto"))
                    .auto
                else if (eql(u8, mode_text, "ultra"))
                    .ultra
                else if (eql(u8, mode_text, "high"))
                    .high
                else if (eql(u8, mode_text, "balanced") or eql(u8, mode_text, "med"))
                    .balanced
                else if (eql(u8, mode_text, "perf") or eql(u8, mode_text, "performance"))
                    .performance
                else if (eql(u8, mode_text, "min") or eql(u8, mode_text, "minimal"))
                    .minimal
                else {
                    return "Usage: /quality <auto|ultra|high|balanced|perf|min>";
                };
                self.quality_mode = next_mode;
                self.quality_command_seq +%= 1;
                return bufPrint(out_reply, "Quality set to {s}", .{next_mode.label()}) catch out_reply[0..0];
            }
            return bufPrint(out_reply, "Quality: {s}", .{self.quality_mode.label()}) catch out_reply[0..0];
        }
        if (eql(u8, verb, "/film")) {
            if (tokens.next()) |arg| {
                if (eql(u8, arg, "strength") or eql(u8, arg, "str")) {
                    const val_text: []const u8 = tokens.next() orelse return "Usage: /film strength <0.0..2.0>";
                    const parsed: f32 = parseFloat(f32, val_text) catch return "Invalid /film strength";
                    self.film_strength = clamp(parsed, 0.0, 2.0);
                    return bufPrint(
                        out_reply,
                        "Film strength set to {d:.2}",
                        .{self.film_strength},
                    ) catch out_reply[0..0];
                }
                const next_stock: FilmStock = if (eql(u8, arg, "alpine70mm") or
                    eql(u8, arg, "alpine") or
                    eql(u8, arg, "70mm"))
                    .alpine70mm
                else if (eql(u8, arg, "kodak2383") or eql(u8, arg, "kodak") or eql(u8, arg, "2383"))
                    .kodak2383
                else if (eql(u8, arg, "cinestill") or eql(u8, arg, "800t"))
                    .cinestill
                else if (eql(u8, arg, "velvia") or eql(u8, arg, "fuji"))
                    .velvia
                else if (eql(u8, arg, "kodachrome") or eql(u8, arg, "16mm"))
                    .kodachrome
                else if (eql(u8, arg, "bleach"))
                    .bleach
                else if (eql(u8, arg, "digital") or eql(u8, arg, "clean") or eql(u8, arg, "off"))
                    .digital
                else {
                    return "Usage: /film <alpine70mm|kodak2383|cinestill|velvia|kodachrome|bleach|digital|strength>";
                };
                self.film_stock = next_stock;
                return bufPrint(out_reply, "Film stock set to {s}", .{next_stock.label()}) catch out_reply[0..0];
            }
            return bufPrint(
                out_reply,
                "Film: {s} (strength {d:.2})",
                .{ self.film_stock.label(), self.film_strength },
            ) catch out_reply[0..0];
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
        if (eql(u8, verb, "/waterfall") and player_index < self.players.items.len) {
            const cur_pos: [3]f64 = self.players.items[player_index].position;
            const cell: [2]i32 = landmarks.cellOf(.{ @floatCast(cur_pos[0]), @floatCast(cur_pos[1]) });
            const mark: landmarks.Landmark = self.terrain_generator.landmarkIn(cell[0], cell[1]) orelse
                return "No landmark waterfall in this cell";
            if (!mark.chute.active) {
                return "This landmark has no waterfall chute";
            }
            const spot_arg: []const u8 = tokens.next() orelse "falls";
            const is_lake: bool = startsWith(u8, spot_arg, "lake");
            const is_crest: bool = startsWith(u8, spot_arg, "crest");
            const is_rapids: bool = startsWith(u8, spot_arg, "rapid");
            var bank_x: f32 = 0.0;
            var bank_y: f32 = 0.0;
            const look_node: stream_chute.Node = if (is_crest)
                mark.chute.nodes[5]
            else if (is_rapids)
                mark.chute.nodes[12]
            else
                mark.chute.nodes[4];
            if (is_lake) {
                // Walk outward across the lake from the stream mouth until hitting the dry opposite beach (> 55 m).
                const mouth: stream_chute.Node = mark.chute.nodes[16];
                const out_x: f32 = mouth.xy[0] - look_node.xy[0];
                const out_y: f32 = mouth.xy[1] - look_node.xy[1];
                const out_len: f32 = @max(@sqrt(out_x * out_x + out_y * out_y), 1.0e-3);
                const ux: f32 = out_x / out_len;
                const uy: f32 = out_y / out_len;
                var d: f32 = 58.0;
                bank_x = mouth.xy[0] + ux * d;
                bank_y = mouth.xy[1] + uy * d;
                while (d <= 140.0) : (d += 2.0) {
                    const tx: f32 = mouth.xy[0] + ux * d;
                    const ty: f32 = mouth.xy[1] + uy * d;
                    const probe: terrain.ColumnSample = self.terrain_generator.sampleColumn(
                        floori(i32, tx * voxel.blocks_per_m),
                        floori(i32, ty * voxel.blocks_per_m),
                    );
                    if (probe.surface_height >= probe.water_level_z + 1) {
                        bank_x = tx;
                        bank_y = ty;
                        break;
                    }
                }
            } else {
                const stand_node: stream_chute.Node = if (is_crest)
                    mark.chute.nodes[3]
                else if (is_rapids)
                    mark.chute.nodes[9]
                else
                    mark.chute.nodes[8];
                const to_look_x: f32 = look_node.xy[0] - stand_node.xy[0];
                const to_look_y: f32 = look_node.xy[1] - stand_node.xy[1];
                const len_xy: f32 = @max(@sqrt(to_look_x * to_look_x + to_look_y * to_look_y), 1.0e-3);
                // Crest stands on the dry rock canyon rim overlooking the drop; falls/rapids stand on dry banks.
                const side_off: f32 = if (is_crest) 3.1 else if (is_rapids) 3.4 else 3.0;
                bank_x = stand_node.xy[0] + (to_look_y / len_xy) * side_off;
                bank_y = stand_node.xy[1] - (to_look_x / len_xy) * side_off;
            }
            const col = self.terrain_generator.sampleColumn(
                floori(i32, bank_x * voxel.blocks_per_m),
                floori(i32, bank_y * voxel.blocks_per_m),
            );
            const stand_z: f64 = _f64(@max(col.surface_height, col.water_level_z) + 1) * voxel.block_m + 0.95;
            const aim_dx: f32 = look_node.xy[0] - bank_x;
            const aim_dy: f32 = look_node.xy[1] - bank_y;
            const look_z_m: f32 = mark.chute.water_m + look_node.bed_rise_m + (if (is_lake) @as(f32, 1.5) else 0.8);
            const aim_horiz: f32 = @max(@sqrt(aim_dx * aim_dx + aim_dy * aim_dy), 1.0);
            const eye_z_m: f32 = _f32(stand_z) + 0.69;
            self.players.items[player_index].position = .{ _f64(bank_x), _f64(bank_y), stand_z };
            self.players.items[player_index].yaw_rad = atan2Rad(aim_dx, aim_dy);
            self.players.items[player_index].pitch_rad = if (is_crest)
                -0.68
            else
                atan2Rad(look_z_m - eye_z_m, aim_horiz);
            return bufPrint(
                out_reply,
                "Waterfall ({s}) at ({d:.0}, {d:.0}, {d:.0})",
                .{ spot_arg, bank_x, bank_y, stand_z },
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
/// What the numbers in an archive mean. 2: blocks a third of a meter high. 3: land with lakes and thin trunks. 4: a
/// checksum of all the rest at the end.
pub const world_archive_version: u32 = 4;
/// The oldest that still opens: the land in it is today's.
const oldest_archive_version: u32 = 3;
const first_version_with_checksum: u32 = 4;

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
/// Called by `ClientApp.saveOrExportActiveWorld` (`cubyz.zig`) when the player saves the world on this
/// device, or asks for it as a file.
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
    const checksum: u32 = Crc32.hash(uncompressed_archive.items);
    try appendLeInt(allocator, &uncompressed_archive, u32, checksum);
    return voxel.deflateBytes(allocator, uncompressed_archive.items);
}

/// Reads each chunk of a region once, so that the land never meets one that cannot be read.
fn checkRegion(allocator: Allocator, encoded: []const u8) !void {
    var region: RegionFile = try .decode(allocator, .{ .world_x = 0, .world_y = 0, .world_z = 0 }, encoded);
    defer region.deinit(allocator);
    for (region.chunk_blobs) |blob| {
        if (blob.len > 0) {
            var grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(allocator, blob);
            grid.deinit(allocator);
        }
    }
}

/// Inflate and verify a `.cubyzsave` archive, write every validated `.region` blob into
/// `virtual_fs`, and return the restored world header (`name`, `seed`, `time`, `region_file_count`).
/// Called by `ClientApp.openSave` (`cubyz.zig`) when a saved world opens again, and when a player
/// drags a save onto the window or picks one.
pub fn importWorldArchive(
    allocator: Allocator,
    virtual_fs: *VirtualFs,
    archive_bytes: []const u8,
) !WorldArchiveInfo {
    const unpacked: []u8 = try voxel.inflateBytes(allocator, archive_bytes);
    defer allocator.free(unpacked);

    if (unpacked.len < 8 or !eql(u8, unpacked[0..4], &world_archive_magic)) {
        return error.InvalidArchive;
    }
    const version: u32 = readInt(u32, unpacked[4..8], .little);
    if (version < oldest_archive_version) {
        return error.ArchiveTooOld;
    }
    if (version > world_archive_version) {
        return error.ArchiveTooNew;
    }
    var uncompressed_archive: []const u8 = unpacked;
    if (version >= first_version_with_checksum) {
        const checksum_at: usize = unpacked.len - 4;
        uncompressed_archive = unpacked[0..checksum_at];
        if (readInt(u32, unpacked[checksum_at..][0..4], .little) != Crc32.hash(uncompressed_archive)) {
            return error.InvalidArchive;
        }
    }
    if (uncompressed_archive.len < 26) {
        return error.InvalidArchive;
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
        const data: []const u8 = uncompressed_archive[cursor .. cursor + data_len];
        cursor += data_len;
        if (endsWith(u8, relative_path, ".region")) {
            try checkRegion(allocator, data);
        }
        try virtual_fs.writeFile(relative_path, data);
    }
    if (cursor != uncompressed_archive.len) {
        return error.InvalidArchive;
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

test "what was dug and built in a column is back when the column comes again" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 774411, &block_reg, &item_reg);
    defer world.deinit();

    // Nothing was saved yet, neither here nor in the region beside.
    const column: voxel.ChunkPosition = .{ .world_x = -32, .world_y = 64, .world_z = 0 };
    const untouched: voxel.ChunkPosition = .{ .world_x = -64, .world_y = 64, .world_z = 0 };
    const elsewhere: voxel.ChunkPosition = .{ .world_x = 128, .world_y = 64, .world_z = 0 };
    for ([_]voxel.ChunkPosition{ column, untouched, elsewhere }) |pos| {
        try world.restoreSavedChunks(&vfs, pos);
    }
    try expectEqual(0, world.loaded_chunks.count());

    // On the bedrock, over the ground, in the chunk above that one, and on the top of a tower.
    const planks: voxel.Block = .fromType(block_reg.built_ins.oak_planks);
    const heights = [_]i32{ -380, 40, 70, 1300 };
    for (heights) |world_z| {
        try world.setBlock(&vfs, -5, 77, world_z, planks);
    }
    try world.setBlock(&vfs, 130, 77, 40, planks);
    for ([_]voxel.ChunkPosition{ column, elsewhere }) |pos| {
        for (heights) |world_z| {
            const chunk_pos: voxel.ChunkPosition =
                .fromWorldPos(.{ pos.world_x, pos.world_y, world_z }, .lod_1);
            _ = try world.evictChunk(&vfs, chunk_pos);
        }
    }
    try expectEqual(0, world.loaded_chunks.count());

    // One of them is there already, changed since, and is left as it is.
    const birch: voxel.Block = .fromType(block_reg.built_ins.birch_log);
    try world.setBlock(&vfs, -5, 77, 70, birch);
    const loaded_before: u64 = world.total_chunks_loaded_from_disk;
    try world.restoreSavedChunks(&vfs, column);
    try expectEqual(heights.len, world.loaded_chunks.count());
    try expectEqual(loaded_before + heights.len - 1, world.total_chunks_loaded_from_disk);
    for (heights) |world_z| {
        const place: [3]i32 = .{ -5, 77, world_z };
        const chunk: *const voxel.Chunk = world.loaded_chunks.get(.fromWorldPos(place, .lod_1)).?;
        try expect(!chunk.is_natural and chunk.is_modified == (world_z == 70));
        const expected: voxel.Block = if (world_z == 70) birch else planks;
        try expectEqual(expected, world.getLoadedBlock(-5, 77, world_z).?);
    }
    try world.restoreSavedChunks(&vfs, column);
    try world.restoreSavedChunks(&vfs, untouched);
    try expectEqual(heights.len, world.loaded_chunks.count());
    // A file that was looked for before it was written is found.
    try world.restoreSavedChunks(&vfs, elsewhere);
    try expectEqual(heights.len + 1, world.loaded_chunks.count());
    try expectEqual(planks, world.getLoadedBlock(130, 77, 40).?);
}

test "a box of blocks is filled across chunks, and nothing around it" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();

    // High up in the air, over the corner of eight chunks.
    const stone: voxel.Block = .fromType(block_reg.built_ins.stone);
    const box: voxel.BlockBox = .{ .low = .{ -2, 30, 1023 }, .high = .{ 0, 32, 1025 } };
    try world.setBlocks(&vfs, box, stone);
    try expectEqual(8, world.loaded_chunks.count());
    for (0..5 * 5 * 5) |which| {
        const place: [3]i32 = .{
            box.low[0] - 1 + _i32(which % 5),
            box.low[1] - 1 + _i32((which / 5) % 5),
            box.low[2] - 1 + _i32(which / 25),
        };
        const expected: voxel.Block = if (box.holds(place)) stone else .air;
        const found: voxel.Block = world.getLoadedBlock(place[0], place[1], place[2]) orelse .air;
        try expectEqual(expected, found);
    }
    var chunk_iter: ServerWorld.ChunkMap.ValueIterator = world.loaded_chunks.valueIterator();
    while (chunk_iter.next()) |chunk_ptr| {
        try expect(chunk_ptr.*.is_modified and !chunk_ptr.*.is_natural);
    }
}

test "the ground of a column is known once one of its chunks was made" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();

    const deep_down: voxel.ChunkPosition = .{ .world_x = 64, .world_y = -96, .world_z = -320 };
    try expectEqual(null, world.groundOf(deep_down));
    const chunk: *const voxel.Chunk = try world.getOrGenerateChunk(&vfs, deep_down);
    try expect(chunk.is_natural);
    const ground: voxel.GroundSpan = world.groundOf(deep_down).?;
    try expectEqual(ground, world.groundOf(deep_down.beside(.{ 0, 0, 20 })).?);
    try expectEqual(null, world.groundOf(deep_down.beside(.{ 1, 0, 0 })));
    for (0..32 * 32) |which| {
        const surface: i32 = world.terrain_generator.sampleColumn(
            deep_down.world_x + _i32(which / 32),
            deep_down.world_y + _i32(which % 32),
        ).surface_height;
        try expect(ground.low <= @max(surface, world.terrain_generator.sea_level_z) and ground.high >= surface);
    }
}

test "a world from the time of other land or larger blocks is refused, not read wrongly" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();
    try world.setBlock(&vfs, 1, 1, 1000, .fromType(block_reg.built_ins.stone));
    const archive: []u8 = try exportWorldArchive(testing_allocator, &world, &vfs, "Old");
    defer testing_allocator.free(archive);

    const plain: []u8 = try voxel.inflateBytes(testing_allocator, archive);
    defer testing_allocator.free(plain);
    try expectEqual(world_archive_version, readInt(u32, plain[4..8], .little));
    var empty_vfs: VirtualFs = .initMemory(testing_allocator);
    defer empty_vfs.deinit();
    writeInt(u32, plain[4..8], oldest_archive_version - 1, .little);
    const older: []u8 = try voxel.deflateBytes(testing_allocator, plain);
    defer testing_allocator.free(older);
    try expectError(error.ArchiveTooOld, importWorldArchive(testing_allocator, &empty_vfs, older));
    // One that a later game has made must not be taken for an old one, which a new world may replace.
    writeInt(u32, plain[4..8], world_archive_version + 1, .little);
    const newer: []u8 = try voxel.deflateBytes(testing_allocator, plain);
    defer testing_allocator.free(newer);
    try expectError(error.ArchiveTooNew, importWorldArchive(testing_allocator, &empty_vfs, newer));
    try expectEqual(0, empty_vfs.memory.files.count());

    const region_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 896 };
    const region: *const RegionFile = world.region_cache.get(region_pos).?;
    const encoded: []u8 = try region.encode(testing_allocator);
    defer testing_allocator.free(encoded);
    var decoded: RegionFile = try .decode(testing_allocator, region_pos, encoded);
    decoded.deinit(testing_allocator);
    writeInt(u32, encoded[0..4], region_format_version - 1, .little);
    try expectError(error.CorruptRegionFile, RegionFile.decode(testing_allocator, region_pos, encoded));
}

test "a damaged save is refused as a whole, and one without a checksum never stops the land" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();
    try world.setBlock(&vfs, 1, 1, 100, .fromType(block_reg.built_ins.stone));
    try world.setBlock(&vfs, 40, 1, 100, .fromType(block_reg.built_ins.torch));
    const archive: []u8 = try exportWorldArchive(testing_allocator, &world, &vfs, "Storm");
    defer testing_allocator.free(archive);
    const plain: []u8 = try voxel.inflateBytes(testing_allocator, archive);
    defer testing_allocator.free(plain);

    // One wrong bit in what is packed. In the few bits behind the end of the stream it does no harm.
    var refused_count: usize = 0;
    var tried_count: usize = 0;
    var place: usize = 0;
    while (place < archive.len) : (place += 7) {
        archive[place] ^= 0x10;
        defer archive[place] ^= 0x10;
        var into: VirtualFs = .initMemory(testing_allocator);
        defer into.deinit();
        tried_count += 1;
        if (importWorldArchive(testing_allocator, &into, archive)) |_| {
            const again: []u8 = try voxel.inflateBytes(testing_allocator, archive);
            defer testing_allocator.free(again);
            try expect(eql(u8, plain, again));
        } else |_| {
            try expectEqual(0, into.memory.files.count());
            refused_count += 1;
        }
    }
    try expect(tried_count > 50 and refused_count + 1 >= tried_count);

    // The archives of December 24 hold no checksum. A wrong bit may pass there, but then all the land can be read.
    const bare: []u8 = plain[0 .. plain.len - 4];
    writeInt(u32, bare[4..8], oldest_archive_version, .little);
    var opened_count: usize = 0;
    place = 8;
    while (place < bare.len) : (place += 11) {
        bare[place] ^= 0x10;
        defer bare[place] ^= 0x10;
        const bent: []u8 = try voxel.deflateBytes(testing_allocator, bare);
        defer testing_allocator.free(bent);
        var into: VirtualFs = .initMemory(testing_allocator);
        defer into.deinit();
        const info: WorldArchiveInfo = importWorldArchive(testing_allocator, &into, bent) catch continue;
        opened_count += 1;
        var opened: ServerWorld = .init(testing_allocator, info.world_seed, &block_reg, &item_reg);
        defer opened.deinit();
        for ([_]i32{ 0, 32 }) |world_x| {
            try opened.restoreSavedChunks(&into, .{ .world_x = world_x, .world_y = 0, .world_z = 0 });
        }
    }
    try expect(opened_count > 0);
    const whole: []u8 = try voxel.deflateBytes(testing_allocator, bare);
    defer testing_allocator.free(whole);
    var into: VirtualFs = .initMemory(testing_allocator);
    defer into.deinit();
    const info: WorldArchiveInfo = try importWorldArchive(testing_allocator, &into, whole);
    try expectEqualStrings("Storm", info.nameSlice());
    // One that says it holds fewer files than there are would lose the rest without a word.
    const count_at: usize = 26 + "Storm".len;
    try expectEqual(info.region_file_count, readInt(u32, bare[count_at..][0..4], .little));
    writeInt(u32, bare[count_at..][0..4], info.region_file_count - 1, .little);
    const fewer: []u8 = try voxel.deflateBytes(testing_allocator, bare);
    defer testing_allocator.free(fewer);
    try expectError(error.InvalidArchive, importWorldArchive(testing_allocator, &into, fewer));
}

/// How many blocks of `block_type` there are in `box`.
fn countIn(world: *const ServerWorld, box: voxel.BlockBox, block_type: u16) usize {
    var count: usize = 0;
    var world_x: i32 = box.low[0];
    while (world_x <= box.high[0]) : (world_x += 1) {
        var world_y: i32 = box.low[1];
        while (world_y <= box.high[1]) : (world_y += 1) {
            var world_z: i32 = box.low[2];
            while (world_z <= box.high[2]) : (world_z += 1) {
                const block: voxel.Block = world.getLoadedBlock(world_x, world_y, world_z) orelse .air;
                count += @intFromBool(block.typ == block_type);
            }
        }
    }
    return count;
}

test "a stroke takes the one block it hits, a hand fills only what is empty, and a blade takes only what grows" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    const built_ins: *const voxel.BuiltInBlocks = &block_reg.built_ins;
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();

    // Up in the air, over the corner of four chunks: a floor of grass, a trunk of one block on it, and leaves all
    // around the trunk. Beside them water.
    const all: voxel.BlockBox = .{ .low = .{ -8, -8, 1000 }, .high = .{ 8, 8, 1012 } };
    try world.setBlocks(&vfs, all, .air);
    try world.setBlocks(&vfs, .{ .low = .{ -8, -8, 1000 }, .high = .{ 8, 8, 1000 } }, .fromType(built_ins.grass));
    try world.setBlocks(&vfs, .around(.{ 0, 0, 1004 }, 3), .fromType(built_ins.spruce_leaves));
    try world.setBlocks(&vfs, .{ .low = .{ 0, 0, 1001 }, .high = .{ 0, 0, 1007 } }, .fromType(built_ins.spruce_log));
    try world.setBlock(&vfs, 6, 6, 1001, .fromType(built_ins.water));
    const leaves_at_first: u32 = 7 * 7 * 7 - 7;
    try expectEqual(leaves_at_first, countIn(&world, all, built_ins.spruce_leaves));

    // One stroke, one block, whatever it is. The same edit again, as it comes back from a server, changes nothing.
    const into_ground: Edit = world.strokeAt(.{ 5, 5, 1000 }).?;
    try expectEqual(voxel.BlockBox{ .low = .{ 5, 5, 1000 }, .high = .{ 5, 5, 1000 } }, into_ground.box);
    for ([_]u32{ 1, 0 }) |changed| {
        try expectEqual(changed, try world.apply(&vfs, into_ground));
        try expectEqual(17 * 17 - 1, countIn(&world, all, built_ins.grass));
    }
    try expectEqual(1, try world.apply(&vfs, world.strokeAt(.{ 0, 0, 1007 }).?));
    try expectEqual(6, countIn(&world, all, built_ins.spruce_log));
    try expectEqual(1, try world.apply(&vfs, world.strokeAt(.{ 3, 3, 1001 }).?));
    try expectEqual(leaves_at_first - 1, countIn(&world, all, built_ins.spruce_leaves));

    // A hand sets one block down where there is air or water, and none in the place of another.
    const planks: voxel.Block = .fromType(built_ins.oak_planks);
    for ([_][3]i32{ .{ 5, 5, 1000 }, .{ 6, 6, 1001 }, .{ 0, 0, 1003 }, .{ -6, 6, 1000 } }, 0..) |at, which| {
        try expectEqual(@intFromBool(which < 2), try world.apply(&vfs, .setDown(at, planks)));
    }
    try expectEqual(2, countIn(&world, all, built_ins.oak_planks));
    try expectEqual(0, countIn(&world, all, built_ins.water));
    try expectEqual(6, countIn(&world, all, built_ins.spruce_log));
    try expectEqual(17 * 17 - 1, countIn(&world, all, built_ins.grass));

    // A blade swung low at the trunk's side: of the 81 blocks whose middles lie within two and a half of the one it
    // hits, the 9 of the ground stay, and the 4 of the trunk above it.
    const swath: Edit = world.swathAt(.{ -1, 0, 1002 }).?;
    try expect(swath.hasSoundBox());
    var expected: u32 = 0;
    for (0..125) |which| {
        const from: [3]i32 = .{ _i32(which / 25) - 2, _i32((which / 5) % 5) - 2, _i32(which % 5) - 2 };
        const is_in_ball: bool = from[0] * from[0] + from[1] * from[1] + from[2] * from[2] <= 6;
        const at: [3]i32 = .{ from[0] - 1, from[1], from[2] + 1002 };
        const block: voxel.Block = world.getLoadedBlock(at[0], at[1], at[2]).?;
        expected += @intFromBool(is_in_ball and block.typ == built_ins.spruce_leaves);
    }
    try expectEqual(expected, try world.apply(&vfs, swath));
    try expectEqual(81 - 9 - 4, expected);
    try expectEqual(leaves_at_first - 1 - expected, countIn(&world, all, built_ins.spruce_leaves));
    try expectEqual(6, countIn(&world, all, built_ins.spruce_log));
    try expectEqual(17 * 17 - 1, countIn(&world, all, built_ins.grass));

    // Nothing to take in the air, in water, or of the bedrock, and nothing to clear but what grows.
    const at: [3]i32 = .{ 7, -7, 1009 };
    try expectEqual(null, world.strokeAt(at));
    for ([_]u16{ built_ins.water, built_ins.bedrock }) |block_type| {
        try world.setBlock(&vfs, at[0], at[1], at[2], .fromType(block_type));
        try expectEqual(null, world.strokeAt(at));
    }
    try expectEqual(null, world.swathAt(at));
    try expectEqual(null, world.swathAt(.{ 0, 0, 1003 }));
    try expectEqual(null, world.swathAt(.{ -7, 7, 1000 }));
}

test "a hand strips the whole bush, and only that one" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();

    // A cross of leaves over the corner of four chunks, and a second bush two blocks away from it.
    const bush: voxel.Block = .fromType(block_reg.built_ins.berry_bush);
    const around: voxel.BlockBox = .{ .low = .{ -8, -8, 1000 }, .high = .{ 8, 8, 1008 } };
    try world.setBlocks(&vfs, .{ .low = .{ -2, 0, 1000 }, .high = .{ 2, 0, 1002 } }, bush);
    try world.setBlocks(&vfs, .{ .low = .{ 0, -2, 1000 }, .high = .{ 0, 2, 1003 } }, bush);
    try world.setBlocks(&vfs, .{ .low = .{ 4, 0, 1000 }, .high = .{ 6, 0, 1002 } }, bush);
    const edit: Edit = world.bushAt(.{ -2, 0, 1001 }).?;
    try expectEqual(voxel.BlockBox{ .low = .{ -2, -2, 1000 }, .high = .{ 2, 2, 1003 } }, edit.box);
    try expect(edit.hasSoundBox());
    _ = try world.apply(&vfs, edit);
    try expectEqual(9, countIn(&world, around, bush.typ));
    try expectEqual(null, world.bushAt(.{ -2, 0, 1001 }));

    // A hedge without an end is taken as far as an edit goes.
    try world.setBlocks(&vfs, .{ .low = .{ -30, 20, 1000 }, .high = .{ 30, 21, 1000 } }, bush);
    const piece: Edit = world.bushAt(.{ 0, 20, 1000 }).?;
    try expect(piece.hasSoundBox() and piece.box.holds(.{ 0, 20, 1000 }));
    try expectEqual(Edit.widest, piece.box.high[0] - piece.box.low[0] + 1);

    // What nobody can have done is refused: a box turned round, one without end, one at the end of all numbers, and a
    // block that does not exist.
    const chunk_count: usize = world.loaded_chunks.count();
    const end: i32 = 2_147_483_647;
    var forged: [4]Edit = @splat(edit);
    forged[0].box.high[1] = forged[0].box.low[1] - 1;
    forged[1].box = .{ .low = @splat(-end - 1), .high = @splat(end) };
    forged[2].box = .{ .low = @splat(end - 1), .high = @splat(end) };
    forged[3].block.typ = @intCast(block_reg.specs.items.len);
    for (forged) |unsound| {
        for ([_]Edit.Kind{ .take, .put }) |kind| {
            var tried: Edit = unsound;
            tried.kind = kind;
            try expectError(error.InvalidEdit, world.apply(&vfs, tried));
        }
    }
    try expectEqual(chunk_count, world.loaded_chunks.count());
}

test "whoever joins is told of every chunk that was changed, loaded or saved, once" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 5, &block_reg, &item_reg);
    defer world.deinit();

    const planks: voxel.Block = .fromType(block_reg.built_ins.oak_planks);
    const places = [_][3]i32{ .{ 5, 5, 700 }, .{ -40, 5, 700 }, .{ 200, -70, 1000 } };
    for (places) |place| {
        try world.setBlock(&vfs, place[0], place[1], place[2], planks);
    }
    const natural: voxel.ChunkPosition = .{ .world_x = 64, .world_y = 0, .world_z = 0 };
    _ = try world.getOrGenerateChunk(&vfs, natural);
    // One is saved and still there, one is saved and gone.
    _ = try world.saveModifiedRegions(&vfs);
    try expect(try world.evictChunk(&vfs, .fromWorldPos(places[1], .lod_1)));

    var changed: ArrayList(voxel.ChunkPosition) = .empty;
    defer changed.deinit(testing_allocator);
    try world.listChangedChunks(testing_allocator, &changed);
    try expectEqual(places.len, changed.items.len);
    for (places) |place| {
        const pos: voxel.ChunkPosition = .fromWorldPos(place, .lod_1);
        var times: usize = 0;
        for (changed.items) |listed| {
            times += @intFromBool(listed.eqlPos(pos));
        }
        try expectEqual(1, times);
        const blob: []u8 = (try world.packedChunk(testing_allocator, pos)).?;
        defer testing_allocator.free(blob);
        var grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(testing_allocator, blob);
        defer grid.deinit(testing_allocator);
        try expectEqual(planks, grid.getBlock(.fromWorldCoords(place[0], place[1], place[2])));
    }
    try expectEqual(null, try world.packedChunk(testing_allocator, natural.beside(.{ 40, 0, 0 })));
}

test "loadAllSavedRegions finds saved chunks and setBlockOverride converges conflicting puts" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();

    const far_place: [3]i32 = .{ 325, 10, 40 };
    const far_cpos: voxel.ChunkPosition = .fromWorldPos(far_place, .lod_1);
    const planks: voxel.Block = .fromType(block_reg.built_ins.oak_planks);
    const cobble: voxel.Block = .fromType(block_reg.built_ins.cobblestone);

    {
        var first_session: ServerWorld = .init(testing_allocator, 19, &block_reg, &item_reg);
        defer first_session.deinit();
        try first_session.setBlock(&vfs, far_place[0], far_place[1], far_place[2], planks);
        _ = try first_session.saveModifiedRegions(&vfs);
    }

    // Reopen in a fresh ServerWorld where `region_cache` is initially empty (simulating saved-world reload).
    var reopened: ServerWorld = .init(testing_allocator, 19, &block_reg, &item_reg);
    defer reopened.deinit();
    var before_load: ArrayList(voxel.ChunkPosition) = .empty;
    defer before_load.deinit(testing_allocator);
    try reopened.listChangedChunks(testing_allocator, &before_load);
    try expectEqual(@as(usize, 0), before_load.items.len);

    try reopened.loadAllSavedRegions(&vfs);
    var after_load: ArrayList(voxel.ChunkPosition) = .empty;
    defer after_load.deinit(testing_allocator);
    try reopened.listChangedChunks(testing_allocator, &after_load);
    try expectEqual(@as(usize, 1), after_load.items.len);
    try expect(after_load.items[0].eqlPos(far_cpos));

    // Concurrent `.put` conflict: guest placed cobblestone while host won with oak planks.
    var guest: ServerWorld = .init(testing_allocator, 19, &block_reg, &item_reg);
    defer guest.deinit();
    var guest_vfs: VirtualFs = .initMemory(testing_allocator);
    defer guest_vfs.deinit();
    try guest.setBlock(&guest_vfs, 5, 5, 1002, cobble);
    try expectEqual(cobble, guest.getLoadedBlock(5, 5, 1002).?);
    try expect(try guest.setBlockOverride(&guest_vfs, .{ 5, 5, 1002 }, planks));
    try expectEqual(planks, guest.getLoadedBlock(5, 5, 1002).?);
    // Re-applying identical authoritative block is a zero-work no-op.
    try expect(!try guest.setBlockOverride(&guest_vfs, .{ 5, 5, 1002 }, planks));
}

test "evictChunk flushes pending fence neighbor updates before saving" {
    var block_reg: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer block_reg.deinit();
    var item_reg: items.ItemRegistry = .init(testing_allocator);
    defer item_reg.deinit();
    var vfs: VirtualFs = .initMemory(testing_allocator);
    defer vfs.deinit();
    var world: ServerWorld = .init(testing_allocator, 23, &block_reg, &item_reg);
    defer world.deinit();

    const fence: voxel.Block = .fromType(block_reg.built_ins.oak_fence);
    try world.setBlock(&vfs, 10, 10, 40, fence);
    try world.setBlock(&vfs, 11, 10, 40, fence);
    // Evict immediately BEFORE `tick()` runs: `evictChunk` must flush pending fence arms first!
    const cpos: voxel.ChunkPosition = .fromWorldPos(.{ 10, 10, 40 }, .lod_1);
    try expect(try world.evictChunk(&vfs, cpos));

    _ = try world.getOrGenerateChunk(&vfs, cpos);
    const reloaded_a: voxel.Block = world.getLoadedBlock(10, 10, 40).?;
    const reloaded_b: voxel.Block = world.getLoadedBlock(11, 10, 40).?;
    try expect(reloaded_a.data != 0);
    try expect(reloaded_b.data != 0);
}
