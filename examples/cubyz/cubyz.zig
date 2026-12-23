//! Cubyz Pure-Zig Voxel Sandbox -- Root App, Headless Server & Benchmarks (examples/cubyz/cubyz.zig)
//!
//! This single entry point wears two hats controlled by `cubyz_opts.enable_client`:
//!   - `cubyz` (native Vulkan + WebGPU/WASM): compiles `ClientApp`, wiring together the 3D HDR
//!     renderer (`renderer.zig`), game menus & HUD (`game_ui.zig`), `zimrphysics` player & rigid-body
//!     sandbox (`physics.zig`), animated creatures/drops/particles (`entities_fx.zig`), procedural
//!     audio (`VoxelAudio`), off-thread `zimr.jobs` chunk workers (`kernels.zig`), OPFS/archive saves,
//!     and live encrypted WebSocket cross-play (`RemoteServerLink`);
//!   - `cubyz-server` (dedicated headless binary): skips `ClientApp` completely so the server builds
//!     with zero C dependencies (`link_libc = false`, `link_libcpp = false`), zero GPU/UI imports,
//!     and supports `--smoke`, `--bench`, and `--listen --port <u16>`.
//!
//! Architectural invariant: ZERO mutable module globals anywhere in `examples/cubyz/`.
//! Every subsystem is owned explicitly by a struct (`AssetStore`, `ServerSession`, `ClientApp.AppState`)
//! passed down by pointer, so multiple worlds or test harnesses coexist cleanly with full leak checks.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const bufPrint = std.fmt.bufPrint;
const cubyz_opts = @import("cubyz_opts");
const zm = @import("zm");
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const clamp = zm.clamp;
const floori = zm.floori;
const dot = zm.dot;
const net_core = if (cubyz_opts.enable_client) @import("zimr").net else @import("net_core");

pub const voxel = @import("voxel.zig");
pub const items = @import("items.zig");
pub const terrain = @import("terrain.zig");
pub const world_sim = @import("world_sim.zig");
pub const net_protocol = @import("net_protocol.zig");
pub const meshing = @import("meshing.zig");
pub const physics = @import("physics.zig");
pub const entities_fx = @import("entities_fx.zig");
pub const backcountry = @import("backcountry.zig");
pub const chat_log = @import("chat_log.zig");
pub const touch_controls = @import("touch_controls.zig");
pub const wilderness_audio = @import("wilderness_audio.zig");
pub const cubyz_compute = @import("cubyz_compute.zig");
pub const fire_occupancy = @import("fire_occupancy.zig");
pub const texture_levels = @import("texture_levels.zig");
const closed_seams = @import("shaders/closed_seams.zig");
const crisp_texels = @import("shaders/crisp_texels.zig");
const distance_fog = @import("shaders/distance_fog.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const File = Io.File;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const trim = std.mem.trim;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const indexOf = std.mem.indexOf;
const refAllDecls = std.testing.refAllDecls;
const testing_allocator = std.testing.allocator;

/// Launch parameters for a `ServerSession` (populated either from CLI flags via `parseServerArgs`
/// or from a world selection card in `ClientApp.launchSelectedWorld`).
pub const GameSettings = struct {
    world_name: []const u8 = "default",
    world_seed: u64 = 0x5A17_C0B12,
    save_dir: ?[]const u8 = null,
    tick_count: u32 = 20,
    spawn_radius_chunks: i32 = 1,
    smoke_mode: bool = true,
    listen_ws: bool = false,
    bench_mode: bool = false,
    listen_port: u16 = 47649,
};

/// Explicit, zero-global owner of all immutable block, item, and crafting recipe registries.
/// Heap-allocated inside `ServerSession.init` so `ServerWorld` holds stable pointers to `&blocks`
/// and `&items_reg` even when `ServerSession` itself is moved by value.
pub const AssetStore = struct {
    blocks: voxel.BlockRegistry,
    items_reg: items.ItemRegistry,
    recipes: items.RecipeBook,

    /// Populate all built-in blocks, items, and crafting recipes in dependency order.
    pub fn initDefault(allocator: Allocator) Allocator.Error!AssetStore {
        var blocks: voxel.BlockRegistry = try .initDefault(allocator);
        errdefer blocks.deinit();
        var items_reg: items.ItemRegistry = try .initDefault(allocator, &blocks);
        errdefer items_reg.deinit();
        var recipes: items.RecipeBook = try .initDefault(allocator, &items_reg);
        errdefer recipes.deinit();

        return .{
            .blocks = blocks,
            .items_reg = items_reg,
            .recipes = recipes,
        };
    }

    /// Release recipes, items, and block registries in reverse init order.
    pub fn deinit(self: *AssetStore) void {
        self.recipes.deinit();
        self.items_reg.deinit();
        self.blocks.deinit();
    }
};

/// Self-contained running Cubyz world pairing an `AssetStore`, its backing `VirtualFs` (in-memory
/// or native disk directory), and the live `ServerWorld`. Owned by `ClientApp.AppState` in
/// singleplayer/remote sessions and created directly by `runHeadlessSmoke`, `runReleaseBenchmarks`,
/// and `runWebSocketDedicatedServer`.
pub const ServerSession = struct {
    allocator: Allocator,
    settings: GameSettings,
    assets: *AssetStore,
    vfs: world_sim.VirtualFs,
    world: world_sim.ServerWorld,

    /// Create a fresh world session backed either by `settings.save_dir` on native disk or an
    /// in-memory `VirtualFs` when `save_dir == null`.
    pub fn init(
        allocator: Allocator,
        io: ?Io,
        settings: GameSettings,
    ) !ServerSession {
        const assets_ptr: *AssetStore = try allocator.create(AssetStore);
        errdefer allocator.destroy(assets_ptr);
        assets_ptr.* = try AssetStore.initDefault(allocator);
        errdefer assets_ptr.deinit();

        var vfs: world_sim.VirtualFs = blk: {
            if (settings.save_dir) |dir_path| {
                const active_io: Io = io orelse return error.MissingIoForNativeSaveDir;
                break :blk world_sim.VirtualFs.initNativeDir(active_io, dir_path);
            }
            break :blk world_sim.VirtualFs.initMemory(allocator);
        };
        errdefer vfs.deinit();

        const world: world_sim.ServerWorld = .init(
            allocator,
            settings.world_seed,
            &assets_ptr.blocks,
            &assets_ptr.items_reg,
        );

        return .{
            .allocator = allocator,
            .settings = settings,
            .assets = assets_ptr,
            .vfs = vfs,
            .world = world,
        };
    }

    /// Tear down the world, its virtual filesystem, and the heap-owned `AssetStore`.
    pub fn deinit(self: *ServerSession) void {
        self.world.deinit();
        self.vfs.deinit();
        self.assets.deinit();
        self.allocator.destroy(self.assets);
    }

    /// Pre-generate or load a `[-radius..+radius] x [-radius..+radius] x [0..1]` neighborhood of
    /// LOD 1 chunks around `(0, 0, 0)`. Called by `runHeadlessSmoke`.
    pub fn ensureSpawnAreaLoaded(self: *ServerSession, radius_chunks: i32) !usize {
        var loaded_count: usize = 0;
        var cx: i32 = -radius_chunks;
        while (cx <= radius_chunks) : (cx += 1) {
            var cy: i32 = -radius_chunks;
            while (cy <= radius_chunks) : (cy += 1) {
                var cz: i32 = 0;
                while (cz <= 1) : (cz += 1) {
                    const pos: voxel.ChunkPosition = .{
                        .world_x = cx * @as(i32, voxel.chunk_size),
                        .world_y = cy * @as(i32, voxel.chunk_size),
                        .world_z = cz * @as(i32, voxel.chunk_size),
                        .voxel_size = 1,
                    };
                    _ = try self.world.getOrGenerateChunk(&self.vfs, pos);
                    loaded_count += 1;
                }
            }
        }
        return loaded_count;
    }
};

/// Verification metrics returned by `runHeadlessSmoke`, printed by `cubyz-server --smoke`,
/// shown in the Multiplayer screen's "Test Local Handshake" button, and asserted in unit tests.
pub const SmokeSummary = struct {
    chunks_generated: u64 = 0,
    chunks_loaded_on_reload: u64 = 0,
    regions_written: usize = 0,
    ticks_simulated: u64 = 0,
    encrypted_bytes_sent: u64 = 0,
    encrypted_bytes_received: u64 = 0,
    reload_block_matches: bool = false,
    chunk_stream_matches: bool = false,
    slash_stats_ok: bool = false,
};

/// End-to-end headless verification exercised by `cubyz-server --smoke`, `runReleaseBenchmarks`,
/// the Multiplayer screen's "Test Local Handshake" button, and the unit test below.
/// Boots a `ServerSession`, generates spawn chunks, runs a full X25519 + ChaCha20-Poly1305 + MLDSA44
/// loopback session (streaming a chunk, placing a block, running `/stats`), ticks the 20 Hz world,
/// saves `.region` files, and reloads into a brand-new `ServerWorld` to prove disk/VFS persistence.
pub fn runHeadlessSmoke(
    allocator: Allocator,
    io: ?Io,
    settings: GameSettings,
) !SmokeSummary {
    var summary: SmokeSummary = .{};

    // First half: boot the server, generate spawn chunks, and exercise an encrypted loopback client.
    var session: ServerSession = try .init(allocator, io, settings);
    defer session.deinit();

    _ = try session.ensureSpawnAreaLoaded(settings.spawn_radius_chunks);

    var local_pair: net_core.LocalChannelPair = try .init(allocator, 64);
    defer local_pair.deinit();

    var client_keys: net_protocol.AccountKeyRing = try .initFromAccountPhrase(
        allocator,
        "cubyz smoke test deterministic account phrase",
    );
    defer client_keys.deinit();

    var client_conn: net_protocol.AuthenticatedSession = .init(.client, @splat(0x31));
    var server_conn: net_protocol.AuthenticatedSession = .init(.server, @splat(0x67));

    // Step 1a: X25519 hello exchange.
    const client_hello: []u8 = try client_conn.buildHelloFrame(allocator);
    defer allocator.free(client_hello);
    try local_pair.sendClientToServer(client_hello);

    const server_hello: []u8 = try server_conn.buildHelloFrame(allocator);
    defer allocator.free(server_hello);
    try local_pair.sendServerToClient(server_hello);

    const recv_c_hello: []u8 = local_pair.popServerFromClientOwned() orelse return error.SmokeMissingHello;
    defer allocator.free(recv_c_hello);
    try server_conn.processHelloFrame(recv_c_hello);

    const recv_s_hello: []u8 = local_pair.popClientFromServerOwned() orelse return error.SmokeMissingHello;
    defer allocator.free(recv_s_hello);
    try client_conn.processHelloFrame(recv_s_hello);

    // Step 1b: Post-quantum MLDSA44 transcript authentication.
    const auth_frame: []u8 = try client_conn.buildClientAuthFrame(
        allocator,
        "SmokePlayer",
        &client_keys,
        .mldsa44,
        null,
    );
    defer allocator.free(auth_frame);
    try local_pair.sendClientToServer(auth_frame);

    const recv_auth: []u8 = local_pair.popServerFromClientOwned() orelse return error.SmokeMissingAuth;
    defer allocator.free(recv_auth);
    const welcome_frame: []u8 = try server_conn.processClientAuthAndBuildWelcome(
        allocator,
        recv_auth,
        &session.world,
    );
    defer allocator.free(welcome_frame);
    try local_pair.sendServerToClient(welcome_frame);

    const recv_welcome: []u8 = local_pair.popClientFromServerOwned() orelse return error.SmokeMissingWelcome;
    defer allocator.free(recv_welcome);
    const welcome: net_protocol.WelcomeInfo = try client_conn.processWelcomeFrame(allocator, recv_welcome);

    // Step 1c: Request chunk (0, 0, 0) and verify decompressed palette matches server chunk.
    const target_chunk_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const req_frame: []u8 = try client_conn.buildChunkRequestFrame(allocator, target_chunk_pos);
    defer allocator.free(req_frame);

    var replies: ArrayList([]u8) = .empty;
    defer {
        for (replies.items) |r| {
            allocator.free(r);
        }
        replies.deinit(allocator);
    }
    try net_protocol.handleServerGameplayFrame(
        allocator,
        &server_conn,
        &session.world,
        &session.vfs,
        req_frame,
        &replies,
    );
    const chunk_pkt: net_protocol.DecodedPacket = try client_conn.openPacket(allocator, replies.items[0]);
    defer chunk_pkt.deinit(allocator);
    const chunk_data: net_protocol.ChunkDataPacket = try net_protocol.AuthenticatedSession.decodeChunkDataPayload(
        chunk_pkt.payload,
    );
    var client_grid: voxel.PaletteVoxelGrid = try .deserializeCompressed(
        allocator,
        chunk_data.compressed_voxels,
    );
    defer client_grid.deinit(allocator);
    const server_chunk: *voxel.Chunk = try session.world.getOrGenerateChunk(&session.vfs, target_chunk_pos);
    summary.chunk_stream_matches = server_chunk.getBlock(3, 9, 12).eql(
        client_grid.getBlock(voxel.LocalBlockPos.init(3, 9, 12)),
    );

    // Step 1d: Place oak planks via an encrypted block_update packet and consume the server echo.
    const marker_pos: [3]i32 = .{ 6, 7, 24 };
    const marker_block: voxel.Block = .{ .typ = session.assets.blocks.built_ins.oak_planks, .data = 0 };
    const edit_frame: []u8 = try client_conn.buildBlockUpdateFrame(allocator, marker_pos, marker_block);
    defer allocator.free(edit_frame);
    const edit_reply_idx: usize = replies.items.len;
    try net_protocol.handleServerGameplayFrame(
        allocator,
        &server_conn,
        &session.world,
        &session.vfs,
        edit_frame,
        &replies,
    );
    const edit_confirm_pkt: net_protocol.DecodedPacket = try client_conn.openPacket(
        allocator,
        replies.items[edit_reply_idx],
    );
    defer edit_confirm_pkt.deinit(allocator);
    if (edit_confirm_pkt.protocol_id != .block_update) {
        return error.SmokeUnexpectedReply;
    }

    // Step 1e: Execute `/stats` slash command over the encrypted chat channel.
    const stats_reply_idx: usize = replies.items.len;
    const stats_cmd: []u8 = try client_conn.buildChatFrame(allocator, welcome.player_id, "/stats");
    defer allocator.free(stats_cmd);
    try net_protocol.handleServerGameplayFrame(
        allocator,
        &server_conn,
        &session.world,
        &session.vfs,
        stats_cmd,
        &replies,
    );
    const stats_pkt: net_protocol.DecodedPacket = try client_conn.openPacket(
        allocator,
        replies.items[stats_reply_idx],
    );
    defer stats_pkt.deinit(allocator);
    const stats_chat: net_protocol.ChatPacket = try net_protocol.AuthenticatedSession.decodeChatPayload(
        stats_pkt.payload,
    );
    summary.slash_stats_ok = indexOf(u8, stats_chat.message, "Chunks loaded:") != null;

    // Step 1f: Run fixed 20 Hz simulation ticks and persist modified `.region` files.
    var tick_idx: u32 = 0;
    while (tick_idx < settings.tick_count) : (tick_idx += 1) {
        try session.world.tickSimulation(0.05);
    }

    summary.chunks_generated = session.world.total_chunks_generated;
    summary.ticks_simulated = session.world.tick_count;
    summary.regions_written = try session.world.saveModifiedRegions(&session.vfs);
    summary.encrypted_bytes_sent = client_conn.bytes_sent + server_conn.bytes_sent;
    summary.encrypted_bytes_received = client_conn.bytes_received + server_conn.bytes_received;

    // Second half: spin up a brand-new ServerWorld over the same VFS to prove `.region` persistence.
    var verify_world: world_sim.ServerWorld = .init(
        allocator,
        settings.world_seed,
        &session.assets.blocks,
        &session.assets.items_reg,
    );
    defer verify_world.deinit();

    const reloaded_chunk: *voxel.Chunk = try verify_world.getOrGenerateChunk(&session.vfs, target_chunk_pos);
    const reloaded_block: voxel.Block = reloaded_chunk.getBlock(6, 7, 24);
    summary.chunks_loaded_on_reload = verify_world.total_chunks_loaded_from_disk;
    summary.reload_block_matches = reloaded_block.eql(marker_block);

    return summary;
}

/// Parse CLI flags for `cubyz-server` (`--world`, `--seed`, `--save-dir`, `--ticks`,
/// `--spawn-radius`, `--smoke`, `--bench`, `--listen`, `--port`). Called by `runServerCli`.
pub fn parseServerArgs(args: []const [:0]const u8) !GameSettings {
    var settings: GameSettings = .{};
    var idx: usize = 1;
    while (idx < args.len) : (idx += 1) {
        const arg: []const u8 = args[idx];
        if (eql(u8, arg, "--smoke")) {
            settings.smoke_mode = true;
            continue;
        }
        if (eql(u8, arg, "--bench")) {
            settings.bench_mode = true;
            settings.smoke_mode = false;
            continue;
        }
        if (eql(u8, arg, "--listen")) {
            settings.listen_ws = true;
            settings.smoke_mode = false;
            continue;
        }
        if (idx + 1 >= args.len) {
            return error.OptionWithoutValue;
        }
        const value: []const u8 = args[idx + 1];
        idx += 1;
        if (eql(u8, arg, "--world")) {
            settings.world_name = value;
        } else if (eql(u8, arg, "--seed")) {
            settings.world_seed = try parseInt(u64, value, 10);
        } else if (eql(u8, arg, "--save-dir")) {
            settings.save_dir = value;
        } else if (eql(u8, arg, "--ticks")) {
            settings.tick_count = try parseInt(u32, value, 10);
        } else if (eql(u8, arg, "--spawn-radius")) {
            settings.spawn_radius_chunks = try parseInt(i32, value, 10);
        } else if (eql(u8, arg, "--port")) {
            settings.listen_port = try parseInt(u16, value, 10);
        } else {
            return error.UnknownOption;
        }
    }
    return settings;
}

/// Reproducible ReleaseSafe microbenchmark suite invoked via `cubyz-server --bench` (called from
/// `runServerCli`). Times all 6 core subsystems on dry forested terrain: terrain generation (64 chunks),
/// palette optimization + DEFLATE compression, RGB BFS lighting + AO face meshing, the 13-body
/// `zimrphysics` spawn sandbox, 100-body crate stacking, and the full MLDSA44 network smoke roundtrip.
pub fn runReleaseBenchmarks(
    allocator: Allocator,
    io: Io,
    out: *Io.Writer,
) !void {
    var assets: AssetStore = try .initDefault(allocator);
    defer assets.deinit();

    // 1. Procedural terrain generation (64 x 32^3 chunks = 2,097,152 voxels) centered on dry forested land
    //    spanning underground caves/ores (`cz = surface_cz - 1`) through rolling surface terrain + trees.
    const chunk_count: usize = 64;
    var chunks: [chunk_count]voxel.Chunk = undefined;
    var initialized_count: usize = 0;
    defer {
        var chunk_index: usize = 0;
        while (chunk_index < initialized_count) : (chunk_index += 1) {
            chunks[chunk_index].deinit(allocator);
        }
    }

    const terrain_gen: terrain.TerrainGenerator = .init(0x5A17_C0B12, &assets.blocks);
    var land_xy: [2]i32 = .{ 0, 0 };
    var ring: i32 = 0;
    find_land: while (ring <= 28) : (ring += 1) {
        var ring_y: i32 = -ring;
        while (ring_y <= ring) : (ring_y += 1) {
            var ring_x: i32 = -ring;
            while (ring_x <= ring) : (ring_x += 1) {
                const on_ring: bool = @abs(ring_x) == ring or @abs(ring_y) == ring;
                if (!on_ring) {
                    continue;
                }
                const sample: terrain.ColumnSample = terrain_gen.sampleColumn(ring_x * 16, ring_y * 16);
                const is_land: bool = (sample.biome.kind == .forest or sample.biome.kind == .plains) and
                    sample.surface_height >= terrain_gen.sea_level_z + 6;
                if (is_land) {
                    land_xy = .{ ring_x * 16, ring_y * 16 };
                    break :find_land;
                }
            }
        }
    }
    const base_chunk_x: i32 = @divFloor(land_xy[0], voxel.chunk_size) - 4;
    const base_chunk_y: i32 = @divFloor(land_xy[1], voxel.chunk_size) - 2;
    const land_surface_z: i32 = terrain_gen.sampleColumn(land_xy[0], land_xy[1]).surface_height;
    const base_chunk_z: i32 = @divFloor(land_surface_z, voxel.chunk_size) - 1;

    const gen_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    var offset_z: i32 = 0;
    while (offset_z < 2) : (offset_z += 1) {
        var offset_y: i32 = 0;
        while (offset_y < 4) : (offset_y += 1) {
            var offset_x: i32 = 0;
            while (offset_x < 8) : (offset_x += 1) {
                const chunk_pos: voxel.ChunkPosition = .{
                    .world_x = (base_chunk_x + offset_x) * voxel.chunk_size,
                    .world_y = (base_chunk_y + offset_y) * voxel.chunk_size,
                    .world_z = (base_chunk_z + offset_z) * voxel.chunk_size,
                    .voxel_size = 1,
                };
                chunks[initialized_count] = try voxel.Chunk.init(allocator, chunk_pos);
                try terrain_gen.generateChunkPure(allocator, &chunks[initialized_count]);
                initialized_count += 1;
            }
        }
    }
    const gen_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - gen_start_ts.nanoseconds, 0) / 1000);

    // 2. Palette optimization + pure-Zig DEFLATE chunk serialization across all 64 chunks.
    var total_raw_bytes: usize = 0;
    var total_deflate_bytes: usize = 0;
    const comp_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    for (&chunks) |*chunk| {
        try chunk.voxels.optimizePalette(allocator);
        total_raw_bytes += voxel.chunk_volume * @sizeOf(voxel.Block);
        const compressed_blob: []u8 = try chunk.voxels.serializeCompressed(allocator);
        total_deflate_bytes += compressed_blob.len;
        allocator.free(compressed_blob);
    }
    const comp_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - comp_start_ts.nanoseconds, 0) / 1000);

    // 3. Sky+torch RGB BFS lighting + 4-corner smooth AO face meshing across all 64 chunks.
    var light_grid: meshing.ChunkLightGrid = try .init(allocator);
    defer light_grid.deinit(allocator);
    var bfs_queue: ArrayList(u15) = .empty;
    defer bfs_queue.deinit(allocator);
    var opaque_faces: ArrayList(meshing.FaceData) = .empty;
    defer opaque_faces.deinit(allocator);
    var transparent_faces: ArrayList(meshing.FaceData) = .empty;
    defer transparent_faces.deinit(allocator);

    var total_opaque_faces: usize = 0;
    var total_transparent_faces: usize = 0;
    const mesh_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    for (&chunks) |*chunk| {
        opaque_faces.clearRetainingCapacity();
        transparent_faces.clearRetainingCapacity();
        try light_grid.solveForChunk(allocator, chunk, .{}, &assets.blocks, &bfs_queue);
        _ = try meshing.meshChunkPure(
            allocator,
            chunk,
            .{},
            &assets.blocks,
            &light_grid,
            &opaque_faces,
            &transparent_faces,
        );
        total_opaque_faces += opaque_faces.items.len;
        total_transparent_faces += transparent_faces.items.len;
    }
    const mesh_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - mesh_start_ts.nanoseconds, 0) / 1000);

    // 4. `zimrphysics` 60 Hz spawn sandbox (CharacterVirtual + 13 rigid bodies: boat, minecart, arch, ragdoll).
    var session: ServerSession = try .init(allocator, null, .{
        .world_name = "bench_world",
        .world_seed = 0x5A17_C0B12,
        .save_dir = null,
        .spawn_radius_chunks = 1,
    });
    defer session.deinit();
    const spawn_chunk_x: i32 = @divFloor(land_xy[0], voxel.chunk_size);
    const spawn_chunk_y: i32 = @divFloor(land_xy[1], voxel.chunk_size);
    const spawn_chunk_z: i32 = @divFloor(land_surface_z, voxel.chunk_size);
    var delta_cz: i32 = -1;
    while (delta_cz <= 1) : (delta_cz += 1) {
        var delta_cy: i32 = -1;
        while (delta_cy <= 1) : (delta_cy += 1) {
            var delta_cx: i32 = -1;
            while (delta_cx <= 1) : (delta_cx += 1) {
                _ = try session.world.getOrGenerateChunk(&session.vfs, .{
                    .world_x = (spawn_chunk_x + delta_cx) * voxel.chunk_size,
                    .world_y = (spawn_chunk_y + delta_cy) * voxel.chunk_size,
                    .world_z = (spawn_chunk_z + delta_cz) * voxel.chunk_size,
                    .voxel_size = 1,
                });
            }
        }
    }
    const spawn_z: f64 = _f64(@max(land_surface_z + 3, session.world.terrain_generator.sea_level_z + 3));
    var sandbox_phys: physics.VoxelPhysicsWorld = try .init(allocator, &session.world, .{
        _f64(land_xy[0]) + 0.5,
        _f64(land_xy[1]) + 0.5,
        spawn_z,
    });
    defer sandbox_phys.deinit();
    sandbox_phys.bindQueryPointers(&session.world);
    try sandbox_phys.populateSpawnSandbox(&session.world, &session.assets.items_reg, land_xy, land_surface_z);

    const sandbox_steps: u64 = 180;
    var sandbox_peak_contacts: usize = 0;
    const sandbox_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    var sandbox_step: u64 = 0;
    while (sandbox_step < sandbox_steps) : (sandbox_step += 1) {
        try sandbox_phys.stepSimulation(&session.world, .{ .move_forward = 0.5 }, 1.0 / 60.0);
        sandbox_peak_contacts = @max(sandbox_peak_contacts, sandbox_phys.phys_world.cache.normal_prev.count());
    }
    const sandbox_us: u64 = @intCast(
        @max(Io.Clock.now(.awake, io).nanoseconds - sandbox_start_ts.nanoseconds, 0) / 1000,
    );
    sandbox_phys.refreshTelemetry(0.0);
    const sandbox_sleeping: u32 = sandbox_phys.telemetry.sleeping_bodies;

    // 5. `zimrphysics` 100-body stacked rigid-body stress test on `Shape.voxel_grid` over dry land.
    var stack_phys: physics.VoxelPhysicsWorld = try .init(allocator, &session.world, .{
        _f64(land_xy[0]) - 8.0,
        _f64(land_xy[1]) - 8.0,
        spawn_z,
    });
    defer stack_phys.deinit();
    stack_phys.bindQueryPointers(&session.world);
    var stack_layer: usize = 0;
    while (stack_layer < 4) : (stack_layer += 1) {
        var grid_y: usize = 0;
        while (grid_y < 5) : (grid_y += 1) {
            var grid_x: usize = 0;
            while (grid_x < 5) : (grid_x += 1) {
                const body_world_x: f64 = _f64(land_xy[0]) + _f64(grid_x) * 1.15;
                const body_world_y: f64 = _f64(land_xy[1]) + _f64(grid_y) * 1.15;
                const body_world_z: f64 = spawn_z + 1.0 + _f64(stack_layer) * 0.92;
                _ = try stack_phys.phys_world.createBody(.{
                    .shape = stack_phys.crate_box_shape,
                    .position = stack_phys.worldToLocal(.{ body_world_x, body_world_y, body_world_z }),
                    .motion_type = .dynamic,
                    .override_mass = 15.0,
                    .friction = 0.65,
                    .restitution = 0.05,
                    .category = physics.collision_layer_dynamic,
                });
            }
        }
    }
    const stack_steps: u64 = 120;
    var stack_peak_contacts: usize = 0;
    const stack_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    var stack_step: u64 = 0;
    while (stack_step < stack_steps) : (stack_step += 1) {
        try stack_phys.stepSimulation(&session.world, .{}, 1.0 / 60.0);
        stack_peak_contacts = @max(stack_peak_contacts, stack_phys.phys_world.cache.normal_prev.count());
    }
    const stack_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - stack_start_ts.nanoseconds, 0) / 1000);

    // 6. Full X25519 + ChaCha20-Poly1305 + MLDSA44 encrypted session + chunk stream + .region reload.
    const net_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    const smoke: SmokeSummary = try runHeadlessSmoke(allocator, null, .{
        .world_name = "bench_net",
        .world_seed = 424242,
        .save_dir = null,
        .tick_count = 10,
        .spawn_radius_chunks = 0,
        .smoke_mode = true,
    });
    const net_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - net_start_ts.nanoseconds, 0) / 1000);

    const ratio_x10: u64 = if (total_deflate_bytes > 0)
        @intCast((@as(u128, total_raw_bytes) * 10) / total_deflate_bytes)
    else
        0;

    try out.print(
        "cubyz-bench (ReleaseSafe, 0 C deps, 0 globals, land_xy=({d},{d}) z={d}):\n" ++
            "  terrain_gen_64_chunks: {d} us total ({d} us/chunk)\n" ++
            "  palette_deflate_64:    {d} us total ({d} us/chunk, {d} B -> {d} B, {d}.{d}x ratio)\n" ++
            "  light_and_mesh_64:     {d} us total ({d} us/chunk, {d} opaque + {d} trans faces)\n" ++
            "  physics_sandbox_13b:   {d} us / {d} steps ({d} us/step, peak {d} contacts, {d} settled/asleep)\n" ++
            "  physics_stack_100b:    {d} us / {d} steps ({d} us/step, peak {d} contacts, 60 Hz budget = 16667 us)\n" ++
            "  net_mldsa44_smoke:     {d} us ({d} encrypted bytes, stream_ok={} reload_ok={})\n",
        .{
            land_xy[0],
            land_xy[1],
            land_surface_z,
            gen_us,
            gen_us / chunk_count,
            comp_us,
            comp_us / chunk_count,
            total_raw_bytes,
            total_deflate_bytes,
            ratio_x10 / 10,
            ratio_x10 % 10,
            mesh_us,
            mesh_us / chunk_count,
            total_opaque_faces,
            total_transparent_faces,
            sandbox_us,
            sandbox_steps,
            sandbox_us / sandbox_steps,
            sandbox_peak_contacts,
            sandbox_sleeping,
            stack_us,
            stack_steps,
            stack_us / stack_steps,
            stack_peak_contacts,
            net_us,
            smoke.encrypted_bytes_sent,
            smoke.chunk_stream_matches,
            smoke.reload_block_matches,
        },
    );
}

/// Run the live dedicated WebSocket server loop (`cubyz-server --listen --port <u16>`).
/// Pre-generates the spawn ring, accepts incoming desktop or browser WebSocket peers, hands each
/// peer to `net_protocol.serveWebSocketPeer`, and flushes modified `.region` files on disconnect.
fn runWebSocketDedicatedServer(
    allocator: Allocator,
    io: Io,
    settings: GameSettings,
    out: *Io.Writer,
) !void {
    var session: ServerSession = try .init(allocator, io, settings);
    defer session.deinit();

    // Pre-generate spawn ring around origin so first browser join streams instantly.
    const spawn_radius: i32 = settings.spawn_radius_chunks;
    var chunk_y: i32 = -spawn_radius;
    while (chunk_y <= spawn_radius) : (chunk_y += 1) {
        var chunk_x: i32 = -spawn_radius;
        while (chunk_x <= spawn_radius) : (chunk_x += 1) {
            _ = try session.world.getOrGenerateChunk(&session.vfs, .{
                .world_x = chunk_x * voxel.chunk_size,
                .world_y = chunk_y * voxel.chunk_size,
                .world_z = 0,
                .voxel_size = 1,
            });
        }
    }

    const bind_addr: Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 0, 0, 0, 0 }, .port = settings.listen_port } };
    var ws_server: net_core.WebSocketServer = try .listen(io, bind_addr);
    defer ws_server.deinit(io);

    try out.print(
        "cubyz-server listening on ws://0.0.0.0:{d} world='{s}' seed={d} (X25519+ChaCha20-Poly1305+MLDSA44)\n",
        .{ ws_server.localPort(), settings.world_name, settings.world_seed },
    );
    try out.flush();

    var conn_seq: u64 = 0;
    while (true) {
        var peer: net_core.WebSocketPeer = ws_server.accept(io) catch continue;
        defer peer.close(io);
        conn_seq += 1;
        var ephemeral_seed: [32]u8 = undefined;
        io.random(&ephemeral_seed);
        const peer_summary: net_protocol.PeerSessionSummary = net_protocol.serveWebSocketPeer(
            allocator,
            io,
            &peer,
            &session.world,
            &session.vfs,
            ephemeral_seed,
        ) catch |err| {
            try out.print("cubyz-server peer #{d} ended with {s}\n", .{ conn_seq, @errorName(err) });
            try out.flush();
            continue;
        };
        const regions_flushed: usize = session.world.saveModifiedRegions(&session.vfs) catch 0;
        try out.print(
            "cubyz-server peer #{d} player_id={d} rx={d}B tx={d}B regions_flushed={d}\n",
            .{
                conn_seq,
                peer_summary.player_id,
                peer_summary.bytes_received,
                peer_summary.bytes_sent,
                regions_flushed,
            },
        );
        try out.flush();
    }
}

/// Dispatch `cubyz-server` CLI execution into `--bench`, `--listen`, or the default `--smoke` pass.
/// Called by `main`.
fn runServerCli(init: std.process.Init, out: *Io.Writer) !void {
    const allocator: Allocator = init.gpa;
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    const settings: GameSettings = parseServerArgs(args) catch |err| {
        try out.print(
            "cubyz-server: {t}. Usage: cubyz-server [--world <name>] [--seed <u64>] " ++
                "[--save-dir <dir>] [--ticks <u32>] [--spawn-radius <i32>] " ++
                "[--smoke | --bench | --listen --port <u16>]\n",
            .{err},
        );
        return err;
    };

    if (settings.bench_mode) {
        try runReleaseBenchmarks(allocator, init.io, out);
        return;
    }

    if (settings.listen_ws) {
        try runWebSocketDedicatedServer(allocator, init.io, settings, out);
        return;
    }

    const summary: SmokeSummary = try runHeadlessSmoke(allocator, init.io, settings);
    try out.print(
        "cubyz-server world='{s}' seed={d} chunks_gen={d} chunks_reloaded={d} " ++
            "regions_written={d} ticks={d} enc_bytes={d} stream_ok={} reload_ok={} stats_ok={}\n",
        .{
            settings.world_name,
            settings.world_seed,
            summary.chunks_generated,
            summary.chunks_loaded_on_reload,
            summary.regions_written,
            summary.ticks_simulated,
            summary.encrypted_bytes_sent,
            summary.chunk_stream_matches,
            summary.reload_block_matches,
            summary.slash_stats_ok,
        },
    );

    const all_ok: bool = summary.chunk_stream_matches and summary.reload_block_matches and summary.slash_stats_ok;
    if (!all_ok) {
        return error.SmokeVerificationFailed;
    }
}

/// Process entry point for the standalone headless `cubyz-server` executable.
pub fn main(init: std.process.Init) !void {
    var out_buffer: [4096]u8 = undefined;
    var out_writer: File.Writer = File.stdout().writerStreaming(init.io, &out_buffer);
    const out: *Io.Writer = &out_writer.interface;
    try runServerCli(init, out);
    try out.flush();
}

/// Return true when every finer child chunk overlapping `coarse_pos`'s active vertical terrain
/// range (`[min_z, max_z)`) is already resident in `world.loaded_chunks`.
/// Called by `updateCoarseLodVisibility` to hide covered coarse LOD chunks (zero Z-fighting). It reads
/// a missing child as one that has not landed yet, so the streamer has to ask for every chunk of
/// every ring (`findNextMissingChunk`).
fn isCoarseChunkCoveredByFiner(
    world: *const world_sim.ServerWorld,
    coarse_pos: voxel.ChunkPosition,
    geom_min_z_world: i32,
    geom_max_z_world: i32,
) bool {
    if (coarse_pos.voxel_size <= 1) {
        return false;
    }
    const child_vs: u31 = coarse_pos.voxel_size >> 1;
    const child_span: i32 = @as(i32, voxel.chunk_size) * @as(i32, child_vs);
    const terrain_top_z: i32 = world.terrain_generator.max_terrain_height_z + 16;
    const terrain_bot_z: i32 = world.terrain_generator.bedrock_z;

    var checked_any: bool = false;
    var dz: i32 = 0;
    while (dz < 2) : (dz += 1) {
        const child_z: i32 = coarse_pos.world_z + dz * child_span;
        const child_top_z: i32 = child_z + child_span;
        if (child_z > terrain_top_z or child_top_z <= terrain_bot_z) {
            continue;
        }
        if (child_top_z <= geom_min_z_world or child_z >= geom_max_z_world) {
            continue;
        }
        var dy: i32 = 0;
        while (dy < 2) : (dy += 1) {
            var dx: i32 = 0;
            while (dx < 2) : (dx += 1) {
                const child_pos: voxel.ChunkPosition = .{
                    .world_x = coarse_pos.world_x + dx * child_span,
                    .world_y = coarse_pos.world_y + dy * child_span,
                    .world_z = child_z,
                    .voxel_size = child_vs,
                };
                checked_any = true;
                if (!world.loaded_chunks.contains(child_pos)) {
                    return false;
                }
            }
        }
    }
    return checked_any;
}

/// Refresh `hidden_by_finer_lod` on every chunk in `mesh_storage` whenever a chunk lands or
/// evicts so every world column is drawn by exactly one LOD level (zero Z-fighting and zero
/// double-terrain steps):
///   1. Hide any coarse chunk (`voxel_size > 1`) whose terrain Z-range is completely covered
///      by loaded finer child chunks at `voxel_size / 2`.
///   2. Hide any finer chunk (`voxel_size < 16`) that still has a visible, non-empty coarser
///      ancestor so partially-loaded child sets swap in atomically once the last child lands.
fn updateCoarseLodVisibility(
    world: *const world_sim.ServerWorld,
    mesh_storage: *meshing.MeshStorage,
) void {
    // Pass 1: coarse coverage check (reset finer chunks to visible before Pass 2).
    var iter: meshing.MeshStorage.EntryMap.Iterator = mesh_storage.entries.iterator();
    while (iter.next()) |entry| {
        const pos: voxel.ChunkPosition = entry.key_ptr.*;
        const mesh: *meshing.ChunkMeshEntry = entry.value_ptr.*;
        const covered: bool = if (pos.voxel_size > 1) blk: {
            const span_i32: i32 = @as(i32, voxel.chunk_size) * @as(i32, pos.voxel_size);
            const min_z: i32 = if (mesh.bounds.has_geometry)
                pos.world_z + floori(i32, mesh.bounds.min_local[2])
            else
                pos.world_z;
            const max_z: i32 = if (mesh.bounds.has_geometry)
                pos.world_z + floori(i32, mesh.bounds.max_local[2]) + 1
            else
                pos.world_z + span_i32;
            break :blk isCoarseChunkCoveredByFiner(world, pos, min_z, max_z);
        } else false;
        if (mesh.hidden_by_finer_lod != covered) {
            mesh.hidden_by_finer_lod = covered;
            mesh_storage.next_revision += 1;
        }
    }

    // Pass 2: hide any finer chunk whose coarser ancestor is still being drawn.
    var fine_iter: meshing.MeshStorage.EntryMap.Iterator = mesh_storage.entries.iterator();
    while (fine_iter.next()) |entry| {
        const pos: voxel.ChunkPosition = entry.key_ptr.*;
        if (pos.voxel_size >= 16) {
            continue;
        }
        const mesh: *meshing.ChunkMeshEntry = entry.value_ptr.*;
        if (mesh.hidden_by_finer_lod) {
            continue;
        }
        var hidden_by_ancestor: bool = false;
        var parent_vs: u31 = pos.voxel_size << 1;
        while (parent_vs <= 16) : (parent_vs <<= 1) {
            const parent_span: i32 = @as(i32, voxel.chunk_size) * @as(i32, parent_vs);
            const parent_pos: voxel.ChunkPosition = .{
                .world_x = @divFloor(pos.world_x, parent_span) * parent_span,
                .world_y = @divFloor(pos.world_y, parent_span) * parent_span,
                .world_z = @divFloor(pos.world_z, parent_span) * parent_span,
                .voxel_size = parent_vs,
            };
            if (mesh_storage.entries.get(parent_pos)) |parent_mesh| {
                if (!parent_mesh.hidden_by_finer_lod and parent_mesh.bounds.has_geometry) {
                    hidden_by_ancestor = true;
                    break;
                }
            }
        }
        if (hidden_by_ancestor) {
            mesh.hidden_by_finer_lod = true;
            mesh_storage.next_revision += 1;
        }
    }
}

/// One concentric LOD streaming shell (`voxel_size` in `{1, 2, 4, 8, 16}`).
const LodRingSpec = struct {
    voxel_size: u31,
    radius_xy: i32,
    z_min: i32,
    z_max: i32,
    z_relative_to_player: bool,
};

/// Voxel size of the outermost ring: its chunks are 512 m wide.
const outermost_voxel_size: u31 = 16;

/// Where the view ends, as a share of the outermost ring's radius. The rest of it is a head start for the
/// streamer: 51 m or more, almost two seconds of flight at full speed, for the next row of chunks to land.
const view_share_of_loaded_radius: f32 = 0.95;

/// How many chunks of the outermost ring the view is deep: 2 at the usual render distance of 8.
fn outermostChunksInView(render_distance_chunks: f32) f32 {
    return clamp(render_distance_chunks, 4.0, 16.0) / 4.0;
}

/// How far the player sees, in meters: `renderWorld` completes the distance fog here and draws nothing beyond.
/// `buildLodRingSpecs` always loads more ground than that, so the last loaded chunk is never seen to end.
fn viewDistanceM(render_distance_chunks: f32) f32 {
    const outermost_chunk_m: f32 = _f32(voxel.chunk_size * outermost_voxel_size);
    return outermostChunksInView(render_distance_chunks) * outermost_chunk_m * view_share_of_loaded_radius;
}

/// Build the 5 concentric LOD streaming rings scaled cleanly from `settings.render_distance`.
/// Covers full 1 m detail near the player out to 1.0..2.0 km alpine skyline silhouettes at LOD 4.
fn buildLodRingSpecs(render_distance_chunks: f32) [5]LodRingSpec {
    const rd: i32 = @trunc(clamp(render_distance_chunks, 4.0, 16.0));
    const raw_lod0: i32 = @divFloor(rd, 3);
    const lod0_rad: i32 = if (raw_lod0 < 2) 2 else if (raw_lod0 > 4) 4 else raw_lod0;
    const coarse_rad: i32 = if (rd >= 11) 3 else 2;
    const whole_chunks_in_view: i32 = @ceil(outermostChunksInView(render_distance_chunks));
    const outermost_rad: i32 = @max(coarse_rad, whole_chunks_in_view);
    return .{
        .{ .voxel_size = 1, .radius_xy = lod0_rad, .z_min = -1, .z_max = 1, .z_relative_to_player = true },
        .{ .voxel_size = 2, .radius_xy = coarse_rad, .z_min = -1, .z_max = 1, .z_relative_to_player = true },
        .{ .voxel_size = 4, .radius_xy = coarse_rad, .z_min = 0, .z_max = 1, .z_relative_to_player = false },
        .{ .voxel_size = 8, .radius_xy = coarse_rad, .z_min = 0, .z_max = 0, .z_relative_to_player = false },
        .{
            .voxel_size = outermost_voxel_size,
            .radius_xy = outermost_rad,
            .z_min = 0,
            .z_max = 0,
            .z_relative_to_player = false,
        },
    };
}

/// The next chunk the streamer has to load: neither loaded nor `in_flight`, finest ring first and
/// nearest shell first. Null once every ring is whole.
///
/// A coarse chunk is wanted even when all of its finer chunks are loaded. Left out, it would count as
/// "not landed yet" in `isCoarseChunkCoveredByFiner` for ever: its own coarser ancestors would stay
/// drawn, and `updateCoarseLodVisibility` hides everything finer under a drawn ancestor, down to the
/// ground the player stands on. Loaded, it is also there the moment the finer ones are evicted.
/// Called by `ClientApp.pumpChunkWorkers` for each free worker slot.
fn findNextMissingChunk(
    world: *const world_sim.ServerWorld,
    rings: *const [5]LodRingSpec,
    player_block: [3]i32,
    in_flight: []const voxel.ChunkPosition,
) ?voxel.ChunkPosition {
    for (rings.*) |ring| {
        const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, ring.voxel_size);
        const center_cx: i32 = @divFloor(player_block[0], span);
        const center_cy: i32 = @divFloor(player_block[1], span);
        const center_cz: i32 = if (ring.z_relative_to_player) @divFloor(player_block[2], span) else 0;

        var shell: i32 = 0;
        while (shell <= ring.radius_xy) : (shell += 1) {
            var offset_z: i32 = ring.z_min;
            while (offset_z <= ring.z_max) : (offset_z += 1) {
                var offset_y: i32 = -shell;
                while (offset_y <= shell) : (offset_y += 1) {
                    var offset_x: i32 = -shell;
                    while (offset_x <= shell) : (offset_x += 1) {
                        const belongs_to_an_inner_shell: bool = @abs(offset_x) != shell and @abs(offset_y) != shell;
                        if (belongs_to_an_inner_shell) {
                            continue;
                        }
                        const chunk_pos: voxel.ChunkPosition = .{
                            .world_x = (center_cx + offset_x) * span,
                            .world_y = (center_cy + offset_y) * span,
                            .world_z = (center_cz + offset_z) * span,
                            .voxel_size = ring.voxel_size,
                        };
                        const is_in_flight: bool = for (in_flight) |busy_pos| {
                            if (busy_pos.eqlPos(chunk_pos)) {
                                break true;
                            }
                        } else false;
                        if (!is_in_flight and !world.loaded_chunks.contains(chunk_pos)) {
                            return chunk_pos;
                        }
                    }
                }
            }
        }
    }
    return null;
}

// ============================================================================
// Graphical Client App (compiled into `cubyz`, omitted from `cubyz-server`)
// ============================================================================

/// Full GUI client runtime compiled only when `cubyz_opts.enable_client` is true (`cubyz` web,
/// desktop, and headless GPU targets). Keeping it behind a comptime branch lets the standalone
/// `cubyz-server` executable compile with `link_libc = false` and zero GPU, audio, or UI code.
const ClientApp = if (cubyz_opts.enable_client) struct {
    const z = @import("zimr");
    const game_ui = @import("game_ui.zig");
    const renderer = @import("renderer.zig");
    const kernels = @import("kernels.zig");
    const menu_bg_io = @import("cubyz_menu_bg_io");
    const trivial_vs_io = @import("cubyz_trivial_vs_io");
    const menu_bg_wgsl = @embedFile("menu_background_fs.wgsl");
    const trivial_vs_wgsl = @embedFile("trivial_vs.wgsl");
    const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

    const Vec2 = zm.Vec2;
    const Vec3 = zm.Vec3;
    const _u32 = zm._u32;
    const floori = zm.floori;
    const splat2 = zm.splat2;
    const sqrt = zm.sqrt;
    const vec = zm.vec;

    /// Cap on concurrent background chunk-gen + meshing jobs so Web Workers stay responsive.
    const max_inflight_chunk_jobs: usize = 8;

    /// One in-flight `zimr.jobs` worker slot owned by `AppState.chunk_jobs` and driven by
    /// `pumpChunkWorkers` to generate and mesh chunks off the main thread.
    const ChunkJobSlot = struct {
        active: bool = false,
        pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 },
        job: z.jobs.Job = .{},
    };

    /// Pure-Zig procedural voxel sound bank (zero external audio files, zero C audio libs).
    /// Synthesizes crisp mining, placement, footstep, jump, pickup, and ambient sky-chime sounds
    /// once at startup via `zimr.composer` and plays them through `zimr`'s audio mixer.
    const VoxelAudio = struct {
        audio: z.AudioState = .{},
        break_sfx: z.Sound = .{},
        place_sfx: z.Sound = .{},
        step_sfx: z.Sound = .{},
        jump_sfx: z.Sound = .{},
        pickup_sfx: z.Sound = .{},
        ambient_loop: z.Sound = .{},
        wilderness: wilderness_audio.WildernessSoundscape = .{},
        ready: bool = false,
        stride_accum_m: f32 = 0.0,
        was_grounded: bool = true,
        last_music_volume: f32 = -1.0,

        /// Initialize the platform audio device and synthesize all five SFX plus the looping
        /// pentatonic ambient track and procedural wilderness soundscape. Called once during
        /// `ClientApp.initState`; degrades silently with `ready = false` on headless machines.
        fn init(allocator: Allocator, frame: *z.Frame) VoxelAudio {
            z.audio_device.init(frame.audio_device);
            var bank: VoxelAudio = .{};
            const sample_rate: u32 = 44100;

            const break_wave: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                .frequency_hz = 135.0,
                .duration_ms = 95,
                .shape = .sawtooth,
                .amplitude = 0.42,
                .sample_rate = sample_rate,
                .envelope = .{ .attack_ms = 1.0, .release_ms = 75.0 },
            }) catch return bank;
            defer z.waves.unload(&bank.audio.waves, break_wave);
            bank.break_sfx = z.sounds.loadFromWave(&bank.audio.sounds, frame.audio_device, allocator, break_wave) catch
                return bank;

            const place_wave: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                .frequency_hz = 210.0,
                .duration_ms = 65,
                .shape = .triangle,
                .amplitude = 0.36,
                .sample_rate = sample_rate,
                .envelope = .{ .attack_ms = 1.0, .release_ms = 52.0 },
            }) catch return bank;
            defer z.waves.unload(&bank.audio.waves, place_wave);
            bank.place_sfx = z.sounds.loadFromWave(&bank.audio.sounds, frame.audio_device, allocator, place_wave) catch
                return bank;

            const step_wave: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                .frequency_hz = 95.0,
                .duration_ms = 42,
                .shape = .triangle,
                .amplitude = 0.24,
                .sample_rate = sample_rate,
                .envelope = .{ .attack_ms = 1.0, .release_ms = 34.0 },
            }) catch return bank;
            defer z.waves.unload(&bank.audio.waves, step_wave);
            bank.step_sfx = z.sounds.loadFromWave(&bank.audio.sounds, frame.audio_device, allocator, step_wave) catch
                return bank;

            const jump_wave: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                .frequency_hz = 290.0,
                .duration_ms = 110,
                .shape = .sine,
                .amplitude = 0.22,
                .sample_rate = sample_rate,
                .envelope = .{ .attack_ms = 4.0, .release_ms = 90.0 },
            }) catch return bank;
            defer z.waves.unload(&bank.audio.waves, jump_wave);
            bank.jump_sfx = z.sounds.loadFromWave(&bank.audio.sounds, frame.audio_device, allocator, jump_wave) catch
                return bank;

            const pickup_wave: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                .frequency_hz = 660.0,
                .duration_ms = 90,
                .shape = .sine,
                .amplitude = 0.28,
                .sample_rate = sample_rate,
                .envelope = .{ .attack_ms = 2.0, .release_ms = 75.0 },
            }) catch return bank;
            defer z.waves.unload(&bank.audio.waves, pickup_wave);
            bank.pickup_sfx = z.sounds.loadFromWave(
                &bank.audio.sounds,
                frame.audio_device,
                allocator,
                pickup_wave,
            ) catch return bank;

            // Gentle 8-bar pentatonic sky-chime ambient loop (C4-D4-E4-G4-A4-G4-E4-D4).
            const notes = [8]f32{ 261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66 };
            var sequence: z.composer.Sequence = .init(&bank.audio.waves, allocator, sample_rate, 1);
            defer sequence.deinit();
            var chimes: [8]?z.Wave = @splat(null);
            defer {
                for (chimes) |chime_opt| {
                    if (chime_opt) |wave| {
                        z.waves.unload(&bank.audio.waves, wave);
                    }
                }
            }
            const step_frames: u32 = sample_rate * 2;
            sequence.length_frames = step_frames * 8;
            for (notes, 0..) |freq, note_index| {
                const chime: z.Wave = z.composer.tone(&bank.audio.waves, allocator, .{
                    .frequency_hz = freq,
                    .duration_ms = 1400,
                    .shape = .sine,
                    .amplitude = 0.08,
                    .sample_rate = sample_rate,
                    .envelope = .{ .attack_ms = 180.0, .release_ms = 900.0 },
                }) catch break;
                chimes[note_index] = chime;
                sequence.add(chime, _u32(note_index) * step_frames) catch break;
            }
            if (sequence.finalize()) |ambient_wave| {
                defer z.waves.unload(&bank.audio.waves, ambient_wave);
                if (z.sounds.loadFromWave(&bank.audio.sounds, frame.audio_device, allocator, ambient_wave)) |sound| {
                    bank.ambient_loop = sound;
                    z.sounds.setLooping(&bank.audio.sounds, bank.ambient_loop, true);
                    z.sounds.setVolume(&bank.audio.sounds, bank.ambient_loop, 0.0);
                    z.sounds.play(&bank.audio.sounds, bank.ambient_loop);
                } else |_| {}
            } else |_| {}

            bank.wilderness = wilderness_audio.WildernessSoundscape.init(
                allocator,
                &bank.audio.sounds,
                frame.audio_device,
            );
            bank.ready = true;
            return bank;
        }

        /// Unload every sound handle during `ClientApp.deinitState`. Unloading unconditionally is
        /// intentional: `z.sounds.unload` safely no-ops on empty handles, so even a partial-init
        /// failure still releases any earlier tones it allocated.
        fn deinit(self: *VoxelAudio) void {
            self.wilderness.deinit(&self.audio.sounds);
            z.sounds.unload(&self.audio.sounds, self.break_sfx);
            z.sounds.unload(&self.audio.sounds, self.place_sfx);
            z.sounds.unload(&self.audio.sounds, self.step_sfx);
            z.sounds.unload(&self.audio.sounds, self.jump_sfx);
            z.sounds.unload(&self.audio.sounds, self.pickup_sfx);
            z.sounds.unload(&self.audio.sounds, self.ambient_loop);
            self.ready = false;
        }

        /// Trigger one synthesized sound effect scaled by `master_volume * sfx_volume` at `pitch`.
        /// Called across `ClientApp` on block mining/placing, footsteps, jumps, pickups, and blasts.
        fn playSfx(
            self: *VoxelAudio,
            sound: z.Sound,
            settings: game_ui.ClientSettings,
            pitch: f32,
        ) void {
            if (!self.ready) {
                return;
            }
            const volume: f32 = clamp(settings.master_volume * settings.sfx_volume, 0.0, 1.0);
            if (volume <= 0.001) {
                return;
            }
            z.sounds.setVolume(&self.audio.sounds, sound, volume);
            z.sounds.setPitch(&self.audio.sounds, sound, pitch);
            z.sounds.play(&self.audio.sounds, sound);
        }

        /// Play a procedural wilderness sound effect (match strike, branch snap, footsteps, traps).
        fn playWildernessSfx(
            self: *VoxelAudio,
            kind: wilderness_audio.SfxKind,
            settings: game_ui.ClientSettings,
            pitch: f32,
        ) void {
            if (!self.ready) {
                return;
            }
            self.wilderness.playSfx(
                &self.audio.sounds,
                kind,
                settings.master_volume,
                settings.sfx_volume,
                pitch,
            );
        }

        /// Push updated `master_volume * music_volume` to the looping ambient track whenever the
        /// player drags a volume slider. Called once per frame by `ClientApp.updateFrame`.
        fn syncMusicVolume(self: *VoxelAudio, settings: game_ui.ClientSettings) void {
            if (!self.ready) {
                return;
            }
            const volume: f32 = clamp(settings.master_volume * settings.music_volume, 0.0, 1.0);
            if (@abs(volume - self.last_music_volume) < 0.0005) {
                return;
            }
            self.last_music_volume = volume;
            z.sounds.setVolume(&self.audio.sounds, self.ambient_loop, volume);
        }
    };

    /// Handshake and connection phase for `RemoteServerLink`, driven non-blockingly every frame by
    /// `pollRemoteServerLink` over `z.net.ws`.
    const RemoteConnPhase = enum(u8) {
        disconnected,
        ws_connecting,
        awaiting_hello,
        awaiting_welcome,
        connected,
    };

    /// Non-blocking binary WebSocket multiplayer client state machine over `z.net.ws`.
    /// Owns the active socket handle, X25519 + ChaCha20-Poly1305 session, MLDSA44 account key ring,
    /// and a small inline status banner string shown in the Multiplayer screen and F3 debug overlay.
    const RemoteServerLink = struct {
        phase: RemoteConnPhase = .disconnected,
        ws_handle: z.net.ws.Handle = 0,
        session: ?net_protocol.AuthenticatedSession = null,
        key_ring: ?net_protocol.AccountKeyRing = null,
        player_id: u32 = 0,
        state_send_accum: f32 = 0.0,
        status_buf: [96]u8 = @splat(0),
        status_len: usize = 0,

        /// Build a clean offline link with status `"Offline"`; used as the `AppState.remote` default.
        fn initOffline() RemoteServerLink {
            var link: RemoteServerLink = .{};
            link.setStatus("Offline");
            return link;
        }

        /// Update the short human-readable status label copied into `status_buf` for the UI.
        fn setStatus(self: *RemoteServerLink, text: []const u8) void {
            const copy_len: usize = @min(text.len, self.status_buf.len);
            @memcpy(self.status_buf[0..copy_len], text[0..copy_len]);
            self.status_len = copy_len;
        }

        /// Return the live status slice read by `ClientApp.updateFrame` when building `LiveWorldView`.
        fn statusSlice(self: *const RemoteServerLink) []const u8 {
            return self.status_buf[0..self.status_len];
        }

        /// Gracefully send an encrypted disconnect frame (if authenticated), close the WebSocket,
        /// release the account key ring, and reset back to `.disconnected`. Called on manual
        /// disconnect, remote drop, returning to the title screen, and app shutdown.
        fn disconnect(self: *RemoteServerLink, allocator: Allocator) void {
            if (self.phase == .connected and self.ws_handle != 0) {
                if (self.session) |*net_session| {
                    if (net_session.buildDisconnectFrame(allocator)) |bye_frame| {
                        defer allocator.free(bye_frame);
                        z.net.ws.sendBinary(self.ws_handle, bye_frame);
                    } else |_| {}
                }
            }
            if (self.ws_handle != 0) {
                z.net.ws.close(self.ws_handle);
                self.ws_handle = 0;
            }
            if (self.key_ring) |*ring| {
                ring.deinit();
                self.key_ring = null;
            }
            self.session = null;
            self.player_id = 0;
            self.phase = .disconnected;
            self.setStatus("Offline");
        }
    };

    /// Explicit role intent for 16-player `.star` P2P co-op (prevents typo'd join codes from
    /// silently promoting a guest into an empty host room).
    const P2pRole = enum(u8) {
        none,
        host,
        guest,
    };

    /// Per-guest bookkeeping held on the star host (up to 15 remote guests + 1 host = 16 players).
    const P2pGuestSlot = struct {
        active: bool = false,
        peer_id: u32 = 0,
        welcomed: bool = false,
        pose: net_protocol.P2pGuestPose = .{},
        chunk_queue: [12]voxel.ChunkPosition = @splat(.{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 }),
        chunk_queue_head: usize = 0,
        chunk_queue_count: usize = 0,
    };

    /// Heap-backed 16-player `.star` P2P co-op runtime over `z.net.Session` (Native + WebGPU).
    /// Heap-allocates `z.net.Session` (~48 KiB) off the WASM linear stack, enforces `<= 8 KiB`
    /// Channel 1 fragmentation, paces chunk streaming at `2 chunks/tick/guest`, coalesces 15 Hz
    /// Channel 0 snapshots, and enforces clean no-host-migration teardown when the host leaves.
    const P2pCoopLink = struct {
        role: P2pRole = .none,
        session: ?*z.net.Session = null,
        reassembler: net_protocol.P2pReassembler,
        authoritative_host_id: u32 = 0,
        welcome_received: bool = false,
        handshake_elapsed_sec: f32 = 0.0,
        next_frag_msg_id: u16 = 1,
        pose_accum_sec: f32 = 0.0,
        bc_sync_accum_sec: f32 = 0.0,
        code_buf: [48]u8 = @splat(0),
        code_len: usize = 0,
        status_buf: [96]u8 = @splat(0),
        status_len: usize = 0,
        last_snapshot_hiker_count: usize = 1,
        guests: [net_protocol.p2p_max_hikers]P2pGuestSlot = @splat(.{}),

        fn initSolo(allocator: Allocator) P2pCoopLink {
            var link: P2pCoopLink = .{
                .reassembler = net_protocol.P2pReassembler.init(allocator),
            };
            link.setStatus("Solo");
            return link;
        }

        fn setStatus(self: *P2pCoopLink, text: []const u8) void {
            const n: usize = @min(text.len, self.status_buf.len);
            @memcpy(self.status_buf[0..n], text[0..n]);
            self.status_len = n;
        }

        fn statusSlice(self: *const P2pCoopLink) []const u8 {
            return self.status_buf[0..self.status_len];
        }

        fn setCode(self: *P2pCoopLink, text: []const u8) void {
            const n: usize = @min(text.len, self.code_buf.len);
            @memcpy(self.code_buf[0..n], text[0..n]);
            self.code_len = n;
        }

        fn codeSlice(self: *const P2pCoopLink) []const u8 {
            return self.code_buf[0..self.code_len];
        }

        fn playerCount(self: *const P2pCoopLink) usize {
            if (self.role == .none) {
                return 1;
            }
            if (self.role == .host) {
                var n: usize = 1;
                for (self.guests) |g| {
                    if (g.active) {
                        n += 1;
                    }
                }
                return n;
            }
            return @max(self.last_snapshot_hiker_count, 1);
        }

        fn findOrAddGuest(self: *P2pCoopLink, peer_id: u32) ?*P2pGuestSlot {
            for (&self.guests) |*g| {
                if (g.active and g.peer_id == peer_id) {
                    return g;
                }
            }
            for (&self.guests) |*g| {
                if (!g.active) {
                    g.* = .{ .active = true, .peer_id = peer_id };
                    return g;
                }
            }
            return null;
        }

        fn removeGuest(self: *P2pCoopLink, peer_id: u32) void {
            for (&self.guests) |*g| {
                if (g.active and g.peer_id == peer_id) {
                    g.* = .{};
                }
            }
            self.reassembler.resetPeer(peer_id);
        }

        fn sendCh1Peer(self: *P2pCoopLink, peer_id: u32, payload: []const u8) void {
            const sess: *z.net.Session = self.session orelse return;
            const Ctx = struct {
                s: *z.net.Session,
                pid: u32,
                fn emit(c: @This(), frame: []const u8) void {
                    c.s.sendTo(c.pid, 1, frame);
                }
            };
            const msg_id: u16 = self.next_frag_msg_id;
            self.next_frag_msg_id +%= 1;
            net_protocol.sendFragmentedP2p(
                msg_id,
                payload,
                Ctx{ .s = sess, .pid = peer_id },
                Ctx.emit,
            ) catch |err| {
                std.log.warn("cubyz p2p sendCh1Peer skipped: {s}", .{@errorName(err)});
            };
        }

        fn broadcastCh1(self: *P2pCoopLink, payload: []const u8) void {
            const sess: *z.net.Session = self.session orelse return;
            const Ctx = struct {
                s: *z.net.Session,
                fn emit(c: @This(), frame: []const u8) void {
                    c.s.broadcast(1, frame);
                }
            };
            const msg_id: u16 = self.next_frag_msg_id;
            self.next_frag_msg_id +%= 1;
            net_protocol.sendFragmentedP2p(msg_id, payload, Ctx{ .s = sess }, Ctx.emit) catch |err| {
                std.log.warn("cubyz p2p broadcastCh1 skipped: {s}", .{@errorName(err)});
            };
        }

        fn stop(self: *P2pCoopLink, allocator: Allocator) void {
            if (self.session) |sess| {
                sess.disconnect();
                allocator.destroy(sess);
                self.session = null;
            }
            for (&self.guests) |*g| {
                g.* = .{};
            }
            self.role = .none;
            self.authoritative_host_id = 0;
            self.welcome_received = false;
            self.handshake_elapsed_sec = 0.0;
            self.pose_accum_sec = 0.0;
            self.bc_sync_accum_sec = 0.0;
            self.code_len = 0;
            self.setStatus("Solo");
        }

        fn deinit(self: *P2pCoopLink, allocator: Allocator) void {
            self.stop(allocator);
            self.reassembler.deinit();
        }
    };

    /// Single root state struct owned by `zimr`'s managed app runner (`app_spec`).
    /// Holds everything the graphical client needs -- UI, shaders, GPU renderer, FX, audio,
    /// optional live world/mesh/physics handles, background worker slots, OPFS/WebSocket/P2P
    /// handles, and frame timing -- with zero mutable module-level globals anywhere in Cubyz.
    pub const AppState = struct {
        allocator: Allocator,
        font: z.Font,
        ui_host: z.UiHost,
        skin_atlas: game_ui.UiSkinAtlas,
        menu_bg_shader: z.shader.LoadedShader(menu_bg_io),
        world_renderer: renderer.WorldRenderer,
        fx: entities_fx.WorldFxState,
        bc: backcountry.BackcountryState,
        voxel_audio: VoxelAudio,
        ui_state: game_ui.UiState,
        caps: z.wgpu.DeviceCapabilities,
        session: ?ServerSession = null,
        mesh_storage: ?meshing.MeshStorage = null,
        phys_world: ?physics.VoxelPhysicsWorld = null,
        target_block: ?physics.BlockRayTarget = null,
        target_entity: ?physics.EntityRayHit = null,
        touch: touch_controls.TouchControls = .{},
        /// Whether the crosshair's prompt offered something to pick up, last frame: the thumbs' TAKE shows then.
        has_take_prompt: bool = false,
        chunk_jobs: [max_inflight_chunk_jobs]ChunkJobSlot = @splat(.{}),
        worker_result_buf: []u8 = &.{},
        worker_jobs_completed: u64 = 0,
        opfs_write_handle: z.web.storage.Handle = 0,
        opfs_list_handle: z.web.storage.Handle = 0,
        last_archive_bytes: ?[]u8 = null,
        remote: RemoteServerLink = RemoteServerLink.initOffline(),
        p2p: P2pCoopLink,
        ws_recv_buf: []u8 = &.{},
        sim_accum_sec: f32 = 0.0,
        phys_accum_sec: f32 = 0.0,
        evict_accum_sec: f32 = 0.0,
        stream_cursor: usize = 0,
        regions_saved_total: usize = 0,
        last_net_handshake_ok: bool = false,
        last_net_encrypted_bytes: u64 = 0,
        smoothed_fps: f32 = 60.0,
        smoothed_frame_ms: f32 = 16.67,
        frame_counter: u32 = 0,
        e_interact_consumed: bool = false,
    };

    /// Cancel and join every in-flight background chunk worker job so tearing down a world never
    /// leaves orphaned workers writing into freed state. Called by `tearDownActiveWorld`.
    fn cancelChunkJobs(app_state: *AppState) void {
        for (&app_state.chunk_jobs) |*slot| {
            if (slot.active) {
                slot.job.deinit();
                slot.active = false;
            }
        }
    }

    /// Release the currently loaded world, its CPU meshes, GPU chunk slots, physics world, FX, and
    /// background chunk jobs while leaving the window, UI, and audio intact. Called before loading a
    /// different world, importing a `.cubyzsave`, returning to the title screen, or quitting.
    fn tearDownActiveWorld(app_state: *AppState) void {
        cancelChunkJobs(app_state);
        app_state.fx.clear();
        app_state.bc.resetForWorld(0, .{ 0.0, 0.0, 0.0 });
        if (app_state.phys_world) |*phys_world| {
            phys_world.deinit();
            app_state.phys_world = null;
        }
        if (app_state.mesh_storage) |*mesh_storage| {
            mesh_storage.deinit();
            app_state.mesh_storage = null;
        }
        app_state.world_renderer.clearChunks();
        if (app_state.session) |*active| {
            active.deinit();
            app_state.session = null;
        }
        app_state.target_block = null;
        app_state.target_entity = null;
        app_state.sim_accum_sec = 0.0;
        app_state.phys_accum_sec = 0.0;
    }

    /// App shutdown hook registered on `app_spec.deinit` and called by `zimr` when the window closes.
    /// Tears down any active world/network link first, then releases OPFS handles, scratch buffers,
    /// audio, FX, renderer, shaders, UI atlas, UI host, and font in reverse initialization order.
    fn deinitState(allocator: Allocator, app_state: *AppState) void {
        app_state.p2p.deinit(allocator);
        app_state.remote.disconnect(allocator);
        tearDownActiveWorld(app_state);
        if (app_state.opfs_write_handle != 0) {
            z.web.storage.release(app_state.opfs_write_handle);
            app_state.opfs_write_handle = 0;
        }
        if (app_state.opfs_list_handle != 0) {
            z.web.storage.release(app_state.opfs_list_handle);
            app_state.opfs_list_handle = 0;
        }
        if (app_state.last_archive_bytes) |archive_buf| {
            allocator.free(archive_buf);
            app_state.last_archive_bytes = null;
        }
        if (app_state.worker_result_buf.len > 0) {
            allocator.free(app_state.worker_result_buf);
            app_state.worker_result_buf = &.{};
        }
        if (app_state.ws_recv_buf.len > 0) {
            allocator.free(app_state.ws_recv_buf);
            app_state.ws_recv_buf = &.{};
        }
        app_state.voxel_audio.deinit();
        app_state.bc.deinit();
        app_state.fx.deinit();
        app_state.world_renderer.deinit();
        app_state.menu_bg_shader.deinit();
        app_state.skin_atlas.deinit();
        app_state.ui_host.deinit();
        z.unloadFont(allocator, app_state.font);
    }

    /// Spiral outward from `(0, 0)` in 16-block rings looking for a scenic dry forest or plains
    /// clearing well above sea level (falling back to any dry land, then `(0, 0)`).
    /// Called by `launchSessionWithWorld` so new worlds drop you on a sunny overlook instead of the
    /// middle of an ocean.
    fn findDrySpawnLocation(terrain_gen: *const terrain.TerrainGenerator) [2]i32 {
        var fallback_dry: ?[2]i32 = null;
        var ring: i32 = 0;
        while (ring <= 28) : (ring += 1) {
            const step_blocks: i32 = 16;
            var ring_y: i32 = -ring;
            while (ring_y <= ring) : (ring_y += 1) {
                var ring_x: i32 = -ring;
                while (ring_x <= ring) : (ring_x += 1) {
                    const on_ring: bool = @abs(ring_x) == ring or @abs(ring_y) == ring;
                    if (!on_ring) {
                        continue;
                    }
                    const world_x: i32 = ring_x * step_blocks;
                    const world_y: i32 = ring_y * step_blocks;
                    const sample: terrain.ColumnSample = terrain_gen.sampleColumn(world_x, world_y);
                    const is_scenic_land: bool = !sample.is_stream and
                        (sample.biome.kind == .forest or sample.biome.kind == .plains) and
                        sample.surface_height >= terrain_gen.sea_level_z + 6;
                    if (is_scenic_land) {
                        return .{ world_x, world_y };
                    }
                    const is_dry_land: bool = !sample.is_stream and
                        sample.biome.kind != .ocean and
                        sample.surface_height >= terrain_gen.sea_level_z + 4;
                    if (fallback_dry == null and is_dry_land) {
                        fallback_dry = .{ world_x, world_y };
                    }
                }
            }
        }
        return fallback_dry orelse .{ 0, 0 };
    }

    /// Synchronously generate the immediate `(2*radius_xy + 1) x (2*radius_xy + 1) x 3` chunk ring
    /// around spawn so the player lands on solid ground on frame 1 while outer LOD rings stream in
    /// off the main thread via `pumpChunkWorkers`. Called by `launchSessionWithWorld`.
    fn generateSpawnRing(
        active: *ServerSession,
        center_cx: i32,
        center_cy: i32,
        center_cz: i32,
        radius_xy: i32,
    ) void {
        var offset_z: i32 = -1;
        while (offset_z <= 1) : (offset_z += 1) {
            var offset_y: i32 = -radius_xy;
            while (offset_y <= radius_xy) : (offset_y += 1) {
                var offset_x: i32 = -radius_xy;
                while (offset_x <= radius_xy) : (offset_x += 1) {
                    _ = active.world.getOrGenerateChunk(&active.vfs, .{
                        .world_x = (center_cx + offset_x) * voxel.chunk_size,
                        .world_y = (center_cy + offset_y) * voxel.chunk_size,
                        .world_z = (center_cz + offset_z) * voxel.chunk_size,
                        .voxel_size = 1,
                    }) catch |err| {
                        std.log.warn("cubyz spawn chunk gen failed: {s}", .{@errorName(err)});
                    };
                }
            }
        }
    }

    /// Shape a 100% untouched natural alpine spring pool lined with river pebbles and a fallen
    /// spruce log just ahead of spawn (zero pre-built human structures). Called on fresh worlds.
    fn carveNaturalSpawnSpring(
        active: *ServerSession,
        spawn_xy: [2]i32,
        spawn_z: i32,
    ) void {
        const built_ins: voxel.BuiltInBlocks = active.assets.blocks.built_ins;
        const putBlock = struct {
            fn put(
                sess: *ServerSession,
                world_x: i32,
                world_y: i32,
                world_z: i32,
                block_type: u16,
            ) void {
                const placed_block: voxel.Block = .{ .typ = block_type, .data = 0 };
                sess.world.setBlock(&sess.vfs, world_x, world_y, world_z, placed_block) catch |err| {
                    std.log.warn("cubyz natural spring setBlock failed: {s}", .{@errorName(err)});
                };
            }
        }.put;

        // 1. Natural pebble-rimmed alpine spring basin (crystal shallow water + smooth river pebbles).
        const pond_center_x: i32 = spawn_xy[0] - 2;
        const pond_center_y: i32 = spawn_xy[1] + 9;
        const pond_surface_z: i32 = @floor(
            entities_fx.findGroundSurfaceZ(&active.world, pond_center_x, pond_center_y, spawn_z),
        );
        const pond_top_z: i32 = pond_surface_z - 1;
        var pond_dy: i32 = -3;
        while (pond_dy <= 3) : (pond_dy += 1) {
            var pond_dx: i32 = -3;
            while (pond_dx <= 3) : (pond_dx += 1) {
                const dist_sq: i32 = pond_dx * pond_dx + pond_dy * pond_dy;
                if (dist_sq > 10) {
                    continue;
                }
                const world_x: i32 = pond_center_x + pond_dx;
                const world_y: i32 = pond_center_y + pond_dy;
                if (dist_sq >= 7) {
                    putBlock(active, world_x, world_y, pond_top_z, built_ins.river_pebbles);
                    putBlock(active, world_x, world_y, pond_top_z + 1, built_ins.air);
                    putBlock(active, world_x, world_y, pond_top_z + 2, built_ins.air);
                } else {
                    const bed_block: u16 = if (dist_sq <= 2) built_ins.sand else built_ins.river_pebbles;
                    putBlock(active, world_x, world_y, pond_top_z - 2, bed_block);
                    putBlock(active, world_x, world_y, pond_top_z - 1, built_ins.water);
                    putBlock(active, world_x, world_y, pond_top_z, built_ins.water);
                    putBlock(active, world_x, world_y, pond_top_z + 1, built_ins.air);
                    putBlock(active, world_x, world_y, pond_top_z + 2, built_ins.air);
                    putBlock(active, world_x, world_y, pond_top_z + 3, built_ins.air);
                }
            }
        }

        // 2. Natural fallen timber log resting on the grassy bank beside the spring.
        const log_base_x: i32 = spawn_xy[0] + 3;
        const log_base_y: i32 = spawn_xy[1] + 6;
        var seg: i32 = 0;
        while (seg < 4) : (seg += 1) {
            const lx: i32 = log_base_x + seg;
            const lz: i32 = @floor(entities_fx.findGroundSurfaceZ(&active.world, lx, log_base_y, spawn_z));
            putBlock(active, lx, log_base_y, lz, built_ins.spruce_log);
        }
    }

    /// Write the chunks that background worker slots are generating and meshing into `out_positions`,
    /// and return the part written. Called by `pumpChunkWorkers`, so no chunk is ever submitted twice.
    fn collectChunksInFlight(
        app_state: *const AppState,
        out_positions: *[max_inflight_chunk_jobs]voxel.ChunkPosition,
    ) []const voxel.ChunkPosition {
        var busy_count: usize = 0;
        for (app_state.chunk_jobs) |slot| {
            if (slot.active) {
                out_positions[busy_count] = slot.pos;
                busy_count += 1;
            }
        }
        return out_positions[0..busy_count];
    }

    /// Count how many of the `max_inflight_chunk_jobs` background worker slots are busy right now.
    /// Read once per frame by `updateFrame` to feed the F3 runtime telemetry line.
    fn activeChunkJobCount(app_state: *const AppState) u32 {
        var active_count: u32 = 0;
        for (app_state.chunk_jobs) |slot| {
            if (slot.active) {
                active_count += 1;
            }
        }
        return active_count;
    }

    /// Evict chunks that have drifted beyond one chunk of hysteresis past their LOD ring's radius
    /// around the player, flushing modified LOD-0 chunks to `.region` storage first and freeing
    /// CPU + GPU memory.
    fn evictDistantChunks(
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        player_world_pos: [3]f64,
        rings: *const [5]LodRingSpec,
    ) usize {
        const px: i32 = @floor(player_world_pos[0]);
        const py: i32 = @floor(player_world_pos[1]);
        const pz: i32 = @floor(player_world_pos[2]);

        var to_evict: [64]voxel.ChunkPosition = undefined;
        var evict_count: usize = 0;

        var key_iter: world_sim.ServerWorld.ChunkMap.KeyIterator = active.world.loaded_chunks.keyIterator();
        while (key_iter.next()) |pos_ptr| {
            const pos: voxel.ChunkPosition = pos_ptr.*;
            var ring_opt: ?LodRingSpec = null;
            for (rings.*) |r| {
                if (r.voxel_size == pos.voxel_size) {
                    ring_opt = r;
                    break;
                }
            }
            const ring: LodRingSpec = ring_opt orelse continue;
            const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, pos.voxel_size);
            const evict_xy: i32 = (ring.radius_xy + 1) * span + @divFloor(span, 2);
            const center_x: i32 = pos.world_x + @divFloor(span, 2);
            const center_y: i32 = pos.world_y + @divFloor(span, 2);
            const dist_x: i32 = @intCast(@abs(center_x - px));
            const dist_y: i32 = @intCast(@abs(center_y - py));
            var out_of_range: bool = dist_x > evict_xy or dist_y > evict_xy;
            if (!out_of_range and ring.z_relative_to_player) {
                const center_z: i32 = pos.world_z + @divFloor(span, 2);
                const dist_z: i32 = @intCast(@abs(center_z - pz));
                const evict_z: i32 = (@max(_i32(@abs(ring.z_max)), 1) + 1) * span + @divFloor(span, 2);
                if (dist_z > evict_z) {
                    out_of_range = true;
                }
            }
            if (out_of_range) {
                to_evict[evict_count] = pos;
                evict_count += 1;
                if (evict_count >= to_evict.len) {
                    break;
                }
            }
        }

        var evicted: usize = 0;
        var idx: usize = 0;
        while (idx < evict_count) : (idx += 1) {
            const pos: voxel.ChunkPosition = to_evict[idx];
            const removed_world: bool = active.world.evictChunk(&active.vfs, pos) catch false;
            const removed_mesh: bool = mesh_storage.removeChunk(pos);
            if (removed_world or removed_mesh) {
                evicted += 1;
            }
        }
        if (evicted > 0) {
            updateCoarseLodVisibility(&active.world, mesh_storage);
        }
        return evicted;
    }

    /// Drive off-main-thread 5-LOD concentric chunk streaming via `zimr.jobs` (`kernels.zig`).
    ///
    /// Called every gameplay frame by `stepPlayerAndWorldInteractions`. First it polls completed
    /// worker jobs into `app_state.worker_result_buf`, installs compressed grids + greedy meshes,
    /// stitches same-LOD neighbor borders, and updates coarse-LOD visibility masks. Then it submits
    /// missing chunks ring-by-ring from LOD 0 (full detail) out to LOD 4 (2 km horizon).
    fn pumpChunkWorkers(
        app_state: *AppState,
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        phys_world: *physics.VoxelPhysicsWorld,
        render_distance_chunks: f32,
        dt_seconds: f32,
    ) void {
        const rings: [5]LodRingSpec = buildLodRingSpecs(render_distance_chunks);
        var landed_any: bool = false;

        // 1. Collect landed worker jobs (zero allocations on landing frame).
        for (&app_state.chunk_jobs) |*slot| {
            if (!slot.active) {
                continue;
            }
            const landed_or_null: ?[]const u8 = slot.job.pollInto(app_state.worker_result_buf) catch {
                slot.job.deinit();
                slot.active = false;
                continue;
            };
            const landed_bytes: []const u8 = landed_or_null orelse continue;
            if (kernels.decodeGenMeshOutput(landed_bytes)) |decoded| {
                const inserted_ok: bool = if (active.world.insertCompressedChunk(
                    slot.pos,
                    decoded.compressed_chunk,
                    false,
                )) |_| true else |err| blk: {
                    std.log.warn("cubyz worker insert chunk failed: {s}", .{@errorName(err)});
                    break :blk false;
                };
                if (inserted_ok) {
                    _ = mesh_storage.installPrebuiltMesh(
                        slot.pos,
                        decoded.bounds,
                        decoded.opaque_faces,
                        decoded.transparent_faces,
                    ) catch |err| {
                        std.log.warn("cubyz worker install mesh failed: {s}", .{@errorName(err)});
                    };
                    if (slot.pos.voxel_size == 1) {
                        app_state.bc.populateChunkScatter(
                            &active.world,
                            phys_world,
                            &active.assets.items_reg,
                            @divFloor(slot.pos.world_x, voxel.chunk_size),
                            @divFloor(slot.pos.world_y, voxel.chunk_size),
                        );
                    }
                    // Remesh already-loaded face-adjacent chunks at the same LOD to seal borders
                    // and propagate our cross-chunk light halo.
                    const chunk_span: i32 = @as(i32, voxel.chunk_size) * @as(i32, slot.pos.voxel_size);
                    for (voxel.Neighbor.all) |direction| {
                        const step_delta: [3]i32 = direction.delta();
                        const neighbor_pos: voxel.ChunkPosition = .{
                            .world_x = slot.pos.world_x + step_delta[0] * chunk_span,
                            .world_y = slot.pos.world_y + step_delta[1] * chunk_span,
                            .world_z = slot.pos.world_z + step_delta[2] * chunk_span,
                            .voxel_size = slot.pos.voxel_size,
                        };
                        if (active.world.loaded_chunks.contains(neighbor_pos)) {
                            _ = mesh_storage.rebuildChunk(&active.world, neighbor_pos) catch |err| {
                                std.log.warn("cubyz neighbor border remesh failed: {s}", .{@errorName(err)});
                            };
                        }
                    }
                    app_state.worker_jobs_completed += 1;
                    landed_any = true;
                }
            } else |err| {
                std.log.warn("cubyz worker decode output failed: {s}", .{@errorName(err)});
            }
            slot.job.deinit();
            slot.active = false;
        }

        if (landed_any) {
            updateCoarseLodVisibility(&active.world, mesh_storage);
        }

        const world_pos: [3]f64 = phys_world.worldPositionF64();
        app_state.evict_accum_sec += dt_seconds;
        if (app_state.evict_accum_sec >= 0.5) {
            app_state.evict_accum_sec = 0.0;
            _ = evictDistantChunks(active, mesh_storage, world_pos, &rings);
        }

        // 2. Give each free worker slot the next missing chunk (LOD 0 -> LOD 4, nearest radius first).
        const player_block: [3]i32 = .{ @floor(world_pos[0]), @floor(world_pos[1]), @floor(world_pos[2]) };
        var in_flight_buf: [max_inflight_chunk_jobs]voxel.ChunkPosition = undefined;
        for (&app_state.chunk_jobs) |*slot| {
            if (slot.active) {
                continue;
            }
            const in_flight: []const voxel.ChunkPosition = collectChunksInFlight(app_state, &in_flight_buf);
            const chunk_pos: voxel.ChunkPosition =
                findNextMissingChunk(&active.world, &rings, player_block, in_flight) orelse return;
            const job_header: kernels.ChunkGenMeshHeader = .{
                .world_seed = active.world.world_seed,
                .world_x = chunk_pos.world_x,
                .world_y = chunk_pos.world_y,
                .world_z = chunk_pos.world_z,
                .voxel_size = @intCast(chunk_pos.voxel_size),
            };
            const job: z.jobs.Job = kernels.registry.submit(
                app_state.allocator,
                kernels.generateAndMeshChunk,
                job_header,
                &.{},
            ) catch return;
            slot.* = .{ .active = true, .pos = chunk_pos, .job = job };
        }
    }

    /// Wire a freshly initialized `ServerSession` into `AppState`: adds the player with starter
    /// gear, finds a dry scenic spawn spot, generates the immediate 3x3x3 chunk ring, shapes a
    /// natural pebble mountain spring (zero human structures), builds initial meshes, attaches
    /// `VoxelPhysicsWorld`, populates peaceful wildlife and forest-floor deadfall, uploads initial
    /// faces, and enters `.in_game`.
    fn launchSessionWithWorld(
        frame: *z.Frame,
        app_state: *AppState,
        new_session_in: ServerSession,
        world_name: []const u8,
        world_index: ?usize,
        gamemode: world_sim.Gamemode,
        build_showcase: bool,
    ) void {
        var new_session: ServerSession = new_session_in;
        const player_name: []const u8 = app_state.ui_state.player_name_buf[0..app_state.ui_state.player_name_len];
        const final_name: []const u8 = if (player_name.len > 0) player_name else "Explorer";
        const player: *world_sim.PlayerRecord = new_session.world.addPlayer(final_name) catch {
            new_session.deinit();
            return;
        };
        player.gamemode = gamemode;
        if (new_session.world.inventories.get(player.inventory_id)) |inventory| {
            game_ui.populateStarterInventory(inventory, &new_session.assets.items_reg);
        }

        const dry_xy: [2]i32 = findDrySpawnLocation(&new_session.world.terrain_generator);
        const surface_z: i32 = new_session.world.terrain_generator.sampleColumn(dry_xy[0], dry_xy[1]).surface_height;
        const spawn_cx: i32 = @divFloor(dry_xy[0], voxel.chunk_size);
        const spawn_cy: i32 = @divFloor(dry_xy[1], voxel.chunk_size);
        const spawn_cz: i32 = @divFloor(surface_z, voxel.chunk_size);
        generateSpawnRing(&new_session, spawn_cx, spawn_cy, spawn_cz, 1);
        if (build_showcase) {
            carveNaturalSpawnSpring(&new_session, dry_xy, surface_z);
        }

        var mesh_storage: meshing.MeshStorage = meshing.MeshStorage.init(app_state.allocator) catch {
            new_session.deinit();
            return;
        };
        _ = mesh_storage.syncMissingChunks(&new_session.world) catch 0;

        const spawn_z: f64 = _f64(@max(surface_z + 3, new_session.world.terrain_generator.sea_level_z + 3));
        const spawn_pos: [3]f64 = .{ _f64(dry_xy[0]) + 0.5, _f64(dry_xy[1]) + 0.5, spawn_z };
        player.position = .{ @floatCast(spawn_pos[0]), @floatCast(spawn_pos[1]), @floatCast(spawn_pos[2]) };

        app_state.session = new_session;
        app_state.mesh_storage = mesh_storage;
        const active_world: *const world_sim.ServerWorld = &app_state.session.?.world;
        app_state.phys_world = physics.VoxelPhysicsWorld.init(app_state.allocator, active_world, spawn_pos) catch null;
        app_state.bc.resetForWorld(active_world.world_seed, spawn_pos);
        if (app_state.phys_world) |*phys_world| {
            phys_world.bindQueryPointers(active_world);
            phys_world.pitch_rad = -0.22;
            var restored_backcountry: bool = false;
            if (app_state.session.?.vfs.readFileAlloc(app_state.allocator, "backcountry.bin") catch null) |bc_bytes| {
                defer app_state.allocator.free(bc_bytes);
                if (app_state.bc.decodeBackcountryBin(
                    bc_bytes,
                    phys_world,
                    &app_state.session.?.assets.items_reg,
                )) |_| {
                    app_state.bc.stepTraps(
                        backcountry.worldTimeSec(active_world.world_time_ticks),
                        &.{spawn_pos},
                    );
                    restored_backcountry = true;
                } else |err| {
                    std.log.warn("cubyz backcountry.bin decode failed, regenerating scatter: {s}", .{@errorName(err)});
                }
            }
            if (!restored_backcountry) {
                // Scatter natural fallen twigs, branches, logs, and creek stones across spawn ring.
                var sy: i32 = spawn_cy - 1;
                while (sy <= spawn_cy + 1) : (sy += 1) {
                    var sx: i32 = spawn_cx - 1;
                    while (sx <= spawn_cx + 1) : (sx += 1) {
                        app_state.bc.populateChunkScatter(
                            active_world,
                            phys_world,
                            &app_state.session.?.assets.items_reg,
                            sx,
                            sy,
                        );
                    }
                }
            }
            phys_world.refreshTelemetry(0.0);
        }
        app_state.fx.populateSpawnScene(
            active_world,
            &app_state.session.?.assets.items_reg,
            dry_xy,
            surface_z,
        ) catch |err| {
            std.log.warn("cubyz populateSpawnScene failed: {s}", .{@errorName(err)});
        };
        app_state.world_renderer.syncMeshes(frame.gpu.queue, &app_state.mesh_storage.?) catch |err| {
            std.log.warn("cubyz initial mesh sync failed: {s}", .{@errorName(err)});
        };
        const initial_clock: backcountry.BackcountryClock =
            backcountry.evaluateBackcountryClock(active_world.world_time_ticks);
        app_state.ui_state.day_phase = initial_clock.render_day_phase;

        app_state.sim_accum_sec = 0.0;
        app_state.phys_accum_sec = 0.0;
        app_state.evict_accum_sec = 0.0;
        app_state.ui_state.active_world_index = world_index;
        if (world_index) |selected_world_index| {
            if (selected_world_index < app_state.ui_state.world_count) {
                const generated_count: u64 = app_state.session.?.world.total_chunks_generated;
                app_state.ui_state.worlds[selected_world_index].chunks_generated = generated_count;
            }
        }
        app_state.ui_state.screen = .in_game;

        var msg_buf: [120]u8 = undefined;
        const toast_msg: []const u8 = bufPrint(
            &msg_buf,
            "#78e09aEntered {s}## ({d} chunks meshed)",
            .{ world_name, app_state.mesh_storage.?.entries.count() },
        ) catch "World loaded";
        app_state.ui_state.pushToast(toast_msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
    }

    /// Tear down any active session and launch local catalog entry `world_index` with its saved
    /// seed and gamemode. Called by `updateFrame` when the player clicks Play on a world (and
    /// automatically on frame 10 during headless GPU smoke runs).
    fn launchSelectedWorld(
        frame: *z.Frame,
        app_state: *AppState,
        world_index: usize,
    ) void {
        if (world_index >= app_state.ui_state.world_count) {
            return;
        }
        tearDownActiveWorld(app_state);
        const summary: *game_ui.WorldSummary = &app_state.ui_state.worlds[world_index];
        const new_session: ServerSession = ServerSession.init(app_state.allocator, null, .{
            .world_name = summary.nameSlice(),
            .world_seed = summary.seed,
            .save_dir = null,
            .spawn_radius_chunks = 2,
        }) catch {
            app_state.ui_state.pushToast("#ff8474Failed to initialize world session##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        launchSessionWithWorld(frame, app_state, new_session, summary.nameSlice(), world_index, summary.gamemode, true);
    }

    /// Human-readable label for the active persistence backend (`"OPFS"`, `"IndexedDB"`,
    /// `"web-pending"`, or `"memory"`), displayed in save toasts and the F3 debug HUD.
    fn storageBackendLabel() []const u8 {
        return switch (z.web.storage.backend()) {
            .opfs => "OPFS",
            .indexed_db => "IndexedDB",
            .unavailable => if (comptime z.host.kind == .web) "web-pending" else "memory",
        };
    }

    /// Flush dirty chunks into a portable `.cubyzsave` archive, trigger a browser/desktop file
    /// download via `z.userfile.offerDownload`, and on the web also persist the archive to browser
    /// OPFS/IndexedDB asynchronously. Called by `updateFrame` on `.save_world` or `.export_world`.
    fn saveOrExportActiveWorld(app_state: *AppState, announce_export: bool) void {
        const active: *ServerSession = &(app_state.session orelse return);
        var world_name: []const u8 = "cubyz_world";
        if (app_state.ui_state.active_world_index) |world_index| {
            if (world_index < app_state.ui_state.world_count) {
                world_name = app_state.ui_state.worlds[world_index].nameSlice();
            }
        }

        if (app_state.bc.encodeBackcountryBin(app_state.allocator)) |bc_bytes| {
            defer app_state.allocator.free(bc_bytes);
            active.vfs.writeFile("backcountry.bin", bc_bytes) catch |err| {
                std.log.warn("cubyz backcountry.bin write failed: {s}", .{@errorName(err)});
            };
        } else |err| {
            std.log.warn("cubyz backcountry.bin encode failed: {s}", .{@errorName(err)});
        }

        const archive: []u8 = world_sim.exportWorldArchive(
            app_state.allocator,
            &active.world,
            &active.vfs,
            world_name,
        ) catch {
            app_state.ui_state.pushToast("#ff8474Failed to build .cubyzsave archive##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };

        if (app_state.last_archive_bytes) |old_archive| {
            app_state.allocator.free(old_archive);
        }
        app_state.last_archive_bytes = archive;
        app_state.regions_saved_total += 1;
        if (app_state.ui_state.active_world_index) |world_index| {
            if (world_index < app_state.ui_state.world_count) {
                app_state.ui_state.worlds[world_index].regions_saved += 1;
            }
        }

        var file_name_buf: [96]u8 = undefined;
        const file_name: []const u8 = bufPrint(&file_name_buf, "{s}.cubyzsave", .{world_name}) catch "world.cubyzsave";
        z.userfile.offerDownload(archive, file_name);

        // Persist asynchronously to browser OPFS / IndexedDB when running on WebAssembly.
        if (comptime z.host.kind == .web) {
            if (app_state.opfs_write_handle != 0) {
                z.web.storage.release(app_state.opfs_write_handle);
            }
            var path_buf: [112]u8 = undefined;
            const path: []const u8 = bufPrint(&path_buf, "worlds/{s}", .{file_name}) catch "worlds/world.cubyzsave";
            app_state.opfs_write_handle = z.web.storage.writeFile(path, archive);
        }

        var msg_buf: [128]u8 = undefined;
        const toast_msg: []const u8 = if (announce_export)
            (bufPrint(&msg_buf, "#78e09aReady to download {s}## ({d} B)", .{
                file_name,
                archive.len,
            }) catch "Export ready")
        else
            (bufPrint(&msg_buf, "#ffd264Saved {s}## ({d} B, {s})", .{
                world_name,
                archive.len,
                storageBackendLabel(),
            }) catch "World saved");
        app_state.ui_state.pushToast(toast_msg, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
    }

    /// Join the four lines typed into the Sign Editor modal (` | ` separated) and store a 3D wooden
    /// signpost block entity at the targeted placement block (or at the player's feet).
    /// Called by `updateFrame` when the player confirms `.save_sign`.
    fn saveSignFromEditor(app_state: *AppState) void {
        const active: *ServerSession = &(app_state.session orelse return);
        var sign_text_buf: [180]u8 = undefined;
        var written: usize = 0;
        var row: usize = 0;
        while (row < 4) : (row += 1) {
            const line_len: usize = app_state.ui_state.sign_lens[row];
            if (line_len == 0) {
                continue;
            }
            const line_text: []const u8 = app_state.ui_state.sign_lines[row][0..line_len];
            if (written > 0 and written + 3 <= sign_text_buf.len) {
                @memcpy(sign_text_buf[written .. written + 3], " | ");
                written += 3;
            }
            const copy_len: usize = @min(line_text.len, sign_text_buf.len - written);
            @memcpy(sign_text_buf[written .. written + copy_len], line_text[0..copy_len]);
            written += copy_len;
        }
        const final_text: []const u8 = if (written > 0) sign_text_buf[0..written] else "Cubyz Sign";
        const sign_pos: [3]i32 = if (app_state.target_block) |target|
            target.place_block
        else if (app_state.phys_world) |*phys_world| blk: {
            const world_pos: [3]f64 = phys_world.worldPositionF64();
            break :blk .{ @floor(world_pos[0]), @floor(world_pos[1]), @floor(world_pos[2]) };
        } else .{ 0, 0, 0 };
        active.world.block_entities.putSign(sign_pos, final_text) catch |err| {
            std.log.warn("cubyz saveSignFromEditor putSign failed: {s}", .{@errorName(err)});
        };
    }

    /// Non-blocking per-frame poller for async browser OPFS write/list operations and dragged-or-
    /// picked `.cubyzsave` files dropped onto the window via `z.userfile`.
    /// Called once per frame by `updateFrame`; if a valid save archive arrives, it tears down the
    /// current world and boots straight into the restored session.
    fn pollOpfsAndUserfileImports(frame: *z.Frame, app_state: *AppState) void {
        if (app_state.opfs_write_handle != 0) {
            const status: z.web.storage.Status = z.web.storage.poll(app_state.opfs_write_handle);
            if (status != .pending) {
                z.web.storage.release(app_state.opfs_write_handle);
                app_state.opfs_write_handle = 0;
                if (status == .ready) {
                    var msg_buf: [96]u8 = undefined;
                    const toast_msg: []const u8 = bufPrint(&msg_buf, "#78e09aPersisted to browser {s}##", .{
                        storageBackendLabel(),
                    }) catch "Saved to browser storage";
                    app_state.ui_state.pushToast(toast_msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
                }
            }
        }
        if (app_state.opfs_list_handle != 0) {
            const status: z.web.storage.Status = z.web.storage.poll(app_state.opfs_list_handle);
            if (status != .pending) {
                if (z.web.storage.takeAlloc(app_state.allocator, app_state.opfs_list_handle) catch null) |listing| {
                    defer app_state.allocator.free(listing);
                    var added_count: usize = 0;
                    var line_it = splitScalar(u8, listing, '\n');
                    while (line_it.next()) |raw_line| {
                        var entry: []const u8 = trim(u8, raw_line, " \t\r\n");
                        if (entry.len == 0) {
                            continue;
                        }
                        if (startsWith(u8, entry, "worlds/")) {
                            entry = entry["worlds/".len..];
                        }
                        if (!endsWith(u8, entry, ".cubyzsave")) {
                            continue;
                        }
                        const world_stem: []const u8 = entry[0 .. entry.len - ".cubyzsave".len];
                        if (world_stem.len == 0) {
                            continue;
                        }
                        var already_listed: bool = false;
                        for (app_state.ui_state.worlds[0..app_state.ui_state.world_count]) |existing| {
                            if (eql(u8, existing.nameSlice(), world_stem)) {
                                already_listed = true;
                                break;
                            }
                        }
                        if (!already_listed and app_state.ui_state.world_count < app_state.ui_state.worlds.len) {
                            var seed_hash: u64 = 0x5A17_C0B12;
                            for (world_stem) |ch| {
                                seed_hash = (seed_hash *% 1099511628211) ^ ch;
                            }
                            app_state.ui_state.worlds[app_state.ui_state.world_count] = game_ui.WorldSummary.fromName(
                                world_stem,
                                seed_hash,
                                .survival,
                            );
                            app_state.ui_state.worlds[app_state.ui_state.world_count].regions_saved = 1;
                            app_state.ui_state.world_count += 1;
                            added_count += 1;
                        }
                    }
                    if (listing.len > 0) {
                        var opfs_msg_buf: [112]u8 = undefined;
                        const opfs_msg: []const u8 = if (added_count > 0)
                            (bufPrint(&opfs_msg_buf, "#7cd6ffFound {d} browser OPFS world(s)##", .{added_count}) catch
                                "#7cd6ffBrowser OPFS saves detected##")
                        else
                            "#7cd6ffBrowser OPFS saves detected##";
                        app_state.ui_state.pushToast(opfs_msg, .{
                            .r = 96,
                            .g = 186,
                            .b = 248,
                            .a = 255,
                        });
                    }
                }
                app_state.opfs_list_handle = 0;
            }
        }

        // Poll dragged-and-dropped or picked `.cubyzsave` files via `z.userfile`.
        if (z.userfile.pendingCount() > 0) {
            const file_size: u32 = z.userfile.nextSize();
            if (file_size > 0 and file_size <= 16 * 1024 * 1024) {
                if (app_state.allocator.alloc(u8, file_size)) |file_buf| {
                    defer app_state.allocator.free(file_buf);
                    const read_len: u32 = z.userfile.readNext(file_buf);
                    if (read_len > 0) {
                        var vfs: world_sim.VirtualFs = .initMemory(app_state.allocator);
                        if (world_sim.importWorldArchive(app_state.allocator, &vfs, file_buf[0..read_len])) |info| {
                            tearDownActiveWorld(app_state);
                            if (ServerSession.init(app_state.allocator, null, .{
                                .world_name = info.nameSlice(),
                                .world_seed = info.world_seed,
                                .save_dir = null,
                                .spawn_radius_chunks = 2,
                            })) |restored_in| {
                                var restored: ServerSession = restored_in;
                                restored.vfs.deinit();
                                restored.vfs = vfs;
                                restored.world.world_time_ticks = info.world_time_ticks;
                                launchSessionWithWorld(
                                    frame,
                                    app_state,
                                    restored,
                                    info.nameSlice(),
                                    null,
                                    .survival,
                                    false,
                                );
                                return;
                            } else |_| {}
                        } else |_| {}
                        vfs.deinit();
                        app_state.ui_state.pushToast("#ff8474Invalid .cubyzsave archive##", .{
                            .r = 228,
                            .g = 76,
                            .b = 72,
                            .a = 255,
                        });
                    }
                } else |_| {
                    z.userfile.discardNext();
                }
            } else {
                z.userfile.discardNext();
            }
        }
    }

    /// Start a non-blocking WebSocket connection to the URL entered on the Multiplayer screen:
    /// derives the deterministic MLDSA44 account key ring from the player's passphrase, rolls a
    /// fresh 256-bit OS/WASI ephemeral seed for X25519 key exchange, and opens `z.net.ws`.
    /// Called by `updateFrame` on `.connect_remote_server`.
    fn beginRemoteServerConnect(app_state: *AppState) void {
        app_state.remote.disconnect(app_state.allocator);
        const url: []const u8 = app_state.ui_state.server_addr_buf[0..app_state.ui_state.server_addr_len];
        if (url.len == 0) {
            app_state.remote.setStatus("Empty URL");
            return;
        }
        const phrase: []const u8 = app_state.ui_state.account_phrase_buf[0..app_state.ui_state.account_phrase_len];
        const final_phrase: []const u8 = if (phrase.len > 0) phrase else "cubyz explorer";
        app_state.remote.key_ring = net_protocol.AccountKeyRing.initFromAccountPhrase(
            app_state.allocator,
            final_phrase,
        ) catch {
            app_state.remote.setStatus("Key derivation failed");
            return;
        };
        // Draw fresh 256-bit OS/WASI cryptographic randomness for the X25519 ephemeral keypair.
        var ephemeral_seed: [32]u8 = undefined;
        var single_threaded_io: Io.Threaded = .init_single_threaded;
        single_threaded_io.io().random(&ephemeral_seed);
        app_state.remote.session = net_protocol.AuthenticatedSession.init(.client, ephemeral_seed);
        app_state.remote.ws_handle = z.net.ws.open(url);
        if (app_state.remote.ws_handle == 0) {
            app_state.remote.disconnect(app_state.allocator);
            app_state.remote.setStatus("Socket open failed");
            return;
        }
        app_state.remote.phase = .ws_connecting;
        app_state.remote.setStatus("Connecting WebSocket...");
    }

    /// Pump the non-blocking WebSocket multiplayer state machine every frame (`ws_connecting` ->
    /// X25519 Hello -> MLDSA44 ClientAuth -> Welcome -> live encrypted chunk, block-update, and
    /// chat frames, plus 10 Hz player position updates back to the server).
    /// Called once per frame by `updateFrame`.
    fn pollRemoteServerLink(
        frame: *z.Frame,
        app_state: *AppState,
        delta_seconds: f32,
    ) void {
        if (app_state.remote.phase == .disconnected) {
            return;
        }
        const ws_state: z.net.ws.State = z.net.ws.state(app_state.remote.ws_handle);
        if (ws_state == .closed) {
            app_state.remote.disconnect(app_state.allocator);
            app_state.remote.setStatus("Disconnected");
            app_state.ui_state.pushToast("#ff9070Remote server disconnected##", .{
                .r = 228,
                .g = 92,
                .b = 76,
                .a = 255,
            });
            return;
        }
        if (app_state.remote.phase == .ws_connecting) {
            if (ws_state == .open) {
                if (app_state.remote.session) |*net_session| {
                    if (net_session.buildHelloFrame(app_state.allocator)) |hello_frame| {
                        defer app_state.allocator.free(hello_frame);
                        z.net.ws.sendBinary(app_state.remote.ws_handle, hello_frame);
                        app_state.remote.phase = .awaiting_hello;
                        app_state.remote.setStatus("Handshaking (X25519)...");
                    } else |_| {}
                }
            }
            return;
        }

        while (z.net.ws.poll(app_state.remote.ws_handle, app_state.ws_recv_buf)) |msg_bytes| {
            const net_session: *net_protocol.AuthenticatedSession = &(app_state.remote.session orelse break);
            switch (app_state.remote.phase) {
                .awaiting_hello => {
                    net_session.processHelloFrame(msg_bytes) catch {
                        app_state.remote.disconnect(app_state.allocator);
                        app_state.remote.setStatus("Hello rejected");
                        return;
                    };
                    const key_ring: *const net_protocol.AccountKeyRing = &(app_state.remote.key_ring orelse return);
                    const raw_name: []const u8 =
                        app_state.ui_state.player_name_buf[0..app_state.ui_state.player_name_len];
                    const final_name: []const u8 = if (raw_name.len > 0) raw_name else "Explorer";
                    const auth_frame: []u8 = net_session.buildClientAuthFrame(
                        app_state.allocator,
                        final_name,
                        key_ring,
                        .mldsa44,
                        null,
                    ) catch {
                        app_state.remote.disconnect(app_state.allocator);
                        app_state.remote.setStatus("Auth failed");
                        return;
                    };
                    defer app_state.allocator.free(auth_frame);
                    z.net.ws.sendBinary(app_state.remote.ws_handle, auth_frame);
                    app_state.remote.phase = .awaiting_welcome;
                    app_state.remote.setStatus("Signing (MLDSA44)...");
                },
                .awaiting_welcome => {
                    const welcome: net_protocol.WelcomeInfo = net_session.processWelcomeFrame(
                        app_state.allocator,
                        msg_bytes,
                    ) catch {
                        app_state.remote.disconnect(app_state.allocator);
                        app_state.remote.setStatus("Auth rejected");
                        return;
                    };
                    app_state.remote.player_id = welcome.player_id;
                    app_state.remote.phase = .connected;
                    app_state.last_net_handshake_ok = true;
                    app_state.last_net_encrypted_bytes = net_session.bytes_sent + net_session.bytes_received;
                    app_state.remote.setStatus("Connected (MLDSA44)");

                    tearDownActiveWorld(app_state);
                    if (ServerSession.init(app_state.allocator, null, .{
                        .world_name = "Remote Server",
                        .world_seed = welcome.world_seed,
                        .save_dir = null,
                        .spawn_radius_chunks = 1,
                    })) |remote_sess| {
                        launchSessionWithWorld(frame, app_state, remote_sess, "Remote Server", null, .survival, false);
                        // Request origin chunk from authoritative server right away.
                        if (net_session.buildChunkRequestFrame(app_state.allocator, .{
                            .world_x = 0,
                            .world_y = 0,
                            .world_z = 0,
                            .voxel_size = 1,
                        })) |chunk_req_frame| {
                            defer app_state.allocator.free(chunk_req_frame);
                            z.net.ws.sendBinary(app_state.remote.ws_handle, chunk_req_frame);
                        } else |_| {}
                    } else |_| {}
                },
                .connected => {
                    const packet: net_protocol.DecodedPacket = net_session.openPacket(
                        app_state.allocator,
                        msg_bytes,
                    ) catch continue;
                    defer packet.deinit(app_state.allocator);
                    app_state.last_net_encrypted_bytes = net_session.bytes_sent + net_session.bytes_received;
                    switch (packet.protocol_id) {
                        .chunk_data => {
                            if (net_protocol.AuthenticatedSession.decodeChunkDataPayload(packet.payload)) |chunk_pkt| {
                                if (app_state.session) |*active| {
                                    _ = active.world.insertCompressedChunk(
                                        chunk_pkt.pos,
                                        chunk_pkt.compressed_voxels,
                                        false,
                                    ) catch |err| {
                                        std.log.warn("cubyz remote insert chunk: {s}", .{@errorName(err)});
                                    };
                                    if (app_state.mesh_storage) |*mesh_storage| {
                                        _ = mesh_storage.rebuildChunk(&active.world, chunk_pkt.pos) catch |err| {
                                            std.log.warn("cubyz remote remesh chunk: {s}", .{@errorName(err)});
                                        };
                                    }
                                }
                            } else |_| {}
                        },
                        .block_update => {
                            if (net_protocol.AuthenticatedSession.decodeBlockUpdatePayload(packet.payload)) |blk_pkt| {
                                if (app_state.session) |*active| {
                                    active.world.setBlock(
                                        &active.vfs,
                                        blk_pkt.world_pos[0],
                                        blk_pkt.world_pos[1],
                                        blk_pkt.world_pos[2],
                                        blk_pkt.block,
                                    ) catch |err| {
                                        std.log.warn("cubyz remote setBlock: {s}", .{@errorName(err)});
                                    };
                                    if (app_state.mesh_storage) |*mesh_storage| {
                                        mesh_storage.rebuildAroundWorldBlock(
                                            &active.world,
                                            blk_pkt.world_pos[0],
                                            blk_pkt.world_pos[1],
                                            blk_pkt.world_pos[2],
                                        ) catch |err| {
                                            std.log.warn("cubyz remote remesh block: {s}", .{@errorName(err)});
                                        };
                                    }
                                }
                            } else |_| {}
                        },
                        .chat_message => {
                            if (net_protocol.AuthenticatedSession.decodeChatPayload(packet.payload)) |chat_pkt| {
                                app_state.ui_state.pushChat(chat_pkt.message);
                            } else |_| {}
                        },
                        else => {},
                    }
                },
                else => {},
            }
        }

        // Stream player position to remote server at 10 Hz when connected.
        if (app_state.remote.phase == .connected) {
            app_state.remote.state_send_accum += delta_seconds;
            if (app_state.remote.state_send_accum >= 0.10) {
                app_state.remote.state_send_accum = 0.0;
                if (app_state.phys_world) |*phys_world| {
                    if (app_state.remote.session) |*net_session| {
                        const world_pos_f64: [3]f64 = phys_world.worldPositionF64();
                        if (net_session.buildPlayerStateFrame(app_state.allocator, world_pos_f64)) |state_frame| {
                            defer app_state.allocator.free(state_frame);
                            z.net.ws.sendBinary(app_state.remote.ws_handle, state_frame);
                        } else |_| {}
                    }
                }
            }
        }
    }

    /// Resolve the active P2P signaling URL from the UI box, falling back to `z.net.ws.originUrl`
    /// or `ws://127.0.0.1:7777` so zero manual typing is required on WebGPU or local LAN.
    fn resolveP2pSignalUrl(app_state: *const AppState, fallback_buf: []u8) []const u8 {
        const raw: []const u8 = trim(
            u8,
            app_state.ui_state.p2p_signal_url_buf[0..app_state.ui_state.p2p_signal_url_len],
            " \t\r\n",
        );
        if (raw.len > 0) {
            return raw;
        }
        const origin: []const u8 = z.net.ws.originUrl(fallback_buf);
        return if (origin.len > 0) origin else "ws://127.0.0.1:7777";
    }

    /// Copy the active P2P shareable join code (e.g. `"brave-otter-42"`) to the system clipboard.
    fn copyP2pJoinCode(app_state: *AppState) void {
        const code: []const u8 = app_state.p2p.codeSlice();
        if (code.len == 0) {
            return;
        }
        z.setClipboardText(code);
        var msg_buf: [96]u8 = undefined;
        const msg: []const u8 = bufPrint(&msg_buf, "#78e09aCopied join code: #ffd264{s}##", .{code}) catch
            "Join code copied";
        app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 216, .b = 140, .a = 255 });
    }

    /// One-click Host World (16-player `.star` P2P on Native + WebGPU): launches the selected
    /// world if none is open, generates a shareable room code (`"brave-otter-42"`), heap-allocates
    /// `z.net.Session` off the WASM stack, and connects to the signaling relay as `.host`.
    fn startHostP2pWorld(frame: *z.Frame, app_state: *AppState) void {
        if (app_state.session == null) {
            launchSelectedWorld(frame, app_state, app_state.ui_state.selected_world_index);
            if (app_state.session == null) {
                return;
            }
        }
        app_state.remote.disconnect(app_state.allocator);
        app_state.p2p.stop(app_state.allocator);
        app_state.fx.clearRemoteHikers();

        const world_seed: u64 = app_state.session.?.world.world_seed;
        const mix_bits: u64 = @as(u64, @bitCast(z.monotonicMilliseconds())) ^
            (@as(u64, app_state.frame_counter) *% 0x9E37_79B9);
        var code_buf: [32]u8 = undefined;
        const code: []const u8 = z.net.generateRoomName(world_seed ^ mix_bits, &code_buf);
        if (code.len == 0) {
            return;
        }

        const sess: *z.net.Session = app_state.allocator.create(z.net.Session) catch {
            app_state.ui_state.pushToast("#ff8474Out of memory starting P2P host##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        sess.* = z.net.Session.initWithConfig(.{ .topology = .star });

        var url_fallback: [128]u8 = undefined;
        const signal_url: []const u8 = resolveP2pSignalUrl(app_state, &url_fallback);
        sess.connect(signal_url, code);

        app_state.p2p.session = sess;
        app_state.p2p.role = .host;
        app_state.p2p.setCode(code);
        app_state.p2p.setStatus("Connecting relay...");
        // Mirror code into the join box so players can also view or copy it from Multiplayer.
        const copy_n: usize = @min(code.len, app_state.ui_state.p2p_join_code_buf.len);
        @memcpy(app_state.ui_state.p2p_join_code_buf[0..copy_n], code[0..copy_n]);
        app_state.ui_state.p2p_join_code_len = copy_n;
        z.setClipboardText(code);

        var toast_buf: [128]u8 = undefined;
        const toast_msg: []const u8 = bufPrint(
            &toast_buf,
            "#78e09aHosting Co-op:## #ffd264{s}## (copied -- up to 16 hikers)",
            .{code},
        ) catch "Hosting Co-op world";
        app_state.ui_state.pushToast(toast_msg, .{ .r = 96, .g = 216, .b = 136, .a = 255 });
    }

    /// Join a friend's hosted world directly by shareable join code (explicit `.guest` intent with
    /// Ghost-Room Guard: refuses empty rooms and times out cleanly after 2.5 s if no host responds).
    fn startJoinP2pWorld(app_state: *AppState) void {
        const raw_code: []const u8 = trim(
            u8,
            app_state.ui_state.p2p_join_code_buf[0..app_state.ui_state.p2p_join_code_len],
            " \t\r\n",
        );
        if (raw_code.len == 0) {
            app_state.ui_state.pushToast("#ff9c54Paste a friend's join code first (e.g. brave-otter-42).##", .{
                .r = 240,
                .g = 148,
                .b = 72,
                .a = 255,
            });
            return;
        }
        app_state.remote.disconnect(app_state.allocator);
        app_state.p2p.stop(app_state.allocator);
        app_state.fx.clearRemoteHikers();

        const sess: *z.net.Session = app_state.allocator.create(z.net.Session) catch {
            app_state.ui_state.pushToast("#ff8474Out of memory joining P2P world##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        sess.* = z.net.Session.initWithConfig(.{ .topology = .star });

        var url_fallback: [128]u8 = undefined;
        const signal_url: []const u8 = resolveP2pSignalUrl(app_state, &url_fallback);
        sess.connect(signal_url, raw_code);

        app_state.p2p.session = sess;
        app_state.p2p.role = .guest;
        app_state.p2p.welcome_received = false;
        app_state.p2p.handshake_elapsed_sec = 0.0;
        app_state.p2p.authoritative_host_id = 0;
        app_state.p2p.setCode(raw_code);
        app_state.p2p.setStatus("Finding host...");

        var toast_buf: [112]u8 = undefined;
        const msg: []const u8 = bufPrint(&toast_buf, "#7cd6ffJoining code #ffd264{s}##...", .{raw_code}) catch
            "Joining co-op world...";
        app_state.ui_state.pushToast(msg, .{ .r = 96, .g = 186, .b = 248, .a = 255 });
    }

    /// Build a compact `P2pGuestPose` capturing our local hiker's position, look angles, speed,
    /// crouching/lit-match/compass flags, held item, and display name.
    fn buildLocalP2pPose(app_state: *const AppState) net_protocol.P2pGuestPose {
        var pose: net_protocol.P2pGuestPose = .{};
        if (app_state.phys_world) |*phys_world| {
            pose.world_pos = phys_world.worldPositionF64();
            pose.yaw_rad = phys_world.yaw_rad;
            pose.pitch_rad = phys_world.pitch_rad;
            pose.speed_mps = sqrt(
                phys_world.player.linear_velocity[0] * phys_world.player.linear_velocity[0] +
                    phys_world.player.linear_velocity[1] * phys_world.player.linear_velocity[1],
            );
            var flags: u8 = 0;
            if (phys_world.crouch_blend > 0.35) {
                flags |= net_protocol.P2pHikerFlags.crouching;
            }
            if (phys_world.player.ground_state == .on_ground) {
                flags |= net_protocol.P2pHikerFlags.grounded;
            }
            if (app_state.bc.match_flare_timer > 0.02) {
                flags |= net_protocol.P2pHikerFlags.match_lit;
            }
            if (app_state.session) |*active| {
                const held: items.ItemStack = selectedHotbarStack(app_state, @constCast(active));
                if (held.payload == .base_item) {
                    const id: items.ItemId = held.payload.base_item;
                    pose.held_item_id = id;
                    if (id == active.assets.items_reg.built_ins.brass_compass) {
                        flags |= net_protocol.P2pHikerFlags.compass_held;
                    }
                }
            }
            pose.flags = flags;
        }
        pose.active_flag_color = @backingInt(app_state.bc.active_flag_color);
        const raw_name: []const u8 = app_state.ui_state.player_name_buf[0..app_state.ui_state.player_name_len];
        pose.setName(if (raw_name.len > 0) raw_name else "Hiker");
        return pose;
    }

    /// Replicate a terrain block edit over Channel 1 P2P (host broadcasts to all guests; guest
    /// sends to authoritative host).
    fn sendP2pBlockEdit(
        app_state: *AppState,
        world_pos: [3]i32,
        block: voxel.Block,
    ) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        const bytes: []u8 = net_protocol.encodeP2pBlockEdit(app_state.allocator, world_pos, block) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Replicate a backcountry survival action (firewood drop, match strike, flag, cairn, trap)
    /// over Channel 1 P2P.
    fn sendP2pBackcountryAction(app_state: *AppState, act: net_protocol.P2pBackcountryAction) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        const bytes: []u8 = act.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Relay a formatted non-slash hiker chat message over Channel 1 P2P.
    fn sendP2pChat(app_state: *AppState, formatted_line: []const u8) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null or formatted_line.len == 0) {
            return;
        }
        const sender_id: u32 = app_state.p2p.session.?.myId();
        const bytes: []u8 = net_protocol.encodeP2pChat(app_state.allocator, sender_id, formatted_line) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Apply a received `P2pBackcountryAction` into the local world & `BackcountryState`.
    fn applyP2pBackcountryAction(
        app_state: *AppState,
        sender_peer_id: u32,
        act: net_protocol.P2pBackcountryAction,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        switch (act.kind) {
            .drop_wood => {
                const size: backcountry.FirewoodSize = switch (act.arg_u8) {
                    0 => .twig,
                    1 => .branch,
                    else => .log,
                };
                _ = app_state.bc.spawnFirewood(
                    phys_world,
                    &active.assets.items_reg,
                    size,
                    act.pos_f64,
                    physics.quat_identity,
                    act.vec_f32,
                    0.04,
                    .{ 0, 0 },
                    255,
                ) catch 0;
            },
            .match_ignite => {
                if (app_state.bc.findWoodByIdConst(act.arg_u32) != null) {
                    _ = app_state.bc.trySeedFireElement(act.arg_u32, act.vec_f32, 0.42, 0.08);
                } else {
                    // Fallback: ignite closest firewood piece within 1.2 m of the strike point.
                    var best_wid: u32 = 0;
                    var best_d2: f64 = 1.44;
                    for (app_state.bc.firewoods.items) |w| {
                        const dx: f64 = w.world_pos[0] - act.pos_f64[0];
                        const dy: f64 = w.world_pos[1] - act.pos_f64[1];
                        const dz: f64 = w.world_pos[2] - act.pos_f64[2];
                        const d2: f64 = dx * dx + dy * dy + dz * dz;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_wid = w.wood_id;
                        }
                    }
                    if (best_wid != 0) {
                        _ = app_state.bc.trySeedFireElement(best_wid, act.vec_f32, 0.42, 0.08);
                    }
                }
            },
            .place_flag => {
                const saved_col: backcountry.FlagColor = app_state.bc.active_flag_color;
                app_state.bc.active_flag_color = switch (act.arg_u8 % 4) {
                    0 => .orange,
                    1 => .yellow,
                    2 => .blue,
                    else => .red,
                };
                _ = app_state.bc.placeTrailFlag(
                    &active.world,
                    act.block_a,
                    act.block_b,
                    @intCast(@min(act.arg_u32, 65535)),
                );
                app_state.bc.active_flag_color = saved_col;
            },
            .remove_flag => {
                _ = app_state.bc.removeFlagsOnBlock(act.block_a);
            },
            .stack_cairn => {
                _ = app_state.bc.placeOrStackCairn(&active.world, act.block_a);
            },
            .place_snare => {
                const now_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);
                _ = app_state.bc.placeRabbitSnare(
                    &active.world,
                    act.block_a,
                    act.block_b,
                    act.vec_f32[0],
                    now_sec,
                    sender_peer_id,
                );
            },
            .place_fish_trap => {
                const now_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);
                _ = app_state.bc.placeFishTrap(
                    &active.world,
                    act.block_a,
                    act.block_b,
                    act.vec_f32[0],
                    now_sec,
                    sender_peer_id,
                );
            },
        }
    }

    /// Send the authoritative Channel 1 `P2pWelcomeState` (seed, clock, host camp spawn, full
    /// `backcountry.bin` snapshot) and enqueue modified chunks for paced `2 chunks/tick/guest` sync.
    fn sendP2pWelcomeToGuest(app_state: *AppState, guest: *P2pGuestSlot) void {
        const active: *ServerSession = &(app_state.session orelse return);
        var world_name: []const u8 = "Outfirst Trails";
        if (app_state.ui_state.active_world_index) |wi| {
            if (wi < app_state.ui_state.world_count) {
                world_name = app_state.ui_state.worlds[wi].nameSlice();
            }
        }
        const spawn_pos: [3]f64 = if (app_state.phys_world) |*pw|
            pw.worldPositionF64()
        else
            .{ 0.0, 0.0, 24.0 };
        const bc_bytes: []u8 = app_state.bc.encodeBackcountryBin(app_state.allocator) catch return;
        defer app_state.allocator.free(bc_bytes);
        const welcome_pkt: []u8 = net_protocol.P2pWelcomeState.encode(
            app_state.allocator,
            active.world.world_seed,
            active.world.world_time_ticks,
            spawn_pos,
            world_name,
            bc_bytes,
        ) catch return;
        defer app_state.allocator.free(welcome_pkt);
        app_state.p2p.sendCh1Peer(guest.peer_id, welcome_pkt);
        guest.welcomed = true;

        // Queue up to 12 modified LOD-0 chunks for paced streaming (2 chunks/tick/guest).
        guest.chunk_queue_head = 0;
        guest.chunk_queue_count = 0;
        var it: world_sim.ServerWorld.ChunkMap.Iterator = active.world.loaded_chunks.iterator();
        while (it.next()) |entry| {
            if (guest.chunk_queue_count >= guest.chunk_queue.len) {
                break;
            }
            const chunk: *voxel.Chunk = entry.value_ptr.*;
            if (chunk.pos.voxel_size == 1 and chunk.is_modified) {
                guest.chunk_queue[guest.chunk_queue_count] = chunk.pos;
                guest.chunk_queue_count += 1;
            }
        }
    }

    /// Drive the 16-player `.star` P2P session each frame (`z.net.Session.poll`), enforcing the
    /// Ghost-Room Guard, clean no-host-migration teardown, `<= 8 KiB` Channel 1 reassembly, paced
    /// chunk streaming (`2 chunks/tick/guest`), 15 Hz coalesced Channel 0 snapshots, and 2 Hz
    /// authoritative backcountry synchronization.
    fn pollP2pCoop(frame: *z.Frame, app_state: *AppState, delta_seconds: f32) void {
        if (app_state.p2p.role == .none) {
            return;
        }
        const sess: *z.net.Session = app_state.p2p.session orelse {
            app_state.p2p.role = .none;
            return;
        };

        // Ghost-Room Guard timeout for guests if signaling server or host never sends Welcome.
        if (app_state.p2p.role == .guest and !app_state.p2p.welcome_received) {
            app_state.p2p.handshake_elapsed_sec += delta_seconds;
            if (app_state.p2p.handshake_elapsed_sec >= 2.5) {
                var code_copy: [48]u8 = @splat(0);
                const code_len: usize = app_state.p2p.code_len;
                @memcpy(code_copy[0..code_len], app_state.p2p.code_buf[0..code_len]);
                app_state.p2p.stop(app_state.allocator);
                app_state.p2p.setStatus("No active host found");
                var msg_buf: [128]u8 = undefined;
                const msg: []const u8 = bufPrint(
                    &msg_buf,
                    "#ff9c54No active host found for code '{s}'.##",
                    .{code_copy[0..code_len]},
                ) catch "No active host found for that code.";
                app_state.ui_state.pushToast(msg, .{ .r = 240, .g = 128, .b = 64, .a = 255 });
                return;
            }
        }

        while (sess.poll(app_state.ws_recv_buf)) |ev| {
            switch (ev) {
                .joined_as => |my_id| {
                    if (app_state.p2p.role == .host) {
                        app_state.p2p.authoritative_host_id = my_id;
                        app_state.p2p.setStatus("Hosting (ready)");
                    } else {
                        app_state.p2p.setStatus("Handshaking with host...");
                    }
                },
                .host_changed => |hid| {
                    if (app_state.p2p.role == .guest) {
                        // Ghost-Room Guard: if the room was empty, signaling pinned us as host!
                        if (hid == sess.myId() and hid != 0) {
                            var code_copy: [48]u8 = @splat(0);
                            const code_len: usize = app_state.p2p.code_len;
                            @memcpy(code_copy[0..code_len], app_state.p2p.code_buf[0..code_len]);
                            app_state.p2p.stop(app_state.allocator);
                            app_state.p2p.setStatus("No active host found");
                            var msg_buf: [128]u8 = undefined;
                            const msg: []const u8 = bufPrint(
                                &msg_buf,
                                "#ff9c54No active host found for code '{s}'.##",
                                .{code_copy[0..code_len]},
                            ) catch "No active host found.";
                            app_state.ui_state.pushToast(msg, .{ .r = 240, .g = 128, .b = 64, .a = 255 });
                            return;
                        }
                        app_state.p2p.authoritative_host_id = hid;
                    }
                },
                .room_full => {
                    app_state.p2p.stop(app_state.allocator);
                    app_state.p2p.setStatus("Room full (16/16)");
                    app_state.ui_state.pushToast("#ff8474That world is full (16/16 hikers).##", .{
                        .r = 228,
                        .g = 86,
                        .b = 76,
                        .a = 255,
                    });
                    return;
                },
                .peer_joined => |pid| {
                    if (app_state.p2p.role == .host) {
                        _ = app_state.p2p.findOrAddGuest(pid);
                    }
                },
                .peer_state => |ps| {
                    if (app_state.p2p.role == .host and ps.state == .relayed) {
                        if (app_state.p2p.findOrAddGuest(ps.peer)) |guest| {
                            if (!guest.welcomed) {
                                sendP2pWelcomeToGuest(app_state, guest);
                            }
                        }
                    }
                },
                .channel_open => |ch| {
                    if (app_state.p2p.role == .host and ch.channel == 1) {
                        if (app_state.p2p.findOrAddGuest(ch.peer)) |guest| {
                            if (!guest.welcomed) {
                                sendP2pWelcomeToGuest(app_state, guest);
                            }
                        }
                    }
                },
                .peer_left => |pid| {
                    if (app_state.p2p.role == .host) {
                        app_state.p2p.removeGuest(pid);
                        app_state.fx.removeRemoteHiker(pid);
                    } else if (app_state.p2p.role == .guest and pid == app_state.p2p.authoritative_host_id) {
                        // Clean no-host-migration teardown when the host closes their world!
                        z.enableCursor(frame.input);
                        app_state.p2p.stop(app_state.allocator);
                        app_state.p2p.setStatus("Host closed the world");
                        tearDownActiveWorld(app_state);
                        app_state.ui_state.active_world_index = null;
                        app_state.ui_state.screen = .title;
                        app_state.ui_state.pushToast("#ff9c54Host closed the world.##", .{
                            .r = 240,
                            .g = 128,
                            .b = 64,
                            .a = 255,
                        });
                        return;
                    }
                },
                .message => |msg| {
                    if (msg.channel == 0) {
                        if (app_state.p2p.role == .host) {
                            if (net_protocol.P2pGuestPose.decode(msg.bytes)) |pose| {
                                if (app_state.p2p.findOrAddGuest(msg.peer)) |guest| {
                                    guest.pose = pose;
                                    app_state.fx.upsertRemoteHiker(
                                        msg.peer,
                                        pose.world_pos,
                                        pose.yaw_rad,
                                        pose.pitch_rad,
                                        pose.speed_mps,
                                        pose.flags,
                                        pose.held_item_id,
                                        pose.nameSlice(),
                                    );
                                }
                            } else |_| {}
                        } else if (app_state.p2p.role == .guest and msg.peer == app_state.p2p.authoritative_host_id) {
                            if (net_protocol.P2pHostSnapshot.decode(msg.bytes)) |snap| {
                                app_state.p2p.last_snapshot_hiker_count = snap.hiker_count;
                                if (app_state.session) |*active| {
                                    active.world.world_time_ticks = snap.world_time_ticks;
                                }
                                app_state.bc.weather.kind = switch (snap.weather_kind % 4) {
                                    0 => .bluebird,
                                    1 => .valley_mist,
                                    2 => .mountain_rain,
                                    else => .alpine_snow,
                                };
                                app_state.bc.rain_intensity = snap.rain_intensity;
                                app_state.bc.wind_speed = snap.wind_speed;
                                app_state.bc.weather.wind_angle_rad = snap.wind_angle_rad;
                                const my_id: u32 = sess.myId();
                                var hi: usize = 0;
                                while (hi < snap.hiker_count) : (hi += 1) {
                                    const h: net_protocol.P2pHikerSnapshot = snap.hikers[hi];
                                    if (h.peer_id == my_id or h.peer_id == 0) {
                                        continue;
                                    }
                                    app_state.fx.upsertRemoteHiker(
                                        h.peer_id,
                                        h.pose.world_pos,
                                        h.pose.yaw_rad,
                                        h.pose.pitch_rad,
                                        h.pose.speed_mps,
                                        h.pose.flags,
                                        h.pose.held_item_id,
                                        h.pose.nameSlice(),
                                    );
                                }
                                var bi: usize = 0;
                                while (bi < snap.body_count) : (bi += 1) {
                                    const b: net_protocol.P2pBodySnapshot = snap.bodies[bi];
                                    if (app_state.bc.findWoodById(b.body_id)) |wood| {
                                        wood.world_pos = .{
                                            _f64(b.world_pos[0]),
                                            _f64(b.world_pos[1]),
                                            _f64(b.world_pos[2]),
                                        };
                                        wood.rot = b.rot;
                                    }
                                }
                            } else |_| {}
                        }
                    } else if (msg.channel == 1) {
                        const maybe_full: ?[]const u8 = app_state.p2p.reassembler.feed(msg.peer, msg.bytes) catch
                            continue;
                        const full: []const u8 = maybe_full orelse continue;
                        if (full.len == 0) {
                            continue;
                        }
                        const tag_byte: u8 = full[0];
                        if (tag_byte == @backingInt(net_protocol.P2pPacketKind.welcome_state) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.P2pWelcomeState.decode(full)) |w| {
                                app_state.p2p.welcome_received = true;
                                app_state.p2p.setStatus("Connected (Co-op)");
                                tearDownActiveWorld(app_state);
                                if (ServerSession.init(app_state.allocator, null, .{
                                    .world_name = w.world_name,
                                    .world_seed = w.world_seed,
                                    .save_dir = null,
                                    .spawn_radius_chunks = 2,
                                })) |coop_sess_in| {
                                    var coop_sess: ServerSession = coop_sess_in;
                                    coop_sess.world.world_time_ticks = w.world_time_ticks;
                                    launchSessionWithWorld(
                                        frame,
                                        app_state,
                                        coop_sess,
                                        w.world_name,
                                        null,
                                        .survival,
                                        false,
                                    );
                                    if (app_state.phys_world) |*pw| {
                                        pw.player.position = pw.worldToLocal(w.spawn_pos);
                                        _ = pw.maybeRebaseOrigin();
                                        if (w.backcountry_bin.len > 0) {
                                            if (app_state.session) |*act| {
                                                app_state.bc.decodeBackcountryBin(
                                                    w.backcountry_bin,
                                                    pw,
                                                    &act.assets.items_reg,
                                                ) catch |err| {
                                                    std.log.warn(
                                                        "cubyz p2p welcome bc decode: {s}",
                                                        .{@errorName(err)},
                                                    );
                                                };
                                            }
                                        }
                                    }
                                } else |_| {}
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.block_edit)) {
                            if (net_protocol.decodeP2pBlockEdit(full)) |edit| {
                                if (app_state.session) |*active| {
                                    active.world.setBlock(
                                        &active.vfs,
                                        edit.world_pos[0],
                                        edit.world_pos[1],
                                        edit.world_pos[2],
                                        edit.block,
                                    ) catch |err| {
                                        std.log.warn("cubyz p2p block edit: {s}", .{@errorName(err)});
                                    };
                                    if (app_state.mesh_storage) |*ms| {
                                        ms.rebuildAroundWorldBlock(
                                            &active.world,
                                            edit.world_pos[0],
                                            edit.world_pos[1],
                                            edit.world_pos[2],
                                        ) catch |err| {
                                            std.log.warn("cubyz p2p remesh: {s}", .{@errorName(err)});
                                        };
                                    }
                                }
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.broadcastCh1(full);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.chunk_sync) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.decodeP2pChunkSync(full)) |ck| {
                                if (app_state.session) |*active| {
                                    _ = active.world.insertCompressedChunk(ck.pos, ck.compressed_voxels, false) catch
                                        null;
                                    if (app_state.mesh_storage) |*ms| {
                                        _ = ms.rebuildChunk(&active.world, ck.pos) catch false;
                                    }
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.backcountry_action)) {
                            if (net_protocol.P2pBackcountryAction.decode(full)) |act| {
                                applyP2pBackcountryAction(app_state, msg.peer, act);
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.broadcastCh1(full);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.backcountry_sync) and
                            app_state.p2p.role == .guest)
                        {
                            if (full.len > 1) {
                                if (app_state.phys_world) |*pw| {
                                    if (app_state.session) |*act| {
                                        app_state.bc.decodeBackcountryBin(
                                            full[1..],
                                            pw,
                                            &act.assets.items_reg,
                                        ) catch |err| {
                                            std.log.warn("cubyz p2p bc sync: {s}", .{@errorName(err)});
                                        };
                                    }
                                }
                            }
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.chat)) {
                            if (net_protocol.decodeP2pChat(full)) |chat_pkt| {
                                app_state.ui_state.pushChat(chat_pkt.message);
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.broadcastCh1(full);
                                }
                            } else |_| {}
                        }
                    }
                },
            }
        }

        // 15 Hz Channel 0 state loop + paced 2-chunk/tick/guest streaming + 2 Hz fire/camp sync.
        app_state.p2p.pose_accum_sec += delta_seconds;
        if (app_state.p2p.pose_accum_sec >= (1.0 / 15.0)) {
            app_state.p2p.pose_accum_sec = 0.0;
            if (app_state.p2p.role == .guest and app_state.p2p.welcome_received and
                app_state.p2p.authoritative_host_id != 0)
            {
                const my_pose: net_protocol.P2pGuestPose = buildLocalP2pPose(app_state);
                var pose_buf: [96]u8 = undefined;
                if (my_pose.encode(&pose_buf)) |encoded| {
                    sess.sendTo(app_state.p2p.authoritative_host_id, 0, encoded);
                } else |_| {}
            } else if (app_state.p2p.role == .host and app_state.session != null) {
                const active: *ServerSession = &app_state.session.?;
                // Build single coalesced Channel 0 snapshot (up to 16 hikers + 48 nearby bodies).
                var snap: net_protocol.P2pHostSnapshot = .{
                    .world_time_ticks = active.world.world_time_ticks,
                    .weather_kind = @backingInt(app_state.bc.weather.kind),
                    .rain_intensity = app_state.bc.rain_intensity,
                    .wind_speed = app_state.bc.wind_speed,
                    .wind_angle_rad = app_state.bc.weather.wind_angle_rad,
                };
                if (sess.myId() != 0) {
                    snap.hikers[0] = .{
                        .peer_id = sess.myId(),
                        .pose = buildLocalP2pPose(app_state),
                    };
                    snap.hiker_count = 1;
                }
                for (app_state.p2p.guests) |g| {
                    if (g.active and snap.hiker_count < net_protocol.p2p_max_hikers) {
                        snap.hikers[snap.hiker_count] = .{ .peer_id = g.peer_id, .pose = g.pose };
                        snap.hiker_count += 1;
                    }
                }
                for (app_state.bc.firewoods.items) |w| {
                    if (w.dormant or snap.body_count >= net_protocol.p2p_max_snapshot_bodies) {
                        continue;
                    }
                    snap.bodies[snap.body_count] = .{
                        .body_id = w.wood_id,
                        .kind = @backingInt(w.size),
                        .world_pos = .{
                            @floatCast(w.world_pos[0]),
                            @floatCast(w.world_pos[1]),
                            @floatCast(w.world_pos[2]),
                        },
                        .rot = w.rot,
                    };
                    snap.body_count += 1;
                }
                if (snap.encode(app_state.allocator)) |snap_bytes| {
                    defer app_state.allocator.free(snap_bytes);
                    sess.broadcast(0, snap_bytes);
                } else |_| {}

                // Paced Channel 1 chunk streaming: at most 2 chunks/tick/guest!
                for (&app_state.p2p.guests) |*g| {
                    if (!g.active or !g.welcomed or g.chunk_queue_head >= g.chunk_queue_count) {
                        continue;
                    }
                    var sent_chunks: usize = 0;
                    while (sent_chunks < 2 and g.chunk_queue_head < g.chunk_queue_count) : (sent_chunks += 1) {
                        const cpos: voxel.ChunkPosition = g.chunk_queue[g.chunk_queue_head];
                        g.chunk_queue_head += 1;
                        if (active.world.loaded_chunks.get(cpos)) |chunk| {
                            if (chunk.voxels.serializeCompressed(app_state.allocator)) |comp| {
                                defer app_state.allocator.free(comp);
                                if (net_protocol.encodeP2pChunkSync(app_state.allocator, cpos, comp)) |pkt| {
                                    defer app_state.allocator.free(pkt);
                                    app_state.p2p.sendCh1Peer(g.peer_id, pkt);
                                } else |_| {}
                            } else |_| {}
                        }
                    }
                }
            }
        }

        // 2 Hz authoritative backcountry fire/cooking/flag/trap sync from host to all guests.
        if (app_state.p2p.role == .host and app_state.p2p.playerCount() > 1) {
            app_state.p2p.bc_sync_accum_sec += delta_seconds;
            if (app_state.p2p.bc_sync_accum_sec >= 0.50) {
                app_state.p2p.bc_sync_accum_sec = 0.0;
                if (app_state.bc.encodeBackcountryBin(app_state.allocator)) |bc_bin| {
                    defer app_state.allocator.free(bc_bin);
                    if (app_state.allocator.alloc(u8, bc_bin.len + 1)) |pkt| {
                        defer app_state.allocator.free(pkt);
                        pkt[0] = @backingInt(net_protocol.P2pPacketKind.backcountry_sync);
                        @memcpy(pkt[1..], bc_bin);
                        app_state.p2p.broadcastCh1(pkt);
                    } else |_| {}
                } else |_| {}
            }
        }
    }

    /// Run an in-process X25519 + MLDSA44 + ChaCha20-Poly1305 encrypted handshake and chunk-stream
    /// self-test via `runHeadlessSmoke` so the player can verify crypto & serialization right from
    /// the Multiplayer screen without starting an external server. Called by `updateFrame`.
    fn runLocalHandshakeCheck(app_state: *AppState) void {
        const summary: SmokeSummary = runHeadlessSmoke(app_state.allocator, null, .{
            .world_name = "net_check",
            .world_seed = 77777,
            .save_dir = null,
            .tick_count = 4,
            .spawn_radius_chunks = 0,
            .smoke_mode = true,
        }) catch {
            app_state.last_net_handshake_ok = false;
            app_state.ui_state.pushToast("#ff8474Local encrypted handshake failed##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        app_state.last_net_handshake_ok = summary.chunk_stream_matches and summary.reload_block_matches;
        app_state.last_net_encrypted_bytes = summary.encrypted_bytes_sent;
        var msg_buf: [128]u8 = undefined;
        const toast_msg: []const u8 = bufPrint(
            &msg_buf,
            "#78e09aHandshake OK:## {d} encrypted bytes (X25519+MLDSA44)",
            .{summary.encrypted_bytes_sent},
        ) catch "Handshake OK";
        app_state.ui_state.pushToast(toast_msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
    }

    /// Look up the `ItemStack` sitting in the player's currently selected hotbar slot (`0..8`).
    /// Called by `selectedHotbarBlock` (for right-click placement) and `updateFrame` (so the
    /// first-person held-item renderer displays the right tool or block).
    fn selectedHotbarStack(app_state: *const AppState, active: *ServerSession) items.ItemStack {
        if (active.world.players.items.len == 0) {
            return items.ItemStack.empty;
        }
        const player: world_sim.PlayerRecord = active.world.players.items[0];
        if (active.world.inventories.get(player.inventory_id)) |inventory| {
            const slot_index: usize = @min(app_state.ui_state.selected_hotbar_slot, 8);
            if (slot_index < inventory.slots.len) {
                return inventory.slots[slot_index];
            }
        }
        return items.ItemStack.empty;
    }

    /// Resolve which world `voxel.Block` should be placed when right-clicking with the active hotbar
    /// slot (falling back to cobblestone if the player is holding a pickaxe or empty hand).
    /// Called by `stepPlayerAndWorldInteractions`.
    fn selectedHotbarBlock(app_state: *const AppState, active: *ServerSession) ?voxel.Block {
        const stack: items.ItemStack = selectedHotbarStack(app_state, active);
        if (!stack.isEmpty()) {
            switch (stack.payload) {
                .base_item => |item_id| {
                    const spec: items.BaseItemSpec = active.assets.items_reg.specOf(item_id);
                    if (spec.placed_block_type) |block_type| {
                        return .{ .typ = block_type, .data = 0 };
                    }
                },
                else => {},
            }
        }
        return .{ .typ = active.assets.blocks.built_ins.cobblestone, .data = 0 };
    }

    /// Launch a dynamic wooden crate or stone boulder forward from the camera eye into the live
    /// `VoxelPhysicsWorld`. Bound to `G` in `stepPlayerAndWorldInteractions` and to the F9 Physics
    /// Inspector button via `updateFrame`.
    fn throwCrateFromCamera(app_state: *AppState) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const eye_world: [3]f64 = phys_world.eyePositionWorldF64();
        const look_dir: Vec3 = phys_world.lookForward();
        const spawn_world: [3]f64 = .{
            eye_world[0] + _f64(look_dir[0]) * 1.6,
            eye_world[1] + _f64(look_dir[1]) * 1.6,
            eye_world[2] + _f64(look_dir[2]) * 1.6,
        };
        const throw_vel: [3]f32 = .{ look_dir[0] * 11.5, look_dir[1] * 11.5, look_dir[2] * 11.5 + 3.2 };
        const is_boulder: bool = (app_state.frame_counter & 1) == 1;
        const block_type: u16 = if (is_boulder)
            active.assets.blocks.built_ins.cobblestone
        else
            active.assets.blocks.built_ins.oak_planks;
        _ = phys_world.spawnCrateOrBoulder(spawn_world, throw_vel, is_boulder, block_type) catch |err| {
            std.log.warn("cubyz throwCrateFromCamera failed: {s}", .{@errorName(err)});
            return;
        };
        app_state.voxel_audio.playSfx(app_state.voxel_audio.place_sfx, app_state.ui_state.settings, 0.85);
        app_state.ui_state.pushToast(
            if (is_boulder) "#cbd5e1Tossed 3D physics boulder##" else "#ffd264Tossed 3D physics crate##",
            .{ .r = 236, .g = 190, .b = 76, .a = 255 },
        );
    }

    /// Spawn a falling 4-block `Shape.compound` cobblestone arch 5 m ahead of the player to demo
    /// multi-box compound inertia and `ShapeStore.removeShape` recycling. Bound to `B` and the F9
    /// Physics Inspector button.
    fn dropCompoundAhead(app_state: *AppState) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const eye_world: [3]f64 = phys_world.eyePositionWorldF64();
        const forward_dir: Vec3 = phys_world.horizontalForward();
        const spawn_world: [3]f64 = .{
            eye_world[0] + _f64(forward_dir[0]) * 5.0,
            eye_world[1] + _f64(forward_dir[1]) * 5.0,
            eye_world[2] + 3.0,
        };
        const arch_cells = [_][3]f32{
            .{ -0.48, 0.0, 0.0 },
            .{ 0.48, 0.0, 0.0 },
            .{ -0.48, 0.0, 0.94 },
            .{ 0.48, 0.0, 0.94 },
        };
        _ = phys_world.spawnCollapsingCompound(
            spawn_world,
            active.assets.blocks.built_ins.cobblestone,
            &arch_cells,
        ) catch |err| {
            std.log.warn("cubyz dropCompoundAhead failed: {s}", .{@errorName(err)});
            return;
        };
        app_state.voxel_audio.playSfx(app_state.voxel_audio.break_sfx, app_state.ui_state.settings, 0.72);
        app_state.ui_state.pushToast("#7cd6ffDropped collapsing 4-block Compound arch##", .{
            .r = 96,
            .g = 186,
            .b = 248,
            .a = 255,
        });
    }

    /// Trigger a radial physics blast 5.5 m ahead of the player, waking and launching nearby crates,
    /// arches, boats, and ragdolls. Bound to `X` and the F9 Physics Inspector button.
    fn triggerExplosionAhead(app_state: *AppState) void {
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const eye_world: [3]f64 = phys_world.eyePositionWorldF64();
        const forward_dir: Vec3 = phys_world.horizontalForward();
        const blast_world: [3]f64 = .{
            eye_world[0] + _f64(forward_dir[0]) * 5.5,
            eye_world[1] + _f64(forward_dir[1]) * 5.5,
            eye_world[2] - 0.8,
        };
        const affected_count: u32 = phys_world.applyRadialExplosion(blast_world, 12.0, 220.0);
        app_state.voxel_audio.playSfx(app_state.voxel_audio.break_sfx, app_state.ui_state.settings, 0.55);
        var msg_buf: [96]u8 = undefined;
        const toast_msg: []const u8 = bufPrint(
            &msg_buf,
            "#ff9070Radial impulse:## launched {d} rigid bodies!",
            .{affected_count},
        ) catch "Radial impulse!";
        app_state.ui_state.pushToast(toast_msg, .{ .r = 236, .g = 112, .b = 80, .a = 255 });
    }

    /// Whether a finger is what the player points with, and where the thumbs' controls lie on the screen now. Called
    /// once a frame by `updateFrame`, before anything reads or draws them.
    fn placeTouchControls(frame: *const z.Frame, app_state: *AppState) void {
        app_state.touch.is_in_use = z.pointerKind(frame.input) != .mouse;
        if (app_state.touch.is_in_use) {
            app_state.ui_state.chat.greetThumbs();
        }
        // In a brook JUMP jumps as on land; from the waist up it swims, and DOWN dives.
        const is_down_shown: bool = app_state.touch.layout.buttons.get(.sink) != null;
        const can_sink: bool = if (app_state.phys_world) |*phys_world|
            touch_controls.canSink(phys_world.flying, phys_world.submersion_fraction, is_down_shown)
        else
            false;
        const screen: Vec2 = .{ frame.window.widthf(), frame.window.heightf() };
        app_state.touch.layout = touch_controls.Layout.init(screen, .{
            .has_take = app_state.has_take_prompt,
            .has_sink = can_sink,
        });
    }

    /// The most fingers the engine follows at once.
    const most_touches: usize = 10;

    /// The fingers on the screen now, gathered in `room`. Windows, and a headless script, report a finger as the
    /// mouse's left button without a touch point: it is one like the others here, under an id no touch point has.
    fn touchesNow(
        frame: *const z.Frame,
        room: *[most_touches]touch_controls.Touch,
    ) []const touch_controls.Touch {
        var touch_count: usize = 0;
        while (touch_count < most_touches and touch_count < z.getTouchPointCount(frame.input)) : (touch_count += 1) {
            const slot: i32 = @intCast(touch_count);
            room[touch_count] = .{
                .id = z.getTouchPointId(frame.input, slot),
                .position = z.getTouchPosition(frame.input, slot),
            };
        }
        if (touch_count == 0 and z.isMouseButtonDown(frame.input, .left)) {
            room[0] = .{ .id = -1, .position = z.getMousePosition(frame.input) };
            touch_count = 1;
        }
        return room[0..touch_count];
    }

    /// Heart of the active gameplay tick, called once per frame by `updateFrame` whenever the world
    /// is unpaused. Handles pointer lock and mouselook, the thumbs' controls (`touch_controls.zig`),
    /// physics sandbox hotkeys (`G`/`B`/`X`),
    /// fixed 60 Hz `VoxelPhysicsWorld` stepping + telemetry timing, footstep/landing/pickup audio,
    /// `WorldFxState.step`, block & dynamic-entity raycasting, left/right-click mining, kicking,
    /// placing (and forwarding edits over WebSocket when connected), background chunk worker
    /// streaming (`pumpChunkWorkers`), and incremental GPU mesh synchronization.
    fn stepPlayerAndWorldInteractions(
        frame: *z.Frame,
        app_state: *AppState,
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        phys_world: *physics.VoxelPhysicsWorld,
        delta_seconds: f32,
    ) void {
        const playing: bool = app_state.ui_state.screen == .in_game and !app_state.ui_state.chat_open;
        const pointer_locked: bool = z.isPointerLocked(frame.input);

        if (!playing and pointer_locked) {
            z.enableCursor(frame.input);
        }

        // The mouse or the fingers, never both: a browser reports every finger as the mouse's left button too.
        var thumbs: touch_controls.Wishes = .{};
        var turns_held_item: bool = false;
        // A larger yaw turns right (`horizontalRight`), so a motion's x goes in with its own sign.
        const look_sensitivity: f32 = app_state.ui_state.settings.mouse_sensitivity;
        const pitch_sign: f32 = if (app_state.ui_state.settings.invert_y) 1.0 else -1.0;
        if (!playing) {
            app_state.touch.letGo();
        } else if (app_state.touch.is_in_use) {
            var touch_room: [most_touches]touch_controls.Touch = undefined;
            thumbs = app_state.touch.read(touchesNow(frame, &touch_room));
            const turn: Vec2 = thumbs.look * splat2(touch_controls.look_rad_per_pixel * look_sensitivity);
            phys_world.applyLookDelta(turn[0], turn[1] * pitch_sign);
            if (thumbs.slot) |slot| {
                // A tap on the slot already in hand turns what it holds, as `R` does.
                turns_held_item = slot == app_state.ui_state.selected_hotbar_slot;
                app_state.ui_state.selected_hotbar_slot = slot;
            }
            if (thumbs.tapped.contains(.pack)) {
                app_state.ui_state.screen = .inventory;
            }
            if (thumbs.tapped.contains(.menu)) {
                app_state.ui_state.screen = .pause;
            }
        } else {
            const ui_probe: z.ui_real.Ui = .{ .ctx = &app_state.ui_host.ctx };
            const ui_wants_mouse: bool = ui_probe.wantCaptureMouse();
            if (!pointer_locked and !ui_wants_mouse and z.isMouseButtonPressed(frame.input, .left)) {
                z.disableCursor(frame.input);
            }
            const mouse_looking: bool = pointer_locked or
                (!ui_wants_mouse and z.isMouseButtonDown(frame.input, .right));
            if (mouse_looking) {
                const mouse_delta: Vec2 = z.getMouseDelta(frame.input);
                const sensitivity: f32 = 0.0026 * look_sensitivity;
                phys_world.applyLookDelta(mouse_delta[0] * sensitivity, mouse_delta[1] * sensitivity * pitch_sign);
            }
        }

        // The mouse acts once the window holds it: before that, its clicks are for the menus and for taking it.
        const hits: bool = thumbs.pressed.contains(.hit) or
            (pointer_locked and z.isMouseButtonPressed(frame.input, .left));
        const keeps_hitting: bool = thumbs.held.contains(.hit) or
            (pointer_locked and z.isMouseButtonDown(frame.input, .left));
        const uses_item: bool = thumbs.pressed.contains(.use) or
            (pointer_locked and z.isMouseButtonPressed(frame.input, .right));

        if (playing) {
            if (z.isKeyPressed(frame.input, .g)) {
                throwCrateFromCamera(app_state);
            }
            if (z.isKeyPressed(frame.input, .b)) {
                dropCompoundAhead(app_state);
            }
            if (z.isKeyPressed(frame.input, .x)) {
                triggerExplosionAhead(app_state);
            }
        }

        var move_forward: f32 = 0.0;
        var move_right: f32 = 0.0;
        var input: physics.PlayerInput = .{};
        if (playing) {
            if (z.isKeyDown(frame.input, .w)) {
                move_forward += 1.0;
            }
            if (z.isKeyDown(frame.input, .s)) {
                move_forward -= 1.0;
            }
            if (z.isKeyDown(frame.input, .d)) {
                move_right += 1.0;
            }
            if (z.isKeyDown(frame.input, .a)) {
                move_right -= 1.0;
            }
            const goes_up: bool = z.isKeyDown(frame.input, .space) or thumbs.held.contains(.jump);
            const goes_down: bool = z.isKeyDown(frame.input, .left_shift) or thumbs.held.contains(.sink);
            input = .{
                .move_forward = move_forward + thumbs.move[1],
                .move_right = move_right + thumbs.move[0],
                .jump_held = goes_up,
                .jump_pressed = z.isKeyPressed(frame.input, .space) or thumbs.pressed.contains(.jump),
                .sprint_held = z.isKeyDown(frame.input, .left_control) or thumbs.is_running,
                .crouch_held = goes_down,
                .fly_up_held = goes_up,
                .fly_down_held = goes_down,
                .toggle_fly_pressed = z.isKeyPressed(frame.input, .f) or thumbs.tapped.contains(.fly),
            };
        }

        const jumped_now: bool = input.jump_pressed and
            phys_world.player.ground_state == .on_ground and
            !phys_world.flying and
            !phys_world.in_water;
        if (jumped_now) {
            app_state.voxel_audio.playSfx(app_state.voxel_audio.jump_sfx, app_state.ui_state.settings, 1.0);
        }

        // Fixed 60 Hz `zimrphysics` simulation ticks with live monotonic step-time measurement.
        const pre_step_vel_z: f32 = phys_world.player.linear_velocity[2];
        app_state.phys_accum_sec = @min(app_state.phys_accum_sec + delta_seconds, 0.12);
        const phys_step_sec: f32 = 1.0 / 60.0;
        var substep_count: u32 = 0;
        const step_start_ms: f64 = z.monotonicMilliseconds();
        while (app_state.phys_accum_sec >= phys_step_sec and substep_count < 4) : (substep_count += 1) {
            phys_world.stepSimulation(&active.world, input, phys_step_sec) catch {
                app_state.phys_accum_sec = 0.0;
                break;
            };
            input.jump_pressed = false;
            input.toggle_fly_pressed = false;
            app_state.phys_accum_sec -= phys_step_sec;
        }
        const step_elapsed_ms: f32 = @floatCast(@max(z.monotonicMilliseconds() - step_start_ms, 0.0));
        if (substep_count > 0) {
            phys_world.refreshTelemetry(step_elapsed_ms / _f32(substep_count));
        }

        const world_pos: [3]f64 = phys_world.worldPositionF64();
        var player_inventory: ?*items.Inventory = null;
        if (active.world.players.items.len > 0) {
            active.world.players.items[0].position = .{
                @floatCast(world_pos[0]),
                @floatCast(world_pos[1]),
                @floatCast(world_pos[2]),
            };
            player_inventory = active.world.inventories.get(active.world.players.items[0].inventory_id);
        }

        const horiz_speed: f32 = sqrt(
            phys_world.player.linear_velocity[0] * phys_world.player.linear_velocity[0] +
                phys_world.player.linear_velocity[1] * phys_world.player.linear_velocity[1],
        );
        const grounded: bool = phys_world.player.ground_state == .on_ground;
        const foot_kind: wilderness_audio.SfxKind = blk: {
            if (phys_world.in_water) {
                break :blk .step_water;
            }
            const fx: i32 = @floor(world_pos[0]);
            const fy: i32 = @floor(world_pos[1]);
            const fz: i32 = @floor(world_pos[2] - 0.96);
            const under: voxel.Block = active.world.getLoadedBlock(fx, fy, fz) orelse voxel.Block.air;
            const bb: voxel.BuiltInBlocks = active.assets.blocks.built_ins;
            if (under.typ == bb.snow) {
                break :blk .step_snow;
            }
            if (under.typ == bb.oak_log or
                under.typ == bb.spruce_log or
                under.typ == bb.birch_log or
                under.typ == bb.oak_planks or
                under.typ == bb.oak_fence)
            {
                break :blk .step_wood;
            }
            if (under.typ == bb.stone or
                under.typ == bb.cobblestone or
                under.typ == bb.scree_gravel or
                under.typ == bb.river_pebbles or
                under.typ == bb.bedrock or
                under.typ == bb.coal_ore or
                under.typ == bb.iron_ore or
                under.typ == bb.gold_ore)
            {
                break :blk .step_stone;
            }
            break :blk .step_grass;
        };
        if (grounded and !app_state.voxel_audio.was_grounded and pre_step_vel_z < -5.0) {
            app_state.voxel_audio.playWildernessSfx(foot_kind, app_state.ui_state.settings, 0.78);
            app_state.voxel_audio.stride_accum_m = 0.0;
        } else if ((grounded or phys_world.in_water) and horiz_speed > 0.6) {
            app_state.voxel_audio.stride_accum_m += horiz_speed * delta_seconds;
            if (app_state.voxel_audio.stride_accum_m >= 2.2) {
                app_state.voxel_audio.stride_accum_m = 0.0;
                const step_pitch: f32 = if ((app_state.frame_counter & 1) == 0) 0.94 else 1.08;
                app_state.voxel_audio.playWildernessSfx(foot_kind, app_state.ui_state.settings, step_pitch);
            }
        }
        app_state.voxel_audio.was_grounded = grounded;

        const drops_before: usize = app_state.fx.drops.items.len;
        app_state.fx.step(
            &active.world,
            &active.assets.items_reg,
            world_pos,
            horiz_speed,
            grounded,
            player_inventory,
            delta_seconds,
        );
        const phys_collected: u32 = phys_world.stepDynamicDropsCollection(
            &active.assets.items_reg,
            player_inventory,
            delta_seconds,
        );
        if (app_state.fx.drops.items.len < drops_before or phys_collected > 0) {
            app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 1.15);
        }

        if (playing) {
            app_state.target_block = phys_world.pickTargetBlock(&active.world, 6.5);
            app_state.target_entity = if (app_state.touch.is_in_use)
                phys_world.pickForThumb(6.5, app_state.target_block)
            else
                phys_world.pickDynamicEntity(6.5);
        }

        const is_creative: bool = active.world.players.items.len > 0 and
            active.world.players.items[0].gamemode == .creative;
        const selected_slot: usize = @min(app_state.ui_state.selected_hotbar_slot, 8);
        const held_stack: items.ItemStack = selectedHotbarStack(app_state, active);
        const held_item_id: ?items.ItemId = switch (held_stack.payload) {
            .base_item => |id| id,
            else => null,
        };
        const bi: items.BuiltInItems = active.assets.items_reg.built_ins;

        if (playing) {
            // `R` toggles trail-flag color (Orange/Yellow/Blue/Red) or firewood drop alignment.
            if (z.isKeyPressed(frame.input, .r) or turns_held_item) {
                if (held_item_id == bi.trail_flag) {
                    app_state.bc.active_flag_color = app_state.bc.active_flag_color.next();
                    var cbuf: [64]u8 = undefined;
                    const msg: []const u8 = bufPrint(&cbuf, "Trail Flag color: #ffd264{s}##", .{
                        app_state.bc.active_flag_color.label(),
                    }) catch "Flag color changed";
                    app_state.ui_state.pushToast(msg, .{ .r = 248, .g = 156, .b = 62, .a = 255 });
                } else if (held_item_id == bi.firewood_twig or
                    held_item_id == bi.firewood_branch or
                    held_item_id == bi.firewood_log)
                {
                    app_state.bc.drop_lengthwise = !app_state.bc.drop_lengthwise;
                    const align_msg: []const u8 = if (app_state.bc.drop_lengthwise)
                        "Drop orientation: #ffd264Lengthwise##"
                    else
                        "Drop orientation: #ffd264Crosswise##";
                    app_state.ui_state.pushToast(align_msg, .{ .r = 212, .g = 178, .b = 112, .a = 255 });
                }
            }

            // `E` picks up targeted firewood, cooking food, river stone, trail flag, or wild berries.
            if (z.isKeyPressed(frame.input, .e) or thumbs.pressed.contains(.take)) {
                if (player_inventory) |inv| {
                    var mod_block: ?[3]i32 = null;
                    const outcome: backcountry.InteractOutcome = app_state.bc.interactWithTarget(
                        &active.world,
                        &active.vfs,
                        phys_world,
                        &active.assets.items_reg,
                        inv,
                        app_state.target_block,
                        app_state.target_entity,
                        &mod_block,
                    );
                    switch (outcome) {
                        .none => {},
                        .picked_up_item => |picked| {
                            app_state.e_interact_consumed = true;
                            app_state.voxel_audio.playSfx(
                                app_state.voxel_audio.pickup_sfx,
                                app_state.ui_state.settings,
                                1.12,
                            );
                            if (mod_block) |mb| {
                                mesh_storage.rebuildAroundWorldBlock(&active.world, mb[0], mb[1], mb[2]) catch |err| {
                                    std.log.warn("cubyz forage remesh failed: {s}", .{@errorName(err)});
                                };
                                sendP2pBlockEdit(app_state, mb, voxel.Block.air);
                            }
                            var pbuf: [96]u8 = undefined;
                            const msg: []const u8 = bufPrint(&pbuf, "Picked up #78e09a{d}x {s}##", .{
                                picked.count,
                                picked.label,
                            }) catch "Picked up item";
                            app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 208, .b = 136, .a = 255 });
                        },
                        .collected_trap_catch => |catch_info| {
                            app_state.e_interact_consumed = true;
                            app_state.voxel_audio.playWildernessSfx(
                                if (catch_info.kind == .rabbit_snare) .snare_snap else .fish_splash,
                                app_state.ui_state.settings,
                                1.06,
                            );
                            var tbuf: [96]u8 = undefined;
                            const msg: []const u8 = bufPrint(&tbuf, "Collected #78e09a{s}## from trap", .{
                                catch_info.label,
                            }) catch "Collected catch from trap";
                            app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 216, .b = 148, .a = 255 });
                        },
                        .reset_trap => |trap_kind| {
                            app_state.e_interact_consumed = true;
                            app_state.voxel_audio.playWildernessSfx(
                                if (trap_kind == .rabbit_snare) .snare_snap else .fish_splash,
                                app_state.ui_state.settings,
                                0.94,
                            );
                            const msg: []const u8 = if (trap_kind == .rabbit_snare)
                                "#ffd264Reset Rabbit Snare.##"
                            else
                                "#7cd6ffReset Wicker Fish Trap.##";
                            app_state.ui_state.pushToast(msg, .{ .r = 212, .g = 186, .b = 108, .a = 255 });
                        },
                        .too_hot_to_pickup => {
                            app_state.e_interact_consumed = true;
                            app_state.ui_state.pushToast("#ff9c54Too hot to pick up.##", .{
                                .r = 240,
                                .g = 128,
                                .b = 64,
                                .a = 255,
                            });
                        },
                        .inventory_full => {
                            app_state.e_interact_consumed = true;
                            app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                                .r = 228,
                                .g = 86,
                                .b = 76,
                                .a = 255,
                            });
                        },
                    }
                }
            }
        }

        if (playing and (pointer_locked or app_state.touch.is_in_use)) {
            // Emergency Bow Drill friction ignition while holding LMB on a dry twig (3.0 s).
            if (held_item_id == bi.bow_drill) {
                const bow_ignited: bool = app_state.bc.stepBowDrill(
                    phys_world,
                    app_state.target_entity,
                    keeps_hitting,
                    delta_seconds,
                );
                if (bow_ignited) {
                    app_state.voxel_audio.playWildernessSfx(.match_strike, app_state.ui_state.settings, 0.88);
                    app_state.ui_state.pushToast("#ffb854Bow drill ember caught!##", .{
                        .r = 248,
                        .g = 166,
                        .b = 64,
                        .a = 255,
                    });
                    if (app_state.target_entity) |hit| {
                        const wid: u32 = if (app_state.bc.findWoodIndexByPhysId(hit.entity_id)) |wi|
                            app_state.bc.firewoods.items[wi].wood_id
                        else
                            0;
                        sendP2pBackcountryAction(app_state, .{
                            .kind = .match_ignite,
                            .arg_u32 = wid,
                            .pos_f64 = .{
                                _f64(phys_world.floating_origin[0]) + _f64(hit.point_local[0]),
                                _f64(phys_world.floating_origin[1]) + _f64(hit.point_local[1]),
                                _f64(phys_world.floating_origin[2]) + _f64(hit.point_local[2]),
                            },
                        });
                    }
                }
            } else {
                app_state.bc.bow_drill_progress = 0.0;
            }

            if (hits) {
                app_state.fx.triggerSwing();
                const striking_match_on_wood: bool = held_item_id == bi.matches and
                    app_state.target_entity != null and
                    app_state.target_entity.?.kind.isFirewood() and
                    app_state.target_entity.?.distance <= physics.hands_reach;
                if (striking_match_on_wood) {
                    const hit: physics.EntityRayHit = app_state.target_entity.?;
                    const res: backcountry.MatchIgniteResult = app_state.bc.igniteWoodAtWorldHit(
                        phys_world,
                        hit,
                        0.34,
                        0.45,
                    );
                    if (res == .ignited or res == .fizzled_wet_or_thick) {
                        if (!is_creative) {
                            if (player_inventory) |inv| {
                                if (selected_slot < inv.slots.len and inv.slots[selected_slot].count > 0) {
                                    inv.slots[selected_slot].count -= 1;
                                    if (inv.slots[selected_slot].count == 0) {
                                        inv.slots[selected_slot] = items.ItemStack.empty;
                                    }
                                }
                            }
                        }
                        app_state.voxel_audio.playWildernessSfx(
                            if (res == .ignited) .match_strike else .steam_hiss,
                            app_state.ui_state.settings,
                            if (res == .ignited) 1.04 else 0.96,
                        );
                        if (res == .ignited) {
                            const wid: u32 = if (app_state.bc.findWoodIndexByPhysId(hit.entity_id)) |wi|
                                app_state.bc.firewoods.items[wi].wood_id
                            else
                                0;
                            sendP2pBackcountryAction(app_state, .{
                                .kind = .match_ignite,
                                .arg_u32 = wid,
                                .pos_f64 = .{
                                    _f64(phys_world.floating_origin[0]) + _f64(hit.point_local[0]),
                                    _f64(phys_world.floating_origin[1]) + _f64(hit.point_local[1]),
                                    _f64(phys_world.floating_origin[2]) + _f64(hit.point_local[2]),
                                },
                            });
                        } else if (res == .fizzled_wet_or_thick) {
                            app_state.ui_state.pushToast("#b8cbe0Too thick or damp -- start with dry twigs.##", .{
                                .r = 164,
                                .g = 186,
                                .b = 208,
                                .a = 255,
                            });
                        }
                    }
                } else {
                    // A blow pushes only what the line of sight itself meets, not what a thumb could take beside it.
                    const hit_entity_closer: bool = if (app_state.target_entity) |entity_hit|
                        !entity_hit.is_beside_ray and
                            (if (app_state.target_block) |target| entity_hit.distance <= target.distance else true)
                    else
                        false;
                    if (hit_entity_closer) {
                        const push_imp: f32 = if (app_state.target_entity.?.kind.isFirewood()) 18.0 else 180.0;
                        phys_world.pushTargetedEntity(app_state.target_entity.?, push_imp);
                        app_state.voxel_audio.playWildernessSfx(
                            if (app_state.target_entity.?.kind.isFirewood()) .branch_clatter else .cairn_clink,
                            app_state.ui_state.settings,
                            0.94,
                        );
                    } else if (app_state.target_block) |target| {
                        const hit_x: i32 = target.hit_block[0];
                        const hit_y: i32 = target.hit_block[1];
                        const hit_z: i32 = target.hit_block[2];
                        const hit_block: voxel.Block = active.world.getLoadedBlock(hit_x, hit_y, hit_z) orelse
                            voxel.Block.air;
                        const is_bedrock: bool = hit_block.typ == active.assets.blocks.built_ins.bedrock;
                        if (!hit_block.isAir() and !is_bedrock) {
                            // Breaking a tree trunk automatically returns any tied trail flags.
                            const popped_flags: u16 = app_state.bc.removeFlagsOnBlock(.{ hit_x, hit_y, hit_z });
                            if (popped_flags > 0) {
                                if (player_inventory) |inv| {
                                    _ = inv.insertStack(
                                        &active.assets.items_reg,
                                        .fromBaseItem(bi.trail_flag, popped_flags),
                                    );
                                }
                                sendP2pBackcountryAction(app_state, .{
                                    .kind = .remove_flag,
                                    .block_a = .{ hit_x, hit_y, hit_z },
                                });
                            }
                            active.world.setBlock(&active.vfs, hit_x, hit_y, hit_z, voxel.Block.air) catch |err| {
                                std.log.warn("cubyz break block failed: {s}", .{@errorName(err)});
                            };
                            mesh_storage.rebuildAroundWorldBlock(&active.world, hit_x, hit_y, hit_z) catch |err| {
                                std.log.warn("cubyz remesh after break failed: {s}", .{@errorName(err)});
                            };
                            app_state.fx.spawnBlockBreakBurst(
                                &active.assets.blocks,
                                hit_x,
                                hit_y,
                                hit_z,
                                hit_block.typ,
                                14,
                            ) catch |err| {
                                std.log.warn("cubyz break burst failed: {s}", .{@errorName(err)});
                            };
                            const drop_item_id: items.ItemId = entities_fx.findItemIdForBlock(
                                &active.assets.blocks,
                                &active.assets.items_reg,
                                hit_block.typ,
                            );
                            _ = phys_world.spawnTumblingDrop(
                                .{ _f64(hit_x) + 0.5, _f64(hit_y) + 0.5, _f64(hit_z) + 0.5 },
                                .{ 0.6, -0.4, 3.6 },
                                hit_block.typ,
                                drop_item_id,
                                1,
                            ) catch |err| {
                                std.log.warn("cubyz spawn physics drop failed: {s}", .{@errorName(err)});
                            };
                            app_state.voxel_audio.playSfx(
                                app_state.voxel_audio.break_sfx,
                                app_state.ui_state.settings,
                                0.95,
                            );
                            sendP2pBlockEdit(app_state, .{ hit_x, hit_y, hit_z }, voxel.Block.air);
                            if (app_state.remote.phase == .connected) {
                                if (app_state.remote.session) |*net_session| {
                                    if (net_session.buildBlockUpdateFrame(
                                        app_state.allocator,
                                        .{ hit_x, hit_y, hit_z },
                                        voxel.Block.air,
                                    )) |update_frame| {
                                        defer app_state.allocator.free(update_frame);
                                        z.net.ws.sendBinary(app_state.remote.ws_handle, update_frame);
                                    } else |_| {}
                                }
                            }
                        }
                    }
                }
            } else if (uses_item) {
                var consumed_item: bool = false;
                var handled_bc_rmb: bool = false;

                if (held_item_id) |id| {
                    if (id == bi.matches) {
                        handled_bc_rmb = true;
                        if (app_state.target_entity) |hit| {
                            if (hit.kind.isFirewood() and hit.distance <= physics.hands_reach) {
                                app_state.fx.triggerSwing();
                                const res: backcountry.MatchIgniteResult = app_state.bc.igniteWoodAtWorldHit(
                                    phys_world,
                                    hit,
                                    0.34,
                                    0.45,
                                );
                                if (res == .ignited or res == .fizzled_wet_or_thick) {
                                    consumed_item = true;
                                    app_state.voxel_audio.playWildernessSfx(
                                        if (res == .ignited) .match_strike else .steam_hiss,
                                        app_state.ui_state.settings,
                                        if (res == .ignited) 1.04 else 0.96,
                                    );
                                    if (res == .ignited) {
                                        const wid: u32 = if (app_state.bc.findWoodIndexByPhysId(hit.entity_id)) |wi|
                                            app_state.bc.firewoods.items[wi].wood_id
                                        else
                                            0;
                                        sendP2pBackcountryAction(app_state, .{
                                            .kind = .match_ignite,
                                            .arg_u32 = wid,
                                            .pos_f64 = .{
                                                _f64(phys_world.floating_origin[0]) + _f64(hit.point_local[0]),
                                                _f64(phys_world.floating_origin[1]) + _f64(hit.point_local[1]),
                                                _f64(phys_world.floating_origin[2]) + _f64(hit.point_local[2]),
                                            },
                                        });
                                    } else if (res == .fizzled_wet_or_thick) {
                                        app_state.ui_state.pushToast(
                                            "#b8cbe0Too thick or damp -- start with dry twigs.##",
                                            .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                                        );
                                    }
                                }
                            }
                        }
                    } else if (id == bi.firewood_twig or id == bi.firewood_branch or id == bi.firewood_log) {
                        handled_bc_rmb = true;
                        app_state.fx.triggerSwing();
                        const size: backcountry.FirewoodSize = if (id == bi.firewood_twig)
                            .twig
                        else if (id == bi.firewood_branch)
                            .branch
                        else
                            .log;
                        const drop_pose: backcountry.FreeformDropPose = app_state.bc.computeFreeformDropPose(
                            phys_world,
                            app_state.target_block,
                            app_state.target_entity,
                        );
                        const wood_id: u32 = app_state.bc.spawnFirewood(
                            phys_world,
                            &active.assets.items_reg,
                            size,
                            drop_pose.world_pos,
                            drop_pose.rot,
                            drop_pose.vel,
                            0.04,
                            .{ 0, 0 },
                            255,
                        ) catch 0;
                        if (wood_id != 0) {
                            consumed_item = true;
                            app_state.voxel_audio.playWildernessSfx(
                                .branch_clatter,
                                app_state.ui_state.settings,
                                if (size == .twig) 1.18 else if (size == .branch) 1.0 else 0.82,
                            );
                            sendP2pBackcountryAction(app_state, .{
                                .kind = .drop_wood,
                                .arg_u8 = @backingInt(size),
                                .pos_f64 = drop_pose.world_pos,
                                .vec_f32 = drop_pose.vel,
                            });
                        }
                    } else if (id == bi.raw_rabbit or id == bi.raw_trout) {
                        handled_bc_rmb = true;
                        app_state.fx.triggerSwing();
                        const kind: backcountry.CookingFoodKind = if (id == bi.raw_rabbit) .rabbit else .trout;
                        const drop_pose: backcountry.FreeformDropPose = app_state.bc.computeFreeformDropPose(
                            phys_world,
                            app_state.target_block,
                            app_state.target_entity,
                        );
                        const cook_id: u32 = app_state.bc.spawnCookingFood(
                            phys_world,
                            &active.assets.items_reg,
                            kind,
                            drop_pose.world_pos,
                            drop_pose.rot,
                            drop_pose.vel,
                            0.0,
                        ) catch 0;
                        if (cook_id != 0) {
                            consumed_item = true;
                            app_state.voxel_audio.playWildernessSfx(
                                .food_sizzle,
                                app_state.ui_state.settings,
                                1.0,
                            );
                        }
                    } else if (id == bi.cooked_rabbit or
                        id == bi.cooked_trout or
                        id == bi.charred_meat or
                        id == bi.wild_berries)
                    {
                        handled_bc_rmb = true;
                        app_state.fx.triggerSwing();
                        const relief: f32 = if (id == bi.cooked_rabbit)
                            0.65
                        else if (id == bi.cooked_trout)
                            0.55
                        else if (id == bi.charred_meat)
                            0.28
                        else
                            0.12;
                        app_state.bc.vitals.eatFood(relief);
                        consumed_item = true;
                        app_state.voxel_audio.playWildernessSfx(
                            .eat_crunch,
                            app_state.ui_state.settings,
                            1.02,
                        );
                    } else if (id == bi.trail_flag) {
                        handled_bc_rmb = true;
                        if (app_state.target_block) |target| {
                            if (target.distance <= 4.0 and target.normal[2] == 0) {
                                const day_num: u16 = @intCast(@min(active.world.world_time_ticks / 24000, 65535));
                                if (app_state.bc.placeTrailFlag(
                                    &active.world,
                                    target.hit_block,
                                    target.normal,
                                    day_num,
                                )) {
                                    app_state.fx.triggerSwing();
                                    consumed_item = true;
                                    app_state.voxel_audio.playWildernessSfx(
                                        .flag_tie,
                                        app_state.ui_state.settings,
                                        1.04,
                                    );
                                    sendP2pBackcountryAction(app_state, .{
                                        .kind = .place_flag,
                                        .arg_u8 = @backingInt(app_state.bc.active_flag_color),
                                        .arg_u32 = day_num,
                                        .block_a = target.hit_block,
                                        .block_b = target.normal,
                                    });
                                }
                            }
                        }
                    } else if (id == bi.river_stone) {
                        handled_bc_rmb = true;
                        app_state.fx.triggerSwing();
                        var stacked_cairn: bool = false;
                        if (app_state.target_block) |target| {
                            if (target.distance <= 4.0 and target.normal[2] > 0) {
                                stacked_cairn = app_state.bc.placeOrStackCairn(&active.world, target.hit_block);
                            }
                        }
                        if (stacked_cairn) {
                            consumed_item = true;
                            app_state.voxel_audio.playWildernessSfx(
                                .cairn_clink,
                                app_state.ui_state.settings,
                                1.06,
                            );
                            if (app_state.target_block) |target| {
                                sendP2pBackcountryAction(app_state, .{
                                    .kind = .stack_cairn,
                                    .block_a = target.hit_block,
                                });
                            }
                        } else {
                            const drop_pose: backcountry.FreeformDropPose = app_state.bc.computeFreeformDropPose(
                                phys_world,
                                app_state.target_block,
                                app_state.target_entity,
                            );
                            if (phys_world.spawnHearthStoneBody(
                                drop_pose.world_pos,
                                drop_pose.rot,
                                drop_pose.vel,
                                bi.river_stone,
                            )) |_| {
                                consumed_item = true;
                                app_state.voxel_audio.playWildernessSfx(
                                    .cairn_clink,
                                    app_state.ui_state.settings,
                                    0.86,
                                );
                            } else |_| {}
                        }
                    } else if (id == bi.rabbit_snare) {
                        handled_bc_rmb = true;
                        if (app_state.target_block) |target| {
                            if (target.distance <= 4.5 and target.normal[2] > 0) {
                                const now_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);
                                if (app_state.bc.placeRabbitSnare(
                                    &active.world,
                                    target.hit_block,
                                    target.normal,
                                    phys_world.yaw_rad,
                                    now_sec,
                                    0,
                                )) {
                                    app_state.fx.triggerSwing();
                                    consumed_item = true;
                                    app_state.voxel_audio.playWildernessSfx(
                                        .snare_snap,
                                        app_state.ui_state.settings,
                                        1.02,
                                    );
                                    app_state.ui_state.pushToast(
                                        "#78e09aRabbit Snare set -- mark the trail and check back later.##",
                                        .{ .r = 104, .g = 208, .b = 136, .a = 255 },
                                    );
                                    sendP2pBackcountryAction(app_state, .{
                                        .kind = .place_snare,
                                        .block_a = target.hit_block,
                                        .block_b = target.normal,
                                        .vec_f32 = .{ phys_world.yaw_rad, 0.0, 0.0 },
                                    });
                                } else {
                                    app_state.ui_state.pushToast(
                                        "#d8c088Place snares on flat grass, dirt, or snow in woodland.##",
                                        .{ .r = 216, .g = 192, .b = 136, .a = 255 },
                                    );
                                }
                            }
                        }
                    } else if (id == bi.fish_trap) {
                        handled_bc_rmb = true;
                        if (app_state.target_block) |target| {
                            if (target.distance <= 5.0) {
                                const now_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);
                                if (app_state.bc.placeFishTrap(
                                    &active.world,
                                    target.hit_block,
                                    target.place_block,
                                    phys_world.yaw_rad,
                                    now_sec,
                                    0,
                                )) {
                                    app_state.fx.triggerSwing();
                                    consumed_item = true;
                                    app_state.voxel_audio.playWildernessSfx(
                                        .fish_splash,
                                        app_state.ui_state.settings,
                                        0.98,
                                    );
                                    app_state.ui_state.pushToast(
                                        "#7cd6ffWicker Fish Trap submerged -- check back after exploring.##",
                                        .{ .r = 96, .g = 192, .b = 248, .a = 255 },
                                    );
                                    sendP2pBackcountryAction(app_state, .{
                                        .kind = .place_fish_trap,
                                        .block_a = target.hit_block,
                                        .block_b = target.place_block,
                                        .vec_f32 = .{ phys_world.yaw_rad, 0.0, 0.0 },
                                    });
                                } else {
                                    app_state.ui_state.pushToast(
                                        "#b8cbe0Aim at shallow creek or lake water over a solid bed.##",
                                        .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                                    );
                                }
                            }
                        }
                    } else if (id == bi.brass_compass or id == bi.bow_drill or id == bi.plant_fiber) {
                        handled_bc_rmb = true;
                    }
                }

                if (consumed_item and !is_creative) {
                    if (player_inventory) |inv| {
                        if (selected_slot < inv.slots.len and inv.slots[selected_slot].count > 0) {
                            inv.slots[selected_slot].count -= 1;
                            if (inv.slots[selected_slot].count == 0) {
                                inv.slots[selected_slot] = items.ItemStack.empty;
                            }
                        }
                    }
                }

                if (!handled_bc_rmb) {
                    if (app_state.target_block) |target| {
                        app_state.fx.triggerSwing();
                        const place_x: i32 = target.place_block[0];
                        const place_y: i32 = target.place_block[1];
                        const place_z: i32 = target.place_block[2];
                        const overlaps_player: bool = phys_world.blockOverlapsPlayer(place_x, place_y, place_z);
                        if (!overlaps_player) {
                            if (selectedHotbarBlock(app_state, active)) |place_block| {
                                active.world.setBlock(&active.vfs, place_x, place_y, place_z, place_block) catch |err| {
                                    std.log.warn("cubyz place block failed: {s}", .{@errorName(err)});
                                };
                                mesh_storage.rebuildAroundWorldBlock(
                                    &active.world,
                                    place_x,
                                    place_y,
                                    place_z,
                                ) catch |err| {
                                    std.log.warn("cubyz remesh after place failed: {s}", .{@errorName(err)});
                                };
                                app_state.fx.spawnBlockBreakBurst(
                                    &active.assets.blocks,
                                    place_x,
                                    place_y,
                                    place_z,
                                    place_block.typ,
                                    6,
                                ) catch |err| {
                                    std.log.warn("cubyz place burst failed: {s}", .{@errorName(err)});
                                };
                                app_state.voxel_audio.playSfx(
                                    app_state.voxel_audio.place_sfx,
                                    app_state.ui_state.settings,
                                    1.04,
                                );
                                sendP2pBlockEdit(app_state, .{ place_x, place_y, place_z }, place_block);
                                if (app_state.remote.phase == .connected) {
                                    if (app_state.remote.session) |*net_session| {
                                        if (net_session.buildBlockUpdateFrame(
                                            app_state.allocator,
                                            .{ place_x, place_y, place_z },
                                            place_block,
                                        )) |update_frame| {
                                            defer app_state.allocator.free(update_frame);
                                            z.net.ws.sendBinary(app_state.remote.ws_handle, update_frame);
                                        } else |_| {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Advance Outfirst Trails backcountry simulation (5 Hz fire, stasis, cooking, compass, vitals).
        app_state.bc.step(
            &active.world,
            phys_world,
            &active.assets.items_reg,
            player_inventory,
            selected_slot,
            is_creative,
            delta_seconds,
        );
        if (app_state.bc.vitals.dead and app_state.ui_state.screen == .in_game) {
            z.enableCursor(frame.input);
            app_state.ui_state.screen = .dead;
        }

        // Stream surrounding 5-LOD chunks off the main thread via `zimr.jobs` Web Workers / threads.
        pumpChunkWorkers(
            app_state,
            active,
            mesh_storage,
            phys_world,
            app_state.ui_state.settings.render_distance,
            delta_seconds,
        );
        app_state.world_renderer.syncMeshes(frame.gpu.queue, mesh_storage) catch |err| {
            std.log.warn("cubyz mesh sync failed: {s}", .{@errorName(err)});
        };
    }

    /// Startup hook registered on `app_spec.init` and called once by `zimr` after the GPU device is
    /// ready. Loads Atkinson Mono with `loadFont`, which draws its outlines afresh at whatever size
    /// they land at on screen, so its thin strokes stay whole; initializes the UI host and 9-slice stone
    /// atlas, compiles the animated menu background shader, allocates `WorldRenderer` (with GPU
    /// compute frustum culling if supported, falling back cleanly to the CPU twin otherwise),
    /// synthesizes the procedural sound bank, allocates reusable worker and WebSocket buffers, and
    /// kicks off the async browser OPFS save scan on the web.
    fn initState(allocator: Allocator, frame: *z.Frame, app_state: *AppState) !void {
        const font: z.Font = try z.loadFont(frame, allocator, atkinson_mono_ttf, 16);
        errdefer z.unloadFont(allocator, font);

        var ui_host: z.UiHost = .init(allocator, font);
        errdefer ui_host.deinit();

        var skin_atlas: game_ui.UiSkinAtlas = try .init(allocator, frame);
        errdefer skin_atlas.deinit();

        const bg_shader: z.shader.LoadedShader(menu_bg_io) = try z.shader.loadShaderVF(
            trivial_vs_io,
            menu_bg_io,
            .{
                .f = frame.gpu,
                .gpa = allocator,
                .vs_wgsl_source = trivial_vs_wgsl,
                .fs_wgsl_source = menu_bg_wgsl,
                .label = "cubyz_menu_bg",
            },
        );
        errdefer {
            var tmp_bg: z.shader.LoadedShader(menu_bg_io) = bg_shader;
            tmp_bg.deinit();
        }

        const caps: z.wgpu.DeviceCapabilities = z.wgpu.deviceCapabilities(frame.gpu.device);
        var world_renderer: renderer.WorldRenderer = try .init(allocator, frame, caps);
        errdefer world_renderer.deinit();

        const worker_buf: []u8 = try allocator.alloc(u8, kernels.registry.max_output);
        errdefer allocator.free(worker_buf);
        const ws_buf: []u8 = try allocator.alloc(u8, net_protocol.max_packet_payload_bytes + 4096);
        errdefer allocator.free(ws_buf);

        app_state.* = .{
            .allocator = allocator,
            .font = font,
            .ui_host = ui_host,
            .skin_atlas = skin_atlas,
            .menu_bg_shader = bg_shader,
            .world_renderer = world_renderer,
            .fx = entities_fx.WorldFxState.init(allocator, 0xC0B7_2026),
            .bc = backcountry.BackcountryState.init(allocator, 0),
            .voxel_audio = VoxelAudio.init(allocator, frame),
            .ui_state = game_ui.UiState.initDefault(),
            .caps = caps,
            .worker_result_buf = worker_buf,
            .ws_recv_buf = ws_buf,
            .p2p = P2pCoopLink.initSolo(allocator),
        };
        if (comptime z.host.kind == .web) {
            app_state.opfs_list_handle = z.web.storage.listFiles("worlds/");
        }
        app_state.world_renderer.attachGpuCullPipe(frame) catch |err| {
            std.log.warn("cubyz gpu cull pipe falling back to CPU twin: {s}", .{@errorName(err)});
        };
        app_state.ui_host.ctx.style.font = &app_state.font;
        app_state.ui_host.ctx.style.font_size = 16.0;
    }

    /// Main per-frame update and render callback registered on `app_spec.update` and driven by
    /// `zimr`'s host loop (browser `requestAnimationFrame`, desktop window loop, or headless GPU
    /// runner). Steps UI timers, music volume, OPFS/file-drop polling, WebSocket multiplayer, fixed
    /// 20 Hz world ticks + 60 Hz player/physics interactions, draws either the live 3D voxel world or
    /// the parallax title-screen sky shader, renders the HUD/menus via `game_ui.renderUiFrame`,
    /// syncs slash-command side effects (`/time`, `/tp`), and dispatches the returned `UiAction`.
    fn updateFrame(frame: *z.Frame, app_state: *AppState) void {
        app_state.frame_counter += 1;
        app_state.e_interact_consumed = false;
        const delta_seconds: f32 = clamp(frame.time.delta_time, 0.0001, 0.25);
        const instant_fps: f32 = 1.0 / delta_seconds;
        app_state.smoothed_fps = app_state.smoothed_fps * 0.90 + instant_fps * 0.10;
        app_state.smoothed_frame_ms = app_state.smoothed_frame_ms * 0.90 + (delta_seconds * 1000.0) * 0.10;
        const advance_menu_day: bool = app_state.session == null and app_state.ui_state.screen != .pause;
        app_state.ui_state.tick(delta_seconds, advance_menu_day);
        if (z.isMouseButtonPressed(frame.input, .left) or
            z.isMouseButtonPressed(frame.input, .right) or
            z.isKeyPressed(frame.input, .w) or
            z.isKeyPressed(frame.input, .e) or
            z.isKeyPressed(frame.input, .space) or
            z.isKeyPressed(frame.input, .enter))
        {
            app_state.voxel_audio.wilderness.noteUserGesture();
        }
        app_state.voxel_audio.syncMusicVolume(app_state.ui_state.settings);
        placeTouchControls(frame, app_state);

        pollOpfsAndUserfileImports(frame, app_state);
        pollRemoteServerLink(frame, app_state, delta_seconds);
        pollP2pCoop(frame, app_state, delta_seconds);

        if (comptime z.host.kind == .headless) {
            if (app_state.frame_counter == 10 and app_state.session == null) {
                launchSelectedWorld(frame, app_state, 0);
            }
        }

        var ambient_targets: wilderness_audio.AmbientMixTargets = .{ .wind_level = 0.25 };
        if (app_state.session) |*active| {
            const world_is_running: bool = app_state.ui_state.screen == .in_game or
                app_state.ui_state.screen == .inventory or
                app_state.ui_state.screen == .sign_editor;
            if (world_is_running) {
                const cycle_mult: f32 = clamp(app_state.ui_state.settings.day_cycle_speed, 0.0, 5.0);
                app_state.sim_accum_sec += delta_seconds * @max(cycle_mult, 0.0);
                const tick_step: f32 = 0.05;
                var sim_substeps: u32 = 0;
                while (app_state.sim_accum_sec >= tick_step and sim_substeps < 8) : (sim_substeps += 1) {
                    active.world.tickSimulation(tick_step) catch {
                        app_state.sim_accum_sec = 0.0;
                        break;
                    };
                    app_state.sim_accum_sec -= tick_step;
                }
                const clock: backcountry.BackcountryClock =
                    backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
                app_state.ui_state.day_phase = clock.render_day_phase;

                if (app_state.mesh_storage) |*mesh_storage| {
                    if (app_state.phys_world) |*phys_world| {
                        const burnouts_before: u64 = app_state.bc.burnout_events_total;
                        stepPlayerAndWorldInteractions(
                            frame,
                            app_state,
                            active,
                            mesh_storage,
                            phys_world,
                            delta_seconds,
                        );
                        if (app_state.bc.burnout_events_total > burnouts_before) {
                            app_state.voxel_audio.playWildernessSfx(.branch_snap, app_state.ui_state.settings, 0.96);
                        }
                        ambient_targets = app_state.bc.computeAmbientMixTargets(&active.world, phys_world, clock);
                    }
                }
            }
        }
        app_state.voxel_audio.wilderness.stepAmbient(
            &app_state.voxel_audio.audio.sounds,
            app_state.ui_state.settings.master_volume,
            app_state.ui_state.settings.music_volume,
            ambient_targets,
            delta_seconds,
        );

        z.clearViewport(frame, .{ .r = 10, .g = 14, .b = 22, .a = 255 });
        const has_3d_world: bool = app_state.session != null and app_state.phys_world != null;
        if (has_3d_world) {
            const active: *ServerSession = &app_state.session.?;
            const phys_world: *const physics.VoxelPhysicsWorld = &app_state.phys_world.?;
            const held_stack: items.ItemStack = selectedHotbarStack(app_state, active);
            app_state.world_renderer.renderWorld(
                frame,
                &active.world,
                phys_world,
                &app_state.fx,
                &app_state.bc,
                held_stack,
                app_state.target_block,
                app_state.ui_state.day_phase,
                app_state.ui_state.settings.fov_degrees,
                viewDistanceM(app_state.ui_state.settings.render_distance),
                app_state.ui_state.settings.resolution_scale,
                app_state.ui_state.settings.bloom_enabled,
                app_state.ui_state.settings.shadows_enabled,
            );
        } else {
            const screen_width: f32 = @max(frame.window.widthf(), 1.0);
            const screen_height: f32 = @max(frame.window.heightf(), 1.0);
            const mouse_pos: Vec2 = z.getMousePosition(frame.input);
            const parallax_x: f32 = clamp((mouse_pos[0] / screen_width) - 0.5, -0.5, 0.5);
            const parallax_y: f32 = clamp((mouse_pos[1] / screen_height) - 0.5, -0.5, 0.5);
            const dim_amount: f32 = if (app_state.ui_state.screen == .title) 0.12 else 0.42;

            app_state.menu_bg_shader.pushUbo(frame.gpu.queue, .{
                .resolution = .{ screen_width, screen_height },
                .time_sec = frame.time.time,
                .day_phase = app_state.ui_state.day_phase,
                .dim_amount = dim_amount,
                .parallax_x = parallax_x,
                .parallax_y = parallax_y,
            });
            z.bindFullscreenShader(frame.gl, menu_bg_io, &app_state.menu_bg_shader);
            z.drawFullscreenTriangle(frame.gl);
        }

        const ui: z.ui_real.Ui = app_state.ui_host.begin(frame);
        const render_stats: renderer.RenderStats = app_state.world_renderer.last_stats;
        var prompt_buf: [128]u8 = undefined;
        var view: game_ui.LiveWorldView = .{
            .block_icon_tex_id = app_state.world_renderer.icon_baker.tex_id,
            .caps = app_state.caps,
            .fps = app_state.smoothed_fps,
            .frame_ms = app_state.smoothed_frame_ms,
            .scene_width = app_state.world_renderer.hdr_width,
            .scene_height = app_state.world_renderer.hdr_height,
            .regions_saved_total = app_state.regions_saved_total,
            .last_net_handshake_ok = app_state.last_net_handshake_ok,
            .last_net_encrypted_bytes = app_state.last_net_encrypted_bytes,
            .resident_gpu_chunks = render_stats.resident_gpu_chunks,
            .visible_chunks = render_stats.visible_chunks,
            .drawn_faces = render_stats.drawn_faces,
            .transparent_faces = render_stats.transparent_faces,
            .arena_used_faces = render_stats.arena_used_faces,
            .arena_capacity_faces = render_stats.arena_capacity_faces,
            .transparent_arena_used_faces = render_stats.transparent_arena_used_faces,
            .entity_boxes_drawn = render_stats.entity_boxes_drawn,
            .using_gpu_indirect = render_stats.using_gpu_indirect,
            .using_dual_source = render_stats.using_dual_source,
            .bloom_active = render_stats.bloom_active,
            .eye_in_water = render_stats.eye_in_water,
            .pointer_locked = z.isPointerLocked(frame.input),
            .thumbs = if (app_state.touch.is_in_use) &app_state.touch else null,
            .workers_parallel = z.jobs.parallel(),
            .worker_jobs_active = activeChunkJobCount(app_state),
            .worker_jobs_completed = app_state.worker_jobs_completed,
            .storage_backend = storageBackendLabel(),
            .archive_bytes_ready = if (app_state.last_archive_bytes) |buf| buf.len else 0,
            .remote_connected = app_state.remote.phase == .connected,
            .remote_connecting = app_state.remote.phase != .disconnected and app_state.remote.phase != .connected,
            .remote_status = app_state.remote.statusSlice(),
            .p2p_active = app_state.p2p.role != .none,
            .p2p_is_host = app_state.p2p.role == .host,
            .p2p_code = app_state.p2p.codeSlice(),
            .p2p_player_count = app_state.p2p.playerCount(),
            .p2p_status = app_state.p2p.statusSlice(),
            .audio_active = app_state.voxel_audio.ready,
            .survival_cue = app_state.bc.vitals.cue,
            .death_cause = app_state.bc.vitals.death_cause,
            .distance_hiked_m = app_state.bc.vitals.distance_hiked_m,
            .flags_placed_count = app_state.bc.trail_flags.items.len,
            .active_fire_elements = app_state.bc.activeFireElementCount(),
            .live_firewood_count = app_state.bc.liveFirewoodCount(),
        };
        var prev_world_time_ticks: u64 = 0;
        var prev_player_pos: [3]f64 = .{ 0.0, 0.0, 0.0 };
        if (app_state.session) |*active| {
            view.world = &active.world;
            view.blocks = &active.assets.blocks;
            view.items_reg = &active.assets.items_reg;
            view.recipes = &active.assets.recipes;
            prev_world_time_ticks = active.world.world_time_ticks;
            const clock: backcountry.BackcountryClock =
                backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
            view.clock_phase_label = clock.phase_label;
            view.clock_day_number = clock.day_number;
            if (active.world.players.items.len > 0) {
                prev_player_pos = active.world.players.items[0].position;
            }
            if (app_state.phys_world) |*phys_world| {
                const held_stack: items.ItemStack = selectedHotbarStack(app_state, active);
                const prompt: backcountry.InteractPrompt = app_state.bc.buildInteractPrompt(
                    &active.world,
                    phys_world,
                    &active.assets.items_reg,
                    held_stack,
                    app_state.target_block,
                    app_state.target_entity,
                    &prompt_buf,
                );
                view.interact_prompt = prompt.text;
                view.has_e_interact = app_state.e_interact_consumed or prompt.has_e_action;
                app_state.has_take_prompt = prompt.has_e_action;
            }
        }
        if (app_state.phys_world) |*phys_world| {
            view.player_world_pos = phys_world.worldPositionF64();
            view.floating_origin = phys_world.floating_origin;
            view.player_grounded = phys_world.player.ground_state == .on_ground;
            view.player_flying = phys_world.flying;
            view.player_in_water = phys_world.in_water;
            view.phys_telemetry = phys_world.telemetry;
        }
        if (app_state.target_block) |target| {
            view.target_block = target.hit_block;
        }
        if (app_state.target_entity) |entity_hit| {
            view.targeted_entity_kind = entity_hit.kind;
        }

        const action: game_ui.UiAction = game_ui.renderUiFrame(
            frame,
            ui,
            &app_state.ui_state,
            &app_state.skin_atlas,
            view,
        );
        app_state.ui_host.render(frame);

        if (app_state.ui_state.pending_p2p_chat_len > 0) {
            const chat_len: usize = app_state.ui_state.pending_p2p_chat_len;
            app_state.ui_state.pending_p2p_chat_len = 0;
            sendP2pChat(app_state, app_state.ui_state.pending_p2p_chat_buf[0..chat_len]);
        }

        // Synchronize `/time` and `/tp` slash-command mutations into the renderer and physics engine.
        if (app_state.session) |*active| {
            if (active.world.world_time_ticks != prev_world_time_ticks) {
                const clock: backcountry.BackcountryClock =
                    backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
                app_state.ui_state.day_phase = clock.render_day_phase;
            }
            if (active.world.players.items.len > 0) {
                const new_pos: [3]f64 = active.world.players.items[0].position;
                const moved_by_cmd: bool = @abs(new_pos[0] - prev_player_pos[0]) > 0.01 or
                    @abs(new_pos[1] - prev_player_pos[1]) > 0.01 or
                    @abs(new_pos[2] - prev_player_pos[2]) > 0.01;
                if (moved_by_cmd) {
                    if (app_state.phys_world) |*phys_world| {
                        phys_world.player.position = phys_world.worldToLocal(new_pos);
                        phys_world.player.linear_velocity = vec(0.0, 0.0, 0.0);
                        _ = phys_world.maybeRebaseOrigin();
                    }
                }
            }
        }

        switch (action) {
            .none => {},
            .launch_world => |req| launchSelectedWorld(frame, app_state, req.world_index),
            .save_world => saveOrExportActiveWorld(app_state, false),
            .export_world => saveOrExportActiveWorld(app_state, true),
            .save_sign => saveSignFromEditor(app_state),
            .respawn_at_camp => {
                app_state.bc.vitals.respawnAtCamp();
                const camp_pos: [3]f64 = app_state.bc.vitals.last_camp_pos;
                if (app_state.phys_world) |*phys_world| {
                    phys_world.player.position = phys_world.worldToLocal(camp_pos);
                    phys_world.player.linear_velocity = vec(0.0, 0.0, 0.0);
                    _ = phys_world.maybeRebaseOrigin();
                }
                if (app_state.session) |*active| {
                    if (active.world.players.items.len > 0) {
                        active.world.players.items[0].position = camp_pos;
                    }
                }
                app_state.ui_state.screen = .in_game;
                app_state.ui_state.pushToast("#78e09aWoke up at camp -- your trails await.##", .{
                    .r = 96,
                    .g = 212,
                    .b = 128,
                    .a = 255,
                });
            },
            .return_to_title => {
                z.enableCursor(frame.input);
                app_state.remote.disconnect(app_state.allocator);
                app_state.p2p.stop(app_state.allocator);
                app_state.fx.clearRemoteHikers();
                tearDownActiveWorld(app_state);
                app_state.ui_state.active_world_index = null;
                app_state.ui_state.screen = .title;
            },
            .run_local_net_handshake => runLocalHandshakeCheck(app_state),
            .connect_remote_server => beginRemoteServerConnect(app_state),
            .disconnect_remote_server => app_state.remote.disconnect(app_state.allocator),
            .host_p2p_world => startHostP2pWorld(frame, app_state),
            .join_p2p_world => startJoinP2pWorld(app_state),
            .stop_p2p_world => {
                app_state.p2p.stop(app_state.allocator);
                app_state.fx.clearRemoteHikers();
                app_state.ui_state.pushToast("#ffd264Left Co-op P2P session.##", .{
                    .r = 236,
                    .g = 190,
                    .b = 76,
                    .a = 255,
                });
            },
            .copy_p2p_code => copyP2pJoinCode(app_state),
            .throw_crate => throwCrateFromCamera(app_state),
            .drop_compound => dropCompoundAhead(app_state),
            .trigger_explosion => triggerExplosionAhead(app_state),
            .quit => {
                if (comptime z.host.drives_own_frames) {
                    z.requestQuit();
                }
            },
        }
    }

    /// Managed `zimr` application descriptor exported as `pub const app` for web, desktop, and
    /// headless GPU builds (`build.zig`).
    pub const app_spec: z.AppSpec(AppState) = .{
        .config = .{
            .window = .{
                .title = "Outfirst Trails (zimr)",
                .width = 1280,
                .height = 720,
                .depth_format = .depth24_plus,
            },
        },
        .init = initState,
        .deinit = deinitState,
        .update = updateFrame,
        .memory = .managed,
    };
} else struct {};

/// Public `zimr` entry-point binding picked up by `zimr`'s platform runner (`cubyz` target).
pub const app = if (cubyz_opts.enable_client) ClientApp.app_spec else struct {};

// ============================================================================
// Unified Test Suite (`zbuild test-cubyz`)
// ============================================================================

test "cubyz submodules all compile and pass their tests" {
    refAllDecls(voxel);
    refAllDecls(items);
    refAllDecls(terrain);
    refAllDecls(world_sim);
    refAllDecls(net_protocol);
    refAllDecls(meshing);
    refAllDecls(physics);
    refAllDecls(entities_fx);
    refAllDecls(backcountry);
    refAllDecls(touch_controls);
    refAllDecls(chat_log);
    refAllDecls(texture_levels);
    refAllDecls(fire_occupancy);
    refAllDecls(wilderness_audio);
    refAllDecls(cubyz_compute);
}

test "cubyz_compute buildChunkIndirectDraws passes visible, culls behind/outside, and protects near-camera AABB" {
    const k = @import("kompute");
    const Mat = zm.Mat;
    const Vec = zm.Vec;
    const length3 = zm.length3;
    const lookAtRh = zm.lookAtRh;
    const mulMat = zm.mulMat;
    const perspectiveFovRh = zm.perspectiveFovRh;
    const vec = zm.vec;
    const vec4 = zm.vec4;
    const look_mat: Mat = lookAtRh(
        vec(0.0, 0.0, 0.0),
        vec(0.0, 1.0, 0.0),
        vec(0.0, 0.0, 1.0),
    );
    const proj_mat: Mat = perspectiveFovRh(1.2, 16.0 / 9.0, 0.1, 200.0);
    const view_proj: Mat = mulMat(proj_mat, look_mat);

    const row_0: Vec = vec4(view_proj[0][0], view_proj[1][0], view_proj[2][0], view_proj[3][0]);
    const row_1: Vec = vec4(view_proj[0][1], view_proj[1][1], view_proj[2][1], view_proj[3][1]);
    const row_2: Vec = vec4(view_proj[0][2], view_proj[1][2], view_proj[2][2], view_proj[3][2]);
    const row_3: Vec = vec4(view_proj[0][3], view_proj[1][3], view_proj[2][3], view_proj[3][3]);
    const raw_planes: [6]Vec = .{ row_3 + row_0, row_3 - row_0, row_3 + row_1, row_3 - row_1, row_2, row_3 - row_2 };
    var planes: [6]Vec = undefined;
    for (raw_planes, 0..) |plane, plane_index| {
        const normal_len: f32 = length3(plane);
        planes[plane_index] = vec4(
            plane[0] / normal_len,
            plane[1] / normal_len,
            plane[2] / normal_len,
            plane[3] / normal_len,
        );
    }

    // Slot 0: directly in front (+Y = 40..72) -> VISIBLE.
    // Slot 1: directly behind (-Y = -80..-48) -> CULLED.
    // Slot 2: far off to the right (+X = 180..212, +Y = 20..52) -> CULLED.
    // Slot 3: encloses camera at origin (-16..+16) -> VISIBLE via near-camera AABB guard.
    cubyz_compute.g.B.chunk_aabb_min[0] = vec4(-16.0, 40.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[0] = vec4(16.0, 72.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[1] = vec4(-16.0, -80.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[1] = vec4(16.0, -48.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[2] = vec4(180.0, 20.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[2] = vec4(212.0, 52.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[3] = vec4(-16.0, -16.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[3] = vec4(16.0, 16.0, 16.0, 1.0);

    var slot_index: u32 = 0;
    while (slot_index < 4) : (slot_index += 1) {
        cubyz_compute.g.B.chunk_ranges[slot_index * 4 + 0] = 600;
        cubyz_compute.g.B.chunk_ranges[slot_index * 4 + 1] = slot_index * 600;
        cubyz_compute.g.B.chunk_ranges[slot_index * 4 + 2] = slot_index;
        cubyz_compute.g.B.chunk_ranges[slot_index * 4 + 3] = 0;
    }

    const params: cubyz_compute.Params = .{
        .left_nx = planes[0][0],
        .left_ny = planes[0][1],
        .left_nz = planes[0][2],
        .left_d = planes[0][3],
        .right_nx = planes[1][0],
        .right_ny = planes[1][1],
        .right_nz = planes[1][2],
        .right_d = planes[1][3],
        .bottom_nx = planes[2][0],
        .bottom_ny = planes[2][1],
        .bottom_nz = planes[2][2],
        .bottom_d = planes[2][3],
        .top_nx = planes[3][0],
        .top_ny = planes[3][1],
        .top_nz = planes[3][2],
        .top_d = planes[3][3],
        .near_nx = planes[4][0],
        .near_ny = planes[4][1],
        .near_nz = planes[4][2],
        .near_d = planes[4][3],
        .far_nx = planes[5][0],
        .far_ny = planes[5][1],
        .far_nz = planes[5][2],
        .far_d = planes[5][3],
        .camera_x = 0.0,
        .camera_y = 0.0,
        .camera_z = 0.0,
        .chunk_count = 4,
    };

    var thread_id: u32 = 0;
    while (thread_id < 4) : (thread_id += 1) {
        const ctx: k.Ctx(cubyz_compute) = .{ .id = thread_id, .params = params };
        cubyz_compute.buildChunkIndirectDraws(ctx);
    }

    // Slot 0 visible, slot 1 behind (culled), slot 2 off-side (culled), slot 3 enclosing camera (visible).
    try expectEqual(@as(u32, 600), cubyz_compute.g.B.indirect_cmds[0 * 4 + 0]);
    try expectEqual(@as(u32, 1), cubyz_compute.g.B.indirect_cmds[0 * 4 + 1]);
    try expectEqual(@as(u32, 0), cubyz_compute.g.B.indirect_cmds[1 * 4 + 1]);
    try expectEqual(@as(u32, 0), cubyz_compute.g.B.indirect_cmds[2 * 4 + 1]);
    try expectEqual(@as(u32, 600), cubyz_compute.g.B.indirect_cmds[3 * 4 + 0]);
    try expectEqual(@as(u32, 1), cubyz_compute.g.B.indirect_cmds[3 * 4 + 1]);
}

test "runHeadlessSmoke verifies spawn gen, MLDSA44 streaming, simulation ticks, and .region reload" {
    const allocator: Allocator = testing_allocator;
    const settings: GameSettings = .{
        .world_name = "smoke_test",
        .world_seed = 424242,
        .save_dir = null,
        .tick_count = 10,
        .spawn_radius_chunks = 1,
        .smoke_mode = true,
    };

    const summary: SmokeSummary = try runHeadlessSmoke(allocator, null, settings);
    try expectEqual(@as(u64, 18), summary.chunks_generated);
    try expectEqual(@as(u64, 1), summary.chunks_loaded_on_reload);
    try expectEqual(@as(usize, 1), summary.regions_written);
    try expectEqual(@as(u64, 10), summary.ticks_simulated);
    try expect(summary.encrypted_bytes_sent > 0);
    try expect(summary.chunk_stream_matches);
    try expect(summary.reload_block_matches);
    try expect(summary.slash_stats_ok);
}

test "parseServerArgs parses all supported flags" {
    const smoke_argv = [_][:0]const u8{
        "cubyz-server",
        "--world",
        "alpha",
        "--seed",
        "12345",
        "--save-dir",
        "/tmp/world_alpha",
        "--ticks",
        "40",
        "--spawn-radius",
        "2",
        "--smoke",
    };
    const parsed: GameSettings = try parseServerArgs(&smoke_argv);
    try expectEqualStrings("alpha", parsed.world_name);
    try expectEqual(@as(u64, 12345), parsed.world_seed);
    try expectEqualStrings("/tmp/world_alpha", parsed.save_dir.?);
    try expectEqual(@as(u32, 40), parsed.tick_count);
    try expectEqual(@as(i32, 2), parsed.spawn_radius_chunks);
    try expect(parsed.smoke_mode);
    try expect(!parsed.listen_ws);

    const listen_argv = [_][:0]const u8{
        "cubyz-server",
        "--world",
        "crossplay",
        "--listen",
        "--port",
        "47650",
    };
    const listen_cfg: GameSettings = try parseServerArgs(&listen_argv);
    try expectEqualStrings("crossplay", listen_cfg.world_name);
    try expect(listen_cfg.listen_ws);
    try expect(!listen_cfg.smoke_mode);
    try expectEqual(@as(u16, 47650), listen_cfg.listen_port);

    const bench_argv = [_][:0]const u8{ "cubyz-server", "--bench" };
    const bench_cfg: GameSettings = try parseServerArgs(&bench_argv);
    try expect(bench_cfg.bench_mode);
    try expect(!bench_cfg.smoke_mode);
}

test "updateCoarseLodVisibility swaps coarse parent and finer children atomically with zero overlap" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 1234, &blocks, &items_reg);
    defer world.deinit();

    var mesh_storage: meshing.MeshStorage = try .init(gpa);
    defer mesh_storage.deinit();

    const parent_pos: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 2 };
    const parent_bounds: meshing.MeshBounds = .{
        .min_local = .{ 0.0, 0.0, 0.0 },
        .max_local = .{ 64.0, 64.0, 20.0 },
        .has_geometry = true,
    };
    const child_bounds: meshing.MeshBounds = .{
        .min_local = .{ 0.0, 0.0, 0.0 },
        .max_local = .{ 32.0, 32.0, 20.0 },
        .has_geometry = true,
    };

    _ = try mesh_storage.installPrebuiltMesh(parent_pos, parent_bounds, &.{}, &.{});

    // Install 3 of the 4 z=0 children: coarse parent must stay visible and all 3 children hidden.
    const child_positions = [4]voxel.ChunkPosition{
        .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 },
        .{ .world_x = 32, .world_y = 0, .world_z = 0, .voxel_size = 1 },
        .{ .world_x = 0, .world_y = 32, .world_z = 0, .voxel_size = 1 },
        .{ .world_x = 32, .world_y = 32, .world_z = 0, .voxel_size = 1 },
    };
    var idx: usize = 0;
    while (idx < 3) : (idx += 1) {
        const cpos: voxel.ChunkPosition = child_positions[idx];
        const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
        chunk_ptr.* = try voxel.Chunk.init(gpa, cpos);
        try world.loaded_chunks.put(gpa, cpos, chunk_ptr);
        _ = try mesh_storage.installPrebuiltMesh(cpos, child_bounds, &.{}, &.{});
    }

    updateCoarseLodVisibility(&world, &mesh_storage);
    try expect(!mesh_storage.entries.get(parent_pos).?.hidden_by_finer_lod);
    idx = 0;
    while (idx < 3) : (idx += 1) {
        try expect(mesh_storage.entries.get(child_positions[idx]).?.hidden_by_finer_lod);
    }

    // Install the 4th child: coarse parent hides and all 4 children become visible in one swap.
    const last_pos: voxel.ChunkPosition = child_positions[3];
    const last_chunk: *voxel.Chunk = try gpa.create(voxel.Chunk);
    last_chunk.* = try voxel.Chunk.init(gpa, last_pos);
    try world.loaded_chunks.put(gpa, last_pos, last_chunk);
    _ = try mesh_storage.installPrebuiltMesh(last_pos, child_bounds, &.{}, &.{});

    updateCoarseLodVisibility(&world, &mesh_storage);
    try expect(mesh_storage.entries.get(parent_pos).?.hidden_by_finer_lod);
    for (child_positions) |cpos| {
        try expect(!mesh_storage.entries.get(cpos).?.hidden_by_finer_lod);
    }
}

test "once every chunk has landed, the ground under the player is drawn in full detail and only once" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 1234, &blocks, &items_reg);
    defer world.deinit();

    var mesh_storage: meshing.MeshStorage = try .init(gpa);
    defer mesh_storage.deinit();

    // Land every chunk the streamer asks for, one at a time, over flat ground: only a chunk the ground
    // passes through has geometry.
    const ground_z: i32 = 20;
    const player_block: [3]i32 = .{ 5, 5, ground_z };
    const rings: [5]LodRingSpec = buildLodRingSpecs(8.0);
    while (findNextMissingChunk(&world, &rings, player_block, &.{})) |chunk_pos| {
        const chunk_ptr: *voxel.Chunk = try gpa.create(voxel.Chunk);
        chunk_ptr.* = try voxel.Chunk.init(gpa, chunk_pos);
        try world.loaded_chunks.put(gpa, chunk_pos, chunk_ptr);

        const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, chunk_pos.voxel_size);
        const ground_in_chunk: i32 = ground_z - chunk_pos.world_z;
        const ground_passes_through: bool = ground_in_chunk >= 0 and ground_in_chunk < span;
        const ground_bounds: meshing.MeshBounds = .{
            .min_local = .{ 0.0, 0.0, 0.0 },
            .max_local = .{ _f32(span), _f32(span), _f32(ground_in_chunk) },
            .has_geometry = true,
        };
        const bounds: meshing.MeshBounds = if (ground_passes_through) ground_bounds else .{};
        _ = try mesh_storage.installPrebuiltMesh(chunk_pos, bounds, &.{}, &.{});
    }
    updateCoarseLodVisibility(&world, &mesh_storage);

    // The levels that draw the ground at the player's feet, as the sum of their voxel sizes: 1 is full
    // detail alone, 16 the coarsest alone, 21 levels 1, 4 and 16 on top of each other.
    var drawn_voxel_sizes: u32 = 0;
    for (rings) |ring| {
        const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, ring.voxel_size);
        const pos_under_player: voxel.ChunkPosition = .{
            .world_x = @divFloor(player_block[0], span) * span,
            .world_y = @divFloor(player_block[1], span) * span,
            .world_z = @divFloor(ground_z, span) * span,
            .voxel_size = ring.voxel_size,
        };
        const is_drawn: bool = if (mesh_storage.entries.get(pos_under_player)) |mesh|
            !mesh.hidden_by_finer_lod
        else
            false;
        if (is_drawn) {
            drawn_voxel_sizes += ring.voxel_size;
        }
    }
    try expectEqual(@as(u32, 1), drawn_voxel_sizes);
}

test "the view ends before the loaded ground does, at every render distance and wherever the player stands" {
    var quarter_steps: u32 = 0;
    while (quarter_steps <= 48) : (quarter_steps += 1) {
        const render_distance: f32 = 4.0 + 0.25 * _f32(quarter_steps);
        const rings: [5]LodRingSpec = buildLodRingSpecs(render_distance);
        const outermost: LodRingSpec = rings[rings.len - 1];
        const span: i32 = @as(i32, voxel.chunk_size) * @as(i32, outermost.voxel_size);
        // The first and the last block of a chunk are the two places nearest to where the loaded ground ends.
        for ([_]i32{ 0, @divFloor(span, 2), span - 1 }) |player_x| {
            const player_chunk: i32 = @divFloor(player_x, span);
            const loaded_west_m: i32 = player_x - (player_chunk - outermost.radius_xy) * span;
            const loaded_east_m: i32 = (player_chunk + outermost.radius_xy + 1) * span - player_x;
            const nearest_end_m: f32 = _f32(@min(loaded_west_m, loaded_east_m));
            try expect(viewDistanceM(render_distance) <= nearest_end_m - 50.0);
        }
    }
    // The slider keeps its meaning: a longer render distance is a longer view, over its whole range.
    try expect(viewDistanceM(8.0) > viewDistanceM(4.0) + 400.0);
    try expect(viewDistanceM(16.0) > viewDistanceM(8.0) + 900.0);
}

test "the fog hides nothing where it starts, more with every step, and everything from the view's end on" {
    const end_m: f32 = viewDistanceM(8.0);
    const start_m: f32 = end_m * 0.37;
    try expectEqual(@as(f32, 0.0), distance_fog.fogAmount(0.0, start_m, end_m));
    try expectEqual(@as(f32, 0.0), distance_fog.fogAmount(start_m, start_m, end_m));
    var hidden_so_far: f32 = 0.0;
    var step: u32 = 1;
    while (step <= 100) : (step += 1) {
        const hidden: f32 = distance_fog.fogAmount(start_m + (end_m - start_m) * _f32(step) / 100.0, start_m, end_m);
        try expect(hidden > hidden_so_far);
        hidden_so_far = hidden;
    }
    try expectEqual(@as(f32, 1.0), distance_fog.fogAmount(end_m, start_m, end_m));
    try expectEqual(@as(f32, 1.0), distance_fog.fogAmount(end_m * 2.0, start_m, end_m));
}

test "the haze glows toward the sun and toward the moon, each with its own strength and color, and not across" {
    const Vec = zm.Vec;
    const vec3 = zm.vec3;
    const vec4 = zm.vec4;
    const sun_strength: f32 = 0.5;
    const moon_strength: f32 = 0.1;
    const sun_dir: Vec = vec4(0.6, 0.0, 0.8, moon_strength);
    const toward_sun: [3]f32 = distance_fog.hazeGlow(vec3(0.6, 0.0, 0.8), sun_dir, sun_strength);
    const toward_moon: [3]f32 = distance_fog.hazeGlow(vec3(-0.6, 0.0, -0.8), sun_dir, sun_strength);
    const across: [3]f32 = distance_fog.hazeGlow(vec3(0.0, 1.0, 0.0), sun_dir, sun_strength);
    // Warm around the sun: most red, least blue. Cool around the moon: the other way round.
    for ([_]f32{ 0.5, 0.31, 0.14 }, toward_sun) |expected, glow| {
        try expectApproxEqAbs(expected, glow, 1.0e-5);
    }
    for ([_]f32{ 0.056, 0.068, 0.096 }, toward_moon) |expected, glow| {
        try expectApproxEqAbs(expected, glow, 1.0e-5);
    }
    for (across) |glow| {
        try expectEqual(@as(f32, 0.0), glow);
    }
}

test "a pixel's span of texels is what the camera's own projection gives, on every side of a block" {
    const Mat = zm.Mat;
    const Vec = zm.Vec;
    const Vec2 = zm.Vec2;
    const Vec3 = zm.Vec3;
    const length = zm.length;
    const lookAtRh = zm.lookAtRh;
    const mulMat = zm.mulMat;
    const mulMatPoint = zm.mulMatPoint;
    const perspectiveFovRh = zm.perspectiveFovRh;
    const splat2 = zm.splat2;
    const splat3 = zm.splat3;
    const tanRad = zm.tanRad;
    const vec = zm.vec;
    const vec3 = zm.vec3;
    const vec4 = zm.vec4;
    const screen: Vec2 = .{ 1280.0, 720.0 };
    const aspect: f32 = screen[0] / screen[1];
    const fov_y_rad: f32 = physics.verticalFov(75.0, aspect);
    // Ahead, to the right and down: 0.48, 0.80 and -0.36 make a vector of length 1.
    const forward: Vec3 = vec3(0.48, 0.80, -0.36);
    const view: Mat = lookAtRh(vec(0.0, 0.0, 0.0), vec(forward[0], forward[1], forward[2]), vec(0.0, 0.0, 1.0));
    const view_proj: Mat = mulMat(perspectiveFovRh(fov_y_rad, aspect, 0.1, 500.0), view);
    const view_axis: Vec = vec4(forward[0], forward[1], forward[2], 2.0 * tanRad(fov_y_rad * 0.5) / screen[1]);
    const onScreen = struct {
        fn pixelOf(seen_through: Mat, size: Vec2, point: Vec3) Vec2 {
            const clip: Vec = mulMatPoint(seen_through, point);
            return .{ clip[0] / clip[3] * 0.5 * size[0], clip[1] / clip[3] * 0.5 * size[1] };
        }
    }.pixelOf;

    // Each side of a block with the two axes that `chunk_opaque_vs.zig` lays its picture along.
    const up: Vec3 = vec3(0.0, 0.0, 1.0);
    const east: Vec3 = vec3(1.0, 0.0, 0.0);
    const north: Vec3 = vec3(0.0, 1.0, 0.0);
    const sides = [_][3]Vec3{ .{ up, east, north }, .{ east, north, up }, .{ north, east, up } };
    // From the eye: the ground nearby, far ahead, and toward the side of the picture, where a wide view stretches.
    const rays = [_]Vec3{ vec3(2.0, 3.0, -1.6), vec3(40.0, 60.0, -1.6), vec3(9.0, 2.0, -1.6), vec3(-1.0, 6.0, 2.5) };
    for (sides) |side| {
        const normal: Vec3, const first_axis: Vec3, const second_axis: Vec3 = side;
        for (rays) |ray| {
            const spans: Vec2 = crisp_texels.texelsPerPixel(normal, ray, view_axis);
            // How far the point moves over the screen for a metre along each axis, from a step to either side of it.
            const step_m: f32 = 0.002 * length(ray);
            const first_step: Vec3 = first_axis * splat3(step_m);
            const second_step: Vec3 = second_axis * splat3(step_m);
            const along_first: Vec2 = (onScreen(view_proj, screen, ray + first_step) -
                onScreen(view_proj, screen, ray - first_step)) / splat2(2.0 * step_m);
            const along_second: Vec2 = (onScreen(view_proj, screen, ray + second_step) -
                onScreen(view_proj, screen, ray - second_step)) / splat2(2.0 * step_m);
            const area: f32 = @abs(along_first[0] * along_second[1] - along_first[1] * along_second[0]);
            try expectApproxEqRel(16.0 * length(along_second) / area, spans[0], 0.01);
            try expectApproxEqRel(16.0 * length(along_first) / area, spans[1], 0.01);
        }
    }
}

test "texels larger than a pixel stay square with edges a pixel wide, and smaller ones are read where they lie" {
    const Vec2 = zm.Vec2;
    const splat2 = zm.splat2;
    // A pixel spans a tenth of a texel. Inside texel 3 the sampler reads its middle, whose color is the texel's own.
    const fine: Vec2 = @splat(0.1);
    for ([_]f32{ 3.06, 3.3, 3.5, 3.94 }) |position| {
        const read: Vec2 = crisp_texels.crispUv(splat2(position / 16.0), fine);
        try expectApproxEqAbs(@as(f32, 3.5), read[0] * 16.0, 1.0e-4);
        try expectApproxEqAbs(@as(f32, 3.5), read[1] * 16.0, 1.0e-4);
    }
    // On the edge between two texels it reads half of each, and it crosses over within that pixel, never backwards.
    try expectApproxEqAbs(@as(f32, 4.0), crisp_texels.crispUv(splat2(4.0 / 16.0), fine)[0] * 16.0, 1.0e-4);
    var before: f32 = 0.0;
    var step: u32 = 0;
    while (step <= 1000) : (step += 1) {
        const read: f32 = crisp_texels.crispUv(splat2(_f32(step) * 0.002 / 16.0), fine)[0] * 16.0;
        try expect(read >= before - 1.0e-4 and read <= before + 0.021);
        before = @max(before, read);
        if (step == 0) {
            before = read;
        }
    }
    // Two spans at once: the ground far ahead is coarse along the view and still fine across it.
    const slanted: Vec2 = crisp_texels.crispUv(splat2(3.3 / 16.0), .{ 4.0, 0.1 });
    try expectApproxEqAbs(@as(f32, 3.3), slanted[0] * 16.0, 1.0e-4);
    try expectApproxEqAbs(@as(f32, 3.5), slanted[1] * 16.0, 1.0e-4);
}

test "a face is drawn a 64th of a pixel beyond its edges, but a side not beyond its upper one" {
    const Mat = zm.Mat;
    const Vec = zm.Vec;
    const Vec2 = zm.Vec2;
    const Vec3 = zm.Vec3;
    const length = zm.length;
    const lookAtRh = zm.lookAtRh;
    const mulMat = zm.mulMat;
    const mulMatPoint = zm.mulMatPoint;
    const perspectiveFovRh = zm.perspectiveFovRh;
    const splat2 = zm.splat2;
    const splat3 = zm.splat3;
    const tanRad = zm.tanRad;
    const vec = zm.vec;
    const vec3 = zm.vec3;
    const vec4 = zm.vec4;
    const screen: Vec2 = .{ 1280.0, 720.0 };
    const fov_y_rad: f32 = 1.0;
    const eye: Vec3 = vec3(3.0, -2.0, 1.6);
    const forward: Vec3 = vec3(0.48, 0.80, -0.36);
    const view: Mat = lookAtRh(vec(3.0, -2.0, 1.6), vec(3.48, -1.2, 1.24), vec(0.0, 0.0, 1.0));
    const view_proj: Mat = mulMat(perspectiveFovRh(fov_y_rad, screen[0] / screen[1], 0.1, 500.0), view);
    const view_axis: Vec = vec4(forward[0], forward[1], forward[2], 2.0 * tanRad(fov_y_rad * 0.5) / screen[1]);
    const onScreen = struct {
        fn pixelOf(seen_through: Mat, size: Vec2, point: Vec3) Vec2 {
            const clip: Vec = mulMatPoint(seen_through, point);
            return .{ clip[0] / clip[3] * 0.5 * size[0], clip[1] / clip[3] * 0.5 * size[1] };
        }
    }.pixelOf;

    // Faces of 4 by 2 blocks, one of each kind. Those that look up, east or north lie one block beyond the least
    // corner.
    const Face = struct { least: Vec3, normal: Vec3, first: Vec3, second: Vec3 };
    const faces = [_]Face{
        .{ .least = vec3(9.0, 12.0, -3.0), .normal = vec3(0, 0, 1), .first = vec3(4, 0, 0), .second = vec3(0, 2, 0) },
        .{ .least = vec3(9.0, 12.0, 4.0), .normal = vec3(0, 0, -1), .first = vec3(4, 0, 0), .second = vec3(0, 2, 0) },
        .{ .least = vec3(-3.0, 12.0, 0.0), .normal = vec3(1, 0, 0), .first = vec3(0, 4, 0), .second = vec3(0, 0, 2) },
        .{ .least = vec3(16.0, 12.0, -2.0), .normal = vec3(-1, 0, 0), .first = vec3(0, 4, 0), .second = vec3(0, 0, 2) },
        .{ .least = vec3(12.0, -6.0, -2.0), .normal = vec3(0, 1, 0), .first = vec3(4, 0, 0), .second = vec3(0, 0, 2) },
        .{ .least = vec3(9.0, 20.0, -2.0), .normal = vec3(0, -1, 0), .first = vec3(4, 0, 0), .second = vec3(0, 0, 2) },
    };
    for (faces) |face| {
        const raised: Vec3 = @max(face.normal, splat3(0.0));
        // Around the face: each corner's neighbors along its two edges are the one before it and the one after it.
        const offsets = [4]Vec3{
            raised,
            raised + face.first,
            raised + face.first + face.second,
            raised + face.second,
        };
        var exact: [4]Vec2 = undefined;
        var drawn: [4]Vec2 = undefined;
        var middle: Vec2 = .{ 0.0, 0.0 };
        for (offsets, 0..) |offset, index| {
            const corner: Vec3 = face.least + offset;
            const moved: Vec3 = closed_seams.cornerBeyondEdges(corner, offset, face.normal, eye, view_axis);
            exact[index] = onScreen(view_proj, screen, corner);
            drawn[index] = onScreen(view_proj, screen, moved);
            middle += exact[index] / splat2(4.0);

            // The faces of the water stay as they are: where two of them covered a pixel, it would be blended twice.
            const still: Vec = vec4(forward[0], forward[1], forward[2], 0.0);
            try expectEqual(corner, closed_seams.cornerBeyondEdges(corner, offset, face.normal, eye, still));
        }
        for (0..4) |index| {
            const next: usize = (index + 1) % 4;
            const edge: Vec2 = exact[next] - exact[index];
            const across: Vec2 = Vec2{ -edge[1], edge[0] } / splat2(length(edge));
            const inward: f32 = dot(across, middle - exact[index]);
            const outward: Vec2 = if (inward > 0.0) -across else across;
            const is_upper_edge_of_side: bool = face.normal[2] == 0.0 and index == 2;
            const expected_px: f32 = if (is_upper_edge_of_side) 0.0 else closed_seams.overlap_px;
            for ([_]usize{ index, next }) |end| {
                const beyond_px: f32 = dot(outward, drawn[end] - exact[index]);
                try expectApproxEqAbs(expected_px, beyond_px, 0.05 * closed_seams.overlap_px);
            }
        }
    }

    // Flat ground far ahead, seen from a hand's height: a pixel spans kilometres there, the reach stays small.
    const far_corner: Vec3 = vec3(483.0, 798.0, 1.5);
    const reached: Vec3 = closed_seams.cornerBeyondEdges(far_corner, vec3(1, 1, 1), vec3(0, 0, 1), eye, view_axis);
    try expect(length(reached - far_corner) < 0.08 * length(far_corner - eye));
}

test "findNextMissingChunk never asks for a chunk that is already in flight" {
    const gpa: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(gpa);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(gpa, &blocks);
    defer items_reg.deinit();

    var world: world_sim.ServerWorld = .init(gpa, 1234, &blocks, &items_reg);
    defer world.deinit();

    // The player's own chunk column comes first, lowest chunk first.
    const rings: [5]LodRingSpec = buildLodRingSpecs(8.0);
    const player_block: [3]i32 = .{ 5, 5, 20 };
    const below_player: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = -32, .voxel_size = 1 };
    const around_player: voxel.ChunkPosition = .{ .world_x = 0, .world_y = 0, .world_z = 0, .voxel_size = 1 };
    const first: voxel.ChunkPosition = findNextMissingChunk(&world, &rings, player_block, &.{}).?;
    try expect(first.eqlPos(below_player));
    const second: voxel.ChunkPosition = findNextMissingChunk(&world, &rings, player_block, &.{below_player}).?;
    try expect(second.eqlPos(around_player));
}
