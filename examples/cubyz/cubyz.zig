//! Cubyz Pure-Zig Voxel Sandbox -- Root App, Headless Server & Benchmarks (examples/cubyz/cubyz.zig)
//!
//! This single entry point wears two hats controlled by `cubyz_opts.enable_client`:
//!   - `cubyz` (native Vulkan + WebGPU/WASM): compiles `ClientApp`, wiring together the 3D HDR
//!     renderer (`renderer.zig`), game menus & HUD (`game_ui.zig`), `zimrphysics` player & rigid-body
//!     sandbox (`physics.zig`), animated creatures and particles (`entities_fx.zig`), procedural
//!     audio (`VoxelAudio`), off-thread `zimr.jobs` chunk workers (`kernels.zig`), OPFS/archive saves,
//!     and live encrypted WebSocket cross-play (`RemoteServerLink`);
//!   - `cubyz-server` (dedicated headless binary): skips `ClientApp` completely so the server builds
//!     with zero C dependencies (`link_libc = false`, `link_libcpp = false`), zero GPU/UI imports,
//!     and supports `--smoke`, `--bench`, and `--listen --port <u16> [--lan]`.
//!
//! Architectural invariant: ZERO mutable module globals anywhere in `examples/cubyz/`.
//! Every subsystem is owned explicitly by a struct (`AssetStore`, `ServerSession`, `ClientApp.AppState`)
//! passed down by pointer, so multiple worlds or test harnesses coexist cleanly with full leak checks.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const bufPrint = std.fmt.bufPrint;
const startsWith = std.mem.startsWith;
const cubyz_opts = @import("cubyz_opts");
const zm = @import("zm");
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const Quat = zm.Quat;
const clamp = zm.clamp;
const floori = zm.floori;
const roundi = zm.roundi;
const dot = zm.dot;
const normalize = zm.normalize;
const net_core = if (cubyz_opts.enable_client) @import("zimr").net else @import("net_core");

pub const voxel = @import("voxel.zig");
pub const items = @import("items.zig");
pub const terrain = @import("terrain.zig");
pub const world_sim = @import("world_sim.zig");
pub const net_protocol = @import("net_protocol.zig");
pub const meshing = @import("meshing.zig");
pub const physics = @import("physics.zig");
pub const thing_kinds = @import("thing_kinds.zig");
pub const things = @import("things.zig");
pub const building = @import("building.zig");
pub const rabbits = @import("rabbits.zig");
pub const bag = @import("bag.zig");
pub const buttons = @import("buttons.zig");
pub const camera = @import("camera.zig");
pub const hiker = @import("hiker.zig");
pub const hiker_outline = @import("hiker_outline.zig");
pub const weather_fx = @import("weather_fx.zig");
pub const flora_overlay = @import("flora_overlay.zig");
pub const entities_fx = @import("entities_fx.zig");
pub const backcountry = @import("backcountry.zig");
pub const chat_log = @import("chat_log.zig");
pub const touch_controls = @import("touch_controls.zig");
pub const wilderness_audio = @import("wilderness_audio.zig");
pub const cubyz_compute = @import("cubyz_compute.zig");
pub const fire_occupancy = @import("fire_occupancy.zig");
pub const frame_costs = @import("frame_costs.zig");
pub const quality_scaler = @import("quality_scaler.zig");
pub const flora = @import("flora.zig");
pub const streaming = @import("streaming.zig");
pub const column_kernel = @import("column_kernel.zig");
pub const land = @import("land.zig");
pub const trailhead = @import("trailhead.zig");
pub const saved_player = @import("saved_player.zig");
pub const save_queue = @import("save_queue.zig");
pub const world_list = @import("world_list.zig");
pub const player_names = @import("player_names.zig");
pub const eye_adaptation = @import("eye_adaptation.zig");
pub const felling = @import("felling.zig");
pub const hands = @import("hands.zig");
pub const needs = @import("needs.zig");
pub const stream_chute = @import("stream_chute.zig");
pub const stream_fluid = @import("stream_fluid.zig");
pub const water_surface = @import("water_surface.zig");
pub const texture_levels = @import("texture_levels.zig");
pub const quests = @import("quests.zig");
pub const cutscenes = @import("cutscenes.zig");
pub const mpeg1 = @import("mpeg1.zig");
const block_size = @import("shaders/block_size.zig");
const closed_seams = @import("shaders/closed_seams.zig");
const bounced_light_land = @import("bounced_light_land.zig");
const bounced_light_sources = @import("bounced_light_sources.zig");
const land_draws = @import("land_draws.zig");
const shadow_casters = @import("shadow_casters.zig");
const shadow_map = @import("shaders/shadow_map.zig");
const thing_shadow = @import("shaders/thing_shadow.zig");
const crisp_texels = @import("shaders/crisp_texels.zig");
const distance_fog = @import("shaders/distance_fog.zig");
pub const film_look = @import("shaders/film_look.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const File = Io.File;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const trim = std.mem.trim;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const fromInt = std.enums.fromInt;
const tanRad = zm.tanRad;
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
    /// Whether other machines may join too. Windows stops a new program that lets them, and asks its user.
    listen_for_others: bool = false,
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

    // Step 1d: Clear a place and lay oak planks there via encrypted block_update packets, and consume the server's
    // echoes.
    const marker_pos: [3]i32 = .{ 6, 7, 24 };
    const marker_box: voxel.BlockBox = .{ .low = marker_pos, .high = marker_pos };
    const marker_block: voxel.Block = .{ .typ = session.assets.blocks.built_ins.oak_planks, .data = 0 };
    const edits = [_]world_sim.Edit{
        .{ .kind = .take, .box = marker_box, .block = client_grid.getBlock(voxel.LocalBlockPos.init(6, 7, 24)) },
        .{ .kind = .put, .box = marker_box, .block = marker_block },
    };
    for (edits) |edit| {
        const edit_frame: []u8 = try client_conn.buildBlockUpdateFrame(allocator, edit);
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
/// `--spawn-radius`, `--smoke`, `--bench`, `--listen`, `--port`, `--lan`). Called by `runServerCli`.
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
        if (eql(u8, arg, "--lan")) {
            settings.listen_for_others = true;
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
/// palette optimization + DEFLATE compression, sun and torch light + AO face meshing, the 13-body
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
    const land_block: [3]i32 = trailhead.findStart(&terrain_gen).feet;
    const land_chunk: voxel.ChunkPosition = .fromWorldPos(land_block, .lod_1);

    const gen_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    for (&chunks, 0..) |*chunk, which| {
        const steps: [3]i32 = .{ _i32(which % 8) - 4, _i32((which / 8) % 4) - 2, _i32(which / 32) - 1 };
        chunk.* = try voxel.Chunk.init(allocator, land_chunk.beside(steps));
        initialized_count += 1;
        _ = try terrain.generateChunk(&terrain_gen, allocator, chunk);
    }
    const gen_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - gen_start_ts.nanoseconds, 0) / 1000);

    // 2. Palette optimization + pure-Zig DEFLATE chunk serialization across all 64 chunks.
    var blobs: [chunk_count][]u8 = @splat(&.{});
    defer {
        for (blobs) |blob| {
            allocator.free(blob);
        }
    }
    var total_deflate_bytes: usize = 0;
    const total_raw_bytes: usize = chunk_count * voxel.chunk_volume * @sizeOf(voxel.Block);
    const comp_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    for (&chunks, &blobs) |*chunk, *blob| {
        try chunk.voxels.optimizePalette(allocator);
        blob.* = try chunk.voxels.serializeCompressed(allocator);
        total_deflate_bytes += blob.len;
    }
    const comp_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - comp_start_ts.nanoseconds, 0) / 1000);

    // 3. Sun and torch light + 4-corner smooth AO face meshing across all 64 chunks, each among its neighbors.
    var session: ServerSession = try .init(allocator, null, .{
        .world_name = "bench_world",
        .world_seed = 0x5A17_C0B12,
        .save_dir = null,
        .spawn_radius_chunks = 1,
    });
    defer session.deinit();
    for (&chunks, &blobs) |*chunk, blob| {
        _ = try session.world.insertCompressedChunk(chunk.pos, blob, true);
    }
    var mesh_storage: meshing.MeshStorage = try .init(allocator);
    defer mesh_storage.deinit();
    const mesh_start_ts: Io.Timestamp = Io.Clock.now(.awake, io);
    _ = try mesh_storage.syncMissingChunks(&session.world);
    const mesh_us: u64 = @intCast(@max(Io.Clock.now(.awake, io).nanoseconds - mesh_start_ts.nanoseconds, 0) / 1000);
    var total_opaque_faces: usize = 0;
    var total_transparent_faces: usize = 0;
    var mesh_iter: meshing.MeshStorage.EntryMap.ValueIterator = mesh_storage.entries.valueIterator();
    while (mesh_iter.next()) |mesh| {
        total_opaque_faces += mesh.*.opaque_faces.items.len;
        total_transparent_faces += mesh.*.transparent_faces.items.len;
    }

    // 4. `zimrphysics` 60 Hz spawn sandbox (CharacterVirtual + 13 rigid bodies: boat, minecart, arch, ragdoll), on the
    //    chunks from 10 m behind the player to 20 m ahead.
    for (0..36) |which| {
        const steps: [3]i32 = .{ _i32(which % 3) - 1, _i32((which / 3) % 4) - 1, _i32(which / 12) - 1 };
        _ = try session.world.getOrGenerateChunk(&session.vfs, land_chunk.beside(steps));
    }
    const land_m: [3]f64 = voxel.floorOf(land_block);
    const spawn_z: f64 = land_m[2] + 2.0;
    const spawn_m: [3]f64 = .{ land_m[0], land_m[1], spawn_z };
    var sandbox_phys: physics.VoxelPhysicsWorld = try .init(allocator, &session.world, spawn_m);
    defer sandbox_phys.deinit();
    sandbox_phys.bindQueryPointers(&session.world);
    try sandbox_phys.populateSpawnSandbox(&session.world, &session.assets.items_reg, spawn_m);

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
        land_m[0] - 8.0,
        land_m[1] - 8.0,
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
                const body_world_x: f64 = land_m[0] + _f64(grid_x) * 1.15;
                const body_world_y: f64 = land_m[1] + _f64(grid_y) * 1.15;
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
        "cubyz-bench (ReleaseSafe, 0 C deps, 0 globals, on the block ({d}, {d}, {d})):\n" ++
            "  terrain_gen_64_chunks: {d} us total ({d} us/chunk)\n" ++
            "  palette_deflate_64:    {d} us total ({d} us/chunk, {d} B -> {d} B, {d}.{d}x ratio)\n" ++
            "  light_and_mesh_64:     {d} us total ({d} us/chunk, {d} opaque + {d} trans faces)\n" ++
            "  physics_sandbox_13b:   {d} us / {d} steps ({d} us/step, peak {d} contacts, {d} settled/asleep)\n" ++
            "  physics_stack_100b:    {d} us / {d} steps ({d} us/step, peak {d} contacts, 60 Hz budget = 16667 us)\n" ++
            "  net_mldsa44_smoke:     {d} us ({d} encrypted bytes, stream_ok={} reload_ok={})\n",
        .{
            land_block[0],
            land_block[1],
            land_block[2],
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

/// Run the live dedicated WebSocket server loop (`cubyz-server --listen --port <u16>`), for games on this machine, or
/// with `--lan` for all in its network.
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

    const port: u16 = settings.listen_port;
    const is_for_others: bool = settings.listen_for_others;
    const bind_addr: Io.net.IpAddress = .{ .ip4 = if (is_for_others) .unspecified(port) else .loopback(port) };
    const host_text: []const u8 = if (is_for_others) "0.0.0.0" else "127.0.0.1";
    var ws_server: net_core.WebSocketServer = try .listen(io, bind_addr);
    defer ws_server.deinit(io);

    try out.print(
        "cubyz-server listening on ws://{s}:{d} world='{s}' seed={d} (X25519+ChaCha20-Poly1305+MLDSA44)\n",
        .{ host_text, ws_server.localPort(), settings.world_name, settings.world_seed },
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
                "[--smoke | --bench | --listen --port <u16> [--lan]]\n",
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

// ============================================================================
// Graphical Client App (compiled into `cubyz`, omitted from `cubyz-server`)
// ============================================================================

/// Full GUI client runtime compiled only when `cubyz_opts.enable_client` is true (`cubyz` web,
/// desktop, and headless GPU targets). Keeping it behind a comptime branch lets the standalone
/// `cubyz-server` executable compile with `link_libc = false` and zero GPU, audio, or UI code.
const ClientApp = if (cubyz_opts.enable_client) struct {
    const z = @import("zimr");
    const assets = @import("assets");
    const game_ui = @import("game_ui.zig");
    const renderer = @import("renderer.zig");
    const kernels = @import("kernels.zig");
    const mm = z.motion_matching;
    const mc = z.matched_character;
    const menu_bg_io = @import("cubyz_menu_bg_io");
    const trivial_vs_io = @import("cubyz_trivial_vs_io");
    const menu_bg_wgsl = @embedFile("menu_background_fs.wgsl");
    const trivial_vs_wgsl = @embedFile("trivial_vs.wgsl");
    const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

    const Vec2 = zm.Vec2;
    const Vec3 = zm.Vec3;
    const _u32 = zm._u32;
    const floori = zm.floori;
    const length = zm.length;
    const splat2 = zm.splat2;
    const splat3 = zm.splat3;
    const sqrt = zm.sqrt;
    const vec = zm.vec;

    /// Cap on concurrent background chunk-gen + meshing jobs so Web Workers stay responsive.
    const max_inflight_chunk_jobs: usize = 8;

    /// No frame puts more columns of land into the world, so that none takes long.
    const most_columns_settled_per_frame: usize = 2;

    /// A file with more bytes is no save.
    const largest_save: usize = 16 * 1024 * 1024;
    /// Where a desktop keeps the list of its saves.
    const save_list_key: []const u8 = "worlds";
    /// Where a device keeps the name of the world that was saved last.
    const last_world_key: []const u8 = "last_world";
    /// Where a device keeps what the player is called.
    const player_name_key: []const u8 = "player_name";
    /// After so many seconds of play the game saves the open world by itself. The first time comes soon, so that a
    /// device that keeps nothing is found out while there is little to lose.
    const first_keep_after_s: f32 = 15.0;
    const keep_every_s: f32 = 60.0;

    /// Who wants the open world packed: the player, to have it kept here or to have the file, or nobody but the game.
    const SaveReason = enum { to_keep, as_a_file, by_itself };

    /// A world of the list that waits for the browser to find what was saved of it.
    const WorldOpening = struct {
        world_index: usize,
        /// The search for the save. It begins once the browser has put away what was saved last.
        search: ?z.web.storage.Handle = null,
        /// Whether friends may join the world as soon as it is open.
        is_hosted: bool = false,
    };

    /// One in-flight `zimr.jobs` worker slot owned by `AppState.chunk_jobs` and driven by
    /// `streamLand` to generate and mesh a column of land off the main thread.
    const ChunkJobSlot = struct {
        active: bool = false,
        wish: streaming.Wish = .{ .column = .{ .world_x = 0, .world_y = 0, .world_z = 0 } },
        job: z.jobs.Job = .{},
    };

    /// Number of LAFAN1 starter locomotion clips bundled for the local hiker's `MatchedCharacter`.
    const starter_take_count: usize = 4;

    fn starterTakeBytes(index: usize) []const u8 {
        return switch (index) {
            0 => assets.starter_walk_from_3s.bytes(),
            1 => assets.starter_walk_from_45s.bytes(),
            2 => assets.starter_run_from_15s.bytes(),
            else => assets.starter_run_from_120s.bytes(),
        };
    }

    fn starterTakeName(index: usize) []const u8 {
        return switch (index) {
            0 => "walk_from_3s",
            1 => "walk_from_45s",
            2 => "run_from_15s",
            else => "run_from_120s",
        };
    }

    /// Background loader that decodes the 4 LAFAN1 starter takes one by one in `kernels.readDropJob`
    /// AFTER the first rendered 3D frame so startup wait for the land never increases.
    const MotionLoader = struct {
        phase: Phase = .waiting,
        next_index: usize = 0,
        loaded_count: usize = 0,
        job_active: bool = false,
        job: z.jobs.Job = .{},
        readings: [starter_take_count]mc.Motions.ReadingTake = undefined,
        peak_reading_bytes: usize = 0,

        const Phase = enum(u8) { waiting, loading, ready, failed };

        fn deinit(self: *MotionLoader, allocator: Allocator) void {
            if (self.job_active) {
                self.job.deinit();
                self.job_active = false;
            }
            for (self.readings[0..self.loaded_count]) |*entry| {
                entry.reading.deinit(allocator);
            }
            self.loaded_count = 0;
        }

        fn step(
            self: *MotionLoader,
            allocator: Allocator,
            worker_result_buf: []u8,
            local_hiker: *hiker.Hiker,
        ) void {
            if (self.phase == .ready or self.phase == .failed) {
                return;
            }
            if (self.phase == .waiting) {
                self.phase = .loading;
            }
            if (self.job_active) {
                const bytes_opt: ?[]const u8 = self.job.pollInto(worker_result_buf) catch |err| {
                    std.log.warn("cubyz motion take job failed: {s}", .{@errorName(err)});
                    self.deinit(allocator);
                    self.phase = .failed;
                    return;
                };
                const encoded: []const u8 = bytes_opt orelse return;
                self.job.deinit();
                self.job_active = false;
                self.peak_reading_bytes = @max(self.peak_reading_bytes, encoded.len);
                const decoded: mm.DropReading = mm.readDropReading(allocator, encoded) catch |err| {
                    std.log.warn("cubyz motion take decode failed: {s}", .{@errorName(err)});
                    self.deinit(allocator);
                    self.phase = .failed;
                    return;
                };
                const idx: usize = self.loaded_count;
                self.readings[idx] = .{
                    .take = .{ .name = starterTakeName(idx), .use = .travel },
                    .reading = decoded,
                };
                self.loaded_count += 1;
                if (self.loaded_count == starter_take_count) {
                    const count: usize = self.loaded_count;
                    self.loaded_count = 0;
                    const built: mc.Motions = mc.Motions.initFromReadings(
                        allocator,
                        self.readings[0..count],
                        null,
                    ) catch |err| {
                        std.log.warn("cubyz motion motions init failed: {s}", .{@errorName(err)});
                        self.phase = .failed;
                        return;
                    };
                    local_hiker.installMotions(built) catch |err| {
                        std.log.warn("cubyz motion install failed: {s}", .{@errorName(err)});
                        self.phase = .failed;
                        return;
                    };
                    self.phase = .ready;
                    return;
                }
            }
            if (!self.job_active and self.next_index < starter_take_count) {
                const header: kernels.DropHeader = .{};
                self.job = kernels.registry.submit(
                    allocator,
                    kernels.readDropJob,
                    header,
                    starterTakeBytes(self.next_index),
                ) catch |err| {
                    std.log.warn("cubyz motion take submit failed: {s}", .{@errorName(err)});
                    self.deinit(allocator);
                    self.phase = .failed;
                    return;
                };
                self.job_active = true;
                self.next_index += 1;
            }
        }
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
        /// Stable `1..2047` hiker index assigned from this guest's `first_number` for `ThingStore` ownership.
        hiker_index: u16 = 0,
        /// The number of the last action that this guest told of.
        actions_heard: u32 = 0,
        /// Last `actions_heard` value acknowledged to this guest by `tellGuestsOfCamp`.
        last_told_heard: u32 = 0,
        last_pose_seq: u32 = 0,
        has_pose_seq: bool = false,
        last_thing_pose_seq: u32 = 0,
        has_thing_pose_seq: bool = false,
        pose: net_protocol.P2pGuestPose = .{},
        /// The changed chunks that this guest has yet to be told of.
        chunks_to_send: ArrayList(voxel.ChunkPosition) = .empty,

        fn clear(self: *P2pGuestSlot, allocator: Allocator) void {
            self.chunks_to_send.deinit(allocator);
            self.* = .{};
        }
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
        join_wait: net_protocol.JoinWait = .{},
        next_frag_msg_id: u16 = 1,
        pose_accum_sec: f32 = 0.0,
        bc_sync_accum_sec: f32 = 0.0,
        camp_heartbeat_accum_sec: f32 = 0.0,
        camp_dirty: bool = false,
        pending_action_age_sec: f32 = 0.0,
        last_camp_heard: u32 = 0,
        my_hiker_index: u16 = 0,
        guest_first_number: u32 = 1,
        out_pose_seq: u32 = 1,
        out_snap_seq: u32 = 1,
        last_host_snap_seq: u32 = 0,
        has_host_snap_seq: bool = false,
        out_thing_pose_seq: u32 = 1,
        last_host_thing_pose_seq: u32 = 0,
        has_host_thing_pose_seq: bool = false,
        things_sent_changed_rev: u64 = 0,
        things_sent_moved_rev: u64 = 0,
        things_sent_removed_rev: u64 = 0,
        next_drop_net_id: u32 = 1,
        last_weather_kind: u8 = 0,
        code_buf: [48]u8 = @splat(0),
        code_len: usize = 0,
        status_buf: [96]u8 = @splat(0),
        status_len: usize = 0,
        last_snapshot_hiker_count: usize = 1,
        /// How many actions this guest has told the host of.
        actions_sent: u32 = 0,
        /// How many guests this host has let in, those who have left again too.
        guests_let_in: u32 = 0,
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

        fn numberDropsFrom(self: *P2pCoopLink, first_id: u32) void {
            self.next_drop_net_id = if (first_id == 0) 1 else first_id;
        }

        fn allocDropNetId(self: *P2pCoopLink) u32 {
            const id: u32 = self.next_drop_net_id;
            self.next_drop_net_id +%= 1;
            if (self.next_drop_net_id == 0) {
                self.next_drop_net_id = 1;
            }
            return id;
        }

        /// How many play in this world together. A guest counts once the host has let them in: before that it may be
        /// somebody who never answers, such as a line that has broken and that the server still counts.
        fn playerCount(self: *const P2pCoopLink) usize {
            if (self.role == .none) {
                return 1;
            }
            if (self.role == .host) {
                var n: usize = 1;
                for (self.guests) |g| {
                    if (g.active and g.welcomed) {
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

        fn removeGuest(self: *P2pCoopLink, allocator: Allocator, peer_id: u32) void {
            for (&self.guests) |*g| {
                if (g.active and g.peer_id == peer_id) {
                    g.clear(allocator);
                }
            }
            self.reassembler.resetPeer(peer_id);
        }

        fn sendCh1Peer(self: *P2pCoopLink, peer_id: u32, payload: []const u8) bool {
            const sess: *z.net.Session = self.session orelse return false;
            if (peer_id == 0 or !sess.isReady()) {
                return false;
            }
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
                return false;
            };
            return true;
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

        /// Passes on to all other guests what one of them told.
        fn relayCh1(self: *P2pCoopLink, payload: []const u8, sender_peer_id: u32) void {
            for (self.guests) |guest| {
                if (guest.active and guest.welcomed and guest.peer_id != sender_peer_id) {
                    _ = self.sendCh1Peer(guest.peer_id, payload);
                }
            }
        }

        /// The first number that the next guest gives to its things: above all of the host's, and with a million for
        /// each guest.
        fn letGuestIn(self: *P2pCoopLink) u32 {
            self.guests_let_in += 1;
            return (1 << 31) + (self.guests_let_in % 2048) * (1 << 20);
        }

        fn stop(self: *P2pCoopLink, allocator: Allocator) void {
            if (self.session) |sess| {
                sess.disconnect();
                allocator.destroy(sess);
                self.session = null;
            }
            for (&self.guests) |*g| {
                g.clear(allocator);
            }
            self.role = .none;
            self.authoritative_host_id = 0;
            self.welcome_received = false;
            self.join_wait = .{};
            self.pose_accum_sec = 0.0;
            self.bc_sync_accum_sec = 0.0;
            self.camp_heartbeat_accum_sec = 0.0;
            self.camp_dirty = false;
            self.pending_action_age_sec = 0.0;
            self.last_camp_heard = 0;
            self.my_hiker_index = 0;
            self.guest_first_number = 1;
            self.has_host_snap_seq = false;
            self.has_host_thing_pose_seq = false;
            self.things_sent_changed_rev = 0;
            self.things_sent_moved_rev = 0;
            self.things_sent_removed_rev = 0;
            self.next_drop_net_id = 1;
            self.actions_sent = 0;
            self.guests_let_in = 0;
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
        /// Unified 3C input seam (WASD + Shift + C stance + touch), close centered 3P camera, and local hiker.
        input_assembler: buttons.InputAssembler = .{},
        local_hiker: hiker.Hiker,
        third_person_cam: camera.CloseThirdPersonCamera = .init(0.0, 0.0, .{}),
        camera_frame: ?camera.CameraFrame = null,
        use_third_person: bool = true,
        frames_in_world: u32 = 0,
        motion_loader: MotionLoader = .{},
        /// Unified physical thing registry (`things.bin`), physical carry handle, and active cube weld cell.
        things_store: things.ThingStore,
        /// Procedural rabbits, fuzzy looping runs, and in-place ground-pile snares (`rabbits.bin`).
        rabbit_world: rabbits.RabbitWorld,
        targeted_snare_id: ?things.ThingId = null,
        targeted_snare_pile: ?rabbits.MakeSnarePile = null,
        targeted_trace: ?rabbits.TraceKind = null,
        can_strip_bark_trunk: bool = false,
        hold: building.Hold = .{},
        throw_gesture: building.ThrowGesture = .{},
        throw_from_q: bool = false,
        skip_rmb_release_once: bool = false,
        cube_placement: ?building.PlacementTarget = null,
        /// What the player's hands are at, and what a blade in them was put to with the press of the button.
        hands: hands.Hands = .{},
        blade_put_to: hands.Stuff = .growth,
        /// What was dug last: a hand with a tool in it sets that down again.
        dug_last: items.ItemId = 0,
        /// How much of the sky the eye is used to: the shade of the woods becomes brighter after a moment.
        eye: eye_adaptation.EyeAdaptation = .{},
        falls: felling.Falls,
        /// Whether the crosshair's prompt offered something to pick up, last frame: the thumbs' TAKE shows then.
        has_take_prompt: bool = false,
        chunk_jobs: [max_inflight_chunk_jobs]ChunkJobSlot = @splat(.{}),
        /// Why no land came in the last frame.
        land_failure: ?anyerror = null,
        worker_result_buf: []u8 = &.{},
        worker_jobs_completed: u64 = 0,
        /// The worlds on their way into the browser's storage, and what the browser is doing for them right now.
        saves: save_queue.SaveQueue,
        save_request: ?z.web.storage.Handle = null,
        /// This device keeps no worlds, and the player has been told. A run without a window keeps none by itself.
        keeps_nothing: bool = z.host.kind == .headless,
        /// The open world has not gone on since it was last saved.
        is_kept: bool = true,
        /// In how many seconds of play the game saves it by itself.
        keep_in_s: f32 = 0.0,
        opfs_list_handle: z.web.storage.Handle = 0,
        opening: ?WorldOpening = null,
        /// True once startup auto-quickstart has launched the latest local world.
        did_auto_launch: bool = false,
        last_archive_bytes: ?[]u8 = null,
        /// Whether the menu offers that as a file: until the menu is left and the world goes on.
        is_archive_current: bool = false,
        remote: RemoteServerLink = RemoteServerLink.initOffline(),
        p2p: P2pCoopLink,
        ws_recv_buf: []u8 = &.{},
        sim_accum_sec: f32 = 0.0,
        phys_accum_sec: f32 = 0.0,
        land: land.Land,
        regions_saved_total: usize = 0,
        last_net_handshake_ok: bool = false,
        last_net_encrypted_bytes: u64 = 0,
        smoothed_fps: f32 = 60.0,
        smoothed_frame_ms: f32 = 16.67,
        /// How long `updateFrame` works, of that time.
        smoothed_cpu_ms: f32 = 0.0,
        /// How long the GPU works, or 0 where nobody says.
        smoothed_gpu_ms: f32 = 0.0,
        /// When this frame began, and what the last one took.
        frame_began_ms: f64 = 0.0,
        last_frame: frame_costs.Frame = .{},
        costs: frame_costs.FrameCosts = .{},
        quality: quality_scaler.QualityScaler = .{},
        frame_counter: u32 = 0,
        e_interact_consumed: bool = false,
        /// Scripted first-hour tutorial, capability gating, expedition anchor, and rare cutscene/video director.
        quests: quests.QuestState = .{},
        director: cutscenes.EventDirector = .{},
        quest_step_accum_s: f32 = 0.0,
        last_crafted_count: u32 = 0,
        last_cook_completions: u32 = 0,
        quest_rim_whisper_s: f32 = 0.0,
    };

    fn complain(app_state: *AppState, words: []const u8) void {
        var room: [128]u8 = undefined;
        const message: []const u8 = bufPrint(&room, "#ff8474{s}##", .{words}) catch words;
        app_state.ui_state.pushToast(message, .{ .r = 228, .g = 76, .b = 72, .a = 255 });
    }

    /// Puts the player, as they are now, among the files of the save.
    fn writePlayer(app_state: *AppState, active: *ServerSession) !void {
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        if (active.world.players.items.len == 0) {
            return;
        }
        const player: *const world_sim.PlayerRecord = &active.world.players.items[0];
        const pack: *const items.Inventory = active.world.inventories.get(player.inventory_id) orelse return;
        const file: []u8 = try saved_player.encode(app_state.allocator, .{
            .gamemode = player.gamemode,
            .position = phys_world.worldPositionF64(),
            .look_yaw = phys_world.yaw_rad,
            .look_pitch = phys_world.pitch_rad,
            .is_flying = phys_world.flying,
            .slot_in_hand = @intCast(app_state.ui_state.selected_hotbar_slot),
        }, pack, &active.assets.items_reg, &active.world.block_entities);
        defer app_state.allocator.free(file);
        try active.vfs.writeFile(saved_player.file_name, file);
    }

    /// Tells the player whether this device has kept the world. Of what the game does by itself it says only, and once,
    /// that nothing is kept here.
    fn tellWhetherSaved(app_state: *AppState, is_kept: bool, is_quiet: bool) void {
        if (!is_kept) {
            if (!is_quiet or !app_state.keeps_nothing) {
                complain(app_state, "The world could not be saved here. Export it as a file.");
            }
        } else if (!is_quiet) {
            const where: []const u8 = if (comptime z.host.kind == .web) "in this browser" else "on this computer";
            var room: [64]u8 = undefined;
            const message: []const u8 = bufPrint(&room, "#78e09aSaved {s}.##", .{where}) catch "Saved.";
            app_state.ui_state.pushToast(message, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
        }
        app_state.keeps_nothing = !is_kept;
    }

    /// Writes down which world was saved last, for "Continue" when the game starts again.
    fn noteLastWorld(app_state: *AppState, row: usize) void {
        const world: *const world_list.WorldSummary = app_state.ui_state.worlds.at(row) orelse return;
        z.saveValue(last_world_key, world.nameSlice());
    }

    /// Lets "Continue" offer the world that was saved last.
    fn selectLastWorld(app_state: *AppState) void {
        var room: [world_list.longest_name]u8 = undefined;
        const name: []const u8 = z.loadValue(last_world_key, &room) orelse return;
        const ui_state: *game_ui.UiState = &app_state.ui_state;
        ui_state.selected_world_index = ui_state.worlds.find(name) orelse ui_state.selected_world_index;
    }

    /// Tells the player that somebody else has saved a world under the name of this one, which goes on under another.
    fn tellOfNewName(app_state: *AppState, row: usize) void {
        const world: *const world_list.WorldSummary = app_state.ui_state.worlds.at(row) orelse return;
        var room: [128]u8 = undefined;
        const message: []const u8 = bufPrint(&room, "#ffd264Here it is now called {s}.##", .{world.nameSlice()}) catch
            "Here it has a new name.";
        const reason: []const u8 = "#ffd264This world was saved in another window too.##";
        app_state.ui_state.pushToast(reason, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
        app_state.ui_state.pushToast(message, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
    }

    /// Writes down which worlds have a save here, for a desktop cannot list what it keeps.
    fn keepSaveList(app_state: *AppState) void {
        var room: [world_list.longest_listing]u8 = undefined;
        z.saveValue(save_list_key, app_state.ui_state.worlds.savedPaths(&room));
    }

    /// Keeps the save of world `row` of the list among the files of this program.
    fn keepOnDesktop(
        app_state: *AppState,
        row: usize,
        archive: []const u8,
        is_quiet: bool,
    ) void {
        const worlds: *world_list.WorldList = &app_state.ui_state.worlds;
        const world: *world_list.WorldSummary = worlds.at(row) orelse return;
        const room: []u8 = app_state.allocator.alloc(u8, largest_save) catch {
            tellWhetherSaved(app_state, false, is_quiet);
            return;
        };
        defer app_state.allocator.free(room);
        var path_room: [world_list.longest_path]u8 = undefined;
        var path: []const u8 = world_list.savePath(world.nameSlice(), &path_room);
        while (z.loadValue(path, room)) |found| {
            if (world.knowsSave(found)) {
                break;
            }
            worlds.makeWay(row);
            tellOfNewName(app_state, row);
            path = world_list.savePath(world.nameSlice(), &path_room);
        }
        z.saveValue(path, archive);
        // Nobody says whether that went well, so it is read again.
        const is_kept: bool = eql(u8, z.loadValue(path, room) orelse "", archive);
        if (is_kept) {
            world.noteSave(archive);
            keepSaveList(app_state);
            noteLastWorld(app_state, row);
        }
        tellWhetherSaved(app_state, is_kept, is_quiet);
    }

    /// Goes on with the saves that are on their way into the browser's storage. Called once a frame.
    fn stepSaves(app_state: *AppState) void {
        const request: z.web.storage.Handle = app_state.save_request orelse {
            var path_room: [world_list.longest_path]u8 = undefined;
            const order: save_queue.Order = app_state.saves.nextOrder(&path_room) orelse return;
            app_state.save_request = switch (order.what) {
                .read => z.web.storage.readFile(order.path),
                .write => z.web.storage.writeFile(order.path, order.save),
                .remove => z.web.storage.deleteFile(order.path),
            };
            return;
        };
        const status: z.web.storage.Status = z.web.storage.poll(request);
        if (status == .pending) {
            return;
        }
        app_state.save_request = null;
        // What was read, or no bytes.
        const answer: ?[]u8 = z.web.storage.takeAlloc(app_state.allocator, request) catch null;
        defer app_state.allocator.free(answer orelse &.{});
        const outcome: save_queue.Outcome = switch (status) {
            .ready => if (answer == null) .failed else .done,
            .not_found => .nothing_there,
            .pending, .err => .failed,
        };
        const worlds: *world_list.WorldList = &app_state.ui_state.worlds;
        const news: save_queue.News = app_state.saves.takeOutcome(worlds, outcome, answer orelse "") orelse return;
        switch (news.what) {
            .kept => {
                noteLastWorld(app_state, news.row);
                tellWhetherSaved(app_state, true, news.is_quiet);
            },
            .not_kept => tellWhetherSaved(app_state, false, news.is_quiet),
            .renamed => tellOfNewName(app_state, news.row),
        }
    }

    /// Packs the world, as it is now, into one `.cubyzsave` archive, and hands it out as a file, or keeps it on this
    /// device, where "Play" opens it again: a browser in its own storage, which takes a moment (`stepSaves`), a desktop
    /// among the files of the program. Called by `updateFrame` on `.save_world` or `.export_world`, and by
    /// `keepByItself`.
    fn saveOrExportActiveWorld(app_state: *AppState, reason: SaveReason) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const ui_state: *game_ui.UiState = &app_state.ui_state;
        if (ui_state.worlds.at(ui_state.active_world_index) == null) {
            // Somebody else's world. What is kept of it here gets a row of its own.
            var room: [world_list.longest_name]u8 = undefined;
            const free_name: []const u8 = ui_state.worlds.freeName("Friend's World", &room);
            ui_state.active_world_index = ui_state.worlds.add(.fromName(free_name, active.world.world_seed, .survival));
        }
        const listed: ?*const world_list.WorldSummary = ui_state.worlds.at(ui_state.active_world_index);
        if (listed == null and reason != .as_a_file) {
            complain(app_state, "The list of worlds is full. Delete one first.");
            return;
        }
        const world_name: []const u8 = if (listed) |world| world.nameSlice() else "Friend's World";

        if (app_state.bc.encodeBackcountryBin(app_state.allocator)) |bc_bytes| {
            defer app_state.allocator.free(bc_bytes);
            active.vfs.writeFile("backcountry.bin", bc_bytes) catch |err| {
                std.log.warn("cubyz backcountry.bin write failed: {s}", .{@errorName(err)});
            };
        } else |err| {
            std.log.warn("cubyz backcountry.bin encode failed: {s}", .{@errorName(err)});
        }
        if (things.encodeThingsBin(app_state.allocator, &app_state.things_store)) |things_bytes| {
            defer app_state.allocator.free(things_bytes);
            active.vfs.writeFile("things.bin", things_bytes) catch |err| {
                std.log.warn("cubyz things.bin write failed: {s}", .{@errorName(err)});
            };
        } else |err| {
            std.log.warn("cubyz things.bin encode failed: {s}", .{@errorName(err)});
        }
        if (rabbits.encodeRabbitsBin(app_state.allocator, &app_state.rabbit_world)) |rabbits_bytes| {
            defer app_state.allocator.free(rabbits_bytes);
            active.vfs.writeFile("rabbits.bin", rabbits_bytes) catch |err| {
                std.log.warn("cubyz rabbits.bin write failed: {s}", .{@errorName(err)});
            };
        } else |err| {
            std.log.warn("cubyz rabbits.bin encode failed: {s}", .{@errorName(err)});
        }
        if (app_state.quests.encodeQuestsBin(app_state.allocator)) |quests_bytes| {
            defer app_state.allocator.free(quests_bytes);
            active.vfs.writeFile("quests.bin", quests_bytes) catch |err| {
                std.log.warn("cubyz quests.bin write failed: {s}", .{@errorName(err)});
            };
        } else |err| {
            std.log.warn("cubyz quests.bin encode failed: {s}", .{@errorName(err)});
        }
        writePlayer(app_state, active) catch |err| {
            std.log.warn("cubyz player not saved: {s}", .{@errorName(err)});
        };

        const archive: []u8 = world_sim.exportWorldArchive(
            app_state.allocator,
            &active.world,
            &active.vfs,
            world_name,
        ) catch {
            complain(app_state, "The world could not be packed.");
            return;
        };
        if (app_state.last_archive_bytes) |old_archive| {
            app_state.allocator.free(old_archive);
        }
        app_state.last_archive_bytes = archive;
        app_state.regions_saved_total += 1;

        var path_room: [world_list.longest_path]u8 = undefined;
        const path: []const u8 = world_list.savePath(world_name, &path_room);
        const file_name: []const u8 = path[world_list.folder.len..];
        if (reason != .by_itself) {
            z.userfile.offerDownload(archive, file_name);
            app_state.is_archive_current = true;
        }
        if (reason == .as_a_file) {
            var room: [128]u8 = undefined;
            const message: []const u8 = bufPrint(&room, "#78e09a{s} is ready:## press again", .{file_name}) catch
                "Ready: press again";
            ui_state.pushToast(message, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
            return;
        }
        app_state.is_kept = true;
        app_state.keep_in_s = keep_every_s;
        const is_quiet: bool = reason == .by_itself;
        if (comptime z.host.kind == .web) {
            app_state.saves.keep(world_name, archive, is_quiet) catch tellWhetherSaved(app_state, false, is_quiet);
        } else {
            keepOnDesktop(app_state, ui_state.active_world_index orelse return, archive, is_quiet);
        }
    }

    /// Whether the game keeps the open world without being asked. Not somebody else's, as long as the player has not
    /// saved it, and not where nothing is kept.
    fn keepsByItself(app_state: *AppState) bool {
        const ui_state: *game_ui.UiState = &app_state.ui_state;
        return ui_state.worlds.at(ui_state.active_world_index) != null and !app_state.keeps_nothing;
    }

    /// Keeps the open world as it is now, if it has gone on: every minute of play, and when the player leaves it.
    fn keepByItself(app_state: *AppState) void {
        if (app_state.session != null and !app_state.is_kept and keepsByItself(app_state)) {
            app_state.keep_in_s = keep_every_s;
            saveOrExportActiveWorld(app_state, .by_itself);
        }
    }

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

    fn forgetOpening(app_state: *AppState) void {
        if (app_state.opening) |opening| {
            z.web.storage.release(opening.search orelse 0);
        }
        app_state.opening = null;
    }

    /// Release the currently loaded world, its CPU meshes, GPU chunk slots, physics world, FX, and
    /// background chunk jobs while leaving the window, UI, and audio intact. Called before loading a
    /// different world, importing a `.cubyzsave`, returning to the title screen, or quitting. The world is kept first.
    fn tearDownActiveWorld(app_state: *AppState) void {
        keepByItself(app_state);
        forgetOpening(app_state);
        app_state.director.deinit(app_state.allocator, &app_state.voxel_audio.audio);
        app_state.quests = .{};
        app_state.quest_step_accum_s = 0.0;
        app_state.quest_rim_whisper_s = 0.0;
        app_state.is_archive_current = false;
        cancelChunkJobs(app_state);
        app_state.falls.clear();
        app_state.fx.clear();
        app_state.bc.resetForWorld(0, .{ 0.0, 0.0, 0.0 });
        app_state.hold = .{};
        app_state.cube_placement = null;
        app_state.targeted_snare_id = null;
        app_state.targeted_snare_pile = null;
        app_state.targeted_trace = null;
        app_state.can_strip_bark_trunk = false;
        app_state.rabbit_world.clear(0);
        app_state.things_store.clear(if (app_state.phys_world) |*pw| pw else null);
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
        app_state.land.deinit();
        app_state.land = land.Land.init(app_state.allocator);
        app_state.target_block = null;
        app_state.target_entity = null;
        _ = app_state.input_assembler.clearForMenu();
        app_state.input_assembler.stance.setHeight(.upright);
        app_state.camera_frame = null;
        app_state.frames_in_world = 0;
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
        app_state.rabbit_world.deinit();
        app_state.things_store.deinit();
        app_state.motion_loader.deinit(allocator);
        app_state.local_hiker.deinit();
        app_state.land.deinit();
        app_state.falls.deinit();
        app_state.saves.deinit();
        z.web.storage.release(app_state.save_request orelse 0);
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
        app_state.director.deinit(allocator, &app_state.voxel_audio.audio);
        app_state.voxel_audio.deinit();
        app_state.bc.deinit();
        app_state.fx.deinit();
        app_state.world_renderer.deinit();
        app_state.menu_bg_shader.deinit();
        app_state.skin_atlas.deinit();
        app_state.ui_host.deinit();
        z.unloadFont(allocator, app_state.font);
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

    /// Brings the land around the player and lets go of what lies behind. Called every gameplay frame by
    /// `stepPlayerAndWorldInteractions`, after the player's edits and before the meshes go to the GPU.
    ///
    /// Workers (`zimr.jobs`, `kernels.zig`) build the columns, the most urgent first. `Land` (`land.zig`) says which
    /// those are, puts what comes back into the world, and chooses the meshes that are drawn.
    fn streamLand(
        app_state: *AppState,
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        phys_world: *physics.VoxelPhysicsWorld,
    ) !void {
        const keeper: *land.Land = &app_state.land;
        var settled: usize = 0;
        for (&app_state.chunk_jobs) |*slot| {
            if (!slot.active or settled == most_columns_settled_per_frame) {
                continue;
            }
            const built_or_null: ?[]const u8 = slot.job.pollInto(app_state.worker_result_buf) catch |err| {
                std.log.warn("cubyz column job failed: {s}", .{@errorName(err)});
                keeper.columns.giveUp(slot.wish);
                slot.job.deinit();
                slot.active = false;
                continue;
            };
            const built: []const u8 = built_or_null orelse continue;
            defer {
                slot.job.deinit();
                slot.active = false;
            }
            settled += 1;
            app_state.worker_jobs_completed += 1;
            if (try keeper.settle(&active.world, &active.vfs, mesh_storage, slot.wish, built)) {
                scatterOn(app_state, active, phys_world, slot.wish);
            }
        }

        const view_m: f32 = streaming.viewDistanceM(app_state.ui_state.settings.render_distance);
        try keeper.columns.follow(voxel.blockAt(phys_world.worldPositionF64()), view_m);
        try keeper.tidy(&active.world, &active.vfs, mesh_storage);

        for (&app_state.chunk_jobs) |*slot| {
            if (slot.active) {
                continue;
            }
            const wish: streaming.Wish = (try keeper.columns.nextWish()) orelse return;
            const job: z.jobs.Job = kernels.registry.submit(
                app_state.allocator,
                column_kernel.buildColumn,
                land.headerOf(active.world.world_seed, wish),
                &.{},
            ) catch |err| {
                keeper.columns.giveUp(wish);
                return err;
            };
            slot.* = .{ .active = true, .wish = wish, .job = job };
        }
    }

    /// Strews twigs, branches, and stones over a column of full detail that has just come.
    fn scatterOn(
        app_state: *AppState,
        active: *const ServerSession,
        phys_world: *physics.VoxelPhysicsWorld,
        wish: streaming.Wish,
    ) void {
        if (wish.column.voxel_size == 1 and !wish.isUnderGround()) {
            app_state.bc.populateChunkScatter(
                &active.world,
                phys_world,
                &active.assets.items_reg,
                wish.column,
            );
        }
    }

    /// Puts the player where the world was saved, with the pack and the signs of then. Null where nothing of a player
    /// was saved.
    fn restorePlayer(
        allocator: Allocator,
        session: *ServerSession,
        player: *world_sim.PlayerRecord,
    ) ?saved_player.SavedPlayer {
        const file: []u8 = session.vfs.readFileAlloc(allocator, saved_player.file_name) catch return null;
        defer allocator.free(file);
        const pack: *items.Inventory = session.world.inventories.get(player.inventory_id) orelse return null;
        const saved: saved_player.SavedPlayer = saved_player.decode(
            file,
            &session.assets.items_reg,
            pack,
            &session.world.block_entities,
        ) catch |err| {
            std.log.warn("cubyz player not restored: {s}", .{@errorName(err)});
            return null;
        };
        player.gamemode = saved.gamemode;
        player.position = saved.position;
        return saved;
    }

    /// Snap the local hiker and close third-person camera cleanly to `phys_world` (spawn, load, `/tp`).
    fn snapLocalCameraAndHiker(
        app_state: *AppState,
        active: *const ServerSession,
        phys_world: *const physics.VoxelPhysicsWorld,
    ) void {
        const center_world: [3]f64 = phys_world.worldPositionF64();
        const feet_pos: [3]f64 = .{
            center_world[0],
            center_world[1],
            center_world[2] - _f64(hiker.capsule_center_to_feet_m),
        };
        app_state.local_hiker.putAt(feet_pos, phys_world.yaw_rad);
        const stance_height: buttons.Wish.Height = app_state.input_assembler.stance.height;
        app_state.third_person_cam.snapToFeet(
            feet_pos,
            stance_height,
            phys_world.yaw_rad,
            phys_world.pitch_rad,
        );
        if (app_state.use_third_person and !phys_world.flying) {
            app_state.camera_frame = app_state.third_person_cam.step(
                feet_pos,
                stance_height,
                &active.world,
                physics.stroke_reach,
                0.0,
            );
        } else {
            app_state.camera_frame = null;
        }
    }

    /// Wire a freshly initialized `ServerSession` into `AppState`: adds the player, finds the place where the player
    /// starts (`joins_at`, in meters, where others are in the world already; else where the world was saved, with the
    /// pack of then; else the trailhead, with starter gear), attaches `VoxelPhysicsWorld`, builds the land right
    /// around the player with its meshes and its deadfall, populates peaceful wildlife, uploads initial faces, and
    /// enters `.in_game`.
    fn launchSessionWithWorld(
        frame: *z.Frame,
        app_state: *AppState,
        new_session_in: ServerSession,
        world_name: []const u8,
        world_index: ?usize,
        gamemode: world_sim.Gamemode,
        joins_at: ?[3]f64,
    ) void {
        var new_session: ServerSession = new_session_in;
        const player_name: []const u8 = app_state.ui_state.player_name.text();
        const player: *world_sim.PlayerRecord = new_session.world.addPlayer(player_name) catch {
            new_session.deinit();
            return;
        };
        player.gamemode = gamemode;
        // `addPlayer` has put the player at the trailhead.
        const saved: ?saved_player.SavedPlayer = restorePlayer(app_state.allocator, &new_session, player);
        const is_fresh_survival_tutorial: bool = saved == null and joins_at == null and gamemode == .survival;
        const opening: trailhead.ForestOpening = trailhead.findForestOpening(&new_session.world.terrain_generator);
        const distant_peak: ?trailhead.DistantPeak = trailhead.findDistantPeak(
            &new_session.world.terrain_generator,
            opening.clearing_xy,
        );
        const resolved_goal: quests.GoalAnchor = if (distant_peak) |peak| .{
            .pos_xy = peak.pos_xy,
            .summit_z = peak.summit_z,
            .arrive_radius_m = 42.0,
            .valid = true,
        } else .{
            .pos_xy = opening.peak_xy,
            .summit_z = opening.peak_z,
            .arrive_radius_m = 42.0,
            .valid = true,
        };

        if (saved) |before| {
            app_state.ui_state.selected_hotbar_slot = @min(before.slot_in_hand, 8);
        } else if (!is_fresh_survival_tutorial) {
            if (new_session.world.inventories.get(player.inventory_id)) |inventory| {
                game_ui.populateStarterInventory(inventory, &new_session.assets.items_reg);
            }
        } else {
            app_state.ui_state.selected_hotbar_slot = 0;
        }

        const mesh_storage_in: meshing.MeshStorage = meshing.MeshStorage.init(app_state.allocator) catch {
            new_session.deinit();
            return;
        };

        const opening_feet_m: [3]f64 = voxel.floorOf(opening.spawn.feet);
        const spawn_pos: [3]f64 = if (joins_at) |join_pos|
            join_pos
        else if (is_fresh_survival_tutorial)
            .{ opening_feet_m[0], opening_feet_m[1], opening_feet_m[2] + 2.0 }
        else
            player.position;
        const look_yaw: f32 = if (saved) |before|
            before.look_yaw
        else if (is_fresh_survival_tutorial)
            opening.spawn.look_yaw
        else if (joins_at == null)
            trailhead.findStart(&new_session.world.terrain_generator).look_yaw
        else
            0.0;
        player.position = spawn_pos;

        app_state.session = new_session;
        app_state.mesh_storage = mesh_storage_in;
        const active: *ServerSession = &app_state.session.?;
        const mesh_storage: *meshing.MeshStorage = &app_state.mesh_storage.?;
        app_state.phys_world = physics.VoxelPhysicsWorld.init(app_state.allocator, &active.world, spawn_pos) catch null;
        app_state.bc.resetForWorld(active.world.world_seed, spawn_pos);

        // Initialize or restore scripted quest & tutorial state (`quests.bin`; older saves stay fully open).
        if (is_fresh_survival_tutorial) {
            app_state.quests = quests.QuestState.initNewTutorial(
                .{ spawn_pos[0], spawn_pos[1] },
                opening.clearing_xy,
                opening.clearing_z,
                opening.clearing_radius_m,
                resolved_goal,
            );
        } else if (active.vfs.readFileAlloc(app_state.allocator, "quests.bin") catch null) |quests_bytes| {
            defer app_state.allocator.free(quests_bytes);
            if (quests.QuestState.decodeQuestsBin(quests_bytes)) |decoded_quests| {
                app_state.quests = decoded_quests;
                app_state.quests.clearing_z = opening.clearing_z;
                app_state.quests.clearing_radius_m = opening.clearing_radius_m;
            } else |_| {
                app_state.quests = quests.QuestState.initOpenWorld(opening.clearing_xy, resolved_goal);
            }
        } else {
            app_state.quests = quests.QuestState.initOpenWorld(opening.clearing_xy, resolved_goal);
        }
        app_state.quests.hints_enabled = app_state.ui_state.settings.show_tutorial_hints;
        app_state.quest_step_accum_s = 0.0;
        app_state.quest_rim_whisper_s = 0.0;
        app_state.last_crafted_count = app_state.ui_state.crafted_count;
        app_state.last_cook_completions = app_state.bc.held_cook_completions;
        buildLandAround(app_state, active, mesh_storage, spawn_pos) catch |err| {
            std.log.warn("cubyz first land failed: {s}", .{@errorName(err)});
        };
        if (app_state.phys_world) |*phys_world| {
            phys_world.bindQueryPointers(&active.world);
            phys_world.pitch_rad = -0.22;
            if (joins_at == null) {
                // At the start straight ahead, so that the peak across the water is in sight too.
                phys_world.pitch_rad = if (saved) |before| before.look_pitch else 0.0;
                phys_world.yaw_rad = look_yaw;
                phys_world.flying = if (saved) |before| before.is_flying else false;
            }
            if (active.vfs.readFileAlloc(app_state.allocator, "backcountry.bin") catch null) |bc_bytes| {
                defer app_state.allocator.free(bc_bytes);
                if (app_state.bc.decodeBackcountryBin(
                    bc_bytes,
                    phys_world,
                    &active.assets.items_reg,
                )) |_| {
                    app_state.bc.stepTraps(
                        backcountry.worldTimeSec(active.world.world_time_ticks),
                        &.{spawn_pos},
                    );
                } else |err| {
                    std.log.warn("cubyz backcountry.bin decode failed, regenerating scatter: {s}", .{@errorName(err)});
                }
            }
            app_state.hold = .{};
            app_state.cube_placement = null;
            app_state.things_store.clear(null);
            if (active.vfs.readFileAlloc(app_state.allocator, "things.bin") catch null) |things_bytes| {
                defer app_state.allocator.free(things_bytes);
                if (things.decodeThingsBin(things_bytes, &app_state.things_store)) |_| {
                    building.restoreHostHoldAfterLoad(
                        &app_state.hold,
                        &app_state.things_store,
                        phys_world,
                        active.world.world_time_ticks,
                    ) catch |err| {
                        std.log.warn("cubyz restore held thing failed: {s}", .{@errorName(err)});
                    };
                } else |err| {
                    std.log.warn("cubyz things.bin decode failed, opening world without saved things: {s}", .{
                        @errorName(err),
                    });
                }
            }
            app_state.things_store.syncBodies(phys_world, &active.world, &.{spawn_pos}) catch |err| {
                std.log.warn("cubyz initial things sync failed: {s}", .{@errorName(err)});
            };
            app_state.targeted_snare_id = null;
            app_state.targeted_snare_pile = null;
            app_state.targeted_trace = null;
            app_state.can_strip_bark_trunk = false;
            app_state.rabbit_world.clear(active.world.world_seed);
            if (active.vfs.readFileAlloc(app_state.allocator, "rabbits.bin") catch null) |rabbits_bytes| {
                defer app_state.allocator.free(rabbits_bytes);
                rabbits.decodeRabbitsBin(rabbits_bytes, &app_state.rabbit_world) catch |err| {
                    std.log.warn("cubyz rabbits.bin decode failed, opening fresh rabbit runs: {s}", .{
                        @errorName(err),
                    });
                };
            }
            // Natural fallen twigs, branches, logs, and creek stones on the land that is there, where none were yet.
            var column_iter: world_sim.ServerWorld.GroundMap.KeyIterator = active.world.grounds.keyIterator();
            while (column_iter.next()) |column| {
                scatterOn(app_state, active, phys_world, .{ .column = column.* });
            }
            phys_world.refreshTelemetry(0.0);
            app_state.input_assembler.stance.setHeight(.upright);
            snapLocalCameraAndHiker(app_state, active, phys_world);
        }
        app_state.fx.populateSpawnScene(&active.world, spawn_pos, look_yaw) catch |err| {
            std.log.warn("cubyz populateSpawnScene failed: {s}", .{@errorName(err)});
        };
        app_state.world_renderer.syncMeshes(frame.gpu.queue, mesh_storage) catch |err| {
            std.log.warn("cubyz initial mesh sync failed: {s}", .{@errorName(err)});
        };
        const initial_clock: backcountry.BackcountryClock =
            backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
        app_state.ui_state.day_phase = initial_clock.render_day_phase;

        app_state.sim_accum_sec = 0.0;
        app_state.phys_accum_sec = 0.0;
        app_state.quality.reset(app_state.touch.is_in_use);
        app_state.ui_state.active_world_index = world_index;
        app_state.is_kept = true;
        app_state.keep_in_s = first_keep_after_s;
        if (app_state.ui_state.worlds.at(world_index)) |world| {
            // Of a world whose save was found, only the name was known until now.
            world.seed = active.world.world_seed;
            world.gamemode = active.world.players.items[0].gamemode;
            world.is_only_a_name = false;
        }
        app_state.ui_state.screen = .in_game;

        if (app_state.ui_state.settings.dev_cheats) {
            var msg_buf: [120]u8 = undefined;
            const toast_msg: []const u8 = bufPrint(
                &msg_buf,
                "#78e09aEntered {s}## ({d} chunks meshed)",
                .{ world_name, mesh_storage.entries.count() },
            ) catch "World loaded";
            app_state.ui_state.pushToast(toast_msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
        }
    }

    /// Builds the land right around a place, in meters, here and now, so that a world does not open on an empty sky.
    fn buildLandAround(
        app_state: *AppState,
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        place_m: [3]f64,
    ) !void {
        const place: [3]i32 = voxel.blockAt(place_m);
        const view_m: f32 = streaming.viewDistanceM(app_state.ui_state.settings.render_distance);
        try app_state.land.columns.follow(place, view_m);
        try app_state.land.buildAtOnce(
            &active.world,
            &active.vfs,
            mesh_storage,
            place[0],
            place[1],
            app_state.worker_result_buf,
        );
        try app_state.land.tidy(&active.world, &active.vfs, mesh_storage);
    }

    fn complainOfSave(app_state: *AppState, err: anyerror) void {
        complain(app_state, switch (err) {
            error.ArchiveTooOld => "This world comes from an older game, with other land.",
            error.ArchiveTooNew => "This world comes from a newer game than this one.",
            else => "This save is damaged and cannot be read.",
        });
    }

    /// Opens the world that `save` holds, in place of the one that is open, as world `world_index` of the list. Where
    /// that is null, the save comes from a file, and gets a row of its own if there is room.
    fn openSave(
        frame: *z.Frame,
        app_state: *AppState,
        save: []const u8,
        world_index: ?usize,
    ) !void {
        var vfs: world_sim.VirtualFs = .initMemory(app_state.allocator);
        errdefer vfs.deinit();
        const info: world_sim.WorldArchiveInfo = try world_sim.importWorldArchive(app_state.allocator, &vfs, save);
        var session: ServerSession = try .init(app_state.allocator, null, .{ .world_seed = info.world_seed });
        session.vfs.deinit();
        session.vfs = vfs;
        session.world.world_time_ticks = info.world_time_ticks;

        const ui_state: *game_ui.UiState = &app_state.ui_state;
        var row: ?usize = world_index;
        if (row == null) {
            var room: [world_list.longest_name]u8 = undefined;
            const name: []const u8 = ui_state.worlds.freeName(info.nameSlice(), &room);
            row = ui_state.worlds.add(.fromName(name, info.world_seed, .survival));
            ui_state.selected_world_index = row orelse ui_state.selected_world_index;
        }
        tearDownActiveWorld(app_state);
        const listed: ?*const world_list.WorldSummary = ui_state.worlds.at(row);
        const name: []const u8 = if (listed) |world| world.nameSlice() else info.nameSlice();
        const gamemode: world_sim.Gamemode = if (listed) |world| world.gamemode else .survival;
        launchSessionWithWorld(frame, app_state, session, name, row, gamemode, null);
    }

    /// Begins world `world_index` of the list from its seed, in place of the world that is open.
    fn beginWorld(
        frame: *z.Frame,
        app_state: *AppState,
        world_index: usize,
    ) void {
        const world: *const world_list.WorldSummary = app_state.ui_state.worlds.at(world_index) orelse return;
        tearDownActiveWorld(app_state);
        if (ServerSession.init(app_state.allocator, null, .{ .world_seed = world.seed })) |session| {
            launchSessionWithWorld(frame, app_state, session, world.nameSlice(), world_index, world.gamemode, null);
        } else |_| {
            complain(app_state, "There is no room for a world.");
        }
    }

    /// Begins a new world beside `world_index` of the list: one with its seed, but a name of its own.
    fn beginBeside(
        frame: *z.Frame,
        app_state: *AppState,
        world_index: usize,
    ) void {
        const worlds: *world_list.WorldList = &app_state.ui_state.worlds;
        const older: *const world_list.WorldSummary = worlds.at(world_index) orelse return;
        var room: [world_list.longest_name]u8 = undefined;
        const name: []const u8 = worlds.freeName(older.nameSlice(), &room);
        const row: usize = worlds.add(.fromName(name, older.seed, older.gamemode)) orelse return;
        app_state.ui_state.selected_world_index = row;
        beginWorld(frame, app_state, row);
    }

    /// Opens world `world_index` of the list from its save, or begins it if it never was saved. What cannot be read
    /// stays as it is, and the world stays closed: begun anew, it would be saved over what is there.
    fn openOrBegin(
        frame: *z.Frame,
        app_state: *AppState,
        world_index: usize,
        found: ?[]const u8,
    ) void {
        const world: *world_list.WorldSummary = app_state.ui_state.worlds.at(world_index) orelse return;
        const save: []const u8 = found orelse {
            if (world.is_saved) {
                complain(app_state, "The save of this world does not open.");
            } else {
                beginWorld(frame, app_state, world_index);
            }
            return;
        };
        world.is_saved = true;
        if (openSave(frame, app_state, save, world_index)) |_| {
            world.noteSave(save);
        } else |err| {
            complainOfSave(app_state, err);
            // That one never opens again.
            if (err == error.ArchiveTooOld) {
                beginBeside(frame, app_state, world_index);
            }
        }
    }

    /// Opens world `world_index` of the list as it was saved, or from its seed if it never was. Called by
    /// `updateFrame` when the player clicks Play on a world (and automatically on frame 10 during headless GPU smoke
    /// runs). A browser takes a moment to find the save, so there `openAsSaved` goes on with it.
    fn launchSelectedWorld(
        frame: *z.Frame,
        app_state: *AppState,
        world_index: usize,
    ) void {
        const world: *const world_list.WorldSummary = app_state.ui_state.worlds.at(world_index) orelse return;
        if (comptime z.host.kind == .web) {
            forgetOpening(app_state);
            app_state.opening = .{ .world_index = world_index };
        } else {
            var path_room: [world_list.longest_path]u8 = undefined;
            const path: []const u8 = world_list.savePath(world.nameSlice(), &path_room);
            const room: []u8 = app_state.allocator.alloc(u8, largest_save) catch return;
            defer app_state.allocator.free(room);
            openOrBegin(frame, app_state, world_index, z.loadValue(path, room));
        }
    }

    /// Human-readable label for the active persistence backend (`"OPFS"`, `"IndexedDB"`,
    /// `"web-pending"`, or `"files"`), displayed in the F3 debug HUD.
    fn storageBackendLabel() []const u8 {
        return switch (z.web.storage.backend()) {
            .opfs => "OPFS",
            .indexed_db => "IndexedDB",
            .unavailable => if (comptime z.host.kind == .web) "web-pending" else "files",
        };
    }

    /// Takes the save of a world away, once the world has left the list.
    fn deleteSave(app_state: *AppState, world_name: []const u8) void {
        // The rows have moved.
        forgetOpening(app_state);
        if (comptime z.host.kind == .web) {
            app_state.saves.remove(world_name) catch |err| {
                std.log.warn("cubyz save not deleted: {s}", .{@errorName(err)});
            };
        } else {
            var path_room: [world_list.longest_path]u8 = undefined;
            z.removeValue(world_list.savePath(world_name, &path_room));
            keepSaveList(app_state);
        }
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
        else if (app_state.phys_world) |*phys_world|
            voxel.blockAt(phys_world.worldPositionF64())
        else
            .{ 0, 0, 0 };
        active.world.block_entities.putSign(sign_pos, final_text) catch |err| {
            std.log.warn("cubyz saveSignFromEditor putSign failed: {s}", .{@errorName(err)});
            return;
        };
        sendP2pSignUpdate(app_state, sign_pos, final_text);
    }

    /// Non-blocking per-frame poller for async browser OPFS write/list operations and dragged-or-
    /// picked `.cubyzsave` files dropped onto the window via `z.userfile`.
    /// Called once per frame by `updateFrame`; if a valid save archive arrives, it tears down the
    /// current world and boots straight into the restored session.
    fn pollOpfsAndUserfileImports(frame: *z.Frame, app_state: *AppState) void {
        stepSaves(app_state);
        if (app_state.opfs_list_handle != 0 and z.web.storage.poll(app_state.opfs_list_handle) != .pending) {
            const answer: ?[]u8 = z.web.storage.takeAlloc(app_state.allocator, app_state.opfs_list_handle) catch null;
            app_state.opfs_list_handle = 0;
            if (z.web.storage.backend() == .unavailable and !app_state.keeps_nothing) {
                app_state.keeps_nothing = true;
                complain(app_state, "This browser keeps no worlds. Export yours as a file.");
            }
            if (answer) |listing| {
                defer app_state.allocator.free(listing);
                app_state.ui_state.worlds.takeIn(listing);
                selectLastWorld(app_state);
            }
        }

        // Poll dragged-and-dropped or picked `.cubyzsave` files via `z.userfile`.
        if (z.userfile.pendingCount() > 0) {
            const file_size: u32 = z.userfile.nextSize();
            const file: []u8 = app_state.allocator.alloc(u8, if (file_size > largest_save) 0 else file_size) catch &.{};
            defer app_state.allocator.free(file);
            const read_length: u32 = z.userfile.readNext(file);
            if (read_length == 0) {
                z.userfile.discardNext();
            }
            openSave(frame, app_state, file[0..read_length], null) catch |err| {
                complainOfSave(app_state, err);
            };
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
                    const auth_frame: []u8 = net_session.buildClientAuthFrame(
                        app_state.allocator,
                        app_state.ui_state.player_name.text(),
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
                        launchSessionWithWorld(
                            frame,
                            app_state,
                            remote_sess,
                            "Remote Server",
                            null,
                            .survival,
                            null,
                        );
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
                                takeChunkFromOthers(app_state, chunk_pkt.pos, chunk_pkt.compressed_voxels);
                            } else |_| {}
                        },
                        .block_update => {
                            if (net_protocol.AuthenticatedSession.decodeBlockUpdatePayload(packet.payload)) |edit| {
                                _ = applyEdit(app_state, edit);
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

    /// The discovery server's address from the box in the Co-op screen, or the public one's where the box is empty.
    fn resolveP2pSignalUrl(app_state: *const AppState) []const u8 {
        const raw: []const u8 = trim(
            u8,
            app_state.ui_state.p2p_signal_url_buf[0..app_state.ui_state.p2p_signal_url_len],
            " \t\r\n",
        );
        return if (raw.len > 0) raw else net_protocol.public_signal_server;
    }

    /// Copy the active P2P shareable join code (e.g. `"witty-5"`) to the system clipboard.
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

    /// Measures what the parts of a frame cost on this device (`frame_costs.zig`).
    fn beginFrameCosts(frame: *z.Frame, app_state: *AppState) void {
        var gpu_buf: [160]u8 = undefined;
        var device_buf: [frame_costs.most_device_text]u8 = undefined;
        const device: []const u8 = bufPrint(&device_buf, "{d}x{d} of {d}x{d} pixels, {s}", .{
            app_state.world_renderer.hdr_width,
            app_state.world_renderer.hdr_height,
            frame.gpu.depth_width,
            frame.gpu.depth_height,
            z.wgpu.adapterInfo(&gpu_buf),
        }) catch "";
        app_state.costs.begin(device);
        app_state.ui_state.screen = .frame_costs;
    }

    fn copyFrameCosts(app_state: *AppState) void {
        var room: [frame_costs.most_text]u8 = undefined;
        z.setClipboardText(app_state.costs.text(&room));
        app_state.ui_state.pushToast("#78e09aCopied the table.##", .{ .r = 104, .g = 216, .b = 140, .a = 255 });
    }

    /// Goes to the discovery server as the host of a room with a new code (`"witty-5"`), and puts the code where the
    /// player can pass it on. There are some 17,000 codes: `pollP2pCoop` calls this again when the server knows of
    /// others in that room.
    fn hostUnderNewCode(app_state: *AppState, sess: *z.net.Session) void {
        const moment: u64 = @as(u64, @bitCast(z.epochMillis())) ^ @as(u64, @bitCast(z.monotonicMilliseconds()));
        var code_buf: [32]u8 = undefined;
        const code: []const u8 = z.net.generateRoomName(moment +% app_state.frame_counter, &code_buf);
        sess.connect(resolveP2pSignalUrl(app_state), code);
        app_state.p2p.setCode(code);
        // Also into the line for a friend's code, where a player can read it from the title.
        app_state.ui_state.setJoinCode(code);
        // Only a press may put something into a browser's clipboard, so it goes there before the server has answered.
        z.setClipboardText(code);
    }

    /// One-click Host World (16-player `.star` P2P on Native + WebGPU): launches the selected
    /// world if none is open (in a browser `openAsSaved` calls again once it is), heap-allocates
    /// `z.net.Session` off the WASM stack, and connects to the signaling relay as `.host` under a
    /// new code (`hostUnderNewCode`).
    fn startHostP2pWorld(frame: *z.Frame, app_state: *AppState) void {
        if (app_state.session == null) {
            launchSelectedWorld(frame, app_state, app_state.ui_state.selected_world_index);
            if (app_state.opening) |*opening| {
                opening.is_hosted = true;
            }
            if (app_state.session == null) {
                return;
            }
        }
        app_state.remote.disconnect(app_state.allocator);
        app_state.p2p.stop(app_state.allocator);
        app_state.fx.clearRemoteHikers();

        const sess: *z.net.Session = app_state.allocator.create(z.net.Session) catch {
            app_state.ui_state.pushToast("#ff8474Out of memory starting P2P host##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        sess.* = z.net.Session.initWithConfig(.{ .topology = .star, .is_host = true });

        app_state.p2p.session = sess;
        app_state.p2p.role = .host;
        app_state.p2p.my_hiker_index = 0;
        // Its things may have a guest's numbers from another time.
        app_state.bc.numberThingsFrom(1);
        app_state.things_store.allow_eviction = true;
        app_state.things_store.local_hiker_id = 0;
        app_state.things_store.numberThingsFrom(1);
        app_state.p2p.numberDropsFrom(1);
        const cur_rev: u64 = app_state.things_store.next_rev -| 1;
        app_state.p2p.things_sent_changed_rev = cur_rev;
        app_state.p2p.things_sent_moved_rev = cur_rev;
        app_state.p2p.things_sent_removed_rev = cur_rev;
        app_state.p2p.last_weather_kind = @backingInt(app_state.bc.weather.kind);
        app_state.rabbit_world.is_guest = false;
        app_state.p2p.setStatus(net_protocol.JoinWait.Stage.asks_server.text());
        hostUnderNewCode(app_state, sess);
    }

    /// Goes on with `launchSelectedWorld` in a browser. Called once a frame by `updateFrame`.
    fn openAsSaved(frame: *z.Frame, app_state: *AppState) void {
        const opening: WorldOpening = app_state.opening orelse return;
        const search: z.web.storage.Handle = opening.search orelse {
            const worlds: *world_list.WorldList = &app_state.ui_state.worlds;
            const world: *const world_list.WorldSummary = worlds.at(opening.world_index) orelse return;
            // Before that, it would find what was there before the last save.
            if (app_state.saves.isEmpty()) {
                var path_room: [world_list.longest_path]u8 = undefined;
                const path: []const u8 = world_list.savePath(world.nameSlice(), &path_room);
                app_state.opening.?.search = z.web.storage.readFile(path);
            }
            return;
        };
        const outcome: z.web.storage.Status = z.web.storage.poll(search);
        if (outcome == .pending) {
            return;
        }
        app_state.opening = null;
        const found: ?[]u8 = z.web.storage.takeAlloc(app_state.allocator, search) catch null;
        defer if (found) |save| app_state.allocator.free(save);
        // A browser that keeps nothing at all has nothing to lose either.
        const is_withheld: bool = found == null and outcome != .not_found and z.web.storage.backend() != .unavailable;
        if (is_withheld) {
            complain(app_state, "The save of this world does not open.");
            return;
        }
        openOrBegin(frame, app_state, opening.world_index, found);
        if (opening.is_hosted and app_state.session != null) {
            startHostP2pWorld(frame, app_state);
        }
    }

    /// Join a friend's hosted world by the code that the friend has sent. `net_protocol.JoinWait` says how long this
    /// waits, and for whom.
    fn startJoinP2pWorld(app_state: *AppState) void {
        var code_buf: [48]u8 = undefined;
        const code: []const u8 = z.net.tidyRoomName(
            app_state.ui_state.p2p_join_code_buf[0..app_state.ui_state.p2p_join_code_len],
            &code_buf,
        );
        if (code.len == 0) {
            app_state.ui_state.pushToast("#ff9c54Write your friend's join code first, like witty-5.##", .{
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

        sess.connect(resolveP2pSignalUrl(app_state), code);

        app_state.p2p.session = sess;
        app_state.p2p.role = .guest;
        app_state.p2p.welcome_received = false;
        app_state.p2p.join_wait = .{};
        app_state.p2p.authoritative_host_id = 0;
        app_state.p2p.setCode(code);
        app_state.ui_state.setJoinCode(code);
        app_state.p2p.setStatus(net_protocol.JoinWait.Stage.asks_server.text());

        var toast_buf: [112]u8 = undefined;
        const msg: []const u8 = bufPrint(&toast_buf, "#7cd6ffJoining code #ffd264{s}##...", .{code}) catch
            "Joining co-op world...";
        app_state.ui_state.pushToast(msg, .{ .r = 96, .g = 186, .b = 248, .a = 255 });
    }

    /// Normalize a quaternion before sending over the wire, falling back to identity if degenerate.
    fn unitQuatOrIdentity(q: [4]f32) [4]f32 {
        const len_sq: f32 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if (len_sq != len_sq or len_sq < 1e-6) {
            return .{ 0.0, 0.0, 0.0, 1.0 };
        }
        const inv: f32 = 1.0 / sqrt(len_sq);
        return .{ q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv };
    }

    /// Build a compact `P2pGuestPose` capturing our local hiker's position, look angles, speed,
    /// crouching/sprinting/lit-match/compass flags, held item, and display name.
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
            if (app_state.local_hiker.asked.sprints) {
                flags |= net_protocol.P2pHikerFlags.sprinting;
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
        pose.setName(app_state.ui_state.player_name.text());
        return pose;
    }

    /// Does an edit, the player's own or another's, shows it, and returns how many blocks it changed.
    fn applyEdit(app_state: *AppState, edit: world_sim.Edit) u32 {
        const active: *ServerSession = &(app_state.session orelse return 0);
        const mesh_storage: *meshing.MeshStorage = &(app_state.mesh_storage orelse return 0);
        if (edit.kind == .fell) {
            const is_falling: bool = app_state.falls.begin(&active.world, edit) catch |err| blk: {
                std.log.warn("cubyz tree falls unseen: {s}", .{@errorName(err)});
                break :blk false;
            };
            if (is_falling) {
                app_state.voxel_audio.playWildernessSfx(.branch_snap, app_state.ui_state.settings, 0.55);
                noteQuestFact(app_state, .felled_tree);
            }
        }
        const changed: u32 = app_state.land.apply(&active.world, &active.vfs, mesh_storage, edit) catch |err| {
            std.log.warn("cubyz edit failed: {s}", .{@errorName(err)});
            return 0;
        };
        if (changed > 0) {
            app_state.world_renderer.stream_fluid.notifyBlockEdit(edit.box.low);
            app_state.world_renderer.stream_fluid.notifyBlockEdit(edit.box.high);
            app_state.world_renderer.water_surface.notifyBlockEdit(edit.box.low);
            app_state.world_renderer.water_surface.notifyBlockEdit(edit.box.high);
        }
        if (app_state.phys_world) |*phys_world| {
            phys_world.wakeBodiesAt(edit.box) catch |err| {
                std.log.warn("cubyz bodies sleep on beside an edit: {s}", .{@errorName(err)});
            };
        }
        return changed;
    }

    /// Puts a chunk that the server or the host has sent in the place of the one here.
    fn takeChunkFromOthers(
        app_state: *AppState,
        chunk_pos: voxel.ChunkPosition,
        packed_blocks: []const u8,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const mesh_storage: *meshing.MeshStorage = &(app_state.mesh_storage orelse return);
        app_state.land.takeChunk(&active.world, mesh_storage, chunk_pos, packed_blocks) catch |err| {
            std.log.warn("cubyz chunk from the network refused: {s}", .{@errorName(err)});
        };
    }

    fn isSingleBlockEdit(edit: world_sim.Edit) bool {
        return (edit.kind == .put or edit.kind == .take) and
            edit.box.low[0] == edit.box.high[0] and
            edit.box.low[1] == edit.box.high[1] and
            edit.box.low[2] == edit.box.high[2];
    }

    fn sendP2pBlockOverride(
        app_state: *AppState,
        pos: [3]i32,
        block: voxel.Block,
        only_peer_opt: ?u32,
    ) void {
        if (app_state.p2p.role != .host or app_state.p2p.session == null) {
            return;
        }
        const ov: net_protocol.P2pBlockOverride = .{ .pos = pos, .block = block };
        const bytes: []u8 = ov.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (only_peer_opt) |peer_id| {
            _ = app_state.p2p.sendCh1Peer(peer_id, bytes);
        } else {
            app_state.p2p.broadcastCh1(bytes);
        }
    }

    fn applyP2pBlockOverride(app_state: *AppState, ov: net_protocol.P2pBlockOverride) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const mesh_storage: *meshing.MeshStorage = &(app_state.mesh_storage orelse return);
        const changed: bool = app_state.land.applyOverride(
            &active.world,
            &active.vfs,
            mesh_storage,
            ov.pos,
            ov.block,
        ) catch |err| {
            std.log.warn("cubyz block override failed: {s}", .{@errorName(err)});
            return;
        };
        if (changed) {
            const box: voxel.BlockBox = .{ .low = ov.pos, .high = ov.pos };
            if (ov.block.isAir()) {
                _ = app_state.bc.removeFlagsIn(box);
            }
            if (app_state.phys_world) |*phys_world| {
                phys_world.wakeBodiesAt(box) catch |err| {
                    std.log.warn("cubyz block override wake failed: {s}", .{@errorName(err)});
                };
            }
        }
    }

    /// Tells the others in the same world of an edit of this player's: a host all of its guests, a guest the host, and
    /// whoever plays on a dedicated server that one.
    fn sendEdit(app_state: *AppState, edit: world_sim.Edit) void {
        if (app_state.p2p.role != .none and app_state.p2p.session != null) {
            if (app_state.p2p.role == .host and isSingleBlockEdit(edit)) {
                if (app_state.session) |*active| {
                    const p: [3]i32 = edit.box.low;
                    const auth_block: voxel.Block = active.world.getLoadedBlock(p[0], p[1], p[2]) orelse
                        if (edit.kind == .take) .air else edit.block;
                    sendP2pBlockOverride(app_state, p, auth_block, null);
                }
            } else if (net_protocol.encodeP2pBlockEdit(app_state.allocator, edit)) |bytes| {
                defer app_state.allocator.free(bytes);
                if (app_state.p2p.role == .host) {
                    app_state.p2p.broadcastCh1(bytes);
                } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
                    _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
                }
            } else |_| {}
        }
        if (app_state.remote.phase == .connected) {
            if (app_state.remote.session) |*net_session| {
                if (net_session.buildBlockUpdateFrame(app_state.allocator, edit)) |update_frame| {
                    defer app_state.allocator.free(update_frame);
                    z.net.ws.sendBinary(app_state.remote.ws_handle, update_frame);
                } else |_| {}
            }
        }
    }

    /// Replicate a backcountry survival action (firewood dropped/settled/taken, match strike, flag, cairn, trap)
    /// over Channel 1 P2P.
    fn sendP2pBackcountryAction(app_state: *AppState, act: net_protocol.P2pBackcountryAction) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        var numbered: net_protocol.P2pBackcountryAction = act;
        numbered.turn_f32 = unitQuatOrIdentity(numbered.turn_f32);
        numbered.action_number = app_state.p2p.actions_sent +% 1;
        const bytes: []u8 = numbered.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.camp_dirty = true;
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            if (app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes)) {
                app_state.p2p.actions_sent = numbered.action_number;
                app_state.p2p.pending_action_age_sec = 0.0;
            }
        }
    }

    /// An action on a piece of wood, which every game in this world finds by its number, or by where it was strewn.
    fn actionOnWood(
        kind: net_protocol.P2pBackcountryActionKind,
        wood: backcountry.FirewoodRecord,
    ) net_protocol.P2pBackcountryAction {
        return .{
            .kind = kind,
            .thing_id = wood.wood_id,
            .arg_u8 = @backingInt(wood.size),
            .block_a = .{ wood.scatter_chunk[0], wood.scatter_chunk[1], wood.scatter_bit },
            .pos_f64 = wood.world_pos,
            .turn_f32 = unitQuatOrIdentity(wood.rot),
        };
    }

    /// The piece of wood that an action is about, as far as the player told who did it.
    fn woodOfAction(act: net_protocol.P2pBackcountryAction) backcountry.FirewoodRecord {
        const size: backcountry.FirewoodSize = fromInt(backcountry.FirewoodSize, act.arg_u8) orelse .log;
        const site: i32 = act.block_a[2];
        return .{
            .wood_id = act.thing_id,
            .phys_entity_id = 0,
            .size = size,
            .world_pos = act.pos_f64,
            .rot = act.turn_f32,
            .fuel_sec = size.maxFuelSec(),
            .max_fuel_sec = size.maxFuelSec(),
            .moisture = dry_moisture,
            .surface_heat = 0.0,
            .char_ratio = 0.0,
            .dormant = true,
            .scatter_chunk = .{ act.block_a[0], act.block_a[1] },
            .scatter_bit = if (site >= 0 and site < 64) @intCast(site) else 255,
        };
    }

    /// Tells the others in the same world that the player held fire to a piece of wood, whether it caught,
    /// and the local overhead shelter measured on the player's loaded chunks.
    fn tellOfFire(
        app_state: *AppState,
        hit: physics.EntityRayHit,
        has_caught: bool,
    ) void {
        const active: *const ServerSession = &(app_state.session orelse return);
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const point: backcountry.WoodPoint = app_state.bc.pointOnWood(phys_world, hit) orelse return;
        const wood: backcountry.FirewoodRecord = app_state.bc.firewoods.items[point.index];
        var act: net_protocol.P2pBackcountryAction = actionOnWood(.match_ignite, wood);
        const shelter: f32 = backcountry.computeOverheadShelter(&active.world, wood.world_pos);
        const shelter_milli: u32 = @min(roundi(u32, clamp(shelter, 0.0, 1.0) * 1000.0), 1000);
        act.arg_u32 = @as(u32, @intFromBool(has_caught)) | (shelter_milli << 1) | 0x8000;
        act.vec_f32 = point.local;
        sendP2pBackcountryAction(app_state, act);
    }

    /// Tells the others in the same world what the player took out of it.
    fn tellOfTaken(app_state: *AppState, taken: backcountry.Taken) void {
        switch (taken) {
            .stone => |net_id| {
                if (net_id != 0) {
                    sendP2pTakeDrop(app_state, net_id);
                }
                return;
            },
            .wood => |wood| sendP2pBackcountryAction(app_state, actionOnWood(.take_wood, wood)),
            .food => |cook_id| sendP2pBackcountryAction(app_state, .{ .kind = .take_food, .thing_id = cook_id }),
            .trap => |found| sendP2pBackcountryAction(app_state, .{
                .kind = .take_trap,
                .arg_u8 = @backingInt(found.state),
                .block_a = found.world_pos,
            }),
            .flag => |untied| sendP2pBackcountryAction(app_state, .{
                .kind = .take_flag,
                .arg_u8 = @backingInt(untied.face),
                .block_a = untied.trunk_low,
            }),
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
            _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Replicate a carved wooden signpost over Channel 1 P2P.
    fn sendP2pSignUpdate(app_state: *AppState, pos: [3]i32, text: []const u8) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        const pkt: net_protocol.P2pSignUpdate = .{ .pos = pos, .text = text };
        const bytes: []u8 = pkt.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Replicate a dropped river stone or dropped item/tool stack body over Channel 1 P2P.
    fn sendP2pDropBody(app_state: *AppState, drop_in: net_protocol.P2pDropBody) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null or drop_in.net_id == 0) {
            return;
        }
        var pkt: net_protocol.P2pDropBody = drop_in;
        pkt.rot_f32 = unitQuatOrIdentity(pkt.rot_f32);
        const bytes: []u8 = pkt.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    /// Replicate pickup of a dropped river stone or dropped item/tool stack over Channel 1 P2P.
    fn sendP2pTakeDrop(app_state: *AppState, net_id: u32) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null or net_id == 0) {
            return;
        }
        const bytes: []u8 = net_protocol.encodeP2pTakeDrop(app_state.allocator, net_id) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            app_state.p2p.broadcastCh1(bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
        }
    }

    fn applyP2pDropBody(app_state: *AppState, pkt: net_protocol.P2pDropBody) void {
        const active: *const ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        if (pkt.net_id == 0 or phys_world.hasBodyWithNetId(pkt.net_id)) {
            return;
        }
        if (pkt.is_stone) {
            const bid: u32 = phys_world.spawnHearthStoneBody(
                pkt.pos_f64,
                pkt.rot_f32,
                pkt.vel_f32,
                active.assets.items_reg.built_ins.river_stone,
            ) catch return;
            phys_world.setBodyNetId(bid, pkt.net_id);
        } else {
            const bid: u32 = phys_world.spawnDroppedStack(
                pkt.pos_f64,
                pkt.vel_f32,
                pkt.block_type,
                pkt.stack,
                pkt.drop_tint,
            ) catch return;
            phys_world.setBodyNetId(bid, pkt.net_id);
        }
    }

    /// Broadcast host-authoritative `rabbits.bin` snare/rabbit ecology state to all guests on Channel 1.
    fn broadcastP2pRabbitsSync(app_state: *AppState) void {
        if (app_state.p2p.role != .host or app_state.p2p.session == null or app_state.p2p.playerCount() <= 1) {
            return;
        }
        const bin: []u8 = rabbits.encodeRabbitsBin(app_state.allocator, &app_state.rabbit_world) catch return;
        defer app_state.allocator.free(bin);
        const pkt: []u8 = net_protocol.encodeP2pRabbitsSync(app_state.allocator, bin) catch return;
        defer app_state.allocator.free(pkt);
        app_state.p2p.broadcastCh1(pkt);
    }

    /// Send a rabbit snare build/dismantle/harvest action from guest to host (or broadcast sync on host).
    fn sendP2pRabbitAction(app_state: *AppState, act: net_protocol.P2pRabbitAction) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        if (app_state.p2p.role == .host) {
            broadcastP2pRabbitsSync(app_state);
            return;
        }
        if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            const bytes: []u8 = act.encode(app_state.allocator) catch return;
            defer app_state.allocator.free(bytes);
            _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, bytes);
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
        if (app_state.p2p.role == .host) {
            app_state.p2p.camp_dirty = true;
        }
        switch (act.kind) {
            .drop_wood => {
                const size: backcountry.FirewoodSize = switch (act.arg_u8) {
                    0 => .twig,
                    1 => .branch,
                    else => .log,
                };
                _ = app_state.bc.spawnFirewoodAs(
                    act.thing_id,
                    phys_world,
                    &active.assets.items_reg,
                    size,
                    act.pos_f64,
                    act.turn_f32,
                    act.vec_f32,
                    _f32(act.arg_u32) / 1000.0,
                    .{ 0, 0 },
                    255,
                ) catch false;
            },
            .drop_food => {
                const food: backcountry.CookingFoodKind =
                    fromInt(backcountry.CookingFoodKind, act.arg_u8) orelse return;
                app_state.bc.spawnCookingFoodAs(
                    act.thing_id,
                    phys_world,
                    &active.assets.items_reg,
                    food,
                    act.pos_f64,
                    act.turn_f32,
                    act.vec_f32,
                    0.0,
                ) catch |err| {
                    std.log.warn("cubyz food of another player lost: {s}", .{@errorName(err)});
                };
            },
            .match_ignite => {
                const has_caught: bool = (act.arg_u32 & 1) != 0;
                const shelter_opt: ?f32 = if ((act.arg_u32 & 0x8000) != 0)
                    _f32((act.arg_u32 >> 1) & 0x3ff) / 1000.0
                else
                    null;
                app_state.bc.holdFireToWithShelter(
                    woodOfAction(act),
                    act.vec_f32,
                    has_caught,
                    shelter_opt,
                ) catch |err| {
                    std.log.warn("cubyz fire of another player lost: {s}", .{@errorName(err)});
                };
            },
            .settle_wood => {
                const shelter_opt: ?f32 = if (act.arg_u32 <= 1000) _f32(act.arg_u32) / 1000.0 else null;
                _ = app_state.bc.applySettledWood(phys_world, act.thing_id, act.pos_f64, act.turn_f32, shelter_opt);
            },
            .settle_food => {
                _ = app_state.bc.applySettledFood(phys_world, act.thing_id, act.pos_f64, act.turn_f32);
            },
            .take_wood, .take_food, .take_trap, .take_flag => {
                const taken: backcountry.Taken = switch (act.kind) {
                    .take_wood => .{ .wood = woodOfAction(act) },
                    .take_food => .{ .food = act.thing_id },
                    .take_trap => .{ .trap = .{
                        .world_pos = act.block_a,
                        .state = fromInt(backcountry.TrapState, act.arg_u8) orelse return,
                    } },
                    else => .{ .flag = .{
                        .trunk_low = act.block_a,
                        .face = fromInt(voxel.Neighbor, act.arg_u8) orelse return,
                    } },
                };
                app_state.bc.takeOut(phys_world, taken, backcountry.worldTimeSec(active.world.world_time_ticks));
            },
            .place_flag => {
                if (app_state.p2p.role == .host) {
                    active.world.ensureLoadedBox(&active.vfs, .{
                        .low = .{ act.block_a[0] - 2, act.block_a[1] - 2, act.block_a[2] },
                        .high = .{ act.block_a[0] + 2, act.block_a[1] + 2, act.block_a[2] },
                    }) catch |err| {
                        std.log.warn("cubyz p2p preload flag chunks: {s}", .{@errorName(err)});
                    };
                    app_state.land.may_have_strays = true;
                }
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
                _ = app_state.bc.removeFlagsIn(.{ .low = act.block_a, .high = act.block_b });
            },
            .stack_cairn => {
                if (app_state.p2p.role == .host) {
                    active.world.ensureLoadedBox(&active.vfs, .{
                        .low = act.block_a,
                        .high = .{ act.block_a[0], act.block_a[1], act.block_a[2] + 1 },
                    }) catch |err| {
                        std.log.warn("cubyz p2p preload cairn chunks: {s}", .{@errorName(err)});
                    };
                    app_state.land.may_have_strays = true;
                }
                _ = app_state.bc.placeOrStackCairn(&active.world, act.block_a);
            },
            .place_snare => {
                if (app_state.p2p.role == .host) {
                    active.world.ensureLoadedBox(&active.vfs, .{
                        .low = .{ act.block_a[0] - 10, act.block_a[1] - 10, act.block_a[2] - voxel.blocks_per_m },
                        .high = .{ act.block_a[0] + 10, act.block_a[1] + 10, act.block_a[2] + voxel.blocks_per_m },
                    }) catch |err| {
                        std.log.warn("cubyz p2p preload snare chunks: {s}", .{@errorName(err)});
                    };
                    app_state.land.may_have_strays = true;
                }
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
                if (app_state.p2p.role == .host) {
                    active.world.ensureLoadedBox(&active.vfs, .{
                        .low = .{
                            @min(act.block_a[0], act.block_b[0]),
                            @min(act.block_a[1], act.block_b[1]),
                            @min(act.block_a[2], act.block_b[2]) - voxel.blocks_per_m,
                        },
                        .high = .{
                            @max(act.block_a[0], act.block_b[0]),
                            @max(act.block_a[1], act.block_b[1]),
                            @max(act.block_a[2], act.block_b[2]),
                        },
                    }) catch |err| {
                        std.log.warn("cubyz p2p preload fish trap chunks: {s}", .{@errorName(err)});
                    };
                    app_state.land.may_have_strays = true;
                }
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

    /// Stream authoritative `ThingStore`, `RabbitWorld`, carved signs, and live replicated dropped
    /// stones/item stacks to `guest` on initial welcome or after a WebRTC->relay failover.
    fn sendP2pWorldExtrasToGuest(app_state: *AppState, guest: *P2pGuestSlot) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);

        // 1. All physical `Thing` records in <= 64-record Channel 1 batches (first batch sets `flag_reset`).
        var batch: [net_protocol.p2p_max_things_per_delta][net_protocol.p2p_thing_wire_bytes]u8 = undefined;
        var batch_len: usize = 0;
        var sent_reset: bool = false;
        for (app_state.things_store.items.items) |*t| {
            batch[batch_len] = things.encodeThing(t);
            batch_len += 1;
            if (batch_len == batch.len) {
                const flags: u8 = if (!sent_reset) net_protocol.P2pThingsDelta.flag_reset else 0;
                if (net_protocol.P2pThingsDelta.encode(app_state.allocator, flags, batch[0..batch_len], &.{})) |pkt| {
                    defer app_state.allocator.free(pkt);
                    _ = app_state.p2p.sendCh1Peer(guest.peer_id, pkt);
                } else |_| {}
                sent_reset = true;
                batch_len = 0;
            }
        }
        if (batch_len > 0 or !sent_reset) {
            const flags: u8 = if (!sent_reset) net_protocol.P2pThingsDelta.flag_reset else 0;
            if (net_protocol.P2pThingsDelta.encode(app_state.allocator, flags, batch[0..batch_len], &.{})) |pkt| {
                defer app_state.allocator.free(pkt);
                _ = app_state.p2p.sendCh1Peer(guest.peer_id, pkt);
            } else |_| {}
        }

        // 2. Full rabbit territory depletion & armed/caught snare table (`rabbits.bin`).
        if (rabbits.encodeRabbitsBin(app_state.allocator, &app_state.rabbit_world)) |rbin| {
            defer app_state.allocator.free(rbin);
            if (net_protocol.encodeP2pRabbitsSync(app_state.allocator, rbin)) |rpkt| {
                defer app_state.allocator.free(rpkt);
                _ = app_state.p2p.sendCh1Peer(guest.peer_id, rpkt);
            } else |_| {}
        } else |_| {}

        // 3. All carved wooden signs.
        const EntityMap = std.hash_map.Auto([3]i32, items.BlockEntityData);
        var sign_it: EntityMap.Iterator = active.world.block_entities.entities.iterator();
        while (sign_it.next()) |entry| {
            switch (entry.value_ptr.*) {
                .sign => |s| {
                    const spkt: net_protocol.P2pSignUpdate = .{
                        .pos = entry.key_ptr.*,
                        .text = s.text[0..s.text_len],
                    };
                    if (spkt.encode(app_state.allocator)) |bytes| {
                        defer app_state.allocator.free(bytes);
                        _ = app_state.p2p.sendCh1Peer(guest.peer_id, bytes);
                    } else |_| {}
                },
                else => {},
            }
        }

        // 4. All live replicated hearth river stones & dropped item/tool stack bodies.
        for (phys_world.dynamic_bodies.items) |body| {
            if (body.net_id == 0) {
                continue;
            }
            if (body.kind != .hearth_stone and body.kind != .item_drop) {
                continue;
            }
            const pose: physics.DynamicBodyPose = phys_world.findDynamicBodyPose(body.entity_id) orelse continue;
            const stack: items.ItemStack = if (body.dropped_tool) |tool|
                items.ItemStack.fromTool(tool)
            else if (body.item_id != 0 and body.stack_count > 0)
                items.ItemStack.fromBaseItem(body.item_id, body.stack_count)
            else
                .empty;
            const dpkt: net_protocol.P2pDropBody = .{
                .net_id = body.net_id,
                .is_stone = body.kind == .hearth_stone,
                .block_type = body.block_type,
                .stack = stack,
                .drop_tint = body.drop_tint,
                .pos_f64 = pose.world_pos,
                .vel_f32 = .{ 0.0, 0.0, 0.0 },
                .rot_f32 = unitQuatOrIdentity(pose.rot),
            };
            if (dpkt.encode(app_state.allocator)) |bytes| {
                defer app_state.allocator.free(bytes);
                _ = app_state.p2p.sendCh1Peer(guest.peer_id, bytes);
            } else |_| {}
        }
    }

    /// Re-synchronize full authoritative world state to an already-welcomed guest after a WebRTC->relay
    /// failover so no in-flight reliable frames are silently lost across the transport transition.
    fn resyncGuestAfterFailover(app_state: *AppState, guest: *P2pGuestSlot) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        if (app_state.bc.encodeCamp(app_state.allocator, phys_world)) |camp| {
            defer app_state.allocator.free(camp);
            const sync: net_protocol.P2pCampSync = .{ .heard = guest.actions_heard, .camp = camp };
            if (sync.encode(app_state.allocator)) |pkt| {
                defer app_state.allocator.free(pkt);
                _ = app_state.p2p.sendCh1Peer(guest.peer_id, pkt);
            } else |_| {}
        } else |_| {}
        sendP2pWorldExtrasToGuest(app_state, guest);
        active.world.loadAllSavedRegions(&active.vfs) catch |err| {
            std.log.warn("cubyz p2p failover regions: {s}", .{@errorName(err)});
        };
        guest.chunks_to_send.clearRetainingCapacity();
        active.world.listChangedChunks(app_state.allocator, &guest.chunks_to_send) catch |err| {
            std.log.warn("cubyz p2p failover chunks: {s}", .{@errorName(err)});
        };
    }

    /// Send the authoritative Channel 1 `P2pWelcomeState` (seed, clock, host camp spawn, full
    /// `backcountry.bin` snapshot), stream `ThingStore`/rabbits/signs/drops, and enqueue all modified
    /// chunks (including saved regions on disk/memory) for paced `2 chunks/tick/guest` sync.
    fn sendP2pWelcomeToGuest(app_state: *AppState, guest: *P2pGuestSlot) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const listed: ?*const world_list.WorldSummary =
            app_state.ui_state.worlds.at(app_state.ui_state.active_world_index);
        const world_name: []const u8 = if (listed) |world| world.nameSlice() else "Outfirst Trails";
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const camp: []u8 = app_state.bc.encodeCamp(app_state.allocator, phys_world) catch return;
        defer app_state.allocator.free(camp);
        // Beside the host and not at the host's own place, where each would see the other's head from within.
        const comes_in_at: [3]f64 = entities_fx.placeBesideHost(
            &active.world,
            phys_world.worldPositionF64(),
            phys_world.yaw_rad,
            app_state.p2p.guests_let_in,
        );
        const first_number: u32 = app_state.p2p.letGuestIn();
        guest.hiker_index = @intCast((first_number >> 20) & 0x7ff);
        const welcome_pkt: []u8 = net_protocol.P2pWelcomeState.encode(
            app_state.allocator,
            active.world.world_seed,
            active.world.world_time_ticks,
            comes_in_at,
            first_number,
            world_name,
            camp,
        ) catch return;
        defer app_state.allocator.free(welcome_pkt);
        _ = app_state.p2p.sendCh1Peer(guest.peer_id, welcome_pkt);
        guest.welcomed = true;
        broadcastP2pQuestSync(app_state, .none, guest.peer_id);

        sendP2pWorldExtrasToGuest(app_state, guest);

        // Load every saved region file into `region_cache` so unloaded modified chunks from prior
        // sessions are also synced cleanly to the joining guest.
        active.world.loadAllSavedRegions(&active.vfs) catch |err| {
            std.log.warn("cubyz p2p welcome regions: {s}", .{@errorName(err)});
        };
        guest.chunks_to_send.clearRetainingCapacity();
        active.world.listChangedChunks(app_state.allocator, &guest.chunks_to_send) catch |err| {
            std.log.warn("cubyz p2p welcome chunks: {s}", .{@errorName(err)});
        };
    }

    /// Takes over what the host of this world tells of its camp.
    fn followHostsCamp(app_state: *AppState, camp: []const u8) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        app_state.bc.followHost(camp, phys_world, &active.assets.items_reg) catch |err| {
            std.log.warn("cubyz camp of the host refused: {s}", .{@errorName(err)});
        };
    }

    /// Guest-only flush: once locally dropped/pushed firewood or cooking food comes to rest on the
    /// guest's loaded terrain, send its final pose + overhead shelter to the host so remote campfires
    /// never float or stay un-sheltered when the host's chunks there are unloaded.
    fn flushGuestSettledCampBodies(app_state: *AppState) void {
        if (app_state.p2p.role != .guest or !app_state.p2p.welcome_received) {
            return;
        }
        const active: *const ServerSession = &(app_state.session orelse return);
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        for (app_state.bc.firewoods.items) |*wood| {
            if (!wood.needs_settle_report) {
                continue;
            }
            if (wood.phys_entity_id != 0 and !phys_world.liesStill(wood.phys_entity_id)) {
                continue;
            }
            var pos: [3]f64 = wood.world_pos;
            var rot: [4]f32 = wood.rot;
            if (wood.phys_entity_id != 0) {
                if (phys_world.findDynamicBodyPose(wood.phys_entity_id)) |pose| {
                    pos = pose.world_pos;
                    rot = pose.rot;
                }
            }
            const shelter: f32 = backcountry.computeOverheadShelter(&active.world, pos);
            wood.needs_settle_report = false;
            sendP2pBackcountryAction(app_state, .{
                .kind = .settle_wood,
                .thing_id = wood.wood_id,
                .arg_u32 = @min(roundi(u32, clamp(shelter, 0.0, 1.0) * 1000.0), 1000),
                .pos_f64 = pos,
                .turn_f32 = unitQuatOrIdentity(rot),
            });
        }
        for (app_state.bc.cooking_bodies.items) |*food| {
            if (!food.needs_settle_report) {
                continue;
            }
            if (food.phys_entity_id != 0 and !phys_world.liesStill(food.phys_entity_id)) {
                continue;
            }
            var pos: [3]f64 = food.world_pos;
            var rot: [4]f32 = food.rot;
            if (food.phys_entity_id != 0) {
                if (phys_world.findDynamicBodyPose(food.phys_entity_id)) |pose| {
                    pos = pose.world_pos;
                    rot = pose.rot;
                }
            }
            food.needs_settle_report = false;
            sendP2pBackcountryAction(app_state, .{
                .kind = .settle_food,
                .thing_id = food.cook_id,
                .pos_f64 = pos,
                .turn_f32 = unitQuatOrIdentity(rot),
            });
        }
    }

    /// Flush locally changed/spawned/removed `ThingStore` entries over Channel 1 (`things_delta`).
    fn flushP2pThingsDelta(app_state: *AppState) void {
        if (app_state.p2p.role == .none or app_state.p2p.session == null) {
            return;
        }
        if (app_state.p2p.role == .guest and !app_state.p2p.welcome_received) {
            return;
        }
        if (app_state.p2p.role == .host and app_state.p2p.playerCount() <= 1) {
            const cur: u64 = app_state.things_store.next_rev -| 1;
            app_state.p2p.things_sent_changed_rev = cur;
            app_state.p2p.things_sent_removed_rev = cur;
            return;
        }

        const sendBatch = struct {
            fn send(
                state: *AppState,
                recs: []const [net_protocol.p2p_thing_wire_bytes]u8,
                rems: []const u32,
            ) void {
                if (recs.len == 0 and rems.len == 0) {
                    return;
                }
                const pkt: []u8 = net_protocol.P2pThingsDelta.encode(state.allocator, 0, recs, rems) catch return;
                defer state.allocator.free(pkt);
                if (state.p2p.role == .host) {
                    state.p2p.broadcastCh1(pkt);
                } else {
                    _ = state.p2p.sendCh1Peer(state.p2p.authoritative_host_id, pkt);
                }
            }
        }.send;

        var rem_buf: [net_protocol.p2p_max_removed_per_delta]u32 = undefined;
        var rem_len: usize = 0;
        var max_rem_rev: u64 = app_state.p2p.things_sent_removed_rev;
        for (app_state.things_store.removed_log) |rec| {
            if (rec.id != things.invalid_id and rec.rev > app_state.p2p.things_sent_removed_rev) {
                if (rec.rev > max_rem_rev) {
                    max_rem_rev = rec.rev;
                }
                if (rem_len < rem_buf.len) {
                    rem_buf[rem_len] = rec.id;
                    rem_len += 1;
                } else {
                    sendBatch(app_state, &.{}, rem_buf[0..rem_len]);
                    rem_len = 0;
                    rem_buf[0] = rec.id;
                    rem_len = 1;
                }
            }
        }
        app_state.p2p.things_sent_removed_rev = max_rem_rev;

        var rec_buf: [net_protocol.p2p_max_things_per_delta][net_protocol.p2p_thing_wire_bytes]u8 = undefined;
        var rec_len: usize = 0;
        var max_chg_rev: u64 = app_state.p2p.things_sent_changed_rev;
        for (app_state.things_store.items.items) |*t| {
            if (t.changed_rev > app_state.p2p.things_sent_changed_rev) {
                if (t.changed_rev > max_chg_rev) {
                    max_chg_rev = t.changed_rev;
                }
                rec_buf[rec_len] = things.encodeThing(t);
                rec_len += 1;
                if (rec_len == rec_buf.len) {
                    sendBatch(app_state, rec_buf[0..rec_len], rem_buf[0..rem_len]);
                    rec_len = 0;
                    rem_len = 0;
                }
            }
        }
        app_state.p2p.things_sent_changed_rev = max_chg_rev;
        if (rec_len > 0 or rem_len > 0) {
            sendBatch(app_state, rec_buf[0..rec_len], rem_buf[0..rem_len]);
        }
    }

    /// Stream smooth 15 Hz Channel 0 poses for locally moved or carried `Thing`s (`thing_poses`).
    fn flushP2pThingPoses(app_state: *AppState, sess: *z.net.Session) void {
        if (app_state.p2p.role == .host and app_state.p2p.playerCount() <= 1) {
            app_state.p2p.things_sent_moved_rev = app_state.things_store.next_rev -| 1;
            return;
        }
        var poses: net_protocol.P2pThingPoses = .{ .seq = app_state.p2p.out_thing_pose_seq };
        var max_moved: u64 = app_state.p2p.things_sent_moved_rev;
        for (app_state.things_store.items.items) |*t| {
            if (t.moved_rev > app_state.p2p.things_sent_moved_rev and t.mover == app_state.p2p.my_hiker_index) {
                if (t.moved_rev > max_moved) {
                    max_moved = t.moved_rev;
                }
                if (poses.count < net_protocol.p2p_max_thing_poses) {
                    poses.entries[poses.count] = .{
                        .thing_id = t.id,
                        .place = t.place,
                        .turn = unitQuatOrIdentity(t.turn),
                    };
                    poses.count += 1;
                }
            }
        }
        app_state.p2p.things_sent_moved_rev = max_moved;
        if (poses.count == 0) {
            return;
        }
        app_state.p2p.out_thing_pose_seq +%= 1;
        const bytes: []u8 = poses.encode(app_state.allocator) catch return;
        defer app_state.allocator.free(bytes);
        if (app_state.p2p.role == .host) {
            sess.broadcast(0, bytes);
        } else if (app_state.p2p.authoritative_host_id != 0 and app_state.p2p.welcome_received) {
            sess.sendTo(app_state.p2p.authoritative_host_id, 0, bytes);
        }
    }

    /// Ends the attempt to join a friend's world, and says why.
    fn giveUpJoining(app_state: *AppState, why: net_protocol.JoinWait.Stage) void {
        var words: [128]u8 = undefined;
        const line: []const u8 = bufPrint(&words, "#ff9c54{s}: {s}##", .{
            app_state.p2p.codeSlice(),
            why.text(),
        }) catch why.text();
        app_state.ui_state.pushToast(line, .{ .r = 240, .g = 128, .b = 64, .a = 255 });
        app_state.p2p.stop(app_state.allocator);
        app_state.p2p.setStatus(why.text());
    }

    /// The friends in this world, as `player_names` asks for them. The discovery server numbers whoever comes to it
    /// upward, so a lower number was here before; the host was here before all guests.
    fn friendsByName(
        app_state: *const AppState,
        room: *[entities_fx.max_remote_hikers]player_names.Friend,
    ) []const player_names.Friend {
        const my_id: u32 = if (app_state.p2p.session) |sess| sess.myId() else 0;
        const host_id: u32 = app_state.p2p.authoritative_host_id;
        var count: usize = 0;
        for (&app_state.fx.remote_hikers) |*friend| {
            if (friend.active) {
                room[count] = .{
                    .name = friend.nameSlice(),
                    .was_first = friend.peer_id == host_id or friend.peer_id < my_id,
                };
                count += 1;
            }
        }
        return room[0..count];
    }

    /// Gives this guest another name when somebody who was here before has the same. For this visit only: next time the
    /// player has the old one again.
    fn keepNamesApart(app_state: *AppState) void {
        const mine: *player_names.PlayerName = &app_state.ui_state.player_name;
        const before: []const u8 = mine.given;
        var room: [entities_fx.max_remote_hikers]player_names.Friend = undefined;
        if (!mine.makeWay(friendsByName(app_state, &room))) {
            return;
        }
        var words: [96]u8 = undefined;
        const line: []const u8 = bufPrint(&words, "#ffd264{s} is taken: you are {s}.##", .{ before, mine.given }) catch
            mine.given;
        app_state.ui_state.pushToast(line, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
    }

    /// Keeps the player's name for the next time.
    fn keepName(app_state: *const AppState) void {
        z.saveValue(player_name_key, app_state.ui_state.player_name.text());
    }

    /// Calls the player as last time, or by a name from the list the first time.
    fn takeKeptName(app_state: *AppState) void {
        const mine: *player_names.PlayerName = &app_state.ui_state.player_name;
        mine.set(player_names.pick(@bitCast(z.epochMillis())));
        var room: [player_names.longest_name]u8 = undefined;
        if (z.loadValue(player_name_key, &room)) |kept| {
            mine.set(kept);
        } else {
            keepName(app_state);
        }
    }

    /// The names of the friends whom the player looks at, and where they stand on a screen of `screen` logical pixels.
    fn labelFriends(
        app_state: *const AppState,
        phys_world: *const physics.VoxelPhysicsWorld,
        screen: Vec2,
        room: *[entities_fx.max_remote_hikers]player_names.Label,
    ) []const player_names.Label {
        const eye: player_names.Eye = .{
            .position = if (app_state.camera_frame) |cam_frame|
                cam_frame.eye_world
            else
                phys_world.eyePositionWorldF64(),
            .forward = if (app_state.camera_frame) |cam_frame|
                cam_frame.look_dir
            else
                phys_world.lookForward(),
            .fov_y_rad = physics.verticalFov(app_state.ui_state.settings.fov_degrees, screen[0] / screen[1]),
            .screen = screen,
        };
        var count: usize = 0;
        for (&app_state.fx.remote_hikers) |*friend| {
            if (!friend.active) {
                continue;
            }
            if (player_names.labelFor(eye, friend.nameSlice(), friend.headTop())) |label| {
                room[count] = label;
                count += 1;
            }
        }
        return room[0..count];
    }

    fn isSessionCreative(app_state: *const AppState) bool {
        const active: *const ServerSession = &(app_state.session orelse return true);
        if (active.world.players.items.len == 0) {
            return true;
        }
        return active.world.players.items[0].gamemode == .creative;
    }

    fn currentCapabilities(app_state: *const AppState) quests.Capabilities {
        return app_state.quests.capabilities(isSessionCreative(app_state));
    }

    /// Record a milestone fact locally and notify the host when playing as a P2P guest (D5=A).
    fn noteQuestFact(app_state: *AppState, fact: quests.Fact) void {
        if (!app_state.quests.noteFact(fact)) {
            return;
        }
        if (app_state.p2p.role == .guest and app_state.p2p.welcome_received and
            app_state.p2p.authoritative_host_id != 0)
        {
            if (net_protocol.encodeP2pQuestFactGuest(app_state.allocator, @backingInt(fact))) |pkt| {
                defer app_state.allocator.free(pkt);
                _ = app_state.p2p.sendCh1Peer(app_state.p2p.authoritative_host_id, pkt);
            } else |_| {}
        }
    }

    /// Broadcast host-authoritative quest/stage/cutscene state to one guest or all guests over Channel 1 (D5=A).
    fn broadcastP2pQuestSync(
        app_state: *AppState,
        event: quests.SpecialEventId,
        target_peer: ?u32,
    ) void {
        if (app_state.p2p.role != .host) {
            return;
        }
        var raw_buf: [quests.p2p_sync_bytes]u8 = undefined;
        const payload: []const u8 = app_state.quests.encodeP2pSync(event, &raw_buf) catch return;
        const pkt: []u8 = net_protocol.encodeP2pQuestSyncHost(app_state.allocator, payload) catch return;
        defer app_state.allocator.free(pkt);
        if (target_peer) |peer_id| {
            _ = app_state.p2p.sendCh1Peer(peer_id, pkt);
        } else {
            app_state.p2p.broadcastCh1(pkt);
        }
    }

    fn ensureItemCount(
        inventory: *items.Inventory,
        item_registry: *const items.ItemRegistry,
        item_id: items.ItemId,
        min_count: u16,
    ) void {
        const have: u32 = inventory.countBaseItem(item_id);
        if (have < min_count) {
            const add_n: u16 = @intCast(min_count - have);
            _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(item_id, add_n));
        }
    }

    /// Equip camp gear progressively as the scripted first-hour tutorial unlocks each survival craft (D3).
    fn grantQuestKitTier(app_state: *AppState, tier: u8) void {
        if (tier == 0 or isSessionCreative(app_state)) {
            return;
        }
        const active: *ServerSession = &(app_state.session orelse return);
        if (active.world.players.items.len == 0) {
            return;
        }
        const inv: *items.Inventory = active.world.inventories.get(active.world.players.items[0].inventory_id) orelse
            return;
        const reg: *const items.ItemRegistry = &active.assets.items_reg;
        const bi: items.BuiltInItems = reg.built_ins;
        if (tier >= 1) {
            ensureItemCount(inv, reg, bi.machete, 1);
            ensureItemCount(inv, reg, bi.brass_compass, 1);
        }
        if (tier >= 2) {
            ensureItemCount(inv, reg, bi.matches, 24);
            ensureItemCount(inv, reg, bi.firewood_twig, 4);
            ensureItemCount(inv, reg, bi.firewood_branch, 2);
            ensureItemCount(inv, reg, bi.raw_rabbit, 1);
            ensureItemCount(inv, reg, bi.raw_trout, 1);
        }
        if (tier >= 3) {
            var has_tool: bool = false;
            for (inv.slots) |slot| {
                if (slot.payload == .procedural_tool) {
                    has_tool = true;
                    break;
                }
            }
            if (!has_tool) {
                const pickaxe: items.ProceduralTool = reg.forgeTool(0xC0B12, bi.iron_ingot, bi.stick, bi.stick);
                _ = inv.insertStack(reg, items.ItemStack.fromTool(pickaxe));
            }
            ensureItemCount(inv, reg, bi.oak_planks, 24);
            ensureItemCount(inv, reg, bi.oak_log, 12);
            ensureItemCount(inv, reg, bi.stone, 24);
        }
        if (tier >= 4) {
            ensureItemCount(inv, reg, bi.trail_flag, 12);
            ensureItemCount(inv, reg, bi.river_stone, 6);
            ensureItemCount(inv, reg, bi.fish_trap, 1);
            ensureItemCount(inv, reg, bi.plant_fiber, 4);
        }
    }

    fn buildEventContext(app_state: *const AppState) cutscenes.EventContext {
        const player_pos: [3]f64 = if (app_state.phys_world) |*pw|
            pw.worldPositionF64()
        else
            .{ app_state.quests.clearing_xy[0], app_state.quests.clearing_xy[1], _f64(app_state.quests.clearing_z) };
        const player_yaw: f32 = if (app_state.phys_world) |*pw| pw.yaw_rad else 0.0;
        return .{
            .player_pos = player_pos,
            .player_yaw = player_yaw,
            .clearing_pos = .{
                app_state.quests.clearing_xy[0],
                app_state.quests.clearing_xy[1],
                _f64(app_state.quests.clearing_z),
            },
            .goal_pos = .{
                app_state.quests.goal_anchor.pos_xy[0],
                app_state.quests.goal_anchor.pos_xy[1],
                _f64(app_state.quests.goal_anchor.summit_z),
            },
            .goal_valid = app_state.quests.goal_anchor.valid,
        };
    }

    fn triggerSpecialEvent(
        app_state: *AppState,
        frame: *z.Frame,
        event: quests.SpecialEventId,
    ) void {
        if (event == .none) {
            return;
        }
        const vol: f32 = clamp(
            app_state.ui_state.settings.master_volume * app_state.ui_state.settings.music_volume,
            0.0,
            1.0,
        );
        var native_io_box: Io.Threaded = .init_single_threaded;
        const host_io: ?Io = if (comptime z.host.kind == .web) null else native_io_box.io();
        app_state.director.start(
            app_state.allocator,
            host_io,
            &app_state.voxel_audio.audio,
            frame.audio_device,
            event,
            buildEventContext(app_state),
            vol,
        );
    }

    const ProjectedMarker = struct {
        pos: [2]f32,
        clamped: bool,
    };

    /// Project a 3D objective marker into screen space, clamping smoothly to the viewport edge when looking away.
    fn projectQuestMarker(
        app_state: *const AppState,
        phys_world: *const physics.VoxelPhysicsWorld,
        screen: Vec2,
        marker: quests.ObjectiveMarker,
    ) ProjectedMarker {
        const eye_pos: [3]f64 = if (app_state.camera_frame) |cam| cam.eye_world else phys_world.eyePositionWorldF64();
        const forward: Vec3 = if (app_state.camera_frame) |cam| cam.look_dir else phys_world.lookForward();
        const right: Vec3 = normalize(Vec3{ forward[1], -forward[0], 0.0 });
        const up: Vec3 = .{
            right[1] * forward[2],
            -right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        };
        const away: Vec3 = .{
            _f32(marker.world_pos[0] - eye_pos[0]),
            _f32(marker.world_pos[1] - eye_pos[1]),
            _f32(marker.world_pos[2] - eye_pos[2]),
        };
        const depth: f32 = dot(away, forward);
        const rx: f32 = dot(away, right);
        const ry: f32 = -dot(away, up);
        const half_w: f32 = screen[0] * 0.5;
        const half_h: f32 = screen[1] * 0.5;
        const margin: f32 = 38.0;
        const aspect: f32 = screen[0] / @max(screen[1], 1.0);
        const fov_y: f32 = physics.verticalFov(app_state.ui_state.settings.fov_degrees, aspect);
        if (depth >= 0.25) {
            const px_per_m: f32 = half_h / (depth * tanRad(0.5 * fov_y));
            const sx: f32 = half_w + rx * px_per_m;
            const sy: f32 = half_h + ry * px_per_m;
            if (sx >= margin and sx <= screen[0] - margin and sy >= margin and sy <= screen[1] - margin) {
                return .{ .pos = .{ sx, sy }, .clamped = false };
            }
        }
        // Behind camera or offscreen: project direction onto viewport border.
        const dir_len: f32 = @max(sqrt(rx * rx + ry * ry), 0.001);
        const ux: f32 = rx / dir_len;
        const uy: f32 = if (depth < 0.0) @max(ry / dir_len, 0.25) else ry / dir_len;
        const max_x: f32 = @max(half_w - margin, 16.0);
        const max_y: f32 = @max(half_h - margin, 16.0);
        const scale_x: f32 = if (@abs(ux) > 0.001) max_x / @abs(ux) else 1e6;
        const scale_y: f32 = if (@abs(uy) > 0.001) max_y / @abs(uy) else 1e6;
        const s: f32 = @min(scale_x, scale_y);
        return .{
            .pos = .{
                clamp(half_w + ux * s, margin, screen[0] - margin),
                clamp(half_h + uy * s, margin, screen[1] - margin),
            },
            .clamped = true,
        };
    }

    fn stepQuestStateForFrame(
        app_state: *AppState,
        frame: *z.Frame,
        delta_seconds: f32,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        app_state.quests.hints_enabled = app_state.ui_state.settings.show_tutorial_hints;
        if (app_state.quest_rim_whisper_s > 0.0) {
            app_state.quest_rim_whisper_s = @max(0.0, app_state.quest_rim_whisper_s - delta_seconds);
        }

        // Observe passive completions from UI crafting, held cooking, and backpack open.
        if (app_state.ui_state.screen == .inventory) {
            noteQuestFact(app_state, .opened_pack);
        }
        if (app_state.ui_state.crafted_count > app_state.last_crafted_count) {
            app_state.last_crafted_count = app_state.ui_state.crafted_count;
            noteQuestFact(app_state, .crafted_recipe);
        }
        if (app_state.bc.held_cook_completions > app_state.last_cook_completions) {
            app_state.last_cook_completions = app_state.bc.held_cook_completions;
            noteQuestFact(app_state, .cooked_food);
        }

        // Advance QuestState at 4 Hz (smooth display timers use full step delta).
        app_state.quest_step_accum_s += delta_seconds;
        if (app_state.quest_step_accum_s < 0.25) {
            return;
        }
        const step_dt: f32 = app_state.quest_step_accum_s;
        app_state.quest_step_accum_s = 0.0;

        const world_pos: [3]f64 = phys_world.worldPositionF64();
        const chest_pos: [3]f64 = .{ world_pos[0], world_pos[1], world_pos[2] + 1.1 };
        const shelter_val: f32 = backcountry.computeOverheadShelter(&active.world, chest_pos);
        if (shelter_val >= 0.80) {
            noteQuestFact(app_state, .entered_solid_shelter);
        }

        const clock: backcountry.BackcountryClock =
            backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
        const is_night: bool = clock.is_night;
        const is_golden: bool = clock.ticks_in_day >= 15600 and clock.ticks_in_day < 18000;
        const near_water: bool = phys_world.in_water or app_state.world_renderer.stream_fluid.activeAudioBoost() > 0.08;
        const sample: quests.WorldSample = .{
            .player_pos = world_pos,
            .day_number = clock.day_number,
            .is_golden_hour = is_golden,
            .is_night = is_night,
            .is_raining = app_state.bc.rain_intensity > 0.15,
            .is_cold = app_state.bc.vitals.needs.cold.isShown(),
            .is_hungry = app_state.bc.vitals.needs.hunger.isShown(),
            .has_lit_fire_near = app_state.bc.vitals.fire_warmth > 0.08,
            .is_near_shallow_water = near_water,
            .sees_rabbit_tracks = app_state.targeted_trace != null,
            .is_creative = isSessionCreative(app_state),
            .cutscene_active = app_state.director.isBlocking(),
            .is_co_op_guest = app_state.p2p.role == .guest and app_state.p2p.welcome_received,
        };
        const outcome: quests.StepOutcome = app_state.quests.step(sample, step_dt);
        if (outcome.grant_kit_tier > 0) {
            grantQuestKitTier(app_state, outcome.grant_kit_tier);
        }
        if (outcome.trigger_event != .none) {
            triggerSpecialEvent(app_state, frame, outcome.trigger_event);
        }
        if (outcome.sync_needed or outcome.stage_changed or outcome.trigger_event != .none) {
            broadcastP2pQuestSync(app_state, outcome.trigger_event, null);
        }
    }

    fn handleQuestSlashCommand(
        app_state: *AppState,
        frame: *z.Frame,
        raw_cmd: []const u8,
    ) void {
        var reply_buf: [160]u8 = undefined;
        var reply: []const u8 = "Usage: /quest | /stage <0..4> | /cutscene <1..4>";
        if (eql(u8, raw_cmd, "/quest")) {
            const beat_name: []const u8 = if (app_state.quests.active_beat) |b| @tagName(b) else "quiet";
            const dist_m: f32 = if (app_state.phys_world) |*pw| blk: {
                const pos: [3]f64 = pw.worldPositionF64();
                break :blk app_state.quests.goal_anchor.horizontalDistanceM(.{ pos[0], pos[1] });
            } else 0.0;
            reply = bufPrint(
                &reply_buf,
                "Stage {d} ({s}) | beat={s} | t={d:.0}s | goal={d:.0}m",
                .{
                    @backingInt(app_state.quests.stage),
                    @tagName(app_state.quests.stage),
                    beat_name,
                    app_state.quests.play_time_s,
                    dist_m,
                },
            ) catch "Quest state";
        } else if (startsWith(u8, raw_cmd, "/stage ")) {
            const arg: []const u8 = trim(u8, raw_cmd["/stage ".len..], " \t\r\n");
            if (parseInt(u8, arg, 10)) |stage_num| {
                if (std.enums.fromInt(quests.TutorialStage, stage_num)) |st| {
                    app_state.quests.stage = st;
                    app_state.quests.active_beat = null;
                    app_state.quests.phase = .quiet;
                    app_state.quests.quiet_timer_s = 0.0;
                    const kit_tier: u8 = @min(stage_num, 4);
                    if (kit_tier > app_state.quests.granted_kit_tier) {
                        app_state.quests.granted_kit_tier = kit_tier;
                        grantQuestKitTier(app_state, kit_tier);
                    }
                    broadcastP2pQuestSync(app_state, .none, null);
                    reply = bufPrint(&reply_buf, "Quest stage set to {d} ({s})", .{
                        stage_num,
                        @tagName(st),
                    }) catch "Stage updated";
                }
            } else |_| {}
        } else if (startsWith(u8, raw_cmd, "/cutscene ")) {
            const arg: []const u8 = trim(u8, raw_cmd["/cutscene ".len..], " \t\r\n");
            if (parseInt(u16, arg, 10)) |ev_num| {
                const ev: quests.SpecialEventId = .fromU16(ev_num);
                if (ev != .none) {
                    triggerSpecialEvent(app_state, frame, ev);
                    broadcastP2pQuestSync(app_state, ev, null);
                    reply = bufPrint(&reply_buf, "Triggered cutscene {d} ({s})", .{
                        ev_num,
                        @tagName(ev),
                    }) catch "Cutscene triggered";
                }
            } else |_| {}
        }
        var chat_buf: [192]u8 = undefined;
        const formatted: []const u8 = bufPrint(&chat_buf, "#7cd6ff[Quest]## {s}", .{reply}) catch reply;
        app_state.ui_state.pushChat(formatted);
        app_state.ui_state.pushToast(reply, .{ .r = 104, .g = 186, .b = 248, .a = 255 });
    }

    /// Drive the 16-player `.star` P2P session each frame (`z.net.Session.poll`), enforcing the
    /// Ghost-Room Guard, clean no-host-migration teardown, `<= 8 KiB` Channel 1 reassembly, paced
    /// chunk streaming (`2 chunks/tick/guest`), 15 Hz coalesced Channel 0 snapshots, `ThingStore` &
    /// `RabbitWorld` delta replication, and adaptive authoritative camp synchronization.
    fn pollP2pCoop(frame: *z.Frame, app_state: *AppState, delta_seconds: f32) void {
        if (app_state.p2p.role == .none) {
            return;
        }
        const sess: *z.net.Session = app_state.p2p.session orelse {
            app_state.p2p.role = .none;
            return;
        };

        const is_waiting: bool = if (app_state.p2p.role == .guest) !app_state.p2p.welcome_received else !sess.isReady();
        if (is_waiting) {
            const stage: net_protocol.JoinWait.Stage = app_state.p2p.join_wait.step(delta_seconds, sess.isReady());
            // A host goes on asking.
            if (app_state.p2p.role == .guest and stage == .no_server) {
                giveUpJoining(app_state, stage);
                return;
            }
            app_state.p2p.setStatus(stage.text());
        }

        if (app_state.p2p.role == .guest and app_state.p2p.welcome_received and
            app_state.p2p.actions_sent != app_state.p2p.last_camp_heard)
        {
            app_state.p2p.pending_action_age_sec += delta_seconds;
        }

        while (sess.poll(app_state.ws_recv_buf)) |ev| {
            switch (ev) {
                .joined_as => |my_id| {
                    if (app_state.p2p.role == .host) {
                        app_state.p2p.authoritative_host_id = my_id;
                        app_state.p2p.join_wait = .{};
                        app_state.p2p.setStatus("Hosting (ready)");
                        var words: [128]u8 = undefined;
                        const line: []const u8 = bufPrint(
                            &words,
                            "#78e09aHosting Co-op:## #ffd264{s}## (copied -- up to 16 hikers)",
                            .{app_state.p2p.codeSlice()},
                        ) catch "Hosting Co-op world";
                        app_state.ui_state.pushToast(line, .{ .r = 96, .g = 216, .b = 136, .a = 255 });
                    }
                },
                .host_changed => |hid| {
                    if (app_state.p2p.role == .guest) {
                        // Ghost-Room Guard: if the room was empty, signaling pinned us as host!
                        if (hid == sess.myId() and hid != 0) {
                            giveUpJoining(app_state, .no_host);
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
                .room_taken => hostUnderNewCode(app_state, sess),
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
                            } else {
                                resyncGuestAfterFailover(app_state, guest);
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
                        var left_hiker_index: u16 = 0;
                        var left_pos: [3]f64 = .{ 0.0, 0.0, 0.0 };
                        for (app_state.p2p.guests) |g| {
                            if (g.active and g.peer_id == pid) {
                                left_hiker_index = g.hiker_index;
                                left_pos = g.pose.world_pos;
                                break;
                            }
                        }
                        app_state.p2p.removeGuest(app_state.allocator, pid);
                        app_state.fx.removeRemoteHiker(pid);
                        if (left_hiker_index != 0) {
                            const now_tick: u64 = if (app_state.session) |*act| act.world.world_time_ticks else 0;
                            const pw_opt: ?*physics.VoxelPhysicsWorld = if (app_state.phys_world) |*pw| pw else null;
                            _ = app_state.things_store.releaseHikerThings(pw_opt, left_hiker_index, left_pos, now_tick);
                        }
                    } else if (app_state.p2p.role == .guest and pid == app_state.p2p.authoritative_host_id) {
                        // The host is gone - or our own line to the server broke, which ends the session as well, and
                        // the friend's world is still there. The code stands in the box: one click leads back in.
                        const has_line_broken: bool = !sess.isReady();
                        z.enableCursor(frame.input);
                        app_state.p2p.stop(app_state.allocator);
                        app_state.p2p.setStatus(if (has_line_broken)
                            "Your line to the server broke. Join again"
                        else
                            "Your friend closed the world, or lost the line");
                        tearDownActiveWorld(app_state);
                        app_state.ui_state.active_world_index = null;
                        app_state.ui_state.screen = .join_dialog;
                        app_state.ui_state.pushToast("#ff9c54You are out of your friend's world.##", .{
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
                        if (msg.bytes.len == 0) {
                            continue;
                        }
                        const ch0_tag: u8 = msg.bytes[0];
                        if (ch0_tag == @backingInt(net_protocol.P2pPacketKind.thing_poses)) {
                            if (net_protocol.P2pThingPoses.decode(msg.bytes)) |tp| {
                                const now_tick: u64 = if (app_state.session) |*act| act.world.world_time_ticks else 0;
                                const pw_opt: ?*physics.VoxelPhysicsWorld =
                                    if (app_state.phys_world) |*pw| pw else null;
                                if (app_state.p2p.role == .host) {
                                    if (app_state.p2p.findOrAddGuest(msg.peer)) |guest| {
                                        if (!guest.has_thing_pose_seq or
                                            net_protocol.isNewerSeq(tp.seq, guest.last_thing_pose_seq))
                                        {
                                            guest.last_thing_pose_seq = tp.seq;
                                            guest.has_thing_pose_seq = true;
                                            for (tp.entries[0..tp.count]) |entry| {
                                                _ = app_state.things_store.applyPoseFromNetwork(
                                                    pw_opt,
                                                    entry.thing_id,
                                                    entry.place,
                                                    entry.turn,
                                                    now_tick,
                                                );
                                            }
                                            for (app_state.p2p.guests) |other| {
                                                if (other.active and other.welcomed and other.peer_id != msg.peer) {
                                                    sess.sendTo(other.peer_id, 0, msg.bytes);
                                                }
                                            }
                                        }
                                    }
                                } else if (app_state.p2p.role == .guest and
                                    msg.peer == app_state.p2p.authoritative_host_id and
                                    app_state.p2p.welcome_received)
                                {
                                    if (!app_state.p2p.has_host_thing_pose_seq or
                                        net_protocol.isNewerSeq(tp.seq, app_state.p2p.last_host_thing_pose_seq))
                                    {
                                        app_state.p2p.last_host_thing_pose_seq = tp.seq;
                                        app_state.p2p.has_host_thing_pose_seq = true;
                                        for (tp.entries[0..tp.count]) |entry| {
                                            if (app_state.hold.isHolding() and
                                                app_state.hold.thing_id == entry.thing_id)
                                            {
                                                continue;
                                            }
                                            _ = app_state.things_store.applyPoseFromNetwork(
                                                pw_opt,
                                                entry.thing_id,
                                                entry.place,
                                                entry.turn,
                                                now_tick,
                                            );
                                        }
                                    }
                                }
                            } else |_| {}
                        } else if (app_state.p2p.role == .host) {
                            if (net_protocol.P2pGuestPose.decode(msg.bytes)) |pose| {
                                if (app_state.p2p.findOrAddGuest(msg.peer)) |guest| {
                                    if (!guest.has_pose_seq or net_protocol.isNewerSeq(pose.seq, guest.last_pose_seq)) {
                                        guest.last_pose_seq = pose.seq;
                                        guest.has_pose_seq = true;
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
                                }
                            } else |_| {}
                        } else if (app_state.p2p.role == .guest and msg.peer == app_state.p2p.authoritative_host_id) {
                            if (net_protocol.P2pHostSnapshot.decode(msg.bytes)) |snap| {
                                if (app_state.p2p.has_host_snap_seq and
                                    !net_protocol.isNewerSeq(snap.seq, app_state.p2p.last_host_snap_seq))
                                {
                                    continue;
                                }
                                app_state.p2p.last_host_snap_seq = snap.seq;
                                app_state.p2p.has_host_snap_seq = true;
                                app_state.p2p.last_snapshot_hiker_count = snap.hiker_count;
                                if (app_state.session) |*active| {
                                    active.world.world_time_ticks = snap.world_time_ticks;
                                }
                                const w_kind: backcountry.WeatherKind =
                                    fromInt(backcountry.WeatherKind, snap.weather_kind) orelse .bluebird;
                                const w_target: backcountry.WeatherKind =
                                    fromInt(backcountry.WeatherKind, snap.weather_target_kind) orelse w_kind;
                                app_state.bc.weather.kind = w_kind;
                                app_state.bc.weather.target_kind = w_target;
                                app_state.bc.weather.transition_t = clamp(snap.weather_transition_t, 0.0, 1.0);
                                app_state.bc.wind_speed = snap.wind_speed;
                                app_state.bc.weather.wind_angle_rad = snap.wind_angle_rad;
                                if (app_state.phys_world) |*pw| {
                                    const cur_precip: f32 = w_kind.precipTarget();
                                    const nxt_precip: f32 = w_target.precipTarget();
                                    const t: f32 = app_state.bc.weather.transition_t;
                                    const precip: f32 = cur_precip + (nxt_precip - cur_precip) * t;
                                    const high: bool = pw.worldPositionF64()[2] > 62.0;
                                    const snow_mode: bool = high or
                                        w_kind == .alpine_snow or
                                        (w_target == .alpine_snow and t > 0.5);
                                    app_state.bc.rain_intensity = if (snow_mode) 0.0 else precip;
                                    app_state.bc.weather.snow_intensity = if (snow_mode) precip else 0.0;
                                }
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
                                if (app_state.p2p.welcome_received) {
                                    keepNamesApart(app_state);
                                }
                                if (app_state.phys_world) |*pw| {
                                    var bi: usize = 0;
                                    while (bi < snap.body_count) : (bi += 1) {
                                        const b: net_protocol.P2pBodySnapshot = snap.bodies[bi];
                                        if (b.kind == 0) {
                                            if (app_state.bc.findWoodById(b.body_id)) |wood| {
                                                if (!wood.needs_settle_report) {
                                                    wood.world_pos = b.world_pos;
                                                    wood.rot = b.rot;
                                                    if (wood.phys_entity_id != 0) {
                                                        pw.putBodyAt(wood.phys_entity_id, b.world_pos, b.rot, 0.05);
                                                    }
                                                }
                                            }
                                        } else if (b.kind == 1) {
                                            for (app_state.bc.cooking_bodies.items) |*food| {
                                                if (food.cook_id == b.body_id) {
                                                    if (!food.needs_settle_report) {
                                                        food.world_pos = b.world_pos;
                                                        food.rot = b.rot;
                                                        if (food.phys_entity_id != 0) {
                                                            pw.putBodyAt(food.phys_entity_id, b.world_pos, b.rot, 0.05);
                                                        }
                                                    }
                                                    break;
                                                }
                                            }
                                        } else if (b.kind == 2 and b.body_id != 0) {
                                            for (pw.dynamic_bodies.items) |entry| {
                                                if (entry.net_id == b.body_id) {
                                                    pw.putBodyAt(entry.entity_id, b.world_pos, b.rot, 0.05);
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (app_state.p2p.welcome_received) {
                                    const RemoteRab = rabbits.RabbitWorld.RemoteLiveRabbit;
                                    var rab_buf: [net_protocol.p2p_max_snapshot_rabbits]RemoteRab = undefined;
                                    var r_len: usize = 0;
                                    for (snap.rabbits[0..snap.rabbit_count]) |rb| {
                                        const mode: rabbits.RabbitMode =
                                            fromInt(rabbits.RabbitMode, rb.mode) orelse .runway_loop;
                                        rab_buf[r_len] = .{
                                            .territory_id = rb.rabbit_id,
                                            .pos = rb.pos,
                                            .yaw_rad = rb.yaw_rad,
                                            .mode = mode,
                                        };
                                        r_len += 1;
                                    }
                                    app_state.rabbit_world.syncRemoteLiveRabbits(rab_buf[0..r_len]) catch |err| {
                                        std.log.warn("cubyz p2p sync rabbits: {s}", .{@errorName(err)});
                                    };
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
                        const is_welcome: bool = tag_byte == @backingInt(net_protocol.P2pPacketKind.welcome_state);
                        // Until then a guest is in a world of its own, and nothing of this is meant for that one.
                        if (app_state.p2p.role == .guest and !app_state.p2p.welcome_received and !is_welcome) {
                            continue;
                        }
                        if (is_welcome and app_state.p2p.role == .guest) {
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
                                        w.spawn_pos,
                                    );
                                    // The host counts from here on too, also after a connection that was lost.
                                    const hiker_idx: u16 = @intCast((w.first_number >> 20) & 0x7ff);
                                    app_state.p2p.actions_sent = 0;
                                    app_state.p2p.last_camp_heard = 0;
                                    app_state.p2p.pending_action_age_sec = 0.0;
                                    app_state.p2p.my_hiker_index = hiker_idx;
                                    app_state.p2p.guest_first_number = w.first_number;
                                    app_state.p2p.has_host_snap_seq = false;
                                    app_state.p2p.has_host_thing_pose_seq = false;
                                    app_state.bc.numberThingsFrom(w.first_number);
                                    app_state.things_store.allow_eviction = false;
                                    app_state.things_store.local_hiker_id = hiker_idx;
                                    app_state.things_store.numberThingsFrom(w.first_number);
                                    app_state.p2p.numberDropsFrom(w.first_number);
                                    const cur_rev: u64 = app_state.things_store.next_rev -| 1;
                                    app_state.p2p.things_sent_changed_rev = cur_rev;
                                    app_state.p2p.things_sent_moved_rev = cur_rev;
                                    app_state.p2p.things_sent_removed_rev = cur_rev;
                                    app_state.rabbit_world.is_guest = true;
                                    followHostsCamp(app_state, w.camp);
                                } else |_| {}
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.block_edit)) {
                            if (net_protocol.decodeP2pBlockEdit(full)) |edit| {
                                if (app_state.p2p.role == .host and isSingleBlockEdit(edit)) {
                                    if (app_state.session) |*active| {
                                        active.world.ensureLoadedBox(&active.vfs, edit.box) catch |err| {
                                            std.log.warn("cubyz p2p preload edit chunks: {s}", .{@errorName(err)});
                                        };
                                        app_state.land.may_have_strays = true;
                                    }
                                    const changed: u32 = applyEdit(app_state, edit);
                                    if (changed > 0 and edit.kind == .take) {
                                        _ = app_state.bc.removeFlagsIn(edit.box);
                                    }
                                    if (app_state.session) |*active| {
                                        const p: [3]i32 = edit.box.low;
                                        const auth_block: voxel.Block =
                                            active.world.getLoadedBlock(p[0], p[1], p[2]) orelse .air;
                                        if (changed > 0) {
                                            sendP2pBlockOverride(app_state, p, auth_block, null);
                                        } else {
                                            sendP2pBlockOverride(app_state, p, auth_block, msg.peer);
                                        }
                                    }
                                } else {
                                    const changed: u32 = applyEdit(app_state, edit);
                                    if (changed > 0 and
                                        (edit.kind == .take or edit.kind == .clear or edit.kind == .fell))
                                    {
                                        if (app_state.session) |*active| {
                                            _ = app_state.bc.removeFlagsIn(active.world.reachOf(edit));
                                        }
                                    }
                                    if (app_state.p2p.role == .host and changed > 0) {
                                        app_state.p2p.relayCh1(full, msg.peer);
                                    }
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.block_override) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.P2pBlockOverride.decode(full)) |ov| {
                                applyP2pBlockOverride(app_state, ov);
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.chunk_sync) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.decodeP2pChunkSync(full)) |ck| {
                                takeChunkFromOthers(app_state, ck.pos, ck.compressed_voxels);
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.backcountry_action)) {
                            if (net_protocol.P2pBackcountryAction.decode(full)) |act| {
                                applyP2pBackcountryAction(app_state, msg.peer, act);
                                if (app_state.p2p.role == .host) {
                                    if (app_state.p2p.findOrAddGuest(msg.peer)) |guest| {
                                        guest.actions_heard = act.action_number;
                                    }
                                    app_state.p2p.relayCh1(full, msg.peer);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.backcountry_sync) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.P2pCampSync.decode(full)) |sync| {
                                const timed_out: bool = app_state.p2p.pending_action_age_sec >= 4.0;
                                if (sync.heard == app_state.p2p.actions_sent or timed_out) {
                                    if (timed_out) {
                                        app_state.p2p.actions_sent = sync.heard;
                                    }
                                    app_state.p2p.last_camp_heard = sync.heard;
                                    app_state.p2p.pending_action_age_sec = 0.0;
                                    followHostsCamp(app_state, sync.camp);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.things_delta)) {
                            if (net_protocol.P2pThingsDelta.decode(full)) |delta| {
                                const now_tick: u64 = if (app_state.session) |*act| act.world.world_time_ticks else 0;
                                const pw_opt: ?*physics.VoxelPhysicsWorld =
                                    if (app_state.phys_world) |*pw| pw else null;
                                if (app_state.p2p.role == .guest and
                                    (delta.flags & net_protocol.P2pThingsDelta.flag_reset) != 0)
                                {
                                    app_state.hold.clearLocalHold();
                                    app_state.things_store.clear(pw_opt);
                                    app_state.things_store.allow_eviction = false;
                                    app_state.things_store.local_hiker_id = app_state.p2p.my_hiker_index;
                                    app_state.things_store.numberThingsFrom(app_state.p2p.guest_first_number);
                                    const cur_rev: u64 = app_state.things_store.next_rev -| 1;
                                    app_state.p2p.things_sent_changed_rev = cur_rev;
                                    app_state.p2p.things_sent_moved_rev = cur_rev;
                                    app_state.p2p.things_sent_removed_rev = cur_rev;
                                }
                                const ThingRec = [net_protocol.p2p_thing_wire_bytes]u8;
                                var relay_recs: [net_protocol.p2p_max_things_per_delta]ThingRec = undefined;
                                var relay_rec_len: usize = 0;
                                var reject_recs: [net_protocol.p2p_max_things_per_delta]ThingRec = undefined;
                                var reject_rec_len: usize = 0;
                                var relay_rems: [net_protocol.p2p_max_removed_per_delta]u32 = undefined;
                                var relay_rem_len: usize = 0;

                                const force_auth: bool = app_state.p2p.role == .guest;
                                var ti: usize = 0;
                                while (ti < delta.thing_count) : (ti += 1) {
                                    const rec_ptr: *const ThingRec = delta.thingRecord(ti);
                                    const incoming: things.Thing = things.decodeThing(rec_ptr) orelse continue;
                                    const accepted: bool = app_state.things_store.applyFromNetwork(
                                        pw_opt,
                                        incoming,
                                        now_tick,
                                        force_auth,
                                    ) catch false;
                                    if (accepted) {
                                        if (app_state.hold.isHolding() and app_state.hold.thing_id == incoming.id) {
                                            const still_mine: bool = incoming.where == .on_hiker and
                                                incoming.where.on_hiker.hiker == app_state.p2p.my_hiker_index;
                                            if (!still_mine) {
                                                app_state.hold.clearLocalHold();
                                            }
                                        }
                                        if (app_state.p2p.role == .host and relay_rec_len < relay_recs.len) {
                                            relay_recs[relay_rec_len] = rec_ptr.*;
                                            relay_rec_len += 1;
                                        }
                                    } else if (app_state.p2p.role == .host and reject_rec_len < reject_recs.len) {
                                        if (app_state.things_store.get(incoming.id)) |winner| {
                                            reject_recs[reject_rec_len] = things.encodeThing(winner);
                                            reject_rec_len += 1;
                                        }
                                    }
                                }
                                var ri: usize = 0;
                                while (ri < delta.removed_count) : (ri += 1) {
                                    const rid: u32 = delta.removedId(ri);
                                    if (app_state.hold.isHolding() and app_state.hold.thing_id == rid) {
                                        app_state.hold.clearLocalHold();
                                    }
                                    if (app_state.things_store.removeFromNetwork(pw_opt, rid)) {
                                        if (app_state.p2p.role == .host and relay_rem_len < relay_rems.len) {
                                            relay_rems[relay_rem_len] = rid;
                                            relay_rem_len += 1;
                                        }
                                    }
                                }
                                if (app_state.p2p.role == .host) {
                                    if (relay_rec_len > 0 or relay_rem_len > 0) {
                                        if (net_protocol.P2pThingsDelta.encode(
                                            app_state.allocator,
                                            0,
                                            relay_recs[0..relay_rec_len],
                                            relay_rems[0..relay_rem_len],
                                        )) |rpkt| {
                                            defer app_state.allocator.free(rpkt);
                                            app_state.p2p.relayCh1(rpkt, msg.peer);
                                        } else |_| {}
                                    }
                                    if (reject_rec_len > 0) {
                                        if (net_protocol.P2pThingsDelta.encode(
                                            app_state.allocator,
                                            0,
                                            reject_recs[0..reject_rec_len],
                                            &.{},
                                        )) |cpkt| {
                                            defer app_state.allocator.free(cpkt);
                                            _ = app_state.p2p.sendCh1Peer(msg.peer, cpkt);
                                        } else |_| {}
                                    }
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.rabbits_sync) and
                            app_state.p2p.role == .guest)
                        {
                            if (net_protocol.decodeP2pRabbitsSync(full)) |rbin| {
                                rabbits.applyHostSync(rbin, &app_state.rabbit_world) catch |err| {
                                    std.log.warn("cubyz rabbits_sync refused: {s}", .{@errorName(err)});
                                };
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.rabbit_action) and
                            app_state.p2p.role == .host)
                        {
                            if (net_protocol.P2pRabbitAction.decode(full)) |ract| {
                                const pw_opt: ?*physics.VoxelPhysicsWorld =
                                    if (app_state.phys_world) |*pw| pw else null;
                                switch (ract.kind) {
                                    .build_snare => {
                                        if (app_state.session) |*active| {
                                            _ = app_state.rabbit_world.applyRemoteBuildSnare(
                                                &active.world.terrain_generator,
                                                ract.snare_thing_id,
                                                ract.pos_f64,
                                                ract.yaw_f32,
                                            ) catch false;
                                        }
                                    },
                                    .dismantle_snare => {
                                        if (!app_state.rabbit_world.applyRemoteDismantleSnare(ract.snare_thing_id)) {
                                            if (ract.spawned_id_0 != things.invalid_id) {
                                                _ = app_state.things_store.remove(pw_opt, ract.spawned_id_0);
                                            }
                                            if (ract.spawned_id_1 != things.invalid_id) {
                                                _ = app_state.things_store.remove(pw_opt, ract.spawned_id_1);
                                            }
                                            if (app_state.rabbit_world.findSnareByThingId(
                                                ract.snare_thing_id,
                                            )) |snare| {
                                                if (app_state.things_store.get(snare.thing_id) == null) {
                                                    const now_tick: u64 = if (app_state.session) |*act|
                                                        act.world.world_time_ticks
                                                    else
                                                        0;
                                                    _ = app_state.things_store.apply(pw_opt, .{
                                                        .id = snare.thing_id,
                                                        .kind = .rabbit_snare,
                                                        .where = .fast,
                                                        .place = snare.world_pos,
                                                        .turn = zm.quatFromAxisAngle(
                                                            vec(0.0, 0.0, 1.0),
                                                            snare.facing_yaw,
                                                        ),
                                                        .taken = 1,
                                                    }, now_tick) catch false;
                                                }
                                            }
                                        }
                                    },
                                    .harvest_snare => {
                                        if (!app_state.rabbit_world.applyRemoteHarvestSnare(ract.snare_thing_id)) {
                                            if (ract.spawned_id_0 != things.invalid_id) {
                                                _ = app_state.things_store.remove(pw_opt, ract.spawned_id_0);
                                            }
                                        }
                                    },
                                }
                                broadcastP2pRabbitsSync(app_state);
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.sign_update)) {
                            if (net_protocol.P2pSignUpdate.decode(full)) |sig| {
                                if (app_state.session) |*active| {
                                    active.world.block_entities.putSign(sig.pos, sig.text) catch |err| {
                                        std.log.warn("cubyz p2p putSign failed: {s}", .{@errorName(err)});
                                    };
                                }
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.relayCh1(full, msg.peer);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.drop_body)) {
                            if (net_protocol.P2pDropBody.decode(full)) |dpkt| {
                                applyP2pDropBody(app_state, dpkt);
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.relayCh1(full, msg.peer);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.take_drop)) {
                            if (net_protocol.decodeP2pTakeDrop(full)) |net_id| {
                                if (app_state.phys_world) |*pw| {
                                    const removed: bool = pw.removeDynamicBodyByNetId(net_id);
                                    if (app_state.p2p.role == .host and removed) {
                                        app_state.p2p.relayCh1(full, msg.peer);
                                    }
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.chat)) {
                            if (net_protocol.decodeP2pChat(full)) |chat_pkt| {
                                app_state.ui_state.pushChat(chat_pkt.message);
                                if (app_state.p2p.role == .host) {
                                    app_state.p2p.relayCh1(full, msg.peer);
                                }
                            } else |_| {}
                        } else if (tag_byte == @backingInt(net_protocol.P2pPacketKind.quest_sync)) {
                            if (net_protocol.decodeP2pQuestSync(full)) |qsync| {
                                switch (qsync) {
                                    .host_state => |payload| {
                                        if (app_state.p2p.role == .guest) {
                                            if (app_state.quests.applyP2pSync(payload)) |outcome| {
                                                if (outcome.grant_kit_tier > 0) {
                                                    grantQuestKitTier(app_state, outcome.grant_kit_tier);
                                                }
                                                if (outcome.trigger_event != .none) {
                                                    triggerSpecialEvent(app_state, frame, outcome.trigger_event);
                                                }
                                            } else |_| {}
                                        }
                                    },
                                    .guest_fact => |fact_raw| {
                                        if (app_state.p2p.role == .host) {
                                            if (std.enums.fromInt(quests.Fact, fact_raw)) |fact| {
                                                _ = app_state.quests.noteFact(fact);
                                            }
                                        }
                                    },
                                }
                            } else |_| {}
                        }
                    }
                },
            }
        }

        // Flush guest rest-poses for dropped firewood/food and reliable ThingStore deltas every frame.
        flushGuestSettledCampBodies(app_state);
        flushP2pThingsDelta(app_state);

        // 15 Hz Channel 0 state loop + paced 2-chunk/tick/guest streaming.
        app_state.p2p.pose_accum_sec += delta_seconds;
        if (app_state.p2p.pose_accum_sec >= (1.0 / 15.0)) {
            app_state.p2p.pose_accum_sec = 0.0;
            flushP2pThingPoses(app_state, sess);
            if (app_state.p2p.role == .guest and app_state.p2p.welcome_received and
                app_state.p2p.authoritative_host_id != 0)
            {
                var my_pose: net_protocol.P2pGuestPose = buildLocalP2pPose(app_state);
                my_pose.seq = app_state.p2p.out_pose_seq;
                app_state.p2p.out_pose_seq +%= 1;
                var pose_buf: [104]u8 = undefined;
                if (my_pose.encode(&pose_buf)) |encoded| {
                    sess.sendTo(app_state.p2p.authoritative_host_id, 0, encoded);
                } else |_| {}
            } else if (app_state.p2p.role == .host and app_state.session != null) {
                const active: *ServerSession = &app_state.session.?;
                // Build single coalesced Channel 0 snapshot (up to 16 hikers + 48 bodies + 16 live rabbits).
                var snap: net_protocol.P2pHostSnapshot = .{
                    .seq = app_state.p2p.out_snap_seq,
                    .world_time_ticks = active.world.world_time_ticks,
                    .weather_kind = @backingInt(app_state.bc.weather.kind),
                    .weather_target_kind = @backingInt(app_state.bc.weather.target_kind),
                    .weather_transition_t = app_state.bc.weather.transition_t,
                    .rain_intensity = app_state.bc.rain_intensity,
                    .wind_speed = app_state.bc.wind_speed,
                    .wind_angle_rad = app_state.bc.weather.wind_angle_rad,
                };
                app_state.p2p.out_snap_seq +%= 1;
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
                if (app_state.phys_world) |*pw| {
                    for (app_state.bc.firewoods.items) |w| {
                        if (w.dormant or snap.body_count >= net_protocol.p2p_max_snapshot_bodies) {
                            continue;
                        }
                        var pos: [3]f64 = w.world_pos;
                        var rot: [4]f32 = w.rot;
                        if (w.phys_entity_id != 0) {
                            if (pw.findDynamicBodyPose(w.phys_entity_id)) |pose| {
                                pos = pose.world_pos;
                                rot = pose.rot;
                            }
                        }
                        snap.bodies[snap.body_count] = .{
                            .body_id = w.wood_id,
                            .kind = 0,
                            .world_pos = pos,
                            .rot = unitQuatOrIdentity(rot),
                        };
                        snap.body_count += 1;
                    }
                    for (app_state.bc.cooking_bodies.items) |f| {
                        if (f.phys_entity_id == 0 or snap.body_count >= net_protocol.p2p_max_snapshot_bodies) {
                            continue;
                        }
                        const pose: physics.DynamicBodyPose = pw.findDynamicBodyPose(f.phys_entity_id) orelse continue;
                        if (pose.asleep) {
                            continue;
                        }
                        snap.bodies[snap.body_count] = .{
                            .body_id = f.cook_id,
                            .kind = 1,
                            .world_pos = pose.world_pos,
                            .rot = unitQuatOrIdentity(pose.rot),
                        };
                        snap.body_count += 1;
                    }
                    for (pw.dynamic_bodies.items) |entry| {
                        if (snap.body_count >= net_protocol.p2p_max_snapshot_bodies) {
                            break;
                        }
                        if (entry.net_id == 0 or (entry.kind != .hearth_stone and entry.kind != .item_drop)) {
                            continue;
                        }
                        const pose: physics.DynamicBodyPose = pw.findDynamicBodyPose(entry.entity_id) orelse continue;
                        if (pose.asleep) {
                            continue;
                        }
                        snap.bodies[snap.body_count] = .{
                            .body_id = entry.net_id,
                            .kind = 2,
                            .world_pos = pose.world_pos,
                            .rot = unitQuatOrIdentity(pose.rot),
                        };
                        snap.body_count += 1;
                    }
                }
                for (app_state.rabbit_world.live_rabbits.items) |rab| {
                    if (snap.rabbit_count >= net_protocol.p2p_max_snapshot_rabbits) {
                        break;
                    }
                    snap.rabbits[snap.rabbit_count] = .{
                        .rabbit_id = rab.territory_id,
                        .pos = rab.pos,
                        .yaw_rad = rab.yaw_rad,
                        .mode = @backingInt(rab.mode),
                    };
                    snap.rabbit_count += 1;
                }
                if (snap.encode(app_state.allocator)) |snap_bytes| {
                    defer app_state.allocator.free(snap_bytes);
                    sess.broadcast(0, snap_bytes);
                } else |_| {}

                // Paced Channel 1 chunk streaming: at most 2 chunks/tick/guest!
                for (&app_state.p2p.guests) |*g| {
                    if (!g.active or !g.welcomed) {
                        continue;
                    }
                    for (0..2) |_| {
                        const cpos: voxel.ChunkPosition = g.chunks_to_send.pop() orelse break;
                        const packed_or_null: ?[]u8 =
                            active.world.packedChunk(app_state.allocator, cpos) catch null;
                        const packed_blocks: []u8 = packed_or_null orelse continue;
                        defer app_state.allocator.free(packed_blocks);
                        if (net_protocol.encodeP2pChunkSync(app_state.allocator, cpos, packed_blocks)) |pkt| {
                            defer app_state.allocator.free(pkt);
                            _ = app_state.p2p.sendCh1Peer(g.peer_id, pkt);
                        } else |_| {}
                    }
                }
            }
        }

        // Adaptive authoritative backcountry sync: 2 Hz while fire/cooking/actions/weather are active,
        // otherwise a low-bandwidth 4 s heartbeat.
        if (app_state.p2p.role == .host and app_state.p2p.playerCount() > 1) {
            const cur_weather: u8 = @backingInt(app_state.bc.weather.kind);
            if (cur_weather != app_state.p2p.last_weather_kind) {
                app_state.p2p.last_weather_kind = cur_weather;
                app_state.p2p.camp_dirty = true;
            }
            app_state.p2p.bc_sync_accum_sec += delta_seconds;
            app_state.p2p.camp_heartbeat_accum_sec += delta_seconds;
            if (app_state.p2p.bc_sync_accum_sec >= 0.50) {
                app_state.p2p.bc_sync_accum_sec = 0.0;
                var unacked_guest: bool = false;
                for (app_state.p2p.guests) |g| {
                    if (g.active and g.welcomed and g.actions_heard != g.last_told_heard) {
                        unacked_guest = true;
                        break;
                    }
                }
                const should_send: bool = app_state.p2p.camp_dirty or
                    unacked_guest or
                    app_state.bc.hasActiveCampWork() or
                    app_state.p2p.camp_heartbeat_accum_sec >= 4.0;
                if (should_send) {
                    app_state.p2p.camp_dirty = false;
                    app_state.p2p.camp_heartbeat_accum_sec = 0.0;
                    tellGuestsOfCamp(app_state) catch |err| {
                        std.log.warn("cubyz guests not told of the camp: {s}", .{@errorName(err)});
                    };
                }
            }
        }
    }

    /// Tells each guest how the camp stands, and how much of what they did is in it.
    fn tellGuestsOfCamp(app_state: *AppState) !void {
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const camp: []u8 = try app_state.bc.encodeCamp(app_state.allocator, phys_world);
        defer app_state.allocator.free(camp);
        for (&app_state.p2p.guests) |*guest| {
            if (!guest.active or !guest.welcomed) {
                continue;
            }
            const sync: net_protocol.P2pCampSync = .{ .heard = guest.actions_heard, .camp = camp };
            const packet: []u8 = try sync.encode(app_state.allocator);
            defer app_state.allocator.free(packet);
            if (app_state.p2p.sendCh1Peer(guest.peer_id, packet)) {
                guest.last_told_heard = guest.actions_heard;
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
    /// Called by `stepPlayerAndWorldInteractions` and `updateFrame` (so the first-person held-item
    /// renderer displays the right tool or block).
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

    /// The block that the player stands on, or would stand on.
    fn blockUnderFeet(phys_world: *const physics.VoxelPhysicsWorld) [3]i32 {
        const middle: [3]f64 = phys_world.worldPositionF64();
        const half_height: f64 = physics.player_stand_half_height + physics.player_radius;
        return voxel.blockAt(.{ middle[0], middle[1], middle[2] - half_height - 0.08 });
    }

    /// Unties the trail flags of a trunk that was cut into: they go back into the pack.
    fn takeFlagsOff(
        app_state: *AppState,
        player_inventory: ?*items.Inventory,
        cut: voxel.BlockBox,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const flag_count: u16 = app_state.bc.removeFlagsIn(cut);
        if (flag_count == 0) {
            return;
        }
        if (player_inventory) |inventory| {
            _ = inventory.insertStack(
                &active.assets.items_reg,
                .fromBaseItem(active.assets.items_reg.built_ins.trail_flag, flag_count),
            );
        }
        sendP2pBackcountryAction(app_state, .{
            .kind = .remove_flag,
            .block_a = cut.low,
            .block_b = cut.high,
        });
    }

    /// How damp wood is that lay on the ground or was carried for a while, from 0 to 1.
    const dry_moisture: f32 = 0.04;

    /// Lets a piece of firewood go at `place`, turned by `rot`, here and in the worlds of whoever plays along. Returns
    /// whether there was room for one more.
    fn dropWood(
        app_state: *AppState,
        size: backcountry.FirewoodSize,
        place: [3]f64,
        rot: Quat,
        velocity: [3]f32,
        moisture: f32,
    ) bool {
        const active: *ServerSession = &(app_state.session orelse return false);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return false);
        const wood_id: u32 = app_state.bc.spawnFirewood(
            phys_world,
            &active.assets.items_reg,
            size,
            place,
            rot,
            velocity,
            moisture,
            .{ 0, 0 },
            255,
        ) catch 0;
        if (wood_id == 0) {
            return false;
        }
        if (app_state.p2p.role == .guest) {
            if (app_state.bc.findWoodById(wood_id)) |wood| {
                wood.needs_settle_report = true;
            }
        }
        sendP2pBackcountryAction(app_state, .{
            .kind = .drop_wood,
            .thing_id = wood_id,
            .arg_u8 = @backingInt(size),
            .arg_u32 = roundi(u32, moisture * 1000.0),
            .pos_f64 = place,
            .vec_f32 = velocity,
            .turn_f32 = rot,
        });
        return true;
    }

    /// Lets the tree fall whose trunk just lost the block `hit`, if nothing holds it any more, away from the player:
    /// here and in the worlds of whoever plays along.
    fn fellLooseTree(
        app_state: *AppState,
        player_inventory: ?*items.Inventory,
        hit: [3]i32,
        wood: u16,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const cut: [3]i32 = active.world.looseTreeAt(hit) orelse return;
        const yaw_rad: f32 = felling.wayDown(&active.world, cut, phys_world.worldPositionF64());
        const fell: world_sim.Edit = .fell(cut, wood, yaw_rad);
        if (applyEdit(app_state, fell) == 0) {
            return;
        }
        app_state.falls.claim(cut);
        sendEdit(app_state, fell);
        const top: i32 = active.world.reachOf(fell).high[2];
        takeFlagsOff(app_state, player_inventory, .{
            .low = .{ cut[0] - 1, cut[1] - 1, cut[2] },
            .high = .{ cut[0] + 1, cut[1] + 1, top },
        });
    }

    /// Moves the trees on that fall. One that this player felled opens the growth it came down on, bit by bit, and
    /// then breaks up into firewood; the others do the same in the games of those who felled them.
    fn stepFalls(app_state: *AppState, delta_seconds: f32) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const settings: game_ui.ClientSettings = app_state.ui_state.settings;
        for (app_state.falls.list.items) |*fall| {
            if (fall.step(delta_seconds)) {
                app_state.voxel_audio.playSfx(app_state.voxel_audio.break_sfx, settings, 0.5);
                app_state.voxel_audio.playWildernessSfx(.leaf_slash, settings, 0.55);
                for (0..5) |which| {
                    const place: [3]f64 = fall.placeAlong((_f32(which) + 0.8) * fall.height_m / 5.0);
                    app_state.fx.spawnBlockBreakBurst(
                        &active.assets.blocks,
                        .around(voxel.blockAt(.{ place[0], place[1], place[2] + 0.5 }), 3),
                        fall.leaves,
                        24,
                    ) catch |err| {
                        std.log.warn("cubyz burst of leaves failed: {s}", .{@errorName(err)});
                    };
                }
            }
            if (!fall.is_ours or !fall.isDown() or fall.has_left_wood) {
                continue;
            }
            if (fall.nextToOpen()) |place| {
                const way: world_sim.Edit = .{
                    .kind = .clear,
                    .box = .around(place, world_sim.swath_reach),
                    .block = .fromType(fall.leaves),
                };
                if (applyEdit(app_state, way) > 0) {
                    sendEdit(app_state, way);
                }
                continue;
            }
            fall.has_left_wood = true;
            var pieces: [felling.most_pieces]felling.Piece = undefined;
            for (fall.breakUp(&pieces)) |piece| {
                // Fresh wood is damp, the thicker the more: it takes a good fire, or some patience. A dead tree is dry.
                const moisture: f32 = if (fall.is_dead) dry_moisture else switch (piece.size) {
                    .twig => 0.12,
                    .branch => 0.20,
                    .log => 0.30,
                };
                _ = dropWood(app_state, piece.size, piece.place, piece.rot, .{ 0.0, 0.0, 0.0 }, moisture);
            }
        }
        app_state.falls.forgetGone();
    }

    /// What a blow is struck with while `held` is in hand.
    fn strikerOf(items_reg: *const items.ItemRegistry, held: items.ItemStack) hands.Striker {
        return switch (held.payload) {
            .procedural_tool => |tool| .{ .forged = tool },
            .base_item => |id| if (id == items_reg.built_ins.machete) .machete else .hand,
            .empty => .hand,
        };
    }

    /// The thing that a blow meets before any cube. Neither what a thumb could take beside the line of sight nor what
    /// comes loose from the digging is in its way.
    fn thingBeforeBlow(app_state: *const AppState) ?physics.EntityRayHit {
        const thing: physics.EntityRayHit = app_state.target_entity orelse return null;
        const is_nearest: bool = if (app_state.target_block) |target| thing.distance <= target.distance else true;
        return if (is_nearest and !thing.is_beside_ray and thing.kind != .item_drop) thing else null;
    }

    /// What the cube is made of that a blow meets now. Null where it meets none that can be taken.
    fn stuffBeforeBlow(app_state: *const AppState, active: *const ServerSession) ?hands.Stuff {
        const target: physics.BlockRayTarget = app_state.target_block orelse return null;
        const stroke: world_sim.Edit = active.world.strokeAt(target.hit_block) orelse return null;
        return if (thingBeforeBlow(app_state) == null) .of(&active.assets.blocks.built_ins, stroke.block.typ) else null;
    }

    /// Whether a button that is held goes on striking `stuff`. A blade goes on through what grows and leaves wood and
    /// ground alone, or a way cut through the bushes would dig holes; pressed for them, it goes on with them as well.
    fn strikesOn(
        app_state: *const AppState,
        striker: hands.Striker,
        stuff: hands.Stuff,
    ) bool {
        return striker != .machete or stuff == .growth or stuff == app_state.blade_put_to;
    }

    /// Whether the player looks at firewood within reach.
    fn isWoodInReach(app_state: *const AppState) bool {
        const thing: physics.EntityRayHit = app_state.target_entity orelse return false;
        return thing.kind.isFirewood() and thing.distance <= physics.hands_reach;
    }

    /// What USE (`RMB`) does with the hotbar item in hand when NOT grabbing a loose object or
    /// charging a drop/throw. Tools, firewood, river stones, bark cord, and raw meat use the
    /// tap-drop / hold-throw gesture instead of returning an act here.
    fn actOfUse(
        app_state: *const AppState,
        active: *const ServerSession,
        held: items.ItemStack,
    ) ?hands.Act {
        const items_reg: *const items.ItemRegistry = &active.assets.items_reg;
        const bi: items.BuiltInItems = items_reg.built_ins;
        const target: ?physics.BlockRayTarget = app_state.target_block;
        const id: items.ItemId = switch (held.payload) {
            .base_item => |id| id,
            else => return null,
        };
        if (id == bi.matches) {
            return if (isWoodInReach(app_state)) .strike_match else null;
        }
        if (building.isDroppableHotbarItem(items_reg, held)) {
            return null;
        }
        if (id == bi.wild_berries) {
            return .eat_berries;
        }
        if (id == bi.cooked_rabbit or id == bi.cooked_trout or id == bi.charred_meat) {
            return .eat_meal;
        }
        if (id == bi.plant_fiber) {
            return .twist_cord;
        }
        const aim: physics.BlockRayTarget = target orelse return null;
        if (id == bi.rabbit_snare) {
            return null;
        }
        if (id == bi.trail_flag) {
            const at: [3]i32 = aim.hit_block;
            const trunk: voxel.Block = active.world.getLoadedBlock(at[0], at[1], at[2]) orelse return null;
            const holds_flag: bool = aim.normal[2] == 0 and
                backcountry.isFlagHostBlock(&active.assets.blocks, trunk.typ);
            return if (aim.distance <= 4.0 and holds_flag) .tie_flag else null;
        }
        if (id == bi.fish_trap) {
            const place: ?[3]i32 = app_state.bc.fishTrapPlace(&active.world, aim.hit_block, aim.place_block);
            return if (aim.distance <= 5.0 and place != null) .set_trap else null;
        }
        return if (items_reg.blockOf(held) != null) .set_cube else null;
    }

    /// True when the hiker is aiming at a natural tree trunk's bark side within hand reach and
    /// holding empty hands or a blade (eligible for `[RMB] Strip Bark Cord`, 2.4 s deliberate hold).
    fn isBarkStripTrunk(
        app_state: *const AppState,
        active: *const ServerSession,
        held: items.ItemStack,
    ) bool {
        if (app_state.hold.isHolding() or
            app_state.targeted_snare_id != null or
            app_state.targeted_snare_pile != null)
        {
            return false;
        }
        const aim: physics.BlockRayTarget = app_state.target_block orelse return false;
        if (aim.distance > physics.hands_reach or aim.normal[2] != 0) {
            return false;
        }
        const bi: items.BuiltInItems = active.assets.items_reg.built_ins;
        const allowed_hand: bool = switch (held.payload) {
            .empty => true,
            .base_item => |id| id == bi.machete,
            .procedural_tool => true,
        };
        if (!allowed_hand) {
            return false;
        }
        const block: voxel.Block = active.world.getLoadedBlock(
            aim.hit_block[0],
            aim.hit_block[1],
            aim.hit_block[2],
        ) orelse return false;
        return active.assets.blocks.built_ins.isTrunk(block.typ);
    }

    /// The loose physical `Thing` (`things.zig`) currently aimed at within hand reach and not
    /// hidden behind standing terrain, or null.
    fn targetedLooseThing(app_state: *const AppState) ?things.ThingId {
        const hit: physics.EntityRayHit = app_state.target_entity orelse return null;
        if (hit.kind != .thing or hit.distance > physics.hands_reach) {
            return null;
        }
        if (app_state.target_block) |target| {
            if (hit.distance > target.distance + 0.05) {
                return null;
            }
        }
        const tid: things.ThingId = app_state.things_store.findByBodyEntityId(hit.entity_id) orelse return null;
        const thing: *const things.Thing = app_state.things_store.get(tid) orelse return null;
        return if (thing.where == .loose) tid else null;
    }

    /// A non-`ThingStore` dynamic body within hand reach that can be physically grabbed with `RMB`
    /// or stowed with `E` (unlit firewood, cooking food, river stone, or player-dropped tool/item).
    fn targetedGrabbableBody(app_state: *const AppState) ?physics.EntityRayHit {
        const phys_world: *const physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return null);
        const hit: physics.EntityRayHit = app_state.target_entity orelse return null;
        if (hit.distance > physics.hands_reach) {
            return null;
        }
        if (app_state.target_block) |target| {
            if (hit.distance > target.distance + 0.05) {
                return null;
            }
        }
        if (hit.kind.isFirewood()) {
            if (app_state.bc.findWoodIndexByPhysId(hit.entity_id)) |w_idx| {
                const wood: backcountry.FirewoodRecord = app_state.bc.firewoods.items[w_idx];
                if (app_state.bc.isWoodTooHotToPickup(wood.wood_id)) {
                    return null;
                }
                return hit;
            }
            return null;
        }
        if (hit.kind == .cooking_food or hit.kind == .hearth_stone) {
            return hit;
        }
        if (hit.kind == .item_drop) {
            if (phys_world.findDynamicBodyEntry(hit.entity_id)) |entry| {
                if (entry.dropped_by_player) {
                    return hit;
                }
            }
        }
        return null;
    }

    /// World point in front of the hiker's chest where `building.Hold` smoothly pulls a carried thing.
    /// Uses scroll-adjusted `hold.distance_m` and draws subtly back and up while winding up a throw.
    fn holdTargetWorld(
        app_state: *const AppState,
        phys_world: *const physics.VoxelPhysicsWorld,
        height: buttons.Wish.Height,
    ) [3]f64 {
        const carry_pitch: f32 = clamp(phys_world.pitch_rad, -0.40, 0.45);
        const carry_basis: camera.CameraBasis = camera.basisFromAngles(phys_world.yaw_rad, carry_pitch);
        const look: Vec3 = carry_basis.forward;
        const anchor: [3]f64 = if (app_state.use_third_person and !phys_world.flying) blk: {
            const feet: [3]f64 = app_state.local_hiker.feet();
            const chest_z: f64 = _f64(@max(camera.torsoHeightForStance(height) - 0.24, 0.28));
            break :blk .{ feet[0], feet[1], feet[2] + chest_z };
        } else blk: {
            const eye: [3]f64 = phys_world.eyePositionWorldF64();
            break :blk .{ eye[0], eye[1], eye[2] - 0.32 };
        };
        const charge: f32 = app_state.hold.throw_charge;
        const dist: f64 = _f64(@max(app_state.hold.distance_m - 0.26 * charge, 0.45));
        const lift_z: f64 = _f64(0.12 * charge);
        return .{
            anchor[0] + _f64(look[0]) * dist,
            anchor[1] + _f64(look[1]) * dist,
            anchor[2] + _f64(look[2]) * dist + lift_z,
        };
    }

    fn actAllowedByCaps(
        act: hands.Act,
        caps: quests.Capabilities,
        is_holding: bool,
    ) bool {
        return switch (act.kind) {
            .blow => caps.can_swing_tool,
            .strike_match => caps.can_lay_fire,
            .set_cube => caps.can_build,
            .lay_down => is_holding or caps.can_lay_fire or caps.can_pick_up,
            .take => caps.can_pick_up,
            .eat => caps.can_cook_eat,
            .tie_flag => caps.can_place_flags_cairns,
            .set_trap => caps.can_place_fish_trap,
            .make_snare, .dismantle_snare, .strip_bark, .twist_cord => caps.can_strip_bark_and_snare,
        };
    }

    fn filterAsksByCaps(
        asks_in: hands.Asks,
        caps: quests.Capabilities,
        is_holding: bool,
    ) hands.Asks {
        var asks: hands.Asks = asks_in;
        for (std.enums.values(hands.Button)) |btn| {
            const ask: *hands.Ask = asks.getPtr(btn);
            if (ask.act) |act| {
                if (!actAllowedByCaps(act, caps, is_holding)) {
                    ask.act = null;
                    ask.goes_on = false;
                }
            }
        }
        return asks;
    }

    /// What HIT (`LMB`), USE (`RMB`), and TAKE (`E`) ask of the hands under Option A:
    ///   - `LMB`: primary use / swing / weld held cube / use physically held tool.
    ///   - `RMB`: grab loose objects, tap-drop / hold-throw, or contextual world use.
    ///   - `E`: stow held or targeted objects straight into the backpack.
    fn asksOfHands(
        app_state: *const AppState,
        active: *const ServerSession,
        held: items.ItemStack,
    ) hands.Asks {
        const caps: quests.Capabilities = currentCapabilities(app_state);
        if (app_state.hold.isHolding()) {
            var hit_ask: hands.Ask = .{};
            if (app_state.cube_placement != null) {
                hit_ask = .{ .act = .set_cube, .goes_on = false };
            } else if (app_state.phys_world) |*phys_world| {
                if (building.heldStriker(&app_state.hold, &app_state.things_store, phys_world)) |striker| {
                    hit_ask.act = .blow(striker.paceS());
                    hit_ask.goes_on = if (stuffBeforeBlow(app_state, active)) |stuff|
                        strikesOn(app_state, striker, stuff)
                    else
                        false;
                }
            }
            return filterAsksByCaps(hands.Asks.init(.{
                .hit = hit_ask,
                .use = .{ .act = null, .goes_on = false },
                .take = .{ .act = .take, .goes_on = false },
            }), caps, true);
        }
        if (app_state.targeted_snare_id) |snare_tid| {
            if (app_state.rabbit_world.findSnareByThingId(snare_tid)) |snare| {
                if (snare.state == .caught) {
                    return filterAsksByCaps(hands.Asks.init(.{
                        .hit = .{ .act = null, .goes_on = false },
                        .use = .{ .act = null, .goes_on = false },
                        .take = .{ .act = .take, .goes_on = false },
                    }), caps, false);
                }
                return filterAsksByCaps(hands.Asks.init(.{
                    .hit = .{ .act = null, .goes_on = false },
                    .use = .{ .act = .dismantle_snare, .goes_on = false },
                    .take = .{ .act = null, .goes_on = false },
                }), caps, false);
            }
        }
        if (app_state.targeted_snare_pile != null) {
            return filterAsksByCaps(hands.Asks.init(.{
                .hit = .{ .act = null, .goes_on = false },
                .use = .{ .act = .make_snare, .goes_on = false },
                .take = .{ .act = .take, .goes_on = false },
            }), caps, false);
        }
        const items_reg: *const items.ItemRegistry = &active.assets.items_reg;
        const held_item_id: ?items.ItemId = switch (held.payload) {
            .base_item => |id| id,
            else => null,
        };
        var hit: hands.Ask = .{};
        if (held_item_id == items_reg.built_ins.matches and isWoodInReach(app_state)) {
            hit.act = .strike_match;
        } else if (held_item_id != items_reg.built_ins.bow_drill) {
            // The drill turns for as long as HIT is held (`BackcountryState.stepBowDrill`), and nobody strikes with it.
            const striker: hands.Striker = strikerOf(items_reg, held);
            hit.act = .blow(striker.paceS());
            hit.goes_on = if (stuffBeforeBlow(app_state, active)) |stuff|
                strikesOn(app_state, striker, stuff)
            else
                false;
        }
        const raw_use_act: ?hands.Act = if (targetedLooseThing(app_state) != null or
            (targetedGrabbableBody(app_state) != null and
                !(held_item_id == items_reg.built_ins.matches and isWoodInReach(app_state))))
            null
        else
            actOfUse(app_state, active, held);
        const use_act: ?hands.Act = if (app_state.can_strip_bark_trunk and
            targetedLooseThing(app_state) == null and
            targetedGrabbableBody(app_state) == null)
            .strip_bark
        else
            raw_use_act;
        const has_placeable_block: bool = items_reg.blockOf(held) != null;
        return filterAsksByCaps(hands.Asks.init(.{
            .hit = hit,
            .use = .{
                .act = use_act,
                .goes_on = has_placeable_block and use_act != null and use_act.?.kind == .set_cube,
            },
            .take = .{ .act = .take },
        }), caps, false);
    }

    /// Says why the trap in hand cannot be set where the player aims: with the press, not after the work.
    fn tellWhyNoTrap(app_state: *AppState, held_item_id: ?items.ItemId) void {
        const active: *const ServerSession = &(app_state.session orelse return);
        const bi: items.BuiltInItems = active.assets.items_reg.built_ins;
        const target: physics.BlockRayTarget = app_state.target_block orelse return;
        if (held_item_id == bi.fish_trap and target.distance <= 5.0) {
            app_state.ui_state.pushToast(
                "#b8cbe0Aim at shallow creek or lake water over a solid bed.##",
                .{ .r = 164, .g = 186, .b = 208, .a = 255 },
            );
        }
    }

    /// What it sounds like to walk on a block, or to strike it.
    fn soundOf(kinds: *const voxel.BuiltInBlocks, block_type: u16) wilderness_audio.SfxKind {
        if (block_type == kinds.snow) {
            return .step_snow;
        }
        return switch (hands.Stuff.of(kinds, block_type)) {
            .wood => .step_wood,
            .stone => .step_stone,
            .growth => .step_grass,
            .soil => if (block_type == kinds.scree_gravel or block_type == kinds.river_pebbles)
                .step_stone
            else
                .step_grass,
        };
    }

    /// Strikes the cube at `target` with what is in hand, here and in the worlds of whoever plays along. The machete
    /// clears all that grows around there with one swing. Any other cube takes as many blows as it can stand
    /// (`hands.shareOfBlow`), and one in creative mode. Solid buildable blocks loosen into 31 cm physical cubes in
    /// `things_store` (`things_work_plan.md` Step 2b); foliage and non-cube blocks keep their existing yields.
    fn strikeBlock(
        app_state: *AppState,
        player_inventory: ?*items.Inventory,
        striker: hands.Striker,
        is_creative: bool,
        target: physics.BlockRayTarget,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        const blocks: *const voxel.BlockRegistry = &active.assets.blocks;
        const items_reg: *const items.ItemRegistry = &active.assets.items_reg;
        const settings: game_ui.ClientSettings = app_state.ui_state.settings;
        const hit: [3]i32 = target.hit_block;
        const swath: ?world_sim.Edit = if (striker == .machete) active.world.swathAt(hit) else null;
        const stroke: world_sim.Edit = swath orelse active.world.strokeAt(hit) orelse return;
        // No two strokes sound quite the same.
        const pitch: f32 = 0.90 + 0.05 * _f32(app_state.frame_counter % 4);
        if (swath == null and !is_creative) {
            const block_type: u16 = stroke.block.typ;
            const share: f32 = hands.shareOfBlow(striker, blocks, block_type);
            if (!app_state.fx.marks.strike(hit, block_type, target.normal, share)) {
                // It still stands: a knock, and a chip or two from the side that was struck.
                app_state.fx.spawnBlockBreakBurst(blocks, .around(target.place_block, 0), block_type, 2) catch |err| {
                    std.log.warn("cubyz chips failed: {s}", .{@errorName(err)});
                };
                const knock: wilderness_audio.SfxKind = soundOf(&blocks.built_ins, block_type);
                app_state.voxel_audio.playWildernessSfx(knock, settings, 0.75 * pitch);
                return;
            }
        }
        const taken: u32 = applyEdit(app_state, stroke);
        if (taken == 0) {
            return;
        }
        sendEdit(app_state, stroke);
        if (stroke.kind == .take) {
            takeFlagsOff(app_state, player_inventory, stroke.box);
            fellLooseTree(app_state, player_inventory, hit, stroke.block.typ);
        }
        app_state.fx.spawnBlockBreakBurst(
            blocks,
            stroke.box,
            stroke.block.typ,
            if (swath != null) 30 else 7,
        ) catch |err| {
            std.log.warn("cubyz break burst failed: {s}", .{@errorName(err)});
        };
        if (blocks.built_ins.isGrowth(stroke.block.typ)) {
            app_state.voxel_audio.playWildernessSfx(.leaf_slash, settings, if (swath != null) pitch else pitch + 0.35);
        } else {
            app_state.voxel_audio.playSfx(app_state.voxel_audio.break_sfx, settings, pitch);
        }

        const from: [3]f64 = stroke.box.middle();
        const eye: [3]f64 = phys_world.eyePositionWorldF64();
        const to_eye: Vec3 = .{
            @floatCast(eye[0] - from[0]),
            @floatCast(eye[1] - from[1]),
            @floatCast(eye[2] - from[2]),
        };
        const out: Vec3 = to_eye * splat3(2.2 / @max(length(to_eye), 0.1));
        const velocity: [3]f32 = .{ out[0], out[1], out[2] + 1.6 };
        if (swath != null and blocks.built_ins.isLeaves(stroke.block.typ)) {
            // A good swath through leaves yields a loose physical twig for fires or snare piles.
            const fewest_for_a_twig: u32 = 24;
            if (taken >= fewest_for_a_twig) {
                _ = app_state.things_store.spawn(
                    phys_world,
                    .twig,
                    .loose,
                    from,
                    physics.quat_identity,
                    .{},
                    active.world.world_time_ticks,
                    &.{phys_world.worldPositionF64()},
                ) catch |err| {
                    std.log.warn("cubyz spawn foliage twig failed: {s}", .{@errorName(err)});
                };
            }
            return;
        }
        if (swath == null and thing_kinds.cubeKindForBlock(stroke.block.typ, blocks.built_ins) != null) {
            // Solid buildable block loosens into a real 31 cm physical cube instead of going into inventory.
            // Under `gravity_z = -24 m/s^2`, `5.2 m/s` vertical lift hops ~56 cm cleanly out of a 1-block cavity
            // and onto the adjacent rim toward the hiker.
            const horiz_len: f32 = @max(sqrt(to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1]), 0.1);
            const pop_vel: [3]f32 = .{
                to_eye[0] * (1.25 / horiz_len),
                to_eye[1] * (1.25 / horiz_len),
                5.2,
            };
            _ = building.spawnLoosenedCube(
                &app_state.things_store,
                phys_world,
                blocks,
                hit,
                stroke.block.typ,
                pop_vel,
                active.world.world_time_ticks,
                &.{phys_world.worldPositionF64()},
            ) catch |err| {
                std.log.warn("cubyz spawn loosened cube failed: {s}", .{@errorName(err)});
            };
            return;
        }
        const yield_id: items.ItemId = entities_fx.findItemIdForBlock(blocks, items_reg, stroke.block.typ);
        if (swath == null) {
            app_state.dug_last = yield_id;
        }
        if (phys_world.spawnTumblingDrop(
            from,
            velocity,
            stroke.block.typ,
            yield_id,
            1,
        )) |body_id| {
            const net_id: u32 = app_state.p2p.allocDropNetId();
            phys_world.setBodyNetId(body_id, net_id);
            sendP2pDropBody(app_state, .{
                .net_id = net_id,
                .is_stone = false,
                .block_type = stroke.block.typ,
                .stack = items.ItemStack.fromBaseItem(yield_id, 1),
                .pos_f64 = from,
                .vel_f32 = velocity,
                .rot_f32 = physics.quat_identity,
            });
        } else |err| {
            std.log.warn("cubyz spawn physics drop failed: {s}", .{@errorName(err)});
        }
    }

    /// Weld the currently held physical building cube into standing terrain at `place`, using the
    /// same `applyEdit` + `sendEdit` path as any terrain edit. If the cell was already filled by
    /// another hiker (`applyEdit == 0`), keeps the cube in hand.
    fn weldHeldCubeAt(app_state: *AppState, place: building.PlacementTarget) bool {
        const active: *ServerSession = &(app_state.session orelse return false);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return false);
        const block_type: u16 = building.heldCubeBlockType(
            &app_state.hold,
            &app_state.things_store,
            active.assets.blocks.built_ins,
        ) orelse return false;
        const put: world_sim.Edit = .setDown(place.block_pos, .fromType(block_type));
        if (phys_world.boxOverlapsPlayer(put.box) or applyEdit(app_state, put) == 0) {
            return false;
        }
        sendEdit(app_state, put);
        _ = building.finishWeldHeldCube(&app_state.hold, &app_state.things_store, phys_world);
        app_state.cube_placement = null;
        app_state.fx.triggerSwing();
        app_state.fx.spawnBlockBreakBurst(&active.assets.blocks, put.box, block_type, 4) catch |err| {
            std.log.warn("cubyz cube weld burst failed: {s}", .{@errorName(err)});
        };
        app_state.voxel_audio.playSfx(app_state.voxel_audio.place_sfx, app_state.ui_state.settings, 1.04);
        return true;
    }

    /// Sets a block down at `place`: the one in hand, or with a tool in hand one of the kind that was dug last. In
    /// creative mode it is not used up. Returns whether there was a block to set down.
    fn setBlockDown(
        app_state: *AppState,
        player_inventory: ?*items.Inventory,
        is_creative: bool,
        place: [3]i32,
    ) bool {
        const active: *ServerSession = &(app_state.session orelse return false);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return false);
        const items_reg: *const items.ItemRegistry = &active.assets.items_reg;
        const held: usize = @min(app_state.ui_state.selected_hotbar_slot, 8);
        const inventory: *items.Inventory = player_inventory orelse return false;
        const slot: usize = inventory.slotToBuildFrom(items_reg, held, app_state.dug_last) orelse return false;
        const block_type: u16 = items_reg.blockOf(inventory.slots[slot]).?;
        const put: world_sim.Edit = .setDown(place, .fromType(block_type));
        if (phys_world.boxOverlapsPlayer(put.box) or applyEdit(app_state, put) == 0) {
            return true;
        }
        sendEdit(app_state, put);
        if (!is_creative) {
            inventory.takeOne(slot);
        }
        app_state.fx.triggerSwing();
        app_state.fx.spawnBlockBreakBurst(&active.assets.blocks, put.box, block_type, 4) catch |err| {
            std.log.warn("cubyz place burst failed: {s}", .{@errorName(err)});
        };
        app_state.voxel_audio.playSfx(app_state.voxel_audio.place_sfx, app_state.ui_state.settings, 1.04);
        return true;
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

    /// Find a nearby loose `bark_cord` or `twig` snare pile within `1.55 m` of `drop_pos`, if any.
    fn findNearbySnarePilePos(app_state: *const AppState, drop_pos: [3]f64) ?[3]f64 {
        if (targetedLooseThing(app_state)) |tid| {
            if (app_state.things_store.get(tid)) |loose_thing| {
                if (loose_thing.kind == .bark_cord or loose_thing.kind == .twig) {
                    return .{ loose_thing.place[0], loose_thing.place[1], loose_thing.place[2] + 0.14 };
                }
            }
        }
        var best_d2: f64 = 1.55 * 1.55;
        var near_pos: ?[3]f64 = null;
        for (app_state.things_store.items.items) |*item| {
            if (item.where != .loose) {
                continue;
            }
            if (item.kind != .bark_cord and item.kind != .twig) {
                continue;
            }
            if (@abs(item.place[2] - drop_pos[2]) > 1.85) {
                continue;
            }
            const dx: f64 = item.place[0] - drop_pos[0];
            const dy: f64 = item.place[1] - drop_pos[1];
            const d2: f64 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                near_pos = .{ item.place[0], item.place[1], item.place[2] + 0.14 };
            }
        }
        return near_pos;
    }

    /// Spawn a loose physical `Thing` with an immediate live rigid body and optional launch velocity
    /// + spin (used for dropping or throwing tools, bark cord, traps, flags, and cooked food).
    fn spawnPhysicalThingWithVel(
        app_state: *AppState,
        kind: thing_kinds.ThingKind,
        pos: [3]f64,
        rot: Quat,
        vel: [3]f32,
        ang_vel: [3]f32,
    ) bool {
        const active: *ServerSession = &(app_state.session orelse return false);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return false);
        const world_pos: [3]f64 = phys_world.worldPositionF64();
        const tid: things.ThingId = app_state.things_store.spawn(
            phys_world,
            kind,
            .loose,
            pos,
            rot,
            .{},
            active.world.world_time_ticks,
            &.{world_pos},
        ) catch |err| {
            std.log.warn("cubyz spawnPhysicalThingWithVel failed: {s}", .{@errorName(err)});
            return false;
        };
        if (app_state.things_store.getMut(tid)) |thing| {
            if (thing.body_entity_id == null and app_state.things_store.live_body_count < things.max_live_bodies) {
                const spec: thing_kinds.KindSpec = thing_kinds.specOf(kind);
                if (phys_world.spawnThingBody(
                    pos,
                    rot,
                    vel,
                    spec.collider_half_extent,
                    spec.weight_kg,
                    0,
                    @backingInt(kind),
                )) |eid| {
                    thing.body_entity_id = eid;
                    thing.was_moving = true;
                    app_state.things_store.live_body_count += 1;
                    _ = phys_world.launchDynamicBody(eid, vel, ang_vel) catch |err| {
                        std.log.warn("cubyz launch spawned thing failed: {s}", .{@errorName(err)});
                    };
                } else |err| {
                    std.log.warn("cubyz hydrate dropped thing failed: {s}", .{@errorName(err)});
                }
            } else if (thing.body_entity_id) |eid| {
                thing.was_moving = true;
                _ = phys_world.launchDynamicBody(eid, vel, ang_vel) catch |err| {
                    std.log.warn("cubyz launch thing failed: {s}", .{@errorName(err)});
                };
            }
        }
        return true;
    }

    /// Drop or charge-throw up to `max_count` items from `slot_index` physically into the world.
    /// `throw_charge == null` sets down gently (`max_count == 1` uses aimed freeform placement);
    /// `throw_charge != null` launches along the aim ray with mass-scaled speed and tumbling spin.
    fn dropOrThrowSlotItems(
        app_state: *AppState,
        slot_index: usize,
        max_count: u16,
        throw_charge: ?f32,
    ) bool {
        const active: *ServerSession = &(app_state.session orelse return false);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return false);
        if (active.world.players.items.len == 0 or max_count == 0) {
            return false;
        }
        const inv_id: items.InventoryId = active.world.players.items[0].inventory_id;
        const inventory: *items.Inventory = active.world.inventories.get(inv_id) orelse return false;
        if (slot_index >= inventory.slots.len or inventory.slots[slot_index].isEmpty()) {
            return false;
        }
        const full_stack: items.ItemStack = inventory.slots[slot_index];
        const count_to_drop: u16 = @min(full_stack.count, max_count);
        const drop_stack: items.ItemStack = switch (full_stack.payload) {
            .empty => return false,
            .base_item => |id| items.ItemStack.fromBaseItem(id, count_to_drop),
            .procedural_tool => |tool| items.ItemStack.fromTool(tool),
        };
        const items_reg: *const items.ItemRegistry = &active.assets.items_reg;
        const bi: items.BuiltInItems = items_reg.built_ins;
        const eye_world: [3]f64 = phys_world.eyePositionWorldF64();
        const aim_dir: Vec3 = if (app_state.camera_frame) |cam_frame|
            cam_frame.aim_ray.direction
        else
            phys_world.lookForward();
        const forward: Vec3 = phys_world.horizontalForward();
        const right: Vec3 = phys_world.horizontalRight();

        const is_throw: bool = throw_charge != null;
        const weight_kg: f32 = building.hotbarItemWeightKg(items_reg, drop_stack);
        const aim_pose: backcountry.FreeformDropPose = app_state.bc.computeFreeformDropPose(
            phys_world,
            app_state.target_block,
            app_state.target_entity,
        );
        const base_pos: [3]f64 = if (is_throw) .{
            eye_world[0] + _f64(aim_dir[0]) * 0.95,
            eye_world[1] + _f64(aim_dir[1]) * 0.95,
            eye_world[2] + _f64(aim_dir[2]) * 0.95 - 0.14,
        } else if (count_to_drop == 1)
            aim_pose.world_pos
        else
            .{
                eye_world[0] + _f64(forward[0]) * 1.05,
                eye_world[1] + _f64(forward[1]) * 1.05,
                eye_world[2] - 0.25,
            };
        const launch_vel: [3]f32 = if (throw_charge) |charge|
            building.throwVelocity(.{ aim_dir[0], aim_dir[1], aim_dir[2] }, weight_kg, charge)
        else if (count_to_drop == 1)
            aim_pose.vel
        else
            .{ forward[0] * 2.5, forward[1] * 2.5, 1.05 };
        const spin_scale: f32 = if (throw_charge) |charge| 3.0 + 5.2 * clamp(charge, 0.0, 1.0) else 1.4;
        const launch_spin: [3]f32 = .{ -aim_dir[1] * spin_scale, aim_dir[0] * spin_scale, 1.2 };
        var dropped_count: u16 = 0;

        switch (drop_stack.payload) {
            .empty => return false,
            .base_item => |id| {
                if (id == bi.firewood_twig or id == bi.firewood_branch or id == bi.firewood_log) {
                    const aimed_pile_pos: ?[3]f64 = if (id == bi.firewood_twig and !is_throw and count_to_drop == 1)
                        findNearbySnarePilePos(app_state, base_pos)
                    else
                        null;
                    if (id == bi.firewood_twig and !is_throw and count_to_drop == 1 and
                        (aimed_pile_pos != null or app_state.targeted_trace != null))
                    {
                        const twig_pos: [3]f64 = aimed_pile_pos orelse base_pos;
                        if (spawnPhysicalThingWithVel(
                            app_state,
                            .twig,
                            twig_pos,
                            aim_pose.rot,
                            .{ 0.0, 0.0, 0.0 },
                            .{ 0.0, 0.0, 0.0 },
                        )) {
                            dropped_count = 1;
                            app_state.voxel_audio.playWildernessSfx(.branch_clatter, app_state.ui_state.settings, 1.18);
                        }
                    } else {
                        const size: backcountry.FirewoodSize = if (id == bi.firewood_twig)
                            .twig
                        else if (id == bi.firewood_branch)
                            .branch
                        else
                            .log;
                        var piece: u16 = 0;
                        while (piece < count_to_drop) : (piece += 1) {
                            const lateral: f64 = if (count_to_drop > 1) (_f64(piece % 5) - 2.0) * 0.14 else 0.0;
                            const lift: f64 = _f64(piece / 5) * 0.14;
                            const piece_pos: [3]f64 = .{
                                base_pos[0] + _f64(right[0]) * lateral,
                                base_pos[1] + _f64(right[1]) * lateral,
                                base_pos[2] + lift,
                            };
                            const rot: Quat = if (count_to_drop == 1 and !is_throw)
                                aim_pose.rot
                            else
                                zm.quatFromAxisAngle(vec(0.0, 0.0, 1.0), phys_world.yaw_rad + _f32(piece) * 0.42);
                            if (dropWood(app_state, size, piece_pos, rot, launch_vel, dry_moisture)) {
                                dropped_count += 1;
                            }
                        }
                        if (dropped_count > 0) {
                            noteQuestFact(app_state, .dropped_firewood);
                            const pitch: f32 = if (is_throw) 1.12 else if (size == .twig) 1.18 else 0.96;
                            app_state.voxel_audio.playWildernessSfx(
                                .branch_clatter,
                                app_state.ui_state.settings,
                                pitch,
                            );
                        }
                    }
                } else if (id == bi.river_stone) {
                    var stacked_cairn: bool = false;
                    if (!is_throw and count_to_drop == 1) {
                        if (app_state.target_block) |target| {
                            if (target.distance <= 4.0 and target.normal[2] > 0) {
                                stacked_cairn = app_state.bc.placeOrStackCairn(&active.world, target.hit_block);
                                if (stacked_cairn) {
                                    noteQuestFact(app_state, .stacked_cairn);
                                    dropped_count = 1;
                                    app_state.voxel_audio.playWildernessSfx(
                                        .cairn_clink,
                                        app_state.ui_state.settings,
                                        1.06,
                                    );
                                    sendP2pBackcountryAction(app_state, .{
                                        .kind = .stack_cairn,
                                        .block_a = target.hit_block,
                                    });
                                }
                            }
                        }
                    }
                    if (!stacked_cairn) {
                        var piece: u16 = 0;
                        while (piece < count_to_drop) : (piece += 1) {
                            const lateral: f64 = if (count_to_drop > 1) (_f64(piece % 5) - 2.0) * 0.12 else 0.0;
                            const lift: f64 = _f64(piece / 5) * 0.12;
                            const piece_pos: [3]f64 = .{
                                base_pos[0] + _f64(right[0]) * lateral,
                                base_pos[1] + _f64(right[1]) * lateral,
                                base_pos[2] + lift,
                            };
                            if (phys_world.spawnHearthStoneBody(
                                piece_pos,
                                physics.quat_identity,
                                launch_vel,
                                id,
                            )) |body_id| {
                                if (is_throw) {
                                    _ = phys_world.launchDynamicBody(body_id, launch_vel, launch_spin) catch |err| {
                                        std.log.warn("cubyz launch stone failed: {s}", .{@errorName(err)});
                                    };
                                }
                                const net_id: u32 = app_state.p2p.allocDropNetId();
                                phys_world.setBodyNetId(body_id, net_id);
                                sendP2pDropBody(app_state, .{
                                    .net_id = net_id,
                                    .is_stone = true,
                                    .stack = items.ItemStack.fromBaseItem(id, 1),
                                    .pos_f64 = piece_pos,
                                    .vel_f32 = launch_vel,
                                    .rot_f32 = physics.quat_identity,
                                });
                                dropped_count += 1;
                            } else |err| {
                                std.log.warn("cubyz drop hearth stone failed: {s}", .{@errorName(err)});
                            }
                        }
                        if (dropped_count > 0) {
                            app_state.voxel_audio.playWildernessSfx(
                                .cairn_clink,
                                app_state.ui_state.settings,
                                if (is_throw) 1.05 else 0.90,
                            );
                        }
                    }
                } else if (id == bi.raw_rabbit or id == bi.raw_trout) {
                    const kind: backcountry.CookingFoodKind = if (id == bi.raw_rabbit) .rabbit else .trout;
                    var piece: u16 = 0;
                    while (piece < count_to_drop) : (piece += 1) {
                        const lateral: f64 = if (count_to_drop > 1) (_f64(piece % 4) - 1.5) * 0.14 else 0.0;
                        const lift: f64 = _f64(piece / 4) * 0.12;
                        const piece_pos: [3]f64 = .{
                            base_pos[0] + _f64(right[0]) * lateral,
                            base_pos[1] + _f64(right[1]) * lateral,
                            base_pos[2] + lift,
                        };
                        const cook_id: u32 = app_state.bc.spawnCookingFood(
                            phys_world,
                            items_reg,
                            kind,
                            piece_pos,
                            physics.quat_identity,
                            launch_vel,
                            0.0,
                        ) catch |err| blk: {
                            std.log.warn("cubyz drop raw food failed: {s}", .{@errorName(err)});
                            break :blk 0;
                        };
                        if (cook_id != 0) {
                            if (app_state.p2p.role == .guest) {
                                for (app_state.bc.cooking_bodies.items) |*food| {
                                    if (food.cook_id == cook_id) {
                                        food.needs_settle_report = true;
                                        break;
                                    }
                                }
                            }
                            sendP2pBackcountryAction(app_state, .{
                                .kind = .drop_food,
                                .thing_id = cook_id,
                                .arg_u8 = @backingInt(kind),
                                .pos_f64 = piece_pos,
                                .vec_f32 = launch_vel,
                                .turn_f32 = physics.quat_identity,
                            });
                            dropped_count += 1;
                        }
                    }
                    if (dropped_count > 0) {
                        app_state.voxel_audio.playSfx(
                            app_state.voxel_audio.place_sfx,
                            app_state.ui_state.settings,
                            0.88,
                        );
                    }
                } else if (building.thingKindForDroppedItem(id, bi)) |thing_kind| {
                    var piece: u16 = 0;
                    while (piece < count_to_drop) : (piece += 1) {
                        const lateral: f64 = if (count_to_drop > 1) (_f64(piece % 4) - 1.5) * 0.14 else 0.0;
                        const lift: f64 = _f64(piece / 4) * 0.12;
                        const piece_pos: [3]f64 = .{
                            base_pos[0] + _f64(right[0]) * lateral,
                            base_pos[1] + _f64(right[1]) * lateral,
                            base_pos[2] + lift,
                        };
                        const rot: Quat = zm.quatFromAxisAngle(
                            vec(0.0, 0.0, 1.0),
                            phys_world.yaw_rad + _f32(piece) * 0.35,
                        );
                        if (spawnPhysicalThingWithVel(
                            app_state,
                            thing_kind,
                            piece_pos,
                            rot,
                            launch_vel,
                            launch_spin,
                        )) {
                            dropped_count += 1;
                        }
                    }
                    if (dropped_count > 0) {
                        app_state.voxel_audio.playSfx(
                            app_state.voxel_audio.place_sfx,
                            app_state.ui_state.settings,
                            if (is_throw) 1.05 else 0.90,
                        );
                    }
                } else {
                    const block_type: u16 = items_reg.specOf(id).placed_block_type orelse 0;
                    const visual: game_ui.ItemVisual = game_ui.visualForItemStack(drop_stack, items_reg);
                    const drop_tint: ?[3]f32 = if (block_type != 0)
                        null
                    else
                        .{ _f32(visual.color.r) / 255.0, _f32(visual.color.g) / 255.0, _f32(visual.color.b) / 255.0 };
                    if (phys_world.spawnDroppedStack(
                        base_pos,
                        launch_vel,
                        block_type,
                        drop_stack,
                        drop_tint,
                    )) |body_id| {
                        if (is_throw) {
                            _ = phys_world.launchDynamicBody(body_id, launch_vel, launch_spin) catch |err| {
                                std.log.warn("cubyz launch dropped stack failed: {s}", .{@errorName(err)});
                            };
                        }
                        const net_id: u32 = app_state.p2p.allocDropNetId();
                        phys_world.setBodyNetId(body_id, net_id);
                        sendP2pDropBody(app_state, .{
                            .net_id = net_id,
                            .is_stone = false,
                            .block_type = block_type,
                            .stack = drop_stack,
                            .drop_tint = drop_tint,
                            .pos_f64 = base_pos,
                            .vel_f32 = launch_vel,
                            .rot_f32 = physics.quat_identity,
                        });
                        dropped_count = count_to_drop;
                        app_state.voxel_audio.playSfx(
                            app_state.voxel_audio.place_sfx,
                            app_state.ui_state.settings,
                            if (is_throw) 1.04 else 0.90,
                        );
                    } else |err| {
                        std.log.warn("cubyz drop item stack failed: {s}", .{@errorName(err)});
                    }
                }
            },
            .procedural_tool => {
                const visual: game_ui.ItemVisual = game_ui.visualForItemStack(drop_stack, items_reg);
                const drop_tint: [3]f32 = .{
                    _f32(visual.color.r) / 255.0,
                    _f32(visual.color.g) / 255.0,
                    _f32(visual.color.b) / 255.0,
                };
                if (phys_world.spawnDroppedStack(base_pos, launch_vel, 0, drop_stack, drop_tint)) |body_id| {
                    if (is_throw) {
                        _ = phys_world.launchDynamicBody(body_id, launch_vel, launch_spin) catch |err| {
                            std.log.warn("cubyz launch forged pickaxe failed: {s}", .{@errorName(err)});
                        };
                    }
                    const net_id: u32 = app_state.p2p.allocDropNetId();
                    phys_world.setBodyNetId(body_id, net_id);
                    sendP2pDropBody(app_state, .{
                        .net_id = net_id,
                        .is_stone = false,
                        .block_type = 0,
                        .stack = drop_stack,
                        .drop_tint = drop_tint,
                        .pos_f64 = base_pos,
                        .vel_f32 = launch_vel,
                        .rot_f32 = physics.quat_identity,
                    });
                    dropped_count = 1;
                    app_state.voxel_audio.playSfx(
                        app_state.voxel_audio.place_sfx,
                        app_state.ui_state.settings,
                        if (is_throw) 1.08 else 0.86,
                    );
                } else |err| {
                    std.log.warn("cubyz drop forged pickaxe failed: {s}", .{@errorName(err)});
                }
            },
        }

        if (dropped_count > 0) {
            app_state.fx.triggerSwing();
            if (dropped_count >= inventory.slots[slot_index].count) {
                inventory.slots[slot_index] = items.ItemStack.empty;
            } else {
                inventory.slots[slot_index].count -= dropped_count;
            }
            app_state.is_kept = false;
            return true;
        }
        return false;
    }

    /// Drop the entire stack in `slot_index` physically into the world ahead of the hiker when
    /// dragged outside the Backpack dialog.
    fn dropInventorySlot(app_state: *AppState, slot_index: usize) void {
        _ = dropOrThrowSlotItems(app_state, slot_index, 64, null);
    }

    /// Replicate pose/velocity and handle snare-pile conversion after a grabbed non-`ThingStore`
    /// dynamic body is gently laid down or charge-thrown from `Hold`.
    fn afterReleaseHeldBody(
        app_state: *AppState,
        entity_id: u32,
        body_kind: physics.DynamicBodyKind,
        launch_vel_opt: ?[3]f32,
    ) void {
        const active: *ServerSession = &(app_state.session orelse return);
        const phys_world: *physics.VoxelPhysicsWorld = &(app_state.phys_world orelse return);
        app_state.is_kept = false;
        if (body_kind.isFirewood()) {
            if (app_state.bc.findWoodIndexByPhysId(entity_id)) |w_idx| {
                const wood: backcountry.FirewoodRecord = app_state.bc.firewoods.items[w_idx];
                // Dragging a cold forest twig right onto a loose bark cord converts it into a
                // `ThingKind.twig` so in-place snare crafting works seamlessly with any twig.
                if (launch_vel_opt == null and wood.size == .twig and
                    !app_state.bc.isWoodTooHotToPickup(wood.wood_id))
                {
                    if (phys_world.findDynamicBodyPose(entity_id)) |pose| {
                        var near_cord: bool = false;
                        for (app_state.things_store.items.items) |*item| {
                            if (item.where != .loose or item.kind != .bark_cord) {
                                continue;
                            }
                            const dx: f64 = item.place[0] - pose.world_pos[0];
                            const dy: f64 = item.place[1] - pose.world_pos[1];
                            if (dx * dx + dy * dy <= 1.55 * 1.55 and @abs(item.place[2] - pose.world_pos[2]) <= 1.5) {
                                near_cord = true;
                                break;
                            }
                        }
                        if (near_cord) {
                            const world_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);
                            const taken: backcountry.Taken = .{ .wood = wood };
                            tellOfTaken(app_state, taken);
                            app_state.bc.takeOut(phys_world, taken, world_sec);
                            _ = spawnPhysicalThingWithVel(
                                app_state,
                                .twig,
                                pose.world_pos,
                                pose.rot,
                                .{ 0.0, 0.0, 0.0 },
                                .{ 0.0, 0.0, 0.0 },
                            );
                            return;
                        }
                    }
                }
                if (app_state.p2p.role == .guest) {
                    app_state.bc.firewoods.items[w_idx].needs_settle_report = true;
                } else if (app_state.p2p.role == .host) {
                    app_state.p2p.camp_dirty = true;
                }
            }
        } else if (body_kind == .cooking_food) {
            if (app_state.bc.findCookingIndexByPhysId(entity_id)) |c_idx| {
                if (app_state.p2p.role == .guest) {
                    app_state.bc.cooking_bodies.items[c_idx].needs_settle_report = true;
                } else if (app_state.p2p.role == .host) {
                    app_state.p2p.camp_dirty = true;
                }
            }
        } else if (body_kind == .hearth_stone or body_kind == .item_drop) {
            if (app_state.p2p.role != .none) {
                if (phys_world.findDynamicBodyEntryMut(entity_id)) |entry| {
                    if (phys_world.findDynamicBodyPose(entity_id)) |pose| {
                        const old_net_id: u32 = entry.net_id;
                        if (old_net_id != 0) {
                            sendP2pTakeDrop(app_state, old_net_id);
                        }
                        const new_net_id: u32 = app_state.p2p.allocDropNetId();
                        entry.net_id = new_net_id;
                        const stack: items.ItemStack = if (entry.dropped_tool) |tool|
                            items.ItemStack.fromTool(tool)
                        else
                            items.ItemStack.fromBaseItem(entry.item_id, @max(entry.stack_count, 1));
                        sendP2pDropBody(app_state, .{
                            .net_id = new_net_id,
                            .is_stone = body_kind == .hearth_stone,
                            .block_type = entry.block_type,
                            .stack = stack,
                            .drop_tint = entry.drop_tint,
                            .pos_f64 = pose.world_pos,
                            .vel_f32 = launch_vel_opt orelse .{ 0.0, 0.0, 0.0 },
                            .rot_f32 = unitQuatOrIdentity(pose.rot),
                        });
                    }
                }
            }
        }
    }

    /// Grab the targeted caught snare catch, loose physical `Thing`, or grabbable dynamic body
    /// into `app_state.hold` (`RMB` in Option A). Returns true if something was grabbed.
    fn grabTargetedObject(
        app_state: *AppState,
        active: *ServerSession,
        phys_world: *physics.VoxelPhysicsWorld,
        world_pos: [3]f64,
    ) bool {
        if (app_state.hold.isHolding()) {
            return false;
        }
        if (app_state.targeted_snare_id) |snare_tid| {
            if (app_state.rabbit_world.findSnareByThingId(snare_tid)) |snare| {
                if (snare.state == .caught) {
                    const meat_id_opt: ?things.ThingId = app_state.rabbit_world.harvestCaughtSnare(
                        &app_state.things_store,
                        phys_world,
                        snare_tid,
                        active.world.world_time_ticks,
                        &.{world_pos},
                    ) catch |err| blk: {
                        std.log.warn("cubyz harvest caught snare failed: {s}", .{@errorName(err)});
                        break :blk null;
                    };
                    if (meat_id_opt) |meat_id| {
                        _ = app_state.hold.take(
                            &app_state.things_store,
                            phys_world,
                            meat_id,
                            app_state.p2p.my_hiker_index,
                            active.world.world_time_ticks,
                        ) catch |err| blk: {
                            std.log.warn("cubyz hold harvested rabbit failed: {s}", .{@errorName(err)});
                            break :blk false;
                        };
                        sendP2pRabbitAction(app_state, .{
                            .kind = .harvest_snare,
                            .snare_thing_id = snare_tid,
                            .spawned_id_0 = meat_id,
                        });
                        app_state.is_kept = false;
                        app_state.targeted_snare_id = null;
                        app_state.voxel_audio.playWildernessSfx(.snare_snap, app_state.ui_state.settings, 1.05);
                        app_state.ui_state.pushToast(
                            "Took #78e09aRaw Rabbit## from snare.",
                            .{ .r = 104, .g = 216, .b = 148, .a = 255 },
                        );
                        return true;
                    }
                }
            }
        }
        if (targetedLooseThing(app_state)) |tid| {
            const taken_ok: bool = app_state.hold.take(
                &app_state.things_store,
                phys_world,
                tid,
                app_state.p2p.my_hiker_index,
                active.world.world_time_ticks,
            ) catch |err| blk: {
                std.log.warn("cubyz hold loose thing failed: {s}", .{@errorName(err)});
                break :blk false;
            };
            if (taken_ok) {
                app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 0.92);
                return true;
            }
        }
        if (targetedGrabbableBody(app_state)) |hit| {
            const is_forged: bool = if (hit.kind == .item_drop)
                if (phys_world.findDynamicBodyEntry(hit.entity_id)) |entry| entry.dropped_tool != null else false
            else
                false;
            const weight_kg: f32 = building.weightForDynamicBodyKind(hit.kind, is_forged);
            if (app_state.hold.takeBody(phys_world, hit.entity_id, hit.kind, weight_kg)) {
                app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 0.92);
                return true;
            }
        }
        return false;
    }

    /// Stow whatever `app_state.hold` currently carries into `player_inventory` (`E` / `BAG`).
    fn stowHeldObject(
        app_state: *AppState,
        active: *ServerSession,
        phys_world: *physics.VoxelPhysicsWorld,
        player_inventory: ?*items.Inventory,
    ) bool {
        if (!app_state.hold.isHolding()) {
            return false;
        }
        const inv: *items.Inventory = player_inventory orelse return false;
        if (app_state.hold.isHoldingThing()) {
            const tid: things.ThingId = app_state.hold.thing_id;
            const outcome: building.StowOutcome = building.stowThingIntoInventory(
                &app_state.things_store,
                phys_world,
                &active.assets.blocks,
                &active.assets.items_reg,
                inv,
                tid,
            );
            switch (outcome) {
                .missing => {
                    app_state.hold.clearLocalHold();
                    return false;
                },
                .not_stowable => {
                    app_state.e_interact_consumed = true;
                    app_state.ui_state.pushToast(
                        "#b8cbe0Too large for pack — [RMB] Drop / Hold Throw##",
                        .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                    );
                    return true;
                },
                .inventory_full => {
                    app_state.e_interact_consumed = true;
                    app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                        .r = 228,
                        .g = 86,
                        .b = 76,
                        .a = 255,
                    });
                    return true;
                },
                .stowed => |info| {
                    app_state.hold.clearLocalHold();
                    app_state.throw_gesture.cancel();
                    app_state.is_kept = false;
                    app_state.e_interact_consumed = true;
                    app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 1.12);
                    var sbuf: [96]u8 = undefined;
                    const msg: []const u8 = bufPrint(&sbuf, "Stowed #78e09a{s}##", .{info.label}) catch "Stowed item";
                    app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 208, .b = 136, .a = 255 });
                    return true;
                },
            }
        }
        if (app_state.hold.isHoldingBody()) {
            const eid: u32 = app_state.hold.body_entity_id;
            const bkind: physics.DynamicBodyKind = app_state.hold.body_kind;
            if (bkind == .item_drop) {
                const label: []const u8 = building.displayNameForHeld(
                    &app_state.hold,
                    &app_state.things_store,
                    phys_world,
                    &app_state.bc,
                    &active.assets.blocks,
                    &active.assets.items_reg,
                );
                var net_id: u32 = 0;
                const res: physics.VoxelPhysicsWorld.CollectDropOutcome = phys_world.collectDynamicDropByEntityId(
                    eid,
                    &active.assets.items_reg,
                    inv,
                    &net_id,
                );
                switch (res) {
                    .missing => {
                        app_state.hold.clearLocalHold();
                        return false;
                    },
                    .inventory_full => {
                        app_state.e_interact_consumed = true;
                        app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                            .r = 228,
                            .g = 86,
                            .b = 76,
                            .a = 255,
                        });
                        return true;
                    },
                    .collected => {
                        if (net_id != 0) {
                            sendP2pTakeDrop(app_state, net_id);
                        }
                        app_state.hold.clearLocalHold();
                        app_state.throw_gesture.cancel();
                        app_state.is_kept = false;
                        app_state.e_interact_consumed = true;
                        app_state.voxel_audio.playSfx(
                            app_state.voxel_audio.pickup_sfx,
                            app_state.ui_state.settings,
                            1.12,
                        );
                        var sbuf: [96]u8 = undefined;
                        const msg: []const u8 = bufPrint(&sbuf, "Stowed #78e09a{s}##", .{label}) catch "Stowed item";
                        app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 208, .b = 136, .a = 255 });
                        return true;
                    },
                }
            }
            const synthetic_hit: physics.EntityRayHit = .{
                .entity_id = eid,
                .body_index = 0,
                .kind = bkind,
                .point_local = vec(0.0, 0.0, 0.0),
                .normal = vec(0.0, 0.0, 1.0),
                .distance = 0.5,
            };
            var stripped_bush: ?world_sim.Edit = null;
            var taken: ?backcountry.Taken = null;
            const outcome: backcountry.InteractOutcome = app_state.bc.interactWithTarget(
                &active.world,
                phys_world,
                &active.assets.items_reg,
                inv,
                null,
                synthetic_hit,
                &stripped_bush,
                &taken,
            );
            if (taken) |what| {
                tellOfTaken(app_state, what);
            }
            switch (outcome) {
                .picked_up_item => |picked| {
                    app_state.hold.clearLocalHold();
                    app_state.throw_gesture.cancel();
                    app_state.is_kept = false;
                    app_state.e_interact_consumed = true;
                    app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 1.12);
                    var sbuf: [96]u8 = undefined;
                    const msg: []const u8 = bufPrint(&sbuf, "Stowed #78e09a{s}##", .{picked.label}) catch "Stowed item";
                    app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 208, .b = 136, .a = 255 });
                    return true;
                },
                .inventory_full => {
                    app_state.e_interact_consumed = true;
                    app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                        .r = 228,
                        .g = 86,
                        .b = 76,
                        .a = 255,
                    });
                    return true;
                },
                .too_hot_to_pickup => {
                    app_state.e_interact_consumed = true;
                    app_state.ui_state.pushToast("#ff9c54Too hot to stow.##", .{
                        .r = 240,
                        .g = 128,
                        .b = 64,
                        .a = 255,
                    });
                    return true;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Consume 1 durability on a physically held Forged Pickaxe after striking a block.
    fn consumeHeldBodyToolDurability(app_state: *AppState, phys_world: *physics.VoxelPhysicsWorld) void {
        if (!app_state.hold.isHoldingBody() or app_state.hold.body_kind != .item_drop) {
            return;
        }
        const eid: u32 = app_state.hold.body_entity_id;
        if (phys_world.findDynamicBodyEntryMut(eid)) |entry| {
            if (entry.dropped_tool) |*tool| {
                if (tool.consumeDurability(1)) {
                    const net_id: u32 = phys_world.removeDynamicBodyByIdWithNetId(eid);
                    if (net_id != 0) {
                        sendP2pTakeDrop(app_state, net_id);
                    }
                    app_state.hold.clearLocalHold();
                    app_state.throw_gesture.cancel();
                    app_state.ui_state.pushToast("#ff9c54Pickaxe broke.##", .{
                        .r = 240,
                        .g = 128,
                        .b = 64,
                        .a = 255,
                    });
                }
            }
        }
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
        const caps: quests.Capabilities = currentCapabilities(app_state);
        const screen: Vec2 = .{ frame.window.widthf(), frame.window.heightf() };
        app_state.touch.layout = touch_controls.Layout.init(screen, .{
            .has_take = app_state.has_take_prompt and caps.can_pick_up,
            .has_sink = can_sink,
            .has_fly = app_state.ui_state.settings.dev_cheats,
            .has_actions = caps.can_pick_up or caps.can_swing_tool,
            .has_pack = caps.can_open_pack,
            .has_hotbar = caps.show_hotbar,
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
    /// placing (and telling the others in the same world of it), the streaming of the land around
    /// the player (`streamLand`), and incremental GPU mesh synchronization.
    fn stepPlayerAndWorldInteractions(
        frame: *z.Frame,
        app_state: *AppState,
        active: *ServerSession,
        mesh_storage: *meshing.MeshStorage,
        phys_world: *physics.VoxelPhysicsWorld,
        delta_seconds: f32,
    ) void {
        const quest_caps: quests.Capabilities = currentCapabilities(app_state);
        const playing: bool = app_state.ui_state.screen == .in_game and
            !app_state.ui_state.chat_open and !app_state.director.isBlocking();
        const pointer_locked: bool = z.isPointerLocked(frame.input);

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
        const keeps_using: bool = thumbs.held.contains(.use) or
            (pointer_locked and z.isMouseButtonDown(frame.input, .right));

        if (playing) {
            if (z.isKeyPressed(frame.input, .f5)) {
                app_state.use_third_person = !app_state.use_third_person;
                if (app_state.use_third_person) {
                    snapLocalCameraAndHiker(app_state, active, phys_world);
                    app_state.ui_state.pushToast("Camera: #78e09aClose Third-Person## (F5)", .{
                        .r = 96,
                        .g = 212,
                        .b = 128,
                        .a = 255,
                    });
                } else {
                    app_state.camera_frame = null;
                    app_state.ui_state.pushToast("Camera: #ffd264First-Person## (F5)", .{
                        .r = 236,
                        .g = 190,
                        .b = 76,
                        .a = 255,
                    });
                }
            }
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

        // Without the cheats nobody flies: whoever turns them off up there, or comes back to a world saved in flight,
        // comes down. A fall hurts nobody.
        const can_fly: bool = app_state.ui_state.settings.dev_cheats;
        phys_world.flying = phys_world.flying and can_fly;

        var move_forward: f32 = 0.0;
        var move_right: f32 = 0.0;
        var input: physics.PlayerInput = .{};
        if (playing) {
            const key_w: bool = z.isKeyDown(frame.input, .w);
            const key_s: bool = z.isKeyDown(frame.input, .s);
            const key_d: bool = z.isKeyDown(frame.input, .d);
            const key_a: bool = z.isKeyDown(frame.input, .a);
            if (key_w) {
                move_forward += 1.0;
            }
            if (key_s) {
                move_forward -= 1.0;
            }
            if (key_d) {
                move_right += 1.0;
            }
            if (key_a) {
                move_right -= 1.0;
            }
            const goes_up: bool = z.isKeyDown(frame.input, .space) or thumbs.held.contains(.jump);
            const goes_down: bool = quest_caps.can_crouch_sit and
                (z.isKeyDown(frame.input, .c) or thumbs.held.contains(.sink));
            const shift_held: bool = quest_caps.can_sprint and
                (z.isKeyDown(frame.input, .left_shift) or z.isKeyDown(frame.input, .right_shift));
            app_state.input_assembler.sampleFrame(.{
                .key_forward = key_w,
                .key_back = key_s,
                .key_left = key_a,
                .key_right = key_d,
                .key_sprint = shift_held,
                .key_lower = !phys_world.flying and goes_down,
                .key_jump = goes_up,
                .touch_walk = thumbs.move,
                .touch_sprint = quest_caps.can_sprint and thumbs.is_running,
                .touch_jump = thumbs.held.contains(.jump),
            }, delta_seconds);
            input = .{
                .move_forward = move_forward + thumbs.move[1],
                .move_right = move_right + thumbs.move[0],
                .jump_held = goes_up,
                .jump_pressed = z.isKeyPressed(frame.input, .space) or thumbs.pressed.contains(.jump),
                .sprint_held = shift_held or (quest_caps.can_sprint and thumbs.is_running),
                .crouch_held = goes_down,
                .fly_up_held = goes_up,
                .fly_down_held = goes_down,
                .toggle_fly_pressed = can_fly and
                    (z.isKeyPressed(frame.input, .h) or thumbs.tapped.contains(.fly)),
            };
        } else {
            _ = app_state.input_assembler.clearForMenu();
        }

        const jumped_now: bool = input.jump_pressed and phys_world.canJump() and
            app_state.input_assembler.stance.height == .upright;
        if (jumped_now) {
            app_state.voxel_audio.playSfx(app_state.voxel_audio.jump_sfx, app_state.ui_state.settings, 1.0);
        }

        // Fixed 60 Hz `zimrphysics` simulation ticks with live monotonic step-time measurement.
        const pre_step_vel_z: f32 = phys_world.player.linear_velocity[2];
        app_state.phys_accum_sec = @min(app_state.phys_accum_sec + delta_seconds, 0.12);
        // Whoever arrives from far away waits until there is ground to stand on.
        if (!phys_world.flying and !app_state.land.columns.isThereDownTo(blockUnderFeet(phys_world))) {
            app_state.phys_accum_sec = 0.0;
        }
        const phys_step_sec: f32 = 1.0 / 60.0;
        var substep_count: u32 = 0;
        const step_start_ms: f64 = z.monotonicMilliseconds();
        while (app_state.phys_accum_sec >= phys_step_sec and substep_count < 4) : (substep_count += 1) {
            const wish: buttons.Wish = if (playing)
                app_state.input_assembler.consumeWishForStep(phys_step_sec)
            else
                .{ .height = app_state.input_assembler.stance.height };
            const carried_kg: f32 = building.heldWeightKg(&app_state.hold, &app_state.things_store);
            const asked: buttons.Asked = buttons.wishToAsked(
                wish,
                phys_world.yaw_rad,
                carried_kg,
                .aim_forward,
                .{},
            );
            var step_input: physics.PlayerInput = input;
            if (!phys_world.flying) {
                step_input.speed_scale = thing_kinds.speedShare(carried_kg);
                step_input.crouch_held = wish.height != .upright;
                step_input.sprint_held = asked.sprints;
                if (wish.height == .sitting) {
                    step_input.move_forward = 0.0;
                    step_input.move_right = 0.0;
                }
                if (!wish.jump.went_down and wish.height != .upright) {
                    step_input.jump_pressed = false;
                }
            }
            if (app_state.hold.isHolding()) {
                const target_world: [3]f64 = holdTargetWorld(app_state, phys_world, wish.height);
                const kept: bool = app_state.hold.step(
                    &app_state.things_store,
                    phys_world,
                    target_world,
                    phys_step_sec,
                    active.world.world_time_ticks,
                ) catch true;
                if (!kept) {
                    app_state.voxel_audio.playWildernessSfx(.step_wood, app_state.ui_state.settings, 0.84);
                }
            }
            phys_world.stepSimulation(&active.world, step_input, phys_step_sec) catch {
                app_state.phys_accum_sec = 0.0;
                break;
            };
            if (!phys_world.flying) {
                if (quest_caps.zone_bound) |bound| {
                    const p_world: [3]f64 = phys_world.worldPositionF64();
                    const vx: f32 = phys_world.player.linear_velocity[0];
                    const vy: f32 = phys_world.player.linear_velocity[1];
                    const clamp_res: quests.ZoneClampResult = quests.evaluateZoneClamp(
                        bound,
                        .{ p_world[0], p_world[1] },
                        .{ vx, vy },
                    );
                    if (clamp_res.near_rim) {
                        app_state.quest_rim_whisper_s = 2.0;
                    }
                    if (clamp_res.outward_scale < 0.999 or clamp_res.overshoot_m > 0.0) {
                        // Project velocity onto inward normal: damp outward component cleanly without sticky walls.
                        const in_dot: f32 = vx * clamp_res.inward_xy[0] + vy * clamp_res.inward_xy[1];
                        if (in_dot < 0.0) {
                            const remove: f32 = in_dot * (1.0 - clamp_res.outward_scale);
                            phys_world.player.linear_velocity[0] -= clamp_res.inward_xy[0] * remove;
                            phys_world.player.linear_velocity[1] -= clamp_res.inward_xy[1] * remove;
                        }
                        if (clamp_res.overshoot_m > 0.05) {
                            const pull: f32 = @min(clamp_res.overshoot_m * 0.35, 0.25);
                            phys_world.player.position[0] += clamp_res.inward_xy[0] * pull;
                            phys_world.player.position[1] += clamp_res.inward_xy[1] * pull;
                        }
                    }
                }
            }
            app_state.local_hiker.ask(asked);
            app_state.local_hiker.syncFromPhysicsOnWorld(phys_world, &active.world, phys_step_sec);
            input.jump_pressed = false;
            input.toggle_fly_pressed = false;
            app_state.phys_accum_sec -= phys_step_sec;
        }
        const step_elapsed_ms: f32 = @floatCast(@max(z.monotonicMilliseconds() - step_start_ms, 0.0));
        if (substep_count > 0) {
            phys_world.refreshTelemetry(step_elapsed_ms / _f32(substep_count));
        }

        // Solve close centered third-person camera with torso-stabilized reticle and instant wall pullback.
        if (app_state.use_third_person and !phys_world.flying) {
            app_state.third_person_cam.yaw_rad = phys_world.yaw_rad;
            app_state.third_person_cam.pitch_rad = clamp(
                phys_world.pitch_rad,
                -camera.max_pitch_rad,
                camera.max_pitch_rad,
            );
            app_state.camera_frame = app_state.third_person_cam.step(
                app_state.local_hiker.feet(),
                app_state.local_hiker.asked.height,
                &active.world,
                physics.stroke_reach,
                delta_seconds,
            );
        } else {
            app_state.camera_frame = null;
        }

        const world_pos: [3]f64 = phys_world.worldPositionF64();
        app_state.things_store.syncBodies(phys_world, &active.world, &.{world_pos}) catch |err| {
            std.log.warn("cubyz things syncBodies failed: {s}", .{@errorName(err)});
        };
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
            const foot: [3]i32 = blockUnderFeet(phys_world);
            const under: voxel.Block = active.world.getLoadedBlock(foot[0], foot[1], foot[2]) orelse .air;
            break :blk soundOf(&active.assets.blocks.built_ins, under.typ);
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

        app_state.fx.step(&active.world, horiz_speed, grounded, delta_seconds);
        var taken_drop_ids: [32]u32 = undefined;
        var taken_drop_count: usize = 0;
        if (phys_world.stepDynamicDropsCollectionTracked(
            &active.assets.items_reg,
            player_inventory,
            &taken_drop_ids,
            &taken_drop_count,
        ) > 0) {
            app_state.voxel_audio.playSfx(app_state.voxel_audio.pickup_sfx, app_state.ui_state.settings, 1.15);
            for (taken_drop_ids[0..taken_drop_count]) |nid| {
                sendP2pTakeDrop(app_state, nid);
            }
        }

        if (playing) {
            if (app_state.camera_frame) |cam_frame| {
                const ray_origin: Vec3 = cam_frame.aim_ray.originLocal(phys_world.floating_origin);
                const ray_dir: Vec3 = cam_frame.aim_ray.direction;
                app_state.target_block = phys_world.pickTargetBlockFromRay(
                    &active.world,
                    ray_origin,
                    ray_dir,
                    physics.stroke_reach,
                );
                app_state.target_entity = if (app_state.touch.is_in_use)
                    phys_world.pickForThumbFromRay(ray_origin, ray_dir, physics.stroke_reach, app_state.target_block)
                else
                    phys_world.pickDynamicEntityFromRay(ray_origin, ray_dir, physics.stroke_reach);
            } else {
                app_state.target_block = phys_world.pickTargetBlock(&active.world, physics.stroke_reach);
                app_state.target_entity = if (app_state.touch.is_in_use)
                    phys_world.pickForThumb(physics.stroke_reach, app_state.target_block)
                else
                    phys_world.pickDynamicEntity(physics.stroke_reach);
            }
        }

        const holding_cube: bool = building.heldCubeBlockType(
            &app_state.hold,
            &app_state.things_store,
            active.assets.blocks.built_ins,
        ) != null;
        if (playing and holding_cube) {
            if (app_state.target_block) |tb| {
                const aim_origin_world: [3]f64 = if (app_state.camera_frame) |cam_frame|
                    cam_frame.aim_ray.origin_world
                else
                    phys_world.eyePositionWorldF64();
                app_state.cube_placement = building.validatePlacementCell(
                    &active.world,
                    tb.place_block,
                    tb.normal,
                    aim_origin_world,
                    app_state.local_hiker.feet(),
                    physics.player_radius,
                    hiker.capsule_total_height_m,
                );
            } else {
                app_state.cube_placement = null;
            }
        } else {
            app_state.cube_placement = null;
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
        const world_time_sec: f64 = backcountry.worldTimeSec(active.world.world_time_ticks);

        // Update rabbit-snare, ground-pile, trace-inspection, and bark-stripping targets.
        app_state.targeted_snare_id = null;
        app_state.targeted_snare_pile = null;
        app_state.targeted_trace = null;
        app_state.can_strip_bark_trunk = false;
        if (playing) {
            const aim_origin_world: [3]f64 = if (app_state.camera_frame) |cam_frame|
                cam_frame.aim_ray.origin_world
            else
                phys_world.eyePositionWorldF64();
            const aim_dir: Vec3 = if (app_state.camera_frame) |cam_frame|
                cam_frame.aim_ray.direction
            else
                phys_world.lookForward();
            const max_snare_reach: f32 = if (app_state.target_block) |tb|
                @min(physics.hands_reach, tb.distance + 0.15)
            else
                physics.hands_reach;
            if (!app_state.hold.isHolding()) {
                app_state.targeted_snare_id = app_state.rabbit_world.pickTargetedSnare(
                    aim_origin_world,
                    aim_dir,
                    max_snare_reach,
                );
            }
            if (!app_state.hold.isHolding() and app_state.targeted_snare_id == null) {
                var pile_anchor_id: ?things.ThingId = targetedLooseThing(app_state);
                if (pile_anchor_id == null) {
                    if (app_state.target_block) |tb| {
                        if (tb.distance <= physics.hands_reach) {
                            const hit_pt: [3]f64 = .{
                                aim_origin_world[0] + _f64(aim_dir[0]) * _f64(tb.distance),
                                aim_origin_world[1] + _f64(aim_dir[1]) * _f64(tb.distance),
                                aim_origin_world[2] + _f64(aim_dir[2]) * _f64(tb.distance),
                            };
                            var best_d2: f64 = 0.55 * 0.55;
                            for (app_state.things_store.items.items) |*item| {
                                if (item.where != .loose) {
                                    continue;
                                }
                                if (item.kind != .twig and item.kind != .bark_cord) {
                                    continue;
                                }
                                const dx: f64 = item.place[0] - hit_pt[0];
                                const dy: f64 = item.place[1] - hit_pt[1];
                                const dz: f64 = item.place[2] - hit_pt[2];
                                const d2: f64 = dx * dx + dy * dy + dz * dz;
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    pile_anchor_id = item.id;
                                }
                            }
                        }
                    }
                }
                if (pile_anchor_id) |tid| {
                    app_state.targeted_snare_pile = app_state.rabbit_world.findMakeSnarePile(
                        &active.world.terrain_generator,
                        &app_state.things_store,
                        tid,
                    ) catch null;
                }
            }
            if (app_state.target_block) |tb| {
                if (tb.distance <= 4.0 and tb.normal[2] > 0) {
                    const top_pos: [3]f64 = .{
                        (_f64(tb.hit_block[0]) + 0.5) * _f64(voxel.block_m),
                        (_f64(tb.hit_block[1]) + 0.5) * _f64(voxel.block_m),
                        _f64(tb.hit_block[2] + 1) * _f64(voxel.block_m),
                    };
                    app_state.targeted_trace = app_state.rabbit_world.inspectTraceAt(
                        &active.world.terrain_generator,
                        top_pos,
                        world_time_sec,
                    ) catch null;
                }
            }
            app_state.can_strip_bark_trunk = isBarkStripTrunk(app_state, active, held_stack);
        }

        // Scroll wheel adjusts physical carry distance while holding an object.
        if (playing and app_state.hold.isHolding()) {
            const wheel: Vec2 = frame.input.mouse.current_wheel;
            const wheel_delta: f32 = wheel[1] - wheel[0];
            if (@abs(wheel_delta) > 0.05) {
                app_state.hold.adjustDistance(wheel_delta * 0.16);
            }
        }
        if (!keeps_using) {
            app_state.skip_rmb_release_once = false;
        }
        if (!playing) {
            app_state.throw_gesture.cancel();
            app_state.hold.throw_charge = 0.0;
        }

        const e_pressed: bool = z.isKeyPressed(frame.input, .e) or thumbs.pressed.contains(.take);
        const e_down: bool = z.isKeyDown(frame.input, .e) or thumbs.held.contains(.take);
        const q_pressed: bool = !app_state.touch.is_in_use and pointer_locked and z.isKeyPressed(frame.input, .q);
        const q_down: bool = !app_state.touch.is_in_use and pointer_locked and z.isKeyDown(frame.input, .q);
        const aim_dir_now: Vec3 = if (app_state.camera_frame) |cam_frame|
            cam_frame.aim_ray.direction
        else
            phys_world.lookForward();

        // Option A: `RMB` grabs loose ground objects into `Hold`, or starts tap-drop / hold-throw
        // when holding an object or wielding a droppable/throwable hotbar item (`Q` works on any slot).
        var grabbed_this_frame: bool = false;
        if (playing and currentCapabilities(app_state).can_pick_up and !app_state.hold.isHolding() and
            !app_state.throw_gesture.isActive() and uses_item)
        {
            const matches_on_wood: bool = held_item_id == bi.matches and isWoodInReach(app_state);
            const has_caught_snare: bool = if (app_state.targeted_snare_id) |snare_tid|
                if (app_state.rabbit_world.findSnareByThingId(snare_tid)) |s| s.state == .caught else false
            else
                false;
            const can_grab_now: bool = has_caught_snare or
                (app_state.targeted_snare_pile == null and
                    !matches_on_wood and
                    (targetedLooseThing(app_state) != null or targetedGrabbableBody(app_state) != null));
            if (can_grab_now and grabTargetedObject(app_state, active, phys_world, world_pos)) {
                app_state.skip_rmb_release_once = true;
                grabbed_this_frame = true;
            }
        }

        // One pair of hands: they hear what each button asks for, and tell what begins now and what is done.
        var news: hands.News = .{};
        var use_act_now: ?hands.Act = null;
        if (playing) {
            var asks: hands.Asks = asksOfHands(app_state, active, held_stack);
            use_act_now = asks.get(.use).act;
            const hit: *hands.Ask = asks.getPtr(.hit);
            hit.is_pressed = hits;
            hit.is_down = keeps_hitting;
            const use: *hands.Ask = asks.getPtr(.use);
            use.is_pressed = uses_item and !grabbed_this_frame;
            use.is_down = keeps_using and !app_state.skip_rmb_release_once;
            const take: *hands.Ask = asks.getPtr(.take);
            take.is_pressed = e_pressed;
            take.is_down = e_down;
            if (uses_item and !grabbed_this_frame and use.act == null and !app_state.hold.isHolding()) {
                tellWhyNoTrap(app_state, held_item_id);
            }
            news = app_state.hands.step(asks, delta_seconds);
        }

        // Start & step `ThrowGesture`: tap `RMB` (<0.24 s) drops gently; hold `RMB` charges and throws.
        if (playing) {
            if (!grabbed_this_frame and !app_state.throw_gesture.isActive()) {
                if (app_state.hold.isHolding() and uses_item and !app_state.skip_rmb_release_once) {
                    app_state.throw_gesture.start(.held_object);
                    app_state.throw_from_q = false;
                } else if (!app_state.hold.isHolding()) {
                    if (q_pressed and !held_stack.isEmpty()) {
                        app_state.throw_gesture.start(.hotbar_item);
                        app_state.throw_from_q = true;
                    } else if (uses_item and
                        !app_state.skip_rmb_release_once and
                        use_act_now == null and
                        app_state.targeted_snare_id == null and
                        app_state.targeted_snare_pile == null and
                        building.isDroppableHotbarItem(&active.assets.items_reg, held_stack))
                    {
                        app_state.throw_gesture.start(.hotbar_item);
                        app_state.throw_from_q = false;
                    }
                }
            }
            if (app_state.throw_gesture.isActive()) {
                const invalid_mode: bool =
                    (app_state.throw_gesture.mode == .held_object and !app_state.hold.isHolding()) or
                    (app_state.throw_gesture.mode == .hotbar_item and held_stack.isEmpty());
                if (hits or e_pressed or invalid_mode) {
                    app_state.throw_gesture.cancel();
                    app_state.hold.throw_charge = 0.0;
                } else {
                    const gesture_down: bool = if (app_state.throw_from_q) q_down else keeps_using;
                    const charge_before: f32 = app_state.throw_gesture.chargeFraction();
                    const active_mode: building.ThrowGesture.Mode = app_state.throw_gesture.mode;
                    const release: building.ThrowGesture.Release = app_state.throw_gesture.step(
                        gesture_down,
                        delta_seconds,
                    );
                    app_state.hold.throw_charge = if (app_state.throw_gesture.mode == .held_object)
                        app_state.throw_gesture.chargeFraction()
                    else
                        0.0;
                    if (release == .tap_drop) {
                        if (active_mode == .held_object) {
                            const was_body_eid: u32 = app_state.hold.body_entity_id;
                            const was_body_kind: physics.DynamicBodyKind = app_state.hold.body_kind;
                            _ = app_state.hold.layDown(
                                &app_state.things_store,
                                phys_world,
                                active.world.world_time_ticks,
                            );
                            if (was_body_eid != 0) {
                                afterReleaseHeldBody(app_state, was_body_eid, was_body_kind, null);
                            }
                            app_state.voxel_audio.playWildernessSfx(.step_wood, app_state.ui_state.settings, 0.90);
                        } else {
                            _ = dropOrThrowSlotItems(app_state, selected_slot, 1, null);
                        }
                    } else if (release == .charged_throw) {
                        if (active_mode == .held_object) {
                            if (app_state.hold.throwHeld(
                                &app_state.things_store,
                                phys_world,
                                .{ aim_dir_now[0], aim_dir_now[1], aim_dir_now[2] },
                                charge_before,
                                active.world.world_time_ticks,
                            ) catch |err| blk: {
                                std.log.warn("cubyz throwHeld failed: {s}", .{@errorName(err)});
                                break :blk null;
                            }) |outcome| {
                                if (outcome.thing_id == things.invalid_id and outcome.body_entity_id != 0) {
                                    afterReleaseHeldBody(
                                        app_state,
                                        outcome.body_entity_id,
                                        outcome.body_kind,
                                        outcome.launch_vel,
                                    );
                                }
                                app_state.fx.triggerSwing();
                                app_state.voxel_audio.playWildernessSfx(
                                    .step_wood,
                                    app_state.ui_state.settings,
                                    1.12,
                                );
                            }
                        } else {
                            _ = dropOrThrowSlotItems(app_state, selected_slot, 1, charge_before);
                        }
                    }
                }
            } else {
                app_state.hold.throw_charge = 0.0;
            }
        }
        if (news.begun) |act| {
            // What has its effect at once swings the arm itself, where it succeeds.
            if (act.lands_s > 0.0 and !act.needs_holding) {
                app_state.fx.swingFor(2.0 * act.lands_s);
            }
        }
        const long_work: ?hands.Act.Kind = app_state.hands.longWork();
        app_state.fx.is_at_work = long_work != null;
        if (long_work != null and app_state.fx.swing_progress == 0.0) {
            // A bite, or a turn of the cord, and the next one.
            app_state.fx.swingFor(0.4);
            const pitch: f32 = 0.92 + 0.06 * _f32(app_state.frame_counter % 4);
            if (long_work == .eat) {
                app_state.voxel_audio.playWildernessSfx(.eat_crunch, app_state.ui_state.settings, pitch);
            } else if (long_work == .make_snare or long_work == .dismantle_snare or
                long_work == .strip_bark or long_work == .twist_cord)
            {
                app_state.voxel_audio.playWildernessSfx(.flag_tie, app_state.ui_state.settings, pitch);
            }
        }
        const landed: ?hands.Act.Kind = if (news.landed) |act| act.kind else null;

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

            // `E` / `BAG`: stows what is held in `Hold`, harvests & stows caught snares, stows
            // targeted loose `Thing`s (twigs, bark cord, tools, rabbit) or dropped pickaxes, and
            // falls through to backcountry firewood, food, stones, flags, fish traps, and berries.
            if (landed == .take) {
                var took_thing: bool = false;
                if (app_state.hold.isHolding()) {
                    took_thing = stowHeldObject(app_state, active, phys_world, player_inventory);
                } else {
                    if (app_state.targeted_snare_id) |snare_tid| {
                        if (app_state.rabbit_world.findSnareByThingId(snare_tid)) |snare| {
                            if (snare.state == .caught) {
                                const meat_id_opt: ?things.ThingId = app_state.rabbit_world.harvestCaughtSnare(
                                    &app_state.things_store,
                                    phys_world,
                                    snare_tid,
                                    active.world.world_time_ticks,
                                    &.{world_pos},
                                ) catch |err| blk: {
                                    std.log.warn("cubyz harvest snare stow failed: {s}", .{@errorName(err)});
                                    break :blk null;
                                };
                                if (meat_id_opt) |meat_id| {
                                    sendP2pRabbitAction(app_state, .{
                                        .kind = .harvest_snare,
                                        .snare_thing_id = snare_tid,
                                        .spawned_id_0 = meat_id,
                                    });
                                    const stowed: bool = if (player_inventory) |inv|
                                        building.stowThingIntoInventory(
                                            &app_state.things_store,
                                            phys_world,
                                            &active.assets.blocks,
                                            &active.assets.items_reg,
                                            inv,
                                            meat_id,
                                        ) == .stowed
                                    else
                                        false;
                                    if (!stowed) {
                                        _ = app_state.hold.take(
                                            &app_state.things_store,
                                            phys_world,
                                            meat_id,
                                            app_state.p2p.my_hiker_index,
                                            active.world.world_time_ticks,
                                        ) catch |err| blk: {
                                            std.log.warn("cubyz hold fallback rabbit failed: {s}", .{@errorName(err)});
                                            break :blk false;
                                        };
                                    }
                                    took_thing = true;
                                    app_state.is_kept = false;
                                    app_state.e_interact_consumed = true;
                                    app_state.targeted_snare_id = null;
                                    app_state.voxel_audio.playWildernessSfx(
                                        .snare_snap,
                                        app_state.ui_state.settings,
                                        1.05,
                                    );
                                    app_state.ui_state.pushToast(
                                        if (stowed)
                                            "Stowed #78e09aRaw Rabbit## from snare."
                                        else
                                            "Took #78e09aRaw Rabbit## from snare.",
                                        .{ .r = 104, .g = 216, .b = 148, .a = 255 },
                                    );
                                }
                            }
                        }
                    }
                    if (!took_thing) {
                        if (targetedLooseThing(app_state)) |tid| {
                            if (player_inventory) |inv| {
                                const stow_res: building.StowOutcome = building.stowThingIntoInventory(
                                    &app_state.things_store,
                                    phys_world,
                                    &active.assets.blocks,
                                    &active.assets.items_reg,
                                    inv,
                                    tid,
                                );
                                switch (stow_res) {
                                    .stowed => |info| {
                                        noteQuestFact(app_state, .picked_up_item);
                                        took_thing = true;
                                        app_state.is_kept = false;
                                        app_state.e_interact_consumed = true;
                                        app_state.voxel_audio.playSfx(
                                            app_state.voxel_audio.pickup_sfx,
                                            app_state.ui_state.settings,
                                            1.12,
                                        );
                                        var sbuf: [96]u8 = undefined;
                                        const msg: []const u8 = bufPrint(
                                            &sbuf,
                                            "Picked up #78e09a{s}##",
                                            .{info.label},
                                        ) catch "Picked up item";
                                        app_state.ui_state.pushToast(msg, .{ .r = 104, .g = 208, .b = 136, .a = 255 });
                                    },
                                    .not_stowable => {
                                        took_thing = true;
                                        app_state.e_interact_consumed = true;
                                        app_state.ui_state.pushToast(
                                            "#b8cbe0Too large for pack — [RMB] Grab##",
                                            .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                                        );
                                    },
                                    .inventory_full => {
                                        took_thing = true;
                                        app_state.e_interact_consumed = true;
                                        app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                                            .r = 228,
                                            .g = 86,
                                            .b = 76,
                                            .a = 255,
                                        });
                                    },
                                    .missing => {},
                                }
                            }
                        }
                    }
                    if (!took_thing) {
                        if (targetedGrabbableBody(app_state)) |hit| {
                            if (hit.kind == .item_drop) {
                                if (player_inventory) |inv| {
                                    const label: []const u8 = if (phys_world.findDynamicBodyEntry(hit.entity_id)) |e|
                                        if (e.dropped_tool != null)
                                            "Forged Pickaxe"
                                        else
                                            active.assets.items_reg.specOf(e.item_id).display_name
                                    else
                                        "Item";
                                    var net_id: u32 = 0;
                                    const res: physics.VoxelPhysicsWorld.CollectDropOutcome =
                                        phys_world.collectDynamicDropByEntityId(
                                            hit.entity_id,
                                            &active.assets.items_reg,
                                            inv,
                                            &net_id,
                                        );
                                    switch (res) {
                                        .collected => {
                                            if (net_id != 0) {
                                                sendP2pTakeDrop(app_state, net_id);
                                            }
                                            took_thing = true;
                                            app_state.is_kept = false;
                                            app_state.e_interact_consumed = true;
                                            app_state.voxel_audio.playSfx(
                                                app_state.voxel_audio.pickup_sfx,
                                                app_state.ui_state.settings,
                                                1.12,
                                            );
                                            var sbuf: [96]u8 = undefined;
                                            const msg: []const u8 = bufPrint(
                                                &sbuf,
                                                "Picked up #78e09a{s}##",
                                                .{label},
                                            ) catch "Picked up item";
                                            app_state.ui_state.pushToast(
                                                msg,
                                                .{ .r = 104, .g = 208, .b = 136, .a = 255 },
                                            );
                                        },
                                        .inventory_full => {
                                            took_thing = true;
                                            app_state.e_interact_consumed = true;
                                            app_state.ui_state.pushToast("#ff8474Backpack is full.##", .{
                                                .r = 228,
                                                .g = 86,
                                                .b = 76,
                                                .a = 255,
                                            });
                                        },
                                        .missing => {},
                                    }
                                }
                            }
                        }
                    }
                }
                if (!took_thing) {
                    if (player_inventory) |inv| {
                        var stripped_bush: ?world_sim.Edit = null;
                        var taken: ?backcountry.Taken = null;
                        const outcome: backcountry.InteractOutcome = app_state.bc.interactWithTarget(
                            &active.world,
                            phys_world,
                            &active.assets.items_reg,
                            inv,
                            app_state.target_block,
                            app_state.target_entity,
                            &stripped_bush,
                            &taken,
                        );
                        if (taken) |what| {
                            tellOfTaken(app_state, what);
                        }
                        switch (outcome) {
                            .none => {},
                            .picked_up_item => |picked| {
                                app_state.e_interact_consumed = true;
                                noteQuestFact(app_state, .picked_up_item);
                                app_state.voxel_audio.playSfx(
                                    app_state.voxel_audio.pickup_sfx,
                                    app_state.ui_state.settings,
                                    1.12,
                                );
                                if (stripped_bush) |edit| {
                                    noteQuestFact(app_state, .foraged_berries);
                                    _ = applyEdit(app_state, edit);
                                    sendEdit(app_state, edit);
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
        }

        if (playing and (pointer_locked or app_state.touch.is_in_use)) {
            // Emergency Bow Drill friction ignition while holding LMB on a dry twig (3.0 s).
            if (held_item_id == bi.bow_drill and !app_state.hold.isHolding()) {
                const bow_ignited: bool = app_state.bc.stepBowDrill(
                    phys_world,
                    app_state.target_entity,
                    keeps_hitting,
                    delta_seconds,
                );
                if (bow_ignited) {
                    noteQuestFact(app_state, .lit_fire);
                    app_state.voxel_audio.playWildernessSfx(.match_strike, app_state.ui_state.settings, 0.88);
                    app_state.ui_state.pushToast("#ffb854Bow drill ember caught!##", .{
                        .r = 248,
                        .g = 166,
                        .b = 64,
                        .a = 255,
                    });
                    if (app_state.target_entity) |hit| {
                        tellOfFire(app_state, hit, true);
                    }
                }
            } else {
                app_state.bc.bow_drill_progress = 0.0;
            }

            if (landed == .blow) {
                const is_phys_tool: bool = app_state.hold.isHolding();
                const striker: hands.Striker = if (is_phys_tool)
                    building.heldStriker(&app_state.hold, &app_state.things_store, phys_world) orelse .hand
                else
                    strikerOf(&active.assets.items_reg, held_stack);
                if (held_item_id == bi.machete or striker == .machete) {
                    noteQuestFact(app_state, .swung_machete);
                }
                const stuff: ?hands.Stuff = stuffBeforeBlow(app_state, active);
                if (news.is_first) {
                    app_state.blade_put_to = stuff orelse .growth;
                }
                if (!is_phys_tool and thingBeforeBlow(app_state) != null) {
                    const thing: physics.EntityRayHit = thingBeforeBlow(app_state).?;
                    // Only the blow of a press pushes it, or a hand that goes on digging would strew the firewood.
                    if (news.is_first) {
                        phys_world.pushTargetedEntity(thing, if (thing.kind.isFirewood()) 18.0 else 180.0);
                        if (app_state.p2p.role == .guest and thing.kind.isFirewood()) {
                            if (app_state.bc.findWoodIndexByPhysId(thing.entity_id)) |w_idx| {
                                app_state.bc.firewoods.items[w_idx].needs_settle_report = true;
                            }
                        }
                        app_state.voxel_audio.playWildernessSfx(
                            if (thing.kind.isFirewood()) .branch_clatter else .cairn_clink,
                            app_state.ui_state.settings,
                            0.94,
                        );
                    }
                } else if (app_state.target_block) |target| {
                    // The eyes may have moved on since the arm went out.
                    if (stuff != null and strikesOn(app_state, striker, stuff.?)) {
                        strikeBlock(app_state, player_inventory, striker, is_creative, target);
                        if (is_phys_tool and !is_creative) {
                            consumeHeldBodyToolDurability(app_state, phys_world);
                        }
                    }
                }
            } else if (landed != null and landed != .take) {
                var consumed_item: bool = false;

                if (landed == .set_cube) {
                    if (app_state.hold.isHolding()) {
                        if (app_state.cube_placement) |place| {
                            app_state.throw_gesture.cancel();
                            if (weldHeldCubeAt(app_state, place)) {
                                noteQuestFact(app_state, .welded_cube);
                            }
                        }
                    } else if (app_state.target_block) |target| {
                        const has_cube: bool =
                            setBlockDown(app_state, player_inventory, is_creative, target.place_block);
                        if (!has_cube and news.is_first) {
                            app_state.ui_state.pushToast(
                                "#b8cbe0No blocks in the pack to set down.##",
                                .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                            );
                        }
                    }
                } else if (landed == .strike_match) {
                    // The hand may have turned to another thing, and the eyes to another place, since it was struck.
                    if (held_item_id == bi.matches and isWoodInReach(app_state)) {
                        const wood: physics.EntityRayHit = app_state.target_entity.?;
                        const res: backcountry.MatchIgniteResult =
                            app_state.bc.igniteWoodAtWorldHit(phys_world, wood, 0.34, 0.45);
                        if (res == .ignited or res == .fizzled_wet_or_thick) {
                            if (res == .ignited) {
                                noteQuestFact(app_state, .lit_fire);
                            }
                            tellOfFire(app_state, wood, res == .ignited);
                            consumed_item = true;
                            app_state.voxel_audio.playWildernessSfx(
                                if (res == .ignited) .match_strike else .steam_hiss,
                                app_state.ui_state.settings,
                                if (res == .ignited) 1.04 else 0.96,
                            );
                            if (res == .fizzled_wet_or_thick) {
                                app_state.ui_state.pushToast(
                                    "#b8cbe0Too thick or damp -- start with dry twigs.##",
                                    .{ .r = 164, .g = 186, .b = 208, .a = 255 },
                                );
                            }
                        }
                    }
                } else if (landed == .make_snare) {
                    if (app_state.targeted_snare_pile) |pile| {
                        const snare_id_opt: ?things.ThingId = app_state.rabbit_world.buildSnareFromPile(
                            &app_state.things_store,
                            phys_world,
                            pile,
                            active.world.world_time_ticks,
                            &.{world_pos},
                        ) catch null;
                        if (snare_id_opt) |snare_id| {
                            noteQuestFact(app_state, .armed_rabbit_snare);
                            sendP2pRabbitAction(app_state, .{
                                .kind = .build_snare,
                                .snare_thing_id = snare_id,
                                .pos_f64 = pile.center_pos,
                                .yaw_f32 = pile.facing_yaw,
                            });
                            app_state.is_kept = false;
                            app_state.targeted_snare_pile = null;
                            app_state.voxel_audio.playWildernessSfx(
                                .snare_snap,
                                app_state.ui_state.settings,
                                1.02,
                            );
                            app_state.ui_state.pushToast(
                                "#78e09aRabbit Snare set in place.##",
                                .{ .r = 104, .g = 208, .b = 136, .a = 255 },
                            );
                        }
                    }
                } else if (landed == .dismantle_snare) {
                    if (app_state.targeted_snare_id) |snare_tid| {
                        const res_opt: ?rabbits.DismantleResult = app_state.rabbit_world.dismantleArmedSnare(
                            &app_state.things_store,
                            phys_world,
                            snare_tid,
                            active.world.world_time_ticks,
                            &.{world_pos},
                        ) catch null;
                        if (res_opt) |res| {
                            sendP2pRabbitAction(app_state, .{
                                .kind = .dismantle_snare,
                                .snare_thing_id = snare_tid,
                                .spawned_id_0 = res.twig_ids[0],
                                .spawned_id_1 = res.twig_ids[1],
                            });
                            app_state.is_kept = false;
                            app_state.targeted_snare_id = null;
                            app_state.voxel_audio.playWildernessSfx(
                                .branch_clatter,
                                app_state.ui_state.settings,
                                1.08,
                            );
                            app_state.ui_state.pushToast(
                                "#d8c088Snare dismantled (2 twigs dropped).##",
                                .{ .r = 216, .g = 192, .b = 136, .a = 255 },
                            );
                        }
                    }
                } else if (landed == .strip_bark) {
                    if (app_state.can_strip_bark_trunk) {
                        if (app_state.target_block) |target| {
                            const spawn_pos: [3]f64 = .{
                                (_f64(target.place_block[0]) + 0.5) * _f64(voxel.block_m) +
                                    _f64(target.normal[0]) * 0.28,
                                (_f64(target.place_block[1]) + 0.5) * _f64(voxel.block_m) +
                                    _f64(target.normal[1]) * 0.28,
                                (_f64(target.place_block[2]) + 0.5) * _f64(voxel.block_m),
                            };
                            const cord_id_opt: ?things.ThingId = app_state.things_store.spawn(
                                phys_world,
                                .bark_cord,
                                .loose,
                                spawn_pos,
                                physics.quat_identity,
                                .{},
                                active.world.world_time_ticks,
                                &.{world_pos},
                            ) catch null;
                            if (cord_id_opt != null) {
                                noteQuestFact(app_state, .made_bark_cord);
                                app_state.is_kept = false;
                                app_state.voxel_audio.playWildernessSfx(
                                    .flag_tie,
                                    app_state.ui_state.settings,
                                    0.98,
                                );
                                app_state.ui_state.pushToast(
                                    "Stripped #d8c088Bark Cord##",
                                    .{ .r = 216, .g = 192, .b = 136, .a = 255 },
                                );
                            }
                        }
                    }
                } else if (landed == .twist_cord) {
                    if (held_item_id == bi.plant_fiber) {
                        const drop_pose: backcountry.FreeformDropPose = app_state.bc.computeFreeformDropPose(
                            phys_world,
                            app_state.target_block,
                            app_state.target_entity,
                        );
                        const cord_id_opt: ?things.ThingId = app_state.things_store.spawn(
                            phys_world,
                            .bark_cord,
                            .loose,
                            drop_pose.world_pos,
                            drop_pose.rot,
                            .{},
                            active.world.world_time_ticks,
                            &.{world_pos},
                        ) catch null;
                        if (cord_id_opt != null) {
                            noteQuestFact(app_state, .made_bark_cord);
                            consumed_item = true;
                            app_state.is_kept = false;
                            app_state.voxel_audio.playWildernessSfx(
                                .flag_tie,
                                app_state.ui_state.settings,
                                1.06,
                            );
                            app_state.ui_state.pushToast(
                                "Twisted #d8c088Bark Cord##",
                                .{ .r = 216, .g = 192, .b = 136, .a = 255 },
                            );
                        }
                    }
                } else if (held_item_id) |id| {
                    if (id == bi.cooked_rabbit or
                        id == bi.cooked_trout or
                        id == bi.charred_meat or
                        id == bi.wild_berries)
                    {
                        const fills_for_min: f32 = if (id == bi.cooked_rabbit)
                            40.0
                        else if (id == bi.cooked_trout)
                            20.0
                        else if (id == bi.charred_meat)
                            10.0
                        else
                            7.0;
                        app_state.bc.vitals.needs.eat(fills_for_min);
                        noteQuestFact(app_state, .ate_food);
                        consumed_item = true;
                        app_state.voxel_audio.playWildernessSfx(
                            .eat_crunch,
                            app_state.ui_state.settings,
                            1.02,
                        );
                    } else if (id == bi.trail_flag) {
                        if (app_state.target_block) |target| {
                            if (target.distance <= 4.0 and target.normal[2] == 0) {
                                const day_num: u16 = @intCast(@min(active.world.world_time_ticks / 24000, 65535));
                                const flag_outcome: backcountry.PlaceFlagOutcome = app_state.bc.placeTrailFlag(
                                    &active.world,
                                    target.hit_block,
                                    target.normal,
                                    day_num,
                                );
                                if (flag_outcome != .none) {
                                    noteQuestFact(app_state, .tied_trail_flag);
                                    app_state.fx.triggerSwing();
                                    consumed_item = flag_outcome == .placed;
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
                    } else if (id == bi.fish_trap) {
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
                                    noteQuestFact(app_state, .placed_fish_trap);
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
                                }
                            }
                        }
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
            }
        }

        app_state.bc.is_guest = app_state.p2p.role == .guest and app_state.p2p.welcome_received;
        app_state.rabbit_world.is_guest = app_state.bc.is_guest;
        app_state.bc.other_count = 0;
        for (app_state.fx.remote_hikers) |remote_hiker| {
            if (remote_hiker.active) {
                app_state.bc.others_m[app_state.bc.other_count] = remote_hiker.world_pos;
                app_state.bc.other_count += 1;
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

        var rabbit_players_buf: [1 + entities_fx.max_remote_hikers]rabbits.PlayerPresence = undefined;
        var rabbit_player_count: usize = 1;
        rabbit_players_buf[0] = .{
            .pos = world_pos,
            .is_crouched = app_state.input_assembler.stance.height != .upright,
            .is_sprinting = input.sprint_held,
        };
        for (app_state.fx.remote_hikers) |remote_hiker| {
            if (remote_hiker.active and rabbit_player_count < rabbit_players_buf.len) {
                rabbit_players_buf[rabbit_player_count] = .{
                    .pos = remote_hiker.world_pos,
                    .is_crouched = (remote_hiker.flags & net_protocol.P2pHikerFlags.crouching) != 0,
                    .is_sprinting = (remote_hiker.flags & net_protocol.P2pHikerFlags.sprinting) != 0,
                };
                rabbit_player_count += 1;
            }
        }
        const rabbit_events: rabbits.StepEvents = if (quest_caps.show_world_rabbits_and_tracks)
            app_state.rabbit_world.step(
                &active.world.terrain_generator,
                world_time_sec,
                delta_seconds,
                rabbit_players_buf[0..rabbit_player_count],
            ) catch |err| blk: {
                std.log.warn("cubyz rabbit_world step failed: {s}", .{@errorName(err)});
                break :blk .{};
            }
        else
            .{};
        if (rabbit_events.live_catches > 0) {
            app_state.is_kept = false;
            app_state.voxel_audio.playWildernessSfx(.snare_snap, app_state.ui_state.settings, 0.94);
            broadcastP2pRabbitsSync(app_state);
        } else if (rabbit_events.new_catches > 0) {
            app_state.is_kept = false;
            broadcastP2pRabbitsSync(app_state);
        }
        if (rabbit_events.rabbits_bolted > 0) {
            app_state.voxel_audio.playWildernessSfx(.leaf_slash, app_state.ui_state.settings, 1.35);
        }

        stepFalls(app_state, delta_seconds);
        if (streamLand(app_state, active, mesh_storage, phys_world)) |_| {
            app_state.land_failure = null;
        } else |err| {
            // It comes back with each frame, and a page shows each line that is logged over the game.
            const is_new: bool = app_state.land_failure == null or app_state.land_failure.? != err;
            app_state.land_failure = err;
            if (is_new) {
                std.log.warn("cubyz streaming failed: {s}", .{@errorName(err)});
            }
        }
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
    /// takes in which worlds have a save here: a browser goes looking for them, and answers later.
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
            .local_hiker = hiker.Hiker.init(allocator, .{ 0.0, 0.0, 0.0 }, 0.0),
            .things_store = things.ThingStore.init(allocator),
            .rabbit_world = rabbits.RabbitWorld.init(allocator, 0),
            .worker_result_buf = worker_buf,
            .ws_recv_buf = ws_buf,
            .p2p = P2pCoopLink.initSolo(allocator),
            .land = land.Land.init(allocator),
            .falls = felling.Falls.init(allocator),
            .saves = save_queue.SaveQueue.init(allocator),
        };
        takeKeptName(app_state);
        if (comptime z.host.kind == .web) {
            app_state.opfs_list_handle = z.web.storage.listFiles(world_list.folder);
            // A page takes the files that are dropped on it only once it has a button for them. The worlds screen puts
            // it in its place.
            z.userfile.setPickerRect(0.0, 0.0, 0.0, 0.0, ".cubyzsave");
        } else {
            var room: [world_list.longest_listing]u8 = undefined;
            app_state.ui_state.worlds.takeIn(z.loadValue(save_list_key, &room) orelse "");
            selectLastWorld(app_state);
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
        const began_ms: f64 = z.monotonicMilliseconds();
        app_state.last_frame.whole_ms = @floatCast(began_ms - app_state.frame_began_ms);
        app_state.last_frame.gpu_ms = @floatCast(z.wgpu.gpuMs());
        app_state.smoothed_gpu_ms = app_state.smoothed_gpu_ms * 0.90 + app_state.last_frame.gpu_ms * 0.10;
        app_state.frame_began_ms = began_ms;
        app_state.costs.step(app_state.last_frame);
        if (app_state.ui_state.screen != .frame_costs) {
            app_state.costs.stop();
        }
        defer {
            app_state.last_frame.cpu_ms = @floatCast(z.monotonicMilliseconds() - began_ms);
            app_state.smoothed_cpu_ms = app_state.smoothed_cpu_ms * 0.90 + app_state.last_frame.cpu_ms * 0.10;
        }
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

        openAsSaved(frame, app_state);
        pollOpfsAndUserfileImports(frame, app_state);
        pollRemoteServerLink(frame, app_state, delta_seconds);
        pollP2pCoop(frame, app_state, delta_seconds);
        // Friends in this world, and one who is just coming in, need its game also while its player looks elsewhere.
        if (comptime z.host.is_browser) {
            z.runWhileHidden(app_state.p2p.role != .none);
        }

        if (comptime z.host.kind == .headless) {
            if (app_state.frame_counter == 10 and app_state.session == null) {
                app_state.did_auto_launch = true;
                launchSelectedWorld(frame, app_state, app_state.ui_state.selected_world_index);
            }
        } else if (!app_state.did_auto_launch and app_state.session == null and app_state.opening == null) {
            const list_ready: bool = if (comptime z.host.kind == .web) app_state.opfs_list_handle == 0 else true;
            if (list_ready) {
                app_state.did_auto_launch = true;
                launchSelectedWorld(frame, app_state, app_state.ui_state.selected_world_index);
            }
        }

        // Not while a tree falls: what is in the air is in no save.
        if (app_state.keep_in_s <= 0.0 and app_state.falls.list.items.len == 0) {
            keepByItself(app_state);
        }

        // The mouse steers only while one plays. Every menu lets go of it, also one that stops the world.
        const is_steering: bool = app_state.ui_state.screen == .in_game and
            !app_state.ui_state.chat_open and !app_state.director.isBlocking();
        if (!is_steering and (z.isPointerLocked(frame.input) or z.isCursorHidden(frame.input))) {
            z.enableCursor(frame.input);
        }
        if (!is_steering) {
            app_state.hands.letGo();
            app_state.throw_gesture.cancel();
            app_state.hold.throw_charge = 0.0;
        }

        // Advance active title splash / in-engine cutscene / MPEG-1 video clip & 1.2 s hold-to-skip (D4=A).
        const cutscene_skip_held: bool = app_state.director.isBlocking() and !app_state.ui_state.chat_open and
            (z.isKeyDown(frame.input, .escape) or z.isKeyDown(frame.input, .space) or
                (app_state.touch.is_in_use and (z.getTouchPointCount(frame.input) > 0 or
                    z.isMouseButtonDown(frame.input, .left))));
        const cutscene_music_vol: f32 = clamp(
            app_state.ui_state.settings.master_volume * app_state.ui_state.settings.music_volume,
            0.0,
            1.0,
        );
        app_state.director.step(
            app_state.allocator,
            &app_state.voxel_audio.audio,
            frame.audio_device,
            delta_seconds,
            cutscene_skip_held,
            cutscene_music_vol,
        );

        var ambient_targets: wilderness_audio.AmbientMixTargets = .{ .wind_level = 0.25 };
        if (app_state.session) |*active| {
            // Whoever is alone looks for friends while the page is hidden, and grows neither hungry nor cold meanwhile.
            const has_friends: bool = app_state.p2p.playerCount() > 1;
            const is_lived_in: bool = has_friends or !frame.window.hidden;
            const world_active: bool = is_lived_in and
                app_state.ui_state.screen.worldGoesOn(has_friends) and
                !app_state.director.freezeWorldSim(has_friends);
            if (world_active) {
                if (app_state.ui_state.screen != .pause) {
                    app_state.is_archive_current = false;
                }
                app_state.is_kept = false;
                app_state.keep_in_s -= delta_seconds;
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
                        ambient_targets.brook_level = @max(
                            ambient_targets.brook_level,
                            app_state.world_renderer.stream_fluid.activeAudioBoost(),
                        );
                    }
                }
                stepQuestStateForFrame(app_state, frame, delta_seconds);
            }
        }
        const audio_duck: f32 = app_state.director.audioDuckScale();
        app_state.voxel_audio.wilderness.stepAmbient(
            &app_state.voxel_audio.audio.sounds,
            app_state.ui_state.settings.master_volume * audio_duck,
            app_state.ui_state.settings.music_volume,
            ambient_targets,
            delta_seconds,
        );
        if (frame.window.hidden) {
            return;
        }

        z.clearViewport(frame, .{ .r = 10, .g = 14, .b = 22, .a = 255 });
        const has_3d_world: bool = app_state.session != null and app_state.phys_world != null;
        if (has_3d_world) {
            const active: *ServerSession = &app_state.session.?;
            const phys_world: *const physics.VoxelPhysicsWorld = &app_state.phys_world.?;
            const held_stack: items.ItemStack = selectedHotbarStack(app_state, active);
            const atmosphere: renderer.AtmospherePalette = renderer.evaluateAtmosphere(app_state.ui_state.day_phase);
            const toward_sun: [3]f32 = .{ atmosphere.sun_dir[0], atmosphere.sun_dir[1], atmosphere.sun_dir[2] };
            const cutscene_view: ?cutscenes.LocalViewOverride =
                app_state.director.localViewOverride(app_state.ui_state.settings.fov_degrees);
            const adapt_eye_pos: [3]f64 = if (cutscene_view) |cv|
                cv.camera_frame.eye_world
            else
                phys_world.eyePositionWorldF64();
            app_state.eye.step(&active.world, adapt_eye_pos, toward_sun, delta_seconds);
            const stroke: ?world_sim.Edit = if (app_state.target_block) |target|
                active.world.strokeAt(target.hit_block)
            else
                null;
            const wished_scale: f32 = app_state.ui_state.settings.resolution_scale;
            const screen_pixels: f32 = _f32(frame.gpu.depth_width) * _f32(frame.gpu.depth_height);
            const resolution_scale: f32 = if (app_state.touch.is_in_use)
                touch_controls.resolutionScaleFor(wished_scale, screen_pixels)
            else
                wished_scale;
            const changes: frame_costs.Changes = app_state.costs.changes();
            const quality_paused: bool = app_state.costs.running != null or z.host.kind == .headless;
            const quality_budgets: quality_scaler.QualityBudgets = app_state.quality.step(
                active.world.quality_mode,
                active.world.quality_command_seq,
                app_state.last_frame.whole_ms,
                app_state.last_frame.gpu_ms,
                quality_paused,
            );
            var bounced_light_wish: ?renderer.BouncedLightWish = null;
            if (app_state.mesh_storage) |*mesh_storage| {
                if (app_state.ui_state.settings.bounced_light_enabled) {
                    bounced_light_wish = .{
                        .meshes = mesh_storage,
                        .detail = if (app_state.touch.is_in_use) .phone else .computer,
                    };
                }
            }
            var local_outline_buf: [hiker.max_outline_segments]hiker.OutlineSegment = undefined;
            const local_view: ?renderer.WorldRenderer.LocalViewOverride = if (cutscene_view) |cv| .{
                .camera = cv.camera_frame,
                .hiker_segments = &.{},
            } else if (app_state.camera_frame) |cam_frame| .{
                .camera = cam_frame,
                .hiker_segments = app_state.local_hiker.emitOutlineSegments(&local_outline_buf),
            } else null;
            const render_fov: f32 = if (cutscene_view) |cv| cv.fov_degrees else app_state.ui_state.settings.fov_degrees;
            const held_can_strike: bool = app_state.hold.isHolding() and
                building.heldStriker(&app_state.hold, &app_state.things_store, phys_world) != null;
            const target_box: ?renderer.WorldRenderer.TargetBox = if (app_state.director.isBlocking())
                null
            else if (app_state.hold.isHolding())
                if (app_state.cube_placement) |place|
                    .{ .box = voxel.BlockBox.around(place.block_pos, 0), .is_placement = true }
                else if (held_can_strike and stroke != null)
                    .{ .box = stroke.?.box, .is_placement = false }
                else
                    null
            else if (app_state.targeted_snare_id != null or
                targetedLooseThing(app_state) != null or
                targetedGrabbableBody(app_state) != null)
                null
            else if (stroke) |edit|
                .{ .box = edit.box, .is_placement = false }
            else
                null;
            const viewmodel_stack: items.ItemStack = if (app_state.hold.isHolding())
                items.ItemStack.empty
            else
                held_stack;
            var stream_obs_buf: [stream_chute.max_water_obstacles]stream_chute.WaterObstacle = undefined;
            const stream_obs_count: usize = phys_world.collectStreamObstacles(&stream_obs_buf);
            var splash_buf: [water_surface.max_splash_bodies]water_surface.DynamicSplashBody = undefined;
            const splash_count: usize = phys_world.collectWaterSplashBodies(&splash_buf);
            const stream_opts: renderer.WorldRenderer.StreamViewOptions = .{
                .detail = app_state.ui_state.settings.stream_detail,
                .is_phone = app_state.touch.is_in_use,
                .allow_auto_adapt = (z.host.kind != .headless) and app_state.costs.running == null,
                .whole_frame_ms = app_state.last_frame.whole_ms,
                .obstacles = stream_obs_buf[0..stream_obs_count],
                .player_vel = .{
                    phys_world.player.linear_velocity[0],
                    phys_world.player.linear_velocity[1],
                    phys_world.player.linear_velocity[2],
                },
                .splash_bodies = splash_buf[0..splash_count],
            };
            const drawing_began_ms: f64 = z.monotonicMilliseconds();
            app_state.world_renderer.renderWorld(
                frame,
                &active.world,
                phys_world,
                &app_state.fx,
                &app_state.bc,
                &app_state.falls,
                &app_state.things_store,
                &app_state.rabbit_world,
                app_state.targeted_snare_pile,
                viewmodel_stack,
                target_box,
                app_state.ui_state.day_phase,
                render_fov,
                streaming.viewDistanceM(app_state.ui_state.settings.render_distance),
                resolution_scale * changes.resolution,
                app_state.ui_state.settings.bloom_enabled and changes.has_bloom,
                app_state.ui_state.settings.shadows_enabled and changes.has_shadows,
                &app_state.eye,
                bounced_light_wish,
                changes,
                quality_budgets,
                local_view,
                stream_opts,
            );
            if (app_state.director.currentVideoFrame()) |video_frame| {
                app_state.world_renderer.drawVideoOverlay(
                    frame,
                    video_frame,
                    frame.gpu.depth_width,
                    frame.gpu.depth_height,
                );
            }
            app_state.last_frame.drawing_ms = @floatCast(z.monotonicMilliseconds() - drawing_began_ms);
            app_state.frames_in_world +|= 1;
            // Decode the 4 starter LAFAN1 takes in background jobs AFTER the first picture has rendered.
            if (app_state.frames_in_world >= 2) {
                app_state.motion_loader.step(
                    app_state.allocator,
                    app_state.worker_result_buf,
                    &app_state.local_hiker,
                );
            }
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

        const menus_began_ms: f64 = z.monotonicMilliseconds();
        const ui: z.ui_real.Ui = app_state.ui_host.begin(frame);
        const render_stats: renderer.RenderStats = app_state.world_renderer.last_stats;
        app_state.last_frame.faces = render_stats.drawn_faces + render_stats.transparent_faces;
        app_state.last_frame.draw_count = render_stats.land_draw_count;
        var prompt_buf: [128]u8 = undefined;
        var label_room: [entities_fx.max_remote_hikers]player_names.Label = undefined;
        var view: game_ui.LiveWorldView = .{
            .block_icon_tex_id = app_state.world_renderer.icon_baker.tex_id,
            .caps = app_state.caps,
            .fps = app_state.smoothed_fps,
            .frame_ms = app_state.smoothed_frame_ms,
            .cpu_ms = app_state.smoothed_cpu_ms,
            .gpu_ms = app_state.smoothed_gpu_ms,
            .costs = &app_state.costs,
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
            .has_bounced_light = render_stats.has_bounced_light,
            .stream_status = app_state.world_renderer.stream_fluid.hudStatus(),
            .eye_in_water = render_stats.eye_in_water,
            .pointer_locked = z.isPointerLocked(frame.input),
            .is_auto_launching = app_state.session == null and (app_state.opening != null or
                app_state.opfs_list_handle != 0 or
                (!app_state.did_auto_launch and comptime z.host.kind != .headless)),
            .thumbs = if (app_state.touch.is_in_use) &app_state.touch else null,
            .workers_parallel = z.jobs.parallel(),
            .worker_jobs_active = activeChunkJobCount(app_state),
            .worker_jobs_completed = app_state.worker_jobs_completed,
            .storage_backend = storageBackendLabel(),
            .is_file_ready = app_state.is_archive_current,
            .is_kept_on_leaving = keepsByItself(app_state),
            .remote_connected = app_state.remote.phase == .connected,
            .remote_connecting = app_state.remote.phase != .disconnected and app_state.remote.phase != .connected,
            .remote_status = app_state.remote.statusSlice(),
            .p2p_active = app_state.p2p.role != .none,
            .p2p_is_host = app_state.p2p.role == .host,
            .p2p_is_ready = if (app_state.p2p.session) |sess| sess.isReady() else false,
            .p2p_code = app_state.p2p.codeSlice(),
            .p2p_player_count = app_state.p2p.playerCount(),
            .p2p_status = app_state.p2p.statusSlice(),
            .audio_active = app_state.voxel_audio.ready,
            .says_hungry = app_state.bc.vitals.needs.hunger.isShown(),
            .says_cold = app_state.bc.vitals.needs.cold.isShown(),
            .active_fire_elements = app_state.bc.activeFireElementCount(),
            .live_firewood_count = app_state.bc.liveFirewoodCount(),
            .is_holding_physical = app_state.hold.isHolding(),
            .throw_charge_frac = app_state.throw_gesture.chargeFraction(),
            .thumb_hit_label = "HIT",
            .thumb_use_label = "USE",
            .thumb_take_label = "BAG",
        };
        var prev_world_time_ticks: u64 = 0;
        var prev_player_pos: [3]f64 = .{ 0.0, 0.0, 0.0 };
        var prev_player_yaw: f32 = 0.0;
        var prev_player_pitch: f32 = 0.0;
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
                prev_player_yaw = active.world.players.items[0].yaw_rad;
                prev_player_pitch = active.world.players.items[0].pitch_rad;
            }
            if (app_state.phys_world) |*phys_world| {
                const hold_kind: ?hands.Act.Kind = app_state.hands.longWork();
                const hold_pct_opt: ?u32 = if (app_state.hands.workProgress()) |frac|
                    @round(frac * 100.0)
                else
                    null;
                const hold_prompt_label: ?[]const u8 = if (hold_kind) |hk| switch (hk) {
                    .make_snare => "Making Snare",
                    .dismantle_snare => "Dismantling Snare",
                    .strip_bark => "Stripping Bark Cord",
                    .twist_cord => "Twisting Bark Cord",
                    else => null,
                } else null;
                if (app_state.throw_gesture.isCharging()) {
                    const pct: u32 = @round(app_state.throw_gesture.chargeFraction() * 100.0);
                    view.interact_prompt = bufPrint(&prompt_buf, "Throw... {d}%", .{pct}) catch "Throw...";
                    view.has_e_interact = app_state.hold.isHolding();
                    app_state.has_take_prompt = false;
                    view.thumb_use_label = "THROW";
                } else if (hold_prompt_label != null and hold_pct_opt != null) {
                    view.interact_prompt = bufPrint(
                        &prompt_buf,
                        "{s}... {d}%",
                        .{ hold_prompt_label.?, hold_pct_opt.? },
                    ) catch hold_prompt_label.?;
                    view.has_e_interact = false;
                    app_state.has_take_prompt = false;
                } else if (app_state.hold.isHolding()) {
                    const name: []const u8 = building.displayNameForHeld(
                        &app_state.hold,
                        &app_state.things_store,
                        phys_world,
                        &app_state.bc,
                        &active.assets.blocks,
                        &active.assets.items_reg,
                    );
                    const can_stow: bool = if (app_state.hold.isHoldingThing())
                        if (app_state.things_store.get(app_state.hold.thing_id)) |ht|
                            building.isThingStowable(ht, &active.assets.items_reg)
                        else
                            false
                    else
                        true;
                    const can_weld: bool = app_state.cube_placement != null;
                    const can_swing: bool = building.heldStriker(
                        &app_state.hold,
                        &app_state.things_store,
                        phys_world,
                    ) != null;
                    view.interact_prompt = if (can_weld)
                        bufPrint(&prompt_buf, "{s}  [LMB] Weld  [RMB] Drop/Throw", .{name}) catch name
                    else if (can_swing and can_stow)
                        bufPrint(&prompt_buf, "{s}  [LMB] Use  [RMB] Drop/Throw  [E] Bag", .{name}) catch name
                    else if (can_stow)
                        bufPrint(&prompt_buf, "{s}  [RMB] Drop/Throw  [E] Bag", .{name}) catch name
                    else
                        bufPrint(&prompt_buf, "{s}  [RMB] Drop/Throw", .{name}) catch name;
                    view.has_e_interact = true;
                    app_state.has_take_prompt = can_stow;
                    view.thumb_hit_label = if (can_weld) "WELD" else if (can_swing) "SWING" else "HIT";
                    view.thumb_use_label = "DROP";
                    view.thumb_take_label = "BAG";
                } else if (app_state.targeted_snare_id) |snare_tid| {
                    if (app_state.rabbit_world.findSnareByThingId(snare_tid)) |snare| {
                        if (snare.state == .caught) {
                            view.interact_prompt = "[RMB] Grab Raw Rabbit  [E] Bag";
                            view.has_e_interact = true;
                            app_state.has_take_prompt = true;
                            view.thumb_use_label = "GRAB";
                        } else {
                            view.interact_prompt = "[Hold RMB] Dismantle Snare";
                            view.has_e_interact = false;
                            app_state.has_take_prompt = false;
                        }
                    }
                } else if (app_state.targeted_snare_pile != null) {
                    if (targetedLooseThing(app_state)) |tid| {
                        if (app_state.things_store.get(tid)) |loose_thing| {
                            const name: []const u8 = building.displayNameForThing(loose_thing, &active.assets.blocks);
                            view.interact_prompt = bufPrint(
                                &prompt_buf,
                                "[Hold RMB] Make Snare  [E] Bag {s}",
                                .{name},
                            ) catch "[Hold RMB] Make Snare";
                            view.has_e_interact = true;
                            app_state.has_take_prompt = true;
                        }
                    } else {
                        view.interact_prompt = "[Hold RMB] Make Snare";
                        view.has_e_interact = false;
                        app_state.has_take_prompt = false;
                    }
                } else if (targetedLooseThing(app_state)) |tid| {
                    if (app_state.things_store.get(tid)) |loose_thing| {
                        const name: []const u8 = building.displayNameForThing(loose_thing, &active.assets.blocks);
                        const stowable: bool = building.isThingStowable(loose_thing, &active.assets.items_reg);
                        view.interact_prompt = if (stowable)
                            bufPrint(&prompt_buf, "[RMB] Grab {s}  [E] Bag", .{name}) catch name
                        else
                            bufPrint(&prompt_buf, "[RMB] Grab {s}", .{name}) catch name;
                        view.has_e_interact = stowable;
                        app_state.has_take_prompt = stowable;
                        view.thumb_use_label = "GRAB";
                    }
                } else if (targetedGrabbableBody(app_state)) |hit| {
                    const held_stack: items.ItemStack = selectedHotbarStack(app_state, active);
                    const held_id: ?items.ItemId = switch (held_stack.payload) {
                        .base_item => |id| id,
                        else => null,
                    };
                    if (held_id == active.assets.items_reg.built_ins.matches and hit.kind.isFirewood()) {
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
                        view.has_e_interact = true;
                        app_state.has_take_prompt = true;
                    } else {
                        const name: []const u8 = switch (hit.kind) {
                            .firewood_twig => "Dry Twig",
                            .firewood_branch => "Medium Branch",
                            .firewood_log => "Thick Log",
                            .hearth_stone => "River Stone",
                            .cooking_food => if (app_state.bc.findCookingIndexByPhysId(hit.entity_id)) |c_idx|
                                app_state.bc.cooking_bodies.items[c_idx].displayName()
                            else
                                "Food",
                            .item_drop => if (phys_world.findDynamicBodyEntry(hit.entity_id)) |entry|
                                if (entry.dropped_tool != null)
                                    "Forged Pickaxe"
                                else
                                    active.assets.items_reg.specOf(entry.item_id).display_name
                            else
                                "Item",
                            else => "Object",
                        };
                        view.interact_prompt = bufPrint(&prompt_buf, "[RMB] Grab {s}  [E] Bag", .{name}) catch name;
                        view.has_e_interact = true;
                        app_state.has_take_prompt = true;
                        view.thumb_use_label = "GRAB";
                    }
                } else if (app_state.can_strip_bark_trunk) {
                    view.interact_prompt = "[Hold RMB] Strip Bark Cord";
                    view.has_e_interact = false;
                    app_state.has_take_prompt = false;
                } else {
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
                    if (prompt.text.len > 0) {
                        view.interact_prompt = prompt.text;
                        view.has_e_interact = app_state.e_interact_consumed or prompt.has_e_action;
                        app_state.has_take_prompt = prompt.has_e_action;
                    } else if (switch (held_stack.payload) {
                        .base_item => |id| id == active.assets.items_reg.built_ins.plant_fiber,
                        else => false,
                    }) {
                        view.interact_prompt = "[Hold RMB] Twist Bark Cord";
                        view.has_e_interact = false;
                        app_state.has_take_prompt = false;
                    } else if (app_state.targeted_trace) |trace| {
                        view.interact_prompt = if (trace == .fresh) "Rabbit Tracks" else "Old Rabbit Tracks";
                        view.has_e_interact = false;
                        app_state.has_take_prompt = false;
                    } else {
                        view.interact_prompt = "";
                        view.has_e_interact = app_state.e_interact_consumed;
                        app_state.has_take_prompt = false;
                    }
                    if (building.isDroppableHotbarItem(&active.assets.items_reg, held_stack) and
                        view.interact_prompt.len == 0)
                    {
                        view.thumb_use_label = "DROP";
                    }
                }
            }
        }
        var quest_prompt_buf: [160]u8 = undefined;
        const hud_caps: quests.Capabilities = currentCapabilities(app_state);
        view.show_hotbar = hud_caps.show_hotbar;
        view.can_open_pack = hud_caps.can_open_pack;
        view.allowed_recipe_tier = hud_caps.allowed_recipe_tier;
        view.cutscene = app_state.director.overlay();
        if (!hud_caps.can_pick_up) {
            view.interact_prompt = "";
            view.has_e_interact = false;
            app_state.has_take_prompt = false;
        }
        if (app_state.phys_world) |*phys_world| {
            const p_pos: [3]f64 = phys_world.worldPositionF64();
            view.player_world_pos = p_pos;
            view.floating_origin = phys_world.floating_origin;
            view.player_grounded = phys_world.player.ground_state == .on_ground;
            view.player_flying = phys_world.flying;
            view.player_in_water = phys_world.in_water;
            view.phys_telemetry = phys_world.telemetry;
            const screen: Vec2 = .{ @max(frame.window.widthf(), 1.0), @max(frame.window.heightf(), 1.0) };
            view.friend_labels = labelFriends(app_state, phys_world, screen, &label_room);
            view.quest_prompt = app_state.quests.displayPrompt(
                .{ p_pos[0], p_pos[1] },
                app_state.touch.is_in_use,
                isSessionCreative(app_state),
                &quest_prompt_buf,
            );
            if (app_state.quests.objectiveMarker(p_pos, isSessionCreative(app_state))) |marker| {
                const proj: ProjectedMarker = projectQuestMarker(app_state, phys_world, screen, marker);
                view.quest_marker_screen = proj.pos;
                view.quest_marker_alpha = marker.alpha;
                view.quest_marker_clamped = proj.clamped;
            }
            if (app_state.quest_rim_whisper_s > 0.0) {
                view.quest_rim_whisper = "The forest thickens ahead -- stay near the clearing for now.";
            }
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
        app_state.last_frame.menus_ms = @floatCast(z.monotonicMilliseconds() - menus_began_ms);

        if (app_state.ui_state.pending_p2p_chat_len > 0) {
            const chat_len: usize = app_state.ui_state.pending_p2p_chat_len;
            app_state.ui_state.pending_p2p_chat_len = 0;
            sendP2pChat(app_state, app_state.ui_state.pending_p2p_chat_buf[0..chat_len]);
        }
        if (app_state.ui_state.pending_quest_cmd_len > 0) {
            const cmd_len: usize = app_state.ui_state.pending_quest_cmd_len;
            app_state.ui_state.pending_quest_cmd_len = 0;
            handleQuestSlashCommand(app_state, frame, app_state.ui_state.pending_quest_cmd_buf[0..cmd_len]);
        }

        // Synchronize `/time`, `/tp`, and `/waterfall` slash-command mutations into the renderer and physics engine.
        if (app_state.session) |*active| {
            if (active.world.world_time_ticks != prev_world_time_ticks) {
                const clock: backcountry.BackcountryClock =
                    backcountry.evaluateBackcountryClock(active.world.world_time_ticks);
                app_state.ui_state.day_phase = clock.render_day_phase;
            }
            if (active.world.players.items.len > 0) {
                const p0: world_sim.PlayerRecord = active.world.players.items[0];
                const new_pos: [3]f64 = p0.position;
                const moved_by_cmd: bool = @abs(new_pos[0] - prev_player_pos[0]) > 0.01 or
                    @abs(new_pos[1] - prev_player_pos[1]) > 0.01 or
                    @abs(new_pos[2] - prev_player_pos[2]) > 0.01;
                if (moved_by_cmd) {
                    if (app_state.phys_world) |*phys_world| {
                        phys_world.player.position = phys_world.worldToLocal(new_pos);
                        phys_world.player.linear_velocity = vec(0.0, 0.0, 0.0);
                        if (@abs(p0.yaw_rad - prev_player_yaw) > 1.0e-4 or
                            @abs(p0.pitch_rad - prev_player_pitch) > 1.0e-4)
                        {
                            phys_world.yaw_rad = p0.yaw_rad;
                            phys_world.pitch_rad = p0.pitch_rad;
                        }
                        _ = phys_world.maybeRebaseOrigin();
                        snapLocalCameraAndHiker(app_state, active, phys_world);
                    }
                }
            }
        }

        switch (action) {
            .none => {},
            .launch_world => |req| if (req.is_new) {
                beginWorld(frame, app_state, req.world_index);
            } else {
                launchSelectedWorld(frame, app_state, req.world_index);
            },
            .delete_save => |world| deleteSave(app_state, world.nameSlice()),
            .save_world => saveOrExportActiveWorld(app_state, .to_keep),
            .export_world => saveOrExportActiveWorld(app_state, .as_a_file),
            .save_sign => saveSignFromEditor(app_state),
            .drop_inventory_slot => |slot_idx| dropInventorySlot(app_state, slot_idx),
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
            .keep_name => keepName(app_state),
            .take_another_name => {
                var friends_room: [entities_fx.max_remote_hikers]player_names.Friend = undefined;
                app_state.ui_state.player_name.takeAnother(friendsByName(app_state, &friends_room));
                keepName(app_state);
            },
            .measure_frame_costs => beginFrameCosts(frame, app_state),
            .copy_frame_costs => copyFrameCosts(app_state),
            .throw_crate => throwCrateFromCamera(app_state),
            .drop_compound => dropCompoundAhead(app_state),
            .trigger_explosion => triggerExplosionAhead(app_state),
            .quit => {
                if (comptime z.host.drives_own_frames) {
                    z.requestQuit();
                }
            },
        }
        // If UI input (Esc/I/Tab/T) left steering on this frame, release lock and restore the cursor before
        // `showWantedCursor` runs at frame end rather than waiting an extra frame.
        const still_steering: bool = app_state.ui_state.screen == .in_game and !app_state.ui_state.chat_open;
        if (!still_steering and (z.isPointerLocked(frame.input) or z.isCursorHidden(frame.input))) {
            z.enableCursor(frame.input);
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
    refAllDecls(thing_kinds);
    refAllDecls(things);
    refAllDecls(building);
    refAllDecls(rabbits);
    refAllDecls(bag);
    refAllDecls(buttons);
    refAllDecls(camera);
    refAllDecls(hiker);
    refAllDecls(hiker_outline);
    refAllDecls(weather_fx);
    refAllDecls(flora_overlay);
    refAllDecls(entities_fx);
    refAllDecls(backcountry);
    refAllDecls(touch_controls);
    refAllDecls(chat_log);
    refAllDecls(stream_chute);
    refAllDecls(stream_fluid);
    refAllDecls(texture_levels);
    refAllDecls(fire_occupancy);
    refAllDecls(frame_costs);
    refAllDecls(quality_scaler);
    refAllDecls(flora);
    refAllDecls(streaming);
    refAllDecls(column_kernel);
    refAllDecls(land);
    refAllDecls(land_draws);
    refAllDecls(bounced_light_land);
    refAllDecls(bounced_light_sources);
    refAllDecls(shadow_casters);
    refAllDecls(shadow_map);
    refAllDecls(thing_shadow);
    refAllDecls(trailhead);
    refAllDecls(saved_player);
    refAllDecls(world_list);
    refAllDecls(player_names);
    refAllDecls(save_queue);
    refAllDecls(eye_adaptation);
    refAllDecls(felling);
    refAllDecls(hands);
    refAllDecls(needs);
    refAllDecls(wilderness_audio);
    refAllDecls(cubyz_compute);
    refAllDecls(film_look);
    refAllDecls(quests);
    refAllDecls(cutscenes);
    refAllDecls(mpeg1);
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
    try expect(!parsed.listen_for_others);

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
    try expect(!listen_cfg.listen_for_others);
    const shared_argv = [_][:0]const u8{ "cubyz-server", "--listen", "--lan", "--port", "47650" };
    const shared_cfg: GameSettings = try parseServerArgs(&shared_argv);
    try expect(shared_cfg.listen_ws and shared_cfg.listen_for_others);

    const bench_argv = [_][:0]const u8{ "cubyz-server", "--bench" };
    const bench_cfg: GameSettings = try parseServerArgs(&bench_argv);
    try expect(bench_cfg.bench_mode);
    try expect(!bench_cfg.smoke_mode);
}

test "the fog hides nothing where it starts, more with every step, and everything from the view's end on" {
    const end_m: f32 = streaming.viewDistanceM(8.0);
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

test "valley mist pools in lake hollows, spares high peaks, stays continuous flat, and never overflows" {
    const start_m: f32 = 40.0;
    const end_m: f32 = 160.0;
    const density: f32 = 0.014;
    const falloff: f32 = 1.0 / 16.0;

    // Zero density or zero distance yields zero mist, and combinedFog reduces cleanly to fogAmount.
    try expectEqual(@as(f32, 0.0), distance_fog.valleyMist(2.0, 2.0, 80.0, 0.0, falloff, 0.0, 0.0, 0.0));
    try expectEqual(@as(f32, 0.0), distance_fog.valleyMist(2.0, 2.0, 0.0, density, falloff, 0.0, 0.0, 0.0));
    try expectApproxEqAbs(
        distance_fog.fogAmount(95.0, start_m, end_m),
        distance_fog.combinedFog(95.0, start_m, end_m, 4.0, 4.0, 0.0, falloff, 10.0, 20.0, 1.5),
        1.0e-6,
    );

    // Flat horizontal ray Taylor branch matches exact analytical formula right across flat_ray_epsilon.
    const mist_flat: f32 = distance_fog.valleyMist(3.0, 3.0, 60.0, density, falloff, 12.0, -5.0, 2.0);
    const mist_slight_slope: f32 = distance_fog.valleyMist(3.0, 3.03, 60.0, density, falloff, 12.0, -5.0, 2.0);
    try expectApproxEqAbs(mist_flat, mist_slight_slope, 2.0e-3);

    // A snowy mountain peak 85 m above the lake basin sees dramatically less mist than the lakeshore at the same range.
    const mist_lake: f32 = distance_fog.valleyMist(2.0, 1.0, 75.0, density, falloff, 0.0, 0.0, 0.0);
    const mist_peak: f32 = distance_fog.valleyMist(85.0, 88.0, 75.0, density, falloff, 0.0, 0.0, 0.0);
    try expect(mist_lake > 0.30);
    try expect(mist_peak < 0.02);
    try expect(mist_lake > mist_peak * 15.0);

    // Combined fog always reaches exact 1.0 at end_m and never produces NaN/Inf at extreme elevations.
    try expectEqual(
        @as(f32, 1.0),
        distance_fog.combinedFog(end_m, start_m, end_m, 2.0, 12.0, density, falloff, 0.0, 0.0, 0.0),
    );
    const mist_deep: f32 = distance_fog.valleyMist(-1000.0, -900.0, 200.0, density, falloff, 0.0, 0.0, 0.0);
    const mist_high: f32 = distance_fog.valleyMist(1000.0, 1200.0, 200.0, density, falloff, 0.0, 0.0, 0.0);
    try expect(mist_deep == mist_deep and mist_deep >= 0.0 and mist_deep <= 0.85);
    try expect(mist_high == mist_high and mist_high >= 0.0 and mist_high <= 0.85);
}

test "the shaders count as many blocks to a meter as the world does" {
    try expectEqual(_f32(voxel.blocks_per_m), block_size.blocks_per_m);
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
            const texels_per_m: f32 = 16.0 * voxel.blocks_per_m;
            try expectApproxEqRel(texels_per_m * length(along_second) / area, spans[0], 0.01);
            try expectApproxEqRel(texels_per_m * length(along_first) / area, spans[1], 0.01);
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

test "cubyz: weather_fx module and /weather command" {
    const weather_fx_mod = weather_fx;
    _ = weather_fx_mod;

    const alloc: Allocator = testing_allocator;
    var blocks: voxel.BlockRegistry = try .initDefault(alloc);
    defer blocks.deinit();
    var items_reg: items.ItemRegistry = try .initDefault(alloc, &blocks);
    defer items_reg.deinit();
    var sw: world_sim.ServerWorld = .init(alloc, 7, &blocks, &items_reg);
    defer sw.deinit();

    var reply_buf: [128]u8 = undefined;
    try expectEqual(world_sim.ServerWorld.WeatherPreset.auto, sw.weather_preset);
    const r1: []const u8 = sw.executeCommand(0, "/weather rain", &reply_buf);
    try expect(eql(u8, r1, "Weather set to rain"));
    try expectEqual(world_sim.ServerWorld.WeatherPreset.rain, sw.weather_preset);
    const r2: []const u8 = sw.executeCommand(0, "/weather snow", &reply_buf);
    try expect(eql(u8, r2, "Weather set to snow"));
    try expectEqual(world_sim.ServerWorld.WeatherPreset.snow, sw.weather_preset);
    const r3: []const u8 = sw.executeCommand(0, "/weather mist", &reply_buf);
    try expect(eql(u8, r3, "Weather set to mist"));
    const r4: []const u8 = sw.executeCommand(0, "/weather clear", &reply_buf);
    try expect(eql(u8, r4, "Weather set to clear"));
    try expectEqual(world_sim.ServerWorld.WeatherPreset.clear, sw.weather_preset);

    try expectEqual(world_sim.ServerWorld.FilmStock.alpine70mm, sw.film_stock);
    try expectApproxEqAbs(@as(f32, 1.0), sw.film_strength, 1.0e-5);
    try expect(eql(u8, sw.executeCommand(0, "/film cinestill", &reply_buf), "Film stock set to cinestill"));
    try expectEqual(world_sim.ServerWorld.FilmStock.cinestill, sw.film_stock);
    try expect(eql(u8, sw.executeCommand(0, "/film off", &reply_buf), "Film stock set to digital"));
    try expectEqual(world_sim.ServerWorld.FilmStock.digital, sw.film_stock);
    try expect(eql(u8, sw.executeCommand(0, "/film 70mm", &reply_buf), "Film stock set to alpine70mm"));
    try expectEqual(world_sim.ServerWorld.FilmStock.alpine70mm, sw.film_stock);
    try expect(eql(u8, sw.executeCommand(0, "/film strength 1.5", &reply_buf), "Film strength set to 1.50"));
    try expectApproxEqAbs(@as(f32, 1.5), sw.film_strength, 1.0e-5);
    try expect(eql(u8, sw.executeCommand(0, "/film strength 5.0", &reply_buf), "Film strength set to 2.00"));
    try expectApproxEqAbs(@as(f32, 2.0), sw.film_strength, 1.0e-5);
}
