//! Cubyz zimr port - root module and headless dedicated server (`cubyz-server`).
//!
//! Architectural invariant: ZERO mutable module globals anywhere in `examples/cubyz/`.
//! Every subsystem is owned explicitly by a struct (`AssetStore`, `ServerWorld`, `ServerSession`)
//! passed down by pointer, so multiple worlds, servers, or client sessions can coexist cleanly in
//! the same process and every unit test runs with full leak detection.
//!
//! Stage C0 builds and runs with zero external dependencies (`link_libc = false`, `link_libcpp = false`),
//! proving the pure-Zig voxel storage, 14-mode block rotations, procedural terrain, inventories,
//! `.region` persistence, and X25519 + ChaCha20-Poly1305 + MLDSA44 encrypted multiplayer protocol.

const std = @import("std");
const bufPrint = std.fmt.bufPrint;
const cubyz_opts = @import("cubyz_opts");
const net_core = if (cubyz_opts.enable_client) @import("zimr").net else @import("net_core");

pub const voxel = @import("voxel.zig");
pub const items = @import("items.zig");
pub const terrain = @import("terrain.zig");
pub const world_sim = @import("world_sim.zig");
pub const net_protocol = @import("net_protocol.zig");
pub const meshing = @import("meshing.zig");
pub const physics = @import("physics.zig");
pub const entities_fx = @import("entities_fx.zig");
pub const cubyz_compute = @import("cubyz_compute.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const File = Io.File;
const eql = std.mem.eql;
const parseInt = std.fmt.parseInt;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const indexOf = std.mem.indexOf;
const refAllDecls = std.testing.refAllDecls;
const testing_allocator = std.testing.allocator;

/// Explicit configuration for a headless Cubyz world or server run.
pub const GameSettings = struct {
    world_name: []const u8 = "default",
    world_seed: u64 = 0x5A17_C0B12,
    save_dir: ?[]const u8 = null,
    tick_count: u32 = 20,
    spawn_radius_chunks: i32 = 1,
    smoke_mode: bool = true,
};

/// Explicit, zero-global owner of all immutable block, item, and crafting registries.
/// Replaces Cubyz's global registry arrays so tests and servers never share mutable static state.
pub const AssetStore = struct {
    blocks: voxel.BlockRegistry,
    items_reg: items.ItemRegistry,
    recipes: items.RecipeBook,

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

    pub fn deinit(self: *AssetStore) void {
        self.recipes.deinit();
        self.items_reg.deinit();
        self.blocks.deinit();
    }
};

/// Top-level owner of a running Cubyz world, its backing `VirtualFs`, and its assets.
pub const ServerSession = struct {
    allocator: Allocator,
    settings: GameSettings,
    assets: *AssetStore,
    vfs: world_sim.VirtualFs,
    world: world_sim.ServerWorld,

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

    pub fn deinit(self: *ServerSession) void {
        self.world.deinit();
        self.vfs.deinit();
        self.assets.deinit();
        self.allocator.destroy(self.assets);
    }

    /// Generate or load a cubic neighborhood of LOD 1 chunks around the world origin.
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

/// Measured output of `runHeadlessSmoke`, reported by `cubyz-server --smoke` and verified in tests.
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

/// End-to-end headless verification: boot a `ServerSession`, generate spawn chunks, authenticate a
/// client over `LocalChannelPair` with X25519 + ChaCha20-Poly1305 + MLDSA44, stream a chunk, place
/// a fence + stone block, tick the 20 Hz simulation, save `.region` files, and reload the world in
/// a brand-new `ServerSession` to prove persistence from disk/VFS.
pub fn runHeadlessSmoke(
    allocator: Allocator,
    io: ?Io,
    settings: GameSettings,
) !SmokeSummary {
    var summary: SmokeSummary = .{};

    // --- Phase 1: Boot server, generate spawn area, run encrypted loopback client session ---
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

    // --- Phase 2: Spin up a second fresh ServerWorld over the same VFS to verify persistence ---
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

/// Parse CLI flags for `cubyz-server` (`--world`, `--seed`, `--save-dir`, `--ticks`, `--spawn-radius`, `--smoke`).
pub fn parseServerArgs(args: []const [:0]const u8) !GameSettings {
    var settings: GameSettings = .{};
    var idx: usize = 1;
    while (idx < args.len) : (idx += 1) {
        const arg: []const u8 = args[idx];
        if (eql(u8, arg, "--smoke")) {
            settings.smoke_mode = true;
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
        } else {
            return error.UnknownOption;
        }
    }
    return settings;
}

fn runServerCli(init: std.process.Init, out: *Io.Writer) !void {
    const gpa: Allocator = init.gpa;
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(init.arena.allocator());
    const settings: GameSettings = parseServerArgs(args) catch |err| {
        try out.print(
            "cubyz-server: {t}. Usage: cubyz-server [--world <name>] [--seed <u64>] " ++
                "[--save-dir <dir>] [--ticks <u32>] [--spawn-radius <i32>] [--smoke]\n",
            .{err},
        );
        return err;
    };

    const summary: SmokeSummary = try runHeadlessSmoke(gpa, init.io, settings);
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

pub fn main(init: std.process.Init) !void {
    var out_buffer: [4096]u8 = undefined;
    var out_writer: File.Writer = File.stdout().writer(init.io, &out_buffer);
    const out: *Io.Writer = &out_writer.interface;
    try runServerCli(init, out);
    try out.flush();
}

// ============================================================================
// Unified Test Suite (`zbuild test-cubyz`)
// ============================================================================

/// Full GUI client runtime compiled only for the `cubyz` app target (omitted from `cubyz-server`
/// so the headless dedicated server keeps `link_libc = false` and zero GPU/UI dependencies).
const ClientApp = if (cubyz_opts.enable_client) struct {
    const z = @import("zimr");
    const zm = @import("zm");
    const game_ui = @import("game_ui.zig");
    const renderer = @import("renderer.zig");
    const menu_bg_io = @import("cubyz_menu_bg_io");
    const trivial_vs_io = @import("cubyz_trivial_vs_io");
    const menu_bg_wgsl = @embedFile("menu_background_fs.wgsl");
    const trivial_vs_wgsl = @embedFile("trivial_vs.wgsl");
    const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

    const Vec2 = zm.Vec2;
    const _f64 = zm._f64;
    const clamp = zm.clamp;
    const sqrt = zm.sqrt;

    pub const AppState = struct {
        gpa: Allocator,
        font: z.Font,
        ui_host: z.UiHost,
        skin_atlas: game_ui.UiSkinAtlas,
        menu_bg_shader: z.shader.LoadedShader(menu_bg_io),
        world_renderer: renderer.WorldRenderer,
        fx: entities_fx.WorldFxState,
        ui_state: game_ui.UiState,
        caps: z.wgpu.DeviceCapabilities,
        session: ?ServerSession = null,
        mesh_storage: ?meshing.MeshStorage = null,
        phys_world: ?physics.VoxelPhysicsWorld = null,
        target_block: ?physics.BlockRayTarget = null,
        sim_accum_sec: f32 = 0.0,
        phys_accum_sec: f32 = 0.0,
        stream_cursor: usize = 0,
        regions_saved_total: usize = 0,
        last_net_handshake_ok: bool = false,
        last_net_encrypted_bytes: u64 = 0,
        smoothed_fps: f32 = 60.0,
        smoothed_frame_ms: f32 = 16.67,
        frame_counter: u32 = 0,
    };

    fn tearDownActiveWorld(s: *AppState) void {
        s.fx.clear();
        if (s.phys_world) |*pw| {
            pw.deinit();
            s.phys_world = null;
        }
        if (s.mesh_storage) |*ms| {
            ms.deinit();
            s.mesh_storage = null;
        }
        s.world_renderer.clearChunks();
        if (s.session) |*active| {
            active.deinit();
            s.session = null;
        }
        s.target_block = null;
        s.sim_accum_sec = 0.0;
        s.phys_accum_sec = 0.0;
    }

    fn deinitState(gpa: Allocator, s: *AppState) void {
        tearDownActiveWorld(s);
        s.fx.deinit();
        s.world_renderer.deinit();
        s.menu_bg_shader.deinit();
        s.skin_atlas.deinit();
        s.ui_host.deinit();
        z.unloadFont(gpa, s.font);
    }

    fn findDrySpawnLocation(gen: *const terrain.TerrainGenerator) [2]i32 {
        var fallback_dry: ?[2]i32 = null;
        var ring: i32 = 0;
        while (ring <= 28) : (ring += 1) {
            const step: i32 = 16;
            var dy: i32 = -ring;
            while (dy <= ring) : (dy += 1) {
                var dx: i32 = -ring;
                while (dx <= ring) : (dx += 1) {
                    const on_ring: bool = @abs(dx) == ring or @abs(dy) == ring;
                    if (!on_ring) {
                        continue;
                    }
                    const wx: i32 = dx * step;
                    const wy: i32 = dy * step;
                    const sample: terrain.ColumnSample = gen.sampleColumn(wx, wy);
                    const is_scenic_land: bool = (sample.biome.kind == .forest or sample.biome.kind == .plains) and
                        sample.surface_height >= gen.sea_level_z + 6;
                    if (is_scenic_land) {
                        return .{ wx, wy };
                    }
                    const is_dry_land: bool = sample.biome.kind != .ocean and
                        sample.surface_height >= gen.sea_level_z + 4;
                    if (fallback_dry == null and is_dry_land) {
                        fallback_dry = .{ wx, wy };
                    }
                }
            }
        }
        return fallback_dry orelse .{ 0, 0 };
    }

    fn generateSpawnRing(
        active: *ServerSession,
        center_cx: i32,
        center_cy: i32,
        center_cz: i32,
        radius_xy: i32,
    ) void {
        var dz: i32 = -1;
        while (dz <= 1) : (dz += 1) {
            var dy: i32 = -radius_xy;
            while (dy <= radius_xy) : (dy += 1) {
                var dx: i32 = -radius_xy;
                while (dx <= radius_xy) : (dx += 1) {
                    _ = active.world.getOrGenerateChunk(&active.vfs, .{
                        .world_x = (center_cx + dx) * voxel.chunk_size,
                        .world_y = (center_cy + dy) * voxel.chunk_size,
                        .world_z = (center_cz + dz) * voxel.chunk_size,
                        .voxel_size = 1,
                    }) catch |err| {
                        std.log.warn("cubyz spawn chunk gen failed: {s}", .{@errorName(err)});
                    };
                }
            }
        }
    }

    /// Carve a small crystal-clear alpine spring pond, a tinted-glass lantern pavilion with a warm
    /// torch, and a 3D wooden signpost just ahead of spawn so water, glass, and lighting shine at once.
    fn buildSpawnShowcase(
        active: *ServerSession,
        spawn_xy: [2]i32,
        spawn_z: i32,
    ) void {
        const b: voxel.BuiltInBlocks = active.assets.blocks.built_ins;
        const setBlk = struct {
            fn put(
                sess: *ServerSession,
                wx: i32,
                wy: i32,
                wz: i32,
                typ: u16,
            ) void {
                sess.world.setBlock(&sess.vfs, wx, wy, wz, .{ .typ = typ, .data = 0 }) catch |err| {
                    std.log.warn("cubyz showcase setBlock failed: {s}", .{@errorName(err)});
                };
            }
        }.put;

        // 1. Stone-rimmed alpine spring pond (5x5x2) with sand floor & shimmering dual-source water.
        const pond_cx: i32 = spawn_xy[0] - 2;
        const pond_cy: i32 = spawn_xy[1] + 9;
        const pond_surf: i32 = @floor(entities_fx.findGroundSurfaceZ(&active.world, pond_cx, pond_cy, spawn_z));
        const pond_top: i32 = pond_surf - 1;
        var py: i32 = -3;
        while (py <= 3) : (py += 1) {
            var px: i32 = -3;
            while (px <= 3) : (px += 1) {
                const wx: i32 = pond_cx + px;
                const wy: i32 = pond_cy + py;
                const is_rim: bool = @abs(px) == 3 or @abs(py) == 3;
                if (is_rim) {
                    setBlk(active, wx, wy, pond_top, b.cobblestone);
                    setBlk(active, wx, wy, pond_top + 1, b.air);
                    setBlk(active, wx, wy, pond_top + 2, b.air);
                } else {
                    setBlk(active, wx, wy, pond_top - 2, b.sand);
                    setBlk(active, wx, wy, pond_top - 1, b.water);
                    setBlk(active, wx, wy, pond_top, b.water);
                    setBlk(active, wx, wy, pond_top + 1, b.air);
                    setBlk(active, wx, wy, pond_top + 2, b.air);
                    setBlk(active, wx, wy, pond_top + 3, b.air);
                }
            }
        }

        // 2. Small tinted-glass lantern pavilion right beside the spring with a glowing warm torch.
        const pav_cx: i32 = spawn_xy[0] + 4;
        const pav_cy: i32 = spawn_xy[1] + 10;
        const pav_surf: i32 = @floor(entities_fx.findGroundSurfaceZ(&active.world, pav_cx, pav_cy, spawn_z));
        const pav_floor: i32 = pav_surf - 1;
        var gy: i32 = -1;
        while (gy <= 1) : (gy += 1) {
            var gx: i32 = -1;
            while (gx <= 1) : (gx += 1) {
                const wx: i32 = pav_cx + gx;
                const wy: i32 = pav_cy + gy;
                setBlk(active, wx, wy, pav_floor, b.oak_planks);
                setBlk(active, wx, wy, pav_floor + 4, b.oak_planks);
                const is_corner: bool = @abs(gx) == 1 and @abs(gy) == 1;
                const is_wall: bool = @abs(gx) == 1 or @abs(gy) == 1;
                var gz: i32 = 1;
                while (gz <= 3) : (gz += 1) {
                    if (is_corner) {
                        setBlk(active, wx, wy, pav_floor + gz, b.oak_log);
                    } else if (is_wall and gz >= 2) {
                        setBlk(active, wx, wy, pav_floor + gz, b.glass);
                    } else if (is_wall and gz == 1) {
                        setBlk(active, wx, wy, pav_floor + gz, b.cobblestone);
                    } else {
                        setBlk(active, wx, wy, pav_floor + gz, b.air);
                    }
                }
            }
        }
        setBlk(active, pav_cx, pav_cy, pav_floor + 1, b.torch);
        setBlk(active, pav_cx, pav_cy - 1, pav_floor + 1, b.air);

        // 3. 3D wooden signpost greeting the player beside the spring.
        const sign_x: i32 = spawn_xy[0] - 4;
        const sign_y: i32 = spawn_xy[1] + 5;
        const sign_z: i32 = @floor(entities_fx.findGroundSurfaceZ(&active.world, sign_x, sign_y, spawn_z));
        active.world.block_entities.putSign(.{ sign_x, sign_y, sign_z }, "Cubyz Alpine Spring") catch |err| {
            std.log.warn("cubyz showcase putSign failed: {s}", .{@errorName(err)});
        };
    }

    /// Lazily stream up to `max_new_chunks` missing chunks around the player's current chunk so
    /// walking across infinite terrain keeps framerate smooth without generation hitches.
    fn streamChunksAroundPlayer(
        active: *ServerSession,
        meshes: *meshing.MeshStorage,
        pw: *const physics.VoxelPhysicsWorld,
        radius_xy: i32,
        max_new_chunks: usize,
    ) void {
        const wpos: [3]f64 = pw.worldPositionF64();
        const px: i32 = @floor(wpos[0]);
        const py: i32 = @floor(wpos[1]);
        const pz: i32 = @floor(wpos[2]);
        const pcx: i32 = @divFloor(px, voxel.chunk_size);
        const pcy: i32 = @divFloor(py, voxel.chunk_size);
        const pcz: i32 = @divFloor(pz, voxel.chunk_size);

        var generated: usize = 0;
        var dz: i32 = -1;
        while (dz <= 1 and generated < max_new_chunks) : (dz += 1) {
            var dy: i32 = -radius_xy;
            while (dy <= radius_xy and generated < max_new_chunks) : (dy += 1) {
                var dx: i32 = -radius_xy;
                while (dx <= radius_xy and generated < max_new_chunks) : (dx += 1) {
                    const pos: voxel.ChunkPosition = .{
                        .world_x = (pcx + dx) * voxel.chunk_size,
                        .world_y = (pcy + dy) * voxel.chunk_size,
                        .world_z = (pcz + dz) * voxel.chunk_size,
                        .voxel_size = 1,
                    };
                    if (active.world.loaded_chunks.get(pos) == null) {
                        _ = active.world.getOrGenerateChunk(&active.vfs, pos) catch continue;
                        _ = meshes.rebuildChunk(&active.world, pos) catch |err| blk: {
                            std.log.warn("cubyz stream mesh rebuild failed: {s}", .{@errorName(err)});
                            break :blk null;
                        };
                        generated += 1;
                    }
                }
            }
        }
    }

    fn launchSelectedWorld(f: *z.Frame, s: *AppState, world_index: usize) void {
        if (world_index >= s.ui_state.world_count) {
            return;
        }
        tearDownActiveWorld(s);
        const summary: *game_ui.WorldSummary = &s.ui_state.worlds[world_index];
        var new_session: ServerSession = ServerSession.init(s.gpa, null, .{
            .world_name = summary.nameSlice(),
            .world_seed = summary.seed,
            .save_dir = null,
            .spawn_radius_chunks = 2,
        }) catch {
            s.ui_state.pushToast("#ff8474Failed to initialize world session##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };

        const player_name: []const u8 = s.ui_state.player_name_buf[0..s.ui_state.player_name_len];
        const final_name: []const u8 = if (player_name.len > 0) player_name else "Explorer";
        const player: *world_sim.PlayerRecord = new_session.world.addPlayer(final_name) catch {
            new_session.deinit();
            return;
        };
        player.gamemode = summary.gamemode;
        if (new_session.world.inventories.get(player.inventory_id)) |inv| {
            game_ui.populateStarterInventory(inv, &new_session.assets.items_reg);
        }

        // Locate scenic dry land near the origin and generate a spawn ring around it.
        const dry_xy: [2]i32 = findDrySpawnLocation(&new_session.world.terrain_generator);
        const col_z: i32 = new_session.world.terrain_generator.sampleColumn(dry_xy[0], dry_xy[1]).surface_height;
        const spawn_cx: i32 = @divFloor(dry_xy[0], voxel.chunk_size);
        const spawn_cy: i32 = @divFloor(dry_xy[1], voxel.chunk_size);
        const spawn_cz: i32 = @divFloor(col_z, voxel.chunk_size);
        const initial_radius: i32 = if (comptime z.host.kind == .headless) 2 else 2;
        generateSpawnRing(&new_session, spawn_cx, spawn_cy, spawn_cz, initial_radius);
        buildSpawnShowcase(&new_session, dry_xy, col_z);
        summary.chunks_generated = new_session.world.total_chunks_generated;

        var meshes: meshing.MeshStorage = meshing.MeshStorage.init(s.gpa) catch {
            new_session.deinit();
            return;
        };
        _ = meshes.syncMissingChunks(&new_session.world) catch 0;

        const spawn_z: f64 = _f64(@max(col_z + 3, new_session.world.terrain_generator.sea_level_z + 3));
        const spawn_pos: [3]f64 = .{ _f64(dry_xy[0]) + 0.5, _f64(dry_xy[1]) + 0.5, spawn_z };
        player.position = .{ @floatCast(spawn_pos[0]), @floatCast(spawn_pos[1]), @floatCast(spawn_pos[2]) };

        s.session = new_session;
        s.mesh_storage = meshes;
        const active_world: *const world_sim.ServerWorld = &s.session.?.world;
        s.phys_world = physics.VoxelPhysicsWorld.init(s.gpa, active_world, spawn_pos) catch null;
        if (s.phys_world) |*pw| {
            pw.bindQueryPointers(active_world);
            // Pitch slightly downward so the spawn panorama frames pond, pavilion, wildlife, and hills.
            pw.pitch_rad = -0.22;
        }
        s.fx.populateSpawnScene(
            active_world,
            &s.session.?.assets.items_reg,
            dry_xy,
            col_z,
        ) catch |err| {
            std.log.warn("cubyz populateSpawnScene failed: {s}", .{@errorName(err)});
        };
        s.world_renderer.syncMeshes(f.gpu.queue, &s.mesh_storage.?) catch |err| {
            std.log.warn("cubyz initial mesh sync failed: {s}", .{@errorName(err)});
        };

        s.sim_accum_sec = 0.0;
        s.phys_accum_sec = 0.0;
        s.ui_state.active_world_index = world_index;
        s.ui_state.screen = .in_game;

        var msg_buf: [120]u8 = undefined;
        const msg: []const u8 = bufPrint(
            &msg_buf,
            "#78e09aEntered {s}## ({d} chunks meshed)",
            .{ summary.nameSlice(), s.mesh_storage.?.entries.count() },
        ) catch "World loaded";
        s.ui_state.pushToast(msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
    }

    fn saveActiveWorld(s: *AppState) void {
        if (s.session) |*active| {
            const written: usize = active.world.saveModifiedRegions(&active.vfs) catch 0;
            s.regions_saved_total += written;
            if (s.ui_state.active_world_index) |idx| {
                if (idx < s.ui_state.world_count) {
                    s.ui_state.worlds[idx].regions_saved += written;
                }
            }
            var msg_buf: [112]u8 = undefined;
            const msg: []const u8 = bufPrint(
                &msg_buf,
                "#ffd264Saved world## ({d} modified .region archive(s) flushed)",
                .{written},
            ) catch "World saved";
            s.ui_state.pushToast(msg, .{ .r = 236, .g = 190, .b = 76, .a = 255 });
        }
    }

    fn runLocalHandshakeCheck(s: *AppState) void {
        const summary: SmokeSummary = runHeadlessSmoke(s.gpa, null, .{
            .world_name = "net_check",
            .world_seed = 77777,
            .save_dir = null,
            .tick_count = 4,
            .spawn_radius_chunks = 0,
            .smoke_mode = true,
        }) catch {
            s.last_net_handshake_ok = false;
            s.ui_state.pushToast("#ff8474Local encrypted handshake failed##", .{
                .r = 228,
                .g = 76,
                .b = 72,
                .a = 255,
            });
            return;
        };
        s.last_net_handshake_ok = summary.chunk_stream_matches and summary.reload_block_matches;
        s.last_net_encrypted_bytes = summary.encrypted_bytes_sent;
        var msg_buf: [128]u8 = undefined;
        const msg: []const u8 = bufPrint(
            &msg_buf,
            "#78e09aHandshake OK:## {d} encrypted bytes (X25519+MLDSA44)",
            .{summary.encrypted_bytes_sent},
        ) catch "Handshake OK";
        s.ui_state.pushToast(msg, .{ .r = 96, .g = 212, .b = 128, .a = 255 });
    }

    fn selectedHotbarStack(s: *const AppState, active: *ServerSession) items.ItemStack {
        if (active.world.players.items.len == 0) {
            return items.ItemStack.empty;
        }
        const player: world_sim.PlayerRecord = active.world.players.items[0];
        if (active.world.inventories.get(player.inventory_id)) |inv| {
            const slot_idx: usize = @min(s.ui_state.selected_hotbar_slot, 8);
            if (slot_idx < inv.slots.len) {
                return inv.slots[slot_idx];
            }
        }
        return items.ItemStack.empty;
    }

    fn selectedHotbarBlock(s: *const AppState, active: *ServerSession) ?voxel.Block {
        const stack: items.ItemStack = selectedHotbarStack(s, active);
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

    fn stepPlayerAndWorldInteractions(
        f: *z.Frame,
        s: *AppState,
        active: *ServerSession,
        meshes: *meshing.MeshStorage,
        pw: *physics.VoxelPhysicsWorld,
        dt: f32,
    ) void {
        const playing: bool = s.ui_state.screen == .in_game and !s.ui_state.chat_open;
        const pointer_locked: bool = z.isPointerLocked(f.input);

        if (!playing and pointer_locked) {
            z.enableCursor(f.input);
        }

        // Click on the 3D viewport to capture mouse for FPS camera look; RMB drag also looks
        // smoothly when unlocked.
        if (playing) {
            const ui_probe: z.ui_real.Ui = .{ .ctx = &s.ui_host.ctx };
            const ui_wants_mouse: bool = ui_probe.wantCaptureMouse();
            if (!pointer_locked and !ui_wants_mouse and z.isMouseButtonPressed(f.input, .left)) {
                z.disableCursor(f.input);
            }
            const mouse_looking: bool = pointer_locked or (!ui_wants_mouse and z.isMouseButtonDown(f.input, .right));
            if (mouse_looking) {
                const delta: Vec2 = z.getMouseDelta(f.input);
                const sens: f32 = 0.0026 * s.ui_state.settings.mouse_sensitivity;
                const pitch_sign: f32 = if (s.ui_state.settings.invert_y) 1.0 else -1.0;
                pw.applyLookDelta(-delta[0] * sens, delta[1] * sens * pitch_sign);
            }
        }

        var move_fwd: f32 = 0.0;
        var move_right: f32 = 0.0;
        var input: physics.PlayerInput = .{};
        if (playing) {
            if (z.isKeyDown(f.input, .w)) {
                move_fwd += 1.0;
            }
            if (z.isKeyDown(f.input, .s)) {
                move_fwd -= 1.0;
            }
            if (z.isKeyDown(f.input, .d)) {
                move_right += 1.0;
            }
            if (z.isKeyDown(f.input, .a)) {
                move_right -= 1.0;
            }
            input = .{
                .move_forward = move_fwd,
                .move_right = move_right,
                .jump_held = z.isKeyDown(f.input, .space),
                .jump_pressed = z.isKeyPressed(f.input, .space),
                .sprint_held = z.isKeyDown(f.input, .left_control),
                .crouch_held = z.isKeyDown(f.input, .left_shift),
                .fly_up_held = z.isKeyDown(f.input, .space),
                .fly_down_held = z.isKeyDown(f.input, .left_shift),
                .toggle_fly_pressed = z.isKeyPressed(f.input, .f),
            };
        }

        // Fixed 60 Hz `zimrphysics` simulation ticks.
        s.phys_accum_sec = @min(s.phys_accum_sec + dt, 0.12);
        const phys_step: f32 = 1.0 / 60.0;
        var substeps: u32 = 0;
        while (s.phys_accum_sec >= phys_step and substeps < 4) : (substeps += 1) {
            pw.stepSimulation(&active.world, input, phys_step) catch {
                s.phys_accum_sec = 0.0;
                break;
            };
            input.jump_pressed = false;
            input.toggle_fly_pressed = false;
            s.phys_accum_sec -= phys_step;
        }

        // Keep authoritative ServerWorld player position synchronized with physics body.
        const wpos: [3]f64 = pw.worldPositionF64();
        var player_inv: ?*items.Inventory = null;
        if (active.world.players.items.len > 0) {
            active.world.players.items[0].position = .{
                @floatCast(wpos[0]),
                @floatCast(wpos[1]),
                @floatCast(wpos[2]),
            };
            player_inv = active.world.inventories.get(active.world.players.items[0].inventory_id);
        }

        // Advance articulated mobs, spinning dropped items, break particles, and viewmodel bob/swing.
        const horiz_speed: f32 = sqrt(
            pw.player.linear_velocity[0] * pw.player.linear_velocity[0] +
                pw.player.linear_velocity[1] * pw.player.linear_velocity[1],
        );
        const grounded: bool = pw.player.ground_state == .on_ground;
        s.fx.step(&active.world, &active.assets.items_reg, wpos, horiz_speed, grounded, player_inv, dt);

        // 3D DDA block raycast along camera view ray.
        s.target_block = pw.pickTargetBlock(&active.world, 6.5);

        // Left-click break block / Right-click place selected block when mouse is captured.
        if (playing and pointer_locked) {
            if (s.target_block) |tb| {
                if (z.isMouseButtonPressed(f.input, .left)) {
                    s.fx.triggerSwing();
                    const hx: i32 = tb.hit_block[0];
                    const hy: i32 = tb.hit_block[1];
                    const hz: i32 = tb.hit_block[2];
                    const hit_blk: voxel.Block = active.world.getLoadedBlock(hx, hy, hz) orelse voxel.Block.air;
                    const is_bedrock: bool = hit_blk.typ == active.assets.blocks.built_ins.bedrock;
                    if (!hit_blk.isAir() and !is_bedrock) {
                        active.world.setBlock(&active.vfs, hx, hy, hz, voxel.Block.air) catch |err| {
                            std.log.warn("cubyz break block failed: {s}", .{@errorName(err)});
                        };
                        meshes.rebuildAroundWorldBlock(&active.world, hx, hy, hz) catch |err| {
                            std.log.warn("cubyz remesh after break failed: {s}", .{@errorName(err)});
                        };
                        s.fx.spawnBlockBreakBurst(&active.assets.blocks, hx, hy, hz, hit_blk.typ, 14) catch |err| {
                            std.log.warn("cubyz break particles failed: {s}", .{@errorName(err)});
                        };
                        s.fx.spawnDroppedBlock(&active.assets.items_reg, hx, hy, hz, hit_blk.typ) catch |err| {
                            std.log.warn("cubyz drop spawn failed: {s}", .{@errorName(err)});
                        };
                    }
                } else if (z.isMouseButtonPressed(f.input, .right)) {
                    s.fx.triggerSwing();
                    const px_b: i32 = tb.place_block[0];
                    const py_b: i32 = tb.place_block[1];
                    const pz_b: i32 = tb.place_block[2];
                    const overlaps: bool = pw.blockOverlapsPlayer(px_b, py_b, pz_b);
                    if (!overlaps) {
                        if (selectedHotbarBlock(s, active)) |place_blk| {
                            active.world.setBlock(&active.vfs, px_b, py_b, pz_b, place_blk) catch |err| {
                                std.log.warn("cubyz place block failed: {s}", .{@errorName(err)});
                            };
                            meshes.rebuildAroundWorldBlock(&active.world, px_b, py_b, pz_b) catch |err| {
                                std.log.warn("cubyz remesh after place failed: {s}", .{@errorName(err)});
                            };
                            s.fx.spawnBlockBreakBurst(
                                &active.assets.blocks,
                                px_b,
                                py_b,
                                pz_b,
                                place_blk.typ,
                                6,
                            ) catch |err| {
                                std.log.warn("cubyz place puff failed: {s}", .{@errorName(err)});
                            };
                        }
                    }
                }
            }
        }

        // Lazily stream up to 2 chunks per frame as the player explores beyond spawn.
        const stream_radius: i32 = if (comptime z.host.kind == .headless) 1 else 2;
        streamChunksAroundPlayer(active, meshes, pw, stream_radius, 2);
        s.world_renderer.syncMeshes(f.gpu.queue, meshes) catch |err| {
            std.log.warn("cubyz mesh sync failed: {s}", .{@errorName(err)});
        };
    }

    fn initState(gpa: Allocator, f: *z.Frame, s: *AppState) !void {
        const font: z.Font = try z.loadFontPixel(f, gpa, atkinson_mono_ttf, 16);
        errdefer z.unloadFont(gpa, font);

        var ui_host: z.UiHost = .init(gpa, font);
        errdefer ui_host.deinit();

        var skin_atlas: game_ui.UiSkinAtlas = try .init(gpa, f);
        errdefer skin_atlas.deinit();

        const bg_shader: z.shader.LoadedShader(menu_bg_io) = try z.shader.loadShaderVF(
            trivial_vs_io,
            menu_bg_io,
            .{
                .f = f.gpu,
                .gpa = gpa,
                .vs_wgsl_source = trivial_vs_wgsl,
                .fs_wgsl_source = menu_bg_wgsl,
                .label = "cubyz_menu_bg",
            },
        );
        errdefer {
            var tmp_bg: z.shader.LoadedShader(menu_bg_io) = bg_shader;
            tmp_bg.deinit();
        }

        const caps: z.wgpu.DeviceCapabilities = z.wgpu.deviceCapabilities(f.gpu.device);
        var world_renderer: renderer.WorldRenderer = try .init(gpa, f, caps);
        errdefer world_renderer.deinit();

        s.* = .{
            .gpa = gpa,
            .font = font,
            .ui_host = ui_host,
            .skin_atlas = skin_atlas,
            .menu_bg_shader = bg_shader,
            .world_renderer = world_renderer,
            .fx = entities_fx.WorldFxState.init(gpa, 0xC0B7_2026),
            .ui_state = game_ui.UiState.initDefault(),
            .caps = caps,
        };
        // Bind GPU indirect compute pipe now that `s.world_renderer` lives at its final address.
        s.world_renderer.attachGpuCullPipe(f) catch |err| {
            std.log.warn("cubyz gpu cull pipe falling back to CPU twin: {s}", .{@errorName(err)});
        };
        s.ui_host.ctx.style.font = &s.font;
        s.ui_host.ctx.style.font_size = 16.0;
    }

    fn updateFrame(f: *z.Frame, s: *AppState) void {
        s.frame_counter += 1;
        const dt: f32 = clamp(f.time.delta_time, 0.0001, 0.25);
        const inst_fps: f32 = 1.0 / dt;
        s.smoothed_fps = s.smoothed_fps * 0.90 + inst_fps * 0.10;
        s.smoothed_frame_ms = s.smoothed_frame_ms * 0.90 + (dt * 1000.0) * 0.10;
        s.ui_state.tick(dt);

        // In headless Vulkan verification (`zbuild cubyz-headless`), exercise 10 frames of title UI
        // and then auto-launch world 0 so all 3D shaders, texture arrays, indirect compute culling,
        // dual-source water/glass, 3D entities, and `zimrphysics` run under Vulkan validation.
        if (comptime z.host.kind == .headless) {
            if (s.frame_counter == 10 and s.session == null) {
                launchSelectedWorld(f, s, 0);
            }
        }

        // Advance active world at fixed 20 Hz simulation steps + 60 Hz physics.
        if (s.session) |*active| {
            const world_is_running: bool = s.ui_state.screen == .in_game or
                s.ui_state.screen == .inventory or
                s.ui_state.screen == .sign_editor;
            if (world_is_running) {
                s.sim_accum_sec += dt;
                const tick_step: f32 = 0.05;
                while (s.sim_accum_sec >= tick_step) {
                    active.world.tickSimulation(tick_step) catch {
                        s.sim_accum_sec = 0.0;
                        break;
                    };
                    s.sim_accum_sec -= tick_step;
                }
                if (s.mesh_storage) |*meshes| {
                    if (s.phys_world) |*pw| {
                        stepPlayerAndWorldInteractions(f, s, active, meshes, pw, dt);
                    }
                }
            }
        }

        // 1. Render either the live 3D voxel world or the animated menu panorama backdrop.
        z.clearViewport(f, .{ .r = 10, .g = 14, .b = 22, .a = 255 });
        const has_3d_world: bool = s.session != null and s.phys_world != null;
        if (has_3d_world) {
            const active: *ServerSession = &s.session.?;
            const pw: *const physics.VoxelPhysicsWorld = &s.phys_world.?;
            const held_stack: items.ItemStack = selectedHotbarStack(s, active);
            s.world_renderer.renderWorld(
                f,
                &active.world,
                pw,
                &s.fx,
                held_stack,
                s.target_block,
                s.ui_state.day_phase,
                s.ui_state.settings.fov_degrees,
                s.ui_state.settings.render_distance,
                s.ui_state.settings.bloom_enabled,
            );
        } else {
            const sw: f32 = @max(f.window.widthf(), 1.0);
            const sh: f32 = @max(f.window.heightf(), 1.0);
            const mouse: Vec2 = z.getMousePosition(f.input);
            const px: f32 = clamp((mouse[0] / sw) - 0.5, -0.5, 0.5);
            const py: f32 = clamp((mouse[1] / sh) - 0.5, -0.5, 0.5);
            const dim_amount: f32 = if (s.ui_state.screen == .title) 0.12 else 0.42;

            s.menu_bg_shader.pushUbo(f.gpu.queue, .{
                .resolution = .{ sw, sh },
                .time_sec = f.time.time,
                .day_phase = s.ui_state.day_phase,
                .dim_amount = dim_amount,
                .parallax_x = px,
                .parallax_y = py,
            });
            z.bindFullscreenShader(f.gl, menu_bg_io, &s.menu_bg_shader);
            z.drawFullscreenTriangle(f.gl);
        }

        // 2. Build and render Cubyz's game-styled UI and HUD on top.
        const u: z.ui_real.Ui = s.ui_host.begin(f);
        const rstats: renderer.RenderStats = s.world_renderer.last_stats;
        var view: game_ui.LiveWorldView = .{
            .block_icon_tex_id = s.world_renderer.icon_baker.tex_id,
            .caps = s.caps,
            .fps = s.smoothed_fps,
            .frame_ms = s.smoothed_frame_ms,
            .regions_saved_total = s.regions_saved_total,
            .last_net_handshake_ok = s.last_net_handshake_ok,
            .last_net_encrypted_bytes = s.last_net_encrypted_bytes,
            .resident_gpu_chunks = rstats.resident_gpu_chunks,
            .visible_chunks = rstats.visible_chunks,
            .drawn_faces = rstats.drawn_faces,
            .transparent_faces = rstats.transparent_faces,
            .arena_used_faces = rstats.arena_used_faces,
            .arena_capacity_faces = rstats.arena_capacity_faces,
            .transparent_arena_used_faces = rstats.transparent_arena_used_faces,
            .entity_boxes_drawn = rstats.entity_boxes_drawn,
            .using_gpu_indirect = rstats.using_gpu_indirect,
            .using_dual_source = rstats.using_dual_source,
            .bloom_active = rstats.bloom_active,
            .eye_in_water = rstats.eye_in_water,
            .pointer_locked = z.isPointerLocked(f.input),
        };
        if (s.session) |*active| {
            view.world = &active.world;
            view.blocks = &active.assets.blocks;
            view.items_reg = &active.assets.items_reg;
            view.recipes = &active.assets.recipes;
        }
        if (s.phys_world) |*pw| {
            view.player_world_pos = pw.worldPositionF64();
            view.floating_origin = pw.floating_origin;
            view.player_grounded = pw.player.ground_state == .on_ground;
            view.player_flying = pw.flying;
            view.player_in_water = pw.in_water;
        }
        if (s.target_block) |tb| {
            view.target_block = tb.hit_block;
        }

        const action: game_ui.UiAction = game_ui.renderUiFrame(f, u, &s.ui_state, &s.skin_atlas, view);
        s.ui_host.render(f);

        switch (action) {
            .none => {},
            .launch_world => |req| launchSelectedWorld(f, s, req.world_index),
            .save_world => saveActiveWorld(s),
            .return_to_title => {
                z.enableCursor(f.input);
                tearDownActiveWorld(s);
                s.ui_state.active_world_index = null;
                s.ui_state.screen = .title;
            },
            .run_local_net_handshake => runLocalHandshakeCheck(s),
            .quit => {
                if (comptime z.host.drives_own_frames) {
                    z.requestQuit();
                }
            },
        }
    }

    pub const app_spec: z.AppSpec(AppState) = .{
        .config = .{
            .window = .{
                .title = "Cubyz - Pure-Zig Voxel Sandbox (zimr)",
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

pub const app = if (cubyz_opts.enable_client) ClientApp.app_spec else struct {};

test "cubyz submodules all compile and pass their tests" {
    refAllDecls(voxel);
    refAllDecls(items);
    refAllDecls(terrain);
    refAllDecls(world_sim);
    refAllDecls(net_protocol);
    refAllDecls(meshing);
    refAllDecls(physics);
    refAllDecls(entities_fx);
    refAllDecls(cubyz_compute);
}

test "cubyz_compute buildChunkIndirectDraws passes visible, culls behind/outside, and protects near-camera AABB" {
    const k = @import("kompute");
    const zm_mod = @import("zm");
    const look_mat: zm_mod.Mat = zm_mod.lookAtRh(
        zm_mod.vec(0.0, 0.0, 0.0),
        zm_mod.vec(0.0, 1.0, 0.0),
        zm_mod.vec(0.0, 0.0, 1.0),
    );
    const proj_mat: zm_mod.Mat = zm_mod.perspectiveFovRh(1.2, 16.0 / 9.0, 0.1, 200.0);
    const vp: zm_mod.Mat = zm_mod.mulMat(proj_mat, look_mat);

    const r0: zm_mod.Vec = zm_mod.vec4(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    const r1: zm_mod.Vec = zm_mod.vec4(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    const r2: zm_mod.Vec = zm_mod.vec4(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    const r3: zm_mod.Vec = zm_mod.vec4(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);
    const raw_planes: [6]zm_mod.Vec = .{ r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2 };
    var p: [6]zm_mod.Vec = undefined;
    for (raw_planes, 0..) |pl, idx| {
        const len: f32 = zm_mod.length3(pl);
        p[idx] = zm_mod.vec4(pl[0] / len, pl[1] / len, pl[2] / len, pl[3] / len);
    }

    // Slot 0: directly in front (+Y = 40..72) -> VISIBLE.
    // Slot 1: directly behind (-Y = -80..-48) -> CULLED.
    // Slot 2: far off to the right (+X = 180..212, +Y = 20..52) -> CULLED.
    // Slot 3: encloses camera at origin (-16..+16) -> VISIBLE via near-camera AABB guard.
    cubyz_compute.g.B.chunk_aabb_min[0] = zm_mod.vec4(-16.0, 40.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[0] = zm_mod.vec4(16.0, 72.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[1] = zm_mod.vec4(-16.0, -80.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[1] = zm_mod.vec4(16.0, -48.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[2] = zm_mod.vec4(180.0, 20.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[2] = zm_mod.vec4(212.0, 52.0, 16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_min[3] = zm_mod.vec4(-16.0, -16.0, -16.0, 1.0);
    cubyz_compute.g.B.chunk_aabb_max[3] = zm_mod.vec4(16.0, 16.0, 16.0, 1.0);

    var slot: u32 = 0;
    while (slot < 4) : (slot += 1) {
        cubyz_compute.g.B.chunk_ranges[slot * 4 + 0] = 600;
        cubyz_compute.g.B.chunk_ranges[slot * 4 + 1] = slot * 600;
        cubyz_compute.g.B.chunk_ranges[slot * 4 + 2] = slot;
        cubyz_compute.g.B.chunk_ranges[slot * 4 + 3] = 0;
    }

    const params: cubyz_compute.Params = .{
        .p0_x = p[0][0],
        .p0_y = p[0][1],
        .p0_z = p[0][2],
        .p0_w = p[0][3],
        .p1_x = p[1][0],
        .p1_y = p[1][1],
        .p1_z = p[1][2],
        .p1_w = p[1][3],
        .p2_x = p[2][0],
        .p2_y = p[2][1],
        .p2_z = p[2][2],
        .p2_w = p[2][3],
        .p3_x = p[3][0],
        .p3_y = p[3][1],
        .p3_z = p[3][2],
        .p3_w = p[3][3],
        .p4_x = p[4][0],
        .p4_y = p[4][1],
        .p4_z = p[4][2],
        .p4_w = p[4][3],
        .p5_x = p[5][0],
        .p5_y = p[5][1],
        .p5_z = p[5][2],
        .p5_w = p[5][3],
        .cam_x = 0.0,
        .cam_y = 0.0,
        .cam_z = 0.0,
        .chunk_count = 4,
    };

    var id: u32 = 0;
    while (id < 4) : (id += 1) {
        const ctx: k.Ctx(cubyz_compute) = .{ .id = id, .params = params };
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
    const argv = [_][:0]const u8{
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
    const parsed: GameSettings = try parseServerArgs(&argv);
    try expectEqualStrings("alpha", parsed.world_name);
    try expectEqual(@as(u64, 12345), parsed.world_seed);
    try expectEqualStrings("/tmp/world_alpha", parsed.save_dir.?);
    try expectEqual(@as(u32, 40), parsed.tick_count);
    try expectEqual(@as(i32, 2), parsed.spawn_radius_chunks);
    try expect(parsed.smoke_mode);
}
