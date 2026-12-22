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
const net_core = @import("net_core");

pub const voxel = @import("voxel.zig");
pub const items = @import("items.zig");
pub const terrain = @import("terrain.zig");
pub const world_sim = @import("world_sim.zig");
pub const net_protocol = @import("net_protocol.zig");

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

test "cubyz submodules all compile and pass their tests" {
    refAllDecls(voxel);
    refAllDecls(items);
    refAllDecls(terrain);
    refAllDecls(world_sim);
    refAllDecls(net_protocol);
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
