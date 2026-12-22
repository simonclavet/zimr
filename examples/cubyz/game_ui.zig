//! Cubyz zimr port - game-styled menus, HUD, inventory, crafting, chat, and debug overlays.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//! Architectural invariant: ZERO mutable module globals. All UI state lives in `UiState` and
//! `UiSkinAtlas`, owned explicitly by `AppState` in `cubyz.zig`.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const physics = @import("physics.zig");

const Allocator = std.mem.Allocator;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const clamp = zm.clamp;
const bufPrint = std.fmt.bufPrint;
const parseInt = std.fmt.parseInt;
const startsWith = std.mem.startsWith;

pub const Ui = z.ui_real.Ui;
pub const Preset = z.ui_real.Preset;
pub const NineSlice = z.ui_real.NineSlice;
pub const GameSkin = z.ui_real.GameSkin;
pub const ItemSlotEvent = z.ui_real.ItemSlotEvent;
pub const CrosshairStyle = z.ui_real.CrosshairStyle;
pub const ToastEntry = z.ui_real.ToastEntry;

/// Active top-level game screen / modal state.
pub const MenuScreen = enum {
    title,
    worlds,
    multiplayer,
    settings,
    in_game,
    pause,
    inventory,
    sign_editor,
};

/// Saved world metadata listed on the Singleplayer World Selection screen.
pub const WorldSummary = struct {
    name_buf: [48]u8 = @splat(0),
    name_len: usize = 0,
    seed: u64 = 0x5A17_C0B12,
    gamemode: world_sim.Gamemode = .survival,
    chunks_generated: u64 = 0,
    regions_saved: usize = 0,

    pub fn fromName(
        name: []const u8,
        seed: u64,
        gamemode: world_sim.Gamemode,
    ) WorldSummary {
        var out: WorldSummary = .{ .seed = seed, .gamemode = gamemode };
        const n: usize = @min(name.len, out.name_buf.len);
        @memcpy(out.name_buf[0..n], name[0..n]);
        out.name_len = n;
        return out;
    }

    pub fn nameSlice(self: *const WorldSummary) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

/// Player-configurable graphics, audio, and control settings.
pub const ClientSettings = struct {
    render_distance: f32 = 8.0,
    fov_degrees: f32 = 75.0,
    resolution_scale: f32 = 1.0,
    ui_preset: Preset = .game_voxel,
    use_9slice_skin: bool = true,
    bloom_enabled: bool = true,
    crosshair_style: CrosshairStyle = .plus,
    day_cycle_speed: f32 = 1.0,
    master_volume: f32 = 0.80,
    music_volume: f32 = 0.65,
    sfx_volume: f32 = 0.85,
    mouse_sensitivity: f32 = 1.0,
    invert_y: bool = false,
};

/// One chat log entry stored inline in `UiState`.
pub const ChatLine = struct {
    buf: [192]u8 = @splat(0),
    len: usize = 0,

    pub fn slice(self: *const ChatLine) []const u8 {
        return self.buf[0..self.len];
    }
};

/// One fading toast stored inline in `UiState`.
pub const LiveToast = struct {
    buf: [128]u8 = @splat(0),
    len: usize = 0,
    age_sec: f32 = 0.0,
    duration_sec: f32 = 3.6,
    accent: Color = .{ .r = 96, .g = 208, .b = 128, .a = 255 },
    active: bool = false,
};

/// High-level action returned from `renderUiFrame` to `cubyz.zig` (avoids any import cycle).
pub const UiAction = union(enum) {
    none: void,
    launch_world: struct {
        world_index: usize,
    },
    save_world: void,
    export_world: void,
    return_to_title: void,
    run_local_net_handshake: void,
    connect_remote_server: void,
    disconnect_remote_server: void,
    throw_crate: void,
    drop_compound: void,
    trigger_explosion: void,
    quit: void,
};

/// Read-only world, 3D renderer, physics, and GPU telemetry passed into `renderUiFrame` each frame.
pub const LiveWorldView = struct {
    world: ?*world_sim.ServerWorld = null,
    blocks: ?*const voxel.BlockRegistry = null,
    items_reg: ?*const items.ItemRegistry = null,
    recipes: ?*const items.RecipeBook = null,
    block_icon_tex_id: u32 = 0,
    caps: z.wgpu.DeviceCapabilities = .{},
    fps: f32 = 60.0,
    frame_ms: f32 = 16.67,
    regions_saved_total: usize = 0,
    last_net_handshake_ok: bool = false,
    last_net_encrypted_bytes: u64 = 0,
    resident_gpu_chunks: u32 = 0,
    visible_chunks: u32 = 0,
    drawn_faces: u64 = 0,
    transparent_faces: u64 = 0,
    arena_used_faces: u32 = 0,
    arena_capacity_faces: u32 = 1_125_000,
    transparent_arena_used_faces: u32 = 0,
    entity_boxes_drawn: u32 = 0,
    using_gpu_indirect: bool = false,
    using_dual_source: bool = false,
    bloom_active: bool = true,
    eye_in_water: bool = false,
    player_world_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    floating_origin: [3]i32 = .{ 0, 0, 0 },
    player_grounded: bool = false,
    player_flying: bool = false,
    player_in_water: bool = false,
    pointer_locked: bool = false,
    target_block: ?[3]i32 = null,
    workers_parallel: bool = false,
    worker_jobs_active: u32 = 0,
    worker_jobs_completed: u64 = 0,
    storage_backend: []const u8 = "memory",
    archive_bytes_ready: usize = 0,
    remote_connected: bool = false,
    remote_connecting: bool = false,
    remote_status: []const u8 = "Offline",
    audio_active: bool = false,
    phys_telemetry: physics.PhysicsDebugTelemetry = .{},
    targeted_entity_kind: ?physics.DynamicBodyKind = null,
};

/// Procedural 256x64 pixel-art 9-slice UI atlas uploaded once to GPU (`1` texture slot).
pub const UiSkinAtlas = struct {
    pub const width: u32 = 256;
    pub const height: u32 = 64;
    pub const tile_px: u32 = 32;

    texture: z.WgpuTexture,
    tex_id: u32,
    skin: GameSkin,

    fn putPixel(pixels: []u8, x: u32, y: u32, col: Color) void {
        if (x >= width or y >= height) {
            return;
        }
        const idx: usize = (@as(usize, y) * @as(usize, width) + @as(usize, x)) * 4;
        pixels[idx + 0] = col.r;
        pixels[idx + 1] = col.g;
        pixels[idx + 2] = col.b;
        pixels[idx + 3] = col.a;
    }

    fn clampByte(v: i16) u8 {
        if (v < 0) {
            return 0;
        }
        if (v > 255) {
            return 255;
        }
        return @intCast(v);
    }

    /// Paint one 32x32 beveled voxel panel tile at grid cell `(tile_col, tile_row)` with subtle stone grain.
    fn paintBeveledTile(
        pixels: []u8,
        tile_col: u32,
        tile_row: u32,
        fill: Color,
        outer_border: Color,
        bevel_hi: Color,
        bevel_lo: Color,
        grain_strength: u8,
    ) void {
        const ox: u32 = tile_col * tile_px;
        const oy: u32 = tile_row * tile_px;
        var y: u32 = 0;
        while (y < tile_px) : (y += 1) {
            var x: u32 = 0;
            while (x < tile_px) : (x += 1) {
                const is_outer: bool = x == 0 or y == 0 or x == tile_px - 1 or y == tile_px - 1;
                const is_hi: bool = !is_outer and (x <= 2 or y <= 2);
                const is_lo: bool = !is_outer and !is_hi and (x >= tile_px - 3 or y >= tile_px - 3);

                var col: Color = fill;
                if (is_outer) {
                    col = outer_border;
                } else if (is_hi) {
                    col = bevel_hi;
                } else if (is_lo) {
                    col = bevel_lo;
                } else if (grain_strength > 0) {
                    const hash: u32 = (x *% 374761393 +% y *% 668265263 +% tile_col *% 2246822519) >> 24;
                    const delta: i16 = @as(i16, @intCast(hash % (@as(u32, grain_strength) * 2 + 1))) -
                        @as(i16, grain_strength);
                    col.r = clampByte(@as(i16, col.r) + delta);
                    col.g = clampByte(@as(i16, col.g) + delta);
                    col.b = clampByte(@as(i16, col.b) + delta);
                }
                putPixel(pixels, ox + x, oy + y, col);
            }
        }
    }

    fn tileNineSlice(tex_id: u32, tile_col: u32, tile_row: u32, border: f32) NineSlice {
        const inv_w: f32 = 1.0 / _f32(width);
        const inv_h: f32 = 1.0 / _f32(height);
        const x0: f32 = _f32(tile_col * tile_px);
        const y0: f32 = _f32(tile_row * tile_px);
        const x1: f32 = x0 + _f32(tile_px);
        const y1: f32 = y0 + _f32(tile_px);
        return .{
            .tex_id = tex_id,
            .tex_size = .{ _f32(tile_px), _f32(tile_px) },
            .uv_min = .{ x0 * inv_w, y0 * inv_h },
            .uv_max = .{ x1 * inv_w, y1 * inv_h },
            .border_px = .{ border, border, border, border },
        };
    }

    pub fn init(gpa: Allocator, f: *z.Frame) Allocator.Error!UiSkinAtlas {
        const byte_count: usize = @as(usize, width) * @as(usize, height) * 4;
        const pixels: []u8 = try gpa.alloc(u8, byte_count);
        defer gpa.free(pixels);
        @memset(pixels, 0);

        // Row 0: Window, Panel, Button Idle, Button Hovered, Button Active, Button Disabled, Slot, Selected Slot
        paintBeveledTile(
            pixels,
            0,
            0,
            .{ .r = 22, .g = 26, .b = 32, .a = 236 },
            .{ .r = 8, .g = 10, .b = 14, .a = 250 },
            .{ .r = 74, .g = 86, .b = 98, .a = 240 },
            .{ .r = 12, .g = 14, .b = 18, .a = 245 },
            4,
        );
        paintBeveledTile(
            pixels,
            1,
            0,
            .{ .r = 16, .g = 20, .b = 26, .a = 222 },
            .{ .r = 10, .g = 12, .b = 16, .a = 240 },
            .{ .r = 26, .g = 32, .b = 40, .a = 230 },
            .{ .r = 62, .g = 72, .b = 84, .a = 220 },
            3,
        );
        paintBeveledTile(
            pixels,
            2,
            0,
            .{ .r = 56, .g = 64, .b = 74, .a = 242 },
            .{ .r = 12, .g = 15, .b = 19, .a = 255 },
            .{ .r = 114, .g = 126, .b = 138, .a = 250 },
            .{ .r = 28, .g = 34, .b = 40, .a = 250 },
            5,
        );
        paintBeveledTile(
            pixels,
            3,
            0,
            .{ .r = 74, .g = 122, .b = 82, .a = 248 },
            .{ .r = 16, .g = 28, .b = 18, .a = 255 },
            .{ .r = 146, .g = 206, .b = 152, .a = 255 },
            .{ .r = 38, .g = 74, .b = 44, .a = 255 },
            5,
        );
        paintBeveledTile(
            pixels,
            4,
            0,
            .{ .r = 196, .g = 146, .b = 48, .a = 255 },
            .{ .r = 28, .g = 20, .b = 8, .a = 255 },
            .{ .r = 248, .g = 212, .b = 116, .a = 255 },
            .{ .r = 128, .g = 86, .b = 22, .a = 255 },
            4,
        );
        paintBeveledTile(
            pixels,
            5,
            0,
            .{ .r = 36, .g = 40, .b = 46, .a = 210 },
            .{ .r = 16, .g = 18, .b = 22, .a = 220 },
            .{ .r = 52, .g = 58, .b = 64, .a = 210 },
            .{ .r = 24, .g = 28, .b = 32, .a = 210 },
            2,
        );
        paintBeveledTile(
            pixels,
            6,
            0,
            .{ .r = 28, .g = 32, .b = 38, .a = 232 },
            .{ .r = 10, .g = 12, .b = 16, .a = 250 },
            .{ .r = 14, .g = 16, .b = 20, .a = 245 },
            .{ .r = 84, .g = 94, .b = 106, .a = 240 },
            3,
        );
        paintBeveledTile(
            pixels,
            7,
            0,
            .{ .r = 56, .g = 62, .b = 72, .a = 246 },
            .{ .r = 244, .g = 196, .b = 72, .a = 255 },
            .{ .r = 255, .g = 224, .b = 124, .a = 255 },
            .{ .r = 186, .g = 132, .b = 34, .a = 255 },
            3,
        );

        // Row 1: Tooltip, Bar Track, Bar Fill (white so statBar tints it cleanly).
        paintBeveledTile(
            pixels,
            0,
            1,
            .{ .r = 14, .g = 18, .b = 24, .a = 246 },
            .{ .r = 216, .g = 172, .b = 74, .a = 245 },
            .{ .r = 66, .g = 78, .b = 96, .a = 230 },
            .{ .r = 10, .g = 12, .b = 16, .a = 240 },
            2,
        );
        paintBeveledTile(
            pixels,
            1,
            1,
            .{ .r = 14, .g = 17, .b = 22, .a = 236 },
            .{ .r = 8, .g = 10, .b = 14, .a = 255 },
            .{ .r = 22, .g = 26, .b = 32, .a = 245 },
            .{ .r = 72, .g = 82, .b = 94, .a = 240 },
            0,
        );
        paintBeveledTile(
            pixels,
            2,
            1,
            .{ .r = 235, .g = 235, .b = 235, .a = 255 },
            .{ .r = 255, .g = 255, .b = 255, .a = 255 },
            .{ .r = 255, .g = 255, .b = 255, .a = 255 },
            .{ .r = 190, .g = 190, .b = 190, .a = 255 },
            0,
        );

        const img: z.Image = .{
            .data = pixels.ptr,
            .width = @intCast(width),
            .height = @intCast(height),
            .mipmaps = 1,
            .format = 7, // RGBA8
        };
        const texture: z.WgpuTexture = z.loadTextureFromImage(f.gl, img);
        const tex_id: u32 = z.registerTexture(f.gl, texture);

        return .{
            .texture = texture,
            .tex_id = tex_id,
            .skin = .{
                .window_bg = tileNineSlice(tex_id, 0, 0, 4.0),
                .panel_bg = tileNineSlice(tex_id, 1, 0, 4.0),
                .button_idle = tileNineSlice(tex_id, 2, 0, 4.0),
                .button_hovered = tileNineSlice(tex_id, 3, 0, 4.0),
                .button_active = tileNineSlice(tex_id, 4, 0, 4.0),
                .button_disabled = tileNineSlice(tex_id, 5, 0, 4.0),
                .slot_bg = tileNineSlice(tex_id, 6, 0, 4.0),
                .slot_selected = tileNineSlice(tex_id, 7, 0, 4.0),
                .tooltip_bg = tileNineSlice(tex_id, 0, 1, 4.0),
                .bar_track = tileNineSlice(tex_id, 1, 1, 3.0),
                .bar_fill = tileNineSlice(tex_id, 2, 1, 2.0),
            },
        };
    }

    pub fn deinit(self: *UiSkinAtlas) void {
        self.texture.deinit();
    }
};

fn copyIntoBuf(buf: []u8, out_len: *usize, text: []const u8) void {
    const n: usize = @min(text.len, buf.len);
    @memcpy(buf[0..n], text[0..n]);
    out_len.* = n;
}

/// Explicit, zero-global UI state owned by `AppState` in `cubyz.zig`.
pub const UiState = struct {
    screen: MenuScreen = .title,
    return_screen: MenuScreen = .title,
    settings: ClientSettings = .{},
    settings_tab: usize = 0,

    // World catalog (up to 16 local worlds in memory/VFS).
    worlds: [16]WorldSummary = undefined,
    world_count: usize = 0,
    selected_world_index: usize = 0,
    active_world_index: ?usize = null,
    new_world_name_buf: [48]u8 = @splat(0),
    new_world_name_len: usize = 0,
    new_world_seed_buf: [24]u8 = @splat(0),
    new_world_seed_len: usize = 0,
    new_world_gamemode: world_sim.Gamemode = .survival,

    // Multiplayer + Account identity.
    server_addr_buf: [96]u8 = @splat(0),
    server_addr_len: usize = 0,
    player_name_buf: [32]u8 = @splat(0),
    player_name_len: usize = 0,
    account_phrase_buf: [64]u8 = @splat(0),
    account_phrase_len: usize = 0,
    account_fingerprint_buf: [32]u8 = @splat(0),
    account_fingerprint_len: usize = 0,

    // In-game HUD & Inventory state.
    selected_hotbar_slot: usize = 0,
    inventory_tab: usize = 0, // 0 = Backpack & Crafting, 1 = Crafting Recipes
    player_health: f32 = 88.0,
    player_max_health: f32 = 100.0,
    player_energy: f32 = 74.0,
    player_max_energy: f32 = 100.0,
    player_oxygen: f32 = 100.0,
    player_max_oxygen: f32 = 100.0,
    day_phase: f32 = 0.42,
    show_f3_debug: bool = false,
    show_f8_skin_inspector: bool = false,
    show_f9_physics: bool = false,

    // Chat + Slash commands.
    chat_open: bool = false,
    chat_input_buf: [140]u8 = @splat(0),
    chat_input_len: usize = 0,
    chat_lines: [12]ChatLine = @splat(.{}),
    chat_count: usize = 0,

    // Sign editor text (4 lines).
    sign_lines: [4][40]u8 = @splat(@splat(0)),
    sign_lens: [4]usize = @splat(0),

    // Transient toast notifications.
    toasts: [6]LiveToast = @splat(.{}),

    fn writeChatAt(self: *UiState, idx: usize, line: []const u8) void {
        const n: usize = @min(line.len, self.chat_lines[idx].buf.len);
        @memcpy(self.chat_lines[idx].buf[0..n], line[0..n]);
        self.chat_lines[idx].len = n;
    }

    pub fn pushChat(self: *UiState, line: []const u8) void {
        if (self.chat_count < self.chat_lines.len) {
            self.writeChatAt(self.chat_count, line);
            self.chat_count += 1;
        } else {
            var i: usize = 1;
            while (i < self.chat_lines.len) : (i += 1) {
                self.chat_lines[i - 1] = self.chat_lines[i];
            }
            self.writeChatAt(self.chat_lines.len - 1, line);
        }
    }

    pub fn pushToast(self: *UiState, msg: []const u8, accent: Color) void {
        var target_idx: usize = 0;
        var oldest_age: f32 = -1.0;
        for (&self.toasts, 0..) |*slot, i| {
            if (!slot.active) {
                target_idx = i;
                break;
            }
            if (slot.age_sec > oldest_age) {
                oldest_age = slot.age_sec;
                target_idx = i;
            }
        }
        const dst: *LiveToast = &self.toasts[target_idx];
        const n: usize = @min(msg.len, dst.buf.len);
        @memcpy(dst.buf[0..n], msg[0..n]);
        dst.len = n;
        dst.age_sec = 0.0;
        dst.duration_sec = 3.6;
        dst.accent = accent;
        dst.active = true;
    }

    pub fn tick(self: *UiState, dt: f32) void {
        const clamped_dt: f32 = clamp(dt, 0.0, 0.25);
        self.day_phase = @mod(self.day_phase + clamped_dt * 0.008 * self.settings.day_cycle_speed, 1.0);
        for (&self.toasts) |*slot| {
            if (!slot.active) {
                continue;
            }
            slot.age_sec += clamped_dt;
            if (slot.age_sec >= slot.duration_sec) {
                slot.active = false;
            }
        }
    }

    pub fn refreshAccountFingerprint(self: *UiState) void {
        const phrase: []const u8 = self.account_phrase_buf[0..self.account_phrase_len];
        var hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(phrase, &hash, .{});
        const formatted: []const u8 = bufPrint(
            &self.account_fingerprint_buf,
            "{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}-{x:0>2}{x:0>2}",
            .{ hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7] },
        ) catch "0000-0000";
        self.account_fingerprint_len = formatted.len;
    }

    pub fn initDefault() UiState {
        var s: UiState = .{};
        s.worlds[0] = WorldSummary.fromName("Emerald Valley", 0x5A17_C0B12, .survival);
        s.worlds[1] = WorldSummary.fromName("Creative Citadel", 424242, .creative);
        s.world_count = 2;

        copyIntoBuf(&s.new_world_name_buf, &s.new_world_name_len, "New Frontier");
        copyIntoBuf(&s.new_world_seed_buf, &s.new_world_seed_len, "20261221");
        copyIntoBuf(&s.server_addr_buf, &s.server_addr_len, "ws://127.0.0.1:47649");
        copyIntoBuf(&s.player_name_buf, &s.player_name_len, "Explorer");
        copyIntoBuf(&s.account_phrase_buf, &s.account_phrase_len, "zimr-pure-zig-voxel-key");
        s.refreshAccountFingerprint();
        s.pushChat(
            "#78d48c[Cubyz]## Welcome! Press #ffcf5cE## Inv, #ffcf5cT## Chat, #ffcf5cF3## Debug.",
        );
        return s;
    }
};

/// Visual swatch color + short code for each built-in item so inventory slots read cleanly before C4 3D icons.
pub const ItemVisual = struct {
    color: Color,
    code: []const u8,
};

pub fn visualForItemStack(
    stack: items.ItemStack,
    item_reg: *const items.ItemRegistry,
) ItemVisual {
    if (stack.isEmpty()) {
        return .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" };
    }
    return switch (stack.payload) {
        .empty => .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" },
        .procedural_tool => .{ .color = .{ .r = 164, .g = 178, .b = 196, .a = 255 }, .code = "TL" },
        .base_item => |id| blk: {
            const b: items.BuiltInItems = item_reg.built_ins;
            if (id == b.stone) {
                break :blk .{ .color = .{ .r = 130, .g = 136, .b = 144, .a = 255 }, .code = "ST" };
            }
            if (id == b.dirt) {
                break :blk .{ .color = .{ .r = 136, .g = 96, .b = 64, .a = 255 }, .code = "DT" };
            }
            if (id == b.sand) {
                break :blk .{ .color = .{ .r = 216, .g = 198, .b = 136, .a = 255 }, .code = "SN" };
            }
            if (id == b.oak_log) {
                break :blk .{ .color = .{ .r = 112, .g = 78, .b = 46, .a = 255 }, .code = "LG" };
            }
            if (id == b.oak_planks) {
                break :blk .{ .color = .{ .r = 186, .g = 144, .b = 90, .a = 255 }, .code = "PL" };
            }
            if (id == b.cobblestone) {
                break :blk .{ .color = .{ .r = 104, .g = 108, .b = 114, .a = 255 }, .code = "CB" };
            }
            if (id == b.glass) {
                break :blk .{ .color = .{ .r = 148, .g = 216, .b = 236, .a = 210 }, .code = "GL" };
            }
            if (id == b.oak_fence) {
                break :blk .{ .color = .{ .r = 166, .g = 122, .b = 72, .a = 255 }, .code = "FN" };
            }
            if (id == b.torch) {
                break :blk .{ .color = .{ .r = 246, .g = 186, .b = 68, .a = 255 }, .code = "TR" };
            }
            if (id == b.coal) {
                break :blk .{ .color = .{ .r = 46, .g = 48, .b = 54, .a = 255 }, .code = "CL" };
            }
            if (id == b.iron_ingot) {
                break :blk .{ .color = .{ .r = 204, .g = 210, .b = 218, .a = 255 }, .code = "Fe" };
            }
            if (id == b.gold_ingot) {
                break :blk .{ .color = .{ .r = 242, .g = 198, .b = 66, .a = 255 }, .code = "Au" };
            }
            if (id == b.stick) {
                break :blk .{ .color = .{ .r = 152, .g = 110, .b = 66, .a = 255 }, .code = "SK" };
            }
            break :blk .{ .color = .{ .r = 128, .g = 156, .b = 180, .a = 255 }, .code = "IT" };
        },
    };
}

pub fn formatItemTooltip(
    stack: items.ItemStack,
    item_reg: *const items.ItemRegistry,
    out_buf: []u8,
) []const u8 {
    if (stack.isEmpty()) {
        return "";
    }
    return switch (stack.payload) {
        .empty => "",
        .base_item => |id| blk: {
            const spec: items.BaseItemSpec = item_reg.specOf(id);
            break :blk bufPrint(out_buf, "{s} (x{d})", .{ spec.display_name, stack.count }) catch spec.display_name;
        },
        .procedural_tool => |tool| bufPrint(
            out_buf,
            "Forged Pickaxe (DMG {d:.1}, DUR {d}/{d})",
            .{ tool.damage, tool.durability, tool.max_durability },
        ) catch "Forged Tool",
    };
}

/// Swap or merge two inventory slots cleanly (supports drag-and-drop and shift-click transfer).
pub fn swapOrMergeSlots(
    inv: *items.Inventory,
    item_reg: *const items.ItemRegistry,
    from_idx: usize,
    to_idx: usize,
) void {
    const valid_bounds: bool = from_idx < inv.slots.len and to_idx < inv.slots.len and from_idx != to_idx;
    if (!valid_bounds) {
        return;
    }
    const src: *items.ItemStack = &inv.slots[from_idx];
    const dst: *items.ItemStack = &inv.slots[to_idx];
    if (src.isEmpty()) {
        return;
    }
    if (dst.canStackWith(src.*)) {
        const max_stack: u16 = item_reg.maxStackSize(dst.*);
        if (dst.count < max_stack) {
            const room: u16 = max_stack - dst.count;
            const moved: u16 = @min(room, src.count);
            dst.count += moved;
            src.count -= moved;
            if (src.count == 0) {
                src.* = items.ItemStack.empty;
            }
            return;
        }
    }
    const temp: items.ItemStack = dst.*;
    dst.* = src.*;
    src.* = temp;
}

/// Right-click split: move half of `slot_idx` into the first empty slot in `inv`.
pub fn splitSlotIntoEmpty(inv: *items.Inventory, slot_idx: usize) bool {
    if (slot_idx >= inv.slots.len) {
        return false;
    }
    if (inv.slots[slot_idx].count < 2) {
        return false;
    }
    for (inv.slots, 0..) |slot, i| {
        if (i != slot_idx and slot.isEmpty()) {
            inv.slots[i] = inv.slots[slot_idx].splitHalf();
            return true;
        }
    }
    return false;
}

/// Shift-click quick move between hotbar (`0..9`) and backpack (`9..36`).
pub fn quickTransferSlot(
    inv: *items.Inventory,
    item_reg: *const items.ItemRegistry,
    slot_idx: usize,
) bool {
    if (slot_idx >= inv.slots.len or inv.slots[slot_idx].isEmpty()) {
        return false;
    }
    const in_hotbar: bool = slot_idx < 9;
    const range_start: usize = if (in_hotbar) 9 else 0;
    const range_end: usize = if (in_hotbar) inv.slots.len else @min(@as(usize, 9), inv.slots.len);
    const src: *items.ItemStack = &inv.slots[slot_idx];

    // First try stacking into existing matching slots in the target region.
    var i: usize = range_start;
    while (i < range_end) : (i += 1) {
        if (inv.slots[i].canStackWith(src.*)) {
            const max_stack: u16 = item_reg.maxStackSize(inv.slots[i]);
            if (inv.slots[i].count < max_stack) {
                const moved: u16 = @min(max_stack - inv.slots[i].count, src.count);
                inv.slots[i].count += moved;
                src.count -= moved;
                if (src.count == 0) {
                    src.* = items.ItemStack.empty;
                    return true;
                }
            }
        }
    }
    // Otherwise move into the first empty slot in the target region.
    i = range_start;
    while (i < range_end) : (i += 1) {
        if (inv.slots[i].isEmpty()) {
            inv.slots[i] = src.*;
            src.* = items.ItemStack.empty;
            return true;
        }
    }
    return false;
}

/// Populate a fresh player inventory with starter voxel building materials + a forged pickaxe.
pub fn populateStarterInventory(
    inv: *items.Inventory,
    item_reg: *const items.ItemRegistry,
) void {
    const b: items.BuiltInItems = item_reg.built_ins;
    const pickaxe: items.ProceduralTool = item_reg.forgeTool(
        0xC0B12,
        b.iron_ingot,
        b.stick,
        b.stick,
    );

    _ = inv.insertStack(item_reg, items.ItemStack.fromTool(pickaxe));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.stone, 48));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.dirt, 32));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.oak_log, 16));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.oak_planks, 24));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.glass, 12));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.oak_fence, 8));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.torch, 16));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.coal, 10));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.iron_ingot, 6));
    _ = inv.insertStack(item_reg, items.ItemStack.fromBaseItem(b.gold_ingot, 4));
}

/// Apply `state.settings` theme preset and optional 9-slice skin onto `u.ctx.style`.
pub fn applyTheme(u: Ui, state: *const UiState, atlas: *const UiSkinAtlas) void {
    u.ctx.style.applyPreset(state.settings.ui_preset);
    u.ctx.style.skin = if (state.settings.use_9slice_skin) &atlas.skin else null;
}

/// Handle global keyboard shortcuts (`Esc`, `E`/`I`, `T`, `F3`, `F8`, `1..9`, mouse wheel hotbar).
pub fn handleShortcuts(f: *z.Frame, u: Ui, state: *UiState) void {
    const typing_text: bool = u.wantCaptureKeyboard() or state.chat_open;

    if (z.isKeyPressed(f.input, .f3)) {
        state.show_f3_debug = !state.show_f3_debug;
    }
    if (z.isKeyPressed(f.input, .f8)) {
        state.show_f8_skin_inspector = !state.show_f8_skin_inspector;
    }
    if (z.isKeyPressed(f.input, .f9)) {
        state.show_f9_physics = !state.show_f9_physics;
    }

    if (z.isKeyPressed(f.input, .escape)) {
        switch (state.screen) {
            .in_game => {
                if (state.chat_open) {
                    state.chat_open = false;
                } else {
                    state.screen = .pause;
                }
            },
            .pause, .inventory, .sign_editor => state.screen = .in_game,
            .worlds, .multiplayer => state.screen = .title,
            .settings => state.screen = state.return_screen,
            .title => {},
        }
        return;
    }

    if (typing_text) {
        return;
    }

    if (state.screen == .in_game) {
        const toggle_inv: bool = z.isKeyPressed(f.input, .e) or z.isKeyPressed(f.input, .i);
        if (toggle_inv) {
            state.screen = .inventory;
            return;
        }
        if (z.isKeyPressed(f.input, .t)) {
            state.chat_open = true;
            return;
        }
        // Hotbar 1..9 keys + mouse wheel.
        const number_keys: [9]z.KeyboardKey = .{
            .one, .two, .three, .four, .five, .six, .seven, .eight, .nine,
        };
        for (number_keys, 0..) |key, slot_idx| {
            if (z.isKeyPressed(f.input, key)) {
                state.selected_hotbar_slot = slot_idx;
            }
        }
        const wheel: f32 = z.getMouseWheelMove(f.input);
        if (wheel > 0.1) {
            state.selected_hotbar_slot = (state.selected_hotbar_slot + 8) % 9;
        } else if (wheel < -0.1) {
            state.selected_hotbar_slot = (state.selected_hotbar_slot + 1) % 9;
        }
    } else if (state.screen == .inventory) {
        if (z.isKeyPressed(f.input, .e) or z.isKeyPressed(f.input, .i)) {
            state.screen = .in_game;
        }
    }
}

fn drawTitleScreen(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    sw: f32,
    sh: f32,
) UiAction {
    var action: UiAction = .none;

    // Centered hero title card.
    const panel_w: f32 = @min(440.0, sw - 40.0);
    const panel_h: f32 = 380.0;
    const px: f32 = (sw - panel_w) * 0.5;
    const py: f32 = @max(24.0, (sh - panel_h) * 0.5 - 12.0);
    u.setNextWindowPos(.{ px, py }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("##cubyz_title", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
        },
    })) |w| {
        defer w.close();
        u.richText("#ffd264**CUBYZ** ##*Pure-Zig Voxel Sandbox*");
        u.richTextWrapped(
            "Zero C dependencies, native #7cd6ffVulkan## & #78e09aWebGPU##, powered by #ffbe66zimr##.",
            panel_w - 32.0,
        );
        u.separator();

        const btn_w: f32 = panel_w - 30.0;
        if (u.button("Play Singleplayer", .{ .size = .{ btn_w, 42 } })) {
            state.screen = .worlds;
        }
        if (u.button("Quick Launch World", .{ .size = .{ btn_w, 40 } })) {
            action = .{ .launch_world = .{ .world_index = state.selected_world_index } };
        }
        if (u.button("Multiplayer & Account", .{ .size = .{ btn_w, 40 } })) {
            state.screen = .multiplayer;
        }
        if (u.button("Settings", .{ .size = .{ btn_w, 40 } })) {
            state.return_screen = .title;
            state.screen = .settings;
        }
        if (comptime z.host.drives_own_frames) {
            if (u.button("Quit", .{ .size = .{ btn_w, 36 } })) {
                action = .quit;
            }
        }

        u.separator();
        var cap_buf: [140]u8 = undefined;
        const cap_str: []const u8 = bufPrint(
            &cap_buf,
            "#9fb2c8GPU: {d} array layers | dual-src={s} | {d:.0} fps##",
            .{
                view.caps.max_texture_array_layers,
                if (view.caps.flags.dual_source_blend) "yes" else "fallback",
                view.fps,
            },
        ) catch "GPU ready";
        u.richText(cap_str);
    }

    return action;
}

fn drawWorldsScreen(
    u: Ui,
    state: *UiState,
    sw: f32,
    sh: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_w: f32 = @min(620.0, sw - 40.0);
    const panel_h: f32 = @min(460.0, sh - 40.0);
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, (sh - panel_h) * 0.5 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Singleplayer Worlds", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();
        u.richText("#ffd264**Select a World** ##or create a new procedural seed:");
        u.separator();

        var i: usize = 0;
        while (i < state.world_count) : (i += 1) {
            const world: *const WorldSummary = &state.worlds[i];
            const is_selected: bool = i == state.selected_world_index;
            var row_buf: [128]u8 = undefined;
            const gm_str: []const u8 = if (world.gamemode == .creative) "Creative" else "Survival";
            const row_label: []const u8 = bufPrint(
                &row_buf,
                "{s} {s}  [seed={d} | {s}]##world_{d}",
                .{ if (is_selected) ">" else " ", world.nameSlice(), world.seed, gm_str, i },
            ) catch world.nameSlice();
            if (u.button(row_label, .{ .size = .{ panel_w - 34.0, 34 } })) {
                state.selected_world_index = i;
            }
        }

        u.separator();
        u.richText("#90d8ff**Create New World**##");
        _ = u.inputText("World Name", &state.new_world_name_buf, &state.new_world_name_len, .{});
        _ = u.inputText("Seed", &state.new_world_seed_buf, &state.new_world_seed_len, .{});

        const mode_label: []const u8 = if (state.new_world_gamemode == .creative)
            "Mode: Creative"
        else
            "Mode: Survival";
        if (u.button(mode_label, .{ .size = .{ 170, 32 } })) {
            state.new_world_gamemode = if (state.new_world_gamemode == .survival) .creative else .survival;
        }
        u.sameLine(.{});
        if (u.button("Create & Launch", .{ .size = .{ 180, 32 } })) {
            if (state.world_count < state.worlds.len) {
                const raw_name: []const u8 = state.new_world_name_buf[0..state.new_world_name_len];
                const final_name: []const u8 = if (raw_name.len > 0) raw_name else "Untitled World";
                const seed_str: []const u8 = state.new_world_seed_buf[0..state.new_world_seed_len];
                const seed: u64 = parseInt(u64, seed_str, 10) catch 0x5A17_C0B12;
                state.worlds[state.world_count] = WorldSummary.fromName(final_name, seed, state.new_world_gamemode);
                state.selected_world_index = state.world_count;
                state.world_count += 1;
                action = .{ .launch_world = .{ .world_index = state.selected_world_index } };
            }
        }

        u.separator();
        if (u.button("Play Selected", .{ .size = .{ 150, 36 } })) {
            if (state.selected_world_index < state.world_count) {
                action = .{ .launch_world = .{ .world_index = state.selected_world_index } };
            }
        }
        u.sameLine(.{});
        const import_origin: Vec2 = u.getCursorScreenPos();
        _ = u.button("Import .cubyzsave", .{ .size = .{ 170, 36 } });
        z.userfile.setPickerRect(import_origin[0], import_origin[1], 170.0, 36.0, ".cubyzsave");
        u.sameLine(.{});
        if (u.button("Delete", .{ .size = .{ 96, 36 } })) {
            if (state.world_count > 1 and state.selected_world_index < state.world_count) {
                var k: usize = state.selected_world_index + 1;
                while (k < state.world_count) : (k += 1) {
                    state.worlds[k - 1] = state.worlds[k];
                }
                state.world_count -= 1;
                if (state.selected_world_index >= state.world_count) {
                    state.selected_world_index = state.world_count - 1;
                }
                state.pushToast("#ff9070World removed from local list##", .{ .r = 228, .g = 92, .b = 76, .a = 255 });
            }
        }
        u.sameLine(.{});
        if (u.button("Back", .{ .size = .{ 84, 36 } })) {
            state.screen = .title;
        }
    }

    return action;
}

fn drawMultiplayerScreen(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    sw: f32,
    sh: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_w: f32 = @min(600.0, sw - 40.0);
    const panel_h: f32 = @min(440.0, sh - 40.0);
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, (sh - panel_h) * 0.5 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Multiplayer & Account", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();
        u.richText("#78e09a**Encrypted Binary WebSocket Cross-Play**## (X25519 + ChaCha20-Poly1305 + MLDSA44)");
        u.separator();

        _ = u.inputText("Server URL", &state.server_addr_buf, &state.server_addr_len, .{});
        _ = u.inputText("Player Name", &state.player_name_buf, &state.player_name_len, .{});
        if (u.inputText("Account Phrase", &state.account_phrase_buf, &state.account_phrase_len, .{})) {
            state.refreshAccountFingerprint();
        }

        var fp_buf: [96]u8 = undefined;
        const fp_line: []const u8 = bufPrint(
            &fp_buf,
            "#9fb2c8Key Fingerprint (Ed25519/ECDSA/MLDSA44): #ffd264{s}##",
            .{state.account_fingerprint_buf[0..state.account_fingerprint_len]},
        ) catch "Key ready";
        u.richText(fp_line);

        var conn_buf: [144]u8 = undefined;
        const conn_line: []const u8 = bufPrint(
            &conn_buf,
            "#9fb2c8Remote Server Status: #7cd6ff{s}##",
            .{view.remote_status},
        ) catch "Offline";
        u.richText(conn_line);

        u.separator();
        if (view.remote_connected or view.remote_connecting) {
            if (u.button("Disconnect Server", .{ .size = .{ 200, 38 } })) {
                action = .disconnect_remote_server;
            }
        } else {
            if (u.button("Connect via WebSocket", .{ .size = .{ 210, 38 } })) {
                action = .connect_remote_server;
            }
        }
        u.sameLine(.{});
        if (u.button("Test Local Handshake", .{ .size = .{ 200, 38 } })) {
            action = .run_local_net_handshake;
        }
        u.sameLine(.{});
        if (u.button("Back", .{ .size = .{ 96, 38 } })) {
            state.screen = .title;
        }

        if (view.last_net_handshake_ok) {
            var status_buf: [128]u8 = undefined;
            const status_line: []const u8 = bufPrint(
                &status_buf,
                "#78e09aHandshake verified:## sealed {d} bytes with zero C crypto libraries.",
                .{view.last_net_encrypted_bytes},
            ) catch "Handshake verified";
            u.richText(status_line);
        }
    }
    return action;
}

fn drawSettingsScreen(u: Ui, state: *UiState, sw: f32, sh: f32) void {
    const panel_w: f32 = @min(560.0, sw - 40.0);
    const panel_h: f32 = @min(440.0, sh - 40.0);
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, (sh - panel_h) * 0.5 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Settings", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();

        if (u.button("Graphics", .{ .size = .{ 130, 32 } })) {
            state.settings_tab = 0;
        }
        u.sameLine(.{});
        if (u.button("Audio", .{ .size = .{ 130, 32 } })) {
            state.settings_tab = 1;
        }
        u.sameLine(.{});
        if (u.button("Controls", .{ .size = .{ 130, 32 } })) {
            state.settings_tab = 2;
        }
        u.separator();

        if (state.settings_tab == 0) {
            _ = u.slider("Render Distance", &state.settings.render_distance, .{
                .min = 4,
                .max = 16,
                .fmt = "{d:.0} chunks",
            });
            _ = u.slider("Field of View", &state.settings.fov_degrees, .{
                .min = 55,
                .max = 110,
                .fmt = "{d:.0} deg",
            });
            _ = u.slider("Resolution Scale", &state.settings.resolution_scale, .{
                .min = 0.5,
                .max = 1.5,
                .fmt = "{d:.2}x",
            });
            _ = u.slider("Day Cycle Speed", &state.settings.day_cycle_speed, .{
                .min = 0.0,
                .max = 5.0,
                .fmt = "{d:.1}x",
            });
            _ = u.checkbox("Use 9-Slice Pixel Skin", &state.settings.use_9slice_skin);
            _ = u.checkbox("HDR Bloom (rgba16_float)", &state.settings.bloom_enabled);

            const preset_label: []const u8 = if (state.settings.ui_preset == .game_voxel)
                "Theme: Game Voxel"
            else
                "Theme: Game Dark";
            if (u.button(preset_label, .{ .size = .{ 200, 32 } })) {
                state.settings.ui_preset = if (state.settings.ui_preset == .game_voxel) .game_dark else .game_voxel;
            }
            u.sameLine(.{});
            const ch_label: []const u8 = switch (state.settings.crosshair_style) {
                .plus => "Crosshair: Plus",
                .dot => "Crosshair: Dot",
                .brackets => "Crosshair: Brackets",
                .circle_dot => "Crosshair: Circle",
            };
            if (u.button(ch_label, .{ .size = .{ 190, 32 } })) {
                state.settings.crosshair_style = switch (state.settings.crosshair_style) {
                    .plus => .dot,
                    .dot => .brackets,
                    .brackets => .circle_dot,
                    .circle_dot => .plus,
                };
            }
        } else if (state.settings_tab == 1) {
            _ = u.slider("Master Volume", &state.settings.master_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            _ = u.slider("Music Volume", &state.settings.music_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            _ = u.slider("SFX Volume", &state.settings.sfx_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            u.richTextWrapped(
                "#9fb2c8Audio runs via pure-Zig Ogg Vorbis + zimr ALSA (Linux), " ++
                    "WASAPI (Windows), and AudioWorklet (Web).",
                panel_w - 36.0,
            );
        } else {
            _ = u.slider("Mouse Sensitivity", &state.settings.mouse_sensitivity, .{
                .min = 0.2,
                .max = 3.0,
                .fmt = "{d:.2}x",
            });
            _ = u.checkbox("Invert Y Axis", &state.settings.invert_y);
            u.separator();
            u.richText("#ffd264**Keybinds**##");
            u.richText("  #90d8ffE / I##   Inventory & Crafting Workbench");
            u.richText("  #90d8ff1 - 9##   Select Hotbar Slot (or Mouse Wheel)");
            u.richText("  #90d8ffT##       Open Chat & Slash Commands");
            u.richText("  #90d8ffF3##      Toggle Telemetry Overlay");
            u.richText("  #90d8ffF8##      Toggle UI Skin Inspector");
            u.richText("  #90d8ffEsc##     Pause / Back");
        }

        u.separator();
        if (u.button("Done", .{ .size = .{ 140, 36 } })) {
            state.screen = state.return_screen;
        }
    }
}

const BakedIconUv = struct {
    tex_id: u32 = 0,
    uv0: Vec2 = .{ 0.0, 0.0 },
    uv1: Vec2 = .{ 1.0, 1.0 },
};

fn bakedIconForStack(
    view: LiveWorldView,
    stack: items.ItemStack,
) BakedIconUv {
    if (view.block_icon_tex_id == 0) {
        return .{};
    }
    const blocks: *const voxel.BlockRegistry = view.blocks orelse return .{};
    const item_reg: *const items.ItemRegistry = view.items_reg orelse return .{};
    const slot: meshing.ItemIconSlot = meshing.iconSlotForStack(blocks, item_reg, stack) orelse return .{};
    const idx: u32 = @backingInt(slot);
    const col: f32 = _f32(idx % meshing.ItemIconSlot.atlas_cols);
    const row: f32 = _f32(idx / meshing.ItemIconSlot.atlas_cols);
    const inv_cols: f32 = 1.0 / _f32(meshing.ItemIconSlot.atlas_cols);
    const inv_rows: f32 = 1.0 / _f32(meshing.ItemIconSlot.atlas_rows);
    return .{
        .tex_id = view.block_icon_tex_id,
        .uv0 = .{ col * inv_cols, row * inv_rows },
        .uv1 = .{ (col + 1.0) * inv_cols, (row + 1.0) * inv_rows },
    };
}

fn activePlayerInventory(view: LiveWorldView) ?*items.Inventory {
    const world: *world_sim.ServerWorld = view.world orelse return null;
    if (world.players.items.len == 0) {
        return null;
    }
    return world.inventories.get(world.players.items[0].inventory_id);
}

fn submitChatLine(state: *UiState, view: LiveWorldView) void {
    const raw: []const u8 = state.chat_input_buf[0..state.chat_input_len];
    if (raw.len == 0) {
        state.chat_open = false;
        return;
    }
    if (startsWith(u8, raw, "/")) {
        if (view.world) |world| {
            var reply_buf: [160]u8 = undefined;
            const reply: []const u8 = world.executeCommand(0, raw, &reply_buf);
            var out_buf: [192]u8 = undefined;
            const formatted: []const u8 = bufPrint(&out_buf, "#7cd6ff[Server]## {s}", .{reply}) catch reply;
            state.pushChat(formatted);
            state.pushToast(reply, .{ .r = 104, .g = 186, .b = 248, .a = 255 });
        } else {
            state.pushChat("#ff8474[Server]## No active world.");
        }
    } else {
        var line_buf: [192]u8 = undefined;
        const player_name: []const u8 = state.player_name_buf[0..state.player_name_len];
        const formatted: []const u8 = bufPrint(&line_buf, "#ffd264<{s}>## {s}", .{ player_name, raw }) catch raw;
        state.pushChat(formatted);
    }
    state.chat_input_len = 0;
    state.chat_open = false;
}

fn drawInGameHud(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    sw: f32,
    sh: f32,
) void {
    _ = sw;
    _ = sh;

    // 1. Center reticle (only when no modal menu is covering gameplay).
    if (state.screen == .in_game and !state.chat_open) {
        u.drawCrosshair(state.settings.crosshair_style, 16.0, 2.0, .{ .r = 248, .g = 248, .b = 242, .a = 235 });
    }

    // 2. Top-left click-through status ribbon (never steals mouse capture).
    if (u.beginHudLayer("##hud_banner", .{
        .anchor = .top_left,
        .offset = .{ 16, 14 },
        .size = .{ 440, 88 },
        .show_background = true,
    })) |h| {
        defer h.close();
        const world_name: []const u8 = if (state.active_world_index) |idx|
            (if (idx < state.world_count) state.worlds[idx].nameSlice() else "World")
        else
            "Sandbox";
        var title_buf: [128]u8 = undefined;
        const mode_tag: []const u8 = if (view.player_flying)
            "#7cd6ffFLY##"
        else if (view.player_in_water)
            "#64b8ffSWIM##"
        else if (view.player_grounded)
            "#78e09aWALK##"
        else
            "#ffd264AIR##";
        const title_line: []const u8 = bufPrint(&title_buf, "#ffd264**{s}**## [{s}] [F] Fly [E] Inv [F3] Info", .{
            world_name,
            mode_tag,
        }) catch world_name;
        u.richText(title_line);

        if (view.world) |world| {
            var pos_buf: [144]u8 = undefined;
            const col: terrain.ColumnSample = world.terrain_generator.sampleColumn(
                @floor(view.player_world_pos[0]),
                @floor(view.player_world_pos[1]),
            );
            const pos_line: []const u8 = bufPrint(
                &pos_buf,
                "#9fb2c8XYZ ({d:.1}, {d:.1}, {d:.1}) | Biome: #78e09a{s}##",
                .{
                    view.player_world_pos[0],
                    view.player_world_pos[1],
                    view.player_world_pos[2],
                    @tagName(col.biome.kind),
                },
            ) catch "Ready";
            u.richText(pos_line);
        }
        if (state.screen == .in_game and !view.pointer_locked and !state.chat_open) {
            u.richText("#b8cbe0Click viewport to lock mouse | WASD + Space + LMB/RMB##");
        }
    }

    // 3. Bottom-center Vitals (Health, Energy, Oxygen) + 9-Slot Hotbar!
    const slot_size: f32 = 50.0;
    const hotbar_w: f32 = slot_size * 9.0 + 8.0 * 8.0 + 28.0;
    const hotbar_h: f32 = 124.0;
    const hotbar_interactive: bool = state.screen == .in_game;
    const cw: f32 = _f32(@max(u.ctx.canvas_w, 1));
    const ch: f32 = _f32(@max(u.ctx.canvas_h, 1));
    const hb_pos: Vec2 = z.ui_real.hudAnchorOrigin(cw, ch, .{ hotbar_w, hotbar_h }, .bottom_center, .{ 0, 14 });
    u.setNextWindowPos(hb_pos, .{ .once = false });
    u.setNextWindowSize(.{ hotbar_w, hotbar_h }, .{ .once = false });

    if (u.window("##hud_hotbar", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
            .no_inputs = !hotbar_interactive,
        },
    })) |w| {
        defer w.close();

        // Three smooth stat bars across the top of the hotbar frame.
        const bar_w: f32 = (hotbar_w - 48.0) / 3.0;
        var hp_buf: [32]u8 = undefined;
        const hp_lbl: []const u8 = bufPrint(&hp_buf, "HP {d:.0}/{d:.0}", .{
            state.player_health,
            state.player_max_health,
        }) catch "HP";
        u.statBar("hud_hp", state.player_health, state.player_max_health, .{
            .size = .{ bar_w, 18 },
            .fill_color = .{ .r = 212, .g = 58, .b = 64, .a = 255 },
            .segments = 10,
            .label = hp_lbl,
        });
        u.sameLine(.{});
        var en_buf: [32]u8 = undefined;
        const en_lbl: []const u8 = bufPrint(&en_buf, "EN {d:.0}", .{state.player_energy}) catch "EN";
        u.statBar("hud_en", state.player_energy, state.player_max_energy, .{
            .size = .{ bar_w, 18 },
            .fill_color = .{ .r = 224, .g = 166, .b = 54, .a = 255 },
            .segments = 5,
            .label = en_lbl,
        });
        u.sameLine(.{});
        var o2_buf: [32]u8 = undefined;
        const o2_lbl: []const u8 = bufPrint(&o2_buf, "O2 {d:.0}%", .{state.player_oxygen}) catch "O2";
        u.statBar("hud_o2", state.player_oxygen, state.player_max_oxygen, .{
            .size = .{ bar_w, 18 },
            .fill_color = .{ .r = 68, .g = 178, .b = 228, .a = 255 },
            .segments = 5,
            .label = o2_lbl,
        });

        // 9 hotbar slots bound directly to the active player's real `items.Inventory`.
        const maybe_inv: ?*items.Inventory = activePlayerInventory(view);
        const maybe_reg: ?*const items.ItemRegistry = view.items_reg;
        var slot_idx: usize = 0;
        while (slot_idx < 9) : (slot_idx += 1) {
            if (slot_idx > 0) {
                u.sameLine(.{});
            }
            var id_buf: [24]u8 = undefined;
            const slot_id: []const u8 = bufPrint(&id_buf, "hb_{d}", .{slot_idx}) catch "hb";
            var tip_buf: [96]u8 = undefined;
            var vis: ItemVisual = .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" };
            var icon: BakedIconUv = .{};
            var count: u32 = 0;
            var durability: f32 = -1.0;
            var tooltip: []const u8 = "";

            if (maybe_inv) |inv| {
                if (maybe_reg) |reg| {
                    if (slot_idx < inv.slots.len) {
                        const stack: items.ItemStack = inv.slots[slot_idx];
                        vis = visualForItemStack(stack, reg);
                        icon = bakedIconForStack(view, stack);
                        count = stack.count;
                        tooltip = formatItemTooltip(stack, reg, &tip_buf);
                        if (stack.payload == .procedural_tool) {
                            const tool: items.ProceduralTool = stack.payload.procedural_tool;
                            durability = _f32(tool.durability) / _f32(@max(tool.max_durability, 1));
                        }
                    }
                }
            }

            const ev: ItemSlotEvent = u.itemSlot(slot_id, .{
                .size = slot_size,
                .tex_id = icon.tex_id,
                .uv0 = icon.uv0,
                .uv1 = icon.uv1,
                .fallback_color = vis.color,
                .fallback_label = if (icon.tex_id != 0) "" else vis.code,
                .count = count,
                .durability = durability,
                .selected = slot_idx == state.selected_hotbar_slot,
                .tooltip = tooltip,
            });
            if (ev.left_clicked) {
                state.selected_hotbar_slot = slot_idx;
            }
        }
    }

    // 4. Bottom-left chat log & interactive slash command bar.
    const chat_w: f32 = 410.0;
    const chat_h: f32 = if (state.chat_open) 210.0 else 155.0;
    const chat_pos: Vec2 = z.ui_real.hudAnchorOrigin(cw, ch, .{ chat_w, chat_h }, .bottom_left, .{ 16, 150 });
    u.setNextWindowPos(chat_pos, .{ .once = false });
    u.setNextWindowSize(.{ chat_w, chat_h }, .{ .once = false });
    if (u.window("##hud_chat", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
            .no_inputs = !state.chat_open,
        },
    })) |w| {
        defer w.close();
        const visible_start: usize = if (state.chat_count > 6) state.chat_count - 6 else 0;
        var ci: usize = visible_start;
        while (ci < state.chat_count) : (ci += 1) {
            u.richTextWrapped(state.chat_lines[ci].slice(), chat_w - 28.0);
        }
        if (state.chat_open) {
            u.separator();
            _ = u.inputText("##chat_in", &state.chat_input_buf, &state.chat_input_len, .{
                .width = chat_w - 96.0,
                .hint = "/seed, /stats, /time, /tp ...",
            });
            u.sameLine(.{});
            if (u.button("Send", .{ .size = .{ 64, 28 } })) {
                submitChatLine(state, view);
            }
        }
    }

    // 5. Top-right quick sandbox actions when in-game (inventory, sign, physics inspector, vitals).
    if (state.screen == .in_game) {
        const qa_w: f32 = 212.0;
        const qa_h: f32 = 184.0;
        const qa_pos: Vec2 = z.ui_real.hudAnchorOrigin(cw, ch, .{ qa_w, qa_h }, .top_right, .{ 16, 14 });
        u.setNextWindowPos(qa_pos, .{ .once = false });
        u.setNextWindowSize(.{ qa_w, qa_h }, .{ .once = false });
        if (u.window("##hud_actions", .{
            .flags = .{
                .no_title_bar = true,
                .no_resize = true,
                .no_move = true,
                .no_scrollbar = true,
                .no_saved_settings = true,
            },
        })) |w| {
            defer w.close();
            if (u.button("Inventory [E]", .{ .size = .{ qa_w - 28.0, 28 } })) {
                state.screen = .inventory;
            }
            if (u.button("Physics [F9]", .{ .size = .{ qa_w - 28.0, 28 } })) {
                state.show_f9_physics = !state.show_f9_physics;
            }
            if (u.button("Edit Sign", .{ .size = .{ qa_w - 28.0, 28 } })) {
                state.screen = .sign_editor;
            }
            if (u.button("Test Hit (-15 HP)", .{ .size = .{ qa_w - 28.0, 28 } })) {
                state.player_health = @max(5.0, state.player_health - 15.0);
                state.pushToast("#ff8474Took 15 damage! Watch the golden damage trail.##", .{
                    .r = 228,
                    .g = 76,
                    .b = 72,
                    .a = 255,
                });
            }
            if (u.button("Heal (+25 HP)", .{ .size = .{ qa_w - 28.0, 28 } })) {
                state.player_health = @min(state.player_max_health, state.player_health + 25.0);
            }
        }
    }
}

fn drawPauseModal(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    sw: f32,
    sh: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_w: f32 = 360.0;
    const panel_h: f32 = 324.0;
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, (sh - panel_h) * 0.5 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Paused", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();
        const bw: f32 = panel_w - 28.0;
        if (u.button("Resume Game", .{ .size = .{ bw, 38 } })) {
            state.screen = .in_game;
        }
        if (u.button("Save World (OPFS / .region)", .{ .size = .{ bw, 36 } })) {
            action = .save_world;
        }
        const save_origin: Vec2 = u.getCursorScreenPos();
        if (u.button("Export .cubyzsave Archive", .{ .size = .{ bw, 36 } })) {
            action = .export_world;
        }
        if (view.archive_bytes_ready > 0) {
            z.userfile.setSaveRect(save_origin[0], save_origin[1], bw, 36.0);
        }
        if (u.button("Settings", .{ .size = .{ bw, 36 } })) {
            state.return_screen = .pause;
            state.screen = .settings;
        }
        if (u.button("Return to Title Screen", .{ .size = .{ bw, 36 } })) {
            action = .return_to_title;
        }
    }
    return action;
}

fn drawInteractiveInventorySlot(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    inv: *items.Inventory,
    item_reg: *const items.ItemRegistry,
    slot_idx: usize,
    slot_px: f32,
    selected: bool,
) void {
    if (slot_idx >= inv.slots.len) {
        return;
    }
    const stack: items.ItemStack = inv.slots[slot_idx];
    const vis: ItemVisual = visualForItemStack(stack, item_reg);
    const icon: BakedIconUv = bakedIconForStack(view, stack);
    var id_buf: [24]u8 = undefined;
    const slot_id: []const u8 = bufPrint(&id_buf, "inv_{d}", .{slot_idx}) catch "inv";
    var tip_buf: [96]u8 = undefined;
    const tooltip: []const u8 = formatItemTooltip(stack, item_reg, &tip_buf);
    var durability: f32 = -1.0;
    if (stack.payload == .procedural_tool) {
        const tool: items.ProceduralTool = stack.payload.procedural_tool;
        durability = _f32(tool.durability) / _f32(@max(tool.max_durability, 1));
    }

    const ev: ItemSlotEvent = u.itemSlot(slot_id, .{
        .size = slot_px,
        .tex_id = icon.tex_id,
        .uv0 = icon.uv0,
        .uv1 = icon.uv1,
        .fallback_color = vis.color,
        .fallback_label = if (icon.tex_id != 0) "" else vis.code,
        .count = stack.count,
        .durability = durability,
        .selected = selected,
        .tooltip = tooltip,
        .drag_source_id = if (!stack.isEmpty()) @intCast(slot_idx) else null,
        .accept_drops = true,
    });

    if (ev.dropped_from_id) |src_id| {
        swapOrMergeSlots(inv, item_reg, @intCast(src_id), slot_idx);
    } else if (ev.shift_clicked) {
        _ = quickTransferSlot(inv, item_reg, slot_idx);
    } else if (ev.right_clicked) {
        _ = splitSlotIntoEmpty(inv, slot_idx);
    } else if (ev.left_clicked and slot_idx < 9) {
        state.selected_hotbar_slot = slot_idx;
    }
}

fn drawInventoryModal(
    u: Ui,
    state: *UiState,
    view: LiveWorldView,
    sw: f32,
    sh: f32,
) void {
    const maybe_inv: ?*items.Inventory = activePlayerInventory(view);
    const maybe_reg: ?*const items.ItemRegistry = view.items_reg;
    const maybe_recipes: ?*const items.RecipeBook = view.recipes;
    if (maybe_inv == null or maybe_reg == null) {
        return;
    }
    const inv: *items.Inventory = maybe_inv.?;
    const item_reg: *const items.ItemRegistry = maybe_reg.?;

    const panel_w: f32 = @min(760.0, sw - 40.0);
    const panel_h: f32 = @min(460.0, sh - 60.0);
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, @max(24.0, (sh - panel_h) * 0.5 - 24.0) }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Inventory & Crafting Workbench", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();

        if (u.button("Backpack & Hotbar", .{ .size = .{ 180, 30 } })) {
            state.inventory_tab = 0;
        }
        u.sameLine(.{});
        if (u.button("Crafting Recipes", .{ .size = .{ 180, 30 } })) {
            state.inventory_tab = 1;
        }
        u.sameLine(.{});
        if (u.button("Close [E]", .{ .size = .{ 110, 30 } })) {
            state.screen = .in_game;
        }
        u.separator();

        if (state.inventory_tab == 0) {
            u.richText("#9fb2c8Drag & drop slots to swap | Right-click to split | Shift+click to quick-move##");

            // Render 3 backpack rows (slots 9..35) then separator then hotbar row (slots 0..8).
            const slot_px: f32 = 52.0;
            var row: usize = 0;
            while (row < 3) : (row += 1) {
                var col: usize = 0;
                while (col < 9) : (col += 1) {
                    if (col > 0) {
                        u.sameLine(.{});
                    }
                    const slot_idx: usize = 9 + row * 9 + col;
                    drawInteractiveInventorySlot(u, state, view, inv, item_reg, slot_idx, slot_px, false);
                }
            }
            u.separator();
            var hcol: usize = 0;
            while (hcol < 9) : (hcol += 1) {
                if (hcol > 0) {
                    u.sameLine(.{});
                }
                drawInteractiveInventorySlot(
                    u,
                    state,
                    view,
                    inv,
                    item_reg,
                    hcol,
                    slot_px,
                    hcol == state.selected_hotbar_slot,
                );
            }
        } else if (maybe_recipes) |book| {
            u.richText("#ffd264**Available Recipes**## (click to craft directly into your backpack):");
            for (book.recipes.items, 0..) |recipe, r_idx| {
                const craftable: bool = book.canCraft(r_idx, inv);
                const out_name: []const u8 = switch (recipe.output.payload) {
                    .base_item => |id| item_reg.specOf(id).display_name,
                    else => "Item",
                };
                var btn_buf: [140]u8 = undefined;
                const btn_label: []const u8 = bufPrint(
                    &btn_buf,
                    "Craft {s} x{d}  [{s}]##recipe_{d}",
                    .{ out_name, recipe.output.count, if (craftable) "READY" else "NEED ITEMS", r_idx },
                ) catch out_name;

                u.beginDisabled(!craftable);
                if (u.button(btn_label, .{ .size = .{ panel_w - 36.0, 34 } })) {
                    if (book.craftOnce(r_idx, item_reg, inv)) {
                        var msg_buf: [96]u8 = undefined;
                        const msg: []const u8 = bufPrint(
                            &msg_buf,
                            "#78e09aCrafted## {s} x{d}!",
                            .{ out_name, recipe.output.count },
                        ) catch "Crafted!";
                        state.pushToast(msg, .{ .r = 96, .g = 212, .b = 124, .a = 255 });
                    }
                }
                u.endDisabled();
            }
        }
    }
}

fn drawSignEditorModal(u: Ui, state: *UiState, sw: f32, sh: f32) void {
    const panel_w: f32 = 380.0;
    const panel_h: f32 = 240.0;
    u.setNextWindowPos(.{ (sw - panel_w) * 0.5, (sh - panel_h) * 0.5 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });

    if (u.window("Edit Sign Text", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();
        var row: usize = 0;
        while (row < 4) : (row += 1) {
            var lbl_buf: [16]u8 = undefined;
            const lbl: []const u8 = bufPrint(&lbl_buf, "Line {d}", .{row + 1}) catch "Line";
            _ = u.inputText(lbl, &state.sign_lines[row], &state.sign_lens[row], .{});
        }
        if (u.button("Save Sign", .{ .size = .{ 140, 32 } })) {
            state.pushToast("#ffd264Sign text updated.##", .{ .r = 236, .g = 190, .b = 76, .a = 255 });
            state.screen = .in_game;
        }
        u.sameLine(.{});
        if (u.button("Cancel", .{ .size = .{ 110, 32 } })) {
            state.screen = .in_game;
        }
    }
}

fn drawF3DebugHud(u: Ui, state: *const UiState, view: LiveWorldView) void {
    if (u.beginHudLayer("##f3_debug", .{
        .anchor = .top_left,
        .offset = .{ 16, 112 },
        .size = .{ 560, 236 },
        .show_background = true,
    })) |h| {
        defer h.close();
        u.richText("#7cd6ff**F3 Telemetry**## (pure-Zig zimr + zimrphysics)");
        var l1: [128]u8 = undefined;
        u.richText(bufPrint(&l1, "FPS: #78e09a{d:.1}## ({d:.2} ms) | RD: {d:.0} | FOV: {d:.0}", .{
            view.fps,
            view.frame_ms,
            state.settings.render_distance,
            state.settings.fov_degrees,
        }) catch "FPS");
        var l2: [144]u8 = undefined;
        u.richText(bufPrint(&l2, "GPU: water={s} bloom={s} indirect={s}", .{
            if (view.using_dual_source) "dual-src" else "alpha",
            if (view.bloom_active) "rgba16f" else "off",
            if (view.using_gpu_indirect) "gpu-compute" else "cpu-twin",
        }) catch "GPU");
        var l3: [144]u8 = undefined;
        u.richText(bufPrint(&l3, "3D: visible={d}/{d} | opq={d} trans={d} | boxes={d}", .{
            view.visible_chunks,
            view.resident_gpu_chunks,
            view.drawn_faces,
            view.transparent_faces,
            view.entity_boxes_drawn,
        }) catch "3D");
        var l3b: [128]u8 = undefined;
        u.richText(bufPrint(&l3b, "Arenas: opaque={d}/{d} | trans={d}", .{
            view.arena_used_faces,
            view.arena_capacity_faces,
            view.transparent_arena_used_faces,
        }) catch "Arenas");
        var l3c: [160]u8 = undefined;
        u.richText(bufPrint(&l3c, "C5: jobs={s}(act={d},done={d}) | save={s} | sfx={s} | net={s}", .{
            if (view.workers_parallel) "parallel" else "inline",
            view.worker_jobs_active,
            view.worker_jobs_completed,
            view.storage_backend,
            if (view.audio_active) "on" else "off",
            view.remote_status,
        }) catch "C5");
        var l4: [128]u8 = undefined;
        u.richText(bufPrint(&l4, "Origin: ({d}, {d}, {d}) | gnd={s} fly={s} eye_h2o={s}", .{
            view.floating_origin[0],
            view.floating_origin[1],
            view.floating_origin[2],
            if (view.player_grounded) "yes" else "no",
            if (view.player_flying) "yes" else "no",
            if (view.eye_in_water) "yes" else "no",
        }) catch "Physics");
        if (view.target_block) |tb| {
            var l5: [96]u8 = undefined;
            const target_line: []const u8 = bufPrint(
                &l5,
                "Target block: #ffd264({d}, {d}, {d})##",
                .{ tb[0], tb[1], tb[2] },
            ) catch "Target";
            u.richText(target_line);
        }
        if (view.world) |world| {
            var l6: [128]u8 = undefined;
            u.richText(bufPrint(&l6, "World seed={d} tick={d} chunks={d} saved_reg={d}", .{
                world.world_seed,
                world.tick_count,
                world.loaded_chunks.count(),
                view.regions_saved_total,
            }) catch "World");
        }
    }
}

fn drawF8SkinInspector(u: Ui, state: *UiState) void {
    u.setNextWindowPos(.{ 392, 14 }, .{ .once = true });
    u.setNextWindowSize(.{ 250, 140 }, .{ .once = true });
    if (u.window("F8 UI Skin Inspector", .{
        .flags = .{ .no_saved_settings = true },
    })) |w| {
        defer w.close();
        _ = u.checkbox("9-Slice Pixel Skin", &state.settings.use_9slice_skin);
        if (u.button("Switch Preset", .{ .size = .{ 180, 30 } })) {
            state.settings.ui_preset = if (state.settings.ui_preset == .game_voxel) .game_dark else .game_voxel;
        }
        u.richText("#ffd264Bold:**YES** ##*Italic*");
    }
}

fn drawF9PhysicsInspector(
    u: Ui,
    view: LiveWorldView,
    sw: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_w: f32 = 348.0;
    const panel_h: f32 = 326.0;
    const x: f32 = @max(16.0, sw - panel_w - 16.0);
    u.setNextWindowPos(.{ x, 208.0 }, .{ .once = false });
    u.setNextWindowSize(.{ panel_w, panel_h }, .{ .once = false });
    if (u.window("F9 zimrphysics Inspector", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |w| {
        defer w.close();
        const t: physics.PhysicsDebugTelemetry = view.phys_telemetry;

        var b1: [128]u8 = undefined;
        u.richText(bufPrint(&b1, "Bodies: #78e09a{d}## dyn ({d} awake / {d} sleep) | {d} total", .{
            t.dynamic_bodies,
            t.awake_bodies,
            t.sleeping_bodies,
            t.total_bodies,
        }) catch "Bodies");

        var b2: [128]u8 = undefined;
        u.richText(bufPrint(&b2, "Contacts: #ffd264{d}## | Islands: {d} | Joints: {d} | Rails: {d}", .{
            t.active_contacts,
            t.island_count,
            t.joint_constraints,
            t.path_constraints,
        }) catch "Contacts");

        var b3: [128]u8 = undefined;
        u.richText(bufPrint(&b3, "Compounds: +{d} / -{d} removed | Rebases: {d}", .{
            t.compound_shapes_created,
            t.compound_shapes_removed,
            t.rebase_count,
        }) catch "Compounds");

        var b4: [128]u8 = undefined;
        u.richText(bufPrint(&b4, "Player: {d:.1} m/s | mu={d:.2} e={d:.2} | {s}", .{
            t.player_speed_mps,
            t.player_ground_friction,
            t.player_ground_restitution,
            if (view.player_grounded) "GROUND" else if (view.player_in_water) "WATER" else "AIR",
        }) catch "Player");

        if (view.targeted_entity_kind) |ek| {
            var b5: [96]u8 = undefined;
            u.richText(bufPrint(&b5, "BroadPhase Ray Hit: #7cd6ff{s}## (LMB kicks)", .{@tagName(ek)}) catch "Hit");
        }

        var ov_buf: [64]u8 = undefined;
        const ov: []const u8 = bufPrint(&ov_buf, "step {d:.2} ms (avg {d:.2} ms)", .{
            t.last_step_ms,
            t.avg_step_ms,
        }) catch "step";
        u.plotLines("", &t.step_history_ms, .{
            .overlay = ov,
            .min = 0.0,
            .max = 2.5,
            .width = panel_w - 28.0,
            .height = 64.0,
        });

        u.separator();
        u.richText("#ffd264**Rigid-Body Sandbox**## (hotkeys G / B / X):");
        if (u.button("Throw Crate [G]", .{ .size = .{ 154, 30 } })) {
            action = .throw_crate;
        }
        u.sameLine(.{});
        if (u.button("Drop Arch [B]", .{ .size = .{ 154, 30 } })) {
            action = .drop_compound;
        }
        if (u.button("Radial Explosion Impulse [X]", .{ .size = .{ panel_w - 28.0, 30 } })) {
            action = .trigger_explosion;
        }
    }
    return action;
}

fn drawLiveToasts(u: Ui, state: *const UiState) void {
    var active_entries: [6]ToastEntry = undefined;
    var count: usize = 0;
    for (&state.toasts) |*slot| {
        if (!slot.active) {
            continue;
        }
        active_entries[count] = .{
            .text = slot.buf[0..slot.len],
            .age_sec = slot.age_sec,
            .duration_sec = slot.duration_sec,
            .accent = slot.accent,
        };
        count += 1;
    }
    if (count > 0) {
        u.toastStack(active_entries[0..count], .bottom_right, .{ 18, 18 });
    }
}

/// Master per-frame UI driver. Applies theme, processes hotkeys, renders active screen/HUD, and
/// returns any high-level lifecycle action requested by the player.
pub fn renderUiFrame(
    f: *z.Frame,
    u: Ui,
    state: *UiState,
    atlas: *const UiSkinAtlas,
    view: LiveWorldView,
) UiAction {
    applyTheme(u, state, atlas);
    handleShortcuts(f, u, state);

    const sw: f32 = @max(f.window.widthf(), 320.0);
    const sh: f32 = @max(f.window.heightf(), 240.0);
    var action: UiAction = .none;

    if (state.screen != .worlds) {
        z.userfile.hidePicker();
    }
    if (state.screen != .pause or view.archive_bytes_ready == 0) {
        z.userfile.hideSave();
    }

    switch (state.screen) {
        .title => action = drawTitleScreen(u, state, view, sw, sh),
        .worlds => action = drawWorldsScreen(u, state, sw, sh),
        .multiplayer => action = drawMultiplayerScreen(u, state, view, sw, sh),
        .settings => drawSettingsScreen(u, state, sw, sh),
        .in_game => drawInGameHud(u, state, view, sw, sh),
        .pause => {
            drawInGameHud(u, state, view, sw, sh);
            action = drawPauseModal(u, state, view, sw, sh);
        },
        .inventory => {
            drawInGameHud(u, state, view, sw, sh);
            drawInventoryModal(u, state, view, sw, sh);
        },
        .sign_editor => {
            drawInGameHud(u, state, view, sw, sh);
            drawSignEditorModal(u, state, sw, sh);
        },
    }

    if (state.show_f3_debug and state.screen == .in_game) {
        drawF3DebugHud(u, state, view);
    }
    if (state.show_f8_skin_inspector) {
        drawF8SkinInspector(u, state);
    }
    if (state.show_f9_physics and state.screen == .in_game) {
        const phys_action: UiAction = drawF9PhysicsInspector(u, view, sw);
        if (action == .none) {
            action = phys_action;
        }
    }
    drawLiveToasts(u, state);

    return action;
}
