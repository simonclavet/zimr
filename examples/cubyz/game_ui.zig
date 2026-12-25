//! Cubyz Game UI, HUD, Inventory, Crafting, Chat & Debug Overlays (examples/cubyz/game_ui.zig)
//!
//! Every screen and overlay the player clicks through lives right here: title screen, world list,
//! multiplayer setup, settings, in-game HUD (crosshair, vitals, 9-slot hotbar, chat), inventory
//! and crafting workbench, sign editor, and the F3/F8/F9 developer inspectors.
//!
//! Notice how `game_ui.zig` never mutates world lifecycle or spawns network sockets directly --
//! instead, `renderUiFrame` returns a small `UiAction` enum back to `ClientApp.updateFrame` in
//! `cubyz.zig`. That keeps UI drawing completely decoupled from GPU setup, worker threads, and
//! networking (and avoids import cycles).
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).
//! Architectural invariant: ZERO mutable module globals. All UI state lives in `UiState` and
//! `UiSkinAtlas`, owned explicitly by `ClientApp` in `cubyz.zig`.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");
const world_sim = @import("world_sim.zig");
const meshing = @import("meshing.zig");
const net_protocol = @import("net_protocol.zig");
const physics = @import("physics.zig");
const backcountry = @import("backcountry.zig");
const chat_log = @import("chat_log.zig");
const frame_costs = @import("frame_costs.zig");
const player_names = @import("player_names.zig");
const touch_controls = @import("touch_controls.zig");
const world_list = @import("world_list.zig");
const WorldSummary = world_list.WorldSummary;

const Allocator = std.mem.Allocator;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const clamp = zm.clamp;
const length = zm.length;
const splat2 = zm.splat2;
const bufPrint = std.fmt.bufPrint;
const cut = std.mem.cut;
const parseInt = std.fmt.parseInt;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;

pub const Ui = z.ui_real.Ui;
pub const Preset = z.ui_real.Preset;
pub const NineSlice = z.ui_real.NineSlice;
pub const GameSkin = z.ui_real.GameSkin;
pub const ItemSlotEvent = z.ui_real.ItemSlotEvent;
pub const CrosshairStyle = z.ui_real.CrosshairStyle;
pub const ToastEntry = z.ui_real.ToastEntry;

/// Which top-level menu or modal currently owns focus (checked by `ClientApp` in `cubyz.zig` to
/// decide whether mouse movement steers the camera or clicks UI widgets).
pub const MenuScreen = enum {
    title,
    worlds,
    multiplayer,
    settings,
    in_game,
    pause,
    inventory,
    sign_editor,
    /// What the parts of a frame cost on this device. The world goes on behind it, and nobody steers.
    frame_costs,
    dead,

    /// Whether the world goes on behind this screen. A menu stops it for whoever is alone in it; for friends it goes
    /// on, or their fires would stand still while one of them reads a menu.
    pub fn worldGoesOn(self: MenuScreen, has_friends: bool) bool {
        return switch (self) {
            .in_game, .inventory, .sign_editor, .frame_costs => true,
            .pause, .settings, .dead => has_friends,
            .title, .worlds, .multiplayer => false,
        };
    }
};

/// Player-configurable graphics, audio, and control settings edited in `drawSettingsScreen` and
/// read every frame by `ClientApp` (`cubyz.zig`) and `WorldRenderer` (`renderer.zig`).
pub const ClientSettings = struct {
    render_distance: f32 = 8.0,
    fov_degrees: f32 = 75.0,
    resolution_scale: f32 = 1.0,
    ui_preset: Preset = .game_voxel,
    use_9slice_skin: bool = true,
    bloom_enabled: bool = true,
    shadows_enabled: bool = true,
    /// The light of sun, sky and fires that bounces (`bounced_light.zig`).
    bounced_light_enabled: bool = false,
    crosshair_style: CrosshairStyle = .plus,
    day_cycle_speed: f32 = 1.0,
    master_volume: f32 = 0.80,
    music_volume: f32 = 0.65,
    sfx_volume: f32 = 0.85,
    mouse_sensitivity: f32 = 1.0,
    invert_y: bool = false,
    /// Whether the player can fly, with the H key and the thumbs' FLY: a help for who builds the game, no part of it.
    dev_cheats: bool = false,
};

/// One fading toast notification stored inline in `UiState.toasts` and ticked by `UiState.tick`.
pub const LiveToast = struct {
    buf: [128]u8 = @splat(0),
    len: usize = 0,
    age_sec: f32 = 0.0,
    duration_sec: f32 = 3.6,
    accent: Color = .{ .r = 96, .g = 208, .b = 128, .a = 255 },
    active: bool = false,
};

/// High-level request returned from `renderUiFrame` to `ClientApp.updateFrame` (`cubyz.zig`).
/// Returning an action value instead of invoking app methods directly keeps `game_ui.zig` free of
/// back-references to `cubyz.zig` and makes UI transitions straightforward to trace.
pub const UiAction = union(enum) {
    none: void,
    launch_world: struct {
        world_index: usize,
        /// Made a moment ago, so nothing of it is saved.
        is_new: bool = false,
    },
    /// This world has left the list, and its save goes, too.
    delete_save: WorldSummary,
    save_world: void,
    export_world: void,
    save_sign: void,
    respawn_at_camp: void,
    return_to_title: void,
    run_local_net_handshake: void,
    connect_remote_server: void,
    disconnect_remote_server: void,
    host_p2p_world: void,
    join_p2p_world: void,
    stop_p2p_world: void,
    copy_p2p_code: void,
    /// The player has typed at the name.
    keep_name: void,
    take_another_name: void,
    measure_frame_costs: void,
    copy_frame_costs: void,
    throw_crate: void,
    drop_compound: void,
    trigger_explosion: void,
    quit: void,
};

/// Snapshot of live world, renderer, worker, audio, network, physics, and backcountry survival
/// stats passed into `renderUiFrame` each frame by `ClientApp` (`cubyz.zig`).
pub const LiveWorldView = struct {
    world: ?*world_sim.ServerWorld = null,
    blocks: ?*const voxel.BlockRegistry = null,
    items_reg: ?*const items.ItemRegistry = null,
    recipes: ?*const items.RecipeBook = null,
    block_icon_tex_id: u32 = 0,
    caps: z.wgpu.DeviceCapabilities = .{},
    fps: f32 = 60.0,
    frame_ms: f32 = 16.67,
    /// The part of it that the game's own thread works.
    cpu_ms: f32 = 0.0,
    /// 0 where nobody says how long the GPU worked.
    gpu_ms: f32 = 0.0,
    costs: ?*const frame_costs.FrameCosts = null,
    /// The size the scene is drawn at, in pixels, before it is stretched over the window.
    scene_width: u32 = 0,
    scene_height: u32 = 0,
    regions_saved_total: usize = 0,
    last_net_handshake_ok: bool = false,
    last_net_encrypted_bytes: u64 = 0,
    resident_gpu_chunks: u32 = 0,
    visible_chunks: u32 = 0,
    drawn_faces: u64 = 0,
    transparent_faces: u64 = 0,
    arena_used_faces: u32 = 0,
    arena_capacity_faces: u32 = 2_000_000,
    transparent_arena_used_faces: u32 = 0,
    entity_boxes_drawn: u32 = 0,
    using_gpu_indirect: bool = false,
    using_dual_source: bool = false,
    bloom_active: bool = true,
    has_bounced_light: bool = false,
    eye_in_water: bool = false,
    player_world_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    floating_origin: [3]i32 = .{ 0, 0, 0 },
    player_grounded: bool = false,
    player_flying: bool = false,
    player_in_water: bool = false,
    pointer_locked: bool = false,
    /// The thumbs' controls while the player points with a finger, else null: the HUD then makes room for them.
    thumbs: ?*const touch_controls.TouchControls = null,
    target_block: ?[3]i32 = null,
    workers_parallel: bool = false,
    worker_jobs_active: u32 = 0,
    worker_jobs_completed: u64 = 0,
    storage_backend: []const u8 = "memory",
    /// Whether the world, as it is now, is ready to be handed to the player as a file.
    is_file_ready: bool = false,
    /// Whether nothing is lost when the player goes back to the title.
    is_kept_on_leaving: bool = false,
    remote_connected: bool = false,
    remote_connecting: bool = false,
    remote_status: []const u8 = "Offline",
    p2p_active: bool = false,
    p2p_is_host: bool = false,
    /// The server has answered.
    p2p_is_ready: bool = false,
    p2p_code: []const u8 = "",
    p2p_player_count: usize = 1,
    p2p_status: []const u8 = "Solo",
    /// The names of those friends whom the player looks at.
    friend_labels: []const player_names.Label = &.{},
    audio_active: bool = false,
    phys_telemetry: physics.PhysicsDebugTelemetry = .{},
    targeted_entity_kind: ?physics.DynamicBodyKind = null,
    // Outfirst Trails backcountry survival & wayfinding view fields (zero HUD bars!).
    clock_phase_label: []const u8 = "Day",
    clock_day_number: u32 = 0,
    survival_cue: backcountry.SurvivalCue = .none,
    death_cause: backcountry.DeathCause = .none,
    distance_hiked_m: f64 = 0.0,
    flags_placed_count: usize = 0,
    active_fire_elements: usize = 0,
    live_firewood_count: usize = 0,
    interact_prompt: []const u8 = "",
    has_e_interact: bool = false,
};

/// Procedural 256x64 pixel-art 9-slice UI atlas uploaded once at startup (`ClientApp.initState`).
/// Packs 11 beveled stone-and-gold tiles into a single GPU texture slot so every panel, button,
/// inventory slot, tooltip, and stat bar renders crisply with zero external PNG assets.
pub const UiSkinAtlas = struct {
    pub const width: u32 = 256;
    pub const height: u32 = 64;
    pub const tile_px: u32 = 32;

    texture: z.WgpuTexture,
    tex_id: u32,
    skin: GameSkin,

    /// Write one RGBA8 pixel into the staging atlas buffer with bounds protection.
    fn putPixel(pixels: []u8, pixel_x: u32, pixel_y: u32, color: Color) void {
        if (pixel_x >= width or pixel_y >= height) {
            return;
        }
        const byte_index: usize = (@as(usize, pixel_y) * @as(usize, width) + @as(usize, pixel_x)) * 4;
        pixels[byte_index + 0] = color.r;
        pixels[byte_index + 1] = color.g;
        pixels[byte_index + 2] = color.b;
        pixels[byte_index + 3] = color.a;
    }

    /// Clamp a signed channel offset result cleanly back into `[0, 255]`.
    fn clampByte(value: i16) u8 {
        if (value < 0) {
            return 0;
        }
        if (value > 255) {
            return 255;
        }
        return @intCast(value);
    }

    /// Paint one 32x32 beveled voxel panel tile at grid cell `(tile_col, tile_row)` with a dark
    /// outer rim, top-left highlight, bottom-right shadow, and subtle deterministic stone grain.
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
        const origin_x: u32 = tile_col * tile_px;
        const origin_y: u32 = tile_row * tile_px;
        var local_y: u32 = 0;
        while (local_y < tile_px) : (local_y += 1) {
            var local_x: u32 = 0;
            while (local_x < tile_px) : (local_x += 1) {
                const is_outer: bool = local_x == 0 or local_y == 0 or
                    local_x == tile_px - 1 or local_y == tile_px - 1;
                const is_hi: bool = !is_outer and (local_x <= 2 or local_y <= 2);
                const is_lo: bool = !is_outer and !is_hi and (local_x >= tile_px - 3 or local_y >= tile_px - 3);

                var color: Color = fill;
                if (is_outer) {
                    color = outer_border;
                } else if (is_hi) {
                    color = bevel_hi;
                } else if (is_lo) {
                    color = bevel_lo;
                } else if (grain_strength > 0) {
                    const hash: u32 = (local_x *% 374761393 +% local_y *% 668265263 +% tile_col *% 2246822519) >> 24;
                    const delta: i16 = @as(i16, @intCast(hash % (@as(u32, grain_strength) * 2 + 1))) -
                        @as(i16, grain_strength);
                    color.r = clampByte(@as(i16, color.r) + delta);
                    color.g = clampByte(@as(i16, color.g) + delta);
                    color.b = clampByte(@as(i16, color.b) + delta);
                }
                putPixel(pixels, origin_x + local_x, origin_y + local_y, color);
            }
        }
    }

    /// Build a `NineSlice` UV descriptor pointing at tile `(tile_col, tile_row)` in the 256x64 atlas.
    fn tileNineSlice(tex_id: u32, tile_col: u32, tile_row: u32, border: f32) NineSlice {
        const inv_width: f32 = 1.0 / _f32(width);
        const inv_height: f32 = 1.0 / _f32(height);
        const x0: f32 = _f32(tile_col * tile_px);
        const y0: f32 = _f32(tile_row * tile_px);
        const x1: f32 = x0 + _f32(tile_px);
        const y1: f32 = y0 + _f32(tile_px);
        return .{
            .tex_id = tex_id,
            .tex_size = .{ _f32(tile_px), _f32(tile_px) },
            .uv_min = .{ x0 * inv_width, y0 * inv_height },
            .uv_max = .{ x1 * inv_width, y1 * inv_height },
            .border_px = .{ border, border, border, border },
        };
    }

    /// Paint all 11 skin tiles on the CPU, upload them as one RGBA8 GPU texture, and bind their
    /// `NineSlice` descriptors into `GameSkin`. Called once by `ClientApp.initState` (`cubyz.zig`).
    pub fn init(allocator: Allocator, frame: *z.Frame) Allocator.Error!UiSkinAtlas {
        const byte_count: usize = @as(usize, width) * @as(usize, height) * 4;
        const pixels: []u8 = try allocator.alloc(u8, byte_count);
        defer allocator.free(pixels);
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

        const image: z.Image = .{
            .data = pixels.ptr,
            .width = @intCast(width),
            .height = @intCast(height),
            .mipmaps = 1,
            .format = 7, // RGBA8
        };
        const texture: z.WgpuTexture = z.loadTextureFromImage(frame.gl, image);
        const tex_id: u32 = z.registerTexture(frame.gl, texture);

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

    /// Release the skin atlas GPU texture during `ClientApp.deinitState`.
    pub fn deinit(self: *UiSkinAtlas) void {
        self.texture.deinit();
    }
};

/// Copy `text` into a fixed inline buffer, clamping cleanly to `dst_buf.len`.
fn copyIntoBuf(dst_buf: []u8, out_len: *usize, text: []const u8) void {
    const copy_len: usize = @min(text.len, dst_buf.len);
    @memcpy(dst_buf[0..copy_len], text[0..copy_len]);
    out_len.* = copy_len;
}

/// The least a panel leaves free on each side of the screen, in logical pixels.
const panel_margin: f32 = 8.0;

/// Center the next modal window cleanly inside `(screen_width, screen_height)` with an optional
/// vertical nudge (`y_bias`). Shared by all modal screens so resizing the browser or desktop window
/// keeps dialogs centered.
fn positionCenteredModal(
    ui: Ui,
    panel_width: f32,
    panel_height: f32,
    screen_width: f32,
    screen_height: f32,
    y_bias: f32,
) void {
    const pos_x: f32 = (screen_width - panel_width) * 0.5;
    // A panel as high as a phone held sideways starts at the margin, whatever the bias.
    const lowest_top: f32 = @max(panel_margin, screen_height - panel_height - panel_margin);
    const pos_y: f32 = clamp((screen_height - panel_height) * 0.5 + y_bias, panel_margin, lowest_top);
    ui.setNextWindowPos(.{ pos_x, pos_y }, .{ .once = false });
    ui.setNextWindowSize(.{ panel_width, panel_height }, .{ .once = false });
}

/// A panel's side: the length it wants, or what the screen has.
fn fitToScreen(wanted: f32, screen: f32) f32 {
    return @min(wanted, screen - 2.0 * panel_margin);
}

/// Puts the next widget beside the last one where `next_width` still fits in the panel, and leaves it on the next line
/// where it does not: a row of buttons breaks in two on a phone held upright.
fn sameLineIfRoom(ui: Ui, next_width: f32) void {
    const panel_right: f32 = ui.getWindowPos()[0] + ui.getWindowSize()[0];
    const next_right: f32 = ui.getItemRectMax()[0] + ui.style().item_spacing[0] + next_width;
    if (next_right <= panel_right - panel_margin) {
        ui.sameLine(.{});
    }
}

/// The world for whoever has no other.
const first_world: WorldSummary = .fromName("Emerald Valley", 0x5A17_C0B12, .survival);

/// Explicit, zero-global UI state owned by `ClientApp` in `cubyz.zig`.
/// Everything lives in inline fixed arrays (worlds, chat log, sign text, toasts, text inputs), so
/// `UiState` never allocates or leaks heap memory.
pub const UiState = struct {
    screen: MenuScreen = .title,
    return_screen: MenuScreen = .title,
    settings: ClientSettings = .{},
    settings_tab: usize = 0,

    worlds: world_list.WorldList = .{},
    selected_world_index: usize = 0,
    active_world_index: ?usize = null,
    /// For how many more seconds a second press of "Delete" deletes the selected world.
    delete_question_s: f32 = 0.0,
    new_world_name_buf: [48]u8 = @splat(0),
    new_world_name_len: usize = 0,
    new_world_seed_buf: [24]u8 = @splat(0),
    new_world_seed_len: usize = 0,
    new_world_gamemode: world_sim.Gamemode = .survival,

    // Multiplayer + Account identity (16-player P2P Join-by-Code + dedicated WebSocket).
    p2p_signal_url_buf: [128]u8 = @splat(0),
    p2p_signal_url_len: usize = 0,
    p2p_join_code_buf: [48]u8 = @splat(0),
    p2p_join_code_len: usize = 0,
    server_addr_buf: [96]u8 = @splat(0),
    server_addr_len: usize = 0,
    player_name: player_names.PlayerName = .{},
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

    // Cached integer-column HUD biome lookup (avoids re-running FBM noise every rendered frame).
    last_biome_world_seed: u64 = 0,
    last_biome_xy: [2]i32 = .{ 0x7FFF_FFFF, 0x7FFF_FFFF },
    last_biome_kind: terrain.BiomeKind = .plains,
    is_in_woods: bool = false,

    // Chat + Slash commands.
    chat_open: bool = false,
    /// The frames the line to write in has been on the screen since the chat was opened.
    chat_frames_open: u8 = 0,
    /// Escape was pressed in this frame: the chat closes as soon as its line has been drawn.
    chat_is_left: bool = false,
    chat_input_buf: [140]u8 = @splat(0),
    chat_input_len: usize = 0,
    chat: chat_log.ChatLog = .{},
    pending_p2p_chat_buf: [192]u8 = @splat(0),
    pending_p2p_chat_len: usize = 0,

    // Sign editor text (4 lines).
    sign_lines: [4][40]u8 = @splat(@splat(0)),
    sign_lens: [4]usize = @splat(0),

    // Transient toast notifications.
    toasts: [6]LiveToast = @splat(.{}),

    /// Append a message to the 12-line rolling chat history, shifting older lines off the top when full.
    /// Called by `submitChatLine` here and by `ClientApp` (`cubyz.zig`) for server notices and remote chat.
    pub fn pushChat(self: *UiState, line: []const u8) void {
        self.chat.push(line);
    }

    /// Show a fading bottom-right toast banner for 3.6 seconds, overwriting the oldest active toast
    /// if all 6 slots are busy. Called throughout `game_ui.zig` and `cubyz.zig` on saves, crafting,
    /// networking events, and sandbox interactions.
    pub fn pushToast(self: *UiState, message: []const u8, accent: Color) void {
        var target_index: usize = 0;
        var oldest_age: f32 = -1.0;
        for (&self.toasts, 0..) |*slot, toast_index| {
            if (!slot.active) {
                target_index = toast_index;
                break;
            }
            if (slot.age_sec > oldest_age) {
                oldest_age = slot.age_sec;
                target_index = toast_index;
            }
        }
        const dst_toast: *LiveToast = &self.toasts[target_index];
        copyIntoBuf(&dst_toast.buf, &dst_toast.len, message);
        dst_toast.age_sec = 0.0;
        dst_toast.duration_sec = 3.6;
        dst_toast.accent = accent;
        dst_toast.active = true;
    }

    /// Advance the day/night clock (when unpaused) and expire finished toast banners.
    /// Called once per frame by `ClientApp.updateFrame` in `cubyz.zig`.
    pub fn tick(self: *UiState, delta_seconds: f32, advance_day: bool) void {
        const clamped_dt: f32 = clamp(delta_seconds, 0.0, 0.25);
        if (advance_day) {
            self.day_phase = @mod(self.day_phase + clamped_dt * 0.008 * self.settings.day_cycle_speed, 1.0);
        }
        self.chat.tick(clamped_dt);
        self.delete_question_s = @max(self.delete_question_s - clamped_dt, 0.0);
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

    /// Recompute the short human-readable SHA-256 fingerprint displayed on the Multiplayer screen
    /// whenever the player edits their account passphrase (or on initial startup).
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

    /// Puts a code into the line from which "Join by Code" takes it.
    pub fn setJoinCode(self: *UiState, code: []const u8) void {
        copyIntoBuf(&self.p2p_join_code_buf, &self.p2p_join_code_len, code);
    }

    /// Seed default local worlds ("Emerald Valley" and "Creative Citadel"), sensible multiplayer
    /// defaults, and the welcome chat hint. Called once during `ClientApp.initState` in `cubyz.zig`.
    pub fn initDefault() UiState {
        var state: UiState = .{};
        _ = state.worlds.add(first_world);
        _ = state.worlds.add(.fromName("Creative Citadel", 424242, .creative));

        copyIntoBuf(&state.new_world_name_buf, &state.new_world_name_len, "New Frontier");
        copyIntoBuf(&state.new_world_seed_buf, &state.new_world_seed_len, "20261221");
        copyIntoBuf(&state.p2p_signal_url_buf, &state.p2p_signal_url_len, net_protocol.public_signal_server);
        copyIntoBuf(&state.server_addr_buf, &state.server_addr_len, "ws://127.0.0.1:47649");
        copyIntoBuf(&state.account_phrase_buf, &state.account_phrase_len, "zimr-pure-zig-voxel-key");
        state.refreshAccountFingerprint();
        state.chat = chat_log.ChatLog.init();
        return state;
    }
};

/// Fallback color swatch and 2-letter tag shown in an item slot when its baked 3D icon is unavailable.
pub const ItemVisual = struct {
    color: Color,
    code: []const u8,
};

/// Look up the fallback color swatch and short 2-letter code for an item stack.
/// Called by `drawInGameHud` (hotbar) and `drawInteractiveInventorySlot` (backpack modal).
pub fn visualForItemStack(
    stack: items.ItemStack,
    item_registry: *const items.ItemRegistry,
) ItemVisual {
    if (stack.isEmpty()) {
        return .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" };
    }
    return switch (stack.payload) {
        .empty => .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" },
        .procedural_tool => .{ .color = .{ .r = 164, .g = 178, .b = 196, .a = 255 }, .code = "TL" },
        .base_item => |item_id| blk: {
            const built_ins: items.BuiltInItems = item_registry.built_ins;
            if (item_id == built_ins.stone) {
                break :blk .{ .color = .{ .r = 130, .g = 136, .b = 144, .a = 255 }, .code = "ST" };
            }
            if (item_id == built_ins.dirt) {
                break :blk .{ .color = .{ .r = 136, .g = 96, .b = 64, .a = 255 }, .code = "DT" };
            }
            if (item_id == built_ins.sand) {
                break :blk .{ .color = .{ .r = 216, .g = 198, .b = 136, .a = 255 }, .code = "SN" };
            }
            if (item_id == built_ins.oak_log) {
                break :blk .{ .color = .{ .r = 112, .g = 78, .b = 46, .a = 255 }, .code = "LG" };
            }
            if (item_id == built_ins.oak_planks) {
                break :blk .{ .color = .{ .r = 186, .g = 144, .b = 90, .a = 255 }, .code = "PL" };
            }
            if (item_id == built_ins.cobblestone) {
                break :blk .{ .color = .{ .r = 104, .g = 108, .b = 114, .a = 255 }, .code = "CB" };
            }
            if (item_id == built_ins.glass) {
                break :blk .{ .color = .{ .r = 148, .g = 216, .b = 236, .a = 210 }, .code = "GL" };
            }
            if (item_id == built_ins.oak_fence) {
                break :blk .{ .color = .{ .r = 166, .g = 122, .b = 72, .a = 255 }, .code = "FN" };
            }
            if (item_id == built_ins.torch) {
                break :blk .{ .color = .{ .r = 246, .g = 186, .b = 68, .a = 255 }, .code = "TR" };
            }
            if (item_id == built_ins.coal) {
                break :blk .{ .color = .{ .r = 46, .g = 48, .b = 54, .a = 255 }, .code = "CL" };
            }
            if (item_id == built_ins.iron_ingot) {
                break :blk .{ .color = .{ .r = 204, .g = 210, .b = 218, .a = 255 }, .code = "Fe" };
            }
            if (item_id == built_ins.gold_ingot) {
                break :blk .{ .color = .{ .r = 242, .g = 198, .b = 66, .a = 255 }, .code = "Au" };
            }
            if (item_id == built_ins.stick) {
                break :blk .{ .color = .{ .r = 152, .g = 110, .b = 66, .a = 255 }, .code = "SK" };
            }
            if (item_id == built_ins.firewood_twig) {
                break :blk .{ .color = .{ .r = 158, .g = 114, .b = 66, .a = 255 }, .code = "TW" };
            }
            if (item_id == built_ins.firewood_branch) {
                break :blk .{ .color = .{ .r = 132, .g = 88, .b = 50, .a = 255 }, .code = "BR" };
            }
            if (item_id == built_ins.firewood_log) {
                break :blk .{ .color = .{ .r = 104, .g = 68, .b = 38, .a = 255 }, .code = "LG" };
            }
            if (item_id == built_ins.river_stone) {
                break :blk .{ .color = .{ .r = 138, .g = 144, .b = 152, .a = 255 }, .code = "RS" };
            }
            if (item_id == built_ins.matches) {
                break :blk .{ .color = .{ .r = 216, .g = 62, .b = 46, .a = 255 }, .code = "MT" };
            }
            if (item_id == built_ins.machete) {
                break :blk .{ .color = .{ .r = 164, .g = 178, .b = 196, .a = 255 }, .code = "MC" };
            }
            if (item_id == built_ins.bow_drill) {
                break :blk .{ .color = .{ .r = 178, .g = 122, .b = 58, .a = 255 }, .code = "BD" };
            }
            if (item_id == built_ins.trail_flag) {
                break :blk .{ .color = .{ .r = 248, .g = 124, .b = 26, .a = 255 }, .code = "FL" };
            }
            if (item_id == built_ins.brass_compass) {
                break :blk .{ .color = .{ .r = 220, .g = 174, .b = 62, .a = 255 }, .code = "CP" };
            }
            if (item_id == built_ins.plant_fiber) {
                break :blk .{ .color = .{ .r = 196, .g = 172, .b = 110, .a = 255 }, .code = "FB" };
            }
            if (item_id == built_ins.raw_rabbit or item_id == built_ins.raw_trout) {
                break :blk .{ .color = .{ .r = 208, .g = 112, .b = 110, .a = 255 }, .code = "RW" };
            }
            if (item_id == built_ins.cooked_rabbit or item_id == built_ins.cooked_trout) {
                break :blk .{ .color = .{ .r = 186, .g = 108, .b = 48, .a = 255 }, .code = "CK" };
            }
            if (item_id == built_ins.charred_meat) {
                break :blk .{ .color = .{ .r = 46, .g = 40, .b = 38, .a = 255 }, .code = "CH" };
            }
            if (item_id == built_ins.wild_berries) {
                break :blk .{ .color = .{ .r = 204, .g = 42, .b = 62, .a = 255 }, .code = "WB" };
            }
            break :blk .{ .color = .{ .r = 128, .g = 156, .b = 180, .a = 255 }, .code = "IT" };
        },
    };
}

/// Format the hover tooltip label for a hotbar or backpack slot (item name + count, or forged tool
/// damage and durability). Called by `drawInGameHud` and `drawInteractiveInventorySlot`.
pub fn formatItemTooltip(
    stack: items.ItemStack,
    item_registry: *const items.ItemRegistry,
    out_buf: []u8,
) []const u8 {
    if (stack.isEmpty()) {
        return "";
    }
    return switch (stack.payload) {
        .empty => "",
        .base_item => |item_id| blk: {
            const spec: items.BaseItemSpec = item_registry.specOf(item_id);
            break :blk bufPrint(out_buf, "{s} (x{d})", .{ spec.display_name, stack.count }) catch spec.display_name;
        },
        .procedural_tool => |tool| bufPrint(
            out_buf,
            "Forged Pickaxe (DMG {d:.1}, DUR {d}/{d})",
            .{ tool.damage, tool.durability, tool.max_durability },
        ) catch "Forged Tool",
    };
}

/// Swap or merge two inventory slots cleanly when the player drags one slot onto another.
/// Called by `drawInteractiveInventorySlot` (and verified by `cubyz.zig`'s inventory UI tests).
/// If both slots hold the same stackable item and the destination has room, it tops up the stack
/// instead of doing a blind swap.
pub fn swapOrMergeSlots(
    inventory: *items.Inventory,
    item_registry: *const items.ItemRegistry,
    from_index: usize,
    to_index: usize,
) void {
    const valid_bounds: bool = from_index < inventory.slots.len and
        to_index < inventory.slots.len and
        from_index != to_index;
    if (!valid_bounds) {
        return;
    }
    const src_slot: *items.ItemStack = &inventory.slots[from_index];
    const dst_slot: *items.ItemStack = &inventory.slots[to_index];
    if (src_slot.isEmpty()) {
        return;
    }
    if (dst_slot.canStackWith(src_slot.*)) {
        const max_stack: u16 = item_registry.maxStackSize(dst_slot.*);
        if (dst_slot.count < max_stack) {
            const room: u16 = max_stack - dst_slot.count;
            const moved: u16 = @min(room, src_slot.count);
            dst_slot.count += moved;
            src_slot.count -= moved;
            if (src_slot.count == 0) {
                src_slot.* = items.ItemStack.empty;
            }
            return;
        }
        // Both stacks are identical and already full: skip pointless swap.
        if (src_slot.count >= max_stack) {
            return;
        }
    }
    const temp_stack: items.ItemStack = dst_slot.*;
    dst_slot.* = src_slot.*;
    src_slot.* = temp_stack;
}

/// Right-click split handler called by `drawInteractiveInventorySlot`: peels off half of
/// `slot_index` into the first empty slot in the same inventory region (hotbar `0..9` or backpack
/// `9..len`) first, spilling over to the other region only if the current region is full.
pub fn splitSlotIntoEmpty(inventory: *items.Inventory, slot_index: usize) bool {
    if (slot_index >= inventory.slots.len or inventory.slots[slot_index].count < 2) {
        return false;
    }
    const hotbar_end: usize = @min(@as(usize, 9), inventory.slots.len);
    const in_hotbar: bool = slot_index < hotbar_end;
    const primary_start: usize = if (in_hotbar) 0 else hotbar_end;
    const primary_end: usize = if (in_hotbar) hotbar_end else inventory.slots.len;

    var search_index: usize = primary_start;
    while (search_index < primary_end) : (search_index += 1) {
        if (search_index != slot_index and inventory.slots[search_index].isEmpty()) {
            inventory.slots[search_index] = inventory.slots[slot_index].splitHalf();
            return true;
        }
    }
    for (inventory.slots, 0..) |slot, fallback_index| {
        if (fallback_index != slot_index and slot.isEmpty()) {
            inventory.slots[fallback_index] = inventory.slots[slot_index].splitHalf();
            return true;
        }
    }
    return false;
}

/// Shift-click quick transfer between hotbar (`0..9`) and backpack (`9..36`).
/// Called by `drawInteractiveInventorySlot`; tries topping up matching partial stacks in the target
/// region first before dropping leftovers into an empty slot.
pub fn quickTransferSlot(
    inventory: *items.Inventory,
    item_registry: *const items.ItemRegistry,
    slot_index: usize,
) bool {
    if (slot_index >= inventory.slots.len or inventory.slots[slot_index].isEmpty()) {
        return false;
    }
    const in_hotbar: bool = slot_index < 9;
    const range_start: usize = if (in_hotbar) 9 else 0;
    const range_end: usize = if (in_hotbar) inventory.slots.len else @min(@as(usize, 9), inventory.slots.len);
    const src_slot: *items.ItemStack = &inventory.slots[slot_index];
    var moved_any: bool = false;

    // First try stacking into existing matching slots in the target region.
    var target_index: usize = range_start;
    while (target_index < range_end) : (target_index += 1) {
        if (inventory.slots[target_index].canStackWith(src_slot.*)) {
            const max_stack: u16 = item_registry.maxStackSize(inventory.slots[target_index]);
            if (inventory.slots[target_index].count < max_stack) {
                const moved: u16 = @min(max_stack - inventory.slots[target_index].count, src_slot.count);
                inventory.slots[target_index].count += moved;
                src_slot.count -= moved;
                moved_any = true;
                if (src_slot.count == 0) {
                    src_slot.* = items.ItemStack.empty;
                    return true;
                }
            }
        }
    }
    // Otherwise move into the first empty slot in the target region.
    target_index = range_start;
    while (target_index < range_end) : (target_index += 1) {
        if (inventory.slots[target_index].isEmpty()) {
            inventory.slots[target_index] = src_slot.*;
            src_slot.* = items.ItemStack.empty;
            return true;
        }
    }
    return moved_any;
}

/// Stock a newly launched world's player inventory with backcountry trail gear on the hotbar
/// (Machete, Matches, Dry Twigs, Medium Branches, Thick Logs, Trail Flags, Brass Compass, Forged Pickaxe,
/// River Stones), and food, traps and classic Cubyz building blocks in the backpack.
pub fn populateStarterInventory(
    inventory: *items.Inventory,
    item_registry: *const items.ItemRegistry,
) void {
    const built_ins: items.BuiltInItems = item_registry.built_ins;
    const pickaxe: items.ProceduralTool = item_registry.forgeTool(
        0xC0B12,
        built_ins.iron_ingot,
        built_ins.stick,
        built_ins.stick,
    );

    // Hotbar (slots 0..8): ready to clear a place in the woods, build a fire on it and mark the way there.
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.machete, 1));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.matches, 30));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.firewood_twig, 6));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.firewood_branch, 4));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.firewood_log, 2));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.trail_flag, 16));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.brass_compass, 1));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromTool(pickaxe));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.river_stone, 6));

    // Backpack (slots 9..35): passive traps, spare food, cordage, plus classic Cubyz sandbox blocks & metals.
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.rabbit_snare, 2));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.fish_trap, 1));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.raw_rabbit, 2));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.raw_trout, 2));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.plant_fiber, 6));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.stone, 48));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.dirt, 32));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.oak_log, 16));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.oak_planks, 24));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.glass, 12));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.oak_fence, 8));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.torch, 16));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.coal, 10));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.iron_ingot, 6));
    _ = inventory.insertStack(item_registry, items.ItemStack.fromBaseItem(built_ins.gold_ingot, 4));
}

/// Apply the player's chosen UI theme preset and optional 9-slice pixel-art skin onto `ui.ctx.style`.
/// Called at the top of `renderUiFrame` so live toggles in Settings or F8 take effect immediately.
pub fn applyTheme(ui: Ui, state: *const UiState, atlas: *const UiSkinAtlas) void {
    ui.ctx.style.applyPreset(state.settings.ui_preset);
    // Closer than the voxel preset's two pixels: Atkinson Mono's strokes are thin, and a shadow that far from them
    // reads as a second letter beside the first.
    ui.ctx.style.text_shadow_offset = .{ 1, 1 };
    ui.ctx.style.skin = if (state.settings.use_9slice_skin) &atlas.skin else null;
}

/// Opens the chat, with a line to write in.
fn openChat(state: *UiState) void {
    state.chat_open = true;
    state.chat_frames_open = 0;
}

/// Process global UI hotkeys every frame before drawing menus (`Esc`, `I`/`Tab`/`E`, `T`, `F3`, `F7`, `F8`,
/// `F9`, hotbar `1..9`, and mouse wheel hotbar scrolling). Called at the start of `renderUiFrame`.
/// When aiming directly at a backcountry pickup (`view.has_e_interact`), `E` is left to world pickup
/// while `I` and `Tab` always open the backpack cleanly.
pub fn handleShortcuts(
    frame: *z.Frame,
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
) void {
    const keyboard_captured: bool = ui.wantCaptureKeyboard();
    const typing_text: bool = keyboard_captured or state.chat_open;

    if (z.isKeyPressed(frame.input, .f3)) {
        state.show_f3_debug = !state.show_f3_debug;
    }
    if (z.isKeyPressed(frame.input, .f7)) {
        state.settings.bounced_light_enabled = !state.settings.bounced_light_enabled;
    }
    if (z.isKeyPressed(frame.input, .f8)) {
        state.show_f8_skin_inspector = !state.show_f8_skin_inspector;
    }
    if (z.isKeyPressed(frame.input, .f9)) {
        state.show_f9_physics = !state.show_f9_physics;
    }

    if (z.isKeyPressed(frame.input, .escape)) {
        // When a text input inside a modal screen is focused, let the input widget defocus first
        // rather than discarding the whole modal screen on a single Escape press.
        if (state.screen != .in_game and keyboard_captured) {
            return;
        }
        switch (state.screen) {
            .in_game => {
                if (state.chat_open) {
                    // Not at once: at the same key its line lets go of the keyboard, but only where it is drawn. A
                    // chat gone before that kept the keyboard, and no key reached the game any more.
                    state.chat_is_left = true;
                } else {
                    state.screen = .pause;
                }
            },
            .pause, .inventory, .sign_editor, .frame_costs => state.screen = .in_game,
            .worlds, .multiplayer => state.screen = .title,
            .settings => state.screen = state.return_screen,
            .title, .dead => {},
        }
        return;
    }

    if (typing_text) {
        return;
    }

    if (state.screen == .in_game) {
        const open_inv_direct: bool = z.isKeyPressed(frame.input, .i) or z.isKeyPressed(frame.input, .tab);
        const open_inv_e: bool = z.isKeyPressed(frame.input, .e) and !view.has_e_interact;
        if (open_inv_direct or open_inv_e) {
            state.screen = .inventory;
            return;
        }
        if (z.isKeyPressed(frame.input, .t)) {
            openChat(state);
            return;
        }
        // Hotbar 1..9 keys + mouse wheel.
        const number_keys: [9]z.KeyboardKey = .{
            .one, .two, .three, .four, .five, .six, .seven, .eight, .nine,
        };
        for (number_keys, 0..) |key, slot_index| {
            if (z.isKeyPressed(frame.input, key)) {
                state.selected_hotbar_slot = slot_index;
            }
        }
        // While Shift is held, and whoever runs holds it, a browser turns the wheel sideways: down becomes right.
        const wheel: Vec2 = frame.input.mouse.current_wheel;
        const wheel_delta: f32 = wheel[1] - wheel[0];
        if (wheel_delta > 0.1) {
            state.selected_hotbar_slot = (state.selected_hotbar_slot + 8) % 9;
        } else if (wheel_delta < -0.1) {
            state.selected_hotbar_slot = (state.selected_hotbar_slot + 1) % 9;
        }
    } else if (state.screen == .inventory) {
        if (z.isKeyPressed(frame.input, .e) or z.isKeyPressed(frame.input, .i) or z.isKeyPressed(frame.input, .tab)) {
            state.screen = .in_game;
        }
    }
}

/// Render the centered hero title card shown on launch (and after returning from a world).
/// Called by `renderUiFrame` when `state.screen == .title`.
fn drawTitleScreen(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;

    // Centered hero title card.
    const panel_width: f32 = fitToScreen(440.0, screen_width);
    const panel_height: f32 = fitToScreen(388.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, -12.0);

    if (ui.window("##cubyz_title", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
        },
    })) |window| {
        defer window.close();
        ui.richText("#ffd264**OUTFIRST TRAILS** ##*Backcountry Voxel Survival*");
        ui.richTextWrapped(
            "Untouched peaks, physics campfires, no map -- pure Zig #7cd6ffVulkan## & #78e09aWebGPU##.",
            panel_width - 32.0,
        );
        ui.separator();

        const button_width: f32 = panel_width - 30.0;
        if (ui.button("Play Singleplayer", .{ .size = .{ button_width, 42 } })) {
            state.screen = .worlds;
        }
        // A phone's button has room for so many letters.
        var launch_room: [40]u8 = undefined;
        var launch_label: []const u8 = "Quick Launch Trailhead";
        if (state.worlds.at(state.selected_world_index)) |world| {
            if (world.is_saved) {
                launch_label = bufPrint(&launch_room, "Continue {s}", .{world.nameSlice()}) catch "Continue";
            }
        }
        if (ui.button(launch_label, .{ .size = .{ button_width, 40 } })) {
            action = .{ .launch_world = .{ .world_index = state.selected_world_index } };
        }
        if (ui.button("Co-op P2P / Join by Code", .{ .size = .{ button_width, 40 } })) {
            state.screen = .multiplayer;
        }
        if (ui.button("Settings", .{ .size = .{ button_width, 40 } })) {
            state.return_screen = .title;
            state.screen = .settings;
        }
        if (comptime z.host.drives_own_frames) {
            if (ui.button("Quit", .{ .size = .{ button_width, 36 } })) {
                action = .quit;
            }
        }

        ui.separator();
        var cap_buf: [140]u8 = undefined;
        const cap_line: []const u8 = bufPrint(
            &cap_buf,
            "#9fb2c8GPU: {d} array layers | dual-src={s} | {d:.0} fps##",
            .{
                view.caps.max_texture_array_layers,
                if (view.caps.flags.dual_source_blend) "yes" else "fallback",
                view.fps,
            },
        ) catch "GPU ready";
        ui.richTextWrapped(cap_line, panel_width - 32.0);
    }

    return action;
}

/// Render the Singleplayer Worlds list, new-world form, and `.cubyzsave` file-picker overlay.
/// Called by `renderUiFrame` when `state.screen == .worlds`; returns `.launch_world` when the
/// player picks or creates a world.
fn drawWorldsScreen(
    ui: Ui,
    state: *UiState,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = fitToScreen(620.0, screen_width);
    const panel_height: f32 = fitToScreen(460.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Singleplayer Worlds", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        ui.richText("#ffd264**Select a World** ##or create a new procedural seed:");
        ui.separator();

        for (state.worlds.all(), 0..) |*world, world_index| {
            const name: []const u8 = world.nameSlice();
            const mark: []const u8 = if (world_index == state.selected_world_index) ">" else " ";
            const mode: []const u8 = if (world.gamemode == .creative) "Creative" else "Survival";
            const saved: []const u8 = if (world.is_saved) ", saved" else "";
            var row_buf: [128]u8 = undefined;
            const row_label: []const u8 = (if (world.is_only_a_name)
                bufPrint(&row_buf, "{s} {s}  [saved]", .{ mark, name })
            else if (Ui.isNarrow(screen_width))
                // The seed does not fit across a phone held upright.
                bufPrint(&row_buf, "{s} {s}  [{s}{s}]", .{ mark, name, mode, saved })
            else
                bufPrint(&row_buf, "{s} {s}  [seed={d} | {s}{s}]", .{ mark, name, world.seed, mode, saved })) catch
                name;
            if (ui.button(row_label, .{ .size = .{ panel_width - 34.0, 34 } })) {
                state.selected_world_index = world_index;
                state.delete_question_s = 0.0;
            }
        }

        ui.separator();
        ui.richText("#90d8ff**Create New World**##");
        _ = ui.inputText("World Name", &state.new_world_name_buf, &state.new_world_name_len, .{});
        _ = ui.inputText("Seed", &state.new_world_seed_buf, &state.new_world_seed_len, .{});

        const mode_label: []const u8 = if (state.new_world_gamemode == .creative)
            "Mode: Creative"
        else
            "Mode: Survival";
        if (ui.button(mode_label, .{ .size = .{ 170, 32 } })) {
            state.new_world_gamemode = if (state.new_world_gamemode == .survival) .creative else .survival;
        }
        sameLineIfRoom(ui, 180.0);
        if (ui.button("Create & Launch", .{ .size = .{ 180, 32 } })) {
            const typed_name: []const u8 = state.new_world_name_buf[0..state.new_world_name_len];
            const wanted: []const u8 = if (typed_name.len > 0) typed_name else "Untitled World";
            var name_room: [world_list.longest_name]u8 = undefined;
            const name: []const u8 = state.worlds.freeName(wanted, &name_room);
            const seed_text: []const u8 = state.new_world_seed_buf[0..state.new_world_seed_len];
            const seed: u64 = parseInt(u64, seed_text, 10) catch 0x5A17_C0B12;
            if (state.worlds.add(.fromName(name, seed, state.new_world_gamemode))) |row| {
                state.selected_world_index = row;
                action = .{ .launch_world = .{ .world_index = row, .is_new = true } };
            } else {
                const complaint: []const u8 = "#ff8474The list is full. Delete a world first.##";
                state.pushToast(complaint, .{ .r = 228, .g = 76, .b = 72, .a = 255 });
            }
        }

        ui.separator();
        if (ui.button("Play Selected", .{ .size = .{ 150, 36 } })) {
            action = .{ .launch_world = .{ .world_index = state.selected_world_index } };
        }
        sameLineIfRoom(ui, 170.0);
        const import_origin: Vec2 = ui.getCursorScreenPos();
        _ = ui.button("Import .cubyzsave", .{ .size = .{ 170, 36 } });
        z.userfile.setPickerRect(import_origin[0], import_origin[1], 170.0, 36.0, ".cubyzsave");
        sameLineIfRoom(ui, 110.0);
        // What is deleted does not come back, so it takes a second press within a few seconds.
        const is_asking: bool = state.delete_question_s > 0.0;
        const is_pressed: bool =
            ui.button(if (is_asking) "Really?" else "Delete", .{ .size = .{ 110, 36 } });
        if (is_pressed) {
            state.delete_question_s = if (is_asking) 0.0 else 3.0;
            const deleted: ?*WorldSummary = if (is_asking) state.worlds.at(state.selected_world_index) else null;
            if (deleted) |world| {
                action = .{ .delete_save = world.* };
                state.worlds.remove(state.selected_world_index);
                if (state.worlds.count == 0) {
                    _ = state.worlds.add(first_world);
                }
                state.selected_world_index = @min(state.selected_world_index, state.worlds.count - 1);
                state.pushToast("#ff9070World deleted##", .{ .r = 228, .g = 92, .b = 76, .a = 255 });
            }
        }
        sameLineIfRoom(ui, 84.0);
        if (ui.button("Back", .{ .size = .{ 84, 36 } })) {
            state.screen = .title;
        }
    }

    return action;
}

/// The line with the player's name, which may change at any time: friends see it as it is typed. A given name is the
/// line's hint, in the color of all text: it reads like any name, and is gone as soon as one types. "Another" gives
/// the next one without a keyboard.
fn drawNameLine(ui: Ui, state: *UiState, width: f32) UiAction {
    var action: UiAction = .none;
    const label: []const u8 = "Your Name";
    const button_width: f32 = 80.0;
    const gaps: f32 = 2.0 * ui.style().item_spacing[0];
    const mine: *player_names.PlayerName = &state.player_name;
    ui.pushStyle("text_disabled", ui.style().text);
    const is_changed: bool = ui.inputText(label, &mine.typed, &mine.typed_len, .{
        .width = width - ui.calcTextSize(label)[0] - button_width - gaps,
        .hint = mine.given,
    });
    ui.popStyle();
    if (is_changed) {
        action = .keep_name;
    }
    const line_height: f32 = ui.getItemRectSize()[1];
    ui.sameLine(.{});
    if (ui.button("Another", .{ .size = .{ button_width, line_height } })) {
        action = .take_another_name;
    }
    return action;
}

/// Render the Co-op P2P Join-by-Code & Dedicated Multiplayer screen (16-player star P2P hosting
/// and direct code join on Native + WebGPU, plus encrypted binary WebSocket server cross-play).
fn drawMultiplayerScreen(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = fitToScreen(640.0, screen_width);
    const panel_height: f32 = fitToScreen(560.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Co-op P2P & Multiplayer", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        const text_width: f32 = panel_width - 28.0;
        ui.richTextWrapped("#ffd264**16-Player Peer-to-Peer Co-op** ##(Native + WebGPU, No Accounts)", text_width);
        action = drawNameLine(ui, state, text_width);
        _ = ui.inputText("Join Code", &state.p2p_join_code_buf, &state.p2p_join_code_len, .{});
        _ = ui.inputText("Relay URL", &state.p2p_signal_url_buf, &state.p2p_signal_url_len, .{});

        var p2p_line_buf: [160]u8 = undefined;
        const p2p_line: []const u8 = if (view.p2p_active)
            (bufPrint(&p2p_line_buf, "#78e09aCo-op ({s}):## #ffd264{s}## ({d}/16) -- {s}", .{
                if (view.p2p_is_host) "Host" else "Guest",
                view.p2p_code,
                view.p2p_player_count,
                view.p2p_status,
            }) catch "Co-op active")
        else
            (bufPrint(&p2p_line_buf, "#9fb2c8Co-op Status: #7cd6ff{s}##", .{view.p2p_status}) catch "Solo");
        ui.richTextWrapped(p2p_line, text_width);

        if (ui.button("Join by Code", .{ .size = .{ 148, 36 } })) {
            action = .join_p2p_world;
        }
        sameLineIfRoom(ui, 176.0);
        if (ui.button("Host Selected World", .{ .size = .{ 176, 36 } })) {
            action = .host_p2p_world;
        }
        if (view.p2p_active) {
            sameLineIfRoom(ui, 108.0);
            if (ui.button("Copy Code", .{ .size = .{ 108, 36 } })) {
                action = .copy_p2p_code;
            }
            sameLineIfRoom(ui, 118.0);
            if (ui.button("Leave Co-op", .{ .size = .{ 118, 36 } })) {
                action = .stop_p2p_world;
            }
        }

        ui.separator();
        ui.richTextWrapped(
            "#78e09a**Dedicated Encrypted WebSocket Server**## (X25519 + ChaCha20-Poly1305 + MLDSA44)",
            text_width,
        );

        _ = ui.inputText("Server URL", &state.server_addr_buf, &state.server_addr_len, .{});
        if (ui.inputText("Account Phrase", &state.account_phrase_buf, &state.account_phrase_len, .{})) {
            state.refreshAccountFingerprint();
        }

        var fingerprint_buf: [96]u8 = undefined;
        const fingerprint_line: []const u8 = bufPrint(
            &fingerprint_buf,
            "#9fb2c8Key Fingerprint (Ed25519/ECDSA/MLDSA44): #ffd264{s}##",
            .{state.account_fingerprint_buf[0..state.account_fingerprint_len]},
        ) catch "Key ready";
        ui.richTextWrapped(fingerprint_line, text_width);

        var conn_buf: [144]u8 = undefined;
        const conn_line: []const u8 = bufPrint(
            &conn_buf,
            "#9fb2c8Remote Server Status: #7cd6ff{s}##",
            .{view.remote_status},
        ) catch "Offline";
        ui.richText(conn_line);

        if (view.remote_connected or view.remote_connecting) {
            if (ui.button("Disconnect Server", .{ .size = .{ 190, 34 } })) {
                action = .disconnect_remote_server;
            }
        } else {
            if (ui.button("Connect via WebSocket", .{ .size = .{ 200, 34 } })) {
                action = .connect_remote_server;
            }
        }
        sameLineIfRoom(ui, 190.0);
        if (ui.button("Test Local Handshake", .{ .size = .{ 190, 34 } })) {
            action = .run_local_net_handshake;
        }
        sameLineIfRoom(ui, 96.0);
        if (ui.button("Back", .{ .size = .{ 96, 34 } })) {
            state.screen = .title;
        }

        if (view.last_net_handshake_ok) {
            var status_buf: [128]u8 = undefined;
            const status_line: []const u8 = bufPrint(
                &status_buf,
                "#78e09aHandshake verified:## sealed {d} bytes with zero C crypto libraries.",
                .{view.last_net_encrypted_bytes},
            ) catch "Handshake verified";
            ui.richTextWrapped(status_line, text_width);
        }
    }
    return action;
}

/// A checkbox with an edge around its box. The themes for games fill the box in nearly the colour of the window behind
/// it: an empty one could not be seen, and its label read like any other line of text.
fn edgedCheckbox(ui: Ui, label: []const u8, value: *bool) void {
    _ = ui.checkbox(label, value);
    // One scrolled out of its window is not drawn, and the last item is still the one before it.
    if (ui.getItemID() != ui.getId(label)) {
        return;
    }
    const corner: Vec2 = ui.getItemRectMin();
    const side: f32 = ui.getItemRectSize()[1];
    const box: z.Rectangle = .{ .x = corner[0], .y = corner[1], .width = side, .height = side };
    ui.getWindowDrawList().addRectOutline(box, ui.style().border);
}

/// Render the tabbed Settings dialog (Graphics, Audio, Controls) and return to `state.return_screen`
/// (either `.title` or `.pause`) when the player clicks Done. Called by `renderUiFrame`.
fn drawSettingsScreen(
    ui: Ui,
    state: *UiState,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = fitToScreen(560.0, screen_width);
    const panel_height: f32 = fitToScreen(440.0, screen_height);
    const tab_width: f32 = @min(130.0, (panel_width - 44.0) / 3.0);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Settings", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();

        if (ui.button("Graphics", .{ .size = .{ tab_width, 32 } })) {
            state.settings_tab = 0;
        }
        ui.sameLine(.{});
        if (ui.button("Audio", .{ .size = .{ tab_width, 32 } })) {
            state.settings_tab = 1;
        }
        ui.sameLine(.{});
        if (ui.button("Controls", .{ .size = .{ tab_width, 32 } })) {
            state.settings_tab = 2;
        }
        ui.separator();

        if (state.settings_tab == 0) {
            _ = ui.slider("Render Distance", &state.settings.render_distance, .{
                .min = 4,
                .max = 16,
                .fmt = "{d:.0} chunks",
            });
            _ = ui.slider("Field of View", &state.settings.fov_degrees, .{
                .min = 55,
                .max = 110,
                .fmt = "{d:.0} deg",
            });
            _ = ui.slider("Resolution Scale", &state.settings.resolution_scale, .{
                .min = 0.5,
                .max = 1.5,
                .fmt = "{d:.2}x",
            });
            _ = ui.slider("Day Cycle Speed", &state.settings.day_cycle_speed, .{
                .min = 0.0,
                .max = 5.0,
                .fmt = "{d:.1}x",
            });
            edgedCheckbox(ui, "Use 9-Slice Pixel Skin", &state.settings.use_9slice_skin);
            edgedCheckbox(ui, "HDR Bloom (rgba16_float)", &state.settings.bloom_enabled);
            edgedCheckbox(ui, "Sun/Moon & Fire Shadows", &state.settings.shadows_enabled);
            edgedCheckbox(ui, "Bounced Light [F7]", &state.settings.bounced_light_enabled);
            edgedCheckbox(ui, "Frame Statistics [F3]", &state.show_f3_debug);

            const preset_label: []const u8 = if (state.settings.ui_preset == .game_voxel)
                "Theme: Game Voxel"
            else
                "Theme: Game Dark";
            if (ui.button(preset_label, .{ .size = .{ 200, 32 } })) {
                state.settings.ui_preset = if (state.settings.ui_preset == .game_voxel) .game_dark else .game_voxel;
            }
            sameLineIfRoom(ui, 190.0);
            const crosshair_label: []const u8 = switch (state.settings.crosshair_style) {
                .plus => "Crosshair: Plus",
                .dot => "Crosshair: Dot",
                .brackets => "Crosshair: Brackets",
                .circle_dot => "Crosshair: Circle",
            };
            if (ui.button(crosshair_label, .{ .size = .{ 190, 32 } })) {
                state.settings.crosshair_style = switch (state.settings.crosshair_style) {
                    .plus => .dot,
                    .dot => .brackets,
                    .brackets => .circle_dot,
                    .circle_dot => .plus,
                };
            }
        } else if (state.settings_tab == 1) {
            _ = ui.slider("Master Volume", &state.settings.master_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            _ = ui.slider("Music Volume", &state.settings.music_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            _ = ui.slider("SFX Volume", &state.settings.sfx_volume, .{
                .min = 0.0,
                .max = 1.0,
                .fmt = "{d:.2}",
            });
            ui.richTextWrapped(
                "#9fb2c8Audio runs via pure-Zig Ogg Vorbis + zimr ALSA (Linux), " ++
                    "WASAPI (Windows), and AudioWorklet (Web).",
                panel_width - 36.0,
            );
        } else {
            _ = ui.slider("Look Sensitivity", &state.settings.mouse_sensitivity, .{
                .min = 0.2,
                .max = 3.0,
                .fmt = "{d:.2}x",
            });
            edgedCheckbox(ui, "Invert Y Axis", &state.settings.invert_y);
            edgedCheckbox(ui, "Dev Cheats", &state.settings.dev_cheats);
            ui.separator();
            ui.richText("#ffd264**Keybinds**##");
            ui.richText("  #90d8ffW A S D## Walk; hold #90d8ffShift## to run");
            if (state.settings.dev_cheats) {
                ui.richText("  #90d8ffSpace##   Jump, climb in flight, swim up");
                ui.richText("  #90d8ffC##       Crouch, sink in flight and in water");
                ui.richText("  #90d8ffH##       Fly, and land again");
            } else {
                ui.richText("  #90d8ffSpace##   Jump, swim up");
                ui.richText("  #90d8ffC##       Crouch, sink in water");
            }
            ui.richText("  #90d8ffE / I##   Inventory & Crafting Workbench");
            ui.richText("  #90d8ff1 - 9##   Select Hotbar Slot (or Wheel)");
            ui.richText("  #90d8ffT##       Open Chat & Slash Commands");
            ui.richText("  #90d8ffF3##      Toggle Telemetry Overlay");
            ui.richText("  #90d8ffF8##      Toggle UI Skin Inspector");
            ui.richText("  #90d8ffEsc##     Pause / Back");
            ui.richText("#ffd264**Touch**##");
            ui.richText("  Left thumb: walk; past the ring: run");
            ui.richText("  Right thumb: look");
            ui.richText("  A tap on the held slot turns the item");
        }

        ui.separator();
        if (ui.button("Done", .{ .size = .{ 140, 36 } })) {
            state.screen = state.return_screen;
        }
        // Only with a world around the player is there something to measure.
        if (state.settings_tab == 0 and state.return_screen == .pause) {
            ui.sameLine(.{});
            if (ui.button("Measure This Device", .{ .size = .{ 176, 36 } })) {
                action = .measure_frame_costs;
            }
        }
    }
    return action;
}

/// In letters small enough for an upright phone.
fn drawFrameCostsTable(ui: Ui, costs: *const frame_costs.FrameCosts) void {
    ui.pushStyle("font_size", 14.0);
    defer ui.popStyle();
    var room: [frame_costs.most_text]u8 = undefined;
    var lines = splitScalar(u8, costs.text(&room), '\n');
    while (lines.next()) |line| {
        ui.textWrapped("{s}", .{line});
    }
}

/// What the parts of a frame cost on this device: how far the measuring is, then the table (`frame_costs.zig`).
/// Called by `renderUiFrame` when `state.screen == .frame_costs`.
fn drawFrameCostsPanel(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    const costs: *const frame_costs.FrameCosts = view.costs orelse return .none;
    var action: UiAction = .none;
    const is_running: bool = costs.running != null;
    const panel_width: f32 = fitToScreen(420.0, screen_width);
    const panel_height: f32 = fitToScreen(if (is_running) 150.0 else 430.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("What a Frame Costs", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        if (costs.running) |index| {
            var line_buf: [96]u8 = undefined;
            ui.richText(bufPrint(&line_buf, "{d} of {d}: #ffd264{s}##", .{
                index + 1,
                frame_costs.trial_count,
                costs.label(),
            }) catch "");
            ui.richText("#9fb2c8The picture changes. Half a minute in all.##");
            if (ui.button("Stop", .{ .size = .{ 140, 36 } })) {
                state.screen = .in_game;
            }
        } else {
            drawFrameCostsTable(ui, costs);
            if (ui.button("Copy", .{ .size = .{ 100, 36 } })) {
                action = .copy_frame_costs;
            }
            ui.sameLine(.{});
            if (ui.button("Again", .{ .size = .{ 100, 36 } })) {
                action = .measure_frame_costs;
            }
            ui.sameLine(.{});
            if (ui.button("Done", .{ .size = .{ 100, 36 } })) {
                state.screen = .in_game;
            }
        }
    }
    return action;
}

/// UV rectangle inside the baked 3D isometric item-icon atlas produced by `BlockIconBaker` (`renderer.zig`).
const BakedIconUv = struct {
    tex_id: u32 = 0,
    uv0: Vec2 = .{ 0.0, 0.0 },
    uv1: Vec2 = .{ 1.0, 1.0 },
};

/// Resolve the baked 3D isometric icon UV rectangle for `stack` in the icon atlas, or return
/// `tex_id = 0` so the slot falls back gracefully to `visualForItemStack`.
fn bakedIconForStack(
    view: LiveWorldView,
    stack: items.ItemStack,
) BakedIconUv {
    if (view.block_icon_tex_id == 0) {
        return .{};
    }
    const block_registry: *const voxel.BlockRegistry = view.blocks orelse return .{};
    const item_registry: *const items.ItemRegistry = view.items_reg orelse return .{};
    const icon_slot: meshing.ItemIconSlot = meshing.iconSlotForStack(block_registry, item_registry, stack) orelse
        return .{};
    const slot_index: u32 = @backingInt(icon_slot);
    const col: f32 = _f32(slot_index % meshing.ItemIconSlot.atlas_cols);
    const row: f32 = _f32(slot_index / meshing.ItemIconSlot.atlas_cols);
    const inv_cols: f32 = 1.0 / _f32(meshing.ItemIconSlot.atlas_cols);
    const inv_rows: f32 = 1.0 / _f32(meshing.ItemIconSlot.atlas_rows);
    return .{
        .tex_id = view.block_icon_tex_id,
        .uv0 = .{ col * inv_cols, row * inv_rows },
        .uv1 = .{ (col + 1.0) * inv_cols, (row + 1.0) * inv_rows },
    };
}

/// Grab player 0's live `items.Inventory` from `view.world`, if a world is loaded.
fn activePlayerInventory(view: LiveWorldView) ?*items.Inventory {
    const world: *world_sim.ServerWorld = view.world orelse return null;
    if (world.players.items.len == 0) {
        return null;
    }
    return world.inventories.get(world.players.items[0].inventory_id);
}

/// Dispatch whatever the player typed in the chat input bar: slash commands (`/seed`, `/tp`,
/// `/time`, `/stats`, etc.) go straight to `ServerWorld.executeCommand`, while normal text appends
/// to the chat log. Called when pressing Enter or clicking Send in `drawInGameHud`.
fn submitChatLine(state: *UiState, view: LiveWorldView) void {
    const raw_input: []const u8 = state.chat_input_buf[0..state.chat_input_len];
    if (raw_input.len == 0) {
        state.chat_open = false;
        return;
    }
    if (startsWith(u8, raw_input, "/")) {
        if (view.world) |world| {
            var reply_buf: [160]u8 = undefined;
            const reply: []const u8 = world.executeCommand(0, raw_input, &reply_buf);
            var out_buf: [192]u8 = undefined;
            const formatted: []const u8 = bufPrint(&out_buf, "#7cd6ff[Server]## {s}", .{reply}) catch reply;
            state.pushChat(formatted);
            // A touch screen brings the chat up for the answer, where the toasts are.
            if (view.thumbs == null) {
                state.pushToast(reply, .{ .r = 104, .g = 186, .b = 248, .a = 255 });
            }
        } else {
            state.pushChat("#ff8474[Server]## No active world.");
        }
    } else {
        var line_buf: [192]u8 = undefined;
        const formatted: []const u8 = bufPrint(&line_buf, "#ffd264<{s}>## {s}", .{
            state.player_name.text(),
            raw_input,
        }) catch raw_input;
        state.pushChat(formatted);
        copyIntoBuf(&state.pending_p2p_chat_buf, &state.pending_p2p_chat_len, formatted);
    }
    state.chat_input_len = 0;
    state.chat_open = false;
}

/// The line being typed, and the button that sends it.
fn drawChatInput(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    chat_width: f32,
) void {
    // One writes at once, without a click. The line takes the keyboard in its second frame: in the first the `t` that
    // opened the chat is still to be read. On a touch screen a finger on the line brings the keyboard up.
    if (state.chat_frames_open == 1 and view.thumbs == null) {
        ui.setKeyboardFocusHere();
    }
    state.chat_frames_open +|= 1;
    const submitted_enter: bool = ui.inputText("##chat_in", &state.chat_input_buf, &state.chat_input_len, .{
        .width = chat_width - 96.0,
        .hint = "/seed, /stats, /time, /tp ...",
        .enter_returns_true = true,
    });
    ui.sameLine(.{});
    // An empty line closes the chat, and a phone has no Escape key for that.
    const is_empty: bool = state.chat_input_len == 0;
    const send_label: []const u8 = if (is_empty and view.thumbs != null) "Close" else "Send";
    const clicked_send: bool = ui.button(send_label, .{ .size = .{ 64, 28 } });
    if (state.chat_is_left) {
        state.chat_is_left = false;
        state.chat_open = false;
    } else if (submitted_enter or clicked_send) {
        submitChatLine(state, view);
    }
}

/// The letters of a touch screen's HUD, in logical pixels: smaller, for a view that stays free.
const touch_font_size: f32 = 14.0;
/// What the column of small buttons takes of an upright screen's width.
const touch_small_column: f32 = 64.0;

/// Who plays with whom: the code for one's friends, once the server knows it.
fn coopLine(view: LiveWorldView, room: []u8) []const u8 {
    if (view.p2p_is_host and !view.p2p_is_ready) {
        return bufPrint(room, "#ffd264{s}##", .{view.p2p_status}) catch "Co-op";
    }
    return bufPrint(room, "{s}: #ffd264{s}## ({d}/16)", .{
        if (view.p2p_is_host) "#78e09aHosting##" else "#7cd6ffCo-op##",
        view.p2p_code,
        view.p2p_player_count,
    }) catch "Co-op";
}

/// The day and the place on a touch screen: two lines, and one more for each other thing there is to say.
fn touchBannerSize(state: *const UiState, view: LiveWorldView, canvas_w: f32) Vec2 {
    var line_count: f32 = 2.0;
    const has_a_hint: bool = if (view.thumbs) |thumbs| !thumbs.isLearned() else false;
    if (view.p2p_active or has_a_hint) {
        line_count += 1.0;
    }
    if (state.show_f3_debug) {
        line_count += 1.0;
    }
    return .{ fitToScreen(276.0, canvas_w - touch_small_column), 12.0 + 22.0 * line_count };
}

/// What a line of the toasts takes of a touch screen's height, in logical pixels.
const touch_toast_height: f32 = 36.0;

/// Where a touch screen's toasts begin: under the day and the place.
fn touchToastY(state: *const UiState, view: LiveWorldView, canvas_w: f32) f32 {
    return 2.0 * panel_margin + touchBannerSize(state, view, canvas_w)[1];
}

fn thumbButtonLabel(role: touch_controls.Role, goes_up: bool) []const u8 {
    return switch (role) {
        .jump => if (goes_up) "UP" else "JUMP",
        .sink => "DOWN",
        .hit => "HIT",
        .use => "USE",
        .take => "TAKE",
        .fly => "FLY",
        .pack => "PACK",
        .menu => "MENU",
        .stick, .look, .hotbar => "",
    };
}

/// How large `text` comes out of a draw list's `addText`, which sets the letters 1 px apart: `calcTextSize` measures
/// the widgets' own texts, which have no such gap.
fn drawnTextSize(ui: Ui, text: []const u8, font_size: f32) Vec2 {
    const measured: Vec2 = ui.calcTextSize(text) * splat2(font_size / ui.style().font_size);
    return measured + Vec2{ _f32(text.len -| 1), 0 };
}

/// Draw the thumbs' controls where `touch_controls.Layout` places them: the stick under the thumb that holds it, or
/// faint where it waits for one, the round buttons, and the crosshair's prompt with their names in it.
fn drawThumbControls(
    ui: Ui,
    view: LiveWorldView,
    thumbs: *const touch_controls.TouchControls,
) void {
    const list: z.ui_real.DrawListHandle = ui.getBackgroundDrawList();
    const layout: *const touch_controls.Layout = &thumbs.layout;
    const rim: Color = .{ .r = 226, .g = 232, .b = 240, .a = 190 };
    const lit_rim: Color = .{ .r = 251, .g = 191, .b = 36, .a = 255 };
    const face: Color = .{ .r = 15, .g = 23, .b = 42, .a = 110 };
    const pressed_face: Color = .{ .r = 148, .g = 163, .b = 184, .a = 150 };
    const label_color: Color = .{ .r = 248, .g = 250, .b = 252, .a = 245 };

    if (thumbs.stickPull()) |thumb| {
        const pull_length: f32 = length(thumb.pull);
        const kept: f32 = @min(1.0, layout.stick_radius / @max(pull_length, 1.0));
        const ring: Color = if (thumbs.isRunning(pull_length)) lit_rim else rim;
        list.addCircleFilled(thumb.landed_at, layout.stick_radius, face);
        list.addCircle(thumb.landed_at, layout.stick_radius, ring, 2.0);
        list.addCircleFilled(thumb.landed_at + thumb.pull * splat2(kept), 0.4 * layout.stick_radius, rim);
    } else {
        const faint: Color = .{ .r = 226, .g = 232, .b = 240, .a = 80 };
        list.addCircle(layout.stick_rest, layout.stick_radius, faint, 2.0);
        list.addCircleFilled(layout.stick_rest, 0.4 * layout.stick_radius, faint);
    }

    const goes_up: bool = layout.buttons.get(.sink) != null;
    for (std.enums.values(touch_controls.Role)) |role| {
        const button: touch_controls.Circle = layout.buttons.get(role) orelse continue;
        const is_lit: bool = role == .take or (role == .fly and view.player_flying);
        list.addCircleFilled(button.center, button.radius, if (thumbs.isHeld(role)) pressed_face else face);
        list.addCircle(button.center, button.radius, if (is_lit) lit_rim else rim, 2.0);
        const label: []const u8 = thumbButtonLabel(role, goes_up);
        const label_size: f32 = clamp(0.4 * button.radius, 11.0, 18.0);
        const measured: Vec2 = drawnTextSize(ui, label, label_size);
        list.addText(label, button.center - measured * Vec2{ 0.5, 0.5 }, label_size, label_color);
    }

    if (view.interact_prompt.len > 0) {
        var prompt_buf: [160]u8 = undefined;
        const prompt: []const u8 = touch_controls.promptForThumbs(view.interact_prompt, &prompt_buf);
        // A phone held upright has no room for what USE does and the item's other way side by side: a line for each.
        var lines: [2][]const u8 = .{ prompt, "" };
        const room: f32 = layout.screen[0] - 2.0 * panel_margin;
        if (drawnTextSize(ui, prompt, touch_font_size)[0] > room) {
            if (cut(u8, prompt, "  ")) |halves| {
                lines = .{ halves[0], halves[1] };
            }
        }
        var bottom: f32 = layout.prompt_bottom;
        for ([_][]const u8{ lines[1], lines[0] }) |line| {
            if (line.len == 0) {
                continue;
            }
            const measured: Vec2 = drawnTextSize(ui, line, touch_font_size);
            const corner: Vec2 = .{ (layout.screen[0] - measured[0]) / 2.0, bottom - measured[1] };
            list.addText(line, corner + Vec2{ 1, 1 }, touch_font_size, .{ .r = 0, .g = 0, .b = 0, .a = 200 });
            list.addText(line, corner, touch_font_size, .{ .r = 246, .g = 235, .b = 212, .a = 255 });
            bottom -= measured[1];
        }
    }
}

/// The names of the friends whom the player looks at, each over its head, in the color that the chat gives to names.
fn drawFriendLabels(ui: Ui, view: LiveWorldView) void {
    const list: z.ui_real.DrawListHandle = ui.getBackgroundDrawList();
    const size: f32 = 1.2 * ui.style().font_size;
    for (view.friend_labels) |label| {
        const measured: Vec2 = drawnTextSize(ui, label.text, size);
        const corner: Vec2 = label.place - measured * Vec2{ 0.5, 1.0 } - Vec2{ 0, 4 };
        // A dark rim, so that the name reads before leaves and clouds alike.
        const rim: Color = .{ .r = 12, .g = 14, .b = 18, .a = @trunc(170.0 * label.strength) };
        for ([_]Vec2{ .{ 1, 0 }, .{ -1, 0 }, .{ 0, 1 }, .{ 0, -1 } }) |aside| {
            list.addText(label.text, corner + aside, size, rim);
        }
        list.addText(label.text, corner, size, .{ .r = 255, .g = 214, .b = 110, .a = @trunc(255.0 * label.strength) });
    }
}

/// Draw the full gameplay HUD: center reticle, contextual interaction prompt, top-left day/biome
/// ribbon, quiet lower-center survival cues (zero progress bars!), 9-slot hotbar, bottom-left chat
/// box, and compact top-right quick action buttons.
fn drawInGameHud(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) void {
    const canvas_w: f32 = _f32(@max(ui.ctx.canvas_w, 1));
    const canvas_h: f32 = _f32(@max(ui.ctx.canvas_h, 1));
    _ = screen_width;
    _ = screen_height;

    drawFriendLabels(ui, view);

    // 1. Center reticle + quiet contextual prompt directly beneath it.
    if (state.screen == .in_game and !state.chat_open) {
        ui.drawCrosshair(state.settings.crosshair_style, 16.0, 2.0, .{ .r = 248, .g = 248, .b = 242, .a = 235 });
        if (view.thumbs) |thumbs| {
            drawThumbControls(ui, view, thumbs);
        } else if (view.interact_prompt.len > 0) {
            const prompt_w: f32 = 380.0;
            const prompt_h: f32 = 32.0;
            ui.setNextWindowPos(.{ (canvas_w - prompt_w) * 0.5, canvas_h * 0.5 + 24.0 }, .{ .once = false });
            ui.setNextWindowSize(.{ prompt_w, prompt_h }, .{ .once = false });
            if (ui.window("##hud_prompt", .{
                .flags = .{
                    .no_title_bar = true,
                    .no_resize = true,
                    .no_move = true,
                    .no_scrollbar = true,
                    .no_saved_settings = true,
                    .no_inputs = true,
                    .no_background = true,
                },
            })) |prompt_win| {
                defer prompt_win.close();
                var pbuf: [140]u8 = undefined;
                const pline: []const u8 = bufPrint(&pbuf, "#f6ebd4{s}##", .{view.interact_prompt}) catch
                    view.interact_prompt;
                ui.richText(pline);
            }
        }
    }

    // 2. Top-left click-through status ribbon (never steals mouse capture).
    const is_touch: bool = view.thumbs != null;
    ui.pushStyle("font_size", if (is_touch) touch_font_size else ui.style().font_size);
    defer ui.popStyle();
    // The chat being typed in takes its place on a touch screen.
    const banner: ?z.ui_real.WindowHandle = if (is_touch and state.chat_open)
        null
    else
        ui.beginHudLayer("##hud_banner", .{
            .anchor = .top_left,
            .offset = if (is_touch) .{ panel_margin, panel_margin } else .{ 16, 14 },
            .size = if (is_touch) touchBannerSize(state, view, canvas_w) else .{ 520, 88 },
            .show_background = true,
        });
    if (banner) |hud_layer| {
        defer hud_layer.close();
        const world_name: []const u8 = if (state.worlds.at(state.active_world_index)) |world|
            world.nameSlice()
        else
            "Backcountry";
        var title_buf: [144]u8 = undefined;
        const mode_tag: []const u8 = if (view.player_flying)
            "#7cd6ffFLY##"
        else if (view.player_in_water)
            "#64b8ffSWIM##"
        else if (view.player_grounded)
            "#78e09aHIKE##"
        else
            "#ffd264AIR##";
        const title_line: []const u8 = bufPrint(&title_buf, "#ffd264**{s}**## Day {d} ({s}) [{s}]", .{
            world_name,
            view.clock_day_number + 1,
            view.clock_phase_label,
            mode_tag,
        }) catch world_name;
        ui.richText(title_line);

        if (view.world) |world| {
            const player_block: [3]i32 = voxel.blockAt(view.player_world_pos);
            const biome_stale: bool = world.world_seed != state.last_biome_world_seed or
                player_block[0] != state.last_biome_xy[0] or
                player_block[1] != state.last_biome_xy[1];
            if (biome_stale) {
                state.last_biome_world_seed = world.world_seed;
                state.last_biome_xy = .{ player_block[0], player_block[1] };
                const generator: *const terrain.TerrainGenerator = &world.terrain_generator;
                const column: terrain.ColumnSample = generator.sampleColumn(player_block[0], player_block[1]);
                const x_m: f32 = @floatCast(view.player_world_pos[0]);
                const y_m: f32 = @floatCast(view.player_world_pos[1]);
                state.last_biome_kind = column.biome.kind;
                state.is_in_woods = generator.woodsAt(&column, x_m, y_m) > 0.5;
            }
            var pos_buf: [144]u8 = undefined;
            const keys_help: []const u8 = if (is_touch) "" else " | [I] Pack [E] Pick up [R] Flip/Color";
            const pos_line: []const u8 = bufPrint(
                &pos_buf,
                "#9fb2c8Elev {d:.0} m | #78e09a{s}##{s}",
                .{
                    view.player_world_pos[2],
                    if (state.is_in_woods) "woods" else @tagName(state.last_biome_kind),
                    keys_help,
                },
            ) catch "Ready";
            ui.richText(pos_line);
        }
        if (view.p2p_active) {
            var p2p_hud_buf: [144]u8 = undefined;
            ui.richText(coopLine(view, &p2p_hud_buf));
        } else if (view.thumbs) |thumbs| {
            if (!thumbs.isLearned()) {
                ui.richText("#b8cbe0Left thumb: walk, right: look##");
            }
        } else if (state.screen == .in_game and !view.pointer_locked and !state.chat_open) {
            ui.richText("#b8cbe0Click viewport to lock mouse | WASD + LMB/RMB + E##");
        }
        if (is_touch and state.show_f3_debug) {
            var numbers_buf: [128]u8 = undefined;
            ui.richText(bufPrint(&numbers_buf, "#78e09a{d:.0} fps##  {d:.0} ms, cpu {d:.1}, gpu {d:.1}  {d}k", .{
                view.fps,
                view.frame_ms,
                view.cpu_ms,
                view.gpu_ms,
                view.drawn_faces / 1000,
            }) catch "");
        }
    }

    // 3. Quiet lower-center survival text cue (invisible Hunger & Night Cold -- zero HUD bars!).
    if (state.screen == .in_game and view.survival_cue != .none) {
        const cue_w: f32 = fitToScreen(460.0, canvas_w);
        const cue_h: f32 = 34.0;
        // Under the crosshair on a touch screen, whose lower part belongs to the thumbs.
        const cue_y: f32 = if (is_touch) canvas_h * 0.5 + 24.0 else canvas_h - 134.0;
        ui.setNextWindowPos(.{ (canvas_w - cue_w) * 0.5, cue_y }, .{ .once = false });
        ui.setNextWindowSize(.{ cue_w, cue_h }, .{ .once = false });
        if (ui.window("##hud_survival_cue", .{
            .flags = .{
                .no_title_bar = true,
                .no_resize = true,
                .no_move = true,
                .no_scrollbar = true,
                .no_saved_settings = true,
                .no_inputs = true,
                .no_background = true,
            },
        })) |cue_win| {
            defer cue_win.close();
            const color_prefix: []const u8 = switch (view.survival_cue) {
                .getting_cold => "#9cd8ff",
                .freezing => "#6cc4ff**",
                .warming_up => "#ffbe66",
                .starving => "#ff8c78**",
                .hungry, .very_hungry => "#f2d6a0",
                .none => "#ffffff",
            };
            const suffix: []const u8 = switch (view.survival_cue) {
                .freezing, .starving => "**##",
                else => "##",
            };
            var cue_buf: [140]u8 = undefined;
            const cue_line: []const u8 = bufPrint(&cue_buf, "{s}{s}{s}", .{
                color_prefix,
                view.survival_cue.message(),
                suffix,
            }) catch view.survival_cue.message();
            ui.richText(cue_line);
        }
    }

    // 4. Clean 9-Slot Hotbar at bottom-center (zero stat bars!). A touch screen's lies where the fingers find it
    // (`touch_controls.Layout`), and they take a slot without the UI, which cannot tell one finger from another.
    var slot_size: f32 = 50.0;
    var hotbar_size: Vec2 = .{ slot_size * 9.0 + 8.0 * 8.0 + 28.0, 76.0 };
    var hotbar_pos: Vec2 = z.ui_real.hudAnchorOrigin(canvas_w, canvas_h, hotbar_size, .bottom_center, .{ 0, 14 });
    var hotbar_padding: Vec2 = ui.style().window_padding;
    var slot_spacing: Vec2 = ui.style().item_spacing;
    if (view.thumbs) |thumbs| {
        slot_size = thumbs.layout.hotbar.slot_size;
        hotbar_size = thumbs.layout.hotbar.size();
        hotbar_pos = thumbs.layout.hotbar.corner;
        hotbar_padding = splat2(touch_controls.Hotbar.padding);
        slot_spacing = splat2(touch_controls.Hotbar.gap);
    }
    const hotbar_interactive: bool = state.screen == .in_game and !is_touch;
    ui.pushStyle("window_padding", hotbar_padding);
    ui.pushStyle("item_spacing", slot_spacing);
    ui.setNextWindowPos(hotbar_pos, .{ .once = false });
    ui.setNextWindowSize(hotbar_size, .{ .once = false });

    if (ui.window("##hud_hotbar", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
            .no_inputs = !hotbar_interactive,
        },
    })) |window| {
        defer window.close();

        // 9 hotbar slots bound directly to the active player's real `items.Inventory`.
        const maybe_inventory: ?*items.Inventory = activePlayerInventory(view);
        const maybe_item_reg: ?*const items.ItemRegistry = view.items_reg;
        var slot_index: usize = 0;
        while (slot_index < 9) : (slot_index += 1) {
            if (slot_index > 0) {
                ui.sameLine(.{});
            }
            var id_buf: [24]u8 = undefined;
            const slot_id: []const u8 = bufPrint(&id_buf, "hb_{d}", .{slot_index}) catch "hb";
            var tip_buf: [96]u8 = undefined;
            var visual: ItemVisual = .{ .color = .{ .r = 0, .g = 0, .b = 0, .a = 0 }, .code = "" };
            var icon: BakedIconUv = .{};
            var count: u32 = 0;
            var durability: f32 = -1.0;
            var tooltip: []const u8 = "";

            if (maybe_inventory) |inventory| {
                if (maybe_item_reg) |item_registry| {
                    if (slot_index < inventory.slots.len) {
                        const stack: items.ItemStack = inventory.slots[slot_index];
                        visual = visualForItemStack(stack, item_registry);
                        icon = bakedIconForStack(view, stack);
                        count = stack.count;
                        tooltip = formatItemTooltip(stack, item_registry, &tip_buf);
                        if (stack.payload == .procedural_tool) {
                            const tool: items.ProceduralTool = stack.payload.procedural_tool;
                            durability = _f32(tool.durability) / _f32(@max(tool.max_durability, 1));
                        }
                    }
                }
            }

            const event: ItemSlotEvent = ui.itemSlot(slot_id, .{
                .size = slot_size,
                .tex_id = icon.tex_id,
                .uv0 = icon.uv0,
                .uv1 = icon.uv1,
                .fallback_color = visual.color,
                .fallback_label = if (icon.tex_id != 0) "" else visual.code,
                .count = count,
                .durability = durability,
                .selected = slot_index == state.selected_hotbar_slot,
                .tooltip = tooltip,
            });
            if (event.left_clicked) {
                state.selected_hotbar_slot = slot_index;
            }
        }
    }
    ui.popStyle();
    ui.popStyle();

    // 5. Bottom-left chat log & interactive slash command bar. A touch screen shows only the lines that just came, in a
    // panel no taller than they are, and while one types all of them, at the top, the line being typed first: its
    // keyboard covers the lower half.
    const is_touch_glance: bool = is_touch and !state.chat_open;
    const most_lines: usize = 6;
    const first_line: usize = if (is_touch_glance) state.chat.firstAtAGlance() else state.chat.count -| most_lines;
    if (is_touch_glance and first_line == state.chat.count) {
        return;
    }
    const chat_width: f32 = fitToScreen(410.0, canvas_w - if (is_touch) touch_small_column else 0.0);
    const chat_height: f32 = if (state.chat_open) 210.0 else 155.0;
    var chat_pos: Vec2 = z.ui_real.hudAnchorOrigin(
        canvas_w,
        canvas_h,
        .{ chat_width, chat_height },
        .bottom_left,
        .{ 16, 110 },
    );
    if (is_touch) {
        const under_a_toast: f32 = touchToastY(state, view, canvas_w) + touch_toast_height;
        chat_pos = .{ panel_margin, if (state.chat_open) panel_margin else under_a_toast };
    }
    ui.setNextWindowPos(chat_pos, .{ .once = false });
    if (!is_touch_glance) {
        ui.setNextWindowSize(.{ chat_width, chat_height }, .{ .once = false });
    }
    if (ui.window(if (is_touch_glance) "##hud_chat_glance" else "##hud_chat", .{
        .flags = .{
            .no_title_bar = true,
            .no_resize = true,
            .no_move = true,
            .no_scrollbar = true,
            .no_saved_settings = true,
            .no_inputs = !state.chat_open,
            .always_auto_resize = is_touch_glance,
        },
    })) |window| {
        defer window.close();
        if (is_touch and state.chat_open) {
            drawChatInput(ui, state, view, chat_width);
            ui.separator();
        }
        for (state.chat.lines[first_line..state.chat.count]) |*line| {
            ui.richTextWrapped(line.slice(), chat_width - 28.0);
        }
        if (!is_touch and state.chat_open) {
            ui.separator();
            drawChatInput(ui, state, view, chat_width);
        }
    }

    // 6. Compact top-right quick actions when in-game (Backpack, Physics F9, Edit Sign). The thumbs have their own.
    if (state.screen == .in_game and !is_touch) {
        const actions_width: f32 = 196.0;
        const actions_height: f32 = 118.0;
        const actions_pos: Vec2 = z.ui_real.hudAnchorOrigin(
            canvas_w,
            canvas_h,
            .{ actions_width, actions_height },
            .top_right,
            .{ 16, 14 },
        );
        ui.setNextWindowPos(actions_pos, .{ .once = false });
        ui.setNextWindowSize(.{ actions_width, actions_height }, .{ .once = false });
        if (ui.window("##hud_actions", .{
            .flags = .{
                .no_title_bar = true,
                .no_resize = true,
                .no_move = true,
                .no_scrollbar = true,
                .no_saved_settings = true,
            },
        })) |window| {
            defer window.close();
            if (ui.button("Backpack [I]", .{ .size = .{ actions_width - 28.0, 28 } })) {
                state.screen = .inventory;
            }
            if (ui.button("Physics [F9]", .{ .size = .{ actions_width - 28.0, 28 } })) {
                state.show_f9_physics = !state.show_f9_physics;
            }
            if (ui.button("Edit Sign", .{ .size = .{ actions_width - 28.0, 28 } })) {
                state.screen = .sign_editor;
            }
        }
    }
}

/// Quiet translucent death summary screen shown on hypothermia or starvation.
/// Keeps the entire world, camps, trail flags, cairns, and gear intact when waking at last camp.
fn drawDeathModal(
    ui: Ui,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = fitToScreen(410.0, screen_width);
    const panel_height: f32 = fitToScreen(264.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Backcountry Trail Log", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        var head_buf: [120]u8 = undefined;
        const headline: []const u8 = bufPrint(&head_buf, "#9cd8ff**{s}**##", .{
            view.death_cause.headline(),
        }) catch "You collapsed in the backcountry.";
        ui.richText(headline);
        ui.separator();

        var stats_buf: [160]u8 = undefined;
        const stats_line: []const u8 = bufPrint(
            &stats_buf,
            "Days survived: #ffd264{d}## | Hiked: #78e09a{d:.2} km## | Flags placed: #ff9c48{d}##",
            .{
                view.clock_day_number + 1,
                view.distance_hiked_m / 1000.0,
                view.flags_placed_count,
            },
        ) catch "Expedition paused";
        ui.richTextWrapped(stats_line, panel_width - 28.0);
        ui.richTextWrapped(
            "#9fb2c8Your camps, wood piles, cairns, and trail flags remain intact in the valley.##",
            panel_width - 28.0,
        );
        ui.separator();

        const button_width: f32 = panel_width - 28.0;
        if (ui.button("Wake at Last Campfire / Trailhead", .{ .size = .{ button_width, 38 } })) {
            action = .respawn_at_camp;
        }
        if (ui.button("Return to Title Screen", .{ .size = .{ button_width, 34 } })) {
            action = .return_to_title;
        }
    }
    return action;
}

/// Render the centered Pause modal (Resume, Save World, Export `.cubyzsave`, Settings, Return to Title).
/// Called by `renderUiFrame` when `state.screen == .pause`.
fn drawPauseModal(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const is_touch: bool = view.thumbs != null;
    const panel_width: f32 = fitToScreen(384.0, screen_width);
    const panel_height: f32 = fitToScreen(if (view.p2p_active or is_touch) 412.0 else 376.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Paused", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        const button_width: f32 = panel_width - 28.0;
        const half_width: f32 = (button_width - ui.style().item_spacing[0]) * 0.5;
        if (ui.button("Resume Game", .{ .size = .{ button_width, 38 } })) {
            state.screen = .in_game;
        }
        // What the keyboard and the buttons beside the view open elsewhere.
        if (is_touch) {
            if (ui.button("Chat, Commands", .{ .size = .{ half_width, 36 } })) {
                state.screen = .in_game;
                openChat(state);
            }
            ui.sameLine(.{});
            if (ui.button("Edit Sign", .{ .size = .{ half_width, 36 } })) {
                state.screen = .sign_editor;
            }
        }
        if (view.p2p_active) {
            var host_buf: [144]u8 = undefined;
            ui.richText(coopLine(view, &host_buf));
            if (ui.button("Copy Join Code", .{ .size = .{ half_width, 34 } })) {
                action = .copy_p2p_code;
            }
            ui.sameLine(.{});
            const stop_lbl: []const u8 = if (view.p2p_is_host) "Stop Hosting" else "Leave Co-op";
            if (ui.button(stop_lbl, .{ .size = .{ half_width, 34 } })) {
                action = .stop_p2p_world;
            }
            const name_action: UiAction = drawNameLine(ui, state, button_width);
            if (name_action != .none) {
                action = name_action;
            }
        } else {
            if (ui.button("Host World (16p P2P Join Code)", .{ .size = .{ button_width, 36 } })) {
                action = .host_p2p_world;
            }
        }
        if (ui.button("Save World", .{ .size = .{ button_width, 36 } })) {
            action = .save_world;
        }
        const save_origin: Vec2 = ui.getCursorScreenPos();
        // A browser hands a file out only for a press on a file that is there, so it is made with a press of its own.
        const for_the_file: []const u8 =
            if (comptime z.host.kind == .web) "Download the File" else "Choose a Place for the File";
        const label: []const u8 = if (view.is_file_ready) for_the_file else "Export as a File";
        if (ui.button(label, .{ .size = .{ button_width, 36 } })) {
            action = .export_world;
        }
        if (view.is_file_ready) {
            z.userfile.setSaveRect(save_origin[0], save_origin[1], button_width, 36.0);
        }
        if (ui.button("Settings", .{ .size = .{ button_width, 36 } })) {
            state.return_screen = .pause;
            state.screen = .settings;
        }
        const way_out: []const u8 =
            if (view.is_kept_on_leaving) "Save and Return to Title" else "Return to Title Screen";
        if (ui.button(way_out, .{ .size = .{ button_width, 36 } })) {
            action = .return_to_title;
        }
    }
    return action;
}

/// Draw one interactive inventory slot inside the Backpack & Hotbar modal, wiring up drag-and-drop
/// (`swapOrMergeSlots`), shift-click quick move (`quickTransferSlot`), half split by a right click or by a finger that
/// holds still (`splitSlotIntoEmpty`), and hotbar selection. Called in loops by `drawInventoryModal`.
fn drawInteractiveInventorySlot(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    inventory: *items.Inventory,
    item_registry: *const items.ItemRegistry,
    slot_index: usize,
    slot_px: f32,
    selected: bool,
) void {
    if (slot_index >= inventory.slots.len) {
        return;
    }
    const stack: items.ItemStack = inventory.slots[slot_index];
    const visual: ItemVisual = visualForItemStack(stack, item_registry);
    const icon: BakedIconUv = bakedIconForStack(view, stack);
    var id_buf: [24]u8 = undefined;
    const slot_id: []const u8 = bufPrint(&id_buf, "inv_{d}", .{slot_index}) catch "inv";
    var tip_buf: [96]u8 = undefined;
    const tooltip: []const u8 = formatItemTooltip(stack, item_registry, &tip_buf);
    var durability: f32 = -1.0;
    if (stack.payload == .procedural_tool) {
        const tool: items.ProceduralTool = stack.payload.procedural_tool;
        durability = _f32(tool.durability) / _f32(@max(tool.max_durability, 1));
    }

    const event: ItemSlotEvent = ui.itemSlot(slot_id, .{
        .size = slot_px,
        .tex_id = icon.tex_id,
        .uv0 = icon.uv0,
        .uv1 = icon.uv1,
        .fallback_color = visual.color,
        .fallback_label = if (icon.tex_id != 0) "" else visual.code,
        .count = stack.count,
        .durability = durability,
        .selected = selected,
        .tooltip = tooltip,
        .rested_tooltip = if (stack.count >= 2) "Let go to split" else "",
        .drag_source_id = if (!stack.isEmpty()) @intCast(slot_index) else null,
        .accept_drops = true,
    });

    if (event.dropped_from_id) |src_id| {
        swapOrMergeSlots(inventory, item_registry, @intCast(src_id), slot_index);
    } else if (event.shift_clicked) {
        _ = quickTransferSlot(inventory, item_registry, slot_index);
    } else if (event.right_clicked) {
        _ = splitSlotIntoEmpty(inventory, slot_index);
    } else if (event.left_clicked and slot_index < 9) {
        state.selected_hotbar_slot = slot_index;
    }
}

/// Format a recipe's ingredients into a compact string like `"1x Coal + 1x Stick"` for button labels
/// inside the Crafting Recipes tab of `drawInventoryModal`.
fn formatRecipeIngredients(
    recipe: items.Recipe,
    item_registry: *const items.ItemRegistry,
    out_buf: []u8,
) []const u8 {
    var written: usize = 0;
    var ingredient_index: usize = 0;
    while (ingredient_index < recipe.ingredient_count) : (ingredient_index += 1) {
        const req: items.RecipeIngredient = recipe.ingredients[ingredient_index];
        const sep: []const u8 = if (ingredient_index > 0) " + " else "";
        const piece: []const u8 = bufPrint(
            out_buf[written..],
            "{s}{d}x {s}",
            .{ sep, req.count, item_registry.specOf(req.item_id).display_name },
        ) catch break;
        written += piece.len;
    }
    return out_buf[0..written];
}

/// Render the Inventory & Crafting Workbench modal (36-slot backpack + hotbar grid on tab 0,
/// one-click recipe crafting list on tab 1). Called by `renderUiFrame` when `state.screen == .inventory`.
fn drawInventoryModal(
    ui: Ui,
    state: *UiState,
    view: LiveWorldView,
    screen_width: f32,
    screen_height: f32,
) void {
    const maybe_inventory: ?*items.Inventory = activePlayerInventory(view);
    const maybe_item_reg: ?*const items.ItemRegistry = view.items_reg;
    const maybe_recipes: ?*const items.RecipeBook = view.recipes;
    if (maybe_inventory == null or maybe_item_reg == null) {
        return;
    }
    const inventory: *items.Inventory = maybe_inventory.?;
    const item_registry: *const items.ItemRegistry = maybe_item_reg.?;

    const is_narrow: bool = Ui.isNarrow(screen_width);
    const panel_width: f32 = fitToScreen(760.0, screen_width);
    const panel_height: f32 = fitToScreen(460.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, -24.0);
    const tab_width: f32 = @min(180.0, (panel_width - 44.0) / 3.0);
    // Nine slots across, however narrow the panel.
    const slot_gap: f32 = if (is_narrow) 3.0 else ui.style().item_spacing[0];
    const slot_px: f32 = @min(52.0, @floor((panel_width - 36.0 - 8.0 * slot_gap) / 9.0));

    if (ui.window("Inventory & Crafting Workbench", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();

        if (ui.button(if (is_narrow) "Backpack" else "Backpack & Hotbar", .{ .size = .{ tab_width, 30 } })) {
            state.inventory_tab = 0;
        }
        ui.sameLine(.{});
        if (ui.button(if (is_narrow) "Crafting" else "Crafting Recipes", .{ .size = .{ tab_width, 30 } })) {
            state.inventory_tab = 1;
        }
        ui.sameLine(.{});
        const close_label: []const u8 = if (view.thumbs != null) "Close" else "Close [E]";
        if (ui.button(close_label, .{ .size = .{ @min(110.0, tab_width), 30 } })) {
            state.screen = .in_game;
        }
        ui.separator();

        if (state.inventory_tab == 0) {
            const help: []const u8 = if (view.thumbs != null)
                "#9fb2c8Drag to move or swap | Hold still to split##"
            else
                "#9fb2c8Drag & drop slots to swap | Right-click to split | Shift+click to quick-move##";
            ui.richText(help);

            // Render 3 backpack rows (slots 9..35) then separator then hotbar row (slots 0..8).
            ui.pushStyle("item_spacing", Vec2{ slot_gap, ui.style().item_spacing[1] });
            defer ui.popStyle();
            var row: usize = 0;
            while (row < 3) : (row += 1) {
                var col: usize = 0;
                while (col < 9) : (col += 1) {
                    if (col > 0) {
                        ui.sameLine(.{});
                    }
                    const slot_index: usize = 9 + row * 9 + col;
                    drawInteractiveInventorySlot(ui, state, view, inventory, item_registry, slot_index, slot_px, false);
                }
            }
            ui.separator();
            var hotbar_col: usize = 0;
            while (hotbar_col < 9) : (hotbar_col += 1) {
                if (hotbar_col > 0) {
                    ui.sameLine(.{});
                }
                drawInteractiveInventorySlot(
                    ui,
                    state,
                    view,
                    inventory,
                    item_registry,
                    hotbar_col,
                    slot_px,
                    hotbar_col == state.selected_hotbar_slot,
                );
            }
        } else if (maybe_recipes) |recipe_book| {
            ui.richTextWrapped(
                "#ffd264**Available Recipes**## (click to craft directly into your backpack):",
                panel_width - 36.0,
            );
            for (recipe_book.recipes.items, 0..) |recipe, recipe_index| {
                ui.pushIdInt(@intCast(recipe_index));
                defer ui.popId();
                const craftable: bool = recipe_book.canCraft(recipe_index, inventory);
                const output_name: []const u8 = switch (recipe.output.payload) {
                    .base_item => |item_id| item_registry.specOf(item_id).display_name,
                    else => "Item",
                };
                var ingredient_buf: [96]u8 = undefined;
                const ingredients_str: []const u8 = formatRecipeIngredients(recipe, item_registry, &ingredient_buf);
                var button_buf: [192]u8 = undefined;
                // A phone held upright has room for what goes in and what comes out; a pale button says the rest.
                const button_label: []const u8 = if (is_narrow)
                    bufPrint(&button_buf, "{s} x{d}: {s}", .{
                        output_name,
                        recipe.output.count,
                        ingredients_str,
                    }) catch output_name
                else
                    bufPrint(&button_buf, "Craft {s} x{d} ({s})  [{s}]", .{
                        output_name,
                        recipe.output.count,
                        ingredients_str,
                        if (craftable) "READY" else "NEED ITEMS",
                    }) catch output_name;

                ui.beginDisabled(!craftable);
                if (ui.button(button_label, .{ .size = .{ panel_width - 36.0, 34 } })) {
                    if (recipe_book.craftOnce(recipe_index, item_registry, inventory)) {
                        var msg_buf: [96]u8 = undefined;
                        const toast_msg: []const u8 = bufPrint(
                            &msg_buf,
                            "#78e09aCrafted## {s} x{d}!",
                            .{ output_name, recipe.output.count },
                        ) catch "Crafted!";
                        state.pushToast(toast_msg, .{ .r = 96, .g = 212, .b = 124, .a = 255 });
                    }
                }
                ui.endDisabled();
            }
        }
    }
}

/// Render the 4-line wooden sign editor modal; returns `.save_sign` so `ClientApp` persists the
/// edited lines into `ServerWorld.block_entities`. Called by `renderUiFrame`.
fn drawSignEditorModal(
    ui: Ui,
    state: *UiState,
    screen_width: f32,
    screen_height: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = fitToScreen(380.0, screen_width);
    const panel_height: f32 = fitToScreen(240.0, screen_height);
    positionCenteredModal(ui, panel_width, panel_height, screen_width, screen_height, 0.0);

    if (ui.window("Edit Sign Text", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        var row: usize = 0;
        while (row < 4) : (row += 1) {
            var label_buf: [16]u8 = undefined;
            const row_label: []const u8 = bufPrint(&label_buf, "Line {d}", .{row + 1}) catch "Line";
            _ = ui.inputText(row_label, &state.sign_lines[row], &state.sign_lens[row], .{});
        }
        if (ui.button("Save Sign", .{ .size = .{ 140, 32 } })) {
            action = .save_sign;
            state.pushToast("#ffd264Sign text saved to world.##", .{ .r = 236, .g = 190, .b = 76, .a = 255 });
            state.screen = .in_game;
        }
        ui.sameLine(.{});
        if (ui.button("Cancel", .{ .size = .{ 110, 32 } })) {
            state.screen = .in_game;
        }
    }
    return action;
}

/// Render the click-through F3 performance and engine telemetry overlay (FPS, GPU feature paths,
/// visible chunk/face counts, arena fill, worker jobs, storage/audio/network status, origin, and
/// targeted block). Toggled via F3 and drawn by `renderUiFrame` during gameplay.
fn drawF3DebugHud(ui: Ui, state: *const UiState, view: LiveWorldView) void {
    if (ui.beginHudLayer("##f3_debug", .{
        .anchor = .top_left,
        .offset = .{ 16, 112 },
        .size = .{ 640, 236 },
        .show_background = true,
    })) |hud_layer| {
        defer hud_layer.close();
        ui.richText("#7cd6ff**F3 Telemetry**## (pure-Zig zimr + zimrphysics)");
        var line1_buf: [128]u8 = undefined;
        const line1: []const u8 = "FPS: #78e09a{d:.1}## ({d:.2} ms, cpu {d:.1}) | RD: {d:.0} | FOV: {d:.0} | {d}x{d}";
        ui.richText(bufPrint(&line1_buf, line1, .{
            view.fps,
            view.frame_ms,
            view.cpu_ms,
            state.settings.render_distance,
            state.settings.fov_degrees,
            view.scene_width,
            view.scene_height,
        }) catch "FPS");
        var line2_buf: [144]u8 = undefined;
        ui.richText(bufPrint(&line2_buf, "GPU: water={s} bloom={s} indirect={s} light={s}", .{
            if (view.using_dual_source) "dual-src" else "alpha",
            if (view.bloom_active) "rgba16f" else "off",
            if (view.using_gpu_indirect) "gpu-compute" else "cpu-twin",
            if (view.has_bounced_light) "bounced" else "flat",
        }) catch "GPU");
        var line3_buf: [144]u8 = undefined;
        ui.richText(bufPrint(&line3_buf, "3D: visible={d}/{d} | opq={d} trans={d} | boxes={d}", .{
            view.visible_chunks,
            view.resident_gpu_chunks,
            view.drawn_faces,
            view.transparent_faces,
            view.entity_boxes_drawn,
        }) catch "3D");
        var arena_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&arena_buf, "Arenas: opaque={d}/{d} | trans={d}", .{
            view.arena_used_faces,
            view.arena_capacity_faces,
            view.transparent_arena_used_faces,
        }) catch "Arenas");
        var jobs_buf: [160]u8 = undefined;
        ui.richText(bufPrint(&jobs_buf, "Runtime: jobs={s}(act={d},done={d}) | save={s} | sfx={s} | net={s}", .{
            if (view.workers_parallel) "parallel" else "inline",
            view.worker_jobs_active,
            view.worker_jobs_completed,
            view.storage_backend,
            if (view.audio_active) "on" else "off",
            view.remote_status,
        }) catch "Runtime");
        var origin_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&origin_buf, "Origin: ({d}, {d}, {d}) | gnd={s} fly={s} eye_h2o={s}", .{
            view.floating_origin[0],
            view.floating_origin[1],
            view.floating_origin[2],
            if (view.player_grounded) "yes" else "no",
            if (view.player_flying) "yes" else "no",
            if (view.eye_in_water) "yes" else "no",
        }) catch "Physics");
        if (view.target_block) |target_block| {
            var target_buf: [96]u8 = undefined;
            const target_line: []const u8 = bufPrint(
                &target_buf,
                "Target block: #ffd264({d}, {d}, {d})##",
                .{ target_block[0], target_block[1], target_block[2] },
            ) catch "Target";
            ui.richText(target_line);
        }
        if (view.world) |world| {
            var world_buf: [128]u8 = undefined;
            ui.richText(bufPrint(&world_buf, "World seed={d} tick={d} chunks={d} saved_reg={d}", .{
                world.world_seed,
                world.tick_count,
                world.loaded_chunks.count(),
                view.regions_saved_total,
            }) catch "World");
        }
    }
}

/// Render the small floating F8 UI skin inspector so you can compare the 9-slice pixel-art skin
/// against flat presets on the fly. Toggled via F8 and drawn by `renderUiFrame`.
fn drawF8SkinInspector(ui: Ui, state: *UiState) void {
    // Place beside the 520 px top-left HUD banner (`x = 16..536`) so the two never overlap.
    ui.setNextWindowPos(.{ 552, 14 }, .{ .once = true });
    ui.setNextWindowSize(.{ 250, 140 }, .{ .once = true });
    if (ui.window("F8 UI Skin Inspector", .{
        .flags = .{ .no_saved_settings = true },
    })) |window| {
        defer window.close();
        edgedCheckbox(ui, "9-Slice Pixel Skin", &state.settings.use_9slice_skin);
        if (ui.button("Switch Preset", .{ .size = .{ 180, 30 } })) {
            state.settings.ui_preset = if (state.settings.ui_preset == .game_voxel) .game_dark else .game_voxel;
        }
        ui.richText("#ffd264Bold:**YES** ##*Italic*");
    }
}

/// Render the F9 `zimrphysics` live inspector (body counts, contacts, islands, constraints, step
/// time sparkline, and buttons to spawn crates, collapsing arches, or explosions).
/// Toggled via F9 and called by `renderUiFrame` during gameplay.
fn drawF9PhysicsInspector(
    ui: Ui,
    view: LiveWorldView,
    screen_width: f32,
) UiAction {
    var action: UiAction = .none;
    const panel_width: f32 = 430.0;
    const panel_height: f32 = 326.0;
    const panel_x: f32 = @max(16.0, screen_width - panel_width - 16.0);
    ui.setNextWindowPos(.{ panel_x, 208.0 }, .{ .once = false });
    ui.setNextWindowSize(.{ panel_width, panel_height }, .{ .once = false });
    if (ui.window("F9 zimrphysics Inspector", .{
        .flags = .{ .no_resize = true, .no_move = true, .no_saved_settings = true },
    })) |window| {
        defer window.close();
        const telemetry: physics.PhysicsDebugTelemetry = view.phys_telemetry;

        var bodies_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&bodies_buf, "Bodies: #78e09a{d}## dyn ({d} awake / {d} sleep) | {d} total", .{
            telemetry.dynamic_bodies,
            telemetry.awake_bodies,
            telemetry.sleeping_bodies,
            telemetry.total_bodies,
        }) catch "Bodies");

        var contacts_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&contacts_buf, "Contacts: #ffd264{d}## | Islands: {d} | Joints: {d} | Rails: {d}", .{
            telemetry.active_contacts,
            telemetry.island_count,
            telemetry.joint_constraints,
            telemetry.path_constraints,
        }) catch "Contacts");

        var compounds_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&compounds_buf, "Compounds: +{d} / -{d} removed | Rebases: {d}", .{
            telemetry.compound_shapes_created,
            telemetry.compound_shapes_removed,
            telemetry.rebase_count,
        }) catch "Compounds");

        var player_buf: [128]u8 = undefined;
        ui.richText(bufPrint(&player_buf, "Player: {d:.1} m/s | mu={d:.2} e={d:.2} | {s}", .{
            telemetry.player_speed_mps,
            telemetry.player_ground_friction,
            telemetry.player_ground_restitution,
            if (view.player_grounded) "GROUND" else if (view.player_in_water) "WATER" else "AIR",
        }) catch "Player");

        if (view.targeted_entity_kind) |entity_kind| {
            var hit_buf: [96]u8 = undefined;
            ui.richText(bufPrint(&hit_buf, "BroadPhase Ray Hit: #7cd6ff{s}## (LMB kicks)", .{
                @tagName(entity_kind),
            }) catch "Hit");
        }

        // Unroll circular `step_history_ms` chronologically from oldest to newest sample.
        var ordered_history: [64]f32 = @splat(0.0);
        const history_len: usize = ordered_history.len;
        const cursor: usize = telemetry.step_history_cursor % history_len;
        const tail_count: usize = history_len - cursor;
        @memcpy(ordered_history[0..tail_count], telemetry.step_history_ms[cursor..history_len]);
        @memcpy(ordered_history[tail_count..history_len], telemetry.step_history_ms[0..cursor]);

        var overlay_buf: [64]u8 = undefined;
        const overlay_label: []const u8 = bufPrint(&overlay_buf, "step {d:.2} ms (avg {d:.2} ms)", .{
            telemetry.last_step_ms,
            telemetry.avg_step_ms,
        }) catch "step";
        ui.plotLines("", &ordered_history, .{
            .overlay = overlay_label,
            .min = 0.0,
            .max = 2.5,
            .width = panel_width - 28.0,
            .height = 64.0,
        });

        ui.separator();
        ui.richText("#ffd264**Rigid-Body Sandbox**## (hotkeys G / B / X):");
        if (ui.button("Throw Crate [G]", .{ .size = .{ 154, 30 } })) {
            action = .throw_crate;
        }
        ui.sameLine(.{});
        if (ui.button("Drop Arch [B]", .{ .size = .{ 154, 30 } })) {
            action = .drop_compound;
        }
        if (ui.button("Radial Explosion Impulse [X]", .{ .size = .{ panel_width - 28.0, 30 } })) {
            action = .trigger_explosion;
        }
    }
    return action;
}

/// Collect all currently active toasts into a stack slice and hand them to `ui.toastStack` at the
/// bottom-right corner, or on a phone at the top. Called at the very end of `renderUiFrame` so toasts float above
/// modals.
fn drawLiveToasts(ui: Ui, state: *const UiState, view: LiveWorldView) void {
    var active_entries: [6]ToastEntry = undefined;
    var active_count: usize = 0;
    for (&state.toasts) |*slot| {
        if (!slot.active) {
            continue;
        }
        active_entries[active_count] = .{
            .text = slot.buf[0..slot.len],
            .age_sec = slot.age_sec,
            .duration_sec = slot.duration_sec,
            .accent = slot.accent,
        };
        active_count += 1;
    }
    if (active_count == 0) {
        return;
    }
    const canvas_w: f32 = _f32(@max(ui.ctx.canvas_w, 1));
    // An upright phone is known by its width before the first touch.
    if (view.thumbs == null and !Ui.isNarrow(canvas_w)) {
        // A page has its fullscreen button in the corner, 52 pixels large and 10 from the edges: above it.
        const from_below: f32 = if (comptime z.host.is_browser) 72.0 else 18.0;
        ui.toastStack(active_entries[0..active_count], .bottom_right, .{ 18, from_below });
        return;
    }
    // On a touch screen the thumbs and the page have the lower corners: under the day and the place, in letters small
    // enough for the longest message across an upright phone.
    ui.pushStyle("font_size", 12.0);
    defer ui.popStyle();
    const toast_y: f32 = touchToastY(state, view, canvas_w);
    ui.toastStack(active_entries[0..active_count], .top_center, .{ 0, toast_y });
}

/// Top-level per-frame UI entry point called once per frame by `ClientApp.updateFrame` (`cubyz.zig`).
/// Applies the active theme/skin, processes global hotkeys, draws whichever screen/modals/inspectors
/// are open, hides browser file-picker/save overlays when their screens are closed, and returns any
/// `UiAction` the player clicked so `cubyz.zig` can carry it out cleanly.
pub fn renderUiFrame(
    frame: *z.Frame,
    ui: Ui,
    state: *UiState,
    atlas: *const UiSkinAtlas,
    view: LiveWorldView,
) UiAction {
    applyTheme(ui, state, atlas);
    handleShortcuts(frame, ui, state, view);

    const screen_width: f32 = @max(frame.window.widthf(), 320.0);
    const screen_height: f32 = @max(frame.window.heightf(), 240.0);
    var action: UiAction = .none;

    if (state.screen != .worlds) {
        z.userfile.hidePicker();
    }
    if (state.screen != .pause or !view.is_file_ready) {
        z.userfile.hideSave();
    }

    switch (state.screen) {
        .title => action = drawTitleScreen(ui, state, view, screen_width, screen_height),
        .worlds => action = drawWorldsScreen(ui, state, screen_width, screen_height),
        .multiplayer => action = drawMultiplayerScreen(ui, state, view, screen_width, screen_height),
        .settings => action = drawSettingsScreen(ui, state, screen_width, screen_height),
        .in_game => drawInGameHud(ui, state, view, screen_width, screen_height),
        .pause => {
            drawInGameHud(ui, state, view, screen_width, screen_height);
            action = drawPauseModal(ui, state, view, screen_width, screen_height);
        },
        .inventory => {
            drawInGameHud(ui, state, view, screen_width, screen_height);
            drawInventoryModal(ui, state, view, screen_width, screen_height);
        },
        .sign_editor => {
            drawInGameHud(ui, state, view, screen_width, screen_height);
            action = drawSignEditorModal(ui, state, screen_width, screen_height);
        },
        .frame_costs => {
            drawInGameHud(ui, state, view, screen_width, screen_height);
            action = drawFrameCostsPanel(ui, state, view, screen_width, screen_height);
        },
        .dead => {
            action = drawDeathModal(ui, view, screen_width, screen_height);
        },
    }

    // A touch screen has the frame's numbers under the day and the place instead.
    if (state.show_f3_debug and state.screen == .in_game and view.thumbs == null) {
        drawF3DebugHud(ui, state, view);
    }
    if (state.show_f8_skin_inspector) {
        drawF8SkinInspector(ui, state);
    }
    if (state.show_f9_physics and state.screen == .in_game) {
        const phys_action: UiAction = drawF9PhysicsInspector(ui, view, screen_width);
        if (action == .none) {
            action = phys_action;
        }
    }
    drawLiveToasts(ui, state, view);

    return action;
}
