//! Quest, scripted first-hour tutorial, capability gating, and expedition anchor state (`examples/cubyz/quests.zig`).
//!
//! Design invariants (see `src/notes/oft_quest_plan.md`, decisions D1-D6):
//! - Zero mutable module globals; owned directly by `ClientApp.AppState`.
//! - Only ONE active quest/tutorial beat at a time, hidden details, zero checklists or RPG skill trees.
//! - D1=A (Dual-Phase Whisper): each new beat fades in at upper-middle (~4.5 s) then tucks into a single quiet
//!   corner line until completed; post-tutorial sparse expedition beats appear middle-only and fade back to silence.
//! - D3 (Scripted First-Hour Gating): Stage 0 starts empty-handed in a wooded opening behind the clearing with
//!   actions disabled and a single 3D->2D objective marker guiding through the trees into the clearing -> Mountain
//!   Reveal + "OUTFIRST TRAILS" title splash. Subsequent stages quietly activate pickups, recipes, world objects,
//!   and widen the playable zone until Stage 4 opens the entire world.
//! - D5=A (Host-Synced Co-op): compact P2P sync payload (`encodeP2pSync` / `applyP2pSync`) for Channel 1 (`0x66`).
//! - D6=A (Decoupled `GoalAnchor`): resolves to a far distant mountain peak persisted in `quests.bin` (`OFTQ` v1).
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const Crc32 = std.hash.Crc32;
const EnumSet = std.EnumSet;
const bufPrint = std.fmt.bufPrint;
const readInt = std.mem.readInt;
const writeInt = std.mem.writeInt;

const _f32 = zm._f32;
const _f64 = zm._f64;
const assert = zm.assert;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const atan2Rad = zm.atan2Rad;
const pi = zm.pi;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;

pub const archive_magic: [4]u8 = .{ 'O', 'F', 'T', 'Q' };
pub const archive_version: u32 = 1;
const archive_total_bytes: usize = 4 + 4 + 4 + 1 + 1 + 2 + 8 + 4 + 8 + 8 + 8 + 16 + 16 + 16 + 4 + 4;
pub const p2p_sync_bytes: usize = 1 + 1 + 2 + 4 + 8 + 8 + 8 + 16 + 16 + 16 + 4;
pub const no_active_beat: u16 = 0xFFFF;

pub const BeatId = enum(u16) {
    reach_clearing = 0,
    gather_clearing = 1,
    forage_and_pack = 2,
    light_first_fire = 3,
    cook_and_eat = 4,
    first_shelter = 5,
    mark_the_trail = 6,
    set_fish_trap = 7,
    set_rabbit_snare = 8,
    fell_and_crouch = 9,
    toward_far_peak = 10,
    reach_far_peak = 11,

    pub fn fromU16(raw: u16) ?BeatId {
        if (raw == no_active_beat) {
            return null;
        }
        return std.enums.fromInt(BeatId, raw);
    }
};

fn distance2D(a_xy: [2]f64, b_xy: [2]f64) f32 {
    const dx: f64 = a_xy[0] - b_xy[0];
    const dy: f64 = a_xy[1] - b_xy[1];
    return @floatCast(@sqrt(dx * dx + dy * dy));
}

/// Monotonic scripted stages across the first hour. No RPG skill tree or unlock screens -- the stage quietly
/// governs which objects appear or can be picked up, which crafting recipes are shown, and how wide the movement
/// zone is before opening the whole world.
pub const TutorialStage = enum(u8) {
    /// Spawned in a wooded opening behind the clearing: walk and look only, single marker in the clearing.
    forest_opening = 0,
    /// Arrived in clearing -> Mountain Reveal + "OUTFIRST TRAILS" splash; pickup, deadfall, berries, pack wake up.
    clearing_camp = 1,
    /// First dusk/night: firewood, matches, bow drill, cooking, eating, and shelter building come online.
    first_night = 2,
    /// Day 2 valley expansion: trail flags, cairns, fish traps, rabbits + tracks, bark cord, and snares activate.
    valley_trailcraft = 3,
    /// Tutorial complete (~1 hour): full open world, zero zone bounds, all recipes/objects active, sparse goal.
    open_expedition = 4,

    pub fn isOpen(self: TutorialStage) bool {
        return self == .open_expedition;
    }
};

/// Gentle movement boundary during the scripted first hour (soft deceleration/turnback, no abrupt walls).
pub const ZoneBound = union(enum) {
    /// Corridor capsule from Stage 0 forest opening spawn to the trailhead clearing.
    corridor: struct {
        start_xy: [2]f64,
        end_xy: [2]f64,
        half_width_m: f32,
        end_pad_m: f32,
    },
    /// Soft circle centered on the trailhead clearing during Stages 1..3.
    radius: struct {
        center_xy: [2]f64,
        radius_m: f32,
    },
};

/// Result of clamping horizontal walk intent against an active tutorial `ZoneBound`.
pub const ZoneClampResult = struct {
    /// Velocity multiplier for the outward component (1.0 well inside, ramps down to 0.0 at the rim).
    outward_scale: f32 = 1.0,
    /// Unit vector pointing back inward toward the playable zone when outside or inside the feather rim.
    inward_xy: [2]f32 = .{ 0.0, 0.0 },
    /// True if the hiker is pushing against the outer feather rim (for optional quiet whisper).
    near_rim: bool = false,
    /// How many meters beyond the hard rim the hiker is (0.0 when inside; used for gentle pull-back).
    overshoot_m: f32 = 0.0,
};

/// Single source of truth queried by `cubyz.zig`, `backcountry.zig`, `rabbits.zig`, `game_ui.zig`, and
/// `touch_controls.zig`. Creative mode and `.open_expedition` return `Capabilities.allOpen()`.
pub const Capabilities = struct {
    can_sprint: bool,
    can_crouch_sit: bool,
    can_pick_up: bool,
    can_swing_tool: bool,
    can_open_pack: bool,
    can_lay_fire: bool,
    can_cook_eat: bool,
    can_build: bool,
    can_place_flags_cairns: bool,
    can_place_fish_trap: bool,
    can_strip_bark_and_snare: bool,
    show_hotbar: bool,
    show_world_deadfall: bool,
    show_world_berries: bool,
    show_world_rabbits_and_tracks: bool,
    /// 0 = none, 1 = basic wood/fuel, 2 = bow_drill/flags/fish_trap, 3 = all recipes.
    allowed_recipe_tier: u8,
    zone_bound: ?ZoneBound,

    pub fn allOpen() Capabilities {
        return .{
            .can_sprint = true,
            .can_crouch_sit = true,
            .can_pick_up = true,
            .can_swing_tool = true,
            .can_open_pack = true,
            .can_lay_fire = true,
            .can_cook_eat = true,
            .can_build = true,
            .can_place_flags_cairns = true,
            .can_place_fish_trap = true,
            .can_strip_bark_and_snare = true,
            .show_hotbar = true,
            .show_world_deadfall = true,
            .show_world_berries = true,
            .show_world_rabbits_and_tracks = true,
            .allowed_recipe_tier = 3,
            .zone_bound = null,
        };
    }

    pub fn forStage(
        stage: TutorialStage,
        active_beat: ?BeatId,
        forest_spawn_xy: [2]f64,
        clearing_xy: [2]f64,
    ) Capabilities {
        if (stage == .open_expedition) {
            return allOpen();
        }
        return switch (stage) {
            .forest_opening => .{
                .can_sprint = false,
                .can_crouch_sit = false,
                .can_pick_up = false,
                .can_swing_tool = false,
                .can_open_pack = false,
                .can_lay_fire = false,
                .can_cook_eat = false,
                .can_build = false,
                .can_place_flags_cairns = false,
                .can_place_fish_trap = false,
                .can_strip_bark_and_snare = false,
                .show_hotbar = false,
                .show_world_deadfall = false,
                .show_world_berries = false,
                .show_world_rabbits_and_tracks = false,
                .allowed_recipe_tier = 0,
                .zone_bound = .{ .corridor = .{
                    .start_xy = forest_spawn_xy,
                    .end_xy = clearing_xy,
                    .half_width_m = 24.0,
                    .end_pad_m = 20.0,
                } },
            },
            .clearing_camp => blk: {
                const pack_open: bool = active_beat == .forage_and_pack;
                break :blk .{
                    .can_sprint = true,
                    .can_crouch_sit = false,
                    .can_pick_up = true,
                    .can_swing_tool = true,
                    .can_open_pack = pack_open,
                    .can_lay_fire = false,
                    .can_cook_eat = pack_open,
                    .can_build = false,
                    .can_place_flags_cairns = false,
                    .can_place_fish_trap = false,
                    .can_strip_bark_and_snare = false,
                    .show_hotbar = true,
                    .show_world_deadfall = true,
                    .show_world_berries = pack_open,
                    .show_world_rabbits_and_tracks = false,
                    .allowed_recipe_tier = if (pack_open) 1 else 0,
                    .zone_bound = .{ .radius = .{ .center_xy = clearing_xy, .radius_m = 95.0 } },
                };
            },
            .first_night => blk: {
                const shelter_open: bool = active_beat == .first_shelter;
                const cook_open: bool = active_beat == .cook_and_eat or shelter_open;
                break :blk .{
                    .can_sprint = true,
                    .can_crouch_sit = false,
                    .can_pick_up = true,
                    .can_swing_tool = true,
                    .can_open_pack = true,
                    .can_lay_fire = true,
                    .can_cook_eat = cook_open,
                    .can_build = shelter_open,
                    .can_place_flags_cairns = false,
                    .can_place_fish_trap = false,
                    .can_strip_bark_and_snare = false,
                    .show_hotbar = true,
                    .show_world_deadfall = true,
                    .show_world_berries = true,
                    .show_world_rabbits_and_tracks = false,
                    .allowed_recipe_tier = 1,
                    .zone_bound = .{ .radius = .{ .center_xy = clearing_xy, .radius_m = 155.0 } },
                };
            },
            .valley_trailcraft => blk: {
                const snare_open: bool = active_beat == .set_rabbit_snare or active_beat == .fell_and_crouch;
                const fish_open: bool = active_beat == .set_fish_trap or snare_open;
                const crouch_open: bool = active_beat == .fell_and_crouch;
                break :blk .{
                    .can_sprint = true,
                    .can_crouch_sit = crouch_open,
                    .can_pick_up = true,
                    .can_swing_tool = true,
                    .can_open_pack = true,
                    .can_lay_fire = true,
                    .can_cook_eat = true,
                    .can_build = true,
                    .can_place_flags_cairns = true,
                    .can_place_fish_trap = fish_open,
                    .can_strip_bark_and_snare = snare_open,
                    .show_hotbar = true,
                    .show_world_deadfall = true,
                    .show_world_berries = true,
                    .show_world_rabbits_and_tracks = snare_open,
                    .allowed_recipe_tier = if (crouch_open) 3 else 2,
                    .zone_bound = .{ .radius = .{ .center_xy = clearing_xy, .radius_m = 320.0 } },
                };
            },
            .open_expedition => allOpen(),
        };
    }
};

/// Minimal in-world objective marker shown only when a scripted beat guides to a specific spot (e.g. clearing).
pub const ObjectiveMarker = struct {
    world_pos: [3]f64,
    alpha: f32,
};

/// Rare special events / cutscenes triggered by quest milestones. Numeric IDs are persisted in `quests.bin`.
pub const SpecialEventId = enum(u16) {
    none = 0,
    /// Opening clearing arrival: trees open onto lake & mountain + "OUTFIRST TRAILS" title splash.
    clearing_mountain_reveal_splash = 1,
    /// Day 2 dawn in-engine 3D horizon camera glide.
    first_dawn_horizon_pan = 2,
    /// Stage 4 opening: rare pure-Zig MPEG-1 + Ogg Vorbis video clip (graceful in-engine fallback if offline).
    far_peak_vision = 3,
    /// Far high mountain summit arrival video / cutscene.
    summit_arrival = 4,

    pub fn fromU16(raw: u16) SpecialEventId {
        return std.enums.fromInt(SpecialEventId, raw) orelse .none;
    }
};

/// Observed player/world milestones persisted as a 64-bit mask in `quests.bin`.
pub const Fact = enum(u6) {
    arrived_clearing = 0,
    picked_up_item = 1,
    swung_machete = 2,
    opened_pack = 3,
    foraged_berries = 4,
    dropped_firewood = 5,
    lit_fire = 6,
    cooked_food = 7,
    ate_food = 8,
    entered_solid_shelter = 9,
    survived_first_night = 10,
    tied_trail_flag = 11,
    stacked_cairn = 12,
    placed_fish_trap = 13,
    spotted_rabbit_tracks = 14,
    made_bark_cord = 15,
    armed_rabbit_snare = 16,
    felled_tree = 17,
    crafted_recipe = 18,
    welded_cube = 19,
    sighted_far_peak = 20,
    reached_goal_anchor = 21,
};

pub const Facts = EnumSet(Fact);

pub const PromptStyle = enum(u8) {
    /// Dual-Phase Whisper: upper-middle reveal (~4.6 s) -> quiet single corner line until completed.
    tutorial,
    /// Post-tutorial sparse expedition cue: upper-middle reveal only, then fades back into complete silence.
    expedition,
};

pub const BeatPhase = enum(u8) {
    quiet,
    revealing,
    active,
    completing,
};

pub const ContextTrigger = union(enum) {
    immediate,
    first_dusk_or_cold,
    near_fire_or_hungry,
    night_or_cold_or_rain,
    after_first_night,
    near_shallow_water,
    saw_tracks_or_day_two,
    near_goal_m: f32,
};

pub const BeatDef = struct {
    id: BeatId,
    stage: TutorialStage,
    style: PromptStyle,
    desktop_prompt: []const u8,
    touch_prompt: []const u8,
    /// Earliest play time (seconds) before this scripted beat surfaces.
    earliest_play_s: f32,
    /// Mandatory breathing-room silence (seconds) after the previous beat completed.
    quiet_after_prev_s: f32,
    context: ContextTrigger,
    /// Soft fallback time so players never get stuck waiting for rare weather/terrain context (0 = no fallback).
    fallback_play_s: f32 = 0.0,
    done_when: Fact,
    alt_done_when: ?Fact = null,
    on_start_event: SpecialEventId = .none,
    on_complete_event: SpecialEventId = .none,
    /// Camp kit tier granted when this beat begins (0 = none, 1 = machete/compass, 2 = matches/wood/raw food,
    /// 3 = shelter blocks/pickaxe, 4 = trail flags/stones/fish trap).
    grants_kit_tier: u8 = 0,
};

/// Scripted first-hour progression (Stages 0..3) followed by sparse expedition guidance toward `GoalAnchor` (Stage 4).
pub const beat_table = [_]BeatDef{
    .{
        .id = .reach_clearing,
        .stage = .forest_opening,
        .style = .tutorial,
        .desktop_prompt = "Walk toward the clearing (WASD + mouse)",
        .touch_prompt = "Walk toward the clearing (left thumb + right look)",
        .earliest_play_s = 0.0,
        .quiet_after_prev_s = 0.0,
        .context = .immediate,
        .done_when = .arrived_clearing,
        .on_complete_event = .clearing_mountain_reveal_splash,
    },
    .{
        .id = .gather_clearing,
        .stage = .clearing_camp,
        .style = .tutorial,
        .desktop_prompt = "E picks up dry twigs  -  LMB swings your machete",
        .touch_prompt = "TAKE picks up dry twigs  -  HIT swings your machete",
        .earliest_play_s = 12.0,
        .quiet_after_prev_s = 8.0,
        .context = .immediate,
        .done_when = .picked_up_item,
        .alt_done_when = .swung_machete,
        .grants_kit_tier = 1,
    },
    .{
        .id = .forage_and_pack,
        .stage = .clearing_camp,
        .style = .tutorial,
        .desktop_prompt = "E forages berry bushes  -  I opens your pack",
        .touch_prompt = "TAKE forages berry bushes  -  PACK opens your bag",
        .earliest_play_s = 4.0 * 60.0,
        .quiet_after_prev_s = 90.0,
        .context = .immediate,
        .done_when = .foraged_berries,
        .alt_done_when = .opened_pack,
    },
    .{
        .id = .light_first_fire,
        .stage = .first_night,
        .style = .tutorial,
        .desktop_prompt = "RMB drops dry twigs (R flips)  -  strike Match on a twig",
        .touch_prompt = "USE drops dry twigs (tap slot flips)  -  HIT with Match",
        .earliest_play_s = 9.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .first_dusk_or_cold,
        .fallback_play_s = 14.0 * 60.0,
        .done_when = .lit_fire,
        .grants_kit_tier = 2,
    },
    .{
        .id = .cook_and_eat,
        .stage = .first_night,
        .style = .tutorial,
        .desktop_prompt = "Hold Raw Meat near flames to cook  -  Hold RMB to eat",
        .touch_prompt = "Hold Raw Meat near flames to cook  -  Hold USE to eat",
        .earliest_play_s = 13.0 * 60.0,
        .quiet_after_prev_s = 60.0,
        .context = .near_fire_or_hungry,
        .fallback_play_s = 19.0 * 60.0,
        .done_when = .cooked_food,
        .alt_done_when = .ate_food,
    },
    .{
        .id = .first_shelter,
        .stage = .first_night,
        .style = .tutorial,
        .desktop_prompt = "Build a solid roof (RMB) or shelter under an overhang",
        .touch_prompt = "Build a solid roof (USE) or shelter under an overhang",
        .earliest_play_s = 16.0 * 60.0,
        .quiet_after_prev_s = 60.0,
        .context = .night_or_cold_or_rain,
        .fallback_play_s = 23.0 * 60.0,
        .done_when = .entered_solid_shelter,
        .grants_kit_tier = 3,
    },
    .{
        .id = .mark_the_trail,
        .stage = .valley_trailcraft,
        .style = .tutorial,
        .desktop_prompt = "Hold RMB on a trunk to tie a Trail Flag (R changes color)",
        .touch_prompt = "Hold USE on a trunk for a Trail Flag (tap slot: color)",
        .earliest_play_s = 24.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .after_first_night,
        .fallback_play_s = 30.0 * 60.0,
        .done_when = .tied_trail_flag,
        .alt_done_when = .stacked_cairn,
        .on_start_event = .first_dawn_horizon_pan,
        .grants_kit_tier = 4,
    },
    .{
        .id = .set_fish_trap,
        .stage = .valley_trailcraft,
        .style = .tutorial,
        .desktop_prompt = "Hold RMB in shallow stream water to set a Fish Trap",
        .touch_prompt = "Hold USE in shallow stream water for a Fish Trap",
        .earliest_play_s = 32.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .near_shallow_water,
        .fallback_play_s = 39.0 * 60.0,
        .done_when = .placed_fish_trap,
    },
    .{
        .id = .set_rabbit_snare,
        .stage = .valley_trailcraft,
        .style = .tutorial,
        .desktop_prompt = "Follow tracks  -  Hold RMB on trunk for bark, 2 twigs, Hold RMB",
        .touch_prompt = "Follow tracks  -  Hold USE on trunk for bark, 2 twigs, Hold USE",
        .earliest_play_s = 40.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .saw_tracks_or_day_two,
        .fallback_play_s = 47.0 * 60.0,
        .done_when = .armed_rabbit_snare,
    },
    .{
        .id = .fell_and_crouch,
        .stage = .valley_trailcraft,
        .style = .tutorial,
        .desktop_prompt = "Chop a dead trunk for dry logs  -  C crouches or sits",
        .touch_prompt = "Chop a dead trunk for dry logs  -  PACK crafts gear",
        .earliest_play_s = 48.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .immediate,
        .fallback_play_s = 54.0 * 60.0,
        .done_when = .felled_tree,
        .alt_done_when = .crafted_recipe,
    },
    .{
        .id = .toward_far_peak,
        .stage = .open_expedition,
        .style = .expedition,
        .desktop_prompt = "Far to the {s}, a higher peak rises above the clouds.",
        .touch_prompt = "Far to the {s}, a higher peak rises above the clouds.",
        .earliest_play_s = 56.0 * 60.0,
        .quiet_after_prev_s = 120.0,
        .context = .immediate,
        .done_when = .sighted_far_peak,
        .on_start_event = .far_peak_vision,
    },
    .{
        .id = .reach_far_peak,
        .stage = .open_expedition,
        .style = .expedition,
        .desktop_prompt = "The far summit lies ahead.",
        .touch_prompt = "The far summit lies ahead.",
        .earliest_play_s = 58.0 * 60.0,
        .quiet_after_prev_s = 60.0,
        .context = .{ .near_goal_m = 650.0 },
        .done_when = .reached_goal_anchor,
        .on_complete_event = .summit_arrival,
    },
};

pub fn beatDef(id: BeatId) *const BeatDef {
    return &beat_table[@backingInt(id)];
}

/// Decoupled destination for the sparse long-horizon expedition goal (D6=A).
pub const GoalAnchor = struct {
    pos_xy: [2]f64 = .{ 0.0, 0.0 },
    summit_z: f32 = 120.0,
    arrive_radius_m: f32 = 42.0,
    valid: bool = false,

    pub fn horizontalDistanceM(self: *const GoalAnchor, pos_xy: [2]f64) f32 {
        const dx: f64 = self.pos_xy[0] - pos_xy[0];
        const dy: f64 = self.pos_xy[1] - pos_xy[1];
        return @floatCast(@sqrt(dx * dx + dy * dy));
    }

    /// 8-way cardinal bearing in `voxel.zig` coordinates (+Y = North, +X = East).
    pub fn cardinalDirectionFrom(self: *const GoalAnchor, from_xy: [2]f64) []const u8 {
        const dx: f32 = @floatCast(self.pos_xy[0] - from_xy[0]);
        const dy: f32 = @floatCast(self.pos_xy[1] - from_xy[1]);
        const yaw_rad: f32 = atan2Rad(dx, dy);
        const full_turn: f32 = 2.0 * pi;
        var norm_rad: f32 = @mod(yaw_rad, full_turn);
        if (norm_rad < 0.0) {
            norm_rad += full_turn;
        }
        const octant: usize = @floor(@mod((norm_rad + pi / 8.0) / (pi / 4.0), 8.0));
        const names = [_][]const u8{
            "north",
            "north-east",
            "east",
            "south-east",
            "south",
            "south-west",
            "west",
            "north-west",
        };
        return names[octant];
    }
};

/// World snapshot fed into `QuestState.step` at ~4 Hz.
pub const WorldSample = struct {
    player_pos: [3]f64 = .{ 0.0, 0.0, 0.0 },
    day_number: u32 = 0,
    is_golden_hour: bool = false,
    is_night: bool = false,
    is_raining: bool = false,
    is_cold: bool = false,
    is_hungry: bool = false,
    has_lit_fire_near: bool = false,
    is_near_shallow_water: bool = false,
    sees_rabbit_tracks: bool = false,
    is_creative: bool = false,
    cutscene_active: bool = false,
    is_co_op_guest: bool = false,
};

/// What `QuestState.step` emits to `cubyz.zig` on each tick.
pub const StepOutcome = struct {
    trigger_event: SpecialEventId = .none,
    stage_changed: bool = false,
    grant_kit_tier: u8 = 0,
    sync_needed: bool = false,
};

/// Render-ready single-line prompt output for `game_ui.zig` (D1=A Dual-Phase Whisper).
pub const DisplayPrompt = union(enum) {
    none,
    /// Brief upper-middle reveal (y ~ 22% screen height, 0.5 s in, 3.5 s hold, 0.6 s out).
    middle_reveal: struct {
        text: []const u8,
        alpha: f32,
        is_expedition: bool,
    },
    /// Settled quiet single-line corner cue (tutorial beats only; expedition beats stay silent after reveal).
    corner_whisper: struct {
        text: []const u8,
        alpha: f32,
    },
};

/// Timing constants for the Dual-Phase Whisper (D1=A).
const reveal_fade_in_s: f32 = 0.50;
const reveal_hold_s: f32 = 3.50;
const reveal_fade_out_s: f32 = 0.60;
const reveal_total_s: f32 = reveal_fade_in_s + reveal_hold_s + reveal_fade_out_s;
const complete_fade_s: f32 = 0.70;
const zone_feather_m: f32 = 12.0;

pub const QuestState = struct {
    hints_enabled: bool = true,
    stage: TutorialStage = .open_expedition,
    active_beat: ?BeatId = null,
    phase: BeatPhase = .quiet,
    phase_s: f32 = 0.0,
    play_time_s: f64 = 0.0,
    quiet_timer_s: f32 = 0.0,
    facts: Facts = .empty,
    completed_beats_mask: u64 = 0,
    seen_events_mask: u64 = 0,
    granted_kit_tier: u8 = 0,
    was_night_before: bool = false,
    forest_spawn_xy: [2]f64 = .{ 0.0, 0.0 },
    clearing_xy: [2]f64 = .{ 0.0, 0.0 },
    clearing_z: f32 = 0.0,
    clearing_radius_m: f32 = 16.0,
    goal_anchor: GoalAnchor = .{},
    last_completed_beat: ?BeatId = null,

    /// Brand-new Survival world: starts in Stage 0 (wooded opening behind the clearing).
    pub fn initNewTutorial(
        forest_spawn_xy: [2]f64,
        clearing_xy: [2]f64,
        clearing_z: f32,
        clearing_radius_m: f32,
        goal: GoalAnchor,
    ) QuestState {
        return .{
            .hints_enabled = true,
            .stage = .forest_opening,
            .active_beat = null,
            .phase = .quiet,
            .phase_s = 0.0,
            .play_time_s = 0.0,
            .quiet_timer_s = 0.4,
            .forest_spawn_xy = forest_spawn_xy,
            .clearing_xy = clearing_xy,
            .clearing_z = clearing_z,
            .clearing_radius_m = clearing_radius_m,
            .goal_anchor = goal,
        };
    }

    /// Creative worlds and pre-existing saves without `quests.bin` start fully open with zero gating.
    pub fn initOpenWorld(clearing_xy: [2]f64, goal: GoalAnchor) QuestState {
        return .{
            .hints_enabled = true,
            .stage = .open_expedition,
            .active_beat = null,
            .phase = .quiet,
            .granted_kit_tier = 4,
            .forest_spawn_xy = clearing_xy,
            .clearing_xy = clearing_xy,
            .goal_anchor = goal,
        };
    }

    pub fn capabilities(self: *const QuestState, is_creative: bool) Capabilities {
        if (is_creative or self.stage == .open_expedition) {
            return Capabilities.allOpen();
        }
        return Capabilities.forStage(self.stage, self.active_beat, self.forest_spawn_xy, self.clearing_xy);
    }

    pub fn noteFact(self: *QuestState, fact: Fact) bool {
        if (self.facts.contains(fact)) {
            return false;
        }
        self.facts.insert(fact);
        return true;
    }

    pub fn isBeatCompleted(self: *const QuestState, id: BeatId) bool {
        return (self.completed_beats_mask & (@as(u64, 1) << @intCast(@backingInt(id)))) != 0;
    }

    fn markBeatCompleted(self: *QuestState, id: BeatId) void {
        self.completed_beats_mask |= (@as(u64, 1) << @intCast(@backingInt(id)));
    }

    pub fn hasSeenEvent(self: *const QuestState, event: SpecialEventId) bool {
        const bit: u16 = @backingInt(event);
        if (bit == 0 or bit >= 64) {
            return true;
        }
        return (self.seen_events_mask & (@as(u64, 1) << @intCast(bit))) != 0;
    }

    pub fn markEventSeen(self: *QuestState, event: SpecialEventId) void {
        const bit: u16 = @backingInt(event);
        if (bit == 0 or bit >= 64) {
            return;
        }
        self.seen_events_mask |= (@as(u64, 1) << @intCast(bit));
    }

    fn beatSatisfied(self: *const QuestState, def: *const BeatDef) bool {
        if (self.facts.contains(def.done_when)) {
            return true;
        }
        if (def.alt_done_when) |alt| {
            return self.facts.contains(alt);
        }
        return false;
    }

    fn contextMatches(
        self: *const QuestState,
        def: *const BeatDef,
        sample: WorldSample,
    ) bool {
        return switch (def.context) {
            .immediate => true,
            .first_dusk_or_cold => sample.is_golden_hour or sample.is_night or sample.is_cold,
            .near_fire_or_hungry => sample.has_lit_fire_near or sample.is_hungry,
            .night_or_cold_or_rain => sample.is_night or sample.is_cold or sample.is_raining,
            .after_first_night => self.facts.contains(.survived_first_night) or sample.day_number >= 1,
            .near_shallow_water => sample.is_near_shallow_water,
            .saw_tracks_or_day_two => sample.sees_rabbit_tracks or sample.day_number >= 1,
            .near_goal_m => |dist_limit| self.goal_anchor.valid and
                self.goal_anchor.horizontalDistanceM(.{ sample.player_pos[0], sample.player_pos[1] }) <= dist_limit,
        };
    }

    /// Advance the scripted quest state machine by `elapsed_s` real play seconds.
    pub fn step(self: *QuestState, sample: WorldSample, elapsed_s: f32) StepOutcome {
        var outcome: StepOutcome = .{};
        if (elapsed_s <= 0.0 or sample.cutscene_active) {
            return outcome;
        }
        if (sample.is_creative) {
            self.stage = .open_expedition;
            self.active_beat = null;
            self.phase = .quiet;
            return outcome;
        }

        // Spatial facts observed passively from player position and day cycle.
        const player_xy: [2]f64 = .{ sample.player_pos[0], sample.player_pos[1] };
        const dist_clearing_m: f32 = distance2D(player_xy, self.clearing_xy);
        if (self.stage == .forest_opening and dist_clearing_m <= @max(self.clearing_radius_m, 14.0)) {
            _ = self.noteFact(.arrived_clearing);
        }
        if (self.was_night_before and !sample.is_night) {
            _ = self.noteFact(.survived_first_night);
        }
        self.was_night_before = sample.is_night;
        if (sample.sees_rabbit_tracks) {
            _ = self.noteFact(.spotted_rabbit_tracks);
        }
        if (self.goal_anchor.valid and self.stage == .open_expedition) {
            const dist_goal_m: f32 = self.goal_anchor.horizontalDistanceM(player_xy);
            if (dist_goal_m <= 650.0) {
                _ = self.noteFact(.sighted_far_peak);
            }
            const at_summit_height: bool = sample.player_pos[2] >= _f64(self.goal_anchor.summit_z) - 18.0;
            if (dist_goal_m <= self.goal_anchor.arrive_radius_m and at_summit_height) {
                _ = self.noteFact(.reached_goal_anchor);
            }
        }

        // Co-op guests advance their visual phase timer smoothly, while host drives stage/beat authority (D5=A).
        if (sample.is_co_op_guest) {
            self.advanceDisplayPhase(elapsed_s);
            return outcome;
        }

        self.play_time_s += _f64(elapsed_s);
        self.quiet_timer_s = @max(0.0, self.quiet_timer_s - elapsed_s);
        self.advanceDisplayPhase(elapsed_s);

        // Check active beat completion.
        if (self.active_beat) |active_id| {
            const def: *const BeatDef = beatDef(active_id);
            if (self.beatSatisfied(def)) {
                self.markBeatCompleted(active_id);
                self.last_completed_beat = active_id;
                self.active_beat = null;
                self.phase = .completing;
                self.phase_s = 0.0;
                self.quiet_timer_s = 2.0;
                outcome.sync_needed = true;
                if (active_id == .reach_clearing and self.stage == .forest_opening) {
                    self.stage = .clearing_camp;
                    outcome.stage_changed = true;
                }
                if (def.on_complete_event != .none and !self.hasSeenEvent(def.on_complete_event)) {
                    self.markEventSeen(def.on_complete_event);
                    outcome.trigger_event = def.on_complete_event;
                }
                return outcome;
            }
            // Expedition-style hints finish their visual reveal and rest quietly while awaiting arrival.
            return outcome;
        }

        // Schedule next eligible beat once quiet breathing room has elapsed.
        if (self.phase != .quiet or self.quiet_timer_s > 0.0) {
            return outcome;
        }
        const play_f32: f32 = @floatCast(self.play_time_s);
        for (&beat_table) |*def| {
            if (self.isBeatCompleted(def.id)) {
                continue;
            }
            // Retroactively skip beats whose fact was already achieved (once their stage is reachable).
            if (self.beatSatisfied(def)) {
                self.markBeatCompleted(def.id);
                if (@backingInt(def.stage) > @backingInt(self.stage)) {
                    self.stage = def.stage;
                    outcome.stage_changed = true;
                }
                if (def.grants_kit_tier > self.granted_kit_tier) {
                    self.granted_kit_tier = def.grants_kit_tier;
                    outcome.grant_kit_tier = def.grants_kit_tier;
                }
                outcome.sync_needed = true;
                if (def.on_complete_event != .none and !self.hasSeenEvent(def.on_complete_event)) {
                    self.markEventSeen(def.on_complete_event);
                    outcome.trigger_event = def.on_complete_event;
                    return outcome;
                }
                continue;
            }

            const time_ready: bool = play_f32 >= def.earliest_play_s;
            const context_ok: bool = self.contextMatches(def, sample);
            const fallback_ok: bool = def.fallback_play_s > 0.0 and play_f32 >= def.fallback_play_s;
            if (!time_ready or (!context_ok and !fallback_ok)) {
                // Strictly one scripted beat in order: wait for this beat before considering later stages.
                break;
            }

            if (@backingInt(def.stage) > @backingInt(self.stage)) {
                self.stage = def.stage;
                outcome.stage_changed = true;
            }
            if (def.grants_kit_tier > self.granted_kit_tier) {
                self.granted_kit_tier = def.grants_kit_tier;
                outcome.grant_kit_tier = def.grants_kit_tier;
            }
            self.active_beat = def.id;
            self.phase = .revealing;
            self.phase_s = 0.0;
            self.quiet_timer_s = def.quiet_after_prev_s;
            outcome.sync_needed = true;
            if (def.on_start_event != .none and !self.hasSeenEvent(def.on_start_event)) {
                self.markEventSeen(def.on_start_event);
                outcome.trigger_event = def.on_start_event;
            }
            break;
        }
        return outcome;
    }

    fn advanceDisplayPhase(self: *QuestState, elapsed_s: f32) void {
        self.phase_s += elapsed_s;
        switch (self.phase) {
            .quiet => {},
            .revealing => {
                if (self.phase_s >= reveal_total_s) {
                    self.phase = .active;
                    self.phase_s = 0.0;
                }
            },
            .active => {},
            .completing => {
                if (self.phase_s >= complete_fade_s) {
                    self.phase = .quiet;
                    self.phase_s = 0.0;
                    self.last_completed_beat = null;
                }
            },
        }
    }

    /// Compute the active Dual-Phase Whisper prompt (D1=A), or `.none` when quiet/hushed.
    pub fn displayPrompt(
        self: *const QuestState,
        player_xy: [2]f64,
        is_touch: bool,
        is_creative: bool,
        out_buf: []u8,
    ) DisplayPrompt {
        if (!self.hints_enabled or is_creative) {
            return .none;
        }
        if (self.phase == .completing) {
            const done_id: BeatId = self.last_completed_beat orelse return .none;
            const def: *const BeatDef = beatDef(done_id);
            if (def.style == .expedition) {
                return .none;
            }
            const text: []const u8 = self.formatBeatText(def, player_xy, is_touch, out_buf);
            const alpha: f32 = clamp01(1.0 - self.phase_s / complete_fade_s) * 0.78;
            return .{ .corner_whisper = .{ .text = text, .alpha = alpha } };
        }
        const active_id: BeatId = self.active_beat orelse return .none;
        const def: *const BeatDef = beatDef(active_id);
        const text: []const u8 = self.formatBeatText(def, player_xy, is_touch, out_buf);

        return switch (self.phase) {
            .quiet => .none,
            .revealing => blk: {
                const alpha: f32 = if (self.phase_s < reveal_fade_in_s)
                    clamp01(self.phase_s / reveal_fade_in_s)
                else if (self.phase_s < reveal_fade_in_s + reveal_hold_s)
                    1.0
                else
                    clamp01(1.0 - (self.phase_s - reveal_fade_in_s - reveal_hold_s) / reveal_fade_out_s);
                break :blk .{ .middle_reveal = .{
                    .text = text,
                    .alpha = alpha,
                    .is_expedition = def.style == .expedition,
                } };
            },
            .active => blk: {
                // D1=A: sparse expedition hints fade into complete silence after middle reveal.
                if (def.style == .expedition) {
                    break :blk .none;
                }
                const fade_in: f32 = clamp01(self.phase_s / 0.45);
                break :blk .{ .corner_whisper = .{ .text = text, .alpha = 0.80 * fade_in } };
            },
            .completing => .none,
        };
    }

    fn formatBeatText(
        self: *const QuestState,
        def: *const BeatDef,
        player_xy: [2]f64,
        is_touch: bool,
        out_buf: []u8,
    ) []const u8 {
        const raw: []const u8 = if (is_touch) def.touch_prompt else def.desktop_prompt;
        if (def.id == .toward_far_peak and self.goal_anchor.valid) {
            const bearing: []const u8 = self.goal_anchor.cardinalDirectionFrom(player_xy);
            return bufPrint(out_buf, "Far to the {s}, a higher peak rises above the clouds.", .{bearing}) catch
                "Far away, a higher peak rises above the clouds.";
        }
        return raw;
    }

    /// Return the active 3D->2D in-world objective marker (Stage 0 clearing arrival only).
    pub fn objectiveMarker(
        self: *const QuestState,
        player_pos: [3]f64,
        is_creative: bool,
    ) ?ObjectiveMarker {
        if (is_creative or self.stage != .forest_opening) {
            return null;
        }
        const dist_m: f32 = distance2D(.{ player_pos[0], player_pos[1] }, self.clearing_xy);
        const fade_start_m: f32 = @max(self.clearing_radius_m, 14.0);
        const alpha: f32 = clamp01((dist_m - fade_start_m * 0.65) / 10.0);
        if (alpha <= 0.02) {
            return null;
        }
        return .{
            .world_pos = .{ self.clearing_xy[0], self.clearing_xy[1], _f64(self.clearing_z) + 2.2 },
            .alpha = alpha,
        };
    }

    /// Encode `quests.bin` (`OFTQ` v1 + trailing CRC32) for `.cubyzsave`.
    pub fn encodeQuestsBin(self: *const QuestState, allocator: Allocator) Allocator.Error![]u8 {
        const buf: []u8 = try allocator.alloc(u8, archive_total_bytes);
        var off: usize = 0;
        @memcpy(buf[off .. off + 4], &archive_magic);
        off += 4;
        writeInt(u32, buf[off..][0..4], archive_version, .little);
        off += 4;
        const flags: u32 = @as(u32, @intFromBool(self.hints_enabled)) |
            (@as(u32, @intFromBool(self.goal_anchor.valid)) << 1) |
            (@as(u32, @intFromBool(self.was_night_before)) << 2);
        writeInt(u32, buf[off..][0..4], flags, .little);
        off += 4;
        buf[off] = @backingInt(self.stage);
        off += 1;
        buf[off] = self.granted_kit_tier;
        off += 1;
        const beat_raw: u16 = if (self.active_beat) |id| @backingInt(id) else no_active_beat;
        writeInt(u16, buf[off..][0..2], beat_raw, .little);
        off += 2;
        writeInt(u64, buf[off..][0..8], @bitCast(self.play_time_s), .little);
        off += 8;
        writeInt(u32, buf[off..][0..4], @bitCast(self.quiet_timer_s), .little);
        off += 4;
        writeInt(u64, buf[off..][0..8], self.facts.bits.mask, .little);
        off += 8;
        writeInt(u64, buf[off..][0..8], self.completed_beats_mask, .little);
        off += 8;
        writeInt(u64, buf[off..][0..8], self.seen_events_mask, .little);
        off += 8;
        inline for (0..2) |axis| {
            writeInt(u64, buf[off..][0..8], @bitCast(self.forest_spawn_xy[axis]), .little);
            off += 8;
        }
        inline for (0..2) |axis| {
            writeInt(u64, buf[off..][0..8], @bitCast(self.clearing_xy[axis]), .little);
            off += 8;
        }
        inline for (0..2) |axis| {
            writeInt(u64, buf[off..][0..8], @bitCast(self.goal_anchor.pos_xy[axis]), .little);
            off += 8;
        }
        writeInt(u32, buf[off..][0..4], @bitCast(self.goal_anchor.summit_z), .little);
        off += 4;
        const crc: u32 = Crc32.hash(buf[0..off]);
        writeInt(u32, buf[off..][0..4], crc, .little);
        off += 4;
        assert(off == archive_total_bytes, @src());
        return buf;
    }

    /// Decode `quests.bin` (`OFTQ` v1) verifying magic, version, length, and CRC32.
    pub fn decodeQuestsBin(raw: []const u8) error{ InvalidFormat, BadChecksum, UnsupportedVersion }!QuestState {
        if (raw.len != archive_total_bytes or !eql(u8, raw[0..4], &archive_magic)) {
            return error.InvalidFormat;
        }
        const payload_end: usize = raw.len - 4;
        const expected_crc: u32 = readInt(u32, raw[payload_end..][0..4], .little);
        if (Crc32.hash(raw[0..payload_end]) != expected_crc) {
            return error.BadChecksum;
        }
        var off: usize = 4;
        const version: u32 = readInt(u32, raw[off..][0..4], .little);
        off += 4;
        if (version != archive_version) {
            return error.UnsupportedVersion;
        }
        const flags: u32 = readInt(u32, raw[off..][0..4], .little);
        off += 4;
        const stage_raw: u8 = raw[off];
        off += 1;
        const stage: TutorialStage = std.enums.fromInt(TutorialStage, stage_raw) orelse return error.InvalidFormat;
        const granted_kit_tier: u8 = raw[off];
        off += 1;
        const beat_raw: u16 = readInt(u16, raw[off..][0..2], .little);
        off += 2;
        const active_beat: ?BeatId = BeatId.fromU16(beat_raw);
        const play_time_s: f64 = @bitCast(readInt(u64, raw[off..][0..8], .little));
        off += 8;
        const quiet_timer_s: f32 = @bitCast(readInt(u32, raw[off..][0..4], .little));
        off += 4;
        const facts_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;
        const completed_beats_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;
        const seen_events_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;
        var forest_spawn_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            forest_spawn_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        var clearing_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            clearing_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        var goal_pos_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            goal_pos_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        const summit_z: f32 = @bitCast(readInt(u32, raw[off..][0..4], .little));

        var state: QuestState = .{
            .hints_enabled = (flags & 1) != 0,
            .stage = stage,
            .active_beat = active_beat,
            .phase = if (active_beat != null) .active else .quiet,
            .phase_s = if (active_beat != null) 1.0 else 0.0,
            .play_time_s = play_time_s,
            .quiet_timer_s = quiet_timer_s,
            .completed_beats_mask = completed_beats_mask,
            .seen_events_mask = seen_events_mask,
            .granted_kit_tier = granted_kit_tier,
            .was_night_before = (flags & 4) != 0,
            .forest_spawn_xy = forest_spawn_xy,
            .clearing_xy = clearing_xy,
            .goal_anchor = .{
                .pos_xy = goal_pos_xy,
                .summit_z = summit_z,
                .valid = (flags & 2) != 0,
            },
        };
        state.facts.bits.mask = @truncate(facts_mask);
        return state;
    }

    /// Compact host -> guest P2P sync wire payload (D5=A, Channel 1 `quest_sync = 0x66`).
    pub fn encodeP2pSync(
        self: *const QuestState,
        pending_event: SpecialEventId,
        out_buf: []u8,
    ) error{BufferTooSmall}![]u8 {
        if (out_buf.len < p2p_sync_bytes) {
            return error.BufferTooSmall;
        }
        var off: usize = 0;
        out_buf[off] = @backingInt(self.stage);
        off += 1;
        out_buf[off] = self.granted_kit_tier | (if (self.goal_anchor.valid) @as(u8, 0x80) else 0);
        off += 1;
        const beat_raw: u16 = if (self.active_beat) |id| @backingInt(id) else no_active_beat;
        writeInt(u16, out_buf[off..][0..2], beat_raw, .little);
        off += 2;
        writeInt(u32, out_buf[off..][0..4], @backingInt(pending_event), .little);
        off += 4;
        writeInt(u64, out_buf[off..][0..8], self.facts.bits.mask, .little);
        off += 8;
        writeInt(u64, out_buf[off..][0..8], self.completed_beats_mask, .little);
        off += 8;
        writeInt(u64, out_buf[off..][0..8], self.seen_events_mask, .little);
        off += 8;
        inline for (0..2) |axis| {
            writeInt(u64, out_buf[off..][0..8], @bitCast(self.forest_spawn_xy[axis]), .little);
            off += 8;
        }
        inline for (0..2) |axis| {
            writeInt(u64, out_buf[off..][0..8], @bitCast(self.clearing_xy[axis]), .little);
            off += 8;
        }
        inline for (0..2) |axis| {
            writeInt(u64, out_buf[off..][0..8], @bitCast(self.goal_anchor.pos_xy[axis]), .little);
            off += 8;
        }
        writeInt(u32, out_buf[off..][0..4], @bitCast(self.goal_anchor.summit_z), .little);
        off += 4;
        assert(off == p2p_sync_bytes, @src());
        return out_buf[0..off];
    }

    /// Apply a host P2P sync snapshot on a guest client; returns any rare cutscene/event to start locally.
    pub fn applyP2pSync(self: *QuestState, raw: []const u8) error{InvalidFormat}!StepOutcome {
        if (raw.len < p2p_sync_bytes) {
            return error.InvalidFormat;
        }
        var off: usize = 0;
        const stage: TutorialStage = std.enums.fromInt(TutorialStage, raw[off]) orelse return error.InvalidFormat;
        off += 1;
        const tier_and_valid: u8 = raw[off];
        off += 1;
        const beat_raw: u16 = readInt(u16, raw[off..][0..2], .little);
        off += 2;
        const event_raw: u32 = readInt(u32, raw[off..][0..4], .little);
        off += 4;
        const facts_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;
        const completed_beats_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;
        const seen_events_mask: u64 = readInt(u64, raw[off..][0..8], .little);
        off += 8;

        var forest_spawn_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            forest_spawn_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        var clearing_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            clearing_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        var goal_pos_xy: [2]f64 = undefined;
        inline for (0..2) |axis| {
            goal_pos_xy[axis] = @bitCast(readInt(u64, raw[off..][0..8], .little));
            off += 8;
        }
        const summit_z: f32 = @bitCast(readInt(u32, raw[off..][0..4], .little));

        const prev_stage: TutorialStage = self.stage;
        const prev_beat: ?BeatId = self.active_beat;
        const prev_kit: u8 = self.granted_kit_tier;
        const next_beat: ?BeatId = BeatId.fromU16(beat_raw);
        const next_kit: u8 = tier_and_valid & 0x7F;

        self.stage = stage;
        self.active_beat = next_beat;
        self.facts.bits.mask = @truncate(facts_mask);
        self.completed_beats_mask = completed_beats_mask;
        self.forest_spawn_xy = forest_spawn_xy;
        self.clearing_xy = clearing_xy;
        self.goal_anchor = .{
            .pos_xy = goal_pos_xy,
            .summit_z = summit_z,
            .valid = (tier_and_valid & 0x80) != 0,
        };
        if (next_beat != prev_beat) {
            self.phase = if (next_beat != null) .revealing else .quiet;
            self.phase_s = 0.0;
        }

        var outcome: StepOutcome = .{
            .stage_changed = stage != prev_stage,
            .grant_kit_tier = if (next_kit > prev_kit) next_kit else 0,
        };
        if (next_kit > self.granted_kit_tier) {
            self.granted_kit_tier = next_kit;
        }
        const pending_event: SpecialEventId = .fromU16(@truncate(event_raw));
        if (pending_event != .none and !self.hasSeenEvent(pending_event)) {
            self.markEventSeen(pending_event);
            outcome.trigger_event = pending_event;
        }
        self.seen_events_mask |= seen_events_mask;
        return outcome;
    }
};

/// Evaluate soft tutorial movement boundary at `pos_xy` for horizontal move direction `move_dir_xy`.
/// Returns `outward_scale` smoothly ramping from 1.0 to 0.0 across the outer 12 m feather rim.
pub fn evaluateZoneClamp(
    bound: ZoneBound,
    pos_xy: [2]f64,
    move_dir_xy: [2]f32,
) ZoneClampResult {
    var nearest_axis_xy: [2]f64 = undefined;
    var limit_m: f32 = 0.0;
    switch (bound) {
        .radius => |circle| {
            nearest_axis_xy = circle.center_xy;
            limit_m = circle.radius_m;
        },
        .corridor => |cap| {
            const seg_x: f64 = cap.end_xy[0] - cap.start_xy[0];
            const seg_y: f64 = cap.end_xy[1] - cap.start_xy[1];
            const seg_len_sq: f64 = seg_x * seg_x + seg_y * seg_y;
            var t: f64 = 0.0;
            if (seg_len_sq > 1e-6) {
                const seg_len: f64 = @sqrt(seg_len_sq);
                const pad_t: f64 = _f64(cap.end_pad_m) / seg_len;
                const proj: f64 = ((pos_xy[0] - cap.start_xy[0]) * seg_x +
                    (pos_xy[1] - cap.start_xy[1]) * seg_y) / seg_len_sq;
                t = clamp(proj, -pad_t * 0.5, 1.0 + pad_t);
            }
            nearest_axis_xy = .{ cap.start_xy[0] + seg_x * t, cap.start_xy[1] + seg_y * t };
            limit_m = cap.half_width_m;
        },
    }

    const out_x: f32 = @floatCast(pos_xy[0] - nearest_axis_xy[0]);
    const out_y: f32 = @floatCast(pos_xy[1] - nearest_axis_xy[1]);
    const dist_m: f32 = @sqrt(out_x * out_x + out_y * out_y);
    const soft_start_m: f32 = @max(0.0, limit_m - zone_feather_m);
    if (dist_m <= soft_start_m or dist_m < 1e-4) {
        return .{};
    }

    const inv_dist: f32 = 1.0 / dist_m;
    const out_dir: [2]f32 = .{ out_x * inv_dist, out_y * inv_dist };
    const inward_dir: [2]f32 = .{ -out_dir[0], -out_dir[1] };
    const outward_dot: f32 = move_dir_xy[0] * out_dir[0] + move_dir_xy[1] * out_dir[1];
    const rim_frac: f32 = clamp01((dist_m - soft_start_m) / zone_feather_m);
    const scale: f32 = if (outward_dot > 0.0) 1.0 - rim_frac else 1.0;

    return .{
        .outward_scale = scale,
        .inward_xy = inward_dir,
        .near_rim = outward_dot > 0.1 and rim_frac > 0.45,
        .overshoot_m = @max(0.0, dist_m - limit_m),
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "Stage 0 starts locked in forest corridor and arriving in clearing splashes title and unlocks Stage 1" {
    var qs: QuestState = .initNewTutorial(
        .{ 0.0, 50.0 },
        .{ 0.0, 0.0 },
        12.0,
        16.0,
        .{ .pos_xy = .{ 1500.0, 1500.0 }, .summit_z = 148.0, .valid = true },
    );

    const caps0: Capabilities = qs.capabilities(false);
    try expect(!caps0.show_hotbar);
    try expect(!caps0.can_pick_up);
    try expect(!caps0.show_world_rabbits_and_tracks);
    try expect(caps0.zone_bound != null);
    try expect(qs.objectiveMarker(.{ 0.0, 50.0, 12.0 }, false) != null);

    // Step past initial 0.4 s quiet timer to reveal the opening forest prompt.
    const r0: StepOutcome = qs.step(.{ .player_pos = .{ 0.0, 50.0, 12.0 } }, 0.5);
    try expectEqual(SpecialEventId.none, r0.trigger_event);
    try expectEqual(BeatId.reach_clearing, qs.active_beat.?);

    var buf: [128]u8 = undefined;
    const p_desktop: DisplayPrompt = qs.displayPrompt(.{ 0.0, 50.0 }, false, false, &buf);
    try expect(p_desktop == .middle_reveal);
    try expectEqualStrings("Walk toward the clearing (WASD + mouse)", p_desktop.middle_reveal.text);

    // Walk into the clearing -> Stage 1 + Mountain Reveal title splash!
    const r1: StepOutcome = qs.step(.{ .player_pos = .{ 0.0, 6.0, 12.0 } }, 0.25);
    try expect(r1.stage_changed);
    try expectEqual(TutorialStage.clearing_camp, qs.stage);
    try expectEqual(SpecialEventId.clearing_mountain_reveal_splash, r1.trigger_event);
    try expect(qs.objectiveMarker(.{ 0.0, 6.0, 12.0 }, false) == null);
    try expect(qs.capabilities(false).show_hotbar);
    try expect(qs.capabilities(false).can_pick_up);
}

test "first-hour scripted progression unfolds across 60 minutes with one beat at a time and Dual-Phase Whisper" {
    for ([_]f32{ 1.0 / 60.0, 0.25 }) |step_dt| {
        var qs: QuestState = .initNewTutorial(
            .{ 0.0, 50.0 },
            .{ 0.0, 0.0 },
            12.0,
            16.0,
            .{ .pos_xy = .{ 0.0, 2200.0 }, .summit_z = 160.0, .valid = true },
        );
        var buf: [128]u8 = undefined;
        var seen_clearing_splash: bool = false;
        var seen_dawn_pan: bool = false;
        var seen_far_vision: bool = false;
        var seen_summit: bool = false;

        // Simulate 65 minutes of play stepping at `step_dt`.
        const total_steps: usize = @trunc(65.0 * 60.0 / step_dt);
        for (0..total_steps) |tick| {
            const now_min: f32 = _f32(tick) * step_dt / 60.0;
            const in_clearing: bool = now_min >= 0.5;
            const is_night: bool = now_min >= 18.0 and now_min < 23.0;
            const is_golden: bool = now_min >= 12.0 and now_min < 18.0;
            const pos: [3]f64 = if (now_min >= 62.0)
                .{ 0.0, 2200.0, 160.0 }
            else if (now_min >= 59.0)
                .{ 0.0, 1700.0, 80.0 }
            else if (in_clearing)
                .{ 0.0, 5.0, 12.0 }
            else
                .{ 0.0, 48.0, 12.0 };

            // Player completes each active beat shortly after seeing it.
            if (qs.active_beat) |active| {
                if (qs.phase == .active and qs.phase_s > 2.0) {
                    const def: *const BeatDef = beatDef(active);
                    if (def.done_when != .arrived_clearing and
                        def.done_when != .sighted_far_peak and
                        def.done_when != .reached_goal_anchor)
                    {
                        _ = qs.noteFact(def.done_when);
                    }
                }
            }

            const out: StepOutcome = qs.step(.{
                .player_pos = pos,
                .day_number = @trunc(now_min / 20.0),
                .is_golden_hour = is_golden,
                .is_night = is_night,
                .has_lit_fire_near = qs.facts.contains(.lit_fire),
                .is_near_shallow_water = now_min >= 33.0,
                .sees_rabbit_tracks = now_min >= 41.0,
            }, step_dt);

            if (out.trigger_event == .clearing_mountain_reveal_splash) {
                seen_clearing_splash = true;
            }
            if (out.trigger_event == .first_dawn_horizon_pan) {
                seen_dawn_pan = true;
            }
            if (out.trigger_event == .far_peak_vision) {
                seen_far_vision = true;
            }
            if (out.trigger_event == .summit_arrival) {
                seen_summit = true;
            }

            // Expedition hints must never linger in the corner once middle reveal finishes (D1=A).
            if (qs.active_beat == .toward_far_peak and qs.phase == .active) {
                const prompt: DisplayPrompt = qs.displayPrompt(.{ pos[0], pos[1] }, false, false, &buf);
                try expect(prompt == .none);
            }
        }

        try expect(seen_clearing_splash);
        try expect(seen_dawn_pan);
        try expect(seen_far_vision);
        try expect(seen_summit);
        try expectEqual(TutorialStage.open_expedition, qs.stage);
        try expect(qs.capabilities(false).zone_bound == null);
    }
}

test "soft ZoneBound decelerates outward motion cleanly and GoalAnchor cardinal directions match +Y North" {
    const circle: ZoneBound = .{ .radius = .{ .center_xy = .{ 0.0, 0.0 }, .radius_m = 100.0 } };
    const inside: ZoneClampResult = evaluateZoneClamp(circle, .{ 50.0, 0.0 }, .{ 1.0, 0.0 });
    try expectApproxEqAbs(@as(f32, 1.0), inside.outward_scale, 1e-4);
    try expect(!inside.near_rim);

    const mid_rim: ZoneClampResult = evaluateZoneClamp(circle, .{ 94.0, 0.0 }, .{ 1.0, 0.0 });
    try expectApproxEqAbs(@as(f32, 0.5), mid_rim.outward_scale, 1e-3);
    try expect(mid_rim.near_rim);

    // Turning back inward at the rim is never slowed.
    const turning_in: ZoneClampResult = evaluateZoneClamp(circle, .{ 99.0, 0.0 }, .{ -1.0, 0.0 });
    try expectApproxEqAbs(@as(f32, 1.0), turning_in.outward_scale, 1e-4);

    const goal_north: GoalAnchor = .{ .pos_xy = .{ 0.0, 2000.0 }, .valid = true };
    const goal_se: GoalAnchor = .{ .pos_xy = .{ 1500.0, -1500.0 }, .valid = true };
    try expectEqualStrings("north", goal_north.cardinalDirectionFrom(.{ 0.0, 0.0 }));
    try expectEqualStrings("south-east", goal_se.cardinalDirectionFrom(.{ 0.0, 0.0 }));
}

test "quests.bin and P2P quest_sync round-trip cleanly and reject corrupted checksums" {
    var qs: QuestState = .initNewTutorial(
        .{ 12.5, 64.0 },
        .{ 12.5, 14.0 },
        18.5,
        17.0,
        .{ .pos_xy = .{ -1820.0, 2140.0 }, .summit_z = 168.5, .valid = true },
    );
    _ = qs.noteFact(.arrived_clearing);
    qs.stage = .first_night;
    qs.active_beat = .light_first_fire;
    qs.granted_kit_tier = 2;
    qs.play_time_s = 742.5;
    qs.markEventSeen(.clearing_mountain_reveal_splash);

    const encoded: []u8 = try qs.encodeQuestsBin(testing_allocator);
    defer testing_allocator.free(encoded);
    const decoded: QuestState = try .decodeQuestsBin(encoded);
    try expectEqual(qs.stage, decoded.stage);
    try expectEqual(qs.active_beat, decoded.active_beat);
    try expectEqual(qs.granted_kit_tier, decoded.granted_kit_tier);
    try expectEqual(qs.facts.bits.mask, decoded.facts.bits.mask);
    try expect(decoded.hasSeenEvent(.clearing_mountain_reveal_splash));
    try expectApproxEqAbs(qs.goal_anchor.summit_z, decoded.goal_anchor.summit_z, 1e-4);

    encoded[10] ^= 0xFF;
    try expectError(error.BadChecksum, QuestState.decodeQuestsBin(encoded));

    var p2p_buf: [p2p_sync_bytes]u8 = undefined;
    const wire: []u8 = try qs.encodeP2pSync(.first_dawn_horizon_pan, &p2p_buf);
    var guest: QuestState = .initOpenWorld(.{ 0.0, 0.0 }, .{});
    guest.granted_kit_tier = 0;
    const applied: StepOutcome = try guest.applyP2pSync(wire);
    try expectEqual(TutorialStage.first_night, guest.stage);
    try expectEqual(BeatId.light_first_fire, guest.active_beat.?);
    try expectEqual(SpecialEventId.first_dawn_horizon_pan, applied.trigger_event);
    try expectEqual(@as(u8, 2), applied.grant_kit_tier);
}
